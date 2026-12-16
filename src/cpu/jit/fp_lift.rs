//! Bit-exact scalar and guarded AdvSIMD floating-point Cranelift lifters.
//!
//! Fast paths execute native x86-64 SSE/AVX/FMA instructions guarded by
//! region-hoisted `FPCR == 0` / `FPSR.IXC != 0` checks and post-op normal-range
//! checks, delegating NaN/Inf/subnormal/overflow/underflow/inexact edge cases
//! to the exact Rust helpers in `cpu::fp` / `cpu::simd`.

use super::common::{OFF_FPCR, OFF_FPSR};
use super::lift::{HelperSig, LiftEnv};
use super::simd_lift::{VecFpBinKind, splat_lane_mask};
use super::{
    jit_fp_binary_slow, jit_fp_cmp_slow, jit_fp_cvt_slow, jit_fp_fma_slow, jit_fp_sqrt_slow,
    jit_simd_fp_slow,
};
use crate::cpu::decode::{FpBinary, FpUnary};
use crate::cpu::fp;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    InstBuilder, MemFlagsData, Type, Value,
    types::{F32, F32X4, F64, F64X2, I8X16, I32, I32X4, I64, I64X2},
};

/// Descriptor for scalar `FMADD`/`FMSUB`/`FNMADD`/`FNMSUB`.
pub(super) struct FpFmaSpec {
    pub(super) double: bool,
    pub(super) neg_product: bool,
    pub(super) neg_addend: bool,
    pub(super) rd: u8,
    pub(super) rn: u8,
    pub(super) rm: u8,
    pub(super) ra: u8,
}

/// Descriptor for guarded vector `FADD`/`FSUB`/`FMUL`/`FDIV`/`FMLA`/`FMLS`.
pub(super) struct VecFpBinSpec {
    pub(super) word: u32,
    pub(super) q: bool,
    pub(super) double: bool,
    pub(super) kind: VecFpBinKind,
    pub(super) indexed: Option<u8>,
    pub(super) rd: u8,
    pub(super) rn: u8,
    pub(super) rm: u8,
}

/// Descriptor for guarded vector/scalar `SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU`.
pub(super) struct VecFpCvtSpec {
    pub(super) word: u32,
    pub(super) q: bool,
    pub(super) scalar: bool,
    pub(super) double: bool,
    pub(super) signed: bool,
    pub(super) rd: u8,
    pub(super) rn: u8,
}

/// Returns `(lo, hi)` float range bounds `[lo, hi)` within which `FCVTZS`/`FCVTZU`
/// cannot overflow, saturate, or encounter NaN/Inf.
#[inline]
const fn fcvt_range_f64(wide: bool, signed: bool) -> (f64, f64) {
    match (wide, signed) {
        (false, true) => (-2147483648.0, 2147483648.0),
        (false, false) => (0.0, 4294967296.0),
        (true, true) => (-9223372036854775808.0, 9223372036854775808.0),
        (true, false) => (0.0, 18446744073709551616.0),
    }
}

impl LiftEnv<'_> {
    /// Lifts bit-exact `Insn::FpMoveGeneral`.
    pub(super) fn lift_fp_move_general(
        &mut self,
        to_general: bool,
        size: u8,
        high: bool,
        rd: u8,
        rn: u8,
    ) {
        let bits_mask = if size >= 3 {
            u64::MAX
        } else {
            (1u64 << (8u32 << size)) - 1
        };
        if to_general {
            let v = self.get_vec(rn);
            let v64 = self.vcast(v, I64X2);
            let lane_val = self.b.ins().extractlane(v64, if high { 1 } else { 0 });
            let out = if size >= 3 {
                lane_val
            } else {
                self.b.ins().band_imm_u(lane_val, bits_mask as i64)
            };
            self.set_reg(rd, out);
        } else {
            let src = self.get_reg(rn);
            if high {
                let d = self.get_vec(rd);
                let d64 = self.vcast(d, I64X2);
                let res = self.b.ins().insertlane(d64, src, 1);
                let res_v = self.vcast(res, I8X16);
                self.set_vec(rd, res_v);
            } else {
                let masked = if size >= 3 {
                    src
                } else {
                    self.b.ins().band_imm_u(src, bits_mask as i64)
                };
                let v64 = self.b.ins().scalar_to_vector(I64X2, masked);
                let v = self.vcast(v64, I8X16);
                self.set_vec(rd, v);
            }
        }
    }

    /// Lifts bit-exact `Insn::FpImm`.
    pub(super) fn lift_fp_imm(&mut self, double: bool, rd: u8, imm8: u8) {
        let bits_val = fp::expand_immediate(imm8, double);
        let v = self.vconst_u128(I8X16, bits_val as u128);
        self.set_vec(rd, v);
    }

    /// Lifts bit-exact `Insn::FpUnary` (`Mov`, `Abs`, `Neg`).
    pub(super) fn lift_fp_unary_bitexact(&mut self, double: bool, op: FpUnary, rd: u8, rn: u8) {
        let val = self.get_fp_bits(rn, double);
        let res = match op {
            FpUnary::Mov => val,
            FpUnary::Abs => {
                let mask = if double {
                    0x7fff_ffff_ffff_ffffu64 as i64
                } else {
                    0x7fff_ffffi64
                };
                self.b.ins().band_imm_u(val, mask)
            }
            FpUnary::Neg => {
                let sign = self.b.ins().iconst(
                    I64,
                    if double {
                        (1u64 << 63) as i64
                    } else {
                        (1u64 << 31) as i64
                    },
                );
                self.b.ins().bxor(val, sign)
            }
            _ => unreachable!("non-bitexact FpUnary"),
        };
        let out64 = self.b.ins().scalar_to_vector(I64X2, res);
        let out = self.vcast(out64, I8X16);
        self.set_vec(rd, out);
    }

    /// Lifts bit-exact `Insn::FpCondSelect`.
    pub(super) fn lift_fp_csel(&mut self, double: bool, rd: u8, rn: u8, rm: u8, cond: u8) {
        let taken = self.eval_cond(cond);
        let vn = self.get_vec(rn);
        let vm = self.get_vec(rm);
        let n64 = self.vcast(vn, I64X2);
        let m64 = self.vcast(vm, I64X2);
        let a = self.b.ins().extractlane(n64, 0);
        let b = self.b.ins().extractlane(m64, 0);
        let chosen = self.b.ins().select(taken, a, b);
        self.set_fp_bits(rd, chosen, double);
    }

    /// Reads low 32/64 bits of vector register `r` as an `I64` (zero-extended if `!double`).
    fn get_fp_bits(&mut self, r: u8, double: bool) -> Value {
        let v = self.get_vec(r);
        let v64 = self.vcast(v, I64X2);
        let raw = self.b.ins().extractlane(v64, 0);
        if double {
            raw
        } else {
            let lo32 = self.b.ins().ireduce(I32, raw);
            self.b.ins().uextend(I64, lo32)
        }
    }

    /// Writes scalar FP bit pattern `bits` (`I64`, zero-extended for `f32`) into `rd`.
    fn set_fp_bits(&mut self, rd: u8, bits: Value, double: bool) {
        let trimmed = if double {
            bits
        } else {
            let lo32 = self.b.ins().ireduce(I32, bits);
            self.b.ins().uextend(I64, lo32)
        };
        let v64 = self.b.ins().scalar_to_vector(I64X2, trimmed);
        let out = self.vcast(v64, I8X16);
        self.set_vec(rd, out);
    }

    /// Returns `I8` boolean: `cpu.fpcr == 0` (RN, FZ=0, DN=0) and, if `need_ixc`,
    /// `cpu.fpsr & IXC != 0`, hoisted once at region entry (and refreshed on
    /// cold FP slow paths or `MSR FPCR`/`FPSR`).
    fn fp_ctx_ok(&mut self, need_ixc: bool) -> Value {
        let var = if need_ixc {
            self.fp_ctx_ixc_var
                .expect("fp_ctx_ixc_var hoisted for guarded FP region")
        } else {
            self.fpcr_ok_var
                .expect("fpcr_ok_var hoisted for guarded FP region")
        };
        self.b.use_var(var)
    }

    /// Refreshes the cached `FPCR == 0 && FPSR.IXC != 0` SSA variable after a cold
    /// FP slow helper or `MSR FPCR`/`FPSR` returns.
    pub(super) fn refresh_fp_ctx_ixc(&mut self) {
        let var = self.fp_ctx_ixc_var.expect("fp_ctx_ixc_var hoisted");
        let mem = MemFlagsData::trusted();
        let fpcr_ok = match self.fpcr_ok_var {
            Some(v) => self.b.use_var(v),
            None => {
                let fpcr = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_FPCR);
                self.b.ins().icmp_imm_s(IntCC::Equal, fpcr, 0)
            }
        };
        let fpsr = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_FPSR);
        let ixc = self.b.ins().band_imm_u(fpsr, fp::IXC as i64);
        let ixc_ok = self.b.ins().icmp_imm_s(IntCC::NotEqual, ixc, 0);
        let updated = self.b.ins().band(fpcr_ok, ixc_ok);
        self.b.def_var(var, updated);
    }

    /// Returns `I8` boolean: scalar `bits` (`I64`) is finite (not Inf/NaN).
    fn fp_is_finite(&mut self, bits: Value, double: bool) -> Value {
        let mask = if double {
            0x7ff0_0000_0000_0000u64 as i64
        } else {
            0x7f80_0000
        };
        let em = self.b.ins().iconst(I64, mask);
        let e = self.b.ins().band(bits, em);
        self.b.ins().icmp(IntCC::NotEqual, e, em)
    }

    /// Returns `I8` boolean: scalar `bits` (`I64`) satisfies `min_normal < |x| < Inf`
    /// (not zero, not subnormal, not on the pre-rounding underflow boundary, not Inf/NaN).
    fn fp_is_strictly_normal(&mut self, bits: Value, double: bool) -> Value {
        if double {
            let abs_m = self.b.ins().iconst(I64, 0x7fff_ffff_ffff_ffffu64 as i64);
            let lo = self.b.ins().iconst(I64, 0x0010_0000_0000_0001u64 as i64);
            let span = self.b.ins().iconst(
                I64,
                (0x7ff0_0000_0000_0000u64 - 0x0010_0000_0000_0001u64) as i64,
            );
            let abs_v = self.b.ins().band(bits, abs_m);
            let shifted = self.b.ins().isub(abs_v, lo);
            self.b.ins().icmp(IntCC::UnsignedLessThan, shifted, span)
        } else {
            let abs_v = self.b.ins().band_imm_u(bits, 0x7fff_ffff);
            let lo = self.b.ins().iconst(I64, 0x0080_0001);
            let span = self.b.ins().iconst(I64, 0x7f80_0000 - 0x0080_0001);
            let shifted = self.b.ins().isub(abs_v, lo);
            self.b.ins().icmp(IntCC::UnsignedLessThan, shifted, span)
        }
    }

    fn bits_to_fp(&mut self, bits: Value, double: bool) -> Value {
        if double {
            self.b.ins().bitcast(F64, MemFlagsData::new(), bits)
        } else {
            let b32 = self.b.ins().ireduce(I32, bits);
            self.b.ins().bitcast(F32, MemFlagsData::new(), b32)
        }
    }

    fn fp_to_bits(&mut self, fpv: Value, double: bool) -> Value {
        if double {
            self.b.ins().bitcast(I64, MemFlagsData::new(), fpv)
        } else {
            let b32 = self.b.ins().bitcast(I32, MemFlagsData::new(), fpv);
            self.b.ins().uextend(I64, b32)
        }
    }

    /// Shared post-op guard diamond for scalar FP ops whose fast path already
    /// computed `fast_bits` and only needs `slow_blk` on edge cases.
    fn finish_scalar_fp_guarded(
        &mut self,
        fast_ok: Value,
        fast_bits: Value,
        rd: u8,
        double: bool,
        refresh_ixc: bool,
        emit_slow: impl FnOnce(&mut Self) -> Value,
    ) {
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[fast_bits.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        let slow_res = emit_slow(self);
        if refresh_ixc {
            self.refresh_fp_ctx_ixc();
        }
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_fp_bits(rd, res, double);
    }

    /// Guarded native scalar `FSQRT` (single-guard post-op check: any negative/zero/Inf/NaN
    /// input produces a zero/Inf/NaN result caught by `fp_is_strictly_normal`).
    pub(super) fn lift_fp_sqrt(&mut self, double: bool, rd: u8, rn: u8) {
        let a_bits = self.get_fp_bits(rn, double);
        let ctx_ok = self.fp_ctx_ok(true);
        let af = self.bits_to_fp(a_bits, double);
        let rf = self.b.ins().sqrt(af);
        let r_bits = self.fp_to_bits(rf, double);
        let out_ok = self.fp_is_strictly_normal(r_bits, double);
        let fast_ok = self.b.ins().band(ctx_ok, out_ok);
        self.finish_scalar_fp_guarded(fast_ok, r_bits, rd, double, true, |this| {
            let dbl_v = this.b.ins().iconst(I64, double as i64);
            this.emit_helper_call(
                HelperSig::R3,
                jit_fp_sqrt_slow as *const () as usize,
                &[this.cpu_ptr, dbl_v, a_bits],
            )
        });
    }

    /// Guarded native scalar `FADD`, `FSUB`, `FMUL`, `FNMUL`, `FDIV` (single-guard post-op
    /// check: any NaN/Inf/div-by-zero/overflow/underflow/zero result fails `fp_is_strictly_normal`).
    pub(super) fn lift_fp_binary(&mut self, double: bool, op: FpBinary, rd: u8, rn: u8, rm: u8) {
        let a_bits = self.get_fp_bits(rn, double);
        let b_bits = self.get_fp_bits(rm, double);
        let ctx_ok = self.fp_ctx_ok(true);
        let af = self.bits_to_fp(a_bits, double);
        let bf = self.bits_to_fp(b_bits, double);
        let rf = match op {
            FpBinary::Add => self.b.ins().fadd(af, bf),
            FpBinary::Sub => self.b.ins().fsub(af, bf),
            FpBinary::Mul => self.b.ins().fmul(af, bf),
            FpBinary::NegMul => {
                let p = self.b.ins().fmul(af, bf);
                self.b.ins().fneg(p)
            }
            FpBinary::Div => self.b.ins().fdiv(af, bf),
            _ => unreachable!("non-lifted FpBinary"),
        };
        let r_bits = self.fp_to_bits(rf, double);
        let out_ok = self.fp_is_strictly_normal(r_bits, double);
        let fast_ok = self.b.ins().band(ctx_ok, out_ok);
        let op_code: i64 = match op {
            FpBinary::Add => 0,
            FpBinary::Sub => 1,
            FpBinary::Mul => 2,
            FpBinary::NegMul => 3,
            FpBinary::Div => 4,
            _ => unreachable!(),
        };
        self.finish_scalar_fp_guarded(fast_ok, r_bits, rd, double, true, |this| {
            let packed = this.b.ins().iconst(I64, op_code | ((double as i64) << 8));
            this.emit_helper_call(
                HelperSig::R4,
                jit_fp_binary_slow as *const () as usize,
                &[this.cpu_ptr, packed, a_bits, b_bits],
            )
        });
    }

    /// Guarded native scalar `FMADD`, `FMSUB`, `FNMADD`, `FNMSUB` (single-guard post-op check).
    pub(super) fn lift_fp_fma(&mut self, spec: FpFmaSpec) {
        let a_bits = self.get_fp_bits(spec.rn, spec.double);
        let b_bits = self.get_fp_bits(spec.rm, spec.double);
        let c_bits = self.get_fp_bits(spec.ra, spec.double);
        let ctx_ok = self.fp_ctx_ok(true);
        let mut af = self.bits_to_fp(a_bits, spec.double);
        let bf = self.bits_to_fp(b_bits, spec.double);
        let mut cf = self.bits_to_fp(c_bits, spec.double);
        if spec.neg_product {
            af = self.b.ins().fneg(af);
        }
        if spec.neg_addend {
            cf = self.b.ins().fneg(cf);
        }
        let rf = self.b.ins().fma(af, bf, cf);
        let r_bits = self.fp_to_bits(rf, spec.double);
        let out_ok = self.fp_is_strictly_normal(r_bits, spec.double);
        let fast_ok = self.b.ins().band(ctx_ok, out_ok);
        let packed_imm = (spec.double as i64)
            | ((spec.neg_product as i64) << 1)
            | ((spec.neg_addend as i64) << 2);
        self.finish_scalar_fp_guarded(fast_ok, r_bits, spec.rd, spec.double, true, |this| {
            let packed = this.b.ins().iconst(I64, packed_imm);
            this.emit_helper_call(
                HelperSig::R5,
                jit_fp_fma_slow as *const () as usize,
                &[this.cpu_ptr, packed, a_bits, b_bits, c_bits],
            )
        });
    }

    /// Guarded native scalar `FCMP` / `FCMPE` (no `IXC` requirement; zero `FPSR` changes on non-NaN!).
    pub(super) fn lift_fp_cmp(
        &mut self,
        double: bool,
        signaling: bool,
        zero: bool,
        rn: u8,
        rm: u8,
    ) {
        let a_bits = self.get_fp_bits(rn, double);
        let b_bits = if zero {
            self.b.ins().iconst(I64, 0)
        } else {
            self.get_fp_bits(rm, double)
        };
        let ctx_ok = self.fp_ctx_ok(false);
        // Non-NaN iff `|x| <= exp_max` (permits finite, ±0.0, subnormals, and ±Inf!).
        let not_nan = |this: &mut Self, bits: Value| -> Value {
            if double {
                let abs_m = this.b.ins().iconst(I64, 0x7fff_ffff_ffff_ffffu64 as i64);
                let em = this.b.ins().iconst(I64, 0x7ff0_0000_0000_0000u64 as i64);
                let a = this.b.ins().band(bits, abs_m);
                this.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, em)
            } else {
                let em = this.b.ins().iconst(I64, 0x7f80_0000);
                let a = this.b.ins().band_imm_u(bits, 0x7fff_ffff);
                this.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, em)
            }
        };
        let a_ok = not_nan(self, a_bits);
        let in_ok = if zero {
            a_ok
        } else {
            let b_ok = not_nan(self, b_bits);
            self.b.ins().band(a_ok, b_ok)
        };
        let fast_ok = self.b.ins().band(ctx_ok, in_ok);

        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I32);
        self.b.set_cold_block(slow_blk);

        self.b.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let af = self.bits_to_fp(a_bits, double);
        let bf = self.bits_to_fp(b_bits, double);
        let is_eq = self.b.ins().fcmp(FloatCC::Equal, af, bf);
        let is_lt = self.b.ins().fcmp(FloatCC::LessThan, af, bf);
        let nzcv_gt = self.b.ins().iconst(I32, 0b0010); // C
        let nzcv_lt = self.b.ins().iconst(I32, 0b1000); // N
        let nzcv_eq = self.b.ins().iconst(I32, 0b0110); // Z | C
        let lt_or_gt = self.b.ins().select(is_lt, nzcv_lt, nzcv_gt);
        let nzcv = self.b.ins().select(is_eq, nzcv_eq, lt_or_gt);
        self.b.ins().jump(merge_blk, &[nzcv.into()]);

        self.b.switch_to_block(slow_blk);
        let packed = self
            .b
            .ins()
            .iconst(I64, (double as i64) | ((signaling as i64) << 1));
        let slow_nzcv64 = self.emit_helper_call(
            HelperSig::R4,
            jit_fp_cmp_slow as *const () as usize,
            &[self.cpu_ptr, packed, a_bits, b_bits],
        );
        let slow_nzcv = self.b.ins().ireduce(I32, slow_nzcv64);
        self.b.ins().jump(merge_blk, &[slow_nzcv.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_nzcv(res);
    }

    /// Guarded native scalar `FCVT` (`f32 <-> f64`).
    pub(super) fn lift_fp_convert(&mut self, from: u8, to: u8, rd: u8, rn: u8) {
        let from_dbl = from == 3;
        let to_dbl = to == 3;
        let a_bits = self.get_fp_bits(rn, from_dbl);
        // Widening f32 -> f64 is exact for every finite input (no IXC needed).
        let widening = !from_dbl && to_dbl;
        let ctx_ok = self.fp_ctx_ok(!widening);
        let af = self.bits_to_fp(a_bits, from_dbl);
        let rf = if widening {
            self.b.ins().fpromote(F64, af)
        } else {
            self.b.ins().fdemote(F32, af)
        };
        let r_bits = self.fp_to_bits(rf, to_dbl);
        let guard_ok = if widening {
            self.fp_is_finite(a_bits, false)
        } else {
            self.fp_is_strictly_normal(r_bits, false)
        };
        let fast_ok = self.b.ins().band(ctx_ok, guard_ok);
        self.finish_scalar_fp_guarded(fast_ok, r_bits, rd, to_dbl, !widening, |this| {
            let packed = this
                .b
                .ins()
                .iconst(I64, ((from as i64) << 8) | ((to as i64) << 16));
            this.emit_helper_call(
                HelperSig::R3,
                jit_fp_cvt_slow as *const () as usize,
                &[this.cpu_ptr, packed, a_bits],
            )
        });
    }

    /// Guarded native scalar `SCVTF` / `UCVTF` (`fbits == 0`).
    pub(super) fn lift_int_to_fp(
        &mut self,
        wide: bool,
        double: bool,
        signed: bool,
        rd: u8,
        rn: u8,
    ) {
        let raw = self.get_reg(rn);
        // 32-bit int -> f64 is ALWAYS exact (no rounding, zero FPSR flags, even if FPCR != 0!).
        let fp_ty = if double { F64 } else { F32 };
        if !wide && double {
            let i32v = self.b.ins().ireduce(I32, raw);
            let fpv = if signed {
                self.b.ins().fcvt_from_sint(F64, i32v)
            } else {
                self.b.ins().fcvt_from_uint(F64, i32v)
            };
            let bits = self.fp_to_bits(fpv, true);
            self.set_fp_bits(rd, bits, true);
            return;
        }
        let fast_ok = self.fp_ctx_ok(true);
        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let src = if wide {
            raw
        } else {
            self.b.ins().ireduce(I32, raw)
        };
        let fpv = if signed {
            self.b.ins().fcvt_from_sint(fp_ty, src)
        } else {
            self.b.ins().fcvt_from_uint(fp_ty, src)
        };
        let bits = self.fp_to_bits(fpv, double);
        self.b.ins().jump(merge_blk, &[bits.into()]);

        self.b.switch_to_block(slow_blk);
        let packed = self.b.ins().iconst(
            I64,
            1 | ((wide as i64) << 8) | ((double as i64) << 16) | ((signed as i64) << 24),
        );
        let slow_res = self.emit_helper_call(
            HelperSig::R3,
            jit_fp_cvt_slow as *const () as usize,
            &[self.cpu_ptr, packed, raw],
        );
        self.refresh_fp_ctx_ixc();
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_fp_bits(rd, res, double);
    }

    /// Guarded native scalar `FCVTZS` / `FCVTZU` (`round == Round::Zero && fbits == 0`).
    pub(super) fn lift_fp_to_int(
        &mut self,
        wide: bool,
        double: bool,
        signed: bool,
        rd: u8,
        rn: u8,
    ) {
        let a_bits = self.get_fp_bits(rn, double);
        let ctx_ok = self.fp_ctx_ok(true);
        let af = self.bits_to_fp(a_bits, double);
        let (lo_f64, hi_f64) = fcvt_range_f64(wide, signed);
        let (lo_val, hi_val) = if double {
            (self.b.ins().f64const(lo_f64), self.b.ins().f64const(hi_f64))
        } else {
            (
                self.b.ins().f32const(lo_f64 as f32),
                self.b.ins().f32const(hi_f64 as f32),
            )
        };
        // Both `fcmp` ops return false on NaN, so `in_range` excludes NaN, ±Inf, and overflow!
        let ge_lo = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, af, lo_val);
        let lt_hi = self.b.ins().fcmp(FloatCC::LessThan, af, hi_val);
        let in_range = self.b.ins().band(ge_lo, lt_hi);
        let fast_ok = self.b.ins().band(ctx_ok, in_range);

        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let int_ty = if wide { I64 } else { I32 };
        let cvt = if signed {
            self.b.ins().fcvt_to_sint_sat(int_ty, af)
        } else {
            self.b.ins().fcvt_to_uint_sat(int_ty, af)
        };
        let cvt64 = if wide {
            cvt
        } else {
            self.b.ins().uextend(I64, cvt)
        };
        self.b.ins().jump(merge_blk, &[cvt64.into()]);

        self.b.switch_to_block(slow_blk);
        let packed = self.b.ins().iconst(
            I64,
            2 | ((wide as i64) << 8) | ((double as i64) << 16) | ((signed as i64) << 24),
        );
        let slow_res = self.emit_helper_call(
            HelperSig::R3,
            jit_fp_cvt_slow as *const () as usize,
            &[self.cpu_ptr, packed, a_bits],
        );
        self.refresh_fp_ctx_ixc();
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_reg(rd, res);
    }

    /// Returns a vector mask of lanes that are NOT strictly normal (`!(min_normal < |x| < Inf)`).
    fn vec_fp_not_strictly_normal(&mut self, v: Value, double: bool) -> Value {
        let (ity, sz, abs_lane, lo_lane, span_lane) = if double {
            (
                I64X2,
                3u8,
                0x7fff_ffff_ffff_ffffu64,
                0x0010_0000_0000_0001u64,
                0x7ff0_0000_0000_0000u64 - 0x0010_0000_0000_0001u64,
            )
        } else {
            (
                I32X4,
                2u8,
                0x7fff_ffffu64,
                0x0080_0001u64,
                0x7f80_0000u64 - 0x0080_0001u64,
            )
        };
        let abs_m = self.vconst_u128(ity, splat_lane_mask(sz, abs_lane));
        let lo = self.vconst_u128(ity, splat_lane_mask(sz, lo_lane));
        let span = self.vconst_u128(ity, splat_lane_mask(sz, span_lane));
        let iv = self.vcast(v, ity);
        let abs_v = self.b.ins().band(iv, abs_m);
        let shifted = self.b.ins().isub(abs_v, lo);
        self.b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, shifted, span)
    }
}

/// Parameters for [`LiftEnv::finish_vec_fp_post_guarded`].
struct VecFpPostGuard<'a> {
    word: u32,
    q: bool,
    double: bool,
    ity: Type,
    rf: Value,
    ctx_ok: Value,
    rd: u8,
    flush_regs: &'a [u8],
}

/// Checks post-op `vec_fp_not_strictly_normal` across active lanes (`q`),
/// ANDs with `ctx_ok`, and emits the slow-path `jit_simd_fp_slow` diamond.
impl LiftEnv<'_> {
    fn finish_vec_fp_post_guarded(&mut self, g: VecFpPostGuard<'_>) {
        let mut out_bad = self.vec_fp_not_strictly_normal(g.rf, g.double);
        if !g.q {
            let lo_mask = self.vconst_u128(g.ity, u64::MAX as u128);
            out_bad = self.b.ins().band(out_bad, lo_mask);
        }
        let any_out_bad = self.b.ins().vany_true(out_bad);
        let out_ok = self.b.ins().icmp_imm_s(IntCC::Equal, any_out_bad, 0);
        let fast_ok = self.b.ins().band(g.ctx_ok, out_ok);
        let fast_out = self.finish_q(g.rf, g.q);

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[fast_out.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        self.emit_vec_fp_slow_call(g.word, g.rd, g.flush_regs, merge_blk);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_vec(g.rd, res);
    }
}

impl LiftEnv<'_> {
    /// Pre-guarded vector FP diamond where the fast path runs inside `fast_blk`
    /// only when `fast_ok != 0`.
    fn emit_vec_fp_pre_guarded(
        &mut self,
        word: u32,
        rd: u8,
        rn: u8,
        fast_ok: Value,
        emit_fast: impl FnOnce(&mut Self) -> Value,
    ) {
        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(slow_blk);

        self.b.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let fast_out = emit_fast(self);
        self.b.ins().jump(merge_blk, &[fast_out.into()]);

        self.b.switch_to_block(slow_blk);
        self.emit_vec_fp_slow_call(word, rd, &[rn], merge_blk);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_vec(rd, res);
    }

    /// Flushes unique input vector registers, calls `jit_simd_fp_slow`, refreshes
    /// hoisted `fp_ctx_ixc`, reloads `v[rd]` directly from `Cpu`, and jumps to `merge_blk`.
    fn emit_vec_fp_slow_call(
        &mut self,
        word: u32,
        rd: u8,
        flush_regs: &[u8],
        merge_blk: cranelift_codegen::ir::Block,
    ) {
        let mut flushed = 0u32;
        for &r in flush_regs {
            let bit = 1u32 << (r & 31);
            if (flushed & bit) == 0 {
                flushed |= bit;
                self.flush_vec(r);
            }
        }
        let word_v = self.b.ins().iconst(I64, word as i64);
        self.emit_helper_void(
            HelperSig::V3,
            jit_simd_fp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, word_v],
        );
        self.refresh_fp_ctx_ixc();
        let slow_out = self.load_vec_from_cpu(rd);
        self.b.ins().jump(merge_blk, &[slow_out.into()]);
    }

    /// Guarded native vector `FSQRT` (`F32X4` / `F32X2` / `F64X2`, single-guard post-op check).
    pub(super) fn lift_vec_fp_sqrt(&mut self, word: u32, q: bool, double: bool, rd: u8, rn: u8) {
        let a = self.get_vec(rn);
        let ctx_ok = self.fp_ctx_ok(true);
        let (ity, fty) = if double {
            (I64X2, F64X2)
        } else {
            (I32X4, F32X4)
        };
        let af = self.vcast(a, fty);
        let rf = self.b.ins().sqrt(af);
        self.finish_vec_fp_post_guarded(VecFpPostGuard {
            word,
            q,
            double,
            ity,
            rf,
            ctx_ok,
            rd,
            flush_regs: &[rn],
        });
    }

    /// Guarded native vector `FADD`/`FSUB`/`FMUL`/`FDIV`/`FMLA`/`FMLS` (3-same or indexed,
    /// single-guard post-op check with region-hoisted `FPCR`/`FPSR.IXC`).
    pub(super) fn lift_vec_fp_bin(&mut self, spec: VecFpBinSpec) {
        let a = self.get_vec(spec.rn);
        let b_raw = self.get_vec(spec.rm);
        let (ity, fty) = if spec.double {
            (I64X2, F64X2)
        } else {
            (I32X4, F32X4)
        };
        let b = if let Some(idx) = spec.indexed {
            let bv = self.vcast(b_raw, ity);
            let lane = self.b.ins().extractlane(bv, idx);
            let sp = self.b.ins().splat(ity, lane);
            self.vcast(sp, I8X16)
        } else {
            b_raw
        };
        let is_fma = matches!(spec.kind, VecFpBinKind::Mla | VecFpBinKind::Mls);
        let d = is_fma.then(|| self.get_vec(spec.rd));

        let ctx_ok = self.fp_ctx_ok(true);
        let af = self.vcast(a, fty);
        let bf = self.vcast(b, fty);
        let rf = match spec.kind {
            VecFpBinKind::Add => self.b.ins().fadd(af, bf),
            VecFpBinKind::Sub => self.b.ins().fsub(af, bf),
            VecFpBinKind::Mul => self.b.ins().fmul(af, bf),
            VecFpBinKind::Div => self.b.ins().fdiv(af, bf),
            VecFpBinKind::Mla => {
                let df = self.vcast(d.unwrap(), fty);
                self.b.ins().fma(af, bf, df)
            }
            VecFpBinKind::Mls => {
                let df = self.vcast(d.unwrap(), fty);
                let naf = self.b.ins().fneg(af);
                self.b.ins().fma(naf, bf, df)
            }
        };
        let flush_buf = [spec.rn, spec.rm, spec.rd];
        let flush_slice = if is_fma {
            &flush_buf[..3]
        } else {
            &flush_buf[..2]
        };
        self.finish_vec_fp_post_guarded(VecFpPostGuard {
            word: spec.word,
            q: spec.q,
            double: spec.double,
            ity,
            rf,
            ctx_ok,
            rd: spec.rd,
            flush_regs: flush_slice,
        });
    }

    /// Guarded native vector/scalar `SCVTF` / `UCVTF` (`2S` / `4S` / `2D` / `S` / `D`).
    pub(super) fn lift_vec_int_to_fp(&mut self, spec: VecFpCvtSpec) {
        let a = self.get_vec(spec.rn);
        let ctx_ok = self.fp_ctx_ok(true);
        self.emit_vec_fp_pre_guarded(spec.word, spec.rd, spec.rn, ctx_ok, |this| {
            if spec.scalar {
                let a64 = this.vcast(a, I64X2);
                let raw = this.b.ins().extractlane(a64, 0);
                let src = if spec.double {
                    raw
                } else {
                    this.b.ins().ireduce(I32, raw)
                };
                let fp_ty = if spec.double { F64 } else { F32 };
                let fpv = if spec.signed {
                    this.b.ins().fcvt_from_sint(fp_ty, src)
                } else {
                    this.b.ins().fcvt_from_uint(fp_ty, src)
                };
                let bits = this.fp_to_bits(fpv, spec.double);
                let v64 = this.b.ins().scalar_to_vector(I64X2, bits);
                this.vcast(v64, I8X16)
            } else if !spec.double {
                let av = this.vcast(a, I32X4);
                let fpv = if spec.signed {
                    this.b.ins().fcvt_from_sint(F32X4, av)
                } else {
                    this.b.ins().fcvt_from_uint(F32X4, av)
                };
                this.finish_q(fpv, spec.q)
            } else {
                // x86-64-v3 has no 2x i64->f64 vector instruction; convert the two lanes natively.
                let av = this.vcast(a, I64X2);
                let x0 = this.b.ins().extractlane(av, 0);
                let x1 = this.b.ins().extractlane(av, 1);
                let f0 = if spec.signed {
                    this.b.ins().fcvt_from_sint(F64, x0)
                } else {
                    this.b.ins().fcvt_from_uint(F64, x0)
                };
                let f1 = if spec.signed {
                    this.b.ins().fcvt_from_sint(F64, x1)
                } else {
                    this.b.ins().fcvt_from_uint(F64, x1)
                };
                let v = this.b.ins().scalar_to_vector(F64X2, f0);
                let v = this.b.ins().insertlane(v, f1, 1);
                this.vcast(v, I8X16)
            }
        });
    }

    /// Guarded native vector/scalar `FCVTZS` / `FCVTZU` (`2S` / `4S` / `2D` / `S` / `D`).
    pub(super) fn lift_vec_fp_to_int(&mut self, spec: VecFpCvtSpec) {
        let a = self.get_vec(spec.rn);
        let ctx_ok = self.fp_ctx_ok(true);
        let (lo_f64, hi_f64) = fcvt_range_f64(spec.double, spec.signed);
        let (ity, fty, sz, lo_bits, hi_bits) = if spec.double {
            (I64X2, F64X2, 3u8, lo_f64.to_bits(), hi_f64.to_bits())
        } else {
            (
                I32X4,
                F32X4,
                2u8,
                (lo_f64 as f32).to_bits() as u64,
                (hi_f64 as f32).to_bits() as u64,
            )
        };
        let lo_v = self.vconst_u128(fty, splat_lane_mask(sz, lo_bits));
        let hi_v = self.vconst_u128(fty, splat_lane_mask(sz, hi_bits));
        let af = self.vcast(a, fty);
        let ge_lo = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, af, lo_v);
        let lt_hi = self.b.ins().fcmp(FloatCC::LessThan, af, hi_v);
        let in_range = self.b.ins().band(ge_lo, lt_hi);
        let mut bad = self.b.ins().bnot(in_range);
        if spec.scalar && !spec.double {
            let mask = self.vconst_u128(ity, u32::MAX as u128);
            bad = self.b.ins().band(bad, mask);
        } else if spec.scalar || !spec.q {
            let mask = self.vconst_u128(ity, u64::MAX as u128);
            bad = self.b.ins().band(bad, mask);
        }
        let any_bad = self.b.ins().vany_true(bad);
        let lanes_ok = self.b.ins().icmp_imm_s(IntCC::Equal, any_bad, 0);
        let fast_ok = self.b.ins().band(ctx_ok, lanes_ok);

        self.emit_vec_fp_pre_guarded(spec.word, spec.rd, spec.rn, fast_ok, |this| {
            if spec.scalar {
                let lane0 = this.b.ins().extractlane(af, 0);
                let int_ty = if spec.double { I64 } else { I32 };
                let cvt = if spec.signed {
                    this.b.ins().fcvt_to_sint_sat(int_ty, lane0)
                } else {
                    this.b.ins().fcvt_to_uint_sat(int_ty, lane0)
                };
                let cvt64 = if spec.double {
                    cvt
                } else {
                    this.b.ins().uextend(I64, cvt)
                };
                let v64 = this.b.ins().scalar_to_vector(I64X2, cvt64);
                this.vcast(v64, I8X16)
            } else if !spec.double {
                let cvt = if spec.signed {
                    this.b.ins().fcvt_to_sint_sat(I32X4, af)
                } else {
                    this.b.ins().fcvt_to_uint_sat(I32X4, af)
                };
                this.finish_q(cvt, spec.q)
            } else {
                let f0 = this.b.ins().extractlane(af, 0);
                let f1 = this.b.ins().extractlane(af, 1);
                let c0 = if spec.signed {
                    this.b.ins().fcvt_to_sint_sat(I64, f0)
                } else {
                    this.b.ins().fcvt_to_uint_sat(I64, f0)
                };
                let c1 = if spec.signed {
                    this.b.ins().fcvt_to_sint_sat(I64, f1)
                } else {
                    this.b.ins().fcvt_to_uint_sat(I64, f1)
                };
                let v = this.b.ins().scalar_to_vector(I64X2, c0);
                let v = this.b.ins().insertlane(v, c1, 1);
                this.vcast(v, I8X16)
            }
        });
    }
}
