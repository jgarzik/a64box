//! Native Cranelift SIMD & bit-exact FP lifter for hot AArch64 AdvSIMD and
//! scalar floating-point instructions.
//!
//! Every encoding accepted by [`decode_lifted`] is strictly validated against
//! the same rules as `cpu::simd` so unallocated encodings always fall through
//! to T0 (`Fault::Undefined` before `Fault::FpDisabled`), and all lifted ops
//! only execute when `FLAG_FP_ENABLED` is set.

use super::common::{InsnPos, OFF_FPCR, OFF_FPSR, OFF_V0};
use super::lift::{HelperSig, LiftEnv, RegMask};
use super::{
    EXIT_FALLBACK, jit_fp_binary_slow, jit_fp_cmp_slow, jit_fp_cvt_slow, jit_fp_fma_slow,
    jit_fp_sqrt_slow, jit_simd_fp_slow,
};
use crate::cpu::decode::{FpBinary, FpUnary};
use crate::cpu::fp;
use crate::cpu::mmu::Access;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    ConstantData, InstBuilder, MemFlagsData, Type, Value,
    types::{F32, F32X4, F64, F64X2, I8, I8X16, I16, I16X8, I32, I32X4, I64, I64X2},
};

#[inline]
fn bits(word: u32, low: u32, count: u32) -> u32 {
    (word >> low) & ((1 << count) - 1)
}

#[inline]
fn bit(word: u32, n: u32) -> bool {
    (word >> n) & 1 != 0
}

#[inline]
fn vec_type(size: u8) -> Type {
    match size {
        0 => I8X16,
        1 => I16X8,
        2 => I32X4,
        _ => I64X2,
    }
}

/// Decoded subset of AdvSIMD instructions lifted natively into Cranelift IR.
#[derive(Clone, Copy)]
pub(super) enum SimdOp {
    /// Bitwise 3-same: AND, BIC, ORR, ORN, EOR, BSL, BIT, BIF.
    Bitwise {
        q: bool,
        u: bool,
        size: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Integer 3-same (elementwise or pairwise).
    Int3Same {
        q: bool,
        u: bool,
        scalar: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Integer 2-register misc: REV64/32/16, CNT, NOT, CM*#0, ABS, NEG, XTN/XTN2, SHLL.
    Int2Reg {
        q: bool,
        u: bool,
        scalar: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
    },
    /// Copy: DUP elem/scalar, DUP GPR, INS GPR, INS elem, UMOV, SMOV.
    Copy {
        q: bool,
        op: bool,
        scalar: bool,
        size: u8,
        index: u8,
        imm4: u8,
        rd: u8,
        rn: u8,
    },
    /// Modified immediate: MOVI, MVNI, ORR#imm, BIC#imm, FMOV#imm.
    Imm {
        q: bool,
        kind: ImmKind,
        value: u128,
        rd: u8,
    },
    /// Shift by immediate: SHL, SLI, USHR, SSHR, USRA, SSRA, SRI, SHRN/SHRN2, USHLL, SSHLL.
    ShiftImm {
        q: bool,
        u: bool,
        scalar: bool,
        size: u8,
        opcode: u8,
        amount: u8,
        rd: u8,
        rn: u8,
    },
    /// EXT Vd, Vn, Vm, #pos.
    Ext {
        q: bool,
        pos: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// UZP1/2, TRN1/2, ZIP1/2.
    Permute {
        q: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// TBL/TBX with 1..=4 table registers.
    Table {
        q: bool,
        extend: bool,
        tables: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Across-vector integer reductions: SMAXV, UMAXV, SMINV, UMINV, ADDV.
    Across {
        q: bool,
        u: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
    },
    /// Scalar pairwise integer ADD: ADDP Dd, Vn.2D.
    ScalarAddp { rd: u8, rn: u8 },
    /// Integer 3-different widening: ADDL/SUBL/ADDW/SUBW/UMULL/SMULL/UMLAL/SMLAL/UMLSL/SMLSL.
    Int3Diff {
        q: bool,
        u: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Indexed integer MUL/MLA/MLS and UMULL/SMULL/UMLAL/SMLAL/UMLSL/SMLSL.
    IndexedInt {
        q: bool,
        u: bool,
        size: u8,
        opcode: u8,
        index: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Contiguous `LD1`/`ST1` with 1..=4 vector registers (`registers == 1`).
    LdSt1 {
        load: bool,
        q: bool,
        size: u8,
        repeats: u8,
        post_index: bool,
        rt: u8,
        rn: u8,
        rm: u8,
    },
    /// Interleaved 2-register `LD2`/`ST2` (`registers == 2`, `repeats == 1`).
    LdSt2 {
        load: bool,
        q: bool,
        size: u8,
        post_index: bool,
        rt: u8,
        rn: u8,
        rm: u8,
    },
    /// Single-structure single-lane `LD1`/`ST1 {Vt.<T>}[lane]` (`registers == 1`).
    LdSt1Lane {
        load: bool,
        size: u8,
        lane: u8,
        post_index: bool,
        rt: u8,
        rn: u8,
        rm: u8,
    },
    /// Replicating `LD1R {Vt.<T>}, [Xn]` (optional post-index).
    Ld1r {
        q: bool,
        size: u8,
        post_index: bool,
        rt: u8,
        rn: u8,
        rm: u8,
    },
    /// Vector/scalar FP 2-reg: `FABS`/`FNEG` (bit-exact), `FSQRT`, `SCVTF`/`UCVTF`,
    /// and `FCVTZS`/`FCVTZU` (guarded native SSE/AVX).
    VecFp2Reg {
        word: u32,
        q: bool,
        scalar: bool,
        double: bool,
        kind: VecFpUnaryKind,
        rd: u8,
        rn: u8,
    },
    /// Vector `FADD` / `FSUB` / `FMUL` / `FDIV` / `FMLA` / `FMLS` (guarded native SSE/FMA).
    VecFp3Same {
        word: u32,
        q: bool,
        double: bool,
        kind: VecFpBinKind,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Vector indexed `FMUL` / `FMLA` / `FMLS` by element (guarded native SSE/FMA).
    VecFpIndexed {
        word: u32,
        q: bool,
        double: bool,
        kind: VecFpBinKind,
        index: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VecFpUnaryKind {
    Abs,
    Neg,
    Sqrt,
    Scvtf,
    Ucvtf,
    Fcvtzs,
    Fcvtzu,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VecFpBinKind {
    Add,
    Sub,
    Mul,
    Div,
    Mla,
    Mls,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ImmKind {
    Mov,
    Orr,
    Bic,
}

/// Returns `true` when `op` is a guarded vector FP op that queries `fp_ctx_ok`.
#[inline]
pub(super) fn uses_fp_ctx(op: SimdOp) -> bool {
    matches!(
        op,
        SimdOp::VecFp2Reg {
            kind: VecFpUnaryKind::Sqrt
                | VecFpUnaryKind::Scvtf
                | VecFpUnaryKind::Ucvtf
                | VecFpUnaryKind::Fcvtzs
                | VecFpUnaryKind::Fcvtzu,
            ..
        } | SimdOp::VecFp3Same { .. }
            | SimdOp::VecFpIndexed { .. }
    )
}

/// Decodes `word` if it is a valid AdvSIMD instruction supported by this lifter.
/// Any unallocated or unsupported encoding returns `None` so T0 handles it.
pub(super) fn decode_lifted(word: u32) -> Option<SimdOp> {
    // Structure load/store (`LD1`/`ST1` contiguous 1..=4 registers, `LD2`/`ST2`
    // 2-register interleaved, single-lane `LD1`/`ST1`, and `LD1R`).
    if word & 0xbe00_0000 == 0x0c00_0000 {
        let post_index = bit(word, 23);
        let rm = bits(word, 16, 5) as u8;
        if !post_index && rm != 0 {
            return None;
        }
        let q = bit(word, 30);
        let load = bit(word, 22);
        let size = bits(word, 10, 2) as u8;
        let rt = bits(word, 0, 5) as u8;
        let rn = bits(word, 5, 5) as u8;
        if bit(word, 24) {
            // Single-structure 1-register forms (`registers == 1`: R=0, S_reg=0):
            // replicating `LD1R` or single-lane `LD1`/`ST1`.
            let s = bits(word, 12, 1);
            let registers = (bits(word, 13, 1) << 1) | bits(word, 21, 1);
            if registers != 0 {
                return None;
            }
            let op = bits(word, 14, 2);
            if op == 3 {
                if load && s == 0 {
                    return Some(SimdOp::Ld1r {
                        q,
                        size,
                        post_index,
                        rt,
                        rn,
                        rm,
                    });
                }
                return None;
            }
            let position = ((q as u32) << 3) | (s << 2) | (size as u32);
            let (elem_size, lane) = match op {
                0 => (0u8, position as u8),
                1 if size & 1 == 0 => (1u8, (position >> 1) as u8),
                2 if size == 0 => (2u8, (position >> 2) as u8),
                2 if size == 1 && s == 0 => (3u8, (position >> 3) as u8),
                _ => return None,
            };
            return Some(SimdOp::LdSt1Lane {
                load,
                size: elem_size,
                lane,
                post_index,
                rt,
                rn,
                rm,
            });
        }
        if bit(word, 21) {
            return None;
        }
        match bits(word, 12, 4) {
            0b1000 => {
                // `LD2`/`ST2` (`size == 3 && !q` is UNDEFINED per ARMv8).
                if size == 3 && !q {
                    return None;
                }
                return Some(SimdOp::LdSt2 {
                    load,
                    q,
                    size,
                    post_index,
                    rt,
                    rn,
                    rm,
                });
            }
            opcode => {
                let repeats = match opcode {
                    0b0111 => 1u8,
                    0b1010 => 2u8,
                    0b0110 => 3u8,
                    0b0010 => 4u8,
                    _ => return None,
                };
                return Some(SimdOp::LdSt1 {
                    load,
                    q,
                    size,
                    repeats,
                    post_index,
                    rt,
                    rn,
                    rm,
                });
            }
        }
    }

    let scalar = bit(word, 28);
    if bit(word, 31) || (scalar && !bit(word, 30)) {
        return None;
    }
    let q = bit(word, 30);
    let u = bit(word, 29);
    let rd = bits(word, 0, 5) as u8;
    let rn = bits(word, 5, 5) as u8;
    let rm = bits(word, 16, 5) as u8;

    if bit(word, 24) {
        if !bit(word, 10) {
            // Indexed element (integer or vector FP).
            if scalar {
                return None;
            }
            let size = bits(word, 22, 2) as u8;
            let opcode = bits(word, 12, 4) as u8;
            let (l, m, h) = (bits(word, 21, 1), bits(word, 20, 1), bits(word, 11, 1));
            // Vector FP indexed: FMLA(0001), FMLS(0101), FMUL(1001) with u=0.
            if !u && matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
                let (double, index) = match size {
                    2 => (false, ((h << 1) | l) as u8),
                    3 if l == 0 && q => (true, h as u8),
                    _ => return None,
                };
                let kind = match opcode {
                    0b0001 => VecFpBinKind::Mla,
                    0b0101 => VecFpBinKind::Mls,
                    _ => VecFpBinKind::Mul,
                };
                return Some(SimdOp::VecFpIndexed {
                    word,
                    q,
                    double,
                    kind,
                    index,
                    rd,
                    rn,
                    rm,
                });
            }
            if size == 0 || size == 3 {
                return None;
            }
            let (elem_rm, index) = if size == 1 {
                ((bits(word, 16, 4)) as u8, ((h << 2) | (l << 1) | m) as u8)
            } else {
                (bits(word, 16, 5) as u8, ((h << 1) | l) as u8)
            };
            let ok = match (opcode, u) {
                // MLA (u=1), MLS (u=1), MUL (u=0)
                (0b0000 | 0b0100, true) | (0b1000, false) => true,
                // SMLAL/UMLAL, SMLSL/UMLSL, SMULL/UMULL
                (0b0010 | 0b0110 | 0b1010, _) => true,
                _ => false,
            };
            if !ok {
                return None;
            }
            return Some(SimdOp::IndexedInt {
                q,
                u,
                size,
                opcode,
                index,
                rd,
                rn,
                rm: elem_rm,
            });
        } else if bits(word, 19, 5) == 0 {
            // Modified immediate.
            if scalar {
                return None;
            }
            let op = u;
            let cmode = bits(word, 12, 4);
            let imm8 = (bits(word, 16, 3) << 5 | bits(word, 5, 5)) as u64;
            if bit(word, 11) || (cmode == 15 && op && !q) {
                return None;
            }
            let repeat =
                |value: u64, width: u32| (0..64 / width).fold(0, |v, i| v | (value << (i * width)));
            let raw = match cmode >> 1 {
                0..=3 => repeat(imm8 << (8 * (cmode >> 1)), 32),
                4 | 5 => repeat(imm8 << (8 * ((cmode >> 1) & 1)), 16),
                6 if cmode & 1 == 0 => repeat((imm8 << 8) | 0xff, 32),
                6 => repeat((imm8 << 16) | 0xffff, 32),
                _ => match (cmode & 1, op) {
                    (0, false) => repeat(imm8, 8),
                    (0, true) => (0..8).fold(0, |v, i| v | (((imm8 >> i) & 1) * 0xff) << (8 * i)),
                    (_, false) => repeat(fp::expand_immediate(imm8 as u8, false), 32),
                    (_, true) => fp::expand_immediate(imm8 as u8, true),
                },
            };
            let full = if q {
                (raw as u128) | ((raw as u128) << 64)
            } else {
                raw as u128
            };
            let qmask = if q { u128::MAX } else { u64::MAX as u128 };
            let (kind, value) = match (cmode, op) {
                (14 | 15, _) | (12 | 13, false) => (ImmKind::Mov, full),
                (12 | 13, true) => (ImmKind::Mov, !full & qmask),
                (_, false) if cmode & 1 == 0 => (ImmKind::Mov, full),
                (_, true) if cmode & 1 == 0 => (ImmKind::Mov, !full & qmask),
                (_, false) => (ImmKind::Orr, full),
                (_, true) => (ImmKind::Bic, full),
            };
            return Some(SimdOp::Imm { q, kind, value, rd });
        } else {
            // Shift by immediate.
            if bit(word, 23) {
                return None;
            }
            let immh = bits(word, 19, 4);
            let opcode = bits(word, 11, 5) as u8;
            let amount = bits(word, 16, 7) as u8;
            let size = (31 - immh.leading_zeros()) as u8;
            let same_width = if scalar { size == 3 } else { size < 3 || q };
            let ok = match opcode {
                // SSHR, USHR, SSRA, USRA, SRSHR, URSHR, SRSRA, URSRA
                0b00000 | 0b00010 | 0b00100 | 0b00110 => same_width,
                // SRI
                0b01000 => same_width && u,
                // SHL, SLI
                0b01010 => same_width,
                // SHRN, RSHRN, SQSHRUN, SQRSHRUN, SQSHRN, UQSHRN, SQRSHRN, UQRSHRN
                0b10000..=0b10011 => size < 3 && (!scalar || u || opcode >= 0b10010),
                // SSHLL, USHLL
                0b10100 => !scalar && size < 3,
                _ => false,
            };
            if !ok {
                return None;
            }
            return Some(SimdOp::ShiftImm {
                q,
                u,
                scalar,
                size,
                opcode,
                amount,
                rd,
                rn,
            });
        }
    } else if bit(word, 21) {
        let size = bits(word, 22, 2) as u8;
        match (bits(word, 10, 2), bits(word, 17, 5)) {
            (0b00, _) => {
                // Three-different (widening integer).
                if scalar || size >= 3 {
                    return None;
                }
                let opcode = bits(word, 12, 4) as u8;
                // ADDL(0), ADDW(1), SUBL(2), SUBW(3), ADDHN/RADDHN(4), SABAL/UABAL(5),
                // SUBHN/RSUBHN(6), SABDL/UABDL(7), SMLAL/UMLAL(8), SMLSL/UMLSL(10), SMULL/UMULL(12).
                if !matches!(
                    opcode,
                    0b0000
                        | 0b0001
                        | 0b0010
                        | 0b0011
                        | 0b0100
                        | 0b0101
                        | 0b0110
                        | 0b0111
                        | 0b1000
                        | 0b1010
                        | 0b1100
                ) {
                    return None;
                }
                return Some(SimdOp::Int3Diff {
                    q,
                    u,
                    size,
                    opcode,
                    rd,
                    rn,
                    rm,
                });
            }
            (0b10, 0b10000) => {
                // Two-register misc.
                let opcode = bits(word, 12, 5) as u8;
                let fits = scalar || size < 3 || q;
                let compare_form = if scalar { size == 3 } else { fits };
                let ok = match opcode {
                    // REV64 / REV32 / REV16
                    0b00000 | 0b00001 if !scalar => {
                        let container = match (opcode, u) {
                            (0, false) => 3,
                            (0, true) => 2,
                            (1, false) => 1,
                            _ => return None,
                        };
                        size < container
                    }
                    // SADDLP / UADDLP (00010) and SADALP / UADALP (00110)
                    0b00010 | 0b00110 => !scalar && size < 3,
                    // CNT (u=0, size=0) and NOT (u=1, size=0)
                    0b00101 if !scalar => size == 0,
                    // CMGT/CMGE/CMEQ/CMLE/CMLT #0, ABS, NEG
                    0b01000 | 0b01001 | 0b01011 => compare_form,
                    0b01010 => compare_form && !u,
                    // XTN, SQXTUN, SQXTN, UQXTN (scalar and vector)
                    0b10010 | 0b10100 => size < 3 && (!scalar || u || opcode == 0b10100),
                    // SHLL
                    0b10011 => !scalar && u && size < 3,
                    _ => false,
                };
                if ok {
                    return Some(SimdOp::Int2Reg {
                        q,
                        u,
                        scalar,
                        size,
                        opcode,
                        rd,
                        rn,
                    });
                }
                // Vector/scalar FP 2-reg: FABS/FNEG, FSQRT, SCVTF/UCVTF, FCVTZS/FCVTZU.
                let high = bit(word, 23);
                let double = bit(word, 22);
                let fp_fits = scalar || q || !double;
                if fp_fits {
                    let kind = match (high, opcode, u) {
                        (true, 0b01111, false) if !scalar => Some(VecFpUnaryKind::Abs),
                        (true, 0b01111, true) if !scalar => Some(VecFpUnaryKind::Neg),
                        (true, 0b11111, true) if !scalar => Some(VecFpUnaryKind::Sqrt),
                        (false, 0b11101, false) => Some(VecFpUnaryKind::Scvtf),
                        (false, 0b11101, true) => Some(VecFpUnaryKind::Ucvtf),
                        (true, 0b11011, false) => Some(VecFpUnaryKind::Fcvtzs),
                        (true, 0b11011, true) => Some(VecFpUnaryKind::Fcvtzu),
                        _ => None,
                    };
                    if let Some(kind) = kind {
                        return Some(SimdOp::VecFp2Reg {
                            word,
                            q,
                            scalar,
                            double,
                            kind,
                            rd,
                            rn,
                        });
                    }
                }
                return None;
            }
            (0b10, 0b11000) if scalar => {
                // Scalar pairwise ADDP Dd, Vn.2D.
                let opcode = bits(word, 12, 5);
                if !u && opcode == 0b11011 && size == 3 {
                    return Some(SimdOp::ScalarAddp { rd, rn });
                }
                return None;
            }
            (0b10, 0b11000) => {
                // Across-vector reductions: SADDLV/UADDLV(00011), SMAXV/UMAXV(01010),
                // SMINV/UMINV(11010), ADDV(11011, !u).
                let opcode = bits(word, 12, 5) as u8;
                if size == 3 || (size == 2 && !q) {
                    return None;
                }
                if matches!(opcode, 0b00011 | 0b01010 | 0b11010) || (opcode == 0b11011 && !u) {
                    return Some(SimdOp::Across {
                        q,
                        u,
                        size,
                        opcode,
                        rd,
                        rn,
                    });
                }
                return None;
            }
            (0b10, _) => return None,
            _ => {
                // Three-same.
                if !bit(word, 10) {
                    return None;
                }
                let opcode = bits(word, 11, 5) as u8;
                if opcode >= 0b11000 {
                    // Vector FP three-same (non-scalar, non-pairwise):
                    // FMLA, FMLS, FADD, FSUB, FMUL, FDIV.
                    if scalar {
                        return None;
                    }
                    let minus = bit(word, 23);
                    let double = bit(word, 22);
                    if !q && double {
                        return None;
                    }
                    let fp_op = opcode & 7;
                    let kind = match (u, minus, fp_op) {
                        (false, false, 1) => VecFpBinKind::Mla,
                        (false, true, 1) => VecFpBinKind::Mls,
                        (false, false, 2) => VecFpBinKind::Add,
                        (false, true, 2) => VecFpBinKind::Sub,
                        (true, false, 3) => VecFpBinKind::Mul,
                        (true, false, 7) => VecFpBinKind::Div,
                        _ => return None,
                    };
                    return Some(SimdOp::VecFp3Same {
                        word,
                        q,
                        double,
                        kind,
                        rd,
                        rn,
                        rm,
                    });
                }
                // Bitwise group.
                if opcode == 0b00011 {
                    if scalar {
                        return None;
                    }
                    return Some(SimdOp::Bitwise {
                        q,
                        u,
                        size,
                        rd,
                        rn,
                        rm,
                    });
                }
                if !scalar && size == 3 && !q {
                    return None;
                }
                let ok = match opcode {
                    // SQADD/UQADD(00001), SQSUB/UQSUB(00101): all sizes, scalar or vector.
                    0b00001 | 0b00101 => true,
                    // CMGT/CMHI(00110), CMGE/CMHS(00111), SSHL/USHL(01000),
                    // ADD/SUB(10000), CMTST/CMEQ(10001)
                    0b00110 | 0b00111 | 0b01000 | 0b10000 | 0b10001 => !scalar || size == 3,
                    // SHADD/UHADD(00000), SRHADD/URHADD(00010), SMAX/UMAX(01100),
                    // SMIN/UMIN(01101), SABD/UABD(01110), SABA/UABA(01111), MLA/MLS(10010),
                    // SMAXP/UMAXP(10100), SMINP/UMINP(10101)
                    0b00000 | 0b00010 | 0b01100 | 0b01101 | 0b01110 | 0b01111 | 0b10010
                    | 0b10100 | 0b10101 => !scalar && size < 3,
                    // MUL (u=0 only; u=1 is PMUL)
                    0b10011 => !scalar && !u && size < 3,
                    // ADDP
                    0b10111 => !scalar && !u,
                    _ => false,
                };
                if !ok {
                    return None;
                }
                return Some(SimdOp::Int3Same {
                    q,
                    u,
                    scalar,
                    size,
                    opcode,
                    rd,
                    rn,
                    rm,
                });
            }
        }
    } else if bits(word, 22, 2) == 0 && !bit(word, 15) && bit(word, 10) {
        // Copy: DUP, INS, UMOV, SMOV.
        let imm5 = bits(word, 16, 5);
        let imm4 = bits(word, 11, 4) as u8;
        let size = imm5.trailing_zeros() as u8;
        if size > 3 {
            return None;
        }
        let index = (imm5 >> (size + 1)) as u8;
        let op = u;
        let valid = if scalar {
            !op && imm4 == 0
        } else if op {
            q
        } else {
            let fits = size < 3 || q;
            match imm4 {
                0b0000 | 0b0001 => fits,
                0b0011 => q,
                0b0101 => size < 2 + q as u8,
                0b0111 => {
                    if q {
                        size == 3
                    } else {
                        size < 3
                    }
                }
                _ => false,
            }
        };
        if !valid {
            return None;
        }
        return Some(SimdOp::Copy {
            q,
            op,
            scalar,
            size,
            index,
            imm4,
            rd,
            rn,
        });
    } else if !scalar && !bit(word, 15) {
        let size = bits(word, 22, 2) as u8;
        match (bit(word, 29), bits(word, 10, 2)) {
            (false, 0b00) => {
                // TBL/TBX (1..=4 register tables).
                if size != 0 {
                    return None;
                }
                return Some(SimdOp::Table {
                    q,
                    extend: bit(word, 12),
                    tables: bits(word, 13, 2) as u8 + 1,
                    rd,
                    rn,
                    rm,
                });
            }
            (false, 0b10) => {
                // UZP/TRN/ZIP.
                let opcode = bits(word, 12, 3) as u8;
                if (size == 3 && !q) || (opcode & 3 == 0) {
                    return None;
                }
                return Some(SimdOp::Permute {
                    q,
                    size,
                    opcode,
                    rd,
                    rn,
                    rm,
                });
            }
            (true, 0b00 | 0b10) => {
                // EXT.
                let pos = bits(word, 11, 4) as u8;
                if size != 0 || (!q && pos >= 8) {
                    return None;
                }
                return Some(SimdOp::Ext { q, pos, rd, rn, rm });
            }
            _ => return None,
        }
    }
    None
}

/// Records all GPR, SP, and vector registers read/written by `op`.
pub(super) fn scan_simd_regs(op: SimdOp, read: &mut RegMask, write: &mut RegMask) {
    match op {
        SimdOp::Bitwise {
            u,
            size,
            rd,
            rn,
            rm,
            ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if u && size != 0 {
                // BSL, BIT, BIF read destination register.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Int3Same {
            opcode, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if matches!(opcode, 0b01111 | 0b10010) {
                // SABA / UABA / MLA / MLS accumulate into rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Int2Reg {
            q,
            scalar,
            opcode,
            rd,
            rn,
            ..
        } => {
            read.add_vec(rn);
            if opcode == 0b00110 || (matches!(opcode, 0b10010 | 0b10100) && !scalar && q) {
                // SADALP/UADALP accumulate into rd; *XTN2/*XTUN2 preserve low 64 bits of rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Copy {
            op,
            scalar,
            imm4,
            rd,
            rn,
            ..
        } => {
            if scalar {
                read.add_vec(rn);
                write.add_vec(rd);
            } else if op {
                // INS Vd[idx], Vn[idx2]
                read.add_vec(rn);
                read.add_vec(rd);
                write.add_vec(rd);
            } else {
                match imm4 {
                    0b0000 => {
                        read.add_vec(rn);
                        write.add_vec(rd);
                    }
                    0b0001 => {
                        read.add_gpr(rn);
                        write.add_vec(rd);
                    }
                    0b0011 => {
                        read.add_gpr(rn);
                        read.add_vec(rd);
                        write.add_vec(rd);
                    }
                    _ => {
                        // SMOV / UMOV
                        read.add_vec(rn);
                        write.add_gpr(rd);
                    }
                }
            }
        }
        SimdOp::Imm { kind, rd, .. } => {
            if kind != ImmKind::Mov {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::ShiftImm {
            q,
            u,
            scalar,
            opcode,
            rd,
            rn,
            ..
        } => {
            read.add_vec(rn);
            let reads_rd = matches!(opcode, 0b00010 | 0b00110 | 0b01000)
                || (opcode == 0b01010 && u)
                || (matches!(opcode, 0b10000..=0b10011) && !scalar && q);
            if reads_rd {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Ext { rd, rn, rm, .. } | SimdOp::Permute { rd, rn, rm, .. } => {
            read.add_vec(rn);
            read.add_vec(rm);
            write.add_vec(rd);
        }
        SimdOp::Table {
            extend,
            tables,
            rd,
            rn,
            rm,
            ..
        } => {
            for t in 0..tables {
                read.add_vec((rn + t) & 31);
            }
            read.add_vec(rm);
            if extend {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Across { rd, rn, .. } | SimdOp::ScalarAddp { rd, rn } => {
            read.add_vec(rn);
            write.add_vec(rd);
        }
        SimdOp::Int3Diff {
            q,
            opcode,
            rd,
            rn,
            rm,
            ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if matches!(opcode, 0b0101 | 0b1000 | 0b1010)
                || (matches!(opcode, 0b0100 | 0b0110) && q)
            {
                // SABAL/UABAL/SMLAL/UMLAL/SMLSL/UMLSL accumulate into rd;
                // ADDHN2/RADDHN2/SUBHN2/RSUBHN2 preserve low 64 bits of rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::IndexedInt {
            opcode, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if matches!(opcode, 0b0000 | 0b0100 | 0b0010 | 0b0110) {
                // MLA/MLS/MLAL/MLSL accumulate into rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::LdSt1 {
            load,
            repeats,
            post_index,
            rt,
            rn,
            rm,
            ..
        } => {
            read.add_gpr_sp(rn);
            if post_index {
                write.add_gpr_sp(rn);
                if rm < 31 {
                    read.add_gpr(rm);
                }
            }
            for i in 0..repeats {
                let r = (rt + i) & 31;
                if load {
                    write.add_vec(r);
                } else {
                    read.add_vec(r);
                }
            }
        }
        SimdOp::LdSt2 {
            load,
            post_index,
            rt,
            rn,
            rm,
            ..
        } => {
            read.add_gpr_sp(rn);
            if post_index {
                write.add_gpr_sp(rn);
                if rm < 31 {
                    read.add_gpr(rm);
                }
            }
            for i in 0..2u8 {
                let r = (rt + i) & 31;
                if load {
                    write.add_vec(r);
                } else {
                    read.add_vec(r);
                }
            }
        }
        SimdOp::LdSt1Lane {
            load,
            post_index,
            rt,
            rn,
            rm,
            ..
        } => {
            read.add_gpr_sp(rn);
            if post_index {
                write.add_gpr_sp(rn);
                if rm < 31 {
                    read.add_gpr(rm);
                }
            }
            // Single-lane LD1 preserves all other lanes of `rt`, so both load and store read it.
            read.add_vec(rt);
            if load {
                write.add_vec(rt);
            }
        }
        SimdOp::Ld1r {
            post_index,
            rt,
            rn,
            rm,
            ..
        } => {
            read.add_gpr_sp(rn);
            if post_index {
                write.add_gpr_sp(rn);
                if rm < 31 {
                    read.add_gpr(rm);
                }
            }
            write.add_vec(rt);
        }
        SimdOp::VecFp2Reg { rd, rn, .. } => {
            read.add_vec(rn);
            write.add_vec(rd);
        }
        SimdOp::VecFp3Same {
            kind, rd, rn, rm, ..
        }
        | SimdOp::VecFpIndexed {
            kind, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if matches!(kind, VecFpBinKind::Mla | VecFpBinKind::Mls) {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
    }
}

impl LiftEnv<'_> {
    /// Emits a 128-bit vector constant of type `ty`, reusing cached Cranelift
    /// constant handles to avoid repeated `ConstantData` heap allocations.
    #[inline]
    pub(super) fn vconst_u128(&mut self, ty: Type, val: u128) -> Value {
        let h = self.intern_vconst(val);
        self.b.ins().vconst(ty, h)
    }

    /// Directly loads `cpu.arch.v[r]` without updating SSA `v_vars[r]`.
    #[inline]
    fn load_vec_from_cpu(&mut self, r: u8) -> Value {
        self.b.ins().load(
            I8X16,
            MemFlagsData::trusted(),
            self.cpu_ptr,
            OFF_V0 + ((r & 31) as i32) * 16,
        )
    }

    /// Emits a zero vector of type `ty`.
    #[inline]
    pub(super) fn vzero(&mut self, ty: Type) -> Value {
        self.vconst_u128(ty, 0)
    }

    /// Bitcasts a 128-bit vector value to `ty` (no-op if already `ty`).
    #[inline]
    pub(super) fn vcast(&mut self, val: Value, ty: Type) -> Value {
        if self.b.func.dfg.value_type(val) == ty {
            val
        } else {
            self.b.ins().bitcast(ty, MemFlagsData::new(), val)
        }
    }

    /// Zeroes bits `[127:64]` of an `I8X16` vector (for `Q == 0` / 64-bit forms).
    #[inline]
    pub(super) fn vzero_high64(&mut self, val: Value) -> Value {
        let v64 = self.vcast(val, I64X2);
        let lo = self.b.ins().extractlane(v64, 0);
        let z = self.b.ins().scalar_to_vector(I64X2, lo);
        self.vcast(z, I8X16)
    }

    /// Masks result to low 64 bits when `!q`, otherwise returns `val` as `I8X16`.
    #[inline]
    fn finish_q(&mut self, val: Value, q: bool) -> Value {
        let v = self.vcast(val, I8X16);
        if q { v } else { self.vzero_high64(v) }
    }

    /// Emits a 16-byte Cranelift `shuffle(a, b, mask)` on `I8X16` values.
    #[inline]
    fn vshuffle(&mut self, a: Value, b: Value, mask: [u8; 16]) -> Value {
        let a = self.vcast(a, I8X16);
        let b = self.vcast(b, I8X16);
        let imm = self
            .b
            .func
            .dfg
            .immediates
            .push(ConstantData::from(mask.as_slice()));
        self.b.ins().shuffle(a, b, imm)
    }

    /// Places a 64-bit narrowed result `narrow_lo` into low (`!q`) or high (`q`)
    /// half of `rd` (matching `simd::narrowed`).
    fn emit_narrowed(&mut self, rd: u8, narrow_lo: Value, q: bool) -> Value {
        if !q {
            self.vzero_high64(narrow_lo)
        } else {
            let d = self.get_vec(rd);
            let d64 = self.vcast(d, I64X2);
            let n64 = self.vcast(narrow_lo, I64X2);
            let hi = self.b.ins().extractlane(n64, 0);
            let merged = self.b.ins().insertlane(d64, hi, 1);
            self.vcast(merged, I8X16)
        }
    }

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
        let src = self.get_vec(rn);
        let v64 = self.vcast(src, I64X2);
        let raw = self.b.ins().extractlane(v64, 0);
        let val = if double {
            raw
        } else {
            let lo32 = self.b.ins().ireduce(I32, raw);
            self.b.ins().uextend(I64, lo32)
        };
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
        let trimmed = if double {
            chosen
        } else {
            let lo32 = self.b.ins().ireduce(I32, chosen);
            self.b.ins().uextend(I64, lo32)
        };
        let out64 = self.b.ins().scalar_to_vector(I64X2, trimmed);
        let out = self.vcast(out64, I8X16);
        self.set_vec(rd, out);
    }

    /// Lifts any `SimdOp` decoded by [`decode_lifted`].
    /// Lane-wise integer vector multiply across `I8X16`/`I16X8`/`I32X4`.
    /// Cranelift's x86-64 ISLE backend implements `imul` for `I16X8`/`I32X4`/
    /// `I64X2` only, so `size == 0` (`I8X16`) widens low/high halves to `I16X8`,
    /// multiplies via `pmullw`, and repacks the low bytes with one shuffle.
    fn emit_imul_vec(&mut self, av: Value, bv: Value, size: u8) -> Value {
        if size == 0 {
            let a_lo = self.b.ins().uwiden_low(av);
            let b_lo = self.b.ins().uwiden_low(bv);
            let p_lo = self.b.ins().imul(a_lo, b_lo);
            let a_hi = self.b.ins().uwiden_high(av);
            let b_hi = self.b.ins().uwiden_high(bv);
            let p_hi = self.b.ins().imul(a_hi, b_hi);
            let p_lo_b = self.vcast(p_lo, I8X16);
            let p_hi_b = self.vcast(p_hi, I8X16);
            self.vshuffle(
                p_lo_b,
                p_hi_b,
                [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30],
            )
        } else {
            self.b.ins().imul(av, bv)
        }
    }

    pub(super) fn lift_simd(&mut self, op: SimdOp, pos: InsnPos) {
        match op {
            SimdOp::Bitwise {
                q,
                u,
                size,
                rd,
                rn,
                rm,
            } => {
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let res = match (u, size) {
                    (false, 0) => self.b.ins().band(a, b),
                    (false, 1) => self.b.ins().band_not(a, b),
                    (false, 2) => self.b.ins().bor(a, b),
                    (false, _) => {
                        let nb = self.b.ins().bnot(b);
                        self.b.ins().bor(a, nb)
                    }
                    (true, 0) => self.b.ins().bxor(a, b),
                    (true, 1) => {
                        // BSL: d ? a : b
                        let d = self.get_vec(rd);
                        self.b.ins().bitselect(d, a, b)
                    }
                    (true, 2) => {
                        // BIT: b ? a : d
                        let d = self.get_vec(rd);
                        self.b.ins().bitselect(b, a, d)
                    }
                    (true, _) => {
                        // BIF: b ? d : a
                        let d = self.get_vec(rd);
                        self.b.ins().bitselect(b, d, a)
                    }
                };
                let out = self.finish_q(res, q);
                self.set_vec(rd, out);
            }
            SimdOp::Int3Same {
                q,
                u,
                scalar,
                size,
                opcode,
                rd,
                rn,
                rm,
            } => {
                if matches!(opcode, 0b00001 | 0b00101) {
                    let sub = opcode == 0b00101;
                    let ty = vec_type(size);
                    let a = self.get_vec(rn);
                    let b = self.get_vec(rm);
                    let av = self.vcast(a, ty);
                    let bv = self.vcast(b, ty);
                    let out = if scalar {
                        self.emit_sat_add_sub_scalar(u, sub, size, av, bv)
                    } else {
                        self.emit_sat_add_sub_vec(q, u, sub, size, av, bv)
                    };
                    self.set_vec(rd, out);
                    return;
                }
                let ty = vec_type(size);
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let av = self.vcast(a, ty);
                let bv = self.vcast(b, ty);
                let res = match opcode {
                    // SHADD / UHADD: (a & b) + ((a ^ b) >> 1) (exact, overflow-free)
                    0b00000 => {
                        let width = 8u32 << size;
                        let and = self.b.ins().band(av, bv);
                        let xor = self.b.ins().bxor(av, bv);
                        let half = self.emit_vec_shr(xor, ty, width, 1, u);
                        self.b.ins().iadd(and, half)
                    }
                    // SRHADD / URHADD: (a | b) - ((a ^ b) >> 1) (exact, overflow-free)
                    0b00010 => {
                        let width = 8u32 << size;
                        let or = self.b.ins().bor(av, bv);
                        let xor = self.b.ins().bxor(av, bv);
                        let half = self.emit_vec_shr(xor, ty, width, 1, u);
                        self.b.ins().isub(or, half)
                    }
                    // CMGT / CMHI
                    0b00110 => {
                        let cc = if u {
                            IntCC::UnsignedGreaterThan
                        } else {
                            IntCC::SignedGreaterThan
                        };
                        self.b.ins().icmp(cc, av, bv)
                    }
                    // CMGE / CMHS
                    0b00111 => {
                        let cc = if u {
                            IntCC::UnsignedGreaterThanOrEqual
                        } else {
                            IntCC::SignedGreaterThanOrEqual
                        };
                        self.b.ins().icmp(cc, av, bv)
                    }
                    // SSHL / USHL (variable signed/unsigned lane shift by signed low byte of b)
                    0b01000 => self.emit_var_shift(u, scalar, size, av, bv),
                    // SMAX / UMAX
                    0b01100 => {
                        if u {
                            self.b.ins().umax(av, bv)
                        } else {
                            self.b.ins().smax(av, bv)
                        }
                    }
                    // SMIN / UMIN
                    0b01101 => {
                        if u {
                            self.b.ins().umin(av, bv)
                        } else {
                            self.b.ins().smin(av, bv)
                        }
                    }
                    // SABD / UABD (01110) and SABA / UABA (01111)
                    0b01110 | 0b01111 => {
                        let (mx, mn) = if u {
                            (self.b.ins().umax(av, bv), self.b.ins().umin(av, bv))
                        } else {
                            (self.b.ins().smax(av, bv), self.b.ins().smin(av, bv))
                        };
                        let diff = self.b.ins().isub(mx, mn);
                        if opcode == 0b01111 {
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            self.b.ins().iadd(dv, diff)
                        } else {
                            diff
                        }
                    }
                    // ADD / SUB
                    0b10000 => {
                        if u {
                            self.b.ins().isub(av, bv)
                        } else {
                            self.b.ins().iadd(av, bv)
                        }
                    }
                    // CMEQ / CMTST
                    0b10001 => {
                        if u {
                            self.b.ins().icmp(IntCC::Equal, av, bv)
                        } else {
                            let and = self.b.ins().band(av, bv);
                            let z = self.vzero(ty);
                            self.b.ins().icmp(IntCC::NotEqual, and, z)
                        }
                    }
                    // MLA / MLS
                    0b10010 => {
                        let d = self.get_vec(rd);
                        let dv = self.vcast(d, ty);
                        let prod = self.emit_imul_vec(av, bv, size);
                        if u {
                            self.b.ins().isub(dv, prod)
                        } else {
                            self.b.ins().iadd(dv, prod)
                        }
                    }
                    // MUL
                    0b10011 => self.emit_imul_vec(av, bv, size),
                    // SMAXP/UMAXP (10100), SMINP/UMINP (10101), ADDP (10111)
                    0b10100 | 0b10101 | 0b10111 => {
                        let (even_mask, odd_mask) = pairwise_masks(size, q);
                        let evens = self.vshuffle(a, b, even_mask);
                        let odds = self.vshuffle(a, b, odd_mask);
                        let ev = self.vcast(evens, ty);
                        let od = self.vcast(odds, ty);
                        match (opcode, u) {
                            (0b10100, false) => self.b.ins().smax(ev, od),
                            (0b10100, true) => self.b.ins().umax(ev, od),
                            (0b10101, false) => self.b.ins().smin(ev, od),
                            (0b10101, true) => self.b.ins().umin(ev, od),
                            _ => self.b.ins().iadd(ev, od),
                        }
                    }
                    _ => unreachable!("non-lifted Int3Same opcode"),
                };
                let out = self.finish_q(res, q && !scalar);
                self.set_vec(rd, out);
            }
            SimdOp::Int2Reg {
                q,
                u,
                scalar,
                size,
                opcode,
                rd,
                rn,
            } => {
                let a = self.get_vec(rn);
                let ty = vec_type(size);
                let out = match opcode {
                    // REV64 / REV32 / REV16
                    0b00000 | 0b00001 => {
                        let container = match (opcode, u) {
                            (0, false) => 3u8,
                            (0, true) => 2u8,
                            _ => 1u8,
                        };
                        let mask = rev_mask(size, container);
                        let r = self.vshuffle(a, a, mask);
                        self.finish_q(r, q)
                    }
                    // SADDLP / UADDLP (00010) and SADALP / UADALP (00110)
                    0b00010 | 0b00110 => {
                        let wide_ty = vec_type(size + 1);
                        let ev_bytes = self.vshuffle(a, a, permute_mask(size, true, 0b001));
                        let od_bytes = self.vshuffle(a, a, permute_mask(size, true, 0b101));
                        let ew = self.widen_half(ev_bytes, ty, u, false);
                        let ow = self.widen_half(od_bytes, ty, u, false);
                        let sum = self.b.ins().iadd(ew, ow);
                        let r = if opcode == 0b00110 {
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, wide_ty);
                            self.b.ins().iadd(dv, sum)
                        } else {
                            sum
                        };
                        self.finish_q(r, q)
                    }
                    // CNT / NOT
                    0b00101 => {
                        let r = if u {
                            self.b.ins().bnot(a)
                        } else {
                            self.b.ins().popcnt(a)
                        };
                        self.finish_q(r, q)
                    }
                    // CMGT/CMGE/CMEQ/CMLE/CMLT #0
                    0b01000..=0b01010 => {
                        let av = self.vcast(a, ty);
                        let z = self.vzero(ty);
                        let cc = match (opcode, u) {
                            (0b01000, false) => IntCC::SignedGreaterThan,
                            (0b01000, true) => IntCC::SignedGreaterThanOrEqual,
                            (0b01001, false) => IntCC::Equal,
                            (0b01001, true) => IntCC::SignedLessThanOrEqual,
                            _ => IntCC::SignedLessThan,
                        };
                        let r = self.b.ins().icmp(cc, av, z);
                        self.finish_q(r, q && !scalar)
                    }
                    // ABS / NEG
                    0b01011 => {
                        let av = self.vcast(a, ty);
                        let r = if u {
                            self.b.ins().ineg(av)
                        } else if size < 3 {
                            self.b.ins().iabs(av)
                        } else {
                            // 64-bit ABS: sign = a >> 63; (a ^ sign) - sign
                            let s63 = self.b.ins().iconst(I32, 63);
                            let sign = self.b.ins().sshr(av, s63);
                            let x = self.b.ins().bxor(av, sign);
                            self.b.ins().isub(x, sign)
                        };
                        self.finish_q(r, q && !scalar)
                    }
                    // XTN / SQXTUN / SQXTN / UQXTN (and *2 / scalar forms)
                    0b10010 | 0b10100 => {
                        if opcode == 0b10010 && !u {
                            let mask = xtn_mask(size);
                            let narrow = self.vshuffle(a, a, mask);
                            self.emit_narrowed(rd, narrow, q)
                        } else {
                            let wide_ty = vec_type(size + 1);
                            let av = self.vcast(a, wide_ty);
                            let src_unsigned = u && opcode == 0b10100;
                            self.emit_sat_narrow(rd, size, q, scalar, src_unsigned, u, av)
                        }
                    }
                    // SHLL: widen half(a, q) and shift left by lane width (8 << size).
                    0b10011 => {
                        let av = self.vcast(a, ty);
                        let widened = if q {
                            self.b.ins().uwiden_high(av)
                        } else {
                            self.b.ins().uwiden_low(av)
                        };
                        let sh = self.b.ins().iconst(I32, (8u32 << size) as i64);
                        let r = self.b.ins().ishl(widened, sh);
                        self.vcast(r, I8X16)
                    }
                    _ => unreachable!("non-lifted Int2Reg opcode"),
                };
                self.set_vec(rd, out);
            }
            SimdOp::Copy {
                q,
                op,
                scalar,
                size,
                index,
                imm4,
                rd,
                rn,
            } => {
                let ty = vec_type(size);
                if scalar {
                    // DUP scalar element into lane 0, zero upper bits.
                    let a = self.get_vec(rn);
                    let av = self.vcast(a, ty);
                    let elem = self.b.ins().extractlane(av, index);
                    let elem64 = if size == 3 {
                        elem
                    } else {
                        self.b.ins().uextend(I64, elem)
                    };
                    let v64 = self.b.ins().scalar_to_vector(I64X2, elem64);
                    let out = self.vcast(v64, I8X16);
                    self.set_vec(rd, out);
                } else if op {
                    // INS Vd[index], Vn[imm4 >> size]
                    let src_idx = imm4 >> size;
                    let a = self.get_vec(rn);
                    let av = self.vcast(a, ty);
                    let elem = self.b.ins().extractlane(av, src_idx);
                    let d = self.get_vec(rd);
                    let dv = self.vcast(d, ty);
                    let merged = self.b.ins().insertlane(dv, elem, index);
                    let out = self.vcast(merged, I8X16);
                    self.set_vec(rd, out);
                } else {
                    match imm4 {
                        // DUP Vd, Vn[index]
                        0b0000 => {
                            let a = self.get_vec(rn);
                            let av = self.vcast(a, ty);
                            let elem = self.b.ins().extractlane(av, index);
                            let sp = self.b.ins().splat(ty, elem);
                            let out = self.finish_q(sp, q);
                            self.set_vec(rd, out);
                        }
                        // DUP Vd, Rn
                        0b0001 => {
                            let g = self.get_reg(rn);
                            let elem = match size {
                                0 => self.b.ins().ireduce(I8, g),
                                1 => self.b.ins().ireduce(I16, g),
                                2 => self.b.ins().ireduce(I32, g),
                                _ => g,
                            };
                            let sp = self.b.ins().splat(ty, elem);
                            let out = self.finish_q(sp, q);
                            self.set_vec(rd, out);
                        }
                        // INS Vd[index], Rn
                        0b0011 => {
                            let g = self.get_reg(rn);
                            let elem = match size {
                                0 => self.b.ins().ireduce(I8, g),
                                1 => self.b.ins().ireduce(I16, g),
                                2 => self.b.ins().ireduce(I32, g),
                                _ => g,
                            };
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            let merged = self.b.ins().insertlane(dv, elem, index);
                            let out = self.vcast(merged, I8X16);
                            self.set_vec(rd, out);
                        }
                        // SMOV Rd, Vn[index]
                        0b0101 => {
                            let a = self.get_vec(rn);
                            let av = self.vcast(a, ty);
                            let elem = self.b.ins().extractlane(av, index);
                            let val = if q {
                                self.b.ins().sextend(I64, elem)
                            } else {
                                let s32 = self.b.ins().sextend(I32, elem);
                                self.b.ins().uextend(I64, s32)
                            };
                            self.set_reg(rd, val);
                        }
                        // UMOV Rd, Vn[index]
                        _ => {
                            let a = self.get_vec(rn);
                            let av = self.vcast(a, ty);
                            let elem = self.b.ins().extractlane(av, index);
                            let val = if size == 3 {
                                elem
                            } else {
                                self.b.ins().uextend(I64, elem)
                            };
                            self.set_reg(rd, val);
                        }
                    }
                }
            }
            SimdOp::Imm { q, kind, value, rd } => {
                let c = self.vconst_u128(I8X16, value);
                let out = match kind {
                    ImmKind::Mov => c,
                    ImmKind::Orr => {
                        let d = self.get_vec(rd);
                        let r = self.b.ins().bor(d, c);
                        self.finish_q(r, q)
                    }
                    ImmKind::Bic => {
                        let d = self.get_vec(rd);
                        let r = self.b.ins().band_not(d, c);
                        self.finish_q(r, q)
                    }
                };
                self.set_vec(rd, out);
            }
            SimdOp::ShiftImm {
                q,
                u,
                scalar,
                size,
                opcode,
                amount,
                rd,
                rn,
            } => {
                let width = 8u32 << size;
                let right = 2 * width - amount as u32;
                let left = amount as u32 - width;
                let a = self.get_vec(rn);
                let ty = vec_type(size);
                let out = match opcode {
                    // SSHR, USHR, SSRA, USRA, SRSHR, URSHR, SRSRA, URSRA
                    0b00000 | 0b00010 | 0b00100 | 0b00110 => {
                        let av = self.vcast(a, ty);
                        let shifted = if opcode & 4 != 0 {
                            self.emit_vec_rshr(av, ty, size, width, right, u)
                        } else {
                            self.emit_vec_shr(av, ty, width, right, u)
                        };
                        let r = if opcode & 2 != 0 {
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            self.b.ins().iadd(dv, shifted)
                        } else {
                            shifted
                        };
                        self.finish_q(r, q && !scalar)
                    }
                    // SRI
                    0b01000 => {
                        let av = self.vcast(a, ty);
                        let d = self.get_vec(rd);
                        let dv = self.vcast(d, ty);
                        let shifted = self.emit_vec_shr(av, ty, width, right, true);
                        let lane_keep = if right == width {
                            0u64
                        } else {
                            (u64::MAX >> (64 - width)) >> right
                        };
                        let keep_mask = self.vconst_u128(ty, splat_lane_mask(size, lane_keep));
                        let r = self.b.ins().bitselect(keep_mask, shifted, dv);
                        self.finish_q(r, q && !scalar)
                    }
                    // SHL / SLI
                    0b01010 => {
                        let av = self.vcast(a, ty);
                        let shifted = if left == 0 {
                            av
                        } else {
                            let sh = self.b.ins().iconst(I32, left as i64);
                            self.b.ins().ishl(av, sh)
                        };
                        let r = if u {
                            // SLI: insert shifted bits into top (width - left) bits of d
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            let lane_mask = (u64::MAX >> (64 - width)) << left;
                            let keep_mask = self.vconst_u128(ty, splat_lane_mask(size, lane_mask));
                            self.b.ins().bitselect(keep_mask, shifted, dv)
                        } else {
                            shifted
                        };
                        self.finish_q(r, q && !scalar)
                    }
                    // SHRN, RSHRN, SQSHRUN, SQRSHRUN, SQSHRN, UQSHRN, SQRSHRN, UQRSHRN
                    0b10000..=0b10011 => {
                        let wide_size = size + 1;
                        let wide_ty = vec_type(wide_size);
                        let av = self.vcast(a, wide_ty);
                        let saturate = u || opcode >= 0b10010;
                        let src_unsigned = !saturate || (u && opcode >= 0b10010);
                        let shifted = if opcode & 1 != 0 {
                            self.emit_vec_rshr(
                                av,
                                wide_ty,
                                wide_size,
                                2 * width,
                                right,
                                src_unsigned,
                            )
                        } else {
                            self.emit_vec_shr(av, wide_ty, 2 * width, right, src_unsigned)
                        };
                        if !saturate {
                            let mask = xtn_mask(size);
                            let narrow = self.vshuffle(shifted, shifted, mask);
                            self.emit_narrowed(rd, narrow, q)
                        } else {
                            self.emit_sat_narrow(rd, size, q, scalar, src_unsigned, u, shifted)
                        }
                    }
                    // SSHLL / USHLL
                    0b10100 => {
                        let av = self.vcast(a, ty);
                        let widened = match (u, q) {
                            (false, false) => self.b.ins().swiden_low(av),
                            (false, true) => self.b.ins().swiden_high(av),
                            (true, false) => self.b.ins().uwiden_low(av),
                            (true, true) => self.b.ins().uwiden_high(av),
                        };
                        let r = if left == 0 {
                            widened
                        } else {
                            let sh = self.b.ins().iconst(I32, left as i64);
                            self.b.ins().ishl(widened, sh)
                        };
                        self.vcast(r, I8X16)
                    }
                    _ => unreachable!("non-lifted ShiftImm opcode"),
                };
                self.set_vec(rd, out);
            }
            SimdOp::Ext { q, pos, rd, rn, rm } => {
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let count = if q { 16usize } else { 8usize };
                let mut mask = [0u8; 16];
                for (i, slot) in mask.iter_mut().enumerate().take(count) {
                    let j = i + pos as usize;
                    *slot = if j < count {
                        j as u8
                    } else {
                        (16 + (j - count)) as u8
                    };
                }
                let r = self.vshuffle(a, b, mask);
                let out = self.finish_q(r, q);
                self.set_vec(rd, out);
            }
            SimdOp::Permute {
                q,
                size,
                opcode,
                rd,
                rn,
                rm,
            } => {
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let mask = permute_mask(size, q, opcode);
                let r = self.vshuffle(a, b, mask);
                let out = self.finish_q(r, q);
                self.set_vec(rd, out);
            }
            SimdOp::Table {
                q,
                extend,
                tables,
                rd,
                rn,
                rm,
            } => {
                let indices = self.get_vec(rm);
                let sixteen = self.vconst_u128(I8X16, splat_lane_mask(0, 16));
                // x86 `pshufb` (`swizzle`) only zeroes when bit 7 is set, whereas ARM
                // `TBL`/`TBX` checks `0 <= idx < 16*tables`. Stepping `cur_idx -= 16`
                // per table has zero wraparound collisions for `tables <= 4`.
                let mut cur_idx = indices;
                let mut acc = if extend {
                    self.get_vec(rd)
                } else {
                    self.vzero(I8X16)
                };
                for t in 0..tables {
                    let table = self.get_vec((rn + t) & 31);
                    let in_range = self.b.ins().icmp(IntCC::UnsignedLessThan, cur_idx, sixteen);
                    let looked = self.b.ins().swizzle(table, cur_idx);
                    if extend {
                        acc = self.b.ins().bitselect(in_range, looked, acc);
                    } else if t == 0 {
                        acc = self.b.ins().band(looked, in_range);
                    } else {
                        let masked = self.b.ins().band(looked, in_range);
                        acc = self.b.ins().bor(acc, masked);
                    }
                    if t + 1 < tables {
                        cur_idx = self.b.ins().isub(cur_idx, sixteen);
                    }
                }
                let out = self.finish_q(acc, q);
                self.set_vec(rd, out);
            }
            SimdOp::Across {
                q,
                u,
                size,
                opcode,
                rd,
                rn,
            } => {
                let a = self.get_vec(rn);
                let (mut cur, out_ty, out_size, mut half) = if opcode == 0b00011 {
                    // SADDLV / UADDLV: widen all active lanes to `size + 1`, sum into lane 0.
                    let narrow_ty = vec_type(size);
                    let wide_ty = vec_type(size + 1);
                    let lo = self.widen_half(a, narrow_ty, u, false);
                    let wide = if q {
                        let hi = self.widen_half(a, narrow_ty, u, true);
                        self.b.ins().iadd(lo, hi)
                    } else {
                        lo
                    };
                    (wide, wide_ty, size + 1, 8usize)
                } else {
                    let ty = vec_type(size);
                    let nbytes = if q { 16usize } else { 8usize };
                    (self.vcast(a, ty), ty, size, nbytes / 2)
                };
                let lane_bytes = 1usize << out_size;
                while half >= lane_bytes {
                    let mut mask = [0u8; 16];
                    for (i, slot) in mask.iter_mut().enumerate().take(half) {
                        *slot = (i + half) as u8;
                    }
                    let hi = self.vshuffle(cur, cur, mask);
                    let hiv = self.vcast(hi, out_ty);
                    cur = match (opcode, u) {
                        (0b01010, false) => self.b.ins().smax(cur, hiv),
                        (0b01010, true) => self.b.ins().umax(cur, hiv),
                        (0b11010, false) => self.b.ins().smin(cur, hiv),
                        (0b11010, true) => self.b.ins().umin(cur, hiv),
                        _ => self.b.ins().iadd(cur, hiv),
                    };
                    half /= 2;
                }
                let lane0 = self.b.ins().extractlane(cur, 0);
                let lane64 = if out_size < 3 {
                    self.b.ins().uextend(I64, lane0)
                } else {
                    lane0
                };
                let out64 = self.b.ins().scalar_to_vector(I64X2, lane64);
                let out = self.vcast(out64, I8X16);
                self.set_vec(rd, out);
            }
            SimdOp::ScalarAddp { rd, rn } => {
                let a = self.get_vec(rn);
                let a64 = self.vcast(a, I64X2);
                let lo = self.b.ins().extractlane(a64, 0);
                let hi = self.b.ins().extractlane(a64, 1);
                let sum = self.b.ins().iadd(lo, hi);
                let out64 = self.b.ins().scalar_to_vector(I64X2, sum);
                let out = self.vcast(out64, I8X16);
                self.set_vec(rd, out);
            }
            SimdOp::Int3Diff {
                q,
                u,
                size,
                opcode,
                rd,
                rn,
                rm,
            } => {
                let narrow_ty = vec_type(size);
                let wide_ty = vec_type(size + 1);
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                // Narrowing high-half add/sub: ADDHN/RADDHN (0100), SUBHN/RSUBHN (0110)
                if matches!(opcode, 0b0100 | 0b0110) {
                    let av = self.vcast(a, wide_ty);
                    let bv = self.vcast(b, wide_ty);
                    let mut sum = if opcode == 0b0100 {
                        self.b.ins().iadd(av, bv)
                    } else {
                        self.b.ins().isub(av, bv)
                    };
                    let width = 8u32 << size;
                    if u {
                        let round = self
                            .vconst_u128(wide_ty, splat_lane_mask(size + 1, 1u64 << (width - 1)));
                        sum = self.b.ins().iadd(sum, round);
                    }
                    let sh = self.b.ins().iconst(I32, width as i64);
                    let hi = self.b.ins().ushr(sum, sh);
                    let mask = xtn_mask(size);
                    let narrow = self.vshuffle(hi, hi, mask);
                    let out = self.emit_narrowed(rd, narrow, q);
                    self.set_vec(rd, out);
                    return;
                }
                let bw = self.widen_half(b, narrow_ty, u, q);
                let r = match opcode {
                    // ADDW / SUBW: `a` is already wide
                    0b0001 | 0b0011 => {
                        let aw = self.vcast(a, wide_ty);
                        if opcode == 0b0001 {
                            self.b.ins().iadd(aw, bw)
                        } else {
                            self.b.ins().isub(aw, bw)
                        }
                    }
                    // ADDL / SUBL
                    0b0000 | 0b0010 => {
                        let aw = self.widen_half(a, narrow_ty, u, q);
                        if opcode == 0b0000 {
                            self.b.ins().iadd(aw, bw)
                        } else {
                            self.b.ins().isub(aw, bw)
                        }
                    }
                    // SABAL/UABAL (0101), SABDL/UABDL (0111)
                    0b0101 | 0b0111 => {
                        let aw = self.widen_half(a, narrow_ty, u, q);
                        let diff = self.b.ins().isub(aw, bw);
                        let abs = if size + 1 < 3 {
                            self.b.ins().iabs(diff)
                        } else {
                            let s63 = self.b.ins().iconst(I32, 63);
                            let sign = self.b.ins().sshr(diff, s63);
                            let x = self.b.ins().bxor(diff, sign);
                            self.b.ins().isub(x, sign)
                        };
                        if opcode == 0b0101 {
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, wide_ty);
                            self.b.ins().iadd(dv, abs)
                        } else {
                            abs
                        }
                    }
                    // SMULL/UMULL (12), SMLAL/UMLAL (8), SMLSL/UMLSL (10)
                    _ => {
                        let aw = self.widen_half(a, narrow_ty, u, q);
                        let prod = self.b.ins().imul(aw, bw);
                        match opcode {
                            0b1000 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().iadd(dv, prod)
                            }
                            0b1010 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().isub(dv, prod)
                            }
                            _ => prod,
                        }
                    }
                };
                let out = self.vcast(r, I8X16);
                self.set_vec(rd, out);
            }
            SimdOp::IndexedInt {
                q,
                u,
                size,
                opcode,
                index,
                rd,
                rn,
                rm,
            } => {
                let ty = vec_type(size);
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let bv = self.vcast(b, ty);
                let elem = self.b.ins().extractlane(bv, index);
                match opcode {
                    // MUL(0b1000), MLA(0b0000), MLS(0b0100)
                    0b0000 | 0b0100 | 0b1000 => {
                        let av = self.vcast(a, ty);
                        let sp = self.b.ins().splat(ty, elem);
                        let prod = self.b.ins().imul(av, sp);
                        let r = match opcode {
                            0b0000 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, ty);
                                self.b.ins().iadd(dv, prod)
                            }
                            0b0100 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, ty);
                                self.b.ins().isub(dv, prod)
                            }
                            _ => prod,
                        };
                        let out = self.finish_q(r, q);
                        self.set_vec(rd, out);
                    }
                    // SMULL/UMULL(0b1010), SMLAL/UMLAL(0b0010), SMLSL/UMLSL(0b0110)
                    _ => {
                        let wide_ty = vec_type(size + 1);
                        let aw = self.widen_half(a, ty, u, q);
                        let wide_elem = if size == 1 {
                            if u {
                                self.b.ins().uextend(I32, elem)
                            } else {
                                self.b.ins().sextend(I32, elem)
                            }
                        } else if u {
                            self.b.ins().uextend(I64, elem)
                        } else {
                            self.b.ins().sextend(I64, elem)
                        };
                        let bw = self.b.ins().splat(wide_ty, wide_elem);
                        let prod = self.b.ins().imul(aw, bw);
                        let r = match opcode {
                            0b0010 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().iadd(dv, prod)
                            }
                            0b0110 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().isub(dv, prod)
                            }
                            _ => prod,
                        };
                        let out = self.vcast(r, I8X16);
                        self.set_vec(rd, out);
                    }
                }
            }
            SimdOp::LdSt1 {
                load,
                q,
                size,
                repeats,
                post_index,
                rt,
                rn,
                rm,
            } => {
                let va = self.emit_base(rn, pos);
                let elem_size: u8 = if q { 4 } else { 3 }; // 16 bytes or 8 bytes per reg
                let elem_bytes = 1i64 << elem_size;
                let total = (repeats as i64) * elem_bytes;
                let writeback = if post_index {
                    let wb = if rm == 31 {
                        self.b.ins().iadd_imm_s(va, total)
                    } else {
                        let step = self.get_reg(rm);
                        self.b.ins().iadd(va, step)
                    };
                    Some((rn, wb))
                } else {
                    None
                };
                let user = self.user();
                if repeats <= 2 && size >= 2 {
                    if load {
                        match repeats {
                            1 => self.emit_vload(va, elem_size, rt, user, pos),
                            _ => self.emit_vload_pair(va, elem_size, rt, (rt + 1) & 31, pos),
                        }
                        if let Some((reg, wb)) = writeback {
                            self.set_reg_sp(reg, wb);
                        }
                    } else if repeats == 1 {
                        self.emit_vstore(va, elem_size, rt, user, writeback, pos);
                    } else {
                        self.emit_vstore_pair(va, elem_size, rt, (rt + 1) & 31, writeback, pos);
                    }
                } else {
                    // 3- or 4-register LD1/ST1, or sub-word (size < 2) LD1/ST1:
                    // single inline TLB probe for the full contiguous span; on miss/
                    // cross-page/MMIO exit with EXIT_FALLBACK so T0 runs `simd::structure`
                    // with exact element-width MMIO accesses and zero partial mutation.
                    let hit_blk = self.b.create_block();
                    self.b.append_block_param(hit_blk, I64);
                    let miss_blk = self.b.create_block();
                    self.b.set_cold_block(miss_blk);
                    let access = if load { Access::Read } else { Access::Write };
                    self.emit_tlb_probe(va, total, access, user, hit_blk, miss_blk);

                    self.b.switch_to_block(miss_blk);
                    let cur_pc = self.insn_pc(pos.idx);
                    self.emit_exit(cur_pc, pos.retired_before, EXIT_FALLBACK);

                    self.b.switch_to_block(hit_blk);
                    let host = self.b.block_params(hit_blk)[0];
                    let mem = MemFlagsData::trusted();
                    if load {
                        let mut vals = [va; 4];
                        for (i, slot) in vals.iter_mut().enumerate().take(repeats as usize) {
                            let off = (i as i32) * (elem_bytes as i32);
                            *slot = if q {
                                self.b.ins().load(I8X16, mem, host, off)
                            } else {
                                let lo = self.b.ins().load(I64, mem, host, off);
                                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                                self.vcast(v64, I8X16)
                            };
                        }
                        for (i, &val) in vals.iter().enumerate().take(repeats as usize) {
                            self.set_vec((rt + i as u8) & 31, val);
                        }
                    } else {
                        for i in 0..repeats as usize {
                            let off = (i as i32) * (elem_bytes as i32);
                            let v = self.get_vec((rt + i as u8) & 31);
                            if q {
                                self.b.ins().store(mem, v, host, off);
                            } else {
                                let v64 = self.vcast(v, I64X2);
                                let lo = self.b.ins().extractlane(v64, 0);
                                self.b.ins().store(mem, lo, host, off);
                            }
                        }
                    }
                    if let Some((reg, wb)) = writeback {
                        self.set_reg_sp(reg, wb);
                    }
                }
            }
            SimdOp::LdSt2 {
                load,
                q,
                size,
                post_index,
                rt,
                rn,
                rm,
            } => {
                let va = self.emit_base(rn, pos);
                let total = if q { 32i64 } else { 16i64 };
                let writeback = if post_index {
                    let wb = if rm == 31 {
                        self.b.ins().iadd_imm_s(va, total)
                    } else {
                        let step = self.get_reg(rm);
                        self.b.ins().iadd(va, step)
                    };
                    Some((rn, wb))
                } else {
                    None
                };
                let user = self.user();
                // Single inline TLB probe for the full 16B or 32B span; on miss,
                // cross-page, or MMIO, exit cleanly via EXIT_FALLBACK to T0.
                let hit_blk = self.b.create_block();
                self.b.append_block_param(hit_blk, I64);
                let miss_blk = self.b.create_block();
                self.b.set_cold_block(miss_blk);
                let access = if load { Access::Read } else { Access::Write };
                self.emit_tlb_probe(va, total, access, user, hit_blk, miss_blk);

                self.b.switch_to_block(miss_blk);
                let cur_pc = self.insn_pc(pos.idx);
                self.emit_exit(cur_pc, pos.retired_before, EXIT_FALLBACK);

                self.b.switch_to_block(hit_blk);
                let host = self.b.block_params(hit_blk)[0];
                let mem = MemFlagsData::trusted();
                let rt1 = (rt + 1) & 31;
                if load {
                    let lo_mask = permute_mask(size, true, 0b001); // UZP1
                    let hi_mask = permute_mask(size, true, 0b101); // UZP2
                    let (out0, out1) = if q {
                        let v0 = self.b.ins().load(I8X16, mem, host, 0);
                        let v1 = self.b.ins().load(I8X16, mem, host, 16);
                        (
                            self.vshuffle(v0, v1, lo_mask),
                            self.vshuffle(v0, v1, hi_mask),
                        )
                    } else {
                        let v = self.b.ins().load(I8X16, mem, host, 0);
                        let r0 = self.vshuffle(v, v, lo_mask);
                        let r1 = self.vshuffle(v, v, hi_mask);
                        (self.vzero_high64(r0), self.vzero_high64(r1))
                    };
                    self.set_vec(rt, out0);
                    self.set_vec(rt1, out1);
                } else {
                    let v0 = self.get_vec(rt);
                    let v1 = self.get_vec(rt1);
                    let lo_out = self.vshuffle(v0, v1, permute_mask(size, true, 0b011)); // ZIP1
                    self.b.ins().store(mem, lo_out, host, 0);
                    if q {
                        let hi_out = self.vshuffle(v0, v1, permute_mask(size, true, 0b111)); // ZIP2
                        self.b.ins().store(mem, hi_out, host, 16);
                    }
                }
                if let Some((reg, wb)) = writeback {
                    self.set_reg_sp(reg, wb);
                }
            }
            SimdOp::LdSt1Lane {
                load,
                size,
                lane,
                post_index,
                rt,
                rn,
                rm,
            } => {
                let va = self.emit_base(rn, pos);
                let elem_bytes = 1i64 << size;
                let writeback = if post_index {
                    let wb = if rm == 31 {
                        self.b.ins().iadd_imm_s(va, elem_bytes)
                    } else {
                        let step = self.get_reg(rm);
                        self.b.ins().iadd(va, step)
                    };
                    Some((rn, wb))
                } else {
                    None
                };
                let user = self.user();
                let ty = vec_type(size);
                if load {
                    let raw =
                        self.emit_load_value(va, size, crate::cpu::decode::Data::Zero, user, pos);
                    let lane_val = match size {
                        0 => self.b.ins().ireduce(I8, raw),
                        1 => self.b.ins().ireduce(I16, raw),
                        2 => self.b.ins().ireduce(I32, raw),
                        _ => raw,
                    };
                    let cur = self.get_vec(rt);
                    let cur_ty = self.vcast(cur, ty);
                    let updated = self.b.ins().insertlane(cur_ty, lane_val, lane);
                    let out = self.vcast(updated, I8X16);
                    self.set_vec(rt, out);
                    if let Some((reg, wb)) = writeback {
                        self.set_reg_sp(reg, wb);
                    }
                } else {
                    let cur = self.get_vec(rt);
                    let cur_ty = self.vcast(cur, ty);
                    let lane_val = self.b.ins().extractlane(cur_ty, lane);
                    let val64 = if size < 3 {
                        self.b.ins().uextend(I64, lane_val)
                    } else {
                        lane_val
                    };
                    self.emit_store_value(va, size, val64, user, writeback, pos);
                }
            }
            SimdOp::Ld1r {
                q,
                size,
                post_index,
                rt,
                rn,
                rm,
            } => {
                let va = self.emit_base(rn, pos);
                let elem_bytes = 1i64 << size;
                let user = self.user();
                let raw = self.emit_load_value(va, size, crate::cpu::decode::Data::Zero, user, pos);
                let ty = vec_type(size);
                let lane = match size {
                    0 => self.b.ins().ireduce(I8, raw),
                    1 => self.b.ins().ireduce(I16, raw),
                    2 => self.b.ins().ireduce(I32, raw),
                    _ => raw,
                };
                let sp = self.b.ins().splat(ty, lane);
                let out = self.finish_q(sp, q);
                self.set_vec(rt, out);
                if post_index {
                    let wb = if rm == 31 {
                        self.b.ins().iadd_imm_s(va, elem_bytes)
                    } else {
                        let step = self.get_reg(rm);
                        self.b.ins().iadd(va, step)
                    };
                    self.set_reg_sp(rn, wb);
                }
            }
            SimdOp::VecFp2Reg {
                word,
                q,
                scalar,
                double,
                kind,
                rd,
                rn,
            } => match kind {
                VecFpUnaryKind::Abs | VecFpUnaryKind::Neg => {
                    let a = self.get_vec(rn);
                    let sign_mask = if double {
                        splat_lane_mask(3, 1u64 << 63)
                    } else {
                        splat_lane_mask(2, 1u64 << 31)
                    };
                    let m = self.vconst_u128(I8X16, sign_mask);
                    let r = if kind == VecFpUnaryKind::Abs {
                        self.b.ins().band_not(a, m)
                    } else {
                        self.b.ins().bxor(a, m)
                    };
                    let out = self.finish_q(r, q);
                    self.set_vec(rd, out);
                }
                VecFpUnaryKind::Sqrt => {
                    self.lift_vec_fp_sqrt(word, q, double, rd, rn);
                }
                VecFpUnaryKind::Scvtf | VecFpUnaryKind::Ucvtf => {
                    self.lift_vec_int_to_fp(
                        word,
                        q,
                        scalar,
                        double,
                        kind == VecFpUnaryKind::Scvtf,
                        rd,
                        rn,
                    );
                }
                VecFpUnaryKind::Fcvtzs | VecFpUnaryKind::Fcvtzu => {
                    self.lift_vec_fp_to_int(
                        word,
                        q,
                        scalar,
                        double,
                        kind == VecFpUnaryKind::Fcvtzs,
                        rd,
                        rn,
                    );
                }
            },
            SimdOp::VecFp3Same {
                word,
                q,
                double,
                kind,
                rd,
                rn,
                rm,
            } => {
                self.lift_vec_fp_bin(word, q, double, kind, None, rd, rn, rm);
            }
            SimdOp::VecFpIndexed {
                word,
                q,
                double,
                kind,
                index,
                rd,
                rn,
                rm,
            } => {
                self.lift_vec_fp_bin(word, q, double, kind, Some(index), rd, rn, rm);
            }
        }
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
        if !need_ixc {
            let var = self
                .fpcr_ok_var
                .expect("fpcr_ok_var hoisted for guarded FP region");
            return self.b.use_var(var);
        }
        let var = self
            .fp_ctx_ixc_var
            .expect("fp_ctx_ixc_var hoisted for guarded FP region");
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
        if double {
            let em = self.b.ins().iconst(I64, 0x7ff0_0000_0000_0000u64 as i64);
            let e = self.b.ins().band(bits, em);
            self.b.ins().icmp(IntCC::NotEqual, e, em)
        } else {
            let em = self.b.ins().iconst(I64, 0x7f80_0000);
            let e = self.b.ins().band(bits, em);
            self.b.ins().icmp(IntCC::NotEqual, e, em)
        }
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

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[r_bits.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        let dbl_v = self.b.ins().iconst(I64, double as i64);
        let slow_res = self.emit_helper_call(
            HelperSig::R3,
            jit_fp_sqrt_slow as *const () as usize,
            &[self.cpu_ptr, dbl_v, a_bits],
        );
        self.refresh_fp_ctx_ixc();
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_fp_bits(rd, res, double);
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

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[r_bits.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        let op_code: i64 = match op {
            FpBinary::Add => 0,
            FpBinary::Sub => 1,
            FpBinary::Mul => 2,
            FpBinary::NegMul => 3,
            FpBinary::Div => 4,
            _ => unreachable!(),
        };
        let packed = self.b.ins().iconst(I64, op_code | ((double as i64) << 8));
        let slow_res = self.emit_helper_call(
            HelperSig::R4,
            jit_fp_binary_slow as *const () as usize,
            &[self.cpu_ptr, packed, a_bits, b_bits],
        );
        self.refresh_fp_ctx_ixc();
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_fp_bits(rd, res, double);
    }

    /// Guarded native scalar `FMADD`, `FMSUB`, `FNMADD`, `FNMSUB` (single-guard post-op check).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lift_fp_fma(
        &mut self,
        double: bool,
        neg_product: bool,
        neg_addend: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    ) {
        let a_bits = self.get_fp_bits(rn, double);
        let b_bits = self.get_fp_bits(rm, double);
        let c_bits = self.get_fp_bits(ra, double);
        let ctx_ok = self.fp_ctx_ok(true);
        let mut af = self.bits_to_fp(a_bits, double);
        let bf = self.bits_to_fp(b_bits, double);
        let mut cf = self.bits_to_fp(c_bits, double);
        if neg_product {
            af = self.b.ins().fneg(af);
        }
        if neg_addend {
            cf = self.b.ins().fneg(cf);
        }
        let rf = self.b.ins().fma(af, bf, cf);
        let r_bits = self.fp_to_bits(rf, double);
        let out_ok = self.fp_is_strictly_normal(r_bits, double);
        let fast_ok = self.b.ins().band(ctx_ok, out_ok);

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[r_bits.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        let packed_imm = (double as i64) | ((neg_product as i64) << 1) | ((neg_addend as i64) << 2);
        let packed = self.b.ins().iconst(I64, packed_imm);
        let slow_res = self.emit_helper_call(
            HelperSig::R5,
            jit_fp_fma_slow as *const () as usize,
            &[self.cpu_ptr, packed, a_bits, b_bits, c_bits],
        );
        self.refresh_fp_ctx_ixc();
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_fp_bits(rd, res, double);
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

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[r_bits.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        let packed = self
            .b
            .ins()
            .iconst(I64, ((from as i64) << 8) | ((to as i64) << 16));
        let slow_res = self.emit_helper_call(
            HelperSig::R3,
            jit_fp_cvt_slow as *const () as usize,
            &[self.cpu_ptr, packed, a_bits],
        );
        if !widening {
            self.refresh_fp_ctx_ixc();
        }
        self.b.ins().jump(merge_blk, &[slow_res.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_fp_bits(rd, res, to_dbl);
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
        let always_exact = !wide && double;
        let fp_ty = if double { F64 } else { F32 };
        if always_exact {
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
        let (lo_val, hi_val) = match (double, wide, signed) {
            (true, false, true) => (
                self.b.ins().f64const(-2147483648.0f64),
                self.b.ins().f64const(2147483648.0f64),
            ),
            (true, false, false) => (
                self.b.ins().f64const(0.0f64),
                self.b.ins().f64const(4294967296.0f64),
            ),
            (true, true, true) => (
                self.b.ins().f64const(-9223372036854775808.0f64),
                self.b.ins().f64const(9223372036854775808.0f64),
            ),
            (true, true, false) => (
                self.b.ins().f64const(0.0f64),
                self.b.ins().f64const(18446744073709551616.0f64),
            ),
            (false, false, true) => (
                self.b.ins().f32const(-2147483648.0f32),
                self.b.ins().f32const(2147483648.0f32),
            ),
            (false, false, false) => (
                self.b.ins().f32const(0.0f32),
                self.b.ins().f32const(4294967296.0f32),
            ),
            (false, true, true) => (
                self.b.ins().f32const(-9223372036854775808.0f32),
                self.b.ins().f32const(9223372036854775808.0f32),
            ),
            (false, true, false) => (
                self.b.ins().f32const(0.0f32),
                self.b.ins().f32const(18446744073709551616.0f32),
            ),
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

    /// Guarded native vector `FSQRT` (`F32X4` / `F32X2` / `F64X2`, single-guard post-op check).
    fn lift_vec_fp_sqrt(&mut self, word: u32, q: bool, double: bool, rd: u8, rn: u8) {
        let a = self.get_vec(rn);
        let ctx_ok = self.fp_ctx_ok(true);
        let (ity, fty) = if double {
            (I64X2, F64X2)
        } else {
            (I32X4, F32X4)
        };
        let af = self.vcast(a, fty);
        let rf = self.b.ins().sqrt(af);
        let mut out_bad = self.vec_fp_not_strictly_normal(rf, double);
        if !q {
            let lo_mask = self.vconst_u128(ity, u64::MAX as u128);
            out_bad = self.b.ins().band(out_bad, lo_mask);
        }
        let any_out_bad = self.b.ins().vany_true(out_bad);
        let out_ok = self.b.ins().icmp_imm_s(IntCC::Equal, any_out_bad, 0);
        let fast_ok = self.b.ins().band(ctx_ok, out_ok);
        let fast_out = self.finish_q(rf, q);

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[fast_out.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        self.flush_vec(rn);
        let word_v = self.b.ins().iconst(I64, word as i64);
        self.emit_helper_void(
            HelperSig::V3,
            jit_simd_fp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, word_v],
        );
        self.refresh_fp_ctx_ixc();
        let slow_out = self.load_vec_from_cpu(rd);
        self.b.ins().jump(merge_blk, &[slow_out.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_vec(rd, res);
    }

    /// Guarded native vector `FADD`/`FSUB`/`FMUL`/`FDIV`/`FMLA`/`FMLS` (3-same or indexed,
    /// single-guard post-op check with region-hoisted `FPCR`/`FPSR.IXC`).
    #[allow(clippy::too_many_arguments)]
    fn lift_vec_fp_bin(
        &mut self,
        word: u32,
        q: bool,
        double: bool,
        kind: VecFpBinKind,
        indexed: Option<u8>,
        rd: u8,
        rn: u8,
        rm: u8,
    ) {
        let a = self.get_vec(rn);
        let b_raw = self.get_vec(rm);
        let (ity, fty) = if double {
            (I64X2, F64X2)
        } else {
            (I32X4, F32X4)
        };
        let b = if let Some(idx) = indexed {
            let bv = self.vcast(b_raw, ity);
            let lane = self.b.ins().extractlane(bv, idx);
            let sp = self.b.ins().splat(ity, lane);
            self.vcast(sp, I8X16)
        } else {
            b_raw
        };
        let is_fma = matches!(kind, VecFpBinKind::Mla | VecFpBinKind::Mls);
        let d = is_fma.then(|| self.get_vec(rd));

        let ctx_ok = self.fp_ctx_ok(true);
        let af = self.vcast(a, fty);
        let bf = self.vcast(b, fty);
        let rf = match kind {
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
        let mut out_bad = self.vec_fp_not_strictly_normal(rf, double);
        if !q {
            let lo_mask = self.vconst_u128(ity, u64::MAX as u128);
            out_bad = self.b.ins().band(out_bad, lo_mask);
        }
        let any_out_bad = self.b.ins().vany_true(out_bad);
        let out_ok = self.b.ins().icmp_imm_s(IntCC::Equal, any_out_bad, 0);
        let fast_ok = self.b.ins().band(ctx_ok, out_ok);
        let fast_out = self.finish_q(rf, q);

        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(slow_blk);

        self.b
            .ins()
            .brif(fast_ok, merge_blk, &[fast_out.into()], slow_blk, &[]);

        self.b.switch_to_block(slow_blk);
        self.flush_vec(rn);
        if rm != rn {
            self.flush_vec(rm);
        }
        if is_fma && rd != rn && rd != rm {
            self.flush_vec(rd);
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

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_vec(rd, res);
    }

    /// Guarded native vector/scalar `SCVTF` / `UCVTF` (`2S` / `4S` / `2D` / `S` / `D`).
    #[allow(clippy::too_many_arguments)]
    fn lift_vec_int_to_fp(
        &mut self,
        word: u32,
        q: bool,
        scalar: bool,
        double: bool,
        signed: bool,
        rd: u8,
        rn: u8,
    ) {
        let a = self.get_vec(rn);
        let ctx_ok = self.fp_ctx_ok(true);

        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(slow_blk);

        self.b.ins().brif(ctx_ok, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let fast_out = if scalar {
            let a64 = self.vcast(a, I64X2);
            let raw = self.b.ins().extractlane(a64, 0);
            let src = if double {
                raw
            } else {
                self.b.ins().ireduce(I32, raw)
            };
            let fp_ty = if double { F64 } else { F32 };
            let fpv = if signed {
                self.b.ins().fcvt_from_sint(fp_ty, src)
            } else {
                self.b.ins().fcvt_from_uint(fp_ty, src)
            };
            let bits = self.fp_to_bits(fpv, double);
            let v64 = self.b.ins().scalar_to_vector(I64X2, bits);
            self.vcast(v64, I8X16)
        } else if !double {
            let av = self.vcast(a, I32X4);
            let fpv = if signed {
                self.b.ins().fcvt_from_sint(F32X4, av)
            } else {
                self.b.ins().fcvt_from_uint(F32X4, av)
            };
            self.finish_q(fpv, q)
        } else {
            // x86-64-v3 has no 2x i64->f64 vector instruction; convert the two lanes natively.
            let av = self.vcast(a, I64X2);
            let x0 = self.b.ins().extractlane(av, 0);
            let x1 = self.b.ins().extractlane(av, 1);
            let f0 = if signed {
                self.b.ins().fcvt_from_sint(F64, x0)
            } else {
                self.b.ins().fcvt_from_uint(F64, x0)
            };
            let f1 = if signed {
                self.b.ins().fcvt_from_sint(F64, x1)
            } else {
                self.b.ins().fcvt_from_uint(F64, x1)
            };
            let v = self.b.ins().scalar_to_vector(F64X2, f0);
            let v = self.b.ins().insertlane(v, f1, 1);
            self.vcast(v, I8X16)
        };
        self.b.ins().jump(merge_blk, &[fast_out.into()]);

        self.b.switch_to_block(slow_blk);
        self.flush_vec(rn);
        let word_v = self.b.ins().iconst(I64, word as i64);
        self.emit_helper_void(
            HelperSig::V3,
            jit_simd_fp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, word_v],
        );
        self.refresh_fp_ctx_ixc();
        let slow_out = self.load_vec_from_cpu(rd);
        self.b.ins().jump(merge_blk, &[slow_out.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_vec(rd, res);
    }

    /// Guarded native vector/scalar `FCVTZS` / `FCVTZU` (`2S` / `4S` / `2D` / `S` / `D`).
    #[allow(clippy::too_many_arguments)]
    fn lift_vec_fp_to_int(
        &mut self,
        word: u32,
        q: bool,
        scalar: bool,
        double: bool,
        signed: bool,
        rd: u8,
        rn: u8,
    ) {
        let a = self.get_vec(rn);
        let ctx_ok = self.fp_ctx_ok(true);
        let (ity, fty, sz, lo_bits, hi_bits) = match (double, signed) {
            (false, true) => (
                I32X4,
                F32X4,
                2u8,
                (-2147483648.0f32).to_bits() as u64,
                2147483648.0f32.to_bits() as u64,
            ),
            (false, false) => (
                I32X4,
                F32X4,
                2u8,
                0.0f32.to_bits() as u64,
                4294967296.0f32.to_bits() as u64,
            ),
            (true, true) => (
                I64X2,
                F64X2,
                3u8,
                (-9223372036854775808.0f64).to_bits(),
                9223372036854775808.0f64.to_bits(),
            ),
            (true, false) => (
                I64X2,
                F64X2,
                3u8,
                0.0f64.to_bits(),
                18446744073709551616.0f64.to_bits(),
            ),
        };
        let lo_v = self.vconst_u128(fty, splat_lane_mask(sz, lo_bits));
        let hi_v = self.vconst_u128(fty, splat_lane_mask(sz, hi_bits));
        let af = self.vcast(a, fty);
        let ge_lo = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, af, lo_v);
        let lt_hi = self.b.ins().fcmp(FloatCC::LessThan, af, hi_v);
        let in_range = self.b.ins().band(ge_lo, lt_hi);
        let mut bad = self.b.ins().bnot(in_range);
        if scalar && !double {
            let mask = self.vconst_u128(ity, u32::MAX as u128);
            bad = self.b.ins().band(bad, mask);
        } else if scalar || !q {
            let mask = self.vconst_u128(ity, u64::MAX as u128);
            bad = self.b.ins().band(bad, mask);
        }
        let any_bad = self.b.ins().vany_true(bad);
        let lanes_ok = self.b.ins().icmp_imm_s(IntCC::Equal, any_bad, 0);
        let fast_ok = self.b.ins().band(ctx_ok, lanes_ok);

        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(slow_blk);

        self.b.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let fast_out = if scalar {
            let lane0 = self.b.ins().extractlane(af, 0);
            let int_ty = if double { I64 } else { I32 };
            let cvt = if signed {
                self.b.ins().fcvt_to_sint_sat(int_ty, lane0)
            } else {
                self.b.ins().fcvt_to_uint_sat(int_ty, lane0)
            };
            let cvt64 = if double {
                cvt
            } else {
                self.b.ins().uextend(I64, cvt)
            };
            let v64 = self.b.ins().scalar_to_vector(I64X2, cvt64);
            self.vcast(v64, I8X16)
        } else if !double {
            let cvt = if signed {
                self.b.ins().fcvt_to_sint_sat(I32X4, af)
            } else {
                self.b.ins().fcvt_to_uint_sat(I32X4, af)
            };
            self.finish_q(cvt, q)
        } else {
            let f0 = self.b.ins().extractlane(af, 0);
            let f1 = self.b.ins().extractlane(af, 1);
            let c0 = if signed {
                self.b.ins().fcvt_to_sint_sat(I64, f0)
            } else {
                self.b.ins().fcvt_to_uint_sat(I64, f0)
            };
            let c1 = if signed {
                self.b.ins().fcvt_to_sint_sat(I64, f1)
            } else {
                self.b.ins().fcvt_to_uint_sat(I64, f1)
            };
            let v = self.b.ins().scalar_to_vector(I64X2, c0);
            let v = self.b.ins().insertlane(v, c1, 1);
            self.vcast(v, I8X16)
        };
        self.b.ins().jump(merge_blk, &[fast_out.into()]);

        self.b.switch_to_block(slow_blk);
        self.flush_vec(rn);
        let word_v = self.b.ins().iconst(I64, word as i64);
        self.emit_helper_void(
            HelperSig::V3,
            jit_simd_fp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, word_v],
        );
        self.refresh_fp_ctx_ixc();
        let slow_out = self.load_vec_from_cpu(rd);
        self.b.ins().jump(merge_blk, &[slow_out.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.block_params(merge_blk)[0];
        self.set_vec(rd, res);
    }

    fn emit_vec_shr(
        &mut self,
        av: Value,
        ty: Type,
        width: u32,
        right: u32,
        unsigned: bool,
    ) -> Value {
        if right >= width {
            if unsigned {
                self.vzero(ty)
            } else {
                let sh = self.b.ins().iconst(I32, (width - 1) as i64);
                self.b.ins().sshr(av, sh)
            }
        } else {
            let sh = self.b.ins().iconst(I32, right as i64);
            if unsigned {
                self.b.ins().ushr(av, sh)
            } else {
                self.b.ins().sshr(av, sh)
            }
        }
    }

    /// Overflow-free rounding shift right: `((a + 2^(right-1)) >> right)` for `1 <= right <= width`.
    fn emit_vec_rshr(
        &mut self,
        av: Value,
        ty: Type,
        size: u8,
        width: u32,
        right: u32,
        unsigned: bool,
    ) -> Value {
        if right >= width {
            if !unsigned {
                // Signed `(a + 2^(w-1)) >> w == 0` for all `a in [-2^(w-1), 2^(w-1)-1]`.
                return self.vzero(ty);
            }
            let sh = self.b.ins().iconst(I32, (width - 1) as i64);
            return self.b.ins().ushr(av, sh);
        }
        let shifted = self.emit_vec_shr(av, ty, width, right, unsigned);
        let bit_src = if right == 1 {
            av
        } else {
            let sh = self.b.ins().iconst(I32, (right - 1) as i64);
            self.b.ins().ushr(av, sh)
        };
        let ones = self.vconst_u128(ty, splat_lane_mask(size, 1));
        let round_bit = self.b.ins().band(bit_src, ones);
        self.b.ins().iadd(shifted, round_bit)
    }

    /// Saturates double-width lanes (`wide_ty = vec_type(size + 1)`) to narrow
    /// width `W = 8 << size` (signed or unsigned), sets `FPSR.QC` branchlessly,
    /// and returns the scalar or vector-narrowed `I8X16` result.
    #[allow(clippy::too_many_arguments)]
    fn emit_sat_narrow(
        &mut self,
        rd: u8,
        size: u8,
        q: bool,
        scalar: bool,
        src_unsigned: bool,
        dst_unsigned: bool,
        val: Value,
    ) -> Value {
        let wide_size = size + 1;
        let wide_ty = vec_type(wide_size);
        let width = 8u32 << size;
        let (clamped, sat_mask) = match (src_unsigned, dst_unsigned) {
            (true, true) => {
                let max_v =
                    self.vconst_u128(wide_ty, splat_lane_mask(wide_size, (1u64 << width) - 1));
                let hi = self.b.ins().icmp(IntCC::UnsignedGreaterThan, val, max_v);
                (self.b.ins().bitselect(hi, max_v, val), hi)
            }
            (false, true) => {
                let z = self.vzero(wide_ty);
                let max_v =
                    self.vconst_u128(wide_ty, splat_lane_mask(wide_size, (1u64 << width) - 1));
                let lo = self.b.ins().icmp(IntCC::SignedLessThan, val, z);
                let hi = self.b.ins().icmp(IntCC::SignedGreaterThan, val, max_v);
                let c1 = self.b.ins().band_not(val, lo);
                let clamped = self.b.ins().bitselect(hi, max_v, c1);
                let sat = self.b.ins().bor(lo, hi);
                (clamped, sat)
            }
            (false, false) => {
                let min_v = self.vconst_u128(
                    wide_ty,
                    splat_lane_mask(wide_size, (-(1i64 << (width - 1))) as u64),
                );
                let max_v = self.vconst_u128(
                    wide_ty,
                    splat_lane_mask(wide_size, (1u64 << (width - 1)) - 1),
                );
                let lo = self.b.ins().icmp(IntCC::SignedLessThan, val, min_v);
                let hi = self.b.ins().icmp(IntCC::SignedGreaterThan, val, max_v);
                let c1 = self.b.ins().bitselect(lo, min_v, val);
                let clamped = self.b.ins().bitselect(hi, max_v, c1);
                let sat = self.b.ins().bor(lo, hi);
                (clamped, sat)
            }
            (true, false) => unreachable!("no unsigned-to-signed saturating narrow"),
        };

        if scalar {
            let sat0 = self.b.ins().extractlane(sat_mask, 0);
            let sat = self.b.ins().icmp_imm_s(IntCC::NotEqual, sat0, 0);
            self.set_fpsr_qc_if(sat);
            let lane0 = self.b.ins().extractlane(clamped, 0);
            let narrow = match size {
                0 => self.b.ins().ireduce(I8, lane0),
                1 => self.b.ins().ireduce(I16, lane0),
                _ => self.b.ins().ireduce(I32, lane0),
            };
            let lane64 = self.b.ins().uextend(I64, narrow);
            let out64 = self.b.ins().scalar_to_vector(I64X2, lane64);
            self.vcast(out64, I8X16)
        } else {
            let any_sat = self.b.ins().vany_true(sat_mask);
            self.set_fpsr_qc_if(any_sat);
            let mask = xtn_mask(size);
            let narrow = self.vshuffle(clamped, clamped, mask);
            self.emit_narrowed(rd, narrow, q)
        }
    }

    /// Branchlessly sets `FPSR.QC` (bit 27) when `sat` (`I8` boolean) is non-zero.
    fn set_fpsr_qc_if(&mut self, sat: Value) {
        let mem = MemFlagsData::trusted();
        let fpsr = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_FPSR);
        let fpsr_qc = self.b.ins().bor_imm_u(fpsr, crate::cpu::simd::QC as i64);
        let updated = self.b.ins().select(sat, fpsr_qc, fpsr);
        self.b.ins().store(mem, updated, self.cpu_ptr, OFF_FPSR);
    }

    /// Emits bit-exact scalar `SQADD` / `UQADD` / `SQSUB` / `UQSUB` with
    /// branchless `FPSR.QC` saturation tracking and zero-extension above `8<<size`.
    fn emit_sat_add_sub_scalar(
        &mut self,
        u: bool,
        sub: bool,
        size: u8,
        av: Value,
        bv: Value,
    ) -> Value {
        let width = 8u32 << size;
        let x_raw = self.b.ins().extractlane(av, 0);
        let y_raw = self.b.ins().extractlane(bv, 0);
        let (res64, sat) = if size < 3 {
            if u {
                let x = self.b.ins().uextend(I64, x_raw);
                let y = self.b.ins().uextend(I64, y_raw);
                if sub {
                    let sat = self.b.ins().icmp(IntCC::UnsignedLessThan, x, y);
                    let diff = self.b.ins().isub(x, y);
                    let z = self.b.ins().iconst(I64, 0);
                    (self.b.ins().select(sat, z, diff), sat)
                } else {
                    let max = self.b.ins().iconst(I64, ((1u64 << width) - 1) as i64);
                    let sum = self.b.ins().iadd(x, y);
                    let sat = self.b.ins().icmp(IntCC::UnsignedGreaterThan, sum, max);
                    (self.b.ins().select(sat, max, sum), sat)
                }
            } else {
                let x = self.b.ins().sextend(I64, x_raw);
                let y = self.b.ins().sextend(I64, y_raw);
                let raw = if sub {
                    self.b.ins().isub(x, y)
                } else {
                    self.b.ins().iadd(x, y)
                };
                let min_v = self.b.ins().iconst(I64, -(1i64 << (width - 1)));
                let max_v = self.b.ins().iconst(I64, (1i64 << (width - 1)) - 1);
                let hi = self.b.ins().icmp(IntCC::SignedGreaterThan, raw, max_v);
                let lo = self.b.ins().icmp(IntCC::SignedLessThan, raw, min_v);
                let clamped_lo = self.b.ins().select(lo, min_v, raw);
                let clamped = self.b.ins().select(hi, max_v, clamped_lo);
                let sat = self.b.ins().bor(hi, lo);
                let mask = self.b.ins().iconst(I64, ((1u64 << width) - 1) as i64);
                (self.b.ins().band(clamped, mask), sat)
            }
        } else if u {
            if sub {
                let sat = self.b.ins().icmp(IntCC::UnsignedLessThan, x_raw, y_raw);
                let diff = self.b.ins().isub(x_raw, y_raw);
                let z = self.b.ins().iconst(I64, 0);
                (self.b.ins().select(sat, z, diff), sat)
            } else {
                let sum = self.b.ins().iadd(x_raw, y_raw);
                let sat = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, x_raw);
                let max = self.b.ins().iconst(I64, -1);
                (self.b.ins().select(sat, max, sum), sat)
            }
        } else {
            let raw = if sub {
                self.b.ins().isub(x_raw, y_raw)
            } else {
                self.b.ins().iadd(x_raw, y_raw)
            };
            let ovf = if sub {
                let xy = self.b.ins().bxor(x_raw, y_raw);
                let xr = self.b.ins().bxor(x_raw, raw);
                self.b.ins().band(xy, xr)
            } else {
                let xr = self.b.ins().bxor(x_raw, raw);
                let yr = self.b.ins().bxor(y_raw, raw);
                self.b.ins().band(xr, yr)
            };
            let sat = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, ovf, 0);
            let sign_bit = self.b.ins().ushr_imm_u(x_raw, 63);
            let smax = self.b.ins().iconst(I64, i64::MAX);
            let clamp = self.b.ins().iadd(smax, sign_bit);
            (self.b.ins().select(sat, clamp, raw), sat)
        };
        self.set_fpsr_qc_if(sat);
        let out64 = self.b.ins().scalar_to_vector(I64X2, res64);
        self.vcast(out64, I8X16)
    }

    /// Emits bit-exact vector `SQADD` / `UQADD` / `SQSUB` / `UQSUB` with
    /// branchless `FPSR.QC` tracking over active lanes only (`!q` masks high 64 bits).
    fn emit_sat_add_sub_vec(
        &mut self,
        q: bool,
        u: bool,
        sub: bool,
        size: u8,
        av: Value,
        bv: Value,
    ) -> Value {
        let ty = vec_type(size);
        let width = 8u32 << size;
        // Native saturating ops on I8X16/I16X8, exact SIMD bit-math on I32X4/I64X2.
        let (res, sat_vec) = if size <= 1 {
            let res = match (u, sub) {
                (true, false) => self.b.ins().uadd_sat(av, bv),
                (true, true) => self.b.ins().usub_sat(av, bv),
                (false, false) => self.b.ins().sadd_sat(av, bv),
                (false, true) => self.b.ins().ssub_sat(av, bv),
            };
            let wrap = if sub {
                self.b.ins().isub(av, bv)
            } else {
                self.b.ins().iadd(av, bv)
            };
            let sat_vec = self.b.ins().bxor(res, wrap);
            (res, sat_vec)
        } else if u {
            if sub {
                let diff = self.b.ins().isub(av, bv);
                let sat_mask = self.b.ins().icmp(IntCC::UnsignedLessThan, av, bv);
                (self.b.ins().band_not(diff, sat_mask), sat_mask)
            } else {
                let sum = self.b.ins().iadd(av, bv);
                let sat_mask = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, av);
                (self.b.ins().bor(sum, sat_mask), sat_mask)
            }
        } else {
            let raw = if sub {
                self.b.ins().isub(av, bv)
            } else {
                self.b.ins().iadd(av, bv)
            };
            let ovf = if sub {
                let xy = self.b.ins().bxor(av, bv);
                let xr = self.b.ins().bxor(av, raw);
                self.b.ins().band(xy, xr)
            } else {
                let xr = self.b.ins().bxor(av, raw);
                let yr = self.b.ins().bxor(bv, raw);
                self.b.ins().band(xr, yr)
            };
            let z = self.vzero(ty);
            let sat_mask = self.b.ins().icmp(IntCC::SignedLessThan, ovf, z);
            let sign_bit = self.emit_vec_shr(av, ty, width, width - 1, true);
            let smax = self.vconst_u128(ty, splat_lane_mask(size, (1u64 << (width - 1)) - 1));
            let clamp = self.b.ins().iadd(smax, sign_bit);
            (self.b.ins().bitselect(sat_mask, clamp, raw), sat_mask)
        };
        let sat_active = self.finish_q(sat_vec, q);
        let any_sat = self.b.ins().vany_true(sat_active);
        self.set_fpsr_qc_if(any_sat);
        self.finish_q(res, q)
    }

    /// Scalar 64-bit variable shift (`SSHL`/`USHL` lane): amount is signed `b as i8`.
    fn emit_var_shift_i64(&mut self, u: bool, x: Value, b: Value) -> Value {
        let amt8 = self.b.ins().ireduce(I8, b);
        let amt = self.b.ins().sextend(I32, amt8);
        let is_neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, amt, 0);
        let zero64 = self.b.ins().iconst(I64, 0);

        let shl_val = self.b.ins().ishl(x, amt);
        let l_over = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, amt, 64);
        let left = self.b.ins().select(l_over, zero64, shl_val);

        let r = self.b.ins().ineg(amt);
        let r_over = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, r, 64);
        let c63 = self.b.ins().iconst(I32, 63);
        let r_clamped = self.b.ins().select(r_over, c63, r);
        let right = if u {
            let shr = self.b.ins().ushr(x, r_clamped);
            self.b.ins().select(r_over, zero64, shr)
        } else {
            // For signed `SSHL`, `sshr(x, 63)` is exact for all `r >= 64`.
            self.b.ins().sshr(x, r_clamped)
        };
        self.b.ins().select(is_neg, right, left)
    }

    /// Branchless per-lane variable shift (`SSHL`/`USHL`) for all sizes `B/H/S/D`.
    fn emit_var_shift(&mut self, u: bool, scalar: bool, size: u8, av: Value, bv: Value) -> Value {
        if size == 3 {
            let a0 = self.b.ins().extractlane(av, 0);
            let b0 = self.b.ins().extractlane(bv, 0);
            let r0 = self.emit_var_shift_i64(u, a0, b0);
            let out64 = self.b.ins().scalar_to_vector(I64X2, r0);
            if scalar {
                return out64;
            }
            let a1 = self.b.ins().extractlane(av, 1);
            let b1 = self.b.ins().extractlane(bv, 1);
            let r1 = self.emit_var_shift_i64(u, a1, b1);
            return self.b.ins().insertlane(out64, r1, 1);
        }

        let ty = vec_type(size);
        let width = 8u32 << size;
        let stages = 3 + size; // 3 for B(8), 4 for H(16), 5 for S(32)
        // Sign-extend low byte of each lane of `bv` to lane width (`-128..=127`).
        let amt = if size == 0 {
            bv
        } else {
            let sh = self.b.ins().iconst(I32, (width - 8) as i64);
            let hi = self.b.ins().ishl(bv, sh);
            self.b.ins().sshr(hi, sh)
        };
        let z = self.vzero(ty);
        let is_neg = self.b.ins().icmp(IntCC::SignedLessThan, amt, z);
        let w_vec = self.vconst_u128(ty, splat_lane_mask(size, width as u64));
        let in_l = self.b.ins().icmp(IntCC::UnsignedLessThan, amt, w_vec);
        let neg_amt = self.b.ins().ineg(amt);
        let in_r = self.b.ins().icmp(IntCC::UnsignedLessThan, neg_amt, w_vec);

        let mut left = av;
        let mut right = av;
        for k in 0..stages {
            let step = 1u32 << k;
            let bit_mask = self.vconst_u128(ty, splat_lane_mask(size, step as u64));
            let sh = self.b.ins().iconst(I32, step as i64);

            let lb = self.b.ins().band(amt, bit_mask);
            let lm = self.b.ins().icmp(IntCC::NotEqual, lb, z);
            let ls = self.b.ins().ishl(left, sh);
            left = self.b.ins().bitselect(lm, ls, left);

            let rb = self.b.ins().band(neg_amt, bit_mask);
            let rm = self.b.ins().icmp(IntCC::NotEqual, rb, z);
            let rs = self.emit_vec_shr(right, ty, width, step, u);
            right = self.b.ins().bitselect(rm, rs, right);
        }
        left = self.b.ins().band(left, in_l);
        let r_over = if u {
            z
        } else {
            self.emit_vec_shr(av, ty, width, width - 1, false)
        };
        right = self.b.ins().bitselect(in_r, right, r_over);
        self.b.ins().bitselect(is_neg, right, left)
    }

    fn widen_half(&mut self, v: Value, narrow_ty: Type, unsigned: bool, high: bool) -> Value {
        let nv = self.vcast(v, narrow_ty);
        match (unsigned, high) {
            (false, false) => self.b.ins().swiden_low(nv),
            (false, true) => self.b.ins().swiden_high(nv),
            (true, false) => self.b.ins().uwiden_low(nv),
            (true, true) => self.b.ins().uwiden_high(nv),
        }
    }
}

fn splat_lane_mask(size: u8, lane_val: u64) -> u128 {
    let width = 8u32 << size;
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let lane = lane_val & mask;
    let mut out = 0u128;
    for i in 0..(128 / width) {
        out |= (lane as u128) << (i * width);
    }
    out
}

/// Builds `(even_mask, odd_mask)` for pairwise ops (`ADDP`, `SMAXP`, `UMINP`, ...).
fn pairwise_masks(size: u8, q: bool) -> ([u8; 16], [u8; 16]) {
    let lane_bytes = 1usize << size;
    let count = (if q { 16 } else { 8 }) >> size;
    let half = count / 2;
    let mut evens = [0u8; 16];
    let mut odds = [0u8; 16];
    for i in 0..count {
        let base = if i < half { 0usize } else { 16usize };
        let pair_idx = i % half;
        let e_off = base + (2 * pair_idx) * lane_bytes;
        let o_off = base + (2 * pair_idx + 1) * lane_bytes;
        for b in 0..lane_bytes {
            evens[i * lane_bytes + b] = (e_off + b) as u8;
            odds[i * lane_bytes + b] = (o_off + b) as u8;
        }
    }
    (evens, odds)
}

/// Builds a 16-byte shuffle mask for `REV64`/`REV32`/`REV16`.
fn rev_mask(size: u8, container: u8) -> [u8; 16] {
    let lane_bytes = 1usize << size;
    let lanes = 16 / lane_bytes;
    let group = (1usize << (container - size)) - 1;
    let mut mask = [0u8; 16];
    for i in 0..lanes {
        let src_lane = i ^ group;
        for b in 0..lane_bytes {
            mask[i * lane_bytes + b] = (src_lane * lane_bytes + b) as u8;
        }
    }
    mask
}

/// Builds a 16-byte shuffle mask extracting the low byte/half/word of each
/// double-width lane into bytes `0..8` (for `XTN` and `SHRN`).
fn xtn_mask(size: u8) -> [u8; 16] {
    let lane_bytes = 1usize << size;
    let wide_bytes = lane_bytes * 2;
    let count = 8 / lane_bytes;
    let mut mask = [0u8; 16];
    for i in 0..count {
        for b in 0..lane_bytes {
            mask[i * lane_bytes + b] = (i * wide_bytes + b) as u8;
        }
    }
    mask
}

/// Builds a 16-byte shuffle mask for `UZP1`/`UZP2`, `TRN1`/`TRN2`, `ZIP1`/`ZIP2`.
fn permute_mask(size: u8, q: bool, opcode: u8) -> [u8; 16] {
    let lane_bytes = 1usize << size;
    let count = (if q { 16 } else { 8 }) >> size;
    let part = (opcode >> 2) as usize;
    let mut mask = [0u8; 16];
    for i in 0..count {
        let (from_b, src_lane) = match opcode & 3 {
            1 => {
                // UZP
                let j = 2 * i + part;
                if j < count {
                    (false, j)
                } else {
                    (true, j - count)
                }
            }
            2 => {
                // TRN
                (i & 1 != 0, (i & !1) | part)
            }
            _ => {
                // ZIP
                (i & 1 != 0, part * (count / 2) + i / 2)
            }
        };
        let base = if from_b { 16usize } else { 0usize };
        for b in 0..lane_bytes {
            mask[i * lane_bytes + b] = (base + src_lane * lane_bytes + b) as u8;
        }
    }
    mask
}
