//! Multi-block intra-page A64 → Cranelift IR lifter.
//!
//! Each compiled region starts at `start_idx` inside a single 4 KiB physical
//! page (`insns: &[Insn; 1024]`) and discovers reachable intra-page basic blocks
//! (including loops!) up to `MAX_BLOCKS` / `MAX_INSNS`. Guest GPRs, `SP`, and
//! `NZCV` are promoted to Cranelift SSA variables so Cranelift keeps hot
//! registers and loop state in native x86-64 registers across iterations.
//!
//! Guest loads and stores emit an inline x86-64 software TLB lookup; cold
//! TLB-miss / MMIO / cross-page accesses call into Rust helpers, and only
//! faults or SMC jump to the shared epilogue to flush live architectural state
//! with zero spills on the TLB-hit fast path.

use super::super::TIMER_HZ;
use super::super::crypto;
use super::super::decode::{
    Address, AtomicOp, BarrierKind, Binary, Bitfield, CryptoOp, Data, FpBinary, FpUnary, Index,
    Insn, Logic, MoveWide, Multiply, Round, Select, Shift, Unary,
};
use super::super::mmu::{Access, Regime};
use super::super::sysreg::{
    CNTFRQ_EL0, CNTPCT_EL0, CNTV_CTL_EL0, CNTV_CVAL_EL0, CNTV_TVAL_EL0, CNTVCT_EL0, CTR, CTR_EL0,
    CURRENT_EL, DAIF, DC_CIVAC, DC_CVAC, DC_CVAU, DC_ZVA, DCZID_EL0, ELR_EL1, ESR_EL1, FAR_EL1,
    FPCR, FPCR_MASK, FPSR, FPSR_MASK, IC_IVAU, NZCV, SP_EL0, SPSR_EL1, Sys, TPIDR_EL0, TPIDR_EL1,
    TPIDRRO_EL0, TTBR0_EL1, TTBR1_EL1, Timer, VBAR_EL1, dczid_value,
};
use super::simd_lift;
use super::{
    EXIT_CONTINUE, EXIT_FALLBACK, EXIT_FAULT, EXIT_IRQ_YIELD, EXIT_SP_ALIGN, L1_SLOTS, PATCH_NOP8,
    RSB_SLOTS, STATUS_EXCL_FAIL, STATUS_SMC, jit_atomic_rmw, jit_cache_maint_slow, jit_cas,
    jit_clock_now, jit_clrex, jit_crc, jit_dc_zva_slow, jit_lazy_nzcv, jit_ldp_slow, jit_ldxr,
    jit_load_slow, jit_patch_rsb_slot, jit_store_slow, jit_stp_slow, jit_stxr, jit_sync_tlb,
    jit_vldp_slow, jit_vload_slow, jit_vstore_slow, jit_vstp_slow, jit_write_ttbr,
};
use crate::board::Board;
use crate::cpu::Cpu;
use cranelift_codegen::FinalizedRelocTarget;
use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::immediates::Imm64;
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Block, ExtFuncData, ExternalName, FuncRef, GlobalValueData, InstBuilder,
    MemFlagsData, SigRef, Signature, StackSlot, StackSlotData, StackSlotKind, UserExternalName,
    Value,
    types::{I8, I8X16, I16, I32, I64, I64X2},
};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, control::ControlPlane};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::mem::offset_of;
use std::sync::{Arc, OnceLock};

/// Context flags encoded into the shared JIT block key and L1 slot.
pub const FLAG_USER: u8 = 1 << 0;
pub const FLAG_SP_ALIGN: u8 = 1 << 1;
pub const FLAG_FP_ENABLED: u8 = 1 << 2;
pub const FLAG_SP_SEL: u8 = 1 << 3;
pub const FLAG_LSE: u8 = 1 << 4;
pub const FLAG_DZE: u8 = 1 << 5;
pub const FLAG_CRYPTO: u8 = 1 << 6;
pub const FLAG_EL0_VCT: u8 = 1 << 7;

const MAX_BLOCKS: usize = 24;
const MAX_INSNS: usize = 384;
const MAX_DIRECT_EXITS: usize = 8;
const MAX_RSB_SLOTS: usize = 16;

// Internal exit-hint codes passed to `exit_blk` in the `ret_code` parameter.
// All continue/hint codes satisfy `(code & 7) == 0` so `ret_blk` masks with
// `& 7` to return exact `EXIT_CONTINUE` (0) while preserving 1..=4 statuses.
const EXIT_HINT_RET: u64 = 0x10;
const EXIT_HINT_DIRECT_BASE: u64 = 0x20;
const NS_DIRECT_EXIT: u32 = 1;
const NS_RSB_SLOT: u32 = 2;

// Exact compile-time offsets into `#[repr(C)] Cpu` (with `ArchState` at offset 0).
pub(super) const OFF_X0: i32 = offset_of!(Cpu, arch) as i32;
pub(super) const OFF_SP: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, sp)) as i32;
pub(super) const OFF_PC: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, pc)) as i32;
pub(super) const OFF_NZCV: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, nzcv)) as i32;
pub(super) const OFF_DAIF: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, daif)) as i32;
pub(super) const OFF_FPCR: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, fpcr)) as i32;
pub(super) const OFF_FPSR: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, fpsr)) as i32;
pub(super) const OFF_V0: i32 =
    (offset_of!(Cpu, arch) + offset_of!(crate::cpu::ArchState, v)) as i32;
pub(super) const OFF_TLB_MASKS: i32 = offset_of!(Cpu, tlb) as i32;
pub(super) const OFF_TLB_TABLES: i32 = OFF_TLB_MASKS + 16;
pub(super) const OFF_COUNTDOWN: i32 = offset_of!(Cpu, countdown) as i32;
pub(super) const OFF_BANKED_SP0: i32 = offset_of!(Cpu, banked_sp) as i32;
pub(super) const OFF_CPU_TLB_EPOCH: i32 = offset_of!(Cpu, tlb_epoch) as i32;
pub(super) const OFF_CPU_PENDING_TLB_ACK: i32 = offset_of!(Cpu, pending_tlb_ack) as i32;
pub(super) const OFF_CPU_CODE_EPOCH: i32 =
    (offset_of!(Cpu, jit) + offset_of!(super::JitState, code_epoch)) as i32;
pub(super) const OFF_RAM_CODE_EPOCH_PTR: i32 = offset_of!(Cpu, ram_code_epoch) as i32;
pub(super) const OFF_EXCL_ACTIVE_PTR: i32 = offset_of!(Cpu, excl_active_vcpus) as i32;
pub(super) const OFF_LSE_SLOT: i32 = offset_of!(Cpu, lse_slot) as i32;
pub(super) const OFF_CPU_IRQ: i32 = offset_of!(Cpu, irq) as i32;
pub(super) const OFF_TPIDR_EL0: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, tpidr_el0)) as i32;
pub(super) const OFF_TPIDRRO_EL0: i32 =
    (offset_of!(Cpu, sys) + offset_of!(Sys, tpidrro_el0)) as i32;
pub(super) const OFF_TPIDR_EL1: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, tpidr_el1)) as i32;
pub(super) const OFF_SPSR: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, spsr)) as i32;
pub(super) const OFF_ELR: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, elr)) as i32;
pub(super) const OFF_ESR: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, esr)) as i32;
pub(super) const OFF_FAR: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, far)) as i32;
pub(super) const OFF_VBAR: i32 = (offset_of!(Cpu, sys) + offset_of!(Sys, vbar)) as i32;
pub(super) const OFF_CNTV_CONTROL: i32 =
    (offset_of!(Cpu, sys) + offset_of!(Sys, cntv) + offset_of!(Timer, control)) as i32;
pub(super) const OFF_CNTV_COMPARE: i32 =
    (offset_of!(Cpu, sys) + offset_of!(Sys, cntv) + offset_of!(Timer, compare)) as i32;
pub(super) const OFF_TTBR0: i32 = (offset_of!(Cpu, regime) + offset_of!(Regime, ttbr)) as i32;
pub(super) const OFF_TTBR1: i32 = OFF_TTBR0 + 8;
pub(super) const OFF_L1_PTR: i32 = (offset_of!(Cpu, jit) + offset_of!(super::JitState, l1)) as i32;
pub(super) const OFF_L1_RX_BASE: i32 = OFF_L1_PTR + 8;
pub(super) const OFF_L1_EPOCH: i32 = OFF_L1_PTR + 16;
pub(super) const OFF_RSB_TOP: i32 =
    (offset_of!(Cpu, jit) + offset_of!(super::JitState, rsb_top)) as i32;
pub(super) const OFF_RSB: i32 = (offset_of!(Cpu, jit) + offset_of!(super::JitState, rsb)) as i32;
pub(super) const OFF_T1_HITS: i32 =
    (offset_of!(Cpu, jit) + offset_of!(super::JitState, t1_hits)) as i32;
pub(super) const OFF_HELPER_RET: i32 =
    (offset_of!(Cpu, jit) + offset_of!(super::JitState, helper_ret)) as i32;
pub(super) const OFF_BOARD_PTR: i32 =
    (offset_of!(Cpu, jit) + offset_of!(super::JitState, board_ptr)) as i32;
pub(super) const OFF_BOARD_TLB_EPOCH: i32 = offset_of!(Board, tlb_epoch) as i32;

/// Shared immutable host TargetIsa (built once per process).
static HOST_ISA: OnceLock<Arc<dyn TargetIsa>> = OnceLock::new();

pub fn host_isa() -> &'static Arc<dyn TargetIsa> {
    HOST_ISA.get_or_init(|| {
        let mut flags = settings::builder();
        flags.set("opt_level", "none").unwrap();
        // Required by Cranelift's x86-64 `CallConv::Tail` `return_call_indirect` emitter.
        flags.set("preserve_frame_pointers", "true").unwrap();
        // Our W^X code cache never registers DWARF unwind tables.
        flags.set("unwind_info", "false").unwrap();
        // Run Cranelift's full CLIF verifier in debug/test builds; skip in release.
        #[cfg(not(debug_assertions))]
        flags.set("enable_verifier", "false").unwrap();
        cranelift_native::builder()
            .expect("host x86-64 ISA supported by Cranelift")
            .finish(settings::Flags::new(flags))
            .expect("finish Cranelift TargetIsa")
    })
}

/// Per-vCPU reusable Cranelift compilation state (allocated lazily).
pub struct Compiler {
    shadow: bool,
    ctx: Context,
    fbc: FunctionBuilderContext,
    /// Reused buffer for appending trailing direct-link stubs and RSB slots
    /// with zero per-compile heap allocations.
    final_buf: Vec<u8>,
}

impl Default for Compiler {
    fn default() -> Self {
        Self {
            shadow: false,
            ctx: Context::new(),
            fbc: FunctionBuilderContext::new(),
            final_buf: Vec::with_capacity(4096),
        }
    }
}

/// Whether `insn` is natively lifted by this Cranelift backend under `flags`.
#[inline]
pub fn is_lifted(insn: Insn, flags: u8) -> bool {
    let user = flags & FLAG_USER != 0;
    let fp = flags & FLAG_FP_ENABLED != 0;
    let sp_sel = flags & FLAG_SP_SEL != 0;
    let lse = flags & FLAG_LSE != 0;
    let dze = flags & FLAG_DZE != 0;
    let crypto = flags & FLAG_CRYPTO != 0;
    let el0_vct = flags & FLAG_EL0_VCT != 0;
    match insn {
        Insn::AddSubImm { .. }
        | Insn::LogicImm { .. }
        | Insn::MoveWide { .. }
        | Insn::Bitfield { .. }
        | Insn::Extract { .. }
        | Insn::Adr { .. }
        | Insn::LogicReg { .. }
        | Insn::AddSubShift { .. }
        | Insn::AddSubExtend { .. }
        | Insn::AddSubCarry { .. }
        | Insn::CondCompare { .. }
        | Insn::CondSelect { .. }
        | Insn::Multiply { .. }
        | Insn::Binary { .. }
        | Insn::Unary { .. }
        | Insn::Branch { .. }
        | Insn::BranchCond { .. }
        | Insn::CompareBranch { .. }
        | Insn::TestBranch { .. }
        | Insn::BranchReg { .. }
        | Insn::Barrier(_)
        | Insn::Clrex
        | Insn::LoadExclusive { .. }
        | Insn::StoreExclusive { .. }
        | Insn::Prefetch => true,
        Insn::Cas { .. } | Insn::Atomic { .. } => lse,
        Insn::Crypto { .. } => fp && crypto,
        Insn::FpMoveGeneral { .. }
        | Insn::FpImm { .. }
        | Insn::FpCondSelect { .. }
        | Insn::FpUnary {
            op: FpUnary::Mov | FpUnary::Abs | FpUnary::Neg | FpUnary::Sqrt,
            ..
        }
        | Insn::FpBinary {
            op: FpBinary::Add | FpBinary::Sub | FpBinary::Mul | FpBinary::NegMul | FpBinary::Div,
            ..
        }
        | Insn::FpMulAdd { .. }
        | Insn::FpCompare { .. }
        | Insn::FpConvert {
            from: 2 | 3,
            to: 2 | 3,
            ..
        }
        | Insn::IntToFp { fbits: 0, .. }
        | Insn::FpToInt {
            round: Round::Zero,
            fbits: 0,
            ..
        } => fp,
        Insn::Simd(word) => fp && simd_lift::decode_lifted(word).is_some(),
        // YIELD=1 never traps; WFE=2 never traps at EL1 (EL0 WFE may trap on SCTLR.nTWE).
        Insn::Hint(h) => h != 2 || !user,
        Insn::MsrImm {
            op1: 3, op2: 6 | 7, ..
        } => !user,
        Insn::Load { data, .. } => data != Data::Vector || fp,
        Insn::Store { vector, .. } => !vector || fp,
        Insn::LoadPair { data, .. } => data != Data::Vector || fp,
        Insn::StorePair { vector, size, .. } => (!vector && size < 4) || (vector && fp),
        Insn::System {
            read: true, key, ..
        } => match key {
            TPIDR_EL0 | TPIDRRO_EL0 | NZCV | DCZID_EL0 => true,
            FPCR | FPSR => fp,
            TPIDR_EL1 | DAIF | CURRENT_EL | CNTPCT_EL0 | CNTV_TVAL_EL0 | CNTV_CTL_EL0
            | CNTV_CVAL_EL0 | SPSR_EL1 | ELR_EL1 | ESR_EL1 | FAR_EL1 | VBAR_EL1 | TTBR0_EL1
            | TTBR1_EL1 | CTR_EL0 => !user,
            CNTVCT_EL0 | CNTFRQ_EL0 => !user || el0_vct,
            SP_EL0 => !user && sp_sel,
            _ => false,
        },
        Insn::System {
            read: false, key, ..
        } => match key {
            TPIDR_EL0 | NZCV => true,
            FPCR | FPSR => fp,
            TPIDR_EL1 | TPIDRRO_EL0 | DAIF | CNTV_TVAL_EL0 | CNTV_CTL_EL0 | CNTV_CVAL_EL0
            | SPSR_EL1 | ELR_EL1 | ESR_EL1 | FAR_EL1 | VBAR_EL1 | TTBR0_EL1 | TTBR1_EL1
            | DC_CVAC | DC_CVAU | DC_CIVAC | IC_IVAU => !user,
            DC_ZVA => !user || dze,
            SP_EL0 => !user && sp_sel,
            _ => false,
        },
        _ => false,
    }
}

/// Fused constant-materialization (`MOVZ`/`MOVN` + `MOVK+`) or PC-relative
/// address (`ADRP`/`ADR` + `ADD`/`SUB imm`) sequence within one basic block.
#[derive(Clone, Copy)]
pub(super) enum ConstAdrFusion {
    MoveConst { rd: u8, val: u64, consumed: usize },
    AdrAdd { rd: u8, page: bool, add: i64 },
}

/// Detects `MOVZ`/`MOVN` + 1+ `MOVK` (same `rd < 31`) or `ADRP`/`ADR` + `ADD`/`SUB imm`
/// (`wide`, `flags: false`, `rd2 == rd == rn < 31`) at `insns[idx..blk_end]`.
#[inline]
pub(super) fn detect_const_or_adr_fusion(
    insns: &[Insn; 1024],
    idx: usize,
    blk_end: usize,
) -> Option<ConstAdrFusion> {
    if idx + 1 >= blk_end {
        return None;
    }
    match insns[idx] {
        Insn::MoveWide {
            wide,
            op: op @ (MoveWide::Zero | MoveWide::Inverted),
            rd,
            imm,
            shift,
        } if rd < 31 => {
            let shifted = (imm as u64) << shift;
            let mut val = match op {
                MoveWide::Zero => {
                    if wide {
                        shifted
                    } else {
                        shifted & 0xffff_ffff
                    }
                }
                MoveWide::Inverted => {
                    if wide {
                        !shifted
                    } else {
                        (!shifted) & 0xffff_ffff
                    }
                }
                MoveWide::Keep => unreachable!(),
            };
            let mut consumed = 1usize;
            while idx + consumed < blk_end {
                if let Insn::MoveWide {
                    wide: w2,
                    op: MoveWide::Keep,
                    rd: rd2,
                    imm: imm2,
                    shift: s2,
                } = insns[idx + consumed]
                    && rd2 == rd
                {
                    val = (val & !(0xffffu64 << s2)) | ((imm2 as u64) << s2);
                    if !w2 {
                        val &= 0xffff_ffff;
                    }
                    consumed += 1;
                } else {
                    break;
                }
            }
            (consumed >= 2).then_some(ConstAdrFusion::MoveConst { rd, val, consumed })
        }
        Insn::Adr { rd, page, offset } if rd < 31 => {
            if let Insn::AddSubImm {
                wide: true,
                sub,
                flags: false,
                rd: rd2,
                rn: rn2,
                imm,
            } = insns[idx + 1]
                && rd2 == rd
                && rn2 == rd
            {
                let base = if page {
                    (offset as i64).wrapping_shl(12)
                } else {
                    offset as i64
                };
                let delta = if sub { -(imm as i64) } else { imm as i64 };
                Some(ConstAdrFusion::AdrAdd {
                    rd,
                    page,
                    add: base.wrapping_add(delta),
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Intra-page target instruction index (`0..1024`) if `idx + offset/4` stays on
/// the same 4 KiB page.
#[inline]
fn intra_page_target(idx: usize, byte_offset: i32) -> Option<usize> {
    if byte_offset & 3 != 0 {
        return None;
    }
    let target = idx as i64 + (byte_offset as i64 >> 2);
    (0..1024).contains(&target).then_some(target as usize)
}

#[derive(Clone, Copy)]
pub(super) struct RegMask {
    /// Bit `r` (0..31) set if `x[r]` is read or written.
    pub(super) gpr: u32,
    /// Bit `v` (0..32) set if `v[v]` is read or written.
    pub(super) vec: u32,
    pub(super) sp: bool,
    pub(super) nzcv: bool,
}

impl RegMask {
    const EMPTY: Self = Self {
        gpr: 0,
        vec: 0,
        sp: false,
        nzcv: false,
    };

    #[inline]
    pub(super) fn add_gpr(&mut self, r: u8) {
        if r < 31 {
            self.gpr |= 1u32 << r;
        }
    }

    #[inline]
    pub(super) fn add_gpr_sp(&mut self, r: u8) {
        if r < 31 {
            self.gpr |= 1u32 << r;
        } else {
            self.sp = true;
        }
    }

    #[inline]
    pub(super) fn add_vec(&mut self, v: u8) {
        self.vec |= 1u32 << (v & 31);
    }
}

/// Records which registers `insn` reads and writes so the prologue loads only
/// used registers and exits flush only written registers.
fn scan_regs(insn: Insn, read: &mut RegMask, write: &mut RegMask) {
    match insn {
        Insn::AddSubImm { flags, rd, rn, .. } => {
            read.add_gpr_sp(rn);
            if flags {
                write.nzcv = true;
                write.add_gpr(rd);
            } else {
                write.add_gpr_sp(rd);
            }
        }
        Insn::LogicImm { flags, rd, rn, .. } => {
            read.add_gpr(rn);
            if flags {
                write.nzcv = true;
                write.add_gpr(rd);
            } else {
                write.add_gpr_sp(rd);
            }
        }
        Insn::MoveWide { op, rd, .. } => {
            if op == MoveWide::Keep {
                read.add_gpr(rd);
            }
            write.add_gpr(rd);
        }
        Insn::Bitfield { op, rd, rn, .. } => {
            read.add_gpr(rn);
            if op == Bitfield::Insert {
                read.add_gpr(rd);
            }
            write.add_gpr(rd);
        }
        Insn::Extract { rd, rn, rm, .. } => {
            read.add_gpr(rn);
            read.add_gpr(rm);
            write.add_gpr(rd);
        }
        Insn::Adr { rd, .. } => write.add_gpr(rd),
        Insn::LogicReg {
            flags, rd, rn, rm, ..
        }
        | Insn::AddSubShift {
            flags, rd, rn, rm, ..
        } => {
            read.add_gpr(rn);
            read.add_gpr(rm);
            if flags {
                write.nzcv = true;
            }
            write.add_gpr(rd);
        }
        Insn::AddSubExtend {
            flags, rd, rn, rm, ..
        } => {
            read.add_gpr_sp(rn);
            read.add_gpr(rm);
            if flags {
                write.nzcv = true;
                write.add_gpr(rd);
            } else {
                write.add_gpr_sp(rd);
            }
        }
        Insn::AddSubCarry {
            flags, rd, rn, rm, ..
        } => {
            read.add_gpr(rn);
            read.add_gpr(rm);
            read.nzcv = true;
            if flags {
                write.nzcv = true;
            }
            write.add_gpr(rd);
        }
        Insn::CondCompare {
            imm, rn, operand, ..
        } => {
            read.add_gpr(rn);
            if !imm {
                read.add_gpr(operand);
            }
            read.nzcv = true;
            write.nzcv = true;
        }
        Insn::CondSelect { rd, rn, rm, .. } => {
            read.add_gpr(rn);
            read.add_gpr(rm);
            read.nzcv = true;
            write.add_gpr(rd);
        }
        Insn::Multiply {
            op, rd, rn, rm, ra, ..
        } => {
            read.add_gpr(rn);
            read.add_gpr(rm);
            if !matches!(op, Multiply::SignedHigh | Multiply::UnsignedHigh) {
                read.add_gpr(ra);
            }
            write.add_gpr(rd);
        }
        Insn::Binary { rd, rn, rm, .. } => {
            read.add_gpr(rn);
            read.add_gpr(rm);
            write.add_gpr(rd);
        }
        Insn::Unary { rd, rn, .. } => {
            read.add_gpr(rn);
            write.add_gpr(rd);
        }
        Insn::Branch { link, .. } => {
            if link {
                write.add_gpr(30);
            }
        }
        Insn::BranchCond { .. } => {
            read.nzcv = true;
        }
        Insn::CompareBranch { rt, .. } | Insn::TestBranch { rt, .. } => {
            read.add_gpr(rt);
        }
        Insn::BranchReg { link, rn } => {
            read.add_gpr(rn);
            if link {
                write.add_gpr(30);
            }
        }
        Insn::Load {
            data,
            rt,
            rn,
            address,
            ..
        } => {
            match address {
                Address::Immediate { index, .. } => {
                    read.add_gpr_sp(rn);
                    if index != Index::Offset {
                        write.add_gpr_sp(rn);
                    }
                }
                Address::Register { rm, .. } => {
                    read.add_gpr_sp(rn);
                    read.add_gpr(rm);
                }
                Address::Literal { .. } => (),
            }
            if data != Data::Vector {
                write.add_gpr(rt);
            } else {
                write.add_vec(rt);
            }
        }
        Insn::Store {
            vector,
            rt,
            rn,
            address,
            ..
        } => {
            if !vector {
                read.add_gpr(rt);
            } else {
                read.add_vec(rt);
            }
            match address {
                Address::Immediate { index, .. } => {
                    read.add_gpr_sp(rn);
                    if index != Index::Offset {
                        write.add_gpr_sp(rn);
                    }
                }
                Address::Register { rm, .. } => {
                    read.add_gpr_sp(rn);
                    read.add_gpr(rm);
                }
                Address::Literal { .. } => (),
            }
        }
        Insn::LoadPair {
            data,
            rt,
            rt2,
            rn,
            index,
            ..
        } => {
            read.add_gpr_sp(rn);
            if index != Index::Offset {
                write.add_gpr_sp(rn);
            }
            if data != Data::Vector {
                write.add_gpr(rt);
                write.add_gpr(rt2);
            } else {
                write.add_vec(rt);
                write.add_vec(rt2);
            }
        }
        Insn::StorePair {
            vector,
            rt,
            rt2,
            rn,
            index,
            ..
        } => {
            if !vector {
                read.add_gpr(rt);
                read.add_gpr(rt2);
            } else {
                read.add_vec(rt);
                read.add_vec(rt2);
            }
            read.add_gpr_sp(rn);
            if index != Index::Offset {
                write.add_gpr_sp(rn);
            }
        }
        Insn::System {
            read: is_read,
            key,
            rt,
        } => {
            if is_read {
                write.add_gpr(rt);
                if key == NZCV {
                    read.nzcv = true;
                }
            } else {
                read.add_gpr(rt);
                if key == NZCV {
                    write.nzcv = true;
                }
            }
        }
        Insn::LoadExclusive {
            pair, rt, rt2, rn, ..
        } => {
            read.add_gpr_sp(rn);
            write.add_gpr(rt);
            if pair {
                write.add_gpr(rt2);
            }
        }
        Insn::StoreExclusive {
            pair,
            exclusive,
            rs,
            rt,
            rt2,
            rn,
            ..
        } => {
            read.add_gpr_sp(rn);
            read.add_gpr(rt);
            if pair {
                read.add_gpr(rt2);
            }
            if exclusive {
                write.add_gpr(rs);
            }
        }
        Insn::Cas {
            pair, rs, rt, rn, ..
        } => {
            read.add_gpr_sp(rn);
            read.add_gpr(rs);
            write.add_gpr(rs);
            read.add_gpr(rt);
            if pair {
                read.add_gpr(rs + 1);
                write.add_gpr(rs + 1);
                read.add_gpr(rt + 1);
            }
        }
        Insn::Atomic { rs, rt, rn, .. } => {
            read.add_gpr_sp(rn);
            read.add_gpr(rs);
            write.add_gpr(rt);
        }
        Insn::Crypto { op, rd, rn, rm } => {
            read.add_vec(rd);
            read.add_vec(rn);
            if crypto::is_three_reg(op) {
                read.add_vec(rm);
            }
            write.add_vec(rd);
        }
        Insn::FpMoveGeneral {
            to_general,
            high,
            rd,
            rn,
            ..
        } => {
            if to_general {
                read.add_vec(rn);
                write.add_gpr(rd);
            } else {
                read.add_gpr(rn);
                if high {
                    read.add_vec(rd);
                }
                write.add_vec(rd);
            }
        }
        Insn::FpImm { rd, .. } => {
            write.add_vec(rd);
        }
        Insn::FpUnary { rd, rn, .. } | Insn::FpConvert { rd, rn, .. } => {
            read.add_vec(rn);
            write.add_vec(rd);
        }
        Insn::FpBinary { rd, rn, rm, .. } => {
            read.add_vec(rn);
            read.add_vec(rm);
            write.add_vec(rd);
        }
        Insn::FpMulAdd { rd, rn, rm, ra, .. } => {
            read.add_vec(rn);
            read.add_vec(rm);
            read.add_vec(ra);
            write.add_vec(rd);
        }
        Insn::FpCompare { zero, rn, rm, .. } => {
            read.add_vec(rn);
            if !zero {
                read.add_vec(rm);
            }
            write.nzcv = true;
        }
        Insn::IntToFp { rd, rn, .. } => {
            read.add_gpr(rn);
            write.add_vec(rd);
        }
        Insn::FpToInt { rd, rn, .. } => {
            read.add_vec(rn);
            write.add_gpr(rd);
        }
        Insn::FpCondSelect { rd, rn, rm, .. } => {
            read.add_vec(rn);
            read.add_vec(rm);
            read.nzcv = true;
            write.add_vec(rd);
        }
        Insn::Simd(word) => {
            if let Some(op) = simd_lift::decode_lifted(word) {
                simd_lift::scan_simd_regs(op, read, write);
            }
        }
        _ => (),
    }
}

#[derive(Clone, Copy, Default)]
struct DiscoveredBlock {
    start: usize,
    /// Exclusive end index (`start < end <= 1024`).
    end: usize,
}

/// Stack-allocated list of discovered basic blocks (`len <= MAX_BLOCKS`).
struct DiscoveredRegion {
    blocks: [DiscoveredBlock; MAX_BLOCKS],
    len: usize,
}

impl DiscoveredRegion {
    #[inline]
    fn as_slice(&self) -> &[DiscoveredBlock] {
        &self.blocks[..self.len]
    }
}

/// Stack-allocated map from guest block start index to Cranelift [`Block`].
/// How a basic block treats incoming `NZCV` before its first flag-setter.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NzcvKill {
    /// May read `NZCV` or exit without unconditionally killing it.
    Live,
    /// Only pure ALU and faultable scalar/pair loads/stores precede an
    /// unconditional flag-setter: incoming `NZCV` is observable ONLY on a
    /// cold fault/SMC/SP-align exit (resolved lazily in `exit_blk`).
    ExceptFault,
    /// Only pure non-faulting ALU precedes an unconditional flag-setter.
    Always,
}

struct RegionBlocks {
    entries: [(usize, Block, NzcvKill); MAX_BLOCKS],
    len: usize,
}

impl RegionBlocks {
    #[inline]
    fn get(&self, start: usize) -> Option<(Block, NzcvKill)> {
        self.entries[..self.len]
            .iter()
            .find_map(|&(s, blk, kills)| (s == start).then_some((blk, kills)))
    }
}

/// Classifies whether `blk` unconditionally overwrites all 4 bits of `NZCV`
/// before any instruction that can read `NZCV` (either always, or except on a
/// cold memory fault/SMC/SP-align exit).
fn classify_nzcv_kill(insns: &[Insn; 1024], blk: DiscoveredBlock) -> NzcvKill {
    let mut saw_faultable = false;
    for &insn in &insns[blk.start..blk.end] {
        match insn {
            Insn::AddSubImm { flags: true, .. }
            | Insn::AddSubShift { flags: true, .. }
            | Insn::AddSubExtend { flags: true, .. }
            | Insn::LogicImm { flags: true, .. }
            | Insn::LogicReg { flags: true, .. }
            | Insn::System {
                read: false,
                key: NZCV,
                ..
            } => {
                return if saw_faultable {
                    NzcvKill::ExceptFault
                } else {
                    NzcvKill::Always
                };
            }
            Insn::AddSubImm { flags: false, .. }
            | Insn::AddSubShift { flags: false, .. }
            | Insn::AddSubExtend { flags: false, .. }
            | Insn::LogicImm { flags: false, .. }
            | Insn::LogicReg { flags: false, .. }
            | Insn::MoveWide { .. }
            | Insn::Bitfield { .. }
            | Insn::Extract { .. }
            | Insn::Adr { .. }
            | Insn::Multiply { .. }
            | Insn::Binary { .. }
            | Insn::Unary { .. }
            | Insn::FpMoveGeneral { .. }
            | Insn::FpImm { .. }
            | Insn::FpUnary {
                op: FpUnary::Mov | FpUnary::Abs | FpUnary::Neg,
                ..
            }
            | Insn::Hint(0)
            | Insn::Prefetch => continue,
            Insn::Load { .. }
            | Insn::Store { .. }
            | Insn::LoadPair { .. }
            | Insn::StorePair { .. } => {
                saw_faultable = true;
            }
            _ => return NzcvKill::Live,
        }
    }
    NzcvKill::Live
}

/// Discovers a bounded intra-page multi-block region starting at `start_idx`
/// without heap allocation. Returns `None` if `insns[start_idx]` is not lifted.
fn discover_region(insns: &[Insn; 1024], start_idx: usize, flags: u8) -> Option<DiscoveredRegion> {
    if !is_lifted(insns[start_idx], flags) {
        return None;
    }
    // Pass 1: BFS over reachable intra-page leaders using a fixed stack queue.
    let mut leaders = [0usize; MAX_BLOCKS];
    leaders[0] = start_idx;
    let mut n_leaders = 1usize;
    let mut head = 0usize;
    let mut visited_insns = 0usize;

    let push_leader = |leaders: &mut [usize; MAX_BLOCKS], n: &mut usize, t: usize| {
        if *n < MAX_BLOCKS && is_lifted(insns[t], flags) && !leaders[..*n].contains(&t) {
            leaders[*n] = t;
            *n += 1;
        }
    };

    while head < n_leaders {
        let mut idx = leaders[head];
        head += 1;
        while idx < 1024 && visited_insns < MAX_INSNS {
            let insn = insns[idx];
            if !is_lifted(insn, flags) {
                break;
            }
            visited_insns += 1;
            match insn {
                Insn::Branch {
                    link: false,
                    offset,
                } => {
                    if let Some(t) = intra_page_target(idx, offset) {
                        push_leader(&mut leaders, &mut n_leaders, t);
                    }
                    break;
                }
                Insn::Branch { link: true, .. }
                | Insn::BranchReg { .. }
                | Insn::System {
                    read: false,
                    key: TTBR0_EL1 | TTBR1_EL1 | CNTV_CTL_EL0,
                    ..
                } => break,
                Insn::BranchCond { offset, .. }
                | Insn::CompareBranch { offset, .. }
                | Insn::TestBranch { offset, .. } => {
                    if let Some(t) = intra_page_target(idx, offset) {
                        push_leader(&mut leaders, &mut n_leaders, t);
                    }
                    let fall = idx + 1;
                    if fall < 1024 {
                        push_leader(&mut leaders, &mut n_leaders, fall);
                    }
                    break;
                }
                _ => {
                    idx += 1;
                    if idx < 1024 && leaders[..n_leaders].contains(&idx) {
                        break;
                    }
                }
            }
        }
    }

    // Pass 2: build sorted non-overlapping block spans ending at terminators,
    // unlifted instructions, page end, or the next leader.
    leaders[..n_leaders].sort_unstable();
    let mut blocks = [DiscoveredBlock::default(); MAX_BLOCKS];
    let mut n_blocks = 0usize;
    let mut has_entry = false;
    for &start in &leaders[..n_leaders] {
        let mut idx = start;
        let mut count = 0usize;
        while idx < 1024 && count < MAX_INSNS {
            let insn = insns[idx];
            if !is_lifted(insn, flags) {
                break;
            }
            idx += 1;
            count += 1;
            if matches!(
                insn,
                Insn::Branch { .. }
                    | Insn::BranchCond { .. }
                    | Insn::CompareBranch { .. }
                    | Insn::TestBranch { .. }
                    | Insn::BranchReg { .. }
                    | Insn::System {
                        read: false,
                        key: TTBR0_EL1 | TTBR1_EL1 | CNTV_CTL_EL0,
                        ..
                    }
            ) {
                break;
            }
            if leaders[..n_leaders].contains(&idx) {
                break;
            }
        }
        if idx > start {
            if start == start_idx {
                has_entry = true;
            }
            blocks[n_blocks] = DiscoveredBlock { start, end: idx };
            n_blocks += 1;
        }
    }
    has_entry.then_some(DiscoveredRegion {
        blocks,
        len: n_blocks,
    })
}

/// Instruction position inside a compiled region (eliminates passing
/// `(idx, retired_before)` separately to every memory/atomic emitter).
#[derive(Clone, Copy)]
pub(super) struct InsnPos {
    pub(super) idx: usize,
    pub(super) retired_before: i64,
}

/// Indirect helper call signatures imported lazily into each region.
#[derive(Clone, Copy)]
pub(super) enum HelperSig {
    V1 = 0,
    R1 = 1,
    V2 = 2,
    V3 = 3,
    R4 = 4,
    R5 = 5,
    R6 = 6,
    R3 = 7,
    V4 = 8,
}

impl HelperSig {
    #[inline]
    fn shape(self) -> (usize, bool) {
        match self {
            Self::V1 => (1, false),
            Self::R1 => (1, true),
            Self::V2 => (2, false),
            Self::V3 => (3, false),
            Self::R4 => (4, true),
            Self::R5 => (5, true),
            Self::R6 => (6, true),
            Self::R3 => (3, true),
            Self::V4 => (4, false),
        }
    }
}

/// Deferred NZCV flag producer within the current basic block.
///
/// Lets `CMP`/`SUBS`/`CMN`/`ADDS`/`TST`/`ANDS` followed by `B.cond`/`CSEL`
/// lower directly to a single native x86 `cmp`/`test` + `jcc`/`cmov` and skips
/// NZCV bit-packing completely whenever a subsequent flag producer overwrites
/// NZCV before any read, fault, or exit.
#[derive(Clone, Copy)]
enum PendingFlags {
    None,
    /// `SUBS`/`CMP` (`a - b`; operands are `I64` if `wide`, `I32` if `!wide`).
    Sub {
        wide: bool,
        a: Value,
        b: Value,
        res: Option<Value>,
    },
    /// `ADDS`/`CMN` (`a + b`; operands are `I64` if `wide`, `I32` if `!wide`).
    Add {
        wide: bool,
        a: Value,
        b: Value,
        res: Option<Value>,
    },
    /// `ANDS`/`TST`/`BICS` (`C=0, V=0`; `res` is `I64` if `wide`, `I32` if `!wide`).
    Logic {
        wide: bool,
        res: Value,
    },
}

/// Returns `true` when `insns[start..blk_end]` reaches a guaranteed full
/// Store-Load fence (`DMB SY` or `DSB`) through strictly non-faulting,
/// non-memory, non-branching instructions. Any preceding `DMB SY` or `STLR`
/// fence is therefore absorbed by that later fence without weakening ARMv8
/// RCsc or fault-precise ordering.
pub(super) fn fence_absorbed_ahead(insns: &[Insn; 1024], start: usize, blk_end: usize) -> bool {
    for &insn in &insns[start..blk_end] {
        match insn {
            Insn::Barrier(BarrierKind::DmbFull | BarrierKind::Dsb) => return true,
            Insn::AddSubImm { .. }
            | Insn::AddSubShift { .. }
            | Insn::AddSubExtend { .. }
            | Insn::AddSubCarry { .. }
            | Insn::LogicImm { .. }
            | Insn::LogicReg { .. }
            | Insn::MoveWide { .. }
            | Insn::Bitfield { .. }
            | Insn::Extract { .. }
            | Insn::Adr { .. }
            | Insn::Multiply { .. }
            | Insn::Unary { .. }
            | Insn::Binary { .. }
            | Insn::CondSelect { .. }
            | Insn::CondCompare { .. }
            | Insn::Barrier(BarrierKind::DmbLd | BarrierKind::DmbSt)
            | Insn::Hint(0)
            | Insn::Prefetch => continue,
            _ => return false,
        }
    }
    false
}

/// Returns `true` when `insn` is guaranteed not to write guest memory, so an
/// already-drained x86-64 store buffer (`store_buf_clean`) remains empty after
/// `insn` completes (under x86 TSO, subsequent `DMB SY` needs no fence).
pub(super) fn insn_preserves_clean_store_buf(insn: Insn) -> bool {
    matches!(
        insn,
        Insn::AddSubImm { .. }
            | Insn::AddSubShift { .. }
            | Insn::AddSubExtend { .. }
            | Insn::AddSubCarry { .. }
            | Insn::LogicImm { .. }
            | Insn::LogicReg { .. }
            | Insn::MoveWide { .. }
            | Insn::Bitfield { .. }
            | Insn::Extract { .. }
            | Insn::Adr { .. }
            | Insn::Multiply { .. }
            | Insn::Unary { .. }
            | Insn::Binary { .. }
            | Insn::CondSelect { .. }
            | Insn::CondCompare { .. }
            | Insn::Load { .. }
            | Insn::LoadPair { .. }
            | Insn::LoadExclusive { .. }
            | Insn::FpUnary { .. }
            | Insn::FpBinary { .. }
            | Insn::FpMulAdd { .. }
            | Insn::FpCompare { .. }
            | Insn::FpCondCompare { .. }
            | Insn::FpCondSelect { .. }
            | Insn::FpImm { .. }
            | Insn::FpConvert { .. }
            | Insn::IntToFp { .. }
            | Insn::FpToInt { .. }
            | Insn::FpMoveGeneral { .. }
            | Insn::Barrier(BarrierKind::DmbLd | BarrierKind::DmbSt)
            | Insn::Hint(0)
            | Insn::Prefetch
    )
}

pub(super) struct LiftEnv<'a, 'b> {
    pub(super) b: FunctionBuilder<'a>,
    pub(super) cpu_ptr: Value,
    pub(super) board_ptr: Value,
    entry_pc: Value,
    start_idx: usize,
    flags: u8,
    gpr_vars: [Option<Variable>; 31],
    v_vars: [Option<Variable>; 32],
    sp_var: Option<Variable>,
    sp_aligned_known: bool,
    /// True when a full x86 Store-Load barrier has already drained the local
    /// store buffer in this basic block with no intervening guest stores.
    store_buf_clean: bool,
    blk_end: usize,
    nzcv_var: Option<Variable>,
    /// Cross-block lazy NZCV state `(tag: I8, a: I64, b: I64)` allocated only in
    /// regions with an `NzcvKill::ExceptFault` block (typically loop headers with
    /// loads/stores before `CMP`), avoiding 21-insn NZCV bit-packing per iteration.
    lazy_nzcv: Option<(Variable, Variable, Variable)>,
    pending_flags: PendingFlags,
    countdown_var: Variable,
    written: RegMask,
    out_slot: Option<StackSlot>,
    /// Selectively hoisted low-half TLB `(mask, rd_table, wr_table)` for EL0
    /// regions; only loads `rd_table`/`wr_table` when the region actually emits
    /// a read/write so read-only loops never waste a register on `wr_table`.
    user_tlb_mask: Option<Value>,
    user_tlb_rd: Option<Value>,
    user_tlb_wr: Option<Value>,
    /// Region-hoisted `FPCR == 0` SSA variable (updated on `MSR FPCR`) and
    /// sticky `FPCR == 0 && FPSR.IXC != 0` SSA variable (refreshed on `MSR FPCR`/`FPSR`
    /// and cold FP slow paths).
    pub(super) fpcr_ok_var: Option<Variable>,
    pub(super) fp_ctx_ixc_var: Option<Variable>,
    exit_blk: Block,
    sig_tail: SigRef,
    helper_cc: CallConv,
    sigs: [Option<SigRef>; 9],
    pa_sigs: [Option<SigRef>; 7],
    /// Direct intra-page exit targets (`(target_idx, FuncRef)`), capped at `MAX_DIRECT_EXITS`.
    direct_exits: [(usize, Option<FuncRef>); MAX_DIRECT_EXITS],
    n_direct_exits: usize,
    /// Number of trailing 4-byte RSB return-offset slots emitted for `BL`/`BLR`.
    n_rsb_slots: usize,
    /// Whether this region contains a `RET` (`BranchReg { link: false, rn: 30 }`).
    has_ret: bool,
    /// Use the monitor address windows and return misses to the host.
    shadow: bool,
    /// Reject shadow code if lowering needs a host call other than a memory miss.
    needs_host: bool,
    /// Whether direct linking and RSB slot patching are enabled.
    enable_linking: bool,
    _marker: std::marker::PhantomData<&'b ()>,
}

impl<'a, 'b> LiftEnv<'a, 'b> {
    #[inline]
    fn sig(&mut self, kind: HelperSig) -> SigRef {
        if let Some(s) = self.sigs[kind as usize] {
            return s;
        }
        let (n_params, has_ret) = kind.shape();
        let mut s = Signature::new(self.helper_cc);
        for _ in 0..n_params {
            s.params.push(AbiParam::new(I64));
        }
        if has_ret {
            s.returns.push(AbiParam::new(I64));
        }
        let sig_ref = self.b.import_signature(s);
        self.sigs[kind as usize] = Some(sig_ref);
        sig_ref
    }
    #[inline]
    pub(super) fn user(&self) -> bool {
        self.flags & FLAG_USER != 0
    }

    #[inline]
    fn sp_align(&self) -> bool {
        self.flags & FLAG_SP_ALIGN != 0
    }

    #[inline]
    pub(super) fn insn_pc(&mut self, idx: usize) -> Value {
        let delta = ((idx as i64) - (self.start_idx as i64)) * 4;
        if delta == 0 {
            self.entry_pc
        } else {
            self.b.ins().iadd_imm_s(self.entry_pc, delta)
        }
    }

    fn pa_sig(&mut self, n_params: usize) -> SigRef {
        if let Some(s) = self.pa_sigs[n_params] {
            return s;
        }
        let mut s = Signature::new(CallConv::PreserveAll);
        for _ in 0..n_params {
            s.params.push(AbiParam::new(I64));
        }
        let sig_ref = self.b.import_signature(s);
        self.pa_sigs[n_params] = Some(sig_ref);
        sig_ref
    }

    #[inline]
    pub(super) fn emit_helper_call(
        &mut self,
        sig_kind: HelperSig,
        ptr: usize,
        args: &[Value],
    ) -> Value {
        if self.shadow {
            // Only memory misses have a precise fault epilogue for T0 retry.
            // Fail compilation if another lowering starts using a host helper.
            self.needs_host |= ![
                jit_load_slow as *const () as usize,
                jit_store_slow as *const () as usize,
                jit_ldp_slow as *const () as usize,
                jit_stp_slow as *const () as usize,
                jit_vload_slow as *const () as usize,
                jit_vstore_slow as *const () as usize,
                jit_vldp_slow as *const () as usize,
                jit_vstp_slow as *const () as usize,
            ]
            .contains(&ptr);
            return self.b.ins().iconst(I64, super::STATUS_FAULT as i64);
        }
        if let Some(stub) = super::preserve_all_stub(ptr) {
            let sig = self.pa_sig(args.len());
            let f = self.b.ins().iconst(I64, stub as i64);
            self.b.ins().call_indirect(sig, f, args);
            return self
                .b
                .ins()
                .load(I64, MemFlagsData::trusted(), self.cpu_ptr, OFF_HELPER_RET);
        }
        let sig = self.sig(sig_kind);
        let f = self.b.ins().iconst(I64, ptr as i64);
        let call = self.b.ins().call_indirect(sig, f, args);
        self.b.inst_results(call)[0]
    }

    #[inline]
    pub(super) fn emit_helper_void(&mut self, sig_kind: HelperSig, ptr: usize, args: &[Value]) {
        if self.shadow {
            self.needs_host = true;
            return;
        }
        if let Some(stub) = super::preserve_all_stub(ptr) {
            let sig = self.pa_sig(args.len());
            let f = self.b.ins().iconst(I64, stub as i64);
            self.b.ins().call_indirect(sig, f, args);
            return;
        }
        let sig = self.sig(sig_kind);
        let f = self.b.ins().iconst(I64, ptr as i64);
        self.b.ins().call_indirect(sig, f, args);
    }

    /// Branches to the shared exit block with `EXIT_FAULT` when `status != 0`,
    /// otherwise continues to `ok_blk`.
    fn emit_fault_check(&mut self, status: Value, pos: InsnPos, ok_blk: Block) {
        let is_fault = self.b.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
        let fault_pc = self.insn_pc(pos.idx);
        let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
        let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
        if matches!(self.pending_flags, PendingFlags::None) {
            self.b.ins().brif(
                is_fault,
                self.exit_blk,
                &[fault_pc.into(), extra.into(), fault_code.into()],
                ok_blk,
                &[],
            );
        } else {
            let fault_blk = self.b.create_block();
            self.b.set_cold_block(fault_blk);
            self.b.ins().brif(is_fault, fault_blk, &[], ok_blk, &[]);
            self.b.switch_to_block(fault_blk);
            self.materialize_pending_into_nzcv();
            self.b.ins().jump(
                self.exit_blk,
                &[fault_pc.into(), extra.into(), fault_code.into()],
            );
        }
    }

    /// Checks whether unmasking `I` in `new_daif` with a pending `cpu.irq`
    /// requires exiting immediately with `EXIT_IRQ_YIELD` to deliver the IRQ.
    fn emit_irq_unmask_exit(&mut self, new_daif: Value, pos: InsnPos) {
        let mem = MemFlagsData::trusted();
        let irq = self.b.ins().load(I8, mem, self.cpu_ptr, OFF_CPU_IRQ);
        let has_irq = self.b.ins().icmp_imm_s(IntCC::NotEqual, irq, 0);
        let i_bit = self.b.ins().band_imm_u(new_daif, 2);
        let unmasked = self.b.ins().icmp_imm_s(IntCC::Equal, i_bit, 0);
        let deliver = self.b.ins().band(has_irq, unmasked);
        let deliver_blk = self.b.create_block();
        let cont_blk = self.b.create_block();
        self.b.set_cold_block(deliver_blk);
        self.b.ins().brif(deliver, deliver_blk, &[], cont_blk, &[]);
        self.b.switch_to_block(deliver_blk);
        let next_pc = self.insn_pc(pos.idx + 1);
        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_IRQ_YIELD);
        self.b.switch_to_block(cont_blk);
    }

    #[inline]
    pub(super) fn get_reg(&mut self, r: u8) -> Value {
        if r == 31 {
            self.b.ins().iconst(I64, 0)
        } else {
            self.b.use_var(self.gpr_vars[r as usize].unwrap())
        }
    }

    #[inline]
    pub(super) fn set_reg(&mut self, r: u8, val: Value) {
        if r < 31 {
            self.b.def_var(self.gpr_vars[r as usize].unwrap(), val);
        }
    }

    #[inline]
    fn get_reg_sp(&mut self, r: u8) -> Value {
        if r == 31 {
            self.b.use_var(self.sp_var.unwrap())
        } else {
            self.b.use_var(self.gpr_vars[r as usize].unwrap())
        }
    }

    #[inline]
    pub(super) fn set_reg_sp(&mut self, r: u8, val: Value) {
        if r == 31 {
            self.sp_aligned_known = false;
            self.b.def_var(self.sp_var.unwrap(), val);
        } else {
            self.b.def_var(self.gpr_vars[r as usize].unwrap(), val);
        }
    }

    #[inline]
    pub(super) fn get_vec(&mut self, r: u8) -> Value {
        self.b.use_var(self.v_vars[(r & 31) as usize].unwrap())
    }

    #[inline]
    pub(super) fn set_vec(&mut self, r: u8, val: Value) {
        self.b.def_var(self.v_vars[(r & 31) as usize].unwrap(), val);
    }

    #[inline]
    pub(super) fn flush_vec(&mut self, r: u8) {
        let mem = MemFlagsData::trusted();
        let val = self.get_vec(r);
        self.b
            .ins()
            .store(mem, val, self.cpu_ptr, OFF_V0 + ((r & 31) as i32) * 16);
    }

    #[inline]
    pub(super) fn reload_vec(&mut self, r: u8) {
        let mem = MemFlagsData::trusted();
        let val = self
            .b
            .ins()
            .load(I8X16, mem, self.cpu_ptr, OFF_V0 + ((r & 31) as i32) * 16);
        self.set_vec(r, val);
    }

    #[inline]
    fn get_nzcv(&mut self) -> Value {
        self.flush_pending_flags();
        self.b.use_var(self.nzcv_var.unwrap())
    }

    #[inline]
    fn clear_lazy_nzcv(&mut self) {
        if let Some((tag_var, _, _)) = self.lazy_nzcv {
            let z = self.b.ins().iconst(I8, 0);
            self.b.def_var(tag_var, z);
        }
    }

    #[inline]
    fn set_pending_flags(&mut self, pf: PendingFlags) {
        self.pending_flags = pf;
        self.clear_lazy_nzcv();
    }

    /// Defers `self.pending_flags` into `(lazy_tag, lazy_a, lazy_b)` for an edge
    /// targeting an `NzcvKill::ExceptFault` block (resolved only if a cold exit
    /// occurs in `exit_blk`). Falls back to eager flush if `lazy_nzcv` is absent.
    fn defer_pending_to_lazy(&mut self) {
        let pf = std::mem::replace(&mut self.pending_flags, PendingFlags::None);
        if matches!(pf, PendingFlags::None) {
            return;
        }
        if let Some((tag_var, a_var, b_var)) = self.lazy_nzcv {
            let (tag, a, b) = match pf {
                PendingFlags::None => unreachable!(),
                PendingFlags::Logic { wide, res } => {
                    let a64 = if wide {
                        res
                    } else {
                        self.b.ins().uextend(I64, res)
                    };
                    let z = self.b.ins().iconst(I64, 0);
                    (if wide { 2i64 } else { 1i64 }, a64, z)
                }
                PendingFlags::Sub { wide, a, b, .. } => {
                    let (a64, b64) = if wide {
                        (a, b)
                    } else {
                        (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b))
                    };
                    (if wide { 4i64 } else { 3i64 }, a64, b64)
                }
                PendingFlags::Add { wide, a, b, .. } => {
                    let (a64, b64) = if wide {
                        (a, b)
                    } else {
                        (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b))
                    };
                    (if wide { 6i64 } else { 5i64 }, a64, b64)
                }
            };
            let tv = self.b.ins().iconst(I8, tag);
            self.b.def_var(tag_var, tv);
            self.b.def_var(a_var, a);
            self.b.def_var(b_var, b);
        } else {
            let val = self.emit_pending_nzcv(pf);
            self.b.def_var(self.nzcv_var.unwrap(), val);
        }
    }

    #[inline]
    pub(super) fn set_nzcv(&mut self, val: Value) {
        self.pending_flags = PendingFlags::None;
        self.clear_lazy_nzcv();
        self.b.def_var(self.nzcv_var.unwrap(), val);
    }

    /// Computes the packed 4-bit `NZCV` value (`I32`) from a deferred flag producer.
    fn emit_pending_nzcv(&mut self, pf: PendingFlags) -> Value {
        match pf {
            PendingFlags::None => unreachable!(),
            PendingFlags::Logic { wide, res } => self.emit_nz_typed(res, wide),
            PendingFlags::Sub { wide, a, b, res } => {
                let r = res.unwrap_or_else(|| self.b.ins().isub(a, b));
                let c_bool = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
                let c32 = self.b.ins().uextend(I32, c_bool);
                let c_flag = self.b.ins().ishl_imm_u(c32, 1);
                let xab = self.b.ins().bxor(a, b);
                let xar = self.b.ins().bxor(a, r);
                let ov = self.b.ins().band(xab, xar);
                let v_flag = if wide {
                    let v64 = self.b.ins().ushr_imm_u(ov, 63);
                    self.b.ins().ireduce(I32, v64)
                } else {
                    self.b.ins().ushr_imm_u(ov, 31)
                };
                let nz = self.emit_nz_typed(r, wide);
                let cv = self.b.ins().bor(c_flag, v_flag);
                self.b.ins().bor(nz, cv)
            }
            PendingFlags::Add { wide, a, b, res } => {
                let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                let c_bool = self.b.ins().icmp(IntCC::UnsignedLessThan, r, a);
                let c32 = self.b.ins().uextend(I32, c_bool);
                let c_flag = self.b.ins().ishl_imm_u(c32, 1);
                let xa = self.b.ins().bxor(a, r);
                let xb = self.b.ins().bxor(b, r);
                let ov = self.b.ins().band(xa, xb);
                let v_flag = if wide {
                    let v64 = self.b.ins().ushr_imm_u(ov, 63);
                    self.b.ins().ireduce(I32, v64)
                } else {
                    self.b.ins().ushr_imm_u(ov, 31)
                };
                let nz = self.emit_nz_typed(r, wide);
                let cv = self.b.ins().bor(c_flag, v_flag);
                self.b.ins().bor(nz, cv)
            }
        }
    }

    /// Writes any pending flags into `nzcv_var` in the current block without
    /// clearing `self.pending_flags` (used on cold exit edges so sibling hot
    /// continuations retain the deferred producer).
    #[inline]
    fn materialize_pending_into_nzcv(&mut self) {
        if !matches!(self.pending_flags, PendingFlags::None) {
            let val = self.emit_pending_nzcv(self.pending_flags);
            self.b.def_var(self.nzcv_var.unwrap(), val);
            self.clear_lazy_nzcv();
        }
    }

    /// Materializes any pending flags into `nzcv_var` and clears `pending_flags`.
    #[inline]
    fn flush_pending_flags(&mut self) {
        let pf = std::mem::replace(&mut self.pending_flags, PendingFlags::None);
        if !matches!(pf, PendingFlags::None) {
            let val = self.emit_pending_nzcv(pf);
            self.b.def_var(self.nzcv_var.unwrap(), val);
            self.clear_lazy_nzcv();
        }
    }

    #[inline]
    fn trim(&mut self, v: Value, wide: bool) -> Value {
        if wide {
            v
        } else {
            let lo = self.b.ins().ireduce(I32, v);
            self.b.ins().uextend(I64, lo)
        }
    }

    /// Lazily allocates a 32-byte stack scratch slot used as an in/out buffer
    /// by cold load and atomic helpers.
    fn out_slot(&mut self) -> StackSlot {
        if let Some(slot) = self.out_slot {
            slot
        } else {
            let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                32,
                3,
            ));
            self.out_slot = Some(slot);
            slot
        }
    }

    /// Flushes all written guest registers, `SP`, `NZCV`, and `PC` back to `Cpu`.
    /// Does not modify `countdown` or `instructions`.
    fn flush_arch_regs(&mut self, next_pc: Value) {
        let mem = MemFlagsData::trusted();
        let mut mask = self.written.gpr;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            let val = self.b.use_var(self.gpr_vars[r].unwrap());
            self.b
                .ins()
                .store(mem, val, self.cpu_ptr, OFF_X0 + (r as i32) * 8);
            mask &= mask - 1;
        }
        let mut vmask = self.written.vec;
        while vmask != 0 {
            let r = vmask.trailing_zeros() as usize;
            let val = self.b.use_var(self.v_vars[r].unwrap());
            self.b
                .ins()
                .store(mem, val, self.cpu_ptr, OFF_V0 + (r as i32) * 16);
            vmask &= vmask - 1;
        }
        if self.written.sp {
            let val = self.b.use_var(self.sp_var.unwrap());
            self.b.ins().store(mem, val, self.cpu_ptr, OFF_SP);
        }
        if self.written.nzcv {
            let val = self.b.use_var(self.nzcv_var.unwrap());
            let byte = self.b.ins().ireduce(I8, val);
            self.b.ins().store(mem, byte, self.cpu_ptr, OFF_NZCV);
        }
        self.b.ins().store(mem, next_pc, self.cpu_ptr, OFF_PC);
    }

    /// Commits signed `countdown` back to `Cpu` inside the single shared function
    /// epilogue block, returning the updated `countdown` (`I32`). `Cpu::run`
    /// derives exact retired instructions via `cd_before - cpu.countdown`.
    fn flush_counters_val(&mut self, extra_retired: Value) -> Value {
        let mem = MemFlagsData::trusted();
        let cd = self.b.use_var(self.countdown_var);
        let extra32 = self.b.ins().ireduce(I32, extra_retired);
        let cd = self.b.ins().isub(cd, extra32);
        self.b.ins().store(mem, cd, self.cpu_ptr, OFF_COUNTDOWN);
        cd
    }

    /// Allocates or reuses a direct intra-page exit slot for `target_idx`,
    /// returning its `EXIT_HINT_DIRECT_*` code, or `EXIT_CONTINUE` if the cap
    /// is reached or linking is disabled.
    fn alloc_direct_exit(&mut self, target_idx: usize) -> u64 {
        if !self.enable_linking {
            return EXIT_CONTINUE;
        }
        for (i, &(t, _)) in self
            .direct_exits
            .iter()
            .enumerate()
            .take(self.n_direct_exits)
        {
            if t == target_idx {
                return EXIT_HINT_DIRECT_BASE + ((i as u64) << 3);
            }
        }
        if self.n_direct_exits >= MAX_DIRECT_EXITS {
            return EXIT_CONTINUE;
        }
        let id = self.n_direct_exits;
        let uref = self
            .b
            .func
            .declare_imported_user_function(UserExternalName::new(NS_DIRECT_EXIT, id as u32));
        let fref = self.b.func.import_function(ExtFuncData {
            name: ExternalName::user(uref),
            signature: self.sig_tail,
            colocated: true,
            patchable: false,
        });
        self.direct_exits[id] = (target_idx, Some(fref));
        self.n_direct_exits += 1;
        EXIT_HINT_DIRECT_BASE + ((id as u64) << 3)
    }

    /// Emits an inline Software RSB push for `BL`/`BLR` whose same-page return
    /// continuation is `ret_va` (`idx + 1 < 1024`). Reads a 4-byte trailing
    /// `ret_rx_off` slot via RIP-relative `lea`, calling `jit_patch_rsb_slot`
    /// only on the cold unpatched path (`u32::MAX`).
    fn emit_rsb_push(&mut self, ret_va: Value) {
        if !self.enable_linking || self.n_rsb_slots >= MAX_RSB_SLOTS {
            return;
        }
        let id = self.n_rsb_slots;
        self.n_rsb_slots += 1;
        let uref = self
            .b
            .func
            .declare_imported_user_function(UserExternalName::new(NS_RSB_SLOT, id as u32));
        let gv = self.b.func.create_global_value(GlobalValueData::Symbol {
            name: ExternalName::user(uref),
            offset: Imm64::new(0),
            colocated: true,
            tls: false,
        });
        let slot_addr = self.b.ins().symbol_value(I64, gv);
        let mem = MemFlagsData::trusted();
        let cached = self.b.ins().load(I32, mem, slot_addr, 0);
        let is_empty = self.b.ins().icmp_imm_s(IntCC::Equal, cached, -1);

        let patch_blk = self.b.create_block();
        self.b.set_cold_block(patch_blk);
        let push_blk = self.b.create_block();
        self.b.append_block_param(push_blk, I32);
        self.b
            .ins()
            .brif(is_empty, patch_blk, &[], push_blk, &[cached.into()]);

        self.b.switch_to_block(patch_blk);
        let meta = self
            .b
            .ins()
            .iconst(I64, ((2u64 << 8) | (self.flags as u64)) as i64);
        let res64 = self.emit_helper_call(
            HelperSig::R5,
            jit_patch_rsb_slot as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, ret_va, slot_addr, meta],
        );
        let res32 = self.b.ins().ireduce(I32, res64);
        self.b.ins().jump(push_blk, &[res32.into()]);

        self.b.switch_to_block(push_blk);
        let rx_off = self.b.block_params(push_blk)[0];
        let top = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_RSB_TOP);
        let next_raw = self.b.ins().iadd_imm_s(top, 1);
        let next_top = self.b.ins().band_imm_u(next_raw, (RSB_SLOTS - 1) as i64);
        self.b.ins().store(mem, next_top, self.cpu_ptr, OFF_RSB_TOP);

        let idx64 = self.b.ins().uextend(I64, top);
        let byte_off = self.b.ins().ishl_imm_u(idx64, 4);
        let entry_ptr = self.b.ins().iadd(self.cpu_ptr, byte_off);
        self.b.ins().store(mem, ret_va, entry_ptr, OFF_RSB);
        self.b.ins().store(mem, rx_off, entry_ptr, OFF_RSB + 12);

        let epoch_sh = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_L1_EPOCH);
        let want_meta = self.b.ins().bor_imm_u(epoch_sh, self.flags as i64);
        let valid = self.b.ins().icmp_imm_s(IntCC::NotEqual, rx_off, -1);
        let zero32 = self.b.ins().iconst(I32, 0);
        let store_meta = self.b.ins().select(valid, want_meta, zero32);
        self.b.ins().store(mem, store_meta, entry_ptr, OFF_RSB + 8);
    }

    pub(super) fn emit_exit(&mut self, next_pc: Value, extra_retired: i64, code: u64) {
        self.materialize_pending_into_nzcv();
        let extra_v = self.b.ins().iconst(I64, extra_retired);
        let code_v = self.b.ins().iconst(I64, code as i64);
        self.b.ins().jump(
            self.exit_blk,
            &[next_pc.into(), extra_v.into(), code_v.into()],
        );
    }

    /// Evaluates an ARMv8 condition code (`0..=15`) directly from deferred
    /// flag operands when available, falling back to `nzcv_var`, returning an
    /// `I8` boolean (0 or 1).
    pub(super) fn eval_cond(&mut self, cond: u8) -> Value {
        let c = cond & 15;
        if c >= 14 {
            return self.b.ins().iconst(I8, 1);
        }
        match self.pending_flags {
            PendingFlags::Sub { a, b, res, .. } => match c {
                0 => match res {
                    Some(r) => return self.b.ins().icmp_imm_s(IntCC::Equal, r, 0),
                    None => return self.b.ins().icmp(IntCC::Equal, a, b),
                },
                1 => match res {
                    Some(r) => return self.b.ins().icmp_imm_s(IntCC::NotEqual, r, 0),
                    None => return self.b.ins().icmp(IntCC::NotEqual, a, b),
                },
                2 => return self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b),
                3 => return self.b.ins().icmp(IntCC::UnsignedLessThan, a, b),
                4 => {
                    let r = res.unwrap_or_else(|| self.b.ins().isub(a, b));
                    return self.b.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
                }
                5 => {
                    let r = res.unwrap_or_else(|| self.b.ins().isub(a, b));
                    return self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, r, 0);
                }
                8 => return self.b.ins().icmp(IntCC::UnsignedGreaterThan, a, b),
                9 => return self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, b),
                10 => return self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, b),
                11 => return self.b.ins().icmp(IntCC::SignedLessThan, a, b),
                12 => return self.b.ins().icmp(IntCC::SignedGreaterThan, a, b),
                13 => return self.b.ins().icmp(IntCC::SignedLessThanOrEqual, a, b),
                _ => {} // VS/VC (6/7): fall through to materialized NZCV
            },
            PendingFlags::Logic { res, .. } => match c {
                0 => return self.b.ins().icmp_imm_s(IntCC::Equal, res, 0),
                1 => return self.b.ins().icmp_imm_s(IntCC::NotEqual, res, 0),
                2 | 6 | 8 => return self.b.ins().iconst(I8, 0),
                3 | 7 | 9 => return self.b.ins().iconst(I8, 1),
                4 | 11 => return self.b.ins().icmp_imm_s(IntCC::SignedLessThan, res, 0),
                5 | 10 => {
                    return self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, res, 0);
                }
                12 => return self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, res, 0),
                13 => {
                    return self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::SignedLessThanOrEqual, res, 0);
                }
                _ => unreachable!(),
            },
            PendingFlags::Add { a, b, res, .. } => match c {
                0 => {
                    let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                    return self.b.ins().icmp_imm_s(IntCC::Equal, r, 0);
                }
                1 => {
                    let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                    return self.b.ins().icmp_imm_s(IntCC::NotEqual, r, 0);
                }
                2 => {
                    let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                    return self.b.ins().icmp(IntCC::UnsignedLessThan, r, a);
                }
                3 => {
                    let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                    return self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, a);
                }
                4 => {
                    let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                    return self.b.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
                }
                5 => {
                    let r = res.unwrap_or_else(|| self.b.ins().iadd(a, b));
                    return self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, r, 0);
                }
                _ => {} // VS/VC/HI/LS/GE/LT/GT/LE: fall through to materialized NZCV
            },
            PendingFlags::None => {}
        }
        let nzcv = self.get_nzcv();
        match c {
            0..=7 => {
                // Single-flag tests: EQ/NE (Z=4), CS/CC (C=2), MI/PL (N=8), VS/VC (V=1).
                let mask = [4i64, 2, 8, 1][(c >> 1) as usize];
                let t = self.b.ins().band_imm_u(nzcv, mask);
                let cc = if c & 1 == 0 {
                    IntCC::NotEqual
                } else {
                    IntCC::Equal
                };
                self.b.ins().icmp_imm_s(cc, t, 0)
            }
            8 | 9 => {
                // HI (8): (nzcv & 6) == 2; LS (9): (nzcv & 6) != 2.
                let t = self.b.ins().band_imm_u(nzcv, 6);
                let cc = if c == 8 {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                self.b.ins().icmp_imm_s(cc, t, 2)
            }
            10..=13 => {
                // GE/LT (10/11): N == V; GT/LE (12/13): Z == 0 && N == V.
                let n = self.b.ins().ushr_imm_u(nzcv, 3);
                let x = self.b.ins().bxor(n, nzcv);
                let mut diff = self.b.ins().band_imm_u(x, 1);
                if c >= 12 {
                    let z = self.b.ins().band_imm_u(nzcv, 4);
                    diff = self.b.ins().bor(z, diff);
                }
                let cc = if c & 1 == 0 {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                self.b.ins().icmp_imm_s(cc, diff, 0)
            }
            _ => unreachable!(),
        }
    }

    fn emit_nz_typed(&mut self, value: Value, wide: bool) -> Value {
        let (n_bit, is_z) = if wide {
            let n64 = self.b.ins().ushr_imm_u(value, 63);
            let n32 = self.b.ins().ireduce(I32, n64);
            let is_z = self.b.ins().icmp_imm_s(IntCC::Equal, value, 0);
            (n32, is_z)
        } else {
            let n32 = self.b.ins().ushr_imm_u(value, 31);
            let is_z = self.b.ins().icmp_imm_s(IntCC::Equal, value, 0);
            (n32, is_z)
        };
        let n = self.b.ins().ishl_imm_u(n_bit, 3);
        let z32 = self.b.ins().uextend(I32, is_z);
        let z = self.b.ins().ishl_imm_u(z32, 2);
        self.b.ins().bor(n, z)
    }

    fn emit_nz(&mut self, value: Value, wide: bool) -> Value {
        let typed = if wide {
            value
        } else {
            self.b.ins().ireduce(I32, value)
        };
        self.emit_nz_typed(typed, wide)
    }

    /// Computes `(result_u64, nzcv_i32)` matching `exec::add_with_carry(a, b, carry, wide)`.
    fn emit_add_with_carry(
        &mut self,
        a: Value,
        b: Value,
        carry: Value, // I32 (0 or 1)
        wide: bool,
        compute_flags: bool,
    ) -> (Value, Option<Value>) {
        if wide {
            let c64 = self.b.ins().uextend(I64, carry);
            let s1 = self.b.ins().iadd(a, b);
            let sum = self.b.ins().iadd(s1, c64);
            if !compute_flags {
                return (sum, None);
            }
            let c1 = self.b.ins().icmp(IntCC::UnsignedLessThan, s1, a);
            let c2 = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, s1);
            let c_bool = self.b.ins().bor(c1, c2);
            let c32 = self.b.ins().uextend(I32, c_bool);
            let c_flag = self.b.ins().ishl_imm_u(c32, 1);

            let xa = self.b.ins().bxor(a, sum);
            let xb = self.b.ins().bxor(b, sum);
            let ov = self.b.ins().band(xa, xb);
            let v64 = self.b.ins().ushr_imm_u(ov, 63);
            let v_flag = self.b.ins().ireduce(I32, v64);

            let nz = self.emit_nz(sum, true);
            let cv = self.b.ins().bor(c_flag, v_flag);
            let flags = self.b.ins().bor(nz, cv);
            (sum, Some(flags))
        } else {
            let a32 = self.b.ins().ireduce(I32, a);
            let b32 = self.b.ins().ireduce(I32, b);
            let a64 = self.b.ins().uextend(I64, a32);
            let b64 = self.b.ins().uextend(I64, b32);
            let c64 = self.b.ins().uextend(I64, carry);
            let s1 = self.b.ins().iadd(a64, b64);
            let wide_sum = self.b.ins().iadd(s1, c64);
            let sum32 = self.b.ins().ireduce(I32, wide_sum);
            let sum64 = self.b.ins().uextend(I64, sum32);
            if !compute_flags {
                return (sum64, None);
            }
            let c_bit = self.b.ins().ushr_imm_u(wide_sum, 32);
            let c32 = self.b.ins().ireduce(I32, c_bit);
            let c_flag = self.b.ins().ishl_imm_u(c32, 1);

            let xa = self.b.ins().bxor(a32, sum32);
            let xb = self.b.ins().bxor(b32, sum32);
            let ov = self.b.ins().band(xa, xb);
            let v_flag = self.b.ins().ushr_imm_u(ov, 31);

            let nz = self.emit_nz(sum64, false);
            let cv = self.b.ins().bor(c_flag, v_flag);
            let flags = self.b.ins().bor(nz, cv);
            (sum64, Some(flags))
        }
    }

    fn emit_shift(&mut self, value: Value, kind: Shift, amount: u32, wide: bool) -> Value {
        let value = self.trim(value, wide);
        if amount == 0 {
            return value;
        }
        let amt = amount as i64;
        if wide {
            match kind {
                Shift::Lsl => self.b.ins().ishl_imm_u(value, amt),
                Shift::Lsr => self.b.ins().ushr_imm_u(value, amt),
                Shift::Asr => self.b.ins().sshr_imm_u(value, amt),
                Shift::Ror => self.b.ins().rotr_imm_u(value, amt),
            }
        } else {
            let v32 = self.b.ins().ireduce(I32, value);
            let r32 = match kind {
                Shift::Lsl => self.b.ins().ishl_imm_u(v32, amt),
                Shift::Lsr => self.b.ins().ushr_imm_u(v32, amt),
                Shift::Asr => self.b.ins().sshr_imm_u(v32, amt),
                Shift::Ror => self.b.ins().rotr_imm_u(v32, amt),
            };
            self.b.ins().uextend(I64, r32)
        }
    }

    fn emit_extend(&mut self, value: Value, option: u8, amount: u8) -> Value {
        let bits = 8u32 << (option & 3);
        let ext = if option & 4 != 0 {
            match bits {
                8 => {
                    let v8 = self.b.ins().ireduce(I8, value);
                    self.b.ins().sextend(I64, v8)
                }
                16 => {
                    let v16 = self.b.ins().ireduce(I16, value);
                    self.b.ins().sextend(I64, v16)
                }
                32 => {
                    let v32 = self.b.ins().ireduce(I32, value);
                    self.b.ins().sextend(I64, v32)
                }
                _ => value,
            }
        } else {
            match bits {
                8 => self.b.ins().band_imm_u(value, 0xff),
                16 => self.b.ins().band_imm_u(value, 0xffff),
                32 => {
                    let v32 = self.b.ins().ireduce(I32, value);
                    self.b.ins().uextend(I64, v32)
                }
                _ => value,
            }
        };
        if amount == 0 {
            ext
        } else {
            self.b.ins().ishl_imm_u(ext, amount as i64)
        }
    }

    fn emit_bitfield(
        &mut self,
        op: Bitfield,
        dst: Value,
        src: Value,
        immr: u32,
        imms: u32,
        wide: bool,
    ) -> Value {
        let size = if wide { 64u32 } else { 32u32 };
        let ones = |count: u32| -> u64 {
            if count >= 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            }
        };
        let rot_const = |v: u64| -> u64 {
            if wide {
                v.rotate_right(immr)
            } else {
                (v as u32).rotate_right(immr) as u64
            }
        };
        let wmask = rot_const(ones(imms + 1));
        let tmask = ones((imms.wrapping_sub(immr) & (size - 1)) + 1);
        let size_mask = ones(size);
        let wmask = wmask & size_mask;
        let tmask = tmask & size_mask;

        // Fast paths for the overwhelming majority of compiler-generated bitfields
        // (LSL, LSR, ASR, UXTB/UXTH, SXTB/SXTH/SXTW, UBFX, SBFX).
        if op == Bitfield::Unsigned {
            let combined = wmask & tmask;
            if immr == 0 {
                let m = self.b.ins().iconst(I64, combined as i64);
                return self.b.ins().band(src, m);
            }
            if imms == size - 1 {
                // Pure logical shift right by `immr`.
                return self.emit_shift(src, Shift::Lsr, immr, wide);
            }
            if imms + 1 == immr {
                // Pure logical shift left by `size - immr`.
                return self.emit_shift(src, Shift::Lsl, size - immr, wide);
            }
            let rot = self.emit_shift(src, Shift::Ror, immr, wide);
            let m = self.b.ins().iconst(I64, combined as i64);
            return self.b.ins().band(rot, m);
        }

        if op == Bitfield::Signed && imms == size - 1 {
            // Pure arithmetic shift right by `immr`.
            return self.emit_shift(src, Shift::Asr, immr, wide);
        }

        let rot_src = self.emit_shift(src, Shift::Ror, immr, wide);
        let wm = self.b.ins().iconst(I64, wmask as i64);
        let bottom = self.b.ins().band(rot_src, wm);
        let result = match op {
            Bitfield::Signed => {
                // Sign bit is bit `imms` of `src`.
                let sh_left = 63 - imms;
                let shl = if sh_left == 0 {
                    src
                } else {
                    let s = self.b.ins().iconst(I64, sh_left as i64);
                    self.b.ins().ishl(src, s)
                };
                let s63 = self.b.ins().iconst(I64, 63);
                let top = self.b.ins().sshr(shl, s63);
                let not_tm = self.b.ins().iconst(I64, (!tmask) as i64);
                let tm = self.b.ins().iconst(I64, tmask as i64);
                let hi = self.b.ins().band(top, not_tm);
                let lo = self.b.ins().band(bottom, tm);
                self.b.ins().bor(hi, lo)
            }
            Bitfield::Insert => {
                let not_tm = self.b.ins().iconst(I64, (!tmask) as i64);
                let not_wm = self.b.ins().iconst(I64, (!wmask) as i64);
                let tm = self.b.ins().iconst(I64, tmask as i64);
                let keep_outer = self.b.ins().band(dst, not_tm);
                let keep_inner = self.b.ins().band(dst, not_wm);
                let merged = self.b.ins().bor(keep_inner, bottom);
                let masked = self.b.ins().band(merged, tm);
                self.b.ins().bor(keep_outer, masked)
            }
            Bitfield::Unsigned => unreachable!(),
        };
        self.trim(result, wide)
    }

    /// Computes base register value, emitting an SP-alignment check when
    /// `rn == 31` and `SCTLR.SA`/`SA0` is set in the block context.
    pub(super) fn emit_base(&mut self, rn: u8, pos: InsnPos) -> Value {
        let base = self.get_reg_sp(rn);
        if rn == 31 && self.sp_align() && !self.sp_aligned_known {
            let rem = self.b.ins().band_imm_u(base, 15);
            let bad = self.b.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
            let ok_blk = self.b.create_block();
            let pc = self.insn_pc(pos.idx);
            let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
            let code = self.b.ins().iconst(I64, EXIT_SP_ALIGN as i64);
            if matches!(self.pending_flags, PendingFlags::None) {
                self.b.ins().brif(
                    bad,
                    self.exit_blk,
                    &[pc.into(), extra.into(), code.into()],
                    ok_blk,
                    &[],
                );
            } else {
                let sp_fault_blk = self.b.create_block();
                self.b.set_cold_block(sp_fault_blk);
                self.b.ins().brif(bad, sp_fault_blk, &[], ok_blk, &[]);
                self.b.switch_to_block(sp_fault_blk);
                self.materialize_pending_into_nzcv();
                self.b
                    .ins()
                    .jump(self.exit_blk, &[pc.into(), extra.into(), code.into()]);
            }
            self.b.switch_to_block(ok_blk);
            self.sp_aligned_known = true;
        }
        base
    }

    /// Computes `(va, writeback)` matching `Cpu::address`.
    fn emit_address(&mut self, rn: u8, address: Address, pos: InsnPos) -> (Value, Option<Value>) {
        match address {
            Address::Immediate { offset, index } => {
                let base = self.emit_base(rn, pos);
                let moved = if offset == 0 {
                    base
                } else {
                    self.b.ins().iadd_imm_s(base, offset as i64)
                };
                match index {
                    Index::Offset => (moved, None),
                    Index::Pre => (moved, Some(moved)),
                    Index::Post => (base, Some(moved)),
                }
            }
            Address::Register { rm, option, shift } => {
                let base = self.emit_base(rn, pos);
                let idx_val = self.get_reg(rm);
                let ext = self.emit_extend(idx_val, option, shift);
                (self.b.ins().iadd(base, ext), None)
            }
            Address::Literal { offset } => {
                let delta = ((pos.idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
                let va = if delta == 0 {
                    self.entry_pc
                } else {
                    self.b.ins().iadd_imm_s(self.entry_pc, delta)
                };
                (va, None)
            }
        }
    }

    /// Emits a single-branch inline software TLB lookup for `(va, bytes, access, user)`.
    ///
    /// Proof of combined page-crossing + tag check:
    /// `slot` is indexed by `(va >> 12) & (slots - 1)` (where `slots` is a power
    /// of two in `256..=8192`), so `table[slot].tag` can only equal `EMPTY (1)` or
    /// a page address `P` with `(P >> 12) & (slots - 1) == slot`. When `va`
    /// crosses a 4 KiB page boundary, `end_page = (va + bytes - 1) & !4095` lies
    /// on the next page whose low `log2(slots)` VPN bits are
    /// `(slot + 1) & (slots - 1) != slot`, making `tag == end_page` impossible on
    /// any crossing access.
    pub(super) fn emit_tlb_probe(
        &mut self,
        va: Value,
        bytes: i64,
        access: Access,
        user: bool,
        hit_blk: Block,
        miss_blk: Block,
    ) {
        if self.shadow {
            use crate::cpu::kvm::{PROBE_ADDR, WRITE};
            let va = self.b.ins().isub(va, self.board_ptr);
            let valid = self
                .b
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, va, WRITE as i64);
            let offset = self.b.ins().band_imm_u(va, 4095);
            let fits =
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, offset, 4096 - bytes);
            let ok = self.b.ins().band(valid, fits);
            let check = self.b.create_block();
            self.b.ins().brif(ok, check, &[], miss_blk, &[]);
            self.b.switch_to_block(check);
            let alias = if access == Access::Write {
                self.b.ins().iadd_imm_s(va, WRITE as i64)
            } else {
                va
            };
            // A fixed read probe faults before any effects of a fused run.
            // Write aliases are installed only after checking ARM write access.
            let sig = self.sig(HelperSig::R1);
            let probe = self.b.ins().iconst(I64, PROBE_ADDR as i64);
            let call = self.b.ins().call_indirect(sig, probe, &[alias]);
            let hit = self.b.inst_results(call)[0];
            self.b
                .ins()
                .brif(hit, hit_blk, &[alias.into()], miss_blk, &[]);
            return;
        }
        let mem = MemFlagsData::trusted();

        // Select `(mask, table)`: for EL0 (`user == true`) reuse selectively
        // hoisted `masks[0]` and `tables[3|4]` (never reallocated mid-block);
        // for EL1 select `masks[high]` and `tables[high * 8 + kind]`.
        let (mask, table) = if user {
            let m = self
                .user_tlb_mask
                .unwrap_or_else(|| self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TLB_MASKS));
            let tbl = match access {
                Access::Read => self.user_tlb_rd.unwrap_or_else(|| {
                    self.b
                        .ins()
                        .load(I64, mem, self.cpu_ptr, OFF_TLB_TABLES + 3 * 8)
                }),
                Access::Write => self.user_tlb_wr.unwrap_or_else(|| {
                    self.b
                        .ins()
                        .load(I64, mem, self.cpu_ptr, OFF_TLB_TABLES + 4 * 8)
                }),
                Access::Fetch => self
                    .b
                    .ins()
                    .load(I64, mem, self.cpu_ptr, OFF_TLB_TABLES + 5 * 8),
            };
            (m, tbl)
        } else {
            let high_raw = self.b.ins().ushr_imm_u(va, 55);
            let high = self.b.ins().band_imm_u(high_raw, 1);
            let m_off = self.b.ins().ishl_imm_u(high, 3);
            let m_ptr = self.b.ins().iadd(self.cpu_ptr, m_off);
            let m = self.b.ins().load(I64, mem, m_ptr, OFF_TLB_MASKS);
            let t_off = self.b.ins().ishl_imm_u(high, 6);
            let t_ptr = self.b.ins().iadd(self.cpu_ptr, t_off);
            let kind = access as i32;
            let tbl = self
                .b
                .ins()
                .load(I64, mem, t_ptr, OFF_TLB_TABLES + kind * 8);
            (m, tbl)
        };

        // Compute entry pointer: table + ((va >> 8) & mask), where mask = (slots - 1) << 4.
        let shifted = self.b.ins().ushr_imm_u(va, 8);
        let byte_off = self.b.ins().band(shifted, mask);
        let entry_ptr = self.b.ins().iadd(table, byte_off);

        let tag = self.b.ins().load(I64, mem, entry_ptr, 0);
        let end_va = if bytes > 1 {
            self.b.ins().iadd_imm_s(va, bytes - 1)
        } else {
            va
        };
        let end_page = self.b.ins().band_imm_s(end_va, !4095i64);
        let hit = self.b.ins().icmp(IntCC::Equal, tag, end_page);

        // Speculatively load addend from the same cache line as `tag` and pass
        // `host = va + addend` directly into `hit_blk`, saving an entire block!
        let addend = self.b.ins().load(I64, mem, entry_ptr, 8);
        let host = self.b.ins().iadd(va, addend);
        self.b
            .ins()
            .brif(hit, hit_blk, &[host.into()], miss_blk, &[]);
    }

    /// Extends a zero-extended raw loaded `I64` according to `size` and `data`.
    fn emit_extend_loaded(&mut self, loaded: Value, size: u8, data: Data) -> Value {
        match data {
            Data::Zero => loaded,
            Data::Sign64 => match size {
                0 => {
                    let v = self.b.ins().ireduce(I8, loaded);
                    self.b.ins().sextend(I64, v)
                }
                1 => {
                    let v = self.b.ins().ireduce(I16, loaded);
                    self.b.ins().sextend(I64, v)
                }
                2 => {
                    let v = self.b.ins().ireduce(I32, loaded);
                    self.b.ins().sextend(I64, v)
                }
                _ => loaded,
            },
            Data::Sign32 => {
                let s32 = match size {
                    0 => {
                        let v = self.b.ins().ireduce(I8, loaded);
                        self.b.ins().sextend(I32, v)
                    }
                    1 => {
                        let v = self.b.ins().ireduce(I16, loaded);
                        self.b.ins().sextend(I32, v)
                    }
                    _ => self.b.ins().ireduce(I32, loaded),
                };
                self.b.ins().uextend(I64, s32)
            }
            Data::Vector => unreachable!(),
        }
    }

    /// Emits a single-TLB-probe fast path for a fused same-base memory run,
    /// falling back to per-instruction slow helpers on TLB miss, page crossing,
    /// MMIO, or code-page writes so faults and writebacks remain 100% exact.
    fn emit_mem_run(&mut self, run: &MemRun, first_pos: InsnPos) {
        let base = self.emit_base(run.rn, first_pos);
        let eff_base = if let Some(po) = run.pre_off {
            self.b.ins().iadd_imm_s(base, po)
        } else {
            base
        };
        let va_min = if run.min_off == 0 {
            eff_base
        } else {
            self.b.ins().iadd_imm_s(eff_base, run.min_off)
        };
        let final_wb = match (run.pre_off, run.post_off) {
            (_, Some(po)) => Some(self.b.ins().iadd_imm_s(eff_base, po)),
            (Some(_), None) => Some(eff_base),
            (None, None) => None,
        };
        let user = self.user();
        let access = if run.is_write {
            Access::Write
        } else {
            Access::Read
        };

        let saved_pf = self.pending_flags;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va_min, run.span, access, user, hit_blk, miss_blk);

        // Fast path: all `run.len` accesses lie on one verified host RAM page.
        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        for (k, item) in run.items[..run.len].iter().enumerate() {
            let delta = (item.off - run.min_off) as i32;
            match item.op {
                MemRunOp::Load { size, data, rt } => {
                    if data == Data::Vector {
                        let v = match size {
                            0 => {
                                let x = self.b.ins().load(I8, mem, host, delta);
                                let lo = self.b.ins().uextend(I64, x);
                                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                                self.vcast(v64, I8X16)
                            }
                            1 => {
                                let x = self.b.ins().load(I16, mem, host, delta);
                                let lo = self.b.ins().uextend(I64, x);
                                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                                self.vcast(v64, I8X16)
                            }
                            2 => {
                                let x = self.b.ins().load(I32, mem, host, delta);
                                let lo = self.b.ins().uextend(I64, x);
                                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                                self.vcast(v64, I8X16)
                            }
                            3 => {
                                let lo = self.b.ins().load(I64, mem, host, delta);
                                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                                self.vcast(v64, I8X16)
                            }
                            _ => self.b.ins().load(I8X16, mem, host, delta),
                        };
                        self.set_vec(rt, v);
                    } else {
                        let raw = match size {
                            0 => {
                                let x = self.b.ins().load(I8, mem, host, delta);
                                self.b.ins().uextend(I64, x)
                            }
                            1 => {
                                let x = self.b.ins().load(I16, mem, host, delta);
                                self.b.ins().uextend(I64, x)
                            }
                            2 => {
                                let x = self.b.ins().load(I32, mem, host, delta);
                                self.b.ins().uextend(I64, x)
                            }
                            _ => self.b.ins().load(I64, mem, host, delta),
                        };
                        let val = self.emit_extend_loaded(raw, size, data);
                        self.set_reg(rt, val);
                    }
                }
                MemRunOp::LoadPair {
                    size,
                    data,
                    rt,
                    rt2,
                } => {
                    if data == Data::Vector {
                        let (v1, v2) = match size {
                            2 => {
                                let a = self.b.ins().load(I32, mem, host, delta);
                                let b = self.b.ins().load(I32, mem, host, delta + 4);
                                let a64 = self.b.ins().uextend(I64, a);
                                let b64 = self.b.ins().uextend(I64, b);
                                let av = self.b.ins().scalar_to_vector(I64X2, a64);
                                let bv = self.b.ins().scalar_to_vector(I64X2, b64);
                                (self.vcast(av, I8X16), self.vcast(bv, I8X16))
                            }
                            3 => {
                                let a = self.b.ins().load(I64, mem, host, delta);
                                let b = self.b.ins().load(I64, mem, host, delta + 8);
                                let av = self.b.ins().scalar_to_vector(I64X2, a);
                                let bv = self.b.ins().scalar_to_vector(I64X2, b);
                                (self.vcast(av, I8X16), self.vcast(bv, I8X16))
                            }
                            _ => {
                                let a = self.b.ins().load(I8X16, mem, host, delta);
                                let b = self.b.ins().load(I8X16, mem, host, delta + 16);
                                (a, b)
                            }
                        };
                        self.set_vec(rt, v1);
                        self.set_vec(rt2, v2);
                    } else {
                        let (v1, v2) = if size == 2 {
                            let a = self.b.ins().load(I32, mem, host, delta);
                            let b = self.b.ins().load(I32, mem, host, delta + 4);
                            if data == Data::Sign64 {
                                (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b))
                            } else {
                                (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b))
                            }
                        } else {
                            let a = self.b.ins().load(I64, mem, host, delta);
                            let b = self.b.ins().load(I64, mem, host, delta + 8);
                            (a, b)
                        };
                        self.set_reg(rt, v1);
                        self.set_reg(rt2, v2);
                    }
                }
                MemRunOp::Store { size, vector, rt } => {
                    if vector {
                        let vval = self.get_vec(rt);
                        match size {
                            0 => {
                                let lo = self.b.ins().extractlane(vval, 0);
                                self.b.ins().store(mem, lo, host, delta);
                            }
                            1 => {
                                let v64 = self.vcast(vval, I64X2);
                                let lo = self.b.ins().extractlane(v64, 0);
                                let v16 = self.b.ins().ireduce(I16, lo);
                                self.b.ins().store(mem, v16, host, delta);
                            }
                            2 => {
                                let v64 = self.vcast(vval, I64X2);
                                let lo = self.b.ins().extractlane(v64, 0);
                                let v32 = self.b.ins().ireduce(I32, lo);
                                self.b.ins().store(mem, v32, host, delta);
                            }
                            3 => {
                                let v64 = self.vcast(vval, I64X2);
                                let lo = self.b.ins().extractlane(v64, 0);
                                self.b.ins().store(mem, lo, host, delta);
                            }
                            _ => {
                                self.b.ins().store(mem, vval, host, delta);
                            }
                        }
                    } else {
                        let value = self.get_reg(rt);
                        match size {
                            0 => {
                                let v = self.b.ins().ireduce(I8, value);
                                self.b.ins().store(mem, v, host, delta);
                            }
                            1 => {
                                let v = self.b.ins().ireduce(I16, value);
                                self.b.ins().store(mem, v, host, delta);
                            }
                            2 => {
                                let v = self.b.ins().ireduce(I32, value);
                                self.b.ins().store(mem, v, host, delta);
                            }
                            _ => {
                                self.b.ins().store(mem, value, host, delta);
                            }
                        }
                    }
                }
                MemRunOp::StorePair {
                    size,
                    vector,
                    rt,
                    rt2,
                } => {
                    if vector {
                        let v1 = self.get_vec(rt);
                        let v2 = self.get_vec(rt2);
                        match size {
                            2 => {
                                let a64 = self.vcast(v1, I64X2);
                                let b64 = self.vcast(v2, I64X2);
                                let a = self.b.ins().extractlane(a64, 0);
                                let b = self.b.ins().extractlane(b64, 0);
                                let a32 = self.b.ins().ireduce(I32, a);
                                let b32 = self.b.ins().ireduce(I32, b);
                                self.b.ins().store(mem, a32, host, delta);
                                self.b.ins().store(mem, b32, host, delta + 4);
                            }
                            3 => {
                                let a64 = self.vcast(v1, I64X2);
                                let b64 = self.vcast(v2, I64X2);
                                let a = self.b.ins().extractlane(a64, 0);
                                let b = self.b.ins().extractlane(b64, 0);
                                self.b.ins().store(mem, a, host, delta);
                                self.b.ins().store(mem, b, host, delta + 8);
                            }
                            _ => {
                                self.b.ins().store(mem, v1, host, delta);
                                self.b.ins().store(mem, v2, host, delta + 16);
                            }
                        }
                    } else {
                        let v1 = self.get_reg(rt);
                        let v2 = self.get_reg(rt2);
                        if size == 2 {
                            let a = self.b.ins().ireduce(I32, v1);
                            let b = self.b.ins().ireduce(I32, v2);
                            self.b.ins().store(mem, a, host, delta);
                            self.b.ins().store(mem, b, host, delta + 4);
                        } else {
                            self.b.ins().store(mem, v1, host, delta);
                            self.b.ins().store(mem, v2, host, delta + 8);
                        }
                    }
                }
            }
            // Commit item-0 Pre-index writeback immediately after item 0 so a
            // subsequent load into `rn` (e.g. `ldr x0, [x1, #8]!; ldr x1, [x1, #16]`)
            // is never clobbered by the earlier Pre-index update.
            if k == 0 && run.pre_off.is_some() {
                self.set_reg_sp(run.rn, eff_base);
            }
        }
        if run.post_off.is_some()
            && let Some(wb) = final_wb
        {
            self.set_reg_sp(run.rn, wb);
        }
        self.b.ins().jump(merge_blk, &[]);

        // Cold path: execute each instruction in exact order via slow helpers
        // without extra TLB probes so faults, SMC, MMIO, and writebacks are exact.
        self.b.switch_to_block(miss_blk);
        self.pending_flags = saved_pf;
        for (k, item) in run.items[..run.len].iter().enumerate() {
            let pos_k = InsnPos {
                idx: first_pos.idx + k,
                retired_before: first_pos.retired_before + (k as i64),
            };
            let va_k = if item.off == 0 {
                eff_base
            } else {
                self.b.ins().iadd_imm_s(eff_base, item.off)
            };
            let wb_k = if k == 0 && run.pre_off.is_some() {
                Some((run.rn, eff_base))
            } else if k + 1 == run.len && run.post_off.is_some() {
                final_wb.map(|wb| (run.rn, wb))
            } else {
                None
            };
            let user_v = self.b.ins().iconst(I64, user as i64);

            match item.op {
                MemRunOp::Load { size, data, rt } => {
                    let bytes = 1i64 << size;
                    let size_v = self.b.ins().iconst(I64, bytes);
                    let ok_blk = self.b.create_block();
                    self.b.set_cold_block(ok_blk);
                    if data == Data::Vector {
                        let rt_v = self.b.ins().iconst(I64, rt as i64);
                        let status = self.emit_helper_call(
                            HelperSig::R6,
                            jit_vload_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_v, rt_v, user_v],
                        );
                        self.emit_fault_check(status, pos_k, ok_blk);
                        self.b.switch_to_block(ok_blk);
                        self.reload_vec(rt);
                    } else {
                        let slot = self.out_slot();
                        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                        let status = self.emit_helper_call(
                            HelperSig::R6,
                            jit_load_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_v, user_v, out_ptr],
                        );
                        self.emit_fault_check(status, pos_k, ok_blk);
                        self.b.switch_to_block(ok_blk);
                        let raw = self.b.ins().stack_load(I64, I64, slot, 0);
                        let val = self.emit_extend_loaded(raw, size, data);
                        self.set_reg(rt, val);
                    }
                    if let Some((rn, wb)) = wb_k {
                        self.set_reg_sp(rn, wb);
                    }
                }
                MemRunOp::LoadPair {
                    size,
                    data,
                    rt,
                    rt2,
                } => {
                    let size_user_v = self
                        .b
                        .ins()
                        .iconst(I64, (size as i64) | ((user as i64) << 8));
                    let ok_blk = self.b.create_block();
                    self.b.set_cold_block(ok_blk);
                    if data == Data::Vector {
                        let rt_v = self.b.ins().iconst(I64, rt as i64);
                        let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
                        let status = self.emit_helper_call(
                            HelperSig::R6,
                            jit_vldp_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_user_v, rt_v, rt2_v],
                        );
                        self.emit_fault_check(status, pos_k, ok_blk);
                        self.b.switch_to_block(ok_blk);
                        self.reload_vec(rt);
                        self.reload_vec(rt2);
                    } else {
                        let slot = self.out_slot();
                        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                        let sign_v = self.b.ins().iconst(I64, (data == Data::Sign64) as i64);
                        let status = self.emit_helper_call(
                            HelperSig::R6,
                            jit_ldp_slow as *const () as usize,
                            &[
                                self.cpu_ptr,
                                self.board_ptr,
                                va_k,
                                size_user_v,
                                sign_v,
                                out_ptr,
                            ],
                        );
                        self.emit_fault_check(status, pos_k, ok_blk);
                        self.b.switch_to_block(ok_blk);
                        let r1 = self.b.ins().stack_load(I64, I64, slot, 0);
                        let r2 = self.b.ins().stack_load(I64, I64, slot, 8);
                        self.set_reg(rt, r1);
                        self.set_reg(rt2, r2);
                    }
                    if let Some((rn, wb)) = wb_k {
                        self.set_reg_sp(rn, wb);
                    }
                }
                MemRunOp::Store { size, vector, rt } => {
                    let bytes = 1i64 << size;
                    let size_v = self.b.ins().iconst(I64, bytes);
                    let ok_blk = self.b.create_block();
                    self.b.set_cold_block(ok_blk);
                    let status = if vector {
                        self.flush_vec(rt);
                        let rt_v = self.b.ins().iconst(I64, rt as i64);
                        self.emit_helper_call(
                            HelperSig::R6,
                            jit_vstore_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_v, rt_v, user_v],
                        )
                    } else {
                        let val = self.get_reg(rt);
                        self.emit_helper_call(
                            HelperSig::R6,
                            jit_store_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_v, val, user_v],
                        )
                    };
                    self.emit_store_slow_epilogue(status, wb_k, pos_k, ok_blk);
                    self.b.switch_to_block(ok_blk);
                    if let Some((rn, wb)) = wb_k {
                        self.set_reg_sp(rn, wb);
                    }
                }
                MemRunOp::StorePair {
                    size,
                    vector,
                    rt,
                    rt2,
                } => {
                    let size_user_v = self
                        .b
                        .ins()
                        .iconst(I64, (size as i64) | ((user as i64) << 8));
                    let ok_blk = self.b.create_block();
                    self.b.set_cold_block(ok_blk);
                    let status = if vector {
                        self.flush_vec(rt);
                        if rt2 != rt {
                            self.flush_vec(rt2);
                        }
                        let rt_v = self.b.ins().iconst(I64, rt as i64);
                        let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
                        self.emit_helper_call(
                            HelperSig::R6,
                            jit_vstp_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_user_v, rt_v, rt2_v],
                        )
                    } else {
                        let v1 = self.get_reg(rt);
                        let v2 = self.get_reg(rt2);
                        self.emit_helper_call(
                            HelperSig::R6,
                            jit_stp_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va_k, size_user_v, v1, v2],
                        )
                    };
                    self.emit_store_slow_epilogue(status, wb_k, pos_k, ok_blk);
                    self.b.switch_to_block(ok_blk);
                    if let Some((rn, wb)) = wb_k {
                        self.set_reg_sp(rn, wb);
                    }
                }
            }
        }
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(merge_blk);
        self.pending_flags = saved_pf;
        if run.rn == 31 && final_wb.is_some() {
            let aligned_wb =
                (run.pre_off.unwrap_or(0) & 15 == 0) && (run.post_off.unwrap_or(0) & 15 == 0);
            self.sp_aligned_known = self.sp_aligned_known && aligned_wb;
        }
    }

    pub(super) fn emit_load_value(
        &mut self,
        va: Value,
        size: u8,
        data: Data,
        user: bool,
        pos: InsnPos,
    ) -> Value {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, bytes, Access::Read, user, hit_blk, miss_blk);

        // Fast path: direct x86 load from host RAM pointer.
        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let raw = match size {
            0 => {
                let v = self.b.ins().load(I8, mem, host, 0);
                self.b.ins().uextend(I64, v)
            }
            1 => {
                let v = self.b.ins().load(I16, mem, host, 0);
                self.b.ins().uextend(I64, v)
            }
            2 => {
                let v = self.b.ins().load(I32, mem, host, 0);
                self.b.ins().uextend(I64, v)
            }
            _ => self.b.ins().load(I64, mem, host, 0),
        };
        self.b.ins().jump(merge_blk, &[raw.into()]);

        // Cold path: invoke `jit_load_slow`; on fault jump directly to shared exit.
        self.b.switch_to_block(miss_blk);
        let slot = self.out_slot();
        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
        let size_v = self.b.ins().iconst(I64, bytes);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_load_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, user_v, out_ptr],
        );
        let ok_slow = self.b.create_block();
        self.emit_fault_check(status, pos, ok_slow);

        self.b.switch_to_block(ok_slow);
        let loaded_slow = self.b.ins().stack_load(I64, I64, slot, 0);
        self.b.ins().jump(merge_blk, &[loaded_slow.into()]);

        self.b.switch_to_block(merge_blk);
        let loaded = self.b.block_params(merge_blk)[0];
        match data {
            Data::Zero => loaded,
            Data::Sign64 => match size {
                0 => {
                    let v = self.b.ins().ireduce(I8, loaded);
                    self.b.ins().sextend(I64, v)
                }
                1 => {
                    let v = self.b.ins().ireduce(I16, loaded);
                    self.b.ins().sextend(I64, v)
                }
                2 => {
                    let v = self.b.ins().ireduce(I32, loaded);
                    self.b.ins().sextend(I64, v)
                }
                _ => loaded,
            },
            Data::Sign32 => {
                let s32 = match size {
                    0 => {
                        let v = self.b.ins().ireduce(I8, loaded);
                        self.b.ins().sextend(I32, v)
                    }
                    1 => {
                        let v = self.b.ins().ireduce(I16, loaded);
                        self.b.ins().sextend(I32, v)
                    }
                    _ => self.b.ins().ireduce(I32, loaded),
                };
                self.b.ins().uextend(I64, s32)
            }
            Data::Vector => unreachable!(),
        }
    }

    pub(super) fn emit_store_value(
        &mut self,
        va: Value,
        size: u8,
        value: Value,
        user: bool,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, bytes, Access::Write, user, hit_blk, miss_blk);

        // Fast path: direct x86 store to host RAM pointer.
        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        match size {
            0 => {
                let v = self.b.ins().ireduce(I8, value);
                self.b.ins().store(mem, v, host, 0);
            }
            1 => {
                let v = self.b.ins().ireduce(I16, value);
                self.b.ins().store(mem, v, host, 0);
            }
            2 => {
                let v = self.b.ins().ireduce(I32, value);
                self.b.ins().store(mem, v, host, 0);
            }
            _ => {
                self.b.ins().store(mem, value, host, 0);
            }
        }
        self.b.ins().jump(merge_blk, &[]);

        // Cold path: invoke `jit_store_slow`, handle fault or SMC via shared exit.
        self.b.switch_to_block(miss_blk);
        let size_v = self.b.ins().iconst(I64, bytes);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_store_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, value, user_v],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    fn emit_store_slow_epilogue(
        &mut self,
        status: Value,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
        merge_blk: Block,
    ) {
        let is_ok = self.b.ins().icmp_imm_s(IntCC::Equal, status, 0);
        let non_ok_blk = self.b.create_block();
        self.b.set_cold_block(non_ok_blk);
        self.b.ins().brif(is_ok, merge_blk, &[], non_ok_blk, &[]);

        self.b.switch_to_block(non_ok_blk);
        let saved_sp_aligned = self.sp_aligned_known;
        self.materialize_pending_into_nzcv();
        let is_smc = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
        let fault_pc = self.insn_pc(pos.idx);
        let next_pc = self.insn_pc(pos.idx + 1);
        let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
        let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
        let cont_code = self.b.ins().iconst(I64, EXIT_CONTINUE as i64);
        if let Some((rn, wb)) = writeback {
            let smc_blk = self.b.create_block();
            self.b.set_cold_block(smc_blk);
            self.b.ins().brif(
                is_smc,
                smc_blk,
                &[],
                self.exit_blk,
                &[fault_pc.into(), extra.into(), fault_code.into()],
            );
            self.b.switch_to_block(smc_blk);
            self.set_reg_sp(rn, wb);
            self.b.ins().jump(
                self.exit_blk,
                &[next_pc.into(), extra.into(), cont_code.into()],
            );
        } else {
            let pc = self.b.ins().select(is_smc, next_pc, fault_pc);
            let code = self.b.ins().select(is_smc, cont_code, fault_code);
            self.b
                .ins()
                .jump(self.exit_blk, &[pc.into(), extra.into(), code.into()]);
        }
        self.sp_aligned_known = saved_sp_aligned;
    }

    /// Handles a helper returning `STATUS_OK`, `STATUS_SMC`, or `STATUS_FAULT`
    /// where `commit` writes back the helper's architectural result registers
    /// (run on both the SMC-exit path and the normal `ok_blk` path).
    fn emit_status_with_commit(
        &mut self,
        status: Value,
        pos: InsnPos,
        mut commit: impl FnMut(&mut Self),
    ) {
        let is_ok = self.b.ins().icmp_imm_s(IntCC::Equal, status, 0);
        let ok_blk = self.b.create_block();
        let non_ok_blk = self.b.create_block();
        self.b.set_cold_block(non_ok_blk);
        self.b.ins().brif(is_ok, ok_blk, &[], non_ok_blk, &[]);

        self.b.switch_to_block(non_ok_blk);
        let saved_pf = self.pending_flags;
        self.flush_pending_flags();
        let is_smc = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
        let fault_pc = self.insn_pc(pos.idx);
        let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
        let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
        let smc_blk = self.b.create_block();
        self.b.set_cold_block(smc_blk);
        self.b.ins().brif(
            is_smc,
            smc_blk,
            &[],
            self.exit_blk,
            &[fault_pc.into(), extra.into(), fault_code.into()],
        );
        self.b.switch_to_block(smc_blk);
        commit(self);
        let next_pc = self.insn_pc(pos.idx + 1);
        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_CONTINUE);

        self.b.switch_to_block(ok_blk);
        self.pending_flags = saved_pf;
        commit(self);
    }

    fn emit_load_pair(&mut self, va: Value, size: u8, data: Data, pos: InsnPos) -> (Value, Value) {
        let elem = 1i64 << size;
        let total = elem * 2;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, total, Access::Read, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let (v1, v2) = if size == 2 {
            let a = self.b.ins().load(I32, mem, host, 0);
            let b = self.b.ins().load(I32, mem, host, 4);
            if data == Data::Sign64 {
                (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b))
            } else {
                (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b))
            }
        } else {
            let a = self.b.ins().load(I64, mem, host, 0);
            let b = self.b.ins().load(I64, mem, host, 8);
            (a, b)
        };
        self.b.ins().jump(merge_blk, &[v1.into(), v2.into()]);

        self.b.switch_to_block(miss_blk);
        let slot = self.out_slot();
        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let sign_v = self.b.ins().iconst(I64, (data == Data::Sign64) as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_ldp_slow as *const () as usize,
            &[
                self.cpu_ptr,
                self.board_ptr,
                va,
                size_user_v,
                sign_v,
                out_ptr,
            ],
        );
        let ok_slow = self.b.create_block();
        self.emit_fault_check(status, pos, ok_slow);

        self.b.switch_to_block(ok_slow);
        let r1 = self.b.ins().stack_load(I64, I64, slot, 0);
        let r2 = self.b.ins().stack_load(I64, I64, slot, 8);
        self.b.ins().jump(merge_blk, &[r1.into(), r2.into()]);

        self.b.switch_to_block(merge_blk);
        let p = self.b.block_params(merge_blk);
        (p[0], p[1])
    }

    fn emit_store_pair(
        &mut self,
        va: Value,
        size: u8,
        v1: Value,
        v2: Value,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let elem = 1i64 << size;
        let total = elem * 2;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, total, Access::Write, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        if size == 2 {
            let a = self.b.ins().ireduce(I32, v1);
            let b = self.b.ins().ireduce(I32, v2);
            self.b.ins().store(mem, a, host, 0);
            self.b.ins().store(mem, b, host, 4);
        } else {
            self.b.ins().store(mem, v1, host, 0);
            self.b.ins().store(mem, v2, host, 8);
        }
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(miss_blk);
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_stp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_user_v, v1, v2],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    pub(super) fn emit_vload(&mut self, va: Value, size: u8, rt: u8, user: bool, pos: InsnPos) {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let miss_ok_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(miss_blk);
        self.b.set_cold_block(miss_ok_blk);

        self.emit_tlb_probe(va, bytes, Access::Read, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let hit_val = match size {
            0 => {
                let v = self.b.ins().load(I8, mem, host, 0);
                let lo = self.b.ins().uextend(I64, v);
                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                self.vcast(v64, I8X16)
            }
            1 => {
                let v = self.b.ins().load(I16, mem, host, 0);
                let lo = self.b.ins().uextend(I64, v);
                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                self.vcast(v64, I8X16)
            }
            2 => {
                let v = self.b.ins().load(I32, mem, host, 0);
                let lo = self.b.ins().uextend(I64, v);
                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                self.vcast(v64, I8X16)
            }
            3 => {
                let lo = self.b.ins().load(I64, mem, host, 0);
                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                self.vcast(v64, I8X16)
            }
            _ => self.b.ins().load(I8X16, mem, host, 0),
        };
        self.b.ins().jump(merge_blk, &[hit_val.into()]);

        self.b.switch_to_block(miss_blk);
        let size_v = self.b.ins().iconst(I64, bytes);
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vload_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, rt_v, user_v],
        );
        self.emit_fault_check(status, pos, miss_ok_blk);

        self.b.switch_to_block(miss_ok_blk);
        let v_off = OFF_V0 + (rt as i32) * 16;
        let miss_val = self.b.ins().load(I8X16, mem, self.cpu_ptr, v_off);
        self.b.ins().jump(merge_blk, &[miss_val.into()]);

        self.b.switch_to_block(merge_blk);
        let loaded = self.b.block_params(merge_blk)[0];
        self.set_vec(rt, loaded);
    }

    pub(super) fn emit_vstore(
        &mut self,
        va: Value,
        size: u8,
        rt: u8,
        user: bool,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, bytes, Access::Write, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let vval = self.get_vec(rt);
        match size {
            0 => {
                let lo = self.b.ins().extractlane(vval, 0);
                self.b.ins().store(mem, lo, host, 0);
            }
            1 => {
                let v64 = self.vcast(vval, I64X2);
                let lo = self.b.ins().extractlane(v64, 0);
                let v16 = self.b.ins().ireduce(I16, lo);
                self.b.ins().store(mem, v16, host, 0);
            }
            2 => {
                let v64 = self.vcast(vval, I64X2);
                let lo = self.b.ins().extractlane(v64, 0);
                let v32 = self.b.ins().ireduce(I32, lo);
                self.b.ins().store(mem, v32, host, 0);
            }
            3 => {
                let v64 = self.vcast(vval, I64X2);
                let lo = self.b.ins().extractlane(v64, 0);
                self.b.ins().store(mem, lo, host, 0);
            }
            _ => {
                self.b.ins().store(mem, vval, host, 0);
            }
        }
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(miss_blk);
        self.flush_vec(rt);
        let size_v = self.b.ins().iconst(I64, bytes);
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vstore_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, rt_v, user_v],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    pub(super) fn emit_vload_pair(&mut self, va: Value, size: u8, rt: u8, rt2: u8, pos: InsnPos) {
        let total = 2i64 << size;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let miss_ok_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(miss_blk);
        self.b.set_cold_block(miss_ok_blk);

        self.emit_tlb_probe(va, total, Access::Read, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let (h1, h2) = match size {
            2 => {
                let a = self.b.ins().load(I32, mem, host, 0);
                let b = self.b.ins().load(I32, mem, host, 4);
                let a64 = self.b.ins().uextend(I64, a);
                let b64 = self.b.ins().uextend(I64, b);
                let av = self.b.ins().scalar_to_vector(I64X2, a64);
                let bv = self.b.ins().scalar_to_vector(I64X2, b64);
                (self.vcast(av, I8X16), self.vcast(bv, I8X16))
            }
            3 => {
                let a = self.b.ins().load(I64, mem, host, 0);
                let b = self.b.ins().load(I64, mem, host, 8);
                let av = self.b.ins().scalar_to_vector(I64X2, a);
                let bv = self.b.ins().scalar_to_vector(I64X2, b);
                (self.vcast(av, I8X16), self.vcast(bv, I8X16))
            }
            _ => {
                let a = self.b.ins().load(I8X16, mem, host, 0);
                let b = self.b.ins().load(I8X16, mem, host, 16);
                (a, b)
            }
        };
        self.b.ins().jump(merge_blk, &[h1.into(), h2.into()]);

        self.b.switch_to_block(miss_blk);
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vldp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_user_v, rt_v, rt2_v],
        );
        self.emit_fault_check(status, pos, miss_ok_blk);

        self.b.switch_to_block(miss_ok_blk);
        let m1 = self
            .b
            .ins()
            .load(I8X16, mem, self.cpu_ptr, OFF_V0 + (rt as i32) * 16);
        let m2 = self
            .b
            .ins()
            .load(I8X16, mem, self.cpu_ptr, OFF_V0 + (rt2 as i32) * 16);
        self.b.ins().jump(merge_blk, &[m1.into(), m2.into()]);

        self.b.switch_to_block(merge_blk);
        let v1 = self.b.block_params(merge_blk)[0];
        let v2 = self.b.block_params(merge_blk)[1];
        self.set_vec(rt, v1);
        self.set_vec(rt2, v2);
    }

    pub(super) fn emit_vstore_pair(
        &mut self,
        va: Value,
        size: u8,
        rt: u8,
        rt2: u8,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let total = 2i64 << size;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, total, Access::Write, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let v1 = self.get_vec(rt);
        let v2 = self.get_vec(rt2);
        match size {
            2 => {
                let a64 = self.vcast(v1, I64X2);
                let b64 = self.vcast(v2, I64X2);
                let a = self.b.ins().extractlane(a64, 0);
                let b = self.b.ins().extractlane(b64, 0);
                let a32 = self.b.ins().ireduce(I32, a);
                let b32 = self.b.ins().ireduce(I32, b);
                self.b.ins().store(mem, a32, host, 0);
                self.b.ins().store(mem, b32, host, 4);
            }
            3 => {
                let a64 = self.vcast(v1, I64X2);
                let b64 = self.vcast(v2, I64X2);
                let a = self.b.ins().extractlane(a64, 0);
                let b = self.b.ins().extractlane(b64, 0);
                self.b.ins().store(mem, a, host, 0);
                self.b.ins().store(mem, b, host, 8);
            }
            _ => {
                self.b.ins().store(mem, v1, host, 0);
                self.b.ins().store(mem, v2, host, 16);
            }
        }
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(miss_blk);
        self.flush_vec(rt);
        if rt2 != rt {
            self.flush_vec(rt2);
        }
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vstp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_user_v, rt_v, rt2_v],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    /// Emits a full x86-64 Store-Load barrier (`lock add dword ptr [rsp + disp], 0`)
    /// against this vCPU's private L1d-hot stack slot, avoiding `mfence`'s full
    /// pipeline serialization stall while draining the store buffer for ARMv8
    /// `DMB SY`, `DSB`, and RCsc `STLR`.
    fn emit_store_load_fence(&mut self) {
        let slot = self.out_slot();
        let addr = self.b.ins().stack_addr(I64, slot, 0);
        let zero = self.b.ins().iconst(I32, 0);
        let _ = self
            .b
            .ins()
            .atomic_rmw(I32, MemFlagsData::trusted(), AtomicRmwOp::Add, addr, zero);
    }

    /// Emits an inline TLB/code-epoch staleness check (with optional full
    /// Store-Load fence and `pending_tlb_ack` check). On mismatch, calls
    /// `jit_sync_tlb` and exits cleanly past the instruction.
    fn emit_sync_epochs(
        &mut self,
        idx: usize,
        pos: InsnPos,
        emit_fence: bool,
        check_pending: bool,
    ) {
        let mem = MemFlagsData::trusted();
        if emit_fence {
            self.emit_store_load_fence();
        }
        let local_tlb = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CPU_TLB_EPOCH);
        let global_tlb = self
            .b
            .ins()
            .load(I64, mem, self.board_ptr, OFF_BOARD_TLB_EPOCH);
        let tlb_stale = self.b.ins().icmp(IntCC::NotEqual, local_tlb, global_tlb);
        let local_code = self
            .b
            .ins()
            .load(I64, mem, self.cpu_ptr, OFF_CPU_CODE_EPOCH);
        let code_ptr = self
            .b
            .ins()
            .load(I64, mem, self.cpu_ptr, OFF_RAM_CODE_EPOCH_PTR);
        let global_code = self.b.ins().load(I64, mem, code_ptr, 0);
        let code_stale = self.b.ins().icmp(IntCC::NotEqual, local_code, global_code);
        let mut stale = self.b.ins().bor(tlb_stale, code_stale);
        if check_pending {
            let pending = self
                .b
                .ins()
                .load(I64, mem, self.cpu_ptr, OFF_CPU_PENDING_TLB_ACK);
            let has_pending = self.b.ins().icmp_imm_s(IntCC::NotEqual, pending, 0);
            stale = self.b.ins().bor(stale, has_pending);
        }
        let sync_blk = self.b.create_block();
        let cont_blk = self.b.create_block();
        self.b.set_cold_block(sync_blk);
        self.b.ins().brif(stale, sync_blk, &[], cont_blk, &[]);
        self.b.switch_to_block(sync_blk);
        self.emit_helper_void(
            HelperSig::V2,
            jit_sync_tlb as *const () as usize,
            &[self.cpu_ptr, self.board_ptr],
        );
        let next_pc = self.insn_pc(idx + 1);
        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_CONTINUE);
        self.b.switch_to_block(cont_blk);
    }

    /// Decrements `countdown_var` by `count` instructions.
    fn advance_counters(&mut self, count: i64) {
        let cd = self.b.use_var(self.countdown_var);
        let new_cd = self.b.ins().iadd_imm_s(cd, -count);
        self.b.def_var(self.countdown_var, new_cd);
    }

    /// Terminates the current Cranelift block by transferring to an intra-page
    /// target block `target_idx` (checking `countdown <= 0` on backward edges)
    /// or exiting to `target_pc`. Assumes counters already include this block.
    fn emit_jump_or_exit(
        &mut self,
        from_idx: usize,
        target_idx: Option<usize>,
        target_pc: Value,
        clif_blocks: &RegionBlocks,
        insns: &[Insn; 1024],
    ) {
        if let Some(t_idx) = target_idx
            && let Some((dest_blk, dest_kill)) = clif_blocks.get(t_idx)
        {
            match dest_kill {
                NzcvKill::Live => self.flush_pending_flags(),
                NzcvKill::ExceptFault => self.defer_pending_to_lazy(),
                NzcvKill::Always => {}
            }
            if t_idx <= from_idx {
                // Backward edge (loop): yield to the vCPU loop when countdown expires
                // so timers, IRQs and cross-vCPU TLBI shootdowns stay responsive.
                let cd = self.b.use_var(self.countdown_var);
                let zero = self.b.ins().iconst(I32, 0);
                let expired = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, cd, zero);
                if matches!(self.pending_flags, PendingFlags::None) {
                    let zero64 = self.b.ins().iconst(I64, 0);
                    let cont = self.b.ins().iconst(I64, EXIT_CONTINUE as i64);
                    self.b.ins().brif(
                        expired,
                        self.exit_blk,
                        &[target_pc.into(), zero64.into(), cont.into()],
                        dest_blk,
                        &[],
                    );
                } else {
                    let exp_blk = self.b.create_block();
                    self.b.set_cold_block(exp_blk);
                    self.b.ins().brif(expired, exp_blk, &[], dest_blk, &[]);
                    self.b.switch_to_block(exp_blk);
                    self.emit_exit(target_pc, 0, EXIT_CONTINUE);
                }
            } else {
                self.b.ins().jump(dest_blk, &[]);
            }
            return;
        }
        // Shadow regions truncate the page at the loop edge. The sentinel
        // says nothing about whether the real successor can run in the JIT.
        let code = if self.shadow {
            EXIT_CONTINUE
        } else if let Some(t_idx) = target_idx {
            if !is_lifted(insns[t_idx], self.flags) {
                EXIT_FALLBACK
            } else {
                self.alloc_direct_exit(t_idx)
            }
        } else {
            EXIT_CONTINUE
        };
        self.emit_exit(target_pc, 0, code);
    }

    /// Emits a conditional branch: advances counters by `block_insns`, then
    /// transfers to either the taken target (`idx + offset/4`) or fallthrough
    /// (`idx + 1`).
    fn emit_cond_branch(
        &mut self,
        taken: Value,
        idx: usize,
        offset: i32,
        block_insns: i64,
        clif_blocks: &RegionBlocks,
        insns: &[Insn; 1024],
    ) {
        let target_idx = intra_page_target(idx, offset);
        let fall_idx = (idx + 1 < 1024).then_some(idx + 1);
        // If neither successor kills NZCV before observing/exiting, materialize
        // deferred flags ONCE before the branch instead of duplicating the
        // computation in both `taken_blk` and `fall_blk` (and extending `a`/`b`
        // live ranges across the split).
        let taken_defers = target_idx
            .and_then(|t| clif_blocks.get(t))
            .is_some_and(|(_, k)| k != NzcvKill::Live);
        let fall_defers = fall_idx
            .and_then(|t| clif_blocks.get(t))
            .is_some_and(|(_, k)| k != NzcvKill::Live);
        if !taken_defers && !fall_defers {
            self.flush_pending_flags();
        }
        let saved_pf = self.pending_flags;
        self.advance_counters(block_insns);
        let taken_blk = self.b.create_block();
        let fall_blk = self.b.create_block();
        self.b.ins().brif(taken, taken_blk, &[], fall_blk, &[]);

        self.b.switch_to_block(taken_blk);
        self.pending_flags = saved_pf;
        let target_delta = ((idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
        let target_pc = if target_delta == 0 {
            self.entry_pc
        } else {
            let d = self.b.ins().iconst(I64, target_delta);
            self.b.ins().iadd(self.entry_pc, d)
        };
        self.emit_jump_or_exit(idx, target_idx, target_pc, clif_blocks, insns);

        self.b.switch_to_block(fall_blk);
        self.pending_flags = saved_pf;
        let fall_pc = self.insn_pc(idx + 1);
        self.emit_jump_or_exit(idx, fall_idx, fall_pc, clif_blocks, insns);
        self.pending_flags = PendingFlags::None;
    }

    /// Lifts one instruction at `pos` inside a basic block of length
    /// `block_insns`. Returns `true` if the instruction terminated the block.
    fn lift_insn(
        &mut self,
        insn: Insn,
        pos: InsnPos,
        block_insns: i64,
        clif_blocks: &RegionBlocks,
        insns: &[Insn; 1024],
    ) -> bool {
        let idx = pos.idx;
        match insn {
            Insn::AddSubImm {
                wide,
                sub,
                flags,
                rd,
                rn,
                imm,
            } => {
                let a_raw = self.get_reg_sp(rn);
                let a_op = if wide {
                    a_raw
                } else {
                    self.b.ins().ireduce(I32, a_raw)
                };
                let delta = if sub { -(imm as i64) } else { imm as i64 };
                if !flags {
                    let res_op = if imm == 0 {
                        a_op
                    } else {
                        self.b.ins().iadd_imm_s(a_op, delta)
                    };
                    let res = if wide {
                        res_op
                    } else {
                        self.b.ins().uextend(I64, res_op)
                    };
                    let keep_sp_align =
                        self.sp_aligned_known && rd == 31 && rn == 31 && (imm & 15 == 0);
                    self.set_reg_sp(rd, res);
                    if keep_sp_align {
                        self.sp_aligned_known = true;
                    }
                } else {
                    let ty = if wide { I64 } else { I32 };
                    let b_op = self.b.ins().iconst(ty, imm as i64);
                    let res_op = if rd < 31 {
                        let r = if imm == 0 {
                            a_op
                        } else {
                            self.b.ins().iadd_imm_s(a_op, delta)
                        };
                        let res64 = if wide {
                            r
                        } else {
                            self.b.ins().uextend(I64, r)
                        };
                        self.set_reg(rd, res64);
                        Some(r)
                    } else {
                        None
                    };
                    let pf = if sub {
                        PendingFlags::Sub {
                            wide,
                            a: a_op,
                            b: b_op,
                            res: res_op,
                        }
                    } else {
                        PendingFlags::Add {
                            wide,
                            a: a_op,
                            b: b_op,
                            res: res_op,
                        }
                    };
                    self.set_pending_flags(pf);
                }
            }
            Insn::LogicImm {
                wide,
                op,
                flags,
                rd,
                rn,
                imm,
            } => {
                let a = self.get_reg(rn);
                let imm_v = self.b.ins().iconst(I64, imm as i64);
                let raw = match op {
                    Logic::And => self.b.ins().band(a, imm_v),
                    Logic::Orr => self.b.ins().bor(a, imm_v),
                    Logic::Eor => self.b.ins().bxor(a, imm_v),
                };
                if flags {
                    let res_op = if wide {
                        raw
                    } else {
                        self.b.ins().ireduce(I32, raw)
                    };
                    if rd < 31 {
                        let res64 = if wide {
                            res_op
                        } else {
                            self.b.ins().uextend(I64, res_op)
                        };
                        self.set_reg(rd, res64);
                    }
                    self.set_pending_flags(PendingFlags::Logic { wide, res: res_op });
                } else {
                    let res = self.trim(raw, wide);
                    self.set_reg_sp(rd, res);
                }
            }
            Insn::MoveWide {
                wide,
                op,
                rd,
                imm,
                shift,
            } => {
                let value = (imm as u64) << shift;
                let res = match op {
                    MoveWide::Zero => {
                        let v = if wide { value } else { value as u32 as u64 };
                        self.b.ins().iconst(I64, v as i64)
                    }
                    MoveWide::Inverted => {
                        let inv = !value;
                        let v = if wide { inv } else { inv as u32 as u64 };
                        self.b.ins().iconst(I64, v as i64)
                    }
                    MoveWide::Keep => {
                        let cur = self.get_reg(rd);
                        let clear_mask = !(0xffffu64 << shift);
                        let m = self.b.ins().iconst(I64, clear_mask as i64);
                        let cleared = self.b.ins().band(cur, m);
                        let ins_v = self.b.ins().iconst(I64, value as i64);
                        let merged = self.b.ins().bor(cleared, ins_v);
                        self.trim(merged, wide)
                    }
                };
                self.set_reg(rd, res);
            }
            Insn::Bitfield {
                wide,
                op,
                rd,
                rn,
                immr,
                imms,
            } => {
                let src = self.get_reg(rn);
                let dst = if op == Bitfield::Insert {
                    self.get_reg(rd)
                } else {
                    src
                };
                let res = self.emit_bitfield(op, dst, src, immr as u32, imms as u32, wide);
                self.set_reg(rd, res);
            }
            Insn::Extract {
                wide,
                rd,
                rn,
                rm,
                lsb,
            } => {
                let rn_val = self.get_reg(rn);
                let high = self.trim(rn_val, wide);
                let rm_val = self.get_reg(rm);
                let low = self.trim(rm_val, wide);
                let size = if wide { 64u32 } else { 32u32 };
                let res = if lsb == 0 {
                    low
                } else {
                    let s_lo = self.b.ins().iconst(I64, lsb as i64);
                    let part_lo = self.b.ins().ushr(low, s_lo);
                    let s_hi = self.b.ins().iconst(I64, (size - lsb as u32) as i64);
                    let part_hi = self.b.ins().ishl(high, s_hi);
                    let combined = self.b.ins().bor(part_lo, part_hi);
                    self.trim(combined, wide)
                };
                self.set_reg(rd, res);
            }
            Insn::Adr { rd, page, offset } => {
                let res = if page {
                    // All instructions in this region share the same 4 KiB page as `entry_pc`.
                    let page_mask = self.b.ins().iconst(I64, !4095i64);
                    let base_page = self.b.ins().band(self.entry_pc, page_mask);
                    let add = (offset as i64).wrapping_shl(12);
                    if add == 0 {
                        base_page
                    } else {
                        let c = self.b.ins().iconst(I64, add);
                        self.b.ins().iadd(base_page, c)
                    }
                } else {
                    let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
                    if delta == 0 {
                        self.entry_pc
                    } else {
                        let c = self.b.ins().iconst(I64, delta);
                        self.b.ins().iadd(self.entry_pc, c)
                    }
                };
                self.set_reg(rd, res);
            }
            Insn::LogicReg {
                wide,
                op,
                invert,
                flags,
                rd,
                rn,
                rm,
                shift: kind,
                amount,
            } => {
                let rm_val = self.get_reg(rm);
                let mut b = self.emit_shift(rm_val, kind, amount as u32, wide);
                if invert {
                    b = self.b.ins().bnot(b);
                }
                let a = self.get_reg(rn);
                let raw = match op {
                    Logic::And => self.b.ins().band(a, b),
                    Logic::Orr => self.b.ins().bor(a, b),
                    Logic::Eor => self.b.ins().bxor(a, b),
                };
                if flags {
                    let res_op = if wide {
                        raw
                    } else {
                        self.b.ins().ireduce(I32, raw)
                    };
                    if rd < 31 {
                        let res64 = if wide {
                            res_op
                        } else {
                            self.b.ins().uextend(I64, res_op)
                        };
                        self.set_reg(rd, res64);
                    }
                    self.set_pending_flags(PendingFlags::Logic { wide, res: res_op });
                } else {
                    let res = self.trim(raw, wide);
                    self.set_reg(rd, res);
                }
            }
            Insn::AddSubShift {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                shift: kind,
                amount,
            } => {
                let rm_val = self.get_reg(rm);
                let b_raw = self.emit_shift(rm_val, kind, amount as u32, wide);
                let a_raw = self.get_reg(rn);
                let (a_op, b_op) = if wide {
                    (a_raw, b_raw)
                } else {
                    (
                        self.b.ins().ireduce(I32, a_raw),
                        self.b.ins().ireduce(I32, b_raw),
                    )
                };
                if !flags {
                    let res_op = if sub {
                        self.b.ins().isub(a_op, b_op)
                    } else {
                        self.b.ins().iadd(a_op, b_op)
                    };
                    let res = if wide {
                        res_op
                    } else {
                        self.b.ins().uextend(I64, res_op)
                    };
                    self.set_reg(rd, res);
                } else {
                    let res_op = if rd < 31 {
                        let r = if sub {
                            self.b.ins().isub(a_op, b_op)
                        } else {
                            self.b.ins().iadd(a_op, b_op)
                        };
                        let res64 = if wide {
                            r
                        } else {
                            self.b.ins().uextend(I64, r)
                        };
                        self.set_reg(rd, res64);
                        Some(r)
                    } else {
                        None
                    };
                    let pf = if sub {
                        PendingFlags::Sub {
                            wide,
                            a: a_op,
                            b: b_op,
                            res: res_op,
                        }
                    } else {
                        PendingFlags::Add {
                            wide,
                            a: a_op,
                            b: b_op,
                            res: res_op,
                        }
                    };
                    self.set_pending_flags(pf);
                }
            }
            Insn::AddSubExtend {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                option,
                amount,
            } => {
                let rm_val = self.get_reg(rm);
                let b_raw = self.emit_extend(rm_val, option, amount);
                let a_raw = self.get_reg_sp(rn);
                let (a_op, b_op) = if wide {
                    (a_raw, b_raw)
                } else {
                    (
                        self.b.ins().ireduce(I32, a_raw),
                        self.b.ins().ireduce(I32, b_raw),
                    )
                };
                if !flags {
                    let res_op = if sub {
                        self.b.ins().isub(a_op, b_op)
                    } else {
                        self.b.ins().iadd(a_op, b_op)
                    };
                    let res = if wide {
                        res_op
                    } else {
                        self.b.ins().uextend(I64, res_op)
                    };
                    self.set_reg_sp(rd, res);
                } else {
                    let res_op = if rd < 31 {
                        let r = if sub {
                            self.b.ins().isub(a_op, b_op)
                        } else {
                            self.b.ins().iadd(a_op, b_op)
                        };
                        let res64 = if wide {
                            r
                        } else {
                            self.b.ins().uextend(I64, r)
                        };
                        self.set_reg(rd, res64);
                        Some(r)
                    } else {
                        None
                    };
                    let pf = if sub {
                        PendingFlags::Sub {
                            wide,
                            a: a_op,
                            b: b_op,
                            res: res_op,
                        }
                    } else {
                        PendingFlags::Add {
                            wide,
                            a: a_op,
                            b: b_op,
                            res: res_op,
                        }
                    };
                    self.set_pending_flags(pf);
                }
            }
            Insn::AddSubCarry {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
            } => {
                let mut b = self.get_reg(rm);
                if sub {
                    b = self.b.ins().bnot(b);
                }
                let a = self.get_reg(rn);
                let nzcv_cur = self.get_nzcv();
                let one = self.b.ins().iconst(I32, 1);
                let c_shifted = self.b.ins().ushr(nzcv_cur, one);
                let carry = self.b.ins().band(c_shifted, one);
                let (res, nzcv) = self.emit_add_with_carry(a, b, carry, wide, flags);
                if let Some(f) = nzcv {
                    self.set_nzcv(f);
                }
                self.set_reg(rd, res);
            }
            Insn::CondCompare {
                wide,
                sub,
                imm,
                rn,
                operand,
                nzcv,
                cond,
            } => {
                let holds = self.eval_cond(cond);
                let a_raw = self.get_reg(rn);
                let b_raw = if imm {
                    self.b.ins().iconst(I64, operand as i64)
                } else {
                    self.get_reg(operand)
                };
                let (a_op, b_op) = if wide {
                    (a_raw, b_raw)
                } else {
                    (
                        self.b.ins().ireduce(I32, a_raw),
                        self.b.ins().ireduce(I32, b_raw),
                    )
                };
                let pf = if sub {
                    PendingFlags::Sub {
                        wide,
                        a: a_op,
                        b: b_op,
                        res: None,
                    }
                } else {
                    PendingFlags::Add {
                        wide,
                        a: a_op,
                        b: b_op,
                        res: None,
                    }
                };
                let computed = self.emit_pending_nzcv(pf);
                let fallback = self.b.ins().iconst(I32, nzcv as i64);
                let next_flags = self.b.ins().select(holds, computed, fallback);
                self.set_nzcv(next_flags);
            }
            Insn::CondSelect {
                wide,
                op,
                rd,
                rn,
                rm,
                cond,
            } => {
                let holds = self.eval_cond(cond);
                let a = self.get_reg(rn);
                let b_raw = self.get_reg(rm);
                let alt = match op {
                    Select::Plain => b_raw,
                    Select::Increment => {
                        let one = self.b.ins().iconst(I64, 1);
                        self.b.ins().iadd(b_raw, one)
                    }
                    Select::Invert => self.b.ins().bnot(b_raw),
                    Select::Negate => self.b.ins().ineg(b_raw),
                };
                let chosen = self.b.ins().select(holds, a, alt);
                let res = self.trim(chosen, wide);
                self.set_reg(rd, res);
            }
            Insn::Multiply {
                wide,
                op,
                sub,
                rd,
                rn,
                rm,
                ra,
            } => {
                let a = self.get_reg(rn);
                let b = self.get_reg(rm);
                let product = match op {
                    Multiply::Low => self.b.ins().imul(a, b),
                    Multiply::SignedLong => {
                        let a32 = self.b.ins().ireduce(I32, a);
                        let b32 = self.b.ins().ireduce(I32, b);
                        let a64 = self.b.ins().sextend(I64, a32);
                        let b64 = self.b.ins().sextend(I64, b32);
                        self.b.ins().imul(a64, b64)
                    }
                    Multiply::UnsignedLong => {
                        let a32 = self.b.ins().ireduce(I32, a);
                        let b32 = self.b.ins().ireduce(I32, b);
                        let a64 = self.b.ins().uextend(I64, a32);
                        let b64 = self.b.ins().uextend(I64, b32);
                        self.b.ins().imul(a64, b64)
                    }
                    Multiply::SignedHigh => self.b.ins().smulhi(a, b),
                    Multiply::UnsignedHigh => self.b.ins().umulhi(a, b),
                };
                let acc = match op {
                    Multiply::SignedHigh | Multiply::UnsignedHigh => product,
                    _ => {
                        let addend = self.get_reg(ra);
                        if sub {
                            self.b.ins().isub(addend, product)
                        } else {
                            self.b.ins().iadd(addend, product)
                        }
                    }
                };
                let res = self.trim(acc, wide);
                self.set_reg(rd, res);
            }
            Insn::Binary {
                wide,
                op,
                rd,
                rn,
                rm,
            } => {
                let rn_raw = self.get_reg(rn);
                let a = self.trim(rn_raw, wide);
                let rm_raw = self.get_reg(rm);
                let b = self.trim(rm_raw, wide);
                let res = match op {
                    Binary::Udiv => {
                        let zero = self.b.ins().iconst(I64, 0);
                        let is_zero = self.b.ins().icmp(IntCC::Equal, b, zero);
                        let div_blk = self.b.create_block();
                        let merge_blk = self.b.create_block();
                        self.b.append_block_param(merge_blk, I64);
                        self.b
                            .ins()
                            .brif(is_zero, merge_blk, &[zero.into()], div_blk, &[]);
                        self.b.switch_to_block(div_blk);
                        let q = if wide {
                            self.b.ins().udiv(a, b)
                        } else {
                            let a32 = self.b.ins().ireduce(I32, a);
                            let b32 = self.b.ins().ireduce(I32, b);
                            let q32 = self.b.ins().udiv(a32, b32);
                            self.b.ins().uextend(I64, q32)
                        };
                        self.b.ins().jump(merge_blk, &[q.into()]);
                        self.b.switch_to_block(merge_blk);
                        self.b.block_params(merge_blk)[0]
                    }
                    Binary::Sdiv => {
                        let zero = self.b.ins().iconst(I64, 0);
                        let is_zero = self.b.ins().icmp(IntCC::Equal, b, zero);
                        let check_ovf_blk = self.b.create_block();
                        let div_blk = self.b.create_block();
                        let merge_blk = self.b.create_block();
                        self.b.append_block_param(merge_blk, I64);
                        self.b
                            .ins()
                            .brif(is_zero, merge_blk, &[zero.into()], check_ovf_blk, &[]);

                        self.b.switch_to_block(check_ovf_blk);
                        if wide {
                            let min_v = self.b.ins().iconst(I64, i64::MIN);
                            let neg1 = self.b.ins().iconst(I64, -1);
                            let is_min = self.b.ins().icmp(IntCC::Equal, a, min_v);
                            let is_neg1 = self.b.ins().icmp(IntCC::Equal, b, neg1);
                            let ovf = self.b.ins().band(is_min, is_neg1);
                            self.b
                                .ins()
                                .brif(ovf, merge_blk, &[min_v.into()], div_blk, &[]);
                            self.b.switch_to_block(div_blk);
                            let q = self.b.ins().sdiv(a, b);
                            self.b.ins().jump(merge_blk, &[q.into()]);
                        } else {
                            let a32 = self.b.ins().ireduce(I32, a);
                            let b32 = self.b.ins().ireduce(I32, b);
                            let min32 = self.b.ins().iconst(I32, i32::MIN as i64);
                            let neg1 = self.b.ins().iconst(I32, -1);
                            let is_min = self.b.ins().icmp(IntCC::Equal, a32, min32);
                            let is_neg1 = self.b.ins().icmp(IntCC::Equal, b32, neg1);
                            let ovf = self.b.ins().band(is_min, is_neg1);
                            let min64 = self.b.ins().iconst(I64, (i32::MIN as u32) as i64);
                            self.b
                                .ins()
                                .brif(ovf, merge_blk, &[min64.into()], div_blk, &[]);
                            self.b.switch_to_block(div_blk);
                            let q32 = self.b.ins().sdiv(a32, b32);
                            let q64 = self.b.ins().uextend(I64, q32);
                            self.b.ins().jump(merge_blk, &[q64.into()]);
                        }
                        self.b.switch_to_block(merge_blk);
                        self.b.block_params(merge_blk)[0]
                    }
                    Binary::Shift(kind) => {
                        if wide {
                            match kind {
                                Shift::Lsl => self.b.ins().ishl(a, b),
                                Shift::Lsr => self.b.ins().ushr(a, b),
                                Shift::Asr => self.b.ins().sshr(a, b),
                                Shift::Ror => self.b.ins().rotr(a, b),
                            }
                        } else {
                            let a32 = self.b.ins().ireduce(I32, a);
                            let b32 = self.b.ins().ireduce(I32, b);
                            let r32 = match kind {
                                Shift::Lsl => self.b.ins().ishl(a32, b32),
                                Shift::Lsr => self.b.ins().ushr(a32, b32),
                                Shift::Asr => self.b.ins().sshr(a32, b32),
                                Shift::Ror => self.b.ins().rotr(a32, b32),
                            };
                            self.b.ins().uextend(I64, r32)
                        }
                    }
                    Binary::Crc { size, castagnoli } => {
                        let bytes = self.b.ins().iconst(I64, 1i64 << size);
                        let cast = self.b.ins().iconst(I64, castagnoli as i64);
                        self.emit_helper_call(
                            HelperSig::R4,
                            jit_crc as *const () as usize,
                            &[a, rm_raw, bytes, cast],
                        )
                    }
                };
                let res = self.trim(res, wide);
                self.set_reg(rd, res);
            }
            Insn::Unary { wide, op, rd, rn } => {
                let rn_raw = self.get_reg(rn);
                let a = self.trim(rn_raw, wide);
                let res = match (op, wide) {
                    (Unary::Rbit, true) => self.b.ins().bitrev(a),
                    (Unary::Rbit, false) => {
                        let a32 = self.b.ins().ireduce(I32, a);
                        let r32 = self.b.ins().bitrev(a32);
                        self.b.ins().uextend(I64, r32)
                    }
                    (Unary::Rev16, _) => {
                        let mask = self.b.ins().iconst(I64, 0x00ff_00ff_00ff_00ff_u64 as i64);
                        let s8 = self.b.ins().iconst(I64, 8);
                        let lo = self.b.ins().band(a, mask);
                        let hi_part = self.b.ins().ishl(lo, s8);
                        let shifted = self.b.ins().ushr(a, s8);
                        let lo_part = self.b.ins().band(shifted, mask);
                        self.b.ins().bor(hi_part, lo_part)
                    }
                    (Unary::Rev32, _) => {
                        let swapped = self.b.ins().bswap(a);
                        let s32 = self.b.ins().iconst(I64, 32);
                        self.b.ins().rotl(swapped, s32)
                    }
                    (Unary::Rev, true) => self.b.ins().bswap(a),
                    (Unary::Rev, false) => {
                        let a32 = self.b.ins().ireduce(I32, a);
                        let r32 = self.b.ins().bswap(a32);
                        self.b.ins().uextend(I64, r32)
                    }
                    (Unary::Clz, true) => self.b.ins().clz(a),
                    (Unary::Clz, false) => {
                        let a32 = self.b.ins().ireduce(I32, a);
                        let r32 = self.b.ins().clz(a32);
                        self.b.ins().uextend(I64, r32)
                    }
                    (Unary::Cls, true) => {
                        let one = self.b.ins().iconst(I64, 1);
                        let shifted = self.b.ins().sshr(a, one);
                        let x = self.b.ins().bxor(a, shifted);
                        let lz = self.b.ins().clz(x);
                        self.b.ins().isub(lz, one)
                    }
                    (Unary::Cls, false) => {
                        let a32 = self.b.ins().ireduce(I32, a);
                        let one32 = self.b.ins().iconst(I32, 1);
                        let shifted = self.b.ins().sshr(a32, one32);
                        let x = self.b.ins().bxor(a32, shifted);
                        let lz = self.b.ins().clz(x);
                        let r32 = self.b.ins().isub(lz, one32);
                        self.b.ins().uextend(I64, r32)
                    }
                };
                let res = self.trim(res, wide);
                self.set_reg(rd, res);
            }
            Insn::Branch { link, offset } => {
                if link {
                    let lr = self.insn_pc(idx + 1);
                    self.set_reg(30, lr);
                    if idx + 1 < 1024 && is_lifted(insns[idx + 1], self.flags) {
                        self.emit_rsb_push(lr);
                    }
                    let target_idx = intra_page_target(idx, offset);
                    let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
                    let target_pc = if delta == 0 {
                        self.entry_pc
                    } else {
                        let d = self.b.ins().iconst(I64, delta);
                        self.b.ins().iadd(self.entry_pc, d)
                    };
                    let code = if let Some(t_idx) = target_idx
                        && is_lifted(insns[t_idx], self.flags)
                    {
                        self.alloc_direct_exit(t_idx)
                    } else {
                        EXIT_CONTINUE
                    };
                    self.emit_exit(target_pc, block_insns, code);
                    return true;
                }
                self.advance_counters(block_insns);
                let target_idx = intra_page_target(idx, offset);
                let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
                let target_pc = if delta == 0 {
                    self.entry_pc
                } else {
                    let d = self.b.ins().iconst(I64, delta);
                    self.b.ins().iadd(self.entry_pc, d)
                };
                self.emit_jump_or_exit(idx, target_idx, target_pc, clif_blocks, insns);
                return true;
            }
            Insn::BranchCond { cond, offset } => {
                let taken = self.eval_cond(cond);
                self.emit_cond_branch(taken, idx, offset, block_insns, clif_blocks, insns);
                return true;
            }
            Insn::CompareBranch {
                wide,
                nonzero,
                rt,
                offset,
            } => {
                let rt_raw = self.get_reg(rt);
                let val = self.trim(rt_raw, wide);
                let zero = self.b.ins().iconst(I64, 0);
                let cc = if nonzero {
                    IntCC::NotEqual
                } else {
                    IntCC::Equal
                };
                let taken = self.b.ins().icmp(cc, val, zero);
                self.emit_cond_branch(taken, idx, offset, block_insns, clif_blocks, insns);
                return true;
            }
            Insn::TestBranch {
                nonzero,
                rt,
                bit,
                offset,
            } => {
                let val = self.get_reg(rt);
                let mask = self.b.ins().iconst(I64, (1u64 << bit) as i64);
                let masked = self.b.ins().band(val, mask);
                let zero = self.b.ins().iconst(I64, 0);
                let cc = if nonzero {
                    IntCC::NotEqual
                } else {
                    IntCC::Equal
                };
                let taken = self.b.ins().icmp(cc, masked, zero);
                self.emit_cond_branch(taken, idx, offset, block_insns, clif_blocks, insns);
                return true;
            }
            Insn::BranchReg { link, rn } => {
                let dest = self.get_reg(rn);
                let code = if link {
                    let lr = self.insn_pc(idx + 1);
                    self.set_reg(30, lr);
                    if idx + 1 < 1024 && is_lifted(insns[idx + 1], self.flags) {
                        self.emit_rsb_push(lr);
                    }
                    EXIT_CONTINUE
                } else if rn == 30 && self.enable_linking {
                    self.has_ret = true;
                    EXIT_HINT_RET
                } else {
                    EXIT_CONTINUE
                };
                self.emit_exit(dest, block_insns, code);
                return true;
            }
            Insn::Load {
                size,
                data,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                let (va, writeback) = self.emit_address(rn, address, pos);
                let user = self.user() || unprivileged;
                if data == Data::Vector {
                    self.emit_vload(va, size, rt, user, pos);
                } else {
                    let value = self.emit_load_value(va, size, data, user, pos);
                    self.set_reg(rt, value);
                }
                if let Some(wb) = writeback {
                    self.set_reg_sp(rn, wb);
                }
            }
            Insn::Store {
                size,
                vector,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                let (va, writeback) = self.emit_address(rn, address, pos);
                let user = self.user() || unprivileged;
                let wb_pair = writeback.map(|wb| (rn, wb));
                if vector {
                    self.emit_vstore(va, size, rt, user, wb_pair, pos);
                } else {
                    let value = self.get_reg(rt);
                    self.emit_store_value(va, size, value, user, wb_pair, pos);
                }
            }
            Insn::LoadPair {
                size,
                data,
                rt,
                rt2,
                rn,
                offset,
                index,
            } => {
                let (va, writeback) =
                    self.emit_address(rn, Address::Immediate { offset, index }, pos);
                if data == Data::Vector {
                    self.emit_vload_pair(va, size, rt, rt2, pos);
                } else {
                    let (v1, v2) = self.emit_load_pair(va, size, data, pos);
                    self.set_reg(rt, v1);
                    self.set_reg(rt2, v2);
                }
                if let Some(wb) = writeback {
                    let keep_sp_align = self.sp_aligned_known && rn == 31 && (offset & 15 == 0);
                    self.set_reg_sp(rn, wb);
                    if keep_sp_align {
                        self.sp_aligned_known = true;
                    }
                }
            }
            Insn::StorePair {
                size,
                vector,
                rt,
                rt2,
                rn,
                offset,
                index,
            } => {
                let (va, writeback) =
                    self.emit_address(rn, Address::Immediate { offset, index }, pos);
                let keep_sp_align =
                    self.sp_aligned_known && rn == 31 && writeback.is_some() && (offset & 15 == 0);
                let wb_pair = writeback.map(|wb| (rn, wb));
                if vector {
                    self.emit_vstore_pair(va, size, rt, rt2, wb_pair, pos);
                } else {
                    let v1 = self.get_reg(rt);
                    let v2 = self.get_reg(rt2);
                    self.emit_store_pair(va, size, v1, v2, wb_pair, pos);
                }
                if keep_sp_align {
                    self.sp_aligned_known = true;
                }
            }
            Insn::System {
                read: true,
                key,
                rt,
            } => {
                let mem = MemFlagsData::trusted();
                let val = match key {
                    TPIDR_EL0 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TPIDR_EL0),
                    TPIDRRO_EL0 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TPIDRRO_EL0),
                    TPIDR_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TPIDR_EL1),
                    SPSR_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_SPSR),
                    ELR_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_ELR),
                    ESR_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_ESR),
                    FAR_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_FAR),
                    VBAR_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_VBAR),
                    TTBR0_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TTBR0),
                    TTBR1_EL1 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TTBR1),
                    SP_EL0 => self.b.ins().load(I64, mem, self.cpu_ptr, OFF_BANKED_SP0),
                    CURRENT_EL => self.b.ins().iconst(I64, 4),
                    CTR_EL0 => self.b.ins().iconst(I64, CTR as i64),
                    DAIF => {
                        let d = self.b.ins().load(I8, mem, self.cpu_ptr, OFF_DAIF);
                        let d64 = self.b.ins().uextend(I64, d);
                        self.b.ins().ishl_imm_u(d64, 6)
                    }
                    NZCV => {
                        let n = self.get_nzcv();
                        let n64 = self.b.ins().uextend(I64, n);
                        self.b.ins().ishl_imm_u(n64, 28)
                    }
                    CNTVCT_EL0 | CNTPCT_EL0 => self.emit_helper_call(
                        HelperSig::R1,
                        jit_clock_now as *const () as usize,
                        &[self.board_ptr],
                    ),
                    CNTV_CVAL_EL0 => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CNTV_COMPARE)
                    }
                    CNTV_CTL_EL0 => {
                        let now = self.emit_helper_call(
                            HelperSig::R1,
                            jit_clock_now as *const () as usize,
                            &[self.board_ptr],
                        );
                        let cmp = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CNTV_COMPARE);
                        let fired = self
                            .b
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, now, cmp);
                        let fired64 = self.b.ins().uextend(I64, fired);
                        let istatus = self.b.ins().ishl_imm_u(fired64, 2);
                        let ctl = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CNTV_CONTROL);
                        self.b.ins().bor(ctl, istatus)
                    }
                    CNTV_TVAL_EL0 => {
                        let now = self.emit_helper_call(
                            HelperSig::R1,
                            jit_clock_now as *const () as usize,
                            &[self.board_ptr],
                        );
                        let cmp = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CNTV_COMPARE);
                        let diff = self.b.ins().isub(cmp, now);
                        let lo = self.b.ins().ireduce(I32, diff);
                        self.b.ins().uextend(I64, lo)
                    }
                    FPCR => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        let v = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_FPCR);
                        self.b.ins().uextend(I64, v)
                    }
                    FPSR => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        let v = self.b.ins().load(I32, mem, self.cpu_ptr, OFF_FPSR);
                        self.b.ins().uextend(I64, v)
                    }
                    CNTFRQ_EL0 => self.b.ins().iconst(I64, TIMER_HZ as i64),
                    DCZID_EL0 => {
                        let dczid = dczid_value(self.user(), self.flags & FLAG_DZE != 0);
                        self.b.ins().iconst(I64, dczid as i64)
                    }
                    _ => unreachable!("non-lifted MRS key"),
                };
                self.set_reg(rt, val);
            }
            Insn::System {
                read: false,
                key,
                rt,
            } => {
                let mem = MemFlagsData::trusted();
                match key {
                    DC_CVAC | DC_CVAU | DC_CIVAC => {
                        let va = self.get_reg(rt);
                        let hit_blk = self.b.create_block();
                        self.b.append_block_param(hit_blk, I64);
                        let miss_blk = self.b.create_block();
                        let merge_blk = self.b.create_block();
                        self.b.set_cold_block(miss_blk);
                        self.emit_tlb_probe(va, 1, Access::Read, false, hit_blk, miss_blk);

                        self.b.switch_to_block(hit_blk);
                        self.b.ins().jump(merge_blk, &[]);

                        self.b.switch_to_block(miss_blk);
                        let is_ic = self.b.ins().iconst(I64, 0);
                        let status = self.emit_helper_call(
                            HelperSig::R4,
                            jit_cache_maint_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va, is_ic],
                        );
                        self.emit_store_slow_epilogue(status, None, pos, merge_blk);
                        self.b.switch_to_block(merge_blk);
                    }
                    IC_IVAU => {
                        let va = self.get_reg(rt);
                        let merge_blk = self.b.create_block();
                        let is_ic = self.b.ins().iconst(I64, 1);
                        let status = self.emit_helper_call(
                            HelperSig::R4,
                            jit_cache_maint_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va, is_ic],
                        );
                        self.emit_store_slow_epilogue(status, None, pos, merge_blk);
                        self.b.switch_to_block(merge_blk);
                    }
                    DC_ZVA => {
                        let va = self.get_reg(rt);
                        let aligned = self.b.ins().band_imm_s(va, !63i64);
                        let user = self.user();
                        let hit_blk = self.b.create_block();
                        self.b.append_block_param(hit_blk, I64);
                        let miss_blk = self.b.create_block();
                        let merge_blk = self.b.create_block();
                        self.b.set_cold_block(miss_blk);
                        self.emit_tlb_probe(aligned, 64, Access::Write, user, hit_blk, miss_blk);

                        self.b.switch_to_block(hit_blk);
                        let host = self.b.block_params(hit_blk)[0];
                        let z = self.b.ins().iconst(I64, 0);
                        for off in (0..64i32).step_by(8) {
                            self.b.ins().store(mem, z, host, off);
                        }
                        self.b.ins().jump(merge_blk, &[]);

                        self.b.switch_to_block(miss_blk);
                        let user_v = self.b.ins().iconst(I64, user as i64);
                        let status = self.emit_helper_call(
                            HelperSig::R4,
                            jit_dc_zva_slow as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, va, user_v],
                        );
                        self.emit_store_slow_epilogue(status, None, pos, merge_blk);
                        self.b.switch_to_block(merge_blk);
                    }
                    DAIF => {
                        let val = self.get_reg(rt);
                        let sh = self.b.ins().ushr_imm_u(val, 6);
                        let masked = self.b.ins().band_imm_u(sh, 15);
                        let new_daif = self.b.ins().ireduce(I8, masked);
                        self.b.ins().store(mem, new_daif, self.cpu_ptr, OFF_DAIF);
                        self.emit_irq_unmask_exit(new_daif, pos);
                    }
                    TTBR0_EL1 | TTBR1_EL1 => {
                        let val = self.get_reg(rt);
                        let which = self.b.ins().iconst(I64, (key & 1) as i64);
                        self.emit_helper_void(
                            HelperSig::V4,
                            jit_write_ttbr as *const () as usize,
                            &[self.cpu_ptr, self.board_ptr, which, val],
                        );
                        let next_pc = self.insn_pc(idx + 1);
                        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_CONTINUE);
                        return true;
                    }
                    CNTV_CTL_EL0 => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        let val = self.get_reg(rt);
                        let masked = self.b.ins().band_imm_u(val, 3);
                        self.b
                            .ins()
                            .store(mem, masked, self.cpu_ptr, OFF_CNTV_CONTROL);
                        let next_pc = self.insn_pc(idx + 1);
                        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_IRQ_YIELD);
                        return true;
                    }
                    CNTV_CVAL_EL0 | CNTV_TVAL_EL0 => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        let val = self.get_reg(rt);
                        let cmp = if key == CNTV_CVAL_EL0 {
                            val
                        } else {
                            let now = self.emit_helper_call(
                                HelperSig::R1,
                                jit_clock_now as *const () as usize,
                                &[self.board_ptr],
                            );
                            let lo = self.b.ins().ireduce(I32, val);
                            let delta = self.b.ins().sextend(I64, lo);
                            self.b.ins().iadd(now, delta)
                        };
                        self.b.ins().store(mem, cmp, self.cpu_ptr, OFF_CNTV_COMPARE);
                        // Only yield to `poll_board` when the virtual timer is currently
                        // enabled and unmasked (`control & 3 == 1`); otherwise changing
                        // `compare` cannot change `Timer::fired()`.
                        let ctl = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CNTV_CONTROL);
                        let ctl_bits = self.b.ins().band_imm_u(ctl, 3);
                        let active = self.b.ins().icmp_imm_s(IntCC::Equal, ctl_bits, 1);
                        let yield_blk = self.b.create_block();
                        let cont_blk = self.b.create_block();
                        self.b.set_cold_block(yield_blk);
                        self.b.ins().brif(active, yield_blk, &[], cont_blk, &[]);
                        self.b.switch_to_block(yield_blk);
                        let next_pc = self.insn_pc(idx + 1);
                        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_IRQ_YIELD);
                        self.b.switch_to_block(cont_blk);
                    }
                    FPCR => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        let val = self.get_reg(rt);
                        let masked = self.b.ins().band_imm_u(val, FPCR_MASK as i64);
                        let v32 = self.b.ins().ireduce(I32, masked);
                        self.b.ins().store(mem, v32, self.cpu_ptr, OFF_FPCR);
                        if let Some(var) = self.fpcr_ok_var {
                            let ok = self.b.ins().icmp_imm_s(IntCC::Equal, v32, 0);
                            self.b.def_var(var, ok);
                        }
                        if self.fp_ctx_ixc_var.is_some() {
                            self.refresh_fp_ctx_ixc();
                        }
                    }
                    FPSR => {
                        if self.shadow {
                            self.needs_host = true;
                        }
                        let val = self.get_reg(rt);
                        let masked = self.b.ins().band_imm_u(val, FPSR_MASK as i64);
                        let v32 = self.b.ins().ireduce(I32, masked);
                        self.b.ins().store(mem, v32, self.cpu_ptr, OFF_FPSR);
                        if self.fp_ctx_ixc_var.is_some() {
                            self.refresh_fp_ctx_ixc();
                        }
                    }
                    _ => {
                        let val = self.get_reg(rt);
                        match key {
                            TPIDR_EL0 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_TPIDR_EL0);
                            }
                            TPIDRRO_EL0 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_TPIDRRO_EL0);
                            }
                            TPIDR_EL1 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_TPIDR_EL1);
                            }
                            SPSR_EL1 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_SPSR);
                            }
                            ELR_EL1 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_ELR);
                            }
                            ESR_EL1 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_ESR);
                            }
                            FAR_EL1 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_FAR);
                            }
                            VBAR_EL1 => {
                                let masked = self.b.ins().band_imm_s(val, !0x7ffi64);
                                self.b.ins().store(mem, masked, self.cpu_ptr, OFF_VBAR);
                            }
                            SP_EL0 => {
                                self.b.ins().store(mem, val, self.cpu_ptr, OFF_BANKED_SP0);
                            }
                            NZCV => {
                                let sh = self.b.ins().ushr_imm_u(val, 28);
                                let masked = self.b.ins().band_imm_u(sh, 15);
                                let n32 = self.b.ins().ireduce(I32, masked);
                                self.set_nzcv(n32);
                            }
                            _ => unreachable!("non-lifted MSR key"),
                        }
                    }
                }
            }
            Insn::MsrImm { op1: 3, crm, op2 } => {
                let mem = MemFlagsData::trusted();
                let cur = self.b.ins().load(I8, mem, self.cpu_ptr, OFF_DAIF);
                if op2 == 6 {
                    let next = self.b.ins().bor_imm_u(cur, crm as i64);
                    self.b.ins().store(mem, next, self.cpu_ptr, OFF_DAIF);
                } else {
                    let next = self.b.ins().band_imm_u(cur, (!crm) as i64);
                    self.b.ins().store(mem, next, self.cpu_ptr, OFF_DAIF);
                    self.emit_irq_unmask_exit(next, pos);
                }
            }
            Insn::Barrier(kind) => match kind {
                // On x86-64 TSO, Load-Load, Load-Store, and Store-Store ordering
                // are already enforced in hardware; every surrounding guest
                // load/store has an opaque slow-path helper call preventing IR
                // reordering.
                BarrierKind::DmbLd | BarrierKind::DmbSt => {}
                BarrierKind::DmbFull => {
                    if !self.store_buf_clean && !fence_absorbed_ahead(insns, idx + 1, self.blk_end)
                    {
                        self.emit_store_load_fence();
                        self.store_buf_clean = true;
                    }
                }
                BarrierKind::Dsb => {
                    self.emit_sync_epochs(idx, pos, !self.store_buf_clean, true);
                    self.store_buf_clean = true;
                }
                BarrierKind::Isb => {
                    self.emit_sync_epochs(idx, pos, false, false);
                }
            },
            Insn::Clrex => {
                self.emit_helper_void(
                    HelperSig::V1,
                    jit_clrex as *const () as usize,
                    &[self.cpu_ptr],
                );
            }
            Insn::LoadExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => {
                let va = self.emit_base(rn, pos);
                let bytes = 1i64 << size;
                let user = self.user();
                let hit_blk = self.b.create_block();
                self.b.append_block_param(hit_blk, I64);
                let miss_blk = self.b.create_block();
                self.b.set_cold_block(miss_blk);
                let merge_blk = self.b.create_block();
                self.b.append_block_param(merge_blk, I64);

                if size >= 1 {
                    let probe_blk = self.b.create_block();
                    let low = self.b.ins().band_imm_u(va, bytes - 1);
                    let aligned = self.b.ins().icmp_imm_s(IntCC::Equal, low, 0);
                    self.b.ins().brif(aligned, probe_blk, &[], miss_blk, &[]);
                    self.b.switch_to_block(probe_blk);
                }
                // Naturally aligned 1/2/4/8-byte accesses never cross a page boundary.
                self.emit_tlb_probe(va, 1, Access::Read, user, hit_blk, miss_blk);

                self.b.switch_to_block(hit_blk);
                let host = self.b.block_params(hit_blk)[0];
                let mem = MemFlagsData::trusted();
                let raw = match size {
                    0 => {
                        let v = self.b.ins().load(I8, mem, host, 0);
                        self.b.ins().uextend(I64, v)
                    }
                    1 => {
                        let v = self.b.ins().load(I16, mem, host, 0);
                        self.b.ins().uextend(I64, v)
                    }
                    2 => {
                        let v = self.b.ins().load(I32, mem, host, 0);
                        self.b.ins().uextend(I64, v)
                    }
                    _ => self.b.ins().load(I64, mem, host, 0),
                };
                self.b.ins().jump(merge_blk, &[raw.into()]);

                self.b.switch_to_block(miss_blk);
                let slot = self.out_slot();
                let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                let packed_v = self.b.ins().iconst(I64, size as i64);
                let status = self.emit_helper_call(
                    HelperSig::R5,
                    jit_ldxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, out_ptr],
                );
                let ok_slow = self.b.create_block();
                self.emit_fault_check(status, pos, ok_slow);
                self.b.switch_to_block(ok_slow);
                let slow_val = self.b.ins().stack_load(I64, I64, slot, 0);
                self.b.ins().jump(merge_blk, &[slow_val.into()]);

                self.b.switch_to_block(merge_blk);
                let val = self.b.block_params(merge_blk)[0];
                self.set_reg(rt, val);
            }
            Insn::LoadExclusive {
                size,
                pair,
                exclusive,
                rt,
                rt2,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let slot = self.out_slot();
                let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                let packed = (size as i64) | ((pair as i64) << 8) | ((exclusive as i64) << 16);
                let packed_v = self.b.ins().iconst(I64, packed);
                let status = self.emit_helper_call(
                    HelperSig::R5,
                    jit_ldxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, out_ptr],
                );
                let ok_blk = self.b.create_block();
                self.emit_fault_check(status, pos, ok_blk);
                self.b.switch_to_block(ok_blk);
                let v1 = self.b.ins().stack_load(I64, I64, slot, 0);
                self.set_reg(rt, v1);
                if pair {
                    let v2 = self.b.ins().stack_load(I64, I64, slot, 8);
                    self.set_reg(rt2, v2);
                }
            }
            Insn::StoreExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => {
                let va = self.emit_base(rn, pos);
                let v1 = self.get_reg(rt);
                let bytes = 1i64 << size;
                let user = self.user();
                let hit_blk = self.b.create_block();
                self.b.append_block_param(hit_blk, I64);
                let miss_blk = self.b.create_block();
                self.b.set_cold_block(miss_blk);
                let merge_blk = self.b.create_block();

                if size >= 1 {
                    let probe_blk = self.b.create_block();
                    let low = self.b.ins().band_imm_u(va, bytes - 1);
                    let aligned = self.b.ins().icmp_imm_s(IntCC::Equal, low, 0);
                    self.b.ins().brif(aligned, probe_blk, &[], miss_blk, &[]);
                    self.b.switch_to_block(probe_blk);
                }
                self.emit_tlb_probe(va, 1, Access::Write, user, hit_blk, miss_blk);

                self.b.switch_to_block(hit_blk);
                let host = self.b.block_params(hit_blk)[0];
                let mem = MemFlagsData::trusted();
                match size {
                    0 => {
                        let v = self.b.ins().ireduce(I8, v1);
                        self.b.ins().store(mem, v, host, 0);
                    }
                    1 => {
                        let v = self.b.ins().ireduce(I16, v1);
                        self.b.ins().store(mem, v, host, 0);
                    }
                    2 => {
                        let v = self.b.ins().ireduce(I32, v1);
                        self.b.ins().store(mem, v, host, 0);
                    }
                    _ => {
                        self.b.ins().store(mem, v1, host, 0);
                    }
                }
                // Preserve ARMv8 RCsc ordering between STLR and subsequent LDAR
                // unless an upcoming `DMB SY`/`DSB` in this same basic block
                // unconditionally absorbs the Store-Load fence before any load.
                let absorbed = fence_absorbed_ahead(insns, idx + 1, self.blk_end);
                if !absorbed {
                    self.emit_store_load_fence();
                }
                self.b.ins().jump(merge_blk, &[]);

                self.b.switch_to_block(miss_blk);
                let packed_v = self.b.ins().iconst(I64, size as i64);
                let zero = self.b.ins().iconst(I64, 0);
                let status = self.emit_helper_call(
                    HelperSig::R6,
                    jit_stxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, v1, zero],
                );
                self.emit_store_slow_epilogue(status, None, pos, merge_blk);

                self.b.switch_to_block(merge_blk);
                self.store_buf_clean = !absorbed;
            }
            Insn::StoreExclusive {
                size,
                pair,
                exclusive,
                rs,
                rt,
                rt2,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let v1 = self.get_reg(rt);
                let v2 = if pair {
                    self.get_reg(rt2)
                } else {
                    self.b.ins().iconst(I64, 0)
                };
                let packed = (size as i64) | ((pair as i64) << 8) | ((exclusive as i64) << 16);
                let packed_v = self.b.ins().iconst(I64, packed);
                let status = self.emit_helper_call(
                    HelperSig::R6,
                    jit_stxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, v1, v2],
                );
                let ok_blk = self.b.create_block();
                let non_ok_blk = self.b.create_block();
                self.b.set_cold_block(non_ok_blk);
                let zero = self.b.ins().iconst(I64, 0);
                let is_ok = self.b.ins().icmp(IntCC::Equal, status, zero);
                if exclusive {
                    self.b.append_block_param(ok_blk, I64);
                    self.b
                        .ins()
                        .brif(is_ok, ok_blk, &[zero.into()], non_ok_blk, &[]);
                } else {
                    self.b.ins().brif(is_ok, ok_blk, &[], non_ok_blk, &[]);
                }

                self.b.switch_to_block(non_ok_blk);
                let fault_pc = self.insn_pc(idx);
                let next_pc = self.insn_pc(idx + 1);
                let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
                let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
                let cont_code = self.b.ins().iconst(I64, EXIT_CONTINUE as i64);
                if exclusive {
                    let is_fail =
                        self.b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, status, STATUS_EXCL_FAIL as i64);
                    let one = self.b.ins().iconst(I64, 1);
                    let fault_or_smc = self.b.create_block();
                    self.b.set_cold_block(fault_or_smc);
                    self.b
                        .ins()
                        .brif(is_fail, ok_blk, &[one.into()], fault_or_smc, &[]);
                    self.b.switch_to_block(fault_or_smc);
                    self.materialize_pending_into_nzcv();
                    let is_smc = self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
                    let smc_blk = self.b.create_block();
                    self.b.set_cold_block(smc_blk);
                    self.b.ins().brif(
                        is_smc,
                        smc_blk,
                        &[],
                        self.exit_blk,
                        &[fault_pc.into(), extra.into(), fault_code.into()],
                    );
                    self.b.switch_to_block(smc_blk);
                    self.set_reg(rs, zero);
                    self.b.ins().jump(
                        self.exit_blk,
                        &[next_pc.into(), extra.into(), cont_code.into()],
                    );
                } else {
                    self.materialize_pending_into_nzcv();
                    let is_smc = self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
                    let pc = self.b.ins().select(is_smc, next_pc, fault_pc);
                    let code = self.b.ins().select(is_smc, cont_code, fault_code);
                    self.b
                        .ins()
                        .jump(self.exit_blk, &[pc.into(), extra.into(), code.into()]);
                }

                self.b.switch_to_block(ok_blk);
                if exclusive {
                    let rs_val = self.b.block_params(ok_blk)[0];
                    self.set_reg(rs, rs_val);
                }
            }
            Insn::Cas {
                size,
                pair,
                rs,
                rt,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let exp0 = self.get_reg(rs);
                let new0 = self.get_reg(rt);
                if !pair && !self.shadow {
                    let bytes = 1i64 << size;
                    let user = self.user();
                    let hit_blk = self.b.create_block();
                    self.b.append_block_param(hit_blk, I64);
                    let miss_blk = self.b.create_block();
                    self.b.set_cold_block(miss_blk);
                    let merge_blk = self.b.create_block();

                    if size >= 1 {
                        let probe_blk = self.b.create_block();
                        let low = self.b.ins().band_imm_u(va, bytes - 1);
                        let aligned = self.b.ins().icmp_imm_s(IntCC::Equal, low, 0);
                        self.b.ins().brif(aligned, probe_blk, &[], miss_blk, &[]);
                        self.b.switch_to_block(probe_blk);
                    }
                    self.emit_tlb_probe(va, 1, Access::Write, user, hit_blk, miss_blk);

                    self.b.switch_to_block(hit_blk);
                    let host = self.b.block_params(hit_blk)[0];
                    let mem = MemFlagsData::trusted();
                    let lse_slot = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_LSE_SLOT);
                    let has_slot = self.b.ins().icmp_imm_s(IntCC::NotEqual, lse_slot, 0);
                    let enter_blk = self.b.create_block();
                    let check_blk = self.b.create_block();
                    self.b.ins().brif(has_slot, enter_blk, &[], check_blk, &[]);

                    self.b.switch_to_block(enter_blk);
                    let wild = self.b.ins().iconst(I64, -1);
                    let _ = self
                        .b
                        .ins()
                        .atomic_rmw(I64, mem, AtomicRmwOp::Xchg, lse_slot, wild);
                    self.b.ins().jump(check_blk, &[]);

                    self.b.switch_to_block(check_blk);
                    let excl_ptr = self
                        .b
                        .ins()
                        .load(I64, mem, self.cpu_ptr, OFF_EXCL_ACTIVE_PTR);
                    let excl_active = self.b.ins().load(I64, mem, excl_ptr, 0);
                    let no_excl = self.b.ins().icmp_imm_s(IntCC::Equal, excl_active, 0);
                    let fast_blk = self.b.create_block();
                    let clear_miss_blk = self.b.create_block();
                    self.b.set_cold_block(clear_miss_blk);
                    self.b
                        .ins()
                        .brif(no_excl, fast_blk, &[], clear_miss_blk, &[]);

                    self.b.switch_to_block(clear_miss_blk);
                    let clear_store_blk = self.b.create_block();
                    self.b.set_cold_block(clear_store_blk);
                    self.b
                        .ins()
                        .brif(has_slot, clear_store_blk, &[], miss_blk, &[]);
                    self.b.switch_to_block(clear_store_blk);
                    let zero64 = self.b.ins().iconst(I64, 0);
                    self.b.ins().store(mem, zero64, lse_slot, 0);
                    self.b.ins().jump(miss_blk, &[]);

                    self.b.switch_to_block(fast_blk);
                    let old_val = match size {
                        0 => {
                            let e = self.b.ins().ireduce(I8, exp0);
                            let n = self.b.ins().ireduce(I8, new0);
                            let o = self.b.ins().atomic_cas(mem, host, e, n);
                            self.b.ins().uextend(I64, o)
                        }
                        1 => {
                            let e = self.b.ins().ireduce(I16, exp0);
                            let n = self.b.ins().ireduce(I16, new0);
                            let o = self.b.ins().atomic_cas(mem, host, e, n);
                            self.b.ins().uextend(I64, o)
                        }
                        2 => {
                            let e = self.b.ins().ireduce(I32, exp0);
                            let n = self.b.ins().ireduce(I32, new0);
                            let o = self.b.ins().atomic_cas(mem, host, e, n);
                            self.b.ins().uextend(I64, o)
                        }
                        _ => self.b.ins().atomic_cas(mem, host, exp0, new0),
                    };
                    let exit_slot_blk = self.b.create_block();
                    let fast_done_blk = self.b.create_block();
                    self.b
                        .ins()
                        .brif(has_slot, exit_slot_blk, &[], fast_done_blk, &[]);
                    self.b.switch_to_block(exit_slot_blk);
                    let zero64 = self.b.ins().iconst(I64, 0);
                    self.b.ins().store(mem, zero64, lse_slot, 0);
                    self.b.ins().jump(fast_done_blk, &[]);

                    self.b.switch_to_block(fast_done_blk);
                    self.set_reg(rs, old_val);
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(miss_blk);
                    let slot = self.out_slot();
                    self.b.ins().stack_store(I64, exp0, slot, 0);
                    self.b.ins().stack_store(I64, new0, slot, 16);
                    let exp_ptr = self.b.ins().stack_addr(I64, slot, 0);
                    let new_ptr = self.b.ins().stack_addr(I64, slot, 16);
                    let packed_v = self.b.ins().iconst(I64, size as i64);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_cas as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va, packed_v, exp_ptr, new_ptr],
                    );
                    self.emit_status_with_commit(status, pos, |this| {
                        let old0 = this.b.ins().stack_load(I64, I64, slot, 0);
                        this.set_reg(rs, old0);
                    });
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(merge_blk);
                } else {
                    let slot = self.out_slot();
                    self.b.ins().stack_store(I64, exp0, slot, 0);
                    self.b.ins().stack_store(I64, new0, slot, 16);
                    if pair {
                        let exp1 = self.get_reg(rs + 1);
                        let new1 = self.get_reg(rt + 1);
                        self.b.ins().stack_store(I64, exp1, slot, 8);
                        self.b.ins().stack_store(I64, new1, slot, 24);
                    }
                    let exp_ptr = self.b.ins().stack_addr(I64, slot, 0);
                    let new_ptr = self.b.ins().stack_addr(I64, slot, 16);
                    let packed = (size as i64) | ((pair as i64) << 8);
                    let packed_v = self.b.ins().iconst(I64, packed);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_cas as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va, packed_v, exp_ptr, new_ptr],
                    );
                    self.emit_status_with_commit(status, pos, |this| {
                        let old0 = this.b.ins().stack_load(I64, I64, slot, 0);
                        this.set_reg(rs, old0);
                        if pair {
                            let old1 = this.b.ins().stack_load(I64, I64, slot, 8);
                            this.set_reg(rs + 1, old1);
                        }
                    });
                }
            }
            Insn::Atomic {
                size,
                op,
                rs,
                rt,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let operand = self.get_reg(rs);
                let rmw_op = match op {
                    AtomicOp::Add => Some(AtomicRmwOp::Add),
                    AtomicOp::Clr => Some(AtomicRmwOp::And),
                    AtomicOp::Eor => Some(AtomicRmwOp::Xor),
                    AtomicOp::Set => Some(AtomicRmwOp::Or),
                    AtomicOp::Swp => Some(AtomicRmwOp::Xchg),
                    _ => None,
                };
                if let Some(rmw_op) = rmw_op
                    && !self.shadow
                {
                    let bytes = 1i64 << size;
                    let user = self.user();
                    let hit_blk = self.b.create_block();
                    self.b.append_block_param(hit_blk, I64);
                    let miss_blk = self.b.create_block();
                    self.b.set_cold_block(miss_blk);
                    let merge_blk = self.b.create_block();

                    if size >= 1 {
                        let probe_blk = self.b.create_block();
                        let low = self.b.ins().band_imm_u(va, bytes - 1);
                        let aligned = self.b.ins().icmp_imm_s(IntCC::Equal, low, 0);
                        self.b.ins().brif(aligned, probe_blk, &[], miss_blk, &[]);
                        self.b.switch_to_block(probe_blk);
                    }
                    self.emit_tlb_probe(va, 1, Access::Write, user, hit_blk, miss_blk);

                    self.b.switch_to_block(hit_blk);
                    let host = self.b.block_params(hit_blk)[0];
                    let mem = MemFlagsData::trusted();
                    let lse_slot = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_LSE_SLOT);
                    let has_slot = self.b.ins().icmp_imm_s(IntCC::NotEqual, lse_slot, 0);
                    let enter_blk = self.b.create_block();
                    let check_blk = self.b.create_block();
                    self.b.ins().brif(has_slot, enter_blk, &[], check_blk, &[]);

                    self.b.switch_to_block(enter_blk);
                    let wild = self.b.ins().iconst(I64, -1);
                    let _ = self
                        .b
                        .ins()
                        .atomic_rmw(I64, mem, AtomicRmwOp::Xchg, lse_slot, wild);
                    self.b.ins().jump(check_blk, &[]);

                    self.b.switch_to_block(check_blk);
                    let excl_ptr = self
                        .b
                        .ins()
                        .load(I64, mem, self.cpu_ptr, OFF_EXCL_ACTIVE_PTR);
                    let excl_active = self.b.ins().load(I64, mem, excl_ptr, 0);
                    let no_excl = self.b.ins().icmp_imm_s(IntCC::Equal, excl_active, 0);
                    let fast_blk = self.b.create_block();
                    let clear_miss_blk = self.b.create_block();
                    self.b.set_cold_block(clear_miss_blk);
                    self.b
                        .ins()
                        .brif(no_excl, fast_blk, &[], clear_miss_blk, &[]);

                    self.b.switch_to_block(clear_miss_blk);
                    let clear_store_blk = self.b.create_block();
                    self.b.set_cold_block(clear_store_blk);
                    self.b
                        .ins()
                        .brif(has_slot, clear_store_blk, &[], miss_blk, &[]);
                    self.b.switch_to_block(clear_store_blk);
                    let zero64 = self.b.ins().iconst(I64, 0);
                    self.b.ins().store(mem, zero64, lse_slot, 0);
                    self.b.ins().jump(miss_blk, &[]);

                    self.b.switch_to_block(fast_blk);
                    let eff = if matches!(op, AtomicOp::Clr) {
                        self.b.ins().bnot(operand)
                    } else {
                        operand
                    };
                    let old_opt = match size {
                        0 => {
                            let v = self.b.ins().ireduce(I8, eff);
                            let o = self.b.ins().atomic_rmw(I8, mem, rmw_op, host, v);
                            (rt < 31).then(|| self.b.ins().uextend(I64, o))
                        }
                        1 => {
                            let v = self.b.ins().ireduce(I16, eff);
                            let o = self.b.ins().atomic_rmw(I16, mem, rmw_op, host, v);
                            (rt < 31).then(|| self.b.ins().uextend(I64, o))
                        }
                        2 => {
                            let v = self.b.ins().ireduce(I32, eff);
                            let o = self.b.ins().atomic_rmw(I32, mem, rmw_op, host, v);
                            (rt < 31).then(|| self.b.ins().uextend(I64, o))
                        }
                        _ => {
                            let o = self.b.ins().atomic_rmw(I64, mem, rmw_op, host, eff);
                            (rt < 31).then_some(o)
                        }
                    };
                    let exit_slot_blk = self.b.create_block();
                    let fast_done_blk = self.b.create_block();
                    self.b
                        .ins()
                        .brif(has_slot, exit_slot_blk, &[], fast_done_blk, &[]);
                    self.b.switch_to_block(exit_slot_blk);
                    let zero64 = self.b.ins().iconst(I64, 0);
                    self.b.ins().store(mem, zero64, lse_slot, 0);
                    self.b.ins().jump(fast_done_blk, &[]);

                    self.b.switch_to_block(fast_done_blk);
                    if let Some(old_val) = old_opt {
                        self.set_reg(rt, old_val);
                    }
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(miss_blk);
                    let slot = self.out_slot();
                    let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                    let op_code: i64 = match op {
                        AtomicOp::Add => 0,
                        AtomicOp::Clr => 1,
                        AtomicOp::Eor => 2,
                        AtomicOp::Set => 3,
                        AtomicOp::Swp => 8,
                        _ => unreachable!(),
                    };
                    let packed = (size as i64) | (op_code << 8);
                    let packed_v = self.b.ins().iconst(I64, packed);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_atomic_rmw as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va, packed_v, operand, out_ptr],
                    );
                    self.emit_status_with_commit(status, pos, |this| {
                        let old = this.b.ins().stack_load(I64, I64, slot, 0);
                        this.set_reg(rt, old);
                    });
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(merge_blk);
                } else {
                    let slot = self.out_slot();
                    let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                    let op_code: i64 = match op {
                        AtomicOp::Add => 0,
                        AtomicOp::Clr => 1,
                        AtomicOp::Eor => 2,
                        AtomicOp::Set => 3,
                        AtomicOp::Smax => 4,
                        AtomicOp::Smin => 5,
                        AtomicOp::Umax => 6,
                        AtomicOp::Umin => 7,
                        AtomicOp::Swp => 8,
                    };
                    let packed = (size as i64) | (op_code << 8);
                    let packed_v = self.b.ins().iconst(I64, packed);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_atomic_rmw as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va, packed_v, operand, out_ptr],
                    );
                    self.emit_status_with_commit(status, pos, |this| {
                        let old = this.b.ins().stack_load(I64, I64, slot, 0);
                        this.set_reg(rt, old);
                    });
                }
            }
            Insn::Crypto { op, rd, rn, rm } => {
                self.flush_vec(rd);
                if rn != rd {
                    self.flush_vec(rn);
                }
                let vd = self
                    .b
                    .ins()
                    .iadd_imm_s(self.cpu_ptr, (OFF_V0 + (rd as i32) * 16) as i64);
                let vn = self
                    .b
                    .ins()
                    .iadd_imm_s(self.cpu_ptr, (OFF_V0 + (rn as i32) * 16) as i64);
                match crypto::resolve_stub(op) {
                    crypto::CryptoStub::Ternary(f) => {
                        if rm != rd && rm != rn {
                            self.flush_vec(rm);
                        }
                        let vm = self
                            .b
                            .ins()
                            .iadd_imm_s(self.cpu_ptr, (OFF_V0 + (rm as i32) * 16) as i64);
                        self.emit_helper_void(
                            HelperSig::V3,
                            f as *const () as usize,
                            &[vd, vn, vm],
                        );
                    }
                    crypto::CryptoStub::Unary(f) => {
                        self.emit_helper_void(HelperSig::V2, f as *const () as usize, &[vd, vn]);
                    }
                }
                self.reload_vec(rd);
            }
            Insn::FpMoveGeneral {
                to_general,
                size,
                high,
                rd,
                rn,
            } => {
                self.lift_fp_move_general(to_general, size, high, rd, rn);
            }
            Insn::FpImm { double, rd, imm8 } => {
                self.lift_fp_imm(double, rd, imm8);
            }
            Insn::FpUnary { double, op, rd, rn } => {
                if op == FpUnary::Sqrt {
                    self.lift_fp_sqrt(double, rd, rn);
                } else {
                    self.lift_fp_unary_bitexact(double, op, rd, rn);
                }
            }
            Insn::FpBinary {
                double,
                op,
                rd,
                rn,
                rm,
            } => {
                self.lift_fp_binary(double, op, rd, rn, rm);
            }
            Insn::FpMulAdd {
                double,
                neg_product,
                neg_addend,
                rd,
                rn,
                rm,
                ra,
            } => {
                self.lift_fp_fma(double, neg_product, neg_addend, rd, rn, rm, ra);
            }
            Insn::FpCompare {
                double,
                signaling,
                zero,
                rn,
                rm,
            } => {
                self.lift_fp_cmp(double, signaling, zero, rn, rm);
            }
            Insn::FpConvert { from, to, rd, rn } => {
                self.lift_fp_convert(from, to, rd, rn);
            }
            Insn::IntToFp {
                wide,
                double,
                signed,
                rd,
                rn,
                ..
            } => {
                self.lift_int_to_fp(wide, double, signed, rd, rn);
            }
            Insn::FpToInt {
                wide,
                double,
                signed,
                rd,
                rn,
                ..
            } => {
                self.lift_fp_to_int(wide, double, signed, rd, rn);
            }
            Insn::FpCondSelect {
                double,
                rd,
                rn,
                rm,
                cond,
            } => {
                self.lift_fp_csel(double, rd, rn, rm, cond);
            }
            Insn::Simd(word) => {
                let op = simd_lift::decode_lifted(word)
                    .expect("non-lifted SIMD instruction reached lifter");
                self.lift_simd(op, pos);
            }
            Insn::Hint(1 | 2) => {
                self.emit_sync_epochs(idx, pos, false, false);
            }
            Insn::Hint(_) | Insn::Prefetch => (),
            _ => unreachable!("non-lifted instruction reached lifter"),
        }
        false
    }
}

/// Maximum consecutive same-base memory instructions fused under one TLB probe.
const MAX_MEM_RUN: usize = 8;

#[derive(Clone, Copy)]
enum MemRunOp {
    Load {
        size: u8,
        data: Data,
        rt: u8,
    },
    LoadPair {
        size: u8,
        data: Data,
        rt: u8,
        rt2: u8,
    },
    Store {
        size: u8,
        vector: bool,
        rt: u8,
    },
    StorePair {
        size: u8,
        vector: bool,
        rt: u8,
        rt2: u8,
    },
}

#[derive(Clone, Copy)]
struct MemRunItem {
    op: MemRunOp,
    /// Byte offset relative to `eff_base` (post-`Pre` base if `pre_off.is_some()`).
    off: i64,
}

struct MemRun {
    is_write: bool,
    rn: u8,
    pre_off: Option<i64>,
    post_off: Option<i64>,
    min_off: i64,
    span: i64,
    items: [MemRunItem; MAX_MEM_RUN],
    len: usize,
}

/// Decodes an immediate-offset `Load`/`LoadPair`/`Store`/`StorePair` eligible
/// for memory-run TLB fusion into `(is_write, rn, index, offset, width, op)`.
#[inline]
fn decode_mem_run_insn(insn: Insn) -> Option<(bool, u8, Index, i64, i64, MemRunOp)> {
    match insn {
        Insn::Load {
            size,
            data,
            rt,
            rn,
            address: Address::Immediate { offset, index },
            unprivileged: false,
        } => Some((
            false,
            rn,
            index,
            offset as i64,
            1i64 << size,
            MemRunOp::Load { size, data, rt },
        )),
        Insn::LoadPair {
            size,
            data,
            rt,
            rt2,
            rn,
            offset,
            index,
        } => Some((
            false,
            rn,
            index,
            offset as i64,
            2i64 << size,
            MemRunOp::LoadPair {
                size,
                data,
                rt,
                rt2,
            },
        )),
        Insn::Store {
            size,
            vector,
            rt,
            rn,
            address: Address::Immediate { offset, index },
            unprivileged: false,
        } => Some((
            true,
            rn,
            index,
            offset as i64,
            1i64 << size,
            MemRunOp::Store { size, vector, rt },
        )),
        Insn::StorePair {
            size,
            vector,
            rt,
            rt2,
            rn,
            offset,
            index,
        } => Some((
            true,
            rn,
            index,
            offset as i64,
            2i64 << size,
            MemRunOp::StorePair {
                size,
                vector,
                rt,
                rt2,
            },
        )),
        _ => None,
    }
}

#[inline]
fn mem_op_touches_scalar_reg(op: MemRunOp, reg: u8) -> bool {
    if reg >= 31 {
        return false;
    }
    match op {
        MemRunOp::Load { data, rt, .. } => data != Data::Vector && rt == reg,
        MemRunOp::LoadPair { data, rt, rt2, .. } => {
            data != Data::Vector && (rt == reg || rt2 == reg)
        }
        MemRunOp::Store { vector, rt, .. } => !vector && rt == reg,
        MemRunOp::StorePair {
            vector, rt, rt2, ..
        } => !vector && (rt == reg || rt2 == reg),
    }
}

/// Detects a run of 2..=`MAX_MEM_RUN` consecutive same-base, same-direction
/// memory accesses within `[idx .. blk_end)` whose combined byte span fits on
/// a single 4 KiB page (`span <= 4096`), amortizing software TLB probes across
/// stack prologues/epilogues and struct copies while preserving exact fault,
/// writeback, SP-alignment, and MMIO semantics on the cold miss path.
fn detect_mem_run(insns: &[Insn; 1024], idx: usize, blk_end: usize, flags: u8) -> Option<MemRun> {
    if idx + 1 >= blk_end {
        return None;
    }
    let (is_write, rn, idx0, off0, w0, op0) = decode_mem_run_insn(insns[idx])?;
    let (pre_off, item0_off) = match idx0 {
        Index::Offset => (None, off0),
        Index::Pre => {
            // Preserve SP 16-byte alignment across subsequent accesses when SP alignment is active.
            if rn == 31 && (flags & FLAG_SP_ALIGN) != 0 && (off0 & 15) != 0 {
                return None;
            }
            // Avoid aliasing a pre-indexed non-SP base register with the stored value itself.
            if is_write && mem_op_touches_scalar_reg(op0, rn) {
                return None;
            }
            (Some(off0), 0)
        }
        Index::Post => return None,
    };
    // A load overwriting the base register terminates the run immediately (len == 1).
    if !is_write && mem_op_touches_scalar_reg(op0, rn) {
        return None;
    }

    let mut items = [MemRunItem {
        op: op0,
        off: item0_off,
    }; MAX_MEM_RUN];
    let mut len = 1usize;
    let mut min_off = item0_off;
    let mut max_end = item0_off + w0 - 1;
    let mut post_off = None;

    let max_k = (blk_end - idx).min(MAX_MEM_RUN);
    for k in 1..max_k {
        let Some((wk, rnk, idxk, offk, widthk, opk)) = decode_mem_run_insn(insns[idx + k]) else {
            break;
        };
        if wk != is_write || rnk != rn {
            break;
        }
        let (item_off, is_post) = match idxk {
            Index::Offset => (offk, false),
            Index::Post => (0, true),
            Index::Pre => break,
        };
        if is_write && pre_off.is_some() && mem_op_touches_scalar_reg(opk, rn) {
            break;
        }
        let new_min = min_off.min(item_off);
        let new_max_end = max_end.max(item_off + widthk - 1);
        if new_max_end - new_min + 1 > 4096 {
            break;
        }
        items[len] = MemRunItem {
            op: opk,
            off: item_off,
        };
        len += 1;
        min_off = new_min;
        max_end = new_max_end;
        if is_post {
            post_off = Some(offk);
            break;
        }
        if !is_write && mem_op_touches_scalar_reg(opk, rn) {
            break;
        }
    }

    if len < 2 {
        return None;
    }
    Some(MemRun {
        is_write,
        rn,
        pre_off,
        post_off,
        min_off,
        span: max_end - min_off + 1,
        items,
        len,
    })
}

/// Recognizes adjacent canonical ARMv8 AES round pairs inside the same basic
/// block: `AESE Vd, Vn; AESMC Vd, Vd` (`Some((true, rd, rn))`) and
/// `AESD Vd, Vn; AESIMC Vd, Vd` (`Some((false, rd, rn))`).
#[inline]
fn fused_aes_pair(first: Insn, second: Insn) -> Option<(bool, u8, u8)> {
    match (first, second) {
        (
            Insn::Crypto {
                op: CryptoOp::Aese,
                rd,
                rn,
                ..
            },
            Insn::Crypto {
                op: CryptoOp::Aesmc,
                rd: rd2,
                rn: rn2,
                ..
            },
        ) if rd2 == rd && rn2 == rd => Some((true, rd, rn)),
        (
            Insn::Crypto {
                op: CryptoOp::Aesd,
                rd,
                rn,
                ..
            },
            Insn::Crypto {
                op: CryptoOp::Aesimc,
                rd: rd2,
                rn: rn2,
                ..
            },
        ) if rd2 == rd && rn2 == rd => Some((false, rd, rn)),
        _ => None,
    }
}

impl Compiler {
    pub(in crate::cpu) fn shadow() -> Self {
        Self {
            shadow: true,
            ..Self::default()
        }
    }

    /// Compiles an intra-page multi-block region starting at `start_idx` into
    /// native x86-64 machine code matching the [`super::JitFn`] ABI.
    /// Borrows Cranelift's internal code buffer directly (zero intermediate copy).
    /// Returns `None` if `insns[start_idx]` is not lifted or compilation fails.
    pub fn compile_region(
        &mut self,
        insns: &[Insn; 1024],
        start_idx: usize,
        flags: u8,
        link_tramp: usize,
        enter_t1_tramp: usize,
    ) -> Option<&[u8]> {
        let region = discover_region(insns, start_idx, flags)?;

        // Scan registers read and written across the entire discovered region.
        let mut read = RegMask::EMPTY;
        let mut written = RegMask::EMPTY;
        for blk in region.as_slice() {
            for &insn in &insns[blk.start..blk.end] {
                scan_regs(insn, &mut read, &mut written);
            }
        }
        let used_gpr = read.gpr | written.gpr;
        let used_vec = read.vec | written.vec;
        let used_sp = read.sp || written.sp;
        let used_nzcv = read.nzcv || written.nzcv;

        let isa = host_isa();
        self.ctx.clear();
        let helper_cc = isa.default_call_conv();
        // Use Cranelift's `Tail` calling convention (ABI-identical to SysV AMD64
        // for 2 register args `(cpu_ptr, board_ptr) -> u64`) so epilogues can
        // tail-call directly into the next `JitL1`-cached block via `JMP reg`.
        self.ctx.func.signature.call_conv = CallConv::Tail;
        self.ctx.func.signature.params.push(AbiParam::new(I64)); // cpu_ptr
        self.ctx.func.signature.params.push(AbiParam::new(I64)); // board_ptr
        self.ctx.func.signature.returns.push(AbiParam::new(I64));

        let mut tail_sig = Signature::new(CallConv::Tail);
        tail_sig.params.push(AbiParam::new(I64));
        tail_sig.params.push(AbiParam::new(I64));
        tail_sig.returns.push(AbiParam::new(I64));
        let sig_tail = self.ctx.func.import_signature(tail_sig);

        let mut tail3_sig = Signature::new(CallConv::Tail);
        tail3_sig.params.push(AbiParam::new(I64));
        tail3_sig.params.push(AbiParam::new(I64));
        tail3_sig.params.push(AbiParam::new(I64));
        tail3_sig.returns.push(AbiParam::new(I64));
        let sig_tail3 = self.ctx.func.import_signature(tail3_sig);

        let n_direct_exits: usize;
        let n_rsb_slots: usize;
        {
            let mut b = FunctionBuilder::new(&mut self.ctx.func, &mut self.fbc);
            let prologue = b.create_block();
            b.append_block_params_for_function_params(prologue);
            b.switch_to_block(prologue);

            let cpu_ptr = b.block_params(prologue)[0];
            let board_ptr = b.block_params(prologue)[1];
            let mem = MemFlagsData::trusted();
            let entry_pc = b.ins().load(I64, mem, cpu_ptr, OFF_PC);

            let mut gpr_vars = [None; 31];
            let mut mask = used_gpr;
            while mask != 0 {
                let r = mask.trailing_zeros() as usize;
                let var = b.declare_var(I64);
                let val = b.ins().load(I64, mem, cpu_ptr, OFF_X0 + (r as i32) * 8);
                b.def_var(var, val);
                gpr_vars[r] = Some(var);
                mask &= mask - 1;
            }
            let mut v_vars = [None; 32];
            let mut vmask = used_vec;
            while vmask != 0 {
                let r = vmask.trailing_zeros() as usize;
                let var = b.declare_var(I8X16);
                let val = b.ins().load(I8X16, mem, cpu_ptr, OFF_V0 + (r as i32) * 16);
                b.def_var(var, val);
                v_vars[r] = Some(var);
                vmask &= vmask - 1;
            }
            let sp_var = used_sp.then(|| {
                let var = b.declare_var(I64);
                let val = b.ins().load(I64, mem, cpu_ptr, OFF_SP);
                b.def_var(var, val);
                var
            });
            let nzcv_var = used_nzcv.then(|| {
                let var = b.declare_var(I32);
                let raw = b.ins().load(I8, mem, cpu_ptr, OFF_NZCV);
                let val = b.ins().uextend(I32, raw);
                b.def_var(var, val);
                var
            });

            let countdown_var = b.declare_var(I32);
            let cd_init = b.ins().load(I32, mem, cpu_ptr, OFF_COUNTDOWN);
            b.def_var(countdown_var, cd_init);

            let (mut has_rd, mut has_wr, mut has_fp_no_ixc, mut has_fp_ixc) =
                (false, false, false, false);
            let check_user_tlb = flags & FLAG_USER != 0;
            let check_fp = flags & FLAG_FP_ENABLED != 0;
            if check_user_tlb || check_fp {
                for blk in region.as_slice() {
                    for &insn in &insns[blk.start..blk.end] {
                        if check_user_tlb {
                            match insn {
                                Insn::Load { .. } | Insn::LoadPair { .. } => has_rd = true,
                                Insn::Store { .. } | Insn::StorePair { .. } => has_wr = true,
                                Insn::Simd(w) if w & 0xbe00_0000 == 0x0c00_0000 => {
                                    if (w >> 22) & 1 != 0 {
                                        has_rd = true;
                                    } else {
                                        has_wr = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if check_fp {
                            match insn {
                                Insn::FpCompare { .. } => has_fp_no_ixc = true,
                                Insn::FpConvert { from, to, .. } if from != 3 && to == 3 => {
                                    has_fp_no_ixc = true;
                                }
                                Insn::FpUnary {
                                    op: FpUnary::Sqrt, ..
                                }
                                | Insn::FpBinary { .. }
                                | Insn::FpMulAdd { .. }
                                | Insn::FpConvert { .. }
                                | Insn::FpToInt { .. } => has_fp_ixc = true,
                                // 32-bit int -> f64 is always exact and never queries fp_ctx_ok.
                                Insn::IntToFp { wide, double, .. } if wide || !double => {
                                    has_fp_ixc = true;
                                }
                                Insn::Simd(w) if simd_lift::uses_fp_ctx(w) => has_fp_ixc = true,
                                _ => {}
                            }
                        }
                    }
                }
            }
            let user_tlb_mask =
                (has_rd || has_wr).then(|| b.ins().load(I64, mem, cpu_ptr, OFF_TLB_MASKS));
            let user_tlb_rd =
                has_rd.then(|| b.ins().load(I64, mem, cpu_ptr, OFF_TLB_TABLES + 3 * 8));
            let user_tlb_wr =
                has_wr.then(|| b.ins().load(I64, mem, cpu_ptr, OFF_TLB_TABLES + 4 * 8));
            let fpcr_ok_tmp = (has_fp_no_ixc || has_fp_ixc).then(|| {
                let fpcr = b.ins().load(I32, mem, cpu_ptr, OFF_FPCR);
                b.ins().icmp_imm_s(IntCC::Equal, fpcr, 0)
            });
            let fpcr_ok_var = has_fp_no_ixc.then(|| {
                let var = b.declare_var(I8);
                b.def_var(var, fpcr_ok_tmp.unwrap());
                var
            });
            let fp_ctx_ixc_var = has_fp_ixc.then(|| {
                let fpsr = b.ins().load(I32, mem, cpu_ptr, OFF_FPSR);
                let ixc = b.ins().band_imm_u(fpsr, super::super::fp::IXC as i64);
                let ixc_ok = b.ins().icmp_imm_s(IntCC::NotEqual, ixc, 0);
                let ctx_ixc = b.ins().band(fpcr_ok_tmp.unwrap(), ixc_ok);
                let var = b.declare_var(I8);
                b.def_var(var, ctx_ixc);
                var
            });

            // Create a single shared exit epilogue block `(next_pc, extra_retired, code)`
            // so register and counter flushes are emitted once per region.
            let exit_blk = b.create_block();
            b.append_block_param(exit_blk, I64);
            b.append_block_param(exit_blk, I64);
            b.append_block_param(exit_blk, I64);

            // Create a Cranelift block for each discovered guest basic block.
            let mut entries = [(0usize, exit_blk, NzcvKill::Live); MAX_BLOCKS];
            let mut has_except_fault = false;
            for (i, blk) in region.as_slice().iter().enumerate() {
                let kill = classify_nzcv_kill(insns, *blk);
                if kill == NzcvKill::ExceptFault {
                    has_except_fault = true;
                }
                entries[i] = (blk.start, b.create_block(), kill);
            }
            let lazy_nzcv = (!self.shadow && has_except_fault && written.nzcv).then(|| {
                let tv = b.declare_var(I8);
                let av = b.declare_var(I64);
                let bv = b.declare_var(I64);
                let z8 = b.ins().iconst(I8, 0);
                let z64 = b.ins().iconst(I64, 0);
                b.def_var(tv, z8);
                b.def_var(av, z64);
                b.def_var(bv, z64);
                (tv, av, bv)
            });
            let clif_blocks = RegionBlocks {
                entries,
                len: region.len,
            };
            b.ins().jump(clif_blocks.get(start_idx).unwrap().0, &[]);

            let mut env = LiftEnv {
                b,
                cpu_ptr,
                board_ptr,
                entry_pc,
                start_idx,
                flags,
                gpr_vars,
                v_vars,
                sp_var,
                sp_aligned_known: false,
                store_buf_clean: false,
                blk_end: 0,
                nzcv_var,
                lazy_nzcv,
                pending_flags: PendingFlags::None,
                countdown_var,
                written,
                out_slot: None,
                user_tlb_mask,
                user_tlb_rd,
                user_tlb_wr,
                fpcr_ok_var,
                fp_ctx_ixc_var,
                exit_blk,
                sig_tail,
                helper_cc,
                sigs: [None; 9],
                pa_sigs: [None; 7],
                direct_exits: [(0, None); MAX_DIRECT_EXITS],
                n_direct_exits: 0,
                n_rsb_slots: 0,
                has_ret: false,
                shadow: self.shadow,
                needs_host: false,
                enable_linking: link_tramp != 0,
                _marker: std::marker::PhantomData,
            };

            for (i, blk) in region.as_slice().iter().enumerate() {
                env.b.switch_to_block(clif_blocks.entries[i].1);
                env.pending_flags = PendingFlags::None;
                env.sp_aligned_known = false;
                env.store_buf_clean = false;
                env.blk_end = blk.end;
                let block_insns = (blk.end - blk.start) as i64;
                let mut terminated = false;
                let mut idx = blk.start;
                while idx < blk.end {
                    // Fuse canonical ARMv8 AES round pairs (`aese; aesmc` -> single `aesenc`,
                    // `aesd; aesimc` -> single `aesdec`) into one hand-coded x86-64 asm call.
                    if idx + 1 < blk.end
                        && let Some((encrypt, rd, rn)) = fused_aes_pair(insns[idx], insns[idx + 1])
                    {
                        env.flush_vec(rd);
                        if rn != rd {
                            env.flush_vec(rn);
                        }
                        let vd = env
                            .b
                            .ins()
                            .iadd_imm_s(env.cpu_ptr, (OFF_V0 + (rd as i32) * 16) as i64);
                        let vn = env
                            .b
                            .ins()
                            .iadd_imm_s(env.cpu_ptr, (OFF_V0 + (rn as i32) * 16) as i64);
                        let stub = crypto::fused_aes_stub(encrypt) as *const () as usize;
                        env.emit_helper_void(HelperSig::V2, stub, &[vd, vn]);
                        env.reload_vec(rd);
                        idx += 2;
                        continue;
                    }
                    if let Some(fused) = detect_const_or_adr_fusion(insns, idx, blk.end) {
                        match fused {
                            ConstAdrFusion::MoveConst { rd, val, consumed } => {
                                let res = env.b.ins().iconst(I64, val as i64);
                                env.set_reg(rd, res);
                                idx += consumed;
                            }
                            ConstAdrFusion::AdrAdd { rd, page, add } => {
                                let res = if page {
                                    let page_mask = env.b.ins().iconst(I64, !4095i64);
                                    let base_page = env.b.ins().band(env.entry_pc, page_mask);
                                    if add == 0 {
                                        base_page
                                    } else {
                                        let c = env.b.ins().iconst(I64, add);
                                        env.b.ins().iadd(base_page, c)
                                    }
                                } else {
                                    let delta = ((idx as i64) - (env.start_idx as i64)) * 4 + add;
                                    if delta == 0 {
                                        env.entry_pc
                                    } else {
                                        let c = env.b.ins().iconst(I64, delta);
                                        env.b.ins().iadd(env.entry_pc, c)
                                    }
                                };
                                env.set_reg(rd, res);
                                idx += 2;
                            }
                        }
                        continue;
                    }
                    let pos = InsnPos {
                        idx,
                        retired_before: (idx - blk.start) as i64,
                    };
                    if let Some(run) = detect_mem_run(insns, idx, blk.end, flags) {
                        env.emit_mem_run(&run, pos);
                        if run.is_write {
                            env.store_buf_clean = false;
                        }
                        idx += run.len;
                        continue;
                    }
                    let insn = insns[idx];
                    let terminated_here =
                        env.lift_insn(insn, pos, block_insns, &clif_blocks, insns);
                    match insn {
                        Insn::Barrier(BarrierKind::DmbFull | BarrierKind::Dsb)
                        | Insn::StoreExclusive {
                            pair: false,
                            exclusive: false,
                            ..
                        } => {}
                        Insn::Cas { .. } | Insn::Atomic { .. } => {
                            env.store_buf_clean = true;
                        }
                        _ if !insn_preserves_clean_store_buf(insn) => {
                            env.store_buf_clean = false;
                        }
                        _ => {}
                    }
                    if terminated_here {
                        terminated = true;
                        break;
                    }
                    idx += 1;
                }
                if !terminated {
                    env.advance_counters(block_insns);
                    let fall_idx = (blk.end < 1024).then_some(blk.end);
                    let fall_pc = env.insn_pc(blk.end);
                    env.emit_jump_or_exit(blk.end - 1, fall_idx, fall_pc, &clif_blocks, insns);
                }
            }

            // Emit the single shared epilogue block with direct intra-page links,
            // Software RSB lookup (for `RET`), and `JitL1` tail-call chaining.
            env.b.switch_to_block(exit_blk);
            let exit_params = env.b.block_params(exit_blk);
            let next_pc = exit_params[0];
            let extra_retired = exit_params[1];
            let ret_code = exit_params[2];
            env.flush_arch_regs(next_pc);
            if let Some((tag_var, a_var, b_var)) = env.lazy_nzcv {
                let tag = env.b.use_var(tag_var);
                let is_lazy = env.b.ins().icmp_imm_s(IntCC::NotEqual, tag, 0);
                let lazy_blk = env.b.create_block();
                let after_lazy = env.b.create_block();
                env.b.set_cold_block(lazy_blk);
                env.b.ins().brif(is_lazy, lazy_blk, &[], after_lazy, &[]);
                env.b.switch_to_block(lazy_blk);
                let tag64 = env.b.ins().uextend(I64, tag);
                let a = env.b.use_var(a_var);
                let b = env.b.use_var(b_var);
                env.emit_helper_void(
                    HelperSig::V3,
                    jit_lazy_nzcv as *const () as usize,
                    &[env.cpu_ptr, tag64, a, b],
                );
                env.b.ins().jump(after_lazy, &[]);
                env.b.switch_to_block(after_lazy);
            }
            let cd_clamped = env.flush_counters_val(extra_retired);

            let has_hints = env.n_direct_exits > 0 || env.has_ret;
            let raw_status = if has_hints {
                env.b.ins().band_imm_u(ret_code, 7)
            } else {
                ret_code
            };

            let ret_blk = env.b.create_block();
            let dispatch_blk = env.b.create_block();
            let probe_blk = env.b.create_block();
            let chain_blk = env.b.create_block();
            env.b.append_block_param(chain_blk, I32);
            let is_cont = env.b.ins().icmp_imm_s(IntCC::Equal, raw_status, 0);
            let has_budget = env
                .b
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThan, cd_clamped, 0);
            let try_chain = if self.shadow {
                env.b.ins().iconst(I8, 0)
            } else {
                env.b.ins().band(is_cont, has_budget)
            };
            env.b.ins().brif(try_chain, dispatch_blk, &[], ret_blk, &[]);

            env.b.switch_to_block(dispatch_blk);
            let mem = MemFlagsData::trusted();
            if env.n_direct_exits > 0 || env.has_ret {
                let is_plain = env.b.ins().icmp_imm_s(IntCC::Equal, ret_code, 0);
                let hint_blk = env.b.create_block();
                env.b.ins().brif(is_plain, probe_blk, &[], hint_blk, &[]);
                env.b.switch_to_block(hint_blk);
            }
            for i in 0..env.n_direct_exits {
                let fref = env.direct_exits[i].1.unwrap();
                let hint = (EXIT_HINT_DIRECT_BASE + ((i as u64) << 3)) as i64;
                let is_this = env.b.ins().icmp_imm_s(IntCC::Equal, ret_code, hint);
                let direct_blk = env.b.create_block();
                let next_check = env.b.create_block();
                env.b.ins().brif(is_this, direct_blk, &[], next_check, &[]);
                env.b.switch_to_block(direct_blk);
                env.b.ins().return_call(fref, &[env.cpu_ptr, env.board_ptr]);
                env.b.switch_to_block(next_check);
            }

            if env.has_ret {
                let is_ret = env
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, ret_code, EXIT_HINT_RET as i64);
                let rsb_blk = env.b.create_block();
                env.b.ins().brif(is_ret, rsb_blk, &[], probe_blk, &[]);

                env.b.switch_to_block(rsb_blk);
                let cur_top = env.b.ins().load(I32, mem, env.cpu_ptr, OFF_RSB_TOP);
                let dec = env.b.ins().iadd_imm_s(cur_top, -1);
                let pop_idx = env.b.ins().band_imm_u(dec, (RSB_SLOTS - 1) as i64);
                env.b.ins().store(mem, pop_idx, env.cpu_ptr, OFF_RSB_TOP);
                let idx64 = env.b.ins().uextend(I64, pop_idx);
                let off = env.b.ins().ishl_imm_u(idx64, 4);
                let eptr = env.b.ins().iadd(env.cpu_ptr, off);
                let e_va = env.b.ins().load(I64, mem, eptr, OFF_RSB);
                let e_meta = env.b.ins().load(I32, mem, eptr, OFF_RSB + 8);
                let epoch_sh = env.b.ins().load(I32, mem, env.cpu_ptr, OFF_L1_EPOCH);
                let want_meta = env.b.ins().bor_imm_u(epoch_sh, flags as i64);
                let va_ok = env.b.ins().icmp(IntCC::Equal, e_va, next_pc);
                let meta_ok = env.b.ins().icmp(IntCC::Equal, e_meta, want_meta);
                let rsb_hit = env.b.ins().band(va_ok, meta_ok);
                let rsb_jump_blk = env.b.create_block();
                env.b.ins().brif(rsb_hit, rsb_jump_blk, &[], probe_blk, &[]);

                env.b.switch_to_block(rsb_jump_blk);
                let rx_off32 = env.b.ins().load(I32, mem, eptr, OFF_RSB + 12);
                env.b.ins().jump(chain_blk, &[rx_off32.into()]);
            } else {
                env.b.ins().jump(probe_blk, &[]);
            }

            env.b.switch_to_block(probe_blk);
            let l1_ptr = env.b.ins().load(I64, mem, env.cpu_ptr, OFF_L1_PTR);
            let hi = env.b.ins().ushr_imm_u(next_pc, 16);
            let mixed = env.b.ins().bxor(next_pc, hi);
            let shifted = env.b.ins().ishl_imm_u(mixed, 2);
            let slot_off = env
                .b
                .ins()
                .band_imm_u(shifted, ((L1_SLOTS - 1) << 4) as i64);
            let slot_ptr = env.b.ins().iadd(l1_ptr, slot_off);
            let slot_va = env.b.ins().load(I64, mem, slot_ptr, 0);
            let slot_meta = env.b.ins().load(I32, mem, slot_ptr, 8);
            let epoch_sh = env.b.ins().load(I32, mem, env.cpu_ptr, OFF_L1_EPOCH);
            let want_meta = env.b.ins().bor_imm_u(epoch_sh, flags as i64);
            let va_ok = env.b.ins().icmp(IntCC::Equal, slot_va, next_pc);
            let meta_ok = env.b.ins().icmp(IntCC::Equal, slot_meta, want_meta);
            let hit = env.b.ins().band(va_ok, meta_ok);
            let l1_hit_blk = env.b.create_block();
            env.b.ins().brif(hit, l1_hit_blk, &[], ret_blk, &[]);

            env.b.switch_to_block(l1_hit_blk);
            let l1_off32 = env.b.ins().load(I32, mem, slot_ptr, 12);
            env.b.ins().jump(chain_blk, &[l1_off32.into()]);

            env.b.switch_to_block(chain_blk);
            let rx_off32 = env.b.block_params(chain_blk)[0];
            let rx_base = env.b.ins().load(I64, mem, env.cpu_ptr, OFF_L1_RX_BASE);
            let off_masked = env.b.ins().band_imm_u(rx_off32, 0x7fff_ffff);
            let rx_off = env.b.ins().uextend(I64, off_masked);
            let next_fn = env.b.ins().iadd(rx_base, rx_off);
            let is_t2 = env.b.ins().icmp_imm_s(IntCC::SignedLessThan, rx_off32, 0);
            let t2_blk = env.b.create_block();
            let t1_blk = env.b.create_block();
            env.b.ins().brif(is_t2, t2_blk, &[], t1_blk, &[]);

            env.b.switch_to_block(t2_blk);
            env.b
                .ins()
                .return_call_indirect(sig_tail, next_fn, &[env.cpu_ptr, env.board_ptr]);

            env.b.switch_to_block(t1_blk);
            if enter_t1_tramp == 0 {
                env.b.ins().jump(ret_blk, &[]);
            } else {
                let enter_t1 = env.b.ins().iconst(I64, enter_t1_tramp as i64);
                env.b.ins().return_call_indirect(
                    sig_tail3,
                    enter_t1,
                    &[env.cpu_ptr, env.board_ptr, next_fn],
                );
            }

            env.b.switch_to_block(ret_blk);
            env.b.ins().return_(&[raw_status]);

            n_direct_exits = env.n_direct_exits;
            n_rsb_slots = env.n_rsb_slots;
            env.b.seal_all_blocks();
            env.b.finalize(isa.frontend_config());
            if env.needs_host {
                return None;
            }
        }

        self.ctx
            .compile(&**isa, &mut ControlPlane::default())
            .ok()?;
        let compiled = self.ctx.compiled_code()?;
        if n_direct_exits == 0 && n_rsb_slots == 0 {
            return Some(compiled.code_buffer());
        }

        // Assemble final code with trailing 4B RSB slots and 8B-aligned 32B
        // direct patch stubs, then resolve Cranelift's PC-relative relocs.
        self.final_buf.clear();
        self.final_buf.extend_from_slice(compiled.code_buffer());

        let mut rsb_offs = [0usize; MAX_RSB_SLOTS];
        if n_rsb_slots > 0 {
            debug_assert!(n_rsb_slots <= rsb_offs.len());
            while (self.final_buf.len() & 3) != 0 {
                self.final_buf.push(0x90);
            }
            for slot_off in rsb_offs.iter_mut().take(n_rsb_slots) {
                *slot_off = self.final_buf.len();
                self.final_buf.extend_from_slice(&u32::MAX.to_le_bytes());
            }
        }

        let mut direct_offs = [0usize; MAX_DIRECT_EXITS];
        if n_direct_exits > 0 {
            while (self.final_buf.len() & 7) != 0 {
                self.final_buf.push(0x90);
            }
            let meta = ((2u32 << 8) | (flags as u32)).to_le_bytes();
            let tramp = (link_tramp as u64).to_le_bytes();
            for stub_off in direct_offs.iter_mut().take(n_direct_exits) {
                *stub_off = self.final_buf.len();
                // +0..+8: 8-byte NOP (atomically patched to `jmp rel32 target_fn`).
                self.final_buf.extend_from_slice(&PATCH_NOP8);
                // +8..+15: `lea rdx, [rip - 15]` (computes exact `patch_rx_addr`).
                self.final_buf
                    .extend_from_slice(&[0x48, 0x8d, 0x15, 0xf1, 0xff, 0xff, 0xff]);
                // +15..+20: `mov ecx, (2 << 8) | flags`.
                self.final_buf.push(0xb9);
                self.final_buf.extend_from_slice(&meta);
                // +20..+30: `mov rax, link_tramp`.
                self.final_buf.extend_from_slice(&[0x48, 0xb8]);
                self.final_buf.extend_from_slice(&tramp);
                // +30..+32: `jmp rax`.
                self.final_buf.extend_from_slice(&[0xff, 0xe0]);
            }
        }

        let user_funcs = &self.ctx.func.params.user_named_funcs();
        for reloc in compiled.buffer.relocs() {
            let FinalizedRelocTarget::ExternalName(ExternalName::User(uref)) = &reloc.target else {
                return None;
            };
            let uname = &user_funcs[*uref];
            let target_off = match uname.namespace {
                NS_DIRECT_EXIT => direct_offs[uname.index as usize],
                NS_RSB_SLOT => rsb_offs[uname.index as usize],
                _ => return None,
            };
            match reloc.kind {
                Reloc::X86CallPCRel4 | Reloc::X86PCRel4 => {
                    let off = reloc.offset as usize;
                    let disp = (target_off as i64) - (off as i64) + reloc.addend;
                    let disp32 = i32::try_from(disp).ok()?;
                    self.final_buf[off..off + 4].copy_from_slice(&disp32.to_le_bytes());
                }
                _ => return None,
            }
        }

        Some(&self.final_buf)
    }
}
