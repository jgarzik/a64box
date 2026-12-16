//! Shared JIT context flags, `Cpu`/`Board` field offsets, block discovery,
//! peephole fusion detectors, and bitfield/atomic helpers used by both the
//! T1 x86-64 emitter and the T2 Cranelift lifter.

use super::super::decode::{Address, AtomicOp, BarrierKind, Data, Index, Insn, MoveWide};
use super::super::mmu::Regime;
use super::super::sysreg::{
    CNTFRQ_EL0, CNTPCT_EL0, CNTV_CTL_EL0, CNTV_CVAL_EL0, CNTV_TVAL_EL0, CNTVCT_EL0, CTR_EL0,
    CURRENT_EL, DAIF, DC_CIVAC, DC_CVAC, DC_CVAU, DCZID_EL0, ELR_EL1, ESR_EL1, FAR_EL1, FPCR, FPSR,
    IC_IVAU, NZCV, SP_EL0, SPSR_EL1, Sys, TPIDR_EL0, TPIDR_EL1, TPIDRRO_EL0, TTBR0_EL1, TTBR1_EL1,
    Timer, VBAR_EL1,
};
use crate::board::Board;
use crate::cpu::Cpu;
use std::mem::offset_of;

/// Context flags encoded into the shared JIT block key and L1 slot.
pub const FLAG_USER: u8 = 1 << 0;
pub const FLAG_SP_ALIGN: u8 = 1 << 1;
pub const FLAG_FP_ENABLED: u8 = 1 << 2;
pub const FLAG_SP_SEL: u8 = 1 << 3;
pub const FLAG_LSE: u8 = 1 << 4;
pub const FLAG_DZE: u8 = 1 << 5;
pub const FLAG_CRYPTO: u8 = 1 << 6;
pub const FLAG_EL0_VCT: u8 = 1 << 7;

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

/// Instruction position inside a compiled region (eliminates passing
/// `(idx, retired_before)` separately to every memory/atomic emitter).
#[derive(Clone, Copy)]
pub(super) struct InsnPos {
    pub(super) idx: usize,
    pub(super) retired_before: i64,
}

/// Discovered intra-page basic block span `[start..end)` (`start < end <= 1024`).
#[derive(Clone, Copy, Default)]
pub(super) struct DiscoveredBlock {
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Intra-page target instruction index (`0..1024`) if `idx + offset/4` stays on
/// the same 4 KiB page.
#[inline]
pub(super) fn intra_page_target(idx: usize, byte_offset: i32) -> Option<usize> {
    if byte_offset & 3 != 0 {
        return None;
    }
    let target = idx as i64 + (byte_offset as i64 >> 2);
    (0..1024).contains(&target).then_some(target as usize)
}

/// Whether `insn` ends a JIT basic block.
#[inline]
pub(super) fn is_terminator(insn: Insn) -> bool {
    matches!(
        insn,
        Insn::Branch { .. }
            | Insn::BranchReg { .. }
            | Insn::BranchCond { .. }
            | Insn::CompareBranch { .. }
            | Insn::TestBranch { .. }
            | Insn::System {
                read: false,
                key: TTBR0_EL1 | TTBR1_EL1 | CNTV_CTL_EL0,
                ..
            }
    )
}

/// Whether `MRS`/`MSR` of `key` is lifted by both T1 and T2 under `flags`.
/// (T2 additionally handles `DC_ZVA` writes.)
#[inline]
pub(super) fn is_common_sysreg_lifted(read: bool, key: u16, flags: u8) -> bool {
    let user = flags & FLAG_USER != 0;
    let fp = flags & FLAG_FP_ENABLED != 0;
    let sp_sel = flags & FLAG_SP_SEL != 0;
    let el0_vct = flags & FLAG_EL0_VCT != 0;
    if read {
        match key {
            TPIDR_EL0 | TPIDRRO_EL0 | NZCV | DCZID_EL0 => true,
            FPCR | FPSR => fp,
            TPIDR_EL1 | DAIF | CURRENT_EL | CNTPCT_EL0 | CNTV_TVAL_EL0 | CNTV_CTL_EL0
            | CNTV_CVAL_EL0 | SPSR_EL1 | ELR_EL1 | ESR_EL1 | FAR_EL1 | VBAR_EL1 | TTBR0_EL1
            | TTBR1_EL1 | CTR_EL0 => !user,
            CNTVCT_EL0 | CNTFRQ_EL0 => !user || el0_vct,
            SP_EL0 => !user && sp_sel,
            _ => false,
        }
    } else {
        match key {
            TPIDR_EL0 | NZCV => true,
            FPCR | FPSR => fp,
            TPIDR_EL1 | TPIDRRO_EL0 | DAIF | CNTV_TVAL_EL0 | CNTV_CTL_EL0 | CNTV_CVAL_EL0
            | SPSR_EL1 | ELR_EL1 | ESR_EL1 | FAR_EL1 | VBAR_EL1 | TTBR0_EL1 | TTBR1_EL1
            | DC_CVAC | DC_CVAU | DC_CIVAC | IC_IVAU => !user,
            SP_EL0 => !user && sp_sel,
            _ => false,
        }
    }
}

/// Discovers up to `MAX_BLOCKS` reachable intra-page basic blocks starting at
/// `start_idx` without heap allocation, using a 128-byte leader bitmap for O(1)
/// membership tests. Invokes `on_unlifted` on any reachable non-lifted edge.
pub(super) fn discover_blocks<const MAX_BLOCKS: usize, const MAX_INSNS: usize>(
    insns: &[Insn; 1024],
    start_idx: usize,
    is_lifted: impl Fn(Insn) -> bool,
    mut on_unlifted: impl FnMut(Insn),
) -> Option<([DiscoveredBlock; MAX_BLOCKS], usize)> {
    if !is_lifted(insns[start_idx]) {
        return None;
    }

    // Pass 1: BFS over reachable intra-page leaders using a fixed stack queue
    // and a 1024-bit (128-byte) bitmap for O(1) leader membership checks.
    let mut leaders = [0usize; MAX_BLOCKS];
    let mut leader_bits = [0u64; 16];
    leaders[0] = start_idx;
    leader_bits[start_idx >> 6] |= 1u64 << (start_idx & 63);
    let mut n_leaders = 1usize;
    let mut head = 0usize;
    let mut visited_insns = 0usize;

    let push_leader = |leaders: &mut [usize; MAX_BLOCKS],
                       bits: &mut [u64; 16],
                       n: &mut usize,
                       on_unlifted: &mut dyn FnMut(Insn),
                       t: usize| {
        let insn = insns[t];
        if is_lifted(insn) {
            let word = &mut bits[t >> 6];
            let bit = 1u64 << (t & 63);
            if *n < MAX_BLOCKS && (*word & bit) == 0 {
                *word |= bit;
                leaders[*n] = t;
                *n += 1;
            }
        } else {
            on_unlifted(insn);
        }
    };

    while head < n_leaders {
        let mut idx = leaders[head];
        head += 1;
        while idx < 1024 && visited_insns < MAX_INSNS {
            let insn = insns[idx];
            if !is_lifted(insn) {
                on_unlifted(insn);
                break;
            }
            visited_insns += 1;
            match insn {
                Insn::Branch {
                    link: false,
                    offset,
                } => {
                    if let Some(t) = intra_page_target(idx, offset) {
                        push_leader(
                            &mut leaders,
                            &mut leader_bits,
                            &mut n_leaders,
                            &mut on_unlifted,
                            t,
                        );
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
                        push_leader(
                            &mut leaders,
                            &mut leader_bits,
                            &mut n_leaders,
                            &mut on_unlifted,
                            t,
                        );
                    }
                    if idx + 1 < 1024 {
                        push_leader(
                            &mut leaders,
                            &mut leader_bits,
                            &mut n_leaders,
                            &mut on_unlifted,
                            idx + 1,
                        );
                    }
                    break;
                }
                _ => {
                    idx += 1;
                    if idx < 1024 && (leader_bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                        break;
                    }
                }
            }
        }
    }

    // Pass 2: build sorted non-overlapping block spans ending at terminators,
    // unlifted instructions, page end, or the next sorted leader (O(1) bound).
    leaders[..n_leaders].sort_unstable();
    let mut blocks = [DiscoveredBlock::default(); MAX_BLOCKS];
    let mut n_blocks = 0usize;
    let mut has_entry = false;
    for i in 0..n_leaders {
        let start = leaders[i];
        let next_leader = if i + 1 < n_leaders {
            leaders[i + 1]
        } else {
            1024
        };
        let mut idx = start;
        let mut count = 0usize;
        while idx < next_leader && count < MAX_INSNS {
            let insn = insns[idx];
            if !is_lifted(insn) {
                break;
            }
            idx += 1;
            count += 1;
            if is_terminator(insn) {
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
    (has_entry && n_blocks > 0).then_some((blocks, n_blocks))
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

/// Updates the per-block `store_buf_clean` tracker after lifting `insn`.
#[inline]
pub(super) fn update_store_buf_clean(clean: &mut bool, insn: Insn) {
    match insn {
        Insn::Barrier(BarrierKind::DmbFull | BarrierKind::Dsb)
        | Insn::StoreExclusive {
            pair: false,
            exclusive: false,
            ..
        } => {}
        Insn::Cas { .. } | Insn::Atomic { .. } => {
            *clean = true;
        }
        _ if !insn_preserves_clean_store_buf(insn) => {
            *clean = false;
        }
        _ => {}
    }
}

/// Computes ARMv8 bitfield `(wmask, tmask, size_mask)` for `BFM`/`SBFM`/`UBFM`.
#[inline]
pub(super) fn bitfield_masks(immr: u32, imms: u32, wide: bool) -> (u64, u64, u64) {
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
    let size_mask = ones(size);
    let wmask = rot_const(ones(imms + 1)) & size_mask;
    let tmask = ones((imms.wrapping_sub(immr) & (size - 1)) + 1) & size_mask;
    (wmask, tmask, size_mask)
}

/// Maps an LSE [`AtomicOp`] to the compact byte code decoded by `jit_atomic_rmw`.
#[inline]
pub(super) fn atomic_op_code(op: AtomicOp) -> u8 {
    match op {
        AtomicOp::Add => 0,
        AtomicOp::Clr => 1,
        AtomicOp::Eor => 2,
        AtomicOp::Set => 3,
        AtomicOp::Smax => 4,
        AtomicOp::Smin => 5,
        AtomicOp::Umax => 6,
        AtomicOp::Umin => 7,
        AtomicOp::Swp => 8,
    }
}

/// Maximum consecutive same-base memory instructions fused under one TLB probe.
pub(super) const MAX_MEM_RUN: usize = 8;

#[derive(Clone, Copy)]
pub(super) enum MemRunOp {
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
pub(super) struct MemRunItem {
    pub(super) op: MemRunOp,
    /// Byte offset relative to `eff_base` (post-`Pre` base if `pre_off.is_some()`).
    pub(super) off: i64,
}

#[derive(Clone, Copy)]
pub(super) struct MemRun {
    pub(super) is_write: bool,
    pub(super) rn: u8,
    pub(super) pre_off: Option<i64>,
    pub(super) post_off: Option<i64>,
    pub(super) min_off: i64,
    pub(super) span: i64,
    pub(super) items: [MemRunItem; MAX_MEM_RUN],
    pub(super) len: usize,
}

#[inline]
fn decode_mem_run_insn(
    insn: Insn,
    allow_vec: bool,
) -> Option<(bool, u8, Index, i64, i64, MemRunOp)> {
    match insn {
        Insn::Load {
            size,
            data,
            rt,
            rn,
            address: Address::Immediate { offset, index },
            unprivileged: false,
        } if allow_vec || data != Data::Vector => Some((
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
        } if allow_vec || (matches!(size, 2 | 3) && matches!(data, Data::Zero | Data::Sign64)) => {
            Some((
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
            ))
        }
        Insn::Store {
            size,
            vector,
            rt,
            rn,
            address: Address::Immediate { offset, index },
            unprivileged: false,
        } if allow_vec || !vector => Some((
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
        } if allow_vec || (!vector && matches!(size, 2 | 3)) => Some((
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
///
/// When `allow_combined_wb` is `false` (T1 defers writeback to the end of the
/// fast path), runs reject combining `Pre` writeback with `Post` writeback or
/// a subsequent load clobbering `rn`.
pub(super) fn detect_mem_run(
    insns: &[Insn; 1024],
    idx: usize,
    blk_end: usize,
    flags: u8,
    allow_vec: bool,
    allow_combined_wb: bool,
) -> Option<MemRun> {
    if idx + 1 >= blk_end {
        return None;
    }
    let (is_write, rn, idx0, off0, w0, op0) = decode_mem_run_insn(insns[idx], allow_vec)?;
    let (pre_off, item0_off) = match idx0 {
        Index::Offset => (None, off0),
        Index::Pre => {
            // Preserve SP 16-byte alignment across subsequent accesses when SP alignment is active.
            if rn == 31 && (!allow_combined_wb || (flags & FLAG_SP_ALIGN) != 0) && (off0 & 15) != 0
            {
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
        let Some((wk, rnk, idxk, offk, widthk, opk)) =
            decode_mem_run_insn(insns[idx + k], allow_vec)
        else {
            break;
        };
        if wk != is_write || rnk != rn {
            break;
        }
        let touches_base = mem_op_touches_scalar_reg(opk, rn);
        let (item_off, is_post) = match idxk {
            Index::Offset => (offk, false),
            Index::Post => {
                if !allow_combined_wb && (pre_off.is_some() || (!is_write && touches_base)) {
                    break;
                }
                (0, true)
            }
            Index::Pre => break,
        };
        if pre_off.is_some() && touches_base && (is_write || !allow_combined_wb) {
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
        if !is_write && touches_base {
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
