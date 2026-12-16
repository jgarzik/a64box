//! Single-pass zero-prologue persistent-frame A64 → x86-64-v3 JIT emitter (T1).
//!
//! Compiles warm and pure-scalar hot intra-page regions (up to 16 basic blocks /
//! 256 instructions / 8 direct exits) synchronously in ~1–3 µs inside one shared
//! `enter_t1` persistent host frame (`CPU_REG=r12`, `ENTRY_PC_REG=r14`,
//! `COUNTDOWN_REG=ebx`, `USER_TLB_REG=r15`, `SP_REG=rbp`; `board` is stored in
//! `Cpu.jit.board_ptr` so `r13` joins `r8..r11` as a 5th guest GPR cache slot),
//! bridging seamlessly to/from T2 Cranelift via `ENTRY_TIER2_BIT` in `JitL1` /
//! `RsbEntry`. All T1 blocks share one permanent 4 KiB trampoline page
//! (frame entry, epilogues, slow-memory helpers, direct-link patching, and
//! selective T2 promotion) so T1 code stays compact and L1i-friendly.

mod mem_stubs;
mod trampoline;

pub use trampoline::{T1Trampolines, build_shared_trampolines};

use super::super::TIMER_HZ;
use super::super::decode::{
    Address, AtomicOp, BarrierKind, Binary, Bitfield, Data, Index, Insn, Logic, MoveWide, Multiply,
    Select, Shift, Unary,
};
use super::super::mmu::Access;
use super::super::sysreg::{
    CNTFRQ_EL0, CNTPCT_EL0, CNTV_CTL_EL0, CNTV_CVAL_EL0, CNTV_TVAL_EL0, CNTVCT_EL0, CTR, CTR_EL0,
    CURRENT_EL, DAIF, DC_CIVAC, DC_CVAC, DC_CVAU, DCZID_EL0, ELR_EL1, ESR_EL1, FAR_EL1, FPCR,
    FPCR_MASK, FPSR, FPSR_MASK, IC_IVAU, NZCV, SP_EL0, SPSR_EL1, TPIDR_EL0, TPIDR_EL1, TPIDRRO_EL0,
    TTBR0_EL1, TTBR1_EL1, VBAR_EL1, dczid_value,
};
use super::common::{
    ConstAdrFusion, DiscoveredBlock, FLAG_DZE, FLAG_FP_ENABLED, FLAG_LSE, FLAG_SP_ALIGN, FLAG_USER,
    InsnPos, MemRun, OFF_BANKED_SP0, OFF_BOARD_PTR, OFF_BOARD_TLB_EPOCH, OFF_CNTV_COMPARE,
    OFF_CNTV_CONTROL, OFF_COUNTDOWN, OFF_CPU_CODE_EPOCH, OFF_CPU_IRQ, OFF_CPU_PENDING_TLB_ACK,
    OFF_CPU_TLB_EPOCH, OFF_DAIF, OFF_ELR, OFF_ESR, OFF_FAR, OFF_FPCR, OFF_FPSR, OFF_L1_EPOCH,
    OFF_NZCV, OFF_PC, OFF_RAM_CODE_EPOCH_PTR, OFF_RSB, OFF_RSB_TOP, OFF_SP, OFF_SPSR, OFF_T1_HITS,
    OFF_TPIDR_EL0, OFF_TPIDR_EL1, OFF_TPIDRRO_EL0, OFF_TTBR0, OFF_TTBR1, OFF_VBAR, OFF_X0,
    bitfield_masks, detect_const_or_adr_fusion, detect_mem_run, discover_blocks,
    fence_absorbed_ahead, intra_page_target, is_common_sysreg_lifted, is_terminator,
    update_store_buf_clean,
};
use super::x64_asm::{Asm, Cc, Label, Reg};
use super::{EXIT_CONTINUE, EXIT_IRQ_YIELD, RSB_SLOTS, jit_crc};
use mem_stubs::ColdStub;

const T1_MAX_BLOCKS: usize = 16;
const T1_MAX_INSNS: usize = 256;
const T1_MAX_DIRECT_EXITS: usize = 8;

// Stack frame layout (`sub rsp, 24` after 6 callee-saved pushes -> 16B aligned).
const FRAME_BYTES: i32 = 24;
const STACK_SCRATCH: i32 = 8; // temporary spill across cold `rsb_patch` calls on `BLR`

// Fixed pinned callee-saved host registers across the entire persistent T1 frame.
const CPU_REG: Reg = Reg::R12;
// In KVM shadow mode only, `r13` holds the 64 TiB shadow-window base; ordinary
// T1 stores `board_ptr` in `Cpu.jit.board_ptr` and uses `r13` in `CACHE_REGS`.
const SHADOW_BASE_REG: Reg = Reg::R13;
const ENTRY_PC_REG: Reg = Reg::R14;
const USER_TLB_REG: Reg = Reg::R15;
const COUNTDOWN_REG: Reg = Reg::Rbx;
const SP_REG: Reg = Reg::Rbp;

// Up to 5-slot 1-pass dirty guest GPR cache (`X0..X30`; `SP` is pinned in `SP_REG`).
// Non-shadow T1 uses all 5 slots (`r8..r11` + callee-saved `r13`); KVM shadow
// mode reserves `r13` as `SHADOW_BASE_REG` and uses the first 4 slots.
const MAX_CACHE_SLOTS: usize = 5;
const CACHE_REGS: [Reg; MAX_CACHE_SLOTS] = [Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R13];

/// Compiled T1 machine-code slice, PC-relative trampoline relocations, and
/// promotion metadata returned by [`T1Compiler::compile_block_meta`].
pub struct CompiledT1<'a> {
    pub code: &'a [u8],
    pub tramp_relocs: &'a [(u32, u16)],
    pub promotable: bool,
}

/// Returns `true` when T1 can natively emit `insn` under `flags`.
pub fn is_lifted(insn: Insn, flags: u8) -> bool {
    let user = flags & FLAG_USER != 0;
    let fp = flags & FLAG_FP_ENABLED != 0;
    match insn {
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
        | Insn::CondSelect { .. }
        | Insn::CondCompare { .. }
        | Insn::Multiply { .. }
        | Insn::Unary { .. }
        | Insn::Binary { .. }
        | Insn::Branch { .. }
        | Insn::BranchReg { .. }
        | Insn::BranchCond { .. }
        | Insn::CompareBranch { .. }
        | Insn::TestBranch { .. }
        | Insn::Prefetch => true,
        Insn::Load { data, .. } => data != Data::Vector || fp,
        Insn::Store { vector, .. } => !vector || fp,
        Insn::LoadPair { data, .. } => data != Data::Vector || fp,
        Insn::StorePair { vector, size, .. } => (!vector && size < 4) || (vector && fp),
        Insn::LoadExclusive {
            pair: false,
            exclusive: false,
            ..
        }
        | Insn::StoreExclusive {
            pair: false,
            exclusive: false,
            ..
        }
        | Insn::Barrier(_) => true,
        Insn::Cas { pair: false, .. }
        | Insn::Atomic {
            op: AtomicOp::Add | AtomicOp::Swp | AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor,
            ..
        } => flags & FLAG_LSE != 0,
        Insn::Hint(h) => h != 1 && h != 2,
        Insn::MsrImm {
            op1: 3, op2: 6 | 7, ..
        } => !user,
        Insn::System { read, key, .. } => is_common_sysreg_lifted(read, key, flags),
        _ => false,
    }
}

#[inline]
fn gpr_off(guest: u8) -> i32 {
    if guest == 31 {
        OFF_SP
    } else {
        OFF_X0 + (guest as i32) * 8
    }
}

/// Checks if a straight-line sequence starting at `start` overwrites all
/// 4 `NZCV` flags before any read, fault, or branch.
fn target_kills_nzcv(insns: &[Insn; 1024], start: usize) -> bool {
    let end = (start + 4).min(1024);
    for &insn in &insns[start..end] {
        match insn {
            Insn::AddSubImm { flags: true, .. }
            | Insn::AddSubShift { flags: true, .. }
            | Insn::AddSubExtend { flags: true, .. }
            | Insn::LogicImm { flags: true, .. }
            | Insn::LogicReg { flags: true, .. } => return true,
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
            | Insn::Unary { .. }
            | Insn::Binary { .. }
            | Insn::Prefetch => continue,
            _ => return false,
        }
    }
    false
}

struct T1Region {
    blocks: [DiscoveredBlock; T1_MAX_BLOCKS],
    len: usize,
    /// True if any edge in this region stops at an instruction that T2 Cranelift
    /// lifts natively (`AdvSIMD`, `FP`, `Crypto`, `CASP`/min-max LSE, `LL/SC`,
    /// `CLREX`, `DC ZVA`) so promoting this region to T2 avoids falling back or
    /// bouncing across tiers.
    needs_t2: bool,
}

/// Discovers up to `T1_MAX_BLOCKS` reachable intra-page basic blocks without
/// heap allocation (matching T2's multi-block region coverage).
fn discover_t1_region(
    insns: &[Insn; 1024],
    start_idx: usize,
    flags: u8,
    shadow: bool,
) -> Option<T1Region> {
    let lifted = |insn: Insn| -> bool {
        if shadow
            && matches!(
                insn,
                Insn::Cas { .. }
                    | Insn::Atomic { .. }
                    | Insn::Barrier(BarrierKind::Dsb | BarrierKind::Isb)
                    | Insn::MsrImm { .. }
                    | Insn::Binary {
                        op: Binary::Crc { .. },
                        ..
                    }
                    | Insn::System {
                        key: CNTVCT_EL0
                            | CNTPCT_EL0
                            | CNTV_TVAL_EL0
                            | CNTV_CTL_EL0
                            | CNTV_CVAL_EL0
                            | DAIF
                            | FPCR
                            | FPSR,
                        ..
                    }
                    | Insn::System {
                        read: false,
                        key: TTBR0_EL1 | TTBR1_EL1 | DC_CVAC | DC_CVAU | DC_CIVAC | IC_IVAU,
                        ..
                    }
            )
        {
            return false;
        }
        is_lifted(insn, flags)
    };
    let mut needs_t2 = false;
    let (blocks, len) =
        discover_blocks::<T1_MAX_BLOCKS, T1_MAX_INSNS>(insns, start_idx, lifted, |insn| {
            if super::lift::is_lifted(insn, flags) {
                needs_t2 = true;
            }
        })?;
    Some(T1Region {
        blocks,
        len,
        needs_t2,
    })
}

#[inline]
fn slot_from_mask(mask: u8) -> Option<usize> {
    (mask != 0).then(|| mask.trailing_zeros() as usize)
}

#[inline]
fn gpr_bit(r: u8) -> u32 {
    if r < 31 { 1u32 << r } else { 0 }
}

/// Returns `(reads, writes)` 31-bit GPR masks for `insn` (bit `r` = `Xr`, `r < 31`).
fn insn_gpr_rw(insn: Insn) -> (u32, u32) {
    match insn {
        Insn::AddSubImm { rd, rn, .. }
        | Insn::LogicImm { rd, rn, .. }
        | Insn::Unary { rd, rn, .. } => (gpr_bit(rn), gpr_bit(rd)),
        Insn::AddSubShift { rd, rn, rm, .. }
        | Insn::AddSubExtend { rd, rn, rm, .. }
        | Insn::AddSubCarry { rd, rn, rm, .. }
        | Insn::LogicReg { rd, rn, rm, .. }
        | Insn::Extract { rd, rn, rm, .. }
        | Insn::CondSelect { rd, rn, rm, .. }
        | Insn::Binary { rd, rn, rm, .. } => (gpr_bit(rn) | gpr_bit(rm), gpr_bit(rd)),
        Insn::Bitfield { op, rd, rn, .. } => {
            let rd_read = if op == Bitfield::Insert {
                gpr_bit(rd)
            } else {
                0
            };
            (gpr_bit(rn) | rd_read, gpr_bit(rd))
        }
        Insn::MoveWide { op, rd, .. } => {
            let rd_read = if op == MoveWide::Keep { gpr_bit(rd) } else { 0 };
            (rd_read, gpr_bit(rd))
        }
        Insn::Adr { rd, .. } => (0, gpr_bit(rd)),
        Insn::CondCompare {
            rn, imm, operand, ..
        } => {
            let rm_read = if !imm { gpr_bit(operand) } else { 0 };
            (gpr_bit(rn) | rm_read, 0)
        }
        Insn::Multiply {
            op, rd, rn, rm, ra, ..
        } => {
            let ra_read = if matches!(op, Multiply::SignedHigh | Multiply::UnsignedHigh) {
                0
            } else {
                gpr_bit(ra)
            };
            (gpr_bit(rn) | gpr_bit(rm) | ra_read, gpr_bit(rd))
        }
        Insn::Branch { link, .. } => (0, if link { 1u32 << 30 } else { 0 }),
        Insn::BranchReg { link, rn } => (gpr_bit(rn), if link { 1u32 << 30 } else { 0 }),
        Insn::CompareBranch { rt, .. } | Insn::TestBranch { rt, .. } => (gpr_bit(rt), 0),
        Insn::Load {
            data,
            rt,
            rn,
            address,
            ..
        } => {
            let (rm_read, wb) = match address {
                Address::Register { rm, .. } => (gpr_bit(rm), 0),
                Address::Immediate {
                    index: Index::Pre | Index::Post,
                    ..
                } => (0, gpr_bit(rn)),
                Address::Immediate { .. } => (0, 0),
                Address::Literal { .. } => {
                    return (0, if data != Data::Vector { gpr_bit(rt) } else { 0 });
                }
            };
            let rt_w = if data != Data::Vector { gpr_bit(rt) } else { 0 };
            (gpr_bit(rn) | rm_read, rt_w | wb)
        }
        Insn::Store {
            vector,
            rt,
            rn,
            address,
            ..
        } => {
            let (rm_read, wb) = match address {
                Address::Register { rm, .. } => (gpr_bit(rm), 0),
                Address::Immediate {
                    index: Index::Pre | Index::Post,
                    ..
                } => (0, gpr_bit(rn)),
                _ => (0, 0),
            };
            let rt_r = if !vector { gpr_bit(rt) } else { 0 };
            (gpr_bit(rn) | rt_r | rm_read, wb)
        }
        Insn::LoadPair {
            data,
            rt,
            rt2,
            rn,
            index,
            ..
        } => {
            let rt_w = if data != Data::Vector {
                gpr_bit(rt) | gpr_bit(rt2)
            } else {
                0
            };
            let wb = if index != Index::Offset {
                gpr_bit(rn)
            } else {
                0
            };
            (gpr_bit(rn), rt_w | wb)
        }
        Insn::StorePair {
            vector,
            rt,
            rt2,
            rn,
            index,
            ..
        } => {
            let rt_r = if !vector {
                gpr_bit(rt) | gpr_bit(rt2)
            } else {
                0
            };
            let wb = if index != Index::Offset {
                gpr_bit(rn)
            } else {
                0
            };
            (gpr_bit(rn) | rt_r, wb)
        }
        Insn::LoadExclusive { rt, rn, .. } => (gpr_bit(rn), gpr_bit(rt)),
        Insn::StoreExclusive { rt, rn, .. } => (gpr_bit(rn) | gpr_bit(rt), 0),
        Insn::Cas { rs, rt, rn, .. } => (gpr_bit(rn) | gpr_bit(rs) | gpr_bit(rt), gpr_bit(rs)),
        Insn::Atomic { rs, rt, rn, .. } => (gpr_bit(rn) | gpr_bit(rs), gpr_bit(rt)),
        Insn::System { read, rt, .. } => {
            if read {
                (0, gpr_bit(rt))
            } else {
                (gpr_bit(rt), 0)
            }
        }
        _ => (0, 0),
    }
}

/// Computes next-read distance in `blk_rw[from..blk_len]` for `guests` (all known
/// live in `live_after`). Uses precomputed `(reads, writes)` bitmasks so there is
/// zero instruction re-decoding during eviction.
fn next_read_distances(
    blk_rw: &[(u32, u32)],
    from: usize,
    guests: &[u8],
) -> [u16; MAX_CACHE_SLOTS] {
    let mut dist = [u16::MAX; MAX_CACHE_SLOTS];
    let mut remaining = 0u32;
    for &g in guests {
        remaining |= gpr_bit(g);
    }
    if remaining == 0 || from >= blk_rw.len() {
        return dist;
    }
    for (step, &(r, w)) in blk_rw[from..].iter().enumerate() {
        let hit_r = remaining & r;
        if hit_r != 0 {
            let d = (step + 1) as u16;
            for (i, &g) in guests.iter().enumerate() {
                if (hit_r & gpr_bit(g)) != 0 {
                    dist[i] = d;
                }
            }
            remaining &= !hit_r;
        }
        remaining &= !w;
        if remaining == 0 {
            break;
        }
    }
    dist
}

const EMPTY_SLOT: u8 = u8::MAX;

/// Returns `Some((used_mask, written_mask))` when `blk` is a tight self-loop
/// whose distinct GPRs fit completely inside `cap` cache slots (and has no `Crc`).
fn exact_fit_self_loop(
    insns: &[Insn; 1024],
    blk: DiscoveredBlock,
    cap: usize,
) -> Option<(u32, u32)> {
    let last_idx = blk.end - 1;
    let offset = match insns[last_idx] {
        Insn::Branch {
            link: false,
            offset,
        }
        | Insn::BranchCond { offset, .. }
        | Insn::CompareBranch { offset, .. }
        | Insn::TestBranch { offset, .. } => offset,
        _ => return None,
    };
    if intra_page_target(last_idx, offset) != Some(blk.start) {
        return None;
    }
    let mut used = 0u32;
    let mut written = 0u32;
    for &insn in &insns[blk.start..blk.end] {
        if matches!(
            insn,
            Insn::Binary {
                op: Binary::Crc { .. },
                ..
            }
        ) {
            return None;
        }
        let (r, w) = insn_gpr_rw(insn);
        used |= r | w;
        written |= w;
    }
    let distinct = used.count_ones() as usize;
    (distinct > 0 && distinct <= cap).then_some((used, written))
}

#[derive(Clone, Copy)]
struct CacheSlot {
    guest: u8,
    dirty: bool,
    age: u16,
}

impl CacheSlot {
    const EMPTY: Self = Self {
        guest: EMPTY_SLOT,
        dirty: false,
        age: 0,
    };

    #[inline]
    fn is_empty(self) -> bool {
        self.guest == EMPTY_SLOT
    }
}

#[derive(Clone, Copy)]
pub(super) struct RegCache {
    slots: [CacheSlot; MAX_CACHE_SLOTS],
    tick: u16,
    cap: u8,
}

impl RegCache {
    fn with_cap(cap: usize) -> Self {
        debug_assert!(cap <= MAX_CACHE_SLOTS);
        Self {
            slots: [CacheSlot::EMPTY; MAX_CACHE_SLOTS],
            tick: 0,
            cap: cap as u8,
        }
    }

    #[inline]
    fn cap(&self) -> usize {
        self.cap as usize
    }

    fn clear(&mut self) {
        self.slots = [CacheSlot::EMPTY; MAX_CACHE_SLOTS];
        self.tick = 0;
    }

    fn find(&self, guest: u8) -> Option<usize> {
        self.slots[..self.cap()]
            .iter()
            .position(|s| s.guest == guest)
    }

    #[inline]
    fn has_empty(&self, avoid_mask: u8) -> bool {
        self.slots[..self.cap()]
            .iter()
            .enumerate()
            .any(|(i, s)| s.is_empty() && (avoid_mask & (1u8 << i)) == 0)
    }

    fn alloc_slot(
        &mut self,
        a: &mut Asm,
        guest: u8,
        avoid_mask: u8,
        live_after: u32,
        blk_rw: &[(u32, u32)],
        next_rel: usize,
    ) -> usize {
        if let Some(i) = self.find(guest) {
            self.tick = self.tick.wrapping_add(1);
            self.slots[i].age = self.tick;
            return i;
        }
        let cap = self.cap();
        let empty = self.slots[..cap]
            .iter()
            .enumerate()
            .find(|&(i, s)| s.is_empty() && (avoid_mask & (1u8 << i)) == 0)
            .map(|(i, _)| i);
        let idx = match empty {
            Some(i) => i,
            None => {
                // O(1) fast path: evict any slot not live after this instruction
                // (prefer clean dead over dirty dead, then oldest).
                let tick = self.tick;
                let dead = self.slots[..cap]
                    .iter()
                    .enumerate()
                    .filter(|&(i, s)| {
                        (avoid_mask & (1u8 << i)) == 0 && (live_after & gpr_bit(s.guest)) == 0
                    })
                    .max_by_key(|&(_, s)| (!s.dirty, tick.wrapping_sub(s.age)))
                    .map(|(i, _)| i);
                match dead {
                    Some(i) => i,
                    None => {
                        let mut guests = [EMPTY_SLOT; MAX_CACHE_SLOTS];
                        for (i, s) in self.slots[..cap].iter().enumerate() {
                            guests[i] = s.guest;
                        }
                        let dist = next_read_distances(blk_rw, next_rel, &guests[..cap]);
                        self.slots[..cap]
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| (avoid_mask & (1u8 << i)) == 0)
                            .max_by_key(|&(i, s)| (dist[i], !s.dirty, tick.wrapping_sub(s.age)))
                            .map(|(i, _)| i)
                            .unwrap()
                    }
                }
            }
        };
        let old = self.slots[idx];
        if !old.is_empty() && old.dirty {
            a.mov_mr(true, CPU_REG, gpr_off(old.guest), CACHE_REGS[idx]);
        }
        self.tick = self.tick.wrapping_add(1);
        self.slots[idx] = CacheSlot {
            guest,
            dirty: false,
            age: self.tick,
        };
        idx
    }

    /// O(1) check: returns `true` when `guest` (not cached) is dead after this
    /// instruction while every evictable cached slot *is* live, so bypassing
    /// directly to/from `Cpu` avoids evicting a live register.
    #[inline]
    fn should_bypass(&self, guest: u8, avoid_mask: u8, live_after: u32) -> bool {
        if (live_after & gpr_bit(guest)) != 0 || self.has_empty(avoid_mask) {
            return false;
        }
        let cap = self.cap();
        (0..cap).all(|i| {
            (avoid_mask & (1u8 << i)) != 0 || (live_after & gpr_bit(self.slots[i].guest)) != 0
        })
    }

    fn get(
        &mut self,
        a: &mut Asm,
        guest: u8,
        avoid_mask: u8,
        live_after: u32,
        blk_rw: &[(u32, u32)],
        next_rel: usize,
    ) -> (usize, Reg) {
        if let Some(i) = self.find(guest) {
            self.tick = self.tick.wrapping_add(1);
            self.slots[i].age = self.tick;
            return (i, CACHE_REGS[i]);
        }
        let i = self.alloc_slot(a, guest, avoid_mask, live_after, blk_rw, next_rel);
        a.mov_rm(true, CACHE_REGS[i], CPU_REG, gpr_off(guest));
        (i, CACHE_REGS[i])
    }

    fn set(
        &mut self,
        a: &mut Asm,
        guest: u8,
        src: Reg,
        live_after: u32,
        blk_rw: &[(u32, u32)],
        next_rel: usize,
    ) {
        if self.find(guest).is_none() && self.should_bypass(guest, 0, live_after) {
            a.mov_mr(true, CPU_REG, gpr_off(guest), src);
            return;
        }
        let i = self.alloc_slot(a, guest, 0, live_after, blk_rw, next_rel);
        a.mov_rr(true, CACHE_REGS[i], src);
        self.slots[i].dirty = true;
    }

    fn flush_dirty(&mut self, a: &mut Asm) {
        let cap = self.cap();
        for (i, c) in self.slots[..cap].iter_mut().enumerate() {
            if !c.is_empty() && c.dirty {
                a.mov_mr(true, CPU_REG, gpr_off(c.guest), CACHE_REGS[i]);
                c.dirty = false;
            }
        }
    }

    fn emit_flush_snapshot(&self, a: &mut Asm) {
        for (i, c) in self.slots[..self.cap()].iter().enumerate() {
            if !c.is_empty() && c.dirty {
                a.mov_mr(true, CPU_REG, gpr_off(c.guest), CACHE_REGS[i]);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum FlagsKind {
    Sub,
    Add,
    Logic,
}

/// Reusable single-pass T1 x86-64-v3 compiler state (one per vCPU).
pub struct T1Compiler {
    shadow: bool,
    asm: Asm,
    stubs: Vec<ColdStub>,
    mem_runs: Vec<MemRun>,
    live_after: [u32; T1_MAX_INSNS],
    blk_rw: [(u32, u32); T1_MAX_INSNS],
}

impl Default for T1Compiler {
    fn default() -> Self {
        Self {
            shadow: false,
            asm: Asm::with_capacity(4096),
            stubs: Vec::with_capacity(32),
            mem_runs: Vec::with_capacity(8),
            live_after: [0; T1_MAX_INSNS],
            blk_rw: [(0, 0); T1_MAX_INSNS],
        }
    }
}

impl T1Compiler {
    pub(in crate::cpu) fn shadow() -> Self {
        Self {
            shadow: true,
            ..Self::default()
        }
    }

    /// Compiles an intra-page multi-block region (up to 16 blocks / 256 insns)
    /// starting at `start_idx` into zero-prologue persistent-frame x86-64-v3 code
    /// entered via `T1Trampolines::enter_t1`. When `promote_slot` is `Some(s)` and
    /// the region reaches a T2-only instruction, emits a deterministic 256-hit
    /// T1 → T2 promotion counter on `cpu.jit.t1_hits[s]`.
    pub fn compile_block(
        &mut self,
        insns: &[Insn; 1024],
        start_idx: usize,
        flags: u8,
        tramp: T1Trampolines,
        promote_slot: Option<usize>,
    ) -> Option<&[u8]> {
        self.compile_block_meta(insns, start_idx, flags, tramp, promote_slot)
            .map(|out| out.code)
    }

    /// Compiles a T1 region and returns its machine code, trampoline relocations,
    /// and whether a T1 -> T2 promotion counter was emitted.
    pub fn compile_block_meta(
        &mut self,
        insns: &[Insn; 1024],
        start_idx: usize,
        flags: u8,
        tramp: T1Trampolines,
        promote_slot: Option<usize>,
    ) -> Option<CompiledT1<'_>> {
        let region = discover_t1_region(insns, start_idx, flags, self.shadow)?;

        self.asm.clear();
        self.stubs.clear();
        self.mem_runs.clear();

        let exit_lbl = self.asm.label();
        let mut blk_labels = [(0usize, exit_lbl); T1_MAX_BLOCKS];
        for (i, b) in region.blocks[..region.len].iter().enumerate() {
            blk_labels[i] = (b.start, self.asm.label());
        }

        let cap = if self.shadow { 4 } else { MAX_CACHE_SLOTS };
        let ret_exit_lbl = self.asm.label();
        let mut env = T1Env {
            shadow: self.shadow,
            a: &mut self.asm,
            stubs: &mut self.stubs,
            mem_runs: &mut self.mem_runs,
            insns,
            cache: RegCache::with_cap(cap),
            blk_start: start_idx,
            blk_len: 0,
            has_liveness: false,
            cur_idx: start_idx,
            live_after: &mut self.live_after,
            blk_rw: &mut self.blk_rw,
            start_idx,
            flags,
            sp_aligned_known: false,
            store_buf_clean: false,
            exit_lbl,
            ret_exit_lbl,
            has_ret: false,
            direct_exits: 0,
            rsb_slots: [exit_lbl; T1_MAX_BLOCKS],
            n_rsb_slots: 0,
            blk_labels,
            n_blks: region.len,
            next_blk_start: None,
            self_loop_lbl: None,
            tramp,
        };

        let effective_promote = if region.needs_t2 { promote_slot } else { None };
        let promotable = effective_promote.is_some();
        env.emit_prologue(effective_promote);
        // Jump straight to entry block if `start_idx` is not the lowest-address block.
        if region.blocks[0].start != start_idx {
            let entry_lbl = env.find_block_label(start_idx).unwrap();
            env.a.jmp(entry_lbl);
        }

        for i in 0..region.len {
            let next_start = (i + 1 < region.len).then(|| region.blocks[i + 1].start);
            env.compile_basic_block(i, region.blocks[i], next_start, cap);
        }

        env.next_blk_start = None;
        env.emit_cold_stubs();
        env.emit_epilogue_jump();
        env.emit_rsb_data_slots();

        let (code, tramp_relocs) = self.asm.finish_with_relocs();
        Some(CompiledT1 {
            code,
            tramp_relocs,
            promotable,
        })
    }
}

pub(super) struct T1Env<'a> {
    shadow: bool,
    a: &'a mut Asm,
    stubs: &'a mut Vec<ColdStub>,
    mem_runs: &'a mut Vec<MemRun>,
    insns: &'a [Insn; 1024],
    cache: RegCache,
    blk_start: usize,
    blk_len: usize,
    has_liveness: bool,
    cur_idx: usize,
    live_after: &'a mut [u32; T1_MAX_INSNS],
    blk_rw: &'a mut [(u32, u32); T1_MAX_INSNS],
    start_idx: usize,
    flags: u8,
    sp_aligned_known: bool,
    store_buf_clean: bool,
    exit_lbl: Label,
    ret_exit_lbl: Label,
    has_ret: bool,
    direct_exits: usize,
    rsb_slots: [Label; T1_MAX_BLOCKS],
    n_rsb_slots: usize,
    blk_labels: [(usize, Label); T1_MAX_BLOCKS],
    n_blks: usize,
    next_blk_start: Option<usize>,
    self_loop_lbl: Option<Label>,
    tramp: T1Trampolines,
}

/// Descriptors for [`T1Env::emit_multiply`].
struct MulSpec {
    wide: bool,
    op: Multiply,
    sub: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    ra: u8,
}

impl T1Env<'_> {
    fn compile_basic_block(
        &mut self,
        blk_idx: usize,
        blk: DiscoveredBlock,
        next_blk_start: Option<usize>,
        cap: usize,
    ) {
        self.next_blk_start = next_blk_start;
        let lbl = self.blk_labels[blk_idx].1;
        self.a.bind(lbl);
        self.cache.clear();
        self.sp_aligned_known = false;
        self.store_buf_clean = false;
        self.blk_start = blk.start;
        let blk_len = blk.end - blk.start;
        self.blk_len = blk_len;
        self.self_loop_lbl = None;
        if let Some((used, written)) = exact_fit_self_loop(self.insns, blk, cap) {
            let mut slot = 0usize;
            let mut m = used;
            while m != 0 {
                let g = m.trailing_zeros() as u8;
                m &= m - 1;
                self.a.mov_rm(true, CACHE_REGS[slot], CPU_REG, gpr_off(g));
                self.cache.slots[slot] = CacheSlot {
                    guest: g,
                    dirty: (written & (1u32 << g)) != 0,
                    age: 0,
                };
                slot += 1;
            }
            let body_lbl = self.a.label();
            self.a.bind(body_lbl);
            self.self_loop_lbl = Some(body_lbl);
        }
        // Short blocks (`<= 3` insns) and exact-fit self-loops never evict;
        // only pay for the O(blk_len) reverse liveness pass on longer blocks.
        self.has_liveness = blk_len > 3 && self.self_loop_lbl.is_none();
        if self.has_liveness {
            let mut live = 0u32;
            for rel in (0..blk_len).rev() {
                self.live_after[rel] = live;
                let rw = insn_gpr_rw(self.insns[blk.start + rel]);
                self.blk_rw[rel] = rw;
                live = (live & !rw.1) | rw.0;
            }
        }

        let block_insns = blk_len as i64;
        let mut idx = blk.start;
        let mut terminated = false;
        while idx < blk.end {
            self.cur_idx = idx;
            let next = (idx + 1 < blk.end).then(|| self.insns[idx + 1]);
            let pos = InsnPos {
                idx,
                retired_before: (idx - blk.start) as i64,
            };
            if let Some(run) = detect_mem_run(self.insns, idx, blk.end, self.flags, false, false) {
                self.emit_mem_run(run, pos);
                if run.is_write {
                    self.store_buf_clean = false;
                }
                idx += run.len;
                continue;
            }
            if let Some(fused) = detect_const_or_adr_fusion(self.insns, idx, blk.end) {
                match fused {
                    ConstAdrFusion::MoveConst { rd, val, consumed } => {
                        self.cur_idx = idx + consumed - 1;
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, val);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                        idx += consumed;
                    }
                    ConstAdrFusion::AdrAdd { rd, page, add } => {
                        self.cur_idx = idx + 1;
                        self.emit_adr_with_add(idx, rd, page, add);
                        idx += 2;
                    }
                }
                continue;
            }
            if let Some(consumed) =
                self.try_emit_fused_flag_pair(self.insns, idx, blk.end, block_insns, next)
            {
                if consumed == 2 && idx + 2 == blk.end && is_terminator(self.insns[idx + 1]) {
                    terminated = true;
                    break;
                }
                idx += consumed;
                continue;
            }
            let insn = self.insns[idx];
            let terminated_here = self.emit_insn(insn, pos, block_insns);
            update_store_buf_clean(&mut self.store_buf_clean, insn);
            if terminated_here {
                terminated = true;
                break;
            }
            idx += 1;
        }
        if !terminated {
            self.cache.flush_dirty(self.a);
            let fall_idx = (blk.end < 1024).then_some(blk.end);
            self.emit_edge_to(blk.end - 1, fall_idx, blk.end, block_insns);
        }
    }
    #[inline]
    fn user(&self) -> bool {
        self.flags & FLAG_USER != 0
    }

    #[inline]
    fn sp_align(&self) -> bool {
        self.flags & FLAG_SP_ALIGN != 0
    }

    #[inline]
    fn find_block_label(&self, target_idx: usize) -> Option<Label> {
        for &(start, lbl) in &self.blk_labels[..self.n_blks] {
            if start == target_idx {
                return Some(lbl);
            }
        }
        None
    }

    fn emit_prologue(&mut self, promote_slot: Option<usize>) {
        // Zero-prologue persistent T1 frame: `enter_t1` already saved callee-saved
        // registers and pinned `CPU_REG`, `ENTRY_PC_REG`, `COUNTDOWN_REG`,
        // `USER_TLB_REG`, and `SP_REG` once for the entire execution slice.
        if let Some(slot) = promote_slot {
            let stub_lbl = self.a.label();
            let ret_lbl = self.a.label();
            // Wraps mod 256 every 16 hits (16 * 16 == 256); `jit_promote_t1`
            // confirms 16 wraps (256 exact hits) via the exact-tagged hot table.
            self.a.add_mi8(CPU_REG, OFF_T1_HITS + (slot as i32), 16);
            self.a.jcc(Cc::E, stub_lbl);
            self.a.bind(ret_lbl);
            self.stubs.push(ColdStub::Promote {
                lbl: stub_lbl,
                ret_lbl,
            });
        }
    }

    /// Emits a 5-byte direct PC-relative `call rel32` when trampolines live at
    /// `WxArena` offset `0..4096`, falling back to indirect `mov+call` in tests.
    fn emit_call_tramp(&mut self, addr: usize, scratch: Reg) {
        if self.tramp.arena_rx_base != 0 {
            let off = u16::try_from(addr - self.tramp.arena_rx_base)
                .expect("T1 trampoline offset exceeds 4 KiB page");
            self.a.call_tramp(off);
        } else {
            self.a.mov_ri64(scratch, addr as u64);
            self.a.call_reg(scratch);
        }
    }

    /// Emits a 5-byte direct PC-relative `jmp rel32` when trampolines live at
    /// `WxArena` offset `0..4096`, falling back to indirect `mov+jmp` in tests.
    fn emit_jmp_tramp(&mut self, addr: usize, scratch: Reg) {
        if self.tramp.arena_rx_base != 0 {
            let off = u16::try_from(addr - self.tramp.arena_rx_base)
                .expect("T1 trampoline offset exceeds 4 KiB page");
            self.a.jmp_tramp(off);
        } else {
            self.a.mov_ri64(scratch, addr as u64);
            self.a.jmp_reg(scratch);
        }
    }

    /// Tiny jump into the permanent shared epilogue trampoline.
    fn emit_epilogue_jump(&mut self) {
        self.a.bind(self.exit_lbl);
        if self.shadow {
            self.a.sub_rr(false, COUNTDOWN_REG, Reg::Rcx);
            self.a.mov_mr(true, CPU_REG, OFF_PC, Reg::Rax);
            self.a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
            self.a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
            self.a.mov_rr(true, Reg::Rax, Reg::Rdx);
            self.a.ret();
            return;
        }
        self.a.mov_ri32(Reg::Rsi, self.flags as u32);
        self.emit_jmp_tramp(self.tramp.epilogue, Reg::Rdi);

        if self.has_ret {
            self.a.bind(self.ret_exit_lbl);
            self.a.mov_ri32(Reg::Rsi, self.flags as u32);
            self.emit_jmp_tramp(self.tramp.epilogue_ret, Reg::Rdi);
        }
    }

    /// Emits trailing 4-byte-aligned `u32::MAX` slots for `BL`/`BLR` RSB pushes.
    fn emit_rsb_data_slots(&mut self) {
        if self.n_rsb_slots == 0 {
            return;
        }
        self.a.align(4);
        for i in 0..self.n_rsb_slots {
            self.a.bind(self.rsb_slots[i]);
            self.a.emit_u32(u32::MAX);
        }
    }

    /// Pushes `(ret_va, want_meta, ret_rx_off)` onto the per-vCPU Software RSB.
    /// Expects `rdx = ret_va` and register cache already flushed. Preserves `rdx`.
    fn emit_rsb_push(&mut self) {
        if self.tramp.rsb_patch == 0 || self.n_rsb_slots >= T1_MAX_BLOCKS {
            return;
        }
        let slot_lbl = self.a.label();
        self.rsb_slots[self.n_rsb_slots] = slot_lbl;
        self.n_rsb_slots += 1;

        let patch_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.a.mov_rm_rip32(Reg::Rcx, slot_lbl);
        self.a.cmp_ri(false, Reg::Rcx, -1);
        self.a.jcc(Cc::E, patch_lbl);
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::RsbPatch {
            lbl: patch_lbl,
            merge: merge_lbl,
            slot_lbl,
        });

        // Advance `rsb_top = (top + 1) & (RSB_SLOTS - 1)` and store entry at `top`.
        self.a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_RSB_TOP);
        self.a.lea(Reg::Rsi, Reg::Rdi, 1);
        self.a.and_ri(false, Reg::Rsi, (RSB_SLOTS - 1) as i32);
        self.a.mov_mr(false, CPU_REG, OFF_RSB_TOP, Reg::Rsi);

        self.a.shl_ri(false, Reg::Rdi, 4);
        self.a.lea_sib(Reg::Rsi, CPU_REG, Reg::Rdi, 1, OFF_RSB);
        self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rdx);
        self.a.mov_mr(false, Reg::Rsi, 12, Reg::Rcx);

        self.a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_L1_EPOCH);
        self.a.or_ri(false, Reg::Rdi, self.flags as i32);
        self.a.xor_rr(false, Reg::Rax, Reg::Rax);
        self.a.cmp_ri(false, Reg::Rcx, -1);
        self.a.cmov(false, Cc::E, Reg::Rdi, Reg::Rax);
        self.a.mov_mr(false, Reg::Rsi, 8, Reg::Rdi);
    }

    #[inline]
    fn emit_insn_pc(&mut self, dst: Reg, idx: usize) {
        let delta = ((idx as i64) - (self.start_idx as i64)) * 4;
        if delta == 0 {
            self.a.mov_rr(true, dst, ENTRY_PC_REG);
        } else {
            self.a.lea(dst, ENTRY_PC_REG, delta as i32);
        }
    }

    #[inline]
    fn emit_pc_offset(&mut self, dst: Reg, idx: usize, offset: i32) {
        let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
        if delta == 0 {
            self.a.mov_rr(true, dst, ENTRY_PC_REG);
        } else if delta >= i32::MIN as i64 && delta <= i32::MAX as i64 {
            self.a.lea(dst, ENTRY_PC_REG, delta as i32);
        } else {
            self.a.mov_ri64(dst, delta as u64);
            self.a.add_rr(true, dst, ENTRY_PC_REG);
        }
    }

    #[inline]
    fn cur_live_and_next(&self) -> (u32, usize) {
        if !self.has_liveness {
            // Treat all registers as live with empty lookahead slice -> falls back to LRU.
            return (u32::MAX, self.blk_len);
        }
        let rel = self.cur_idx - self.blk_start;
        (self.live_after[rel], rel + 1)
    }

    /// Returns `(slot_mask, host_reg)` for guest GPR `r` (31 = XZR), loading into
    /// `CACHE_REGS` or `scratch` directly without an extra register-to-register copy.
    fn read_zr_reg(&mut self, r: u8, scratch: Reg, avoid_mask: u8) -> (u8, Reg) {
        if r == 31 {
            self.a.mov_ri64(scratch, 0);
            return (0, scratch);
        }
        if let Some(i) = self.cache.find(r) {
            self.cache.tick = self.cache.tick.wrapping_add(1);
            self.cache.slots[i].age = self.cache.tick;
            return (1u8 << i, CACHE_REGS[i]);
        }
        let (live, next_rel) = self.cur_live_and_next();
        if self.cache.should_bypass(r, avoid_mask, live) {
            self.a.mov_rm(true, scratch, CPU_REG, gpr_off(r));
            (0, scratch)
        } else {
            let (i, h) = self.cache.get(
                self.a,
                r,
                avoid_mask,
                live,
                &self.blk_rw[..self.blk_len],
                next_rel,
            );
            (1u8 << i, h)
        }
    }

    /// Returns `(slot_mask, host_reg)` for guest GPR `r` (31 = SP -> `SP_REG`).
    fn read_sp_reg(&mut self, r: u8, scratch: Reg, avoid_mask: u8) -> (u8, Reg) {
        if r == 31 {
            return (0, SP_REG);
        }
        self.read_zr_reg(r, scratch, avoid_mask)
    }

    /// Allocates a destination host register for `rd < 31` directly in `CACHE_REGS`
    /// (or returns `(None, scratch)` when bypassing a dead write).
    fn alloc_dst_zr(&mut self, rd: u8, scratch: Reg, avoid_mask: u8) -> (Option<usize>, Reg) {
        if rd >= 31 {
            return (None, scratch);
        }
        if let Some(i) = self.cache.find(rd) {
            self.cache.tick = self.cache.tick.wrapping_add(1);
            self.cache.slots[i].age = self.cache.tick;
            return (Some(i), CACHE_REGS[i]);
        }
        let (live, next_rel) = self.cur_live_and_next();
        if self.cache.should_bypass(rd, avoid_mask, live) {
            (None, scratch)
        } else {
            let i = self.cache.alloc_slot(
                self.a,
                rd,
                avoid_mask,
                live,
                &self.blk_rw[..self.blk_len],
                next_rel,
            );
            (Some(i), CACHE_REGS[i])
        }
    }

    #[inline]
    fn commit_dst_zr(&mut self, rd: u8, slot: Option<usize>, reg: Reg) {
        if rd >= 31 {
            return;
        }
        if let Some(i) = slot {
            self.cache.slots[i].dirty = true;
        } else {
            self.a.mov_mr(true, CPU_REG, gpr_off(rd), reg);
        }
    }

    fn read_zr_into(&mut self, r: u8, dst: Reg, avoid: Option<usize>) {
        let avoid_mask = avoid.map_or(0, |i| 1u8 << i);
        let (_, h) = self.read_zr_reg(r, dst, avoid_mask);
        if h != dst {
            self.a.mov_rr(true, dst, h);
        }
    }

    fn read_sp_into(&mut self, r: u8, dst: Reg, avoid: Option<usize>) {
        if r == 31 {
            self.a.mov_rr(true, dst, SP_REG);
            return;
        }
        self.read_zr_into(r, dst, avoid);
    }

    #[inline]
    fn write_zr(&mut self, rd: u8, src: Reg) {
        if rd < 31 {
            let (live, next_rel) = self.cur_live_and_next();
            self.cache.set(
                self.a,
                rd,
                src,
                live,
                &self.blk_rw[..self.blk_len],
                next_rel,
            );
        }
    }

    #[inline]
    fn write_sp(&mut self, rd: u8, src: Reg) {
        if rd == 31 {
            self.sp_aligned_known = false;
            self.a.mov_rr(true, SP_REG, src);
            return;
        }
        let (live, next_rel) = self.cur_live_and_next();
        self.cache.set(
            self.a,
            rd,
            src,
            live,
            &self.blk_rw[..self.blk_len],
            next_rel,
        );
    }

    /// Loads guest GPR `r` (31 = XZR -> 0) into `dst` without allocating or
    /// mutating `self.cache`, keeping `self.cache` identical across cold-miss
    /// and fast-path merge points.
    fn load_gpr_no_alloc(&mut self, r: u8, dst: Reg) {
        if r == 31 {
            self.a.mov_ri64(dst, 0);
        } else if let Some(i) = self.cache.find(r) {
            self.a.mov_rr(true, dst, CACHE_REGS[i]);
        } else {
            self.a.mov_rm(true, dst, CPU_REG, gpr_off(r));
        }
    }

    fn push_cold_exit(&mut self, idx: usize, extra_retired: i64, code: u64) -> Label {
        let lbl = self.a.label();
        self.stubs.push(ColdStub::Exit {
            lbl,
            idx,
            extra_retired,
            code,
            cache: self.cache,
        });
        lbl
    }

    /// Emits an inline TLB/code-epoch (and optional `pending_tlb_ack`) staleness
    /// check for T1 `DSB`/`ISB`. On mismatch, calls `sync_tlb` out-of-line and
    /// merges back inline if only `pending_tlb_ack` drained (or chains `JitL1`
    /// at `idx + 1` on local invalidation).
    fn emit_sync_epochs(&mut self, pos: InsnPos, check_pending: bool) {
        let stale_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CPU_TLB_EPOCH);
        self.a.mov_rm(true, Reg::Rdx, CPU_REG, OFF_BOARD_PTR);
        self.a.cmp_rm(true, Reg::Rax, Reg::Rdx, OFF_BOARD_TLB_EPOCH);
        self.a.jcc(Cc::Ne, stale_lbl);
        self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CPU_CODE_EPOCH);
        self.a
            .mov_rm(true, Reg::Rcx, CPU_REG, OFF_RAM_CODE_EPOCH_PTR);
        self.a.cmp_rm(true, Reg::Rax, Reg::Rcx, 0);
        self.a.jcc(Cc::Ne, stale_lbl);
        if check_pending {
            self.a
                .mov_rm(true, Reg::Rax, CPU_REG, OFF_CPU_PENDING_TLB_ACK);
            self.a.test_rr(true, Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, stale_lbl);
        }
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::SyncEpochsMiss {
            lbl: stale_lbl,
            merge: merge_lbl,
            pos,
            cache: self.cache,
        });
    }

    /// Exits immediately at `pos.idx + 1` with `EXIT_IRQ_YIELD` if `new_daif_reg`
    /// has unmasked `I` (bit 1 == 0) while `cpu.irq != 0`.
    fn emit_irq_unmask_exit(&mut self, new_daif_reg: Reg, pos: InsnPos) {
        let done_lbl = self.a.label();
        self.a.test_ri(false, new_daif_reg, 2);
        self.a.jcc(Cc::Ne, done_lbl);
        self.a.movzx_rm8(Reg::Rcx, CPU_REG, OFF_CPU_IRQ);
        self.a.test_rr(false, Reg::Rcx, Reg::Rcx);
        let deliver_lbl = self.push_cold_exit(pos.idx + 1, pos.retired_before + 1, EXIT_IRQ_YIELD);
        self.a.jcc(Cc::Ne, deliver_lbl);
        self.a.bind(done_lbl);
    }

    fn emit_pack_eflags(&mut self, kind: FlagsKind) {
        match kind {
            FlagsKind::Logic => {
                self.a.setcc(Cc::S, Reg::Rax);
                self.a.setcc(Cc::E, Reg::Rcx);
                self.a.movzx_rr8(Reg::Rax, Reg::Rax);
                self.a.movzx_rr8(Reg::Rcx, Reg::Rcx);
                self.a.shl_ri(false, Reg::Rax, 3);
                self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 4, 0);
                self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
            }
            FlagsKind::Sub | FlagsKind::Add => {
                self.a.setcc(Cc::S, Reg::Rax);
                self.a.setcc(Cc::E, Reg::Rcx);
                let carry_cc = if matches!(kind, FlagsKind::Sub) {
                    Cc::Ae
                } else {
                    Cc::B
                };
                self.a.setcc(carry_cc, Reg::Rdx);
                self.a.setcc(Cc::O, Reg::Rsi);
                self.a.movzx_rr8(Reg::Rax, Reg::Rax);
                self.a.movzx_rr8(Reg::Rcx, Reg::Rcx);
                self.a.movzx_rr8(Reg::Rdx, Reg::Rdx);
                self.a.movzx_rr8(Reg::Rsi, Reg::Rsi);
                self.a.shl_ri(false, Reg::Rax, 3);
                self.a.lea_sib(Reg::Rcx, Reg::Rsi, Reg::Rcx, 4, 0);
                self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rdx, 2, 0);
                self.a.or_rr(false, Reg::Rax, Reg::Rcx);
                self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
            }
        }
    }

    fn direct_cc(kind: FlagsKind, cond: u8) -> Option<Cc> {
        match kind {
            FlagsKind::Sub => Some(match cond & 15 {
                0 => Cc::E,
                1 => Cc::Ne,
                2 => Cc::Ae,
                3 => Cc::B,
                4 => Cc::S,
                5 => Cc::Ns,
                6 => Cc::O,
                7 => Cc::No,
                8 => Cc::A,
                9 => Cc::Be,
                10 => Cc::Ge,
                11 => Cc::L,
                12 => Cc::G,
                13 => Cc::Le,
                _ => return None,
            }),
            FlagsKind::Logic => match cond & 15 {
                0 => Some(Cc::E),
                1 => Some(Cc::Ne),
                4 | 11 => Some(Cc::S),
                5 | 10 => Some(Cc::Ns),
                12 => Some(Cc::G),
                13 => Some(Cc::Le),
                _ => None,
            },
            FlagsKind::Add => match cond & 15 {
                0 => Some(Cc::E),
                1 => Some(Cc::Ne),
                2 => Some(Cc::B),
                3 => Some(Cc::Ae),
                4 => Some(Cc::S),
                5 => Some(Cc::Ns),
                6 => Some(Cc::O),
                7 => Some(Cc::No),
                10 => Some(Cc::Ge),
                11 => Some(Cc::L),
                12 => Some(Cc::G),
                13 => Some(Cc::Le),
                _ => None,
            },
        }
    }

    fn try_emit_fused_flag_pair(
        &mut self,
        insns: &[Insn; 1024],
        idx: usize,
        blk_end: usize,
        block_insns: i64,
        next: Option<Insn>,
    ) -> Option<usize> {
        let Insn::BranchCond { offset, cond } = next? else {
            return None;
        };
        if (cond & 15) >= 14 {
            return None;
        }
        let kind = match insns[idx] {
            Insn::AddSubImm {
                flags: true, sub, ..
            }
            | Insn::AddSubShift {
                flags: true, sub, ..
            }
            | Insn::AddSubExtend {
                flags: true, sub, ..
            } => {
                if sub {
                    FlagsKind::Sub
                } else {
                    FlagsKind::Add
                }
            }
            Insn::LogicImm { flags: true, .. } | Insn::LogicReg { flags: true, .. } => {
                FlagsKind::Logic
            }
            _ => return None,
        };
        let cc = Self::direct_cc(kind, cond)?;

        let br_idx = idx + 1;
        let taken_idx = intra_page_target(br_idx, offset);
        let fall_idx = (blk_end < 1024).then_some(blk_end);
        // Only elide `NZCV` packing on strictly forward intra-region edges so
        // `countdown <= 0` backedge yields and region exits always expose exact
        // architectural `cpu.nzcv` to `Cpu::poll()` / IRQs / KVM shadow exits.
        let taken_kills = taken_idx.is_some_and(|t| {
            t > br_idx && self.find_block_label(t).is_some() && target_kills_nzcv(insns, t)
        });
        let fall_kills = fall_idx
            .is_some_and(|f| self.find_block_label(f).is_some() && target_kills_nzcv(insns, f));

        // Exact-fit self-loop: invert loop-exit branch into an out-of-line
        // `SelfLoopExit` stub so the hot backedge falls straight through into
        // `sub ebx, N; jg self_lbl` (single taken branch per iteration!).
        if let Some(self_lbl) = self.self_loop_lbl
            && taken_idx == Some(self.blk_start)
        {
            self.emit_flag_producer_raw(insns[idx]);
            let exit_lbl = self.push_self_loop_exit(
                fall_idx,
                blk_end,
                block_insns,
                (!fall_kills).then_some(kind),
            );
            self.a.jcc(cc.invert(), exit_lbl);
            if !taken_kills {
                self.emit_pack_eflags(kind);
            }
            self.emit_self_loop_backedge(self_lbl, block_insns);
            return Some(2);
        }

        // Pure flag-setter (`CMP`/`CMN`/`TST`, `rd == 31`) with both targets
        // killing `NZCV`: flush dirty regs before the compare so `emit_cond_branch_layout`
        // can share `sub ebx, N`, keep `cmp+jcc` macro-fused, and fall straight
        // through into `next_blk_start` with zero unconditional `jmp`!
        let rd_is_zr = match insns[idx] {
            Insn::AddSubImm { rd, .. }
            | Insn::AddSubShift { rd, .. }
            | Insn::AddSubExtend { rd, .. }
            | Insn::LogicImm { rd, .. }
            | Insn::LogicReg { rd, .. } => rd == 31,
            _ => false,
        };
        if rd_is_zr && taken_kills && fall_kills {
            self.cache.flush_dirty(self.a);
            let producer = insns[idx];
            self.emit_cond_branch_layout(br_idx, offset, block_insns, |env| {
                env.emit_flag_producer_raw(producer);
                cc
            });
            return Some(2);
        }

        self.emit_flag_producer_raw(insns[idx]);

        let taken_lbl = self.a.label();
        self.a.jcc(cc, taken_lbl);

        // Not-taken (fallthrough) edge (not adjacent to `next_blk_start` because `taken_lbl` follows!).
        let saved_next = self.next_blk_start.take();
        let saved_cache = self.cache;
        if !fall_kills {
            self.emit_pack_eflags(kind);
        }
        self.cache.flush_dirty(self.a);
        self.emit_edge_to(br_idx, fall_idx, blk_end, block_insns);

        // Taken edge (now at the very end of the block, so may fall through to `next_blk_start`).
        self.a.bind(taken_lbl);
        self.next_blk_start = saved_next;
        self.cache = saved_cache;
        if !taken_kills {
            self.emit_pack_eflags(kind);
        }
        self.cache.flush_dirty(self.a);
        self.emit_branch_edge(br_idx, offset, block_insns);

        Some(2)
    }

    fn emit_flag_producer_raw(&mut self, insn: Insn) {
        match insn {
            Insn::AddSubImm {
                wide,
                sub,
                rd,
                rn,
                imm,
                ..
            } => {
                if rd == 31 && sub {
                    let (_, r_rn) = self.read_sp_reg(rn, Reg::Rax, 0);
                    self.a.cmp_ri(wide, r_rn, imm as i32);
                } else if rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    if sub {
                        self.a.sub_ri(wide, r_rn, imm as i32);
                    } else {
                        self.a.add_ri(wide, r_rn, imm as i32);
                    }
                    let slot = slot_from_mask(b_rn);
                    self.commit_dst_zr(rd, slot, r_rn);
                } else {
                    self.read_sp_into(rn, Reg::Rax, None);
                    if sub {
                        self.a.sub_ri(wide, Reg::Rax, imm as i32);
                    } else {
                        self.a.add_ri(wide, Reg::Rax, imm as i32);
                    }
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::AddSubShift {
                wide,
                sub,
                rd,
                rn,
                rm,
                shift,
                amount,
                ..
            } => {
                if amount == 0 && rd == 31 && sub {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.cmp_rr(wide, r_rn, r_rm);
                } else if amount == 0 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    if sub {
                        self.a.sub_rr(wide, r_rn, r_rm);
                    } else {
                        self.a.add_rr(wide, r_rn, r_rm);
                    }
                    let slot = slot_from_mask(b_rn);
                    self.commit_dst_zr(rd, slot, r_rn);
                } else {
                    self.read_zr_into(rn, Reg::Rax, None);
                    self.read_zr_into(rm, Reg::Rcx, None);
                    self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                    if rd == 31 && sub {
                        self.a.cmp_rr(wide, Reg::Rax, Reg::Rcx);
                    } else {
                        if sub {
                            self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                        } else {
                            self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                        }
                        if rd < 31 {
                            self.write_zr(rd, Reg::Rax);
                        }
                    }
                }
            }
            Insn::AddSubExtend {
                wide,
                sub,
                rd,
                rn,
                rm,
                option,
                amount,
                ..
            } => {
                self.read_sp_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_extend_reg(Reg::Rcx, option, amount);
                if rd == 31 && sub {
                    self.a.cmp_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    if sub {
                        self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                    } else {
                        self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                    }
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::LogicImm {
                wide,
                op,
                rd,
                rn,
                imm,
                ..
            } => {
                let fits_i32 = !wide || i32::try_from(imm as i64).is_ok();
                if fits_i32 && rd == 31 && op == Logic::And {
                    let (_, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    self.a.test_ri(wide, r_rn, imm as i32);
                } else {
                    self.read_zr_into(rn, Reg::Rax, None);
                    self.emit_logic_imm_op(wide, op, Reg::Rax, imm, rd == 31);
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::LogicReg {
                wide,
                op,
                invert,
                rd,
                rn,
                rm,
                shift,
                amount,
                ..
            } => {
                if amount == 0 && !invert && rd == 31 && op == Logic::And {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.test_rr(wide, r_rn, r_rm);
                } else if amount == 0 && invert && op == Logic::And {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                    self.a.andn(wide, r_rd, r_rm, r_rn);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                } else {
                    self.read_zr_into(rn, Reg::Rax, None);
                    self.read_zr_into(rm, Reg::Rcx, None);
                    self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                    if invert {
                        self.a.not(wide, Reg::Rcx);
                    }
                    if rd == 31 && op == Logic::And {
                        self.a.test_rr(wide, Reg::Rax, Reg::Rcx);
                    } else {
                        match op {
                            Logic::And => self.a.and_rr(wide, Reg::Rax, Reg::Rcx),
                            Logic::Orr => self.a.or_rr(wide, Reg::Rax, Reg::Rcx),
                            Logic::Eor => self.a.xor_rr(wide, Reg::Rax, Reg::Rcx),
                        }
                        if rd < 31 {
                            self.write_zr(rd, Reg::Rax);
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_logic_imm_op(&mut self, wide: bool, op: Logic, dst: Reg, imm: u64, test_only: bool) {
        let fits_i32 = !wide || i32::try_from(imm as i64).is_ok();
        if fits_i32 {
            let imm32 = imm as i32;
            if test_only && op == Logic::And {
                self.a.test_ri(wide, dst, imm32);
            } else {
                match op {
                    Logic::And => self.a.and_ri(wide, dst, imm32),
                    Logic::Orr => self.a.or_ri(wide, dst, imm32),
                    Logic::Eor => self.a.xor_ri(wide, dst, imm32),
                }
            }
        } else {
            self.a.mov_ri64(Reg::Rcx, imm);
            if test_only && op == Logic::And {
                self.a.test_rr(wide, dst, Reg::Rcx);
            } else {
                match op {
                    Logic::And => self.a.and_rr(wide, dst, Reg::Rcx),
                    Logic::Orr => self.a.or_rr(wide, dst, Reg::Rcx),
                    Logic::Eor => self.a.xor_rr(wide, dst, Reg::Rcx),
                }
            }
        }
    }

    fn emit_shift_imm(&mut self, reg: Reg, shift: Shift, amount: u8, wide: bool) {
        if amount == 0 {
            if !wide {
                self.a.mov_rr(false, reg, reg);
            }
            return;
        }
        match shift {
            Shift::Lsl => self.a.shl_ri(wide, reg, amount),
            Shift::Lsr => self.a.shr_ri(wide, reg, amount),
            Shift::Asr => self.a.sar_ri(wide, reg, amount),
            Shift::Ror => self.a.ror_ri(wide, reg, amount),
        }
    }

    fn emit_extend_reg(&mut self, reg: Reg, option: u8, amount: u8) {
        let signed = option & 4 != 0;
        match (signed, option & 3) {
            (false, 0) => self.a.movzx_rr8(reg, reg),
            (false, 1) => self.a.movzx_rr16(reg, reg),
            (false, 2) => self.a.mov_rr(false, reg, reg),
            (true, 0) => self.a.movsx_rr8(true, reg, reg),
            (true, 1) => self.a.movsx_rr16(true, reg, reg),
            (true, 2) => self.a.movsxd_rr32(reg, reg),
            _ => {}
        }
        if amount > 0 {
            self.a.shl_ri(true, reg, amount);
        }
    }

    /// Tests guest `NZCV` against A64 `cond` using scratch registers `(r1, r2)`
    /// and returns the resulting x86 condition code.
    fn emit_nzcv_test_regs(&mut self, cond: u8, r1: Reg, r2: Reg) -> Cc {
        let c = cond & 15;
        self.a.movzx_rm8(r1, CPU_REG, OFF_NZCV);
        match c {
            0..=7 => {
                let mask = [4i32, 2, 8, 1][(c >> 1) as usize];
                self.a.test_ri(false, r1, mask);
                if c & 1 == 0 { Cc::Ne } else { Cc::E }
            }
            8 | 9 => {
                self.a.and_ri(false, r1, 6);
                self.a.cmp_ri(false, r1, 2);
                if c == 8 { Cc::E } else { Cc::Ne }
            }
            10..=13 => {
                self.a.mov_rr(false, r2, r1);
                self.a.shr_ri(false, r2, 3);
                self.a.xor_rr(false, r2, r1);
                self.a.and_ri(false, r2, 1);
                if c >= 12 {
                    self.a.and_ri(false, r1, 4);
                    self.a.or_rr(false, r2, r1);
                }
                self.a.test_rr(false, r2, r2);
                if c & 1 == 0 { Cc::E } else { Cc::Ne }
            }
            _ => unreachable!(),
        }
    }

    fn emit_nzcv_jcc(&mut self, cond: u8, invert: bool, target: Label) {
        if (cond & 15) >= 14 {
            if !invert {
                self.a.jmp(target);
            }
            return;
        }
        let cc = self.emit_nzcv_test_regs(cond, Reg::Rax, Reg::Rcx);
        let cc = if invert { cc.invert() } else { cc };
        self.a.jcc(cc, target);
    }

    fn emit_nzcv_test(&mut self, cond: u8) -> Cc {
        self.emit_nzcv_test_regs(cond, Reg::Rsi, Reg::Rdi)
    }

    /// Allocates a `ColdStub::DirectExit` targeting `target_idx`, returning its
    /// label without emitting a jump.
    fn try_alloc_direct_exit(&mut self, target_idx: usize, block_insns: i64) -> Option<Label> {
        if self.tramp.link_direct_t1 == 0
            || self.direct_exits >= T1_MAX_DIRECT_EXITS
            || !super::is_lifted(self.insns[target_idx], self.flags)
        {
            return None;
        }
        self.direct_exits += 1;
        let lbl = self.a.label();
        self.stubs.push(ColdStub::DirectExit {
            lbl,
            target_idx,
            block_insns,
        });
        Some(lbl)
    }

    /// Emits an edge from `src_idx` to an intra-page target `target_idx` (or
    /// region exit to `next_pc_idx` if `target_idx` is outside the region).
    fn try_emit_direct_exit(&mut self, target_idx: usize, block_insns: i64) -> bool {
        if let Some(lbl) = self.try_alloc_direct_exit(target_idx, block_insns) {
            self.a.jmp(lbl);
            true
        } else {
            false
        }
    }

    /// Pushes an out-of-line `ColdStub::SelfLoopExit` for a conditional self-loop
    /// exit edge, keeping dirty-register flushes completely out of the hot loop.
    fn push_self_loop_exit(
        &mut self,
        fall_idx: Option<usize>,
        next_pc_idx: usize,
        block_insns: i64,
        pack_flags: Option<FlagsKind>,
    ) -> Label {
        let intra_lbl = fall_idx.and_then(|t| self.find_block_label(t));
        let direct_lbl = if intra_lbl.is_none() {
            fall_idx.and_then(|t| self.try_alloc_direct_exit(t, block_insns))
        } else {
            None
        };
        let lbl = self.a.label();
        self.stubs.push(ColdStub::SelfLoopExit {
            lbl,
            next_pc_idx,
            block_insns,
            cache: self.cache,
            pack_flags,
            intra_lbl,
            direct_lbl,
        });
        lbl
    }

    /// Emits an already-flushed conditional branch with BTB/L1i-friendly layout:
    /// when fall-through (`br_idx + 1`) is the immediately following block
    /// (`self.next_blk_start`) and the taken edge is a forward intra-region
    /// block, shares `sub ebx, block_insns` across both edges, preserves
    /// `cmp`/`test` + `jcc` macro-fusion, and falls straight through into
    /// `next_blk_start` with zero unconditional `jmp`.
    fn emit_cond_branch_layout(
        &mut self,
        br_idx: usize,
        offset: i32,
        block_insns: i64,
        emit_test: impl FnOnce(&mut Self) -> Cc,
    ) {
        let fall_idx = (br_idx + 1 < 1024).then_some(br_idx + 1);
        let taken_idx = intra_page_target(br_idx, offset);
        if fall_idx.is_some()
            && fall_idx == self.next_blk_start
            && let Some(t) = taken_idx
            && let Some(taken_lbl) = self.find_block_label(t)
        {
            if t > br_idx {
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                let cc = emit_test(self);
                self.a.jcc(cc, taken_lbl);
            } else {
                // Multi-block loop backedge: invert loop-exit with a 2-byte
                // `jcc_short` so the hot backedge falls straight into
                // `sub ebx, N; jg rel8` (single taken branch, zero extra test)
                // and loop exit falls straight through into `next_blk_start`.
                let exit_lbl = self.a.label();
                let cc = emit_test(self);
                self.a.jcc_short(cc.invert(), exit_lbl);
                let yield_lbl = self.push_clean_cold_exit(t, 0, EXIT_CONTINUE);
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                self.a.jcc(Cc::G, taken_lbl);
                self.a.jmp(yield_lbl);
                self.a.bind(exit_lbl);
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
            }
            return;
        }
        let cc = emit_test(self);
        let taken_lbl = self.a.label();
        self.a.jcc(cc, taken_lbl);
        let saved_next = self.next_blk_start.take();
        self.emit_edge_to(br_idx, fall_idx, br_idx + 1, block_insns);
        self.a.bind(taken_lbl);
        self.next_blk_start = saved_next;
        self.emit_branch_edge(br_idx, offset, block_insns);
    }

    fn push_clean_cold_exit(&mut self, idx: usize, extra_retired: i64, code: u64) -> Label {
        let lbl = self.a.label();
        self.stubs.push(ColdStub::Exit {
            lbl,
            idx,
            extra_retired,
            code,
            cache: RegCache::with_cap(self.cache.cap()),
        });
        lbl
    }

    fn emit_self_loop_backedge(&mut self, self_lbl: Label, block_insns: i64) {
        let yield_lbl = self.push_cold_exit(self.blk_start, 0, EXIT_CONTINUE);
        self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
        self.a.jcc(Cc::G, self_lbl);
        self.a.jmp(yield_lbl);
    }

    fn emit_edge_to(
        &mut self,
        src_idx: usize,
        target_idx: Option<usize>,
        next_pc_idx: usize,
        block_insns: i64,
    ) {
        if let Some(t) = target_idx {
            if let Some(lbl) = self.find_block_label(t) {
                self.emit_intra_region_jump(src_idx, t, lbl, block_insns);
                return;
            }
            if self.try_emit_direct_exit(t, block_insns) {
                return;
            }
        }
        self.emit_insn_pc(Reg::Rax, next_pc_idx);
        self.a.mov_ri64(Reg::Rcx, block_insns as u64);
        self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
        self.a.jmp(self.exit_lbl);
    }

    /// Emits an edge for a relative branch at `src_idx` with byte `offset`.
    fn emit_branch_edge(&mut self, src_idx: usize, offset: i32, block_insns: i64) {
        if let Some(t) = intra_page_target(src_idx, offset) {
            if let Some(lbl) = self.find_block_label(t) {
                self.emit_intra_region_jump(src_idx, t, lbl, block_insns);
                return;
            }
            if self.try_emit_direct_exit(t, block_insns) {
                return;
            }
        }
        self.emit_pc_offset(Reg::Rax, src_idx, offset);
        self.a.mov_ri64(Reg::Rcx, block_insns as u64);
        self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
        self.a.jmp(self.exit_lbl);
    }

    /// Decrements `countdown` and jumps to intra-region `lbl`, yielding to the
    /// epilogue via an out-of-line cold stub when `countdown <= 0` on a backward
    /// edge, or falling straight through when `target_idx == self.next_blk_start`.
    fn emit_intra_region_jump(
        &mut self,
        src_idx: usize,
        target_idx: usize,
        lbl: Label,
        block_insns: i64,
    ) {
        self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
        if target_idx <= src_idx {
            let yield_lbl = self.push_clean_cold_exit(target_idx, 0, EXIT_CONTINUE);
            self.a.jcc(Cc::G, lbl);
            self.a.jmp(yield_lbl);
        } else if Some(target_idx) != self.next_blk_start {
            self.a.jmp(lbl);
        }
    }

    fn emit_insn(&mut self, insn: Insn, pos: InsnPos, block_insns: i64) -> bool {
        match insn {
            Insn::AddSubImm { .. }
            | Insn::AddSubShift { .. }
            | Insn::AddSubExtend { .. }
            | Insn::AddSubCarry { .. }
            | Insn::LogicImm { .. }
            | Insn::LogicReg { .. }
            | Insn::MoveWide { .. }
            | Insn::Adr { .. }
            | Insn::Bitfield { .. }
            | Insn::Extract { .. }
            | Insn::CondSelect { .. }
            | Insn::CondCompare { .. }
            | Insn::Multiply { .. }
            | Insn::Unary { .. }
            | Insn::Binary { .. } => {
                self.emit_alu_insn(insn, pos.idx);
                false
            }
            Insn::Load { .. }
            | Insn::Store { .. }
            | Insn::LoadPair { .. }
            | Insn::StorePair { .. }
            | Insn::LoadExclusive { .. }
            | Insn::StoreExclusive { .. }
            | Insn::Cas { .. }
            | Insn::Atomic { .. } => {
                self.emit_mem_insn(insn, pos);
                false
            }
            Insn::Branch { .. }
            | Insn::BranchReg { .. }
            | Insn::BranchCond { .. }
            | Insn::CompareBranch { .. }
            | Insn::TestBranch { .. } => {
                self.emit_branch_insn(insn, pos.idx, block_insns);
                true
            }
            Insn::Barrier(_) | Insn::MsrImm { .. } | Insn::System { .. } => {
                self.emit_sys_insn(insn, pos, block_insns)
            }
            Insn::Hint(_) | Insn::Prefetch => false,
            _ => unreachable!("non-T1-lifted instruction reached T1 emitter"),
        }
    }

    fn emit_alu_insn(&mut self, insn: Insn, idx: usize) {
        match insn {
            Insn::AddSubImm {
                wide,
                sub,
                flags,
                rd,
                rn,
                imm,
            } => {
                if !flags && wide && rd == 31 && rn == 31 {
                    if imm != 0 {
                        if sub {
                            self.a.sub_ri(true, SP_REG, imm as i32);
                        } else {
                            self.a.add_ri(true, SP_REG, imm as i32);
                        }
                        if imm & 15 != 0 {
                            self.sp_aligned_known = false;
                        }
                    }
                    return;
                }
                if !flags && wide && rd < 31 && rd != rn {
                    let (b_rn, r_rn) = self.read_sp_reg(rn, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                    let disp = if sub { -(imm as i32) } else { imm as i32 };
                    if disp == 0 {
                        self.a.mov_rr(true, r_rd, r_rn);
                    } else {
                        self.a.lea(r_rd, r_rn, disp);
                    }
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    return;
                }
                if rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    if sub {
                        self.a.sub_ri(wide, r_rn, imm as i32);
                    } else {
                        self.a.add_ri(wide, r_rn, imm as i32);
                    }
                    self.commit_dst_zr(rd, slot_from_mask(b_rn), r_rn);
                    if flags {
                        self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                    }
                    return;
                }
                if flags && rd == 31 && sub {
                    let (_, r_rn) = self.read_sp_reg(rn, Reg::Rax, 0);
                    self.a.cmp_ri(wide, r_rn, imm as i32);
                    self.emit_pack_eflags(FlagsKind::Sub);
                    return;
                }
                self.read_sp_into(rn, Reg::Rax, None);
                if sub {
                    self.a.sub_ri(wide, Reg::Rax, imm as i32);
                } else {
                    self.a.add_ri(wide, Reg::Rax, imm as i32);
                }
                if flags {
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                } else {
                    let keep_sp =
                        self.sp_aligned_known && rn == 31 && rd == 31 && wide && (imm & 15 == 0);
                    self.write_sp(rd, Reg::Rax);
                    if keep_sp {
                        self.sp_aligned_known = true;
                    }
                }
            }
            Insn::AddSubShift {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                if !flags
                    && wide
                    && !sub
                    && shift == Shift::Lsl
                    && amount <= 3
                    && rn < 31
                    && rm < 31
                    && rd < 31
                {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                    self.a.lea_sib(r_rd, r_rn, r_rm, 1u8 << amount, 0);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    return;
                }
                if amount == 0 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    if sub {
                        self.a.sub_rr(wide, r_rn, r_rm);
                    } else {
                        self.a.add_rr(wide, r_rn, r_rm);
                    }
                    self.commit_dst_zr(rd, slot_from_mask(b_rn), r_rn);
                    if flags {
                        self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                    }
                    return;
                }
                if flags && amount == 0 && rd == 31 && sub {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.cmp_rr(wide, r_rn, r_rm);
                    self.emit_pack_eflags(FlagsKind::Sub);
                    return;
                }
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                if sub {
                    self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                }
                self.write_zr(rd, Reg::Rax);
                if flags {
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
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
                self.read_sp_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_extend_reg(Reg::Rcx, option, amount);
                if sub {
                    self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                }
                if flags {
                    self.write_zr(rd, Reg::Rax);
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                } else {
                    self.write_sp(rd, Reg::Rax);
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
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.a.movzx_rm8(Reg::Rdx, CPU_REG, OFF_NZCV);
                if sub {
                    self.a.xor_ri(false, Reg::Rdx, 2);
                    self.a.bt_ri(false, Reg::Rdx, 1);
                    self.a.sbb_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    self.a.bt_ri(false, Reg::Rdx, 1);
                    self.a.adc_rr(wide, Reg::Rax, Reg::Rcx);
                }
                self.write_zr(rd, Reg::Rax);
                if flags {
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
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
                let fits_i32 = !wide || i32::try_from(imm as i64).is_ok();
                if fits_i32 && flags && rd == 31 && op == Logic::And {
                    let (_, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    self.a.test_ri(wide, r_rn, imm as i32);
                    self.emit_pack_eflags(FlagsKind::Logic);
                    return;
                }
                if fits_i32 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    match op {
                        Logic::And => self.a.and_ri(wide, r_rn, imm as i32),
                        Logic::Orr => self.a.or_ri(wide, r_rn, imm as i32),
                        Logic::Eor => self.a.xor_ri(wide, r_rn, imm as i32),
                    }
                    self.commit_dst_zr(rd, slot_from_mask(b_rn), r_rn);
                    if flags {
                        self.emit_pack_eflags(FlagsKind::Logic);
                    }
                    return;
                }
                self.read_zr_into(rn, Reg::Rax, None);
                self.emit_logic_imm_op(wide, op, Reg::Rax, imm, flags && rd == 31);
                if flags {
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                    self.emit_pack_eflags(FlagsKind::Logic);
                } else {
                    self.write_sp(rd, Reg::Rax);
                }
            }
            Insn::LogicReg {
                wide,
                op,
                invert,
                flags,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                // `MOV rd, rm` alias (`ORR rd, xzr, rm` with zero shift).
                if op == Logic::Orr && !invert && !flags && rn == 31 && amount == 0 {
                    if rd == 31 {
                        return;
                    }
                    if rm == 31 {
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, 0);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                        return;
                    }
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rm);
                    self.a.mov_rr(wide, r_rd, r_rm);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    return;
                }
                // BMI1 `ANDN` for `BIC`/`BICS` with zero shift.
                if op == Logic::And && invert && amount == 0 {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                    self.a.andn(wide, r_rd, r_rm, r_rn);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    if flags {
                        self.emit_pack_eflags(FlagsKind::Logic);
                    }
                    return;
                }
                if !invert && amount == 0 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    match op {
                        Logic::And => self.a.and_rr(wide, r_rn, r_rm),
                        Logic::Orr => self.a.or_rr(wide, r_rn, r_rm),
                        Logic::Eor => self.a.xor_rr(wide, r_rn, r_rm),
                    }
                    self.commit_dst_zr(rd, slot_from_mask(b_rn), r_rn);
                    if flags {
                        self.emit_pack_eflags(FlagsKind::Logic);
                    }
                    return;
                }
                if flags && !invert && amount == 0 && rd == 31 && op == Logic::And {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.test_rr(wide, r_rn, r_rm);
                    self.emit_pack_eflags(FlagsKind::Logic);
                    return;
                }
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                if invert {
                    self.a.not(wide, Reg::Rcx);
                }
                match op {
                    Logic::And => self.a.and_rr(wide, Reg::Rax, Reg::Rcx),
                    Logic::Orr => self.a.or_rr(wide, Reg::Rax, Reg::Rcx),
                    Logic::Eor => self.a.xor_rr(wide, Reg::Rax, Reg::Rcx),
                }
                self.write_zr(rd, Reg::Rax);
                if flags {
                    self.emit_pack_eflags(FlagsKind::Logic);
                }
            }
            Insn::MoveWide {
                wide,
                op,
                rd,
                imm,
                shift,
            } => {
                if rd == 31 {
                    return;
                }
                let shifted = (imm as u64) << shift;
                match op {
                    MoveWide::Zero => {
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, shifted);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                    }
                    MoveWide::Inverted => {
                        let val = if wide {
                            !shifted
                        } else {
                            (!shifted) & 0xffff_ffff
                        };
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, val);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                    }
                    MoveWide::Keep => {
                        self.read_zr_into(rd, Reg::Rax, None);
                        let clear = !(0xffffu64 << shift);
                        let mask = if wide { clear } else { clear & 0xffff_ffff };
                        self.a.mov_ri64(Reg::Rcx, mask);
                        self.a.and_rr(true, Reg::Rax, Reg::Rcx);
                        if shifted != 0 {
                            self.a.mov_ri64(Reg::Rcx, shifted);
                            self.a.or_rr(true, Reg::Rax, Reg::Rcx);
                        }
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::Adr { rd, page, offset } => {
                let add = if page {
                    (offset as i64).wrapping_shl(12)
                } else {
                    offset as i64
                };
                self.emit_adr_with_add(idx, rd, page, add);
            }
            Insn::Bitfield {
                wide,
                op,
                rd,
                rn,
                immr,
                imms,
            } => self.emit_bitfield(wide, op, rd, rn, immr as u32, imms as u32),
            Insn::Extract {
                wide,
                rd,
                rn,
                rm,
                lsb,
            } => {
                if rd == 31 {
                    return;
                }
                if lsb == 0 {
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rm);
                    self.a.mov_rr(wide, r_rd, r_rm);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                } else if rn == rm {
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rm);
                    self.a.rorx(wide, r_rd, r_rm, lsb);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                } else {
                    self.read_zr_into(rm, Reg::Rax, None);
                    self.read_zr_into(rn, Reg::Rcx, None);
                    self.a.shrd_ri(wide, Reg::Rax, Reg::Rcx, lsb);
                    self.write_zr(rd, Reg::Rax);
                }
            }
            Insn::CondSelect {
                wide,
                op,
                rd,
                rn,
                rm,
                cond,
            } => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                match op {
                    Select::Plain => {
                        if !wide {
                            self.a.mov_rr(false, Reg::Rcx, Reg::Rcx);
                        }
                    }
                    Select::Increment => self.a.add_ri(wide, Reg::Rcx, 1),
                    Select::Invert => self.a.not(wide, Reg::Rcx),
                    Select::Negate => self.a.neg(wide, Reg::Rcx),
                }
                if (cond & 15) >= 14 {
                    if !wide {
                        self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                    }
                    self.write_zr(rd, Reg::Rax);
                } else {
                    let cc = self.emit_nzcv_test(cond);
                    self.a.cmov(wide, cc, Reg::Rcx, Reg::Rax);
                    self.write_zr(rd, Reg::Rcx);
                }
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
                self.read_zr_into(rn, Reg::Rdx, None);
                if !imm {
                    self.read_zr_into(operand, Reg::Rsi, None);
                }
                let false_lbl = self.a.label();
                let done_lbl = self.a.label();
                self.emit_nzcv_jcc(cond, true, false_lbl);

                if !imm {
                    if sub {
                        self.a.cmp_rr(wide, Reg::Rdx, Reg::Rsi);
                    } else {
                        self.a.add_rr(wide, Reg::Rdx, Reg::Rsi);
                    }
                } else if sub {
                    self.a.cmp_ri(wide, Reg::Rdx, operand as i32);
                } else {
                    self.a.add_ri(wide, Reg::Rdx, operand as i32);
                }
                self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                self.a.jmp(done_lbl);

                self.a.bind(false_lbl);
                self.a.mov_ri32(Reg::Rax, nzcv as u32);
                self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
                self.a.bind(done_lbl);
            }
            Insn::Multiply {
                wide,
                op,
                sub,
                rd,
                rn,
                rm,
                ra,
            } => self.emit_multiply(MulSpec {
                wide,
                op,
                sub,
                rd,
                rn,
                rm,
                ra,
            }),
            Insn::Unary { wide, op, rd, rn } => self.emit_unary(wide, op, rd, rn),
            Insn::Binary {
                wide,
                op,
                rd,
                rn,
                rm,
            } => self.emit_binary(wide, op, rd, rn, rm),
            _ => unreachable!(),
        }
    }

    fn emit_mem_insn(&mut self, insn: Insn, pos: InsnPos) {
        match insn {
            Insn::Load {
                size,
                data,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                let wb = self.emit_address(rn, address, pos);
                let user = self.user() || unprivileged;
                if data == Data::Vector {
                    self.emit_vec_load(size, rt, wb, user, pos);
                } else {
                    self.emit_scalar_load(size, data, rt, wb, user, pos);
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
                let wb = self.emit_address(rn, address, pos);
                let user = self.user() || unprivileged;
                if vector {
                    self.emit_vec_store(size, rt, wb, user, pos);
                } else {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.emit_scalar_store(size, wb, user, pos);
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
                let wb = self.emit_address(rn, Address::Immediate { offset, index }, pos);
                let keep_sp = self.sp_aligned_known
                    && rn == 31
                    && index != Index::Offset
                    && (offset & 15 == 0);
                if data == Data::Vector {
                    self.emit_vec_load_pair(size, rt, rt2, wb, pos);
                } else {
                    self.emit_scalar_load_pair(size, data == Data::Sign64, rt, rt2, wb, pos);
                }
                if keep_sp {
                    self.sp_aligned_known = true;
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
                let wb = self.emit_address(rn, Address::Immediate { offset, index }, pos);
                let keep_sp = self.sp_aligned_known
                    && rn == 31
                    && index != Index::Offset
                    && (offset & 15 == 0);
                if vector {
                    self.emit_vec_store_pair(size, rt, rt2, wb, pos);
                } else {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.read_zr_into(rt2, Reg::Rsi, None);
                    self.emit_scalar_store_pair(size, wb, pos);
                }
                if keep_sp {
                    self.sp_aligned_known = true;
                }
            }
            Insn::LoadExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => self.emit_ldar(size, rt, rn, pos),
            Insn::StoreExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => self.emit_stlr(size, rt, rn, pos),
            Insn::Cas {
                size,
                pair: false,
                rs,
                rt,
                rn,
            } => self.emit_lse_cas(size, rs, rt, rn, pos),
            Insn::Atomic {
                size,
                op,
                rs,
                rt,
                rn,
            } => self.emit_lse_atomic(size, op, rs, rt, rn, pos),
            _ => unreachable!(),
        }
    }

    fn emit_branch_insn(&mut self, insn: Insn, idx: usize, block_insns: i64) {
        match insn {
            Insn::Branch { link, offset } => {
                if link {
                    self.emit_insn_pc(Reg::Rdx, idx + 1);
                    self.write_zr(30, Reg::Rdx);
                    self.cache.flush_dirty(self.a);
                    if idx + 1 < 1024 && super::is_lifted(self.insns[idx + 1], self.flags) {
                        self.emit_rsb_push();
                    }
                    if let Some(t) = intra_page_target(idx, offset)
                        && self.try_emit_direct_exit(t, block_insns)
                    {
                        return;
                    }
                    self.emit_pc_offset(Reg::Rax, idx, offset);
                    self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                    self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                    self.a.jmp(self.exit_lbl);
                } else if let Some(self_lbl) = self.self_loop_lbl
                    && intra_page_target(idx, offset) == Some(self.blk_start)
                {
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    self.cache.flush_dirty(self.a);
                    self.emit_branch_edge(idx, offset, block_insns);
                }
            }
            Insn::BranchReg { rn, link } => {
                self.read_zr_into(rn, Reg::Rax, None);
                if link {
                    self.a.mov_mr(true, Reg::Rsp, STACK_SCRATCH, Reg::Rax);
                    self.emit_insn_pc(Reg::Rdx, idx + 1);
                    self.write_zr(30, Reg::Rdx);
                    self.cache.flush_dirty(self.a);
                    if idx + 1 < 1024 && super::is_lifted(self.insns[idx + 1], self.flags) {
                        self.emit_rsb_push();
                    }
                    self.a.mov_rm(true, Reg::Rax, Reg::Rsp, STACK_SCRATCH);
                    self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                    self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                    self.a.jmp(self.exit_lbl);
                } else {
                    self.cache.flush_dirty(self.a);
                    self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                    self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                    if rn == 30 && self.tramp.epilogue_ret != 0 {
                        self.has_ret = true;
                        self.a.jmp(self.ret_exit_lbl);
                    } else {
                        self.a.jmp(self.exit_lbl);
                    }
                }
            }
            Insn::BranchCond { offset, cond } => {
                if (cond & 15) >= 14 {
                    if let Some(self_lbl) = self.self_loop_lbl
                        && intra_page_target(idx, offset) == Some(self.blk_start)
                    {
                        self.emit_self_loop_backedge(self_lbl, block_insns);
                    } else {
                        self.cache.flush_dirty(self.a);
                        self.emit_branch_edge(idx, offset, block_insns);
                    }
                } else if let Some(self_lbl) = self.self_loop_lbl
                    && intra_page_target(idx, offset) == Some(self.blk_start)
                {
                    let fall = (idx + 1 < 1024).then_some(idx + 1);
                    let exit_lbl = self.push_self_loop_exit(fall, idx + 1, block_insns, None);
                    self.emit_nzcv_jcc(cond, true, exit_lbl);
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    self.cache.flush_dirty(self.a);
                    self.emit_cond_branch_layout(idx, offset, block_insns, |env| {
                        env.emit_nzcv_test(cond)
                    });
                }
            }
            Insn::CompareBranch {
                wide,
                nonzero,
                rt,
                offset,
            } => {
                let cc = if nonzero { Cc::Ne } else { Cc::E };
                if let Some(self_lbl) = self.self_loop_lbl
                    && intra_page_target(idx, offset) == Some(self.blk_start)
                {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    let fall = (idx + 1 < 1024).then_some(idx + 1);
                    let exit_lbl = self.push_self_loop_exit(fall, idx + 1, block_insns, None);
                    self.a.test_rr(wide, r_rt, r_rt);
                    self.a.jcc(cc.invert(), exit_lbl);
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    self.cache.flush_dirty(self.a);
                    self.emit_cond_branch_layout(idx, offset, block_insns, |env| {
                        env.a.test_rr(wide, r_rt, r_rt);
                        cc
                    });
                }
            }
            Insn::TestBranch {
                bit,
                nonzero,
                rt,
                offset,
            } => {
                let cc = if nonzero { Cc::B } else { Cc::Ae };
                if let Some(self_lbl) = self.self_loop_lbl
                    && intra_page_target(idx, offset) == Some(self.blk_start)
                {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    let fall = (idx + 1 < 1024).then_some(idx + 1);
                    let exit_lbl = self.push_self_loop_exit(fall, idx + 1, block_insns, None);
                    self.a.bt_ri(bit >= 32, r_rt, bit);
                    self.a.jcc(cc.invert(), exit_lbl);
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    self.cache.flush_dirty(self.a);
                    self.emit_cond_branch_layout(idx, offset, block_insns, |env| {
                        env.a.bt_ri(bit >= 32, r_rt, bit);
                        cc
                    });
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_sys_insn(&mut self, insn: Insn, pos: InsnPos, block_insns: i64) -> bool {
        match insn {
            Insn::Barrier(kind) => match kind {
                BarrierKind::DmbLd | BarrierKind::DmbSt => {}
                BarrierKind::DmbFull => {
                    if !self.store_buf_clean
                        && !fence_absorbed_ahead(
                            self.insns,
                            pos.idx + 1,
                            self.blk_start + self.blk_len,
                        )
                    {
                        self.a.lock_add_rsp0();
                        self.store_buf_clean = true;
                    }
                }
                BarrierKind::Dsb => {
                    if !self.store_buf_clean {
                        self.a.lock_add_rsp0();
                    }
                    self.store_buf_clean = true;
                    self.emit_sync_epochs(pos, true);
                }
                BarrierKind::Isb => {
                    self.emit_sync_epochs(pos, false);
                }
            },
            Insn::MsrImm { op1: 3, crm, op2 } => {
                self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_DAIF);
                if op2 == 6 {
                    self.a.or_ri(false, Reg::Rax, crm as i32);
                    self.a.mov_mr8(CPU_REG, OFF_DAIF, Reg::Rax);
                } else {
                    self.a.and_ri(false, Reg::Rax, !(crm as i32));
                    self.a.mov_mr8(CPU_REG, OFF_DAIF, Reg::Rax);
                    self.emit_irq_unmask_exit(Reg::Rax, pos);
                }
            }
            Insn::System {
                read: false,
                key: DC_CVAC | DC_CVAU | DC_CIVAC,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rdx, None);
                let miss_lbl = self.a.label();
                let merge_lbl = self.a.label();
                self.emit_tlb_probe(Reg::Rdx, Reg::Rax, 1, Access::Read, false, miss_lbl);
                self.a.bind(merge_lbl);
                self.stubs.push(ColdStub::CacheMaintMiss {
                    lbl: miss_lbl,
                    merge: merge_lbl,
                    pos,
                    cache: self.cache,
                });
            }
            Insn::System {
                read: false,
                key: IC_IVAU,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rdx, None);
                self.a.mov_ri32(Reg::Rcx, 1);
                self.emit_call_tramp(self.tramp.cache_maint, Reg::Rax);
                let non_ok = self.a.label();
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ne, non_ok);
                self.stubs.push(ColdStub::CacheMaintNonOk {
                    lbl: non_ok,
                    pos,
                    cache: self.cache,
                });
            }
            Insn::System {
                read: false,
                key: key @ (TTBR0_EL1 | TTBR1_EL1),
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rcx, None);
                self.cache.flush_dirty(self.a);
                self.cache.clear();
                self.a.mov_ri32(Reg::Rdx, (key & 1) as u32);
                self.emit_call_tramp(self.tramp.write_ttbr, Reg::Rax);
                // Chain through JitL1 at `pc + 4` using the updated ASID slot / epoch.
                self.emit_insn_pc(Reg::Rax, pos.idx + 1);
                self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                self.a.jmp(self.exit_lbl);
                return true;
            }
            Insn::System {
                read: false,
                key: CNTV_CTL_EL0,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rax, None);
                self.a.and_ri(true, Reg::Rax, 3);
                self.a.mov_mr(true, CPU_REG, OFF_CNTV_CONTROL, Reg::Rax);
                self.cache.flush_dirty(self.a);
                self.cache.clear();
                self.emit_insn_pc(Reg::Rax, pos.idx + 1);
                self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                self.a.mov_ri64(Reg::Rdx, EXIT_IRQ_YIELD);
                self.a.jmp(self.exit_lbl);
                return true;
            }
            Insn::System {
                read: false,
                key: key @ (CNTV_CVAL_EL0 | CNTV_TVAL_EL0),
                rt,
            } => {
                if key == CNTV_CVAL_EL0 {
                    self.read_zr_into(rt, Reg::Rax, None);
                } else {
                    self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                    self.read_zr_into(rt, Reg::Rcx, None);
                    self.a.movsxd_rr32(Reg::Rcx, Reg::Rcx);
                    self.a.add_rr(true, Reg::Rax, Reg::Rcx);
                }
                self.a.mov_mr(true, CPU_REG, OFF_CNTV_COMPARE, Reg::Rax);
                let yield_lbl =
                    self.push_cold_exit(pos.idx + 1, pos.retired_before + 1, EXIT_IRQ_YIELD);
                self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CNTV_CONTROL);
                self.a.and_ri(false, Reg::Rax, 3);
                self.a.cmp_ri(false, Reg::Rax, 1);
                self.a.jcc(Cc::E, yield_lbl);
            }
            Insn::System {
                read: false,
                key: DAIF,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rax, None);
                self.a.shr_ri(false, Reg::Rax, 6);
                self.a.and_ri(false, Reg::Rax, 15);
                self.a.mov_mr8(CPU_REG, OFF_DAIF, Reg::Rax);
                self.emit_irq_unmask_exit(Reg::Rax, pos);
            }
            Insn::System { read, key, rt } => self.emit_move_sys(key, rt, !read),
            _ => unreachable!(),
        }
        false
    }

    fn emit_adr_with_add(&mut self, idx: usize, rd: u8, page: bool, add: i64) {
        if rd == 31 {
            return;
        }
        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
        if page {
            // All instructions in this T1 region share the same 4 KiB page as `ENTRY_PC_REG`.
            self.a.mov_rr(true, r_rd, ENTRY_PC_REG);
            self.a.and_ri(true, r_rd, !4095);
            if add != 0 {
                if add >= i32::MIN as i64 && add <= i32::MAX as i64 {
                    self.a.lea(r_rd, r_rd, add as i32);
                } else {
                    self.a.mov_ri64(Reg::Rcx, add as u64);
                    self.a.add_rr(true, r_rd, Reg::Rcx);
                }
            }
        } else {
            let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + add;
            if delta == 0 {
                self.a.mov_rr(true, r_rd, ENTRY_PC_REG);
            } else if delta >= i32::MIN as i64 && delta <= i32::MAX as i64 {
                self.a.lea(r_rd, ENTRY_PC_REG, delta as i32);
            } else {
                self.a.mov_ri64(Reg::Rcx, delta as u64);
                self.a.lea_sib(r_rd, ENTRY_PC_REG, Reg::Rcx, 1, 0);
            }
        }
        self.commit_dst_zr(rd, s_rd, r_rd);
    }

    fn emit_bitfield(&mut self, wide: bool, op: Bitfield, rd: u8, rn: u8, immr: u32, imms: u32) {
        if rd == 31 {
            return;
        }
        let size = if wide { 64u32 } else { 32u32 };
        let (wmask, tmask, size_mask) = bitfield_masks(immr, imms, wide);

        if op == Bitfield::Unsigned {
            let combined = wmask & tmask;
            // Direct-in-cache `UXTB` / `UXTH`.
            if immr == 0 && (combined == 0xff || combined == 0xffff) {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                if combined == 0xff {
                    self.a.movzx_rr8(r_rd, r_rn);
                } else {
                    self.a.movzx_rr16(r_rd, r_rn);
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
            // Direct-in-cache `LSR #n` / `LSL #n` / `AND #imm`.
            if immr == 0 || imms == size - 1 || imms + 1 == immr {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = if rd == rn {
                    (slot_from_mask(b_rn), r_rn)
                } else {
                    let (s, r) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                    self.a.mov_rr(wide, r, r_rn);
                    (s, r)
                };
                if immr == 0 {
                    self.emit_and_u64(wide, r_rd, combined);
                } else if imms == size - 1 {
                    self.a.shr_ri(wide, r_rd, immr as u8);
                } else {
                    self.a.shl_ri(wide, r_rd, (size - immr) as u8);
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
            self.read_zr_into(rn, Reg::Rax, None);
            self.a.ror_ri(wide, Reg::Rax, immr as u8);
            self.emit_and_u64(wide, Reg::Rax, combined);
            self.write_zr(rd, Reg::Rax);
            return;
        }
        if op == Bitfield::Signed {
            // Direct-in-cache `SXTB` / `SXTH` / `SXTW`.
            if immr == 0 && (imms == 7 || imms == 15 || (wide && imms == 31)) {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                match imms {
                    7 => self.a.movsx_rr8(wide, r_rd, r_rn),
                    15 => self.a.movsx_rr16(wide, r_rd, r_rn),
                    _ => self.a.movsxd_rr32(r_rd, r_rn),
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
            // Direct-in-cache `ASR #n`.
            if imms == size - 1 {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = if rd == rn {
                    (slot_from_mask(b_rn), r_rn)
                } else {
                    let (s, r) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                    self.a.mov_rr(wide, r, r_rn);
                    (s, r)
                };
                if immr != 0 {
                    self.a.sar_ri(wide, r_rd, immr as u8);
                } else if !wide && rd == rn {
                    self.a.mov_rr(false, r_rd, r_rd);
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
        }
        self.read_zr_into(rn, Reg::Rax, None);

        self.a.mov_rr(true, Reg::Rdx, Reg::Rax);
        if immr != 0 {
            self.a.ror_ri(wide, Reg::Rax, immr as u8);
        } else if !wide {
            self.a.mov_rr(false, Reg::Rax, Reg::Rax);
        }
        match op {
            Bitfield::Signed => {
                self.emit_and_u64(true, Reg::Rax, wmask & tmask);
                let shl = 63 - imms;
                if shl > 0 {
                    self.a.shl_ri(true, Reg::Rdx, shl as u8);
                }
                self.a.sar_ri(true, Reg::Rdx, 63);
                self.emit_and_u64(true, Reg::Rdx, (!tmask) & size_mask);
                self.a.or_rr(true, Reg::Rax, Reg::Rdx);
                if !wide {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                }
            }
            Bitfield::Insert => {
                let mask = wmask & tmask;
                self.emit_and_u64(true, Reg::Rax, mask);
                self.read_zr_into(rd, Reg::Rdx, None);
                self.emit_and_u64(true, Reg::Rdx, (!mask) & size_mask);
                self.a.or_rr(true, Reg::Rax, Reg::Rdx);
                if !wide {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                }
            }
            Bitfield::Unsigned => unreachable!(),
        }
        self.write_zr(rd, Reg::Rax);
    }

    fn emit_and_u64(&mut self, wide: bool, dst: Reg, mask: u64) {
        if (!wide && mask == 0xffff_ffff) || (wide && mask == u64::MAX) {
            if !wide {
                self.a.mov_rr(false, dst, dst);
            }
            return;
        }
        if !wide {
            self.a.and_ri(false, dst, mask as i32);
        } else if (mask as i64) >= i32::MIN as i64 && (mask as i64) <= i32::MAX as i64 {
            self.a.and_ri(true, dst, mask as i32);
        } else {
            self.a.mov_ri64(Reg::Rcx, mask);
            self.a.and_rr(true, dst, Reg::Rcx);
        }
    }

    fn emit_multiply(&mut self, spec: MulSpec) {
        self.read_zr_into(spec.rn, Reg::Rax, None);
        self.read_zr_into(spec.rm, Reg::Rcx, None);
        match spec.op {
            Multiply::Low | Multiply::SignedLong | Multiply::UnsignedLong => {
                let acc_wide = match spec.op {
                    Multiply::Low => spec.wide,
                    Multiply::SignedLong => {
                        self.a.movsxd_rr32(Reg::Rax, Reg::Rax);
                        self.a.movsxd_rr32(Reg::Rcx, Reg::Rcx);
                        true
                    }
                    Multiply::UnsignedLong => {
                        self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                        self.a.mov_rr(false, Reg::Rcx, Reg::Rcx);
                        true
                    }
                    _ => unreachable!(),
                };
                self.a.imul_rr(acc_wide, Reg::Rax, Reg::Rcx);
                if spec.ra == 31 {
                    if spec.sub {
                        self.a.neg(acc_wide, Reg::Rax);
                    }
                    self.write_zr(spec.rd, Reg::Rax);
                } else {
                    self.read_zr_into(spec.ra, Reg::Rdx, None);
                    if spec.sub {
                        self.a.sub_rr(acc_wide, Reg::Rdx, Reg::Rax);
                    } else {
                        self.a.add_rr(acc_wide, Reg::Rdx, Reg::Rax);
                    }
                    self.write_zr(spec.rd, Reg::Rdx);
                }
            }
            Multiply::SignedHigh => {
                self.a.imul_r(true, Reg::Rcx);
                self.write_zr(spec.rd, Reg::Rdx);
            }
            Multiply::UnsignedHigh => {
                self.a.mul_r(true, Reg::Rcx);
                self.write_zr(spec.rd, Reg::Rdx);
            }
        }
    }

    fn emit_unary(&mut self, wide: bool, op: Unary, rd: u8, rn: u8) {
        self.read_zr_into(rn, Reg::Rax, None);
        match op {
            Unary::Clz => self.a.lzcnt(wide, Reg::Rax, Reg::Rax),
            Unary::Cls => {
                self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                self.a.sar_ri(wide, Reg::Rcx, if wide { 63 } else { 31 });
                self.a.xor_rr(wide, Reg::Rax, Reg::Rcx);
                self.a.lzcnt(wide, Reg::Rax, Reg::Rax);
                self.a.sub_ri(false, Reg::Rax, 1);
            }
            Unary::Rev => self.a.bswap(wide, Reg::Rax),
            Unary::Rev32 => {
                self.a.bswap(true, Reg::Rax);
                self.a.ror_ri(true, Reg::Rax, 32);
            }
            Unary::Rev16 => {
                let mask = if wide {
                    0x00ff_00ff_00ff_00ffu64
                } else {
                    0x00ff_00ffu64
                };
                self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                self.a.shr_ri(wide, Reg::Rcx, 8);
                self.a.mov_ri64(Reg::Rdx, mask);
                self.a.and_rr(wide, Reg::Rcx, Reg::Rdx);
                self.a.and_rr(wide, Reg::Rax, Reg::Rdx);
                self.a.shl_ri(wide, Reg::Rax, 8);
                self.a.or_rr(wide, Reg::Rax, Reg::Rcx);
            }
            Unary::Rbit => {
                self.a.bswap(wide, Reg::Rax);
                let steps: [(u64, u8); 3] = [
                    (0x0f0f_0f0f_0f0f_0f0f, 4),
                    (0x3333_3333_3333_3333, 2),
                    (0x5555_5555_5555_5555, 1),
                ];
                for (m, s) in steps {
                    let mask = if wide { m } else { m & 0xffff_ffff };
                    self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                    self.a.shr_ri(wide, Reg::Rcx, s);
                    self.a.mov_ri64(Reg::Rdx, mask);
                    self.a.and_rr(wide, Reg::Rcx, Reg::Rdx);
                    self.a.and_rr(wide, Reg::Rax, Reg::Rdx);
                    self.a.shl_ri(wide, Reg::Rax, s);
                    self.a.or_rr(wide, Reg::Rax, Reg::Rcx);
                }
            }
        }
        self.write_zr(rd, Reg::Rax);
    }

    fn emit_binary(&mut self, wide: bool, op: Binary, rd: u8, rn: u8, rm: u8) {
        match op {
            Binary::Shift(s) => {
                if rd == 31 {
                    return;
                }
                match s {
                    Shift::Lsl | Shift::Lsr | Shift::Asr => {
                        let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                        let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                        match s {
                            Shift::Lsl => self.a.shlx(wide, r_rd, r_rn, r_rm),
                            Shift::Lsr => self.a.shrx(wide, r_rd, r_rn, r_rm),
                            Shift::Asr => self.a.sarx(wide, r_rd, r_rn, r_rm),
                            Shift::Ror => unreachable!(),
                        }
                        self.commit_dst_zr(rd, s_rd, r_rd);
                    }
                    Shift::Ror => {
                        self.read_zr_into(rn, Reg::Rax, None);
                        self.read_zr_into(rm, Reg::Rcx, None);
                        self.a.ror_cl(wide, Reg::Rax);
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Binary::Udiv => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                let div_ok = self.a.label();
                let done = self.a.label();
                self.a.test_rr(wide, Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, div_ok);
                self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                self.a.jmp(done);
                self.a.bind(div_ok);
                self.a.xor_rr(false, Reg::Rdx, Reg::Rdx);
                self.a.div_r(wide, Reg::Rcx);
                self.a.bind(done);
                self.write_zr(rd, Reg::Rax);
            }
            Binary::Sdiv => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                let check_ov = self.a.label();
                let do_div = self.a.label();
                let done = self.a.label();
                self.a.test_rr(wide, Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, check_ov);
                self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                self.a.jmp(done);
                self.a.bind(check_ov);
                self.a.cmp_ri(wide, Reg::Rcx, -1);
                self.a.jcc(Cc::Ne, do_div);
                let min_val = if wide {
                    i64::MIN as u64
                } else {
                    i32::MIN as u32 as u64
                };
                self.a.mov_ri64(Reg::Rdx, min_val);
                self.a.cmp_rr(wide, Reg::Rax, Reg::Rdx);
                self.a.jcc(Cc::Ne, do_div);
                if !wide {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                }
                self.a.jmp(done);
                self.a.bind(do_div);
                if wide {
                    self.a.cqo();
                } else {
                    self.a.cdq();
                }
                self.a.idiv_r(wide, Reg::Rcx);
                self.a.bind(done);
                self.write_zr(rd, Reg::Rax);
            }
            Binary::Crc { size, castagnoli } => {
                self.read_zr_into(rn, Reg::Rdi, None);
                self.read_zr_into(rm, Reg::Rsi, None);
                self.cache.flush_dirty(self.a);
                self.cache.clear();
                self.a.mov_ri32(Reg::Rdx, 1u32 << size);
                self.a.mov_ri32(Reg::Rcx, castagnoli as u32);
                self.a
                    .mov_ri64(Reg::Rax, jit_crc as *const () as usize as u64);
                self.a.call_reg(Reg::Rax);
                self.write_zr(rd, Reg::Rax);
            }
        }
    }

    fn emit_move_sys(&mut self, reg: u16, rt: u8, write: bool) {
        let off = match reg {
            TPIDR_EL0 => Some(OFF_TPIDR_EL0),
            TPIDRRO_EL0 => Some(OFF_TPIDRRO_EL0),
            TPIDR_EL1 => Some(OFF_TPIDR_EL1),
            SPSR_EL1 => Some(OFF_SPSR),
            ELR_EL1 => Some(OFF_ELR),
            ESR_EL1 => Some(OFF_ESR),
            FAR_EL1 => Some(OFF_FAR),
            SP_EL0 => Some(OFF_BANKED_SP0),
            TTBR0_EL1 if !write => Some(OFF_TTBR0),
            TTBR1_EL1 if !write => Some(OFF_TTBR1),
            CNTV_CVAL_EL0 if !write => Some(OFF_CNTV_COMPARE),
            _ => None,
        };
        if let Some(off) = off {
            if write {
                self.read_zr_into(rt, Reg::Rax, None);
                self.a.mov_mr(true, CPU_REG, off, Reg::Rax);
            } else {
                self.a.mov_rm(true, Reg::Rax, CPU_REG, off);
                self.write_zr(rt, Reg::Rax);
            }
            return;
        }
        match reg {
            VBAR_EL1 => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.and_ri(true, Reg::Rax, !0x7ff);
                    self.a.mov_mr(true, CPU_REG, OFF_VBAR, Reg::Rax);
                } else {
                    self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_VBAR);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            CURRENT_EL => {
                self.a.mov_ri32(Reg::Rax, 4);
                self.write_zr(rt, Reg::Rax);
            }
            CTR_EL0 => {
                self.a.mov_ri64(Reg::Rax, CTR);
                self.write_zr(rt, Reg::Rax);
            }
            CNTFRQ_EL0 => {
                self.a.mov_ri64(Reg::Rax, TIMER_HZ);
                self.write_zr(rt, Reg::Rax);
            }
            CNTVCT_EL0 | CNTPCT_EL0 => {
                self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                self.write_zr(rt, Reg::Rax);
            }
            CNTV_CTL_EL0 => {
                self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
                self.a.cmp_rm(true, Reg::Rax, CPU_REG, OFF_CNTV_COMPARE);
                self.a.setcc(Cc::Ae, Reg::Rcx);
                self.a.shl_ri(false, Reg::Rcx, 2);
                self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CNTV_CONTROL);
                self.a.or_rr(true, Reg::Rax, Reg::Rcx);
                self.write_zr(rt, Reg::Rax);
            }
            CNTV_TVAL_EL0 => {
                self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                self.a.mov_rm(true, Reg::Rcx, CPU_REG, OFF_CNTV_COMPARE);
                self.a.sub_rr(true, Reg::Rcx, Reg::Rax);
                self.a.mov_rr(false, Reg::Rax, Reg::Rcx);
                self.write_zr(rt, Reg::Rax);
            }
            FPCR => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.and_ri(false, Reg::Rax, FPCR_MASK as i32);
                    self.a.mov_mr(false, CPU_REG, OFF_FPCR, Reg::Rax);
                } else {
                    self.a.mov_rm(false, Reg::Rax, CPU_REG, OFF_FPCR);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            FPSR => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.and_ri(false, Reg::Rax, FPSR_MASK as i32);
                    self.a.mov_mr(false, CPU_REG, OFF_FPSR, Reg::Rax);
                } else {
                    self.a.mov_rm(false, Reg::Rax, CPU_REG, OFF_FPSR);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            DAIF => {
                self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_DAIF);
                self.a.shl_ri(false, Reg::Rax, 6);
                self.write_zr(rt, Reg::Rax);
            }
            DCZID_EL0 => {
                let dczid = dczid_value(self.user(), self.flags & FLAG_DZE != 0);
                self.a.mov_ri64(Reg::Rax, dczid);
                self.write_zr(rt, Reg::Rax);
            }
            NZCV => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.shr_ri(true, Reg::Rax, 28);
                    self.a.and_ri(false, Reg::Rax, 15);
                    self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
                } else {
                    self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_NZCV);
                    self.a.shl_ri(true, Reg::Rax, 28);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            _ => unreachable!(),
        }
    }
}
