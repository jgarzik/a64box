//! One AArch64 processing element: state, exceptions and the run loop.
//!
//! Every instruction either completes or leaves the architectural state
//! untouched and reports a [`Fault`]. Executors therefore perform all
//! faultable work before their first register write.

mod cache;
mod crypto;
pub mod debug;
pub mod decode;
mod exec;
mod fp;
pub mod jit;
pub(crate) mod kvm;
pub mod mmu;
mod simd;
mod stats;
mod sysreg;

use crate::board::{Board, TLB_LOG, TlbOp};
use crate::debug::Watchpoint;
use crate::ram::Ram;
use cache::DecodeCache;
use mmu::{Access, Regime, Tlb};
use std::fmt::Write as _;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use sysreg::Sys;

pub use exec::crc32;
pub use stats::Stats;

/// PSTATE.I within DAIF, in SPSR layout shifted down by six.
pub const MASK_I: u8 = 2;

/// Why an instruction did not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The encoding is unallocated in this CPU profile.
    Undefined,
    /// The encoding is allocated but armemu does not implement it.
    Unimplemented,
    Svc(u16),
    Brk(u16),
    /// A system instruction trapped by an EL1 control; the field is its key.
    SystemTrap {
        key: u16,
        rt: u8,
        read: bool,
    },
    /// EL0 `WFI` or `WFE` trapped by `SCTLR_EL1.nTWI` / `nTWE`.
    WfiTrap {
        wfe: bool,
    },
    FpDisabled,
    Abort {
        va: u64,
        code: u8,
        access: Access,
        cache: bool,
    },
    PcAlignment,
    SpAlignment,
    IllegalState,
    CpuOff,
    PowerOff,
    Reset,
    /// The PC reached a debugger's breakpoint.
    Breakpoint,
    /// The instruction is about to access what a debugger watches.
    Watchpoint(Watchpoint),
}

/// Virtual CPU profile advertised through identification registers and
/// enforced on optional architectural extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// ARMv8.0 Cortex-A57 r1p0 (FP, AdvSIMD, CRC32).
    #[default]
    CortexA57,
    /// ARMv8.2 Neoverse-N1 r1p0 (adds LSE atomics, FEAT_PAN, and ARMv8.0 Crypto).
    NeoverseN1,
}

impl Profile {
    #[inline]
    pub fn has_lse(self) -> bool {
        matches!(self, Self::NeoverseN1)
    }

    #[inline]
    pub fn has_pan(self) -> bool {
        matches!(self, Self::NeoverseN1)
    }

    #[inline]
    pub fn has_crypto(self) -> bool {
        matches!(self, Self::NeoverseN1)
    }
}

/// Why the machine or a vCPU stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    Accelerator(String),
    CpuOff,
    PowerOff,
    Reset,
    /// The guest executed something armemu lacks.
    Unimplemented {
        word: u32,
        pc: u64,
    },
}

/// Counter frequency reported in CNTFRQ_EL0.
pub const TIMER_HZ: u64 = 62_500_000;
/// Instructions between interrupt and timer polls.
const POLL_INTERVAL: i32 = 16384;

/// Hot architectural core state, laid out for a pinned JIT state pointer
/// and tight L1 cache residency.
#[repr(C)]
pub struct ArchState {
    pub x: [u64; 31],
    /// The stack pointer selected by PSTATE.EL and PSTATE.SP.
    pub sp: u64,
    pub pc: u64,
    /// N, Z, C and V in bits 3 to 0.
    pub nzcv: u8,
    pub daif: u8,
    pub el: u8,
    pub sp_sel: bool,
    /// PSTATE.IL: the next instruction raises an Illegal State exception.
    pub illegal: bool,
    _pad: [u8; 3],
    pub fpcr: u32,
    pub fpsr: u32,
    /// Affinity / logical processor index (reported in MPIDR_EL1 and routed to GIC).
    pub vcpu_id: u64,
    pub v: [u128; 32],
}

const _: () = {
    assert!(std::mem::offset_of!(ArchState, x) == 0);
    assert!(std::mem::offset_of!(ArchState, sp) == 248);
    assert!(std::mem::offset_of!(ArchState, pc) == 256);
    assert!(std::mem::offset_of!(ArchState, nzcv) == 264);
    assert!(std::mem::offset_of!(ArchState, fpcr) == 272);
    assert!(std::mem::offset_of!(ArchState, fpsr) == 276);
    assert!(std::mem::offset_of!(ArchState, vcpu_id) == 280);
    assert!(std::mem::offset_of!(ArchState, v) == 288);
    assert!(std::mem::size_of::<ArchState>() == 800);
};

/// Cold telemetry and profiling state kept off the hot CPU cache lines.
/// Allocated only when `ARMEMU_STATS` is configured (`Cpu::diag` is `None` in
/// production runs and on secondary vCPUs).
struct Diagnostics {
    /// Where to append one line of counters each second.
    stats: Stats,
    /// Exceptions taken, by ESR class; class 64 counts interrupts.
    taken: [u64; 65],
    waits: u64,
    jit_execs: u64,
    jit_l1_misses: u64,
    jit_fallbacks: u64,
    t0_steps: u64,
    /// Fallback histogram: [vec_ldst, fp, simd, excl, lse, barrier, sys, msr, svc_hvc_eret, wfi, hint, other].
    fb_kinds: [u64; 12],
}

impl Diagnostics {
    fn new(stats: Stats) -> Self {
        Self {
            stats,
            taken: [0; 65],
            waits: 0,
            jit_execs: 0,
            jit_l1_misses: 0,
            jit_fallbacks: 0,
            t0_steps: 0,
            fb_kinds: [0; 12],
        }
    }
}

const EMPTY_FETCH: u64 = 1;

/// Hot current-page fetch cursor: eliminates both TLB lookup and decode while
/// execution stays within the same 4 KiB page.
pub(super) struct FetchPage {
    pub va: u64,
    pub user: bool,
    pub code_epoch: u64,
    pub insns: *const decode::Insn,
}

impl FetchPage {
    const fn empty() -> Self {
        Self {
            va: EMPTY_FETCH,
            user: false,
            code_epoch: 0,
            insns: std::ptr::null(),
        }
    }
}

/// Per-vCPU exclusive reservation captured by `LDXR`/`LDXP` and validated
/// atomically on `STXR`/`STXP` via per-granule version monitor + `LOCK CMPXCHG`/`CMPXCHG16B`.
#[derive(Clone, Copy)]
pub(super) struct Exclusive {
    pub va: u64,
    pub pa: u64,
    pub bytes: u8,
    pub value: u128,
    pub epoch: u64,
}

enum JitLookup {
    Hit(jit::JitFn, u8),
    Cold,
    Unlifted,
}

#[repr(C)]
pub struct Cpu {
    pub arch: ArchState,
    pub tlb: Tlb,
    pub(super) countdown: i32,
    pub instructions: u64,
    /// Current decoded fetch page for the hot run loop.
    pub(super) fetch_page: FetchPage,
    /// Stack pointers of the banks not currently selected.
    pub(super) banked_sp: [u64; 2],
    pub regime: Regime,
    pub sys: Sys,
    /// Bounded physical-page cache of decoded A64 instructions.
    pub(super) decode_cache: DecodeCache,
    /// Per-vCPU JIT L1 cache, software RSB, hotness counters, and reusable compilers.
    pub(super) jit: jit::JitState,
    /// Shared guest RAM owned alongside the TLB so cached host pointers
    /// can never outlive the underlying mapping.
    ram: Arc<Ram>,
    /// Pointer to `ram.code_epoch` for inline JIT barrier checks.
    pub(super) ram_code_epoch: *const std::sync::atomic::AtomicU64,
    /// Pointer to `ram.excl_active_vcpus` for inline JIT LSE Dekker checks.
    pub(super) excl_active_vcpus: *const std::sync::atomic::AtomicU64,
    /// Pointer to this vCPU's `board.wakes[vcpu].lse_slot` while running SMP
    /// (`null` on single-vCPU or outside `Cpu::run`).
    pub(super) lse_slot: *const std::sync::atomic::AtomicU64,
    /// Reservation marked by the last exclusive load.
    pub(super) exclusive: Option<Exclusive>,
    /// Warm `Ram::excl_monitors` bucket where this vCPU's holder bit is currently set
    /// (cleared lazily at `poll()`/`wait()`/`run()` exit when `exclusive.is_none()`).
    pub(super) excl_held_slot: Option<usize>,
    /// Deferred synchronous fault recorded by a JIT slow-memory helper.
    pub(super) pending_fault: Option<Fault>,
    /// Last cross-vCPU TLB/IC shootdown epoch applied to this vCPU.
    pub(super) tlb_epoch: u64,
    /// Deferred `TLBI *IS` target epoch awaiting `DSB` completion (`0` = none).
    pub(super) pending_tlb_ack: u64,
    /// Optional ASID filter for `pending_tlb_ack` (`None` = wait for all vCPUs).
    pending_tlb_asid: Option<u16>,
    /// An interrupt was pending at the last poll.
    pub(super) irq: bool,
    /// Last virtual/physical timer output levels pushed to the GIC, so steady-state
    /// polls skip the GIC mutex unless a timer line changes.
    timer_state: [bool; 2],
    /// Virtual CPU feature profile (`-cpu`).
    pub profile: Profile,
    /// Virtual addresses where a debugger wants to halt.
    breakpoints: Arc<[u64]>,
    watchpoints: Arc<[Watchpoint]>,
    diag: Option<Box<Diagnostics>>,
    kvm: Option<Box<kvm::Vcpu>>,
}

const _: () = {
    assert!(std::mem::offset_of!(Cpu, arch) == 0);
    assert!(std::mem::offset_of!(Cpu, tlb) == 800);
};

impl Deref for Cpu {
    type Target = ArchState;

    #[inline]
    fn deref(&self) -> &ArchState {
        &self.arch
    }
}

impl DerefMut for Cpu {
    #[inline]
    fn deref_mut(&mut self) -> &mut ArchState {
        &mut self.arch
    }
}

impl Cpu {
    pub fn new(ram: Arc<Ram>, pc: u64, x0: u64) -> Self {
        let mut x = [0; 31];
        x[0] = x0;
        let ram_pages = ram.pages();
        let ram_code_epoch = ram.code_epoch_ptr();
        let excl_active_vcpus = ram.excl_active_vcpus_ptr();
        Self {
            arch: ArchState {
                x,
                sp: 0,
                pc,
                nzcv: 0,
                daif: 15,
                el: 1,
                sp_sel: true,
                illegal: false,
                _pad: [0; 3],
                fpcr: 0,
                fpsr: 0,
                vcpu_id: 0,
                v: [0; 32],
            },
            fetch_page: FetchPage::empty(),
            banked_sp: [0; 2],
            regime: Regime {
                sctlr: sysreg::SCTLR_RESET,
                ..Regime::default()
            },
            sys: Sys::default(),
            tlb: Tlb::new(ram_pages),
            decode_cache: DecodeCache::default(),
            jit: jit::JitState::default(),
            ram,
            ram_code_epoch,
            excl_active_vcpus,
            lse_slot: std::ptr::null(),
            exclusive: None,
            excl_held_slot: None,
            pending_fault: None,
            tlb_epoch: 0,
            pending_tlb_ack: 0,
            pending_tlb_asid: None,
            irq: false,
            timer_state: [false; 2],
            countdown: 0,
            profile: Profile::default(),
            instructions: 0,
            breakpoints: Arc::new([]),
            watchpoints: Arc::new([]),
            diag: None,
            kvm: None,
        }
    }

    #[inline]
    pub(super) fn invalidate_fetch(&mut self) {
        self.fetch_page.va = EMPTY_FETCH;
        self.jit.l1.invalidate();
    }

    /// Synchronizes `fetch_page` and `JitL1` with `ram.code_epoch()`, wiping
    /// cached translations only when a tracked code page was actually modified.
    #[inline]
    pub(super) fn sync_code_epoch(&mut self) {
        let epoch = self.ram.code_epoch();
        if self.jit.code_epoch != epoch {
            self.invalidate_fetch();
            self.jit.code_epoch = epoch;
            self.fetch_page.code_epoch = epoch;
        } else if self.fetch_page.va != EMPTY_FETCH && self.fetch_page.code_epoch != epoch {
            self.fetch_page.va = EMPTY_FETCH;
            self.fetch_page.code_epoch = epoch;
        }
    }

    /// Invalidates fetch/JIT L1 entries affected by a page-scoped `TLBI VAE1`.
    /// When `wide` is false (a single 4 KiB page) and no cached JIT entry lies on
    /// `va`'s 4 KiB page, `JitL1` stays completely warm across data-page TLBIs.
    #[inline]
    pub(super) fn invalidate_fetch_page(&mut self, va: u64, wide: bool) {
        if wide {
            self.invalidate_fetch();
            return;
        }
        let masked = va & 0x00ff_ffff_ffff_f000;
        if (self.fetch_page.va & 0x00ff_ffff_ffff_f000) == masked {
            self.fetch_page.va = EMPTY_FETCH;
        }
        self.jit.invalidate_page(va);
    }

    pub fn set_stats(&mut self, stats: Stats) {
        self.diag = Some(Box::new(Diagnostics::new(stats)));
    }

    #[inline]
    pub fn vcpu_index(&self) -> usize {
        self.arch.vcpu_id as usize
    }

    #[inline]
    pub fn reg(&self, r: u8) -> u64 {
        if r == 31 { 0 } else { self.x[r as usize] }
    }

    #[inline]
    pub fn set_reg(&mut self, r: u8, value: u64) {
        if r != 31 {
            self.x[r as usize] = value
        }
    }

    #[inline]
    pub fn reg_sp(&self, r: u8) -> u64 {
        if r == 31 { self.sp } else { self.x[r as usize] }
    }

    #[inline]
    pub fn set_reg_sp(&mut self, r: u8, value: u64) {
        if r == 31 {
            self.sp = value
        } else {
            self.x[r as usize] = value
        }
    }

    fn bank(el: u8, sp_sel: bool) -> usize {
        if sp_sel { el as usize } else { 0 }
    }

    /// Changes exception level and stack selection, swapping the banked SP.
    fn set_mode(&mut self, el: u8, sp_sel: bool) {
        let (old, new) = (
            Self::bank(self.arch.el, self.arch.sp_sel),
            Self::bank(el, sp_sel),
        );
        if old != new {
            self.banked_sp[old] = self.arch.sp;
            self.arch.sp = self.banked_sp[new];
        }
        if self.arch.el != el {
            self.fetch_page.va = EMPTY_FETCH;
        }
        (self.arch.el, self.arch.sp_sel) = (el, sp_sel);
    }

    /// SP_EL0 as seen from EL1 with SP_EL1 selected.
    fn sp_el0(&mut self) -> &mut u64 {
        if Self::bank(self.arch.el, self.arch.sp_sel) == 0 {
            &mut self.arch.sp
        } else {
            &mut self.banked_sp[0]
        }
    }

    #[inline]
    pub(super) fn set_pan(&mut self, pan: bool) {
        let old = self.regime.pan;
        self.regime.pan = pan;
        if pan && !old {
            self.tlb.flush_el1_data_if_needed();
        }
    }

    pub fn pstate(&self) -> u64 {
        (self.nzcv as u64) << 28
            | (self.regime.pan as u64) << 22
            | (self.illegal as u64) << 20
            | (self.daif as u64) << 6
            | (self.el as u64) << 2
            | self.sp_sel as u64
    }

    fn exception_return(&mut self) {
        let spsr = self.sys.spsr;
        let el = (spsr >> 2 & 3) as u8;
        let sp_sel = spsr & 1 != 0;
        self.nzcv = (spsr >> 28) as u8 & 15;
        self.daif = (spsr >> 6) as u8 & 15;
        if self.profile.has_pan() {
            self.set_pan(spsr >> 22 & 1 != 0);
        }
        self.exclusive = None;
        self.pc = self.sys.elr;
        // AArch32, a higher level, a reserved mode or EL0 with SP_EL1.
        if spsr & 0x10 != 0 || el > self.el || spsr & 2 != 0 || el == 0 && sp_sel {
            self.illegal = true;
        } else {
            self.illegal = spsr >> 20 & 1 != 0;
            self.set_mode(el, sp_sel);
        }
        if self.irq && self.arch.daif & MASK_I == 0 {
            self.countdown = 0;
        }
    }

    /// Enters EL1 at the vector for `offset` (0 synchronous, 0x80 IRQ).
    fn enter(&mut self, offset: u64, return_pc: u64) {
        let base = match (self.el, self.sp_sel) {
            (0, _) => 0x400,
            (_, true) => 0x200,
            (_, false) => 0,
        };
        self.sys.spsr = self.pstate();
        self.sys.elr = return_pc;
        self.set_mode(1, true);
        if self.profile.has_pan() && self.regime.sctlr & sysreg::SCTLR_SPAN == 0 {
            self.set_pan(true);
        }
        self.daif = 15;
        self.illegal = false;
        self.exclusive = None;
        self.pc = self.sys.vbar.wrapping_add(base + offset);
    }

    /// Takes the synchronous exception for `fault` raised at `self.pc`.
    fn exception(&mut self, fault: Fault) {
        let lower = self.el == 0;
        let mut return_pc = self.pc;
        let (class, iss) = match fault {
            Fault::Undefined => (0x00, 0),
            Fault::Svc(imm) => {
                return_pc = return_pc.wrapping_add(4);
                (0x15, imm as u64)
            }
            Fault::Brk(imm) => (0x3c, imm as u64),
            Fault::SystemTrap { key, rt, read } => {
                let key = key as u64;
                let (op0, op1) = (key >> 14, key >> 11 & 7);
                let (crn, crm, op2) = (key >> 7 & 15, key >> 3 & 15, key & 7);
                let iss = op0 << 20 | op2 << 17 | op1 << 14 | crn << 10 | crm << 1;
                (0x18, iss | (rt as u64) << 5 | read as u64)
            }
            Fault::WfiTrap { wfe } => (0x01, 1 << 24 | 0xe << 20 | wfe as u64),
            Fault::FpDisabled => (0x07, 1 << 24 | 0xe << 20),
            Fault::Abort {
                va,
                code,
                access,
                cache,
            } => {
                self.sys.far = va;
                let class = if access == Access::Fetch { 0x20 } else { 0x24 };
                let write = access == Access::Write || cache;
                (
                    class + !lower as u64,
                    code as u64 | (write as u64) << 6 | (cache as u64) << 8,
                )
            }
            Fault::PcAlignment => {
                self.sys.far = self.pc;
                (0x22, 0)
            }
            Fault::SpAlignment => (0x26, 0),
            Fault::IllegalState => (0x0e, 0),
            Fault::CpuOff
            | Fault::PowerOff
            | Fault::Reset
            | Fault::Unimplemented
            | Fault::Breakpoint
            | Fault::Watchpoint(_) => unreachable!(),
        };
        self.sys.esr = class << 26 | 1 << 25 | iss;
        if let Some(diag) = self.diag.as_deref_mut() {
            diag.taken[class as usize] += 1;
        }
        self.enter(0, return_pc);
    }

    /// Timer output levels: virtual, then physical.
    fn timer_lines(&self, now: u64) -> [bool; 2] {
        [self.sys.cntv, self.sys.cntp].map(|t| t.fired(now))
    }

    /// Applies any pending inner-shareable TLB or IC shootdowns broadcast by
    /// other vCPUs. Lock-free single atomic load in the steady state.
    #[inline]
    pub(super) fn sync_tlb(&mut self, board: &Board) {
        if self.tlb_epoch != board.tlb_epoch() {
            self.sync_tlb_slow(board);
        }
    }

    #[cold]
    fn sync_tlb_slow(&mut self, board: &Board) {
        let mut ops = [TlbOp::All; TLB_LOG];
        let (latest, count) = board.collect_tlbi(self.tlb_epoch, &mut ops);
        let mut flushed_all_tlb = false;
        match count {
            None => {
                self.tlb.flush();
                flushed_all_tlb = true;
                self.invalidate_fetch();
            }
            Some(n) => {
                let mut flush_all = false;
                for &op in &ops[..n] {
                    match op {
                        TlbOp::All => {
                            self.tlb.flush();
                            flushed_all_tlb = true;
                            flush_all = true;
                        }
                        TlbOp::Asid(asid) => {
                            if self.tlb.flush_asid(asid) {
                                flush_all = true;
                            }
                        }
                        TlbOp::Page { va, asid } => {
                            let wide = self.tlb.flush_page(va, asid);
                            if wide {
                                flush_all = true;
                            } else {
                                self.invalidate_fetch_page(va, false);
                            }
                        }
                        TlbOp::CodeSync => flush_all = true,
                        TlbOp::EvictWritePfn(pfn) => {
                            if let Some(page) = self.ram.page_ptr_by_pfn(pfn) {
                                self.tlb.evict_write_host_page(page, pfn);
                            }
                        }
                    }
                }
                if flush_all {
                    self.invalidate_fetch();
                }
            }
        }
        if flushed_all_tlb {
            board.set_low_has_global(self.vcpu_index(), false);
        }
        self.tlb_epoch = latest;
        board.ack_tlbi(self.vcpu_index(), latest);
    }

    /// Broadcasts an inner-shareable TLB maintenance op (already applied locally)
    /// and records it for completion at the next `DSB` (per Arm ARM D5.10.2).
    pub(super) fn queue_tlb_shootdown(&mut self, board: &Board, op: TlbOp) {
        if board.vcpus() <= 1 {
            return;
        }
        let me = self.vcpu_index();
        let target = board.broadcast_tlbi(op);
        if self.tlb_epoch + 1 == target {
            self.tlb_epoch = target;
            board.ack_tlbi(me, target);
        } else {
            self.sync_tlb(board);
        }
        let op_asid = match op {
            TlbOp::Asid(a) => Some(a),
            TlbOp::Page { va, asid: Some(a) } if (va >> 55 & 1) == 0 => Some(a),
            _ => None,
        };
        if self.pending_tlb_ack == 0 {
            self.pending_tlb_asid = op_asid;
        } else if self.pending_tlb_asid != op_asid {
            self.pending_tlb_asid = None;
        }
        self.pending_tlb_ack = target;
    }

    /// Waits for all deferred `TLBI *IS` shootdowns queued by this vCPU to be
    /// observed by relevant sibling vCPUs, draining incoming shootdowns to
    /// prevent deadlock.
    #[inline]
    pub(super) fn wait_pending_tlbi(&mut self, board: &Board) {
        if self.pending_tlb_ack != 0 {
            self.wait_pending_tlbi_slow(board);
        }
    }

    #[cold]
    fn wait_pending_tlbi_slow(&mut self, board: &Board) {
        let target = self.pending_tlb_ack;
        let asid_filter = self.pending_tlb_asid;
        self.pending_tlb_ack = 0;
        self.pending_tlb_asid = None;
        self.wait_tlb_ack(board, target, asid_filter);
    }

    fn wait_tlb_ack(&mut self, board: &Board, target: u64, asid_filter: Option<u16>) {
        let me = self.vcpu_index();
        let mut spins = 0u32;
        while !board.all_vcpus_acked_for(me, target, asid_filter) {
            self.sync_tlb(board);
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Broadcasts an inner-shareable TLB/IC maintenance op (already applied
    /// locally) and waits synchronously for all other online, non-sleeping
    /// vCPUs to observe it while draining incoming shootdowns.
    pub(super) fn shootdown_tlb(&mut self, board: &Board, op: TlbOp) {
        if board.vcpus() <= 1 {
            return;
        }
        let me = self.vcpu_index();
        let target = board.broadcast_tlbi(op);
        if self.tlb_epoch + 1 == target {
            self.tlb_epoch = target;
            board.ack_tlbi(me, target);
        } else {
            self.sync_tlb(board);
        }
        // Any previously deferred TLBIs have epoch < target, so waiting on
        // `target` for all vCPUs completes them too.
        self.pending_tlb_ack = 0;
        self.pending_tlb_asid = None;
        self.wait_tlb_ack(board, target, None);
    }

    /// Releases this vCPU's warm `LDXR` holder bit if no exclusive reservation
    /// is currently live (called lazily on `poll`, `WFI`, and vCPU exit so hot
    /// LL/SC loops never bounce holder bits while idle buckets return to fast LSE).
    #[inline]
    pub(super) fn release_idle_excl_holder(&mut self) {
        if self.exclusive.is_none()
            && let Some(slot) = self.excl_held_slot.take()
        {
            self.ram
                .excl_release_holder(slot, self.vcpu_index(), self.profile.has_lse());
        }
    }

    fn poll(&mut self, board: &Board) {
        self.countdown = POLL_INTERVAL;
        self.release_idle_excl_holder();
        self.sync_tlb(board);
        let now = board.clock.now();
        let el = self.arch.el;
        let pc = self.arch.pc;
        if self
            .diag
            .as_deref_mut()
            .is_some_and(|diag| diag.stats.sample(now, el, pc))
        {
            self.report(board, now);
        }
        let vcpu = self.vcpu_index();
        let lines = self.timer_lines(now);
        if lines != self.timer_state {
            self.timer_state = lines;
            board.set_timers(vcpu, lines[0], lines[1]);
        }
        board.poll();
        self.irq = board.irq_pending(vcpu);
        self.sync_reclaim(board);
        self.sync_code_epoch();
    }

    /// Drops links to JIT code that other vCPUs agreed to reclaim.
    fn sync_reclaim(&mut self, board: &Board) {
        let reclaim = board.jit.reclaim_epoch();
        if self.jit.reclaim_epoch != reclaim {
            self.jit.l1.invalidate();
            self.jit.reclaim_epoch = reclaim;
            board.jit.ack_reclaim(self.vcpu_index(), reclaim);
        }
    }

    /// Ends a [`Board::set_sleeping`] period, catching up with the shootdowns
    /// and code reclamation that did not wait for this vCPU.
    fn leave_sleep(&mut self, board: &Board) {
        board.set_sleeping(self.vcpu_index(), false);
        self.sync_tlb(board);
        self.sync_reclaim(board);
    }

    /// Formats the counter line for `ARMEMU_STATS`.
    #[cold]
    fn format_counters(&self, diag: &Diagnostics, board: &Board) -> String {
        let (jit_n, jit_ms, jit_kb) = board.jit.stats();
        let fb = &diag.fb_kinds;
        let mut counters = String::with_capacity(384);
        let _ = write!(
            counters,
            "insns={} waits={} irqs={} jit={jit_n}({jit_ms}ms,{jit_kb}KiB) jex={} jl1m={} jfb={} t0={} fb=[vld={},fp={},simd={},excl={},lse={},bar={},sys={},msr={},exc={},wfi={},hnt={},oth={}] {:?}",
            self.instructions,
            diag.waits,
            diag.taken[64],
            diag.jit_execs,
            diag.jit_l1_misses,
            diag.jit_fallbacks,
            diag.t0_steps,
            fb[0],
            fb[1],
            fb[2],
            fb[3],
            fb[4],
            fb[5],
            fb[6],
            fb[7],
            fb[8],
            fb[9],
            fb[10],
            fb[11],
            self.tlb.counts,
        );
        for (class, &count) in diag.taken[..64].iter().enumerate() {
            if count != 0 {
                let _ = write!(counters, " ec{class:02x}={count}");
            }
        }
        if let Some(kvm) = &self.kvm {
            counters.push_str(&kvm.counters());
        }
        counters
    }

    /// Writes the counters to the statistics log: instructions, waits,
    /// interrupts, TLB slow paths, then exceptions by class.
    #[cold]
    fn report(&mut self, board: &Board, now: u64) {
        if let Some(diag) = self.diag.as_deref() {
            let counters = self.format_counters(diag, board);
            if let Some(diag) = self.diag.as_deref_mut() {
                diag.stats.write(now, &counters);
            }
        }
    }

    #[cold]
    fn report_final(&mut self, board: &Board) {
        if let Some(diag) = self.diag.as_deref() {
            let counters = self.format_counters(diag, board);
            if let Some(diag) = self.diag.as_deref_mut() {
                diag.stats.write_final(&counters);
            }
        }
    }

    /// Sleeps until an interrupt is pending or a timer can fire.
    fn wait(&mut self, board: &Board) {
        if let Some(diag) = self.diag.as_deref_mut() {
            diag.waits += 1;
        }
        let vcpu = self.vcpu_index();
        self.wait_pending_tlbi(board);
        loop {
            self.poll(board);
            if self.irq || board.is_stopped() || board.holds(vcpu) {
                // Deliver a waking interrupt, halt or exit before running more instructions.
                self.countdown = 0;
                return;
            }
            let now = board.clock.now();
            // A timer that has fired without raising an interrupt is masked
            // in the GIC. It is no deadline, or this loop would spin.
            let deadline = [self.sys.cntv, self.sys.cntp]
                .iter()
                .filter(|t| t.control & 3 == 1 && !t.fired(now))
                .map(|t| t.compare.wrapping_sub(now))
                .min();
            // Mark sleeping before parking so cross-vCPU TLBI shootdowns and
            // W^X code-cache reclamation do not wait on a parked vCPU.
            // (`Board::set_sleeping` also updates `JitCache::set_vcpu_active`.)
            board.set_sleeping(vcpu, true);
            self.sync_tlb(board);
            if board.irq_pending(vcpu) || board.is_stopped() {
                self.leave_sleep(board);
                self.irq = board.irq_pending(vcpu);
                self.countdown = 0;
                return;
            }
            board.wait(deadline.map(|ticks| {
                std::time::Duration::from_nanos(ticks.saturating_mul(1_000_000_000 / TIMER_HZ))
            }));
            self.leave_sleep(board);
        }
    }

    #[cold]
    fn handle_fault(&mut self, board: &Board, fault: Fault) -> Result<(), Stop> {
        match fault {
            Fault::CpuOff => Err(Stop::CpuOff),
            Fault::PowerOff => Err(Stop::PowerOff),
            Fault::Reset => Err(Stop::Reset),
            Fault::Breakpoint | Fault::Watchpoint(_) => {
                let watchpoint = match fault {
                    Fault::Watchpoint(watchpoint) => Some(watchpoint),
                    _ => None,
                };
                if let Some(debugger) = board.debugger() {
                    debugger.trap(self.vcpu_index(), watchpoint);
                }
                // Let the run loop halt this vCPU.
                self.countdown = 0;
                Ok(())
            }
            Fault::Unimplemented => {
                let word = self.fetch_word(board).unwrap_or(0);
                Err(Stop::Unimplemented { word, pc: self.pc })
            }
            fault => {
                self.exception(fault);
                Ok(())
            }
        }
    }

    /// Executes one instruction, taking any exception it raises.
    #[cfg(test)]
    #[inline]
    fn step(&mut self, board: &Board) -> Result<(), Stop> {
        let result = if self.illegal {
            Err(Fault::IllegalState)
        } else if self.pc & 3 != 0 {
            Err(Fault::PcAlignment)
        } else {
            let pc = self.arch.pc;
            let user = self.arch.el == 0;
            let insn = if (pc & !4095) == self.fetch_page.va
                && self.fetch_page.user == user
                && self.fetch_page.code_epoch == self.ram.code_epoch()
            {
                // SAFETY: `fetch_page.insns` holds 1024 decoded Insn entries in `decode_cache`.
                Ok(unsafe { *self.fetch_page.insns.add(((pc & 4095) >> 2) as usize) })
            } else {
                self.fetch_insn_slow(board)
            };
            insn.and_then(|insn| self.execute(board, insn))
        };
        match result {
            Ok(()) => Ok(()),
            Err(fault) => self.handle_fault(board, fault),
        }
    }

    /// Runs until the guest powers off, turns off this vCPU, or hits an
    /// unimplemented instruction.
    pub fn run(&mut self, board: &Board) -> Stop {
        let vcpu = self.vcpu_index();
        self.tlb_epoch = board.register_vcpu(vcpu);
        board.set_active_asid(vcpu, self.regime.asid());
        self.lse_slot = board.lse_slot_ptr(vcpu);
        self.adopt_traps(board);
        let stop = self.run_loop(board);
        self.lse_slot = std::ptr::null();
        self.exclusive = None;
        self.release_idle_excl_holder();
        self.wait_pending_tlbi(board);
        self.report_final(board);
        if self.timer_state != [false; 2] {
            self.timer_state = [false; 2];
            board.set_timers(vcpu, false, false);
        }
        board.unregister_vcpu(vcpu);
        if stop == Stop::CpuOff {
            board.cpu_off(vcpu);
        }
        stop
    }

    #[inline]
    fn jit_flags(&self) -> u8 {
        let user = self.arch.el == 0;
        let sp_align = (self.regime.sctlr >> if user { 4 } else { 3 }) & 1 != 0;
        let fp_ok = matches!(((self.sys.cpacr >> 20) & 3, self.arch.el), (3, _) | (1, 1));
        let dze = self.regime.sctlr & sysreg::SCTLR_DZE != 0;
        let el0_vct = self.sys.cntkctl & 2 != 0;
        (u8::from(user) * jit::FLAG_USER)
            | (u8::from(sp_align) * jit::FLAG_SP_ALIGN)
            | (u8::from(fp_ok) * jit::FLAG_FP_ENABLED)
            | (u8::from(self.arch.sp_sel) * jit::FLAG_SP_SEL)
            | (u8::from(self.profile.has_lse()) * jit::FLAG_LSE)
            | (u8::from(dze) * jit::FLAG_DZE)
            | (u8::from(self.profile.has_crypto()) * jit::FLAG_CRYPTO)
            | (u8::from(el0_vct) * jit::FLAG_EL0_VCT)
    }

    /// Marks `pfn` as a tracked code page and evicts matching Write-TLB entries
    /// locally and across sibling online vCPUs on SMP before instruction decode.
    pub(super) fn ensure_code_page_marked(&mut self, board: &Board, page: *mut u8, pfn: usize) {
        let was_marked = self.ram.mark_code_page(pfn);
        self.tlb.evict_write_host_page(page, pfn);
        if !was_marked {
            self.shootdown_tlb(board, TlbOp::EvictWritePfn(pfn));
        }
    }

    /// Looks up or decodes the 4 KiB RAM page at `page`, guaranteeing that any
    /// `0 -> 1` code-page mark broadcasts `TlbOp::EvictWritePfn` before decoding.
    ///
    /// # Safety
    /// `page` must point to a valid 4 KiB page inside `self.ram`.
    pub(super) unsafe fn decode_page(
        &mut self,
        board: &Board,
        page: *mut u8,
    ) -> (*const decode::Insn, u64, u64) {
        let pfn = self.ram.pfn_of_host_ptr(page);
        if let Some(hit) = self.decode_cache.lookup(&self.ram, pfn) {
            return hit;
        }
        self.ensure_code_page_marked(board, page, pfn);
        // SAFETY: `page` is a valid 4 KiB page inside `self.ram` matching `pfn`,
        // and `ensure_code_page_marked` just marked `pfn` and shot down remote Write-TLBs.
        let (arc, code_epoch, page_epoch, _) =
            unsafe { self.decode_cache.refill(&self.ram, page, pfn) };
        (arc.as_ptr(), code_epoch, page_epoch)
    }

    /// Like [`Self::decode_page`], returning an [`Arc`] clone of the decoded page
    /// together with `(code_epoch, page_epoch, ic_all_epoch)` for a RAM PFN.
    pub(super) fn decode_page_arc(
        &mut self,
        board: &Board,
        pfn: usize,
    ) -> (Arc<[decode::Insn; 1024]>, u64, u64, u64) {
        let page = self.ram.page_ptr_by_pfn(pfn).expect("fetch TLB RAM page");
        if let Some(hit) = self.decode_cache.lookup_arc(&self.ram, pfn) {
            return hit;
        }
        // A refill can evict the page backing the raw fetch pointer, even
        // when the caller only needs a decoded page for compilation.
        self.fetch_page.va = EMPTY_FETCH;
        self.ensure_code_page_marked(board, page, pfn);
        // SAFETY: `page` is a valid 4 KiB page inside `self.ram` matching `pfn`,
        // and `ensure_code_page_marked` just marked `pfn` and shot down remote Write-TLBs.
        unsafe { self.decode_cache.refill(&self.ram, page, pfn) }
    }

    /// Resolves a JIT L1 miss against the shared `board.jit` cache or compiles
    /// the intra-page region once `pc` crosses the hotness threshold.
    #[cold]
    fn jit_lookup_or_compile(&mut self, board: &Board, pc: u64) -> JitLookup {
        let user = self.arch.el == 0;
        let flags = self.jit_flags();
        let page_va = pc & !4095;
        let start_idx = ((pc & 4095) >> 2) as usize;

        // Fast skip for unlifted instructions when the decoded page is already active.
        if page_va == self.fetch_page.va
            && self.fetch_page.user == user
            && self.fetch_page.code_epoch == self.ram.code_epoch()
        {
            // SAFETY: `fetch_page.insns` points to 1024 decoded entries in `decode_cache`.
            let insn = unsafe { *self.fetch_page.insns.add(start_idx) };
            if !jit::is_lifted(insn, flags) {
                return JitLookup::Unlifted;
            }
        }

        let page = if let Some(host) = self.tlb.lookup(page_va, Access::Fetch, user) {
            host
        } else {
            match self.resolve(board, pc, Access::Fetch, user) {
                Ok(Ok(host)) => host.wrapping_sub((pc & 4095) as usize),
                _ => return JitLookup::Unlifted,
            }
        };
        let pfn = self.ram.pfn_of_host_ptr(page);
        let pa = self.ram.pa_of_host_ptr(page) + (pc & 4095);
        if let Some((func, epoch, tier)) = board.jit.lookup_tier(&self.ram, pa, flags) {
            self.tlb.evict_write_host_page(page, pfn);
            if self.jit.code_epoch != epoch {
                self.invalidate_fetch();
                self.jit.code_epoch = epoch;
            }
            self.jit
                .l1
                .insert(pc, flags, board.jit.rx_base(), func, tier);
            return JitLookup::Hit(func, tier);
        }
        if self.jit.mode == jit::JitMode::Async {
            let ready = if self.jit.no_t1 {
                self.jit.bump_hot(pc)
            } else {
                self.jit.bump_t1_hot(pc)
            };
            if !ready {
                return JitLookup::Cold;
            }
        }
        let (insns_arc, code_epoch, page_epoch, ic_all) = self.decode_page_arc(board, pfn);
        self.fetch_page = FetchPage {
            va: page_va,
            user,
            code_epoch,
            insns: insns_arc.as_ptr(),
        };
        if self.jit.mode == jit::JitMode::T1Sync {
            if !jit::t1_is_lifted(insns_arc[start_idx], flags) {
                return JitLookup::Unlifted;
            }
            return self.compile_t1_sync(
                board, pc, pa, flags, pfn, code_epoch, page_epoch, ic_all, start_idx, &insns_arc,
            );
        }
        if !jit::is_lifted(insns_arc[start_idx], flags) {
            return JitLookup::Unlifted;
        }
        if self.jit.mode == jit::JitMode::Async {
            if !self.jit.no_t1 && jit::t1_is_lifted(insns_arc[start_idx], flags) {
                return self.compile_t1_sync(
                    board, pc, pa, flags, pfn, code_epoch, page_epoch, ic_all, start_idx,
                    &insns_arc,
                );
            }
            board.jit.enqueue(jit::CompileJob {
                phys_addr: pa,
                flags,
                pfn,
                page_epoch,
                ic_all_epoch: ic_all,
                start_idx,
                insns: insns_arc,
            });
            return JitLookup::Cold;
        }
        let t0 = std::time::Instant::now();
        let tramp = board.jit.t1_trampolines();
        let Some(code) = self.jit.compiler().compile_region(
            &insns_arc,
            start_idx,
            flags,
            tramp.link_direct,
            tramp.enter_t1,
        ) else {
            return JitLookup::Unlifted;
        };
        board.jit.record_compile_ns(t0.elapsed().as_nanos() as u64);
        if !self.ram.is_code_page(pfn)
            || self.ram.page_epoch(pfn) != page_epoch
            || self.ram.ic_all_epoch() != ic_all
        {
            return JitLookup::Cold;
        }
        let Some(func) = board.jit.publish(pa, flags, pfn, page_epoch, ic_all, code) else {
            return JitLookup::Cold;
        };
        if self.jit.code_epoch != code_epoch {
            self.invalidate_fetch();
            self.jit.code_epoch = code_epoch;
        }
        self.jit.l1.insert(pc, flags, board.jit.rx_base(), func, 2);
        JitLookup::Hit(func, 2)
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn compile_t1_sync(
        &mut self,
        board: &Board,
        pc: u64,
        pa: u64,
        flags: u8,
        pfn: usize,
        code_epoch: u64,
        page_epoch: u64,
        ic_all: u64,
        start_idx: usize,
        insns: &[decode::Insn; 1024],
    ) -> JitLookup {
        let t0 = std::time::Instant::now();
        let tramp = board.jit.t1_trampolines();
        let promote_slot = (self.jit.mode == jit::JitMode::Async)
            .then_some((((pa >> 2) ^ (pa >> 14)) as usize) & (jit::T1_HITS_SLOTS - 1));
        let Some((code, tramp_relocs, promotable)) =
            self.jit
                .t1_compiler()
                .compile_block_meta(insns, start_idx, flags, tramp, promote_slot)
        else {
            return JitLookup::Unlifted;
        };
        board.jit.record_compile_ns(t0.elapsed().as_nanos() as u64);
        if !self.ram.is_code_page(pfn)
            || self.ram.page_epoch(pfn) != page_epoch
            || self.ram.ic_all_epoch() != ic_all
        {
            return JitLookup::Cold;
        }
        let Some((func, actual_tier)) = board.jit.publish_tier_promotable(
            pa,
            flags,
            pfn,
            page_epoch,
            ic_all,
            code,
            tramp_relocs,
            1,
            promotable,
        ) else {
            return JitLookup::Cold;
        };
        if self.jit.code_epoch != code_epoch {
            self.invalidate_fetch();
            self.jit.code_epoch = code_epoch;
        }
        self.jit
            .l1
            .insert(pc, flags, board.jit.rx_base(), func, actual_tier);
        JitLookup::Hit(func, actual_tier)
    }

    #[cold]
    fn record_fallback_kind(diag: &mut Diagnostics, insn: decode::Insn) {
        let stats = &mut diag.stats;
        let idx = match insn {
            decode::Insn::Load { .. }
            | decode::Insn::Store { .. }
            | decode::Insn::LoadPair { .. }
            | decode::Insn::StorePair { .. } => 0,
            decode::Insn::FpUnary { op, double, .. } => {
                let tag = match (op, double) {
                    (decode::FpUnary::Mov, false) => "fp:fmov.s",
                    (decode::FpUnary::Mov, true) => "fp:fmov.d",
                    (decode::FpUnary::Abs, false) => "fp:fabs.s",
                    (decode::FpUnary::Abs, true) => "fp:fabs.d",
                    (decode::FpUnary::Neg, false) => "fp:fneg.s",
                    (decode::FpUnary::Neg, true) => "fp:fneg.d",
                    (decode::FpUnary::Sqrt, false) => "fp:fsqrt.s",
                    (decode::FpUnary::Sqrt, true) => "fp:fsqrt.d",
                    (_, false) => "fp:frint.s",
                    (_, true) => "fp:frint.d",
                };
                stats.record_fb_op(tag, 0);
                1
            }
            decode::Insn::FpBinary { op, double, .. } => {
                let tag = match (op, double) {
                    (decode::FpBinary::Add, false) => "fp:fadd.s",
                    (decode::FpBinary::Add, true) => "fp:fadd.d",
                    (decode::FpBinary::Sub, false) => "fp:fsub.s",
                    (decode::FpBinary::Sub, true) => "fp:fsub.d",
                    (decode::FpBinary::Mul, false) => "fp:fmul.s",
                    (decode::FpBinary::Mul, true) => "fp:fmul.d",
                    (decode::FpBinary::NegMul, false) => "fp:fnmul.s",
                    (decode::FpBinary::NegMul, true) => "fp:fnmul.d",
                    (decode::FpBinary::Div, false) => "fp:fdiv.s",
                    (decode::FpBinary::Div, true) => "fp:fdiv.d",
                    (decode::FpBinary::Max, _) => "fp:fmax",
                    (decode::FpBinary::Min, _) => "fp:fmin",
                    (decode::FpBinary::MaxNum, _) => "fp:fmaxnm",
                    (decode::FpBinary::MinNum, _) => "fp:fminnm",
                };
                stats.record_fb_op(tag, 0);
                1
            }
            decode::Insn::FpMulAdd { double, .. } => {
                stats.record_fb_op(if double { "fp:fmadd.d" } else { "fp:fmadd.s" }, 0);
                1
            }
            decode::Insn::FpCompare { double, .. } => {
                stats.record_fb_op(if double { "fp:fcmp.d" } else { "fp:fcmp.s" }, 0);
                1
            }
            decode::Insn::FpCondCompare { .. } => {
                stats.record_fb_op("fp:fccmp", 0);
                1
            }
            decode::Insn::FpCondSelect { .. } => {
                stats.record_fb_op("fp:fcsel", 0);
                1
            }
            decode::Insn::FpImm { .. } => {
                stats.record_fb_op("fp:fmov.imm", 0);
                1
            }
            decode::Insn::FpConvert { .. } => {
                stats.record_fb_op("fp:fcvt", 0);
                1
            }
            decode::Insn::FpToInt { .. } => {
                stats.record_fb_op("fp:fcvti", 0);
                1
            }
            decode::Insn::IntToFp { .. } => {
                stats.record_fb_op("fp:icvtf", 0);
                1
            }
            decode::Insn::FpMoveGeneral { .. } => {
                stats.record_fb_op("fp:fmov.gpr", 0);
                1
            }
            decode::Insn::Simd(word) => {
                let (tag, masked) = simd::classify(word);
                stats.record_fb_op(tag, masked);
                2
            }
            decode::Insn::LoadExclusive { .. }
            | decode::Insn::StoreExclusive { .. }
            | decode::Insn::Clrex => 3,
            decode::Insn::Cas { .. } | decode::Insn::Atomic { .. } => 4,
            decode::Insn::Barrier(_) => 5,
            decode::Insn::System { key, read, .. } => {
                stats.record_fb_op(if read { "sys:mrs" } else { "sys:msr" }, key as u32);
                6
            }
            decode::Insn::MsrImm { .. } => 7,
            decode::Insn::Svc(_)
            | decode::Insn::Hvc(_)
            | decode::Insn::Smc(_)
            | decode::Insn::Brk(_)
            | decode::Insn::Eret => 8,
            decode::Insn::Wfi => 9,
            decode::Insn::Hint(_) => 10,
            _ => 11,
        };
        diag.fb_kinds[idx] += 1;
    }

    #[inline]
    fn step_t0(&mut self, board: &Board) -> Result<(), Stop> {
        self.countdown -= 1;
        self.instructions += 1;
        if let Some(diag) = self.diag.as_deref_mut() {
            diag.t0_steps += 1;
        }
        let pc = self.arch.pc;
        let result = if !self.arch.illegal && (pc & 3) == 0 {
            let user = self.arch.el == 0;
            let insn = if (pc & !4095) == self.fetch_page.va
                && self.fetch_page.user == user
                && self.fetch_page.code_epoch == self.ram.code_epoch()
            {
                // SAFETY: `fetch_page.insns` points to 1024 decoded entries in `decode_cache`.
                Ok(unsafe { *self.fetch_page.insns.add(((pc & 4095) >> 2) as usize) })
            } else {
                self.fetch_insn_slow(board)
            };
            match insn {
                Ok(insn) => {
                    if self.diag.is_some()
                        && self.jit.mode != jit::JitMode::Off
                        && !jit::is_lifted(insn, self.jit_flags())
                    {
                        Self::record_fallback_kind(self.diag.as_deref_mut().unwrap(), insn);
                    }
                    self.execute(board, insn)
                }
                Err(fault) => Err(fault),
            }
        } else if self.arch.illegal {
            Err(Fault::IllegalState)
        } else {
            Err(Fault::PcAlignment)
        };
        if let Err(fault) = result {
            self.handle_fault(board, fault)
        } else {
            Ok(())
        }
    }

    #[cold]
    fn finish_stop(board: &Board, stop: Stop) -> Stop {
        if stop != Stop::CpuOff {
            board.request_stop(stop.clone());
        }
        stop
    }

    fn run_loop(&mut self, board: &Board) -> Stop {
        loop {
            self.poll(board);
            if board.is_stopped() {
                return Stop::PowerOff;
            }
            if board.holds(self.vcpu_index()) {
                if let Err(stop) = self.hold(board) {
                    return Self::finish_stop(board, stop);
                }
                continue;
            }
            if self.irq && self.daif & MASK_I == 0 {
                if board.irq_pending(self.vcpu_index()) {
                    if let Some(diag) = self.diag.as_deref_mut() {
                        diag.taken[64] += 1;
                    }
                    self.enter(0x80, self.pc);
                }
                self.irq = false;
            }
            if self.jit.mode != jit::JitMode::Off {
                while self.countdown > 0 {
                    let pc = self.arch.pc;
                    if !self.arch.illegal && (pc & 3) == 0 {
                        let flags = self.jit_flags();
                        let lookup = if let Some((f, tier)) = self.jit.l1.lookup(pc, flags) {
                            JitLookup::Hit(f, tier)
                        } else {
                            if let Some(diag) = self.diag.as_deref_mut() {
                                diag.jit_l1_misses += 1;
                            }
                            self.jit_lookup_or_compile(board, pc)
                        };
                        match lookup {
                            JitLookup::Hit(f, tier) => {
                                self.tlb.service_pending_grow();
                                if let Some(diag) = self.diag.as_deref_mut() {
                                    diag.jit_execs += 1;
                                }
                                let cd_before = self.countdown;
                                let hardware = if self.kvm.is_some()
                                    && (self.countdown == POLL_INTERVAL
                                        || self.jit.mode != jit::JitMode::Async)
                                    && let Some(mut v) = self.kvm.take()
                                {
                                    let result = v.dispatch(self, board, tier);
                                    self.kvm = Some(v);
                                    match result {
                                        Ok(status) => status,
                                        Err(e) => {
                                            return Self::finish_stop(
                                                board,
                                                Stop::Accelerator(e.to_string()),
                                            );
                                        }
                                    }
                                } else {
                                    None
                                };
                                // SAFETY: `f` lives in `board.jit`'s RX arena: T1 uses the
                                // zero-prologue persistent frame via `enter_t1`, T2 uses `JitFn`.
                                let status = hardware.unwrap_or_else(|| unsafe {
                                    if tier == 1 {
                                        let enter = jit::enter_t1_addr_to_fn(
                                            board.jit.t1_trampolines().enter_t1,
                                        );
                                        enter(self as *mut Cpu, board as *const Board, f as usize)
                                    } else {
                                        f(self as *mut Cpu, board as *const Board)
                                    }
                                });
                                self.instructions += (cd_before - self.countdown) as u64;
                                match status {
                                    jit::EXIT_CONTINUE => {
                                        if board.is_stopped() {
                                            return Stop::PowerOff;
                                        }
                                        continue;
                                    }
                                    jit::EXIT_IRQ_YIELD => {
                                        self.countdown = 0;
                                        if board.is_stopped() {
                                            return Stop::PowerOff;
                                        }
                                        break;
                                    }
                                    jit::EXIT_FAULT | jit::EXIT_SP_ALIGN => {
                                        let fault = if status == jit::EXIT_SP_ALIGN {
                                            Fault::SpAlignment
                                        } else {
                                            self.pending_fault
                                                .take()
                                                .expect("JIT fault exit without pending fault")
                                        };
                                        if let Err(stop) = self.handle_fault(board, fault) {
                                            return Self::finish_stop(board, stop);
                                        }
                                        if board.is_stopped() {
                                            return Stop::PowerOff;
                                        }
                                        continue;
                                    }
                                    _ => {
                                        // `EXIT_FALLBACK`: execute the non-lifted instruction in T0.
                                        if let Some(diag) = self.diag.as_deref_mut() {
                                            diag.jit_fallbacks += 1;
                                        }
                                        if self.countdown <= 0 {
                                            break;
                                        }
                                    }
                                }
                            }
                            JitLookup::Cold => {
                                // Run the cold basic block in T0 until the next control-flow
                                // change or page boundary so straight-line instructions never
                                // probe the shared JIT cache or trigger overlapping compiles.
                                let page = pc & !4095;
                                loop {
                                    let prev_pc = self.arch.pc;
                                    if let Err(stop) = self.step_t0(board) {
                                        return Self::finish_stop(board, stop);
                                    }
                                    let next_pc = self.arch.pc;
                                    if self.countdown <= 0
                                        || next_pc != prev_pc.wrapping_add(4)
                                        || (next_pc & !4095) != page
                                    {
                                        break;
                                    }
                                }
                                continue;
                            }
                            JitLookup::Unlifted => (),
                        }
                    }
                    if let Err(stop) = self.step_t0(board) {
                        return Self::finish_stop(board, stop);
                    }
                }
                continue;
            }
            // T0-only fallback loop (`ARMEMU_DEBUG=nojit`).
            while self.countdown > 0 {
                if let Err(stop) = self.step_t0(board) {
                    return Self::finish_stop(board, stop);
                }
            }
        }
    }
}

/// Runs vCPU 0 on the calling thread and manages secondary vCPU threads
/// (`1..board.vcpus()`) powered on/off via PSCI until the machine stops.
/// Returns `(stop_reason, total_instructions_across_vcpus)`.
pub fn run_machine(
    board: &Arc<Board>,
    entry: u64,
    tree: u64,
    profile: Profile,
    stats: Option<Stats>,
    accelerators: Vec<kvm::Vcpu>,
) -> (Stop, u64) {
    let vcpus = board.vcpus();
    let total = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|scope| {
        let mut accelerators = accelerators.into_iter().map(Box::new);
        let mut primary = accelerators.next();
        for id in 1..vcpus {
            let mut accelerator = accelerators.next();
            let b = Arc::clone(board);
            let total_ref = &total;
            scope.spawn(move || {
                while let Some(start) = b.wait_for_cpu_on(id) {
                    let mut cpu = Cpu::new(Arc::clone(&b.ram), start.entry, start.context);
                    cpu.arch.vcpu_id = id as u64;
                    cpu.profile = profile;
                    cpu.kvm = accelerator.take();
                    let stop = cpu.run(&b);
                    accelerator = cpu.kvm.take();
                    if let Some(v) = &mut accelerator {
                        v.restart()
                    }
                    total_ref.fetch_add(cpu.instructions, std::sync::atomic::Ordering::Relaxed);
                    if stop != Stop::CpuOff || b.is_stopped() {
                        break;
                    }
                }
            });
        }

        let mut cpu0 = Cpu::new(Arc::clone(&board.ram), entry, tree);
        cpu0.profile = profile;
        if let Some(s) = stats {
            cpu0.set_stats(s);
        }
        loop {
            cpu0.kvm = primary.take();
            let stop = cpu0.run(board);
            primary = cpu0.kvm.take();
            if let Some(v) = &mut primary {
                v.restart()
            }
            total.fetch_add(cpu0.instructions, std::sync::atomic::Ordering::Relaxed);
            if stop != Stop::CpuOff || board.is_stopped() {
                break;
            }
            let Some(start) = board.wait_for_cpu_on(0) else {
                break;
            };
            let diag = cpu0.diag.take();
            cpu0 = Cpu::new(Arc::clone(&board.ram), start.entry, start.context);
            cpu0.profile = profile;
            cpu0.diag = diag;
        }
        if !board.is_stopped() {
            board.request_stop(Stop::PowerOff);
        }
    });
    let stop = board.take_stop().unwrap_or(Stop::PowerOff);
    (stop, total.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A CPU at EL1 and a board with RAM at 1 GiB.
    pub fn machine() -> (Cpu, Board) {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Board::new(Arc::clone(&ram), 1, None);
        (Cpu::new(ram, 0x4000_0000, 0), board)
    }

    /// Places `words` at the PC and executes them in order.
    pub fn run(cpu: &mut Cpu, board: &Board, words: &[u32]) {
        for (i, word) in words.iter().enumerate() {
            let pa = cpu.pc + 4 * i as u64;
            board.ram.write_bytes(pa, &word.to_le_bytes()).unwrap();
        }
        for _ in words {
            cpu.step(board).unwrap();
        }
    }

    #[test]
    fn poll_and_non_code_mmio_preserve_jit_l1() {
        let (mut cpu, board) = machine();
        let pa = 0x4000_0000u64;
        // Compile a tiny lifted function (`add x0, x0, #1; ret`) and insert it into JitL1.
        board
            .ram
            .write_bytes(pa, &0x9100_0400u32.to_le_bytes())
            .unwrap();
        board
            .ram
            .write_bytes(pa + 4, &0xd65f_03c0u32.to_le_bytes())
            .unwrap();
        let mut compiler = jit::Compiler::default();
        let mut insns = [decode::decode(0xd503_201f); 1024];
        insns[0] = decode::decode(0x9100_0400); // add x0, x0, #1
        insns[1] = decode::decode(0xd65f_03c0); // ret
        let code = compiler.compile_region(&insns, 0, 0, 0, 0).unwrap();
        let pfn = board.ram.pfn(pa).unwrap();
        let f = board
            .jit
            .publish(
                pa,
                0,
                pfn,
                board.ram.page_epoch(pfn),
                board.ram.ic_all_epoch(),
                code,
            )
            .unwrap();
        cpu.sync_code_epoch();
        cpu.jit.l1.insert(pa, 0, board.jit.rx_base(), f, 2);
        // Simulate an empty `fetch_page` with a stale `code_epoch` (e.g. after TLBI/TTBR0).
        cpu.fetch_page.va = EMPTY_FETCH;
        cpu.fetch_page.code_epoch = 0;

        // `poll()` must not wipe `JitL1` when `ram.code_epoch()` has not advanced.
        let epoch_before = cpu.jit.l1.epoch();
        cpu.poll(&board);
        assert_eq!(cpu.jit.l1.epoch(), epoch_before);
        assert!(cpu.jit.l1.lookup(pa, 0).is_some());

        // A non-code MMIO write (PL011 UART DR) must also leave `JitL1` intact.
        cpu.store(&board, 0x0900_0000, 4, b'A' as u128, false)
            .unwrap();
        assert_eq!(cpu.jit.l1.epoch(), epoch_before);
        assert!(cpu.jit.l1.lookup(pa, 0).is_some());

        // Invalidating a tracked code page (as VirtIO DMA does) must wipe `JitL1`.
        board.ram.mark_code_page(pfn);
        board.ram.invalidate_code_range(pa, 4);
        cpu.poll(&board);
        assert_ne!(cpu.jit.l1.epoch(), epoch_before);
        assert!(cpu.jit.l1.lookup(pa, 0).is_none());
    }

    #[test]
    fn stack_pointer_banking() {
        let (mut cpu, _) = machine();
        cpu.sp = 0x1000;
        cpu.set_mode(1, false);
        cpu.sp = 0x2000;
        cpu.set_mode(1, true);
        assert_eq!((cpu.sp, *cpu.sp_el0()), (0x1000, 0x2000));
        cpu.set_mode(0, false);
        assert_eq!(cpu.sp, 0x2000);
    }

    #[test]
    fn svc_from_el0_and_return() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        cpu.sys.spsr = 0x6000_0000;
        cpu.sys.elr = 0x4000_0100;
        cpu.exception_return();
        assert_eq!((cpu.el, cpu.nzcv, cpu.daif, cpu.pc), (0, 6, 0, 0x4000_0100));
        run(&mut cpu, &board, &[0xd4000541]);
        assert_eq!((cpu.el, cpu.daif, cpu.pc), (1, 15, 0x4000_8400));
        assert_eq!(cpu.sys.esr, 0x15 << 26 | 1 << 25 | 0x2a);
        assert_eq!((cpu.sys.elr, cpu.sys.spsr), (0x4000_0104, 0x6000_0000));
    }

    #[test]
    fn illegal_return_sets_il() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        cpu.sys.spsr = 0x10;
        cpu.sys.elr = 0x4000_0100;
        cpu.exception_return();
        assert!(cpu.illegal && cpu.el == 1);
        run(&mut cpu, &board, &[0xd503201f]);
        assert_eq!(cpu.sys.esr >> 26, 0x0e);
        assert_eq!(cpu.pc, 0x4000_8200);
    }

    #[test]
    fn undefined_and_alignment() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        run(&mut cpu, &board, &[0]);
        assert_eq!((cpu.sys.esr, cpu.sys.elr), (1 << 25, 0x4000_0000));
        cpu.pc = 0x4000_0002;
        cpu.step(&board).unwrap();
        assert_eq!((cpu.sys.esr >> 26, cpu.sys.far), (0x22, 0x4000_0002));
    }

    #[test]
    fn data_abort_reports_address() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        cpu.x[1] = 0x9000_0000;
        cpu.x[2] = 0x55;
        // str x2, [x1], #8 faults on unmapped memory and leaves x1 alone.
        run(&mut cpu, &board, &[0xf8008422]);
        assert_eq!(cpu.sys.esr, 0x25 << 26 | 1 << 25 | 1 << 6 | 0x10);
        assert_eq!((cpu.sys.far, cpu.x[1]), (0x9000_0000, 0x9000_0000));
    }

    #[test]
    fn unimplemented_always_stops_the_machine() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        // mrs x0, s3_0_c15_c0_0: a register armemu does not model.
        let word = 0xd538f000u32;
        board.ram.write_bytes(cpu.pc, &word.to_le_bytes()).unwrap();
        assert_eq!(
            cpu.step(&board),
            Err(Stop::Unimplemented {
                word,
                pc: 0x4000_0000
            })
        );
    }

    #[test]
    fn self_modifying_code_invalidates_decode_cache_immediately() {
        let (mut cpu, board) = machine();
        // Program on one 4 KiB page:
        //   0x00: str w1, [x2]         (overwrites instruction at 0x04 with movz x0, #42)
        //   0x04: movz x0, #1          (original instruction, already decoded in page cache!)
        //   0x08: movz x0, #0x8400, lsl #16
        //   0x0c: movk x0, #8          (PSCI SYSTEM_OFF)
        //   0x10: hvc #0
        // First prime the write TLB on this page BEFORE decoding it, so we also
        // test that decoding evicts pre-existing Write-TLB entries!
        cpu.store(&board, 0x4000_0100, 4, 0, false).unwrap();
        assert!(cpu.tlb.lookup(0x4000_0100, Access::Write, false).is_some());

        let words = [
            0xb900_0041u32, // str w1, [x2]
            0xd280_0020,    // movz x0, #1
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #8
            0xd400_0002,    // hvc #0
        ];
        for (i, w) in words.iter().enumerate() {
            board
                .ram
                .write_bytes(0x4000_0000 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        // Patch word: movz x3, #42 (0xd280_0543) so x0 can still hold PSCI_SYSTEM_OFF.
        cpu.x[1] = 0xd280_0543;
        cpu.x[2] = 0x4000_0004;
        // Pre-mark the code page to simulate another vCPU already having
        // decoded it while this vCPU still holds a cached Write-TLB entry.
        let pfn = board.ram.pfn(0x4000_0000).unwrap();
        board.ram.mark_code_page(pfn);
        assert_eq!(cpu.run(&board), Stop::PowerOff);
        assert_eq!(cpu.x[3], 42);
    }

    #[test]
    fn smp_llsc_64bit_and_128bit_counters_are_atomic() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(Arc::clone(&ram), 2, None));
        let counter_pa = 0x4000_2000u64;
        let pair_pa = 0x4000_2010u64;
        let iters = 2000u64;

        // Program at 0x4000_0000:
        //   0x00: ldaxr x2, [x1]
        //   0x04: add   x2, x2, #1
        //   0x08: stlxr w3, x2, [x1]
        //   0x0c: cbnz  w3, -12 (0x00)
        //   0x10: ldaxp x4, x5, [x6]
        //   0x14: add   x4, x4, #1
        //   0x18: add   x5, x5, #1
        //   0x1c: stlxp w3, x4, x5, [x6]
        //   0x20: cbnz  w3, -16 (0x10)
        //   0x24: subs  x0, x0, #1
        //   0x28: b.ne  -40 (0x00)
        let prog: [u32; 11] = [
            0xc85f_fc22, // 0x00: ldaxr x2, [x1]
            0x9100_0442, // 0x04: add   x2, x2, #1
            0xc803_fc22, // 0x08: stlxr w3, x2, [x1]
            0x35ff_ffa3, // 0x0c: cbnz  w3, -12 (0x00)
            0xc87f_94c4, // 0x10: ldaxp x4, x5, [x6]
            0x9100_0484, // 0x14: add   x4, x4, #1
            0x9100_04a5, // 0x18: add   x5, x5, #1
            0xc823_94c4, // 0x1c: stlxp w3, x4, x5, [x6]
            0x35ff_ff83, // 0x20: cbnz  w3, -16 (0x10)
            0xf100_0400, // 0x24: subs  x0, x0, #1
            0x54ff_fec1, // 0x28: b.ne  -40 (0x00)
        ];
        for (i, w) in prog.iter().enumerate() {
            ram.write_bytes(0x4000_0000 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        let end_pc = 0x4000_0000 + 4 * prog.len() as u64;
        let handles: Vec<_> = (0..2)
            .map(|id| {
                let r = Arc::clone(&ram);
                let b = Arc::clone(&board);
                std::thread::spawn(move || {
                    let mut cpu = Cpu::new(r, 0x4000_0000, iters);
                    cpu.vcpu_id = id;
                    cpu.x[1] = counter_pa;
                    cpu.x[6] = pair_pa;
                    while cpu.pc != end_pc {
                        cpu.step(&b).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(ram.read_u64(counter_pa), Some(iters * 2));
        assert_eq!(ram.read_u64(pair_pa), Some(iters * 2));
        assert_eq!(ram.read_u64(pair_pa + 8), Some(iters * 2));
    }

    #[test]
    fn concurrent_tlbi_is_shootdown_is_deadlock_free_and_evicts_remote_tlb() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(Arc::clone(&ram), 2, None));
        let start = Arc::new(std::sync::Barrier::new(2));

        let b0 = Arc::clone(&board);
        let r0 = Arc::clone(&ram);
        let s0 = Arc::clone(&start);
        let t0 = std::thread::spawn(move || {
            let mut cpu = Cpu::new(r0, 0x4000_0000, 0);
            cpu.vcpu_id = 0;
            cpu.tlb_epoch = b0.register_vcpu(0);
            s0.wait();
            for _ in 0..20 {
                cpu.shootdown_tlb(&b0, TlbOp::All);
            }
            b0.unregister_vcpu(0);
        });

        let b1 = Arc::clone(&board);
        let r1 = Arc::clone(&ram);
        let s1 = Arc::clone(&start);
        let t1 = std::thread::spawn(move || {
            let mut cpu = Cpu::new(r1, 0x4000_0000, 0);
            cpu.vcpu_id = 1;
            cpu.tlb_epoch = b1.register_vcpu(1);
            // Prime a TLB entry on vCPU 1 before concurrent shootdowns begin.
            cpu.load(&b1, 0x4000_1000, 8, false).unwrap();
            assert!(cpu.tlb.lookup(0x4000_1000, Access::Read, false).is_some());
            s1.wait();
            for _ in 0..20 {
                cpu.shootdown_tlb(&b1, TlbOp::All);
            }
            cpu.sync_tlb(&b1);
            assert!(cpu.tlb.lookup(0x4000_1000, Access::Read, false).is_none());
            b1.unregister_vcpu(1);
        });

        t0.join().unwrap();
        t1.join().unwrap();
    }

    #[test]
    fn psci_cpu_on_brings_up_secondary_vcpu() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(Arc::clone(&ram), 2, None));
        // CPU 0: PSCI_CPU_ON_64(target=1, entry=0x4000_0100, context=0x4000_2000),
        // spin-wait on LDAR [0x4000_2000], then PSCI_SYSTEM_OFF.
        let cpu0: [u32; 13] = [
            0xd2b8_8000, // movz x0, #0xc400, lsl #16
            0xf280_0060, // movk x0, #0x0003
            0xd280_0021, // movz x1, #1
            0xd2a8_0002, // movz x2, #0x4000, lsl #16
            0xf280_2002, // movk x2, #0x0100
            0xd2a8_0003, // movz x3, #0x4000, lsl #16
            0xf284_0003, // movk x3, #0x2000
            0xd400_0002, // hvc  #0
            0xc8df_fc64, // ldar x4, [x3]
            0xb4ff_ffe4, // cbz  x4, -4
            0xd2b0_8000, // movz x0, #0x8400, lsl #16
            0xf280_0100, // movk x0, #0x0008
            0xd400_0002, // hvc  #0
        ];
        // CPU 1 at 0x4000_0100: read MPIDR_EL1, store (Aff0 + 0x550) via STLR [x0],
        // then PSCI_CPU_OFF.
        let cpu1: [u32; 7] = [
            0xd538_00a1, // mrs  x1, mpidr_el1
            0x9240_1c21, // and  x1, x1, #0xff
            0x9115_4021, // add  x1, x1, #0x550
            0xc89f_fc01, // stlr x1, [x0]
            0xd2b0_8000, // movz x0, #0x8400, lsl #16
            0xf280_0040, // movk x0, #0x0002
            0xd400_0002, // hvc  #0
        ];
        for (i, w) in cpu0.iter().enumerate() {
            ram.write_bytes(0x4000_0000 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        for (i, w) in cpu1.iter().enumerate() {
            ram.write_bytes(0x4000_0100 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        let (stop, insns) = run_machine(&board, 0x4000_0000, 0, Profile::CortexA57, None, vec![]);
        assert_eq!(stop, Stop::PowerOff);
        assert!(insns > 13);
        assert_eq!(ram.read_u64(0x4000_2000), Some(0x551));
    }

    #[test]
    fn psci_cpu_off_on_last_online_vcpu_stops_machine_cleanly() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(Arc::clone(&ram), 1, None));
        let prog: [u32; 3] = [
            0xd2b0_8000, // movz x0, #0x8400, lsl #16
            0xf280_0040, // movk x0, #0x0002 (PSCI_CPU_OFF)
            0xd400_0002, // hvc  #0
        ];
        for (i, w) in prog.iter().enumerate() {
            ram.write_bytes(0x4000_0000 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        let (stop, _) = run_machine(&board, 0x4000_0000, 0, Profile::CortexA57, None, vec![]);
        assert_eq!(stop, Stop::PowerOff);
    }

    #[test]
    fn el0_wfi_and_wfe_trap_when_ntwi_ntwe_clear_and_reset_stop_preserved() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Board::new(Arc::clone(&ram), 1, None);

        // 1. EL0 WFI and WFE trap with EC=0x01 when SCTLR.nTWI / nTWE are clear.
        let mut cpu = Cpu::new(Arc::clone(&ram), 0x4000_0000, 0);
        cpu.sys.vbar = 0x4000_2000;
        ram.write_bytes(0x4000_0000, &0xd503_207fu32.to_le_bytes()) // wfi
            .unwrap();
        ram.write_bytes(0x4000_0004, &0xd503_205fu32.to_le_bytes()) // wfe
            .unwrap();
        cpu.set_mode(0, false);
        cpu.step(&board).unwrap();
        assert_eq!(cpu.el, 1);
        assert_eq!(cpu.pc, 0x4000_2400);
        assert_eq!(cpu.sys.elr, 0x4000_0000);
        assert_eq!(cpu.sys.esr >> 26, 0x01);
        assert_eq!(cpu.sys.esr & 1, 0); // TI=0 (WFI)
        assert_eq!(cpu.diag.as_deref().map_or(0, |d| d.waits), 0);

        cpu.pc = 0x4000_0004;
        cpu.set_mode(0, false);
        cpu.step(&board).unwrap();
        assert_eq!(cpu.el, 1);
        assert_eq!(cpu.sys.elr, 0x4000_0004);
        assert_eq!(cpu.sys.esr >> 26, 0x01);
        assert_eq!(cpu.sys.esr & 1, 1); // TI=1 (WFE)

        // 2. Cpu::run returns Stop::Reset (not Stop::PowerOff) on PSCI_SYSTEM_RESET.
        let reset_prog: [u32; 3] = [
            0xd2b0_8000, // movz x0, #0x8400, lsl #16
            0xf280_0120, // movk x0, #0x0009 (PSCI_SYSTEM_RESET)
            0xd400_0002, // hvc  #0
        ];
        for (i, w) in reset_prog.iter().enumerate() {
            ram.write_bytes(0x4000_0100 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        let mut cpu2 = Cpu::new(Arc::clone(&ram), 0x4000_0100, 0);
        assert_eq!(cpu2.run(&board), Stop::Reset);
    }

    #[test]
    fn dma_write_followed_by_barrier_invalidates_cached_fetch_within_quantum() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Board::new(Arc::clone(&ram), 1, None);
        let mut cpu = Cpu::new(Arc::clone(&ram), 0x4000_0000, 0);
        // Page 0: movz x1, #1; dsb sy; isb; movz x2, #7
        let prog: [u32; 4] = [
            0xd280_0021, // movz x1, #1
            0xd503_3f9f, // dsb sy
            0xd503_3fdf, // isb
            0xd280_00e2, // movz x2, #7
        ];
        for (i, w) in prog.iter().enumerate() {
            ram.write_bytes(0x4000_0000 + 4 * i as u64, &w.to_le_bytes())
                .unwrap();
        }
        cpu.countdown = 4096;
        // Execute `movz x1, #1` to warm `fetch_page`.
        cpu.step_t0(&board).unwrap();
        assert_eq!(cpu.x[1], 1);
        // Simulate background DMA overwriting instruction 3 with `movz x2, #42`.
        ram.write_bytes(0x4000_000c, &0xd280_0542u32.to_le_bytes())
            .unwrap();
        // Execute dsb, isb, and the patched instruction within the same quantum.
        cpu.step_t0(&board).unwrap();
        cpu.step_t0(&board).unwrap();
        cpu.step_t0(&board).unwrap();
        assert_eq!(cpu.x[2], 42);
    }

    #[test]
    fn smp_stlr_ldar_store_buffering_preserves_rcsc() {
        // 2-vCPU Store-Buffering (SB) litmus test:
        // vCPU 0: STLR #1, [X]; LDAR r0, [Y]
        // vCPU 1: STLR #1, [Y]; LDAR r1, [X]
        // ARMv8 RCsc forbids observing (r0, r1) == (0, 0).
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(Arc::clone(&ram), 2, None));
        let x_pa = 0x4000_4000u64;
        let y_pa = 0x4000_4040u64;
        let flag = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let iters = 4000usize;

        let b1 = Arc::clone(&board);
        let r1 = Arc::clone(&ram);
        let f1 = Arc::clone(&flag);
        let t1 = std::thread::spawn(move || {
            let mut cpu = Cpu::new(r1, 0x4000_0000, 0);
            cpu.arch.vcpu_id = 1;
            let mut observed = Vec::with_capacity(iters);
            for round in 1..=iters {
                while f1.load(std::sync::atomic::Ordering::Acquire) != round {
                    std::hint::spin_loop();
                }
                cpu.atomic_store_release(&b1, y_pa, 8, 1, false).unwrap();
                let (v, _) = cpu.atomic_load(&b1, x_pa, 8, false).unwrap();
                observed.push(v as u64);
                f1.store(round + iters, std::sync::atomic::Ordering::Release);
            }
            observed
        });

        let mut cpu0 = Cpu::new(Arc::clone(&ram), 0x4000_0000, 0);
        let mut obs0 = Vec::with_capacity(iters);
        for round in 1..=iters {
            ram.write_bytes(x_pa, &0u64.to_le_bytes()).unwrap();
            ram.write_bytes(y_pa, &0u64.to_le_bytes()).unwrap();
            flag.store(round, std::sync::atomic::Ordering::Release);
            cpu0.atomic_store_release(&board, x_pa, 8, 1, false)
                .unwrap();
            let (v, _) = cpu0.atomic_load(&board, y_pa, 8, false).unwrap();
            obs0.push(v as u64);
            while flag.load(std::sync::atomic::Ordering::Acquire) != round + iters {
                std::hint::spin_loop();
            }
        }
        let obs1 = t1.join().unwrap();
        for (i, (&a, &b)) in obs0.iter().zip(obs1.iter()).enumerate() {
            assert!(
                !(a == 0 && b == 0),
                "RCsc SB violation on round {i}: (0, 0)"
            );
        }
    }

    #[test]
    fn decode_page_refill_shoots_down_remote_write_tlb() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(Arc::clone(&ram), 2, None));
        let mut cpu0 = Cpu::new(Arc::clone(&ram), 0x4000_0000, 0);
        let mut cpu1 = Cpu::new(Arc::clone(&ram), 0x4000_0000, 0);
        cpu1.arch.vcpu_id = 1;
        cpu0.tlb_epoch = board.register_vcpu(0);
        cpu1.tlb_epoch = board.register_vcpu(1);

        let page_va = 0x4000_1000u64;
        // vCPU 1 resolves a Write-TLB entry while the page is not yet marked as code.
        let host = cpu1
            .resolve(&board, page_va, Access::Write, false)
            .unwrap()
            .unwrap();
        let pfn = ram.pfn_of_host_ptr(host);
        assert!(cpu1.tlb.lookup(page_va, Access::Write, false).is_some());
        assert!(!ram.is_code_page(pfn));

        // Park vCPU 1 as sleeping so cpu0's shootdown doesn't block waiting for vCPU 1's thread,
        // then simulate vCPU 1 waking and calling `sync_tlb` after cpu0 refills `decode_page`.
        board.set_sleeping(1, true);
        let epoch_before = board.tlb_epoch();
        // SAFETY: `host` points to the 4 KiB page at `page_va` inside `ram`.
        let _ = unsafe { cpu0.decode_page(&board, host) };
        assert!(ram.is_code_page(pfn));
        assert!(
            board.tlb_epoch() > epoch_before,
            "decode_page refill must broadcast EvictWritePfn on 0 -> 1 mark"
        );
        board.set_sleeping(1, false);
        cpu1.sync_tlb(&board);
        assert!(
            cpu1.tlb.lookup(page_va, Access::Write, false).is_none(),
            "remote Write-TLB entry must be evicted when sibling decodes the page"
        );

        board.unregister_vcpu(1);
        board.unregister_vcpu(0);
    }
}
