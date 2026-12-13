//! One AArch64 processing element: state, exceptions and the run loop.
//!
//! Every instruction either completes or leaves the architectural state
//! untouched and reports a [`Fault`]. Executors therefore perform all
//! faultable work before their first register write.

mod cache;
pub mod decode;
mod exec;
mod fp;
pub mod mmu;
mod simd;
mod stats;
mod sysreg;

use crate::board::Board;
use crate::ram::Ram;
use cache::DecodeCache;
use mmu::{Access, Regime, Tlb};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use sysreg::Sys;

pub use fp::host_supported;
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
    PowerOff,
    Reset,
}

/// Why the machine stopped.
#[derive(Debug, PartialEq, Eq)]
pub enum Stop {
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
const POLL_INTERVAL: u32 = 1024;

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
struct Diagnostics {
    /// Where to append one line of counters each second.
    stats: Option<Stats>,
    /// Exceptions taken, by ESR class; class 64 counts interrupts.
    taken: [u64; 65],
    waits: u64,
}

impl Default for Diagnostics {
    fn default() -> Self {
        Self {
            stats: None,
            taken: [0; 65],
            waits: 0,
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

pub struct Cpu {
    pub arch: ArchState,
    /// Current decoded fetch page for the hot run loop.
    pub(super) fetch_page: FetchPage,
    /// Stack pointers of the banks not currently selected.
    banked_sp: [u64; 2],
    pub regime: Regime,
    pub sys: Sys,
    pub tlb: Tlb,
    /// Bounded physical-page cache of decoded A64 instructions.
    pub(super) decode_cache: DecodeCache,
    /// Shared guest RAM owned alongside the TLB so cached host pointers
    /// can never outlive the underlying mapping.
    ram: Arc<Ram>,
    /// Address marked by the last exclusive load.
    exclusive: Option<u64>,
    /// An interrupt was pending at the last poll.
    irq: bool,
    /// Last virtual/physical timer output levels pushed to the GIC, so steady-state
    /// polls skip the GIC mutex unless a timer line changes.
    timer_state: [bool; 2],
    countdown: u32,
    /// Report armemu gaps to the guest as undefined instructions. Tests
    /// use this to collect every gap in one run.
    pub lenient: bool,
    /// Log every instruction and the state it starts from to stderr.
    pub trace: bool,
    pub instructions: u64,
    diag: Box<Diagnostics>,
}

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
            tlb: Tlb::default(),
            decode_cache: DecodeCache::default(),
            ram,
            exclusive: None,
            irq: false,
            timer_state: [false; 2],
            countdown: 0,
            lenient: false,
            trace: false,
            instructions: 0,
            diag: Box::default(),
        }
    }

    #[inline]
    pub(super) fn invalidate_fetch(&mut self) {
        self.fetch_page.va = EMPTY_FETCH;
    }

    pub fn set_stats(&mut self, stats: Stats) {
        self.diag.stats = Some(stats);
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
            self.invalidate_fetch();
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

    pub fn pstate(&self) -> u64 {
        (self.nzcv as u64) << 28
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
            Fault::Undefined | Fault::Unimplemented => (0x00, 0),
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
            Fault::PowerOff | Fault::Reset => unreachable!(),
        };
        self.sys.esr = class << 26 | 1 << 25 | iss;
        self.diag.taken[class as usize] += 1;
        self.enter(0, return_pc);
    }

    /// Timer output levels: virtual, then physical.
    fn timer_lines(&self, now: u64) -> [bool; 2] {
        [self.sys.cntv, self.sys.cntp].map(|t| t.fired(now))
    }

    fn poll(&mut self, board: &Board) {
        self.countdown = POLL_INTERVAL;
        let now = board.clock.now();
        let el = self.arch.el;
        let pc = self.arch.pc;
        if self
            .diag
            .stats
            .as_mut()
            .is_some_and(|stats| stats.sample(now, el, pc))
        {
            self.report(now);
        }
        let vcpu = self.vcpu_index();
        let lines = self.timer_lines(now);
        if lines != self.timer_state {
            self.timer_state = lines;
            board.set_timers(vcpu, lines[0], lines[1]);
        }
        board.poll();
        self.irq = board.irq_pending(vcpu);
        if self.fetch_page.code_epoch != self.ram.code_epoch() {
            self.invalidate_fetch();
        }
    }

    /// Writes the counters to the statistics log: instructions, waits,
    /// interrupts, TLB slow paths, then exceptions by class.
    #[cold]
    fn report(&mut self, now: u64) {
        let classes: Vec<String> = (0..64)
            .filter(|&class| self.diag.taken[class] != 0)
            .map(|class| format!("ec{class:02x}={}", self.diag.taken[class]))
            .collect();
        let counters = format!(
            "insns={} waits={} irqs={} {:?} {}",
            self.instructions,
            self.diag.waits,
            self.diag.taken[64],
            self.tlb.counts,
            classes.join(" ")
        );
        if let Some(stats) = &mut self.diag.stats {
            stats.write(now, &counters);
        }
    }

    /// Sleeps until an interrupt is pending or a timer can fire.
    fn wait(&mut self, board: &Board) {
        self.diag.waits += 1;
        loop {
            self.poll(board);
            if self.irq || board.is_stopped() {
                // Deliver a waking interrupt or exit before running more instructions.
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
            board.wait(deadline.map(|ticks| {
                std::time::Duration::from_nanos(ticks.saturating_mul(1_000_000_000 / TIMER_HZ))
            }));
        }
    }

    /// One trace record: PC, encoding, level, flags, SP and X0 to X30.
    #[cold]
    fn trace_line(&self, word: u32) -> String {
        let mut line = format!(
            "{:016x} {word:08x} el{} nzcv={:x} sp={:x}",
            self.pc, self.el, self.nzcv, self.sp
        );
        for (i, value) in self.x.iter().enumerate() {
            line.push_str(&format!(" x{i}={value:x}"));
        }
        line
    }

    #[cold]
    fn handle_fault(&mut self, board: &Board, fault: Fault) -> Result<(), Stop> {
        match fault {
            Fault::PowerOff => Err(Stop::PowerOff),
            Fault::Reset => Err(Stop::Reset),
            Fault::Unimplemented if !self.lenient => {
                let word = self.fetch_word(board).unwrap_or(0);
                Err(Stop::Unimplemented { word, pc: self.pc })
            }
            fault => {
                if fault == Fault::Unimplemented {
                    let word = self.fetch_word(board).unwrap_or(0);
                    eprintln!("armemu: unimplemented {word:08x} at {:x}", self.pc);
                }
                self.exception(fault);
                Ok(())
            }
        }
    }

    /// Executes one instruction, taking any exception it raises.
    #[inline]
    fn step(&mut self, board: &Board) -> Result<(), Stop> {
        let result = if self.illegal {
            Err(Fault::IllegalState)
        } else if self.pc & 3 != 0 {
            Err(Fault::PcAlignment)
        } else {
            if self.trace {
                match self.fetch_word(board) {
                    Ok(word) => eprintln!("{}", self.trace_line(word)),
                    Err(fault) => return self.handle_fault(board, fault),
                }
            }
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

    /// Runs until the guest powers off or hits an unimplemented instruction.
    pub fn run(&mut self, board: &Board) -> Stop {
        board.register_vcpu(self.vcpu_index());
        loop {
            self.poll(board);
            if board.is_stopped() {
                return board.take_stop().unwrap_or(Stop::PowerOff);
            }
            if self.irq && self.daif & MASK_I == 0 {
                if board.irq_pending(self.vcpu_index()) {
                    self.diag.taken[64] += 1;
                    self.enter(0x80, self.pc);
                }
                self.irq = false;
            }
            if self.trace {
                while self.countdown > 0 {
                    self.countdown -= 1;
                    self.instructions += 1;
                    if let Err(stop) = self.step(board) {
                        board.request_stop(stop);
                        return board.take_stop().unwrap_or(Stop::PowerOff);
                    }
                }
                continue;
            }
            // Hot batch loop: stays on the decoded current page with zero TLB
            // lookup and zero instruction decode until a page exit or poll.
            while self.countdown > 0 {
                self.countdown -= 1;
                self.instructions += 1;
                let pc = self.arch.pc;
                let result = if !self.arch.illegal && (pc & 3) == 0 {
                    let user = self.arch.el == 0;
                    let insn = if (pc & !4095) == self.fetch_page.va && self.fetch_page.user == user
                    {
                        // SAFETY: `fetch_page.insns` points to 1024 decoded entries in `decode_cache`.
                        Ok(unsafe { *self.fetch_page.insns.add(((pc & 4095) >> 2) as usize) })
                    } else {
                        self.fetch_insn_slow(board)
                    };
                    match insn {
                        Ok(insn) => self.execute(board, insn),
                        Err(fault) => Err(fault),
                    }
                } else if self.arch.illegal {
                    Err(Fault::IllegalState)
                } else {
                    Err(Fault::PcAlignment)
                };
                if let Err(fault) = result
                    && let Err(stop) = self.handle_fault(board, fault)
                {
                    board.request_stop(stop);
                    return board.take_stop().unwrap_or(Stop::PowerOff);
                }
            }
        }
    }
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
    fn trace_record() {
        let (mut cpu, _) = machine();
        cpu.x[30] = 0xabc;
        cpu.nzcv = 6;
        let line = cpu.trace_line(0xd503201f);
        assert!(line.starts_with("0000000040000000 d503201f el1 nzcv=6 sp=0 x0=0 "));
        assert!(line.ends_with(" x30=abc"));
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
    fn unimplemented_stops_unless_lenient() {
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
        // Lenient runs report the gap to the guest as undefined.
        cpu.lenient = true;
        cpu.step(&board).unwrap();
        assert_eq!(cpu.pc, 0x4000_8200);
        assert_eq!(cpu.sys.esr >> 26, 0);
        assert_eq!(cpu.sys.elr, 0x4000_0000);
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
}
