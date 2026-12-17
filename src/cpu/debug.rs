//! The vCPU side of debugging: halting, stepping, breakpoints and registers.
//!
//! A breakpoint is a virtual address, because debuggers set them in kernels
//! that have not yet built their page tables. The decode cache turns the
//! instruction at a breakpoint's page offset into [`decode::Insn::Trap`] in
//! every page. No JIT tier translates that, so all reach [`Cpu::execute_trapped`],
//! which compares the full address and otherwise executes the original.
//!
//! A watched page never enters the TLB for data. Every access to it then
//! reaches the slow paths in `mmu.rs`, from all tiers, and those compare the
//! exact range. An instruction that hits has not changed anything yet.

use super::decode;
use super::mmu::{Access, Regime};
use super::{Cpu, Fault, Stop, sysreg};
use crate::board::Board;
use crate::debug::{Order, Watch};
use std::sync::Arc;

/// Registers in the order of GDB's AArch64 target description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    X(u8),
    Sp,
    Pc,
    Pstate,
    V(u8),
    Fpsr,
    Fpcr,
}

impl Register {
    pub const COUNT: usize = 68;

    pub fn from_number(number: usize) -> Option<Self> {
        Some(match number {
            0..=30 => Self::X(number as u8),
            31 => Self::Sp,
            32 => Self::Pc,
            33 => Self::Pstate,
            34..=65 => Self::V((number - 34) as u8),
            66 => Self::Fpsr,
            67 => Self::Fpcr,
            _ => return None,
        })
    }

    /// Size in bytes.
    pub fn size(self) -> usize {
        match self {
            Self::X(_) | Self::Sp | Self::Pc => 8,
            Self::Pstate | Self::Fpsr | Self::Fpcr => 4,
            Self::V(_) => 16,
        }
    }
}

impl Cpu {
    /// Takes up the debugger's current breakpoints and watchpoints.
    pub(super) fn adopt_traps(&mut self, board: &Board) {
        if let Some(debugger) = board.debugger() {
            self.breakpoints = debugger.breakpoints();
            self.decode_cache.set_traps(&self.breakpoints);
            self.invalidate_fetch();
            let watchpoints = debugger.watchpoints();
            if watchpoints != self.watchpoints {
                self.watchpoints = watchpoints;
                self.tlb.flush();
            }
        }
    }

    /// Whether the page of `va` has to stay out of the TLB for data.
    pub(super) fn watches_page(&self, va: u64) -> bool {
        let mut watchpoints = self.watchpoints.iter();
        self.guest_watches_page(va)
            || watchpoints.any(|watchpoint| watchpoint.overlaps(va & !4095, 4096))
    }

    /// Stops an access to `[va, va + size)` that a watchpoint covers.
    pub(super) fn check_watchpoints(
        &self,
        va: u64,
        size: usize,
        access: Access,
        user: bool,
    ) -> Result<(), Fault> {
        let exempt = match access {
            Access::Read => Watch::Write,
            Access::Write => Watch::Read,
            Access::Fetch => return Ok(()),
        };
        let mut watchpoints = self.watchpoints.iter();
        match watchpoints.find(|w| w.kind != exempt && w.overlaps(va, size as u64)) {
            Some(&watchpoint) => Err(Fault::Watchpoint(watchpoint)),
            None if self.monitor_debug_enabled() => self.check_guest_watch(va, size, access, user),
            None => Ok(()),
        }
    }

    /// Serves the debugger until it lets this vCPU continue.
    #[cold]
    pub(super) fn hold(&mut self, board: &Board) -> Result<(), Stop> {
        let Some(debugger) = board.debugger() else {
            return Ok(());
        };
        let vcpu = self.vcpu_index();
        loop {
            // Other vCPUs may run, and must not wait for this one.
            board.set_sleeping(vcpu, true);
            let order = debugger.next_order(vcpu, board);
            self.leave_sleep(board);
            match order {
                Some(Order::Run(job)) => job(self, board),
                Some(Order::Step) => {
                    self.adopt_traps(board);
                    // A step may start at a breakpoint and leaves it.
                    self.breakpoints = Arc::new([]);
                    let stepped = self.step_t0(board);
                    // The step is also over when it powered this vCPU off or
                    // reset the machine. The debugger waits for a report. If
                    // the step hit a watchpoint, this is a second one, which
                    // the server ignores.
                    if let Ok(()) | Err(Stop::CpuOff | Stop::Reset) = stepped {
                        debugger.trap(vcpu, None);
                    }
                    stepped?;
                }
                Some(Order::Continue) => {
                    self.adopt_traps(board);
                    return Ok(());
                }
                None => return Ok(()),
            }
        }
    }

    /// Executes the instruction that [`decode::Insn::Trap`] stands for, unless the PC
    /// is at a breakpoint.
    #[cold]
    pub(super) fn execute_trapped(&mut self, board: &Board) -> Result<(), Fault> {
        if self.breakpoints.contains(&self.pc) {
            return Err(Fault::Breakpoint);
        }
        let word = self.fetch_word(board)?;
        self.execute(board, decode::decode(word))
    }

    pub fn register(&self, register: Register) -> u128 {
        match register {
            Register::X(n) => self.x[n as usize] as u128,
            Register::Sp => self.sp as u128,
            Register::Pc => self.pc as u128,
            Register::Pstate => self.pstate() as u128,
            Register::V(n) => self.v[n as usize],
            Register::Fpsr => self.fpsr as u128,
            Register::Fpcr => self.fpcr as u128,
        }
    }

    /// Returns `None` for a PSTATE that this CPU cannot have.
    pub fn set_register(&mut self, register: Register, value: u128) -> Option<()> {
        let low = value as u64;
        match register {
            Register::X(n) => self.x[n as usize] = low,
            Register::Sp => self.sp = low,
            Register::Pc => self.pc = low,
            Register::Pstate => {
                // EL0 has one stack pointer. EL1 has two.
                let (el, sp_sel) = match low & 0x1f {
                    0 => (0, false),
                    4 => (1, false),
                    5 => (1, true),
                    _ => return None,
                };
                self.nzcv = (low >> 28) as u8 & 15;
                self.daif = (low >> 6) as u8 & 15;
                self.sys.ss = low >> 21 & 1 != 0;
                self.illegal = low >> 20 & 1 != 0;
                if self.profile.has_pan() {
                    self.set_pan(low >> 22 & 1 != 0);
                }
                // As with QEMU, the visible stack pointer stays. A debugger
                // expects to change only the register that it writes.
                let sp = self.sp;
                self.set_mode(el, sp_sel);
                self.sp = sp;
            }
            Register::V(n) => self.v[n as usize] = value,
            Register::Fpsr => self.fpsr = (low & sysreg::FPSR_MASK) as u32,
            Register::Fpcr => self.fpcr = (low & sysreg::FPCR_MASK) as u32,
        }
        Some(())
    }

    /// The physical address of `va` in this vCPU's address space, whatever
    /// its current permissions.
    fn debug_translate(&self, va: u64) -> Option<u64> {
        let regime = Regime {
            pan: false,
            ..self.regime
        };
        let walk = regime.walk_mapping(|pa| self.ram.read_u64(pa), va, Access::Read, false);
        walk.ok().map(|mapping| mapping.pa)
    }

    /// Applies `access` to each piece of `[va, va + len)` within one page, as
    /// a physical address and a range of the buffer. Returns how many bytes
    /// succeeded before one failed.
    fn debug_pages(
        &self,
        va: u64,
        len: usize,
        mut access: impl FnMut(u64, std::ops::Range<usize>) -> Option<()>,
    ) -> usize {
        let mut done = 0;
        while done < len {
            let at = va.wrapping_add(done as u64);
            let size = (4096 - (at & 4095) as usize).min(len - done);
            let translated = self.debug_translate(at);
            if translated
                .and_then(|pa| access(pa, done..done + size))
                .is_none()
            {
                break;
            }
            done += size;
        }
        done
    }

    /// Reads RAM or ROM. The result ends before the first page that has
    /// neither: reading a device could change its state.
    pub fn debug_read(&self, va: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![0; len];
        let done = self.debug_pages(va, len, |pa, range| {
            self.ram.read_bytes(pa, &mut bytes[range])
        });
        bytes.truncate(done);
        bytes
    }

    /// Writes RAM, including pages that are read-only for the guest. Returns
    /// whether all of it was RAM.
    pub fn debug_write(&self, va: u64, bytes: &[u8]) -> bool {
        let done = self.debug_pages(va, bytes.len(), |pa, range| {
            self.ram.write_bytes(pa, &bytes[range])
        });
        done == bytes.len()
    }
}
