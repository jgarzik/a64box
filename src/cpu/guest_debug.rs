//! Self-hosted debug events delivered to the guest's EL1 exception vectors.
//! The host GDB server has separate traps and never receives these faults.

use super::decode::Insn;
use super::mmu::Access;
use super::sysreg::{NUM_BREAKPOINTS, NUM_WATCHPOINTS};
use super::{Cpu, Fault};
use crate::board::Board;

const SS: u64 = 1;
const KDE: u64 = 1 << 13;
const MDE: u64 = 1 << 15;

impl Cpu {
    pub(super) fn guest_debug(&self) -> bool {
        self.sys.mdscr & (SS | MDE) != 0
    }

    pub(super) fn write_mdscr(&mut self, board: &Board, value: u64) {
        let changed = self.sys.mdscr ^ value;
        self.sys.mdscr = value;
        if changed & MDE != 0 {
            // Drop data hits that could bypass a newly enabled watchpoint.
            self.flush_tlb_all(board);
        }
        if changed & (SS | MDE) != 0 {
            // Switch execution paths before the next instruction.
            self.countdown = 0;
        }
    }

    fn debug_allowed(&self) -> bool {
        !self.sys.os_lock
            && !self.sys.os_double_lock
            && (self.el == 0 || (self.sys.mdscr & KDE != 0 && self.daif & 8 == 0))
    }

    pub(super) fn stepping(&self) -> bool {
        self.sys.mdscr & SS != 0 && self.debug_allowed()
    }

    // Breakpoint PMC and watchpoint PAC share the same bit positions.
    // The machine has one non-secure state. A linked address comparator
    // also needs a matching linked context comparator in the last two slots.
    fn matches_control(&self, control: u64, user: bool) -> bool {
        let privilege = if user { 4 } else { 2 };
        if control & 1 == 0 || control & privilege == 0 || control >> 14 & 3 == 2 {
            return false;
        }
        if control & (1 << 20) == 0 {
            return true;
        }
        let link = (control >> 16 & 15) as usize;
        let [bvr, bcr, ..] = &*self.sys.debug;
        (4..6).contains(&link)
            && bcr[link] & 1 != 0
            && bcr[link] >> 20 & 15 == 3
            && bvr[link] as u32 == self.sys.contextidr as u32
    }

    fn breakpoint_matches(&self) -> bool {
        let [bvr, bcr, ..] = &*self.sys.debug;
        (0..NUM_BREAKPOINTS as usize).any(|i| {
            let control = bcr[i];
            control >> 20 & 15 <= 1
                && control & (3 << 5) != 0
                && bvr[i] & !3 == self.debug_address(self.pc)
                && self.matches_control(control, self.el == 0)
        })
    }

    fn debug_address(&self, va: u64) -> u64 {
        let high = va >> 55 & 1;
        if self.regime.tcr >> (37 + high) & 1 != 0 {
            ((va << 8) as i64 >> 8) as u64
        } else {
            va
        }
    }

    pub(super) fn monitor_debug_enabled(&self) -> bool {
        self.sys.mdscr & MDE != 0
    }

    pub(super) fn guest_watches_page(&self, va: u64) -> bool {
        if !self.monitor_debug_enabled() {
            return false;
        }
        // Keep potential matches out of the TLB regardless of current EL,
        // DAIF, OS lock and context ID. These can change without a flush.
        let page = self.debug_address(va) & !4095;
        let [_, _, wvr, wcr] = &*self.sys.debug;
        (0..NUM_WATCHPOINTS as usize)
            .any(|i| wcr[i] & 1 != 0 && watch_overlaps(wvr[i], wcr[i], page, 4096))
    }

    pub(super) fn check_guest_watch(
        &self,
        va: u64,
        size: usize,
        access: Access,
        user: bool,
    ) -> Result<(), Fault> {
        if !self.debug_allowed() {
            return Ok(());
        }
        let [_, _, wvr, wcr] = &*self.sys.debug;
        let write = access == Access::Write;
        let direction = if write { 16 } else { 8 };
        let start = self.debug_address(va);
        for i in 0..NUM_WATCHPOINTS as usize {
            let control = wcr[i];
            if control & direction == 0 || !self.matches_control(control, user) {
                continue;
            }
            if watch_overlaps(wvr[i], control, start, size as u64) {
                return Err(Fault::GuestWatch { va, write });
            }
        }
        Ok(())
    }

    pub(super) fn execute_debug(&mut self, board: &Board, insn: Insn) -> Result<(), Fault> {
        if self.monitor_debug_enabled() && self.debug_allowed() && self.breakpoint_matches() {
            return Err(Fault::GuestBreakpoint);
        }
        let step = self.stepping();
        let result = self.execute(board, insn);
        if !step || matches!(insn, Insn::Eret) {
            return result;
        }
        // SVC retires even though it enters the kernel. Other synchronous
        // faults leave SS armed so the handler can retry the instruction.
        if matches!(result, Err(Fault::Svc(_))) {
            self.sys.ss = false;
        }
        result?;
        self.sys.ss = false;
        let exclusive = matches!(
            insn,
            Insn::LoadExclusive {
                exclusive: true,
                ..
            }
        );
        Err(Fault::SoftwareStep {
            completed: true,
            exclusive,
        })
    }
}

fn watch_overlaps(value: u64, control: u64, start: u64, size: u64) -> bool {
    let mask = control >> 24 & 31;
    let (base, len) = match mask {
        0 => {
            let value = value & !3;
            let bas = control >> 5 & if value & 4 == 0 { 255 } else { 15 };
            if bas == 0 {
                return false;
            }
            let first = bas.trailing_zeros();
            (
                value + u64::from(first),
                u64::from((bas >> first).trailing_ones()),
            )
        }
        1 | 2 => return false,
        _ => (value & (u64::MAX << mask), 1 << mask),
    };
    start.wrapping_sub(base) < len || base.wrapping_sub(start) < size
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::machine;

    #[test]
    fn watch_ranges() {
        assert!(watch_overlaps(0x1000, 0x30 << 5, 0x1003, 2));
        assert!(!watch_overlaps(0x1000, 0x30 << 5, 0x1006, 1));
        assert!(!watch_overlaps(0x1004, 0xf0 << 5, 0x1008, 4));
        assert!(watch_overlaps(0x2000, 13 << 24, 0x3fff, 1));
        assert!(!watch_overlaps(0x2000, 13 << 24, 0x4000, 1));
        assert!(!watch_overlaps(0, 2 << 24, 0, 1));
        assert!(watch_overlaps(u64::MAX, 8 << 5, u64::MAX, 1));
    }

    #[test]
    fn tagged_watch_respects_direction_privilege_and_locks() {
        let (mut cpu, board) = machine();
        cpu.write_mdscr(&board, MDE | KDE);
        cpu.regime.tcr |= 1 << 37;
        let va = 0x5500_0000_4000_0000;
        cpu.sys.debug[2][3] = 0x4000_0000;
        cpu.sys.debug[3][3] = 1 | 4 | 8 | (1 << 5);
        assert!(cpu.guest_watches_page(va));
        assert!(!cpu.guest_watches_page(va + 4096));
        let read = |c: &Cpu| c.check_guest_watch(va, 1, Access::Read, true);
        assert_eq!(read(&cpu), Ok(()));
        cpu.daif = 0;
        assert_eq!(read(&cpu), Err(Fault::GuestWatch { va, write: false }));
        assert_eq!(cpu.check_guest_watch(va, 1, Access::Read, false), Ok(()));
        assert_eq!(cpu.check_guest_watch(va, 1, Access::Write, true), Ok(()));
        cpu.sys.os_lock = true;
        assert_eq!(read(&cpu), Ok(()));
        cpu.sys.os_lock = false;
        cpu.sys.os_double_lock = true;
        assert_eq!(read(&cpu), Ok(()));
    }

    #[test]
    fn linked_breakpoint_matches_context() {
        let (mut cpu, _) = machine();
        cpu.sys.debug[0][0] = cpu.pc;
        cpu.sys.debug[1][0] = 0x1e3 | (1 << 20) | (5 << 16);
        cpu.sys.debug[0][5] = 42;
        cpu.sys.debug[1][5] = 1 | (3 << 20);
        assert!(!cpu.breakpoint_matches());
        cpu.sys.contextidr = 42;
        assert!(cpu.breakpoint_matches());
        cpu.sys.debug[1][5] = 0;
        assert!(!cpu.breakpoint_matches());
    }
}
