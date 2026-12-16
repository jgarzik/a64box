//! System registers and system instructions.
//!
//! Each register is named by the key its MRS or MSR encoding packs. Reads
//! and writes check the exception level and the EL1 trap controls first.
//! A register this CPU profile lacks is undefined; a register armemu has
//! not modelled stops the machine rather than reading as zero.

use super::decode::key;
use super::mmu::Access;
use super::{Cpu, Fault, Profile, TIMER_HZ};
use crate::board::{Board, TlbOp};
use crate::dev::gic::{self, affinity};

/// RES1 bits, with the MMU, caches and alignment checks off.
pub const SCTLR_RESET: u64 = 0x30d0_0800;
const SCTLR_UMA: u64 = 1 << 9;
pub(super) const SCTLR_DZE: u64 = 1 << 14;
const SCTLR_UCT: u64 = 1 << 15;
pub(super) const SCTLR_SPAN: u64 = 1 << 23;
const SCTLR_UCI: u64 = 1 << 26;

/// Cortex-A57 r1p0. Linux keys errata handling off this value.
const MIDR_CORTEX_A57: u64 = 0x411f_d070;
/// Neoverse-N1 r1p0.
const MIDR_NEOVERSE_N1: u64 = 0x411f_d0c0;
/// AArch64-only EL0 and EL1, FP and Advanced SIMD, no speculation leaks.
const ID_AA64PFR0: u64 = 0x1100_0000_0000_0011;
/// The GICv3 CPU interface is in system registers.
const ID_AA64PFR0_GIC: u64 = 1 << 24;
/// Debug v8, six breakpoints, four watchpoints, no PMU.
const ID_AA64DFR0: u64 = 0x1030_5006;
/// CRC32 (Cortex-A57) and AES+PMULL+SHA1+SHA256+CRC32+LSE (Neoverse-N1).
const ID_AA64ISAR0_A57: u64 = 0x0001_0000;
const ID_AA64ISAR0_N1: u64 = 0x0021_1120;
/// 4 KiB granule only, 16-bit ASIDs, 40-bit physical addresses.
const ID_AA64MMFR0: u64 = 0x0f00_0022;
/// ARMv8.1 `FEAT_PAN` (bits 23:20 = 1) on Neoverse-N1.
const ID_AA64MMFR1_N1: u64 = 0x0010_0000;
/// 64-byte cache lines, 16-byte exclusive reservation granule.
pub(super) const CTR: u64 = 0x8444_c004;
/// DC ZVA clears 64 bytes (`BS = 4` -> `4 << 4 = 64` bytes).
pub(super) const DCZID: u64 = 4;
/// `DCZID_EL0.DZP` (bit 4): `DC ZVA` is prohibited at EL0 when `SCTLR_EL1.DZE == 0`.
pub(super) const DCZID_DZP: u64 = 1 << 4;
const ZERO_BLOCK: u64 = 64;

/// Number of hardware breakpoints (`ID_AA64DFR0.BRPs + 1`) and watchpoints (`WRPs + 1`).
const NUM_BREAKPOINTS: u16 = 6;
const NUM_WATCHPOINTS: u16 = 4;

/// `MDSCR_EL1` enable bits for unmodelled self-hosted debug features.
const MDSCR_SS: u64 = 1 << 0;
const MDSCR_KDE: u64 = 1 << 13;
const MDSCR_MDE: u64 = 1 << 15;

/// Effective `DCZID_EL0` value: sets `DZP` (bit 4) at EL0 when `SCTLR_EL1.DZE == 0`.
#[inline]
pub(super) const fn dczid_value(user: bool, dze: bool) -> u64 {
    if user && !dze {
        DCZID | DCZID_DZP
    } else {
        DCZID
    }
}

pub(super) const FPCR_MASK: u64 = 0x07c0_0000;
pub(super) const FPSR_MASK: u64 = 0xf800_009f;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Timer {
    pub control: u64,
    pub compare: u64,
}

impl Timer {
    /// Whether the timer asserts its interrupt: enabled, unmasked and due.
    pub fn fired(&self, now: u64) -> bool {
        // The comparison is unsigned, as on QEMU: a guest parks a timer
        // by writing the largest compare value.
        self.control & 3 == 1 && now >= self.compare
    }
}

/// EL1 registers with no dedicated field elsewhere in the CPU.
#[repr(C)]
pub struct Sys {
    pub spsr: u64,
    pub elr: u64,
    pub esr: u64,
    pub far: u64,
    pub vbar: u64,
    pub cpacr: u64,
    pub par: u64,
    pub mair: u64,
    pub amair: u64,
    pub afsr: [u64; 2],
    pub contextidr: u64,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub tpidr_el1: u64,
    pub actlr: u64,
    pub csselr: u64,
    pub cntkctl: u64,
    pub cntv: Timer,
    pub cntp: Timer,
    pub mdscr: u64,
    pub os_lock: bool,
    /// Breakpoint and watchpoint value and control registers. Boxed off the
    /// hot CPU cache lines; they hold what the guest writes and never match.
    pub debug: Box<[[u64; 16]; 4]>,
}

impl Default for Sys {
    fn default() -> Self {
        Self {
            spsr: 0,
            elr: 0,
            esr: 0,
            far: 0,
            vbar: 0,
            cpacr: 0,
            par: 0,
            mair: 0,
            amair: 0,
            afsr: [0; 2],
            contextidr: 0,
            tpidr_el0: 0,
            tpidrro_el0: 0,
            tpidr_el1: 0,
            actlr: 0,
            csselr: 0,
            cntkctl: 0,
            cntv: Timer::default(),
            cntp: Timer::default(),
            mdscr: 0,
            os_lock: false,
            debug: Box::new([[0; 16]; 4]),
        }
    }
}

const fn el1(crn: u32, crm: u32, op2: u32) -> u16 {
    key(3, 0, crn, crm, op2)
}

const fn el0(crn: u32, crm: u32, op2: u32) -> u16 {
    key(3, 3, crn, crm, op2)
}

const MIDR_EL1: u16 = el1(0, 0, 0);
const MPIDR_EL1: u16 = el1(0, 0, 5);
const REVIDR_EL1: u16 = el1(0, 0, 6);
const CCSIDR_EL1: u16 = key(3, 1, 0, 0, 0);
const CLIDR_EL1: u16 = key(3, 1, 0, 0, 1);
const AIDR_EL1: u16 = key(3, 1, 0, 0, 7);
const CSSELR_EL1: u16 = key(3, 2, 0, 0, 0);
pub(super) const CTR_EL0: u16 = el0(0, 0, 1);
pub(super) const DCZID_EL0: u16 = el0(0, 0, 7);
const SCTLR_EL1: u16 = el1(1, 0, 0);
const ACTLR_EL1: u16 = el1(1, 0, 1);
const CPACR_EL1: u16 = el1(1, 0, 2);
pub(super) const TTBR0_EL1: u16 = el1(2, 0, 0);
pub(super) const TTBR1_EL1: u16 = el1(2, 0, 1);
const TCR_EL1: u16 = el1(2, 0, 2);
pub(super) const SPSR_EL1: u16 = el1(4, 0, 0);
pub(super) const ELR_EL1: u16 = el1(4, 0, 1);
pub(super) const SP_EL0: u16 = el1(4, 1, 0);
const SPSEL: u16 = el1(4, 2, 0);
pub(super) const CURRENT_EL: u16 = el1(4, 2, 2);
const PAN: u16 = el1(4, 2, 3);
pub(super) const NZCV: u16 = el0(4, 2, 0);
pub(super) const DAIF: u16 = el0(4, 2, 1);
pub(super) const FPCR: u16 = el0(4, 4, 0);
pub(super) const FPSR: u16 = el0(4, 4, 1);
const AFSR0_EL1: u16 = el1(5, 1, 0);
const AFSR1_EL1: u16 = el1(5, 1, 1);
pub(super) const ESR_EL1: u16 = el1(5, 2, 0);
pub(super) const FAR_EL1: u16 = el1(6, 0, 0);
const PAR_EL1: u16 = el1(7, 4, 0);
const MAIR_EL1: u16 = el1(10, 2, 0);
const AMAIR_EL1: u16 = el1(10, 3, 0);
pub(super) const VBAR_EL1: u16 = el1(12, 0, 0);
const ISR_EL1: u16 = el1(12, 1, 0);
const CONTEXTIDR_EL1: u16 = el1(13, 0, 1);
pub(super) const TPIDR_EL1: u16 = el1(13, 0, 4);
pub(super) const TPIDR_EL0: u16 = el0(13, 0, 2);
pub(super) const TPIDRRO_EL0: u16 = el0(13, 0, 3);
const CNTKCTL_EL1: u16 = el1(14, 1, 0);
pub(super) const CNTFRQ_EL0: u16 = el0(14, 0, 0);
pub(super) const CNTPCT_EL0: u16 = el0(14, 0, 1);
pub(super) const CNTVCT_EL0: u16 = el0(14, 0, 2);
pub(super) const CNTV_TVAL_EL0: u16 = el0(14, 3, 0);
pub(super) const CNTV_CTL_EL0: u16 = el0(14, 3, 1);
pub(super) const CNTV_CVAL_EL0: u16 = el0(14, 3, 2);
const MDCCINT_EL1: u16 = key(2, 0, 0, 2, 0);
const MDSCR_EL1: u16 = key(2, 0, 0, 2, 2);
const MDRAR_EL1: u16 = key(2, 0, 1, 0, 0);
const OSLAR_EL1: u16 = key(2, 0, 1, 0, 4);
const OSLSR_EL1: u16 = key(2, 0, 1, 1, 4);
const OSDLR_EL1: u16 = key(2, 0, 1, 3, 4);
const DBGPRCR_EL1: u16 = key(2, 0, 1, 4, 4);

pub(super) const DC_ZVA: u16 = key(1, 3, 7, 4, 1);
pub(super) const IC_IVAU: u16 = key(1, 3, 7, 5, 1);
pub(super) const DC_CVAC: u16 = key(1, 3, 7, 10, 1);
pub(super) const DC_CVAU: u16 = key(1, 3, 7, 11, 1);
pub(super) const DC_CIVAC: u16 = key(1, 3, 7, 14, 1);

fn fields(k: u16) -> (u16, u16, u16, u16, u16) {
    (k >> 14, k >> 11 & 7, k >> 7 & 15, k >> 3 & 15, k & 7)
}

/// Registers of extensions this profile lacks: PMU, RAS, pointer
/// authentication, SVE, LORegions, MPAM and later PSTATE fields.
fn absent(k: u16) -> bool {
    let (op0, op1, crn, crm, op2) = fields(k);
    match (op0, op1, crn, crm) {
        (3, 0 | 3, 9, _) => true,
        (3, 0, 5, 3..=5) => true,
        (3, 0, 2, 1..=3) => true,
        (3, 0, 1, 2) => true,
        (3, 0, 10, 4..=6) => true,
        (3, 0, 4, 2) => op2 >= 3,
        (3, 3, 4, 2) => op2 >= 2,
        (3, 3, 2, 4) => true,
        (3, 3, 13, 0) => op2 >= 4,
        (3, 0, 13, 0) => op2 == 7,
        (3, 0, 1, 0) => op2 >= 3,
        (3, 0, 2, 0) => op2 >= 3,
        _ => false,
    }
}

impl Cpu {
    fn trap(k: u16, rt: u8, read: bool) -> Fault {
        Fault::SystemTrap { key: k, rt, read }
    }

    /// Checks that the current exception level may use the encoding at all.
    fn check_level(&self, k: u16) -> Result<(), Fault> {
        let (_, op1, ..) = fields(k);
        let needed = match op1 {
            0..=2 => 1,
            3 => 0,
            _ => 2,
        };
        if self.el < needed {
            Err(Fault::Undefined)
        } else {
            Ok(())
        }
    }

    /// Checks CPACR_EL1.FPEN for an FP, SIMD or FP-register access.
    #[inline]
    pub fn check_fp(&self) -> Result<(), Fault> {
        match (self.sys.cpacr >> 20 & 3, self.el) {
            (3, _) | (1, 1) => Ok(()),
            _ => Err(Fault::FpDisabled),
        }
    }

    fn timer_key(k: u16) -> Option<(bool, u16)> {
        let (_, _, crn, crm, op2) = fields(k);
        (crn == 14 && (crm == 2 || crm == 3) && op2 < 3 && k >> 11 == 3 << 3 | 3)
            .then_some((crm == 3, op2))
    }

    /// EL0 access checks for the registers EL1 can open to it.
    fn check_el0(&self, k: u16, rt: u8, read: bool) -> Result<(), Fault> {
        let sctlr = self.regime.sctlr;
        let kctl = self.sys.cntkctl;
        let allowed = match k {
            CTR_EL0 => sctlr & SCTLR_UCT != 0,
            DAIF => sctlr & SCTLR_UMA != 0,
            CNTFRQ_EL0 => kctl & 3 != 0,
            CNTPCT_EL0 => kctl & 1 != 0,
            CNTVCT_EL0 => kctl & 2 != 0,
            DC_ZVA => sctlr & SCTLR_DZE != 0,
            IC_IVAU | DC_CVAC | DC_CVAU | DC_CIVAC => sctlr & SCTLR_UCI != 0,
            _ => match Self::timer_key(k) {
                Some((virt, _)) => kctl >> if virt { 8 } else { 9 } & 1 != 0,
                None => true,
            },
        };
        if allowed {
            Ok(())
        } else {
            Err(Self::trap(k, rt, read))
        }
    }

    /// What a gap means depends on who hit it. Every ARMv8.0 register and
    /// system instruction that EL0 can reach is modelled, so anything else
    /// from EL0 is undefined by the architecture, and a guest process must
    /// not be able to stop the machine. From EL1 a gap stays loud.
    fn gap(user: bool, fault: Fault) -> Fault {
        if user && fault == Fault::Unimplemented {
            Fault::Undefined
        } else {
            fault
        }
    }

    pub fn system_read(&mut self, board: &Board, k: u16, rt: u8) -> Result<u64, Fault> {
        let user = self.el == 0;
        self.read_register(board, k, rt)
            .map_err(|fault| Self::gap(user, fault))
    }

    pub fn system_write(&mut self, board: &Board, k: u16, rt: u8) -> Result<(), Fault> {
        let user = self.el == 0;
        self.write_register(board, k, rt)
            .map_err(|fault| Self::gap(user, fault))
    }

    fn read_register(&mut self, board: &Board, k: u16, rt: u8) -> Result<u64, Fault> {
        // `op0 == 1` (`SYSL`) cache/TLB/AT operations have no readable register encoding here.
        if k >> 14 == 1 {
            return Err(Fault::Undefined);
        }
        self.check_level(k)?;
        if self.el == 0 {
            self.check_el0(k, rt, true)?;
        }
        let now = || board.clock.now();
        Ok(match k {
            MIDR_EL1 => match self.profile {
                Profile::CortexA57 => MIDR_CORTEX_A57,
                Profile::NeoverseN1 => MIDR_NEOVERSE_N1,
            },
            MPIDR_EL1 => (1 << 31) | affinity(self.vcpu_index()),
            REVIDR_EL1 | AIDR_EL1 | MDRAR_EL1 | MDCCINT_EL1 | DBGPRCR_EL1 | OSDLR_EL1 => 0,
            CCSIDR_EL1 => 0x701f_e01a,
            CLIDR_EL1 => 0x0a20_0023,
            CSSELR_EL1 => self.sys.csselr,
            CTR_EL0 => CTR,
            DCZID_EL0 => dczid_value(self.el == 0, self.regime.sctlr & SCTLR_DZE != 0),
            SCTLR_EL1 => self.regime.sctlr,
            ACTLR_EL1 => self.sys.actlr,
            CPACR_EL1 => self.sys.cpacr,
            TTBR0_EL1 => self.regime.ttbr[0],
            TTBR1_EL1 => self.regime.ttbr[1],
            TCR_EL1 => self.regime.tcr,
            SPSR_EL1 => self.sys.spsr,
            ELR_EL1 => self.sys.elr,
            SP_EL0 if self.sp_sel => *self.sp_el0(),
            SP_EL0 => return Err(Fault::Undefined),
            SPSEL => self.sp_sel as u64,
            CURRENT_EL => (self.el as u64) << 2,
            PAN if self.profile.has_pan() => (self.regime.pan as u64) << 22,
            NZCV => (self.nzcv as u64) << 28,
            DAIF => (self.daif as u64) << 6,
            FPCR => {
                self.check_fp()?;
                self.fpcr as u64
            }
            FPSR => {
                self.check_fp()?;
                self.fpsr as u64
            }
            AFSR0_EL1 => self.sys.afsr[0],
            AFSR1_EL1 => self.sys.afsr[1],
            ESR_EL1 => self.sys.esr,
            FAR_EL1 => self.sys.far,
            PAR_EL1 => self.sys.par,
            MAIR_EL1 => self.sys.mair,
            AMAIR_EL1 => self.sys.amair,
            VBAR_EL1 => self.sys.vbar,
            ISR_EL1 => (board.irq_pending(self.vcpu_index()) as u64) << 7,
            CONTEXTIDR_EL1 => self.sys.contextidr,
            TPIDR_EL1 => self.sys.tpidr_el1,
            TPIDR_EL0 => self.sys.tpidr_el0,
            TPIDRRO_EL0 => self.sys.tpidrro_el0,
            CNTKCTL_EL1 => self.sys.cntkctl,
            CNTFRQ_EL0 => TIMER_HZ,
            CNTPCT_EL0 | CNTVCT_EL0 => now(),
            MDSCR_EL1 => self.sys.mdscr,
            // OSLAR_EL1 is write-only; MRS is architecturally UNDEFINED.
            OSLAR_EL1 => return Err(Fault::Undefined),
            OSLSR_EL1 => 8 | (self.sys.os_lock as u64) << 1,
            _ if gic::is_interface_register(k) => {
                let value = board.read_gic_register(self.vcpu_index(), k);
                value.ok_or(Fault::Undefined)?
            }
            _ => {
                let (op0, op1, crn, crm, op2) = fields(k);
                if let Some((virt, which)) = Self::timer_key(k) {
                    let timer = if virt { self.sys.cntv } else { self.sys.cntp };
                    let fired = Timer {
                        control: 1,
                        ..timer
                    }
                    .fired(now());
                    match which {
                        0 => timer.compare.wrapping_sub(now()) as u32 as u64,
                        1 => timer.control | (fired as u64) << 2,
                        _ => timer.compare,
                    }
                } else if (op0, op1, crn) == (3, 0, 0) && crm == 0 {
                    // Unallocated slots in CRm=0 (outside MIDR/MPIDR/REVIDR) are UNDEFINED.
                    return Err(Fault::Undefined);
                } else if (op0, op1, crn) == (3, 0, 0) && (1..8).contains(&crm) {
                    // The identification space reads as zero where unnamed.
                    match (crm, op2) {
                        (4, 0) if board.has_gic_registers() => ID_AA64PFR0 | ID_AA64PFR0_GIC,
                        (4, 0) => ID_AA64PFR0,
                        (5, 0) => ID_AA64DFR0,
                        (6, 0) => match self.profile {
                            Profile::CortexA57 => ID_AA64ISAR0_A57,
                            Profile::NeoverseN1 => ID_AA64ISAR0_N1,
                        },
                        (7, 0) => ID_AA64MMFR0,
                        (7, 1) => match self.profile {
                            Profile::CortexA57 => 0,
                            Profile::NeoverseN1 => ID_AA64MMFR1_N1,
                        },
                        _ => 0,
                    }
                } else if (op0, op1, crn) == (2, 0, 0) && op2 >= 4 {
                    let limit = if op2 < 6 {
                        NUM_BREAKPOINTS
                    } else {
                        NUM_WATCHPOINTS
                    };
                    if crm >= limit {
                        return Err(Fault::Undefined);
                    }
                    self.sys.debug[op2 as usize - 4][crm as usize]
                } else if absent(k) {
                    return Err(Fault::Undefined);
                } else {
                    return Err(Fault::Unimplemented);
                }
            }
        })
    }

    fn is_read_only_sysreg(k: u16, el: u8) -> bool {
        let (op0, op1, crn, _, _) = fields(k);
        (op0, op1, crn) == (3, 0, 0)
            || (k == TPIDRRO_EL0 && el == 0)
            || matches!(
                k,
                CTR_EL0
                    | DCZID_EL0
                    | CNTFRQ_EL0
                    | CNTPCT_EL0
                    | CNTVCT_EL0
                    | ISR_EL1
                    | CCSIDR_EL1
                    | CLIDR_EL1
                    | AIDR_EL1
                    | MDRAR_EL1
                    | OSLSR_EL1
                    | CURRENT_EL
            )
    }

    /// Updates `TTBR0_EL1` (`which == 0`) or `TTBR1_EL1` (`which == 1`) and
    /// synchronizes the software TLB, active ASID, fetch cache, and `JitL1` slot.
    pub(crate) fn write_ttbr(&mut self, board: &Board, which: usize, value: u64) {
        self.regime.ttbr[which] = value;
        let asid = self.regime.asid();
        let recycled = self.tlb.switch(asid);
        board.set_active_asid(self.vcpu_index(), asid);
        self.sync_tlb(board);
        self.fetch_page.va = super::EMPTY_FETCH;
        if recycled {
            self.jit.l1.invalidate();
        }
        self.jit.l1.set_asid_slot(self.tlb.current_set());
    }

    fn write_register(&mut self, board: &Board, k: u16, rt: u8) -> Result<(), Fault> {
        self.check_level(k)?;
        // Read-only registers are architecturally UNDEFINED on write, even at EL0
        // before EL0 read-trap controls (`SCTLR.UCT`, `CNTKCTL`).
        if Self::is_read_only_sysreg(k, self.el) {
            return Err(Fault::Undefined);
        }
        if self.el == 0 {
            self.check_el0(k, rt, false)?;
        }
        let value = self.reg(rt);
        if k >> 14 == 1 {
            return self.system_op(board, k, value);
        }
        match k {
            CSSELR_EL1 => self.sys.csselr = value,
            SCTLR_EL1 => {
                self.regime.sctlr = value;
                self.tlb.flush();
                board.set_low_has_global(self.vcpu_index(), false);
                self.invalidate_fetch();
            }
            ACTLR_EL1 => self.sys.actlr = value,
            CPACR_EL1 => self.sys.cpacr = value & 3 << 20,
            TTBR0_EL1 | TTBR1_EL1 => self.write_ttbr(board, (k & 1) as usize, value),
            TCR_EL1 => {
                self.regime.tcr = value;
                self.tlb.flush();
                board.set_low_has_global(self.vcpu_index(), false);
                let asid = self.regime.asid();
                let _ = self.tlb.switch(asid);
                board.set_active_asid(self.vcpu_index(), asid);
                self.sync_tlb(board);
                self.invalidate_fetch();
                self.jit.l1.set_asid_slot(self.tlb.current_set());
            }
            SPSR_EL1 => self.sys.spsr = value,
            ELR_EL1 => self.sys.elr = value,
            SP_EL0 if self.sp_sel => *self.sp_el0() = value,
            SP_EL0 => return Err(Fault::Undefined),
            SPSEL => self.set_mode(self.el, value & 1 != 0),
            PAN if self.profile.has_pan() => self.set_pan(value >> 22 & 1 != 0),
            NZCV => self.nzcv = (value >> 28) as u8 & 15,
            DAIF => {
                self.daif = (value >> 6) as u8 & 15;
                if self.irq && self.daif & super::MASK_I == 0 {
                    self.countdown = 0;
                }
            }
            FPCR => {
                self.check_fp()?;
                self.fpcr = (value & FPCR_MASK) as u32
            }
            FPSR => {
                self.check_fp()?;
                self.fpsr = (value & FPSR_MASK) as u32
            }
            AFSR0_EL1 => self.sys.afsr[0] = value,
            AFSR1_EL1 => self.sys.afsr[1] = value,
            ESR_EL1 => self.sys.esr = value,
            FAR_EL1 => self.sys.far = value,
            PAR_EL1 => self.sys.par = value,
            MAIR_EL1 => self.sys.mair = value,
            AMAIR_EL1 => self.sys.amair = value,
            VBAR_EL1 => self.sys.vbar = value & !0x7ff,
            CONTEXTIDR_EL1 => self.sys.contextidr = value,
            TPIDR_EL1 => self.sys.tpidr_el1 = value,
            TPIDR_EL0 => self.sys.tpidr_el0 = value,
            TPIDRRO_EL0 if self.el > 0 => self.sys.tpidrro_el0 = value,
            CNTKCTL_EL1 => self.sys.cntkctl = value,
            // Software step and hardware debug events are not modelled.
            MDSCR_EL1 if value & (MDSCR_SS | MDSCR_KDE | MDSCR_MDE) != 0 => {
                return Err(Fault::Unimplemented);
            }
            MDSCR_EL1 => self.sys.mdscr = value,
            OSLAR_EL1 => self.sys.os_lock = value & 1 != 0,
            OSDLR_EL1 | MDCCINT_EL1 | DBGPRCR_EL1 => (),
            _ if gic::is_interface_register(k) => self.write_gic_register(board, k, value)?,
            _ => {
                let (op0, op1, crn, crm, op2) = fields(k);
                if let Some((virt, which)) = Self::timer_key(k) {
                    let now = board.clock.now();
                    let timer = if virt {
                        &mut self.sys.cntv
                    } else {
                        &mut self.sys.cntp
                    };
                    match which {
                        0 => timer.compare = now.wrapping_add(value as i32 as u64),
                        1 => timer.control = value & 3,
                        _ => timer.compare = value,
                    }
                    self.countdown = 0;
                } else if (op0, op1, crn) == (2, 0, 0) && op2 >= 4 {
                    let limit = if op2 < 6 {
                        NUM_BREAKPOINTS
                    } else {
                        NUM_WATCHPOINTS
                    };
                    if crm >= limit {
                        return Err(Fault::Undefined);
                    }
                    // An enabled breakpoint or watchpoint would never fire.
                    if op2 & 1 != 0 && value & 1 != 0 {
                        return Err(Fault::Unimplemented);
                    }
                    self.sys.debug[op2 as usize - 4][crm as usize] = value;
                } else if absent(k) {
                    // Absent extension registers: a write is undefined.
                    return Err(Fault::Undefined);
                } else {
                    return Err(Fault::Unimplemented);
                }
            }
        }
        Ok(())
    }

    fn write_gic_register(&mut self, board: &Board, k: u16, value: u64) -> Result<(), Fault> {
        // Group 0 interrupts arrive as FIQs, which this core does not take.
        if board.has_gic_registers() && k == gic::ICC_IGRPEN0 && value & 1 != 0 {
            return Err(Fault::Unimplemented);
        }
        let vcpu = self.vcpu_index();
        board
            .write_gic_register(vcpu, k, value)
            .ok_or(Fault::Undefined)?;
        // Unmasking a priority or ending an interrupt can expose the next one.
        self.irq = board.irq_pending(vcpu);
        if self.irq && self.daif & super::MASK_I == 0 {
            self.countdown = 0;
        }
        Ok(())
    }

    /// Address translation, cache maintenance and TLB invalidation.
    fn system_op(&mut self, board: &Board, k: u16, value: u64) -> Result<(), Fault> {
        let (_, op1, crn, crm, op2) = fields(k);
        let page = ((value << 20) as i64 >> 8) as u64;
        match (op1, crn, crm, op2) {
            (3, 7, 4, 1) => {
                let va = value & !(ZERO_BLOCK - 1);
                let user = self.el == 0;
                // The block lies in one page, so probing once validates the
                // whole block before writing. A fault is an ordinary write
                // fault at the address given: DC ZVA is a store, not cache
                // maintenance, and a kernel only resolves copy-on-write for
                // the former.
                let map_abort = |fault| match fault {
                    Fault::Abort { code, access, .. } => Fault::Abort {
                        va: value,
                        code,
                        access,
                        cache: false,
                    },
                    other => other,
                };
                self.probe_write_ram_block(board, va, ZERO_BLOCK as usize, user)
                    .map_err(map_abort)?;
                for offset in (0..ZERO_BLOCK).step_by(16) {
                    self.store(board, va + offset, 16, 0, user)
                        .map_err(map_abort)?;
                }
            }
            // Instruction cache maintenance bumps the code-page epoch so
            // cached decoded or translated pages refresh. `crm == 1` is
            // inner-shareable (`IC IALLUIS`) and synchronizes across vCPUs.
            (0, 7, 1 | 5, 0) => {
                let ep = self.ram.bump_ic_all_epoch();
                self.invalidate_fetch();
                if crm == 1 {
                    self.shootdown_tlb(board, TlbOp::CodeSync);
                    board.mark_code_synced(ep);
                }
            }
            (3, 7, 5, 1) => {
                let pa = self.cache_maint_pa(board, value, self.el == 0)?;
                let invalidated = self.ram.invalidate_code_range(pa & !4095, 4096);
                let ep = self.ram.code_epoch();
                if invalidated || board.code_sync_needed(ep) {
                    if let Some(pfn) = self.ram.pfn(pa) {
                        self.decode_cache.invalidate_pfn(pfn);
                    }
                    self.invalidate_fetch();
                    self.shootdown_tlb(board, TlbOp::CodeSync);
                    board.mark_code_synced(ep);
                }
            }
            // Data cache maintenance by VA validates translation/read permissions
            // (raising a CM=1 Data Abort on unmapped/inaccessible VAs). A Read-TLB
            // hit already proves stage-1 read permission (even under PAN, which is
            // strictly narrower than `walk_ignoring_pan`).
            (3, 7, 10 | 11 | 14, 1) => {
                self.cache_maint_pa(board, value, self.el == 0)?;
            }
            // `DC IVAC` (EL1 data cache invalidate by VA) requires stage-1 write
            // permission and ignores `PSTATE.PAN` (Arm ASL `CreateAccDescDC`: `pan = FALSE`).
            (0, 7, 6, 1) => {
                self.walk_ignoring_pan(value, Access::Write, false)
                    .map_err(|code| Fault::Abort {
                        va: value,
                        code,
                        access: Access::Write,
                        cache: true,
                    })?;
            }
            // Data cache maintenance by set/way (`DC ISW`/`CSW`/`CISW`) needs no action on coherent host RAM.
            (0, 7, 6 | 10 | 14, 2) => (),
            (0, 7, 8, 0..=3) => {
                let access = if op2 & 1 != 0 {
                    Access::Write
                } else {
                    Access::Read
                };
                self.sys.par = match self.walk_ignoring_pan(value, access, op2 & 2 != 0) {
                    Ok(pa) => pa & 0x0000_ffff_ffff_f000 | 1 << 11,
                    Err(code) => 1 | (code as u64) << 1 | 1 << 11,
                };
            }
            (0, 8, 3 | 7, 0) => {
                self.tlb.flush();
                board.set_low_has_global(self.vcpu_index(), false);
                self.invalidate_fetch();
                if crm == 3 {
                    self.queue_tlb_shootdown(board, TlbOp::All);
                }
            }
            (0, 8, 3 | 7, 2) => {
                let asid = self.regime.mask_asid((value >> 48) as u16);
                if self.tlb.flush_asid(asid) {
                    self.invalidate_fetch();
                }
                if crm == 3 {
                    self.queue_tlb_shootdown(board, TlbOp::Asid(asid));
                }
            }
            // VAE1/VALE1 carry an ASID in bits 63:48; VAAE1/VAALE1 match all ASIDs.
            (0, 8, 3 | 7, 1 | 5) => {
                let asid = self.regime.mask_asid((value >> 48) as u16);
                let wide = self.tlb.flush_page(page, Some(asid));
                self.invalidate_fetch_page(page, wide);
                if crm == 3 {
                    self.queue_tlb_shootdown(
                        board,
                        TlbOp::Page {
                            va: page,
                            asid: Some(asid),
                        },
                    );
                }
            }
            (0, 8, 3 | 7, 3 | 7) => {
                let wide = self.tlb.flush_page(page, None);
                self.invalidate_fetch_page(page, wide);
                if crm == 3 {
                    self.queue_tlb_shootdown(
                        board,
                        TlbOp::Page {
                            va: page,
                            asid: None,
                        },
                    );
                }
            }
            (0..=3, 7 | 8, ..) => return Err(Fault::Undefined),
            _ => return Err(Fault::Unimplemented),
        }
        Ok(())
    }

    /// MSR to a PSTATE field.
    pub fn pstate_write(&mut self, op1: u8, crm: u8, op2: u8) -> Result<(), Fault> {
        match (op1, op2) {
            (0, 4) if self.el > 0 && self.profile.has_pan() => self.set_pan(crm & 1 != 0),
            (0, 5) if self.el > 0 => self.set_mode(self.el, crm & 1 != 0),
            (3, 6 | 7) => {
                if self.el == 0 && self.regime.sctlr & SCTLR_UMA == 0 {
                    return Err(Self::trap(
                        key(0, op1 as u32, 4, crm as u32, op2 as u32),
                        31,
                        false,
                    ));
                }
                if op2 == 6 {
                    self.daif |= crm
                } else {
                    self.daif &= !crm;
                    if self.irq && self.daif & super::MASK_I == 0 {
                        self.countdown = 0;
                    }
                }
            }
            _ => return Err(Fault::Undefined),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::mmu::Regime;
    use super::super::tests::{machine, run};
    use super::*;

    const CNTP_TVAL_EL0: u16 = el0(14, 2, 0);

    /// `mrs x<rt>, reg` or `msr reg, x<rt>`.
    fn access(k: u16, rt: u32, read: bool) -> u32 {
        0xd500_0000 | (read as u32) << 21 | (k as u32) << 5 | rt
    }

    #[test]
    fn identification_and_unknown_registers() {
        let (mut cpu, board) = machine();
        assert_eq!(cpu.system_read(&board, MIDR_EL1, 0), Ok(MIDR_CORTEX_A57));
        assert_eq!(cpu.system_read(&board, el1(0, 4, 0), 0), Ok(ID_AA64PFR0));
        assert_eq!(cpu.system_read(&board, el1(0, 3, 7), 0), Ok(0));
        // PMCR_EL0 is absent; an unmodelled register is a gap.
        assert_eq!(
            cpu.system_read(&board, el0(9, 12, 0), 0),
            Err(Fault::Undefined)
        );
        assert_eq!(
            cpu.system_read(&board, el1(11, 0, 0), 0),
            Err(Fault::Unimplemented)
        );
        assert_eq!(cpu.system_write(&board, MIDR_EL1, 0), Err(Fault::Undefined));
    }

    #[test]
    fn el0_sees_only_what_el1_opens() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        cpu.el = 0;
        assert_eq!(cpu.system_read(&board, SCTLR_EL1, 0), Err(Fault::Undefined));
        assert!(matches!(
            cpu.system_read(&board, CTR_EL0, 3),
            Err(Fault::SystemTrap {
                rt: 3,
                read: true,
                ..
            })
        ));
        assert!(cpu.system_read(&board, CNTVCT_EL0, 0).is_err());
        // With SCTLR_EL1.DZE=0, EL0 sees DCZID_EL0.DZP=1; setting DZE=1 clears DZP.
        assert_eq!(cpu.system_read(&board, DCZID_EL0, 0), Ok(DCZID | DCZID_DZP));
        cpu.regime.sctlr |= SCTLR_DZE;
        assert_eq!(cpu.system_read(&board, DCZID_EL0, 0), Ok(DCZID));
        cpu.regime.sctlr &= !SCTLR_DZE;
        cpu.x[1] = 0x77;
        assert_eq!(cpu.system_write(&board, TPIDR_EL0, 1), Ok(()));
        assert_eq!(
            cpu.system_write(&board, TPIDRRO_EL0, 1),
            Err(Fault::Undefined)
        );
        cpu.regime.sctlr |= SCTLR_UCT;
        cpu.sys.cntkctl = 2;
        assert_eq!(cpu.system_read(&board, CTR_EL0, 0), Ok(CTR));
        assert!(cpu.system_read(&board, CNTVCT_EL0, 0).is_ok());
        // The trap syndrome names the register, direction and Rt.
        cpu.regime.sctlr = SCTLR_RESET;
        run(&mut cpu, &board, &[access(CTR_EL0, 3, true)]);
        assert_eq!(
            cpu.sys.esr,
            0x18 << 26 | 1 << 25 | 3 << 20 | 1 << 17 | 3 << 14 | 3 << 5 | 1
        );
    }

    #[test]
    fn floating_point_trap_control() {
        let (mut cpu, board) = machine();
        assert_eq!(cpu.system_read(&board, FPCR, 0), Err(Fault::FpDisabled));
        cpu.sys.cpacr = 1 << 20;
        assert!(cpu.check_fp().is_ok());
        cpu.el = 0;
        assert_eq!(cpu.check_fp(), Err(Fault::FpDisabled));
        cpu.sys.cpacr = 3 << 20;
        cpu.x[0] = u64::MAX;
        cpu.system_write(&board, FPCR, 0).unwrap();
        assert_eq!(cpu.fpcr as u64, FPCR_MASK);
    }

    #[test]
    fn stack_selection_and_flags() {
        let (mut cpu, board) = machine();
        cpu.sp = 0x100;
        cpu.x[0] = 0x200;
        // msr sp_el0, x0; msr spsel, #0; mrs x1, nzcv after setting flags.
        run(&mut cpu, &board, &[access(SP_EL0, 0, false), 0xd50040bf]);
        assert_eq!((cpu.sp, cpu.sp_sel), (0x200, false));
        assert_eq!(cpu.system_read(&board, SP_EL0, 0), Err(Fault::Undefined));
        run(&mut cpu, &board, &[0xd50041bf, 0xd50343df, 0xd50342ff]);
        assert_eq!((cpu.sp, cpu.daif), (0x100, 0b1101));
    }

    #[test]
    fn timers() {
        let (mut cpu, board) = machine();
        cpu.x[0] = 1;
        cpu.x[1] = 0;
        cpu.system_write(&board, CNTV_CVAL_EL0, 1).unwrap();
        cpu.system_write(&board, CNTV_CTL_EL0, 0).unwrap();
        assert_eq!(cpu.system_read(&board, CNTV_CTL_EL0, 0), Ok(5));
        assert_eq!(cpu.timer_lines(board.clock.now()), [true, false]);
        cpu.x[0] = 3;
        cpu.system_write(&board, CNTV_CTL_EL0, 0).unwrap();
        assert_eq!(cpu.timer_lines(board.clock.now()), [false, false]);
        cpu.x[1] = 0x7fff_ffff;
        cpu.system_write(&board, CNTP_TVAL_EL0, 1).unwrap();
        let left = cpu.system_read(&board, CNTP_TVAL_EL0, 0).unwrap();
        assert!(left > 0x7f00_0000 && left <= 0x7fff_ffff);
    }

    #[test]
    fn zero_block_and_address_translation() {
        let (mut cpu, board) = machine();
        board.ram.fill_bytes(0x4000_1000, 128, 0xff).unwrap();
        cpu.x[0] = 0x4000_1047;
        cpu.system_write(&board, DC_ZVA, 0).unwrap();
        let mut bytes = [0u8; 128];
        board.ram.read_bytes(0x4000_1000, &mut bytes).unwrap();
        assert!(bytes[..64].iter().all(|&b| b == 0xff) && bytes[64..].iter().all(|&b| b == 0));
        cpu.x[0] = 0x9000_0047;
        assert!(matches!(
            cpu.system_write(&board, DC_ZVA, 0),
            Err(Fault::Abort {
                va: 0x9000_0047,
                cache: false,
                ..
            })
        ));
        cpu.x[0] = 0x4000_1234;
        cpu.system_write(&board, key(1, 0, 7, 8, 0), 0).unwrap();
        assert_eq!(cpu.sys.par, 0x4000_1000 | 1 << 11);
    }

    #[test]
    fn address_space_switch_keeps_translations() {
        let (mut cpu, board) = machine();
        cpu.load(&board, 0x4000_2000, 8, false).unwrap();
        assert!(cpu.tlb.lookup(0x4000_2000, Access::Read, false).is_some());
        cpu.x[0] = 7 << 48;
        cpu.system_write(&board, TTBR0_EL1, 0).unwrap();
        assert!(cpu.tlb.lookup(0x4000_2000, Access::Read, false).is_none());
        cpu.x[0] = 0;
        cpu.system_write(&board, TTBR0_EL1, 0).unwrap();
        assert!(cpu.tlb.lookup(0x4000_2000, Access::Read, false).is_some());
        // TLBI VMALLE1 drops everything.
        cpu.system_write(&board, key(1, 0, 8, 7, 0), 0).unwrap();
        assert!(cpu.tlb.lookup(0x4000_2000, Access::Read, false).is_none());
    }

    /// Maps VA 0x4000_0000 with one 2 MiB block and turns the MMU on.
    fn block_mapped() -> (Cpu, Board) {
        let (mut cpu, board) = machine();
        let entry = |pa: u64, value: u64| {
            board.ram.write_bytes(pa, &value.to_le_bytes()).unwrap();
        };
        entry(0x4000_1008, 0x4000_2000 | 3);
        entry(0x4000_2000, 0x4000_0000 | 1 << 10 | 1);
        cpu.regime = Regime {
            sctlr: 1,
            tcr: 25 | 25 << 16 | 1 << 37,
            ttbr: [0x4000_1000, 0],
            pan: false,
        };
        (cpu, board)
    }

    #[test]
    fn invalidating_a_block_drops_every_page_of_it() {
        let (mut cpu, board) = block_mapped();
        cpu.load(&board, 0x4000_8000, 8, false).unwrap();
        cpu.load(&board, 0x4000_9000, 8, false).unwrap();
        assert!(cpu.tlb.lookup(0x4000_9000, Access::Read, false).is_some());
        // Linux issues one TLBI VAE1 per block, naming its first page.
        cpu.x[0] = 0x4000_0000 >> 12;
        cpu.system_write(&board, key(1, 0, 8, 7, 1), 0).unwrap();
        assert!(cpu.tlb.lookup(0x4000_8000, Access::Read, false).is_none());
        assert!(cpu.tlb.lookup(0x4000_9000, Access::Read, false).is_none());
    }

    #[test]
    fn invalidation_reaches_tagged_addresses() {
        let (mut cpu, board) = block_mapped();
        let tagged = 0xab00_0000_4000_8000;
        cpu.load(&board, tagged, 8, false).unwrap();
        assert!(cpu.tlb.lookup(tagged, Access::Read, false).is_some());
        cpu.x[0] = 0x4000_8000 >> 12;
        cpu.system_write(&board, key(1, 0, 8, 7, 5), 0).unwrap();
        assert!(cpu.tlb.lookup(tagged, Access::Read, false).is_none());
    }

    #[test]
    fn writes_to_read_only_registers_are_undefined() {
        let (mut cpu, board) = machine();
        cpu.regime.sctlr |= SCTLR_UCT;
        for k in [
            CTR_EL0, DCZID_EL0, CNTVCT_EL0, CNTPCT_EL0, ISR_EL1, CCSIDR_EL1, OSLSR_EL1,
        ] {
            assert_eq!(
                cpu.system_write(&board, k, 0),
                Err(Fault::Undefined),
                "{k:#x}"
            );
        }
        // The same from EL0, where a process must not be able to stop the VM.
        cpu.set_mode(0, false);
        assert_eq!(
            cpu.system_write(&board, DCZID_EL0, 0),
            Err(Fault::Undefined)
        );
        assert_eq!(cpu.system_write(&board, CTR_EL0, 0), Err(Fault::Undefined));
    }

    #[test]
    fn user_code_cannot_stop_the_machine() {
        let (mut cpu, board) = machine();
        // Implementation-defined and debug-channel registers, and a
        // system instruction with no model, all in the EL0 encoding space.
        let unmodelled = [key(3, 3, 15, 0, 0), key(3, 3, 11, 0, 0), key(2, 3, 0, 1, 0)];
        for k in unmodelled {
            assert_eq!(cpu.system_read(&board, k, 0), Err(Fault::Unimplemented));
        }
        cpu.set_mode(0, false);
        for k in unmodelled {
            assert_eq!(
                cpu.system_read(&board, k, 0),
                Err(Fault::Undefined),
                "{k:#x}"
            );
            assert_eq!(
                cpu.system_write(&board, k, 0),
                Err(Fault::Undefined),
                "{k:#x}"
            );
        }
        assert_eq!(
            cpu.system_write(&board, key(1, 3, 7, 15, 1), 0),
            Err(Fault::Undefined)
        );
    }

    #[test]
    fn timer_condition_is_unsigned() {
        let timer = |compare| Timer {
            control: 1,
            compare,
        };
        assert!(timer(100).fired(100) && timer(100).fired(101) && !timer(100).fired(99));
        // A guest parks a timer by setting the largest compare value.
        assert!(!timer(u64::MAX).fired(5));
        assert!(!timer(1 << 63).fired(5));
        assert!(
            !Timer {
                control: 3,
                compare: 0
            }
            .fired(5)
        );
        assert!(
            !Timer {
                control: 0,
                compare: 0
            }
            .fired(5)
        );
        let (mut cpu, board) = machine();
        cpu.x[0] = u64::MAX;
        cpu.system_write(&board, CNTV_CVAL_EL0, 0).unwrap();
        cpu.x[0] = 1;
        cpu.system_write(&board, CNTV_CTL_EL0, 0).unwrap();
        assert_eq!(cpu.system_read(&board, CNTV_CTL_EL0, 0), Ok(1));
        assert_eq!(cpu.timer_lines(board.clock.now()), [false, false]);
    }

    #[test]
    fn feat_pan_profile_gating_span_and_eret() {
        // Cortex-A57 advertises PAN=0 and treats PAN sysreg/MSR imm as Undefined.
        let (mut a57, board) = machine();
        assert_eq!(a57.system_read(&board, el1(0, 7, 1), 0), Ok(0));
        assert_eq!(a57.system_read(&board, PAN, 0), Err(Fault::Undefined));
        assert_eq!(a57.system_write(&board, PAN, 0), Err(Fault::Undefined));
        assert_eq!(a57.pstate_write(0, 1, 4), Err(Fault::Undefined));

        // Neoverse-N1 advertises ID_AA64MMFR1_EL1.PAN=1 and supports MRS/MSR PAN,
        // MSR PAN #imm, SCTLR_EL1.SPAN on exception entry, and SPSR.PAN on ERET.
        let (mut n1, board) = machine();
        n1.profile = Profile::NeoverseN1;
        assert_eq!(n1.system_read(&board, el1(0, 7, 1), 0), Ok(ID_AA64MMFR1_N1));
        assert_eq!(n1.system_read(&board, PAN, 0), Ok(0));
        n1.pstate_write(0, 1, 4).unwrap();
        assert_eq!(n1.system_read(&board, PAN, 0), Ok(1 << 22));
        assert_eq!(n1.pstate() & (1 << 22), 1 << 22);
        n1.x[0] = 0;
        n1.system_write(&board, PAN, 0).unwrap();
        assert_eq!(n1.system_read(&board, PAN, 0), Ok(0));

        // With SCTLR_EL1.SPAN=1 (reset), taking an exception keeps PAN=0.
        assert_ne!(n1.regime.sctlr & SCTLR_SPAN, 0);
        n1.enter(0, 0x1000);
        assert!(!n1.regime.pan);

        // Clearing SCTLR_EL1.SPAN makes exception entry set PAN=1 while saving
        // old PAN=0 into SPSR_EL1[22], and ERET restores PAN=0.
        n1.regime.sctlr &= !SCTLR_SPAN;
        n1.enter(0, 0x2000);
        assert!(n1.regime.pan);
        assert_eq!(n1.sys.spsr & (1 << 22), 0);
        n1.exception_return();
        assert!(!n1.regime.pan);

        // EL0 cannot access PAN via MRS/MSR or MSR PAN, #imm.
        n1.set_mode(0, false);
        assert_eq!(n1.system_read(&board, PAN, 0), Err(Fault::Undefined));
        assert_eq!(n1.pstate_write(0, 1, 4), Err(Fault::Undefined));
    }

    #[test]
    fn el0_ro_sysreg_writes_cntfrq_and_cache_maint_faults() {
        let (mut cpu, board) = machine();
        // EL1 writing read-only CNTFRQ_EL0 must be Undefined (not Unimplemented).
        assert_eq!(
            cpu.system_write(&board, CNTFRQ_EL0, 0),
            Err(Fault::Undefined)
        );
        // SYSL (`op0 == 1` read) is Undefined.
        assert_eq!(cpu.system_read(&board, DC_ZVA, 0), Err(Fault::Undefined));

        // At EL0 with SCTLR_UCT=0 and CNTKCTL=0, writing read-only EL0 registers must
        // raise Undefined rather than SystemTrap.
        cpu.set_mode(0, false);
        assert_eq!(cpu.system_write(&board, CTR_EL0, 0), Err(Fault::Undefined));
        assert_eq!(
            cpu.system_write(&board, CNTVCT_EL0, 0),
            Err(Fault::Undefined)
        );
        assert_eq!(
            cpu.system_write(&board, CNTFRQ_EL0, 0),
            Err(Fault::Undefined)
        );

        // IC IVAU and DC CVAC on an unmapped VA (MMU on, T0SZ=25, empty TTBR0) must
        // raise Data Abort with `cache: true`.
        cpu.set_mode(1, true);
        cpu.regime.tcr = 25 | (25 << 16) | (2 << 32);
        cpu.regime.ttbr = [0x4000_2000, 0x4000_2000];
        cpu.regime.sctlr |= 1;
        cpu.x[0] = 0x1000;
        assert!(matches!(
            cpu.system_write(&board, IC_IVAU, 0),
            Err(Fault::Abort {
                va: 0x1000,
                cache: true,
                ..
            })
        ));
        assert!(matches!(
            cpu.system_write(&board, DC_CVAC, 0),
            Err(Fault::Abort {
                va: 0x1000,
                cache: true,
                ..
            })
        ));
        // DC IVAC on an unmapped VA must raise Data Abort with Write + cache=true.
        const DC_IVAC: u16 = key(1, 0, 7, 6, 1);
        assert!(matches!(
            cpu.system_write(&board, DC_IVAC, 0),
            Err(Fault::Abort {
                va: 0x1000,
                access: Access::Write,
                cache: true,
                ..
            })
        ));
        // Unallocated (op1=0, crn=7, crm=10, op2=1) must fault as Undefined (not no-op).
        assert_eq!(
            cpu.system_write(&board, key(1, 0, 7, 10, 1), 0),
            Err(Fault::Undefined)
        );
    }

    #[test]
    fn ic_ivau_coalesces_redundant_smp_code_sync_and_preserves_smc_coherence() {
        use crate::ram::Ram;
        use std::sync::Arc;

        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Board::new(Arc::clone(&ram), 2, None);
        let mut cpu = Cpu::new(Arc::clone(&ram), 0x4000_0000, 0);

        let page_pa = 0x4001_0000u64;
        let pfn = ram.pfn(page_pa).unwrap();

        // 1. 64 cache lines of `IC IVAU` on a non-code page trigger ZERO shootdowns.
        for off in (0..4096u64).step_by(64) {
            cpu.x[0] = page_pa + off;
            assert_eq!(cpu.system_write(&board, IC_IVAU, 0), Ok(()));
            assert_eq!(cpu.system_write(&board, DC_CVAU, 0), Ok(()));
        }
        assert_eq!(
            board.tlb_epoch(),
            0,
            "non-code page IC IVAU must not broadcast redundant CodeSync shootdowns"
        );

        // 2. After marking & modifying a code page (`clear_code_page` bumps `code_epoch`),
        //    the first `IC IVAU` broadcasts exactly ONE `CodeSync`, and the remaining 63
        //    cache lines on that page broadcast ZERO additional shootdowns.
        ram.mark_code_page(pfn);
        assert!(ram.clear_code_page(pfn));
        for off in (0..4096u64).step_by(64) {
            cpu.x[0] = page_pa + off;
            assert_eq!(cpu.system_write(&board, IC_IVAU, 0), Ok(()));
        }
        assert_eq!(
            board.tlb_epoch(),
            1,
            "64x IC IVAU across one modified code page must broadcast exactly 1 CodeSync"
        );

        // 3. If the page is still marked as a code page when `IC IVAU` arrives (e.g.
        //    written via non-SMC path or unmarked alias), iteration 0 invalidates it and
        //    broadcasts exactly ONE `CodeSync`; iterations 1..63 broadcast zero.
        ram.mark_code_page(pfn);
        for off in (0..4096u64).step_by(64) {
            cpu.x[0] = page_pa + off;
            assert_eq!(cpu.system_write(&board, IC_IVAU, 0), Ok(()));
        }
        assert_eq!(
            board.tlb_epoch(),
            2,
            "64x IC IVAU on a live code page must invalidate and broadcast exactly 1 CodeSync"
        );

        // 4. `IC IALLUIS` bumps `code_epoch` and syncs it, so subsequent non-code `IC IVAU`
        //    does not emit an extra redundant `CodeSync`.
        const IC_IALLUIS: u16 = key(1, 0, 7, 1, 0);
        assert_eq!(cpu.system_write(&board, IC_IALLUIS, 0), Ok(()));
        assert_eq!(board.tlb_epoch(), 3);
        cpu.x[0] = page_pa;
        assert_eq!(cpu.system_write(&board, IC_IVAU, 0), Ok(()));
        assert_eq!(
            board.tlb_epoch(),
            3,
            "IC IALLUIS must mark its bumped code_epoch synced"
        );
    }

    #[test]
    fn sysreg_spec_boundaries_wo_debug_id_and_dc_ivac_pan() {
        let (mut cpu, board) = machine();

        // 1. OSLAR_EL1 is write-only: MRS must be Undefined (not Unimplemented).
        assert_eq!(cpu.system_read(&board, OSLAR_EL1, 0), Err(Fault::Undefined));
        cpu.x[0] = 1;
        assert_eq!(cpu.system_write(&board, OSLAR_EL1, 0), Ok(()));
        assert_eq!(cpu.system_read(&board, OSLSR_EL1, 0), Ok(10));

        // 2. Unallocated CRm=0 ID space (outside MIDR/MPIDR/REVIDR) is Undefined.
        for op2 in [1, 2, 3, 4, 7] {
            assert_eq!(
                cpu.system_read(&board, el1(0, 0, op2), 0),
                Err(Fault::Undefined),
                "CRm=0 op2={op2}"
            );
        }

        // 3. DBGBVR/BCR accept 0..6 and DBGWVR/WCR accept 0..4; higher indices are Undefined.
        assert_eq!(cpu.system_read(&board, key(2, 0, 0, 5, 4), 0), Ok(0));
        assert_eq!(cpu.system_read(&board, key(2, 0, 0, 5, 5), 0), Ok(0));
        assert_eq!(cpu.system_read(&board, key(2, 0, 0, 3, 6), 0), Ok(0));
        assert_eq!(cpu.system_read(&board, key(2, 0, 0, 3, 7), 0), Ok(0));
        for &(crm, op2) in &[(6, 4), (6, 5), (15, 4), (4, 6), (4, 7), (15, 7)] {
            let k = key(2, 0, 0, crm, op2);
            assert_eq!(cpu.system_read(&board, k, 0), Err(Fault::Undefined));
            assert_eq!(cpu.system_write(&board, k, 0), Err(Fault::Undefined));
        }

        // 4. DCZID_EL0 at EL1 ignores SCTLR_EL1.DZE (DZP=0); at EL0 DZP reflects !DZE.
        cpu.regime.sctlr &= !SCTLR_DZE;
        assert_eq!(cpu.system_read(&board, DCZID_EL0, 0), Ok(DCZID));
        cpu.set_mode(0, false);
        assert_eq!(cpu.system_read(&board, DCZID_EL0, 0), Ok(DCZID | DCZID_DZP));
        cpu.regime.sctlr |= SCTLR_DZE;
        assert_eq!(cpu.system_read(&board, DCZID_EL0, 0), Ok(DCZID));

        // 5. Under FEAT_PAN (PAN=1), DC IVAC ignores PAN on an EL0-writable page,
        //    whereas DC ZVA enforces PAN and raises a Data Abort (`cache: false`).
        let (mut n1, board) = block_mapped();
        n1.profile = Profile::NeoverseN1;
        // Mark the 2 MiB block entry at 0x4000_2000 as AP[2:1] = 0b01 (EL0+EL1 RW).
        let pte = 0x4000_0000u64 | (1 << 10) | (1 << 6) | 1;
        board
            .ram
            .write_bytes(0x4000_2000, &pte.to_le_bytes())
            .unwrap();
        n1.set_pan(true);
        n1.x[0] = 0x4000_8000;
        const DC_IVAC: u16 = key(1, 0, 7, 6, 1);
        assert_eq!(n1.system_write(&board, DC_IVAC, 0), Ok(()));
        assert!(matches!(
            n1.system_write(&board, DC_ZVA, 0),
            Err(Fault::Abort {
                va: 0x4000_8000,
                access: Access::Write,
                cache: false,
                ..
            })
        ));
    }
}
