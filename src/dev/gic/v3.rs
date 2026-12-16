//! GICv3: affinity routing, a redistributor per vCPU and a CPU interface in
//! system registers.
//!
//! The model has one security state (`GICD_CTLR.DS`) and no LPIs. It delivers
//! group 1 as IRQ. Group 0 would arrive as FIQ, which the CPU core lacks, so
//! the core stops the machine when a guest enables that group.

use super::bank::{Bank, Register};
use super::{CpuMask, SPI_BANKS, SPIS, SPURIOUS, affinity, cpu_at, only, set_bit};
use crate::cpu::decode::key;

/// One bit per vCPU in a [`CpuMask`].
pub const MAX_CPUS: usize = CpuMask::BITS as usize;

/// Redistributor frames, relative to the distributor.
pub const REDISTRIBUTORS: u64 = 0xa_0000;
/// The control frame and the SGI frame of one redistributor.
pub const REDISTRIBUTOR_SIZE: u64 = 0x2_0000;
const SGI_FRAME: u64 = 0x1_0000;
pub const DISTRIBUTOR_SIZE: u64 = 0x1_0000;

const GICD_CTLR: u64 = 0x0000;
const GICD_TYPER: u64 = 0x0004;
const GICD_IIDR: u64 = 0x0008;
const GICD_IROUTER: u64 = 0x6000;
const GICD_IROUTER_END: u64 = 0x7fff;
/// Both frames carry the architecture version here.
const PIDR2: u64 = 0xffe8;
const GICV3_PIDR2: u32 = 0x3b;
const ARM_IIDR: u32 = 0x43b;

const CTLR_GROUP0: u32 = 1 << 0;
const CTLR_GROUP1: u32 = 1 << 1;
/// Affinity routing is always on and there is one security state.
const CTLR_FIXED: u32 = 1 << 4 | 1 << 6;

const TYPER_ID_BITS: u32 = (10 - 1) << 19;
const TYPER_NO_1_OF_N: u32 = 1 << 25;

const GICR_IIDR: u64 = 0x0004;
const GICR_TYPER: u64 = 0x0008;
const GICR_TYPER_AFFINITY: u64 = 0x000c;
const GICR_WAKER: u64 = 0x0014;
const GICR_TYPER_LAST: u32 = 1 << 4;
const WAKER_PROCESSOR_SLEEP: u32 = 1 << 1;
const WAKER_CHILDREN_ASLEEP: u32 = 1 << 2;

pub const ICC_PMR: u16 = key(3, 0, 4, 6, 0);
const ICC_IAR0: u16 = key(3, 0, 12, 8, 0);
const ICC_EOIR0: u16 = key(3, 0, 12, 8, 1);
const ICC_HPPIR0: u16 = key(3, 0, 12, 8, 2);
const ICC_BPR0: u16 = key(3, 0, 12, 8, 3);
const ICC_AP0R0: u16 = key(3, 0, 12, 8, 4);
const ICC_AP1R0: u16 = key(3, 0, 12, 9, 0);
const ICC_DIR: u16 = key(3, 0, 12, 11, 1);
const ICC_RPR: u16 = key(3, 0, 12, 11, 3);
const ICC_SGI1R: u16 = key(3, 0, 12, 11, 5);
const ICC_ASGI1R: u16 = key(3, 0, 12, 11, 6);
const ICC_SGI0R: u16 = key(3, 0, 12, 11, 7);
const ICC_IAR1: u16 = key(3, 0, 12, 12, 0);
const ICC_EOIR1: u16 = key(3, 0, 12, 12, 1);
const ICC_HPPIR1: u16 = key(3, 0, 12, 12, 2);
const ICC_BPR1: u16 = key(3, 0, 12, 12, 3);
const ICC_CTLR: u16 = key(3, 0, 12, 12, 4);
const ICC_SRE: u16 = key(3, 0, 12, 12, 5);
pub const ICC_IGRPEN0: u16 = key(3, 0, 12, 12, 6);
const ICC_IGRPEN1: u16 = key(3, 0, 12, 12, 7);

/// The CPU interface compares five priority bits, all of which can preempt.
const PRIORITY_MASK: u8 = 0xf8;
const PRIORITY_SHIFT: u32 = 3;
const IDLE_PRIORITY: u8 = 0xff;
const MIN_BINARY_POINT: [u8; 2] = [2, 3];

const ICC_CTLR_COMMON_BPR: u32 = 1 << 0;
const ICC_CTLR_EOI_MODE: u32 = 1 << 1;
const ICC_CTLR_PRIORITY_BITS: u32 = (5 - 1) << 8;
/// System register access is on and cannot be bypassed.
const ICC_SRE_FIXED: u64 = 7;

/// Whether `k` names a GICv3 CPU interface register.
pub fn is_interface_register(k: u16) -> bool {
    k == ICC_PMR || (ICC_IAR0..=ICC_IGRPEN1).contains(&k)
}

/// One vCPU's redistributor and CPU interface.
struct Interface {
    private: Bank,
    asleep: bool,
    group1_on: bool,
    control: u32,
    priority_mask: u8,
    /// Binary points of group 0 and group 1.
    binary_point: [u8; 2],
    /// One bit per preemption level that group 0 and group 1 hold active.
    active_priorities: [u32; 2],
}

impl Interface {
    fn new() -> Self {
        Self {
            private: Bank::default(),
            asleep: true,
            group1_on: false,
            control: 0,
            priority_mask: 0,
            binary_point: MIN_BINARY_POINT,
            active_priorities: [0; 2],
        }
    }

    /// The priority bits that decide whether group 1 preempts.
    fn group_mask(&self) -> u8 {
        let ignored = if self.control & ICC_CTLR_COMMON_BPR != 0 {
            self.binary_point[0] + 1
        } else {
            self.binary_point[1]
        };
        (0xff_u32 << ignored) as u8
    }

    fn running_priority(&self) -> u8 {
        match self.active_priorities[0] | self.active_priorities[1] {
            0 => IDLE_PRIORITY,
            active => (active.trailing_zeros() << PRIORITY_SHIFT) as u8,
        }
    }

    fn accepts(&self, priority: u8) -> bool {
        priority < self.priority_mask && priority & self.group_mask() < self.running_priority()
    }

    fn activate_priority(&mut self, priority: u8) {
        let level = (priority & self.group_mask()) >> PRIORITY_SHIFT;
        self.active_priorities[1] |= 1 << level;
    }

    fn drop_priority(&mut self) {
        let active = &mut self.active_priorities[1];
        *active &= active.wrapping_sub(1);
    }
}

pub struct GicV3 {
    groups_on: u32,
    cpus: Vec<Interface>,
    spis: [Bank; SPI_BANKS],
    /// The affinity each SPI is routed to.
    routes: [u64; SPIS],
}

impl GicV3 {
    pub fn new(vcpus: usize) -> Self {
        assert!((1..=MAX_CPUS).contains(&vcpus), "GICv3 vCPU count");
        Self {
            groups_on: 0,
            cpus: (0..vcpus).map(|_| Interface::new()).collect(),
            spis: Default::default(),
            routes: [0; SPIS],
        }
    }

    pub fn set_private(&mut self, cpu: usize, id: usize, level: bool) {
        if id < 32
            && let Some(iface) = self.cpus.get_mut(cpu)
        {
            iface.private.set_level(id, level);
        }
    }

    /// Returns `true` iff the line level changed.
    pub fn set_shared(&mut self, spi: usize, level: bool) -> bool {
        self.spis
            .get_mut(spi / 32)
            .is_some_and(|bank| bank.set_level(spi % 32, level))
    }

    /// Latches `spi` pending until a vCPU acknowledges it.
    pub fn signal_shared(&mut self, spi: usize) {
        if let Some(bank) = self.spis.get_mut(spi / 32) {
            set_bit(&mut bank.latched, spi % 32, true);
        }
    }

    /// The vCPU that `GICD_IROUTER` names for `spi`, if it exists.
    fn routed_cpu(&self, spi: usize) -> Option<usize> {
        let route = *self.routes.get(spi)?;
        cpu_at(route).filter(|&cpu| cpu < self.cpus.len())
    }

    pub fn spi_targets(&self, spi: usize) -> CpuMask {
        self.routed_cpu(spi).map_or(0, only)
    }

    fn all_cpus(&self) -> CpuMask {
        CpuMask::MAX >> (MAX_CPUS - self.cpus.len())
    }

    /// The most urgent enabled group 1 interrupt for `cpu`, with its priority.
    fn highest_pending(&self, cpu: usize) -> Option<(usize, u8)> {
        let iface = &self.cpus[cpu];
        if self.groups_on & CTLR_GROUP1 == 0 || !iface.group1_on {
            return None;
        }

        let private = &iface.private;
        let mut best = private.highest(private.deliverable() & private.group);
        for (index, bank) in self.spis.iter().enumerate() {
            let routed = bank.select(bank.deliverable() & bank.group, |bit| {
                self.routed_cpu(index * 32 + bit) == Some(cpu)
            });
            if let Some((bit, priority)) = bank.highest(routed)
                && best.is_none_or(|(_, urgent)| priority < urgent)
            {
                best = Some((32 + index * 32 + bit, priority));
            }
        }
        best
    }

    /// The interrupt `cpu` would acknowledge next, with its priority.
    fn best(&self, cpu: usize) -> Option<(usize, u8)> {
        self.highest_pending(cpu)
            .filter(|&(_, priority)| self.cpus[cpu].accepts(priority))
    }

    pub fn pending(&self, cpu: usize) -> bool {
        self.best(cpu).is_some()
    }

    fn acknowledge(&mut self, cpu: usize) -> u32 {
        let Some((id, priority)) = self.best(cpu) else {
            return SPURIOUS;
        };
        self.cpus[cpu].activate_priority(priority);
        self.bank_mut(cpu, id / 32).unwrap().acknowledge(id % 32);
        id as u32
    }

    fn deactivate(&mut self, cpu: usize, id: usize) -> CpuMask {
        let Some(bank) = self.bank_mut(cpu, id / 32) else {
            return only(cpu);
        };
        set_bit(&mut bank.active, id % 32, false);
        let routed = id.checked_sub(32).map_or(0, |spi| self.spi_targets(spi));
        only(cpu) | routed
    }

    fn bank_mut(&mut self, cpu: usize, index: usize) -> Option<&mut Bank> {
        match index.checked_sub(1) {
            None => Some(&mut self.cpus[cpu].private),
            Some(shared) => self.spis.get_mut(shared),
        }
    }

    /// Splits a redistributor offset into its vCPU and frame offset.
    fn redistributor(&self, offset: u64) -> Option<(usize, u64)> {
        let offset = offset.checked_sub(REDISTRIBUTORS)?;
        let cpu = (offset / REDISTRIBUTOR_SIZE) as usize;
        (cpu < self.cpus.len()).then_some((cpu, offset % REDISTRIBUTOR_SIZE))
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        let value = match self.redistributor(offset) {
            Some((cpu, frame)) => self.read_redistributor(cpu, frame, size),
            None => self.read_distributor(offset, size),
        };
        value as u64
    }

    fn read_distributor(&self, offset: u64, size: usize) -> u32 {
        if let Some((index, register)) = Register::locate(offset) {
            // Interrupts below 32 live in the redistributors.
            let bank = index.checked_sub(1).and_then(|i| self.spis.get(i));
            return bank.map_or(0, |bank| bank.read(register, size));
        }
        match offset {
            GICD_CTLR => self.groups_on | CTLR_FIXED,
            GICD_TYPER => SPI_BANKS as u32 | TYPER_ID_BITS | TYPER_NO_1_OF_N,
            GICD_IIDR => ARM_IIDR,
            GICD_IROUTER..=GICD_IROUTER_END => {
                let (spi, shift) = Self::route_field(offset);
                let route = spi.and_then(|spi| self.routes.get(spi));
                route.map_or(0, |route| (route >> shift) as u32)
            }
            PIDR2 => GICV3_PIDR2,
            _ => 0,
        }
    }

    /// The SPI and bit position of one half of a 64-bit `GICD_IROUTER`.
    fn route_field(offset: u64) -> (Option<usize>, u32) {
        let id = (offset - GICD_IROUTER) as usize / 8;
        (id.checked_sub(32), (offset as u32 & 4) * 8)
    }

    fn read_redistributor(&self, cpu: usize, offset: u64, size: usize) -> u32 {
        let iface = &self.cpus[cpu];
        if let Some(offset) = offset.checked_sub(SGI_FRAME) {
            return match Register::locate(offset) {
                Some((0, register)) => iface.private.read(register, size),
                _ => 0,
            };
        }
        match offset {
            GICR_IIDR => ARM_IIDR,
            GICR_TYPER => {
                let last = cpu + 1 == self.cpus.len();
                (cpu as u32) << 8 | if last { GICR_TYPER_LAST } else { 0 }
            }
            GICR_TYPER_AFFINITY => affinity(cpu) as u32,
            GICR_WAKER if iface.asleep => WAKER_PROCESSOR_SLEEP | WAKER_CHILDREN_ASLEEP,
            PIDR2 => GICV3_PIDR2,
            _ => 0,
        }
    }

    /// Applies an MMIO write and returns the vCPUs whose deliverable IRQ state
    /// may have changed.
    pub fn write(&mut self, offset: u64, size: usize, value: u64) -> CpuMask {
        let value = value as u32;
        match self.redistributor(offset) {
            Some((cpu, frame)) => self.write_redistributor(cpu, frame, size, value),
            None => self.write_distributor(offset, size, value),
        }
    }

    fn write_distributor(&mut self, offset: u64, size: usize, value: u32) -> CpuMask {
        if let Some((index, register)) = Register::locate(offset) {
            let bank = index.checked_sub(1).and_then(|i| self.spis.get_mut(i));
            let Some(bank) = bank else {
                return 0;
            };
            bank.write(register, size, value);
            return self.all_cpus();
        }
        match offset {
            GICD_CTLR => self.groups_on = value & (CTLR_GROUP0 | CTLR_GROUP1),
            GICD_IROUTER..=GICD_IROUTER_END => {
                const AFFINITY: u64 = 0xff_00ff_ffff;
                let (spi, shift) = Self::route_field(offset);
                let Some(route) = spi.and_then(|spi| self.routes.get_mut(spi)) else {
                    return 0;
                };
                let kept = *route & !(0xffff_ffff << shift);
                *route = (kept | (value as u64) << shift) & AFFINITY;
            }
            _ => return 0,
        }
        self.all_cpus()
    }

    fn write_redistributor(&mut self, cpu: usize, offset: u64, size: usize, value: u32) -> CpuMask {
        let iface = &mut self.cpus[cpu];
        if let Some(offset) = offset.checked_sub(SGI_FRAME) {
            if let Some((0, register)) = Register::locate(offset) {
                iface.private.write(register, size, value);
            }
        } else if offset == GICR_WAKER {
            iface.asleep = value & WAKER_PROCESSOR_SLEEP != 0;
        }
        only(cpu)
    }

    /// Reads a CPU interface register. `None` means it is undefined.
    pub fn read_interface(&mut self, cpu: usize, k: u16) -> Option<u64> {
        let iface = &self.cpus[cpu];
        Some(match k {
            ICC_PMR => iface.priority_mask as u64,
            // Group 0 can never be enabled, so nothing is pending in it.
            ICC_IAR0 | ICC_HPPIR0 => SPURIOUS as u64,
            ICC_IAR1 => self.acknowledge(cpu) as u64,
            // Priorities do not hide an interrupt from this register.
            ICC_HPPIR1 => {
                let highest = self.highest_pending(cpu);
                highest.map_or(SPURIOUS as u64, |(id, _)| id as u64)
            }
            ICC_BPR0 => iface.binary_point[0] as u64,
            ICC_BPR1 => iface.binary_point[1] as u64,
            ICC_AP0R0 => iface.active_priorities[0] as u64,
            ICC_AP1R0 => iface.active_priorities[1] as u64,
            ICC_RPR => iface.running_priority() as u64,
            ICC_CTLR => (iface.control | ICC_CTLR_PRIORITY_BITS) as u64,
            ICC_SRE => ICC_SRE_FIXED,
            ICC_IGRPEN0 => 0,
            ICC_IGRPEN1 => iface.group1_on as u64,
            _ => return None,
        })
    }

    /// Writes a CPU interface register and returns the vCPUs whose IRQ state
    /// may have changed. `None` means the register is undefined.
    pub fn write_interface(&mut self, cpu: usize, k: u16, value: u64) -> Option<CpuMask> {
        let iface = &mut self.cpus[cpu];
        match k {
            ICC_PMR => iface.priority_mask = value as u8 & PRIORITY_MASK,
            ICC_BPR0 => iface.binary_point[0] = (value as u8 & 7).max(MIN_BINARY_POINT[0]),
            ICC_BPR1 => iface.binary_point[1] = (value as u8 & 7).max(MIN_BINARY_POINT[1]),
            ICC_AP0R0 => iface.active_priorities[0] = value as u32,
            ICC_AP1R0 => iface.active_priorities[1] = value as u32,
            ICC_CTLR => {
                iface.control = value as u32 & (ICC_CTLR_COMMON_BPR | ICC_CTLR_EOI_MODE);
            }
            ICC_EOIR1 => return Some(self.end(cpu, value)),
            ICC_DIR if iface.control & ICC_CTLR_EOI_MODE != 0 => {
                return Some(self.deactivate(cpu, interrupt_id(value)));
            }
            ICC_SGI1R | ICC_ASGI1R => return Some(self.generate_sgi(cpu, value, true)),
            ICC_SGI0R => return Some(self.generate_sgi(cpu, value, false)),
            ICC_IGRPEN1 => iface.group1_on = value & 1 != 0,
            // Nothing to end in group 0, or no effect in this configuration.
            ICC_EOIR0 | ICC_DIR | ICC_SRE | ICC_IGRPEN0 => (),
            _ => return None,
        }
        Some(only(cpu))
    }

    /// ICC_EOIR1_EL1: drops the priority and, unless the guest splits the two
    /// steps, deactivates the interrupt.
    fn end(&mut self, cpu: usize, value: u64) -> CpuMask {
        let id = interrupt_id(value);
        let iface = &mut self.cpus[cpu];
        if id >= 1020 {
            return 0;
        }
        iface.drop_priority();
        if iface.control & ICC_CTLR_EOI_MODE != 0 {
            return only(cpu);
        }
        self.deactivate(cpu, id)
    }

    /// Latches a software interrupt on each selected vCPU whose redistributor
    /// puts that interrupt in the requested group.
    fn generate_sgi(&mut self, cpu: usize, value: u64, group1: bool) -> CpuMask {
        let sgi = (value >> 24 & 15) as usize;
        let mut selected = if value >> 40 & 1 != 0 {
            self.all_cpus() & !only(cpu)
        } else {
            self.listed_cpus(value)
        };
        let mut delivered = 0;
        while selected != 0 {
            let target = selected.trailing_zeros() as usize;
            let private = &mut self.cpus[target].private;
            if (private.group >> sgi & 1 != 0) == group1 {
                set_bit(&mut private.latched, sgi, true);
                delivered |= only(target);
            }
            selected &= selected - 1;
        }
        delivered
    }

    /// The vCPUs an SGI register names: a cluster and a 16-bit target list.
    fn listed_cpus(&self, value: u64) -> CpuMask {
        let (aff1, aff2, aff3) = (value >> 16 & 0xff, value >> 32 & 0xff, value >> 48 & 0xff);
        let range = value >> 44 & 15;
        let cluster = aff3 << 32 | aff2 << 16 | aff1 << 8;
        (0..16)
            .filter(|bit| value >> bit & 1 != 0)
            .filter_map(|bit| cpu_at(cluster | (range * 16 + bit)))
            .filter(|&cpu| cpu < self.cpus.len())
            .fold(0, |mask, cpu| mask | only(cpu))
    }
}

fn interrupt_id(value: u64) -> usize {
    (value & 0xff_ffff) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    const SGI: u64 = REDISTRIBUTORS + SGI_FRAME;

    /// A GIC that Linux-style setup has made ready: every interrupt in group 1.
    fn ready(vcpus: usize) -> GicV3 {
        let mut gic = GicV3::new(vcpus);
        gic.write(GICD_CTLR, 4, CTLR_GROUP1 as u64);
        for bank in 1..=SPI_BANKS as u64 {
            gic.write(0x080 + 4 * bank, 4, u32::MAX as u64);
        }
        for cpu in 0..vcpus {
            let frame = cpu as u64 * REDISTRIBUTOR_SIZE;
            gic.write(REDISTRIBUTORS + frame + GICR_WAKER, 4, 0);
            gic.write(SGI + frame + 0x080, 4, u32::MAX as u64);
            gic.write(SGI + frame + 0x100, 4, 0xffff);
            gic.write_interface(cpu, ICC_PMR, 0xff).unwrap();
            gic.write_interface(cpu, ICC_IGRPEN1, 1).unwrap();
        }
        gic
    }

    fn ack(gic: &mut GicV3, cpu: usize) -> u64 {
        gic.read_interface(cpu, ICC_IAR1).unwrap()
    }

    fn set_priority(gic: &mut GicV3, spi: u64, priority: u64) {
        gic.write(0x400 + 32 + spi, 1, priority);
    }

    #[test]
    fn level_interrupt_lifecycle() {
        let mut gic = ready(1);
        assert!(gic.set_shared(1, true));
        assert!(!gic.pending(0));
        gic.write(0x104, 4, 2);
        assert!(gic.pending(0));
        assert_eq!(gic.read_interface(0, ICC_HPPIR1), Some(33));
        assert_eq!(ack(&mut gic, 0), 33);
        // Active: not signalled again, even with the line still high.
        assert_eq!(ack(&mut gic, 0), SPURIOUS as u64);
        gic.write_interface(0, ICC_EOIR1, 33);
        assert!(gic.pending(0));
        gic.set_shared(1, false);
        assert!(!gic.pending(0));
    }

    #[test]
    fn interrupts_need_group_1_everywhere() {
        let mut gic = ready(1);
        gic.write(0x104, 4, 2);
        gic.set_shared(1, true);
        assert!(gic.pending(0));
        gic.write_interface(0, ICC_IGRPEN1, 0);
        assert!(!gic.pending(0));
        gic.write_interface(0, ICC_IGRPEN1, 1);
        gic.write(GICD_CTLR, 4, 0);
        assert!(!gic.pending(0));
        gic.write(GICD_CTLR, 4, CTLR_GROUP1 as u64);
        gic.write(0x084, 4, 0);
        assert!(!gic.pending(0));
    }

    #[test]
    fn urgent_interrupts_preempt_and_unwind_in_order() {
        let mut gic = ready(1);
        gic.write(0x104, 4, 0b111);
        for (spi, priority) in [(0, 0xa0), (1, 0x40), (2, 0x40)] {
            set_priority(&mut gic, spi, priority);
        }
        gic.set_shared(0, true);
        assert_eq!(ack(&mut gic, 0), 32);
        gic.set_shared(1, true);
        assert_eq!(ack(&mut gic, 0), 33);
        assert_eq!(gic.read_interface(0, ICC_RPR), Some(0x40));
        // Equal priority does not preempt.
        gic.set_shared(2, true);
        assert!(!gic.pending(0));
        assert_eq!(gic.read_interface(0, ICC_HPPIR1), Some(34));
        gic.write_interface(0, ICC_EOIR1, 33);
        assert_eq!(gic.read_interface(0, ICC_RPR), Some(0xa0));
        assert_eq!(ack(&mut gic, 0), 33);
        gic.write_interface(0, ICC_EOIR1, 33);
        gic.write_interface(0, ICC_EOIR1, 32);
        assert_eq!(gic.read_interface(0, ICC_RPR), Some(0xff));
    }

    #[test]
    fn binary_point_groups_priorities() {
        let mut gic = ready(1);
        gic.write(0x104, 4, 0b11);
        set_priority(&mut gic, 0, 0x50);
        set_priority(&mut gic, 1, 0x40);
        // Bits 7:5 decide preemption, so 0x40 and 0x50 share a level.
        gic.write_interface(0, ICC_BPR1, 5);
        gic.set_shared(0, true);
        assert_eq!(ack(&mut gic, 0), 32);
        gic.set_shared(1, true);
        assert!(!gic.pending(0));
        gic.write_interface(0, ICC_BPR1, 0);
        assert_eq!(gic.read_interface(0, ICC_BPR1), Some(3));
    }

    #[test]
    fn split_end_of_interrupt_keeps_it_active() {
        let mut gic = ready(1);
        gic.write(0x104, 4, 2);
        gic.write_interface(0, ICC_CTLR, ICC_CTLR_EOI_MODE as u64);
        gic.set_shared(1, true);
        assert_eq!(ack(&mut gic, 0), 33);
        gic.write_interface(0, ICC_EOIR1, 33);
        assert_eq!(gic.read_interface(0, ICC_RPR), Some(0xff));
        assert!(!gic.pending(0));
        gic.write_interface(0, ICC_DIR, 33);
        assert!(gic.pending(0));
    }

    #[test]
    fn routes_shared_interrupts_by_affinity() {
        let mut gic = ready(18);
        gic.write(0x104, 4, 2);
        gic.set_shared(1, true);
        assert_eq!(gic.spi_targets(1), 1);
        // CPU 17 is Aff1 = 1, Aff0 = 1.
        let route = GICD_IROUTER + 8 * 33;
        assert_eq!(gic.write(route, 4, 0x101), gic.all_cpus());
        assert_eq!(gic.read(route, 4), 0x101);
        assert_eq!(gic.spi_targets(1), 1 << 17);
        assert!(!gic.pending(0) && gic.pending(17));
        // A route to a CPU that does not exist delivers nowhere.
        gic.write(route + 4, 4, 1);
        assert_eq!(gic.read(route + 4, 4), 1);
        assert!(!gic.pending(17));
    }

    #[test]
    fn software_interrupts_reach_clusters_and_broadcast() {
        let mut gic = ready(MAX_CPUS);
        // SGI 5 to Aff1 = 3, target list bits 0 and 15: CPUs 48 and 63.
        let listed = 5 << 24 | 3 << 16 | 0x8001;
        let expected = 1 << 48 | 1 << 63;
        assert_eq!(gic.write_interface(0, ICC_SGI1R, listed), Some(expected));
        assert_eq!(ack(&mut gic, 63), 5);
        assert!(gic.pending(48) && !gic.pending(0));

        let others = 1 << 40 | 2 << 24;
        let sent = gic.write_interface(7, ICC_SGI1R, others);
        assert_eq!(sent, Some(!(1 << 7)));
        // No group 0 SGIs are configured, and no cluster has Aff2 = 1.
        assert_eq!(gic.write_interface(0, ICC_SGI0R, 1), Some(0));
        assert_eq!(gic.write_interface(0, ICC_SGI1R, 1 << 32 | 1), Some(0));
    }

    #[test]
    fn identification_registers() {
        let gic = GicV3::new(17);
        assert_eq!(gic.read(PIDR2, 4), 0x3b);
        assert_eq!(gic.read(GICD_TYPER, 4) & 31, 7);
        assert_eq!(gic.read(GICD_CTLR, 4), CTLR_FIXED as u64);
        let last = REDISTRIBUTORS + 16 * REDISTRIBUTOR_SIZE;
        assert_eq!(gic.read(last + GICR_TYPER, 4), 16 << 8 | 1 << 4);
        assert_eq!(gic.read(last + GICR_TYPER_AFFINITY, 4), 0x100);
        assert_eq!(gic.read(last + GICR_WAKER, 4), 6);
        assert_eq!(gic.read(REDISTRIBUTORS + GICR_TYPER, 4), 0);
        // Only one active-priority register exists for five priority bits.
        let mut gic = gic;
        assert_eq!(gic.read_interface(0, ICC_AP1R0 + 1), None);
        assert_eq!(gic.write_interface(0, ICC_AP0R0 + 1, 0), None);
        // Writes to the read-only registers are undefined.
        assert_eq!(gic.write_interface(0, ICC_IAR1, 0), None);
    }
}
