//! GICv2: a distributor that routes by target mask, and a memory-mapped
//! interface per vCPU.

use super::bank::{Bank, Register};
use super::{CpuMask, IRQS, SPI_BANKS, SPIS, SPURIOUS, only, set_bit};

/// GICv2 routes with 8-bit target masks.
pub const MAX_CPUS: usize = 8;
/// GICC_IIDR for a GICv2 from Arm.
const CPU_INTERFACE_ID: u64 = 0x0002_043b;
/// GICD_IIDR and the architecture version in GICD_ICPIDR2.
const DISTRIBUTOR_ID: u64 = 0x43b;
const PERIPHERAL_ID2: u64 = 0x2b;
/// SGIs are permanently enabled.
const SGI_ENABLED: u32 = 0xffff;

/// Distributor register offsets outside the banked per-interrupt ranges.
const GICD_CTLR: u64 = 0x000;
const GICD_TYPER: u64 = 0x004;
const GICD_IIDR: u64 = 0x008;
const GICD_ITARGETSR: u64 = 0x800;
const GICD_ITARGETSR_END: u64 = 0xbff;
const GICD_SGIR: u64 = 0xf00;
const GICD_CPENDSGIR: u64 = 0xf10;
const GICD_SPENDSGIR: u64 = 0xf20;
const GICD_SPENDSGIR_END: u64 = 0xf2f;
const GICD_ICPIDR2: u64 = 0xfe8;

/// The CPU interface page follows the distributor.
pub const INTERFACE: u64 = 0x1_0000;
const GICC_CTLR: u64 = 0x00;
const GICC_PMR: u64 = 0x04;
const GICC_BPR: u64 = 0x08;
const GICC_IAR: u64 = 0x0c;
const GICC_EOIR: u64 = 0x10;
const GICC_RPR: u64 = 0x14;
const GICC_HPPIR: u64 = 0x18;
const GICC_IIDR: u64 = 0xfc;
const GICC_DIR: u64 = 0x1000;

/// One vCPU's interface registers and its banked SGIs and PPIs.
struct Interface {
    on: bool,
    priority_mask: u8,
    binary_point: u8,
    private: Bank,
}

impl Interface {
    fn new() -> Self {
        Self {
            on: false,
            priority_mask: 0,
            binary_point: 0,
            private: Bank {
                enabled: SGI_ENABLED,
                ..Bank::default()
            },
        }
    }
}

pub struct GicV2 {
    distributor_on: bool,
    cpus: Vec<Interface>,
    spis: [Bank; SPI_BANKS],
    targets: [u8; SPIS],
    /// The vCPU that acknowledged an active SPI.
    owner: [Option<u8>; SPIS],
}

impl GicV2 {
    pub fn new(vcpus: usize) -> Self {
        assert!(
            (1..=MAX_CPUS).contains(&vcpus),
            "GICv2 supports 1..=8 vCPUs"
        );
        Self {
            distributor_on: false,
            cpus: (0..vcpus).map(|_| Interface::new()).collect(),
            spis: Default::default(),
            // Default all SPIs to CPU 0 so single-core guests work before
            // configuring GICD_ITARGETSR.
            targets: [1; SPIS],
            owner: [None; SPIS],
        }
    }

    /// Drives a private peripheral interrupt line on `cpu`, IDs 16 to 31.
    pub fn set_private(&mut self, cpu: usize, id: usize, level: bool) {
        if id < 32
            && let Some(iface) = self.cpus.get_mut(cpu)
        {
            set_bit(&mut iface.private.level, id, level);
        }
    }

    /// Drives shared peripheral interrupt `spi`, which is ID `32 + spi`.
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

    /// The vCPUs that `GICD_ITARGETSR` routes `spi` to.
    #[inline]
    pub fn spi_targets(&self, spi: usize) -> CpuMask {
        self.targets.get(spi).copied().unwrap_or(0) as CpuMask
    }

    #[inline]
    fn all_cpus(&self) -> CpuMask {
        (1 << self.cpus.len()) - 1
    }

    fn running_priority(&self, cpu: usize) -> u8 {
        let private = &self.cpus[cpu].private;
        let mut best = private.highest(private.active).map_or(255, |(_, p)| p);
        for (index, bank) in self.spis.iter().enumerate() {
            let held = bank.select(bank.active, |bit| {
                let spi = index * 32 + bit;
                self.owner[spi].map_or(self.targets[spi] & (1 << cpu) != 0, |owner| {
                    owner as usize == cpu
                })
            });
            if let Some((_, priority)) = bank.highest(held) {
                best = best.min(priority);
            }
        }
        best
    }

    /// The interrupt `cpu`'s interface would acknowledge next.
    fn best(&self, cpu: usize) -> Option<usize> {
        let iface = &self.cpus[cpu];
        if !self.distributor_on || !iface.on {
            return None;
        }
        let mut limit = iface.priority_mask.min(self.running_priority(cpu));
        let mut best = None;

        let mut consider = |first: usize, candidate: Option<(usize, u8)>| {
            if let Some((bit, priority)) = candidate
                && priority < limit
            {
                best = Some(first + bit);
                limit = priority;
            }
        };
        consider(0, iface.private.highest(iface.private.deliverable()));
        for (index, bank) in self.spis.iter().enumerate() {
            let routed = bank.select(bank.deliverable(), |bit| {
                self.targets[index * 32 + bit] & (1 << cpu) != 0
            });
            consider(32 + index * 32, bank.highest(routed));
        }
        best
    }

    /// Whether the IRQ output to `cpu` is asserted.
    pub fn pending(&self, cpu: usize) -> bool {
        self.best(cpu).is_some()
    }

    fn acknowledge(&mut self, cpu: usize) -> u32 {
        let Some(id) = self.best(cpu) else {
            return SPURIOUS;
        };
        if let Some(spi) = id.checked_sub(32) {
            self.owner[spi] = Some(cpu as u8);
        }
        self.bank_mut(cpu, id / 32).unwrap().acknowledge(id % 32);
        id as u32
    }

    /// Deactivates interrupt `id` and returns the vCPUs it may affect.
    fn deactivate(&mut self, cpu: usize, id: usize) -> CpuMask {
        let Some(bank) = self.bank_mut(cpu, id / 32) else {
            return 0;
        };
        set_bit(&mut bank.active, id % 32, false);
        let Some(spi) = id.checked_sub(32) else {
            return only(cpu);
        };
        // The target may have moved since the owner acknowledged it.
        let owner = self.owner[spi].take().map_or(0, |cpu| only(cpu as usize));
        self.spi_targets(spi) | only(cpu) | owner
    }

    /// Bank 0 is private to `cpu`; the others are shared.
    fn bank(&self, cpu: usize, index: usize) -> Option<&Bank> {
        match index.checked_sub(1) {
            None => Some(&self.cpus[cpu].private),
            Some(shared) => self.spis.get(shared),
        }
    }

    fn bank_mut(&mut self, cpu: usize, index: usize) -> Option<&mut Bank> {
        match index.checked_sub(1) {
            None => Some(&mut self.cpus[cpu].private),
            Some(shared) => self.spis.get_mut(shared),
        }
    }

    pub fn read(&mut self, cpu: usize, offset: u64, size: usize) -> u64 {
        if let Some(offset) = offset.checked_sub(INTERFACE) {
            return self.read_interface(cpu, offset);
        }
        if let Some((index, register)) = Register::locate(offset) {
            return match (register, self.bank(cpu, index)) {
                // Without the security extensions there are no groups.
                (Register::Group, _) | (_, None) => 0,
                (register, Some(bank)) => bank.read(register, size) as u64,
            };
        }
        match offset {
            GICD_CTLR => self.distributor_on as u64,
            GICD_TYPER => ((self.cpus.len() - 1) << 5 | SPI_BANKS) as u64,
            GICD_IIDR => DISTRIBUTOR_ID,
            GICD_ITARGETSR..=GICD_ITARGETSR_END => {
                let first = (offset - GICD_ITARGETSR) as usize;
                let target = |id: usize| match id.checked_sub(32) {
                    None => 1 << cpu,
                    Some(spi) => self.targets.get(spi).copied().unwrap_or(0),
                };
                (0..size).fold(0, |v, i| v | (target(first + i) as u64) << (8 * i))
            }
            GICD_CPENDSGIR..=GICD_SPENDSGIR_END => {
                let first = (offset & 15) as usize;
                let latched = self.cpus[cpu].private.latched & 0xffff;
                (0..size).fold(0, |v, i| {
                    v | ((latched as u64) >> (first + i) & 1) << (8 * i)
                })
            }
            GICD_ICPIDR2 => PERIPHERAL_ID2,
            _ => 0,
        }
    }

    fn read_interface(&mut self, cpu: usize, offset: u64) -> u64 {
        let iface = &self.cpus[cpu];
        match offset {
            GICC_CTLR => iface.on as u64,
            GICC_PMR => iface.priority_mask as u64,
            GICC_BPR => iface.binary_point as u64,
            GICC_IAR => self.acknowledge(cpu) as u64,
            GICC_RPR => self.running_priority(cpu) as u64,
            GICC_HPPIR => self.best(cpu).map_or(SPURIOUS, |id| id as u32) as u64,
            GICC_IIDR => CPU_INTERFACE_ID,
            _ => 0,
        }
    }

    /// Acknowledging a shared interrupt through GICC_IAR withdraws it from its
    /// other targets too.
    pub fn affected_by_read(&self, cpu: usize, offset: u64, value: u64) -> CpuMask {
        let acknowledged = (offset == INTERFACE + GICC_IAR).then_some(value as usize);
        let spi = acknowledged.and_then(|id| id.checked_sub(32));
        only(cpu) | spi.map_or(0, |spi| self.spi_targets(spi))
    }

    /// Applies an MMIO write and returns the vCPUs whose deliverable IRQ state
    /// may have changed.
    pub fn write(&mut self, cpu: usize, offset: u64, size: usize, value: u64) -> CpuMask {
        if let Some(offset) = offset.checked_sub(INTERFACE) {
            return self.write_interface(cpu, offset, value as u32);
        }
        if let Some((index, register)) = Register::locate(offset) {
            return self.write_bank(cpu, index, register, size, value as u32);
        }
        match offset {
            GICD_CTLR => {
                self.distributor_on = value & 1 != 0;
                self.all_cpus()
            }
            GICD_ITARGETSR..=GICD_ITARGETSR_END => {
                let first = (offset - GICD_ITARGETSR) as usize;
                self.write_targets(first, size, value)
            }
            GICD_SGIR => self.generate_sgi(cpu, value as u32),
            GICD_CPENDSGIR..=GICD_SPENDSGIR_END => {
                let first = (offset & 15) as usize;
                let latched = &mut self.cpus[cpu].private.latched;
                for i in (0..size).filter(|i| first + i < 16) {
                    if value >> (8 * i) & 0xff != 0 {
                        set_bit(latched, first + i, offset >= GICD_SPENDSGIR);
                    }
                }
                only(cpu)
            }
            _ => 0,
        }
    }

    fn write_bank(
        &mut self,
        cpu: usize,
        index: usize,
        register: Register,
        size: usize,
        value: u32,
    ) -> CpuMask {
        if register == Register::Group {
            return 0;
        }
        let Some(bank) = self.bank_mut(cpu, index) else {
            return 0;
        };
        let was_active = bank.active;
        bank.write(register, size, value);
        let mut ended = was_active & !bank.active;

        let Some(shared) = index.checked_sub(1) else {
            bank.enabled |= SGI_ENABLED;
            return only(cpu);
        };
        while ended != 0 {
            self.owner[shared * 32 + ended.trailing_zeros() as usize] = None;
            ended &= ended - 1;
        }
        self.all_cpus()
    }

    /// Only the targets of SPIs are writable.
    fn write_targets(&mut self, first: usize, size: usize, value: u64) -> CpuMask {
        let all = self.all_cpus();
        let mut touched = 0;
        for i in 0..size {
            if (32..IRQS).contains(&(first + i)) {
                self.targets[first + i - 32] = (value >> (8 * i) & all) as u8;
                touched = all;
            }
        }
        touched
    }

    /// GICD_SGIR: latches a software interrupt on the selected vCPUs.
    fn generate_sgi(&mut self, cpu: usize, value: u32) -> CpuMask {
        let sgi = (value & 15) as usize;
        let listed = (value >> 16 & 0xff) as CpuMask;
        let targets = self.all_cpus()
            & match value >> 24 & 3 {
                0 => listed,
                1 => !only(cpu),
                2 => only(cpu),
                _ => 0,
            };
        for (target, iface) in self.cpus.iter_mut().enumerate() {
            if targets & only(target) != 0 {
                set_bit(&mut iface.private.latched, sgi, true);
            }
        }
        targets
    }

    fn write_interface(&mut self, cpu: usize, offset: u64, value: u32) -> CpuMask {
        let iface = &mut self.cpus[cpu];
        match offset {
            GICC_CTLR => iface.on = value & 1 != 0,
            GICC_PMR => iface.priority_mask = value as u8,
            GICC_BPR => iface.binary_point = value as u8 & 7,
            GICC_EOIR | GICC_DIR => return self.deactivate(cpu, (value & 0x3ff) as usize),
            _ => return 0,
        }
        only(cpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: u64 = 0x1_0000;

    fn enabled() -> GicV2 {
        let mut gic = GicV2::new(1);
        gic.write(0, 0, 4, 1);
        gic.write(0, CPU, 4, 1);
        gic.write(0, CPU + 4, 4, 0xff);
        gic
    }

    #[test]
    fn level_interrupt_lifecycle() {
        let mut gic = enabled();
        gic.set_shared(1, true);
        assert!(!gic.pending(0));
        gic.write(0, 0x104, 4, 2);
        gic.write(0, 0x400 + 33, 1, 0x80);
        assert!(gic.pending(0));
        assert_eq!(gic.read(0, CPU + 0x18, 4), 33);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 33);
        // Active: not signalled again, even with the line still high.
        assert!(!gic.pending(0));
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 1023);
        gic.write(0, CPU + 0x10, 4, 33);
        assert!(gic.pending(0));
        gic.set_shared(1, false);
        assert!(!gic.pending(0));
    }

    #[test]
    fn priorities_and_masks() {
        let mut gic = enabled();
        gic.write(0, 0x100, 4, 3 << 27);
        gic.write(0, 0x400 + 27, 1, 0xa0);
        gic.write(0, 0x400 + 28, 1, 0x40);
        gic.set_private(0, 27, true);
        gic.set_private(0, 28, true);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 28);
        // A lower-priority interrupt cannot preempt the active one.
        assert!(!gic.pending(0));
        assert_eq!(gic.read(0, CPU + 0x14, 4), 0x40);
        gic.write(0, CPU + 0x10, 4, 28);
        gic.set_private(0, 28, false);
        assert_eq!(gic.read(0, CPU + 0x18, 4), 27);
        gic.write(0, CPU + 4, 4, 0xa0);
        assert!(!gic.pending(0));
        gic.write(0, CPU + 4, 4, 0xff);
        gic.write(0, 0, 4, 0);
        assert!(!gic.pending(0));
    }

    #[test]
    fn software_interrupts_latch_once() {
        let mut gic = enabled();
        gic.write(0, 0xf00, 4, 2 << 24 | 5);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 5);
        gic.write(0, CPU + 0x10, 4, 5);
        assert!(!gic.pending(0));
        // Targeting other processors delivers nothing on a 1-vCPU GIC.
        gic.write(0, 0xf00, 4, 1 << 24 | 5);
        assert!(!gic.pending(0));
        gic.write(0, 0xf00, 4, 1 << 16 | 6);
        assert!(gic.pending(0));
        // SGIs cannot be disabled.
        gic.write(0, 0x180, 4, 0xffff);
        assert!(gic.pending(0));
    }

    #[test]
    fn multi_vcpu_banking_and_sgi_routing() {
        let mut gic = GicV2::new(2);
        gic.write(0, 0, 4, 1);
        for cpu in 0..2 {
            gic.write(cpu, CPU, 4, 1);
            gic.write(cpu, CPU + 4, 4, 0xff);
        }
        // CPU 0 sends SGI 3 to all other CPUs: only CPU 1 receives it.
        gic.write(0, 0xf00, 4, 1 << 24 | 3);
        assert!(!gic.pending(0));
        assert!(gic.pending(1));
        assert_eq!(gic.read(1, CPU + 0x0c, 4), 3);
        gic.write(1, CPU + 0x10, 4, 3);
        assert!(!gic.pending(1));

        // Banked PPIs stay isolated per vCPU.
        gic.write(1, 0x100, 4, 1 << 27);
        gic.set_private(1, 27, true);
        assert!(!gic.pending(0));
        assert!(gic.pending(1));

        // SPI target routing directs IRQ 33 solely to CPU 1.
        gic.write(0, 0x104, 4, 2);
        gic.write(0, 0x800 + 33, 1, 2);
        gic.set_shared(1, true);
        assert!(!gic.pending(0));
        assert_eq!(gic.read(1, CPU + 0x0c, 4), 27);
        gic.write(1, CPU + 0x10, 4, 27);
        gic.set_private(1, 27, false);
        assert_eq!(gic.read(1, CPU + 0x0c, 4), 33);
        gic.write(1, CPU + 0x10, 4, 33);
        gic.set_shared(1, false);

        // A multi-target SPI active on CPU 0 must not raise CPU 1's running priority.
        gic.write(0, 0x800 + 33, 1, 0b11);
        gic.write(0, 0x400 + 33, 1, 0x20);
        gic.set_shared(1, true);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 33);
        assert_eq!(gic.read(0, CPU + 0x14, 4), 0x20);
        assert_eq!(gic.read(1, CPU + 0x14, 4), 0xff);
        gic.write(0, 0x400 + 34, 1, 0x80);
        gic.write(0, 0x104, 4, 4);
        gic.write(0, 0x800 + 34, 1, 0b10);
        gic.set_shared(2, true);
        assert_eq!(gic.read(1, CPU + 0x0c, 4), 34);
    }

    #[test]
    fn register_views() {
        let mut gic = enabled();
        assert_eq!(gic.read(0, 4, 4), 7);
        gic.write(0, 0x420, 4, 0x4433_2211);
        assert_eq!(gic.read(0, 0x421, 1), 0x22);
        assert_eq!(gic.read(0, 0x420, 4), 0x4433_2211);
        assert_eq!(gic.read(0, 0x820, 4), 0x0101_0101);
        gic.write(0, 0xc08, 4, 0xaaaa_aaaa);
        assert_eq!(gic.read(0, 0xc08, 4), 0xaaaa_aaaa);
        gic.write(0, 0x204, 4, 1 << 8);
        assert_eq!(gic.read(0, 0x284, 4), 1 << 8);
        gic.write(0, 0x284, 4, 1 << 8);
        assert_eq!(gic.read(0, 0x204, 4), 0);
    }

    #[test]
    fn out_of_range_ids_and_offsets_do_not_alias() {
        let mut gic = enabled();
        // Activate IRQ 255, then write spurious EOIR (1023): IRQ 255 must stay active.
        gic.write(0, 0x11c, 4, 1 << 31);
        gic.write(0, 0x21c, 4, 1 << 31);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 255);
        assert_eq!(gic.read(0, 0x31c, 4), 1 << 31);
        gic.write(0, CPU + 0x10, 4, SPURIOUS as u64);
        assert_eq!(gic.read(0, 0x31c, 4), 1 << 31);
        gic.write(0, CPU + 0x10, 4, 255);
        assert_eq!(gic.read(0, 0x31c, 4), 0);

        // Unimplemented register banks beyond IRQS read as zero and ignore writes.
        gic.write(0, 0x120, 4, 0xffff_ffff);
        assert_eq!(gic.read(0, 0x120, 4), 0);
        assert_eq!(gic.read(0, 0x100, 4), 0xffff);
        gic.write(0, 0x500, 4, 0x1122_3344);
        assert_eq!(gic.read(0, 0x500, 4), 0);
        assert_eq!(gic.read(0, 0x400, 4), 0);
        assert_eq!(gic.read(0, 0x900, 4), 0);
        gic.write(0, 0xc40, 4, 0x5555_5555);
        assert_eq!(gic.read(0, 0xc40, 4), 0);
        assert_eq!(gic.read(0, 0xc00, 4), 0);
    }

    #[test]
    fn cpendsgir_and_spendsgir_address_individual_sgis() {
        let mut gic = enabled();
        // Set SGI 0 and SGI 4 via GICD_SPENDSGIR0 and GICD_SPENDSGIR1.
        gic.write(0, 0xf20, 1, 1);
        gic.write(0, 0xf24, 1, 1);
        assert_eq!(gic.read(0, 0xf20, 1), 1);
        assert_eq!(gic.read(0, 0xf24, 1), 1);
        assert_eq!(gic.read(0, 0xf21, 1), 0);
        // Clear only SGI 4 via GICD_CPENDSGIR1; SGI 0 must stay pending.
        gic.write(0, 0xf14, 1, 1);
        assert_eq!(gic.read(0, 0xf14, 1), 0);
        assert_eq!(gic.read(0, 0xf10, 1), 1);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 0);
    }

    #[test]
    fn targeted_refresh_masks_and_shared_edge_detection() {
        let mut gic = GicV2::new(4);
        assert_eq!(gic.write(0, 0, 4, 1), 0b1111);
        assert_eq!(gic.write(2, CPU, 4, 1), 1 << 2);
        assert_eq!(gic.write(2, CPU + 4, 4, 0xff), 1 << 2);
        // SGI targeted to vCPU 3 only reports bit 3.
        assert_eq!(gic.write(0, 0xf00, 4, (1 << (16 + 3)) | 2), 1 << 3);
        // Private EOIR (SGI/PPI < 32) only reports calling vCPU.
        assert_eq!(gic.write(3, CPU + 0x10, 4, 2), 1 << 3);
        // SPI target mask & edge detection.
        gic.write(0, 0x800 + 35, 1, 0b1010);
        assert_eq!(gic.spi_targets(3), 0b1010);
        assert!(gic.set_shared(3, true));
        assert!(!gic.set_shared(3, true));
        assert!(gic.set_shared(3, false));
        assert!(!gic.set_shared(3, false));
        // SPI EOIR reports configured targets union calling vCPU.
        assert_eq!(gic.write(1, CPU + 0x10, 4, 35), 0b1010);
        assert_eq!(gic.write(0, CPU + 0x10, 4, 35), 0b1011);
        // Cross-CPU EOIR/DIR after SPI affinity migration must also include the
        // previous active owner so its running priority drop refreshes `irq_pending`.
        gic.write(0, 0x104, 4, 1 << 3); // enable SPI 35
        gic.write(0, 0x800 + 35, 1, 0b0001); // route SPI 35 to vCPU 0
        gic.write(0, CPU, 4, 1);
        gic.write(0, CPU + 4, 4, 0xff);
        gic.set_shared(3, true);
        assert_eq!(gic.read(0, CPU + 0x0c, 4), 35); // vCPU 0 becomes spi_owner[3]
        gic.write(0, 0x800 + 35, 1, 0b0010); // migrate affinity to vCPU 1
        assert_eq!(gic.write(1, CPU + 0x10, 4, 35), 0b0011); // includes old owner (0) + target/caller (1)
    }
}
