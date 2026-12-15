//! GICv2 distributor and per-vCPU interfaces.
//!
//! Interrupts 0..32 (SGIs and PPIs) are banked per vCPU inside [`GicCpu`];
//! shared peripheral interrupts 32..256 live on the shared distributor.
//! Private and shared peripheral interrupts are level-sensitive: an input
//! stays pending while its line is high. Software-generated interrupts and
//! writes to the set-pending registers latch.

const IRQS: usize = 256;
const WORDS: usize = IRQS / 32;
const SPIS: usize = IRQS - 32;
const SPI_WORDS: usize = WORDS - 1;
const SPURIOUS: u32 = 1023;
/// GICC_IIDR for a GICv2 from Arm.
const CPU_INTERFACE_ID: u64 = 0x0002_043b;

/// Per-vCPU GICv2 state: CPU interface registers plus banked SGI/PPI (IDs 0..32).
struct GicCpu {
    interface_on: bool,
    priority_mask: u8,
    binary_point: u8,
    enabled: u32,
    latched: u32,
    level: u32,
    active: u32,
    config: [u32; 2],
    priority: [u8; 32],
}

impl GicCpu {
    fn new() -> Self {
        Self {
            interface_on: false,
            priority_mask: 0,
            binary_point: 0,
            // SGIs (0..16) are permanently enabled in GICv2.
            enabled: 0xffff,
            latched: 0,
            level: 0,
            active: 0,
            config: [0; 2],
            priority: [0; 32],
        }
    }
}

pub struct Gic {
    distributor_on: bool,
    cpus: Vec<GicCpu>,
    /// Shared peripheral interrupt state (IDs 32..IRQS, word index = id/32 - 1).
    spi_enabled: [u32; SPI_WORDS],
    spi_latched: [u32; SPI_WORDS],
    spi_level: [u32; SPI_WORDS],
    spi_active: [u32; SPI_WORDS],
    spi_config: [u32; SPIS / 16],
    spi_priority: [u8; SPIS],
    spi_targets: [u8; SPIS],
    /// vCPU that acknowledged an active SPI, or `u8::MAX` if not owned by one.
    spi_owner: [u8; SPIS],
}

fn assign_u32(word: &mut u32, bit: usize, value: bool) {
    *word = *word & !(1 << bit) | (value as u32) << bit;
}

impl Gic {
    pub fn new(vcpus: usize) -> Self {
        assert!((1..=8).contains(&vcpus), "GICv2 supports 1..=8 vCPUs");
        Self {
            distributor_on: false,
            cpus: (0..vcpus).map(|_| GicCpu::new()).collect(),
            spi_enabled: [0; SPI_WORDS],
            spi_latched: [0; SPI_WORDS],
            spi_level: [0; SPI_WORDS],
            spi_active: [0; SPI_WORDS],
            spi_config: [0; SPIS / 16],
            spi_priority: [0; SPIS],
            // Default all SPIs to CPU 0 so single-core guests work before
            // configuring GICD_ITARGETSR.
            spi_targets: [1; SPIS],
            spi_owner: [u8::MAX; SPIS],
        }
    }

    /// Drives a private peripheral interrupt line on `cpu`, IDs 16 to 31.
    pub fn set_private(&mut self, cpu: usize, id: usize, level: bool) {
        if id < 32
            && let Some(iface) = self.cpus.get_mut(cpu)
        {
            assign_u32(&mut iface.level, id, level);
        }
    }

    /// Drives shared peripheral interrupt `spi`, which is ID `32 + spi`.
    /// Returns `true` iff the line level changed.
    pub fn set_shared(&mut self, spi: usize, level: bool) -> bool {
        if spi < SPIS {
            let word = &mut self.spi_level[spi / 32];
            let bit = 1u32 << (spi % 32);
            let was = (*word & bit) != 0;
            if was != level {
                if level {
                    *word |= bit;
                } else {
                    *word &= !bit;
                }
                return true;
            }
        }
        false
    }

    /// Returns the vCPU target bitmask configured in `GICD_ITARGETSR` for `spi`.
    #[inline]
    pub fn spi_targets(&self, spi: usize) -> u8 {
        self.spi_targets.get(spi).copied().unwrap_or(0)
    }

    #[inline]
    fn all_cpus_mask(&self) -> u8 {
        ((1u16 << self.cpus.len()) - 1) as u8
    }

    fn running_priority(&self, cpu: usize) -> u8 {
        let iface = &self.cpus[cpu];
        let mut best = 255u8;
        let mut active = iface.active;
        while active != 0 {
            let id = active.trailing_zeros() as usize;
            best = best.min(iface.priority[id]);
            active &= active - 1;
        }
        let target_bit = 1u8 << cpu;
        for word in 0..SPI_WORDS {
            let mut active = self.spi_active[word];
            while active != 0 {
                let spi = word * 32 + active.trailing_zeros() as usize;
                let owner = self.spi_owner[spi];
                if owner == cpu as u8
                    || (owner == u8::MAX && self.spi_targets[spi] & target_bit != 0)
                {
                    best = best.min(self.spi_priority[spi]);
                }
                active &= active - 1;
            }
        }
        best
    }

    /// The interrupt `cpu`'s interface would acknowledge next.
    fn best(&self, cpu: usize) -> Option<usize> {
        let iface = &self.cpus[cpu];
        if !self.distributor_on || !iface.interface_on {
            return None;
        }
        let limit = iface.priority_mask.min(self.running_priority(cpu));
        let mut best = None;
        let mut best_priority = limit;

        let mut set = (iface.latched | iface.level) & iface.enabled & !iface.active;
        while set != 0 {
            let id = set.trailing_zeros() as usize;
            if iface.priority[id] < best_priority {
                best = Some(id);
                best_priority = iface.priority[id];
            }
            set &= set - 1;
        }

        let target_bit = 1u8 << cpu;
        for word in 0..SPI_WORDS {
            let mut set = (self.spi_latched[word] | self.spi_level[word])
                & self.spi_enabled[word]
                & !self.spi_active[word];
            while set != 0 {
                let spi = word * 32 + set.trailing_zeros() as usize;
                if self.spi_targets[spi] & target_bit != 0 && self.spi_priority[spi] < best_priority
                {
                    best = Some(32 + spi);
                    best_priority = self.spi_priority[spi];
                }
                set &= set - 1;
            }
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
        if id < 32 {
            let iface = &mut self.cpus[cpu];
            assign_u32(&mut iface.latched, id, false);
            assign_u32(&mut iface.active, id, true);
        } else {
            let spi = id - 32;
            assign_u32(&mut self.spi_latched[spi / 32], spi % 32, false);
            assign_u32(&mut self.spi_active[spi / 32], spi % 32, true);
            self.spi_owner[spi] = cpu as u8;
        }
        id as u32
    }

    fn word(offset: u64) -> Option<usize> {
        let index = (offset as usize & 0x7f) / 4;
        (index < WORDS).then_some(index)
    }

    pub fn read(&mut self, cpu: usize, offset: u64, size: usize) -> u64 {
        if offset >= 0x1_0000 {
            return match offset & 0xffff {
                0x00 => self.cpus[cpu].interface_on as u64,
                0x04 => self.cpus[cpu].priority_mask as u64,
                0x08 => self.cpus[cpu].binary_point as u64,
                0x0c => self.acknowledge(cpu) as u64,
                0x14 => self.running_priority(cpu) as u64,
                0x18 => self.best(cpu).map_or(SPURIOUS, |id| id as u32) as u64,
                0xfc => CPU_INTERFACE_ID,
                _ => 0,
            };
        }
        let word = Self::word(offset);
        let iface = &self.cpus[cpu];
        match offset {
            0x000 => self.distributor_on as u64,
            0x004 => (((self.cpus.len() - 1) << 5) | (WORDS - 1)) as u64,
            0x008 => 0x43b,
            0x100..=0x1ff => word.map_or(0, |w| {
                if w == 0 {
                    iface.enabled
                } else {
                    self.spi_enabled[w - 1]
                }
            }) as u64,
            0x200..=0x2ff => word.map_or(0, |w| {
                if w == 0 {
                    iface.latched | iface.level
                } else {
                    self.spi_latched[w - 1] | self.spi_level[w - 1]
                }
            }) as u64,
            0x300..=0x3ff => word.map_or(0, |w| {
                if w == 0 {
                    iface.active
                } else {
                    self.spi_active[w - 1]
                }
            }) as u64,
            0x400..=0x7ff => {
                let first = (offset - 0x400) as usize;
                (0..size).fold(0, |v, i| {
                    let id = first + i;
                    let byte = if id < 32 {
                        iface.priority[id]
                    } else if id < IRQS {
                        self.spi_priority[id - 32]
                    } else {
                        0
                    };
                    v | (byte as u64) << (8 * i)
                })
            }
            0x800..=0xbff => {
                let first = (offset - 0x800) as usize;
                let self_bit = 1u8 << cpu;
                (0..size).fold(0, |v, i| {
                    let id = first + i;
                    let byte = if id < 32 {
                        self_bit
                    } else if id < IRQS {
                        self.spi_targets[id - 32]
                    } else {
                        0
                    };
                    v | (byte as u64) << (8 * i)
                })
            }
            0xc00..=0xcff => {
                let index = (offset as usize - 0xc00) / 4;
                if index < 2 {
                    iface.config[index] as u64
                } else {
                    self.spi_config.get(index - 2).copied().unwrap_or(0) as u64
                }
            }
            0xf10..=0xf2f => {
                let base = if offset < 0xf20 { 0xf10 } else { 0xf20 };
                let first = (offset - base) as usize;
                (0..size).fold(0, |v, i| {
                    let sgi = first + i;
                    let byte = if sgi < 16 && (iface.latched & (1u32 << sgi)) != 0 {
                        1u64
                    } else {
                        0u64
                    };
                    v | (byte << (8 * i))
                })
            }
            0xfe8 => 0x2b,
            _ => 0,
        }
    }

    /// Applies a GIC MMIO write and returns the bitmask of vCPUs whose
    /// deliverable IRQ state may have changed.
    pub fn write(&mut self, cpu: usize, offset: u64, size: usize, value: u64) -> u8 {
        let v = value as u32;
        let self_mask = 1u8 << cpu;
        if offset >= 0x1_0000 {
            match offset & 0xffff {
                0x00 => {
                    self.cpus[cpu].interface_on = v & 1 != 0;
                    return self_mask;
                }
                0x04 => {
                    self.cpus[cpu].priority_mask = v as u8;
                    return self_mask;
                }
                0x08 => {
                    self.cpus[cpu].binary_point = v as u8 & 7;
                    return self_mask;
                }
                0x10 | 0x1000 => {
                    let id = (v & 0x3ff) as usize;
                    if id < 32 {
                        assign_u32(&mut self.cpus[cpu].active, id, false);
                        return self_mask;
                    } else if id < IRQS {
                        let spi = id - 32;
                        assign_u32(&mut self.spi_active[spi / 32], spi % 32, false);
                        let old_owner = self.spi_owner[spi];
                        self.spi_owner[spi] = u8::MAX;
                        let owner_mask = if (old_owner as usize) < self.cpus.len() {
                            1u8 << old_owner
                        } else {
                            0
                        };
                        return self.spi_targets[spi] | self_mask | owner_mask;
                    }
                    return 0;
                }
                _ => return 0,
            }
        }
        let all = self.all_cpus_mask();
        let word = Self::word(offset);
        match offset {
            0x000 => {
                self.distributor_on = v & 1 != 0;
                all
            }
            0x100..=0x17f => {
                if let Some(w) = word {
                    if w == 0 {
                        self.cpus[cpu].enabled |= v;
                        self_mask
                    } else {
                        self.spi_enabled[w - 1] |= v;
                        all
                    }
                } else {
                    0
                }
            }
            0x180..=0x1ff => {
                if let Some(w) = word {
                    if w == 0 {
                        self.cpus[cpu].enabled = (self.cpus[cpu].enabled & !v) | 0xffff;
                        self_mask
                    } else {
                        self.spi_enabled[w - 1] &= !v;
                        all
                    }
                } else {
                    0
                }
            }
            0x200..=0x27f => {
                if let Some(w) = word {
                    if w == 0 {
                        self.cpus[cpu].latched |= v;
                        self_mask
                    } else {
                        self.spi_latched[w - 1] |= v;
                        all
                    }
                } else {
                    0
                }
            }
            0x280..=0x2ff => {
                if let Some(w) = word {
                    if w == 0 {
                        self.cpus[cpu].latched &= !v;
                        self_mask
                    } else {
                        self.spi_latched[w - 1] &= !v;
                        all
                    }
                } else {
                    0
                }
            }
            0x300..=0x37f => {
                if let Some(w) = word {
                    if w == 0 {
                        self.cpus[cpu].active |= v;
                        self_mask
                    } else {
                        self.spi_active[w - 1] |= v;
                        all
                    }
                } else {
                    0
                }
            }
            0x380..=0x3ff => {
                if let Some(w) = word {
                    if w == 0 {
                        self.cpus[cpu].active &= !v;
                        self_mask
                    } else {
                        let cleared = self.spi_active[w - 1] & v;
                        self.spi_active[w - 1] &= !v;
                        let mut bits = cleared;
                        while bits != 0 {
                            let spi = (w - 1) * 32 + bits.trailing_zeros() as usize;
                            self.spi_owner[spi] = u8::MAX;
                            bits &= bits - 1;
                        }
                        all
                    }
                } else {
                    0
                }
            }
            0x400..=0x7ff => {
                let first = (offset - 0x400) as usize;
                let mut touched_spi = false;
                for i in 0..size {
                    let id = first + i;
                    let byte = (value >> (8 * i)) as u8;
                    if id < 32 {
                        self.cpus[cpu].priority[id] = byte;
                    } else if id < IRQS {
                        self.spi_priority[id - 32] = byte;
                        touched_spi = true;
                    }
                }
                if touched_spi { all } else { self_mask }
            }
            0x800..=0xbff => {
                // Only SPI target registers (IDs 32..IRQS) are writable.
                let first = (offset - 0x800) as usize;
                let valid_mask = all;
                let mut touched = false;
                for i in 0..size {
                    let id = first + i;
                    if (32..IRQS).contains(&id) {
                        self.spi_targets[id - 32] = ((value >> (8 * i)) as u8) & valid_mask;
                        touched = true;
                    }
                }
                if touched { all } else { 0 }
            }
            0xc00..=0xcff => {
                let index = (offset as usize - 0xc00) / 4;
                if index < 2 {
                    self.cpus[cpu].config[index] = v;
                    self_mask
                } else if let Some(slot) = self.spi_config.get_mut(index - 2) {
                    *slot = v;
                    all
                } else {
                    0
                }
            }
            // GICD_SGIR: route to the target CPU set.
            0xf00 => {
                let sgi = (v & 15) as usize;
                let filter = v >> 24 & 3;
                let mask = (v >> 16 & 0xff) as u8;
                let mut delivered = 0u8;
                for (target, iface) in self.cpus.iter_mut().enumerate() {
                    let deliver = match filter {
                        0 => mask & (1 << target) != 0,
                        1 => target != cpu,
                        2 => target == cpu,
                        _ => false,
                    };
                    if deliver {
                        assign_u32(&mut iface.latched, sgi, true);
                        delivered |= 1u8 << target;
                    }
                }
                delivered
            }
            0xf10..=0xf1f => {
                let first = (offset - 0xf10) as usize;
                for i in 0..size {
                    let sgi = first + i;
                    if sgi < 16 && ((value >> (8 * i)) as u8) != 0 {
                        assign_u32(&mut self.cpus[cpu].latched, sgi, false);
                    }
                }
                self_mask
            }
            0xf20..=0xf2f => {
                let first = (offset - 0xf20) as usize;
                for i in 0..size {
                    let sgi = first + i;
                    if sgi < 16 && ((value >> (8 * i)) as u8) != 0 {
                        assign_u32(&mut self.cpus[cpu].latched, sgi, true);
                    }
                }
                self_mask
            }
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: u64 = 0x1_0000;

    fn enabled() -> Gic {
        let mut gic = Gic::new(1);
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
        let mut gic = Gic::new(2);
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
        let mut gic = Gic::new(4);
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
