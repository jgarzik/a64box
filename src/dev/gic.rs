//! GICv2 distributor and CPU interface for one processor.
//!
//! Private and shared peripheral interrupts are level-sensitive: an input
//! stays pending while its line is high. Software-generated interrupts and
//! writes to the set-pending registers latch.

const IRQS: usize = 256;
const WORDS: usize = IRQS / 32;
const SPURIOUS: u32 = 1023;
/// GICC_IIDR for a GICv2 from Arm.
const CPU_INTERFACE_ID: u64 = 0x0002_043b;

pub struct Gic {
    distributor_on: bool,
    interface_on: bool,
    priority_mask: u8,
    binary_point: u8,
    enabled: [u32; WORDS],
    latched: [u32; WORDS],
    level: [u32; WORDS],
    active: [u32; WORDS],
    config: [u32; IRQS / 16],
    priority: [u8; IRQS],
}

fn assign(words: &mut [u32; WORDS], id: usize, value: bool) {
    words[id / 32] = words[id / 32] & !(1 << (id % 32)) | (value as u32) << (id % 32);
}

impl Gic {
    pub fn new() -> Self {
        let mut enabled = [0; WORDS];
        enabled[0] = 0xffff;
        Self {
            distributor_on: false,
            interface_on: false,
            priority_mask: 0,
            binary_point: 0,
            enabled,
            latched: [0; WORDS],
            level: [0; WORDS],
            active: [0; WORDS],
            config: [0; IRQS / 16],
            priority: [0; IRQS],
        }
    }

    /// Drives a private peripheral interrupt line, IDs 16 to 31.
    pub fn set_private(&mut self, id: usize, level: bool) {
        assign(&mut self.level, id, level);
    }

    /// Drives shared peripheral interrupt `spi`, which is ID `32 + spi`.
    pub fn set_shared(&mut self, spi: usize, level: bool) {
        assign(&mut self.level, 32 + spi, level);
    }

    fn running_priority(&self) -> u8 {
        let mut best = 255u8;
        for word in 0..WORDS {
            let mut active = self.active[word];
            while active != 0 {
                let id = word * 32 + active.trailing_zeros() as usize;
                best = best.min(self.priority[id]);
                active &= active - 1;
            }
        }
        best
    }

    /// The interrupt the CPU interface would acknowledge next.
    fn best(&self) -> Option<usize> {
        if !self.distributor_on || !self.interface_on {
            return None;
        }
        let limit = self.priority_mask.min(self.running_priority());
        let mut best = None;
        let mut best_priority = limit;
        for word in 0..WORDS {
            let mut set =
                (self.latched[word] | self.level[word]) & self.enabled[word] & !self.active[word];
            while set != 0 {
                let id = word * 32 + set.trailing_zeros() as usize;
                if self.priority[id] < best_priority {
                    best = Some(id);
                    best_priority = self.priority[id];
                }
                set &= set - 1;
            }
        }
        best
    }

    /// Whether the IRQ output to the processor is asserted.
    pub fn pending(&self) -> bool {
        self.best().is_some()
    }

    fn acknowledge(&mut self) -> u32 {
        let Some(id) = self.best() else {
            return SPURIOUS;
        };
        assign(&mut self.latched, id, false);
        assign(&mut self.active, id, true);
        id as u32
    }

    fn word(offset: u64) -> Option<usize> {
        let index = (offset as usize & 0x7f) / 4;
        (index < WORDS).then_some(index)
    }

    pub fn read(&mut self, offset: u64, size: usize) -> u64 {
        if offset >= 0x1_0000 {
            return match offset & 0xffff {
                0x00 => self.interface_on as u64,
                0x04 => self.priority_mask as u64,
                0x08 => self.binary_point as u64,
                0x0c => self.acknowledge() as u64,
                0x14 => self.running_priority() as u64,
                0x18 => self.best().map_or(SPURIOUS, |id| id as u32) as u64,
                0xfc => CPU_INTERFACE_ID,
                _ => 0,
            };
        }
        let word = Self::word(offset);
        match offset {
            0x000 => self.distributor_on as u64,
            0x004 => (WORDS - 1) as u64,
            0x008 => 0x43b,
            0x100..=0x1ff => word.map_or(0, |w| self.enabled[w]) as u64,
            0x200..=0x2ff => word.map_or(0, |w| self.latched[w] | self.level[w]) as u64,
            0x300..=0x3ff => word.map_or(0, |w| self.active[w]) as u64,
            0x400..=0x7ff => {
                let first = (offset - 0x400) as usize;
                (0..size).fold(0, |v, i| {
                    let byte = self.priority.get(first + i).copied().unwrap_or(0);
                    v | (byte as u64) << (8 * i)
                })
            }
            // Every implemented interrupt targets the one processor.
            0x800..=0xbff => {
                let first = (offset - 0x800) as usize;
                (0..size).fold(0, |v, i| {
                    let byte = u64::from(first + i < IRQS);
                    v | byte << (8 * i)
                })
            }
            0xc00..=0xcff => {
                let index = (offset as usize - 0xc00) / 4;
                self.config.get(index).copied().unwrap_or(0) as u64
            }
            0xfe8 => 0x2b,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u64, size: usize, value: u64) {
        let v = value as u32;
        if offset >= 0x1_0000 {
            match offset & 0xffff {
                0x00 => self.interface_on = v & 1 != 0,
                0x04 => self.priority_mask = v as u8,
                0x08 => self.binary_point = v as u8 & 7,
                0x10 | 0x1000 => {
                    let id = (v & 0x3ff) as usize;
                    if id < IRQS {
                        assign(&mut self.active, id, false);
                    }
                }
                _ => (),
            }
            return;
        }
        let word = Self::word(offset);
        match offset {
            0x000 => self.distributor_on = v & 1 != 0,
            0x100..=0x17f => {
                if let Some(w) = word {
                    self.enabled[w] |= v;
                }
            }
            0x180..=0x1ff => {
                if let Some(w) = word {
                    self.enabled[w] &= !v;
                    self.enabled[0] |= 0xffff;
                }
            }
            0x200..=0x27f => {
                if let Some(w) = word {
                    self.latched[w] |= v;
                }
            }
            0x280..=0x2ff => {
                if let Some(w) = word {
                    self.latched[w] &= !v;
                }
            }
            0x300..=0x37f => {
                if let Some(w) = word {
                    self.active[w] |= v;
                }
            }
            0x380..=0x3ff => {
                if let Some(w) = word {
                    self.active[w] &= !v;
                }
            }
            0x400..=0x7ff => {
                let first = (offset - 0x400) as usize;
                for i in 0..size {
                    if let Some(slot) = self.priority.get_mut(first + i) {
                        *slot = (value >> (8 * i)) as u8;
                    }
                }
            }
            0xc00..=0xcff => {
                let index = (offset as usize - 0xc00) / 4;
                if let Some(slot) = self.config.get_mut(index) {
                    *slot = v;
                }
            }
            // GICD_SGIR: deliver when the one processor is a target.
            0xf00 => {
                let to_self = match v >> 24 & 3 {
                    0 => v >> 16 & 1 != 0,
                    2 => true,
                    _ => false,
                };
                if to_self {
                    assign(&mut self.latched, (v & 15) as usize, true);
                }
            }
            0xf10..=0xf1f => self.latched[0] &= !(v & 0xffff),
            0xf20..=0xf2f => self.latched[0] |= v & 0xffff,
            _ => (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: u64 = 0x1_0000;

    fn enabled() -> Gic {
        let mut gic = Gic::new();
        gic.write(0, 4, 1);
        gic.write(CPU, 4, 1);
        gic.write(CPU + 4, 4, 0xff);
        gic
    }

    #[test]
    fn level_interrupt_lifecycle() {
        let mut gic = enabled();
        gic.set_shared(1, true);
        assert!(!gic.pending());
        gic.write(0x104, 4, 2);
        gic.write(0x400 + 33, 1, 0x80);
        assert!(gic.pending());
        assert_eq!(gic.read(CPU + 0x18, 4), 33);
        assert_eq!(gic.read(CPU + 0x0c, 4), 33);
        // Active: not signalled again, even with the line still high.
        assert!(!gic.pending());
        assert_eq!(gic.read(CPU + 0x0c, 4), 1023);
        gic.write(CPU + 0x10, 4, 33);
        assert!(gic.pending());
        gic.set_shared(1, false);
        assert!(!gic.pending());
    }

    #[test]
    fn priorities_and_masks() {
        let mut gic = enabled();
        gic.write(0x100, 4, 3 << 27);
        gic.write(0x400 + 27, 1, 0xa0);
        gic.write(0x400 + 28, 1, 0x40);
        gic.set_private(27, true);
        gic.set_private(28, true);
        assert_eq!(gic.read(CPU + 0x0c, 4), 28);
        // A lower-priority interrupt cannot preempt the active one.
        assert!(!gic.pending());
        assert_eq!(gic.read(CPU + 0x14, 4), 0x40);
        gic.write(CPU + 0x10, 4, 28);
        gic.set_private(28, false);
        assert_eq!(gic.read(CPU + 0x18, 4), 27);
        gic.write(CPU + 4, 4, 0xa0);
        assert!(!gic.pending());
        gic.write(CPU + 4, 4, 0xff);
        gic.write(0, 4, 0);
        assert!(!gic.pending());
    }

    #[test]
    fn software_interrupts_latch_once() {
        let mut gic = enabled();
        gic.write(0xf00, 4, 2 << 24 | 5);
        assert_eq!(gic.read(CPU + 0x0c, 4), 5);
        gic.write(CPU + 0x10, 4, 5);
        assert!(!gic.pending());
        // Targeting other processors delivers nothing here.
        gic.write(0xf00, 4, 1 << 24 | 5);
        assert!(!gic.pending());
        gic.write(0xf00, 4, 1 << 16 | 6);
        assert!(gic.pending());
        // SGIs cannot be disabled.
        gic.write(0x180, 4, 0xffff);
        assert!(gic.pending());
    }

    #[test]
    fn register_views() {
        let mut gic = enabled();
        assert_eq!(gic.read(4, 4), 7);
        gic.write(0x420, 4, 0x4433_2211);
        assert_eq!(gic.read(0x421, 1), 0x22);
        assert_eq!(gic.read(0x420, 4), 0x4433_2211);
        assert_eq!(gic.read(0x820, 4), 0x0101_0101);
        gic.write(0xc08, 4, 0xaaaa_aaaa);
        assert_eq!(gic.read(0xc08, 4), 0xaaaa_aaaa);
        gic.write(0x204, 4, 1 << 8);
        assert_eq!(gic.read(0x284, 4), 1 << 8);
        gic.write(0x284, 4, 1 << 8);
        assert_eq!(gic.read(0x204, 4), 0);
    }

    #[test]
    fn out_of_range_ids_and_offsets_do_not_alias() {
        let mut gic = enabled();
        // Activate IRQ 255, then write spurious EOIR (1023): IRQ 255 must stay active.
        gic.write(0x11c, 4, 1 << 31);
        gic.write(0x21c, 4, 1 << 31);
        assert_eq!(gic.read(CPU + 0x0c, 4), 255);
        assert_eq!(gic.read(0x31c, 4), 1 << 31);
        gic.write(CPU + 0x10, 4, SPURIOUS as u64);
        assert_eq!(gic.read(0x31c, 4), 1 << 31);
        gic.write(CPU + 0x10, 4, 255);
        assert_eq!(gic.read(0x31c, 4), 0);

        // Unimplemented register banks beyond IRQS read as zero and ignore writes.
        gic.write(0x120, 4, 0xffff_ffff);
        assert_eq!(gic.read(0x120, 4), 0);
        assert_eq!(gic.read(0x100, 4), 0xffff);
        gic.write(0x500, 4, 0x1122_3344);
        assert_eq!(gic.read(0x500, 4), 0);
        assert_eq!(gic.read(0x400, 4), 0);
        assert_eq!(gic.read(0x900, 4), 0);
        gic.write(0xc40, 4, 0x5555_5555);
        assert_eq!(gic.read(0xc40, 4), 0);
        assert_eq!(gic.read(0xc00, 4), 0);
    }
}
