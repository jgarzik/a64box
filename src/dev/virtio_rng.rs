//! VirtIO entropy source (`virtio-rng-device`, VirtIO device ID 4).
//!
//! Fills device-writable descriptor buffers with cryptographic randomness from
//! Linux `getrandom(2)` through [`Ram::write_bytes`], preserving DMA code-page
//! coherency and guest-RAM bounds checks.

use crate::dev::virtio::{FEATURE_VERSION_1, VirtioMmio};
use crate::ram::Ram;

const DEVICE_RNG: u32 = 4;
const RNG_QUEUE_MAX: u32 = 64;
/// Cap one descriptor chunk to bound temporary stack/heap allocation.
const CHUNK_LEN: usize = 4096;

pub struct VirtioRng {
    mmio: VirtioMmio<1>,
    segments: Vec<(u64, usize, bool)>,
}

impl Default for VirtioRng {
    fn default() -> Self {
        Self {
            mmio: VirtioMmio::new(DEVICE_RNG, RNG_QUEUE_MAX),
            segments: Vec::with_capacity(8),
        }
    }
}

impl VirtioRng {
    #[inline]
    pub fn interrupt(&self) -> bool {
        self.mmio.interrupt()
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        self.mmio.read(offset, size, FEATURE_VERSION_1, &[])
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        if self.mmio.write(offset, value, FEATURE_VERSION_1) == Some(0) {
            self.notify(ram);
        }
    }

    fn notify(&mut self, ram: &Ram) {
        if !self.mmio.queues[0].ready || !self.mmio.driver_ok() {
            return;
        }
        if self.drain(ram).is_none() {
            self.mmio.fail();
        }
    }

    fn drain(&mut self, ram: &Ram) -> Option<()> {
        let mut buf = [0u8; CHUNK_LEN];
        while let Some(head) = self.mmio.queues[0].pop_avail(ram).ok()? {
            self.mmio.queues[0].collect_chain(ram, head, &mut self.segments)?;
            let mut written = 0u64;
            for &(mut pa, mut remaining, writable) in &self.segments {
                if !writable {
                    return None;
                }
                while remaining > 0 {
                    let take = remaining.min(CHUNK_LEN);
                    crate::loader::fill_random(&mut buf[..take]).ok()?;
                    ram.write_bytes(pa, &buf[..take])?;
                    pa = pa.checked_add(take as u64)?;
                    remaining -= take;
                    written = written.checked_add(take as u64)?;
                }
            }
            let total = u32::try_from(written).ok()?;
            self.mmio.queues[0].push_used(ram, head, total)?;
            self.mmio.interrupts |= 1;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::virtio::{DESC_WRITE, MAGIC, STATUS_NEEDS_RESET, u16_at};

    const BASE: u64 = 0x4000_0000;
    const DESC: u64 = BASE + 0x1000;
    const AVAIL: u64 = BASE + 0x2000;
    const USED: u64 = BASE + 0x3000;
    const DATA: u64 = BASE + 0x4000;

    fn setup(dev: &mut VirtioRng, ram: &Ram) {
        assert_eq!(dev.read(0x000, 4), MAGIC as u64);
        assert_eq!(
            (dev.read(0x004, 4), dev.read(0x008, 4)),
            (2, DEVICE_RNG as u64)
        );
        dev.write(0x70, 1 | 2, ram);
        dev.write(0x24, 1, ram);
        dev.write(0x20, 1, ram);
        dev.write(0x70, 1 | 2 | 8, ram);
        dev.write(0x38, 8, ram);
        for (off, addr) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            dev.write(off, addr, ram);
            dev.write(off + 4, 0, ram);
        }
        dev.write(0x44, 1, ram);
        dev.write(0x70, 15, ram);
    }

    #[test]
    fn fills_entropy_and_invalidates_code_pages() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut dev = VirtioRng::default();
        setup(&mut dev, &ram);

        let pfn = ram.pfn(DATA).unwrap();
        ram.mark_code_page(pfn);
        let mut entry = [0u8; 16];
        entry[..8].copy_from_slice(&DATA.to_le_bytes());
        entry[8..12].copy_from_slice(&64u32.to_le_bytes());
        entry[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(DESC, &entry).unwrap();
        ram.write_bytes(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();

        dev.write(0x50, 0, &ram);
        assert!(dev.interrupt());
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
        assert!(!ram.is_code_page(pfn));
        let mut out = [0u8; 64];
        ram.read_bytes(DATA, &mut out).unwrap();
        assert!(out.iter().any(|&b| b != 0));
    }

    #[test]
    fn rejects_readonly_or_oob_descriptor() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut dev = VirtioRng::default();
        setup(&mut dev, &ram);

        // Read-only descriptor (missing DESC_WRITE) must fail cleanly.
        let mut entry = [0u8; 16];
        entry[..8].copy_from_slice(&DATA.to_le_bytes());
        entry[8..12].copy_from_slice(&32u32.to_le_bytes());
        ram.write_bytes(DESC, &entry).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        dev.write(0x50, 0, &ram);
        assert_ne!(dev.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
    }
}
