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
/// Cap entropy returned per VirtIO-RNG request (VirtIO-RNG permits short fills).
const MAX_RNG_REQUEST: usize = 65536;

pub struct VirtioRng {
    pub(super) mmio: VirtioMmio,
    segments: Vec<(u64, usize, bool)>,
}

impl Default for VirtioRng {
    fn default() -> Self {
        Self {
            mmio: VirtioMmio::new(DEVICE_RNG, RNG_QUEUE_MAX, 1),
            segments: Vec::with_capacity(8),
        }
    }
}

impl VirtioRng {
    #[inline]
    pub fn interrupt(&self) -> bool {
        self.mmio.interrupt()
    }

    pub(super) fn features(&self) -> u64 {
        FEATURE_VERSION_1 | self.mmio.ring_feature_bits()
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        self.mmio.read(offset, size, self.features(), &[])
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        if self.mmio.write(offset, value, self.features()) == Some(0) {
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
        let old_used = self.mmio.queues[0].used_index;
        let event_idx = self.mmio.event_idx_enabled();
        loop {
            let Some(head) = self.mmio.queues[0].pop_avail(ram).ok()? else {
                if self.mmio.queues[0].ready
                    && self.mmio.driver_ok()
                    && self.mmio.queues[0].arm_avail_event(ram, event_idx).ok()?
                {
                    continue;
                }
                break;
            };
            self.mmio.collect_chain(0, ram, head, &mut self.segments)?;
            // Pre-validate every descriptor before filling any entropy.
            for &(pa, len, writable) in &self.segments {
                if !writable || ram.host_range(pa, len).is_none() {
                    return None;
                }
            }
            let mut written = 0usize;
            for &(mut pa, mut remaining, _) in &self.segments {
                while remaining > 0 && written < MAX_RNG_REQUEST {
                    let take = remaining.min(CHUNK_LEN).min(MAX_RNG_REQUEST - written);
                    crate::loader::fill_random(&mut buf[..take]).ok()?;
                    ram.write_bytes(pa, &buf[..take])?;
                    pa = pa.checked_add(take as u64)?;
                    remaining -= take;
                    written += take;
                }
            }
            let total = u32::try_from(written).ok()?;
            self.mmio.queues[0].push_used(ram, head, total)?;
        }
        if self.mmio.queues[0].should_notify_guest(ram, old_used, event_idx)? {
            self.mmio.interrupts.raise_queue(0);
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

    #[test]
    fn caps_large_request_and_rejects_inflated_avail_idx() {
        let ram = Ram::new(BASE, 1 << 17).unwrap(); // 128 KiB
        let mut dev = VirtioRng::default();
        setup(&mut dev, &ram);

        // Single request larger than MAX_RNG_REQUEST is cleanly capped to MAX_RNG_REQUEST.
        let mut entry = [0u8; 16];
        entry[..8].copy_from_slice(&DATA.to_le_bytes());
        entry[8..12].copy_from_slice(&(98304u32).to_le_bytes());
        entry[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(DESC, &entry).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        dev.write(0x50, 0, &ram);
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
        let mut used_len_bytes = [0u8; 4];
        ram.read_bytes(USED + 8, &mut used_len_bytes).unwrap();
        assert_eq!(u32::from_le_bytes(used_len_bytes), MAX_RNG_REQUEST as u32);

        // Inflated avail_idx (> queue size 8) fails cleanly with NEEDS_RESET.
        ram.write_bytes(AVAIL + 2, &0xffffu16.to_le_bytes())
            .unwrap();
        dev.write(0x50, 0, &ram);
        assert_ne!(dev.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
    }

    #[test]
    fn event_idx_and_indirect_desc_work_on_rng() {
        use crate::dev::virtio::{
            DESC_INDIRECT, FEATURE_RING_EVENT_IDX, FEATURE_RING_INDIRECT_DESC,
        };

        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut dev = VirtioRng::default();
        dev.write(0x70, 1 | 2, &ram);
        dev.write(0x14, 0, &ram);
        let f0 = dev.read(0x10, 4);
        assert_ne!(f0 & FEATURE_RING_INDIRECT_DESC, 0);
        assert_ne!(f0 & FEATURE_RING_EVENT_IDX, 0);
        dev.write(0x24, 0, &ram);
        dev.write(
            0x20,
            FEATURE_RING_INDIRECT_DESC | FEATURE_RING_EVENT_IDX,
            &ram,
        );
        dev.write(0x24, 1, &ram);
        dev.write(0x20, 1, &ram);
        dev.write(0x70, 1 | 2 | 8, &ram);
        dev.write(0x38, 8, &ram);
        for (off, addr) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            dev.write(off, addr, &ram);
            dev.write(off + 4, 0, &ram);
        }
        dev.write(0x44, 1, &ram);
        dev.write(0x70, 15, &ram);

        const INDIR: u64 = BASE + 0x5000;
        let used_event_pa = AVAIL + 4 + 2 * 8;
        let avail_event_pa = USED + 4 + 8 * 8;
        // Suppress first completion IRQ by setting used_event = 1.
        ram.write_bytes(used_event_pa, &1u16.to_le_bytes()).unwrap();

        let mut ind = [0u8; 16];
        ind[..8].copy_from_slice(&DATA.to_le_bytes());
        ind[8..12].copy_from_slice(&32u32.to_le_bytes());
        ind[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(INDIR, &ind).unwrap();

        let mut main_d = [0u8; 16];
        main_d[..8].copy_from_slice(&INDIR.to_le_bytes());
        main_d[8..12].copy_from_slice(&16u32.to_le_bytes());
        main_d[12..14].copy_from_slice(&DESC_INDIRECT.to_le_bytes());
        ram.write_bytes(DESC, &main_d).unwrap();

        ram.write_bytes(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        dev.write(0x50, 0, &ram);
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
        assert_eq!(u16_at(&ram, avail_event_pa), Some(1));
        assert!(!dev.interrupt());

        // Second request crosses used_event = 1 and raises the interrupt.
        ram.write_bytes(AVAIL + 6, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &2u16.to_le_bytes()).unwrap();
        dev.write(0x50, 0, &ram);
        assert_eq!(u16_at(&ram, USED + 2), Some(2));
        assert_eq!(u16_at(&ram, avail_event_pa), Some(2));
        assert!(dev.interrupt());

        // Filling an entire queue (size = 8) drains all entries and arms avail_event = 10.
        for slot in 0..8u64 {
            ram.write_bytes(AVAIL + 4 + 2 * slot, &0u16.to_le_bytes())
                .unwrap();
        }
        ram.write_bytes(AVAIL + 2, &10u16.to_le_bytes()).unwrap();
        dev.write(0x50, 0, &ram);
        assert_eq!(u16_at(&ram, USED + 2), Some(10));
        assert_eq!(u16_at(&ram, avail_event_pa), Some(10));
    }
}
