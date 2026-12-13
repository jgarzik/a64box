//! VirtIO block device behind the MMIO transport, version 2.
//!
//! Requests complete synchronously inside the notify write: the guest
//! sees the used ring updated and the interrupt raised before its next
//! instruction. Every guest-supplied address goes through [`Ram`]'s checked
//! raw-pointer helpers, so a malformed ring can break the device but cannot
//! reach host memory or alias live TLB pointers.

use crate::ram::Ram;
use std::fs::File;
use std::os::fd::AsRawFd;

const MAGIC: u32 = 0x7472_6976;
const VENDOR: u32 = 0x554d_4551;
const DEVICE_BLOCK: u32 = 2;
const QUEUE_MAX: u32 = 256;
const SECTOR: u64 = 512;

const FEATURE_SEG_MAX: u64 = 1 << 2;
const FEATURE_READ_ONLY: u64 = 1 << 5;
const FEATURE_FLUSH: u64 = 1 << 9;
const FEATURE_VERSION_1: u64 = 1 << 32;

const STATUS_DRIVER_OK: u32 = 4;
const STATUS_FEATURES_OK: u32 = 8;
const STATUS_NEEDS_RESET: u32 = 0x40;

const DESC_NEXT: u16 = 1;
const DESC_WRITE: u16 = 2;

const REQUEST_IN: u32 = 0;
const REQUEST_OUT: u32 = 1;
const REQUEST_FLUSH: u32 = 4;
const REQUEST_GET_ID: u32 = 8;
const OK: u8 = 0;
const IO_ERROR: u8 = 1;
const UNSUPPORTED: u8 = 2;

#[derive(Default)]
struct Queue {
    size: u32,
    ready: bool,
    descriptors: u64,
    available: u64,
    used: u64,
    /// Next available-ring entry to consume and next used index to fill.
    next: u16,
    used_index: u16,
}

pub struct VirtioBlock {
    disk: File,
    sectors: u64,
    read_only: bool,
    status: u32,
    features_select: [u32; 2],
    driver_features: u64,
    interrupts: u32,
    queue_select: u32,
    queue: Queue,
    /// Reusable descriptor-chain buffer to avoid per-request heap allocation.
    segments: Vec<(u64, usize, bool)>,
}

fn low_high(value: &mut u64, high: bool, half: u32) {
    *value = if high {
        *value & 0xffff_ffff | (half as u64) << 32
    } else {
        *value & !0xffff_ffff | half as u64
    };
}

fn u16_at(ram: &Ram, pa: u64) -> Option<u16> {
    ram.read_u16(pa)
}

impl VirtioBlock {
    pub fn new(disk: File, read_only: bool) -> std::io::Result<Self> {
        let sectors = disk.metadata()?.len() / SECTOR;
        Ok(Self {
            disk,
            sectors,
            read_only,
            status: 0,
            features_select: [0; 2],
            driver_features: 0,
            interrupts: 0,
            queue_select: 0,
            queue: Queue::default(),
            segments: Vec::with_capacity(16),
        })
    }

    fn features(&self) -> u64 {
        FEATURE_VERSION_1
            | FEATURE_SEG_MAX
            | FEATURE_FLUSH
            | if self.read_only { FEATURE_READ_ONLY } else { 0 }
    }

    /// Device configuration: capacity, size_max and seg_max.
    fn config(&self) -> [u8; 16] {
        let mut config = [0; 16];
        config[..8].copy_from_slice(&self.sectors.to_le_bytes());
        config[12..].copy_from_slice(&(QUEUE_MAX - 2).to_le_bytes());
        config
    }

    /// Level of the interrupt output.
    pub fn interrupt(&self) -> bool {
        self.interrupts != 0
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        if offset >= 0x100 {
            let config = self.config();
            let start = (offset - 0x100) as usize;
            return (0..size).fold(0, |value, i| {
                value | (*config.get(start + i).unwrap_or(&0) as u64) << (8 * i)
            });
        }
        let selected = self.queue_select == 0;
        (match offset {
            0x000 => MAGIC,
            0x004 => 2,
            0x008 => DEVICE_BLOCK,
            0x00c => VENDOR,
            0x010 => match self.features_select[0] {
                0 => self.features() as u32,
                1 => (self.features() >> 32) as u32,
                _ => 0,
            },
            0x034 if selected => QUEUE_MAX,
            0x044 if selected => self.queue.ready as u32,
            0x060 => self.interrupts,
            0x070 => self.status,
            _ => 0,
        }) as u64
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        let value = value as u32;
        let selected = self.queue_select == 0;
        let high = offset & 4 != 0;
        match offset {
            0x014 => self.features_select[0] = value,
            0x024 => self.features_select[1] = value,
            0x020 if self.features_select[1] < 2 => low_high(
                &mut self.driver_features,
                self.features_select[1] == 1,
                value,
            ),
            0x030 => self.queue_select = value,
            0x038 if selected && !self.queue.ready => self.queue.size = value,
            0x044 if selected => {
                let size = self.queue.size;
                self.queue.ready = value & 1 != 0 && size.is_power_of_two() && size <= QUEUE_MAX;
            }
            0x050 if value == 0 => self.notify(ram),
            0x064 => self.interrupts &= !value,
            0x070 if value == 0 => self.reset(),
            0x070 => {
                let accepted = self.driver_features & !self.features() == 0
                    && self.driver_features & FEATURE_VERSION_1 != 0;
                let refused = if accepted { 0 } else { STATUS_FEATURES_OK };
                self.status = value & !refused | self.status & STATUS_NEEDS_RESET;
            }
            0x080 | 0x084 if selected => low_high(&mut self.queue.descriptors, high, value),
            0x090 | 0x094 if selected => low_high(&mut self.queue.available, high, value),
            0x0a0 | 0x0a4 if selected => low_high(&mut self.queue.used, high, value),
            _ => (),
        }
    }

    fn reset(&mut self) {
        self.status = 0;
        self.features_select = [0; 2];
        self.driver_features = 0;
        self.interrupts = 0;
        self.queue_select = 0;
        self.queue = Queue::default();
    }

    /// Serves every request the driver has made available.
    fn notify(&mut self, ram: &Ram) {
        if !self.queue.ready
            || self.status & (STATUS_DRIVER_OK | STATUS_NEEDS_RESET) != STATUS_DRIVER_OK
        {
            return;
        }
        if self.drain(ram).is_none() {
            // The driver gave the device a ring it cannot follow.
            self.status |= STATUS_NEEDS_RESET;
            self.interrupts |= 2;
        }
    }

    fn drain(&mut self, ram: &Ram) -> Option<()> {
        let size = self.queue.size as u64;
        // Ring addresses are the guest's: no sum of them may wrap.
        let available = self.queue.available;
        let used = self.queue.used;
        while self.queue.next != u16_at(ram, available.checked_add(2)?)? {
            let slot = self.queue.next as u64 % size;
            let head = u16_at(ram, available.checked_add(4 + 2 * slot)?)?;
            let written = self.request(ram, head)?;
            let element = used.checked_add(4 + 8 * (self.queue.used_index as u64 % size))?;
            let mut entry = [0u8; 8];
            entry[..4].copy_from_slice(&(head as u32).to_le_bytes());
            entry[4..].copy_from_slice(&written.to_le_bytes());
            ram.write_bytes(element, &entry)?;
            self.queue.used_index = self.queue.used_index.wrapping_add(1);
            ram.write_bytes(used.checked_add(2)?, &self.queue.used_index.to_le_bytes())?;
            self.queue.next = self.queue.next.wrapping_add(1);
            self.interrupts |= 1;
        }
        Some(())
    }

    /// Performs one request and returns the bytes written to the guest.
    fn request(&mut self, ram: &Ram, head: u16) -> Option<u32> {
        // Collect the chain: address, length, device-writable.
        self.segments.clear();
        let mut index = head;
        let mut entry = [0u8; 16];
        loop {
            if index as u32 >= self.queue.size || self.segments.len() as u32 >= self.queue.size {
                return None;
            }
            ram.read_bytes(
                self.queue.descriptors.checked_add(16 * index as u64)?,
                &mut entry,
            )?;
            let address = u64::from_le_bytes(entry[..8].try_into().unwrap());
            let length = u32::from_le_bytes(entry[8..12].try_into().unwrap());
            let flags = u16::from_le_bytes(entry[12..14].try_into().unwrap());
            self.segments
                .push((address, length as usize, flags & DESC_WRITE != 0));
            if flags & DESC_NEXT == 0 {
                break;
            }
            index = u16::from_le_bytes(entry[14..].try_into().unwrap());
        }
        if self.segments.len() < 2 {
            return None;
        }
        let (header_pa, header_len, header_writable) = self.segments[0];
        let (status, status_len, status_writable) = *self.segments.last().unwrap();
        if header_len < 16 || header_writable || status_len < 1 || !status_writable {
            return None;
        }
        let mut header = [0u8; 16];
        ram.read_bytes(header_pa, &mut header)?;
        let kind = u32::from_le_bytes(header[..4].try_into().unwrap());
        let sector = u64::from_le_bytes(header[8..].try_into().unwrap());

        let mut written = 0u64;
        let mut data_range = 1..self.segments.len() - 1;
        let result = match kind {
            REQUEST_FLUSH => {
                if data_range.all(|i| self.segments[i].1 == 0) && self.disk.sync_data().is_ok() {
                    OK
                } else {
                    IO_ERROR
                }
            }
            REQUEST_IN | REQUEST_OUT | REQUEST_GET_ID => {
                let fd = self.disk.as_raw_fd();
                let mut offset = sector.checked_mul(SECTOR);
                let limit = self.sectors * SECTOR;
                let mut status_code = OK;
                for i in data_range {
                    let (address, length, writable) = self.segments[i];
                    let in_range = offset
                        .filter(|o| o.checked_add(length as u64).is_some_and(|end| end <= limit));
                    let done = match (kind, writable, in_range) {
                        (REQUEST_IN, true, Some(at)) => {
                            ram.read_from_fd(address, fd, at, length)?.is_ok()
                        }
                        (REQUEST_OUT, false, Some(at)) if !self.read_only => {
                            ram.write_to_fd(address, fd, at, length)?.is_ok()
                        }
                        (REQUEST_GET_ID, true, _) => {
                            let id = b"armemu";
                            ram.fill_bytes(address, length, 0)?;
                            let n = id.len().min(length);
                            ram.write_bytes(address, &id[..n])?;
                            true
                        }
                        _ => {
                            // Still validate that the guest buffer lies in RAM.
                            ram.read_bytes(address, &mut [])?;
                            if length > 0 {
                                ram.read_bytes(address.checked_add(length as u64 - 1)?, &mut [0])?;
                            }
                            false
                        }
                    };
                    if !done {
                        status_code = IO_ERROR;
                        break;
                    }
                    if writable {
                        written += length as u64;
                    }
                    offset = offset.and_then(|o| o.checked_add(length as u64));
                }
                status_code
            }
            _ => UNSUPPORTED,
        };
        ram.write_bytes(status, &[result])?;
        // Buffers lie in RAM, so the total fits unless the driver repeats
        // one; a count the used ring cannot carry is a broken request.
        u32::try_from(written + 1).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const BASE: u64 = 0x4000_0000;
    const DESC: u64 = BASE + 0x1000;
    const AVAIL: u64 = BASE + 0x2000;
    const USED: u64 = BASE + 0x3000;
    const HEADER: u64 = BASE + 0x4000;
    const DATA: u64 = BASE + 0x5000;
    const STATUS: u64 = BASE + 0x6000;

    fn disk(name: &str, sectors: usize) -> File {
        let path = std::env::temp_dir().join(format!("armemu-{name}-{}", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let bytes: Vec<u8> = (0..sectors * 512).map(|i| (i / 512) as u8).collect();
        file.write_all(&bytes).unwrap();
        std::fs::remove_file(path).unwrap();
        file
    }

    /// Brings a device up the way a driver does, with a queue of eight.
    fn start(device: &mut VirtioBlock, ram: &Ram) {
        assert_eq!(device.read(0, 4), MAGIC as u64);
        assert_eq!((device.read(4, 4), device.read(8, 4)), (2, 2));
        device.write(0x70, 1 | 2, ram);
        device.write(0x14, 1, ram);
        assert_eq!(device.read(0x10, 4), 1);
        device.write(0x24, 1, ram);
        device.write(0x20, 1, ram);
        device.write(0x70, 1 | 2 | 8, ram);
        assert_eq!(device.read(0x70, 4), 11);
        assert_eq!(device.read(0x34, 4), QUEUE_MAX as u64);
        device.write(0x38, 8, ram);
        for (offset, address) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            device.write(offset, address, ram);
            device.write(offset + 4, 0, ram);
        }
        device.write(0x44, 1, ram);
        device.write(0x70, 15, ram);
    }

    fn descriptor(ram: &Ram, index: u64, address: u64, length: u32, flags: u16, next: u16) {
        let mut entry = [0u8; 16];
        entry[..8].copy_from_slice(&address.to_le_bytes());
        entry[8..12].copy_from_slice(&length.to_le_bytes());
        entry[12..14].copy_from_slice(&flags.to_le_bytes());
        entry[14..].copy_from_slice(&next.to_le_bytes());
        ram.write_bytes(DESC + 16 * index, &entry).unwrap();
    }

    /// Queues one three-descriptor request and notifies the device.
    fn submit(device: &mut VirtioBlock, ram: &Ram, kind: u32, sector: u64, length: u32) -> u8 {
        let mut header = [0u8; 16];
        header[..4].copy_from_slice(&kind.to_le_bytes());
        header[8..].copy_from_slice(&sector.to_le_bytes());
        ram.write_bytes(HEADER, &header).unwrap();
        let data_flags = if kind == REQUEST_OUT {
            DESC_NEXT
        } else {
            DESC_NEXT | DESC_WRITE
        };
        descriptor(ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(ram, 1, DATA, length, data_flags, 2);
        descriptor(ram, 2, STATUS, 1, DESC_WRITE, 0);
        ram.write_bytes(STATUS, &[0xff]).unwrap();
        let index = u16_at(ram, AVAIL + 2).unwrap();
        ram.write_bytes(AVAIL + 4 + 2 * (index as u64 % 8), &[0, 0])
            .unwrap();
        ram.write_bytes(AVAIL + 2, &(index + 1).to_le_bytes())
            .unwrap();
        device.write(0x50, 0, ram);
        let mut status = [0u8; 1];
        ram.read_bytes(STATUS, &mut status).unwrap();
        status[0]
    }

    #[test]
    fn reads_writes_and_completes() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("rw", 8), false).unwrap();
        assert_eq!(device.read(0x100, 8), 8);
        assert_eq!(device.read(0x10c, 4), 254);
        start(&mut device, &ram);
        assert_eq!(submit(&mut device, &ram, REQUEST_IN, 3, 1024), OK);
        let mut data = [0u8; 1024];
        ram.read_bytes(DATA, &mut data).unwrap();
        assert!(data[..512].iter().all(|&b| b == 3) && data[512..].iter().all(|&b| b == 4));
        // The used ring names the request and counts data plus status.
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
        let mut used_entry = [0u8; 8];
        ram.read_bytes(USED + 4, &mut used_entry).unwrap();
        assert_eq!(used_entry, [0, 0, 0, 0, 1, 4, 0, 0]);
        assert!(device.interrupt());
        device.write(0x64, 1, &ram);
        assert!(!device.interrupt());

        ram.fill_bytes(DATA, 512, 0xee).unwrap();
        assert_eq!(submit(&mut device, &ram, REQUEST_OUT, 5, 512), OK);
        assert_eq!(submit(&mut device, &ram, REQUEST_FLUSH, 0, 0), OK);
        assert_eq!(submit(&mut device, &ram, REQUEST_IN, 5, 512), OK);
        let mut back = [0u8; 512];
        ram.read_bytes(DATA, &mut back).unwrap();
        assert!(back.iter().all(|&b| b == 0xee));
        assert_eq!(submit(&mut device, &ram, REQUEST_GET_ID, 0, 20), OK);
        let mut id = [0u8; 7];
        ram.read_bytes(DATA, &mut id).unwrap();
        assert_eq!(&id, b"armemu\0");
        assert_eq!(u16_at(&ram, USED + 2), Some(5));
    }

    #[test]
    fn dma_reads_invalidate_tracked_code_pages() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("dma-code", 8), false).unwrap();
        start(&mut device, &ram);
        let pfn = ram.pfn(DATA).unwrap();
        ram.mark_code_page(pfn);
        let before = ram.code_epoch();
        assert_eq!(submit(&mut device, &ram, REQUEST_IN, 0, 512), OK);
        assert!(!ram.is_code_page(pfn));
        assert!(ram.code_epoch() > before);
    }

    #[test]
    fn refuses_bad_requests() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("ro", 8), true).unwrap();
        assert_ne!(device.read(0x10, 4) & FEATURE_READ_ONLY, 0);
        start(&mut device, &ram);
        assert_eq!(submit(&mut device, &ram, REQUEST_OUT, 0, 512), IO_ERROR);
        assert_eq!(submit(&mut device, &ram, REQUEST_IN, 8, 512), IO_ERROR);
        assert_eq!(
            submit(&mut device, &ram, REQUEST_IN, u64::MAX, 512),
            IO_ERROR
        );
        assert_eq!(submit(&mut device, &ram, 99, 0, 512), UNSUPPORTED);
        assert_eq!(submit(&mut device, &ram, REQUEST_FLUSH, 0, 512), IO_ERROR);
        assert_eq!(submit(&mut device, &ram, REQUEST_IN, 7, 512), OK);
    }

    #[test]
    fn malformed_rings_break_the_device_not_the_host() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("bad", 8), false).unwrap();
        start(&mut device, &ram);
        // A data buffer outside RAM.
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(&ram, 1, 0x1000, 512, DESC_NEXT | DESC_WRITE, 2);
        descriptor(&ram, 2, STATUS, 1, DESC_WRITE, 0);
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        assert_ne!(device.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
        assert_eq!(u16_at(&ram, USED + 2), Some(0));
        // Reset clears the condition; a descriptor loop is caught as well.
        device.write(0x70, 0, &ram);
        assert_eq!(device.read(0x70, 4), 0);
        start(&mut device, &ram);
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 0);
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        assert_ne!(device.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
    }

    #[test]
    fn extreme_ring_addresses_and_lengths_cannot_overflow() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("wrap", 8), false).unwrap();
        start(&mut device, &ram);
        for offset in [0x90, 0x94, 0xa0, 0xa4, 0x80, 0x84] {
            device.write(offset, 0xffff_ffff, &ram);
        }
        device.write(0x50, 0, &ram);
        assert_ne!(device.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
        // Writable lengths that sum past 32 bits: the same buffer, many times.
        device.write(0x70, 0, &ram);
        start(&mut device, &ram);
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        for i in 1..6 {
            descriptor(
                &ram,
                i,
                DATA,
                0xffff_ffff,
                DESC_NEXT | DESC_WRITE,
                i as u16 + 1,
            );
        }
        descriptor(&ram, 6, STATUS, 1, DESC_WRITE, 0);
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        assert_ne!(device.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
    }

    #[test]
    fn negotiation_requires_version_one() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("neg", 1), false).unwrap();
        device.write(0x70, 1 | 2 | 8, &ram);
        assert_eq!(device.read(0x70, 4), 3);
        // A queue size that is not a power of two never becomes ready.
        device.write(0x38, 6, &ram);
        device.write(0x44, 1, &ram);
        assert_eq!(device.read(0x44, 4), 0);
        // Queues other than the first do not exist.
        device.write(0x30, 1, &ram);
        assert_eq!(device.read(0x34, 4), 0);
    }
}
