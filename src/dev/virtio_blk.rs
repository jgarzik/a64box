//! VirtIO block device (`virtio-blk-device`, VirtIO device ID 2) and raw
//! file backend (`RawDisk` over Linux `io_uring`).

use crate::dev::virtio::{
    DeviceWorker, FEATURE_VERSION_1, InterruptSink, QUEUE_MAX, VirtioMmio, WorkerSignal, register,
};
use crate::io_uring::{IoRing, IoSegment};
use crate::ram::Ram;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};

pub const DEVICE_BLOCK: u32 = 2;
pub const SECTOR: u64 = 512;

const FEATURE_SEG_MAX: u64 = 1 << 2;
const FEATURE_READ_ONLY: u64 = 1 << 5;
const FEATURE_FLUSH: u64 = 1 << 9;

const REQUEST_IN: u32 = 0;
const REQUEST_OUT: u32 = 1;
const REQUEST_FLUSH: u32 = 4;
const REQUEST_GET_ID: u32 = 8;
/// Hard cap on total bytes per VirtIO-blk request so aliasing descriptors
/// cannot force gigabytes of host I/O or metadata allocation in one request.
const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;
const VIRTIO_BLK_ID_BYTES: usize = 20;
const OK: u8 = 0;
const IO_ERROR: u8 = 1;
const UNSUPPORTED: u8 = 2;

/// Block storage backend (`RawDisk` via `io_uring`, or `Qcow2Disk`).
pub trait BlockBackend: Send {
    fn sectors(&self) -> u64;

    /// Reads `(guest_pa, len, file_offset)` segments into guest RAM.
    /// Returns `None` if any guest buffer lies outside RAM (device error),
    /// `Some(true)` on I/O success, or `Some(false)` on storage I/O error.
    fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool>;

    /// Writes `(guest_pa, len, file_offset)` segments from guest RAM to storage.
    /// Returns `None` if any guest buffer lies outside RAM.
    fn write_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool>;

    fn flush(&mut self) -> bool;
}

/// Raw file block backend using Linux `io_uring` batched scatter-gather I/O.
pub struct RawDisk {
    file: File,
    sectors: u64,
    ring: IoRing,
}

impl RawDisk {
    pub fn new(file: File) -> std::io::Result<Self> {
        let sectors = file.metadata()?.len() / SECTOR;
        Ok(Self {
            file,
            sectors,
            ring: IoRing::new(64),
        })
    }

    pub(crate) fn read_host_bytes(&mut self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        self.ring.read_exact_at(self.file.as_raw_fd(), offset, buf)
    }

    fn rw_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)], write: bool) -> Option<bool> {
        const STACK_CAP: usize = 64;
        let fd = self.file.as_raw_fd();
        let res = if segs.len() <= STACK_CAP {
            let mut stack = [IoSegment {
                ptr: ptr::null_mut(),
                len: 0,
                file_offset: 0,
            }; STACK_CAP];
            let mut count = 0usize;
            for &(pa, len, file_offset) in segs {
                let ptr = ram.host_range(pa, len)?;
                if len > 0 {
                    stack[count] = IoSegment {
                        ptr,
                        len,
                        file_offset,
                    };
                    count += 1;
                }
            }
            // SAFETY: every pointer came from `ram.host_range(pa, len)` and `ram` outlives this call.
            unsafe { self.ring.rw_batch(fd, &stack[..count], write) }
        } else {
            let mut io_segs = Vec::with_capacity(segs.len());
            for &(pa, len, file_offset) in segs {
                let ptr = ram.host_range(pa, len)?;
                if len > 0 {
                    io_segs.push(IoSegment {
                        ptr,
                        len,
                        file_offset,
                    });
                }
            }
            // SAFETY: every pointer came from `ram.host_range(pa, len)` and `ram` outlives this call.
            unsafe { self.ring.rw_batch(fd, &io_segs, write) }
        };
        if !write {
            // Invalidate any tracked code pages written by DMA, even on partial error.
            for &(pa, len, _) in segs {
                if len > 0 {
                    ram.invalidate_code_range(pa, len);
                }
            }
        }
        Some(res.is_ok())
    }
}

impl BlockBackend for RawDisk {
    fn sectors(&self) -> u64 {
        self.sectors
    }

    fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
        self.rw_segments(ram, segs, false)
    }

    fn write_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
        self.rw_segments(ram, segs, true)
    }

    fn flush(&mut self) -> bool {
        self.ring.fdatasync(self.file.as_raw_fd()).is_ok()
    }
}

#[derive(Default)]
struct ParsedRequest {
    head: u16,
    generation: u64,
    kind: u32,
    sector: u64,
    status_pa: u64,
    /// `(guest_pa, len, writable)` for each data descriptor in the chain.
    data: Vec<(u64, usize, bool)>,
}

/// Tracks whether the async worker currently has an `execute_request` DMA in
/// flight so device reset (`status = 0`) quiesces active DMA before returning,
/// without notifying the condvar on the steady-state path when no reset waits.
struct InflightTracker {
    /// `(active, reset_waiting)`.
    state: Mutex<(bool, bool)>,
    cv: Condvar,
}

impl InflightTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((false, false)),
            cv: Condvar::new(),
        })
    }

    fn mark_active(&self) {
        self.state.lock().unwrap().0 = true;
    }

    fn finish_active(&self) {
        let mut st = self.state.lock().unwrap();
        st.0 = false;
        let notify = st.1;
        drop(st);
        if notify {
            self.cv.notify_all();
        }
    }

    fn wait_quiesce(&self) {
        let mut st = self.state.lock().unwrap();
        if !st.0 {
            return;
        }
        st.1 = true;
        while st.0 {
            st = self.cv.wait(st).unwrap();
        }
        st.1 = false;
    }
}

pub struct VirtioBlock {
    pub(super) mmio: VirtioMmio<1>,
    sectors: u64,
    read_only: bool,
    /// Backend is owned here in synchronous mode, or moved to the async worker thread.
    backend: Option<Box<dyn BlockBackend>>,
    /// Reusable descriptor-chain buffer.
    segments: Vec<(u64, usize, bool)>,
    worker_signal: Option<Arc<WorkerSignal>>,
    inflight: Option<Arc<InflightTracker>>,
}

impl VirtioBlock {
    pub fn new(disk: File, read_only: bool) -> std::io::Result<Self> {
        let backend = RawDisk::new(disk)?;
        Ok(Self::from_backend(Box::new(backend), read_only))
    }

    pub fn from_backend(backend: Box<dyn BlockBackend>, read_only: bool) -> Self {
        let sectors = backend.sectors();
        Self {
            mmio: VirtioMmio::new(DEVICE_BLOCK, QUEUE_MAX),
            sectors,
            read_only,
            backend: Some(backend),
            segments: Vec::with_capacity(16),
            worker_signal: None,
            inflight: None,
        }
    }

    pub(super) fn features(&self) -> u64 {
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
        self.mmio.interrupt()
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        self.mmio
            .read(offset, size, self.features(), &self.config())
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        let features = self.features();
        let is_reset = offset == register::STATUS && (value as u32) == 0;
        if self.mmio.write(offset, value, features) == Some(0) {
            self.notify(ram);
        }
        // VirtIO 1.2 §4.2.2.1: quiesce any in-flight async DMA before reset completes.
        if is_reset && let Some(inflight) = &self.inflight {
            inflight.wait_quiesce();
        }
    }

    /// Moves disk I/O onto a dedicated background thread using `io_uring`,
    /// keeping vCPU threads free during disk transfers and flushes.
    pub fn start_worker(
        slot: Arc<Mutex<crate::dev::VirtioDev>>,
        ram: Arc<Ram>,
        irq_cb: InterruptSink,
    ) -> Option<DeviceWorker> {
        let (backend, read_only, sectors, signal, inflight) = {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                return None;
            };
            if blk.worker_signal.is_some() {
                return None;
            }
            let backend = blk.backend.take()?;
            let signal = WorkerSignal::new();
            let inflight = InflightTracker::new();
            blk.worker_signal = Some(Arc::clone(&signal));
            blk.inflight = Some(Arc::clone(&inflight));
            (backend, blk.read_only, blk.sectors, signal, inflight)
        };
        let worker = BlockWorker {
            slot,
            backend,
            read_only,
            sectors,
            ram,
            signal: Arc::clone(&signal),
            inflight,
            irq_cb,
        };
        let handle = std::thread::Builder::new()
            .name("a64box-blk".into())
            .spawn(move || worker.run())
            .expect("failed to spawn virtio-blk worker thread");
        Some(DeviceWorker::new(signal, handle))
    }

    fn notify(&mut self, ram: &Ram) {
        if !self.mmio.queues[0].ready || !self.mmio.driver_ok() {
            return;
        }
        if let Some(signal) = &self.worker_signal {
            signal.notify_work();
            return;
        }
        // Synchronous path (used by unit tests without a Board worker).
        let mut backend = self
            .backend
            .take()
            .expect("VirtioBlock missing backend in sync mode");
        let ok = self.drain_sync(ram, &mut *backend).is_some();
        self.backend = Some(backend);
        if !ok {
            self.mmio.fail();
        }
    }

    fn drain_sync(&mut self, ram: &Ram, backend: &mut dyn BlockBackend) -> Option<()> {
        let mut req = ParsedRequest {
            data: Vec::with_capacity(16),
            ..Default::default()
        };
        let mut io_reqs = Vec::with_capacity(16);
        let old_used = self.mmio.queues[0].used_index;
        while self.pop_request_into(ram, &mut req)? {
            let written = execute_request(
                &req,
                ram,
                backend,
                self.read_only,
                self.sectors,
                &mut io_reqs,
            )?;
            self.mmio.queues[0].push_used(ram, req.head, written)?;
        }
        if self.mmio.queues[0].should_notify_guest(ram, old_used)? {
            self.mmio.interrupts.raise_queue(0);
        }
        Some(())
    }

    /// Pops and parses one available request into `out` under the device lock.
    /// Returns `None` on malformed ring/descriptors, `Some(false)` when caught up,
    /// or `Some(true)` when `out` holds a parsed request.
    fn pop_request_into(&mut self, ram: &Ram, out: &mut ParsedRequest) -> Option<bool> {
        if !self.mmio.queues[0].ready || !self.mmio.driver_ok() {
            return Some(false);
        }
        let head = match self.mmio.queues[0].pop_avail(ram) {
            Ok(Some(head)) => head,
            Ok(None) => return Some(false),
            Err(()) => return None,
        };
        self.mmio.queues[0].collect_chain(ram, head, &mut self.segments)?;
        if self.segments.len() < 2 {
            return None;
        }
        let (header_pa, header_len, header_writable) = self.segments[0];
        let (status_pa, status_len, status_writable) = *self.segments.last().unwrap();
        if header_len < 16 || header_writable || status_len < 1 || !status_writable {
            return None;
        }
        let mut header = [0u8; 16];
        ram.read_bytes(header_pa, &mut header)?;
        out.head = head;
        out.generation = self.mmio.generation;
        out.kind = u32::from_le_bytes(header[..4].try_into().unwrap());
        out.sector = u64::from_le_bytes(header[8..].try_into().unwrap());
        out.status_pa = status_pa;
        out.data.clear();
        out.data
            .extend_from_slice(&self.segments[1..self.segments.len() - 1]);
        Some(true)
    }
}

fn execute_request(
    req: &ParsedRequest,
    ram: &Ram,
    backend: &mut dyn BlockBackend,
    read_only: bool,
    sectors: u64,
    io_reqs: &mut Vec<(u64, usize, u64)>,
) -> Option<u32> {
    let mut written = 0u64;
    let result = match req.kind {
        REQUEST_FLUSH => {
            if req.data.iter().all(|&(_, len, _)| len == 0) && backend.flush() {
                OK
            } else {
                IO_ERROR
            }
        }
        REQUEST_IN | REQUEST_OUT => {
            let is_read = req.kind == REQUEST_IN;
            let limit = sectors * SECTOR;
            let mut offset = req.sector.checked_mul(SECTOR);
            let mut total_bytes = 0usize;
            let mut valid = true;
            io_reqs.clear();
            for &(address, length, writable) in &req.data {
                // Validate every guest buffer lies in RAM even if the request fails.
                ram.host_range(address, length)?;
                let dir_ok = if is_read {
                    writable
                } else {
                    !writable && !read_only
                };
                let size_ok = total_bytes
                    .checked_add(length)
                    .is_some_and(|t| t <= MAX_REQUEST_BYTES);
                let range_ok =
                    offset.filter(|o| o.checked_add(length as u64).is_some_and(|end| end <= limit));
                if dir_ok
                    && size_ok
                    && let Some(at) = range_ok
                {
                    io_reqs.push((address, length, at));
                    total_bytes += length;
                    if writable {
                        written += length as u64;
                    }
                    offset = at.checked_add(length as u64);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || u32::try_from(written + 1).is_err() {
                written = 0;
                IO_ERROR
            } else if is_read {
                if backend.read_segments(ram, io_reqs)? {
                    OK
                } else {
                    IO_ERROR
                }
            } else if backend.write_segments(ram, io_reqs)? {
                OK
            } else {
                IO_ERROR
            }
        }
        REQUEST_GET_ID => {
            let mut status_code = OK;
            let id = b"a64box";
            let mut id_pos = 0usize;
            for &(address, length, writable) in &req.data {
                ram.host_range(address, length)?;
                if !writable {
                    status_code = IO_ERROR;
                    break;
                }
                let take = length.min(VIRTIO_BLK_ID_BYTES.saturating_sub(id_pos));
                if take > 0 {
                    ram.fill_bytes(address, take, 0)?;
                    if id_pos < id.len() {
                        let copy = (id.len() - id_pos).min(take);
                        ram.write_bytes(address, &id[id_pos..id_pos + copy])?;
                    }
                    id_pos += take;
                    written += take as u64;
                }
            }
            status_code
        }
        _ => {
            for &(address, length, _) in &req.data {
                ram.host_range(address, length)?;
            }
            UNSUPPORTED
        }
    };
    ram.write_bytes(req.status_pa, &[result])?;
    u32::try_from(written + 1).ok()
}

struct BlockWorker {
    slot: Arc<Mutex<crate::dev::VirtioDev>>,
    backend: Box<dyn BlockBackend>,
    read_only: bool,
    sectors: u64,
    ram: Arc<Ram>,
    signal: Arc<WorkerSignal>,
    inflight: Arc<InflightTracker>,
    irq_cb: InterruptSink,
}

impl BlockWorker {
    fn pop_locked(&self, blk: &mut VirtioBlock, req: &mut ParsedRequest) -> Result<bool, ()> {
        match blk.pop_request_into(&self.ram, req) {
            Some(true) => {
                self.inflight.mark_active();
                Ok(true)
            }
            Some(false) => Ok(false),
            None => {
                blk.mmio.fail();
                (self.irq_cb)(&mut blk.mmio.interrupts);
                Err(())
            }
        }
    }

    fn complete_locked(
        &self,
        blk: &mut VirtioBlock,
        req: &ParsedRequest,
        written: Option<u32>,
    ) -> bool {
        // Discard completion silently if the guest reset/deactivated the device mid-flight.
        if blk.mmio.generation != req.generation || !blk.mmio.queues[0].ready {
            return true;
        }
        let old_used = blk.mmio.queues[0].used_index;
        let failed = match written {
            Some(n) => blk.mmio.queues[0]
                .push_used(&self.ram, req.head, n)
                .is_none(),
            None => true,
        };
        if failed {
            blk.mmio.fail();
        }
        blk.mmio
            .complete_queue_batch(0, &self.ram, old_used, failed, &self.irq_cb)
    }

    fn run(mut self) {
        let mut req = ParsedRequest {
            data: Vec::with_capacity(16),
            ..Default::default()
        };
        let mut io_reqs = Vec::with_capacity(16);
        loop {
            if self.signal.wait_work() {
                return;
            }
            let mut has_req = {
                let mut guard = self.slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    return;
                };
                matches!(self.pop_locked(blk, &mut req), Ok(true))
            };
            // Drain available requests, merging each completion with the next pop
            // under a single `slot.lock()` acquisition while executing DMA unlocked.
            while has_req {
                let written = execute_request(
                    &req,
                    &self.ram,
                    &mut *self.backend,
                    self.read_only,
                    self.sectors,
                    &mut io_reqs,
                );
                // Signal DMA completion BEFORE acquiring `slot.lock()` so a concurrent
                // reset waiting on `inflight` under `slot.lock()` can never deadlock.
                self.inflight.finish_active();

                let mut guard = self.slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    return;
                };
                let ok = self.complete_locked(blk, &req, written);
                if self.signal.is_shutdown() {
                    return;
                }
                has_req = ok && matches!(self.pop_locked(blk, &mut req), Ok(true));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::virtio::{
        DESC_NEXT, DESC_WRITE, Interrupts, MAGIC, STATUS_NEEDS_RESET, u16_at,
    };
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};

    const BASE: u64 = 0x4000_0000;
    const DESC: u64 = BASE + 0x1000;
    const AVAIL: u64 = BASE + 0x2000;
    const USED: u64 = BASE + 0x3000;
    const HEADER: u64 = BASE + 0x4000;
    const DATA: u64 = BASE + 0x5000;
    const STATUS: u64 = BASE + 0x6000;
    const AVAIL_NO_INTERRUPT: u16 = 1;

    fn disk(name: &str, sectors: usize) -> File {
        let path = std::env::temp_dir().join(format!("a64box-{name}-{}", std::process::id()));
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
        assert_eq!(&id, b"a64box\0");
        assert_eq!(u16_at(&ram, USED + 2), Some(5));
    }

    #[test]
    fn async_io_uring_worker_completes_and_raises_irq() {
        let ram = Arc::new(Ram::new(BASE, 1 << 16).unwrap());
        let mut device = VirtioBlock::new(disk("async", 8), false).unwrap();
        start(&mut device, &ram);
        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(device)));
        let irq_seen = Arc::new(AtomicBool::new(false));
        let irq_flag = Arc::clone(&irq_seen);
        let _worker = VirtioBlock::start_worker(
            Arc::clone(&slot),
            Arc::clone(&ram),
            Arc::new(move |interrupts: &mut Interrupts| {
                if interrupts.line() {
                    irq_flag.store(true, Ordering::Release);
                }
            }),
        )
        .unwrap();
        // Submit a read request asynchronously.
        let mut header = [0u8; 16];
        header[..4].copy_from_slice(&REQUEST_IN.to_le_bytes());
        header[8..].copy_from_slice(&2u64.to_le_bytes());
        ram.write_bytes(HEADER, &header).unwrap();
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(&ram, 1, DATA, 512, DESC_NEXT | DESC_WRITE, 2);
        descriptor(&ram, 2, STATUS, 1, DESC_WRITE, 0);
        ram.write_bytes(STATUS, &[0xff]).unwrap();
        ram.write_bytes(AVAIL + 4, &[0, 0]).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        slot.lock().unwrap().write(0x50, 0, &ram);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !irq_seen.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "async worker timed out"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut status = [0u8; 1];
        ram.read_bytes(STATUS, &mut status).unwrap();
        assert_eq!(status[0], OK);
        let mut data = [0u8; 512];
        ram.read_bytes(DATA, &mut data).unwrap();
        assert!(data.iter().all(|&b| b == 2));
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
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
        // Configure extreme ring addresses before enabling QueueReady.
        device.write(0x70, 1 | 2, &ram);
        device.write(0x24, 1, &ram);
        device.write(0x20, 1, &ram);
        device.write(0x70, 1 | 2 | 8, &ram);
        device.write(0x38, 8, &ram);
        for offset in [0x90, 0x94, 0xa0, 0xa4, 0x80, 0x84] {
            device.write(offset, 0xffff_ffff, &ram);
        }
        device.write(0x44, 1, &ram);
        device.write(0x70, 15, &ram);
        device.write(0x50, 0, &ram);
        assert_ne!(device.read(0x70, 4) & STATUS_NEEDS_RESET as u64, 0);
        // Writable lengths that sum past 32 bits: the same buffer, many times.
        device.write(0x70, 0, &ram);
        start(&mut device, &ram);
        // Ring addresses must be ignored while queue is ready.
        device.write(0x80, 0xffff_ffff, &ram);
        assert_eq!(device.mmio.queues[0].descriptors, DESC);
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
    fn async_reset_and_queue_deactivate_do_not_panic_or_clobber_after_reset() {
        use std::sync::Barrier;

        struct BlockingBackend {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl BlockBackend for BlockingBackend {
            fn sectors(&self) -> u64 {
                16
            }
            fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
                self.entered.wait();
                self.release.wait();
                for &(pa, len, _) in segs {
                    ram.fill_bytes(pa, len, 0x55)?;
                }
                Some(true)
            }
            fn write_segments(&mut self, _ram: &Ram, _segs: &[(u64, usize, u64)]) -> Option<bool> {
                Some(true)
            }
            fn flush(&mut self) -> bool {
                true
            }
        }

        let ram = Arc::new(Ram::new(BASE, 1 << 16).unwrap());
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = BlockingBackend {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let mut dev = VirtioBlock::from_backend(Box::new(backend), false);
        start(&mut dev, &ram);
        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(dev)));
        let _worker =
            VirtioBlock::start_worker(Arc::clone(&slot), Arc::clone(&ram), Arc::new(|_| {}))
                .unwrap();

        // Submit one read request; wait until the worker is inside `read_segments`.
        let mut header = [0u8; 16];
        header[..4].copy_from_slice(&REQUEST_IN.to_le_bytes());
        ram.write_bytes(HEADER, &header).unwrap();
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(&ram, 1, DATA, 512, DESC_NEXT | DESC_WRITE, 2);
        descriptor(&ram, 2, STATUS, 1, DESC_WRITE, 0);
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        slot.lock().unwrap().write(0x50, 0, &ram);
        entered.wait();

        // Trigger QueueReady = 0 and QueueNum = 0 while I/O is in flight; worker must
        // discard completion cleanly without panicking on `% 0`.
        {
            let mut g = slot.lock().unwrap();
            g.write(0x44, 0, &ram);
            g.write(0x38, 0, &ram);
        }
        release.wait();
        // Device reset must quiesce any in-flight work and leave mutex unpoisoned.
        slot.lock().unwrap().write(0x70, 0, &ram);
        assert_eq!(slot.lock().unwrap().read(0x70, 4), 0);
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

    #[test]
    fn avail_no_interrupt_flag_suppresses_used_irq() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("noirqs", 4), false).unwrap();
        start(&mut device, &ram);

        let mut header = [0u8; 16];
        header[..4].copy_from_slice(&REQUEST_IN.to_le_bytes());
        ram.write_bytes(HEADER, &header).unwrap();
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(&ram, 1, DATA, 512, DESC_NEXT | DESC_WRITE, 2);
        descriptor(&ram, 2, STATUS, 1, DESC_WRITE, 0);

        // Set VRING_AVAIL_F_NO_INTERRUPT (bit 0 of avail.flags): request completes,
        // used.idx advances, and interrupt stays de-asserted.
        ram.write_bytes(AVAIL, &AVAIL_NO_INTERRUPT.to_le_bytes())
            .unwrap();
        ram.write_bytes(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
        assert!(!device.interrupt());

        // Clear VRING_AVAIL_F_NO_INTERRUPT: next completion raises interrupt normally.
        ram.write_bytes(AVAIL, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 6, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &2u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        assert_eq!(u16_at(&ram, USED + 2), Some(2));
        assert!(device.interrupt());
    }
}
