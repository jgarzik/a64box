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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

pub const DEVICE_BLOCK: u32 = 2;
pub const SECTOR: u64 = 512;

const FEATURE_SEG_MAX: u64 = 1 << 2;
const FEATURE_READ_ONLY: u64 = 1 << 5;
const FEATURE_FLUSH: u64 = 1 << 9;
const FEATURE_MQ: u64 = 1 << 12;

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

    /// Creates an independent handle sharing the same underlying storage for
    /// another worker thread, with its own `io_uring` ring. Returns `None` for
    /// single-worker backends (such as unit-test mocks).
    fn clone_worker(&self) -> Option<std::io::Result<Box<dyn BlockBackend>>> {
        None
    }
}

/// Shared per-image flush coordinator.
///
/// Linux reports a page-cache write-back error once per open file description,
/// which `dup`'d worker descriptors share. Serializing `fdatasync` per image
/// and latching any error ensures neither a concurrent flush nor a later flush
/// can falsely report durability after a write-back failure.
pub(crate) struct FlushState {
    gate: Mutex<()>,
    failed: AtomicBool,
}

impl FlushState {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            gate: Mutex::new(()),
            failed: AtomicBool::new(false),
        })
    }

    pub(crate) fn sync(&self, do_sync: impl FnOnce() -> bool) -> bool {
        if self.failed.load(Ordering::Acquire) {
            return false;
        }
        let _guard = self.gate.lock().unwrap();
        if self.failed.load(Ordering::Acquire) {
            return false;
        }
        if do_sync() {
            true
        } else {
            self.failed.store(true, Ordering::Release);
            false
        }
    }
}

/// Raw file block backend using Linux `io_uring` batched scatter-gather I/O.
pub struct RawDisk {
    file: File,
    sectors: u64,
    ring: IoRing,
    flush_state: Arc<FlushState>,
    #[cfg(test)]
    fail_fdatasync_once: Arc<AtomicBool>,
}

impl RawDisk {
    pub fn new(file: File) -> std::io::Result<Self> {
        let sectors = file.metadata()?.len() / SECTOR;
        Ok(Self {
            file,
            sectors,
            ring: IoRing::new(64),
            flush_state: FlushState::new(),
            #[cfg(test)]
            fail_fdatasync_once: Arc::new(AtomicBool::new(false)),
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
        let fd = self.file.as_raw_fd();
        let ring = &mut self.ring;
        #[cfg(test)]
        let inject = &self.fail_fdatasync_once;
        self.flush_state.sync(|| {
            #[cfg(test)]
            if inject.swap(false, Ordering::AcqRel) {
                return false;
            }
            ring.fdatasync(fd).is_ok()
        })
    }

    fn clone_worker(&self) -> Option<std::io::Result<Box<dyn BlockBackend>>> {
        Some(self.file.try_clone().map(|file| {
            Box::new(Self {
                file,
                sectors: self.sectors,
                ring: IoRing::new(64),
                flush_state: Arc::clone(&self.flush_state),
                #[cfg(test)]
                fail_fdatasync_once: Arc::clone(&self.fail_fdatasync_once),
            }) as Box<dyn BlockBackend>
        }))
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

/// Tracks in-flight async DMA across all workers so device reset (`status = 0`)
/// quiesces active transfers before returning, with zero mutex contention on
/// the steady-state I/O path.
struct InflightTracker {
    active: AtomicUsize,
    waiting: AtomicBool,
    gate: Mutex<()>,
    cv: Condvar,
}

impl InflightTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active: AtomicUsize::new(0),
            waiting: AtomicBool::new(false),
            gate: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    #[inline]
    fn mark_active(&self) {
        self.active.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    fn finish_active(&self) {
        // `SeqCst` pairs with `wait_quiesce`'s store to `waiting` and load of
        // `active`, ensuring neither side can miss the other's transition.
        if self.active.fetch_sub(1, Ordering::SeqCst) == 1 && self.waiting.load(Ordering::SeqCst) {
            let _guard = self.gate.lock().unwrap();
            self.cv.notify_all();
        }
    }

    fn wait_quiesce(&self) {
        if self.active.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.gate.lock().unwrap();
        self.waiting.store(true, Ordering::SeqCst);
        while self.active.load(Ordering::SeqCst) != 0 {
            guard = self.cv.wait(guard).unwrap();
        }
        self.waiting.store(false, Ordering::Release);
    }
}

/// Board-supplied context enabling lazy per-worker spawning on first queue use.
/// Holds only weak references to the device slot and worker registry so no
/// `Arc` cycle can form between `Board`, `VirtioBlock`, and `DeviceWorker`.
struct AsyncContext {
    slot: Weak<Mutex<crate::dev::VirtioDev>>,
    ram: Arc<Ram>,
    irq_cb: InterruptSink,
    workers: Weak<Mutex<Vec<DeviceWorker>>>,
}

pub struct VirtioBlock {
    pub(super) mmio: VirtioMmio,
    sectors: u64,
    read_only: bool,
    /// Prototype/sync backend: owned directly in sync mode, cloned for earlier
    /// workers in async mode and moved into the final worker once all spawn.
    backend: Option<Box<dyn BlockBackend>>,
    /// Configured backend worker count (`1..=queues`).
    num_workers: usize,
    spawned_workers: usize,
    worker_signals: Vec<Option<Arc<WorkerSignal>>>,
    /// Virtqueues served by each worker (read under `slot.lock()`).
    worker_queues: Vec<Vec<usize>>,
    /// Active worker serving each virtqueue (`None` until first notify).
    queue_worker: Vec<Option<usize>>,
    async_ctx: Option<AsyncContext>,
    inflight: Arc<InflightTracker>,
    logged_fallback: bool,
    #[cfg(test)]
    fail_spawn_after: Option<Arc<AtomicUsize>>,
}

impl VirtioBlock {
    #[cfg(test)]
    pub fn new(disk: File, read_only: bool) -> std::io::Result<Self> {
        Self::with_queues(disk, read_only, 1, 1)
    }

    pub fn with_queues(
        disk: File,
        read_only: bool,
        queues: usize,
        workers: usize,
    ) -> std::io::Result<Self> {
        let backend = RawDisk::new(disk)?;
        Ok(Self::from_backend_with_queues(
            Box::new(backend),
            read_only,
            queues,
            workers,
        ))
    }

    #[cfg(test)]
    pub fn from_backend(backend: Box<dyn BlockBackend>, read_only: bool) -> Self {
        Self::from_backend_with_queues(backend, read_only, 1, 1)
    }

    pub fn from_backend_with_queues(
        backend: Box<dyn BlockBackend>,
        read_only: bool,
        queues: usize,
        workers: usize,
    ) -> Self {
        let sectors = backend.sectors();
        let mmio = VirtioMmio::new(DEVICE_BLOCK, QUEUE_MAX, queues);
        let num_workers = workers.clamp(1, queues);
        Self {
            mmio,
            sectors,
            read_only,
            backend: Some(backend),
            num_workers,
            spawned_workers: 0,
            worker_signals: vec![None; num_workers],
            worker_queues: vec![Vec::new(); num_workers],
            queue_worker: vec![None; queues],
            async_ctx: None,
            inflight: InflightTracker::new(),
            logged_fallback: false,
            #[cfg(test)]
            fail_spawn_after: None,
        }
    }

    pub(super) fn features(&self) -> u64 {
        FEATURE_VERSION_1
            | self.mmio.ring_feature_bits()
            | FEATURE_SEG_MAX
            | FEATURE_FLUSH
            | if self.read_only { FEATURE_READ_ONLY } else { 0 }
            | if self.mmio.queue_count() > 1 {
                FEATURE_MQ
            } else {
                0
            }
    }

    /// Device configuration (VirtIO 1.2 §5.2.4): capacity, size_max, seg_max,
    /// and `num_queues` at offset 34 (`0x22`).
    fn config(&self) -> [u8; 36] {
        let mut config = [0u8; 36];
        config[..8].copy_from_slice(&self.sectors.to_le_bytes());
        config[12..16].copy_from_slice(&(QUEUE_MAX - 2).to_le_bytes());
        config[34..36].copy_from_slice(&(self.mmio.queue_count() as u16).to_le_bytes());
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
        if let Some(queue) = self.mmio.write(offset, value, features) {
            self.notify(queue, ram);
        }
        // VirtIO 1.2 §4.2.2.1: quiesce any in-flight async DMA before reset completes.
        if is_reset {
            self.inflight.wait_quiesce();
        }
    }

    /// Enables lazy async worker spawning for this block device. No worker
    /// thread or extra `io_uring` ring is created until the guest actually
    /// notifies a queue mapped to that worker.
    pub fn attach_async(
        &mut self,
        slot: Weak<Mutex<crate::dev::VirtioDev>>,
        ram: Arc<Ram>,
        irq_cb: InterruptSink,
        workers: Weak<Mutex<Vec<DeviceWorker>>>,
    ) {
        self.async_ctx = Some(AsyncContext {
            slot,
            ram,
            irq_cb,
            workers,
        });
    }

    fn pick_running_worker(&self, queue: usize) -> Option<usize> {
        let running: Vec<usize> = self
            .worker_signals
            .iter()
            .enumerate()
            .filter_map(|(id, sig)| sig.is_some().then_some(id))
            .collect();
        if running.is_empty() {
            None
        } else {
            Some(running[queue % running.len()])
        }
    }

    fn assign_to_existing_worker(&mut self, queue: usize, worker_id: usize) -> Arc<WorkerSignal> {
        self.queue_worker[queue] = Some(worker_id);
        if !self.worker_queues[worker_id].contains(&queue) {
            self.worker_queues[worker_id].push(queue);
        }
        Arc::clone(self.worker_signals[worker_id].as_ref().unwrap())
    }

    /// Acquires a backend for a new worker, returning `(backend, from_prototype)`.
    /// Returns `Err(Some(io_err))` when cloning failed with a host error, or
    /// `Err(None)` when the backend is non-cloneable or already consumed.
    fn acquire_worker_backend(
        &mut self,
    ) -> Result<(Box<dyn BlockBackend>, bool), Option<std::io::Error>> {
        let remaining = self.num_workers - self.spawned_workers;
        if remaining <= 1 {
            return self.backend.take().map(|b| (b, true)).ok_or(None);
        }
        let Some(proto) = self.backend.as_ref() else {
            return Err(None);
        };
        match proto.clone_worker() {
            Some(Ok(cloned)) => Ok((cloned, false)),
            Some(Err(err)) => Err(Some(err)),
            None => {
                // Non-cloneable backend (e.g. unit-test mock): use prototype for one worker.
                self.backend.take().map(|b| (b, true)).ok_or(None)
            }
        }
    }

    fn spawn_worker_thread(
        &self,
        worker_id: usize,
        f: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        #[cfg(test)]
        if let Some(allowed) = &self.fail_spawn_after {
            let left = allowed.load(Ordering::Acquire);
            if left == 0 {
                return Err(std::io::Error::from_raw_os_error(libc::EAGAIN));
            }
            allowed.fetch_sub(1, Ordering::AcqRel);
        }
        std::thread::Builder::new()
            .name(format!("a64box-blk-{worker_id}"))
            .spawn(f)
    }

    fn assign_or_spawn_worker_locked(&mut self, queue: usize) -> Option<Arc<WorkerSignal>> {
        let preferred = queue % self.num_workers;
        if self.worker_signals[preferred].is_some() {
            return Some(self.assign_to_existing_worker(queue, preferred));
        }

        let (slot, ram, irq_cb, workers) = {
            let ctx = self.async_ctx.as_ref()?;
            (
                ctx.slot.upgrade()?,
                Arc::clone(&ctx.ram),
                Arc::clone(&ctx.irq_cb),
                ctx.workers.upgrade()?,
            )
        };

        let (backend, from_prototype) = match self.acquire_worker_backend() {
            Ok(pair) => pair,
            Err(err) => {
                if let Some(err) = err
                    && !self.logged_fallback
                {
                    self.logged_fallback = true;
                    eprintln!(
                        "a64box: virtio-blk worker {preferred} clone failed ({err}); falling back"
                    );
                }
                if let Some(fallback) = self.pick_running_worker(queue) {
                    return Some(self.assign_to_existing_worker(queue, fallback));
                }
                // No worker is running yet: fall back to the already-open prototype
                // so the first worker needs no extra file descriptor.
                (self.backend.take()?, true)
            }
        };

        let signal = WorkerSignal::new();
        let handoff = Arc::new(Mutex::new(Some(backend)));
        let worker_handoff = Arc::clone(&handoff);
        let worker = BlockWorker {
            slot,
            worker_id: preferred,
            read_only: self.read_only,
            sectors: self.sectors,
            ram,
            signal: Arc::clone(&signal),
            inflight: Arc::clone(&self.inflight),
            irq_cb,
        };
        let handle = match self.spawn_worker_thread(preferred, move || {
            let backend = worker_handoff
                .lock()
                .unwrap()
                .take()
                .expect("worker backend missing");
            worker.run(backend);
        }) {
            Ok(handle) => handle,
            Err(err) => {
                if !self.logged_fallback {
                    self.logged_fallback = true;
                    eprintln!(
                        "a64box: virtio-blk worker {preferred} spawn failed ({err}); falling back"
                    );
                }
                if let Some(recovered) = handoff.lock().unwrap().take()
                    && (from_prototype || self.backend.is_none())
                {
                    self.backend = Some(recovered);
                }
                return self
                    .pick_running_worker(queue)
                    .map(|fallback| self.assign_to_existing_worker(queue, fallback));
            }
        };

        self.worker_signals[preferred] = Some(Arc::clone(&signal));
        self.worker_queues[preferred].push(queue);
        self.queue_worker[queue] = Some(preferred);
        self.spawned_workers += 1;
        workers
            .lock()
            .unwrap()
            .push(DeviceWorker::new(Arc::clone(&signal), handle));
        Some(signal)
    }

    fn drain_sync_locked(&mut self, queue: usize, ram: &Ram) {
        let Some(mut backend) = self.backend.take() else {
            self.mmio.fail();
            return;
        };
        let ok = self.drain_sync(queue, ram, &mut *backend).is_some();
        self.backend = Some(backend);
        if !ok {
            self.mmio.fail();
        }
    }

    fn notify(&mut self, queue: usize, ram: &Ram) {
        if !self.mmio.queues[queue].ready || !self.mmio.driver_ok() {
            return;
        }
        if let Some(worker_id) = self.queue_worker[queue]
            && let Some(signal) = &self.worker_signals[worker_id]
        {
            signal.notify_work();
            return;
        }
        if self.async_ctx.is_some() {
            if let Some(signal) = self.assign_or_spawn_worker_locked(queue) {
                signal.notify_work();
            } else {
                // No worker thread could be spawned at all: fall back to
                // synchronous drain with the preserved prototype backend.
                self.drain_sync_locked(queue, ram);
            }
            return;
        }
        // Synchronous path (used by unit tests without a Board worker).
        self.drain_sync_locked(queue, ram);
    }

    fn drain_sync(
        &mut self,
        queue: usize,
        ram: &Ram,
        backend: &mut dyn BlockBackend,
    ) -> Option<()> {
        let mut req = ParsedRequest {
            data: Vec::with_capacity(16),
            ..Default::default()
        };
        let mut segments = Vec::with_capacity(16);
        let mut io_reqs = Vec::with_capacity(16);
        let old_used = self.mmio.queues[queue].used_index;
        let event_idx = self.mmio.event_idx_enabled();
        loop {
            if !self.pop_request_into(queue, ram, &mut segments, &mut req)? {
                if self.mmio.queues[queue].ready
                    && self.mmio.driver_ok()
                    && self.mmio.queues[queue]
                        .arm_avail_event(ram, event_idx)
                        .ok()?
                {
                    continue;
                }
                break;
            }
            let written = execute_request(
                &req,
                ram,
                backend,
                self.read_only,
                self.sectors,
                &mut io_reqs,
            )?;
            self.mmio.queues[queue].push_used(ram, req.head, written)?;
        }
        if self.mmio.queues[queue].should_notify_guest(ram, old_used, event_idx)? {
            self.mmio.interrupts.raise_queue(queue);
        }
        Some(())
    }

    /// Pops and parses one available request from `queue` into `out` under the
    /// device lock. Returns `None` on malformed ring/descriptors, `Some(false)`
    /// when caught up, or `Some(true)` when `out` holds a parsed request.
    fn pop_request_into(
        &mut self,
        queue: usize,
        ram: &Ram,
        segments: &mut Vec<(u64, usize, bool)>,
        out: &mut ParsedRequest,
    ) -> Option<bool> {
        if !self.mmio.queues[queue].ready || !self.mmio.driver_ok() {
            return Some(false);
        }
        let head = match self.mmio.queues[queue].pop_avail(ram) {
            Ok(Some(head)) => head,
            Ok(None) => return Some(false),
            Err(()) => return None,
        };
        self.mmio.collect_chain(queue, ram, head, segments)?;
        if segments.len() < 2 {
            return None;
        }
        let (header_pa, header_len, header_writable) = segments[0];
        let (status_pa, status_len, status_writable) = *segments.last().unwrap();
        if header_len < 16 || header_writable || status_len < 1 || !status_writable {
            return None;
        }
        let mut header = [0u8; 16];
        ram.read_bytes(header_pa, &mut header)?;
        out.head = head;
        out.generation = self.mmio.queues[queue].generation;
        out.kind = u32::from_le_bytes(header[..4].try_into().unwrap());
        out.sector = u64::from_le_bytes(header[8..].try_into().unwrap());
        out.status_pa = status_pa;
        out.data.clear();
        out.data.extend_from_slice(&segments[1..segments.len() - 1]);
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
    worker_id: usize,
    read_only: bool,
    sectors: u64,
    ram: Arc<Ram>,
    signal: Arc<WorkerSignal>,
    inflight: Arc<InflightTracker>,
    irq_cb: InterruptSink,
}

impl BlockWorker {
    fn pop_next_locked(
        &self,
        blk: &mut VirtioBlock,
        next_cursor: &mut usize,
        segments: &mut Vec<(u64, usize, bool)>,
        req: &mut ParsedRequest,
    ) -> Result<Option<usize>, ()> {
        let count = blk.worker_queues[self.worker_id].len();
        if count == 0 {
            return Ok(None);
        }
        let start = *next_cursor % count;
        for step in 0..count {
            let idx = (start + step) % count;
            let queue = blk.worker_queues[self.worker_id][idx];
            match blk.pop_request_into(queue, &self.ram, segments, req) {
                Some(true) => {
                    self.inflight.mark_active();
                    *next_cursor = (idx + 1) % count;
                    return Ok(Some(queue));
                }
                Some(false) => continue,
                None => {
                    blk.mmio.fail();
                    (self.irq_cb)(&mut blk.mmio.interrupts);
                    return Err(());
                }
            }
        }
        // Caught up across all assigned queues: arm `used.avail_event` before
        // going to sleep and re-check so a racing guest kick is never lost.
        if blk.mmio.event_idx_enabled() && blk.mmio.driver_ok() {
            for step in 0..count {
                let idx = (start + step) % count;
                let queue = blk.worker_queues[self.worker_id][idx];
                if !blk.mmio.queues[queue].ready {
                    continue;
                }
                match blk.mmio.queues[queue].arm_avail_event(&self.ram, true) {
                    Ok(true) => match blk.pop_request_into(queue, &self.ram, segments, req) {
                        Some(true) => {
                            self.inflight.mark_active();
                            *next_cursor = (idx + 1) % count;
                            return Ok(Some(queue));
                        }
                        Some(false) => continue,
                        None => {
                            blk.mmio.fail();
                            (self.irq_cb)(&mut blk.mmio.interrupts);
                            return Err(());
                        }
                    },
                    Ok(false) => continue,
                    Err(()) => {
                        blk.mmio.fail();
                        (self.irq_cb)(&mut blk.mmio.interrupts);
                        return Err(());
                    }
                }
            }
        }
        Ok(None)
    }

    fn complete_locked(
        &self,
        blk: &mut VirtioBlock,
        queue: usize,
        req: &ParsedRequest,
        written: Option<u32>,
    ) -> bool {
        // Discard completion silently if the guest reset the device or
        // deactivated this queue mid-flight.
        let vq = &mut blk.mmio.queues[queue];
        if vq.generation != req.generation || !vq.ready {
            return true;
        }
        let old_used = vq.used_index;
        let failed = match written {
            Some(n) => vq.push_used(&self.ram, req.head, n).is_none(),
            None => true,
        };
        if failed {
            blk.mmio.fail();
        }
        blk.mmio
            .complete_queue_batch(queue, &self.ram, old_used, failed, &self.irq_cb)
    }

    fn run(self, mut backend: Box<dyn BlockBackend>) {
        let mut req = ParsedRequest {
            data: Vec::with_capacity(16),
            ..Default::default()
        };
        let mut segments = Vec::with_capacity(16);
        let mut io_reqs = Vec::with_capacity(16);
        // Round-robin cursor across `blk.worker_queues[self.worker_id]`.
        let mut next_cursor = 0usize;
        loop {
            if self.signal.wait_work() {
                return;
            }
            let mut active_queue = {
                let mut guard = self.slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    return;
                };
                self.pop_next_locked(blk, &mut next_cursor, &mut segments, &mut req)
                    .ok()
                    .flatten()
            };
            // Drain available requests across assigned queues, merging each
            // completion with the next pop under one `slot.lock()` acquisition
            // while executing DMA unlocked.
            while let Some(queue) = active_queue {
                let written = execute_request(
                    &req,
                    &self.ram,
                    &mut *backend,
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
                let ok = self.complete_locked(blk, queue, &req, written);
                if self.signal.is_shutdown() {
                    return;
                }
                active_queue = if ok {
                    self.pop_next_locked(blk, &mut next_cursor, &mut segments, &mut req)
                        .ok()
                        .flatten()
                } else {
                    None
                };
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
        let workers = Arc::new(Mutex::new(Vec::new()));
        let irq_seen = Arc::new(AtomicBool::new(false));
        let irq_flag = Arc::clone(&irq_seen);
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                unreachable!()
            };
            blk.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(move |interrupts: &mut Interrupts| {
                    if interrupts.line() {
                        irq_flag.store(true, Ordering::Release);
                    }
                }),
                Arc::downgrade(&workers),
            );
        }
        // Lazy: no worker thread exists before the first notify.
        assert_eq!(workers.lock().unwrap().len(), 0);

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
        assert_eq!(workers.lock().unwrap().len(), 1);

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

        let joined = std::mem::take(&mut *workers.lock().unwrap());
        drop(joined);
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
        let workers = Arc::new(Mutex::new(Vec::new()));
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                unreachable!()
            };
            blk.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(|_| {}),
                Arc::downgrade(&workers),
            );
        }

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

        let joined = std::mem::take(&mut *workers.lock().unwrap());
        drop(joined);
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

    /// Layout of one virtqueue's rings and buffers in RAM at `q_base`.
    fn queue_base(q: usize) -> u64 {
        BASE + 0x1_0000 * (q as u64 + 1)
    }

    fn start_queues(device: &mut VirtioBlock, ram: &Ram, queues: usize) {
        device.write(0x70, 1 | 2, ram);
        device.write(0x14, 0, ram);
        let f0 = device.read(0x10, 4);
        device.write(0x14, 1, ram);
        let f1 = device.read(0x10, 4);
        assert_eq!(f1, 1);
        let want_mq = if queues > 1 { FEATURE_MQ } else { 0 };
        assert_eq!(f0 & FEATURE_MQ, want_mq);
        assert_eq!(device.read(0x100 + 0x22, 2), queues as u64);

        device.write(0x24, 0, ram);
        device.write(0x20, want_mq, ram);
        device.write(0x24, 1, ram);
        device.write(0x20, 1, ram);
        device.write(0x70, 1 | 2 | 8, ram);
        assert_eq!(device.read(0x70, 4), 11);

        for q in 0..queues {
            let qb = queue_base(q);
            device.write(0x30, q as u64, ram);
            assert_eq!(device.read(0x34, 4), QUEUE_MAX as u64);
            device.write(0x38, 8, ram);
            for (offset, address) in [(0x80, qb), (0x90, qb + 0x1000), (0xa0, qb + 0x2000)] {
                device.write(offset, address, ram);
                device.write(offset + 4, 0, ram);
            }
            device.write(0x44, 1, ram);
        }
        device.write(0x70, 15, ram);
    }

    fn enqueue_on_queue(ram: &Ram, q: usize, kind: u32, sector: u64, data: &[u8]) {
        let qb = queue_base(q);
        let desc = qb;
        let avail = qb + 0x1000;
        let hdr_pa = qb + 0x3000;
        let data_pa = qb + 0x4000;
        let status_pa = qb + 0x6000;

        let mut header = [0u8; 16];
        header[..4].copy_from_slice(&kind.to_le_bytes());
        header[8..].copy_from_slice(&sector.to_le_bytes());
        ram.write_bytes(hdr_pa, &header).unwrap();
        if kind == REQUEST_OUT {
            ram.write_bytes(data_pa, data).unwrap();
        }
        ram.write_bytes(status_pa, &[0xff]).unwrap();

        let write_desc = |idx: u64, addr: u64, len: u32, flags: u16, next: u16| {
            let mut entry = [0u8; 16];
            entry[..8].copy_from_slice(&addr.to_le_bytes());
            entry[8..12].copy_from_slice(&len.to_le_bytes());
            entry[12..14].copy_from_slice(&flags.to_le_bytes());
            entry[14..].copy_from_slice(&next.to_le_bytes());
            ram.write_bytes(desc + 16 * idx, &entry).unwrap();
        };

        if kind == REQUEST_FLUSH {
            write_desc(0, hdr_pa, 16, DESC_NEXT, 1);
            write_desc(1, status_pa, 1, DESC_WRITE, 0);
        } else {
            let data_flags = if kind == REQUEST_OUT {
                DESC_NEXT
            } else {
                DESC_NEXT | DESC_WRITE
            };
            write_desc(0, hdr_pa, 16, DESC_NEXT, 1);
            write_desc(1, data_pa, data.len() as u32, data_flags, 2);
            write_desc(2, status_pa, 1, DESC_WRITE, 0);
        }

        let idx = u16_at(ram, avail + 2).unwrap();
        ram.write_bytes(avail + 4 + 2 * (idx as u64 % 8), &0u16.to_le_bytes())
            .unwrap();
        ram.write_bytes(avail + 2, &(idx.wrapping_add(1)).to_le_bytes())
            .unwrap();
    }

    fn wait_used(ram: &Ram, q: usize, want: u16) {
        let used = queue_base(q) + 0x2000;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while u16_at(ram, used + 2) != Some(want) {
            assert!(
                std::time::Instant::now() < deadline,
                "queue {q} timed out waiting for used_idx={want}"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn lazy_workers_spawn_only_for_used_queues() {
        let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
        let mut device = VirtioBlock::with_queues(disk("lazy-mq", 16), false, 4, 4).unwrap();
        start_queues(&mut device, &ram, 4);
        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(device)));
        let workers = Arc::new(Mutex::new(Vec::new()));
        let causes_seen = Arc::new(Mutex::new(0u128));
        let causes_cb = Arc::clone(&causes_seen);
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                unreachable!()
            };
            blk.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(move |interrupts: &mut Interrupts| {
                    *causes_cb.lock().unwrap() |= interrupts.take_causes();
                }),
                Arc::downgrade(&workers),
            );
        }
        assert_eq!(workers.lock().unwrap().len(), 0);

        // Touch only queue 2: exactly 1 worker spawns.
        enqueue_on_queue(&ram, 2, REQUEST_IN, 2, &[0u8; 512]);
        slot.lock().unwrap().write(0x50, 2, &ram);
        assert_eq!(workers.lock().unwrap().len(), 1);
        wait_used(&ram, 2, 1);

        // Touch queue 0: second worker spawns; queues 1 and 3 remain unspawned.
        enqueue_on_queue(&ram, 0, REQUEST_IN, 0, &[0u8; 512]);
        slot.lock().unwrap().write(0x50, 0, &ram);
        assert_eq!(workers.lock().unwrap().len(), 2);
        wait_used(&ram, 0, 1);

        // Repeat on queue 2: reuses existing worker, count stays 2.
        enqueue_on_queue(&ram, 2, REQUEST_IN, 3, &[0u8; 512]);
        slot.lock().unwrap().write(0x50, 2, &ram);
        assert_eq!(workers.lock().unwrap().len(), 2);
        wait_used(&ram, 2, 2);

        let seen = *causes_seen.lock().unwrap();
        assert_eq!(seen, (1u128 << 0) | (1u128 << 2));

        let joined = std::mem::take(&mut *workers.lock().unwrap());
        drop(joined);
    }

    #[test]
    fn multiqueue_raw_and_qcow2_cross_queue_flush_and_fan_in() {
        // 1. Raw disk: 4 queues -> 4 workers, parallel writes, cross-queue flush, cross-queue reads.
        {
            let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
            let mut device = VirtioBlock::with_queues(disk("mq-raw", 32), false, 4, 4).unwrap();
            start_queues(&mut device, &ram, 4);
            let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(device)));
            let workers = Arc::new(Mutex::new(Vec::new()));
            let causes_seen = Arc::new(Mutex::new(0u128));
            let causes_cb = Arc::clone(&causes_seen);
            {
                let mut guard = slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    unreachable!()
                };
                blk.attach_async(
                    Arc::downgrade(&slot),
                    Arc::clone(&ram),
                    Arc::new(move |interrupts: &mut Interrupts| {
                        *causes_cb.lock().unwrap() |= interrupts.take_causes();
                    }),
                    Arc::downgrade(&workers),
                );
            }

            // Enqueue writes across all 4 queues concurrently.
            for q in 0..4usize {
                let pat = vec![0x30 + q as u8; 1024];
                enqueue_on_queue(&ram, q, REQUEST_OUT, (q * 4) as u64, &pat);
            }
            for q in 0..4usize {
                slot.lock().unwrap().write(0x50, q as u64, &ram);
            }
            assert_eq!(workers.lock().unwrap().len(), 4);
            for q in 0..4usize {
                wait_used(&ram, q, 1);
                let mut st = [0u8; 1];
                ram.read_bytes(queue_base(q) + 0x6000, &mut st).unwrap();
                assert_eq!(st[0], OK);
            }

            // Issue FLUSH on queue 0 after all 4 queues' writes completed.
            enqueue_on_queue(&ram, 0, REQUEST_FLUSH, 0, &[]);
            slot.lock().unwrap().write(0x50, 0, &ram);
            wait_used(&ram, 0, 2);
            let mut st = [0u8; 1];
            ram.read_bytes(queue_base(0) + 0x6000, &mut st).unwrap();
            assert_eq!(st[0], OK);

            // Read each queue's sectors back from a *different* queue `(q + 1) % 4`.
            for q in 0..4usize {
                let reader_q = (q + 1) % 4;
                let expect_used = if reader_q == 0 { 3 } else { 2 };
                enqueue_on_queue(&ram, reader_q, REQUEST_IN, (q * 4) as u64, &[0u8; 1024]);
                slot.lock().unwrap().write(0x50, reader_q as u64, &ram);
                wait_used(&ram, reader_q, expect_used);
                let mut back = vec![0u8; 1024];
                ram.read_bytes(queue_base(reader_q) + 0x4000, &mut back)
                    .unwrap();
                assert!(back.iter().all(|&b| b == 0x30 + q as u8));
            }
            assert_eq!(*causes_seen.lock().unwrap(), 0b1111u128);

            let joined = std::mem::take(&mut *workers.lock().unwrap());
            drop(joined);
        }

        // 2. QCOW2 disk: 4 queues fanned into 2 workers (q % 2), cross-queue flush, qemu-img check.
        {
            let dir =
                std::env::temp_dir().join(format!("a64box-blk-mq-qcow2-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let img = dir.join("disk.qcow2");
            assert!(
                std::process::Command::new("qemu-img")
                    .args(["create", "-f", "qcow2", img.to_str().unwrap(), "2M"])
                    .status()
                    .unwrap()
                    .success()
            );

            let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
            let qcow = crate::dev::qcow2::Qcow2Disk::open(&img, false).unwrap();
            let mut device = VirtioBlock::from_backend_with_queues(Box::new(qcow), false, 4, 2);
            start_queues(&mut device, &ram, 4);
            let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(device)));
            let workers = Arc::new(Mutex::new(Vec::new()));
            {
                let mut guard = slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    unreachable!()
                };
                blk.attach_async(
                    Arc::downgrade(&slot),
                    Arc::clone(&ram),
                    Arc::new(|_| {}),
                    Arc::downgrade(&workers),
                );
            }

            // Write 4 KiB per queue across 4 distinct clusters (queues 0..3 -> workers 0, 1).
            for q in 0..4usize {
                let pat = vec![0x70 + q as u8; 4096];
                enqueue_on_queue(&ram, q, REQUEST_OUT, (q as u64) * 128, &pat);
                slot.lock().unwrap().write(0x50, q as u64, &ram);
            }
            assert_eq!(workers.lock().unwrap().len(), 2);
            for q in 0..4usize {
                wait_used(&ram, q, 1);
            }
            enqueue_on_queue(&ram, 3, REQUEST_FLUSH, 0, &[]);
            slot.lock().unwrap().write(0x50, 3, &ram);
            wait_used(&ram, 3, 2);

            // Cross-queue read verification.
            for q in 0..4usize {
                let reader_q = (q + 2) % 4;
                let expect_used = if reader_q == 3 { 3 } else { 2 };
                enqueue_on_queue(&ram, reader_q, REQUEST_IN, (q as u64) * 128, &[0u8; 4096]);
                slot.lock().unwrap().write(0x50, reader_q as u64, &ram);
                wait_used(&ram, reader_q, expect_used);
                let mut back = vec![0u8; 4096];
                ram.read_bytes(queue_base(reader_q) + 0x4000, &mut back)
                    .unwrap();
                assert!(back.iter().all(|&b| b == 0x70 + q as u8));
            }

            let joined = std::mem::take(&mut *workers.lock().unwrap());
            drop(joined);
            drop(slot);

            let chk = std::process::Command::new("qemu-img")
                .args(["check", img.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                chk.status.success(),
                "qemu-img check failed: {}",
                String::from_utf8_lossy(&chk.stdout)
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn multiqueue_reset_quiesces_multiple_active_workers() {
        use std::sync::Barrier;

        struct MultiBlockingBackend {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl BlockBackend for MultiBlockingBackend {
            fn sectors(&self) -> u64 {
                32
            }
            fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
                self.entered.wait();
                self.release.wait();
                for &(pa, len, _) in segs {
                    ram.fill_bytes(pa, len, 0xaa)?;
                }
                Some(true)
            }
            fn write_segments(&mut self, _ram: &Ram, _segs: &[(u64, usize, u64)]) -> Option<bool> {
                Some(true)
            }
            fn flush(&mut self) -> bool {
                true
            }
            fn clone_worker(&self) -> Option<std::io::Result<Box<dyn BlockBackend>>> {
                Some(Ok(Box::new(Self {
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                })))
            }
        }

        let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
        // 2 workers + main test thread = 3 participants per barrier.
        let entered = Arc::new(Barrier::new(3));
        let release = Arc::new(Barrier::new(3));
        let backend = MultiBlockingBackend {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let mut dev = VirtioBlock::from_backend_with_queues(Box::new(backend), false, 2, 2);
        start_queues(&mut dev, &ram, 2);
        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(dev)));
        let workers = Arc::new(Mutex::new(Vec::new()));
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                unreachable!()
            };
            blk.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(|_| {}),
                Arc::downgrade(&workers),
            );
        }

        for q in 0..2usize {
            enqueue_on_queue(&ram, q, REQUEST_IN, q as u64, &[0u8; 512]);
            slot.lock().unwrap().write(0x50, q as u64, &ram);
        }
        assert_eq!(workers.lock().unwrap().len(), 2);
        // Both workers are now concurrently inside `read_segments`.
        entered.wait();

        // Spawn a thread to issue STATUS=0 reset; it must block until BOTH workers finish.
        let reset_done = Arc::new(AtomicBool::new(false));
        let reset_slot = Arc::clone(&slot);
        let reset_ram = Arc::clone(&ram);
        let reset_flag = Arc::clone(&reset_done);
        let reset_thread = std::thread::spawn(move || {
            reset_slot.lock().unwrap().write(0x70, 0, &reset_ram);
            reset_flag.store(true, Ordering::Release);
        });

        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !reset_done.load(Ordering::Acquire),
            "reset returned while workers were still in flight"
        );
        release.wait();
        reset_thread.join().unwrap();
        assert!(reset_done.load(Ordering::Acquire));
        assert_eq!(slot.lock().unwrap().read(0x70, 4), 0);
        // Neither queue's used ring may be clobbered after reset.
        assert_eq!(u16_at(&ram, queue_base(0) + 0x2002), Some(0));
        assert_eq!(u16_at(&ram, queue_base(1) + 0x2002), Some(0));

        let joined = std::mem::take(&mut *workers.lock().unwrap());
        drop(joined);
    }

    #[test]
    fn clone_worker_failure_falls_back_without_failing_disk() {
        struct FlakyCloneBackend {
            data: Arc<Mutex<Vec<u8>>>,
            allow_clones: Arc<AtomicUsize>,
        }
        impl BlockBackend for FlakyCloneBackend {
            fn sectors(&self) -> u64 {
                32
            }
            fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
                let data = self.data.lock().unwrap();
                for &(pa, len, off) in segs {
                    let off = off as usize;
                    ram.write_bytes(pa, &data[off..off + len])?;
                }
                Some(true)
            }
            fn write_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
                let mut data = self.data.lock().unwrap();
                for &(pa, len, off) in segs {
                    let off = off as usize;
                    ram.read_bytes(pa, &mut data[off..off + len])?;
                }
                Some(true)
            }
            fn flush(&mut self) -> bool {
                true
            }
            fn clone_worker(&self) -> Option<std::io::Result<Box<dyn BlockBackend>>> {
                let left = self.allow_clones.load(Ordering::Acquire);
                if left == 0 {
                    return Some(Err(std::io::Error::from_raw_os_error(libc::EMFILE)));
                }
                self.allow_clones.fetch_sub(1, Ordering::AcqRel);
                Some(Ok(Box::new(Self {
                    data: Arc::clone(&self.data),
                    allow_clones: Arc::clone(&self.allow_clones),
                })))
            }
        }

        // Case A: clone succeeds once (worker 0 spawns), then fails with EMFILE on workers 1..3.
        // Case B: clone fails immediately on the very first queue (0 clones allowed).
        for allowed in [1usize, 0usize] {
            let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
            let backend = FlakyCloneBackend {
                data: Arc::new(Mutex::new(vec![0u8; 32 * 512])),
                allow_clones: Arc::new(AtomicUsize::new(allowed)),
            };
            let mut dev = VirtioBlock::from_backend_with_queues(Box::new(backend), false, 4, 4);
            start_queues(&mut dev, &ram, 4);
            let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(dev)));
            let workers = Arc::new(Mutex::new(Vec::new()));
            {
                let mut guard = slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    unreachable!()
                };
                blk.attach_async(
                    Arc::downgrade(&slot),
                    Arc::clone(&ram),
                    Arc::new(|_| {}),
                    Arc::downgrade(&workers),
                );
            }

            for q in 0..4usize {
                let pat = vec![0x40 + q as u8; 512];
                enqueue_on_queue(&ram, q, REQUEST_OUT, q as u64, &pat);
                slot.lock().unwrap().write(0x50, q as u64, &ram);
            }
            assert_eq!(
                slot.lock().unwrap().read(0x70, 4) & STATUS_NEEDS_RESET as u64,
                0,
                "clone failure (allowed={allowed}) must not mark disk NEEDS_RESET"
            );
            for q in 0..4usize {
                wait_used(&ram, q, 1);
                let mut st = [0u8; 1];
                ram.read_bytes(queue_base(q) + 0x6000, &mut st).unwrap();
                assert_eq!(st[0], OK);
            }
            for q in 0..4usize {
                enqueue_on_queue(&ram, q, REQUEST_IN, q as u64, &[0u8; 512]);
                slot.lock().unwrap().write(0x50, q as u64, &ram);
                wait_used(&ram, q, 2);
                let mut back = vec![0u8; 512];
                ram.read_bytes(queue_base(q) + 0x4000, &mut back).unwrap();
                assert!(back.iter().all(|&b| b == 0x40 + q as u8));
            }
            assert_eq!(workers.lock().unwrap().len(), 1);

            let joined = std::mem::take(&mut *workers.lock().unwrap());
            drop(joined);
        }
    }

    #[test]
    fn thread_spawn_failure_does_not_panic_or_poison_and_completes_io() {
        // Case A: worker 0 spawns, workers 1..3 fail spawn with EAGAIN -> queues 1..3 fall back to worker 0.
        // Case B: even worker 0 fails spawn with EAGAIN -> prototype backend is preserved and sync-drained.
        for allowed_spawns in [1usize, 0usize] {
            let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
            let mut dev = VirtioBlock::with_queues(disk("spawn-fail", 32), false, 4, 4).unwrap();
            dev.fail_spawn_after = Some(Arc::new(AtomicUsize::new(allowed_spawns)));
            start_queues(&mut dev, &ram, 4);
            let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(dev)));
            let workers = Arc::new(Mutex::new(Vec::new()));
            {
                let mut guard = slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    unreachable!()
                };
                blk.attach_async(
                    Arc::downgrade(&slot),
                    Arc::clone(&ram),
                    Arc::new(|_| {}),
                    Arc::downgrade(&workers),
                );
            }

            for q in 0..4usize {
                let pat = vec![0x60 + q as u8; 512];
                enqueue_on_queue(&ram, q, REQUEST_OUT, q as u64, &pat);
                slot.lock().unwrap().write(0x50, q as u64, &ram);
            }
            assert_eq!(
                slot.lock().unwrap().read(0x70, 4) & STATUS_NEEDS_RESET as u64,
                0
            );
            assert_eq!(workers.lock().unwrap().len(), allowed_spawns);
            for q in 0..4usize {
                wait_used(&ram, q, 1);
                let mut st = [0u8; 1];
                ram.read_bytes(queue_base(q) + 0x6000, &mut st).unwrap();
                assert_eq!(st[0], OK);
            }
            for q in 0..4usize {
                enqueue_on_queue(&ram, q, REQUEST_IN, q as u64, &[0u8; 512]);
                slot.lock().unwrap().write(0x50, q as u64, &ram);
                wait_used(&ram, q, 2);
                let mut back = vec![0u8; 512];
                ram.read_bytes(queue_base(q) + 0x4000, &mut back).unwrap();
                assert!(back.iter().all(|&b| b == 0x60 + q as u8));
            }

            let joined = std::mem::take(&mut *workers.lock().unwrap());
            drop(joined);
        }
    }

    #[test]
    fn raw_disk_flush_error_is_sticky_across_concurrent_and_later_flushes() {
        let mut h0 = RawDisk::new(disk("flush-sticky", 8)).unwrap();
        h0.fail_fdatasync_once.store(true, Ordering::Release);
        let mut h1 = h0.clone_worker().unwrap().unwrap();

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            let ok = h1.flush();
            (ok, h1)
        });

        barrier.wait();
        let ok0 = h0.flush();
        let (ok1, mut h1) = t1.join().unwrap();

        assert!(!ok0, "first handle flush must report the write-back error");
        assert!(
            !ok1,
            "concurrent handle flush must not succeed after the other handle consumed the error"
        );
        assert!(
            !h0.flush() && !h1.flush(),
            "later flushes on either handle must stay failed once page cache is inconsistent"
        );
    }

    #[test]
    fn disabling_another_queue_does_not_drop_inflight_completion() {
        use std::sync::Barrier;

        struct GateBackend {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl BlockBackend for GateBackend {
            fn sectors(&self) -> u64 {
                32
            }
            fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
                self.entered.wait();
                self.release.wait();
                for &(pa, len, _) in segs {
                    ram.fill_bytes(pa, len, 0x77)?;
                }
                Some(true)
            }
            fn write_segments(&mut self, _ram: &Ram, _segs: &[(u64, usize, u64)]) -> Option<bool> {
                Some(true)
            }
            fn flush(&mut self) -> bool {
                true
            }
            fn clone_worker(&self) -> Option<std::io::Result<Box<dyn BlockBackend>>> {
                Some(Ok(Box::new(Self {
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                })))
            }
        }

        let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = GateBackend {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let mut dev = VirtioBlock::from_backend_with_queues(Box::new(backend), false, 4, 4);
        start_queues(&mut dev, &ram, 4);
        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(dev)));
        let workers = Arc::new(Mutex::new(Vec::new()));
        let q0_irq = Arc::new(AtomicBool::new(false));
        let q0_irq_cb = Arc::clone(&q0_irq);
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                unreachable!()
            };
            blk.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(move |interrupts: &mut Interrupts| {
                    if interrupts.take_causes() & 1 != 0 {
                        q0_irq_cb.store(true, Ordering::Release);
                    }
                }),
                Arc::downgrade(&workers),
            );
        }

        // Start a read on queue 0 and hold it inside `read_segments`.
        enqueue_on_queue(&ram, 0, REQUEST_IN, 0, &[0u8; 512]);
        slot.lock().unwrap().write(0x50, 0, &ram);
        entered.wait();

        // Disable queue 3 (QueueReady = 0) while queue 0's read is in flight.
        {
            let mut g = slot.lock().unwrap();
            g.write(0x30, 3, &ram);
            g.write(0x44, 0, &ram);
        }

        // Release queue 0's read: queue 0 must still complete and raise its interrupt.
        release.wait();
        wait_used(&ram, 0, 1);
        assert!(q0_irq.load(Ordering::Acquire), "queue 0 interrupt was lost");
        let mut data = [0u8; 512];
        ram.read_bytes(queue_base(0) + 0x4000, &mut data).unwrap();
        assert!(data.iter().all(|&b| b == 0x77));

        let joined = std::mem::take(&mut *workers.lock().unwrap());
        drop(joined);
    }

    #[test]
    fn indirect_descriptor_block_write_and_read_round_trip() {
        use crate::dev::virtio::{DESC_INDIRECT, FEATURE_RING_INDIRECT_DESC};

        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::new(disk("indirect", 8), false).unwrap();
        device.write(0x70, 1 | 2, &ram);
        device.write(0x14, 0, &ram);
        assert_ne!(device.read(0x10, 4) & FEATURE_RING_INDIRECT_DESC, 0);
        device.write(0x24, 0, &ram);
        device.write(0x20, FEATURE_RING_INDIRECT_DESC, &ram);
        device.write(0x24, 1, &ram);
        device.write(0x20, 1, &ram);
        device.write(0x70, 1 | 2 | 8, &ram);
        assert_eq!(device.read(0x70, 4), 11);
        device.write(0x38, 8, &ram);
        for (offset, address) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            device.write(offset, address, &ram);
            device.write(offset + 4, 0, &ram);
        }
        device.write(0x44, 1, &ram);
        device.write(0x70, 15, &ram);

        const INDIR: u64 = BASE + 0x7000;
        let write_ind = |idx: u64, addr: u64, len: u32, flags: u16, next: u16| {
            let mut e = [0u8; 16];
            e[..8].copy_from_slice(&addr.to_le_bytes());
            e[8..12].copy_from_slice(&len.to_le_bytes());
            e[12..14].copy_from_slice(&flags.to_le_bytes());
            e[14..].copy_from_slice(&next.to_le_bytes());
            ram.write_bytes(INDIR + 16 * idx, &e).unwrap();
        };

        // Write sector 4 via a 3-entry indirect table referenced from main descriptor 0.
        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(&REQUEST_OUT.to_le_bytes());
        hdr[8..].copy_from_slice(&4u64.to_le_bytes());
        ram.write_bytes(HEADER, &hdr).unwrap();
        ram.fill_bytes(DATA, 512, 0xcd).unwrap();
        ram.write_bytes(STATUS, &[0xff]).unwrap();
        write_ind(0, HEADER, 16, DESC_NEXT, 1);
        write_ind(1, DATA, 512, DESC_NEXT, 2);
        write_ind(2, STATUS, 1, DESC_WRITE, 0);
        descriptor(&ram, 0, INDIR, 3 * 16, DESC_INDIRECT, 0);
        ram.write_bytes(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        let mut st = [0u8; 1];
        ram.read_bytes(STATUS, &mut st).unwrap();
        assert_eq!(st[0], OK);

        // Read sector 4 back via an indirect table.
        hdr[..4].copy_from_slice(&REQUEST_IN.to_le_bytes());
        ram.write_bytes(HEADER, &hdr).unwrap();
        ram.fill_bytes(DATA, 512, 0x00).unwrap();
        ram.write_bytes(STATUS, &[0xff]).unwrap();
        write_ind(1, DATA, 512, DESC_NEXT | DESC_WRITE, 2);
        ram.write_bytes(AVAIL + 6, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &2u16.to_le_bytes()).unwrap();
        device.write(0x50, 0, &ram);
        ram.read_bytes(STATUS, &mut st).unwrap();
        assert_eq!(st[0], OK);
        let mut got = [0u8; 512];
        ram.read_bytes(DATA, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0xcd));
    }

    #[test]
    fn event_idx_suppresses_irqs_and_arms_avail_event_on_async_worker() {
        use crate::dev::virtio::FEATURE_RING_EVENT_IDX;

        let ram = Arc::new(Ram::new(BASE, 1 << 16).unwrap());
        let mut device = VirtioBlock::new(disk("evidx", 8), false).unwrap();
        device.write(0x70, 1 | 2, &ram);
        device.write(0x14, 0, &ram);
        assert_ne!(device.read(0x10, 4) & FEATURE_RING_EVENT_IDX, 0);
        device.write(0x24, 0, &ram);
        device.write(0x20, FEATURE_RING_EVENT_IDX, &ram);
        device.write(0x24, 1, &ram);
        device.write(0x20, 1, &ram);
        device.write(0x70, 1 | 2 | 8, &ram);
        device.write(0x38, 8, &ram);
        for (offset, address) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            device.write(offset, address, &ram);
            device.write(offset + 4, 0, &ram);
        }
        device.write(0x44, 1, &ram);
        device.write(0x70, 15, &ram);

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Block(device)));
        let workers = Arc::new(Mutex::new(Vec::new()));
        let irq_count = Arc::new(AtomicUsize::new(0));
        let irq_cb = Arc::clone(&irq_count);
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                unreachable!()
            };
            blk.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(move |interrupts: &mut Interrupts| {
                    if interrupts.take_causes() & 1 != 0 {
                        irq_cb.fetch_add(1, Ordering::AcqRel);
                    }
                }),
                Arc::downgrade(&workers),
            );
        }

        let used_event_pa = AVAIL + 4 + 2 * 8;
        let avail_event_pa = USED + 4 + 8 * 8;
        // Request an interrupt only when used_index crosses 1 (i.e. on the 2nd completion).
        ram.write_bytes(used_event_pa, &1u16.to_le_bytes()).unwrap();

        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(&REQUEST_IN.to_le_bytes());
        ram.write_bytes(HEADER, &hdr).unwrap();
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(&ram, 1, DATA, 512, DESC_NEXT | DESC_WRITE, 2);
        descriptor(&ram, 2, STATUS, 1, DESC_WRITE, 0);

        // First request completes silently (used_index 0 -> 1 does not cross used_event=1),
        // and worker arms `used.avail_event = 1` before sleeping.
        ram.write_bytes(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        slot.lock().unwrap().write(0x50, 0, &ram);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while u16_at(&ram, avail_event_pa) != Some(1) {
            assert!(
                std::time::Instant::now() < deadline,
                "avail_event not armed"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(u16_at(&ram, USED + 2), Some(1));
        assert_eq!(irq_count.load(Ordering::Acquire), 0);

        // Second request crosses used_event=1 -> fires exactly 1 IRQ and arms avail_event=2.
        ram.write_bytes(AVAIL + 6, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &2u16.to_le_bytes()).unwrap();
        slot.lock().unwrap().write(0x50, 0, &ram);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while u16_at(&ram, avail_event_pa) != Some(2) {
            assert!(
                std::time::Instant::now() < deadline,
                "avail_event=2 not armed"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(u16_at(&ram, USED + 2), Some(2));
        assert_eq!(irq_count.load(Ordering::Acquire), 1);

        let joined = std::mem::take(&mut *workers.lock().unwrap());
        drop(joined);
    }

    #[test]
    fn sync_drain_does_not_lose_raced_kick_at_queue_size_limit() {
        use crate::dev::virtio::FEATURE_RING_EVENT_IDX;
        use std::sync::atomic::AtomicUsize;

        // Simulates a second vCPU publishing entry 4 (using stale avail_event=0,
        // thus skipping its kick) while vCPU A is draining entry 3 of a size-4 queue
        // (hitting the old `count == limit` exit before re-reading `avail.idx`).
        struct RacingPeerBackend {
            reads: AtomicUsize,
        }
        impl BlockBackend for RacingPeerBackend {
            fn sectors(&self) -> u64 {
                8
            }
            fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
                for &(pa, len, _) in segs {
                    ram.fill_bytes(pa, len, 0xab)?;
                }
                if self.reads.fetch_add(1, Ordering::AcqRel) == 3 {
                    // Entry 3 was popped (next == 4), so publishing avail_idx = 5
                    // keeps pending == 1 <= queue size 4 while racing avail_event.
                    ram.write_bytes(AVAIL + 2, &5u16.to_le_bytes())?;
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

        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let mut device = VirtioBlock::from_backend(
            Box::new(RacingPeerBackend {
                reads: AtomicUsize::new(0),
            }),
            false,
        );
        device.write(0x70, 1 | 2, &ram);
        device.write(0x24, 0, &ram);
        device.write(0x20, FEATURE_RING_EVENT_IDX, &ram);
        device.write(0x24, 1, &ram);
        device.write(0x20, 1, &ram);
        device.write(0x70, 1 | 2 | 8, &ram);
        device.write(0x38, 4, &ram); // queue size = 4
        for (offset, address) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            device.write(offset, address, &ram);
            device.write(offset + 4, 0, &ram);
        }
        device.write(0x44, 1, &ram);
        device.write(0x70, 15, &ram);

        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(&REQUEST_IN.to_le_bytes());
        ram.write_bytes(HEADER, &hdr).unwrap();
        descriptor(&ram, 0, HEADER, 16, DESC_NEXT, 1);
        descriptor(&ram, 1, DATA, 512, DESC_NEXT | DESC_WRITE, 2);
        descriptor(&ram, 2, STATUS, 1, DESC_WRITE, 0);
        for slot in 0..4u64 {
            ram.write_bytes(AVAIL + 4 + 2 * slot, &0u16.to_le_bytes())
                .unwrap();
        }
        ram.write_bytes(AVAIL + 2, &4u16.to_le_bytes()).unwrap();

        device.write(0x50, 0, &ram);

        // All 5 entries must have been drained and avail_event armed at 5.
        assert_eq!(u16_at(&ram, USED + 2), Some(5));
        assert_eq!(u16_at(&ram, USED + 4 + 8 * 4), Some(5));
        assert!(device.interrupt());
    }
}
