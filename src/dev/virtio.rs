//! Shared VirtIO-MMIO v2 transport, block backend abstraction (`io_uring`),
//! and VirtIO block device (`virtio-blk-device`).
//!
//! Every guest-supplied address goes through [`Ram`]'s checked helpers, so a
//! malformed ring can break the device (`STATUS_NEEDS_RESET`) but cannot reach
//! host memory or alias live TLB pointers.

use crate::io_uring::{IoRing, IoSegment};
use crate::ram::Ram;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const MAGIC: u32 = 0x7472_6976;
pub const VENDOR: u32 = 0x554d_4551;
pub const DEVICE_BLOCK: u32 = 2;
pub const QUEUE_MAX: u32 = 256;
pub const SECTOR: u64 = 512;

const FEATURE_SEG_MAX: u64 = 1 << 2;
const FEATURE_READ_ONLY: u64 = 1 << 5;
const FEATURE_FLUSH: u64 = 1 << 9;
pub const FEATURE_VERSION_1: u64 = 1 << 32;

/// VirtIO-MMIO register offsets. The PCI transport translates to them.
pub mod register {
    pub const DEVICE_FEATURES: u64 = 0x010;
    pub const DEVICE_FEATURES_SELECT: u64 = 0x014;
    pub const DRIVER_FEATURES: u64 = 0x020;
    pub const DRIVER_FEATURES_SELECT: u64 = 0x024;
    pub const QUEUE_SELECT: u64 = 0x030;
    pub const QUEUE_SIZE_MAX: u64 = 0x034;
    pub const QUEUE_SIZE: u64 = 0x038;
    pub const QUEUE_READY: u64 = 0x044;
    pub const QUEUE_NOTIFY: u64 = 0x050;
    pub const INTERRUPT_STATUS: u64 = 0x060;
    pub const INTERRUPT_ACK: u64 = 0x064;
    pub const STATUS: u64 = 0x070;
    /// Queue addresses are 64 bits wide, low half first.
    pub const QUEUE_DESCRIPTORS: u64 = 0x080;
    pub const QUEUE_DESCRIPTORS_HIGH: u64 = 0x084;
    pub const QUEUE_AVAILABLE: u64 = 0x090;
    pub const QUEUE_AVAILABLE_HIGH: u64 = 0x094;
    pub const QUEUE_USED: u64 = 0x0a0;
    pub const QUEUE_USED_HIGH: u64 = 0x0a4;
    pub const CONFIG: u64 = 0x100;
}

const AVAIL_NO_INTERRUPT: u16 = 1;

pub const STATUS_DRIVER_OK: u32 = 4;
pub const STATUS_FEATURES_OK: u32 = 8;
pub const STATUS_NEEDS_RESET: u32 = 0x40;

pub const DESC_NEXT: u16 = 1;
pub const DESC_WRITE: u16 = 2;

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

fn low_high(value: &mut u64, high: bool, half: u32) {
    *value = if high {
        *value & 0xffff_ffff | (half as u64) << 32
    } else {
        *value & !0xffff_ffff | half as u64
    };
}

#[inline]
pub fn u16_at(ram: &Ram, pa: u64) -> Option<u16> {
    ram.read_u16(pa)
}

/// One VirtIO split virtqueue.
#[derive(Clone, Copy, Default)]
pub struct Virtqueue {
    pub size: u32,
    pub ready: bool,
    pub descriptors: u64,
    pub available: u64,
    pub used: u64,
    /// Next available-ring entry to consume and next used index to fill.
    pub next: u16,
    pub used_index: u16,
}

impl Virtqueue {
    /// Peeks the next available descriptor-chain head without advancing `self.next`.
    pub fn peek_avail(&self, ram: &Ram) -> Result<Option<u16>, ()> {
        if !self.ready || self.size == 0 {
            return Err(());
        }
        let avail_idx = u16_at(ram, self.available.checked_add(2).ok_or(())?).ok_or(())?;
        let pending = avail_idx.wrapping_sub(self.next) as u32;
        if pending == 0 {
            return Ok(None);
        }
        if pending > self.size {
            return Err(());
        }
        let slot = self.next as u64 % self.size as u64;
        let head = u16_at(ram, self.available.checked_add(4 + 2 * slot).ok_or(())?).ok_or(())?;
        Ok(Some(head))
    }

    /// Pops the next available descriptor-chain head from guest RAM, or returns
    /// `Ok(None)` when the ring is caught up. Returns `Err(())` on an invalid
    /// guest ring address.
    pub fn pop_avail(&mut self, ram: &Ram) -> Result<Option<u16>, ()> {
        let Some(head) = self.peek_avail(ram)? else {
            return Ok(None);
        };
        self.next = self.next.wrapping_add(1);
        Ok(Some(head))
    }

    /// Walks the descriptor chain starting at `head` into `out` as
    /// `(guest_pa, len, device_writable)`. Returns `None` on cycle or OOB.
    pub fn collect_chain(
        &self,
        ram: &Ram,
        head: u16,
        out: &mut Vec<(u64, usize, bool)>,
    ) -> Option<()> {
        out.clear();
        let mut index = head;
        let mut entry = [0u8; 16];
        loop {
            if index as u32 >= self.size || out.len() as u32 >= self.size {
                return None;
            }
            ram.read_bytes(self.descriptors.checked_add(16 * index as u64)?, &mut entry)?;
            let address = u64::from_le_bytes(entry[..8].try_into().unwrap());
            let length = u32::from_le_bytes(entry[8..12].try_into().unwrap());
            let flags = u16::from_le_bytes(entry[12..14].try_into().unwrap());
            out.push((address, length as usize, flags & DESC_WRITE != 0));
            if flags & DESC_NEXT == 0 {
                break;
            }
            index = u16::from_le_bytes(entry[14..].try_into().unwrap());
        }
        Some(())
    }

    /// Writes `(head, written)` into the guest's used ring and advances `used_index`.
    pub fn push_used(&mut self, ram: &Ram, head: u16, written: u32) -> Option<()> {
        if !self.ready || self.size == 0 {
            return None;
        }
        let size = self.size as u64;
        let element = self
            .used
            .checked_add(4 + 8 * (self.used_index as u64 % size))?;
        let mut entry = [0u8; 8];
        entry[..4].copy_from_slice(&(head as u32).to_le_bytes());
        entry[4..].copy_from_slice(&written.to_le_bytes());
        ram.write_bytes(element, &entry)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.used_index = self.used_index.wrapping_add(1);
        ram.write_bytes(self.used.checked_add(2)?, &self.used_index.to_le_bytes())?;
        Some(())
    }

    /// Returns `Some(true)` if the guest requests a used-buffer interrupt for
    /// entries published from `old_used` to `self.used_index`, `Some(false)`
    /// when suppressed via `VRING_AVAIL_F_NO_INTERRUPT`, or `None` on an
    /// invalid guest ring address.
    pub fn should_notify_guest(&self, ram: &Ram, old_used: u16) -> Option<bool> {
        if !self.ready || self.size == 0 {
            return None;
        }
        if old_used == self.used_index {
            return Some(false);
        }
        // VirtIO 1.2 §2.7.7.2: full barrier between publishing `used.idx` and
        // reading `avail.flags` so neither side misses the other's update.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let flags = u16_at(ram, self.available)?;
        Some(flags & AVAIL_NO_INTERRUPT == 0)
    }
}

/// Why a device wants the driver's attention.
///
/// The status bits drive a level-sensitive line. The causes let a transport
/// with message-signalled interrupts choose a vector for each queue.
#[derive(Clone, Copy, Debug, Default)]
pub struct Interrupts {
    status: u32,
    causes: u32,
}

impl Interrupts {
    const QUEUE_STATUS: u32 = 1 << 0;
    const CONFIG_STATUS: u32 = 1 << 1;
    /// The cause bit of a configuration change. Lower bits name queues.
    pub const CONFIG_CAUSE: u32 = 31;

    pub fn raise_queue(&mut self, queue: usize) {
        self.status |= Self::QUEUE_STATUS;
        self.causes |= 1 << queue;
    }

    pub fn raise_config(&mut self) {
        self.status |= Self::CONFIG_STATUS;
        self.causes |= 1 << Self::CONFIG_CAUSE;
    }

    /// Reads and clears the status, as the PCI status register does.
    pub fn take_status(&mut self) -> u32 {
        std::mem::take(self).status
    }

    /// Takes the causes to send as messages. The status bits stay set, so a
    /// driver that polls them still sees them.
    pub fn take_causes(&mut self) -> u32 {
        std::mem::take(&mut self.causes)
    }

    fn acknowledge(&mut self, status: u32) {
        self.status &= !status;
        if self.status == 0 {
            self.causes = 0;
        }
    }

    /// Level of the interrupt line.
    #[inline]
    pub fn line(&self) -> bool {
        self.status != 0
    }
}

/// Delivers a device's interrupts. Called with the device lock held.
pub type InterruptSink = Arc<dyn Fn(&mut Interrupts) + Send + Sync>;

/// Shared VirtIO-MMIO v2 register file with `N` split virtqueues.
pub struct VirtioMmio<const N: usize> {
    pub device_id: u32,
    queue_max: u32,
    pub status: u32,
    features_select: [u32; 2],
    pub driver_features: u64,
    pub interrupts: Interrupts,
    queue_select: u32,
    pub queues: [Virtqueue; N],
    /// Monotonically incremented on reset so async workers discard stale completions.
    pub generation: u64,
}

impl<const N: usize> VirtioMmio<N> {
    pub fn new(device_id: u32, queue_max: u32) -> Self {
        Self {
            device_id,
            queue_max,
            status: 0,
            features_select: [0; 2],
            driver_features: 0,
            interrupts: Interrupts::default(),
            queue_select: 0,
            queues: [Virtqueue::default(); N],
            generation: 0,
        }
    }

    #[inline]
    pub fn interrupt(&self) -> bool {
        self.interrupts.line()
    }

    #[inline]
    pub fn driver_ok(&self) -> bool {
        self.status & (STATUS_DRIVER_OK | STATUS_NEEDS_RESET) == STATUS_DRIVER_OK
    }

    pub fn fail(&mut self) {
        self.status |= STATUS_NEEDS_RESET;
        self.interrupts.raise_config();
    }

    pub fn reset(&mut self) {
        self.status = 0;
        self.features_select = [0; 2];
        self.driver_features = 0;
        self.interrupts = Interrupts::default();
        self.queue_select = 0;
        self.queues = [Virtqueue::default(); N];
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn read(&self, offset: u64, size: usize, features: u64, config: &[u8]) -> u64 {
        if offset >= register::CONFIG {
            let start = (offset - register::CONFIG) as usize;
            return (0..size).fold(0, |value, i| {
                value | (*config.get(start + i).unwrap_or(&0) as u64) << (8 * i)
            });
        }
        let q = self.queues.get(self.queue_select as usize);
        (match offset {
            0x000 => MAGIC,
            0x004 => 2,
            0x008 => self.device_id,
            0x00c => VENDOR,
            register::DEVICE_FEATURES => match self.features_select[0] {
                0 => features as u32,
                1 => (features >> 32) as u32,
                _ => 0,
            },
            register::QUEUE_SIZE_MAX => q.map_or(0, |_| self.queue_max),
            register::QUEUE_READY => q.map_or(0, |q| q.ready as u32),
            register::INTERRUPT_STATUS => self.interrupts.status,
            register::STATUS => self.status,
            _ => 0,
        }) as u64
    }

    /// Reads a register through the PCI transport, where the registers that
    /// are write-only over MMIO can be read back too.
    pub fn read_back(&self, offset: u64, features: u64) -> u32 {
        let queue = self.queues.get(self.queue_select as usize);
        let address = |field: fn(&Virtqueue) -> u64| {
            let value = queue.map_or(0, field);
            (value >> if offset & 4 != 0 { 32 } else { 0 }) as u32
        };
        match offset {
            register::DEVICE_FEATURES_SELECT => self.features_select[0],
            register::DRIVER_FEATURES_SELECT => self.features_select[1],
            register::DRIVER_FEATURES => match self.features_select[1] {
                0 => self.driver_features as u32,
                1 => (self.driver_features >> 32) as u32,
                _ => 0,
            },
            register::QUEUE_SELECT => self.queue_select,
            // A queue has its maximum size until the driver picks another.
            register::QUEUE_SIZE => queue.map_or(0, |q| match q.size {
                0 => self.queue_max,
                size => size,
            }),
            register::QUEUE_DESCRIPTORS | register::QUEUE_DESCRIPTORS_HIGH => {
                address(|q| q.descriptors)
            }
            register::QUEUE_AVAILABLE | register::QUEUE_AVAILABLE_HIGH => address(|q| q.available),
            register::QUEUE_USED | register::QUEUE_USED_HIGH => address(|q| q.used),
            _ => self.read(offset, 4, features, &[]) as u32,
        }
    }

    /// Applies an MMIO write and returns `Some(queue_idx)` when the guest
    /// notified a valid queue.
    pub fn write(&mut self, offset: u64, value: u64, features: u64) -> Option<usize> {
        let value = value as u32;
        let high = offset & 4 != 0;
        let qsel = self.queue_select as usize;
        match offset {
            register::DEVICE_FEATURES_SELECT => self.features_select[0] = value,
            register::DRIVER_FEATURES_SELECT => self.features_select[1] = value,
            register::DRIVER_FEATURES if self.features_select[1] < 2 => low_high(
                &mut self.driver_features,
                self.features_select[1] == 1,
                value,
            ),
            register::QUEUE_SELECT => self.queue_select = value,
            register::QUEUE_SIZE => {
                if let Some(q) = self.queues.get_mut(qsel)
                    && !q.ready
                {
                    q.size = value;
                }
            }
            register::QUEUE_READY => {
                if let Some(q) = self.queues.get_mut(qsel) {
                    let was_ready = q.ready;
                    let size = q.size;
                    q.ready = value & 1 != 0 && size.is_power_of_two() && size <= self.queue_max;
                    if was_ready && !q.ready {
                        self.generation = self.generation.wrapping_add(1);
                    }
                }
            }
            register::QUEUE_NOTIFY if (value as usize) < N => return Some(value as usize),
            register::INTERRUPT_ACK => self.interrupts.acknowledge(value),
            register::STATUS if value == 0 => self.reset(),
            register::STATUS => {
                let accepted = self.driver_features & !features == 0
                    && self.driver_features & FEATURE_VERSION_1 != 0;
                let refused = if accepted { 0 } else { STATUS_FEATURES_OK };
                self.status = value & !refused | self.status & STATUS_NEEDS_RESET;
            }
            register::QUEUE_DESCRIPTORS | register::QUEUE_DESCRIPTORS_HIGH => {
                if let Some(q) = self.queues.get_mut(qsel)
                    && !q.ready
                {
                    low_high(&mut q.descriptors, high, value);
                }
            }
            register::QUEUE_AVAILABLE | register::QUEUE_AVAILABLE_HIGH => {
                if let Some(q) = self.queues.get_mut(qsel)
                    && !q.ready
                {
                    low_high(&mut q.available, high, value);
                }
            }
            register::QUEUE_USED | register::QUEUE_USED_HIGH => {
                if let Some(q) = self.queues.get_mut(qsel)
                    && !q.ready
                {
                    low_high(&mut q.used, high, value);
                }
            }
            _ => (),
        }
        None
    }
}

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
}

impl BlockBackend for RawDisk {
    fn sectors(&self) -> u64 {
        self.sectors
    }

    fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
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
        // SAFETY: Every pointer came from `ram.host_range(pa, len)` and `ram` outlives this call.
        let res = unsafe { self.ring.rw_batch(self.file.as_raw_fd(), &io_segs, false) };
        // Invalidate any tracked code pages written by DMA, even on partial error.
        for &(pa, len, _) in segs {
            if len > 0 {
                ram.invalidate_code_range(pa, len);
            }
        }
        Some(res.is_ok())
    }

    fn write_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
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
        // SAFETY: Every pointer came from `ram.host_range(pa, len)` and `ram` outlives this call.
        let res = unsafe { self.ring.rw_batch(self.file.as_raw_fd(), &io_segs, true) };
        Some(res.is_ok())
    }

    fn flush(&mut self) -> bool {
        self.ring.fdatasync(self.file.as_raw_fd()).is_ok()
    }
}

struct ParsedRequest {
    head: u16,
    generation: u64,
    kind: u32,
    sector: u64,
    status_pa: u64,
    /// `(guest_pa, len, writable)` for each data descriptor in the chain.
    data: Vec<(u64, usize, bool)>,
}

pub(crate) struct WorkerSignal {
    pending: Mutex<(bool, bool)>, // (has_work, shutdown)
    cv: Condvar,
    eventfd: Option<std::os::fd::RawFd>,
}

impl Drop for WorkerSignal {
    fn drop(&mut self) {
        if let Some(efd) = self.eventfd {
            // SAFETY: `efd` is owned exclusively by this `WorkerSignal`.
            unsafe { libc::close(efd) };
        }
    }
}

impl WorkerSignal {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new((false, false)),
            cv: Condvar::new(),
            eventfd: None,
        })
    }

    pub(crate) fn new_with_eventfd() -> Arc<Self> {
        // SAFETY: `eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)` creates an isolated wakeup fd.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        let eventfd = (fd >= 0).then_some(fd);
        Arc::new(Self {
            pending: Mutex::new((false, false)),
            cv: Condvar::new(),
            eventfd,
        })
    }

    pub(crate) fn event_fd(&self) -> Option<std::os::fd::RawFd> {
        self.eventfd
    }

    pub(crate) fn notify_work(&self) {
        let mut state = self.pending.lock().unwrap();
        let wake = !state.0;
        state.0 = true;
        if wake {
            if let Some(efd) = self.eventfd {
                let one: u64 = 1;
                // SAFETY: `efd` is a valid open `eventfd` and `one` is an 8-byte counter.
                let _ = unsafe { libc::write(efd, (&one as *const u64).cast(), 8) };
            }
            self.cv.notify_one();
        }
    }

    pub(crate) fn wait_work(&self) -> bool {
        let mut state = self.pending.lock().unwrap();
        while !state.0 && !state.1 {
            state = self.cv.wait(state).unwrap();
        }
        let shutdown = state.1;
        state.0 = false;
        shutdown
    }

    pub(crate) fn is_shutdown(&self) -> bool {
        self.pending.lock().unwrap().1
    }

    /// Checks for shutdown or queued work before sleeping in `io_uring` `wait_ready`.
    /// Returns `Some(true)` on shutdown, `Some(false)` if work is already pending
    /// (after draining the eventfd counter), or `None` if safe to sleep on `event_fd()`.
    pub(crate) fn poll_before_wait(&self, drain: impl FnOnce(std::os::fd::RawFd)) -> Option<bool> {
        let mut state = self.pending.lock().unwrap();
        if state.1 {
            return Some(true);
        }
        if state.0 {
            state.0 = false;
            if let Some(efd) = self.eventfd {
                drain(efd);
            }
            return Some(false);
        }
        None
    }

    pub(crate) fn wait_timeout(&self, timeout: std::time::Duration) -> bool {
        let mut state = self.pending.lock().unwrap();
        if !state.0 && !state.1 {
            let (next, _) = self.cv.wait_timeout(state, timeout).unwrap();
            state = next;
        }
        let shutdown = state.1;
        state.0 = false;
        shutdown
    }
}

/// Owned handle for a background VirtIO device worker thread, joined cleanly on drop.
pub struct DeviceWorker {
    signal: Arc<WorkerSignal>,
    handle: Option<JoinHandle<()>>,
}

impl DeviceWorker {
    pub(crate) fn new(signal: Arc<WorkerSignal>, handle: JoinHandle<()>) -> Self {
        Self {
            signal,
            handle: Some(handle),
        }
    }
}

impl Drop for DeviceWorker {
    fn drop(&mut self) {
        {
            let mut state = self.signal.pending.lock().unwrap();
            state.1 = true;
            if let Some(efd) = self.signal.eventfd {
                let one: u64 = 1;
                // SAFETY: `efd` is a valid open `eventfd` and `one` is an 8-byte counter.
                let _ = unsafe { libc::write(efd, (&one as *const u64).cast(), 8) };
            }
            self.signal.cv.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub struct VirtioBlock {
    pub(super) mmio: VirtioMmio<1>,
    sectors: u64,
    read_only: bool,
    /// Backend is owned here in synchronous mode, or moved to the async worker thread.
    backend: Option<Box<dyn BlockBackend>>,
    /// Reusable descriptor-chain buffer in synchronous mode.
    segments: Vec<(u64, usize, bool)>,
    worker_signal: Option<Arc<WorkerSignal>>,
    /// Tracks whether the async worker currently has an `execute_request` DMA in flight,
    /// so device reset (`status = 0`) quiesces active DMA before returning.
    inflight: Option<Arc<(Mutex<bool>, Condvar)>>,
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
            let (lock, cv) = &**inflight;
            let mut active = lock.lock().unwrap();
            while *active {
                active = cv.wait(active).unwrap();
            }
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
            let inflight = Arc::new((Mutex::new(false), Condvar::new()));
            blk.worker_signal = Some(Arc::clone(&signal));
            blk.inflight = Some(Arc::clone(&inflight));
            (backend, blk.read_only, blk.sectors, signal, inflight)
        };
        let worker_signal = Arc::clone(&signal);
        let handle = std::thread::Builder::new()
            .name("a64box-blk".into())
            .spawn(move || {
                block_worker_loop(
                    slot,
                    backend,
                    read_only,
                    sectors,
                    ram,
                    worker_signal,
                    inflight,
                    irq_cb,
                )
            })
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
        let mut io_reqs = Vec::with_capacity(16);
        let old_used = self.mmio.queues[0].used_index;
        while let Some(req) = self.pop_request(ram)? {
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

    /// Pops and parses one available request under the device lock.
    /// Returns `None` on malformed ring/descriptors, `Some(None)` when caught up.
    fn pop_request(&mut self, ram: &Ram) -> Option<Option<ParsedRequest>> {
        if !self.mmio.queues[0].ready || !self.mmio.driver_ok() {
            return Some(None);
        }
        let head = match self.mmio.queues[0].pop_avail(ram) {
            Ok(Some(head)) => head,
            Ok(None) => return Some(None),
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
        let kind = u32::from_le_bytes(header[..4].try_into().unwrap());
        let sector = u64::from_le_bytes(header[8..].try_into().unwrap());
        let data = self.segments[1..self.segments.len() - 1].to_vec();
        Some(Some(ParsedRequest {
            head,
            generation: self.mmio.generation,
            kind,
            sector,
            status_pa,
            data,
        }))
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

#[allow(clippy::too_many_arguments)]
fn block_worker_loop(
    slot: Arc<Mutex<crate::dev::VirtioDev>>,
    mut backend: Box<dyn BlockBackend>,
    read_only: bool,
    sectors: u64,
    ram: Arc<Ram>,
    signal: Arc<WorkerSignal>,
    inflight: Arc<(Mutex<bool>, Condvar)>,
    irq_cb: InterruptSink,
) {
    let mut io_reqs = Vec::with_capacity(16);
    loop {
        if signal.wait_work() {
            return;
        }
        // Drain available requests, performing actual disk I/O outside the device lock.
        loop {
            if signal.is_shutdown() {
                return;
            }
            let next_req = {
                let mut guard = slot.lock().unwrap();
                let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                    return;
                };
                match blk.pop_request(&ram) {
                    Some(Some(req)) => {
                        *inflight.0.lock().unwrap() = true;
                        Ok(Some(req))
                    }
                    Some(None) => Ok(None),
                    None => {
                        blk.mmio.fail();
                        irq_cb(&mut blk.mmio.interrupts);
                        Err(())
                    }
                }
            };
            let Ok(Some(req)) = next_req else {
                break;
            };
            let written =
                execute_request(&req, &ram, &mut *backend, read_only, sectors, &mut io_reqs);
            // Signal DMA completion BEFORE acquiring `slot.lock()` so a concurrent reset
            // waiting on `inflight` under `slot.lock()` can never deadlock.
            {
                let mut active = inflight.0.lock().unwrap();
                *active = false;
                inflight.1.notify_all();
            }
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Block(blk) = &mut *guard else {
                return;
            };
            // Discard completion silently if the guest reset/deactivated the device mid-flight.
            if blk.mmio.generation != req.generation || !blk.mmio.queues[0].ready {
                continue;
            }
            let old_used = blk.mmio.queues[0].used_index;
            match written {
                Some(n) if blk.mmio.queues[0].push_used(&ram, req.head, n).is_some() => {
                    match blk.mmio.queues[0].should_notify_guest(&ram, old_used) {
                        Some(true) => {
                            blk.mmio.interrupts.raise_queue(0);
                            irq_cb(&mut blk.mmio.interrupts);
                        }
                        Some(false) => {}
                        None => {
                            blk.mmio.fail();
                            irq_cb(&mut blk.mmio.interrupts);
                            break;
                        }
                    }
                }
                _ => {
                    blk.mmio.fail();
                    irq_cb(&mut blk.mmio.interrupts);
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};

    const BASE: u64 = 0x4000_0000;
    const DESC: u64 = BASE + 0x1000;
    const AVAIL: u64 = BASE + 0x2000;
    const USED: u64 = BASE + 0x3000;
    const HEADER: u64 = BASE + 0x4000;
    const DATA: u64 = BASE + 0x5000;
    const STATUS: u64 = BASE + 0x6000;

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
