//! Shared VirtIO-MMIO v2 transport, split virtqueue state machine, interrupt
//! delivery, and background worker signaling.
//!
//! Every guest-supplied address goes through [`Ram`]'s checked helpers, so a
//! malformed ring can break the device (`STATUS_NEEDS_RESET`) but cannot reach
//! host memory or alias live TLB pointers.

pub use crate::dev::virtio_blk::{BlockBackend, RawDisk, SECTOR, VirtioBlock};

use crate::ram::Ram;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const MAGIC: u32 = 0x7472_6976;
pub const VENDOR: u32 = 0x554d_4551;
pub const QUEUE_MAX: u32 = 256;
/// Maximum total descriptors walked for a single chain (direct + indirect),
/// matching QEMU's `VIRTQUEUE_MAX_SIZE`. Bounds cyclic or oversized indirect
/// tables while allowing tables larger than a smaller negotiated ring.
const MAX_INDIRECT_CHAIN: usize = 1024;
pub const FEATURE_RING_INDIRECT_DESC: u64 = 1 << 28;
pub const FEATURE_RING_EVENT_IDX: u64 = 1 << 29;
pub const FEATURE_VERSION_1: u64 = 1 << 32;

/// Transport-level VirtIO ring features shared by every device model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingFeatures {
    pub indirect_desc: bool,
    pub event_idx: bool,
}

impl Default for RingFeatures {
    fn default() -> Self {
        Self {
            indirect_desc: true,
            event_idx: true,
        }
    }
}

impl RingFeatures {
    #[inline]
    pub fn feature_bits(self) -> u64 {
        let mut bits = 0;
        if self.indirect_desc {
            bits |= FEATURE_RING_INDIRECT_DESC;
        }
        if self.event_idx {
            bits |= FEATURE_RING_EVENT_IDX;
        }
        bits
    }
}

/// VirtIO 1.2 §2.7.7.2 / §2.7.9 event-index threshold check with `u16` wrap.
#[inline]
pub fn vring_need_event(event_idx: u16, new_idx: u16, old_idx: u16) -> bool {
    new_idx.wrapping_sub(event_idx.wrapping_add(1)) < new_idx.wrapping_sub(old_idx)
}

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
    pub const CONFIG_GENERATION: u64 = 0x0fc;
    pub const CONFIG: u64 = 0x100;
}

const AVAIL_NO_INTERRUPT: u16 = 1;

pub const STATUS_DRIVER_OK: u32 = 4;
pub const STATUS_FEATURES_OK: u32 = 8;
pub const STATUS_NEEDS_RESET: u32 = 0x40;

pub const DESC_NEXT: u16 = 1;
pub const DESC_WRITE: u16 = 2;
pub const DESC_INDIRECT: u16 = 4;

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
    /// Monotonically incremented when this queue is deactivated or the device
    /// resets, so async workers discard stale completions without affecting
    /// sibling queues.
    pub generation: u64,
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
        // `QUEUE_READY` enforces `self.size.is_power_of_two() && self.size > 0`.
        let slot = (self.next as u64) & (self.size as u64 - 1);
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
    /// `(guest_pa, len, device_writable)`. Supports `VIRTIO_F_RING_INDIRECT_DESC`
    /// when `indirect_allowed` is true. Returns `None` on malformed chains,
    /// cycles, disallowed or nested indirects, or OOB guest addresses.
    pub fn collect_chain(
        &self,
        ram: &Ram,
        head: u16,
        indirect_allowed: bool,
        out: &mut Vec<(u64, usize, bool)>,
    ) -> Option<()> {
        out.clear();
        if self.size == 0 {
            return None;
        }
        let mut index = head;
        let mut direct_walked = 0u32;
        let mut entry = [0u8; 16];
        loop {
            if index as u32 >= self.size || direct_walked >= self.size {
                return None;
            }
            ram.read_bytes(self.descriptors.checked_add(16 * index as u64)?, &mut entry)?;
            let address = u64::from_le_bytes(entry[..8].try_into().unwrap());
            let length = u32::from_le_bytes(entry[8..12].try_into().unwrap());
            let flags = u16::from_le_bytes(entry[12..14].try_into().unwrap());
            if flags & DESC_INDIRECT != 0 {
                // VirtIO 1.2 §2.7.5.3.1 / §2.7.5.3.2: indirect descriptors require
                // negotiation and must not set `DESC_NEXT`, but may follow zero or
                // more normal chained descriptors. `DESC_WRITE` is ignored.
                if !indirect_allowed || flags & DESC_NEXT != 0 {
                    return None;
                }
                return self.collect_indirect(ram, address, length, out);
            }
            if out.len() >= MAX_INDIRECT_CHAIN {
                return None;
            }
            out.push((address, length as usize, flags & DESC_WRITE != 0));
            direct_walked += 1;
            if flags & DESC_NEXT == 0 {
                break;
            }
            index = u16::from_le_bytes(entry[14..].try_into().unwrap());
        }
        Some(())
    }

    fn collect_indirect(
        &self,
        ram: &Ram,
        table_pa: u64,
        byte_len: u32,
        out: &mut Vec<(u64, usize, bool)>,
    ) -> Option<()> {
        if byte_len == 0 || !byte_len.is_multiple_of(16) {
            return None;
        }
        ram.host_range(table_pa, byte_len as usize)?;
        let count = byte_len / 16;
        let mut index = 0u16;
        let mut walked = 0u32;
        let mut entry = [0u8; 16];
        loop {
            if index as u32 >= count || walked >= count || out.len() >= MAX_INDIRECT_CHAIN {
                return None;
            }
            ram.read_bytes(table_pa.checked_add(16 * index as u64)?, &mut entry)?;
            let address = u64::from_le_bytes(entry[..8].try_into().unwrap());
            let length = u32::from_le_bytes(entry[8..12].try_into().unwrap());
            let flags = u16::from_le_bytes(entry[12..14].try_into().unwrap());
            if flags & DESC_INDIRECT != 0 {
                // VirtIO 1.2 §2.7.5.3.1: nested indirect tables are forbidden.
                return None;
            }
            out.push((address, length as usize, flags & DESC_WRITE != 0));
            walked += 1;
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
        // `QUEUE_READY` enforces `self.size.is_power_of_two() && self.size > 0`.
        let slot = (self.used_index as u64) & (self.size as u64 - 1);
        let element = self.used.checked_add(4 + 8 * slot)?;
        let mut entry = [0u8; 8];
        entry[..4].copy_from_slice(&(head as u32).to_le_bytes());
        entry[4..].copy_from_slice(&written.to_le_bytes());
        ram.write_bytes(element, &entry)?;
        std::sync::atomic::fence(Ordering::Release);
        self.used_index = self.used_index.wrapping_add(1);
        ram.write_bytes(self.used.checked_add(2)?, &self.used_index.to_le_bytes())?;
        Some(())
    }

    /// Returns `Some(true)` if the guest requests a used-buffer interrupt for
    /// entries published from `old_used` to `self.used_index`, `Some(false)`
    /// when suppressed via `avail.used_event` (`VIRTIO_F_RING_EVENT_IDX`) or
    /// `VRING_AVAIL_F_NO_INTERRUPT`, or `None` on an invalid guest ring address.
    pub fn should_notify_guest(&self, ram: &Ram, old_used: u16, event_idx: bool) -> Option<bool> {
        if !self.ready || self.size == 0 {
            return None;
        }
        if old_used == self.used_index {
            return Some(false);
        }
        // VirtIO 1.2 §2.7.7.2: full barrier between publishing `used.idx` and
        // reading `avail.flags` / `avail.used_event` so neither side misses the
        // other's update.
        std::sync::atomic::fence(Ordering::SeqCst);
        if event_idx {
            let used_event_pa = self.available.checked_add(4 + 2 * self.size as u64)?;
            let used_event = u16_at(ram, used_event_pa)?;
            Some(vring_need_event(used_event, self.used_index, old_used))
        } else {
            let flags = u16_at(ram, self.available)?;
            Some(flags & AVAIL_NO_INTERRUPT == 0)
        }
    }

    /// Writes `used.avail_event = target` and executes a full barrier so a
    /// subsequent `avail.idx` check pairs with the guest's kick decision
    /// (VirtIO 1.2 §2.7.13.1).
    pub fn set_avail_event(&self, ram: &Ram, target: u16) -> Option<()> {
        if !self.ready || self.size == 0 {
            return None;
        }
        let avail_event_pa = self.used.checked_add(4 + 8 * self.size as u64)?;
        ram.write_bytes(avail_event_pa, &target.to_le_bytes())?;
        std::sync::atomic::fence(Ordering::SeqCst);
        Some(())
    }

    /// Arms `used.avail_event = self.next` when `EVENT_IDX` is negotiated and
    /// re-checks `avail.idx` after a `SeqCst` barrier. Returns `Ok(true)` if
    /// the guest published a descriptor during the arming window (caller must
    /// keep draining instead of sleeping), `Ok(false)` when caught up, or
    /// `Err(())` on an invalid guest ring address.
    pub fn arm_avail_event(&self, ram: &Ram, event_idx: bool) -> Result<bool, ()> {
        if !event_idx || !self.ready || self.size == 0 {
            return Ok(false);
        }
        self.set_avail_event(ram, self.next).ok_or(())?;
        Ok(self.peek_avail(ram)?.is_some())
    }
}

/// Most virtqueues a device can raise an interrupt cause for. The cause
/// bitmap reserves its top bit for a configuration change.
pub const MAX_QUEUE_COUNT: usize = Interrupts::CONFIG_CAUSE as usize;

/// Why a device wants the driver's attention.
///
/// The status bits drive a level-sensitive line. The causes let a transport
/// with message-signalled interrupts choose a vector for each queue. The
/// causes stay a fixed-width bitmap so a transport can copy one on every
/// register access without allocating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Interrupts {
    status: u32,
    causes: u128,
}

impl Interrupts {
    const QUEUE_STATUS: u32 = 1 << 0;
    const CONFIG_STATUS: u32 = 1 << 1;
    /// The cause bit of a configuration change. Lower bits name queues.
    pub const CONFIG_CAUSE: u32 = 127;

    pub fn raise_queue(&mut self, queue: usize) {
        debug_assert!(queue < MAX_QUEUE_COUNT, "queue {queue} has no cause bit");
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
    pub fn take_causes(&mut self) -> u128 {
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

/// Shared VirtIO-MMIO v2 register file with a runtime queue count.
pub struct VirtioMmio {
    pub device_id: u32,
    queue_max: u32,
    pub status: u32,
    features_select: [u32; 2],
    pub driver_features: u64,
    pub interrupts: Interrupts,
    queue_select: u32,
    pub queues: Box<[Virtqueue]>,
    pub ring_features: RingFeatures,
    config_generation: u8,
}

impl VirtioMmio {
    /// A register file exposing `queues` virtqueues, each up to `queue_max`
    /// descriptors. `queues` must not exceed [`MAX_QUEUE_COUNT`].
    pub fn new(device_id: u32, queue_max: u32, queues: usize) -> Self {
        assert!(
            queues > 0 && queues <= MAX_QUEUE_COUNT,
            "queue count {queues}"
        );
        Self {
            device_id,
            queue_max,
            status: 0,
            features_select: [0; 2],
            driver_features: 0,
            interrupts: Interrupts::default(),
            queue_select: 0,
            queues: (0..queues).map(|_| Virtqueue::default()).collect(),
            ring_features: RingFeatures::default(),
            config_generation: 0,
        }
    }

    pub fn bump_config_generation(&mut self) {
        self.config_generation = self.config_generation.wrapping_add(1);
    }

    /// Ring-feature bits advertised by this device.
    #[inline]
    pub fn ring_feature_bits(&self) -> u64 {
        self.ring_features.feature_bits()
    }

    #[inline]
    pub fn indirect_desc_enabled(&self) -> bool {
        self.ring_features.indirect_desc && self.driver_features & FEATURE_RING_INDIRECT_DESC != 0
    }

    #[inline]
    pub fn event_idx_enabled(&self) -> bool {
        self.ring_features.event_idx && self.driver_features & FEATURE_RING_EVENT_IDX != 0
    }

    pub fn collect_chain(
        &self,
        queue: usize,
        ram: &Ram,
        head: u16,
        out: &mut Vec<(u64, usize, bool)>,
    ) -> Option<()> {
        self.queues[queue].collect_chain(ram, head, self.indirect_desc_enabled(), out)
    }

    /// Number of virtqueues this device exposes.
    #[inline]
    pub fn queue_count(&self) -> usize {
        self.queues.len()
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

    /// Finalizes a used-ring batch for `queue` under the device lock, raising
    /// an IRQ or marking the device failed as needed. Returns `false` on failure.
    pub fn complete_queue_batch(
        &mut self,
        queue: usize,
        ram: &Ram,
        old_used: u16,
        failed: bool,
        irq_cb: &InterruptSink,
    ) -> bool {
        if failed {
            irq_cb(&mut self.interrupts);
            return false;
        }
        if self.queues[queue].used_index == old_used {
            return true;
        }
        let event_idx = self.event_idx_enabled();
        match self.queues[queue].should_notify_guest(ram, old_used, event_idx) {
            Some(true) => {
                self.interrupts.raise_queue(queue);
                irq_cb(&mut self.interrupts);
                true
            }
            Some(false) => true,
            None => {
                self.fail();
                irq_cb(&mut self.interrupts);
                false
            }
        }
    }

    pub fn reset(&mut self) {
        self.status = 0;
        self.features_select = [0; 2];
        self.driver_features = 0;
        self.interrupts = Interrupts::default();
        self.queue_select = 0;
        self.config_generation = 0;
        for queue in &mut self.queues {
            let next_generation = queue.generation.wrapping_add(1);
            *queue = Virtqueue {
                generation: next_generation,
                ..Virtqueue::default()
            };
        }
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
            register::CONFIG_GENERATION => self.config_generation as u32,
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
                        q.generation = q.generation.wrapping_add(1);
                    }
                }
            }
            register::QUEUE_NOTIFY if (value as usize) < self.queues.len() => {
                return Some(value as usize);
            }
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

fn signal_eventfd(efd: &OwnedFd) {
    let one: u64 = 1;
    // SAFETY: `efd` is a valid open `eventfd` and `one` is an 8-byte counter.
    let _ = unsafe { libc::write(efd.as_raw_fd(), (&one as *const u64).cast(), 8) };
}

pub(crate) struct WorkerSignal {
    pending: Mutex<(bool, bool)>, // (has_work, shutdown)
    shutdown: AtomicBool,
    cv: Condvar,
    eventfd: Option<OwnedFd>,
}

impl WorkerSignal {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new((false, false)),
            shutdown: AtomicBool::new(false),
            cv: Condvar::new(),
            eventfd: None,
        })
    }

    pub(crate) fn new_with_eventfd() -> Arc<Self> {
        // SAFETY: `eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)` creates an isolated wakeup fd.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        let eventfd = (fd >= 0).then(|| {
            // SAFETY: `fd` is a newly created `eventfd` descriptor owned by `Self`.
            unsafe { OwnedFd::from_raw_fd(fd) }
        });
        Arc::new(Self {
            pending: Mutex::new((false, false)),
            shutdown: AtomicBool::new(false),
            cv: Condvar::new(),
            eventfd,
        })
    }

    pub(crate) fn event_fd(&self) -> Option<RawFd> {
        self.eventfd.as_ref().map(AsRawFd::as_raw_fd)
    }

    pub(crate) fn notify_work(&self) {
        let notify_cv = {
            let mut state = self.pending.lock().unwrap();
            let wake = !state.0;
            state.0 = true;
            if wake && let Some(efd) = &self.eventfd {
                // Keep eventfd write synchronized with `state.0` so
                // `poll_before_wait` cannot drain before the write lands.
                signal_eventfd(efd);
            }
            wake && self.eventfd.is_none()
        };
        if notify_cv {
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

    #[inline]
    pub(crate) fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// Checks for shutdown or queued work before sleeping in `io_uring` `wait_ready`.
    /// Returns `Some(true)` on shutdown, `Some(false)` if work is already pending
    /// (after draining the eventfd counter), or `None` if safe to sleep on `event_fd()`.
    pub(crate) fn poll_before_wait(&self, drain: impl FnOnce(RawFd)) -> Option<bool> {
        let mut state = self.pending.lock().unwrap();
        if state.1 {
            return Some(true);
        }
        if state.0 {
            state.0 = false;
            if let Some(efd) = &self.eventfd {
                drain(efd.as_raw_fd());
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
        self.signal.shutdown.store(true, Ordering::Release);
        {
            let mut state = self.signal.pending.lock().unwrap();
            state.1 = true;
            if let Some(efd) = &self.signal.eventfd {
                signal_eventfd(efd);
            }
        }
        self.signal.cv.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Interrupts, QUEUE_MAX, VirtioMmio, register};

    #[test]
    fn causes_reach_past_thirty_one_queues() {
        let mut interrupts = Interrupts::default();
        let queues = [0u32, 31, 40, 100, 126];
        for &queue in &queues {
            interrupts.raise_queue(queue as usize);
        }
        interrupts.raise_config();
        assert!(interrupts.line());

        let causes = interrupts.take_causes();
        for &queue in &queues {
            assert_eq!((causes >> queue) & 1, 1, "queue {queue} lost its cause");
        }
        assert_eq!((causes >> Interrupts::CONFIG_CAUSE) & 1, 1);
        assert_eq!(causes.count_ones(), (queues.len() + 1) as u32);
        // The status bits stay set, so a driver that polls them still sees it.
        assert!(interrupts.line());

        interrupts.acknowledge(Interrupts::QUEUE_STATUS | Interrupts::CONFIG_STATUS);
        assert!(!interrupts.line());
        assert_eq!(interrupts.take_causes(), 0);
    }

    #[test]
    fn a_runtime_queue_count_bounds_notify_and_size() {
        let mut mmio = VirtioMmio::new(2, QUEUE_MAX, 4);
        assert_eq!(mmio.queue_count(), 4);

        // Every present queue reports the maximum size; the next one does not.
        for index in 0..4 {
            mmio.write(register::QUEUE_SELECT, index as u64, 0);
            assert_eq!(mmio.read_back(register::QUEUE_SIZE_MAX, 0), QUEUE_MAX);
        }
        mmio.write(register::QUEUE_SELECT, 4, 0);
        assert_eq!(mmio.read_back(register::QUEUE_SIZE_MAX, 0), 0);

        // A notify names a queue that exists and nothing beyond it.
        for index in 0..4 {
            assert_eq!(
                mmio.write(register::QUEUE_NOTIFY, index as u64, 0),
                Some(index)
            );
        }
        assert_eq!(mmio.write(register::QUEUE_NOTIFY, 4, 0), None);
    }

    #[test]
    fn reset_clears_every_queue() {
        let mut mmio = VirtioMmio::new(2, QUEUE_MAX, 3);
        for index in 0..3 {
            mmio.write(register::QUEUE_SELECT, index as u64, 0);
            mmio.write(register::QUEUE_SIZE, 8, 0);
            mmio.write(register::QUEUE_READY, 1, 0);
            assert_eq!(mmio.read_back(register::QUEUE_READY, 0), 1);
        }
        mmio.write(register::STATUS, 0, 0);

        assert_eq!(mmio.queue_count(), 3);
        for index in 0..3 {
            mmio.write(register::QUEUE_SELECT, index as u64, 0);
            assert_eq!(mmio.read_back(register::QUEUE_READY, 0), 0);
            assert_eq!(mmio.queues[index].size, 0);
            assert_eq!(mmio.queues[index].generation, 1);
        }

        // Disabling one queue advances only that queue's generation.
        for index in 0..3 {
            mmio.write(register::QUEUE_SELECT, index as u64, 0);
            mmio.write(register::QUEUE_SIZE, 8, 0);
            mmio.write(register::QUEUE_READY, 1, 0);
        }
        mmio.write(register::QUEUE_SELECT, 2, 0);
        mmio.write(register::QUEUE_READY, 0, 0);
        assert_eq!(mmio.queues[0].generation, 1);
        assert_eq!(mmio.queues[1].generation, 1);
        assert_eq!(mmio.queues[2].generation, 2);

        // A subsequent device reset preserves and increments each queue's counter.
        mmio.write(register::STATUS, 0, 0);
        assert_eq!(mmio.queues[0].generation, 2);
        assert_eq!(mmio.queues[1].generation, 2);
        assert_eq!(mmio.queues[2].generation, 3);
    }

    #[test]
    #[should_panic]
    fn a_queue_count_past_the_cause_bitmap_is_rejected() {
        VirtioMmio::new(2, QUEUE_MAX, super::MAX_QUEUE_COUNT + 1);
    }

    #[test]
    fn indirect_descriptor_table_rules_and_bounds() {
        use super::{DESC_INDIRECT, DESC_NEXT, DESC_WRITE, Virtqueue};
        use crate::ram::Ram;

        const BASE: u64 = 0x4000_0000;
        const DESC: u64 = BASE + 0x1000;
        const INDIR: u64 = BASE + 0x2000;
        let ram = Ram::new(BASE, 1 << 16).unwrap();

        let write_desc = |base: u64, idx: u64, addr: u64, len: u32, flags: u16, next: u16| {
            let mut raw = [0u8; 16];
            raw[..8].copy_from_slice(&addr.to_le_bytes());
            raw[8..12].copy_from_slice(&len.to_le_bytes());
            raw[12..14].copy_from_slice(&flags.to_le_bytes());
            raw[14..].copy_from_slice(&next.to_le_bytes());
            ram.write_bytes(base + idx * 16, &raw).unwrap();
        };

        let vq = Virtqueue {
            size: 4,
            ready: true,
            descriptors: DESC,
            ..Virtqueue::default()
        };

        // Valid 3-entry indirect table; DESC_WRITE on the wrapper descriptor is ignored (§2.7.5.3.2).
        write_desc(DESC, 0, INDIR, 3 * 16, DESC_INDIRECT | DESC_WRITE, 0);
        write_desc(INDIR, 0, BASE + 0x4000, 16, DESC_NEXT, 1);
        write_desc(INDIR, 1, BASE + 0x5000, 512, DESC_NEXT | DESC_WRITE, 2);
        write_desc(INDIR, 2, BASE + 0x6000, 1, DESC_WRITE, 0);

        let mut segs = Vec::new();
        // Rejected when VIRTIO_F_RING_INDIRECT_DESC was not negotiated.
        assert!(vq.collect_chain(&ram, 0, false, &mut segs).is_none());
        // Accepted when negotiated.
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_some());
        assert_eq!(
            segs,
            vec![
                (BASE + 0x4000, 16, false),
                (BASE + 0x5000, 512, true),
                (BASE + 0x6000, 1, true),
            ]
        );

        // Reject DESC_NEXT on an indirect wrapper descriptor.
        write_desc(DESC, 0, INDIR, 3 * 16, DESC_INDIRECT | DESC_NEXT, 1);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());

        // Direct descriptor chained to an indirect descriptor succeeds per VirtIO 1.2 §2.7.5.3.2.
        write_desc(DESC, 0, BASE + 0x3000, 16, DESC_NEXT, 1);
        write_desc(DESC, 1, INDIR, 2 * 16, DESC_INDIRECT, 0);
        write_desc(INDIR, 0, BASE + 0x4000, 512, DESC_NEXT | DESC_WRITE, 1);
        write_desc(INDIR, 1, BASE + 0x5000, 1, DESC_WRITE, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_some());
        assert_eq!(
            segs,
            vec![
                (BASE + 0x3000, 16, false),
                (BASE + 0x4000, 512, true),
                (BASE + 0x5000, 1, true),
            ]
        );
        // Direct -> indirect with DESC_NEXT still set on the indirect descriptor is rejected.
        write_desc(DESC, 1, INDIR, 2 * 16, DESC_INDIRECT | DESC_NEXT, 2);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());

        // Indirect tables larger than queue.size (e.g., 5 entries on a size-4 queue, or a
        // short chain inside a larger pre-allocated table) are accepted up to 1024 entries.
        for i in 0..5u64 {
            let flags = if i < 4 { DESC_NEXT } else { DESC_WRITE };
            write_desc(INDIR, i, BASE + 0x4000 + i * 16, 16, flags, (i + 1) as u16);
        }
        write_desc(DESC, 0, INDIR, 5 * 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_some());
        assert_eq!(segs.len(), 5);

        // Short 2-entry chain inside a 16-entry indirect table on a size-4 queue.
        write_desc(INDIR, 0, BASE + 0x4000, 16, DESC_NEXT, 1);
        write_desc(INDIR, 1, BASE + 0x5000, 32, DESC_WRITE, 0);
        write_desc(DESC, 0, INDIR, 16 * 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_some());
        assert_eq!(
            segs,
            vec![(BASE + 0x4000, 16, false), (BASE + 0x5000, 32, true)]
        );

        // Chains exceeding MAX_INDIRECT_CHAIN (1024) total descriptors are rejected.
        for i in 0..1025u64 {
            let flags = if i < 1024 { DESC_NEXT } else { DESC_WRITE };
            write_desc(INDIR, i, BASE + 0x4000, 16, flags, (i + 1) as u16);
        }
        write_desc(DESC, 0, INDIR, 1025 * 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());
        // Direct prefix + indirect entries totaling 1024 succeeds, 1025 fails.
        write_desc(INDIR, 1022, BASE + 0x4000, 16, DESC_WRITE, 0);
        write_desc(DESC, 0, BASE + 0x3000, 16, DESC_NEXT, 1);
        write_desc(DESC, 1, INDIR, 1025 * 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_some());
        assert_eq!(segs.len(), 1024);
        write_desc(INDIR, 1022, BASE + 0x4000, 16, DESC_NEXT, 1023);
        write_desc(INDIR, 1023, BASE + 0x4000, 16, DESC_WRITE, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());

        // Reject zero and unaligned indirect table lengths.
        for bad_len in [0u32, 8, 24] {
            write_desc(DESC, 0, INDIR, bad_len, DESC_INDIRECT, 0);
            assert!(
                vq.collect_chain(&ram, 0, true, &mut segs).is_none(),
                "len {bad_len} must be rejected"
            );
        }

        // Reject nested DESC_INDIRECT inside the indirect table.
        write_desc(DESC, 0, INDIR, 2 * 16, DESC_INDIRECT, 0);
        write_desc(INDIR, 0, BASE + 0x4000, 16, DESC_NEXT, 1);
        write_desc(INDIR, 1, INDIR, 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());

        // Reject cycles and out-of-bounds `next` inside the indirect table.
        write_desc(INDIR, 0, BASE + 0x4000, 16, DESC_NEXT, 1);
        write_desc(INDIR, 1, BASE + 0x5000, 16, DESC_NEXT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());
        write_desc(INDIR, 1, BASE + 0x5000, 16, DESC_NEXT, 2);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());

        // Reject indirect table pointing outside guest RAM or extending past RAM end.
        write_desc(DESC, 0, 0x1000, 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());
        write_desc(DESC, 0, INDIR, 1 << 16, DESC_INDIRECT, 0);
        assert!(vq.collect_chain(&ram, 0, true, &mut segs).is_none());
    }

    #[test]
    fn event_idx_wrap_used_event_and_avail_event_rules() {
        use super::{Virtqueue, u16_at, vring_need_event};
        use crate::ram::Ram;

        // `vring_need_event` exact boundaries and u16 wrap-around.
        assert!(vring_need_event(0, 1, 0));
        assert!(!vring_need_event(1, 1, 0));
        assert!(!vring_need_event(0, 0, 0));
        assert!(vring_need_event(3, 5, 2));
        assert!(!vring_need_event(5, 5, 2));
        assert!(vring_need_event(u16::MAX, 1, u16::MAX));
        assert!(vring_need_event(0, 1, u16::MAX));
        assert!(!vring_need_event(1, 1, u16::MAX));

        const BASE: u64 = 0x4000_0000;
        const AVAIL: u64 = BASE + 0x1000;
        const USED: u64 = BASE + 0x2000;
        let ram = Ram::new(BASE, 1 << 16).unwrap();

        let mut vq = Virtqueue {
            size: 8,
            ready: true,
            available: AVAIL,
            used: USED,
            next: 3,
            used_index: 1,
            ..Virtqueue::default()
        };
        let used_event_pa = AVAIL + 4 + 2 * 8;
        let avail_event_pa = USED + 4 + 8 * 8;

        // With EVENT_IDX on, AVAIL_NO_INTERRUPT is ignored and used_event governs.
        ram.write_bytes(AVAIL, &1u16.to_le_bytes()).unwrap(); // AVAIL_NO_INTERRUPT
        ram.write_bytes(used_event_pa, &0u16.to_le_bytes()).unwrap();
        assert_eq!(vq.should_notify_guest(&ram, 0, false), Some(false));
        assert_eq!(vq.should_notify_guest(&ram, 0, true), Some(true));

        // Moving used_event ahead suppresses notification until used_index crosses it.
        ram.write_bytes(used_event_pa, &2u16.to_le_bytes()).unwrap();
        assert_eq!(vq.should_notify_guest(&ram, 0, true), Some(false));
        vq.used_index = 3;
        assert_eq!(vq.should_notify_guest(&ram, 1, true), Some(true));

        // `arm_avail_event` writes `used.avail_event = next` and detects raced descriptors.
        ram.write_bytes(AVAIL + 2, &3u16.to_le_bytes()).unwrap(); // caught up
        assert_eq!(vq.arm_avail_event(&ram, true), Ok(false));
        assert_eq!(u16_at(&ram, avail_event_pa), Some(3));

        // Guest published a new entry before arming -> returns Ok(true) so caller keeps draining.
        ram.write_bytes(AVAIL + 2, &4u16.to_le_bytes()).unwrap();
        assert_eq!(vq.arm_avail_event(&ram, true), Ok(true));
        assert_eq!(u16_at(&ram, avail_event_pa), Some(3));

        // Out-of-bounds used_event / avail_event returns None / Err instead of panicking.
        let oob = Virtqueue {
            size: 8,
            ready: true,
            available: BASE + (1 << 16) - 4,
            used: BASE + (1 << 16) - 4,
            used_index: 1,
            ..Virtqueue::default()
        };
        assert_eq!(oob.should_notify_guest(&ram, 0, true), None);
        assert_eq!(oob.arm_avail_event(&ram, true), Err(()));

        // Disabled RingFeatures stay off even if a guest writes those bits to DRIVER_FEATURES.
        let mut mmio = VirtioMmio::new(2, QUEUE_MAX, 1);
        mmio.ring_features = super::RingFeatures {
            indirect_desc: false,
            event_idx: false,
        };
        let offered = super::FEATURE_VERSION_1 | mmio.ring_feature_bits();
        mmio.write(register::DRIVER_FEATURES_SELECT, 0, offered);
        mmio.write(
            register::DRIVER_FEATURES,
            super::FEATURE_RING_INDIRECT_DESC | super::FEATURE_RING_EVENT_IDX,
            offered,
        );
        assert!(!mmio.indirect_desc_enabled());
        assert!(!mmio.event_idx_enabled());
    }
}
