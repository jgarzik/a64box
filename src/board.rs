//! The virt board: guest RAM, the device memory map and interrupt wiring.
//!
//! The layout follows QEMU's `virt` machine so its device trees and guest
//! kernels apply unchanged.
//!
//! [`Board`] is `Send + Sync` and shared across vCPU threads as `Arc<Board>`:
//! guest RAM, wall clock, per-vCPU IRQ-pending indicators, and shutdown state
//! are lock-free, while each MMIO device has its own mutex. Lock order is
//! strictly acyclic (`device -> PCI delivery -> gic -> wake.thread`) so device state updates
//! and GIC SPI line updates execute atomically without races or deadlocks.

use crate::cpu::Stop;
use crate::cpu::jit::JitCache;
use crate::debug::Debugger;
#[cfg(test)]
use crate::dev::virtio::VirtioBlock;
use crate::dev::{
    VirtioDev,
    gic::{self, CpuMask, Gic, v2m},
    pci::{self, PciBus},
    pflash::{self, Pflash},
    pl011::Pl011,
    pl031::Pl031,
    virtio::{DeviceWorker, InterruptSink},
    virtio_net::VirtioNet,
};
use crate::ram::Ram;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Firmware ROM, which the boot CPU starts from.
pub const ROM_BASE: u64 = 0;
pub const ROM_SIZE: u64 = pflash::BANK_SIZE as u64;
/// The flash bank for firmware variables.
pub const FLASH_BASE: u64 = ROM_BASE + ROM_SIZE;
pub const FLASH_SIZE: u64 = pflash::BANK_SIZE as u64;
pub const RAM_BASE: u64 = 0x4000_0000;
pub const GIC_BASE: u64 = 0x0800_0000;
/// Where devices write to raise message-signalled interrupts.
pub const V2M_BASE: u64 = 0x0802_0000;
pub const UART_BASE: u64 = 0x0900_0000;
pub const UART_SIZE: u64 = 0x1000;
/// Shared peripheral interrupt number of the UART.
pub const UART_SPI: usize = 1;
pub const RTC_BASE: u64 = 0x0901_0000;
pub const RTC_SIZE: u64 = 0x1000;
pub const RTC_SPI: usize = 2;
/// The first VirtIO MMIO transport of the virt board.
pub const VIRTIO_BASE: u64 = 0x0a00_0000;
pub const VIRTIO_SIZE: u64 = 0x200;
pub const VIRTIO_SPI: usize = 16;
/// VirtIO-MMIO transports on the virt board.
pub const MAX_VIRTIO: usize = 32;

/// The parts of the machine that the command line can vary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Topology {
    pub vcpus: usize,
    pub gic: gic::Version,
    /// Attached VirtIO-MMIO devices.
    pub virtio: usize,
    /// Whether the board has firmware ROM and a flash bank.
    pub firmware: bool,
}

/// The optional devices to attach.
#[derive(Default)]
pub struct Devices {
    /// Devices on the MMIO transports, in slot order.
    pub mmio: Vec<VirtioDev>,
    /// Devices on PCI bus 0 with their device numbers, 1 to 31.
    pub pci: Vec<(usize, VirtioDev)>,
    /// Firmware variables. Comes with firmware ROM in [`Board::ram`].
    pub flash: Option<Pflash>,
}

/// The generic timer's counter, driven by the host monotonic clock. It stands
/// still while a debugger halts the machine.
pub struct Clock {
    start: Instant,
    /// Nanoseconds that passed while halted, in earlier halts.
    skipped: AtomicU64,
    /// When the current halt began, in nanoseconds after `start`.
    halted_at: AtomicU64,
}

/// [`Clock::halted_at`] of a running clock.
const RUNNING: u64 = u64::MAX;

impl Clock {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            skipped: AtomicU64::new(0),
            halted_at: AtomicU64::new(RUNNING),
        }
    }

    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }

    /// Counter ticks at [`crate::cpu::TIMER_HZ`] since power-on.
    #[inline]
    pub fn now(&self) -> u64 {
        const { assert!(1_000_000_000 % crate::cpu::TIMER_HZ == 0) };
        const NS_PER_TICK: u64 = 1_000_000_000 / crate::cpu::TIMER_HZ;
        let halted_at = self.halted_at.load(Ordering::Relaxed);
        let reached = match halted_at {
            RUNNING => self.elapsed(),
            halted_at => halted_at,
        };
        (reached - self.skipped.load(Ordering::Relaxed)) / NS_PER_TICK
    }

    /// Stops the counter. Both this and [`Self::resume`] need every vCPU
    /// halted, or one could see the counter run backwards.
    pub fn halt(&self) {
        if self.halted_at.load(Ordering::Relaxed) == RUNNING {
            self.halted_at.store(self.elapsed(), Ordering::Relaxed);
        }
    }

    pub fn resume(&self) {
        let halted_at = self.halted_at.swap(RUNNING, Ordering::Relaxed);
        if halted_at != RUNNING {
            let halt = self.elapsed() - halted_at;
            self.skipped.fetch_add(halt, Ordering::Relaxed);
        }
    }
}

/// Host wall-clock time in seconds since the Unix epoch.
fn wall_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Inner-shareable TLB or instruction-cache maintenance broadcast across vCPUs.
#[derive(Clone, Copy, Debug)]
pub enum TlbOp {
    All,
    Asid(u16),
    Page { va: u64, asid: Option<u16> },
    CodeSync,
    EvictWritePfn(usize),
}

impl TlbOp {
    #[inline]
    fn encode(self) -> (u64, u64) {
        match self {
            Self::All => (0, 0),
            Self::Asid(a) => (1, a as u64),
            Self::Page { va, asid: None } => (2, va),
            Self::Page { va, asid: Some(a) } => (3 | ((a as u64) << 8), va),
            Self::CodeSync => (4, 0),
            Self::EvictWritePfn(pfn) => (5, pfn as u64),
        }
    }

    #[inline]
    fn decode(tag: u64, payload: u64) -> Self {
        match tag & 0xff {
            0 => Self::All,
            1 => Self::Asid(payload as u16),
            2 => Self::Page {
                va: payload,
                asid: None,
            },
            3 => Self::Page {
                va: payload,
                asid: Some((tag >> 8) as u16),
            },
            4 => Self::CodeSync,
            5 => Self::EvictWritePfn(payload as usize),
            _ => Self::All,
        }
    }
}

pub const TLB_LOG: usize = 256;

/// Cache-line-isolated `AtomicU64` kept at offset 0 for JIT inline loads.
#[repr(C, align(64))]
pub(crate) struct AlignedAtomicU64(pub(crate) AtomicU64);

/// Lock-free per-slot seqlock entry in the TLB shootdown ring buffer.
#[repr(align(64))]
struct TlbLogSlot {
    /// Monotonic seqlock counter: `2 * epoch` once committed, `2 * epoch - 1`
    /// while a writer is storing `tag`/`payload`. Initialized to `0`.
    seq: AtomicU64,
    tag: AtomicU64,
    payload: AtomicU64,
}

impl TlbLogSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            tag: AtomicU64::new(0),
            payload: AtomicU64::new(0),
        }
    }
}

/// Entry point and context passed by `PSCI_CPU_ON` to a secondary vCPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuStart {
    pub entry: u64,
    pub context: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CpuPower {
    Off,
    Pending(CpuStart),
    On,
}

/// Cache-line-isolated per-vCPU IRQ hint, shootdown ack, active ASID, PSCI power state
/// and `WFI` wake handle.
#[repr(align(64))]
struct VcpuWake {
    irq_pending: AtomicBool,
    online: AtomicBool,
    sleeping: AtomicBool,
    low_has_global: AtomicBool,
    active_asid: AtomicU16,
    tlb_seen: AtomicU64,
    /// `slot_idx + 1` while this vCPU is executing an LSE fast-path atomic on
    /// `Ram::excl_monitors[slot_idx]`, or `0` otherwise. L1-private in steady state.
    lse_slot: AtomicU64,
    thread: Mutex<Option<Thread>>,
    power: Mutex<CpuPower>,
    power_cv: Condvar,
}

impl VcpuWake {
    fn new(initially_on: bool) -> Self {
        Self {
            irq_pending: AtomicBool::new(false),
            online: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            low_has_global: AtomicBool::new(false),
            active_asid: AtomicU16::new(0),
            tlb_seen: AtomicU64::new(0),
            lse_slot: AtomicU64::new(0),
            thread: Mutex::new(None),
            power: Mutex::new(if initially_on {
                CpuPower::On
            } else {
                CpuPower::Off
            }),
            power_cv: Condvar::new(),
        }
    }

    fn unpark(&self) {
        if let Some(thread) = self.thread.lock().unwrap().as_ref() {
            thread.unpark();
        }
    }
}

struct UartState {
    dev: Pl011,
    input: Option<Receiver<u8>>,
    output: Box<dyn Write + Send>,
}

impl UartState {
    fn drain_input(&mut self) -> bool {
        let mut remaining = false;
        while self.dev.can_receive() {
            match self.input.as_ref().map(Receiver::try_recv) {
                Some(Ok(byte)) => {
                    self.dev.receive(byte);
                }
                Some(Err(TryRecvError::Disconnected)) => {
                    self.input = None;
                    break;
                }
                _ => break,
            }
        }
        if !self.dev.can_receive() && self.input.is_some() {
            remaining = true;
        }
        remaining
    }
}

pub struct Board {
    pub ram: Arc<Ram>,
    pub clock: Clock,
    pub jit: JitCache,
    gic: Mutex<Gic>,
    gic_version: gic::Version,
    uart: Mutex<UartState>,
    rtc: Mutex<Pl031>,
    virtio: Box<[Arc<Mutex<VirtioDev>>]>,
    pci: PciBus,
    /// Whether [`ROM_BASE`] and [`FLASH_BASE`] decode.
    has_flash: bool,
    flash: Mutex<Option<Pflash>>,
    device_workers: Arc<Mutex<Vec<DeviceWorker>>>,
    /// Lock-free hints avoiding device mutexes on every `poll()` tick.
    uart_dirty: AtomicBool,
    console_rx_pending: AtomicBool,
    rtc_armed: AtomicBool,
    /// Per-vCPU IRQ-pending flags and thread handles for lock-free polls and wakes.
    wakes: Box<[VcpuWake]>,
    /// Monotonic counter and lock-free bounded ring of inner-shareable TLB/IC broadcasts.
    pub(crate) tlb_epoch: AlignedAtomicU64,
    /// Highest `Ram::code_epoch()` already propagated across all vCPUs via `CodeSync`.
    synced_code_epoch: AtomicU64,
    tlb_log: Box<[TlbLogSlot]>,
    quit: OnceLock<Arc<AtomicBool>>,
    debugger: OnceLock<Arc<Debugger>>,
    stopped: AtomicBool,
    stop_reason: Mutex<Option<Stop>>,
}

impl Board {
    #[cfg(test)]
    pub fn new(ram: Arc<Ram>, vcpus: usize, disk: Option<VirtioBlock>) -> Self {
        let devices = Devices {
            mmio: disk.into_iter().map(VirtioDev::Block).collect(),
            ..Devices::default()
        };
        Self::with_devices(ram, gic::Version::V2, vcpus, devices)
    }

    pub fn with_devices(
        ram: Arc<Ram>,
        gic_version: gic::Version,
        vcpus: usize,
        devices: Devices,
    ) -> Self {
        assert!(
            devices.mmio.len() <= MAX_VIRTIO,
            "virtio device count exceeds MAX_VIRTIO ({MAX_VIRTIO})"
        );
        let jit =
            JitCache::new(Arc::clone(&ram), vcpus).expect("failed to allocate W^X JIT code cache");
        let virtio = devices
            .mmio
            .into_iter()
            .map(|dev| Arc::new(Mutex::new(dev)))
            .collect();
        let synced_code_epoch = AtomicU64::new(ram.code_epoch());
        Self {
            ram,
            clock: Clock::new(),
            jit,
            gic: Mutex::new(Gic::new(gic_version, vcpus)),
            gic_version,
            uart: Mutex::new(UartState {
                dev: Pl011::default(),
                input: None,
                output: Box::new(std::io::stdout()),
            }),
            rtc: Mutex::new(Pl031::default()),
            virtio,
            pci: PciBus::new(devices.pci),
            has_flash: devices.flash.is_some(),
            flash: Mutex::new(devices.flash),
            device_workers: Arc::new(Mutex::new(Vec::new())),
            uart_dirty: AtomicBool::new(false),
            console_rx_pending: AtomicBool::new(false),
            rtc_armed: AtomicBool::new(false),
            wakes: (0..vcpus).map(|id| VcpuWake::new(id == 0)).collect(),
            tlb_epoch: AlignedAtomicU64(AtomicU64::new(0)),
            synced_code_epoch,
            tlb_log: (0..TLB_LOG).map(|_| TlbLogSlot::new()).collect(),
            quit: OnceLock::new(),
            debugger: OnceLock::new(),
            stopped: AtomicBool::new(false),
            stop_reason: Mutex::new(None),
        }
    }

    /// Starts host I/O threads for the block and network devices.
    pub fn start_io_workers(self: &Arc<Self>) {
        for (slot, device) in self.virtio.iter().enumerate() {
            let weak_board = Arc::downgrade(self);
            self.start_worker(
                device,
                Arc::new(move |interrupts| {
                    if let Some(board) = weak_board.upgrade() {
                        board.set_shared_irq(VIRTIO_SPI + slot, interrupts.line());
                    }
                }),
            );
        }
        for (index, function) in self.pci.functions().iter().enumerate() {
            let weak_board = Arc::downgrade(self);
            self.start_worker(
                function.device(),
                Arc::new(move |interrupts| {
                    if let Some(board) = weak_board.upgrade() {
                        board.pci.functions()[index].deliver(interrupts, &*board);
                    }
                }),
            );
        }
    }

    /// Stops and joins all background device worker threads while the caller
    /// still holds a strong `Arc<Board>`, preventing a worker inside an
    /// interrupt sink from dropping the last `Arc<Board>` on its own thread.
    pub fn stop_io_workers(&self) {
        // Drain worker handles under the lock and drop them outside it so
        // joining workers can never deadlock against `device_workers`.
        let workers = std::mem::take(&mut *self.device_workers.lock().unwrap());
        drop(workers);
    }

    fn start_worker(&self, device: &Arc<Mutex<VirtioDev>>, sink: InterruptSink) {
        let mut guard = device.lock().unwrap();
        match &mut *guard {
            VirtioDev::Block(blk) => {
                blk.attach_async(
                    Arc::downgrade(device),
                    Arc::clone(&self.ram),
                    sink,
                    Arc::downgrade(&self.device_workers),
                );
            }
            VirtioDev::Net(_) => {
                drop(guard);
                let worker =
                    VirtioNet::start_worker(Arc::clone(device), Arc::clone(&self.ram), sink);
                self.device_workers.lock().unwrap().extend(worker);
            }
            VirtioDev::Rng(_) => (),
        }
    }

    /// Attaches an optional host console input channel (e.g. `None` if piped stdin
    /// reached EOF on a prior boot) alongside the cooperative quit flag.
    pub fn attach_console(&self, input: Option<Receiver<u8>>, quit: Arc<AtomicBool>) {
        let _ = self.quit.set(quit);
        let has_input = input.is_some();
        self.uart.lock().unwrap().input = input;
        if has_input {
            self.console_rx_pending.store(true, Ordering::Release);
        }
    }

    /// Lets `debugger` halt this board's vCPUs.
    pub fn attach_debugger(&self, debugger: Arc<Debugger>) {
        let _ = self.debugger.set(debugger);
    }

    pub fn debugger(&self) -> Option<&Debugger> {
        self.debugger.get().map(Arc::as_ref)
    }

    /// Whether a debugger wants `vcpu` halted.
    #[inline]
    pub fn holds(&self, vcpu: usize) -> bool {
        self.debugger().is_some_and(|debugger| debugger.holds(vcpu))
    }

    /// Detaches any live host console input channel for reuse across a PSCI reset.
    pub fn detach_console_input(&self) -> Option<Receiver<u8>> {
        self.uart.lock().unwrap().input.take()
    }

    /// Detaches the flash bank, whose contents survive a machine reset.
    pub fn detach_flash(&self) -> Option<Pflash> {
        self.flash.lock().unwrap().take()
    }

    #[inline]
    pub fn vcpus(&self) -> usize {
        self.wakes.len()
    }

    /// Registers the calling thread as the wake target for `vcpu` and marks it online.
    pub fn register_vcpu(&self, vcpu: usize) -> u64 {
        let epoch = self.tlb_epoch.0.load(Ordering::Acquire);
        if let Some(wake) = self.wakes.get(vcpu) {
            *wake.thread.lock().unwrap() = Some(std::thread::current());
            wake.active_asid.store(0, Ordering::Release);
            wake.low_has_global.store(false, Ordering::Release);
            wake.tlb_seen.store(epoch, Ordering::Release);
            wake.sleeping.store(false, Ordering::Release);
            wake.online.store(true, Ordering::SeqCst);
            self.jit.ack_reclaim(vcpu, self.jit.reclaim_epoch());
            self.jit.set_vcpu_active(vcpu, true);
        }
        epoch
    }

    /// Publishes `vcpu`'s active ASID with `SeqCst` ordering so concurrent
    /// ASID-filtered TLB shootdowns either wait on this vCPU or are observed
    /// by the caller's immediately following `sync_tlb`.
    #[inline]
    pub fn set_active_asid(&self, vcpu: usize, asid: u16) {
        if let Some(wake) = self.wakes.get(vcpu) {
            wake.active_asid.store(asid, Ordering::SeqCst);
        }
    }

    /// Publishes whether `vcpu` may hold global (`nG=0`) low-half (`TTBR0`)
    /// TLB entries that must not be skipped by ASID-filtered shootdowns.
    #[inline]
    pub fn set_low_has_global(&self, vcpu: usize, has_global: bool) {
        if let Some(wake) = self.wakes.get(vcpu) {
            wake.low_has_global.store(
                has_global,
                if has_global {
                    Ordering::SeqCst
                } else {
                    Ordering::Release
                },
            );
        }
    }

    /// Marks `vcpu` as entering the lock-free LSE fast path on `excl_monitors[slot_idx]`
    /// with `SeqCst` ordering so concurrent `LDXR` either drains this op or forces slow path.
    #[inline]
    pub fn enter_lse(&self, vcpu: usize, slot_idx: usize) {
        if self.wakes.len() > 1
            && let Some(wake) = self.wakes.get(vcpu)
        {
            wake.lse_slot.swap((slot_idx + 1) as u64, Ordering::SeqCst);
        }
    }

    /// Clears `vcpu`'s fast-path LSE indicator after the native atomic completes.
    #[inline]
    pub fn exit_lse(&self, vcpu: usize) {
        if self.wakes.len() > 1
            && let Some(wake) = self.wakes.get(vcpu)
        {
            wake.lse_slot.store(0, Ordering::Release);
        }
    }

    /// Raw pointer to `vcpu`'s cache-line-isolated `lse_slot` for inline JIT
    /// LSE Dekker synchronization, or null on single-vCPU guests.
    #[inline]
    pub fn lse_slot_ptr(&self, vcpu: usize) -> *const AtomicU64 {
        if self.wakes.len() > 1
            && let Some(wake) = self.wakes.get(vcpu)
        {
            &wake.lse_slot as *const AtomicU64
        } else {
            std::ptr::null()
        }
    }

    /// Waits for any sibling vCPU already in the fast-path LSE window on
    /// `excl_monitors[slot_idx]` (or wildcard `u64::MAX` from inline JIT LSE)
    /// to finish before `LDXR` samples guest RAM.
    #[inline]
    pub fn wait_lse_slot(&self, exclude_vcpu: usize, slot_idx: usize) {
        if self.wakes.len() <= 1 {
            return;
        }
        let target = (slot_idx + 1) as u64;
        for (i, wake) in self.wakes.iter().enumerate() {
            if i == exclude_vcpu {
                continue;
            }
            loop {
                let v = wake.lse_slot.load(Ordering::Acquire);
                if v != target && v != u64::MAX {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }

    /// Marks `vcpu` offline so active shootdowns do not wait on it.
    pub fn unregister_vcpu(&self, vcpu: usize) {
        if let Some(wake) = self.wakes.get(vcpu) {
            self.jit.set_vcpu_active(vcpu, false);
            wake.online.store(false, Ordering::Release);
            *wake.thread.lock().unwrap() = None;
        }
    }

    /// Powers on a secondary vCPU via `PSCI_CPU_ON`.
    /// Returns `Ok(())` on success, `Err(true)` if already on, `Err(false)` if invalid ID.
    pub fn cpu_on(&self, target: usize, entry: u64, context: u64) -> Result<(), bool> {
        let Some(wake) = self.wakes.get(target) else {
            return Err(false);
        };
        let mut power = wake.power.lock().unwrap();
        if *power != CpuPower::Off {
            return Err(true);
        }
        *power = CpuPower::Pending(CpuStart { entry, context });
        wake.power_cv.notify_one();
        Ok(())
    }

    /// Marks `vcpu` powered off via `PSCI_CPU_OFF`. If no vCPU remains online,
    /// stops the machine cleanly so no worker thread hangs waiting for `CPU_ON`.
    pub fn cpu_off(&self, vcpu: usize) {
        if let Some(wake) = self.wakes.get(vcpu) {
            let mut power = wake.power.lock().unwrap();
            *power = CpuPower::Off;
            wake.power_cv.notify_all();
        }
        if !self.any_cpu_on() {
            self.request_stop(Stop::PowerOff);
        }
    }

    /// Whether at least one vCPU is currently ON or pending ON.
    pub fn any_cpu_on(&self) -> bool {
        self.wakes
            .iter()
            .any(|wake| *wake.power.lock().unwrap() != CpuPower::Off)
    }

    /// Returns `Some(true)` if `target` is ON (or pending ON), `Some(false)` if OFF,
    /// or `None` if `target` is out of range.
    pub fn cpu_is_on(&self, target: usize) -> Option<bool> {
        let wake = self.wakes.get(target)?;
        Some(*wake.power.lock().unwrap() != CpuPower::Off)
    }

    /// Blocks a secondary vCPU worker thread until `PSCI_CPU_ON` starts it or
    /// the machine stops.
    pub fn wait_for_cpu_on(&self, vcpu: usize) -> Option<CpuStart> {
        let wake = self.wakes.get(vcpu)?;
        let mut power = wake.power.lock().unwrap();
        loop {
            if self.is_stopped() {
                return None;
            }
            if let CpuPower::Pending(start) = *power {
                *power = CpuPower::On;
                return Some(start);
            }
            power = wake.power_cv.wait(power).unwrap();
        }
    }

    /// Marks whether `vcpu` is parked in `WFI` (sleeping vCPUs sync TLB/JIT on wake).
    #[inline]
    pub fn set_sleeping(&self, vcpu: usize, sleeping: bool) {
        if let Some(wake) = self.wakes.get(vcpu) {
            wake.sleeping.store(sleeping, Ordering::SeqCst);
            self.jit.set_vcpu_active(vcpu, !sleeping);
        }
    }

    #[inline]
    pub fn tlb_epoch(&self) -> u64 {
        self.tlb_epoch.0.load(Ordering::Acquire)
    }

    /// Returns whether any code-page invalidation since the last completed
    /// `TlbOp::CodeSync` shootdown has not yet been broadcast to all vCPUs.
    #[inline]
    pub fn code_sync_needed(&self, code_epoch: u64) -> bool {
        self.synced_code_epoch.load(Ordering::Acquire) < code_epoch
    }

    /// Records that every vCPU has observed all code invalidations through `code_epoch`.
    #[inline]
    pub fn mark_code_synced(&self, code_epoch: u64) {
        self.synced_code_epoch
            .fetch_max(code_epoch, Ordering::AcqRel);
    }

    #[inline]
    pub fn ack_tlbi(&self, vcpu: usize, epoch: u64) {
        if let Some(wake) = self.wakes.get(vcpu) {
            wake.tlb_seen.store(epoch, Ordering::Release);
        }
    }

    /// Records an inner-shareable TLB/IC maintenance operation lock-free and
    /// returns its monotonic epoch.
    pub fn broadcast_tlbi(&self, op: TlbOp) -> u64 {
        let next = self.tlb_epoch.0.fetch_add(1, Ordering::AcqRel) + 1;
        let slot = &self.tlb_log[((next - 1) as usize) & (TLB_LOG - 1)];
        let prev_seq = next.saturating_sub(TLB_LOG as u64) * 2;
        let writing_seq = next * 2 - 1;
        let mut spins = 0u32;
        while slot
            .seq
            .compare_exchange_weak(prev_seq, writing_seq, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        let (tag, payload) = op.encode();
        slot.tag.store(tag, Ordering::Relaxed);
        slot.payload.store(payload, Ordering::Relaxed);
        slot.seq.store(next * 2, Ordering::Release);
        next
    }

    /// Copies shootdown operations after `since` into `out` lock-free. Returns
    /// `(latest, None)` if more than `TLB_LOG` operations occurred (or a slot
    /// wrapped while reading), telling the caller to flush all.
    pub fn collect_tlbi(&self, since: u64, out: &mut [TlbOp; TLB_LOG]) -> (u64, Option<usize>) {
        let latest = self.tlb_epoch.0.load(Ordering::Acquire);
        let count = latest.saturating_sub(since) as usize;
        if count == 0 {
            return (latest, Some(0));
        }
        if count > TLB_LOG {
            return (latest, None);
        }
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let epoch = since + 1 + i as u64;
            let want = epoch * 2;
            let slot = &self.tlb_log[((epoch - 1) as usize) & (TLB_LOG - 1)];
            let mut spins = 0u32;
            loop {
                let s1 = slot.seq.load(Ordering::Acquire);
                if s1 < want {
                    if spins < 64 {
                        std::hint::spin_loop();
                        spins += 1;
                    } else {
                        std::thread::yield_now();
                    }
                    continue;
                }
                if s1 > want {
                    return (latest, None);
                }
                let tag = slot.tag.load(Ordering::Relaxed);
                let payload = slot.payload.load(Ordering::Relaxed);
                std::sync::atomic::fence(Ordering::Acquire);
                if slot.seq.load(Ordering::Relaxed) != want {
                    return (latest, None);
                }
                *dst = TlbOp::decode(tag, payload);
                break;
            }
        }
        (latest, Some(count))
    }

    /// Returns true once every other online, non-sleeping vCPU matching
    /// `asid_filter` (or any global low-half mapping) has observed `target`.
    pub fn all_vcpus_acked_for(
        &self,
        sender: usize,
        target: u64,
        asid_filter: Option<u16>,
    ) -> bool {
        if self.wakes.len() <= 1 || self.is_stopped() {
            return true;
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        for (i, wake) in self.wakes.iter().enumerate() {
            if i == sender {
                continue;
            }
            if !wake.online.load(Ordering::Acquire) || wake.sleeping.load(Ordering::Acquire) {
                continue;
            }
            if let Some(asid) = asid_filter
                && wake.active_asid.load(Ordering::Acquire) != asid
                && !wake.low_has_global.load(Ordering::Acquire)
            {
                continue;
            }
            if wake.tlb_seen.load(Ordering::Acquire) < target {
                return false;
            }
        }
        true
    }

    /// Signals that host console input or a `Ctrl-A x` quit request arrived.
    pub fn notify_console(&self) {
        self.console_rx_pending.store(true, Ordering::Release);
        if self.quit_requested() {
            self.request_stop(Stop::PowerOff);
        } else {
            self.wake_all();
        }
    }

    /// Records the first machine stop reason and wakes every vCPU thread.
    pub fn request_stop(&self, stop: Stop) {
        let mut slot = self.stop_reason.lock().unwrap();
        if slot.is_none() {
            *slot = Some(stop);
        }
        drop(slot);
        self.stopped.store(true, Ordering::Release);
        for wake in &self.wakes {
            let _guard = wake.power.lock().unwrap();
            wake.power_cv.notify_all();
        }
        self.wake_all();
        if let Some(debugger) = self.debugger() {
            debugger.wake();
        }
    }

    /// Takes the recorded machine stop reason, if any.
    pub fn take_stop(&self) -> Option<Stop> {
        self.stop_reason.lock().unwrap().take()
    }

    /// Whether the machine is stopping (guest power-off/reset, unimplemented
    /// instruction on any vCPU, or `Ctrl-A x`).
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire) || self.quit_requested()
    }

    /// Whether the user requested an exit via the console escape sequence.
    #[inline]
    pub fn quit_requested(&self) -> bool {
        self.quit
            .get()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub fn wake_all(&self) {
        for wake in &self.wakes {
            wake.unpark();
        }
    }

    /// Lock-free check of whether `vcpu` currently has a deliverable IRQ.
    #[inline]
    pub fn irq_pending(&self, vcpu: usize) -> bool {
        self.wakes
            .get(vcpu)
            .is_some_and(|wake| wake.irq_pending.load(Ordering::Acquire))
    }

    fn refresh_vcpu_irq(&self, gic: &Gic, vcpu: usize) {
        let pending = gic.pending(vcpu);
        let wake = &self.wakes[vcpu];
        // Avoid dirtying sibling cache lines with `LOCK XCHG` when unchanged.
        if wake.irq_pending.load(Ordering::Relaxed) == pending {
            return;
        }
        // Dekker pair with `Cpu::wait` (`sleeping.store(true, SeqCst)` -> `irq_pending.load`):
        // only acquire `wake.thread` + `unpark()` when the target vCPU is actually sleeping.
        let prev = wake.irq_pending.swap(pending, Ordering::SeqCst);
        if pending && !prev && wake.sleeping.load(Ordering::SeqCst) {
            wake.unpark();
        }
    }

    fn refresh_irq_mask(&self, gic: &Gic, mut mask: CpuMask) {
        let max_vcpus = self.wakes.len();
        while mask != 0 {
            let vcpu = mask.trailing_zeros() as usize;
            if vcpu < max_vcpus {
                self.refresh_vcpu_irq(gic, vcpu);
            }
            mask &= mask - 1;
        }
    }

    /// Updates `vcpu`'s virtual (PPI 27) and physical (PPI 30) timer lines.
    pub fn set_timers(&self, vcpu: usize, virt: bool, phys: bool) {
        let mut gic = self.gic.lock().unwrap();
        gic.set_private(vcpu, 27, virt);
        gic.set_private(vcpu, 30, phys);
        self.refresh_vcpu_irq(&gic, vcpu);
    }

    fn set_shared_irq(&self, spi: usize, level: bool) {
        let mut gic = self.gic.lock().unwrap();
        if gic.set_shared(spi, level) {
            self.refresh_irq_mask(&gic, gic.spi_targets(spi));
        }
    }

    /// Raises a message-signalled shared interrupt.
    fn signal_shared_irq(&self, spi: usize) {
        let mut gic = self.gic.lock().unwrap();
        gic.signal_shared(spi);
        self.refresh_irq_mask(&gic, gic.spi_targets(spi));
    }

    /// Reads ROM or the flash bank. The CPU reads ROM directly except where an
    /// access crosses its end.
    fn read_flash(&self, pa: u64, size: usize) -> u32 {
        if let Some(offset) = pa.checked_sub(FLASH_BASE) {
            let flash = self.flash.lock().unwrap();
            return flash.as_ref().map_or(0, |flash| flash.read(offset, size));
        }
        let mut bytes = [0; 4];
        let _ = self.ram.read_bytes(pa, &mut bytes[..size.min(4)]);
        u32::from_le_bytes(bytes)
    }

    /// Redirects console output.
    #[cfg(test)]
    pub fn set_output(&self, output: Box<dyn Write + Send>) {
        self.uart.lock().unwrap().output = output;
    }

    fn virtio_slot(&self, pa: u64) -> Option<(usize, u64)> {
        let rel = pa.wrapping_sub(VIRTIO_BASE);
        let span = (self.virtio.len() as u64) * VIRTIO_SIZE;
        if rel < span {
            Some(((rel / VIRTIO_SIZE) as usize, rel % VIRTIO_SIZE))
        } else {
            None
        }
    }

    /// Offset of `pa` from the GIC base, if the GIC decodes it.
    fn gic_offset(&self, pa: u64) -> Option<u64> {
        let offset = pa.wrapping_sub(GIC_BASE);
        self.gic_version
            .regions(self.vcpus())
            .iter()
            .any(|&(start, size)| offset.wrapping_sub(start) < size)
            .then_some(offset)
    }

    /// Whether the GIC's CPU interface is in system registers.
    #[inline]
    pub fn has_gic_registers(&self) -> bool {
        self.gic_version == gic::Version::V3
    }

    /// Reads a GICv3 CPU interface register. `None` means it is undefined.
    pub fn read_gic_register(&self, vcpu: usize, k: u16) -> Option<u64> {
        let mut gic = self.gic.lock().unwrap();
        let value = gic.read_interface(vcpu, k)?;
        self.refresh_vcpu_irq(&gic, vcpu);
        Some(value)
    }

    /// Writes a GICv3 CPU interface register. `None` means it is undefined.
    pub fn write_gic_register(&self, vcpu: usize, k: u16, value: u64) -> Option<()> {
        let mut gic = self.gic.lock().unwrap();
        let affected = gic.write_interface(vcpu, k, value)?;
        self.refresh_irq_mask(&gic, affected);
        Some(())
    }

    /// Whether `pa` maps to a device on this board.
    pub fn decodes(&self, pa: u64) -> bool {
        self.gic_offset(pa).is_some()
            || pa.wrapping_sub(UART_BASE) < UART_SIZE
            || pa.wrapping_sub(RTC_BASE) < RTC_SIZE
            || self.virtio_slot(pa).is_some()
            || PciBus::decodes(pa)
            || pa.wrapping_sub(V2M_BASE) < v2m::SIZE
            || self.has_flash && pa < FLASH_BASE + FLASH_SIZE
    }

    /// Reads a device register on behalf of `vcpu`. `None` means nothing decodes the address.
    pub fn read(&self, vcpu: usize, pa: u64, size: usize) -> Option<u64> {
        if let Some(offset) = self.gic_offset(pa) {
            let mut gic = self.gic.lock().unwrap();
            let (value, affected) = gic.read(vcpu, offset, size);
            self.refresh_irq_mask(&gic, affected);
            Some(value)
        } else if pa.wrapping_sub(UART_BASE) < UART_SIZE {
            let mut uart = self.uart.lock().unwrap();
            let before = uart.dev.interrupt();
            let value = uart.dev.read(pa - UART_BASE);
            if uart.drain_input() {
                self.console_rx_pending.store(true, Ordering::Release);
            }
            let after = uart.dev.interrupt();
            if after != before {
                self.set_shared_irq(UART_SPI, after);
            }
            Some(value)
        } else if pa.wrapping_sub(RTC_BASE) < RTC_SIZE {
            let mut rtc = self.rtc.lock().unwrap();
            let before = rtc.interrupt();
            let value = rtc.read(pa - RTC_BASE, wall_seconds());
            let after = rtc.interrupt();
            if after != before {
                self.set_shared_irq(RTC_SPI, after);
            }
            Some(value)
        } else if let Some((slot, offset)) = self.virtio_slot(pa) {
            Some(self.virtio[slot].lock().unwrap().read(offset, size))
        } else if PciBus::decodes(pa) {
            Some(self.pci.read(pa, size, self))
        } else if pa.wrapping_sub(V2M_BASE) < v2m::SIZE {
            Some(v2m::read(pa - V2M_BASE) as u64)
        } else if self.has_flash && pa < FLASH_BASE + FLASH_SIZE {
            Some(self.read_flash(pa, size) as u64)
        } else {
            None
        }
    }

    /// Writes the low `size` bytes of `value`, at most 4.
    pub fn write(&self, vcpu: usize, pa: u64, size: usize, value: u64) -> Option<()> {
        // A narrow store passes its whole register.
        let value = value & u64::from(u32::MAX >> (32 - 8 * size.clamp(1, 4)));
        if let Some(offset) = self.gic_offset(pa) {
            let mut gic = self.gic.lock().unwrap();
            let mask = gic.write(vcpu, offset, size, value);
            self.refresh_irq_mask(&gic, mask);
        } else if pa.wrapping_sub(UART_BASE) < UART_SIZE {
            let mut uart = self.uart.lock().unwrap();
            let before = uart.dev.interrupt();
            uart.dev.write(pa - UART_BASE, value);
            if !uart.dev.output().is_empty() {
                self.uart_dirty.store(true, Ordering::Release);
            }
            let after = uart.dev.interrupt();
            if after != before {
                self.set_shared_irq(UART_SPI, after);
            }
        } else if pa.wrapping_sub(RTC_BASE) < RTC_SIZE {
            let mut rtc = self.rtc.lock().unwrap();
            let before = rtc.interrupt();
            rtc.write(pa - RTC_BASE, value, wall_seconds());
            self.rtc_armed.store(rtc.is_armed(), Ordering::Release);
            let after = rtc.interrupt();
            if after != before {
                self.set_shared_irq(RTC_SPI, after);
            }
        } else if let Some((slot, offset)) = self.virtio_slot(pa) {
            let mut dev = self.virtio[slot].lock().unwrap();
            let before = dev.interrupt();
            dev.write(offset, value, &self.ram);
            let after = dev.interrupt();
            if after != before {
                self.set_shared_irq(VIRTIO_SPI + slot, after);
            }
        } else if PciBus::decodes(pa) {
            self.pci.write(pa, size, value, &self.ram, self);
        } else if pa.wrapping_sub(V2M_BASE) < v2m::SIZE {
            if let Some(spi) = v2m::write(pa - V2M_BASE, value as u32) {
                self.signal_shared_irq(spi);
            }
        } else if self.has_flash && pa < FLASH_BASE + FLASH_SIZE {
            // ROM ignores writes.
            if let Some(offset) = pa.checked_sub(FLASH_BASE)
                && let Some(flash) = self.flash.lock().unwrap().as_mut()
            {
                flash.write(offset, size, value as u32);
            }
        } else {
            return None;
        }
        Some(())
    }

    /// Moves console data and refreshes device interrupt lines when dirty.
    /// Acquires zero mutexes and performs zero atomic writes on the steady-state hot path.
    pub fn poll(&self) {
        let uart_dirty = self.uart_dirty.load(Ordering::Relaxed)
            && self.uart_dirty.swap(false, Ordering::AcqRel);
        let rx_dirty = self.console_rx_pending.load(Ordering::Relaxed)
            && self.console_rx_pending.swap(false, Ordering::AcqRel);
        if uart_dirty | rx_dirty {
            let uart = &mut *self.uart.lock().unwrap();
            if !uart.dev.output().is_empty() {
                let _ = uart.output.write_all(uart.dev.output());
                let _ = uart.output.flush();
                uart.dev.clear_output();
            }
            if uart.drain_input() {
                self.console_rx_pending.store(true, Ordering::Release);
            }
            self.set_shared_irq(UART_SPI, uart.dev.interrupt());
        }
        if self.rtc_armed.load(Ordering::Acquire) {
            let mut rtc = self.rtc.lock().unwrap();
            rtc.poll(wall_seconds());
            if !rtc.is_armed() {
                self.rtc_armed.store(false, Ordering::Release);
            }
            self.set_shared_irq(RTC_SPI, rtc.interrupt());
        }
    }

    /// Blocks until a device may need service, another vCPU wakes this one,
    /// or `timeout` passes.
    pub fn wait(&self, timeout: Option<Duration>) {
        if self.is_stopped() {
            return;
        }
        // Without a deadline, wake periodically: a closed console never
        // unparks this thread.
        let limit = Duration::from_millis(100);
        std::thread::park_timeout(timeout.map_or(limit, |t| t.min(limit)));
    }
}

impl Drop for Board {
    fn drop(&mut self) {
        self.stop_io_workers();
    }
}

impl pci::Host for Board {
    /// A message is a memory write. The GICv2m frame turns it into an
    /// interrupt, and anywhere else it is ordinary DMA.
    fn message(&self, address: u64, data: u32) {
        if let Some(offset) = address.checked_sub(V2M_BASE).filter(|&at| at < v2m::SIZE) {
            if let Some(spi) = v2m::write(offset, data) {
                self.signal_shared_irq(spi);
            }
        } else {
            // A write that misses RAM reaches nothing.
            let _ = self.ram.write_bytes(address, &data.to_le_bytes());
        }
    }

    fn line(&self, pin: usize, level: bool) {
        self.set_shared_irq(pci::INTX_SPI + pin, level);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex, mpsc};

    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl Write for Capture {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn ram() -> Arc<Ram> {
        Arc::new(Ram::new(RAM_BASE, 4096).unwrap())
    }

    #[test]
    fn console_round_trip_and_interrupt() {
        let (tx, rx) = mpsc::channel();
        let board = Board::new(ram(), 1, None);
        board.attach_console(Some(rx), Arc::new(AtomicBool::new(false)));
        let captured = Arc::new(Mutex::new(Vec::new()));
        board.set_output(Box::new(Capture(captured.clone())));
        board.write(0, UART_BASE, 1, b'x' as u64).unwrap();
        board.write(0, UART_BASE + 0x38, 4, 1 << 4).unwrap();
        tx.send(b'y').unwrap();
        board.notify_console();
        // Enable the distributor, the interface and the UART interrupt.
        board.write(0, GIC_BASE, 4, 1).unwrap();
        board.write(0, GIC_BASE + 0x1_0000, 4, 1).unwrap();
        board.write(0, GIC_BASE + 0x1_0004, 4, 0xff).unwrap();
        board.write(0, GIC_BASE + 0x104, 4, 2).unwrap();
        assert!(!board.irq_pending(0));
        board.poll();
        assert_eq!(*captured.lock().unwrap(), b"x");
        assert!(board.irq_pending(0));
        assert_eq!(board.read(0, UART_BASE, 1), Some(b'y' as u64));
        // Reading the last RX byte drops the UART interrupt line immediately.
        assert!(!board.irq_pending(0));
        drop(tx);
        board.notify_console();
        board.poll();
        assert!(board.uart.lock().unwrap().input.is_none());
    }

    #[test]
    fn real_time_clock_reads_host_time() {
        let board = Board::new(ram(), 1, None);
        let before = wall_seconds();
        let guest = board.read(0, RTC_BASE, 4).unwrap();
        assert!((before..=before + 2).contains(&guest));
        // An alarm in the past raises the RTC interrupt immediately on write.
        board.write(0, RTC_BASE + 0x10, 4, 1).unwrap();
        board.write(0, RTC_BASE + 4, 4, guest - 1).unwrap();
        board.write(0, GIC_BASE, 4, 1).unwrap();
        board.write(0, GIC_BASE + 0x1_0000, 4, 1).unwrap();
        board.write(0, GIC_BASE + 0x1_0004, 4, 0xff).unwrap();
        board.write(0, GIC_BASE + 0x104, 4, 1 << RTC_SPI).unwrap();
        assert!(board.irq_pending(0));
    }

    #[test]
    fn wide_and_odd_device_accesses_are_safe() {
        use crate::cpu::tests::machine;
        let (mut cpu, board) = machine();
        // 16-byte loads of GICD_ITARGETSR and of the UART identification,
        // then one that straddles a page and reaches the device in pieces.
        cpu.load(&board, GIC_BASE + 0x820, 16, false).unwrap();
        cpu.load(&board, UART_BASE + 0xfe0, 16, false).unwrap();
        cpu.load(&board, GIC_BASE + 0xffb, 16, false).unwrap();
        // A 16-byte store reaches the device as two 8-byte writes.
        let priorities = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
        cpu.store(&board, GIC_BASE + 0x420, 16, priorities, false)
            .unwrap();
        assert_eq!(
            cpu.load(&board, GIC_BASE + 0x420, 16, false).unwrap(),
            priorities
        );
    }

    #[test]
    fn device_registers_are_accessed_at_their_own_width() {
        use crate::cpu::tests::machine;
        let (mut cpu, board) = machine();
        // One 8-byte store, as `stp w0, w1` makes, spans GICC_CTLR and
        // GICC_PMR: both registers must be written.
        let cpu_interface = GIC_BASE + 0x1_0000;
        cpu.store(&board, cpu_interface, 8, 0xf0_0000_0001, false)
            .unwrap();
        assert_eq!(cpu.load(&board, cpu_interface, 4, false).unwrap(), 1);
        assert_eq!(cpu.load(&board, cpu_interface + 4, 4, false).unwrap(), 0xf0);
        assert_eq!(
            cpu.load(&board, cpu_interface, 8, false).unwrap(),
            0xf0_0000_0001
        );
        // A byte load returns a byte, whatever the register holds.
        cpu.store(&board, GIC_BASE + 0x104, 4, 0xffff_ffff, false)
            .unwrap();
        assert_eq!(cpu.load(&board, GIC_BASE + 0x104, 1, false).unwrap(), 0xff);
        assert_eq!(
            cpu.load(&board, GIC_BASE + 0x104, 2, false).unwrap(),
            0xffff
        );
    }

    #[test]
    fn unmapped_addresses_decode_to_nothing() {
        let board = Board::new(ram(), 1, None);
        assert_eq!(board.read(0, 0x1000, 4), None);
        assert_eq!(board.write(0, UART_BASE + UART_SIZE, 4, 0), None);
        assert!(board.read(0, GIC_BASE + 0x1_fffc, 4).is_some());
        assert_eq!(board.read(0, GIC_BASE + 0x2_1000, 4), None);
    }

    #[test]
    fn a_narrow_write_ignores_the_upper_register_bits() {
        const FUNCTION: u64 = pci::ECAM_BASE + (1 << 15);
        const BAR: u64 = pci::MEMORY_BASE;
        let mut devices = Devices::default();
        devices.pci.push((1, VirtioDev::Rng(Default::default())));
        let board = Board::with_devices(ram(), gic::Version::V2, 1, devices);
        board.write(0, FUNCTION + 0x10, 4, BAR).unwrap();
        board.write(0, FUNCTION + 4, 2, 0xabcd_0002).unwrap();

        // The calling convention lets a u8 or u16 have anything above it.
        let (status, queue, queue_size) = (BAR + 0x14, BAR + 0x16, BAR + 0x18);
        board.write(0, queue, 2, 0xabcd_0000).unwrap();
        assert_eq!(board.read(0, queue_size, 2), Some(64));
        board.write(0, status, 1, 3).unwrap();
        board.write(0, status, 1, 0x100).unwrap();
        assert_eq!(board.read(0, status, 1), Some(0));
    }

    #[test]
    fn message_writes_raise_interrupts() {
        const MESSAGE: u64 = V2M_BASE + 0x40;
        for version in [gic::Version::V2, gic::Version::V3] {
            let board = Board::with_devices(ram(), version, 1, Devices::default());
            let pending = || board.read(0, GIC_BASE + 0x208, 4).unwrap();
            board.write(0, MESSAGE, 4, 81).unwrap();
            assert_eq!(pending(), 1 << 17);
            // Devices take the same path. Out-of-range IDs do nothing.
            pci::Host::message(&board, MESSAGE, 82);
            pci::Host::message(&board, MESSAGE, 1);
            assert_eq!(pending(), 3 << 17);
            // Elsewhere a message is a plain memory write.
            pci::Host::message(&board, RAM_BASE + 64, 0x1234);
            assert_eq!(board.ram.read_u16(RAM_BASE + 64), Some(0x1234));
        }
    }

    #[test]
    fn clock_advances() {
        let board = Board::new(ram(), 1, None);
        let first = board.clock.now();
        std::thread::sleep(Duration::from_millis(2));
        assert!(board.clock.now() - first >= crate::cpu::TIMER_HZ / 1000);
    }

    #[test]
    fn cross_vcpu_sgi_wakes_sleeping_vcpu_thread() {
        let board = Arc::new(Board::new(ram(), 2, None));
        board.write(0, GIC_BASE, 4, 1).unwrap();
        board.write(1, GIC_BASE + 0x1_0000, 4, 1).unwrap();
        board.write(1, GIC_BASE + 0x1_0004, 4, 0xff).unwrap();

        let ready = Arc::new(AtomicBool::new(false));
        let b1 = Arc::clone(&board);
        let r1 = Arc::clone(&ready);
        let handle = std::thread::spawn(move || {
            b1.register_vcpu(1);
            r1.store(true, Ordering::Release);
            loop {
                b1.set_sleeping(1, true);
                if b1.irq_pending(1) {
                    b1.set_sleeping(1, false);
                    break;
                }
                b1.wait(Some(Duration::from_secs(5)));
                b1.set_sleeping(1, false);
            }
            b1.read(1, GIC_BASE + 0x1_000c, 4)
        });

        while !ready.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(5));
        // CPU 0 sends SGI 4 to CPU 1, which must wake it immediately.
        board.write(0, GIC_BASE + 0xf00, 4, (1 << 24) | 4).unwrap();
        assert_eq!(handle.join().unwrap(), Some(4));
        assert!(!board.irq_pending(1));
    }

    #[test]
    fn gicc_iar_spi_ack_clears_sibling_vcpu_irq_pending() {
        let board = Board::new(ram(), 2, None);
        board.write(0, GIC_BASE, 4, 1).unwrap();
        for cpu in 0..2 {
            board.write(cpu, GIC_BASE + 0x1_0000, 4, 1).unwrap();
            board.write(cpu, GIC_BASE + 0x1_0004, 4, 0xff).unwrap();
        }
        // Enable SPI 1 (IRQ 33) targeting both vCPU 0 and vCPU 1, and pend it.
        board.write(0, GIC_BASE + 0x104, 4, 1 << 1).unwrap();
        board.write(0, GIC_BASE + 0x800 + 33, 1, 0b11).unwrap();
        board.write(0, GIC_BASE + 0x204, 4, 1 << 1).unwrap();
        assert!(board.irq_pending(0));
        assert!(board.irq_pending(1));

        // vCPU 0 acknowledges IRQ 33: vCPU 1's cached irq_pending hint must clear immediately.
        assert_eq!(board.read(0, GIC_BASE + 0x1_000c, 4), Some(33));
        assert!(!board.irq_pending(0));
        assert!(!board.irq_pending(1));
    }

    #[test]
    fn lockfree_tlb_log_roundtrips_and_handles_concurrent_wrap() {
        let board = Arc::new(Board::new(ram(), 4, None));
        let expected = [
            TlbOp::All,
            TlbOp::Asid(0x1234),
            TlbOp::Page {
                va: 0x0000_ffff_1234_5000,
                asid: None,
            },
            TlbOp::Page {
                va: 0x0000_0000_0040_1000,
                asid: Some(0xabcd),
            },
            TlbOp::CodeSync,
            TlbOp::EvictWritePfn(42),
        ];
        for op in expected {
            board.broadcast_tlbi(op);
        }
        let mut buf = [TlbOp::All; TLB_LOG];
        let (latest, count) = board.collect_tlbi(0, &mut buf);
        assert_eq!(latest, expected.len() as u64);
        assert_eq!(count, Some(expected.len()));
        assert!(matches!(buf[0], TlbOp::All));
        assert!(matches!(buf[1], TlbOp::Asid(0x1234)));
        assert!(matches!(
            buf[2],
            TlbOp::Page {
                va: 0x0000_ffff_1234_5000,
                asid: None
            }
        ));
        assert!(matches!(
            buf[3],
            TlbOp::Page {
                va: 0x0000_0000_0040_1000,
                asid: Some(0xabcd)
            }
        ));
        assert!(matches!(buf[4], TlbOp::CodeSync));
        assert!(matches!(buf[5], TlbOp::EvictWritePfn(42)));

        // Hammer the lock-free ring across multiple full wraps with 4 writers + 2 readers.
        let done = Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..4usize)
            .map(|id| {
                let b = Arc::clone(&board);
                std::thread::spawn(move || {
                    for i in 0..400u64 {
                        let va = ((id as u64 + 1) << 20) | ((i & 0xff) << 12);
                        b.broadcast_tlbi(TlbOp::Page {
                            va,
                            asid: Some((id as u16) + 1),
                        });
                    }
                })
            })
            .collect();
        let readers: Vec<_> = (0..2)
            .map(|_| {
                let b = Arc::clone(&board);
                let d = Arc::clone(&done);
                std::thread::spawn(move || {
                    let mut out = [TlbOp::All; TLB_LOG];
                    let mut since = latest;
                    while !d.load(Ordering::Acquire) || b.tlb_epoch() != since {
                        let (cur, cnt) = b.collect_tlbi(since, &mut out);
                        assert!(cur >= since);
                        if let Some(n) = cnt {
                            for op in &out[..n] {
                                match *op {
                                    TlbOp::Page { va, asid: Some(a) } => {
                                        assert!((1..=4).contains(&a));
                                        assert_eq!(va >> 20, a as u64);
                                    }
                                    other => panic!("unexpected torn TlbOp: {other:?}"),
                                }
                            }
                        }
                        since = cur;
                    }
                    since
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        done.store(true, Ordering::Release);
        let final_epoch = latest + 4 * 400;
        assert_eq!(board.tlb_epoch(), final_epoch);
        for r in readers {
            assert_eq!(r.join().unwrap(), final_epoch);
        }
    }

    #[test]
    fn asid_filtered_tlbi_ack_respects_active_asid_and_low_global() {
        let board = Board::new(ram(), 3, None);
        board.register_vcpu(0);
        board.register_vcpu(1);
        board.register_vcpu(2);
        board.set_active_asid(1, 7);
        board.set_active_asid(2, 9);

        let ep = board.broadcast_tlbi(TlbOp::Page {
            va: 0x1000,
            asid: Some(7),
        });
        // Sibling 1 matches ASID 7, so sender 0 must wait for it.
        assert!(!board.all_vcpus_acked_for(0, ep, Some(7)));
        // Sibling 1 acks; sibling 2 is on ASID 9 without low_has_global -> complete!
        board.ack_tlbi(1, ep);
        assert!(board.all_vcpus_acked_for(0, ep, Some(7)));
        // Unfiltered shootdown still waits for sibling 2.
        assert!(!board.all_vcpus_acked_for(0, ep, None));
        // If sibling 2 has a global low-half mapping, ASID-filtered shootdown must also wait.
        board.set_low_has_global(2, true);
        assert!(!board.all_vcpus_acked_for(0, ep, Some(7)));
        board.ack_tlbi(2, ep);
        assert!(board.all_vcpus_acked_for(0, ep, Some(7)));
        assert!(board.all_vcpus_acked_for(0, ep, None));
    }

    #[test]
    fn stop_io_workers_waits_for_worker_in_irq_sink_and_flushes_qcow2() {
        use crate::dev::qcow2::Qcow2Disk;
        use crate::dev::virtio::{DESC_NEXT, DESC_WRITE};
        use std::sync::Barrier;

        let dir = std::env::temp_dir().join(format!("a64box-board-stop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("disk.qcow2");
        assert!(
            std::process::Command::new("qemu-img")
                .args(["create", "-f", "qcow2", img.to_str().unwrap(), "1M"])
                .status()
                .unwrap()
                .success()
        );

        let ram = Arc::new(Ram::new(RAM_BASE, 1 << 20).unwrap());
        let qcow = Qcow2Disk::open(&img, false).unwrap();
        let blk = VirtioBlock::from_backend_with_queues(Box::new(qcow), false, 1, 1);
        let board = Arc::new(Board::new(Arc::clone(&ram), 1, Some(blk)));

        // Register a block worker whose interrupt sink holds an upgraded Arc<Board>
        // across a barrier, simulating teardown racing with IRQ delivery.
        let in_sink = Arc::new(Barrier::new(2));
        let release_sink = Arc::new(Barrier::new(2));
        {
            let weak_board = Arc::downgrade(&board);
            let in_sink_cb = Arc::clone(&in_sink);
            let release_cb = Arc::clone(&release_sink);
            board.start_worker(
                &board.virtio[0],
                Arc::new(move |interrupts| {
                    if let Some(held_board) = weak_board.upgrade() {
                        in_sink_cb.wait();
                        release_cb.wait();
                        held_board.set_shared_irq(VIRTIO_SPI, interrupts.line());
                    }
                }),
            );
        }

        // Bring up queue 0 and submit one un-flushed write (leaves dirty QCOW2 metadata).
        const DESC: u64 = RAM_BASE + 0x1000;
        const AVAIL: u64 = RAM_BASE + 0x2000;
        const USED: u64 = RAM_BASE + 0x3000;
        const HDR: u64 = RAM_BASE + 0x4000;
        const DATA: u64 = RAM_BASE + 0x5000;
        const STAT: u64 = RAM_BASE + 0x6000;
        let write_mmio = |off: u64, val: u64| {
            board.write(0, VIRTIO_BASE + off, 4, val).unwrap();
        };
        write_mmio(0x70, 1 | 2);
        write_mmio(0x24, 1);
        write_mmio(0x20, 1);
        write_mmio(0x70, 1 | 2 | 8);
        write_mmio(0x38, 8);
        for (off, addr) in [(0x80, DESC), (0x90, AVAIL), (0xa0, USED)] {
            write_mmio(off, addr & 0xffff_ffff);
            write_mmio(off + 4, addr >> 32);
        }
        write_mmio(0x44, 1);
        write_mmio(0x70, 15);

        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(&1u32.to_le_bytes()); // REQUEST_OUT
        ram.write_bytes(HDR, &hdr).unwrap();
        let pat = [0x5au8; 512];
        ram.write_bytes(DATA, &pat).unwrap();
        ram.write_bytes(STAT, &[0xff]).unwrap();
        let write_desc = |idx: u64, addr: u64, len: u32, flags: u16, next: u16| {
            let mut e = [0u8; 16];
            e[..8].copy_from_slice(&addr.to_le_bytes());
            e[8..12].copy_from_slice(&len.to_le_bytes());
            e[12..14].copy_from_slice(&flags.to_le_bytes());
            e[14..].copy_from_slice(&next.to_le_bytes());
            ram.write_bytes(DESC + 16 * idx, &e).unwrap();
        };
        write_desc(0, HDR, 16, DESC_NEXT, 1);
        write_desc(1, DATA, 512, DESC_NEXT, 2);
        write_desc(2, STAT, 1, DESC_WRITE, 0);
        ram.write_bytes(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        write_mmio(0x50, 0);

        // Wait until the worker is paused inside `irq_cb` holding `Arc<Board>`.
        in_sink.wait();

        let done = Arc::new(AtomicBool::new(false));
        let done_flag = Arc::clone(&done);
        let teardown = std::thread::spawn(move || {
            board.stop_io_workers();
            drop(board);
            done_flag.store(true, Ordering::Release);
        });

        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !done.load(Ordering::Acquire),
            "teardown returned before worker exited irq_cb"
        );
        release_sink.wait();
        teardown.join().unwrap();

        let chk = std::process::Command::new("qemu-img")
            .args(["check", img.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            chk.status.success(),
            "qemu-img check failed: {}",
            String::from_utf8_lossy(&chk.stdout)
        );
        let flat = dir.join("flat.raw");
        assert!(
            std::process::Command::new("qemu-img")
                .args([
                    "convert",
                    "-f",
                    "qcow2",
                    "-O",
                    "raw",
                    img.to_str().unwrap(),
                    flat.to_str().unwrap(),
                ])
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(&std::fs::read(&flat).unwrap()[..512], &pat);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
