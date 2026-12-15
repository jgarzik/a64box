//! The virt board: guest RAM, the device memory map and interrupt wiring.
//!
//! The layout follows QEMU's `virt` machine so its device trees and guest
//! kernels apply unchanged.
//!
//! [`Board`] is `Send + Sync` and shared across vCPU threads as `Arc<Board>`:
//! guest RAM, wall clock, per-vCPU IRQ-pending indicators, and shutdown state
//! are lock-free, while each MMIO device has its own mutex. Lock order is
//! strictly acyclic (`device -> gic -> wake.thread`) so device state updates
//! and GIC SPI line updates execute atomically without races or deadlocks.

use crate::console::Console;
use crate::cpu::Stop;
use crate::cpu::jit::JitCache;
use crate::dev::{
    VirtioDev,
    gic::Gic,
    pl011::Pl011,
    pl031::Pl031,
    virtio::{DeviceWorker, VirtioBlock},
    virtio_net::VirtioNet,
};
use crate::ram::Ram;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const RAM_BASE: u64 = 0x4000_0000;
pub const GIC_BASE: u64 = 0x0800_0000;
pub const GIC_SIZE: u64 = 0x2_0000;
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
/// Maximum VirtIO-MMIO devices attached to the virt board (`0x0a00_0000..0x0a00_1000`).
pub const MAX_VIRTIO: usize = 8;

/// The generic timer's counter, driven by the host monotonic clock.
pub struct Clock {
    start: Instant,
}

impl Clock {
    /// Counter ticks at [`crate::cpu::TIMER_HZ`] since power-on.
    #[inline]
    pub fn now(&self) -> u64 {
        const { assert!(1_000_000_000 % crate::cpu::TIMER_HZ == 0) };
        const NS_PER_TICK: u128 = 1_000_000_000 / crate::cpu::TIMER_HZ as u128;
        (self.start.elapsed().as_nanos() / NS_PER_TICK) as u64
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

const TLB_LOG: usize = 64;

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

/// Cache-line-isolated per-vCPU IRQ hint, shootdown ack, PSCI power state
/// and `WFI` wake handle.
#[repr(align(64))]
struct VcpuWake {
    irq_pending: AtomicBool,
    online: AtomicBool,
    sleeping: AtomicBool,
    tlb_seen: AtomicU64,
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
            tlb_seen: AtomicU64::new(0),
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
    uart: Mutex<UartState>,
    rtc: Mutex<Pl031>,
    virtio: Box<[Arc<Mutex<VirtioDev>>]>,
    device_workers: Mutex<Vec<DeviceWorker>>,
    /// Lock-free hints avoiding device mutexes on every `poll()` tick.
    uart_dirty: AtomicBool,
    console_rx_pending: AtomicBool,
    rtc_armed: AtomicBool,
    /// Per-vCPU IRQ-pending flags and thread handles for lock-free polls and wakes.
    wakes: Box<[VcpuWake]>,
    /// Monotonic counter and bounded ring of inner-shareable TLB/IC broadcasts.
    pub(crate) tlb_epoch: AtomicU64,
    /// Highest `Ram::code_epoch()` already propagated across all vCPUs via `CodeSync`.
    synced_code_epoch: AtomicU64,
    tlb_log: Mutex<[TlbOp; TLB_LOG]>,
    quit: OnceLock<Arc<AtomicBool>>,
    stopped: AtomicBool,
    stop_reason: Mutex<Option<Stop>>,
}

impl Board {
    #[cfg(test)]
    pub fn new(ram: Arc<Ram>, vcpus: usize, disk: Option<VirtioBlock>) -> Self {
        let devices = disk.into_iter().map(VirtioDev::Block).collect();
        Self::with_devices(ram, vcpus, devices)
    }

    pub fn with_devices(ram: Arc<Ram>, vcpus: usize, devices: Vec<VirtioDev>) -> Self {
        assert!((1..=8).contains(&vcpus), "GICv2 supports 1..=8 vCPUs");
        assert!(
            devices.len() <= MAX_VIRTIO,
            "virtio device count exceeds MAX_VIRTIO ({MAX_VIRTIO})"
        );
        let jit =
            JitCache::new(Arc::clone(&ram), vcpus).expect("failed to allocate W^X JIT code cache");
        let virtio = devices
            .into_iter()
            .map(|dev| Arc::new(Mutex::new(dev)))
            .collect();
        let synced_code_epoch = AtomicU64::new(ram.code_epoch());
        Self {
            ram,
            clock: Clock {
                start: Instant::now(),
            },
            jit,
            gic: Mutex::new(Gic::new(vcpus)),
            uart: Mutex::new(UartState {
                dev: Pl011::default(),
                input: None,
                output: Box::new(std::io::stdout()),
            }),
            rtc: Mutex::new(Pl031::default()),
            virtio,
            device_workers: Mutex::new(Vec::new()),
            uart_dirty: AtomicBool::new(false),
            console_rx_pending: AtomicBool::new(false),
            rtc_armed: AtomicBool::new(false),
            wakes: (0..vcpus).map(|id| VcpuWake::new(id == 0)).collect(),
            tlb_epoch: AtomicU64::new(0),
            synced_code_epoch,
            tlb_log: Mutex::new([TlbOp::All; TLB_LOG]),
            quit: OnceLock::new(),
            stopped: AtomicBool::new(false),
            stop_reason: Mutex::new(None),
        }
    }

    /// Starts asynchronous host I/O worker threads for VirtIO devices that
    /// benefit from off-CPU I/O (such as `io_uring`-backed `VirtioBlock` and `VirtioNet`).
    pub fn start_io_workers(self: &Arc<Self>) {
        let mut workers = self.device_workers.lock().unwrap();
        for (slot_idx, dev_arc) in self.virtio.iter().enumerate() {
            let kind = match &*dev_arc.lock().unwrap() {
                VirtioDev::Block(_) => 1,
                VirtioDev::Net(_) => 2,
                VirtioDev::Rng(_) => 0,
            };
            if kind == 0 {
                continue;
            }
            let weak_board = Arc::downgrade(self);
            let spi = VIRTIO_SPI + slot_idx;
            let irq_cb = Arc::new(move |level: bool| {
                if let Some(board) = weak_board.upgrade() {
                    board.set_shared_irq(spi, level);
                }
            });
            let worker = if kind == 1 {
                VirtioBlock::start_worker(Arc::clone(dev_arc), Arc::clone(&self.ram), irq_cb)
            } else {
                VirtioNet::start_worker(Arc::clone(dev_arc), Arc::clone(&self.ram), irq_cb)
            };
            if let Some(w) = worker {
                workers.push(w);
            }
        }
    }

    /// Attaches the host console input channel and cooperative quit flag.
    pub fn attach_console(&self, console: Console) {
        let _ = self.quit.set(console.quit);
        self.uart.lock().unwrap().input = Some(console.input);
        self.console_rx_pending.store(true, Ordering::Release);
    }

    /// Detaches the host console so it can be re-attached after a PSCI reset.
    pub fn detach_console(&self) -> Option<Console> {
        let input = self.uart.lock().unwrap().input.take()?;
        let quit = self.quit.get().cloned()?;
        Some(Console { input, quit })
    }

    #[inline]
    pub fn vcpus(&self) -> usize {
        self.wakes.len()
    }

    /// Registers the calling thread as the wake target for `vcpu` and marks it online.
    pub fn register_vcpu(&self, vcpu: usize) -> u64 {
        let epoch = self.tlb_epoch.load(Ordering::Acquire);
        if let Some(wake) = self.wakes.get(vcpu) {
            *wake.thread.lock().unwrap() = Some(std::thread::current());
            wake.tlb_seen.store(epoch, Ordering::Release);
            wake.sleeping.store(false, Ordering::Release);
            wake.online.store(true, Ordering::Release);
            self.jit.ack_reclaim(vcpu, self.jit.reclaim_epoch());
            self.jit.set_vcpu_active(vcpu, true);
        }
        epoch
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
        self.tlb_epoch.load(Ordering::Acquire)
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

    /// Records an inner-shareable TLB/IC maintenance operation and returns its epoch.
    pub fn broadcast_tlbi(&self, op: TlbOp) -> u64 {
        let mut log = self.tlb_log.lock().unwrap();
        let next = self.tlb_epoch.load(Ordering::Relaxed) + 1;
        log[((next - 1) as usize) & (TLB_LOG - 1)] = op;
        self.tlb_epoch.store(next, Ordering::Release);
        next
    }

    /// Copies shootdown operations after `since` into `out`. Returns `(latest, None)`
    /// if more than `TLB_LOG` operations occurred, telling the caller to flush all.
    pub fn collect_tlbi(&self, since: u64, out: &mut [TlbOp; TLB_LOG]) -> (u64, Option<usize>) {
        let log = self.tlb_log.lock().unwrap();
        let latest = self.tlb_epoch.load(Ordering::Acquire);
        let count = latest.saturating_sub(since) as usize;
        if count == 0 {
            return (latest, Some(0));
        }
        if count > TLB_LOG {
            return (latest, None);
        }
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            *dst = log[((since as usize) + i) & (TLB_LOG - 1)];
        }
        (latest, Some(count))
    }

    /// Returns true once every other online, non-sleeping vCPU has observed `target`.
    pub fn all_vcpus_acked(&self, sender: usize, target: u64) -> bool {
        if self.wakes.len() <= 1 || self.is_stopped() {
            return true;
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        for (i, wake) in self.wakes.iter().enumerate() {
            if i == sender {
                continue;
            }
            if wake.online.load(Ordering::Acquire)
                && !wake.sleeping.load(Ordering::Acquire)
                && wake.tlb_seen.load(Ordering::Acquire) < target
            {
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
        let prev = wake.irq_pending.swap(pending, Ordering::AcqRel);
        if pending && !prev {
            wake.unpark();
        }
    }

    fn refresh_all_irqs(&self, gic: &Gic) {
        for vcpu in 0..self.wakes.len() {
            self.refresh_vcpu_irq(gic, vcpu);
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
        gic.set_shared(spi, level);
        self.refresh_all_irqs(&gic);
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

    /// Whether `pa` maps to a device on this board.
    pub fn decodes(&self, pa: u64) -> bool {
        pa.wrapping_sub(GIC_BASE) < GIC_SIZE
            || pa.wrapping_sub(UART_BASE) < UART_SIZE
            || pa.wrapping_sub(RTC_BASE) < RTC_SIZE
            || self.virtio_slot(pa).is_some()
    }

    /// Reads a device register on behalf of `vcpu`. `None` means nothing decodes the address.
    pub fn read(&self, vcpu: usize, pa: u64, size: usize) -> Option<u64> {
        if pa.wrapping_sub(GIC_BASE) < GIC_SIZE {
            let mut gic = self.gic.lock().unwrap();
            let offset = pa - GIC_BASE;
            let value = gic.read(vcpu, offset, size);
            // Acknowledging an SPI via GICC_IAR marks it active globally, so refresh
            // all vCPUs' IRQ hints to avoid leaving sibling targets with stale pending state.
            if offset == 0x1_000c && (32..1023).contains(&value) {
                self.refresh_all_irqs(&gic);
            } else {
                self.refresh_vcpu_irq(&gic, vcpu);
            }
            Some(value)
        } else if pa.wrapping_sub(UART_BASE) < UART_SIZE {
            let mut uart = self.uart.lock().unwrap();
            let value = uart.dev.read(pa - UART_BASE);
            if uart.drain_input() {
                self.console_rx_pending.store(true, Ordering::Release);
            }
            self.set_shared_irq(UART_SPI, uart.dev.interrupt());
            Some(value)
        } else if pa.wrapping_sub(RTC_BASE) < RTC_SIZE {
            let mut rtc = self.rtc.lock().unwrap();
            let value = rtc.read(pa - RTC_BASE, wall_seconds());
            self.set_shared_irq(RTC_SPI, rtc.interrupt());
            Some(value)
        } else if let Some((slot, offset)) = self.virtio_slot(pa) {
            Some(self.virtio[slot].lock().unwrap().read(offset, size))
        } else {
            None
        }
    }

    pub fn write(&self, vcpu: usize, pa: u64, size: usize, value: u64) -> Option<()> {
        if pa.wrapping_sub(GIC_BASE) < GIC_SIZE {
            let mut gic = self.gic.lock().unwrap();
            gic.write(vcpu, pa - GIC_BASE, size, value);
            self.refresh_all_irqs(&gic);
        } else if pa.wrapping_sub(UART_BASE) < UART_SIZE {
            let mut uart = self.uart.lock().unwrap();
            uart.dev.write(pa - UART_BASE, value);
            if !uart.dev.output().is_empty() {
                self.uart_dirty.store(true, Ordering::Release);
            }
            self.set_shared_irq(UART_SPI, uart.dev.interrupt());
        } else if pa.wrapping_sub(RTC_BASE) < RTC_SIZE {
            let mut rtc = self.rtc.lock().unwrap();
            rtc.write(pa - RTC_BASE, value, wall_seconds());
            self.rtc_armed.store(rtc.is_armed(), Ordering::Release);
            self.set_shared_irq(RTC_SPI, rtc.interrupt());
        } else if let Some((slot, offset)) = self.virtio_slot(pa) {
            let mut dev = self.virtio[slot].lock().unwrap();
            dev.write(offset, value, &self.ram);
            self.set_shared_irq(VIRTIO_SPI + slot, dev.interrupt());
        } else {
            return None;
        }
        Some(())
    }

    /// Moves console data and refreshes device interrupt lines when dirty.
    /// Acquires zero mutexes on the steady-state hot path.
    pub fn poll(&self) {
        if self.uart_dirty.swap(false, Ordering::AcqRel)
            | self.console_rx_pending.swap(false, Ordering::AcqRel)
        {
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
        let console = Console {
            input: rx,
            quit: Arc::new(AtomicBool::new(false)),
        };
        let board = Board::new(ram(), 1, None);
        board.attach_console(console);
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
        assert!(board.read(0, GIC_BASE + GIC_SIZE - 4, 4).is_some());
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
            while !b1.irq_pending(1) {
                b1.wait(Some(Duration::from_secs(5)));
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
}
