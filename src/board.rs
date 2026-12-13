//! The virt board: guest RAM, the device memory map and interrupt wiring.
//!
//! The layout follows QEMU's `virt` machine so its device trees and guest
//! kernels apply unchanged.

use crate::console::Console;
use crate::dev::{gic::Gic, pl011::Pl011, pl031::Pl031, virtio::VirtioBlock};
use crate::ram::Ram;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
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

pub struct Board {
    pub ram: Arc<Ram>,
    pub clock: Clock,
    pub gic: Gic,
    pub uart: Pl011,
    pub rtc: Pl031,
    pub disk: Option<VirtioBlock>,
    /// Console input, sent by a reader thread that unparks this thread.
    input: Option<Receiver<u8>>,
    quit: Option<Arc<AtomicBool>>,
    output: Box<dyn Write>,
}

impl Board {
    pub fn new(ram: Arc<Ram>, console: Option<Console>) -> std::io::Result<Self> {
        let (input, quit) = match console {
            Some(c) => (Some(c.input), Some(c.quit)),
            None => (None, None),
        };
        Ok(Self {
            ram,
            clock: Clock {
                start: Instant::now(),
            },
            gic: Gic::new(1),
            uart: Pl011::default(),
            rtc: Pl031::default(),
            disk: None,
            input,
            quit,
            output: Box::new(std::io::stdout()),
        })
    }

    /// Whether the user requested an exit via the console escape sequence.
    #[inline]
    pub fn quit_requested(&self) -> bool {
        self.quit
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Redirects console output.
    #[cfg(test)]
    pub fn set_output(&mut self, output: Box<dyn Write>) {
        self.output = output;
    }

    /// Whether `pa` maps to a device on this board.
    pub fn decodes(&self, pa: u64) -> bool {
        pa.wrapping_sub(GIC_BASE) < GIC_SIZE
            || pa.wrapping_sub(UART_BASE) < UART_SIZE
            || pa.wrapping_sub(RTC_BASE) < RTC_SIZE
            || (self.disk.is_some() && pa.wrapping_sub(VIRTIO_BASE) < VIRTIO_SIZE)
    }

    /// Reads a device register on behalf of `vcpu`. `None` means nothing decodes the address.
    pub fn read(&mut self, vcpu: usize, pa: u64, size: usize) -> Option<u64> {
        if pa.wrapping_sub(GIC_BASE) < GIC_SIZE {
            Some(self.gic.read(vcpu, pa - GIC_BASE, size))
        } else if pa.wrapping_sub(UART_BASE) < UART_SIZE {
            let value = self.uart.read(pa - UART_BASE);
            self.gic.set_shared(UART_SPI, self.uart.interrupt());
            Some(value)
        } else if pa.wrapping_sub(RTC_BASE) < RTC_SIZE {
            let value = self.rtc.read(pa - RTC_BASE, wall_seconds());
            self.gic.set_shared(RTC_SPI, self.rtc.interrupt());
            Some(value)
        } else if pa.wrapping_sub(VIRTIO_BASE) < VIRTIO_SIZE {
            self.disk
                .as_ref()
                .map(|disk| disk.read(pa - VIRTIO_BASE, size))
        } else {
            None
        }
    }

    pub fn write(&mut self, vcpu: usize, pa: u64, size: usize, value: u64) -> Option<()> {
        if pa.wrapping_sub(GIC_BASE) < GIC_SIZE {
            self.gic.write(vcpu, pa - GIC_BASE, size, value);
        } else if pa.wrapping_sub(UART_BASE) < UART_SIZE {
            self.uart.write(pa - UART_BASE, value);
            self.gic.set_shared(UART_SPI, self.uart.interrupt());
        } else if pa.wrapping_sub(RTC_BASE) < RTC_SIZE {
            self.rtc.write(pa - RTC_BASE, value, wall_seconds());
            self.gic.set_shared(RTC_SPI, self.rtc.interrupt());
        } else if pa.wrapping_sub(VIRTIO_BASE) < VIRTIO_SIZE {
            let disk = self.disk.as_mut()?;
            disk.write(pa - VIRTIO_BASE, value, &self.ram);
            self.gic.set_shared(VIRTIO_SPI, disk.interrupt());
        } else {
            return None;
        }
        Some(())
    }

    /// Moves console data and refreshes the device interrupt lines.
    pub fn poll(&mut self) {
        if !self.uart.output().is_empty() {
            let _ = self.output.write_all(self.uart.output());
            let _ = self.output.flush();
            self.uart.clear_output();
        }
        while self.uart.can_receive() {
            match self.input.as_ref().map(Receiver::try_recv) {
                Some(Ok(byte)) => {
                    self.uart.receive(byte);
                }
                Some(Err(TryRecvError::Disconnected)) => {
                    self.input = None;
                    break;
                }
                _ => break,
            }
        }
        self.gic.set_shared(UART_SPI, self.uart.interrupt());
        if self.rtc.is_armed() {
            self.rtc.poll(wall_seconds());
            self.gic.set_shared(RTC_SPI, self.rtc.interrupt());
        }
        if let Some(disk) = &self.disk {
            self.gic.set_shared(VIRTIO_SPI, disk.interrupt());
        }
    }

    /// Blocks until a device may need service or `timeout` passes.
    pub fn wait(&mut self, timeout: Option<Duration>) {
        if self.quit_requested() {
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
        let mut board = Board::new(ram(), Some(console)).unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        board.set_output(Box::new(Capture(captured.clone())));
        board.write(0, UART_BASE, 1, b'x' as u64).unwrap();
        board.write(0, UART_BASE + 0x38, 4, 1 << 4).unwrap();
        tx.send(b'y').unwrap();
        // Enable the distributor, the interface and the UART interrupt.
        board.write(0, GIC_BASE, 4, 1).unwrap();
        board.write(0, GIC_BASE + 0x1_0000, 4, 1).unwrap();
        board.write(0, GIC_BASE + 0x1_0004, 4, 0xff).unwrap();
        board.write(0, GIC_BASE + 0x104, 4, 2).unwrap();
        assert!(!board.gic.pending(0));
        board.poll();
        assert_eq!(*captured.lock().unwrap(), b"x");
        assert!(board.gic.pending(0));
        assert_eq!(board.read(0, UART_BASE, 1), Some(b'y' as u64));
        // Reading the last RX byte drops the UART interrupt line immediately.
        assert!(!board.gic.pending(0));
        drop(tx);
        board.poll();
        assert!(board.input.is_none());
    }

    #[test]
    fn real_time_clock_reads_host_time() {
        let mut board = Board::new(ram(), None).unwrap();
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
        assert!(board.gic.pending(0));
    }

    #[test]
    fn wide_and_odd_device_accesses_are_safe() {
        use crate::cpu::tests::machine;
        let (mut cpu, mut board) = machine();
        // 16-byte loads of GICD_ITARGETSR and of the UART identification,
        // then one that straddles a page and reaches the device in pieces.
        cpu.load(&mut board, GIC_BASE + 0x820, 16, false).unwrap();
        cpu.load(&mut board, UART_BASE + 0xfe0, 16, false).unwrap();
        cpu.load(&mut board, GIC_BASE + 0xffb, 16, false).unwrap();
        // A 16-byte store reaches the device as two 8-byte writes.
        let priorities = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
        cpu.store(&mut board, GIC_BASE + 0x420, 16, priorities, false)
            .unwrap();
        assert_eq!(
            cpu.load(&mut board, GIC_BASE + 0x420, 16, false).unwrap(),
            priorities
        );
    }

    #[test]
    fn device_registers_are_accessed_at_their_own_width() {
        use crate::cpu::tests::machine;
        let (mut cpu, mut board) = machine();
        // One 8-byte store, as `stp w0, w1` makes, spans GICC_CTLR and
        // GICC_PMR: both registers must be written.
        let cpu_interface = GIC_BASE + 0x1_0000;
        cpu.store(&mut board, cpu_interface, 8, 0xf0_0000_0001, false)
            .unwrap();
        assert_eq!(cpu.load(&mut board, cpu_interface, 4, false).unwrap(), 1);
        assert_eq!(
            cpu.load(&mut board, cpu_interface + 4, 4, false).unwrap(),
            0xf0
        );
        assert_eq!(
            cpu.load(&mut board, cpu_interface, 8, false).unwrap(),
            0xf0_0000_0001
        );
        // A byte load returns a byte, whatever the register holds.
        cpu.store(&mut board, GIC_BASE + 0x104, 4, 0xffff_ffff, false)
            .unwrap();
        assert_eq!(
            cpu.load(&mut board, GIC_BASE + 0x104, 1, false).unwrap(),
            0xff
        );
        assert_eq!(
            cpu.load(&mut board, GIC_BASE + 0x104, 2, false).unwrap(),
            0xffff
        );
    }

    #[test]
    fn unmapped_addresses_decode_to_nothing() {
        let mut board = Board::new(ram(), None).unwrap();
        assert_eq!(board.read(0, 0x1000, 4), None);
        assert_eq!(board.write(0, UART_BASE + UART_SIZE, 4, 0), None);
        assert!(board.read(0, GIC_BASE + GIC_SIZE - 4, 4).is_some());
    }

    #[test]
    fn clock_advances() {
        let board = Board::new(ram(), None).unwrap();
        let first = board.clock.now();
        std::thread::sleep(Duration::from_millis(2));
        assert!(board.clock.now() - first >= crate::cpu::TIMER_HZ / 1000);
    }
}
