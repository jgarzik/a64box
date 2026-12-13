//! VirtIO network device (`virtio-net-device`, VirtIO device ID 1).
//!
//! Uses two split virtqueues behind [`VirtioMmio<2>`]:
//! - Queue 0 (RX): guest provides writable buffers; device writes 12-byte
//!   `virtio_net_hdr` (`num_buffers = 1`) followed by the Ethernet frame.
//! - Queue 1 (TX): guest provides readable buffers with 12-byte header +
//!   Ethernet frame; device transmits to the host [`NetBackend`].

use crate::dev::net_tap::TapBackend;
use crate::dev::net_user::UserNet;
use crate::dev::virtio::{DeviceWorker, FEATURE_VERSION_1, QUEUE_MAX, VirtioMmio, WorkerSignal};
use crate::ram::Ram;
use std::os::fd::RawFd;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEVICE_NET: u32 = 1;
const FEATURE_MAC: u64 = 1 << 5;
const FEATURE_STATUS: u64 = 1 << 16;
const LINK_UP: u16 = 1;
const NET_HDR_LEN: usize = 12;
const MAX_FRAME_LEN: usize = 65536;

/// Pluggable host network backend (`-netdev user` or `-netdev tap`).
pub enum NetBackend {
    User(Box<UserNet>),
    Tap(TapBackend),
}

impl NetBackend {
    fn send_frame(&mut self, frame: &[u8]) {
        match self {
            Self::User(u) => u.send_frame(frame),
            Self::Tap(t) => t.send_frame(frame),
        }
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        match self {
            Self::User(u) => u.recv_frame(out),
            Self::Tap(t) => t.recv_frame(out),
        }
    }

    fn has_queued_rx(&self) -> bool {
        match self {
            Self::User(u) => u.has_queued_rx(),
            Self::Tap(_) => false,
        }
    }

    fn drain_eventfd(&mut self, efd: RawFd) {
        match self {
            Self::User(u) => u.drain_eventfd(efd),
            Self::Tap(t) => t.drain_eventfd(efd),
        }
    }

    fn wait_ready(&mut self, wake_fd: RawFd, rx_has_space: bool) {
        match self {
            Self::User(u) => u.wait_ready(wake_fd, rx_has_space),
            Self::Tap(t) => t.wait_ready(wake_fd, rx_has_space),
        }
    }
}

pub struct VirtioNet {
    mmio: VirtioMmio<2>,
    mac: [u8; 6],
    /// Owned here in synchronous test mode, or moved to the worker thread.
    backend: Option<NetBackend>,
    segments: Vec<(u64, usize, bool)>,
    worker_signal: Option<Arc<WorkerSignal>>,
}

impl VirtioNet {
    pub fn new(mac: [u8; 6], backend: NetBackend) -> Self {
        Self {
            mmio: VirtioMmio::new(DEVICE_NET, QUEUE_MAX),
            mac,
            backend: Some(backend),
            segments: Vec::with_capacity(16),
            worker_signal: None,
        }
    }

    fn features(&self) -> u64 {
        FEATURE_VERSION_1 | FEATURE_MAC | FEATURE_STATUS
    }

    fn config(&self) -> [u8; 8] {
        let mut cfg = [0u8; 8];
        cfg[..6].copy_from_slice(&self.mac);
        cfg[6..8].copy_from_slice(&LINK_UP.to_le_bytes());
        cfg
    }

    #[inline]
    pub fn interrupt(&self) -> bool {
        self.mmio.interrupt()
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        self.mmio
            .read(offset, size, self.features(), &self.config())
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        let features = self.features();
        if let Some(qidx) = self.mmio.write(offset, value, features) {
            self.notify(qidx, ram);
        }
    }

    pub fn start_worker(
        slot: Arc<Mutex<crate::dev::VirtioDev>>,
        ram: Arc<Ram>,
        irq_cb: Arc<dyn Fn(bool) + Send + Sync>,
    ) -> Option<DeviceWorker> {
        let (backend, signal) = {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Net(net) = &mut *guard else {
                return None;
            };
            if net.worker_signal.is_some() {
                return None;
            }
            let backend = net.backend.take()?;
            let signal = WorkerSignal::new_with_eventfd();
            net.worker_signal = Some(Arc::clone(&signal));
            (backend, signal)
        };
        let worker_signal = Arc::clone(&signal);
        let handle = std::thread::Builder::new()
            .name("armemu-net".into())
            .spawn(move || net_worker_loop(slot, backend, ram, worker_signal, irq_cb))
            .expect("failed to spawn virtio-net worker thread");
        Some(DeviceWorker::new(signal, handle))
    }

    fn notify(&mut self, qidx: usize, ram: &Ram) {
        if !self.mmio.driver_ok() || !self.mmio.queues[qidx].ready {
            return;
        }
        if let Some(signal) = &self.worker_signal {
            signal.notify_work();
            return;
        }
        // Synchronous path (unit tests without Board worker).
        let Some(mut backend) = self.backend.take() else {
            return;
        };
        let ok = if qidx == 1 {
            self.drain_tx(ram, &mut backend).is_some()
        } else {
            self.drain_rx(ram, &mut backend).is_some()
        };
        if ok && qidx == 1 {
            // Immediately deliver any synchronous replies (ARP/DHCP/ICMP) if RX is ready.
            let _ = self.drain_rx(ram, &mut backend);
        }
        self.backend = Some(backend);
        if !ok {
            self.mmio.fail();
        }
    }

    fn pop_tx_frame(&mut self, ram: &Ram, out: &mut Vec<u8>) -> Option<Option<u16>> {
        if !self.mmio.queues[1].ready || !self.mmio.driver_ok() {
            return Some(None);
        }
        let head = match self.mmio.queues[1].pop_avail(ram) {
            Ok(Some(h)) => h,
            Ok(None) => return Some(None),
            Err(()) => return None,
        };
        self.mmio.queues[1].collect_chain(ram, head, &mut self.segments)?;
        out.clear();
        for &(pa, len, writable) in &self.segments {
            if writable {
                return None;
            }
            if out.len().saturating_add(len) > MAX_FRAME_LEN + NET_HDR_LEN {
                return None;
            }
            let start = out.len();
            out.resize(start + len, 0);
            ram.read_bytes(pa, &mut out[start..])?;
        }
        if out.len() < NET_HDR_LEN {
            return None;
        }
        Some(Some(head))
    }

    fn drain_tx(&mut self, ram: &Ram, backend: &mut NetBackend) -> Option<()> {
        let mut buf = Vec::with_capacity(2048);
        while let Some(head) = self.pop_tx_frame(ram, &mut buf)? {
            backend.send_frame(&buf[NET_HDR_LEN..]);
            self.mmio.queues[1].push_used(ram, head, 0)?;
            self.mmio.interrupts |= 1;
        }
        Some(())
    }

    fn deliver_rx_frame(&mut self, ram: &Ram, frame: &[u8]) -> Option<bool> {
        if !self.mmio.queues[0].ready || !self.mmio.driver_ok() {
            return Some(false);
        }
        let head = match self.mmio.queues[0].pop_avail(ram) {
            Ok(Some(h)) => h,
            Ok(None) => return Some(false),
            Err(()) => return None,
        };
        self.mmio.queues[0].collect_chain(ram, head, &mut self.segments)?;
        let mut hdr = [0u8; NET_HDR_LEN];
        hdr[10..12].copy_from_slice(&1u16.to_le_bytes()); // num_buffers = 1
        let total = NET_HDR_LEN + frame.len();
        let mut written = 0usize;
        for &(pa, len, writable) in &self.segments {
            if !writable {
                return None;
            }
            if written >= total {
                break;
            }
            let mut seg_off = 0usize;
            if written < NET_HDR_LEN {
                let take = (NET_HDR_LEN - written).min(len);
                ram.write_bytes(pa, &hdr[written..written + take])?;
                written += take;
                seg_off += take;
            }
            if written >= NET_HDR_LEN && seg_off < len && written < total {
                let frame_off = written - NET_HDR_LEN;
                let take = (frame.len() - frame_off).min(len - seg_off);
                ram.write_bytes(
                    pa.checked_add(seg_off as u64)?,
                    &frame[frame_off..frame_off + take],
                )?;
                written += take;
            }
        }
        let used_len = u32::try_from(written).ok()?;
        self.mmio.queues[0].push_used(ram, head, used_len)?;
        self.mmio.interrupts |= 1;
        Some(true)
    }

    fn drain_rx(&mut self, ram: &Ram, backend: &mut NetBackend) -> Option<()> {
        if !self.mmio.queues[0].ready || !self.mmio.driver_ok() {
            return Some(());
        }
        let mut buf = [0u8; 2048];
        for _ in 0..32 {
            // Check if guest has at least one RX buffer available before pulling from backend.
            let avail =
                crate::dev::virtio::u16_at(ram, self.mmio.queues[0].available.checked_add(2)?)?;
            if self.mmio.queues[0].next == avail {
                break;
            }
            let Some(n) = backend.recv_frame(&mut buf) else {
                break;
            };
            self.deliver_rx_frame(ram, &buf[..n])?;
        }
        Some(())
    }
}

fn net_worker_loop(
    slot: Arc<Mutex<crate::dev::VirtioDev>>,
    mut backend: NetBackend,
    ram: Arc<Ram>,
    signal: Arc<WorkerSignal>,
    irq_cb: Arc<dyn Fn(bool) + Send + Sync>,
) {
    let mut tx_frames: Vec<Vec<u8>> = Vec::with_capacity(16);
    let mut tx_scratch = Vec::with_capacity(2048);
    let mut rx_buf = [0u8; 2048];

    let mut busy = false;
    let mut rx_had_space = true;
    loop {
        if !busy {
            if let Some(wake_fd) = signal.event_fd() {
                match signal.poll_before_wait(|efd| backend.drain_eventfd(efd)) {
                    Some(true) => return,
                    Some(false) => {}
                    None => {
                        backend.wait_ready(wake_fd, rx_had_space);
                        if signal.is_shutdown() {
                            return;
                        }
                    }
                }
            } else if signal.wait_timeout(Duration::from_millis(2)) {
                return;
            }
        } else if signal.is_shutdown() {
            return;
        }
        // 1. Pop all available TX frames under the device lock, then transmit outside the lock.
        tx_frames.clear();
        {
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Net(net) = &mut *guard else {
                return;
            };
            let mut tx_raised = false;
            loop {
                match net.pop_tx_frame(&ram, &mut tx_scratch) {
                    Some(Some(head)) => {
                        tx_frames.push(tx_scratch[NET_HDR_LEN..].to_vec());
                        if net.mmio.queues[1].push_used(&ram, head, 0).is_some() {
                            net.mmio.interrupts |= 1;
                            tx_raised = true;
                        } else {
                            net.mmio.fail();
                            tx_raised = true;
                            break;
                        }
                    }
                    Some(None) => break,
                    None => {
                        net.mmio.fail();
                        tx_raised = true;
                        break;
                    }
                }
            }
            // Update GIC level while holding `slot.lock()` (matching `Board::write`'s
            // `slot -> gic` lock order) so a concurrent `INTERRUPT_ACK` cannot race.
            if tx_raised {
                irq_cb(net.mmio.interrupt());
            }
        }
        for frame in &tx_frames {
            backend.send_frame(frame);
        }

        // 2. Poll incoming RX frames and deliver a batch (up to 64) to guest RX queue,
        //    raising one batched IRQ per pass while holding `slot.lock()`.
        let mut delivered = 0usize;
        let mut batch_raised = false;
        rx_had_space = false;
        while delivered < 64 {
            let rx_ready = {
                let guard = slot.lock().unwrap();
                let crate::dev::VirtioDev::Net(net) = &*guard else {
                    return;
                };
                net.mmio.queues[0].ready
                    && net.mmio.driver_ok()
                    && net.mmio.queues[0]
                        .available
                        .checked_add(2)
                        .and_then(|pa| crate::dev::virtio::u16_at(&ram, pa))
                        .is_some_and(|avail| avail != net.mmio.queues[0].next)
            };
            rx_had_space = rx_ready;
            if !rx_ready {
                break;
            }
            let Some(n) = backend.recv_frame(&mut rx_buf) else {
                break;
            };
            let mut guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Net(net) = &mut *guard else {
                return;
            };
            match net.deliver_rx_frame(&ram, &rx_buf[..n]) {
                Some(true) => {
                    delivered += 1;
                    batch_raised = true;
                }
                Some(false) => {
                    rx_had_space = false;
                    break;
                }
                None => {
                    net.mmio.fail();
                    batch_raised = true;
                    break;
                }
            }
        }
        if batch_raised {
            let guard = slot.lock().unwrap();
            if let crate::dev::VirtioDev::Net(net) = &*guard {
                irq_cb(net.mmio.interrupt());
            }
        }
        busy =
            delivered >= 64 || !tx_frames.is_empty() || (rx_had_space && backend.has_queued_rx());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::net_user::{GATEWAY_IP, GATEWAY_MAC, GUEST_IP};
    use crate::dev::virtio::{DESC_WRITE, MAGIC, u16_at};

    const BASE: u64 = 0x4000_0000;
    const RX_DESC: u64 = BASE + 0x1000;
    const RX_AVAIL: u64 = BASE + 0x2000;
    const RX_USED: u64 = BASE + 0x3000;
    const TX_DESC: u64 = BASE + 0x4000;
    const TX_AVAIL: u64 = BASE + 0x5000;
    const TX_USED: u64 = BASE + 0x6000;
    const RX_BUF: u64 = BASE + 0x7000;
    const TX_BUF: u64 = BASE + 0x8000;
    const MAC: [u8; 6] = [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc];

    fn setup_queue(dev: &mut VirtioNet, ram: &Ram, q: u32, desc: u64, avail: u64, used: u64) {
        dev.write(0x30, q as u64, ram);
        dev.write(0x38, 8, ram);
        for (off, addr) in [(0x80, desc), (0x90, avail), (0xa0, used)] {
            dev.write(off, addr, ram);
            dev.write(off + 4, 0, ram);
        }
        dev.write(0x44, 1, ram);
    }

    #[test]
    fn virtio_net_arp_round_trip() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::new(MAC, backend);
        assert_eq!(dev.read(0x000, 4), MAGIC as u64);
        assert_eq!(dev.read(0x008, 4), DEVICE_NET as u64);
        // Check MAC and LINK_UP in config space.
        assert_eq!(dev.read(0x100, 1) as u8, MAC[0]);
        assert_eq!(dev.read(0x106, 2) as u16, LINK_UP);

        dev.write(0x70, 1 | 2, &ram);
        dev.write(0x24, 1, &ram);
        dev.write(0x20, 1, &ram); // FEATURE_VERSION_1
        dev.write(0x24, 0, &ram);
        dev.write(0x20, FEATURE_MAC | FEATURE_STATUS, &ram);
        dev.write(0x70, 1 | 2 | 8, &ram);
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

        // Post one RX buffer.
        let mut rx_d = [0u8; 16];
        rx_d[..8].copy_from_slice(&RX_BUF.to_le_bytes());
        rx_d[8..12].copy_from_slice(&2048u32.to_le_bytes());
        rx_d[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(RX_DESC, &rx_d).unwrap();
        ram.write_bytes(RX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();

        // Build TX buffer with 12-byte virtio_net_hdr + ARP request for 10.0.2.2.
        let mut tx_pkt = vec![0u8; NET_HDR_LEN];
        tx_pkt.extend_from_slice(&[0xff; 6]);
        tx_pkt.extend_from_slice(&MAC);
        tx_pkt.extend_from_slice(&0x0806u16.to_be_bytes());
        tx_pkt.extend_from_slice(&[0, 1, 8, 0, 6, 4, 0, 1]);
        tx_pkt.extend_from_slice(&MAC);
        tx_pkt.extend_from_slice(&GUEST_IP.octets());
        tx_pkt.extend_from_slice(&[0; 6]);
        tx_pkt.extend_from_slice(&GATEWAY_IP.octets());
        ram.write_bytes(TX_BUF, &tx_pkt).unwrap();

        let mut tx_d = [0u8; 16];
        tx_d[..8].copy_from_slice(&TX_BUF.to_le_bytes());
        tx_d[8..12].copy_from_slice(&(tx_pkt.len() as u32).to_le_bytes());
        ram.write_bytes(TX_DESC, &tx_d).unwrap();
        ram.write_bytes(TX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();

        dev.write(0x50, 1, &ram);
        assert!(dev.interrupt());
        assert_eq!(u16_at(&ram, TX_USED + 2), Some(1));
        assert_eq!(u16_at(&ram, RX_USED + 2), Some(1));

        let mut got = [0u8; 64];
        ram.read_bytes(RX_BUF, &mut got).unwrap();
        assert_eq!(u16::from_le_bytes([got[10], got[11]]), 1); // num_buffers
        assert_eq!(&got[NET_HDR_LEN..NET_HDR_LEN + 6], &MAC);
        assert_eq!(&got[NET_HDR_LEN + 6..NET_HDR_LEN + 12], &GATEWAY_MAC);
    }
}
