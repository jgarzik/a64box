//! VirtIO network device (`virtio-net-device`, VirtIO device ID 1).
//!
//! Uses two split virtqueues:
//! - Queue 0 (RX): guest provides writable buffers; device writes 12-byte
//!   `virtio_net_hdr` (`num_buffers = 1`) followed by the Ethernet frame.
//! - Queue 1 (TX): guest provides readable buffers with 12-byte header +
//!   Ethernet frame; device transmits to the host [`NetBackend`].

use crate::dev::net_tap::TapBackend;
use crate::dev::net_user::{RxFrame, UserNet};
use crate::dev::virtio::{
    DeviceWorker, FEATURE_VERSION_1, InterruptSink, QUEUE_MAX, VirtioMmio, WorkerSignal,
};
use crate::ram::Ram;
use std::ops::Range;
use std::os::fd::RawFd;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEVICE_NET: u32 = 1;
const FEATURE_CSUM: u64 = 1 << 0;
const FEATURE_GUEST_CSUM: u64 = 1 << 1;
const FEATURE_MAC: u64 = 1 << 5;
const FEATURE_GUEST_TSO4: u64 = 1 << 7;
const FEATURE_HOST_TSO4: u64 = 1 << 11;
const FEATURE_STATUS: u64 = 1 << 16;
const LINK_UP: u16 = 1;
/// Queue indexes.
const RX: usize = 0;
const TX: usize = 1;
const NET_HDR_LEN: usize = 12;
const MAX_FRAME_LEN: usize = 65600;

/// Pluggable host network backend (`-netdev user` or `-netdev tap`).
pub enum NetBackend {
    User(Box<UserNet>),
    Tap(TapBackend),
}

impl NetBackend {
    fn supports_offload(&self) -> bool {
        matches!(self, Self::User(_))
    }

    fn set_offloads(&mut self, guest_csum: bool, guest_tso4: bool) {
        if let Self::User(u) = self {
            u.set_offloads(guest_csum, guest_tso4);
        }
    }

    fn reset_rx(&mut self) {
        if let Self::User(u) = self {
            u.clear_rx();
        }
    }

    fn send_frame(&mut self, frame: &[u8]) {
        match self {
            Self::User(u) => u.send_frame(frame),
            Self::Tap(t) => t.send_frame(frame),
        }
    }

    /// Polls host sockets/TAP and pops up to `limit` incoming frames into `out`.
    fn poll_rx_batch(&mut self, limit: usize, out: &mut Vec<RxFrame>, tap_scratch: &mut [u8]) {
        match self {
            Self::User(u) => u.recycle_rx_frames(out.drain(..)),
            Self::Tap(_) => out.clear(),
        }
        if limit == 0 {
            return;
        }
        match self {
            Self::User(u) => {
                u.poll_rx();
                while out.len() < limit {
                    let Some(frame) = u.pop_rx_frame() else {
                        break;
                    };
                    out.push(frame);
                }
            }
            Self::Tap(t) => {
                while out.len() < limit {
                    let Some(n) = t.recv_frame(tap_scratch) else {
                        break;
                    };
                    out.push(RxFrame {
                        hdr: [0u8; 10],
                        data: tap_scratch[..n].to_vec(),
                    });
                }
            }
        }
    }

    fn requeue_rx(&mut self, frames: impl DoubleEndedIterator<Item = RxFrame>) {
        if let Self::User(u) = self {
            u.requeue_rx(frames);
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
    pub(super) mmio: VirtioMmio,
    mac: [u8; 6],
    supports_offload: bool,
    /// Owned here in synchronous test mode, or moved to the worker thread.
    backend: Option<NetBackend>,
    segments: Vec<(u64, usize, bool)>,
    worker_signal: Option<Arc<WorkerSignal>>,
}

const MAX_TX_BATCH: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RxOutcome {
    Delivered,
    NoBuffer,
    Undersized,
}

impl VirtioNet {
    pub fn new(mac: [u8; 6], backend: NetBackend) -> Self {
        let supports_offload = backend.supports_offload();
        Self {
            mmio: VirtioMmio::new(DEVICE_NET, QUEUE_MAX, 2),
            mac,
            supports_offload,
            backend: Some(backend),
            segments: Vec::with_capacity(24),
            worker_signal: None,
        }
    }

    pub(super) fn features(&self) -> u64 {
        let mut f =
            FEATURE_VERSION_1 | self.mmio.ring_feature_bits() | FEATURE_MAC | FEATURE_STATUS;
        if self.supports_offload {
            f |= FEATURE_CSUM | FEATURE_GUEST_CSUM | FEATURE_GUEST_TSO4 | FEATURE_HOST_TSO4;
        }
        f
    }

    fn negotiated_offloads(&self) -> (bool, bool) {
        let df = self.mmio.driver_features;
        (df & FEATURE_GUEST_CSUM != 0, df & FEATURE_GUEST_TSO4 != 0)
    }

    fn rx_avail_count(&self, ram: &Ram) -> usize {
        if !self.mmio.queues[RX].ready || !self.mmio.driver_ok() {
            return 0;
        }
        self.mmio.queues[RX]
            .available
            .checked_add(2)
            .and_then(|pa| crate::dev::virtio::u16_at(ram, pa))
            .map_or(0, |avail| {
                avail.wrapping_sub(self.mmio.queues[RX].next) as usize
            })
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
        irq_cb: InterruptSink,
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
        let worker = NetWorker {
            slot,
            backend,
            ram,
            signal: Arc::clone(&signal),
            irq_cb,
        };
        let handle = std::thread::Builder::new()
            .name("a64box-net".into())
            .spawn(move || worker.run())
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
        let (guest_csum, guest_tso4) = self.negotiated_offloads();
        backend.set_offloads(guest_csum, guest_tso4);
        let ok = if qidx == TX {
            self.drain_tx(ram, &mut backend).is_some()
        } else {
            self.drain_rx(ram, &mut backend).is_some()
        };
        if ok && qidx == TX {
            // Immediately deliver any synchronous replies (ARP/DHCP/ICMP) if RX is ready.
            let _ = self.drain_rx(ram, &mut backend);
        }
        self.backend = Some(backend);
        if !ok {
            self.mmio.fail();
        }
    }

    /// Reads one TX descriptor chain directly into `slab`, returning the
    /// descriptor head and the byte range of the Ethernet frame (past `NET_HDR_LEN`).
    fn pop_tx_frame_into(
        &mut self,
        ram: &Ram,
        slab: &mut Vec<u8>,
    ) -> Option<Option<(u16, Range<usize>)>> {
        if !self.mmio.queues[TX].ready || !self.mmio.driver_ok() {
            return Some(None);
        }
        let head = match self.mmio.queues[TX].pop_avail(ram) {
            Ok(Some(h)) => h,
            Ok(None) => return Some(None),
            Err(()) => return None,
        };
        self.mmio.collect_chain(TX, ram, head, &mut self.segments)?;
        let base = slab.len();
        let mut frame_len = 0usize;
        for &(pa, len, writable) in &self.segments {
            if writable {
                slab.truncate(base);
                return None;
            }
            if frame_len.saturating_add(len) > MAX_FRAME_LEN + NET_HDR_LEN {
                slab.truncate(base);
                return None;
            }
            let start = slab.len();
            slab.resize(start + len, 0);
            if ram.read_bytes(pa, &mut slab[start..]).is_none() {
                slab.truncate(base);
                return None;
            }
            frame_len += len;
        }
        if frame_len < NET_HDR_LEN {
            slab.truncate(base);
            return None;
        }
        Some(Some((head, (base + NET_HDR_LEN)..(base + frame_len))))
    }

    fn drain_tx(&mut self, ram: &Ram, backend: &mut NetBackend) -> Option<()> {
        let mut buf = Vec::with_capacity(2048);
        let old_used = self.mmio.queues[TX].used_index;
        let event_idx = self.mmio.event_idx_enabled();
        let limit = (self.mmio.queues[TX].size as usize).min(MAX_TX_BATCH);
        let mut count = 0usize;
        while count < limit {
            buf.clear();
            let Some((head, range)) = self.pop_tx_frame_into(ram, &mut buf)? else {
                if self.mmio.driver_ok()
                    && self.mmio.queues[TX].arm_avail_event(ram, event_idx).ok()?
                {
                    continue;
                }
                break;
            };
            backend.send_frame(&buf[range]);
            self.mmio.queues[TX].push_used(ram, head, 0)?;
            count += 1;
        }
        if self.mmio.queues[TX].should_notify_guest(ram, old_used, event_idx)? {
            self.mmio.interrupts.raise_queue(TX);
        }
        Some(())
    }

    fn deliver_rx_frame(
        &mut self,
        ram: &Ram,
        hdr_prefix: &[u8; 10],
        frame: &[u8],
    ) -> Option<RxOutcome> {
        if !self.mmio.queues[RX].ready || !self.mmio.driver_ok() {
            return Some(RxOutcome::NoBuffer);
        }
        let head = match self.mmio.queues[RX].peek_avail(ram) {
            Ok(Some(h)) => h,
            Ok(None) => return Some(RxOutcome::NoBuffer),
            Err(()) => return None,
        };
        self.mmio.collect_chain(RX, ram, head, &mut self.segments)?;
        let total = NET_HDR_LEN + frame.len();
        let mut capacity = 0usize;
        for &(_, len, writable) in &self.segments {
            if !writable {
                return None;
            }
            capacity = capacity.saturating_add(len);
        }
        if capacity < total {
            // Never deliver a corrupted truncated frame into an undersized guest RX buffer;
            // leave the descriptor untouched and signal the worker to stop spinning until
            // the guest provides valid RX buffers.
            return Some(RxOutcome::Undersized);
        }
        self.mmio.queues[RX].next = self.mmio.queues[RX].next.wrapping_add(1);
        let mut hdr = [0u8; NET_HDR_LEN];
        hdr[..10].copy_from_slice(hdr_prefix);
        hdr[10..12].copy_from_slice(&1u16.to_le_bytes()); // num_buffers = 1
        let mut written = 0usize;
        for &(pa, len, _) in &self.segments {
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
        self.mmio.queues[RX].push_used(ram, head, used_len)?;
        Some(RxOutcome::Delivered)
    }

    fn drain_rx(&mut self, ram: &Ram, backend: &mut NetBackend) -> Option<()> {
        let avail = self.rx_avail_count(ram).min(32);
        if avail == 0 {
            return Some(());
        }
        let old_used = self.mmio.queues[RX].used_index;
        let mut batch = Vec::with_capacity(avail);
        let mut tap_scratch = [0u8; 2048];
        backend.poll_rx_batch(avail, &mut batch, &mut tap_scratch);
        let mut delivered = 0usize;
        for frame in &batch {
            match self.deliver_rx_frame(ram, &frame.hdr, &frame.data)? {
                RxOutcome::Delivered => delivered += 1,
                RxOutcome::NoBuffer | RxOutcome::Undersized => break,
            }
        }
        if delivered < batch.len() {
            backend.requeue_rx(batch.drain(delivered..));
        }
        let event_idx = self.mmio.event_idx_enabled();
        if self.rx_avail_count(ram) == 0 && self.mmio.queues[RX].ready && self.mmio.driver_ok() {
            self.mmio.queues[RX].arm_avail_event(ram, event_idx).ok()?;
        }
        if self.mmio.queues[RX].should_notify_guest(ram, old_used, event_idx)? {
            self.mmio.interrupts.raise_queue(RX);
        }
        Some(())
    }
}

struct NetWorker {
    slot: Arc<Mutex<crate::dev::VirtioDev>>,
    backend: NetBackend,
    ram: Arc<Ram>,
    signal: Arc<WorkerSignal>,
    irq_cb: InterruptSink,
}

impl NetWorker {
    /// Returns `true` when the worker should shut down.
    fn wait_for_work(&mut self, busy: bool, rx_had_space: bool) -> bool {
        if busy {
            return self.signal.is_shutdown();
        }
        if let Some(wake_fd) = self.signal.event_fd() {
            match self
                .signal
                .poll_before_wait(|efd| self.backend.drain_eventfd(efd))
            {
                Some(shutdown) => return shutdown,
                None => {
                    self.backend.wait_ready(wake_fd, rx_had_space);
                    return self.signal.is_shutdown();
                }
            }
        }
        self.signal.wait_timeout(Duration::from_millis(2))
    }

    /// Pops a bounded TX batch into `tx_slab`/`tx_ranges` and snapshots RX budget,
    /// negotiated offloads, and device generation under a single `slot.lock()`.
    fn pop_tx_batch(
        &self,
        tx_slab: &mut Vec<u8>,
        tx_ranges: &mut Vec<Range<usize>>,
    ) -> Option<(usize, (bool, bool), u64)> {
        tx_slab.clear();
        tx_ranges.clear();
        let mut guard = self.slot.lock().unwrap();
        let crate::dev::VirtioDev::Net(net) = &mut *guard else {
            return None;
        };
        let old_tx_used = net.mmio.queues[TX].used_index;
        let event_idx = net.mmio.event_idx_enabled();
        let mut tx_failed = false;
        while tx_ranges.len() < MAX_TX_BATCH {
            match net.pop_tx_frame_into(&self.ram, tx_slab) {
                Some(Some((head, range))) => {
                    tx_ranges.push(range);
                    if net.mmio.queues[TX].push_used(&self.ram, head, 0).is_none() {
                        net.mmio.fail();
                        tx_failed = true;
                        break;
                    }
                }
                Some(None) => {
                    if !net.mmio.driver_ok() {
                        break;
                    }
                    match net.mmio.queues[TX].arm_avail_event(&self.ram, event_idx) {
                        Ok(true) => continue,
                        Ok(false) => break,
                        Err(()) => {
                            net.mmio.fail();
                            tx_failed = true;
                            break;
                        }
                    }
                }
                None => {
                    net.mmio.fail();
                    tx_failed = true;
                    break;
                }
            }
        }
        net.mmio
            .complete_queue_batch(TX, &self.ram, old_tx_used, tx_failed, &self.irq_cb);
        let mut rx_budget = net.rx_avail_count(&self.ram).min(64);
        if rx_budget == 0 && event_idx && net.mmio.queues[RX].ready && net.mmio.driver_ok() {
            match net.mmio.queues[RX].arm_avail_event(&self.ram, true) {
                Ok(true) => rx_budget = net.rx_avail_count(&self.ram).min(64),
                Ok(false) => (),
                Err(()) => {
                    net.mmio.fail();
                    (self.irq_cb)(&mut net.mmio.interrupts);
                }
            }
        }
        Some((
            rx_budget,
            net.negotiated_offloads(),
            net.mmio.queues[RX].generation,
        ))
    }

    /// Delivers `rx_batch` under a single `slot.lock()`. Returns `None` if the
    /// device slot vanished, or `Some((delivered, rx_had_space, stale_reset))`.
    fn deliver_rx_batch(
        &self,
        generation: u64,
        rx_batch: &[RxFrame],
    ) -> Option<(usize, bool, bool)> {
        let mut guard = self.slot.lock().unwrap();
        let crate::dev::VirtioDev::Net(net) = &mut *guard else {
            return None;
        };
        if net.mmio.queues[RX].generation != generation {
            return Some((0, false, true));
        }
        let old_rx_used = net.mmio.queues[RX].used_index;
        let mut delivered = 0usize;
        let mut rx_failed = false;
        let mut undersized = false;
        for frame in rx_batch {
            match net.deliver_rx_frame(&self.ram, &frame.hdr, &frame.data) {
                Some(RxOutcome::Delivered) => delivered += 1,
                Some(RxOutcome::NoBuffer) => break,
                Some(RxOutcome::Undersized) => {
                    undersized = true;
                    break;
                }
                None => {
                    net.mmio.fail();
                    rx_failed = true;
                    break;
                }
            }
        }
        let mut rx_had_space = !undersized && net.rx_avail_count(&self.ram) > 0;
        let event_idx = net.mmio.event_idx_enabled();
        if !rx_failed
            && !rx_had_space
            && event_idx
            && net.mmio.queues[RX].ready
            && net.mmio.driver_ok()
        {
            if undersized {
                // Arm at current `avail.idx` so the guest's next posted RX buffer wakes us.
                let armed = net.mmio.queues[RX]
                    .available
                    .checked_add(2)
                    .and_then(|pa| crate::dev::virtio::u16_at(&self.ram, pa))
                    .and_then(|avail_idx| {
                        net.mmio.queues[RX].set_avail_event(&self.ram, avail_idx)
                    });
                if armed.is_none() {
                    net.mmio.fail();
                    rx_failed = true;
                }
            } else {
                match net.mmio.queues[RX].arm_avail_event(&self.ram, true) {
                    Ok(true) => rx_had_space = true,
                    Ok(false) => (),
                    Err(()) => {
                        net.mmio.fail();
                        rx_failed = true;
                    }
                }
            }
        }
        net.mmio
            .complete_queue_batch(RX, &self.ram, old_rx_used, rx_failed, &self.irq_cb);
        Some((delivered, rx_had_space, false))
    }

    fn run(mut self) {
        let mut tx_slab = Vec::with_capacity(64 * 1024);
        let mut tx_ranges: Vec<Range<usize>> = Vec::with_capacity(MAX_TX_BATCH);
        let mut rx_batch: Vec<RxFrame> = Vec::with_capacity(64);
        let mut tap_scratch = vec![0u8; 2048];

        let mut busy = false;
        let mut rx_had_space = true;
        let mut last_gen = 0u64;
        loop {
            if self.wait_for_work(busy, rx_had_space) {
                return;
            }
            let Some((rx_budget, offloads, generation)) =
                self.pop_tx_batch(&mut tx_slab, &mut tx_ranges)
            else {
                return;
            };
            if generation != last_gen {
                self.backend.reset_rx();
                last_gen = generation;
            }
            self.backend.set_offloads(offloads.0, offloads.1);

            for range in &tx_ranges {
                self.backend.send_frame(&tx_slab[range.clone()]);
            }
            self.backend
                .poll_rx_batch(rx_budget, &mut rx_batch, &mut tap_scratch);

            let mut delivered = 0usize;
            if !rx_batch.is_empty() {
                let Some((count, has_space, stale_reset)) =
                    self.deliver_rx_batch(generation, &rx_batch)
                else {
                    return;
                };
                delivered = count;
                rx_had_space = has_space;
                if !stale_reset && delivered < rx_batch.len() {
                    self.backend.requeue_rx(rx_batch.drain(delivered..));
                }
            } else {
                rx_had_space = rx_budget > 0;
            }
            busy = delivered >= 64
                || !tx_ranges.is_empty()
                || (rx_had_space && self.backend.has_queued_rx());
        }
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

    #[test]
    fn rejects_inflated_tx_avail_idx_and_undersized_rx_without_spin() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::new(MAC, backend);
        dev.write(0x70, 1 | 2 | 8, &ram);
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

        // 1. Undersized RX descriptor (12 bytes < 12 + frame) returns Undersized without
        //    advancing queue.next or raising an interrupt.
        let mut rx_d = [0u8; 16];
        rx_d[..8].copy_from_slice(&RX_BUF.to_le_bytes());
        rx_d[8..12].copy_from_slice(&12u32.to_le_bytes());
        rx_d[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(RX_DESC, &rx_d).unwrap();
        ram.write_bytes(RX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        let outcome = dev.deliver_rx_frame(&ram, &[0u8; 10], &[0xaa; 60]);
        assert_eq!(outcome, Some(RxOutcome::Undersized));
        assert!(!dev.interrupt());
        assert_eq!(u16_at(&ram, RX_USED + 2), Some(0));

        // 2. Inflated avail_idx (> queue size 8) fails the device with NEEDS_RESET
        //    instead of draining 65,535 frames and OOMing the host.
        ram.write_bytes(TX_AVAIL + 2, &0xffffu16.to_le_bytes())
            .unwrap();
        dev.write(0x50, 1, &ram);
        assert_ne!(dev.read(0x70, 4) & 0x40, 0, "expected STATUS_NEEDS_RESET");
    }

    #[test]
    fn event_idx_and_indirect_desc_work_on_net_arp_round_trip() {
        use crate::dev::virtio::{
            DESC_INDIRECT, FEATURE_RING_EVENT_IDX, FEATURE_RING_INDIRECT_DESC,
        };

        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::new(MAC, backend);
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
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

        // Set TX used_event=1 (suppress TX IRQ on first frame) and RX used_event=0 (deliver RX IRQ).
        ram.write_bytes(TX_AVAIL + 4 + 2 * 8, &1u16.to_le_bytes())
            .unwrap();
        ram.write_bytes(RX_AVAIL + 4 + 2 * 8, &0u16.to_le_bytes())
            .unwrap();

        // Post RX buffer via a 1-entry indirect descriptor table.
        const RX_INDIR: u64 = BASE + 0xb000;
        let mut rx_ind = [0u8; 16];
        rx_ind[..8].copy_from_slice(&RX_BUF.to_le_bytes());
        rx_ind[8..12].copy_from_slice(&2048u32.to_le_bytes());
        rx_ind[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(RX_INDIR, &rx_ind).unwrap();
        let mut rx_d = [0u8; 16];
        rx_d[..8].copy_from_slice(&RX_INDIR.to_le_bytes());
        rx_d[8..12].copy_from_slice(&16u32.to_le_bytes());
        rx_d[12..14].copy_from_slice(&DESC_INDIRECT.to_le_bytes());
        ram.write_bytes(RX_DESC, &rx_d).unwrap();
        ram.write_bytes(RX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();

        // Send ARP request via TX indirect descriptor table.
        const TX_INDIR: u64 = BASE + 0xc000;
        let mut arp = [0u8; 42];
        arp[0..6].copy_from_slice(&[0xff; 6]);
        arp[6..12].copy_from_slice(&MAC);
        arp[12..14].copy_from_slice(&0x0806u16.to_be_bytes());
        arp[14..16].copy_from_slice(&1u16.to_be_bytes());
        arp[16..18].copy_from_slice(&0x0800u16.to_be_bytes());
        arp[18] = 6;
        arp[19] = 4;
        arp[20..22].copy_from_slice(&1u16.to_be_bytes());
        arp[22..28].copy_from_slice(&MAC);
        arp[28..32].copy_from_slice(&GUEST_IP.octets());
        arp[38..42].copy_from_slice(&GATEWAY_IP.octets());
        let mut tx_pkt = vec![0u8; NET_HDR_LEN + arp.len()];
        tx_pkt[NET_HDR_LEN..].copy_from_slice(&arp);
        ram.write_bytes(TX_BUF, &tx_pkt).unwrap();

        let mut tx_ind = [0u8; 16];
        tx_ind[..8].copy_from_slice(&TX_BUF.to_le_bytes());
        tx_ind[8..12].copy_from_slice(&(tx_pkt.len() as u32).to_le_bytes());
        ram.write_bytes(TX_INDIR, &tx_ind).unwrap();
        let mut tx_d = [0u8; 16];
        tx_d[..8].copy_from_slice(&TX_INDIR.to_le_bytes());
        tx_d[8..12].copy_from_slice(&16u32.to_le_bytes());
        tx_d[12..14].copy_from_slice(&DESC_INDIRECT.to_le_bytes());
        ram.write_bytes(TX_DESC, &tx_d).unwrap();
        ram.write_bytes(TX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();

        dev.write(0x50, 1, &ram);
        assert_eq!(u16_at(&ram, TX_USED + 2), Some(1));
        assert_eq!(u16_at(&ram, RX_USED + 2), Some(1));
        // Both TX (drained) and RX (now empty) armed `used.avail_event = 1`.
        assert_eq!(u16_at(&ram, TX_USED + 4 + 8 * 8), Some(1));
        assert_eq!(u16_at(&ram, RX_USED + 4 + 8 * 8), Some(1));
        // Only RX cause (bit 0) fired; TX cause (bit 1) was suppressed by used_event=1.
        assert_eq!(dev.mmio.interrupts.take_causes(), 1u128 << RX);
    }

    #[test]
    fn net_worker_does_not_spin_when_failed_with_pending_tx() {
        use crate::dev::virtio::{FEATURE_RING_EVENT_IDX, STATUS_NEEDS_RESET};

        let ram = Arc::new(Ram::new(BASE, 1 << 16).unwrap());
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::new(MAC, backend);
        dev.write(0x70, 1 | 2, &ram);
        dev.write(0x24, 0, &ram);
        dev.write(0x20, FEATURE_RING_EVENT_IDX, &ram);
        dev.write(0x24, 1, &ram);
        dev.write(0x20, 1, &ram);
        dev.write(0x70, 1 | 2 | 8, &ram);
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

        // Queue three TX entries: valid (0), malformed writable (1 -> fails device), valid (2 -> remains pending).
        let frame = vec![0u8; NET_HDR_LEN + 60];
        ram.write_bytes(TX_BUF, &frame).unwrap();
        let write_tx_desc = |idx: u64, flags: u16| {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&TX_BUF.to_le_bytes());
            d[8..12].copy_from_slice(&(frame.len() as u32).to_le_bytes());
            d[12..14].copy_from_slice(&flags.to_le_bytes());
            ram.write_bytes(TX_DESC + idx * 16, &d).unwrap();
        };
        write_tx_desc(0, 0);
        write_tx_desc(1, DESC_WRITE); // invalid for TX -> triggers `fail()`
        write_tx_desc(2, 0);
        for i in 0..3u16 {
            ram.write_bytes(TX_AVAIL + 4 + 2 * i as u64, &i.to_le_bytes())
                .unwrap();
        }
        ram.write_bytes(TX_AVAIL + 2, &3u16.to_le_bytes()).unwrap();

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let worker =
            VirtioNet::start_worker(Arc::clone(&slot), Arc::clone(&ram), Arc::new(|_| {})).unwrap();

        // Notify TX: worker pops entry 0 (tx_ranges non-empty -> busy=true),
        // fails on entry 1 (NEEDS_RESET), then runs a second pop_tx_batch while
        // entry 2 is still pending in avail.ring.
        slot.lock().unwrap().write(0x50, 1, &ram);

        // Wait until NEEDS_RESET is observed, then verify the device lock is NOT
        // deadlocked and the device can be reset and the worker cleanly joined.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let status = slot.lock().unwrap().read(0x70, 4);
            if status & STATUS_NEEDS_RESET as u64 != 0 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "net worker did not reach NEEDS_RESET"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Reset the device and drop/join the worker; must complete without hanging.
        slot.lock().unwrap().write(0x70, 0, &ram);
        assert_eq!(slot.lock().unwrap().read(0x70, 4), 0);
        drop(worker);
    }
}
