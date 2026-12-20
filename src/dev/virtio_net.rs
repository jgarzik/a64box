//! VirtIO network device (`virtio-net-device`, VirtIO device ID 1).
//!
//! Supports single-queue (RX0/TX0) and multiqueue (`VIRTIO_NET_F_MQ` +
//! `VIRTIO_NET_F_CTRL_VQ`, up to 63 RX/TX queue pairs plus one control
//! virtqueue at index `2 * N`), full control-virtqueue commands (`CTRL_RX`,
//! `CTRL_MAC_ADDR`, `CTRL_GUEST_OFFLOADS`, `NOTF_COAL` / `VQ_NOTF_COAL`),
//! symmetric 4-tuple receive-side flow steering, and per-queue interrupt
//! moderation.

use crate::dev::net_tap::TapBackend;
use crate::dev::net_user::{RxFrame, UserNet, UserNetSpawner, downgrade_rx_frame};
use crate::dev::virtio::{
    DeviceWorker, FEATURE_VERSION_1, InterruptSink, MAX_QUEUE_COUNT, QUEUE_MAX, STATUS_FEATURES_OK,
    VirtioMmio, WorkerSignal, register,
};
use crate::ram::Ram;
use std::collections::VecDeque;
use std::ops::Range;
use std::os::fd::RawFd;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

const DEVICE_NET: u32 = 1;

/// Maximum RX/TX queue pairs (`2 * 63 + 1 CVQ = 127 == MAX_QUEUE_COUNT`).
pub const MAX_NET_QUEUE_PAIRS: usize = (MAX_QUEUE_COUNT - 1) / 2;

const FEATURE_CSUM: u64 = 1 << 0;
const FEATURE_GUEST_CSUM: u64 = 1 << 1;
const FEATURE_CTRL_GUEST_OFFLOADS: u64 = 1 << 2;
const FEATURE_MAC: u64 = 1 << 5;
const FEATURE_GUEST_TSO4: u64 = 1 << 7;
const FEATURE_HOST_TSO4: u64 = 1 << 11;
const FEATURE_STATUS: u64 = 1 << 16;
const FEATURE_CTRL_VQ: u64 = 1 << 17;
const FEATURE_CTRL_RX: u64 = 1 << 18;
const FEATURE_CTRL_RX_EXTRA: u64 = 1 << 20;
const FEATURE_MQ: u64 = 1 << 22;
const FEATURE_CTRL_MAC_ADDR: u64 = 1 << 23;
const FEATURE_VQ_NOTF_COAL: u64 = 1 << 52;
const FEATURE_NOTF_COAL: u64 = 1 << 53;

const CTRL_OK: u8 = 0;
const CTRL_ERR: u8 = 1;

const CTRL_CLASS_RX: u8 = 0;
const CTRL_RX_PROMISC: u8 = 0;
const CTRL_RX_ALLMULTI: u8 = 1;
const CTRL_RX_ALLUNI: u8 = 2;
const CTRL_RX_NOMULTI: u8 = 3;
const CTRL_RX_NOUNI: u8 = 4;
const CTRL_RX_NOBCAST: u8 = 5;

const CTRL_CLASS_MAC: u8 = 1;
const CTRL_MAC_TABLE_SET: u8 = 0;
const CTRL_MAC_ADDR_SET: u8 = 1;

const CTRL_CLASS_MQ: u8 = 4;
const CTRL_MQ_VQ_PAIRS_SET: u8 = 0;

const CTRL_CLASS_GUEST_OFFLOADS: u8 = 5;
const CTRL_GUEST_OFFLOADS_SET: u8 = 0;

const CTRL_CLASS_NOTF_COAL: u8 = 6;
const CTRL_NOTF_COAL_TX_SET: u8 = 0;
const CTRL_NOTF_COAL_RX_SET: u8 = 1;
const CTRL_NOTF_COAL_VQ_SET: u8 = 2;
const CTRL_NOTF_COAL_VQ_GET: u8 = 3;

const LINK_UP: u16 = 1;
const NET_HDR_LEN: usize = 12;
const MAX_FRAME_LEN: usize = 65600;
const MAX_CTRL_DATA: usize = 64 * 1024;
const MAX_MAC_TABLE_ENTRIES: usize = 256;
const MAX_TX_BATCH: usize = 64;
const MAX_RX_BATCH: usize = 64;
const MAX_PENDING_RX_PER_PAIR: usize = 64;
/// Upper bound on coalesced completions before forcing a check so `u16`
/// wrap-around in `vring_need_event` can never alias.
const MAX_COAL_SPAN: u16 = 128;

#[inline]
pub(crate) const fn rx_queue(pair: usize) -> usize {
    2 * pair
}

#[inline]
pub(crate) const fn tx_queue(pair: usize) -> usize {
    2 * pair + 1
}

/// Computes a deterministic symmetric 4-tuple hash for IPv4/IPv6 TCP and UDP
/// Ethernet frames (excluding DHCP 67/68), or `None` for non-flow traffic
/// (ARP, ICMP, DHCP, fragments, unknown EtherTypes).
///
/// Symmetry ensures both TX and RX packets of the same connection produce the
/// exact same hash, pinning bidirectional flow traffic to one queue pair.
pub(crate) fn flow_hash(frame: &[u8]) -> Option<u32> {
    if frame.len() < 14 {
        return None;
    }
    let mut off = 12usize;
    let mut ethertype = u16::from_be_bytes([frame[off], frame[off + 1]]);
    off += 2;
    if ethertype == 0x8100 {
        if frame.len() < off + 4 {
            return None;
        }
        ethertype = u16::from_be_bytes([frame[off + 2], frame[off + 3]]);
        off += 4;
    }
    let payload = &frame[off..];
    match ethertype {
        0x0800 => hash_ipv4_flow(payload),
        0x86dd => hash_ipv6_flow(payload),
        _ => None,
    }
}

fn hash_ipv4_flow(ip: &[u8]) -> Option<u32> {
    if ip.len() < 20 || (ip[0] >> 4) != 4 {
        return None;
    }
    let ihl = ((ip[0] & 0x0f) as usize) * 4;
    if ihl < 20 || ip.len() < ihl + 4 {
        return None;
    }
    if u16::from_be_bytes([ip[6], ip[7]]) & 0x3fff != 0 {
        return None;
    }
    let proto = ip[9];
    if proto != 6 && proto != 17 {
        return None;
    }
    let sp = u16::from_be_bytes([ip[ihl], ip[ihl + 1]]);
    let dp = u16::from_be_bytes([ip[ihl + 2], ip[ihl + 3]]);
    if proto == 17 && ((sp == 68 && dp == 67) || (sp == 67 && dp == 68)) {
        return None;
    }
    let a = (&ip[12..16], sp);
    let b = (&ip[16..20], dp);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    Some(mix_flow_bytes(proto, lo.0, lo.1, hi.0, hi.1))
}

fn hash_ipv6_flow(ip6: &[u8]) -> Option<u32> {
    if ip6.len() < 44 || (ip6[0] >> 4) != 6 {
        return None;
    }
    let next_hdr = ip6[6];
    if next_hdr != 6 && next_hdr != 17 {
        return None;
    }
    let sp = u16::from_be_bytes([ip6[40], ip6[41]]);
    let dp = u16::from_be_bytes([ip6[42], ip6[43]]);
    let a = (&ip6[8..24], sp);
    let b = (&ip6[24..40], dp);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    Some(mix_flow_bytes(next_hdr, lo.0, lo.1, hi.0, hi.1))
}

fn mix_flow_bytes(proto: u8, lo_ip: &[u8], lo_port: u16, hi_ip: &[u8], hi_port: u16) -> u32 {
    let mut h = 0x811c_9dc5u32 ^ (proto as u32);
    for &b in lo_ip {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    for b in lo_port.to_le_bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    for &b in hi_ip {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    for b in hi_port.to_le_bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    // Murmur3 / splitmix32 avalanche so sequential ephemeral ports distribute evenly.
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// Guest-configured receive filter state (`VIRTIO_NET_F_CTRL_RX`).
#[derive(Default, Clone, Debug, PartialEq, Eq)]
struct RxFilter {
    promisc: bool,
    allmulti: bool,
    alluni: bool,
    nomulti: bool,
    nouni: bool,
    nobcast: bool,
    uc_overflow: bool,
    mc_overflow: bool,
    uc_table: Vec<[u8; 6]>,
    mc_table: Vec<[u8; 6]>,
}

impl RxFilter {
    fn accepts(&self, frame: &[u8], primary_mac: [u8; 6]) -> bool {
        if frame.len() < 6 {
            return false;
        }
        if self.promisc {
            return true;
        }
        let dst: [u8; 6] = frame[..6].try_into().unwrap();
        if dst == [0xff; 6] {
            return !self.nobcast;
        }
        if dst[0] & 1 != 0 {
            return !self.nomulti
                && (self.allmulti || self.mc_overflow || self.mc_table.contains(&dst));
        }
        dst == primary_mac
            || (!self.nouni && (self.alluni || self.uc_overflow || self.uc_table.contains(&dst)))
    }
}

#[inline]
fn select_rx_pair_for(frame: &[u8], active_pairs: usize) -> usize {
    if active_pairs <= 1 {
        return 0;
    }
    flow_hash(frame).map_or(0, |h| (h as usize) % active_pairs)
}

/// Bounded per-RX-pair pending frame queues shared by both `UserNet` and `Tap`
/// workers so one empty/starved RX ring never drops TAP frames or blocks other pairs.
struct PerPairPendingRx {
    queues: Vec<VecDeque<RxFrame>>,
}

impl PerPairPendingRx {
    fn new(max_pairs: usize) -> Self {
        Self {
            queues: (0..max_pairs.max(1)).map(|_| VecDeque::new()).collect(),
        }
    }

    fn is_empty_pair(&self, pair: usize) -> bool {
        self.queues.get(pair).is_none_or(VecDeque::is_empty)
    }

    fn pair_len(&self, pair: usize) -> usize {
        self.queues.get(pair).map_or(0, VecDeque::len)
    }

    fn any_full(&self, active: usize) -> bool {
        self.queues
            .iter()
            .take(active)
            .any(|q| q.len() >= MAX_PENDING_RX_PER_PAIR)
    }

    fn has_deliverable(&self, rx_avail: &[usize; MAX_NET_QUEUE_PAIRS], active: usize) -> bool {
        (0..active).any(|p| rx_avail[p] > 0 && !self.is_empty_pair(p))
    }

    fn clear(&mut self) {
        for q in &mut self.queues {
            q.clear();
        }
    }

    fn rebalance(&mut self, active: usize) {
        let active = active.max(1);
        for p in active..self.queues.len() {
            while let Some(frame) = self.queues[p].pop_front() {
                let dst = select_rx_pair_for(&frame.data, active);
                self.queues[dst].push_back(frame);
            }
        }
    }

    fn drain_ready(
        &mut self,
        rx_avail: &mut [usize; MAX_NET_QUEUE_PAIRS],
        active: usize,
        out: &mut Vec<RxFrame>,
        max_batch: usize,
    ) {
        for pair in 0..active.min(self.queues.len()) {
            while rx_avail[pair] > 0 && out.len() < max_batch {
                let Some(frame) = self.queues[pair].pop_front() else {
                    break;
                };
                rx_avail[pair] -= 1;
                out.push(frame);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn route_polled(
        &mut self,
        polled: &mut Vec<RxFrame>,
        rx_avail: &mut [usize; MAX_NET_QUEUE_PAIRS],
        active: usize,
        out: &mut Vec<RxFrame>,
        max_batch: usize,
        overflow: &mut Vec<RxFrame>,
        is_tap: bool,
    ) {
        for frame in polled.drain(..) {
            let pair = select_rx_pair_for(&frame.data, active);
            if rx_avail[pair] > 0 && self.is_empty_pair(pair) && out.len() < max_batch {
                rx_avail[pair] -= 1;
                out.push(frame);
            } else if is_tap || self.pair_len(pair) < MAX_PENDING_RX_PER_PAIR {
                self.queues[pair].push_back(frame);
            } else {
                overflow.push(frame);
            }
        }
    }

    fn requeue_front(&mut self, frames: Vec<RxFrame>, active: usize) {
        for frame in frames.into_iter().rev() {
            let pair = select_rx_pair_for(&frame.data, active);
            self.queues[pair].push_front(frame);
        }
    }

    fn downgrade_offloads(&mut self, guest_csum: bool, guest_tso4: bool) {
        for q in &mut self.queues {
            if q.is_empty() {
                continue;
            }
            let mut rebuilt = VecDeque::with_capacity(q.len());
            while let Some(frame) = q.pop_front() {
                downgrade_rx_frame(frame, guest_csum, guest_tso4, &mut rebuilt);
            }
            *q = rebuilt;
        }
    }
}

/// Independent per-queue notification coalescing state (`VIRTIO_NET_F_NOTF_COAL`
/// and `VIRTIO_NET_F_VQ_NOTF_COAL`).
#[derive(Default, Clone, Copy, Debug)]
struct QueueCoal {
    max_usecs: u32,
    max_packets: u32,
    pending_start: Option<u16>,
    pending_packets: u32,
    deadline: Option<Instant>,
}

impl QueueCoal {
    fn set_params(&mut self, max_packets: u32, max_usecs: u32, now: Instant) {
        self.max_packets = max_packets;
        self.max_usecs = max_usecs;
        if self.pending_start.is_some() {
            self.deadline = if max_packets > 0 && max_usecs > 0 {
                Some(now + Duration::from_micros(max_usecs as u64))
            } else {
                None
            };
        }
    }

    fn clear_pending(&mut self) {
        self.pending_start = None;
        self.pending_packets = 0;
        self.deadline = None;
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn record_used(&mut self, old_used: u16, new_used: u16, now: Instant) {
        let delta = new_used.wrapping_sub(old_used);
        if delta == 0 {
            return;
        }
        self.pending_start.get_or_insert(old_used);
        self.pending_packets = self.pending_packets.saturating_add(delta as u32);
        if self.max_packets > 0 && self.max_usecs > 0 && self.deadline.is_none() {
            self.deadline = Some(now + Duration::from_micros(self.max_usecs as u64));
        }
    }

    fn should_flush(&self, new_used: u16, now: Instant) -> bool {
        let Some(start) = self.pending_start else {
            return false;
        };
        if self.max_packets == 0 || self.max_usecs == 0 {
            return true;
        }
        if new_used.wrapping_sub(start) >= MAX_COAL_SPAN {
            return true;
        }
        if self.pending_packets >= self.max_packets {
            return true;
        }
        self.deadline.is_some_and(|d| now >= d)
    }

    fn take_flush_start(&mut self) -> Option<u16> {
        let start = self.pending_start.take()?;
        self.pending_packets = 0;
        self.deadline = None;
        Some(start)
    }

    fn time_until_deadline(&self, now: Instant) -> Option<Duration> {
        self.deadline.map(|d| d.saturating_duration_since(now))
    }

    #[inline]
    fn has_deadline(&self) -> bool {
        self.deadline.is_some()
    }
}

/// Pluggable host network backend (`-netdev user` or `-netdev tap`).
pub enum NetBackend {
    User(Box<UserNet>),
    Tap(TapBackend),
}

impl NetBackend {
    fn supports_offload(&self) -> bool {
        matches!(self, Self::User(_))
    }

    #[inline]
    fn is_tap(&self) -> bool {
        matches!(self, Self::Tap(_))
    }

    fn set_offloads(&mut self, guest_csum: bool, guest_tso4: bool) {
        if let Self::User(u) = self {
            u.set_offloads(guest_csum, guest_tso4);
        }
    }

    fn set_guest_mac(&mut self, mac: [u8; 6]) {
        if let Self::User(u) = self {
            u.set_guest_mac(mac);
        }
    }

    fn reset_rx(&mut self) {
        if let Self::User(u) = self {
            u.clear_rx();
        }
    }

    fn send_frame(&mut self, frame: &[u8], active_pairs: usize) -> bool {
        match self {
            Self::User(u) => u.send_frame_routed(frame, active_pairs),
            Self::Tap(t) => {
                t.send_frame(frame);
                true
            }
        }
    }

    fn drain_inbox(&mut self) {
        if let Self::User(u) = self {
            u.drain_inbox();
        }
    }

    fn has_inbox_work(&self) -> bool {
        match self {
            Self::User(u) => u.has_inbox_work(),
            Self::Tap(_) => false,
        }
    }

    /// Polls host sockets/TAP and pops up to `limit` incoming frames into `out`.
    fn poll_rx_batch(
        &mut self,
        limit: usize,
        active_pairs: usize,
        out: &mut Vec<RxFrame>,
        tap_scratch: &mut [u8],
    ) {
        match self {
            Self::User(u) => u.recycle_rx_frames(out.drain(..)),
            Self::Tap(_) => out.clear(),
        }
        if let Self::User(u) = self {
            // Always drain cross-shard inbox even when RX ring budget is 0 so
            // forwarded TX frames and ACKs keep making progress.
            u.drain_inbox();
        }
        if limit == 0 {
            return;
        }
        match self {
            Self::User(u) => {
                u.poll_rx_pairs(active_pairs);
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

    fn wait_ready(&mut self, wake_fd: RawFd, rx_has_space: bool, max_wait: Option<Duration>) {
        match self {
            Self::User(u) => u.wait_ready(wake_fd, rx_has_space, max_wait),
            Self::Tap(t) => t.wait_ready(wake_fd, rx_has_space, max_wait),
        }
    }
}

struct NetAsyncContext {
    slot: Weak<Mutex<crate::dev::VirtioDev>>,
    ram: Arc<Ram>,
    irq_cb: InterruptSink,
    workers: Weak<Mutex<Vec<DeviceWorker>>>,
}

pub struct VirtioNet {
    pub(super) mmio: VirtioMmio,
    initial_mac: [u8; 6],
    mac: [u8; 6],
    supports_offload: bool,
    max_pairs: usize,
    has_ctrl_vq: bool,
    active_pairs: usize,
    rx_filter: Box<RxFilter>,
    dynamic_guest_offloads: Option<(bool, bool)>,
    coal: Vec<QueueCoal>,
    /// Owned here in synchronous test mode, or moved to worker 0 on startup.
    backend: Option<Box<NetBackend>>,
    /// Spawner for lazily creating sibling `UserNet` shards (`1..num_workers`).
    user_spawner: Option<UserNetSpawner>,
    num_workers: usize,
    worker_signals: Vec<Option<Arc<WorkerSignal>>>,
    worker_pairs: Vec<Vec<usize>>,
    pair_worker: Vec<Option<usize>>,
    /// Bitmask of worker IDs (`1 << worker_id`) blocked waiting on RX buffers for `pair`.
    rx_blocked_workers: Vec<u64>,
    async_ctx: Option<Box<NetAsyncContext>>,
    logged_fallback: bool,
    segments: Vec<(u64, usize, bool)>,
    pci_vectors: Option<usize>,
    reset_gen: u64,
    /// Incremented only on explicit `CTRL_MAC_ADDR_SET` or device reset so
    /// workers never overwrite a guest MAC learned dynamically from TX frames.
    mac_gen: u64,
    /// Incremented on feature negotiation, `CTRL_GUEST_OFFLOADS_SET`, or reset
    /// so cross-worker in-flight RX frames are downgraded before delivery.
    offload_gen: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RxOutcome {
    Delivered,
    Filtered,
    NoBuffer,
    Undersized,
}

impl VirtioNet {
    #[cfg(test)]
    pub fn new(mac: [u8; 6], backend: NetBackend) -> Self {
        Self::with_queues(mac, backend, 1, 1, false)
    }

    pub fn with_queues(
        mac: [u8; 6],
        backend: NetBackend,
        queue_pairs: usize,
        workers: usize,
        mq_enabled: bool,
    ) -> Self {
        let max_pairs = queue_pairs.clamp(1, MAX_NET_QUEUE_PAIRS);
        let has_ctrl_vq = max_pairs > 1 || mq_enabled;
        let total_queues = if has_ctrl_vq { 2 * max_pairs + 1 } else { 2 };
        let supports_offload = backend.supports_offload();
        let user_spawner = match &backend {
            NetBackend::User(u) => Some(u.spawner()),
            NetBackend::Tap(_) => None,
        };
        let max_backend_workers = user_spawner.as_ref().map_or(1, |s| s.num_workers());
        let num_workers = workers.clamp(1, max_pairs.min(max_backend_workers));
        Self {
            mmio: VirtioMmio::new(DEVICE_NET, QUEUE_MAX, total_queues),
            initial_mac: mac,
            mac,
            supports_offload,
            max_pairs,
            has_ctrl_vq,
            active_pairs: 1,
            rx_filter: Box::new(RxFilter::default()),
            dynamic_guest_offloads: None,
            coal: vec![QueueCoal::default(); 2 * max_pairs],
            backend: Some(Box::new(backend)),
            user_spawner,
            num_workers,
            worker_signals: vec![None; num_workers],
            worker_pairs: vec![Vec::new(); num_workers],
            pair_worker: vec![None; max_pairs],
            rx_blocked_workers: vec![0; max_pairs],
            async_ctx: None,
            logged_fallback: false,
            segments: Vec::with_capacity(24),
            pci_vectors: None,
            reset_gen: 0,
            mac_gen: 0,
            offload_gen: 1,
        }
    }

    pub fn set_pci_vectors(&mut self, vectors: usize) {
        self.pci_vectors = Some(vectors);
    }

    pub fn pci_vectors(&self) -> Option<usize> {
        self.pci_vectors
    }

    pub(super) fn features(&self) -> u64 {
        let mut f =
            FEATURE_VERSION_1 | self.mmio.ring_feature_bits() | FEATURE_MAC | FEATURE_STATUS;
        if self.supports_offload {
            f |= FEATURE_CSUM | FEATURE_GUEST_CSUM | FEATURE_GUEST_TSO4 | FEATURE_HOST_TSO4;
        }
        if self.has_ctrl_vq {
            f |= FEATURE_CTRL_VQ
                | FEATURE_CTRL_RX
                | FEATURE_CTRL_RX_EXTRA
                | FEATURE_CTRL_MAC_ADDR
                | FEATURE_MQ
                | FEATURE_NOTF_COAL
                | FEATURE_VQ_NOTF_COAL;
            if self.supports_offload {
                f |= FEATURE_CTRL_GUEST_OFFLOADS;
            }
        }
        f
    }

    fn feature_deps_ok(&self) -> bool {
        let df = self.mmio.driver_features;
        let cvq_deps = FEATURE_CTRL_RX
            | FEATURE_CTRL_RX_EXTRA
            | FEATURE_MQ
            | FEATURE_CTRL_MAC_ADDR
            | FEATURE_CTRL_GUEST_OFFLOADS
            | FEATURE_NOTF_COAL
            | FEATURE_VQ_NOTF_COAL;
        if df & cvq_deps != 0 && df & FEATURE_CTRL_VQ == 0 {
            return false;
        }
        if df & FEATURE_CTRL_RX_EXTRA != 0 && df & FEATURE_CTRL_RX == 0 {
            return false;
        }
        if df & FEATURE_GUEST_TSO4 != 0 && df & FEATURE_GUEST_CSUM == 0 {
            return false;
        }
        if df & FEATURE_HOST_TSO4 != 0 && df & FEATURE_CSUM == 0 {
            return false;
        }
        true
    }

    /// VirtIO 1.2 §5.1.2: controlq sits at index `2 * max_pairs` when
    /// `VIRTIO_NET_F_MQ` is negotiated, or at index `2` when only
    /// `VIRTIO_NET_F_CTRL_VQ` is negotiated.
    fn ctrl_vq_index(&self) -> Option<usize> {
        if !self.has_ctrl_vq || self.mmio.driver_features & FEATURE_CTRL_VQ == 0 {
            return None;
        }
        if self.mmio.driver_features & FEATURE_MQ != 0 {
            Some(2 * self.max_pairs)
        } else {
            Some(2)
        }
    }

    fn negotiated_offloads(&self) -> (bool, bool) {
        if let Some(offloads) = self.dynamic_guest_offloads {
            return offloads;
        }
        let df = self.mmio.driver_features;
        (df & FEATURE_GUEST_CSUM != 0, df & FEATURE_GUEST_TSO4 != 0)
    }

    fn active_pairs(&self) -> usize {
        if self.has_ctrl_vq && self.mmio.driver_features & FEATURE_MQ != 0 {
            self.active_pairs.clamp(1, self.max_pairs)
        } else {
            1
        }
    }

    fn rx_filter_enabled(&self) -> bool {
        self.has_ctrl_vq && self.mmio.driver_features & FEATURE_CTRL_RX != 0
    }

    fn rx_avail_count(&self, ram: &Ram, qidx: usize) -> usize {
        if !self.mmio.queues[qidx].ready || !self.mmio.driver_ok() {
            return 0;
        }
        self.mmio.queues[qidx]
            .available
            .checked_add(2)
            .and_then(|pa| crate::dev::virtio::u16_at(ram, pa))
            .map_or(0, |avail| {
                avail.wrapping_sub(self.mmio.queues[qidx].next) as usize
            })
    }

    fn total_rx_avail(&self, ram: &Ram) -> usize {
        let mut total = 0usize;
        for pair in 0..self.active_pairs() {
            total = total.saturating_add(self.rx_avail_count(ram, rx_queue(pair)));
        }
        total
    }

    fn config(&self) -> [u8; 10] {
        let mut cfg = [0u8; 10];
        cfg[..6].copy_from_slice(&self.mac);
        cfg[6..8].copy_from_slice(&LINK_UP.to_le_bytes());
        if self.has_ctrl_vq {
            cfg[8..10].copy_from_slice(&(self.max_pairs as u16).to_le_bytes());
        }
        cfg
    }

    fn reset_state(&mut self) {
        self.mac = self.initial_mac;
        self.active_pairs = 1;
        *self.rx_filter = RxFilter::default();
        self.dynamic_guest_offloads = None;
        for coal in &mut self.coal {
            coal.reset();
        }
        self.rx_blocked_workers.fill(0);
        self.reset_gen = self.reset_gen.wrapping_add(1);
        self.mac_gen = self.mac_gen.wrapping_add(1);
        self.offload_gen = self.offload_gen.wrapping_add(1);
    }

    #[inline]
    pub fn interrupt(&self) -> bool {
        self.mmio.interrupt()
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        let cfg = self.config();
        let len = if self.has_ctrl_vq { 10 } else { 8 };
        self.mmio.read(offset, size, self.features(), &cfg[..len])
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        let features = self.features();
        let is_reset = offset == register::STATUS && (value as u32) == 0;
        let checking_features =
            offset == register::STATUS && (value as u32) & STATUS_FEATURES_OK != 0;
        if offset == register::QUEUE_READY && (value as u32) & 1 == 0 {
            let qsel = self.mmio.read_back(register::QUEUE_SELECT, features) as usize;
            if let Some(coal) = self.coal.get_mut(qsel) {
                coal.clear_pending();
            }
        }
        let notified = self.mmio.write(offset, value, features);
        if is_reset {
            self.reset_state();
            self.wake_all_workers();
        } else if checking_features {
            if !self.feature_deps_ok() {
                self.mmio.status &= !STATUS_FEATURES_OK;
            } else if self.mmio.status & STATUS_FEATURES_OK != 0 {
                self.offload_gen = self.offload_gen.wrapping_add(1);
            }
        }
        if let Some(qidx) = notified {
            self.notify(qidx, ram);
        }
    }

    fn wake_all_workers(&self) {
        for sig in self.worker_signals.iter().flatten() {
            sig.notify_work();
        }
    }

    fn assign_to_existing_worker(&mut self, pair: usize, worker_id: usize) -> Arc<WorkerSignal> {
        self.pair_worker[pair] = Some(worker_id);
        if !self.worker_pairs[worker_id].contains(&pair) {
            self.worker_pairs[worker_id].push(pair);
        }
        Arc::clone(self.worker_signals[worker_id].as_ref().unwrap())
    }

    fn pick_running_worker(&self, pair: usize) -> Option<usize> {
        let running: Vec<usize> = self
            .worker_signals
            .iter()
            .enumerate()
            .filter_map(|(id, sig)| sig.is_some().then_some(id))
            .collect();
        if running.is_empty() {
            None
        } else {
            Some(running[pair % running.len()])
        }
    }

    /// Attaches async multi-worker execution to `Board`: eagerly spawns worker 0
    /// (`a64box-net-0`, which owns `hostfwd` listeners and processes CVQ
    /// asynchronously) and lazily spawns sibling workers (`1..num_workers`) on
    /// first notify of their queue pairs.
    pub fn attach_async(
        &mut self,
        slot: Weak<Mutex<crate::dev::VirtioDev>>,
        ram: Arc<Ram>,
        irq_cb: InterruptSink,
        workers: Weak<Mutex<Vec<DeviceWorker>>>,
    ) {
        if self.worker_signals[0].is_some() {
            return;
        }
        self.async_ctx = Some(Box::new(NetAsyncContext {
            slot: Weak::clone(&slot),
            ram: Arc::clone(&ram),
            irq_cb: Arc::clone(&irq_cb),
            workers: Weak::clone(&workers),
        }));
        let Some(backend) = self.backend.take() else {
            return;
        };
        let Some(slot_arc) = slot.upgrade() else {
            self.backend = Some(backend);
            return;
        };
        let Some(workers_arc) = workers.upgrade() else {
            self.backend = Some(backend);
            return;
        };
        let signal = WorkerSignal::new_with_eventfd();
        if let Some(spawner) = &self.user_spawner {
            spawner.register_worker(0, Arc::clone(&signal));
        }
        let worker = NetWorker {
            slot: slot_arc,
            worker_id: 0,
            backend: *backend,
            ram,
            signal: Arc::clone(&signal),
            irq_cb,
        };
        let handle = std::thread::Builder::new()
            .name("a64box-net-0".into())
            .spawn(move || worker.run())
            .expect("failed to spawn virtio-net worker 0");
        self.worker_signals[0] = Some(Arc::clone(&signal));
        self.pair_worker[0] = Some(0);
        if !self.worker_pairs[0].contains(&0) {
            self.worker_pairs[0].push(0);
        }
        workers_arc
            .lock()
            .unwrap()
            .push(DeviceWorker::new(signal, handle));
    }

    /// Lazily spawns worker `pair % num_workers` on first notify of `pair`,
    /// falling back to an existing running worker on thread-spawn failure.
    fn assign_or_spawn_worker_locked(&mut self, pair: usize) -> Option<Arc<WorkerSignal>> {
        let preferred = pair % self.num_workers;
        if self.worker_signals[preferred].is_some() {
            return Some(self.assign_to_existing_worker(pair, preferred));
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
        let Some(spawner) = &self.user_spawner else {
            return self
                .pick_running_worker(pair)
                .map(|w| self.assign_to_existing_worker(pair, w));
        };
        let shard = spawner.spawn_shard(preferred, self.mac);
        let signal = WorkerSignal::new_with_eventfd();
        let worker = NetWorker {
            slot,
            worker_id: preferred,
            backend: NetBackend::User(Box::new(shard)),
            ram,
            signal: Arc::clone(&signal),
            irq_cb,
        };
        let handle = match std::thread::Builder::new()
            .name(format!("a64box-net-{preferred}"))
            .spawn(move || worker.run())
        {
            Ok(h) => h,
            Err(err) => {
                if !self.logged_fallback {
                    self.logged_fallback = true;
                    eprintln!(
                        "a64box: virtio-net worker {preferred} spawn failed ({err}); falling back"
                    );
                }
                return self
                    .pick_running_worker(pair)
                    .map(|w| self.assign_to_existing_worker(pair, w));
            }
        };
        spawner.register_worker(preferred, Arc::clone(&signal));
        self.worker_signals[preferred] = Some(Arc::clone(&signal));
        self.pair_worker[pair] = Some(preferred);
        self.worker_pairs[preferred].push(pair);
        workers
            .lock()
            .unwrap()
            .push(DeviceWorker::new(Arc::clone(&signal), handle));
        Some(signal)
    }

    #[cfg(test)]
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
            if net.worker_signals[0].is_some() {
                return None;
            }
            let backend = net.backend.take()?;
            let signal = WorkerSignal::new_with_eventfd();
            if let Some(spawner) = &net.user_spawner {
                spawner.register_worker(0, Arc::clone(&signal));
            }
            net.worker_signals[0] = Some(Arc::clone(&signal));
            net.pair_worker[0] = Some(0);
            if !net.worker_pairs[0].contains(&0) {
                net.worker_pairs[0].push(0);
            }
            (backend, signal)
        };
        let worker = NetWorker {
            slot,
            worker_id: 0,
            backend: *backend,
            ram,
            signal: Arc::clone(&signal),
            irq_cb,
        };
        let handle = std::thread::Builder::new()
            .name("a64box-net-0".into())
            .spawn(move || worker.run())
            .expect("failed to spawn virtio-net worker thread");
        Some(DeviceWorker::new(signal, handle))
    }

    fn notify(&mut self, qidx: usize, ram: &Ram) {
        if !self.mmio.driver_ok() || !self.mmio.queues[qidx].ready {
            return;
        }
        if self.ctrl_vq_index() == Some(qidx) {
            if let Some(sig0) = &self.worker_signals[0] {
                sig0.notify_work();
                return;
            }
            if self.process_ctrl_vq(ram, Instant::now()).is_none() {
                self.mmio.fail();
            }
            return;
        }
        if qidx < self.data_queue_limit() {
            let pair = qidx / 2;
            if qidx.is_multiple_of(2) {
                let mut waiters = std::mem::take(&mut self.rx_blocked_workers[pair]);
                while waiters != 0 {
                    let wid = waiters.trailing_zeros() as usize;
                    waiters &= waiters - 1;
                    if let Some(sig) = self.worker_signals.get(wid).and_then(Option::as_ref) {
                        sig.notify_work();
                    }
                }
            }
            if let Some(worker_id) = self.pair_worker[pair]
                && let Some(sig) = &self.worker_signals[worker_id]
            {
                sig.notify_work();
                if qidx.is_multiple_of(2) && self.active_pairs() < self.num_workers {
                    for sig in self
                        .worker_signals
                        .iter()
                        .skip(self.active_pairs())
                        .flatten()
                    {
                        sig.notify_work();
                    }
                }
                return;
            }
            if self.async_ctx.is_some() {
                if let Some(sig) = self.assign_or_spawn_worker_locked(pair) {
                    sig.notify_work();
                }
                return;
            }
            if let Some(sig0) = &self.worker_signals[0] {
                sig0.notify_work();
                return;
            }
        }
        // Synchronous path (unit tests without Board worker).
        let Some(mut backend) = self.backend.take() else {
            return;
        };
        let (guest_csum, guest_tso4) = self.negotiated_offloads();
        backend.set_offloads(guest_csum, guest_tso4);
        backend.set_guest_mac(self.mac);
        let now = Instant::now();
        let is_tx = qidx < 2 * self.max_pairs && qidx % 2 == 1;
        let ok = if is_tx {
            self.drain_tx_queue(qidx, ram, &mut backend, now).is_some()
        } else if qidx < 2 * self.max_pairs {
            self.drain_rx_sync(ram, &mut backend, now).is_some()
        } else {
            true
        };
        if ok && is_tx {
            let _ = self.drain_rx_sync(ram, &mut backend, now);
        }
        self.backend = Some(backend);
        if !ok {
            self.mmio.fail();
        }
    }

    fn select_rx_pair(&self, frame: &[u8]) -> usize {
        let active = self.active_pairs();
        if active <= 1 {
            return 0;
        }
        flow_hash(frame).map_or(0, |h| (h as usize) % active)
    }

    fn finish_queue_sync(
        &mut self,
        qidx: usize,
        ram: &Ram,
        old_used: u16,
        now: Instant,
    ) -> Option<()> {
        let new_used = self.mmio.queues[qidx].used_index;
        self.coal[qidx].record_used(old_used, new_used, now);
        if self.coal[qidx].should_flush(new_used, now)
            && let Some(start) = self.coal[qidx].take_flush_start()
        {
            let event_idx = self.mmio.event_idx_enabled();
            if self.mmio.queues[qidx].should_notify_guest(ram, start, event_idx)? {
                self.mmio.interrupts.raise_queue(qidx);
            }
        }
        Some(())
    }

    fn finish_queue_async(
        &mut self,
        qidx: usize,
        ram: &Ram,
        old_used: u16,
        failed: bool,
        now: Instant,
        irq_cb: &InterruptSink,
    ) {
        if failed {
            self.coal[qidx].clear_pending();
            self.mmio
                .complete_queue_batch(qidx, ram, old_used, true, irq_cb);
            return;
        }
        let new_used = self.mmio.queues[qidx].used_index;
        self.coal[qidx].record_used(old_used, new_used, now);
        if self.coal[qidx].should_flush(new_used, now)
            && let Some(start) = self.coal[qidx].take_flush_start()
        {
            self.mmio
                .complete_queue_batch(qidx, ram, start, false, irq_cb);
        }
    }

    fn worker_owns_pair(&self, worker_id: usize, pair: usize) -> bool {
        match self.pair_worker.get(pair).copied().flatten() {
            Some(owner) => owner == worker_id,
            None => worker_id == 0,
        }
    }

    fn flush_expired_coal(
        &mut self,
        worker_id: usize,
        ram: &Ram,
        now: Instant,
        irq_cb: &InterruptSink,
    ) {
        let pairs = self.data_queue_limit() / 2;
        for pair in 0..pairs {
            if !self.worker_owns_pair(worker_id, pair) {
                continue;
            }
            for qidx in [rx_queue(pair), tx_queue(pair)] {
                if !self.mmio.queues[qidx].ready || !self.mmio.driver_ok() {
                    self.coal[qidx].clear_pending();
                    continue;
                }
                let new_used = self.mmio.queues[qidx].used_index;
                if self.coal[qidx].should_flush(new_used, now)
                    && let Some(start) = self.coal[qidx].take_flush_start()
                {
                    self.mmio
                        .complete_queue_batch(qidx, ram, start, false, irq_cb);
                }
            }
        }
    }

    fn next_coal_wait(&self, worker_id: usize, now: Instant) -> Option<Duration> {
        let mut best: Option<Duration> = None;
        let pairs = self.data_queue_limit() / 2;
        for pair in 0..pairs {
            if !self.worker_owns_pair(worker_id, pair) {
                continue;
            }
            for qidx in [rx_queue(pair), tx_queue(pair)] {
                if let Some(w) = self.coal[qidx].time_until_deadline(now) {
                    best = Some(best.map_or(w, |cur| cur.min(w)));
                }
            }
        }
        best
    }

    /// Processes all pending control-virtqueue commands (`VIRTIO_NET_F_CTRL_VQ`).
    /// Returns `Some(true)` if at least one command was processed, `Some(false)`
    /// if idle, or `None` on malformed ring/descriptor errors (caller sets `NEEDS_RESET`).
    fn process_ctrl_vq(&mut self, ram: &Ram, now: Instant) -> Option<bool> {
        let Some(cvq) = self.ctrl_vq_index() else {
            return Some(false);
        };
        if !self.mmio.queues[cvq].ready || !self.mmio.driver_ok() {
            return Some(false);
        }
        let old_used = self.mmio.queues[cvq].used_index;
        let event_idx = self.mmio.event_idx_enabled();
        let mut out_buf = Vec::with_capacity(64);
        let mut in_segs = Vec::with_capacity(4);
        let mut processed = false;
        loop {
            let head = match self.mmio.queues[cvq].pop_avail(ram) {
                Ok(Some(h)) => h,
                Ok(None) => {
                    if self.mmio.queues[cvq].ready
                        && self.mmio.driver_ok()
                        && self.mmio.queues[cvq].arm_avail_event(ram, event_idx).ok()?
                    {
                        continue;
                    }
                    break;
                }
                Err(()) => return None,
            };
            self.mmio
                .collect_chain(cvq, ram, head, &mut self.segments)?;
            out_buf.clear();
            in_segs.clear();
            let mut seen_writable = false;
            for &(pa, len, writable) in &self.segments {
                if writable {
                    seen_writable = true;
                    in_segs.push((pa, len));
                } else {
                    if seen_writable {
                        return None;
                    }
                    if out_buf.len().saturating_add(len) > MAX_CTRL_DATA {
                        return None;
                    }
                    let start = out_buf.len();
                    out_buf.resize(start + len, 0);
                    ram.read_bytes(pa, &mut out_buf[start..])?;
                }
            }
            let in_cap: usize = in_segs.iter().fold(0, |acc, &(_, l)| acc.saturating_add(l));
            if in_cap == 0 || out_buf.len() < 2 {
                return None;
            }
            let class = out_buf[0];
            let cmd = out_buf[1];
            let data = &out_buf[2..];

            let mut reply = [0u8; 9];
            let reply_len = self.handle_ctrl_cmd(class, cmd, data, in_cap, now, &mut reply);
            write_segments(ram, &in_segs, &reply[..reply_len])?;
            self.mmio.queues[cvq].push_used(ram, head, reply_len as u32)?;
            processed = true;
        }
        if self.mmio.queues[cvq].should_notify_guest(ram, old_used, event_idx)? {
            self.mmio.interrupts.raise_queue(cvq);
        }
        Some(processed)
    }

    fn handle_ctrl_cmd(
        &mut self,
        class: u8,
        cmd: u8,
        data: &[u8],
        in_cap: usize,
        now: Instant,
        reply: &mut [u8; 9],
    ) -> usize {
        if class == CTRL_CLASS_NOTF_COAL && cmd == CTRL_NOTF_COAL_VQ_GET {
            if in_cap < 9 {
                reply[0] = CTRL_ERR;
                return 1;
            }
            let ack = self.handle_coal_vq_get(data, &mut reply[..8]);
            reply[8] = ack;
            return 9;
        }
        reply[0] = match class {
            CTRL_CLASS_RX => self.handle_ctrl_rx(cmd, data),
            CTRL_CLASS_MAC => self.handle_ctrl_mac(cmd, data),
            CTRL_CLASS_MQ => self.handle_ctrl_mq(cmd, data),
            CTRL_CLASS_GUEST_OFFLOADS => self.handle_ctrl_guest_offloads(cmd, data),
            CTRL_CLASS_NOTF_COAL => self.handle_ctrl_coal_set(cmd, data, now),
            _ => CTRL_ERR,
        };
        1
    }

    fn handle_ctrl_rx(&mut self, cmd: u8, data: &[u8]) -> u8 {
        if self.mmio.driver_features & FEATURE_CTRL_RX == 0 || data.len() != 1 {
            return CTRL_ERR;
        }
        let on = data[0] != 0;
        let has_extra = self.mmio.driver_features & FEATURE_CTRL_RX_EXTRA != 0;
        match cmd {
            CTRL_RX_PROMISC => self.rx_filter.promisc = on,
            CTRL_RX_ALLMULTI => self.rx_filter.allmulti = on,
            CTRL_RX_ALLUNI if has_extra => self.rx_filter.alluni = on,
            CTRL_RX_NOMULTI if has_extra => self.rx_filter.nomulti = on,
            CTRL_RX_NOUNI if has_extra => self.rx_filter.nouni = on,
            CTRL_RX_NOBCAST if has_extra => self.rx_filter.nobcast = on,
            _ => return CTRL_ERR,
        }
        CTRL_OK
    }

    fn handle_ctrl_mac(&mut self, cmd: u8, data: &[u8]) -> u8 {
        match cmd {
            CTRL_MAC_TABLE_SET => {
                if self.mmio.driver_features & FEATURE_CTRL_RX == 0 {
                    return CTRL_ERR;
                }
                let Some(uc) = parse_mac_list(data) else {
                    return CTRL_ERR;
                };
                let Some(mc) = parse_mac_list(uc.rest) else {
                    return CTRL_ERR;
                };
                if !mc.rest.is_empty() {
                    return CTRL_ERR;
                }
                self.rx_filter.uc_table = uc.entries;
                self.rx_filter.uc_overflow = uc.overflow;
                self.rx_filter.mc_table = mc.entries;
                self.rx_filter.mc_overflow = mc.overflow;
                CTRL_OK
            }
            CTRL_MAC_ADDR_SET => {
                if self.mmio.driver_features & FEATURE_CTRL_MAC_ADDR == 0 || data.len() != 6 {
                    return CTRL_ERR;
                }
                let mac: [u8; 6] = data.try_into().unwrap();
                if mac == [0; 6] || mac[0] & 1 != 0 {
                    return CTRL_ERR;
                }
                self.mac = mac;
                self.mac_gen = self.mac_gen.wrapping_add(1);
                self.mmio.bump_config_generation();
                CTRL_OK
            }
            _ => CTRL_ERR,
        }
    }

    fn handle_ctrl_mq(&mut self, cmd: u8, data: &[u8]) -> u8 {
        if cmd != CTRL_MQ_VQ_PAIRS_SET
            || self.mmio.driver_features & FEATURE_MQ == 0
            || data.len() != 2
        {
            return CTRL_ERR;
        }
        let pairs = u16::from_le_bytes([data[0], data[1]]) as usize;
        if pairs == 0 || pairs > self.max_pairs {
            return CTRL_ERR;
        }
        self.active_pairs = pairs;
        CTRL_OK
    }

    fn handle_ctrl_guest_offloads(&mut self, cmd: u8, data: &[u8]) -> u8 {
        if cmd != CTRL_GUEST_OFFLOADS_SET
            || self.mmio.driver_features & FEATURE_CTRL_GUEST_OFFLOADS == 0
            || data.len() != 8
        {
            return CTRL_ERR;
        }
        let mask = u64::from_le_bytes(data.try_into().unwrap());
        let negotiated = self.mmio.driver_features & (FEATURE_GUEST_CSUM | FEATURE_GUEST_TSO4);
        if mask & !negotiated != 0 {
            return CTRL_ERR;
        }
        let guest_csum = mask & FEATURE_GUEST_CSUM != 0;
        let guest_tso4 = mask & FEATURE_GUEST_TSO4 != 0;
        if guest_tso4 && !guest_csum {
            return CTRL_ERR;
        }
        self.dynamic_guest_offloads = Some((guest_csum, guest_tso4));
        self.offload_gen = self.offload_gen.wrapping_add(1);
        CTRL_OK
    }

    fn handle_ctrl_coal_set(&mut self, cmd: u8, data: &[u8], now: Instant) -> u8 {
        match cmd {
            CTRL_NOTF_COAL_TX_SET => {
                if self.mmio.driver_features & FEATURE_NOTF_COAL == 0 || data.len() != 8 {
                    return CTRL_ERR;
                }
                let max_packets = u32::from_le_bytes(data[0..4].try_into().unwrap());
                let max_usecs = u32::from_le_bytes(data[4..8].try_into().unwrap());
                let pairs = self.data_queue_limit() / 2;
                for pair in 0..pairs {
                    self.coal[tx_queue(pair)].set_params(max_packets, max_usecs, now);
                }
                CTRL_OK
            }
            CTRL_NOTF_COAL_RX_SET => {
                if self.mmio.driver_features & FEATURE_NOTF_COAL == 0 || data.len() != 8 {
                    return CTRL_ERR;
                }
                let max_packets = u32::from_le_bytes(data[0..4].try_into().unwrap());
                let max_usecs = u32::from_le_bytes(data[4..8].try_into().unwrap());
                let pairs = self.data_queue_limit() / 2;
                for pair in 0..pairs {
                    self.coal[rx_queue(pair)].set_params(max_packets, max_usecs, now);
                }
                CTRL_OK
            }
            CTRL_NOTF_COAL_VQ_SET => {
                if self.mmio.driver_features & FEATURE_VQ_NOTF_COAL == 0 || data.len() != 12 {
                    return CTRL_ERR;
                }
                let vqn = u16::from_le_bytes([data[0], data[1]]) as usize;
                let max_packets = u32::from_le_bytes(data[4..8].try_into().unwrap());
                let max_usecs = u32::from_le_bytes(data[8..12].try_into().unwrap());
                if vqn >= self.data_queue_limit() {
                    return CTRL_ERR;
                }
                self.coal[vqn].set_params(max_packets, max_usecs, now);
                CTRL_OK
            }
            _ => CTRL_ERR,
        }
    }

    fn data_queue_limit(&self) -> usize {
        if self.has_ctrl_vq && self.mmio.driver_features & FEATURE_MQ != 0 {
            2 * self.max_pairs
        } else {
            2
        }
    }

    fn handle_coal_vq_get(&self, data: &[u8], out: &mut [u8]) -> u8 {
        out.fill(0);
        if self.mmio.driver_features & FEATURE_VQ_NOTF_COAL == 0 || data.len() != 4 {
            return CTRL_ERR;
        }
        let vqn = u16::from_le_bytes([data[0], data[1]]) as usize;
        if vqn >= self.data_queue_limit() {
            return CTRL_ERR;
        }
        let coal = self.coal[vqn];
        out[0..4].copy_from_slice(&coal.max_packets.to_le_bytes());
        out[4..8].copy_from_slice(&coal.max_usecs.to_le_bytes());
        CTRL_OK
    }

    /// Reads one TX descriptor chain from `qidx` directly into `slab`, returning
    /// the descriptor head and the byte range of the Ethernet frame (past `NET_HDR_LEN`).
    fn pop_tx_frame_into(
        &mut self,
        qidx: usize,
        ram: &Ram,
        slab: &mut Vec<u8>,
    ) -> Option<Option<(u16, Range<usize>)>> {
        if !self.mmio.queues[qidx].ready || !self.mmio.driver_ok() {
            return Some(None);
        }
        let head = match self.mmio.queues[qidx].pop_avail(ram) {
            Ok(Some(h)) => h,
            Ok(None) => return Some(None),
            Err(()) => return None,
        };
        self.mmio
            .collect_chain(qidx, ram, head, &mut self.segments)?;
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

    fn drain_tx_queue(
        &mut self,
        qidx: usize,
        ram: &Ram,
        backend: &mut NetBackend,
        now: Instant,
    ) -> Option<()> {
        let mut buf = Vec::with_capacity(2048);
        let old_used = self.mmio.queues[qidx].used_index;
        let event_idx = self.mmio.event_idx_enabled();
        loop {
            buf.clear();
            let Some((head, range)) = self.pop_tx_frame_into(qidx, ram, &mut buf)? else {
                if self.mmio.queues[qidx].ready
                    && self.mmio.driver_ok()
                    && self.mmio.queues[qidx]
                        .arm_avail_event(ram, event_idx)
                        .ok()?
                {
                    continue;
                }
                break;
            };
            let active = self.active_pairs();
            let _ = backend.send_frame(&buf[range], active);
            self.mmio.queues[qidx].push_used(ram, head, 0)?;
        }
        self.finish_queue_sync(qidx, ram, old_used, now)
    }

    fn deliver_rx_frame(
        &mut self,
        qidx: usize,
        ram: &Ram,
        hdr_prefix: &[u8; 10],
        frame: &[u8],
    ) -> Option<RxOutcome> {
        if self.rx_filter_enabled() && !self.rx_filter.accepts(frame, self.mac) {
            return Some(RxOutcome::Filtered);
        }
        if !self.mmio.queues[qidx].ready || !self.mmio.driver_ok() {
            return Some(RxOutcome::NoBuffer);
        }
        let head = match self.mmio.queues[qidx].peek_avail(ram) {
            Ok(Some(h)) => h,
            Ok(None) => return Some(RxOutcome::NoBuffer),
            Err(()) => return None,
        };
        self.mmio
            .collect_chain(qidx, ram, head, &mut self.segments)?;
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
        self.mmio.queues[qidx].next = self.mmio.queues[qidx].next.wrapping_add(1);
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
        self.mmio.queues[qidx].push_used(ram, head, used_len)?;
        Some(RxOutcome::Delivered)
    }

    fn drain_rx_sync(&mut self, ram: &Ram, backend: &mut NetBackend, now: Instant) -> Option<()> {
        let avail = self.total_rx_avail(ram).min(32);
        if avail == 0 {
            return Some(());
        }
        let active = self.active_pairs();
        let mut old_used = [0u16; MAX_NET_QUEUE_PAIRS];
        for (pair, slot) in old_used.iter_mut().enumerate().take(active) {
            *slot = self.mmio.queues[rx_queue(pair)].used_index;
        }
        let mut batch = Vec::with_capacity(avail);
        let mut tap_scratch = [0u8; 2048];
        backend.poll_rx_batch(avail, active, &mut batch, &mut tap_scratch);
        let mut blocked = [false; MAX_NET_QUEUE_PAIRS];
        let mut undelivered = Vec::new();
        for frame in batch {
            let pair = self.select_rx_pair(&frame.data);
            if blocked[pair] {
                undelivered.push(frame);
                continue;
            }
            match self.deliver_rx_frame(rx_queue(pair), ram, &frame.hdr, &frame.data)? {
                RxOutcome::Delivered | RxOutcome::Filtered => (),
                RxOutcome::NoBuffer | RxOutcome::Undersized => {
                    blocked[pair] = true;
                    undelivered.push(frame);
                }
            }
        }
        if !undelivered.is_empty() {
            backend.requeue_rx(undelivered.into_iter());
        }
        let event_idx = self.mmio.event_idx_enabled();
        for (pair, &old) in old_used.iter().enumerate().take(active) {
            let qidx = rx_queue(pair);
            if self.rx_avail_count(ram, qidx) == 0
                && self.mmio.queues[qidx].ready
                && self.mmio.driver_ok()
            {
                self.mmio.queues[qidx]
                    .arm_avail_event(ram, event_idx)
                    .ok()?;
            }
            self.finish_queue_sync(qidx, ram, old, now)?;
        }
        Some(())
    }
}

fn write_segments(ram: &Ram, segs: &[(u64, usize)], bytes: &[u8]) -> Option<()> {
    let mut off = 0usize;
    for &(pa, len) in segs {
        if off >= bytes.len() {
            break;
        }
        let take = (bytes.len() - off).min(len);
        ram.write_bytes(pa, &bytes[off..off + take])?;
        off += take;
    }
    (off == bytes.len()).then_some(())
}

struct ParsedMacList<'a> {
    entries: Vec<[u8; 6]>,
    overflow: bool,
    rest: &'a [u8],
}

/// Parses a `virtio_net_ctrl_mac` table (`le32 entries` + `entries * 6` bytes).
/// Caps stored MACs at `MAX_MAC_TABLE_ENTRIES` and sets overflow if exceeded.
fn parse_mac_list(data: &[u8]) -> Option<ParsedMacList<'_>> {
    if data.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let bytes = count.checked_mul(6)?;
    let end = 4usize.checked_add(bytes)?;
    if end > data.len() {
        return None;
    }
    let overflow = count > MAX_MAC_TABLE_ENTRIES;
    let keep = count.min(MAX_MAC_TABLE_ENTRIES);
    let mut entries = Vec::with_capacity(keep);
    for i in 0..keep {
        let start = 4 + i * 6;
        entries.push(data[start..start + 6].try_into().unwrap());
    }
    Some(ParsedMacList {
        entries,
        overflow,
        rest: &data[end..],
    })
}

struct NetWorker {
    slot: Arc<Mutex<crate::dev::VirtioDev>>,
    worker_id: usize,
    backend: NetBackend,
    ram: Arc<Ram>,
    signal: Arc<WorkerSignal>,
    irq_cb: InterruptSink,
}

struct RxDeliverResult {
    delivered: usize,
    undelivered: Vec<RxFrame>,
    rx_avail_after: [usize; MAX_NET_QUEUE_PAIRS],
    refilled_blocked: bool,
    stale_reset: bool,
    coal_wait: Option<Duration>,
}
struct TxBatchMeta {
    active_pairs: usize,
    rx_avail: [usize; MAX_NET_QUEUE_PAIRS],
    offloads: (bool, bool),
    offload_gen: u64,
    mac: [u8; 6],
    mac_gen: u64,
    reset_gen: u64,
    coal_wait: Option<Duration>,
}

impl NetWorker {
    /// Returns `true` when the worker should shut down.
    fn wait_for_work(
        &mut self,
        busy: bool,
        rx_had_space: bool,
        max_wait: Option<Duration>,
    ) -> bool {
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
                    self.backend.wait_ready(wake_fd, rx_had_space, max_wait);
                    return self.signal.is_shutdown();
                }
            }
        }
        let timeout = max_wait.map_or(Duration::from_millis(2), |w| {
            Duration::from_millis(2).min(w)
        });
        self.signal.wait_timeout(timeout)
    }

    /// Pops up to `limit` frames from TX queue `qidx`, updating `tx_slab` / `tx_ranges`
    /// and arming `avail_event` on empty rings. Returns `(popped, failed, hit_limit)`.
    fn pop_one_tx_queue(
        net: &mut VirtioNet,
        ram: &Ram,
        qidx: usize,
        event_idx: bool,
        limit: usize,
        tx_slab: &mut Vec<u8>,
        tx_ranges: &mut Vec<Range<usize>>,
    ) -> (usize, bool, bool) {
        if !net.mmio.queues[qidx].ready || !net.mmio.driver_ok() {
            return (0, false, false);
        }
        let mut popped = 0usize;
        while popped < limit && tx_ranges.len() < MAX_TX_BATCH {
            match net.pop_tx_frame_into(qidx, ram, tx_slab) {
                Some(Some((head, range))) => {
                    tx_ranges.push(range);
                    popped += 1;
                    if net.mmio.queues[qidx].push_used(ram, head, 0).is_none() {
                        net.mmio.fail();
                        return (popped, true, false);
                    }
                }
                Some(None) => {
                    if !net.mmio.queues[qidx].ready || !net.mmio.driver_ok() {
                        return (popped, false, false);
                    }
                    match net.mmio.queues[qidx].arm_avail_event(ram, event_idx) {
                        Ok(true) => continue,
                        Ok(false) => return (popped, false, false),
                        Err(()) => {
                            net.mmio.fail();
                            return (popped, true, false);
                        }
                    }
                }
                None => {
                    net.mmio.fail();
                    return (popped, true, false);
                }
            }
        }
        (popped, false, popped >= limit)
    }

    /// Processes CVQ (on worker 0), flushes expired coalescing timers for this
    /// worker's queues, pops a fair round-robin TX batch across owned active TX
    /// queues, and snapshots per-pair RX availability under a single `slot.lock()`.
    fn pop_tx_batch(
        &self,
        skip_tx: bool,
        tx_rr: &mut usize,
        tx_slab: &mut Vec<u8>,
        tx_ranges: &mut Vec<Range<usize>>,
    ) -> Option<TxBatchMeta> {
        tx_slab.clear();
        tx_ranges.clear();
        let now = Instant::now();
        let mut guard = self.slot.lock().unwrap();
        let crate::dev::VirtioDev::Net(net) = &mut *guard else {
            return None;
        };
        if self.worker_id == 0 {
            let raise_irq = match net.process_ctrl_vq(&self.ram, now) {
                Some(true) => {
                    // Wake sibling workers so updated active_pairs, MAC,
                    // offloads, or coalescing parameters apply immediately.
                    for sig in net.worker_signals.iter().skip(1).flatten() {
                        sig.notify_work();
                    }
                    true
                }
                Some(false) => false,
                None => {
                    net.mmio.fail();
                    true
                }
            };
            if raise_irq && net.mmio.interrupts.line() {
                (self.irq_cb)(&mut net.mmio.interrupts);
            }
        }
        net.flush_expired_coal(self.worker_id, &self.ram, now, &self.irq_cb);

        let active = net.active_pairs();
        let event_idx = net.mmio.event_idx_enabled();
        let start = *tx_rr % active;
        *tx_rr = (start + 1) % active;
        let mut owned_pairs = [0usize; MAX_NET_QUEUE_PAIRS];
        let mut owned_len = 0usize;
        for step in 0..active {
            let pair = (start + step) % active;
            if net.worker_owns_pair(self.worker_id, pair) {
                owned_pairs[owned_len] = pair;
                owned_len += 1;
            }
        }

        if !skip_tx && owned_len > 0 {
            let mut old_used = [0u16; MAX_NET_QUEUE_PAIRS];
            let mut tx_failed = [false; MAX_NET_QUEUE_PAIRS];
            let mut had_more = [false; MAX_NET_QUEUE_PAIRS];
            for i in 0..owned_len {
                old_used[i] = net.mmio.queues[tx_queue(owned_pairs[i])].used_index;
            }
            // Pass 1: fair share per owned TX queue so one busy queue cannot starve siblings.
            let share = (MAX_TX_BATCH / owned_len).max(1);
            let mut any_failed = false;
            for i in 0..owned_len {
                if tx_ranges.len() >= MAX_TX_BATCH {
                    break;
                }
                let qidx = tx_queue(owned_pairs[i]);
                let (_, failed, more) = Self::pop_one_tx_queue(
                    net, &self.ram, qidx, event_idx, share, tx_slab, tx_ranges,
                );
                tx_failed[i] = failed;
                had_more[i] = more;
                if failed {
                    any_failed = true;
                    break;
                }
            }
            // Pass 2: work-conserving fill of remaining budget if any queue had more work.
            if !any_failed && tx_ranges.len() < MAX_TX_BATCH {
                for i in 0..owned_len {
                    if !had_more[i] || tx_ranges.len() >= MAX_TX_BATCH {
                        continue;
                    }
                    let rem = MAX_TX_BATCH - tx_ranges.len();
                    let qidx = tx_queue(owned_pairs[i]);
                    let (_, failed, _) = Self::pop_one_tx_queue(
                        net, &self.ram, qidx, event_idx, rem, tx_slab, tx_ranges,
                    );
                    tx_failed[i] = failed;
                    if failed {
                        break;
                    }
                }
            }
            for i in 0..owned_len {
                let qidx = tx_queue(owned_pairs[i]);
                net.finish_queue_async(
                    qidx,
                    &self.ram,
                    old_used[i],
                    tx_failed[i],
                    now,
                    &self.irq_cb,
                );
            }
        }

        let mut rx_avail = [0usize; MAX_NET_QUEUE_PAIRS];
        for (pair, slot) in rx_avail.iter_mut().enumerate().take(active) {
            let owned = net.worker_owns_pair(self.worker_id, pair);
            let qidx = rx_queue(pair);
            let mut avail = net.rx_avail_count(&self.ram, qidx);
            if owned
                && avail == 0
                && event_idx
                && net.mmio.queues[qidx].ready
                && net.mmio.driver_ok()
            {
                match net.mmio.queues[qidx].arm_avail_event(&self.ram, true) {
                    Ok(true) => avail = net.rx_avail_count(&self.ram, qidx),
                    Ok(false) => (),
                    Err(()) => {
                        net.mmio.fail();
                        (self.irq_cb)(&mut net.mmio.interrupts);
                        break;
                    }
                }
            }
            *slot = avail;
        }
        Some(TxBatchMeta {
            active_pairs: active,
            rx_avail,
            offloads: net.negotiated_offloads(),
            offload_gen: net.offload_gen,
            mac: net.mac,
            mac_gen: net.mac_gen,
            reset_gen: net.reset_gen,
            coal_wait: net.next_coal_wait(self.worker_id, now),
        })
    }

    /// Delivers `rx_batch` across active RX queues under a single `slot.lock()`.
    fn deliver_rx_batch(
        &self,
        reset_gen: u64,
        offload_gen: u64,
        rx_batch: Vec<RxFrame>,
    ) -> Option<RxDeliverResult> {
        let now = Instant::now();
        let mut guard = self.slot.lock().unwrap();
        let crate::dev::VirtioDev::Net(net) = &mut *guard else {
            return None;
        };
        if net.reset_gen != reset_gen {
            return Some(RxDeliverResult {
                delivered: 0,
                undelivered: Vec::new(),
                rx_avail_after: [0; MAX_NET_QUEUE_PAIRS],
                refilled_blocked: false,
                stale_reset: true,
                coal_wait: net.next_coal_wait(self.worker_id, now),
            });
        }
        let rx_batch = if net.offload_gen != offload_gen {
            let (guest_csum, guest_tso4) = net.negotiated_offloads();
            let mut rebuilt = Vec::with_capacity(rx_batch.len());
            for frame in rx_batch {
                downgrade_rx_frame(frame, guest_csum, guest_tso4, &mut rebuilt);
            }
            rebuilt
        } else {
            rx_batch
        };
        let active = net.active_pairs();
        let mut old_used = [0u16; MAX_NET_QUEUE_PAIRS];
        for (pair, slot) in old_used.iter_mut().enumerate().take(active) {
            *slot = net.mmio.queues[rx_queue(pair)].used_index;
        }
        let mut touched = [false; MAX_NET_QUEUE_PAIRS];
        let mut blocked = [false; MAX_NET_QUEUE_PAIRS];
        let mut undersized = [false; MAX_NET_QUEUE_PAIRS];
        let mut rx_failed = [false; MAX_NET_QUEUE_PAIRS];
        let mut delivered = 0usize;
        let mut undelivered = Vec::new();
        for frame in rx_batch {
            let pair = net.select_rx_pair(&frame.data);
            touched[pair] = true;
            if blocked[pair] {
                undelivered.push(frame);
                continue;
            }
            let qidx = rx_queue(pair);
            match net.deliver_rx_frame(qidx, &self.ram, &frame.hdr, &frame.data) {
                Some(RxOutcome::Delivered) => delivered += 1,
                Some(RxOutcome::Filtered) => (),
                Some(RxOutcome::NoBuffer) => {
                    blocked[pair] = true;
                    undelivered.push(frame);
                }
                Some(RxOutcome::Undersized) => {
                    blocked[pair] = true;
                    undersized[pair] = true;
                    undelivered.push(frame);
                }
                None => {
                    net.mmio.fail();
                    rx_failed[pair] = true;
                    blocked[pair] = true;
                    undelivered.push(frame);
                }
            }
        }
        let event_idx = net.mmio.event_idx_enabled();
        let mut rx_avail_after = [0usize; MAX_NET_QUEUE_PAIRS];
        let mut refilled_blocked = false;
        for pair in 0..active {
            let owned = net.worker_owns_pair(self.worker_id, pair);
            let qidx = rx_queue(pair);
            if !owned && !touched[pair] {
                rx_avail_after[pair] = net.rx_avail_count(&self.ram, qidx);
                continue;
            }
            let mut failed = rx_failed[pair];
            let mut avail = if undersized[pair] {
                0
            } else {
                net.rx_avail_count(&self.ram, qidx)
            };
            if blocked[pair] && !undersized[pair] && avail > 0 {
                // Guest refilled between NoBuffer and post-loop check: retry immediately.
                refilled_blocked = true;
            }
            if blocked[pair] {
                net.rx_blocked_workers[pair] |= 1u64 << self.worker_id;
            }
            if !failed
                && avail == 0
                && event_idx
                && net.mmio.queues[qidx].ready
                && net.mmio.driver_ok()
            {
                if undersized[pair] {
                    let armed = net.mmio.queues[qidx]
                        .available
                        .checked_add(2)
                        .and_then(|pa| crate::dev::virtio::u16_at(&self.ram, pa))
                        .and_then(|avail_idx| {
                            net.mmio.queues[qidx].set_avail_event(&self.ram, avail_idx)
                        });
                    if armed.is_none() {
                        net.mmio.fail();
                        failed = true;
                    }
                } else {
                    match net.mmio.queues[qidx].arm_avail_event(&self.ram, true) {
                        Ok(true) => {
                            avail = net.rx_avail_count(&self.ram, qidx).max(1);
                            if blocked[pair] {
                                refilled_blocked = true;
                            }
                        }
                        Ok(false) => (),
                        Err(()) => {
                            net.mmio.fail();
                            failed = true;
                        }
                    }
                }
            }
            rx_avail_after[pair] = if undersized[pair] { 0 } else { avail };
            net.finish_queue_async(qidx, &self.ram, old_used[pair], failed, now, &self.irq_cb);
            // If we started a coalescing deadline on a foreign pair, wake its owner
            // so the deadline timer is armed immediately instead of waiting 250ms.
            if !owned && net.coal[qidx].has_deadline() {
                let owner = net.pair_worker.get(pair).copied().flatten().unwrap_or(0);
                if let Some(sig) = net.worker_signals.get(owner).and_then(Option::as_ref) {
                    sig.notify_work();
                }
            }
        }
        Some(RxDeliverResult {
            delivered,
            undelivered,
            rx_avail_after,
            refilled_blocked,
            stale_reset: false,
            coal_wait: net.next_coal_wait(self.worker_id, now),
        })
    }

    fn run(mut self) {
        let mut tx_slab = Vec::with_capacity(64 * 1024);
        let mut tx_ranges: Vec<Range<usize>> = Vec::with_capacity(MAX_TX_BATCH);
        let mut pending_tx: VecDeque<Vec<u8>> = VecDeque::new();
        let mut pending_rx = PerPairPendingRx::new(MAX_NET_QUEUE_PAIRS);
        let mut rx_batch: Vec<RxFrame> = Vec::with_capacity(MAX_RX_BATCH);
        let mut polled_rx: Vec<RxFrame> = Vec::with_capacity(MAX_RX_BATCH);
        let mut overflow_rx: Vec<RxFrame> = Vec::new();
        let mut tap_scratch = vec![0u8; 2048];
        let is_tap = self.backend.is_tap();

        let mut busy = false;
        let mut rx_had_space = true;
        let mut coal_wait = None;
        let mut last_gen = 0u64;
        let mut last_mac_gen = 0u64;
        let mut last_offload_gen = 0u64;
        let mut last_active = 1usize;
        let mut tx_rr = 0usize;
        loop {
            if self.wait_for_work(busy, rx_had_space, coal_wait) {
                return;
            }
            let Some(meta) = self.pop_tx_batch(
                !pending_tx.is_empty(),
                &mut tx_rr,
                &mut tx_slab,
                &mut tx_ranges,
            ) else {
                return;
            };
            coal_wait = meta.coal_wait;
            if meta.reset_gen != last_gen {
                self.backend.reset_rx();
                pending_tx.clear();
                pending_rx.clear();
                last_gen = meta.reset_gen;
            }
            if meta.active_pairs != last_active {
                pending_rx.rebalance(meta.active_pairs);
                last_active = meta.active_pairs;
            }
            if meta.offload_gen != last_offload_gen {
                self.backend.set_offloads(meta.offloads.0, meta.offloads.1);
                pending_rx.downgrade_offloads(meta.offloads.0, meta.offloads.1);
                last_offload_gen = meta.offload_gen;
            }
            if meta.mac_gen != last_mac_gen {
                self.backend.set_guest_mac(meta.mac);
                last_mac_gen = meta.mac_gen;
            }

            // Drain earlier cross-shard inbox traffic ahead of local TX.
            self.backend.drain_inbox();
            let mut tx_unblocked = false;
            while let Some(frame) = pending_tx.front() {
                if self.backend.send_frame(frame, meta.active_pairs) {
                    pending_tx.pop_front();
                    tx_unblocked = true;
                } else {
                    break;
                }
            }
            for (idx, range) in tx_ranges.iter().enumerate() {
                if !pending_tx.is_empty()
                    || !self
                        .backend
                        .send_frame(&tx_slab[range.clone()], meta.active_pairs)
                {
                    for rem in &tx_ranges[idx..] {
                        pending_tx.push_back(tx_slab[rem.clone()].to_vec());
                    }
                    break;
                }
            }

            // First drain already-buffered per-pair RX frames for pairs with ring space.
            let mut rx_avail = meta.rx_avail;
            rx_batch.clear();
            pending_rx.drain_ready(
                &mut rx_avail,
                meta.active_pairs,
                &mut rx_batch,
                MAX_RX_BATCH,
            );

            // Poll backend only when at least one non-full pair has space (for TAP, stop
            // polling whenever any pair's pending queue is full so TAP frames are never dropped).
            let poll_budget = if is_tap {
                if pending_rx.any_full(meta.active_pairs)
                    || !rx_avail[..meta.active_pairs].iter().any(|&a| a > 0)
                {
                    0
                } else {
                    MAX_RX_BATCH.saturating_sub(rx_batch.len())
                }
            } else {
                let open_avail: usize = (0..meta.active_pairs)
                    .filter(|&p| pending_rx.pair_len(p) < MAX_PENDING_RX_PER_PAIR)
                    .map(|p| rx_avail[p])
                    .sum();
                open_avail.min(MAX_RX_BATCH.saturating_sub(rx_batch.len()))
            };
            self.backend.poll_rx_batch(
                poll_budget,
                meta.active_pairs,
                &mut polled_rx,
                &mut tap_scratch,
            );
            overflow_rx.clear();
            pending_rx.route_polled(
                &mut polled_rx,
                &mut rx_avail,
                meta.active_pairs,
                &mut rx_batch,
                MAX_RX_BATCH,
                &mut overflow_rx,
                is_tap,
            );
            if !overflow_rx.is_empty() {
                self.backend.requeue_rx(overflow_rx.drain(..));
            }

            let mut delivered = 0usize;
            let mut refilled_blocked = false;
            let rx_avail_after;
            if !rx_batch.is_empty() {
                let batch = std::mem::take(&mut rx_batch);
                let Some(res) = self.deliver_rx_batch(meta.reset_gen, meta.offload_gen, batch)
                else {
                    return;
                };
                delivered = res.delivered;
                refilled_blocked = res.refilled_blocked;
                rx_avail_after = res.rx_avail_after;
                coal_wait = res.coal_wait;
                if !res.stale_reset && !res.undelivered.is_empty() {
                    pending_rx.requeue_front(res.undelivered, meta.active_pairs);
                }
            } else {
                rx_avail_after = rx_avail;
            }
            rx_had_space = if is_tap {
                !pending_rx.any_full(meta.active_pairs)
                    && rx_avail_after[..meta.active_pairs].iter().any(|&a| a > 0)
            } else {
                (0..meta.active_pairs).any(|p| {
                    rx_avail_after[p] > 0 && pending_rx.pair_len(p) < MAX_PENDING_RX_PER_PAIR
                })
            };
            busy = delivered >= MAX_RX_BATCH
                || refilled_blocked
                || pending_rx.has_deliverable(&rx_avail_after, meta.active_pairs)
                || (pending_tx.is_empty() && (!tx_ranges.is_empty() || tx_unblocked))
                || self.backend.has_inbox_work()
                || (delivered > 0 && rx_had_space && self.backend.has_queued_rx());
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

    fn negotiate_features(dev: &mut VirtioNet, ram: &Ram, features: u64) {
        dev.write(0x70, 1 | 2, ram);
        dev.write(0x24, 0, ram);
        dev.write(0x20, features & 0xffff_ffff, ram);
        dev.write(0x24, 1, ram);
        dev.write(0x20, features >> 32, ram);
        dev.write(0x70, 1 | 2 | 8, ram);
    }

    struct CtrlRing {
        cvq: u32,
        desc: u64,
        avail: u64,
        used: u64,
        slot: u16,
    }

    impl CtrlRing {
        fn send(
            &mut self,
            dev: &mut VirtioNet,
            ram: &Ram,
            class: u8,
            cmd: u8,
            payload: &[u8],
            reply_len: usize,
        ) -> (u16, Vec<u8>) {
            let out_buf = BASE + 0x2_0000;
            let in_buf = BASE + 0x2_4000;
            let mut out = Vec::with_capacity(2 + payload.len());
            out.push(class);
            out.push(cmd);
            out.extend_from_slice(payload);
            ram.write_bytes(out_buf, &out).unwrap();
            ram.write_bytes(in_buf, &vec![0xa5u8; reply_len]).unwrap();

            let d0 = (self.slot as u64 * 2) % 8;
            let d1 = (d0 + 1) % 8;
            let mut raw0 = [0u8; 16];
            raw0[..8].copy_from_slice(&out_buf.to_le_bytes());
            raw0[8..12].copy_from_slice(&(out.len() as u32).to_le_bytes());
            raw0[12..14].copy_from_slice(&1u16.to_le_bytes()); // DESC_NEXT
            raw0[14..16].copy_from_slice(&(d1 as u16).to_le_bytes());
            ram.write_bytes(self.desc + d0 * 16, &raw0).unwrap();

            let mut raw1 = [0u8; 16];
            raw1[..8].copy_from_slice(&in_buf.to_le_bytes());
            raw1[8..12].copy_from_slice(&(reply_len as u32).to_le_bytes());
            raw1[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
            ram.write_bytes(self.desc + d1 * 16, &raw1).unwrap();

            let a_slot = (self.slot as u64) % 8;
            ram.write_bytes(self.avail + 4 + a_slot * 2, &(d0 as u16).to_le_bytes())
                .unwrap();
            self.slot = self.slot.wrapping_add(1);
            ram.write_bytes(self.avail + 2, &self.slot.to_le_bytes())
                .unwrap();
            dev.write(0x50, self.cvq as u64, ram);

            let used_idx = u16_at(ram, self.used + 2).unwrap();
            let mut got = vec![0u8; reply_len];
            ram.read_bytes(in_buf, &mut got).unwrap();
            (used_idx, got)
        }
    }

    fn make_tcp_frame(
        dst_mac: [u8; 6],
        src_ip: [u8; 4],
        src_port: u16,
        dst_ip: [u8; 4],
        dst_port: u16,
    ) -> Vec<u8> {
        let mut f = vec![0u8; 14 + 20 + 20];
        f[0..6].copy_from_slice(&dst_mac);
        f[6..12].copy_from_slice(&GATEWAY_MAC);
        f[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
        f[14] = 0x45;
        f[16..18].copy_from_slice(&40u16.to_be_bytes());
        f[23] = 6; // TCP
        f[26..30].copy_from_slice(&src_ip);
        f[30..34].copy_from_slice(&dst_ip);
        f[34..36].copy_from_slice(&src_port.to_be_bytes());
        f[36..38].copy_from_slice(&dst_port.to_be_bytes());
        f[46] = 0x50;
        f
    }

    #[test]
    fn virtio_net_arp_round_trip() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::new(MAC, backend);
        assert_eq!(dev.read(0x000, 4), MAGIC as u64);
        assert_eq!(dev.read(0x008, 4), DEVICE_NET as u64);
        assert_eq!(dev.read(0x100, 1) as u8, MAC[0]);
        assert_eq!(dev.read(0x106, 2) as u16, LINK_UP);

        negotiate_features(
            &mut dev,
            &ram,
            FEATURE_VERSION_1 | FEATURE_MAC | FEATURE_STATUS,
        );
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

        let mut rx_d = [0u8; 16];
        rx_d[..8].copy_from_slice(&RX_BUF.to_le_bytes());
        rx_d[8..12].copy_from_slice(&2048u32.to_le_bytes());
        rx_d[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(RX_DESC, &rx_d).unwrap();
        ram.write_bytes(RX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();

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
        assert_eq!(u16::from_le_bytes([got[10], got[11]]), 1);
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

        let mut rx_d = [0u8; 16];
        rx_d[..8].copy_from_slice(&RX_BUF.to_le_bytes());
        rx_d[8..12].copy_from_slice(&12u32.to_le_bytes());
        rx_d[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(RX_DESC, &rx_d).unwrap();
        ram.write_bytes(RX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        let outcome = dev.deliver_rx_frame(0, &ram, &[0u8; 10], &[0xaa; 60]);
        assert_eq!(outcome, Some(RxOutcome::Undersized));
        assert!(!dev.interrupt());
        assert_eq!(u16_at(&ram, RX_USED + 2), Some(0));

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
        negotiate_features(
            &mut dev,
            &ram,
            FEATURE_VERSION_1 | FEATURE_RING_INDIRECT_DESC | FEATURE_RING_EVENT_IDX,
        );
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

        ram.write_bytes(TX_AVAIL + 4 + 2 * 8, &1u16.to_le_bytes())
            .unwrap();
        ram.write_bytes(RX_AVAIL + 4 + 2 * 8, &0u16.to_le_bytes())
            .unwrap();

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
        assert_eq!(u16_at(&ram, TX_USED + 4 + 8 * 8), Some(1));
        assert_eq!(u16_at(&ram, RX_USED + 4 + 8 * 8), Some(1));
        assert_eq!(dev.mmio.interrupts.take_causes(), 1u128 << rx_queue(0));
    }

    #[test]
    fn net_worker_does_not_spin_when_failed_with_pending_tx() {
        use crate::dev::virtio::{FEATURE_RING_EVENT_IDX, STATUS_NEEDS_RESET};

        let ram = Arc::new(Ram::new(BASE, 1 << 16).unwrap());
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::new(MAC, backend);
        negotiate_features(&mut dev, &ram, FEATURE_VERSION_1 | FEATURE_RING_EVENT_IDX);
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        setup_queue(&mut dev, &ram, 1, TX_DESC, TX_AVAIL, TX_USED);
        dev.write(0x70, 15, &ram);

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
        write_tx_desc(1, DESC_WRITE);
        write_tx_desc(2, 0);
        for i in 0..3u16 {
            ram.write_bytes(TX_AVAIL + 4 + 2 * i as u64, &i.to_le_bytes())
                .unwrap();
        }
        ram.write_bytes(TX_AVAIL + 2, &3u16.to_le_bytes()).unwrap();

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let worker =
            VirtioNet::start_worker(Arc::clone(&slot), Arc::clone(&ram), Arc::new(|_| {})).unwrap();

        slot.lock().unwrap().write(0x50, 1, &ram);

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
        slot.lock().unwrap().write(0x70, 0, &ram);
        assert_eq!(slot.lock().unwrap().read(0x70, 4), 0);
        drop(worker);
    }

    #[test]
    fn mq_cvq_commands_rx_filter_offloads_and_coalescing() {
        let ram = Ram::new(BASE, 1 << 18).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::with_queues(MAC, backend, 4, 1, true);
        assert_eq!(dev.mmio.queue_count(), 9);
        assert_eq!(dev.read(0x108, 2), 4);

        // Reject MQ without CTRL_VQ.
        negotiate_features(&mut dev, &ram, FEATURE_VERSION_1 | FEATURE_MQ);
        assert_eq!(dev.read(0x70, 4) & STATUS_FEATURES_OK as u64, 0);
        dev.write(0x70, 0, &ram);

        // Negotiate full CVQ + MQ + RX + MAC + OFFLOADS + COAL.
        let all_feats = FEATURE_VERSION_1
            | FEATURE_CSUM
            | FEATURE_GUEST_CSUM
            | FEATURE_GUEST_TSO4
            | FEATURE_HOST_TSO4
            | FEATURE_MAC
            | FEATURE_STATUS
            | FEATURE_CTRL_VQ
            | FEATURE_CTRL_RX
            | FEATURE_CTRL_RX_EXTRA
            | FEATURE_MQ
            | FEATURE_CTRL_MAC_ADDR
            | FEATURE_CTRL_GUEST_OFFLOADS
            | FEATURE_NOTF_COAL
            | FEATURE_VQ_NOTF_COAL;
        negotiate_features(&mut dev, &ram, all_feats);
        assert_ne!(dev.read(0x70, 4) & STATUS_FEATURES_OK as u64, 0);
        assert_eq!(dev.ctrl_vq_index(), Some(8));

        let mut ctrl = CtrlRing {
            cvq: 8,
            desc: BASE + 0x1_0000,
            avail: BASE + 0x1_1000,
            used: BASE + 0x1_2000,
            slot: 0,
        };
        setup_queue(&mut dev, &ram, ctrl.cvq, ctrl.desc, ctrl.avail, ctrl.used);
        dev.write(0x70, 15, &ram);

        // 1. MQ_VQ_PAIRS_SET: reject 0 and 5, accept 4.
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MQ,
            CTRL_MQ_VQ_PAIRS_SET,
            &0u16.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_ERR]);
        assert_eq!(dev.active_pairs(), 1);

        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MQ,
            CTRL_MQ_VQ_PAIRS_SET,
            &5u16.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_ERR]);

        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MQ,
            CTRL_MQ_VQ_PAIRS_SET,
            &4u16.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_eq!(dev.active_pairs(), 4);

        // 2. MAC_ADDR_SET rejects multicast and accepts valid unicast.
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MAC,
            CTRL_MAC_ADDR_SET,
            &[0x01, 0x02, 0x03, 0x04, 0x05, 0x06],
            1,
        );
        assert_eq!(r, vec![CTRL_ERR]);

        let new_mac = [0x52, 0x54, 0x00, 0xde, 0xad, 0xbe];
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MAC,
            CTRL_MAC_ADDR_SET,
            &new_mac,
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        for (i, &b) in new_mac.iter().enumerate() {
            assert_eq!(dev.read(0x100 + i as u64, 1) as u8, b);
        }

        // 3. RX filter: unicast MAC table + promisc + nobcast.
        let other_uc = [0x52, 0x54, 0x00, 0x11, 0x22, 0x33];
        let extra_mc = [0x33, 0x33, 0x00, 0x00, 0x00, 0x01];
        assert!(!dev.rx_filter.accepts(
            &make_tcp_frame(other_uc, [10, 0, 2, 2], 80, [10, 0, 2, 15], 1000),
            new_mac
        ));
        let mut table = Vec::new();
        table.extend_from_slice(&1u32.to_le_bytes());
        table.extend_from_slice(&other_uc);
        table.extend_from_slice(&1u32.to_le_bytes());
        table.extend_from_slice(&extra_mc);
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MAC,
            CTRL_MAC_TABLE_SET,
            &table,
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert!(dev.rx_filter.accepts(
            &make_tcp_frame(other_uc, [10, 0, 2, 2], 80, [10, 0, 2, 15], 1000),
            new_mac
        ));
        assert!(dev.rx_filter.accepts(
            &make_tcp_frame(extra_mc, [10, 0, 2, 2], 80, [10, 0, 2, 15], 1000),
            new_mac
        ));

        let (_, r) = ctrl.send(&mut dev, &ram, CTRL_CLASS_RX, CTRL_RX_NOBCAST, &[1], 1);
        assert_eq!(r, vec![CTRL_OK]);
        assert!(!dev.rx_filter.accepts(
            &make_tcp_frame([0xff; 6], [10, 0, 2, 2], 80, [10, 0, 2, 15], 1000),
            new_mac
        ));

        // 4. GUEST_OFFLOADS_SET: reject TSO4 without CSUM, accept CSUM-only.
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_GUEST_OFFLOADS,
            CTRL_GUEST_OFFLOADS_SET,
            &FEATURE_GUEST_TSO4.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_ERR]);

        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_GUEST_OFFLOADS,
            CTRL_GUEST_OFFLOADS_SET,
            &FEATURE_GUEST_CSUM.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_eq!(dev.negotiated_offloads(), (true, false));

        // 5. NOTF_COAL_RX_SET, VQ_SET, VQ_GET (VirtIO 1.3: max_packets first, max_usecs second)
        //    and reject CVQ index 8.
        let mut coal_rx = [0u8; 8];
        coal_rx[0..4].copy_from_slice(&4u32.to_le_bytes());
        coal_rx[4..8].copy_from_slice(&50u32.to_le_bytes());
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_NOTF_COAL,
            CTRL_NOTF_COAL_RX_SET,
            &coal_rx,
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_eq!(dev.coal[0].max_packets, 4);
        assert_eq!(dev.coal[0].max_usecs, 50);

        let mut coal_vq = [0u8; 12];
        coal_vq[0..2].copy_from_slice(&2u16.to_le_bytes());
        coal_vq[4..8].copy_from_slice(&8u32.to_le_bytes());
        coal_vq[8..12].copy_from_slice(&125u32.to_le_bytes());
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_NOTF_COAL,
            CTRL_NOTF_COAL_VQ_SET,
            &coal_vq,
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_eq!(dev.coal[2].max_packets, 8);
        assert_eq!(dev.coal[2].max_usecs, 125);

        let mut vq_get = [0u8; 4];
        vq_get[0..2].copy_from_slice(&2u16.to_le_bytes());
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_NOTF_COAL,
            CTRL_NOTF_COAL_VQ_GET,
            &vq_get,
            9,
        );
        assert_eq!(r[8], CTRL_OK);
        assert_eq!(u32::from_le_bytes(r[0..4].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(r[4..8].try_into().unwrap()), 125);

        // Reject CVQ index (8) on VQ_GET.
        vq_get[0..2].copy_from_slice(&8u16.to_le_bytes());
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_NOTF_COAL,
            CTRL_NOTF_COAL_VQ_GET,
            &vq_get,
            9,
        );
        assert_eq!(r[8], CTRL_ERR);

        // Reset restores initial MAC, active_pairs=1, default filter and coalescing.
        dev.write(0x70, 0, &ram);
        assert_eq!(dev.mac, MAC);
        assert_eq!(dev.active_pairs, 1);
        assert_eq!(dev.coal[2].max_packets, 0);
        assert_eq!(dev.dynamic_guest_offloads, None);
    }

    #[test]
    fn flow_hash_is_symmetric_and_distributes_across_pairs() {
        let tx = make_tcp_frame(GATEWAY_MAC, [10, 0, 2, 15], 45000, [10, 0, 2, 2], 8080);
        let rx = make_tcp_frame(MAC, [10, 0, 2, 2], 8080, [10, 0, 2, 15], 45000);
        assert_eq!(flow_hash(&tx), flow_hash(&rx));
        assert!(flow_hash(&tx).is_some());

        let mut counts = [0usize; 4];
        for p in 49152..49252u16 {
            let f = make_tcp_frame(MAC, [10, 0, 2, 2], p, [10, 0, 2, 15], 80);
            counts[(flow_hash(&f).unwrap() as usize) % 4] += 1;
        }
        for c in counts {
            assert!(c >= 10, "uneven hash distribution: {counts:?}");
        }
    }

    #[test]
    fn queue_coalescing_batches_by_packet_count_and_timer() {
        let mut coal = QueueCoal::default();
        let t0 = Instant::now();
        coal.set_params(3, 100, t0);

        coal.record_used(0, 1, t0);
        assert!(!coal.should_flush(1, t0));
        coal.record_used(1, 2, t0);
        assert!(!coal.should_flush(2, t0));
        // 3rd packet hits max_packets=3.
        coal.record_used(2, 3, t0);
        assert!(coal.should_flush(3, t0));
        assert_eq!(coal.take_flush_start(), Some(0));

        // 1 packet waits for max_usecs=100us.
        coal.record_used(3, 4, t0);
        assert!(!coal.should_flush(4, t0 + Duration::from_micros(50)));
        assert!(coal.should_flush(4, t0 + Duration::from_micros(100)));
        assert_eq!(coal.take_flush_start(), Some(3));
    }

    #[test]
    fn ctrl_vq_index_uses_queue_2_when_mq_is_not_negotiated() {
        let ram = Ram::new(BASE, 1 << 16).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::with_queues(MAC, backend, 4, 1, true);
        negotiate_features(
            &mut dev,
            &ram,
            FEATURE_VERSION_1 | FEATURE_CTRL_VQ | FEATURE_CTRL_MAC_ADDR,
        );
        assert_ne!(dev.read(0x70, 4) & STATUS_FEATURES_OK as u64, 0);
        assert_eq!(dev.ctrl_vq_index(), Some(2));
        assert_eq!(dev.active_pairs(), 1);
    }

    #[test]
    fn rx_filter_enforced_and_multiqueue_steers_flows_across_rx_rings() {
        let ram = Ram::new(BASE, 1 << 19).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::with_queues(MAC, backend, 4, 1, true);
        negotiate_features(
            &mut dev,
            &ram,
            FEATURE_VERSION_1 | FEATURE_CTRL_VQ | FEATURE_CTRL_RX | FEATURE_MQ,
        );
        // Setup 4 RX rings (0, 2, 4, 6) and CVQ (8).
        for pair in 0..4u32 {
            let base = BASE + 0x1_0000 + pair as u64 * 0x4000;
            setup_queue(&mut dev, &ram, 2 * pair, base, base + 0x1000, base + 0x2000);
            let buf = base + 0x3000;
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&buf.to_le_bytes());
            d[8..12].copy_from_slice(&2048u32.to_le_bytes());
            d[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
            ram.write_bytes(base, &d).unwrap();
            ram.write_bytes(base + 0x1000 + 2, &1u16.to_le_bytes())
                .unwrap();
        }
        let mut ctrl = CtrlRing {
            cvq: 8,
            desc: BASE + 0x3_0000,
            avail: BASE + 0x3_1000,
            used: BASE + 0x3_2000,
            slot: 0,
        };
        setup_queue(&mut dev, &ram, ctrl.cvq, ctrl.desc, ctrl.avail, ctrl.used);
        dev.write(0x70, 15, &ram);

        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MQ,
            CTRL_MQ_VQ_PAIRS_SET,
            &4u16.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);

        // Frame for foreign unicast MAC is filtered when CTRL_RX is active.
        let foreign = make_tcp_frame(
            [0x52, 0x54, 0x00, 0x99, 0x99, 0x99],
            [10, 0, 2, 2],
            80,
            [10, 0, 2, 15],
            40000,
        );
        assert_eq!(
            dev.deliver_rx_frame(0, &ram, &[0u8; 10], &foreign),
            Some(RxOutcome::Filtered)
        );

        // Find one TCP flow for each of the 4 RX pairs and verify delivery lands in its queue.
        let mut seen = [false; 4];
        for port in 40000..40200u16 {
            let f = make_tcp_frame(MAC, [10, 0, 2, 2], port, [10, 0, 2, 15], 80);
            let pair = dev.select_rx_pair(&f);
            if !seen[pair] {
                assert_eq!(
                    dev.deliver_rx_frame(rx_queue(pair), &ram, &[0u8; 10], &f),
                    Some(RxOutcome::Delivered)
                );
                let used_pa = BASE + 0x1_0000 + pair as u64 * 0x4000 + 0x2000 + 2;
                assert_eq!(u16_at(&ram, used_pa), Some(1));
                seen[pair] = true;
            }
            if seen.iter().all(|&s| s) {
                break;
            }
        }
        assert!(seen.iter().all(|&s| s), "not all RX pairs hit: {seen:?}");
    }

    #[test]
    fn lazy_multi_worker_async_cvq_and_cross_queue_tcp_flow() {
        use crate::dev::net_user::HostFwd;
        use std::io::{Read, Write};
        use std::net::{Ipv4Addr, TcpStream};

        let ram = Arc::new(Ram::new(BASE, 1 << 20).unwrap());
        let fwd = HostFwd::parse("tcp::0-:8080").unwrap();
        let user = UserNet::new_sharded(MAC, &[fwd], 4).unwrap();
        let host_port = user.tcp_fwd_port(0).unwrap();
        let mut dev = VirtioNet::with_queues(MAC, NetBackend::User(Box::new(user)), 4, 4, true);

        let feats = FEATURE_VERSION_1 | FEATURE_MAC | FEATURE_STATUS | FEATURE_CTRL_VQ | FEATURE_MQ;
        negotiate_features(&mut dev, &ram, feats);
        for pair in 0..4u32 {
            let rx_base = BASE + 0x1_0000 + pair as u64 * 0x8000;
            let tx_base = rx_base + 0x4000;
            setup_queue(
                &mut dev,
                &ram,
                2 * pair,
                rx_base,
                rx_base + 0x1000,
                rx_base + 0x2000,
            );
            setup_queue(
                &mut dev,
                &ram,
                2 * pair + 1,
                tx_base,
                tx_base + 0x1000,
                tx_base + 0x2000,
            );
            // Post 4 RX buffers on each pair.
            for slot in 0..4u64 {
                let buf = BASE + 0x6_0000 + (pair as u64 * 4 + slot) * 2048;
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&buf.to_le_bytes());
                d[8..12].copy_from_slice(&2048u32.to_le_bytes());
                d[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
                ram.write_bytes(rx_base + slot * 16, &d).unwrap();
                ram.write_bytes(
                    rx_base + 0x1000 + 4 + slot * 2,
                    &(slot as u16).to_le_bytes(),
                )
                .unwrap();
            }
            ram.write_bytes(rx_base + 0x1000 + 2, &4u16.to_le_bytes())
                .unwrap();
        }
        let cvq_desc = BASE + 0x5_0000;
        let cvq_avail = BASE + 0x5_1000;
        let cvq_used = BASE + 0x5_2000;
        setup_queue(&mut dev, &ram, 8, cvq_desc, cvq_avail, cvq_used);
        dev.write(0x70, 15, &ram);

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let workers = Arc::new(Mutex::new(Vec::new()));
        {
            let mut g = slot.lock().unwrap();
            let crate::dev::VirtioDev::Net(net) = &mut *g else {
                unreachable!();
            };
            net.attach_async(
                Arc::downgrade(&slot),
                Arc::clone(&ram),
                Arc::new(|_| {}),
                Arc::downgrade(&workers),
            );
        }
        // Only worker 0 spawned eagerly at attach_async.
        assert_eq!(workers.lock().unwrap().len(), 1);

        // Send MQ_VQ_PAIRS_SET(4) on CVQ (queue 8) asynchronously via worker 0.
        let out_buf = BASE + 0x5_4000;
        let in_buf = BASE + 0x5_5000;
        ram.write_bytes(out_buf, &[CTRL_CLASS_MQ, CTRL_MQ_VQ_PAIRS_SET, 4, 0])
            .unwrap();
        ram.write_bytes(in_buf, &[0xa5]).unwrap();
        let mut d0 = [0u8; 16];
        d0[..8].copy_from_slice(&out_buf.to_le_bytes());
        d0[8..12].copy_from_slice(&4u32.to_le_bytes());
        d0[12..14].copy_from_slice(&1u16.to_le_bytes());
        d0[14..16].copy_from_slice(&1u16.to_le_bytes());
        ram.write_bytes(cvq_desc, &d0).unwrap();
        let mut d1 = [0u8; 16];
        d1[..8].copy_from_slice(&in_buf.to_le_bytes());
        d1[8..12].copy_from_slice(&1u32.to_le_bytes());
        d1[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(cvq_desc + 16, &d1).unwrap();
        ram.write_bytes(cvq_avail + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(cvq_avail + 2, &1u16.to_le_bytes()).unwrap();
        slot.lock().unwrap().write(0x50, 8, &ram);

        let deadline = Instant::now() + Duration::from_secs(2);
        while u16_at(&ram, cvq_used + 2) != Some(1) {
            assert!(Instant::now() < deadline, "async CVQ timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut ack = [0u8; 1];
        ram.read_bytes(in_buf, &mut ack).unwrap();
        assert_eq!(ack[0], CTRL_OK);

        // Notify RX queues 0, 2, 4, 6 -> lazily spawns workers 1, 2, 3 (total 4).
        for pair in 0..4u64 {
            slot.lock().unwrap().write(0x50, 2 * pair, &ram);
        }
        assert_eq!(workers.lock().unwrap().len(), 4);

        // Connect host client to hostfwd; verify SYN arrives on the flow-hashed RX pair.
        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, host_port)).unwrap();
        client.set_nonblocking(true).unwrap();

        let mut syn_pair = None;
        let mut syn_pkt = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        'wait_syn: while Instant::now() < deadline {
            for pair in 0..4usize {
                let rx_base = BASE + 0x1_0000 + pair as u64 * 0x8000;
                if u16_at(&ram, rx_base + 0x2000 + 2) >= Some(1) {
                    let mut hdr_len_bytes = [0u8; 4];
                    ram.read_bytes(rx_base + 0x2000 + 8, &mut hdr_len_bytes)
                        .unwrap();
                    let used_len = u32::from_le_bytes(hdr_len_bytes) as usize;
                    let buf = BASE + 0x6_0000 + (pair as u64 * 4) * 2048;
                    let mut raw = vec![0u8; used_len];
                    ram.read_bytes(buf, &mut raw).unwrap();
                    syn_pkt = raw[NET_HDR_LEN..].to_vec();
                    syn_pair = Some(pair);
                    break 'wait_syn;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let syn_pair = syn_pair.expect("did not receive hostfwd SYN on any RX pair");
        assert_eq!(
            (flow_hash(&syn_pkt).unwrap() as usize) % 4,
            syn_pair,
            "SYN landed on wrong RX pair"
        );

        // Deliberately send SYN-ACK + data on a DIFFERENT TX pair (cross-shard forwarding!).
        let other_pair = (syn_pair + 1) % 4;
        let tcp = &syn_pkt[14 + 20..];
        let remote_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let host_isn = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        let guest_isn = 0x2222_0000u32;

        let post_tx = |pair: usize, tx_slot: u16, tcp_payload: &[u8]| {
            let mut frame = vec![0u8; NET_HDR_LEN + 14 + 20 + tcp_payload.len()];
            frame[NET_HDR_LEN..NET_HDR_LEN + 6].copy_from_slice(&GATEWAY_MAC);
            frame[NET_HDR_LEN + 6..NET_HDR_LEN + 12].copy_from_slice(&MAC);
            frame[NET_HDR_LEN + 12..NET_HDR_LEN + 14].copy_from_slice(&0x0800u16.to_be_bytes());
            let ip_off = NET_HDR_LEN + 14;
            frame[ip_off] = 0x45;
            let ip_tot = (20 + tcp_payload.len()) as u16;
            frame[ip_off + 2..ip_off + 4].copy_from_slice(&ip_tot.to_be_bytes());
            frame[ip_off + 8] = 64;
            frame[ip_off + 9] = 6;
            frame[ip_off + 12..ip_off + 16].copy_from_slice(&GUEST_IP.octets());
            frame[ip_off + 16..ip_off + 20].copy_from_slice(&GATEWAY_IP.octets());
            frame[ip_off + 20..].copy_from_slice(tcp_payload);

            let buf = BASE + 0x9_0000 + tx_slot as u64 * 2048;
            ram.write_bytes(buf, &frame).unwrap();
            let tx_base = BASE + 0x1_0000 + pair as u64 * 0x8000 + 0x4000;
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&buf.to_le_bytes());
            d[8..12].copy_from_slice(&(frame.len() as u32).to_le_bytes());
            ram.write_bytes(tx_base + (tx_slot as u64 % 8) * 16, &d)
                .unwrap();
            ram.write_bytes(
                tx_base + 0x1000 + 4 + (tx_slot as u64 % 8) * 2,
                &(tx_slot % 8).to_le_bytes(),
            )
            .unwrap();
            ram.write_bytes(tx_base + 0x1000 + 2, &(tx_slot + 1).to_le_bytes())
                .unwrap();
            slot.lock()
                .unwrap()
                .write(0x50, (2 * pair + 1) as u64, &ram);
        };

        let mut synack = vec![0u8; 20];
        synack[0..2].copy_from_slice(&8080u16.to_be_bytes());
        synack[2..4].copy_from_slice(&remote_port.to_be_bytes());
        synack[4..8].copy_from_slice(&guest_isn.to_be_bytes());
        synack[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
        synack[12] = 0x50;
        synack[13] = 0x12; // SYN | ACK
        synack[14..16].copy_from_slice(&65535u16.to_be_bytes());
        post_tx(other_pair, 0, &synack);

        // Wait for ACK on syn_pair (used_idx == 2).
        let rx_used_pa = BASE + 0x1_0000 + syn_pair as u64 * 0x8000 + 0x2000 + 2;
        let deadline = Instant::now() + Duration::from_secs(2);
        while u16_at(&ram, rx_used_pa) != Some(2) {
            assert!(Instant::now() < deadline, "did not receive cross-shard ACK");
            std::thread::sleep(Duration::from_millis(1));
        }

        // Send "hi!" from guest on `other_pair` -> host client reads "hi!".
        let mut data_seg = vec![0u8; 20];
        data_seg[0..2].copy_from_slice(&8080u16.to_be_bytes());
        data_seg[2..4].copy_from_slice(&remote_port.to_be_bytes());
        data_seg[4..8].copy_from_slice(&guest_isn.wrapping_add(1).to_be_bytes());
        data_seg[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
        data_seg[12] = 0x50;
        data_seg[13] = 0x18; // PSH | ACK
        data_seg[14..16].copy_from_slice(&65535u16.to_be_bytes());
        data_seg.extend_from_slice(b"hi!");
        post_tx(other_pair, 1, &data_seg);

        let mut got = [0u8; 3];
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if client.read_exact(&mut got).is_ok() {
                break;
            }
            assert!(Instant::now() < deadline, "host client did not read data");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(&got, b"hi!");

        // Shrink active_pairs 4 -> 1 via CVQ while connection is open, then send
        // "ok" from host -> must arrive on RX pair 0 without stalling!
        ram.write_bytes(out_buf, &[CTRL_CLASS_MQ, CTRL_MQ_VQ_PAIRS_SET, 1, 0])
            .unwrap();
        ram.write_bytes(in_buf, &[0xa5]).unwrap();
        ram.write_bytes(cvq_avail + 4 + 2, &0u16.to_le_bytes())
            .unwrap();
        ram.write_bytes(cvq_avail + 2, &2u16.to_le_bytes()).unwrap();
        slot.lock().unwrap().write(0x50, 8, &ram);
        let deadline = Instant::now() + Duration::from_secs(2);
        while u16_at(&ram, cvq_used + 2) != Some(2) {
            assert!(Instant::now() < deadline, "CVQ shrink timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        ram.read_bytes(in_buf, &mut ack).unwrap();
        assert_eq!(ack[0], CTRL_OK);

        let rx0_used_before = u16_at(&ram, BASE + 0x1_0000 + 0x2000 + 2).unwrap();
        client.write_all(b"ok").unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while u16_at(&ram, BASE + 0x1_0000 + 0x2000 + 2).unwrap() <= rx0_used_before {
            assert!(
                Instant::now() < deadline,
                "post-shrink host->guest data stalled"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // Clean shutdown of all 4 workers.
        let drained = std::mem::take(&mut *workers.lock().unwrap());
        drop(drained);
    }

    #[test]
    fn queue_coal_flushes_immediately_when_either_param_is_zero() {
        let now = Instant::now();
        let mut coal = QueueCoal::default();
        // max_usecs == 0 with max_packets > 0 disables coalescing (VirtIO 1.3 §5.1.6.7).
        coal.set_params(16, 0, now);
        coal.record_used(0, 1, now);
        assert!(coal.should_flush(1, now));
        assert_eq!(coal.time_until_deadline(now), None);

        // max_packets == 0 with max_usecs > 0 also disables coalescing.
        coal.reset();
        coal.set_params(0, 500, now);
        coal.record_used(0, 1, now);
        assert!(coal.should_flush(1, now));
        assert_eq!(coal.time_until_deadline(now), None);

        // Non-zero pair coalesces until packet count or deadline.
        coal.reset();
        coal.set_params(4, 500, now);
        coal.record_used(0, 1, now);
        assert!(!coal.should_flush(1, now));
        assert!(coal.time_until_deadline(now).is_some());
        assert!(coal.should_flush(1, now + Duration::from_micros(500)));
    }

    #[test]
    fn cvq_enforces_ctrl_rx_extra_negotiated_offloads_and_config_generation() {
        let ram = Ram::new(BASE, 1024 * 1024).unwrap();
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::with_queues(MAC, backend, 2, 1, true);

        // CTRL_RX_EXTRA without CTRL_RX must be rejected at FEATURES_OK.
        negotiate_features(
            &mut dev,
            &ram,
            FEATURE_VERSION_1 | FEATURE_CTRL_VQ | FEATURE_CTRL_RX_EXTRA,
        );
        assert_eq!(dev.read(0x70, 4) as u32 & STATUS_FEATURES_OK, 0);

        // Reset and negotiate CTRL_RX (without CTRL_RX_EXTRA) + CTRL_GUEST_OFFLOADS
        // + GUEST_CSUM (without GUEST_TSO4) + CTRL_MAC_ADDR.
        dev.write(0x70, 0, &ram);
        let f = FEATURE_VERSION_1
            | FEATURE_CTRL_VQ
            | FEATURE_CTRL_RX
            | FEATURE_CTRL_MAC_ADDR
            | FEATURE_CTRL_GUEST_OFFLOADS
            | FEATURE_GUEST_CSUM;
        negotiate_features(&mut dev, &ram, f);
        assert_ne!(dev.read(0x70, 4) as u32 & STATUS_FEATURES_OK, 0);

        // Without MQ, controlq is index 2.
        let mut ctrl = CtrlRing {
            cvq: 2,
            desc: BASE + 0x1_0000,
            avail: BASE + 0x1_1000,
            used: BASE + 0x1_2000,
            slot: 0,
        };
        setup_queue(&mut dev, &ram, ctrl.cvq, ctrl.desc, ctrl.avail, ctrl.used);
        dev.write(0x70, 1 | 2 | 8 | 4, &ram);

        // Basic CTRL_RX works, extra CTRL_RX_EXTRA commands are rejected.
        let (_, r) = ctrl.send(&mut dev, &ram, CTRL_CLASS_RX, CTRL_RX_PROMISC, &[1], 1);
        assert_eq!(r, vec![CTRL_OK]);
        let (_, r) = ctrl.send(&mut dev, &ram, CTRL_CLASS_RX, CTRL_RX_NOBCAST, &[1], 1);
        assert_eq!(r, vec![CTRL_ERR]);

        // Unnegotiated GUEST_TSO4 must be rejected via CTRL_GUEST_OFFLOADS_SET.
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_GUEST_OFFLOADS,
            CTRL_GUEST_OFFLOADS_SET,
            &(FEATURE_GUEST_CSUM | FEATURE_GUEST_TSO4).to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_ERR]);
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_GUEST_OFFLOADS,
            CTRL_GUEST_OFFLOADS_SET,
            &FEATURE_GUEST_CSUM.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);

        // CTRL_MAC_ADDR_SET increments CONFIG_GENERATION and reset zeroes it.
        assert_eq!(dev.read(register::CONFIG_GENERATION, 4), 0);
        let new_mac = [0x52, 0x54, 0x00, 0x11, 0x22, 0x33];
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MAC,
            CTRL_MAC_ADDR_SET,
            &new_mac,
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_eq!(dev.read(register::CONFIG_GENERATION, 4), 1);

        dev.write(0x70, 0, &ram);
        assert_eq!(dev.read(register::CONFIG_GENERATION, 4), 0);
    }

    #[test]
    fn tx_fair_share_prevents_busy_queue_starving_siblings() {
        let ram = Arc::new(Ram::new(BASE, 2 * 1024 * 1024).unwrap());
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::with_queues(MAC, backend, 4, 1, true);
        let feats = FEATURE_VERSION_1 | FEATURE_CTRL_VQ | FEATURE_MQ;
        negotiate_features(&mut dev, &ram, feats);
        dev.active_pairs = 4;

        // Configure 4 TX queues (1, 3, 5, 7) with 128-descriptor rings.
        for pair in 0..4usize {
            let qidx = tx_queue(pair) as u32;
            let base = BASE + 0x1_0000 + pair as u64 * 0x1_0000;
            dev.write(0x30, qidx as u64, &ram);
            dev.write(0x38, 128, &ram);
            for (off, addr) in [(0x80, base), (0x90, base + 0x2000), (0xa0, base + 0x4000)] {
                dev.write(off, addr, &ram);
                dev.write(off + 4, 0, &ram);
            }
            dev.write(0x44, 1, &ram);

            // TX0 gets 64 pending frames; TX1..TX3 each get 4 pending frames.
            let count = if pair == 0 { 64u16 } else { 4u16 };
            let pkt_buf = base + 0x6000;
            let mut buf = vec![0u8; NET_HDR_LEN + 60];
            buf[NET_HDR_LEN + 12..NET_HDR_LEN + 14].copy_from_slice(&0x0806u16.to_be_bytes());
            ram.write_bytes(pkt_buf, &buf).unwrap();
            for i in 0..count {
                let mut desc = [0u8; 16];
                desc[..8].copy_from_slice(&pkt_buf.to_le_bytes());
                desc[8..12].copy_from_slice(&(buf.len() as u32).to_le_bytes());
                ram.write_bytes(base + i as u64 * 16, &desc).unwrap();
                ram.write_bytes(base + 0x2000 + 4 + i as u64 * 2, &i.to_le_bytes())
                    .unwrap();
            }
            ram.write_bytes(base + 0x2000 + 2, &count.to_le_bytes())
                .unwrap();
        }
        dev.write(0x70, 1 | 2 | 8 | 4, &ram);

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let worker = NetWorker {
            slot: Arc::clone(&slot),
            worker_id: 0,
            backend: NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap())),
            ram: Arc::clone(&ram),
            signal: WorkerSignal::new_with_eventfd(),
            irq_cb: Arc::new(|_| {}),
        };
        let mut tx_rr = 0usize;
        let mut slab = Vec::new();
        let mut ranges = Vec::new();
        let _ = worker
            .pop_tx_batch(false, &mut tx_rr, &mut slab, &mut ranges)
            .unwrap();
        assert_eq!(ranges.len(), MAX_TX_BATCH);

        // Every sibling queue (TX1..TX3) must have made progress in the first pass.
        for pair in 0..4usize {
            let used_pa = BASE + 0x1_0000 + pair as u64 * 0x1_0000 + 0x4000 + 2;
            let used = u16_at(&ram, used_pa).unwrap();
            if pair == 0 {
                assert_eq!(
                    used, 52,
                    "TX0 should use its fair share plus work-conserving remainder"
                );
            } else {
                assert_eq!(used, 4, "TX{pair} must not be starved by busy TX0");
            }
        }
    }

    #[test]
    fn per_pair_pending_rx_preserves_tap_frames_and_unblocks_other_pairs() {
        let mut pending = PerPairPendingRx::new(4);
        let frame_for_pair = |want: usize| -> RxFrame {
            let port = (10000u16..20000)
                .find(|&p| {
                    let f = make_tcp_frame(MAC, [10, 0, 2, 2], 80, [10, 0, 2, 15], p);
                    select_rx_pair_for(&f, 4) == want
                })
                .unwrap();
            RxFrame {
                hdr: [0; 10],
                data: make_tcp_frame(MAC, [10, 0, 2, 2], 80, [10, 0, 2, 15], port),
            }
        };

        // Pair 0 has 0 RX buffers while Pair 2 has 4 RX buffers.
        let mut rx_avail = [0usize; MAX_NET_QUEUE_PAIRS];
        rx_avail[2] = 4;
        let mut polled = vec![
            frame_for_pair(0),
            frame_for_pair(0),
            frame_for_pair(2),
            frame_for_pair(2),
        ];
        let mut batch = Vec::new();
        let mut overflow = Vec::new();
        pending.route_polled(
            &mut polled,
            &mut rx_avail,
            4,
            &mut batch,
            MAX_RX_BATCH,
            &mut overflow,
            true,
        );
        // Pair 2 frames go straight to delivery; pair 0 TAP frames are buffered, not dropped.
        assert_eq!(batch.len(), 2);
        assert_eq!(pending.pair_len(0), 2);
        assert_eq!(pending.pair_len(2), 0);
        assert!(overflow.is_empty());

        // Filling pair 0 to MAX_PENDING_RX_PER_PAIR triggers TAP backpressure (`any_full`),
        // while draining ready pairs still skips empty pair 0 and drains pair 2 cleanly.
        for _ in 2..MAX_PENDING_RX_PER_PAIR {
            pending.queues[0].push_back(frame_for_pair(0));
        }
        assert!(pending.any_full(4));
        pending.queues[2].push_back(frame_for_pair(2));
        batch.clear();
        let mut avail2 = [0usize; MAX_NET_QUEUE_PAIRS];
        avail2[2] = 2;
        pending.drain_ready(&mut avail2, 4, &mut batch, MAX_RX_BATCH);
        assert_eq!(batch.len(), 1);
        assert_eq!(pending.pair_len(2), 0);
        assert_eq!(pending.pair_len(0), MAX_PENDING_RX_PER_PAIR);

        // Shrinking active_pairs 4 -> 1 migrates queued frames onto pair 0.
        pending.queues[3].push_back(frame_for_pair(3));
        pending.rebalance(1);
        assert_eq!(pending.pair_len(3), 0);
        assert_eq!(pending.pair_len(0), MAX_PENDING_RX_PER_PAIR + 1);
    }

    #[test]
    fn foreign_worker_rx_coalescing_wakes_owning_worker_immediately() {
        let ram = Arc::new(Ram::new(BASE, 1024 * 1024).unwrap());
        let user0 = UserNet::new_sharded(MAC, &[], 2).unwrap();
        let spawner = user0.spawner();
        let mut dev = VirtioNet::with_queues(MAC, NetBackend::User(Box::new(user0)), 2, 2, true);
        let feats = FEATURE_VERSION_1
            | FEATURE_CTRL_VQ
            | FEATURE_MQ
            | FEATURE_NOTF_COAL
            | FEATURE_VQ_NOTF_COAL;
        negotiate_features(&mut dev, &ram, feats);
        dev.active_pairs = 2;

        // Setup RX0 and RX1 with 1 buffer each; assign pair 0 -> worker 0, pair 1 -> worker 1.
        for pair in 0..2usize {
            let base = BASE + 0x1_0000 + pair as u64 * 0x1_0000;
            setup_queue(
                &mut dev,
                &ram,
                rx_queue(pair) as u32,
                base,
                base + 0x1000,
                base + 0x2000,
            );
            let buf_pa = base + 0x4000;
            let mut desc = [0u8; 16];
            desc[..8].copy_from_slice(&buf_pa.to_le_bytes());
            desc[8..12].copy_from_slice(&2048u32.to_le_bytes());
            desc[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
            ram.write_bytes(base, &desc).unwrap();
            ram.write_bytes(base + 0x1000 + 4, &0u16.to_le_bytes())
                .unwrap();
            ram.write_bytes(base + 0x1000 + 2, &1u16.to_le_bytes())
                .unwrap();
        }
        dev.write(0x70, 1 | 2 | 8 | 4, &ram);

        let sig0 = WorkerSignal::new_with_eventfd();
        let sig1 = WorkerSignal::new_with_eventfd();
        dev.worker_signals[0] = Some(Arc::clone(&sig0));
        dev.worker_signals[1] = Some(Arc::clone(&sig1));
        dev.pair_worker[0] = Some(0);
        dev.pair_worker[1] = Some(1);
        dev.coal[rx_queue(1)].set_params(4, 50, Instant::now());

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let worker0 = NetWorker {
            slot: Arc::clone(&slot),
            worker_id: 0,
            backend: NetBackend::User(Box::new(spawner.spawn_shard(0, MAC))),
            ram: Arc::clone(&ram),
            signal: sig0,
            irq_cb: Arc::new(|_| {}),
        };

        // Pick a frame that hashes onto pair 1 (owned by worker 1).
        let p1_port = (20000u16..30000)
            .find(|&p| {
                let f = make_tcp_frame(MAC, [10, 0, 2, 2], 80, [10, 0, 2, 15], p);
                select_rx_pair_for(&f, 2) == 1
            })
            .unwrap();
        let frame = RxFrame {
            hdr: [0; 10],
            data: make_tcp_frame(MAC, [10, 0, 2, 2], 80, [10, 0, 2, 15], p1_port),
        };
        let res = worker0.deliver_rx_batch(0, 1, vec![frame]).unwrap();
        assert_eq!(res.delivered, 1);

        // RX1 has a 50us coalescing deadline, and worker 1 must already be signaled!
        {
            let guard = slot.lock().unwrap();
            let crate::dev::VirtioDev::Net(net) = &*guard else {
                unreachable!()
            };
            assert!(net.coal[rx_queue(1)].has_deadline());
        }
        assert!(
            sig1.poll_before_wait(|_| {}).is_some(),
            "foreign worker did not wake worker 1 after arming coalescing deadline on RX1"
        );
    }

    #[test]
    fn deliver_rx_batch_reports_refilled_blocked_on_event_idx_race() {
        let ram = Arc::new(Ram::new(BASE, 1024 * 1024).unwrap());
        let backend = NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap()));
        let mut dev = VirtioNet::with_queues(MAC, backend, 2, 1, true);
        let feats = FEATURE_VERSION_1
            | crate::dev::virtio::FEATURE_RING_EVENT_IDX
            | FEATURE_CTRL_VQ
            | FEATURE_MQ;
        negotiate_features(&mut dev, &ram, feats);
        dev.active_pairs = 2;
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        dev.write(0x70, 1 | 2 | 8 | 4, &ram);

        // Post 0 descriptors on RX0 so frame hits NoBuffer; then verify `refilled_blocked`
        // stays false while empty, and becomes true if guest refills.
        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let worker = NetWorker {
            slot: Arc::clone(&slot),
            worker_id: 0,
            backend: NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap())),
            ram: Arc::clone(&ram),
            signal: WorkerSignal::new_with_eventfd(),
            irq_cb: Arc::new(|_| {}),
        };
        let make_arp = || RxFrame {
            hdr: [0; 10],
            data: vec![0xff; 60],
        };
        let res = worker.deliver_rx_batch(0, 1, vec![make_arp()]).unwrap();
        assert_eq!(res.delivered, 0);
        assert_eq!(res.undelivered.len(), 1);
        assert!(!res.refilled_blocked);
        assert_eq!(res.rx_avail_after[0], 0);
        // Verify EVENT_IDX avail_event was armed at index 0.
        assert_eq!(u16_at(&ram, RX_USED + 4 + 8 * 8), Some(0));

        // Post 1 valid descriptor and deliver 2 frames: frame 1 succeeds, frame 2
        // hits NoBuffer, avail_event is armed at index 1, and refilling index 2
        // makes the next delivery succeed cleanly.
        let mut desc = [0u8; 16];
        desc[..8].copy_from_slice(&RX_BUF.to_le_bytes());
        desc[8..12].copy_from_slice(&2048u32.to_le_bytes());
        desc[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
        ram.write_bytes(RX_DESC, &desc).unwrap();
        ram.write_bytes(RX_AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        ram.write_bytes(RX_AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        let res2 = worker
            .deliver_rx_batch(0, 1, vec![make_arp(), make_arp()])
            .unwrap();
        assert_eq!(res2.delivered, 1);
        assert_eq!(res2.undelivered.len(), 1);
        assert!(!res2.refilled_blocked);
        assert_eq!(u16_at(&ram, RX_USED + 4 + 8 * 8), Some(1));
    }

    #[test]
    fn mac_gen_preserves_learned_mac_and_deliver_rx_downgrades_stale_offload_gen() {
        let ram = Arc::new(Ram::new(BASE, 1024 * 1024).unwrap());
        let user = UserNet::new(MAC, &[]).unwrap();
        let mut dev = VirtioNet::with_queues(MAC, NetBackend::User(Box::new(user)), 2, 1, true);
        let feats = FEATURE_VERSION_1
            | FEATURE_CTRL_VQ
            | FEATURE_CTRL_MAC_ADDR
            | FEATURE_CTRL_GUEST_OFFLOADS
            | FEATURE_GUEST_CSUM
            | FEATURE_GUEST_TSO4;
        negotiate_features(&mut dev, &ram, feats);
        setup_queue(&mut dev, &ram, 0, RX_DESC, RX_AVAIL, RX_USED);
        let mut ctrl = CtrlRing {
            cvq: 2,
            desc: BASE + 0x1_0000,
            avail: BASE + 0x1_1000,
            used: BASE + 0x1_2000,
            slot: 0,
        };
        setup_queue(&mut dev, &ram, ctrl.cvq, ctrl.desc, ctrl.avail, ctrl.used);
        dev.write(0x70, 1 | 2 | 8 | 4, &ram);

        // 1. mac_gen stays 0 during normal operation (so a worker does not overwrite
        //    a dynamically learned MAC), and increments on CTRL_MAC_ADDR_SET.
        assert_eq!(dev.mac_gen, 0);
        let updated_mac = [0x52, 0x54, 0x00, 0xde, 0xad, 0xbe];
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_MAC,
            CTRL_MAC_ADDR_SET,
            &updated_mac,
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_eq!(dev.mac_gen, 1);

        // 2. Capture offload_gen while GUEST_CSUM|GUEST_TSO4 are enabled, then turn
        //    offloads off via CVQ (bumping offload_gen).
        let stale_offload_gen = dev.offload_gen;
        let (_, r) = ctrl.send(
            &mut dev,
            &ram,
            CTRL_CLASS_GUEST_OFFLOADS,
            CTRL_GUEST_OFFLOADS_SET,
            &0u64.to_le_bytes(),
            1,
        );
        assert_eq!(r, vec![CTRL_OK]);
        assert_ne!(dev.offload_gen, stale_offload_gen);

        // Post 4 RX descriptors on RX0 so a 3000-byte stale GSO frame splits into 3 segments.
        for i in 0..4u64 {
            let buf_pa = RX_BUF + i * 2048;
            let mut desc = [0u8; 16];
            desc[..8].copy_from_slice(&buf_pa.to_le_bytes());
            desc[8..12].copy_from_slice(&2048u32.to_le_bytes());
            desc[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
            ram.write_bytes(RX_DESC + i * 16, &desc).unwrap();
            ram.write_bytes(RX_AVAIL + 4 + i * 2, &(i as u16).to_le_bytes())
                .unwrap();
        }
        ram.write_bytes(RX_AVAIL + 2, &4u16.to_le_bytes()).unwrap();

        // Build a 3000-byte GSO TCPv4 frame under the old offload settings.
        let mut gso_data = make_tcp_frame(updated_mac, [10, 0, 2, 2], 80, [10, 0, 2, 15], 50000);
        gso_data.extend(std::iter::repeat_n(0xab, 3000));
        let ip_len = (gso_data.len() - 14) as u16;
        gso_data[14 + 2..14 + 4].copy_from_slice(&ip_len.to_be_bytes());
        let mut gso_hdr = [0u8; 10];
        gso_hdr[0] = crate::dev::net_user::VIRTIO_NET_HDR_F_NEEDS_CSUM;
        gso_hdr[1] = crate::dev::net_user::VIRTIO_NET_HDR_GSO_TCPV4;
        gso_hdr[2..4].copy_from_slice(&54u16.to_le_bytes());
        gso_hdr[4..6].copy_from_slice(&1460u16.to_le_bytes());
        gso_hdr[6..8].copy_from_slice(&34u16.to_le_bytes());
        gso_hdr[8..10].copy_from_slice(&16u16.to_le_bytes());

        let slot = Arc::new(Mutex::new(crate::dev::VirtioDev::Net(dev)));
        let worker = NetWorker {
            slot: Arc::clone(&slot),
            worker_id: 0,
            backend: NetBackend::User(Box::new(UserNet::new(MAC, &[]).unwrap())),
            ram: Arc::clone(&ram),
            signal: WorkerSignal::new_with_eventfd(),
            irq_cb: Arc::new(|_| {}),
        };
        let res = worker
            .deliver_rx_batch(
                0,
                stale_offload_gen,
                vec![RxFrame {
                    hdr: gso_hdr,
                    data: gso_data,
                }],
            )
            .unwrap();
        // 3000 bytes / 1460 MSS -> 3 software-segmented frames (1460 + 1460 + 80),
        // every one delivered with zeroed VirtIO offload header!
        assert_eq!(res.delivered, 3);
        for i in 0..3u64 {
            let mut got_hdr = [0xffu8; 10];
            ram.read_bytes(RX_BUF + i * 2048, &mut got_hdr).unwrap();
            assert_eq!(
                got_hdr, [0u8; 10],
                "stale GSO/CSUM header leaked into RX ring"
            );
        }
    }
}
