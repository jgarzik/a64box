//! Shared multi-worker cluster state for flow-sharded `UserNet`.
//!
//! Enforces global connection and buffer limits across shards, assigns new
//! flows deterministically to active worker shards using the same symmetric
//! 4-tuple hash as `VirtioNet` RX steering, and provides bounded per-shard
//! inboxes for cross-shard TX forwarding and `hostfwd` handoff.

use crate::dev::virtio::WorkerSignal;
use std::collections::{HashMap, VecDeque};
use std::net::{Ipv4Addr, SocketAddrV4, TcpStream};
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) const MAX_TCP_CONNS: usize = 128;
pub(super) const MAX_TOTAL_TCP_BUF: usize = 32 * 1024 * 1024;
pub(super) const MAX_UDP_FLOWS: usize = 64;
const MAX_INBOX_MSGS: usize = 512;

pub(super) type FlowKey = (Ipv4Addr, u16, Ipv4Addr, u16);

pub(super) struct AcceptedTcp {
    pub stream: TcpStream,
    pub guest_ip: Ipv4Addr,
    pub guest_port: u16,
    pub remote_port: u16,
    pub host_seq: u32,
}

pub(super) enum ShardMsg {
    TxFrame(Vec<u8>),
    AcceptedTcp(AcceptedTcp),
}

struct ShardInbox {
    queue: Mutex<VecDeque<ShardMsg>>,
    signal: OnceLock<Arc<WorkerSignal>>,
}

impl ShardInbox {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            signal: OnceLock::new(),
        }
    }

    fn set_signal(&self, signal: Arc<WorkerSignal>) {
        let _ = self.signal.set(signal);
    }

    fn push(&self, msg: ShardMsg) -> bool {
        let mut q = self.queue.lock().unwrap();
        if q.len() >= MAX_INBOX_MSGS {
            return false;
        }
        q.push_back(msg);
        drop(q);
        if let Some(sig) = self.signal.get() {
            sig.notify_work();
        }
        true
    }

    fn drain_into(&self, out: &mut Vec<ShardMsg>) {
        let mut q = self.queue.lock().unwrap();
        out.extend(q.drain(..));
    }

    fn is_empty(&self) -> bool {
        self.queue.lock().unwrap().is_empty()
    }
}

#[derive(Default)]
struct FlowRouter {
    tcp_owners: HashMap<FlowKey, usize>,
    udp_owners: HashMap<FlowKey, usize>,
    running_workers: Vec<usize>,
}

/// Shared coordination state owned by all shards of one `UserNet` instance.
pub(super) struct UserNetCluster {
    pub num_workers: usize,
    pub host_dns: SocketAddrV4,
    /// Immutable `(guest_port, local_port)` list of `hostfwd=udp` listeners
    /// owned by shard 0 so other shards can forward UDP replies without locking.
    pub udp_fwd_ports: Vec<(u16, u16)>,
    total_tcp_conns: AtomicUsize,
    total_tcp_buf: AtomicUsize,
    total_udp_flows: AtomicUsize,
    ephemeral_port: AtomicU16,
    seq_seed: AtomicU32,
    router: Mutex<FlowRouter>,
    inboxes: Vec<ShardInbox>,
}

impl UserNetCluster {
    pub fn new(
        num_workers: usize,
        host_dns: SocketAddrV4,
        udp_fwd_ports: Vec<(u16, u16)>,
    ) -> Arc<Self> {
        let workers = num_workers.max(1);
        let inboxes = (0..workers).map(|_| ShardInbox::new()).collect();
        Arc::new(Self {
            num_workers: workers,
            host_dns,
            udp_fwd_ports,
            total_tcp_conns: AtomicUsize::new(0),
            total_tcp_buf: AtomicUsize::new(0),
            total_udp_flows: AtomicUsize::new(0),
            ephemeral_port: AtomicU16::new(49152),
            seq_seed: AtomicU32::new(0x1020_3040),
            router: Mutex::new(FlowRouter {
                tcp_owners: HashMap::new(),
                udp_owners: HashMap::new(),
                running_workers: vec![0],
            }),
            inboxes,
        })
    }

    #[inline]
    pub fn is_multi_worker(&self) -> bool {
        self.num_workers > 1
    }

    pub fn register_worker(&self, shard_id: usize, signal: Arc<WorkerSignal>) {
        if let Some(inbox) = self.inboxes.get(shard_id) {
            inbox.set_signal(signal);
        }
        let mut router = self.router.lock().unwrap();
        if !router.running_workers.contains(&shard_id) {
            router.running_workers.push(shard_id);
            router.running_workers.sort_unstable();
        }
    }

    pub fn push_msg(&self, target: usize, msg: ShardMsg) -> bool {
        self.inboxes.get(target).is_some_and(|i| i.push(msg))
    }

    pub fn drain_inbox(&self, shard_id: usize, out: &mut Vec<ShardMsg>) {
        if let Some(inbox) = self.inboxes.get(shard_id) {
            inbox.drain_into(out);
        }
    }

    pub fn has_inbox_work(&self, shard_id: usize) -> bool {
        self.inboxes.get(shard_id).is_some_and(|i| !i.is_empty())
    }

    pub fn next_seq(&self) -> u32 {
        self.seq_seed
            .fetch_add(64_000, Ordering::Relaxed)
            .wrapping_add(64_000)
    }

    pub fn next_ephemeral(&self) -> u16 {
        let mut cur = self.ephemeral_port.load(Ordering::Relaxed);
        loop {
            let next = if cur >= 65000 { 49152 } else { cur + 1 };
            match self.ephemeral_port.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return cur,
                Err(v) => cur = v,
            }
        }
    }

    #[inline]
    pub fn tcp_conns_len(&self) -> usize {
        self.total_tcp_conns.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn router_counts(&self) -> (usize, usize) {
        let router = self.router.lock().unwrap();
        (router.tcp_owners.len(), router.udp_owners.len())
    }

    pub fn try_acquire_tcp_conn(&self) -> bool {
        let mut cur = self.total_tcp_conns.load(Ordering::Relaxed);
        loop {
            if cur >= MAX_TCP_CONNS {
                return false;
            }
            match self.total_tcp_conns.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(v) => cur = v,
            }
        }
    }

    pub fn release_tcp_conn(&self) {
        self.total_tcp_conns.fetch_sub(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn total_tcp_buf(&self) -> usize {
        self.total_tcp_buf.load(Ordering::Relaxed)
    }

    /// Reserves up to `want` bytes from the global `MAX_TOTAL_TCP_BUF` budget,
    /// returning the granted byte count (`0..=want`).
    pub fn reserve_tcp_buf(&self, want: usize) -> usize {
        if want == 0 {
            return 0;
        }
        let mut cur = self.total_tcp_buf.load(Ordering::Relaxed);
        loop {
            let avail = MAX_TOTAL_TCP_BUF.saturating_sub(cur);
            let take = want.min(avail);
            if take == 0 {
                return 0;
            }
            match self.total_tcp_buf.compare_exchange_weak(
                cur,
                cur + take,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return take,
                Err(v) => cur = v,
            }
        }
    }

    pub fn release_tcp_buf(&self, bytes: usize) {
        if bytes > 0 {
            self.total_tcp_buf.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    pub fn try_acquire_udp_flow(&self) -> bool {
        let mut cur = self.total_udp_flows.load(Ordering::Relaxed);
        loop {
            if cur >= MAX_UDP_FLOWS {
                return false;
            }
            match self.total_udp_flows.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(v) => cur = v,
            }
        }
    }

    pub fn release_udp_flow(&self) {
        self.total_udp_flows.fetch_sub(1, Ordering::AcqRel);
    }

    pub fn is_udp_fwd_reply(&self, guest_port: u16, local_port: u16) -> bool {
        self.udp_fwd_ports
            .iter()
            .any(|&(gp, lp)| gp == guest_port && lp == local_port)
    }

    /// Looks up the owning shard for an existing TCP flow, or assigns a shard
    /// when `assign_if_missing` is true (SYN). Returns `(target_shard, inserted_new)`.
    pub fn route_tcp(
        &self,
        key: FlowKey,
        assign_if_missing: bool,
        active_pairs: usize,
    ) -> Option<(usize, bool)> {
        let mut router = self.router.lock().unwrap();
        if let Some(&owner) = router.tcp_owners.get(&key) {
            return Some((owner, false));
        }
        if !assign_if_missing || router.tcp_owners.len() >= MAX_TCP_CONNS * 2 {
            return None;
        }
        let target = pick_shard(
            ipv4_flow_hash(6, key.0, key.1, key.2, key.3),
            active_pairs,
            self.num_workers,
            &router.running_workers,
        );
        router.tcp_owners.insert(key, target);
        Some((target, true))
    }

    /// Allocates an unused ephemeral remote port for an accepted `hostfwd=tcp`
    /// connection, registers its owning shard in `tcp_owners`, and returns
    /// `(remote_port, target_shard)`.
    pub fn register_hostfwd_tcp(
        &self,
        guest_ip: Ipv4Addr,
        guest_port: u16,
        gateway_ip: Ipv4Addr,
        active_pairs: usize,
    ) -> Option<(u16, usize)> {
        let mut router = self.router.lock().unwrap();
        for _ in 0..=MAX_TCP_CONNS {
            let p = self.next_ephemeral();
            let key = (guest_ip, guest_port, gateway_ip, p);
            if !router.tcp_owners.contains_key(&key) {
                let target = pick_shard(
                    ipv4_flow_hash(6, key.0, key.1, key.2, key.3),
                    active_pairs,
                    self.num_workers,
                    &router.running_workers,
                );
                router.tcp_owners.insert(key, target);
                return Some((p, target));
            }
        }
        None
    }

    pub fn unregister_tcp(&self, key: &FlowKey, owner: usize) {
        let mut router = self.router.lock().unwrap();
        if router.tcp_owners.get(key) == Some(&owner) {
            router.tcp_owners.remove(key);
        }
    }

    /// Looks up or assigns the owning shard for a UDP flow. Returns
    /// `(target_shard, inserted_new)`.
    pub fn route_udp(&self, key: FlowKey, active_pairs: usize) -> Option<(usize, bool)> {
        let mut router = self.router.lock().unwrap();
        if let Some(&owner) = router.udp_owners.get(&key) {
            return Some((owner, false));
        }
        if router.udp_owners.len() >= MAX_UDP_FLOWS * 2 {
            return None;
        }
        let target = pick_shard(
            ipv4_flow_hash(17, key.0, key.1, key.2, key.3),
            active_pairs,
            self.num_workers,
            &router.running_workers,
        );
        router.udp_owners.insert(key, target);
        Some((target, true))
    }

    pub fn unregister_udp(&self, key: &FlowKey, owner: usize) {
        let mut router = self.router.lock().unwrap();
        if router.udp_owners.get(key) == Some(&owner) {
            router.udp_owners.remove(key);
        }
    }
}

/// Maps a flow hash onto the worker serving `pair = hash % active_pairs`,
/// falling back to a running worker if the desired worker has not spawned yet.
fn pick_shard(hash: u32, active_pairs: usize, num_workers: usize, running: &[usize]) -> usize {
    let pairs = active_pairs.max(1);
    let pair = (hash as usize) % pairs;
    let desired = pair % num_workers.max(1);
    if running.contains(&desired) {
        desired
    } else if running.is_empty() {
        0
    } else {
        running[pair % running.len()]
    }
}

/// Symmetric 4-tuple hash identical to `virtio_net::flow_hash` for IPv4 TCP/UDP
/// so flow-to-shard assignment matches RX queue steering on every packet.
pub(super) fn ipv4_flow_hash(
    proto: u8,
    a_ip: Ipv4Addr,
    a_port: u16,
    b_ip: Ipv4Addr,
    b_port: u16,
) -> u32 {
    let a = (a_ip.octets(), a_port);
    let b = (b_ip.octets(), b_port);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let mut h = 0x811c_9dc5u32 ^ (proto as u32);
    for b in lo.0 {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    for b in lo.1.to_le_bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    for b in hi.0 {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    for b in hi.1.to_le_bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}
