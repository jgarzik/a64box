//! Pure-Rust, zero-dependency rootless user-mode network stack (`-netdev user`).
//!
//! Emulates QEMU's standard `10.0.2.0/24` virtual LAN:
//! - Guest IP (DHCP): `10.0.2.15`
//! - Gateway / host loopback alias: `10.0.2.2` (`52:55:0a:00:02:02`)
//! - DNS proxy: `10.0.2.3` (forwards UDP/53 to host `/etc/resolv.conf`)
//! - Outbound TCP/UDP NAT and inbound `hostfwd=tcp|udp` driven via `io_uring`
//!
//! Every frame parser validates lengths and bounds strictly so arbitrary or
//! malformed guest packets never panic or exceed connection limits.

mod cluster;
mod packet;
mod tcp;
mod udp;

pub(crate) use packet::downgrade_rx_frame;
#[cfg(test)]
pub use packet::{GATEWAY_IP, GATEWAY_MAC, VIRTIO_NET_HDR_F_NEEDS_CSUM, VIRTIO_NET_HDR_GSO_TCPV4};
pub use packet::{GUEST_IP, RxFrame};

use crate::dev::virtio::WorkerSignal;
use crate::io_uring::IoRing;
use cluster::{FlowKey, MAX_TCP_CONNS, MAX_TOTAL_TCP_BUF, ShardMsg, UserNetCluster};
use packet::{
    ETH_HLEN, ETH_TYPE_ARP, ETH_TYPE_IPV4, FrameEmitter, GATEWAY_IP as GW_IP, IP_PROTO_ICMP,
    IP_PROTO_TCP, IP_PROTO_UDP, TCP_ACK, TCP_GSO_MAX, TCP_RST, TCP_SYN,
};
use std::collections::HashMap;
use std::io;
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, UdpSocket};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tcp::{TcpFwdListener, TcpState, TcpTable};
use udp::{UdpFwdListener, UdpTable, discover_host_dns};

pub(super) const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardProto {
    Tcp,
    Udp,
}

/// Host-to-guest port forwarding rule (`hostfwd=tcp|udp:[hostaddr]:hostport-[guestaddr]:guestport`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostFwd {
    pub proto: ForwardProto,
    pub host_addr: Ipv4Addr,
    pub host_port: u16,
    pub guest_addr: Ipv4Addr,
    pub guest_port: u16,
}

impl HostFwd {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let (proto_s, rest) = spec
            .split_once(':')
            .ok_or_else(|| format!("invalid hostfwd {spec:?}"))?;
        let proto = match proto_s {
            "tcp" => ForwardProto::Tcp,
            "udp" => ForwardProto::Udp,
            _ => return Err(format!("unsupported hostfwd protocol {proto_s:?}")),
        };
        let (host_part, guest_part) = rest
            .split_once('-')
            .ok_or_else(|| format!("invalid hostfwd {spec:?}"))?;
        let (h_ip_s, h_port_s) = host_part
            .split_once(':')
            .ok_or_else(|| format!("invalid hostfwd host {host_part:?}"))?;
        let (g_ip_s, g_port_s) = guest_part
            .split_once(':')
            .ok_or_else(|| format!("invalid hostfwd guest {guest_part:?}"))?;
        let host_addr = if h_ip_s.is_empty() {
            Ipv4Addr::LOCALHOST
        } else {
            h_ip_s
                .parse::<Ipv4Addr>()
                .map_err(|_| format!("invalid hostfwd host IP {h_ip_s:?}"))?
        };
        let guest_addr = if g_ip_s.is_empty() {
            GUEST_IP
        } else {
            g_ip_s
                .parse::<Ipv4Addr>()
                .map_err(|_| format!("invalid hostfwd guest IP {g_ip_s:?}"))?
        };
        let host_port = h_port_s
            .parse::<u16>()
            .map_err(|_| format!("invalid hostfwd host port {h_port_s:?}"))?;
        let guest_port = g_port_s
            .parse::<u16>()
            .ok()
            .filter(|&p| p != 0)
            .ok_or_else(|| format!("invalid hostfwd guest port {g_port_s:?}"))?;
        Ok(Self {
            proto,
            host_addr,
            host_port,
            guest_addr,
            guest_port,
        })
    }
}

/// Captures `wait_ready_into` `(events, revents)` so `poll_host` skips
/// idle-socket syscalls on fds that were just polled for that direction and
/// reported no readiness.
pub(super) struct PollReadiness {
    active: bool,
    entries: HashMap<RawFd, (i16, i16)>,
}

impl PollReadiness {
    fn new() -> Self {
        Self {
            active: false,
            entries: HashMap::with_capacity(32),
        }
    }

    fn record(&mut self, fds: &[(RawFd, i16)], revents: &[i16]) {
        self.entries.clear();
        for (&(fd, ev), &rev) in fds.iter().zip(revents.iter()) {
            self.entries.insert(fd, (ev, rev));
        }
        self.active = true;
    }

    fn clear(&mut self) {
        self.active = false;
    }

    pub fn revents_for(&self, fd: RawFd, mask: i16) -> Option<i16> {
        if !self.active {
            return None;
        }
        let &(ev, rev) = self.entries.get(&fd)?;
        ((ev & mask) == mask).then_some(rev)
    }

    pub fn is_readable(&self, fd: RawFd) -> bool {
        match self.revents_for(fd, libc::POLLIN) {
            Some(rev) => rev & (libc::POLLIN | libc::POLLERR | libc::POLLHUP) != 0,
            None => true,
        }
    }

    pub fn is_writable(&self, fd: RawFd) -> bool {
        match self.revents_for(fd, libc::POLLOUT) {
            Some(rev) => rev & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0,
            None => true,
        }
    }
}

/// Lightweight handle kept by `VirtioNet` to lazily spawn sibling `UserNet`
/// shards (`1..num_workers`) sharing the same cluster state and limits.
#[derive(Clone)]
pub struct UserNetSpawner {
    cluster: Arc<UserNetCluster>,
}

impl UserNetSpawner {
    pub fn spawn_shard(&self, shard_id: usize, mac: [u8; 6]) -> UserNet {
        let cluster = Arc::clone(&self.cluster);
        let host_dns = cluster.host_dns;
        UserNet {
            ring: IoRing::new(256),
            emitter: FrameEmitter::new(mac),
            tcp: TcpTable::new(Arc::clone(&cluster), shard_id),
            udp: UdpTable::new(host_dns, Vec::new(), Arc::clone(&cluster), shard_id),
            tcp_fwds: Vec::new(),
            poll_fds: Vec::with_capacity(32),
            poll_revents: Vec::with_capacity(32),
            readiness: PollReadiness::new(),
            recv_buf: vec![0u8; TCP_GSO_MAX],
            inbox_scratch: Vec::with_capacity(32),
            cluster,
            shard_id,
        }
    }

    pub fn register_worker(&self, shard_id: usize, signal: Arc<WorkerSignal>) {
        self.cluster.register_worker(shard_id, signal);
    }

    pub fn num_workers(&self) -> usize {
        self.cluster.num_workers
    }
}

enum RouteCleanup {
    None,
    Tcp(FlowKey),
    Udp(FlowKey),
}

struct TxRoute {
    target: usize,
    cleanup: RouteCleanup,
}

impl TxRoute {
    fn plain(target: usize) -> Self {
        Self {
            target,
            cleanup: RouteCleanup::None,
        }
    }
}

/// Rootless user-mode network stack backed by `io_uring`.
pub struct UserNet {
    ring: IoRing,
    emitter: FrameEmitter,
    tcp: TcpTable,
    udp: UdpTable,
    tcp_fwds: Vec<TcpFwdListener>,
    poll_fds: Vec<(RawFd, i16)>,
    poll_revents: Vec<i16>,
    readiness: PollReadiness,
    recv_buf: Vec<u8>,
    inbox_scratch: Vec<ShardMsg>,
    cluster: Arc<UserNetCluster>,
    shard_id: usize,
}

impl UserNet {
    #[cfg(test)]
    pub fn new(guest_mac: [u8; 6], forwards: &[HostFwd]) -> io::Result<Self> {
        Self::new_sharded(guest_mac, forwards, 1)
    }

    pub fn new_sharded(
        guest_mac: [u8; 6],
        forwards: &[HostFwd],
        num_workers: usize,
    ) -> io::Result<Self> {
        let mut ring = IoRing::new(256);
        let mut tcp_fwds = Vec::new();
        let mut udp_fwds = Vec::new();
        let mut udp_fwd_ports = Vec::new();
        for fwd in forwards {
            let bind_addr = SocketAddrV4::new(fwd.host_addr, fwd.host_port);
            match fwd.proto {
                ForwardProto::Tcp => {
                    let listener = TcpListener::bind(bind_addr)?;
                    listener.set_nonblocking(true)?;
                    tcp_fwds.push(TcpFwdListener {
                        listener,
                        guest_ip: fwd.guest_addr,
                        guest_port: fwd.guest_port,
                    });
                }
                ForwardProto::Udp => {
                    let socket = UdpSocket::bind(bind_addr)?;
                    socket.set_nonblocking(true)?;
                    let local_port = socket.local_addr()?.port();
                    udp_fwd_ports.push((fwd.guest_port, local_port));
                    udp_fwds.push(UdpFwdListener {
                        socket,
                        guest_ip: fwd.guest_addr,
                        guest_port: fwd.guest_port,
                        last_peer: None,
                        local_port,
                    });
                }
            }
        }
        let host_dns = discover_host_dns(&mut ring);
        let cluster = UserNetCluster::new(num_workers, host_dns, udp_fwd_ports);
        Ok(Self {
            ring,
            emitter: FrameEmitter::new(guest_mac),
            tcp: TcpTable::new(Arc::clone(&cluster), 0),
            udp: UdpTable::new(host_dns, udp_fwds, Arc::clone(&cluster), 0),
            tcp_fwds,
            poll_fds: Vec::with_capacity(32),
            poll_revents: Vec::with_capacity(32),
            readiness: PollReadiness::new(),
            recv_buf: vec![0u8; TCP_GSO_MAX],
            inbox_scratch: Vec::with_capacity(32),
            cluster,
            shard_id: 0,
        })
    }

    /// Returns a handle for lazily spawning sibling shards (`1..num_workers`).
    pub fn spawner(&self) -> UserNetSpawner {
        UserNetSpawner {
            cluster: Arc::clone(&self.cluster),
        }
    }

    pub fn has_inbox_work(&self) -> bool {
        self.cluster.has_inbox_work(self.shard_id)
    }

    /// Processes cross-shard TX frames and accepted `hostfwd` streams queued
    /// for this shard.
    pub fn drain_inbox(&mut self) {
        if !self.cluster.is_multi_worker() {
            return;
        }
        let evicts = self.cluster.take_udp_evicts(self.shard_id);
        for _ in 0..evicts {
            if !self.udp.evict_oldest() {
                break;
            }
        }
        self.inbox_scratch.clear();
        self.cluster
            .drain_inbox(self.shard_id, &mut self.inbox_scratch);
        if self.inbox_scratch.is_empty() {
            return;
        }
        self.readiness.clear();
        let now = Instant::now();
        let msgs = std::mem::take(&mut self.inbox_scratch);
        for msg in msgs {
            match msg {
                ShardMsg::TxFrame(frame) => self.send_frame_local(&frame),
                ShardMsg::AcceptedTcp(accepted) => {
                    self.tcp.install_accepted(&mut self.emitter, accepted, now)
                }
            }
        }
    }

    /// Configures negotiated VirtIO-Net RX checksum and TSOv4 offloads.
    pub fn set_offloads(&mut self, guest_csum: bool, guest_tso4: bool) {
        self.emitter.set_offloads(guest_csum, guest_tso4);
    }

    /// Updates the guest's primary MAC address (e.g. from `VIRTIO_NET_CTRL_MAC_ADDR_SET`).
    pub fn set_guest_mac(&mut self, mac: [u8; 6]) {
        self.emitter.guest_mac = mac;
    }

    /// Drops queued RX frames on guest device reset so stale offloaded frames
    /// cannot leak into a reconfigured queue.
    pub fn clear_rx(&mut self) {
        self.emitter.clear_rx();
    }

    #[cfg(test)]
    pub fn tcp_fwd_port(&self, idx: usize) -> Option<u16> {
        self.tcp_fwds
            .get(idx)
            .and_then(|f| f.listener.local_addr().ok())
            .map(|a| a.port())
    }

    /// Consumes one outbound Ethernet frame transmitted by the guest, routing
    /// it to its owning shard when multi-worker sharding is active. Returns
    /// `false` if the target shard's inbox is full (caller applies TX backpressure).
    #[cfg(test)]
    pub fn send_frame(&mut self, frame: &[u8]) {
        let _ = self.send_frame_routed(frame, 1);
    }

    pub fn send_frame_routed(&mut self, frame: &[u8], active_pairs: usize) -> bool {
        if !self.cluster.is_multi_worker() {
            self.send_frame_local(frame);
            return true;
        }
        let Some(route) = self.route_tx_target(frame, active_pairs) else {
            return true;
        };
        if route.target == self.shard_id {
            self.send_frame_local(frame);
            return true;
        }
        if !self.cluster.push_msg_from(
            self.shard_id,
            route.target,
            ShardMsg::TxFrame(frame.to_vec()),
        ) {
            match route.cleanup {
                RouteCleanup::Tcp(key) => self.cluster.unregister_tcp(&key, route.target),
                RouteCleanup::Udp(key) => self.cluster.unregister_udp(&key, route.target),
                RouteCleanup::None => (),
            }
            return false;
        }
        true
    }

    fn route_tx_target(&self, frame: &[u8], active_pairs: usize) -> Option<TxRoute> {
        if frame.len() < ETH_HLEN {
            return None;
        }
        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
        match ethertype {
            ETH_TYPE_ARP => Some(TxRoute::plain(0)),
            ETH_TYPE_IPV4 => {
                let ip = &frame[ETH_HLEN..];
                if ip.len() < 20 || (ip[0] >> 4) != 4 {
                    return None;
                }
                let ihl = ((ip[0] & 0x0f) as usize) * 4;
                if ihl < 20 || ihl > ip.len() {
                    return None;
                }
                let raw_total = u16::from_be_bytes([ip[2], ip[3]]) as usize;
                let total_len = if raw_total == 0 { ip.len() } else { raw_total };
                if total_len < ihl || total_len > ip.len() {
                    return None;
                }
                if u16::from_be_bytes([ip[6], ip[7]]) & 0x3fff != 0 {
                    return None;
                }
                let proto = ip[9];
                let src = Ipv4Addr::new(ip[12], ip[13], ip[14], ip[15]);
                let dst = Ipv4Addr::new(ip[16], ip[17], ip[18], ip[19]);
                let body = &ip[ihl..total_len];
                match proto {
                    IP_PROTO_ICMP => Some(TxRoute::plain(0)),
                    IP_PROTO_TCP => {
                        if body.len() < 20 {
                            return None;
                        }
                        let data_off = ((body[12] >> 4) as usize) * 4;
                        if data_off < 20 || data_off > body.len() {
                            return None;
                        }
                        let sp = u16::from_be_bytes([body[0], body[1]]);
                        let dp = u16::from_be_bytes([body[2], body[3]]);
                        let key = (src, sp, dst, dp);
                        if self.tcp.contains_key(&key) {
                            return Some(TxRoute::plain(self.shard_id));
                        }
                        let is_syn = body[13] & (TCP_SYN | TCP_ACK | TCP_RST) == TCP_SYN;
                        match self.cluster.route_tcp(key, is_syn, active_pairs) {
                            Some((target, inserted)) => Some(TxRoute {
                                target,
                                cleanup: if inserted {
                                    RouteCleanup::Tcp(key)
                                } else {
                                    RouteCleanup::None
                                },
                            }),
                            None => Some(TxRoute::plain(self.shard_id)),
                        }
                    }
                    IP_PROTO_UDP => {
                        if body.len() < 8 {
                            return None;
                        }
                        let ulen = u16::from_be_bytes([body[4], body[5]]) as usize;
                        if ulen < 8 || ulen > body.len() {
                            return None;
                        }
                        let sp = u16::from_be_bytes([body[0], body[1]]);
                        let dp = u16::from_be_bytes([body[2], body[3]]);
                        if (sp == 68 && dp == 67)
                            || (dst == GW_IP && self.cluster.is_udp_fwd_reply(sp, dp))
                        {
                            return Some(TxRoute::plain(0));
                        }
                        let key = (src, sp, dst, dp);
                        if self.udp.contains_key(&key) {
                            return Some(TxRoute::plain(self.shard_id));
                        }
                        match self.cluster.route_udp(key, active_pairs) {
                            Some((target, inserted)) => Some(TxRoute {
                                target,
                                cleanup: if inserted {
                                    RouteCleanup::Udp(key)
                                } else {
                                    RouteCleanup::None
                                },
                            }),
                            None => Some(TxRoute::plain(self.shard_id)),
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn send_frame_local(&mut self, frame: &[u8]) {
        // Guest TX may open/close sockets (reusing fds) or open TCP windows /
        // enqueue `to_host` bytes, invalidating pre-TX poll readiness snapshots.
        self.readiness.clear();
        if frame.len() < ETH_HLEN {
            return;
        }
        let src_mac: [u8; 6] = frame[6..12].try_into().unwrap();
        if src_mac[0] & 1 == 0 && src_mac != [0; 6] {
            self.emitter.guest_mac = src_mac;
        }
        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
        let payload = &frame[ETH_HLEN..];
        match ethertype {
            ETH_TYPE_ARP => self.emitter.handle_arp(payload),
            ETH_TYPE_IPV4 => self.handle_ipv4(payload),
            _ => (),
        }
    }

    /// Polls host sockets/listeners and queues ready RX frames internally.
    #[cfg(test)]
    pub fn poll_rx(&mut self) {
        self.poll_rx_pairs(1);
    }

    pub fn poll_rx_pairs(&mut self, active_pairs: usize) {
        self.drain_inbox();
        self.poll_host(active_pairs);
    }

    /// Pops one queued RX frame (with its 10-byte `virtio_net_hdr` prefix) without polling.
    pub fn pop_rx_frame(&mut self) -> Option<RxFrame> {
        self.emitter.rx_queue.pop_front()
    }

    /// Returns undelivered RX frames back to the front of the queue in original order.
    pub fn requeue_rx(&mut self, frames: impl DoubleEndedIterator<Item = RxFrame>) {
        for frame in frames.rev() {
            self.emitter.rx_queue.push_front(frame);
        }
    }

    /// Recycles consumed RX frame buffers back into the internal pool.
    pub fn recycle_rx_frames(&mut self, frames: impl Iterator<Item = RxFrame>) {
        for frame in frames {
            self.emitter.recycle(frame.data);
        }
    }

    /// Polls host sockets/listeners and returns the next Ethernet frame for the guest.
    #[cfg(test)]
    pub fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        self.poll_host(1);
        let frame = self.emitter.rx_queue.pop_front()?;
        if frame.data.len() > out.len() {
            return None;
        }
        out[..frame.data.len()].copy_from_slice(&frame.data);
        Some(frame.data.len())
    }

    pub fn has_queued_rx(&self) -> bool {
        !self.emitter.rx_queue.is_empty()
    }

    pub fn drain_eventfd(&mut self, efd: RawFd) {
        let mut buf = [0u8; 8];
        let _ = self.ring.read_stream(efd, &mut buf);
    }

    /// Blocks via `io_uring` (`IORING_OP_POLL_ADD` + `IORING_OP_TIMEOUT`) until
    /// `wake_fd` or any active host socket/listener is ready, a TCP timer needs
    /// service, or `max_wait` elapses.
    pub fn wait_ready(&mut self, wake_fd: RawFd, rx_has_space: bool, max_wait: Option<Duration>) {
        self.poll_fds.clear();
        self.poll_fds.push((wake_fd, libc::POLLIN));
        let mut need_short_timeout = false;
        let can_rx = rx_has_space && self.emitter.can_enqueue();
        if can_rx {
            if self.cluster.tcp_conns_len() < MAX_TCP_CONNS {
                for fwd in &self.tcp_fwds {
                    self.poll_fds.push((fwd.listener.as_raw_fd(), libc::POLLIN));
                }
            }
            for fwd in &self.udp.fwds {
                self.poll_fds.push((fwd.socket.as_raw_fd(), libc::POLLIN));
            }
            for flow in &self.udp.flows {
                self.poll_fds.push((flow.socket.as_raw_fd(), libc::POLLIN));
            }
        }
        let total_buf = self.tcp.total_buffered();
        for conn in self.tcp.conns() {
            let mut ev = 0i16;
            match conn.state {
                TcpState::Connecting => {
                    ev |= libc::POLLOUT;
                    need_short_timeout = true;
                }
                TcpState::Established => {
                    if !conn.unacked.is_empty() {
                        need_short_timeout = true;
                    }
                    if can_rx && !conn.host_eof && total_buf < MAX_TOTAL_TCP_BUF {
                        let in_flight = conn.host_seq.wrapping_sub(conn.guest_ack) as usize;
                        if conn.guest_window > in_flight {
                            ev |= libc::POLLIN;
                        }
                    }
                    if !conn.to_host.is_empty() {
                        ev |= libc::POLLOUT;
                    }
                }
                TcpState::SynSent => {
                    if !conn.to_host.is_empty() {
                        ev |= libc::POLLOUT;
                    }
                }
                TcpState::FinWait => {
                    if conn.guest_ack != conn.host_seq {
                        need_short_timeout = true;
                    }
                    if !conn.to_host.is_empty() {
                        ev |= libc::POLLOUT;
                    }
                }
            }
            if ev != 0 {
                self.poll_fds.push((conn.stream.as_raw_fd(), ev));
            }
        }
        let base = if need_short_timeout {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(250)
        };
        let timeout = max_wait.map_or(base, |w| base.min(w));
        self.poll_revents.resize(self.poll_fds.len(), 0);
        if self
            .ring
            .wait_ready_into(&self.poll_fds, &mut self.poll_revents, timeout)
            .is_ok()
            && self.poll_fds.len() < 256
        {
            self.readiness
                .record(&self.poll_fds[1..], &self.poll_revents[1..]);
        } else {
            self.readiness.clear();
        }
    }

    fn handle_ipv4(&mut self, ip: &[u8]) {
        if ip.len() < 20 {
            return;
        }
        let version = ip[0] >> 4;
        let ihl = ((ip[0] & 0x0f) as usize) * 4;
        if version != 4 || ihl < 20 || ihl > ip.len() {
            return;
        }
        let raw_total_len = u16::from_be_bytes([ip[2], ip[3]]) as usize;
        // Linux TSOv4 TX frames may leave `ip.tot_len == 0` for the device to segment.
        let total_len = if raw_total_len == 0 {
            ip.len()
        } else {
            raw_total_len
        };
        if total_len < ihl || total_len > ip.len() {
            return;
        }
        // Reject IPv4 fragments (MF flag or non-zero fragment offset) rather than
        // misinterpreting fragment payloads as transport headers.
        if u16::from_be_bytes([ip[6], ip[7]]) & 0x3fff != 0 {
            return;
        }
        let proto = ip[9];
        let src = Ipv4Addr::new(ip[12], ip[13], ip[14], ip[15]);
        let dst = Ipv4Addr::new(ip[16], ip[17], ip[18], ip[19]);
        let body = &ip[ihl..total_len];
        match proto {
            IP_PROTO_ICMP => self.emitter.handle_icmp(src, dst, body),
            IP_PROTO_UDP => {
                self.udp
                    .handle_packet(&mut self.ring, &mut self.emitter, src, dst, body)
            }
            IP_PROTO_TCP => {
                self.tcp
                    .handle_packet(&mut self.ring, &mut self.emitter, src, dst, body)
            }
            _ => (),
        }
    }

    fn poll_host(&mut self, active_pairs: usize) {
        let now = Instant::now();
        self.tcp.accept_forwards(
            &mut self.ring,
            &mut self.emitter,
            &self.tcp_fwds,
            &self.readiness,
            active_pairs,
            now,
        );
        self.tcp.poll_conns(
            &mut self.ring,
            &mut self.emitter,
            &mut self.recv_buf,
            &self.readiness,
            now,
        );
        self.udp.poll(
            &mut self.ring,
            &mut self.emitter,
            &mut self.recv_buf,
            &self.readiness,
            now,
        );
        self.readiness.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::packet::{
        TCP_ACK, TCP_FIN, TCP_MSS, TCP_PSH, TCP_RST, TCP_SYN, TCP_WINDOW, internet_checksum,
        parse_tcp_wscale, transport_checksum,
    };
    use super::*;
    use std::io::{ErrorKind, Read, Write};
    use std::net::TcpStream;

    const TEST_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];

    fn make_ipv4_frame(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, body: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&GATEWAY_MAC);
        frame.extend_from_slice(&TEST_MAC);
        frame.extend_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        let total = (20 + body.len()) as u16;
        let ip_start = frame.len();
        frame.extend_from_slice(&[0x45, 0]);
        frame.extend_from_slice(&total.to_be_bytes());
        frame.extend_from_slice(&[0, 1, 0, 0, 64, proto, 0, 0]);
        frame.extend_from_slice(&src.octets());
        frame.extend_from_slice(&dst.octets());
        let cs = internet_checksum(&frame[ip_start..ip_start + 20]);
        frame[ip_start + 10..ip_start + 12].copy_from_slice(&cs.to_be_bytes());
        frame.extend_from_slice(body);
        frame
    }

    #[test]
    fn arp_icmp_and_dhcp_handshakes() {
        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();
        let mut rx = [0u8; 2048];

        // 1. ARP request for 10.0.2.2.
        let mut arp = Vec::new();
        arp.extend_from_slice(&[0xff; 6]);
        arp.extend_from_slice(&TEST_MAC);
        arp.extend_from_slice(&ETH_TYPE_ARP.to_be_bytes());
        arp.extend_from_slice(&[0, 1, 8, 0, 6, 4, 0, 1]);
        arp.extend_from_slice(&TEST_MAC);
        arp.extend_from_slice(&GUEST_IP.octets());
        arp.extend_from_slice(&[0; 6]);
        arp.extend_from_slice(&GATEWAY_IP.octets());
        net.send_frame(&arp);
        let n = net.recv_frame(&mut rx).unwrap();
        assert_eq!(&rx[..6], &TEST_MAC);
        assert_eq!(&rx[6..12], &GATEWAY_MAC);
        assert_eq!(u16::from_be_bytes([rx[20], rx[21]]), 2); // ARP reply
        assert!(n >= 42);

        // 2. ICMP echo request -> echo reply.
        let mut icmp = [8, 0, 0, 0, 0x12, 0x34, 0, 1, b'h', b'i'];
        let cs = internet_checksum(&icmp);
        icmp[2..4].copy_from_slice(&cs.to_be_bytes());
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_ICMP, &icmp));
        let n = net.recv_frame(&mut rx).unwrap();
        assert_eq!(rx[ETH_HLEN + 20], 0); // Echo reply
        assert_eq!(&rx[ETH_HLEN + 28..n], b"hi");

        // 3. DHCP DISCOVER -> DHCPOFFER assigning 10.0.2.15.
        let mut bootp = vec![0u8; 244];
        bootp[0] = 1;
        bootp[4..8].copy_from_slice(&0xdead_beefu32.to_be_bytes());
        bootp[28..34].copy_from_slice(&TEST_MAC);
        bootp[236..240].copy_from_slice(&[99, 130, 83, 99]);
        bootp[240..244].copy_from_slice(&[53, 1, 1, 255]);
        let mut udp = Vec::new();
        udp.extend_from_slice(&68u16.to_be_bytes());
        udp.extend_from_slice(&67u16.to_be_bytes());
        udp.extend_from_slice(&((8 + bootp.len()) as u16).to_be_bytes());
        udp.extend_from_slice(&[0, 0]);
        udp.extend_from_slice(&bootp);
        net.send_frame(&make_ipv4_frame(
            Ipv4Addr::UNSPECIFIED,
            Ipv4Addr::BROADCAST,
            IP_PROTO_UDP,
            &udp,
        ));
        let n = net.recv_frame(&mut rx).unwrap();
        assert!(n > ETH_HLEN + 20 + 8 + 240);
        let yiaddr = &rx[ETH_HLEN + 20 + 8 + 16..ETH_HLEN + 20 + 8 + 20];
        assert_eq!(yiaddr, &GUEST_IP.octets());
    }

    #[test]
    fn tcp_hostfwd_end_to_end_echo() {
        let fwd = HostFwd::parse("tcp::0-:22").unwrap();
        let mut net = UserNet::new(TEST_MAC, &[fwd]).unwrap();
        let host_port = net.tcp_fwd_port(0).unwrap();

        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, host_port)).unwrap();
        client.set_nonblocking(true).unwrap();

        // Poll UserNet: should deliver SYN to guest:22.
        let mut rx = [0u8; 2048];
        let mut got_syn = None;
        for _ in 0..50 {
            if let Some(n) = net.recv_frame(&mut rx) {
                got_syn = Some(rx[..n].to_vec());
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let syn = got_syn.expect("hostfwd did not emit SYN");
        let tcp = &syn[ETH_HLEN + 20..];
        let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
        let host_isn = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        assert_eq!(dst_port, 22);
        assert_ne!(tcp[13] & TCP_SYN, 0);

        // Guest replies SYN-ACK.
        let guest_isn = 0x5555_0000u32;
        let mut synack = vec![0u8; 20];
        synack[0..2].copy_from_slice(&22u16.to_be_bytes());
        synack[2..4].copy_from_slice(&src_port.to_be_bytes());
        synack[4..8].copy_from_slice(&guest_isn.to_be_bytes());
        synack[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
        synack[12] = 0x50;
        synack[13] = TCP_SYN | TCP_ACK;
        synack[14..16].copy_from_slice(&TCP_WINDOW.to_be_bytes());
        net.send_frame(&make_ipv4_frame(
            GUEST_IP,
            GATEWAY_IP,
            IP_PROTO_TCP,
            &synack,
        ));
        assert!(net.recv_frame(&mut rx).is_some()); // ACK

        // Host writes "ping" -> guest receives PSH+ACK with "ping".
        client.write_all(b"ping").unwrap();
        let mut got_data = None;
        for _ in 0..50 {
            if let Some(n) = net.recv_frame(&mut rx) {
                got_data = Some(rx[..n].to_vec());
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let pkt = got_data.expect("guest did not receive hostfwd payload");
        assert_eq!(&pkt[ETH_HLEN + 40..], b"ping");

        // Guest sends "pong" back -> host reads "pong".
        let mut pong = vec![0u8; 20];
        pong[0..2].copy_from_slice(&22u16.to_be_bytes());
        pong[2..4].copy_from_slice(&src_port.to_be_bytes());
        pong[4..8].copy_from_slice(&guest_isn.wrapping_add(1).to_be_bytes());
        pong[8..12].copy_from_slice(&host_isn.wrapping_add(5).to_be_bytes());
        pong[12] = 0x50;
        pong[13] = TCP_PSH | TCP_ACK;
        pong[14..16].copy_from_slice(&TCP_WINDOW.to_be_bytes());
        pong.extend_from_slice(b"pong");
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &pong));
        let mut reply = [0u8; 4];
        for _ in 0..50 {
            if client.read_exact(&mut reply).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(&reply, b"pong");
    }

    #[test]
    fn malformed_frames_never_panic() {
        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();
        for len in 0..80 {
            let buf: Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
            net.send_frame(&buf);
        }
        assert!(HostFwd::parse("tcp::2222-:22").is_ok());
        assert!(HostFwd::parse("udp:127.0.0.1:5353-10.0.2.15:53").is_ok());
        assert!(HostFwd::parse("sctp::1-:2").is_err());
        assert!(HostFwd::parse("tcp::2222-:0").is_err());
    }

    #[test]
    fn tcp_bulk_download_respects_guest_window_and_completes_without_stall() {
        // Host server writes 128 KiB and closes; guest enforces a strict 8 KiB
        // receive window (dropping any out-of-window segment just like Linux TCP).
        const TOTAL: usize = 128 * 1024;
        const WIN: u16 = 8192;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let payload: Vec<u8> = (0..TOTAL).map(|i| (i & 0xff) as u8).collect();
            s.write_all(&payload).unwrap();
        });

        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();
        let guest_port = 40000u16;
        let guest_isn = 0x1000_0000u32;

        // Guest sends SYN to 10.0.2.2:port with window = 8 KiB.
        let mut syn = vec![0u8; 20];
        syn[0..2].copy_from_slice(&guest_port.to_be_bytes());
        syn[2..4].copy_from_slice(&port.to_be_bytes());
        syn[4..8].copy_from_slice(&guest_isn.to_be_bytes());
        syn[12] = 0x50;
        syn[13] = TCP_SYN;
        syn[14..16].copy_from_slice(&WIN.to_be_bytes());
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &syn));

        let mut rx = [0u8; 2048];
        let mut host_seq_next = 0u32;
        let mut got_synack = false;
        for _ in 0..100 {
            if let Some(n) = net.recv_frame(&mut rx) {
                let tcp = &rx[ETH_HLEN + 20..n];
                let flags = tcp[13];
                if flags & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK {
                    let isn = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                    host_seq_next = isn.wrapping_add(1);
                    got_synack = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(got_synack, "did not receive SYN+ACK");

        // Send initial ACK completing handshake.
        let send_ack = |net: &mut UserNet, ack_num: u32| {
            let mut ack = vec![0u8; 20];
            ack[0..2].copy_from_slice(&guest_port.to_be_bytes());
            ack[2..4].copy_from_slice(&port.to_be_bytes());
            ack[4..8].copy_from_slice(&guest_isn.wrapping_add(1).to_be_bytes());
            ack[8..12].copy_from_slice(&ack_num.to_be_bytes());
            ack[12] = 0x50;
            ack[13] = TCP_ACK;
            ack[14..16].copy_from_slice(&WIN.to_be_bytes());
            net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &ack));
        };
        send_ack(&mut net, host_seq_next);

        // Drain frames, asserting NO segment ever exceeds `[acked .. acked + WIN)`
        // and that the entire 128 KiB payload arrives in order before FIN.
        let mut acked = host_seq_next;
        let mut received = Vec::with_capacity(TOTAL);
        let mut got_fin = false;
        let mut unacked_pkts = 0usize;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !got_fin && Instant::now() < deadline {
            if let Some(n) = net.recv_frame(&mut rx) {
                let tcp = &rx[ETH_HLEN + 20..n];
                let hdr_len = ((tcp[12] >> 4) as usize) * 4;
                let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                let flags = tcp[13];
                let data = &tcp[hdr_len..];
                if !data.is_empty() {
                    let end_off = seq.wrapping_add(data.len() as u32).wrapping_sub(acked) as usize;
                    assert!(
                        end_off <= WIN as usize,
                        "segment overflowed guest TCP window: end_off={end_off} > WIN={WIN}"
                    );
                    if seq == host_seq_next {
                        received.extend_from_slice(data);
                        host_seq_next = host_seq_next.wrapping_add(data.len() as u32);
                        unacked_pkts += 1;
                    }
                }
                if flags & TCP_FIN != 0 && seq.wrapping_add(data.len() as u32) == host_seq_next {
                    host_seq_next = host_seq_next.wrapping_add(1);
                    got_fin = true;
                }
                // Drain up to 16 frames before ACKing (just like VirtIO-Net worker
                // bursting frames into the guest RX ring before Linux softirq ACKs).
                if unacked_pkts >= 16 || got_fin {
                    acked = host_seq_next;
                    send_ack(&mut net, acked);
                    unacked_pkts = 0;
                }
            } else {
                if host_seq_next != acked {
                    acked = host_seq_next;
                    send_ack(&mut net, acked);
                    unacked_pkts = 0;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        srv.join().unwrap();
        assert!(
            got_fin,
            "stream stalled after {} / {} bytes",
            received.len(),
            TOTAL
        );
        assert_eq!(received.len(), TOTAL);
    }

    #[test]
    fn tcp_wscale_and_gso_tso4_offload() {
        const TOTAL: usize = 256 * 1024;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let expected: Vec<u8> = (0..TOTAL).map(|i| ((i * 131) ^ (i >> 7)) as u8).collect();
        let payload = expected.clone();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            s.write_all(&payload).unwrap();
        });

        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();
        net.set_offloads(true, true);
        let guest_port = 40001u16;
        let guest_isn = 0x2000_0000u32;

        // Guest SYN offering RFC-7323 Window Scale shift 7 (advertised window = 4096 << 7 = 512 KiB).
        let mut syn = vec![0u8; 24];
        syn[0..2].copy_from_slice(&guest_port.to_be_bytes());
        syn[2..4].copy_from_slice(&port.to_be_bytes());
        syn[4..8].copy_from_slice(&guest_isn.to_be_bytes());
        syn[12] = 0x60; // 24-byte header
        syn[13] = TCP_SYN;
        syn[14..16].copy_from_slice(&65535u16.to_be_bytes());
        syn[20..24].copy_from_slice(&[3, 3, 7, 1]); // WScale=7 + NOP
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &syn));

        let mut host_seq_next = 0u32;
        let mut saw_synack_wscale = false;
        for _ in 0..100 {
            net.poll_rx();
            if let Some(frame) = net.pop_rx_frame() {
                let tcp = &frame.data[ETH_HLEN + 20..];
                if tcp[13] & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK {
                    let hdr_len = ((tcp[12] >> 4) as usize) * 4;
                    assert_eq!(parse_tcp_wscale(&tcp[20..hdr_len]), Some(0));
                    host_seq_next =
                        u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]).wrapping_add(1);
                    saw_synack_wscale = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(saw_synack_wscale, "SYN+ACK missing Window Scale option");

        // Send ACK with raw window=4096 (scaled = 512 KiB >> 64 KiB) so UserNet emits GSO super-packets.
        let send_ack = |net: &mut UserNet, ack_num: u32| {
            let mut ack = vec![0u8; 20];
            ack[0..2].copy_from_slice(&guest_port.to_be_bytes());
            ack[2..4].copy_from_slice(&port.to_be_bytes());
            ack[4..8].copy_from_slice(&guest_isn.wrapping_add(1).to_be_bytes());
            ack[8..12].copy_from_slice(&ack_num.to_be_bytes());
            ack[12] = 0x50;
            ack[13] = TCP_ACK;
            ack[14..16].copy_from_slice(&4096u16.to_be_bytes());
            net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &ack));
        };
        send_ack(&mut net, host_seq_next);

        let mut received = Vec::with_capacity(TOTAL);
        let mut saw_gso_frame = false;
        let mut got_fin = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !got_fin && Instant::now() < deadline {
            net.poll_rx();
            if let Some(frame) = net.pop_rx_frame() {
                let tcp = &frame.data[ETH_HLEN + 20..];
                let hdr_len = ((tcp[12] >> 4) as usize) * 4;
                let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                let flags = tcp[13];
                let data = &tcp[hdr_len..];
                if data.len() > TCP_MSS {
                    saw_gso_frame = true;
                    assert_eq!(frame.hdr[0], VIRTIO_NET_HDR_F_NEEDS_CSUM);
                    assert_eq!(frame.hdr[1], VIRTIO_NET_HDR_GSO_TCPV4);
                    assert_eq!(u16::from_le_bytes([frame.hdr[2], frame.hdr[3]]), 54);
                    assert_eq!(
                        u16::from_le_bytes([frame.hdr[4], frame.hdr[5]]),
                        TCP_MSS as u16
                    );
                    assert_eq!(u16::from_le_bytes([frame.hdr[6], frame.hdr[7]]), 34);
                    assert_eq!(u16::from_le_bytes([frame.hdr[8], frame.hdr[9]]), 16);
                }
                if !data.is_empty() && seq == host_seq_next {
                    received.extend_from_slice(data);
                    host_seq_next = host_seq_next.wrapping_add(data.len() as u32);
                }
                if flags & TCP_FIN != 0 && seq.wrapping_add(data.len() as u32) == host_seq_next {
                    host_seq_next = host_seq_next.wrapping_add(1);
                    got_fin = true;
                }
                send_ack(&mut net, host_seq_next);
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        srv.join().unwrap();
        assert!(got_fin);
        assert!(
            saw_gso_frame,
            "expected at least one GSO_TCPV4 super-packet"
        );
        assert_eq!(received, expected);
    }

    #[test]
    fn rejects_ipv4_fragments_and_spoofed_udp_senders() {
        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();

        // 1. Fragmented IPv4 ICMP Echo Request (frag_offset = 1) must be dropped.
        let icmp = [8, 0, 0, 0, 0, 1, 0, 1];
        let mut frame = make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_ICMP, &icmp);
        frame[ETH_HLEN + 6..ETH_HLEN + 8].copy_from_slice(&0x0001u16.to_be_bytes());
        net.send_frame(&frame);
        assert!(net.pop_rx_frame().is_none());

        // 2. Outbound UDP flow must drop packets from any third-party sender.
        let target_sock = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        let target_port = target_sock.local_addr().unwrap().port();
        let mut udp = vec![0u8; 12];
        udp[0..2].copy_from_slice(&50000u16.to_be_bytes());
        udp[2..4].copy_from_slice(&target_port.to_be_bytes());
        udp[4..6].copy_from_slice(&12u16.to_be_bytes());
        udp[8..12].copy_from_slice(b"ping");
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_UDP, &udp));
        assert_eq!(net.udp.flows.len(), 1);
        let flow_addr = net.udp.flows[0].socket.local_addr().unwrap();

        let spoofer = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        spoofer.send_to(b"spoofed", flow_addr).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        net.poll_rx();
        assert!(net.pop_rx_frame().is_none(), "spoofed UDP packet leaked");

        // Real target reply succeeds (and <= MAX_UDP_PAYLOAD).
        let mut req_buf = [0u8; 16];
        let (_, peer) = target_sock.recv_from(&mut req_buf).unwrap();
        target_sock.send_to(b"pong", peer).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        net.poll_rx();
        let reply = net.pop_rx_frame().expect("expected legitimate UDP reply");
        assert_eq!(&reply.data[ETH_HLEN + 20 + 8..], b"pong");
    }

    #[test]
    fn tcp_synsent_drops_early_data_and_acks_dup_fin_and_downgrades_offloads() {
        let fwd = HostFwd::parse("tcp:127.0.0.1:0-:8080").unwrap();
        let mut net = UserNet::new(TEST_MAC, &[fwd]).unwrap();
        let port = net.tcp_fwd_port(0).unwrap();

        let mut client = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
        client.set_nonblocking(true).unwrap();

        // Poll until inbound SYN is queued (state = SynSent).
        let mut syn_frame = None;
        for _ in 0..50 {
            net.poll_rx();
            if let Some(f) = net.pop_rx_frame() {
                syn_frame = Some(f);
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let syn_frame = syn_frame.expect("expected inbound SYN");
        let syn_tcp = &syn_frame.data[ETH_HLEN + 20..];
        let remote_port = u16::from_be_bytes([syn_tcp[0], syn_tcp[1]]);
        let host_isn = u32::from_be_bytes([syn_tcp[4], syn_tcp[5], syn_tcp[6], syn_tcp[7]]);

        // Pre-handshake PSH|ACK with payload must be ignored in SynSent.
        let mut early = vec![0u8; 25];
        early[0..2].copy_from_slice(&8080u16.to_be_bytes());
        early[2..4].copy_from_slice(&remote_port.to_be_bytes());
        early[4..8].copy_from_slice(&0u32.to_be_bytes());
        early[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
        early[12] = 0x50;
        early[13] = TCP_PSH | TCP_ACK;
        early[14..16].copy_from_slice(&4096u16.to_be_bytes());
        early[20..25].copy_from_slice(b"early");
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &early));
        let mut buf = [0u8; 16];
        assert!(matches!(
            std::io::Read::read(&mut client, &mut buf),
            Err(ref e) if e.kind() == ErrorKind::WouldBlock
        ));

        // Complete handshake with SYN|ACK.
        let guest_isn = 0x5555_0000u32;
        let mut synack = vec![0u8; 20];
        synack[0..2].copy_from_slice(&8080u16.to_be_bytes());
        synack[2..4].copy_from_slice(&remote_port.to_be_bytes());
        synack[4..8].copy_from_slice(&guest_isn.to_be_bytes());
        synack[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
        synack[12] = 0x50;
        synack[13] = TCP_SYN | TCP_ACK;
        synack[14..16].copy_from_slice(&4096u16.to_be_bytes());
        net.send_frame(&make_ipv4_frame(
            GUEST_IP,
            GATEWAY_IP,
            IP_PROTO_TCP,
            &synack,
        ));
        assert!(net.pop_rx_frame().is_some()); // ACK

        // Send guest FIN twice; both must elicit an ACK.
        let mut fin = vec![0u8; 20];
        fin[0..2].copy_from_slice(&8080u16.to_be_bytes());
        fin[2..4].copy_from_slice(&remote_port.to_be_bytes());
        fin[4..8].copy_from_slice(&guest_isn.wrapping_add(1).to_be_bytes());
        fin[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
        fin[12] = 0x50;
        fin[13] = TCP_FIN | TCP_ACK;
        fin[14..16].copy_from_slice(&4096u16.to_be_bytes());
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &fin));
        assert!(net.pop_rx_frame().is_some(), "first FIN must be ACKed");
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &fin));
        assert!(
            net.pop_rx_frame().is_some(),
            "retransmitted FIN must be ACKed"
        );

        // Downgrading offloads drops queued GSO/CSUM frames.
        net.set_offloads(true, true);
        net.emitter.enqueue_rx_with_hdr(
            [
                VIRTIO_NET_HDR_F_NEEDS_CSUM,
                VIRTIO_NET_HDR_GSO_TCPV4,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            vec![0u8; 100],
        );
        net.set_offloads(false, false);
        assert!(net.pop_rx_frame().is_none());
    }

    #[test]
    fn hostfwd_parse_and_tcp_wscale_and_checksums_pure_unit() {
        // HostFwd::parse valid cases and defaults.
        assert_eq!(
            HostFwd::parse("tcp::2222-:22"),
            Ok(HostFwd {
                proto: ForwardProto::Tcp,
                host_addr: Ipv4Addr::LOCALHOST,
                host_port: 2222,
                guest_addr: GUEST_IP,
                guest_port: 22,
            })
        );
        assert_eq!(
            HostFwd::parse("udp:127.0.0.1:5353-10.0.2.20:53"),
            Ok(HostFwd {
                proto: ForwardProto::Udp,
                host_addr: Ipv4Addr::LOCALHOST,
                host_port: 5353,
                guest_addr: Ipv4Addr::new(10, 0, 2, 20),
                guest_port: 53,
            })
        );
        // Ephemeral host port 0 is valid (OS-assigned), matching QEMU.
        assert_eq!(HostFwd::parse("tcp::0-:22").unwrap().host_port, 0);
        // HostFwd::parse invalid cases.
        for bad in [
            "",
            "icmp::1-:1",
            "tcp:2222-22",
            "tcp::2222-:0",
            "tcp:not-an-ip:2222-:22",
            "tcp::2222-badip:22",
            "tcp::70000-:22",
            "tcp::2222-:70000",
        ] {
            assert!(HostFwd::parse(bad).is_err(), "expected error for {bad:?}");
        }

        // parse_tcp_wscale edge cases: empty, EOL, NOP padding, valid shift, clamp >14, malformed.
        assert_eq!(parse_tcp_wscale(&[]), None);
        assert_eq!(parse_tcp_wscale(&[0, 3, 3, 7]), None); // EOL stops parsing
        assert_eq!(parse_tcp_wscale(&[1, 1, 3, 3, 7]), Some(7));
        assert_eq!(parse_tcp_wscale(&[2, 4, 0x05, 0xb4, 3, 3, 14]), Some(14));
        assert_eq!(parse_tcp_wscale(&[3, 3, 25]), Some(14)); // RFC 7323 clamps to 14
        assert_eq!(parse_tcp_wscale(&[3, 2, 7]), None); // wrong length
        assert_eq!(parse_tcp_wscale(&[3, 3]), None); // truncated
        assert_eq!(parse_tcp_wscale(&[4, 0, 3, 3, 5]), None); // zero-length option aborts cleanly

        // Internet and transport checksums (RFC 1071 odd-length and carry wrap).
        let hdr = [
            0x45, 0x00, 0x00, 0x73, 0x00, 0x00, 0x40, 0x00, 0x40, 0x11, 0x00, 0x00, 0xc0, 0xa8,
            0x00, 0x01, 0xc0, 0xa8, 0x00, 0xc7,
        ];
        let csum = internet_checksum(&hdr);
        assert_eq!(csum, 0xb861);
        let mut verified = hdr;
        verified[10..12].copy_from_slice(&csum.to_be_bytes());
        assert_eq!(internet_checksum(&verified), 0);
        // Odd-length payload checksum self-verifies (checksum at even byte offset 2..4).
        let mut odd = vec![0x12, 0x34, 0x00, 0x00, 0x56];
        let c = internet_checksum(&odd);
        odd[2..4].copy_from_slice(&c.to_be_bytes());
        assert_eq!(internet_checksum(&odd), 0);
        // Transport checksum over pseudo-header + segment.
        let mut tcp_seg = vec![0u8; 21];
        tcp_seg[0..2].copy_from_slice(&12345u16.to_be_bytes());
        tcp_seg[2..4].copy_from_slice(&80u16.to_be_bytes());
        tcp_seg[12] = 0x50;
        tcp_seg[20] = 0xAB;
        let tcsum = transport_checksum(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &tcp_seg);
        tcp_seg[16..18].copy_from_slice(&tcsum.to_be_bytes());
        assert_eq!(
            transport_checksum(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &tcp_seg),
            0
        );
    }

    #[test]
    fn tcp_hostfwd_concurrent_clients_and_rst_teardown() {
        let mut net = UserNet::new(
            [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
            &[HostFwd {
                proto: ForwardProto::Tcp,
                host_addr: Ipv4Addr::LOCALHOST,
                host_port: 0,
                guest_addr: GUEST_IP,
                guest_port: 9090,
            }],
        )
        .unwrap();
        let port = net.tcp_fwds[0].listener.local_addr().unwrap().port();

        // Open 4 simultaneous host connections and verify each receives a distinct SYN.
        let mut clients = Vec::new();
        for _ in 0..4 {
            let s = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            s.set_nonblocking(true).unwrap();
            clients.push(s);
        }
        let mut syns = Vec::new();
        for _ in 0..50 {
            net.poll_rx();
            while let Some(f) = net.pop_rx_frame() {
                if f.data.len() >= 54 && f.data[23] == IP_PROTO_TCP {
                    let remote_port = u16::from_be_bytes([f.data[34], f.data[35]]);
                    let host_isn =
                        u32::from_be_bytes([f.data[38], f.data[39], f.data[40], f.data[41]]);
                    syns.push((remote_port, host_isn));
                }
            }
            if syns.len() == 4 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(syns.len(), 4, "expected 4 inbound SYNs for 4 host clients");

        // Send RST from guest on all 4 connections; UserNet must drop them cleanly.
        for &(remote_port, host_isn) in &syns {
            let mut rst = vec![0u8; 20];
            rst[0..2].copy_from_slice(&9090u16.to_be_bytes());
            rst[2..4].copy_from_slice(&remote_port.to_be_bytes());
            rst[4..8].copy_from_slice(&0x1000u32.to_be_bytes());
            rst[8..12].copy_from_slice(&host_isn.wrapping_add(1).to_be_bytes());
            rst[12] = 0x50;
            rst[13] = TCP_RST | TCP_ACK;
            net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &rst));
        }
        net.poll_rx();
        assert!(
            net.tcp.is_empty(),
            "all RST connections must be reclaimed immediately"
        );
        drop(clients);
    }

    #[test]
    fn poll_readiness_checks_requested_event_mask_and_clears_on_tx() {
        let mut r = PollReadiness::new();
        // Unrecorded / inactive readiness conservatively reports ready.
        assert!(r.is_readable(10));
        assert!(r.is_writable(10));

        // fd 10 polled for POLLOUT only (returned 0): write is idle, read was NOT polled -> true.
        // fd 11 polled for POLLIN only (returned POLLIN): read is ready, write was NOT polled -> true.
        // fd 12 polled for POLLIN | POLLOUT (returned 0): both idle.
        r.record(
            &[
                (10, libc::POLLOUT),
                (11, libc::POLLIN),
                (12, libc::POLLIN | libc::POLLOUT),
            ],
            &[0, libc::POLLIN, 0],
        );
        assert!(r.is_readable(10));
        assert!(!r.is_writable(10));
        assert_eq!(r.revents_for(10, libc::POLLIN), None);
        assert_eq!(r.revents_for(10, libc::POLLOUT), Some(0));

        assert!(r.is_readable(11));
        assert!(r.is_writable(11));

        assert!(!r.is_readable(12));
        assert!(!r.is_writable(12));

        r.clear();
        assert!(r.is_readable(12));
        assert!(r.is_writable(12));
    }

    #[test]
    fn sharded_cluster_enforces_global_tcp_conn_and_buf_caps() {
        let s0 = UserNet::new_sharded(TEST_MAC, &[], 4).unwrap();
        let spawner = s0.spawner();
        assert_eq!(spawner.num_workers(), 4);
        let s1 = spawner.spawn_shard(1, TEST_MAC);
        let cluster = &s0.cluster;

        // Acquire MAX_TCP_CONNS globally across shards; 129th must fail.
        for _ in 0..MAX_TCP_CONNS {
            assert!(cluster.try_acquire_tcp_conn());
        }
        assert!(!s1.cluster.try_acquire_tcp_conn());
        for _ in 0..MAX_TCP_CONNS {
            cluster.release_tcp_conn();
        }
        assert_eq!(cluster.tcp_conns_len(), 0);

        // Buffer reservations cap strictly at MAX_TOTAL_TCP_BUF globally.
        let half = MAX_TOTAL_TCP_BUF / 2;
        assert_eq!(cluster.reserve_tcp_buf(half), half);
        assert_eq!(s1.cluster.reserve_tcp_buf(MAX_TOTAL_TCP_BUF), half);
        assert_eq!(cluster.reserve_tcp_buf(1), 0);
        cluster.release_tcp_buf(MAX_TOTAL_TCP_BUF);
        assert_eq!(cluster.total_tcp_buf(), 0);
    }

    #[test]
    fn reordered_stale_ack_never_overshoots_or_zeroes_guest_window() {
        // Reproduces cross-queue ACK reordering under multiqueue virtio-net:
        // 1) A newer ACK advances `guest_ack` while shrinking `win` (same right edge),
        //    followed by a stale older ACK carrying the larger earlier `win`.
        //    The stale ACK must NOT overwrite `guest_window` and push the window
        //    right edge past what the guest actually advertised.
        // 2) A window-open ACK (`win=8192`) followed by a reordered equal-ACK
        //    zero-window (`win=0`) must NOT zero `guest_window` and stall the flow.
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.write_all(&vec![0x42u8; 64 * 1024]);
        });

        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();
        let guest_port = 41234u16;
        let guest_isn = 0x2000_0000u32;

        // Establish connection with initial window 8192 (no wscale).
        let mut syn = vec![0u8; 20];
        syn[0..2].copy_from_slice(&guest_port.to_be_bytes());
        syn[2..4].copy_from_slice(&port.to_be_bytes());
        syn[4..8].copy_from_slice(&guest_isn.to_be_bytes());
        syn[12] = 0x50;
        syn[13] = TCP_SYN;
        syn[14..16].copy_from_slice(&8192u16.to_be_bytes());
        net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &syn));

        let mut rx = [0u8; 2048];
        let mut host_isn = 0u32;
        for _ in 0..100 {
            if let Some(n) = net.recv_frame(&mut rx) {
                let tcp = &rx[ETH_HLEN + 20..n];
                if tcp[13] & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK {
                    host_isn = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_ne!(host_isn, 0);
        let base_seq = host_isn.wrapping_add(1);

        let send_ack = |net: &mut UserNet, ack_num: u32, win: u16| {
            let mut ack = vec![0u8; 20];
            ack[0..2].copy_from_slice(&guest_port.to_be_bytes());
            ack[2..4].copy_from_slice(&port.to_be_bytes());
            ack[4..8].copy_from_slice(&guest_isn.wrapping_add(1).to_be_bytes());
            ack[8..12].copy_from_slice(&ack_num.to_be_bytes());
            ack[12] = 0x50;
            ack[13] = TCP_ACK;
            ack[14..16].copy_from_slice(&win.to_be_bytes());
            net.send_frame(&make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &ack));
        };

        // Complete handshake and let UserNet fill the 8192-byte window.
        send_ack(&mut net, base_seq, 8192);
        let mut received_end = base_seq;
        for _ in 0..100 {
            if let Some(n) = net.recv_frame(&mut rx) {
                let tcp = &rx[ETH_HLEN + 20..n];
                let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                let dlen = tcp.len() - ((tcp[12] >> 4) as usize) * 4;
                if dlen > 0 {
                    received_end = seq.wrapping_add(dlen as u32);
                }
                if received_end.wrapping_sub(base_seq) >= 4096 {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(received_end.wrapping_sub(base_seq) >= 4096);

        // Case 1: Newer ACK advances ack to `base_seq + 4096` with reduced window 4096
        // (right edge = base_seq + 8192), followed by stale ACK for `base_seq` with old window 8192.
        send_ack(&mut net, base_seq.wrapping_add(4096), 4096);
        send_ack(&mut net, base_seq, 8192);
        assert_eq!(
            net.tcp.conns()[0].guest_window,
            4096,
            "stale ACK overwrote guest_window and overshot receiver window right edge"
        );

        // Case 2: Non-stale equal-(seq,ack) zero/smaller window update (RFC 9293 §3.10.7.4)
        // must be honored so UserNet stops sending when the guest closes its receive window,
        // and must not be miscounted as a duplicate ACK (RFC 5681 §2).
        send_ack(&mut net, base_seq.wrapping_add(4096), 8192);
        assert_eq!(net.tcp.conns()[0].guest_window, 8192);
        send_ack(&mut net, base_seq.wrapping_add(4096), 2048);
        assert_eq!(net.tcp.conns()[0].guest_window, 2048);
        assert_eq!(net.tcp.conns()[0].dup_acks, 0);
        send_ack(&mut net, base_seq.wrapping_add(4096), 0);
        assert_eq!(
            net.tcp.conns()[0].guest_window,
            0,
            "genuine zero-window ACK must stop host sending"
        );
        assert_eq!(net.tcp.conns()[0].dup_acks, 0);

        srv.join().unwrap();
    }

    #[test]
    fn malformed_tcp_and_udp_frames_never_leak_flow_router_entries() {
        let mut shard0 = UserNet::new_sharded(TEST_MAC, &[], 4).unwrap();
        let spawner = shard0.spawner();
        let _shard1 = spawner.spawn_shard(1, TEST_MAC);
        let sig0 = crate::dev::virtio::WorkerSignal::new_with_eventfd();
        let sig1 = crate::dev::virtio::WorkerSignal::new_with_eventfd();
        spawner.register_worker(0, sig0);
        spawner.register_worker(1, sig1);

        for i in 0..300u16 {
            let sp = 20000 + i;
            // 1. TCP SYN|RST must not allocate a router entry.
            let mut syn_rst = vec![0u8; 20];
            syn_rst[0..2].copy_from_slice(&sp.to_be_bytes());
            syn_rst[2..4].copy_from_slice(&80u16.to_be_bytes());
            syn_rst[12] = 0x50;
            syn_rst[13] = TCP_SYN | TCP_RST;
            shard0.send_frame_routed(
                &make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &syn_rst),
                4,
            );

            // 2. TCP SYN with invalid data_off (< 20 or > body.len()) must not allocate.
            let mut bad_doff = vec![0u8; 20];
            bad_doff[0..2].copy_from_slice(&(sp + 1000).to_be_bytes());
            bad_doff[2..4].copy_from_slice(&80u16.to_be_bytes());
            bad_doff[12] = 0xf0; // data_off = 60 > 20
            bad_doff[13] = TCP_SYN;
            shard0.send_frame_routed(
                &make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &bad_doff),
                4,
            );

            // 3. UDP with invalid length (< 8 or > body.len()) must not allocate.
            let mut bad_udp = vec![0u8; 12];
            bad_udp[0..2].copy_from_slice(&sp.to_be_bytes());
            bad_udp[2..4].copy_from_slice(&5353u16.to_be_bytes());
            bad_udp[4..6].copy_from_slice(&4u16.to_be_bytes()); // ulen < 8
            shard0.send_frame_routed(
                &make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_UDP, &bad_udp),
                4,
            );
            bad_udp[4..6].copy_from_slice(&64u16.to_be_bytes()); // ulen > 12
            shard0.send_frame_routed(
                &make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_UDP, &bad_udp),
                4,
            );
        }

        assert_eq!(
            shard0.cluster.router_counts(),
            (0, 0),
            "malformed TCP/UDP packets leaked entries into UserNetCluster::router"
        );
    }

    #[test]
    fn finwait_4tuple_reuse_keeps_cluster_router_entry_across_shards() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            // Connection 1: close immediately so UserNet emits FIN -> FinWait.
            let (s1, _) = listener.accept().unwrap();
            drop(s1);
            // Connection 2: stay open briefly until guest sends RST.
            let (mut s2, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4];
            let _ = s2.read(&mut buf);
        });

        let mut shard0 = UserNet::new_sharded(TEST_MAC, &[], 4).unwrap();
        let spawner = shard0.spawner();
        let mut shard1 = spawner.spawn_shard(1, TEST_MAC);
        spawner.register_worker(0, crate::dev::virtio::WorkerSignal::new_with_eventfd());
        spawner.register_worker(1, crate::dev::virtio::WorkerSignal::new_with_eventfd());

        // Pick a guest port that hashes onto shard 1 (so shard 0 forwards to shard 1).
        let guest_port = (30000u16..31000)
            .find(|&p| {
                (super::cluster::ipv4_flow_hash(6, GUEST_IP, p, GATEWAY_IP, port) as usize) % 2 == 1
            })
            .unwrap();

        let make_tcp = |seq: u32, ack: u32, flags: u8| {
            let mut tcp = vec![0u8; 20];
            tcp[0..2].copy_from_slice(&guest_port.to_be_bytes());
            tcp[2..4].copy_from_slice(&port.to_be_bytes());
            tcp[4..8].copy_from_slice(&seq.to_be_bytes());
            tcp[8..12].copy_from_slice(&ack.to_be_bytes());
            tcp[12] = 0x50;
            tcp[13] = flags;
            tcp[14..16].copy_from_slice(&65535u16.to_be_bytes());
            make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_TCP, &tcp)
        };

        // 1. Open connection 1 on shard 1 via shard 0 forwarding, then force FinWait.
        assert!(shard0.send_frame_routed(&make_tcp(1000, 0, TCP_SYN), 2));
        shard1.drain_inbox();
        let mut rx = vec![0u8; 2048];
        let mut host_isn = None;
        for _ in 0..100 {
            if let Some(n) = shard1.recv_frame(&mut rx) {
                let tcp = &rx[ETH_HLEN + 20..n];
                if tcp[13] & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK {
                    host_isn = Some(u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]));
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let host_isn = host_isn.expect("missing SYN-ACK for conn 1");
        assert!(shard0.send_frame_routed(&make_tcp(1001, host_isn.wrapping_add(1), TCP_ACK), 2));
        shard1.drain_inbox();
        // Wait for host EOF -> FIN -> TcpState::FinWait on shard 1.
        for _ in 0..100 {
            let _ = shard1.recv_frame(&mut rx);
            if shard1.tcp.conns().len() == 1 && shard1.tcp.conns()[0].state == TcpState::FinWait {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(shard1.tcp.conns()[0].state, TcpState::FinWait);

        // 2. Reuse the exact same 4-tuple with a new SYN directly on shard 1.
        assert!(shard1.send_frame_routed(&make_tcp(5000, 0, TCP_SYN), 2));
        let mut host_isn2 = None;
        for _ in 0..100 {
            if let Some(n) = shard1.recv_frame(&mut rx) {
                let tcp = &rx[ETH_HLEN + 20..n];
                if tcp[13] & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK {
                    host_isn2 = Some(u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]));
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let host_isn2 = host_isn2.expect("missing SYN-ACK for reused 4-tuple");

        // 3. Send the handshake ACK via shard 0: must route to shard 1 (NOT RST on shard 0!).
        assert!(shard0.send_frame_routed(&make_tcp(5001, host_isn2.wrapping_add(1), TCP_ACK), 2));
        assert!(
            shard0.recv_frame(&mut rx).is_none(),
            "shard 0 emitted unexpected RST instead of routing ACK to shard 1"
        );
        shard1.drain_inbox();
        assert_eq!(shard1.tcp.conns().len(), 1);
        assert_eq!(shard1.tcp.conns()[0].state, TcpState::Established);

        assert!(shard0.send_frame_routed(&make_tcp(5001, host_isn2.wrapping_add(1), TCP_RST), 2));
        shard1.drain_inbox();
        srv.join().unwrap();
    }

    #[test]
    fn full_shard_inbox_returns_backpressure_instead_of_dropping_frames() {
        let mut shard0 = UserNet::new_sharded(TEST_MAC, &[], 2).unwrap();
        let spawner = shard0.spawner();
        let mut shard1 = spawner.spawn_shard(1, TEST_MAC);
        spawner.register_worker(0, crate::dev::virtio::WorkerSignal::new_with_eventfd());
        spawner.register_worker(1, crate::dev::virtio::WorkerSignal::new_with_eventfd());

        // Pick a UDP flow that hashes onto shard 1.
        let guest_port = (31000u16..32000)
            .find(|&p| {
                (super::cluster::ipv4_flow_hash(17, GUEST_IP, p, GATEWAY_IP, 9999) as usize) % 2
                    == 1
            })
            .unwrap();
        let mut udp = vec![0u8; 12];
        udp[0..2].copy_from_slice(&guest_port.to_be_bytes());
        udp[2..4].copy_from_slice(&9999u16.to_be_bytes());
        udp[4..6].copy_from_slice(&12u16.to_be_bytes());
        let frame = make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_UDP, &udp);

        // Fill shard 1's 512-entry inbox completely.
        for _ in 0..512 {
            assert!(shard0.send_frame_routed(&frame, 2));
        }
        // The 513th frame must signal backpressure (false), not silently drop.
        assert!(!shard0.send_frame_routed(&frame, 2));

        // Once shard 1 drains its inbox, routing resumes cleanly.
        shard1.drain_inbox();
        assert!(shard0.send_frame_routed(&frame, 2));
    }

    #[test]
    fn udp_flow_limit_evicts_across_shards_when_local_shard_is_empty() {
        let echo = UdpSocket::bind("127.0.0.1:0").unwrap();
        let echo_port = echo.local_addr().unwrap().port();
        echo.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let echo_thread = std::thread::spawn(move || {
            let mut buf = [0u8; 64];
            if let Ok((n, peer)) = echo.recv_from(&mut buf) {
                let _ = echo.send_to(&buf[..n], peer);
            }
        });

        let mut shard0 = UserNet::new_sharded(TEST_MAC, &[], 2).unwrap();
        let spawner = shard0.spawner();
        let mut shard1 = spawner.spawn_shard(1, TEST_MAC);
        spawner.register_worker(0, crate::dev::virtio::WorkerSignal::new_with_eventfd());
        spawner.register_worker(1, crate::dev::virtio::WorkerSignal::new_with_eventfd());

        // Fill all 64 cluster UDP slots exclusively on shard 0.
        let mut filled = 0usize;
        for port in 40000u16..42000 {
            if !(super::cluster::ipv4_flow_hash(17, GUEST_IP, port, GATEWAY_IP, 9998) as usize)
                .is_multiple_of(2)
            {
                continue;
            }
            let mut udp = vec![0u8; 10];
            udp[0..2].copy_from_slice(&port.to_be_bytes());
            udp[2..4].copy_from_slice(&9998u16.to_be_bytes());
            udp[4..6].copy_from_slice(&10u16.to_be_bytes());
            assert!(shard0.send_frame_routed(
                &make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_UDP, &udp),
                2,
            ));
            filled += 1;
            if filled == super::cluster::MAX_UDP_FLOWS {
                break;
            }
        }
        assert_eq!(shard0.udp.flows.len(), super::cluster::MAX_UDP_FLOWS);
        assert_eq!(shard1.udp.flows.len(), 0);

        // Now send a UDP datagram to the live echo server on shard 1 (which has 0 local flows).
        let s1_port = (42000u16..43000)
            .find(|&p| {
                (super::cluster::ipv4_flow_hash(17, GUEST_IP, p, GATEWAY_IP, echo_port) as usize)
                    % 2
                    == 1
            })
            .unwrap();
        let mut udp = Vec::new();
        udp.extend_from_slice(&s1_port.to_be_bytes());
        udp.extend_from_slice(&echo_port.to_be_bytes());
        udp.extend_from_slice(&(8u16 + 4).to_be_bytes());
        udp.extend_from_slice(&0u16.to_be_bytes());
        udp.extend_from_slice(b"ping");
        assert!(shard1.send_frame_routed(
            &make_ipv4_frame(GUEST_IP, GATEWAY_IP, IP_PROTO_UDP, &udp),
            2,
        ));
        assert_eq!(
            shard1.udp.flows.len(),
            1,
            "shard 1 must admit new UDP flow even when shard 0 filled MAX_UDP_FLOWS"
        );

        // Shard 0 drains its pending cross-cluster eviction so total returns to MAX_UDP_FLOWS.
        assert!(shard0.has_inbox_work());
        shard0.drain_inbox();
        assert_eq!(shard0.udp.flows.len(), super::cluster::MAX_UDP_FLOWS - 1);

        // Verify shard 1 actually receives the echo reply!
        let mut rx = vec![0u8; 2048];
        let mut got_reply = false;
        for _ in 0..100 {
            if let Some(n) = shard1.recv_frame(&mut rx)
                && n >= ETH_HLEN + 20 + 8 + 4
                && &rx[ETH_HLEN + 20 + 8..ETH_HLEN + 20 + 8 + 4] == b"ping"
            {
                got_reply = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(got_reply, "did not receive UDP echo reply on shard 1");
        echo_thread.join().unwrap();
    }

    #[test]
    fn disabling_offloads_rebuilds_queued_gso_and_csum_frames_without_dropping() {
        let mut net = UserNet::new(TEST_MAC, &[]).unwrap();
        net.set_offloads(true, true);

        // 1. Queue a 4000-byte GSO TCPv4 super-packet AND a NEEDS_CSUM SYN-ACK.
        let payload: Vec<u8> = (0..4000usize)
            .map(|i| ((i * 73) ^ (i >> 3)) as u8)
            .collect();
        let seg = packet::TcpSegment {
            src: GATEWAY_IP,
            src_port: 8080,
            dst: GUEST_IP,
            dst_port: 45000,
            seq: 0x1000_0000,
            ack: 0x2000_0001,
            flags: packet::TCP_PSH | TCP_ACK,
            rx_window: 65535,
            send_wscale: false,
        };
        net.emitter.emit_tcp(seg, &payload);
        let synack_seg = packet::TcpSegment {
            src: GATEWAY_IP,
            src_port: 8081,
            dst: GUEST_IP,
            dst_port: 45001,
            seq: 0x3000_0000,
            ack: 0x4000_0001,
            flags: TCP_SYN | TCP_ACK,
            rx_window: 65535,
            send_wscale: true,
        };
        net.emitter.emit_tcp(synack_seg, &[]);
        assert_eq!(net.emitter.rx_queue.len(), 2);
        assert_eq!(net.emitter.rx_queue[0].hdr[1], VIRTIO_NET_HDR_GSO_TCPV4);
        assert_eq!(net.emitter.rx_queue[1].hdr[0], VIRTIO_NET_HDR_F_NEEDS_CSUM);

        // 2. Disable TSO4 + GUEST_CSUM live (as CTRL_GUEST_OFFLOADS_SET does).
        net.set_offloads(false, false);

        // Must rebuild into 3 MSS-sized segments (1460 + 1460 + 1080) + 1 SYN-ACK = 4 frames!
        let mut frames = Vec::new();
        while let Some(f) = net.pop_rx_frame() {
            frames.push(f);
        }
        assert_eq!(
            frames.len(),
            4,
            "queued GSO/CSUM frames must be rebuilt, not dropped"
        );

        let mut reassembled = Vec::new();
        let mut expected_seq = 0x1000_0000u32;
        for (i, f) in frames[..3].iter().enumerate() {
            assert_eq!(f.hdr, [0u8; 10], "offload header must be cleared");
            let ip = &f.data[ETH_HLEN..ETH_HLEN + 20];
            assert_eq!(internet_checksum(ip), 0, "IPv4 header checksum invalid");
            let tcp = &f.data[ETH_HLEN + 20..];
            assert_eq!(
                packet::transport_checksum(GATEWAY_IP, GUEST_IP, IP_PROTO_TCP, tcp),
                0,
                "software TCP checksum invalid on segment {i}"
            );
            let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
            assert_eq!(seq, expected_seq);
            let chunk = &tcp[20..];
            assert!(chunk.len() <= packet::TCP_MSS);
            if i < 2 {
                assert_eq!(
                    tcp[13] & packet::TCP_PSH,
                    0,
                    "PSH cleared on non-final segment"
                );
            } else {
                assert_ne!(
                    tcp[13] & packet::TCP_PSH,
                    0,
                    "PSH preserved on final segment"
                );
            }
            reassembled.extend_from_slice(chunk);
            expected_seq = expected_seq.wrapping_add(chunk.len() as u32);
        }
        assert_eq!(reassembled, payload);

        // Verify the SYN-ACK was preserved with valid software TCP checksum.
        let sa = &frames[3];
        assert_eq!(sa.hdr, [0u8; 10]);
        let sa_tcp = &sa.data[ETH_HLEN + 20..];
        assert_eq!(sa_tcp[13] & (TCP_SYN | TCP_ACK), TCP_SYN | TCP_ACK);
        assert_eq!(
            packet::transport_checksum(GATEWAY_IP, GUEST_IP, IP_PROTO_TCP, sa_tcp),
            0,
            "software TCP checksum invalid on downgraded SYN-ACK"
        );
    }
}
