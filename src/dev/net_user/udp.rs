//! Outbound UDP NAT flows, `hostfwd=udp` listeners, and host DNS discovery.

use super::cluster::{FlowKey, UserNetCluster};
use super::packet::{DNS_IP, FrameEmitter, GATEWAY_IP};
use super::{IDLE_TIMEOUT, PollReadiness};
use crate::io_uring::IoRing;
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, SocketAddrV4, UdpSocket};
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::Instant;

/// Maximum unfragmented IPv4 UDP payload fitting within a 1500-byte Ethernet MTU.
const MAX_UDP_PAYLOAD: usize = 1500 - 20 - 8;

pub(super) struct UdpFlow {
    pub guest_ip: Ipv4Addr,
    pub guest_port: u16,
    pub remote_ip: Ipv4Addr,
    pub remote_port: u16,
    pub target: SocketAddrV4,
    pub socket: UdpSocket,
    pub last_active: Instant,
}

pub(super) struct UdpFwdListener {
    pub socket: UdpSocket,
    pub guest_ip: Ipv4Addr,
    pub guest_port: u16,
    pub last_peer: Option<SocketAddrV4>,
    pub local_port: u16,
}

pub(super) struct UdpTable {
    pub host_dns: SocketAddrV4,
    pub flows: Vec<UdpFlow>,
    pub fwds: Vec<UdpFwdListener>,
    cluster: Arc<UserNetCluster>,
    shard_id: usize,
}

impl Drop for UdpTable {
    fn drop(&mut self) {
        let drained = std::mem::take(&mut self.flows);
        for f in drained {
            self.cluster.release_udp_flow();
            let key = (f.guest_ip, f.guest_port, f.remote_ip, f.remote_port);
            self.cluster.unregister_udp(&key, self.shard_id);
        }
    }
}

impl UdpTable {
    pub fn new(
        host_dns: SocketAddrV4,
        fwds: Vec<UdpFwdListener>,
        cluster: Arc<UserNetCluster>,
        shard_id: usize,
    ) -> Self {
        Self {
            host_dns,
            flows: Vec::new(),
            fwds,
            cluster,
            shard_id,
        }
    }

    pub fn contains_key(&self, key: &FlowKey) -> bool {
        self.flows.iter().any(|f| {
            f.guest_ip == key.0
                && f.guest_port == key.1
                && f.remote_ip == key.2
                && f.remote_port == key.3
        })
    }

    fn remove_flow(&mut self, idx: usize) {
        let f = self.flows.remove(idx);
        self.cluster.release_udp_flow();
        let key = (f.guest_ip, f.guest_port, f.remote_ip, f.remote_port);
        self.cluster.unregister_udp(&key, self.shard_id);
    }

    pub fn evict_oldest(&mut self) -> bool {
        if self.flows.is_empty() {
            return false;
        }
        self.remove_flow(0);
        true
    }

    pub fn handle_packet(
        &mut self,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        src: Ipv4Addr,
        dst: Ipv4Addr,
        udp: &[u8],
    ) {
        if udp.len() < 8 {
            return;
        }
        let src_port = u16::from_be_bytes([udp[0], udp[1]]);
        let dst_port = u16::from_be_bytes([udp[2], udp[3]]);
        let len = u16::from_be_bytes([udp[4], udp[5]]) as usize;
        if len < 8 || len > udp.len() {
            return;
        }
        let payload = &udp[8..len];
        if src_port == 68 && dst_port == 67 {
            emitter.handle_dhcp(payload);
            return;
        }
        // Check if this is a reply to a UDP hostfwd listener.
        if dst == GATEWAY_IP
            && let Some(fwd) = self
                .fwds
                .iter()
                .find(|f| f.guest_port == src_port && f.local_port == dst_port)
            && let Some(peer) = fwd.last_peer
        {
            let _ = ring.send_to_v4(fwd.socket.as_raw_fd(), payload, peer);
            return;
        }
        let target = if dst == DNS_IP && dst_port == 53 {
            self.host_dns
        } else if dst == GATEWAY_IP {
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, dst_port)
        } else {
            SocketAddrV4::new(dst, dst_port)
        };
        let now = Instant::now();
        if let Some(flow) = self.flows.iter_mut().find(|f| {
            f.guest_ip == src
                && f.guest_port == src_port
                && f.remote_ip == dst
                && f.remote_port == dst_port
        }) {
            flow.last_active = now;
            let _ = ring.send_to_v4(flow.socket.as_raw_fd(), payload, target);
            return;
        }
        if !self.cluster.try_acquire_udp_flow() {
            if !self.flows.is_empty() {
                self.remove_flow(0);
                if !self.cluster.try_acquire_udp_flow() {
                    self.cluster
                        .unregister_udp(&(src, src_port, dst, dst_port), self.shard_id);
                    return;
                }
            } else if !self.cluster.try_acquire_udp_flow_with_evict(self.shard_id) {
                self.cluster
                    .unregister_udp(&(src, src_port, dst, dst_port), self.shard_id);
                return;
            }
        }
        let bind_ip = if target.ip().is_loopback() {
            Ipv4Addr::LOCALHOST
        } else {
            Ipv4Addr::UNSPECIFIED
        };
        if let Ok(socket) = UdpSocket::bind(SocketAddrV4::new(bind_ip, 0))
            && socket.set_nonblocking(true).is_ok()
            && socket.connect(target).is_ok()
        {
            let _ = ring.send_to_v4(socket.as_raw_fd(), payload, target);
            self.flows.push(UdpFlow {
                guest_ip: src,
                guest_port: src_port,
                remote_ip: dst,
                remote_port: dst_port,
                target,
                socket,
                last_active: now,
            });
        } else {
            self.cluster.release_udp_flow();
            self.cluster
                .unregister_udp(&(src, src_port, dst, dst_port), self.shard_id);
        }
    }

    pub fn poll(
        &mut self,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        recv_buf: &mut [u8],
        readiness: &PollReadiness,
        now: Instant,
    ) {
        if self.flows.is_empty() && self.fwds.is_empty() {
            return;
        }
        // Size +1 byte over max unfragmented IPv4 UDP payload so oversized/truncated
        // datagrams are detected and dropped instead of emitting >MTU frames.
        let ubuf = &mut recv_buf[..MAX_UDP_PAYLOAD + 1];
        let mut emitted = 0usize;
        let mut j = 0;
        while j < self.flows.len() {
            if now.duration_since(self.flows[j].last_active) > IDLE_TIMEOUT {
                self.remove_flow(j);
                continue;
            }
            let flow = &mut self.flows[j];
            let fd = flow.socket.as_raw_fd();
            if readiness.is_readable(fd) {
                while emitted < 16 {
                    let Ok((n, peer)) = ring.recv_from_v4(fd, ubuf) else {
                        break;
                    };
                    if peer != flow.target || n > MAX_UDP_PAYLOAD {
                        continue;
                    }
                    flow.last_active = now;
                    emitter.emit_udp(
                        flow.remote_ip,
                        flow.remote_port,
                        flow.guest_ip,
                        flow.guest_port,
                        &ubuf[..n],
                    );
                    emitted += 1;
                }
            }
            j += 1;
        }
        for fwd in &mut self.fwds {
            let fd = fwd.socket.as_raw_fd();
            if !readiness.is_readable(fd) {
                continue;
            }
            while emitted < 32 {
                let Ok((n, peer)) = ring.recv_from_v4(fd, ubuf) else {
                    break;
                };
                if n > MAX_UDP_PAYLOAD {
                    continue;
                }
                fwd.last_peer = Some(peer);
                emitter.emit_udp(
                    GATEWAY_IP,
                    fwd.local_port,
                    fwd.guest_ip,
                    fwd.guest_port,
                    &ubuf[..n],
                );
                emitted += 1;
            }
        }
    }
}

pub(super) fn discover_host_dns(ring: &mut IoRing) -> SocketAddrV4 {
    if let Ok(file) = std::fs::File::open("/etc/resolv.conf") {
        let mut buf = [0u8; 4096];
        let mut len = 0usize;
        while len < buf.len() {
            match ring.read_stream(file.as_raw_fd(), &mut buf[len..]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        if let Ok(text) = std::str::from_utf8(&buf[..len]) {
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("nameserver")
                    && let Some(addr_str) = rest.split_whitespace().next()
                    && let Ok(IpAddr::V4(v4)) = addr_str.parse::<IpAddr>()
                {
                    return SocketAddrV4::new(v4, 53);
                }
            }
        }
    }
    SocketAddrV4::new(Ipv4Addr::new(1, 1, 1, 1), 53)
}
