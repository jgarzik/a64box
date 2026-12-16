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

use crate::io_uring::IoRing;
use std::collections::VecDeque;
use std::io::{self, ErrorKind};
use std::net::{IpAddr, Ipv4Addr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::time::{Duration, Instant};

pub const GATEWAY_MAC: [u8; 6] = [0x52, 0x55, 0x0a, 0x00, 0x02, 0x02];
pub const GATEWAY_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 2);
pub const DNS_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 3);
pub const GUEST_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 15);
const SUBNET_MASK: Ipv4Addr = Ipv4Addr::new(255, 255, 255, 0);

const ETH_HLEN: usize = 14;
const ETH_TYPE_IPV4: u16 = 0x0800;
const ETH_TYPE_ARP: u16 = 0x0806;

const IP_PROTO_ICMP: u8 = 1;
const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;

const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;

const TCP_MSS: usize = 1460;
/// Maximum TCP payload emitted in a single VirtIO `GSO_TCPV4` super-packet
/// (`44 * 1460 = 64240`, so `IP(20) + TCP(20) + payload = 64280 <= 65535`).
const TCP_GSO_MAX: usize = 44 * TCP_MSS;
const TCP_WINDOW: u16 = 65535;
const MAX_TCP_CONNS: usize = 128;
const MAX_UDP_FLOWS: usize = 64;
const MAX_RX_QUEUE: usize = 256;
const MAX_TO_HOST_BUF: usize = 256 * 1024;
const MAX_SCALED_WINDOW: usize = 4 * 1024 * 1024;
/// Global cap across all active TCP connections' `unacked + to_host` queues
/// so a guest cannot amplify host heap usage across 128 sockets.
const MAX_TOTAL_TCP_BUF: usize = 32 * 1024 * 1024;
/// Maximum unfragmented IPv4 UDP payload fitting within a 1500-byte Ethernet MTU.
const MAX_UDP_PAYLOAD: usize = 1500 - 20 - 8;
const TCP_RTO: Duration = Duration::from_millis(200);
const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// VirtIO-Net v1 header flags/GSO constants matching `linux/virtio_net.h`.
pub const VIRTIO_NET_HDR_F_NEEDS_CSUM: u8 = 1;
pub const VIRTIO_NET_HDR_GSO_TCPV4: u8 = 1;

/// One Ethernet frame queued for the guest along with its 10-byte
/// `virtio_net_hdr` prefix (`flags..csum_offset`; `num_buffers` is filled by VirtioNet).
pub struct RxFrame {
    pub hdr: [u8; 10],
    pub data: Vec<u8>,
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum TcpState {
    /// Outbound non-blocking `connect()` in progress (`EINPROGRESS`), waiting
    /// for host socket writability before replying `SYN|ACK` to the guest.
    Connecting,
    /// Host initiated SYN to guest (`hostfwd`), waiting for guest SYN-ACK.
    SynSent,
    /// Active bidirectional stream.
    Established,
    /// Host sent FIN to guest, waiting for guest FIN/ACK.
    FinWait,
}

struct TcpConn {
    guest_ip: Ipv4Addr,
    guest_port: u16,
    remote_ip: Ipv4Addr,
    remote_port: u16,
    /// Next sequence number we send to the guest.
    host_seq: u32,
    /// Highest sequence number acknowledged by the guest (`guest_ack <= host_seq`).
    guest_ack: u32,
    /// Unacknowledged host->guest bytes `[guest_ack .. host_seq)` for window
    /// tracking and fast/RTO retransmission.
    unacked: VecDeque<u8>,
    /// Consecutive duplicate ACKs seen for `guest_ack` (fast retransmit at 3).
    dup_acks: u8,
    /// Next sequence number we expect from the guest.
    guest_seq: u32,
    /// Guest's effective advertised receive window in bytes (after RFC-7323 shift).
    guest_window: usize,
    /// Negotiated RFC-7323 window scale shift for the guest's receive window (`0..=14`).
    guest_wscale: u8,
    /// Whether the guest offered RFC-7323 Window Scale in its SYN.
    guest_wscale_offered: bool,
    state: TcpState,
    stream: TcpStream,
    /// Pending guest -> host bytes if host socket returned `WouldBlock`.
    to_host: VecDeque<u8>,
    /// Host socket returned EOF; emit FIN once `unacked` is drained.
    host_eof: bool,
    /// Guest has sent FIN; half-close (`shutdown(Write)`) once `to_host` drains.
    guest_fin: bool,
    /// `shutdown(Write)` has already been issued on `stream`.
    write_shut: bool,
    last_tx: Instant,
    last_active: Instant,
}

impl TcpConn {
    fn rx_window(&self) -> u16 {
        MAX_TO_HOST_BUF
            .saturating_sub(self.to_host.len())
            .min(TCP_WINDOW as usize) as u16
    }
}

struct UdpFlow {
    guest_ip: Ipv4Addr,
    guest_port: u16,
    remote_ip: Ipv4Addr,
    remote_port: u16,
    target: SocketAddrV4,
    socket: UdpSocket,
    last_active: Instant,
}

struct TcpFwdListener {
    listener: TcpListener,
    guest_ip: Ipv4Addr,
    guest_port: u16,
}

struct UdpFwdListener {
    socket: UdpSocket,
    guest_ip: Ipv4Addr,
    guest_port: u16,
    last_peer: Option<SocketAddrV4>,
    local_port: u16,
}

/// Rootless user-mode network stack backed by `io_uring`.
pub struct UserNet {
    guest_mac: [u8; 6],
    host_dns: SocketAddrV4,
    ring: IoRing,
    ip_id: u16,
    ephemeral_port: u16,
    seq_seed: u32,
    guest_csum: bool,
    guest_tso4: bool,
    rx_queue: VecDeque<RxFrame>,
    tcp_conns: Vec<TcpConn>,
    udp_flows: Vec<UdpFlow>,
    tcp_fwds: Vec<TcpFwdListener>,
    udp_fwds: Vec<UdpFwdListener>,
    poll_fds: Vec<(RawFd, i16)>,
    recv_buf: Vec<u8>,
}

impl UserNet {
    pub fn new(guest_mac: [u8; 6], forwards: &[HostFwd]) -> io::Result<Self> {
        let mut ring = IoRing::new(256);
        let mut tcp_fwds = Vec::new();
        let mut udp_fwds = Vec::new();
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
        Ok(Self {
            guest_mac,
            host_dns,
            ring,
            ip_id: 1,
            ephemeral_port: 49152,
            seq_seed: 0x1020_3040,
            guest_csum: false,
            guest_tso4: false,
            rx_queue: VecDeque::with_capacity(64),
            tcp_conns: Vec::new(),
            udp_flows: Vec::new(),
            tcp_fwds,
            udp_fwds,
            poll_fds: Vec::with_capacity(32),
            recv_buf: vec![0u8; TCP_GSO_MAX],
        })
    }

    /// Configures negotiated VirtIO-Net RX checksum and TSOv4 offloads.
    pub fn set_offloads(&mut self, guest_csum: bool, guest_tso4: bool) {
        let new_tso4 = guest_csum && guest_tso4;
        if (!guest_csum && self.guest_csum) || (!new_tso4 && self.guest_tso4) {
            self.rx_queue.retain(|f| f.hdr == [0u8; 10]);
        }
        self.guest_csum = guest_csum;
        self.guest_tso4 = new_tso4;
    }

    /// Drops queued RX frames on guest device reset so stale offloaded frames
    /// cannot leak into a reconfigured queue.
    pub fn clear_rx(&mut self) {
        self.rx_queue.clear();
    }

    fn total_tcp_buffered(&self) -> usize {
        self.tcp_conns
            .iter()
            .map(|c| c.unacked.len().saturating_add(c.to_host.len()))
            .sum()
    }

    #[cfg(test)]
    pub fn tcp_fwd_port(&self, idx: usize) -> Option<u16> {
        self.tcp_fwds
            .get(idx)
            .and_then(|f| f.listener.local_addr().ok())
            .map(|a| a.port())
    }

    fn next_ip_id(&mut self) -> u16 {
        let id = self.ip_id;
        self.ip_id = self.ip_id.wrapping_add(1);
        id
    }

    fn next_seq(&mut self) -> u32 {
        self.seq_seed = self.seq_seed.wrapping_add(64_000);
        self.seq_seed
    }

    fn next_ephemeral(&mut self) -> u16 {
        let p = self.ephemeral_port;
        self.ephemeral_port = if p >= 65000 { 49152 } else { p + 1 };
        p
    }

    fn enqueue_rx(&mut self, frame: Vec<u8>) {
        self.enqueue_rx_with_hdr([0u8; 10], frame);
    }

    fn enqueue_rx_with_hdr(&mut self, hdr: [u8; 10], data: Vec<u8>) {
        if self.rx_queue.len() < MAX_RX_QUEUE {
            self.rx_queue.push_back(RxFrame { hdr, data });
        }
    }

    /// Consumes one outbound Ethernet frame transmitted by the guest.
    pub fn send_frame(&mut self, frame: &[u8]) {
        if frame.len() < ETH_HLEN {
            return;
        }
        let src_mac: [u8; 6] = frame[6..12].try_into().unwrap();
        if src_mac[0] & 1 == 0 && src_mac != [0; 6] {
            self.guest_mac = src_mac;
        }
        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
        let payload = &frame[ETH_HLEN..];
        match ethertype {
            ETH_TYPE_ARP => self.handle_arp(payload),
            ETH_TYPE_IPV4 => self.handle_ipv4(payload),
            _ => (),
        }
    }

    /// Polls host sockets/listeners and queues ready RX frames internally.
    pub fn poll_rx(&mut self) {
        self.poll_host();
    }

    /// Pops one queued RX frame (with its 10-byte `virtio_net_hdr` prefix) without polling.
    pub fn pop_rx_frame(&mut self) -> Option<RxFrame> {
        self.rx_queue.pop_front()
    }

    /// Returns undelivered RX frames back to the front of the queue in original order.
    pub fn requeue_rx(&mut self, frames: impl DoubleEndedIterator<Item = RxFrame>) {
        for frame in frames.rev() {
            self.rx_queue.push_front(frame);
        }
    }

    /// Polls host sockets/listeners and returns the next Ethernet frame for the guest.
    #[cfg(test)]
    pub fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        self.poll_host();
        let frame = self.rx_queue.pop_front()?;
        if frame.data.len() > out.len() {
            return None;
        }
        out[..frame.data.len()].copy_from_slice(&frame.data);
        Some(frame.data.len())
    }

    pub fn has_queued_rx(&self) -> bool {
        !self.rx_queue.is_empty()
    }

    pub fn drain_eventfd(&mut self, efd: RawFd) {
        let mut buf = [0u8; 8];
        let _ = self.ring.read_stream(efd, &mut buf);
    }

    /// Blocks via `io_uring` (`IORING_OP_POLL_ADD` + `IORING_OP_TIMEOUT`) until
    /// `wake_fd` or any active host socket/listener is ready, or a TCP timer needs service.
    pub fn wait_ready(&mut self, wake_fd: RawFd, rx_has_space: bool) {
        self.poll_fds.clear();
        self.poll_fds.push((wake_fd, libc::POLLIN));
        let mut need_short_timeout = false;
        let can_rx = rx_has_space && self.rx_queue.len() < MAX_RX_QUEUE;
        if can_rx {
            if self.tcp_conns.len() < MAX_TCP_CONNS {
                for fwd in &self.tcp_fwds {
                    self.poll_fds.push((fwd.listener.as_raw_fd(), libc::POLLIN));
                }
            }
            for fwd in &self.udp_fwds {
                self.poll_fds.push((fwd.socket.as_raw_fd(), libc::POLLIN));
            }
            for flow in &self.udp_flows {
                self.poll_fds.push((flow.socket.as_raw_fd(), libc::POLLIN));
            }
        }
        let total_buf = self.total_tcp_buffered();
        for conn in &self.tcp_conns {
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
        let timeout = if need_short_timeout {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(250)
        };
        let _ = self.ring.wait_ready(&self.poll_fds, timeout);
    }

    fn handle_arp(&mut self, arp: &[u8]) {
        if arp.len() < 28 {
            return;
        }
        let htype = u16::from_be_bytes([arp[0], arp[1]]);
        let ptype = u16::from_be_bytes([arp[2], arp[3]]);
        let oper = u16::from_be_bytes([arp[6], arp[7]]);
        if htype != 1 || ptype != ETH_TYPE_IPV4 || arp[4] != 6 || arp[5] != 4 || oper != 1 {
            return;
        }
        let sha: [u8; 6] = arp[8..14].try_into().unwrap();
        let spa: [u8; 4] = arp[14..18].try_into().unwrap();
        let tpa = Ipv4Addr::new(arp[24], arp[25], arp[26], arp[27]);
        // Answer ARP for any non-guest address in 10.0.2.0/24 (gateway, DNS, etc.).
        if tpa == GUEST_IP || tpa.octets()[..3] != [10, 0, 2] {
            return;
        }
        let mut reply = Vec::with_capacity(ETH_HLEN + 28);
        reply.extend_from_slice(&sha);
        reply.extend_from_slice(&GATEWAY_MAC);
        reply.extend_from_slice(&ETH_TYPE_ARP.to_be_bytes());
        reply.extend_from_slice(&1u16.to_be_bytes()); // Ethernet
        reply.extend_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        reply.push(6);
        reply.push(4);
        reply.extend_from_slice(&2u16.to_be_bytes()); // Reply
        reply.extend_from_slice(&GATEWAY_MAC);
        reply.extend_from_slice(&tpa.octets());
        reply.extend_from_slice(&sha);
        reply.extend_from_slice(&spa);
        self.enqueue_rx(reply);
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
            IP_PROTO_ICMP => self.handle_icmp(src, dst, body),
            IP_PROTO_UDP => self.handle_udp(src, dst, body),
            IP_PROTO_TCP => self.handle_tcp(src, dst, body),
            _ => (),
        }
    }

    fn emit_ipv4(&mut self, src: Ipv4Addr, dst: Ipv4Addr, proto: u8, payload: &[u8]) {
        self.emit_ipv4_with_hdr([0u8; 10], src, dst, proto, payload);
    }

    fn emit_ipv4_with_hdr(
        &mut self,
        hdr: [u8; 10],
        src: Ipv4Addr,
        dst: Ipv4Addr,
        proto: u8,
        payload: &[u8],
    ) {
        let total_len = 20 + payload.len();
        if total_len > u16::MAX as usize {
            return;
        }
        let id = self.next_ip_id();
        let mut frame = Vec::with_capacity(ETH_HLEN + total_len);
        let dst_mac = if dst == Ipv4Addr::BROADCAST {
            [0xff; 6]
        } else {
            self.guest_mac
        };
        frame.extend_from_slice(&dst_mac);
        frame.extend_from_slice(&GATEWAY_MAC);
        frame.extend_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        let hdr_start = frame.len();
        frame.push(0x45);
        frame.push(0);
        frame.extend_from_slice(&(total_len as u16).to_be_bytes());
        frame.extend_from_slice(&id.to_be_bytes());
        frame.extend_from_slice(&0x4000u16.to_be_bytes()); // DF
        frame.push(64); // TTL
        frame.push(proto);
        frame.extend_from_slice(&[0, 0]); // checksum placeholder
        frame.extend_from_slice(&src.octets());
        frame.extend_from_slice(&dst.octets());
        let csum = internet_checksum(&frame[hdr_start..hdr_start + 20]);
        frame[hdr_start + 10..hdr_start + 12].copy_from_slice(&csum.to_be_bytes());
        frame.extend_from_slice(payload);
        self.enqueue_rx_with_hdr(hdr, frame);
    }

    fn handle_icmp(&mut self, src: Ipv4Addr, dst: Ipv4Addr, icmp: &[u8]) {
        if icmp.len() < 8 || icmp[0] != 8 || icmp[1] != 0 {
            return;
        }
        // Echo reply for virtual gateway/DNS or any reachable host ping.
        let mut reply = icmp.to_vec();
        reply[0] = 0; // Echo Reply
        reply[2] = 0;
        reply[3] = 0;
        let csum = internet_checksum(&reply);
        reply[2..4].copy_from_slice(&csum.to_be_bytes());
        self.emit_ipv4(dst, src, IP_PROTO_ICMP, &reply);
    }

    fn emit_udp(
        &mut self,
        src: Ipv4Addr,
        src_port: u16,
        dst: Ipv4Addr,
        dst_port: u16,
        payload: &[u8],
    ) {
        let udp_len = 8 + payload.len();
        if udp_len > u16::MAX as usize {
            return;
        }
        let mut udp = Vec::with_capacity(udp_len);
        udp.extend_from_slice(&src_port.to_be_bytes());
        udp.extend_from_slice(&dst_port.to_be_bytes());
        udp.extend_from_slice(&(udp_len as u16).to_be_bytes());
        udp.extend_from_slice(&[0, 0]);
        udp.extend_from_slice(payload);
        let csum = transport_checksum(src, dst, IP_PROTO_UDP, &udp);
        let csum = if csum == 0 { 0xffff } else { csum };
        udp[6..8].copy_from_slice(&csum.to_be_bytes());
        self.emit_ipv4(src, dst, IP_PROTO_UDP, &udp);
    }

    fn handle_udp(&mut self, src: Ipv4Addr, dst: Ipv4Addr, udp: &[u8]) {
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
            self.handle_dhcp(payload);
            return;
        }
        // Check if this is a reply to a UDP hostfwd listener.
        if dst == GATEWAY_IP
            && let Some(fwd) = self
                .udp_fwds
                .iter()
                .find(|f| f.guest_port == src_port && f.local_port == dst_port)
            && let Some(peer) = fwd.last_peer
        {
            let fd = fwd.socket.as_raw_fd();
            let _ = self.ring.send_to_v4(fd, payload, peer);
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
        if let Some(flow) = self.udp_flows.iter_mut().find(|f| {
            f.guest_ip == src
                && f.guest_port == src_port
                && f.remote_ip == dst
                && f.remote_port == dst_port
        }) {
            flow.last_active = now;
            let fd = flow.socket.as_raw_fd();
            let _ = self.ring.send_to_v4(fd, payload, target);
            return;
        }
        if self.udp_flows.len() >= MAX_UDP_FLOWS {
            self.udp_flows.remove(0);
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
            let _ = self.ring.send_to_v4(socket.as_raw_fd(), payload, target);
            self.udp_flows.push(UdpFlow {
                guest_ip: src,
                guest_port: src_port,
                remote_ip: dst,
                remote_port: dst_port,
                target,
                socket,
                last_active: now,
            });
        }
    }

    fn handle_dhcp(&mut self, bootp: &[u8]) {
        if bootp.len() < 240 || bootp[0] != 1 {
            return;
        }
        // Check DHCP magic cookie 99.130.83.99.
        if bootp[236..240] != [99, 130, 83, 99] {
            return;
        }
        let mut msg_type = None;
        let mut i = 240;
        while i < bootp.len() {
            let opt = bootp[i];
            i += 1;
            if opt == 255 {
                break;
            }
            if opt == 0 {
                continue;
            }
            if i >= bootp.len() {
                break;
            }
            let len = bootp[i] as usize;
            i += 1;
            if i + len > bootp.len() {
                break;
            }
            if opt == 53 && len == 1 {
                msg_type = Some(bootp[i]);
            }
            i += len;
        }
        let reply_type = match msg_type {
            Some(1) => 2u8, // DISCOVER -> OFFER
            Some(3) => 5u8, // REQUEST -> ACK
            _ => return,
        };
        let mut resp = vec![0u8; 300];
        resp[0] = 2; // BOOTREPLY
        resp[1] = 1; // Ethernet
        resp[2] = 6; // HLEN
        resp[4..8].copy_from_slice(&bootp[4..8]); // xid
        resp[10..12].copy_from_slice(&bootp[10..12]); // flags
        resp[16..20].copy_from_slice(&GUEST_IP.octets()); // yiaddr
        resp[20..24].copy_from_slice(&GATEWAY_IP.octets()); // siaddr
        resp[28..34].copy_from_slice(&bootp[28..34]); // chaddr
        resp[236..240].copy_from_slice(&[99, 130, 83, 99]);
        let mut pos = 240;
        let push_opt = |buf: &mut [u8], pos: &mut usize, code: u8, data: &[u8]| {
            buf[*pos] = code;
            buf[*pos + 1] = data.len() as u8;
            buf[*pos + 2..*pos + 2 + data.len()].copy_from_slice(data);
            *pos += 2 + data.len();
        };
        push_opt(&mut resp, &mut pos, 53, &[reply_type]);
        push_opt(&mut resp, &mut pos, 54, &GATEWAY_IP.octets());
        push_opt(&mut resp, &mut pos, 51, &86400u32.to_be_bytes());
        push_opt(&mut resp, &mut pos, 1, &SUBNET_MASK.octets());
        push_opt(&mut resp, &mut pos, 3, &GATEWAY_IP.octets());
        push_opt(&mut resp, &mut pos, 6, &DNS_IP.octets());
        resp[pos] = 255;
        resp.truncate(pos + 1);
        self.emit_udp(GATEWAY_IP, 67, Ipv4Addr::BROADCAST, 68, &resp);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tcp(
        &mut self,
        src: Ipv4Addr,
        src_port: u16,
        dst: Ipv4Addr,
        dst_port: u16,
        seq: u32,
        ack: u32,
        flags: u8,
        rx_window: u16,
        send_wscale: bool,
        payload: &[u8],
    ) {
        let has_syn = flags & TCP_SYN != 0;
        let hdr_len = if has_syn {
            if send_wscale { 28 } else { 24 }
        } else {
            20
        };
        let tcp_len = hdr_len + payload.len();
        let total_ip_len = 20 + tcp_len;
        if total_ip_len > u16::MAX as usize {
            return;
        }
        let is_gso = self.guest_tso4 && !has_syn && payload.len() > TCP_MSS;
        let mut hdr = [0u8; 10];
        if self.guest_csum {
            // VirtIO 1.2 §5.1.6.2: `NEEDS_CSUM` with uncomplemented pseudo-header sum
            // skips guest RX verification (CHECKSUM_PARTIAL) while staying valid for
            // guest bridging, containers, and forwarding (`skb_checksum_help`).
            hdr[0] = VIRTIO_NET_HDR_F_NEEDS_CSUM;
            hdr[6..8].copy_from_slice(&((ETH_HLEN + 20) as u16).to_le_bytes());
            hdr[8..10].copy_from_slice(&16u16.to_le_bytes());
            if is_gso {
                hdr[1] = VIRTIO_NET_HDR_GSO_TCPV4;
                hdr[2..4].copy_from_slice(&((ETH_HLEN + 20 + hdr_len) as u16).to_le_bytes());
                hdr[4..6].copy_from_slice(&(TCP_MSS as u16).to_le_bytes());
            }
        }

        // Build Ethernet + IPv4 + TCP + payload in a single allocation (no intermediate copy).
        let id = self.next_ip_id();
        let mut frame = Vec::with_capacity(ETH_HLEN + total_ip_len);
        let dst_mac = if dst == Ipv4Addr::BROADCAST {
            [0xff; 6]
        } else {
            self.guest_mac
        };
        frame.extend_from_slice(&dst_mac);
        frame.extend_from_slice(&GATEWAY_MAC);
        frame.extend_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        let ip_start = frame.len();
        frame.push(0x45);
        frame.push(0);
        frame.extend_from_slice(&(total_ip_len as u16).to_be_bytes());
        frame.extend_from_slice(&id.to_be_bytes());
        frame.extend_from_slice(&0x4000u16.to_be_bytes()); // DF
        frame.push(64); // TTL
        frame.push(IP_PROTO_TCP);
        frame.extend_from_slice(&[0, 0]); // IPv4 checksum placeholder
        frame.extend_from_slice(&src.octets());
        frame.extend_from_slice(&dst.octets());
        let ip_csum = internet_checksum(&frame[ip_start..ip_start + 20]);
        frame[ip_start + 10..ip_start + 12].copy_from_slice(&ip_csum.to_be_bytes());

        let tcp_start = frame.len();
        frame.extend_from_slice(&src_port.to_be_bytes());
        frame.extend_from_slice(&dst_port.to_be_bytes());
        frame.extend_from_slice(&seq.to_be_bytes());
        frame.extend_from_slice(&ack.to_be_bytes());
        frame.push(((hdr_len / 4) as u8) << 4);
        frame.push(flags);
        frame.extend_from_slice(&rx_window.to_be_bytes());
        frame.extend_from_slice(&[0, 0]); // TCP checksum placeholder
        frame.extend_from_slice(&[0, 0]); // urgent
        if has_syn {
            // MSS option = 1460
            frame.extend_from_slice(&[2, 4, (TCP_MSS >> 8) as u8, (TCP_MSS & 0xff) as u8]);
            if send_wscale {
                // RFC-7323 Window Scale shift 0 + NOP padding (enables guest's shift).
                frame.extend_from_slice(&[3, 3, 0, 1]);
            }
        }
        frame.extend_from_slice(payload);
        let tcp_csum = if self.guest_csum {
            pseudo_header_sum(src, dst, IP_PROTO_TCP, tcp_len as u16)
        } else {
            transport_checksum(src, dst, IP_PROTO_TCP, &frame[tcp_start..])
        };
        frame[tcp_start + 16..tcp_start + 18].copy_from_slice(&tcp_csum.to_be_bytes());
        self.enqueue_rx_with_hdr(hdr, frame);
    }

    fn handle_tcp(&mut self, src: Ipv4Addr, dst: Ipv4Addr, tcp: &[u8]) {
        if tcp.len() < 20 {
            return;
        }
        let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
        let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
        let data_off = ((tcp[12] >> 4) as usize) * 4;
        if data_off < 20 || data_off > tcp.len() {
            return;
        }
        let flags = tcp[13];
        let window = u16::from_be_bytes([tcp[14], tcp[15]]);
        let payload = &tcp[data_off..];
        let now = Instant::now();

        let existing = self.tcp_conns.iter().position(|c| {
            c.guest_ip == src
                && c.guest_port == src_port
                && c.remote_ip == dst
                && c.remote_port == dst_port
        });

        if flags & TCP_RST != 0 {
            if let Some(idx) = existing {
                self.tcp_conns.swap_remove(idx);
            }
            return;
        }

        let existing = if let Some(idx) = existing {
            if self.tcp_conns[idx].state == TcpState::FinWait
                && (flags & (TCP_SYN | TCP_ACK) == TCP_SYN)
            {
                // Allow immediate 4-tuple reuse when a fresh SYN arrives for a FinWait socket.
                self.tcp_conns.swap_remove(idx);
                None
            } else {
                Some(idx)
            }
        } else {
            None
        };

        if let Some(idx) = existing {
            let total_buf = self.total_tcp_buffered();
            let conn = &mut self.tcp_conns[idx];
            conn.last_active = now;
            let raw_win = window as usize;
            if flags & TCP_SYN == 0 {
                conn.guest_window = (raw_win << conn.guest_wscale).min(MAX_SCALED_WINDOW);
            } else {
                conn.guest_window = raw_win;
            }

            if conn.state == TcpState::Connecting {
                return;
            }
            if conn.state == TcpState::SynSent {
                if (flags & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK) && ack == conn.host_seq {
                    conn.guest_seq = seq.wrapping_add(1);
                    conn.guest_ack = conn.host_seq;
                    let offered = parse_tcp_wscale(&tcp[20..data_off]);
                    conn.guest_wscale = offered.unwrap_or(0);
                    conn.guest_wscale_offered = offered.is_some();
                    conn.state = TcpState::Established;
                    let (h_seq, g_seq, rx_win) = (conn.host_seq, conn.guest_seq, conn.rx_window());
                    self.emit_tcp(
                        dst,
                        dst_port,
                        src,
                        src_port,
                        h_seq,
                        g_seq,
                        TCP_ACK,
                        rx_win,
                        false,
                        &[],
                    );
                }
                return;
            }

            // Advance sliding send window on cumulative guest ACK, or trigger fast
            // retransmit on 3 duplicate ACKs while data is in flight.
            let mut fast_rtx: Option<(u32, Vec<u8>)> = None;
            if flags & TCP_ACK != 0 {
                let in_flight = conn.host_seq.wrapping_sub(conn.guest_ack);
                let advance = ack.wrapping_sub(conn.guest_ack);
                if advance > 0 && advance <= in_flight {
                    let drop_bytes = (advance as usize).min(conn.unacked.len());
                    conn.unacked.drain(..drop_bytes);
                    conn.guest_ack = ack;
                    conn.dup_acks = 0;
                    conn.last_tx = now;
                } else if advance == 0 && !conn.unacked.is_empty() && payload.is_empty() {
                    conn.dup_acks = conn.dup_acks.saturating_add(1);
                    if conn.dup_acks == 3 {
                        let rtx_len = conn.unacked.len().min(TCP_MSS);
                        let mut seg = Vec::with_capacity(rtx_len);
                        for &b in conn.unacked.iter().take(rtx_len) {
                            seg.push(b);
                        }
                        conn.last_tx = now;
                        fast_rtx = Some((conn.guest_ack, seg));
                    }
                }
            }

            let mut need_ack = false;
            if !payload.is_empty() && seq == conn.guest_seq && !conn.guest_fin {
                let global_room = MAX_TOTAL_TCP_BUF.saturating_sub(total_buf);
                let room = MAX_TO_HOST_BUF
                    .saturating_sub(conn.to_host.len())
                    .min(global_room);
                let take = payload.len().min(room);
                if take > 0 {
                    conn.guest_seq = conn.guest_seq.wrapping_add(take as u32);
                    conn.to_host.extend(&payload[..take]);
                    need_ack = true;
                }
            }
            let got_fin =
                flags & TCP_FIN != 0 && seq.wrapping_add(payload.len() as u32) == conn.guest_seq;
            let dup_fin = flags & TCP_FIN != 0
                && conn.guest_fin
                && seq.wrapping_add(payload.len() as u32).wrapping_add(1) == conn.guest_seq;
            if got_fin && !conn.guest_fin {
                conn.guest_seq = conn.guest_seq.wrapping_add(1);
                conn.guest_fin = true;
                need_ack = true;
            }
            // Flush queued bytes to host socket; half-close write direction once drained.
            flush_to_host(&mut self.ring, conn);

            let (h_seq, g_seq, state, guest_fin, rx_win) = (
                conn.host_seq,
                conn.guest_seq,
                conn.state,
                conn.guest_fin,
                conn.rx_window(),
            );
            if let Some((rtx_seq, seg)) = fast_rtx {
                self.emit_tcp(
                    dst,
                    dst_port,
                    src,
                    src_port,
                    rtx_seq,
                    g_seq,
                    TCP_PSH | TCP_ACK,
                    rx_win,
                    false,
                    &seg,
                );
            }
            if (got_fin || dup_fin) && state == TcpState::FinWait {
                self.emit_tcp(
                    dst,
                    dst_port,
                    src,
                    src_port,
                    h_seq,
                    g_seq,
                    TCP_ACK,
                    rx_win,
                    false,
                    &[],
                );
                self.tcp_conns.swap_remove(idx);
            } else if need_ack || (got_fin && guest_fin) || dup_fin {
                self.emit_tcp(
                    dst,
                    dst_port,
                    src,
                    src_port,
                    h_seq,
                    g_seq,
                    TCP_ACK,
                    rx_win,
                    false,
                    &[],
                );
            }
            return;
        }

        // New outbound guest TCP connection (`SYN` without `ACK`).
        if flags & (TCP_SYN | TCP_ACK) == TCP_SYN {
            if self.tcp_conns.len() >= MAX_TCP_CONNS {
                self.emit_tcp(
                    dst,
                    dst_port,
                    src,
                    src_port,
                    0,
                    seq.wrapping_add(1),
                    TCP_RST | TCP_ACK,
                    0,
                    false,
                    &[],
                );
                return;
            }
            let target_ip = if dst == GATEWAY_IP {
                Ipv4Addr::LOCALHOST
            } else {
                dst
            };
            let offered_wscale = parse_tcp_wscale(&tcp[20..data_off]);
            let guest_wscale = offered_wscale.unwrap_or(0);
            let send_wscale = offered_wscale.is_some();
            match connect_tcp_nonblocking(target_ip, dst_port) {
                Ok((stream, connected_now)) => {
                    let _ = stream.set_nodelay(true);
                    let host_seq = self.next_seq();
                    let guest_seq = seq.wrapping_add(1);
                    if connected_now {
                        let initial_next = host_seq.wrapping_add(1);
                        self.tcp_conns.push(TcpConn {
                            guest_ip: src,
                            guest_port: src_port,
                            remote_ip: dst,
                            remote_port: dst_port,
                            host_seq: initial_next,
                            guest_ack: initial_next,
                            unacked: VecDeque::new(),
                            dup_acks: 0,
                            guest_seq,
                            guest_window: window as usize,
                            guest_wscale,
                            guest_wscale_offered: send_wscale,
                            state: TcpState::Established,
                            stream,
                            to_host: VecDeque::new(),
                            host_eof: false,
                            guest_fin: false,
                            write_shut: false,
                            last_tx: now,
                            last_active: now,
                        });
                        self.emit_tcp(
                            dst,
                            dst_port,
                            src,
                            src_port,
                            host_seq,
                            guest_seq,
                            TCP_SYN | TCP_ACK,
                            TCP_WINDOW,
                            send_wscale,
                            &[],
                        );
                    } else {
                        self.tcp_conns.push(TcpConn {
                            guest_ip: src,
                            guest_port: src_port,
                            remote_ip: dst,
                            remote_port: dst_port,
                            host_seq,
                            guest_ack: host_seq,
                            unacked: VecDeque::new(),
                            dup_acks: 0,
                            guest_seq,
                            guest_window: window as usize,
                            guest_wscale,
                            guest_wscale_offered: send_wscale,
                            state: TcpState::Connecting,
                            stream,
                            to_host: VecDeque::new(),
                            host_eof: false,
                            guest_fin: false,
                            write_shut: false,
                            last_tx: now,
                            last_active: now,
                        });
                    }
                }
                Err(_) => {
                    self.emit_tcp(
                        dst,
                        dst_port,
                        src,
                        src_port,
                        0,
                        seq.wrapping_add(1),
                        TCP_RST | TCP_ACK,
                        0,
                        false,
                        &[],
                    );
                }
            }
        } else if flags & TCP_ACK != 0 {
            self.emit_tcp(dst, dst_port, src, src_port, ack, 0, TCP_RST, 0, false, &[]);
        }
    }

    fn poll_host(&mut self) {
        let now = Instant::now();

        // 1. Accept inbound `hostfwd=tcp` connections via `io_uring`.
        let mut accepted = Vec::new();
        for fwd in &self.tcp_fwds {
            while self.tcp_conns.len() + accepted.len() < MAX_TCP_CONNS {
                match self.ring.accept_nonblock(fwd.listener.as_raw_fd()) {
                    Ok(fd) => {
                        let stream = TcpStream::from(fd);
                        if stream.set_nodelay(true).is_ok() {
                            accepted.push((stream, fwd.guest_ip, fwd.guest_port));
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }
        for (stream, guest_ip, guest_port) in accepted {
            let remote_port = self.next_ephemeral();
            let host_seq = self.next_seq();
            let initial_next = host_seq.wrapping_add(1);
            self.tcp_conns.push(TcpConn {
                guest_ip,
                guest_port,
                remote_ip: GATEWAY_IP,
                remote_port,
                host_seq: initial_next,
                guest_ack: initial_next,
                unacked: VecDeque::new(),
                dup_acks: 0,
                guest_seq: 0,
                guest_window: TCP_WINDOW as usize,
                guest_wscale: 0,
                guest_wscale_offered: false,
                state: TcpState::SynSent,
                stream,
                to_host: VecDeque::new(),
                host_eof: false,
                guest_fin: false,
                write_shut: false,
                last_tx: now,
                last_active: now,
            });
            self.emit_tcp(
                GATEWAY_IP,
                remote_port,
                guest_ip,
                guest_port,
                host_seq,
                0,
                TCP_SYN,
                TCP_WINDOW,
                true,
                &[],
            );
        }

        // 2. Poll active TCP streams (host -> guest and pending guest -> host flushes).
        struct TcpOut {
            src: Ipv4Addr,
            sp: u16,
            dst: Ipv4Addr,
            dp: u16,
            seq: u32,
            ack: u32,
            flags: u8,
            rx_window: u16,
            send_wscale: bool,
            payload: Vec<u8>,
        }
        let mut tcp_packets: Vec<TcpOut> = Vec::new();
        let guest_tso4 = self.guest_tso4;
        let mut total_tcp_buf = self.total_tcp_buffered();
        let mut i = 0;
        while i < self.tcp_conns.len() {
            let conn = &mut self.tcp_conns[i];
            if conn.state == TcpState::Connecting {
                let ready = self
                    .ring
                    .wait_ready(&[(conn.stream.as_raw_fd(), libc::POLLOUT)], Duration::ZERO)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .is_some_and(|rev| rev & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0);
                if ready {
                    if matches!(conn.stream.take_error(), Ok(None)) {
                        let syn_seq = conn.host_seq;
                        let next_seq = syn_seq.wrapping_add(1);
                        conn.host_seq = next_seq;
                        conn.guest_ack = next_seq;
                        conn.state = TcpState::Established;
                        conn.last_tx = now;
                        conn.last_active = now;
                        tcp_packets.push(TcpOut {
                            src: conn.remote_ip,
                            sp: conn.remote_port,
                            dst: conn.guest_ip,
                            dp: conn.guest_port,
                            seq: syn_seq,
                            ack: conn.guest_seq,
                            flags: TCP_SYN | TCP_ACK,
                            rx_window: conn.rx_window(),
                            send_wscale: conn.guest_wscale_offered,
                            payload: Vec::new(),
                        });
                        i += 1;
                    } else {
                        tcp_packets.push(TcpOut {
                            src: conn.remote_ip,
                            sp: conn.remote_port,
                            dst: conn.guest_ip,
                            dp: conn.guest_port,
                            seq: 0,
                            ack: conn.guest_seq,
                            flags: TCP_RST | TCP_ACK,
                            rx_window: 0,
                            send_wscale: false,
                            payload: Vec::new(),
                        });
                        self.tcp_conns.swap_remove(i);
                    }
                    continue;
                }
                if now.duration_since(conn.last_active) > Duration::from_secs(5) {
                    tcp_packets.push(TcpOut {
                        src: conn.remote_ip,
                        sp: conn.remote_port,
                        dst: conn.guest_ip,
                        dp: conn.guest_port,
                        seq: 0,
                        ack: conn.guest_seq,
                        flags: TCP_RST | TCP_ACK,
                        rx_window: 0,
                        send_wscale: false,
                        payload: Vec::new(),
                    });
                    self.tcp_conns.swap_remove(i);
                    continue;
                }
                i += 1;
                continue;
            }
            if now.duration_since(conn.last_active) > IDLE_TIMEOUT {
                self.tcp_conns.swap_remove(i);
                continue;
            }
            flush_to_host(&mut self.ring, conn);
            if conn.state == TcpState::Established {
                let rx_window = conn.rx_window();
                // RTO retransmission if guest missed a segment.
                if !conn.unacked.is_empty()
                    && now.duration_since(conn.last_tx) >= TCP_RTO
                    && self.rx_queue.len() + tcp_packets.len() < MAX_RX_QUEUE
                {
                    let rtx_len = conn.unacked.len().min(TCP_MSS);
                    let mut seg = Vec::with_capacity(rtx_len);
                    for &b in conn.unacked.iter().take(rtx_len) {
                        seg.push(b);
                    }
                    conn.last_tx = now;
                    tcp_packets.push(TcpOut {
                        src: conn.remote_ip,
                        sp: conn.remote_port,
                        dst: conn.guest_ip,
                        dp: conn.guest_port,
                        seq: conn.guest_ack,
                        ack: conn.guest_seq,
                        flags: TCP_PSH | TCP_ACK,
                        rx_window,
                        send_wscale: false,
                        payload: seg,
                    });
                }

                // Pull up to 64 KiB per `io_uring` `IORING_OP_RECV` within the guest's
                // advertised window, emitting one TSOv4 super-packet when `GUEST_TSO4`
                // is negotiated or MSS-sized segments otherwise.
                let mut burst = 0usize;
                let max_burst = if guest_tso4 { 8 } else { 32 };
                let mut removed = false;
                while !conn.host_eof
                    && burst < max_burst
                    && self.rx_queue.len() + tcp_packets.len() < MAX_RX_QUEUE
                {
                    let in_flight = conn.host_seq.wrapping_sub(conn.guest_ack) as usize;
                    let win_avail = conn
                        .guest_window
                        .saturating_sub(in_flight)
                        .min(MAX_TOTAL_TCP_BUF.saturating_sub(total_tcp_buf));
                    if win_avail == 0 {
                        break;
                    }
                    let queue_slots =
                        MAX_RX_QUEUE.saturating_sub(self.rx_queue.len() + tcp_packets.len());
                    if queue_slots == 0 {
                        break;
                    }
                    let max_read = if guest_tso4 {
                        win_avail.min(TCP_GSO_MAX)
                    } else {
                        win_avail
                            .min(queue_slots.saturating_mul(TCP_MSS))
                            .min(TCP_GSO_MAX)
                    };
                    match self
                        .ring
                        .recv_nonblock(conn.stream.as_raw_fd(), &mut self.recv_buf[..max_read])
                    {
                        Ok(0) => {
                            conn.host_eof = true;
                            break;
                        }
                        Ok(n) => {
                            let base_seq = conn.host_seq;
                            conn.host_seq = conn.host_seq.wrapping_add(n as u32);
                            if conn.unacked.is_empty() {
                                conn.last_tx = now;
                            }
                            conn.unacked.extend(&self.recv_buf[..n]);
                            total_tcp_buf = total_tcp_buf.saturating_add(n);
                            conn.last_active = now;
                            if guest_tso4 {
                                burst += 1;
                                tcp_packets.push(TcpOut {
                                    src: conn.remote_ip,
                                    sp: conn.remote_port,
                                    dst: conn.guest_ip,
                                    dp: conn.guest_port,
                                    seq: base_seq,
                                    ack: conn.guest_seq,
                                    flags: TCP_PSH | TCP_ACK,
                                    rx_window,
                                    send_wscale: false,
                                    payload: self.recv_buf[..n].to_vec(),
                                });
                            } else {
                                let mut off = 0usize;
                                while off < n {
                                    let end = (off + TCP_MSS).min(n);
                                    burst += 1;
                                    tcp_packets.push(TcpOut {
                                        src: conn.remote_ip,
                                        sp: conn.remote_port,
                                        dst: conn.guest_ip,
                                        dp: conn.guest_port,
                                        seq: base_seq.wrapping_add(off as u32),
                                        ack: conn.guest_seq,
                                        flags: TCP_PSH | TCP_ACK,
                                        rx_window,
                                        send_wscale: false,
                                        payload: self.recv_buf[off..end].to_vec(),
                                    });
                                    off = end;
                                }
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                        Err(_) => {
                            tcp_packets.push(TcpOut {
                                src: conn.remote_ip,
                                sp: conn.remote_port,
                                dst: conn.guest_ip,
                                dp: conn.guest_port,
                                seq: conn.host_seq,
                                ack: conn.guest_seq,
                                flags: TCP_RST | TCP_ACK,
                                rx_window: 0,
                                send_wscale: false,
                                payload: Vec::new(),
                            });
                            removed = true;
                            break;
                        }
                    }
                }
                if removed {
                    self.tcp_conns.swap_remove(i);
                    continue;
                }
                // Only emit FIN after all host data has been delivered and ACKed
                // (or immediately if no unacked bytes remain).
                if conn.host_eof
                    && conn.unacked.is_empty()
                    && self.rx_queue.len() + tcp_packets.len() < MAX_RX_QUEUE
                {
                    let seq = conn.host_seq;
                    conn.host_seq = conn.host_seq.wrapping_add(1);
                    conn.last_active = now;
                    conn.last_tx = now;
                    let remove = conn.guest_fin;
                    conn.state = TcpState::FinWait;
                    tcp_packets.push(TcpOut {
                        src: conn.remote_ip,
                        sp: conn.remote_port,
                        dst: conn.guest_ip,
                        dp: conn.guest_port,
                        seq,
                        ack: conn.guest_seq,
                        flags: TCP_FIN | TCP_ACK,
                        rx_window,
                        send_wscale: false,
                        payload: Vec::new(),
                    });
                    if remove {
                        self.tcp_conns.swap_remove(i);
                        continue;
                    }
                }
            } else if conn.state == TcpState::FinWait
                && conn.guest_ack != conn.host_seq
                && now.duration_since(conn.last_tx) >= TCP_RTO
                && self.rx_queue.len() + tcp_packets.len() < MAX_RX_QUEUE
            {
                conn.last_tx = now;
                tcp_packets.push(TcpOut {
                    src: conn.remote_ip,
                    sp: conn.remote_port,
                    dst: conn.guest_ip,
                    dp: conn.guest_port,
                    seq: conn.host_seq.wrapping_sub(1),
                    ack: conn.guest_seq,
                    flags: TCP_FIN | TCP_ACK,
                    rx_window: conn.rx_window(),
                    send_wscale: false,
                    payload: Vec::new(),
                });
            }
            i += 1;
        }
        for p in tcp_packets {
            self.emit_tcp(
                p.src,
                p.sp,
                p.dst,
                p.dp,
                p.seq,
                p.ack,
                p.flags,
                p.rx_window,
                p.send_wscale,
                &p.payload,
            );
        }

        // 3. Poll outbound UDP NAT sockets.
        let mut udp_packets = Vec::new();
        // Size +1 byte over max unfragmented IPv4 UDP payload so oversized/truncated
        // datagrams are detected and dropped instead of emitting >MTU frames.
        let mut ubuf = [0u8; MAX_UDP_PAYLOAD + 1];
        let mut j = 0;
        while j < self.udp_flows.len() {
            let flow = &mut self.udp_flows[j];
            if now.duration_since(flow.last_active) > IDLE_TIMEOUT {
                self.udp_flows.swap_remove(j);
                continue;
            }
            while let Ok((n, peer)) = self.ring.recv_from_v4(flow.socket.as_raw_fd(), &mut ubuf) {
                if peer != flow.target || n > MAX_UDP_PAYLOAD {
                    continue;
                }
                flow.last_active = now;
                udp_packets.push((
                    flow.remote_ip,
                    flow.remote_port,
                    flow.guest_ip,
                    flow.guest_port,
                    ubuf[..n].to_vec(),
                ));
                if udp_packets.len() >= 16 {
                    break;
                }
            }
            j += 1;
        }
        for fwd in &mut self.udp_fwds {
            while let Ok((n, peer)) = self.ring.recv_from_v4(fwd.socket.as_raw_fd(), &mut ubuf) {
                if n > MAX_UDP_PAYLOAD {
                    continue;
                }
                fwd.last_peer = Some(peer);
                udp_packets.push((
                    GATEWAY_IP,
                    fwd.local_port,
                    fwd.guest_ip,
                    fwd.guest_port,
                    ubuf[..n].to_vec(),
                ));
                if udp_packets.len() >= 32 {
                    break;
                }
            }
        }
        for (src, sp, dst, dp, payload) in udp_packets {
            self.emit_udp(src, sp, dst, dp, &payload);
        }
    }
}

/// Opens a non-blocking IPv4 TCP socket via libc so unreachable destinations
/// never stall the VirtIO-Net worker thread. Returns `(stream, true)` if
/// connected immediately or `(stream, false)` on `EINPROGRESS`.
fn connect_tcp_nonblocking(ip: Ipv4Addr, port: u16) -> io::Result<(TcpStream, bool)> {
    // SAFETY: standard Linux `socket(2)` with valid domain/type/protocol constants.
    let fd = unsafe {
        libc::socket(
            libc::AF_INET,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            libc::IPPROTO_TCP,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }

    let sa = libc::sockaddr_in {
        sin_family: libc::AF_INET as libc::sa_family_t,
        sin_port: port.to_be(),
        sin_addr: libc::in_addr {
            s_addr: u32::from_ne_bytes(ip.octets()),
        },
        sin_zero: [0; 8],
    };
    // SAFETY: `fd` is a valid open socket and `sa` is an initialized `sockaddr_in`.
    let ret = unsafe {
        libc::connect(
            fd,
            (&sa as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    if ret == 0 {
        // SAFETY: `fd` is an owned, valid non-blocking TCP socket descriptor.
        return Ok((unsafe { TcpStream::from_raw_fd(fd) }, true));
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EINPROGRESS) {
        // SAFETY: `fd` is an owned, valid non-blocking TCP socket descriptor.
        Ok((unsafe { TcpStream::from_raw_fd(fd) }, false))
    } else {
        // SAFETY: closing the newly created failed socket fd.
        unsafe { libc::close(fd) };
        Err(err)
    }
}

fn flush_to_host(ring: &mut IoRing, conn: &mut TcpConn) {
    let fd = conn.stream.as_raw_fd();
    while !conn.to_host.is_empty() {
        let (front, _) = conn.to_host.as_slices();
        if front.is_empty() {
            conn.to_host.make_contiguous();
            continue;
        }
        match ring.send_nonblock(fd, front) {
            Ok(0) => break,
            Ok(n) => {
                conn.to_host.drain(..n);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(_) => {
                conn.to_host.clear();
                break;
            }
        }
    }
    if conn.guest_fin && !conn.write_shut && conn.to_host.is_empty() {
        conn.write_shut = true;
        let _ = conn.stream.shutdown(std::net::Shutdown::Write);
    }
}

fn discover_host_dns(ring: &mut IoRing) -> SocketAddrV4 {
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

/// Parses RFC-7323 Window Scale option (kind 3, len 3) from a TCP options slice.
fn parse_tcp_wscale(opts: &[u8]) -> Option<u8> {
    let mut i = 0;
    while i < opts.len() {
        match opts[i] {
            0 => break,  // End of options
            1 => i += 1, // NOP
            kind => {
                if i + 1 >= opts.len() {
                    break;
                }
                let len = opts[i + 1] as usize;
                if len < 2 || i + len > opts.len() {
                    break;
                }
                if kind == 3 && len == 3 {
                    return Some(opts[i + 2].min(14));
                }
                i += len;
            }
        }
    }
    None
}

/// Uncomplemented 16-bit one's-complement sum of the IPv4 TCP/UDP pseudo-header
/// (required in the TCP checksum field for `VIRTIO_NET_HDR_F_NEEDS_CSUM`).
fn pseudo_header_sum(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, payload_len: u16) -> u16 {
    let mut sum = 0u32;
    for octs in [src.octets(), dst.octets()] {
        sum += u16::from_be_bytes([octs[0], octs[1]]) as u32;
        sum += u16::from_be_bytes([octs[2], octs[3]]) as u32;
    }
    sum += proto as u32;
    sum += payload_len as u32;
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum as u16
}

fn internet_checksum(data: &[u8]) -> u16 {
    let mut sum = 0u32;
    let (pairs, rem) = data.as_chunks::<2>();
    for &[hi, lo] in pairs {
        sum += u16::from_be_bytes([hi, lo]) as u32;
    }
    if let Some(&last) = rem.first() {
        sum += (last as u32) << 8;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

fn transport_checksum(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, segment: &[u8]) -> u16 {
    let mut sum = 0u32;
    for b in src.octets().as_chunks::<2>().0 {
        sum += u16::from_be_bytes(*b) as u32;
    }
    for b in dst.octets().as_chunks::<2>().0 {
        sum += u16::from_be_bytes(*b) as u32;
    }
    sum += proto as u32;
    sum += segment.len() as u32;
    let (pairs, rem) = segment.as_chunks::<2>();
    for &[hi, lo] in pairs {
        sum += u16::from_be_bytes([hi, lo]) as u32;
    }
    if let Some(&last) = rem.first() {
        sum += (last as u32) << 8;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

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
        assert_eq!(net.udp_flows.len(), 1);
        let flow_addr = net.udp_flows[0].socket.local_addr().unwrap();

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
        net.enqueue_rx_with_hdr(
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
            net.tcp_conns.is_empty(),
            "all RST connections must be reclaimed immediately"
        );
        drop(clients);
    }
}
