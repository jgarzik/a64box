//! Ethernet/IPv4/ARP/ICMP/DHCP/UDP/TCP framing, checksums, and single-allocation
//! RX emission with bounded buffer recycling.

use std::collections::VecDeque;
use std::net::Ipv4Addr;

pub const GATEWAY_MAC: [u8; 6] = [0x52, 0x55, 0x0a, 0x00, 0x02, 0x02];
pub const GATEWAY_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 2);
pub const DNS_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 3);
pub const GUEST_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 15);
pub(super) const SUBNET_MASK: Ipv4Addr = Ipv4Addr::new(255, 255, 255, 0);

pub(super) const ETH_HLEN: usize = 14;
pub(super) const ETH_TYPE_IPV4: u16 = 0x0800;
pub(super) const ETH_TYPE_ARP: u16 = 0x0806;

pub(super) const IP_PROTO_ICMP: u8 = 1;
pub(super) const IP_PROTO_TCP: u8 = 6;
pub(super) const IP_PROTO_UDP: u8 = 17;

pub(super) const TCP_FIN: u8 = 0x01;
pub(super) const TCP_SYN: u8 = 0x02;
pub(super) const TCP_RST: u8 = 0x04;
pub(super) const TCP_PSH: u8 = 0x08;
pub(super) const TCP_ACK: u8 = 0x10;

pub(super) const TCP_MSS: usize = 1460;
/// Maximum TCP payload emitted in a single VirtIO `GSO_TCPV4` super-packet
/// (`44 * 1460 = 64240`, so `IP(20) + TCP(20) + payload = 64280 <= 65535`).
pub(super) const TCP_GSO_MAX: usize = 44 * TCP_MSS;
pub(super) const TCP_WINDOW: u16 = 65535;
pub(super) const MAX_RX_QUEUE: usize = 256;
/// Maximum recycled buffer capacity retained in `FrameEmitter::rx_pool`.
const MAX_POOLED_BUF_CAP: usize = 65_536;

/// VirtIO-Net v1 header flags/GSO constants matching `linux/virtio_net.h`.
pub const VIRTIO_NET_HDR_F_NEEDS_CSUM: u8 = 1;
pub const VIRTIO_NET_HDR_GSO_TCPV4: u8 = 1;

/// One Ethernet frame queued for the guest along with its 10-byte
/// `virtio_net_hdr` prefix (`flags..csum_offset`; `num_buffers` is filled by VirtioNet).
pub struct RxFrame {
    pub hdr: [u8; 10],
    pub data: Vec<u8>,
}

/// Parameters describing an outbound TCP header to emit to the guest.
#[derive(Clone, Copy)]
pub(super) struct TcpSegment {
    pub src: Ipv4Addr,
    pub src_port: u16,
    pub dst: Ipv4Addr,
    pub dst_port: u16,
    pub seq: u32,
    pub ack: u32,
    pub flags: u8,
    pub rx_window: u16,
    pub send_wscale: bool,
}

/// Owns frame-building state and the guest RX queue so TCP/UDP connection
/// handlers can emit frames directly without staging intermediate `Vec`s.
pub(super) struct FrameEmitter {
    pub guest_mac: [u8; 6],
    ip_id: u16,
    pub guest_csum: bool,
    pub guest_tso4: bool,
    pub rx_queue: VecDeque<RxFrame>,
    rx_pool: Vec<Vec<u8>>,
}

impl FrameEmitter {
    pub fn new(guest_mac: [u8; 6]) -> Self {
        Self {
            guest_mac,
            ip_id: 1,
            guest_csum: false,
            guest_tso4: false,
            rx_queue: VecDeque::with_capacity(64),
            rx_pool: Vec::with_capacity(64),
        }
    }

    pub fn can_enqueue(&self) -> bool {
        self.rx_queue.len() < MAX_RX_QUEUE
    }

    pub fn remaining_slots(&self) -> usize {
        MAX_RX_QUEUE.saturating_sub(self.rx_queue.len())
    }

    pub fn set_offloads(&mut self, guest_csum: bool, guest_tso4: bool) {
        let new_tso4 = guest_csum && guest_tso4;
        if (!guest_csum && self.guest_csum) || (!new_tso4 && self.guest_tso4) {
            let mut rebuilt = VecDeque::with_capacity(self.rx_queue.len());
            while let Some(frame) = self.rx_queue.pop_front() {
                downgrade_rx_frame(frame, guest_csum, new_tso4, &mut rebuilt);
            }
            self.rx_queue = rebuilt;
        }
        self.guest_csum = guest_csum;
        self.guest_tso4 = new_tso4;
    }

    pub fn clear_rx(&mut self) {
        self.rx_queue.clear();
        self.rx_pool.clear();
    }

    pub fn recycle(&mut self, mut buf: Vec<u8>) {
        if self.rx_pool.len() < MAX_RX_QUEUE && buf.capacity() <= MAX_POOLED_BUF_CAP {
            buf.clear();
            self.rx_pool.push(buf);
        }
    }

    fn alloc_frame(&mut self, cap: usize) -> Vec<u8> {
        if let Some(mut buf) = self.rx_pool.pop() {
            buf.clear();
            if buf.capacity() < cap {
                buf.reserve(cap);
            }
            buf
        } else {
            Vec::with_capacity(cap)
        }
    }

    fn next_ip_id(&mut self) -> u16 {
        let id = self.ip_id;
        self.ip_id = self.ip_id.wrapping_add(1);
        id
    }

    pub fn enqueue_rx_with_hdr(&mut self, hdr: [u8; 10], data: Vec<u8>) {
        if self.rx_queue.len() < MAX_RX_QUEUE {
            self.rx_queue.push_back(RxFrame { hdr, data });
        } else {
            self.recycle(data);
        }
    }

    fn push_eth_ipv4_hdr(
        &mut self,
        frame: &mut Vec<u8>,
        src: Ipv4Addr,
        dst: Ipv4Addr,
        proto: u8,
        total_ip_len: usize,
    ) {
        let id = self.next_ip_id();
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
        frame.push(proto);
        frame.extend_from_slice(&[0, 0]); // checksum placeholder
        frame.extend_from_slice(&src.octets());
        frame.extend_from_slice(&dst.octets());
        let ip_csum = internet_checksum(&frame[ip_start..ip_start + 20]);
        frame[ip_start + 10..ip_start + 12].copy_from_slice(&ip_csum.to_be_bytes());
    }

    pub fn handle_arp(&mut self, arp: &[u8]) {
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
        let mut reply = self.alloc_frame(ETH_HLEN + 28);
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
        self.enqueue_rx_with_hdr([0u8; 10], reply);
    }

    pub fn handle_icmp(&mut self, src: Ipv4Addr, dst: Ipv4Addr, icmp: &[u8]) {
        if icmp.len() < 8 || icmp[0] != 8 || icmp[1] != 0 {
            return;
        }
        let total_ip_len = 20 + icmp.len();
        if total_ip_len > u16::MAX as usize {
            return;
        }
        let mut frame = self.alloc_frame(ETH_HLEN + total_ip_len);
        self.push_eth_ipv4_hdr(&mut frame, dst, src, IP_PROTO_ICMP, total_ip_len);
        let icmp_start = frame.len();
        frame.extend_from_slice(icmp);
        frame[icmp_start] = 0; // Echo Reply
        frame[icmp_start + 2] = 0;
        frame[icmp_start + 3] = 0;
        let csum = internet_checksum(&frame[icmp_start..]);
        frame[icmp_start + 2..icmp_start + 4].copy_from_slice(&csum.to_be_bytes());
        self.enqueue_rx_with_hdr([0u8; 10], frame);
    }

    pub fn emit_udp(
        &mut self,
        src: Ipv4Addr,
        src_port: u16,
        dst: Ipv4Addr,
        dst_port: u16,
        payload: &[u8],
    ) {
        let udp_len = 8 + payload.len();
        let total_ip_len = 20 + udp_len;
        if total_ip_len > u16::MAX as usize {
            return;
        }
        let mut frame = self.alloc_frame(ETH_HLEN + total_ip_len);
        self.push_eth_ipv4_hdr(&mut frame, src, dst, IP_PROTO_UDP, total_ip_len);
        let udp_start = frame.len();
        frame.extend_from_slice(&src_port.to_be_bytes());
        frame.extend_from_slice(&dst_port.to_be_bytes());
        frame.extend_from_slice(&(udp_len as u16).to_be_bytes());
        frame.extend_from_slice(&[0, 0]);
        frame.extend_from_slice(payload);
        let csum = transport_checksum(src, dst, IP_PROTO_UDP, &frame[udp_start..]);
        let csum = if csum == 0 { 0xffff } else { csum };
        frame[udp_start + 6..udp_start + 8].copy_from_slice(&csum.to_be_bytes());
        self.enqueue_rx_with_hdr([0u8; 10], frame);
    }

    pub fn handle_dhcp(&mut self, bootp: &[u8]) {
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
        let mut resp = [0u8; 300];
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
        self.emit_udp(GATEWAY_IP, 67, Ipv4Addr::BROADCAST, 68, &resp[..pos + 1]);
    }

    pub fn emit_tcp(&mut self, seg: TcpSegment, payload: &[u8]) {
        self.emit_tcp_slices(seg, payload, &[]);
    }

    pub fn emit_tcp_slices(&mut self, seg: TcpSegment, a: &[u8], b: &[u8]) {
        let payload_len = a.len() + b.len();
        let has_syn = seg.flags & TCP_SYN != 0;
        let hdr_len = if has_syn {
            if seg.send_wscale { 28 } else { 24 }
        } else {
            20
        };
        let tcp_len = hdr_len + payload_len;
        let total_ip_len = 20 + tcp_len;
        if total_ip_len > u16::MAX as usize {
            return;
        }
        let is_gso = self.guest_tso4 && !has_syn && payload_len > TCP_MSS;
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

        let mut frame = self.alloc_frame(ETH_HLEN + total_ip_len);
        self.push_eth_ipv4_hdr(&mut frame, seg.src, seg.dst, IP_PROTO_TCP, total_ip_len);

        let tcp_start = frame.len();
        frame.extend_from_slice(&seg.src_port.to_be_bytes());
        frame.extend_from_slice(&seg.dst_port.to_be_bytes());
        frame.extend_from_slice(&seg.seq.to_be_bytes());
        frame.extend_from_slice(&seg.ack.to_be_bytes());
        frame.push(((hdr_len / 4) as u8) << 4);
        frame.push(seg.flags);
        frame.extend_from_slice(&seg.rx_window.to_be_bytes());
        frame.extend_from_slice(&[0, 0]); // TCP checksum placeholder
        frame.extend_from_slice(&[0, 0]); // urgent
        if has_syn {
            // MSS option = 1460
            frame.extend_from_slice(&[2, 4, (TCP_MSS >> 8) as u8, (TCP_MSS & 0xff) as u8]);
            if seg.send_wscale {
                // RFC-7323 Window Scale shift 0 + NOP padding (enables guest's shift).
                frame.extend_from_slice(&[3, 3, 0, 1]);
            }
        }
        frame.extend_from_slice(a);
        frame.extend_from_slice(b);
        let tcp_csum = if self.guest_csum {
            pseudo_header_sum(seg.src, seg.dst, IP_PROTO_TCP, tcp_len as u16)
        } else {
            transport_checksum(seg.src, seg.dst, IP_PROTO_TCP, &frame[tcp_start..])
        };
        frame[tcp_start + 16..tcp_start + 18].copy_from_slice(&tcp_csum.to_be_bytes());
        self.enqueue_rx_with_hdr(hdr, frame);
    }
}

/// Parses RFC-7323 Window Scale option (kind 3, len 3) from a TCP options slice.
pub(super) fn parse_tcp_wscale(opts: &[u8]) -> Option<u8> {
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

#[inline]
fn ones_complement_sum(mut sum: u32, data: &[u8]) -> u32 {
    let (pairs, rem) = data.as_chunks::<2>();
    for &[hi, lo] in pairs {
        sum += u16::from_be_bytes([hi, lo]) as u32;
    }
    if let Some(&last) = rem.first() {
        sum += (last as u32) << 8;
    }
    sum
}

#[inline]
fn fold_checksum(mut sum: u32) -> u16 {
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum as u16
}

#[inline]
fn pseudo_header_raw_sum(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, payload_len: u32) -> u32 {
    let mut sum = ones_complement_sum(0, &src.octets());
    sum = ones_complement_sum(sum, &dst.octets());
    sum + (proto as u32) + payload_len
}

/// Uncomplemented 16-bit one's-complement sum of the IPv4 TCP/UDP pseudo-header
/// (required in the TCP checksum field for `VIRTIO_NET_HDR_F_NEEDS_CSUM`).
pub(super) fn pseudo_header_sum(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, payload_len: u16) -> u16 {
    fold_checksum(pseudo_header_raw_sum(src, dst, proto, payload_len as u32))
}

pub(super) fn internet_checksum(data: &[u8]) -> u16 {
    !fold_checksum(ones_complement_sum(0, data))
}

pub(super) fn transport_checksum(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, segment: &[u8]) -> u16 {
    let sum = pseudo_header_raw_sum(src, dst, proto, segment.len() as u32);
    !fold_checksum(ones_complement_sum(sum, segment))
}

/// Converts an offloaded `RxFrame` (`GSO_TCPV4` and/or `NEEDS_CSUM`) into one
/// or more frames compliant with `(guest_csum, guest_tso4)`, appending them to
/// `out`. Malformed offloaded frames that cannot be parsed safely are dropped.
pub(crate) fn downgrade_rx_frame(
    mut frame: RxFrame,
    guest_csum: bool,
    guest_tso4: bool,
    out: &mut impl Extend<RxFrame>,
) {
    let allow_tso4 = guest_csum && guest_tso4;
    let flags = frame.hdr[0];
    let gso_type = frame.hdr[1];
    let needs_gso_split = gso_type == VIRTIO_NET_HDR_GSO_TCPV4 && !allow_tso4;
    let needs_csum_fill = (flags & VIRTIO_NET_HDR_F_NEEDS_CSUM) != 0 && !guest_csum;

    if gso_type == 0 && !needs_csum_fill {
        out.extend(std::iter::once(frame));
        return;
    }
    if gso_type == VIRTIO_NET_HDR_GSO_TCPV4 && allow_tso4 {
        out.extend(std::iter::once(frame));
        return;
    }

    if needs_gso_split {
        let data = &frame.data;
        if data.len() < ETH_HLEN + 20 {
            return;
        }
        let ethertype = u16::from_be_bytes([data[12], data[13]]);
        if ethertype != ETH_TYPE_IPV4 || (data[ETH_HLEN] >> 4) != 4 {
            return;
        }
        let ihl = ((data[ETH_HLEN] & 0x0f) as usize) * 4;
        if ihl < 20 || data.len() < ETH_HLEN + ihl + 20 || data[ETH_HLEN + 9] != IP_PROTO_TCP {
            return;
        }
        let tcp_start = ETH_HLEN + ihl;
        let tcp_hdr_len = ((data[tcp_start + 12] >> 4) as usize) * 4;
        let hdr_end = tcp_start + tcp_hdr_len;
        if tcp_hdr_len < 20 || hdr_end > data.len() {
            return;
        }
        let gso_size = match u16::from_le_bytes([frame.hdr[4], frame.hdr[5]]) as usize {
            0 => TCP_MSS,
            n => n,
        };
        let src = Ipv4Addr::new(
            data[ETH_HLEN + 12],
            data[ETH_HLEN + 13],
            data[ETH_HLEN + 14],
            data[ETH_HLEN + 15],
        );
        let dst = Ipv4Addr::new(
            data[ETH_HLEN + 16],
            data[ETH_HLEN + 17],
            data[ETH_HLEN + 18],
            data[ETH_HLEN + 19],
        );
        let base_ip_id = u16::from_be_bytes([data[ETH_HLEN + 4], data[ETH_HLEN + 5]]);
        let base_seq = u32::from_be_bytes([
            data[tcp_start + 4],
            data[tcp_start + 5],
            data[tcp_start + 6],
            data[tcp_start + 7],
        ]);
        let payload = &data[hdr_end..];
        let mut off = 0usize;
        let mut idx = 0u16;
        loop {
            let end = (off + gso_size).min(payload.len());
            let chunk = &payload[off..end];
            let tcp_len = tcp_hdr_len + chunk.len();
            let total_ip_len = ihl + tcp_len;
            if total_ip_len > u16::MAX as usize {
                return;
            }
            let mut seg = Vec::with_capacity(hdr_end + chunk.len());
            seg.extend_from_slice(&data[..hdr_end]);
            seg.extend_from_slice(chunk);
            seg[ETH_HLEN + 2..ETH_HLEN + 4].copy_from_slice(&(total_ip_len as u16).to_be_bytes());
            seg[ETH_HLEN + 4..ETH_HLEN + 6]
                .copy_from_slice(&base_ip_id.wrapping_add(idx).to_be_bytes());
            seg[ETH_HLEN + 10..ETH_HLEN + 12].copy_from_slice(&[0, 0]);
            let ip_csum = internet_checksum(&seg[ETH_HLEN..ETH_HLEN + ihl]);
            seg[ETH_HLEN + 10..ETH_HLEN + 12].copy_from_slice(&ip_csum.to_be_bytes());
            seg[tcp_start + 4..tcp_start + 8]
                .copy_from_slice(&base_seq.wrapping_add(off as u32).to_be_bytes());
            if end < payload.len() {
                seg[tcp_start + 13] &= !(TCP_FIN | TCP_PSH);
            }
            seg[tcp_start + 16..tcp_start + 18].copy_from_slice(&[0, 0]);
            let mut seg_hdr = [0u8; 10];
            if guest_csum {
                let psum = pseudo_header_sum(src, dst, IP_PROTO_TCP, tcp_len as u16);
                seg[tcp_start + 16..tcp_start + 18].copy_from_slice(&psum.to_be_bytes());
                seg_hdr[0] = VIRTIO_NET_HDR_F_NEEDS_CSUM;
                seg_hdr[6..8].copy_from_slice(&(tcp_start as u16).to_le_bytes());
                seg_hdr[8..10].copy_from_slice(&16u16.to_le_bytes());
            } else {
                let csum = transport_checksum(src, dst, IP_PROTO_TCP, &seg[tcp_start..]);
                seg[tcp_start + 16..tcp_start + 18].copy_from_slice(&csum.to_be_bytes());
            }
            out.extend(std::iter::once(RxFrame {
                hdr: seg_hdr,
                data: seg,
            }));
            off = end;
            idx = idx.wrapping_add(1);
            if off >= payload.len() {
                break;
            }
        }
        return;
    }

    if needs_csum_fill {
        let csum_start = u16::from_le_bytes([frame.hdr[6], frame.hdr[7]]) as usize;
        let csum_offset = u16::from_le_bytes([frame.hdr[8], frame.hdr[9]]) as usize;
        let Some(field) = csum_start.checked_add(csum_offset) else {
            return;
        };
        if csum_start >= frame.data.len() || field + 2 > frame.data.len() {
            return;
        }
        let csum = internet_checksum(&frame.data[csum_start..]);
        frame.data[field..field + 2].copy_from_slice(&csum.to_be_bytes());
        frame.hdr = [0u8; 10];
        out.extend(std::iter::once(frame));
    }
}
