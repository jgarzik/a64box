//! TCP NAT and `hostfwd=tcp` connection table, sliding window / RFC-7323
//! window scaling, fast/RTO retransmission, and direct `io_uring` streaming.

use super::packet::{
    FrameEmitter, GATEWAY_IP, TCP_ACK, TCP_FIN, TCP_GSO_MAX, TCP_MSS, TCP_PSH, TCP_RST, TCP_SYN,
    TCP_WINDOW, TcpSegment, parse_tcp_wscale,
};
use super::{IDLE_TIMEOUT, PollReadiness};
use crate::io_uring::{IoRing, connect_tcp_v4_nonblock};
use std::collections::{HashMap, VecDeque};
use std::io::ErrorKind;
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

pub(super) const MAX_TCP_CONNS: usize = 128;
const MAX_TO_HOST_BUF: usize = 256 * 1024;
const MAX_SCALED_WINDOW: usize = 4 * 1024 * 1024;
/// Global cap across all active TCP connections' `unacked + to_host` queues
/// so a guest cannot amplify host heap usage across 128 sockets.
pub(super) const MAX_TOTAL_TCP_BUF: usize = 32 * 1024 * 1024;
const TCP_RTO: Duration = Duration::from_millis(200);

type TcpKey = (Ipv4Addr, u16, Ipv4Addr, u16);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TcpState {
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

pub(super) struct TcpFwdListener {
    pub listener: TcpListener,
    pub guest_ip: Ipv4Addr,
    pub guest_port: u16,
}

pub(super) struct TcpConn {
    pub guest_ip: Ipv4Addr,
    pub guest_port: u16,
    pub remote_ip: Ipv4Addr,
    pub remote_port: u16,
    /// Next sequence number we send to the guest.
    pub host_seq: u32,
    /// Highest sequence number acknowledged by the guest (`guest_ack <= host_seq`).
    pub guest_ack: u32,
    /// Unacknowledged host->guest bytes `[guest_ack .. host_seq)` for window
    /// tracking and fast/RTO retransmission.
    pub unacked: VecDeque<u8>,
    /// Consecutive duplicate ACKs seen for `guest_ack` (fast retransmit at 3).
    dup_acks: u8,
    /// Next sequence number we expect from the guest.
    pub guest_seq: u32,
    /// Guest's effective advertised receive window in bytes (after RFC-7323 shift).
    pub guest_window: usize,
    /// Negotiated RFC-7323 window scale shift for the guest's receive window (`0..=14`).
    guest_wscale: u8,
    /// Whether the guest offered RFC-7323 Window Scale in its SYN.
    guest_wscale_offered: bool,
    pub state: TcpState,
    pub stream: TcpStream,
    /// Pending guest -> host bytes if host socket returned `WouldBlock`.
    pub to_host: VecDeque<u8>,
    /// Host socket returned EOF; emit FIN once `unacked` is drained.
    pub host_eof: bool,
    /// Guest has sent FIN; half-close (`shutdown(Write)`) once `to_host` drains.
    guest_fin: bool,
    /// `shutdown(Write)` has already been issued on `stream`.
    write_shut: bool,
    last_tx: Instant,
    last_active: Instant,
}

struct TcpInit {
    key: TcpKey,
    host_seq: u32,
    guest_seq: u32,
    guest_window: usize,
    guest_wscale: u8,
    guest_wscale_offered: bool,
    state: TcpState,
}

impl TcpConn {
    fn new(init: TcpInit, stream: TcpStream, now: Instant) -> Self {
        let (guest_ip, guest_port, remote_ip, remote_port) = init.key;
        Self {
            guest_ip,
            guest_port,
            remote_ip,
            remote_port,
            host_seq: init.host_seq,
            guest_ack: init.host_seq,
            unacked: VecDeque::new(),
            dup_acks: 0,
            guest_seq: init.guest_seq,
            guest_window: init.guest_window,
            guest_wscale: init.guest_wscale,
            guest_wscale_offered: init.guest_wscale_offered,
            state: init.state,
            stream,
            to_host: VecDeque::new(),
            host_eof: false,
            guest_fin: false,
            write_shut: false,
            last_tx: now,
            last_active: now,
        }
    }

    fn key(&self) -> TcpKey {
        (
            self.guest_ip,
            self.guest_port,
            self.remote_ip,
            self.remote_port,
        )
    }

    fn rx_window(&self) -> u16 {
        MAX_TO_HOST_BUF
            .saturating_sub(self.to_host.len())
            .min(TCP_WINDOW as usize) as u16
    }

    fn seg(&self, seq: u32, flags: u8, rx_window: u16, send_wscale: bool) -> TcpSegment {
        TcpSegment {
            src: self.remote_ip,
            src_port: self.remote_port,
            dst: self.guest_ip,
            dst_port: self.guest_port,
            seq,
            ack: self.guest_seq,
            flags,
            rx_window,
            send_wscale,
        }
    }

    fn emit_unacked_head(&self, emitter: &mut FrameEmitter) {
        let rtx_len = self.unacked.len().min(TCP_MSS);
        let (front, back) = self.unacked.as_slices();
        let take_front = rtx_len.min(front.len());
        let take_back = rtx_len - take_front;
        emitter.emit_tcp_slices(
            self.seg(self.guest_ack, TCP_PSH | TCP_ACK, self.rx_window(), false),
            &front[..take_front],
            &back[..take_back],
        );
    }
}

/// Active TCP connection table with O(1) 4-tuple lookup and O(1) global buffer
/// accounting.
pub(super) struct TcpTable {
    conns: Vec<TcpConn>,
    index: HashMap<TcpKey, usize>,
    total_buffered: usize,
    ephemeral_port: u16,
    seq_seed: u32,
}

impl TcpTable {
    pub fn new() -> Self {
        Self {
            conns: Vec::new(),
            index: HashMap::new(),
            total_buffered: 0,
            ephemeral_port: 49152,
            seq_seed: 0x1020_3040,
        }
    }

    pub fn conns(&self) -> &[TcpConn] {
        &self.conns
    }

    pub fn len(&self) -> usize {
        self.conns.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.conns.is_empty()
    }

    #[inline]
    pub fn total_buffered(&self) -> usize {
        self.total_buffered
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

    fn insert(&mut self, conn: TcpConn) {
        let idx = self.conns.len();
        let key = conn.key();
        self.total_buffered += conn.unacked.len() + conn.to_host.len();
        self.conns.push(conn);
        self.index.insert(key, idx);
    }

    fn remove(&mut self, idx: usize) {
        let removed = self.conns.swap_remove(idx);
        self.total_buffered -= removed.unacked.len() + removed.to_host.len();
        self.index.remove(&removed.key());
        if let Some(moved) = self.conns.get(idx) {
            self.index.insert(moved.key(), idx);
        }
    }

    pub fn handle_packet(
        &mut self,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        src: Ipv4Addr,
        dst: Ipv4Addr,
        tcp: &[u8],
    ) {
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
        let opts = &tcp[20..data_off];
        let now = Instant::now();
        let key = (src, src_port, dst, dst_port);

        let existing = self.index.get(&key).copied();
        if flags & TCP_RST != 0 {
            if let Some(idx) = existing {
                self.remove(idx);
            }
            return;
        }

        let existing = match existing {
            Some(idx)
                if self.conns[idx].state == TcpState::FinWait
                    && (flags & (TCP_SYN | TCP_ACK) == TCP_SYN) =>
            {
                // Allow immediate 4-tuple reuse when a fresh SYN arrives for a FinWait socket.
                self.remove(idx);
                None
            }
            other => other,
        };

        if let Some(idx) = existing {
            self.handle_existing(
                idx,
                ring,
                emitter,
                TcpIn {
                    seq,
                    ack,
                    flags,
                    window,
                    opts,
                    payload,
                    now,
                },
            );
            return;
        }

        if flags & (TCP_SYN | TCP_ACK) == TCP_SYN {
            self.handle_outbound_syn(emitter, key, seq, window, opts, now);
        } else if flags & TCP_ACK != 0 {
            emitter.emit_tcp(
                TcpSegment {
                    src: dst,
                    src_port: dst_port,
                    dst: src,
                    dst_port: src_port,
                    seq: ack,
                    ack: 0,
                    flags: TCP_RST,
                    rx_window: 0,
                    send_wscale: false,
                },
                &[],
            );
        }
    }

    fn handle_existing(
        &mut self,
        idx: usize,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        pkt: TcpIn<'_>,
    ) {
        let total_buf = &mut self.total_buffered;
        let conn = &mut self.conns[idx];
        conn.last_active = pkt.now;
        let raw_win = pkt.window as usize;
        if pkt.flags & TCP_SYN == 0 {
            conn.guest_window = (raw_win << conn.guest_wscale).min(MAX_SCALED_WINDOW);
        } else {
            conn.guest_window = raw_win;
        }

        if conn.state == TcpState::Connecting {
            return;
        }
        if conn.state == TcpState::SynSent {
            if (pkt.flags & (TCP_SYN | TCP_ACK) == TCP_SYN | TCP_ACK) && pkt.ack == conn.host_seq {
                conn.guest_seq = pkt.seq.wrapping_add(1);
                conn.guest_ack = conn.host_seq;
                let offered = parse_tcp_wscale(pkt.opts);
                conn.guest_wscale = offered.unwrap_or(0);
                conn.guest_wscale_offered = offered.is_some();
                conn.state = TcpState::Established;
                emitter.emit_tcp(
                    conn.seg(conn.host_seq, TCP_ACK, conn.rx_window(), false),
                    &[],
                );
            }
            return;
        }

        // Advance sliding send window on cumulative guest ACK, or trigger fast
        // retransmit on 3 duplicate ACKs while data is in flight.
        if pkt.flags & TCP_ACK != 0 {
            let in_flight = conn.host_seq.wrapping_sub(conn.guest_ack);
            let advance = pkt.ack.wrapping_sub(conn.guest_ack);
            if advance > 0 && advance <= in_flight {
                let drop_bytes = (advance as usize).min(conn.unacked.len());
                conn.unacked.drain(..drop_bytes);
                *total_buf -= drop_bytes;
                conn.guest_ack = pkt.ack;
                conn.dup_acks = 0;
                conn.last_tx = pkt.now;
            } else if advance == 0 && !conn.unacked.is_empty() && pkt.payload.is_empty() {
                conn.dup_acks = conn.dup_acks.saturating_add(1);
                if conn.dup_acks == 3 {
                    conn.last_tx = pkt.now;
                    conn.emit_unacked_head(emitter);
                }
            }
        }

        let mut need_ack = false;
        if !pkt.payload.is_empty() && pkt.seq == conn.guest_seq && !conn.guest_fin {
            let global_room = MAX_TOTAL_TCP_BUF.saturating_sub(*total_buf);
            let room = MAX_TO_HOST_BUF
                .saturating_sub(conn.to_host.len())
                .min(global_room);
            let take = pkt.payload.len().min(room);
            if take > 0 {
                conn.guest_seq = conn.guest_seq.wrapping_add(take as u32);
                // Fast path: send directly from the guest frame when `to_host` is empty,
                // buffering only any unsent remainder.
                let slice = &pkt.payload[..take];
                if conn.to_host.is_empty() {
                    match ring.send_nonblock(conn.stream.as_raw_fd(), slice) {
                        Ok(n) if n >= take => {}
                        Ok(n) => {
                            let rem = &slice[n..];
                            conn.to_host.extend(rem);
                            *total_buf += rem.len();
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            conn.to_host.extend(slice);
                            *total_buf += slice.len();
                        }
                        Err(_) => {}
                    }
                } else {
                    conn.to_host.extend(slice);
                    *total_buf += take;
                }
                need_ack = true;
            }
        }
        let got_fin = pkt.flags & TCP_FIN != 0
            && pkt.seq.wrapping_add(pkt.payload.len() as u32) == conn.guest_seq;
        let dup_fin = pkt.flags & TCP_FIN != 0
            && conn.guest_fin
            && pkt
                .seq
                .wrapping_add(pkt.payload.len() as u32)
                .wrapping_add(1)
                == conn.guest_seq;
        if got_fin && !conn.guest_fin {
            conn.guest_seq = conn.guest_seq.wrapping_add(1);
            conn.guest_fin = true;
            need_ack = true;
        }
        flush_to_host(ring, conn, total_buf);

        let rx_win = conn.rx_window();
        if (got_fin || dup_fin) && conn.state == TcpState::FinWait {
            emitter.emit_tcp(conn.seg(conn.host_seq, TCP_ACK, rx_win, false), &[]);
            self.remove(idx);
        } else if need_ack || (got_fin && conn.guest_fin) || dup_fin {
            emitter.emit_tcp(conn.seg(conn.host_seq, TCP_ACK, rx_win, false), &[]);
        }
    }

    fn handle_outbound_syn(
        &mut self,
        emitter: &mut FrameEmitter,
        key: TcpKey,
        seq: u32,
        window: u16,
        opts: &[u8],
        now: Instant,
    ) {
        let (src, src_port, dst, dst_port) = key;
        let emit_rst = |emitter: &mut FrameEmitter| {
            emitter.emit_tcp(
                TcpSegment {
                    src: dst,
                    src_port: dst_port,
                    dst: src,
                    dst_port: src_port,
                    seq: 0,
                    ack: seq.wrapping_add(1),
                    flags: TCP_RST | TCP_ACK,
                    rx_window: 0,
                    send_wscale: false,
                },
                &[],
            );
        };
        if self.conns.len() >= MAX_TCP_CONNS {
            emit_rst(emitter);
            return;
        }
        let target_ip = if dst == GATEWAY_IP {
            Ipv4Addr::LOCALHOST
        } else {
            dst
        };
        let offered_wscale = parse_tcp_wscale(opts);
        let guest_wscale = offered_wscale.unwrap_or(0);
        let send_wscale = offered_wscale.is_some();
        match connect_tcp_v4_nonblock(target_ip, dst_port) {
            Ok((stream, connected_now)) => {
                let _ = stream.set_nodelay(true);
                let host_seq = self.next_seq();
                let guest_seq = seq.wrapping_add(1);
                if connected_now {
                    let conn = TcpConn::new(
                        TcpInit {
                            key,
                            host_seq: host_seq.wrapping_add(1),
                            guest_seq,
                            guest_window: window as usize,
                            guest_wscale,
                            guest_wscale_offered: send_wscale,
                            state: TcpState::Established,
                        },
                        stream,
                        now,
                    );
                    self.insert(conn);
                    emitter.emit_tcp(
                        TcpSegment {
                            src: dst,
                            src_port: dst_port,
                            dst: src,
                            dst_port: src_port,
                            seq: host_seq,
                            ack: guest_seq,
                            flags: TCP_SYN | TCP_ACK,
                            rx_window: TCP_WINDOW,
                            send_wscale,
                        },
                        &[],
                    );
                } else {
                    let conn = TcpConn::new(
                        TcpInit {
                            key,
                            host_seq,
                            guest_seq,
                            guest_window: window as usize,
                            guest_wscale,
                            guest_wscale_offered: send_wscale,
                            state: TcpState::Connecting,
                        },
                        stream,
                        now,
                    );
                    self.insert(conn);
                }
            }
            Err(_) => emit_rst(emitter),
        }
    }

    pub fn accept_forwards(
        &mut self,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        tcp_fwds: &[TcpFwdListener],
        readiness: &PollReadiness,
        now: Instant,
    ) {
        for fwd in tcp_fwds {
            let fd = fwd.listener.as_raw_fd();
            if !readiness.is_readable(fd) {
                continue;
            }
            while self.conns.len() < MAX_TCP_CONNS {
                match ring.accept_nonblock(fd) {
                    Ok(client_fd) => {
                        let stream = TcpStream::from(client_fd);
                        if stream.set_nodelay(true).is_ok() {
                            let mut chosen = None;
                            for _ in 0..=MAX_TCP_CONNS {
                                let p = self.next_ephemeral();
                                if !self.index.contains_key(&(
                                    fwd.guest_ip,
                                    fwd.guest_port,
                                    GATEWAY_IP,
                                    p,
                                )) {
                                    chosen = Some(p);
                                    break;
                                }
                            }
                            let Some(remote_port) = chosen else {
                                continue;
                            };
                            let host_seq = self.next_seq();
                            let conn = TcpConn::new(
                                TcpInit {
                                    key: (fwd.guest_ip, fwd.guest_port, GATEWAY_IP, remote_port),
                                    host_seq: host_seq.wrapping_add(1),
                                    guest_seq: 0,
                                    guest_window: TCP_WINDOW as usize,
                                    guest_wscale: 0,
                                    guest_wscale_offered: false,
                                    state: TcpState::SynSent,
                                },
                                stream,
                                now,
                            );
                            self.insert(conn);
                            emitter.emit_tcp(
                                TcpSegment {
                                    src: GATEWAY_IP,
                                    src_port: remote_port,
                                    dst: fwd.guest_ip,
                                    dst_port: fwd.guest_port,
                                    seq: host_seq,
                                    ack: 0,
                                    flags: TCP_SYN,
                                    rx_window: TCP_WINDOW,
                                    send_wscale: true,
                                },
                                &[],
                            );
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }
    }

    pub fn poll_conns(
        &mut self,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        recv_buf: &mut [u8],
        readiness: &PollReadiness,
        now: Instant,
    ) {
        let mut i = 0;
        while i < self.conns.len() {
            if self.conns[i].state == TcpState::Connecting {
                if self.poll_connecting(i, ring, emitter, readiness, now) {
                    continue;
                }
                i += 1;
                continue;
            }
            if now.duration_since(self.conns[i].last_active) > IDLE_TIMEOUT {
                self.remove(i);
                continue;
            }
            let fd = self.conns[i].stream.as_raw_fd();
            if !self.conns[i].to_host.is_empty() && readiness.is_writable(fd) {
                flush_to_host(ring, &mut self.conns[i], &mut self.total_buffered);
            }
            match self.conns[i].state {
                TcpState::Established => {
                    if self.poll_established(i, ring, emitter, recv_buf, readiness, now) {
                        continue;
                    }
                }
                TcpState::FinWait => {
                    let conn = &mut self.conns[i];
                    if conn.guest_ack != conn.host_seq
                        && now.duration_since(conn.last_tx) >= TCP_RTO
                        && emitter.can_enqueue()
                    {
                        conn.last_tx = now;
                        let seg = conn.seg(
                            conn.host_seq.wrapping_sub(1),
                            TCP_FIN | TCP_ACK,
                            conn.rx_window(),
                            false,
                        );
                        emitter.emit_tcp(seg, &[]);
                    }
                }
                TcpState::Connecting | TcpState::SynSent => {}
            }
            i += 1;
        }
    }

    /// Returns `true` if `self.conns[i]` was removed via `swap_remove`.
    fn poll_connecting(
        &mut self,
        i: usize,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        readiness: &PollReadiness,
        now: Instant,
    ) -> bool {
        let fd = self.conns[i].stream.as_raw_fd();
        let ready = match readiness.revents_for(fd, libc::POLLOUT) {
            Some(rev) => rev & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0,
            None => {
                let mut rev = [0i16; 1];
                ring.wait_ready_into(&[(fd, libc::POLLOUT)], &mut rev, Duration::ZERO)
                    .is_ok()
                    && (rev[0] & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0)
            }
        };
        if ready {
            let conn = &mut self.conns[i];
            if matches!(conn.stream.take_error(), Ok(None)) {
                let syn_seq = conn.host_seq;
                let next_seq = syn_seq.wrapping_add(1);
                conn.host_seq = next_seq;
                conn.guest_ack = next_seq;
                conn.state = TcpState::Established;
                conn.last_tx = now;
                conn.last_active = now;
                let seg = conn.seg(
                    syn_seq,
                    TCP_SYN | TCP_ACK,
                    conn.rx_window(),
                    conn.guest_wscale_offered,
                );
                emitter.emit_tcp(seg, &[]);
                return false;
            }
            let seg = conn.seg(0, TCP_RST | TCP_ACK, 0, false);
            emitter.emit_tcp(seg, &[]);
            self.remove(i);
            return true;
        }
        if now.duration_since(self.conns[i].last_active) > Duration::from_secs(5) {
            let seg = self.conns[i].seg(0, TCP_RST | TCP_ACK, 0, false);
            emitter.emit_tcp(seg, &[]);
            self.remove(i);
            return true;
        }
        false
    }

    /// Returns `true` if `self.conns[i]` was removed via `swap_remove`.
    fn poll_established(
        &mut self,
        i: usize,
        ring: &mut IoRing,
        emitter: &mut FrameEmitter,
        recv_buf: &mut [u8],
        readiness: &PollReadiness,
        now: Instant,
    ) -> bool {
        let total_buf = &mut self.total_buffered;
        let conn = &mut self.conns[i];
        let rx_window = conn.rx_window();
        // RTO retransmission if guest missed a segment.
        if !conn.unacked.is_empty()
            && now.duration_since(conn.last_tx) >= TCP_RTO
            && emitter.can_enqueue()
        {
            conn.last_tx = now;
            conn.emit_unacked_head(emitter);
        }

        // Pull up to 64 KiB per `io_uring` `IORING_OP_RECV` within the guest's
        // advertised window, emitting one TSOv4 super-packet when `GUEST_TSO4`
        // is negotiated or MSS-sized segments otherwise.
        let fd = conn.stream.as_raw_fd();
        let guest_tso4 = emitter.guest_tso4;
        let max_burst = if guest_tso4 { 8 } else { 32 };
        let mut burst = 0usize;
        let mut removed = false;
        if readiness.is_readable(fd) {
            while !conn.host_eof && burst < max_burst && emitter.can_enqueue() {
                let in_flight = conn.host_seq.wrapping_sub(conn.guest_ack) as usize;
                let win_avail = conn
                    .guest_window
                    .saturating_sub(in_flight)
                    .min(MAX_TOTAL_TCP_BUF.saturating_sub(*total_buf));
                if win_avail == 0 {
                    break;
                }
                let queue_slots = emitter.remaining_slots();
                let max_read = if guest_tso4 {
                    win_avail.min(TCP_GSO_MAX)
                } else {
                    win_avail
                        .min(queue_slots.saturating_mul(TCP_MSS))
                        .min(TCP_GSO_MAX)
                };
                match ring.recv_nonblock(fd, &mut recv_buf[..max_read]) {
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
                        conn.unacked.extend(&recv_buf[..n]);
                        *total_buf += n;
                        conn.last_active = now;
                        if guest_tso4 {
                            burst += 1;
                            emitter.emit_tcp(
                                conn.seg(base_seq, TCP_PSH | TCP_ACK, rx_window, false),
                                &recv_buf[..n],
                            );
                        } else {
                            let mut off = 0usize;
                            while off < n {
                                let end = (off + TCP_MSS).min(n);
                                burst += 1;
                                emitter.emit_tcp(
                                    conn.seg(
                                        base_seq.wrapping_add(off as u32),
                                        TCP_PSH | TCP_ACK,
                                        rx_window,
                                        false,
                                    ),
                                    &recv_buf[off..end],
                                );
                                off = end;
                            }
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        emitter.emit_tcp(conn.seg(conn.host_seq, TCP_RST | TCP_ACK, 0, false), &[]);
                        removed = true;
                        break;
                    }
                }
            }
        }
        if removed {
            self.remove(i);
            return true;
        }
        // Only emit FIN after all host data has been delivered and ACKed
        // (or immediately if no unacked bytes remain).
        if conn.host_eof && conn.unacked.is_empty() && emitter.can_enqueue() {
            let seq = conn.host_seq;
            conn.host_seq = conn.host_seq.wrapping_add(1);
            conn.last_active = now;
            conn.last_tx = now;
            let remove = conn.guest_fin;
            conn.state = TcpState::FinWait;
            emitter.emit_tcp(conn.seg(seq, TCP_FIN | TCP_ACK, rx_window, false), &[]);
            if remove {
                self.remove(i);
                return true;
            }
        }
        false
    }
}

struct TcpIn<'a> {
    seq: u32,
    ack: u32,
    flags: u8,
    window: u16,
    opts: &'a [u8],
    payload: &'a [u8],
    now: Instant,
}

fn flush_to_host(ring: &mut IoRing, conn: &mut TcpConn, total_buf: &mut usize) {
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
                *total_buf -= n;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(_) => {
                *total_buf -= conn.to_host.len();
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
