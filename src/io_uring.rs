//! Pure-Rust Linux `io_uring` ring for block, file, console, and network I/O.
//!
//! Talks directly to the Linux x86-64 `io_uring_setup` (425) and
//! `io_uring_enter` (426) syscalls with zero C/liburing dependencies.
//! Falls back transparently to POSIX syscalls only if the host environment
//! blocks `io_uring_setup` (for example under seccomp in restricted containers).

use std::io::{self, Error, ErrorKind};
use std::net::{Ipv4Addr, SocketAddrV4};
use std::os::fd::RawFd;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;

const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IOSQE_IO_LINK: u8 = 1 << 2;

const IORING_OP_READV: u8 = 1;
const IORING_OP_WRITEV: u8 = 2;
const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_POLL_ADD: u8 = 6;
const IORING_OP_SENDMSG: u8 = 9;
const IORING_OP_RECVMSG: u8 = 10;
const IORING_OP_TIMEOUT: u8 = 11;
const IORING_OP_ACCEPT: u8 = 13;
const IORING_OP_ASYNC_CANCEL: u8 = 14;
const IORING_OP_LINK_TIMEOUT: u8 = 15;
const IORING_OP_FALLOCATE: u8 = 17;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_OP_SEND: u8 = 26;
const IORING_OP_RECV: u8 = 27;
const IORING_FSYNC_DATASYNC: u32 = 1 << 0;
/// `off = -1` tells `IORING_OP_READ` / `IORING_OP_WRITE` to use the current
/// stream position (required for non-seekable fds like pipes, tty, tun, eventfd).
const IORING_OFFSET_STREAM: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KernelTimespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    pad2: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<IoSqringOffsets>() == 40);
    assert!(std::mem::size_of::<IoCqringOffsets>() == 40);
    assert!(std::mem::size_of::<IoUringParams>() == 120);
    assert!(std::mem::offset_of!(IoUringParams, sq_off) == 40);
    assert!(std::mem::offset_of!(IoUringParams, cq_off) == 80);
    assert!(std::mem::size_of::<IoUringSqe>() == 64);
    assert!(std::mem::offset_of!(IoUringSqe, off) == 8);
    assert!(std::mem::offset_of!(IoUringSqe, addr) == 16);
    assert!(std::mem::offset_of!(IoUringSqe, len) == 24);
    assert!(std::mem::offset_of!(IoUringSqe, op_flags) == 28);
    assert!(std::mem::offset_of!(IoUringSqe, user_data) == 32);
    assert!(std::mem::size_of::<IoUringCqe>() == 16);
};

/// One scatter-gather segment for a batched read or write submission.
#[derive(Clone, Copy)]
pub struct IoSegment {
    pub ptr: *mut u8,
    pub len: usize,
    pub file_offset: u64,
}

/// Heap-owned scratch descriptors referenced by in-flight `io_uring` SQEs so
/// kernel pointers never alias method stack frames.
struct RingScratch {
    ts: KernelTimespec,
    addr: libc::sockaddr_in,
    iov: libc::iovec,
    msg: libc::msghdr,
    iovs: Vec<libc::iovec>,
}

impl RingScratch {
    fn new() -> Self {
        // SAFETY: zero-initialized C POD structs (`KernelTimespec`, `sockaddr_in`,
        // `iovec`, `msghdr`) are valid.
        unsafe {
            Self {
                ts: KernelTimespec {
                    tv_sec: 0,
                    tv_nsec: 0,
                },
                addr: std::mem::zeroed(),
                iov: std::mem::zeroed(),
                msg: std::mem::zeroed(),
                iovs: Vec::new(),
            }
        }
    }
}

struct KernelRing {
    fd: RawFd,
    mapped: bool,
    sq_ring: NonNull<u8>,
    sq_ring_len: usize,
    cq_ring: NonNull<u8>,
    cq_ring_len: usize,
    single_mmap: bool,
    sqes: NonNull<IoUringSqe>,
    sqes_len: usize,
    sq_entries: u32,
    sq_mask: u32,
    cq_mask: u32,
    sq_tail: *const AtomicU32,
    sq_array: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cqes: *const IoUringCqe,
    /// Pending unsubmitted SQEs queued in this batch.
    local_tail: u32,
    /// Heap-owned scratch storage for SQEs referencing timespecs, msghdrs, or iovecs.
    scratch: Box<RingScratch>,
}

// SAFETY: `KernelRing` has exclusive ownership of its `io_uring` fd, mmaps,
// and `RingScratch` and is never shared concurrently without `&mut self`.
unsafe impl Send for KernelRing {}

impl Drop for KernelRing {
    fn drop(&mut self) {
        self.unmap_and_close();
    }
}

impl KernelRing {
    fn try_new(entries: u32) -> io::Result<Self> {
        let entries = entries.clamp(8, 256).next_power_of_two();
        let mut params = IoUringParams::default();
        // SAFETY: `params` is a valid 120-byte `io_uring_params` struct.
        let fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries as libc::c_uint,
                &mut params as *mut IoUringParams,
            )
        };
        if fd < 0 {
            return Err(Error::last_os_error());
        }
        let fd = fd as RawFd;
        let sq_ring_len = params.sq_off.array as usize
            + (params.sq_entries as usize) * std::mem::size_of::<u32>();
        let cq_ring_len = params.cq_off.cqes as usize
            + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
        let single_mmap = params.features & IORING_FEAT_SINGLE_MMAP != 0;
        let map_sq_len = if single_mmap {
            sq_ring_len.max(cq_ring_len)
        } else {
            sq_ring_len
        };
        let sq_ring = match mmap_ring(fd, map_sq_len, IORING_OFF_SQ_RING) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: `fd` was just returned by `io_uring_setup`.
                unsafe { libc::close(fd) };
                return Err(e);
            }
        };
        let cq_ring = if single_mmap {
            sq_ring
        } else {
            match mmap_ring(fd, cq_ring_len, IORING_OFF_CQ_RING) {
                Ok(p) => p,
                Err(e) => {
                    // SAFETY: `sq_ring` and `fd` are valid and not yet wrapped.
                    unsafe {
                        libc::munmap(sq_ring.as_ptr().cast(), map_sq_len);
                        libc::close(fd);
                    }
                    return Err(e);
                }
            }
        };
        let sqes_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
        let sqes = match mmap_ring(fd, sqes_len, IORING_OFF_SQES) {
            Ok(p) => p.cast::<IoUringSqe>(),
            Err(e) => {
                // SAFETY: cleanup mappings and fd on error.
                unsafe {
                    if !single_mmap {
                        libc::munmap(cq_ring.as_ptr().cast(), cq_ring_len);
                    }
                    libc::munmap(sq_ring.as_ptr().cast(), map_sq_len);
                    libc::close(fd);
                }
                return Err(e);
            }
        };

        // SAFETY: Kernel-provided offsets lie inside the mapped SQ and CQ rings.
        unsafe {
            let sq_base = sq_ring.as_ptr();
            let cq_base = cq_ring.as_ptr();
            let sq_mask = *(sq_base.add(params.sq_off.ring_mask as usize).cast::<u32>());
            let cq_mask = *(cq_base.add(params.cq_off.ring_mask as usize).cast::<u32>());
            let sq_tail = sq_base.add(params.sq_off.tail as usize).cast::<AtomicU32>();
            let sq_array = sq_base.add(params.sq_off.array as usize).cast::<u32>();
            let cq_head = cq_base.add(params.cq_off.head as usize).cast::<AtomicU32>();
            let cq_tail = cq_base.add(params.cq_off.tail as usize).cast::<AtomicU32>();
            let cqes = cq_base
                .add(params.cq_off.cqes as usize)
                .cast::<IoUringCqe>();
            let local_tail = (*sq_tail).load(Ordering::Relaxed);
            Ok(Self {
                fd,
                mapped: true,
                sq_ring,
                sq_ring_len: map_sq_len,
                cq_ring,
                cq_ring_len,
                single_mmap,
                sqes,
                sqes_len,
                sq_entries: params.sq_entries,
                sq_mask,
                cq_mask,
                sq_tail,
                sq_array,
                cq_head,
                cq_tail,
                cqes,
                local_tail,
                scratch: Box::new(RingScratch::new()),
            })
        }
    }

    #[inline]
    fn push_sqe(&mut self, sqe: IoUringSqe) {
        let idx = self.local_tail & self.sq_mask;
        // SAFETY: `idx < self.sq_entries`, and we hold `&mut self`.
        unsafe {
            ptr::write(self.sqes.as_ptr().add(idx as usize), sqe);
            ptr::write(self.sq_array.add(idx as usize), idx);
        }
        self.local_tail = self.local_tail.wrapping_add(1);
    }

    fn unmap_and_close(&mut self) {
        if self.mapped {
            // SAFETY: All pointers and lengths came from successful `libc::mmap` calls.
            unsafe {
                libc::munmap(self.sqes.as_ptr().cast(), self.sqes_len);
                if !self.single_mmap {
                    libc::munmap(self.cq_ring.as_ptr().cast(), self.cq_ring_len);
                }
                libc::munmap(self.sq_ring.as_ptr().cast(), self.sq_ring_len);
            }
            self.mapped = false;
        }
        if self.fd >= 0 {
            // SAFETY: `self.fd` is an open `io_uring` descriptor owned by `self`.
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }

    fn close_fd_immediately(&mut self) {
        // Release all ring VMAs alongside `self.fd` so the kernel's `struct file`
        // refcount drops to zero immediately (triggering `io_uring_release`).
        self.unmap_and_close();
        // Because `io_ring_exit_work` can finish canceling in-flight ops asynchronously,
        // intentionally leak the scratch struct on this fatal ring-error teardown path
        // (happens at most once before permanent fallback to POSIX) to guarantee zero UAF.
        let leaked = std::mem::replace(&mut self.scratch, Box::new(RingScratch::new()));
        std::mem::forget(leaked);
    }

    fn submit_and_wait(&mut self, to_submit: u32, min_complete: u32) -> io::Result<()> {
        // SAFETY: `sq_tail` points into the live SQ ring mapping.
        unsafe {
            (*self.sq_tail).store(self.local_tail, Ordering::Release);
        }
        let mut remaining_submit = to_submit;
        loop {
            // SAFETY: `self.fd` is a valid `io_uring` fd.
            let ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.fd as libc::c_uint,
                    remaining_submit as libc::c_uint,
                    min_complete as libc::c_uint,
                    IORING_ENTER_GETEVENTS as libc::c_uint,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if ret >= 0 {
                let submitted = ret as u32;
                remaining_submit = remaining_submit.saturating_sub(submitted);
                if remaining_submit == 0 && self.cq_ready() >= min_complete {
                    return Ok(());
                }
            } else {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                self.close_fd_immediately();
                return Err(err);
            }
        }
    }

    #[inline]
    fn cq_ready(&self) -> u32 {
        // SAFETY: `cq_head` and `cq_tail` point into the live CQ ring mapping.
        unsafe {
            let head = (*self.cq_head).load(Ordering::Relaxed);
            let tail = (*self.cq_tail).load(Ordering::Acquire);
            tail.wrapping_sub(head)
        }
    }

    fn pop_cqe(&mut self) -> Option<IoUringCqe> {
        // SAFETY: `cq_head`, `cq_tail`, and `cqes` point into the live CQ ring mapping.
        unsafe {
            let head = (*self.cq_head).load(Ordering::Relaxed);
            let tail = (*self.cq_tail).load(Ordering::Acquire);
            if head == tail {
                return None;
            }
            let cqe = ptr::read(self.cqes.add((head & self.cq_mask) as usize));
            (*self.cq_head).store(head.wrapping_add(1), Ordering::Release);
            Some(cqe)
        }
    }

    fn submit_one(&mut self, sqe: IoUringSqe) -> Result<i32, RingErr> {
        self.push_sqe(sqe);
        self.submit_and_wait(1, 1).map_err(|_| RingErr::Ring)?;
        let cqe = self.pop_cqe().ok_or_else(|| {
            self.close_fd_immediately();
            RingErr::Ring
        })?;
        if cqe.res < 0 {
            Err(RingErr::Op(Error::from_raw_os_error(-cqe.res)))
        } else {
            Ok(cqe.res)
        }
    }

    fn fdatasync(&mut self, fd: RawFd) -> Result<(), RingErr> {
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_FSYNC,
            fd,
            op_flags: IORING_FSYNC_DATASYNC,
            user_data: 0,
            ..Default::default()
        })
        .map(|_| ())
    }

    fn fallocate(&mut self, fd: RawFd, mode: i32, offset: u64, len: u64) -> Result<(), RingErr> {
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_FALLOCATE,
            fd,
            off: offset,
            addr: len,
            len: mode as u32,
            ..Default::default()
        })
        .map(|_| ())
    }

    fn read_stream(&mut self, fd: RawFd, buf: &mut [u8]) -> Result<usize, RingErr> {
        let len = buf.len().min(i32::MAX as usize) as u32;
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_READ,
            fd,
            off: IORING_OFFSET_STREAM,
            addr: buf.as_mut_ptr() as u64,
            len,
            ..Default::default()
        })
        .map(|n| n as usize)
    }

    fn write_stream(&mut self, fd: RawFd, buf: &[u8]) -> Result<usize, RingErr> {
        let len = buf.len().min(i32::MAX as usize) as u32;
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_WRITE,
            fd,
            off: IORING_OFFSET_STREAM,
            addr: buf.as_ptr() as u64,
            len,
            ..Default::default()
        })
        .map(|n| n as usize)
    }

    fn recv(&mut self, fd: RawFd, buf: &mut [u8], flags: i32) -> Result<usize, RingErr> {
        let len = buf.len().min(i32::MAX as usize) as u32;
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_RECV,
            fd,
            addr: buf.as_mut_ptr() as u64,
            len,
            op_flags: flags as u32,
            ..Default::default()
        })
        .map(|n| n as usize)
    }

    fn send(&mut self, fd: RawFd, buf: &[u8], flags: i32) -> Result<usize, RingErr> {
        let len = buf.len().min(i32::MAX as usize) as u32;
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_SEND,
            fd,
            addr: buf.as_ptr() as u64,
            len,
            op_flags: flags as u32,
            ..Default::default()
        })
        .map(|n| n as usize)
    }

    fn recv_from_v4(
        &mut self,
        fd: RawFd,
        buf: &mut [u8],
    ) -> Result<(usize, SocketAddrV4), RingErr> {
        let msg_ptr = {
            let s = &mut *self.scratch;
            s.iov = libc::iovec {
                iov_base: buf.as_mut_ptr().cast(),
                iov_len: buf.len(),
            };
            // SAFETY: zero-initialized `sockaddr_in` and `msghdr` are valid C structs.
            s.addr = unsafe { std::mem::zeroed() };
            s.msg = unsafe { std::mem::zeroed() };
            s.msg.msg_name = (&mut s.addr as *mut libc::sockaddr_in).cast();
            s.msg.msg_namelen = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
            s.msg.msg_iov = &mut s.iov;
            s.msg.msg_iovlen = 1;
            (&mut s.msg as *mut libc::msghdr) as u64
        };
        let n = self.submit_one(IoUringSqe {
            opcode: IORING_OP_RECVMSG,
            fd,
            addr: msg_ptr,
            len: 1,
            op_flags: libc::MSG_DONTWAIT as u32,
            ..Default::default()
        })? as usize;
        let ip = Ipv4Addr::from(u32::from_be(self.scratch.addr.sin_addr.s_addr));
        let port = u16::from_be(self.scratch.addr.sin_port);
        Ok((n, SocketAddrV4::new(ip, port)))
    }

    fn send_to_v4(&mut self, fd: RawFd, buf: &[u8], dst: SocketAddrV4) -> Result<usize, RingErr> {
        let msg_ptr = {
            let s = &mut *self.scratch;
            s.iov = libc::iovec {
                iov_base: buf.as_ptr().cast_mut().cast(),
                iov_len: buf.len(),
            };
            s.addr = libc::sockaddr_in {
                sin_family: libc::AF_INET as libc::sa_family_t,
                sin_port: dst.port().to_be(),
                sin_addr: libc::in_addr {
                    s_addr: u32::from_ne_bytes(dst.ip().octets()),
                },
                sin_zero: [0; 8],
            };
            // SAFETY: zero-initialized `msghdr` with valid pointers to `s.addr` and `s.iov`.
            s.msg = unsafe { std::mem::zeroed() };
            s.msg.msg_name = (&mut s.addr as *mut libc::sockaddr_in).cast();
            s.msg.msg_namelen = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
            s.msg.msg_iov = &mut s.iov;
            s.msg.msg_iovlen = 1;
            (&s.msg as *const libc::msghdr) as u64
        };
        self.submit_one(IoUringSqe {
            opcode: IORING_OP_SENDMSG,
            fd,
            addr: msg_ptr,
            len: 1,
            op_flags: (libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) as u32,
            ..Default::default()
        })
        .map(|n| n as usize)
    }

    /// Non-blocking accept via `IORING_OP_ACCEPT` linked to a zero-duration
    /// `IORING_OP_LINK_TIMEOUT`, guaranteeing bounded return (`WouldBlock`)
    /// with zero TOCTOU hang even if a queued connection drops before accept.
    fn accept_nonblock(&mut self, fd: RawFd) -> Result<RawFd, RingErr> {
        self.scratch.ts = KernelTimespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let ts_ptr = (&self.scratch.ts as *const KernelTimespec) as u64;
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_ACCEPT,
            flags: IOSQE_IO_LINK,
            fd,
            op_flags: (libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC) as u32,
            user_data: 1,
            ..Default::default()
        });
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_LINK_TIMEOUT,
            fd: -1,
            addr: ts_ptr,
            len: 1,
            user_data: 2,
            ..Default::default()
        });
        self.submit_and_wait(2, 2).map_err(|_| RingErr::Ring)?;
        let mut accept_res: Option<i32> = None;
        for _ in 0..2 {
            let cqe = self.pop_cqe().ok_or_else(|| {
                self.close_fd_immediately();
                RingErr::Ring
            })?;
            if cqe.user_data == 1 {
                accept_res = Some(cqe.res);
            }
        }
        let res = accept_res.ok_or_else(|| {
            self.close_fd_immediately();
            RingErr::Ring
        })?;
        if res >= 0 {
            Ok(res)
        } else if -res == libc::ECANCELED || -res == libc::EAGAIN || -res == libc::EWOULDBLOCK {
            Err(RingErr::Op(Error::from(ErrorKind::WouldBlock)))
        } else {
            Err(RingErr::Op(Error::from_raw_os_error(-res)))
        }
    }

    /// Waits via `IORING_OP_POLL_ADD` + `IORING_OP_TIMEOUT` until at least one
    /// descriptor in `fds` is ready or `timeout` elapses, cancelling and reaping
    /// every remaining in-flight SQE before returning.
    fn wait_ready(&mut self, fds: &[(RawFd, i16)], timeout: Duration) -> Result<Vec<i16>, RingErr> {
        const CANCEL_TAG: u64 = 1 << 63;
        let max_fds = (self.sq_entries as usize).saturating_sub(1);
        let k = fds.len().min(max_fds);
        let mut revents = vec![0i16; fds.len()];
        self.scratch.ts = KernelTimespec {
            tv_sec: timeout.as_secs().min(i64::MAX as u64) as i64,
            tv_nsec: timeout.subsec_nanos() as i64,
        };
        let ts_ptr = (&self.scratch.ts as *const KernelTimespec) as u64;
        // Submit poll SQEs (user_data = 1..=k) and timeout SQE (user_data = 0).
        for (i, &(fd, events)) in fds[..k].iter().enumerate() {
            self.push_sqe(IoUringSqe {
                opcode: IORING_OP_POLL_ADD,
                fd,
                op_flags: (events as u16) as u32,
                user_data: (i + 1) as u64,
                ..Default::default()
            });
        }
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_TIMEOUT,
            fd: -1,
            off: 0,
            addr: ts_ptr,
            len: 1,
            user_data: 0,
            ..Default::default()
        });
        let total_ops = k + 1;
        self.submit_and_wait(total_ops as u32, 1)
            .map_err(|_| RingErr::Ring)?;

        let mut done = vec![false; total_ops];
        let mut in_flight = total_ops;
        while let Some(cqe) = self.pop_cqe() {
            let ud = cqe.user_data as usize;
            if ud < total_ops && !done[ud] {
                done[ud] = true;
                in_flight -= 1;
                if ud >= 1 {
                    if cqe.res > 0 {
                        revents[ud - 1] = cqe.res as i16;
                    } else if cqe.res == -libc::EBADF {
                        revents[ud - 1] = libc::POLLNVAL;
                    }
                }
            }
        }

        // Cancel every still-pending poll/timeout SQE and reap all completions so
        // `ts` stays live until the kernel is done and no stale CQEs remain.
        let mut cancels = 0u32;
        for (slot, &is_done) in done.iter().enumerate() {
            if !is_done {
                self.push_sqe(IoUringSqe {
                    opcode: IORING_OP_ASYNC_CANCEL,
                    fd: -1,
                    addr: slot as u64,
                    user_data: CANCEL_TAG | (slot as u64),
                    ..Default::default()
                });
                cancels += 1;
                in_flight += 1;
            }
        }
        while in_flight > 0 {
            if cancels > 0 {
                self.submit_and_wait(cancels, 1)
                    .map_err(|_| RingErr::Ring)?;
                cancels = 0;
            } else if self.cq_ready() == 0 {
                self.submit_and_wait(0, 1).map_err(|_| RingErr::Ring)?;
            }
            while let Some(cqe) = self.pop_cqe() {
                if cqe.user_data & CANCEL_TAG != 0 {
                    in_flight = in_flight.saturating_sub(1);
                } else {
                    let ud = cqe.user_data as usize;
                    if ud < total_ops && !done[ud] {
                        done[ud] = true;
                        in_flight = in_flight.saturating_sub(1);
                        if ud >= 1 {
                            if cqe.res > 0 {
                                revents[ud - 1] = cqe.res as i16;
                            } else if cqe.res == -libc::EBADF {
                                revents[ud - 1] = libc::POLLNVAL;
                            }
                        }
                    }
                }
            }
        }
        Ok(revents)
    }

    /// Submits a batch of read or write segments directly via `io_uring`,
    /// coalescing contiguous file-offset runs into vectored `IORING_OP_READV` /
    /// `IORING_OP_WRITEV` SQEs and retrying any short transfers until complete.
    ///
    /// # Safety
    /// Every segment's `[ptr .. ptr + len)` must remain valid for the duration
    /// of this call (writable for reads, readable for writes).
    unsafe fn rw_batch(
        &mut self,
        fd: RawFd,
        segments: &[IoSegment],
        write: bool,
    ) -> Result<(), RingErr> {
        struct Run {
            file_offset: u64,
            iov_start: usize,
            iov_count: usize,
            rem_bytes: usize,
        }
        self.scratch.iovs.clear();
        self.scratch.iovs.reserve(segments.len());
        let mut runs: Vec<Run> = Vec::with_capacity(segments.len().min(32));
        for &seg in segments {
            if seg.len == 0 {
                continue;
            }
            let iov = libc::iovec {
                iov_base: seg.ptr.cast(),
                iov_len: seg.len,
            };
            let can_merge = runs.last().is_some_and(|r| {
                r.iov_count < 1024
                    && r.rem_bytes.saturating_add(seg.len) <= i32::MAX as usize
                    && r.file_offset.checked_add(r.rem_bytes as u64) == Some(seg.file_offset)
            });
            if can_merge {
                let last = runs.last_mut().unwrap();
                self.scratch.iovs.push(iov);
                last.iov_count += 1;
                last.rem_bytes += seg.len;
            } else {
                let iov_start = self.scratch.iovs.len();
                self.scratch.iovs.push(iov);
                runs.push(Run {
                    file_offset: seg.file_offset,
                    iov_start,
                    iov_count: 1,
                    rem_bytes: seg.len,
                });
            }
        }
        if runs.is_empty() {
            return Ok(());
        }

        let op_single = if write {
            IORING_OP_WRITE
        } else {
            IORING_OP_READ
        };
        let op_vec = if write {
            IORING_OP_WRITEV
        } else {
            IORING_OP_READV
        };
        let chunk_cap = self.sq_entries as usize;
        let mut pending: Vec<Run> = Vec::with_capacity(runs.len().min(chunk_cap));
        let mut run_iter = runs.into_iter();
        loop {
            pending.clear();
            for r in run_iter.by_ref().take(chunk_cap) {
                pending.push(r);
            }
            if pending.is_empty() {
                break;
            }
            while !pending.is_empty() {
                let mut submitted = 0u32;
                for (i, r) in pending.iter().enumerate() {
                    if r.iov_count == 1 {
                        let iov = &self.scratch.iovs[r.iov_start];
                        let req_len = iov.iov_len.min(i32::MAX as usize) as u32;
                        let sqe = IoUringSqe {
                            opcode: op_single,
                            fd,
                            off: r.file_offset,
                            addr: iov.iov_base as u64,
                            len: req_len,
                            user_data: i as u64,
                            ..Default::default()
                        };
                        self.push_sqe(sqe);
                    } else {
                        let iov_ptr =
                            (&self.scratch.iovs[r.iov_start] as *const libc::iovec) as u64;
                        let sqe = IoUringSqe {
                            opcode: op_vec,
                            fd,
                            off: r.file_offset,
                            addr: iov_ptr,
                            len: r.iov_count as u32,
                            user_data: i as u64,
                            ..Default::default()
                        };
                        self.push_sqe(sqe);
                    }
                    submitted += 1;
                }
                self.submit_and_wait(submitted, submitted)
                    .map_err(|_| RingErr::Ring)?;
                let mut first_err: Option<Error> = None;
                let mut done_flags = vec![false; pending.len()];
                for _ in 0..submitted {
                    let cqe = self.pop_cqe().ok_or_else(|| {
                        self.close_fd_immediately();
                        RingErr::Ring
                    })?;
                    let idx = cqe.user_data as usize;
                    if idx >= pending.len() {
                        self.close_fd_immediately();
                        return Err(RingErr::Ring);
                    }
                    if cqe.res < 0 {
                        let err = Error::from_raw_os_error(-cqe.res);
                        if err.kind() != ErrorKind::Interrupted {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                            done_flags[idx] = true;
                        }
                    } else if cqe.res == 0 {
                        if first_err.is_none() {
                            first_err = Some(Error::new(
                                if write {
                                    ErrorKind::WriteZero
                                } else {
                                    ErrorKind::UnexpectedEof
                                },
                                "short io_uring transfer",
                            ));
                        }
                        done_flags[idx] = true;
                    } else {
                        let mut adv = cqe.res as usize;
                        let r = &mut pending[idx];
                        if adv >= r.rem_bytes {
                            done_flags[idx] = true;
                        } else {
                            r.rem_bytes -= adv;
                            r.file_offset += adv as u64;
                            while adv > 0 && r.iov_count > 0 {
                                let iov = &mut self.scratch.iovs[r.iov_start];
                                if adv >= iov.iov_len {
                                    adv -= iov.iov_len;
                                    r.iov_start += 1;
                                    r.iov_count -= 1;
                                } else {
                                    // SAFETY: `adv < iov.iov_len`, staying inside caller's buffer.
                                    iov.iov_base =
                                        unsafe { iov.iov_base.cast::<u8>().add(adv) }.cast();
                                    iov.iov_len -= adv;
                                    adv = 0;
                                }
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(RingErr::Op(err));
                }
                let mut keep = 0usize;
                for (i, &done) in done_flags.iter().enumerate() {
                    if !done {
                        pending.swap(keep, i);
                        keep += 1;
                    }
                }
                pending.truncate(keep);
            }
        }
        Ok(())
    }
}

fn mmap_ring(fd: RawFd, len: usize, offset: libc::off_t) -> io::Result<NonNull<u8>> {
    // SAFETY: `fd` is an open `io_uring` fd and `offset` is a kernel-defined ring offset.
    let ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_POPULATE,
            fd,
            offset,
        )
    };
    if ptr == libc::MAP_FAILED {
        Err(Error::last_os_error())
    } else {
        NonNull::new(ptr.cast()).ok_or_else(|| Error::other("io_uring mmap returned null"))
    }
}

enum RingErr {
    /// Per-operation error from `cqe.res < 0` (ring remains healthy).
    Op(Error),
    /// Ring-level `io_uring_enter` / protocol error (tear down ring and fall back).
    Ring,
}

/// High-throughput Linux I/O ring backed by `io_uring` (block, file, console,
/// and network I/O) with automatic POSIX fallback only on seccomp-restricted hosts.
pub struct IoRing {
    kernel: Option<KernelRing>,
}

impl IoRing {
    /// Creates an `IoRing` with `entries` SQE slots, falling back cleanly if
    /// `io_uring_setup` is denied by the host kernel or container policy.
    pub fn new(entries: u32) -> Self {
        Self {
            kernel: KernelRing::try_new(entries).ok(),
        }
    }

    #[cfg(test)]
    pub fn fallback_only() -> Self {
        Self { kernel: None }
    }

    #[allow(dead_code)]
    pub fn is_uring(&self) -> bool {
        self.kernel.is_some()
    }

    pub fn fdatasync(&mut self, fd: RawFd) -> io::Result<()> {
        if let Some(ring) = &mut self.kernel {
            match ring.fdatasync(fd) {
                Ok(()) => return Ok(()),
                Err(RingErr::Op(e)) => return Err(e),
                Err(RingErr::Ring) => self.kernel = None,
            }
        }
        // SAFETY: `fd` is a valid open file descriptor.
        if unsafe { libc::fdatasync(fd) } < 0 {
            Err(Error::last_os_error())
        } else {
            Ok(())
        }
    }

    /// Preallocates disk extents via `IORING_OP_FALLOCATE` (with `fallocate(2)` fallback).
    pub fn fallocate(&mut self, fd: RawFd, mode: i32, offset: u64, len: u64) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        if let Some(ring) = &mut self.kernel {
            match ring.fallocate(fd, mode, offset, len) {
                Ok(()) => return Ok(()),
                Err(RingErr::Op(e)) => return Err(e),
                Err(RingErr::Ring) => self.kernel = None,
            }
        }
        let off = libc::off_t::try_from(offset)
            .map_err(|_| Error::new(ErrorKind::InvalidInput, "fallocate offset overflow"))?;
        let flen = libc::off_t::try_from(len)
            .map_err(|_| Error::new(ErrorKind::InvalidInput, "fallocate len overflow"))?;
        // SAFETY: `fd` is a valid open file descriptor.
        if unsafe { libc::fallocate(fd, mode, off, flen) } < 0 {
            Err(Error::last_os_error())
        } else {
            Ok(())
        }
    }

    /// Reads from a stream/character/pipe/TAP fd using `IORING_OP_READ` (`off = -1`).
    pub fn read_stream(&mut self, fd: RawFd, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.read_stream(fd, buf) {
                    Ok(n) => return Ok(n),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            // SAFETY: `buf` is valid writable memory of `buf.len()` bytes.
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(n as usize);
        }
    }

    /// Writes to a stream/character/pipe/TAP fd using `IORING_OP_WRITE` (`off = -1`).
    pub fn write_stream(&mut self, fd: RawFd, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.write_stream(fd, buf) {
                    Ok(n) => return Ok(n),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            // SAFETY: `buf` is valid readable memory of `buf.len()` bytes.
            let n = unsafe { libc::write(fd, buf.as_ptr().cast(), buf.len()) };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(n as usize);
        }
    }

    /// Non-blocking socket receive via `IORING_OP_RECV` (`MSG_DONTWAIT`).
    pub fn recv_nonblock(&mut self, fd: RawFd, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.recv(fd, buf, libc::MSG_DONTWAIT) {
                    Ok(n) => return Ok(n),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            // SAFETY: `buf` is valid writable memory.
            let n =
                unsafe { libc::recv(fd, buf.as_mut_ptr().cast(), buf.len(), libc::MSG_DONTWAIT) };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(n as usize);
        }
    }

    /// Non-blocking socket send via `IORING_OP_SEND` (`MSG_DONTWAIT | MSG_NOSIGNAL`).
    pub fn send_nonblock(&mut self, fd: RawFd, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let flags = libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL;
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.send(fd, buf, flags) {
                    Ok(n) => return Ok(n),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            // SAFETY: `buf` is valid readable memory.
            let n = unsafe { libc::send(fd, buf.as_ptr().cast(), buf.len(), flags) };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(n as usize);
        }
    }

    /// Non-blocking IPv4 UDP receive via `IORING_OP_RECVMSG` (`MSG_DONTWAIT`).
    pub fn recv_from_v4(&mut self, fd: RawFd, buf: &mut [u8]) -> io::Result<(usize, SocketAddrV4)> {
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.recv_from_v4(fd, buf) {
                    Ok(r) => return Ok(r),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            // SAFETY: valid `sockaddr_in` and writable `buf`.
            let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            let mut addr_len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
            let n = unsafe {
                libc::recvfrom(
                    fd,
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                    libc::MSG_DONTWAIT,
                    (&mut addr as *mut libc::sockaddr_in).cast(),
                    &mut addr_len,
                )
            };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            let ip = Ipv4Addr::from(u32::from_be(addr.sin_addr.s_addr));
            let port = u16::from_be(addr.sin_port);
            return Ok((n as usize, SocketAddrV4::new(ip, port)));
        }
    }

    /// Non-blocking IPv4 UDP send via `IORING_OP_SENDMSG` (`MSG_DONTWAIT | MSG_NOSIGNAL`).
    pub fn send_to_v4(&mut self, fd: RawFd, buf: &[u8], dst: SocketAddrV4) -> io::Result<usize> {
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.send_to_v4(fd, buf, dst) {
                    Ok(n) => return Ok(n),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            let addr = libc::sockaddr_in {
                sin_family: libc::AF_INET as libc::sa_family_t,
                sin_port: dst.port().to_be(),
                sin_addr: libc::in_addr {
                    s_addr: u32::from_ne_bytes(dst.ip().octets()),
                },
                sin_zero: [0; 8],
            };
            // SAFETY: valid `sockaddr_in` and readable `buf`.
            let n = unsafe {
                libc::sendto(
                    fd,
                    buf.as_ptr().cast(),
                    buf.len(),
                    libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                    (&addr as *const libc::sockaddr_in).cast(),
                    std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                )
            };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(n as usize);
        }
    }

    /// Non-blocking accept via `IORING_OP_ACCEPT` + linked zero-timeout
    /// `IORING_OP_LINK_TIMEOUT` (never blocks even on a dropped/reset client).
    pub fn accept_nonblock(&mut self, fd: RawFd) -> io::Result<RawFd> {
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring.accept_nonblock(fd) {
                    Ok(client) => return Ok(client),
                    Err(RingErr::Op(e)) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            // SAFETY: `fd` is a valid listening socket.
            let client = unsafe {
                libc::accept4(
                    fd,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                )
            };
            if client < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(client);
        }
    }

    /// Waits via `IORING_OP_POLL_ADD` + `IORING_OP_TIMEOUT` until any fd in `fds`
    /// has a matching event or `timeout` expires. Returns revents for each fd.
    pub fn wait_ready(&mut self, fds: &[(RawFd, i16)], timeout: Duration) -> io::Result<Vec<i16>> {
        if let Some(ring) = &mut self.kernel
            && fds.len() < ring.sq_entries as usize
        {
            match ring.wait_ready(fds, timeout) {
                Ok(rev) => return Ok(rev),
                Err(RingErr::Op(e)) => return Err(e),
                Err(RingErr::Ring) => self.kernel = None,
            }
        }
        let mut pfds: Vec<libc::pollfd> = fds
            .iter()
            .map(|&(fd, events)| libc::pollfd {
                fd,
                events,
                revents: 0,
            })
            .collect();
        let mut ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
        if ms == 0 && !timeout.is_zero() {
            ms = 1;
        }
        loop {
            // SAFETY: `pfds` is a valid slice of `pollfd` structs.
            let ret = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, ms) };
            if ret < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            return Ok(pfds.into_iter().map(|p| p.revents).collect());
        }
    }

    pub fn read_exact_at(&mut self, fd: RawFd, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let seg = [IoSegment {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
            file_offset: offset,
        }];
        // SAFETY: `buf` is valid and exclusively borrowed for this call.
        unsafe { self.rw_batch(fd, &seg, false) }
    }

    pub fn write_all_at(&mut self, fd: RawFd, offset: u64, buf: &[u8]) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let seg = [IoSegment {
            ptr: buf.as_ptr().cast_mut(),
            len: buf.len(),
            file_offset: offset,
        }];
        // SAFETY: `buf` is valid for reads (`write = true` reads from `ptr`).
        unsafe { self.rw_batch(fd, &seg, true) }
    }

    /// Submits a scatter-gather read (`write = false`) or write (`write = true`)
    /// batch against `fd`.
    ///
    /// # Safety
    /// Every segment's `[ptr .. ptr + len)` must remain valid for the duration
    /// of the call.
    pub unsafe fn rw_batch(
        &mut self,
        fd: RawFd,
        segments: &[IoSegment],
        write: bool,
    ) -> io::Result<()> {
        // Validate every file offset range upfront so `u64::MAX` (`IORING_OFFSET_STREAM`)
        // or wrapping offsets fail consistently on both `io_uring` and POSIX fallback.
        for &seg in segments {
            if seg.len == 0 {
                continue;
            }
            if seg
                .file_offset
                .checked_add(seg.len as u64)
                .and_then(|end| libc::off_t::try_from(end).ok())
                .is_none()
            {
                return Err(Error::new(ErrorKind::InvalidInput, "file offset overflow"));
            }
        }
        if let Some(ring) = &mut self.kernel {
            // SAFETY: forwarded from caller.
            match unsafe { ring.rw_batch(fd, segments, write) } {
                Ok(()) => return Ok(()),
                Err(RingErr::Op(e)) => return Err(e),
                Err(RingErr::Ring) => self.kernel = None,
            }
        }
        for &seg in segments {
            let mut done = 0usize;
            while done < seg.len {
                let pos = seg
                    .file_offset
                    .checked_add(done as u64)
                    .and_then(|p| libc::off_t::try_from(p).ok())
                    .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "file offset overflow"))?;
                // SAFETY: `[seg.ptr + done .. seg.ptr + seg.len)` is valid per caller contract.
                let n = unsafe {
                    if write {
                        libc::pwrite(fd, seg.ptr.add(done).cast(), seg.len - done, pos)
                    } else {
                        libc::pread(fd, seg.ptr.add(done).cast(), seg.len - done, pos)
                    }
                };
                if n < 0 {
                    let err = Error::last_os_error();
                    if err.kind() == ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err);
                }
                if n == 0 {
                    return Err(Error::new(
                        if write {
                            ErrorKind::WriteZero
                        } else {
                            ErrorKind::UnexpectedEof
                        },
                        "short POSIX transfer",
                    ));
                }
                done += n as usize;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    fn temp_file() -> std::fs::File {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("armemu-uring-{}-{id}", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        file
    }

    fn exercise_ring(mut ring: IoRing) {
        let file = temp_file();
        let fd = file.as_raw_fd();

        // Preallocate extent via `IORING_OP_FALLOCATE` (`FALLOC_FL_KEEP_SIZE = 1`).
        let _ = ring.fallocate(fd, libc::FALLOC_FL_KEEP_SIZE, 0, 4096 * 12);

        // Single write + fsync + read back.
        let payload = [0x5au8; 8192];
        ring.write_all_at(fd, 0, &payload).unwrap();
        ring.fdatasync(fd).unwrap();
        let mut back = [0u8; 8192];
        ring.read_exact_at(fd, 0, &mut back).unwrap();
        assert_eq!(back, payload);

        // Multi-segment batched write + batched scatter-gather read exceeding ring size.
        let mut src = vec![0u8; 4096 * 12];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 31) ^ (i >> 8)) as u8;
        }
        let w_segs: Vec<IoSegment> = (0..12)
            .map(|i| IoSegment {
                // SAFETY: pointer lies inside `src`.
                ptr: unsafe { src.as_mut_ptr().add(i * 4096) },
                len: 4096,
                file_offset: (i as u64) * 4096,
            })
            .collect();
        // SAFETY: `w_segs` all point into `src`.
        unsafe { ring.rw_batch(fd, &w_segs, true).unwrap() };

        let mut dst = vec![0u8; 4096 * 12];
        let r_segs: Vec<IoSegment> = (0..12)
            .map(|i| IoSegment {
                // SAFETY: pointer lies inside `dst`.
                ptr: unsafe { dst.as_mut_ptr().add(i * 4096) },
                len: 4096,
                file_offset: (i as u64) * 4096,
            })
            .collect();
        // SAFETY: `r_segs` all point into `dst`.
        unsafe { ring.rw_batch(fd, &r_segs, false).unwrap() };
        assert_eq!(dst, src);

        // Reading past EOF must fail cleanly with UnexpectedEof.
        let mut eof = [0u8; 64];
        let err = ring.read_exact_at(fd, 4096 * 12, &mut eof).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }

    #[test]
    fn io_uring_and_fallback_round_trip() {
        exercise_ring(IoRing::new(8));
        exercise_ring(IoRing::fallback_only());
    }

    fn exercise_net_and_stream(mut ring: IoRing) {
        use std::net::{TcpListener, TcpStream, UdpSocket};
        use std::os::fd::FromRawFd;

        // 1. Stream pipe read/write + wait_ready.
        let mut fds = [0i32; 2];
        // SAFETY: `fds` is a valid 2-element array for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let (rfd, wfd) = (fds[0], fds[1]);
        assert_eq!(ring.write_stream(wfd, b"hello").unwrap(), 5);
        let rev = ring
            .wait_ready(&[(rfd, libc::POLLIN)], Duration::from_millis(50))
            .unwrap();
        assert_ne!(rev[0] & libc::POLLIN, 0);
        let mut pbuf = [0u8; 16];
        assert_eq!(ring.read_stream(rfd, &mut pbuf).unwrap(), 5);
        assert_eq!(&pbuf[..5], b"hello");
        // Empty pipe with short timeout must return 0 revents cleanly (no hang/stale CQE).
        let rev_empty = ring
            .wait_ready(&[(rfd, libc::POLLIN)], Duration::from_millis(2))
            .unwrap();
        assert_eq!(rev_empty[0], 0);
        // SAFETY: closing our test pipe descriptors.
        unsafe {
            libc::close(rfd);
            libc::close(wfd);
        }

        // 2. TCP accept_nonblock + send_nonblock + recv_nonblock (including EAGAIN).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        assert_eq!(
            ring.accept_nonblock(listener.as_raw_fd())
                .unwrap_err()
                .kind(),
            ErrorKind::WouldBlock
        );
        let client = TcpStream::connect(addr).unwrap();
        client.set_nonblocking(true).unwrap();
        // Wait for listener readiness then accept via io_uring.
        let rev = ring
            .wait_ready(
                &[(listener.as_raw_fd(), libc::POLLIN)],
                Duration::from_millis(500),
            )
            .unwrap();
        assert_ne!(rev[0] & libc::POLLIN, 0);
        let srv_fd = ring.accept_nonblock(listener.as_raw_fd()).unwrap();
        // SAFETY: `srv_fd` is a valid newly accepted socket fd.
        let srv = unsafe { TcpStream::from_raw_fd(srv_fd) };
        let mut rbuf = [0u8; 32];
        assert_eq!(
            ring.recv_nonblock(srv.as_raw_fd(), &mut rbuf)
                .unwrap_err()
                .kind(),
            ErrorKind::WouldBlock
        );
        assert_eq!(
            ring.send_nonblock(client.as_raw_fd(), b"uring-tcp")
                .unwrap(),
            9
        );
        let rev = ring
            .wait_ready(
                &[(srv.as_raw_fd(), libc::POLLIN)],
                Duration::from_millis(500),
            )
            .unwrap();
        assert_ne!(rev[0] & libc::POLLIN, 0);
        assert_eq!(ring.recv_nonblock(srv.as_raw_fd(), &mut rbuf).unwrap(), 9);
        assert_eq!(&rbuf[..9], b"uring-tcp");

        // 3. UDP send_to_v4 + recv_from_v4 (including EAGAIN).
        let u1 = UdpSocket::bind("127.0.0.1:0").unwrap();
        let u2 = UdpSocket::bind("127.0.0.1:0").unwrap();
        u1.set_nonblocking(true).unwrap();
        u2.set_nonblocking(true).unwrap();
        assert_eq!(
            ring.recv_from_v4(u2.as_raw_fd(), &mut rbuf)
                .unwrap_err()
                .kind(),
            ErrorKind::WouldBlock
        );
        let std::net::SocketAddr::V4(u2_addr) = u2.local_addr().unwrap() else {
            unreachable!();
        };
        assert_eq!(
            ring.send_to_v4(u1.as_raw_fd(), b"uring-udp", u2_addr)
                .unwrap(),
            9
        );
        let rev = ring
            .wait_ready(
                &[(u2.as_raw_fd(), libc::POLLIN)],
                Duration::from_millis(500),
            )
            .unwrap();
        assert_ne!(rev[0] & libc::POLLIN, 0);
        let (n, peer) = ring.recv_from_v4(u2.as_raw_fd(), &mut rbuf).unwrap();
        assert_eq!(&rbuf[..n], b"uring-udp");
        assert_eq!(peer.ip(), &Ipv4Addr::LOCALHOST);
    }

    #[test]
    fn io_uring_and_fallback_net_and_stream() {
        let ring = IoRing::new(32);
        exercise_net_and_stream(ring);
        exercise_net_and_stream(IoRing::fallback_only());
    }

    #[test]
    fn io_uring_and_fallback_reject_overflow_offset_and_report_pollnval() {
        let path = std::env::temp_dir().join(format!("armemu-uring-parity-{}", std::process::id()));
        let file = std::fs::File::options()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        // Use a high non-negative invalid fd (`poll(2)` ignores negative fds, while a
        // high unallocated fd cannot be raced/reused by parallel test threads and
        // produces POLLNVAL on POSIX poll and -EBADF -> POLLNVAL on io_uring).
        let bad_fd: RawFd = 999_999;
        let mut buf = [0u8; 16];
        for mut ring in [IoRing::new(8), IoRing::fallback_only()] {
            assert_eq!(
                ring.read_exact_at(file.as_raw_fd(), u64::MAX, &mut buf)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
            let rev = ring
                .wait_ready(&[(bad_fd, libc::POLLIN)], Duration::from_millis(5))
                .unwrap();
            assert_ne!(rev[0] & libc::POLLNVAL, 0);
        }
    }
}
