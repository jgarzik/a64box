//! Pure-Rust Linux `io_uring` ring for block, file, console, and network I/O.
//!
//! Talks directly to the Linux x86-64 `io_uring_setup` (425) and
//! `io_uring_enter` (426) syscalls with zero C/liburing dependencies.
//! Falls back transparently to POSIX syscalls only if the host environment
//! blocks `io_uring_setup` (for example under seccomp in restricted containers).

use std::io::{self, Error, ErrorKind};
use std::net::{Ipv4Addr, SocketAddrV4};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

const MAX_SQ_ENTRIES: usize = 256;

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

#[derive(Clone, Copy)]
struct BatchRun {
    file_offset: u64,
    iov_start: usize,
    iov_count: usize,
    rem_bytes: usize,
}

/// Heap-owned scratch descriptors referenced by in-flight `io_uring` SQEs so
/// kernel pointers never alias method stack frames.
struct RingScratch {
    ts: KernelTimespec,
    addr: libc::sockaddr_in,
    iov: libc::iovec,
    msg: libc::msghdr,
    iovs: Vec<libc::iovec>,
    runs: Vec<BatchRun>,
    pending: Vec<BatchRun>,
}

impl RingScratch {
    fn new() -> Self {
        // SAFETY: zero-initialized C POD structs (`KernelTimespec`, `sockaddr_in`,
        // `iovec`, `msghdr`) are valid.
        unsafe {
            Self {
                ts: KernelTimespec::default(),
                addr: std::mem::zeroed(),
                iov: std::mem::zeroed(),
                msg: std::mem::zeroed(),
                iovs: Vec::new(),
                runs: Vec::new(),
                pending: Vec::new(),
            }
        }
    }
}

/// RAII wrapper around an `io_uring` ring `mmap`.
struct MmapRegion {
    ptr: NonNull<u8>,
    len: usize,
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` came from a successful `libc::mmap` call.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

struct KernelRing {
    // Drop order: unmap all ring VMAs before closing the `io_uring` fd so the
    // kernel's `struct file` refcount hits zero immediately on teardown.
    sqes_map: Option<MmapRegion>,
    cq_ring_map: Option<MmapRegion>,
    sq_ring_map: Option<MmapRegion>,
    fd: Option<OwnedFd>,
    sqes: NonNull<IoUringSqe>,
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

impl KernelRing {
    fn try_new(entries: u32) -> io::Result<Self> {
        let entries = entries.clamp(8, MAX_SQ_ENTRIES as u32).next_power_of_two();
        let mut params = IoUringParams::default();
        // SAFETY: `params` is a valid 120-byte `io_uring_params` struct.
        let raw_fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries as libc::c_uint,
                &mut params as *mut IoUringParams,
            )
        };
        if raw_fd < 0 {
            return Err(Error::last_os_error());
        }
        // SAFETY: `raw_fd` is a newly created `io_uring` descriptor owned by us.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd as RawFd) };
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
        let sq_ring_map = mmap_ring(fd.as_raw_fd(), map_sq_len, IORING_OFF_SQ_RING)?;
        let cq_ring_map = if single_mmap {
            None
        } else {
            Some(mmap_ring(fd.as_raw_fd(), cq_ring_len, IORING_OFF_CQ_RING)?)
        };
        let sqes_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
        let sqes_map = mmap_ring(fd.as_raw_fd(), sqes_len, IORING_OFF_SQES)?;

        let sq_base = sq_ring_map.ptr.as_ptr();
        let cq_base = cq_ring_map
            .as_ref()
            .map_or(sq_base, |region| region.ptr.as_ptr());
        let sqes = sqes_map.ptr.cast::<IoUringSqe>();

        // SAFETY: Kernel-provided offsets lie inside the mapped SQ and CQ rings.
        unsafe {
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
                sqes_map: Some(sqes_map),
                cq_ring_map,
                sq_ring_map: Some(sq_ring_map),
                fd: Some(fd),
                sqes,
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

    fn close_fd_immediately(&mut self) {
        // Release all ring VMAs alongside `self.fd` so the kernel's `struct file`
        // refcount drops to zero immediately (triggering `io_uring_release`).
        self.sqes_map = None;
        self.cq_ring_map = None;
        self.sq_ring_map = None;
        self.fd = None;
        // Because `io_ring_exit_work` can finish canceling in-flight ops asynchronously,
        // intentionally leak the scratch struct on this fatal ring-error teardown path
        // (happens at most once before permanent fallback to POSIX) to guarantee zero UAF.
        let leaked = std::mem::replace(&mut self.scratch, Box::new(RingScratch::new()));
        std::mem::forget(leaked);
    }

    fn submit_and_wait(&mut self, to_submit: u32, min_complete: u32) -> io::Result<()> {
        let ring_fd = self
            .fd
            .as_ref()
            .ok_or_else(|| Error::other("io_uring closed"))?
            .as_raw_fd();
        // SAFETY: `sq_tail` points into the live SQ ring mapping.
        unsafe {
            (*self.sq_tail).store(self.local_tail, Ordering::Release);
        }
        let mut remaining_submit = to_submit;
        loop {
            // SAFETY: `ring_fd` is a valid `io_uring` fd.
            let ret = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    ring_fd as libc::c_uint,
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
        Ok((n, sockaddr_v4_to_addr(&self.scratch.addr)))
    }

    fn send_to_v4(&mut self, fd: RawFd, buf: &[u8], dst: SocketAddrV4) -> Result<usize, RingErr> {
        let msg_ptr = {
            let s = &mut *self.scratch;
            s.iov = libc::iovec {
                iov_base: buf.as_ptr().cast_mut().cast(),
                iov_len: buf.len(),
            };
            s.addr = addr_to_sockaddr_v4(dst);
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
    fn accept_nonblock(&mut self, fd: RawFd) -> Result<OwnedFd, RingErr> {
        self.scratch.ts = KernelTimespec::default();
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
            // SAFETY: `res` is a newly accepted socket fd from `IORING_OP_ACCEPT`.
            Ok(unsafe { OwnedFd::from_raw_fd(res) })
        } else if -res == libc::ECANCELED || -res == libc::EAGAIN || -res == libc::EWOULDBLOCK {
            Err(RingErr::Op(Error::from(ErrorKind::WouldBlock)))
        } else {
            Err(RingErr::Op(Error::from_raw_os_error(-res)))
        }
    }

    /// Waits via `IORING_OP_POLL_ADD` + `IORING_OP_TIMEOUT` until at least one
    /// descriptor in `fds` is ready or `timeout` elapses, cancelling and reaping
    /// every remaining in-flight SQE before returning.
    fn wait_ready_into(
        &mut self,
        fds: &[(RawFd, i16)],
        revents_out: &mut [i16],
        timeout: Duration,
    ) -> Result<(), RingErr> {
        const CANCEL_TAG: u64 = 1 << 63;
        let max_fds = (self.sq_entries as usize).saturating_sub(1);
        let k = fds.len().min(max_fds);
        revents_out.fill(0);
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

        let mut done = [false; MAX_SQ_ENTRIES + 1];
        let mut in_flight = total_ops;
        while let Some(cqe) = self.pop_cqe() {
            record_poll_cqe(
                cqe,
                total_ops,
                &mut done[..total_ops],
                &mut in_flight,
                revents_out,
            );
        }

        // Cancel every still-pending poll/timeout SQE and reap all completions so
        // `ts` stays live until the kernel is done and no stale CQEs remain.
        let mut cancels = 0u32;
        for (slot, &is_done) in done[..total_ops].iter().enumerate() {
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
                    record_poll_cqe(
                        cqe,
                        total_ops,
                        &mut done[..total_ops],
                        &mut in_flight,
                        revents_out,
                    );
                }
            }
        }
        Ok(())
    }

    fn submit_pending_runs(&mut self, fd: RawFd, write: bool) -> u32 {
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
        let count = self.scratch.pending.len();
        for i in 0..count {
            let r = self.scratch.pending[i];
            let sqe = if r.iov_count == 1 {
                let iov = self.scratch.iovs[r.iov_start];
                IoUringSqe {
                    opcode: op_single,
                    fd,
                    off: r.file_offset,
                    addr: iov.iov_base as u64,
                    len: iov.iov_len.min(i32::MAX as usize) as u32,
                    user_data: i as u64,
                    ..Default::default()
                }
            } else {
                let iov_ptr = (&self.scratch.iovs[r.iov_start] as *const libc::iovec) as u64;
                IoUringSqe {
                    opcode: op_vec,
                    fd,
                    off: r.file_offset,
                    addr: iov_ptr,
                    len: r.iov_count as u32,
                    user_data: i as u64,
                    ..Default::default()
                }
            };
            self.push_sqe(sqe);
        }
        count as u32
    }

    /// Reaps `submitted` completions for `self.scratch.pending`, advancing any
    /// short transfers in place. Returns `true` when every pending run finished.
    ///
    /// # Safety
    /// Every `iov` in `self.scratch.iovs` must point to a valid caller buffer.
    unsafe fn reap_pending_runs(
        &mut self,
        submitted: u32,
        write: bool,
        done_flags: &mut [bool],
    ) -> Result<bool, RingErr> {
        let pending_len = self.scratch.pending.len();
        done_flags[..pending_len].fill(false);
        let mut first_err: Option<Error> = None;
        let mut completed = 0usize;

        for _ in 0..submitted {
            let cqe = self.pop_cqe().ok_or_else(|| {
                self.close_fd_immediately();
                RingErr::Ring
            })?;
            let idx = cqe.user_data as usize;
            if idx >= pending_len {
                self.close_fd_immediately();
                return Err(RingErr::Ring);
            }
            if cqe.res < 0 {
                let err = Error::from_raw_os_error(-cqe.res);
                if err.kind() != ErrorKind::Interrupted {
                    first_err.get_or_insert(err);
                    if !done_flags[idx] {
                        done_flags[idx] = true;
                        completed += 1;
                    }
                }
            } else if cqe.res == 0 {
                first_err
                    .get_or_insert_with(|| short_transfer_error(write, "short io_uring transfer"));
                if !done_flags[idx] {
                    done_flags[idx] = true;
                    completed += 1;
                }
            } else {
                let mut adv = cqe.res as usize;
                let r = &mut self.scratch.pending[idx];
                if adv >= r.rem_bytes {
                    if !done_flags[idx] {
                        done_flags[idx] = true;
                        completed += 1;
                    }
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
                            iov.iov_base = unsafe { iov.iov_base.cast::<u8>().add(adv) }.cast();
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
        Ok(completed == pending_len)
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
        let scratch = &mut *self.scratch;
        coalesce_runs(segments, &mut scratch.iovs, &mut scratch.runs);
        if scratch.runs.is_empty() {
            return Ok(());
        }

        let chunk_cap = self.sq_entries as usize;
        let total_runs = self.scratch.runs.len();
        let mut cursor = 0usize;
        let mut done_flags = [false; MAX_SQ_ENTRIES];

        while cursor < total_runs {
            let end = (cursor + chunk_cap).min(total_runs);
            let scratch = &mut *self.scratch;
            scratch.pending.clear();
            scratch
                .pending
                .extend_from_slice(&scratch.runs[cursor..end]);
            cursor = end;

            while !self.scratch.pending.is_empty() {
                let submitted = self.submit_pending_runs(fd, write);
                self.submit_and_wait(submitted, submitted)
                    .map_err(|_| RingErr::Ring)?;
                // SAFETY: caller guarantees every segment buffer stays valid.
                let all_done =
                    unsafe { self.reap_pending_runs(submitted, write, &mut done_flags) }?;
                if all_done {
                    self.scratch.pending.clear();
                    break;
                }
                let pending = &mut self.scratch.pending;
                let mut keep = 0usize;
                for (i, &done) in done_flags[..pending.len()].iter().enumerate() {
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

fn coalesce_runs(segments: &[IoSegment], iovs: &mut Vec<libc::iovec>, runs: &mut Vec<BatchRun>) {
    iovs.clear();
    iovs.reserve(segments.len());
    runs.clear();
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
            iovs.push(iov);
            last.iov_count += 1;
            last.rem_bytes += seg.len;
        } else {
            let iov_start = iovs.len();
            iovs.push(iov);
            runs.push(BatchRun {
                file_offset: seg.file_offset,
                iov_start,
                iov_count: 1,
                rem_bytes: seg.len,
            });
        }
    }
}

fn record_poll_cqe(
    cqe: IoUringCqe,
    total_ops: usize,
    done: &mut [bool],
    in_flight: &mut usize,
    revents_out: &mut [i16],
) {
    let ud = cqe.user_data as usize;
    if ud < total_ops && !done[ud] {
        done[ud] = true;
        *in_flight = in_flight.saturating_sub(1);
        if let Some(slot) = ud.checked_sub(1).and_then(|idx| revents_out.get_mut(idx)) {
            if cqe.res > 0 {
                *slot = cqe.res as i16;
            } else if cqe.res == -libc::EBADF {
                *slot = libc::POLLNVAL;
            }
        }
    }
}

#[inline]
fn sockaddr_v4_to_addr(addr: &libc::sockaddr_in) -> SocketAddrV4 {
    let ip = Ipv4Addr::from(u32::from_be(addr.sin_addr.s_addr));
    let port = u16::from_be(addr.sin_port);
    SocketAddrV4::new(ip, port)
}

#[inline]
fn addr_to_sockaddr_v4(dst: SocketAddrV4) -> libc::sockaddr_in {
    libc::sockaddr_in {
        sin_family: libc::AF_INET as libc::sa_family_t,
        sin_port: dst.port().to_be(),
        sin_addr: libc::in_addr {
            s_addr: u32::from_ne_bytes(dst.ip().octets()),
        },
        sin_zero: [0; 8],
    }
}

fn short_transfer_error(write: bool, msg: &'static str) -> Error {
    Error::new(
        if write {
            ErrorKind::WriteZero
        } else {
            ErrorKind::UnexpectedEof
        },
        msg,
    )
}

fn mmap_ring(fd: RawFd, len: usize, offset: libc::off_t) -> io::Result<MmapRegion> {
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
        let ptr =
            NonNull::new(ptr.cast()).ok_or_else(|| Error::other("io_uring mmap returned null"))?;
        Ok(MmapRegion { ptr, len })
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
    pollfds: Vec<libc::pollfd>,
}

impl IoRing {
    /// Creates an `IoRing` with `entries` SQE slots, falling back cleanly if
    /// `io_uring_setup` is denied by the host kernel or container policy.
    pub fn new(entries: u32) -> Self {
        Self {
            kernel: KernelRing::try_new(entries).ok(),
            pollfds: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn fallback_only() -> Self {
        Self {
            kernel: None,
            pollfds: Vec::new(),
        }
    }

    /// Runs `ring_op` if `io_uring` is live, permanently falling back to `posix_op`
    /// only on a ring-level protocol failure. Retries `EINTR` when `retry_eintr` is true.
    #[inline]
    fn dispatch_with<S, T>(
        &mut self,
        retry_eintr: bool,
        mut state: S,
        mut ring_op: impl FnMut(&mut KernelRing, &mut S) -> Result<T, RingErr>,
        mut posix_op: impl FnMut(&mut S) -> io::Result<T>,
    ) -> io::Result<T> {
        loop {
            if let Some(ring) = &mut self.kernel {
                match ring_op(ring, &mut state) {
                    Ok(v) => return Ok(v),
                    Err(RingErr::Op(e)) if retry_eintr && e.kind() == ErrorKind::Interrupted => {
                        continue;
                    }
                    Err(RingErr::Op(e)) => return Err(e),
                    Err(RingErr::Ring) => self.kernel = None,
                }
            }
            match posix_op(&mut state) {
                Err(e) if retry_eintr && e.kind() == ErrorKind::Interrupted => continue,
                other => return other,
            }
        }
    }

    #[inline]
    fn dispatch<T>(
        &mut self,
        retry_eintr: bool,
        mut ring_op: impl FnMut(&mut KernelRing) -> Result<T, RingErr>,
        mut posix_op: impl FnMut() -> io::Result<T>,
    ) -> io::Result<T> {
        self.dispatch_with(retry_eintr, (), |ring, ()| ring_op(ring), |()| posix_op())
    }

    pub fn fdatasync(&mut self, fd: RawFd) -> io::Result<()> {
        self.dispatch(
            false,
            |ring| ring.fdatasync(fd),
            || {
                // SAFETY: `fd` is a valid open file descriptor.
                if unsafe { libc::fdatasync(fd) } < 0 {
                    Err(Error::last_os_error())
                } else {
                    Ok(())
                }
            },
        )
    }

    /// Preallocates disk extents via `IORING_OP_FALLOCATE` (with `fallocate(2)` fallback).
    pub fn fallocate(&mut self, fd: RawFd, mode: i32, offset: u64, len: u64) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.dispatch(
            false,
            |ring| ring.fallocate(fd, mode, offset, len),
            || {
                let off = libc::off_t::try_from(offset).map_err(|_| {
                    Error::new(ErrorKind::InvalidInput, "fallocate offset overflow")
                })?;
                let flen = libc::off_t::try_from(len)
                    .map_err(|_| Error::new(ErrorKind::InvalidInput, "fallocate len overflow"))?;
                // SAFETY: `fd` is a valid open file descriptor.
                if unsafe { libc::fallocate(fd, mode, off, flen) } < 0 {
                    Err(Error::last_os_error())
                } else {
                    Ok(())
                }
            },
        )
    }

    /// Reads from a stream/character/pipe/TAP fd using `IORING_OP_READ` (`off = -1`).
    pub fn read_stream(&mut self, fd: RawFd, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.dispatch_with(
            true,
            buf,
            |ring, buf| ring.read_stream(fd, buf),
            |buf| {
                // SAFETY: `buf` is valid writable memory of `buf.len()` bytes.
                let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
                if n < 0 {
                    Err(Error::last_os_error())
                } else {
                    Ok(n as usize)
                }
            },
        )
    }

    /// Writes to a stream/character/pipe/TAP fd using `IORING_OP_WRITE` (`off = -1`).
    pub fn write_stream(&mut self, fd: RawFd, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.dispatch(
            true,
            |ring| ring.write_stream(fd, buf),
            || {
                // SAFETY: `buf` is valid readable memory of `buf.len()` bytes.
                let n = unsafe { libc::write(fd, buf.as_ptr().cast(), buf.len()) };
                if n < 0 {
                    Err(Error::last_os_error())
                } else {
                    Ok(n as usize)
                }
            },
        )
    }

    /// Non-blocking socket receive via `IORING_OP_RECV` (`MSG_DONTWAIT`).
    pub fn recv_nonblock(&mut self, fd: RawFd, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.dispatch_with(
            true,
            buf,
            |ring, buf| ring.recv(fd, buf, libc::MSG_DONTWAIT),
            |buf| {
                // SAFETY: `buf` is valid writable memory.
                let n = unsafe {
                    libc::recv(fd, buf.as_mut_ptr().cast(), buf.len(), libc::MSG_DONTWAIT)
                };
                if n < 0 {
                    Err(Error::last_os_error())
                } else {
                    Ok(n as usize)
                }
            },
        )
    }

    /// Non-blocking socket send via `IORING_OP_SEND` (`MSG_DONTWAIT | MSG_NOSIGNAL`).
    pub fn send_nonblock(&mut self, fd: RawFd, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let flags = libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL;
        self.dispatch(
            true,
            |ring| ring.send(fd, buf, flags),
            || {
                // SAFETY: `buf` is valid readable memory.
                let n = unsafe { libc::send(fd, buf.as_ptr().cast(), buf.len(), flags) };
                if n < 0 {
                    Err(Error::last_os_error())
                } else {
                    Ok(n as usize)
                }
            },
        )
    }

    /// Non-blocking IPv4 UDP receive via `IORING_OP_RECVMSG` (`MSG_DONTWAIT`).
    pub fn recv_from_v4(&mut self, fd: RawFd, buf: &mut [u8]) -> io::Result<(usize, SocketAddrV4)> {
        self.dispatch_with(
            true,
            buf,
            |ring, buf| ring.recv_from_v4(fd, buf),
            |buf| {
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
                    Err(Error::last_os_error())
                } else {
                    Ok((n as usize, sockaddr_v4_to_addr(&addr)))
                }
            },
        )
    }

    /// Non-blocking IPv4 UDP send via `IORING_OP_SENDMSG` (`MSG_DONTWAIT | MSG_NOSIGNAL`).
    pub fn send_to_v4(&mut self, fd: RawFd, buf: &[u8], dst: SocketAddrV4) -> io::Result<usize> {
        self.dispatch(
            true,
            |ring| ring.send_to_v4(fd, buf, dst),
            || {
                let addr = addr_to_sockaddr_v4(dst);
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
                    Err(Error::last_os_error())
                } else {
                    Ok(n as usize)
                }
            },
        )
    }

    /// Non-blocking accept via `IORING_OP_ACCEPT` + linked zero-timeout
    /// `IORING_OP_LINK_TIMEOUT` (never blocks even on a dropped/reset client).
    pub fn accept_nonblock(&mut self, fd: RawFd) -> io::Result<OwnedFd> {
        self.dispatch(
            true,
            |ring| ring.accept_nonblock(fd),
            || {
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
                    Err(Error::last_os_error())
                } else {
                    // SAFETY: `client` is a newly accepted socket fd from `accept4`.
                    Ok(unsafe { OwnedFd::from_raw_fd(client) })
                }
            },
        )
    }

    /// Zero-allocation variant of [`Self::wait_ready`]: writes per-fd revents
    /// into `revents_out` (pass `&mut []` if revents are not needed).
    pub fn wait_ready_into(
        &mut self,
        fds: &[(RawFd, i16)],
        revents_out: &mut [i16],
        timeout: Duration,
    ) -> io::Result<()> {
        if let Some(ring) = &mut self.kernel
            && fds.len() < ring.sq_entries as usize
        {
            match ring.wait_ready_into(fds, revents_out, timeout) {
                Ok(()) => return Ok(()),
                Err(RingErr::Op(e)) => return Err(e),
                Err(RingErr::Ring) => self.kernel = None,
            }
        }
        self.pollfds.clear();
        self.pollfds
            .extend(fds.iter().map(|&(fd, events)| libc::pollfd {
                fd,
                events,
                revents: 0,
            }));
        let mut ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
        if ms == 0 && !timeout.is_zero() {
            ms = 1;
        }
        loop {
            // SAFETY: `self.pollfds` is a valid slice of `pollfd` structs.
            let ret = unsafe {
                libc::poll(
                    self.pollfds.as_mut_ptr(),
                    self.pollfds.len() as libc::nfds_t,
                    ms,
                )
            };
            if ret < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            revents_out.fill(0);
            for (dst, src) in revents_out.iter_mut().zip(self.pollfds.iter()) {
                *dst = src.revents;
            }
            return Ok(());
        }
    }

    /// Waits via `IORING_OP_POLL_ADD` + `IORING_OP_TIMEOUT` until any fd in `fds`
    /// has a matching event or `timeout` expires. Returns revents for each fd.
    #[cfg(test)]
    pub fn wait_ready(&mut self, fds: &[(RawFd, i16)], timeout: Duration) -> io::Result<Vec<i16>> {
        let mut revents = vec![0i16; fds.len()];
        self.wait_ready_into(fds, &mut revents, timeout)?;
        Ok(revents)
    }

    /// Safe batched write of host slices at explicit file offsets without heap
    /// allocation for batches of up to 64 slices.
    pub fn write_slices_batch(&mut self, fd: RawFd, slices: &[(u64, &[u8])]) -> io::Result<()> {
        const STACK_CAP: usize = 64;
        if slices.is_empty() {
            return Ok(());
        }
        if slices.len() <= STACK_CAP {
            let mut stack = [IoSegment {
                ptr: ptr::null_mut(),
                len: 0,
                file_offset: 0,
            }; STACK_CAP];
            for (dst, &(file_offset, buf)) in stack.iter_mut().zip(slices.iter()) {
                *dst = IoSegment {
                    ptr: buf.as_ptr().cast_mut(),
                    len: buf.len(),
                    file_offset,
                };
            }
            // SAFETY: every slice in `slices` remains borrowed for `rw_batch`,
            // and `write = true` only reads from `ptr`.
            return unsafe { self.rw_batch(fd, &stack[..slices.len()], true) };
        }
        let segs: Vec<IoSegment> = slices
            .iter()
            .map(|&(file_offset, buf)| IoSegment {
                ptr: buf.as_ptr().cast_mut(),
                len: buf.len(),
                file_offset,
            })
            .collect();
        // SAFETY: every slice in `slices` remains borrowed for `rw_batch`,
        // and `write = true` only reads from `ptr`.
        unsafe { self.rw_batch(fd, &segs, true) }
    }
}

/// Opens a non-blocking IPv4 TCP socket via libc so unreachable destinations
/// never stall caller threads. Returns `(stream, true)` if connected
/// immediately or `(stream, false)` on `EINPROGRESS`.
pub fn connect_tcp_v4_nonblock(ip: Ipv4Addr, port: u16) -> io::Result<(std::net::TcpStream, bool)> {
    // SAFETY: standard Linux `socket(2)` with valid domain/type/protocol constants.
    let raw_fd = unsafe {
        libc::socket(
            libc::AF_INET,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            libc::IPPROTO_TCP,
        )
    };
    if raw_fd < 0 {
        return Err(Error::last_os_error());
    }
    // SAFETY: `raw_fd` is a newly created socket owned by us (auto-closed on error).
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let sa = addr_to_sockaddr_v4(SocketAddrV4::new(ip, port));
    // SAFETY: `owned` is a valid open socket and `sa` is an initialized `sockaddr_in`.
    let ret = unsafe {
        libc::connect(
            owned.as_raw_fd(),
            (&sa as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    if ret == 0 {
        return Ok((std::net::TcpStream::from(owned), true));
    }
    let err = Error::last_os_error();
    if err.raw_os_error() == Some(libc::EINPROGRESS) {
        Ok((std::net::TcpStream::from(owned), false))
    } else {
        Err(err)
    }
}

impl IoRing {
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
                    return Err(short_transfer_error(write, "short POSIX transfer"));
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
        let path = std::env::temp_dir().join(format!("a64box-uring-{}-{id}", std::process::id()));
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

        // Safe batched slice write + read-back verification.
        let s0 = [0x11u8; 4096];
        let s1 = [0x22u8; 4096];
        ring.write_slices_batch(fd, &[(0, &s0), (4096 * 2, &s1)])
            .unwrap();
        let mut verify = [0u8; 4096];
        ring.read_exact_at(fd, 0, &mut verify).unwrap();
        assert_eq!(verify, s0);
        ring.read_exact_at(fd, 4096 * 2, &mut verify).unwrap();
        assert_eq!(verify, s1);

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
        let srv = TcpStream::from(srv_fd);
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
        let path = std::env::temp_dir().join(format!("a64box-uring-parity-{}", std::process::id()));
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
