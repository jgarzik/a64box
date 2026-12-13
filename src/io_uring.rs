//! Pure-Rust Linux `io_uring` ring for asynchronous/batched block I/O.
//!
//! Talks directly to the Linux x86-64 `io_uring_setup` (425) and
//! `io_uring_enter` (426) syscalls with zero C/liburing dependencies.
//! Falls back transparently to `pread`/`pwrite`/`fdatasync` if the host
//! environment blocks `io_uring_setup` (for example under seccomp in CI).

use std::io::{self, Error, ErrorKind};
use std::os::fd::RawFd;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;

const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;

const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_FSYNC_DATASYNC: u32 = 1 << 0;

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

struct KernelRing {
    fd: RawFd,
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
}

// SAFETY: `KernelRing` has exclusive ownership of its `io_uring` fd and mmaps
// and is never shared concurrently without `&mut self`.
unsafe impl Send for KernelRing {}

impl Drop for KernelRing {
    fn drop(&mut self) {
        // SAFETY: All pointers and lengths came from successful `libc::mmap` calls.
        unsafe {
            libc::munmap(self.sqes.as_ptr().cast(), self.sqes_len);
            if !self.single_mmap {
                libc::munmap(self.cq_ring.as_ptr().cast(), self.cq_ring_len);
            }
            libc::munmap(self.sq_ring.as_ptr().cast(), self.sq_ring_len);
            libc::close(self.fd);
        }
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

    fn fdatasync(&mut self, fd: RawFd) -> io::Result<()> {
        self.push_sqe(IoUringSqe {
            opcode: IORING_OP_FSYNC,
            fd,
            op_flags: IORING_FSYNC_DATASYNC,
            user_data: 0,
            ..Default::default()
        });
        self.submit_and_wait(1, 1)?;
        let cqe = self
            .pop_cqe()
            .ok_or_else(|| Error::other("missing io_uring fsync completion"))?;
        if cqe.res < 0 {
            Err(Error::from_raw_os_error(-cqe.res))
        } else {
            Ok(())
        }
    }

    /// Submits a batch of read or write segments directly via `io_uring`,
    /// automatically retrying any short transfers until complete or error.
    ///
    /// # Safety
    /// Every segment's `[ptr .. ptr + len)` must remain valid for the duration
    /// of this call (writable for reads, readable for writes).
    unsafe fn rw_batch(
        &mut self,
        fd: RawFd,
        segments: &[IoSegment],
        write: bool,
    ) -> io::Result<()> {
        let opcode = if write {
            IORING_OP_WRITE
        } else {
            IORING_OP_READ
        };
        let chunk_cap = self.sq_entries as usize;
        let mut pending: Vec<IoSegment> = Vec::with_capacity(segments.len().min(chunk_cap));
        for chunk in segments.chunks(chunk_cap) {
            pending.clear();
            for &seg in chunk {
                if seg.len > 0 {
                    pending.push(seg);
                }
            }
            while !pending.is_empty() {
                let mut submitted = 0u32;
                for (i, seg) in pending.iter().enumerate() {
                    let req_len = seg.len.min(i32::MAX as usize) as u32;
                    self.push_sqe(IoUringSqe {
                        opcode,
                        fd,
                        off: seg.file_offset,
                        addr: seg.ptr as u64,
                        len: req_len,
                        user_data: i as u64,
                        ..Default::default()
                    });
                    submitted += 1;
                }
                self.submit_and_wait(submitted, submitted)?;
                let mut first_err: Option<Error> = None;
                let mut done_flags = vec![false; pending.len()];
                for _ in 0..submitted {
                    let cqe = self
                        .pop_cqe()
                        .ok_or_else(|| Error::other("missing io_uring completion"))?;
                    let idx = cqe.user_data as usize;
                    if idx >= pending.len() {
                        return Err(Error::other("io_uring out-of-range completion user_data"));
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
                        let n = cqe.res as usize;
                        let seg = &mut pending[idx];
                        if n >= seg.len {
                            done_flags[idx] = true;
                        } else {
                            // SAFETY: `n < seg.len`, staying inside caller's buffer.
                            seg.ptr = unsafe { seg.ptr.add(n) };
                            seg.len -= n;
                            seg.file_offset += n as u64;
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                let mut keep = 0usize;
                for i in 0..pending.len() {
                    if !done_flags[i] {
                        pending[keep] = pending[i];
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

/// High-throughput Linux block I/O ring backed by `io_uring` with automatic
/// POSIX `pread`/`pwrite`/`fdatasync` fallback on seccomp-restricted hosts.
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
                Err(_) => {
                    // Tear down kernel ring on protocol/enter failure so stale CQEs
                    // cannot corrupt subsequent operations, and fall back to POSIX.
                    self.kernel = None;
                }
            }
        }
        // SAFETY: `fd` is a valid open file descriptor.
        if unsafe { libc::fdatasync(fd) } < 0 {
            Err(Error::last_os_error())
        } else {
            Ok(())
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
        if let Some(ring) = &mut self.kernel {
            // SAFETY: forwarded from caller.
            match unsafe { ring.rw_batch(fd, segments, write) } {
                Ok(()) => return Ok(()),
                Err(e) => {
                    // Drop the kernel ring if an enter/protocol error may have left
                    // unpopped CQEs in flight; retry transparently on POSIX only for
                    // ring-level failures (ENOSYS/EPERM/Other), otherwise propagate.
                    if matches!(
                        e.kind(),
                        ErrorKind::Unsupported | ErrorKind::PermissionDenied | ErrorKind::Other
                    ) {
                        self.kernel = None;
                    } else {
                        return Err(e);
                    }
                }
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
}
