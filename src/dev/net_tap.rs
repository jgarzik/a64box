//! Linux TAP host network backend (`/dev/net/tun` with `IFF_TAP | IFF_NO_PI`)
//! driven via `io_uring`.

use crate::io_uring::IoRing;
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::time::Duration;

const TUNSETIFF: libc::c_ulong = 0x4004_54ca;
const IFF_TAP: libc::c_short = 0x0002;
const IFF_NO_PI: libc::c_short = 0x1000;

#[repr(C)]
struct IfReq {
    name: [u8; libc::IFNAMSIZ],
    flags: libc::c_short,
    pad: [u8; 22],
}

/// Non-blocking Linux TAP interface backend backed by `io_uring`.
pub struct TapBackend {
    file: File,
    ring: IoRing,
}

impl TapBackend {
    /// Opens `/dev/net/tun` and attaches to TAP interface `ifname`.
    pub fn open_ifname(ifname: &str) -> io::Result<Self> {
        let name_bytes = ifname.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() >= libc::IFNAMSIZ {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("invalid TAP interface name {ifname:?}"),
            ));
        }
        // SAFETY: Opening `/dev/net/tun` with `O_RDWR | O_NONBLOCK | O_CLOEXEC`.
        let fd = unsafe {
            libc::open(
                c"/dev/net/tun".as_ptr(),
                libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(Error::last_os_error());
        }
        // SAFETY: `fd` is a freshly opened valid descriptor.
        let file = unsafe { File::from_raw_fd(fd) };
        let mut req = IfReq {
            name: [0; libc::IFNAMSIZ],
            flags: IFF_TAP | IFF_NO_PI,
            pad: [0; 22],
        };
        req.name[..name_bytes.len()].copy_from_slice(name_bytes);
        // SAFETY: `TUNSETIFF` takes a valid `struct ifreq` pointer.
        if unsafe { libc::ioctl(file.as_raw_fd(), TUNSETIFF as _, &mut req) } < 0 {
            return Err(Error::last_os_error());
        }
        Ok(Self {
            file,
            ring: IoRing::new(16),
        })
    }

    /// Wraps a pre-opened TAP file descriptor (duplicates it and enables `O_NONBLOCK`).
    pub fn from_existing_fd(fd: RawFd) -> io::Result<Self> {
        if fd < 0 {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid TAP fd"));
        }
        // SAFETY: `F_DUPFD_CLOEXEC` duplicates an existing caller-supplied fd safely.
        let dup_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(Error::last_os_error());
        }
        // SAFETY: `dup_fd` is owned exclusively by `File`.
        let file = unsafe { File::from_raw_fd(dup_fd) };
        // SAFETY: Setting `O_NONBLOCK` on our duplicated fd.
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
        if flags < 0
            || unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0
        {
            return Err(Error::last_os_error());
        }
        Ok(Self {
            file,
            ring: IoRing::new(16),
        })
    }

    pub fn send_frame(&mut self, frame: &[u8]) {
        let _ = self.ring.write_stream(self.file.as_raw_fd(), frame);
    }

    pub fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        let fd = self.file.as_raw_fd();
        let rev = self
            .ring
            .wait_ready(&[(fd, libc::POLLIN)], Duration::ZERO)
            .ok()?;
        if rev.first().copied().unwrap_or(0) & libc::POLLIN == 0 {
            return None;
        }
        match self.ring.read_stream(fd, out) {
            Ok(n) if n > 0 => Some(n),
            _ => None,
        }
    }

    pub fn drain_eventfd(&mut self, efd: RawFd) {
        let mut buf = [0u8; 8];
        let _ = self.ring.read_stream(efd, &mut buf);
    }

    pub fn wait_ready(&mut self, wake_fd: RawFd, rx_has_space: bool) {
        let fds = [
            (wake_fd, libc::POLLIN),
            (self.file.as_raw_fd(), libc::POLLIN),
        ];
        let slice = if rx_has_space { &fds[..] } else { &fds[..1] };
        let _ = self.ring.wait_ready(slice, Duration::from_millis(250));
    }
}
