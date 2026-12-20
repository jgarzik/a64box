//! Linux TAP host network backend (`/dev/net/tun` with `IFF_TAP | IFF_NO_PI`)
//! driven via `io_uring`.

use crate::io_uring::IoRing;
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::time::Duration;

const TUNSETIFF: libc::c_ulong = 0x4004_54ca;
const TUNGETIFF: libc::c_ulong = 0x8004_54d2;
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
        if fd <= 2 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid TAP fd (must be > 2)",
            ));
        }
        // SAFETY: `F_DUPFD_CLOEXEC` duplicates an existing caller-supplied fd safely.
        let dup_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(Error::last_os_error());
        }
        // SAFETY: `dup_fd` is owned exclusively by `File`.
        let file = unsafe { File::from_raw_fd(dup_fd) };
        // Verify that the inherited descriptor is actually a TAP device with `IFF_NO_PI`.
        let mut req = IfReq {
            name: [0; libc::IFNAMSIZ],
            flags: 0,
            pad: [0; 22],
        };
        // SAFETY: `TUNGETIFF` writes into a valid `struct ifreq` pointer.
        if unsafe { libc::ioctl(file.as_raw_fd(), TUNGETIFF as _, &mut req) } < 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "fd {fd} is not a valid TAP device: {}",
                    Error::last_os_error()
                ),
            ));
        }
        if req.flags & (IFF_TAP | IFF_NO_PI) != (IFF_TAP | IFF_NO_PI) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("TAP fd {fd} must have IFF_TAP | IFF_NO_PI enabled"),
            ));
        }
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
        let mut rev = [0i16; 1];
        self.ring
            .wait_ready_into(&[(fd, libc::POLLIN)], &mut rev, Duration::ZERO)
            .ok()?;
        if rev[0] & libc::POLLIN == 0 {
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

    pub fn wait_ready(&mut self, wake_fd: RawFd, rx_has_space: bool, max_wait: Option<Duration>) {
        let timeout = max_wait.map_or(Duration::from_millis(250), |w| {
            Duration::from_millis(250).min(w)
        });
        let fds = [
            (wake_fd, libc::POLLIN),
            (self.file.as_raw_fd(), libc::POLLIN),
        ];
        let slice = if rx_has_space { &fds[..] } else { &fds[..1] };
        let mut rev = [0i16; 2];
        if self
            .ring
            .wait_ready_into(slice, &mut rev[..slice.len()], timeout)
            .is_ok()
        {
            let wake_ready = rev[0] & libc::POLLIN != 0;
            let tap_rev = if rx_has_space { rev[1] } else { 0 };
            // If the TAP fd reports HUP/ERR/NVAL without POLLIN, avoid spinning at 100% CPU.
            if !wake_ready
                && tap_rev & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0
                && tap_rev & libc::POLLIN == 0
            {
                let _ = self.ring.wait_ready_into(&fds[..1], &mut [], timeout);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_existing_fd_rejects_stdio_and_non_tap_fds() {
        assert!(TapBackend::from_existing_fd(-1).is_err());
        assert!(TapBackend::from_existing_fd(0).is_err());
        assert!(TapBackend::from_existing_fd(1).is_err());
        assert!(TapBackend::from_existing_fd(2).is_err());

        let mut fds = [0i32; 2];
        // SAFETY: `fds` is a valid 2-element array for `pipe2`.
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let res = TapBackend::from_existing_fd(fds[0]);
        // SAFETY: closing both freshly created pipe fds.
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
        assert!(res.is_err(), "pipe fd must not be accepted as a TAP device");
    }
}
