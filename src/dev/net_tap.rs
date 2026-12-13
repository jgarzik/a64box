//! Linux TAP host network backend (`/dev/net/tun` with `IFF_TAP | IFF_NO_PI`).

use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};

const TUNSETIFF: libc::c_ulong = 0x4004_54ca;
const IFF_TAP: libc::c_short = 0x0002;
const IFF_NO_PI: libc::c_short = 0x1000;

#[repr(C)]
struct IfReq {
    name: [u8; libc::IFNAMSIZ],
    flags: libc::c_short,
    pad: [u8; 22],
}

/// Non-blocking Linux TAP interface backend.
pub struct TapBackend {
    file: File,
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
        Ok(Self { file })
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
        Ok(Self { file })
    }

    pub fn send_frame(&mut self, frame: &[u8]) {
        // SAFETY: `frame` is a valid readable slice and `self.file` is open non-blocking.
        let _ = unsafe { libc::write(self.file.as_raw_fd(), frame.as_ptr().cast(), frame.len()) };
    }

    pub fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        // SAFETY: `out` is a valid writable slice and `self.file` is open non-blocking.
        let n = unsafe { libc::read(self.file.as_raw_fd(), out.as_mut_ptr().cast(), out.len()) };
        if n > 0 { Some(n as usize) } else { None }
    }
}
