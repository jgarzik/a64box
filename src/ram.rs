//! Lock-free shared guest physical RAM backed by one private anonymous mapping.
//!
//! Guest memory is accessed exclusively through raw pointers derived from the
//! mapping's base pointer — never through `&[u8]` or `&mut [u8]` references
//! spanning live guest RAM — so software-TLB pointers, DMA transfers and
//! future concurrent vCPU threads never violate Rust's aliasing rules.
//!
//! A per-4 KiB-page atomic bitmap tracks pages that have cached decoded or
//! translated code; any write (CPU slow path or DMA) clears the bit and
//! increments [`Ram::code_epoch`] so readers invalidate stale translations.

use memmap2::{Advice, MmapMut};
use std::io::{Error, ErrorKind, Result};
use std::os::fd::RawFd;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE_EPOCHS: usize = 4096;

pub struct Ram {
    /// Kept solely to unmap on drop; never dereferenced after construction.
    _map: MmapMut,
    ptr: NonNull<u8>,
    len: usize,
    base: u64,
    /// One bit per 4 KiB page: set while decoded or translated code exists.
    code_pages: Box<[AtomicU64]>,
    /// Per-PFN-bucket monotonic invalidation counters so a page that is
    /// written and immediately re-marked still invalidates older cached code.
    page_epochs: Box<[AtomicU64]>,
    /// Incremented whenever any tracked code page is invalidated.
    code_epoch: AtomicU64,
    /// Incremented on global instruction-cache invalidation (`IC IALLU`).
    ic_all_epoch: AtomicU64,
}

// SAFETY: `Ram` represents guest physical memory accessed only through
// bounds-checked raw pointers and atomic metadata, matching hardware RAM
// semantics across concurrent vCPU and DMA threads.
unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}

impl Ram {
    pub fn new(base: u64, len: usize) -> Result<Self> {
        let mut map = MmapMut::map_anon(len)?;
        if len >= (2 << 20) {
            // Best-effort transparent huge pages for large guest RAM mappings:
            // cuts host 4 KiB fault overhead during kernel/initrd load and guest
            // page zeroing, and lowers host dTLB pressure.
            let _ = map.advise(Advice::HugePage);
        }
        let ptr = NonNull::new(map.as_mut_ptr())
            .ok_or_else(|| Error::other("anonymous RAM mapping returned null"))?;
        let pages = len.div_ceil(4096);
        let words = pages.div_ceil(64);
        let code_pages = (0..words).map(|_| AtomicU64::new(0)).collect();
        let page_epochs = (0..PAGE_EPOCHS).map(|_| AtomicU64::new(1)).collect();
        Ok(Self {
            _map: map,
            ptr,
            len,
            base,
            code_pages,
            page_epochs,
            code_epoch: AtomicU64::new(1),
            ic_all_epoch: AtomicU64::new(1),
        })
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.len as u64
    }

    /// Offset of `len` bytes at physical address `pa`, if RAM holds them all.
    #[inline]
    fn offset(&self, pa: u64, len: usize) -> Option<usize> {
        let offset = pa.wrapping_sub(self.base);
        (offset <= self.len as u64 && (self.len as u64) - offset >= len as u64)
            .then_some(offset as usize)
    }

    /// Page frame number (0-based from RAM base) of the 4 KiB page at `pa`.
    #[inline]
    pub fn pfn(&self, pa: u64) -> Option<usize> {
        let offset = pa.wrapping_sub(self.base);
        (offset < self.len as u64).then_some((offset >> 12) as usize)
    }

    /// Host pointer to the start of the 4 KiB page at `pa`, for the TLB.
    #[inline]
    pub fn page_ptr(&self, pa: u64) -> Option<*mut u8> {
        let offset = self.offset(pa & !4095, 4096)?;
        // SAFETY: `offset + 4096 <= self.len`, so the pointer lies in the mapping.
        Some(unsafe { self.ptr.as_ptr().add(offset) })
    }

    /// Page frame number for a host pointer returned by [`Self::page_ptr`].
    #[inline]
    pub fn pfn_of_host_ptr(&self, host: *const u8) -> usize {
        let offset = (host as usize).wrapping_sub(self.ptr.as_ptr() as usize);
        debug_assert!(offset < self.len);
        offset >> 12
    }

    /// Guest physical address for a host pointer inside this RAM mapping.
    #[inline]
    pub fn pa_of_host_ptr(&self, host: *const u8) -> u64 {
        let offset = (host as usize).wrapping_sub(self.ptr.as_ptr() as usize);
        debug_assert!(offset < self.len);
        self.base + offset as u64
    }

    #[inline]
    pub fn is_code_page(&self, pfn: usize) -> bool {
        self.code_pages
            .get(pfn >> 6)
            .is_some_and(|word| word.load(Ordering::Acquire) & (1u64 << (pfn & 63)) != 0)
    }

    /// Marks `pfn` as holding cached code. Returns whether it was already set.
    pub fn mark_code_page(&self, pfn: usize) -> bool {
        let Some(word) = self.code_pages.get(pfn >> 6) else {
            return false;
        };
        let mask = 1u64 << (pfn & 63);
        word.fetch_or(mask, Ordering::AcqRel) & mask != 0
    }

    /// Clears the code-page bit for `pfn`, bumping its page epoch and
    /// [`Self::code_epoch`] if it was set.
    pub fn clear_code_page(&self, pfn: usize) -> bool {
        let Some(word) = self.code_pages.get(pfn >> 6) else {
            return false;
        };
        let mask = 1u64 << (pfn & 63);
        if word.load(Ordering::Acquire) & mask == 0 {
            return false;
        }
        if word.fetch_and(!mask, Ordering::AcqRel) & mask != 0 {
            self.page_epochs[pfn & (PAGE_EPOCHS - 1)].fetch_add(1, Ordering::Release);
            self.code_epoch.fetch_add(1, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Clears code-page bits for every 4 KiB page touched by `[pa, pa + len)`.
    /// Bumps affected page epochs and [`Self::code_epoch`] once if any bit was cleared.
    pub fn invalidate_code_range(&self, pa: u64, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let Some(start) = self.offset(pa, len) else {
            return false;
        };
        let first = start >> 12;
        let last = (start + len - 1) >> 12;
        let mut invalidated = false;
        for pfn in first..=last {
            let word = &self.code_pages[pfn >> 6];
            let mask = 1u64 << (pfn & 63);
            if word.load(Ordering::Acquire) & mask != 0
                && word.fetch_and(!mask, Ordering::AcqRel) & mask != 0
            {
                self.page_epochs[pfn & (PAGE_EPOCHS - 1)].fetch_add(1, Ordering::Release);
                invalidated = true;
            }
        }
        if invalidated {
            self.code_epoch.fetch_add(1, Ordering::Release);
        }
        invalidated
    }

    #[inline]
    pub fn page_epoch(&self, pfn: usize) -> u64 {
        self.page_epochs[pfn & (PAGE_EPOCHS - 1)].load(Ordering::Acquire)
    }

    #[inline]
    pub fn code_epoch(&self) -> u64 {
        self.code_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn ic_all_epoch(&self) -> u64 {
        self.ic_all_epoch.load(Ordering::Acquire)
    }

    /// Bumps [`Self::ic_all_epoch`] and [`Self::code_epoch`] (for `IC IALLU`).
    pub fn bump_ic_all_epoch(&self) {
        self.ic_all_epoch.fetch_add(1, Ordering::Release);
        self.code_epoch.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub fn read_u16(&self, pa: u64) -> Option<u16> {
        let offset = self.offset(pa, 2)?;
        // SAFETY: bounds checked above; unaligned raw read without aliasing slice refs.
        Some(unsafe { self.ptr.as_ptr().add(offset).cast::<u16>().read_unaligned() }.to_le())
    }

    #[inline]
    pub fn read_u64(&self, pa: u64) -> Option<u64> {
        let offset = self.offset(pa, 8)?;
        // SAFETY: bounds checked above; unaligned raw read without aliasing slice refs.
        Some(unsafe { self.ptr.as_ptr().add(offset).cast::<u64>().read_unaligned() }.to_le())
    }

    pub fn read_bytes(&self, pa: u64, dst: &mut [u8]) -> Option<()> {
        let offset = self.offset(pa, dst.len())?;
        // SAFETY: `offset + dst.len() <= self.len`; `dst` does not overlap guest RAM.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.as_ptr().add(offset),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        Some(())
    }

    pub fn write_bytes(&self, pa: u64, src: &[u8]) -> Option<()> {
        let offset = self.offset(pa, src.len())?;
        // SAFETY: `offset + src.len() <= self.len`; `src` does not overlap guest RAM.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(offset), src.len());
        }
        self.invalidate_code_range(pa, src.len());
        Some(())
    }

    pub fn fill_bytes(&self, pa: u64, len: usize, byte: u8) -> Option<()> {
        let offset = self.offset(pa, len)?;
        // SAFETY: `offset + len <= self.len`.
        unsafe {
            std::ptr::write_bytes(self.ptr.as_ptr().add(offset), byte, len);
        }
        self.invalidate_code_range(pa, len);
        Some(())
    }

    /// Reads `len` bytes from `fd` at `file_offset` directly into guest RAM via `pread(2)`.
    /// Returns `None` if `[pa, pa + len)` lies outside guest RAM.
    pub fn read_from_fd(
        &self,
        pa: u64,
        fd: RawFd,
        file_offset: u64,
        len: usize,
    ) -> Option<Result<()>> {
        let offset = self.offset(pa, len)?;
        let mut done = 0usize;
        while done < len {
            let Some(pos) = file_offset
                .checked_add(done as u64)
                .and_then(|p| libc::off_t::try_from(p).ok())
            else {
                if done > 0 {
                    self.invalidate_code_range(pa, done);
                }
                return Some(Err(Error::new(
                    ErrorKind::InvalidInput,
                    "file offset overflow",
                )));
            };
            // SAFETY: `[offset + done .. offset + len)` lies within the RAM mapping.
            let n = unsafe {
                libc::pread(
                    fd,
                    self.ptr.as_ptr().add(offset + done).cast::<libc::c_void>(),
                    len - done,
                    pos,
                )
            };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                if done > 0 {
                    self.invalidate_code_range(pa, done);
                }
                return Some(Err(err));
            }
            if n == 0 {
                if done > 0 {
                    self.invalidate_code_range(pa, done);
                }
                return Some(Err(Error::new(ErrorKind::UnexpectedEof, "short pread")));
            }
            done += n as usize;
        }
        self.invalidate_code_range(pa, len);
        Some(Ok(()))
    }

    /// Writes `len` bytes from guest RAM directly to `fd` at `file_offset` via `pwrite(2)`.
    /// Returns `None` if `[pa, pa + len)` lies outside guest RAM.
    pub fn write_to_fd(
        &self,
        pa: u64,
        fd: RawFd,
        file_offset: u64,
        len: usize,
    ) -> Option<Result<()>> {
        let offset = self.offset(pa, len)?;
        let mut done = 0usize;
        while done < len {
            let Some(pos) = file_offset
                .checked_add(done as u64)
                .and_then(|p| libc::off_t::try_from(p).ok())
            else {
                return Some(Err(Error::new(
                    ErrorKind::InvalidInput,
                    "file offset overflow",
                )));
            };
            // SAFETY: `[offset + done .. offset + len)` lies within the RAM mapping.
            let n = unsafe {
                libc::pwrite(
                    fd,
                    self.ptr.as_ptr().add(offset + done).cast::<libc::c_void>(),
                    len - done,
                    pos,
                )
            };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Some(Err(err));
            }
            if n == 0 {
                return Some(Err(Error::new(ErrorKind::WriteZero, "short pwrite")));
            }
            done += n as usize;
        }
        Some(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds() {
        let ram = Ram::new(0x4000_0000, 8192).unwrap();
        let mut buf = [0u8; 8192];
        assert!(ram.read_bytes(0x4000_0000, &mut buf).is_some());
        assert!(ram.read_bytes(0x4000_0001, &mut buf).is_none());
        assert!(ram.read_bytes(0x3fff_ffff, &mut buf[..2]).is_none());
        assert!(ram.read_bytes(u64::MAX, &mut buf[..2]).is_none());
        assert!(ram.page_ptr(0x4000_1fff).is_some());
        assert!(ram.page_ptr(0x4000_2000).is_none());
        ram.write_bytes(0x4000_0ff8, &7u64.to_le_bytes()).unwrap();
        assert_eq!(ram.read_u64(0x4000_0ff8), Some(7));
        assert_eq!(ram.read_u16(0x4000_0ff8), Some(7));
        // Exercise the >= 2 MiB transparent huge-page advice path.
        let large = Ram::new(0x4000_0000, 2 << 20).unwrap();
        large
            .write_bytes(0x4000_0000, &42u64.to_le_bytes())
            .unwrap();
        assert_eq!(large.read_u64(0x4000_0000), Some(42));
    }

    #[test]
    fn code_page_bitmap_and_epoch() {
        let ram = Ram::new(0x4000_0000, 16384).unwrap();
        let pfn1 = ram.pfn(0x4000_1234).unwrap();
        assert_eq!(pfn1, 1);
        assert!(!ram.is_code_page(pfn1));
        let epoch0 = ram.code_epoch();
        assert!(!ram.mark_code_page(pfn1));
        assert!(ram.is_code_page(pfn1));
        // Writing to an unmarked page leaves the epoch unchanged.
        ram.write_bytes(0x4000_0000, &[1, 2, 3, 4]).unwrap();
        assert_eq!(ram.code_epoch(), epoch0);
        // Writing to a marked page clears its bit and bumps the epoch.
        ram.write_bytes(0x4000_1000, &[5, 6]).unwrap();
        assert!(!ram.is_code_page(pfn1));
        assert_eq!(ram.code_epoch(), epoch0 + 1);
    }
}
