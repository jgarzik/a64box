//! Lock-free shared guest physical RAM backed by one private anonymous mapping.
//!
//! Firmware ROM, when present, follows RAM in the same mapping and shares its
//! page numbering. The CPU can then read and execute ROM exactly like RAM. Only
//! the functions that say so reach it, and none of them hands out write access.
//!
//! Guest memory is accessed exclusively through raw pointers derived from the
//! mapping's base pointer — never through `&[u8]` or `&mut [u8]` references
//! spanning live guest RAM — so software-TLB pointers, DMA transfers and
//! concurrent vCPU threads never violate Rust's aliasing rules.
//!
//! A per-4 KiB-page atomic bitmap tracks pages that have cached decoded or
//! translated code; any write (CPU slow path or DMA) clears the bit and
//! increments [`Ram::code_epoch`] so readers invalidate stale translations.

use memmap2::{Advice, MmapMut};
use std::io::{Error, Result};
use std::os::fd::RawFd;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE_EPOCHS: usize = 4096;
/// Number of 16-byte Exclusive Reservation Granule (ERG) monitor buckets.
/// Matches `CTR_EL0.ERG = 2` (4 words = 16 bytes) so concurrent LL/SC and LSE
/// atomics detect ABA intervening writes with zero overhead on ordinary stores.
const EXCL_MONITORS: usize = 4096;

/// Cache-line-isolated `AtomicU64` preventing false sharing on hot epochs.
#[repr(C, align(64))]
struct AlignedAtomicU64(AtomicU64);

/// Cache-line-isolated per-16-byte-ERG exclusive monitor:
/// - `epoch`: `(version << 1) | lock_bit`, updated under `lock_bit` so unlock is a plain `Release` store.
/// - `holders`: 1 bit per vCPU (`0..64`) with a warm `LDXR` reservation on this ERG bucket;
///   when `0`, ARMv8.1 LSE atomics bypass `epoch` completely via an asymmetric Dekker fast path.
#[repr(align(64))]
struct ExclSlot {
    epoch: AtomicU64,
    holders: AtomicU64,
}

impl ExclSlot {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            holders: AtomicU64::new(0),
        }
    }
}

pub struct Ram {
    /// Kept solely to unmap on drop; never dereferenced after construction.
    _map: MmapMut,
    ptr: NonNull<u8>,
    len: usize,
    base: u64,
    /// Physical address and size of the ROM at offset `len` of the mapping.
    rom_base: u64,
    rom_len: usize,
    /// One bit per 4 KiB page: set while decoded or translated code exists.
    code_pages: Box<[AtomicU64]>,
    /// Per-PFN-bucket monotonic invalidation counters so a page that is
    /// written and immediately re-marked still invalidates older cached code.
    page_epochs: Box<[AtomicU64]>,
    /// Cache-line-padded per-16-byte-ERG monitors for ABA-safe LL/SC and lock-free LSE.
    excl_monitors: Box<[ExclSlot]>,
    /// Incremented whenever any tracked code page is invalidated.
    code_epoch: AlignedAtomicU64,
    /// Incremented on global instruction-cache invalidation (`IC IALLU`).
    ic_all_epoch: AlignedAtomicU64,
    /// Per-vCPU bitmask (`1 << vcpu`) of vCPUs currently holding a warm `LDXR`
    /// reservation; when `0`, inline JIT LSE atomics bypass `excl_monitors`.
    excl_active_vcpus: AlignedAtomicU64,
}

// SAFETY: `Ram` represents guest physical memory accessed only through
// bounds-checked raw pointers and atomic metadata, matching hardware RAM
// semantics across concurrent vCPU and DMA threads.
unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}

impl Ram {
    #[cfg(test)]
    pub fn new(base: u64, len: usize) -> Result<Self> {
        Self::with_rom(base, len, 0, 0)
    }

    /// RAM and a zero-filled ROM. Both hold whole pages and do not overlap.
    pub fn with_rom(base: u64, len: usize, rom_base: u64, rom_len: usize) -> Result<Self> {
        assert!(rom_len == 0 || (len | rom_len).is_multiple_of(4096));
        let mut map = MmapMut::map_anon(len + rom_len)?;
        if len >= (2 << 20) {
            // Best-effort transparent huge pages for large guest RAM mappings:
            // cuts host 4 KiB fault overhead during kernel/initrd load and guest
            // page zeroing, and lowers host dTLB pressure.
            let _ = map.advise(Advice::HugePage);
        }
        let ptr = NonNull::new(map.as_mut_ptr())
            .ok_or_else(|| Error::other("anonymous RAM mapping returned null"))?;
        let pages = (len + rom_len).div_ceil(4096);
        let words = pages.div_ceil(64);
        let code_pages = (0..words).map(|_| AtomicU64::new(0)).collect();
        let page_epochs = (0..PAGE_EPOCHS).map(|_| AtomicU64::new(1)).collect();
        let excl_monitors = (0..EXCL_MONITORS).map(|_| ExclSlot::new()).collect();
        Ok(Self {
            _map: map,
            ptr,
            len,
            base,
            rom_base,
            rom_len,
            code_pages,
            page_epochs,
            excl_monitors,
            code_epoch: AlignedAtomicU64(AtomicU64::new(1)),
            ic_all_epoch: AlignedAtomicU64(AtomicU64::new(1)),
            excl_active_vcpus: AlignedAtomicU64(AtomicU64::new(0)),
        })
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.len as u64
    }

    /// Pages of RAM and ROM together, the exclusive bound of page numbers.
    pub fn pages(&self) -> usize {
        (self.len + self.rom_len).div_ceil(4096)
    }

    /// Fills the ROM from its start, before any vCPU runs.
    pub fn load_rom(&self, image: &[u8]) -> Option<()> {
        if image.len() > self.rom_len {
            return None;
        }
        // SAFETY: the ROM spans `len..len + rom_len` of the mapping.
        unsafe {
            let rom = self.ptr.as_ptr().add(self.len);
            std::ptr::copy_nonoverlapping(image.as_ptr(), rom, image.len());
        }
        Some(())
    }

    /// Like [`Self::offset`] for reads, which can also come from ROM.
    #[inline]
    fn read_offset(&self, pa: u64, len: usize) -> Option<usize> {
        self.offset(pa, len).or_else(|| {
            let offset = pa.wrapping_sub(self.rom_base);
            let room = (self.rom_len as u64).checked_sub(offset)?;
            (room >= len as u64).then_some(self.len + offset as usize)
        })
    }

    /// Offset of `len` bytes at physical address `pa`, if RAM holds them all.
    #[inline]
    fn offset(&self, pa: u64, len: usize) -> Option<usize> {
        let offset = pa.wrapping_sub(self.base);
        (offset <= self.len as u64 && (self.len as u64) - offset >= len as u64)
            .then_some(offset as usize)
    }

    /// Page frame number (0-based from RAM base) of the 4 KiB page at `pa`.
    /// ROM pages follow the RAM pages.
    #[inline]
    pub fn pfn(&self, pa: u64) -> Option<usize> {
        self.read_offset(pa, 1).map(|offset| offset >> 12)
    }

    /// Host pointer to `[pa .. pa + len)` if the entire range lies inside guest RAM.
    #[inline]
    pub fn host_range(&self, pa: u64, len: usize) -> Option<*mut u8> {
        let offset = self.offset(pa, len)?;
        // SAFETY: `offset + len <= self.len`, so the pointer lies in the mapping.
        Some(unsafe { self.ptr.as_ptr().add(offset) })
    }

    /// Host pointer to the start of the 4 KiB page at `pfn`, for remote Write-TLB eviction.
    #[inline]
    pub fn page_ptr_by_pfn(&self, pfn: usize) -> Option<*mut u8> {
        let offset = pfn.checked_shl(12)?;
        if offset.checked_add(4096)? <= self.len + self.rom_len {
            // SAFETY: `offset + 4096 <= self.len + self.rom_len`, so the pointer lies in the mapping.
            Some(unsafe { self.ptr.as_ptr().add(offset) })
        } else {
            None
        }
    }

    /// Host pointer to the start of the 4 KiB RAM or ROM page at `pa`, for TLB
    /// entries that permit only reads or fetches.
    #[inline]
    pub fn readable_page_ptr(&self, pa: u64) -> Option<*mut u8> {
        let offset = self.read_offset(pa & !4095, 4096)?;
        // SAFETY: `offset + 4096` lies within RAM or within ROM.
        Some(unsafe { self.ptr.as_ptr().add(offset) })
    }

    /// Host pointer to the start of the 4 KiB RAM page at `pa`, for the TLB.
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
        debug_assert!(offset < self.len + self.rom_len);
        offset >> 12
    }

    /// Guest physical address for a host pointer inside this mapping.
    #[inline]
    pub fn pa_of_host_ptr(&self, host: *const u8) -> u64 {
        let offset = (host as usize).wrapping_sub(self.ptr.as_ptr() as usize);
        debug_assert!(offset < self.len + self.rom_len);
        match offset.checked_sub(self.len) {
            None => self.base + offset as u64,
            Some(offset) => self.rom_base + offset as u64,
        }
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
        // Enforce StoreLoad ordering between preceding plain guest RAM writes
        // and this fast-path bitmap check so concurrent `mark_code_page` cannot
        // read stale instruction bytes while we skip invalidation.
        std::sync::atomic::fence(Ordering::SeqCst);
        let mask = 1u64 << (pfn & 63);
        if word.load(Ordering::Acquire) & mask == 0 {
            return false;
        }
        if word.fetch_and(!mask, Ordering::AcqRel) & mask != 0 {
            self.page_epochs[pfn & (PAGE_EPOCHS - 1)].fetch_add(1, Ordering::Release);
            self.code_epoch.0.fetch_add(1, Ordering::Release);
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
        std::sync::atomic::fence(Ordering::SeqCst);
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
            self.code_epoch.0.fetch_add(1, Ordering::Release);
        }
        invalidated
    }

    #[inline]
    pub fn page_epoch(&self, pfn: usize) -> u64 {
        self.page_epochs[pfn & (PAGE_EPOCHS - 1)].load(Ordering::Acquire)
    }

    #[inline]
    pub fn code_epoch(&self) -> u64 {
        self.code_epoch.0.load(Ordering::Acquire)
    }

    /// Raw pointer to the monotonic global code-invalidation epoch (for JIT barriers).
    #[inline]
    pub fn code_epoch_ptr(&self) -> *const AtomicU64 {
        &self.code_epoch.0 as *const AtomicU64
    }

    #[inline]
    pub fn ic_all_epoch(&self) -> u64 {
        self.ic_all_epoch.0.load(Ordering::Acquire)
    }

    /// Bumps [`Self::ic_all_epoch`] and [`Self::code_epoch`] (for `IC IALLU`),
    /// returning the new `code_epoch` produced by this bump.
    pub fn bump_ic_all_epoch(&self) -> u64 {
        self.ic_all_epoch.0.fetch_add(1, Ordering::Release);
        self.code_epoch.0.fetch_add(1, Ordering::Release) + 1
    }

    #[inline]
    pub fn excl_index(pa: u64) -> usize {
        ((pa >> 4) as usize) & (EXCL_MONITORS - 1)
    }

    #[inline]
    fn excl_slot(&self, pa: u64) -> &AtomicU64 {
        &self.excl_monitors[Self::excl_index(pa)].epoch
    }

    /// Returns whether any vCPU currently holds a warm `LDXR` reservation on
    /// `excl_monitors[slot_idx]`. Read-only `Shared` MESI hit on LSE fast paths.
    #[inline]
    pub fn excl_has_holders(&self, slot_idx: usize) -> bool {
        self.excl_monitors[slot_idx].holders.load(Ordering::Acquire) != 0
    }

    /// Raw pointer to the global bitmask of vCPUs holding a warm `LDXR` reservation.
    #[inline]
    pub fn excl_active_vcpus_ptr(&self) -> *const AtomicU64 {
        &self.excl_active_vcpus.0 as *const AtomicU64
    }

    /// Marks `vcpu` as holding a warm `LDXR` reservation on `slot_idx` (`SeqCst`).
    /// When `track_global` is `true` (LSE-capable CPU profiles), also sets
    /// `vcpu`'s bit in [`Self::excl_active_vcpus`] so inline JIT LSE fast paths
    /// fall back to the per-slot monitor check.
    #[inline]
    pub fn excl_acquire_holder(&self, slot_idx: usize, vcpu: usize, track_global: bool) {
        let bit = 1u64 << (vcpu & 63);
        self.excl_monitors[slot_idx]
            .holders
            .fetch_or(bit, Ordering::SeqCst);
        if track_global {
            self.excl_active_vcpus
                .0
                .fetch_or(1u64 << (vcpu & 63), Ordering::SeqCst);
        }
    }

    /// Moves `vcpu`'s warm `LDXR` holder bit from `old_slot` to `new_slot`
    /// without touching [`Self::excl_active_vcpus`].
    ///
    /// Safe for Dekker synchronization because `vcpu`'s bit in
    /// `excl_active_vcpus` (when tracked) stays continuously set across the
    /// slot transition, while `new_slot`'s `SeqCst` `fetch_or` pairs with the
    /// caller's `wait_lse_slot`.
    #[inline]
    pub fn excl_switch_holder(&self, old_slot: usize, new_slot: usize, vcpu: usize) {
        debug_assert_ne!(old_slot, new_slot);
        let bit = 1u64 << (vcpu & 63);
        self.excl_monitors[old_slot]
            .holders
            .fetch_and(!bit, Ordering::Release);
        self.excl_monitors[new_slot]
            .holders
            .fetch_or(bit, Ordering::SeqCst);
    }

    /// Clears `vcpu`'s warm `LDXR` holder bit on `slot_idx` (and its bit in
    /// [`Self::excl_active_vcpus`] when `track_global` is `true`).
    #[inline]
    pub fn excl_release_holder(&self, slot_idx: usize, vcpu: usize, track_global: bool) {
        let bit = 1u64 << (vcpu & 63);
        self.excl_monitors[slot_idx]
            .holders
            .fetch_and(!bit, Ordering::Release);
        if track_global {
            self.excl_active_vcpus
                .0
                .fetch_and(!(1u64 << (vcpu & 63)), Ordering::Release);
        }
    }

    /// Reads the current quiescent (even) exclusive-monitor version for the
    /// 16-byte granule containing `pa`.
    #[inline]
    pub fn excl_epoch(&self, pa: u64) -> u64 {
        let slot = self.excl_slot(pa);
        loop {
            let cur = slot.load(Ordering::Acquire);
            if cur & 1 == 0 {
                return cur;
            }
            std::hint::spin_loop();
        }
    }

    /// Atomically locks the 16-byte granule monitor for `pa` iff its version
    /// still matches `expected_even`. Returns `false` if any intervening atomic
    /// write modified the granule (preventing LL/SC ABA).
    #[inline]
    pub fn excl_lock_if_epoch(&self, pa: u64, expected_even: u64) -> bool {
        debug_assert_eq!(expected_even & 1, 0);
        let slot = self.excl_slot(pa);
        loop {
            let cur = slot.load(Ordering::Acquire);
            if cur & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if cur != expected_even {
                return false;
            }
            if slot
                .compare_exchange_weak(
                    expected_even,
                    expected_even | 1,
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Acquires the 16-byte granule monitor lock for `pa` regardless of version,
    /// returning the prior even version for [`Ram::excl_unlock_bump`] or
    /// [`Ram::excl_unlock_unchanged`].
    #[inline]
    pub fn excl_lock_any(&self, pa: u64) -> u64 {
        let slot = self.excl_slot(pa);
        loop {
            let cur = slot.load(Ordering::Acquire);
            if cur & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if slot
                .compare_exchange_weak(cur, cur | 1, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                return cur;
            }
        }
    }

    /// Releases a locked granule monitor with a plain `Release` store and
    /// increments its version so sibling `STXR`s detect intervening writes.
    #[inline]
    pub fn excl_unlock_bump(&self, pa: u64, old_even: u64) {
        debug_assert_eq!(old_even & 1, 0);
        self.excl_slot(pa)
            .store(old_even.wrapping_add(2), Ordering::Release);
    }

    /// Releases a locked granule monitor without bumping its version (e.g. a
    /// failed LSE `CAS` that did not write memory).
    #[inline]
    pub fn excl_unlock_unchanged(&self, pa: u64, old_even: u64) {
        debug_assert_eq!(old_even & 1, 0);
        self.excl_slot(pa).store(old_even, Ordering::Release);
    }

    #[inline]
    pub fn read_u16(&self, pa: u64) -> Option<u16> {
        let offset = self.read_offset(pa, 2)?;
        // SAFETY: bounds checked above; unaligned raw read without aliasing slice refs.
        Some(unsafe { self.ptr.as_ptr().add(offset).cast::<u16>().read_unaligned() }.to_le())
    }

    #[inline]
    pub fn read_u64(&self, pa: u64) -> Option<u64> {
        let offset = self.read_offset(pa, 8)?;
        // SAFETY: bounds checked above; unaligned raw read without aliasing slice refs.
        Some(unsafe { self.ptr.as_ptr().add(offset).cast::<u64>().read_unaligned() }.to_le())
    }

    pub fn read_bytes(&self, pa: u64, dst: &mut [u8]) -> Option<()> {
        let offset = self.read_offset(pa, dst.len())?;
        // SAFETY: the range lies within RAM or within ROM; `dst` does not overlap guest RAM.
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

    /// Reads `len` bytes from `fd` at `file_offset` directly into guest RAM using
    /// a caller-supplied [`crate::io_uring::IoRing`] (with automatic POSIX fallback).
    /// Returns `None` if `[pa, pa + len)` lies outside guest RAM.
    pub fn read_from_fd_with_ring(
        &self,
        ring: &mut crate::io_uring::IoRing,
        pa: u64,
        fd: RawFd,
        file_offset: u64,
        len: usize,
    ) -> Option<Result<()>> {
        let ptr = self.host_range(pa, len)?;
        if len == 0 {
            return Some(Ok(()));
        }
        let seg = [crate::io_uring::IoSegment {
            ptr,
            len,
            file_offset,
        }];
        // SAFETY: `ptr` came from `self.host_range(pa, len)` and `self` outlives this call.
        let res = unsafe { ring.rw_batch(fd, &seg, false) };
        self.invalidate_code_range(pa, len);
        Some(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rom_is_readable_but_never_writable() {
        let ram = Ram::with_rom(0x4000_0000, 8192, 0x1000, 8192).unwrap();
        ram.load_rom(&[7; 4097]).unwrap();
        assert!(ram.load_rom(&[0; 8193]).is_none());
        assert_eq!(ram.read_u16(0x1fff), Some(0x0707));
        assert_eq!(ram.read_u16(0x2fff), None);
        assert_eq!(ram.read_u16(0xfff), None);
        assert!(ram.write_bytes(0x1000, &[0]).is_none());
        assert!(ram.host_range(0x1000, 1).is_none());
        assert!(ram.page_ptr(0x1000).is_none());

        // Page numbers continue after RAM, and convert back both ways.
        assert_eq!(ram.pages(), 4);
        for (pa, pfn) in [(0x4000_1000, 1), (0x1000, 2), (0x2000, 3)] {
            let page = ram.readable_page_ptr(pa).unwrap();
            assert_eq!(ram.pfn(pa), Some(pfn));
            assert_eq!(ram.pfn_of_host_ptr(page), pfn);
            assert_eq!(ram.pa_of_host_ptr(page), pa);
            assert_eq!(ram.page_ptr_by_pfn(pfn), Some(page));
        }
        assert_eq!(ram.pfn(0x3000), None);
        assert_eq!(ram.page_ptr_by_pfn(4), None);
    }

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

    #[test]
    fn excl_monitors_detect_aba_and_respect_erg() {
        let ram = Ram::new(0x4000_0000, 4096).unwrap();
        let pa = 0x4000_0040;
        let same_erg = 0x4000_0048; // same 16-byte ERG
        let other_erg = 0x4000_0050; // next 16-byte ERG

        let e0 = ram.excl_epoch(pa);
        let e_other = ram.excl_epoch(other_erg);
        assert_eq!(e0 & 1, 0);

        // Intervening atomic write in the same 16-byte ERG bumps the version.
        let prev = ram.excl_lock_any(same_erg);
        ram.excl_unlock_bump(same_erg, prev);
        assert!(!ram.excl_lock_if_epoch(pa, e0));
        // Distinct ERG is unaffected.
        assert!(ram.excl_lock_if_epoch(other_erg, e_other));
        ram.excl_unlock_unchanged(other_erg, e_other);
        assert_eq!(ram.excl_epoch(other_erg), e_other);

        // Per-vCPU holder bits gate the LSE fast path independently of epoch updates.
        let pa_idx = Ram::excl_index(pa);
        let other_idx = Ram::excl_index(other_erg);
        assert!(!ram.excl_has_holders(other_idx));
        assert_eq!(ram.excl_active_vcpus.0.load(Ordering::Acquire), 0);

        // LSE-tracked acquire sets both per-slot holders and global excl_active_vcpus.
        ram.excl_acquire_holder(other_idx, 0, true);
        ram.excl_acquire_holder(other_idx, 3, true);
        assert!(ram.excl_has_holders(other_idx));
        assert_eq!(
            ram.excl_active_vcpus.0.load(Ordering::Acquire),
            (1 << 0) | (1 << 3)
        );

        // Slot-to-slot switch moves only per-slot holder bits and preserves excl_active_vcpus.
        ram.excl_switch_holder(other_idx, pa_idx, 0);
        assert!(ram.excl_has_holders(pa_idx));
        assert!(ram.excl_has_holders(other_idx));
        assert_eq!(
            ram.excl_active_vcpus.0.load(Ordering::Acquire),
            (1 << 0) | (1 << 3)
        );
        ram.excl_release_holder(pa_idx, 0, true);
        assert!(!ram.excl_has_holders(pa_idx));
        assert!(ram.excl_has_holders(other_idx));
        assert_eq!(ram.excl_active_vcpus.0.load(Ordering::Acquire), 1 << 3);
        ram.excl_release_holder(other_idx, 3, true);
        assert!(!ram.excl_has_holders(other_idx));
        assert_eq!(ram.excl_active_vcpus.0.load(Ordering::Acquire), 0);

        // Non-LSE profiles (`track_global = false`) update per-slot holders without
        // touching the global `excl_active_vcpus` cache line.
        ram.excl_acquire_holder(other_idx, 2, false);
        assert!(ram.excl_has_holders(other_idx));
        assert_eq!(ram.excl_active_vcpus.0.load(Ordering::Acquire), 0);
        ram.excl_switch_holder(other_idx, pa_idx, 2);
        assert!(!ram.excl_has_holders(other_idx));
        assert!(ram.excl_has_holders(pa_idx));
        assert_eq!(ram.excl_active_vcpus.0.load(Ordering::Acquire), 0);
        ram.excl_release_holder(pa_idx, 2, false);
        assert!(!ram.excl_has_holders(pa_idx));
        assert_eq!(ram.excl_active_vcpus.0.load(Ordering::Acquire), 0);
    }
}
