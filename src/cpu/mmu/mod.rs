//! Stage-one address translation, software TLB, and `Cpu` memory/atomic accessors.
//!
//! Submodules separate the pure-safe stage-one walker (`walk.rs`) and dynamic
//! per-ASID software TLB (`tlb.rs`) from `Cpu`'s ring-fenced RAM pointer and
//! atomic memory primitives (`mod.rs`).

mod tlb;
#[forbid(unsafe_code)]
mod walk;

pub use tlb::Tlb;
pub use walk::{Access, EXTERNAL, Regime};

use super::decode::AtomicOp;
use super::{Cpu, Fault};
use crate::board::Board;
use std::sync::atomic::{
    AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering,
};

/// Atomic 128-bit compare-exchange on a 16-byte-aligned pointer using
/// x86-64 `lock cmpxchg16b`. Returns `Ok(expected)` on match or `Err(actual)`
/// on mismatch.
///
/// # Safety
/// `ptr` must point to 16 writable, 16-byte-aligned bytes of guest RAM and
/// the host must support `cmpxchg16b` (checked at startup by `crate::host`).
#[inline]
pub unsafe fn cas128(ptr: *mut u128, expected: u128, new: u128) -> Result<u128, u128> {
    let mut exp_lo = expected as u64;
    let mut exp_hi = (expected >> 64) as u64;
    let new_lo = new as u64;
    let new_hi = (new >> 64) as u64;
    let success: u8;
    // SAFETY: `rdi` holds `ptr` and `r8` swaps with `rbx` so `rbx` is
    // preserved (LLVM may reserve it) and cannot alias `ptr`.
    unsafe {
        std::arch::asm!(
            "xchg rbx, r8",
            "lock cmpxchg16b [rdi]",
            "xchg rbx, r8",
            "sete {success}",
            in("rdi") ptr,
            inout("r8") new_lo => _,
            inout("rax") exp_lo,
            inout("rdx") exp_hi,
            in("rcx") new_hi,
            success = out(reg_byte) success,
            options(nostack),
        );
    }
    let actual = (exp_lo as u128) | ((exp_hi as u128) << 64);
    if success != 0 {
        Ok(actual)
    } else {
        Err(actual)
    }
}

/// Atomic RCsc load (`LDAR`/`LDAXR`) from an aligned guest RAM pointer (`bytes` in 1,2,4,8,16).
/// Uses `SeqCst` so `STLR` followed by `LDAR` preserves ARMv8 RCsc ordering on x86-64 TSO.
#[inline]
unsafe fn atomic_load_ram(host: *mut u8, bytes: usize) -> u128 {
    // SAFETY: caller ensures `host` is aligned to `bytes` and points into guest RAM.
    unsafe {
        match bytes {
            1 => AtomicU8::from_ptr(host).load(Ordering::SeqCst) as u128,
            2 => AtomicU16::from_ptr(host.cast()).load(Ordering::SeqCst) as u128,
            4 => AtomicU32::from_ptr(host.cast()).load(Ordering::SeqCst) as u128,
            8 => AtomicU64::from_ptr(host.cast()).load(Ordering::SeqCst) as u128,
            16 => match cas128(host.cast(), 0, 0) {
                Ok(v) | Err(v) => v,
            },
            _ => unreachable!(),
        }
    }
}

/// Atomic RCsc release store (`STLR`) to an aligned guest RAM pointer (`bytes` in 1,2,4,8).
/// Uses `SeqCst` (`XCHG` on x86-64) so `STLR; LDAR` cannot reorder through the store buffer.
#[inline]
unsafe fn atomic_store_ram(host: *mut u8, bytes: usize, value: u128) {
    // SAFETY: caller ensures `host` is aligned to `bytes` and points into guest RAM.
    unsafe {
        match bytes {
            1 => AtomicU8::from_ptr(host).store(value as u8, Ordering::SeqCst),
            2 => AtomicU16::from_ptr(host.cast()).store(value as u16, Ordering::SeqCst),
            4 => AtomicU32::from_ptr(host.cast()).store(value as u32, Ordering::SeqCst),
            8 => AtomicU64::from_ptr(host.cast()).store(value as u64, Ordering::SeqCst),
            _ => unreachable!(),
        }
    }
}

/// Atomic compare-exchange on an aligned guest RAM pointer (`bytes` in 1,2,4,8,16).
#[inline]
unsafe fn atomic_cas_ram(host: *mut u8, bytes: usize, expected: u128, new: u128) -> (bool, u128) {
    macro_rules! do_cas {
        ($u:ty, $au:ty) => {
            match (<$au>::from_ptr(host.cast())).compare_exchange(
                expected as $u,
                new as $u,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(v) => (true, v as u128),
                Err(v) => (false, v as u128),
            }
        };
    }
    // SAFETY: caller ensures `host` is aligned to `bytes` and points into guest RAM.
    unsafe {
        match bytes {
            1 => do_cas!(u8, AtomicU8),
            2 => do_cas!(u16, AtomicU16),
            4 => do_cas!(u32, AtomicU32),
            8 => do_cas!(u64, AtomicU64),
            16 => match cas128(host.cast(), expected, new) {
                Ok(v) => (true, v),
                Err(v) => (false, v),
            },
            _ => unreachable!(),
        }
    }
}

/// Atomic read-modify-write on an aligned guest RAM pointer (`bytes` in 1,2,4,8).
#[inline]
unsafe fn atomic_rmw_ram(host: *mut u8, bytes: usize, op: AtomicOp, operand: u64) -> u64 {
    macro_rules! do_rmw {
        ($u:ty, $i:ty, $au:ty, $ai:ty) => {{
            let val = operand as $u;
            let old: $u = match op {
                AtomicOp::Add => (<$au>::from_ptr(host.cast())).fetch_add(val, Ordering::AcqRel),
                AtomicOp::Clr => (<$au>::from_ptr(host.cast())).fetch_and(!val, Ordering::AcqRel),
                AtomicOp::Eor => (<$au>::from_ptr(host.cast())).fetch_xor(val, Ordering::AcqRel),
                AtomicOp::Set => (<$au>::from_ptr(host.cast())).fetch_or(val, Ordering::AcqRel),
                AtomicOp::Smax => {
                    (<$ai>::from_ptr(host.cast())).fetch_max(val as $i, Ordering::AcqRel) as $u
                }
                AtomicOp::Smin => {
                    (<$ai>::from_ptr(host.cast())).fetch_min(val as $i, Ordering::AcqRel) as $u
                }
                AtomicOp::Umax => (<$au>::from_ptr(host.cast())).fetch_max(val, Ordering::AcqRel),
                AtomicOp::Umin => (<$au>::from_ptr(host.cast())).fetch_min(val, Ordering::AcqRel),
                AtomicOp::Swp => (<$au>::from_ptr(host.cast())).swap(val, Ordering::AcqRel),
            };
            old as u64
        }};
    }
    // SAFETY: caller ensures `host` is aligned to `bytes` and points into guest RAM.
    unsafe {
        match bytes {
            1 => do_rmw!(u8, i8, AtomicU8, AtomicI8),
            2 => do_rmw!(u16, i16, AtomicU16, AtomicI16),
            4 => do_rmw!(u32, i32, AtomicU32, AtomicI32),
            8 => do_rmw!(u64, i64, AtomicU64, AtomicI64),
            _ => unreachable!(),
        }
    }
}

fn apply_rmw_value(bytes: usize, op: AtomicOp, old: u64, operand: u64) -> u64 {
    macro_rules! eval {
        ($u:ty, $i:ty) => {{
            let (a, b) = (old as $u, operand as $u);
            (match op {
                AtomicOp::Add => a.wrapping_add(b),
                AtomicOp::Clr => a & !b,
                AtomicOp::Eor => a ^ b,
                AtomicOp::Set => a | b,
                AtomicOp::Smax => (a as $i).max(b as $i) as $u,
                AtomicOp::Smin => (a as $i).min(b as $i) as $u,
                AtomicOp::Umax => a.max(b),
                AtomicOp::Umin => a.min(b),
                AtomicOp::Swp => b,
            }) as u64
        }};
    }
    match bytes {
        1 => eval!(u8, i8),
        2 => eval!(u16, i16),
        4 => eval!(u32, i32),
        8 => eval!(u64, i64),
        _ => unreachable!(),
    }
}

impl Cpu {
    /// Translates without touching the TLB, ignoring `PSTATE.PAN` (as required
    /// for `AT S1E1R/W`, `AT S1E0R/W`, `IC IVAU`, and `DC IVAC`/`CVAC`/`CVAU`/`CIVAC`).
    pub fn walk_ignoring_pan(&self, va: u64, access: Access, user: bool) -> Result<u64, u8> {
        let regime = Regime {
            pan: false,
            ..self.regime
        };
        regime.walk(|pa| self.ram.read_u64(pa), va, access, user)
    }

    /// Resolves `va` to a physical address for VA-based cache maintenance
    /// (`DC CVAC`/`DC CVAU`/`DC CIVAC`/`IC IVAU`), filling the Read-TLB when
    /// permitted by the active regime (including `PAN`) so cache-line loops
    /// avoid redundant page-table walks, and falling back to `walk_ignoring_pan`
    /// without polluting the TLB when `PAN` denies an EL1 read of a user page.
    pub(super) fn cache_maint_pa(
        &mut self,
        board: &Board,
        va: u64,
        user: bool,
    ) -> Result<u64, Fault> {
        if let Some(host) = self.tlb.lookup(va, Access::Read, user) {
            return Ok(self.ram.pa_of_host_ptr(host));
        }
        if let Ok(resolved) = self.resolve(board, va, Access::Read, user) {
            return Ok(match resolved {
                Ok(host) => self.ram.pa_of_host_ptr(host),
                Err(pa) => pa,
            });
        }
        self.walk_ignoring_pan(va, Access::Read, user)
            .map_err(|code| Fault::Abort {
                va,
                code,
                access: Access::Read,
                cache: true,
            })
    }

    fn abort(va: u64, code: u8, access: Access) -> Fault {
        Fault::Abort {
            va,
            code,
            access,
            cache: false,
        }
    }

    /// Resolves `va` to a host pointer for RAM and for reads of ROM, or a
    /// physical address for anything else, filling the TLB on the way.
    #[cold]
    pub(super) fn resolve(
        &mut self,
        board: &Board,
        va: u64,
        access: Access,
        user: bool,
    ) -> Result<Result<*mut u8, u64>, Fault> {
        let mapping = self
            .regime
            .walk_mapping(|pa| self.ram.read_u64(pa), va, access, user)
            .map_err(|code| Self::abort(va, code, access))?;
        self.tlb.counts.misses += 1;
        let page = match access {
            Access::Write => self.ram.page_ptr(mapping.pa),
            _ => self.ram.readable_page_ptr(mapping.pa),
        };
        Ok(match page {
            Some(page) => {
                let pfn = self.ram.pfn_of_host_ptr(page);
                // If this is the first global (`nG=0`) low-half translation since
                // the last full flush, publish `low_has_global` (`SeqCst`) and
                // re-walk once so we never cache a pre-publish PTE while a
                // concurrent ASID-filtered TLBI could skip this vCPU (Dekker-safe).
                if (va >> 55 & 1) == 0 && !mapping.non_global && !self.tlb.low_has_global() {
                    board.set_low_has_global(self.vcpu_index(), true);
                    self.tlb.mark_low_has_global();
                    return self.resolve(board, va, access, user);
                }
                let watched = access != Access::Fetch && self.watches_page(va);
                if !watched && (access != Access::Write || !self.ram.is_code_page(pfn)) {
                    // Never clear `code_pages[pfn]` or insert into the Write-TLB BEFORE the
                    // write lands in RAM (which would race with a concurrent vCPU decoding
                    // stale bytes). Callers invoke `post_ram_write_invalidate` after writing.
                    self.tlb.insert(va, access, user, page, pfn, mapping);
                }
                Ok(page.wrapping_add((va & 4095) as usize))
            }
            None => Err(mapping.pa),
        })
    }

    /// Resolves a data access of `size` bytes within one page. Watchpoints
    /// come after every translation fault, as in the architecture.
    fn resolve_data(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        access: Access,
        user: bool,
    ) -> Result<Result<*mut u8, u64>, Fault> {
        let resolved = self.resolve(board, va, access, user)?;
        self.check_watchpoints(va, size, access, user)?;
        Ok(resolved)
    }

    /// Invalidates cached decode/JIT state for the page containing `host` AFTER a
    /// guest RAM write completes, eliminating the pre-write invalidation race on SMP.
    #[inline]
    fn post_ram_write_invalidate(&mut self, host: *mut u8) {
        let pfn = self.ram.pfn_of_host_ptr(host);
        if self.ram.clear_code_page(pfn) {
            self.decode_cache.invalidate_pfn(pfn);
            self.invalidate_fetch();
        }
    }

    /// Reads `size` bytes from an already-resolved MMIO physical address `pa`.
    /// Verifies every 32-bit chunk decodes before issuing any read so
    /// destructive MMIO reads (`GICC_IAR`, PL011 DR) stay precise.
    #[cold]
    fn mmio_read(&self, board: &Board, va: u64, pa: u64, size: usize) -> Result<u128, Fault> {
        if !(0..size)
            .step_by(4)
            .all(|done| board.decodes(pa + done as u64))
        {
            return Err(Self::abort(va, EXTERNAL, Access::Read));
        }
        let vcpu = self.vcpu_index();
        (0..size)
            .step_by(4)
            .try_fold(0u128, |value, done| {
                let width = (size - done).min(4);
                let part =
                    board.read(vcpu, pa + done as u64, width)? & (u64::MAX >> (64 - 8 * width));
                Some(value | (part as u128) << (8 * done))
            })
            .ok_or(Self::abort(va, EXTERNAL, Access::Read))
    }

    /// Writes `size` bytes to an already-resolved MMIO physical address `pa`.
    #[cold]
    fn mmio_write(
        &mut self,
        board: &Board,
        va: u64,
        pa: u64,
        size: usize,
        value: u128,
    ) -> Result<(), Fault> {
        if !(0..size)
            .step_by(4)
            .all(|done| board.decodes(pa + done as u64))
        {
            return Err(Self::abort(va, EXTERNAL, Access::Write));
        }
        let vcpu = self.vcpu_index();
        let res = (0..size)
            .step_by(4)
            .try_for_each(|done| {
                let part = (value >> (8 * done)) as u32 as u64;
                board.write(vcpu, pa + done as u64, (size - done).min(4), part)
            })
            .ok_or(Self::abort(va, EXTERNAL, Access::Write));
        // An MMIO write (such as VirtIO notify) may DMA into RAM and
        // invalidate code pages; wipe fetch/L1 only if `code_epoch` moved.
        self.sync_code_epoch();
        res
    }

    #[cold]
    fn load_slow(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<u128, Fault> {
        let room = 4096 - (va & 4095) as usize;
        if size > room {
            self.probe_read_range(board, va, size, user)?;
            let low = self.load_slow(board, va, room, user)?;
            let high = self.load_slow(board, va.wrapping_add(room as u64), size - room, user)?;
            return Ok(low | high << (8 * room));
        }
        match self.resolve_data(board, va, size, Access::Read, user)? {
            Ok(host) => {
                let mut bytes = [0; 16];
                // SAFETY: `host` points into a RAM page with `size` bytes left.
                unsafe { std::ptr::copy_nonoverlapping(host, bytes.as_mut_ptr(), size) };
                Ok(u128::from_le_bytes(bytes))
            }
            Err(pa) => self.mmio_read(board, va, pa, size),
        }
    }

    #[cold]
    fn store_slow(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        value: u128,
        user: bool,
    ) -> Result<(), Fault> {
        let room = 4096 - (va & 4095) as usize;
        if size > room {
            // Fault on either page (translation or unmapped external address)
            // before writing to either.
            self.probe_write_range(board, va, size, user)?;
            self.store_slow(board, va, room, value, user)?;
            return self.store_slow(
                board,
                va.wrapping_add(room as u64),
                size - room,
                value >> (8 * room),
                user,
            );
        }
        match self.resolve_data(board, va, size, Access::Write, user)? {
            Ok(host) => {
                // SAFETY: `host` points into a RAM page with `size` bytes left.
                unsafe { std::ptr::copy_nonoverlapping(value.to_le_bytes().as_ptr(), host, size) };
                self.post_ram_write_invalidate(host);
                Ok(())
            }
            Err(pa) => self.mmio_write(board, va, pa, size, value),
        }
    }

    /// Checks that an intra-page range `[va, va + size)` is accessible (RAM or
    /// fully decoded MMIO) without triggering any device side effects.
    fn probe_page(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        access: Access,
        user: bool,
    ) -> Result<(), Fault> {
        if self.tlb.lookup(va, access, user).is_some() {
            return Ok(());
        }
        match self.resolve_data(board, va, size, access, user)? {
            Ok(_) => Ok(()),
            Err(pa)
                if (0..size)
                    .step_by(4)
                    .all(|done| board.decodes(pa + done as u64))
                    && board.decodes(pa + (size - 1) as u64) =>
            {
                Ok(())
            }
            Err(_) => Err(Self::abort(va, EXTERNAL, access)),
        }
    }

    fn probe_range(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        access: Access,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!(size > 0 && size <= 4096);
        let room = 4096 - (va & 4095) as usize;
        let first = size.min(room);
        self.probe_page(board, va, first, access, user)?;
        if size > room {
            self.probe_page(
                board,
                va.wrapping_add(room as u64),
                size - room,
                access,
                user,
            )?;
        }
        Ok(())
    }

    /// Checks every page touched by a contiguous read of `size` bytes (1..=4096)
    /// in ascending address order without triggering any MMIO read side effects.
    pub(super) fn probe_read_range(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        self.probe_range(board, va, size, Access::Read, user)
    }

    /// Zeroes an aligned, intra-page RAM block `[va, va + size)` (for `DC ZVA`,
    /// which raises an Alignment Fault `0x21` on Device/ROM memory).
    pub(super) fn zero_ram_block(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!((va & 4095) as usize + size <= 4096);
        if let Some(host) = self.tlb.lookup(va, Access::Write, user) {
            // SAFETY: Write-TLB hits point to non-code, non-watched writable RAM
            // with at least `size` bytes remaining in the 4 KiB page.
            unsafe { std::ptr::write_bytes(host, 0, size) };
            return Ok(());
        }
        match self.resolve_data(board, va, size, Access::Write, user)? {
            Ok(host) => {
                // SAFETY: `host` points into a writable RAM page with `size` bytes left.
                unsafe { std::ptr::write_bytes(host, 0, size) };
                self.post_ram_write_invalidate(host);
                Ok(())
            }
            Err(_) => Err(Self::abort(va, 0x21, Access::Write)),
        }
    }

    /// Reads `dst.len()` contiguous bytes (composed of `elem_bytes`-wide elements,
    /// `elem_bytes` in `{1, 2, 4, 8}`) with a single TLB lookup on intra-page RAM
    /// hits, falling back to element-width loads for cross-page/MMIO/watched accesses.
    pub(super) fn load_bytes(
        &mut self,
        board: &Board,
        va: u64,
        dst: &mut [u8],
        elem_bytes: usize,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!(matches!(elem_bytes, 1 | 2 | 4 | 8));
        debug_assert!(dst.len().is_multiple_of(elem_bytes));
        if (va & 4095) as usize + dst.len() <= 4096
            && let Some(host) = self.tlb.lookup(va, Access::Read, user)
        {
            // SAFETY: Read-TLB hits cover the entire 4 KiB RAM/ROM page and
            // are never installed for watched pages.
            unsafe { std::ptr::copy_nonoverlapping(host, dst.as_mut_ptr(), dst.len()) };
            return Ok(());
        }
        self.probe_read_range(board, va, dst.len(), user)?;
        for (i, chunk) in dst.chunks_exact_mut(elem_bytes).enumerate() {
            let val = self.load(
                board,
                va.wrapping_add((i * elem_bytes) as u64),
                elem_bytes,
                user,
            )?;
            chunk.copy_from_slice(&val.to_le_bytes()[..elem_bytes]);
        }
        Ok(())
    }

    /// Writes `src.len()` contiguous bytes (composed of `elem_bytes`-wide elements,
    /// `elem_bytes` in `{1, 2, 4, 8}`) with a single TLB lookup on intra-page RAM
    /// hits, falling back to element-width stores for cross-page/MMIO/code/watched accesses.
    pub(super) fn store_bytes(
        &mut self,
        board: &Board,
        va: u64,
        src: &[u8],
        elem_bytes: usize,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!(matches!(elem_bytes, 1 | 2 | 4 | 8));
        debug_assert!(src.len().is_multiple_of(elem_bytes));
        if (va & 4095) as usize + src.len() <= 4096
            && let Some(host) = self.tlb.lookup(va, Access::Write, user)
        {
            // SAFETY: Write-TLB hits cover the entire 4 KiB writable RAM page
            // and are never installed for code or watched pages.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), host, src.len()) };
            return Ok(());
        }
        self.probe_write_range(board, va, src.len(), user)?;
        for (i, chunk) in src.chunks_exact(elem_bytes).enumerate() {
            let mut buf = [0u8; 16];
            buf[..elem_bytes].copy_from_slice(chunk);
            self.store(
                board,
                va.wrapping_add((i * elem_bytes) as u64),
                elem_bytes,
                u128::from_le_bytes(buf),
                user,
            )?;
        }
        Ok(())
    }

    /// Checks every page touched by a contiguous write of `size` bytes
    /// (1..=4096) in ascending address order so a fault reports the lowest
    /// faulting address and writes nothing before aborting.
    pub(super) fn probe_write_range(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        self.probe_range(board, va, size, Access::Write, user)
    }

    /// Loads `size` bytes, at most 16, little-endian.
    #[inline]
    pub fn load(&mut self, board: &Board, va: u64, size: usize, user: bool) -> Result<u128, Fault> {
        debug_assert!(matches!(size, 1 | 2 | 4 | 8 | 16));
        if (va & 4095) as usize + size <= 4096
            && let Some(host) = self.tlb.lookup(va, Access::Read, user)
        {
            // SAFETY: a TLB hit maps the whole page and the access stays in it.
            return Ok(unsafe {
                match size {
                    8 => host.cast::<u64>().read_unaligned() as u128,
                    4 => host.cast::<u32>().read_unaligned() as u128,
                    1 => host.read() as u128,
                    2 => host.cast::<u16>().read_unaligned() as u128,
                    _ => host.cast::<u128>().read_unaligned(),
                }
            });
        }
        self.load_slow(board, va, size, user)
    }

    /// Stores the low `size` bytes of `value`, at most 16, little-endian.
    #[inline]
    pub fn store(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        value: u128,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!(matches!(size, 1 | 2 | 4 | 8 | 16));
        if (va & 4095) as usize + size <= 4096
            && let Some(host) = self.tlb.lookup(va, Access::Write, user)
        {
            // SAFETY: a TLB hit maps the whole page and the access stays in it.
            unsafe {
                match size {
                    8 => host.cast::<u64>().write_unaligned(value as u64),
                    4 => host.cast::<u32>().write_unaligned(value as u32),
                    1 => host.write(value as u8),
                    2 => host.cast::<u16>().write_unaligned(value as u16),
                    _ => host.cast::<u128>().write_unaligned(value),
                }
            }
            return Ok(());
        }
        self.store_slow(board, va, size, value, user)
    }

    /// Executes an atomic RAM write under the asymmetric Dekker LSE/LDXR guard,
    /// bumping the 16-byte ERG monitor when any vCPU holds an `LDXR` reservation
    /// and invalidating code pages on a Write-TLB miss. `op` returns `(wrote, result)`.
    fn with_lse_ram_write<R>(
        &mut self,
        board: &Board,
        host: *mut u8,
        tlb_hit: bool,
        op: impl FnOnce() -> (bool, R),
    ) -> R {
        let pa = self.ram.pa_of_host_ptr(host);
        let slot_idx = crate::ram::Ram::excl_index(pa);
        let vcpu = self.vcpu_index();
        board.enter_lse(vcpu, slot_idx);
        let (wrote, res) = if !self.ram.excl_has_holders(slot_idx) {
            let out = op();
            board.exit_lse(vcpu);
            out
        } else {
            board.exit_lse(vcpu);
            let old_epoch = self.ram.excl_lock_any(pa);
            let out = op();
            if out.0 {
                self.ram.excl_unlock_bump(pa, old_epoch);
            } else {
                self.ram.excl_unlock_unchanged(pa, old_epoch);
            }
            out
        };
        if wrote && !tlb_hit {
            self.post_ram_write_invalidate(host);
        }
        res
    }

    /// Aligned atomic acquire load (`bytes` in 1,2,4,8,16), returning `(value, pa)`.
    #[inline]
    pub fn atomic_load(
        &mut self,
        board: &Board,
        va: u64,
        bytes: usize,
        user: bool,
    ) -> Result<(u128, u64), Fault> {
        debug_assert!(matches!(bytes, 1 | 2 | 4 | 8 | 16) && va.is_multiple_of(bytes as u64));
        if let Some(host) = self.tlb.lookup(va, Access::Read, user) {
            // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
            let value = unsafe { atomic_load_ram(host, bytes) };
            return Ok((value, self.ram.pa_of_host_ptr(host)));
        }
        match self.resolve_data(board, va, bytes, Access::Read, user)? {
            Ok(host) => {
                // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                let value = unsafe { atomic_load_ram(host, bytes) };
                Ok((value, self.ram.pa_of_host_ptr(host)))
            }
            Err(pa) => {
                let value = self.mmio_read(board, va, pa, bytes)?;
                Ok((value, pa))
            }
        }
    }

    /// Ensures this vCPU's warm `LDXR` holder bit is published on `slot_idx`
    /// and any pre-existing fast-path LSE on `slot_idx` has drained (Dekker-safe).
    /// Zero overhead on repeated `LDXR`s to the same 16-byte ERG.
    #[inline]
    fn ensure_excl_holder(&mut self, board: &Board, slot_idx: usize) {
        if self.excl_held_slot != Some(slot_idx) {
            self.switch_excl_holder(board, slot_idx);
        }
    }

    #[cold]
    fn switch_excl_holder(&mut self, board: &Board, slot_idx: usize) {
        let vcpu = self.vcpu_index();
        if let Some(old) = self.excl_held_slot.replace(slot_idx) {
            self.ram.excl_switch_holder(old, slot_idx, vcpu);
        } else {
            self.ram
                .excl_acquire_holder(slot_idx, vcpu, self.profile.has_lse());
        }
        board.wait_lse_slot(vcpu, slot_idx);
    }

    /// Aligned exclusive load (`LDXR`/`LDAXR`/`LDXP`/`LDAXP`), returning
    /// `(value, pa, excl_epoch)` sampled consistently against the per-granule
    /// exclusive version monitor so intervening ABA writes invalidate `STXR`.
    pub fn atomic_load_exclusive(
        &mut self,
        board: &Board,
        va: u64,
        bytes: usize,
        user: bool,
    ) -> Result<(u128, u64, u64), Fault> {
        debug_assert!(matches!(bytes, 1 | 2 | 4 | 8 | 16) && va.is_multiple_of(bytes as u64));
        let host = if let Some(host) = self.tlb.lookup(va, Access::Read, user) {
            Ok(host)
        } else {
            self.resolve_data(board, va, bytes, Access::Read, user)?
        };
        match host {
            Ok(host) => {
                let pa = self.ram.pa_of_host_ptr(host);
                self.ensure_excl_holder(board, crate::ram::Ram::excl_index(pa));
                loop {
                    let epoch = self.ram.excl_epoch(pa);
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    let value = unsafe { atomic_load_ram(host, bytes) };
                    if self.ram.excl_epoch(pa) == epoch {
                        return Ok((value, pa, epoch));
                    }
                }
            }
            Err(pa) => {
                self.ensure_excl_holder(board, crate::ram::Ram::excl_index(pa));
                let epoch = self.ram.excl_epoch(pa);
                let value = self.mmio_read(board, va, pa, bytes)?;
                Ok((value, pa, epoch))
            }
        }
    }

    /// Aligned atomic release store (`bytes` in 1,2,4,8).
    pub fn atomic_store_release(
        &mut self,
        board: &Board,
        va: u64,
        bytes: usize,
        value: u128,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!(matches!(bytes, 1 | 2 | 4 | 8) && va.is_multiple_of(bytes as u64));
        let (host, tlb_hit) = if let Some(host) = self.tlb.lookup(va, Access::Write, user) {
            (Ok(host), true)
        } else {
            (
                self.resolve_data(board, va, bytes, Access::Write, user)?,
                false,
            )
        };
        match host {
            Ok(host) => {
                self.with_lse_ram_write(board, host, tlb_hit, || {
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    unsafe { atomic_store_ram(host, bytes, value) };
                    (true, ())
                });
                Ok(())
            }
            Err(pa) => {
                self.mmio_write(board, va, pa, bytes, value)?;
                std::sync::atomic::fence(Ordering::SeqCst);
                Ok(())
            }
        }
    }

    /// The store of a store-exclusive whose monitor `mon` was taken. Returns
    /// whether it succeeded. A watchpoint stops before the instruction, so it
    /// puts the monitor back, or the store would fail when it resumes.
    pub(super) fn store_exclusive(
        &mut self,
        board: &Board,
        mon: super::Exclusive,
        value: u128,
    ) -> Result<bool, Fault> {
        let expected = Some((mon.pa, mon.epoch));
        let bytes = usize::from(mon.bytes);
        let result = self.atomic_cas(board, mon.va, bytes, expected, mon.value, value);
        if matches!(result, Err(Fault::Watchpoint(_))) {
            self.exclusive = Some(mon);
        }
        result.map(|(stored, _)| stored)
    }

    /// Aligned atomic compare-exchange (`bytes` in 1,2,4,8,16). When `exclusive`
    /// is `Some((pa, epoch))` (`STXR`/`STXP`), fails without modifying memory if
    /// `va` now maps elsewhere or if any intervening atomic write bumped the
    /// 16-byte granule monitor (preventing ABA). Returns `(succeeded, prior_value)`.
    pub fn atomic_cas(
        &mut self,
        board: &Board,
        va: u64,
        bytes: usize,
        exclusive: Option<(u64, u64)>,
        expected: u128,
        new: u128,
    ) -> Result<(bool, u128), Fault> {
        debug_assert!(matches!(bytes, 1 | 2 | 4 | 8 | 16) && va.is_multiple_of(bytes as u64));
        let user = self.el == 0;
        let (host, tlb_hit) = if let Some(host) = self.tlb.lookup(va, Access::Write, user) {
            (Ok(host), true)
        } else {
            let resolved = self.resolve_data(board, va, bytes, Access::Write, user)?;
            if exclusive.is_none() {
                self.check_watchpoints(va, bytes, Access::Read, user)?;
            }
            (resolved, false)
        };
        match host {
            Ok(host) => {
                if let Some((want_pa, want_epoch)) = exclusive {
                    let pa = self.ram.pa_of_host_ptr(host);
                    if want_pa != pa || !self.ram.excl_lock_if_epoch(pa, want_epoch) {
                        return Ok((false, expected));
                    }
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    let res = unsafe { atomic_cas_ram(host, bytes, expected, new) };
                    if res.0 {
                        self.ram.excl_unlock_bump(pa, want_epoch);
                        if !tlb_hit {
                            self.post_ram_write_invalidate(host);
                        }
                    } else {
                        self.ram.excl_unlock_unchanged(pa, want_epoch);
                    }
                    Ok(res)
                } else {
                    Ok(self.with_lse_ram_write(board, host, tlb_hit, || {
                        // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                        let res = unsafe { atomic_cas_ram(host, bytes, expected, new) };
                        (res.0, res)
                    }))
                }
            }
            Err(pa) => {
                if exclusive.is_some_and(|(want, _)| want != pa) {
                    return Ok((false, expected));
                }
                if let Some((_, want_epoch)) = exclusive {
                    if self.ram.excl_epoch(pa) != want_epoch {
                        return Ok((false, expected));
                    }
                    self.mmio_write(board, va, pa, bytes, new)?;
                    let cur = self.ram.excl_lock_any(pa);
                    self.ram.excl_unlock_bump(pa, cur);
                    Ok((true, expected))
                } else {
                    let cur = self.mmio_read(board, va, pa, bytes)?;
                    if cur == expected {
                        self.mmio_write(board, va, pa, bytes, new)?;
                        std::sync::atomic::fence(Ordering::SeqCst);
                        Ok((true, cur))
                    } else {
                        std::sync::atomic::fence(Ordering::SeqCst);
                        Ok((false, cur))
                    }
                }
            }
        }
    }

    /// Aligned atomic read-modify-write (`bytes` in 1,2,4,8) for ARMv8.1 LSE
    /// `LD<op>`/`ST<op>`/`SWP`, returning the zero-extended old value.
    pub fn atomic_rmw(
        &mut self,
        board: &Board,
        va: u64,
        bytes: usize,
        op: AtomicOp,
        operand: u64,
    ) -> Result<u64, Fault> {
        debug_assert!(matches!(bytes, 1 | 2 | 4 | 8) && va.is_multiple_of(bytes as u64));
        let user = self.el == 0;
        let (host, tlb_hit) = if let Some(host) = self.tlb.lookup(va, Access::Write, user) {
            (Ok(host), true)
        } else {
            let resolved = self.resolve_data(board, va, bytes, Access::Write, user)?;
            self.check_watchpoints(va, bytes, Access::Read, user)?;
            (resolved, false)
        };
        match host {
            Ok(host) => Ok(self.with_lse_ram_write(board, host, tlb_hit, || {
                // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                (true, unsafe { atomic_rmw_ram(host, bytes, op, operand) })
            })),
            Err(pa) => {
                let old = self.mmio_read(board, va, pa, bytes)? as u64;
                let new = apply_rmw_value(bytes, op, old, operand);
                self.mmio_write(board, va, pa, bytes, new as u128)?;
                std::sync::atomic::fence(Ordering::SeqCst);
                Ok(old)
            }
        }
    }

    /// Fetches the raw 32-bit instruction word at `self.pc` (used on cold
    /// trace and unimplemented-instruction reporting paths).
    #[cold]
    pub fn fetch_word(&mut self, board: &Board) -> Result<u32, Fault> {
        let (pc, user) = (self.pc, self.el == 0);
        if let Some(host) = self.tlb.lookup(pc, Access::Fetch, user) {
            // SAFETY: the PC is 4-byte aligned, so the word lies in the page.
            return Ok(unsafe { host.cast::<u32>().read_unaligned() });
        }
        match self.resolve(board, pc, Access::Fetch, user)? {
            // SAFETY: as above.
            Ok(host) => Ok(unsafe { host.cast::<u32>().read_unaligned() }),
            Err(pa) => board
                .read(self.vcpu_index(), pa, 4)
                .map(|word| word as u32)
                .ok_or(Self::abort(pc, EXTERNAL, Access::Fetch)),
        }
    }

    /// Resolves the fetch page for `self.pc`, populating the decode cache and
    /// `self.fetch_page` cursor for RAM pages or returning a directly decoded
    /// instruction for rare non-RAM fetches.
    #[cold]
    pub(super) fn fetch_insn_slow(&mut self, board: &Board) -> Result<super::decode::Insn, Fault> {
        let (pc, user) = (self.pc, self.el == 0);
        let page_va = pc & !4095;
        let host_page = if let Some(host) = self.tlb.lookup(page_va, Access::Fetch, user) {
            Ok(host)
        } else {
            match self.resolve(board, pc, Access::Fetch, user)? {
                Ok(host) => Ok(host.wrapping_sub((pc & 4095) as usize)),
                Err(pa) => Err(pa),
            }
        };
        match host_page {
            Ok(page) => {
                // SAFETY: `page` is a 4 KiB page pointer inside `self.ram`.
                let (insns, code_epoch, _) = unsafe { self.decode_page(board, page) };
                self.fetch_page = super::FetchPage {
                    va: page_va,
                    user,
                    code_epoch,
                    insns,
                };
                // SAFETY: `insns` holds 1024 decoded instructions for this 4 KiB page.
                Ok(unsafe { *insns.add(((pc & 4095) >> 2) as usize) })
            }
            Err(pa) => {
                let word = board
                    .read(self.vcpu_index(), pa, 4)
                    .map(|word| word as u32)
                    .ok_or(Self::abort(pc, EXTERNAL, Access::Fetch))?;
                Ok(super::decode::decode(word))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::tlb::{DIRTY_LIST_CAP, MIN_SLOTS, SETS};
    use super::walk::{
        ACCESS_FLAG, ADDRESS_SIZE, EXTERNAL_WALK, Mapping, PERMISSION, SCTLR_WXN, TRANSLATION,
    };
    use super::*;
    use std::collections::HashMap;

    const VALID: u64 = 1 << 10 | 3;

    fn mapping(shift: u8, non_global: bool, user_access: bool) -> Mapping {
        Mapping {
            pa: 0,
            shift,
            non_global,
            user_access,
        }
    }

    fn regime() -> Regime {
        // 39-bit regions, 4 KiB granule, tables at 0x1000 and 0x9000.
        Regime {
            sctlr: 1,
            tcr: 25 | 25 << 16,
            ttbr: [0x1000, 0x9000],
            pan: false,
        }
    }

    fn walk(
        tables: &HashMap<u64, u64>,
        regime: &Regime,
        va: u64,
        access: Access,
        user: bool,
    ) -> Result<u64, u8> {
        // Table memory spans 0x1000 to 0xc000 and reads as zero by default.
        let read = |pa| {
            (0x1000..0xc000)
                .contains(&pa)
                .then(|| *tables.get(&pa).unwrap_or(&0))
        };
        regime.walk(read, va, access, user)
    }

    fn map(tables: &mut HashMap<u64, u64>, leaf: u64) {
        tables.insert(0x1000, 0x2000 | 3);
        tables.insert(0x2000, 0x3000 | 3);
        tables.insert(0x3000 + 8, leaf);
    }

    #[test]
    fn flat_when_disabled() {
        let regime = Regime::default();
        let tables = HashMap::new();
        assert_eq!(
            walk(&tables, &regime, 0x1234, Access::Fetch, false),
            Ok(0x1234)
        );
        assert_eq!(
            walk(&tables, &regime, 1 << 40, Access::Read, false),
            Err(ADDRESS_SIZE)
        );
    }

    #[test]
    fn pages_blocks_and_faults() {
        let mut tables = HashMap::new();
        let regime = regime();
        map(&mut tables, 0x8000_0000 | VALID);
        assert_eq!(
            walk(&tables, &regime, 0x1abc, Access::Read, false),
            Ok(0x8000_0abc)
        );
        assert_eq!(
            walk(&tables, &regime, 0x2000, Access::Read, false),
            Err(TRANSLATION | 3)
        );
        assert_eq!(
            walk(&tables, &regime, 1 << 30, Access::Read, false),
            Err(TRANSLATION | 1)
        );
        assert_eq!(
            walk(&tables, &regime, 1 << 39, Access::Read, false),
            Err(TRANSLATION)
        );
        // A 2 MiB block at level 2.
        tables.insert(0x2000 + 8, 0x4020_0000 | 1 << 10 | 1);
        assert_eq!(
            walk(&tables, &regime, 0x21_2345, Access::Read, false),
            Ok(0x4021_2345)
        );
        // The access flag and reserved level-3 descriptors.
        map(&mut tables, 0x8000_0000 | 3);
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Read, false),
            Err(ACCESS_FLAG | 3)
        );
        map(&mut tables, 0x8000_0000 | 1 << 10 | 1);
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Read, false),
            Err(TRANSLATION | 3)
        );
        // A table outside RAM.
        tables.insert(0x1000, 0x10_0000 | 3);
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Read, false),
            Err(EXTERNAL_WALK | 2)
        );
    }

    #[test]
    fn large_granules_and_partial_roots() {
        for (page, tg0, tg1) in [(14, 2, 1), (16, 1, 3)] {
            let block = 2 * page - 3;
            for high in [false, true] {
                let mut regime = regime();
                regime.tcr = 32 | tg0 << 14 | 32 << 16 | tg1 << 30;
                // Both 32-bit regions start at L2 with a short root.
                regime.ttbr = [0x8400, 0x8800];
                let root = regime.ttbr[high as usize];
                let base = if high { u64::MAX << 32 } else { 0 };
                let va = base | 1 << block | ((2 << page) - 1);
                let tables =
                    HashMap::from([(root + 8, 0x1_0000 | 3), (0x1_0008, 0x2_0000 | VALID)]);
                let leaf = regime
                    .walk_mapping(|pa| tables.get(&pa).copied(), va, Access::Read, false)
                    .unwrap();
                assert_eq!(leaf.shift, page);
                assert_eq!(leaf.pa, 0x2_0000 + (1 << page) - 1);
                let desc = 0x4000_0000 | 1 << 10 | 1;
                let leaf = regime
                    .walk_mapping(|_| Some(desc), va, Access::Read, false)
                    .unwrap();
                assert_eq!(leaf.shift, block);
                assert_eq!(leaf.pa, 0x4000_0000 + (2 << page) - 1);

                // Without LPA/LPA2 these granules cannot map L1 blocks.
                regime.tcr = 20 | tg0 << 14 | 20 << 16 | tg1 << 30;
                assert_eq!(
                    regime.walk(|_| Some(desc), va, Access::Read, false),
                    Err(TRANSLATION | 1)
                );
            }
        }
    }

    #[test]
    fn tlbi_covers_every_slice_of_large_pages_and_blocks() {
        for shift in [14, 16, 25, 29] {
            let mut tlb = Tlb::default();
            let mut page = [0u8; 4096];
            let next = 1 << shift;
            for va in [next - 4096, next] {
                tlb.insert(
                    va,
                    Access::Read,
                    false,
                    page.as_mut_ptr(),
                    0,
                    mapping(shift, true, false),
                );
            }
            assert!(tlb.flush_page(0, None));
            assert!(tlb.lookup(next - 4096, Access::Read, false).is_none());
            assert!(tlb.lookup(next, Access::Read, false).is_some());
        }
    }

    #[test]
    fn permissions() {
        let mut tables = HashMap::new();
        let regime = regime();
        let check = |tables: &HashMap<u64, u64>, access, user| {
            walk(tables, &regime, 0x1000, access, user).is_ok()
        };
        // Kernel read-write, no EL0 access.
        map(&mut tables, 0x8000_0000 | VALID);
        assert!(check(&tables, Access::Write, false) && check(&tables, Access::Fetch, false));
        assert!(!check(&tables, Access::Read, true));
        // EL0 read-write: EL1 may not execute it.
        map(&mut tables, 0x8000_0000 | VALID | 1 << 6);
        assert!(check(&tables, Access::Write, true) && check(&tables, Access::Fetch, true));
        assert!(check(&tables, Access::Write, false) && !check(&tables, Access::Fetch, false));
        // Read-only for both, UXN and PXN.
        map(&mut tables, 0x8000_0000 | VALID | 3 << 6 | 3 << 53);
        assert!(check(&tables, Access::Read, true) && !check(&tables, Access::Write, true));
        assert!(!check(&tables, Access::Write, false));
        assert!(!check(&tables, Access::Fetch, true) && !check(&tables, Access::Fetch, false));
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Write, true),
            Err(PERMISSION | 3)
        );
        // Table-level limits: read-only and no EL0 access.
        map(&mut tables, 0x8000_0000 | VALID | 1 << 6);
        tables.insert(0x1000, 0x2000 | 3 | 3 << 61);
        assert!(!check(&tables, Access::Read, true) && !check(&tables, Access::Write, false));
        // WXN removes execute from writable pages.
        map(&mut tables, 0x8000_0000 | VALID);
        let strict = Regime {
            sctlr: 1 | SCTLR_WXN,
            ..regime
        };
        assert!(walk(&tables, &strict, 0x1000, Access::Fetch, false).is_err());
    }

    #[test]
    fn upper_region_and_tagged_addresses() {
        let mut tables = HashMap::new();
        let mut regime = regime();
        tables.insert(0x9000 + 511 * 8, 0xa000 | 3);
        tables.insert(0xa000 + 511 * 8, 0xb000 | 3);
        tables.insert(0xb000 + 511 * 8, 0x5000_0000 | VALID);
        let va = 0xffff_ffff_ffff_f123;
        assert_eq!(
            walk(&tables, &regime, va, Access::Read, false),
            Ok(0x5000_0123)
        );
        let tagged = va & !(0xff << 56) | 0xab << 56;
        assert_eq!(
            walk(&tables, &regime, tagged, Access::Read, false),
            Err(TRANSLATION)
        );
        regime.tcr |= 1 << 38;
        assert_eq!(
            walk(&tables, &regime, tagged, Access::Read, false),
            Ok(0x5000_0123)
        );
        regime.tcr |= 1 << 23;
        assert_eq!(
            walk(&tables, &regime, va, Access::Read, false),
            Err(TRANSLATION)
        );
    }

    #[test]
    fn asid_selection() {
        let mut regime = regime();
        regime.ttbr = [0x1234 << 48, 0xabcd << 48];
        assert_eq!(regime.asid(), 0x34);
        regime.tcr |= 1 << 36;
        assert_eq!(regime.asid(), 0x1234);
        regime.tcr |= 1 << 22;
        assert_eq!(regime.asid(), 0xabcd);
    }

    #[test]
    fn tlb_sets_survive_switches() {
        let mut tlb = Tlb::default();
        let mut page = [0u8; 4096];
        tlb.insert(
            0x7000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, false),
        );
        assert!(tlb.lookup(0x7008, Access::Read, false).is_some());
        assert!(tlb.lookup(0x7008, Access::Write, false).is_none());
        assert!(tlb.lookup(0x7008, Access::Read, true).is_none());
        assert!(!tlb.switch(5));
        assert_ne!(tlb.current_set(), 0);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_none());
        assert!(!tlb.switch(0));
        assert_eq!(tlb.current_set(), 0);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_some());
        // Filling all remaining unused ASID sets does not recycle; the next miss does.
        for asid in 10..(10 + (SETS as u16) - 2) {
            assert!(!tlb.switch(asid));
        }
        assert!(tlb.switch(100));
        assert!(!tlb.switch(0));
        tlb.flush_page(0x7000, None);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_none());
        // Pages cached from a block go together, whichever page is named,
        // and tag bits do not hide an entry.
        tlb.insert(
            0x20_3000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(21, true, false),
        );
        tlb.insert(
            0x40_3000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, false),
        );
        tlb.insert(
            0x7700_0000_0060_0000,
            Access::Write,
            true,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        tlb.flush_page(0x3f_f000, None);
        assert!(tlb.lookup(0x20_3000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x40_3000, Access::Read, false).is_some());
        tlb.flush_page(0x60_0000, None);
        assert!(
            tlb.lookup(0x7700_0000_0060_0000, Access::Write, true)
                .is_none()
        );
        tlb.insert(
            0x4000_5000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(30, true, false),
        );
        tlb.flush_page(0x7fff_f000, None);
        assert!(tlb.lookup(0x4000_5000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x40_3000, Access::Read, false).is_some());
        // A block cached elsewhere does not widen an invalidation here.
        tlb.insert(
            0x1_0020_1000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, false),
        );
        tlb.insert(
            0x1_0020_2000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, false),
        );
        tlb.insert(
            0x1_8020_0000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(21, true, false),
        );
        tlb.flush_page(0x1_0020_1000, None);
        assert!(tlb.lookup(0x1_0020_1000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x1_0020_2000, Access::Read, false).is_some());
        // More address spaces than sets: the LRU set is recycled.
        tlb.insert(
            0x7000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, false),
        );
        for asid in 10..(10 + SETS as u16 + 10) {
            tlb.switch(asid);
        }
        tlb.switch(0);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_none());
    }

    #[test]
    fn global_kernel_entries_survive_switches_and_asid_scoped_flushes() {
        let mut tlb = Tlb::default();
        let mut page = [0u8; 4096];
        let kva = 0xffff_8000_8000_1000;
        let uva = 0x0000_0000_0040_1000;
        // Global kernel entry in TTBR1 and user entries in ASID 1 and ASID 2.
        tlb.switch(1);
        tlb.insert(
            kva,
            Access::Fetch,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, false, false),
        );
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        tlb.switch(2);
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        // Cycling through > SETS ASIDs keeps global kernel translations intact.
        for asid in 100..(100 + SETS as u16 * 2) {
            tlb.switch(asid);
            assert!(tlb.lookup(kva, Access::Fetch, false).is_some());
        }
        // ASID-scoped page flush drops only the named ASID, not another ASID.
        tlb.switch(1);
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        tlb.switch(2);
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        tlb.flush_page(uva, Some(1));
        assert!(tlb.lookup(uva, Access::Read, true).is_some());
        tlb.switch(1);
        assert!(tlb.lookup(uva, Access::Read, true).is_none());
        // Non-global TTBR1 entry (KPTI) is isolated per ASID and survives switching back.
        tlb.insert(
            kva,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, false),
        );
        tlb.switch(2);
        assert!(tlb.lookup(kva, Access::Read, false).is_none());
        tlb.switch(1);
        assert!(tlb.lookup(kva, Access::Read, false).is_some());
    }

    #[test]
    fn pan_blocks_el1_access_to_user_pages_and_flushes_el1_data_tlb() {
        let mut tables = HashMap::new();
        // L1 -> L2 -> L3: VA 0x1000 user RW (AP=0b01 -> bit 6), VA 0x2000 kernel-only RW (AP=0b00).
        tables.insert(0x1000, 0x2000 | 3);
        tables.insert(0x2000, 0x3000 | 3);
        tables.insert(0x3000 + 8, 0x10_1000 | VALID | 1 << 6);
        tables.insert(0x3000 + 16, 0x10_2000 | VALID);
        let mut regime = regime();
        // With PAN=0, EL1 can read/write user pages.
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Read, false),
            Ok(0x10_1000)
        );
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Write, false),
            Ok(0x10_1000)
        );
        // With PAN=1, EL1 Read/Write on user page faults with L3 PERMISSION (0x0f),
        // while unprivileged (EL0 / LDTR / STTR) and kernel-only pages remain allowed.
        regime.pan = true;
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Read, false),
            Err(PERMISSION | 3)
        );
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Write, false),
            Err(PERMISSION | 3)
        );
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Read, true),
            Ok(0x10_1000)
        );
        assert_eq!(
            walk(&tables, &regime, 0x1000, Access::Write, true),
            Ok(0x10_1000)
        );
        assert_eq!(
            walk(&tables, &regime, 0x2000, Access::Read, false),
            Ok(0x10_2000)
        );
        assert_eq!(
            walk(&tables, &regime, 0x2000, Access::Write, false),
            Ok(0x10_2000)
        );

        // TLB selective flush: if no user page was cached by EL1, EL1 data entries stay warm.
        let mut tlb = Tlb::default();
        let mut page = [0u8; 4096];
        tlb.insert(
            0x2000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, false, false),
        );
        tlb.insert(
            0x3000,
            Access::Fetch,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, false, false),
        );
        tlb.insert(
            0x1000,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        tlb.flush_el1_data_if_needed();
        assert!(tlb.lookup(0x2000, Access::Read, false).is_some());
        assert!(tlb.lookup(0x3000, Access::Fetch, false).is_some());
        assert!(tlb.lookup(0x1000, Access::Read, true).is_some());

        // Once EL1 caches a user page (under PAN=0), enabling PAN clears EL1 R/W
        // while keeping EL1 Fetch and EL0/LDTR slots warm.
        tlb.insert(
            0x1000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            mapping(12, true, true),
        );
        tlb.flush_el1_data_if_needed();
        assert!(tlb.lookup(0x1000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x2000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x3000, Access::Fetch, false).is_some());
        assert!(tlb.lookup(0x1000, Access::Read, true).is_some());
    }

    #[test]
    fn tcr_out_of_range_tsz_ips_and_el0_execute_only() {
        let mut tables = HashMap::new();
        map(&mut tables, 0x8000_0000 | VALID);

        // Out-of-range T0SZ (< 16 or > 39) must raise a level-0 translation fault.
        for bad_tsz in [0u64, 15, 40, 63] {
            let r = Regime {
                sctlr: 1,
                tcr: bad_tsz | (25 << 16) | (2 << 32),
                ttbr: [0x1000, 0x9000],
                pan: false,
            };
            assert_eq!(
                walk(&tables, &r, 0x1000, Access::Read, false),
                Err(TRANSLATION)
            );
        }

        // TCR.IPS = 0 (32-bit) must raise an Address Size fault on PA >= 4 GiB.
        map(&mut tables, 0x1_0000_0000 | VALID);
        let r32 = Regime {
            sctlr: 1,
            tcr: 25 | (25 << 16), // IPS = 0 (32-bit)
            ttbr: [0x1000, 0x9000],
            pan: false,
        };
        assert_eq!(
            walk(&tables, &r32, 0x1000, Access::Read, false),
            Err(ADDRESS_SIZE | 3)
        );

        // AP[2:1] = 0b00 with UXN = 0 permits EL0 execute-only (Arm ARM Table D8-40).
        map(&mut tables, 0x8000_0000 | VALID);
        let r40 = Regime {
            sctlr: 1,
            tcr: 25 | (25 << 16) | (2 << 32),
            ttbr: [0x1000, 0x9000],
            pan: false,
        };
        assert!(walk(&tables, &r40, 0x1000, Access::Fetch, true).is_ok());
        assert_eq!(
            walk(&tables, &r40, 0x1000, Access::Read, true),
            Err(PERMISSION | 3)
        );
    }

    #[test]
    fn multi_chunk_mmio_and_dc_zva_abort_precisely() {
        let ram = std::sync::Arc::new(crate::ram::Ram::new(0x4000_0000, 1 << 16).unwrap());
        let board = Board::with_devices(
            std::sync::Arc::clone(&ram),
            crate::dev::gic::Version::V2,
            1,
            crate::board::Devices {
                mmio: vec![crate::dev::VirtioDev::Rng(Default::default())],
                ..Default::default()
            },
        );
        let mut cpu = Cpu::new(ram, 0x4000_0000, 0);
        // 8-byte store straddling the end of VirtIO slot 0 (0x0a00_0000..0x0a00_0200)
        // must abort with EXTERNAL without mutating any device register.
        assert_eq!(
            cpu.store(&board, 0x0a00_01fc, 8, 0x1234_5678_9abc_def0, false),
            Err(Fault::Abort {
                va: 0x0a00_01fc,
                code: EXTERNAL,
                access: Access::Write,
                cache: false,
            })
        );
        // Unaligned multi-byte SIMD probes straddling the end of VirtIO slot 0
        // (0x0a00_01ff..0x0a00_0201) must also abort upfront with EXTERNAL.
        assert_eq!(
            cpu.probe_read_range(&board, 0x0a00_01ff, 2, false),
            Err(Fault::Abort {
                va: 0x0a00_01ff,
                code: EXTERNAL,
                access: Access::Read,
                cache: false,
            })
        );
        assert_eq!(
            cpu.probe_write_range(&board, 0x0a00_01ff, 2, false),
            Err(Fault::Abort {
                va: 0x0a00_01ff,
                code: EXTERNAL,
                access: Access::Write,
                cache: false,
            })
        );
        // DC ZVA targeting Device MMIO must raise Alignment Fault (0x21).
        assert_eq!(
            cpu.zero_ram_block(&board, 0x0a00_0000, 64, false),
            Err(Fault::Abort {
                va: 0x0a00_0000,
                code: 0x21,
                access: Access::Write,
                cache: false,
            })
        );
    }

    #[test]
    fn dynamic_tlb_grows_preserves_entries_and_shrinks_on_recycle() {
        let mut tlb = Tlb::new(16384);
        assert_eq!(tlb.masks[0], (MIN_SLOTS - 1) << 4);
        let mut backing = vec![0u8; 4096];
        let base_ptr = backing.as_mut_ptr();

        // Populate a non-conflicting probe entry at page 0, then trigger >= MIN_SLOTS/4
        // conflict evictions on other slots so `pending_grow` queues a 2x resize.
        tlb.insert(
            0x0000_0000,
            Access::Read,
            true,
            base_ptr,
            0,
            mapping(12, true, true),
        );
        for i in 1..=(MIN_SLOTS / 4 + 2) {
            let va1 = (i as u64) << 12;
            let va2 = ((i + MIN_SLOTS) as u64) << 12;
            tlb.insert(
                va1,
                Access::Read,
                true,
                base_ptr,
                i,
                mapping(12, true, true),
            );
            tlb.insert(
                va2,
                Access::Read,
                true,
                base_ptr,
                i,
                mapping(12, true, true),
            );
        }
        assert_ne!(
            tlb.pending_grow & 1,
            0,
            "conflict evictions must queue grow"
        );
        tlb.service_pending_grow();
        assert_eq!(tlb.masks[0], (MIN_SLOTS * 2 - 1) << 4);
        // Previously inserted entries must survive the re-hashing grow.
        assert_eq!(tlb.lookup(0x0000_0000, Access::Read, true), Some(base_ptr));
        assert_eq!(
            tlb.lookup(((1 + MIN_SLOTS) as u64) << 12, Access::Read, true),
            Some(base_ptr)
        );

        // Switching across `SETS` distinct ASIDs recycles ASID 0's oversized set
        // and shrinks it back to `MIN_SLOTS`.
        for asid in 1..=(SETS as u16) {
            tlb.switch(asid);
        }
        assert_eq!(tlb.masks[0], (MIN_SLOTS - 1) << 4);

        // Wide block flush (2 MiB) works cleanly across small (`MIN_SLOTS`) tables.
        tlb.insert(
            0x0020_3000,
            Access::Read,
            true,
            base_ptr,
            3,
            mapping(21, true, true),
        );
        assert!(tlb.flush_page(0x0020_0000, Some(SETS as u16)));
        assert_eq!(tlb.lookup(0x0020_3000, Access::Read, true), None);
    }

    #[test]
    fn sparse_dirty_tracking_clears_flushes_grows_and_evicts_exact() {
        let mut tlb = Tlb::new(16384);
        let mut backing = vec![0u8; 8192];
        let p0 = backing.as_mut_ptr();
        let p1 = unsafe { p0.add(4096) };

        // 1. Sparse mode (<= DIRTY_LIST_CAP): populate EL1 Read/Write/Fetch + EL0 Read/Write.
        for i in 0..8u64 {
            let va = 0x0001_0000 + (i << 12);
            tlb.insert(va, Access::Read, false, p0, 0, mapping(12, true, true));
            tlb.insert(va, Access::Write, false, p0, 0, mapping(12, true, true));
            tlb.insert(va, Access::Fetch, false, p0, 0, mapping(12, true, false));
            tlb.insert(va, Access::Read, true, p1, 1, mapping(12, true, true));
            tlb.insert(va, Access::Write, true, p1, 1, mapping(12, true, true));
        }
        // `evict_write_host_page(p0, 0)` must clear EL1 Write(p0) while keeping EL0 Write(p1) & Reads.
        tlb.evict_write_host_page(p0, 0);
        assert_eq!(tlb.lookup(0x0001_0000, Access::Write, false), None);
        assert_eq!(tlb.lookup(0x0001_0000, Access::Read, false), Some(p0));
        assert_eq!(tlb.lookup(0x0001_0000, Access::Write, true), Some(p1));

        // `flush_el1_data_if_needed()` must clear EL1 Read/Write while keeping EL1 Fetch & EL0 entries.
        tlb.flush_el1_data_if_needed();
        assert_eq!(tlb.lookup(0x0001_0000, Access::Read, false), None);
        assert_eq!(tlb.lookup(0x0001_0000, Access::Fetch, false), Some(p0));
        assert_eq!(tlb.lookup(0x0001_0000, Access::Read, true), Some(p1));

        // Sparse wide flush (2 MiB) clears target 2 MiB region and leaves distant pages intact.
        tlb.insert(
            0x0040_2000,
            Access::Read,
            true,
            p1,
            1,
            mapping(21, true, true),
        );
        tlb.insert(
            0x0080_2000,
            Access::Read,
            true,
            p1,
            1,
            mapping(12, true, true),
        );
        assert!(tlb.flush_page(0x0040_0000, Some(0)));
        assert_eq!(tlb.lookup(0x0040_2000, Access::Read, true), None);
        assert_eq!(tlb.lookup(0x0080_2000, Access::Read, true), Some(p1));

        // Sparse `flush_asid(0)` must clear every populated entry via the sparse dirty list.
        assert!(tlb.flush_asid(0));
        assert_eq!(tlb.lookup(0x0001_0000, Access::Fetch, false), None);
        assert_eq!(tlb.lookup(0x0001_0000, Access::Read, true), None);
        assert_eq!(tlb.lookup(0x0080_2000, Access::Read, true), None);

        // 2. Overflow mode (> DIRTY_LIST_CAP): populate >128 distinct slots, verify
        //    per-kind fallback in `clear_el1_data`, `evict_write_host_page`, and `clear`.
        for i in 0..200u64 {
            let va = 0x0010_0000 + (i << 12);
            tlb.insert(va, Access::Read, false, p0, 0, mapping(12, true, true));
            tlb.insert(va, Access::Write, true, p1, 1, mapping(12, true, true));
        }
        assert!(
            tlb.sets[tlb.current].low.as_ref().unwrap().dirty_len as usize > DIRTY_LIST_CAP,
            "200+ distinct inserts must transition into overflow per-kind mode"
        );
        tlb.evict_write_host_page(p1, 1);
        assert_eq!(tlb.lookup(0x0010_0000, Access::Write, true), None);
        assert_eq!(tlb.lookup(0x0010_0000, Access::Read, false), Some(p0));

        tlb.flush_el1_data_if_needed();
        assert_eq!(tlb.lookup(0x0010_0000, Access::Read, false), None);

        // Re-populate and verify full `flush_all` resets `dirty_kinds` and `dirty_len` to 0.
        tlb.insert(
            0x0020_0000,
            Access::Read,
            true,
            p1,
            1,
            mapping(12, true, true),
        );
        tlb.flush();
        let low = tlb.sets[tlb.current].low.as_ref().unwrap();
        assert_eq!(low.dirty_kinds, 0);
        assert_eq!(low.dirty_len, 0);
        assert_eq!(tlb.lookup(0x0020_0000, Access::Read, true), None);

        // 3. Resize (`service_pending_grow`) preserves `dirty_idx` and `dirty_kinds`
        //    so subsequent sparse `flush_asid` clears every re-hashed entry cleanly.
        for i in 1..=(MIN_SLOTS / 4 + 2) {
            let va1 = (i as u64) << 12;
            let va2 = ((i + MIN_SLOTS) as u64) << 12;
            tlb.insert(va1, Access::Read, true, p1, 1, mapping(12, true, true));
            tlb.insert(va2, Access::Read, true, p1, 1, mapping(12, true, true));
        }
        assert_ne!(
            tlb.pending_grow & 1,
            0,
            "conflict evictions must queue grow"
        );
        tlb.service_pending_grow();
        assert_eq!(tlb.masks[0], (MIN_SLOTS * 2 - 1) << 4);
        {
            let low = tlb.sets[tlb.current].low.as_ref().unwrap();
            assert_eq!(low.dirty_kinds, 1 << (Access::Read as u8 + 3));
            assert!(
                low.dirty_len as usize <= DIRTY_LIST_CAP && low.dirty_len > 0,
                "resized table with <= 128 live entries must retain sparse dirty list"
            );
        }
        assert!(tlb.flush_asid(0));
        for i in 1..=(MIN_SLOTS / 4 + 2) {
            let va2 = ((i + MIN_SLOTS) as u64) << 12;
            assert_eq!(tlb.lookup(va2, Access::Read, true), None);
        }
    }
}
