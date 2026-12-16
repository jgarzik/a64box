//! Per-vCPU JIT L1 cache, software return-stack buffer, and hotness counters.

use super::cache::ENTRY_TIER2_BIT;
use super::lift::Compiler;
use super::t1::T1Compiler;
use super::{JitFn, JitMode, TBI_PAGE_MASK, code_addr_to_fn, debug_flags};

/// Per-vCPU direct-mapped L1 block cache (zero atomics, O(1) epoch-counter flush).
/// Laid out `#[repr(C)]` so JIT epilogues probe it inline for tail-call chaining.
/// Each 16-byte slot packs `(va: u64, meta: u32, rx_off: u32)` where `rx_off` is
/// the byte offset from `WxArena::rx`, fitting 4 slots per 64-byte cache line.
pub const L1_SLOTS: usize = 65536;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct L1Slot {
    pub va: u64,
    /// Packed `(epoch << 16) | (asid_slot << 8) | (flags as u32)`
    /// (16-bit invalidation epoch, 8-bit TLB ASID set index, 8-bit context flags).
    pub meta: u32,
    /// Byte offset from `JitL1::rx_base` (or `u32::MAX` when empty).
    pub rx_off: u32,
}

const _: () = {
    assert!(L1_SLOTS.is_power_of_two());
    assert!(((L1_SLOTS - 1) << 4) <= i32::MAX as usize);
    assert!(std::mem::size_of::<L1Slot>() == 16);
    assert!(std::mem::offset_of!(L1Slot, va) == 0);
    assert!(std::mem::offset_of!(L1Slot, meta) == 8);
    assert!(std::mem::offset_of!(L1Slot, rx_off) == 12);
};

#[inline]
pub(super) fn l1_slot_index(va: u64) -> usize {
    (((va >> 2) ^ (va >> 18)) as usize) & (L1_SLOTS - 1)
}

#[inline]
fn page_bloom_hashes(va: u64) -> (usize, usize) {
    // Mask off top-byte TBI tag so tagged VAs hash identically to TLBI VAE1.
    let vpn = (va & TBI_PAGE_MASK) >> 12;
    let h1 = (vpn as usize) & 4095;
    let h2 = ((vpn.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize) & 4095;
    (h1, h2)
}

#[repr(C)]
pub struct JitL1 {
    /// Cached raw pointer to `slots.as_ptr()` for single-load JIT inline lookup.
    pub ptr: *const L1Slot,
    /// Base address of `WxArena::rx` so 32-bit slot offsets resolve in 1 add.
    pub rx_base: u64,
    /// Current `(epoch << 16) | (asid_slot << 8)` (`epoch` in `1..=65535`).
    pub epoch_shifted: u32,
    slots: Box<[L1Slot]>,
    /// Out-of-line 2-hash 4096-bit Bloom filter of pages inserted since the last
    /// flush, keeping 512 bytes of cold filter state off `JitState`'s hot lines.
    pages: Box<[u64; 64]>,
}

const _: () = {
    assert!(std::mem::offset_of!(JitL1, ptr) == 0);
    assert!(std::mem::offset_of!(JitL1, rx_base) == 8);
    assert!(std::mem::offset_of!(JitL1, epoch_shifted) == 16);
};

impl Default for JitL1 {
    fn default() -> Self {
        let slots = vec![
            L1Slot {
                va: 1,
                meta: 0,
                rx_off: u32::MAX,
            };
            L1_SLOTS
        ]
        .into_boxed_slice();
        let ptr = slots.as_ptr();
        Self {
            ptr,
            rx_base: 0,
            epoch_shifted: 1 << 16,
            slots,
            pages: Box::new([0; 64]),
        }
    }
}

impl JitL1 {
    #[inline]
    pub fn epoch(&self) -> u32 {
        self.epoch_shifted >> 16
    }

    /// Switches the active TLB ASID slot tag in O(1) without invalidating other
    /// slots' cached translations (preserves both kernel and user entries across
    /// KPTI and context switches).
    #[inline]
    pub fn set_asid_slot(&mut self, slot: u8) {
        self.epoch_shifted = (self.epoch_shifted & 0xffff_0000) | ((slot as u32) << 8);
    }

    #[inline]
    pub fn may_contain_page(&self, va: u64) -> bool {
        let (h1, h2) = page_bloom_hashes(va);
        (self.pages[h1 >> 6] & (1u64 << (h1 & 63))) != 0
            && (self.pages[h2 >> 6] & (1u64 << (h2 & 63))) != 0
    }

    /// Invalidates only `JitL1` entries belonging to `va`'s 4 KiB page.
    /// Because `l1_slot_index(va) = ((va >> 2) ^ (va >> 18)) & 65535` fixes bits
    /// 15..10 across a 4 KiB page, all entries for that page reside in a single
    /// contiguous 1,024-slot window, preserving the other 64,512 hot entries.
    #[inline]
    pub fn invalidate_page(&mut self, va: u64) {
        if !self.may_contain_page(va) {
            return;
        }
        let page_va = va & TBI_PAGE_MASK;
        let window = ((((va >> 12) ^ (va >> 28)) as usize) & 63) << 10;
        for slot in &mut self.slots[window..window + 1024] {
            if (slot.va & TBI_PAGE_MASK) == page_va {
                slot.meta = 0;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn reset_slots(&mut self, asid_bits: u32) {
        for slot in &mut self.slots {
            slot.meta = 0;
        }
        self.epoch_shifted = (1 << 16) | asid_bits;
    }

    #[inline]
    pub fn invalidate(&mut self) {
        let asid_bits = self.epoch_shifted & 0x0000_ff00;
        let next_epoch = self.epoch_shifted.wrapping_add(1 << 16) & 0xffff_0000;
        if next_epoch == 0 {
            self.reset_slots(asid_bits);
        } else {
            self.epoch_shifted = next_epoch | asid_bits;
        }
        self.pages.fill(0);
    }

    #[inline]
    pub fn lookup(&self, va: u64, flags: u8) -> Option<(JitFn, u8)> {
        let slot = &self.slots[l1_slot_index(va)];
        let want = self.epoch_shifted | (flags as u32);
        if slot.va == va && slot.meta == want {
            let tier = if slot.rx_off & ENTRY_TIER2_BIT != 0 {
                2
            } else {
                1
            };
            let off = (slot.rx_off & !ENTRY_TIER2_BIT) as usize;
            let addr = (self.rx_base as usize) + off;
            // SAFETY: `rx_base + off` was stored from a valid `JitFn` in `Self::insert`.
            Some((unsafe { code_addr_to_fn(addr) }, tier))
        } else {
            None
        }
    }

    #[inline]
    pub fn insert(&mut self, va: u64, flags: u8, rx_base: usize, func: JitFn, tier: u8) {
        if self.rx_base == 0 {
            self.rx_base = rx_base as u64;
        }
        debug_assert_eq!(self.rx_base, rx_base as u64);
        let off = (func as usize) - rx_base;
        debug_assert!(off < (ENTRY_TIER2_BIT as usize));
        let tag = if tier >= 2 { ENTRY_TIER2_BIT } else { 0 };
        let idx = l1_slot_index(va);
        let slot = &mut self.slots[idx];
        slot.va = va;
        slot.meta = self.epoch_shifted | (flags as u32);
        slot.rx_off = (off as u32) | tag;
        let (h1, h2) = page_bloom_hashes(va);
        self.pages[h1 >> 6] |= 1u64 << (h1 & 63);
        self.pages[h2 >> 6] |= 1u64 << (h2 & 63);
    }
}

const JIT_THRESHOLD: u16 = 64;
const T1_THRESHOLD: u16 = 16;
pub(super) const T2_PROMOTE_WRAPS: u16 = 16;
pub(super) const HOT_SLOTS: usize = 16384;
pub const T1_HITS_SLOTS: usize = 4096;
pub const RSB_SLOTS: usize = 16;

/// One 16-byte entry in the per-vCPU L1d-resident Software Return Stack Buffer.
/// Shares the exact `(epoch << 16) | (asid_slot << 8) | flags` `meta` tag with
/// [`L1Slot`] so epoch invalidations and ASID switches automatically invalidate
/// stale RSB entries in O(1).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RsbEntry {
    pub ret_va: u64,
    pub meta: u32,
    pub rx_off: u32,
}

const _: () = {
    assert!(RSB_SLOTS.is_power_of_two());
    assert!(std::mem::size_of::<RsbEntry>() == 16);
    assert!(std::mem::offset_of!(RsbEntry, ret_va) == 0);
    assert!(std::mem::offset_of!(RsbEntry, meta) == 8);
    assert!(std::mem::offset_of!(RsbEntry, rx_off) == 12);
};

/// Per-vCPU JIT dispatch state: L1 cache, software RSB, hotness counters, and
/// reusable compilers.
#[repr(C)]
pub struct JitState {
    pub l1: JitL1,
    pub rsb_top: u32,
    _rsb_pad: u32,
    pub rsb: [RsbEntry; RSB_SLOTS],
    pub code_epoch: u64,
    pub reclaim_epoch: u64,
    /// Scratch return slot populated by `PreserveAll` cold-helper trampolines
    /// (since Cranelift's `CallConv::PreserveAll` is void-return).
    pub helper_ret: u64,
    /// Active `&Board` pointer saved by `enter_t1` so cold T1 trampolines can
    /// reload it on demand without pinning `r13` across T1 execution.
    pub board_ptr: usize,
    /// Direct-mapped exact-tagged hotness counters: each `u64` packs
    /// `(va & !0xffff) | (count as u64)`, pairing with the 14-bit index
    /// `(va >> 2) & 0x3fff` to match all 62 bits of aligned `va`.
    hot: Box<[u64]>,
    compiler: Option<Box<Compiler>>,
    t1_compiler: Option<Box<T1Compiler>>,
    /// Inline 4 KiB per-vCPU hit counters ticked at promotable T1 block entries
    /// (`add byte ptr [cpu + OFF_T1_HITS + slot], 16`) for deterministic
    /// T1 → T2 promotion with zero pointer chase and zero overhead in T2.
    pub t1_hits: [u8; T1_HITS_SLOTS],
    pub mode: JitMode,
    pub no_t1: bool,
}

impl Default for JitState {
    fn default() -> Self {
        let dbg = debug_flags();
        Self {
            l1: JitL1::default(),
            rsb_top: 0,
            _rsb_pad: 0,
            rsb: [RsbEntry {
                ret_va: 1,
                meta: 0,
                rx_off: u32::MAX,
            }; RSB_SLOTS],
            code_epoch: 0,
            reclaim_epoch: 0,
            helper_ret: 0,
            board_ptr: 0,
            hot: vec![0u64; HOT_SLOTS].into_boxed_slice(),
            compiler: None,
            t1_compiler: None,
            t1_hits: [0u8; T1_HITS_SLOTS],
            mode: dbg.jit_mode,
            no_t1: dbg.no_t1,
        }
    }
}

impl JitState {
    /// Invalidates all per-vCPU `JitL1` and `RSB` entries on `va`'s 4 KiB page.
    #[inline]
    pub fn invalidate_page(&mut self, va: u64) {
        self.l1.invalidate_page(va);
        let page_va = va & TBI_PAGE_MASK;
        for entry in &mut self.rsb {
            if (entry.ret_va & TBI_PAGE_MASK) == page_va {
                entry.meta = 0;
            }
        }
    }
    /// Increments the hotness counter for `va` and returns `true` when it
    /// reaches `JIT_THRESHOLD` (resetting the counter afterwards).
    #[inline]
    pub fn bump_hot(&mut self, va: u64) -> bool {
        self.bump_hot_at(va, JIT_THRESHOLD)
    }

    /// Increments the warm counter for `va` and returns `true` at `T1_THRESHOLD`.
    #[inline]
    pub fn bump_t1_hot(&mut self, va: u64) -> bool {
        self.bump_hot_at(va, T1_THRESHOLD)
    }

    #[inline]
    pub(super) fn bump_hot_at(&mut self, va: u64, threshold: u16) -> bool {
        let idx = ((va >> 2) as usize) & (HOT_SLOTS - 1);
        let tag = va & !0xffff;
        let slot = self.hot[idx];
        let c = if (slot & !0xffff) == tag {
            ((slot & 0xffff) as u16).saturating_add(1)
        } else {
            1
        };
        if c >= threshold {
            self.hot[idx] = 0;
            true
        } else {
            self.hot[idx] = tag | (c as u64);
            false
        }
    }

    #[inline]
    pub fn compiler(&mut self) -> &mut Compiler {
        self.compiler.get_or_insert_with(Box::default)
    }

    #[inline]
    pub fn t1_compiler(&mut self) -> &mut T1Compiler {
        self.t1_compiler.get_or_insert_with(Box::default)
    }
}
