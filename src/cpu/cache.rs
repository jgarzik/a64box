//! Bounded physical-page cache of decoded A64 instructions.
//!
//! Pages are keyed by physical page frame number (PFN) in a 2-way
//! set-associative table so shared kernel and library code stays decoded
//! across ASID switches without direct-mapped conflict thrashing. Each cached
//! page is marked in [`Ram`]'s atomic code-page bitmap; writes to a marked
//! page clear its bit and bump [`Ram::code_epoch`], and `IC IALLU` bumps
//! [`Ram::ic_all_epoch`], guaranteeing coherence for both self-modifying code
//! and DMA transfers.

use super::decode::{self, Insn};
use super::mmu::Tlb;
use crate::ram::Ram;
use std::sync::Arc;

/// 1024 sets * 2 ways = 2048 4 KiB pages (8 MiB of guest code, 32 MiB hard
/// host-memory cap, allocated lazily).
const CACHE_SETS: usize = 1024;
const INVALID_PFN: usize = usize::MAX;
const INSNS_PER_PAGE: usize = 1024;

struct Slot {
    pfn: usize,
    page_epoch: u64,
    ic_all_epoch: u64,
    insns: Option<Arc<[Insn; INSNS_PER_PAGE]>>,
}

impl Slot {
    fn empty() -> Self {
        Self {
            pfn: INVALID_PFN,
            page_epoch: 0,
            ic_all_epoch: 0,
            insns: None,
        }
    }
}

struct CacheSet {
    ways: [Slot; 2],
    /// Next way to replace on a miss (0 or 1, flipped on every hit/fill).
    victim: u8,
}

impl CacheSet {
    fn empty() -> Self {
        Self {
            ways: [Slot::empty(), Slot::empty()],
            victim: 0,
        }
    }
}

pub struct DecodeCache {
    sets: Box<[CacheSet]>,
}

impl Default for DecodeCache {
    fn default() -> Self {
        Self {
            sets: (0..CACHE_SETS).map(|_| CacheSet::empty()).collect(),
        }
    }
}

#[inline]
fn set_index(pfn: usize) -> usize {
    (pfn ^ (pfn >> 10)) & (CACHE_SETS - 1)
}

impl DecodeCache {
    /// Returns a pointer to the 1024 decoded instructions for the 4 KiB RAM page
    /// at `host_page` together with `(code_epoch, page_epoch)` observed before
    /// reading guest instructions, decoding on a miss or invalidation.
    ///
    /// # Safety
    /// `host_page` must point to a valid 4 KiB page inside `ram`.
    #[inline]
    pub unsafe fn get_or_decode(
        &mut self,
        ram: &Ram,
        tlb: &mut Tlb,
        host_page: *const u8,
    ) -> (*const Insn, u64, u64) {
        let pfn = ram.pfn_of_host_ptr(host_page);
        let idx = set_index(pfn);
        let cur_code = ram.code_epoch();
        let cur_page = ram.page_epoch(pfn);
        let cur_ic = ram.ic_all_epoch();
        let set = &mut self.sets[idx];
        for way in 0..2 {
            let slot = &mut set.ways[way];
            if slot.pfn == pfn
                && slot.page_epoch == cur_page
                && slot.ic_all_epoch == cur_ic
                && ram.is_code_page(pfn)
            {
                set.victim = (way ^ 1) as u8;
                return (slot.insns.as_ref().unwrap().as_ptr(), cur_code, cur_page);
            }
        }
        // SAFETY: forwarded from caller.
        let (arc, code_epoch, page_epoch, _) =
            unsafe { self.refill(ram, tlb, host_page, pfn, idx) };
        (arc.as_ptr(), code_epoch, page_epoch)
    }

    /// Like [`Self::get_or_decode`], returning an [`Arc`] clone of the decoded
    /// page together with `(code_epoch, page_epoch, ic_all_epoch)` suitable for
    /// zero-copy handoff to background JIT compiler threads.
    ///
    /// # Safety
    /// `host_page` must point to a valid 4 KiB page inside `ram`.
    pub unsafe fn get_or_decode_arc(
        &mut self,
        ram: &Ram,
        tlb: &mut Tlb,
        host_page: *const u8,
    ) -> (Arc<[Insn; INSNS_PER_PAGE]>, u64, u64, u64) {
        let pfn = ram.pfn_of_host_ptr(host_page);
        let idx = set_index(pfn);
        let cur_code = ram.code_epoch();
        let cur_page = ram.page_epoch(pfn);
        let cur_ic = ram.ic_all_epoch();
        let set = &mut self.sets[idx];
        for way in 0..2 {
            let slot = &mut set.ways[way];
            if slot.pfn == pfn
                && slot.page_epoch == cur_page
                && slot.ic_all_epoch == cur_ic
                && ram.is_code_page(pfn)
            {
                set.victim = (way ^ 1) as u8;
                return (
                    Arc::clone(slot.insns.as_ref().unwrap()),
                    cur_code,
                    cur_page,
                    cur_ic,
                );
            }
        }
        // SAFETY: forwarded from caller.
        unsafe { self.refill(ram, tlb, host_page, pfn, idx) }
    }

    #[cold]
    unsafe fn refill(
        &mut self,
        ram: &Ram,
        tlb: &mut Tlb,
        host_page: *const u8,
        pfn: usize,
        idx: usize,
    ) -> (Arc<[Insn; INSNS_PER_PAGE]>, u64, u64, u64) {
        // Mark the page and evict any local Write-TLB entry BEFORE sampling the
        // epochs and reading instructions so any concurrent write racing with
        // decode clears the bit and advances `page_epoch` and `code_epoch`.
        ram.mark_code_page(pfn);
        tlb.evict_write_host_page(host_page as *mut u8, pfn);
        let decode_code = ram.code_epoch();
        let decode_page = ram.page_epoch(pfn);
        let decode_ic = ram.ic_all_epoch();
        let set = &mut self.sets[idx];
        // Prefer overwriting an already-matching stale way or an empty way.
        let way = if set.ways[0].pfn == pfn || set.ways[0].pfn == INVALID_PFN {
            0
        } else if set.ways[1].pfn == pfn || set.ways[1].pfn == INVALID_PFN {
            1
        } else {
            set.victim as usize
        };
        set.victim = (way ^ 1) as u8;
        let slot = &mut set.ways[way];
        let need_new = slot.insns.as_mut().and_then(Arc::get_mut).is_none();
        if need_new {
            slot.insns = Some(Arc::new([Insn::Undefined; INSNS_PER_PAGE]));
        }
        let arc = slot.insns.as_mut().unwrap();
        let buf = Arc::get_mut(arc).expect("unique decoded page buffer");
        let words = host_page.cast::<u32>();
        for (i, dst) in buf.iter_mut().enumerate() {
            // SAFETY: `host_page` covers 4096 bytes = 1024 u32 instruction words.
            let word = unsafe { words.add(i).read_unaligned() }.to_le();
            *dst = decode::decode(word);
        }
        slot.pfn = pfn;
        slot.page_epoch = decode_page;
        slot.ic_all_epoch = decode_ic;
        (Arc::clone(arc), decode_code, decode_page, decode_ic)
    }

    /// Drops the cached decoded page for `pfn`, if present.
    #[inline]
    pub fn invalidate_pfn(&mut self, pfn: usize) {
        let set = &mut self.sets[set_index(pfn)];
        for slot in &mut set.ways {
            if slot.pfn == pfn {
                slot.pfn = INVALID_PFN;
            }
        }
    }
}
