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
    /// Indices into every page where [`Insn::Trap`] replaces the instruction.
    traps: Vec<u16>,
}

impl Default for DecodeCache {
    fn default() -> Self {
        Self {
            sets: (0..CACHE_SETS).map(|_| CacheSet::empty()).collect(),
            traps: Vec::new(),
        }
    }
}

#[inline]
fn set_index(pfn: usize) -> usize {
    (pfn ^ (pfn >> 10)) & (CACHE_SETS - 1)
}

impl DecodeCache {
    /// Looks up a valid decoded page in the cache, returning `(ptr, code_epoch, page_epoch)`
    /// if `pfn` is still marked as a tracked code page at the current epochs.
    #[inline]
    pub fn lookup(&mut self, ram: &Ram, pfn: usize) -> Option<(*const Insn, u64, u64)> {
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
                return Some((slot.insns.as_ref().unwrap().as_ptr(), cur_code, cur_page));
            }
        }
        None
    }

    /// Like [`Self::lookup`], returning an [`Arc`] clone of the decoded page
    /// together with `(code_epoch, page_epoch, ic_all_epoch)` suitable for
    /// zero-copy handoff to background JIT compiler threads.
    #[inline]
    pub fn lookup_arc(
        &mut self,
        ram: &Ram,
        pfn: usize,
    ) -> Option<(Arc<[Insn; INSNS_PER_PAGE]>, u64, u64, u64)> {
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
                return Some((
                    Arc::clone(slot.insns.as_ref().unwrap()),
                    cur_code,
                    cur_page,
                    cur_ic,
                ));
            }
        }
        None
    }

    /// Decodes the 4 KiB RAM page at `host_page` into the cache and returns its
    /// [`Arc`] buffer together with `(code_epoch, page_epoch, ic_all_epoch)`
    /// sampled before reading guest instruction words.
    ///
    /// # Safety
    /// - `host_page` must point to a valid 4 KiB page inside `ram` matching `pfn`.
    /// - Caller MUST have already marked `pfn` as a code page and evicted local
    ///   and remote SMP Write-TLB entries (`Cpu::ensure_code_page_marked`) before
    ///   calling `refill`.
    #[cold]
    pub unsafe fn refill(
        &mut self,
        ram: &Ram,
        host_page: *const u8,
        pfn: usize,
    ) -> (Arc<[Insn; INSNS_PER_PAGE]>, u64, u64, u64) {
        let idx = set_index(pfn);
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
        for &index in &self.traps {
            buf[index as usize] = Insn::Trap;
        }
        slot.pfn = pfn;
        slot.page_epoch = decode_page;
        slot.ic_all_epoch = decode_ic;
        (Arc::clone(arc), decode_code, decode_page, decode_ic)
    }

    /// Puts a trap at the page offset of each breakpoint address, and drops
    /// the pages decoded with other traps.
    pub fn set_traps(&mut self, breakpoints: &[u64]) {
        let traps: Vec<u16> = breakpoints
            .iter()
            .map(|address| (address >> 2) as u16 & (INSNS_PER_PAGE as u16 - 1))
            .collect();
        if traps == self.traps {
            return;
        }
        self.traps = traps;
        for slot in self.sets.iter_mut().flat_map(|set| &mut set.ways) {
            slot.pfn = INVALID_PFN;
        }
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
