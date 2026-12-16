//! Stage-one address translation and the software TLB.
//!
//! The TLB keeps one set of direct-mapped tables per recently used ASID, so
//! an address-space switch selects a set rather than flushing. A hit costs
//! one tag compare and one add: each entry holds the difference between the
//! host address of the page and its guest virtual address. Only RAM pages
//! are cached; device pages always take the slow path.

use super::decode::AtomicOp;
use super::{Cpu, Fault};
use crate::board::Board;
use std::sync::atomic::{
    AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Access {
    Read,
    Write,
    Fetch,
}

const MIN_SLOTS: usize = 256;
const MAX_SLOTS: usize = 8192;
const SETS: usize = 32;
const KINDS: usize = 6;
/// Stride of `Tlb::tables` per address-space half (padded to a power of two so
/// EL1 computes `(high << 6) + kind * 8` without a multiply).
const HALF_TABLE_STRIDE: usize = 8;
const EMPTY: u64 = 1;
const EMPTY_ENTRY: Entry = Entry {
    tag: EMPTY,
    addend: 0,
};

#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    /// Virtual page address, or `EMPTY`, which no page address equals.
    tag: u64,
    /// Host page address minus virtual page address.
    addend: usize,
}

const DIRTY_LIST_CAP: usize = 128;

/// Dynamically sized direct-mapped TLB table (power-of-two `MIN_SLOTS..=MAX_SLOTS`
/// entries per access kind). Starts compact (`24 KiB` at `MIN_SLOTS = 256`) so
/// short-lived ASIDs and boot flushes stay in L1 cache, and doubles on conflict
/// pressure up to `MAX_SLOTS = 8192` (`768 KiB`) for large working sets.
///
/// Tracks a per-kind dirty bitmask (`dirty_kinds`) and up to [`DIRTY_LIST_CAP`]
/// populated slot indices (`dirty_idx`) so `clear()`, wide `flush_range()`,
/// `clear_el1_data()`, and `evict_write_host_page()` run in O(K) instead of
/// sweeping up to 768 KiB of clean slots.
struct TlbTable {
    entries: Box<[Entry]>,
    slots: usize,
    dirty_idx: Box<[u16; DIRTY_LIST_CAP]>,
    evictions: u32,
    dirty_kinds: u8,
    /// Number of recorded slot indices in `dirty_idx`, or `DIRTY_LIST_CAP + 1`
    /// when the sparse log overflowed and full per-kind scans are required.
    dirty_len: u8,
}

const _: () = {
    assert!(MAX_SLOTS * KINDS <= u16::MAX as usize);
};

impl TlbTable {
    fn new(slots: usize) -> Self {
        Self {
            entries: vec![EMPTY_ENTRY; slots * KINDS].into_boxed_slice(),
            slots,
            dirty_idx: Box::new([0; DIRTY_LIST_CAP]),
            evictions: 0,
            dirty_kinds: 0,
            dirty_len: 0,
        }
    }

    #[inline]
    fn byte_mask(&self) -> usize {
        (self.slots - 1) << 4
    }

    #[inline]
    fn record_dirty(&mut self, kind: usize, slot_idx: usize, was_empty: bool) {
        self.dirty_kinds |= 1u8 << kind;
        if was_empty {
            let len = self.dirty_len as usize;
            if len < DIRTY_LIST_CAP {
                self.dirty_idx[len] = slot_idx as u16;
                self.dirty_len = (len + 1) as u8;
            } else {
                self.dirty_len = (DIRTY_LIST_CAP + 1) as u8;
            }
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.dirty_kinds != 0 {
            let len = self.dirty_len as usize;
            if len <= DIRTY_LIST_CAP {
                for &idx in &self.dirty_idx[..len] {
                    self.entries[idx as usize].tag = EMPTY;
                }
            } else {
                let mut kinds = self.dirty_kinds;
                while kinds != 0 {
                    let kind = kinds.trailing_zeros() as usize;
                    kinds &= kinds - 1;
                    let base = kind * self.slots;
                    self.entries[base..base + self.slots].fill(EMPTY_ENTRY);
                }
            }
            self.dirty_kinds = 0;
            self.dirty_len = 0;
        }
        self.evictions = 0;
    }

    /// Doubles capacity (up to `MAX_SLOTS`), re-hashing every live entry so
    /// warm translations survive the resize without cold misses.
    fn grow(&mut self) {
        let new_slots = (self.slots * 2).min(MAX_SLOTS);
        if new_slots == self.slots {
            self.evictions = 0;
            return;
        }
        let mut next = vec![EMPTY_ENTRY; new_slots * KINDS].into_boxed_slice();
        let new_mask = new_slots - 1;
        let mut new_dirty_kinds = 0u8;
        let mut new_dirty_len = 0usize;
        let mut kinds = self.dirty_kinds;
        while kinds != 0 {
            let kind = kinds.trailing_zeros() as usize;
            kinds &= kinds - 1;
            let old_base = kind * self.slots;
            let new_base = kind * new_slots;
            for &entry in &self.entries[old_base..old_base + self.slots] {
                if entry.tag != EMPTY {
                    let dst = new_base + (((entry.tag >> 12) as usize) & new_mask);
                    let was_empty = next[dst].tag == EMPTY;
                    next[dst] = entry;
                    new_dirty_kinds |= 1u8 << kind;
                    if was_empty {
                        if new_dirty_len < DIRTY_LIST_CAP {
                            self.dirty_idx[new_dirty_len] = dst as u16;
                            new_dirty_len += 1;
                        } else {
                            new_dirty_len = DIRTY_LIST_CAP + 1;
                        }
                    }
                }
            }
        }
        self.entries = next;
        self.slots = new_slots;
        self.dirty_kinds = new_dirty_kinds;
        self.dirty_len = new_dirty_len as u8;
        self.evictions = 0;
    }

    fn flush_range(&mut self, va: u64, shift: u8, mask: u64) {
        if self.dirty_kinds == 0 {
            return;
        }
        let len = self.dirty_len as usize;
        if shift != 12 && len <= DIRTY_LIST_CAP {
            for &idx in &self.dirty_idx[..len] {
                let entry = &mut self.entries[idx as usize];
                if entry.tag != EMPTY && (entry.tag ^ va) & mask == 0 {
                    entry.tag = EMPTY;
                }
            }
            return;
        }
        let slots = self.slots;
        let count = match shift {
            12 => 1,
            21 => slots.min(512),
            _ => slots,
        };
        let first = (va >> 12) as usize & !(count - 1);
        let slot_mask = slots - 1;
        let mut kinds = self.dirty_kinds;
        while kinds != 0 {
            let kind = kinds.trailing_zeros() as usize;
            kinds &= kinds - 1;
            let base = kind * slots;
            for offset in 0..count {
                let entry = &mut self.entries[base + ((first + offset) & slot_mask)];
                if (entry.tag ^ va) & mask == 0 {
                    entry.tag = EMPTY;
                }
            }
        }
    }

    fn clear_el1_data(&mut self) {
        let el1_mask = self.dirty_kinds & 0b11;
        if el1_mask == 0 {
            return;
        }
        let len = self.dirty_len as usize;
        let el1_end = 2 * self.slots;
        if len <= DIRTY_LIST_CAP {
            for &idx in &self.dirty_idx[..len] {
                if (idx as usize) < el1_end {
                    self.entries[idx as usize].tag = EMPTY;
                }
            }
        } else {
            if el1_mask & 1 != 0 {
                self.entries[..self.slots].fill(EMPTY_ENTRY);
            }
            if el1_mask & 2 != 0 {
                self.entries[self.slots..el1_end].fill(EMPTY_ENTRY);
            }
        }
        self.dirty_kinds &= !0b11;
        if self.dirty_kinds == 0 {
            self.dirty_len = 0;
        }
    }

    fn evict_write_host_page(&mut self, host_page: usize) {
        let wr_mask = self.dirty_kinds
            & ((1u8 << Access::Write as usize) | (1u8 << (Access::Write as usize + 3)));
        if wr_mask == 0 {
            return;
        }
        let len = self.dirty_len as usize;
        if len <= DIRTY_LIST_CAP {
            let slots = self.slots;
            let k_el1_lo = (Access::Write as usize) * slots;
            let k_el1_hi = k_el1_lo + slots;
            let k_el0_lo = (Access::Write as usize + 3) * slots;
            let k_el0_hi = k_el0_lo + slots;
            for &idx in &self.dirty_idx[..len] {
                let i = idx as usize;
                if (i >= k_el1_lo && i < k_el1_hi) || (i >= k_el0_lo && i < k_el0_hi) {
                    let entry = &mut self.entries[i];
                    if entry.tag != EMPTY
                        && (entry.tag as usize).wrapping_add(entry.addend) == host_page
                    {
                        entry.tag = EMPTY;
                    }
                }
            }
            return;
        }
        for user in [false, true] {
            let kind = Access::Write as usize + 3 * user as usize;
            if self.dirty_kinds & (1u8 << kind) == 0 {
                continue;
            }
            let base = kind * self.slots;
            for entry in &mut self.entries[base..base + self.slots] {
                if entry.tag != EMPTY
                    && (entry.tag as usize).wrapping_add(entry.addend) == host_page
                {
                    entry.tag = EMPTY;
                }
            }
        }
    }

    fn write_fast_ptrs(&mut self, out: &mut [*mut Entry]) {
        let base = self.entries.as_mut_ptr();
        for (kind, slot) in out.iter_mut().enumerate().take(KINDS) {
            // SAFETY: `self.entries` has `KINDS * self.slots` elements.
            *slot = unsafe { base.add(kind * self.slots) };
        }
    }
}

struct Set {
    asid: Option<u16>,
    last_used: u64,
    /// Lazily allocated per-ASID low-half (`TTBR0`) table.
    low: Option<TlbTable>,
    /// Lazily allocated per-ASID high-half (`TTBR1`) table, used only when
    /// the guest maps non-global (`nG=1`) high-half pages (such as Linux KPTI).
    high: Option<TlbTable>,
}

impl Set {
    fn low_mut(&mut self) -> &mut TlbTable {
        self.low.get_or_insert_with(|| TlbTable::new(MIN_SLOTS))
    }

    fn high_mut(&mut self) -> &mut TlbTable {
        self.high.get_or_insert_with(|| TlbTable::new(MIN_SLOTS))
    }
}

#[repr(C)]
pub struct Tlb {
    /// Pre-shifted byte-offset masks `((slots - 1) << 4)` for low half (`[0]`,
    /// `TTBR0`) and high half (`[1]`, `TTBR1`), allowing inline JIT probes to
    /// index `table + ((va >> 8) & mask)` without a separate multiply or shift.
    masks: [usize; 2],
    /// Direct pointers to each `(half, kind)` sub-table at `half * 8 + kind`:
    /// `[0..6]` = active low-half (`TTBR0`), `[8..14]` = active high-half (`TTBR1`).
    /// All low-half pointers (`tables[0..6]`) and `masks[0..2]` fit in a single
    /// 64-byte cache line. Tables are never reallocated while a JIT block is on
    /// the stack (`service_pending_grow` runs between JIT calls in `Cpu::run`).
    tables: [*mut Entry; HALF_TABLE_STRIDE * 2],
    /// Shared table for global high-half (`TTBR1`) translations when `!kpti_mode`.
    global: TlbTable,
    /// Bitmask of active halves (`bit 0` = low, `bit 1` = high) queued to double
    /// in `service_pending_grow` once no JIT frame holds hoisted table pointers.
    pending_grow: u8,
    /// True once a non-global (`nG=1`) high-half page is cached (e.g. KPTI);
    /// switches high-half lookups to per-ASID `Set::high` tables so context
    /// switches keep both kernel and user translations warm without flushing.
    kpti_mode: bool,
    /// True if a global (`nG=0`) high-half page was cached while in `kpti_mode`.
    high_has_global: bool,
    /// True if a global (`nG=0`) low-half page was ever cached in an ASID set.
    low_has_global: bool,
    /// True if an EL0-accessible page (`AP[1]==1` and not restricted by
    /// `APTable[0]`) was cached into an EL1 (`user=false`) Read/Write TLB slot.
    /// Lets `PSTATE.PAN` `0 -> 1` transitions flush EL1 data slots only when
    /// needed (zero cost when EL1 never touched a user page with `PAN=0`).
    el1_has_user_page: bool,
    /// Per-ASID tables for low-half (`TTBR0`) and KPTI high-half translations.
    sets: Box<[Set]>,
    current: usize,
    tick: u64,
    /// Which 2 MiB and 1 GiB regions may hold pages cached from a block
    /// mapping, as bitmaps indexed by the low bits of the region number.
    /// Set on insert, cleared only by a full flush; a collision costs a
    /// wider scan and nothing else.
    medium: [u64; 64],
    large: u64,
    /// Exact per-PFN bitmap (1 bit per 4 KiB guest RAM page) of host pages that
    /// currently have a cached Write-TLB entry, letting `evict_write_host_page`
    /// skip table scans in O(1) with zero hash-collision false positives.
    write_pfns: Box<[u64]>,
    pub(super) shadow_epoch: u64,
    pub counts: TlbCounts,
}

const _: () = {
    assert!(std::mem::offset_of!(Tlb, masks) == 0);
    assert!(std::mem::offset_of!(Tlb, tables) == 16);
    assert!(std::mem::size_of::<Entry>() == 16);
    assert!(MIN_SLOTS.is_power_of_two() && MAX_SLOTS.is_power_of_two() && MIN_SLOTS <= MAX_SLOTS);
    assert!(SETS <= 256);
};

/// How often the slow paths ran, for `A64BOX_STATS`.
#[derive(Clone, Copy, Default, Debug)]
pub struct TlbCounts {
    pub misses: u64,
    pub recycled_sets: u64,
    pub full_flushes: u64,
    pub asid_flushes: u64,
    pub page_flushes: u64,
    pub wide_flushes: u64,
}

/// Address bits a translation depends on: the top byte may be a tag.
const TRANSLATED: u64 = 0x00ff_ffff_ffff_f000;

impl Default for Tlb {
    fn default() -> Self {
        Self::new(64)
    }
}

impl Tlb {
    /// Creates a TLB sized for a guest RAM mapping of `ram_pages` 4 KiB pages.
    pub fn new(ram_pages: usize) -> Self {
        let global = TlbTable::new(MIN_SLOTS);
        let mut sets: Box<[Set]> = (0..SETS)
            .map(|_| Set {
                asid: None,
                last_used: 0,
                low: None,
                high: None,
            })
            .collect();
        sets[0].asid = Some(0);
        sets[0].last_used = 1;
        sets[0].low = Some(TlbTable::new(MIN_SLOTS));
        let pfn_words = ram_pages.div_ceil(64).max(1);
        let mut tlb = Self {
            shadow_epoch: 0,
            masks: [0; 2],
            tables: [std::ptr::null_mut(); HALF_TABLE_STRIDE * 2],
            global,
            pending_grow: 0,
            kpti_mode: false,
            high_has_global: false,
            low_has_global: false,
            el1_has_user_page: false,
            sets,
            current: 0,
            tick: 1,
            medium: [0; 64],
            large: 0,
            write_pfns: vec![0u64; pfn_words].into_boxed_slice(),
            counts: TlbCounts::default(),
        };
        tlb.refresh_low();
        tlb.refresh_high();
        tlb
    }

    #[inline]
    fn refresh_low(&mut self) {
        let low = self.sets[self.current].low_mut();
        self.masks[0] = low.byte_mask();
        low.write_fast_ptrs(&mut self.tables[..KINDS]);
    }

    #[inline]
    fn refresh_high(&mut self) {
        let high = if self.kpti_mode {
            self.sets[self.current].high_mut()
        } else {
            &mut self.global
        };
        self.masks[1] = high.byte_mask();
        high.write_fast_ptrs(&mut self.tables[HALF_TABLE_STRIDE..HALF_TABLE_STRIDE + KINDS]);
    }

    /// Host address for `va` when the page is cached for this access.
    #[inline]
    pub fn lookup(&self, va: u64, access: Access, user: bool) -> Option<*mut u8> {
        let high = (va >> 55 & 1) as usize;
        let kind = access as usize + 3 * user as usize;
        let table = self.tables[high * HALF_TABLE_STRIDE + kind];
        let byte_off = ((va >> 8) as usize) & self.masks[high];
        // SAFETY: `table` points to `slots` valid `Entry` elements (`16 * slots` bytes) owned by
        // `self`, and `byte_off` is a 16-byte-aligned offset `< 16 * slots`.
        let entry = unsafe { &*(table as *const u8).add(byte_off).cast::<Entry>() };
        (entry.tag == va & !4095).then(|| (va as usize).wrapping_add(entry.addend) as *mut u8)
    }

    /// Services any queued 2x L1 TLB growth for the active half(s). Must only be
    /// called when no JIT frame is executing (e.g., top of `Cpu::run`), so
    /// hoisted table/mask pointers in JIT blocks remain valid for their entire run.
    #[inline]
    pub fn service_pending_grow(&mut self) {
        if self.pending_grow == 0 {
            return;
        }
        self.service_pending_grow_slow();
    }

    #[cold]
    fn service_pending_grow_slow(&mut self) {
        let pending = self.pending_grow;
        self.pending_grow = 0;
        if pending & 1 != 0 {
            if let Some(low) = &mut self.sets[self.current].low
                && low.slots < MAX_SLOTS
                && low.evictions >= (low.slots as u32) >> 2
            {
                low.grow();
            }
            self.refresh_low();
        }
        if pending & 2 != 0 {
            if self.kpti_mode {
                if let Some(high) = &mut self.sets[self.current].high
                    && high.slots < MAX_SLOTS
                    && high.evictions >= (high.slots as u32) >> 2
                {
                    high.grow();
                }
            } else if self.global.slots < MAX_SLOTS
                && self.global.evictions >= (self.global.slots as u32) >> 2
            {
                self.global.grow();
            }
            self.refresh_high();
        }
    }

    /// Caches one 4 KiB page. `shift` is the size of the mapping it came
    /// from, which decides how far an invalidation must reach.
    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        va: u64,
        access: Access,
        user: bool,
        page: *mut u8,
        pfn: usize,
        shift: u8,
        non_global: bool,
        user_access: bool,
    ) {
        if !user && access != Access::Fetch && user_access {
            self.el1_has_user_page = true;
        }
        if shift > 12 {
            if shift > 21 {
                self.large |= 1 << (va >> 30 & 63);
            } else {
                self.medium[(va >> 27 & 63) as usize] |= 1 << (va >> 21 & 63);
            }
        }
        let high = (va >> 55 & 1) as usize;
        if high != 0 {
            if non_global && !self.kpti_mode {
                self.kpti_mode = true;
                self.global.clear();
                self.refresh_high();
            } else if !non_global && self.kpti_mode {
                self.high_has_global = true;
            }
        } else if !non_global {
            self.low_has_global = true;
        }
        let page_va = va & !4095;
        let entry = Entry {
            tag: page_va,
            addend: (page as usize).wrapping_sub(page_va as usize),
        };
        if access == Access::Write
            && let Some(slot_word) = self.write_pfns.get_mut(pfn >> 6)
        {
            *slot_word |= 1u64 << (pfn & 63);
        }
        let kind = access as usize + 3 * user as usize;
        let table = if high == 0 {
            self.sets[self.current].low_mut()
        } else if self.kpti_mode {
            self.sets[self.current].high_mut()
        } else {
            &mut self.global
        };
        let slot_idx = kind * table.slots + (((va >> 12) as usize) & (table.slots - 1));
        let slot = &mut table.entries[slot_idx];
        let was_empty = slot.tag == EMPTY;
        if !was_empty && slot.tag != page_va {
            table.evictions = table.evictions.saturating_add(1);
            if table.slots < MAX_SLOTS && table.evictions >= (table.slots as u32) >> 2 {
                self.pending_grow |= 1u8 << high;
            }
        }
        *slot = entry;
        table.record_dirty(kind, slot_idx, was_empty);
    }

    /// Whether any global (`nG=0`) low-half (`TTBR0`) entry has been cached
    /// since the last full TLB flush.
    #[inline]
    pub fn low_has_global(&self) -> bool {
        self.low_has_global
    }

    /// Marks `low_has_global` before caching a global low-half translation.
    #[inline]
    pub fn mark_low_has_global(&mut self) {
        self.low_has_global = true;
    }

    /// Index (`0..SETS`) of the currently active per-ASID TLB set.
    #[inline]
    pub fn current_set(&self) -> u8 {
        self.current as u8
    }

    /// Selects the per-ASID table set for `asid`, recycling the least-recently-used
    /// set on a miss. Shared global (`TTBR1`) entries stay intact across switches,
    /// and per-ASID KPTI high-half tables survive switches without flushing.
    ///
    /// Returns `true` if a previously occupied set was recycled for `asid` (requiring
    /// ASID-slot-tagged caches such as `JitL1` to invalidate stale entries for that slot).
    pub fn switch(&mut self, asid: u16) -> bool {
        if self.sets[self.current].asid == Some(asid) {
            return false;
        }
        self.tick += 1;
        let mut recycled = false;
        let target = if let Some(found) = self.sets.iter().position(|set| set.asid == Some(asid)) {
            found
        } else {
            // Recycle the least-recently-used set other than `self.current`.
            // Freed sets from `flush_asid` / `flush` have `last_used == 0` and are picked first.
            let victim = (0..SETS)
                .filter(|&i| i != self.current)
                .min_by_key(|&i| self.sets[i].last_used)
                .unwrap();
            self.counts.recycled_sets += 1;
            let set = &mut self.sets[victim];
            recycled = set.asid.is_some();
            // Shrink oversized recycled sets back to `MIN_SLOTS` so transient
            // short-lived ASIDs never inherit a 768 KiB table; reuse existing
            // `MIN_SLOTS` allocations in-place to avoid allocator churn.
            match &mut set.low {
                Some(low) if low.slots > MIN_SLOTS => set.low = Some(TlbTable::new(MIN_SLOTS)),
                Some(low) => low.clear(),
                None => set.low = Some(TlbTable::new(MIN_SLOTS)),
            }
            if !self.kpti_mode {
                set.high = None;
            } else if let Some(high) = &mut set.high {
                if high.slots > MIN_SLOTS {
                    set.high = Some(TlbTable::new(MIN_SLOTS));
                } else {
                    high.clear();
                }
            }
            set.asid = Some(asid);
            victim
        };
        self.current = target;
        self.sets[target].last_used = self.tick;
        self.pending_grow = 0;
        self.refresh_low();
        if self.kpti_mode {
            self.refresh_high();
        }
        recycled
    }

    pub fn flush(&mut self) {
        self.shadow_epoch = self.shadow_epoch.wrapping_add(1);
        // Clear `global` and `sets[current]` in-place (never reallocating while
        // `jit_sync_tlb` may be called from inside an active JIT frame).
        self.global.clear();
        self.kpti_mode = false;
        self.high_has_global = false;
        self.low_has_global = false;
        self.el1_has_user_page = false;
        for (idx, set) in self.sets.iter_mut().enumerate() {
            if idx == self.current {
                if let Some(low) = &mut set.low {
                    low.clear();
                }
                if let Some(high) = &mut set.high {
                    high.clear();
                }
            } else {
                // Non-current sets are unreachable from active JIT pointers:
                // drop oversized tables to bound RSS, clear `MIN_SLOTS` in-place,
                // and mark the slot free so future flushes and scans skip it.
                match &mut set.low {
                    Some(low) if low.slots > MIN_SLOTS => set.low = None,
                    Some(low) => low.clear(),
                    None => {}
                }
                set.high = None;
                set.asid = None;
                set.last_used = 0;
            }
        }
        self.refresh_high();
        self.pending_grow = 0;
        self.medium = [0; 64];
        self.large = 0;
        self.write_pfns.fill(0);
        self.counts.full_flushes += 1;
    }

    /// Flushes all entries belonging to `asid` and returns `true` if any TLB
    /// set actually held `asid` (allowing callers to skip `JitL1` invalidation
    /// on remote vCPUs that never cached that ASID).
    pub fn flush_asid(&mut self, asid: u16) -> bool {
        self.shadow_epoch = self.shadow_epoch.wrapping_add(1);
        self.counts.asid_flushes += 1;
        let mut matched = false;
        for (idx, set) in self.sets.iter_mut().enumerate() {
            if set.asid == Some(asid) {
                matched = true;
                if idx == self.current {
                    if let Some(low) = &mut set.low {
                        low.clear();
                    }
                    if let Some(high) = &mut set.high {
                        high.clear();
                    }
                    self.pending_grow &= if self.kpti_mode { 0 } else { !1 };
                } else {
                    match &mut set.low {
                        Some(low) if low.slots > MIN_SLOTS => set.low = None,
                        Some(low) => low.clear(),
                        None => {}
                    }
                    match &mut set.high {
                        Some(high) if high.slots > MIN_SLOTS => set.high = None,
                        Some(high) => high.clear(),
                        None => {}
                    }
                    set.asid = None;
                    set.last_used = 0;
                }
            }
        }
        matched
    }

    /// Clears EL1 (`user=false`) Read and Write TLB slots when an EL0-accessible
    /// page may have been cached while `PSTATE.PAN == 0`. EL1 Fetch slots and
    /// all EL0 / `LDTR`/`STTR` (`user=true`) slots remain warm.
    #[inline]
    pub fn flush_el1_data_if_needed(&mut self) {
        if !self.el1_has_user_page {
            return;
        }
        self.flush_el1_data_slow();
    }

    #[cold]
    fn flush_el1_data_slow(&mut self) {
        if !self.kpti_mode {
            self.global.clear_el1_data();
        }
        for set in &mut self.sets {
            if set.asid.is_some() {
                if let Some(low) = &mut set.low {
                    low.clear_el1_data();
                }
                if let Some(high) = &mut set.high {
                    high.clear_el1_data();
                }
            }
        }
        self.el1_has_user_page = false;
    }

    /// Removes any cached Write-TLB entry targeting `host_page` (for `pfn`),
    /// forcing future guest stores to this code page onto the slow path so the
    /// decode and JIT caches invalidate immediately.
    #[inline]
    pub fn evict_write_host_page(&mut self, host_page: *mut u8, pfn: usize) {
        self.shadow_epoch = self.shadow_epoch.wrapping_add(1);
        let word = pfn >> 6;
        let bit = 1u64 << (pfn & 63);
        if self.write_pfns.get(word).copied().unwrap_or(0) & bit == 0 {
            return;
        }
        self.evict_write_host_page_slow(host_page, word, bit);
    }

    #[cold]
    fn evict_write_host_page_slow(&mut self, host_page: *mut u8, word: usize, bit: u64) {
        let target = host_page as usize;
        if !self.kpti_mode {
            self.global.evict_write_host_page(target);
        }
        for set in &mut self.sets {
            if set.asid.is_some() {
                if let Some(low) = &mut set.low {
                    low.evict_write_host_page(target);
                }
                if let Some(high) = &mut set.high {
                    high.evict_write_host_page(target);
                }
            }
        }
        self.write_pfns[word] &= !bit;
    }

    /// Drops every cached page whose translation covers `va`. When `asid` is
    /// `Some(a)`, only that ASID's set (or the shared global table) is scanned
    /// unless global entries are present in per-ASID tables; when `None`,
    /// every matching set is scanned.
    ///
    /// A guest invalidates a block mapping with one instruction, but its
    /// pages were cached one by one. Where the region around `va` may hold
    /// such pages, the scan widens to that 2 MiB or 1 GiB region; anywhere
    /// else it touches one slot. Tag bits in the top byte never take part
    /// in the comparison.
    /// Returns `true` if the invalidation widened to a 2 MiB or 1 GiB block.
    pub fn flush_page(&mut self, va: u64, asid: Option<u16>) -> bool {
        self.shadow_epoch = self.shadow_epoch.wrapping_add(1);
        let large = self.large >> (va >> 30 & 63) & 1 != 0;
        let medium = self.medium[(va >> 27 & 63) as usize] >> (va >> 21 & 63) & 1 != 0;
        let shift = match (medium, large) {
            (_, true) => 30u8,
            (true, _) => 21u8,
            _ => 12u8,
        };
        self.counts.page_flushes += 1;
        let wide = shift > 12;
        self.counts.wide_flushes += wide as u64;
        let mask = TRANSLATED >> shift << shift;
        if va >> 55 & 1 != 0 {
            if !self.kpti_mode {
                self.global.flush_range(va, shift, mask);
            } else if let Some(target_asid) = asid
                && !self.high_has_global
            {
                for set in &mut self.sets {
                    if set.asid == Some(target_asid) {
                        if let Some(high) = &mut set.high {
                            high.flush_range(va, shift, mask);
                        }
                        break;
                    }
                }
            } else {
                for set in &mut self.sets {
                    if set.asid.is_some()
                        && let Some(high) = &mut set.high
                    {
                        high.flush_range(va, shift, mask);
                    }
                }
            }
        } else if let Some(target_asid) = asid
            && !self.low_has_global
        {
            for set in &mut self.sets {
                if set.asid == Some(target_asid) {
                    if let Some(low) = &mut set.low {
                        low.flush_range(va, shift, mask);
                    }
                    break;
                }
            }
        } else {
            for set in &mut self.sets {
                if set.asid.is_some()
                    && let Some(low) = &mut set.low
                {
                    low.flush_range(va, shift, mask);
                }
            }
        }
        wide
    }
}

/// Fault status codes, to which the walk adds the table level.
pub const ADDRESS_SIZE: u8 = 0x00;
pub const TRANSLATION: u8 = 0x04;
pub const ACCESS_FLAG: u8 = 0x08;
pub const PERMISSION: u8 = 0x0c;
pub const EXTERNAL: u8 = 0x10;
pub const EXTERNAL_WALK: u8 = 0x14;

const SCTLR_M: u64 = 1;
const SCTLR_WXN: u64 = 1 << 19;
const OUTPUT: u64 = 0x0000_ffff_ffff_f000;
/// Physical address bits this profile reports in ID_AA64MMFR0_EL1.
pub const PA_BITS: u32 = 40;

/// The translation controls a walk depends on.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Regime {
    pub sctlr: u64,
    pub tcr: u64,
    pub ttbr: [u64; 2],
    /// `PSTATE.PAN` (Privileged Access Never, ARMv8.1 `FEAT_PAN`).
    pub pan: bool,
}

/// Result of a stage-one page-table walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub pa: u64,
    /// Log2 of the leaf mapping size (12, 21 or 30).
    pub shift: u8,
    /// Descriptor bit 11 (nG): true if the translation is ASID-specific.
    pub non_global: bool,
    /// True if EL0 has read (and possibly write) permission on this page.
    pub user_access: bool,
}

impl Regime {
    /// Masks a raw 16-bit ASID field according to `TCR_EL1.AS`.
    #[inline]
    pub fn mask_asid(&self, raw: u16) -> u16 {
        if self.tcr >> 36 & 1 != 0 {
            raw
        } else {
            raw & 0xff
        }
    }

    pub fn asid(&self) -> u16 {
        let raw = (self.ttbr[(self.tcr >> 22 & 1) as usize] >> 48) as u16;
        self.mask_asid(raw)
    }

    /// Walks the stage-one tables. The error is a fault status code.
    pub fn walk(
        &self,
        read_table: impl Fn(u64) -> Option<u64>,
        va: u64,
        access: Access,
        user: bool,
    ) -> Result<u64, u8> {
        self.walk_mapping(read_table, va, access, user)
            .map(|m| m.pa)
    }

    /// As [`Self::walk`], also returning mapping size and `nG` attribute.
    pub fn walk_mapping(
        &self,
        read_table: impl Fn(u64) -> Option<u64>,
        va: u64,
        access: Access,
        user: bool,
    ) -> Result<Mapping, u8> {
        if self.sctlr & SCTLR_M == 0 {
            return if va >> PA_BITS != 0 {
                Err(ADDRESS_SIZE)
            } else {
                Ok(Mapping {
                    pa: va,
                    shift: 12,
                    non_global: false,
                    user_access: false,
                })
            };
        }
        let high = (va >> 55 & 1) as u32;
        let raw_tsz = (self.tcr >> (16 * high)) & 63;
        if !(16..=39).contains(&raw_tsz) {
            return Err(TRANSLATION);
        }
        let tsz = raw_tsz as u32;
        let ips_bits = match (self.tcr >> 32) & 7 {
            0 => 32u32,
            1 => 36u32,
            _ => PA_BITS,
        };
        let bits = 64 - tsz;
        let tbi = self.tcr >> (37 + high) & 1 != 0;
        // Bits above the region size must copy bit 55, top byte excepted.
        let top = if high != 0 { !va } else { va };
        let top = if tbi { top & (u64::MAX >> 8) } else { top };
        if top >> bits != 0 || self.tcr >> (7 + 16 * high) & 1 != 0 {
            return Err(TRANSLATION);
        }
        let mut level = 4 - (bits - 12).div_ceil(9);
        let mut table = self.ttbr[high as usize] & OUTPUT;
        let mut index_bits = bits - (12 + 9 * (3 - level));
        // Hierarchical limits from table descriptors: PXN, UXN, no-EL0, RO.
        let mut limits = 0;
        loop {
            let shift = 12 + 9 * (3 - level);
            let index = va >> shift & ((1 << index_bits) - 1);
            let fault = |code: u8| Err(code | level as u8);
            if table >> ips_bits != 0 {
                return fault(ADDRESS_SIZE);
            }
            let Some(descriptor) = read_table(table + index * 8) else {
                return fault(EXTERNAL_WALK);
            };
            let kind = descriptor & 3;
            if kind & 1 == 0 || level == 3 && kind == 1 || level == 0 && kind == 1 {
                return fault(TRANSLATION);
            }
            if kind == 3 && level < 3 {
                limits |= descriptor >> 59 & 15;
                table = descriptor & OUTPUT;
                level += 1;
                index_bits = 9;
                continue;
            }
            let offset = (1u64 << shift) - 1;
            let pa = descriptor & OUTPUT & !offset | va & offset;
            if pa >> ips_bits != 0 {
                return fault(ADDRESS_SIZE);
            }
            if descriptor & 1 << 10 == 0 {
                return fault(ACCESS_FLAG);
            }
            let user_access = descriptor & 1 << 6 != 0 && limits & 4 == 0;
            let writable = descriptor & 1 << 7 == 0 && limits & 8 == 0;
            let wxn = self.sctlr & SCTLR_WXN != 0;
            let allowed = match (user, access) {
                (true, Access::Read) => user_access,
                (true, Access::Write) => user_access && writable,
                // Arm ARM Table D8-40: AP[1]=0 with UXN=0 permits EL0 execute-only.
                (true, Access::Fetch) => {
                    descriptor & 1 << 54 == 0 && limits & 2 == 0 && !(wxn && writable)
                }
                (false, Access::Read) => !(self.pan && user_access),
                (false, Access::Write) => writable && !(self.pan && user_access),
                // EL1 never executes a page that EL0 can write.
                (false, Access::Fetch) => {
                    descriptor & 1 << 53 == 0
                        && limits & 1 == 0
                        && !(user_access && writable)
                        && !(wxn && writable)
                }
            };
            return if allowed {
                Ok(Mapping {
                    pa,
                    shift: shift as u8,
                    non_global: descriptor & (1 << 11) != 0,
                    user_access,
                })
            } else {
                fault(PERMISSION)
            };
        }
    }
}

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
    // SAFETY: caller ensures `host` is aligned to `bytes` and points into guest RAM.
    unsafe {
        match bytes {
            1 => match AtomicU8::from_ptr(host).compare_exchange(
                expected as u8,
                new as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(v) => (true, v as u128),
                Err(v) => (false, v as u128),
            },
            2 => match AtomicU16::from_ptr(host.cast()).compare_exchange(
                expected as u16,
                new as u16,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(v) => (true, v as u128),
                Err(v) => (false, v as u128),
            },
            4 => match AtomicU32::from_ptr(host.cast()).compare_exchange(
                expected as u32,
                new as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(v) => (true, v as u128),
                Err(v) => (false, v as u128),
            },
            8 => match AtomicU64::from_ptr(host.cast()).compare_exchange(
                expected as u64,
                new as u64,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(v) => (true, v as u128),
                Err(v) => (false, v as u128),
            },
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
                    self.tlb.insert(
                        va,
                        access,
                        user,
                        page,
                        pfn,
                        mapping.shift,
                        mapping.non_global,
                        mapping.user_access,
                    );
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
        self.check_watchpoints(va, size, access)?;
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
            // Device registers are 32 bits wide: verify every chunk decodes before
            // issuing any read so destructive MMIO reads (GICC_IAR, PL011 DR) stay precise.
            Err(pa) => {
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
                        let part = board.read(vcpu, pa + done as u64, width)?
                            & (u64::MAX >> (64 - 8 * width));
                        Some(value | (part as u128) << (8 * done))
                    })
                    .ok_or(Self::abort(va, EXTERNAL, Access::Read))
            }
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
            Err(pa) => {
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
        }
    }

    /// Checks that an intra-page range `[va, va + size)` is readable (RAM or
    /// fully decoded MMIO) without triggering any device side effects.
    fn probe_read_page(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        if self.tlb.lookup(va, Access::Read, user).is_some() {
            return Ok(());
        }
        match self.resolve_data(board, va, size, Access::Read, user)? {
            Ok(_) => Ok(()),
            Err(pa)
                if (0..size)
                    .step_by(4)
                    .all(|done| board.decodes(pa + done as u64))
                    && board.decodes(pa + (size - 1) as u64) =>
            {
                Ok(())
            }
            Err(_) => Err(Self::abort(va, EXTERNAL, Access::Read)),
        }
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
        debug_assert!(size > 0 && size <= 4096);
        let room = 4096 - (va & 4095) as usize;
        let first = size.min(room);
        self.probe_read_page(board, va, first, user)?;
        if size > room {
            self.probe_read_page(board, va.wrapping_add(room as u64), size - room, user)?;
        }
        Ok(())
    }

    /// Checks that an intra-page range `[va, va + size)` is writable (RAM or
    /// fully decoded MMIO), raising the exact abort it would take without
    /// modifying state.
    fn probe_write_page(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        if self.tlb.lookup(va, Access::Write, user).is_some() {
            return Ok(());
        }
        match self.resolve_data(board, va, size, Access::Write, user)? {
            Ok(_) => Ok(()),
            Err(pa)
                if (0..size)
                    .step_by(4)
                    .all(|done| board.decodes(pa + done as u64))
                    && board.decodes(pa + (size - 1) as u64) =>
            {
                Ok(())
            }
            Err(_) => Err(Self::abort(va, EXTERNAL, Access::Write)),
        }
    }

    /// Checks that a single aligned block `[va, va + size)` targets writable RAM
    /// (for `DC ZVA`, which raises an Alignment Fault on Device memory).
    pub(super) fn probe_write_ram_block(
        &mut self,
        board: &Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        if self.tlb.lookup(va, Access::Write, user).is_some() {
            return Ok(());
        }
        match self.resolve_data(board, va, size, Access::Write, user)? {
            Ok(_) => Ok(()),
            Err(_) => Err(Self::abort(va, 0x21, Access::Write)),
        }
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
        debug_assert!(size > 0 && size <= 4096);
        let room = 4096 - (va & 4095) as usize;
        let first = size.min(room);
        self.probe_write_page(board, va, first, user)?;
        if size > room {
            self.probe_write_page(board, va.wrapping_add(room as u64), size - room, user)?;
        }
        Ok(())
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
                let value = self.load_slow(board, va, bytes, user)?;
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
    #[inline]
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
                let value = self.load_slow(board, va, bytes, user)?;
                Ok((value, pa, epoch))
            }
        }
    }

    /// Aligned atomic release store (`bytes` in 1,2,4,8).
    #[inline]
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
                let pa = self.ram.pa_of_host_ptr(host);
                let slot_idx = crate::ram::Ram::excl_index(pa);
                let vcpu = self.vcpu_index();
                board.enter_lse(vcpu, slot_idx);
                if !self.ram.excl_has_holders(slot_idx) {
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    unsafe { atomic_store_ram(host, bytes, value) };
                    board.exit_lse(vcpu);
                } else {
                    board.exit_lse(vcpu);
                    let old_epoch = self.ram.excl_lock_any(pa);
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    unsafe { atomic_store_ram(host, bytes, value) };
                    self.ram.excl_unlock_bump(pa, old_epoch);
                }
                if !tlb_hit {
                    self.post_ram_write_invalidate(host);
                }
                Ok(())
            }
            Err(_) => {
                self.store_slow(board, va, bytes, value, user)?;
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
    #[inline]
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
                self.check_watchpoints(va, bytes, Access::Read)?;
            }
            (resolved, false)
        };
        match host {
            Ok(host) => {
                let pa = self.ram.pa_of_host_ptr(host);
                if let Some((want_pa, want_epoch)) = exclusive {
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
                    let slot_idx = crate::ram::Ram::excl_index(pa);
                    let vcpu = self.vcpu_index();
                    board.enter_lse(vcpu, slot_idx);
                    if !self.ram.excl_has_holders(slot_idx) {
                        // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                        let res = unsafe { atomic_cas_ram(host, bytes, expected, new) };
                        board.exit_lse(vcpu);
                        if res.0 && !tlb_hit {
                            self.post_ram_write_invalidate(host);
                        }
                        return Ok(res);
                    }
                    board.exit_lse(vcpu);
                    let old_epoch = self.ram.excl_lock_any(pa);
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    let res = unsafe { atomic_cas_ram(host, bytes, expected, new) };
                    if res.0 {
                        self.ram.excl_unlock_bump(pa, old_epoch);
                        if !tlb_hit {
                            self.post_ram_write_invalidate(host);
                        }
                    } else {
                        self.ram.excl_unlock_unchanged(pa, old_epoch);
                    }
                    Ok(res)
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
                    self.store_slow(board, va, bytes, new, user)?;
                    let cur = self.ram.excl_lock_any(pa);
                    self.ram.excl_unlock_bump(pa, cur);
                    Ok((true, expected))
                } else {
                    let cur = self.load_slow(board, va, bytes, user)?;
                    if cur == expected {
                        self.store_slow(board, va, bytes, new, user)?;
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
    #[inline]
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
            self.check_watchpoints(va, bytes, Access::Read)?;
            (resolved, false)
        };
        match host {
            Ok(host) => {
                let pa = self.ram.pa_of_host_ptr(host);
                let slot_idx = crate::ram::Ram::excl_index(pa);
                let vcpu = self.vcpu_index();
                board.enter_lse(vcpu, slot_idx);
                if !self.ram.excl_has_holders(slot_idx) {
                    // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                    let old = unsafe { atomic_rmw_ram(host, bytes, op, operand) };
                    board.exit_lse(vcpu);
                    if !tlb_hit {
                        self.post_ram_write_invalidate(host);
                    }
                    return Ok(old);
                }
                board.exit_lse(vcpu);
                let old_epoch = self.ram.excl_lock_any(pa);
                // SAFETY: `va` is naturally aligned and mapped to a full guest RAM page.
                let old = unsafe { atomic_rmw_ram(host, bytes, op, operand) };
                self.ram.excl_unlock_bump(pa, old_epoch);
                if !tlb_hit {
                    self.post_ram_write_invalidate(host);
                }
                Ok(old)
            }
            Err(_) => {
                let old = self.load_slow(board, va, bytes, user)? as u64;
                let new = apply_rmw_value(bytes, op, old, operand);
                self.store_slow(board, va, bytes, new as u128, user)?;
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
    use super::*;
    use std::collections::HashMap;

    const VALID: u64 = 1 << 10 | 3;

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
            12,
            true,
            false,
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
            21,
            true,
            false,
        );
        tlb.insert(
            0x40_3000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            12,
            true,
            false,
        );
        tlb.insert(
            0x7700_0000_0060_0000,
            Access::Write,
            true,
            page.as_mut_ptr(),
            0,
            12,
            true,
            true,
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
            30,
            true,
            false,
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
            12,
            true,
            false,
        );
        tlb.insert(
            0x1_0020_2000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            12,
            true,
            false,
        );
        tlb.insert(
            0x1_8020_0000,
            Access::Read,
            false,
            page.as_mut_ptr(),
            0,
            21,
            true,
            false,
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
            12,
            true,
            false,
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
            12,
            false,
            false,
        );
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            12,
            true,
            true,
        );
        tlb.switch(2);
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            12,
            true,
            true,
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
            12,
            true,
            true,
        );
        tlb.switch(2);
        tlb.insert(
            uva,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            12,
            true,
            true,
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
            12,
            true,
            false,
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
            12,
            false,
            false,
        );
        tlb.insert(
            0x3000,
            Access::Fetch,
            false,
            page.as_mut_ptr(),
            0,
            12,
            false,
            false,
        );
        tlb.insert(
            0x1000,
            Access::Read,
            true,
            page.as_mut_ptr(),
            0,
            12,
            true,
            true,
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
            12,
            true,
            true,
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
            cpu.probe_write_ram_block(&board, 0x0a00_0000, 64, false),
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
        tlb.insert(0x0000_0000, Access::Read, true, base_ptr, 0, 12, true, true);
        for i in 1..=(MIN_SLOTS / 4 + 2) {
            let va1 = (i as u64) << 12;
            let va2 = ((i + MIN_SLOTS) as u64) << 12;
            tlb.insert(va1, Access::Read, true, base_ptr, i, 12, true, true);
            tlb.insert(va2, Access::Read, true, base_ptr, i, 12, true, true);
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
        tlb.insert(0x0020_3000, Access::Read, true, base_ptr, 3, 21, true, true);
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
            tlb.insert(va, Access::Read, false, p0, 0, 12, true, true);
            tlb.insert(va, Access::Write, false, p0, 0, 12, true, true);
            tlb.insert(va, Access::Fetch, false, p0, 0, 12, true, false);
            tlb.insert(va, Access::Read, true, p1, 1, 12, true, true);
            tlb.insert(va, Access::Write, true, p1, 1, 12, true, true);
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
        tlb.insert(0x0040_2000, Access::Read, true, p1, 1, 21, true, true);
        tlb.insert(0x0080_2000, Access::Read, true, p1, 1, 12, true, true);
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
            tlb.insert(va, Access::Read, false, p0, 0, 12, true, true);
            tlb.insert(va, Access::Write, true, p1, 1, 12, true, true);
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
        tlb.insert(0x0020_0000, Access::Read, true, p1, 1, 12, true, true);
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
            tlb.insert(va1, Access::Read, true, p1, 1, 12, true, true);
            tlb.insert(va2, Access::Read, true, p1, 1, 12, true, true);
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
