//! Dynamically sized per-ASID direct-mapped software TLB with sparse dirty
//! tracking and exact per-PFN write-code-page eviction.

use super::walk::{Access, Mapping};

pub(super) const MIN_SLOTS: usize = 256;
const MAX_SLOTS: usize = 8192;
pub(super) const SETS: usize = 32;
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

pub(super) const DIRTY_LIST_CAP: usize = 128;

/// Dynamically sized direct-mapped TLB table (power-of-two `MIN_SLOTS..=MAX_SLOTS`
/// entries per access kind). Starts compact (`24 KiB` at `MIN_SLOTS = 256`) so
/// short-lived ASIDs and boot flushes stay in L1 cache, and doubles on conflict
/// pressure up to `MAX_SLOTS = 8192` (`768 KiB`) for large working sets.
///
/// Tracks a per-kind dirty bitmask (`dirty_kinds`) and up to [`DIRTY_LIST_CAP`]
/// populated slot indices (`dirty_idx`) so `clear()`, wide `flush_range()`,
/// `clear_el1_data()`, and `evict_write_host_page()` run in O(K) instead of
/// sweeping up to 768 KiB of clean slots.
pub(super) struct TlbTable {
    entries: Box<[Entry]>,
    slots: usize,
    dirty_idx: Box<[u16; DIRTY_LIST_CAP]>,
    evictions: u32,
    pub(super) dirty_kinds: u8,
    /// Number of recorded slot indices in `dirty_idx`, or `DIRTY_LIST_CAP + 1`
    /// when the sparse log overflowed and full per-kind scans are required.
    pub(super) dirty_len: u8,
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
    fn should_grow(&self) -> bool {
        self.slots < MAX_SLOTS && self.evictions >= (self.slots as u32) >> 2
    }

    /// Shrinks or drops an oversized inactive table to bound RSS while reusing
    /// `MIN_SLOTS` allocations in place.
    fn clear_or_shrink(slot: &mut Option<Self>, allocate_if_missing: bool) {
        match slot {
            Some(tbl) if tbl.slots > MIN_SLOTS => {
                *slot = allocate_if_missing.then(|| Self::new(MIN_SLOTS));
            }
            Some(tbl) => tbl.clear(),
            None if allocate_if_missing => *slot = Some(Self::new(MIN_SLOTS)),
            None => {}
        }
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
        let old_entries = std::mem::replace(
            &mut self.entries,
            vec![EMPTY_ENTRY; new_slots * KINDS].into_boxed_slice(),
        );
        let old_slots = self.slots;
        let mut kinds = self.dirty_kinds;
        self.slots = new_slots;
        self.dirty_kinds = 0;
        self.dirty_len = 0;
        let new_mask = new_slots - 1;
        while kinds != 0 {
            let kind = kinds.trailing_zeros() as usize;
            kinds &= kinds - 1;
            let old_base = kind * old_slots;
            let new_base = kind * new_slots;
            for &entry in &old_entries[old_base..old_base + old_slots] {
                if entry.tag != EMPTY {
                    let dst = new_base + (((entry.tag >> 12) as usize) & new_mask);
                    let was_empty = self.entries[dst].tag == EMPTY;
                    self.entries[dst] = entry;
                    self.record_dirty(kind, dst, was_empty);
                }
            }
        }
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
        let count = slots.min(1 << (shift - 12));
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

pub(super) struct Set {
    asid: Option<u16>,
    last_used: u64,
    /// Lazily allocated per-ASID low-half (`TTBR0`) table.
    pub(super) low: Option<TlbTable>,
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

    fn clear_in_place(&mut self) {
        if let Some(low) = &mut self.low {
            low.clear();
        }
        if let Some(high) = &mut self.high {
            high.clear();
        }
    }
}

#[repr(C)]
pub struct Tlb {
    /// Pre-shifted byte-offset masks `((slots - 1) << 4)` for low half (`[0]`,
    /// `TTBR0`) and high half (`[1]`, `TTBR1`), allowing inline JIT probes to
    /// index `table + ((va >> 8) & mask)` without a separate multiply or shift.
    pub(super) masks: [usize; 2],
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
    pub(super) pending_grow: u8,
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
    pub(super) sets: Box<[Set]>,
    pub(super) current: usize,
    tick: u64,
    /// TCR changes flush all entries, so each half has one page size.
    page_shift: [u8; 2],
    /// Which level-2 and level-1 regions may hold pages cached from a block
    /// mapping, as bitmaps indexed by the low bits of the region number.
    /// Set on insert, cleared only by a full flush; a collision costs a
    /// wider scan and nothing else.
    medium: [u64; 64],
    large: u64,
    /// Exact per-PFN bitmap (1 bit per 4 KiB guest RAM page) of host pages that
    /// currently have a cached Write-TLB entry, letting `evict_write_host_page`
    /// skip table scans in O(1) with zero hash-collision false positives.
    write_pfns: Box<[u64]>,
    pub(crate) shadow_epoch: u64,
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
            page_shift: [12; 2],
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
                && low.should_grow()
            {
                low.grow();
            }
            self.refresh_low();
        }
        if pending & 2 != 0 {
            if self.kpti_mode {
                if let Some(high) = &mut self.sets[self.current].high
                    && high.should_grow()
                {
                    high.grow();
                }
            } else if self.global.should_grow() {
                self.global.grow();
            }
            self.refresh_high();
        }
    }

    /// Caches one 4 KiB page using the attributes from `mapping`.
    pub(super) fn insert(
        &mut self,
        va: u64,
        access: Access,
        user: bool,
        page: *mut u8,
        pfn: usize,
        mapping: Mapping,
    ) {
        if !user && access != Access::Fetch && mapping.user_access {
            self.el1_has_user_page = true;
        }
        let high = (va >> 55 & 1) as usize;
        match mapping.shift {
            12 => {}
            14 | 16 => self.page_shift[high] = mapping.shift,
            30 => self.large |= 1 << (va >> 30 & 63),
            shift => {
                // A level-2 block spans a table of 8-byte page descriptors.
                self.page_shift[high] = (shift + 3) / 2;
                let block = va >> shift;
                self.medium[(block >> 6 & 63) as usize] |= 1 << (block & 63);
            }
        }
        if high != 0 {
            if mapping.non_global && !self.kpti_mode {
                self.kpti_mode = true;
                self.global.clear();
                self.refresh_high();
            } else if !mapping.non_global && self.kpti_mode {
                self.high_has_global = true;
            }
        } else if !mapping.non_global {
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
        let prev_tag = table.entries[slot_idx].tag;
        table.entries[slot_idx] = entry;
        let was_empty = prev_tag == EMPTY;
        if !was_empty && prev_tag != page_va {
            table.evictions = table.evictions.saturating_add(1);
            if table.should_grow() {
                self.pending_grow |= 1u8 << high;
            }
        }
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
            let victim = self
                .sets
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != self.current)
                .min_by_key(|(_, set)| set.last_used)
                .unwrap()
                .0;
            self.counts.recycled_sets += 1;
            let set = &mut self.sets[victim];
            recycled = set.asid.is_some();
            // Shrink oversized recycled sets back to `MIN_SLOTS` so transient
            // short-lived ASIDs never inherit a 768 KiB table; reuse existing
            // `MIN_SLOTS` allocations in-place to avoid allocator churn.
            TlbTable::clear_or_shrink(&mut set.low, true);
            if !self.kpti_mode {
                set.high = None;
            } else if set.high.is_some() {
                TlbTable::clear_or_shrink(&mut set.high, true);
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
                set.clear_in_place();
            } else {
                // Non-current sets are unreachable from active JIT pointers:
                // drop oversized tables to bound RSS, clear `MIN_SLOTS` in-place,
                // and mark the slot free so future flushes and scans skip it.
                TlbTable::clear_or_shrink(&mut set.low, false);
                set.high = None;
                set.asid = None;
                set.last_used = 0;
            }
        }
        self.refresh_high();
        self.pending_grow = 0;
        self.page_shift = [12; 2];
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
        for (idx, set) in self.sets.iter_mut().enumerate() {
            if set.asid == Some(asid) {
                if idx == self.current {
                    set.clear_in_place();
                    self.pending_grow &= if self.kpti_mode { 0 } else { !1 };
                } else {
                    TlbTable::clear_or_shrink(&mut set.low, false);
                    TlbTable::clear_or_shrink(&mut set.high, false);
                    set.asid = None;
                    set.last_used = 0;
                }
                return true;
            }
        }
        false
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
    /// Returns `true` if the invalidation covers multiple 4 KiB slots.
    pub fn flush_page(&mut self, va: u64, asid: Option<u16>) -> bool {
        self.shadow_epoch = self.shadow_epoch.wrapping_add(1);
        let large = self.large >> (va >> 30 & 63) & 1 != 0;
        let page_shift = self.page_shift[(va >> 55 & 1) as usize];
        let block_shift = 2 * page_shift - 3;
        let block = va >> block_shift;
        let medium = self.medium[(block >> 6 & 63) as usize] >> (block & 63) & 1 != 0;
        let shift = match (medium, large) {
            (_, true) => 30,
            (true, _) => block_shift,
            _ => page_shift,
        };
        self.counts.page_flushes += 1;
        let wide = shift > 12;
        self.counts.wide_flushes += wide as u64;
        let mask = TRANSLATED >> shift << shift;
        let is_high = va >> 55 & 1 != 0;
        if is_high && !self.kpti_mode {
            self.global.flush_range(va, shift, mask);
            return wide;
        }
        let has_global = if is_high {
            self.high_has_global
        } else {
            self.low_has_global
        };
        let scoped = asid.filter(|_| !has_global);
        for set in &mut self.sets {
            let matches = match scoped {
                Some(target) => set.asid == Some(target),
                None => set.asid.is_some(),
            };
            if matches {
                let tbl = if is_high { &mut set.high } else { &mut set.low };
                if let Some(tbl) = tbl {
                    tbl.flush_range(va, shift, mask);
                }
                if scoped.is_some() {
                    break;
                }
            }
        }
        wide
    }
}
