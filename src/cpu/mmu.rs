//! Stage-one address translation and the software TLB.
//!
//! The TLB keeps one set of direct-mapped tables per recently used ASID, so
//! an address-space switch selects a set rather than flushing. A hit costs
//! one tag compare and one add: each entry holds the difference between the
//! host address of the page and its guest virtual address. Only RAM pages
//! are cached; device pages always take the slow path.

use super::{Cpu, Fault};
use crate::board::Board;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Access {
    Read,
    Write,
    Fetch,
}

const SLOTS: usize = 1024;
const SETS: usize = 8;
const KINDS: usize = 6;
const EMPTY: u64 = 1;

#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    /// Virtual page address, or `EMPTY`, which no page address equals.
    tag: u64,
    /// Host page address minus virtual page address.
    addend: usize,
}

struct Set {
    asid: Option<u16>,
    entries: Box<[Entry]>,
}

pub struct Tlb {
    sets: Vec<Set>,
    current: usize,
    victim: usize,
    /// Which 2 MiB and 1 GiB regions may hold pages cached from a block
    /// mapping, as bitmaps indexed by the low bits of the region number.
    /// Set on insert, cleared only by a full flush; a collision costs a
    /// wider scan and nothing else.
    medium: [u64; 64],
    large: u64,
    pub counts: TlbCounts,
}

/// How often the slow paths ran, for `ARMEMU_STATS`.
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
        let set = || Set {
            asid: None,
            entries: vec![
                Entry {
                    tag: EMPTY,
                    addend: 0
                };
                SLOTS * KINDS
            ]
            .into(),
        };
        let mut tlb = Self {
            sets: (0..SETS).map(|_| set()).collect(),
            current: 0,
            victim: 0,
            medium: [0; 64],
            large: 0,
            counts: TlbCounts::default(),
        };
        tlb.sets[0].asid = Some(0);
        tlb
    }
}

#[inline]
fn slot(va: u64, access: Access, user: bool) -> usize {
    (access as usize + 3 * user as usize) * SLOTS + (va >> 12) as usize % SLOTS
}

impl Tlb {
    /// Host address for `va` when the page is cached for this access.
    #[inline]
    pub fn lookup(&self, va: u64, access: Access, user: bool) -> Option<*mut u8> {
        let entry = &self.sets[self.current].entries[slot(va, access, user)];
        (entry.tag == va & !4095).then(|| (va as usize).wrapping_add(entry.addend) as *mut u8)
    }

    /// Caches one 4 KiB page. `shift` is the size of the mapping it came
    /// from, which decides how far an invalidation must reach.
    fn insert(&mut self, va: u64, access: Access, user: bool, page: *mut u8, shift: u8) {
        if shift > 12 {
            if shift > 21 {
                self.large |= 1 << (va >> 30 & 63);
            } else {
                self.medium[(va >> 27 & 63) as usize] |= 1 << (va >> 21 & 63);
            }
        }
        let page_va = va & !4095;
        self.sets[self.current].entries[slot(va, access, user)] = Entry {
            tag: page_va,
            addend: (page as usize).wrapping_sub(page_va as usize),
        };
    }

    /// Selects the table set for `asid`, recycling the oldest set on a miss.
    pub fn switch(&mut self, asid: u16) {
        if self.sets[self.current].asid == Some(asid) {
            return;
        }
        if let Some(found) = self.sets.iter().position(|set| set.asid == Some(asid)) {
            self.current = found;
            return;
        }
        self.victim = (self.victim + 1) % SETS;
        if self.victim == self.current {
            self.victim = (self.victim + 1) % SETS;
        }
        self.current = self.victim;
        self.counts.recycled_sets += 1;
        self.sets[self.current].entries.fill(Entry {
            tag: EMPTY,
            addend: 0,
        });
        self.sets[self.current].asid = Some(asid);
    }

    pub fn flush(&mut self) {
        for set in &mut self.sets {
            set.entries.fill(Entry {
                tag: EMPTY,
                addend: 0,
            });
        }
        self.medium = [0; 64];
        self.large = 0;
        self.counts.full_flushes += 1;
    }

    pub fn flush_asid(&mut self, asid: u16) {
        self.counts.asid_flushes += 1;
        for set in &mut self.sets {
            if set.asid == Some(asid) {
                set.entries.fill(Entry {
                    tag: EMPTY,
                    addend: 0,
                });
            }
        }
    }

    /// Drops every cached page whose translation covers `va`, from every
    /// set, since global mappings may be cached in any.
    ///
    /// A guest invalidates a block mapping with one instruction, but its
    /// pages were cached one by one. Where the region around `va` may hold
    /// such pages, the scan widens to that 2 MiB or 1 GiB region; anywhere
    /// else it touches one slot. Tag bits in the top byte never take part
    /// in the comparison.
    pub fn flush_page(&mut self, va: u64) {
        let large = self.large >> (va >> 30 & 63) & 1 != 0;
        let medium = self.medium[(va >> 27 & 63) as usize] >> (va >> 21 & 63) & 1 != 0;
        let (shift, slots) = match (medium, large) {
            (_, true) => (30, 0..SLOTS),
            (true, _) => (21, 0..512),
            _ => (12, 0..1),
        };
        self.counts.page_flushes += 1;
        self.counts.wide_flushes += (shift > 12) as u64;
        let first = (va >> 12) as usize & !(slots.len() - 1);
        for set in &mut self.sets {
            for kind in 0..KINDS {
                for slot in slots.clone() {
                    let entry = &mut set.entries[kind * SLOTS + (first + slot) % SLOTS];
                    if (entry.tag ^ va) & (TRANSLATED >> shift << shift) == 0 {
                        entry.tag = EMPTY;
                    }
                }
            }
        }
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
#[derive(Clone, Copy, Default)]
pub struct Regime {
    pub sctlr: u64,
    pub tcr: u64,
    pub ttbr: [u64; 2],
}

impl Regime {
    pub fn asid(&self) -> u16 {
        let asid = (self.ttbr[(self.tcr >> 22 & 1) as usize] >> 48) as u16;
        if self.tcr >> 36 & 1 != 0 {
            asid
        } else {
            asid & 0xff
        }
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
            .map(|(pa, _)| pa)
    }

    /// As [`Self::walk`], also returning log2 of the mapping's size.
    pub fn walk_mapping(
        &self,
        read_table: impl Fn(u64) -> Option<u64>,
        va: u64,
        access: Access,
        user: bool,
    ) -> Result<(u64, u8), u8> {
        if self.sctlr & SCTLR_M == 0 {
            return if va >> PA_BITS != 0 {
                Err(ADDRESS_SIZE)
            } else {
                Ok((va, 12))
            };
        }
        let high = (va >> 55 & 1) as u32;
        let tsz = (self.tcr >> (16 * high) & 63).clamp(16, 39) as u32;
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
            if table >> PA_BITS != 0 {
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
            if pa >> PA_BITS != 0 {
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
                (true, Access::Fetch) => {
                    user_access
                        && descriptor & 1 << 54 == 0
                        && limits & 2 == 0
                        && !(wxn && writable)
                }
                (false, Access::Read) => true,
                (false, Access::Write) => writable,
                // EL1 never executes a page that EL0 can write.
                (false, Access::Fetch) => {
                    descriptor & 1 << 53 == 0
                        && limits & 1 == 0
                        && !(user_access && writable)
                        && !(wxn && writable)
                }
            };
            return if allowed {
                Ok((pa, shift as u8))
            } else {
                fault(PERMISSION)
            };
        }
    }
}

impl Cpu {
    /// Translates without touching the TLB. The error is a status code.
    pub fn walk(&self, va: u64, access: Access, user: bool) -> Result<u64, u8> {
        self.regime
            .walk(|pa| self.ram.read_u64(pa), va, access, user)
    }

    fn abort(va: u64, code: u8, access: Access) -> Fault {
        Fault::Abort {
            va,
            code,
            access,
            cache: false,
        }
    }

    /// Resolves `va` to a host pointer for RAM, or a physical address for
    /// anything else, filling the TLB on the way.
    #[cold]
    fn resolve(
        &mut self,
        va: u64,
        access: Access,
        user: bool,
    ) -> Result<Result<*mut u8, u64>, Fault> {
        let (pa, shift) = self
            .regime
            .walk_mapping(|pa| self.ram.read_u64(pa), va, access, user)
            .map_err(|code| Self::abort(va, code, access))?;
        self.tlb.counts.misses += 1;
        Ok(match self.ram.page_ptr(pa) {
            Some(page) => {
                self.tlb.insert(va, access, user, page, shift);
                Ok(page.wrapping_add((va & 4095) as usize))
            }
            None => Err(pa),
        })
    }

    #[cold]
    fn load_slow(
        &mut self,
        board: &mut Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<u128, Fault> {
        let room = 4096 - (va & 4095) as usize;
        if size > room {
            let low = self.load_slow(board, va, room, user)?;
            let high = self.load_slow(board, va.wrapping_add(room as u64), size - room, user)?;
            return Ok(low | high << (8 * room));
        }
        match self.resolve(va, Access::Read, user)? {
            Ok(host) => {
                let mut bytes = [0; 16];
                // SAFETY: `host` points into a RAM page with `size` bytes left.
                unsafe { std::ptr::copy_nonoverlapping(host, bytes.as_mut_ptr(), size) };
                Ok(u128::from_le_bytes(bytes))
            }
            // Device registers are 32 bits wide: a wider access is a run
            // of register accesses, and a narrower one sees only its bytes.
            Err(pa) => {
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
        board: &mut Board,
        va: u64,
        size: usize,
        value: u128,
        user: bool,
    ) -> Result<(), Fault> {
        let room = 4096 - (va & 4095) as usize;
        if size > room {
            // Fault on either page (translation or unmapped external address)
            // before writing to either.
            let next = va.wrapping_add(room as u64);
            self.probe_write_address(board, va, user)?;
            self.probe_write_address(board, next, user)?;
            self.store_slow(board, va, room, value, user)?;
            return self.store_slow(board, next, size - room, value >> (8 * room), user);
        }
        match self.resolve(va, Access::Write, user)? {
            Ok(host) => {
                // SAFETY: `host` points into a RAM page with `size` bytes left.
                unsafe { std::ptr::copy_nonoverlapping(value.to_le_bytes().as_ptr(), host, size) };
                Ok(())
            }
            Err(pa) => {
                let vcpu = self.vcpu_index();
                (0..size)
                    .step_by(4)
                    .try_for_each(|done| {
                        let part = (value >> (8 * done)) as u32 as u64;
                        board.write(vcpu, pa + done as u64, (size - done).min(4), part)
                    })
                    .ok_or(Self::abort(va, EXTERNAL, Access::Write))
            }
        }
    }

    /// Checks that a single address is writable (RAM or decoded device),
    /// raising the exact abort it would take without modifying state.
    pub(super) fn probe_write_address(
        &mut self,
        board: &mut Board,
        va: u64,
        user: bool,
    ) -> Result<(), Fault> {
        if self.tlb.lookup(va, Access::Write, user).is_some() {
            return Ok(());
        }
        match self.resolve(va, Access::Write, user)? {
            Ok(_) => Ok(()),
            Err(pa) if board.decodes(pa) => Ok(()),
            Err(_) => Err(Self::abort(va, EXTERNAL, Access::Write)),
        }
    }

    /// Checks every page touched by a contiguous write of `size` bytes
    /// (1..=4096) in ascending address order so a fault reports the lowest
    /// faulting address and writes nothing before aborting.
    pub(super) fn probe_write_range(
        &mut self,
        board: &mut Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<(), Fault> {
        debug_assert!(size > 0 && size <= 4096);
        self.probe_write_address(board, va, user)?;
        let room = 4096 - (va & 4095) as usize;
        if size > room {
            self.probe_write_address(board, va.wrapping_add(room as u64), user)?;
        }
        Ok(())
    }

    /// Loads `size` bytes, at most 16, little-endian.
    #[inline]
    pub fn load(
        &mut self,
        board: &mut Board,
        va: u64,
        size: usize,
        user: bool,
    ) -> Result<u128, Fault> {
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
        board: &mut Board,
        va: u64,
        size: usize,
        value: u128,
        user: bool,
    ) -> Result<(), Fault> {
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

    /// Fetches the instruction at the PC.
    #[inline]
    pub fn fetch(&mut self, board: &mut Board) -> Result<u32, Fault> {
        let (pc, user) = (self.pc, self.el == 0);
        if let Some(host) = self.tlb.lookup(pc, Access::Fetch, user) {
            // SAFETY: the PC is 4-byte aligned, so the word lies in the page.
            return Ok(unsafe { host.cast::<u32>().read_unaligned() });
        }
        match self.resolve(pc, Access::Fetch, user)? {
            // SAFETY: as above.
            Ok(host) => Ok(unsafe { host.cast::<u32>().read_unaligned() }),
            Err(pa) => board
                .read(self.vcpu_index(), pa, 4)
                .map(|word| word as u32)
                .ok_or(Self::abort(pc, EXTERNAL, Access::Fetch)),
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
        tlb.insert(0x7000, Access::Read, false, page.as_mut_ptr(), 12);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_some());
        assert!(tlb.lookup(0x7008, Access::Write, false).is_none());
        assert!(tlb.lookup(0x7008, Access::Read, true).is_none());
        tlb.switch(5);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_none());
        tlb.switch(0);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_some());
        tlb.flush_page(0x7000);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_none());
        // Pages cached from a block go together, whichever page is named,
        // and tag bits do not hide an entry.
        tlb.insert(0x20_3000, Access::Read, false, page.as_mut_ptr(), 21);
        tlb.insert(0x40_3000, Access::Read, false, page.as_mut_ptr(), 12);
        tlb.insert(
            0x7700_0000_0060_0000,
            Access::Write,
            true,
            page.as_mut_ptr(),
            12,
        );
        tlb.flush_page(0x3f_f000);
        assert!(tlb.lookup(0x20_3000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x40_3000, Access::Read, false).is_some());
        tlb.flush_page(0x60_0000);
        assert!(
            tlb.lookup(0x7700_0000_0060_0000, Access::Write, true)
                .is_none()
        );
        tlb.insert(0x4000_5000, Access::Read, false, page.as_mut_ptr(), 30);
        tlb.flush_page(0x7fff_f000);
        assert!(tlb.lookup(0x4000_5000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x40_3000, Access::Read, false).is_some());
        // A block cached elsewhere does not widen an invalidation here.
        tlb.insert(0x1_0020_1000, Access::Read, false, page.as_mut_ptr(), 12);
        tlb.insert(0x1_0020_2000, Access::Read, false, page.as_mut_ptr(), 12);
        tlb.insert(0x1_8020_0000, Access::Read, false, page.as_mut_ptr(), 21);
        tlb.flush_page(0x1_0020_1000);
        assert!(tlb.lookup(0x1_0020_1000, Access::Read, false).is_none());
        assert!(tlb.lookup(0x1_0020_2000, Access::Read, false).is_some());
        // More address spaces than sets: the current one is never recycled.
        tlb.insert(0x7000, Access::Read, false, page.as_mut_ptr(), 12);
        for asid in 10..30 {
            tlb.switch(asid);
        }
        tlb.switch(0);
        assert!(tlb.lookup(0x7008, Access::Read, false).is_none());
    }
}
