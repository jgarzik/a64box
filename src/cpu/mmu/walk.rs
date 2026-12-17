//! Pure-Rust ARMv8 stage-one page-table walker (`Regime`, `Mapping`, `Access`).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Access {
    Read,
    Write,
    Fetch,
}

/// Fault status codes, to which the walk adds the table level.
pub const ADDRESS_SIZE: u8 = 0x00;
pub const TRANSLATION: u8 = 0x04;
pub const ACCESS_FLAG: u8 = 0x08;
pub const PERMISSION: u8 = 0x0c;
pub const EXTERNAL: u8 = 0x10;
pub const EXTERNAL_WALK: u8 = 0x14;

const SCTLR_M: u64 = 1;
pub(super) const SCTLR_WXN: u64 = 1 << 19;
const OUTPUT: u64 = 0x0000_ffff_ffff_ffff;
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
    /// Log2 of the leaf mapping size in bytes.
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
        // TG0 and TG1 use different encodings. Reserved values select 4 KiB.
        let granule = match (high, self.tcr >> (14 + 16 * high) & 3) {
            (0, 2) | (1, 1) => 14,
            (0, 1) | (1, 3) => 16,
            _ => 12,
        };
        let stride = granule - 3;
        let mut level = 4 - (bits - granule).div_ceil(stride);
        let mut index_bits = bits - (granule + stride * (3 - level));
        // A partial root table only needs alignment to its own byte size.
        let root_mask = (1 << (index_bits + 3)) - 1;
        let mut table = self.ttbr[high as usize] & OUTPUT & !root_mask;
        let table_mask = OUTPUT << granule & OUTPUT;
        // Hierarchical limits from table descriptors: PXN, UXN, no-EL0, RO.
        let mut limits = 0;
        loop {
            let shift = granule + stride * (3 - level);
            let index = va >> shift & ((1 << index_bits) - 1);
            let fault = |code: u8| Err(code | level as u8);
            if table >> ips_bits != 0 {
                return fault(ADDRESS_SIZE);
            }
            let Some(descriptor) = read_table(table + index * 8) else {
                return fault(EXTERNAL_WALK);
            };
            let kind = descriptor & 3;
            let block_allowed = level == 2 || (level == 1 && granule == 12);
            if kind & 1 == 0 || kind == 1 && !block_allowed {
                return fault(TRANSLATION);
            }
            if kind == 3 && level < 3 {
                limits |= descriptor >> 59 & 15;
                table = descriptor & table_mask;
                level += 1;
                index_bits = stride;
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
