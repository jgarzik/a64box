//! EL1 stage-one translation with a 4 KiB granule.
use crate::{RAM_BASE, a64::mask, board::Board};
use memmap2::MmapMut;
pub const SCTLR: usize = 0xc080;
pub const TCR: usize = 0xc102;
pub const TTBR: usize = 0xc100;
const PA: u64 = 0x0000_ffff_ffff_f000;
#[derive(Clone, Copy, PartialEq)]
#[repr(u64)]
pub enum Access {
    Read,
    Write,
    Fetch,
}
#[derive(Debug)]
pub struct Fault(pub u64, pub u64);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Entry {
    pub tag: u64,
    pub base: u64,
}
pub const SLOTS: usize = 4096;
pub struct Memory {
    pub ram: MmapMut,
    pub board: Board,
    pub sys: Box<[u64]>,
    pub tlb: Box<[Entry]>,
    pub el0: bool,
}
impl Memory {
    pub fn new(ram: MmapMut) -> Self {
        Self {
            ram,
            board: Board::new(),
            sys: vec![0; 65536].into(),
            tlb: vec![
                Entry {
                    tag: u64::MAX,
                    base: 0
                };
                SLOTS * 6
            ]
            .into(),
            el0: false,
        }
    }
    pub fn flush(&mut self) {
        self.tlb.fill(Entry {
            tag: u64::MAX,
            base: 0,
        })
    }
    pub fn walk(&self, va: u64, access: Access, user: bool) -> Result<u64, u64> {
        if self.sys[SCTLR] & 1 == 0 {
            return Ok(va);
        }
        let tcr = self.sys[TCR];
        let high = va >> 55 & 1;
        let top = if high != 0 { !va } else { va };
        let top = if tcr >> (37 + high) & 1 != 0 {
            top & mask(56)
        } else {
            top
        };
        let tsz = (tcr >> (high * 16)) & 63;
        let bits = 64 - tsz;
        if !(25..=48).contains(&bits) || top >> bits != 0 || tcr >> (7 + 16 * high) & 1 != 0 {
            return Err(4);
        }
        let mut shift = 12 + 9 * ((bits - 13) / 9);
        let mut table = self.sys[TTBR + high as usize] & PA;
        let mut index_mask = (1 << (bits - shift)) - 1;
        let mut restrictions = 0;
        loop {
            let level = 3 - (shift - 12) / 9;
            let addr = table + ((va >> shift) & index_mask) * 8;
            let off = addr.wrapping_sub(RAM_BASE) as usize;
            let Some(bytes) = self.ram.get(off..).and_then(|r| r.get(..8)) else {
                return Err(4 + level);
            };
            let desc = u64::from_le_bytes(bytes.try_into().unwrap());
            if desc & 1 == 0 || level == 3 && desc & 2 == 0 {
                return Err(4 + level);
            }
            if desc & 2 == 0 || level == 3 {
                if desc & 1024 == 0 {
                    return Err(8 + level);
                }
                let readable = desc & 64 != 0 && restrictions & 4 == 0;
                let readonly = desc & 128 != 0 || restrictions & 8 != 0;
                let xn = if user {
                    desc >> 54 & 1 != 0 || restrictions & 2 != 0
                } else {
                    desc >> 53 & 1 != 0 || restrictions & 1 != 0 || readable && !readonly
                };
                if user && !readable
                    || access == Access::Write && readonly
                    || access == Access::Fetch && xn
                {
                    return Err(12 + level);
                }
                let offset = (1 << shift) - 1;
                return Ok((desc & PA & !offset) | (va & offset));
            }
            restrictions |= desc >> 59;
            table = desc & PA;
            shift -= 9;
            index_mask = 511;
        }
    }

    #[inline]
    pub fn address(&mut self, va: u64, access: Access) -> Result<u64, Fault> {
        let page = va & !4095;
        let slot =
            (access as usize + 3 * self.el0 as usize) * SLOTS + ((va >> 12) as usize & (SLOTS - 1));
        let e = self.tlb[slot];
        if e.tag == page {
            return Ok(e.base + (va & 4095));
        }
        let pa = self
            .walk(va, access, self.el0)
            .map_err(|f| Fault(va, f | if access == Access::Write { 64 } else { 0 }))?;
        if pa.wrapping_sub(RAM_BASE) < self.ram.len() as u64 {
            self.tlb[slot] = Entry {
                tag: page,
                base: pa & !4095,
            };
        }
        Ok(pa)
    }

    pub fn transfer(&mut self, addr: u64, size: usize, write: Option<u128>) -> Result<u128, Fault> {
        let mode = if write.is_some() {
            Access::Write
        } else {
            Access::Read
        };
        let pa = self.address(addr, mode)?;
        if (addr & 4095) + size as u64 > 4096 {
            let first = 4096 - (addr & 4095) as usize;
            let next = addr.wrapping_add(first as u64);
            self.address(next, mode)?;
            let lo = self.transfer(addr, first, write)?;
            let hi = self.transfer(next, size - first, write.map(|v| v >> (first * 8)))?;
            return Ok(lo | (hi << (first * 8)));
        }
        let off = pa.wrapping_sub(RAM_BASE) as usize;
        if off >= self.ram.len() {
            return Ok(self.board.io(pa, size, write.map(|v| v as u64)) as u128);
        }
        let bytes = &mut self.ram[off..off + size];
        let mut value = [0; 16];
        if let Some(w) = write {
            bytes.copy_from_slice(&w.to_le_bytes()[..size])
        } else {
            value[..size].copy_from_slice(bytes)
        }
        Ok(u128::from_le_bytes(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn permissions_and_split_store_fault() {
        let mut mem = Memory::new(MmapMut::map_anon(16384).unwrap());
        mem.sys[TCR] = 25;
        mem.sys[SCTLR] = 1;
        mem.sys[TTBR] = RAM_BASE;
        for (i, flags) in [3, 3, 0x443].into_iter().enumerate() {
            let off = i * 4096;
            let desc = RAM_BASE + (off + 4096) as u64 + flags;
            mem.ram[off..off + 8].copy_from_slice(&desc.to_le_bytes());
        }
        assert_eq!(mem.walk(0, Access::Write, true), Ok(RAM_BASE + 12288));
        assert_eq!(mem.walk(0, Access::Fetch, false), Err(15));
        let Fault(addr, iss) = mem.transfer(4095, 2, Some(0xbeef)).unwrap_err();
        assert_eq!((addr, iss), (4096, 71));
        assert_eq!(mem.ram[16383], 0);
    }
}
