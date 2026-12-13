//! Guest physical RAM backed by one private anonymous mapping.

use memmap2::MmapMut;

pub struct Ram {
    map: MmapMut,
    base: u64,
}

impl Ram {
    pub fn new(base: u64, len: usize) -> std::io::Result<Self> {
        Ok(Self {
            map: MmapMut::map_anon(len)?,
            base,
        })
    }

    pub fn len(&self) -> u64 {
        self.map.len() as u64
    }

    /// Offset of `len` bytes at physical address `pa`, if RAM holds them all.
    #[inline]
    fn offset(&self, pa: u64, len: usize) -> Option<usize> {
        let offset = pa.wrapping_sub(self.base);
        (offset < self.len() && self.len() - offset >= len as u64).then_some(offset as usize)
    }

    #[inline]
    pub fn slice(&self, pa: u64, len: usize) -> Option<&[u8]> {
        let offset = self.offset(pa, len)?;
        Some(&self.map[offset..offset + len])
    }

    #[inline]
    pub fn slice_mut(&mut self, pa: u64, len: usize) -> Option<&mut [u8]> {
        let offset = self.offset(pa, len)?;
        Some(&mut self.map[offset..offset + len])
    }

    /// Host address of the 4 KiB page at `pa`, for the software TLB.
    #[inline]
    pub fn page(&mut self, pa: u64) -> Option<*mut u8> {
        self.slice_mut(pa & !4095, 4096).map(<[u8]>::as_mut_ptr)
    }

    pub fn read_u64(&self, pa: u64) -> Option<u64> {
        Some(u64::from_le_bytes(self.slice(pa, 8)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds() {
        let mut ram = Ram::new(0x4000_0000, 8192).unwrap();
        assert!(ram.slice(0x4000_0000, 8192).is_some());
        assert!(ram.slice(0x4000_0001, 8192).is_none());
        assert!(ram.slice(0x3fff_ffff, 2).is_none());
        assert!(ram.slice(u64::MAX, 2).is_none());
        assert!(ram.page(0x4000_1fff).is_some());
        assert!(ram.page(0x4000_2000).is_none());
        ram.slice_mut(0x4000_0ff8, 8)
            .unwrap()
            .copy_from_slice(&7u64.to_le_bytes());
        assert_eq!(ram.read_u64(0x4000_0ff8), Some(7));
    }
}
