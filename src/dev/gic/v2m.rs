//! The GICv2m frame: turns message writes into shared interrupts.
//!
//! Linux uses it under GICv2, and under a GICv3 that has no LPIs.

pub const SIZE: u64 = 0x1000;
/// The shared interrupts that messages can raise, as on QEMU's `virt`.
const FIRST_SPI: usize = 48;
const SPIS: usize = 64;

const MSI_TYPER: u64 = 0x008;
const MSI_SETSPI: u64 = 0x040;
const MSI_IIDR: u64 = 0xfcc;
/// QEMU's product ID.
const PRODUCT: u32 = 0x51 << 20;

pub fn read(offset: u64) -> u32 {
    match offset {
        MSI_TYPER => (FIRST_SPI as u32 + 32) << 16 | SPIS as u32,
        MSI_IIDR => PRODUCT,
        _ => 0,
    }
}

/// The shared interrupt that a write raises.
pub fn write(offset: u64, value: u32) -> Option<usize> {
    let spi = (value as usize & 0x3ff).checked_sub(32 + FIRST_SPI)?;
    (offset == MSI_SETSPI && spi < SPIS).then_some(FIRST_SPI + spi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_select_interrupts_in_range() {
        assert_eq!(read(MSI_TYPER), 80 << 16 | 64);
        assert_eq!(write(MSI_SETSPI, 80), Some(48));
        assert_eq!(write(MSI_SETSPI, 143), Some(111));
        for (offset, value) in [(MSI_SETSPI, 79), (MSI_SETSPI, 144), (MSI_TYPER, 80)] {
            assert_eq!(write(offset, value), None);
        }
    }
}
