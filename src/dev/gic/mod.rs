//! The generic interrupt controller.
//!
//! Interrupts 0..32 (SGIs and PPIs) are banked per vCPU. Shared peripheral
//! interrupts 32..256 live on the distributor.

mod bank;
pub mod v2;

pub use v2::GicV2 as Gic;

/// One bit per vCPU.
pub type CpuMask = u64;

const IRQS: usize = 256;
const SPIS: usize = IRQS - 32;
/// Banks of 32 shared interrupts.
const SPI_BANKS: usize = SPIS / 32;
/// The ID that means "no interrupt".
const SPURIOUS: u32 = 1023;

fn set_bit(word: &mut u32, bit: usize, value: bool) {
    *word = *word & !(1 << bit) | (value as u32) << bit;
}

fn only(cpu: usize) -> CpuMask {
    1 << cpu
}
