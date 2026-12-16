//! The generic interrupt controller.
//!
//! Interrupts 0..32 (SGIs and PPIs) are banked per vCPU. Shared peripheral
//! interrupts 32..256 live on the distributor.

mod bank;
mod v2;
pub mod v2m;
mod v3;

use v2::GicV2;
use v3::GicV3;
pub use v3::{ICC_IGRPEN0, is_interface_register};

/// One bit per vCPU.
pub type CpuMask = u64;

const IRQS: usize = 256;
const SPIS: usize = IRQS - 32;
/// Banks of 32 shared interrupts.
const SPI_BANKS: usize = SPIS / 32;
/// The ID that means "no interrupt".
const SPURIOUS: u32 = 1023;

/// CPUs per cluster (affinity level 1). One ICC_SGI1R write reaches a cluster.
const CLUSTER: u64 = 16;

/// The MPIDR affinity fields of vCPU `cpu`.
pub fn affinity(cpu: usize) -> u64 {
    let cpu = cpu as u64;
    ((cpu / CLUSTER) << 8) + cpu % CLUSTER
}

/// The vCPU index that affinity fields name. It may exceed the vCPU count.
pub fn cpu_at(affinity: u64) -> Option<usize> {
    let (aff0, cluster) = (affinity & 0xff, affinity >> 8);
    (aff0 < CLUSTER && cluster < 256).then_some((cluster * CLUSTER + aff0) as usize)
}

fn set_bit(word: &mut u32, bit: usize, value: bool) {
    *word = *word & !(1 << bit) | (value as u32) << bit;
}

fn only(cpu: usize) -> CpuMask {
    1 << cpu
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V2,
    V3,
}

impl Version {
    pub fn max_cpus(self) -> usize {
        match self {
            Self::V2 => v2::MAX_CPUS,
            Self::V3 => v3::MAX_CPUS,
        }
    }

    /// The MMIO regions, as `(offset, size)` from the GIC base: the distributor,
    /// then the CPU interface (GICv2) or the redistributors (GICv3).
    pub fn regions(self, vcpus: usize) -> [(u64, u64); 2] {
        match self {
            Self::V2 => [(0, v2::INTERFACE), (v2::INTERFACE, v2::INTERFACE)],
            Self::V3 => [
                (0, v3::DISTRIBUTOR_SIZE),
                (v3::REDISTRIBUTORS, vcpus as u64 * v3::REDISTRIBUTOR_SIZE),
            ],
        }
    }
}

pub enum Gic {
    V2(Box<GicV2>),
    V3(Box<GicV3>),
}

impl Gic {
    pub fn new(version: Version, vcpus: usize) -> Self {
        match version {
            Version::V2 => Self::V2(Box::new(GicV2::new(vcpus))),
            Version::V3 => Self::V3(Box::new(GicV3::new(vcpus))),
        }
    }

    /// Drives a private peripheral interrupt line on `cpu`, IDs 16 to 31.
    pub fn set_private(&mut self, cpu: usize, id: usize, level: bool) {
        match self {
            Self::V2(gic) => gic.set_private(cpu, id, level),
            Self::V3(gic) => gic.set_private(cpu, id, level),
        }
    }

    /// Drives shared peripheral interrupt `spi`, which is ID `32 + spi`.
    /// Returns `true` iff the line level changed.
    pub fn set_shared(&mut self, spi: usize, level: bool) -> bool {
        match self {
            Self::V2(gic) => gic.set_shared(spi, level),
            Self::V3(gic) => gic.set_shared(spi, level),
        }
    }

    /// Latches `spi` pending, as a message does.
    pub fn signal_shared(&mut self, spi: usize) {
        match self {
            Self::V2(gic) => gic.signal_shared(spi),
            Self::V3(gic) => gic.signal_shared(spi),
        }
    }

    /// The vCPUs that `spi` is routed to.
    #[inline]
    pub fn spi_targets(&self, spi: usize) -> CpuMask {
        match self {
            Self::V2(gic) => gic.spi_targets(spi),
            Self::V3(gic) => gic.spi_targets(spi),
        }
    }

    /// Whether the IRQ output to `cpu` is asserted.
    #[inline]
    pub fn pending(&self, cpu: usize) -> bool {
        match self {
            Self::V2(gic) => gic.pending(cpu),
            Self::V3(gic) => gic.pending(cpu),
        }
    }

    /// Reads an MMIO register. Returns its value and the vCPUs whose
    /// deliverable IRQ state may have changed.
    pub fn read(&mut self, cpu: usize, offset: u64, size: usize) -> (u64, CpuMask) {
        match self {
            Self::V2(gic) => {
                let value = gic.read(cpu, offset, size);
                (value, gic.affected_by_read(cpu, offset, value))
            }
            Self::V3(gic) => (gic.read(offset, size), 0),
        }
    }

    /// Applies an MMIO write and returns the vCPUs whose deliverable IRQ state
    /// may have changed.
    pub fn write(&mut self, cpu: usize, offset: u64, size: usize, value: u64) -> CpuMask {
        match self {
            Self::V2(gic) => gic.write(cpu, offset, size, value),
            Self::V3(gic) => gic.write(offset, size, value),
        }
    }

    /// Reads a GICv3 CPU interface register. `None` means it is undefined.
    pub fn read_interface(&mut self, cpu: usize, k: u16) -> Option<u64> {
        match self {
            Self::V2(_) => None,
            Self::V3(gic) => gic.read_interface(cpu, k),
        }
    }

    /// Writes a GICv3 CPU interface register and returns the vCPUs whose IRQ
    /// state may have changed. `None` means it is undefined.
    pub fn write_interface(&mut self, cpu: usize, k: u16, value: u64) -> Option<CpuMask> {
        match self {
            Self::V2(_) => None,
            Self::V3(gic) => gic.write_interface(cpu, k, value),
        }
    }
}
