//! Device models for the virt board.

pub mod gic;
#[expect(unsafe_code)]
pub mod net_tap;
pub mod net_user;
pub mod pci;
pub mod pflash;
pub mod pl011;
pub mod pl031;
#[expect(unsafe_code)]
pub mod qcow2;
#[expect(unsafe_code)]
pub mod virtio;
#[expect(unsafe_code)]
pub mod virtio_blk;
pub mod virtio_net;
pub mod virtio_pci;
pub mod virtio_rng;

use crate::ram::Ram;
use virtio::{Interrupts, RingFeatures, VirtioBlock};
use virtio_net::VirtioNet;
use virtio_rng::VirtioRng;

/// One VirtIO device, on either transport.
pub enum VirtioDev {
    Block(VirtioBlock),
    Net(VirtioNet),
    Rng(VirtioRng),
}

impl VirtioDev {
    #[inline]
    pub fn interrupt(&self) -> bool {
        match self {
            Self::Block(dev) => dev.interrupt(),
            Self::Net(dev) => dev.interrupt(),
            Self::Rng(dev) => dev.interrupt(),
        }
    }

    pub fn interrupts_mut(&mut self) -> &mut Interrupts {
        match self {
            Self::Block(dev) => &mut dev.mmio.interrupts,
            Self::Net(dev) => &mut dev.mmio.interrupts,
            Self::Rng(dev) => &mut dev.mmio.interrupts,
        }
    }

    /// The VirtIO device type.
    pub fn device_id(&self) -> u32 {
        match self {
            Self::Block(dev) => dev.mmio.device_id,
            Self::Net(dev) => dev.mmio.device_id,
            Self::Rng(dev) => dev.mmio.device_id,
        }
    }

    pub fn queue_count(&self) -> usize {
        match self {
            Self::Block(dev) => dev.mmio.queue_count(),
            Self::Net(dev) => dev.mmio.queue_count(),
            Self::Rng(dev) => dev.mmio.queue_count(),
        }
    }

    pub fn msix_vectors(&self) -> Option<usize> {
        match self {
            Self::Net(dev) => dev.pci_vectors(),
            Self::Block(_) | Self::Rng(_) => None,
        }
    }

    pub fn set_ring_features(&mut self, features: RingFeatures) {
        match self {
            Self::Block(dev) => dev.mmio.ring_features = features,
            Self::Net(dev) => dev.mmio.ring_features = features,
            Self::Rng(dev) => dev.mmio.ring_features = features,
        }
    }

    /// The PCI class code that QEMU gives this device.
    pub fn pci_class(&self) -> u32 {
        match self {
            Self::Block(_) => 0x01_00_00,
            Self::Net(_) => 0x02_00_00,
            Self::Rng(_) => 0x00_ff_00,
        }
    }

    /// Reads a register for the PCI transport. See [`virtio::VirtioMmio::read_back`].
    pub fn read_back(&self, offset: u64) -> u32 {
        match self {
            Self::Block(dev) => dev.mmio.read_back(offset, dev.features()),
            Self::Net(dev) => dev.mmio.read_back(offset, dev.features()),
            Self::Rng(dev) => dev.mmio.read_back(offset, dev.features()),
        }
    }

    pub fn read(&self, offset: u64, size: usize) -> u64 {
        match self {
            Self::Block(dev) => dev.read(offset, size),
            Self::Net(dev) => dev.read(offset, size),
            Self::Rng(dev) => dev.read(offset, size),
        }
    }

    pub fn write(&mut self, offset: u64, value: u64, ram: &Ram) {
        match self {
            Self::Block(dev) => dev.write(offset, value, ram),
            Self::Net(dev) => dev.write(offset, value, ram),
            Self::Rng(dev) => dev.write(offset, value, ram),
        }
    }
}
