//! Device models for the virt board.

pub mod gic;
pub mod net_tap;
pub mod net_user;
pub mod pl011;
pub mod pl031;
pub mod qcow2;
pub mod virtio;
pub mod virtio_net;
pub mod virtio_rng;

use crate::ram::Ram;
use virtio::VirtioBlock;
use virtio_net::VirtioNet;
use virtio_rng::VirtioRng;

/// One VirtIO-MMIO device attached to a board transport slot.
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
