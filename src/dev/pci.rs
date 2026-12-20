//! PCI building blocks: configuration space, MSI-X and the root bus.
//!
//! The bus follows QEMU's `virt` machine with its low ECAM window. Bus 0 holds
//! a host bridge and up to 31 single-function VirtIO devices. Reads that no
//! function claims return all ones, as on real hardware.

use super::VirtioDev;
use super::virtio_pci::VirtioPci;
use crate::ram::Ram;
use std::sync::{Arc, Mutex};

/// 32-bit memory window for BARs.
pub const MEMORY_BASE: u64 = 0x1000_0000;
pub const MEMORY_SIZE: u64 = 0x2eff_0000;
/// Port I/O window. No function has an I/O BAR.
pub const PORT_BASE: u64 = 0x3eff_0000;
pub const PORT_SIZE: u64 = 0x1_0000;
pub const ECAM_BASE: u64 = 0x3f00_0000;
pub const ECAM_SIZE: u64 = 0x100_0000;
/// One megabyte of ECAM describes one bus.
pub const BUSES: u32 = (ECAM_SIZE >> 20) as u32;
/// Shared peripheral interrupt of INTA. INTB to INTD follow.
pub const INTX_SPI: usize = 3;
pub const INTX_PINS: usize = 4;
/// Device numbers on bus 0. The host bridge is device 0.
pub const SLOTS: usize = 32;

pub const VENDOR_ID: usize = 0x00;
pub const DEVICE_ID: usize = 0x02;
const COMMAND: usize = 0x04;
const STATUS: usize = 0x06;
const REVISION: usize = 0x08;
const BAR0: usize = 0x10;
const SUBSYSTEM_VENDOR_ID: usize = 0x2c;
const SUBSYSTEM_ID: usize = 0x2e;
const CAPABILITIES: usize = 0x34;
const INTERRUPT_LINE: usize = 0x3c;
const INTERRUPT_PIN: usize = 0x3d;
const FIRST_CAPABILITY: usize = 0x40;

const COMMAND_MEMORY: u16 = 1 << 1;
const COMMAND_BUS_MASTER: u16 = 1 << 2;
const COMMAND_INTX_DISABLE: u16 = 1 << 10;
const STATUS_CAPABILITIES: u16 = 1 << 4;

/// The four interrupt lines and the message path out of the bus.
pub trait Host {
    /// Performs a device's message write.
    fn message(&self, address: u64, data: u32);
    /// Drives one of the four shared interrupt lines, 0 to 3.
    fn line(&self, pin: usize, level: bool);
}

/// What a function's configuration header says it is.
pub struct Identity {
    pub vendor: u16,
    pub device: u16,
    pub revision: u8,
    /// Base class, subclass and programming interface.
    pub class: u32,
    pub subsystem: (u16, u16),
}

/// A type 0 configuration header and its capability list.
pub struct ConfigSpace {
    bytes: [u8; 256],
    /// Bits the guest can change.
    writable: [u8; 256],
    /// Where the next capability goes, and the pointer that must name it.
    end: usize,
    link: usize,
}

impl ConfigSpace {
    pub fn new(identity: &Identity) -> Self {
        let mut space = Self {
            bytes: [0; 256],
            writable: [0; 256],
            end: FIRST_CAPABILITY,
            link: CAPABILITIES,
        };
        space.set(VENDOR_ID, &identity.vendor.to_le_bytes());
        space.set(DEVICE_ID, &identity.device.to_le_bytes());
        let class = identity.class << 8 | identity.revision as u32;
        space.set(REVISION, &class.to_le_bytes());
        space.set(SUBSYSTEM_VENDOR_ID, &identity.subsystem.0.to_le_bytes());
        space.set(SUBSYSTEM_ID, &identity.subsystem.1.to_le_bytes());

        let command = COMMAND_MEMORY | COMMAND_BUS_MASTER | COMMAND_INTX_DISABLE;
        space.allow(COMMAND, &command.to_le_bytes());
        space.allow(INTERRUPT_LINE, &[0xff]);
        space
    }

    fn set(&mut self, at: usize, bytes: &[u8]) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
    }

    /// Lets the guest change the bits set in `mask`.
    pub fn allow(&mut self, at: usize, mask: &[u8]) {
        self.writable[at..at + mask.len()].copy_from_slice(mask);
    }

    /// Declares a 32-bit memory BAR. Its size is a power of two, and the
    /// hardwired low address bits tell the guest that size.
    pub fn add_memory_bar(&mut self, index: usize, size: u32) {
        assert!(size.is_power_of_two() && size >= 16);
        self.allow(BAR0 + 4 * index, &(!(size - 1)).to_le_bytes());
    }

    pub fn use_interrupt_pin(&mut self) {
        self.bytes[INTERRUPT_PIN] = 1;
    }

    /// Appends a capability and returns its offset. `body` follows the two
    /// header bytes.
    pub fn add_capability(&mut self, id: u8, body: &[u8]) -> usize {
        let at = self.end;
        self.bytes[self.link] = at as u8;
        self.set(at, &[id, 0]);
        self.set(at + 2, body);
        self.link = at + 1;
        self.end = (at + 2 + body.len()).next_multiple_of(4);
        self.set(STATUS, &STATUS_CAPABILITIES.to_le_bytes());
        at
    }

    pub fn read(&self, at: usize, size: usize) -> u32 {
        (0..size).fold(0, |value, i| {
            value | (self.bytes.get(at + i).copied().unwrap_or(0) as u32) << (8 * i)
        })
    }

    pub fn write(&mut self, at: usize, size: usize, value: u32) {
        let bytes = value.to_le_bytes();
        for (i, &byte) in bytes.iter().enumerate().take(size) {
            if let Some(old) = self.bytes.get_mut(at + i) {
                let mask = self.writable[at + i];
                *old = *old & !mask | byte & mask;
            }
        }
    }

    fn command(&self) -> u16 {
        self.read(COMMAND, 2) as u16
    }

    /// The address a memory BAR decodes, while decoding is enabled.
    pub fn bar(&self, index: usize) -> Option<u64> {
        let base = self.read(BAR0 + 4 * index, 4) as u64;
        (self.command() & COMMAND_MEMORY != 0).then_some(base)
    }

    pub fn intx_disabled(&self) -> bool {
        self.command() & COMMAND_INTX_DISABLE != 0
    }
}

/// An MSI-X table with its pending bits. Vectors past the table are unused.
pub struct Msix {
    /// Message address (low, high), message data and vector control.
    table: Vec<[u32; 4]>,
    pending: u128,
    enabled: bool,
    masked: bool,
}

impl Msix {
    pub const CAPABILITY: u8 = 0x11;
    /// Maximum vectors supported in one 4 KiB MSI-X BAR (`0x800 / 16 = 128`),
    /// matching [`crate::dev::virtio::MAX_QUEUE_COUNT`] + 1 config vector.
    pub const MAX_VECTORS: usize = 128;
    /// The guest-writable bits of the message control register.
    pub const CONTROL_WRITABLE: u16 = Self::ENABLE | Self::MASK_ALL;
    const ENABLE: u16 = 1 << 15;
    const MASK_ALL: u16 = 1 << 14;
    const VECTOR_MASKED: u32 = 1;
    /// Offset of the pending bits in the MSI-X BAR.
    pub const PENDING: u64 = 0x800;

    pub fn new(vectors: usize) -> Self {
        assert!((1..=Self::MAX_VECTORS).contains(&vectors));
        Self {
            table: vec![[0, 0, 0, Self::VECTOR_MASKED]; vectors],
            pending: 0,
            enabled: false,
            masked: false,
        }
    }

    pub fn vectors(&self) -> usize {
        self.table.len()
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Sends the vector's message, or holds it while the vector is masked.
    pub fn raise(&mut self, vector: u16, host: &dyn Host) {
        let Some(&[low, high, data, control]) = self.table.get(vector as usize) else {
            return;
        };
        if self.masked || control & Self::VECTOR_MASKED != 0 {
            self.pending |= 1u128 << vector;
        } else {
            self.pending &= !(1u128 << vector);
            host.message((high as u64) << 32 | low as u64, data);
        }
    }

    /// Retries held messages after the guest unmasks something.
    fn release(&mut self, host: &dyn Host) {
        let mut held = std::mem::take(&mut self.pending);
        if !self.enabled {
            return;
        }
        while held != 0 {
            let vector = held.trailing_zeros() as u16;
            self.raise(vector, host);
            held &= held - 1;
        }
    }

    pub fn set_control(&mut self, control: u16, host: &dyn Host) {
        self.enabled = control & Self::ENABLE != 0;
        self.masked = control & Self::MASK_ALL != 0;
        self.release(host);
    }

    pub fn read(&self, offset: u64) -> u32 {
        if let Some(pba) = offset.checked_sub(Self::PENDING) {
            let word = pba / 4;
            return if pba.is_multiple_of(4) && word < 4 {
                (self.pending >> (32 * word)) as u32
            } else {
                0
            };
        }
        let (vector, word) = (offset as usize / 16, offset as usize / 4 % 4);
        self.table.get(vector).map_or(0, |entry| entry[word])
    }

    pub fn write(&mut self, offset: u64, value: u32, host: &dyn Host) {
        if offset >= Self::PENDING {
            return;
        }
        let (vector, word) = (offset as usize / 16, offset as usize / 4 % 4);
        if let Some(entry) = self.table.get_mut(vector) {
            entry[word] = value;
            self.release(host);
        }
    }
}

/// The four shared interrupt lines, as the slots that assert each.
#[derive(Default)]
pub struct Lines(Mutex<[u32; INTX_PINS]>);

impl Lines {
    /// Sets INTA of `slot`, which drives one of the four lines in rotation.
    /// The caller holds the device lock, so levels arrive in order.
    pub fn set(&self, slot: usize, level: bool, host: &dyn Host) {
        let pin = slot % INTX_PINS;
        let mut lines = self.0.lock().unwrap();
        let asserted = lines[pin] & !(1 << slot) | (level as u32) << slot;
        if asserted != lines[pin] {
            lines[pin] = asserted;
            host.line(pin, asserted != 0);
        }
    }
}

/// Bus 0 of the root complex.
pub struct PciBus {
    bridge: ConfigSpace,
    functions: Vec<VirtioPci>,
}

impl PciBus {
    /// Places each device in its slot, 1 to 31.
    pub fn new(devices: Vec<(usize, VirtioDev)>) -> Self {
        // QEMU's generic PCI Express host bridge.
        let bridge = ConfigSpace::new(&Identity {
            vendor: 0x1b36,
            device: 0x0008,
            revision: 0,
            class: 0x06_00_00,
            subsystem: (0x1af4, 0x1100),
        });
        let lines = Arc::new(Lines::default());
        let functions = devices
            .into_iter()
            .map(|(slot, device)| VirtioPci::new(slot, device, Arc::clone(&lines)))
            .collect();
        Self { bridge, functions }
    }

    pub fn functions(&self) -> &[VirtioPci] {
        &self.functions
    }

    pub fn decodes(pa: u64) -> bool {
        (MEMORY_BASE..ECAM_BASE + ECAM_SIZE).contains(&pa)
    }

    /// Splits an ECAM offset into a device number on bus 0 and a register.
    fn config_register(offset: u64) -> Option<(usize, usize)> {
        // Address bits name a bus, device, function and register.
        let (device, function) = (offset as usize >> 15, offset >> 12 & 7);
        (function == 0 && device < SLOTS).then_some((device, offset as usize & 0xfff))
    }

    /// Reads `size` bytes, at most 4.
    pub fn read(&self, pa: u64, size: usize, host: &dyn Host) -> u64 {
        let absent = u32::MAX >> (32 - 8 * size.clamp(1, 4));
        let Some(offset) = pa.checked_sub(ECAM_BASE) else {
            let mut claims = self.functions.iter().map(|f| f.read_memory(pa, size, host));
            return claims.find_map(|value| value).unwrap_or(absent) as u64;
        };
        let value = match Self::config_register(offset) {
            Some((0, register)) => Some(self.bridge.read(register, size)),
            Some((slot, register)) => self
                .function(slot)
                .map(|function| function.read_config(register, size, host)),
            None => None,
        };
        value.unwrap_or(absent) as u64
    }

    pub fn write(&self, pa: u64, size: usize, value: u64, ram: &Ram, host: &dyn Host) {
        let value = value as u32;
        let Some(offset) = pa.checked_sub(ECAM_BASE) else {
            let mut functions = self.functions.iter();
            functions.any(|f| f.write_memory(pa, value, ram, host).is_some());
            return;
        };
        if let Some((slot, register)) = Self::config_register(offset)
            && let Some(function) = self.function(slot)
        {
            function.write_config(register, size, value, ram, host);
        }
    }

    fn function(&self, slot: usize) -> Option<&VirtioPci> {
        self.functions
            .iter()
            .find(|function| function.slot() == slot)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Records what devices send.
    #[derive(Default)]
    pub struct FakeHost {
        pub messages: Mutex<Vec<(u64, u32)>>,
        pub levels: Mutex<[bool; INTX_PINS]>,
    }

    impl Host for FakeHost {
        fn message(&self, address: u64, data: u32) {
            self.messages.lock().unwrap().push((address, data));
        }
        fn line(&self, pin: usize, level: bool) {
            self.levels.lock().unwrap()[pin] = level;
        }
    }

    fn space() -> ConfigSpace {
        ConfigSpace::new(&Identity {
            vendor: 0x1af4,
            device: 0x1042,
            revision: 1,
            class: 0x01_00_00,
            subsystem: (0x1af4, 0x1100),
        })
    }

    #[test]
    fn header_protects_read_only_fields_and_sizes_bars() {
        let mut space = space();
        space.add_memory_bar(0, 0x4000);
        space.write(VENDOR_ID, 4, 0);
        assert_eq!(space.read(VENDOR_ID, 4), 0x1042_1af4);
        assert_eq!(space.read(REVISION, 4), 0x0100_0001);
        space.write(BAR0, 4, u32::MAX);
        assert_eq!(space.read(BAR0, 4), 0xffff_c000);
        space.write(BAR0 + 4, 4, u32::MAX);
        assert_eq!(space.read(BAR0 + 4, 4), 0);
        space.write(BAR0, 4, 0x1000_4000);
        assert_eq!(space.bar(0), None);
        space.write(COMMAND, 2, 0xffff);
        assert_eq!(space.command(), 0x406);
        assert_eq!(space.bar(0), Some(0x1000_4000));
        // Accesses that run past the header do nothing.
        space.write(0xfff, 4, u32::MAX);
        assert_eq!(space.read(0xfff, 4), 0);
    }

    #[test]
    fn capabilities_form_a_list() {
        let mut space = space();
        let first = space.add_capability(0x09, &[5; 5]);
        let second = space.add_capability(0x11, &[7; 2]);
        assert_eq!((first, second), (0x40, 0x48));
        assert_eq!(space.read(CAPABILITIES, 1), 0x40);
        assert_eq!(space.read(first, 4), 0x0505_4809);
        assert_eq!(space.read(second, 4), 0x0707_0011);
        assert_eq!(space.read(STATUS, 2) as u16, STATUS_CAPABILITIES);
    }

    #[test]
    fn masked_messages_wait() {
        let host = FakeHost::default();
        let mut msix = Msix::new(2);
        msix.set_control(Msix::ENABLE, &host);
        msix.write(16, 0x0802_0040, &host);
        msix.write(16 + 8, 81, &host);
        msix.raise(1, &host);
        assert!(host.messages.lock().unwrap().is_empty());
        assert_eq!(msix.read(Msix::PENDING), 0b10);
        // Unmasking the vector is not enough while the function is masked.
        msix.set_control(Msix::ENABLE | Msix::MASK_ALL, &host);
        msix.write(16 + 12, 0, &host);
        assert!(host.messages.lock().unwrap().is_empty());
        msix.set_control(Msix::ENABLE, &host);
        assert_eq!(*host.messages.lock().unwrap(), [(0x0802_0040, 81)]);
        assert_eq!(msix.read(Msix::PENDING), 0);
        // A vector past the table, such as "no vector", sends nothing.
        msix.raise(0xffff, &host);
        msix.write(0x100, 1, &host);
        assert_eq!(host.messages.lock().unwrap().len(), 1);
    }

    #[test]
    fn msix_scales_past_thirty_two_vectors_to_full_bar() {
        let host = FakeHost::default();
        let mut msix = Msix::new(Msix::MAX_VECTORS);
        msix.set_control(Msix::ENABLE, &host);

        let vectors = [0u16, 31, 32, 65, 127];
        for &v in &vectors {
            let base = v as u64 * 16;
            msix.write(base, 0x0802_0040, &host);
            msix.write(base + 8, 80 + v as u32, &host);
            msix.raise(v, &host);
        }
        assert!(host.messages.lock().unwrap().is_empty());
        assert_eq!(msix.read(Msix::PENDING), (1 << 0) | (1 << 31));
        assert_eq!(msix.read(Msix::PENDING + 4), 1 << 0);
        assert_eq!(msix.read(Msix::PENDING + 8), 1 << 1);
        assert_eq!(msix.read(Msix::PENDING + 12), 1 << 31);
        assert_eq!(msix.read(Msix::PENDING + 16), 0);

        // Writes to the read-only PBA do nothing.
        msix.write(Msix::PENDING, 0, &host);
        assert_eq!(msix.read(Msix::PENDING), (1 << 0) | (1 << 31));

        // Unmasking each vector delivers its held message and clears its bit.
        for &v in &vectors {
            msix.write(v as u64 * 16 + 12, 0, &host);
        }
        assert_eq!(
            *host.messages.lock().unwrap(),
            vec![
                (0x0802_0040, 80),
                (0x0802_0040, 111),
                (0x0802_0040, 112),
                (0x0802_0040, 145),
                (0x0802_0040, 207),
            ]
        );
        for word in 0..4 {
            assert_eq!(msix.read(Msix::PENDING + 4 * word), 0);
        }
    }

    #[test]
    #[should_panic]
    fn msix_rejects_vectors_past_bar_capacity() {
        Msix::new(Msix::MAX_VECTORS + 1);
    }

    #[test]
    fn absent_functions_read_as_ones() {
        let bus = PciBus::new(Vec::new());
        let host = FakeHost::default();
        assert_eq!(bus.read(ECAM_BASE, 4, &host), 0x0008_1b36);
        assert_eq!(bus.read(ECAM_BASE + 0x8000, 4, &host), 0xffff_ffff);
        assert_eq!(bus.read(ECAM_BASE + 0x1000, 2, &host), 0xffff);
        assert_eq!(bus.read(ECAM_BASE + (1 << 20), 4, &host), 0xffff_ffff);
        assert_eq!(bus.read(MEMORY_BASE, 1, &host), 0xff);
        assert_eq!(bus.read(PORT_BASE, 4, &host), 0xffff_ffff);
    }

    #[test]
    fn devices_share_a_line() {
        let lines = Lines::default();
        let host = FakeHost::default();
        lines.set(1, true, &host);
        lines.set(5, true, &host);
        lines.set(1, false, &host);
        assert!(host.levels.lock().unwrap()[1]);
        lines.set(5, false, &host);
        assert!(!host.levels.lock().unwrap()[1]);
    }
}
