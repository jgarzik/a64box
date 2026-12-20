//! The modern VirtIO-PCI transport.
//!
//! Each function wraps one device and turns common-configuration accesses
//! into the equivalent VirtIO-MMIO register accesses, so both transports share
//! the device models and one register file.
//!
//! Lock order: `config`, then the device, then `delivery`, then [`Lines`].

use super::VirtioDev;
use super::pci::{ConfigSpace, Host, Identity, Lines, Msix};
use super::virtio::{Interrupts, register};
use crate::ram::Ram;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const VENDOR: u16 = 0x1af4;
/// Modern device IDs are this plus the VirtIO device type.
const MODERN_DEVICE: u16 = 0x1040;
const SUBSYSTEM: (u16, u16) = (VENDOR, 0x1100);

/// BAR 0 holds the VirtIO structures, one page each.
const VIRTIO_BAR: usize = 0;
const VIRTIO_BAR_SIZE: u32 = 0x4000;
const COMMON: u64 = 0x0000;
const ISR: u64 = 0x1000;
const DEVICE_CONFIG: u64 = 0x2000;
const NOTIFY: u64 = 0x3000;
const NOTIFY_STRIDE: u32 = 4;

/// BAR 1 holds the MSI-X table and pending bits.
const MSIX_BAR: usize = 1;
const MSIX_BAR_SIZE: u32 = 0x1000;

/// The value of a vector register that selects no vector.
const NO_VECTOR: u16 = 0xffff;
/// A BAR that does not decode.
const UNMAPPED: u64 = u64::MAX;

const VENDOR_CAPABILITY: u8 = 0x09;
/// Structure types of the VirtIO vendor capability.
const CAP_COMMON: u8 = 1;
const CAP_NOTIFY: u8 = 2;
const CAP_ISR: u8 = 3;
const CAP_DEVICE: u8 = 4;
const CAP_WINDOW: u8 = 5;

/// Common configuration fields that have no MMIO register.
const CONFIG_VECTOR: u64 = 0x10;
const QUEUE_COUNT: u64 = 0x12;
const QUEUE_VECTOR: u64 = 0x1a;
const QUEUE_ENABLE: u64 = 0x1c;
const QUEUE_NOTIFY_OFFSET: u64 = 0x1e;
const DEVICE_STATUS: u64 = 0x14;
const QUEUE_ADDRESSES: u64 = 0x20;
const QUEUE_ADDRESSES_END: u64 = 0x37;

/// The MMIO register behind a common configuration field.
fn mmio_register(field: u64) -> Option<u64> {
    Some(match field {
        0x00 => register::DEVICE_FEATURES_SELECT,
        0x04 => register::DEVICE_FEATURES,
        0x08 => register::DRIVER_FEATURES_SELECT,
        0x0c => register::DRIVER_FEATURES,
        DEVICE_STATUS => register::STATUS,
        0x15 => register::CONFIG_GENERATION,
        0x16 => register::QUEUE_SELECT,
        0x18 => register::QUEUE_SIZE,
        QUEUE_ENABLE => register::QUEUE_READY,
        QUEUE_ADDRESSES..=QUEUE_ADDRESSES_END => {
            let queue_part = (field - QUEUE_ADDRESSES) / 8;
            let half = field & 4;
            let parts = [
                register::QUEUE_DESCRIPTORS,
                register::QUEUE_AVAILABLE,
                register::QUEUE_USED,
            ];
            parts[queue_part as usize] + half
        }
        _ => return None,
    })
}

/// How interrupts leave the function.
struct Delivery {
    msix: Option<Msix>,
    config_vector: u16,
    queue_vectors: Vec<u16>,
    intx_disabled: bool,
}

pub struct VirtioPci {
    slot: usize,
    device: Arc<Mutex<VirtioDev>>,
    config: Mutex<ConfigSpace>,
    /// Offset of the configuration access window capability.
    window: usize,
    msix_control: Option<usize>,
    /// Decoded BAR addresses, kept out of `config` for lock-free matching.
    bars: [AtomicU64; 2],
    delivery: Mutex<Delivery>,
    lines: Arc<Lines>,
}

/// The body of a VirtIO vendor capability, after its two header bytes.
fn virtio_capability(kind: u8, offset: u64, length: u32, extra: Option<u32>) -> Vec<u8> {
    let len = if extra.is_some() { 20 } else { 16 };
    let mut body = vec![len, kind, VIRTIO_BAR as u8, 0, 0, 0];
    body.extend_from_slice(&(offset as u32).to_le_bytes());
    body.extend_from_slice(&length.to_le_bytes());
    body.extend(extra.into_iter().flat_map(u32::to_le_bytes));
    body
}

impl VirtioPci {
    pub fn new(slot: usize, device: VirtioDev, lines: Arc<Lines>) -> Self {
        let queues = device.queue_count();
        let msix_count = device
            .msix_vectors()
            .unwrap_or(queues + 1)
            .min(Msix::MAX_VECTORS);
        let msix = (msix_count > 0).then(|| Msix::new(msix_count));

        let mut config = ConfigSpace::new(&Identity {
            vendor: VENDOR,
            device: MODERN_DEVICE + device.device_id() as u16,
            revision: 1,
            class: device.pci_class(),
            subsystem: SUBSYSTEM,
        });
        config.add_memory_bar(VIRTIO_BAR, VIRTIO_BAR_SIZE);
        if msix.is_some() {
            config.add_memory_bar(MSIX_BAR, MSIX_BAR_SIZE);
        }
        config.use_interrupt_pin();

        const PAGE: u32 = 0x1000;
        for (kind, offset, extra) in [
            (CAP_COMMON, COMMON, None),
            (CAP_NOTIFY, NOTIFY, Some(NOTIFY_STRIDE)),
            (CAP_ISR, ISR, None),
            (CAP_DEVICE, DEVICE_CONFIG, None),
        ] {
            let body = virtio_capability(kind, offset, PAGE, extra);
            config.add_capability(VENDOR_CAPABILITY, &body);
        }
        // This window reaches the BARs through configuration space. The guest
        // sets its BAR, offset and length, then accesses the data register.
        let body = virtio_capability(CAP_WINDOW, 0, 0, Some(0));
        let window = config.add_capability(VENDOR_CAPABILITY, &body);
        config.allow(window + 4, &[0xff]);
        config.allow(window + 8, &[0xff; 8]);

        let msix_control = msix.as_ref().map(|msix| {
            let control = (msix.vectors() - 1) as u16;
            let table = MSIX_BAR as u32;
            let pending = Msix::PENDING as u32 | MSIX_BAR as u32;
            let mut body = control.to_le_bytes().to_vec();
            body.extend_from_slice(&table.to_le_bytes());
            body.extend_from_slice(&pending.to_le_bytes());
            let ctrl = config.add_capability(Msix::CAPABILITY, &body) + 2;
            config.allow(ctrl, &Msix::CONTROL_WRITABLE.to_le_bytes());
            ctrl
        });

        Self {
            slot,
            device: Arc::new(Mutex::new(device)),
            config: Mutex::new(config),
            window,
            msix_control,
            bars: [AtomicU64::new(UNMAPPED), AtomicU64::new(UNMAPPED)],
            delivery: Mutex::new(Delivery {
                msix,
                config_vector: NO_VECTOR,
                queue_vectors: vec![NO_VECTOR; queues],
                intx_disabled: false,
            }),
            lines,
        }
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn device(&self) -> &Arc<Mutex<VirtioDev>> {
        &self.device
    }

    /// Sends a message per cause when MSI-X is on, else drives INTA. The
    /// caller holds the device lock.
    pub fn deliver(&self, interrupts: &mut Interrupts, host: &dyn Host) {
        let mut delivery = self.delivery.lock().unwrap();
        self.deliver_locked(&mut delivery, interrupts, host);
    }

    fn deliver_locked(
        &self,
        delivery: &mut Delivery,
        interrupts: &mut Interrupts,
        host: &dyn Host,
    ) {
        let Some(msix) = delivery.msix.as_mut().filter(|m| m.enabled()) else {
            let level = interrupts.line() && !delivery.intx_disabled;
            self.lines.set(self.slot, level, host);
            return;
        };
        let mut causes = interrupts.take_causes();
        while causes != 0 {
            let cause = causes.trailing_zeros();
            let vector = if cause == Interrupts::CONFIG_CAUSE {
                delivery.config_vector
            } else {
                delivery.queue_vectors[cause as usize]
            };
            msix.raise(vector, host);
            causes &= causes - 1;
        }
    }

    pub fn read_config(&self, at: usize, size: usize, host: &dyn Host) -> u32 {
        let config = self.config.lock().unwrap();
        match self.window_target(&config, at) {
            Some(offset) => self.read_virtio(offset, size, host),
            None => config.read(at, size),
        }
    }

    pub fn write_config(&self, at: usize, size: usize, value: u32, ram: &Ram, host: &dyn Host) {
        let mut config = self.config.lock().unwrap();
        if let Some(offset) = self.window_target(&config, at) {
            self.write_virtio(offset, value, ram, host);
        } else {
            config.write(at, size, value);
            self.apply_config(&config, host);
        }
    }

    /// Mirrors decoding and interrupt controls out of configuration space.
    fn apply_config(&self, config: &ConfigSpace, host: &dyn Host) {
        for (index, bar) in self.bars.iter().enumerate() {
            let addr = if index == 1 && self.msix_control.is_none() {
                UNMAPPED
            } else {
                config.bar(index).unwrap_or(UNMAPPED)
            };
            bar.store(addr, Ordering::Release);
        }
        let mut device = self.device.lock().unwrap();
        let mut delivery = self.delivery.lock().unwrap();
        let was_msix = delivery.msix.as_ref().is_some_and(Msix::enabled);
        delivery.intx_disabled = config.intx_disabled();
        if let (Some(ctrl_off), Some(msix)) = (self.msix_control, delivery.msix.as_mut()) {
            let control = config.read(ctrl_off, 2) as u16;
            msix.set_control(control, host);
        }
        if !was_msix && delivery.msix.as_ref().is_some_and(Msix::enabled) {
            // Deassert INTx once on MSI-X transition instead of locking `Lines` per IRQ.
            self.lines.set(self.slot, false, host);
        }
        self.deliver_locked(&mut delivery, device.interrupts_mut(), host);
    }

    /// The BAR 0 offset behind the window's data register, if `at` names it.
    fn window_target(&self, config: &ConfigSpace, at: usize) -> Option<u64> {
        let first = at.checked_sub(self.window + 16).filter(|&i| i < 4)?;
        let bar = config.read(self.window + 4, 1) as usize;
        let offset = config.read(self.window + 8, 4) as u64 + first as u64;
        (bar == VIRTIO_BAR && offset < VIRTIO_BAR_SIZE as u64).then_some(offset)
    }

    /// Offset of `pa` in BAR `index`.
    fn bar_offset(&self, index: usize, size: u32, pa: u64) -> Option<u64> {
        let offset = pa.checked_sub(self.bars[index].load(Ordering::Acquire))?;
        (offset < size as u64).then_some(offset)
    }

    /// Reads a BAR. `None` means that this function does not decode `pa`.
    pub fn read_memory(&self, pa: u64, size: usize, host: &dyn Host) -> Option<u32> {
        if let Some(offset) = self.bar_offset(VIRTIO_BAR, VIRTIO_BAR_SIZE, pa) {
            return Some(self.read_virtio(offset, size, host));
        }
        let offset = self.bar_offset(MSIX_BAR, MSIX_BAR_SIZE, pa)?;
        let delivery = self.delivery.lock().unwrap();
        let word = delivery.msix.as_ref()?.read(offset & !3);
        Some(word >> (8 * (offset & 3)))
    }

    /// Writes a BAR. `None` means that this function does not decode `pa`.
    pub fn write_memory(&self, pa: u64, value: u32, ram: &Ram, host: &dyn Host) -> Option<()> {
        if let Some(offset) = self.bar_offset(VIRTIO_BAR, VIRTIO_BAR_SIZE, pa) {
            self.write_virtio(offset, value, ram, host);
        } else {
            let offset = self.bar_offset(MSIX_BAR, MSIX_BAR_SIZE, pa)?;
            let mut delivery = self.delivery.lock().unwrap();
            delivery.msix.as_mut()?.write(offset, value, host);
        }
        Some(())
    }

    fn read_virtio(&self, offset: u64, size: usize, host: &dyn Host) -> u32 {
        let mut device = self.device.lock().unwrap();
        match offset {
            ..ISR => self.read_common(&device, offset),
            ISR => {
                // Reading the status acknowledges it.
                let interrupts = device.interrupts_mut();
                let status = interrupts.take_status();
                self.deliver(interrupts, host);
                status
            }
            DEVICE_CONFIG..NOTIFY => {
                device.read(register::CONFIG + offset - DEVICE_CONFIG, size) as u32
            }
            _ => 0,
        }
    }

    fn read_common(&self, device: &VirtioDev, field: u64) -> u32 {
        if let Some(at) = mmio_register(field) {
            return device.read_back(at);
        }
        let selected = device.read_back(register::QUEUE_SELECT) as usize;
        let delivery = self.delivery.lock().unwrap();
        let value = match field {
            CONFIG_VECTOR => delivery.config_vector,
            QUEUE_VECTOR => {
                let vectors = &delivery.queue_vectors;
                vectors.get(selected).copied().unwrap_or(NO_VECTOR)
            }
            QUEUE_COUNT => delivery.queue_vectors.len() as u16,
            // Doorbells are in queue order.
            QUEUE_NOTIFY_OFFSET => selected as u16,
            _ => 0,
        };
        value as u32
    }

    fn write_virtio(&self, offset: u64, value: u32, ram: &Ram, host: &dyn Host) {
        let mut device = self.device.lock().unwrap();
        let before = *device.interrupts_mut();
        match offset {
            ..ISR => self.write_common(&mut device, offset, value, ram),
            DEVICE_CONFIG..NOTIFY => {
                let at = register::CONFIG + offset - DEVICE_CONFIG;
                device.write(at, value as u64, ram);
            }
            NOTIFY.. => {
                let queue = (offset - NOTIFY) / NOTIFY_STRIDE as u64;
                device.write(register::QUEUE_NOTIFY, queue, ram);
            }
            _ => (),
        }
        let interrupts = device.interrupts_mut();
        if *interrupts != before {
            self.deliver(interrupts, host);
        }
    }

    fn write_common(&self, device: &mut VirtioDev, field: u64, value: u32, ram: &Ram) {
        if let Some(at) = mmio_register(field) {
            if field == DEVICE_STATUS && value as u8 == 0 {
                self.reset_vectors();
            }
            // A driver that accepts the maximum size need not write it.
            if field == QUEUE_ENABLE {
                let size = device.read_back(register::QUEUE_SIZE);
                device.write(register::QUEUE_SIZE, size as u64, ram);
            }
            device.write(at, value as u64, ram);
            return;
        }

        let selected = device.read_back(register::QUEUE_SELECT) as usize;
        let mut delivery = self.delivery.lock().unwrap();
        // A vector that the table lacks reads back as "no vector".
        let available = delivery
            .msix
            .as_ref()
            .is_some_and(|msix| (value as usize) < msix.vectors());
        let vector = if available { value as u16 } else { NO_VECTOR };
        match field {
            CONFIG_VECTOR => delivery.config_vector = vector,
            QUEUE_VECTOR => {
                if let Some(slot) = delivery.queue_vectors.get_mut(selected) {
                    *slot = vector;
                }
            }
            _ => (),
        }
    }

    fn reset_vectors(&self) {
        let mut delivery = self.delivery.lock().unwrap();
        delivery.config_vector = NO_VECTOR;
        delivery.queue_vectors.fill(NO_VECTOR);
    }
}

#[cfg(test)]
mod tests {
    use super::super::pci::tests::FakeHost;
    use super::*;
    use crate::dev::virtio::DESC_WRITE;

    const BASE: u64 = 0x4000_0000;
    const DESCRIPTORS: u64 = BASE + 0x1000;
    const AVAILABLE: u64 = BASE + 0x2000;
    const USED: u64 = BASE + 0x3000;
    const DATA: u64 = BASE + 0x4000;
    const BAR0: u64 = 0x1000_0000;
    const BAR1: u64 = 0x1000_4000;
    const COMMAND: usize = 4;
    const ENABLE_MSIX: u32 = 1 << 15;

    /// An entropy device with its BARs mapped, and a driver's view of it.
    struct Driver {
        function: VirtioPci,
        host: FakeHost,
        ram: Ram,
        requests: u16,
    }

    impl Driver {
        fn new() -> Self {
            let device = VirtioDev::Rng(Default::default());
            let driver = Self {
                function: VirtioPci::new(1, device, Arc::default()),
                host: FakeHost::default(),
                ram: Ram::new(BASE, 1 << 16).unwrap(),
                requests: 0,
            };
            assert_eq!(driver.function.read_memory(BAR0, 4, &driver.host), None);
            driver.configure(0x10, 4, BAR0 as u32);
            driver.configure(0x14, 4, BAR1 as u32);
            driver.configure(COMMAND, 2, 6);
            driver
        }

        fn configure(&self, at: usize, size: usize, value: u32) {
            let (ram, host) = (&self.ram, &self.host);
            self.function.write_config(at, size, value, ram, host);
        }

        fn config(&self, at: usize, size: usize) -> u32 {
            self.function.read_config(at, size, &self.host)
        }

        fn set(&self, pa: u64, value: u32) {
            let (ram, host) = (&self.ram, &self.host);
            self.function.write_memory(pa, value, ram, host).unwrap();
        }

        fn get(&self, pa: u64) -> u32 {
            self.function.read_memory(pa, 4, &self.host).unwrap()
        }

        /// Negotiates VERSION_1 and starts queue 0 at its default size.
        fn start(&self) {
            self.set(BAR0 + DEVICE_STATUS, 3);
            self.set(BAR0 + 0x08, 1);
            self.set(BAR0 + 0x0c, 1);
            self.set(BAR0 + DEVICE_STATUS, 11);
            assert_eq!(self.get(BAR0 + DEVICE_STATUS), 11);
            for (i, address) in [DESCRIPTORS, AVAILABLE, USED].into_iter().enumerate() {
                self.set(BAR0 + QUEUE_ADDRESSES + 8 * i as u64, address as u32);
            }
            self.set(BAR0 + QUEUE_ENABLE, 1);
            self.set(BAR0 + DEVICE_STATUS, 15);
        }

        /// Asks for 64 bytes of entropy and checks that they arrive.
        fn request(&mut self) {
            let mut descriptor = [0; 16];
            descriptor[..8].copy_from_slice(&DATA.to_le_bytes());
            descriptor[8..12].copy_from_slice(&64u32.to_le_bytes());
            descriptor[12..14].copy_from_slice(&DESC_WRITE.to_le_bytes());
            self.ram.write_bytes(DESCRIPTORS, &descriptor).unwrap();
            self.requests += 1;
            let index = self.requests.to_le_bytes();
            self.ram.write_bytes(AVAILABLE + 2, &index).unwrap();
            self.set(BAR0 + NOTIFY, 0);
            assert_eq!(self.ram.read_u16(USED + 2), Some(self.requests));
        }

        fn line(&self) -> bool {
            self.host.levels.lock().unwrap()[1]
        }

        fn messages(&self) -> Vec<(u64, u32)> {
            std::mem::take(&mut *self.host.messages.lock().unwrap())
        }
    }

    #[test]
    fn identifies_as_a_modern_device() {
        let driver = Driver::new();
        assert_eq!(driver.config(0, 4), 0x1044_1af4);
        assert_eq!(driver.config(8, 4), 0x00ff_0001);
        // Walk the capability list as a driver does.
        let mut kinds = Vec::new();
        let mut at = driver.config(0x34, 1) as usize;
        while at != 0 {
            let id = driver.config(at, 1) as u8;
            kinds.push((
                id,
                if id == VENDOR_CAPABILITY {
                    driver.config(at + 3, 1)
                } else {
                    0
                },
            ));
            at = driver.config(at + 1, 1) as usize;
        }
        let expected = [(9, 1), (9, 2), (9, 3), (9, 4), (9, 5), (0x11, 0)];
        assert_eq!(kinds, expected);
        assert_eq!(driver.config(driver.function.msix_control.unwrap(), 2), 1);
    }

    #[test]
    fn common_configuration_reads_back() {
        let driver = Driver::new();
        assert_eq!(driver.get(BAR0 + QUEUE_COUNT), 1);
        assert_eq!(driver.get(BAR0 + 0x18), 64);
        driver.start();
        assert_eq!(driver.get(BAR0 + 0x18), 64);
        assert_eq!(driver.get(BAR0 + QUEUE_ENABLE), 1);
        assert_eq!(driver.get(BAR0 + QUEUE_ADDRESSES + 16), USED as u32);
        assert_eq!(driver.get(BAR0 + QUEUE_VECTOR), 0xffff);
        driver.set(BAR0 + QUEUE_VECTOR, 1);
        assert_eq!(driver.get(BAR0 + QUEUE_VECTOR), 1);
        // The table has two vectors, so the third is refused.
        driver.set(BAR0 + QUEUE_VECTOR, 2);
        assert_eq!(driver.get(BAR0 + QUEUE_VECTOR), 0xffff);
        // An absent queue has no size.
        driver.set(BAR0 + 0x16, 1);
        assert_eq!(driver.get(BAR0 + 0x18), 0);
        driver.set(BAR0 + DEVICE_STATUS, 0);
        assert_eq!(driver.get(BAR0 + 0x16), 0);
        assert_eq!(driver.get(BAR0 + QUEUE_ENABLE), 0);
    }

    #[test]
    fn line_interrupt_follows_the_status_register() {
        let mut driver = Driver::new();
        driver.start();
        driver.request();
        assert!(driver.line());
        // The guest can disable the line without losing the interrupt.
        driver.configure(COMMAND, 2, 0x406);
        assert!(!driver.line());
        driver.configure(COMMAND, 2, 6);
        assert!(driver.line());
        assert_eq!(driver.get(BAR0 + ISR), 1);
        assert!(!driver.line());
        assert_eq!(driver.get(BAR0 + ISR), 0);
        assert!(driver.messages().is_empty());
    }

    #[test]
    fn each_queue_sends_its_own_message() {
        let mut driver = Driver::new();
        let control = driver.function.msix_control.unwrap();
        driver.configure(control, 2, ENABLE_MSIX);
        for (word, value) in [(4, 0x0802_0040), (5, 0), (6, 81), (7, 0)] {
            driver.set(BAR1 + 4 * word, value);
        }
        driver.start();
        driver.set(BAR0 + QUEUE_VECTOR, 1);
        driver.request();
        assert_eq!(driver.messages(), [(0x0802_0040, 81)]);
        assert!(!driver.line());
        driver.request();
        assert_eq!(driver.messages().len(), 1);

        // While the function is masked the message is held, and sent once.
        driver.configure(control, 2, ENABLE_MSIX | 1 << 14);
        driver.request();
        driver.request();
        assert!(driver.messages().is_empty());
        assert_eq!(driver.get(BAR1 + Msix::PENDING), 2);
        driver.configure(control, 2, ENABLE_MSIX);
        assert_eq!(driver.messages().len(), 1);
    }

    #[test]
    fn configuration_window_reaches_the_structures() {
        let driver = Driver::new();
        let window = driver.function.window;
        driver.configure(window + 8, 4, QUEUE_COUNT as u32);
        driver.configure(window + 12, 4, 2);
        assert_eq!(driver.config(window + 16, 2), 1);
        driver.configure(window + 8, 4, DEVICE_STATUS as u32);
        driver.configure(window + 16, 1, 3);
        assert_eq!(driver.get(BAR0 + DEVICE_STATUS), 3);
        // A window outside BAR 0 is inert.
        driver.configure(window + 8, 4, 0xffff_fff0);
        driver.configure(window + 16, 4, 1);
        assert_eq!(driver.config(window + 16, 4), 0);
    }

    #[test]
    fn custom_msix_vectors_sizes_or_disables_msix() {
        use crate::dev::net_user::UserNet;
        use crate::dev::virtio_net::{NetBackend, VirtioNet};

        let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        let mut net0 = VirtioNet::with_queues(
            mac,
            NetBackend::User(Box::new(UserNet::new(mac, &[]).unwrap())),
            4,
            1,
            true,
        );
        net0.set_pci_vectors(0);
        let pci0 = VirtioPci::new(1, VirtioDev::Net(net0), Arc::default());
        assert!(pci0.msix_control.is_none());
        assert!(pci0.delivery.lock().unwrap().msix.is_none());

        let mut net10 = VirtioNet::with_queues(
            mac,
            NetBackend::User(Box::new(UserNet::new(mac, &[]).unwrap())),
            4,
            1,
            true,
        );
        net10.set_pci_vectors(10);
        let pci10 = VirtioPci::new(2, VirtioDev::Net(net10), Arc::default());
        assert!(pci10.msix_control.is_some());
        assert_eq!(
            pci10
                .delivery
                .lock()
                .unwrap()
                .msix
                .as_ref()
                .unwrap()
                .vectors(),
            10
        );
    }
}
