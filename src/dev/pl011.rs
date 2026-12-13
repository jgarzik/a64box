//! PL011 UART. Transmission is immediate; reception fills a FIFO.

use std::collections::VecDeque;

const FIFO: usize = 256;
const RX: u32 = 1 << 4;
const TX: u32 = 1 << 5;
/// Receive timeout: data waits below the FIFO trigger level.
const RT: u32 = 1 << 6;
/// Peripheral and PrimeCell identification bytes.
const ID: [u8; 8] = [0x11, 0x10, 0x14, 0x00, 0x0d, 0xf0, 0x05, 0xb1];

pub struct Pl011 {
    input: VecDeque<u8>,
    output: Vec<u8>,
    /// Latched transmit interrupt, raised by each write to the data register.
    raw: u32,
    mask: u32,
    control: u32,
    line_control: u32,
    baud: [u32; 2],
    fifo_level: u32,
}

impl Default for Pl011 {
    fn default() -> Self {
        Self {
            input: VecDeque::with_capacity(FIFO),
            output: Vec::with_capacity(64),
            raw: 0,
            mask: 0,
            control: 0,
            line_control: 0,
            baud: [0; 2],
            fifo_level: 0,
        }
    }
}

impl Pl011 {
    /// Queues a received byte. Returns false when the FIFO is full.
    pub fn receive(&mut self, byte: u8) -> bool {
        if self.input.len() >= FIFO {
            return false;
        }
        self.input.push_back(byte);
        true
    }

    pub fn can_receive(&self) -> bool {
        self.input.len() < FIFO
    }

    /// Bytes transmitted since the last clear, without reallocating.
    pub fn output(&self) -> &[u8] {
        &self.output
    }

    pub fn clear_output(&mut self) {
        self.output.clear();
    }

    fn raw_status(&self) -> u32 {
        self.raw | if self.input.is_empty() { 0 } else { RX | RT }
    }

    /// Level of the interrupt output.
    pub fn interrupt(&self) -> bool {
        self.raw_status() & self.mask != 0
    }

    pub fn read(&mut self, offset: u64) -> u64 {
        (match offset {
            0x000 => self.input.pop_front().unwrap_or(0) as u32,
            // Transmit FIFO empty; receive FIFO empty or full.
            0x018 => {
                0x80 | if self.input.is_empty() { 0x10 } else { 0 }
                    | if self.input.len() >= FIFO { 0x40 } else { 0 }
            }
            0x024 => self.baud[0],
            0x028 => self.baud[1],
            0x02c => self.line_control,
            0x030 => self.control,
            0x034 => self.fifo_level,
            0x038 => self.mask,
            0x03c => self.raw_status(),
            0x040 => self.raw_status() & self.mask,
            0xfe0..=0xfff => ID[(offset as usize - 0xfe0) / 4] as u32,
            _ => 0,
        }) as u64
    }

    pub fn write(&mut self, offset: u64, value: u64) {
        let value = value as u32;
        match offset {
            0x000 => {
                self.output.push(value as u8);
                self.raw |= TX;
            }
            0x024 => self.baud[0] = value,
            0x028 => self.baud[1] = value,
            0x02c => self.line_control = value,
            0x030 => self.control = value,
            0x034 => self.fifo_level = value,
            0x038 => self.mask = value,
            0x044 => self.raw &= !value,
            _ => (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transmit_raises_and_clears() {
        let mut uart = Pl011::default();
        uart.write(0, b'h' as u64);
        uart.write(0, b'i' as u64);
        assert_eq!(uart.output(), b"hi");
        uart.clear_output();
        assert!(uart.output().is_empty());
        assert!(!uart.interrupt());
        uart.write(0x38, TX as u64);
        assert!(uart.interrupt());
        assert_eq!(uart.read(0x40), TX as u64);
        uart.write(0x44, TX as u64);
        assert!(!uart.interrupt());
    }

    #[test]
    fn receive_is_level_triggered() {
        let mut uart = Pl011::default();
        uart.write(0x38, RX as u64);
        assert_eq!(uart.read(0x18) & 0x10, 0x10);
        assert!(uart.receive(b'a') && uart.receive(b'b'));
        assert!(uart.interrupt());
        assert_eq!(uart.read(0x18) & 0x10, 0);
        assert_eq!(uart.read(0), b'a' as u64);
        assert!(uart.interrupt());
        assert_eq!(uart.read(0), b'b' as u64);
        assert!(!uart.interrupt());
        assert_eq!(uart.read(0), 0);
    }

    #[test]
    fn fifo_bounds_and_identification() {
        let mut uart = Pl011::default();
        for _ in 0..FIFO {
            assert!(uart.receive(1));
        }
        assert!(!uart.receive(1) && !uart.can_receive());
        assert_eq!(uart.read(0x18) & 0x40, 0x40);
        assert_eq!(uart.read(0xfe0), 0x11);
        assert_eq!(uart.read(0xffc), 0xb1);
    }
}
