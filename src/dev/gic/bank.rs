//! The per-interrupt state that GICv2 and GICv3 share.

use super::set_bit;

/// A distributor register that covers 32 consecutive interrupts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    Group,
    SetEnable,
    ClearEnable,
    SetPending,
    ClearPending,
    SetActive,
    ClearActive,
    /// Priority bytes, starting at this interrupt of the bank.
    Priority(usize),
    /// Trigger configuration of one half of the bank.
    Config(usize),
}

impl Register {
    /// Finds the bank index and register at a distributor offset.
    pub fn locate(offset: u64) -> Option<(usize, Self)> {
        let bits = |register| Some(((offset as usize & 0x7f) / 4, register));
        match offset {
            0x080..=0x0ff => bits(Self::Group),
            0x100..=0x17f => bits(Self::SetEnable),
            0x180..=0x1ff => bits(Self::ClearEnable),
            0x200..=0x27f => bits(Self::SetPending),
            0x280..=0x2ff => bits(Self::ClearPending),
            0x300..=0x37f => bits(Self::SetActive),
            0x380..=0x3ff => bits(Self::ClearActive),
            0x400..=0x7ff => {
                let id = offset as usize - 0x400;
                Some((id / 32, Self::Priority(id % 32)))
            }
            0xc00..=0xcff => {
                let half = (offset as usize - 0xc00) / 4;
                Some((half / 2, Self::Config(half % 2)))
            }
            _ => None,
        }
    }
}

/// State of 32 consecutive interrupts.
///
/// A level-sensitive input stays pending while its line is high. Software and
/// message-signalled interrupts latch until they are acknowledged.
#[derive(Clone, Default)]
pub struct Bank {
    pub enabled: u32,
    pub latched: u32,
    pub level: u32,
    pub active: u32,
    pub group: u32,
    pub config: [u32; 2],
    pub priority: [u8; 32],
}

impl Bank {
    /// Interrupts that are pending, enabled and not already being handled.
    #[inline]
    pub fn deliverable(&self) -> u32 {
        (self.latched | self.level) & self.enabled & !self.active
    }

    /// The members of `set` that satisfy `keep`.
    #[inline]
    pub fn select(&self, mut set: u32, keep: impl Fn(usize) -> bool) -> u32 {
        let mut kept = 0;
        while set != 0 {
            let bit = set.trailing_zeros();
            kept |= (keep(bit as usize) as u32) << bit;
            set &= set - 1;
        }
        kept
    }

    /// The most urgent member of `set` with its priority. The lowest ID wins a tie.
    #[inline]
    pub fn highest(&self, mut set: u32) -> Option<(usize, u8)> {
        let mut best: Option<(usize, u8)> = None;
        while set != 0 {
            let bit = set.trailing_zeros() as usize;
            let priority = self.priority[bit];
            if best.is_none_or(|(_, urgent)| priority < urgent) {
                best = Some((bit, priority));
            }
            set &= set - 1;
        }
        best
    }

    /// Drives one input line. Returns whether its level changed.
    pub fn set_level(&mut self, bit: usize, level: bool) -> bool {
        let before = self.level;
        set_bit(&mut self.level, bit, level);
        before != self.level
    }

    pub fn acknowledge(&mut self, bit: usize) {
        set_bit(&mut self.latched, bit, false);
        set_bit(&mut self.active, bit, true);
    }

    pub fn read(&self, register: Register, size: usize) -> u32 {
        match register {
            Register::Group => self.group,
            Register::SetEnable | Register::ClearEnable => self.enabled,
            Register::SetPending | Register::ClearPending => self.latched | self.level,
            Register::SetActive | Register::ClearActive => self.active,
            Register::Config(half) => self.config[half],
            Register::Priority(first) => self
                .priority
                .iter()
                .skip(first)
                .take(size)
                .rev()
                .fold(0, |value, &byte| value << 8 | byte as u32),
        }
    }

    pub fn write(&mut self, register: Register, size: usize, value: u32) {
        match register {
            Register::Group => self.group = value,
            Register::SetEnable => self.enabled |= value,
            Register::ClearEnable => self.enabled &= !value,
            Register::SetPending => self.latched |= value,
            Register::ClearPending => self.latched &= !value,
            Register::SetActive => self.active |= value,
            Register::ClearActive => self.active &= !value,
            Register::Config(half) => self.config[half] = value,
            Register::Priority(first) => {
                let bytes = value.to_le_bytes();
                let slots = self.priority.iter_mut().skip(first);
                for (slot, byte) in slots.zip(bytes).take(size) {
                    *slot = byte;
                }
            }
        }
    }
}
