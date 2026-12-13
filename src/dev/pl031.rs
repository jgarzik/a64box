//! PL031 real-time clock: seconds since the Unix epoch, with one alarm.
//!
//! The device keeps only an offset from host time, so guest time follows
//! the host clock and a guest that sets the clock moves just its own view.
//! Callers pass the host time in, which keeps the model deterministic
//! under test.

/// Peripheral and PrimeCell identification bytes.
const ID: [u8; 8] = [0x31, 0x10, 0x14, 0x00, 0x0d, 0xf0, 0x05, 0xb1];

#[derive(Default)]
pub struct Pl031 {
    /// Guest seconds minus host seconds.
    offset: u32,
    /// Last value written to RTCLR.
    load: u32,
    alarm: u32,
    /// The alarm has been set and has not fired yet.
    armed: bool,
    mask: bool,
    raw: bool,
}

impl Pl031 {
    fn time(&self, host_seconds: u64) -> u32 {
        (host_seconds as u32).wrapping_add(self.offset)
    }

    /// Whether an alarm is armed and waiting for host time to advance.
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Latches the alarm interrupt once guest time reaches the match value.
    pub fn poll(&mut self, host_seconds: u64) {
        if self.armed && self.time(host_seconds).wrapping_sub(self.alarm) < 0x8000_0000 {
            self.armed = false;
            self.raw = true;
        }
    }

    /// Level of the interrupt output.
    pub fn interrupt(&self) -> bool {
        self.raw && self.mask
    }

    pub fn read(&mut self, offset: u64, host_seconds: u64) -> u64 {
        self.poll(host_seconds);
        (match offset {
            0x000 => self.time(host_seconds),
            0x004 => self.alarm,
            0x008 => self.load,
            // The clock is always enabled.
            0x00c => 1,
            0x010 => self.mask as u32,
            0x014 => self.raw as u32,
            0x018 => self.interrupt() as u32,
            0xfe0..=0xfff => ID[(offset as usize - 0xfe0) / 4] as u32,
            _ => 0,
        }) as u64
    }

    pub fn write(&mut self, offset: u64, value: u64, host_seconds: u64) {
        let value = value as u32;
        match offset {
            0x004 => {
                self.alarm = value;
                self.armed = true;
            }
            0x008 => {
                self.load = value;
                self.offset = value.wrapping_sub(host_seconds as u32);
            }
            0x010 => self.mask = value & 1 != 0,
            0x01c if value & 1 != 0 => self.raw = false,
            _ => (),
        }
        self.poll(host_seconds);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_host_time_until_set() {
        let mut rtc = Pl031::default();
        assert_eq!(rtc.read(0, 1_700_000_000), 1_700_000_000);
        assert_eq!(rtc.read(0, 1_700_000_005), 1_700_000_005);
        // Loading a time moves the guest's view only; RTCLR reads back what was loaded.
        rtc.write(8, 1000, 1_700_000_005);
        assert_eq!(rtc.read(0, 1_700_000_005), 1000);
        assert_eq!(rtc.read(0, 1_700_000_065), 1060);
        assert_eq!(rtc.read(8, 1_700_000_065), 1000);
        assert_eq!(rtc.read(0xc, 0), 1);
        assert_eq!(rtc.read(0xfe0, 0), 0x31);
        assert_eq!(rtc.read(0xff0, 0), 0x0d);
    }

    #[test]
    fn alarm_fires_once_and_clears() {
        let mut rtc = Pl031::default();
        rtc.write(4, 110, 100);
        rtc.write(0x10, 1, 100);
        rtc.poll(109);
        assert!(!rtc.interrupt());
        rtc.poll(110);
        assert!(rtc.interrupt());
        assert_eq!((rtc.read(0x14, 111), rtc.read(0x18, 111)), (1, 1));
        rtc.write(0x1c, 1, 111);
        assert!(!rtc.interrupt());
        // Time stays past the match value, but the alarm does not refire.
        rtc.poll(200);
        assert!(!rtc.interrupt());
        // A masked alarm latches without raising the line.
        rtc.write(0x10, 0, 200);
        rtc.write(4, 150, 200);
        assert_eq!(rtc.read(0x14, 200), 1);
        assert!(!rtc.interrupt());
    }

    #[test]
    fn alarm_handles_32bit_wraparound() {
        let mut rtc = Pl031::default();
        rtc.write(8, (u32::MAX - 2) as u64, 100);
        rtc.write(4, 2, 100);
        rtc.write(0x10, 1, 100);
        rtc.poll(104); // guest time = 1, before alarm = 2
        assert!(!rtc.interrupt());
        rtc.poll(105); // guest time = 2, matches alarm
        assert!(rtc.interrupt());
    }
}
