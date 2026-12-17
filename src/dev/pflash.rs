//! A parallel NOR flash bank with the Intel command set (CFI 01).
//!
//! UEFI firmware keeps its variables here. The model follows QEMU's: a 32-bit
//! bank of two 16-bit chips with 256 KiB sectors. Changes go through to the
//! backing file at once, so variables survive a crash.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

pub const BANK_SIZE: usize = 64 << 20;
pub const SECTOR_SIZE: usize = 256 << 10;

mod command {
    #[cfg(test)]
    pub const READ_ARRAY: u8 = 0xff;
    pub const PROGRAM: u8 = 0x40;
    pub const PROGRAM_ALTERNATE: u8 = 0x10;
    pub const ERASE: u8 = 0x20;
    pub const CLEAR_STATUS: u8 = 0x50;
    pub const LOCK_SETUP: u8 = 0x60;
    pub const LOCK: u8 = 0x01;
    pub const READ_STATUS: u8 = 0x70;
    pub const READ_ID: u8 = 0x90;
    pub const QUERY: u8 = 0x98;
    pub const CONFIRM: u8 = 0xd0;
    pub const BUFFERED_PROGRAM: u8 = 0xe8;
}

/// Operations finish at once, so the bank is always ready.
const READY: u8 = 1 << 7;
const ERASE_ERROR: u8 = 1 << 5;
const PROGRAM_ERROR: u8 = 1 << 4;

/// Manufacturer and device ID of each chip.
const IDS: [u8; 2] = [0x89, 0x18];

/// What the next bus cycles mean.
enum Mode {
    /// Reads return the contents.
    Array,
    /// Reads return the status register.
    Status,
    Id,
    Query,
    /// The next write holds data for a single program operation.
    Program,
    /// The next write must confirm the erasure.
    Erase,
    Lock,
    /// The next write says how many more words follow the first.
    BufferCount,
    BufferData {
        remaining: usize,
        words: Vec<(usize, usize, u32)>,
    },
}

pub struct Pflash {
    contents: Vec<u8>,
    /// Absent when the variables live only as long as the machine.
    file: Option<File>,
    read_only: bool,
    mode: Mode,
    errors: u8,
}

impl Pflash {
    /// An erased bank without a file.
    pub fn blank() -> Self {
        Self::with_contents(vec![0xff; BANK_SIZE], None, false)
    }

    /// A bank that stores its contents in `file`, which has the bank's size.
    pub fn open(file: File, read_only: bool) -> io::Result<Self> {
        if file.metadata()?.len() != BANK_SIZE as u64 {
            let size = BANK_SIZE >> 20;
            return Err(io::Error::other(format!(
                "expected a {size} MiB flash image"
            )));
        }
        let mut contents = vec![0; BANK_SIZE];
        file.read_exact_at(&mut contents, 0)?;
        Ok(Self::with_contents(contents, Some(file), read_only))
    }

    fn with_contents(contents: Vec<u8>, file: Option<File>, read_only: bool) -> Self {
        Self {
            contents,
            file,
            read_only,
            mode: Mode::Array,
            errors: 0,
        }
    }

    /// Returns to reading the contents, as a machine reset does.
    pub fn reset(&mut self) {
        self.mode = Mode::Array;
        self.errors = 0;
    }

    /// Reads up to 4 bytes.
    pub fn read(&self, offset: u64, size: usize) -> u32 {
        let offset = offset as usize;
        let register = offset / 4;
        let both_chips = |value: u8| value as u32 | (value as u32) << 16;
        let word = match self.mode {
            Mode::Array => {
                let bytes = self.contents.iter().skip(offset).take(size).rev();
                return bytes.fold(0, |value, &byte| value << 8 | byte as u32);
            }
            Mode::Id => both_chips(*IDS.get(register & 0xff).unwrap_or(&0)),
            Mode::Query => both_chips(query(register)),
            _ => both_chips(READY | self.errors),
        };
        word >> (8 * (offset % 4))
    }

    pub fn write(&mut self, offset: u64, size: usize, value: u32) {
        let offset = offset as usize;
        // Both chips receive the same command. Follow the low one.
        let code = value as u8;
        self.mode = match std::mem::replace(&mut self.mode, Mode::Status) {
            Mode::Array | Mode::Status | Mode::Id | Mode::Query => self.command(code),
            Mode::Program => {
                self.program(&[(offset, size, value)]);
                Mode::Status
            }
            Mode::Erase => {
                if code == command::CONFIRM {
                    self.erase(offset & !(SECTOR_SIZE - 1));
                } else {
                    self.errors |= ERASE_ERROR | PROGRAM_ERROR;
                }
                Mode::Status
            }
            // Sectors have no lock state, so there is nothing to change.
            Mode::Lock if matches!(code, command::CONFIRM | command::LOCK) => Mode::Status,
            Mode::Lock => Mode::Array,
            Mode::BufferCount => Mode::BufferData {
                remaining: (value as usize & 0xffff) + 1,
                words: Vec::new(),
            },
            Mode::BufferData {
                remaining: 0,
                words,
            } => {
                if code == command::CONFIRM {
                    self.program(&words);
                } else {
                    self.errors |= PROGRAM_ERROR;
                }
                Mode::Status
            }
            Mode::BufferData {
                remaining,
                mut words,
            } => {
                words.push((offset, size, value));
                Mode::BufferData {
                    remaining: remaining - 1,
                    words,
                }
            }
        };
    }

    /// Starts a command and returns the mode that it selects.
    fn command(&mut self, code: u8) -> Mode {
        match code {
            command::PROGRAM | command::PROGRAM_ALTERNATE => Mode::Program,
            command::ERASE => Mode::Erase,
            command::BUFFERED_PROGRAM => Mode::BufferCount,
            command::LOCK_SETUP => Mode::Lock,
            command::READ_STATUS => Mode::Status,
            command::READ_ID => Mode::Id,
            command::QUERY => Mode::Query,
            command::CLEAR_STATUS => {
                self.errors = 0;
                Mode::Array
            }
            // This is READ_ARRAY, or a probe for another command set.
            _ => Mode::Array,
        }
    }

    fn program(&mut self, words: &[(usize, usize, u32)]) {
        for &(offset, size, value) in words {
            if self.read_only || offset >= BANK_SIZE || !(1..=4).contains(&size) {
                self.errors |= PROGRAM_ERROR;
                return;
            }
            let end = (offset + size).min(BANK_SIZE);
            let bytes = value.to_le_bytes();
            self.contents[offset..end].copy_from_slice(&bytes[..end - offset]);
            if !self.save(offset, end) {
                self.errors |= PROGRAM_ERROR;
            }
        }
    }

    fn erase(&mut self, start: usize) {
        if self.read_only || start > BANK_SIZE - SECTOR_SIZE {
            self.errors |= ERASE_ERROR;
            return;
        }
        let end = start + SECTOR_SIZE;
        self.contents[start..end].fill(0xff);
        if !self.save(start, end) {
            self.errors |= ERASE_ERROR;
        }
    }

    fn save(&self, start: usize, end: usize) -> bool {
        let Some(file) = &self.file else {
            return true;
        };
        file.write_all_at(&self.contents[start..end], start as u64)
            .is_ok()
    }
}

/// One byte of the common flash interface table, which describes one chip.
fn query(register: usize) -> u8 {
    const SECTORS: usize = BANK_SIZE / SECTOR_SIZE;
    const CHIP_SIZE_LOG2: u8 = (BANK_SIZE / 2).trailing_zeros() as u8;
    const CHIP_SECTOR: usize = SECTOR_SIZE / 2;
    match register {
        0x10 => b'Q',
        0x11 => b'R',
        0x12 => b'Y',
        // The Intel command set, with its extended table at 0x31.
        0x13 => 0x01,
        0x15 => 0x31,
        // Supply voltage range, then typical and maximum operation times.
        0x1b => 0x45,
        0x1c => 0x55,
        0x1f | 0x20 => 0x07,
        0x21 => 0x0a,
        0x23..=0x25 => 0x04,
        0x27 => CHIP_SIZE_LOG2,
        // 8-bit and 16-bit interface, with 2 KiB program buffers.
        0x28 => 0x02,
        0x2a => 0x0b,
        // One region of equal sectors: their count less one, then their size.
        0x2c => 0x01,
        0x2d => (SECTORS - 1) as u8,
        0x2e => ((SECTORS - 1) >> 8) as u8,
        0x2f => (CHIP_SECTOR >> 8) as u8,
        0x30 => (CHIP_SECTOR >> 16) as u8,
        0x31 => b'P',
        0x32 => b'R',
        0x33 => b'I',
        0x34 => b'1',
        0x35 => b'0',
        0x3f => 0x01,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes one command to both chips.
    fn send(flash: &mut Pflash, offset: u64, code: u8) {
        flash.write(offset, 4, code as u32 * 0x1_0001);
    }

    #[test]
    fn programs_and_erases() {
        let mut flash = Pflash::blank();
        assert_eq!(flash.read(0x100, 4), u32::MAX);
        send(&mut flash, 0x100, command::PROGRAM);
        flash.write(0x100, 4, 0x1234_5678);
        // The bank reports its status until told to show its contents.
        assert_eq!(flash.read(0x100, 4), 0x0080_0080);
        send(&mut flash, 0, command::READ_ARRAY);
        assert_eq!(flash.read(0x100, 4), 0x1234_5678);
        assert_eq!(flash.read(0x102, 1), 0x34);
        assert_eq!(flash.read(0x102, 4), 0xffff_1234);

        send(&mut flash, 0x200, command::ERASE);
        send(&mut flash, 0x200, command::CONFIRM);
        send(&mut flash, 0, command::READ_ARRAY);
        assert_eq!(flash.read(0x100, 4), u32::MAX);
    }

    #[test]
    fn buffered_program_waits_for_confirmation() {
        let mut flash = Pflash::blank();
        let fill = |flash: &mut Pflash, confirm| {
            send(flash, 0x40, command::BUFFERED_PROGRAM);
            flash.write(0x40, 4, 0x0001_0001);
            flash.write(0x40, 4, 1);
            flash.write(0x44, 4, 2);
            send(flash, 0x40, confirm);
            let status = flash.read(0x40, 4);
            send(flash, 0, command::CLEAR_STATUS);
            (status, flash.read(0x40, 4), flash.read(0x44, 4))
        };
        let aborted = fill(&mut flash, command::READ_ARRAY);
        assert_eq!(aborted, (0x0090_0090, u32::MAX, u32::MAX));
        assert_eq!(fill(&mut flash, command::CONFIRM), (0x0080_0080, 1, 2));
    }

    #[test]
    fn describes_itself() {
        let mut flash = Pflash::blank();
        send(&mut flash, 0x55 * 4, command::QUERY);
        let text: Vec<u8> = (0x10..0x13).map(|i| flash.read(i * 4, 1) as u8).collect();
        assert_eq!(text, b"QRY");
        assert_eq!(flash.read(0x27 * 4, 4), 0x0019_0019);
        // Sector size times sector count is the size of a chip.
        let table = |i: u64| flash.read(i * 4, 1) as usize & 0xff;
        let sector = table(0x2f) << 8 | table(0x30) << 16;
        let sectors = (table(0x2d) | table(0x2e) << 8) + 1;
        assert_eq!(sector * sectors, 1 << 25);
        send(&mut flash, 0, command::READ_ID);
        assert_eq!(flash.read(0, 4), 0x0089_0089);
        assert_eq!(flash.read(4, 4), 0x0018_0018);
    }

    #[test]
    fn changes_reach_the_file_unless_read_only() {
        let path = std::env::temp_dir().join(format!("a64box-pflash-{}", std::process::id()));
        let file = || File::options().read(true).write(true).open(&path).unwrap();
        std::fs::write(&path, [0; 4096]).unwrap();
        assert!(Pflash::open(file(), false).is_err());

        file().set_len(BANK_SIZE as u64).unwrap();
        for read_only in [true, false] {
            let mut flash = Pflash::open(file(), read_only).unwrap();
            send(&mut flash, 8, command::PROGRAM);
            flash.write(8, 4, 0xabcd);
            let failed = flash.read(8, 4) & PROGRAM_ERROR as u32 != 0;
            assert_eq!(failed, read_only);
            let mut image = file();
            std::io::Seek::seek(&mut image, std::io::SeekFrom::End(0)).unwrap();
            let stored = Pflash::open(image, true).unwrap().read(8, 4);
            assert_eq!(stored, if read_only { 0 } else { 0xabcd });
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn invalid_program_cycles_report_errors_without_writing() {
        let mut flash = Pflash::blank();
        for (offset, width) in [(0, 0), (0, 8), (u64::MAX, 4)] {
            for op in [command::PROGRAM, command::BUFFERED_PROGRAM] {
                send(&mut flash, 0, op);
                if op == command::BUFFERED_PROGRAM {
                    flash.write(0, 4, 0);
                }
                flash.write(offset, width, 0);
                if op == command::BUFFERED_PROGRAM {
                    send(&mut flash, 0, command::CONFIRM);
                }
                assert_ne!(flash.read(0, 4) & PROGRAM_ERROR as u32, 0);
                send(&mut flash, 0, command::CLEAR_STATUS);
                assert_eq!(flash.read(0, 4), u32::MAX);
            }
        }
    }

    #[test]
    fn writes_past_the_end_fail_cleanly() {
        let mut flash = Pflash::blank();
        send(&mut flash, 0, command::ERASE);
        send(&mut flash, u64::MAX, command::CONFIRM);
        assert_ne!(flash.read(0, 4) & ERASE_ERROR as u32, 0);
        flash.reset();
        let last = BANK_SIZE as u64 - 2;
        send(&mut flash, last, command::PROGRAM);
        flash.write(last, 4, 0);
        send(&mut flash, 0, command::READ_ARRAY);
        assert_eq!(flash.read(last, 4), 0);
        send(&mut flash, BANK_SIZE as u64, command::PROGRAM);
        flash.write(BANK_SIZE as u64, 4, 0);
        assert_ne!(flash.read(0, 4) & PROGRAM_ERROR as u32, 0);
    }
}
