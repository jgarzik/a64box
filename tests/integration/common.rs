//! Shared helpers and tiny AArch64 bare-metal `Image` builder for integration tests.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory that cleans up automatically on drop.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("armemu-itest-{}-{tag}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::File::create(&p).unwrap().write_all(bytes).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Runs the compiled `armemu` binary with a bounded deadline so hung guests fail fast.
pub fn armemu_env(args: &[&str], envs: &[(&str, &str)], timeout: Duration) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_armemu"));
    cmd.args(args)
        .env_remove("ARMEMU_DEBUG")
        .env_remove("ARMEMU_STATS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    let deadline = Instant::now() + timeout;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            let _ = child.kill();
            let out = child.wait_with_output().unwrap();
            panic!(
                "armemu {args:?} (envs={envs:?}) timed out after {timeout:?}\nstdout={}\nstderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    child.wait_with_output().unwrap()
}

pub fn armemu(args: &[&str]) -> Output {
    armemu_env(args, &[], Duration::from_secs(30))
}

/// Minimal AArch64 bare-metal Linux `Image` builder (loaded at `0x4000_0000`).
pub struct Asm {
    words: Vec<u32>,
}

#[allow(dead_code)]
impl Asm {
    pub fn new() -> Self {
        let mut words = vec![0x1400_0010]; // b +64 over the arm64 Image header
        words.resize(16, 0);
        Self { words }
    }

    pub fn pos(&self) -> usize {
        self.words.len()
    }

    pub fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    pub fn patch(&mut self, idx: usize, word: u32) {
        self.words[idx] = word;
    }

    pub fn movz(&mut self, rd: u32, imm16: u16, hw: u32) {
        self.emit(0xd280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn movk(&mut self, rd: u32, imm16: u16, hw: u32) {
        self.emit(0xf280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn mov_imm64(&mut self, rd: u32, val: u64) {
        self.movz(rd, val as u16, 0);
        for hw in 1..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xffff) as u16;
            if chunk != 0 {
                self.movk(rd, chunk, hw);
            }
        }
    }

    pub fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(0x9100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn sub_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(0xd100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn subs_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.emit(0xf100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn cmp_imm(&mut self, rn: u32, imm12: u32) {
        self.subs_imm(31, rn, imm12);
    }

    pub fn cmp_reg(&mut self, rn: u32, rm: u32) {
        self.emit(0xeb00_001f | ((rm & 31) << 16) | ((rn & 31) << 5));
    }

    pub fn add_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x8b00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn lsr_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        // UBFM Xd, Xn, #shift, #63
        self.emit(0xd340_fc00 | ((shift & 63) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn and_imm_0xf(&mut self, rd: u32, rn: u32) {
        // AND Xd, Xn, #0xf -> N=1, immr=0, imms=3
        self.emit(0x9240_0c00 | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn b_rel(&mut self, rel_words: i32) {
        self.emit(0x1400_0000 | ((rel_words as u32) & 0x03ff_ffff));
    }

    pub fn b_cond_rel(&mut self, cond: u32, rel_words: i32) {
        self.emit(0x5400_0000 | (((rel_words as u32) & 0x7ffff) << 5) | (cond & 0xf));
    }

    pub fn cbz_rel(&mut self, rt: u32, rel_words: i32) {
        self.emit(0xb400_0000 | (((rel_words as u32) & 0x7ffff) << 5) | (rt & 31));
    }

    pub fn cbnz_rel(&mut self, rt: u32, rel_words: i32) {
        self.emit(0xb500_0000 | (((rel_words as u32) & 0x7ffff) << 5) | (rt & 31));
    }

    pub fn ldr_w(&mut self, rt: u32, rn: u32, byte_off: u32) {
        assert_eq!(byte_off % 4, 0);
        self.emit(0xb940_0000 | (((byte_off / 4) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn str_w(&mut self, rt: u32, rn: u32, byte_off: u32) {
        assert_eq!(byte_off % 4, 0);
        self.emit(0xb900_0000 | (((byte_off / 4) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn ldr_x(&mut self, rt: u32, rn: u32, byte_off: u32) {
        assert_eq!(byte_off % 8, 0);
        self.emit(0xf940_0000 | (((byte_off / 8) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn str_x(&mut self, rt: u32, rn: u32, byte_off: u32) {
        assert_eq!(byte_off % 8, 0);
        self.emit(0xf900_0000 | (((byte_off / 8) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn strh_w(&mut self, rt: u32, rn: u32, byte_off: u32) {
        assert_eq!(byte_off % 2, 0);
        self.emit(0x7900_0000 | (((byte_off / 2) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn ldrh_w(&mut self, rt: u32, rn: u32, byte_off: u32) {
        assert_eq!(byte_off % 2, 0);
        self.emit(0x7940_0000 | (((byte_off / 2) & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn ldrb_w(&mut self, rt: u32, rn: u32, byte_off: u32) {
        self.emit(0x3940_0000 | ((byte_off & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn strb_w(&mut self, rt: u32, rn: u32, byte_off: u32) {
        self.emit(0x3900_0000 | ((byte_off & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    pub fn dmb_sy(&mut self) {
        self.emit(0xd503_3fbf);
    }

    pub fn dsb_sy(&mut self) {
        self.emit(0xd503_3f9f);
    }

    pub fn isb(&mut self) {
        self.emit(0xd503_3fdf);
    }

    pub fn hvc0(&mut self) {
        self.emit(0xd400_0002);
    }

    /// Enables FP/AdvSIMD at EL1 (`CPACR_EL1.FPEN = 0b11`).
    pub fn enable_fp(&mut self) {
        self.movz(0, 0x0030, 1); // 0x0030_0000
        self.emit(0xd518_1040); // msr cpacr_el1, x0
        self.isb();
    }

    pub fn psci_power_off(&mut self) {
        self.movz(0, 0x8400, 1);
        self.movk(0, 0x0008, 0);
        self.hvc0();
    }

    pub fn psci_reset(&mut self) {
        self.movz(0, 0x8400, 1);
        self.movk(0, 0x0009, 0);
        self.hvc0();
    }

    pub fn psci_cpu_off(&mut self) {
        self.movz(0, 0x8400, 1);
        self.movk(0, 0x0002, 0);
        self.hvc0();
    }

    /// Prints an ASCII string over PL011 UART (`0x0900_0000`), clobbering `x19` and `x20`.
    pub fn print_str(&mut self, text: &[u8]) {
        self.movz(19, 0x0900, 1);
        for &b in text {
            self.movz(20, b as u16, 0);
            self.strb_w(20, 19, 0);
        }
    }

    /// Prints `reg` (any register other than `x19..=x23`) as 16 lowercase hex chars + `\n`.
    /// Clobbers `x19..=x23`.
    pub fn print_hex64(&mut self, reg: u32) {
        assert!(reg < 19);
        self.movz(19, 0x0900, 1); // UART base
        self.movz(20, 60, 0); // shift = 60
        let loop_idx = self.pos();
        // LSRV x21, reg, x20
        self.emit(0x9ac0_2400 | (20 << 16) | (reg << 5) | 21);
        self.and_imm_0xf(21, 21);
        self.cmp_imm(21, 10);
        // b.lt +2 (skip 'a'-'0'-10 add)
        self.b_cond_rel(0xb, 2);
        self.add_imm(21, 21, (b'a' - b'0' - 10) as u32);
        self.add_imm(21, 21, b'0' as u32);
        self.strb_w(21, 19, 0);
        self.subs_imm(20, 20, 4);
        // b.ge loop_idx
        let rel = (loop_idx as i32) - (self.pos() as i32);
        self.b_cond_rel(0xa, rel);
        self.movz(21, b'\n' as u16, 0);
        self.strb_w(21, 19, 0);
    }

    pub fn build(self) -> Vec<u8> {
        let mut bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let img_size = (bytes.len().next_multiple_of(4096) + 0x20_0000) as u64;
        bytes[16..24].copy_from_slice(&img_size.to_le_bytes());
        bytes[24..32].copy_from_slice(&2u64.to_le_bytes()); // little-endian, 4 KiB pages
        bytes[56..60].copy_from_slice(b"ARM\x64");
        bytes
    }
}

/// Convenience helper building a minimal bare-metal image that prints `text` and powers off.
pub fn hello_image(text: &[u8]) -> Vec<u8> {
    let mut a = Asm::new();
    a.print_str(text);
    a.psci_power_off();
    a.build()
}
