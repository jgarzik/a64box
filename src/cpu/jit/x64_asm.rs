//! Minimal pure-Rust x86-64-v3 machine-code emitter for the T1 JIT tier.
//!
//! All encoding is 100% safe Rust into a `Vec<u8>`, published into the shared
//! dual-mapped W^X arena by [`super::JitCache`].

#![allow(dead_code)]

/// x86-64 general-purpose register encoding (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        (self as u8) >> 3
    }
}

/// x86-64 condition code (`0x0..=0xf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    O = 0x0,
    No = 0x1,
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    L = 0xc,
    Ge = 0xd,
    Le = 0xe,
    G = 0xf,
}

impl Cc {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::O => Self::No,
            Self::No => Self::O,
            Self::B => Self::Ae,
            Self::Ae => Self::B,
            Self::E => Self::Ne,
            Self::Ne => Self::E,
            Self::Be => Self::A,
            Self::A => Self::Be,
            Self::S => Self::Ns,
            Self::Ns => Self::S,
            Self::L => Self::Ge,
            Self::Ge => Self::L,
            Self::Le => Self::G,
            Self::G => Self::Le,
        }
    }
}

/// Handle to a branch target inside an [`Asm`] code buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

/// Reusable x86-64-v3 machine-code assembler buffer.
#[derive(Default)]
pub struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
    short_fixups: Vec<(usize, Label)>,
    tramp_relocs: Vec<(usize, u16)>,
}

impl Asm {
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            labels: Vec::with_capacity(32),
            fixups: Vec::with_capacity(32),
            short_fixups: Vec::with_capacity(16),
            tramp_relocs: Vec::with_capacity(16),
        }
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.labels.clear();
        self.fixups.clear();
        self.short_fixups.clear();
        self.tramp_relocs.clear();
    }

    /// Recorded `(disp32_pos, tramp_offset)` pairs for direct PC-relative
    /// trampoline `call`/`jmp` instructions patched at arena publish time.
    #[inline]
    pub fn tramp_relocs(&self) -> &[(usize, u16)] {
        &self.tramp_relocs
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    #[inline]
    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.buf.len());
    }

    /// Resolves all recorded `rel32` and `rel8` branch fixups and returns the machine code.
    pub fn finish(&mut self) -> &[u8] {
        self.finish_with_relocs().0
    }

    /// Resolves all recorded branch fixups and returns `(code, tramp_relocs)`.
    pub fn finish_with_relocs(&mut self) -> (&[u8], &[(usize, u16)]) {
        for &(patch_pos, label) in &self.fixups {
            let target = self.labels[label.0].expect("unbound label in T1 asm");
            let next_rip = patch_pos + 4;
            let disp = (target as isize) - (next_rip as isize);
            let rel = i32::try_from(disp).expect("T1 branch target out of rel32 range");
            self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.fixups.clear();
        for &(patch_pos, label) in &self.short_fixups {
            let target = self.labels[label.0].expect("unbound short label in T1 asm");
            let next_rip = patch_pos + 1;
            let disp = (target as isize) - (next_rip as isize);
            let rel = i8::try_from(disp).expect("T1 short branch target out of rel8 range");
            self.buf[patch_pos] = rel as u8;
        }
        self.short_fixups.clear();
        (&self.buf, &self.tramp_relocs)
    }

    #[inline]
    fn u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8, force: bool) {
        let byte = 0x40 | ((w as u8) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if force || byte != 0x40 {
            self.u8(byte);
        }
    }

    #[inline]
    fn rex_rr(&mut self, wide: bool, reg: Reg, rm: Reg) {
        self.rex(wide, reg.hi(), 0, rm.hi(), false);
    }

    #[inline]
    fn rex_ext(&mut self, wide: bool, rm: Reg) {
        self.rex(wide, 0, 0, rm.hi(), false);
    }

    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: Reg) {
        self.u8(0xc0 | ((reg & 7) << 3) | rm.lo());
    }

    /// Emits ModRM (+ SIB if needed) + displacement for `[base + disp]`.
    fn modrm_mem(&mut self, reg: u8, base: Reg, disp: i32) {
        let rm = base.lo();
        let (mod_bits, disp_len) = if disp == 0 && rm != 5 {
            (0u8, 0u8)
        } else if (-128..=127).contains(&disp) {
            (1u8, 1u8)
        } else {
            (2u8, 4u8)
        };
        self.u8((mod_bits << 6) | ((reg & 7) << 3) | rm);
        if rm == 4 {
            // RSP/R12 require a SIB byte with no index (`0x24`).
            self.u8(0x24);
        }
        match disp_len {
            0 => {}
            1 => self.u8(disp as i8 as u8),
            _ => self.i32(disp),
        }
    }

    /// Emits ModRM + SIB + displacement for `[base + index * scale + disp]`.
    fn modrm_sib(&mut self, reg: u8, base: Reg, index: Reg, scale: u8, disp: i32) {
        debug_assert!(index != Reg::Rsp, "RSP cannot be a SIB index register");
        let scale_bits = match scale {
            1 => 0u8,
            2 => 1u8,
            4 => 2u8,
            8 => 3u8,
            _ => panic!("invalid SIB scale {scale}"),
        };
        let b = base.lo();
        let (mod_bits, disp_len) = if disp == 0 && b != 5 {
            (0u8, 0u8)
        } else if (-128..=127).contains(&disp) {
            (1u8, 1u8)
        } else {
            (2u8, 4u8)
        };
        self.u8((mod_bits << 6) | ((reg & 7) << 3) | 4);
        self.u8((scale_bits << 6) | (index.lo() << 3) | b);
        match disp_len {
            0 => {}
            1 => self.u8(disp as i8 as u8),
            _ => self.i32(disp),
        }
    }

    // --- Stack & control ---

    pub fn push(&mut self, r: Reg) {
        if r.hi() != 0 {
            self.u8(0x41);
        }
        self.u8(0x50 | r.lo());
    }

    pub fn pop(&mut self, r: Reg) {
        if r.hi() != 0 {
            self.u8(0x41);
        }
        self.u8(0x58 | r.lo());
    }

    pub fn ret(&mut self) {
        self.u8(0xc3);
    }

    pub fn nop(&mut self) {
        self.u8(0x90);
    }

    /// Emits a REX byte for 8-bit register-memory encodings where `reg` may be
    /// `spl`/`bpl`/`sil`/`dil` (`code >= 4`) or an extended register `r8..r15`.
    fn rex_rr_byte(&mut self, reg: Reg, rm: Reg) {
        let rex = 0x40 | (reg.hi() << 2) | rm.hi();
        if rex != 0x40 || reg.code() >= 4 {
            self.u8(rex);
        }
    }

    /// `mov qword ptr [base + disp], 0` without modifying registers or `RFLAGS`.
    pub fn mov_mi64_zero(&mut self, base: Reg, disp: i32) {
        self.rex_ext(true, base);
        self.u8(0xc7);
        self.modrm_mem(0, base, disp);
        self.i32(0);
    }

    /// `xchg {byte,word,dword,qword} ptr [base + disp], reg` (implicitly LOCKed).
    pub fn xchg_mr_size(&mut self, size: u8, base: Reg, disp: i32, reg: Reg) {
        match size {
            0 => {
                self.rex_rr_byte(reg, base);
                self.u8(0x86);
            }
            1 => {
                self.u8(0x66);
                self.rex_rr(false, reg, base);
                self.u8(0x87);
            }
            2 => {
                self.rex_rr(false, reg, base);
                self.u8(0x87);
            }
            _ => {
                self.rex_rr(true, reg, base);
                self.u8(0x87);
            }
        }
        self.modrm_mem(reg.code(), base, disp);
    }

    /// `lock cmpxchg {byte,word,dword,qword} ptr [base + disp], src` (compares with `al/ax/eax/rax`).
    pub fn lock_cmpxchg_mr(&mut self, size: u8, base: Reg, disp: i32, src: Reg) {
        match size {
            0 => {
                self.u8(0xf0);
                self.rex_rr_byte(src, base);
                self.u8(0x0f);
                self.u8(0xb0);
            }
            1 => {
                self.u8(0x66);
                self.u8(0xf0);
                self.rex_rr(false, src, base);
                self.u8(0x0f);
                self.u8(0xb1);
            }
            2 => {
                self.u8(0xf0);
                self.rex_rr(false, src, base);
                self.u8(0x0f);
                self.u8(0xb1);
            }
            _ => {
                self.u8(0xf0);
                self.rex_rr(true, src, base);
                self.u8(0x0f);
                self.u8(0xb1);
            }
        }
        self.modrm_mem(src.code(), base, disp);
    }

    /// `lock xadd {byte,word,dword,qword} ptr [base + disp], src`.
    pub fn lock_xadd_mr(&mut self, size: u8, base: Reg, disp: i32, src: Reg) {
        match size {
            0 => {
                self.u8(0xf0);
                self.rex_rr_byte(src, base);
                self.u8(0x0f);
                self.u8(0xc0);
            }
            1 => {
                self.u8(0x66);
                self.u8(0xf0);
                self.rex_rr(false, src, base);
                self.u8(0x0f);
                self.u8(0xc1);
            }
            2 => {
                self.u8(0xf0);
                self.rex_rr(false, src, base);
                self.u8(0x0f);
                self.u8(0xc1);
            }
            _ => {
                self.u8(0xf0);
                self.rex_rr(true, src, base);
                self.u8(0x0f);
                self.u8(0xc1);
            }
        }
        self.modrm_mem(src.code(), base, disp);
    }

    fn lock_alu_mr(&mut self, size: u8, op8: u8, op32: u8, base: Reg, disp: i32, src: Reg) {
        match size {
            0 => {
                self.u8(0xf0);
                self.rex_rr_byte(src, base);
                self.u8(op8);
            }
            1 => {
                self.u8(0x66);
                self.u8(0xf0);
                self.rex_rr(false, src, base);
                self.u8(op32);
            }
            2 => {
                self.u8(0xf0);
                self.rex_rr(false, src, base);
                self.u8(op32);
            }
            _ => {
                self.u8(0xf0);
                self.rex_rr(true, src, base);
                self.u8(op32);
            }
        }
        self.modrm_mem(src.code(), base, disp);
    }

    pub fn lock_and_mr(&mut self, size: u8, base: Reg, disp: i32, src: Reg) {
        self.lock_alu_mr(size, 0x20, 0x21, base, disp, src);
    }

    pub fn lock_or_mr(&mut self, size: u8, base: Reg, disp: i32, src: Reg) {
        self.lock_alu_mr(size, 0x08, 0x09, base, disp, src);
    }

    pub fn lock_xor_mr(&mut self, size: u8, base: Reg, disp: i32, src: Reg) {
        self.lock_alu_mr(size, 0x30, 0x31, base, disp, src);
    }

    /// `lock add dword ptr [rsp], 0` — full x86-64 Store-Load memory barrier
    /// on this vCPU's private L1d-hot stack slot without `mfence`'s pipeline
    /// serialization penalty. Clobbers `RFLAGS`.
    pub fn lock_add_rsp0(&mut self) {
        self.buf.extend_from_slice(&[0xf0, 0x83, 0x04, 0x24, 0x00]);
    }

    pub fn jmp(&mut self, label: Label) {
        if let Some(target) = self.labels[label.0] {
            let disp = (target as isize) - ((self.buf.len() + 2) as isize);
            if let Ok(rel8) = i8::try_from(disp) {
                self.u8(0xeb);
                self.u8(rel8 as u8);
                return;
            }
        }
        self.u8(0xe9);
        let pos = self.buf.len();
        self.i32(0);
        self.fixups.push((pos, label));
    }

    pub fn jcc(&mut self, cc: Cc, label: Label) {
        if let Some(target) = self.labels[label.0] {
            let disp = (target as isize) - ((self.buf.len() + 2) as isize);
            if let Ok(rel8) = i8::try_from(disp) {
                self.u8(0x70 | (cc as u8));
                self.u8(rel8 as u8);
                return;
            }
        }
        self.u8(0x0f);
        self.u8(0x80 | (cc as u8));
        let pos = self.buf.len();
        self.i32(0);
        self.fixups.push((pos, label));
    }

    /// 2-byte short unconditional jump (`eb rel8`) for provably near targets.
    pub fn jmp_short(&mut self, label: Label) {
        self.u8(0xeb);
        if let Some(target) = self.labels[label.0] {
            let disp = (target as isize) - ((self.buf.len() + 1) as isize);
            let rel8 = i8::try_from(disp).expect("T1 short jmp out of rel8 range");
            self.u8(rel8 as u8);
        } else {
            let pos = self.buf.len();
            self.u8(0);
            self.short_fixups.push((pos, label));
        }
    }

    /// 2-byte short conditional jump (`7x rel8`) for provably near targets.
    pub fn jcc_short(&mut self, cc: Cc, label: Label) {
        self.u8(0x70 | (cc as u8));
        if let Some(target) = self.labels[label.0] {
            let disp = (target as isize) - ((self.buf.len() + 1) as isize);
            let rel8 = i8::try_from(disp).expect("T1 short jcc out of rel8 range");
            self.u8(rel8 as u8);
        } else {
            let pos = self.buf.len();
            self.u8(0);
            self.short_fixups.push((pos, label));
        }
    }

    /// 5-byte direct PC-relative `call rel32` to offset `tramp_off` in the
    /// shared trampoline page at the base of `WxArena`, patched at publish time.
    pub fn call_tramp(&mut self, tramp_off: u16) {
        self.u8(0xe8);
        let pos = self.buf.len();
        self.i32(0);
        self.tramp_relocs.push((pos, tramp_off));
    }

    /// 5-byte direct PC-relative `jmp rel32` to offset `tramp_off` in the
    /// shared trampoline page at the base of `WxArena`, patched at publish time.
    pub fn jmp_tramp(&mut self, tramp_off: u16) {
        self.u8(0xe9);
        let pos = self.buf.len();
        self.i32(0);
        self.tramp_relocs.push((pos, tramp_off));
    }

    pub fn jmp_reg(&mut self, target: Reg) {
        if target.hi() != 0 {
            self.u8(0x41);
        }
        self.u8(0xff);
        self.modrm_rr(4, target);
    }

    pub fn call_reg(&mut self, target: Reg) {
        if target.hi() != 0 {
            self.u8(0x41);
        }
        self.u8(0xff);
        self.modrm_rr(2, target);
    }

    // --- Moves, loads, stores, LEA ---

    pub fn mov_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        if wide && dst == src {
            return;
        }
        self.rex_rr(wide, src, dst);
        self.u8(0x89);
        self.modrm_rr(src.code(), dst);
    }

    /// Loads `imm` into `dst` (64-bit, using compact 32-bit encodings when exact).
    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        if imm == 0 {
            self.xor_rr(false, dst, dst);
        } else if imm <= u32::MAX as u64 {
            if dst.hi() != 0 {
                self.u8(0x41);
            }
            self.u8(0xb8 | dst.lo());
            self.u32(imm as u32);
        } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64 {
            self.rex_ext(true, dst);
            self.u8(0xc7);
            self.modrm_rr(0, dst);
            self.i32(imm as i32);
        } else {
            self.rex_ext(true, dst);
            self.u8(0xb8 | dst.lo());
            self.u64(imm);
        }
    }

    /// Loads `imm` into 32-bit `dst` (zero-extending to 64 bits).
    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor_rr(false, dst, dst);
        } else {
            if dst.hi() != 0 {
                self.u8(0x41);
            }
            self.u8(0xb8 | dst.lo());
            self.u32(imm);
        }
    }

    pub fn mov_rm(&mut self, wide: bool, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(wide, dst, base);
        self.u8(0x8b);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn mov_rm_sib(
        &mut self,
        wide: bool,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u8,
        disp: i32,
    ) {
        self.rex(wide, dst.hi(), index.hi(), base.hi(), false);
        self.u8(0x8b);
        self.modrm_sib(dst.code(), base, index, scale, disp);
    }

    pub fn and_rm(&mut self, wide: bool, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(wide, dst, base);
        self.u8(0x23);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn and_rm_sib(
        &mut self,
        wide: bool,
        dst: Reg,
        base: Reg,
        index: Reg,
        scale: u8,
        disp: i32,
    ) {
        self.rex(wide, dst.hi(), index.hi(), base.hi(), false);
        self.u8(0x23);
        self.modrm_sib(dst.code(), base, index, scale, disp);
    }

    pub fn mov_mr(&mut self, wide: bool, base: Reg, disp: i32, src: Reg) {
        self.rex_rr(wide, src, base);
        self.u8(0x89);
        self.modrm_mem(src.code(), base, disp);
    }

    pub fn mov_mr16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.u8(0x66);
        self.rex_rr(false, src, base);
        self.u8(0x89);
        self.modrm_mem(src.code(), base, disp);
    }

    pub fn mov_mr8(&mut self, base: Reg, disp: i32, src: Reg) {
        let force = src.code() >= 4;
        self.rex(false, src.hi(), 0, base.hi(), force);
        self.u8(0x88);
        self.modrm_mem(src.code(), base, disp);
    }

    /// `movdqu [base + disp], xmm` (`xmm` in `0..16`).
    pub fn movdqu_mr(&mut self, base: Reg, disp: i32, xmm: u8) {
        debug_assert!(xmm < 16);
        self.u8(0xf3);
        let rex_r = u8::from(xmm >= 8);
        let rex_b = base.hi();
        if rex_r != 0 || rex_b != 0 {
            self.u8(0x40 | (rex_r << 2) | rex_b);
        }
        self.u8(0x0f);
        self.u8(0x7f);
        self.modrm_mem(xmm & 7, base, disp);
    }

    /// `movdqu xmm, [base + disp]` (`xmm` in `0..16`).
    pub fn movdqu_rm(&mut self, xmm: u8, base: Reg, disp: i32) {
        debug_assert!(xmm < 16);
        self.u8(0xf3);
        let rex_r = u8::from(xmm >= 8);
        let rex_b = base.hi();
        if rex_r != 0 || rex_b != 0 {
            self.u8(0x40 | (rex_r << 2) | rex_b);
        }
        self.u8(0x0f);
        self.u8(0x6f);
        self.modrm_mem(xmm & 7, base, disp);
    }

    pub fn movzx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(false, dst, base);
        self.u8(0x0f);
        self.u8(0xb6);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn movzx_rm16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(false, dst, base);
        self.u8(0x0f);
        self.u8(0xb7);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn movsx_rm8(&mut self, wide: bool, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(wide, dst, base);
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn movsx_rm16(&mut self, wide: bool, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(wide, dst, base);
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn movsxd_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(true, dst, base);
        self.u8(0x63);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn movzx_rr8(&mut self, dst: Reg, src: Reg) {
        let force = src.code() >= 4;
        self.rex(false, dst.hi(), 0, src.hi(), force);
        self.u8(0x0f);
        self.u8(0xb6);
        self.modrm_rr(dst.code(), src);
    }

    pub fn movzx_rr16(&mut self, dst: Reg, src: Reg) {
        self.rex_rr(false, dst, src);
        self.u8(0x0f);
        self.u8(0xb7);
        self.modrm_rr(dst.code(), src);
    }

    pub fn movsx_rr8(&mut self, wide: bool, dst: Reg, src: Reg) {
        let force = !wide && src.code() >= 4;
        self.rex(wide, dst.hi(), 0, src.hi(), force);
        self.u8(0x0f);
        self.u8(0xbe);
        self.modrm_rr(dst.code(), src);
    }

    pub fn movsx_rr16(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.rex_rr(wide, dst, src);
        self.u8(0x0f);
        self.u8(0xbf);
        self.modrm_rr(dst.code(), src);
    }

    pub fn movsxd_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex_rr(true, dst, src);
        self.u8(0x63);
        self.modrm_rr(dst.code(), src);
    }

    pub fn lea(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(true, dst, base);
        self.u8(0x8d);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn lea_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi(), false);
        self.u8(0x8d);
        self.modrm_sib(dst.code(), base, index, scale, disp);
    }

    // --- ALU (reg-reg, reg-imm, reg-mem) ---

    fn alu_rr(&mut self, wide: bool, op: u8, dst: Reg, src: Reg) {
        self.rex_rr(wide, src, dst);
        self.u8(op);
        self.modrm_rr(src.code(), dst);
    }

    fn alu_ri(&mut self, wide: bool, ext: u8, dst: Reg, imm: i32) {
        self.rex_ext(wide, dst);
        if (-128..=127).contains(&imm) {
            self.u8(0x83);
            self.modrm_rr(ext, dst);
            self.u8(imm as i8 as u8);
        } else {
            self.u8(0x81);
            self.modrm_rr(ext, dst);
            self.i32(imm);
        }
    }

    fn alu_rm(&mut self, wide: bool, op: u8, dst: Reg, base: Reg, disp: i32) {
        self.rex_rr(wide, dst, base);
        self.u8(op);
        self.modrm_mem(dst.code(), base, disp);
    }

    pub fn add_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x01, dst, src);
    }

    pub fn add_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 0, dst, imm);
    }

    pub fn add_rm(&mut self, wide: bool, dst: Reg, base: Reg, disp: i32) {
        self.alu_rm(wide, 0x03, dst, base, disp);
    }

    /// `add byte ptr [base + disp], imm8` (sets ZF when wrapping to 0).
    pub fn add_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex_ext(false, base);
        self.u8(0x80);
        self.modrm_mem(0, base, disp);
        self.u8(imm);
    }

    pub fn adc_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x11, dst, src);
    }

    pub fn sub_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x29, dst, src);
    }

    pub fn sub_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 5, dst, imm);
    }

    pub fn sbb_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x19, dst, src);
    }

    pub fn and_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x21, dst, src);
    }

    pub fn and_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 4, dst, imm);
    }

    pub fn or_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x09, dst, src);
    }

    pub fn or_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 1, dst, imm);
    }

    pub fn xor_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.alu_rr(wide, 0x31, dst, src);
    }

    pub fn xor_ri(&mut self, wide: bool, dst: Reg, imm: i32) {
        self.alu_ri(wide, 6, dst, imm);
    }

    pub fn cmp_rr(&mut self, wide: bool, a: Reg, b: Reg) {
        self.alu_rr(wide, 0x39, a, b);
    }

    pub fn cmp_ri(&mut self, wide: bool, a: Reg, imm: i32) {
        self.alu_ri(wide, 7, a, imm);
    }

    pub fn cmp_rm(&mut self, wide: bool, a: Reg, base: Reg, disp: i32) {
        self.alu_rm(wide, 0x3b, a, base, disp);
    }

    pub fn test_rr(&mut self, wide: bool, a: Reg, b: Reg) {
        self.alu_rr(wide, 0x85, a, b);
    }

    pub fn test_ri(&mut self, wide: bool, a: Reg, imm: i32) {
        self.rex_ext(wide, a);
        self.u8(0xf7);
        self.modrm_rr(0, a);
        self.i32(imm);
    }

    pub fn neg(&mut self, wide: bool, dst: Reg) {
        self.rex_ext(wide, dst);
        self.u8(0xf7);
        self.modrm_rr(3, dst);
    }

    pub fn not(&mut self, wide: bool, dst: Reg) {
        self.rex_ext(wide, dst);
        self.u8(0xf7);
        self.modrm_rr(2, dst);
    }

    pub fn imul_rr(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.rex_rr(wide, dst, src);
        self.u8(0x0f);
        self.u8(0xaf);
        self.modrm_rr(dst.code(), src);
    }

    /// Unsigned widening multiply: `rdx:rax = rax * src`.
    pub fn mul_r(&mut self, wide: bool, src: Reg) {
        self.rex_ext(wide, src);
        self.u8(0xf7);
        self.modrm_rr(4, src);
    }

    /// Signed widening multiply: `rdx:rax = rax * src`.
    pub fn imul_r(&mut self, wide: bool, src: Reg) {
        self.rex_ext(wide, src);
        self.u8(0xf7);
        self.modrm_rr(5, src);
    }

    /// Unsigned divide: `rax = rdx:rax / src`, `rdx = remainder`.
    pub fn div_r(&mut self, wide: bool, src: Reg) {
        self.rex_ext(wide, src);
        self.u8(0xf7);
        self.modrm_rr(6, src);
    }

    /// Signed divide: `rax = rdx:rax / src`, `rdx = remainder`.
    pub fn idiv_r(&mut self, wide: bool, src: Reg) {
        self.rex_ext(wide, src);
        self.u8(0xf7);
        self.modrm_rr(7, src);
    }

    pub fn cdq(&mut self) {
        self.u8(0x99);
    }

    pub fn cqo(&mut self) {
        self.u8(0x48);
        self.u8(0x99);
    }

    // --- Shifts, rotates, bit ops, conditionals ---

    fn shift_ri(&mut self, wide: bool, ext: u8, dst: Reg, amt: u8) {
        self.rex_ext(wide, dst);
        if amt == 1 {
            self.u8(0xd1);
            self.modrm_rr(ext, dst);
        } else {
            self.u8(0xc1);
            self.modrm_rr(ext, dst);
            self.u8(amt);
        }
    }

    fn shift_cl(&mut self, wide: bool, ext: u8, dst: Reg) {
        self.rex_ext(wide, dst);
        self.u8(0xd3);
        self.modrm_rr(ext, dst);
    }

    pub fn shl_ri(&mut self, wide: bool, dst: Reg, amt: u8) {
        self.shift_ri(wide, 4, dst, amt);
    }

    pub fn shr_ri(&mut self, wide: bool, dst: Reg, amt: u8) {
        self.shift_ri(wide, 5, dst, amt);
    }

    pub fn sar_ri(&mut self, wide: bool, dst: Reg, amt: u8) {
        self.shift_ri(wide, 7, dst, amt);
    }

    pub fn ror_ri(&mut self, wide: bool, dst: Reg, amt: u8) {
        self.shift_ri(wide, 1, dst, amt);
    }

    pub fn shl_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 4, dst);
    }

    pub fn shr_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 5, dst);
    }

    pub fn sar_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 7, dst);
    }

    pub fn ror_cl(&mut self, wide: bool, dst: Reg) {
        self.shift_cl(wide, 1, dst);
    }

    /// Emits a 3-byte VEX prefix (`0xC4`).
    /// `mmmmm`: `1`=`0F`, `2`=`0F38`, `3`=`0F3A`.
    /// `pp`: `0`=none, `1`=`66`, `2`=`F3`, `3`=`F2`.
    #[inline]
    fn vex3(&mut self, wide: bool, mmmmm: u8, pp: u8, reg: Reg, rm: Reg, vvvv: u8) {
        let r = (!reg.hi()) & 1;
        let x = 1u8; // no SIB index
        let b = (!rm.hi()) & 1;
        let w = u8::from(wide);
        let v = (!vvvv) & 0x0f;
        self.u8(0xc4);
        self.u8((r << 7) | (x << 6) | (b << 5) | (mmmmm & 0x1f));
        self.u8((w << 7) | (v << 3) | (pp & 3));
    }

    /// BMI2 `shlx dst, src, cnt` (`dst = src << (cnt & mask)`, preserves flags).
    pub fn shlx(&mut self, wide: bool, dst: Reg, src: Reg, cnt: Reg) {
        self.vex3(wide, 2, 1, dst, src, cnt.code());
        self.u8(0xf7);
        self.modrm_rr(dst.code(), src);
    }

    /// BMI2 `shrx dst, src, cnt` (`dst = src >> (cnt & mask)`, logical, preserves flags).
    pub fn shrx(&mut self, wide: bool, dst: Reg, src: Reg, cnt: Reg) {
        self.vex3(wide, 2, 3, dst, src, cnt.code());
        self.u8(0xf7);
        self.modrm_rr(dst.code(), src);
    }

    /// BMI2 `sarx dst, src, cnt` (`dst = src >> (cnt & mask)`, arithmetic, preserves flags).
    pub fn sarx(&mut self, wide: bool, dst: Reg, src: Reg, cnt: Reg) {
        self.vex3(wide, 2, 2, dst, src, cnt.code());
        self.u8(0xf7);
        self.modrm_rr(dst.code(), src);
    }

    /// BMI2 `rorx dst, src, imm8` (`dst = src.rotate_right(imm8)`, preserves flags).
    pub fn rorx(&mut self, wide: bool, dst: Reg, src: Reg, amt: u8) {
        self.vex3(wide, 3, 3, dst, src, 0);
        self.u8(0xf0);
        self.modrm_rr(dst.code(), src);
        self.u8(amt);
    }

    /// BMI1 `andn dst, src1, src2` (`dst = (!src1) & src2`).
    pub fn andn(&mut self, wide: bool, dst: Reg, src1: Reg, src2: Reg) {
        self.vex3(wide, 2, 0, dst, src2, src1.code());
        self.u8(0xf2);
        self.modrm_rr(dst.code(), src2);
    }

    pub fn lzcnt(&mut self, wide: bool, dst: Reg, src: Reg) {
        self.u8(0xf3);
        self.rex_rr(wide, dst, src);
        self.u8(0x0f);
        self.u8(0xbd);
        self.modrm_rr(dst.code(), src);
    }

    pub fn bswap(&mut self, wide: bool, dst: Reg) {
        self.rex_ext(wide, dst);
        self.u8(0x0f);
        self.u8(0xc8 | dst.lo());
    }

    pub fn cmov(&mut self, wide: bool, cc: Cc, dst: Reg, src: Reg) {
        self.rex_rr(wide, dst, src);
        self.u8(0x0f);
        self.u8(0x40 | (cc as u8));
        self.modrm_rr(dst.code(), src);
    }

    pub fn setcc(&mut self, cc: Cc, dst: Reg) {
        let force = dst.code() >= 4;
        self.rex(false, 0, 0, dst.hi(), force);
        self.u8(0x0f);
        self.u8(0x90 | (cc as u8));
        self.modrm_rr(0, dst);
    }

    /// `bt dst, imm8` — copies bit `imm8` of `dst` into `CF`.
    pub fn bt_ri(&mut self, wide: bool, dst: Reg, bit: u8) {
        self.rex_ext(wide, dst);
        self.u8(0x0f);
        self.u8(0xba);
        self.modrm_rr(4, dst);
        self.u8(bit);
    }

    /// `shrd dst, src, imm8` — double-precision right shift (`(src:dst) >> imm8`).
    pub fn shrd_ri(&mut self, wide: bool, dst: Reg, src: Reg, amt: u8) {
        self.rex_rr(wide, src, dst);
        self.u8(0x0f);
        self.u8(0xac);
        self.modrm_rr(src.code(), dst);
        self.u8(amt);
    }

    /// Canonical x86-64 8-byte NOP (`nop dword ptr [rax + rax*1 + 0]`), used as
    /// the initial unpatched bytes of an 8-byte-aligned direct-link jump slot.
    pub fn nop8(&mut self) {
        self.buf
            .extend_from_slice(&[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00]);
    }

    /// Pads with single-byte `nop` until the buffer length is a multiple of `align`.
    pub fn align(&mut self, align: usize) {
        debug_assert!(align.is_power_of_two());
        while self.buf.len() & (align - 1) != 0 {
            self.u8(0x90);
        }
    }

    /// Appends a raw 32-bit little-endian data word (e.g. a patchable RSB offset).
    pub fn emit_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// `lea dst, [rip + rel32]` targeting `label`.
    pub fn lea_rip(&mut self, dst: Reg, label: Label) {
        self.rex(true, dst.hi(), 0, 0, false);
        self.u8(0x8d);
        self.u8((dst.lo() << 3) | 5);
        self.fixups.push((self.buf.len(), label));
        self.i32(0);
    }

    /// `mov dst32, dword ptr [rip + rel32]` (zero-extended to 64 bits) targeting `label`.
    pub fn mov_rm_rip32(&mut self, dst: Reg, label: Label) {
        self.rex(false, dst.hi(), 0, 0, false);
        self.u8(0x8b);
        self.u8((dst.lo() << 3) | 5);
        self.fixups.push((self.buf.len(), label));
        self.i32(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_rip_relative_and_patch_slot() {
        let mut a = Asm::default();
        let slot = a.label();
        let data = a.label();
        a.nop();
        a.align(8);
        assert_eq!(a.pos(), 8);
        a.bind(slot);
        a.nop8();
        // lea rdx, [rip - 15] -> 48 8d 15 f1 ff ff ff (next_rip = 23, target = 8 -> -15)
        a.lea_rip(Reg::Rdx, slot);
        // mov ecx, [rip + 0] -> 8b 0d 00 00 00 00 (next_rip = 29, align(4) -> data at 32 -> +3)
        a.mov_rm_rip32(Reg::Rcx, data);
        a.align(4);
        a.bind(data);
        a.emit_u32(u32::MAX);
        let code = a.finish();
        assert_eq!(
            &code[8..16],
            &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00]
        );
        assert_eq!(&code[16..19], &[0x48, 0x8d, 0x15]);
        assert_eq!(i32::from_le_bytes(code[19..23].try_into().unwrap()), -15);
        assert_eq!(&code[23..25], &[0x8b, 0x0d]);
        assert_eq!(i32::from_le_bytes(code[25..29].try_into().unwrap()), 3);
        assert_eq!(&code[32..36], &u32::MAX.to_le_bytes());
    }

    #[test]
    fn encodes_sib_and_ebp_edge_cases() {
        let mut a = Asm::default();
        // mov rax, [r12] -> REX.WB (49) 8b 04 24
        a.mov_rm(true, Reg::Rax, Reg::R12, 0);
        // mov rax, [r13] -> REX.WB (49) 8b 45 00 (disp8=0 required for R13/RBP)
        a.mov_rm(true, Reg::Rax, Reg::R13, 0);
        // mov [r12+8], sil -> REX(41) 88 74 24 08 (force REX for SIL!)
        a.mov_mr8(Reg::R12, 8, Reg::Rsi);
        assert_eq!(
            a.finish(),
            &[
                0x49, 0x8b, 0x04, 0x24, // mov rax, [r12]
                0x49, 0x8b, 0x45, 0x00, // mov rax, [r13+0]
                0x41, 0x88, 0x74, 0x24, 0x08, // mov [r12+8], sil
            ]
        );
    }

    #[test]
    fn encodes_forward_and_backward_labels() {
        let mut a = Asm::default();
        let top = a.label();
        let done = a.label();
        a.bind(top);
        a.jcc(Cc::E, done);
        a.nop();
        a.jmp(top);
        a.bind(done);
        a.ret();
        let code = a.finish();
        // top=0: je +3 (target=9, next_rip=6 -> disp=3), nop (1), short jmp -9 (eb f7, next_rip=9 -> -9)
        assert_eq!(code[0..2], [0x0f, 0x84]);
        assert_eq!(i32::from_le_bytes(code[2..6].try_into().unwrap()), 3);
        assert_eq!(code[6], 0x90);
        assert_eq!(code[7..9], [0xeb, (-9i8) as u8]);
        assert_eq!(code[9], 0xc3);

        // Verify explicit short forward branches and PC-relative trampoline relocs.
        a.clear();
        let skip = a.label();
        a.jcc_short(Cc::Ne, skip);
        a.call_tramp(0x120);
        a.bind(skip);
        a.jmp_tramp(0);
        let code2 = a.finish();
        assert_eq!(code2[0..2], [0x75, 5]); // jne +5 (over 5-byte call rel32)
        assert_eq!(code2[2], 0xe8);
        assert_eq!(code2[7], 0xe9);
        assert_eq!(a.tramp_relocs(), &[(3, 0x120), (8, 0)]);
    }

    #[test]
    fn encodes_movdqu_xmm_low_and_high() {
        let mut a = Asm::default();
        a.movdqu_mr(Reg::Rsp, 0, 0);
        a.movdqu_rm(8, Reg::Rsp, 128);
        assert_eq!(
            a.finish(),
            &[
                0xf3, 0x0f, 0x7f, 0x04, 0x24, // movdqu [rsp], xmm0
                0xf3, 0x44, 0x0f, 0x6f, 0x84, 0x24, 0x80, 0x00, 0x00,
                0x00, // movdqu xmm8, [rsp+0x80]
            ]
        );
    }

    #[test]
    fn encodes_bmi1_and_bmi2_vex3() {
        let mut a = Asm::default();
        // shlx r10, r8, r9  -> c4 42 b1 f7 d0
        a.shlx(true, Reg::R10, Reg::R8, Reg::R9);
        // shrx eax, r13d, ecx -> c4 c2 73 f7 c5
        a.shrx(false, Reg::Rax, Reg::R13, Reg::Rcx);
        // sarx r8, r9, r10 -> c4 42 aa f7 c1
        a.sarx(true, Reg::R8, Reg::R9, Reg::R10);
        // rorx r11, r13, 17 -> c4 43 fb f0 dd 11
        a.rorx(true, Reg::R11, Reg::R13, 17);
        // andn r8, r9, r10 -> c4 42 b0 f2 c2
        a.andn(true, Reg::R8, Reg::R9, Reg::R10);
        assert_eq!(
            a.finish(),
            &[
                0xc4, 0x42, 0xb1, 0xf7, 0xd0, // shlx r10, r8, r9
                0xc4, 0xc2, 0x73, 0xf7, 0xc5, // shrx eax, r13d, ecx
                0xc4, 0x42, 0xaa, 0xf7, 0xc1, // sarx r8, r9, r10
                0xc4, 0x43, 0xfb, 0xf0, 0xdd, 0x11, // rorx r11, r13, 17
                0xc4, 0x42, 0xb0, 0xf2, 0xc2, // andn r8, r9, r10
            ]
        );
    }
}
