//! ARMv8.0 Cryptographic Extensions (`AES`, `PMULL`, `SHA1`, `SHA256`).
//!
//! Provides:
//! - Hand-coded `#[unsafe(naked)]` x86-64 hardware asm leaf stubs (`AES-NI`,
//!   `PCLMULQDQ`, `SHA-NI`) selected once at JIT compile time with zero runtime
//!   feature dispatch, zero stack frame, and fused `AESE+AESMC` (`aesenc`) /
//!   `AESD+AESIMC` (`aesdec`) round pairs.
//! - Bit-exact pure-Rust software fallbacks for hosts lacking any extension.

use super::decode::CryptoOp;
use std::arch::naked_asm;

/// Executes one ARMv8.0 Cryptographic Extension instruction on `(vd, vn, vm)`,
/// returning the 128-bit value to write back to `vd`.
#[inline]
pub fn execute(op: CryptoOp, vd: u128, vn: u128, vm: u128) -> u128 {
    let mut dst = vd;
    let stub = jit_stub(op);
    if is_three_reg(op) {
        // SAFETY: `stub` is a valid `extern "C" fn(*mut u128, *const u128, *const u128)`
        // selected for the current host CPU's verified instruction set.
        let f: unsafe extern "C" fn(*mut u128, *const u128, *const u128) =
            unsafe { std::mem::transmute(stub) };
        unsafe { f(&mut dst, &vn, &vm) };
    } else {
        // SAFETY: `stub` is a valid `extern "C" fn(*mut u128, *const u128)`
        // selected for the current host CPU's verified instruction set.
        let f: unsafe extern "C" fn(*mut u128, *const u128) = unsafe { std::mem::transmute(stub) };
        unsafe { f(&mut dst, &vn) };
    }
    dst
}

/// Whether `op` takes 3 vector operands (`vd`, `vn`, `vm`) rather than 2 (`vd`, `vn`).
#[inline]
pub const fn is_three_reg(op: CryptoOp) -> bool {
    matches!(
        op,
        CryptoOp::Pmull
            | CryptoOp::Pmull2
            | CryptoOp::Sha1c
            | CryptoOp::Sha1p
            | CryptoOp::Sha1m
            | CryptoOp::Sha1su0
            | CryptoOp::Sha256h
            | CryptoOp::Sha256h2
            | CryptoOp::Sha256su1
    )
}

/// Resolves the direct x86-64 leaf stub address for `op` once at JIT compile
/// time based on host CPU features (hardware asm when supported, else SW).
#[inline]
pub fn jit_stub(op: CryptoOp) -> usize {
    match op {
        CryptoOp::Aese => {
            if std::is_x86_feature_detected!("aes") {
                asm_aese as *const () as usize
            } else {
                sw_aese as *const () as usize
            }
        }
        CryptoOp::Aesd => {
            if std::is_x86_feature_detected!("aes") {
                asm_aesd as *const () as usize
            } else {
                sw_aesd as *const () as usize
            }
        }
        CryptoOp::Aesmc => {
            if std::is_x86_feature_detected!("aes") {
                asm_aesmc as *const () as usize
            } else {
                sw_aesmc as *const () as usize
            }
        }
        CryptoOp::Aesimc => {
            if std::is_x86_feature_detected!("aes") {
                asm_aesimc as *const () as usize
            } else {
                sw_aesimc as *const () as usize
            }
        }
        CryptoOp::Pmull => {
            if std::is_x86_feature_detected!("pclmulqdq") {
                asm_pmull as *const () as usize
            } else {
                sw_pmull as *const () as usize
            }
        }
        CryptoOp::Pmull2 => {
            if std::is_x86_feature_detected!("pclmulqdq") {
                asm_pmull2 as *const () as usize
            } else {
                sw_pmull2 as *const () as usize
            }
        }
        CryptoOp::Sha1h => asm_sha1h as *const () as usize,
        CryptoOp::Sha1c => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha1c as *const () as usize
            } else {
                sw_sha1c as *const () as usize
            }
        }
        CryptoOp::Sha1p => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha1p as *const () as usize
            } else {
                sw_sha1p as *const () as usize
            }
        }
        CryptoOp::Sha1m => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha1m as *const () as usize
            } else {
                sw_sha1m as *const () as usize
            }
        }
        CryptoOp::Sha1su0 => {
            if std::is_x86_feature_detected!("ssse3") {
                asm_sha1su0 as *const () as usize
            } else {
                sw_sha1su0 as *const () as usize
            }
        }
        CryptoOp::Sha1su1 => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha1su1 as *const () as usize
            } else {
                sw_sha1su1 as *const () as usize
            }
        }
        CryptoOp::Sha256h => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha256h as *const () as usize
            } else {
                sw_sha256h as *const () as usize
            }
        }
        CryptoOp::Sha256h2 => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha256h2 as *const () as usize
            } else {
                sw_sha256h2 as *const () as usize
            }
        }
        CryptoOp::Sha256su0 => {
            if std::is_x86_feature_detected!("sha") {
                asm_sha256su0 as *const () as usize
            } else {
                sw_sha256su0 as *const () as usize
            }
        }
        CryptoOp::Sha256su1 => {
            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("ssse3") {
                asm_sha256su1 as *const () as usize
            } else {
                sw_sha256su1 as *const () as usize
            }
        }
    }
}

/// Resolves the fused AES round stub (`aese; aesmc` -> single `aesenc`,
/// `aesd; aesimc` -> single `aesdec`) once at JIT compile time.
#[inline]
pub fn jit_fused_aes_stub(encrypt: bool) -> usize {
    if std::is_x86_feature_detected!("aes") {
        if encrypt {
            asm_aese_aesmc as *const () as usize
        } else {
            asm_aesd_aesimc as *const () as usize
        }
    } else if encrypt {
        sw_aese_aesmc as *const () as usize
    } else {
        sw_aesd_aesimc as *const () as usize
    }
}

// ---------------------------------------------------------------------------
// Hand-coded naked x86-64 hardware asm leaf stubs (SysV ABI: rdi=vd, rsi=vn, rdx=vm)
// Zero stack frame, zero runtime dispatch, zero callee-saved register clobbers.
// ---------------------------------------------------------------------------

#[unsafe(naked)]
unsafe extern "C" fn asm_aese(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "movdqu xmm1, [rsi]",
        "pxor xmm0, xmm1",
        "pxor xmm1, xmm1",
        "aesenclast xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_aesd(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "movdqu xmm1, [rsi]",
        "pxor xmm0, xmm1",
        "pxor xmm1, xmm1",
        "aesdeclast xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_aesmc(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rsi]",
        "pxor xmm1, xmm1",
        "aesdeclast xmm0, xmm1",
        "aesenc xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_aesimc(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rsi]",
        "aesimc xmm0, xmm0",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

/// Fused `AESE Vd, Vn` + `AESMC Vd, Vd` -> single hardware `aesenc` round!
#[unsafe(naked)]
unsafe extern "C" fn asm_aese_aesmc(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "movdqu xmm1, [rsi]",
        "pxor xmm0, xmm1",
        "pxor xmm1, xmm1",
        "aesenc xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

/// Fused `AESD Vd, Vn` + `AESIMC Vd, Vd` -> single hardware `aesdec` round!
#[unsafe(naked)]
unsafe extern "C" fn asm_aesd_aesimc(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "movdqu xmm1, [rsi]",
        "pxor xmm0, xmm1",
        "pxor xmm1, xmm1",
        "aesdec xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_pmull(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rsi]",
        "movdqu xmm1, [rdx]",
        "pclmulqdq xmm0, xmm1, 0x00",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_pmull2(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rsi]",
        "movdqu xmm1, [rdx]",
        "pclmulqdq xmm0, xmm1, 0x11",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha1h(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "mov eax, dword ptr [rsi]",
        "rol eax, 30",
        "xor ecx, ecx",
        "mov qword ptr [rdi], rax",
        "mov qword ptr [rdi + 8], rcx",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha1c(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu xmm1, [rdx]",
        "pshufd xmm1, xmm1, 0x1b",
        "movd xmm2, dword ptr [rsi]",
        "pslldq xmm2, 12",
        "paddd xmm1, xmm2",
        "mov eax, 0x5a827999",
        "movd xmm2, eax",
        "pshufd xmm2, xmm2, 0x00",
        "psubd xmm1, xmm2",
        "sha1rnds4 xmm0, xmm1, 0",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha1p(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu xmm1, [rdx]",
        "pshufd xmm1, xmm1, 0x1b",
        "movd xmm2, dword ptr [rsi]",
        "pslldq xmm2, 12",
        "paddd xmm1, xmm2",
        "mov eax, 0x6ed9eba1",
        "movd xmm2, eax",
        "pshufd xmm2, xmm2, 0x00",
        "psubd xmm1, xmm2",
        "sha1rnds4 xmm0, xmm1, 1",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha1m(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu xmm1, [rdx]",
        "pshufd xmm1, xmm1, 0x1b",
        "movd xmm2, dword ptr [rsi]",
        "pslldq xmm2, 12",
        "paddd xmm1, xmm2",
        "mov eax, 0x8f1bbcdc",
        "movd xmm2, eax",
        "pshufd xmm2, xmm2, 0x00",
        "psubd xmm1, xmm2",
        "sha1rnds4 xmm0, xmm1, 2",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha1su0(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rsi]",
        "movdqu xmm1, [rdi]",
        "palignr xmm0, xmm1, 8",
        "pxor xmm0, xmm1",
        "movdqu xmm2, [rdx]",
        "pxor xmm0, xmm2",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha1su1(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "movdqu xmm1, [rsi]",
        "pshufd xmm0, xmm0, 0x1b",
        "pshufd xmm1, xmm1, 0x1b",
        "sha1msg2 xmm0, xmm1",
        "pshufd xmm0, xmm0, 0x1b",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha256h(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm1, [rdi]",
        "movdqu xmm2, [rsi]",
        "movdqa xmm3, xmm2",
        "punpcklqdq xmm2, xmm1",
        "punpckhqdq xmm3, xmm1",
        "pshufd xmm2, xmm2, 0xb1",
        "pshufd xmm3, xmm3, 0xb1",
        "movdqu xmm0, [rdx]",
        "sha256rnds2 xmm3, xmm2, xmm0",
        "psrldq xmm0, 8",
        "sha256rnds2 xmm2, xmm3, xmm0",
        "punpckhqdq xmm2, xmm3",
        "pshufd xmm2, xmm2, 0xb1",
        "movdqu [rdi], xmm2",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha256h2(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm1, [rsi]",
        "movdqu xmm2, [rdi]",
        "movdqa xmm3, xmm2",
        "punpcklqdq xmm2, xmm1",
        "punpckhqdq xmm3, xmm1",
        "pshufd xmm2, xmm2, 0xb1",
        "pshufd xmm3, xmm3, 0xb1",
        "movdqu xmm0, [rdx]",
        "sha256rnds2 xmm3, xmm2, xmm0",
        "psrldq xmm0, 8",
        "sha256rnds2 xmm2, xmm3, xmm0",
        "punpcklqdq xmm2, xmm3",
        "pshufd xmm2, xmm2, 0xb1",
        "movdqu [rdi], xmm2",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha256su0(_vd: *mut u128, _vn: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdi]",
        "movdqu xmm1, [rsi]",
        "sha256msg1 xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "ret",
    );
}

#[unsafe(naked)]
unsafe extern "C" fn asm_sha256su1(_vd: *mut u128, _vn: *const u128, _vm: *const u128) {
    naked_asm!(
        "movdqu xmm0, [rdx]",
        "movdqu xmm1, [rsi]",
        "movdqu xmm2, [rdi]",
        "palignr xmm0, xmm1, 4",
        "paddd xmm2, xmm0",
        "movdqu xmm0, [rdx]",
        "sha256msg2 xmm2, xmm0",
        "movdqu [rdi], xmm2",
        "ret",
    );
}

// ---------------------------------------------------------------------------
// Software fallback `extern "C"` stubs (matching naked-asm ABI)
// ---------------------------------------------------------------------------

unsafe extern "C" fn sw_aese(vd: *mut u128, vn: *const u128) {
    unsafe { *vd = aes_sw(CryptoOp::Aese, *vd, *vn) };
}
unsafe extern "C" fn sw_aesd(vd: *mut u128, vn: *const u128) {
    unsafe { *vd = aes_sw(CryptoOp::Aesd, *vd, *vn) };
}
unsafe extern "C" fn sw_aesmc(vd: *mut u128, vn: *const u128) {
    unsafe { *vd = aes_sw(CryptoOp::Aesmc, *vd, *vn) };
}
unsafe extern "C" fn sw_aesimc(vd: *mut u128, vn: *const u128) {
    unsafe { *vd = aes_sw(CryptoOp::Aesimc, *vd, *vn) };
}
unsafe extern "C" fn sw_aese_aesmc(vd: *mut u128, vn: *const u128) {
    unsafe {
        let mid = aes_sw(CryptoOp::Aese, *vd, *vn);
        *vd = aes_sw(CryptoOp::Aesmc, mid, mid);
    }
}
unsafe extern "C" fn sw_aesd_aesimc(vd: *mut u128, vn: *const u128) {
    unsafe {
        let mid = aes_sw(CryptoOp::Aesd, *vd, *vn);
        *vd = aes_sw(CryptoOp::Aesimc, mid, mid);
    }
}
unsafe extern "C" fn sw_pmull(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = pmull_sw(false, *vn, *vm) };
}
unsafe extern "C" fn sw_pmull2(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = pmull_sw(true, *vn, *vm) };
}
unsafe extern "C" fn sw_sha1c(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha1_sw(CryptoOp::Sha1c, *vd, *vn, *vm) };
}
unsafe extern "C" fn sw_sha1p(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha1_sw(CryptoOp::Sha1p, *vd, *vn, *vm) };
}
unsafe extern "C" fn sw_sha1m(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha1_sw(CryptoOp::Sha1m, *vd, *vn, *vm) };
}
unsafe extern "C" fn sw_sha1su0(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha1_sw(CryptoOp::Sha1su0, *vd, *vn, *vm) };
}
unsafe extern "C" fn sw_sha1su1(vd: *mut u128, vn: *const u128) {
    unsafe { *vd = sha1_sw(CryptoOp::Sha1su1, *vd, *vn, 0) };
}
unsafe extern "C" fn sw_sha256h(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha256_sw(CryptoOp::Sha256h, *vd, *vn, *vm) };
}
unsafe extern "C" fn sw_sha256h2(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha256_sw(CryptoOp::Sha256h2, *vd, *vn, *vm) };
}
unsafe extern "C" fn sw_sha256su0(vd: *mut u128, vn: *const u128) {
    unsafe { *vd = sha256_sw(CryptoOp::Sha256su0, *vd, *vn, 0) };
}
unsafe extern "C" fn sw_sha256su1(vd: *mut u128, vn: *const u128, vm: *const u128) {
    unsafe { *vd = sha256_sw(CryptoOp::Sha256su1, *vd, *vn, *vm) };
}

// ---------------------------------------------------------------------------
// Portable pure-Rust software reference implementations
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = {
    let mut inv = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        inv[AES_SBOX[i] as usize] = i as u8;
        i += 1;
    }
    inv
};

#[inline]
const fn gf_mul2(x: u8) -> u8 {
    let hi = (x >> 7) & 1;
    (x << 1) ^ (0x1b & 0u8.wrapping_sub(hi))
}

#[inline]
const fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut out = 0u8;
    let mut i = 0;
    while i < 8 {
        if b & 1 != 0 {
            out ^= a;
        }
        a = gf_mul2(a);
        b >>= 1;
        i += 1;
    }
    out
}

fn aes_sw(op: CryptoOp, vd: u128, vn: u128) -> u128 {
    const SHIFT_ROWS: [usize; 16] = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11];
    const INV_SHIFT_ROWS: [usize; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];

    let mut out = [0u8; 16];
    match op {
        CryptoOp::Aese => {
            let s = (vd ^ vn).to_le_bytes();
            for i in 0..16 {
                out[i] = AES_SBOX[s[SHIFT_ROWS[i]] as usize];
            }
        }
        CryptoOp::Aesd => {
            let s = (vd ^ vn).to_le_bytes();
            for i in 0..16 {
                out[i] = AES_INV_SBOX[s[INV_SHIFT_ROWS[i]] as usize];
            }
        }
        CryptoOp::Aesmc => {
            let s = vn.to_le_bytes();
            for col in 0..4 {
                let c = &s[col * 4..col * 4 + 4];
                out[col * 4] = gf_mul(2, c[0]) ^ gf_mul(3, c[1]) ^ c[2] ^ c[3];
                out[col * 4 + 1] = c[0] ^ gf_mul(2, c[1]) ^ gf_mul(3, c[2]) ^ c[3];
                out[col * 4 + 2] = c[0] ^ c[1] ^ gf_mul(2, c[2]) ^ gf_mul(3, c[3]);
                out[col * 4 + 3] = gf_mul(3, c[0]) ^ c[1] ^ c[2] ^ gf_mul(2, c[3]);
            }
        }
        CryptoOp::Aesimc => {
            let s = vn.to_le_bytes();
            for col in 0..4 {
                let c = &s[col * 4..col * 4 + 4];
                out[col * 4] = gf_mul(0x0e, c[0])
                    ^ gf_mul(0x0b, c[1])
                    ^ gf_mul(0x0d, c[2])
                    ^ gf_mul(0x09, c[3]);
                out[col * 4 + 1] = gf_mul(0x09, c[0])
                    ^ gf_mul(0x0e, c[1])
                    ^ gf_mul(0x0b, c[2])
                    ^ gf_mul(0x0d, c[3]);
                out[col * 4 + 2] = gf_mul(0x0d, c[0])
                    ^ gf_mul(0x09, c[1])
                    ^ gf_mul(0x0e, c[2])
                    ^ gf_mul(0x0b, c[3]);
                out[col * 4 + 3] = gf_mul(0x0b, c[0])
                    ^ gf_mul(0x0d, c[1])
                    ^ gf_mul(0x09, c[2])
                    ^ gf_mul(0x0e, c[3]);
            }
        }
        _ => unreachable!(),
    }
    u128::from_le_bytes(out)
}

fn pmull_sw(high: bool, vn: u128, vm: u128) -> u128 {
    let a = if high { (vn >> 64) as u64 } else { vn as u64 } as u128;
    let b = if high { (vm >> 64) as u64 } else { vm as u64 };
    let mut acc = 0u128;
    for i in 0..64 {
        if (b >> i) & 1 != 0 {
            acc ^= a << i;
        }
    }
    acc
}

#[inline]
fn to_u32x4(v: u128) -> [u32; 4] {
    [
        v as u32,
        (v >> 32) as u32,
        (v >> 64) as u32,
        (v >> 96) as u32,
    ]
}

#[inline]
fn from_u32x4(w: [u32; 4]) -> u128 {
    w[0] as u128 | (w[1] as u128) << 32 | (w[2] as u128) << 64 | (w[3] as u128) << 96
}

fn sha1_sw(op: CryptoOp, vd: u128, vn: u128, vm: u128) -> u128 {
    let d = to_u32x4(vd);
    let n = to_u32x4(vn);
    let m = to_u32x4(vm);
    match op {
        CryptoOp::Sha1c | CryptoOp::Sha1p | CryptoOp::Sha1m => {
            let mut x = d;
            let mut y = n[0];
            for &wi in &m {
                let t = match op {
                    CryptoOp::Sha1c => ((x[2] ^ x[3]) & x[1]) ^ x[3],
                    CryptoOp::Sha1p => x[1] ^ x[2] ^ x[3],
                    CryptoOp::Sha1m => (x[1] & x[2]) | ((x[1] | x[2]) & x[3]),
                    _ => unreachable!(),
                };
                let next_a = y
                    .wrapping_add(x[0].rotate_left(5))
                    .wrapping_add(t)
                    .wrapping_add(wi);
                let b_rot = x[1].rotate_left(30);
                y = x[3];
                x = [next_a, x[0], b_rot, x[2]];
            }
            from_u32x4(x)
        }
        CryptoOp::Sha1su0 => {
            let t = [d[2], d[3], n[0], n[1]];
            from_u32x4([
                t[0] ^ d[0] ^ m[0],
                t[1] ^ d[1] ^ m[1],
                t[2] ^ d[2] ^ m[2],
                t[3] ^ d[3] ^ m[3],
            ])
        }
        CryptoOp::Sha1su1 => {
            let r0 = (d[0] ^ n[1]).rotate_left(1);
            let r1 = (d[1] ^ n[2]).rotate_left(1);
            let r2 = (d[2] ^ n[3]).rotate_left(1);
            let r3 = (d[3] ^ r0).rotate_left(1);
            from_u32x4([r0, r1, r2, r3])
        }
        _ => unreachable!(),
    }
}

fn sha256_sw(op: CryptoOp, vd: u128, vn: u128, vm: u128) -> u128 {
    let d = to_u32x4(vd);
    let n = to_u32x4(vn);
    let m = to_u32x4(vm);
    match op {
        CryptoOp::Sha256h | CryptoOp::Sha256h2 => {
            let (mut x, mut y) = if op == CryptoOp::Sha256h {
                (d, n)
            } else {
                (n, d)
            };
            for &wk in &m {
                let ch = ((y[1] ^ y[2]) & y[0]) ^ y[2];
                let maj = (x[0] & x[1]) | ((x[0] | x[1]) & x[2]);
                let s1 = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
                let s0 = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
                let t1 = y[3].wrapping_add(s1).wrapping_add(ch).wrapping_add(wk);
                let t2 = s0.wrapping_add(maj);
                y = [x[3].wrapping_add(t1), y[0], y[1], y[2]];
                x = [t1.wrapping_add(t2), x[0], x[1], x[2]];
            }
            from_u32x4(if op == CryptoOp::Sha256h { x } else { y })
        }
        CryptoOp::Sha256su0 => {
            let t = [d[1], d[2], d[3], n[0]];
            let mut out = [0u32; 4];
            for i in 0..4 {
                let sig0 = t[i].rotate_right(7) ^ t[i].rotate_right(18) ^ (t[i] >> 3);
                out[i] = d[i].wrapping_add(sig0);
            }
            from_u32x4(out)
        }
        CryptoOp::Sha256su1 => {
            let t0 = [n[1], n[2], n[3], m[0]];
            let sig1 = |x: u32| x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10);
            let r0 = d[0].wrapping_add(t0[0]).wrapping_add(sig1(m[2]));
            let r1 = d[1].wrapping_add(t0[1]).wrapping_add(sig1(m[3]));
            let r2 = d[2].wrapping_add(t0[2]).wrapping_add(sig1(r0));
            let r3 = d[3].wrapping_add(t0[3]).wrapping_add(sig1(r1));
            from_u32x4([r0, r1, r2, r3])
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u128(seed: &mut u64) -> u128 {
        let mut step = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *seed
        };
        step() as u128 | (step() as u128) << 64
    }

    #[test]
    fn hw_offload_matches_sw_reference_on_all_16_ops() {
        let all_ops = [
            CryptoOp::Aese,
            CryptoOp::Aesd,
            CryptoOp::Aesmc,
            CryptoOp::Aesimc,
            CryptoOp::Pmull,
            CryptoOp::Pmull2,
            CryptoOp::Sha1c,
            CryptoOp::Sha1p,
            CryptoOp::Sha1m,
            CryptoOp::Sha1su0,
            CryptoOp::Sha1h,
            CryptoOp::Sha1su1,
            CryptoOp::Sha256h,
            CryptoOp::Sha256h2,
            CryptoOp::Sha256su0,
            CryptoOp::Sha256su1,
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..256 {
            let vd = next_u128(&mut seed);
            let vn = next_u128(&mut seed);
            let vm = next_u128(&mut seed);
            for op in all_ops {
                let sw = match op {
                    CryptoOp::Aese | CryptoOp::Aesd | CryptoOp::Aesmc | CryptoOp::Aesimc => {
                        aes_sw(op, vd, vn)
                    }
                    CryptoOp::Pmull | CryptoOp::Pmull2 => pmull_sw(op == CryptoOp::Pmull2, vn, vm),
                    CryptoOp::Sha1h => (vn as u32).rotate_left(30) as u128,
                    CryptoOp::Sha1c
                    | CryptoOp::Sha1p
                    | CryptoOp::Sha1m
                    | CryptoOp::Sha1su0
                    | CryptoOp::Sha1su1 => sha1_sw(op, vd, vn, vm),
                    CryptoOp::Sha256h
                    | CryptoOp::Sha256h2
                    | CryptoOp::Sha256su0
                    | CryptoOp::Sha256su1 => sha256_sw(op, vd, vn, vm),
                };
                let got = execute(op, vd, vn, vm);
                assert_eq!(
                    got, sw,
                    "mismatch for {op:?}: vd={vd:#x} vn={vn:#x} vm={vm:#x}"
                );
                // Also verify aliasing (`vd == vn == vm` pointing to the same slot).
                let mut aliased = vd;
                let stub = jit_stub(op);
                if is_three_reg(op) {
                    let f: unsafe extern "C" fn(*mut u128, *const u128, *const u128) =
                        unsafe { std::mem::transmute(stub) };
                    let p = &mut aliased as *mut u128;
                    unsafe { f(p, p, p) };
                } else {
                    let f: unsafe extern "C" fn(*mut u128, *const u128) =
                        unsafe { std::mem::transmute(stub) };
                    let p = &mut aliased as *mut u128;
                    unsafe { f(p, p) };
                }
                assert_eq!(aliased, execute(op, vd, vd, vd), "aliasing {op:?}");
            }
            // Verify fused `aese; aesmc` and `aesd; aesimc` naked asm stubs.
            let enc_f: unsafe extern "C" fn(*mut u128, *const u128) =
                unsafe { std::mem::transmute(jit_fused_aes_stub(true)) };
            let mut fused_enc = vd;
            unsafe { enc_f(&mut fused_enc, &vn) };
            let ref_enc = aes_sw(CryptoOp::Aesmc, 0, aes_sw(CryptoOp::Aese, vd, vn));
            assert_eq!(fused_enc, ref_enc);

            let dec_f: unsafe extern "C" fn(*mut u128, *const u128) =
                unsafe { std::mem::transmute(jit_fused_aes_stub(false)) };
            let mut fused_dec = vd;
            unsafe { dec_f(&mut fused_dec, &vn) };
            let ref_dec = aes_sw(CryptoOp::Aesimc, 0, aes_sw(CryptoOp::Aesd, vd, vn));
            assert_eq!(fused_dec, ref_dec);
        }
    }

    #[test]
    fn fips197_aes128_round_trip() {
        // FIPS-197 Appendix B test vector:
        // Plaintext:  32 43 f6 a8 88 5a 30 8d 31 31 98 a2 e0 37 07 34
        // Key:        2b 7e 15 16 28 ae d2 a6 ab f7 15 88 09 cf 4f 3c
        // Ciphertext: 39 25 84 1d 02 dc 09 fb dc 11 85 97 19 6a 0b 32
        let pt = u128::from_le_bytes([
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ]);
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        // Expand AES-128 round keys.
        const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
        let mut rk = [[0u8; 16]; 11];
        rk[0] = key;
        for r in 0..10 {
            let prev = rk[r];
            let mut next = [0u8; 16];
            next[0] = prev[0] ^ AES_SBOX[prev[13] as usize] ^ RCON[r];
            next[1] = prev[1] ^ AES_SBOX[prev[14] as usize];
            next[2] = prev[2] ^ AES_SBOX[prev[15] as usize];
            next[3] = prev[3] ^ AES_SBOX[prev[12] as usize];
            for i in 4..16 {
                next[i] = prev[i] ^ next[i - 4];
            }
            rk[r + 1] = next;
        }
        let rk_u128 = rk.map(u128::from_le_bytes);

        // Encrypt using ARMv8 AESE/AESMC sequence.
        let mut state = pt;
        for &k in &rk_u128[..9] {
            state = execute(CryptoOp::Aese, state, k, 0);
            state = execute(CryptoOp::Aesmc, 0, state, 0);
        }
        state = execute(CryptoOp::Aese, state, rk_u128[9], 0) ^ rk_u128[10];
        let expected_ct = u128::from_le_bytes([
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ]);
        assert_eq!(state, expected_ct);

        // Decrypt using ARMv8 AESD/AESIMC equivalent-inverse-cipher sequence.
        let mut dec = state;
        dec = execute(CryptoOp::Aesd, dec, rk_u128[10], 0);
        dec = execute(CryptoOp::Aesimc, 0, dec, 0);
        for &k in rk_u128[2..10].iter().rev() {
            let ik = execute(CryptoOp::Aesimc, 0, k, 0);
            dec = execute(CryptoOp::Aesd, dec, ik, 0);
            dec = execute(CryptoOp::Aesimc, 0, dec, 0);
        }
        let ik1 = execute(CryptoOp::Aesimc, 0, rk_u128[1], 0);
        dec = execute(CryptoOp::Aesd, dec, ik1, 0) ^ rk_u128[0];
        assert_eq!(dec, pt);
    }

    #[test]
    fn fips180_sha256_abc_vector() {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        // Padded 64-byte block for "abc": 61 62 63 80 00...00 00 18.
        let mut msg = [0u32; 16];
        msg[0] = 0x6162_6380;
        msg[15] = 24;
        let mut w = [
            from_u32x4([msg[0], msg[1], msg[2], msg[3]]),
            from_u32x4([msg[4], msg[5], msg[6], msg[7]]),
            from_u32x4([msg[8], msg[9], msg[10], msg[11]]),
            from_u32x4([msg[12], msg[13], msg[14], msg[15]]),
        ];
        let init_abcd = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a];
        let init_efgh = [0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        let mut abcd = from_u32x4(init_abcd);
        let mut efgh = from_u32x4(init_efgh);
        for chunk in 0..16 {
            let w_cur = if chunk < 4 {
                w[chunk]
            } else {
                let s0 = execute(CryptoOp::Sha256su0, w[0], w[1], 0);
                let next = execute(CryptoOp::Sha256su1, s0, w[2], w[3]);
                w = [w[1], w[2], w[3], next];
                next
            };
            let w_words = to_u32x4(w_cur);
            let wk = from_u32x4([
                w_words[0].wrapping_add(K[chunk * 4]),
                w_words[1].wrapping_add(K[chunk * 4 + 1]),
                w_words[2].wrapping_add(K[chunk * 4 + 2]),
                w_words[3].wrapping_add(K[chunk * 4 + 3]),
            ]);
            let tmp = abcd;
            abcd = execute(CryptoOp::Sha256h, abcd, efgh, wk);
            efgh = execute(CryptoOp::Sha256h2, efgh, tmp, wk);
        }
        let final_a = to_u32x4(abcd);
        let final_e = to_u32x4(efgh);
        let digest = [
            final_a[0].wrapping_add(init_abcd[0]),
            final_a[1].wrapping_add(init_abcd[1]),
            final_a[2].wrapping_add(init_abcd[2]),
            final_a[3].wrapping_add(init_abcd[3]),
            final_e[0].wrapping_add(init_efgh[0]),
            final_e[1].wrapping_add(init_efgh[1]),
            final_e[2].wrapping_add(init_efgh[2]),
            final_e[3].wrapping_add(init_efgh[3]),
        ];
        // SHA-256("abc") = ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad
        assert_eq!(
            digest,
            [
                0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61,
                0xf20015ad,
            ]
        );
    }

    #[test]
    fn fips180_sha1_abc_vector() {
        // SHA-1("abc") = a9993e36 4706816a ba3e2571 7850c26c 9cd0d89d
        let mut msg = [0u32; 16];
        msg[0] = 0x6162_6380;
        msg[15] = 24;
        let mut w = [
            from_u32x4([msg[0], msg[1], msg[2], msg[3]]),
            from_u32x4([msg[4], msg[5], msg[6], msg[7]]),
            from_u32x4([msg[8], msg[9], msg[10], msg[11]]),
            from_u32x4([msg[12], msg[13], msg[14], msg[15]]),
        ];
        let init_abcd = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
        let init_e = 0xc3d2e1f0u32;
        let mut abcd = from_u32x4(init_abcd);
        let mut e = init_e as u128;
        const K: [u32; 4] = [0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6];
        for chunk in 0..20 {
            let w_cur = if chunk < 4 {
                w[chunk]
            } else {
                let s0 = execute(CryptoOp::Sha1su0, w[0], w[1], w[2]);
                let next = execute(CryptoOp::Sha1su1, s0, w[3], 0);
                w = [w[1], w[2], w[3], next];
                next
            };
            let k = K[chunk / 5];
            let ww = to_u32x4(w_cur);
            let wk = from_u32x4([
                ww[0].wrapping_add(k),
                ww[1].wrapping_add(k),
                ww[2].wrapping_add(k),
                ww[3].wrapping_add(k),
            ]);
            let next_e = execute(CryptoOp::Sha1h, 0, abcd, 0);
            let op = match chunk / 5 {
                0 => CryptoOp::Sha1c,
                1 | 3 => CryptoOp::Sha1p,
                2 => CryptoOp::Sha1m,
                _ => unreachable!(),
            };
            abcd = execute(op, abcd, e, wk);
            e = next_e;
        }
        let fa = to_u32x4(abcd);
        let digest = [
            fa[0].wrapping_add(init_abcd[0]),
            fa[1].wrapping_add(init_abcd[1]),
            fa[2].wrapping_add(init_abcd[2]),
            fa[3].wrapping_add(init_abcd[3]),
            (e as u32).wrapping_add(init_e),
        ];
        assert_eq!(
            digest,
            [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d]
        );
    }
}
