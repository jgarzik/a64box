//! Refuses to start on a host CPU older than x86-64-v3.
//!
//! The compiler may use AVX2 or BMI anywhere in this binary, and it folds
//! `is_x86_feature_detected!` to `true` for features the build enables. So the
//! check is assembly, and the loader runs it from `.preinit_array` before any
//! compiled Rust code.

use std::arch::naked_asm;

/// CPUID leaf 1 ECX: FMA, CMPXCHG16B, SSE4.2, MOVBE, POPCNT, OSXSAVE, AVX, F16C.
const LEAF1_ECX: u32 =
    1 << 12 | 1 << 13 | 1 << 20 | 1 << 22 | 1 << 23 | 1 << 27 | 1 << 28 | 1 << 29;
/// CPUID leaf 7 EBX: BMI1, AVX2, BMI2.
const LEAF7_EBX: u32 = 1 << 3 | 1 << 5 | 1 << 8;
/// CPUID leaf 0x8000_0001 ECX: LZCNT.
const EXTENDED_ECX: u32 = 1 << 5;
/// XCR0: the kernel saves both XMM and YMM state.
const XCR0_AVX: u32 = 1 << 1 | 1 << 2;

const REFUSAL: &str = "a64box: this host lacks x86-64-v3 CPU features\n";

#[used]
#[unsafe(link_section = ".preinit_array")]
static CHECK: unsafe extern "C" fn() = require_x86_64_v3;

/// Returns on a supported host. Otherwise prints [`REFUSAL`] and exits with 1.
#[unsafe(naked)]
unsafe extern "C" fn require_x86_64_v3() {
    naked_asm!(
        // CPUID clobbers rbx, which the caller owns.
        "push rbx",
        "xor eax, eax",
        "cpuid",
        "cmp eax, 7",
        "jb 2f",

        "mov eax, 1",
        "cpuid",
        "and ecx, {leaf1}",
        "cmp ecx, {leaf1}",
        "jne 2f",

        // OSXSAVE, checked above, makes XGETBV safe to execute.
        "xor ecx, ecx",
        "xgetbv",
        "and eax, {xcr0}",
        "cmp eax, {xcr0}",
        "jne 2f",

        "mov eax, 7",
        "xor ecx, ecx",
        "cpuid",
        "and ebx, {leaf7}",
        "cmp ebx, {leaf7}",
        "jne 2f",

        "mov eax, 0x80000001",
        "cpuid",
        "test ecx, {extended}",
        "jz 2f",
        "pop rbx",
        "ret",

        "2:",
        "mov eax, {write}",
        "mov edi, 2",
        "lea rsi, [rip + {message}]",
        "mov edx, {length}",
        "syscall",
        "mov eax, {exit}",
        "mov edi, 1",
        "syscall",
        "ud2",
        leaf1 = const LEAF1_ECX,
        leaf7 = const LEAF7_EBX,
        extended = const EXTENDED_ECX,
        xcr0 = const XCR0_AVX,
        write = const libc::SYS_write,
        exit = const libc::SYS_exit_group,
        message = sym MESSAGE,
        length = const REFUSAL.len(),
    )
}

static MESSAGE: [u8; REFUSAL.len()] = *REFUSAL.as_bytes().first_chunk().unwrap();
