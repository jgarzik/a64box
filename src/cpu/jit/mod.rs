//! Shared dual-mapped W^X JIT code cache and Cranelift execution backend.
//!
//! Native x86-64 code is allocated inside a bounded 384 MiB `memfd_create`
//! arena mapped twice: once `PROT_READ | PROT_WRITE` for emission and once
//! `PROT_READ | PROT_EXEC` for execution across all vCPU threads. This
//! maintains strict W^X without `mprotect` syscalls or host TLB shootdowns.
//!
//! Blocks are keyed by `(guest_phys_addr, context_flags)` so kernel, libc
//! and shared binaries compile once across all ASIDs, KPTI transitions and
//! SMP vCPUs. Coherence with self-modifying code, DMA writes and `IC`
//! maintenance reuses [`crate::ram::Ram`]'s atomic code-page bitmap and epoch
//! counters.

#[expect(unsafe_code)]
mod cache;
mod common;
mod fp_lift;
#[expect(unsafe_code)]
mod helpers;
mod lift;
mod lift_mem;
mod simd_lift;
#[expect(unsafe_code)]
mod state;
mod t1;
mod x64_asm;

#[cfg(test)]
mod lift_gate_tests;
#[cfg(test)]
#[expect(unsafe_code)]
mod tests;

use super::Cpu;
use crate::board::Board;
use std::sync::OnceLock;

pub use cache::{BlockMeta, CompileJob, JitCache};
pub use common::{
    FLAG_CRYPTO, FLAG_DZE, FLAG_EL0_VCT, FLAG_FP_ENABLED, FLAG_LSE, FLAG_SP_ALIGN, FLAG_SP_SEL,
    FLAG_USER,
};
use helpers::{
    jit_atomic_rmw, jit_cache_maint_slow, jit_cas, jit_clock_now, jit_clrex, jit_crc,
    jit_dc_zva_slow, jit_fp_binary_slow, jit_fp_cmp_slow, jit_fp_cvt_slow, jit_fp_fma_slow,
    jit_fp_sqrt_slow, jit_lazy_nzcv, jit_ldp_slow, jit_ldxr, jit_link_direct, jit_link_direct_t1,
    jit_load_slow, jit_patch_rsb_slot, jit_promote_t1, jit_simd_fp_slow, jit_store_slow,
    jit_stp_slow, jit_stxr, jit_sync_tlb, jit_sync_tlb_status, jit_vldp_slow, jit_vload_slow,
    jit_vstore_slow, jit_vstp_slow, jit_write_ttbr, preserve_all_stub,
};
pub use lift::{Compiler, is_lifted};
pub use state::{JitState, L1_SLOTS, RSB_SLOTS, T1_HITS_SLOTS};
pub use t1::{T1Compiler, is_lifted as t1_is_lifted};

/// Page-address mask stripping both page offset (bits 11..0) and top-byte TBI
/// tag (bits 63..56) so tagged VAs match `TLBI VAE1`.
pub(crate) const TBI_PAGE_MASK: u64 = 0x00ff_ffff_ffff_f000;

/// Canonical x86-64 8-byte NOP (`nop dword ptr [rax + rax*1 + 0]`), used as the
/// unpatched initial bytes of an 8-byte-aligned direct-link jump slot.
pub(super) const PATCH_NOP8: [u8; 8] = [0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00];

/// Permanent 4 KiB shared T1/T2 trampoline page reserved at offset `0..4096`
/// of `WxArena`, enabling 5-byte PC-relative `call rel32` / `jmp rel32` from
/// every T1 block in both ping-pong halves.
pub(super) const TRAMP_BYTES: usize = 4096;

/// Default W^X code cache size (384 MiB, split into two 192 MiB ping-pong halves
/// for epoch-quiescent reclamation). Demand-paged via `memfd_create` so small
/// guests only allocate what they emit.
pub(super) const CODE_CACHE_BYTES: usize = 384 << 20;
/// Small W^X code cache size (`A64BOX_DEBUG=small-cache`, two 1 MiB halves) used
/// by `tools/archtest` and `tools/soak` to exercise live SMP arena reclamation.
pub(super) const SMALL_CODE_CACHE_BYTES: usize = 2 << 20;

/// JIT execution mode selected once at startup (default: [`JitMode::Async`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JitMode {
    /// Production default: sync T1 on warm blocks + async T2 Cranelift on hot blocks.
    #[default]
    Async,
    /// Compile synchronously on first hit with T2 Cranelift (`A64BOX_DEBUG=jit-sync`).
    Sync,
    /// Compile synchronously on first hit with T1 x86-64 emitter (`A64BOX_DEBUG=t1-sync`).
    T1Sync,
    /// Pure T0 interpreter (`A64BOX_DEBUG=nojit`).
    Off,
}

/// Process-wide debug/test-harness flags parsed once from `A64BOX_DEBUG`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DebugFlags {
    pub jit_mode: JitMode,
    pub no_t1: bool,
    pub small_cache: bool,
    pub perfmap: bool,
}

static DEBUG_FLAGS: OnceLock<DebugFlags> = OnceLock::new();

/// Parses a comma-separated `A64BOX_DEBUG` flag list, failing fast on unknown
/// or conflicting flags so typos never silently act as no-ops.
pub fn parse_debug_flags(spec: &str) -> Result<DebugFlags, String> {
    let mut flags = DebugFlags::default();
    let mut saw_nojit = false;
    let mut saw_sync = false;
    let mut saw_t1_sync = false;
    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        match token {
            "nojit" => saw_nojit = true,
            "jit-sync" => saw_sync = true,
            "t1-sync" => saw_t1_sync = true,
            "not1" => flags.no_t1 = true,
            "small-cache" => flags.small_cache = true,
            "perfmap" => flags.perfmap = true,
            other => {
                return Err(format!(
                    "unknown A64BOX_DEBUG flag {other:?} (expected: nojit, jit-sync, t1-sync, not1, small-cache, perfmap)"
                ));
            }
        }
    }
    let modes = (saw_nojit as u8) + (saw_sync as u8) + (saw_t1_sync as u8);
    if modes > 1 {
        return Err(
            "conflicting A64BOX_DEBUG flags: choose at most one of nojit, jit-sync, t1-sync".into(),
        );
    }
    if saw_t1_sync && flags.no_t1 {
        return Err("conflicting A64BOX_DEBUG flags: t1-sync and not1".into());
    }
    flags.jit_mode = if saw_nojit {
        JitMode::Off
    } else if saw_sync {
        JitMode::Sync
    } else if saw_t1_sync {
        JitMode::T1Sync
    } else {
        JitMode::Async
    };
    Ok(flags)
}

/// Reads and validates `A64BOX_DEBUG` once at process startup.
pub fn init_debug_from_env() -> Result<(), String> {
    let flags = match std::env::var_os("A64BOX_DEBUG") {
        None => DebugFlags::default(),
        Some(raw) => {
            let text = raw
                .into_string()
                .map_err(|_| "A64BOX_DEBUG must be valid UTF-8".to_owned())?;
            parse_debug_flags(&text)?
        }
    };
    let _ = DEBUG_FLAGS.set(flags);
    Ok(())
}

#[inline]
pub fn debug_flags() -> DebugFlags {
    DEBUG_FLAGS.get().copied().unwrap_or_default()
}

/// Return codes from a JIT-compiled native block back to the vCPU loop.
pub const EXIT_CONTINUE: u64 = 0;
pub const EXIT_FALLBACK: u64 = 1;
pub const EXIT_FAULT: u64 = 2;
pub const EXIT_SP_ALIGN: u64 = 3;
pub const EXIT_IRQ_YIELD: u64 = 4;

/// Status codes returned by slow memory/atomic helpers to JIT code.
pub const STATUS_OK: u64 = 0;
pub const STATUS_FAULT: u64 = 1;
pub const STATUS_SMC: u64 = 2;
pub const STATUS_EXCL_FAIL: u64 = 3;

/// Native x86-64 entry point for a compiled guest region.
///
/// ABI: SysV AMD64 (`rdi = *mut Cpu`, `rsi = *const Board`), returning one of
/// `EXIT_CONTINUE`, `EXIT_FALLBACK`, `EXIT_FAULT`, `EXIT_SP_ALIGN`, or
/// `EXIT_IRQ_YIELD`.
pub type JitFn = unsafe extern "C" fn(*mut Cpu, *const Board) -> u64;

/// Function signature for the persistent-frame T1 entry trampoline.
pub type EnterT1Fn = unsafe extern "C" fn(*mut Cpu, *const Board, usize) -> u64;

/// Converts a permanent T1 entry trampoline address into [`EnterT1Fn`].
///
/// # Safety
/// `addr` must be `T1Trampolines::enter_t1` in mapped RX memory.
#[inline]
#[expect(unsafe_code)]
pub unsafe fn enter_t1_addr_to_fn(addr: usize) -> EnterT1Fn {
    // SAFETY: Caller guarantees `addr` is `T1Trampolines::enter_t1` in RX memory.
    unsafe { std::mem::transmute::<usize, EnterT1Fn>(addr) }
}

/// Converts a verified executable code address inside [`WxArena::rx`] into a
/// [`JitFn`] function pointer.
///
/// # Safety
/// `addr` must point to a valid published x86-64 function in `WxArena::rx`
/// obeying the [`JitFn`] SysV AMD64 ABI.
#[inline]
#[expect(unsafe_code)]
pub(super) unsafe fn code_addr_to_fn(addr: usize) -> JitFn {
    // SAFETY: caller guarantees `addr` is a published `JitFn` entry point.
    unsafe { std::mem::transmute::<usize, JitFn>(addr) }
}
