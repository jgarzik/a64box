//! Runtime `extern "C"` helpers called from JIT-compiled T1/T2 code and
//! `CallConv::PreserveAll` cold-helper trampolines.

use super::cache::{ENTRY_TIER2_BIT, WxArena};
use super::lift;
use super::state::T2_PROMOTE_WRAPS;
use super::x64_asm;
use super::{
    CompileJob, FLAG_USER, STATUS_EXCL_FAIL, STATUS_FAULT, STATUS_OK, STATUS_SMC, is_lifted,
};
use crate::board::Board;
use crate::cpu::decode::{AtomicOp, FpBinary, FpUnary, Round};
use crate::cpu::mmu::Access;
use crate::cpu::{Cpu, Exclusive, Fault, exec, fp, simd};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

/// Cold helper called from an unpatched intra-page direct-link exit stub.
/// Looks up the same-page target block in `board.jit` for a T2 Cranelift caller,
/// atomically patching `patch_rx_addr` into `JMP rel32` when the target is also T2
/// (`dst_tier >= 2` and same `WxArena` half), and returns the T2 `JitFn` address
/// (or 0 if uncompiled or T1-only so the trampoline returns `EXIT_CONTINUE`).
pub(super) unsafe extern "C" fn jit_link_direct(
    cpu: *mut Cpu,
    board: *const Board,
    patch_rx_addr: usize,
    meta: u64,
) -> usize {
    // SAFETY: `cpu` and `board` are valid pointers passed from the link trampoline.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        if cpu.jit.reclaim_epoch != board.jit.reclaim_epoch()
            || cpu.jit.code_epoch != cpu.ram.code_epoch()
        {
            return 0;
        }
        let flags = (meta & 0xff) as u8;
        let target_va = cpu.arch.pc;
        if let Some((func, dst_tier)) = cpu.jit.l1.lookup(target_va, flags) {
            if dst_tier >= 2 {
                board
                    .jit
                    .try_patch_direct_jump(patch_rx_addr, func as usize);
                return func as usize;
            }
            return (func as usize) | 1;
        }
        let user = (flags & FLAG_USER) != 0;
        let page_va = target_va & !4095;
        let page = if let Some(host) = cpu.tlb.lookup(page_va, Access::Fetch, user) {
            host
        } else {
            match cpu.resolve(board, target_va, Access::Fetch, user) {
                Ok(Ok(host)) => host.wrapping_sub((target_va & 4095) as usize),
                _ => return 0,
            }
        };
        let target_pa = cpu.ram.pa_of_host_ptr(page) + (target_va & 4095);
        if let Some((func, epoch, dst_tier)) = board.jit.lookup_tier(&cpu.ram, target_pa, flags) {
            if cpu.jit.code_epoch != epoch {
                return 0;
            }
            cpu.jit
                .l1
                .insert(target_va, flags, board.jit.rx_base(), func, dst_tier);
            if dst_tier >= 2 {
                board
                    .jit
                    .try_patch_direct_jump(patch_rx_addr, func as usize);
                return func as usize;
            }
            return (func as usize) | 1;
        }
        0
    }
}

/// Looks up the same-page target block in `board.jit` for a zero-prologue T1 caller.
/// - If target is T1 (`dst_tier == 1`): atomically patches `JMP rel32` and returns `func as usize`.
/// - If target is T2 (`dst_tier >= 2`): populates per-vCPU `JitL1` and returns `(func as usize) | 1`
///   so `link_direct_t1` tears down the persistent T1 frame and tail-jumps into T2.
/// - Otherwise returns `0` (`EXIT_CONTINUE`).
pub(super) unsafe extern "C" fn jit_link_direct_t1(
    cpu: *mut Cpu,
    board: *const Board,
    patch_rx_addr: usize,
    meta: u64,
) -> usize {
    // SAFETY: `cpu` and `board` are valid pointers passed from `link_direct_t1`.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        if cpu.jit.reclaim_epoch != board.jit.reclaim_epoch()
            || cpu.jit.code_epoch != cpu.ram.code_epoch()
        {
            return 0;
        }
        let flags = (meta & 0xff) as u8;
        let target_va = cpu.arch.pc;
        if let Some((func, dst_tier)) = cpu.jit.l1.lookup(target_va, flags) {
            if dst_tier == 1 {
                board
                    .jit
                    .try_patch_direct_jump(patch_rx_addr, func as usize);
                return func as usize;
            }
            return (func as usize) | 1;
        }
        let user = (flags & FLAG_USER) != 0;
        let page_va = target_va & !4095;
        let page = if let Some(host) = cpu.tlb.lookup(page_va, Access::Fetch, user) {
            host
        } else {
            match cpu.resolve(board, target_va, Access::Fetch, user) {
                Ok(Ok(host)) => host.wrapping_sub((target_va & 4095) as usize),
                _ => return 0,
            }
        };
        let target_pa = cpu.ram.pa_of_host_ptr(page) + (target_va & 4095);
        if let Some((func, epoch, dst_tier)) = board.jit.lookup_tier(&cpu.ram, target_pa, flags) {
            if cpu.jit.code_epoch != epoch {
                return 0;
            }
            cpu.jit
                .l1
                .insert(target_va, flags, board.jit.rx_base(), func, dst_tier);
            if dst_tier == 1 {
                board
                    .jit
                    .try_patch_direct_jump(patch_rx_addr, func as usize);
                return func as usize;
            }
            return (func as usize) | 1;
        }
        0
    }
}

/// Cold helper called on the first `BL`/`BLR` execution when its trailing
/// 4-byte `ret_rx_off` slot is still `u32::MAX`. Resolves the same-page return
/// continuation `ret_va`, patches the slot when compiled in the same half
/// (including non-promotable pure-scalar T1 targets for T2 callers), and
/// returns the resolved `rx_off` (or `u32::MAX` if not yet compiled).
pub(super) unsafe extern "C" fn jit_patch_rsb_slot(
    cpu: *mut Cpu,
    board: *const Board,
    ret_va: u64,
    slot_rx_addr: usize,
    meta: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from `BL`/`BLR` code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        if cpu.jit.reclaim_epoch != board.jit.reclaim_epoch()
            || cpu.jit.code_epoch != cpu.ram.code_epoch()
        {
            return u32::MAX as u64;
        }
        let flags = (meta & 0xff) as u8;
        let src_tier = ((meta >> 8) & 0xff) as u8;
        if let Some((func, dst_tier)) = cpu.jit.l1.lookup(ret_va, flags)
            && (src_tier == 1 || dst_tier >= 2)
        {
            let mut rx_off = ((func as usize) - board.jit.rx_base()) as u32;
            if dst_tier >= 2 {
                rx_off |= ENTRY_TIER2_BIT;
            }
            board.jit.try_patch_u32_slot(slot_rx_addr, rx_off);
            return rx_off as u64;
        }
        let user = (flags & FLAG_USER) != 0;
        let page_va = ret_va & !4095;
        let page = if let Some(host) = cpu.tlb.lookup(page_va, Access::Fetch, user) {
            host
        } else {
            match cpu.resolve(board, ret_va, Access::Fetch, user) {
                Ok(Ok(host)) => host.wrapping_sub((ret_va & 4095) as usize),
                _ => return u32::MAX as u64,
            }
        };
        let ret_pa = cpu.ram.pa_of_host_ptr(page) + (ret_va & 4095);
        if let Some((func, epoch, dst_tier, promotable)) =
            board.jit.lookup_entry(&cpu.ram, ret_pa, flags)
        {
            if cpu.jit.code_epoch != epoch {
                return u32::MAX as u64;
            }
            cpu.jit
                .l1
                .insert(ret_va, flags, board.jit.rx_base(), func, dst_tier);
            let mut rx_off = ((func as usize) - board.jit.rx_base()) as u32;
            if dst_tier >= 2 {
                rx_off |= ENTRY_TIER2_BIT;
            }
            if src_tier == 1 || dst_tier >= 2 || !promotable {
                board.jit.try_patch_u32_slot(slot_rx_addr, rx_off);
            }
            return rx_off as u64;
        }
        u32::MAX as u64
    }
}

/// Cold helper called from promotable T1 entries every 16 hits: either upgrades this
/// vCPU's `JitL1` slot to an already-published T2 Cranelift region or enqueues
/// async background T2 compilation.
pub(super) unsafe extern "C" fn jit_promote_t1(
    cpu: *mut Cpu,
    board: *const Board,
    pc: u64,
    flags: u64,
) {
    // SAFETY: `cpu` and `board` are valid pointers passed from promotable T1 entry code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let flags = flags as u8;
        let user = (flags & FLAG_USER) != 0;
        let page_va = pc & !4095;
        let page = if let Some(host) = cpu.tlb.lookup(page_va, Access::Fetch, user) {
            host
        } else {
            match cpu.resolve(board, pc, Access::Fetch, user) {
                Ok(Ok(host)) => host.wrapping_sub((pc & 4095) as usize),
                _ => return,
            }
        };
        let pfn = cpu.ram.pfn_of_host_ptr(page);
        let pa = cpu.ram.pa_of_host_ptr(page) + (pc & 4095);
        if let Some((func, epoch, tier)) = board.jit.lookup_tier(&cpu.ram, pa, flags) {
            if tier >= 2 {
                if cpu.jit.code_epoch != epoch {
                    cpu.invalidate_fetch();
                    cpu.jit.code_epoch = epoch;
                }
                cpu.jit.l1.insert(pc, flags, board.jit.rx_base(), func, 2);
                return;
            }
            // Confirm hotness with the exact-tagged table so modulo collisions
            // in `t1_hits` never promote cold bystander blocks to T2 Cranelift.
            if !cpu.jit.bump_hot_at(pc, T2_PROMOTE_WRAPS) {
                return;
            }
            let start_idx = ((pc & 4095) >> 2) as usize;
            let (insns_arc, _, page_epoch, ic_all) = cpu.decode_page_arc(board, pfn);
            if is_lifted(insns_arc[start_idx], flags) {
                board.jit.enqueue(CompileJob {
                    phys_addr: pa,
                    flags,
                    pfn,
                    page_epoch,
                    ic_all_epoch: ic_all,
                    start_idx,
                    insns: insns_arc,
                });
            }
        }
    }
}

/// Cold helper: slow guest load (TLB miss, page crossing, or MMIO).
/// Writes the loaded value into `*out_ptr` on success and returns `STATUS_OK`,
/// or records `cpu.pending_fault` and returns `STATUS_FAULT` so the shared
/// JIT exit block flushes exact pre-instruction architectural state first.
pub(super) unsafe extern "C" fn jit_load_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    bytes: u64,
    user: u64,
    out_ptr: *mut u64,
) -> u64 {
    // SAFETY: `cpu`, `board`, and `out_ptr` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        match cpu.load(board, va, bytes as usize, user != 0) {
            Ok(val) => {
                out_ptr.write(val as u64);
                STATUS_OK
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Cold helper: slow guest store (TLB miss, page crossing, code page SMC, or MMIO).
/// Returns `STATUS_OK`, `STATUS_FAULT` (with `cpu.pending_fault` set), or
/// `STATUS_SMC` (succeeded, but invalidated code pages or `JitL1`).
pub(super) unsafe extern "C" fn jit_store_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    bytes: u64,
    value: u64,
    user: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        match cpu.store(board, va, bytes as usize, value as u128, user != 0) {
            Ok(()) => {
                if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                    STATUS_SMC
                } else {
                    STATUS_OK
                }
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Cold helper: slow guest integer `LDP`/`LDPSW` (`size_and_user = size | (user << 8)`).
pub(super) unsafe extern "C" fn jit_ldp_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    size_and_user: u64,
    sign: u64,
    out_ptr: *mut [u64; 2],
) -> u64 {
    // SAFETY: `cpu`, `board`, and `out_ptr` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = size_and_user & 0xff;
        let u = (size_and_user >> 8) != 0;
        let bytes = 1u64 << size;
        if let Err(fault) = cpu.probe_read_range(board, va, (2 * bytes) as usize, u) {
            cpu.pending_fault = Some(fault);
            return STATUS_FAULT;
        }
        let first = match cpu.load(board, va, bytes as usize, u) {
            Ok(v) => v,
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                return STATUS_FAULT;
            }
        };
        let second = match cpu.load(board, va.wrapping_add(bytes), bytes as usize, u) {
            Ok(v) => v,
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                return STATUS_FAULT;
            }
        };
        let pair = if size == 2 && sign != 0 {
            [first as i32 as i64 as u64, second as i32 as i64 as u64]
        } else {
            [first as u64, second as u64]
        };
        out_ptr.write(pair);
        STATUS_OK
    }
}

/// Cold helper: slow guest integer `STP` (`size_and_user = size | (user << 8)`).
pub(super) unsafe extern "C" fn jit_stp_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    size_and_user: u64,
    v1: u64,
    v2: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = size_and_user & 0xff;
        let user = (size_and_user >> 8) != 0;
        let bytes = 1u64 << size;
        let mask = (1u128 << (8 * bytes)) - 1;
        let both = (v1 as u128 & mask) | ((v2 as u128) << (8 * bytes));
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        match cpu.store(board, va, (2 * bytes) as usize, both, user) {
            Ok(()) => {
                if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                    STATUS_SMC
                } else {
                    STATUS_OK
                }
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Helper for `CRC32*` / `CRC32C*` instructions (reuses SSE4.2 hardware path).
pub(super) extern "C" fn jit_crc(value: u64, data: u64, bytes: u64, castagnoli: u64) -> u64 {
    exec::crc(value as u32, data, bytes as u32, castagnoli != 0) as u64
}

/// Cold helper: slow vector load (`LDR b/h/s/d/q`) writing directly to `cpu.arch.v[rt]`.
pub(super) unsafe extern "C" fn jit_vload_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    bytes: u64,
    rt: u64,
    user: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        match cpu.load(board, va, bytes as usize, user != 0) {
            Ok(val) => {
                cpu.arch.v[rt as usize] = val;
                STATUS_OK
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Cold helper: slow vector store (`STR b/h/s/d/q`) reading directly from `cpu.arch.v[rt]`.
pub(super) unsafe extern "C" fn jit_vstore_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    bytes: u64,
    rt: u64,
    user: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let val = cpu.arch.v[rt as usize];
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        match cpu.store(board, va, bytes as usize, val, user != 0) {
            Ok(()) => {
                if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                    STATUS_SMC
                } else {
                    STATUS_OK
                }
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Cold helper: slow vector pair load (`LDP s/d/q`, `size_and_user = size | (user << 8)`).
pub(super) unsafe extern "C" fn jit_vldp_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    size_and_user: u64,
    rt: u64,
    rt2: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = size_and_user & 0xff;
        let u = (size_and_user >> 8) != 0;
        let bytes = 1u64 << size;
        if let Err(fault) = cpu.probe_read_range(board, va, (2 * bytes) as usize, u) {
            cpu.pending_fault = Some(fault);
            return STATUS_FAULT;
        }
        let first = match cpu.load(board, va, bytes as usize, u) {
            Ok(v) => v,
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                return STATUS_FAULT;
            }
        };
        let second = match cpu.load(board, va.wrapping_add(bytes), bytes as usize, u) {
            Ok(v) => v,
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                return STATUS_FAULT;
            }
        };
        cpu.arch.v[rt as usize] = first;
        cpu.arch.v[rt2 as usize] = second;
        STATUS_OK
    }
}

/// Cold helper: slow vector pair store (`STP s/d/q`, `size_and_user = size | (user << 8)`).
pub(super) unsafe extern "C" fn jit_vstp_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    size_and_user: u64,
    rt: u64,
    rt2: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = size_and_user & 0xff;
        let u = (size_and_user >> 8) != 0;
        let first = cpu.arch.v[rt as usize];
        let second = cpu.arch.v[rt2 as usize];
        let bytes = 1u64 << size;
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        let res = if size < 4 {
            let mask = (1u128 << (8 * bytes)) - 1;
            let both = (first & mask) | (second << (8 * bytes));
            cpu.store(board, va, (2 * bytes) as usize, both, u)
        } else {
            cpu.probe_write_range(board, va, 32, u)
                .and_then(|()| cpu.store(board, va, 16, first, u))
                .and_then(|()| cpu.store(board, va.wrapping_add(16), 16, second, u))
        };
        match res {
            Ok(()) => {
                if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                    STATUS_SMC
                } else {
                    STATUS_OK
                }
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Cold helper: applies pending cross-vCPU TLB/IC shootdowns and code-epoch
/// invalidations on a barrier.
pub(super) unsafe extern "C" fn jit_sync_tlb(cpu: *mut Cpu, board: *const Board) {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        (*cpu).sync_tlb(&*board);
        (*cpu).wait_pending_tlbi(&*board);
        (*cpu).sync_code_epoch();
    }
}

/// Cold helper for T1 `DSB`/`ISB`: drains pending shootdowns and code epochs,
/// returning `0` iff `tlb_epoch`, `code_epoch`, and `JitL1` are all unchanged
/// so T1 can continue inline without re-entering `JitL1`.
pub(super) unsafe extern "C" fn jit_sync_tlb_status(cpu: *mut Cpu, board: *const Board) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from T1 trampoline.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let before_tlb = cpu.tlb_epoch;
        let before_code = cpu.jit.code_epoch;
        let before_l1 = cpu.jit.l1.epoch();
        cpu.sync_tlb(board);
        cpu.wait_pending_tlbi(board);
        cpu.sync_code_epoch();
        u64::from(
            cpu.tlb_epoch != before_tlb
                || cpu.jit.code_epoch != before_code
                || cpu.jit.l1.epoch() != before_l1,
        )
    }
}

/// Helper: clears the per-vCPU exclusive reservation (`CLREX`).
pub(super) unsafe extern "C" fn jit_clrex(cpu: *mut Cpu) {
    // SAFETY: `cpu` is a valid pointer passed from JIT code.
    unsafe {
        (*cpu).exclusive = None;
    }
}

/// Helper: reads the guest architected counter (`CNTVCT_EL0`/`CNTPCT_EL0`).
pub(super) unsafe extern "C" fn jit_clock_now(board: *const Board) -> u64 {
    // SAFETY: `board` is a valid pointer passed from JIT code.
    unsafe { (*board).clock.now() }
}

/// Helper: EL1 `MSR TTBR0_EL1` (`which == 0`) or `MSR TTBR1_EL1` (`which == 1`).
pub(super) unsafe extern "C" fn jit_write_ttbr(
    cpu: *mut Cpu,
    board: *const Board,
    which: u64,
    value: u64,
) {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        (*cpu).write_ttbr(&*board, (which & 1) as usize, value);
    }
}

/// Cold helper: EL1 `DC CVAC`/`DC CVAU`/`DC CIVAC` (`is_ic == 0`) or
/// `IC IVAU` (`is_ic != 0`). Returns `STATUS_OK`, `STATUS_FAULT`, or
/// `STATUS_SMC` (when `IC IVAU` invalidated a code page or broadcast `CodeSync`).
pub(super) unsafe extern "C" fn jit_cache_maint_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    is_ic: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let pa = match cpu.cache_maint_pa(board, va, false) {
            Ok(pa) => pa,
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                return STATUS_FAULT;
            }
        };
        if is_ic != 0 {
            let invalidated = cpu.ram.invalidate_code_range(pa & !4095, 4096);
            let ep = cpu.ram.code_epoch();
            if invalidated || board.code_sync_needed(ep) {
                if let Some(pfn) = cpu.ram.pfn(pa) {
                    cpu.decode_cache.invalidate_pfn(pfn);
                }
                cpu.invalidate_fetch();
                cpu.shootdown_tlb(board, crate::board::TlbOp::CodeSync);
                board.mark_code_synced(ep);
                return STATUS_SMC;
            }
        }
        STATUS_OK
    }
}

/// Cold helper: slow `DC ZVA` (Write-TLB miss, code page SMC, or MMIO/abort).
pub(super) unsafe extern "C" fn jit_dc_zva_slow(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    user: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let aligned = va & !63;
        let u = user != 0;
        let map_abort = |fault: Fault| match fault {
            Fault::Abort { code, access, .. } => Fault::Abort {
                va,
                code,
                access,
                cache: false,
            },
            other => other,
        };
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        if let Err(fault) = cpu.zero_ram_block(board, aligned, 64, u).map_err(map_abort) {
            cpu.pending_fault = Some(fault);
            return STATUS_FAULT;
        }
        if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
            STATUS_SMC
        } else {
            STATUS_OK
        }
    }
}

const ALIGNMENT_FSC: u8 = 0x21;

/// Helper: `LDXR`/`LDAXR`/`LDXP`/`LDAXP`/`LDAR`.
/// `packed = size | (pair << 8) | (exclusive << 16)`.
pub(super) unsafe extern "C" fn jit_ldxr(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    packed: u64,
    out_ptr: *mut [u64; 2],
) -> u64 {
    // SAFETY: `cpu`, `board`, and `out_ptr` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = (packed & 0xff) as u8;
        let pair = ((packed >> 8) & 1) != 0;
        let exclusive = ((packed >> 16) & 1) != 0;
        let bytes = 1usize << (size + pair as u8);
        if !va.is_multiple_of(bytes as u64) {
            cpu.pending_fault = Some(Fault::Abort {
                va,
                code: ALIGNMENT_FSC,
                access: Access::Read,
                cache: false,
            });
            return STATUS_FAULT;
        }
        let user = cpu.arch.el == 0;
        let value = if exclusive {
            let (value, pa, epoch) = match cpu.atomic_load_exclusive(board, va, bytes, user) {
                Ok(v) => v,
                Err(fault) => {
                    cpu.pending_fault = Some(fault);
                    return STATUS_FAULT;
                }
            };
            cpu.exclusive = Some(Exclusive {
                va,
                pa,
                bytes: bytes as u8,
                value,
                epoch,
            });
            value
        } else {
            match cpu.atomic_load(board, va, bytes, user) {
                Ok((v, _)) => v,
                Err(fault) => {
                    cpu.pending_fault = Some(fault);
                    return STATUS_FAULT;
                }
            }
        };
        let res = if pair {
            let half = 8 << size;
            let low = (value & ((1u128 << half) - 1)) as u64;
            let high = (value >> half) as u64;
            [low, high]
        } else {
            [value as u64, 0]
        };
        out_ptr.write(res);
        STATUS_OK
    }
}

/// Helper: `STXR`/`STLXR`/`STXP`/`STLXP`/`STLR`.
/// `packed = size | (pair << 8) | (exclusive << 16)`.
/// Returns `STATUS_OK` (stored, `rs=0`), `STATUS_EXCL_FAIL` (failed, `rs=1`),
/// `STATUS_SMC` (stored + invalidated code/MMIO, `rs=0`), or `STATUS_FAULT`.
pub(super) unsafe extern "C" fn jit_stxr(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    packed: u64,
    v1: u64,
    v2: u64,
) -> u64 {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = (packed & 0xff) as u8;
        let pair = ((packed >> 8) & 1) != 0;
        let exclusive = ((packed >> 16) & 1) != 0;
        let bytes = 1usize << (size + pair as u8);
        let mon = if exclusive {
            match cpu.exclusive.take() {
                Some(m) if m.va == va && m.bytes == bytes as u8 => Some(m),
                _ => return STATUS_EXCL_FAIL,
            }
        } else {
            None
        };
        if !va.is_multiple_of(bytes as u64) {
            cpu.pending_fault = Some(Fault::Abort {
                va,
                code: ALIGNMENT_FSC,
                access: Access::Write,
                cache: false,
            });
            return STATUS_FAULT;
        }
        let half = 8 << size;
        let value = if pair {
            (v1 as u128 & ((1u128 << half) - 1)) | ((v2 as u128) << half)
        } else {
            v1 as u128
        };
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        if let Some(mon) = mon {
            match cpu.store_exclusive(board, mon, value) {
                Ok(true) => {
                    if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                        STATUS_SMC
                    } else {
                        STATUS_OK
                    }
                }
                Ok(false) => STATUS_EXCL_FAIL,
                Err(fault) => {
                    cpu.pending_fault = Some(fault);
                    STATUS_FAULT
                }
            }
        } else {
            let user = cpu.arch.el == 0;
            match cpu.atomic_store_release(board, va, bytes, value, user) {
                Ok(()) => {
                    if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                        STATUS_SMC
                    } else {
                        STATUS_OK
                    }
                }
                Err(fault) => {
                    cpu.pending_fault = Some(fault);
                    STATUS_FAULT
                }
            }
        }
    }
}

/// Helper: ARMv8.1 LSE `CAS`/`CASP`.
/// `packed = size | (pair << 8)`.
/// Reads expected from `*exp_io`, new from `*new_in`, writes old back to `*exp_io`.
pub(super) unsafe extern "C" fn jit_cas(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    packed: u64,
    exp_io: *mut [u64; 2],
    new_in: *const [u64; 2],
) -> u64 {
    // SAFETY: `cpu`, `board`, `exp_io`, `new_in` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = (packed & 0xff) as u8;
        let pair = ((packed >> 8) & 1) != 0;
        let bytes = 1usize << (size + pair as u8);
        if !va.is_multiple_of(bytes as u64) {
            cpu.pending_fault = Some(Fault::Abort {
                va,
                code: ALIGNMENT_FSC,
                access: Access::Write,
                cache: false,
            });
            return STATUS_FAULT;
        }
        let exp_arr = exp_io.read();
        let new_arr = new_in.read();
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        if pair {
            let half = 8 << size;
            let mask = (1u128 << half) - 1;
            let expected = (exp_arr[0] as u128 & mask) | ((exp_arr[1] as u128 & mask) << half);
            let new = (new_arr[0] as u128 & mask) | ((new_arr[1] as u128 & mask) << half);
            match cpu.atomic_cas(board, va, bytes, None, expected, new) {
                Ok((_, old)) => {
                    exp_io.write([(old & mask) as u64, (old >> half) as u64]);
                    if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                        STATUS_SMC
                    } else {
                        STATUS_OK
                    }
                }
                Err(fault) => {
                    cpu.pending_fault = Some(fault);
                    STATUS_FAULT
                }
            }
        } else {
            let mask = if bytes == 8 {
                u64::MAX as u128
            } else {
                (1u128 << (8 * bytes)) - 1
            };
            let expected = exp_arr[0] as u128 & mask;
            let new = new_arr[0] as u128 & mask;
            match cpu.atomic_cas(board, va, bytes, None, expected, new) {
                Ok((_, old)) => {
                    exp_io.write([old as u64, 0]);
                    if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                        STATUS_SMC
                    } else {
                        STATUS_OK
                    }
                }
                Err(fault) => {
                    cpu.pending_fault = Some(fault);
                    STATUS_FAULT
                }
            }
        }
    }
}

/// Helper: ARMv8.1 LSE `LD<op>`/`ST<op>`/`SWP`.
/// `packed = size | ((op as u64) << 8)`.
pub(super) unsafe extern "C" fn jit_atomic_rmw(
    cpu: *mut Cpu,
    board: *const Board,
    va: u64,
    packed: u64,
    operand: u64,
    out_ptr: *mut u64,
) -> u64 {
    // SAFETY: `cpu`, `board`, `out_ptr` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let size = (packed & 0xff) as u8;
        let op = match (packed >> 8) & 0xff {
            0 => AtomicOp::Add,
            1 => AtomicOp::Clr,
            2 => AtomicOp::Eor,
            3 => AtomicOp::Set,
            4 => AtomicOp::Smax,
            5 => AtomicOp::Smin,
            6 => AtomicOp::Umax,
            7 => AtomicOp::Umin,
            _ => AtomicOp::Swp,
        };
        let bytes = 1usize << size;
        if !va.is_multiple_of(bytes as u64) {
            cpu.pending_fault = Some(Fault::Abort {
                va,
                code: ALIGNMENT_FSC,
                access: Access::Write,
                cache: false,
            });
            return STATUS_FAULT;
        }
        let before_code = cpu.ram.code_epoch();
        let before_l1 = cpu.jit.l1.epoch();
        match cpu.atomic_rmw(board, va, bytes, op, operand) {
            Ok(old) => {
                out_ptr.write(old);
                if cpu.ram.code_epoch() != before_code || cpu.jit.l1.epoch() != before_l1 {
                    STATUS_SMC
                } else {
                    STATUS_OK
                }
            }
            Err(fault) => {
                cpu.pending_fault = Some(fault);
                STATUS_FAULT
            }
        }
    }
}

/// Cold FP helper: scalar `FSQRT` fallback on NaN/negative/subnormal/non-default FPCR/unflagged FPSR.
#[cold]
pub(super) unsafe extern "C" fn jit_fp_sqrt_slow(cpu: *mut Cpu, double: u64, a: u64) -> u64 {
    // SAFETY: `cpu` is a valid vCPU pointer passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let mut fpsr = cpu.fpsr;
        let res = fp::unary(FpUnary::Sqrt, a, double != 0, cpu.fpcr, &mut fpsr);
        cpu.fpsr = fpsr;
        res
    }
}

/// Cold FP helper: scalar `FADD`/`FSUB`/`FMUL`/`FNMUL`/`FDIV` fallback.
/// `packed = op_code | (double << 8)` where `op_code`: 0=Add, 1=Sub, 2=Mul, 3=NegMul, 4=Div.
#[cold]
pub(super) unsafe extern "C" fn jit_fp_binary_slow(
    cpu: *mut Cpu,
    packed: u64,
    a: u64,
    b: u64,
) -> u64 {
    // SAFETY: `cpu` is a valid vCPU pointer passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let op = match packed & 0xff {
            0 => FpBinary::Add,
            1 => FpBinary::Sub,
            2 => FpBinary::Mul,
            3 => FpBinary::NegMul,
            _ => FpBinary::Div,
        };
        let double = (packed >> 8) != 0;
        let mut fpsr = cpu.fpsr;
        let res = fp::binary(op, a, b, double, cpu.fpcr, &mut fpsr);
        cpu.fpsr = fpsr;
        res
    }
}

/// Cold FP helper: scalar `FMADD`/`FMSUB`/`FNMADD`/`FNMSUB` fallback.
/// `packed = double | (neg_product << 1) | (neg_addend << 2)`.
#[cold]
pub(super) unsafe extern "C" fn jit_fp_fma_slow(
    cpu: *mut Cpu,
    packed: u64,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    // SAFETY: `cpu` is a valid vCPU pointer passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let double = (packed & 1) != 0;
        let neg_product = (packed & 2) != 0;
        let neg_addend = (packed & 4) != 0;
        let sign = if double { 1u64 << 63 } else { 1u64 << 31 };
        let n = a ^ if neg_product { sign } else { 0 };
        let addend = c ^ if neg_addend { sign } else { 0 };
        let mut fpsr = cpu.fpsr;
        let res = fp::mul_add(addend, n, b, double, cpu.fpcr, &mut fpsr);
        cpu.fpsr = fpsr;
        res
    }
}

/// Cold FP helper: scalar `FCMP`/`FCMPE` fallback on NaN or non-default FPCR.
/// `packed = double | (signaling << 1)`. Returns `nzcv as u64`.
#[cold]
pub(super) unsafe extern "C" fn jit_fp_cmp_slow(cpu: *mut Cpu, packed: u64, a: u64, b: u64) -> u64 {
    // SAFETY: `cpu` is a valid vCPU pointer passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let double = (packed & 1) != 0;
        let signaling = (packed & 2) != 0;
        let mut fpsr = cpu.fpsr;
        let nzcv = fp::compare(a, b, double, signaling, cpu.fpcr, &mut fpsr);
        cpu.fpsr = fpsr;
        nzcv as u64
    }
}

/// Cold FP helper: scalar `FCVT`, `SCVTF`/`UCVTF` (fbits=0), and `FCVTZS`/`FCVTZU` (fbits=0).
/// `packed = kind | (arg1 << 8) | (arg2 << 16) | (arg3 << 24)`:
/// - kind=0 (`FpConvert`): arg1=from, arg2=to
/// - kind=1 (`IntToFp`): arg1=wide, arg2=double, arg3=signed
/// - kind=2 (`FpToInt` Round::Zero): arg1=wide, arg2=double, arg3=signed
#[cold]
pub(super) unsafe extern "C" fn jit_fp_cvt_slow(cpu: *mut Cpu, packed: u64, val: u64) -> u64 {
    // SAFETY: `cpu` is a valid vCPU pointer passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let kind = packed & 0xff;
        let arg1 = ((packed >> 8) & 0xff) as u8;
        let arg2 = ((packed >> 16) & 0xff) as u8;
        let arg3 = ((packed >> 24) & 0xff) as u8;
        let mut fpsr = cpu.fpsr;
        let res = match kind {
            0 => fp::convert(val, arg1, arg2, cpu.fpcr, &mut fpsr),
            1 => {
                let bits = if arg1 != 0 { 64 } else { 32 };
                fp::from_fixed(val, bits, arg3 != 0, 0, arg2 != 0, cpu.fpcr, &mut fpsr)
            }
            _ => {
                let bits = if arg1 != 0 { 64 } else { 32 };
                fp::to_fixed(
                    val,
                    fp::FixedSpec {
                        double: arg2 != 0,
                        signed: arg3 != 0,
                        round: Some(Round::Zero),
                        fbits: 0,
                        width: bits,
                    },
                    cpu.fpcr,
                    &mut fpsr,
                )
            }
        };
        cpu.fpsr = fpsr;
        res
    }
}

/// Cold FP helper: vector AdvSIMD FP fallback calling `simd::execute` on edge cases.
/// Caller guarantees `word` is a valid non-memory AdvSIMD FP op with FP enabled,
/// and all input/dest vector registers have been flushed to `cpu.v`.
#[cold]
pub(super) unsafe extern "C" fn jit_simd_fp_slow(cpu: *mut Cpu, board: *const Board, word: u64) {
    // SAFETY: `cpu` and `board` are valid pointers passed from JIT code.
    unsafe {
        let cpu = &mut *cpu;
        let board = &*board;
        let _ = simd::execute(cpu, board, word as u32);
    }
}

/// Cold helper: materializes deferred cross-block lazy `NZCV` flags into
/// `cpu.arch.nzcv` when a fault/yield/SMC exits a loop header before its
/// flag-setting instruction executes.
pub(super) unsafe extern "C" fn jit_lazy_nzcv(cpu: *mut Cpu, tag: u64, a: u64, b: u64) {
    let nzcv = match tag {
        1 => {
            let r = a as u32;
            (((r >> 31) as u8) << 3) | (u8::from(r == 0) << 2)
        }
        2 => (((a >> 63) as u8) << 3) | (u8::from(a == 0) << 2),
        3 => {
            let (x, y) = (a as u32, b as u32);
            let r = x.wrapping_sub(y);
            (((r >> 31) as u8) << 3)
                | (u8::from(r == 0) << 2)
                | (u8::from(x >= y) << 1)
                | ((((x ^ y) & (x ^ r)) >> 31) as u8)
        }
        4 => {
            let r = a.wrapping_sub(b);
            (((r >> 63) as u8) << 3)
                | (u8::from(r == 0) << 2)
                | (u8::from(a >= b) << 1)
                | ((((a ^ b) & (a ^ r)) >> 63) as u8)
        }
        5 => {
            let (x, y) = (a as u32, b as u32);
            let r = x.wrapping_add(y);
            (((r >> 31) as u8) << 3)
                | (u8::from(r == 0) << 2)
                | (u8::from(r < x) << 1)
                | ((((x ^ r) & (y ^ r)) >> 31) as u8)
        }
        _ => {
            let r = a.wrapping_add(b);
            (((r >> 63) as u8) << 3)
                | (u8::from(r == 0) << 2)
                | (u8::from(r < a) << 1)
                | ((((a ^ r) & (b ^ r)) >> 63) as u8)
        }
    };
    // SAFETY: `cpu` is a valid pointer passed from JIT code.
    unsafe {
        (*cpu).arch.nzcv = nzcv;
    }
}

/// Process-wide `CallConv::PreserveAll` cold-helper trampoline table.
///
/// Each cold Rust helper (all taking `cpu: *mut Cpu` in `rdi` and `<= 6` args)
/// gets a 17-byte stub inside one permanent 4 KiB W^X page that saves all
/// volatile GPRs and `xmm0..xmm15`, invokes the C-ABI helper, writes returning
/// helpers' `rax` to `[cpu + OFF_HELPER_RET]`, and restores every register.
/// Calling these stubs with `CallConv::PreserveAll` (`NO_CLOBBERS`) lets
/// Cranelift keep all 14 GPRs and 16 XMMs live across cold TLB/FP miss paths.
const PRESERVE_ALL_COUNT: usize = 25;

struct PreserveAllTable {
    _arena: WxArena,
    entries: [(usize, usize); PRESERVE_ALL_COUNT],
}

static PRESERVE_ALL_TRAMPS: OnceLock<PreserveAllTable> = OnceLock::new();

fn preserve_all_table() -> &'static PreserveAllTable {
    PRESERVE_ALL_TRAMPS.get_or_init(|| {
        use x64_asm::{Asm, Reg};
        let helpers: [(usize, bool); PRESERVE_ALL_COUNT] = [
            (jit_load_slow as *const () as usize, true),
            (jit_store_slow as *const () as usize, true),
            (jit_ldp_slow as *const () as usize, true),
            (jit_stp_slow as *const () as usize, true),
            (jit_vload_slow as *const () as usize, true),
            (jit_vstore_slow as *const () as usize, true),
            (jit_vldp_slow as *const () as usize, true),
            (jit_vstp_slow as *const () as usize, true),
            (jit_dc_zva_slow as *const () as usize, true),
            (jit_cache_maint_slow as *const () as usize, true),
            (jit_patch_rsb_slot as *const () as usize, true),
            (jit_ldxr as *const () as usize, true),
            (jit_stxr as *const () as usize, true),
            (jit_cas as *const () as usize, true),
            (jit_atomic_rmw as *const () as usize, true),
            (jit_fp_sqrt_slow as *const () as usize, true),
            (jit_fp_binary_slow as *const () as usize, true),
            (jit_fp_fma_slow as *const () as usize, true),
            (jit_fp_cmp_slow as *const () as usize, true),
            (jit_fp_cvt_slow as *const () as usize, true),
            (jit_sync_tlb as *const () as usize, false),
            (jit_clrex as *const () as usize, false),
            (jit_simd_fp_slow as *const () as usize, false),
            (jit_lazy_nzcv as *const () as usize, false),
            (jit_write_ttbr as *const () as usize, false),
        ];

        let mut a = Asm::with_capacity(1024);
        let ret_body = a.label();
        let void_body = a.label();
        let restore_tail = a.label();

        // Save all volatile GPRs (8 pushes after stub's `push r11` -> 16B aligned)
        // and all 16 XMM registers (`sub rsp, 256` -> 16B aligned).
        let emit_save = |a: &mut Asm| {
            a.push(Reg::Rax);
            a.push(Reg::Rdi);
            a.push(Reg::Rsi);
            a.push(Reg::Rdx);
            a.push(Reg::Rcx);
            a.push(Reg::R8);
            a.push(Reg::R9);
            a.push(Reg::R10);
            a.sub_ri(true, Reg::Rsp, 256);
            for xmm in 0..16u8 {
                a.movdqu_mr(Reg::Rsp, (xmm as i32) * 16, xmm);
            }
        };

        // Returning body: call helper, store `rax` into `[saved_rdi + OFF_HELPER_RET]`.
        a.bind(ret_body);
        emit_save(&mut a);
        a.call_reg(Reg::R11);
        // Saved `rdi` (`cpu_ptr`) sits at `[rsp + 256 + 6 * 8]` = `[rsp + 304]`.
        a.mov_rm(true, Reg::Rcx, Reg::Rsp, 304);
        a.mov_mr(true, Reg::Rcx, lift::OFF_HELPER_RET, Reg::Rax);

        a.bind(restore_tail);
        for xmm in 0..16u8 {
            a.movdqu_rm(xmm, Reg::Rsp, (xmm as i32) * 16);
        }
        a.add_ri(true, Reg::Rsp, 256);
        a.pop(Reg::R10);
        a.pop(Reg::R9);
        a.pop(Reg::R8);
        a.pop(Reg::Rcx);
        a.pop(Reg::Rdx);
        a.pop(Reg::Rsi);
        a.pop(Reg::Rdi);
        a.pop(Reg::Rax);
        a.pop(Reg::R11);
        a.ret();

        // Void body: call helper and restore everything without touching `helper_ret`.
        a.bind(void_body);
        emit_save(&mut a);
        a.call_reg(Reg::R11);
        a.jmp(restore_tail);

        let mut stub_offs = [0usize; PRESERVE_ALL_COUNT];
        for (i, &(helper_ptr, has_ret)) in helpers.iter().enumerate() {
            stub_offs[i] = a.pos();
            a.push(Reg::R11);
            a.mov_ri64(Reg::R11, helper_ptr as u64);
            a.jmp(if has_ret { ret_body } else { void_body });
        }

        let code = a.finish();
        assert!(code.len() <= 4096);
        let arena = WxArena::new(4096).expect("allocate PreserveAll trampoline page");
        // SAFETY: `code.len() <= 4096` fits in `arena.rw`.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), arena.rw.as_ptr(), code.len());
        }
        std::sync::atomic::fence(Ordering::Release);
        let rx_base = arena.rx.as_ptr() as usize;
        let mut entries = [(0usize, 0usize); PRESERVE_ALL_COUNT];
        for (i, &(helper_ptr, _)) in helpers.iter().enumerate() {
            entries[i] = (helper_ptr, rx_base + stub_offs[i]);
        }
        PreserveAllTable {
            _arena: arena,
            entries,
        }
    })
}

/// Returns the `CallConv::PreserveAll` trampoline address for `helper_ptr`, if wrapped.
#[inline]
pub(super) fn preserve_all_stub(helper_ptr: usize) -> Option<usize> {
    preserve_all_table()
        .entries
        .iter()
        .find_map(|&(h, s)| (h == helper_ptr).then_some(s))
}
