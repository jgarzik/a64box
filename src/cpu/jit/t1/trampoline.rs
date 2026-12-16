//! Permanent 4 KiB shared T1/T2 trampoline page emitted once per `JitCache`.
//!
//! Placing all frame entry, epilogue/L1/RSB dispatch, direct-link patching,
//! slow-memory, and LSE atomic trampolines inside `[0..TRAMP_BYTES)` of
//! `WxArena` lets every T1 block in both ping-pong halves invoke them via
//! compact 5-byte PC-relative `call rel32` / `jmp rel32` instructions.

use super::{COUNTDOWN_REG, CPU_REG, ENTRY_PC_REG, FRAME_BYTES, SP_REG, USER_TLB_REG};
use crate::cpu::jit::common::{
    OFF_BOARD_PTR, OFF_COUNTDOWN, OFF_L1_EPOCH, OFF_L1_PTR, OFF_L1_RX_BASE, OFF_PC, OFF_RSB,
    OFF_RSB_TOP, OFF_SP, OFF_TLB_MASKS,
};
use crate::cpu::jit::x64_asm::{Asm, Cc, Label, Reg};
use crate::cpu::jit::{
    L1_SLOTS, RSB_SLOTS, jit_atomic_rmw, jit_cache_maint_slow, jit_cas, jit_clock_now,
    jit_ldp_slow, jit_ldxr, jit_link_direct, jit_link_direct_t1, jit_load_slow, jit_patch_rsb_slot,
    jit_promote_t1, jit_store_slow, jit_stp_slow, jit_stxr, jit_sync_tlb_status, jit_write_ttbr,
};

// Shared stack frame inside slow-memory trampolines (entry rsp % 16 == 8):
// push r8..r11 (32B) + sub rsp, 40 -> 8 + 32 + 40 = 80 (0 mod 16).
// [rsp+0]=arg7, [rsp+8..24]=out_slot, [rsp+24]=saved_va.
const TRAMP_FRAME: i32 = 40;
const T_OUT: i32 = 8;
const T_VA: i32 = 24;

/// Shared permanent T1 trampoline entry addresses (allocated once per `JitCache`).
#[derive(Clone, Copy, Default)]
pub struct T1Trampolines {
    /// Non-zero when the trampoline page resides at offset `0..4096` of `WxArena`,
    /// enabling 5-byte PC-relative `call rel32` / `jmp rel32` from all T1 blocks.
    pub arena_rx_base: usize,
    pub enter_t1: usize,
    pub epilogue: usize,
    pub epilogue_ret: usize,
    pub promote: usize,
    pub link_direct: usize,
    pub link_direct_t1: usize,
    pub rsb_patch: usize,
    pub load_miss: usize,
    pub store_miss: usize,
    pub ldp_miss: usize,
    pub stp_miss: usize,
    pub cache_maint: usize,
    pub write_ttbr: usize,
    pub clock_now: usize,
    pub sync_tlb: usize,
    pub ldar_miss: usize,
    pub stlr_miss: usize,
    pub lse_cas_miss: usize,
    pub lse_rmw_miss: usize,
}

/// Offsets inside the permanent 4 KiB T1 trampoline buffer.
pub struct T1TrampOffsets {
    pub enter_t1_off: usize,
    pub ret_off: usize,
    pub promote_off: usize,
    pub link_direct_off: usize,
    pub link_direct_t1_off: usize,
    pub rsb_patch_off: usize,
    pub load_miss_off: usize,
    pub store_miss_off: usize,
    pub ldp_miss_off: usize,
    pub stp_miss_off: usize,
    pub cache_maint_off: usize,
    pub write_ttbr_off: usize,
    pub clock_now_off: usize,
    pub sync_tlb_off: usize,
    pub ldar_miss_off: usize,
    pub stlr_miss_off: usize,
    pub lse_cas_miss_off: usize,
    pub lse_rmw_miss_off: usize,
}

impl T1Trampolines {
    /// Materializes permanent RX trampoline addresses from `tramp_base` and
    /// offsets emitted by [`build_shared_trampolines`].
    pub(in crate::cpu::jit) fn from_offsets(tramp_base: usize, offs: T1TrampOffsets) -> Self {
        Self {
            arena_rx_base: tramp_base,
            enter_t1: tramp_base + offs.enter_t1_off,
            epilogue: tramp_base,
            epilogue_ret: tramp_base + offs.ret_off,
            promote: tramp_base + offs.promote_off,
            link_direct: tramp_base + offs.link_direct_off,
            link_direct_t1: tramp_base + offs.link_direct_t1_off,
            rsb_patch: tramp_base + offs.rsb_patch_off,
            load_miss: tramp_base + offs.load_miss_off,
            store_miss: tramp_base + offs.store_miss_off,
            ldp_miss: tramp_base + offs.ldp_miss_off,
            stp_miss: tramp_base + offs.stp_miss_off,
            cache_maint: tramp_base + offs.cache_maint_off,
            write_ttbr: tramp_base + offs.write_ttbr_off,
            clock_now: tramp_base + offs.clock_now_off,
            sync_tlb: tramp_base + offs.sync_tlb_off,
            ldar_miss: tramp_base + offs.ldar_miss_off,
            stlr_miss: tramp_base + offs.stlr_miss_off,
            lse_cas_miss: tramp_base + offs.lse_cas_miss_off,
            lse_rmw_miss: tramp_base + offs.lse_rmw_miss_off,
        }
    }
}

/// Generates all shared permanent T1/T2 trampolines into one compact buffer (<1.5 KiB).
pub fn build_shared_trampolines() -> (Vec<u8>, T1TrampOffsets) {
    let mut a = Asm::with_capacity(1280);
    let (enter_t1_lbl, enter_t1_off, ret_off) = emit_frame_and_dispatch_trampolines(&mut a);
    let (promote_off, link_direct_off, link_direct_t1_off, rsb_patch_off) =
        emit_link_and_patch_trampolines(&mut a, enter_t1_lbl);
    let (load_miss_off, store_miss_off, ldp_miss_off, stp_miss_off) =
        emit_mem_miss_trampolines(&mut a);
    let (
        cache_maint_off,
        write_ttbr_off,
        clock_now_off,
        sync_tlb_off,
        ldar_miss_off,
        stlr_miss_off,
        lse_cas_miss_off,
        lse_rmw_miss_off,
    ) = emit_sys_and_atomic_trampolines(&mut a);

    let offsets = T1TrampOffsets {
        enter_t1_off,
        ret_off,
        promote_off,
        link_direct_off,
        link_direct_t1_off,
        rsb_patch_off,
        load_miss_off,
        store_miss_off,
        ldp_miss_off,
        stp_miss_off,
        cache_maint_off,
        write_ttbr_off,
        clock_now_off,
        sync_tlb_off,
        ldar_miss_off,
        stlr_miss_off,
        lse_cas_miss_off,
        lse_rmw_miss_off,
    };
    (a.into_bytes(), offsets)
}

/// Emits `epilogue` (offset 0), `enter_t1`, and `epilogue_ret` (RSB + L1 tail-chaining).
fn emit_frame_and_dispatch_trampolines(a: &mut Asm) -> (Label, usize, usize) {
    let l1_probe_lbl = a.label();
    let ret_lbl = a.label();
    let tail_chain_lbl = a.label();
    let chain_t2_lbl = a.label();

    // 1. `epilogue` (offset 0): zero-prologue T1 persistent-frame exit / chain.
    //    In: rax = next_pc, rcx = extra_retired, rdx = exit_code, rsi = flags.
    a.sub_rr(false, COUNTDOWN_REG, Reg::Rcx);

    a.test_rr(true, Reg::Rdx, Reg::Rdx);
    a.jcc(Cc::Ne, ret_lbl);
    a.test_rr(false, COUNTDOWN_REG, COUNTDOWN_REG);
    a.jcc(Cc::Le, ret_lbl);

    a.bind(l1_probe_lbl);
    a.mov_rr(true, Reg::Rcx, Reg::Rax);
    a.shr_ri(true, Reg::Rcx, 16);
    a.xor_rr(true, Reg::Rcx, Reg::Rax);
    a.shl_ri(true, Reg::Rcx, 2);
    a.and_ri(false, Reg::Rcx, ((L1_SLOTS - 1) << 4) as i32);
    a.add_rm(true, Reg::Rcx, CPU_REG, OFF_L1_PTR);
    a.cmp_rm(true, Reg::Rax, Reg::Rcx, 0);
    a.jcc(Cc::Ne, ret_lbl);
    a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_L1_EPOCH);
    a.or_rr(false, Reg::Rdi, Reg::Rsi);
    a.cmp_rm(false, Reg::Rdi, Reg::Rcx, 8);
    a.jcc(Cc::Ne, ret_lbl);

    a.mov_rm(false, Reg::Rdi, Reg::Rcx, 12);
    a.bind(tail_chain_lbl);
    a.test_rr(false, Reg::Rdi, Reg::Rdi);
    a.jcc(Cc::S, chain_t2_lbl);
    // Fast path (T1 -> T1): stay inside the persistent frame with zero push/pop!
    a.mov_rr(true, ENTRY_PC_REG, Reg::Rax);
    a.add_rm(true, Reg::Rdi, CPU_REG, OFF_L1_RX_BASE);
    a.jmp_reg(Reg::Rdi);

    // Bridge (T1 -> T2 Cranelift): commit PC/countdown/SP, tear down T1 frame, tail-jump.
    a.bind(chain_t2_lbl);
    a.and_ri(false, Reg::Rdi, 0x7fff_ffff);
    a.add_rm(true, Reg::Rdi, CPU_REG, OFF_L1_RX_BASE);
    a.mov_mr(true, CPU_REG, OFF_PC, Reg::Rax);
    a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
    a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
    a.mov_rr(true, Reg::Rdx, Reg::Rdi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    emit_teardown(a);
    a.jmp_reg(Reg::Rdx);

    a.bind(ret_lbl);
    a.mov_mr(true, CPU_REG, OFF_PC, Reg::Rax);
    a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
    a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
    a.mov_rr(true, Reg::Rax, Reg::Rdx);
    emit_teardown(a);
    a.ret();

    // 1a. `enter_t1`: single-entry persistent T1 frame (`extern "C" fn(cpu, board, entry) -> u64`).
    //     Saves callee-saved regs ONCE per slice and pins CPU/PC/COUNTDOWN/USER_TLB_MASK/SP.
    let enter_t1_lbl = a.label();
    a.bind(enter_t1_lbl);
    let enter_t1_off = a.pos();
    a.push(Reg::Rbp);
    a.push(Reg::Rbx);
    a.push(Reg::R12);
    a.push(Reg::R13);
    a.push(Reg::R14);
    a.push(Reg::R15);
    a.sub_ri(true, Reg::Rsp, FRAME_BYTES);
    a.mov_rr(true, CPU_REG, Reg::Rdi);
    a.mov_mr(true, CPU_REG, OFF_BOARD_PTR, Reg::Rsi);
    a.mov_rm(true, ENTRY_PC_REG, CPU_REG, OFF_PC);
    a.mov_rm(false, COUNTDOWN_REG, CPU_REG, OFF_COUNTDOWN);
    a.mov_rm(true, USER_TLB_REG, CPU_REG, OFF_TLB_MASKS);
    a.mov_rm(true, SP_REG, CPU_REG, OFF_SP);
    a.jmp_reg(Reg::Rdx);

    // 1b. `epilogue_ret`: Software RSB pop for `RET`, falling straight into `l1_probe_lbl` on miss.
    //     In: rax = next_pc, rcx = extra_retired, rdx = 0 (EXIT_CONTINUE), rsi = flags.
    let ret_off = a.pos();
    a.sub_rr(false, COUNTDOWN_REG, Reg::Rcx);
    a.jcc(Cc::Le, ret_lbl);

    // Pop `cpu.jit.rsb[(rsb_top - 1) & (RSB_SLOTS - 1)]`.
    a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_RSB_TOP);
    a.sub_ri(false, Reg::Rdi, 1);
    a.and_ri(false, Reg::Rdi, (RSB_SLOTS - 1) as i32);
    a.mov_mr(false, CPU_REG, OFF_RSB_TOP, Reg::Rdi);
    a.shl_ri(false, Reg::Rdi, 4);
    a.lea_sib(Reg::Rcx, CPU_REG, Reg::Rdi, 1, OFF_RSB);
    a.cmp_rm(true, Reg::Rax, Reg::Rcx, 0);
    a.jcc(Cc::Ne, l1_probe_lbl);
    a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_L1_EPOCH);
    a.or_rr(false, Reg::Rdi, Reg::Rsi);
    a.cmp_rm(false, Reg::Rdi, Reg::Rcx, 8);
    a.jcc(Cc::Ne, l1_probe_lbl);
    a.mov_rm(false, Reg::Rdi, Reg::Rcx, 12);
    a.jmp(tail_chain_lbl);

    (enter_t1_lbl, enter_t1_off, ret_off)
}

/// Emits `promote`, `link_direct`, `link_direct_t1`, and `rsb_patch` trampolines.
fn emit_link_and_patch_trampolines(
    a: &mut Asm,
    enter_t1_lbl: Label,
) -> (usize, usize, usize, usize) {
    // 2. `promote`: called at promotable T1 block entry (`r8..r11, r13` empty), `rcx = flags`.
    //    Stack entry rsp % 16 == 8 -> `sub rsp, 8` aligns to 16 for C call.
    let promote_off = a.pos();
    a.sub_ri(true, Reg::Rsp, 8);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_rr(true, Reg::Rdx, ENTRY_PC_REG);
    // rcx already holds flags
    a.mov_ri64(Reg::Rax, jit_promote_t1 as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.add_ri(true, Reg::Rsp, 8);
    a.ret();

    // 2b. `link_direct`: T2 unpatched intra-page exit stubs (SysV frame already torn down).
    //     In: rdi = cpu, rsi = board, rdx = patch_rx_addr, rcx = meta, rsp % 16 == 8.
    let link_direct_off = a.pos();
    let link_ret_lbl = a.label();
    let link_t1_lbl = a.label();
    a.sub_ri(true, Reg::Rsp, 24);
    a.mov_mr(true, Reg::Rsp, 0, Reg::Rdi);
    a.mov_mr(true, Reg::Rsp, 8, Reg::Rsi);
    a.mov_ri64(Reg::Rax, jit_link_direct as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rdi, Reg::Rsp, 0);
    a.mov_rm(true, Reg::Rsi, Reg::Rsp, 8);
    a.add_ri(true, Reg::Rsp, 24);
    a.test_rr(true, Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, link_ret_lbl);
    a.test_ri(false, Reg::Rax, 1);
    a.jcc(Cc::Ne, link_t1_lbl);
    a.jmp_reg(Reg::Rax);
    // Bridge (T2 -> T1 zero-prologue): tail-jump into `enter_t1(cpu=rdi, board=rsi, entry=rdx)`.
    a.bind(link_t1_lbl);
    a.sub_ri(true, Reg::Rax, 1);
    a.mov_rr(true, Reg::Rdx, Reg::Rax);
    a.jmp(enter_t1_lbl);
    a.bind(link_ret_lbl);
    a.ret();

    // 2b'. `link_direct_t1`: T1 unpatched intra-page exit stubs (persistent T1 frame active).
    //      In: r14 = target_va, rdx = patch_rx_addr, rcx = meta, rsp % 16 == 0.
    let link_direct_t1_off = a.pos();
    let link_t1_miss_lbl = a.label();
    let link_t1_t2_lbl = a.label();
    a.mov_mr(true, CPU_REG, OFF_PC, ENTRY_PC_REG);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_link_direct_t1 as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.test_rr(true, Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, link_t1_miss_lbl);
    a.test_ri(false, Reg::Rax, 1);
    a.jcc(Cc::Ne, link_t1_t2_lbl);
    // Target is T1 zero-prologue: jump straight in, preserving persistent frame and `r14`.
    a.jmp_reg(Reg::Rax);
    a.bind(link_t1_t2_lbl);
    a.sub_ri(true, Reg::Rax, 1);
    a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
    a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
    a.mov_rr(true, Reg::Rdx, Reg::Rax);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    emit_teardown(a);
    a.jmp_reg(Reg::Rdx);
    a.bind(link_t1_miss_lbl);
    a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
    a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
    a.xor_rr(false, Reg::Rax, Reg::Rax);
    emit_teardown(a);
    a.ret();

    // 2c. `rsb_patch`: called from T1 `BL`/`BLR` cold path (cache already flushed).
    //     In: rdx = ret_va, rcx = slot_rx_addr, r8 = meta, rsp % 16 == 8.
    //     Out: rax = rx_off (or u32::MAX), preserves rdx (ret_va).
    let rsb_patch_off = a.pos();
    a.sub_ri(true, Reg::Rsp, 24);
    a.mov_mr(true, Reg::Rsp, 0, Reg::Rdx);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_patch_rsb_slot as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, 0);
    a.add_ri(true, Reg::Rsp, 24);
    a.ret();

    (
        promote_off,
        link_direct_off,
        link_direct_t1_off,
        rsb_patch_off,
    )
}

/// Emits `load_miss`, `store_miss`, `ldp_miss`, and `stp_miss` trampolines.
fn emit_mem_miss_trampolines(a: &mut Asm) -> (usize, usize, usize, usize) {
    // 3. `load_miss`: in `rdx=va, rcx=bytes, rsi=user` -> out `rax=status, rcx=val, rdx=va`.
    let load_miss_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.mov_rr(true, Reg::R8, Reg::Rsi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.lea(Reg::R9, Reg::Rsp, T_OUT);
    a.mov_ri64(Reg::Rax, jit_load_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, T_OUT);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    // 4. `store_miss`: in `rdx=va, rax=val, rcx=bytes, rsi=user` -> out `rax=status, rdx=va`.
    let store_miss_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.mov_rr(true, Reg::R9, Reg::Rsi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_store_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    // 5. `ldp_miss`: in `rdx=va, rcx=size, rax=signed, rsi=user` -> out `rax=status, rcx=v1, rsi=v2, rdx=va`.
    let ldp_miss_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.shl_ri(false, Reg::Rsi, 8);
    a.or_rr(false, Reg::Rcx, Reg::Rsi);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.lea(Reg::R9, Reg::Rsp, T_OUT);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_ldp_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, T_OUT);
    a.mov_rm(true, Reg::Rsi, Reg::Rsp, T_OUT + 8);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    // 6. `stp_miss`: in `rdx=va, rax=v1, rsi=v2, rcx=size|(user<<8)` -> out `rax=status, rdx=va`.
    let stp_miss_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.mov_rr(true, Reg::R9, Reg::Rsi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_stp_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    (load_miss_off, store_miss_off, ldp_miss_off, stp_miss_off)
}

/// Emits system-helper and atomic slow-path trampolines.
fn emit_sys_and_atomic_trampolines(
    a: &mut Asm,
) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
    // 7. `cache_maint`: in `rdx=va, rcx=is_ic (0=dc_clean, 1=ic_ivau)` -> out `rax=status`.
    let cache_maint_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_cache_maint_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    // 8. `write_ttbr`: in `rdx=which (0=ttbr0, 1=ttbr1), rcx=value`.
    //    Invoked at block end after cache flush; updates TTBR/TLB/ASID/JitL1 and
    //    reloads `USER_TLB_REG` before returning to the epilogue chain.
    let write_ttbr_off = a.pos();
    a.sub_ri(true, Reg::Rsp, 8);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_write_ttbr as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, USER_TLB_REG, CPU_REG, OFF_TLB_MASKS);
    a.add_ri(true, Reg::Rsp, 8);
    a.ret();

    // 9. `clock_now`: calls `jit_clock_now(board)` preserving T1 cached GPRs `r8..r11`.
    let clock_now_off = a.pos();
    emit_save_cache_regs(a, 8);
    a.mov_rm(true, Reg::Rdi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_clock_now as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    emit_restore_cache_regs(a, 8);
    a.ret();

    // 10. `sync_tlb`: calls `jit_sync_tlb_status(cpu, board)` preserving `r8..r11`
    //     and reloading `USER_TLB_REG`; returns `rax=0` if epochs/L1 unchanged.
    let sync_tlb_off = a.pos();
    emit_save_cache_regs(a, 8);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_sync_tlb_status as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, USER_TLB_REG, CPU_REG, OFF_TLB_MASKS);
    emit_restore_cache_regs(a, 8);
    a.ret();

    // 11a. `ldar_miss`: in `rdx=va, rcx=size` -> out `rax=status, rcx=val`.
    //      Routes through `jit_ldxr` (`pair=0, exclusive=0`) so RAM loads stay
    //      single-copy atomic (`SeqCst`) against concurrent SMP writers.
    let ldar_miss_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.lea(Reg::R8, Reg::Rsp, T_OUT);
    a.mov_ri64(Reg::Rax, jit_ldxr as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, T_OUT);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    // 11b. `stlr_miss`: in `rdx=va, rax=val, rcx=size` -> out `rax=status`.
    let stlr_miss_off = a.pos();
    emit_save_cache_regs(a, 8);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.xor_rr(false, Reg::R9, Reg::R9);
    a.mov_ri64(Reg::Rax, jit_stxr as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    emit_restore_cache_regs(a, 8);
    a.ret();

    // 12. `lse_cas_miss`: in `rdx=va, rax=exp, rsi=new, rcx=size` -> out `rax=status, rcx=old`.
    let lse_cas_miss_off = a.pos();
    emit_save_cache_regs(a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, 0, Reg::Rax);
    a.mov_mi64_zero(Reg::Rsp, 8);
    a.mov_mr(true, Reg::Rsp, 16, Reg::Rsi);
    a.mov_mi64_zero(Reg::Rsp, 24);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_rr(true, Reg::R8, Reg::Rsp);
    a.lea(Reg::R9, Reg::Rsp, 16);
    a.mov_ri64(Reg::Rax, jit_cas as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, 0);
    emit_restore_cache_regs(a, TRAMP_FRAME);
    a.ret();

    // 13. `lse_rmw_miss`: in `rdx=va, rax=operand, rcx=packed` -> out `rax=status, rcx=old`.
    let lse_rmw_miss_off = a.pos();
    emit_save_cache_regs(a, 24);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.mov_rr(true, Reg::R9, Reg::Rsp);
    a.mov_ri64(Reg::Rax, jit_atomic_rmw as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, 0);
    emit_restore_cache_regs(a, 24);
    a.ret();

    (
        cache_maint_off,
        write_ttbr_off,
        clock_now_off,
        sync_tlb_off,
        ldar_miss_off,
        stlr_miss_off,
        lse_cas_miss_off,
        lse_rmw_miss_off,
    )
}

fn emit_save_cache_regs(a: &mut Asm, frame: i32) {
    a.push(Reg::R8);
    a.push(Reg::R9);
    a.push(Reg::R10);
    a.push(Reg::R11);
    a.sub_ri(true, Reg::Rsp, frame);
}

fn emit_restore_cache_regs(a: &mut Asm, frame: i32) {
    a.add_ri(true, Reg::Rsp, frame);
    a.pop(Reg::R11);
    a.pop(Reg::R10);
    a.pop(Reg::R9);
    a.pop(Reg::R8);
}

fn emit_teardown(a: &mut Asm) {
    a.add_ri(true, Reg::Rsp, FRAME_BYTES);
    a.pop(Reg::R15);
    a.pop(Reg::R14);
    a.pop(Reg::R13);
    a.pop(Reg::R12);
    a.pop(Reg::Rbx);
    a.pop(Reg::Rbp);
}
