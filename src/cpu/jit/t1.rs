//! Single-pass zero-prologue persistent-frame A64 → x86-64-v3 JIT emitter (T1).
//!
//! Compiles warm and pure-scalar hot intra-page regions (up to 16 basic blocks /
//! 256 instructions / 8 direct exits) synchronously in ~1–3 µs inside one shared
//! `enter_t1` persistent host frame (`CPU_REG=r12`, `ENTRY_PC_REG=r14`,
//! `COUNTDOWN_REG=ebx`, `USER_TLB_REG=r15`, `SP_REG=rbp`; `board` is stored in
//! `Cpu.jit.board_ptr` so `r13` joins `r8..r11` as a 5th guest GPR cache slot),
//! bridging seamlessly to/from T2 Cranelift via `ENTRY_TIER2_BIT` in `JitL1` /
//! `RsbEntry`. All T1 blocks share one permanent 4 KiB trampoline page
//! (frame entry, epilogues, slow-memory helpers, direct-link patching, and
//! selective T2 promotion) so T1 code stays compact and L1i-friendly.

use super::super::TIMER_HZ;
use super::super::decode::{
    Address, AtomicOp, BarrierKind, Binary, Bitfield, Data, Index, Insn, Logic, MoveWide, Multiply,
    Select, Shift, Unary,
};
use super::super::mmu::Access;
use super::super::sysreg::{
    CNTFRQ_EL0, CNTPCT_EL0, CNTV_CTL_EL0, CNTV_CVAL_EL0, CNTV_TVAL_EL0, CNTVCT_EL0, CTR, CTR_EL0,
    CURRENT_EL, DAIF, DC_CIVAC, DC_CVAC, DC_CVAU, DCZID_EL0, ELR_EL1, ESR_EL1, FAR_EL1, FPCR,
    FPCR_MASK, FPSR, FPSR_MASK, IC_IVAU, NZCV, SP_EL0, SPSR_EL1, TPIDR_EL0, TPIDR_EL1, TPIDRRO_EL0,
    TTBR0_EL1, TTBR1_EL1, VBAR_EL1, dczid_value,
};
use super::lift::{
    ConstAdrFusion, FLAG_DZE, FLAG_EL0_VCT, FLAG_FP_ENABLED, FLAG_LSE, FLAG_SP_ALIGN, FLAG_SP_SEL,
    FLAG_USER, OFF_BANKED_SP0, OFF_BOARD_PTR, OFF_BOARD_TLB_EPOCH, OFF_CNTV_COMPARE,
    OFF_CNTV_CONTROL, OFF_COUNTDOWN, OFF_CPU_CODE_EPOCH, OFF_CPU_IRQ, OFF_CPU_PENDING_TLB_ACK,
    OFF_CPU_TLB_EPOCH, OFF_DAIF, OFF_ELR, OFF_ESR, OFF_EXCL_ACTIVE_PTR, OFF_FAR, OFF_FPCR,
    OFF_FPSR, OFF_L1_EPOCH, OFF_L1_PTR, OFF_L1_RX_BASE, OFF_LSE_SLOT, OFF_NZCV, OFF_PC,
    OFF_RAM_CODE_EPOCH_PTR, OFF_RSB, OFF_RSB_TOP, OFF_SP, OFF_SPSR, OFF_T1_HITS, OFF_TLB_MASKS,
    OFF_TLB_TABLES, OFF_TPIDR_EL0, OFF_TPIDR_EL1, OFF_TPIDRRO_EL0, OFF_TTBR0, OFF_TTBR1, OFF_V0,
    OFF_VBAR, OFF_X0, detect_const_or_adr_fusion, fence_absorbed_ahead,
    insn_preserves_clean_store_buf,
};
use super::x64_asm::{Asm, Cc, Label, Reg};
use super::{
    EXIT_CONTINUE, EXIT_FALLBACK, EXIT_FAULT, EXIT_IRQ_YIELD, EXIT_SP_ALIGN, L1_SLOTS, RSB_SLOTS,
    STATUS_SMC, jit_atomic_rmw, jit_cache_maint_slow, jit_cas, jit_clock_now, jit_crc,
    jit_ldp_slow, jit_ldxr, jit_link_direct, jit_link_direct_t1, jit_load_slow, jit_patch_rsb_slot,
    jit_promote_t1, jit_store_slow, jit_stp_slow, jit_stxr, jit_sync_tlb_status, jit_write_ttbr,
};

const T1_MAX_BLOCKS: usize = 16;
const T1_MAX_INSNS: usize = 256;
const T1_MAX_DIRECT_EXITS: usize = 8;
const T1_MAX_MEM_RUN: usize = 8;

// Stack frame layout (`sub rsp, 24` after 6 callee-saved pushes -> 16B aligned).
const FRAME_BYTES: i32 = 24;
const STACK_SCRATCH: i32 = 8; // temporary spill across cold `rsb_patch` calls on `BLR`

// Fixed pinned callee-saved host registers across the entire persistent T1 frame.
const CPU_REG: Reg = Reg::R12;
// In KVM shadow mode only, `r13` holds the 64 TiB shadow-window base; ordinary
// T1 stores `board_ptr` in `Cpu.jit.board_ptr` and uses `r13` in `CACHE_REGS`.
const SHADOW_BASE_REG: Reg = Reg::R13;
const ENTRY_PC_REG: Reg = Reg::R14;
const USER_TLB_REG: Reg = Reg::R15;
const COUNTDOWN_REG: Reg = Reg::Rbx;
const SP_REG: Reg = Reg::Rbp;

// Up to 5-slot 1-pass dirty guest GPR cache (`X0..X30`; `SP` is pinned in `SP_REG`).
// Non-shadow T1 uses all 5 slots (`r8..r11` + callee-saved `r13`); KVM shadow
// mode reserves `r13` as `SHADOW_BASE_REG` and uses the first 4 slots.
const MAX_CACHE_SLOTS: usize = 5;
const CACHE_REGS: [Reg; MAX_CACHE_SLOTS] = [Reg::R8, Reg::R9, Reg::R10, Reg::R11, Reg::R13];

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
    pub(super) fn from_offsets(tramp_base: usize, offs: T1TrampOffsets) -> Self {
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
    emit_teardown(&mut a);
    a.jmp_reg(Reg::Rdx);

    a.bind(ret_lbl);
    a.mov_mr(true, CPU_REG, OFF_PC, Reg::Rax);
    a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
    a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
    a.mov_rr(true, Reg::Rax, Reg::Rdx);
    emit_teardown(&mut a);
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
    emit_teardown(&mut a);
    a.jmp_reg(Reg::Rdx);
    a.bind(link_t1_miss_lbl);
    a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
    a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
    a.xor_rr(false, Reg::Rax, Reg::Rax);
    emit_teardown(&mut a);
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

    // Shared stack frame inside slow-memory trampolines (entry rsp % 16 == 8):
    // push r8..r11 (32B) + sub rsp, 40 -> 8 + 32 + 40 = 80 (0 mod 16).
    // [rsp+0]=arg7, [rsp+8..24]=out_slot, [rsp+24]=saved_va.
    const TRAMP_FRAME: i32 = 40;
    const T_OUT: i32 = 8;
    const T_VA: i32 = 24;

    // 3. `load_miss`: in `rdx=va, rcx=bytes, rsi=user` -> out `rax=status, rcx=val, rdx=va`.
    let load_miss_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.mov_rr(true, Reg::R8, Reg::Rsi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.lea(Reg::R9, Reg::Rsp, T_OUT);
    a.mov_ri64(Reg::Rax, jit_load_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, T_OUT);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
    a.ret();

    // 4. `store_miss`: in `rdx=va, rax=val, rcx=bytes, rsi=user` -> out `rax=status, rdx=va`.
    let store_miss_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.mov_rr(true, Reg::R9, Reg::Rsi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_store_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
    a.ret();

    // 5. `ldp_miss`: in `rdx=va, rcx=size, rax=signed, rsi=user` -> out `rax=status, rcx=v1, rsi=v2, rdx=va`.
    let ldp_miss_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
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
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
    a.ret();

    // 6. `stp_miss`: in `rdx=va, rax=v1, rsi=v2, rcx=size|(user<<8)` -> out `rax=status, rdx=va`.
    let stp_miss_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
    a.mov_mr(true, Reg::Rsp, T_VA, Reg::Rdx);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.mov_rr(true, Reg::R9, Reg::Rsi);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_stp_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rdx, Reg::Rsp, T_VA);
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
    a.ret();

    // 7. `cache_maint`: in `rdx=va, rcx=is_ic (0=dc_clean, 1=ic_ivau)` -> out `rax=status`.
    let cache_maint_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_cache_maint_slow as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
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
    emit_save_cache_regs(&mut a, 8);
    a.mov_rm(true, Reg::Rdi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_clock_now as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    emit_restore_cache_regs(&mut a, 8);
    a.ret();

    // 10. `sync_tlb`: calls `jit_sync_tlb_status(cpu, board)` preserving `r8..r11`
    //     and reloading `USER_TLB_REG`; returns `rax=0` if epochs/L1 unchanged.
    let sync_tlb_off = a.pos();
    emit_save_cache_regs(&mut a, 8);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_ri64(Reg::Rax, jit_sync_tlb_status as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, USER_TLB_REG, CPU_REG, OFF_TLB_MASKS);
    emit_restore_cache_regs(&mut a, 8);
    a.ret();

    // 11a. `ldar_miss`: in `rdx=va, rcx=size` -> out `rax=status, rcx=val`.
    //      Routes through `jit_ldxr` (`pair=0, exclusive=0`) so RAM loads stay
    //      single-copy atomic (`SeqCst`) against concurrent SMP writers.
    let ldar_miss_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.lea(Reg::R8, Reg::Rsp, T_OUT);
    a.mov_ri64(Reg::Rax, jit_ldxr as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, T_OUT);
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
    a.ret();

    // 11b. `stlr_miss`: in `rdx=va, rax=val, rcx=size` -> out `rax=status`.
    let stlr_miss_off = a.pos();
    emit_save_cache_regs(&mut a, 8);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.xor_rr(false, Reg::R9, Reg::R9);
    a.mov_ri64(Reg::Rax, jit_stxr as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    emit_restore_cache_regs(&mut a, 8);
    a.ret();

    // 12. `lse_cas_miss`: in `rdx=va, rax=exp, rsi=new, rcx=size` -> out `rax=status, rcx=old`.
    let lse_cas_miss_off = a.pos();
    emit_save_cache_regs(&mut a, TRAMP_FRAME);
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
    emit_restore_cache_regs(&mut a, TRAMP_FRAME);
    a.ret();

    // 13. `lse_rmw_miss`: in `rdx=va, rax=operand, rcx=packed` -> out `rax=status, rcx=old`.
    let lse_rmw_miss_off = a.pos();
    emit_save_cache_regs(&mut a, 24);
    a.mov_rr(true, Reg::Rdi, CPU_REG);
    a.mov_rm(true, Reg::Rsi, CPU_REG, OFF_BOARD_PTR);
    a.mov_rr(true, Reg::R8, Reg::Rax);
    a.mov_rr(true, Reg::R9, Reg::Rsp);
    a.mov_ri64(Reg::Rax, jit_atomic_rmw as *const () as usize as u64);
    a.call_reg(Reg::Rax);
    a.mov_rm(true, Reg::Rcx, Reg::Rsp, 0);
    emit_restore_cache_regs(&mut a, 24);
    a.ret();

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

/// Returns `true` when T1 can natively emit `insn` under `flags`.
pub fn is_lifted(insn: Insn, flags: u8) -> bool {
    let user = flags & FLAG_USER != 0;
    let fp = flags & FLAG_FP_ENABLED != 0;
    match insn {
        Insn::AddSubImm { .. }
        | Insn::AddSubShift { .. }
        | Insn::AddSubExtend { .. }
        | Insn::AddSubCarry { .. }
        | Insn::LogicImm { .. }
        | Insn::LogicReg { .. }
        | Insn::MoveWide { .. }
        | Insn::Bitfield { .. }
        | Insn::Extract { .. }
        | Insn::Adr { .. }
        | Insn::CondSelect { .. }
        | Insn::CondCompare { .. }
        | Insn::Multiply { .. }
        | Insn::Unary { .. }
        | Insn::Binary { .. }
        | Insn::Branch { .. }
        | Insn::BranchReg { .. }
        | Insn::BranchCond { .. }
        | Insn::CompareBranch { .. }
        | Insn::TestBranch { .. }
        | Insn::Prefetch => true,
        Insn::Load { data, .. } => data != Data::Vector || fp,
        Insn::Store { vector, .. } => !vector || fp,
        Insn::LoadPair { data, .. } => data != Data::Vector || fp,
        Insn::StorePair { vector, size, .. } => (!vector && size < 4) || (vector && fp),
        Insn::LoadExclusive {
            pair: false,
            exclusive: false,
            ..
        }
        | Insn::StoreExclusive {
            pair: false,
            exclusive: false,
            ..
        }
        | Insn::Barrier(_) => true,
        Insn::Cas { pair: false, .. }
        | Insn::Atomic {
            op: AtomicOp::Add | AtomicOp::Swp | AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor,
            ..
        } => flags & FLAG_LSE != 0,
        Insn::Hint(h) => h != 1 && h != 2,
        Insn::MsrImm {
            op1: 3, op2: 6 | 7, ..
        } => !user,
        Insn::System {
            read: true, key, ..
        } => match key {
            TPIDR_EL0 | TPIDRRO_EL0 | NZCV | DCZID_EL0 => true,
            FPCR | FPSR => fp,
            TPIDR_EL1 | DAIF | CURRENT_EL | CNTPCT_EL0 | CNTV_TVAL_EL0 | CNTV_CTL_EL0
            | CNTV_CVAL_EL0 | CTR_EL0 | SPSR_EL1 | ELR_EL1 | ESR_EL1 | FAR_EL1 | VBAR_EL1
            | TTBR0_EL1 | TTBR1_EL1 => !user,
            CNTVCT_EL0 | CNTFRQ_EL0 => !user || (flags & FLAG_EL0_VCT != 0),
            SP_EL0 => !user && (flags & FLAG_SP_SEL != 0),
            _ => false,
        },
        Insn::System {
            read: false, key, ..
        } => match key {
            TPIDR_EL0 | NZCV => true,
            FPCR | FPSR => fp,
            TPIDR_EL1 | TPIDRRO_EL0 | DAIF | CNTV_TVAL_EL0 | CNTV_CTL_EL0 | CNTV_CVAL_EL0
            | SPSR_EL1 | ELR_EL1 | ESR_EL1 | FAR_EL1 | VBAR_EL1 | TTBR0_EL1 | TTBR1_EL1
            | DC_CVAC | DC_CVAU | DC_CIVAC | IC_IVAU => !user,
            SP_EL0 => !user && (flags & FLAG_SP_SEL != 0),
            _ => false,
        },
        _ => false,
    }
}

#[inline]
fn is_terminator(insn: Insn) -> bool {
    matches!(
        insn,
        Insn::Branch { .. }
            | Insn::BranchReg { .. }
            | Insn::BranchCond { .. }
            | Insn::CompareBranch { .. }
            | Insn::TestBranch { .. }
            | Insn::System {
                read: false,
                key: TTBR0_EL1 | TTBR1_EL1 | CNTV_CTL_EL0,
                ..
            }
    )
}

#[inline]
fn gpr_off(guest: u8) -> i32 {
    if guest == 31 {
        OFF_SP
    } else {
        OFF_X0 + (guest as i32) * 8
    }
}

#[inline]
fn page_target_idx(idx: usize, offset: i32) -> Option<usize> {
    let target = (idx as isize) + ((offset as isize) >> 2);
    if (0..1024).contains(&target) {
        Some(target as usize)
    } else {
        None
    }
}

/// Checks if a straight-line sequence starting at `start` overwrites all
/// 4 `NZCV` flags before any read, fault, or branch.
fn target_kills_nzcv(insns: &[Insn; 1024], start: usize) -> bool {
    let end = (start + 4).min(1024);
    for &insn in &insns[start..end] {
        match insn {
            Insn::AddSubImm { flags: true, .. }
            | Insn::AddSubShift { flags: true, .. }
            | Insn::AddSubExtend { flags: true, .. }
            | Insn::LogicImm { flags: true, .. }
            | Insn::LogicReg { flags: true, .. } => return true,
            Insn::AddSubImm { flags: false, .. }
            | Insn::AddSubShift { flags: false, .. }
            | Insn::AddSubExtend { flags: false, .. }
            | Insn::LogicImm { flags: false, .. }
            | Insn::LogicReg { flags: false, .. }
            | Insn::MoveWide { .. }
            | Insn::Bitfield { .. }
            | Insn::Extract { .. }
            | Insn::Adr { .. }
            | Insn::Multiply { .. }
            | Insn::Unary { .. }
            | Insn::Binary { .. }
            | Insn::Prefetch => continue,
            _ => return false,
        }
    }
    false
}

#[derive(Clone, Copy, Default)]
struct T1Block {
    start: usize,
    end: usize,
}

struct T1Region {
    blocks: [T1Block; T1_MAX_BLOCKS],
    len: usize,
    /// True if any edge in this region stops at an instruction that T2 Cranelift
    /// lifts natively (`AdvSIMD`, `FP`, `Crypto`, `CASP`/min-max LSE, `LL/SC`,
    /// `CLREX`, `DC ZVA`) so promoting this region to T2 avoids falling back or
    /// bouncing across tiers.
    needs_t2: bool,
}

/// Discovers up to `T1_MAX_BLOCKS` reachable intra-page basic blocks without
/// heap allocation (matching T2's multi-block region coverage).
fn discover_t1_region(
    insns: &[Insn; 1024],
    start_idx: usize,
    flags: u8,
    shadow: bool,
) -> Option<T1Region> {
    let lifted = |insn: Insn| -> bool {
        if shadow
            && matches!(
                insn,
                Insn::Cas { .. }
                    | Insn::Atomic { .. }
                    | Insn::Barrier(BarrierKind::Dsb | BarrierKind::Isb)
                    | Insn::MsrImm { .. }
                    | Insn::Binary {
                        op: Binary::Crc { .. },
                        ..
                    }
                    | Insn::System {
                        key: CNTVCT_EL0
                            | CNTPCT_EL0
                            | CNTV_TVAL_EL0
                            | CNTV_CTL_EL0
                            | CNTV_CVAL_EL0
                            | DAIF
                            | FPCR
                            | FPSR,
                        ..
                    }
                    | Insn::System {
                        read: false,
                        key: TTBR0_EL1 | TTBR1_EL1 | DC_CVAC | DC_CVAU | DC_CIVAC | IC_IVAU,
                        ..
                    }
            )
        {
            return false;
        }
        is_lifted(insn, flags)
    };
    if !lifted(insns[start_idx]) {
        return None;
    }
    let mut leaders = [0usize; T1_MAX_BLOCKS];
    leaders[0] = start_idx;
    let mut n_leaders = 1usize;
    let mut head = 0usize;
    let mut visited = 0usize;
    let mut needs_t2 = false;

    let push =
        |leaders: &mut [usize; T1_MAX_BLOCKS], n: &mut usize, needs_t2: &mut bool, t: usize| {
            if lifted(insns[t]) {
                if *n < T1_MAX_BLOCKS && !leaders[..*n].contains(&t) {
                    leaders[*n] = t;
                    *n += 1;
                }
            } else if super::lift::is_lifted(insns[t], flags) {
                *needs_t2 = true;
            }
        };

    while head < n_leaders {
        let mut idx = leaders[head];
        head += 1;
        while idx < 1024 && visited < T1_MAX_INSNS {
            let insn = insns[idx];
            if !lifted(insn) {
                if super::lift::is_lifted(insn, flags) {
                    needs_t2 = true;
                }
                break;
            }
            visited += 1;
            match insn {
                Insn::Branch {
                    link: false,
                    offset,
                } => {
                    if let Some(t) = page_target_idx(idx, offset) {
                        push(&mut leaders, &mut n_leaders, &mut needs_t2, t);
                    }
                    break;
                }
                Insn::Branch { link: true, .. }
                | Insn::BranchReg { .. }
                | Insn::System {
                    read: false,
                    key: TTBR0_EL1 | TTBR1_EL1 | CNTV_CTL_EL0,
                    ..
                } => break,
                Insn::BranchCond { offset, .. }
                | Insn::CompareBranch { offset, .. }
                | Insn::TestBranch { offset, .. } => {
                    if let Some(t) = page_target_idx(idx, offset) {
                        push(&mut leaders, &mut n_leaders, &mut needs_t2, t);
                    }
                    if idx + 1 < 1024 {
                        push(&mut leaders, &mut n_leaders, &mut needs_t2, idx + 1);
                    }
                    break;
                }
                _ => {
                    idx += 1;
                    if idx < 1024 && leaders[..n_leaders].contains(&idx) {
                        break;
                    }
                }
            }
        }
    }

    leaders[..n_leaders].sort_unstable();
    let mut blocks = [T1Block::default(); T1_MAX_BLOCKS];
    let mut n_blocks = 0usize;
    let mut has_entry = false;
    for &start in &leaders[..n_leaders] {
        let mut idx = start;
        let mut count = 0usize;
        while idx < 1024 && count < T1_MAX_INSNS {
            let insn = insns[idx];
            if !lifted(insn) {
                break;
            }
            idx += 1;
            count += 1;
            if is_terminator(insn) || (idx < 1024 && leaders[..n_leaders].contains(&idx)) {
                break;
            }
        }
        if idx > start {
            if start == start_idx {
                has_entry = true;
            }
            blocks[n_blocks] = T1Block { start, end: idx };
            n_blocks += 1;
        }
    }
    if !has_entry || n_blocks == 0 {
        return None;
    }
    Some(T1Region {
        blocks,
        len: n_blocks,
        needs_t2,
    })
}

#[inline]
fn gpr_bit(r: u8) -> u32 {
    if r < 31 { 1u32 << r } else { 0 }
}

/// Returns `(reads, writes)` 31-bit GPR masks for `insn` (bit `r` = `Xr`, `r < 31`).
fn insn_gpr_rw(insn: Insn) -> (u32, u32) {
    match insn {
        Insn::AddSubImm { rd, rn, .. }
        | Insn::LogicImm { rd, rn, .. }
        | Insn::Unary { rd, rn, .. } => (gpr_bit(rn), gpr_bit(rd)),
        Insn::AddSubShift { rd, rn, rm, .. }
        | Insn::AddSubExtend { rd, rn, rm, .. }
        | Insn::AddSubCarry { rd, rn, rm, .. }
        | Insn::LogicReg { rd, rn, rm, .. }
        | Insn::Extract { rd, rn, rm, .. }
        | Insn::CondSelect { rd, rn, rm, .. }
        | Insn::Binary { rd, rn, rm, .. } => (gpr_bit(rn) | gpr_bit(rm), gpr_bit(rd)),
        Insn::Bitfield { op, rd, rn, .. } => {
            let rd_read = if op == Bitfield::Insert {
                gpr_bit(rd)
            } else {
                0
            };
            (gpr_bit(rn) | rd_read, gpr_bit(rd))
        }
        Insn::MoveWide { op, rd, .. } => {
            let rd_read = if op == MoveWide::Keep { gpr_bit(rd) } else { 0 };
            (rd_read, gpr_bit(rd))
        }
        Insn::Adr { rd, .. } => (0, gpr_bit(rd)),
        Insn::CondCompare {
            rn, imm, operand, ..
        } => {
            let rm_read = if !imm { gpr_bit(operand) } else { 0 };
            (gpr_bit(rn) | rm_read, 0)
        }
        Insn::Multiply { rd, rn, rm, ra, .. } => {
            (gpr_bit(rn) | gpr_bit(rm) | gpr_bit(ra), gpr_bit(rd))
        }
        Insn::Branch { link, .. } => (0, if link { 1u32 << 30 } else { 0 }),
        Insn::BranchReg { link, rn } => (gpr_bit(rn), if link { 1u32 << 30 } else { 0 }),
        Insn::CompareBranch { rt, .. } | Insn::TestBranch { rt, .. } => (gpr_bit(rt), 0),
        Insn::Load {
            data,
            rt,
            rn,
            address,
            ..
        } => {
            let (rm_read, wb) = match address {
                Address::Register { rm, .. } => (gpr_bit(rm), 0),
                Address::Immediate {
                    index: Index::Pre | Index::Post,
                    ..
                } => (0, gpr_bit(rn)),
                Address::Immediate { .. } => (0, 0),
                Address::Literal { .. } => {
                    return (0, if data != Data::Vector { gpr_bit(rt) } else { 0 });
                }
            };
            let rt_w = if data != Data::Vector { gpr_bit(rt) } else { 0 };
            (gpr_bit(rn) | rm_read, rt_w | wb)
        }
        Insn::Store {
            vector,
            rt,
            rn,
            address,
            ..
        } => {
            let (rm_read, wb) = match address {
                Address::Register { rm, .. } => (gpr_bit(rm), 0),
                Address::Immediate {
                    index: Index::Pre | Index::Post,
                    ..
                } => (0, gpr_bit(rn)),
                _ => (0, 0),
            };
            let rt_r = if !vector { gpr_bit(rt) } else { 0 };
            (gpr_bit(rn) | rt_r | rm_read, wb)
        }
        Insn::LoadPair {
            data,
            rt,
            rt2,
            rn,
            index,
            ..
        } => {
            let rt_w = if data != Data::Vector {
                gpr_bit(rt) | gpr_bit(rt2)
            } else {
                0
            };
            let wb = if index != Index::Offset {
                gpr_bit(rn)
            } else {
                0
            };
            (gpr_bit(rn), rt_w | wb)
        }
        Insn::StorePair {
            vector,
            rt,
            rt2,
            rn,
            index,
            ..
        } => {
            let rt_r = if !vector {
                gpr_bit(rt) | gpr_bit(rt2)
            } else {
                0
            };
            let wb = if index != Index::Offset {
                gpr_bit(rn)
            } else {
                0
            };
            (gpr_bit(rn) | rt_r, wb)
        }
        Insn::LoadExclusive { rt, rn, .. } => (gpr_bit(rn), gpr_bit(rt)),
        Insn::StoreExclusive { rt, rn, .. } => (gpr_bit(rn) | gpr_bit(rt), 0),
        Insn::Cas { rs, rt, rn, .. } => (gpr_bit(rn) | gpr_bit(rs) | gpr_bit(rt), gpr_bit(rs)),
        Insn::Atomic { rs, rt, rn, .. } => (gpr_bit(rn) | gpr_bit(rs), gpr_bit(rt)),
        Insn::System { read, rt, .. } => {
            if read {
                (0, gpr_bit(rt))
            } else {
                (gpr_bit(rt), 0)
            }
        }
        _ => (0, 0),
    }
}

/// Computes next-read distance in `blk_rw[from..blk_len]` for `guests` (all known
/// live in `live_after`). Uses precomputed `(reads, writes)` bitmasks so there is
/// zero instruction re-decoding during eviction.
fn next_read_distances(
    blk_rw: &[(u32, u32)],
    from: usize,
    guests: &[u8],
) -> [u16; MAX_CACHE_SLOTS] {
    let mut dist = [u16::MAX; MAX_CACHE_SLOTS];
    let mut remaining = 0u32;
    for &g in guests {
        remaining |= gpr_bit(g);
    }
    if remaining == 0 || from >= blk_rw.len() {
        return dist;
    }
    for (step, &(r, w)) in blk_rw[from..].iter().enumerate() {
        let hit_r = remaining & r;
        if hit_r != 0 {
            let d = (step + 1) as u16;
            for (i, &g) in guests.iter().enumerate() {
                if (hit_r & gpr_bit(g)) != 0 {
                    dist[i] = d;
                }
            }
            remaining &= !hit_r;
        }
        remaining &= !w;
        if remaining == 0 {
            break;
        }
    }
    dist
}

const EMPTY_SLOT: u8 = u8::MAX;

/// Returns `Some((used_mask, written_mask))` when `blk` is a tight self-loop
/// whose distinct GPRs fit completely inside `cap` cache slots (and has no `Crc`).
fn exact_fit_self_loop(insns: &[Insn; 1024], blk: T1Block, cap: usize) -> Option<(u32, u32)> {
    let last_idx = blk.end - 1;
    let offset = match insns[last_idx] {
        Insn::Branch {
            link: false,
            offset,
        }
        | Insn::BranchCond { offset, .. }
        | Insn::CompareBranch { offset, .. }
        | Insn::TestBranch { offset, .. } => offset,
        _ => return None,
    };
    if page_target_idx(last_idx, offset) != Some(blk.start) {
        return None;
    }
    let mut used = 0u32;
    let mut written = 0u32;
    for &insn in &insns[blk.start..blk.end] {
        if matches!(
            insn,
            Insn::Binary {
                op: Binary::Crc { .. },
                ..
            }
        ) {
            return None;
        }
        let (r, w) = insn_gpr_rw(insn);
        used |= r | w;
        written |= w;
    }
    let distinct = used.count_ones() as usize;
    (distinct > 0 && distinct <= cap).then_some((used, written))
}

#[derive(Clone, Copy)]
struct CacheSlot {
    guest: u8,
    dirty: bool,
    age: u16,
}

impl CacheSlot {
    const EMPTY: Self = Self {
        guest: EMPTY_SLOT,
        dirty: false,
        age: 0,
    };

    #[inline]
    fn is_empty(self) -> bool {
        self.guest == EMPTY_SLOT
    }
}

#[derive(Clone, Copy)]
struct RegCache {
    slots: [CacheSlot; MAX_CACHE_SLOTS],
    tick: u16,
    cap: u8,
}

impl RegCache {
    fn with_cap(cap: usize) -> Self {
        debug_assert!(cap <= MAX_CACHE_SLOTS);
        Self {
            slots: [CacheSlot::EMPTY; MAX_CACHE_SLOTS],
            tick: 0,
            cap: cap as u8,
        }
    }

    #[inline]
    fn cap(&self) -> usize {
        self.cap as usize
    }

    fn clear(&mut self) {
        self.slots = [CacheSlot::EMPTY; MAX_CACHE_SLOTS];
        self.tick = 0;
    }

    fn find(&self, guest: u8) -> Option<usize> {
        self.slots[..self.cap()]
            .iter()
            .position(|s| s.guest == guest)
    }

    #[inline]
    fn has_empty(&self, avoid_mask: u8) -> bool {
        self.slots[..self.cap()]
            .iter()
            .enumerate()
            .any(|(i, s)| s.is_empty() && (avoid_mask & (1u8 << i)) == 0)
    }

    fn alloc_slot(
        &mut self,
        a: &mut Asm,
        guest: u8,
        avoid_mask: u8,
        live_after: u32,
        blk_rw: &[(u32, u32)],
        next_rel: usize,
    ) -> usize {
        if let Some(i) = self.find(guest) {
            self.tick = self.tick.wrapping_add(1);
            self.slots[i].age = self.tick;
            return i;
        }
        let cap = self.cap();
        let empty = self.slots[..cap]
            .iter()
            .enumerate()
            .find(|&(i, s)| s.is_empty() && (avoid_mask & (1u8 << i)) == 0)
            .map(|(i, _)| i);
        let idx = match empty {
            Some(i) => i,
            None => {
                // O(1) fast path: evict any slot not live after this instruction
                // (prefer clean dead over dirty dead, then oldest).
                let tick = self.tick;
                let dead = self.slots[..cap]
                    .iter()
                    .enumerate()
                    .filter(|&(i, s)| {
                        (avoid_mask & (1u8 << i)) == 0 && (live_after & gpr_bit(s.guest)) == 0
                    })
                    .max_by_key(|&(_, s)| (!s.dirty, tick.wrapping_sub(s.age)))
                    .map(|(i, _)| i);
                match dead {
                    Some(i) => i,
                    None => {
                        let mut guests = [EMPTY_SLOT; MAX_CACHE_SLOTS];
                        for (i, s) in self.slots[..cap].iter().enumerate() {
                            guests[i] = s.guest;
                        }
                        let dist = next_read_distances(blk_rw, next_rel, &guests[..cap]);
                        self.slots[..cap]
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| (avoid_mask & (1u8 << i)) == 0)
                            .max_by_key(|&(i, s)| (dist[i], !s.dirty, tick.wrapping_sub(s.age)))
                            .map(|(i, _)| i)
                            .unwrap()
                    }
                }
            }
        };
        let old = self.slots[idx];
        if !old.is_empty() && old.dirty {
            a.mov_mr(true, CPU_REG, gpr_off(old.guest), CACHE_REGS[idx]);
        }
        self.tick = self.tick.wrapping_add(1);
        self.slots[idx] = CacheSlot {
            guest,
            dirty: false,
            age: self.tick,
        };
        idx
    }

    /// O(1) check: returns `true` when `guest` (not cached) is dead after this
    /// instruction while every evictable cached slot *is* live, so bypassing
    /// directly to/from `Cpu` avoids evicting a live register.
    #[inline]
    fn should_bypass(&self, guest: u8, avoid_mask: u8, live_after: u32) -> bool {
        if (live_after & gpr_bit(guest)) != 0 || self.has_empty(avoid_mask) {
            return false;
        }
        let cap = self.cap();
        (0..cap).all(|i| {
            (avoid_mask & (1u8 << i)) != 0 || (live_after & gpr_bit(self.slots[i].guest)) != 0
        })
    }

    fn get(
        &mut self,
        a: &mut Asm,
        guest: u8,
        avoid_mask: u8,
        live_after: u32,
        blk_rw: &[(u32, u32)],
        next_rel: usize,
    ) -> (usize, Reg) {
        if let Some(i) = self.find(guest) {
            self.tick = self.tick.wrapping_add(1);
            self.slots[i].age = self.tick;
            return (i, CACHE_REGS[i]);
        }
        let i = self.alloc_slot(a, guest, avoid_mask, live_after, blk_rw, next_rel);
        a.mov_rm(true, CACHE_REGS[i], CPU_REG, gpr_off(guest));
        (i, CACHE_REGS[i])
    }

    fn set(
        &mut self,
        a: &mut Asm,
        guest: u8,
        src: Reg,
        live_after: u32,
        blk_rw: &[(u32, u32)],
        next_rel: usize,
    ) {
        if self.find(guest).is_none() && self.should_bypass(guest, 0, live_after) {
            a.mov_mr(true, CPU_REG, gpr_off(guest), src);
            return;
        }
        let i = self.alloc_slot(a, guest, 0, live_after, blk_rw, next_rel);
        a.mov_rr(true, CACHE_REGS[i], src);
        self.slots[i].dirty = true;
    }

    fn flush_dirty(&mut self, a: &mut Asm) {
        let cap = self.cap();
        for (i, c) in self.slots[..cap].iter_mut().enumerate() {
            if !c.is_empty() && c.dirty {
                a.mov_mr(true, CPU_REG, gpr_off(c.guest), CACHE_REGS[i]);
                c.dirty = false;
            }
        }
    }

    fn emit_flush_snapshot(&self, a: &mut Asm) {
        for (i, c) in self.slots[..self.cap()].iter().enumerate() {
            if !c.is_empty() && c.dirty {
                a.mov_mr(true, CPU_REG, gpr_off(c.guest), CACHE_REGS[i]);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum FlagsKind {
    Sub,
    Add,
    Logic,
}

#[derive(Clone, Copy)]
enum WritebackKind {
    None,
    Pre(u8),
    Post(u8, i32),
}

#[derive(Clone, Copy)]
enum T1MemRunOp {
    Load {
        size: u8,
        data: Data,
        rt: u8,
    },
    LoadPair {
        size: u8,
        signed: bool,
        rt: u8,
        rt2: u8,
    },
    Store {
        size: u8,
        rt: u8,
    },
    StorePair {
        size: u8,
        rt: u8,
        rt2: u8,
    },
}

#[derive(Clone, Copy)]
struct T1MemRunItem {
    off: i64,
    op: T1MemRunOp,
}

#[derive(Clone, Copy)]
struct T1MemRun {
    is_write: bool,
    rn: u8,
    pre_off: i64,
    post_off: i64,
    min_off: i64,
    span: i64,
    items: [T1MemRunItem; T1_MAX_MEM_RUN],
    len: usize,
}

/// Detects a run of 2..=`T1_MAX_MEM_RUN` consecutive same-base, same-direction
/// integer scalar/pair loads or stores within a single 4 KiB window so they
/// share one inline software TLB probe.
fn detect_t1_mem_run(insns: &[Insn; 1024], start: usize, end: usize) -> Option<T1MemRun> {
    if end - start < 2 {
        return None;
    }
    let mut is_write = false;
    let mut rn = 0u8;
    let mut pre_off = 0i64;
    let mut post_off = 0i64;
    let mut min_off = i64::MAX;
    let mut max_end = i64::MIN;
    let mut items = [T1MemRunItem {
        off: 0,
        op: T1MemRunOp::Store { size: 0, rt: 31 },
    }; T1_MAX_MEM_RUN];
    let mut len = 0usize;

    let mut idx = start;
    while idx < end && len < T1_MAX_MEM_RUN {
        let (w, base, addr, access_bytes, op, clobbers_base, reads_base) = match insns[idx] {
            Insn::Load {
                size,
                data: data @ (Data::Zero | Data::Sign32 | Data::Sign64),
                rt,
                rn: r,
                address,
                unprivileged: false,
            } => (
                false,
                r,
                address,
                1i64 << size,
                T1MemRunOp::Load { size, data, rt },
                r < 31 && rt == r,
                false,
            ),
            Insn::LoadPair {
                size: size @ (2 | 3),
                data: data @ (Data::Zero | Data::Sign64),
                rt,
                rt2,
                rn: r,
                offset,
                index,
            } => (
                false,
                r,
                Address::Immediate { offset, index },
                2i64 << size,
                T1MemRunOp::LoadPair {
                    size,
                    signed: data == Data::Sign64,
                    rt,
                    rt2,
                },
                r < 31 && (rt == r || rt2 == r),
                false,
            ),
            Insn::Store {
                size,
                vector: false,
                rt,
                rn: r,
                address,
                unprivileged: false,
            } => (
                true,
                r,
                address,
                1i64 << size,
                T1MemRunOp::Store { size, rt },
                false,
                r < 31 && rt == r,
            ),
            Insn::StorePair {
                size: size @ (2 | 3),
                vector: false,
                rt,
                rt2,
                rn: r,
                offset,
                index,
            } => (
                true,
                r,
                Address::Immediate { offset, index },
                2i64 << size,
                T1MemRunOp::StorePair { size, rt, rt2 },
                false,
                r < 31 && (rt == r || rt2 == r),
            ),
            _ => break,
        };
        let Address::Immediate { offset, index } = addr else {
            break;
        };
        let off64 = offset as i64;
        if len == 0 {
            is_write = w;
            rn = base;
            let eff_off = match index {
                Index::Offset => off64,
                Index::Pre => {
                    pre_off = off64;
                    0
                }
                Index::Post => break, // Post-index on item 0 mutates base immediately.
            };
            if ((clobbers_base || reads_base) && pre_off != 0) || (rn == 31 && (pre_off & 15) != 0)
            {
                break;
            }
            min_off = eff_off;
            max_end = eff_off + access_bytes - 1;
            items[0] = T1MemRunItem { off: eff_off, op };
            len = 1;
            if clobbers_base {
                break;
            }
        } else {
            if w != is_write || base != rn {
                break;
            }
            if pre_off != 0 && reads_base {
                break;
            }
            let (eff_off, stop_after) = match index {
                Index::Offset => (off64, false),
                Index::Post => {
                    if pre_off != 0 || clobbers_base {
                        break;
                    }
                    post_off = off64;
                    (0, true)
                }
                Index::Pre => break,
            };
            if clobbers_base && pre_off != 0 {
                break;
            }
            let next_min = min_off.min(eff_off);
            let next_max = max_end.max(eff_off + access_bytes - 1);
            if next_max - next_min >= 4096 {
                break;
            }
            min_off = next_min;
            max_end = next_max;
            items[len] = T1MemRunItem { off: eff_off, op };
            len += 1;
            if stop_after || clobbers_base {
                break;
            }
        }
        idx += 1;
    }
    if len < 2 {
        return None;
    }
    Some(T1MemRun {
        is_write,
        rn,
        pre_off,
        post_off,
        min_off,
        span: max_end - min_off + 1,
        items,
        len,
    })
}

enum ColdStub {
    Exit {
        lbl: Label,
        idx: usize,
        extra_retired: i64,
        code: u64,
        cache: RegCache,
    },
    SyncEpochsMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        cache: RegCache,
    },
    LdarMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        size: u8,
        cache: RegCache,
    },
    StlrMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        size: u8,
        cache: RegCache,
    },
    LseCasMiss {
        clear_lbl: Label,
        miss_lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        size: u8,
        rs: u8,
        rt: u8,
        cache: RegCache,
    },
    LseRmwMiss {
        clear_lbl: Label,
        miss_lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        packed: u32,
        rs: u8,
        rt: u8,
        cache: RegCache,
    },
    Promote {
        lbl: Label,
        ret_lbl: Label,
    },
    CacheMaintMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        cache: RegCache,
    },
    CacheMaintNonOk {
        lbl: Label,
        idx: usize,
        retired_before: i64,
        cache: RegCache,
    },
    LoadMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        size: u8,
        data: Data,
        user: bool,
        cache: RegCache,
    },
    StoreMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        bytes: u32,
        user: bool,
        wb: WritebackKind,
        cache: RegCache,
    },
    LoadPairMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        size: u8,
        signed: bool,
        user: bool,
        cache: RegCache,
    },
    StorePairMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        size: u8,
        user: bool,
        wb: WritebackKind,
        cache: RegCache,
    },
    DirectExit {
        lbl: Label,
        target_idx: usize,
        block_insns: i64,
    },
    SelfLoopExit {
        lbl: Label,
        next_pc_idx: usize,
        block_insns: i64,
        cache: RegCache,
        pack_flags: Option<FlagsKind>,
        intra_lbl: Option<Label>,
        direct_lbl: Option<Label>,
    },
    RsbPatch {
        lbl: Label,
        merge: Label,
        slot_lbl: Label,
    },
    MemRunMiss {
        lbl: Label,
        merge: Label,
        idx: usize,
        retired_before: i64,
        user: bool,
        run: T1MemRun,
        cache_before: RegCache,
        cache_after: RegCache,
    },
}

/// Reusable single-pass T1 x86-64-v3 compiler state (one per vCPU).
pub struct T1Compiler {
    shadow: bool,
    last_needs_t2: bool,
    asm: Asm,
    stubs: Vec<ColdStub>,
    live_after: [u32; T1_MAX_INSNS],
    blk_rw: [(u32, u32); T1_MAX_INSNS],
}

impl Default for T1Compiler {
    fn default() -> Self {
        Self {
            shadow: false,
            last_needs_t2: false,
            asm: Asm::with_capacity(4096),
            stubs: Vec::with_capacity(32),
            live_after: [0; T1_MAX_INSNS],
            blk_rw: [(0, 0); T1_MAX_INSNS],
        }
    }
}

impl T1Compiler {
    pub(in crate::cpu) fn shadow() -> Self {
        Self {
            shadow: true,
            ..Self::default()
        }
    }

    /// Compiles an intra-page multi-block region (up to 16 blocks / 256 insns)
    /// starting at `start_idx` into zero-prologue persistent-frame x86-64-v3 code
    /// entered via `T1Trampolines::enter_t1`. When `promote_slot` is `Some(s)` and
    /// the region reaches a T2-only instruction, emits a deterministic 256-hit
    /// T1 → T2 promotion counter on `cpu.jit.t1_hits[s]`.
    pub fn compile_block(
        &mut self,
        insns: &[Insn; 1024],
        start_idx: usize,
        flags: u8,
        tramp: T1Trampolines,
        promote_slot: Option<usize>,
    ) -> Option<&[u8]> {
        self.compile_block_meta(insns, start_idx, flags, tramp, promote_slot)
            .map(|(code, _, _)| code)
    }

    /// Compiles a T1 region and returns `(machine_code, tramp_relocs, promotable)`,
    /// where `promotable` is `true` iff it emitted a T1 -> T2 promotion counter.
    #[allow(clippy::type_complexity)]
    pub fn compile_block_meta(
        &mut self,
        insns: &[Insn; 1024],
        start_idx: usize,
        flags: u8,
        tramp: T1Trampolines,
        promote_slot: Option<usize>,
    ) -> Option<(&[u8], &[(u32, u16)], bool)> {
        let region = discover_t1_region(insns, start_idx, flags, self.shadow)?;

        self.asm.clear();
        self.stubs.clear();

        let exit_lbl = self.asm.label();
        let mut blk_labels = [(0usize, exit_lbl); T1_MAX_BLOCKS];
        for (i, b) in region.blocks[..region.len].iter().enumerate() {
            blk_labels[i] = (b.start, self.asm.label());
        }

        let cap = if self.shadow { 4 } else { MAX_CACHE_SLOTS };
        let ret_exit_lbl = self.asm.label();
        let mut env = T1Env {
            shadow: self.shadow,
            a: &mut self.asm,
            stubs: &mut self.stubs,
            insns,
            cache: RegCache::with_cap(cap),
            blk_start: start_idx,
            blk_len: 0,
            has_liveness: false,
            cur_idx: start_idx,
            live_after: &mut self.live_after,
            blk_rw: &mut self.blk_rw,
            start_idx,
            flags,
            sp_aligned_known: false,
            store_buf_clean: false,
            exit_lbl,
            ret_exit_lbl,
            has_ret: false,
            direct_exits: 0,
            rsb_slots: [exit_lbl; T1_MAX_BLOCKS],
            n_rsb_slots: 0,
            blk_labels,
            n_blks: region.len,
            next_blk_start: None,
            self_loop_lbl: None,
            tramp,
        };

        let effective_promote = if region.needs_t2 { promote_slot } else { None };
        self.last_needs_t2 = effective_promote.is_some();
        env.emit_prologue(effective_promote);
        // Jump straight to entry block if `start_idx` is not the lowest-address block.
        if region.blocks[0].start != start_idx {
            let entry_lbl = env.find_block_label(start_idx).unwrap();
            env.a.jmp(entry_lbl);
        }

        for i in 0..region.len {
            let blk = region.blocks[i];
            env.next_blk_start = (i + 1 < region.len).then(|| region.blocks[i + 1].start);
            let lbl = env.blk_labels[i].1;
            env.a.bind(lbl);
            env.cache.clear();
            env.sp_aligned_known = false;
            env.store_buf_clean = false;
            env.blk_start = blk.start;
            let blk_len = blk.end - blk.start;
            env.blk_len = blk_len;
            env.self_loop_lbl = None;
            if let Some((used, written)) = exact_fit_self_loop(insns, blk, cap) {
                let mut slot = 0usize;
                let mut m = used;
                while m != 0 {
                    let g = m.trailing_zeros() as u8;
                    m &= m - 1;
                    env.a.mov_rm(true, CACHE_REGS[slot], CPU_REG, gpr_off(g));
                    env.cache.slots[slot] = CacheSlot {
                        guest: g,
                        dirty: (written & (1u32 << g)) != 0,
                        age: 0,
                    };
                    slot += 1;
                }
                let body_lbl = env.a.label();
                env.a.bind(body_lbl);
                env.self_loop_lbl = Some(body_lbl);
            }
            // Short blocks (`<= 3` insns) and exact-fit self-loops never evict;
            // only pay for the O(blk_len) reverse liveness pass on longer blocks.
            env.has_liveness = blk_len > 3 && env.self_loop_lbl.is_none();
            if env.has_liveness {
                let mut live = 0u32;
                for rel in (0..blk_len).rev() {
                    env.live_after[rel] = live;
                    let rw = insn_gpr_rw(insns[blk.start + rel]);
                    env.blk_rw[rel] = rw;
                    live = (live & !rw.1) | rw.0;
                }
            }

            let block_insns = blk_len as i64;
            let mut idx = blk.start;
            let mut terminated = false;
            while idx < blk.end {
                env.cur_idx = idx;
                let next = (idx + 1 < blk.end).then(|| insns[idx + 1]);
                let retired_before = (idx - blk.start) as i64;
                if let Some(run) = detect_t1_mem_run(insns, idx, blk.end) {
                    env.emit_mem_run(run, idx, retired_before);
                    if run.is_write {
                        env.store_buf_clean = false;
                    }
                    idx += run.len;
                    continue;
                }
                if let Some(fused) = detect_const_or_adr_fusion(insns, idx, blk.end) {
                    match fused {
                        ConstAdrFusion::MoveConst { rd, val, consumed } => {
                            env.cur_idx = idx + consumed - 1;
                            let (s_rd, r_rd) = env.alloc_dst_zr(rd, Reg::Rax, 0);
                            env.a.mov_ri64(r_rd, val);
                            env.commit_dst_zr(rd, s_rd, r_rd);
                            idx += consumed;
                        }
                        ConstAdrFusion::AdrAdd { rd, page, add } => {
                            env.cur_idx = idx + 1;
                            env.emit_adr_with_add(idx, rd, page, add);
                            idx += 2;
                        }
                    }
                    continue;
                }
                if let Some(consumed) =
                    env.try_emit_fused_flag_pair(insns, idx, blk.end, block_insns, next)
                {
                    if consumed == 2 && idx + 2 == blk.end && is_terminator(insns[idx + 1]) {
                        terminated = true;
                        break;
                    }
                    idx += consumed;
                    continue;
                }
                let insn = insns[idx];
                let terminated_here = env.emit_insn(insn, idx, retired_before, block_insns);
                match insn {
                    Insn::Barrier(BarrierKind::DmbFull | BarrierKind::Dsb)
                    | Insn::StoreExclusive {
                        pair: false,
                        exclusive: false,
                        ..
                    } => {}
                    Insn::Cas { .. } | Insn::Atomic { .. } => {
                        env.store_buf_clean = true;
                    }
                    _ if !insn_preserves_clean_store_buf(insn) => {
                        env.store_buf_clean = false;
                    }
                    _ => {}
                }
                if terminated_here {
                    terminated = true;
                    break;
                }
                idx += 1;
            }
            if !terminated {
                env.cache.flush_dirty(env.a);
                let fall_idx = (blk.end < 1024).then_some(blk.end);
                env.emit_edge_to(blk.end - 1, fall_idx, blk.end, block_insns);
            }
        }

        env.next_blk_start = None;
        env.emit_cold_stubs();
        env.emit_epilogue_jump();
        env.emit_rsb_data_slots();

        let (code, relocs) = self.asm.finish_with_relocs();
        Some((code, relocs, self.last_needs_t2))
    }
}

struct T1Env<'a> {
    shadow: bool,
    a: &'a mut Asm,
    stubs: &'a mut Vec<ColdStub>,
    insns: &'a [Insn; 1024],
    cache: RegCache,
    blk_start: usize,
    blk_len: usize,
    has_liveness: bool,
    cur_idx: usize,
    live_after: &'a mut [u32; T1_MAX_INSNS],
    blk_rw: &'a mut [(u32, u32); T1_MAX_INSNS],
    start_idx: usize,
    flags: u8,
    sp_aligned_known: bool,
    store_buf_clean: bool,
    exit_lbl: Label,
    ret_exit_lbl: Label,
    has_ret: bool,
    direct_exits: usize,
    rsb_slots: [Label; T1_MAX_BLOCKS],
    n_rsb_slots: usize,
    blk_labels: [(usize, Label); T1_MAX_BLOCKS],
    n_blks: usize,
    next_blk_start: Option<usize>,
    self_loop_lbl: Option<Label>,
    tramp: T1Trampolines,
}

impl T1Env<'_> {
    #[inline]
    fn user(&self) -> bool {
        self.flags & FLAG_USER != 0
    }

    #[inline]
    fn sp_align(&self) -> bool {
        self.flags & FLAG_SP_ALIGN != 0
    }

    #[inline]
    fn find_block_label(&self, target_idx: usize) -> Option<Label> {
        for &(start, lbl) in &self.blk_labels[..self.n_blks] {
            if start == target_idx {
                return Some(lbl);
            }
        }
        None
    }

    fn emit_prologue(&mut self, promote_slot: Option<usize>) {
        // Zero-prologue persistent T1 frame: `enter_t1` already saved callee-saved
        // registers and pinned `CPU_REG`, `ENTRY_PC_REG`, `COUNTDOWN_REG`,
        // `USER_TLB_REG`, and `SP_REG` once for the entire execution slice.
        if let Some(slot) = promote_slot {
            let stub_lbl = self.a.label();
            let ret_lbl = self.a.label();
            // Wraps mod 256 every 16 hits (16 * 16 == 256); `jit_promote_t1`
            // confirms 16 wraps (256 exact hits) via the exact-tagged hot table.
            self.a.add_mi8(CPU_REG, OFF_T1_HITS + (slot as i32), 16);
            self.a.jcc(Cc::E, stub_lbl);
            self.a.bind(ret_lbl);
            self.stubs.push(ColdStub::Promote {
                lbl: stub_lbl,
                ret_lbl,
            });
        }
    }

    /// Emits a 5-byte direct PC-relative `call rel32` when trampolines live at
    /// `WxArena` offset `0..4096`, falling back to indirect `mov+call` in tests.
    fn emit_call_tramp(&mut self, addr: usize, scratch: Reg) {
        if self.tramp.arena_rx_base != 0 {
            let off = u16::try_from(addr - self.tramp.arena_rx_base)
                .expect("T1 trampoline offset exceeds 4 KiB page");
            self.a.call_tramp(off);
        } else {
            self.a.mov_ri64(scratch, addr as u64);
            self.a.call_reg(scratch);
        }
    }

    /// Emits a 5-byte direct PC-relative `jmp rel32` when trampolines live at
    /// `WxArena` offset `0..4096`, falling back to indirect `mov+jmp` in tests.
    fn emit_jmp_tramp(&mut self, addr: usize, scratch: Reg) {
        if self.tramp.arena_rx_base != 0 {
            let off = u16::try_from(addr - self.tramp.arena_rx_base)
                .expect("T1 trampoline offset exceeds 4 KiB page");
            self.a.jmp_tramp(off);
        } else {
            self.a.mov_ri64(scratch, addr as u64);
            self.a.jmp_reg(scratch);
        }
    }

    /// Tiny jump into the permanent shared epilogue trampoline.
    fn emit_epilogue_jump(&mut self) {
        self.a.bind(self.exit_lbl);
        if self.shadow {
            self.a.sub_rr(false, COUNTDOWN_REG, Reg::Rcx);
            self.a.mov_mr(true, CPU_REG, OFF_PC, Reg::Rax);
            self.a.mov_mr(false, CPU_REG, OFF_COUNTDOWN, COUNTDOWN_REG);
            self.a.mov_mr(true, CPU_REG, OFF_SP, SP_REG);
            self.a.mov_rr(true, Reg::Rax, Reg::Rdx);
            self.a.ret();
            return;
        }
        self.a.mov_ri32(Reg::Rsi, self.flags as u32);
        self.emit_jmp_tramp(self.tramp.epilogue, Reg::Rdi);

        if self.has_ret {
            self.a.bind(self.ret_exit_lbl);
            self.a.mov_ri32(Reg::Rsi, self.flags as u32);
            self.emit_jmp_tramp(self.tramp.epilogue_ret, Reg::Rdi);
        }
    }

    /// Emits trailing 4-byte-aligned `u32::MAX` slots for `BL`/`BLR` RSB pushes.
    fn emit_rsb_data_slots(&mut self) {
        if self.n_rsb_slots == 0 {
            return;
        }
        self.a.align(4);
        for i in 0..self.n_rsb_slots {
            self.a.bind(self.rsb_slots[i]);
            self.a.emit_u32(u32::MAX);
        }
    }

    /// Pushes `(ret_va, want_meta, ret_rx_off)` onto the per-vCPU Software RSB.
    /// Expects `rdx = ret_va` and register cache already flushed. Preserves `rdx`.
    fn emit_rsb_push(&mut self) {
        if self.tramp.rsb_patch == 0 || self.n_rsb_slots >= T1_MAX_BLOCKS {
            return;
        }
        let slot_lbl = self.a.label();
        self.rsb_slots[self.n_rsb_slots] = slot_lbl;
        self.n_rsb_slots += 1;

        let patch_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.a.mov_rm_rip32(Reg::Rcx, slot_lbl);
        self.a.cmp_ri(false, Reg::Rcx, -1);
        self.a.jcc(Cc::E, patch_lbl);
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::RsbPatch {
            lbl: patch_lbl,
            merge: merge_lbl,
            slot_lbl,
        });

        // Advance `rsb_top = (top + 1) & (RSB_SLOTS - 1)` and store entry at `top`.
        self.a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_RSB_TOP);
        self.a.lea(Reg::Rsi, Reg::Rdi, 1);
        self.a.and_ri(false, Reg::Rsi, (RSB_SLOTS - 1) as i32);
        self.a.mov_mr(false, CPU_REG, OFF_RSB_TOP, Reg::Rsi);

        self.a.shl_ri(false, Reg::Rdi, 4);
        self.a.lea_sib(Reg::Rsi, CPU_REG, Reg::Rdi, 1, OFF_RSB);
        self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rdx);
        self.a.mov_mr(false, Reg::Rsi, 12, Reg::Rcx);

        self.a.mov_rm(false, Reg::Rdi, CPU_REG, OFF_L1_EPOCH);
        self.a.or_ri(false, Reg::Rdi, self.flags as i32);
        self.a.xor_rr(false, Reg::Rax, Reg::Rax);
        self.a.cmp_ri(false, Reg::Rcx, -1);
        self.a.cmov(false, Cc::E, Reg::Rdi, Reg::Rax);
        self.a.mov_mr(false, Reg::Rsi, 8, Reg::Rdi);
    }

    #[inline]
    fn emit_insn_pc(&mut self, dst: Reg, idx: usize) {
        let delta = ((idx as i64) - (self.start_idx as i64)) * 4;
        if delta == 0 {
            self.a.mov_rr(true, dst, ENTRY_PC_REG);
        } else {
            self.a.lea(dst, ENTRY_PC_REG, delta as i32);
        }
    }

    #[inline]
    fn emit_pc_offset(&mut self, dst: Reg, idx: usize, offset: i32) {
        let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
        if delta == 0 {
            self.a.mov_rr(true, dst, ENTRY_PC_REG);
        } else if delta >= i32::MIN as i64 && delta <= i32::MAX as i64 {
            self.a.lea(dst, ENTRY_PC_REG, delta as i32);
        } else {
            self.a.mov_ri64(dst, delta as u64);
            self.a.add_rr(true, dst, ENTRY_PC_REG);
        }
    }

    #[inline]
    fn cur_live_and_next(&self) -> (u32, usize) {
        if !self.has_liveness {
            // Treat all registers as live with empty lookahead slice -> falls back to LRU.
            return (u32::MAX, self.blk_len);
        }
        let rel = self.cur_idx - self.blk_start;
        (self.live_after[rel], rel + 1)
    }

    /// Returns `(slot_mask, host_reg)` for guest GPR `r` (31 = XZR), loading into
    /// `CACHE_REGS` or `scratch` directly without an extra register-to-register copy.
    fn read_zr_reg(&mut self, r: u8, scratch: Reg, avoid_mask: u8) -> (u8, Reg) {
        if r == 31 {
            self.a.mov_ri64(scratch, 0);
            return (0, scratch);
        }
        if let Some(i) = self.cache.find(r) {
            self.cache.tick = self.cache.tick.wrapping_add(1);
            self.cache.slots[i].age = self.cache.tick;
            return (1u8 << i, CACHE_REGS[i]);
        }
        let (live, next_rel) = self.cur_live_and_next();
        if self.cache.should_bypass(r, avoid_mask, live) {
            self.a.mov_rm(true, scratch, CPU_REG, gpr_off(r));
            (0, scratch)
        } else {
            let (i, h) = self.cache.get(
                self.a,
                r,
                avoid_mask,
                live,
                &self.blk_rw[..self.blk_len],
                next_rel,
            );
            (1u8 << i, h)
        }
    }

    /// Returns `(slot_mask, host_reg)` for guest GPR `r` (31 = SP -> `SP_REG`).
    fn read_sp_reg(&mut self, r: u8, scratch: Reg, avoid_mask: u8) -> (u8, Reg) {
        if r == 31 {
            return (0, SP_REG);
        }
        self.read_zr_reg(r, scratch, avoid_mask)
    }

    /// Allocates a destination host register for `rd < 31` directly in `CACHE_REGS`
    /// (or returns `(None, scratch)` when bypassing a dead write).
    fn alloc_dst_zr(&mut self, rd: u8, scratch: Reg, avoid_mask: u8) -> (Option<usize>, Reg) {
        if rd >= 31 {
            return (None, scratch);
        }
        if let Some(i) = self.cache.find(rd) {
            self.cache.tick = self.cache.tick.wrapping_add(1);
            self.cache.slots[i].age = self.cache.tick;
            return (Some(i), CACHE_REGS[i]);
        }
        let (live, next_rel) = self.cur_live_and_next();
        if self.cache.should_bypass(rd, avoid_mask, live) {
            (None, scratch)
        } else {
            let i = self.cache.alloc_slot(
                self.a,
                rd,
                avoid_mask,
                live,
                &self.blk_rw[..self.blk_len],
                next_rel,
            );
            (Some(i), CACHE_REGS[i])
        }
    }

    #[inline]
    fn commit_dst_zr(&mut self, rd: u8, slot: Option<usize>, reg: Reg) {
        if rd >= 31 {
            return;
        }
        if let Some(i) = slot {
            self.cache.slots[i].dirty = true;
        } else {
            self.a.mov_mr(true, CPU_REG, gpr_off(rd), reg);
        }
    }

    fn read_zr_into(&mut self, r: u8, dst: Reg, avoid: Option<usize>) {
        let avoid_mask = avoid.map_or(0, |i| 1u8 << i);
        let (_, h) = self.read_zr_reg(r, dst, avoid_mask);
        if h != dst {
            self.a.mov_rr(true, dst, h);
        }
    }

    fn read_sp_into(&mut self, r: u8, dst: Reg, avoid: Option<usize>) {
        if r == 31 {
            self.a.mov_rr(true, dst, SP_REG);
            return;
        }
        self.read_zr_into(r, dst, avoid);
    }

    #[inline]
    fn write_zr(&mut self, rd: u8, src: Reg) {
        if rd < 31 {
            let (live, next_rel) = self.cur_live_and_next();
            self.cache.set(
                self.a,
                rd,
                src,
                live,
                &self.blk_rw[..self.blk_len],
                next_rel,
            );
        }
    }

    #[inline]
    fn write_sp(&mut self, rd: u8, src: Reg) {
        if rd == 31 {
            self.sp_aligned_known = false;
            self.a.mov_rr(true, SP_REG, src);
            return;
        }
        let (live, next_rel) = self.cur_live_and_next();
        self.cache.set(
            self.a,
            rd,
            src,
            live,
            &self.blk_rw[..self.blk_len],
            next_rel,
        );
    }

    /// Loads guest GPR `r` (31 = XZR -> 0) into `dst` without allocating or
    /// mutating `self.cache`, keeping `self.cache` identical across cold-miss
    /// and fast-path merge points.
    fn load_gpr_no_alloc(&mut self, r: u8, dst: Reg) {
        if r == 31 {
            self.a.mov_ri64(dst, 0);
        } else if let Some(i) = self.cache.find(r) {
            self.a.mov_rr(true, dst, CACHE_REGS[i]);
        } else {
            self.a.mov_rm(true, dst, CPU_REG, gpr_off(r));
        }
    }

    fn push_cold_exit(&mut self, idx: usize, extra_retired: i64, code: u64) -> Label {
        let lbl = self.a.label();
        self.stubs.push(ColdStub::Exit {
            lbl,
            idx,
            extra_retired,
            code,
            cache: self.cache,
        });
        lbl
    }

    /// Emits an inline TLB/code-epoch (and optional `pending_tlb_ack`) staleness
    /// check for T1 `DSB`/`ISB`. On mismatch, calls `sync_tlb` out-of-line and
    /// merges back inline if only `pending_tlb_ack` drained (or chains `JitL1`
    /// at `idx + 1` on local invalidation).
    fn emit_sync_epochs(&mut self, idx: usize, retired_before: i64, check_pending: bool) {
        let stale_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CPU_TLB_EPOCH);
        self.a.mov_rm(true, Reg::Rdx, CPU_REG, OFF_BOARD_PTR);
        self.a.cmp_rm(true, Reg::Rax, Reg::Rdx, OFF_BOARD_TLB_EPOCH);
        self.a.jcc(Cc::Ne, stale_lbl);
        self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CPU_CODE_EPOCH);
        self.a
            .mov_rm(true, Reg::Rcx, CPU_REG, OFF_RAM_CODE_EPOCH_PTR);
        self.a.cmp_rm(true, Reg::Rax, Reg::Rcx, 0);
        self.a.jcc(Cc::Ne, stale_lbl);
        if check_pending {
            self.a
                .mov_rm(true, Reg::Rax, CPU_REG, OFF_CPU_PENDING_TLB_ACK);
            self.a.test_rr(true, Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, stale_lbl);
        }
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::SyncEpochsMiss {
            lbl: stale_lbl,
            merge: merge_lbl,
            idx,
            retired_before,
            cache: self.cache,
        });
    }

    /// Exits immediately at `idx + 1` with `EXIT_IRQ_YIELD` if `new_daif_reg`
    /// has unmasked `I` (bit 1 == 0) while `cpu.irq != 0`.
    fn emit_irq_unmask_exit(&mut self, new_daif_reg: Reg, idx: usize, retired_before: i64) {
        let done_lbl = self.a.label();
        self.a.test_ri(false, new_daif_reg, 2);
        self.a.jcc(Cc::Ne, done_lbl);
        self.a.movzx_rm8(Reg::Rcx, CPU_REG, OFF_CPU_IRQ);
        self.a.test_rr(false, Reg::Rcx, Reg::Rcx);
        let deliver_lbl = self.push_cold_exit(idx + 1, retired_before + 1, EXIT_IRQ_YIELD);
        self.a.jcc(Cc::Ne, deliver_lbl);
        self.a.bind(done_lbl);
    }

    /// Emits alignment check, inline write-TLB probe (`host` -> `Reg::Rsi`),
    /// and asymmetric Dekker LSE entry (`lse_slot` -> `Reg::Rdi`), returning
    /// `(miss_lbl, clear_miss_lbl)` with `Reg::Rdx = va` intact for cold-stub
    /// slow-path completion.
    fn emit_lse_enter(
        &mut self,
        rn: u8,
        size: u8,
        idx: usize,
        retired_before: i64,
    ) -> (Label, Label) {
        self.emit_base(rn, Reg::Rdx, idx, retired_before);
        let bytes = 1i64 << size;
        if size >= 1 {
            let unalign_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
            self.a.test_ri(false, Reg::Rdx, (bytes - 1) as i32);
            self.a.jcc(Cc::Ne, unalign_lbl);
        }
        let miss_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, 1, Access::Write, self.user(), miss_lbl);
        self.a.mov_rm(true, Reg::Rdi, CPU_REG, OFF_LSE_SLOT);
        let skip_enter = self.a.label();
        self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.a.jcc(Cc::E, skip_enter);
        self.a.mov_ri64(Reg::Rax, u64::MAX);
        self.a.xchg_mr_size(3, Reg::Rdi, 0, Reg::Rax);
        self.a.bind(skip_enter);
        let clear_miss = self.a.label();
        self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_EXCL_ACTIVE_PTR);
        self.a.mov_rm(true, Reg::Rax, Reg::Rax, 0);
        self.a.test_rr(true, Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, clear_miss);
        (miss_lbl, clear_miss)
    }

    /// Clears `lse_slot` (in `Reg::Rdi`) on exit from an inline LSE fast path.
    fn emit_lse_exit(&mut self) {
        let skip_exit = self.a.label();
        self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.a.jcc(Cc::E, skip_exit);
        self.a.mov_mi64_zero(Reg::Rdi, 0);
        self.a.bind(skip_exit);
    }

    fn emit_base(&mut self, rn: u8, dst: Reg, idx: usize, retired_before: i64) {
        self.read_sp_into(rn, dst, None);
        if rn == 31 && self.sp_align() && !self.sp_aligned_known {
            let stub_lbl = self.push_cold_exit(idx, retired_before + 1, EXIT_SP_ALIGN);
            self.a.test_ri(false, dst, 15);
            self.a.jcc(Cc::Ne, stub_lbl);
            self.sp_aligned_known = true;
        }
    }

    fn emit_pack_eflags(&mut self, kind: FlagsKind) {
        match kind {
            FlagsKind::Logic => {
                self.a.setcc(Cc::S, Reg::Rax);
                self.a.setcc(Cc::E, Reg::Rcx);
                self.a.movzx_rr8(Reg::Rax, Reg::Rax);
                self.a.movzx_rr8(Reg::Rcx, Reg::Rcx);
                self.a.shl_ri(false, Reg::Rax, 3);
                self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 4, 0);
                self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
            }
            FlagsKind::Sub | FlagsKind::Add => {
                self.a.setcc(Cc::S, Reg::Rax);
                self.a.setcc(Cc::E, Reg::Rcx);
                let carry_cc = if matches!(kind, FlagsKind::Sub) {
                    Cc::Ae
                } else {
                    Cc::B
                };
                self.a.setcc(carry_cc, Reg::Rdx);
                self.a.setcc(Cc::O, Reg::Rsi);
                self.a.movzx_rr8(Reg::Rax, Reg::Rax);
                self.a.movzx_rr8(Reg::Rcx, Reg::Rcx);
                self.a.movzx_rr8(Reg::Rdx, Reg::Rdx);
                self.a.movzx_rr8(Reg::Rsi, Reg::Rsi);
                self.a.shl_ri(false, Reg::Rax, 3);
                self.a.lea_sib(Reg::Rcx, Reg::Rsi, Reg::Rcx, 4, 0);
                self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rdx, 2, 0);
                self.a.or_rr(false, Reg::Rax, Reg::Rcx);
                self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
            }
        }
    }

    fn direct_cc(kind: FlagsKind, cond: u8) -> Option<Cc> {
        match kind {
            FlagsKind::Sub => Some(match cond & 15 {
                0 => Cc::E,
                1 => Cc::Ne,
                2 => Cc::Ae,
                3 => Cc::B,
                4 => Cc::S,
                5 => Cc::Ns,
                6 => Cc::O,
                7 => Cc::No,
                8 => Cc::A,
                9 => Cc::Be,
                10 => Cc::Ge,
                11 => Cc::L,
                12 => Cc::G,
                13 => Cc::Le,
                _ => return None,
            }),
            FlagsKind::Logic => match cond & 15 {
                0 => Some(Cc::E),
                1 => Some(Cc::Ne),
                4 | 11 => Some(Cc::S),
                5 | 10 => Some(Cc::Ns),
                12 => Some(Cc::G),
                13 => Some(Cc::Le),
                _ => None,
            },
            FlagsKind::Add => match cond & 15 {
                0 => Some(Cc::E),
                1 => Some(Cc::Ne),
                2 => Some(Cc::B),
                3 => Some(Cc::Ae),
                4 => Some(Cc::S),
                5 => Some(Cc::Ns),
                6 => Some(Cc::O),
                7 => Some(Cc::No),
                10 => Some(Cc::Ge),
                11 => Some(Cc::L),
                12 => Some(Cc::G),
                13 => Some(Cc::Le),
                _ => None,
            },
        }
    }

    fn try_emit_fused_flag_pair(
        &mut self,
        insns: &[Insn; 1024],
        idx: usize,
        blk_end: usize,
        block_insns: i64,
        next: Option<Insn>,
    ) -> Option<usize> {
        let Insn::BranchCond { offset, cond } = next? else {
            return None;
        };
        if (cond & 15) >= 14 {
            return None;
        }
        let kind = match insns[idx] {
            Insn::AddSubImm {
                flags: true, sub, ..
            }
            | Insn::AddSubShift {
                flags: true, sub, ..
            }
            | Insn::AddSubExtend {
                flags: true, sub, ..
            } => {
                if sub {
                    FlagsKind::Sub
                } else {
                    FlagsKind::Add
                }
            }
            Insn::LogicImm { flags: true, .. } | Insn::LogicReg { flags: true, .. } => {
                FlagsKind::Logic
            }
            _ => return None,
        };
        let cc = Self::direct_cc(kind, cond)?;

        let br_idx = idx + 1;
        let taken_idx = page_target_idx(br_idx, offset);
        let fall_idx = (blk_end < 1024).then_some(blk_end);
        // Only elide `NZCV` packing on strictly forward intra-region edges so
        // `countdown <= 0` backedge yields and region exits always expose exact
        // architectural `cpu.nzcv` to `Cpu::poll()` / IRQs / KVM shadow exits.
        let taken_kills = taken_idx.is_some_and(|t| {
            t > br_idx && self.find_block_label(t).is_some() && target_kills_nzcv(insns, t)
        });
        let fall_kills = fall_idx
            .is_some_and(|f| self.find_block_label(f).is_some() && target_kills_nzcv(insns, f));

        // Exact-fit self-loop: invert loop-exit branch into an out-of-line
        // `SelfLoopExit` stub so the hot backedge falls straight through into
        // `sub ebx, N; jg self_lbl` (single taken branch per iteration!).
        if let Some(self_lbl) = self.self_loop_lbl
            && taken_idx == Some(self.blk_start)
        {
            self.emit_flag_producer_raw(insns[idx]);
            let exit_lbl = self.push_self_loop_exit(
                fall_idx,
                blk_end,
                block_insns,
                (!fall_kills).then_some(kind),
            );
            self.a.jcc(cc.invert(), exit_lbl);
            if !taken_kills {
                self.emit_pack_eflags(kind);
            }
            self.emit_self_loop_backedge(self_lbl, block_insns);
            return Some(2);
        }

        // Pure flag-setter (`CMP`/`CMN`/`TST`, `rd == 31`) with both targets
        // killing `NZCV`: flush dirty regs before the compare so `emit_cond_branch_layout`
        // can share `sub ebx, N`, keep `cmp+jcc` macro-fused, and fall straight
        // through into `next_blk_start` with zero unconditional `jmp`!
        let rd_is_zr = match insns[idx] {
            Insn::AddSubImm { rd, .. }
            | Insn::AddSubShift { rd, .. }
            | Insn::AddSubExtend { rd, .. }
            | Insn::LogicImm { rd, .. }
            | Insn::LogicReg { rd, .. } => rd == 31,
            _ => false,
        };
        if rd_is_zr && taken_kills && fall_kills {
            self.cache.flush_dirty(self.a);
            let producer = insns[idx];
            self.emit_cond_branch_layout(br_idx, offset, block_insns, |env| {
                env.emit_flag_producer_raw(producer);
                cc
            });
            return Some(2);
        }

        self.emit_flag_producer_raw(insns[idx]);

        let taken_lbl = self.a.label();
        self.a.jcc(cc, taken_lbl);

        // Not-taken (fallthrough) edge (not adjacent to `next_blk_start` because `taken_lbl` follows!).
        let saved_next = self.next_blk_start.take();
        let saved_cache = self.cache;
        if !fall_kills {
            self.emit_pack_eflags(kind);
        }
        self.cache.flush_dirty(self.a);
        self.emit_edge_to(br_idx, fall_idx, blk_end, block_insns);

        // Taken edge (now at the very end of the block, so may fall through to `next_blk_start`).
        self.a.bind(taken_lbl);
        self.next_blk_start = saved_next;
        self.cache = saved_cache;
        if !taken_kills {
            self.emit_pack_eflags(kind);
        }
        self.cache.flush_dirty(self.a);
        self.emit_branch_edge(br_idx, offset, block_insns);

        Some(2)
    }

    fn emit_flag_producer_raw(&mut self, insn: Insn) {
        match insn {
            Insn::AddSubImm {
                wide,
                sub,
                rd,
                rn,
                imm,
                ..
            } => {
                if rd == 31 && sub {
                    let (_, r_rn) = self.read_sp_reg(rn, Reg::Rax, 0);
                    self.a.cmp_ri(wide, r_rn, imm as i32);
                } else if rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    if sub {
                        self.a.sub_ri(wide, r_rn, imm as i32);
                    } else {
                        self.a.add_ri(wide, r_rn, imm as i32);
                    }
                    let slot = (b_rn != 0).then(|| b_rn.trailing_zeros() as usize);
                    self.commit_dst_zr(rd, slot, r_rn);
                } else {
                    self.read_sp_into(rn, Reg::Rax, None);
                    if sub {
                        self.a.sub_ri(wide, Reg::Rax, imm as i32);
                    } else {
                        self.a.add_ri(wide, Reg::Rax, imm as i32);
                    }
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::AddSubShift {
                wide,
                sub,
                rd,
                rn,
                rm,
                shift,
                amount,
                ..
            } => {
                if amount == 0 && rd == 31 && sub {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.cmp_rr(wide, r_rn, r_rm);
                } else if amount == 0 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    if sub {
                        self.a.sub_rr(wide, r_rn, r_rm);
                    } else {
                        self.a.add_rr(wide, r_rn, r_rm);
                    }
                    let slot = (b_rn != 0).then(|| b_rn.trailing_zeros() as usize);
                    self.commit_dst_zr(rd, slot, r_rn);
                } else {
                    self.read_zr_into(rn, Reg::Rax, None);
                    self.read_zr_into(rm, Reg::Rcx, None);
                    self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                    if rd == 31 && sub {
                        self.a.cmp_rr(wide, Reg::Rax, Reg::Rcx);
                    } else {
                        if sub {
                            self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                        } else {
                            self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                        }
                        if rd < 31 {
                            self.write_zr(rd, Reg::Rax);
                        }
                    }
                }
            }
            Insn::AddSubExtend {
                wide,
                sub,
                rd,
                rn,
                rm,
                option,
                amount,
                ..
            } => {
                self.read_sp_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_extend_reg(Reg::Rcx, option, amount);
                if rd == 31 && sub {
                    self.a.cmp_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    if sub {
                        self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                    } else {
                        self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                    }
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::LogicImm {
                wide,
                op,
                rd,
                rn,
                imm,
                ..
            } => {
                let fits_i32 =
                    !wide || ((imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64);
                if fits_i32 && rd == 31 && op == Logic::And {
                    let (_, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    self.a.test_ri(wide, r_rn, imm as i32);
                } else {
                    self.read_zr_into(rn, Reg::Rax, None);
                    self.emit_logic_imm_op(wide, op, Reg::Rax, imm, rd == 31);
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::LogicReg {
                wide,
                op,
                invert,
                rd,
                rn,
                rm,
                shift,
                amount,
                ..
            } => {
                if amount == 0 && !invert && rd == 31 && op == Logic::And {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.test_rr(wide, r_rn, r_rm);
                } else if amount == 0 && invert && op == Logic::And {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                    self.a.andn(wide, r_rd, r_rm, r_rn);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                } else {
                    self.read_zr_into(rn, Reg::Rax, None);
                    self.read_zr_into(rm, Reg::Rcx, None);
                    self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                    if invert {
                        self.a.not(wide, Reg::Rcx);
                    }
                    if rd == 31 && op == Logic::And {
                        self.a.test_rr(wide, Reg::Rax, Reg::Rcx);
                    } else {
                        match op {
                            Logic::And => self.a.and_rr(wide, Reg::Rax, Reg::Rcx),
                            Logic::Orr => self.a.or_rr(wide, Reg::Rax, Reg::Rcx),
                            Logic::Eor => self.a.xor_rr(wide, Reg::Rax, Reg::Rcx),
                        }
                        if rd < 31 {
                            self.write_zr(rd, Reg::Rax);
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_logic_imm_op(&mut self, wide: bool, op: Logic, dst: Reg, imm: u64, test_only: bool) {
        let fits_i32 = if wide {
            (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64
        } else {
            true
        };
        if fits_i32 {
            let imm32 = imm as i32;
            if test_only && op == Logic::And {
                self.a.test_ri(wide, dst, imm32);
            } else {
                match op {
                    Logic::And => self.a.and_ri(wide, dst, imm32),
                    Logic::Orr => self.a.or_ri(wide, dst, imm32),
                    Logic::Eor => self.a.xor_ri(wide, dst, imm32),
                }
            }
        } else {
            self.a.mov_ri64(Reg::Rcx, imm);
            if test_only && op == Logic::And {
                self.a.test_rr(wide, dst, Reg::Rcx);
            } else {
                match op {
                    Logic::And => self.a.and_rr(wide, dst, Reg::Rcx),
                    Logic::Orr => self.a.or_rr(wide, dst, Reg::Rcx),
                    Logic::Eor => self.a.xor_rr(wide, dst, Reg::Rcx),
                }
            }
        }
    }

    fn emit_shift_imm(&mut self, reg: Reg, shift: Shift, amount: u8, wide: bool) {
        if amount == 0 {
            if !wide {
                self.a.mov_rr(false, reg, reg);
            }
            return;
        }
        match shift {
            Shift::Lsl => self.a.shl_ri(wide, reg, amount),
            Shift::Lsr => self.a.shr_ri(wide, reg, amount),
            Shift::Asr => self.a.sar_ri(wide, reg, amount),
            Shift::Ror => self.a.ror_ri(wide, reg, amount),
        }
    }

    fn emit_extend_reg(&mut self, reg: Reg, option: u8, amount: u8) {
        let signed = option & 4 != 0;
        match (signed, option & 3) {
            (false, 0) => self.a.movzx_rr8(reg, reg),
            (false, 1) => self.a.movzx_rr16(reg, reg),
            (false, 2) => self.a.mov_rr(false, reg, reg),
            (true, 0) => self.a.movsx_rr8(true, reg, reg),
            (true, 1) => self.a.movsx_rr16(true, reg, reg),
            (true, 2) => self.a.movsxd_rr32(reg, reg),
            _ => {}
        }
        if amount > 0 {
            self.a.shl_ri(true, reg, amount);
        }
    }

    fn emit_nzcv_jcc(&mut self, cond: u8, invert: bool, target: Label) {
        let c = cond & 15;
        if c >= 14 {
            if !invert {
                self.a.jmp(target);
            }
            return;
        }
        self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_NZCV);
        let cc = match c {
            0..=7 => {
                let mask = [4i32, 2, 8, 1][(c >> 1) as usize];
                self.a.test_ri(false, Reg::Rax, mask);
                if c & 1 == 0 { Cc::Ne } else { Cc::E }
            }
            8 | 9 => {
                self.a.and_ri(false, Reg::Rax, 6);
                self.a.cmp_ri(false, Reg::Rax, 2);
                if c == 8 { Cc::E } else { Cc::Ne }
            }
            10..=13 => {
                self.a.mov_rr(false, Reg::Rcx, Reg::Rax);
                self.a.shr_ri(false, Reg::Rcx, 3);
                self.a.xor_rr(false, Reg::Rcx, Reg::Rax);
                self.a.and_ri(false, Reg::Rcx, 1);
                if c >= 12 {
                    self.a.and_ri(false, Reg::Rax, 4);
                    self.a.or_rr(false, Reg::Rcx, Reg::Rax);
                }
                self.a.test_rr(false, Reg::Rcx, Reg::Rcx);
                if c & 1 == 0 { Cc::E } else { Cc::Ne }
            }
            _ => unreachable!(),
        };
        let cc = if invert { cc.invert() } else { cc };
        self.a.jcc(cc, target);
    }

    fn emit_nzcv_test(&mut self, cond: u8) -> Cc {
        let c = cond & 15;
        self.a.movzx_rm8(Reg::Rsi, CPU_REG, OFF_NZCV);
        match c {
            0..=7 => {
                let mask = [4i32, 2, 8, 1][(c >> 1) as usize];
                self.a.test_ri(false, Reg::Rsi, mask);
                if c & 1 == 0 { Cc::Ne } else { Cc::E }
            }
            8 | 9 => {
                self.a.and_ri(false, Reg::Rsi, 6);
                self.a.cmp_ri(false, Reg::Rsi, 2);
                if c == 8 { Cc::E } else { Cc::Ne }
            }
            10..=13 => {
                self.a.mov_rr(false, Reg::Rdi, Reg::Rsi);
                self.a.shr_ri(false, Reg::Rdi, 3);
                self.a.xor_rr(false, Reg::Rdi, Reg::Rsi);
                self.a.and_ri(false, Reg::Rdi, 1);
                if c >= 12 {
                    self.a.and_ri(false, Reg::Rsi, 4);
                    self.a.or_rr(false, Reg::Rdi, Reg::Rsi);
                }
                self.a.test_rr(false, Reg::Rdi, Reg::Rdi);
                if c & 1 == 0 { Cc::E } else { Cc::Ne }
            }
            _ => unreachable!(),
        }
    }

    /// Allocates a `ColdStub::DirectExit` targeting `target_idx`, returning its
    /// label without emitting a jump.
    fn try_alloc_direct_exit(&mut self, target_idx: usize, block_insns: i64) -> Option<Label> {
        if self.tramp.link_direct_t1 == 0
            || self.direct_exits >= T1_MAX_DIRECT_EXITS
            || !super::is_lifted(self.insns[target_idx], self.flags)
        {
            return None;
        }
        self.direct_exits += 1;
        let lbl = self.a.label();
        self.stubs.push(ColdStub::DirectExit {
            lbl,
            target_idx,
            block_insns,
        });
        Some(lbl)
    }

    /// Emits an edge from `src_idx` to an intra-page target `target_idx` (or
    /// region exit to `next_pc_idx` if `target_idx` is outside the region).
    fn try_emit_direct_exit(&mut self, target_idx: usize, block_insns: i64) -> bool {
        if let Some(lbl) = self.try_alloc_direct_exit(target_idx, block_insns) {
            self.a.jmp(lbl);
            true
        } else {
            false
        }
    }

    /// Pushes an out-of-line `ColdStub::SelfLoopExit` for a conditional self-loop
    /// exit edge, keeping dirty-register flushes completely out of the hot loop.
    fn push_self_loop_exit(
        &mut self,
        fall_idx: Option<usize>,
        next_pc_idx: usize,
        block_insns: i64,
        pack_flags: Option<FlagsKind>,
    ) -> Label {
        let intra_lbl = fall_idx.and_then(|t| self.find_block_label(t));
        let direct_lbl = if intra_lbl.is_none() {
            fall_idx.and_then(|t| self.try_alloc_direct_exit(t, block_insns))
        } else {
            None
        };
        let lbl = self.a.label();
        self.stubs.push(ColdStub::SelfLoopExit {
            lbl,
            next_pc_idx,
            block_insns,
            cache: self.cache,
            pack_flags,
            intra_lbl,
            direct_lbl,
        });
        lbl
    }

    /// Emits an already-flushed conditional branch with BTB/L1i-friendly layout:
    /// when fall-through (`br_idx + 1`) is the immediately following block
    /// (`self.next_blk_start`) and the taken edge is a forward intra-region
    /// block, shares `sub ebx, block_insns` across both edges, preserves
    /// `cmp`/`test` + `jcc` macro-fusion, and falls straight through into
    /// `next_blk_start` with zero unconditional `jmp`.
    fn emit_cond_branch_layout(
        &mut self,
        br_idx: usize,
        offset: i32,
        block_insns: i64,
        emit_test: impl FnOnce(&mut Self) -> Cc,
    ) {
        let fall_idx = (br_idx + 1 < 1024).then_some(br_idx + 1);
        let taken_idx = page_target_idx(br_idx, offset);
        if fall_idx.is_some()
            && fall_idx == self.next_blk_start
            && let Some(t) = taken_idx
            && let Some(taken_lbl) = self.find_block_label(t)
        {
            if t > br_idx {
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                let cc = emit_test(self);
                self.a.jcc(cc, taken_lbl);
            } else {
                // Multi-block loop backedge: invert loop-exit with a 2-byte
                // `jcc_short` so the hot backedge falls straight into
                // `sub ebx, N; jg rel8` (single taken branch, zero extra test)
                // and loop exit falls straight through into `next_blk_start`.
                let exit_lbl = self.a.label();
                let cc = emit_test(self);
                self.a.jcc_short(cc.invert(), exit_lbl);
                let yield_lbl = self.push_clean_cold_exit(t, 0, EXIT_CONTINUE);
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                self.a.jcc(Cc::G, taken_lbl);
                self.a.jmp(yield_lbl);
                self.a.bind(exit_lbl);
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
            }
            return;
        }
        let cc = emit_test(self);
        let taken_lbl = self.a.label();
        self.a.jcc(cc, taken_lbl);
        let saved_next = self.next_blk_start.take();
        self.emit_edge_to(br_idx, fall_idx, br_idx + 1, block_insns);
        self.a.bind(taken_lbl);
        self.next_blk_start = saved_next;
        self.emit_branch_edge(br_idx, offset, block_insns);
    }

    fn push_clean_cold_exit(&mut self, idx: usize, extra_retired: i64, code: u64) -> Label {
        let lbl = self.a.label();
        self.stubs.push(ColdStub::Exit {
            lbl,
            idx,
            extra_retired,
            code,
            cache: RegCache::with_cap(self.cache.cap()),
        });
        lbl
    }

    fn emit_self_loop_backedge(&mut self, self_lbl: Label, block_insns: i64) {
        let yield_lbl = self.push_cold_exit(self.blk_start, 0, EXIT_CONTINUE);
        self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
        self.a.jcc(Cc::G, self_lbl);
        self.a.jmp(yield_lbl);
    }

    fn emit_edge_to(
        &mut self,
        src_idx: usize,
        target_idx: Option<usize>,
        next_pc_idx: usize,
        block_insns: i64,
    ) {
        if let Some(t) = target_idx {
            if let Some(lbl) = self.find_block_label(t) {
                self.emit_intra_region_jump(src_idx, t, lbl, block_insns);
                return;
            }
            if self.try_emit_direct_exit(t, block_insns) {
                return;
            }
        }
        self.emit_insn_pc(Reg::Rax, next_pc_idx);
        self.a.mov_ri64(Reg::Rcx, block_insns as u64);
        self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
        self.a.jmp(self.exit_lbl);
    }

    /// Emits an edge for a relative branch at `src_idx` with byte `offset`.
    fn emit_branch_edge(&mut self, src_idx: usize, offset: i32, block_insns: i64) {
        if let Some(t) = page_target_idx(src_idx, offset) {
            if let Some(lbl) = self.find_block_label(t) {
                self.emit_intra_region_jump(src_idx, t, lbl, block_insns);
                return;
            }
            if self.try_emit_direct_exit(t, block_insns) {
                return;
            }
        }
        self.emit_pc_offset(Reg::Rax, src_idx, offset);
        self.a.mov_ri64(Reg::Rcx, block_insns as u64);
        self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
        self.a.jmp(self.exit_lbl);
    }

    /// Decrements `countdown` and jumps to intra-region `lbl`, yielding to the
    /// epilogue via an out-of-line cold stub when `countdown <= 0` on a backward
    /// edge, or falling straight through when `target_idx == self.next_blk_start`.
    fn emit_intra_region_jump(
        &mut self,
        src_idx: usize,
        target_idx: usize,
        lbl: Label,
        block_insns: i64,
    ) {
        self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
        if target_idx <= src_idx {
            let yield_lbl = self.push_clean_cold_exit(target_idx, 0, EXIT_CONTINUE);
            self.a.jcc(Cc::G, lbl);
            self.a.jmp(yield_lbl);
        } else if Some(target_idx) != self.next_blk_start {
            self.a.jmp(lbl);
        }
    }

    /// Inline single-branch software TLB probe. Clobbers `rcx`, `rdi`.
    fn emit_tlb_probe(
        &mut self,
        va_reg: Reg,
        host_dst: Reg,
        bytes: i64,
        access: Access,
        user: bool,
        miss_lbl: Label,
    ) {
        if self.shadow {
            // r13 holds the aligned 64 TiB ARM window base.
            // The full span must fit in one page so only its first access can
            // fault. r15 holds the exact cold continuation for that access.
            use crate::cpu::kvm::WRITE;
            self.a.mov_rr(true, host_dst, va_reg);
            self.a.sub_rr(true, host_dst, SHADOW_BASE_REG);
            self.a.mov_rr(true, Reg::Rcx, host_dst);
            self.a.shr_ri(true, Reg::Rcx, 46);
            self.a.jcc(Cc::Ne, miss_lbl);
            if bytes > 1 {
                self.a.mov_rr(false, Reg::Rcx, host_dst);
                self.a.and_ri(false, Reg::Rcx, 4095);
                self.a.cmp_ri(false, Reg::Rcx, 4096 - bytes as i32);
                self.a.jcc(Cc::A, miss_lbl);
            }
            if access == Access::Write {
                self.a.mov_ri64(Reg::Rcx, WRITE);
                self.a.add_rr(true, host_dst, Reg::Rcx);
            }
            self.a.lea_rip(Reg::R15, miss_lbl);
            return;
        }
        self.a.mov_rr(true, Reg::Rcx, va_reg);
        self.a.shr_ri(true, Reg::Rcx, 8);
        if user && self.user() {
            let kind = (access as i32) + 3;
            self.a
                .mov_rm(true, Reg::Rdi, CPU_REG, OFF_TLB_TABLES + kind * 8);
            self.a.and_rr(true, Reg::Rcx, USER_TLB_REG);
        } else if user {
            let kind = (access as i32) + 3;
            self.a
                .mov_rm(true, Reg::Rdi, CPU_REG, OFF_TLB_TABLES + kind * 8);
            self.a.and_rm(true, Reg::Rcx, CPU_REG, OFF_TLB_MASKS);
        } else {
            let kind = access as i32;
            self.a.mov_rr(true, Reg::Rdi, va_reg);
            self.a.shr_ri(true, Reg::Rdi, 55);
            self.a.and_ri(false, Reg::Rdi, 1);
            self.a
                .and_rm_sib(true, Reg::Rcx, CPU_REG, Reg::Rdi, 8, OFF_TLB_MASKS);
            self.a.shl_ri(false, Reg::Rdi, 3);
            self.a.mov_rm_sib(
                true,
                Reg::Rdi,
                CPU_REG,
                Reg::Rdi,
                8,
                OFF_TLB_TABLES + kind * 8,
            );
        }
        self.a.add_rr(true, Reg::Rdi, Reg::Rcx);

        if bytes > 1 {
            self.a.lea(Reg::Rcx, va_reg, (bytes - 1) as i32);
        } else {
            self.a.mov_rr(true, Reg::Rcx, va_reg);
        }
        self.a.and_ri(true, Reg::Rcx, !4095);
        self.a.cmp_rm(true, Reg::Rcx, Reg::Rdi, 0);
        self.a.jcc(Cc::Ne, miss_lbl);

        self.a.mov_rm(true, host_dst, Reg::Rdi, 8);
        self.a.add_rr(true, host_dst, va_reg);
    }

    fn emit_address(
        &mut self,
        rn: u8,
        address: Address,
        idx: usize,
        retired_before: i64,
    ) -> WritebackKind {
        match address {
            Address::Immediate { offset, index } => {
                if matches!(index, Index::Offset)
                    && (rn < 31 || !self.sp_align() || self.sp_aligned_known)
                {
                    let (_, base_reg) = self.read_sp_reg(rn, Reg::Rdx, 0);
                    if offset != 0 {
                        self.a.lea(Reg::Rdx, base_reg, offset);
                    } else if base_reg != Reg::Rdx {
                        self.a.mov_rr(true, Reg::Rdx, base_reg);
                    }
                    return WritebackKind::None;
                }
                self.emit_base(rn, Reg::Rdx, idx, retired_before);
                match index {
                    Index::Offset => {
                        if offset != 0 {
                            self.a.add_ri(true, Reg::Rdx, offset);
                        }
                        WritebackKind::None
                    }
                    Index::Pre => {
                        if offset != 0 {
                            self.a.add_ri(true, Reg::Rdx, offset);
                        }
                        WritebackKind::Pre(rn)
                    }
                    Index::Post => WritebackKind::Post(rn, offset),
                }
            }
            Address::Register { rm, option, shift } => {
                if option == 3
                    && shift <= 3
                    && (rn < 31 || !self.sp_align() || self.sp_aligned_known)
                {
                    let (b_rn, r_rn) = self.read_sp_reg(rn, Reg::Rdx, 0);
                    if rm == 31 {
                        if r_rn != Reg::Rdx {
                            self.a.mov_rr(true, Reg::Rdx, r_rn);
                        }
                    } else {
                        let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                        self.a.lea_sib(Reg::Rdx, r_rn, r_rm, 1u8 << shift, 0);
                    }
                    return WritebackKind::None;
                }
                self.emit_base(rn, Reg::Rdx, idx, retired_before);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_extend_reg(Reg::Rcx, option, shift);
                self.a.add_rr(true, Reg::Rdx, Reg::Rcx);
                WritebackKind::None
            }
            Address::Literal { offset } => {
                self.emit_pc_offset(Reg::Rdx, idx, offset);
                WritebackKind::None
            }
        }
    }

    fn apply_writeback(&mut self, wb: WritebackKind, va_reg: Reg) {
        match wb {
            WritebackKind::None => {}
            WritebackKind::Pre(rn) => self.write_sp(rn, va_reg),
            WritebackKind::Post(rn, offset) => {
                if offset != 0 {
                    self.a.lea(Reg::Rsi, va_reg, offset);
                    self.write_sp(rn, Reg::Rsi);
                } else {
                    self.write_sp(rn, va_reg);
                }
            }
        }
    }

    fn emit_insn(&mut self, insn: Insn, idx: usize, retired_before: i64, block_insns: i64) -> bool {
        match insn {
            Insn::AddSubImm {
                wide,
                sub,
                flags,
                rd,
                rn,
                imm,
            } => {
                if !flags && wide && rd == 31 && rn == 31 {
                    if imm != 0 {
                        if sub {
                            self.a.sub_ri(true, SP_REG, imm as i32);
                        } else {
                            self.a.add_ri(true, SP_REG, imm as i32);
                        }
                        if imm & 15 != 0 {
                            self.sp_aligned_known = false;
                        }
                    }
                    return false;
                }
                if !flags && wide && rd < 31 && rd != rn {
                    let (b_rn, r_rn) = self.read_sp_reg(rn, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                    let disp = if sub { -(imm as i32) } else { imm as i32 };
                    if disp == 0 {
                        self.a.mov_rr(true, r_rd, r_rn);
                    } else {
                        self.a.lea(r_rd, r_rn, disp);
                    }
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    return false;
                }
                if rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    if sub {
                        self.a.sub_ri(wide, r_rn, imm as i32);
                    } else {
                        self.a.add_ri(wide, r_rn, imm as i32);
                    }
                    let slot = (b_rn != 0).then(|| b_rn.trailing_zeros() as usize);
                    self.commit_dst_zr(rd, slot, r_rn);
                    if flags {
                        self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                    }
                    return false;
                }
                if flags && rd == 31 && sub {
                    let (_, r_rn) = self.read_sp_reg(rn, Reg::Rax, 0);
                    self.a.cmp_ri(wide, r_rn, imm as i32);
                    self.emit_pack_eflags(FlagsKind::Sub);
                    return false;
                }
                self.read_sp_into(rn, Reg::Rax, None);
                if sub {
                    self.a.sub_ri(wide, Reg::Rax, imm as i32);
                } else {
                    self.a.add_ri(wide, Reg::Rax, imm as i32);
                }
                if flags {
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                } else {
                    let keep_sp =
                        self.sp_aligned_known && rn == 31 && rd == 31 && wide && (imm & 15 == 0);
                    self.write_sp(rd, Reg::Rax);
                    if keep_sp {
                        self.sp_aligned_known = true;
                    }
                }
            }
            Insn::AddSubShift {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                if !flags
                    && wide
                    && !sub
                    && shift == Shift::Lsl
                    && amount <= 3
                    && rn < 31
                    && rm < 31
                    && rd < 31
                {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                    self.a.lea_sib(r_rd, r_rn, r_rm, 1u8 << amount, 0);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    return false;
                }
                if amount == 0 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    if sub {
                        self.a.sub_rr(wide, r_rn, r_rm);
                    } else {
                        self.a.add_rr(wide, r_rn, r_rm);
                    }
                    let slot = (b_rn != 0).then(|| b_rn.trailing_zeros() as usize);
                    self.commit_dst_zr(rd, slot, r_rn);
                    if flags {
                        self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                    }
                    return false;
                }
                if flags && amount == 0 && rd == 31 && sub {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.cmp_rr(wide, r_rn, r_rm);
                    self.emit_pack_eflags(FlagsKind::Sub);
                    return false;
                }
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                if sub {
                    self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                }
                self.write_zr(rd, Reg::Rax);
                if flags {
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                }
            }
            Insn::AddSubExtend {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                option,
                amount,
            } => {
                self.read_sp_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_extend_reg(Reg::Rcx, option, amount);
                if sub {
                    self.a.sub_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    self.a.add_rr(wide, Reg::Rax, Reg::Rcx);
                }
                if flags {
                    self.write_zr(rd, Reg::Rax);
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                } else {
                    self.write_sp(rd, Reg::Rax);
                }
            }
            Insn::AddSubCarry {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
            } => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.a.movzx_rm8(Reg::Rdx, CPU_REG, OFF_NZCV);
                if sub {
                    self.a.xor_ri(false, Reg::Rdx, 2);
                    self.a.bt_ri(false, Reg::Rdx, 1);
                    self.a.sbb_rr(wide, Reg::Rax, Reg::Rcx);
                } else {
                    self.a.bt_ri(false, Reg::Rdx, 1);
                    self.a.adc_rr(wide, Reg::Rax, Reg::Rcx);
                }
                self.write_zr(rd, Reg::Rax);
                if flags {
                    self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                }
            }
            Insn::LogicImm {
                wide,
                op,
                flags,
                rd,
                rn,
                imm,
            } => {
                let fits_i32 =
                    !wide || ((imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64);
                if fits_i32 && flags && rd == 31 && op == Logic::And {
                    let (_, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    self.a.test_ri(wide, r_rn, imm as i32);
                    self.emit_pack_eflags(FlagsKind::Logic);
                    return false;
                }
                if fits_i32 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    match op {
                        Logic::And => self.a.and_ri(wide, r_rn, imm as i32),
                        Logic::Orr => self.a.or_ri(wide, r_rn, imm as i32),
                        Logic::Eor => self.a.xor_ri(wide, r_rn, imm as i32),
                    }
                    let slot = (b_rn != 0).then(|| b_rn.trailing_zeros() as usize);
                    self.commit_dst_zr(rd, slot, r_rn);
                    if flags {
                        self.emit_pack_eflags(FlagsKind::Logic);
                    }
                    return false;
                }
                self.read_zr_into(rn, Reg::Rax, None);
                self.emit_logic_imm_op(wide, op, Reg::Rax, imm, flags && rd == 31);
                if flags {
                    if rd < 31 {
                        self.write_zr(rd, Reg::Rax);
                    }
                    self.emit_pack_eflags(FlagsKind::Logic);
                } else {
                    self.write_sp(rd, Reg::Rax);
                }
            }
            Insn::LogicReg {
                wide,
                op,
                invert,
                flags,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                // `MOV rd, rm` alias (`ORR rd, xzr, rm` with zero shift).
                if op == Logic::Orr && !invert && !flags && rn == 31 && amount == 0 {
                    if rd == 31 {
                        return false;
                    }
                    if rm == 31 {
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, 0);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                        return false;
                    }
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rm);
                    self.a.mov_rr(wide, r_rd, r_rm);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    return false;
                }
                // BMI1 `ANDN` for `BIC`/`BICS` with zero shift.
                if op == Logic::And && invert && amount == 0 {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                    self.a.andn(wide, r_rd, r_rm, r_rn);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                    if flags {
                        self.emit_pack_eflags(FlagsKind::Logic);
                    }
                    return false;
                }
                if !invert && amount == 0 && rd < 31 && rd == rn {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    match op {
                        Logic::And => self.a.and_rr(wide, r_rn, r_rm),
                        Logic::Orr => self.a.or_rr(wide, r_rn, r_rm),
                        Logic::Eor => self.a.xor_rr(wide, r_rn, r_rm),
                    }
                    let slot = (b_rn != 0).then(|| b_rn.trailing_zeros() as usize);
                    self.commit_dst_zr(rd, slot, r_rn);
                    if flags {
                        self.emit_pack_eflags(FlagsKind::Logic);
                    }
                    return false;
                }
                if flags && !invert && amount == 0 && rd == 31 && op == Logic::And {
                    let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                    let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                    self.a.test_rr(wide, r_rn, r_rm);
                    self.emit_pack_eflags(FlagsKind::Logic);
                    return false;
                }
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_shift_imm(Reg::Rcx, shift, amount, wide);
                if invert {
                    self.a.not(wide, Reg::Rcx);
                }
                match op {
                    Logic::And => self.a.and_rr(wide, Reg::Rax, Reg::Rcx),
                    Logic::Orr => self.a.or_rr(wide, Reg::Rax, Reg::Rcx),
                    Logic::Eor => self.a.xor_rr(wide, Reg::Rax, Reg::Rcx),
                }
                self.write_zr(rd, Reg::Rax);
                if flags {
                    self.emit_pack_eflags(FlagsKind::Logic);
                }
            }
            Insn::MoveWide {
                wide,
                op,
                rd,
                imm,
                shift,
            } => {
                if rd == 31 {
                    return false;
                }
                let shifted = (imm as u64) << shift;
                match op {
                    MoveWide::Zero => {
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, shifted);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                    }
                    MoveWide::Inverted => {
                        let val = if wide {
                            !shifted
                        } else {
                            (!shifted) & 0xffff_ffff
                        };
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
                        self.a.mov_ri64(r_rd, val);
                        self.commit_dst_zr(rd, s_rd, r_rd);
                    }
                    MoveWide::Keep => {
                        self.read_zr_into(rd, Reg::Rax, None);
                        let clear = !(0xffffu64 << shift);
                        let mask = if wide { clear } else { clear & 0xffff_ffff };
                        self.a.mov_ri64(Reg::Rcx, mask);
                        self.a.and_rr(true, Reg::Rax, Reg::Rcx);
                        if shifted != 0 {
                            self.a.mov_ri64(Reg::Rcx, shifted);
                            self.a.or_rr(true, Reg::Rax, Reg::Rcx);
                        }
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Insn::Adr { rd, page, offset } => {
                let add = if page {
                    (offset as i64).wrapping_shl(12)
                } else {
                    offset as i64
                };
                self.emit_adr_with_add(idx, rd, page, add);
            }
            Insn::Bitfield {
                wide,
                op,
                rd,
                rn,
                immr,
                imms,
            } => self.emit_bitfield(wide, op, rd, rn, immr as u32, imms as u32),
            Insn::Extract {
                wide,
                rd,
                rn,
                rm,
                lsb,
            } => {
                if rd == 31 {
                    return false;
                }
                if lsb == 0 {
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rm);
                    self.a.mov_rr(wide, r_rd, r_rm);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                } else if rn == rm {
                    let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rax, 0);
                    let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rm);
                    self.a.rorx(wide, r_rd, r_rm, lsb);
                    self.commit_dst_zr(rd, s_rd, r_rd);
                } else {
                    self.read_zr_into(rm, Reg::Rax, None);
                    self.read_zr_into(rn, Reg::Rcx, None);
                    self.a.shrd_ri(wide, Reg::Rax, Reg::Rcx, lsb);
                    self.write_zr(rd, Reg::Rax);
                }
            }
            Insn::CondSelect {
                wide,
                op,
                rd,
                rn,
                rm,
                cond,
            } => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                match op {
                    Select::Plain => {
                        if !wide {
                            self.a.mov_rr(false, Reg::Rcx, Reg::Rcx);
                        }
                    }
                    Select::Increment => self.a.add_ri(wide, Reg::Rcx, 1),
                    Select::Invert => self.a.not(wide, Reg::Rcx),
                    Select::Negate => self.a.neg(wide, Reg::Rcx),
                }
                if (cond & 15) >= 14 {
                    if !wide {
                        self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                    }
                    self.write_zr(rd, Reg::Rax);
                } else {
                    let cc = self.emit_nzcv_test(cond);
                    self.a.cmov(wide, cc, Reg::Rcx, Reg::Rax);
                    self.write_zr(rd, Reg::Rcx);
                }
            }
            Insn::CondCompare {
                wide,
                sub,
                imm,
                rn,
                operand,
                nzcv,
                cond,
            } => {
                self.read_zr_into(rn, Reg::Rdx, None);
                if !imm {
                    self.read_zr_into(operand, Reg::Rsi, None);
                }
                let false_lbl = self.a.label();
                let done_lbl = self.a.label();
                self.emit_nzcv_jcc(cond, true, false_lbl);

                if !imm {
                    if sub {
                        self.a.cmp_rr(wide, Reg::Rdx, Reg::Rsi);
                    } else {
                        self.a.add_rr(wide, Reg::Rdx, Reg::Rsi);
                    }
                } else if sub {
                    self.a.cmp_ri(wide, Reg::Rdx, operand as i32);
                } else {
                    self.a.add_ri(wide, Reg::Rdx, operand as i32);
                }
                self.emit_pack_eflags(if sub { FlagsKind::Sub } else { FlagsKind::Add });
                self.a.jmp(done_lbl);

                self.a.bind(false_lbl);
                self.a.mov_ri32(Reg::Rax, nzcv as u32);
                self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
                self.a.bind(done_lbl);
            }
            Insn::Multiply {
                wide,
                op,
                sub,
                rd,
                rn,
                rm,
                ra,
            } => self.emit_multiply(wide, op, sub, rd, rn, rm, ra),
            Insn::Unary { wide, op, rd, rn } => self.emit_unary(wide, op, rd, rn),
            Insn::Binary {
                wide,
                op,
                rd,
                rn,
                rm,
            } => self.emit_binary(wide, op, rd, rn, rm),
            Insn::Load {
                size,
                data,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                let wb = self.emit_address(rn, address, idx, retired_before);
                let user = self.user() || unprivileged;
                if data == Data::Vector {
                    self.emit_vec_load(size, rt, wb, user, idx, retired_before);
                } else {
                    self.emit_scalar_load(size, data, rt, wb, user, idx, retired_before);
                }
            }
            Insn::Store {
                size,
                vector,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                let wb = self.emit_address(rn, address, idx, retired_before);
                let user = self.user() || unprivileged;
                if vector {
                    self.emit_vec_store(size, rt, wb, user, idx, retired_before);
                } else {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.emit_scalar_store(size, wb, user, idx, retired_before);
                }
            }
            Insn::LoadPair {
                size,
                data,
                rt,
                rt2,
                rn,
                offset,
                index,
            } => {
                let keep_sp = self.sp_aligned_known
                    && rn == 31
                    && index != Index::Offset
                    && (offset & 15 == 0);
                let wb = self.emit_address(
                    rn,
                    Address::Immediate { offset, index },
                    idx,
                    retired_before,
                );
                if data == Data::Vector {
                    self.emit_vec_load_pair(size, rt, rt2, wb, idx, retired_before);
                } else {
                    self.emit_scalar_load_pair(
                        size,
                        data == Data::Sign64,
                        rt,
                        rt2,
                        wb,
                        idx,
                        retired_before,
                    );
                }
                if keep_sp {
                    self.sp_aligned_known = true;
                }
            }
            Insn::StorePair {
                size,
                vector,
                rt,
                rt2,
                rn,
                offset,
                index,
            } => {
                let keep_sp = self.sp_aligned_known
                    && rn == 31
                    && index != Index::Offset
                    && (offset & 15 == 0);
                let wb = self.emit_address(
                    rn,
                    Address::Immediate { offset, index },
                    idx,
                    retired_before,
                );
                if vector {
                    self.emit_vec_store_pair(size, rt, rt2, wb, idx, retired_before);
                } else {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.read_zr_into(rt2, Reg::Rsi, None);
                    self.emit_scalar_store_pair(size, wb, idx, retired_before);
                }
                if keep_sp {
                    self.sp_aligned_known = true;
                }
            }
            Insn::Branch { link, offset } => {
                if link {
                    self.emit_insn_pc(Reg::Rdx, idx + 1);
                    self.write_zr(30, Reg::Rdx);
                    self.cache.flush_dirty(self.a);
                    if idx + 1 < 1024 && super::is_lifted(self.insns[idx + 1], self.flags) {
                        self.emit_rsb_push();
                    }
                    if let Some(t) = page_target_idx(idx, offset)
                        && self.try_emit_direct_exit(t, block_insns)
                    {
                        return true;
                    }
                    self.emit_pc_offset(Reg::Rax, idx, offset);
                    self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                    self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                    self.a.jmp(self.exit_lbl);
                } else if let Some(self_lbl) = self.self_loop_lbl
                    && page_target_idx(idx, offset) == Some(self.blk_start)
                {
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    self.cache.flush_dirty(self.a);
                    self.emit_branch_edge(idx, offset, block_insns);
                }
                return true;
            }
            Insn::BranchReg { rn, link } => {
                self.read_zr_into(rn, Reg::Rax, None);
                if link {
                    self.a.mov_mr(true, Reg::Rsp, STACK_SCRATCH, Reg::Rax);
                    self.emit_insn_pc(Reg::Rdx, idx + 1);
                    self.write_zr(30, Reg::Rdx);
                    self.cache.flush_dirty(self.a);
                    if idx + 1 < 1024 && super::is_lifted(self.insns[idx + 1], self.flags) {
                        self.emit_rsb_push();
                    }
                    self.a.mov_rm(true, Reg::Rax, Reg::Rsp, STACK_SCRATCH);
                    self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                    self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                    self.a.jmp(self.exit_lbl);
                } else {
                    self.cache.flush_dirty(self.a);
                    self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                    self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                    if rn == 30 && self.tramp.epilogue_ret != 0 {
                        self.has_ret = true;
                        self.a.jmp(self.ret_exit_lbl);
                    } else {
                        self.a.jmp(self.exit_lbl);
                    }
                }
                return true;
            }
            Insn::BranchCond { offset, cond } => {
                if (cond & 15) >= 14 {
                    if let Some(self_lbl) = self.self_loop_lbl
                        && page_target_idx(idx, offset) == Some(self.blk_start)
                    {
                        self.emit_self_loop_backedge(self_lbl, block_insns);
                    } else {
                        self.cache.flush_dirty(self.a);
                        self.emit_branch_edge(idx, offset, block_insns);
                    }
                } else if let Some(self_lbl) = self.self_loop_lbl
                    && page_target_idx(idx, offset) == Some(self.blk_start)
                {
                    let fall = (idx + 1 < 1024).then_some(idx + 1);
                    let exit_lbl = self.push_self_loop_exit(fall, idx + 1, block_insns, None);
                    self.emit_nzcv_jcc(cond, true, exit_lbl);
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    self.cache.flush_dirty(self.a);
                    self.emit_cond_branch_layout(idx, offset, block_insns, |env| {
                        env.emit_nzcv_test(cond)
                    });
                }
                return true;
            }
            Insn::CompareBranch {
                wide,
                nonzero,
                rt,
                offset,
            } => {
                let cc = if nonzero { Cc::Ne } else { Cc::E };
                if let Some(self_lbl) = self.self_loop_lbl
                    && page_target_idx(idx, offset) == Some(self.blk_start)
                {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    let fall = (idx + 1 < 1024).then_some(idx + 1);
                    let exit_lbl = self.push_self_loop_exit(fall, idx + 1, block_insns, None);
                    self.a.test_rr(wide, r_rt, r_rt);
                    self.a.jcc(cc.invert(), exit_lbl);
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    self.cache.flush_dirty(self.a);
                    self.emit_cond_branch_layout(idx, offset, block_insns, |env| {
                        env.a.test_rr(wide, r_rt, r_rt);
                        cc
                    });
                }
                return true;
            }
            Insn::TestBranch {
                bit,
                nonzero,
                rt,
                offset,
            } => {
                let cc = if nonzero { Cc::B } else { Cc::Ae };
                if let Some(self_lbl) = self.self_loop_lbl
                    && page_target_idx(idx, offset) == Some(self.blk_start)
                {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    let fall = (idx + 1 < 1024).then_some(idx + 1);
                    let exit_lbl = self.push_self_loop_exit(fall, idx + 1, block_insns, None);
                    self.a.bt_ri(bit >= 32, r_rt, bit);
                    self.a.jcc(cc.invert(), exit_lbl);
                    self.emit_self_loop_backedge(self_lbl, block_insns);
                } else {
                    let (_, r_rt) = self.read_zr_reg(rt, Reg::Rax, 0);
                    self.cache.flush_dirty(self.a);
                    self.emit_cond_branch_layout(idx, offset, block_insns, |env| {
                        env.a.bt_ri(bit >= 32, r_rt, bit);
                        cc
                    });
                }
                return true;
            }
            Insn::Barrier(kind) => match kind {
                BarrierKind::DmbLd | BarrierKind::DmbSt => {}
                BarrierKind::DmbFull => {
                    if !self.store_buf_clean
                        && !fence_absorbed_ahead(self.insns, idx + 1, self.blk_start + self.blk_len)
                    {
                        self.a.lock_add_rsp0();
                        self.store_buf_clean = true;
                    }
                }
                BarrierKind::Dsb => {
                    if !self.store_buf_clean {
                        self.a.lock_add_rsp0();
                    }
                    self.store_buf_clean = true;
                    self.emit_sync_epochs(idx, retired_before, true);
                }
                BarrierKind::Isb => {
                    self.emit_sync_epochs(idx, retired_before, false);
                }
            },
            Insn::MsrImm { op1: 3, crm, op2 } => {
                self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_DAIF);
                if op2 == 6 {
                    self.a.or_ri(false, Reg::Rax, crm as i32);
                    self.a.mov_mr8(CPU_REG, OFF_DAIF, Reg::Rax);
                } else {
                    self.a.and_ri(false, Reg::Rax, !(crm as i32));
                    self.a.mov_mr8(CPU_REG, OFF_DAIF, Reg::Rax);
                    self.emit_irq_unmask_exit(Reg::Rax, idx, retired_before);
                }
            }
            Insn::LoadExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => {
                self.emit_base(rn, Reg::Rdx, idx, retired_before);
                let bytes = 1i64 << size;
                if size >= 1 {
                    let unalign_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
                    self.a.test_ri(false, Reg::Rdx, (bytes - 1) as i32);
                    self.a.jcc(Cc::Ne, unalign_lbl);
                }
                let miss_lbl = self.a.label();
                let merge_lbl = self.a.label();
                self.emit_tlb_probe(Reg::Rdx, Reg::Rax, 1, Access::Read, self.user(), miss_lbl);
                match size {
                    0 => self.a.movzx_rm8(Reg::Rax, Reg::Rax, 0),
                    1 => self.a.movzx_rm16(Reg::Rax, Reg::Rax, 0),
                    2 => self.a.mov_rm(false, Reg::Rax, Reg::Rax, 0),
                    _ => self.a.mov_rm(true, Reg::Rax, Reg::Rax, 0),
                }
                self.a.bind(merge_lbl);
                self.stubs.push(ColdStub::LdarMiss {
                    lbl: miss_lbl,
                    merge: merge_lbl,
                    idx,
                    retired_before,
                    size,
                    cache: self.cache,
                });
                self.write_zr(rt, Reg::Rax);
            }
            Insn::StoreExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => {
                self.emit_base(rn, Reg::Rdx, idx, retired_before);
                self.load_gpr_no_alloc(rt, Reg::Rax);
                let bytes = 1i64 << size;
                if size >= 1 {
                    let unalign_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
                    self.a.test_ri(false, Reg::Rdx, (bytes - 1) as i32);
                    self.a.jcc(Cc::Ne, unalign_lbl);
                }
                let miss_lbl = self.a.label();
                let merge_lbl = self.a.label();
                self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, 1, Access::Write, self.user(), miss_lbl);
                match size {
                    0 => self.a.mov_mr8(Reg::Rsi, 0, Reg::Rax),
                    1 => self.a.mov_mr16(Reg::Rsi, 0, Reg::Rax),
                    2 => self.a.mov_mr(false, Reg::Rsi, 0, Reg::Rax),
                    _ => self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax),
                }
                let absorbed =
                    fence_absorbed_ahead(self.insns, idx + 1, self.blk_start + self.blk_len);
                if !absorbed {
                    self.a.lock_add_rsp0();
                }
                self.a.bind(merge_lbl);
                self.stubs.push(ColdStub::StlrMiss {
                    lbl: miss_lbl,
                    merge: merge_lbl,
                    idx,
                    retired_before,
                    size,
                    cache: self.cache,
                });
                self.store_buf_clean = !absorbed;
            }
            Insn::Cas {
                size,
                pair: false,
                rs,
                rt,
                rn,
            } => {
                let (miss_lbl, clear_lbl) = self.emit_lse_enter(rn, size, idx, retired_before);
                let merge_lbl = self.a.label();
                self.load_gpr_no_alloc(rs, Reg::Rax);
                self.load_gpr_no_alloc(rt, Reg::Rcx);
                self.a.lock_cmpxchg_mr(size, Reg::Rsi, 0, Reg::Rcx);
                match size {
                    0 => self.a.movzx_rr8(Reg::Rax, Reg::Rax),
                    1 => self.a.movzx_rr16(Reg::Rax, Reg::Rax),
                    2 => self.a.mov_rr(false, Reg::Rax, Reg::Rax),
                    _ => {}
                }
                self.emit_lse_exit();
                self.a.bind(merge_lbl);
                self.stubs.push(ColdStub::LseCasMiss {
                    clear_lbl,
                    miss_lbl,
                    merge: merge_lbl,
                    idx,
                    retired_before,
                    size,
                    rs,
                    rt,
                    cache: self.cache,
                });
                self.write_zr(rs, Reg::Rax);
            }
            Insn::Atomic {
                size,
                op,
                rs,
                rt,
                rn,
            } => {
                let (miss_lbl, clear_lbl) = self.emit_lse_enter(rn, size, idx, retired_before);
                let merge_lbl = self.a.label();
                match op {
                    AtomicOp::Add => {
                        self.load_gpr_no_alloc(rs, Reg::Rax);
                        self.a.lock_xadd_mr(size, Reg::Rsi, 0, Reg::Rax);
                        if rt < 31 {
                            match size {
                                0 => self.a.movzx_rr8(Reg::Rax, Reg::Rax),
                                1 => self.a.movzx_rr16(Reg::Rax, Reg::Rax),
                                _ => {}
                            }
                        }
                    }
                    AtomicOp::Swp => {
                        self.load_gpr_no_alloc(rs, Reg::Rax);
                        self.a.xchg_mr_size(size, Reg::Rsi, 0, Reg::Rax);
                        if rt < 31 {
                            match size {
                                0 => self.a.movzx_rr8(Reg::Rax, Reg::Rax),
                                1 => self.a.movzx_rr16(Reg::Rax, Reg::Rax),
                                _ => {}
                            }
                        }
                    }
                    AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor if rt == 31 => {
                        self.load_gpr_no_alloc(rs, Reg::Rax);
                        match op {
                            AtomicOp::Clr => {
                                self.a.not(size == 3, Reg::Rax);
                                self.a.lock_and_mr(size, Reg::Rsi, 0, Reg::Rax);
                            }
                            AtomicOp::Set => self.a.lock_or_mr(size, Reg::Rsi, 0, Reg::Rax),
                            AtomicOp::Eor => self.a.lock_xor_mr(size, Reg::Rsi, 0, Reg::Rax),
                            _ => unreachable!(),
                        }
                    }
                    AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor => {
                        self.load_gpr_no_alloc(rs, Reg::Rdx);
                        if matches!(op, AtomicOp::Clr) {
                            self.a.not(true, Reg::Rdx);
                        }
                        match size {
                            0 => self.a.movzx_rm8(Reg::Rax, Reg::Rsi, 0),
                            1 => self.a.movzx_rm16(Reg::Rax, Reg::Rsi, 0),
                            2 => self.a.mov_rm(false, Reg::Rax, Reg::Rsi, 0),
                            _ => self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0),
                        }
                        let retry = self.a.label();
                        self.a.bind(retry);
                        self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                        match op {
                            AtomicOp::Clr => self.a.and_rr(true, Reg::Rcx, Reg::Rdx),
                            AtomicOp::Set => self.a.or_rr(true, Reg::Rcx, Reg::Rdx),
                            AtomicOp::Eor => self.a.xor_rr(true, Reg::Rcx, Reg::Rdx),
                            _ => unreachable!(),
                        }
                        self.a.lock_cmpxchg_mr(size, Reg::Rsi, 0, Reg::Rcx);
                        self.a.jcc(Cc::Ne, retry);
                        match size {
                            0 => self.a.movzx_rr8(Reg::Rax, Reg::Rax),
                            1 => self.a.movzx_rr16(Reg::Rax, Reg::Rax),
                            2 => self.a.mov_rr(false, Reg::Rax, Reg::Rax),
                            _ => {}
                        }
                    }
                    _ => unreachable!(),
                }
                self.emit_lse_exit();
                self.a.bind(merge_lbl);
                let op_code: u32 = match op {
                    AtomicOp::Add => 0,
                    AtomicOp::Clr => 1,
                    AtomicOp::Eor => 2,
                    AtomicOp::Set => 3,
                    AtomicOp::Swp => 8,
                    _ => unreachable!(),
                };
                self.stubs.push(ColdStub::LseRmwMiss {
                    clear_lbl,
                    miss_lbl,
                    merge: merge_lbl,
                    idx,
                    retired_before,
                    packed: (size as u32) | (op_code << 8),
                    rs,
                    rt,
                    cache: self.cache,
                });
                if rt < 31 {
                    self.write_zr(rt, Reg::Rax);
                }
            }
            Insn::System {
                read: false,
                key: DC_CVAC | DC_CVAU | DC_CIVAC,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rdx, None);
                let miss_lbl = self.a.label();
                let merge_lbl = self.a.label();
                self.emit_tlb_probe(Reg::Rdx, Reg::Rax, 1, Access::Read, false, miss_lbl);
                self.a.bind(merge_lbl);
                self.stubs.push(ColdStub::CacheMaintMiss {
                    lbl: miss_lbl,
                    merge: merge_lbl,
                    idx,
                    retired_before,
                    cache: self.cache,
                });
            }
            Insn::System {
                read: false,
                key: IC_IVAU,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rdx, None);
                self.a.mov_ri32(Reg::Rcx, 1);
                self.emit_call_tramp(self.tramp.cache_maint, Reg::Rax);
                let non_ok = self.a.label();
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ne, non_ok);
                self.stubs.push(ColdStub::CacheMaintNonOk {
                    lbl: non_ok,
                    idx,
                    retired_before,
                    cache: self.cache,
                });
            }
            Insn::System {
                read: false,
                key: key @ (TTBR0_EL1 | TTBR1_EL1),
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rcx, None);
                self.cache.flush_dirty(self.a);
                self.cache.clear();
                self.a.mov_ri32(Reg::Rdx, (key & 1) as u32);
                self.emit_call_tramp(self.tramp.write_ttbr, Reg::Rax);
                // Chain through JitL1 at `pc + 4` using the updated ASID slot / epoch.
                self.emit_insn_pc(Reg::Rax, idx + 1);
                self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                self.a.jmp(self.exit_lbl);
                return true;
            }
            Insn::System {
                read: false,
                key: CNTV_CTL_EL0,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rax, None);
                self.a.and_ri(true, Reg::Rax, 3);
                self.a.mov_mr(true, CPU_REG, OFF_CNTV_CONTROL, Reg::Rax);
                self.cache.flush_dirty(self.a);
                self.cache.clear();
                self.emit_insn_pc(Reg::Rax, idx + 1);
                self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                self.a.mov_ri64(Reg::Rdx, EXIT_IRQ_YIELD);
                self.a.jmp(self.exit_lbl);
                return true;
            }
            Insn::System {
                read: false,
                key: key @ (CNTV_CVAL_EL0 | CNTV_TVAL_EL0),
                rt,
            } => {
                if key == CNTV_CVAL_EL0 {
                    self.read_zr_into(rt, Reg::Rax, None);
                } else {
                    self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                    self.read_zr_into(rt, Reg::Rcx, None);
                    self.a.movsxd_rr32(Reg::Rcx, Reg::Rcx);
                    self.a.add_rr(true, Reg::Rax, Reg::Rcx);
                }
                self.a.mov_mr(true, CPU_REG, OFF_CNTV_COMPARE, Reg::Rax);
                let yield_lbl = self.push_cold_exit(idx + 1, retired_before + 1, EXIT_IRQ_YIELD);
                self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CNTV_CONTROL);
                self.a.and_ri(false, Reg::Rax, 3);
                self.a.cmp_ri(false, Reg::Rax, 1);
                self.a.jcc(Cc::E, yield_lbl);
            }
            Insn::System {
                read: false,
                key: DAIF,
                rt,
            } => {
                self.read_zr_into(rt, Reg::Rax, None);
                self.a.shr_ri(false, Reg::Rax, 6);
                self.a.and_ri(false, Reg::Rax, 15);
                self.a.mov_mr8(CPU_REG, OFF_DAIF, Reg::Rax);
                self.emit_irq_unmask_exit(Reg::Rax, idx, retired_before);
            }
            Insn::System { read, key, rt } => self.emit_move_sys(key, rt, !read),
            Insn::Hint(_) | Insn::Prefetch => {}
            _ => unreachable!("non-T1-lifted instruction reached T1 emitter"),
        }
        false
    }

    fn emit_adr_with_add(&mut self, idx: usize, rd: u8, page: bool, add: i64) {
        if rd == 31 {
            return;
        }
        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, 0);
        if page {
            // All instructions in this T1 region share the same 4 KiB page as `ENTRY_PC_REG`.
            self.a.mov_rr(true, r_rd, ENTRY_PC_REG);
            self.a.and_ri(true, r_rd, !4095);
            if add != 0 {
                if add >= i32::MIN as i64 && add <= i32::MAX as i64 {
                    self.a.lea(r_rd, r_rd, add as i32);
                } else {
                    self.a.mov_ri64(Reg::Rcx, add as u64);
                    self.a.add_rr(true, r_rd, Reg::Rcx);
                }
            }
        } else {
            let delta = ((idx as i64) - (self.start_idx as i64)) * 4 + add;
            if delta == 0 {
                self.a.mov_rr(true, r_rd, ENTRY_PC_REG);
            } else if delta >= i32::MIN as i64 && delta <= i32::MAX as i64 {
                self.a.lea(r_rd, ENTRY_PC_REG, delta as i32);
            } else {
                self.a.mov_ri64(Reg::Rcx, delta as u64);
                self.a.lea_sib(r_rd, ENTRY_PC_REG, Reg::Rcx, 1, 0);
            }
        }
        self.commit_dst_zr(rd, s_rd, r_rd);
    }

    fn emit_bitfield(&mut self, wide: bool, op: Bitfield, rd: u8, rn: u8, immr: u32, imms: u32) {
        if rd == 31 {
            return;
        }
        let size = if wide { 64u32 } else { 32u32 };
        let ones = |count: u32| -> u64 {
            if count >= 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            }
        };
        let rot_const = |v: u64| -> u64 {
            if wide {
                v.rotate_right(immr)
            } else {
                (v as u32).rotate_right(immr) as u64
            }
        };
        let size_mask = ones(size);
        let wmask = rot_const(ones(imms + 1)) & size_mask;
        let tmask = ones((imms.wrapping_sub(immr) & (size - 1)) + 1) & size_mask;

        if op == Bitfield::Unsigned {
            let combined = wmask & tmask;
            // Direct-in-cache `UXTB` / `UXTH`.
            if immr == 0 && (combined == 0xff || combined == 0xffff) {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                if combined == 0xff {
                    self.a.movzx_rr8(r_rd, r_rn);
                } else {
                    self.a.movzx_rr16(r_rd, r_rn);
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
            // Direct-in-cache `LSR #n` / `LSL #n` / `AND #imm`.
            if immr == 0 || imms == size - 1 || imms + 1 == immr {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = if rd == rn {
                    ((b_rn != 0).then(|| b_rn.trailing_zeros() as usize), r_rn)
                } else {
                    let (s, r) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                    self.a.mov_rr(wide, r, r_rn);
                    (s, r)
                };
                if immr == 0 {
                    self.emit_and_u64(wide, r_rd, combined);
                } else if imms == size - 1 {
                    self.a.shr_ri(wide, r_rd, immr as u8);
                } else {
                    self.a.shl_ri(wide, r_rd, (size - immr) as u8);
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
            self.read_zr_into(rn, Reg::Rax, None);
            self.a.ror_ri(wide, Reg::Rax, immr as u8);
            self.emit_and_u64(wide, Reg::Rax, combined);
            self.write_zr(rd, Reg::Rax);
            return;
        }
        if op == Bitfield::Signed {
            // Direct-in-cache `SXTB` / `SXTH` / `SXTW`.
            if immr == 0 && (imms == 7 || imms == 15 || (wide && imms == 31)) {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                match imms {
                    7 => self.a.movsx_rr8(wide, r_rd, r_rn),
                    15 => self.a.movsx_rr16(wide, r_rd, r_rn),
                    _ => self.a.movsxd_rr32(r_rd, r_rn),
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
            // Direct-in-cache `ASR #n`.
            if imms == size - 1 {
                let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                let (s_rd, r_rd) = if rd == rn {
                    ((b_rn != 0).then(|| b_rn.trailing_zeros() as usize), r_rn)
                } else {
                    let (s, r) = self.alloc_dst_zr(rd, Reg::Rax, b_rn);
                    self.a.mov_rr(wide, r, r_rn);
                    (s, r)
                };
                if immr != 0 {
                    self.a.sar_ri(wide, r_rd, immr as u8);
                } else if !wide && rd == rn {
                    self.a.mov_rr(false, r_rd, r_rd);
                }
                self.commit_dst_zr(rd, s_rd, r_rd);
                return;
            }
        }
        self.read_zr_into(rn, Reg::Rax, None);

        self.a.mov_rr(true, Reg::Rdx, Reg::Rax);
        if immr != 0 {
            self.a.ror_ri(wide, Reg::Rax, immr as u8);
        } else if !wide {
            self.a.mov_rr(false, Reg::Rax, Reg::Rax);
        }
        match op {
            Bitfield::Signed => {
                self.emit_and_u64(true, Reg::Rax, wmask & tmask);
                let shl = 63 - imms;
                if shl > 0 {
                    self.a.shl_ri(true, Reg::Rdx, shl as u8);
                }
                self.a.sar_ri(true, Reg::Rdx, 63);
                self.emit_and_u64(true, Reg::Rdx, (!tmask) & size_mask);
                self.a.or_rr(true, Reg::Rax, Reg::Rdx);
                if !wide {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                }
            }
            Bitfield::Insert => {
                let mask = wmask & tmask;
                self.emit_and_u64(true, Reg::Rax, mask);
                self.read_zr_into(rd, Reg::Rdx, None);
                self.emit_and_u64(true, Reg::Rdx, (!mask) & size_mask);
                self.a.or_rr(true, Reg::Rax, Reg::Rdx);
                if !wide {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                }
            }
            Bitfield::Unsigned => unreachable!(),
        }
        self.write_zr(rd, Reg::Rax);
    }

    fn emit_and_u64(&mut self, wide: bool, dst: Reg, mask: u64) {
        if (!wide && mask == 0xffff_ffff) || (wide && mask == u64::MAX) {
            if !wide {
                self.a.mov_rr(false, dst, dst);
            }
            return;
        }
        if !wide {
            self.a.and_ri(false, dst, mask as i32);
        } else if (mask as i64) >= i32::MIN as i64 && (mask as i64) <= i32::MAX as i64 {
            self.a.and_ri(true, dst, mask as i32);
        } else {
            self.a.mov_ri64(Reg::Rcx, mask);
            self.a.and_rr(true, dst, Reg::Rcx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_multiply(
        &mut self,
        wide: bool,
        op: Multiply,
        sub: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    ) {
        self.read_zr_into(rn, Reg::Rax, None);
        self.read_zr_into(rm, Reg::Rcx, None);
        match op {
            Multiply::Low => {
                self.a.imul_rr(wide, Reg::Rax, Reg::Rcx);
                if ra == 31 {
                    if sub {
                        self.a.neg(wide, Reg::Rax);
                    }
                    self.write_zr(rd, Reg::Rax);
                } else {
                    self.read_zr_into(ra, Reg::Rdx, None);
                    if sub {
                        self.a.sub_rr(wide, Reg::Rdx, Reg::Rax);
                    } else {
                        self.a.add_rr(wide, Reg::Rdx, Reg::Rax);
                    }
                    self.write_zr(rd, Reg::Rdx);
                }
            }
            Multiply::SignedLong | Multiply::UnsignedLong => {
                if op == Multiply::SignedLong {
                    self.a.movsxd_rr32(Reg::Rax, Reg::Rax);
                    self.a.movsxd_rr32(Reg::Rcx, Reg::Rcx);
                } else {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                    self.a.mov_rr(false, Reg::Rcx, Reg::Rcx);
                }
                self.a.imul_rr(true, Reg::Rax, Reg::Rcx);
                if ra == 31 {
                    if sub {
                        self.a.neg(true, Reg::Rax);
                    }
                    self.write_zr(rd, Reg::Rax);
                } else {
                    self.read_zr_into(ra, Reg::Rdx, None);
                    if sub {
                        self.a.sub_rr(true, Reg::Rdx, Reg::Rax);
                    } else {
                        self.a.add_rr(true, Reg::Rdx, Reg::Rax);
                    }
                    self.write_zr(rd, Reg::Rdx);
                }
            }
            Multiply::SignedHigh => {
                self.a.imul_r(true, Reg::Rcx);
                self.write_zr(rd, Reg::Rdx);
            }
            Multiply::UnsignedHigh => {
                self.a.mul_r(true, Reg::Rcx);
                self.write_zr(rd, Reg::Rdx);
            }
        }
    }

    fn emit_unary(&mut self, wide: bool, op: Unary, rd: u8, rn: u8) {
        self.read_zr_into(rn, Reg::Rax, None);
        match op {
            Unary::Clz => self.a.lzcnt(wide, Reg::Rax, Reg::Rax),
            Unary::Cls => {
                self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                self.a.sar_ri(wide, Reg::Rcx, if wide { 63 } else { 31 });
                self.a.xor_rr(wide, Reg::Rax, Reg::Rcx);
                self.a.lzcnt(wide, Reg::Rax, Reg::Rax);
                self.a.sub_ri(false, Reg::Rax, 1);
            }
            Unary::Rev => self.a.bswap(wide, Reg::Rax),
            Unary::Rev32 => {
                self.a.bswap(true, Reg::Rax);
                self.a.ror_ri(true, Reg::Rax, 32);
            }
            Unary::Rev16 => {
                let mask = if wide {
                    0x00ff_00ff_00ff_00ffu64
                } else {
                    0x00ff_00ffu64
                };
                self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                self.a.shr_ri(wide, Reg::Rcx, 8);
                self.a.mov_ri64(Reg::Rdx, mask);
                self.a.and_rr(wide, Reg::Rcx, Reg::Rdx);
                self.a.and_rr(wide, Reg::Rax, Reg::Rdx);
                self.a.shl_ri(wide, Reg::Rax, 8);
                self.a.or_rr(wide, Reg::Rax, Reg::Rcx);
            }
            Unary::Rbit => {
                self.a.bswap(wide, Reg::Rax);
                let steps: [(u64, u8); 3] = [
                    (0x0f0f_0f0f_0f0f_0f0f, 4),
                    (0x3333_3333_3333_3333, 2),
                    (0x5555_5555_5555_5555, 1),
                ];
                for (m, s) in steps {
                    let mask = if wide { m } else { m & 0xffff_ffff };
                    self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                    self.a.shr_ri(wide, Reg::Rcx, s);
                    self.a.mov_ri64(Reg::Rdx, mask);
                    self.a.and_rr(wide, Reg::Rcx, Reg::Rdx);
                    self.a.and_rr(wide, Reg::Rax, Reg::Rdx);
                    self.a.shl_ri(wide, Reg::Rax, s);
                    self.a.or_rr(wide, Reg::Rax, Reg::Rcx);
                }
            }
        }
        self.write_zr(rd, Reg::Rax);
    }

    fn emit_binary(&mut self, wide: bool, op: Binary, rd: u8, rn: u8, rm: u8) {
        match op {
            Binary::Shift(s) => {
                if rd == 31 {
                    return;
                }
                match s {
                    Shift::Lsl | Shift::Lsr | Shift::Asr => {
                        let (b_rn, r_rn) = self.read_zr_reg(rn, Reg::Rax, 0);
                        let (b_rm, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                        let (s_rd, r_rd) = self.alloc_dst_zr(rd, Reg::Rax, b_rn | b_rm);
                        match s {
                            Shift::Lsl => self.a.shlx(wide, r_rd, r_rn, r_rm),
                            Shift::Lsr => self.a.shrx(wide, r_rd, r_rn, r_rm),
                            Shift::Asr => self.a.sarx(wide, r_rd, r_rn, r_rm),
                            Shift::Ror => unreachable!(),
                        }
                        self.commit_dst_zr(rd, s_rd, r_rd);
                    }
                    Shift::Ror => {
                        self.read_zr_into(rn, Reg::Rax, None);
                        self.read_zr_into(rm, Reg::Rcx, None);
                        self.a.ror_cl(wide, Reg::Rax);
                        self.write_zr(rd, Reg::Rax);
                    }
                }
            }
            Binary::Udiv => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                let div_ok = self.a.label();
                let done = self.a.label();
                self.a.test_rr(wide, Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, div_ok);
                self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                self.a.jmp(done);
                self.a.bind(div_ok);
                self.a.xor_rr(false, Reg::Rdx, Reg::Rdx);
                self.a.div_r(wide, Reg::Rcx);
                self.a.bind(done);
                self.write_zr(rd, Reg::Rax);
            }
            Binary::Sdiv => {
                self.read_zr_into(rn, Reg::Rax, None);
                self.read_zr_into(rm, Reg::Rcx, None);
                let check_ov = self.a.label();
                let do_div = self.a.label();
                let done = self.a.label();
                self.a.test_rr(wide, Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, check_ov);
                self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                self.a.jmp(done);
                self.a.bind(check_ov);
                self.a.cmp_ri(wide, Reg::Rcx, -1);
                self.a.jcc(Cc::Ne, do_div);
                let min_val = if wide {
                    i64::MIN as u64
                } else {
                    i32::MIN as u32 as u64
                };
                self.a.mov_ri64(Reg::Rdx, min_val);
                self.a.cmp_rr(wide, Reg::Rax, Reg::Rdx);
                self.a.jcc(Cc::Ne, do_div);
                if !wide {
                    self.a.mov_rr(false, Reg::Rax, Reg::Rax);
                }
                self.a.jmp(done);
                self.a.bind(do_div);
                if wide {
                    self.a.cqo();
                } else {
                    self.a.cdq();
                }
                self.a.idiv_r(wide, Reg::Rcx);
                self.a.bind(done);
                self.write_zr(rd, Reg::Rax);
            }
            Binary::Crc { size, castagnoli } => {
                self.read_zr_into(rn, Reg::Rdi, None);
                self.read_zr_into(rm, Reg::Rsi, None);
                self.cache.flush_dirty(self.a);
                self.cache.clear();
                self.a.mov_ri32(Reg::Rdx, 1u32 << size);
                self.a.mov_ri32(Reg::Rcx, castagnoli as u32);
                self.a
                    .mov_ri64(Reg::Rax, jit_crc as *const () as usize as u64);
                self.a.call_reg(Reg::Rax);
                self.write_zr(rd, Reg::Rax);
            }
        }
    }

    /// Emits a fused memory run (`2..=T1_MAX_MEM_RUN` same-base scalar/pair loads
    /// or stores) under one inline software TLB probe. On miss/cross-page/MMIO/SMC,
    /// `ColdStub::MemRunMiss` replays items sequentially with exact fault/writeback
    /// semantics and syncs `RegCache` before merging.
    fn emit_mem_run(&mut self, run: T1MemRun, idx: usize, retired_before: i64) {
        let user = self.user();
        let access = if run.is_write {
            Access::Write
        } else {
            Access::Read
        };
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();

        // Compute `rdx = va_base = old_base + pre_off` (checking SP alignment once).
        if run.rn == 31 && (!self.sp_align() || self.sp_aligned_known) {
            if run.pre_off != 0 {
                self.a.lea(Reg::Rdx, SP_REG, run.pre_off as i32);
            } else {
                self.a.mov_rr(true, Reg::Rdx, SP_REG);
            }
        } else {
            self.emit_base(run.rn, Reg::Rdx, idx, retired_before);
            if run.pre_off != 0 {
                self.a.add_ri(true, Reg::Rdx, run.pre_off as i32);
            }
        }
        // In KVM the first store itself can fault after the span checks.
        // Allocate its sources now so neither read can evict a dirty slot
        // between the recovery snapshot and the faulting instruction.
        if self.shadow && run.is_write {
            let sources = match run.items[0].op {
                T1MemRunOp::Store { rt, .. } => [rt, 31],
                T1MemRunOp::StorePair { rt, rt2, .. } => [rt, rt2],
                _ => unreachable!(),
            };
            let (live, next_rel) = self.cur_live_and_next();
            for r in sources {
                if r != 31 {
                    self.cache
                        .get(self.a, r, 0, live, &self.blk_rw[..self.blk_len], next_rel);
                }
            }
        }
        // Snapshot `RegCache` AFTER `emit_base` (which may load `run.rn` and evict
        // an older slot) so `MemRunMiss` flushes the exact live registers at `miss_lbl`.
        let cache_before = self.cache;
        // Compute `rax = va_min = va_base + min_off`, probe TLB into `rsi = host_min`.
        if run.min_off != 0 {
            self.a.lea(Reg::Rax, Reg::Rdx, run.min_off as i32);
        } else {
            self.a.mov_rr(true, Reg::Rax, Reg::Rdx);
        }
        self.emit_tlb_probe(Reg::Rax, Reg::Rsi, run.span, access, user, miss_lbl);

        // Fast path: all `run.len` accesses hit one verified host RAM page.
        for (item_i, item) in run.items[..run.len].iter().enumerate() {
            self.cur_idx = idx + item_i;
            let d = (item.off - run.min_off) as i32;
            match item.op {
                T1MemRunOp::Load { size, data, rt } => {
                    let (s_rd, r_rd) = if !self.shadow && rt < 31 {
                        self.alloc_dst_zr(rt, Reg::Rax, 0)
                    } else {
                        (None, Reg::Rax)
                    };
                    match (data, size) {
                        (Data::Zero, 0) => self.a.movzx_rm8(r_rd, Reg::Rsi, d),
                        (Data::Zero, 1) => self.a.movzx_rm16(r_rd, Reg::Rsi, d),
                        (Data::Zero, 2) => self.a.mov_rm(false, r_rd, Reg::Rsi, d),
                        (Data::Zero, _) => self.a.mov_rm(true, r_rd, Reg::Rsi, d),
                        (Data::Sign64, 0) => self.a.movsx_rm8(true, r_rd, Reg::Rsi, d),
                        (Data::Sign64, 1) => self.a.movsx_rm16(true, r_rd, Reg::Rsi, d),
                        (Data::Sign64, 2) => self.a.movsxd_rm32(r_rd, Reg::Rsi, d),
                        (Data::Sign64, _) => self.a.mov_rm(true, r_rd, Reg::Rsi, d),
                        (Data::Sign32, 0) => self.a.movsx_rm8(false, r_rd, Reg::Rsi, d),
                        (Data::Sign32, 1) => self.a.movsx_rm16(false, r_rd, Reg::Rsi, d),
                        (Data::Sign32, _) => self.a.mov_rm(false, r_rd, Reg::Rsi, d),
                        (Data::Vector, _) => unreachable!(),
                    }
                    if !self.shadow && rt < 31 {
                        self.commit_dst_zr(rt, s_rd, r_rd);
                    } else {
                        self.write_zr(rt, Reg::Rax);
                    }
                }
                T1MemRunOp::LoadPair {
                    size,
                    signed,
                    rt,
                    rt2,
                } => {
                    if !self.shadow && rt < 31 && rt2 < 31 && rt != rt2 {
                        let (s1, r1) = self.alloc_dst_zr(rt, Reg::Rax, 0);
                        let b1 = s1.map_or(0, |s| 1u8 << s);
                        let (s2, r2) = self.alloc_dst_zr(rt2, Reg::Rcx, b1);
                        if size == 3 {
                            self.a.mov_rm(true, r1, Reg::Rsi, d);
                            self.a.mov_rm(true, r2, Reg::Rsi, d + 8);
                        } else if signed {
                            self.a.movsxd_rm32(r1, Reg::Rsi, d);
                            self.a.movsxd_rm32(r2, Reg::Rsi, d + 4);
                        } else {
                            self.a.mov_rm(false, r1, Reg::Rsi, d);
                            self.a.mov_rm(false, r2, Reg::Rsi, d + 4);
                        }
                        self.commit_dst_zr(rt, s1, r1);
                        self.commit_dst_zr(rt2, s2, r2);
                    } else {
                        if size == 3 {
                            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, d);
                            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, d + 8);
                        } else if signed {
                            self.a.movsxd_rm32(Reg::Rax, Reg::Rsi, d);
                            self.a.movsxd_rm32(Reg::Rcx, Reg::Rsi, d + 4);
                        } else {
                            self.a.mov_rm(false, Reg::Rax, Reg::Rsi, d);
                            self.a.mov_rm(false, Reg::Rcx, Reg::Rsi, d + 4);
                        }
                        self.write_zr(rt, Reg::Rax);
                        self.write_zr(rt2, Reg::Rcx);
                    }
                }
                T1MemRunOp::Store { size, rt } => {
                    let r_rt = if !self.shadow && rt < 31 {
                        self.read_zr_reg(rt, Reg::Rax, 0).1
                    } else {
                        self.read_zr_into(rt, Reg::Rax, None);
                        Reg::Rax
                    };
                    match size {
                        0 => self.a.mov_mr8(Reg::Rsi, d, r_rt),
                        1 => self.a.mov_mr16(Reg::Rsi, d, r_rt),
                        2 => self.a.mov_mr(false, Reg::Rsi, d, r_rt),
                        _ => self.a.mov_mr(true, Reg::Rsi, d, r_rt),
                    }
                }
                T1MemRunOp::StorePair { size, rt, rt2 } => {
                    let (r1, r2) = if !self.shadow {
                        let (b1, r1) = if rt < 31 {
                            self.read_zr_reg(rt, Reg::Rax, 0)
                        } else {
                            self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                            (0, Reg::Rax)
                        };
                        let r2 = if rt2 < 31 {
                            self.read_zr_reg(rt2, Reg::Rcx, b1).1
                        } else {
                            self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
                            Reg::Rcx
                        };
                        (r1, r2)
                    } else {
                        self.read_zr_into(rt, Reg::Rax, None);
                        self.read_zr_into(rt2, Reg::Rcx, None);
                        (Reg::Rax, Reg::Rcx)
                    };
                    if size == 3 {
                        self.a.mov_mr(true, Reg::Rsi, d, r1);
                        self.a.mov_mr(true, Reg::Rsi, d + 8, r2);
                    } else {
                        self.a.mov_mr(false, Reg::Rsi, d, r1);
                        self.a.mov_mr(false, Reg::Rsi, d + 4, r2);
                    }
                }
            }
        }
        // Apply base writeback on fast path after all memory accesses succeeded.
        if run.pre_off != 0 || run.post_off != 0 {
            let keep_sp =
                self.sp_aligned_known && run.rn == 31 && ((run.pre_off + run.post_off) & 15 == 0);
            if run.post_off != 0 {
                self.a.add_ri(true, Reg::Rdx, run.post_off as i32);
            }
            self.write_sp(run.rn, Reg::Rdx);
            if keep_sp {
                self.sp_aligned_known = true;
            }
        }

        let cache_after = self.cache;
        self.stubs.push(ColdStub::MemRunMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            idx,
            retired_before,
            user,
            run,
            cache_before,
            cache_after,
        });
        self.a.bind(merge_lbl);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_scalar_load(
        &mut self,
        size: u8,
        data: Data,
        rt: u8,
        wb: WritebackKind,
        user: bool,
        idx: usize,
        retired_before: i64,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rax, bytes, Access::Read, user, miss_lbl);
        match (data, size) {
            (Data::Zero, 0) => self.a.movzx_rm8(Reg::Rax, Reg::Rax, 0),
            (Data::Zero, 1) => self.a.movzx_rm16(Reg::Rax, Reg::Rax, 0),
            (Data::Zero, 2) => self.a.mov_rm(false, Reg::Rax, Reg::Rax, 0),
            (Data::Zero, _) => self.a.mov_rm(true, Reg::Rax, Reg::Rax, 0),
            (Data::Sign64, 0) => self.a.movsx_rm8(true, Reg::Rax, Reg::Rax, 0),
            (Data::Sign64, 1) => self.a.movsx_rm16(true, Reg::Rax, Reg::Rax, 0),
            (Data::Sign64, 2) => self.a.movsxd_rm32(Reg::Rax, Reg::Rax, 0),
            (Data::Sign64, _) => self.a.mov_rm(true, Reg::Rax, Reg::Rax, 0),
            (Data::Sign32, 0) => self.a.movsx_rm8(false, Reg::Rax, Reg::Rax, 0),
            (Data::Sign32, 1) => self.a.movsx_rm16(false, Reg::Rax, Reg::Rax, 0),
            (Data::Sign32, _) => self.a.mov_rm(false, Reg::Rax, Reg::Rax, 0),
            (Data::Vector, _) => unreachable!(),
        }
        self.stubs.push(ColdStub::LoadMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            idx,
            retired_before,
            size,
            data,
            user,
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.write_zr(rt, Reg::Rax);
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_scalar_store(
        &mut self,
        size: u8,
        wb: WritebackKind,
        user: bool,
        idx: usize,
        retired_before: i64,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, bytes, Access::Write, user, miss_lbl);
        match size {
            0 => self.a.mov_mr8(Reg::Rsi, 0, Reg::Rax),
            1 => self.a.mov_mr16(Reg::Rsi, 0, Reg::Rax),
            2 => self.a.mov_mr(false, Reg::Rsi, 0, Reg::Rax),
            _ => self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax),
        }
        self.stubs.push(ColdStub::StoreMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            idx,
            retired_before,
            bytes: bytes as u32,
            user,
            wb,
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.apply_writeback(wb, Reg::Rdx);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_scalar_load_pair(
        &mut self,
        size: u8,
        signed: bool,
        rt: u8,
        rt2: u8,
        wb: WritebackKind,
        idx: usize,
        retired_before: i64,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rsi,
            2 * elem,
            Access::Read,
            self.user(),
            miss_lbl,
        );
        if size == 3 {
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 8);
        } else if signed {
            self.a.movsxd_rm32(Reg::Rax, Reg::Rsi, 0);
            self.a.movsxd_rm32(Reg::Rcx, Reg::Rsi, 4);
        } else {
            self.a.mov_rm(false, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(false, Reg::Rcx, Reg::Rsi, 4);
        }
        self.stubs.push(ColdStub::LoadPairMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            idx,
            retired_before,
            size,
            signed,
            user: self.user(),
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.write_zr(rt, Reg::Rax);
        self.write_zr(rt2, Reg::Rcx);
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_scalar_store_pair(
        &mut self,
        size: u8,
        wb: WritebackKind,
        idx: usize,
        retired_before: i64,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rdi,
            2 * elem,
            Access::Write,
            self.user(),
            miss_lbl,
        );
        if size == 3 {
            self.a.mov_mr(true, Reg::Rdi, 0, Reg::Rax);
            self.a.mov_mr(true, Reg::Rdi, 8, Reg::Rsi);
        } else {
            self.a.mov_mr(false, Reg::Rdi, 0, Reg::Rax);
            self.a.mov_mr(false, Reg::Rdi, 4, Reg::Rsi);
        }
        self.stubs.push(ColdStub::StorePairMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            idx,
            retired_before,
            size,
            user: self.user(),
            wb,
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_vec_load(
        &mut self,
        size: u8,
        rt: u8,
        wb: WritebackKind,
        user: bool,
        idx: usize,
        retired_before: i64,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, bytes, Access::Read, user, miss_lbl);
        let voff = OFF_V0 + ((rt & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 8);
            self.a.mov_mr(true, CPU_REG, voff, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, voff + 8, Reg::Rcx);
        } else {
            match size {
                0 => self.a.movzx_rm8(Reg::Rax, Reg::Rsi, 0),
                1 => self.a.movzx_rm16(Reg::Rax, Reg::Rsi, 0),
                2 => self.a.mov_rm(false, Reg::Rax, Reg::Rsi, 0),
                _ => self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0),
            }
            self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
            self.a.mov_mr(true, CPU_REG, voff, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, voff + 8, Reg::Rcx);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_vec_store(
        &mut self,
        size: u8,
        rt: u8,
        wb: WritebackKind,
        user: bool,
        idx: usize,
        retired_before: i64,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, bytes, Access::Write, user, miss_lbl);
        let voff = OFF_V0 + ((rt & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, voff);
            self.a.mov_rm(true, Reg::Rcx, CPU_REG, voff + 8);
            self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax);
            self.a.mov_mr(true, Reg::Rsi, 8, Reg::Rcx);
        } else {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, voff);
            match size {
                0 => self.a.mov_mr8(Reg::Rsi, 0, Reg::Rax),
                1 => self.a.mov_mr16(Reg::Rsi, 0, Reg::Rax),
                2 => self.a.mov_mr(false, Reg::Rsi, 0, Reg::Rax),
                _ => self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax),
            }
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_vec_load_pair(
        &mut self,
        size: u8,
        rt: u8,
        rt2: u8,
        wb: WritebackKind,
        idx: usize,
        retired_before: i64,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rsi,
            2 * elem,
            Access::Read,
            self.user(),
            miss_lbl,
        );
        let v1 = OFF_V0 + ((rt & 31) as i32) * 16;
        let v2 = OFF_V0 + ((rt2 & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 8);
            self.a.mov_mr(true, CPU_REG, v1, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, v1 + 8, Reg::Rcx);
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 16);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 24);
            self.a.mov_mr(true, CPU_REG, v2, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, v2 + 8, Reg::Rcx);
        } else {
            let wide = size == 3;
            let step = elem as i32;
            self.a.mov_rm(wide, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(wide, Reg::Rcx, Reg::Rsi, step);
            self.a.xor_rr(false, Reg::Rdi, Reg::Rdi);
            self.a.mov_mr(true, CPU_REG, v1, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, v1 + 8, Reg::Rdi);
            self.a.mov_mr(true, CPU_REG, v2, Reg::Rcx);
            self.a.mov_mr(true, CPU_REG, v2 + 8, Reg::Rdi);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_vec_store_pair(
        &mut self,
        size: u8,
        rt: u8,
        rt2: u8,
        wb: WritebackKind,
        idx: usize,
        retired_before: i64,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.push_cold_exit(idx, retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rsi,
            2 * elem,
            Access::Write,
            self.user(),
            miss_lbl,
        );
        let v1 = OFF_V0 + ((rt & 31) as i32) * 16;
        let v2 = OFF_V0 + ((rt2 & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, v1);
            self.a.mov_rm(true, Reg::Rcx, CPU_REG, v1 + 8);
            self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax);
            self.a.mov_mr(true, Reg::Rsi, 8, Reg::Rcx);
            self.a.mov_rm(true, Reg::Rax, CPU_REG, v2);
            self.a.mov_rm(true, Reg::Rcx, CPU_REG, v2 + 8);
            self.a.mov_mr(true, Reg::Rsi, 16, Reg::Rax);
            self.a.mov_mr(true, Reg::Rsi, 24, Reg::Rcx);
        } else {
            let wide = size == 3;
            let step = elem as i32;
            self.a.mov_rm(wide, Reg::Rax, CPU_REG, v1);
            self.a.mov_rm(wide, Reg::Rcx, CPU_REG, v2);
            self.a.mov_mr(wide, Reg::Rsi, 0, Reg::Rax);
            self.a.mov_mr(wide, Reg::Rsi, step, Reg::Rcx);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    fn emit_move_sys(&mut self, reg: u16, rt: u8, write: bool) {
        let off = match reg {
            TPIDR_EL0 => Some(OFF_TPIDR_EL0),
            TPIDRRO_EL0 => Some(OFF_TPIDRRO_EL0),
            TPIDR_EL1 => Some(OFF_TPIDR_EL1),
            SPSR_EL1 => Some(OFF_SPSR),
            ELR_EL1 => Some(OFF_ELR),
            ESR_EL1 => Some(OFF_ESR),
            FAR_EL1 => Some(OFF_FAR),
            SP_EL0 => Some(OFF_BANKED_SP0),
            TTBR0_EL1 if !write => Some(OFF_TTBR0),
            TTBR1_EL1 if !write => Some(OFF_TTBR1),
            CNTV_CVAL_EL0 if !write => Some(OFF_CNTV_COMPARE),
            _ => None,
        };
        if let Some(off) = off {
            if write {
                self.read_zr_into(rt, Reg::Rax, None);
                self.a.mov_mr(true, CPU_REG, off, Reg::Rax);
            } else {
                self.a.mov_rm(true, Reg::Rax, CPU_REG, off);
                self.write_zr(rt, Reg::Rax);
            }
            return;
        }
        match reg {
            VBAR_EL1 => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.and_ri(true, Reg::Rax, !0x7ff);
                    self.a.mov_mr(true, CPU_REG, OFF_VBAR, Reg::Rax);
                } else {
                    self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_VBAR);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            CURRENT_EL => {
                self.a.mov_ri32(Reg::Rax, 4);
                self.write_zr(rt, Reg::Rax);
            }
            CTR_EL0 => {
                self.a.mov_ri64(Reg::Rax, CTR);
                self.write_zr(rt, Reg::Rax);
            }
            CNTFRQ_EL0 => {
                self.a.mov_ri64(Reg::Rax, TIMER_HZ);
                self.write_zr(rt, Reg::Rax);
            }
            CNTVCT_EL0 | CNTPCT_EL0 => {
                self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                self.write_zr(rt, Reg::Rax);
            }
            CNTV_CTL_EL0 => {
                self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
                self.a.cmp_rm(true, Reg::Rax, CPU_REG, OFF_CNTV_COMPARE);
                self.a.setcc(Cc::Ae, Reg::Rcx);
                self.a.shl_ri(false, Reg::Rcx, 2);
                self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_CNTV_CONTROL);
                self.a.or_rr(true, Reg::Rax, Reg::Rcx);
                self.write_zr(rt, Reg::Rax);
            }
            CNTV_TVAL_EL0 => {
                self.emit_call_tramp(self.tramp.clock_now, Reg::Rax);
                self.a.mov_rm(true, Reg::Rcx, CPU_REG, OFF_CNTV_COMPARE);
                self.a.sub_rr(true, Reg::Rcx, Reg::Rax);
                self.a.mov_rr(false, Reg::Rax, Reg::Rcx);
                self.write_zr(rt, Reg::Rax);
            }
            FPCR => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.and_ri(false, Reg::Rax, FPCR_MASK as i32);
                    self.a.mov_mr(false, CPU_REG, OFF_FPCR, Reg::Rax);
                } else {
                    self.a.mov_rm(false, Reg::Rax, CPU_REG, OFF_FPCR);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            FPSR => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.and_ri(false, Reg::Rax, FPSR_MASK as i32);
                    self.a.mov_mr(false, CPU_REG, OFF_FPSR, Reg::Rax);
                } else {
                    self.a.mov_rm(false, Reg::Rax, CPU_REG, OFF_FPSR);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            DAIF => {
                self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_DAIF);
                self.a.shl_ri(false, Reg::Rax, 6);
                self.write_zr(rt, Reg::Rax);
            }
            DCZID_EL0 => {
                let dczid = dczid_value(self.user(), self.flags & FLAG_DZE != 0);
                self.a.mov_ri64(Reg::Rax, dczid);
                self.write_zr(rt, Reg::Rax);
            }
            NZCV => {
                if write {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.a.shr_ri(true, Reg::Rax, 28);
                    self.a.and_ri(false, Reg::Rax, 15);
                    self.a.mov_mr8(CPU_REG, OFF_NZCV, Reg::Rax);
                } else {
                    self.a.movzx_rm8(Reg::Rax, CPU_REG, OFF_NZCV);
                    self.a.shl_ri(true, Reg::Rax, 28);
                    self.write_zr(rt, Reg::Rax);
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_cold_stubs(&mut self) {
        let stubs = std::mem::take(self.stubs);
        for stub in stubs {
            // Returning to T0 at the first uncommitted instruction avoids
            // calling any host function from the private VM.
            let stub = if self.shadow {
                match stub {
                    ColdStub::LoadMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::StoreMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::LoadPairMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::StorePairMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::LdarMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::StlrMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::SyncEpochsMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache,
                        ..
                    }
                    | ColdStub::MemRunMiss {
                        lbl,
                        idx,
                        retired_before,
                        cache_before: cache,
                        ..
                    } => ColdStub::Exit {
                        lbl,
                        idx,
                        extra_retired: retired_before,
                        cache,
                        code: EXIT_FALLBACK,
                    },
                    other => other,
                }
            } else {
                stub
            };
            match stub {
                ColdStub::Exit {
                    lbl,
                    idx,
                    extra_retired,
                    code,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, extra_retired as u32);
                    self.a.mov_ri32(Reg::Rdx, code as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::SyncEpochsMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    cache,
                } => {
                    self.a.bind(lbl);
                    self.emit_call_tramp(self.tramp.sync_tlb, Reg::Rax);
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, merge);
                    cache.emit_flush_snapshot(self.a);
                    self.emit_insn_pc(Reg::Rax, idx + 1);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_CONTINUE as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::LdarMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    size,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.a.mov_ri32(Reg::Rcx, size as u32);
                    self.emit_call_tramp(self.tramp.ldar_miss, Reg::Rax);
                    let fault_lbl = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, fault_lbl);
                    self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
                    self.a.jmp(merge);
                    self.a.bind(fault_lbl);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::StlrMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    size,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.a.mov_ri32(Reg::Rcx, size as u32);
                    self.emit_call_tramp(self.tramp.stlr_miss, Reg::Rdi);
                    self.emit_store_tramp_epilogue(merge, idx, retired_before, WritebackKind::None);
                }
                ColdStub::LseCasMiss {
                    clear_lbl,
                    miss_lbl,
                    merge,
                    idx,
                    retired_before,
                    size,
                    rs,
                    rt,
                    cache,
                } => {
                    self.a.bind(clear_lbl);
                    let skip = self.a.label();
                    self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
                    self.a.jcc_short(Cc::E, skip);
                    self.a.mov_mi64_zero(Reg::Rdi, 0);
                    self.a.bind(skip);
                    self.a.bind(miss_lbl);
                    cache.emit_flush_snapshot(self.a);
                    if rs == 31 {
                        self.a.mov_ri64(Reg::Rax, 0);
                    } else {
                        self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(rs));
                    }
                    if rt == 31 {
                        self.a.mov_ri64(Reg::Rsi, 0);
                    } else {
                        self.a.mov_rm(true, Reg::Rsi, CPU_REG, gpr_off(rt));
                    }
                    self.a.mov_ri32(Reg::Rcx, size as u32);
                    self.emit_call_tramp(self.tramp.lse_cas_miss, Reg::Rdi);
                    let non_ok = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, non_ok);
                    self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
                    self.a.jmp(merge);
                    self.a.bind(non_ok);
                    let smc_lbl = self.a.label();
                    self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
                    self.a.jcc_short(Cc::E, smc_lbl);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                    self.a.bind(smc_lbl);
                    if rs < 31 {
                        self.a.mov_mr(true, CPU_REG, gpr_off(rs), Reg::Rcx);
                    }
                    self.emit_insn_pc(Reg::Rax, idx + 1);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_CONTINUE as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::LseRmwMiss {
                    clear_lbl,
                    miss_lbl,
                    merge,
                    idx,
                    retired_before,
                    packed,
                    rs,
                    rt,
                    cache,
                } => {
                    self.a.bind(clear_lbl);
                    let skip = self.a.label();
                    self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
                    self.a.jcc_short(Cc::E, skip);
                    self.a.mov_mi64_zero(Reg::Rdi, 0);
                    self.a.bind(skip);
                    self.a.bind(miss_lbl);
                    cache.emit_flush_snapshot(self.a);
                    if rs == 31 {
                        self.a.mov_ri64(Reg::Rax, 0);
                    } else {
                        self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(rs));
                    }
                    self.a.mov_ri32(Reg::Rcx, packed);
                    self.emit_call_tramp(self.tramp.lse_rmw_miss, Reg::Rdi);
                    let non_ok = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, non_ok);
                    self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
                    self.a.jmp(merge);
                    self.a.bind(non_ok);
                    let smc_lbl = self.a.label();
                    self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
                    self.a.jcc_short(Cc::E, smc_lbl);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                    self.a.bind(smc_lbl);
                    if rt < 31 {
                        self.a.mov_mr(true, CPU_REG, gpr_off(rt), Reg::Rcx);
                    }
                    self.emit_insn_pc(Reg::Rax, idx + 1);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_CONTINUE as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::Promote { lbl, ret_lbl } => {
                    self.a.bind(lbl);
                    self.a.mov_ri32(Reg::Rcx, self.flags as u32);
                    self.emit_call_tramp(self.tramp.promote, Reg::Rax);
                    self.a.jmp(ret_lbl);
                }
                ColdStub::CacheMaintMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    cache,
                } => {
                    self.a.bind(lbl);
                    self.a.mov_ri32(Reg::Rcx, 0);
                    self.emit_call_tramp(self.tramp.cache_maint, Reg::Rax);
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, merge);
                    cache.emit_flush_snapshot(self.a);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::CacheMaintNonOk {
                    lbl,
                    idx,
                    retired_before,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    let smc_lbl = self.a.label();
                    self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
                    self.a.jcc_short(Cc::E, smc_lbl);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                    self.a.bind(smc_lbl);
                    self.emit_insn_pc(Reg::Rax, idx + 1);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_CONTINUE as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::LoadMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    size,
                    data,
                    user,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.a.mov_ri32(Reg::Rcx, 1u32 << size);
                    self.a.mov_ri32(Reg::Rsi, user as u32);
                    self.emit_call_tramp(self.tramp.load_miss, Reg::Rax);
                    let fault_lbl = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, fault_lbl);
                    match (data, size) {
                        (Data::Sign64, 0) => self.a.movsx_rr8(true, Reg::Rax, Reg::Rcx),
                        (Data::Sign64, 1) => self.a.movsx_rr16(true, Reg::Rax, Reg::Rcx),
                        (Data::Sign64, 2) => self.a.movsxd_rr32(Reg::Rax, Reg::Rcx),
                        (Data::Sign32, 0) => self.a.movsx_rr8(false, Reg::Rax, Reg::Rcx),
                        (Data::Sign32, 1) => self.a.movsx_rr16(false, Reg::Rax, Reg::Rcx),
                        (Data::Sign32, _) => self.a.mov_rr(false, Reg::Rax, Reg::Rcx),
                        _ => self.a.mov_rr(true, Reg::Rax, Reg::Rcx),
                    }
                    self.a.jmp(merge);
                    self.a.bind(fault_lbl);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::StoreMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    bytes,
                    user,
                    wb,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.a.mov_ri32(Reg::Rcx, bytes);
                    self.a.mov_ri32(Reg::Rsi, user as u32);
                    self.emit_call_tramp(self.tramp.store_miss, Reg::Rdi);
                    self.emit_store_tramp_epilogue(merge, idx, retired_before, wb);
                }
                ColdStub::LoadPairMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    size,
                    signed,
                    user,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.a.mov_ri32(Reg::Rcx, size as u32);
                    self.a.mov_ri32(Reg::Rax, signed as u32);
                    self.a.mov_ri32(Reg::Rsi, user as u32);
                    self.emit_call_tramp(self.tramp.ldp_miss, Reg::Rdi);
                    let fault_lbl = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, fault_lbl);
                    self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
                    self.a.mov_rr(true, Reg::Rcx, Reg::Rsi);
                    self.a.jmp(merge);
                    self.a.bind(fault_lbl);
                    self.emit_insn_pc(Reg::Rax, idx);
                    self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
                    self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::StorePairMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    size,
                    user,
                    wb,
                    cache,
                } => {
                    self.a.bind(lbl);
                    cache.emit_flush_snapshot(self.a);
                    self.a
                        .mov_ri32(Reg::Rcx, (size as u32) | ((user as u32) << 8));
                    self.emit_call_tramp(self.tramp.stp_miss, Reg::Rdi);
                    self.emit_store_tramp_epilogue(merge, idx, retired_before, wb);
                }
                ColdStub::SelfLoopExit {
                    lbl,
                    next_pc_idx,
                    block_insns,
                    cache,
                    pack_flags,
                    intra_lbl,
                    direct_lbl,
                } => {
                    self.a.bind(lbl);
                    if let Some(kind) = pack_flags {
                        self.emit_pack_eflags(kind);
                    }
                    cache.emit_flush_snapshot(self.a);
                    if let Some(target_lbl) = intra_lbl {
                        self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                        self.a.jmp(target_lbl);
                    } else if let Some(d_lbl) = direct_lbl {
                        self.a.jmp(d_lbl);
                    } else {
                        self.emit_insn_pc(Reg::Rax, next_pc_idx);
                        self.a.mov_ri64(Reg::Rcx, block_insns as u64);
                        self.a.mov_ri64(Reg::Rdx, EXIT_CONTINUE);
                        self.a.jmp(self.exit_lbl);
                    }
                }
                ColdStub::DirectExit {
                    lbl,
                    target_idx,
                    block_insns,
                } => {
                    self.a.bind(lbl);
                    let cd_zero_lbl = self.a.label();
                    let patch_lbl = self.a.label();
                    self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                    self.a.jcc_short(Cc::Le, cd_zero_lbl);

                    // Fast path (`countdown > 0`): update `ENTRY_PC_REG` in-place and
                    // execute the 8B-aligned patchable `JMP rel32` staying in the T1 frame!
                    let delta = ((target_idx as i64) - (self.start_idx as i64)) * 4;
                    if delta != 0 {
                        self.a.add_ri(true, ENTRY_PC_REG, delta as i32);
                    }

                    self.a.align(8);
                    self.a.bind(patch_lbl);
                    self.a.nop8();
                    self.a.lea_rip(Reg::Rdx, patch_lbl);
                    self.a.mov_ri32(Reg::Rcx, (1u32 << 8) | (self.flags as u32));
                    self.emit_jmp_tramp(self.tramp.link_direct_t1, Reg::Rax);

                    self.a.bind(cd_zero_lbl);
                    self.emit_insn_pc(Reg::Rax, target_idx);
                    self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
                    self.a.xor_rr(false, Reg::Rdx, Reg::Rdx);
                    self.a.jmp(self.exit_lbl);
                }
                ColdStub::RsbPatch {
                    lbl,
                    merge,
                    slot_lbl,
                } => {
                    self.a.bind(lbl);
                    // `rdx` already holds `ret_va`; `rsb_patch` preserves `rdx` and returns `rax`.
                    self.a.lea_rip(Reg::Rcx, slot_lbl);
                    self.a.mov_ri32(Reg::R8, (1u32 << 8) | (self.flags as u32));
                    self.emit_call_tramp(self.tramp.rsb_patch, Reg::Rdi);
                    self.a.mov_rr(false, Reg::Rcx, Reg::Rax);
                    self.a.jmp(merge);
                }
                ColdStub::MemRunMiss {
                    lbl,
                    merge,
                    idx,
                    retired_before,
                    user,
                    run,
                    cache_before,
                    cache_after,
                } => {
                    self.a.bind(lbl);
                    // Flush all pre-run dirty cache slots and preserve `va_base` (`rdx`) on stack.
                    cache_before.emit_flush_snapshot(self.a);
                    self.a.mov_mr(true, Reg::Rsp, STACK_SCRATCH, Reg::Rdx);

                    for (k, item) in run.items[..run.len].iter().enumerate() {
                        let cur_idx = idx + k;
                        let cur_ret = retired_before + (k as i64);
                        let item_wb = if k == 0 && run.pre_off != 0 {
                            WritebackKind::Pre(run.rn)
                        } else if k + 1 == run.len && run.post_off != 0 {
                            WritebackKind::Post(run.rn, run.post_off as i32)
                        } else {
                            WritebackKind::None
                        };
                        self.a.mov_rm(true, Reg::Rdx, Reg::Rsp, STACK_SCRATCH);
                        if item.off != 0 {
                            self.a.add_ri(true, Reg::Rdx, item.off as i32);
                        }
                        match item.op {
                            T1MemRunOp::Load { size, data, rt } => {
                                self.a.mov_ri32(Reg::Rcx, 1u32 << size);
                                self.a.mov_ri32(Reg::Rsi, user as u32);
                                self.emit_call_tramp(self.tramp.load_miss, Reg::Rax);
                                let fault_lbl = self.a.label();
                                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                                self.a.jcc_short(Cc::Ne, fault_lbl);
                                // `rcx` holds loaded value; sign-extend if needed and store to `Cpu`.
                                match (data, size) {
                                    (Data::Sign64, 0) => self.a.movsx_rr8(true, Reg::Rcx, Reg::Rcx),
                                    (Data::Sign64, 1) => {
                                        self.a.movsx_rr16(true, Reg::Rcx, Reg::Rcx)
                                    }
                                    (Data::Sign64, 2) => self.a.movsxd_rr32(Reg::Rcx, Reg::Rcx),
                                    (Data::Sign32, 0) => {
                                        self.a.movsx_rr8(false, Reg::Rcx, Reg::Rcx)
                                    }
                                    (Data::Sign32, 1) => {
                                        self.a.movsx_rr16(false, Reg::Rcx, Reg::Rcx)
                                    }
                                    (Data::Sign32, _) => self.a.mov_rr(false, Reg::Rcx, Reg::Rcx),
                                    _ => {}
                                }
                                if rt < 31 {
                                    self.a.mov_mr(true, CPU_REG, gpr_off(rt), Reg::Rcx);
                                }
                                let next_lbl = self.a.label();
                                self.a.jmp_short(next_lbl);
                                self.a.bind(fault_lbl);
                                self.emit_insn_pc(Reg::Rax, cur_idx);
                                self.a.mov_ri32(Reg::Rcx, (cur_ret + 1) as u32);
                                self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                                self.a.jmp(self.exit_lbl);
                                self.a.bind(next_lbl);
                            }
                            T1MemRunOp::LoadPair {
                                size,
                                signed,
                                rt,
                                rt2,
                            } => {
                                self.a.mov_ri32(Reg::Rcx, size as u32);
                                self.a.mov_ri32(Reg::Rax, signed as u32);
                                self.a.mov_ri32(Reg::Rsi, user as u32);
                                self.emit_call_tramp(self.tramp.ldp_miss, Reg::Rdi);
                                let fault_lbl = self.a.label();
                                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                                self.a.jcc_short(Cc::Ne, fault_lbl);
                                if rt < 31 {
                                    self.a.mov_mr(true, CPU_REG, gpr_off(rt), Reg::Rcx);
                                }
                                if rt2 < 31 {
                                    self.a.mov_mr(true, CPU_REG, gpr_off(rt2), Reg::Rsi);
                                }
                                let next_lbl = self.a.label();
                                self.a.jmp_short(next_lbl);
                                self.a.bind(fault_lbl);
                                self.emit_insn_pc(Reg::Rax, cur_idx);
                                self.a.mov_ri32(Reg::Rcx, (cur_ret + 1) as u32);
                                self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
                                self.a.jmp(self.exit_lbl);
                                self.a.bind(next_lbl);
                            }
                            T1MemRunOp::Store { size, rt } => {
                                if rt < 31 {
                                    self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(rt));
                                } else {
                                    self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                                }
                                self.a.mov_ri32(Reg::Rcx, 1u32 << size);
                                self.a.mov_ri32(Reg::Rsi, user as u32);
                                self.emit_call_tramp(self.tramp.store_miss, Reg::Rdi);
                                let next_lbl = self.a.label();
                                self.emit_store_tramp_epilogue(next_lbl, cur_idx, cur_ret, item_wb);
                                self.a.bind(next_lbl);
                            }
                            T1MemRunOp::StorePair { size, rt, rt2 } => {
                                if rt < 31 {
                                    self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(rt));
                                } else {
                                    self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                                }
                                if rt2 < 31 {
                                    self.a.mov_rm(true, Reg::Rsi, CPU_REG, gpr_off(rt2));
                                } else {
                                    self.a.xor_rr(false, Reg::Rsi, Reg::Rsi);
                                }
                                self.a
                                    .mov_ri32(Reg::Rcx, (size as u32) | ((user as u32) << 8));
                                self.emit_call_tramp(self.tramp.stp_miss, Reg::Rdi);
                                let next_lbl = self.a.label();
                                self.emit_store_tramp_epilogue(next_lbl, cur_idx, cur_ret, item_wb);
                                self.a.bind(next_lbl);
                            }
                        }
                        // Commit item-scoped pre/post writeback immediately upon success so
                        // any subsequent item fault observes exact architectural base state.
                        match item_wb {
                            WritebackKind::None => {}
                            WritebackKind::Pre(r) => {
                                if r == 31 {
                                    self.a.mov_rr(true, SP_REG, Reg::Rdx);
                                } else {
                                    self.a.mov_mr(true, CPU_REG, gpr_off(r), Reg::Rdx);
                                }
                            }
                            WritebackKind::Post(r, off) => {
                                if off != 0 {
                                    self.a.add_ri(true, Reg::Rdx, off);
                                }
                                if r == 31 {
                                    self.a.mov_rr(true, SP_REG, Reg::Rdx);
                                } else {
                                    self.a.mov_mr(true, CPU_REG, gpr_off(r), Reg::Rdx);
                                }
                            }
                        }
                    }

                    // Reload `cache_after` slots from `Cpu` so both fast and miss paths
                    // enter `merge` with identical `CACHE_REGS` contents.
                    for (slot_i, c) in cache_after.slots[..cache_after.cap()].iter().enumerate() {
                        if !c.is_empty() {
                            self.a
                                .mov_rm(true, CACHE_REGS[slot_i], CPU_REG, gpr_off(c.guest));
                        }
                    }
                    self.a.jmp(merge);
                }
            }
        }
    }

    fn emit_store_tramp_epilogue(
        &mut self,
        merge: Label,
        idx: usize,
        retired_before: i64,
        wb: WritebackKind,
    ) {
        let smc_lbl = self.a.label();
        let fault_lbl = self.a.label();
        self.a.test_rr(true, Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, merge);
        self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
        self.a.jcc_short(Cc::E, smc_lbl);

        self.a.bind(fault_lbl);
        self.emit_insn_pc(Reg::Rax, idx);
        self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
        self.a.mov_ri32(Reg::Rdx, EXIT_FAULT as u32);
        self.a.jmp(self.exit_lbl);

        self.a.bind(smc_lbl);
        match wb {
            WritebackKind::None => {}
            WritebackKind::Pre(rn) => {
                if rn == 31 {
                    self.a.mov_rr(true, SP_REG, Reg::Rdx);
                } else {
                    self.a.mov_mr(true, CPU_REG, gpr_off(rn), Reg::Rdx);
                }
            }
            WritebackKind::Post(rn, offset) => {
                if offset != 0 {
                    self.a.add_ri(true, Reg::Rdx, offset);
                }
                if rn == 31 {
                    self.a.mov_rr(true, SP_REG, Reg::Rdx);
                } else {
                    self.a.mov_mr(true, CPU_REG, gpr_off(rn), Reg::Rdx);
                }
            }
        }
        self.emit_insn_pc(Reg::Rax, idx + 1);
        self.a.mov_ri32(Reg::Rcx, (retired_before + 1) as u32);
        self.a.mov_ri32(Reg::Rdx, EXIT_CONTINUE as u32);
        self.a.jmp(self.exit_lbl);
    }
}
