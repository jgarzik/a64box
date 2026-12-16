use super::cache::*;
use super::helpers::*;
use super::lift;
use super::state::*;
use super::t1::T1Trampolines;
use super::*;
use crate::cpu::decode::Insn;
use crate::cpu::tests::machine;
use crate::ram::Ram;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, types::I64};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, control::ControlPlane};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::sync::Arc;

fn test_meta(
    phys_addr: u64,
    flags: u8,
    pfn: usize,
    page_epoch: u64,
    ic_all_epoch: u64,
) -> BlockMeta {
    BlockMeta {
        phys_addr,
        flags,
        pfn,
        page_epoch,
        ic_all_epoch,
    }
}

#[test]
fn wx_arena_publishes_and_executes_cranelift_code_with_ram_coherency() {
    let (mut cpu, board) = machine();
    let cache = JitCache::new(Arc::clone(&board.ram), 1).unwrap();

    // Build a tiny Cranelift function matching `JitFn`:
    //   cpu.arch.x[0] = cpu.arch.x[0].wrapping_add(41); return EXIT_CONTINUE;
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", "speed").unwrap();
    let isa = cranelift_native::builder()
        .unwrap()
        .finish(settings::Flags::new(flag_builder))
        .unwrap();
    let mut ctx = Context::new();
    ctx.func.signature.call_conv = isa.default_call_conv();
    ctx.func.signature.params.push(AbiParam::new(I64));
    ctx.func.signature.params.push(AbiParam::new(I64));
    ctx.func.signature.returns.push(AbiParam::new(I64));

    let mut fbc = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fbc);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let cpu_ptr = builder.block_params(entry)[0];
    let x0 = builder.ins().load(I64, MemFlagsData::trusted(), cpu_ptr, 0);
    let next = builder.ins().iadd_imm_s(x0, 41);
    builder
        .ins()
        .store(MemFlagsData::trusted(), next, cpu_ptr, 0);
    let ret = builder.ins().iconst(I64, EXIT_CONTINUE as i64);
    builder.ins().return_(&[ret]);
    builder.seal_all_blocks();
    builder.finalize(isa.frontend_config());

    let code = ctx.compile(&*isa, &mut ControlPlane::default()).unwrap();
    let pa = 0x4000_0000u64;
    let pfn = board.ram.pfn(pa).unwrap();
    board.ram.mark_code_page(pfn);
    let page_epoch = board.ram.page_epoch(pfn);
    let ic = board.ram.ic_all_epoch();
    let f = cache
        .publish(test_meta(pa, 0, pfn, page_epoch, ic), code.code_buffer())
        .unwrap();
    assert_eq!(cache.compiled_count(), 1);

    // Exercise L1 cache lookup, ASID-slot isolation, 2-hash page Bloom filter, and O(1) epoch invalidation.
    let mut l1 = JitL1::default();
    assert!(l1.lookup(pa, 0).is_none());
    assert!(!l1.may_contain_page(pa));
    l1.insert(pa, 0, cache.rx_base(), f, 2);
    assert!(l1.lookup(pa, 0).is_some());
    assert!(l1.may_contain_page(pa));
    // Tagged alias in the top byte must match the same page Bloom entry.
    assert!(l1.may_contain_page(pa | (0xab << 56)));
    assert!(l1.lookup(pa, 1).is_none());
    // Switching to another ASID slot hides slot 0's entry without wiping it.
    let other_va = pa + 0x100;
    let ep_before = l1.epoch();
    l1.set_asid_slot(3);
    assert_eq!(l1.epoch(), ep_before);
    assert!(l1.lookup(pa, 0).is_none());
    l1.insert(other_va, 0, cache.rx_base(), f, 2);
    assert!(l1.lookup(other_va, 0).is_some());
    // Switching back to slot 0 restores `pa` still warm while isolating `other_va`.
    l1.set_asid_slot(0);
    assert!(l1.lookup(pa, 0).is_some());
    assert!(l1.lookup(other_va, 0).is_none());
    // Full invalidation drops all ASID slots and clears the page Bloom filter.
    l1.invalidate();
    assert_ne!(l1.epoch(), ep_before);
    assert!(l1.lookup(pa, 0).is_none());
    l1.set_asid_slot(3);
    assert!(l1.lookup(other_va, 0).is_none());
    assert!(!l1.may_contain_page(pa));

    // Execute through the RX mapping and verify ArchState mutation.
    cpu.x[0] = 1;
    let (found, _) = cache.lookup(&board.ram, pa, 0).unwrap();
    // SAFETY: `found` was compiled by Cranelift for `JitFn`.
    let status = unsafe { found(&mut cpu as *mut Cpu, &board as *const Board) };
    assert_eq!(status, EXIT_CONTINUE);
    assert_eq!(cpu.x[0], 42);

    // Writing to the tracked code page invalidates the cached JIT entry.
    board.ram.write_bytes(pa, &[0, 0, 0, 0]).unwrap();
    assert!(cache.lookup(&board.ram, pa, 0).is_none());
}

fn write_words(board: &Board, addr: u64, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        board
            .ram
            .write_bytes(addr + 4 * i as u64, &w.to_le_bytes())
            .unwrap();
    }
}

#[test]
fn jit_tail_call_chaining_across_pages_without_stack_growth() {
    let (mut cpu, board) = machine();
    cpu.jit.mode = JitMode::Sync;

    // Page 0 (0x4000_0000): x1 += 1; b 0x4000_1000 (+0xffc = +1023 insns)
    let page0 = [0x9100_0421u32, 0x1400_03ff];
    // At 0x4000_1000: add x2, x2, #2
    // At 0x4000_1004: subs x3, x3, #1
    // At 0x4000_1008: b.ne 0x4000_0000 -> delta = -0x1008 = -1026 insns
    let imm19 = ((-1026i32) & 0x7ffff) as u32;
    let bne_back = 0x5400_0001u32 | (imm19 << 5);
    let page1 = [
        0x9100_0842u32, // add  x2, x2, #2
        0xf100_0463,    // subs x3, x3, #1
        bne_back,       // b.ne 0x4000_0000
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #0x0008
        0xd400_0002,    // hvc  #0 (PSCI_SYSTEM_OFF)
    ];
    write_words(&board, 0x4000_0000, &page0);
    write_words(&board, 0x4000_1000, &page1);
    cpu.x[3] = 50_000;
    cpu.run(&board);
    assert_eq!(cpu.x[1], 50_000);
    assert_eq!(cpu.x[2], 100_000);
    assert_eq!(cpu.x[3], 0);
    assert!(board.jit.compiled_count() >= 2);
}

#[test]
fn jit_precise_data_abort_preserves_post_index_base() {
    let (mut cpu, board) = machine();
    cpu.jit.mode = JitMode::Sync;
    cpu.sys.vbar = 0x4000_8000;
    cpu.x[1] = 0x9000_0000; // unmapped address
    cpu.x[2] = 0x55;

    // Faulting post-index store inside a JIT region: must leave x1 untouched.
    let prog = [
        0x9100_0463u32, // add  x3, x3, #1 (completes before fault)
        0xf800_8422,    // str  x2, [x1], #8 (faults -> vectors to VBAR + 0x200)
        0x9100_0463,    // add  x3, x3, #1 (must not execute)
    ];
    let vector = [
        0xd2b0_8000u32, // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #0x0008
        0xd400_0002,    // hvc  #0 (PSCI_SYSTEM_OFF)
    ];
    write_words(&board, 0x4000_0000, &prog);
    write_words(&board, 0x4000_8200, &vector);
    cpu.run(&board);
    assert_eq!(cpu.x[1], 0x9000_0000);
    assert_eq!(cpu.x[3], 1);
    assert_eq!(cpu.sys.elr, 0x4000_0004);
    assert_eq!(cpu.sys.far, 0x9000_0000);
    assert_eq!(cpu.sys.esr >> 26, 0x25);
}

#[test]
fn jit_sp_alignment_fault_and_same_page_smc_with_writeback() {
    // Part 1: SP alignment fault raised inside JIT when SCTLR.SA=1.
    {
        let (mut cpu, board) = machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.vbar = 0x4000_8000;
        cpu.regime.sctlr |= 1 << 3; // SA
        cpu.sp = 0x4001_0008; // misaligned (mod 16 == 8)

        let prog = [
            0xf940_03e1u32, // ldr  x1, [sp]
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(cpu.sys.esr >> 26, 0x26);
        assert_eq!(cpu.sys.elr, 0x4000_0000);
    }

    // Part 2: Self-modifying post-index store patches next instruction in same JIT page
    // AND preserves the post-index writeback on x2.
    {
        let (mut cpu, board) = machine();
        cpu.jit.mode = JitMode::Sync;
        let prog = [
            0xb800_4441u32, // str  w1, [x2], #4 (patches 0x4000_0004, writes x2 += 4)
            0xd280_0023,    // movz x3, #1 (overwritten with movz x3, #77)
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc  #0
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.x[1] = 0xd280_09a3; // movz x3, #77
        cpu.x[2] = 0x4000_0004;
        cpu.run(&board);
        assert_eq!(cpu.x[2], 0x4000_0008);
        assert_eq!(cpu.x[3], 77);
    }
}

#[test]
fn jit_vector_pairs_dc_zva_sysregs_and_lse_atomics() {
    let (mut cpu, board) = machine();
    cpu.profile = crate::cpu::Profile::NeoverseN1;
    cpu.jit.mode = JitMode::Sync;
    cpu.sys.cpacr = 3 << 20; // enable FP/AdvSIMD

    let data_va = 0x4002_0000u64;
    // Pre-fill 64 bytes at data_va + 0x40 with 0xaa so DC ZVA zeroes them.
    board.ram.fill_bytes(data_va + 0x40, 64, 0xaa).unwrap();
    // Initial 64-bit value for LSE CAS/LDADD at data_va + 0x80.
    board
        .ram
        .write_bytes(data_va + 0x80, &10u64.to_le_bytes())
        .unwrap();

    cpu.v[0] = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00;
    cpu.v[1] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
    cpu.x[1] = data_va;
    cpu.x[2] = data_va + 0x40;
    cpu.x[3] = data_va + 0x80;
    cpu.x[4] = 10; // CAS expected
    cpu.x[5] = 25; // CAS new
    cpu.x[6] = 17; // LDADD operand
    cpu.x[7] = 0x1234_5678_9abc_def0;

    let prog = [
        0xad00_0420u32, // stp  q0, q1, [x1]
        0xad40_0c22,    // ldp  q2, q3, [x1]
        0xd50b_7422,    // dc   zva, x2
        0xd518_d087,    // msr  tpidr_el1, x7
        0xd538_d088,    // mrs  x8, tpidr_el1
        0xc8e4_fc65,    // casal x4, x5, [x3]  (10 -> 25, x4 gets old 10)
        0xf8e6_0069,    // ldaddal x6, x9, [x3] (25 -> 42, x9 gets old 25)
        0xd503_3f9f,    // dsb  sy (Barrier)
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #0x0008
        0xd400_0002,    // hvc  #0
    ];
    write_words(&board, 0x4000_0000, &prog);
    cpu.run(&board);

    assert_eq!(cpu.v[2], cpu.v[0]);
    assert_eq!(cpu.v[3], cpu.v[1]);
    let mut zbuf = [1u8; 64];
    board.ram.read_bytes(data_va + 0x40, &mut zbuf).unwrap();
    assert_eq!(zbuf, [0u8; 64]);
    assert_eq!(cpu.x[8], 0x1234_5678_9abc_def0);
    assert_eq!(cpu.x[4], 10);
    assert_eq!(cpu.x[9], 25);
    assert_eq!(board.ram.read_u64(data_va + 0x80), Some(42));
}

#[test]
fn wx_arena_ping_pong_reclaims_under_churn() {
    let (_cpu, board) = crate::cpu::tests::machine();
    // Tiny 64 KiB arena (32 KiB per half) forces multiple ping-pong reclaims.
    let cache = JitCache::with_capacity(Arc::clone(&board.ram), 2, 64 * 1024).unwrap();
    cache.set_vcpu_active(0, true);
    cache.set_vcpu_active(1, true);
    let pfn = 0usize;
    board.ram.mark_code_page(pfn);
    let page_ep = board.ram.page_epoch(pfn);
    let ic_ep = board.ram.ic_all_epoch();
    let fake_code = vec![0xc3u8; 4096]; // x86-64 RET

    // Fill half 0 (8 * 4 KiB = 32 KiB).
    for i in 0..8u64 {
        assert!(
            cache
                .publish(
                    test_meta(0x4000_0000 + i * 4, 0, pfn, page_ep, ic_ep),
                    &fake_code,
                )
                .is_some()
        );
    }
    assert_eq!(cache.reclaim_count(), 0);
    // 9th publish flips cleanly from half 0 -> half 1 (epoch 0 -> 1).
    assert!(
        cache
            .publish(test_meta(0x4000_0100, 0, pfn, page_ep, ic_ep), &fake_code)
            .is_some()
    );
    assert_eq!(cache.reclaim_count(), 1);
    assert_eq!(cache.reclaim_epoch(), 1);

    // Fill the rest of half 1 (7 more * 4 KiB).
    for i in 1..8u64 {
        assert!(
            cache
                .publish(
                    test_meta(0x4000_0100 + i * 4, 0, pfn, page_ep, ic_ep),
                    &fake_code,
                )
                .is_some()
        );
    }
    // Attempting to flip back to half 0 BEFORE vCPU 1 acks epoch 1 must refuse (None).
    cache.ack_reclaim(0, 1);
    assert!(
        cache
            .publish(test_meta(0x4000_0200, 0, pfn, page_ep, ic_ep), &fake_code)
            .is_none()
    );
    assert_eq!(cache.reclaim_count(), 1);

    // Once vCPU 1 quiesces (acks epoch 1), flip 1 -> 0 succeeds cleanly.
    cache.ack_reclaim(1, 1);
    assert!(
        cache
            .publish(test_meta(0x4000_0200, 0, pfn, page_ep, ic_ep), &fake_code)
            .is_some()
    );
    assert_eq!(cache.reclaim_count(), 2);
    assert_eq!(cache.reclaim_epoch(), 2);
}

#[test]
fn bump_hot_is_exact_tagged_against_modulo_collisions() {
    let mut st = JitState::default();
    // Two VAs separated by HOT_SLOTS * 4 (64 KiB) map to the same slot index.
    let va_a = 0xffff_8000_0000_0100u64;
    let va_b = va_a + (HOT_SLOTS as u64) * 4;
    for _ in 0..32 {
        assert!(!st.bump_hot_at(va_a, 4));
        assert!(!st.bump_hot_at(va_b, 4));
    }
    // Repeated hits on one VA must trigger cleanly on the 4th hit.
    assert!(!st.bump_hot_at(va_a, 4)); // 1
    assert!(!st.bump_hot_at(va_a, 4)); // 2
    assert!(!st.bump_hot_at(va_a, 4)); // 3
    assert!(st.bump_hot_at(va_a, 4)); // 4 -> hot
    assert!(!st.bump_hot_at(va_a, 4)); // reset -> 1
}

#[test]
fn debug_flags_parser_accepts_valid_and_rejects_unknown_or_conflicting() {
    assert_eq!(parse_debug_flags(""), Ok(DebugFlags::default()));
    assert_eq!(parse_debug_flags(" , "), Ok(DebugFlags::default()));
    assert_eq!(
        parse_debug_flags("jit-sync,small-cache,perfmap"),
        Ok(DebugFlags {
            jit_mode: JitMode::Sync,
            no_t1: false,
            small_cache: true,
            perfmap: true,
        })
    );
    assert_eq!(
        parse_debug_flags(" nojit "),
        Ok(DebugFlags {
            jit_mode: JitMode::Off,
            no_t1: false,
            small_cache: false,
            perfmap: false,
        })
    );
    assert_eq!(
        parse_debug_flags("t1-sync"),
        Ok(DebugFlags {
            jit_mode: JitMode::T1Sync,
            no_t1: false,
            small_cache: false,
            perfmap: false,
        })
    );
    assert_eq!(
        parse_debug_flags("not1"),
        Ok(DebugFlags {
            jit_mode: JitMode::Async,
            no_t1: true,
            small_cache: false,
            perfmap: false,
        })
    );
    assert!(parse_debug_flags("bogus").is_err());
    assert!(parse_debug_flags("nojit,jit-sync").is_err());
    assert!(parse_debug_flags("t1-sync,jit-sync").is_err());
    assert!(parse_debug_flags("t1-sync,not1").is_err());
}

#[test]
fn jit_lifts_yield_el1_wfe_and_el0_vct_with_exact_traps() {
    // YIELD is lifted in both EL1 and EL0; WFE only in EL1 (EL0 may trap on nTWE).
    assert!(is_lifted(Insn::Hint(1), 0));
    assert!(is_lifted(Insn::Hint(1), FLAG_USER));
    assert!(is_lifted(Insn::Hint(2), 0));
    assert!(!is_lifted(Insn::Hint(2), FLAG_USER));

    // CNTVCT_EL0 and CNTFRQ_EL0 lift at EL1 and at EL0 only when FLAG_EL0_VCT is set.
    let mrs_cntvct = Insn::System {
        read: true,
        key: crate::cpu::sysreg::CNTVCT_EL0,
        rt: 0,
    };
    let mrs_cntfrq = Insn::System {
        read: true,
        key: crate::cpu::sysreg::CNTFRQ_EL0,
        rt: 1,
    };
    assert!(is_lifted(mrs_cntvct, 0));
    assert!(is_lifted(mrs_cntfrq, 0));
    assert!(!is_lifted(mrs_cntvct, FLAG_USER));
    assert!(!is_lifted(mrs_cntfrq, FLAG_USER));
    assert!(is_lifted(mrs_cntvct, FLAG_USER | FLAG_EL0_VCT));
    assert!(is_lifted(mrs_cntfrq, FLAG_USER | FLAG_EL0_VCT));

    // Execute YIELD, WFE, MRS CNTVCT_EL0, MRS CNTFRQ_EL0 in sync JIT mode at EL1.
    let (mut cpu, board) = crate::cpu::tests::machine();
    cpu.jit.mode = JitMode::Sync;
    cpu.arch.pc = 0x4000_0000;
    let prog = [
        0xd503_203fu32, // yield
        0xd503_205f,    // wfe
        0xd53b_e001,    // mrs x1, cntfrq_el0
        0xd53b_e042,    // mrs x2, cntvct_el0
        0xd53b_e043,    // mrs x3, cntvct_el0
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #0x0008
        0xd400_0002,    // hvc  #0
    ];
    write_words(&board, 0x4000_0000, &prog);
    cpu.run(&board);
    assert_eq!(cpu.x[1], crate::cpu::TIMER_HZ);
    assert!(cpu.x[3] >= cpu.x[2]);
    assert!(board.jit.compiled_count() >= 1);

    // At EL0 with CNTKCTL_EL1.EL0VCTEN=1, JIT executes CNTVCT_EL0 & CNTFRQ_EL0 natively
    // and hits SVC #0. The EL1 handler then clears CNTKCTL_EL1=0 and ERETs back to the
    // exact same PC (0x4000_0000): JIT L1/shared cache must NOT reuse the EL0_VCT=1 block,
    // and MRS CNTFRQ_EL0 must trap with EC=0x18.
    let (mut cpu, board) = crate::cpu::tests::machine();
    cpu.jit.mode = JitMode::Sync;
    cpu.sys.vbar = 0x4001_0000;
    // Vector at EL0 Sync (0x4001_0400):
    //   mrs x10, esr_el1
    //   lsr x10, x10, #26
    //   cmp x10, #0x15
    //   b.ne +4 insns (poweroff)
    //   msr cntkctl_el1, xzr
    //   mov x11, #0x4000_0000
    //   msr elr_el1, x11
    //   eret
    //   movz x0, #0x8400, lsl #16
    //   movk x0, #0x0008
    //   hvc #0
    write_words(
        &board,
        0x4001_0400,
        &[
            0xd538_520a, // mrs x10, esr_el1
            0xd35a_fd4a, // lsr x10, x10, #26
            0xf100_555f, // cmp x10, #0x15
            0x5400_00a1, // b.ne +20 (to movz x0)
            0xd518_e11f, // msr cntkctl_el1, xzr
            0xd2a8_000b, // movz x11, #0x4000, lsl #16
            0xd518_402b, // msr elr_el1, x11
            0xd69f_03e0, // eret
            0xd2b0_8000, // movz x0, #0x8400, lsl #16
            0xf280_0100, // movk x0, #0x0008
            0xd400_0002, // hvc #0
        ],
    );
    // EL0 code at 0x4000_0000: yield; mrs x1, cntfrq_el0; mrs x2, cntvct_el0; svc #0
    write_words(
        &board,
        0x4000_0000,
        &[0xd503_203f, 0xd53b_e001, 0xd53b_e042, 0xd400_0001],
    );
    cpu.arch.el = 0;
    cpu.arch.sp_sel = false;
    cpu.sys.cntkctl = 2; // EL0VCTEN=1
    cpu.arch.pc = 0x4000_0000;
    cpu.run(&board);
    assert_eq!(cpu.x[1], crate::cpu::TIMER_HZ);
    assert_eq!(
        cpu.sys.esr >> 26,
        0x18,
        "EL0 CNTFRQ_EL0 must trap after CNTKCTL_EL1 is cleared to 0"
    );
}

#[test]
fn perfmap_line_format_matches_linux_perf() {
    let mut buf = Vec::new();
    write_perfmap_line(&mut buf, 0x7f12_3400_1000, 0x1a0, 0x4008_0120, 0x75);
    assert_eq!(
        String::from_utf8(buf).unwrap(),
        "7f1234001000 1a0 a64box_jit_000040080120_f75\n"
    );
}

#[test]
fn jit_lifts_hot_neon_and_bitexact_fp_with_ssa_vectors() {
    let (mut cpu, board) = crate::cpu::tests::machine();
    cpu.jit.mode = JitMode::Sync;
    cpu.sys.cpacr = 3 << 20; // FP/SIMD enabled
    cpu.arch.pc = 0x4000_0000;
    let data_va = 0x4000_2000u64;
    // Write 64 bytes of test pattern for 4-reg LD1 + LD1R.
    for i in 0..16u32 {
        board
            .ram
            .write_bytes(data_va + (i as u64) * 4, &(i + 1).to_le_bytes())
            .unwrap();
    }
    cpu.x[1] = data_va;
    cpu.x[2] = 0x42; // byte for DUP
    cpu.x[3] = 0x1122_3344_5566_7788;

    let prog = [
        0x4cdf_2020u32, // ld1 {v0.16b-v3.16b}, [x1], #64 (4-reg LD1 post-index)
        0x4e01_0c44,    // dup v4.16b, w2
        0x6e24_8c85,    // cmeq v5.16b, v4.16b, v4.16b (all 0xff)
        0x0f0c_84a6,    // shrn v6.8b, v5.8h, #4 (low 8 bits of 0xffff>>4 = 0xff, high64 = 0)
        0x4ea1_8407,    // add v7.4s, v0.4s, v1.4s
        0x6e20_0808,    // rev32 v8.16b, v0.16b
        0x6e01_2009,    // ext v9.16b, v0.16b, v1.16b, #4
        0x9e67_006a,    // fmov d10, x3
        0x9e66_0144,    // fmov x4, d10
        0xd53b_00e5,    // mrs x5, dczid_el0
        0x4e04_000b,    // tbl v11.16b, {v0.16b}, v4.16b (all indices 0x42 >= 16 -> must zero!)
        0x4d40_c82c,    // ld1r {v12.4s}, [x1] (reads 0 from data_va+64)
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #0x0008
        0xd400_0002,    // hvc #0
    ];
    write_words(&board, 0x4000_0000, &prog);
    cpu.run(&board);

    assert_eq!(cpu.x[1], data_va + 64);
    assert_eq!(cpu.v[4], u128::from_le_bytes([0x42; 16]));
    assert_eq!(cpu.v[5], u128::MAX);
    assert_eq!(cpu.v[6], u64::MAX as u128);
    assert_eq!(
        cpu.v[7],
        u128::from_le_bytes([6, 0, 0, 0, 8, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0])
    );
    assert_eq!(
        cpu.v[8],
        u128::from_le_bytes([0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4])
    );
    assert_eq!(
        cpu.v[9],
        u128::from_le_bytes([2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0])
    );
    assert_eq!(cpu.x[4], 0x1122_3344_5566_7788);
    assert_eq!(cpu.x[5], 4);
    assert_eq!(cpu.v[11], 0);
    assert_eq!(cpu.v[12], 0);
    assert!(board.jit.compiled_count() >= 1);
}

#[test]
fn jit_lifts_guarded_scalar_and_vector_fp_with_exact_edge_cases() {
    // Run the same scalar + vector FP program under both the exact interpreter
    // and sync JIT across:
    //   (a) Fast-path normal numbers with FPSR.IXC already set (native SSE/FMA),
    //   (b) FPSR.IXC == 0 (first inexact op must transition IXC=1 via slow path),
    //   (c) Non-default FPCR (RZ + DN), NaN, subnormal/underflow, div-by-zero,
    //       sqrt(-1), and overflowing FCVTZS.
    struct FpInputs {
        fpcr: u32,
        fpsr: u32,
        d0: f64,
        d1: f64,
        x1: i64,
        v12: [f32; 4],
        v13: [f32; 4],
        v16: [f64; 2],
    }
    fn run_case(jit: bool, inp: &FpInputs) -> ([u128; 18], [u64; 5], u8, u32) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = if jit { JitMode::Sync } else { JitMode::Off };
        cpu.sys.cpacr = 3 << 20;
        cpu.fpcr = inp.fpcr;
        cpu.fpsr = inp.fpsr;
        cpu.arch.pc = 0x4000_0000;
        cpu.v[0] = inp.d0.to_bits() as u128;
        cpu.v[1] = inp.d1.to_bits() as u128;
        cpu.x[1] = inp.x1 as u64;
        let mut b12 = [0u8; 16];
        let mut b13 = [0u8; 16];
        for i in 0..4 {
            b12[i * 4..(i + 1) * 4].copy_from_slice(&inp.v12[i].to_le_bytes());
            b13[i * 4..(i + 1) * 4].copy_from_slice(&inp.v13[i].to_le_bytes());
        }
        cpu.v[12] = u128::from_le_bytes(b12);
        cpu.v[13] = u128::from_le_bytes(b13);
        let mut b16 = [0u8; 16];
        b16[0..8].copy_from_slice(&inp.v16[0].to_le_bytes());
        b16[8..16].copy_from_slice(&inp.v16[1].to_le_bytes());
        cpu.v[16] = u128::from_le_bytes(b16);

        let prog = [
            0x1e61_2802u32, // fadd d2, d0, d1
            0x1e61_3803,    // fsub d3, d0, d1
            0x1e61_0804,    // fmul d4, d0, d1
            0x1e61_8805,    // fnmul d5, d0, d1
            0x1e61_1806,    // fdiv d6, d0, d1
            0x1e61_c007,    // fsqrt d7, d0
            0x1f41_0808,    // fmadd d8, d0, d1, d2
            0x1e61_2000,    // fcmp d0, d1
            0x9e62_0029,    // scvtf d9, x1
            0x9e78_0002,    // fcvtzs x2, d0
            0x9e79_0023,    // fcvtzu x3, d1
            0x1e62_400a,    // fcvt s10, d0
            0x1e22_c14b,    // fcvt d11, s10
            0x4e2d_d58e,    // fadd v14.4s, v12.4s, v13.4s
            0x4e2d_cd8e,    // fmla v14.4s, v12.4s, v13.4s
            0x4fad_918f,    // fmul v15.4s, v12.4s, v13.s[1]
            0x6ee1_fa11,    // fsqrt v17.2d, v16.2d
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc #0
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        if jit {
            assert!(board.jit.compiled_count() >= 1);
        }
        let mut vs = [0u128; 18];
        vs.copy_from_slice(&cpu.v[0..18]);
        let mut xs = [0u64; 5];
        xs.copy_from_slice(&cpu.x[0..5]);
        (vs, xs, cpu.nzcv, cpu.fpsr)
    }

    // Case A: normal fast path (FPSR.IXC already set).
    let case_a = FpInputs {
        fpcr: 0,
        fpsr: 1 << 4,
        d0: 9.25,
        d1: 3.5,
        x1: -12345,
        v12: [1.25, -2.5, 3.75, 4.125],
        v13: [0.5, 2.0, -1.5, 0.25],
        v16: [16.0, 2.25],
    };
    assert_eq!(
        run_case(true, &case_a),
        run_case(false, &case_a),
        "fast-path scalar+vector FP mismatch"
    );

    // Case B: FPSR.IXC == 0 (inexact 1.0/3.0 must set IXC=1 identically).
    let case_b = FpInputs {
        fpcr: 0,
        fpsr: 0,
        d0: 1.0,
        d1: 3.0,
        x1: 77,
        v12: [1.0, 2.0, 3.0, 4.0],
        v13: [3.0, 7.0, 11.0, 13.0],
        v16: [2.0, 3.0],
    };
    let b_jit = run_case(true, &case_b);
    assert_eq!(b_jit, run_case(false, &case_b), "IXC=0 transition mismatch");
    assert_ne!(b_jit.3 & (1 << 4), 0, "FPSR.IXC must be set");

    // Case C: edge cases — negative sqrt (IOC), div-by-zero (DZC), subnormal/underflow,
    // NaN, FCVTZS overflow, and non-default FPCR (RZ | DN).
    let case_c = FpInputs {
        fpcr: (3 << 22) | (1 << 25),
        fpsr: 0,
        d0: -1e30,
        d1: 0.0,
        x1: i64::MIN,
        v12: [f32::NAN, -0.0, 1e-40, f32::INFINITY],
        v13: [1.0, 2.0, 1e-10, 0.0],
        v16: [-4.0, f64::from_bits(1)],
    };
    assert_eq!(
        run_case(true, &case_c),
        run_case(false, &case_c),
        "FP edge-case slow-path mismatch"
    );

    // Case D: tininess-before-rounding boundary — `min_normal * (1 - 2^-53)` rounds
    // UP to `min_normal`, yet ARMv8 MUST still set `FPSR.UFC` even when `IXC` is
    // already set! Verifies our `res_abs > min_normal` guard catches this exact ULP.
    let min_norm_d = f64::from_bits(0x0010_0000_0000_0000);
    let just_below_one_d = f64::from_bits(0x3fef_ffff_ffff_ffff);
    let min_norm_s = f32::from_bits(0x0080_0000);
    let just_below_one_s = f32::from_bits(0x3f7f_ffff);
    let case_d = FpInputs {
        fpcr: 0,
        fpsr: 1 << 4,
        d0: min_norm_d,
        d1: just_below_one_d,
        x1: 0,
        v12: [min_norm_s, 1.0, 2.0, 3.0],
        v13: [just_below_one_s, 1.0, 2.0, 3.0],
        v16: [min_norm_d, 4.0],
    };
    let d_jit = run_case(true, &case_d);
    assert_eq!(
        d_jit,
        run_case(false, &case_d),
        "before-rounding underflow mismatch"
    );
    assert_ne!(
        d_jit.3 & (1 << 3),
        0,
        "FPSR.UFC must be set on before-rounding underflow"
    );
}

#[test]
fn jit_lazy_nzcv_direct_cmp_and_precise_fault_flags() {
    // Part 1: CMP/CMN/TST/SUBS/ADDS + B.cond + CSEL across signed/unsigned/overflow
    // edge cases (including MIN/MAX boundaries and multi-block switch ladder where
    // intermediate blocks kill NZCV) must match the interpreter bit-for-bit.
    fn run_alu(jit: bool, x1: u64, x2: u64) -> ([u64; 10], u8) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = if jit { JitMode::Sync } else { JitMode::Off };
        cpu.arch.pc = 0x4000_0000;
        cpu.x[1] = x1;
        cpu.x[2] = x2;
        let prog = [
            0xeb02_003fu32, // cmp x1, x2
            0x9a82_b023,    // csel x3, x1, x2, lt
            0x9a82_8024,    // csel x4, x1, x2, hi
            0x9a82_6025,    // csel x5, x1, x2, vs
            0xf100_043f,    // cmp x1, #1
            0x5400_0080,    // b.eq +16 (skip next cmp+b.eq+add)
            0xf100_083f,    // cmp x1, #2 (kills NZCV on fallthrough!)
            0x5400_0060,    // b.eq +12
            0x9100_04c6,    // add x6, x6, #1
            0xab02_0027,    // adds x7, x1, x2
            0x9a81_20e8,    // csel x8, x7, x1, cs
            0xea02_003f,    // tst x1, x2
            0x9a81_c049,    // csel x9, x2, x1, gt
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc #0
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        if jit {
            assert!(board.jit.compiled_count() >= 1);
        }
        let mut xs = [0u64; 10];
        xs.copy_from_slice(&cpu.x[0..10]);
        (xs, cpu.nzcv)
    }
    for &(a, b) in &[
        (0u64, 0u64),
        (1, 2),
        (2, 1),
        (i64::MIN as u64, 1),
        (i64::MAX as u64, u64::MAX),
        (u64::MAX, 1),
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
    ] {
        assert_eq!(
            run_alu(true, a, b),
            run_alu(false, a, b),
            "lazy NZCV mismatch for a={a:#x} b={b:#x}"
        );
    }

    // Part 2: CMP followed by a faulting LDR must materialize exact NZCV into
    // SPSR_EL1 when taking the synchronous Data Abort.
    let (mut cpu, board) = crate::cpu::tests::machine();
    cpu.jit.mode = JitMode::Sync;
    cpu.sys.vbar = 0x4000_8000;
    cpu.x[1] = i64::MIN as u64;
    cpu.x[2] = 1;
    cpu.x[3] = 0x9000_0000; // unmapped -> Data Abort
    let prog = [
        0xeb02_003fu32, // cmp x1, x2 (MIN - 1 -> N=0, Z=0, C=1, V=1 => nzcv=0x3)
        0xf940_0064,    // ldr x4, [x3] (faults before NZCV is read by B.cond!)
        0x5400_0040,    // b.eq +8
    ];
    let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
    write_words(&board, 0x4000_0000, &prog);
    write_words(&board, 0x4000_8200, &vector);
    cpu.run(&board);
    assert_eq!(cpu.sys.esr >> 26, 0x25);
    assert_eq!(
        (cpu.sys.spsr >> 28) & 0xf,
        0x3,
        "SPSR_EL1.NZCV must preserve exact deferred CMP flags across Data Abort"
    );
}

#[test]
fn jit_l1_xor_hash_avoids_64k_and_256k_aliasing_and_matches_inline_probe() {
    let mut l1 = JitL1::default();
    let rx_base = 0x7f00_0000_0000usize;
    // Two VAs separated by 64 KiB and 256 KiB must land in distinct slots.
    let va0 = 0x0000_aaaa_b000_0100u64;
    let va_64k = va0 + (64 << 10);
    let va_256k = va0 + (256 << 10);
    assert_ne!(l1_slot_index(va0), l1_slot_index(va_64k));
    assert_ne!(l1_slot_index(va0), l1_slot_index(va_256k));
    // Verify algebraic equivalence with the inline JIT epilogue formula:
    // `((va ^ (va >> 16)) << 2) & ((L1_SLOTS - 1) << 4) == l1_slot_index(va) * 16`.
    for va in [va0, va_64k, va_256k, 0xffff_c0cc_a831_a280] {
        let inline_off = ((va ^ (va >> 16)) << 2) & (((L1_SLOTS - 1) as u64) << 4);
        assert_eq!(inline_off as usize, l1_slot_index(va) * 16);
    }
    // SAFETY: dummy non-null code addresses for L1 table lookup verification only.
    let f0 = unsafe { code_addr_to_fn(rx_base + 0x100) };
    let f1 = unsafe { code_addr_to_fn(rx_base + 0x200) };
    l1.insert(va0, 0, rx_base, f0, 1);
    l1.insert(va_256k, 0, rx_base, f1, 2);
    assert_eq!(
        l1.lookup(va0, 0).map(|(f, t)| (f as usize, t)),
        Some((rx_base + 0x100, 1))
    );
    assert_eq!(
        l1.lookup(va_256k, 0).map(|(f, t)| (f as usize, t)),
        Some((rx_base + 0x200, 2))
    );
}

#[test]
fn jit_i8_vec_mul_sp_align_invalidation_and_ld1_cross_page_fault() {
    // Part 1: MUL/MLA/MLS across 8B/16B/4H/8H/2S/4S + Int3Diff + IndexedInt +
    // ShiftImm + Permute + Across + TBX must match interpreter bit-for-bit
    // (and never panic in Cranelift on byte-lane MUL/MLA/MLS).
    fn run_neon_mix(jit: bool) -> [u128; 14] {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = if jit { JitMode::Sync } else { JitMode::Off };
        cpu.sys.cpacr = 3 << 20;
        cpu.arch.pc = 0x4000_0000;
        cpu.v[0] = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 250]);
        cpu.v[1] =
            u128::from_le_bytes([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 200]);
        cpu.v[2] = u128::from_le_bytes([
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
        ]);
        cpu.v[3] = cpu.v[2];
        cpu.v[4] = cpu.v[2];
        let prog = [
            0x4e21_9c05u32, // mul v5.16b, v0.16b, v1.16b
            0x0e21_9c06,    // mul v6.8b, v0.8b, v1.8b
            0x4e21_9402,    // mla v2.16b, v0.16b, v1.16b
            0x6e21_9403,    // mls v3.16b, v0.16b, v1.16b
            0x4e61_9c07,    // mul v7.8h, v0.8h, v1.8h
            0x4ea1_9c08,    // mul v8.4s, v0.4s, v1.4s
            0x2e21_c009,    // umull v9.8h, v0.8b, v1.8b
            0x6f41_0004,    // mla v4.8h, v0.8h, v1.h[0]
            0x6f0b_440a,    // sri v10.16b, v0.16b, #5
            0x4e01_380b,    // zip1 v11.16b, v0.16b, v1.16b
            0x4e31_b80c,    // addv b12, v0.16b
            0x4e00_102d,    // tbx v13.16b, {v1.16b}, v0.16b
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc #0
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        if jit {
            assert!(board.jit.compiled_count() >= 1);
        }
        let mut out = [0u128; 14];
        out.copy_from_slice(&cpu.v[0..14]);
        out
    }
    assert_eq!(
        run_neon_mix(true),
        run_neon_mix(false),
        "byte-lane MUL/MLA/MLS and extended NEON JIT mismatch"
    );

    // Part 2: `sp_aligned_known` stays true across `ADD SP, SP, #16`, resets on
    // `ADD SP, SP, #8`, and triggers `EXIT_SP_ALIGN` with live deferred CMP flags.
    {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.vbar = 0x4000_8000;
        cpu.regime.sctlr |= 1 << 3; // SA
        cpu.sp = 0x4001_0000; // aligned
        cpu.x[1] = i64::MIN as u64;
        cpu.x[2] = 1;
        let prog = [
            0xf940_03e3u32, // ldr x3, [sp] (sets sp_aligned_known = true)
            0x9100_43ff,    // add sp, sp, #16 (still aligned)
            0xf940_03e4,    // ldr x4, [sp] (deduplicated check, succeeds)
            0x9100_23ff,    // add sp, sp, #8 (misaligns SP -> MUST clear sp_aligned_known!)
            0xeb02_003f,    // cmp x1, x2 (deferred Sub flags: N=0,Z=0,C=1,V=1 => 0x3)
            0xf940_03e5,    // ldr x5, [sp] (MUST trap with EC=0x26 & SPSR.NZCV=0x3!)
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(cpu.sys.esr >> 26, 0x26);
        assert_eq!(cpu.sys.elr, 0x4000_0014);
        assert_eq!(
            (cpu.sys.spsr >> 28) & 0xf,
            0x3,
            "SP alignment fault must preserve deferred CMP NZCV"
        );
    }

    // Part 3: 4-register post-index LD1 crossing from valid RAM onto an unmapped
    // next page must fault via EXIT_FALLBACK without mutating Rn or V0..V3.
    {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.cpacr = 3 << 20;
        cpu.sys.vbar = 0x4000_8000;
        // Machine RAM is 1 MiB (`0x4000_0000..0x4010_0000`); place X1 16 bytes
        // before the end of RAM so reg 0 is in valid RAM while regs 1..3 cross
        // into unmapped space.
        let boundary_va = 0x400f_fff0u64;
        cpu.x[1] = boundary_va;
        cpu.v[0] = 0xdead_beef;
        cpu.v[1] = 0xcafe_babe;
        let prog = [
            0x4cdf_2020u32, // ld1 {v0.16b-v3.16b}, [x1], #64 (crosses end of RAM -> fault)
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(
            cpu.x[1], boundary_va,
            "post-index Rn must not mutate on fault"
        );
        assert_eq!(
            cpu.v[0], 0xdead_beef,
            "v0 must not partially mutate on fault"
        );
        assert_eq!(
            cpu.v[1], 0xcafe_babe,
            "v1 must not partially mutate on fault"
        );
    }
}

#[test]
fn t1_multiblock_chaining_vec_ldst_and_monotonic_tierup() {
    // 1. Compare T1 multi-block + vector LDP/STP + fused CMP/B.cond against T0.
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.x[0] = 0x4001_0000;
        cpu.x[1] = 20;
        cpu.x[2] = 0;
        cpu.v[0] = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        cpu.v[1] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        let page0 = [
            0xad00_0400u32, // stp  q0, q1, [x0]
            0xad40_0c02,    // ldp  q2, q3, [x0]
            // loop:
            0xf100_0421, // subs x1, x1, #1
            0x8b01_0042, // add  x2, x2, x1
            0x54ff_ffc1, // b.ne -8 (intra-page loop)
            0x1400_0400, // b    +0x1000 (cross-page tail-call target at 0x4000_1014)
        ];
        let page1 = [
            0x9100_1c42u32, // add  x2, x2, #7
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc  #0
        ];
        write_words(&board, 0x4000_0000, &page0);
        write_words(&board, 0x4000_1014, &page1);
        cpu.run(&board);
        (cpu.x[2], cpu.v[2], cpu.v[3], cpu.nzcv)
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    assert_eq!(t1, t0, "T1 multi-block + vector LDP/STP must match T0");
    assert_eq!(t1.0, (0..20u64).sum::<u64>() + 7);

    // 2. Verify monotonic tier-up: T1 publish must never overwrite a live T2 entry.
    let (_cpu, board) = crate::cpu::tests::machine();
    let pa = 0x4000_0000u64;
    let pfn = board.ram.pfn(pa).unwrap();
    board.ram.mark_code_page(pfn);
    let pe = board.ram.page_epoch(pfn);
    let ic = board.ram.ic_all_epoch();
    let (f_t1, t1) = board
        .jit
        .publish_tier(test_meta(pa, 0, pfn, pe, ic), &[0xc3], &[], 1, false)
        .unwrap();
    assert_eq!(t1, 1);
    assert_eq!(board.jit.lookup_tier(&board.ram, pa, 0).unwrap().2, 1);
    let (f_t2, t2) = board
        .jit
        .publish_tier(test_meta(pa, 0, pfn, pe, ic), &[0x90, 0xc3], &[], 2, false)
        .unwrap();
    assert_eq!(t2, 2);
    assert_ne!(f_t1 as usize, f_t2 as usize);
    assert_eq!(board.jit.lookup_tier(&board.ram, pa, 0).unwrap().2, 2);
    // Attempting to publish T1 over live T2 returns the existing T2 function AND tier 2.
    let (kept, kept_tier) = board
        .jit
        .publish_tier(test_meta(pa, 0, pfn, pe, ic), &[0xc3], &[], 1, false)
        .unwrap();
    assert_eq!(kept as usize, f_t2 as usize);
    assert_eq!(kept_tier, 2);
    assert_eq!(board.jit.lookup_tier(&board.ram, pa, 0).unwrap().2, 2);
}

#[test]
fn jit_inline_ldar_stlr_alignment_and_barrier_kinds() {
    // 1. All 4 LDAR/STLR widths + DMB LD/ST/Full/DSB/ISB must match T0 in T1 & T2.
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[0] = 0x4001_0000;
        cpu.x[1] = 0x1122_3344_5566_7788;
        let prog = [
            0x089f_fc01u32, // stlrb w1, [x0]
            0xd503_3abf,    // dmb ishst
            0x08df_fc02,    // ldarb w2, [x0]
            0xd503_39bf,    // dmb ishld
            0x489f_fc01,    // stlrh w1, [x0]
            0x48df_fc03,    // ldarh w3, [x0]
            0xd503_3bbf,    // dmb ish
            0x889f_fc01,    // stlr  w1, [x0]
            0x88df_fc04,    // ldar  w4, [x0]
            0xd503_3f9f,    // dsb sy
            0xc89f_fc01,    // stlr  x1, [x0]
            0xd503_3fdf,    // isb
            0xc8df_fc05,    // ldar  x5, [x0]
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc  #0
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (cpu.x[2], cpu.x[3], cpu.x[4], cpu.x[5])
    };
    let t0 = run(JitMode::Off);
    assert_eq!(t0, (0x88, 0x7788, 0x5566_7788, 0x1122_3344_5566_7788));
    assert_eq!(run(JitMode::T1Sync), t0, "T1 LDAR/STLR/DMB must match T0");
    assert_eq!(run(JitMode::Sync), t0, "T2 LDAR/STLR/DMB must match T0");

    // 2. Misaligned LDAR X and STLR X must raise Alignment Fault (FSC=0x21)
    //    even when SCTLR.A == 0, in both T1 and T2, after warming the TLB.
    for mode in [JitMode::T1Sync, JitMode::Sync] {
        for (insn, is_write) in [(0xc8df_fcc5u32, false), (0xc89f_fcc1u32, true)] {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            cpu.sys.vbar = 0x4000_8000;
            cpu.x[0] = 0x4001_0000; // aligned address to warm TLB on page
            cpu.x[6] = 0x4001_0004; // 4-byte aligned, misaligned for 8-byte LDAR/STLR
            cpu.x[1] = 0xdead_beef_cafe_babe;
            let prog = [
                0xc89f_fc01u32, // stlr x1, [x0] (warms write TLB)
                0xc8df_fc02,    // ldar x2, [x0] (warms read TLB)
                insn,           // misaligned LDAR/STLR -> Alignment Fault
            ];
            let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
            write_words(&board, 0x4000_0000, &prog);
            write_words(&board, 0x4000_8200, &vector);
            cpu.run(&board);
            assert_eq!(cpu.sys.esr >> 26, 0x25, "expected data abort");
            assert_eq!(
                cpu.sys.esr & 0x3f,
                0x21,
                "expected Alignment Fault FSC=0x21"
            );
            assert_eq!((cpu.sys.esr >> 6) & 1 != 0, is_write);
            assert_eq!(cpu.sys.far, 0x4001_0004);
            assert_eq!(cpu.sys.elr, 0x4000_0008);
        }
    }
}

#[test]
fn jit_direct_link_rsb_and_page_invalidation() {
    // 1. Nested same-page + cross-page BL/BLR/RET + >4-block same-page chain +
    //    intentional X30 redirect (RSB mispredict fallback) across T0, T1, T2.
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[0] = 32; // outer loop count
        cpu.x[1] = 0; // accumulator
        cpu.x[10] = 0x4000_1000; // cross-page callee for BLR
        cpu.x[11] = 0x4000_0180; // alternate return address for mispredict test

        // Page 0:
        //   0x000: loop: bl +0x80 (same-page callee_a)
        //   0x004: blr x10 (cross-page callee_b at 0x4000_1000)
        //   0x008: subs x0, x0, #1
        //   0x00c: b.ne -12 (0x000)
        //   0x010: bl +0x100 (callee_mispredict at 0x110 -> redirects X30 to X11)
        //   0x014: add x1, x1, #999 (skipped by mispredict!)
        let main_code = [
            0x9400_0020u32, // 0x000: bl  +0x80 (0x080)
            0xd63f_0140,    // 0x004: blr x10 (0x4000_1000)
            0xf100_0400,    // 0x008: subs x0, x0, #1
            0x54ff_ffa1,    // 0x00c: b.ne -12 (0x000)
            0x9400_0040,    // 0x010: bl  +0x100 (0x110)
            0x910f_9c21,    // 0x014: add x1, x1, #999 (unreachable)
        ];
        // 0x080: same-page callee_a: chains through 6 small branches (>MAX_BLOCKS=4)
        //        forcing direct intra-page exits, nests a cross-page BLR to callee_b
        //        (exercising 2-deep RSB push/pop), then RET.
        let callee_a = [
            0xaa1e_03ec,    // 0x080: mov x12, x30 (save caller LR)
            0x9100_0421u32, // 0x084: add x1, x1, #1
            0x1400_0002,    // 0x088: b +8 (0x090)
            0xd503_201f,    // 0x08c: nop
            0x9100_0821,    // 0x090: add x1, x1, #2
            0x1400_0002,    // 0x094: b +8 (0x09c)
            0xd503_201f,    // 0x098: nop
            0x9100_0c21,    // 0x09c: add x1, x1, #3
            0x1400_0002,    // 0x0a0: b +8 (0x0a8)
            0xd503_201f,    // 0x0a4: nop
            0x9100_1021,    // 0x0a8: add x1, x1, #4
            0x1400_0002,    // 0x0ac: b +8 (0x0b4)
            0xd503_201f,    // 0x0b0: nop
            0x9100_1421,    // 0x0b4: add x1, x1, #5
            0x1400_0002,    // 0x0b8: b +8 (0x0c0)
            0xd503_201f,    // 0x0bc: nop
            0xd63f_0140,    // 0x0c0: blr x10 (nested call to cross-page callee_b!)
            0x9100_1821,    // 0x0c4: add x1, x1, #6
            0xaa0c_03fe,    // 0x0c8: mov x30, x12 (restore LR)
            0xd65f_03c0,    // 0x0cc: ret
        ];
        // 0x110: callee_mispredict: overwrites X30 with X11 (0x4000_0180) and RETs!
        let callee_mispredict = [
            0x9100_1c21u32, // 0x110: add x1, x1, #7
            0xaa0b_03fe,    // 0x114: mov x30, x11
            0xd65f_03c0,    // 0x118: ret (RSB mispredict -> must land at 0x4000_0180!)
        ];
        // 0x180: finish + PSCI poweroff
        let finish = [
            0x9100_2c21u32, // 0x180: add x1, x1, #11
            0xd2b0_8000,    // movz x0, #0x8400, lsl #16
            0xf280_0100,    // movk x0, #0x0008
            0xd400_0002,    // hvc  #0
        ];
        // Page 1 (0x4000_1000): cross-page callee_b
        let callee_b = [
            0x9100_2821u32, // add x1, x1, #10
            0xd65f_03c0,    // ret
        ];
        write_words(&board, 0x4000_0000, &main_code);
        write_words(&board, 0x4000_0080, &callee_a);
        write_words(&board, 0x4000_0110, &callee_mispredict);
        write_words(&board, 0x4000_0180, &finish);
        write_words(&board, 0x4000_1000, &callee_b);
        cpu.run(&board);
        let rsb_warm = cpu.jit.rsb.iter().any(|e| e.meta != 0);
        (cpu.x[1], rsb_warm)
    };
    let (expected, _) = run(JitMode::Off);
    // 32 * (1+2+3+4+5+10+6 + 10) + 7 + 11 = 32 * 41 + 18 = 1330
    assert_eq!(expected, 1330);
    let (t1_val, t1_rsb) = run(JitMode::T1Sync);
    assert_eq!(t1_val, expected, "T1 direct-link + RSB must match T0");
    assert!(t1_rsb, "T1 BL/BLR must populate Software RSB");
    let (t2_val, t2_rsb) = run(JitMode::Sync);
    assert_eq!(t2_val, expected, "T2 direct-link + RSB must match T0");
    assert!(t2_rsb, "T2 BL/BLR must populate Software RSB");

    // 2. Verify `try_patch_direct_jump` enforces same-half invariant and idempotency.
    let ram = Arc::new(Ram::new(0x4000_0000, 64 * 1024).unwrap());
    let jit = JitCache::with_capacity(Arc::clone(&ram), 1, 64 * 1024).unwrap();
    let rx_base = jit.rx_base();
    let half_len = jit.inner.half_len;
    let pfn = ram.pfn(0x4000_0000).unwrap();
    ram.mark_code_page(pfn);
    let pe = ram.page_epoch(pfn);
    let ic = ram.ic_all_epoch();
    let f0 = jit
        .publish(test_meta(0x4000_0000, 0, pfn, pe, ic), &PATCH_NOP8)
        .unwrap() as usize;
    let f1 = jit
        .publish(test_meta(0x4000_0004, 0, pfn, pe, ic), &[0xc3])
        .unwrap() as usize;
    assert!(
        jit.try_patch_direct_jump(f0, f1),
        "same-half patch must succeed"
    );
    assert!(
        !jit.try_patch_direct_jump(f0, f1),
        "second patch must be rejected (idempotent CAS)"
    );
    // Cross-half target must be refused so ping-pong reclaim never leaves dangling links.
    let f2 = jit
        .publish(test_meta(0x4000_0008, 0, pfn, pe, ic), &PATCH_NOP8)
        .unwrap() as usize;
    assert!(
        !jit.try_patch_direct_jump(f2, rx_base + TRAMP_BYTES + half_len),
        "cross-half patch must be refused"
    );

    // 3. Verify `JitState::invalidate_page` clears only target page (incl. TBI) in L1 & RSB.
    let mut st = JitState::default();
    let f_dummy = unsafe { code_addr_to_fn(rx_base + 16) };
    st.l1.insert(0x4000_1000, 0, rx_base, f_dummy, 2);
    st.l1.insert(0x4000_2000, 0, rx_base, f_dummy, 2);
    st.rsb[0] = RsbEntry {
        ret_va: 0xab00_0000_4000_1004,
        meta: st.l1.epoch_shifted,
        rx_off: 16,
    };
    st.rsb[1] = RsbEntry {
        ret_va: 0x4000_2004,
        meta: st.l1.epoch_shifted,
        rx_off: 16,
    };
    st.invalidate_page(0x4000_1000);
    assert!(st.l1.lookup(0x4000_1000, 0).is_none());
    assert!(st.l1.lookup(0x4000_2000, 0).is_some());
    assert_eq!(
        st.rsb[0].meta, 0,
        "TBI-tagged RSB entry on flushed page cleared"
    );
    assert_ne!(st.rsb[1].meta, 0, "RSB entry on other page preserved");
}

#[test]
fn jit_memory_run_tlb_fusion_and_midrun_faults() {
    // 1. Same-page fused prologue/epilogue (Pre + Offset + Post), vector pair run,
    //    and load-clobbers-base boundary must match T0 bit-for-bit in T2.
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.sp = 0x4002_0080;
        cpu.x[0] = 0x4002_1000;
        cpu.x[19] = 0x1111_2222_3333_4444;
        cpu.x[20] = 0x5555_6666_7777_8888;
        cpu.x[21] = 0x9999_aaaa_bbbb_cccc;
        cpu.x[22] = 0xdddd_eeee_ffff_0001;
        cpu.x[23] = 0x0123_4567_89ab_cdef;
        cpu.x[29] = 0xaaaa_bbbb_cccc_dddd;
        cpu.x[30] = 0x1234_5678_9abc_def0;
        // Pointer chain for base-clobber test at 0x4002_2000 -> 0x4002_2080.
        cpu.x[3] = 0x4002_2000;
        board
            .ram
            .write_bytes(0x4002_2000, &0xdead_beef_0000_0001u64.to_le_bytes())
            .unwrap();
        board
            .ram
            .write_bytes(0x4002_2008, &0x4002_2080u64.to_le_bytes())
            .unwrap();
        board
            .ram
            .write_bytes(0x4002_2080, &0xcafe_babe_1234_5678u64.to_le_bytes())
            .unwrap();
        cpu.v[0] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
        cpu.v[1] = 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20;
        cpu.v[2] = 0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30;
        cpu.v[3] = 0x3132_3334_3536_3738_393a_3b3c_3d3e_3f40;

        let prog = [
            // Fused 4-insn store prologue (Pre on SP + 2 Offset STPs + Offset STR)
            0xa9bc_7bfd_u32, // stp x29, x30, [sp, #-64]!
            0xa901_53f3,     // stp x19, x20, [sp, #16]
            0xa902_5bf5,     // stp x21, x22, [sp, #32]
            0xf900_1bf7,     // str x23, [sp, #48]
            // Clobber registers so epilogue must actually reload them
            0xd280_0013, // mov x19, #0
            0xd280_0014, // mov x20, #0
            0xd280_0015, // mov x21, #0
            0xd280_0016, // mov x22, #0
            0xd280_0017, // mov x23, #0
            0xd280_001d, // mov x29, #0
            0xd280_001e, // mov x30, #0
            // Fused 4-insn load epilogue (2 Offset LDPs + Offset LDR + Post LDP on SP)
            0xa941_53f3, // ldp x19, x20, [sp, #16]
            0xa942_5bf5, // ldp x21, x22, [sp, #32]
            0xf940_1bf7, // ldr x23, [sp, #48]
            0xa8c4_7bfd, // ldp x29, x30, [sp], #64
            // Fused vector STP + LDP run
            0xad00_0400, // stp q0, q1, [x0]
            0xad01_0c02, // stp q2, q3, [x0, #32]
            0xad40_1404, // ldp q4, q5, [x0]
            0xad41_1c06, // ldp q6, q7, [x0, #32]
            // Base-register clobber boundary: `ldr x3, [x3, #8]` must stop the run!
            0xf940_0062, // ldr x2, [x3, #0]
            0xf940_0463, // ldr x3, [x3, #8]  (clobbers x3 -> 0x4002_2080)
            0xf940_0064, // ldr x4, [x3, #0]  (must read from 0x4002_2080!)
            // PSCI poweroff
            0xd2b0_8000,
            0xf280_0100,
            0xd400_0002,
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (
            cpu.sp,
            [
                cpu.x[2], cpu.x[3], cpu.x[4], cpu.x[19], cpu.x[20], cpu.x[21], cpu.x[22],
                cpu.x[23], cpu.x[29], cpu.x[30],
            ],
            [cpu.v[4], cpu.v[5], cpu.v[6], cpu.v[7]],
        )
    };
    let t0 = run(JitMode::Off);
    let t2 = run(JitMode::Sync);
    assert_eq!(t2, t0, "T2 memory-run TLB fusion must match T0 bit-for-bit");
    assert_eq!(t2.0, 0x4002_0080);
    assert_eq!(t2.1[2], 0xcafe_babe_1234_5678);

    // 2. Cross-page mid-run abort precision: 3-insn store run crossing end of 1 MiB RAM
    //    must commit stores 0 and 1 and fault precisely on store 2.
    {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.vbar = 0x4000_8000;
        cpu.sp = 0x400f_ffe0; // 32B before end of RAM (0x4010_0000)
        cpu.x[1] = 0x1111;
        cpu.x[2] = 0x2222;
        cpu.x[3] = 0x3333;
        cpu.x[4] = 0x4444;
        cpu.x[5] = 0x5555;
        cpu.x[6] = 0x6666;
        let prog = [
            0xa900_0be1u32, // 0x00: stp x1, x2, [sp, #0]  (valid)
            0xa901_13e3,    // 0x04: stp x3, x4, [sp, #16] (valid)
            0xa902_1be5,    // 0x08: stp x5, x6, [sp, #32] (unmapped -> Data Abort!)
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(cpu.sys.elr, 0x4000_0008, "must fault on 3rd store");
        assert_eq!(cpu.sys.far, 0x4010_0000);
        assert_eq!(board.ram.read_u64(0x400f_ffe0), Some(0x1111));
        assert_eq!(board.ram.read_u64(0x400f_ffe8), Some(0x2222));
        assert_eq!(board.ram.read_u64(0x400f_fff0), Some(0x3333));
        assert_eq!(board.ram.read_u64(0x400f_fff8), Some(0x4444));
    }

    // 3. Cross-page mid-run load abort with Post-index on the faulting 2nd insn:
    //    1st load commits, 2nd load faults without mutating dst regs or base SP.
    {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.vbar = 0x4000_8000;
        cpu.sp = 0x400f_fff0; // 16B before end of RAM
        board
            .ram
            .write_bytes(0x400f_fff0, &0xaaaa_1111u64.to_le_bytes())
            .unwrap();
        board
            .ram
            .write_bytes(0x400f_fff8, &0xbbbb_2222u64.to_le_bytes())
            .unwrap();
        cpu.x[3] = 0xdead;
        cpu.x[4] = 0xbeef;
        let prog = [
            0xa940_0be1u32, // 0x00: ldp x1, x2, [sp, #0]  (valid -> commits)
            0xa941_13e3,    // 0x04: ldp x3, x4, [sp, #16] (unmapped -> faults!)
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(cpu.sys.elr, 0x4000_0004);
        assert_eq!(cpu.sys.far, 0x4010_0000);
        assert_eq!(cpu.x[1], 0xaaaa_1111);
        assert_eq!(cpu.x[2], 0xbbbb_2222);
        assert_eq!(cpu.x[3], 0xdead);
        assert_eq!(cpu.x[4], 0xbeef);
        assert_eq!(cpu.sp, 0x400f_fff0);
    }

    // 4. Pre-index load run whose second load overwrites `rn` (`ldr x0, [x1, #8]!;
    //    ldr x1, [x1, #8]`): item 0's Pre-index writeback must NOT overwrite item 1's X1!
    {
        let run_pre_clobber = |mode: JitMode| {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            cpu.x[1] = 0x4002_3000;
            board
                .ram
                .write_bytes(0x4002_3008, &0x1111_2222_3333_4444u64.to_le_bytes())
                .unwrap();
            board
                .ram
                .write_bytes(0x4002_3010, &0x5555_6666_7777_8888u64.to_le_bytes())
                .unwrap();
            let prog = [
                0xf940_0023u32, // ldr x3, [x1]       (warms Read TLB so fused run hits fast path!)
                0xf840_8c22,    // ldr x2, [x1, #8]!  -> x2=[0x3008], x1=0x3008
                0xf940_0421,    // ldr x1, [x1, #8]   -> x1=[0x3010] (must NOT stay 0x3008!)
                0xd2b0_8000,
                0xf280_0100,
                0xd400_0002,
            ];
            write_words(&board, 0x4000_0000, &prog);
            cpu.run(&board);
            (cpu.x[2], cpu.x[1])
        };
        let t0 = run_pre_clobber(JitMode::Off);
        let t2 = run_pre_clobber(JitMode::Sync);
        assert_eq!(t0, (0x1111_2222_3333_4444, 0x5555_6666_7777_8888));
        assert_eq!(
            t2, t0,
            "Pre-index writeback must not clobber subsequent load into Rn"
        );
    }
}

#[test]
fn t2_simd_ldst2_and_ldst1_lane() {
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        // Populate 64 bytes of distinct byte values at 0x4002_0000.
        let mut src = [0u8; 64];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(0x11);
        }
        board.ram.write_bytes(0x4002_0000, &src).unwrap();
        cpu.x[0] = 0x4002_0000;
        cpu.x[1] = 0x4002_0100; // store buffer
        cpu.x[2] = 0x4002_0000;
        cpu.x[3] = 4; // register post-index step
        // Pre-fill vector regs with non-zero sentinels to verify lane preservation & Q=0 zeroing.
        for (r, v) in cpu.v.iter_mut().enumerate() {
            *v = 0xa5a5_5a5a_f0f0_0f0f_dead_beef_cafe_babe_u128 ^ (r as u128);
        }
        let prog = [
            // Warm Read/Write TLB on 0x4002_0000 so LD2/ST2 hit the fast path.
            0xf940_0004u32, // ldr x4, [x0]
            0xf900_0024,    // str x4, [x1]
            // 128-bit LD2/ST2 across all 4 element sizes (16b, 8h, 4s, 2d).
            0x4c40_8000, // ld2 {v0.16b, v1.16b}, [x0]
            0x4c40_8402, // ld2 {v2.8h, v3.8h}, [x0]
            0x4c40_8804, // ld2 {v4.4s, v5.4s}, [x0]  (exact 4c408800 family)
            0x4c40_8c06, // ld2 {v6.2d, v7.2d}, [x0]
            // 64-bit LD2 across all valid sizes (8b, 4h, 2s) + post-index #16 and X3.
            0x0cdf_8008, // ld2 {v8.8b, v9.8b}, [x0], #16
            0x0cc3_840a, // ld2 {v10.4h, v11.4h}, [x0], x3
            0x0c40_881f, // ld2 {v31.2s, v0.2s}, [x0]  (rt=31 wraps to v0!)
            // ST2 128-bit (4s) + post-index #32, and 64-bit (4h) + post-index #16.
            0x4c9f_8824, // st2 {v4.4s, v5.4s}, [x1], #32
            0x0c9f_842a, // st2 {v10.4h, v11.4h}, [x1], #16
            // Single-lane LD1 across b/h/s/d (preserving untouched lanes!).
            0x4d40_844c, // ld1 {v12.d}[1], [x2]      (exact 4d408400 family)
            0x0d40_484d, // ld1 {v13.h}[1], [x2]      (exact 0d404800 family)
            0x4ddf_1c4e, // ld1 {v14.b}[15], [x2], #1
            0x4dc3_804f, // ld1 {v15.s}[2], [x2], x3
            // Single-lane ST1 across b/h/s/d + post-index #imm / X3.
            0x4d9f_842c, // st1 {v12.d}[1], [x1], #8
            0x0d9f_482d, // st1 {v13.h}[1], [x1], #2
            0x4d83_1c2e, // st1 {v14.b}[15], [x1], x3
            0x4d80_802f, // st1 {v15.s}[2], [x1]
            // PSCI poweroff
            0xd2b0_8000,
            0xf280_0100,
            0xd400_0002,
        ];
        for &w in &prog[..prog.len() - 3] {
            assert!(
                is_lifted(crate::cpu::decode::decode(w), FLAG_FP_ENABLED),
                "expected instruction {w:#010x} to be lifted natively in T2"
            );
        }
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        let mut dst = [0u8; 64];
        board.ram.read_bytes(0x4002_0100, &mut dst).unwrap();
        (cpu.x[0], cpu.x[1], cpu.x[2], cpu.v, dst)
    };
    let t0 = run(JitMode::Off);
    let t2 = run(JitMode::Sync);
    assert_eq!(t2.0, t0.0, "x0 post-index mismatch");
    assert_eq!(t2.1, t0.1, "x1 post-index mismatch");
    assert_eq!(t2.2, t0.2, "x2 post-index mismatch");
    assert_eq!(t2.3, t0.3, "vector register file mismatch");
    assert_eq!(t2.4, t0.4, "stored memory mismatch");

    // Faulting LD2 near end of RAM must leave destination registers and Rn untouched.
    {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.cpacr = 3 << 20;
        cpu.sys.vbar = 0x4000_8000;
        cpu.x[1] = 0x400f_fff0; // only 16B left before end of 1 MiB RAM
        cpu.v[4] = 0x1111_2222;
        cpu.v[5] = 0x3333_4444;
        let prog = [0x4cdf_8824u32]; // ld2 {v4.4s, v5.4s}, [x1], #32 -> Data Abort
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(cpu.x[1], 0x400f_fff0);
        assert_eq!(cpu.v[4], 0x1111_2222);
        assert_eq!(cpu.v[5], 0x3333_4444);
    }

    // Unallocated LD2 (`size == 3 && !q`) must trap Undefined (EC=0) before FpDisabled!
    {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = JitMode::Sync;
        cpu.sys.cpacr = 0; // FP disabled
        cpu.sys.vbar = 0x4000_8000;
        let prog = [0x0c40_8c20u32]; // invalid ld2 {v0.1d, v1.1d}, [x1]
        assert!(
            !is_lifted(crate::cpu::decode::decode(prog[0]), FLAG_FP_ENABLED),
            "unallocated LD2 must not be lifted"
        );
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        assert_eq!(
            cpu.sys.esr >> 26,
            0x00,
            "unallocated LD2 must be Undefined before FpDisabled"
        );
    }
}

#[test]
fn t2_cross_block_lazy_nzcv_preserves_exact_fault_flags_on_loop_iteration_2() {
    // Loop header loads before `cmp w3, w5; b.ne loop` (classified `NzcvKill::ExceptFault`).
    // Iteration 1 loads from valid RAM (0x400f_ffe0), sets NZCV from `cmp`, and takes the
    // back-edge with lazy flags; iteration 2 loads from unmapped 0x4010_0000 and aborts.
    // SPSR_EL1[31:28] must match T0 bit-for-bit (iteration 1's `cmp` flags, NOT entry NZCV).
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.vbar = 0x4000_8000;
        cpu.arch.nzcv = 0b0100; // Z=1 sentinel at entry
        cpu.x[0] = 0x400f_ffe0; // valid on iter 1, +32 -> 0x4010_0000 (unmapped) on iter 2
        cpu.x[4] = 0;
        cpu.x[5] = 0x7fff_ffff; // cmp (0x8000_0000 - 0x7fff_ffff): N=0, Z=0, C=1, V=1!
        board
            .ram
            .write_bytes(0x400f_ffe8, &42u64.to_le_bytes())
            .unwrap();
        board
            .ram
            .write_bytes(0x400f_fff0, &0x8000_0000u32.to_le_bytes())
            .unwrap();
        let prog = [
            0xf940_0402u32, // 0x00: ldr x2, [x0, #8]
            0xb940_1003,    // 0x04: ldr w3, [x0, #16]
            0x8b02_0084,    // 0x08: add x4, x4, x2
            0x9100_8000,    // 0x0c: add x0, x0, #32
            0x6b05_007f,    // 0x10: cmp w3, w5
            0x54ff_ff61,    // 0x14: b.ne -20 (0x00)
            0xd2b0_8000,
            0xf280_0100,
            0xd400_0002,
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        (
            cpu.sys.esr >> 26,
            cpu.sys.elr,
            cpu.sys.far,
            cpu.sys.spsr >> 28,
            cpu.x[4],
        )
    };
    let t0 = run(JitMode::Off);
    let t2 = run(JitMode::Sync);
    assert_eq!(
        t2, t0,
        "lazy loop NZCV fault state must match T0 bit-for-bit"
    );
    assert_eq!(t2.0, 0x25);
    assert_eq!(t2.1, 0x4000_0000);
    assert_eq!(t2.3, 0b0011, "must capture iter 1 C=1,V=1 (not entry Z=1)");
    assert_eq!(t2.4, 42);
}

#[test]
fn t1_mem_run_fusion_matches_t0_including_cross_page_and_faults() {
    // 1. Prologue `stp !` + offset `stp`s + epilogue `ldp` + post-index `ldp` across
    //    both aligned RAM (fast path) and a 4 KiB page boundary (MemRunMiss slow path).
    for sp_init in [0x4002_0200u64, 0x4002_1020u64] {
        let run = |mode: JitMode| {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            cpu.sp = sp_init;
            for i in 0..8usize {
                cpu.x[19 + i] = 0x1000_0000_0000_0000u64 + (i as u64) * 0x1111_2222;
            }
            cpu.x[29] = 0xdead_beef_cafe_babe;
            cpu.x[30] = 0x4000_0100;
            let prog = [
                0xa9bc_7bfd_u32, // stp x29, x30, [sp, #-64]!
                0xa901_53f3,     // stp x19, x20, [sp, #16]
                0xa902_5bf5,     // stp x21, x22, [sp, #32]
                0xa903_63f7,     // stp x23, x24, [sp, #48]
                // Clobber regs to prove reload comes from memory.
                0xd280_0013, // mov x19, #0
                0xd280_0014, // mov x20, #0
                0xd280_0015, // mov x21, #0
                0xd280_0016, // mov x22, #0
                0xd280_001d, // mov x29, #0
                0xd280_001e, // mov x30, #0
                // Epilogue load run with post-index writeback.
                0xa941_53f3, // ldp x19, x20, [sp, #16]
                0xa942_5bf5, // ldp x21, x22, [sp, #32]
                0xa943_63f7, // ldp x23, x24, [sp, #48]
                0xa8c4_7bfd, // ldp x29, x30, [sp], #64
                0xd2b0_8000,
                0xf280_0100,
                0xd400_0002,
            ];
            write_words(&board, 0x4000_0000, &prog);
            cpu.run(&board);
            (cpu.sp, cpu.x)
        };
        let t0 = run(JitMode::Off);
        let t1 = run(JitMode::T1Sync);
        assert_eq!(t1, t0, "T1 MemRun mismatch for sp_init={sp_init:#x}");
    }

    // 2. Item-1 fault after item-0 pre-index store must preserve item-0's SP writeback
    //    and report ELR at item 1 (matching T0 bit-for-bit).
    let run_fault = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.vbar = 0x4000_8000;
        cpu.sp = 0x4010_0000; // [sp - 16] = 0x400f_fff0 (valid RAM), [sp + 16] = 0x4010_0000 (unmapped!)
        cpu.x[29] = 0xaaaa_bbbb;
        cpu.x[30] = 0xcccc_dddd;
        cpu.x[19] = 0x1111_2222;
        cpu.x[20] = 0x3333_4444;
        let prog = [
            0xa9bf_7bfd_u32, // 0x00: stp x29, x30, [sp, #-16]! -> succeeds, sp=0x400f_fff0
            0xa901_53f3,     // 0x04: stp x19, x20, [sp, #16]   -> faults at 0x4010_0000
            0xd2b0_8000,
            0xf280_0100,
            0xd400_0002,
        ];
        let vector = [0xd2b0_8000u32, 0xf280_0100, 0xd400_0002];
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_8200, &vector);
        cpu.run(&board);
        (cpu.sp, cpu.sys.elr, cpu.sys.far, cpu.sys.esr >> 26)
    };
    let t0 = run_fault(JitMode::Off);
    let t1 = run_fault(JitMode::T1Sync);
    assert_eq!(t1, t0, "T1 MemRun item-1 fault must match T0 bit-for-bit");
    assert_eq!(t1.0, 0x400f_fff0);
    assert_eq!(t1.1, 0x4000_0004);
    assert_eq!(t1.2, 0x4010_0000);

    // 3. Full dirty RegCache (4 slots: x1..x4) evicted by `emit_base(x0)` before a
    //    cross-page MemRunMiss must NOT corrupt the evicted guest register!
    let run_evict = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[0] = 0x4002_0ff8; // straddles 0x4002_1000 -> triggers MemRunMiss!
        let prog = [
            0xd280_0221_u32, // mov x1, #0x11
            0xd280_0442,     // mov x2, #0x22
            0xd280_0663,     // mov x3, #0x33
            0xd280_0884,     // mov x4, #0x44 (all 4 RegCache slots now dirty!)
            0xf900_0001,     // str x1, [x0, #0]  (emit_base(x0) evicts x1!)
            0xf900_0402,     // str x2, [x0, #8]  (cross-page -> MemRunMiss!)
            0xd2b0_8000,
            0xf280_0100,
            0xd400_0002,
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        let mut buf = [0u8; 16];
        board.ram.read_bytes(0x4002_0ff8, &mut buf).unwrap();
        (cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[4], buf)
    };
    assert_eq!(
        run_evict(JitMode::T1Sync),
        run_evict(JitMode::Off),
        "MemRunMiss after emit_base eviction must preserve all dirty registers"
    );
}

#[test]
fn t1_and_t2_el1_sysregs_match_t0_and_trap_at_el0() {
    use super::super::sysreg::{
        CNTFRQ_EL0, CTR_EL0, CURRENT_EL, ELR_EL1, ESR_EL1, FAR_EL1, SP_EL0, SPSR_EL1, TPIDRRO_EL0,
        TTBR0_EL1, TTBR1_EL1, VBAR_EL1,
    };
    let enc_sys = |read: bool, k: u16, rt: u8| -> u32 {
        0xd500_0000 | ((read as u32) << 21) | ((k as u32) << 5) | (rt as u32 & 31)
    };

    // 1. EL1 round-trip of all newly lifted zero-side-effect sysregs across T0, T1, and T2.
    let run_el1 = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.regime.ttbr[0] = 0x0001_0000_4123_4000;
        cpu.regime.ttbr[1] = 0x0002_0000_4567_8000;
        cpu.x[0] = 0x6000_03c5;
        cpu.x[1] = 0xffff_8000_1234_5678;
        cpu.x[2] = 0x9600_0045;
        cpu.x[3] = 0x0000_dead_beef_cafe;
        cpu.x[4] = 0x4000_97ff; // low 11 bits must be masked off by VBAR_EL1 write!
        cpu.x[5] = 0x0000_7fff_1234_5000;
        cpu.x[6] = 0x1122_3344_5566_7788;
        let prog = [
            enc_sys(false, SPSR_EL1, 0),
            enc_sys(false, ELR_EL1, 1),
            enc_sys(false, ESR_EL1, 2),
            enc_sys(false, FAR_EL1, 3),
            enc_sys(false, VBAR_EL1, 4),
            enc_sys(false, SP_EL0, 5),
            enc_sys(false, TPIDRRO_EL0, 6),
            enc_sys(true, SPSR_EL1, 10),
            enc_sys(true, ELR_EL1, 11),
            enc_sys(true, ESR_EL1, 12),
            enc_sys(true, FAR_EL1, 13),
            enc_sys(true, VBAR_EL1, 14),
            enc_sys(true, TTBR0_EL1, 15),
            enc_sys(true, TTBR1_EL1, 16),
            enc_sys(true, SP_EL0, 17),
            enc_sys(true, TPIDRRO_EL0, 18),
            enc_sys(true, CURRENT_EL, 19),
            enc_sys(true, CTR_EL0, 20),
            enc_sys(true, CNTFRQ_EL0, 21),
            0xd2b0_8000, // PSCI_SYSTEM_OFF
            0xf280_0100,
            0xd400_0002,
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (
            cpu.x[10..=21].to_vec(),
            cpu.sys.spsr,
            cpu.sys.elr,
            cpu.sys.esr,
            cpu.sys.far,
            cpu.sys.vbar,
            cpu.sys.tpidrro_el0,
            *cpu.sp_el0(),
        )
    };
    let t0 = run_el1(JitMode::Off);
    let t1 = run_el1(JitMode::T1Sync);
    let t2 = run_el1(JitMode::Sync);
    assert_eq!(t1, t0, "T1 EL1 sysregs must match T0 bit-for-bit");
    assert_eq!(t2, t0, "T2 EL1 sysregs must match T0 bit-for-bit");
    assert_eq!(t1.5, 0x4000_9000, "VBAR_EL1 write must mask low 11 bits");
    assert_eq!(t1.0[9], 4, "CurrentEL at EL1 must read 4");

    // 2. Verify EL0 cannot execute any lifted EL1-only sysreg (both T1 and T2 reject lifting).
    for &(read, k) in &[
        (true, SPSR_EL1),
        (false, SPSR_EL1),
        (true, ELR_EL1),
        (false, ELR_EL1),
        (true, ESR_EL1),
        (false, ESR_EL1),
        (true, FAR_EL1),
        (false, FAR_EL1),
        (true, VBAR_EL1),
        (false, VBAR_EL1),
        (true, TTBR0_EL1),
        (true, TTBR1_EL1),
        (false, TTBR1_EL1),
        (true, CTR_EL0),
        (true, SP_EL0),
        (false, SP_EL0),
    ] {
        let insn = super::super::decode::decode(enc_sys(read, k, 0));
        assert!(
            !t1::is_lifted(insn, FLAG_USER),
            "T1 must not lift privileged sysreg {k:#x} (read={read}) at EL0"
        );
        assert!(
            !lift::is_lifted(insn, FLAG_USER),
            "T2 must not lift privileged sysreg {k:#x} (read={read}) at EL0"
        );
    }
    // SP_EL0 at EL1t (`sp_sel == false`) must also NOT be lifted.
    for read in [true, false] {
        let insn = super::super::decode::decode(enc_sys(read, SP_EL0, 0));
        assert!(!t1::is_lifted(insn, 0));
        assert!(!lift::is_lifted(insn, 0));
    }
}

#[test]
fn t1_and_t2_el1_cache_maint_dc_cvau_ic_ivau_match_t0_and_fault_precisely() {
    use super::super::sysreg::{DC_CIVAC, DC_CVAC, DC_CVAU, IC_IVAU};
    let enc_sys = |k: u16, rt: u32| -> u32 { 0xd500_0000 | ((k as u32) << 5) | rt };
    for k in [DC_CVAC, DC_CVAU, DC_CIVAC, IC_IVAU] {
        let insn = super::super::decode::decode(enc_sys(k, 0));
        assert!(t1::is_lifted(insn, 0), "T1 must lift EL1 {k:#x}");
        assert!(lift::is_lifted(insn, 0), "T2 must lift EL1 {k:#x}");
        assert!(
            !t1::is_lifted(insn, FLAG_USER),
            "T1 must not lift EL0 {k:#x}"
        );
        assert!(
            !lift::is_lifted(insn, FLAG_USER),
            "T2 must not lift EL0 {k:#x}"
        );
    }

    // 1. Self-looping DC CVAU + IC IVAU over a 4 KiB page + SMC patch of a target
    //    function at 0x4000_2000 must match T0 bit-for-bit across T0, T1, and T2.
    let run_smc = |mode: JitMode| -> (u64, u64) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        // Target function at 0x4000_2000 initially returns x0 = 11.
        write_words(
            &board,
            0x4000_2000,
            &[
                0xd280_0160, // mov x0, #11
                0xd65f_03c0, // ret
            ],
        );
        // Main program at 0x4000_0000:
        //   bl 0x4000_2000 (x10 = 11)
        //   patch 0x4000_2000 to `mov x0, #42` (0xd280_0540)
        //   loop 64x `dc cvau` + `ic ivau` over [0x4000_2000, 0x4000_3000)
        //   isb
        //   bl 0x4000_2000 (x11 = 42)
        let prog = [
            0x9400_0800, // bl +0x2000 (0x4000_2000)
            0xaa00_03ea, // mov x10, x0
            0x5280_a803, // movz w3, #0x0540
            0x72ba_5003, // movk w3, #0xd280, lsl #16 -> 0xd280_0540 (`mov x0, #42`)
            0xd2a8_0001, // movz x1, #0x4000, lsl #16
            0xf284_0001, // movk x1, #0x2000 -> x1 = 0x4000_2000
            0xb900_0023, // str w3, [x1]
            0x9140_0422, // add x2, x1, #0x1000 -> end
            0xaa01_03e4, // mov x4, x1
            // DC CVAU loop (offset 9):
            enc_sys(DC_CVAU, 4),
            0x9101_0084, // add x4, x4, #64
            0xeb02_009f, // cmp x4, x2
            0x54ff_ffa3, // b.lo -12
            // IC IVAU loop (offset 13):
            enc_sys(IC_IVAU, 1),
            0x9101_0021, // add x1, x1, #64
            0xeb02_003f, // cmp x1, x2
            0x54ff_ffa3, // b.lo -12
            0xd503_3fdf, // isb
            0x9400_07ee, // bl 0x4000_2000 (pc=0x4000_0048 -> +0x1fb8 = 0x7ee*4)
            0xaa00_03eb, // mov x11, x0
            0xd2b0_8000, // PSCI_SYSTEM_OFF
            0xf280_0100,
            0xd400_0002,
        ];
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (cpu.x[10], cpu.x[11])
    };
    assert_eq!(run_smc(JitMode::Off), (11, 42));
    assert_eq!(run_smc(JitMode::T1Sync), (11, 42));
    assert_eq!(run_smc(JitMode::Sync), (11, 42));

    // 2. Unmapped VA under MMU raises Data Abort with ESR.CM=1 (bit 8) in T0, T1, and T2,
    //    preserving dirty registers up to the faulting cache-maintenance op.
    for k in [DC_CVAU, IC_IVAU] {
        let run_fault = |mode: JitMode| -> (u64, u64, u64) {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            // Identity-map 0x4000_0000..0x4020_0000 (2 MiB L2 block) at L1[1] -> L2[0],
            // leaving VA 0x0000_1000 unmapped.
            let l1 = 0x4001_0000u64;
            let l2 = 0x4001_1000u64;
            let write_pte = |pa: u64, val: u64| {
                write_words(&board, pa, &[val as u32, (val >> 32) as u32]);
            };
            write_pte(l1 + 8, l2 | 0x3); // L1[1] (1 GiB @ 0x4000_0000) -> L2
            write_pte(l2, 0x4000_0000u64 | 0x401); // L2[0] 2 MiB block, AF=1, EL1 RWX
            // L2[1] (VA 0x4020_0000): user-accessible (AP[1]=1 -> bit 6) to verify PAN non-pollution.
            write_pte(l2 + 8, 0x4020_0000u64 | 0x441);
            cpu.regime.tcr = 25 | (25 << 16) | (2 << 32);
            cpu.regime.ttbr = [l1, l1];
            cpu.regime.sctlr |= 1; // MMU on
            cpu.sys.vbar = 0x4000_4000;
            // Sync EL1h handler at VBAR + 0x200: power off cleanly so we inspect ESR/FAR/x5.
            write_words(
                &board,
                0x4000_4200,
                &[0xd2b0_8000, 0xf280_0100, 0xd400_0002],
            );
            write_words(
                &board,
                0x4000_0000,
                &[
                    0xd280_0fe5, // mov x5, #127 (dirty cached reg before fault)
                    0xd282_0000, // mov x0, #0x1000 (unmapped VA)
                    enc_sys(k, 0),
                    0xd2b0_8000,
                    0xf280_0100,
                    0xd400_0002,
                ],
            );
            cpu.run(&board);
            (cpu.sys.esr, cpu.sys.far, cpu.x[5])
        };
        let t0 = run_fault(JitMode::Off);
        let t1 = run_fault(JitMode::T1Sync);
        let t2 = run_fault(JitMode::Sync);
        assert_eq!(t1, t0, "T1 fault mismatch for {k:#x}");
        assert_eq!(t2, t0, "T2 fault mismatch for {k:#x}");
        assert_ne!(t0.0 & (1 << 8), 0, "expected ESR.CM=1 for {k:#x}");
        assert_eq!(t0.1, 0x1000);
        assert_eq!(t0.2, 127);
    }

    // 3. PAN=1: EL1 `DC CVAU` on a user-accessible page succeeds via `walk_ignoring_pan`
    //    without populating the EL1 Read-TLB.
    let (mut cpu, board) = crate::cpu::tests::machine();
    let l1 = 0x4001_0000u64;
    let l2 = 0x4001_1000u64;
    write_words(
        &board,
        l1 + 8,
        &[(l2 | 0x3) as u32, ((l2 | 0x3) >> 32) as u32],
    );
    let upte = 0x4020_0000u64 | 0x441; // AP[1]=1 (EL0 RW)
    write_words(&board, l2 + 8, &[upte as u32, (upte >> 32) as u32]);
    cpu.regime.tcr = 25 | (25 << 16) | (2 << 32);
    cpu.regime.ttbr = [l1, l1];
    cpu.regime.sctlr |= 1;
    cpu.regime.pan = true;
    assert_eq!(
        cpu.cache_maint_pa(&board, 0x4020_0000, false),
        Ok(0x4020_0000)
    );
    assert!(
        cpu.tlb
            .lookup(0x4020_0000, super::super::mmu::Access::Read, false)
            .is_none(),
        "PAN=1 cache maintenance on a user page must not populate EL1 Read-TLB"
    );
}

#[test]
fn t1_and_t2_dczid_el0_respects_el0_dze_flag() {
    use super::super::sysreg::{DCZID, DCZID_DZP, DCZID_EL0, SCTLR_DZE};
    let enc_mrs_dczid = 0xd520_0000 | ((DCZID_EL0 as u32) << 5); // mrs x0, dczid_el0
    let run_case = |mode: JitMode, el: u8, dze: bool| -> u64 {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.set_mode(el, el != 0);
        if dze {
            cpu.regime.sctlr |= SCTLR_DZE;
        } else {
            cpu.regime.sctlr &= !SCTLR_DZE;
        }
        // Vector table at 0x4000_2000; lower-EL A64 sync vector is at +0x400.
        // SVC #0 exits EL0 into the EL1 handler which powers off via PSCI.
        cpu.sys.vbar = 0x4000_2000;
        let psci_off = [
            0xd2b0_8000, // movz x0, #0x8400, lsl #16
            0xf280_0100, // movk x0, #8
            0xd400_0002, // hvc #0
        ];
        let el0_prog = [
            enc_mrs_dczid, // mrs x0, dczid_el0
            0xaa00_03e1,   // mov x1, x0
            0xd400_0001,   // svc #0 (or at EL1, fall into handler)
        ];
        write_words(&board, 0x4000_0000, &el0_prog);
        // Current-EL SPx sync (+0x200) and Lower-EL A64 sync (+0x400) both power off.
        write_words(&board, 0x4000_2200, &psci_off);
        write_words(&board, 0x4000_2400, &psci_off);
        cpu.run(&board);
        cpu.x[1]
    };

    for (el, dze, expected) in [
        (0, false, DCZID | DCZID_DZP),
        (0, true, DCZID),
        (1, false, DCZID),
        (1, true, DCZID),
    ] {
        for mode in [JitMode::Off, JitMode::T1Sync, JitMode::Sync] {
            assert_eq!(
                run_case(mode, el, dze),
                expected,
                "DCZID_EL0 mismatch for mode={mode:?} el={el} dze={dze}"
            );
        }
    }
}

#[test]
fn t2_lifts_media_simd_uabal_addhn_uadalp_uabd_urhadd_rshrn() {
    // Exercises all 6 newly lifted ffmpeg/media AdvSIMD families in Cranelift T2
    // with zero SIMD fallbacks and bit-exact equivalence to T0.
    let program = [
        0x2e21_5002, // uabal   v2.8h, v0.8b, v1.8b
        0x6e21_5002, // uabal2  v2.8h, v0.16b, v1.16b
        0x0e61_5003, // sabal   v3.4s, v0.4h, v1.4h
        0x4ea1_7004, // sabdl2  v4.2d, v0.4s, v1.4s
        0x6e60_6845, // uadalp  v5.4s, v2.8h
        0x2e20_2806, // uaddlp  v6.4h, v0.8b (q=0, zeros high 64 bits)
        0x0e61_4047, // addhn   v7.4h, v2.4s, v1.4s
        0x4e61_6047, // subhn2  v7.8h, v2.4s, v1.4s
        0x6ea1_4048, // raddhn2 v8.4s, v2.2d, v1.2d
        0x6e21_1409, // urhadd  v9.16b, v0.16b, v1.16b
        0x4e61_040a, // shadd   v10.8h, v0.8h, v1.8h
        0x6e21_740b, // uabd    v11.16b, v0.16b, v1.16b
        0x4e61_7c0c, // saba    v12.8h, v0.8h, v1.8h
        0x0f10_8c4d, // rshrn   v13.4h, v2.4s, #16
        0x4f10_8c4d, // rshrn2  v13.8h, v2.4s, #16
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];
    for &w in &program[..15] {
        assert!(
            simd_lift::decode_lifted(w).is_some(),
            "expected SIMD word {w:08x} to lift natively in T2"
        );
    }
    let run = |mode: JitMode| -> ([u128; 16], usize) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.v[0] = 0x80ff_7f01_fedc_ba98_00ff_807f_1234_5678;
        cpu.v[1] = 0x7f00_80fe_0123_4567_ff00_7f80_edcb_a987;
        cpu.v[2] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
        cpu.v[3] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        cpu.v[5] = 0x0001_0002_0003_0004_0005_0006_0007_0008;
        cpu.v[7] = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_1111_2222;
        cpu.v[8] = 0x1234_5678_9abc_def0_0fed_cba9_8765_4321;
        cpu.v[12] = 0x0010_0020_0030_0040_0050_0060_0070_0080;
        cpu.v[13] = 0xdead_beef_cafe_babe_0123_4567_89ab_cdef;
        write_words(&board, 0x4000_0000, &program);
        cpu.run(&board);
        let mut out = [0u128; 16];
        out.copy_from_slice(&cpu.v[..16]);
        (out, board.jit.compiled_count())
    };
    let (t0_v, _) = run(JitMode::Off);
    let (t2_v, compiled) = run(JitMode::Sync);
    assert_eq!(t2_v, t0_v, "T2 media SIMD mismatch vs T0");
    assert_eq!(compiled, 1, "expected 1 compiled T2 region, got {compiled}");
}

#[test]
fn t2_sat_add_sub_matches_t0_and_qc() {
    let sat3 =
        |q: bool, u: bool, scalar: bool, size: u32, sub: bool, rm: u32, rn: u32, rd: u32| -> u32 {
            0x0e20_0400
                | ((q as u32) << 30)
                | ((u as u32) << 29)
                | ((scalar as u32) << 28)
                | (size << 22)
                | (rm << 16)
                | ((if sub { 0b00101 } else { 0b00001 }) << 11)
                | (rn << 5)
                | rd
        };
    assert_eq!(sat3(true, true, true, 1, true, 0, 0, 0), 0x7e60_2c00);

    let run_one = |word: u32, v1: u128, v2: u128, mode: JitMode| -> (u128, u32, usize) {
        let program = [
            word,
            0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
            0xf280_0100, // movk x0, #8
            0xd400_0002, // hvc #0
        ];
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.v[0] = u128::MAX; // pre-fill rd to verify upper-bit zeroing
        cpu.v[1] = v1;
        cpu.v[2] = v2;
        write_words(&board, 0x4000_0000, &program);
        cpu.run(&board);
        (cpu.v[0], cpu.fpsr, board.jit.compiled_count())
    };

    // Test pairs: (inactive-only saturation, active saturation, signed/unsigned boundaries).
    let pairs: &[(u128, u128)] = &[
        // Low lane does not saturate, high 64-bit / high bytes would saturate if not masked.
        (
            0xffff_8000_7fff_ffff_0000_0000_0000_0010,
            0xffff_7fff_8000_0001_0000_0000_0000_0005,
        ),
        // Active saturation on both unsigned and signed ops across B/H/S/D.
        (
            0x8000_0000_8000_0000_7fff_ffff_7fff_ffff,
            0x0000_0001_ffff_ffff_0000_0001_8000_0001,
        ),
        (
            0x0000_0000_0000_0000_0000_0000_0000_0001,
            0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        ),
        (
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            0x0000_0000_0000_0001_8000_0000_0000_0000,
        ),
    ];

    for &u in &[false, true] {
        for &sub in &[false, true] {
            for size in 0u32..=3 {
                for &(scalar, q) in &[(true, true), (false, false), (false, true)] {
                    if !scalar && size == 3 && !q {
                        continue;
                    }
                    let word = sat3(q, u, scalar, size, sub, 2, 1, 0);
                    assert!(
                        simd_lift::decode_lifted(word).is_some(),
                        "expected saturating op {word:08x} to lift natively in T2"
                    );
                    for &(v1, v2) in pairs {
                        let (t0_v, t0_fpsr, _) = run_one(word, v1, v2, JitMode::Off);
                        let (t2_v, t2_fpsr, compiled) = run_one(word, v1, v2, JitMode::Sync);
                        assert_eq!(
                            (t2_v, t2_fpsr),
                            (t0_v, t0_fpsr),
                            "mismatch for word={word:08x} v1={v1:032x} v2={v2:032x}"
                        );
                        assert_eq!(compiled, 1);
                    }
                }
            }
        }
    }
    // Verify scalar uqsub h0, h1, h2 does not set QC when only upper bytes underflow.
    let uqsub_h = sat3(true, true, true, 1, true, 2, 1, 0);
    let (v, fpsr, _) = run_one(
        uqsub_h,
        0x0000_0000_0000_0000_0000_0000_0000_0020,
        0xffff_ffff_ffff_ffff_ffff_ffff_ffff_0010,
        JitMode::Sync,
    );
    assert_eq!((v, fpsr), (0x10, 0));
}

#[test]
fn t2_multi_tbl_var_shift_and_addlv_match_t0() {
    let enc_tbl = |q: bool, extend: bool, tables: u32, rm: u32, rn: u32, rd: u32| -> u32 {
        0x0e00_0000
            | ((q as u32) << 30)
            | (rm << 16)
            | ((tables - 1) << 13)
            | ((extend as u32) << 12)
            | (rn << 5)
            | rd
    };
    let enc_shl = |q: bool, u: bool, scalar: bool, size: u32, rm: u32, rn: u32, rd: u32| -> u32 {
        0x0e20_4400
            | ((q as u32) << 30)
            | ((u as u32) << 29)
            | ((scalar as u32) << 28)
            | (size << 22)
            | (rm << 16)
            | (rn << 5)
            | rd
    };
    let enc_addlv = |q: bool, u: bool, size: u32, rn: u32, rd: u32| -> u32 {
        0x0e30_3800 | ((q as u32) << 30) | ((u as u32) << 29) | (size << 22) | (rn << 5) | rd
    };

    // 1. Multi-register TBL/TBX (1..=4 tables, including register wrap v30,v31,v0,v1).
    let idx_vec = 0xff_80_40_3f_30_2f_20_1f_10_0f_00_31_21_11_01_7fu128;
    let tbl_prog = [
        enc_tbl(true, false, 2, 5, 30, 10), // tbl v10.16b, {v30,v31}, v5
        enc_tbl(true, false, 4, 5, 30, 11), // tbl v11.16b, {v30,v31,v0,v1}, v5 (wraps!)
        enc_tbl(false, true, 3, 5, 30, 12), // tbx v12.8b, {v30,v31,v0}, v5
        enc_tbl(true, true, 4, 5, 30, 13),  // tbx v13.16b, {v30,v31,v0,v1}, v5
        enc_addlv(false, false, 0, 1, 14),  // saddlv h14, v1.8b
        enc_addlv(true, true, 0, 1, 15),    // uaddlv h15, v1.16b
        enc_addlv(false, false, 1, 1, 16),  // saddlv s16, v1.4h
        enc_addlv(true, true, 1, 1, 17),    // uaddlv s17, v1.8h
        enc_addlv(true, false, 2, 1, 18),   // saddlv d18, v1.4s
        enc_addlv(true, true, 2, 1, 19),    // uaddlv d19, v1.4s
        enc_shl(true, false, false, 0, 6, 1, 20), // sshl v20.16b, v1.16b, v6.16b
        enc_shl(false, true, false, 0, 6, 1, 21), // ushl v21.8b, v1.8b, v6.8b
        enc_shl(true, false, false, 1, 6, 1, 22), // sshl v22.8h, v1.8h, v6.8h
        enc_shl(true, true, false, 1, 6, 1, 23), // ushl v23.8h, v1.8h, v6.8h
        enc_shl(true, false, false, 2, 6, 1, 24), // sshl v24.4s, v1.4s, v6.4s
        enc_shl(true, true, false, 2, 6, 1, 25), // ushl v25.4s, v1.4s, v6.4s
        enc_shl(true, false, false, 3, 6, 1, 26), // sshl v26.2d, v1.2d, v6.2d
        enc_shl(true, true, false, 3, 6, 1, 27), // ushl v27.2d, v1.2d, v6.2d
        enc_shl(true, false, true, 3, 6, 1, 28), // sshl d28, d1, d6
        enc_shl(true, true, true, 3, 6, 1, 29), // ushl d29, d1, d6
        0xd2b0_8000,                        // PSCI_SYSTEM_OFF
        0xf280_0100,
        0xd400_0002,
    ];
    for &w in &tbl_prog[..20] {
        assert!(
            simd_lift::decode_lifted(w).is_some(),
            "expected SIMD word {w:08x} to lift natively in T2"
        );
    }
    let run = |mode: JitMode| -> ([u128; 32], usize) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.v[30] = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110;
        cpu.v[31] = 0x2f2e_2d2c_2b2a_2928_2726_2524_2322_2120;
        cpu.v[0] = 0x3f3e_3d3c_3b3a_3938_3736_3534_3332_3130;
        cpu.v[1] = 0x80ff_7f01_fedc_ba98_00ff_807f_9234_5678;
        cpu.v[5] = idx_vec;
        // Shift amounts covering +0, +1, +7, +8, +63, +64, -1, -7, -8, -64, -128,
        // with non-zero high bytes in H/S/D lanes to test low-byte i8 extraction.
        cpu.v[6] = 0x5580_aa40_12ff_34f8_7708_8807_99f9_bb03;
        cpu.v[12] = 0xdead_beef_cafe_babe_0123_4567_89ab_cdef;
        cpu.v[13] = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_1111_2222;
        write_words(&board, 0x4000_0000, &tbl_prog);
        cpu.run(&board);
        (cpu.v, board.jit.compiled_count())
    };
    let (t0_v, _) = run(JitMode::Off);
    let (t2_v, compiled) = run(JitMode::Sync);
    assert_eq!(
        t2_v, t0_v,
        "T2 multi-reg TBL / SSHL / USHL / ADDLV mismatch vs T0"
    );
    assert_eq!(compiled, 1);
}

#[test]
fn t2_hoisted_fp_ctx_refreshes_ixc_and_catches_single_guard_edges() {
    // Exercises hoisted `FPCR == 0` + sticky `FPSR.IXC` refresh across a T2
    // loop starting with `FPSR = 0`, plus single-guard edge cases (NaN, Inf,
    // div-by-zero, negative sqrt, FMLS, and non-default FPCR rounding).
    let prog = [
        0x1e61_2800, // fadd d0, d0, d1 (iter 1 sets IXC=1 via slow path + refreshes var)
        0x1f41_0802, // fmadd d2, d0, d1, d2
        0x1e63_1804, // fdiv d4, d0, d3
        0x1e61_c0a5, // fsqrt d5, d5
        0x4e66_cc07, // fmla v7.2d, v0.2d, v6.2d
        0x4ee6_cc08, // fmls v8.2d, v0.2d, v6.2d
        0x1e62_4009, // fcvt s9, d0 (narrowing)
        0x1e22_c12a, // fcvt d10, s9 (widening)
        0x7100_054a, // subs w10, w10, #1
        0x54ff_fee1, // b.ne -36 (loop back to fadd)
        0xd2b0_8000, // PSCI_SYSTEM_OFF
        0xf280_0100,
        0xd400_0002,
    ];
    let cases: &[(u32, f64, f64, f64, f64)] = &[
        // 1. Default FPCR=0, FPSR=0, inexact normal loop (1.0 + 1/3 transitions IXC 0->1).
        (0, 1.0, 1.0 / 3.0, 3.0, 2.0),
        // 2. Non-default FPCR (round toward +Inf -> bit 22 = 1): must stay slow & bit-exact.
        (1 << 22, 1.0, 1.0 / 3.0, 3.0, 2.0),
        // 3. Edge inputs: div-by-zero, negative sqrt, Inf, signaling NaN.
        (0, f64::INFINITY, 0.0, 0.0, -4.0),
        (0, f64::from_bits(0x7ff0_0000_0000_0001), 1.0, 1.0, -0.0),
    ];
    for &(fpcr, d0, d1, d3, d5) in cases {
        let run = |mode: JitMode| -> ([u128; 11], u32, usize) {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            cpu.sys.cpacr = 3 << 20;
            cpu.fpcr = fpcr;
            cpu.fpsr = 0;
            cpu.x[10] = 4;
            cpu.v[0] = (d0.to_bits() as u128) | ((d1.to_bits() as u128) << 64);
            cpu.v[1] = d1.to_bits() as u128;
            cpu.v[2] = 0.5f64.to_bits() as u128;
            cpu.v[3] = d3.to_bits() as u128;
            cpu.v[5] = d5.to_bits() as u128;
            cpu.v[6] = (1.5f64.to_bits() as u128) | ((2.25f64.to_bits() as u128) << 64);
            cpu.v[7] = (0.25f64.to_bits() as u128) | ((0.75f64.to_bits() as u128) << 64);
            cpu.v[8] = (4.0f64.to_bits() as u128) | ((5.0f64.to_bits() as u128) << 64);
            write_words(&board, 0x4000_0000, &prog);
            cpu.run(&board);
            let mut out = [0u128; 11];
            out.copy_from_slice(&cpu.v[..11]);
            (out, cpu.fpsr, board.jit.compiled_count())
        };
        let (t0_v, t0_fpsr, _) = run(JitMode::Off);
        let (t2_v, t2_fpsr, compiled) = run(JitMode::Sync);
        assert_eq!(
            (t2_v, t2_fpsr),
            (t0_v, t0_fpsr),
            "hoisted FP ctx mismatch for fpcr={fpcr:#x} d0={d0} d3={d3} d5={d5}"
        );
        assert_eq!(compiled, 1);
    }
}

#[test]
fn t1_and_t2_fused_move_const_and_adr_add_match_t0() {
    let prog = [
        // 1. 64-bit MOVZ + 3x MOVK -> 0xdead_beef_cafe_babe
        0xd297_57c1, // movz x1, #0xbabe
        0xf2b9_5fc1, // movk x1, #0xcafe, lsl #16
        0xf2d7_dde1, // movk x1, #0xbeef, lsl #32
        0xf2fb_d5a1, // movk x1, #0xdead, lsl #48
        // 2. 64-bit MOVN + MOVK -> !0x1234 with bits 31..16 = 0x5678
        0x9282_4682, // movn x2, #0x1234
        0xf2aa_cf02, // movk x2, #0x5678, lsl #16
        // 3. Mixed 64-bit MOVZ + 32-bit MOVK (must zero upper 32 bits)
        0xd2c0_0023, // movz x3, #1, lsl #32
        0x728a_aa63, // movk w3, #0x5553
        // 4. ADRP + ADD (same rd: immhi=1, immlo=0 -> +4 pages = +0x4000)
        0x9000_0024, // adrp x4, +0x4000
        0x9109_5084, // add x4, x4, #0x254
        // 5. ADRP + SUB (negative page offset, same rd)
        0xb0ff_ffe5, // adrp x5, -0x3000 (immlo=1, immhi=-1 -> -3 pages)
        0xd101_00a5, // sub x5, x5, #0x40
        // 6. ADR + ADD (same rd)
        0x1000_0106, // adr x6, +0x20
        0x9100_40c6, // add x6, x6, #0x10
        // 7. Non-fused ADRP x7 + ADD x8, x7, #0x80 (x7 must keep page base)
        0x9000_0047, // adrp x7, +0x2000
        0x9102_00e8, // add x8, x7, #0x80
        // 8. ADRP outside signed 32-bit range (+3 GiB = 0x300000 pages) + ADD shifted LSL #12
        0x9060_0009, // adrp x9, +0xc000_0000
        0x9140_1129, // add x9, x9, #0x4000 (imm12=4, shift=12)
        0xd2b0_8000, // PSCI_SYSTEM_OFF
        0xf280_0100,
        0xd400_0002,
    ];
    let run = |mode: JitMode| -> [u64; 10] {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        let mut out = [0u64; 10];
        out.copy_from_slice(&cpu.x[..10]);
        out
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    let t2 = run(JitMode::Sync);
    assert_eq!(t1, t0, "T1 fused MOVZ+MOVK / ADRP+ADD mismatch vs T0");
    assert_eq!(t2, t0, "T2 fused MOVZ+MOVK / ADRP+ADD mismatch vs T0");
    assert_eq!(t0[1], 0xdead_beef_cafe_babe);
    assert_eq!(t0[3], 0x0000_0000_0000_5553);
    assert_eq!(t0[4], 0x4000_4254);
    assert_eq!(t0[8], t0[7] + 0x80);
    assert_eq!(t0[9], 0x4000_0000 + 0xc000_0000 + 0x4000);
}

#[test]
fn t2_patches_non_promotable_t1_rsb_slot_and_preserves_promotable_t1() {
    let (mut cpu, board) = crate::cpu::tests::machine();
    let pfn = board.ram.pfn(0x4000_0000).unwrap();
    board.ram.mark_code_page(pfn);
    let pe = board.ram.page_epoch(pfn);
    let ic = board.ram.ic_all_epoch();
    cpu.jit.code_epoch = board.ram.code_epoch();
    cpu.jit.reclaim_epoch = board.jit.reclaim_epoch();

    // Publish a dummy T2 caller block holding two trailing 4-byte RSB slots (`u32::MAX`).
    let mut caller_code = [0x90u8; 16];
    caller_code[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    caller_code[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    let (caller_fn, _) = board
        .jit
        .publish_tier(
            test_meta(0x4000_0000, 0, pfn, pe, ic),
            &caller_code,
            &[],
            2,
            false,
        )
        .unwrap();
    let slot_non_promotable = (caller_fn as usize) + 8;
    let slot_promotable = (caller_fn as usize) + 12;

    // Publish two T1 return continuations: one pure-scalar (non-promotable), one promotable.
    let (t1_scalar, _) = board
        .jit
        .publish_tier(
            test_meta(0x4000_0040, 0, pfn, pe, ic),
            &[0xc3],
            &[],
            1,
            false,
        )
        .unwrap();
    let (t1_promotable, _) = board
        .jit
        .publish_tier(
            test_meta(0x4000_0080, 0, pfn, pe, ic),
            &[0xc3],
            &[],
            1,
            true,
        )
        .unwrap();

    let meta_t2 = 2u64 << 8;
    // SAFETY: pointers and slot addresses live inside `board.jit`'s active W^X half.
    unsafe {
        let off_scalar =
            jit_patch_rsb_slot(&mut cpu, &board, 0x4000_0040, slot_non_promotable, meta_t2);
        assert_eq!(
            off_scalar,
            ((t1_scalar as usize) - board.jit.rx_base()) as u64
        );
        // Non-promotable pure-scalar T1 return slot must be patched permanently!
        assert_eq!(
            (slot_non_promotable as *const u32).read(),
            off_scalar as u32
        );
        // And `JitL1` must now hold the resolved target.
        assert!(cpu.jit.l1.lookup(0x4000_0040, 0).is_some());

        let off_prom = jit_patch_rsb_slot(&mut cpu, &board, 0x4000_0080, slot_promotable, meta_t2);
        assert_eq!(
            off_prom,
            ((t1_promotable as usize) - board.jit.rx_base()) as u64
        );
        // Promotable T1 return slot stays unpatched (`u32::MAX`) so later T2 promotion takes effect.
        assert_eq!((slot_promotable as *const u32).read(), u32::MAX);
    }
}

#[test]
fn t1_five_slot_gpr_cache_preserves_r13_across_slow_memory_helpers() {
    // Exercises all 5 non-shadow T1 GPR cache slots (`r8..r11` + callee-saved `r13`)
    // across cold-TLB load/store/ldp/stp slow-path trampolines that reload `board_ptr`
    // from `Cpu.jit.board_ptr`, verifying bit-exact equivalence against T0.
    let program = [
        0x9100_0421, // add x1, x1, #1
        0x9100_0842, // add x2, x2, #2
        0x9100_0c63, // add x3, x3, #3
        0x9100_1084, // add x4, x4, #4
        0x9100_14a5, // add x5, x5, #5  (populates 5th slot: r13)
        0xf900_00c1, // str x1, [x6]    (cold TLB -> store_miss trampoline)
        0xf940_00c7, // ldr x7, [x6]    (hit or miss)
        0xa901_0cc2, // stp x2, x3, [x6, #16]
        0xa941_24c8, // ldp x8, x9, [x6, #16]
        0x8b05_0021, // add x1, x1, x5  (uses dirty r13 after slow helpers)
        0x8b04_0042, // add x2, x2, x4
        0x8b03_0063, // add x3, x3, x3
        0x8b08_00e7, // add x7, x7, x8
        0x8b09_00e7, // add x7, x7, x9
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];
    let run = |mode: JitMode| -> [u64; 31] {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[1] = 0x1111_0000;
        cpu.x[2] = 0x2222_0000;
        cpu.x[3] = 0x3333_0000;
        cpu.x[4] = 0x4444_0000;
        cpu.x[5] = 0x5555_0000;
        cpu.x[6] = 0x4001_0000; // cold data page
        write_words(&board, 0x4000_0000, &program);
        cpu.run(&board);
        cpu.x
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    assert_eq!(t1, t0);
}

#[test]
fn t1_future_aware_reg_cache_bypass_and_eviction_matches_t0() {
    // Exercises Belady next-use eviction and dead-register bypass across >5 live
    // GPRs, including partial-write read-modify-write ops (`movk`, `bfi`),
    // dead one-shot reads/writes while all 5 cache slots are live, and
    // overwrite-before-read kills.
    let program = [
        0x9100_0421, // add x1, x1, #1
        0x9100_0842, // add x2, x2, #2
        0x9100_0c63, // add x3, x3, #3
        0x9100_1084, // add x4, x4, #4
        0x9100_14a5, // add x5, x5, #5      (all 5 slots live: x1..x5)
        0x8b06_00e8, // add x8, x7, x6      (x6,x7 dead reads + x8 dead write -> bypasses)
        0xf2a1_2349, // movk x9, #0x91a, lsl #16 (reads+writes x9)
        0xb350_3c2a, // bfi x10, x1, #48, #16    (reads x1 and x10, writes x10)
        0x8b02_0021, // add x1, x1, x2      (uses live x1, x2)
        0x8b04_0063, // add x3, x3, x4      (uses live x3, x4)
        0x8b05_0021, // add x1, x1, x5      (uses live x5)
        0xd280_0542, // movz x2, #0x2a      (pure overwrite of x2)
        0x8b0a_0129, // add x9, x9, x10     (reads x9, x10)
        0x8b02_0063, // add x3, x3, x2
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];
    let run = |mode: JitMode| -> [u64; 31] {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        for (i, slot) in cpu.x[1..=10].iter_mut().enumerate() {
            *slot = 0x1000_0000_0000_0000u64.wrapping_mul((i + 1) as u64) ^ 0xdead_beef;
        }
        write_words(&board, 0x4000_0000, &program);
        cpu.run(&board);
        cpu.x
    };
    assert_eq!(run(JitMode::T1Sync), run(JitMode::Off));
}

#[test]
fn t1_direct_cache_bmi1_bmi2_and_lea_match_t0() {
    // Exercises direct-in-cache T1 lowering (MOV, LEA for ADD/SUB imm and
    // ADD+LSL 0..3, in-place ALU, BMI1 ANDN for BIC/BICS, BMI2 SHLX/SHRX/SARX/RORX,
    // and direct CMP/TST/CBZ/TBZ) for both 64-bit and 32-bit widths against T0.
    let program = [
        0xaa01_03e5, // mov x5, x1                 (ORR xzr -> direct mov)
        0x2a02_03e6, // mov w6, w2                 (32-bit zero-ext mov)
        0x9100_4427, // add x7, x1, #0x11          (LEA disp > 0)
        0xd100_1c48, // sub x8, x2, #7             (LEA disp < 0)
        0x8b02_0c29, // add x9, x1, x2, lsl #3     (LEA SIB scale=8)
        0x8b03_04e7, // add x7, x7, x3, lsl #1     (LEA SIB scale=2)
        0x8a23_002a, // bic x10, x1, x3            (BMI1 ANDN 64-bit)
        0x6a24_004b, // bics w11, w2, w4           (BMI1 ANDN 32-bit + flags)
        0x9ac3_202c, // lslv x12, x1, x3           (BMI2 SHLX 64-bit)
        0x1ac4_244d, // lsrv w13, w2, w4           (BMI2 SHRX 32-bit)
        0x9ac3_282e, // asrv x14, x1, x3           (BMI2 SARX 64-bit)
        0x93c2_444f, // ror x15, x2, #17           (BMI2 RORX 64-bit)
        0x1381_2c30, // ror w16, w1, #11           (BMI2 RORX 32-bit)
        0x8b05_00a5, // add x5, x5, x5             (in-place add)
        0xca06_00e7, // eor x7, x7, x6             (in-place xor)
        0xeb08_00ff, // cmp x7, x8                 (direct cmp)
        0x9a89_b14a, // csel x10, x10, x9, lt      (uses cmp flags)
        0xea0b_00df, // tst x6, x11                (direct tst)
        0x5400_0040, // b.eq +8                    (uses tst flags)
        0x9100_054a, // add x10, x10, #1
        0x3620_004e, // tbz w14, #4, +8            (direct tbz)
        0x9100_094a, // add x10, x10, #2
        0xb500_004c, // cbnz x12, +8               (direct cbnz)
        0x9100_114a, // add x10, x10, #4
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];
    let run = |mode: JitMode| -> ([u64; 31], u8) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[1] = 0xf0e1_d2c3_b4a5_9687;
        cpu.x[2] = 0x8765_4321_fedc_ba98;
        cpu.x[3] = 5;
        cpu.x[4] = 9;
        write_words(&board, 0x4000_0000, &program);
        cpu.run(&board);
        (cpu.x, cpu.nzcv)
    };
    assert_eq!(run(JitMode::T1Sync), run(JitMode::Off));
}

#[test]
fn t1_exact_fit_self_loop_preserves_regs_and_handles_countdown_yield() {
    // Tight exact-fit self-loop (3 distinct GPRs <= 5 slots) iterating 5,000 times
    // so it crosses multiple `POLL_INTERVAL` countdown yields on the backedge,
    // exercising zero-spill backedge residency and yield/exit flush fidelity.
    let program = [
        0x8b02_0021, // loop: add x1, x1, x2
        0x9100_0442, //       add x2, x2, #1
        0xd100_0463, //       sub x3, x3, #1
        0xb5ff_ffa3, //       cbnz x3, loop (-12)
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];
    let run = |mode: JitMode| -> [u64; 31] {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[1] = 0;
        cpu.x[2] = 1;
        cpu.x[3] = 5_000;
        write_words(&board, 0x4000_0000, &program);
        cpu.run(&board);
        cpu.x
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    assert_eq!(t1, t0);
    assert_eq!(t1[1], 5_000 * 5_001 / 2);
}

#[test]
fn jit_lifts_rounding_shifts_sat_narrow_and_vec_fp_cvt_exact() {
    // Verify SRSHR/URSHR/SRSRA/URSRA (incl. right==width), SQXTUN/SQXTN/UQXTN,
    // SQSHRUN/SQRSHRUN/SQSHRN/UQRSHRN (vector + scalar + FPSR.QC), and guarded
    // vector/scalar SCVTF/UCVTF/FCVTZS/FCVTZU match T0 bit-for-bit across fast
    // and slow paths (FPSR.IXC=0, NaN, out-of-range, -0.5 unsigned).
    let int_prog = [
        0x4f18_2401u32, // srshr  v1.8h, v0.8h, #8
        0x6f10_2402,    // urshr  v2.8h, v0.8h, #16   (right == width!)
        0x4f10_2403,    // srshr  v3.8h, v0.8h, #16   (right == width -> 0!)
        0x4f1c_3401,    // srsra  v1.8h, v0.8h, #4
        0x6f1c_3402,    // ursra  v2.8h, v0.8h, #4
        0x2e21_2804,    // sqxtun v4.8b, v0.8h
        0x6e21_2804,    // sqxtun2 v4.16b, v0.8h
        0x0e61_4805,    // sqxtn  v5.4h, v0.4s
        0x2e61_4806,    // uqxtn  v6.4h, v0.4s
        0x7e21_2807,    // sqxtun b7, h0              (scalar)
        0x2f08_8408,    // sqshrun v8.8b, v0.8h, #8
        0x6f08_8c08,    // sqrshrun2 v8.16b, v0.8h, #8
        0x0f0f_9409,    // sqshrn v9.8b, v0.8h, #1
        0x2f0f_9c0a,    // uqrshrn v10.8b, v0.8h, #1  (0xffff + round overflow check!)
        0x7f08_9c0b,    // uqrshrn b11, h0, #8        (scalar)
        0x5f70_240c,    // srshr  d12, d0, #16        (scalar D)
        0x0ea1_480d,    // sqxtn  v13.2s, v0.2d       (size==2 I64X2 -> I32X4)
        0x2f28_840e,    // sqshrun v14.2s, v0.2d, #24 (size==2 I64X2 -> I32X4)
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #8
        0xd400_0002,    // hvc #0
    ];
    for &w in &int_prog[..int_prog.len() - 3] {
        assert!(
            simd_lift::decode_lifted(w).is_some(),
            "expected SIMD word {w:#010x} to be lifted natively"
        );
    }
    let run_int = |mode: JitMode, v0: u128| -> ([u128; 32], u32, usize) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.v[0] = v0;
        cpu.v[4] = 0xdead_beef_cafe_babe_1234_5678_9abc_def0;
        cpu.v[8] = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00;
        write_words(&board, 0x4000_0000, &int_prog);
        cpu.run(&board);
        (cpu.v, cpu.fpsr, board.jit.compiled_count())
    };
    // Case 1: saturating inputs (0xffff, 0x8000, 0x7fff, -1, etc.)
    let sat_in = 0xffff_8000_7fff_01ff_fffe_0080_0001_8001u128;
    let (v_t2, fpsr_t2, compiled) = run_int(JitMode::Sync, sat_in);
    let (v_t0, fpsr_t0, _) = run_int(JitMode::Off, sat_in);
    assert_eq!((v_t2, fpsr_t2), (v_t0, fpsr_t0));
    assert_eq!(compiled, 1);
    // Case 2: non-saturating small positive inputs -> FPSR.QC must remain 0!
    let nosat_in = 0x0000_0000_0000_0010_0000_0000_0000_0008u128;
    let (v_t2, fpsr_t2, compiled) = run_int(JitMode::Sync, nosat_in);
    let (v_t0, fpsr_t0, _) = run_int(JitMode::Off, nosat_in);
    assert_eq!((v_t2, fpsr_t2), (v_t0, fpsr_t0));
    assert_eq!(compiled, 1);
    assert_eq!(
        fpsr_t2 & (1 << 27),
        0,
        "FPSR.QC must stay clear when no lane saturates"
    );

    // Vector + scalar SCVTF/UCVTF and FCVTZS/FCVTZU across fast and slow paths,
    // including 2S and scalar S with NaN/Inf in inactive upper lanes.
    let fp_prog = [
        0x4e21_d801u32, // scvtf  v1.4s, v0.4s
        0x6e21_d802,    // ucvtf  v2.4s, v0.4s
        0x4e61_d803,    // scvtf  v3.2d, v0.2d
        0x6e61_d804,    // ucvtf  v4.2d, v0.2d
        0x5e61_d805,    // scvtf  d5, d0              (scalar D)
        0x0e21_d80d,    // scvtf  v13.2s, v0.2s       (Q=0)
        0x5e21_d80e,    // scvtf  s14, s0             (scalar S)
        0x4ea1_b826,    // fcvtzs v6.4s, v1.4s
        0x6ea1_b847,    // fcvtzu v7.4s, v2.4s
        0x4ee1_b868,    // fcvtzs v8.2d, v3.2d
        0x6ee1_b889,    // fcvtzu v9.2d, v4.2d
        0x5ee1_b8aa,    // fcvtzs d10, d5             (scalar D)
        0x0ea1_b9ef,    // fcvtzs v15.2s, v15.2s      (Q=0 with NaN/Inf in upper lanes)
        0x5ea1_ba10,    // fcvtzs s16, s16            (scalar S with NaN/Inf in upper lanes)
        0x6ea1_b96b,    // fcvtzu v11.4s, v11.4s      (edge cases: -0.5, NaN, Inf, -0.0)
        0x4ee1_b98c,    // fcvtzs v12.2d, v12.2d      (edge cases: -2^63, +2^63)
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16
        0xf280_0100,    // movk x0, #8
        0xd400_0002,    // hvc #0
    ];
    for &w in &fp_prog[..fp_prog.len() - 3] {
        assert!(
            simd_lift::decode_lifted(w).is_some(),
            "expected FP SIMD word {w:#010x} to be lifted natively"
        );
    }
    let run_fp = |mode: JitMode, init_fpsr: u32| -> ([u128; 32], u32, usize) {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20;
        cpu.fpsr = init_fpsr;
        cpu.v[0] = 0xffff_fffe_8000_0000_7fff_ffff_0000_002au128;
        let f32_edges = [
            (-0.5f32).to_bits(),
            f32::NAN.to_bits(),
            (-0.0f32).to_bits(),
            42.75f32.to_bits(),
        ];
        cpu.v[11] = (f32_edges[0] as u128)
            | ((f32_edges[1] as u128) << 32)
            | ((f32_edges[2] as u128) << 64)
            | ((f32_edges[3] as u128) << 96);
        cpu.v[12] = ((-9223372036854775808.0f64).to_bits() as u128)
            | ((9223372036854775808.0f64.to_bits() as u128) << 64);
        // Valid low lanes + NaN/Inf in inactive upper lanes (must not trigger slow path/IOC)
        cpu.v[15] = (12.5f32.to_bits() as u128)
            | ((f32::to_bits(-7.25f32) as u128) << 32)
            | ((f32::NAN.to_bits() as u128) << 64)
            | ((f32::INFINITY.to_bits() as u128) << 96);
        cpu.v[16] = (99.5f32.to_bits() as u128)
            | ((f32::NAN.to_bits() as u128) << 32)
            | ((f32::NEG_INFINITY.to_bits() as u128) << 64)
            | ((f32::NAN.to_bits() as u128) << 96);
        write_words(&board, 0x4000_0000, &fp_prog);
        cpu.run(&board);
        (cpu.v, cpu.fpsr, board.jit.compiled_count())
    };
    let (v0, f0, c0) = run_fp(JitMode::Sync, 0);
    let (tv0, tf0, _) = run_fp(JitMode::Off, 0);
    assert_eq!((v0, f0), (tv0, tf0));
    assert_eq!(c0, 1);
    let (v1, f1, c1) = run_fp(JitMode::Sync, 1 << 4);
    let (tv1, tf1, _) = run_fp(JitMode::Off, 1 << 4);
    assert_eq!((v1, f1), (tv1, tf1));
    assert_eq!(c1, 1);
}

#[test]
fn t1_and_t2_el1_msr_ttbr_updates_asid_and_traps_at_el0() {
    use super::super::sysreg::{TTBR0_EL1, TTBR1_EL1};
    let enc_sys = |read: bool, k: u16, rt: u8| -> u32 {
        0xd500_0000 | ((read as u32) << 21) | ((k as u32) << 5) | (rt as u32 & 31)
    };
    let msr_ttbr0 = Insn::System {
        read: false,
        key: TTBR0_EL1,
        rt: 1,
    };
    let msr_ttbr1 = Insn::System {
        read: false,
        key: TTBR1_EL1,
        rt: 2,
    };
    assert!(t1::is_lifted(msr_ttbr0, 0));
    assert!(t1::is_lifted(msr_ttbr1, 0));
    assert!(is_lifted(msr_ttbr0, 0));
    assert!(is_lifted(msr_ttbr1, 0));
    assert!(!t1::is_lifted(msr_ttbr0, FLAG_USER));
    assert!(!t1::is_lifted(msr_ttbr1, FLAG_USER));
    assert!(!is_lifted(msr_ttbr0, FLAG_USER));
    assert!(!is_lifted(msr_ttbr1, FLAG_USER));

    // Execute MSR TTBR0_EL1 (switching ASID) + MSR TTBR1_EL1 + readback across T0, T1, T2.
    // Because MSR TTBR terminates the block and chains through JitL1 at pc+4, verify
    // both architectural values, active TLB/ASID slot, and zero fallbacks in T1/T2.
    let prog = [
        enc_sys(false, TTBR0_EL1, 1), // msr ttbr0_el1, x1 (ASID 0x42)
        enc_sys(false, TTBR1_EL1, 2), // msr ttbr1_el1, x2
        enc_sys(true, TTBR0_EL1, 3),  // mrs x3, ttbr0_el1
        enc_sys(true, TTBR1_EL1, 4),  // mrs x4, ttbr1_el1
        0x9100_0463,                  // add x3, x3, #1 (post-switch execution check)
        0xd2b0_8000,                  // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100,                  // movk x0, #8
        0xd400_0002,                  // hvc #0
    ];
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[1] = (0x42u64 << 48) | 0x4002_0000;
        cpu.x[2] = (0x77u64 << 48) | 0x4003_0000;
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (
            cpu.x[3],
            cpu.x[4],
            cpu.regime.ttbr,
            cpu.tlb.current_set(),
            ((cpu.jit.l1.epoch_shifted >> 8) & 0xff) as u8,
            board.jit.compiled_count(),
        )
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    let t2 = run(JitMode::Sync);
    assert_eq!(
        (t1.0, t1.1, t1.2, t1.3, t1.4),
        (t0.0, t0.1, t0.2, t0.3, t0.4)
    );
    assert_eq!(
        (t2.0, t2.1, t2.2, t2.3, t2.4),
        (t0.0, t0.1, t0.2, t0.3, t0.4)
    );
    assert_eq!(
        t1.3, t1.4,
        "JitL1 ASID slot must match TLB set after MSR TTBR"
    );
    assert!(
        t1.5 >= 3 && t2.5 >= 3,
        "each MSR TTBR terminates block and chains pc+4"
    );
}

#[test]
fn jit_coalesces_same_block_fences_and_uses_lock_add_barrier() {
    use crate::cpu::decode::{BarrierKind, Insn, decode};
    const LOCK_ADD_RSP0: [u8; 5] = [0xf0, 0x83, 0x04, 0x24, 0x00];
    const MFENCE: [u8; 3] = [0x0f, 0xae, 0xf0];
    let count_seq = |haystack: &[u8], needle: &[u8]| -> usize {
        haystack
            .windows(needle.len())
            .filter(|w| *w == needle)
            .count()
    };

    let make_page = |words: &[u32]| -> [Insn; 1024] {
        let mut page = [Insn::Undefined; 1024];
        for (i, &w) in words.iter().enumerate() {
            page[i] = decode(w);
        }
        page
    };

    // `stlr x1, [x0]; add x2, x2, #1; dmb ish; ret` -> 1 barrier (STLR absorbed by DMB SY).
    let stlr_add_dmb = [
        0xc89f_fc01u32, // stlr x1, [x0]
        0x9100_0442,    // add x2, x2, #1
        0xd503_3bbf,    // dmb ish
        0xd65f_03c0,    // ret
    ];
    // `stlr x1, [x0]; ldar x3, [x0]; dmb ish; ret` -> 1 barrier (STLR keeps RCsc barrier, DMB elided).
    let stlr_ldar_dmb = [
        0xc89f_fc01u32, // stlr x1, [x0]
        0xc8df_fc03,    // ldar x3, [x0]
        0xd503_3bbf,    // dmb ish
        0xd65f_03c0,    // ret
    ];
    // `stlr x1, [x0]; str x1, [x0, #8]; dmb ish; ret` -> 2 barriers (STR dirties store buffer).
    let stlr_str_dmb = [
        0xc89f_fc01u32, // stlr x1, [x0]
        0xf900_0401,    // str x1, [x0, #8]
        0xd503_3bbf,    // dmb ish
        0xd65f_03c0,    // ret
    ];

    let tramp = T1Trampolines::default();
    let mut t1 = t1::T1Compiler::default();

    let p1 = make_page(&stlr_add_dmb);
    let c1 = t1.compile_block(&p1, 0, 0, tramp, None).unwrap();
    assert_eq!(
        count_seq(c1, &MFENCE),
        0,
        "T1 must use lock-add, not mfence"
    );
    assert_eq!(
        count_seq(c1, &LOCK_ADD_RSP0),
        1,
        "STLR + ALU + DMB SY must coalesce to 1 Store-Load barrier"
    );

    let p2 = make_page(&stlr_ldar_dmb);
    let c2 = t1.compile_block(&p2, 0, 0, tramp, None).unwrap();
    assert_eq!(
        count_seq(c2, &LOCK_ADD_RSP0),
        1,
        "STLR + LDAR + DMB SY must emit STLR barrier and elide redundant DMB SY"
    );

    let p3 = make_page(&stlr_str_dmb);
    let c3 = t1.compile_block(&p3, 0, 0, tramp, None).unwrap();
    assert_eq!(
        count_seq(c3, &LOCK_ADD_RSP0),
        2,
        "intervening STR must prevent coalescing STLR and DMB SY"
    );

    // Verify exact architectural execution across T0, T1, and T2 (including LSE CAS + DMB SY).
    let prog = [
        0xc89f_fc22u32, // stlr x2, [x1]
        0x9100_0442,    // add x2, x2, #1
        0xd503_3bbf,    // dmb ish
        0xc8df_fc23,    // ldar x3, [x1]
        0xd503_3bbf,    // dmb ish (elided: store_buf_clean)
        0xc8e3_fc22,    // casal x3, x2, [x1] (swaps x3->x2 in [x1])
        0xd503_3bbf,    // dmb ish (elided after LSE LOCK CAS)
        0xf940_0024,    // ldr x4, [x1]
        0xd2b0_8000,    // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100,    // movk x0, #8
        0xd400_0002,    // hvc #0
    ];
    assert!(common::fence_absorbed_ahead(&p1, 1, 4));
    assert!(!common::fence_absorbed_ahead(&p2, 1, 4));
    assert!(!common::fence_absorbed_ahead(&p3, 1, 4));
    assert!(common::insn_preserves_clean_store_buf(Insn::Barrier(
        BarrierKind::DmbLd
    )));

    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.profile = crate::cpu::Profile::NeoverseN1;
        cpu.jit.mode = mode;
        cpu.x[1] = 0x4001_0000;
        cpu.x[2] = 0x1122_3344_5566_7788;
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (cpu.x[2], cpu.x[3], cpu.x[4])
    };
    let t0 = run(JitMode::Off);
    let t1_res = run(JitMode::T1Sync);
    let t2_res = run(JitMode::Sync);
    assert_eq!(t1_res, t0);
    assert_eq!(t2_res, t0);
    assert_eq!(
        t2_res,
        (
            0x1122_3344_5566_7789,
            0x1122_3344_5566_7788,
            0x1122_3344_5566_7789
        )
    );
}

#[test]
fn t1_and_t2_inline_lse_atomics_match_t0_and_respect_ldxr_dekker() {
    use crate::cpu::decode::Insn;
    let cas32_insn = crate::cpu::decode::decode(0x88e2_fc23); // casal w2, w3, [x1]
    assert!(t1::is_lifted(cas32_insn, FLAG_LSE));
    assert!(!t1::is_lifted(cas32_insn, 0));
    assert!(is_lifted(cas32_insn, FLAG_LSE));
    assert!(!is_lifted(cas32_insn, 0));

    // Verify all inline LSE ops (1/2/4/8B CAS match+mismatch with dirty upper
    // bits, LDADD/STADD, SWP, LDCLR/STCLR, LDSET/STSET, LDEOR/STEOR) across
    // T0, T1Sync, and T2 Sync, plus single-vCPU LDXR + LSE + STXR Dekker fallback.
    let prog = [
        // Seed [x1] = 0x1122_3344_5566_7788
        0xf900_0022u32, // str x2, [x1]
        // 32-bit CASAL match with dirty upper bits in x3 -> must zero-extend x3!
        0x88e3_fc24, // casal w3, w4, [x1] (expected 0x55667788 -> 0xdeadbeef)
        // 32-bit CASAL mismatch -> returns 0xdeadbeef into w5 (zero-extended)
        0x88e5_fc24, // casal w5, w4, [x1]
        // 64-bit LDADDAL x6, x7, [x1]
        0xf8e6_0027, // ldaddal x6, x7, [x1]
        // 16-bit SWPALH w8, w9, [x1]
        0x78e8_8029, // swpalh w8, w9, [x1]
        // 8-bit LDSETALB w10, w11, [x1]
        0x38ea_302b, // ldsetalb w10, w11, [x1]
        // 8-bit STCLRLB w12, [x1] (rt=31 store-only path)
        0x386c_103f, // stclrlb w12, [x1]
        // 64-bit LDEORAL x13, x14, [x1]
        0xf8ed_202e, // ldeoral x13, x14, [x1]
        // 64-bit STSETL x15, [x1] (rt=31)
        0xf86f_303f, // stsetl x15, [x1]
        // 32-bit LDCLRAL w16, w17, [x1]
        0xb8f0_1031, // ldclral w16, w17, [x1]
        // Final readback into x18
        0xf940_0032, // ldr x18, [x1]
        // LDXR + LSE STADDL + STXR on [x1 + 16]: Dekker excl_active_vcpus != 0
        // must force LSE onto slow path so STXR observes bumped epoch and fails (w20 == 1).
        0x9100_4033, // add x19, x1, #16
        0xf900_0262, // str x2, [x19]
        0xc85f_7e74, // ldxr x20, [x19]
        0xf866_027f, // staddl x6, [x19] (intervening LSE bumps granule epoch)
        0xf87f_027f, // staddl xzr, [x19] (zero-operand LSE check)
        0xc815_7e64, // stxr w21, x4, [x19] (must fail -> w21 = 1!)
        // Also verify ABA: restore original value via SWP before STXR -> still fails!
        0xc85f_7e76, // ldxr x22, [x19]
        0xf8e4_8277, // swpal x4, x23, [x19]  (A -> B)
        0xf8f7_8278, // swpal x23, x24, [x19] (B -> A)
        0xc819_7e64, // stxr w25, x4, [x19]   (ABA detected -> w25 = 1!)
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];
    // Make sure every inline-lifted LSE instruction in the first half is lifted by T1.
    assert!(matches!(
        crate::cpu::decode::decode(prog[1]),
        Insn::Cas { pair: false, .. }
    ));

    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.profile = crate::cpu::Profile::NeoverseN1;
        cpu.jit.mode = mode;
        cpu.x[1] = 0x4001_0000;
        cpu.x[2] = 0x1122_3344_5566_7788;
        cpu.x[3] = 0xaaaa_bbbb_5566_7788; // dirty upper 32 bits for CAS W match
        cpu.x[4] = 0x0000_0000_dead_beef;
        cpu.x[5] = 0x1234_5678_0000_0001; // mismatch
        cpu.x[6] = 0x0000_0001_0000_0010;
        cpu.x[8] = 0xabcd_1234;
        cpu.x[10] = 0x05;
        cpu.x[12] = 0x01;
        cpu.x[13] = 0x0f0f_0000_0000_00f0;
        cpu.x[15] = 0x0000_0000_0001_0000;
        cpu.x[16] = 0x0000_00f0;
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (
            cpu.x[3], cpu.x[5], cpu.x[7], cpu.x[9], cpu.x[11], cpu.x[14], cpu.x[17], cpu.x[18],
            cpu.x[21], cpu.x[25],
        )
    };
    let t0 = run(JitMode::Off);
    let t1_res = run(JitMode::T1Sync);
    let t2_res = run(JitMode::Sync);
    assert_eq!(t1_res, t0, "T1 inline LSE mismatch vs T0");
    assert_eq!(t2_res, t0, "T2 inline LSE mismatch vs T0");
    assert_eq!(t0.0, 0x5566_7788, "32-bit CAS match must zero-extend");
    assert_eq!(t0.1, 0xdead_beef, "32-bit CAS mismatch must zero-extend");
    assert_eq!(t0.8, 1, "STXR after intervening LSE must fail");
    assert_eq!(t0.9, 1, "STXR after LSE ABA (A->B->A) must fail");
}

#[test]
fn t1_lifts_dsb_isb_daif_and_cntvct_with_exact_traps_and_irq_unmask() {
    use crate::cpu::decode::{BarrierKind, Insn};
    use crate::cpu::sysreg::{CNTPCT_EL0, CNTVCT_EL0, DAIF};
    let enc_sys = |read: bool, k: u16, rt: u8| -> u32 {
        0xd500_0000 | ((read as u32) << 21) | ((k as u32) << 5) | (rt as u32 & 31)
    };

    assert!(t1::is_lifted(Insn::Barrier(BarrierKind::Dsb), 0));
    assert!(t1::is_lifted(Insn::Barrier(BarrierKind::Isb), 0));
    assert!(t1::is_lifted(Insn::Barrier(BarrierKind::Dsb), FLAG_USER));
    assert!(t1::is_lifted(
        Insn::MsrImm {
            op1: 3,
            crm: 2,
            op2: 6
        },
        0
    ));
    assert!(!t1::is_lifted(
        Insn::MsrImm {
            op1: 3,
            crm: 2,
            op2: 6
        },
        FLAG_USER
    ));
    assert!(t1::is_lifted(
        Insn::System {
            read: true,
            key: DAIF,
            rt: 0
        },
        0
    ));
    assert!(!t1::is_lifted(
        Insn::System {
            read: true,
            key: DAIF,
            rt: 0
        },
        FLAG_USER
    ));
    assert!(t1::is_lifted(
        Insn::System {
            read: true,
            key: CNTPCT_EL0,
            rt: 0
        },
        0
    ));
    assert!(!t1::is_lifted(
        Insn::System {
            read: true,
            key: CNTPCT_EL0,
            rt: 0
        },
        FLAG_USER
    ));
    assert!(!t1::is_lifted(
        Insn::System {
            read: true,
            key: CNTVCT_EL0,
            rt: 0
        },
        FLAG_USER
    ));
    assert!(t1::is_lifted(
        Insn::System {
            read: true,
            key: CNTVCT_EL0,
            rt: 0
        },
        FLAG_USER | FLAG_EL0_VCT
    ));

    // Exercise DSB, ISB, DAIFSET/DAIFCLR, MRS/MSR DAIF, and CNTVCT/CNTPCT
    // across T0, T1Sync, and T2 Sync while verifying cached GPR preservation
    // across `clock_now` and exact IRQ delivery on DAIFCLR unmask.
    let prog = [
        0x9100_0421u32,               // add x1, x1, #1 (populate T1 GPR cache)
        0x9100_0842,                  // add x2, x2, #2
        0xd503_3f9f,                  // dsb sy
        0xd503_3fdf,                  // isb
        enc_sys(true, CNTVCT_EL0, 3), // mrs x3, cntvct_el0
        enc_sys(true, CNTPCT_EL0, 4), // mrs x4, cntpct_el0
        0xd503_4fff,                  // msr daifclr, #15 (unmask all)
        enc_sys(true, DAIF, 5),       // mrs x5, daif (0)
        0xd503_4adf,                  // msr daifset, #10 (D|I -> 0xa)
        enc_sys(true, DAIF, 6),       // mrs x6, daif (0xa << 6 = 0x280)
        enc_sys(false, DAIF, 7),      // msr daif, x7 (set to 0x5 << 6 = 0x140)
        enc_sys(true, DAIF, 8),       // mrs x8, daif (0x140)
        0xd503_42ff,                  // msr daifclr, #2 (unmask I)
        0x8b02_0029,                  // add x9, x1, x2 (check cached GPRs survived clock_now)
        0xd2b0_8000,                  // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100,                  // movk x0, #8
        0xd400_0002,                  // hvc #0
    ];
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[1] = 100;
        cpu.x[2] = 200;
        cpu.x[7] = 0x140; // DAIF = 0b0101 << 6
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (
            cpu.x[3], cpu.x[4], cpu.x[5], cpu.x[6], cpu.x[8], cpu.x[9], cpu.daif,
        )
    };
    let t0 = run(JitMode::Off);
    let t1_res = run(JitMode::T1Sync);
    let t2_res = run(JitMode::Sync);
    assert_eq!(
        (t1_res.2, t1_res.3, t1_res.4, t1_res.5, t1_res.6),
        (t0.2, t0.3, t0.4, t0.5, t0.6)
    );
    assert_eq!(
        (t2_res.2, t2_res.3, t2_res.4, t2_res.5, t2_res.6),
        (t0.2, t0.3, t0.4, t0.5, t0.6)
    );
    assert!(t1_res.1 >= t1_res.0, "CNTPCT must be monotonic >= CNTVCT");
    assert_eq!(
        t1_res.5, 303,
        "cached GPRs must survive clock_now trampoline"
    );

    // Verify T1 `MSR DAIFCLR, #2` triggers immediate `EXIT_IRQ_YIELD` when `cpu.irq == true`.
    let irq_prog = [
        0xd503_42ff, // msr daifclr, #2 (unmask I)
        0x9100_0421, // add x1, x1, #1 (must not run before IRQ handler!)
        0xd2b0_8000,
        0xf280_0100,
        0xd400_0002,
    ];
    let irq_handler = [
        0xd280_0542, // movz x2, #42 (marks IRQ taken!)
        0xd2b0_8000, // PSCI_SYSTEM_OFF
        0xf280_0100,
        0xd400_0002,
    ];
    let (mut cpu, board) = crate::cpu::tests::machine();
    cpu.jit.mode = JitMode::T1Sync;
    cpu.arch.sp_sel = true; // EL1h -> IRQ vector at VBAR + 0x280
    cpu.daif = 0xf; // I masked initially
    cpu.sys.vbar = 0x4000_2000;
    write_words(&board, 0x4000_0000, &irq_prog);
    write_words(&board, 0x4000_2280, &irq_handler); // EL1h IRQ vector (+0x280)
    // Pend timer IRQ via board GIC (PPI 27 or directly raise GIC SPI 32).
    board.set_timers(0, true, false);
    // Enable GICD + GICC and PPI 27 in GIC so `board.irq_pending(0)` is true.
    board.write(0, 0x0800_0000, 4, 1); // GICD_CTLR = enable
    board.write(0, 0x0800_0100, 4, 1 << 27); // GICD_ISENABLER0 |= PPI 27
    board.write(0, 0x0801_0000, 4, 1); // GICC_CTLR = enable
    board.write(0, 0x0801_0004, 4, 0xff); // GICC_PMR = 0xff
    cpu.run(&board);
    assert_eq!(cpu.x[2], 42, "T1 DAIFCLR unmask must deliver pending IRQ");
    assert_eq!(
        cpu.x[1], 0,
        "instruction after DAIFCLR must not execute before IRQ entry"
    );
}

#[test]
fn t1_shadow_discovery_stops_before_host_pointer_instructions() {
    use crate::cpu::decode::{Insn, decode};
    // Each second instruction requires host pointers/trampolines and must
    // be excluded from KVM shadow T1 blocks even in Pass 2.
    let banned = [
        0x88e3_fc24u32, // casal w3, w4, [x1]
        0xd503_3f9f,    // dsb sy
        0xd503_3fdf,    // isb
        0xd503_42ff,    // msr daifclr, #2
        0xd518_2001,    // msr ttbr0_el1, x1
        0xd53b_e043,    // mrs x3, cntvct_el0
        0xd53b_e303,    // mrs x3, cntv_tval_el0
        0xd53b_e323,    // mrs x3, cntv_ctl_el0
        0xd53b_e343,    // mrs x3, cntv_cval_el0
        0xd53b_4403,    // mrs x3, fpcr
        0xd53b_4423,    // mrs x3, fpsr
        0xd51b_4403,    // msr fpcr, x3
        0xd51b_4423,    // msr fpsr, x3
    ];
    let tramp = T1Trampolines::default();
    let mut shadow = t1::T1Compiler::shadow();
    // Baseline 1-insn block: `add x0, x0, #1` followed by `Undefined`.
    let mut base_page = [Insn::Undefined; 1024];
    base_page[0] = decode(0x9100_0400);
    let flags = FLAG_LSE | FLAG_FP_ENABLED;
    let base_len = shadow
        .compile_block(&base_page, 0, flags, tramp, None)
        .unwrap()
        .len();
    for &w in &banned {
        let mut page = [Insn::Undefined; 1024];
        page[0] = decode(0x9100_0400); // add x0, x0, #1
        page[1] = decode(w);
        let code = shadow.compile_block(&page, 0, flags, tramp, None).unwrap();
        assert_eq!(
            code.len(),
            base_len,
            "shadow T1 block must stop before host-only insn {w:#010x}"
        );
        assert!(
            shadow
                .compile_block(&page, 1, FLAG_LSE, tramp, None)
                .is_none(),
            "shadow T1 must reject entry at host-only insn {w:#010x}"
        );
    }
}

#[test]
fn t1_slow_trampolines_handle_cold_tlb_sync_and_smc_without_fallback() {
    use crate::cpu::{Diagnostics, Profile, Stats};

    // Program exercises every T1 slow-path trampoline:
    // 1. DSB SY & ISB with stale `code_epoch` -> `sync_tlb` trampoline
    // 2. Cold-TLB STLR -> `stlr_miss` trampoline
    // 3. Cold-TLB LDAR -> `load_miss` trampoline
    // 4. Cold-TLB + active-excl-holder CASAL (64-bit match, 32-bit mismatch)
    //    -> `lse_cas_miss` trampoline
    // 5. Cold-TLB + active-excl-holder LDADDAL & SWPAL -> `lse_rmw_miss` trampoline
    // 6. STLR overwriting a previously compiled target page -> `stlr_miss` SMC exit
    // All with live cached GPRs (`x10`, `x11`) preserved across every slow call,
    // zero `EXIT_FALLBACK`s except the final `HVC #0` (PSCI_SYSTEM_OFF).
    let target_page_prog = [
        0xd280_002c_u32, // movz x12, #1 (patched to #2 via STLR on 2nd call)
        0xd65f_03c0,     // ret
    ];
    let prog = [
        0x9100_054a_u32, // add x10, x10, #1 (populate T1 GPR cache)
        0x9100_096b,     // add x11, x11, #2
        0xd503_3f9f,     // dsb sy -> sync_tlb trampoline (stale code_epoch)
        0xd503_3fdf,     // isb
        0xd63f_0100,     // blr x8 (calls 0x4000_2000 -> compiles code page, x12 = 1)
        0xc89f_fc22,     // stlr x2, [x1] (cold page 0x4001_0000 -> stlr_miss)
        0xc8df_fc23,     // ldar x3, [x1] (reads x2 back)
        0xc8df_fd24,     // ldar x4, [x9] (cold page 0x4001_1000 -> load_miss)
        0xc8e3_fc25,     // casal x3, x5, [x1] (64-bit match -> *x1 = x5, x3 = old)
        0x88e6_fc27,     // casal w6, w7, [x1] (32-bit mismatch -> w6 = old_lo)
        0xf8e5_002d,     // ldaddal x5, x13, [x1] (x13 = old, *x1 += x5)
        0xb8e7_802e,     // swpal w7, w14, [x1] (w14 = old_lo, *(u32*)x1 = w7)
        0xc8df_fc2f,     // ldar x15, [x1] (final memory value)
        // SMC via STLR to compiled code page at x8 (0x4000_2000): patch movz x12, #1 -> #2
        0x889f_fd10, // stlr w16, [x8]
        0xd503_3f9f, // dsb sy
        0xd503_3fdf, // isb
        0xd63f_0100, // blr x8 (re-executes patched page -> x12 = 2)
        0x8b0b_0151, // add x17, x10, x11 (verify cached GPRs survived all trampolines)
        0xd2b0_8000, // movz x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
        0xf280_0100, // movk x0, #8
        0xd400_0002, // hvc #0
    ];

    let run = |mode: JitMode, force_excl: bool| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.profile = Profile::NeoverseN1;
        cpu.jit.mode = mode;
        cpu.diag = Some(Box::new(Diagnostics::new(Stats::new(Box::new(
            std::io::sink(),
        )))));
        cpu.jit.code_epoch = u64::MAX; // force DSB/ISB `sync_tlb` slow trampoline
        cpu.x[1] = 0x4001_0000; // cold data page 1
        cpu.x[2] = 0x1122_3344_5566_7788;
        cpu.x[5] = 0x0000_0001_0000_0010;
        cpu.x[6] = 0xdead_beef; // mismatch expected for 32-bit CASAL
        cpu.x[7] = 0xCAFE_BABE;
        cpu.x[8] = 0x4000_2000; // target code page
        cpu.x[9] = 0x4001_1000; // cold data page 2 for LDAR `load_miss`
        cpu.x[10] = 100;
        cpu.x[11] = 200;
        cpu.x[16] = 0xd280_004c; // movz x12, #2 (SMC patch)
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4000_2000, &target_page_prog);
        write_words(&board, 0x4001_1000, &[0x1234_5678, 0x9abc_def0]);
        if force_excl {
            // Force LSE fast path to bail to `lse_cas_miss` / `lse_rmw_miss` even on hot TLB.
            board.ram.excl_acquire_holder(0, 1, true);
        }
        cpu.run(&board);
        if force_excl {
            board.ram.excl_release_holder(0, 1, true);
        }
        let fallbacks = cpu.diag.as_ref().unwrap().jit_fallbacks;
        (
            cpu.x[3], cpu.x[4], cpu.x[6], cpu.x[12], cpu.x[13], cpu.x[14], cpu.x[15], cpu.x[17],
            fallbacks,
        )
    };

    let t0 = run(JitMode::Off, false);
    let t1_cold = run(JitMode::T1Sync, false);
    let t1_excl = run(JitMode::T1Sync, true);
    assert_eq!(
        (
            t1_cold.0, t1_cold.1, t1_cold.2, t1_cold.3, t1_cold.4, t1_cold.5, t1_cold.6, t1_cold.7
        ),
        (t0.0, t0.1, t0.2, t0.3, t0.4, t0.5, t0.6, t0.7),
        "T1 slow trampolines must match T0 on cold TLB, sync_tlb, and SMC"
    );
    assert_eq!(
        (
            t1_excl.0, t1_excl.1, t1_excl.2, t1_excl.3, t1_excl.4, t1_excl.5, t1_excl.6, t1_excl.7
        ),
        (t0.0, t0.1, t0.2, t0.3, t0.4, t0.5, t0.6, t0.7),
        "T1 LSE slow trampolines must match T0 when excl_active_vcpus != 0"
    );
    assert_eq!(
        t1_cold.3, 2,
        "SMC via STLR must execute patched target page"
    );
    assert_eq!(
        t1_cold.7, 303,
        "cached GPRs must survive all T1 slow trampolines"
    );
    // Zero `EXIT_FALLBACK`s: `HVC #0` exits via `EXIT_CONTINUE` -> `Unlifted`,
    // and all slow-path trampolines handle cold TLB, sync_tlb, and SMC inline.
    assert_eq!(
        t1_cold.8, 0,
        "cold TLB, sync_tlb, and SMC in T1 must not trigger EXIT_FALLBACK"
    );
    assert_eq!(
        t1_excl.8, 0,
        "LSE slow trampolines with active excl holder must not trigger EXIT_FALLBACK"
    );
}

#[test]
fn wx_arena_pc_relative_trampolines_patch_in_both_halves_and_protect_tramp_page() {
    use crate::cpu::decode::{Insn, decode};

    // 1. Verify T1 blocks compiled against a real `JitCache` emit PC-relative
    //    trampoline relocations and are strictly smaller than indirect-trampoline mode.
    let ram = Arc::new(Ram::new(0x4000_0000, 64 * 1024).unwrap());
    let jit = JitCache::with_capacity(Arc::clone(&ram), 1, 64 * 1024).unwrap();
    let tramp = jit.t1_trampolines();
    assert_eq!(tramp.arena_rx_base, jit.rx_base());
    assert_eq!(tramp.epilogue, jit.rx_base());

    let mut page = [Insn::Undefined; 1024];
    page[0] = decode(0xf940_0020); // ldr x0, [x1]
    page[1] = decode(0xf900_0020); // str x0, [x1]
    page[2] = decode(0xd65f_03c0); // ret
    let mut t1 = t1::T1Compiler::default();
    let (rel_len, rel_count) = {
        let compiled = t1
            .compile_block_meta(&page, 0, 0, tramp, None)
            .expect("T1 must compile load/store/ret");
        (compiled.code.len(), compiled.tramp_relocs.len())
    };
    let mut indirect_tramp = tramp;
    indirect_tramp.arena_rx_base = 0;
    let indirect_len = t1
        .compile_block(&page, 0, 0, indirect_tramp, None)
        .expect("T1 indirect fallback")
        .len();
    assert!(
        rel_count >= 4,
        "expected >=4 PC-relative trampoline relocs (load_miss, store_miss, epilogue, epilogue_ret), got {rel_count}"
    );
    assert!(
        rel_len < indirect_len,
        "PC-relative trampolines ({rel_len} B) must be smaller than indirect ({indirect_len} B)"
    );

    // 2. Verify patching helpers refuse addresses inside the permanent trampoline page `[0..TRAMP_BYTES)`.
    let rx_base = jit.rx_base();
    assert!(!jit.try_patch_direct_jump(rx_base, rx_base + TRAMP_BYTES));
    assert!(!jit.try_patch_direct_jump(rx_base + TRAMP_BYTES, rx_base));
    assert!(!jit.try_patch_u32_slot(rx_base + 4, TRAMP_BYTES as u32));
    assert!(!jit.try_patch_u32_slot(rx_base + TRAMP_BYTES + 4, 0));

    // 3. Verify live execution across a ping-pong arena flip (both halves 0 and 1)
    //    patches PC-relative trampolines to the right offset in both halves.
    let (mut cpu, board) = crate::cpu::tests::machine();
    let small_jit = JitCache::with_capacity(Arc::clone(&board.ram), 1, 64 * 1024).unwrap();
    let pfn = board.ram.pfn(0x4000_0000).unwrap();
    board.ram.mark_code_page(pfn);
    let pe = board.ram.page_epoch(pfn);
    let ic = board.ram.ic_all_epoch();
    let small_tramp = small_jit.t1_trampolines();
    let compiled = t1
        .compile_block_meta(&page, 0, 0, small_tramp, None)
        .unwrap();
    let code_vec = compiled.code.to_vec();
    let relocs_vec = compiled.tramp_relocs.to_vec();
    // Publish repeatedly until the arena flips into half 1 (reclaims >= 1).
    let mut f_half0 = None;
    let mut f_half1 = None;
    for i in 0..400u64 {
        let pa = 0x4000_0000 + (i * 4) % 4096;
        if let Some((f, _)) = small_jit.publish_tier(
            test_meta(pa, 0, pfn, pe, ic),
            &code_vec,
            &relocs_vec,
            1,
            false,
        ) {
            let off = (f as usize) - small_jit.rx_base();
            if off < TRAMP_BYTES + small_jit.inner.half_len {
                f_half0 = Some(f);
            } else {
                f_half1 = Some(f);
                break;
            }
        }
        small_jit.ack_reclaim(0, small_jit.reclaim_epoch());
    }
    assert!(f_half0.is_some(), "must publish into arena half 0");
    assert!(
        f_half1.is_some(),
        "must flip and publish with patched PC-relative trampolines into arena half 1"
    );
    // Execute the block from half 1 via `enter_t1` to verify its patched rel32 jumps work.
    cpu.pc = 0x4000_0000;
    cpu.x[1] = 0x4001_0000;
    cpu.x[30] = 0x4000_0100;
    write_words(&board, 0x4001_0000, &[0xdead_beef, 0x1234_5678]);
    cpu.jit.board_ptr = &board as *const Board as usize;
    cpu.jit.l1.rx_base = small_jit.rx_base() as u64;
    // SAFETY: `enter_t1` and `f_half1` live inside `small_jit`'s RX arena.
    let enter_fn = unsafe { enter_t1_addr_to_fn(small_tramp.enter_t1) };
    cpu.countdown = 100;
    let exit_code = unsafe { enter_fn(&mut cpu, &board, f_half1.unwrap() as usize) };
    assert_eq!(exit_code, EXIT_CONTINUE);
    assert_eq!(cpu.x[0], 0x1234_5678_dead_beef);
    assert_eq!(cpu.pc, 0x4000_0100);
}

#[test]
fn t1_and_t2_cntv_timer_and_fpcr_fpsr_match_t0_and_trap_precisely() {
    use crate::cpu::decode::Insn;
    use crate::cpu::sysreg::{CNTV_CTL_EL0, CNTV_CVAL_EL0, CNTV_TVAL_EL0, FPCR, FPSR};

    let enc_sys = |read: bool, key: u16, rt: u32| -> u32 {
        0xd500_0000 | ((read as u32) << 21) | ((key as u32) << 5) | rt
    };

    // 1. Gating: FPCR/FPSR require FLAG_FP_ENABLED; CNTV_* require EL1 (!FLAG_USER).
    for key in [FPCR, FPSR] {
        for read in [true, false] {
            let insn = Insn::System { read, key, rt: 0 };
            assert!(!t1::is_lifted(insn, 0));
            assert!(!lift::is_lifted(insn, 0));
            assert!(t1::is_lifted(insn, FLAG_FP_ENABLED));
            assert!(lift::is_lifted(insn, FLAG_FP_ENABLED));
            assert!(t1::is_lifted(insn, FLAG_USER | FLAG_FP_ENABLED));
            assert!(lift::is_lifted(insn, FLAG_USER | FLAG_FP_ENABLED));
        }
    }
    for key in [CNTV_TVAL_EL0, CNTV_CTL_EL0, CNTV_CVAL_EL0] {
        for read in [true, false] {
            let insn = Insn::System { read, key, rt: 0 };
            assert!(t1::is_lifted(insn, 0));
            assert!(lift::is_lifted(insn, 0));
            assert!(!t1::is_lifted(insn, FLAG_USER));
            assert!(!lift::is_lifted(insn, FLAG_USER));
        }
    }

    // 2. Functional parity across T0, T1Sync, and T2 Sync:
    //    - MSR/MRS FPCR + FPSR masking, plus mid-block MSR FPCR changing rounding
    //      mode (RZ = 3 << 22) and clearing FPSR.IXC right before guarded FP ops!
    //    - MSR/MRS CNTV_CVAL_EL0, CNTV_TVAL_EL0, CNTV_CTL_EL0 (ISTATUS bit 2).
    let prog = [
        enc_sys(false, FPCR, 1),  // msr fpcr, x1 (0xffff_ffff -> masked)
        enc_sys(true, FPCR, 2),   // mrs x2, fpcr
        enc_sys(false, FPSR, 1),  // msr fpsr, x1 (0xffff_ffff -> masked)
        enc_sys(true, FPSR, 3),   // mrs x3, fpsr
        enc_sys(false, FPCR, 4),  // msr fpcr, x4 (RZ = 3 << 22 -> disables hoisted fpcr_ok!)
        0x1e61_1802,              // fdiv d2, d0, d1 (5.0 / 3.0 under RZ!)
        enc_sys(false, FPCR, 31), // msr fpcr, xzr (back to RN)
        enc_sys(false, FPSR, 31), // msr fpsr, xzr (clears IXC -> refreshes fp_ctx_ixc_var!)
        0x1e61_1803,              // fdiv d3, d0, d1 (5.0 / 3.0 under RN -> must set IXC!)
        enc_sys(true, FPSR, 5),   // mrs x5, fpsr (must have IXC bit 4 set!)
        // Virtual timer: park compare = u64::MAX with CTL masked (2), check ISTATUS=0,
        // then set compare = 0, check ISTATUS=1, then test positive TVAL (ISTATUS=0)
        // and negative 32-bit TVAL with dirty upper 32 bits (ISTATUS=1) + MRS CNTV_TVAL_EL0.
        enc_sys(false, CNTV_CTL_EL0, 6), // msr cntv_ctl_el0, x6 (2 = IMASK, ENABLE=0)
        enc_sys(false, CNTV_CVAL_EL0, 1), // msr cntv_cval_el0, x1 (u64::MAX)
        enc_sys(true, CNTV_CVAL_EL0, 7), // mrs x7, cntv_cval_el0 (u64::MAX)
        enc_sys(true, CNTV_CTL_EL0, 8),  // mrs x8, cntv_ctl_el0 (2 -> ISTATUS=0)
        enc_sys(false, CNTV_CVAL_EL0, 31), // msr cntv_cval_el0, xzr (0)
        enc_sys(true, CNTV_CTL_EL0, 9),  // mrs x9, cntv_ctl_el0 (2 | 4 = 6 -> ISTATUS=1)
        enc_sys(false, CNTV_TVAL_EL0, 10), // msr cntv_tval_el0, x10 (+1e9 ticks)
        enc_sys(true, CNTV_CTL_EL0, 11), // mrs x11, cntv_ctl_el0 (2 -> ISTATUS=0)
        enc_sys(false, CNTV_TVAL_EL0, 12), // msr cntv_tval_el0, x12 (dirty upper 32b, -1000i32)
        enc_sys(true, CNTV_CTL_EL0, 13), // mrs x13, cntv_ctl_el0 (6 -> ISTATUS=1)
        enc_sys(true, CNTV_TVAL_EL0, 14), // mrs x14, cntv_tval_el0 (zero-extended negative i32)
        0xd2b0_8000,                     // PSCI_SYSTEM_OFF
        0xf280_0100,
        0xd400_0002,
    ];
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.sys.cpacr = 3 << 20; // enable FP/SIMD
        cpu.x[1] = u64::MAX;
        cpu.x[4] = 3 << 22; // FPCR.RMode = RZ
        cpu.x[6] = 2; // CNTV_CTL = IMASK
        cpu.x[10] = 1_000_000_000; // +16s ahead so ISTATUS == 0 deterministically
        cpu.x[12] = 0xdead_0000_ffff_fc18; // dirty upper 32 bits + (-1000i32 as u32)
        cpu.v[0] = 5.0f64.to_bits() as u128;
        cpu.v[1] = 3.0f64.to_bits() as u128;
        write_words(&board, 0x4000_0000, &prog);
        cpu.run(&board);
        (
            cpu.x[2],
            cpu.x[3],
            cpu.v[2] as u64,
            cpu.v[3] as u64,
            cpu.x[5],
            cpu.x[7],
            cpu.x[8],
            cpu.x[9],
            cpu.x[11],
            cpu.x[13],
            cpu.x[14],
        )
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    let t2 = run(JitMode::Sync);
    assert_eq!(
        (t1.0, t1.1, t1.2, t1.3, t1.4, t1.5, t1.6, t1.7, t1.8, t1.9),
        (t0.0, t0.1, t0.2, t0.3, t0.4, t0.5, t0.6, t0.7, t0.8, t0.9),
        "T1 CNTV/FPCR/FPSR must match T0 bit-for-bit"
    );
    assert_eq!(
        (t2.0, t2.1, t2.2, t2.3, t2.4, t2.5, t2.6, t2.7, t2.8, t2.9),
        (t0.0, t0.1, t0.2, t0.3, t0.4, t0.5, t0.6, t0.7, t0.8, t0.9),
        "T2 CNTV/FPCR/FPSR + FpCtx coherence must match T0 bit-for-bit"
    );
    assert_eq!(t0.6, 2, "CNTV_CTL with compare=MAX must have ISTATUS=0");
    assert_eq!(t0.7, 6, "CNTV_CTL with compare=0 must have ISTATUS=1");
    assert_eq!(t0.8, 2, "CNTV_CTL after positive TVAL must have ISTATUS=0");
    assert_eq!(
        t0.9, 6,
        "CNTV_CTL after negative 32-bit TVAL with dirty upper 32b must have ISTATUS=1"
    );
    for (label, tval) in [("T0", t0.10), ("T1", t1.10), ("T2", t2.10)] {
        assert_eq!(
            tval >> 32,
            0,
            "{label} MRS CNTV_TVAL_EL0 must zero-extend 32-bit result"
        );
        assert!(
            (tval as u32 as i32) <= -1000,
            "{label} MRS CNTV_TVAL_EL0 ({tval:#x}) must reflect negative signed 32-bit delta"
        );
    }
    assert_ne!(
        t0.2, t0.3,
        "RZ vs RN 5.0/3.0 must differ (proving FPCR change took effect)"
    );
    assert_ne!(
        t0.4 & (1 << 4),
        0,
        "FPSR.IXC must be set after inexact FDIV"
    );

    // 3. Verify `MSR CNTV_CTL_EL0` AND conditional `MSR CNTV_CVAL_EL0` (when
    //    CTL is already ENABLE=1, IMASK=0) deliver PPI 27 immediately!
    let irq_prog_ctl = [
        0xd503_42ff,                       // msr daifclr, #2 (unmask I)
        enc_sys(false, CNTV_CVAL_EL0, 31), // msr cntv_cval_el0, xzr (due immediately)
        enc_sys(false, CNTV_CTL_EL0, 1), // msr cntv_ctl_el0, x1 (1 = ENABLE, unmasked -> EXIT_IRQ_YIELD)
        0x9100_0442,                     // add x2, x2, #1 (must not run before IRQ!)
        0xd2b0_8000,
        0xf280_0100,
        0xd400_0002,
    ];
    let irq_prog_cval = [
        0xd503_42ff,                       // msr daifclr, #2 (unmask I)
        enc_sys(false, CNTV_CVAL_EL0, 31), // msr cntv_cval_el0, xzr (CTL already 1 -> conditional EXIT_IRQ_YIELD!)
        0x9100_0442,                       // add x2, x2, #1 (must not run before IRQ!)
        0xd2b0_8000,
        0xf280_0100,
        0xd400_0002,
    ];
    let irq_handler = [
        0xd280_0c63, // movz x3, #99 (marks IRQ taken)
        0xd2b0_8000, // PSCI_SYSTEM_OFF
        0xf280_0100,
        0xd400_0002,
    ];
    for (name, prog_slice, init_ctl, init_cmp) in [
        ("MSR CNTV_CTL_EL0", &irq_prog_ctl[..], 0u64, u64::MAX),
        ("MSR CNTV_CVAL_EL0", &irq_prog_cval[..], 1u64, u64::MAX),
    ] {
        for mode in [JitMode::T1Sync, JitMode::Sync] {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            cpu.arch.sp_sel = true;
            cpu.daif = 0xf;
            cpu.sys.vbar = 0x4000_2000;
            cpu.sys.cntv.control = init_ctl;
            cpu.sys.cntv.compare = init_cmp;
            cpu.x[1] = 1; // ENABLE=1, IMASK=0
            write_words(&board, 0x4000_0000, prog_slice);
            write_words(&board, 0x4000_2280, &irq_handler);
            board.write(0, 0x0800_0000, 4, 1); // GICD_CTLR
            board.write(0, 0x0800_0100, 4, 1 << 27); // GICD_ISENABLER0 |= PPI 27
            board.write(0, 0x0801_0000, 4, 1); // GICC_CTLR
            board.write(0, 0x0801_0004, 4, 0xff); // GICC_PMR
            cpu.run(&board);
            assert_eq!(cpu.x[3], 99, "{name} must deliver due PPI 27 in {mode:?}");
            assert_eq!(
                cpu.x[2], 0,
                "post-{name} insn must not run before PPI 27 in {mode:?}"
            );
        }
    }
}

#[test]
fn t1_branch_layout_fallthrough_self_loop_exit_and_multiblock_backedge_match_t0() {
    // Exercises all T1 control-flow layout paths in one region:
    // 1. Exact-fit self-loop with fused `subs + b.ne` exiting via `ColdStub::SelfLoopExit`
    //    to an adjacent intra-region block while preserving `NZCV` (read via `mrs nzcv`)!
    // 2. Multi-block backward loop via `cbnz` hitting `emit_cond_branch_layout` `t <= br_idx`
    //    (`jcc_short` inverted loop-exit + `sub ebx; jg rel8` + cold countdown yield across >4096 insns).
    // 3. Forward intra-region `cmp + b.eq` diamond where BOTH taken and fallthrough targets
    //    start with flag-setters (directly exercising `rd_is_zr && taken_kills && fall_kills`).
    // 4. Forward `cbz` over adjacent block + general two-arm `subs + b.ne` where
    //    `fall_idx == next_blk_start` so the first arm must NOT fall through into `taken_lbl`.
    let prog = [
        // 0x00 (idx 0): Exact-fit self-loop (`x0` = 3000 -> crosses countdown yield, exits to idx 2)
        0xf100_0400u32, // 0: subs x0, x0, #1
        0x54ff_ffe1,    // 1: b.ne -4 (idx 0) -> SelfLoopExit with pack_flags = Some(Sub)
        // 0x08 (idx 2): Preserve NZCV from SelfLoopExit (Z must be 1!)
        0xd53b_4202, // 2: mrs x2, nzcv
        // 0x0c (idx 3): Multi-block loop (`x1` = 1200 -> >4096 insns -> cold backedge yield!)
        0x9100_0463, // 3: add x3, x3, #1 (header = idx 3)
        0x3600_0041, // 4: tbz w1, #0, +8 (idx 6 -> skip odd add, falls through to idx 5!)
        0x9100_0884, // 5: add x4, x4, #2 (falls through into idx 6!)
        0xd100_0421, // 6: sub x1, x1, #1 (idx 6)
        0xb5ff_ff81, // 7: cbnz x1, -16 (idx 3 -> `emit_cond_branch_layout` t <= br_idx!)
        // 0x20 (idx 8): Forward `cmp + b.eq` diamond where BOTH arms start with `adds`
        //               (exercises `rd_is_zr && taken_kills && fall_kills`!)
        0xf100_00bf, // 8: cmp x5, #0
        0x5400_0060, // 9: b.eq +12 (idx 12)
        0xb100_0ce6, // 10: adds x6, x6, #3 (fallthrough kills NZCV!)
        0x1400_0002, // 11: b +8 (idx 13)
        0xb100_14e6, // 12: adds x6, x6, #5 (taken kills NZCV!)
        // 0x34 (idx 13): Forward `cbz` over idx 14 into idx 15 (shared `sub ebx` + fall-through)
        0xb400_0045, // 13: cbz x5, +8 (idx 15)
        0x9100_1ce6, // 14: add x6, x6, #7 (skipped when x5 == 0)
        // 0x3c (idx 15): Non-self-loop `subs + b.ne` general two-arm path (`fall == next_blk_start`)
        0xf100_04e7, // 15: subs x7, x7, #1
        0x5400_0061, // 16: b.ne +12 (idx 19)
        // 0x44 (idx 17): fall-through arm when x7 reaches 0
        0x9100_2d08, // 17: add x8, x8, #11
        0x1400_0002, // 18: b +8 (idx 20)
        // 0x4c (idx 19): taken arm when x7 != 0
        0x9100_4d08, // 19: add x8, x8, #19
        // 0x50 (idx 20): PSCI_SYSTEM_OFF
        0xd2b0_8000, // 20: movz x0, #0x8400, lsl #16
        0xf280_0100, // 21: movk x0, #0x0008
        0xd400_0002, // 22: hvc #0
    ];
    for (init_x5, init_x7) in [(0u64, 1u64), (1u64, 3u64)] {
        let run = |mode: JitMode| {
            let (mut cpu, board) = crate::cpu::tests::machine();
            cpu.jit.mode = mode;
            cpu.x[0] = 3000;
            cpu.x[1] = 1200;
            cpu.x[5] = init_x5;
            cpu.x[7] = init_x7;
            write_words(&board, 0x4000_0000, &prog);
            cpu.run(&board);
            (
                cpu.x[0], cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[4], cpu.x[6], cpu.x[7], cpu.x[8],
            )
        };
        let t0 = run(JitMode::Off);
        let t1 = run(JitMode::T1Sync);
        let t2 = run(JitMode::Sync);
        assert_eq!(
            t1, t0,
            "T1 branch layout must match T0 for x5={init_x5}, x7={init_x7}"
        );
        assert_eq!(
            t2, t0,
            "T2 branch layout must match T0 for x5={init_x5}, x7={init_x7}"
        );
        assert_eq!(
            t0.2 & (1 << 30),
            1 << 30,
            "SelfLoopExit must preserve Z=1 in NZCV"
        );
        assert_eq!(t0.3, 1200);
        assert_eq!(t0.4, 1200);
    }
}

#[test]
fn t1_direct_cache_bitfield_logic_imm_reg_lea_memrun_and_cold_sign_ext_match_t0() {
    // Exercises all T1 direct-in-cache idioms + BOTH cold `MemRunMiss` (iter 1)
    // and warm direct-cache `T1MemRun` fast paths (iter 2) + cold TLB-miss
    // sign-extended loads (`LDRSB`/`LDRSH`/`LDRSW` into `Sign64` and `Sign32`).
    let prog = [
        // 1. Direct-in-cache `Bitfield` (`UXTB`, `UXTH`, `SXTB`, `SXTH`, `SXTW`,
        //    `LSL`/`LSR`/`ASR` with `rd == rn` & `rd != rn`, 32-bit `ASR #0`, `rd == 31`)
        0x5300_1c02u32, // uxtb w2, w0
        0x5300_3c03,    // uxth w3, w0
        0x9340_1c04,    // sxtb x4, w0
        0x1300_1c05,    // sxtb w5, w0
        0x9340_3c06,    // sxth x6, w0
        0x1300_3c07,    // sxth w7, w0
        0x9340_7c08,    // sxtw x8, w0
        0xd37d_f042,    // lsl x2, x2, #3 (rd == rn)
        0xd342_fc42,    // lsr x2, x2, #2 (rd == rn)
        0x9343_fc84,    // asr x4, x4, #3 (rd == rn)
        0x1304_7ca5,    // asr w5, w5, #4 (32-bit rd == rn)
        0x1300_7ca5,    // asr w5, w5, #0 (32-bit immr == 0 rd == rn)
        0xd37c_ec4a,    // lsl x10, x2, #4 (rd != rn)
        0xd341_fc5f,    // lsr xzr, x2, #1 (rd == 31 no-op)
        // 2. Direct-in-cache `LogicImm` (`AND`, `ORR`, `EOR`, `ANDS` rd == rn, `TST`)
        0x9240_1c63, // and x3, x3, #0xff (rd == rn)
        0xb240_0463, // orr x3, x3, #3 (rd == rn)
        0xd240_0063, // eor x3, x3, #1 (rd == rn)
        0xf240_1c63, // ands x3, x3, #0xff (flags && rd == rn)
        0xf240_0c7f, // tst x3, #0xf (sets NZCV)
        0xd53b_4209, // mrs x9, nzcv
        // 3. 2-iteration loop over `0x4001_0000`: iter 1 hits `MemRunMiss` (cold TLB),
        //    iter 2 hits the direct-cache `T1MemRun` fast paths (`STP`, `LDP`, scalar `STR`/`LDR`,
        //    `XZR` store)!
        0xd280_0054, // movz x20, #2 (loop counter)
        // loop_hdr (idx 21):
        0xa900_0c22, // stp x2, x3, [x1]
        0xa901_1424, // stp x4, x5, [x1, #16]
        0xa902_7c3f, // stp xzr, xzr, [x1, #32] (rt == 31, rt2 == 31)
        0xf900_1826, // str x6, [x1, #48] (scalar Store run)
        0xf900_1c27, // str x7, [x1, #56]
        0xa940_2c2a, // ldp x10, x11, [x1]
        0xa941_342c, // ldp x12, x13, [x1, #16]
        0xf940_1835, // ldr x21, [x1, #48] (scalar Load run)
        0xf940_1c36, // ldr x22, [x1, #56]
        0xf100_0694, // subs x20, x20, #1
        0x54ff_fec1, // b.ne -40 (idx 21)
        // 4. `Address::Register` `LEA SIB`: `LSL #3`, `LSL #0`, and `rm == 31` (`XZR`)
        0xf86e_782f, // ldr x15, [x1, x14, lsl #3] (idx 2 -> +16 = x4!)
        0xf82e_7826, // str x6, [x1, x14, lsl #3]
        0xf86e_7830, // ldr x16, [x1, x14, lsl #3] (reads back x6!)
        0xf877_6838, // ldr x24, [x1, x23, lsl #0] (S=0 -> lsl #0, +8 = x3!)
        0xf87f_6839, // ldr x25, [x1, xzr, lsl #0] (rm == 31 -> +0 = x2!)
        // 5. Cold TLB-miss sign-extended loads (`Sign64` + `Sign32` across byte/half/word)
        0x3980_0231, // ldrsb x17, [x17] (Sign64 byte)
        0x79c0_0252, // ldrsh w18, [x18] (Sign32 halfword)
        0xb980_0273, // ldrsw x19, [x19] (Sign64 word)
        0x39c0_035a, // ldrsb w26, [x26] (Sign32 byte)
        0x7980_037b, // ldrsh x27, [x27] (Sign64 halfword)
        // PSCI_SYSTEM_OFF
        0xd2b0_8000,
        0xf280_0100,
        0xd400_0002,
    ];
    let run = |mode: JitMode| {
        let (mut cpu, board) = crate::cpu::tests::machine();
        cpu.jit.mode = mode;
        cpu.x[0] = 0xdead_beef_8080_fe85;
        cpu.x[1] = 0x4001_0000;
        cpu.x[14] = 2; // byte offset 16 via lsl #3
        cpu.x[17] = 0x4002_0000;
        cpu.x[18] = 0x4003_0000;
        cpu.x[19] = 0x4004_0000;
        cpu.x[23] = 8; // byte offset 8 via lsl #0
        cpu.x[26] = 0x4005_0000;
        cpu.x[27] = 0x4006_0000;
        write_words(&board, 0x4000_0000, &prog);
        write_words(&board, 0x4002_0000, &[0x0000_0085]);
        write_words(&board, 0x4003_0000, &[0x0000_8005]);
        write_words(&board, 0x4004_0000, &[0x8000_0005]);
        write_words(&board, 0x4005_0000, &[0x0000_00fe]);
        write_words(&board, 0x4006_0000, &[0x0000_fff0]);
        cpu.run(&board);
        [
            cpu.x[2], cpu.x[3], cpu.x[4], cpu.x[5], cpu.x[6], cpu.x[7], cpu.x[8], cpu.x[9],
            cpu.x[10], cpu.x[11], cpu.x[12], cpu.x[13], cpu.x[15], cpu.x[16], cpu.x[17], cpu.x[18],
            cpu.x[19], cpu.x[21], cpu.x[22], cpu.x[24], cpu.x[25], cpu.x[26], cpu.x[27],
        ]
    };
    let t0 = run(JitMode::Off);
    let t1 = run(JitMode::T1Sync);
    let t2 = run(JitMode::Sync);
    assert_eq!(
        t1, t0,
        "T1 direct-cache idioms and cold sign-ext must match T0"
    );
    assert_eq!(t2, t0, "T2 must match T0");
    assert_eq!(t0[14], (-123i8) as i64 as u64);
    assert_eq!(t0[15], ((-32763i16) as i32 as u32) as u64);
    assert_eq!(t0[16], (0x8000_0005u32 as i32) as i64 as u64);
    assert_eq!(t0[21], ((-2i8) as i32 as u32) as u64);
    assert_eq!(t0[22], (-16i16) as i64 as u64);
}
