//! Multi-vCPU SMP PSCI bring-up, atomic contention, and `A64BOX_STATS` tests.

use super::common::{Asm, TempDir, a64box_env};
use std::time::Duration;

/// Builds a 4-vCPU SMP bare-metal image:
/// - vCPU 0 brings up vCPUs 1..=3 via `PSCI_CPU_ON` (0xc400_0003).
/// - All 4 vCPUs each perform `iters` atomic increments on `[0x4010_0000]`
///   using either LSE `LDADDAL` (`use_lse = true`) or LL/SC `LDAXR`/`STLXR`.
/// - Secondary vCPUs increment `[0x4010_0008]` (done barrier) and call `PSCI_CPU_OFF`.
/// - vCPU 0 spins until `[0x4010_0008] == 3`, prints the final counter in hex, and powers off.
fn build_smp_atomic_image(use_lse: bool, iters: u16) -> Vec<u8> {
    let mut a = Asm::new();
    // Entry point for vCPU 0 (0x4000_0040):
    // Zero shared memory at 0x4010_0000 (counter) and 0x4010_0008 (done count).
    a.mov_imm64(10, 0x4010_0000);
    a.str_x(31, 10, 0);
    a.str_x(31, 10, 8);
    a.dmb_sy();

    // Bring up vCPUs 1, 2, 3 targeting `worker_entry` (patched below).
    let mut patch_entries = Vec::new();
    for cpu_id in 1u16..=3 {
        a.movz(0, 0xc400, 1);
        a.movk(0, 0x0003, 0); // PSCI_CPU_ON (SMC64/HVC64)
        a.movz(1, cpu_id, 0); // target_cpu
        let patch_at = a.pos();
        a.emit(0); // movz x2, #entry_lo (patched)
        a.emit(0); // movk x2, #0x4000, lsl #16
        patch_entries.push(patch_at);
        a.movz(3, cpu_id, 0); // context_id = cpu_id
        a.hvc0();
    }

    // Jump into shared increment loop with x0 = 0 (vCPU 0 marker).
    a.movz(0, 0, 0);

    // Worker entry point (both vCPU 0 falls through and vCPUs 1..3 start here with x0 = cpu_id).
    let worker_entry_pa = 0x4000_0000u64 + (a.pos() as u64) * 4;
    for patch_at in patch_entries {
        let lo = (worker_entry_pa & 0xffff) as u16;
        let hi = ((worker_entry_pa >> 16) & 0xffff) as u16;
        a.patch(patch_at, 0xd280_0002 | ((lo as u32) << 5));
        a.patch(patch_at + 1, 0xf2a0_0002 | ((hi as u32) << 5));
    }

    a.mov_imm64(10, 0x4010_0000);
    a.movz(1, 1, 0);
    a.movz(5, iters, 0);
    let lp = a.pos();
    if use_lse {
        // ldaddal x1, x2, [x10] -> 0xf8e1_0142
        a.emit(0xf8e1_0142);
    } else {
        let retry = a.pos();
        // ldaxr x2, [x10] -> 0xc85f_fd42
        a.emit(0xc85f_fd42);
        a.add_imm(2, 2, 1);
        // stlxr w3, x2, [x10] -> 0xc803_fd42
        a.emit(0xc803_fd42);
        let back = (retry as i32) - (a.pos() as i32);
        a.cbnz_rel(3, back);
    }
    a.subs_imm(5, 5, 1);
    let lp_back = (lp as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, lp_back); // b.ne lp

    // If x0 != 0 (secondary vCPU), increment done counter at [x10 + 8] and PSCI_CPU_OFF.
    let branch_vcpu0 = a.pos();
    a.emit(0); // cbz x0, vcpu0_wait
    a.add_imm(11, 10, 8);
    let done_retry = a.pos();
    a.emit(0xc85f_fd62); // ldaxr x2, [x11]
    a.add_imm(2, 2, 1);
    a.emit(0xc803_fd62); // stlxr w3, x2, [x11]
    let dback = (done_retry as i32) - (a.pos() as i32);
    a.cbnz_rel(3, dback);
    a.psci_cpu_off();

    // vCPU 0 wait for 3 secondary vCPUs.
    let vcpu0_pos = a.pos();
    let rel = (vcpu0_pos as i32) - (branch_vcpu0 as i32);
    a.patch(branch_vcpu0, 0xb400_0000 | (((rel as u32) & 0x7ffff) << 5)); // cbz x0
    a.emit(0x9100_214b); // add x11, x10, #8
    let poll_lp = a.pos();
    a.emit(0xc8df_fd62); // ldar x2, [x11]
    a.cmp_imm(2, 3);
    let wback = (poll_lp as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, wback); // b.ne poll_lp

    a.ldr_x(6, 10, 0);
    a.print_hex64(6);
    a.psci_power_off();
    a.build()
}

#[test]
fn smp_4vcpu_llsc_and_lse_counters_and_stats_exact_across_tiers() {
    let dir = TempDir::new("smp-atomics");
    let iters = 2000u16;
    let expected = format!("{:016x}\n", 4 * iters as u64);

    let img_llsc = dir.write("llsc.img", &build_smp_atomic_image(false, iters));
    let img_lse = dir.write("lse.img", &build_smp_atomic_image(true, iters));

    // Test cortex-a57 (LL/SC) across nojit, t1-sync, jit-sync, small-cache.
    for mode in ["nojit", "t1-sync", "jit-sync", "jit-sync,small-cache"] {
        let out = a64box_env(
            &[
                "-m",
                "128",
                "-smp",
                "4",
                "-cpu",
                "cortex-a57",
                "-kernel",
                img_llsc.to_str().unwrap(),
            ],
            &[("A64BOX_DEBUG", mode)],
            Duration::from_secs(30),
        );
        assert!(out.status.success(), "LL/SC mode {mode} failed: {out:?}");
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            expected,
            "LL/SC counter mismatch in {mode}"
        );
    }

    // Test neoverse-n1 (LSE) in default async mode with A64BOX_STATS enabled.
    let stats_path = dir.path().join("smp.stats");
    let out = a64box_env(
        &[
            "-m",
            "128",
            "-smp",
            "4",
            "-cpu",
            "neoverse-n1",
            "-kernel",
            img_lse.to_str().unwrap(),
        ],
        &[("A64BOX_STATS", stats_path.to_str().unwrap())],
        Duration::from_secs(30),
    );
    assert!(out.status.success(), "LSE async failed: {out:?}");
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
    assert!(stats_path.exists(), "A64BOX_STATS file was not created");
}

/// Builds a 2-vCPU LL/SC ABA litmus test:
/// - Shared target `[0x4010_0000]` starts at `0xAAAA`.
/// - vCPU 0 brings up vCPU 1, runs `LDAXR x6, [target]` (sees `0xAAAA`),
///   sets `[0x4010_0100] = 1` (go), spins until `[0x4010_0108] == 1` (done).
/// - vCPU 1 spins for `go == 1`, atomically transitions `[target]`:
///   `0xAAAA -> 0xBBBB -> 0xAAAA` via LL/SC (`use_lse = false`) or LSE `SWPAL`
///   (`use_lse = true`), sets `done = 1`, calls `PSCI_CPU_OFF`.
/// - vCPU 0 then runs `STLXR w7, x8, [target]` (writing `0xCCCC`) and prints
///   `w7` (must be `1` = failed, NEVER `0` = ABA corruption!) and final `[target]`
///   (must remain `0xAAAA`).
fn build_llsc_aba_image(use_lse: bool) -> Vec<u8> {
    let mut a = Asm::new();
    // Base 0x4010_0000: +0x000 target, +0x100 go, +0x108 done.
    a.mov_imm64(10, 0x4010_0000);
    a.movz(1, 0xAAAA, 0);
    a.str_x(1, 10, 0);
    a.str_x(31, 10, 0x100);
    a.str_x(31, 10, 0x108);
    a.dmb_sy();

    // Bring up vCPU 1 at vcpu1_entry (patched below).
    a.movz(0, 0xc400, 1);
    a.movk(0, 0x0003, 0);
    a.movz(1, 1, 0);
    let patch_entry = a.pos();
    a.emit(0);
    a.emit(0);
    a.movz(3, 1, 0);
    a.hvc0();

    // vCPU 0: acquire exclusive reservation on [0x4010_0000] (reads 0xAAAA).
    a.emit(0xc85f_fd46); // ldaxr x6, [x10]
    // Signal vCPU 1 to perform A -> B -> A while we hold the reservation.
    a.add_imm(11, 10, 0x100);
    a.movz(1, 1, 0);
    a.emit(0xc89f_fd61); // stlr x1, [x11]
    // Wait until vCPU 1 signals done ([0x4010_0108] == 1).
    a.add_imm(12, 10, 0x108);
    let wait_done = a.pos();
    a.emit(0xc8df_fd82); // ldar x2, [x12]
    a.cmp_imm(2, 1);
    let back = (wait_done as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, back);

    // Attempt STLXR w7, x8, [x10] with 0xCCCC; MUST fail (w7 == 1) due to intervening A->B->A!
    a.movz(8, 0xCCCC, 0);
    a.emit(0xc807_fd48); // stlxr w7, x8, [x10]
    a.ldr_x(9, 10, 0);
    a.print_hex64(7);
    a.print_hex64(9);
    a.psci_power_off();

    // vCPU 1 entry point:
    let vcpu1_pa = 0x4000_0000u64 + (a.pos() as u64) * 4;
    a.patch(
        patch_entry,
        0xd280_0002 | (((vcpu1_pa & 0xffff) as u32) << 5),
    );
    a.patch(
        patch_entry + 1,
        0xf2a0_0002 | ((((vcpu1_pa >> 16) & 0xffff) as u32) << 5),
    );
    a.mov_imm64(10, 0x4010_0000);
    a.add_imm(11, 10, 0x100);
    let wait_go = a.pos();
    a.emit(0xc8df_fd62); // ldar x2, [x11]
    a.cmp_imm(2, 1);
    let gback = (wait_go as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, gback);

    if use_lse {
        // Transition A -> B -> A via LSE SWPAL while vCPU 0 holds LDAXR.
        a.movz(4, 0xBBBB, 0);
        a.emit(0xf8e4_8142); // swpal x4, x2, [x10]
        a.movz(4, 0xAAAA, 0);
        a.emit(0xf8e4_8142); // swpal x4, x2, [x10]
    } else {
        // Transition A (0xAAAA) -> B (0xBBBB) via LL/SC
        a.movz(4, 0xBBBB, 0);
        let ab = a.pos();
        a.emit(0xc85f_fd42); // ldaxr x2, [x10]
        a.emit(0xc803_fd44); // stlxr w3, x4, [x10]
        let ab_back = (ab as i32) - (a.pos() as i32);
        a.cbnz_rel(3, ab_back);

        // Transition B (0xBBBB) -> A (0xAAAA) via LL/SC
        a.movz(4, 0xAAAA, 0);
        let ba = a.pos();
        a.emit(0xc85f_fd42); // ldaxr x2, [x10]
        a.emit(0xc803_fd44); // stlxr w3, x4, [x10]
        let ba_back = (ba as i32) - (a.pos() as i32);
        a.cbnz_rel(3, ba_back);
    }

    // Signal done ([0x4010_0108] = 1) and power off vCPU 1.
    a.add_imm(12, 10, 0x108);
    a.movz(1, 1, 0);
    a.emit(0xc89f_fd81); // stlr x1, [x12]
    a.psci_cpu_off();

    a.build()
}

#[test]
fn smp_llsc_rejects_aba_intervening_writes_across_tiers() {
    let dir = TempDir::new("smp-llsc-aba");
    let img_llsc = dir.write("aba-llsc.img", &build_llsc_aba_image(false));
    let img_lse = dir.write("aba-lse.img", &build_llsc_aba_image(true));
    let expected = "0000000000000001\n000000000000aaaa\n";
    for (cpu, img, label) in [
        ("cortex-a57", &img_llsc, "LL/SC"),
        ("neoverse-n1", &img_lse, "LSE+LL/SC"),
    ] {
        for mode in ["nojit", "t1-sync", "jit-sync", "jit-sync,small-cache"] {
            let out = a64box_env(
                &[
                    "-m",
                    "128",
                    "-smp",
                    "2",
                    "-cpu",
                    cpu,
                    "-kernel",
                    img.to_str().unwrap(),
                ],
                &[("A64BOX_DEBUG", mode)],
                Duration::from_secs(30),
            );
            assert!(
                out.status.success(),
                "{label} ABA mode {mode} failed: {out:?}"
            );
            assert_eq!(
                String::from_utf8(out.stdout).unwrap(),
                expected,
                "{label} ABA violation in {mode}: STXR succeeded despite intervening A->B->A write!"
            );
        }
    }
}

/// Builds a 2-vCPU LL/SC slot-switch + inline JIT LSE ABA litmus test:
/// - vCPU 0 acquires an `LDAXR` on slot A (`[0x4010_0000]`), then immediately
///   switches to slot B (`[0x4010_0040]`) via `excl_switch_holder` (which must
///   keep vCPU 0's bit set in `excl_active_vcpus` without toggling it).
/// - vCPU 1 performs an intervening LSE `SWPAL` A -> B -> A on slot B across
///   `rounds` iterations (warming TLB and inline T1/T2 JIT LSE paths).
/// - vCPU 0's `STLXR` on slot B must fail on every single round and slot B must
///   retain `0xAAAA`. Prints `0` if every round rejected ABA, else the count of
///   ABA violations.
fn build_slot_switch_lse_aba_image(rounds: u16) -> Vec<u8> {
    let mut a = Asm::new();
    // Base 0x4010_0000:
    //   +0x000: slot A (warm-up ERG)
    //   +0x040: slot B (ABA target ERG, distinct ExclSlot)
    //   +0x100: round_go (1..=rounds; 0xffff = exit)
    //   +0x108: round_done (1..=rounds)
    a.mov_imm64(10, 0x4010_0000);
    a.movz(1, 0xAAAA, 0);
    a.str_x(1, 10, 0);
    a.str_x(1, 10, 0x40);
    a.str_x(31, 10, 0x100);
    a.str_x(31, 10, 0x108);
    a.dmb_sy();

    // Bring up vCPU 1 at vcpu1_entry (patched below).
    a.movz(0, 0xc400, 1);
    a.movk(0, 0x0003, 0);
    a.movz(1, 1, 0);
    let patch_entry = a.pos();
    a.emit(0);
    a.emit(0);
    a.movz(3, 1, 0);
    a.hvc0();

    a.add_imm(13, 10, 0x40); // slot B
    a.add_imm(11, 10, 0x100); // round_go
    a.add_imm(12, 10, 0x108); // round_done
    a.movz(5, 1, 0); // round = 1
    a.movz(14, rounds, 0);
    a.movz(15, 0, 0); // violation count

    let round_lp = a.pos();
    // Acquire slot A, then immediately switch to slot B (triggers `excl_switch_holder`).
    a.emit(0xc85f_fd46); // ldaxr x6, [x10] (slot A)
    a.emit(0xc85f_fda6); // ldaxr x6, [x13] (slot B)
    // Signal vCPU 1 to run LSE SWPAL A -> B -> A on slot B for this round.
    a.emit(0xc89f_fd65); // stlr x5, [x11]
    // Wait until vCPU 1 completes this round.
    let wait_done = a.pos();
    a.emit(0xc8df_fd82); // ldar x2, [x12]
    a.emit(0xeb05_005f); // cmp x2, x5
    let wback = (wait_done as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, wback);

    // Attempt STLXR on slot B with 0xCCCC; MUST fail (w7 == 1)!
    a.movz(8, 0xCCCC, 0);
    a.emit(0xc807_fda8); // stlxr w7, x8, [x13]
    // If w7 == 0 (unexpected success!), record ABA violation and restore 0xAAAA.
    let no_viol = a.pos();
    a.emit(0); // cbnz w7, no_viol (patched)
    a.add_imm(15, 15, 1);
    a.movz(1, 0xAAAA, 0);
    a.str_x(1, 13, 0);
    let after_viol = a.pos();
    let vrel = (after_viol as i32) - (no_viol as i32);
    a.patch(no_viol, 0x3500_0007 | (((vrel as u32) & 0x7ffff) << 5));

    a.add_imm(5, 5, 1);
    a.emit(0xeb0e_00bf); // cmp x5, x14
    let rback = (round_lp as i32) - (a.pos() as i32);
    a.b_cond_rel(0x9, rback); // b.ls round_lp

    // Tell vCPU 1 to exit.
    a.movz(1, 0xffff, 0);
    a.emit(0xc89f_fd61); // stlr x1, [x11]
    a.ldr_x(9, 13, 0);
    a.print_hex64(15);
    a.print_hex64(9);
    a.psci_power_off();

    // vCPU 1 entry point:
    let vcpu1_pa = 0x4000_0000u64 + (a.pos() as u64) * 4;
    a.patch(
        patch_entry,
        0xd280_0002 | (((vcpu1_pa & 0xffff) as u32) << 5),
    );
    a.patch(
        patch_entry + 1,
        0xf2a0_0002 | ((((vcpu1_pa >> 16) & 0xffff) as u32) << 5),
    );
    a.mov_imm64(10, 0x4010_0000);
    a.add_imm(13, 10, 0x40); // slot B
    a.add_imm(11, 10, 0x100); // round_go
    a.add_imm(12, 10, 0x108); // round_done
    a.movz(5, 1, 0); // expected round

    let v1_lp = a.pos();
    let wait_go = a.pos();
    a.emit(0xc8df_fd62); // ldar x2, [x11]
    a.cmp_imm(2, 0xfff); // check exit marker (>= 0xfff)
    let exit_branch = a.pos();
    a.emit(0); // b.hi v1_exit (patched)
    a.emit(0xeb05_005f); // cmp x2, x5
    let gback = (wait_go as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, gback); // b.ne wait_go

    // Intervening inline JIT LSE SWPAL A -> B -> A on slot B.
    a.movz(4, 0xBBBB, 0);
    a.emit(0xf8e4_81a2); // swpal x4, x2, [x13]
    a.movz(4, 0xAAAA, 0);
    a.emit(0xf8e4_81a2); // swpal x4, x2, [x13]

    a.emit(0xc89f_fd85); // stlr x5, [x12]
    a.add_imm(5, 5, 1);
    let v1_back = (v1_lp as i32) - (a.pos() as i32);
    a.b_rel(v1_back);

    let v1_exit = a.pos();
    let erel = (v1_exit as i32) - (exit_branch as i32);
    a.patch(exit_branch, 0x5400_0008 | (((erel as u32) & 0x7ffff) << 5)); // b.hi
    a.psci_cpu_off();

    a.build()
}

#[test]
fn smp_llsc_slot_switch_preserves_lse_aba_dekker_across_tiers() {
    let dir = TempDir::new("smp-slot-switch-aba");
    let img = dir.write("switch-aba.img", &build_slot_switch_lse_aba_image(64));
    let expected = "0000000000000000\n000000000000aaaa\n";
    for mode in ["nojit", "t1-sync", "jit-sync", "jit-sync,small-cache"] {
        let out = a64box_env(
            &[
                "-m",
                "128",
                "-smp",
                "2",
                "-cpu",
                "neoverse-n1",
                "-kernel",
                img.to_str().unwrap(),
            ],
            &[("A64BOX_DEBUG", mode)],
            Duration::from_secs(30),
        );
        assert!(
            out.status.success(),
            "slot-switch LSE ABA mode {mode} failed: {out:?}"
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            expected,
            "slot-switch LSE ABA violation in {mode}"
        );
    }
}
