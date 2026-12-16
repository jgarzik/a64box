//! Cross-tier bare-metal IEEE-754 floating-point & AdvSIMD determinism tests.
//!
//! Executes a loop-heavy scalar FP + NEON + FPCR rounding/FTZ + NaN/subnormal
//! workload across T0 (`nojit`), T1 (`t1-sync`), T2 (`jit-sync`), and
//! `jit-sync,small-cache` and asserts bit-for-bit identical output & FPSR.

use super::common::{Asm, TempDir, a64box_env};
use std::time::Duration;

fn build_fp_simd_probe() -> Vec<u8> {
    let mut a = Asm::new();
    a.enable_fp();

    // Helper closures for scalar/vector FP instructions.
    let fmov_d_x = |a: &mut Asm, rd: u32, rn: u32| {
        a.emit(0x9e67_0000 | ((rn & 31) << 5) | (rd & 31));
    };
    let fmov_x_d = |a: &mut Asm, rd: u32, rn: u32| {
        a.emit(0x9e66_0000 | ((rn & 31) << 5) | (rd & 31));
    };
    let msr_fpcr = |a: &mut Asm, rt: u32| a.emit(0xd51b_4400 | (rt & 31));
    let msr_fpsr = |a: &mut Asm, rt: u32| a.emit(0xd51b_4420 | (rt & 31));
    let mrs_fpsr = |a: &mut Asm, rt: u32| a.emit(0xd53b_4420 | (rt & 31));

    // 1. Hot FMA + FSQRT + FDIV scalar loop (128 iterations) to trigger JIT compilation
    //    and exercise guarded native SSE/FMA fast path vs exact rounding.
    a.mov_imm64(0, 1.000_000_1_f64.to_bits());
    a.mov_imm64(1, 0.333_333_333_333_333_3_f64.to_bits());
    a.mov_imm64(2, std::f64::consts::SQRT_2.to_bits());
    fmov_d_x(&mut a, 0, 0); // d0
    fmov_d_x(&mut a, 1, 1); // d1
    fmov_d_x(&mut a, 2, 2); // d2
    msr_fpcr(&mut a, 31);
    msr_fpsr(&mut a, 31);

    a.movz(5, 128, 0);
    let lp = a.pos();
    // fmadd d0, d0, d1, d2 (0x1f40_0000 | rm<<16 | ra<<10 | rn<<5 | rd)
    a.emit(0x1f41_0800); // fmadd d0, d0, d1, d2
    // fsqrt d0, d0 (0x1e61_c000)
    a.emit(0x1e61_c000);
    // fdiv d3, d2, d0 (0x1e60_1843)
    a.emit(0x1e60_1843);
    // fadd d0, d0, d3 (0x1e63_2800)
    a.emit(0x1e63_2800);
    a.subs_imm(5, 5, 1);
    let back = (lp as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, back); // b.ne

    fmov_x_d(&mut a, 0, 0);
    mrs_fpsr(&mut a, 1);
    a.print_hex64(0);
    a.print_hex64(1);

    // 2. Test all 4 FPCR rounding modes (RN=0, RP=1<<22, RM=2<<22, RZ=3<<22) on 1.0 / 3.0
    //    and (-1.0) / 3.0, verifying non-zero FPCR fallback matches T0 bit-for-bit.
    for rm in 0u64..4 {
        a.mov_imm64(6, rm << 22);
        msr_fpcr(&mut a, 6);
        msr_fpsr(&mut a, 31);
        a.mov_imm64(0, (-1.0_f64).to_bits());
        a.mov_imm64(1, 3.0_f64.to_bits());
        fmov_d_x(&mut a, 0, 0);
        fmov_d_x(&mut a, 1, 1);
        a.emit(0x1e61_1800); // fdiv d0, d0, d1
        fmov_x_d(&mut a, 0, 0);
        mrs_fpsr(&mut a, 1);
        a.print_hex64(0);
        a.print_hex64(1);
    }

    // 3. Before-rounding underflow + Flush-To-Zero (FPCR.FZ = bit 24) + Default NaN (FPCR.DN = bit 25).
    // Smallest normal f64 * 0.5 -> exact subnormal with UFC when FZ=0; flushed to 0 with IDC/UFC when FZ=1.
    for fpcr in [0u64, 1u64 << 24, 1u64 << 25] {
        a.mov_imm64(6, fpcr);
        msr_fpcr(&mut a, 6);
        msr_fpsr(&mut a, 31);
        a.mov_imm64(0, 0x0010_0000_0000_0001u64); // tiny normal
        a.mov_imm64(1, 0.5_f64.to_bits());
        fmov_d_x(&mut a, 0, 0);
        fmov_d_x(&mut a, 1, 1);
        a.emit(0x1e61_0800); // fmul d0, d0, d1
        fmov_x_d(&mut a, 0, 0);
        mrs_fpsr(&mut a, 1);
        a.print_hex64(0);
        a.print_hex64(1);

        // NaN payload propagation vs Default NaN (DN=1).
        msr_fpsr(&mut a, 31);
        a.mov_imm64(0, 0x7ff8_0000_0000_1234u64); // quiet NaN with payload
        a.mov_imm64(1, 1.0_f64.to_bits());
        fmov_d_x(&mut a, 0, 0);
        fmov_d_x(&mut a, 1, 1);
        a.emit(0x1e61_2800); // fadd d0, d0, d1
        fmov_x_d(&mut a, 0, 0);
        mrs_fpsr(&mut a, 1);
        a.print_hex64(0);
        a.print_hex64(1);
    }

    // 4. AdvSIMD vector loop (FADD.2D + FMLA.2D + ADD.4S) across 64 iterations.
    msr_fpcr(&mut a, 31);
    msr_fpsr(&mut a, 31);
    a.mov_imm64(0, 0x3ff1_9999_9999_999au64); // 1.1
    a.mov_imm64(1, 0x3fef_5c28_f5c2_8f5cu64); // 0.98
    a.emit(0x4e08_0c00); // dup v0.2d, x0
    a.emit(0x4e08_0c21); // dup v1.2d, x1
    a.emit(0x4e08_0c02); // dup v2.2d, x0
    a.movz(5, 64, 0);
    let vlp = a.pos();
    // fmla v2.2d, v0.2d, v1.2d (0x4e61_cc02)
    a.emit(0x4e61_cc02);
    // fadd v0.2d, v0.2d, v1.2d (0x4e61_d400)
    a.emit(0x4e61_d400);
    a.subs_imm(5, 5, 1);
    let vback = (vlp as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, vback);
    // umov x0, v2.d[0] (0x4e08_3c40), umov x1, v2.d[1] (0x4e18_3c41)
    a.emit(0x4e08_3c40);
    a.emit(0x4e18_3c41);
    a.print_hex64(0);
    a.print_hex64(1);

    a.psci_power_off();
    a.build()
}

#[test]
fn fp_and_simd_edge_cases_match_bit_exact_across_t0_t1_t2_and_small_cache() {
    let dir = TempDir::new("fp-simd");
    let kernel = dir.write("fp_simd.img", &build_fp_simd_probe());

    let modes = [
        ("nojit", "nojit"),
        ("t1-sync", "t1-sync"),
        ("jit-sync", "jit-sync"),
        ("jit-sync,small-cache", "jit-sync,small-cache"),
    ];
    let mut reference: Option<String> = None;
    for (label, debug_val) in modes {
        let out = a64box_env(
            &[
                "-m",
                "128",
                "-cpu",
                "neoverse-n1",
                "-kernel",
                kernel.to_str().unwrap(),
            ],
            &[("A64BOX_DEBUG", debug_val)],
            Duration::from_secs(30),
        );
        assert!(
            out.status.success(),
            "mode {label} failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        // 2 (loop) + 8 (4 rounding modes * 2) + 12 (3 fpcr * 2 ops * 2) + 2 (vector) = 24 hex lines.
        assert_eq!(lines.len(), 24, "mode {label}: unexpected output:\n{text}");
        if let Some(ref want) = reference {
            assert_eq!(
                &text, want,
                "FP/SIMD output mismatch in mode {label} vs nojit reference"
            );
        } else {
            reference = Some(text);
        }
    }
}
