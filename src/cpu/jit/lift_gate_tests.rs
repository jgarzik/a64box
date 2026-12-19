//! Pins the contract between the lift gates and the lifters.
//!
//! [`super::is_lifted`] (T2) and [`super::t1::is_lifted`] (T1) decide which
//! decoded instructions the JIT compiles natively. Both lifters end in
//! `unreachable!()` arms for shapes the gate should have excluded — e.g.
//! `unreachable!("non-lifted instruction reached lifter")` in
//! `lift::Compiler::lift_insn` and `unreachable!("non-T1-lifted instruction
//! reached T1 emitter")` in `t1::T1Compiler::emit_insn` — so a gate that
//! answers "yes" for an instruction its lifter cannot emit turns any guest
//! into a host-process panic: a denial of service across the security
//! boundary this project claims. Conversely a "no" must make both compile
//! entry points refuse the instruction (`discover_blocks` bails at the first
//! non-lifted insn), never emit it.
//!
//! These tests drive the real compile entry points —
//! [`Compiler::compile_region`] and [`T1Compiler::compile_block`] — with
//! constructed `Insn` values and assert, for every (insn, flags) pair:
//!
//!   * gate true  => the T2 lifter compiles the insn. `compile_region`
//!     discards Cranelift errors with `.ok()?`, so accepting a refusal
//!     here would let a lifter that emits IR the debug-build verifier
//!     rejects - or that refuses every instruction - pass the pin. In
//!     debug builds this therefore also pins "gate true => lifter emits
//!     verified IR".
//!   * gate false => the T2 entry point must refuse (`Compiled` fires the
//!     `gate` assert); it may never panic.
//!   * The shadow backends - `Compiler::shadow()` (KVM guest code) and
//!     `T1Compiler::shadow()` - are narrower by design: shadow lowering
//!     refuses insns whose compilation would use a host helper beyond the
//!     precise fault epilogues, and T1 discovery excludes further classes.
//!     `Refused` is legal for them even when the gate is true; `Compiled`
//!     still implies gate true. A panic is never legal for any backend.
//!
//! Scope: every page holds one candidate insn terminated by `Trap`,
//! compiled with zero trampolines, so this pins single-insn compilation
//! regions. Multi-insn contexts - fusion pairs, `PendingFlags` carry-over,
//! direct linking, multi-block edges - are outside this pin.
//!
//! Coverage is exhaustive over each gate's decision inputs:
//!
//!   * Unconditionally gated variants are crossed over every field the
//!     lifter dispatches on (the gate ignores flags for these).
//!   * Flag-gated variants are crossed over the flag bits their gate reads,
//!     plus an all-bits "kitchen sink" set that exercises lifter codegen
//!     paths reading flags the gate does not.
//!   * The system-register space is swept over all 2^16 keys in both
//!     directions, because the MRS/MSR lifter arms are key-driven
//!     (`unreachable!("non-lifted MRS key")`, `..."non-lifted MSR key"`).
//!   * `MsrImm` (op1/op2/crm) and `Hint` numbers are swept exhaustively.
//!   * A seeded random-word sample grounds the enumeration in encodings
//!     that are actually reachable, catching decoder drift.
//!
//! AdvSIMD words ride along in the random sample. The SIMD gate is a single
//! call to `simd_lift::decode_lifted` and the SIMD lifter re-derives the
//! same op through it, so divergence risk lives inside `simd_lift` itself
//! and is covered by the SIMD execution tests in `super::tests`.

use super::common::{
    FLAG_CRYPTO, FLAG_DZE, FLAG_EL0_VCT, FLAG_FP_ENABLED, FLAG_LSE, FLAG_SP_ALIGN, FLAG_SP_SEL,
    FLAG_USER,
};
use super::t1::{T1Compiler, T1Trampolines};
use super::{Compiler, is_lifted};
use crate::cpu::decode::{
    Address, AtomicOp, BarrierKind, Binary, Bitfield, CryptoOp, Data, FpBinary, FpUnary, Index,
    Insn, Logic, MoveWide, Multiply, Round, Select, Shift, Unary, decode,
};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Every flag bit set: the gate reads a subset, but lifter codegen reads
/// more (e.g. `FLAG_SP_ALIGN`), so each class also runs under this set.
const ALL_FLAGS: u8 = FLAG_USER
    | FLAG_SP_ALIGN
    | FLAG_FP_ENABLED
    | FLAG_SP_SEL
    | FLAG_LSE
    | FLAG_DZE
    | FLAG_CRYPTO
    | FLAG_EL0_VCT;

/// Gate ignores flags entirely (unconditionally lifted, or never lifted).
const PLAIN_FLAGS: [u8; 2] = [0, ALL_FLAGS];
/// Gate reads `FLAG_FP_ENABLED` (FP/crypto-class variants, vector mem ops).
const FP_FLAGS: [u8; 3] = [0, FLAG_FP_ENABLED, ALL_FLAGS];
/// Gate reads `FLAG_LSE` (LSE atomics).
const LSE_FLAGS: [u8; 3] = [0, FLAG_LSE, ALL_FLAGS];
/// Gate reads `FLAG_FP_ENABLED` and `FLAG_CRYPTO`.
const CRYPTO_FLAGS: [u8; 5] = [
    0,
    FLAG_FP_ENABLED,
    FLAG_CRYPTO,
    FLAG_FP_ENABLED | FLAG_CRYPTO,
    ALL_FLAGS,
];
/// Gate reads `FLAG_USER` (hints, MSR imm, EL1-restricted sysregs).
const USER_FLAGS: [u8; 3] = [0, FLAG_USER, ALL_FLAGS];
/// Every combination of the four flag bits `is_common_sysreg_lifted` reads,
/// plus the kitchen sink.
const SYSREG_FLAGS: [u8; 17] = [
    0,
    FLAG_USER,
    FLAG_FP_ENABLED,
    FLAG_USER | FLAG_FP_ENABLED,
    FLAG_SP_SEL,
    FLAG_USER | FLAG_SP_SEL,
    FLAG_FP_ENABLED | FLAG_SP_SEL,
    FLAG_USER | FLAG_FP_ENABLED | FLAG_SP_SEL,
    FLAG_EL0_VCT,
    FLAG_USER | FLAG_EL0_VCT,
    FLAG_FP_ENABLED | FLAG_EL0_VCT,
    FLAG_USER | FLAG_FP_ENABLED | FLAG_EL0_VCT,
    FLAG_SP_SEL | FLAG_EL0_VCT,
    FLAG_USER | FLAG_SP_SEL | FLAG_EL0_VCT,
    FLAG_FP_ENABLED | FLAG_SP_SEL | FLAG_EL0_VCT,
    FLAG_USER | FLAG_FP_ENABLED | FLAG_SP_SEL | FLAG_EL0_VCT,
    ALL_FLAGS,
];
/// Diverse sets for the random-word sample, including full and empty.
const SAMPLE_FLAGS: [u8; 6] = [
    0,
    ALL_FLAGS,
    FLAG_USER,
    FLAG_USER | FLAG_FP_ENABLED,
    FLAG_FP_ENABLED | FLAG_LSE | FLAG_CRYPTO,
    FLAG_USER | FLAG_FP_ENABLED | FLAG_LSE | FLAG_DZE | FLAG_CRYPTO | FLAG_EL0_VCT | FLAG_SP_SEL,
];

/// Register representatives: x0 and x31 (the ZR/SP/LR special cases).
/// Register numbers never select a lifter dispatch arm, so two boundary
/// values per field are enough; wider register coverage rides in the
/// random-word sample.
const REGS: [u8; 2] = [0, 31];
const BOOLS: [bool; 2] = [false, true];

/// One-instruction page terminated by `Trap`: `Trap` is never lifted, so
/// each compile entry point considers exactly the block `[candidate)`.
fn page_with(candidate: Insn) -> [Insn; 1024] {
    let mut page = [Insn::Trap; 1024];
    page[0] = candidate;
    page
}

enum Outcome {
    Compiled,
    Refused,
    Panicked(String),
}

fn panic_payload(p: &(dyn Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "<non-string panic payload>".to_string())
}

fn compile_t2(t2: &mut Compiler, page: &[Insn; 1024], flags: u8) -> Outcome {
    match catch_unwind(AssertUnwindSafe(|| {
        match t2.compile_region(page, 0, flags, 0, 0) {
            Some(_) => Outcome::Compiled,
            None => Outcome::Refused,
        }
    })) {
        Ok(o) => o,
        Err(p) => Outcome::Panicked(panic_payload(&p)),
    }
}

fn compile_t1(t1: &mut T1Compiler, page: &[Insn; 1024], flags: u8) -> Outcome {
    match catch_unwind(AssertUnwindSafe(|| {
        match t1.compile_block(page, 0, flags, T1Trampolines::default(), None) {
            Some(_) => Outcome::Compiled,
            None => Outcome::Refused,
        }
    })) {
        Ok(o) => o,
        Err(p) => Outcome::Panicked(panic_payload(&p)),
    }
}

/// Checks one candidate insn under each flag set against all backends.
/// Panics (fail-fast, with full context) on the first divergence; the test
/// aborts there rather than continuing in a possibly-corrupted compiler.
fn check(
    insn: Insn,
    flags: &[u8],
    t2: &mut Compiler,
    t2_shadow: &mut Compiler,
    t1: &mut T1Compiler,
    t1_shadow: &mut T1Compiler,
    source: &str,
) {
    let page = page_with(insn);
    for &f in flags {
        let t2_gate = is_lifted(insn, f);
        // T2 (Cranelift) backend. Gate true must compile: `compile_region`
        // turns every non-gate failure into `None` (the Cranelift verifier
        // rejects invalid IR in debug builds and `.ok()?` discards it), so
        // accepting a refusal here would let a lifter that emits invalid IR
        // - or that refuses every instruction - pass the pin.
        match compile_t2(t2, &page, f) {
            Outcome::Compiled => assert!(
                t2_gate,
                "T2 compiled {insn:?} under flags {f:#04x} but is_lifted() refuses it ({source})"
            ),
            Outcome::Refused => assert!(
                !t2_gate,
                "T2 refused {insn:?} under flags {f:#04x} but is_lifted() accepts it ({source}): \
                 compile_region returned None for a lift-eligible insn"
            ),
            Outcome::Panicked(msg) => panic!(
                "T2 gate/lifter divergence: is_lifted({insn:?}, {f:#04x}) accepts the insn ({source}) \
                 but compile_region panicked: {msg}"
            ),
        }

        // T2 shadow (KVM guest code, see kvm/regions.rs). Shadow lowering
        // deliberately fails compilation when it would use a host helper
        // beyond the precise fault epilogues, so `Refused` is legal even
        // when the gate is true; `Compiled` still implies gate true, and a
        // panic is never legal.
        match compile_t2(t2_shadow, &page, f) {
            Outcome::Compiled => assert!(
                t2_gate,
                "T2-shadow compiled {insn:?} under flags {f:#04x} but is_lifted() refuses it ({source})"
            ),
            Outcome::Refused => {}
            Outcome::Panicked(msg) => panic!(
                "T2-shadow gate/lifter divergence: is_lifted({insn:?}, {f:#04x}) accepts the insn ({source}) \
                 but the shadow compile_region panicked: {msg}"
            ),
        }

        // T1 backend, normal and KVM shadow. Shadow discovery is strictly
        // narrower than the gate (it additionally excludes Cas/Atomic,
        // DSB/ISB, MsrImm, CRC and several sysregs), so `Refused` is legal
        // even when the gate is true; `Compiled` still implies gate true.
        let t1_gate = super::t1::is_lifted(insn, f);
        for (name, compiler) in [("T1", &mut *t1), ("T1-shadow", &mut *t1_shadow)] {
            match compile_t1(compiler, &page, f) {
                Outcome::Compiled => assert!(
                    t1_gate,
                    "{name} compiled {insn:?} under flags {f:#04x} but t1::is_lifted() refuses it ({source})"
                ),
                Outcome::Refused => {}
                Outcome::Panicked(msg) => panic!(
                    "{name} gate/lifter divergence: t1::is_lifted({insn:?}, {f:#04x}) accepts the insn ({source}) \
                     but compile_block panicked: {msg}"
                ),
            }
        }
    }
}

/// Variants whose gate answer ignores both insn fields and flags: every
/// field the lifter dispatches on is crossed over.
fn unconditional_candidates() -> Vec<(Insn, &'static str)> {
    let mut v: Vec<(Insn, &'static str)> = Vec::new();
    for wide in BOOLS {
        for sub in BOOLS {
            for flags in BOOLS {
                for rd in REGS {
                    for rn in REGS {
                        for imm in [0u32, 1, 12, 0xfff] {
                            v.push((
                                Insn::AddSubImm {
                                    wide,
                                    sub,
                                    flags,
                                    rd,
                                    rn,
                                    imm,
                                },
                                "AddSubImm",
                            ));
                        }
                    }
                }
            }
        }
        for op in [Logic::And, Logic::Orr, Logic::Eor] {
            for flags in BOOLS {
                for rd in REGS {
                    for rn in REGS {
                        for imm in [0u64, 1, 0xffff_ffff] {
                            v.push((
                                Insn::LogicImm {
                                    wide,
                                    op,
                                    flags,
                                    rd,
                                    rn,
                                    imm,
                                },
                                "LogicImm",
                            ));
                        }
                    }
                }
            }
        }
        for op in [MoveWide::Inverted, MoveWide::Zero, MoveWide::Keep] {
            for rd in REGS {
                for imm in [0u16, 1, 0xffff] {
                    // Decoder contract (decode.rs, data-processing-immediate):
                    // 32-bit forms reject `shift >= 32` as `Undefined`.
                    let shifts: &[u8] = if wide { &[0, 16, 32, 48] } else { &[0, 16] };
                    for &shift in shifts {
                        v.push((
                            Insn::MoveWide {
                                wide,
                                op,
                                rd,
                                imm,
                                shift,
                            },
                            "MoveWide",
                        ));
                    }
                }
            }
        }
        for op in [Bitfield::Signed, Bitfield::Insert, Bitfield::Unsigned] {
            // Decoder contract (decode.rs, data-processing-immediate):
            // 32-bit bitfields with `immr >= 32 || imms >= 32` decode to
            // `Undefined`, so the lifter's fast path (`size - immr`) trusts
            // that immr/imms fit the data size.
            let imms_max = if wide { 63u8 } else { 31 };
            for rd in REGS {
                for rn in REGS {
                    for immr in [0u8, 1, imms_max - 1, imms_max] {
                        for imms in [0u8, 7, imms_max - 1, imms_max] {
                            v.push((
                                Insn::Bitfield {
                                    wide,
                                    op,
                                    rd,
                                    rn,
                                    immr,
                                    imms,
                                },
                                "Bitfield",
                            ));
                        }
                    }
                }
            }
        }
        for rd in REGS {
            for rn in REGS {
                for rm in REGS {
                    // Decoder contract (decode.rs, data-processing-immediate):
                    // 32-bit forms reject `lsb >= 32` as `Undefined`, so the
                    // lifter's `size - lsb` trusts that lsb fits the size.
                    let lsb_max = if wide { 63u8 } else { 31 };
                    for lsb in [0u8, 1, lsb_max - 1, lsb_max] {
                        v.push((
                            Insn::Extract {
                                wide,
                                rd,
                                rn,
                                rm,
                                lsb,
                            },
                            "Extract",
                        ));
                    }
                }
            }
        }
        for sub in BOOLS {
            // Decoder contract (decode.rs, register group): only `Low`
            // exists in the 32-bit form; the long and high forms require
            // 64-bit, and the high forms additionally require `negate`.
            let ops: &[Multiply] = match (wide, sub) {
                (false, _) => &[Multiply::Low],
                (true, true) => &[Multiply::Low, Multiply::SignedLong, Multiply::UnsignedLong],
                (true, false) => &[
                    Multiply::Low,
                    Multiply::SignedLong,
                    Multiply::UnsignedLong,
                    Multiply::SignedHigh,
                    Multiply::UnsignedHigh,
                ],
            };
            for &op in ops {
                for rd in REGS {
                    for rn in REGS {
                        for rm in REGS {
                            for ra in REGS {
                                v.push((
                                    Insn::Multiply {
                                        wide,
                                        op,
                                        sub,
                                        rd,
                                        rn,
                                        rm,
                                        ra,
                                    },
                                    "Multiply",
                                ));
                            }
                        }
                    }
                }
            }
        }
        // Unary: op x wide x regs. Decoder contract (decode.rs, register
        // group): `Rev32` is produced only by the 64-bit form.
        let unaries: &[Unary] = if wide {
            &[
                Unary::Rbit,
                Unary::Rev16,
                Unary::Rev32,
                Unary::Rev,
                Unary::Clz,
                Unary::Cls,
            ]
        } else {
            &[
                Unary::Rbit,
                Unary::Rev16,
                Unary::Rev,
                Unary::Clz,
                Unary::Cls,
            ]
        };
        for &op in unaries {
            for rd in REGS {
                for rn in REGS {
                    v.push((Insn::Unary { wide, op, rd, rn }, "Unary"));
                }
            }
        }
        // Binary: Udiv/Sdiv/Shift(4)/Crc x wide x regs. Decoder contract
        // (decode.rs, register group): CRC size is `opcode & 3` (0..=3) and
        // size 3 requires the 64-bit form.
        let mut bins = vec![
            Binary::Udiv,
            Binary::Sdiv,
            Binary::Shift(Shift::Lsl),
            Binary::Shift(Shift::Lsr),
            Binary::Shift(Shift::Asr),
            Binary::Shift(Shift::Ror),
        ];
        for size in 0..=3u8 {
            if size == 3 && !wide {
                continue;
            }
            for castagnoli in BOOLS {
                bins.push(Binary::Crc { size, castagnoli });
            }
        }
        for op in bins {
            for rd in REGS {
                for rn in REGS {
                    for rm in REGS {
                        v.push((
                            Insn::Binary {
                                wide,
                                op,
                                rd,
                                rn,
                                rm,
                            },
                            "Binary",
                        ));
                    }
                }
            }
        }
        for sub in BOOLS {
            for flags in BOOLS {
                for rd in REGS {
                    for rn in REGS {
                        for rm in REGS {
                            for shift in [Shift::Lsl, Shift::Lsr, Shift::Asr, Shift::Ror] {
                                // Decoder contract (decode.rs, register
                                // group): 32-bit forms reject `amount >= 32`.
                                let amts: &[u8] = if wide { &[0, 1, 31, 63] } else { &[0, 1, 31] };
                                for &amount in amts {
                                    v.push((
                                        Insn::LogicReg {
                                            wide,
                                            op: Logic::And,
                                            invert: sub,
                                            flags,
                                            rd,
                                            rn,
                                            rm,
                                            shift,
                                            amount,
                                        },
                                        "LogicReg",
                                    ));
                                    v.push((
                                        Insn::AddSubShift {
                                            wide,
                                            sub,
                                            flags,
                                            rd,
                                            rn,
                                            rm,
                                            shift,
                                            amount,
                                        },
                                        "AddSubShift",
                                    ));
                                }
                            }
                        }
                    }
                }
                for rd in REGS {
                    for rn in REGS {
                        for rm in REGS {
                            // Decoder contract (decode.rs, register group):
                            // the guard tests the low 3 bits of the amount
                            // field (`<= 4`) and the Insn stores those same
                            // 3 bits, so the reachable set is exactly 0..=4;
                            // `option` is an unvalidated 3-bit field.
                            for option in 0..=7u8 {
                                for amount in [0u8, 1, 2, 3, 4] {
                                    v.push((
                                        Insn::AddSubExtend {
                                            wide,
                                            sub,
                                            flags,
                                            rd,
                                            rn,
                                            rm,
                                            option,
                                            amount,
                                        },
                                        "AddSubExtend",
                                    ));
                                }
                            }
                        }
                    }
                }
                for rd in REGS {
                    for rn in REGS {
                        for rm in REGS {
                            v.push((
                                Insn::AddSubCarry {
                                    wide,
                                    sub,
                                    flags,
                                    rd,
                                    rn,
                                    rm,
                                },
                                "AddSubCarry",
                            ));
                        }
                    }
                }
                for imm in [false, true] {
                    for operand in [0u8, 1, 31] {
                        for rn in REGS {
                            for nzcv in [0u8, 15] {
                                for cond in [0u8, 15] {
                                    v.push((
                                        Insn::CondCompare {
                                            wide,
                                            sub,
                                            imm,
                                            rn,
                                            operand,
                                            nzcv,
                                            cond,
                                        },
                                        "CondCompare",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        for op in [
            Select::Plain,
            Select::Increment,
            Select::Invert,
            Select::Negate,
        ] {
            for rd in REGS {
                for rn in REGS {
                    for rm in REGS {
                        for cond in [0u8, 15] {
                            v.push((
                                Insn::CondSelect {
                                    wide,
                                    op,
                                    rd,
                                    rn,
                                    rm,
                                    cond,
                                },
                                "CondSelect",
                            ));
                        }
                    }
                }
            }
        }
    }
    for rd in REGS {
        for page in BOOLS {
            for offset in [0i32, 1, -1] {
                v.push((Insn::Adr { rd, page, offset }, "Adr"));
            }
        }
    }
    for link in BOOLS {
        for offset in [0i32, 4, -4, 1 << 20] {
            v.push((Insn::Branch { link, offset }, "Branch"));
        }
        for rn in [0u8, 30, 31] {
            v.push((Insn::BranchReg { link, rn }, "BranchReg"));
        }
    }
    for cond in [0u8, 15] {
        for offset in [0i32, 4] {
            v.push((Insn::BranchCond { cond, offset }, "BranchCond"));
        }
    }
    for wide in BOOLS {
        for nonzero in BOOLS {
            for rt in REGS {
                for offset in [0i32, 4] {
                    v.push((
                        Insn::CompareBranch {
                            wide,
                            nonzero,
                            rt,
                            offset,
                        },
                        "CompareBranch",
                    ));
                    v.push((
                        Insn::TestBranch {
                            nonzero,
                            rt,
                            bit: if wide { 63 } else { 31 },
                            offset,
                        },
                        "TestBranch",
                    ));
                }
            }
        }
    }
    for kind in [
        BarrierKind::DmbLd,
        BarrierKind::DmbSt,
        BarrierKind::DmbFull,
        BarrierKind::Dsb,
        BarrierKind::Isb,
    ] {
        v.push((Insn::Barrier(kind), "Barrier"));
    }
    v.push((Insn::Clrex, "Clrex"));
    v.push((Insn::Prefetch, "Prefetch"));
    // Exclusive/ordered loads and stores: the T2 gate ignores all fields;
    // T1 additionally gates on `pair`/`exclusive`, which the cross covers.
    for size in 0..=3u8 {
        for pair in BOOLS {
            // Decoder contract (decode.rs, memory_exclusive_or_cas): paired
            // exclusives require `size >= 2`.
            if pair && size < 2 {
                continue;
            }
            for exclusive in BOOLS {
                for rt in REGS {
                    for rt2 in REGS {
                        for rn in REGS {
                            v.push((
                                Insn::LoadExclusive {
                                    size,
                                    pair,
                                    exclusive,
                                    rt,
                                    rt2,
                                    rn,
                                },
                                "LoadExclusive",
                            ));
                            v.push((
                                Insn::StoreExclusive {
                                    size,
                                    pair,
                                    exclusive,
                                    rs: rt2,
                                    rt,
                                    rt2,
                                    rn,
                                },
                                "StoreExclusive",
                            ));
                        }
                    }
                }
            }
        }
    }
    v
}

/// Flag-gated variants: each carries the flag set its gate reads.
fn gated_candidates() -> Vec<(Insn, &'static str, &'static [u8])> {
    let mut v: Vec<(Insn, &'static str, &'static [u8])> = Vec::new();
    for size in 0..=3u8 {
        // CAS, non-pair: all four sizes decode from the 2-bit size field.
        for rs in REGS {
            for rt in REGS {
                for rn in REGS {
                    v.push((
                        Insn::Cas {
                            size,
                            pair: false,
                            rs,
                            rt,
                            rn,
                        },
                        "Cas",
                        &LSE_FLAGS,
                    ));
                }
            }
        }
        // CASP: the decoder produces only even Rs/Rt and sizes {2, 3}
        // (encoded size + 2) — "both Rs and Rt must be even registers"
        // (decode.rs). The lifter's pair path indexes Rt+1 into a 31-entry
        // register array, so shapes outside this contract would be out of
        // bounds; the decoder makes them unreachable.
        if size >= 2 {
            for rs in [0u8, 2, 30] {
                for rt in [0u8, 2, 30] {
                    for rn in REGS {
                        v.push((
                            Insn::Cas {
                                size,
                                pair: true,
                                rs,
                                rt,
                                rn,
                            },
                            "Cas pair",
                            &LSE_FLAGS,
                        ));
                    }
                }
            }
        }
        for op in [
            AtomicOp::Add,
            AtomicOp::Clr,
            AtomicOp::Eor,
            AtomicOp::Set,
            AtomicOp::Smax,
            AtomicOp::Smin,
            AtomicOp::Umax,
            AtomicOp::Umin,
            AtomicOp::Swp,
        ] {
            for rs in REGS {
                for rt in REGS {
                    for rn in REGS {
                        v.push((
                            Insn::Atomic {
                                size,
                                op,
                                rs,
                                rt,
                                rn,
                            },
                            "Atomic",
                            &LSE_FLAGS,
                        ));
                    }
                }
            }
        }
    }
    for op in [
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
    ] {
        for rd in REGS {
            for rn in REGS {
                for rm in REGS {
                    v.push((Insn::Crypto { op, rd, rn, rm }, "Crypto", &CRYPTO_FLAGS));
                }
            }
        }
    }
    for double in BOOLS {
        for op in [
            FpUnary::Mov,
            FpUnary::Abs,
            FpUnary::Neg,
            FpUnary::Sqrt,
            FpUnary::RoundN,
            FpUnary::RoundP,
            FpUnary::RoundM,
            FpUnary::RoundZ,
            FpUnary::RoundA,
            FpUnary::RoundX,
            FpUnary::RoundI,
        ] {
            for rd in REGS {
                for rn in REGS {
                    v.push((Insn::FpUnary { double, op, rd, rn }, "FpUnary", &FP_FLAGS));
                }
            }
        }
        for op in [
            FpBinary::Mul,
            FpBinary::Div,
            FpBinary::Add,
            FpBinary::Sub,
            FpBinary::Max,
            FpBinary::Min,
            FpBinary::MaxNum,
            FpBinary::MinNum,
            FpBinary::NegMul,
        ] {
            for rd in REGS {
                for rn in REGS {
                    for rm in REGS {
                        v.push((
                            Insn::FpBinary {
                                double,
                                op,
                                rd,
                                rn,
                                rm,
                            },
                            "FpBinary",
                            &FP_FLAGS,
                        ));
                    }
                }
            }
        }
        for neg_product in BOOLS {
            for neg_addend in BOOLS {
                for rd in REGS {
                    for rn in REGS {
                        for rm in REGS {
                            for ra in REGS {
                                v.push((
                                    Insn::FpMulAdd {
                                        double,
                                        neg_product,
                                        neg_addend,
                                        rd,
                                        rn,
                                        rm,
                                        ra,
                                    },
                                    "FpMulAdd",
                                    &FP_FLAGS,
                                ));
                            }
                        }
                    }
                }
            }
        }
        for signaling in BOOLS {
            for zero in BOOLS {
                for rn in REGS {
                    for rm in REGS {
                        v.push((
                            Insn::FpCompare {
                                double,
                                signaling,
                                zero,
                                rn,
                                rm,
                            },
                            "FpCompare",
                            &FP_FLAGS,
                        ));
                    }
                }
            }
        }
        for rd in REGS {
            for rn in REGS {
                for rm in REGS {
                    for cond in [0u8, 15] {
                        v.push((
                            Insn::FpCondSelect {
                                double,
                                rd,
                                rn,
                                rm,
                                cond,
                            },
                            "FpCondSelect",
                            &FP_FLAGS,
                        ));
                    }
                }
            }
        }
        for imm8 in [0u8, 128, 255] {
            for rd in REGS {
                v.push((Insn::FpImm { double, rd, imm8 }, "FpImm", &FP_FLAGS));
            }
        }
        for to_general in BOOLS {
            for size in 0..=3u8 {
                for high in BOOLS {
                    for rd in REGS {
                        for rn in REGS {
                            v.push((
                                Insn::FpMoveGeneral {
                                    to_general,
                                    size,
                                    high,
                                    rd,
                                    rn,
                                },
                                "FpMoveGeneral",
                                &FP_FLAGS,
                            ));
                        }
                    }
                }
            }
        }
    }
    // FpConvert: gate keys on from/to in {2, 3}; 0..=3 are the encoded
    // sizes, 255 pins the gate's exclusion of out-of-range values.
    for from in [0u8, 1, 2, 3, 255] {
        for to in [0u8, 1, 2, 3, 255] {
            // Decoder contract (decode.rs, float_unary_or_convert): the
            // size lookup maps to {2, 3} only and `to == from` decodes to
            // Undefined, so same-type pairs never reach the lifter. They
            // are latent fragility behind that guard, not live paths:
            // (2, 2) would emit a type-mismatched fdemote (F32 <- F32)
            // that fails the debug IR verifier.
            if from == to {
                continue;
            }
            for rd in REGS {
                for rn in REGS {
                    v.push((Insn::FpConvert { from, to, rd, rn }, "FpConvert", &FP_FLAGS));
                }
            }
        }
    }
    for wide in BOOLS {
        for double in BOOLS {
            for signed in BOOLS {
                for round in [
                    Round::Nearest,
                    Round::Plus,
                    Round::Minus,
                    Round::Zero,
                    Round::Away,
                ] {
                    for fbits in [0u8, 1, 31, 63] {
                        for rd in REGS {
                            for rn in REGS {
                                v.push((
                                    Insn::FpToInt {
                                        wide,
                                        double,
                                        signed,
                                        round,
                                        fbits,
                                        rd,
                                        rn,
                                    },
                                    "FpToInt",
                                    &FP_FLAGS,
                                ));
                                v.push((
                                    Insn::IntToFp {
                                        wide,
                                        double,
                                        signed,
                                        fbits,
                                        rd,
                                        rn,
                                    },
                                    "IntToFp",
                                    &FP_FLAGS,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    // Memory ops whose gate reads FLAG_FP_ENABLED for the vector forms.
    let addresses: [Address; 5] = [
        Address::Immediate {
            offset: 0,
            index: Index::Offset,
        },
        Address::Immediate {
            offset: 8,
            index: Index::Pre,
        },
        Address::Immediate {
            offset: -8,
            index: Index::Post,
        },
        Address::Register {
            rm: 1,
            option: 1,
            shift: 1,
        },
        Address::Literal { offset: 0 },
    ];
    for size in 0..=3u8 {
        for data in [Data::Zero, Data::Sign32, Data::Sign64, Data::Vector] {
            for rt in REGS {
                for rn in REGS {
                    for address in &addresses {
                        for unprivileged in BOOLS {
                            v.push((
                                Insn::Load {
                                    size,
                                    data,
                                    rt,
                                    rn,
                                    address: *address,
                                    unprivileged,
                                },
                                "Load",
                                &FP_FLAGS,
                            ));
                        }
                    }
                }
            }
        }
        for vector in BOOLS {
            for rt in REGS {
                for rn in REGS {
                    for address in &addresses {
                        for unprivileged in BOOLS {
                            v.push((
                                Insn::Store {
                                    size,
                                    vector,
                                    rt,
                                    rn,
                                    address: *address,
                                    unprivileged,
                                },
                                "Store",
                                &FP_FLAGS,
                            ));
                        }
                    }
                }
            }
        }
        for data in [Data::Zero, Data::Sign32, Data::Sign64, Data::Vector] {
            for rt in REGS {
                for rt2 in REGS {
                    for rn in REGS {
                        for offset in [0i32, 8] {
                            for index in [Index::Offset, Index::Pre, Index::Post] {
                                v.push((
                                    Insn::LoadPair {
                                        size,
                                        data,
                                        rt,
                                        rt2,
                                        rn,
                                        offset,
                                        index,
                                    },
                                    "LoadPair",
                                    &FP_FLAGS,
                                ));
                                v.push((
                                    Insn::StorePair {
                                        size,
                                        vector: data == Data::Vector,
                                        rt,
                                        rt2,
                                        rn,
                                        offset,
                                        index,
                                    },
                                    "StorePair",
                                    &FP_FLAGS,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    // MSR (immediate): gate lifts only op1=3, op2 in {6, 7}, at EL1.
    for op1 in [0u8, 1, 3, 7, 8] {
        for op2 in [0u8, 6, 7, 8] {
            for crm in [0u8, 1, 15] {
                v.push((Insn::MsrImm { op1, crm, op2 }, "MsrImm", &USER_FLAGS));
            }
        }
    }
    // HINT numbers: the encoded space is 7 bits; 128/255 pin the gate's
    // handling of values no encoding produces.
    for h in (0..=127u8).chain([128, 255]) {
        v.push((Insn::Hint(h), "Hint", &USER_FLAGS));
    }
    v
}

/// Variants no gate ever lifts: exceptions, WFI, undefined, trap filler,
/// and FP conditional compare. Both entry points must refuse these under
/// every flag set.
fn never_lifted_candidates() -> Vec<(Insn, &'static str)> {
    vec![
        (Insn::Svc(0), "Svc"),
        (Insn::Svc(0xbeef), "Svc"),
        (Insn::Hvc(0), "Hvc"),
        (Insn::Smc(0), "Smc"),
        (Insn::Brk(0), "Brk"),
        (Insn::Brk(0xbeef), "Brk"),
        (Insn::Eret, "Eret"),
        (Insn::Wfi, "Wfi"),
        (Insn::Undefined, "Undefined"),
        (Insn::Trap, "Trap"),
        (
            Insn::FpCondCompare {
                double: false,
                signaling: false,
                rn: 0,
                rm: 1,
                nzcv: 0,
                cond: 0,
            },
            "FpCondCompare",
        ),
    ]
}

/// splitmix64: deterministic, well-distributed word source for the sample.
struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as u32
    }
}

#[test]
fn gate_implies_lifter_handles_unconditional_variants() {
    let mut t2 = Compiler::default();
    let mut t2_shadow = Compiler::shadow();
    let mut t1 = T1Compiler::default();
    let mut t1_shadow = T1Compiler::shadow();
    for (insn, source) in unconditional_candidates() {
        check(
            insn,
            &PLAIN_FLAGS,
            &mut t2,
            &mut t2_shadow,
            &mut t1,
            &mut t1_shadow,
            source,
        );
    }
}

#[test]
fn gate_implies_lifter_handles_flag_gated_variants() {
    let mut t2 = Compiler::default();
    let mut t2_shadow = Compiler::shadow();
    let mut t1 = T1Compiler::default();
    let mut t1_shadow = T1Compiler::shadow();
    for (insn, source, flags) in gated_candidates() {
        check(
            insn,
            flags,
            &mut t2,
            &mut t2_shadow,
            &mut t1,
            &mut t1_shadow,
            source,
        );
    }
}

#[test]
fn sysreg_and_msr_imm_and_hint_spaces_match_lifter_dispatch() {
    let mut t2 = Compiler::default();
    let mut t2_shadow = Compiler::shadow();
    let mut t1 = T1Compiler::default();
    let mut t1_shadow = T1Compiler::shadow();
    // Full MRS/MSR key space: the lifter's sysreg arms are key-driven.
    for key in 0u16..=u16::MAX {
        for read in [false, true] {
            check(
                Insn::System { read, key, rt: 0 },
                &SYSREG_FLAGS,
                &mut t2,
                &mut t2_shadow,
                &mut t1,
                &mut t1_shadow,
                "sysreg key sweep",
            );
        }
    }
    for op1 in 0..=7u8 {
        for op2 in 0..=7u8 {
            for crm in 0..=15u8 {
                check(
                    Insn::MsrImm { op1, crm, op2 },
                    &USER_FLAGS,
                    &mut t2,
                    &mut t2_shadow,
                    &mut t1,
                    &mut t1_shadow,
                    "MsrImm sweep",
                );
            }
        }
    }
    for h in 0..=127u8 {
        check(
            Insn::Hint(h),
            &USER_FLAGS,
            &mut t2,
            &mut t2_shadow,
            &mut t1,
            &mut t1_shadow,
            "Hint sweep",
        );
    }
}

#[test]
fn never_lifted_variants_are_refused_by_both_backends() {
    let mut t2 = Compiler::default();
    let mut t2_shadow = Compiler::shadow();
    let mut t1 = T1Compiler::default();
    let mut t1_shadow = T1Compiler::shadow();
    for (insn, source) in never_lifted_candidates() {
        // Any flag set: the gates answer false, so every compile must
        // refuse. `check` fails if either backend compiles or panics.
        check(
            insn,
            &[0, FLAG_USER, FLAG_FP_ENABLED, FLAG_LSE, ALL_FLAGS],
            &mut t2,
            &mut t2_shadow,
            &mut t1,
            &mut t1_shadow,
            source,
        );
    }
}

#[test]
fn decoded_word_sample_gate_matches_lifter() {
    let mut t2 = Compiler::default();
    let mut t2_shadow = Compiler::shadow();
    let mut t1 = T1Compiler::default();
    let mut t1_shadow = T1Compiler::shadow();
    let mut rng = Rng(0x0a64_b00f_71ee_d00d);
    for _ in 0..16_384 {
        let w = rng.next_u32();
        let insn = decode(w);
        // Grounding sample: whatever the decoder produces for a random
        // word must agree with both gates.
        check(
            insn,
            &SAMPLE_FLAGS,
            &mut t2,
            &mut t2_shadow,
            &mut t1,
            &mut t1_shadow,
            &format!("random word {w:#010x}"),
        );
    }
}
