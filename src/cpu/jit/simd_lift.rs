//! Native Cranelift SIMD & bit-exact FP lifter for hot AArch64 AdvSIMD and
//! scalar floating-point instructions.
//!
//! Every encoding accepted by [`decode_lifted`] is strictly validated against
//! the same rules as `cpu::simd` so unallocated encodings always fall through
//! to T0 (`Fault::Undefined` before `Fault::FpDisabled`), and all lifted ops
//! only execute when `FLAG_FP_ENABLED` is set.

use super::EXIT_FALLBACK;
use super::lift::{InsnPos, LiftEnv, RegMask};
use crate::cpu::decode::FpUnary;
use crate::cpu::fp;
use crate::cpu::mmu::Access;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    ConstantData, InstBuilder, MemFlagsData, Type, Value,
    types::{I8, I8X16, I16, I16X8, I32, I32X4, I64, I64X2},
};

#[inline]
fn bits(word: u32, low: u32, count: u32) -> u32 {
    (word >> low) & ((1 << count) - 1)
}

#[inline]
fn bit(word: u32, n: u32) -> bool {
    (word >> n) & 1 != 0
}

#[inline]
fn vec_type(size: u8) -> Type {
    match size {
        0 => I8X16,
        1 => I16X8,
        2 => I32X4,
        _ => I64X2,
    }
}

/// Decoded subset of AdvSIMD instructions lifted natively into Cranelift IR.
#[derive(Clone, Copy)]
pub(super) enum SimdOp {
    /// Bitwise 3-same: AND, BIC, ORR, ORN, EOR, BSL, BIT, BIF.
    Bitwise {
        q: bool,
        u: bool,
        size: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Integer 3-same (elementwise or pairwise).
    Int3Same {
        q: bool,
        u: bool,
        scalar: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Integer 2-register misc: REV64/32/16, CNT, NOT, CM*#0, ABS, NEG, XTN/XTN2, SHLL.
    Int2Reg {
        q: bool,
        u: bool,
        scalar: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
    },
    /// Copy: DUP elem/scalar, DUP GPR, INS GPR, INS elem, UMOV, SMOV.
    Copy {
        q: bool,
        op: bool,
        scalar: bool,
        size: u8,
        index: u8,
        imm4: u8,
        rd: u8,
        rn: u8,
    },
    /// Modified immediate: MOVI, MVNI, ORR#imm, BIC#imm, FMOV#imm.
    Imm {
        q: bool,
        kind: ImmKind,
        value: u128,
        rd: u8,
    },
    /// Shift by immediate: SHL, SLI, USHR, SSHR, USRA, SSRA, SRI, SHRN/SHRN2, USHLL, SSHLL.
    ShiftImm {
        q: bool,
        u: bool,
        scalar: bool,
        size: u8,
        opcode: u8,
        amount: u8,
        rd: u8,
        rn: u8,
    },
    /// EXT Vd, Vn, Vm, #pos.
    Ext {
        q: bool,
        pos: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// UZP1/2, TRN1/2, ZIP1/2.
    Permute {
        q: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// TBL/TBX with 1 table register.
    Table1 {
        q: bool,
        extend: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Across-vector integer reductions: SMAXV, UMAXV, SMINV, UMINV, ADDV.
    Across {
        q: bool,
        u: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
    },
    /// Scalar pairwise integer ADD: ADDP Dd, Vn.2D.
    ScalarAddp { rd: u8, rn: u8 },
    /// Integer 3-different widening: ADDL/SUBL/ADDW/SUBW/UMULL/SMULL/UMLAL/SMLAL/UMLSL/SMLSL.
    Int3Diff {
        q: bool,
        u: bool,
        size: u8,
        opcode: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Indexed integer MUL/MLA/MLS and UMULL/SMULL/UMLAL/SMLAL/UMLSL/SMLSL.
    IndexedInt {
        q: bool,
        u: bool,
        size: u8,
        opcode: u8,
        index: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    /// Contiguous `LD1`/`ST1` with 1..=4 vector registers (`registers == 1`).
    LdSt1 {
        load: bool,
        q: bool,
        repeats: u8,
        post_index: bool,
        rt: u8,
        rn: u8,
        rm: u8,
    },
    /// Replicating `LD1R {Vt.<T>}, [Xn]` (optional post-index).
    Ld1r {
        q: bool,
        size: u8,
        post_index: bool,
        rt: u8,
        rn: u8,
        rm: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ImmKind {
    Mov,
    Orr,
    Bic,
}

/// Decodes `word` if it is a valid AdvSIMD instruction supported by this lifter.
/// Any unallocated or unsupported encoding returns `None` so T0 handles it.
pub(super) fn decode_lifted(word: u32) -> Option<SimdOp> {
    // Structure load/store (`LD1` / `ST1` contiguous 1..=4 registers, and `LD1R`).
    if word & 0xbe00_0000 == 0x0c00_0000 {
        let post_index = bit(word, 23);
        let rm = bits(word, 16, 5) as u8;
        if !post_index && rm != 0 {
            return None;
        }
        let q = bit(word, 30);
        let load = bit(word, 22);
        let size = bits(word, 10, 2) as u8;
        let rt = bits(word, 0, 5) as u8;
        let rn = bits(word, 5, 5) as u8;
        if bit(word, 24) {
            // Single-structure replicating load `LD1R` (1 register only: R=0, opcode=0b11, S=0).
            let s = bits(word, 12, 1);
            let registers = (bits(word, 13, 1) << 1) | bits(word, 21, 1);
            if load && registers == 0 && bits(word, 14, 2) == 3 && s == 0 {
                return Some(SimdOp::Ld1r {
                    q,
                    size,
                    post_index,
                    rt,
                    rn,
                    rm,
                });
            }
            return None;
        }
        if bit(word, 21) {
            return None;
        }
        let repeats = match bits(word, 12, 4) {
            0b0111 => 1u8,
            0b1010 => 2u8,
            0b0110 => 3u8,
            0b0010 => 4u8,
            _ => return None,
        };
        let _ = size;
        return Some(SimdOp::LdSt1 {
            load,
            q,
            repeats,
            post_index,
            rt,
            rn,
            rm,
        });
    }

    let scalar = bit(word, 28);
    if bit(word, 31) || (scalar && !bit(word, 30)) {
        return None;
    }
    let q = bit(word, 30);
    let u = bit(word, 29);
    let rd = bits(word, 0, 5) as u8;
    let rn = bits(word, 5, 5) as u8;
    let rm = bits(word, 16, 5) as u8;

    if bit(word, 24) {
        if !bit(word, 10) {
            // Indexed element.
            if scalar {
                return None;
            }
            let size = bits(word, 22, 2) as u8;
            let opcode = bits(word, 12, 4) as u8;
            if size == 0 || size == 3 {
                return None;
            }
            let (l, m, h) = (bits(word, 21, 1), bits(word, 20, 1), bits(word, 11, 1));
            let (elem_rm, index) = if size == 1 {
                ((bits(word, 16, 4)) as u8, ((h << 2) | (l << 1) | m) as u8)
            } else {
                (bits(word, 16, 5) as u8, ((h << 1) | l) as u8)
            };
            let ok = match (opcode, u) {
                // MLA (u=1), MLS (u=1), MUL (u=0)
                (0b0000 | 0b0100, true) | (0b1000, false) => true,
                // SMLAL/UMLAL, SMLSL/UMLSL, SMULL/UMULL
                (0b0010 | 0b0110 | 0b1010, _) => true,
                _ => false,
            };
            if !ok {
                return None;
            }
            return Some(SimdOp::IndexedInt {
                q,
                u,
                size,
                opcode,
                index,
                rd,
                rn,
                rm: elem_rm,
            });
        } else if bits(word, 19, 5) == 0 {
            // Modified immediate.
            if scalar {
                return None;
            }
            let op = u;
            let cmode = bits(word, 12, 4);
            let imm8 = (bits(word, 16, 3) << 5 | bits(word, 5, 5)) as u64;
            if bit(word, 11) || (cmode == 15 && op && !q) {
                return None;
            }
            let repeat =
                |value: u64, width: u32| (0..64 / width).fold(0, |v, i| v | (value << (i * width)));
            let raw = match cmode >> 1 {
                0..=3 => repeat(imm8 << (8 * (cmode >> 1)), 32),
                4 | 5 => repeat(imm8 << (8 * ((cmode >> 1) & 1)), 16),
                6 if cmode & 1 == 0 => repeat((imm8 << 8) | 0xff, 32),
                6 => repeat((imm8 << 16) | 0xffff, 32),
                _ => match (cmode & 1, op) {
                    (0, false) => repeat(imm8, 8),
                    (0, true) => (0..8).fold(0, |v, i| v | (((imm8 >> i) & 1) * 0xff) << (8 * i)),
                    (_, false) => repeat(fp::expand_immediate(imm8 as u8, false), 32),
                    (_, true) => fp::expand_immediate(imm8 as u8, true),
                },
            };
            let full = if q {
                (raw as u128) | ((raw as u128) << 64)
            } else {
                raw as u128
            };
            let qmask = if q { u128::MAX } else { u64::MAX as u128 };
            let (kind, value) = match (cmode, op) {
                (14 | 15, _) | (12 | 13, false) => (ImmKind::Mov, full),
                (12 | 13, true) => (ImmKind::Mov, !full & qmask),
                (_, false) if cmode & 1 == 0 => (ImmKind::Mov, full),
                (_, true) if cmode & 1 == 0 => (ImmKind::Mov, !full & qmask),
                (_, false) => (ImmKind::Orr, full),
                (_, true) => (ImmKind::Bic, full),
            };
            return Some(SimdOp::Imm { q, kind, value, rd });
        } else {
            // Shift by immediate.
            if bit(word, 23) {
                return None;
            }
            let immh = bits(word, 19, 4);
            let opcode = bits(word, 11, 5) as u8;
            let amount = bits(word, 16, 7) as u8;
            let size = (31 - immh.leading_zeros()) as u8;
            let same_width = if scalar { size == 3 } else { size < 3 || q };
            let ok = match opcode {
                // SSHR, USHR, SSRA, USRA
                0b00000 | 0b00010 => same_width,
                // SRI
                0b01000 => same_width && u,
                // SHL, SLI
                0b01010 => same_width,
                // SHRN (non-rounding, non-saturating)
                0b10000 => !scalar && !u && size < 3,
                // SSHLL, USHLL
                0b10100 => !scalar && size < 3,
                _ => false,
            };
            if !ok {
                return None;
            }
            return Some(SimdOp::ShiftImm {
                q,
                u,
                scalar,
                size,
                opcode,
                amount,
                rd,
                rn,
            });
        }
    } else if bit(word, 21) {
        let size = bits(word, 22, 2) as u8;
        match (bits(word, 10, 2), bits(word, 17, 5)) {
            (0b00, _) => {
                // Three-different (widening integer).
                if scalar || size >= 3 {
                    return None;
                }
                let opcode = bits(word, 12, 4) as u8;
                // ADDL(0), ADDW(1), SUBL(2), SUBW(3), SMLAL/UMLAL(8), SMLSL/UMLSL(10), SMULL/UMULL(12).
                if !matches!(
                    opcode,
                    0b0000 | 0b0001 | 0b0010 | 0b0011 | 0b1000 | 0b1010 | 0b1100
                ) {
                    return None;
                }
                return Some(SimdOp::Int3Diff {
                    q,
                    u,
                    size,
                    opcode,
                    rd,
                    rn,
                    rm,
                });
            }
            (0b10, 0b10000) => {
                // Two-register misc.
                let opcode = bits(word, 12, 5) as u8;
                let fits = scalar || size < 3 || q;
                let compare_form = if scalar { size == 3 } else { fits };
                let ok = match opcode {
                    // REV64 / REV32 / REV16
                    0b00000 | 0b00001 if !scalar => {
                        let container = match (opcode, u) {
                            (0, false) => 3,
                            (0, true) => 2,
                            (1, false) => 1,
                            _ => return None,
                        };
                        size < container
                    }
                    // CNT (u=0, size=0) and NOT (u=1, size=0)
                    0b00101 if !scalar => size == 0,
                    // CMGT/CMGE/CMEQ/CMLE/CMLT #0, ABS, NEG
                    0b01000 | 0b01001 | 0b01011 => compare_form,
                    0b01010 => compare_form && !u,
                    // XTN / XTN2
                    0b10010 => !scalar && !u && size < 3,
                    // SHLL
                    0b10011 => !scalar && u && size < 3,
                    _ => false,
                };
                if !ok {
                    return None;
                }
                return Some(SimdOp::Int2Reg {
                    q,
                    u,
                    scalar,
                    size,
                    opcode,
                    rd,
                    rn,
                });
            }
            (0b10, 0b11000) if scalar => {
                // Scalar pairwise ADDP Dd, Vn.2D.
                let opcode = bits(word, 12, 5);
                if !u && opcode == 0b11011 && size == 3 {
                    return Some(SimdOp::ScalarAddp { rd, rn });
                }
                return None;
            }
            (0b10, 0b11000) => {
                // Across-vector reductions: SMAXV/UMAXV(01010), SMINV/UMINV(11010), ADDV(11011, !u).
                let opcode = bits(word, 12, 5) as u8;
                if size == 3 || (size == 2 && !q) {
                    return None;
                }
                if matches!(opcode, 0b01010 | 0b11010) || (opcode == 0b11011 && !u) {
                    return Some(SimdOp::Across {
                        q,
                        u,
                        size,
                        opcode,
                        rd,
                        rn,
                    });
                }
                return None;
            }
            (0b10, _) => return None,
            _ => {
                // Three-same.
                if !bit(word, 10) {
                    return None;
                }
                let opcode = bits(word, 11, 5) as u8;
                // Bitwise group.
                if opcode == 0b00011 {
                    if scalar {
                        return None;
                    }
                    return Some(SimdOp::Bitwise {
                        q,
                        u,
                        size,
                        rd,
                        rn,
                        rm,
                    });
                }
                if !scalar && size == 3 && !q {
                    return None;
                }
                let ok = match opcode {
                    // CMGT/CMHI(00110), CMGE/CMHS(00111), ADD/SUB(10000), CMTST/CMEQ(10001)
                    0b00110 | 0b00111 | 0b10000 | 0b10001 => !scalar || size == 3,
                    // SMAX/UMAX(01100), SMIN/UMIN(01101), MLA/MLS(10010),
                    // SMAXP/UMAXP(10100), SMINP/UMINP(10101)
                    0b01100 | 0b01101 | 0b10010 | 0b10100 | 0b10101 => !scalar && size < 3,
                    // MUL (u=0 only; u=1 is PMUL)
                    0b10011 => !scalar && !u && size < 3,
                    // ADDP
                    0b10111 => !scalar && !u,
                    _ => false,
                };
                if !ok {
                    return None;
                }
                return Some(SimdOp::Int3Same {
                    q,
                    u,
                    scalar,
                    size,
                    opcode,
                    rd,
                    rn,
                    rm,
                });
            }
        }
    } else if bits(word, 22, 2) == 0 && !bit(word, 15) && bit(word, 10) {
        // Copy: DUP, INS, UMOV, SMOV.
        let imm5 = bits(word, 16, 5);
        let imm4 = bits(word, 11, 4) as u8;
        let size = imm5.trailing_zeros() as u8;
        if size > 3 {
            return None;
        }
        let index = (imm5 >> (size + 1)) as u8;
        let op = u;
        let valid = if scalar {
            !op && imm4 == 0
        } else if op {
            q
        } else {
            let fits = size < 3 || q;
            match imm4 {
                0b0000 | 0b0001 => fits,
                0b0011 => q,
                0b0101 => size < 2 + q as u8,
                0b0111 => {
                    if q {
                        size == 3
                    } else {
                        size < 3
                    }
                }
                _ => false,
            }
        };
        if !valid {
            return None;
        }
        return Some(SimdOp::Copy {
            q,
            op,
            scalar,
            size,
            index,
            imm4,
            rd,
            rn,
        });
    } else if !scalar && !bit(word, 15) {
        let size = bits(word, 22, 2) as u8;
        match (bit(word, 29), bits(word, 10, 2)) {
            (false, 0b00) => {
                // TBL/TBX (1-register table only).
                if size != 0 || bits(word, 13, 2) != 0 {
                    return None;
                }
                return Some(SimdOp::Table1 {
                    q,
                    extend: bit(word, 12),
                    rd,
                    rn,
                    rm,
                });
            }
            (false, 0b10) => {
                // UZP/TRN/ZIP.
                let opcode = bits(word, 12, 3) as u8;
                if (size == 3 && !q) || (opcode & 3 == 0) {
                    return None;
                }
                return Some(SimdOp::Permute {
                    q,
                    size,
                    opcode,
                    rd,
                    rn,
                    rm,
                });
            }
            (true, 0b00 | 0b10) => {
                // EXT.
                let pos = bits(word, 11, 4) as u8;
                if size != 0 || (!q && pos >= 8) {
                    return None;
                }
                return Some(SimdOp::Ext { q, pos, rd, rn, rm });
            }
            _ => return None,
        }
    }
    None
}

/// Records all GPR, SP, and vector registers read/written by `op`.
pub(super) fn scan_simd_regs(op: SimdOp, read: &mut RegMask, write: &mut RegMask) {
    match op {
        SimdOp::Bitwise {
            u,
            size,
            rd,
            rn,
            rm,
            ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if u && size != 0 {
                // BSL, BIT, BIF read destination register.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Int3Same {
            opcode, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if opcode == 0b10010 {
                // MLA / MLS accumulate into rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Int2Reg {
            q, opcode, rd, rn, ..
        } => {
            read.add_vec(rn);
            if opcode == 0b10010 && q {
                // XTN2 preserves low 64 bits of rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Copy {
            op,
            scalar,
            imm4,
            rd,
            rn,
            ..
        } => {
            if scalar {
                read.add_vec(rn);
                write.add_vec(rd);
            } else if op {
                // INS Vd[idx], Vn[idx2]
                read.add_vec(rn);
                read.add_vec(rd);
                write.add_vec(rd);
            } else {
                match imm4 {
                    0b0000 => {
                        read.add_vec(rn);
                        write.add_vec(rd);
                    }
                    0b0001 => {
                        read.add_gpr(rn);
                        write.add_vec(rd);
                    }
                    0b0011 => {
                        read.add_gpr(rn);
                        read.add_vec(rd);
                        write.add_vec(rd);
                    }
                    _ => {
                        // SMOV / UMOV
                        read.add_vec(rn);
                        write.add_gpr(rd);
                    }
                }
            }
        }
        SimdOp::Imm { kind, rd, .. } => {
            if kind != ImmKind::Mov {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::ShiftImm {
            q,
            u,
            opcode,
            rd,
            rn,
            ..
        } => {
            read.add_vec(rn);
            let reads_rd = matches!(opcode, 0b00010 | 0b01000)
                || (opcode == 0b01010 && u)
                || (opcode == 0b10000 && q);
            if reads_rd {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Ext { rd, rn, rm, .. } | SimdOp::Permute { rd, rn, rm, .. } => {
            read.add_vec(rn);
            read.add_vec(rm);
            write.add_vec(rd);
        }
        SimdOp::Table1 {
            extend, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if extend {
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::Across { rd, rn, .. } | SimdOp::ScalarAddp { rd, rn } => {
            read.add_vec(rn);
            write.add_vec(rd);
        }
        SimdOp::Int3Diff {
            opcode, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if matches!(opcode, 0b1000 | 0b1010) {
                // SMLAL/UMLAL/SMLSL/UMLSL accumulate into rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::IndexedInt {
            opcode, rd, rn, rm, ..
        } => {
            read.add_vec(rn);
            read.add_vec(rm);
            if matches!(opcode, 0b0000 | 0b0100 | 0b0010 | 0b0110) {
                // MLA/MLS/MLAL/MLSL accumulate into rd.
                read.add_vec(rd);
            }
            write.add_vec(rd);
        }
        SimdOp::LdSt1 {
            load,
            repeats,
            post_index,
            rt,
            rn,
            rm,
            ..
        } => {
            read.add_gpr_sp(rn);
            if post_index {
                write.add_gpr_sp(rn);
                if rm < 31 {
                    read.add_gpr(rm);
                }
            }
            for i in 0..repeats {
                let r = (rt + i) & 31;
                if load {
                    write.add_vec(r);
                } else {
                    read.add_vec(r);
                }
            }
        }
        SimdOp::Ld1r {
            post_index,
            rt,
            rn,
            rm,
            ..
        } => {
            read.add_gpr_sp(rn);
            if post_index {
                write.add_gpr_sp(rn);
                if rm < 31 {
                    read.add_gpr(rm);
                }
            }
            write.add_vec(rt);
        }
    }
}

impl LiftEnv<'_, '_> {
    /// Emits a 128-bit vector constant of type `ty`.
    #[inline]
    pub(super) fn vconst_u128(&mut self, ty: Type, val: u128) -> Value {
        let bytes = val.to_le_bytes();
        let h = self
            .b
            .func
            .dfg
            .constants
            .insert(ConstantData::from(bytes.as_slice()));
        self.b.ins().vconst(ty, h)
    }

    /// Emits a zero vector of type `ty`.
    #[inline]
    pub(super) fn vzero(&mut self, ty: Type) -> Value {
        self.vconst_u128(ty, 0)
    }

    /// Bitcasts a 128-bit vector value to `ty` (no-op if already `ty`).
    #[inline]
    pub(super) fn vcast(&mut self, val: Value, ty: Type) -> Value {
        if self.b.func.dfg.value_type(val) == ty {
            val
        } else {
            self.b.ins().bitcast(ty, MemFlagsData::new(), val)
        }
    }

    /// Zeroes bits `[127:64]` of an `I8X16` vector (for `Q == 0` / 64-bit forms).
    #[inline]
    pub(super) fn vzero_high64(&mut self, val: Value) -> Value {
        let v64 = self.vcast(val, I64X2);
        let lo = self.b.ins().extractlane(v64, 0);
        let z = self.b.ins().scalar_to_vector(I64X2, lo);
        self.vcast(z, I8X16)
    }

    /// Masks result to low 64 bits when `!q`, otherwise returns `val` as `I8X16`.
    #[inline]
    fn finish_q(&mut self, val: Value, q: bool) -> Value {
        let v = self.vcast(val, I8X16);
        if q { v } else { self.vzero_high64(v) }
    }

    /// Emits a 16-byte Cranelift `shuffle(a, b, mask)` on `I8X16` values.
    #[inline]
    fn vshuffle(&mut self, a: Value, b: Value, mask: [u8; 16]) -> Value {
        let a = self.vcast(a, I8X16);
        let b = self.vcast(b, I8X16);
        let imm = self
            .b
            .func
            .dfg
            .immediates
            .push(ConstantData::from(mask.as_slice()));
        self.b.ins().shuffle(a, b, imm)
    }

    /// Places a 64-bit narrowed result `narrow_lo` into low (`!q`) or high (`q`)
    /// half of `rd` (matching `simd::narrowed`).
    fn emit_narrowed(&mut self, rd: u8, narrow_lo: Value, q: bool) -> Value {
        if !q {
            self.vzero_high64(narrow_lo)
        } else {
            let d = self.get_vec(rd);
            let d64 = self.vcast(d, I64X2);
            let n64 = self.vcast(narrow_lo, I64X2);
            let hi = self.b.ins().extractlane(n64, 0);
            let merged = self.b.ins().insertlane(d64, hi, 1);
            self.vcast(merged, I8X16)
        }
    }

    /// Lifts bit-exact `Insn::FpMoveGeneral`.
    pub(super) fn lift_fp_move_general(
        &mut self,
        to_general: bool,
        size: u8,
        high: bool,
        rd: u8,
        rn: u8,
    ) {
        let bits_mask = if size >= 3 {
            u64::MAX
        } else {
            (1u64 << (8u32 << size)) - 1
        };
        if to_general {
            let v = self.get_vec(rn);
            let v64 = self.vcast(v, I64X2);
            let lane_val = self.b.ins().extractlane(v64, if high { 1 } else { 0 });
            let out = if size >= 3 {
                lane_val
            } else {
                self.b.ins().band_imm_u(lane_val, bits_mask as i64)
            };
            self.set_reg(rd, out);
        } else {
            let src = self.get_reg(rn);
            if high {
                let d = self.get_vec(rd);
                let d64 = self.vcast(d, I64X2);
                let res = self.b.ins().insertlane(d64, src, 1);
                let res_v = self.vcast(res, I8X16);
                self.set_vec(rd, res_v);
            } else {
                let masked = if size >= 3 {
                    src
                } else {
                    self.b.ins().band_imm_u(src, bits_mask as i64)
                };
                let v64 = self.b.ins().scalar_to_vector(I64X2, masked);
                let v = self.vcast(v64, I8X16);
                self.set_vec(rd, v);
            }
        }
    }

    /// Lifts bit-exact `Insn::FpImm`.
    pub(super) fn lift_fp_imm(&mut self, double: bool, rd: u8, imm8: u8) {
        let bits_val = fp::expand_immediate(imm8, double);
        let v = self.vconst_u128(I8X16, bits_val as u128);
        self.set_vec(rd, v);
    }

    /// Lifts bit-exact `Insn::FpUnary` (`Mov`, `Abs`, `Neg`).
    pub(super) fn lift_fp_unary_bitexact(&mut self, double: bool, op: FpUnary, rd: u8, rn: u8) {
        let src = self.get_vec(rn);
        let v64 = self.vcast(src, I64X2);
        let raw = self.b.ins().extractlane(v64, 0);
        let val = if double {
            raw
        } else {
            let lo32 = self.b.ins().ireduce(I32, raw);
            self.b.ins().uextend(I64, lo32)
        };
        let res = match op {
            FpUnary::Mov => val,
            FpUnary::Abs => {
                let mask = if double {
                    0x7fff_ffff_ffff_ffffu64 as i64
                } else {
                    0x7fff_ffffi64
                };
                self.b.ins().band_imm_u(val, mask)
            }
            FpUnary::Neg => {
                let sign = self.b.ins().iconst(
                    I64,
                    if double {
                        (1u64 << 63) as i64
                    } else {
                        (1u64 << 31) as i64
                    },
                );
                self.b.ins().bxor(val, sign)
            }
            _ => unreachable!("non-bitexact FpUnary"),
        };
        let out64 = self.b.ins().scalar_to_vector(I64X2, res);
        let out = self.vcast(out64, I8X16);
        self.set_vec(rd, out);
    }

    /// Lifts bit-exact `Insn::FpCondSelect`.
    pub(super) fn lift_fp_csel(&mut self, double: bool, rd: u8, rn: u8, rm: u8, cond: u8) {
        let taken = self.eval_cond(cond);
        let vn = self.get_vec(rn);
        let vm = self.get_vec(rm);
        let n64 = self.vcast(vn, I64X2);
        let m64 = self.vcast(vm, I64X2);
        let a = self.b.ins().extractlane(n64, 0);
        let b = self.b.ins().extractlane(m64, 0);
        let chosen = self.b.ins().select(taken, a, b);
        let trimmed = if double {
            chosen
        } else {
            let lo32 = self.b.ins().ireduce(I32, chosen);
            self.b.ins().uextend(I64, lo32)
        };
        let out64 = self.b.ins().scalar_to_vector(I64X2, trimmed);
        let out = self.vcast(out64, I8X16);
        self.set_vec(rd, out);
    }

    /// Lifts any `SimdOp` decoded by [`decode_lifted`].
    pub(super) fn lift_simd(&mut self, op: SimdOp, pos: InsnPos) {
        match op {
            SimdOp::Bitwise {
                q,
                u,
                size,
                rd,
                rn,
                rm,
            } => {
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let res = match (u, size) {
                    (false, 0) => self.b.ins().band(a, b),
                    (false, 1) => self.b.ins().band_not(a, b),
                    (false, 2) => self.b.ins().bor(a, b),
                    (false, _) => {
                        let nb = self.b.ins().bnot(b);
                        self.b.ins().bor(a, nb)
                    }
                    (true, 0) => self.b.ins().bxor(a, b),
                    (true, 1) => {
                        // BSL: d ? a : b
                        let d = self.get_vec(rd);
                        self.b.ins().bitselect(d, a, b)
                    }
                    (true, 2) => {
                        // BIT: b ? a : d
                        let d = self.get_vec(rd);
                        self.b.ins().bitselect(b, a, d)
                    }
                    (true, _) => {
                        // BIF: b ? d : a
                        let d = self.get_vec(rd);
                        self.b.ins().bitselect(b, d, a)
                    }
                };
                let out = self.finish_q(res, q);
                self.set_vec(rd, out);
            }
            SimdOp::Int3Same {
                q,
                u,
                scalar,
                size,
                opcode,
                rd,
                rn,
                rm,
            } => {
                let ty = vec_type(size);
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let av = self.vcast(a, ty);
                let bv = self.vcast(b, ty);
                let res = match opcode {
                    // CMGT / CMHI
                    0b00110 => {
                        let cc = if u {
                            IntCC::UnsignedGreaterThan
                        } else {
                            IntCC::SignedGreaterThan
                        };
                        self.b.ins().icmp(cc, av, bv)
                    }
                    // CMGE / CMHS
                    0b00111 => {
                        let cc = if u {
                            IntCC::UnsignedGreaterThanOrEqual
                        } else {
                            IntCC::SignedGreaterThanOrEqual
                        };
                        self.b.ins().icmp(cc, av, bv)
                    }
                    // SMAX / UMAX
                    0b01100 => {
                        if u {
                            self.b.ins().umax(av, bv)
                        } else {
                            self.b.ins().smax(av, bv)
                        }
                    }
                    // SMIN / UMIN
                    0b01101 => {
                        if u {
                            self.b.ins().umin(av, bv)
                        } else {
                            self.b.ins().smin(av, bv)
                        }
                    }
                    // ADD / SUB
                    0b10000 => {
                        if u {
                            self.b.ins().isub(av, bv)
                        } else {
                            self.b.ins().iadd(av, bv)
                        }
                    }
                    // CMEQ / CMTST
                    0b10001 => {
                        if u {
                            self.b.ins().icmp(IntCC::Equal, av, bv)
                        } else {
                            let and = self.b.ins().band(av, bv);
                            let z = self.vzero(ty);
                            self.b.ins().icmp(IntCC::NotEqual, and, z)
                        }
                    }
                    // MLA / MLS
                    0b10010 => {
                        let d = self.get_vec(rd);
                        let dv = self.vcast(d, ty);
                        let prod = self.b.ins().imul(av, bv);
                        if u {
                            self.b.ins().isub(dv, prod)
                        } else {
                            self.b.ins().iadd(dv, prod)
                        }
                    }
                    // MUL
                    0b10011 => self.b.ins().imul(av, bv),
                    // SMAXP/UMAXP (10100), SMINP/UMINP (10101), ADDP (10111)
                    0b10100 | 0b10101 | 0b10111 => {
                        let (even_mask, odd_mask) = pairwise_masks(size, q);
                        let evens = self.vshuffle(a, b, even_mask);
                        let odds = self.vshuffle(a, b, odd_mask);
                        let ev = self.vcast(evens, ty);
                        let od = self.vcast(odds, ty);
                        match (opcode, u) {
                            (0b10100, false) => self.b.ins().smax(ev, od),
                            (0b10100, true) => self.b.ins().umax(ev, od),
                            (0b10101, false) => self.b.ins().smin(ev, od),
                            (0b10101, true) => self.b.ins().umin(ev, od),
                            _ => self.b.ins().iadd(ev, od),
                        }
                    }
                    _ => unreachable!("non-lifted Int3Same opcode"),
                };
                let out = self.finish_q(res, q && !scalar);
                self.set_vec(rd, out);
            }
            SimdOp::Int2Reg {
                q,
                u,
                scalar,
                size,
                opcode,
                rd,
                rn,
            } => {
                let a = self.get_vec(rn);
                let ty = vec_type(size);
                let out = match opcode {
                    // REV64 / REV32 / REV16
                    0b00000 | 0b00001 => {
                        let container = match (opcode, u) {
                            (0, false) => 3u8,
                            (0, true) => 2u8,
                            _ => 1u8,
                        };
                        let mask = rev_mask(size, container);
                        let r = self.vshuffle(a, a, mask);
                        self.finish_q(r, q)
                    }
                    // CNT / NOT
                    0b00101 => {
                        let r = if u {
                            self.b.ins().bnot(a)
                        } else {
                            self.b.ins().popcnt(a)
                        };
                        self.finish_q(r, q)
                    }
                    // CMGT/CMGE/CMEQ/CMLE/CMLT #0
                    0b01000..=0b01010 => {
                        let av = self.vcast(a, ty);
                        let z = self.vzero(ty);
                        let cc = match (opcode, u) {
                            (0b01000, false) => IntCC::SignedGreaterThan,
                            (0b01000, true) => IntCC::SignedGreaterThanOrEqual,
                            (0b01001, false) => IntCC::Equal,
                            (0b01001, true) => IntCC::SignedLessThanOrEqual,
                            _ => IntCC::SignedLessThan,
                        };
                        let r = self.b.ins().icmp(cc, av, z);
                        self.finish_q(r, q && !scalar)
                    }
                    // ABS / NEG
                    0b01011 => {
                        let av = self.vcast(a, ty);
                        let r = if u {
                            self.b.ins().ineg(av)
                        } else if size < 3 {
                            self.b.ins().iabs(av)
                        } else {
                            // 64-bit ABS: sign = a >> 63; (a ^ sign) - sign
                            let s63 = self.b.ins().iconst(I32, 63);
                            let sign = self.b.ins().sshr(av, s63);
                            let x = self.b.ins().bxor(av, sign);
                            self.b.ins().isub(x, sign)
                        };
                        self.finish_q(r, q && !scalar)
                    }
                    // XTN / XTN2
                    0b10010 => {
                        let mask = xtn_mask(size);
                        let narrow = self.vshuffle(a, a, mask);
                        self.emit_narrowed(rd, narrow, q)
                    }
                    // SHLL: widen half(a, q) and shift left by lane width (8 << size).
                    0b10011 => {
                        let av = self.vcast(a, ty);
                        let widened = if q {
                            self.b.ins().uwiden_high(av)
                        } else {
                            self.b.ins().uwiden_low(av)
                        };
                        let sh = self.b.ins().iconst(I32, (8u32 << size) as i64);
                        let r = self.b.ins().ishl(widened, sh);
                        self.vcast(r, I8X16)
                    }
                    _ => unreachable!("non-lifted Int2Reg opcode"),
                };
                self.set_vec(rd, out);
            }
            SimdOp::Copy {
                q,
                op,
                scalar,
                size,
                index,
                imm4,
                rd,
                rn,
            } => {
                let ty = vec_type(size);
                if scalar {
                    // DUP scalar element into lane 0, zero upper bits.
                    let a = self.get_vec(rn);
                    let av = self.vcast(a, ty);
                    let elem = self.b.ins().extractlane(av, index);
                    let elem64 = if size == 3 {
                        elem
                    } else {
                        self.b.ins().uextend(I64, elem)
                    };
                    let v64 = self.b.ins().scalar_to_vector(I64X2, elem64);
                    let out = self.vcast(v64, I8X16);
                    self.set_vec(rd, out);
                } else if op {
                    // INS Vd[index], Vn[imm4 >> size]
                    let src_idx = imm4 >> size;
                    let a = self.get_vec(rn);
                    let av = self.vcast(a, ty);
                    let elem = self.b.ins().extractlane(av, src_idx);
                    let d = self.get_vec(rd);
                    let dv = self.vcast(d, ty);
                    let merged = self.b.ins().insertlane(dv, elem, index);
                    let out = self.vcast(merged, I8X16);
                    self.set_vec(rd, out);
                } else {
                    match imm4 {
                        // DUP Vd, Vn[index]
                        0b0000 => {
                            let a = self.get_vec(rn);
                            let av = self.vcast(a, ty);
                            let elem = self.b.ins().extractlane(av, index);
                            let sp = self.b.ins().splat(ty, elem);
                            let out = self.finish_q(sp, q);
                            self.set_vec(rd, out);
                        }
                        // DUP Vd, Rn
                        0b0001 => {
                            let g = self.get_reg(rn);
                            let elem = match size {
                                0 => self.b.ins().ireduce(I8, g),
                                1 => self.b.ins().ireduce(I16, g),
                                2 => self.b.ins().ireduce(I32, g),
                                _ => g,
                            };
                            let sp = self.b.ins().splat(ty, elem);
                            let out = self.finish_q(sp, q);
                            self.set_vec(rd, out);
                        }
                        // INS Vd[index], Rn
                        0b0011 => {
                            let g = self.get_reg(rn);
                            let elem = match size {
                                0 => self.b.ins().ireduce(I8, g),
                                1 => self.b.ins().ireduce(I16, g),
                                2 => self.b.ins().ireduce(I32, g),
                                _ => g,
                            };
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            let merged = self.b.ins().insertlane(dv, elem, index);
                            let out = self.vcast(merged, I8X16);
                            self.set_vec(rd, out);
                        }
                        // SMOV Rd, Vn[index]
                        0b0101 => {
                            let a = self.get_vec(rn);
                            let av = self.vcast(a, ty);
                            let elem = self.b.ins().extractlane(av, index);
                            let val = if q {
                                self.b.ins().sextend(I64, elem)
                            } else {
                                let s32 = self.b.ins().sextend(I32, elem);
                                self.b.ins().uextend(I64, s32)
                            };
                            self.set_reg(rd, val);
                        }
                        // UMOV Rd, Vn[index]
                        _ => {
                            let a = self.get_vec(rn);
                            let av = self.vcast(a, ty);
                            let elem = self.b.ins().extractlane(av, index);
                            let val = if size == 3 {
                                elem
                            } else {
                                self.b.ins().uextend(I64, elem)
                            };
                            self.set_reg(rd, val);
                        }
                    }
                }
            }
            SimdOp::Imm { q, kind, value, rd } => {
                let c = self.vconst_u128(I8X16, value);
                let out = match kind {
                    ImmKind::Mov => c,
                    ImmKind::Orr => {
                        let d = self.get_vec(rd);
                        let r = self.b.ins().bor(d, c);
                        self.finish_q(r, q)
                    }
                    ImmKind::Bic => {
                        let d = self.get_vec(rd);
                        let r = self.b.ins().band_not(d, c);
                        self.finish_q(r, q)
                    }
                };
                self.set_vec(rd, out);
            }
            SimdOp::ShiftImm {
                q,
                u,
                scalar,
                size,
                opcode,
                amount,
                rd,
                rn,
            } => {
                let width = 8u32 << size;
                let right = 2 * width - amount as u32;
                let left = amount as u32 - width;
                let a = self.get_vec(rn);
                let ty = vec_type(size);
                let out = match opcode {
                    // SSHR, USHR, SSRA, USRA
                    0b00000 | 0b00010 => {
                        let av = self.vcast(a, ty);
                        let shifted = self.emit_vec_shr(av, ty, width, right, u);
                        let r = if opcode == 0b00010 {
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            self.b.ins().iadd(dv, shifted)
                        } else {
                            shifted
                        };
                        self.finish_q(r, q && !scalar)
                    }
                    // SRI
                    0b01000 => {
                        let av = self.vcast(a, ty);
                        let d = self.get_vec(rd);
                        let dv = self.vcast(d, ty);
                        let shifted = self.emit_vec_shr(av, ty, width, right, true);
                        let lane_keep = if right == width {
                            0u64
                        } else {
                            (u64::MAX >> (64 - width)) >> right
                        };
                        let keep_mask = self.vconst_u128(ty, splat_lane_mask(size, lane_keep));
                        let r = self.b.ins().bitselect(keep_mask, shifted, dv);
                        self.finish_q(r, q && !scalar)
                    }
                    // SHL / SLI
                    0b01010 => {
                        let av = self.vcast(a, ty);
                        let shifted = if left == 0 {
                            av
                        } else {
                            let sh = self.b.ins().iconst(I32, left as i64);
                            self.b.ins().ishl(av, sh)
                        };
                        let r = if u {
                            // SLI: insert shifted bits into top (width - left) bits of d
                            let d = self.get_vec(rd);
                            let dv = self.vcast(d, ty);
                            let lane_mask = (u64::MAX >> (64 - width)) << left;
                            let keep_mask = self.vconst_u128(ty, splat_lane_mask(size, lane_mask));
                            self.b.ins().bitselect(keep_mask, shifted, dv)
                        } else {
                            shifted
                        };
                        self.finish_q(r, q && !scalar)
                    }
                    // SHRN / SHRN2
                    0b10000 => {
                        let wide_ty = vec_type(size + 1);
                        let av = self.vcast(a, wide_ty);
                        let sh = self.b.ins().iconst(I32, right as i64);
                        let shifted = self.b.ins().ushr(av, sh);
                        let mask = xtn_mask(size);
                        let narrow = self.vshuffle(shifted, shifted, mask);
                        self.emit_narrowed(rd, narrow, q)
                    }
                    // SSHLL / USHLL
                    0b10100 => {
                        let av = self.vcast(a, ty);
                        let widened = match (u, q) {
                            (false, false) => self.b.ins().swiden_low(av),
                            (false, true) => self.b.ins().swiden_high(av),
                            (true, false) => self.b.ins().uwiden_low(av),
                            (true, true) => self.b.ins().uwiden_high(av),
                        };
                        let r = if left == 0 {
                            widened
                        } else {
                            let sh = self.b.ins().iconst(I32, left as i64);
                            self.b.ins().ishl(widened, sh)
                        };
                        self.vcast(r, I8X16)
                    }
                    _ => unreachable!("non-lifted ShiftImm opcode"),
                };
                self.set_vec(rd, out);
            }
            SimdOp::Ext { q, pos, rd, rn, rm } => {
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let count = if q { 16usize } else { 8usize };
                let mut mask = [0u8; 16];
                for (i, slot) in mask.iter_mut().enumerate().take(count) {
                    let j = i + pos as usize;
                    *slot = if j < count {
                        j as u8
                    } else {
                        (16 + (j - count)) as u8
                    };
                }
                let r = self.vshuffle(a, b, mask);
                let out = self.finish_q(r, q);
                self.set_vec(rd, out);
            }
            SimdOp::Permute {
                q,
                size,
                opcode,
                rd,
                rn,
                rm,
            } => {
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let mask = permute_mask(size, q, opcode);
                let r = self.vshuffle(a, b, mask);
                let out = self.finish_q(r, q);
                self.set_vec(rd, out);
            }
            SimdOp::Table1 {
                q,
                extend,
                rd,
                rn,
                rm,
            } => {
                let table = self.get_vec(rn);
                let indices = self.get_vec(rm);
                // x86 `pshufb` (Cranelift `swizzle`) only zeroes when bit 7 is set, whereas
                // ARM `TBL` zeroes (or preserves `d` for `TBX`) for any index >= 16.
                let limit = self.vconst_u128(I8X16, splat_lane_mask(0, 16));
                let in_range = self.b.ins().icmp(IntCC::UnsignedLessThan, indices, limit);
                let looked = self.b.ins().swizzle(table, indices);
                let r = if extend {
                    let d = self.get_vec(rd);
                    self.b.ins().bitselect(in_range, looked, d)
                } else {
                    self.b.ins().band(looked, in_range)
                };
                let out = self.finish_q(r, q);
                self.set_vec(rd, out);
            }
            SimdOp::Across {
                q,
                u,
                size,
                opcode,
                rd,
                rn,
            } => {
                let a = self.get_vec(rn);
                let ty = vec_type(size);
                let nbytes = if q { 16usize } else { 8usize };
                let lane_bytes = 1usize << size;
                let mut cur = self.vcast(a, ty);
                let mut half = nbytes / 2;
                while half >= lane_bytes {
                    let mut mask = [0u8; 16];
                    for (i, slot) in mask.iter_mut().enumerate().take(half) {
                        *slot = (i + half) as u8;
                    }
                    let hi = self.vshuffle(cur, cur, mask);
                    let hiv = self.vcast(hi, ty);
                    cur = match (opcode, u) {
                        (0b01010, false) => self.b.ins().smax(cur, hiv),
                        (0b01010, true) => self.b.ins().umax(cur, hiv),
                        (0b11010, false) => self.b.ins().smin(cur, hiv),
                        (0b11010, true) => self.b.ins().umin(cur, hiv),
                        _ => self.b.ins().iadd(cur, hiv),
                    };
                    half /= 2;
                }
                let lane0 = self.b.ins().extractlane(cur, 0);
                let lane64 = self.b.ins().uextend(I64, lane0);
                let out64 = self.b.ins().scalar_to_vector(I64X2, lane64);
                let out = self.vcast(out64, I8X16);
                self.set_vec(rd, out);
            }
            SimdOp::ScalarAddp { rd, rn } => {
                let a = self.get_vec(rn);
                let a64 = self.vcast(a, I64X2);
                let lo = self.b.ins().extractlane(a64, 0);
                let hi = self.b.ins().extractlane(a64, 1);
                let sum = self.b.ins().iadd(lo, hi);
                let out64 = self.b.ins().scalar_to_vector(I64X2, sum);
                let out = self.vcast(out64, I8X16);
                self.set_vec(rd, out);
            }
            SimdOp::Int3Diff {
                q,
                u,
                size,
                opcode,
                rd,
                rn,
                rm,
            } => {
                let narrow_ty = vec_type(size);
                let wide_ty = vec_type(size + 1);
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let bw = self.widen_half(b, narrow_ty, u, q);
                let r = match opcode {
                    // ADDW / SUBW: `a` is already wide
                    0b0001 | 0b0011 => {
                        let aw = self.vcast(a, wide_ty);
                        if opcode == 0b0001 {
                            self.b.ins().iadd(aw, bw)
                        } else {
                            self.b.ins().isub(aw, bw)
                        }
                    }
                    // ADDL / SUBL
                    0b0000 | 0b0010 => {
                        let aw = self.widen_half(a, narrow_ty, u, q);
                        if opcode == 0b0000 {
                            self.b.ins().iadd(aw, bw)
                        } else {
                            self.b.ins().isub(aw, bw)
                        }
                    }
                    // SMULL/UMULL (12), SMLAL/UMLAL (8), SMLSL/UMLSL (10)
                    _ => {
                        let aw = self.widen_half(a, narrow_ty, u, q);
                        let prod = self.b.ins().imul(aw, bw);
                        match opcode {
                            0b1000 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().iadd(dv, prod)
                            }
                            0b1010 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().isub(dv, prod)
                            }
                            _ => prod,
                        }
                    }
                };
                let out = self.vcast(r, I8X16);
                self.set_vec(rd, out);
            }
            SimdOp::IndexedInt {
                q,
                u,
                size,
                opcode,
                index,
                rd,
                rn,
                rm,
            } => {
                let ty = vec_type(size);
                let a = self.get_vec(rn);
                let b = self.get_vec(rm);
                let bv = self.vcast(b, ty);
                let elem = self.b.ins().extractlane(bv, index);
                match opcode {
                    // MUL(0b1000), MLA(0b0000), MLS(0b0100)
                    0b0000 | 0b0100 | 0b1000 => {
                        let av = self.vcast(a, ty);
                        let sp = self.b.ins().splat(ty, elem);
                        let prod = self.b.ins().imul(av, sp);
                        let r = match opcode {
                            0b0000 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, ty);
                                self.b.ins().iadd(dv, prod)
                            }
                            0b0100 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, ty);
                                self.b.ins().isub(dv, prod)
                            }
                            _ => prod,
                        };
                        let out = self.finish_q(r, q);
                        self.set_vec(rd, out);
                    }
                    // SMULL/UMULL(0b1010), SMLAL/UMLAL(0b0010), SMLSL/UMLSL(0b0110)
                    _ => {
                        let wide_ty = vec_type(size + 1);
                        let aw = self.widen_half(a, ty, u, q);
                        let wide_elem = if size == 1 {
                            if u {
                                self.b.ins().uextend(I32, elem)
                            } else {
                                self.b.ins().sextend(I32, elem)
                            }
                        } else if u {
                            self.b.ins().uextend(I64, elem)
                        } else {
                            self.b.ins().sextend(I64, elem)
                        };
                        let bw = self.b.ins().splat(wide_ty, wide_elem);
                        let prod = self.b.ins().imul(aw, bw);
                        let r = match opcode {
                            0b0010 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().iadd(dv, prod)
                            }
                            0b0110 => {
                                let d = self.get_vec(rd);
                                let dv = self.vcast(d, wide_ty);
                                self.b.ins().isub(dv, prod)
                            }
                            _ => prod,
                        };
                        let out = self.vcast(r, I8X16);
                        self.set_vec(rd, out);
                    }
                }
            }
            SimdOp::LdSt1 {
                load,
                q,
                repeats,
                post_index,
                rt,
                rn,
                rm,
            } => {
                let va = self.emit_base(rn, pos);
                let elem_size: u8 = if q { 4 } else { 3 }; // 16 bytes or 8 bytes per reg
                let elem_bytes = 1i64 << elem_size;
                let total = (repeats as i64) * elem_bytes;
                let writeback = if post_index {
                    let wb = if rm == 31 {
                        self.b.ins().iadd_imm_s(va, total)
                    } else {
                        let step = self.get_reg(rm);
                        self.b.ins().iadd(va, step)
                    };
                    Some((rn, wb))
                } else {
                    None
                };
                let user = self.user();
                if repeats <= 2 {
                    if load {
                        match repeats {
                            1 => self.emit_vload(va, elem_size, rt, user, pos),
                            _ => self.emit_vload_pair(va, elem_size, rt, (rt + 1) & 31, pos),
                        }
                        if let Some((reg, wb)) = writeback {
                            self.set_reg_sp(reg, wb);
                        }
                    } else if repeats == 1 {
                        self.emit_vstore(va, elem_size, rt, user, writeback, pos);
                    } else {
                        self.emit_vstore_pair(va, elem_size, rt, (rt + 1) & 31, writeback, pos);
                    }
                } else {
                    // 3- or 4-register contiguous LD1/ST1: single inline TLB probe for the
                    // full 24..=64 byte span; on miss/cross-page/MMIO exit with EXIT_FALLBACK
                    // so T0 runs `simd::structure` with zero partial register or memory mutation.
                    let hit_blk = self.b.create_block();
                    self.b.append_block_param(hit_blk, I64);
                    let miss_blk = self.b.create_block();
                    self.b.set_cold_block(miss_blk);
                    let access = if load { Access::Read } else { Access::Write };
                    self.emit_tlb_probe(va, total, access, user, hit_blk, miss_blk);

                    self.b.switch_to_block(miss_blk);
                    let cur_pc = self.insn_pc(pos.idx);
                    self.emit_exit(cur_pc, pos.retired_before, EXIT_FALLBACK);

                    self.b.switch_to_block(hit_blk);
                    let host = self.b.block_params(hit_blk)[0];
                    let mem = MemFlagsData::trusted();
                    if load {
                        let mut vals = [va; 4];
                        for (i, slot) in vals.iter_mut().enumerate().take(repeats as usize) {
                            let off = (i as i32) * (elem_bytes as i32);
                            *slot = if q {
                                self.b.ins().load(I8X16, mem, host, off)
                            } else {
                                let lo = self.b.ins().load(I64, mem, host, off);
                                let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
                                self.vcast(v64, I8X16)
                            };
                        }
                        for (i, &val) in vals.iter().enumerate().take(repeats as usize) {
                            self.set_vec((rt + i as u8) & 31, val);
                        }
                    } else {
                        for i in 0..repeats as usize {
                            let off = (i as i32) * (elem_bytes as i32);
                            let v = self.get_vec((rt + i as u8) & 31);
                            if q {
                                self.b.ins().store(mem, v, host, off);
                            } else {
                                let v64 = self.vcast(v, I64X2);
                                let lo = self.b.ins().extractlane(v64, 0);
                                self.b.ins().store(mem, lo, host, off);
                            }
                        }
                    }
                    if let Some((reg, wb)) = writeback {
                        self.set_reg_sp(reg, wb);
                    }
                }
            }
            SimdOp::Ld1r {
                q,
                size,
                post_index,
                rt,
                rn,
                rm,
            } => {
                let va = self.emit_base(rn, pos);
                let elem_bytes = 1i64 << size;
                let user = self.user();
                let raw = self.emit_load_value(va, size, crate::cpu::decode::Data::Zero, user, pos);
                let ty = vec_type(size);
                let lane = match size {
                    0 => self.b.ins().ireduce(I8, raw),
                    1 => self.b.ins().ireduce(I16, raw),
                    2 => self.b.ins().ireduce(I32, raw),
                    _ => raw,
                };
                let sp = self.b.ins().splat(ty, lane);
                let out = self.finish_q(sp, q);
                self.set_vec(rt, out);
                if post_index {
                    let wb = if rm == 31 {
                        self.b.ins().iadd_imm_s(va, elem_bytes)
                    } else {
                        let step = self.get_reg(rm);
                        self.b.ins().iadd(va, step)
                    };
                    self.set_reg_sp(rn, wb);
                }
            }
        }
    }

    fn emit_vec_shr(
        &mut self,
        av: Value,
        ty: Type,
        width: u32,
        right: u32,
        unsigned: bool,
    ) -> Value {
        if right >= width {
            if unsigned {
                self.vzero(ty)
            } else {
                let sh = self.b.ins().iconst(I32, (width - 1) as i64);
                self.b.ins().sshr(av, sh)
            }
        } else {
            let sh = self.b.ins().iconst(I32, right as i64);
            if unsigned {
                self.b.ins().ushr(av, sh)
            } else {
                self.b.ins().sshr(av, sh)
            }
        }
    }

    fn widen_half(&mut self, v: Value, narrow_ty: Type, unsigned: bool, high: bool) -> Value {
        let nv = self.vcast(v, narrow_ty);
        match (unsigned, high) {
            (false, false) => self.b.ins().swiden_low(nv),
            (false, true) => self.b.ins().swiden_high(nv),
            (true, false) => self.b.ins().uwiden_low(nv),
            (true, true) => self.b.ins().uwiden_high(nv),
        }
    }
}

fn splat_lane_mask(size: u8, lane_val: u64) -> u128 {
    let width = 8u32 << size;
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let lane = lane_val & mask;
    let mut out = 0u128;
    for i in 0..(128 / width) {
        out |= (lane as u128) << (i * width);
    }
    out
}

/// Builds `(even_mask, odd_mask)` for pairwise ops (`ADDP`, `SMAXP`, `UMINP`, ...).
fn pairwise_masks(size: u8, q: bool) -> ([u8; 16], [u8; 16]) {
    let lane_bytes = 1usize << size;
    let count = (if q { 16 } else { 8 }) >> size;
    let half = count / 2;
    let mut evens = [0u8; 16];
    let mut odds = [0u8; 16];
    for i in 0..count {
        let base = if i < half { 0usize } else { 16usize };
        let pair_idx = i % half;
        let e_off = base + (2 * pair_idx) * lane_bytes;
        let o_off = base + (2 * pair_idx + 1) * lane_bytes;
        for b in 0..lane_bytes {
            evens[i * lane_bytes + b] = (e_off + b) as u8;
            odds[i * lane_bytes + b] = (o_off + b) as u8;
        }
    }
    (evens, odds)
}

/// Builds a 16-byte shuffle mask for `REV64`/`REV32`/`REV16`.
fn rev_mask(size: u8, container: u8) -> [u8; 16] {
    let lane_bytes = 1usize << size;
    let lanes = 16 / lane_bytes;
    let group = (1usize << (container - size)) - 1;
    let mut mask = [0u8; 16];
    for i in 0..lanes {
        let src_lane = i ^ group;
        for b in 0..lane_bytes {
            mask[i * lane_bytes + b] = (src_lane * lane_bytes + b) as u8;
        }
    }
    mask
}

/// Builds a 16-byte shuffle mask extracting the low byte/half/word of each
/// double-width lane into bytes `0..8` (for `XTN` and `SHRN`).
fn xtn_mask(size: u8) -> [u8; 16] {
    let lane_bytes = 1usize << size;
    let wide_bytes = lane_bytes * 2;
    let count = 8 / lane_bytes;
    let mut mask = [0u8; 16];
    for i in 0..count {
        for b in 0..lane_bytes {
            mask[i * lane_bytes + b] = (i * wide_bytes + b) as u8;
        }
    }
    mask
}

/// Builds a 16-byte shuffle mask for `UZP1`/`UZP2`, `TRN1`/`TRN2`, `ZIP1`/`ZIP2`.
fn permute_mask(size: u8, q: bool, opcode: u8) -> [u8; 16] {
    let lane_bytes = 1usize << size;
    let count = (if q { 16 } else { 8 }) >> size;
    let part = (opcode >> 2) as usize;
    let mut mask = [0u8; 16];
    for i in 0..count {
        let (from_b, src_lane) = match opcode & 3 {
            1 => {
                // UZP
                let j = 2 * i + part;
                if j < count {
                    (false, j)
                } else {
                    (true, j - count)
                }
            }
            2 => {
                // TRN
                (i & 1 != 0, (i & !1) | part)
            }
            _ => {
                // ZIP
                (i & 1 != 0, part * (count / 2) + i / 2)
            }
        };
        let base = if from_b { 16usize } else { 0usize };
        for b in 0..lane_bytes {
            mask[i * lane_bytes + b] = (base + src_lane * lane_bytes + b) as u8;
        }
    }
    mask
}
