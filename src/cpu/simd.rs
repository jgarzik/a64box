//! Advanced SIMD for ARMv8.0, organised by encoding class.
//!
//! Data-processing classes are pure functions of the register file: they
//! return the value to write or `Fault::Undefined`, and only then does
//! [`execute`] check that SIMD access is enabled and commit. That gives
//! unallocated encodings priority over the access trap, as the
//! architecture requires, without each class repeating the check.

use super::decode::{FpBinary, FpUnary, Round};
use super::{Cpu, Fault, fp};
use crate::board::Board;

/// FPSR cumulative saturation.
pub(crate) const QC: u32 = 1 << 27;

enum Out {
    Vector(u8, u128),
    General(u8, u64),
}

const UNDEFINED: Result<u128, Fault> = Err(Fault::Undefined);

fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

fn bit(word: u32, n: u32) -> bool {
    word >> n & 1 != 0
}

/// Mask of a lane of `1 << size` bytes.
fn mask(size: u8) -> u64 {
    u64::MAX >> (64 - (8u32 << size))
}

fn lane(v: u128, size: u8, i: usize) -> u64 {
    (v >> (i << (size + 3))) as u64 & mask(size)
}

fn signed(value: u64, size: u8) -> i64 {
    let unused = 64 - (8u32 << size);
    ((value << unused) as i64) >> unused
}

/// A lane as a mathematical integer.
fn int(value: u64, size: u8, unsigned: bool) -> i128 {
    if unsigned {
        value as i128
    } else {
        signed(value, size) as i128
    }
}

/// Builds a vector of `count` lanes, zero above them.
fn build(size: u8, count: usize, mut f: impl FnMut(usize) -> u64) -> u128 {
    (0..count).fold(0, |v, i| {
        v | ((f(i) & mask(size)) as u128) << (i << (size + 3))
    })
}

/// Applies `f(a_lane, d_lane)` to every lane of `a` and `d`.
fn map_lanes(
    size: u8,
    count: usize,
    a: u128,
    d: u128,
    mut f: impl FnMut(u64, u64) -> u64,
) -> Result<u128, Fault> {
    Ok(build(size, count, |i| {
        f(lane(a, size, i), lane(d, size, i))
    }))
}

/// Lanes in a 64-bit or 128-bit vector.
fn lanes(size: u8, q: bool) -> usize {
    (if q { 16 } else { 8 }) >> size
}

fn low(v: u128) -> u128 {
    v as u64 as u128
}

/// The half of a vector that a widening operation reads.
fn half(v: u128, upper: bool) -> u128 {
    if upper { v >> 64 } else { low(v) }
}

/// Places a narrowed result: the low half, or the high half over `d`.
fn narrowed(d: u128, value: u128, upper: bool) -> u128 {
    if upper {
        low(d) | value << 64
    } else {
        low(value)
    }
}

fn all(condition: bool) -> u64 {
    if condition { u64::MAX } else { 0 }
}

fn saturate(value: i128, size: u8, unsigned: bool, fpsr: &mut u32) -> u64 {
    let width = 8u32 << size;
    let (min, max) = if unsigned {
        (0, mask(size) as i128)
    } else {
        (-(1i128 << (width - 1)), (1i128 << (width - 1)) - 1)
    };
    if value < min || value > max {
        *fpsr |= QC;
    }
    value.clamp(min, max) as u64
}

/// The register shifts: left by a signed amount, right when negative.
fn shift(
    value: i128,
    size: u8,
    amount: i32,
    unsigned: bool,
    round: bool,
    sat: bool,
    fpsr: &mut u32,
) -> u64 {
    let width = 8i32 << size;
    if amount >= 0 {
        if !sat {
            return if amount >= width {
                0
            } else {
                (value << amount) as u64
            };
        }
        let shifted = match value {
            0 => 0,
            _ if amount >= 64 && value < 0 => i128::MIN,
            _ if amount >= 64 => i128::MAX,
            _ => value << amount,
        };
        return saturate(shifted, size, unsigned, fpsr);
    }
    let amount = -amount;
    if amount > 64 {
        return all(!round && value < 0);
    }
    let rounding = if round { 1i128 << (amount - 1) } else { 0 };
    ((value + rounding) >> amount) as u64
}

/// Carry-less multiplication of two bytes.
fn polynomial(a: u64, b: u64) -> u64 {
    (0..8)
        .filter(|i| b >> i & 1 != 0)
        .fold(0, |r, i| r ^ a << i)
}

fn doubling_high(x: i128, y: i128, size: u8, round: bool, fpsr: &mut u32) -> u64 {
    let width = 8u32 << size;
    let rounding = if round { 1i128 << (width - 1) } else { 0 };
    saturate((2 * x * y + rounding) >> width, size, false, fpsr)
}

/// Integer three-same operations on one lane.
fn integer(opcode: u32, u: bool, size: u8, a: u64, b: u64, d: u64, fpsr: &mut u32) -> u64 {
    let (x, y) = (int(a, size, u), int(b, size, u));
    let amount = b as i8 as i32;
    match opcode {
        0b00000 => ((x + y) >> 1) as u64,
        0b00001 => saturate(x + y, size, u, fpsr),
        0b00010 => ((x + y + 1) >> 1) as u64,
        0b00100 => ((x - y) >> 1) as u64,
        0b00101 => saturate(x - y, size, u, fpsr),
        0b00110 => all(x > y),
        0b00111 => all(x >= y),
        0b01000 => shift(x, size, amount, u, false, false, fpsr),
        0b01001 => shift(x, size, amount, u, false, true, fpsr),
        0b01010 => shift(x, size, amount, u, true, false, fpsr),
        0b01011 => shift(x, size, amount, u, true, true, fpsr),
        0b01100 => x.max(y) as u64,
        0b01101 => x.min(y) as u64,
        0b01110 => (x - y).unsigned_abs() as u64,
        0b01111 => d.wrapping_add((x - y).unsigned_abs() as u64),
        0b10000 if u => a.wrapping_sub(b),
        0b10000 => a.wrapping_add(b),
        0b10001 if u => all(a == b),
        0b10001 => all(a & b != 0),
        0b10010 if u => d.wrapping_sub(a.wrapping_mul(b)),
        0b10010 => d.wrapping_add(a.wrapping_mul(b)),
        0b10011 if u => polynomial(a, b),
        0b10011 => a.wrapping_mul(b),
        0b10110 => doubling_high(int(a, size, false), int(b, size, false), size, u, fpsr),
        _ => unreachable!("validated by the caller"),
    }
}

/// Widening operations on one lane; `d` is the wide destination lane.
fn long(opcode: u32, u: bool, size: u8, a: u64, b: u64, d: u64, fpsr: &mut u32) -> u64 {
    let (x, y) = (int(a, size, u), int(b, size, u));
    let wide = size + 1;
    let doubled = |fpsr: &mut u32| saturate(2 * x * y, wide, false, fpsr);
    let accumulate = |sign: i128, fpsr: &mut u32| {
        let product = int(doubled(fpsr), wide, false);
        saturate(int(d, wide, false) + sign * product, wide, false, fpsr)
    };
    match opcode {
        0b0000 => (x + y) as u64,
        0b0010 => (x - y) as u64,
        0b0101 => d.wrapping_add((x - y).unsigned_abs() as u64),
        0b0111 => (x - y).unsigned_abs() as u64,
        0b1000 => d.wrapping_add((x * y) as u64),
        0b1001 => accumulate(1, fpsr),
        0b1010 => d.wrapping_sub((x * y) as u64),
        0b1011 => accumulate(-1, fpsr),
        0b1100 => (x * y) as u64,
        0b1101 => doubled(fpsr),
        0b1110 => polynomial(a, b),
        _ => unreachable!("validated by the caller"),
    }
}

/// Floating-point comparison: 0 equal, 1 greater or equal, 2 greater.
fn compare(kind: u32, a: u64, b: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let flags = fp::compare(a, b, double, kind != 0, fpcr, fpsr);
    all(match kind {
        0 => flags == 0b0110,
        1 => flags == 0b0110 || flags == 0b0010,
        _ => flags == 0b0010,
    })
}

/// State a data-processing class may read.
struct Env<'a> {
    cpu: &'a Cpu,
    fpsr: u32,
}

impl Env<'_> {
    fn v(&self, r: u32) -> u128 {
        self.cpu.v[r as usize & 31]
    }

    /// Applies a floating-point lane operation with FPCR and FPSR.
    fn float(
        &mut self,
        double: bool,
        count: usize,
        mut f: impl FnMut(usize, u32, &mut u32) -> u64,
    ) -> u128 {
        let fpcr = self.cpu.fpcr;
        build(2 + double as u8, count, |i| f(i, fpcr, &mut self.fpsr))
    }

    fn three_same(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u) = (bit(word, 30), bit(word, 29));
        let (size, opcode) = (bits(word, 22, 2) as u8, bits(word, 11, 5));
        let (a, b, d) = (self.v(word >> 5), self.v(word >> 16), self.v(word));
        if opcode >= 0b11000 {
            return self.float_three_same(word, scalar);
        }
        if opcode == 0b00011 {
            if scalar {
                return UNDEFINED;
            }
            let result = match (u, size) {
                (false, 0) => a & b,
                (false, 1) => a & !b,
                (false, 2) => a | b,
                (false, _) => a | !b,
                (true, 0) => a ^ b,
                (true, 1) => d & a | !d & b,
                (true, 2) => d & !b | a & b,
                (true, _) => d & b | a & !b,
            };
            return Ok(if q { result } else { low(result) });
        }
        let valid = match opcode {
            0b00001 | 0b00101 | 0b01001 | 0b01011 => true,
            0b00110 | 0b00111 | 0b01000 | 0b01010 | 0b10000 | 0b10001 => !scalar || size == 3,
            0b10111 => !u && !scalar,
            0b10110 => size == 1 || size == 2,
            0b10011 => !scalar && size < 3 && (!u || size == 0),
            0b00000 | 0b00010 | 0b00100 | 0b01100..=0b01111 | 0b10010 | 0b10100 | 0b10101 => {
                !scalar && size < 3
            }
            _ => false,
        };
        if !valid || !scalar && size == 3 && !q {
            return UNDEFINED;
        }
        let count = if scalar { 1 } else { lanes(size, q) };
        if matches!(opcode, 0b10100 | 0b10101 | 0b10111) {
            // Pairwise over the concatenation of both operands.
            return Ok(build(size, count, |i| {
                let source = if i < count / 2 { a } else { b };
                let first = 2 * (i % (count / 2));
                let (x, y) = (lane(source, size, first), lane(source, size, first + 1));
                match opcode {
                    0b10100 => int(x, size, u).max(int(y, size, u)) as u64,
                    0b10101 => int(x, size, u).min(int(y, size, u)) as u64,
                    _ => x.wrapping_add(y),
                }
            }));
        }
        Ok(build(size, count, |i| {
            let (x, y, z) = (lane(a, size, i), lane(b, size, i), lane(d, size, i));
            integer(opcode, u, size, x, y, z, &mut self.fpsr)
        }))
    }

    fn float_three_same(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u, minus) = (bit(word, 30), bit(word, 29), bit(word, 23));
        let double = bit(word, 22);
        let opcode = bits(word, 11, 3);
        let (a, b, d) = (self.v(word >> 5), self.v(word >> 16), self.v(word));
        let key = (u, minus, opcode);
        let valid = if scalar {
            matches!(
                key,
                (false, false, 3 | 4 | 7)
                    | (false, true, 7)
                    | (true, false, 4 | 5)
                    | (true, true, 2 | 4 | 5)
            )
        } else {
            (q || !double)
                && matches!(
                    key,
                    (false, false, 0..=4 | 6 | 7)
                        | (false, true, 0..=2 | 6 | 7)
                        | (true, false, 0 | 2..=7)
                        | (true, true, 0 | 2 | 4..=6)
                )
        };
        if !valid {
            return UNDEFINED;
        }
        let size = 2 + double as u8;
        let count = if scalar { 1 } else { lanes(size, q) };
        let sign = 1u64 << (mask(size).count_ones() - 1);
        let pairwise = u && matches!(opcode, 0 | 6) || key == (true, false, 2);
        Ok(self.float(double, count, |i, fpcr, fpsr| {
            let (x, y) = if pairwise {
                let source = if i < count / 2 { a } else { b };
                let first = 2 * (i % (count / 2));
                (lane(source, size, first), lane(source, size, first + 1))
            } else {
                (lane(a, size, i), lane(b, size, i))
            };
            let z = lane(d, size, i);
            let op = |op, fpsr: &mut u32| fp::binary(op, x, y, double, fpcr, fpsr);
            match key {
                (_, false, 0) => op(FpBinary::MaxNum, fpsr),
                (_, true, 0) => op(FpBinary::MinNum, fpsr),
                (false, false, 1) => fp::mul_add(z, x, y, double, fpcr, fpsr),
                (false, true, 1) => fp::mul_add(z, x ^ sign, y, double, fpcr, fpsr),
                (_, false, 2) => op(FpBinary::Add, fpsr),
                (false, true, 2) => op(FpBinary::Sub, fpsr),
                (true, true, 2) => op(FpBinary::Sub, fpsr) & !sign,
                (false, _, 3) => fp::mul_extended(x, y, double, fpcr, fpsr),
                (true, _, 3) => op(FpBinary::Mul, fpsr),
                (false, _, 4) => compare(0, x, y, double, fpcr, fpsr),
                (true, false, 4) => compare(1, x, y, double, fpcr, fpsr),
                (true, true, 4) => compare(2, x, y, double, fpcr, fpsr),
                (_, _, 5) => compare(1 + minus as u32, x & !sign, y & !sign, double, fpcr, fpsr),
                (_, false, 6) => op(FpBinary::Max, fpsr),
                (_, true, 6) => op(FpBinary::Min, fpsr),
                (false, false, _) => fp::recip_step(x, y, double, fpcr, fpsr),
                (false, true, _) => fp::rsqrt_step(x, y, double, fpcr, fpsr),
                (true, _, _) => op(FpBinary::Div, fpsr),
            }
        }))
    }

    fn three_different(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u) = (bit(word, 30), bit(word, 29));
        let (size, opcode) = (bits(word, 22, 2) as u8, bits(word, 12, 4));
        let (a, b, d) = (self.v(word >> 5), self.v(word >> 16), self.v(word));
        let saturating = matches!(opcode, 0b1001 | 0b1011 | 0b1101);
        let valid = size < 3
            && match opcode {
                0b1111 => false,
                0b1110 => !u && size == 0,
                _ if saturating => !u && size != 0,
                _ => true,
            }
            && (!scalar || saturating);
        if !valid {
            return UNDEFINED;
        }
        let wide = size + 1;
        let count = if scalar { 1 } else { 8 >> size };
        let upper = q && !scalar;
        Ok(match opcode {
            // Wide: a full-width first operand.
            0b0001 | 0b0011 => build(wide, count, |i| {
                let y = int(lane(half(b, upper), size, i), size, u) as u64;
                let x = lane(a, wide, i);
                if opcode == 1 {
                    x.wrapping_add(y)
                } else {
                    x.wrapping_sub(y)
                }
            }),
            // Narrowing high half, optionally rounded.
            0b0100 | 0b0110 => {
                let width = 8u32 << size;
                let value = build(size, count, |i| {
                    let (x, y) = (lane(a, wide, i), lane(b, wide, i));
                    let sum = if opcode == 4 {
                        x.wrapping_add(y)
                    } else {
                        x.wrapping_sub(y)
                    };
                    sum.wrapping_add((u as u64) << (width - 1)) >> width
                });
                narrowed(d, value, q)
            }
            _ => build(wide, count, |i| {
                let (x, y) = (lane(half(a, upper), size, i), lane(half(b, upper), size, i));
                long(opcode, u, size, x, y, lane(d, wide, i), &mut self.fpsr)
            }),
        })
    }

    fn two_register(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u) = (bit(word, 30), bit(word, 29));
        let (size, opcode) = (bits(word, 22, 2) as u8, bits(word, 12, 5));
        let (a, d) = (self.v(word >> 5), self.v(word));
        let count = if scalar { 1 } else { lanes(size, q) };
        let whole = |v: u128| if q { v } else { low(v) };
        let fits = scalar || size < 3 || q;
        // Scalar forms of the compare, absolute and negate group are 64-bit.
        let compare_form = if scalar { size == 3 } else { fits };
        let wide = size + 1;
        match opcode {
            // REV64, REV32, REV16: reverse lanes within each container.
            0b00000 | 0b00001 if !scalar => {
                let container = match (opcode, u) {
                    (0, false) => 3,
                    (0, true) => 2,
                    (_, false) => 1,
                    _ => return UNDEFINED,
                };
                if size >= container {
                    return UNDEFINED;
                }
                let group = (1usize << (container - size)) - 1;
                Ok(build(size, count, |i| lane(a, size, i ^ group)))
            }
            // SADDLP, UADDLP, SADALP, UADALP.
            0b00010 | 0b00110 if !scalar && size < 3 => Ok(build(wide, count / 2, |i| {
                let sum =
                    int(lane(a, size, 2 * i), size, u) + int(lane(a, size, 2 * i + 1), size, u);
                let base = if opcode == 6 { lane(d, wide, i) } else { 0 };
                base.wrapping_add(sum as u64)
            })),
            // SUQADD, USQADD.
            0b00011 if fits => map_lanes(size, count, a, d, |x, z| {
                saturate(int(z, size, u) + int(x, size, !u), size, u, &mut self.fpsr)
            }),
            // CLS, CLZ.
            0b00100 if !scalar && size < 3 => map_lanes(size, count, a, d, |x, _| {
                let unused = 64 - (8u32 << size);
                if u {
                    (x << unused | 1 << (unused - 1)).leading_zeros() as u64
                } else {
                    let folded = (x ^ x << 1) << unused | 1 << unused;
                    folded.leading_zeros() as u64
                }
            }),
            // CNT, NOT, RBIT.
            0b00101 if !scalar => match (u, size) {
                (false, 0) => map_lanes(size, count, a, d, |x, _| x.count_ones() as u64),
                (true, 0) => Ok(whole(!a)),
                (true, 1) => Ok(build(0, lanes(0, q), |i| {
                    (lane(a, 0, i) as u8).reverse_bits() as u64
                })),
                _ => UNDEFINED,
            },
            // SQABS, SQNEG.
            0b00111 if fits => map_lanes(size, count, a, d, |x, _| {
                let x = int(x, size, false);
                saturate(if u { -x } else { x.abs() }, size, false, &mut self.fpsr)
            }),
            // CMGT, CMGE, CMEQ, CMLE, CMLT against zero; ABS, NEG.
            0b01000 if compare_form => map_lanes(size, count, a, d, |x, _| {
                let x = signed(x, size);
                all(if u { x >= 0 } else { x > 0 })
            }),
            0b01001 if compare_form => map_lanes(size, count, a, d, |x, _| {
                let x = signed(x, size);
                all(if u { x <= 0 } else { x == 0 })
            }),
            0b01010 if compare_form && !u => {
                map_lanes(size, count, a, d, |x, _| all(signed(x, size) < 0))
            }
            0b01011 if compare_form => map_lanes(size, count, a, d, |x, _| {
                let x = signed(x, size);
                (if u {
                    x.wrapping_neg()
                } else {
                    x.wrapping_abs()
                }) as u64
            }),
            // XTN, SQXTUN, SQXTN, UQXTN.
            0b10010 | 0b10100 if size < 3 && (!scalar || u || opcode == 0b10100) => {
                let count = if scalar { 1 } else { 8 >> size };
                let value = build(size, count, |i| {
                    let x = lane(a, wide, i);
                    match (opcode, u) {
                        (0b10010, false) => x,
                        (0b10010, true) => {
                            saturate(int(x, wide, false), size, true, &mut self.fpsr)
                        }
                        _ => saturate(int(x, wide, u), size, u, &mut self.fpsr),
                    }
                });
                Ok(if scalar { value } else { narrowed(d, value, q) })
            }
            // SHLL: widen and shift left by the lane width.
            0b10011 if !scalar && u && size < 3 => Ok(build(wide, 8 >> size, |i| {
                lane(half(a, q), size, i) << (8 << size)
            })),
            _ => self.float_two_register(word, scalar),
        }
    }

    fn float_two_register(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u, high) = (bit(word, 30), bit(word, 29), bit(word, 23));
        let double = bit(word, 22);
        let opcode = bits(word, 12, 5);
        let (a, d) = (self.v(word >> 5), self.v(word));
        let size = 2 + double as u8;
        let count = if scalar { 1 } else { lanes(size, q) };
        let sign = 1u64 << (mask(size).count_ones() - 1);
        let width = 8u32 << size;
        let fits = scalar || q || !double;
        let key = (high, opcode, u);
        match key {
            // FCVTN: narrow to the next precision down.
            (false, 0b10110, false) if !scalar => {
                let value = self.float(false, 4 >> double as u8, |i, fpcr, fpsr| {
                    fp::convert(lane(a, size, i), size, size - 1, fpcr, fpsr)
                });
                // Half-precision results occupy 16-bit lanes.
                let value = if double {
                    value
                } else {
                    build(1, 4, |i| lane(value, 2, i))
                };
                Ok(narrowed(d, value, q))
            }
            // FCVTXN: double to single, rounding to odd.
            (false, 0b10110, true) if double => {
                let count = if scalar { 1 } else { 2 };
                let value = self.float(false, count, |i, fpcr, fpsr| {
                    fp::convert_odd(lane(a, 3, i), fpcr, fpsr)
                });
                Ok(if scalar { value } else { narrowed(d, value, q) })
            }
            // FCVTL: widen from the next precision down.
            (false, 0b10111, false) if !scalar => {
                let source = half(a, q);
                Ok(self.float(double, 4 >> double as u8, |i, fpcr, fpsr| {
                    fp::convert(lane(source, size - 1, i), size - 1, size, fpcr, fpsr)
                }))
            }
            // FRINTN, FRINTA, FRINTM, FRINTX, FRINTP, FRINTZ, FRINTI.
            (_, 0b11000 | 0b11001, _) if !scalar && fits && key != (true, 0b11000, true) => {
                let op = match key {
                    (false, 0b11000, false) => FpUnary::RoundN,
                    (false, 0b11000, true) => FpUnary::RoundA,
                    (false, _, false) => FpUnary::RoundM,
                    (false, _, true) => FpUnary::RoundX,
                    (true, 0b11000, _) => FpUnary::RoundP,
                    (true, _, false) => FpUnary::RoundZ,
                    (true, _, true) => FpUnary::RoundI,
                };
                Ok(self.float(double, count, |i, fpcr, fpsr| {
                    fp::unary(op, lane(a, size, i), double, fpcr, fpsr)
                }))
            }
            // FCVTNS, FCVTMS, FCVTAS, FCVTPS, FCVTZS and unsigned forms.
            (_, 0b11010 | 0b11011, _) | (false, 0b11100, _) if fits => {
                let round = match (high, opcode) {
                    (false, 0b11010) => Round::Nearest,
                    (false, 0b11011) => Round::Minus,
                    (false, _) => Round::Away,
                    (true, 0b11010) => Round::Plus,
                    (true, _) => Round::Zero,
                };
                Ok(self.float(double, count, |i, fpcr, fpsr| {
                    fp::to_fixed(
                        lane(a, size, i),
                        fp::FixedSpec {
                            double,
                            signed: !u,
                            round: Some(round),
                            fbits: 0,
                            width,
                        },
                        fpcr,
                        fpsr,
                    )
                }))
            }
            // SCVTF, UCVTF.
            (false, 0b11101, _) if fits => Ok(self.float(double, count, |i, fpcr, fpsr| {
                fp::from_fixed(lane(a, size, i), width, !u, 0, double, fpcr, fpsr)
            })),
            // FCMGT, FCMGE, FCMEQ, FCMLE, FCMLT against zero.
            (true, 0b01100..=0b01110, _) if fits && key != (true, 0b01110, true) => {
                Ok(self.float(double, count, |i, fpcr, fpsr| {
                    let x = lane(a, size, i);
                    match (opcode, u) {
                        (0b01100, false) => compare(2, x, 0, double, fpcr, fpsr),
                        (0b01100, true) => compare(1, x, 0, double, fpcr, fpsr),
                        (0b01101, false) => compare(0, x, 0, double, fpcr, fpsr),
                        (0b01101, true) => compare(1, 0, x, double, fpcr, fpsr),
                        _ => compare(2, 0, x, double, fpcr, fpsr),
                    }
                }))
            }
            // FABS, FNEG.
            (true, 0b01111, _) if !scalar && fits => Ok(build(size, count, |i| {
                let x = lane(a, size, i);
                if u { x ^ sign } else { x & !sign }
            })),
            // URECPE, URSQRTE.
            (true, 0b11100, _) if !scalar && !double => Ok(build(2, count, |i| {
                let x = lane(a, 2, i) as u32;
                (if u {
                    fp::unsigned_rsqrt_estimate(x)
                } else {
                    fp::unsigned_recip_estimate(x)
                }) as u64
            })),
            // FRECPE, FRSQRTE.
            (true, 0b11101, _) if fits => Ok(self.float(double, count, |i, fpcr, fpsr| {
                let x = lane(a, size, i);
                if u {
                    fp::rsqrt_estimate(x, double, fpcr, fpsr)
                } else {
                    fp::recip_estimate(x, double, fpcr, fpsr)
                }
            })),
            // FRECPX.
            (true, 0b11111, false) if scalar => Ok(self.float(double, 1, |_, fpcr, fpsr| {
                fp::recip_exponent(lane(a, size, 0), double, fpcr, fpsr)
            })),
            // FSQRT.
            (true, 0b11111, true) if !scalar && fits => {
                Ok(self.float(double, count, |i, fpcr, fpsr| {
                    fp::unary(FpUnary::Sqrt, lane(a, size, i), double, fpcr, fpsr)
                }))
            }
            _ => UNDEFINED,
        }
    }

    /// Reductions across all lanes of one vector.
    fn across(&mut self, word: u32) -> Result<u128, Fault> {
        let (q, u) = (bit(word, 30), bit(word, 29));
        let (size, opcode) = (bits(word, 22, 2) as u8, bits(word, 12, 5));
        let a = self.v(word >> 5);
        if matches!(opcode, 0b01100 | 0b01111) {
            // FMAXNMV, FMINNMV, FMAXV, FMINV on four singles.
            if !u || !q || size & 1 != 0 {
                return UNDEFINED;
            }
            let op = match (opcode, size >> 1) {
                (0b01100, 0) => FpBinary::MaxNum,
                (0b01100, _) => FpBinary::MinNum,
                (_, 0) => FpBinary::Max,
                _ => FpBinary::Min,
            };
            return Ok(self.float(false, 1, |_, fpcr, fpsr| {
                let mut pair =
                    |i| fp::binary(op, lane(a, 2, i), lane(a, 2, i + 1), false, fpcr, fpsr);
                let (first, second) = (pair(0), pair(2));
                fp::binary(op, first, second, false, fpcr, fpsr)
            }));
        }
        if size == 3 || size == 2 && !q {
            return UNDEFINED;
        }
        let values = (0..lanes(size, q)).map(|i| int(lane(a, size, i), size, u));
        Ok(match opcode {
            0b00011 => values.sum::<i128>() as u128 & mask(size + 1) as u128,
            0b01010 => values.max().unwrap() as u128 & mask(size) as u128,
            0b11010 => values.min().unwrap() as u128 & mask(size) as u128,
            0b11011 if !u => values.sum::<i128>() as u128 & mask(size) as u128,
            _ => return UNDEFINED,
        })
    }

    /// Scalar reductions of the two lanes of one vector.
    fn pairwise(&mut self, word: u32) -> Result<u128, Fault> {
        let (u, high, double) = (bit(word, 29), bit(word, 23), bit(word, 22));
        let opcode = bits(word, 12, 5);
        let a = self.v(word >> 5);
        if !u {
            return if opcode == 0b11011 && high && double {
                Ok((a as u64).wrapping_add((a >> 64) as u64) as u128)
            } else {
                UNDEFINED
            };
        }
        let op = match (opcode, high) {
            (0b01100, false) => FpBinary::MaxNum,
            (0b01100, true) => FpBinary::MinNum,
            (0b01101, false) => FpBinary::Add,
            (0b01111, false) => FpBinary::Max,
            (0b01111, true) => FpBinary::Min,
            _ => return UNDEFINED,
        };
        let size = 2 + double as u8;
        Ok(self.float(double, 1, |_, fpcr, fpsr| {
            fp::binary(op, lane(a, size, 0), lane(a, size, 1), double, fpcr, fpsr)
        }))
    }

    /// DUP, INS, SMOV and UMOV.
    fn copy(&mut self, word: u32, scalar: bool) -> Result<Out, Fault> {
        let (q, op) = (bit(word, 30), bit(word, 29));
        let (imm5, imm4) = (bits(word, 16, 5), bits(word, 11, 4));
        let (rn, rd) = (bits(word, 5, 5), bits(word, 0, 5) as u8);
        let size = imm5.trailing_zeros() as u8;
        if size > 3 {
            return Err(Fault::Undefined);
        }
        let index = (imm5 >> (size + 1)) as usize;
        let (a, d) = (self.v(rn), self.v(rd as u32));
        let general = self.cpu.reg(rn as u8);
        let insert = |value: u64| {
            let position = index << (size + 3);
            d & !((mask(size) as u128) << position) | ((value & mask(size)) as u128) << position
        };
        let vector = |value| Ok(Out::Vector(rd, value));
        if scalar {
            return if !op && imm4 == 0 {
                vector(lane(a, size, index) as u128)
            } else {
                Err(Fault::Undefined)
            };
        }
        if op {
            return if q {
                vector(insert(lane(a, size, (imm4 >> size) as usize)))
            } else {
                Err(Fault::Undefined)
            };
        }
        let fits = size < 3 || q;
        match imm4 {
            0b0000 if fits => vector(build(size, lanes(size, q), |_| lane(a, size, index))),
            0b0001 if fits => vector(build(size, lanes(size, q), |_| general)),
            0b0011 if q => vector(insert(general)),
            0b0101 if size < 2 + q as u8 => {
                let value = signed(lane(a, size, index), size) as u64;
                Ok(Out::General(
                    rd,
                    if q { value } else { value as u32 as u64 },
                ))
            }
            0b0111 if if q { size == 3 } else { size < 3 } => {
                Ok(Out::General(rd, lane(a, size, index)))
            }
            _ => Err(Fault::Undefined),
        }
    }

    /// TBL and TBX.
    fn table(&mut self, word: u32) -> Result<u128, Fault> {
        if bits(word, 22, 2) != 0 {
            return UNDEFINED;
        }
        let (q, extend) = (bit(word, 30), bit(word, 12));
        let tables = bits(word, 13, 2) as usize + 1;
        let (indices, d) = (self.v(word >> 16), self.v(word));
        let first = bits(word, 5, 5);
        Ok(build(0, lanes(0, q), |i| {
            let index = lane(indices, 0, i) as usize;
            if index < 16 * tables {
                lane(self.v(first + (index / 16) as u32), 0, index % 16)
            } else if extend {
                lane(d, 0, i)
            } else {
                0
            }
        }))
    }

    /// UZP, TRN and ZIP.
    fn permute(&mut self, word: u32) -> Result<u128, Fault> {
        let q = bit(word, 30);
        let (size, opcode) = (bits(word, 22, 2) as u8, bits(word, 12, 3));
        let (a, b) = (self.v(word >> 5), self.v(word >> 16));
        if size == 3 && !q || opcode & 3 == 0 {
            return UNDEFINED;
        }
        let count = lanes(size, q);
        let part = (opcode >> 2) as usize;
        Ok(build(size, count, |i| match opcode & 3 {
            1 => {
                let j = 2 * i + part;
                if j < count {
                    lane(a, size, j)
                } else {
                    lane(b, size, j - count)
                }
            }
            2 => lane(if i & 1 == 0 { a } else { b }, size, i & !1 | part),
            _ => lane(
                if i & 1 == 0 { a } else { b },
                size,
                part * count / 2 + i / 2,
            ),
        }))
    }

    /// EXT: bytes from the concatenation of two vectors.
    fn extract(&mut self, word: u32) -> Result<u128, Fault> {
        let q = bit(word, 30);
        let position = bits(word, 11, 4) as usize;
        let (a, b) = (self.v(word >> 5), self.v(word >> 16));
        if bits(word, 22, 2) != 0 || !q && position >= 8 {
            return UNDEFINED;
        }
        let count = lanes(0, q);
        Ok(build(0, count, |i| {
            let j = i + position;
            if j < count {
                lane(a, 0, j)
            } else {
                lane(b, 0, j - count)
            }
        }))
    }

    /// MOVI, MVNI, ORR, BIC and FMOV with an expanded 8-bit immediate.
    fn immediate(&mut self, word: u32) -> Result<u128, Fault> {
        let (q, op) = (bit(word, 30), bit(word, 29));
        let cmode = bits(word, 12, 4);
        let imm8 = (bits(word, 16, 3) << 5 | bits(word, 5, 5)) as u64;
        if bit(word, 11) || cmode == 15 && op && !q {
            return UNDEFINED;
        }
        let repeat =
            |value: u64, width: u32| (0..64 / width).fold(0, |v, i| v | value << (i * width));
        let value = match cmode >> 1 {
            0..=3 => repeat(imm8 << (8 * (cmode >> 1)), 32),
            4 | 5 => repeat(imm8 << (8 * (cmode >> 1 & 1)), 16),
            6 if cmode & 1 == 0 => repeat(imm8 << 8 | 0xff, 32),
            6 => repeat(imm8 << 16 | 0xffff, 32),
            _ => match (cmode & 1, op) {
                (0, false) => repeat(imm8, 8),
                (0, true) => (0..8).fold(0, |v, i| v | ((imm8 >> i & 1) * 0xff) << (8 * i)),
                (_, false) => repeat(fp::expand_immediate(imm8 as u8, false), 32),
                (_, true) => fp::expand_immediate(imm8 as u8, true),
            },
        };
        let value = if q {
            value as u128 | (value as u128) << 64
        } else {
            value as u128
        };
        let d = self.v(word);
        Ok(match (cmode, op) {
            (14 | 15, _) => value,
            (12 | 13, false) => value,
            (12 | 13, true) => !value & if q { u128::MAX } else { u64::MAX as u128 },
            (_, false) if cmode & 1 == 0 => value,
            (_, true) if cmode & 1 == 0 => !value & if q { u128::MAX } else { u64::MAX as u128 },
            (_, false) => d & if q { u128::MAX } else { u64::MAX as u128 } | value,
            (_, true) => d & !value & if q { u128::MAX } else { u64::MAX as u128 },
        })
    }

    fn shift_immediate(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u) = (bit(word, 30), bit(word, 29));
        let (immh, opcode) = (bits(word, 19, 4), bits(word, 11, 5));
        let amount = bits(word, 16, 7);
        let (a, d) = (self.v(word >> 5), self.v(word));
        if bit(word, 23) {
            return UNDEFINED;
        }
        let size = (31 - immh.leading_zeros()) as u8;
        let width = 8u32 << size;
        let right = (2 * width - amount) as i32;
        let left = (amount - width) as i32;
        let count = if scalar { 1 } else { lanes(size, q) };
        let same_width = if scalar { size == 3 } else { size < 3 || q };
        let wide = size + 1;
        match opcode {
            // SSHR, USHR, SSRA, USRA, SRSHR, URSHR, SRSRA, URSRA.
            0b00000 | 0b00010 | 0b00100 | 0b00110 if same_width => {
                map_lanes(size, count, a, d, |x, z| {
                    let rounding = if opcode & 4 != 0 {
                        1i128 << (right - 1)
                    } else {
                        0
                    };
                    let shifted = ((int(x, size, u) + rounding) >> right) as u64;
                    if opcode & 2 != 0 {
                        z.wrapping_add(shifted)
                    } else {
                        shifted
                    }
                })
            }
            // SRI.
            0b01000 if same_width && u => map_lanes(size, count, a, d, |x, z| {
                let kept = if right as u32 == width {
                    0
                } else {
                    mask(size) >> right
                };
                z & !kept | (x.checked_shr(right as u32).unwrap_or(0)) & kept
            }),
            // SHL, SLI.
            0b01010 if same_width => map_lanes(size, count, a, d, |x, z| {
                let kept = mask(size) << left;
                if u {
                    z & !kept | x << left & kept
                } else {
                    x << left
                }
            }),
            // SQSHLU, SQSHL, UQSHL.
            0b01100 if u && (scalar || same_width) => map_lanes(size, count, a, d, |x, _| {
                shift(
                    int(x, size, false),
                    size,
                    left,
                    true,
                    false,
                    true,
                    &mut self.fpsr,
                )
            }),
            0b01110 if scalar || same_width => map_lanes(size, count, a, d, |x, _| {
                shift(int(x, size, u), size, left, u, false, true, &mut self.fpsr)
            }),
            // SHRN, RSHRN, SQSHRUN, SQRSHRUN, SQSHRN, UQSHRN, SQRSHRN, UQRSHRN.
            0b10000..=0b10011 if size < 3 && (!scalar || u || opcode >= 0b10010) => {
                let count = if scalar { 1 } else { 8 >> size };
                let rounding = if opcode & 1 != 0 {
                    1i128 << (right - 1)
                } else {
                    0
                };
                let value = build(size, count, |i| {
                    let x = lane(a, wide, i);
                    let source_unsigned = u && opcode >= 0b10010;
                    let shifted = (int(x, wide, source_unsigned) + rounding) >> right;
                    match (opcode >= 0b10010, u) {
                        (false, false) => shifted as u64,
                        (false, true) => saturate(shifted, size, true, &mut self.fpsr),
                        (true, _) => saturate(shifted, size, u, &mut self.fpsr),
                    }
                });
                Ok(if scalar { value } else { narrowed(d, value, q) })
            }
            // SSHLL, USHLL.
            0b10100 if !scalar && size < 3 => Ok(build(wide, 8 >> size, |i| {
                (int(lane(half(a, q), size, i), size, u) << left) as u64
            })),
            // SCVTF, UCVTF, FCVTZS, FCVTZU with fraction bits.
            0b11100 | 0b11111 if size >= 2 && (scalar || size < 3 || q) => {
                let double = size == 3;
                Ok(self.float(double, count, |i, fpcr, fpsr| {
                    let x = lane(a, size, i);
                    if opcode == 0b11100 {
                        fp::from_fixed(x, width, !u, right as u32, double, fpcr, fpsr)
                    } else {
                        fp::to_fixed(
                            x,
                            fp::FixedSpec {
                                double,
                                signed: !u,
                                round: Some(Round::Zero),
                                fbits: right as u32,
                                width,
                            },
                            fpcr,
                            fpsr,
                        )
                    }
                }))
            }
            _ => UNDEFINED,
        }
    }

    /// Operations whose second operand is one lane of a vector.
    fn indexed(&mut self, word: u32, scalar: bool) -> Result<u128, Fault> {
        let (q, u) = (bit(word, 30), bit(word, 29));
        let (size, opcode) = (bits(word, 22, 2) as u8, bits(word, 12, 4));
        let (l, m, h) = (bits(word, 21, 1), bits(word, 20, 1), bits(word, 11, 1));
        let (a, d) = (self.v(word >> 5), self.v(word));
        let float = matches!((opcode, u), (0b0001 | 0b0101, false) | (0b1001, _));
        let (index, rm) = match (float, size) {
            (false, 1) => (h << 2 | l << 1 | m, bits(word, 16, 4)),
            (_, 2) => (h << 1 | l, bits(word, 16, 5)),
            (true, 3) if l == 0 => (h, bits(word, 16, 5)),
            _ => return UNDEFINED,
        };
        let element = lane(self.v(rm), size, index as usize);
        let count = if scalar { 1 } else { lanes(size, q) };
        if float {
            let double = size == 3;
            if !scalar && double && !q {
                return UNDEFINED;
            }
            let sign = 1u64 << (mask(size).count_ones() - 1);
            return Ok(self.float(double, count, |i, fpcr, fpsr| {
                let (x, z) = (lane(a, size, i), lane(d, size, i));
                match (opcode, u) {
                    (0b0001, _) => fp::mul_add(z, x, element, double, fpcr, fpsr),
                    (0b0101, _) => fp::mul_add(z, x ^ sign, element, double, fpcr, fpsr),
                    (_, false) => fp::binary(FpBinary::Mul, x, element, double, fpcr, fpsr),
                    (_, true) => fp::mul_extended(x, element, double, fpcr, fpsr),
                }
            }));
        }
        // Map onto the three-same and widening lane operations.
        let same = match (opcode, u) {
            (0b0000, true) => Some((0b10010, false)),
            (0b0100, true) => Some((0b10010, true)),
            (0b1000, false) => Some((0b10011, false)),
            (0b1100, false) => Some((0b10110, false)),
            (0b1101, false) => Some((0b10110, true)),
            _ => None,
        };
        if let Some((op, variant)) = same {
            if scalar && op != 0b10110 {
                return UNDEFINED;
            }
            return Ok(build(size, count, |i| {
                integer(
                    op,
                    variant,
                    size,
                    lane(a, size, i),
                    element,
                    lane(d, size, i),
                    &mut self.fpsr,
                )
            }));
        }
        let op = match (opcode, u) {
            (0b0010, _) => 0b1000,
            (0b0110, _) => 0b1010,
            (0b1010, _) => 0b1100,
            (0b0011, false) => 0b1001,
            (0b0111, false) => 0b1011,
            (0b1011, false) => 0b1101,
            _ => return UNDEFINED,
        };
        if scalar && !matches!(op, 0b1001 | 0b1011 | 0b1101) {
            return UNDEFINED;
        }
        let wide = size + 1;
        let count = if scalar { 1 } else { 8 >> size };
        let source = half(a, q && !scalar);
        Ok(build(wide, count, |i| {
            long(
                op,
                u,
                size,
                lane(source, size, i),
                element,
                lane(d, wide, i),
                &mut self.fpsr,
            )
        }))
    }

    fn data(&mut self, word: u32) -> Result<Out, Fault> {
        let scalar = bit(word, 28);
        if bit(word, 31) || scalar && !bit(word, 30) {
            return Err(Fault::Undefined);
        }
        let value = if bit(word, 24) {
            if !bit(word, 10) {
                self.indexed(word, scalar)
            } else if bits(word, 19, 5) == 0 {
                if scalar {
                    UNDEFINED
                } else {
                    self.immediate(word)
                }
            } else {
                self.shift_immediate(word, scalar)
            }
        } else if bit(word, 21) {
            match (bits(word, 10, 2), bits(word, 17, 5)) {
                (0b00, _) => self.three_different(word, scalar),
                (0b10, 0b10000) => self.two_register(word, scalar),
                (0b10, 0b11000) if scalar => self.pairwise(word),
                (0b10, 0b11000) => self.across(word),
                (0b10, _) => UNDEFINED,
                _ => self.three_same(word, scalar),
            }
        } else if bits(word, 22, 2) == 0 && !bit(word, 15) && bit(word, 10) {
            return self.copy(word, scalar);
        } else if scalar || bit(word, 15) {
            UNDEFINED
        } else {
            match (bit(word, 29), bits(word, 10, 2)) {
                (false, 0b00) => self.table(word),
                (false, 0b10) => self.permute(word),
                (true, 0b00 | 0b10) => self.extract(word),
                _ => UNDEFINED,
            }
        };
        Ok(Out::Vector(bits(word, 0, 5) as u8, value?))
    }
}

/// The shape of a structure load or store.
struct Transfer {
    load: bool,
    /// Log2 of the element size in bytes.
    size: u8,
    /// Registers per structure and consecutive repeats of it.
    registers: usize,
    repeats: usize,
    /// Elements per register, or the single lane index.
    elements: usize,
    lane: Option<usize>,
    replicate: bool,
    q: bool,
}

fn transfer(word: u32) -> Result<Transfer, Fault> {
    let (q, load) = (bit(word, 30), bit(word, 22));
    let size = bits(word, 10, 2) as u8;
    if !bit(word, 23) && bits(word, 16, 5) != 0 {
        return Err(Fault::Undefined);
    }
    if !bit(word, 24) {
        // Multiple structures.
        let (repeats, registers) = match bits(word, 12, 4) {
            0b0000 => (1, 4),
            0b0010 => (4, 1),
            0b0100 => (1, 3),
            0b0110 => (3, 1),
            0b0111 => (1, 1),
            0b1000 => (1, 2),
            0b1010 => (2, 1),
            _ => return Err(Fault::Undefined),
        };
        if bit(word, 21) || size == 3 && !q && registers != 1 {
            return Err(Fault::Undefined);
        }
        let elements = lanes(size, q);
        return Ok(Transfer {
            load,
            size,
            registers,
            repeats,
            elements,
            lane: None,
            replicate: false,
            q,
        });
    }
    // Single structure: one lane of each register, or a replicated load.
    let s = bits(word, 12, 1);
    let registers = (bits(word, 13, 1) << 1 | bits(word, 21, 1)) as usize + 1;
    let position = (q as u32) << 3 | s << 2 | size as u32;
    let (size, lane, replicate) = match bits(word, 14, 2) {
        3 if load && s == 0 => (size, 0, true),
        0 => (0, position, false),
        1 if size & 1 == 0 => (1, position >> 1, false),
        2 if size == 0 => (2, position >> 2, false),
        2 if size == 1 && s == 0 => (3, position >> 3, false),
        _ => return Err(Fault::Undefined),
    };
    Ok(Transfer {
        load,
        size,
        registers,
        repeats: 1,
        elements: 1,
        lane: Some(lane as usize),
        replicate,
        q,
    })
}

/// LD1 to LD4, ST1 to ST4 and the replicating loads.
fn structure(cpu: &mut Cpu, board: &Board, word: u32) -> Result<(), Fault> {
    let shape = transfer(word)?;
    cpu.check_fp()?;
    let (rn, rm, rt) = (
        bits(word, 5, 5) as u8,
        bits(word, 16, 5) as u8,
        bits(word, 0, 5) as usize,
    );
    let base = cpu.base(rn)?;
    let user = cpu.el == 0;
    let bytes = 1usize << shape.size;
    let total = shape.repeats * shape.elements * shape.registers * bytes;
    // Memory order: repeats, then elements, then the registers of a structure.
    let slots = (0..shape.repeats).flat_map(|r| {
        (0..shape.elements)
            .flat_map(move |e| (0..shape.registers).map(move |s| ((rt + r + s) % 32, e)))
    });
    let position = |e: usize| (shape.lane.unwrap_or(e)) << (shape.size + 3);
    let width = if shape.q { u128::MAX } else { u64::MAX as u128 };
    let mut raw = [0u8; 64];
    if shape.load {
        cpu.load_bytes(board, base, &mut raw[..total], bytes, user)?;
        if shape.lane.is_none() {
            for r in 0..shape.repeats {
                for s in 0..shape.registers {
                    cpu.v[(rt + r + s) % 32] = 0;
                }
            }
        }
        for (i, (register, e)) in slots.enumerate() {
            let mut elem = [0u8; 8];
            elem[..bytes].copy_from_slice(&raw[i * bytes..(i + 1) * bytes]);
            let value = u64::from_le_bytes(elem);
            let v = &mut cpu.v[register];
            if shape.replicate {
                *v = build(shape.size, lanes(shape.size, shape.q), |_| value);
            } else {
                *v = *v & !((mask(shape.size) as u128) << position(e))
                    | (value as u128) << position(e);
                if shape.lane.is_none() {
                    *v &= width;
                }
            }
        }
    } else {
        for (i, (register, e)) in slots.enumerate() {
            let value = lane(cpu.v[register] >> position(e), shape.size, 0);
            raw[i * bytes..(i + 1) * bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
        }
        cpu.store_bytes(board, base, &raw[..total], bytes, user)?;
    }
    if bit(word, 23) {
        let step = if rm == 31 { total as u64 } else { cpu.reg(rm) };
        cpu.set_reg_sp(rn, base.wrapping_add(step));
    }
    Ok(())
}

/// Classifies an AdvSIMD encoding into `(class_tag, register_masked_word)`
/// for bounded fallback opcode profiling when `A64BOX_STATS` is enabled.
#[cold]
pub fn classify(word: u32) -> (&'static str, u32) {
    if word & 0xbe00_0000 == 0x0c00_0000 {
        // Structure load/store: mask Rt (0..5), Rn (5..10), and Rm (16..21) when post-index.
        let mask = if bit(word, 23) {
            !0x001f_03ff
        } else {
            !0x0000_03ff
        };
        return ("simd:ldst", word & mask);
    }
    let scalar = bit(word, 28);
    if bit(word, 24) {
        if !bit(word, 10) {
            ("simd:idx", word & !0x000f_03ff)
        } else if bits(word, 19, 5) == 0 {
            // Modified immediate: keep Q, op, cmode, o2; mask imm8 (5..10, 16..19) & Rd (0..5).
            ("simd:imm", word & 0x6000_fc00)
        } else {
            // Shift by immediate: keep Q, U, immh (19..23), opcode (11..16); mask immb/Rn/Rd.
            ("simd:shimm", word & 0x7f78_fc00)
        }
    } else if bit(word, 21) {
        match (bits(word, 10, 2), bits(word, 17, 5)) {
            (0b00, _) => ("simd:3diff", word & !0x001f_03ff),
            (0b10, 0b10000) => ("simd:2reg", word & !0x0000_03ff),
            (0b10, 0b11000) if scalar => ("simd:pair", word & !0x0000_03ff),
            (0b10, 0b11000) => ("simd:across", word & !0x0000_03ff),
            _ => ("simd:3same", word & !0x001f_03ff),
        }
    } else if bits(word, 22, 2) == 0 && !bit(word, 15) && bit(word, 10) {
        ("simd:copy", word & !0x0000_03ff)
    } else {
        match (bit(word, 29), bits(word, 10, 2)) {
            (false, 0b00) => ("simd:tbl", word & !0x001f_03ff),
            (false, 0b10) => ("simd:perm", word & !0x001f_03ff),
            (true, 0b00 | 0b10) => ("simd:ext", word & !0x001f_7fff),
            _ => ("simd:other", word & !0x001f_03ff),
        }
    }
}

pub fn execute(cpu: &mut Cpu, board: &Board, word: u32) -> Result<(), Fault> {
    if word & 0xbe00_0000 == 0x0c00_0000 {
        return structure(cpu, board, word);
    }
    let mut env = Env {
        cpu,
        fpsr: cpu.fpsr,
    };
    let out = env.data(word)?;
    let fpsr = env.fpsr;
    cpu.check_fp()?;
    cpu.fpsr = fpsr;
    match out {
        Out::Vector(rd, value) => cpu.v[rd as usize] = value,
        Out::General(rd, value) => cpu.set_reg(rd, value),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::{machine, run};

    fn vector(lanes: [u32; 4]) -> u128 {
        lanes
            .iter()
            .rev()
            .fold(0, |v, &lane| v << 32 | lane as u128)
    }

    /// Runs one instruction with `v1` and `v2` as operands.
    fn one(word: u32, v0: u128, v1: u128, v2: u128) -> Cpu {
        let (mut cpu, board) = machine();
        cpu.sys.cpacr = 3 << 20;
        cpu.v[..3].copy_from_slice(&[v0, v1, v2]);
        run(&mut cpu, &board, &[word]);
        cpu
    }

    #[test]
    fn lane_helpers() {
        let v = 0x8877_6655_4433_2211_u128;
        assert_eq!(lane(v, 0, 2), 0x33);
        assert_eq!(lane(v, 1, 3), 0x8877);
        assert_eq!(signed(0x80, 0), -128);
        assert_eq!(build(1, 2, |i| 0x1_0000 + i as u64), 0x0001_0000);
        assert_eq!(lanes(2, true), 4);
        let mut fpsr = 0;
        assert_eq!(saturate(200, 0, false, &mut fpsr), 127);
        assert_eq!(fpsr, QC);
        assert_eq!(saturate(-1, 0, true, &mut 0), 0);
        assert_eq!(polynomial(0xff, 0xff), 0x5555);
    }

    #[test]
    fn register_shifts() {
        let mut fpsr = 0;
        assert_eq!(shift(1, 0, 7, true, false, false, &mut fpsr), 128);
        assert_eq!(shift(1, 0, 8, true, false, false, &mut fpsr) & 0xff, 0);
        assert_eq!(
            shift(-128, 0, -8, false, false, false, &mut fpsr) & 0xff,
            0xff
        );
        assert_eq!(shift(-128, 0, -8, false, true, false, &mut fpsr) & 0xff, 0);
        assert_eq!(shift(5, 0, -1, true, true, false, &mut fpsr), 3);
        assert_eq!(fpsr, 0);
        assert_eq!(shift(1, 0, 7, false, false, true, &mut fpsr), 127);
        assert_eq!(fpsr, QC);
        assert_eq!(shift(-1, 3, 100, false, false, true, &mut fpsr), 1 << 63);
    }

    #[test]
    fn integer_vectors() {
        let (a, b) = (vector([1, 2, 3, 0xffff_ffff]), vector([10, 20, 30, 1]));
        // add v0.4s, v1.4s, v2.4s
        assert_eq!(one(0x4ea28420, 0, a, b).v[0], vector([11, 22, 33, 0]));
        // uqadd v0.4s, v1.4s, v2.4s saturates and sets QC.
        let cpu = one(0x6ea20c20, 0, a, b);
        assert_eq!(
            (cpu.v[0], cpu.fpsr),
            (vector([11, 22, 33, 0xffff_ffff]), QC)
        );
        // cmeq v0.4s, v1.4s, v1.4s
        assert_eq!(one(0x6ea18c20, 0, a, b).v[0], u128::MAX);
        // addp v0.4s, v1.4s, v2.4s
        assert_eq!(one(0x4ea2bc20, 0, a, b).v[0], vector([3, 2, 30, 31]));
        // A 64-bit form clears the upper half: orr v0.8b, v1.8b, v2.8b.
        assert_eq!(
            one(0x0ea21c20, u128::MAX, a, b).v[0],
            vector([11, 22, 0, 0])
        );
        // umull v0.2d, v1.2s, v2.2s
        assert_eq!(one(0x2ea2c020, 0, a, b).v[0], 10 | 40 << 64);
        // xtn2 v0.8h, v1.4s keeps the low half of the destination.
        let narrow = one(0x4e612820, 0x1234, vector([0x1_0005, 6, 7, 8]), 0).v[0];
        assert_eq!(narrow, 0x1234 | 0x0008_0007_0006_0005 << 64);
        // addv s0, v1.4s
        assert_eq!(one(0x4eb1b820, 0, vector([1, 2, 3, 4]), 0).v[0], 10);
    }

    #[test]
    fn moves_and_permutes() {
        let a = vector([0x0302_0100, 0x0706_0504, 0x0b0a_0908, 0x0f0e_0d0c]);
        // rev64 v0.16b, v1.16b
        assert_eq!(
            one(0x4e200820, 0, a, 0).v[0],
            vector([0x0405_0607, 0x0001_0203, 0x0c0d_0e0f, 0x0809_0a0b])
        );
        // ext v0.16b, v1.16b, v2.16b, #4
        assert_eq!(
            one(0x6e022020, 0, a, 0xaabb_ccdd).v[0],
            a >> 32 | 0xaabb_ccdd << 96
        );
        // zip1 v0.4s, v1.4s, v2.4s
        assert_eq!(
            one(0x4e823820, 0, vector([1, 2, 3, 4]), vector([5, 6, 7, 8])).v[0],
            vector([1, 5, 2, 6])
        );
        // uzp2 v0.4s, v1.4s, v2.4s
        assert_eq!(
            one(0x4e825820, 0, vector([1, 2, 3, 4]), vector([5, 6, 7, 8])).v[0],
            vector([2, 4, 6, 8])
        );
        // tbl v0.16b, {v1.16b}, v2.16b with an out-of-range index.
        assert_eq!(one(0x4e020020, 0, a, 0xff_0f_03).v[0], 0x00_0f_03);
        // movi v0.2d, #0xff00ff00ff00ff00
        assert_eq!(one(0x6f05e540, 0, 0, 0).v[0] as u64, 0xff00_ff00_ff00_ff00);
        // umov w0, v1.s[2] and ins v0.s[1], v1.s[3]
        assert_eq!(one(0x0e143c20, 0, a, 0).x[0], 0x0b0a_0908);
        assert_eq!(one(0x6e0c6420, 0, a, 0).v[0], 0x0f0e_0d0c << 32);
        // dup v0.4s, w3 reads a general register.
        let (mut cpu, board) = machine();
        cpu.sys.cpacr = 3 << 20;
        cpu.x[3] = 0x1_2345_6789;
        run(&mut cpu, &board, &[0x4e040c60]);
        assert_eq!(cpu.v[0], vector([0x2345_6789; 4]));
    }

    #[test]
    fn shifts_by_immediate() {
        let a = vector([0x8000_0000, 16, 0x7fff_ffff, 3]);
        // sshr v0.4s, v1.4s, #4 and ushr #32-equivalent rounding forms.
        assert_eq!(
            one(0x4f3c0420, 0, a, 0).v[0],
            vector([0xf800_0000, 1, 0x07ff_ffff, 0])
        );
        // urshr v0.4s, v1.4s, #1
        assert_eq!(
            one(0x6f3f2420, 0, a, 0).v[0],
            vector([0x4000_0000, 8, 0x4000_0000, 2])
        );
        // shl v0.4s, v1.4s, #1
        assert_eq!(
            one(0x4f215420, 0, a, 0).v[0],
            vector([0, 32, 0xffff_fffe, 6])
        );
        // sqshrn s0, d1, #1 saturates.
        let cpu = one(0x5f3f9420, 0, 0x7fff_ffff_ffff, 0);
        assert_eq!((cpu.v[0], cpu.fpsr), (0x7fff_ffff, QC));
        // ushll v0.2d, v1.2s, #0
        assert_eq!(one(0x2f20a420, 0, a, 0).v[0], 0x8000_0000 | 16 << 64);
    }

    #[test]
    fn floating_point_vectors() {
        let f = |values: [f32; 4]| vector(values.map(f32::to_bits));
        let (a, b) = (f([1.0, 2.0, -3.0, 0.5]), f([0.5, 2.0, 1.0, f32::NAN]));
        // fadd v0.4s, v1.4s, v2.4s
        assert_eq!(one(0x4e22d420, 0, a, b).v[0], f([1.5, 4.0, -2.0, f32::NAN]));
        // fcmgt v0.4s, v1.4s, v2.4s raises invalid for the NaN lane.
        let cpu = one(0x6ea2e420, 0, a, b);
        assert_eq!((cpu.v[0], cpu.fpsr), (vector([u32::MAX, 0, 0, 0]), fp::IOC));
        // fmla v0.4s, v1.4s, v2.s[0]
        assert_eq!(
            one(0x4f821020, f([1.0; 4]), a, b).v[0],
            f([1.5, 2.0, -0.5, 1.25])
        );
        // fcvtzs v0.4s, v1.4s and scvtf v0.4s, v1.4s
        assert_eq!(
            one(0x4ea1b820, 0, a, 0).v[0],
            vector([1, 2, (-3i32) as u32, 0])
        );
        assert_eq!(
            one(0x4e21d820, 0, vector([1, 2, (-3i32) as u32, 0]), 0).v[0],
            f([1.0, 2.0, -3.0, 0.0])
        );
        // fmaxv s0, v1.4s
        assert_eq!(one(0x6e30f820, 0, a, 0).v[0], 2.0f32.to_bits() as u128);
        // faddp d0, v1.2d
        let pair = 1.5f64.to_bits() as u128 | (2.25f64.to_bits() as u128) << 64;
        assert_eq!(one(0x7e70d820, 0, pair, 0).v[0], 3.75f64.to_bits() as u128);
        // fcvtl v0.2d, v1.2s
        assert_eq!(
            one(0x0e617820, 0, a, 0).v[0],
            1.0f64.to_bits() as u128 | (2.0f64.to_bits() as u128) << 64
        );
    }

    #[test]
    fn structure_transfers() {
        let (mut cpu, board) = machine();
        cpu.sys.cpacr = 3 << 20;
        let base = 0x4000_1000;
        cpu.x[1] = base;
        cpu.v[0] = vector([1, 2, 3, 4]);
        cpu.v[1] = vector([5, 6, 7, 8]);
        // st2 {v0.4s, v1.4s}, [x1], #32 interleaves; ld1 reads it back flat.
        run(&mut cpu, &board, &[0x4c9f8820]);
        assert_eq!(cpu.x[1], base + 32);
        cpu.x[1] = base;
        // ld1 {v2.16b, v3.16b}, [x1]
        run(&mut cpu, &board, &[0x4c40a022]);
        assert_eq!(cpu.v[2], vector([1, 5, 2, 6]));
        assert_eq!(cpu.v[3], vector([3, 7, 4, 8]));
        // ld1r {v4.4s}, [x1] and ld1 {v5.s}[3], [x1]
        cpu.v[5] = u128::MAX;
        run(&mut cpu, &board, &[0x4d40c824, 0x4d409025]);
        assert_eq!(cpu.v[4], vector([1; 4]));
        assert_eq!(cpu.v[5], vector([u32::MAX, u32::MAX, u32::MAX, 1]));
        // A faulting load leaves the registers alone.
        cpu.x[1] = 0x9000_0000;
        cpu.sys.vbar = 0x4000_2000;
        run(&mut cpu, &board, &[0x4c40a022]);
        assert_eq!(cpu.v[2], vector([1, 5, 2, 6]));
        assert_eq!(cpu.pc, 0x4000_2200);
    }

    #[test]
    fn unallocated_encodings_precede_the_access_trap() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_2000;
        // SIMD disabled: an allocated encoding traps with class 0x07.
        run(&mut cpu, &board, &[0x4ea28420]);
        assert_eq!(cpu.sys.esr >> 26, 0x07);
        // An unallocated one is undefined regardless: mul v0.2d.
        cpu.pc = 0x4000_0000;
        cpu.set_mode(1, true);
        run(&mut cpu, &board, &[0x4ee29c20]);
        assert_eq!(cpu.sys.esr >> 26, 0);
    }
}
