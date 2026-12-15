//! ARM floating point on the host's SSE unit.
//!
//! Addition, multiplication, division, square root and fused multiply-add
//! run as single SSE or FMA instructions under an MXCSR built from FPCR.
//! Everything ARM defines differently from x86 is handled around them:
//!
//! - NaN operands never reach the host. ARM picks which NaN propagates by
//!   its own rules, and its default NaN is positive where x86's is negative.
//! - ARM detects underflow before rounding, x86 after. A result equal to
//!   the smallest normal number is recomputed rounding toward zero to tell.
//! - Flush-to-zero zeroes denormal inputs and tiny results with ARM's flags.
//!
//! Conversions, rounding to integral, comparisons and min/max are computed
//! in integer arithmetic, where ARM's saturation and flag rules are exact.
//!
//! Each host operation loads MXCSR, executes and restores MXCSR within one
//! assembly block, so Rust code never runs with a non-default FP state.

use super::decode::{FpBinary, FpUnary, Round};
use std::arch::asm;

pub const IOC: u32 = 1;
pub const DZC: u32 = 1 << 1;
pub const OFC: u32 = 1 << 2;
pub const UFC: u32 = 1 << 3;
pub const IXC: u32 = 1 << 4;
pub const IDC: u32 = 1 << 7;

const FPCR_FZ: u32 = 1 << 24;
const FPCR_DN: u32 = 1 << 25;

/// MXCSR with every exception masked and no flags set.
const MXCSR_MASKED: u32 = 0x1f80;
const MXCSR_INVALID: u32 = 1;
const MXCSR_DIVIDE: u32 = 1 << 2;
const MXCSR_OVERFLOW: u32 = 1 << 3;
const MXCSR_UNDERFLOW: u32 = 1 << 4;
const MXCSR_INEXACT: u32 = 1 << 5;
const MXCSR_TOWARD_ZERO: u32 = 3 << 13;

/// The parameters of an IEEE binary interchange format.
#[derive(Clone, Copy)]
pub struct Format {
    /// Fraction bits.
    fraction: u32,
    /// Exponent field bits.
    exponent: u32,
}

pub const HALF: Format = Format {
    fraction: 10,
    exponent: 5,
};
pub const SINGLE: Format = Format {
    fraction: 23,
    exponent: 8,
};
pub const DOUBLE: Format = Format {
    fraction: 52,
    exponent: 11,
};

impl Format {
    pub fn of(double: bool) -> Self {
        if double { DOUBLE } else { SINGLE }
    }

    /// Format of a value occupying `1 << size` bytes.
    pub fn sized(size: u8) -> Self {
        [HALF, HALF, SINGLE, DOUBLE][size as usize & 3]
    }

    fn bits(self) -> u32 {
        1 + self.exponent + self.fraction
    }

    fn sign(self) -> u64 {
        1 << (self.bits() - 1)
    }

    fn fraction_mask(self) -> u64 {
        (1 << self.fraction) - 1
    }

    fn exponent_max(self) -> u64 {
        (1 << self.exponent) - 1
    }

    fn bias(self) -> i32 {
        (1 << (self.exponent - 1)) - 1
    }

    fn infinity(self) -> u64 {
        self.exponent_max() << self.fraction
    }

    fn quiet(self) -> u64 {
        1 << (self.fraction - 1)
    }

    pub fn default_nan(self) -> u64 {
        self.infinity() | self.quiet()
    }

    fn min_normal(self) -> u64 {
        1 << self.fraction
    }

    fn max_finite(self) -> u64 {
        self.infinity() - 1
    }

    fn exponent_field(self, bits: u64) -> u64 {
        bits >> self.fraction & self.exponent_max()
    }

    pub fn is_nan(self, bits: u64) -> bool {
        bits & !self.sign() > self.infinity()
    }

    fn is_signaling(self, bits: u64) -> bool {
        self.is_nan(bits) && bits & self.quiet() == 0
    }

    fn is_infinite(self, bits: u64) -> bool {
        bits & !self.sign() == self.infinity()
    }

    fn is_zero(self, bits: u64) -> bool {
        bits & !self.sign() == 0
    }

    fn is_denormal(self, bits: u64) -> bool {
        self.exponent_field(bits) == 0 && !self.is_zero(bits)
    }

    /// Sign and, for a finite nonzero value, `significand * 2^exponent`.
    fn unpack(self, bits: u64) -> (bool, i32, u64) {
        let field = self.exponent_field(bits) as i32;
        let fraction = bits & self.fraction_mask();
        let low = 1 - self.bias() - self.fraction as i32;
        if field == 0 {
            (bits & self.sign() != 0, low, fraction)
        } else {
            (
                bits & self.sign() != 0,
                low + field - 1,
                fraction | 1 << self.fraction,
            )
        }
    }
}

/// The rounding mode FPCR selects.
pub fn mode(fpcr: u32) -> Round {
    [Round::Nearest, Round::Plus, Round::Minus, Round::Zero][(fpcr >> 22 & 3) as usize]
}

fn round_up(mode: Round, sign: bool, odd: bool, half: bool, sticky: bool) -> bool {
    match mode {
        Round::Nearest => half && (sticky || odd),
        Round::Away => half,
        Round::Plus => !sign && (half || sticky),
        Round::Minus => sign && (half || sticky),
        Round::Zero => false,
    }
}

/// Rounds `±significand * 2^exponent` into `format` with ARM's flags.
fn pack(
    format: Format,
    sign: bool,
    exponent: i32,
    significand: u128,
    round: Round,
    flush: bool,
    fpsr: &mut u32,
) -> u64 {
    let sign_bit = if sign { format.sign() } else { 0 };
    if significand == 0 {
        return sign_bit;
    }
    let fraction = format.fraction as i32;
    let min_exponent = 1 - format.bias();
    let top = 127 - significand.leading_zeros() as i32;
    let value_exponent = exponent + top;
    let tiny = value_exponent < min_exponent;
    if tiny && flush {
        *fpsr |= UFC;
        return sign_bit;
    }
    // Exponent of the result's least significant bit.
    let unit = value_exponent.max(min_exponent) - fraction;
    let shift = unit - exponent;
    let (mut mantissa, half, sticky) = if shift <= 0 {
        (significand << -shift, false, false)
    } else if shift > 127 {
        (0, false, true)
    } else {
        let dropped = significand & ((1 << shift) - 1);
        let half = 1u128 << (shift - 1);
        (
            significand >> shift,
            dropped & half != 0,
            dropped & (half - 1) != 0,
        )
    };
    if round_up(round, sign, mantissa & 1 != 0, half, sticky) {
        mantissa += 1;
    }
    let inexact = half || sticky;
    let mut field = if tiny {
        0
    } else {
        value_exponent - min_exponent + 1
    };
    if mantissa >> (fraction + 1) != 0 {
        mantissa >>= 1;
        field += 1;
    } else if field == 0 && mantissa >> fraction != 0 {
        field = 1;
    }
    if inexact {
        *fpsr |= IXC | if tiny { UFC } else { 0 };
    }
    if field as u64 >= format.exponent_max() {
        *fpsr |= OFC | IXC;
        let to_infinity = match round {
            Round::Nearest | Round::Away => true,
            Round::Plus => !sign,
            Round::Minus => sign,
            Round::Zero => false,
        };
        return sign_bit
            | if to_infinity {
                format.infinity()
            } else {
                format.max_finite()
            };
    }
    sign_bit | (field as u64) << format.fraction | mantissa as u64 & format.fraction_mask()
}

/// Replaces a denormal input by zero when flush-to-zero is on.
fn flush_input(format: Format, bits: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    if fpcr & FPCR_FZ != 0 && format.is_denormal(bits) {
        *fpsr |= IDC;
        bits & format.sign()
    } else {
        bits
    }
}

/// Propagates one NaN operand: quiet it, or substitute the default NaN.
fn process_nan(format: Format, bits: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    if format.is_signaling(bits) {
        *fpsr |= IOC;
    }
    if fpcr & FPCR_DN != 0 {
        format.default_nan()
    } else {
        bits | format.quiet()
    }
}

/// Chooses the NaN to propagate: signaling before quiet, then by position.
fn process_nans(format: Format, operands: &[u64], fpcr: u32, fpsr: &mut u32) -> Option<u64> {
    let chosen = operands
        .iter()
        .find(|&&bits| format.is_signaling(bits))
        .or_else(|| operands.iter().find(|&&bits| format.is_nan(bits)))?;
    Some(process_nan(format, *chosen, fpcr, fpsr))
}

#[derive(Clone, Copy)]
enum Host {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    /// `a + b * c`.
    MulAdd,
}

/// Runs one host instruction under `mxcsr` and returns the result bits
/// with the MXCSR status the instruction left.
fn host(op: Host, double: bool, mut a: u64, b: u64, c: u64, mxcsr: u32) -> (u64, u32) {
    let mut status = mxcsr;
    let restore = MXCSR_MASKED;
    macro_rules! run {
        ($double:literal, $single:literal) => {
            // SAFETY: the block touches only its operands and MXCSR, which
            // it restores to the masked default before returning.
            unsafe {
                if double {
                    asm!(
                        "movq xmm0, {a}", "movq xmm1, {b}", "movq xmm2, {c}",
                        "ldmxcsr dword ptr [{status}]", $double,
                        "stmxcsr dword ptr [{status}]", "ldmxcsr dword ptr [{restore}]",
                        "movq {a}, xmm0",
                        a = inout(reg) a, b = in(reg) b, c = in(reg) c,
                        status = in(reg) &mut status, restore = in(reg) &restore,
                        out("xmm0") _, out("xmm1") _, out("xmm2") _, options(nostack),
                    )
                } else {
                    asm!(
                        "movd xmm0, {a:e}", "movd xmm1, {b:e}", "movd xmm2, {c:e}",
                        "ldmxcsr dword ptr [{status}]", $single,
                        "stmxcsr dword ptr [{status}]", "ldmxcsr dword ptr [{restore}]",
                        "movd {a:e}, xmm0",
                        a = inout(reg) a, b = in(reg) b, c = in(reg) c,
                        status = in(reg) &mut status, restore = in(reg) &restore,
                        out("xmm0") _, out("xmm1") _, out("xmm2") _, options(nostack),
                    )
                }
            }
        };
    }
    match op {
        Host::Add => run!("addsd xmm0, xmm1", "addss xmm0, xmm1"),
        Host::Sub => run!("subsd xmm0, xmm1", "subss xmm0, xmm1"),
        Host::Mul => run!("mulsd xmm0, xmm1", "mulss xmm0, xmm1"),
        Host::Div => run!("divsd xmm0, xmm1", "divss xmm0, xmm1"),
        Host::Sqrt => run!("sqrtsd xmm0, xmm0", "sqrtss xmm0, xmm0"),
        Host::MulAdd => run!(
            "vfmadd231sd xmm0, xmm1, xmm2",
            "vfmadd231ss xmm0, xmm1, xmm2"
        ),
    }
    (if double { a } else { a as u32 as u64 }, status)
}

/// Whether this host satisfies armemu's baseline `x86-64-v3` requirement.
pub fn host_supported() -> bool {
    std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("lzcnt")
        && std::arch::is_x86_feature_detected!("movbe")
        && std::arch::is_x86_feature_detected!("popcnt")
        && std::arch::is_x86_feature_detected!("sse4.2")
        && std::arch::is_x86_feature_detected!("cmpxchg16b")
}

/// Runs a host operation on non-NaN operands and applies ARM's result rules.
fn arithmetic(op: Host, double: bool, a: u64, b: u64, c: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    // FPCR numbers its rounding modes nearest, plus, minus, zero; MXCSR
    // swaps the middle two.
    let control = MXCSR_MASKED | [0, 2, 1, 3][(fpcr >> 22 & 3) as usize] << 13;
    let (result, status) = host(op, double, a, b, c, control);
    if status & MXCSR_INVALID != 0 {
        *fpsr |= IOC;
        return format.default_nan();
    }
    let magnitude = result & !format.sign();
    let inexact = status & MXCSR_INEXACT != 0;
    let mut tiny =
        magnitude != 0 && magnitude < format.min_normal() || status & MXCSR_UNDERFLOW != 0;
    if !tiny && inexact && magnitude == format.min_normal() {
        // Rounded up to the smallest normal from below it?
        let (truncated, _) = host(op, double, a, b, c, MXCSR_MASKED | MXCSR_TOWARD_ZERO);
        tiny = truncated & !format.sign() < format.min_normal();
    }
    if tiny && fpcr & FPCR_FZ != 0 {
        *fpsr |= UFC;
        return result & format.sign();
    }
    *fpsr |= if status & MXCSR_DIVIDE != 0 { DZC } else { 0 }
        | if status & MXCSR_OVERFLOW != 0 { OFC } else { 0 }
        | if inexact { IXC } else { 0 }
        | if tiny && inexact { UFC } else { 0 };
    result
}

fn min_max(
    format: Format,
    a: u64,
    b: u64,
    max: bool,
    number: bool,
    fpcr: u32,
    fpsr: &mut u32,
) -> u64 {
    let (mut a, mut b) = (a, b);
    if number {
        // A quiet NaN beside a number loses to the number.
        let quiet = |bits| format.is_nan(bits) && !format.is_signaling(bits);
        let lowest = if max {
            format.infinity() | format.sign()
        } else {
            format.infinity()
        };
        if quiet(a) && !format.is_nan(b) {
            a = lowest;
        } else if quiet(b) && !format.is_nan(a) {
            b = lowest;
        }
    }
    let (a, b) = (
        flush_input(format, a, fpcr, fpsr),
        flush_input(format, b, fpcr, fpsr),
    );
    if let Some(nan) = process_nans(format, &[a, b], fpcr, fpsr) {
        return nan;
    }
    let key = |bits: u64| {
        let magnitude = (bits & !format.sign()) as i64;
        if bits & format.sign() != 0 {
            -magnitude
        } else {
            magnitude
        }
    };
    if format.is_zero(a) && format.is_zero(b) {
        // Positive zero is the larger zero.
        return if max { a & b } else { a | b };
    }
    if (key(a) > key(b)) == max { a } else { b }
}

/// Rounds to an integral value in the same format.
fn round_integral(
    format: Format,
    bits: u64,
    round: Round,
    exact: bool,
    fpcr: u32,
    fpsr: &mut u32,
) -> u64 {
    if format.is_nan(bits) {
        return process_nan(format, bits, fpcr, fpsr);
    }
    let bits = flush_input(format, bits, fpcr, fpsr);
    if format.is_infinite(bits) || format.is_zero(bits) {
        return bits;
    }
    let (sign, exponent, significand) = format.unpack(bits);
    if exponent >= 0 {
        return bits;
    }
    let shift = -exponent as u32;
    let (mut integer, half, sticky) = if shift > 63 {
        (0, false, true)
    } else {
        let dropped = significand & ((1 << shift) - 1);
        let half = 1u64 << (shift - 1);
        (
            significand >> shift,
            dropped & half != 0,
            dropped & (half - 1) != 0,
        )
    };
    if round_up(round, sign, integer & 1 != 0, half, sticky) {
        integer += 1;
    }
    if exact && (half || sticky) {
        *fpsr |= IXC;
    }
    // An integer below 2^(fraction + 1) converts back exactly.
    let mut ignored = 0;
    pack(
        format,
        sign,
        0,
        integer as u128,
        Round::Zero,
        false,
        &mut ignored,
    )
}

pub fn unary(op: FpUnary, a: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    let round = |round, exact, fpsr: &mut u32| round_integral(format, a, round, exact, fpcr, fpsr);
    match op {
        FpUnary::Mov => a,
        FpUnary::Abs => a & !format.sign(),
        FpUnary::Neg => a ^ format.sign(),
        FpUnary::Sqrt => {
            if format.is_nan(a) {
                return process_nan(format, a, fpcr, fpsr);
            }
            let a = flush_input(format, a, fpcr, fpsr);
            arithmetic(Host::Sqrt, double, a, 0, 0, fpcr, fpsr)
        }
        FpUnary::RoundN => round(Round::Nearest, false, fpsr),
        FpUnary::RoundP => round(Round::Plus, false, fpsr),
        FpUnary::RoundM => round(Round::Minus, false, fpsr),
        FpUnary::RoundZ => round(Round::Zero, false, fpsr),
        FpUnary::RoundA => round(Round::Away, false, fpsr),
        FpUnary::RoundX => round(mode(fpcr), true, fpsr),
        FpUnary::RoundI => round(mode(fpcr), false, fpsr),
    }
}

pub fn binary(op: FpBinary, a: u64, b: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    let host_op = match op {
        FpBinary::Mul | FpBinary::NegMul => Host::Mul,
        FpBinary::Div => Host::Div,
        FpBinary::Add => Host::Add,
        FpBinary::Sub => Host::Sub,
        FpBinary::Max => return min_max(format, a, b, true, false, fpcr, fpsr),
        FpBinary::Min => return min_max(format, a, b, false, false, fpcr, fpsr),
        FpBinary::MaxNum => return min_max(format, a, b, true, true, fpcr, fpsr),
        FpBinary::MinNum => return min_max(format, a, b, false, true, fpcr, fpsr),
    };
    // Denormal inputs are flushed, and flagged, even beside a NaN.
    let a = flush_input(format, a, fpcr, fpsr);
    let b = flush_input(format, b, fpcr, fpsr);
    let result = match process_nans(format, &[a, b], fpcr, fpsr) {
        Some(nan) => nan,
        None => arithmetic(host_op, double, a, b, 0, fpcr, fpsr),
    };
    if op == FpBinary::NegMul {
        result ^ format.sign()
    } else {
        result
    }
}

/// Fused `addend + n * m` with a single rounding.
pub fn mul_add(addend: u64, n: u64, m: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    let addend = flush_input(format, addend, fpcr, fpsr);
    let n = flush_input(format, n, fpcr, fpsr);
    let m = flush_input(format, m, fpcr, fpsr);
    let nan = process_nans(format, &[addend, n, m], fpcr, fpsr);
    // Infinity times zero is invalid even beside a quiet NaN addend.
    let invalid_product =
        format.is_infinite(n) && format.is_zero(m) || format.is_zero(n) && format.is_infinite(m);
    if format.is_nan(addend) && !format.is_signaling(addend) && invalid_product {
        *fpsr |= IOC;
        return format.default_nan();
    }
    if let Some(nan) = nan {
        return nan;
    }
    arithmetic(Host::MulAdd, double, addend, n, m, fpcr, fpsr)
}

/// Compares and returns NZCV: 0110 equal, 1000 less, 0010 greater, 0011
/// unordered.
pub fn compare(a: u64, b: u64, double: bool, signaling: bool, fpcr: u32, fpsr: &mut u32) -> u8 {
    let format = Format::of(double);
    let (a, b) = (
        flush_input(format, a, fpcr, fpsr),
        flush_input(format, b, fpcr, fpsr),
    );
    if format.is_nan(a) || format.is_nan(b) {
        if signaling || format.is_signaling(a) || format.is_signaling(b) {
            *fpsr |= IOC;
        }
        return 0b0011;
    }
    let key = |bits: u64| {
        let magnitude = (bits & !format.sign()) as i64;
        if bits & format.sign() != 0 {
            -magnitude
        } else {
            magnitude
        }
    };
    match key(a).cmp(&key(b)) {
        std::cmp::Ordering::Equal => 0b0110,
        std::cmp::Ordering::Less => 0b1000,
        std::cmp::Ordering::Greater => 0b0010,
    }
}

/// Expands the 8-bit immediate of FMOV.
pub fn expand_immediate(imm8: u8, double: bool) -> u64 {
    let format = Format::of(double);
    let imm = imm8 as u64;
    let b6 = imm >> 6 & 1;
    // Exponent: NOT(b6), b6 replicated, then bits 5:4.
    let exponent = (b6 ^ 1) << (format.exponent - 1)
        | if b6 != 0 {
            ((1 << (format.exponent - 3)) - 1) << 2
        } else {
            0
        }
        | imm >> 4 & 3;
    (imm >> 7) << (format.bits() - 1)
        | exponent << format.fraction
        | (imm & 15) << (format.fraction - 4)
}

fn convert_rounding(bits: u64, from: u8, to: u8, odd: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let (source, target) = (Format::sized(from), Format::sized(to));
    let sign = if bits & source.sign() != 0 {
        target.sign()
    } else {
        0
    };
    if source.is_nan(bits) {
        if source.is_signaling(bits) {
            *fpsr |= IOC;
        }
        if fpcr & FPCR_DN != 0 {
            return target.default_nan();
        }
        // Keep the top of the payload.
        let payload = bits & source.fraction_mask();
        let payload = if target.fraction >= source.fraction {
            payload << (target.fraction - source.fraction)
        } else {
            payload >> (source.fraction - target.fraction)
        };
        return sign | target.default_nan() | payload;
    }
    let bits = if from > 1 {
        flush_input(source, bits, fpcr, fpsr)
    } else {
        bits
    };
    if source.is_infinite(bits) {
        return sign | target.infinity();
    }
    let (negative, exponent, significand) = source.unpack(bits);
    let flush = fpcr & FPCR_FZ != 0 && to > 1;
    if !odd {
        return pack(
            target,
            negative,
            exponent,
            significand as u128,
            mode(fpcr),
            flush,
            fpsr,
        );
    }
    // Round to odd: truncate, then make an inexact result odd.
    let mut flags = 0;
    let result = pack(
        target,
        negative,
        exponent,
        significand as u128,
        Round::Zero,
        flush,
        &mut flags,
    );
    *fpsr |= flags;
    result | (flags & IXC != 0) as u64
}

/// Converts between precisions. Sizes are log2 bytes.
pub fn convert(bits: u64, from: u8, to: u8, fpcr: u32, fpsr: &mut u32) -> u64 {
    convert_rounding(bits, from, to, false, fpcr, fpsr)
}

/// Narrows double to single rounding to odd, for FCVTXN.
pub fn convert_odd(bits: u64, fpcr: u32, fpsr: &mut u32) -> u64 {
    convert_rounding(bits, 3, 2, true, fpcr, fpsr)
}

/// FMULX: multiplication where infinity times zero is two.
pub fn mul_extended(a: u64, b: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    if !format.is_nan(a) && !format.is_nan(b) {
        let mut flags = 0;
        let x = flush_input(format, a, fpcr, &mut flags);
        let y = flush_input(format, b, fpcr, &mut flags);
        if format.is_infinite(x) && format.is_zero(y) || format.is_zero(x) && format.is_infinite(y)
        {
            *fpsr |= flags;
            let two = (format.bias() as u64 + 1) << format.fraction;
            return (a ^ b) & format.sign() | two;
        }
    }
    binary(FpBinary::Mul, a, b, double, fpcr, fpsr)
}

/// Shared body of FRECPS and FRSQRTS: `(constant - a * b) / divisor`
/// with one rounding. `halve` selects the square-root step.
fn newton_step(a: u64, b: u64, halve: bool, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    let a = flush_input(format, a ^ format.sign(), fpcr, fpsr);
    let b = flush_input(format, b, fpcr, fpsr);
    if let Some(nan) = process_nans(format, &[a, b], fpcr, fpsr) {
        return nan;
    }
    let one = (format.bias() as u64) << format.fraction;
    let unit = 1 << format.fraction;
    // 1.5, 2.0 and 3.0.
    let (three_halves, two, three) = (one | unit >> 1, one + unit, (one + unit) | (unit >> 1));
    let infinite = format.is_infinite(a) || format.is_infinite(b);
    if infinite && (format.is_zero(a) || format.is_zero(b)) {
        return if halve { three_halves } else { two };
    }
    if infinite {
        return (a ^ b) & format.sign() | format.infinity();
    }
    if !halve {
        return mul_add(two, a, b, double, fpcr, fpsr);
    }
    // Halving must not round twice or overflow early. When an operand is
    // at least one, halve it instead of the result; otherwise the result
    // is near three and halves exactly.
    let (large, small) = if a & !format.sign() >= b & !format.sign() {
        (a, b)
    } else {
        (b, a)
    };
    if format.exponent_field(large) >= format.bias() as u64 {
        mul_add(three_halves, large - unit, small, double, fpcr, fpsr)
    } else {
        mul_add(three, a, b, double, fpcr, fpsr) - unit
    }
}

/// FRECPS: `2 - a * b`.
pub fn recip_step(a: u64, b: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    newton_step(a, b, false, double, fpcr, fpsr)
}

/// FRSQRTS: `(3 - a * b) / 2`.
pub fn rsqrt_step(a: u64, b: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    newton_step(a, b, true, double, fpcr, fpsr)
}

/// The reciprocal estimate table as arithmetic: 256..=511 to 256..=511.
fn recip_table(a: u64) -> u64 {
    ((1 << 19) / (a * 2 + 1)).div_ceil(2)
}

/// The reciprocal square root estimate: 128..=511 to 256..=511.
fn rsqrt_table(a: u64) -> u64 {
    let a = if a < 256 { a * 2 + 1 } else { (a | 1) * 2 };
    let mut b = 512;
    while a * (b + 1) * (b + 1) < 1 << 28 {
        b += 1;
    }
    b.div_ceil(2)
}

/// URECPE on one 32-bit lane.
pub fn unsigned_recip_estimate(value: u32) -> u32 {
    if value >> 31 == 0 {
        u32::MAX
    } else {
        (recip_table(value as u64 >> 23) as u32) << 23
    }
}

/// URSQRTE on one 32-bit lane.
pub fn unsigned_rsqrt_estimate(value: u32) -> u32 {
    if value >> 30 == 0 {
        u32::MAX
    } else {
        (rsqrt_table(value as u64 >> 23) as u32) << 23
    }
}

/// FRECPE.
pub fn recip_estimate(bits: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    if format.is_nan(bits) {
        return process_nan(format, bits, fpcr, fpsr);
    }
    let bits = flush_input(format, bits, fpcr, fpsr);
    let sign = bits & format.sign();
    if format.is_infinite(bits) {
        return sign;
    }
    if format.is_zero(bits) {
        *fpsr |= DZC;
        return sign | format.infinity();
    }
    let mut exponent = format.exponent_field(bits) as i64;
    // The fraction, left-aligned in 52 bits.
    let mut fraction = (bits & format.fraction_mask()) << (52 - format.fraction);
    if exponent == 0 && fraction >> 50 == 0 {
        // Below a quarter of the smallest normal: the reciprocal overflows.
        *fpsr |= OFC | IXC;
        let to_infinity = match mode(fpcr) {
            Round::Plus => sign == 0,
            Round::Minus => sign != 0,
            Round::Zero => false,
            _ => true,
        };
        return sign
            | if to_infinity {
                format.infinity()
            } else {
                format.max_finite()
            };
    }
    let top = format.exponent_max() as i64 - 2;
    if fpcr & FPCR_FZ != 0 && exponent >= top {
        *fpsr |= UFC;
        return sign;
    }
    if exponent == 0 {
        if fraction >> 51 == 0 {
            exponent = -1;
            fraction <<= 2;
        } else {
            fraction <<= 1;
        }
        fraction &= (1 << 52) - 1;
    }
    let estimate = recip_table(256 | fraction >> 44);
    let mut result_exponent = top - exponent;
    let mut fraction = (estimate & 255) << 44;
    if result_exponent == 0 {
        fraction = 1 << 51 | fraction >> 1;
    } else if result_exponent == -1 {
        fraction = 1 << 50 | fraction >> 2;
        result_exponent = 0;
    }
    sign | (result_exponent as u64) << format.fraction | fraction >> (52 - format.fraction)
}

/// FRSQRTE.
pub fn rsqrt_estimate(bits: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    if format.is_nan(bits) {
        return process_nan(format, bits, fpcr, fpsr);
    }
    let bits = flush_input(format, bits, fpcr, fpsr);
    if format.is_zero(bits) {
        *fpsr |= DZC;
        return bits & format.sign() | format.infinity();
    }
    if bits & format.sign() != 0 {
        *fpsr |= IOC;
        return format.default_nan();
    }
    if format.is_infinite(bits) {
        return 0;
    }
    let mut exponent = format.exponent_field(bits) as i64;
    let mut fraction = (bits & format.fraction_mask()) << (52 - format.fraction);
    if exponent == 0 {
        while fraction >> 51 == 0 {
            fraction <<= 1;
            exponent -= 1;
        }
        fraction = fraction << 1 & ((1 << 52) - 1);
    }
    let scaled = if exponent & 1 == 0 {
        256 | fraction >> 44
    } else {
        128 | fraction >> 45
    };
    let result_exponent = (3 * format.bias() as i64 - 1 - exponent) / 2;
    (result_exponent as u64) << format.fraction
        | (rsqrt_table(scaled) & 255) << (format.fraction - 8)
}

/// FRECPX: the exponent inverted and the fraction cleared.
pub fn recip_exponent(bits: u64, double: bool, fpcr: u32, fpsr: &mut u32) -> u64 {
    let format = Format::of(double);
    if format.is_nan(bits) {
        return process_nan(format, bits, fpcr, fpsr);
    }
    let bits = flush_input(format, bits, fpcr, fpsr);
    let exponent = match format.exponent_field(bits) {
        0 => format.exponent_max() - 1,
        field => !field & format.exponent_max(),
    };
    bits & format.sign() | exponent << format.fraction
}

/// Converts to a fixed-point integer of `width` bits with `fbits` fraction
/// bits, saturating. `round` of `None` selects the FPCR mode.
#[allow(clippy::too_many_arguments)]
pub fn to_fixed(
    bits: u64,
    double: bool,
    signed: bool,
    round: Option<Round>,
    fbits: u32,
    width: u32,
    fpcr: u32,
    fpsr: &mut u32,
) -> u64 {
    let format = Format::of(double);
    if format.is_nan(bits) {
        *fpsr |= IOC;
        return 0;
    }
    let bits = flush_input(format, bits, fpcr, fpsr);
    let mask = u64::MAX >> (64 - width);
    let (min, max) = if signed {
        (1u64 << (width - 1), mask >> 1)
    } else {
        (0, mask)
    };
    let negative = bits & format.sign() != 0;
    let saturated = if negative { min } else { max };
    if format.is_infinite(bits) {
        *fpsr |= IOC;
        return saturated;
    }
    if format.is_zero(bits) {
        return 0;
    }
    let (_, exponent, significand) = format.unpack(bits);
    let exponent = exponent + fbits as i32;
    if exponent > 64 {
        *fpsr |= IOC;
        return saturated;
    }
    let significand = significand as u128;
    let (mut integer, half, sticky) = if exponent >= 0 {
        (significand << exponent, false, false)
    } else if exponent < -127 {
        (0, false, true)
    } else {
        let shift = -exponent as u32;
        let dropped = significand & ((1 << shift) - 1);
        let half = 1u128 << (shift - 1);
        (
            significand >> shift,
            dropped & half != 0,
            dropped & (half - 1) != 0,
        )
    };
    let round = round.unwrap_or_else(|| mode(fpcr));
    if round_up(round, negative, integer & 1 != 0, half, sticky) {
        integer += 1;
    }
    // Magnitude limits: negative values reach one further when signed.
    let limit = if negative { min as u128 } else { max as u128 };
    if integer > limit {
        *fpsr |= IOC;
        return saturated;
    }
    if half || sticky {
        *fpsr |= IXC;
    }
    (if negative {
        (integer as u64).wrapping_neg()
    } else {
        integer as u64
    }) & mask
}

/// Converts a fixed-point integer of `width` bits to floating point.
pub fn from_fixed(
    value: u64,
    width: u32,
    signed: bool,
    fbits: u32,
    double: bool,
    fpcr: u32,
    fpsr: &mut u32,
) -> u64 {
    let value = value & u64::MAX >> (64 - width);
    let negative = signed && value >> (width - 1) & 1 != 0;
    let magnitude = if negative {
        (value | !(u64::MAX >> (64 - width))).wrapping_neg()
    } else {
        value
    };
    pack(
        Format::of(double),
        negative,
        -(fbits as i32),
        magnitude as u128,
        mode(fpcr),
        false,
        fpsr,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const RZ: u32 = 3 << 22;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;

    fn d(value: f64) -> u64 {
        value.to_bits()
    }

    fn s(value: f32) -> u64 {
        value.to_bits() as u64
    }

    fn bin(op: FpBinary, a: u64, b: u64, double: bool, fpcr: u32) -> (u64, u32) {
        let mut fpsr = 0;
        (binary(op, a, b, double, fpcr, &mut fpsr), fpsr)
    }

    #[test]
    fn host_requirements() {
        assert!(host_supported());
    }

    #[test]
    fn arithmetic_and_rounding_modes() {
        assert_eq!(bin(FpBinary::Add, d(1.5), d(2.25), true, 0), (d(3.75), 0));
        assert_eq!(bin(FpBinary::Mul, s(3.0), s(0.5), false, 0), (s(1.5), 0));
        assert_eq!(bin(FpBinary::NegMul, d(2.0), d(3.0), true, 0), (d(-6.0), 0));
        let third = bin(FpBinary::Div, d(1.0), d(3.0), true, 0);
        assert_eq!(third, (d(1.0 / 3.0), IXC));
        assert_eq!(bin(FpBinary::Div, d(1.0), d(3.0), true, RP).0, third.0 + 1);
        assert_eq!(bin(FpBinary::Div, d(1.0), d(3.0), true, RZ).0, third.0);
        assert_eq!(
            bin(FpBinary::Div, d(-1.0), d(3.0), true, RM).0,
            d(-1.0 / 3.0) + 1
        );
        assert_eq!(
            bin(FpBinary::Div, d(1.0), d(0.0), true, 0),
            (d(f64::INFINITY), DZC)
        );
        assert_eq!(
            bin(FpBinary::Mul, d(1e200), d(1e200), true, 0),
            (d(f64::INFINITY), OFC | IXC)
        );
        assert_eq!(
            bin(FpBinary::Mul, d(1e200), d(1e200), true, RZ),
            (d(f64::MAX), OFC | IXC)
        );
    }

    #[test]
    fn invalid_operations_give_the_positive_default_nan() {
        let inf = d(f64::INFINITY);
        assert_eq!(
            bin(FpBinary::Sub, inf, inf, true, 0),
            (DOUBLE.default_nan(), IOC)
        );
        assert_eq!(
            bin(FpBinary::Div, d(0.0), d(0.0), true, 0),
            (0x7ff8_0000_0000_0000, IOC)
        );
        assert_eq!(
            bin(FpBinary::Mul, s(0.0), s(f32::INFINITY), false, 0),
            (0x7fc0_0000, IOC)
        );
        let mut fpsr = 0;
        assert_eq!(
            unary(FpUnary::Sqrt, d(-1.0), true, 0, &mut fpsr),
            DOUBLE.default_nan()
        );
        assert_eq!(fpsr, IOC);
        assert_eq!(unary(FpUnary::Sqrt, d(-0.0), true, 0, &mut fpsr), d(-0.0));
    }

    #[test]
    fn nan_selection() {
        let quiet = 0x7ff8_0000_0000_0123;
        let signaling = 0xfff0_0000_0000_0456;
        // A signaling NaN wins from either position and is quieted.
        assert_eq!(
            bin(FpBinary::Add, quiet, signaling, true, 0),
            (signaling | DOUBLE.quiet(), IOC)
        );
        assert_eq!(
            bin(FpBinary::Add, signaling, quiet, true, 0),
            (signaling | DOUBLE.quiet(), IOC)
        );
        // Between quiet NaNs the first operand wins, with no exception.
        assert_eq!(bin(FpBinary::Add, quiet, quiet + 1, true, 0), (quiet, 0));
        assert_eq!(bin(FpBinary::Add, d(1.0), quiet, true, 0), (quiet, 0));
        // Default-NaN mode replaces any propagated NaN.
        assert_eq!(
            bin(FpBinary::Add, quiet, d(1.0), true, FPCR_DN),
            (DOUBLE.default_nan(), 0)
        );
        // FNMUL negates a propagated NaN as well.
        assert_eq!(
            bin(FpBinary::NegMul, quiet, d(1.0), true, 0).0,
            quiet | DOUBLE.sign()
        );
    }

    #[test]
    fn underflow_is_detected_before_rounding() {
        let min = f64::MIN_POSITIVE;
        // Exactly representable denormal: no flags.
        assert_eq!(
            bin(FpBinary::Div, d(min), d(2.0), true, 0),
            (d(min / 2.0), 0)
        );
        // Inexact denormal.
        assert_eq!(bin(FpBinary::Div, d(min), d(3.0), true, 0).1, UFC | IXC);
        // Rounds up to the smallest normal: tiny before rounding on ARM.
        let just_below = f64::from_bits(d(min) - 1);
        let (result, flags) = bin(FpBinary::Mul, d(just_below), d(1.0 + f64::EPSILON), true, 0);
        assert_eq!((result, flags), (d(min), UFC | IXC));
        // A product that is exactly the smallest normal is not tiny.
        assert_eq!(bin(FpBinary::Mul, d(min), d(1.0), true, 0), (d(min), 0));
    }

    #[test]
    fn flush_to_zero() {
        let min = f64::MIN_POSITIVE;
        let denormal = d(min / 4.0);
        assert_eq!(
            bin(FpBinary::Add, denormal, d(1.0), true, FPCR_FZ),
            (d(1.0), IDC)
        );
        assert_eq!(
            bin(FpBinary::Div, d(-min), d(2.0), true, FPCR_FZ),
            (d(-0.0), UFC)
        );
        assert_eq!(bin(FpBinary::Sub, d(1.0), d(1.0), true, FPCR_FZ), (0, 0));
    }

    #[test]
    fn fused_multiply_add() {
        let mut fpsr = 0;
        // (1 + e)^2 - (1 + 2e) is e^2 only if the product is not rounded.
        let x = d(1.0 + f64::EPSILON);
        let result = mul_add(d(-(1.0 + 2.0 * f64::EPSILON)), x, x, true, 0, &mut fpsr);
        assert_eq!(result, d(f64::EPSILON * f64::EPSILON));
        assert_eq!(fpsr, 0);
        let quiet = DOUBLE.default_nan() | 5;
        assert_eq!(mul_add(quiet, d(1.0), d(2.0), true, 0, &mut fpsr), quiet);
        assert_eq!(fpsr, 0);
        assert_eq!(
            mul_add(quiet, d(0.0), d(f64::INFINITY), true, 0, &mut fpsr),
            DOUBLE.default_nan()
        );
        assert_eq!(fpsr, IOC);
        assert_eq!(mul_add(s(1.0), s(2.0), s(3.0), false, 0, &mut fpsr), s(7.0));
    }

    #[test]
    fn minimum_and_maximum() {
        let quiet = DOUBLE.default_nan();
        assert_eq!(bin(FpBinary::Max, d(0.0), d(-0.0), true, 0).0, d(0.0));
        assert_eq!(bin(FpBinary::Min, d(0.0), d(-0.0), true, 0).0, d(-0.0));
        assert_eq!(bin(FpBinary::Max, d(-1.0), d(-2.0), true, 0).0, d(-1.0));
        assert_eq!(bin(FpBinary::Min, s(3.0), s(-2.0), false, 0).0, s(-2.0));
        assert_eq!(bin(FpBinary::Max, quiet, d(1.0), true, 0), (quiet, 0));
        assert_eq!(bin(FpBinary::MaxNum, quiet, d(1.0), true, 0), (d(1.0), 0));
        assert_eq!(bin(FpBinary::MinNum, d(1.0), quiet, true, 0), (d(1.0), 0));
        assert_eq!(bin(FpBinary::MinNum, quiet, quiet, true, 0), (quiet, 0));
        let signaling = 0x7ff0_0000_0000_0001;
        assert_eq!(bin(FpBinary::MaxNum, signaling, d(1.0), true, 0).1, IOC);
    }

    #[test]
    fn comparisons() {
        let mut fpsr = 0;
        let quiet = DOUBLE.default_nan();
        assert_eq!(compare(d(1.0), d(1.0), true, false, 0, &mut fpsr), 0b0110);
        assert_eq!(compare(d(0.0), d(-0.0), true, false, 0, &mut fpsr), 0b0110);
        assert_eq!(compare(d(-1.0), d(1.0), true, false, 0, &mut fpsr), 0b1000);
        assert_eq!(compare(s(2.0), s(1.0), false, false, 0, &mut fpsr), 0b0010);
        assert_eq!(compare(quiet, d(1.0), true, false, 0, &mut fpsr), 0b0011);
        assert_eq!(fpsr, 0);
        assert_eq!(compare(quiet, d(1.0), true, true, 0, &mut fpsr), 0b0011);
        assert_eq!(fpsr, IOC);
    }

    #[test]
    fn rounding_to_integral() {
        let round = |op, value: f64| {
            let mut fpsr = 0;
            (
                f64::from_bits(unary(op, d(value), true, 0, &mut fpsr)),
                fpsr,
            )
        };
        assert_eq!(round(FpUnary::RoundN, 2.5), (2.0, 0));
        assert_eq!(round(FpUnary::RoundN, 3.5), (4.0, 0));
        assert_eq!(round(FpUnary::RoundA, 2.5), (3.0, 0));
        assert_eq!(round(FpUnary::RoundA, -2.5), (-3.0, 0));
        assert_eq!(round(FpUnary::RoundP, 2.1), (3.0, 0));
        assert_eq!(round(FpUnary::RoundM, -2.1), (-3.0, 0));
        assert_eq!(round(FpUnary::RoundZ, -2.9), (-2.0, 0));
        assert_eq!(round(FpUnary::RoundX, 2.5), (2.0, IXC));
        assert_eq!(round(FpUnary::RoundX, 2.0), (2.0, 0));
        assert_eq!(round(FpUnary::RoundI, 1e300), (1e300, 0));
        // The sign survives rounding to zero.
        let (zero, _) = round(FpUnary::RoundZ, -0.25);
        assert!(zero == 0.0 && zero.is_sign_negative());
    }

    #[test]
    fn precision_conversions() {
        let mut fpsr = 0;
        assert_eq!(convert(s(1.5), 2, 3, 0, &mut fpsr), d(1.5));
        assert_eq!(convert(d(1.5), 3, 2, 0, &mut fpsr), s(1.5));
        assert_eq!(convert(d(0.1), 3, 2, 0, &mut fpsr), s(0.1));
        assert_eq!(fpsr, IXC);
        fpsr = 0;
        assert_eq!(convert(d(1e300), 3, 2, 0, &mut fpsr), s(f32::INFINITY));
        assert_eq!(fpsr, OFC | IXC);
        fpsr = 0;
        assert_eq!(
            convert(s(f32::MIN_POSITIVE / 2.0), 2, 3, 0, &mut fpsr),
            d(f32::MIN_POSITIVE as f64 / 2.0)
        );
        // Half precision: 1.0, the largest value and overflow.
        assert_eq!(convert(0x3c00, 1, 3, 0, &mut fpsr), d(1.0));
        assert_eq!(convert(d(65504.0), 3, 1, 0, &mut fpsr), 0x7bff);
        assert_eq!(convert(s(1e6), 2, 1, 0, &mut fpsr), 0x7c00);
        // NaNs keep their sign and upper payload and turn quiet.
        fpsr = 0;
        assert_eq!(
            convert(0xff80_0001, 2, 3, 0, &mut fpsr),
            0xfff8_0000_2000_0000
        );
        assert_eq!(fpsr, IOC);
    }

    #[test]
    fn integer_conversions_saturate() {
        let to = |value: f64, signed, round, width| {
            let mut fpsr = 0;
            (
                to_fixed(d(value), true, signed, Some(round), 0, width, 0, &mut fpsr),
                fpsr,
            )
        };
        assert_eq!(to(2.9, true, Round::Zero, 64), (2, IXC));
        assert_eq!(to(-2.9, true, Round::Zero, 64), ((-2i64) as u64, IXC));
        assert_eq!(to(-2.5, true, Round::Nearest, 64), ((-2i64) as u64, IXC));
        assert_eq!(to(2.5, true, Round::Away, 64), (3, IXC));
        assert_eq!(to(-0.5, false, Round::Zero, 64), (0, IXC));
        assert_eq!(to(-1.0, false, Round::Zero, 64), (0, IOC));
        assert_eq!(to(1e30, true, Round::Zero, 64), (i64::MAX as u64, IOC));
        assert_eq!(to(-1e30, true, Round::Zero, 32), (0x8000_0000, IOC));
        assert_eq!(to(-2147483648.0, true, Round::Zero, 32), (0x8000_0000, 0));
        assert_eq!(to(4294967295.0, false, Round::Zero, 32), (0xffff_ffff, 0));
        assert_eq!(to(4294967296.0, false, Round::Zero, 32), (0xffff_ffff, IOC));
        assert_eq!(to(f64::NAN, true, Round::Zero, 64), (0, IOC));
        let mut fpsr = 0;
        // Fixed point: 1.75 with two fraction bits is 7.
        assert_eq!(to_fixed(d(1.75), true, true, None, 2, 32, 0, &mut fpsr), 7);
    }

    #[test]
    fn integers_to_floating_point() {
        let mut fpsr = 0;
        assert_eq!(from_fixed(3, 64, true, 0, true, 0, &mut fpsr), d(3.0));
        assert_eq!(
            from_fixed((-3i64) as u64, 64, true, 0, true, 0, &mut fpsr),
            d(-3.0)
        );
        assert_eq!(
            from_fixed(0xffff_fffd, 32, true, 0, false, 0, &mut fpsr),
            s(-3.0)
        );
        assert_eq!(
            from_fixed(u64::MAX, 64, false, 0, true, 0, &mut fpsr),
            d(18446744073709551616.0)
        );
        assert_eq!(fpsr, IXC);
        assert_eq!(
            from_fixed(u64::MAX, 64, false, 0, true, RZ, &mut fpsr),
            d(18446744073709549568.0)
        );
        assert_eq!(from_fixed(7, 32, false, 2, true, 0, &mut fpsr), d(1.75));
        assert_eq!(
            from_fixed(1 << 63, 64, true, 0, true, 0, &mut fpsr),
            d(-9223372036854775808.0)
        );
    }

    #[test]
    fn immediates() {
        assert_eq!(expand_immediate(0x70, true), d(1.0));
        assert_eq!(expand_immediate(0x00, true), d(2.0));
        assert_eq!(expand_immediate(0xf0, false), s(-1.0));
        assert_eq!(expand_immediate(0x60, false), s(0.5));
        assert_eq!(expand_immediate(0x24, true), d(10.0));
    }

    #[test]
    fn reciprocal_and_rsqrt_estimates_and_fixed_edge_cases() {
        // Unsigned estimates: values < 0x8000_0000 return u32::MAX (Arm ARM URECPE/URSQRTE).
        assert_eq!(unsigned_recip_estimate(0), u32::MAX);
        assert_eq!(unsigned_recip_estimate(0x7fff_ffff), u32::MAX);
        assert_eq!(unsigned_recip_estimate(0x8000_0000), 0xff80_0000);
        assert_eq!(unsigned_rsqrt_estimate(0), u32::MAX);
        assert_eq!(unsigned_rsqrt_estimate(0x3fff_ffff), u32::MAX);
        assert!(unsigned_rsqrt_estimate(0x4000_0000) >= 0xff00_0000);

        // FP recip_estimate: zero -> +/-Inf with DZC; +/-Inf -> +/-0; NaN -> default/quiet NaN.
        let mut fpsr = 0;
        assert_eq!(recip_estimate(d(0.0), true, 0, &mut fpsr), d(f64::INFINITY));
        assert_ne!(fpsr & DZC, 0);
        fpsr = 0;
        assert_eq!(
            recip_estimate(d(-0.0), true, 0, &mut fpsr),
            d(f64::NEG_INFINITY)
        );
        assert_ne!(fpsr & DZC, 0);
        fpsr = 0;
        assert_eq!(recip_estimate(d(f64::INFINITY), true, 0, &mut fpsr), d(0.0));
        assert_eq!(
            recip_estimate(d(f64::NEG_INFINITY), true, 0, &mut fpsr),
            d(-0.0)
        );
        // Normal estimate for 2.0 is close to 0.5.
        let est = f64::from_bits(recip_estimate(d(2.0), true, 0, &mut fpsr));
        assert!((est - 0.5).abs() < 0.01, "got {est}");

        // FP rsqrt_estimate: negative non-zero -> default NaN + IOC; +0 -> +Inf + DZC; +4.0 -> ~0.5.
        fpsr = 0;
        let neg_res = rsqrt_estimate(d(-1.0), true, 0, &mut fpsr);
        assert_eq!(neg_res, 0x7ff8_0000_0000_0000);
        assert_ne!(fpsr & IOC, 0);
        fpsr = 0;
        assert_eq!(rsqrt_estimate(d(0.0), true, 0, &mut fpsr), d(f64::INFINITY));
        assert_ne!(fpsr & DZC, 0);
        fpsr = 0;
        let r4 = f64::from_bits(rsqrt_estimate(d(4.0), true, 0, &mut fpsr));
        assert!((r4 - 0.5).abs() < 0.01, "got {r4}");

        // recip_exponent: normal 1.0 -> 2.0, -1.0 -> -2.0, NaN -> quiet NaN.
        fpsr = 0;
        assert_eq!(recip_exponent(d(1.0), true, 0, &mut fpsr), d(2.0));
        assert_eq!(recip_exponent(d(-1.0), true, 0, &mut fpsr), d(-2.0));

        // to_fixed saturation and NaN handling (signed & unsigned).
        fpsr = 0;
        assert_eq!(
            to_fixed(d(f64::NAN), true, true, None, 4, 32, RZ, &mut fpsr),
            0
        );
        assert_ne!(fpsr & IOC, 0);
        fpsr = 0;
        assert_eq!(
            to_fixed(d(f64::INFINITY), true, false, None, 4, 32, RZ, &mut fpsr),
            u32::MAX as u64
        );
        assert_ne!(fpsr & IOC, 0);
        fpsr = 0;
        assert_eq!(
            to_fixed(d(-1.5), true, true, None, 2, 32, RZ, &mut fpsr),
            ((-6i32) as u32) as u64
        );
        assert_eq!(fpsr, 0);
    }
}
