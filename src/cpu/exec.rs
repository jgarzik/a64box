//! Interpreter for decoded instructions.
//!
//! `execute` advances the PC only when the instruction completes. Loads
//! finish every memory access before writing a register, and stores write
//! the base register back last, so a fault leaves the state untouched.

use super::decode::{
    Address, AtomicOp, Binary, Bitfield, Data, Index, Insn, Logic, MoveWide, Multiply, Select,
    Shift, Unary,
};
use super::mmu::Access;
use super::{Cpu, Fault, fp, simd};
use crate::board::Board;
use crate::dev::gic::cpu_at;

const N: u8 = 8;
const Z: u8 = 4;
const C: u8 = 2;
const V: u8 = 1;

const PSCI_VERSION: u32 = 0x8400_0000;
const PSCI_CPU_OFF: u32 = 0x8400_0002;
const PSCI_CPU_ON_32: u32 = 0x8400_0003;
const PSCI_CPU_ON_64: u32 = 0xc400_0003;
const PSCI_AFFINITY_INFO_32: u32 = 0x8400_0004;
const PSCI_AFFINITY_INFO_64: u32 = 0xc400_0004;
const PSCI_MIGRATE_INFO_TYPE: u32 = 0x8400_0006;
const PSCI_SYSTEM_OFF: u32 = 0x8400_0008;
const PSCI_SYSTEM_RESET: u32 = 0x8400_0009;
const PSCI_FEATURES: u32 = 0x8400_000a;
const PSCI_SUCCESS: u64 = 0;
const PSCI_NOT_SUPPORTED: u64 = -1i64 as u64;
const PSCI_INVALID_PARAMETERS: u64 = -2i64 as u64;
const PSCI_ALREADY_ON: u64 = -4i64 as u64;
/// Fault status code for an alignment fault.
const ALIGNMENT: u8 = 0x21;

#[inline]
fn trim(value: u64, wide: bool) -> u64 {
    if wide { value } else { value as u32 as u64 }
}

#[inline]
fn sign_extend(value: u64, bits: u32) -> u64 {
    let shift = 64 - bits;
    ((value << shift) as i64 >> shift) as u64
}

#[inline]
fn negative_zero(value: u64, wide: bool) -> u8 {
    let sign = if wide { value >> 63 } else { value >> 31 & 1 };
    ((sign as u8) * N) | (u8::from(trim(value, wide) == 0) * Z)
}

/// Adds with carry-in and returns the result with its NZCV flags.
#[inline]
pub fn add_with_carry(a: u64, b: u64, carry: bool, wide: bool) -> (u64, u8) {
    if wide {
        let (sum, c1) = a.overflowing_add(b);
        let (sum, c2) = sum.overflowing_add(carry as u64);
        let overflow = ((a ^ sum) & (b ^ sum)) >> 63 != 0;
        let flags = (((sum >> 63) as u8) * N)
            | (u8::from(sum == 0) * Z)
            | (u8::from(c1 || c2) * C)
            | (u8::from(overflow) * V);
        (sum, flags)
    } else {
        let (a, b) = (a as u32, b as u32);
        let wide_sum = a as u64 + b as u64 + carry as u64;
        let sum = wide_sum as u32;
        let overflow = ((a ^ sum) & (b ^ sum)) >> 31 != 0;
        let flags = (((sum >> 31) as u8) * N)
            | (u8::from(sum == 0) * Z)
            | (u8::from(wide_sum >> 32 != 0) * C)
            | (u8::from(overflow) * V);
        (sum as u64, flags)
    }
}

/// Bit `nzcv` of `COND_TABLE[cond]` is 1 iff condition `cond` holds for `nzcv`.
const COND_TABLE: [u16; 16] = {
    let mut table = [0u16; 16];
    let mut cond = 0usize;
    while cond < 16 {
        let mut mask = 0u16;
        let mut nzcv = 0u8;
        while nzcv < 16 {
            let n = nzcv & N != 0;
            let z = nzcv & Z != 0;
            let c = nzcv & C != 0;
            let v = nzcv & V != 0;
            let holds = match cond >> 1 {
                0 => z != (cond & 1 != 0),
                1 => c != (cond & 1 != 0),
                2 => n != (cond & 1 != 0),
                3 => v != (cond & 1 != 0),
                4 => (c && !z) != (cond & 1 != 0),
                5 => (n == v) != (cond & 1 != 0),
                6 => (n == v && !z) != (cond & 1 != 0),
                _ => true,
            };
            if holds {
                mask |= 1u16 << nzcv;
            }
            nzcv += 1;
        }
        table[cond] = mask;
        cond += 1;
    }
    table
};

/// Evaluates a condition code against NZCV without branches.
#[inline]
pub fn condition(nzcv: u8, cond: u8) -> bool {
    (COND_TABLE[(cond & 15) as usize] >> (nzcv & 15)) & 1 != 0
}

#[inline]
fn shift(value: u64, kind: Shift, amount: u32, wide: bool) -> u64 {
    let value = trim(value, wide);
    let result = match (kind, wide) {
        (Shift::Lsl, _) => value << amount,
        (Shift::Lsr, _) => value >> amount,
        (Shift::Asr, true) => (value as i64 >> amount) as u64,
        (Shift::Asr, false) => (value as i32 >> amount) as u64,
        (Shift::Ror, true) => value.rotate_right(amount),
        (Shift::Ror, false) => (value as u32).rotate_right(amount) as u64,
    };
    trim(result, wide)
}

/// Extends a register by one of the eight UXTB to SXTX options.
#[inline]
pub fn extend(value: u64, option: u8, amount: u8) -> u64 {
    let bits = 8 << (option & 3);
    let value = if option & 4 != 0 {
        sign_extend(value, bits)
    } else if bits == 64 {
        value
    } else {
        value & ((1 << bits) - 1)
    };
    value << amount
}

fn ones(count: u32) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1 << count) - 1
    }
}

fn bitfield(op: Bitfield, dst: u64, src: u64, immr: u32, imms: u32, wide: bool) -> u64 {
    let size = if wide { 64 } else { 32 };
    let rotate = |v: u64| {
        if wide {
            v.rotate_right(immr)
        } else {
            (v as u32).rotate_right(immr) as u64
        }
    };
    let wmask = rotate(ones(imms + 1));
    let tmask = ones((imms.wrapping_sub(immr) & (size - 1)) + 1);
    let bottom = rotate(src) & wmask;
    let result = match op {
        Bitfield::Signed => {
            let top = if src >> imms & 1 != 0 { u64::MAX } else { 0 };
            top & !tmask | bottom & tmask
        }
        Bitfield::Insert => dst & !tmask | (dst & !wmask | bottom) & tmask,
        Bitfield::Unsigned => bottom & tmask,
    };
    trim(result, wide)
}

const fn make_crc_table(polynomial: u32) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut value = i as u32;
        let mut bit = 0;
        while bit < 8 {
            value = value >> 1 ^ if value & 1 != 0 { polynomial } else { 0 };
            bit += 1;
        }
        table[i] = value;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc_table(0xedb8_8320);
const CRC32C_TABLE: [u32; 256] = make_crc_table(0x82f6_3b78);

#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_hw(value: u32, data: u64, bytes: u32) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u16, _mm_crc32_u32, _mm_crc32_u64};
    match bytes {
        1 => _mm_crc32_u8(value, data as u8),
        2 => _mm_crc32_u16(value, data as u16),
        4 => _mm_crc32_u32(value, data as u32),
        _ => _mm_crc32_u64(value as u64, data) as u32,
    }
}

/// The CRC-32 (IEEE 802.3) that gzip trailers use.
pub fn crc32(data: &[u8]) -> u32 {
    !data
        .iter()
        .fold(!0, |value, &byte| crc_sw(value, byte as u64, 1, false))
}

fn crc_sw(mut value: u32, data: u64, bytes: u32, castagnoli: bool) -> u32 {
    let table = if castagnoli {
        &CRC32C_TABLE
    } else {
        &CRC32_TABLE
    };
    for index in 0..bytes {
        let byte = (data >> (8 * index)) as u8;
        value = (value >> 8) ^ table[((value as u8) ^ byte) as usize];
    }
    value
}

#[inline]
pub(super) fn crc(value: u32, data: u64, bytes: u32, castagnoli: bool) -> u32 {
    if castagnoli && std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: SSE4.2 support is checked at runtime above.
        return unsafe { crc32c_hw(value, data, bytes) };
    }
    crc_sw(value, data, bytes, castagnoli)
}

/// Checks natural alignment for exclusive/atomic memory operations.
#[inline]
fn check_aligned(va: u64, bytes: usize, access: Access) -> Result<(), Fault> {
    if va & (bytes as u64 - 1) != 0 {
        Err(Fault::Abort {
            va,
            code: ALIGNMENT,
            access,
            cache: false,
        })
    } else {
        Ok(())
    }
}

impl Cpu {
    /// Base address of a memory operand, checking SP alignment.
    #[inline]
    pub(super) fn base(&self, rn: u8) -> Result<u64, Fault> {
        if rn != 31 {
            return Ok(self.x[rn as usize]);
        }
        let check = self.regime.sctlr >> if self.el == 0 { 4 } else { 3 } & 1 != 0;
        if check && self.sp & 15 != 0 {
            Err(Fault::SpAlignment)
        } else {
            Ok(self.sp)
        }
    }

    /// Effective address and the value to write back to the base, if any.
    #[inline]
    fn address(&self, rn: u8, address: Address) -> Result<(u64, Option<u64>), Fault> {
        Ok(match address {
            Address::Immediate { offset, index } => {
                let base = self.base(rn)?;
                let moved = base.wrapping_add(offset as i64 as u64);
                match index {
                    Index::Offset => (moved, None),
                    Index::Pre => (moved, Some(moved)),
                    Index::Post => (base, Some(moved)),
                }
            }
            Address::Register { rm, option, shift } => (
                self.base(rn)?
                    .wrapping_add(extend(self.reg(rm), option, shift)),
                None,
            ),
            Address::Literal { offset } => (self.pc.wrapping_add(offset as i64 as u64), None),
        })
    }

    #[inline]
    fn write_loaded(&mut self, rt: u8, value: u128, size: u8, data: Data) {
        let bits = 8 << size;
        match data {
            Data::Zero => self.set_reg(rt, value as u64),
            Data::Sign32 => self.set_reg(rt, sign_extend(value as u64, bits) as u32 as u64),
            Data::Sign64 => self.set_reg(rt, sign_extend(value as u64, bits)),
            Data::Vector => self.v[rt as usize] = value,
        }
    }

    /// PSCI over HVC, supporting SMP bring-up, hotplug and system shutdown.
    #[cold]
    fn firmware_call(&mut self, board: &Board) -> Result<(), Fault> {
        let function = self.x[0] as u32;
        self.x[0] = match function {
            PSCI_VERSION => 2,
            PSCI_CPU_OFF => return Err(Fault::CpuOff),
            PSCI_CPU_ON_32 | PSCI_CPU_ON_64 => {
                let is_32 = function == PSCI_CPU_ON_32;
                let mask = |v: u64| if is_32 { v as u32 as u64 } else { v };
                let target = mask(self.x[1]);
                let entry = mask(self.x[2]);
                let context = mask(self.x[3]);
                if let Some(id) = cpu_at(target) {
                    match board.cpu_on(id, entry, context) {
                        Ok(()) => PSCI_SUCCESS,
                        Err(true) => PSCI_ALREADY_ON,
                        Err(false) => PSCI_INVALID_PARAMETERS,
                    }
                } else {
                    PSCI_INVALID_PARAMETERS
                }
            }
            PSCI_AFFINITY_INFO_32 | PSCI_AFFINITY_INFO_64 => {
                let target = if function == PSCI_AFFINITY_INFO_32 {
                    self.x[1] as u32 as u64
                } else {
                    self.x[1]
                };
                match cpu_at(target).and_then(|id| board.cpu_is_on(id)) {
                    Some(true) => 0,  // ON
                    Some(false) => 1, // OFF
                    None => PSCI_INVALID_PARAMETERS,
                }
            }
            PSCI_MIGRATE_INFO_TYPE => 2,
            PSCI_SYSTEM_OFF => return Err(Fault::PowerOff),
            PSCI_SYSTEM_RESET => return Err(Fault::Reset),
            PSCI_FEATURES => match self.x[1] as u32 {
                PSCI_VERSION
                | PSCI_CPU_OFF
                | PSCI_CPU_ON_32
                | PSCI_CPU_ON_64
                | PSCI_AFFINITY_INFO_32
                | PSCI_AFFINITY_INFO_64
                | PSCI_MIGRATE_INFO_TYPE
                | PSCI_SYSTEM_OFF
                | PSCI_SYSTEM_RESET
                | PSCI_FEATURES => PSCI_SUCCESS,
                _ => PSCI_NOT_SUPPORTED,
            },
            _ => PSCI_NOT_SUPPORTED,
        };
        Ok(())
    }

    /// Executes one decoded instruction.
    pub fn execute(&mut self, board: &Board, insn: Insn) -> Result<(), Fault> {
        let pc = self.pc;
        let next = pc.wrapping_add(4);
        let target = |offset: i32| pc.wrapping_add(offset as i64 as u64);
        match insn {
            Insn::AddSubImm {
                wide,
                sub,
                flags,
                rd,
                rn,
                imm,
            } => {
                let (a, b) = (self.reg_sp(rn), imm as u64);
                let (result, nzcv) = add_with_carry(a, if sub { !b } else { b }, sub, wide);
                if flags {
                    self.nzcv = nzcv;
                    self.set_reg(rd, result);
                } else {
                    self.set_reg_sp(rd, result);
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
                let a = self.reg(rn);
                let result = trim(
                    match op {
                        Logic::And => a & imm,
                        Logic::Orr => a | imm,
                        Logic::Eor => a ^ imm,
                    },
                    wide,
                );
                if flags {
                    self.nzcv = negative_zero(result, wide);
                    self.set_reg(rd, result);
                } else {
                    self.set_reg_sp(rd, result);
                }
            }
            Insn::MoveWide {
                wide,
                op,
                rd,
                imm,
                shift,
            } => {
                let value = (imm as u64) << shift;
                let result = match op {
                    MoveWide::Inverted => !value,
                    MoveWide::Zero => value,
                    MoveWide::Keep => self.reg(rd) & !(0xffff << shift) | value,
                };
                self.set_reg(rd, trim(result, wide));
            }
            Insn::Bitfield {
                wide,
                op,
                rd,
                rn,
                immr,
                imms,
            } => {
                let result = bitfield(
                    op,
                    self.reg(rd),
                    self.reg(rn),
                    immr as u32,
                    imms as u32,
                    wide,
                );
                self.set_reg(rd, result);
            }
            Insn::Extract {
                wide,
                rd,
                rn,
                rm,
                lsb,
            } => {
                let (high, low) = (trim(self.reg(rn), wide), trim(self.reg(rm), wide));
                let size = if wide { 64 } else { 32 };
                let result = if lsb == 0 {
                    low
                } else {
                    low >> lsb | high << (size - lsb as u32)
                };
                self.set_reg(rd, trim(result, wide));
            }
            Insn::Adr { rd, page, offset } => {
                let value = if page {
                    (self.pc & !4095).wrapping_add((offset as i64 as u64) << 12)
                } else {
                    target(offset)
                };
                self.set_reg(rd, value);
            }
            Insn::LogicReg {
                wide,
                op,
                invert,
                flags,
                rd,
                rn,
                rm,
                shift: kind,
                amount,
            } => {
                let b = shift(self.reg(rm), kind, amount as u32, wide);
                let b = if invert { !b } else { b };
                let a = self.reg(rn);
                let result = trim(
                    match op {
                        Logic::And => a & b,
                        Logic::Orr => a | b,
                        Logic::Eor => a ^ b,
                    },
                    wide,
                );
                if flags {
                    self.nzcv = negative_zero(result, wide);
                }
                self.set_reg(rd, result);
            }
            Insn::AddSubShift {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                shift: kind,
                amount,
            } => {
                let b = shift(self.reg(rm), kind, amount as u32, wide);
                let (result, nzcv) =
                    add_with_carry(self.reg(rn), if sub { !b } else { b }, sub, wide);
                if flags {
                    self.nzcv = nzcv;
                }
                self.set_reg(rd, result);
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
                let b = extend(self.reg(rm), option, amount);
                let (result, nzcv) =
                    add_with_carry(self.reg_sp(rn), if sub { !b } else { b }, sub, wide);
                if flags {
                    self.nzcv = nzcv;
                    self.set_reg(rd, result);
                } else {
                    self.set_reg_sp(rd, result);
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
                let b = self.reg(rm);
                let carry = self.nzcv & C != 0;
                let (result, nzcv) =
                    add_with_carry(self.reg(rn), if sub { !b } else { b }, carry, wide);
                if flags {
                    self.nzcv = nzcv;
                }
                self.set_reg(rd, result);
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
                self.nzcv = if condition(self.nzcv, cond) {
                    let b = if imm {
                        operand as u64
                    } else {
                        self.reg(operand)
                    };
                    add_with_carry(self.reg(rn), if sub { !b } else { b }, sub, wide).1
                } else {
                    nzcv
                };
            }
            Insn::CondSelect {
                wide,
                op,
                rd,
                rn,
                rm,
                cond,
            } => {
                let result = if condition(self.nzcv, cond) {
                    self.reg(rn)
                } else {
                    let value = self.reg(rm);
                    match op {
                        Select::Plain => value,
                        Select::Increment => value.wrapping_add(1),
                        Select::Invert => !value,
                        Select::Negate => value.wrapping_neg(),
                    }
                };
                self.set_reg(rd, trim(result, wide));
            }
            Insn::Multiply {
                wide,
                op,
                sub,
                rd,
                rn,
                rm,
                ra,
            } => {
                let (a, b) = (self.reg(rn), self.reg(rm));
                let product = match op {
                    Multiply::Low => a.wrapping_mul(b),
                    Multiply::SignedLong => (a as i32 as i64).wrapping_mul(b as i32 as i64) as u64,
                    Multiply::UnsignedLong => (a as u32 as u64) * (b as u32 as u64),
                    Multiply::SignedHigh => ((a as i64 as i128 * b as i64 as i128) >> 64) as u64,
                    Multiply::UnsignedHigh => ((a as u128 * b as u128) >> 64) as u64,
                };
                let result = match op {
                    Multiply::SignedHigh | Multiply::UnsignedHigh => product,
                    _ if sub => self.reg(ra).wrapping_sub(product),
                    _ => self.reg(ra).wrapping_add(product),
                };
                self.set_reg(rd, trim(result, wide));
            }
            Insn::Binary {
                wide,
                op,
                rd,
                rn,
                rm,
            } => {
                let (a, b) = (trim(self.reg(rn), wide), trim(self.reg(rm), wide));
                let result = match op {
                    Binary::Udiv => a.checked_div(b).unwrap_or(0),
                    Binary::Sdiv if b == 0 => 0,
                    Binary::Sdiv if wide => (a as i64).wrapping_div(b as i64) as u64,
                    Binary::Sdiv => (a as i32).wrapping_div(b as i32) as u64,
                    Binary::Shift(kind) => {
                        shift(a, kind, b as u32 & if wide { 63 } else { 31 }, wide)
                    }
                    Binary::Crc { size, castagnoli } => {
                        crc(a as u32, self.reg(rm), 1 << size, castagnoli) as u64
                    }
                };
                self.set_reg(rd, trim(result, wide));
            }
            Insn::Unary { wide, op, rd, rn } => {
                let a = trim(self.reg(rn), wide);
                let result = match (op, wide) {
                    (Unary::Rbit, true) => a.reverse_bits(),
                    (Unary::Rbit, false) => (a as u32).reverse_bits() as u64,
                    (Unary::Rev16, _) => {
                        (a & 0x00ff_00ff_00ff_00ff) << 8 | a >> 8 & 0x00ff_00ff_00ff_00ff
                    }
                    (Unary::Rev32, _) => a.swap_bytes().rotate_left(32),
                    (Unary::Rev, true) => a.swap_bytes(),
                    (Unary::Rev, false) => (a as u32).swap_bytes() as u64,
                    (Unary::Clz, true) => a.leading_zeros() as u64,
                    (Unary::Clz, false) => (a as u32).leading_zeros() as u64,
                    (Unary::Cls, true) => ((a ^ (a as i64 >> 1) as u64).leading_zeros() - 1) as u64,
                    (Unary::Cls, false) => {
                        let a = a as u32;
                        ((a ^ (a as i32 >> 1) as u32).leading_zeros() - 1) as u64
                    }
                };
                self.set_reg(rd, trim(result, wide));
            }

            Insn::Branch { link, offset } => {
                if link {
                    self.x[30] = next;
                }
                self.pc = target(offset);
                return Ok(());
            }
            Insn::BranchCond { cond, offset } => {
                self.pc = if condition(self.nzcv, cond) {
                    target(offset)
                } else {
                    next
                };
                return Ok(());
            }
            Insn::CompareBranch {
                wide,
                nonzero,
                rt,
                offset,
            } => {
                let taken = (trim(self.reg(rt), wide) != 0) == nonzero;
                self.pc = if taken { target(offset) } else { next };
                return Ok(());
            }
            Insn::TestBranch {
                nonzero,
                rt,
                bit,
                offset,
            } => {
                let taken = (self.reg(rt) >> bit & 1 != 0) == nonzero;
                self.pc = if taken { target(offset) } else { next };
                return Ok(());
            }
            Insn::BranchReg { link, rn } => {
                let destination = self.reg(rn);
                if link {
                    self.x[30] = next;
                }
                self.pc = destination;
                return Ok(());
            }
            Insn::Svc(imm) => return Err(Fault::Svc(imm)),
            Insn::Brk(imm) => return Err(Fault::Brk(imm)),
            // PSCI uses the HVC conduit. No EL2 or EL3 exists otherwise.
            Insn::Hvc(_) if self.el == 1 => self.firmware_call(board)?,
            Insn::Hvc(_) | Insn::Smc(_) => return Err(Fault::Undefined),
            Insn::Eret => {
                if self.el == 0 {
                    return Err(Fault::Undefined);
                }
                self.wait_pending_tlbi(board);
                self.exception_return();
                return Ok(());
            }
            Insn::Hint(2) => {
                // SCTLR_EL1.nTWE (bit 18) == 0 traps EL0 WFE to EL1.
                if self.el == 0 && self.regime.sctlr & (1 << 18) == 0 {
                    return Err(Fault::WfiTrap { wfe: true });
                }
                std::hint::spin_loop();
                self.sync_tlb(board);
            }
            Insn::Hint(1) => {
                std::hint::spin_loop();
                self.sync_tlb(board);
            }
            Insn::Hint(_) | Insn::Prefetch => (),
            Insn::Barrier(kind) => match kind {
                super::decode::BarrierKind::DmbLd | super::decode::BarrierKind::DmbSt => {
                    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::AcqRel);
                }
                super::decode::BarrierKind::DmbFull => {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
                super::decode::BarrierKind::Dsb => {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    self.sync_tlb(board);
                    self.wait_pending_tlbi(board);
                    self.sync_code_epoch();
                }
                super::decode::BarrierKind::Isb => {
                    self.sync_tlb(board);
                    self.sync_code_epoch();
                }
            },
            Insn::Wfi => {
                // SCTLR_EL1.nTWI (bit 16) == 0 traps EL0 WFI to EL1.
                if self.el == 0 && self.regime.sctlr & (1 << 16) == 0 {
                    return Err(Fault::WfiTrap { wfe: false });
                }
                self.pc = next;
                if !self.stepping() {
                    self.wait(board);
                }
                return Ok(());
            }
            Insn::Clrex => self.exclusive = None,
            Insn::MsrImm { op1, crm, op2 } => self.pstate_write(op1, crm, op2)?,
            Insn::System {
                read: true,
                key,
                rt,
            } => {
                let value = self.system_read(board, key, rt)?;
                self.set_reg(rt, value);
            }
            Insn::System {
                read: false,
                key,
                rt,
            } => self.system_write(board, key, rt)?,

            Insn::Load {
                size,
                data,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                if data == Data::Vector {
                    self.check_fp()?;
                }
                let (va, writeback) = self.address(rn, address)?;
                let user = self.el == 0 || unprivileged;
                let value = self.load(board, va, 1 << size, user)?;
                self.write_loaded(rt, value, size, data);
                if let Some(base) = writeback {
                    self.set_reg_sp(rn, base);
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
                let value = if vector {
                    self.check_fp()?;
                    self.v[rt as usize]
                } else {
                    self.reg(rt) as u128
                };
                let (va, writeback) = self.address(rn, address)?;
                let user = self.el == 0 || unprivileged;
                self.store(board, va, 1 << size, value, user)?;
                if let Some(base) = writeback {
                    self.set_reg_sp(rn, base);
                }
            }
            Insn::LoadPair { .. } | Insn::StorePair { .. } => self.exec_pair(board, insn)?,
            Insn::LoadExclusive { .. } | Insn::StoreExclusive { .. } => {
                self.exec_exclusive(board, insn)?
            }
            Insn::Cas {
                size,
                pair,
                rs,
                rt,
                rn,
            } => self.exec_cas(board, size, pair, rs, rt, rn)?,
            Insn::Atomic {
                size,
                op,
                rs,
                rt,
                rn,
            } => self.exec_atomic(board, size, op, rs, rt, rn)?,

            Insn::FpUnary { .. }
            | Insn::FpBinary { .. }
            | Insn::FpMulAdd { .. }
            | Insn::FpCompare { .. }
            | Insn::FpCondCompare { .. }
            | Insn::FpCondSelect { .. }
            | Insn::FpImm { .. }
            | Insn::FpConvert { .. }
            | Insn::FpToInt { .. }
            | Insn::IntToFp { .. }
            | Insn::FpMoveGeneral { .. } => {
                self.check_fp()?;
                self.float(insn);
            }
            Insn::Crypto { op, rd, rn, rm } => {
                if !self.profile.has_crypto() {
                    return Err(Fault::Undefined);
                }
                self.check_fp()?;
                let d = self.v[rd as usize];
                let n = self.v[rn as usize];
                let m = self.v[rm as usize];
                self.v[rd as usize] = super::crypto::execute(op, d, n, m);
            }
            Insn::Simd(word) => simd::execute(self, board, word)?,
            Insn::Undefined => return Err(Fault::Undefined),
            Insn::Trap => return self.execute_trapped(board),
        }
        self.pc = next;
        Ok(())
    }

    fn exec_pair(&mut self, board: &Board, insn: Insn) -> Result<(), Fault> {
        match insn {
            Insn::LoadPair {
                size,
                data,
                rt,
                rt2,
                rn,
                offset,
                index,
            } => {
                if data == Data::Vector {
                    self.check_fp()?;
                }
                let (va, writeback) = self.address(rn, Address::Immediate { offset, index })?;
                let (bytes, user) = (1u64 << size, self.el == 0);
                let (first, second) = if size < 4 {
                    let both = self.load(board, va, 2 * bytes as usize, user)?;
                    let mask = (1u128 << (8 * bytes)) - 1;
                    (both & mask, both >> (8 * bytes))
                } else {
                    self.probe_read_range(board, va, 32, user)?;
                    let first = self.load(board, va, 16, user)?;
                    let second = self.load(board, va.wrapping_add(16), 16, user)?;
                    (first, second)
                };
                self.write_loaded(rt, first, size, data);
                self.write_loaded(rt2, second, size, data);
                if let Some(base) = writeback {
                    self.set_reg_sp(rn, base);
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
                let (first, second) = if vector {
                    self.check_fp()?;
                    (self.v[rt as usize], self.v[rt2 as usize])
                } else {
                    (self.reg(rt) as u128, self.reg(rt2) as u128)
                };
                let (va, writeback) = self.address(rn, Address::Immediate { offset, index })?;
                let (bytes, user) = (1u64 << size, self.el == 0);
                if size < 4 {
                    let mask = (1u128 << (8 * bytes)) - 1;
                    let both = first & mask | second << (8 * bytes);
                    self.store(board, va, 2 * bytes as usize, both, user)?;
                } else {
                    self.probe_write_range(board, va, 32, user)?;
                    self.store(board, va, 16, first, user)?;
                    self.store(board, va.wrapping_add(16), 16, second, user)?;
                }
                if let Some(base) = writeback {
                    self.set_reg_sp(rn, base);
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn exec_exclusive(&mut self, board: &Board, insn: Insn) -> Result<(), Fault> {
        match insn {
            Insn::LoadExclusive {
                size,
                pair,
                exclusive,
                rt,
                rt2,
                rn,
            } => {
                let va = self.base(rn)?;
                let bytes = 1usize << (size + pair as u8);
                check_aligned(va, bytes, Access::Read)?;
                let value = if exclusive {
                    let (value, pa, epoch) =
                        self.atomic_load_exclusive(board, va, bytes, self.el == 0)?;
                    self.exclusive = Some(super::Exclusive {
                        va,
                        pa,
                        bytes: bytes as u8,
                        value,
                        epoch,
                    });
                    value
                } else {
                    self.atomic_load(board, va, bytes, self.el == 0)?.0
                };
                if pair {
                    let half = 8 << size;
                    let low = value & ((1u128 << half) - 1);
                    self.set_reg(rt, low as u64);
                    self.set_reg(rt2, (value >> half) as u64);
                } else {
                    self.set_reg(rt, value as u64);
                }
            }
            Insn::StoreExclusive {
                size,
                pair,
                exclusive,
                rs,
                rt,
                rt2,
                rn,
            } => {
                let va = self.base(rn)?;
                let bytes = 1usize << (size + pair as u8);
                let mon = if exclusive {
                    match self.exclusive.take() {
                        Some(m) if m.va == va && m.bytes == bytes as u8 => Some(m),
                        _ => {
                            // A store that fails the monitor check touches no memory
                            // and so reports no fault, as on the reference.
                            self.set_reg(rs, 1);
                            return Ok(());
                        }
                    }
                } else {
                    None
                };
                check_aligned(va, bytes, Access::Write)?;
                let half = 8 << size;
                let value = if pair {
                    self.reg(rt) as u128 & ((1u128 << half) - 1) | (self.reg(rt2) as u128) << half
                } else {
                    self.reg(rt) as u128
                };
                if let Some(mon) = mon {
                    let ok = self.store_exclusive(board, mon, value)?;
                    self.set_reg(rs, u64::from(!ok));
                } else {
                    self.atomic_store_release(board, va, bytes, value, self.el == 0)?;
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn exec_cas(
        &mut self,
        board: &Board,
        size: u8,
        pair: bool,
        rs: u8,
        rt: u8,
        rn: u8,
    ) -> Result<(), Fault> {
        if !self.profile.has_lse() {
            return Err(Fault::Undefined);
        }
        let va = self.base(rn)?;
        let bytes = 1usize << (size + pair as u8);
        check_aligned(va, bytes, Access::Write)?;
        if pair {
            let half = 8 << size;
            let mask = (1u128 << half) - 1;
            let expected =
                (self.reg(rs) as u128 & mask) | ((self.reg(rs + 1) as u128 & mask) << half);
            let new = (self.reg(rt) as u128 & mask) | ((self.reg(rt + 1) as u128 & mask) << half);
            let (_, old) = self.atomic_cas(board, va, bytes, None, expected, new)?;
            self.set_reg(rs, (old & mask) as u64);
            self.set_reg(rs + 1, (old >> half) as u64);
        } else {
            let mask = if bytes == 8 {
                u64::MAX as u128
            } else {
                (1u128 << (8 * bytes)) - 1
            };
            let expected = self.reg(rs) as u128 & mask;
            let new = self.reg(rt) as u128 & mask;
            let (_, old) = self.atomic_cas(board, va, bytes, None, expected, new)?;
            self.set_reg(rs, old as u64);
        }
        Ok(())
    }

    fn exec_atomic(
        &mut self,
        board: &Board,
        size: u8,
        op: AtomicOp,
        rs: u8,
        rt: u8,
        rn: u8,
    ) -> Result<(), Fault> {
        if !self.profile.has_lse() {
            return Err(Fault::Undefined);
        }
        let va = self.base(rn)?;
        let bytes = 1usize << size;
        check_aligned(va, bytes, Access::Write)?;
        let operand = self.reg(rs);
        let old = self.atomic_rmw(board, va, bytes, op, operand)?;
        self.set_reg(rt, old);
        Ok(())
    }

    /// Scalar floating point. None of these instructions can fault.
    fn float(&mut self, insn: Insn) {
        let mask = |double: bool| if double { u64::MAX } else { 0xffff_ffff };
        let (fpcr, mut fpsr) = (self.fpcr, self.fpsr);
        let get = |cpu: &Cpu, r: u8, double: bool| cpu.v[r as usize] as u64 & mask(double);
        match insn {
            Insn::FpUnary { double, op, rd, rn } => {
                let result = fp::unary(op, get(self, rn, double), double, fpcr, &mut fpsr);
                self.v[rd as usize] = result as u128;
            }
            Insn::FpBinary {
                double,
                op,
                rd,
                rn,
                rm,
            } => {
                let (a, b) = (get(self, rn, double), get(self, rm, double));
                self.v[rd as usize] = fp::binary(op, a, b, double, fpcr, &mut fpsr) as u128;
            }
            Insn::FpMulAdd {
                double,
                neg_product,
                neg_addend,
                rd,
                rn,
                rm,
                ra,
            } => {
                let sign = if double { 1 << 63 } else { 1 << 31 };
                let addend = get(self, ra, double) ^ if neg_addend { sign } else { 0 };
                let n = get(self, rn, double) ^ if neg_product { sign } else { 0 };
                let m = get(self, rm, double);
                self.v[rd as usize] = fp::mul_add(addend, n, m, double, fpcr, &mut fpsr) as u128;
            }
            Insn::FpCompare {
                double,
                signaling,
                zero,
                rn,
                rm,
            } => {
                let b = if zero { 0 } else { get(self, rm, double) };
                self.nzcv =
                    fp::compare(get(self, rn, double), b, double, signaling, fpcr, &mut fpsr);
            }
            Insn::FpCondCompare {
                double,
                signaling,
                rn,
                rm,
                nzcv,
                cond,
            } => {
                self.nzcv = if condition(self.nzcv, cond) {
                    let (a, b) = (get(self, rn, double), get(self, rm, double));
                    fp::compare(a, b, double, signaling, fpcr, &mut fpsr)
                } else {
                    nzcv
                };
            }
            Insn::FpCondSelect {
                double,
                rd,
                rn,
                rm,
                cond,
            } => {
                let source = if condition(self.nzcv, cond) { rn } else { rm };
                self.v[rd as usize] = get(self, source, double) as u128;
            }
            Insn::FpImm { double, rd, imm8 } => {
                self.v[rd as usize] = fp::expand_immediate(imm8, double) as u128;
            }
            Insn::FpConvert { from, to, rd, rn } => {
                let value = self.v[rn as usize] as u64 & ones(8 << from);
                self.v[rd as usize] = fp::convert(value, from, to, fpcr, &mut fpsr) as u128;
            }
            Insn::FpToInt {
                wide,
                double,
                signed,
                round,
                fbits,
                rd,
                rn,
            } => {
                let bits = if wide { 64 } else { 32 };
                let value = get(self, rn, double);
                let result = fp::to_fixed(
                    value,
                    fp::FixedSpec {
                        double,
                        signed,
                        round: Some(round),
                        fbits: fbits as u32,
                        width: bits,
                    },
                    fpcr,
                    &mut fpsr,
                );
                self.set_reg(rd, result);
            }
            Insn::IntToFp {
                wide,
                double,
                signed,
                fbits,
                rd,
                rn,
            } => {
                let bits = if wide { 64 } else { 32 };
                let value = self.reg(rn);
                self.v[rd as usize] =
                    fp::from_fixed(value, bits, signed, fbits as u32, double, fpcr, &mut fpsr)
                        as u128;
            }
            Insn::FpMoveGeneral {
                to_general,
                size,
                high,
                rd,
                rn,
            } => {
                if to_general {
                    let value = self.v[rn as usize] >> if high { 64 } else { 0 };
                    self.set_reg(rd, value as u64 & ones(8 << size));
                } else if high {
                    self.v[rd as usize] =
                        self.v[rd as usize] & u64::MAX as u128 | (self.reg(rn) as u128) << 64;
                } else {
                    self.v[rd as usize] = (self.reg(rn) & ones(8 << size)) as u128;
                }
            }
            _ => unreachable!(),
        }
        self.fpsr = fpsr;
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{machine, run};
    use super::*;

    #[test]
    fn carries_and_overflow() {
        assert_eq!(
            add_with_carry(0x7fff_ffff, 0, true, false),
            (0x8000_0000, N | V)
        );
        assert_eq!(add_with_carry(u64::MAX, 0, true, true), (0, Z | C));
        assert_eq!(add_with_carry(0, !1, true, true), (u64::MAX, N));
        assert_eq!(add_with_carry(5, !5, true, true), (0, Z | C));
        assert_eq!(
            add_with_carry(1 << 63, 1 << 63, false, true),
            (0, Z | C | V)
        );
        assert_eq!(add_with_carry(0xffff_ffff, 1, false, false), (0, Z | C));
    }

    #[test]
    fn conditions() {
        assert!(condition(Z, 0) && !condition(Z, 1));
        assert!(condition(C, 8) && !condition(C | Z, 8));
        assert!(condition(N | V, 10) && !condition(N, 10));
        assert!(condition(0, 12) && !condition(Z, 12));
        assert!(condition(0, 14) && condition(0, 15));
    }

    #[test]
    fn bitfields() {
        // UBFX, SBFX, LSL alias, BFI, and a 32-bit sign extension.
        assert_eq!(bitfield(Bitfield::Unsigned, 0, 0xabcd, 4, 11, true), 0xbc);
        assert_eq!(
            bitfield(Bitfield::Signed, 0, 0x80, 4, 7, true),
            u64::MAX << 3
        );
        assert_eq!(bitfield(Bitfield::Unsigned, 0, 3, 60, 59, true), 0x30);
        assert_eq!(bitfield(Bitfield::Insert, 0xffff, 0x5, 56, 3, true), 0xf5ff);
        assert_eq!(
            bitfield(Bitfield::Signed, 0, 0x80, 0, 7, false),
            0xffff_ff80
        );
    }

    #[test]
    fn extends_and_checksums() {
        assert_eq!(extend(0x1ff, 0, 0), 0xff);
        assert_eq!(extend(0x80, 4, 2), 0xffff_ffff_ffff_fe00);
        assert_eq!(extend(0xffff_ffff_8000_0000, 6, 0), 0xffff_ffff_8000_0000);
        assert_eq!(extend(u64::MAX, 3, 1), u64::MAX << 1);
        // The standard check value, computed over "123456789".
        let run = |castagnoli| {
            !b"123456789"
                .iter()
                .fold(!0, |c, &b| crc(c, b as u64, 1, castagnoli))
        };
        assert_eq!((run(false), run(true)), (0xcbf4_3926, 0xe306_9283));
        assert_eq!(
            crc(!0, 0x3837_3635_3433_3231, 8, false),
            crc(crc(!0, 0x3433_3231, 4, false), 0x3837_3635, 4, false)
        );
        // Hardware SSE4.2 CRC32C and the table fallback must agree for every width.
        for bytes in [1, 2, 4, 8] {
            assert_eq!(
                crc(0x1234_5678, 0xdead_beef_cafe_babe, bytes, true),
                crc_sw(0x1234_5678, 0xdead_beef_cafe_babe, bytes, true)
            );
        }
    }

    #[test]
    fn stack_pointer_and_zero_register() {
        let (mut cpu, board) = machine();
        // add sp, sp, #32; mov x0, sp; cmp x0, x0; cset x1, eq; adds xzr.
        run(
            &mut cpu,
            &board,
            &[0x910083ff, 0x910003e0, 0xeb00001f, 0x9a9f17e1],
        );
        assert_eq!((cpu.sp, cpu.x[0], cpu.x[1], cpu.reg(31)), (32, 32, 1, 0));
    }

    #[test]
    fn arithmetic() {
        let (mut cpu, board) = machine();
        cpu.x[1] = 7;
        cpu.x[2] = (-3i64) as u64;
        // sdiv x0, x1, x2; udiv w3, w1, wzr; smulh x4, x2, x2; madd x5, x1, x1, x1.
        run(
            &mut cpu,
            &board,
            &[0x9ac20c20, 0x1adf0823, 0x9b427c44, 0x9b010425],
        );
        assert_eq!(
            (cpu.x[0], cpu.x[3], cpu.x[4], cpu.x[5]),
            ((-2i64) as u64, 0, 0, 56)
        );
        cpu.x[1] = 1 << 63;
        cpu.x[2] = u64::MAX;
        // sdiv x0, x1, x2 overflows to the dividend; clz and cls.
        run(&mut cpu, &board, &[0x9ac20c20, 0xdac01043, 0xdac01424]);
        assert_eq!((cpu.x[0], cpu.x[3], cpu.x[4]), (1 << 63, 0, 0));
        cpu.x[1] = 0x0123_4567_89ab_cdef;
        // rev x0, x1; rev16 w2, w1; rbit w3, w1; extr x4, x1, x1, #8.
        run(
            &mut cpu,
            &board,
            &[0xdac00c20, 0x5ac00422, 0x5ac00023, 0x93c12024],
        );
        assert_eq!(cpu.x[0], 0xefcd_ab89_6745_2301);
        assert_eq!((cpu.x[2], cpu.x[3]), (0xab89_efcd, 0xf7b3_d591));
        assert_eq!(cpu.x[4], 0xef01_2345_6789_abcd);
    }

    #[test]
    fn branches_link_and_test() {
        let (mut cpu, board) = machine();
        let start = cpu.pc;
        run(&mut cpu, &board, &[0x94000004]);
        assert_eq!((cpu.pc, cpu.x[30]), (start + 16, start + 4));
        cpu.x[3] = 1 << 40;
        // tbnz x3, #40, +8 taken; then cbz w3, +8 taken because W3 is zero.
        run(&mut cpu, &board, &[0xb7400043]);
        assert_eq!(cpu.pc, start + 24);
        run(&mut cpu, &board, &[0x34000043]);
        assert_eq!(cpu.pc, start + 32);
        cpu.x[5] = start;
        run(&mut cpu, &board, &[0xd63f00a0]);
        assert_eq!((cpu.pc, cpu.x[30]), (start, start + 36));
    }

    #[test]
    fn loads_extend_and_write_back() {
        let (mut cpu, board) = machine();
        let data = 0x4000_2000;
        board
            .ram
            .write_bytes(data, &0x8000_0000_ffff_8080u64.to_le_bytes())
            .unwrap();
        cpu.x[1] = data;
        // ldrsb w0, [x1]; ldrsh x2, [x1]; ldrsw x3, [x1, #4]; ldr x4, [x1], #8.
        run(
            &mut cpu,
            &board,
            &[0x39c00020, 0x79800022, 0xb9800423, 0xf8408424],
        );
        assert_eq!((cpu.x[0], cpu.x[2]), (0xffff_ff80, 0xffff_ffff_ffff_8080));
        assert_eq!(
            (cpu.x[3], cpu.x[4]),
            (0xffff_ffff_8000_0000, 0x8000_0000_ffff_8080)
        );
        assert_eq!(cpu.x[1], data + 8);
        cpu.sp = data + 0x100;
        cpu.x[29] = 1;
        cpu.x[30] = 2;
        // stp x29, x30, [sp, #-16]!; ldp x5, x6, [sp], #16.
        run(&mut cpu, &board, &[0xa9bf7bfd, 0xa8c11be5]);
        assert_eq!((cpu.x[5], cpu.x[6], cpu.sp), (1, 2, data + 0x100));
    }

    #[test]
    fn exclusive_pairs() {
        let (mut cpu, board) = machine();
        cpu.x[1] = 0x4000_3000;
        cpu.x[2] = 0x1234;
        // stxr w3, x2, [x1] fails with no reservation.
        run(&mut cpu, &board, &[0xc8037c22]);
        assert_eq!((cpu.x[3], board.ram.read_u64(0x4000_3000)), (1, Some(0)));
        // ldxr x4, [x1]; stxr w3, x2, [x1] succeeds once.
        run(&mut cpu, &board, &[0xc85f7c24, 0xc8037c22, 0xc8037c22]);
        assert_eq!(
            (cpu.x[3], board.ram.read_u64(0x4000_3000)),
            (1, Some(0x1234))
        );
        // An unaligned exclusive access takes an alignment fault.
        cpu.sys.vbar = 0x4000_8000;
        cpu.x[1] = 0x4000_3001;
        run(&mut cpu, &board, &[0xc85f7c24]);
        assert_eq!(cpu.sys.esr & 0x3f, ALIGNMENT as u64);
    }

    #[test]
    fn stack_alignment_check() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        cpu.regime.sctlr |= 1 << 3;
        cpu.sp = 0x4000_4008;
        run(&mut cpu, &board, &[0xf94003e0]);
        assert_eq!(cpu.sys.esr >> 26, 0x26);
    }

    #[test]
    fn firmware_interface() {
        let (mut cpu, board) = machine();
        cpu.x[0] = PSCI_VERSION as u64;
        run(&mut cpu, &board, &[0xd4000002]);
        assert_eq!(cpu.x[0], 2);
        cpu.x[0] = 0x1234;
        run(&mut cpu, &board, &[0xd4000002]);
        assert_eq!(cpu.x[0], u64::MAX);
        cpu.x[0] = PSCI_SYSTEM_OFF as u64;
        assert_eq!(cpu.execute(&board, Insn::Hvc(0)), Err(Fault::PowerOff));
        cpu.el = 0;
        assert_eq!(cpu.execute(&board, Insn::Hvc(0)), Err(Fault::Undefined));
    }

    #[test]
    fn cross_page_stores_abort_precisely() {
        let (mut cpu, board) = machine();
        cpu.sys.cpacr = 3 << 20;
        cpu.sys.vbar = 0x4000_8000;
        // Last page of the 1 MiB RAM ends at 0x4010_0000; 0x4010_0000 is unmapped.
        let end = 0x4010_0000u64;
        // 1) Cross-page 8-byte STR straddling RAM end: RAM bytes must stay zero.
        cpu.x[1] = end - 4;
        cpu.x[2] = 0xdead_beef_cafe_babe;
        // str x2, [x1]
        run(&mut cpu, &board, &[0xf900_0022]);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(cpu.sys.far, end);
        let mut tail = [0u8; 4];
        board.ram.read_bytes(end - 4, &mut tail).unwrap();
        assert_eq!(tail, [0, 0, 0, 0]);

        // 2) Cross-page 32-byte STP Q0, Q1 straddling RAM end: RAM bytes stay zero,
        //    and FAR reports the second page (end).
        cpu.pc = 0x4000_0000;
        cpu.v[0] = u128::MAX;
        cpu.v[1] = u128::MAX;
        cpu.x[1] = end - 16;
        // stp q0, q1, [x1]
        run(&mut cpu, &board, &[0xad00_0420]);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(cpu.sys.far, end);
        let mut tail16 = [0u8; 16];
        board.ram.read_bytes(end - 16, &mut tail16).unwrap();
        assert!(tail16.iter().all(|&b| b == 0));

        // 3) 32-byte STP Q0, Q1 where BOTH pages are unmapped: FAR must report
        //    the first faulting address (va), not va + 31.
        cpu.pc = 0x4000_0000;
        cpu.x[1] = 0x9000_0ff0;
        run(&mut cpu, &board, &[0xad00_0420]);
        assert_eq!(cpu.sys.esr >> 26, 0x25);
        assert_eq!(cpu.sys.far, 0x9000_0ff0);
    }

    #[test]
    fn lse_atomics_and_profile_gating() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        let data = 0x4000_2000u64;
        cpu.x[2] = data;
        // cas x0, x1, [x2] (0xc8a0_7c41) is Undefined on Cortex-A57.
        run(&mut cpu, &board, &[0xc8a0_7c41]);
        assert_eq!(cpu.sys.esr >> 26, 0x00);

        // Enable Neoverse-N1 (ARMv8.1 LSE).
        cpu.profile = super::super::Profile::NeoverseN1;
        cpu.pc = 0x4000_0000;
        board.ram.write_bytes(data, &10u64.to_le_bytes()).unwrap();
        cpu.x[0] = 99; // wrong expected
        cpu.x[1] = 42;
        run(&mut cpu, &board, &[0xc8a0_7c41]);
        assert_eq!(cpu.x[0], 10);
        assert_eq!(board.ram.read_u64(data), Some(10));

        // Now x0 == 10 matches: CAS replaces memory with 42 and returns old value 10.
        cpu.pc = 0x4000_0000;
        run(&mut cpu, &board, &[0xc8a0_7c41]);
        assert_eq!(cpu.x[0], 10);
        assert_eq!(board.ram.read_u64(data), Some(42));

        // ldadd x0, x1, [x2] (0xf820_0041): adds 10 to 42 -> 52, returns 42 in x1.
        cpu.pc = 0x4000_0000;
        run(&mut cpu, &board, &[0xf820_0041]);
        assert_eq!(cpu.x[1], 42);
        assert_eq!(board.ram.read_u64(data), Some(52));

        // swp x0, x1, [x2] (0xf820_8041): swaps 10 into memory, returns 52 in x1.
        cpu.pc = 0x4000_0000;
        run(&mut cpu, &board, &[0xf820_8041]);
        assert_eq!(cpu.x[1], 52);
        assert_eq!(board.ram.read_u64(data), Some(10));
    }

    #[test]
    fn crypto_profile_and_fp_trapping() {
        let (mut cpu, board) = machine();
        cpu.sys.vbar = 0x4000_8000;
        // aese v1.16b, v2.16b = 0x4e28_4841.
        // On Cortex-A57, unallocated encoding precedes FP-disabled trap -> EC=0x00.
        cpu.sys.cpacr = 0;
        run(&mut cpu, &board, &[0x4e28_4841]);
        assert_eq!(cpu.sys.esr >> 26, 0x00);

        // On Neoverse-N1 with FP disabled -> EC=0x07 (FpDisabled).
        cpu.profile = super::super::Profile::NeoverseN1;
        cpu.pc = 0x4000_0000;
        run(&mut cpu, &board, &[0x4e28_4841]);
        assert_eq!(cpu.sys.esr >> 26, 0x07);

        // With FP enabled, executes cleanly and updates v1.
        cpu.sys.cpacr = 3 << 20;
        cpu.v[1] = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff;
        cpu.v[2] = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
        cpu.pc = 0x4000_0000;
        run(&mut cpu, &board, &[0x4e28_4841]);
        assert_eq!(
            cpu.v[1],
            super::super::crypto::execute(
                super::super::decode::CryptoOp::Aese,
                0x0011_2233_4455_6677_8899_aabb_ccdd_eeff,
                0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100,
                0,
            )
        );
    }
}
