//! A64 decoder for the ARMv8.0-A base instruction set.
//!
//! `decode` is a pure function from an encoding to a typed instruction. It
//! follows the encoding index of the Arm Architecture Reference Manual, group
//! by group. Encodings that ARMv8.0 leaves unallocated, and encodings of
//! extensions this CPU profile lacks, decode to [`Insn::Undefined`].
//! Register 31 keeps its raw number; each instruction's executor knows
//! whether an operand slot names SP or the zero register.

pub type Reg = u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logic {
    And,
    Orr,
    Eor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
    Swp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveWide {
    Inverted,
    Zero,
    Keep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bitfield {
    Signed,
    Insert,
    Unsigned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    Plain,
    Increment,
    Invert,
    Negate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Multiply {
    /// 64-bit or 32-bit `Ra ± Rn * Rm`.
    Low,
    SignedLong,
    UnsignedLong,
    SignedHigh,
    UnsignedHigh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Rbit,
    Rev16,
    Rev32,
    Rev,
    Clz,
    Cls,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Udiv,
    Sdiv,
    Shift(Shift),
    /// CRC-32 over `1 << size` bytes; `castagnoli` selects CRC-32C.
    Crc {
        size: u8,
        castagnoli: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    Offset,
    Pre,
    Post,
}

/// What a load writes to its destination, or what a store reads from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Data {
    /// General register, zero-extended load.
    Zero,
    /// General register, load sign-extended to 32 bits.
    Sign32,
    /// General register, load sign-extended to 64 bits.
    Sign64,
    /// SIMD and FP register.
    Vector,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Address {
    /// `[Rn, #offset]`, optionally writing the base back.
    Immediate { offset: i32, index: Index },
    /// `[Rn, Rm, extend #shift]`.
    Register { rm: Reg, option: u8, shift: u8 },
    /// `PC + offset`.
    Literal { offset: i32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpUnary {
    Mov,
    Abs,
    Neg,
    Sqrt,
    /// Round to integral: nearest-even, plus, minus, zero, nearest-away,
    /// exact with current mode, current mode.
    RoundN,
    RoundP,
    RoundM,
    RoundZ,
    RoundA,
    RoundX,
    RoundI,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpBinary {
    Mul,
    Div,
    Add,
    Sub,
    Max,
    Min,
    MaxNum,
    MinNum,
    NegMul,
}

/// Rounding selected by a conversion instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    Nearest,
    Plus,
    Minus,
    Zero,
    Away,
}

/// ARMv8.0 Cryptographic Extension operation (`AES`, `PMULL`, `SHA1`, `SHA256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CryptoOp {
    Aese = 0,
    Aesd = 1,
    Aesmc = 2,
    Aesimc = 3,
    Pmull = 4,
    Pmull2 = 5,
    Sha1c = 6,
    Sha1p = 7,
    Sha1m = 8,
    Sha1su0 = 9,
    Sha1h = 10,
    Sha1su1 = 11,
    Sha256h = 12,
    Sha256h2 = 13,
    Sha256su0 = 14,
    Sha256su1 = 15,
}

/// Barrier flavor decoded from `DSB`/`DMB`/`ISB` (`CRn=3, op1=3, op2=4..=6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierKind {
    /// `DMB *LD` (Load-Load / Load-Store): free on x86-64 TSO.
    DmbLd,
    /// `DMB *ST` (Store-Store): free on x86-64 TSO.
    DmbSt,
    /// Full `DMB` (`SY`/`ISH`/`OSH`/`NSH`): requires Store-Load fence only.
    DmbFull,
    /// `DSB`: full fence plus TLB/code-epoch synchronization.
    Dsb,
    /// `ISB`: context/code-epoch synchronization without data store-load fence.
    Isb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Insn {
    AddSubImm {
        wide: bool,
        sub: bool,
        flags: bool,
        rd: Reg,
        rn: Reg,
        imm: u32,
    },
    LogicImm {
        wide: bool,
        op: Logic,
        flags: bool,
        rd: Reg,
        rn: Reg,
        imm: u64,
    },
    MoveWide {
        wide: bool,
        op: MoveWide,
        rd: Reg,
        imm: u16,
        shift: u8,
    },
    Bitfield {
        wide: bool,
        op: Bitfield,
        rd: Reg,
        rn: Reg,
        immr: u8,
        imms: u8,
    },
    Extract {
        wide: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        lsb: u8,
    },
    /// `offset` counts bytes for ADR and 4 KiB pages for ADRP.
    Adr {
        rd: Reg,
        page: bool,
        offset: i32,
    },

    LogicReg {
        wide: bool,
        op: Logic,
        invert: bool,
        flags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        amount: u8,
    },
    AddSubShift {
        wide: bool,
        sub: bool,
        flags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        amount: u8,
    },
    AddSubExtend {
        wide: bool,
        sub: bool,
        flags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        option: u8,
        amount: u8,
    },
    AddSubCarry {
        wide: bool,
        sub: bool,
        flags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    /// `operand` is a register number, or the immediate when `imm` is set.
    CondCompare {
        wide: bool,
        sub: bool,
        imm: bool,
        rn: Reg,
        operand: u8,
        nzcv: u8,
        cond: u8,
    },
    CondSelect {
        wide: bool,
        op: Select,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        cond: u8,
    },
    Multiply {
        wide: bool,
        op: Multiply,
        sub: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
    },
    Binary {
        wide: bool,
        op: Binary,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Unary {
        wide: bool,
        op: Unary,
        rd: Reg,
        rn: Reg,
    },

    Branch {
        link: bool,
        offset: i32,
    },
    BranchCond {
        cond: u8,
        offset: i32,
    },
    CompareBranch {
        wide: bool,
        nonzero: bool,
        rt: Reg,
        offset: i32,
    },
    TestBranch {
        nonzero: bool,
        rt: Reg,
        bit: u8,
        offset: i32,
    },
    BranchReg {
        link: bool,
        rn: Reg,
    },
    Svc(u16),
    Hvc(u16),
    Smc(u16),
    Brk(u16),
    Eret,
    /// Every hint this profile executes as a no-op, with its 7-bit number.
    Hint(u8),
    Wfi,
    Clrex,
    /// `DSB`, `DMB` (`LD`/`ST`/full), and `ISB`.
    Barrier(BarrierKind),
    MsrImm {
        op1: u8,
        crm: u8,
        op2: u8,
    },
    /// MSR, MRS, SYS and SYSL. `key` packs op0, op1, CRn, CRm and op2.
    System {
        read: bool,
        key: u16,
        rt: Reg,
    },

    Load {
        size: u8,
        data: Data,
        rt: Reg,
        rn: Reg,
        address: Address,
        unprivileged: bool,
    },
    Store {
        size: u8,
        vector: bool,
        rt: Reg,
        rn: Reg,
        address: Address,
        unprivileged: bool,
    },
    LoadPair {
        size: u8,
        data: Data,
        rt: Reg,
        rt2: Reg,
        rn: Reg,
        offset: i32,
        index: Index,
    },
    StorePair {
        size: u8,
        vector: bool,
        rt: Reg,
        rt2: Reg,
        rn: Reg,
        offset: i32,
        index: Index,
    },
    /// Exclusive and ordered loads. `exclusive` arms the monitor.
    LoadExclusive {
        size: u8,
        pair: bool,
        exclusive: bool,
        rt: Reg,
        rt2: Reg,
        rn: Reg,
    },
    StoreExclusive {
        size: u8,
        pair: bool,
        exclusive: bool,
        rs: Reg,
        rt: Reg,
        rt2: Reg,
        rn: Reg,
    },
    /// ARMv8.1 LSE compare-and-swap (`CAS`/`CASB`/`CASH`/`CASP`).
    Cas {
        size: u8,
        pair: bool,
        rs: Reg,
        rt: Reg,
        rn: Reg,
    },
    /// ARMv8.1 LSE atomic memory read-modify-write (`LD<op>`/`ST<op>`/`SWP`).
    Atomic {
        size: u8,
        op: AtomicOp,
        rs: Reg,
        rt: Reg,
        rn: Reg,
    },
    Prefetch,

    FpUnary {
        double: bool,
        op: FpUnary,
        rd: Reg,
        rn: Reg,
    },
    FpBinary {
        double: bool,
        op: FpBinary,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    /// `±Ra ± Rn * Rm`: `neg_product` negates the product, `neg_addend` Ra.
    FpMulAdd {
        double: bool,
        neg_product: bool,
        neg_addend: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
    },
    FpCompare {
        double: bool,
        signaling: bool,
        zero: bool,
        rn: Reg,
        rm: Reg,
    },
    FpCondCompare {
        double: bool,
        signaling: bool,
        rn: Reg,
        rm: Reg,
        nzcv: u8,
        cond: u8,
    },
    FpCondSelect {
        double: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        cond: u8,
    },
    FpImm {
        double: bool,
        rd: Reg,
        imm8: u8,
    },
    /// Precision conversion. Sizes are log2 bytes: 1 half, 2 single, 3 double.
    FpConvert {
        from: u8,
        to: u8,
        rd: Reg,
        rn: Reg,
    },
    FpToInt {
        wide: bool,
        double: bool,
        signed: bool,
        round: Round,
        fbits: u8,
        rd: Reg,
        rn: Reg,
    },
    IntToFp {
        wide: bool,
        double: bool,
        signed: bool,
        fbits: u8,
        rd: Reg,
        rn: Reg,
    },
    /// Bit copy between a general register and an FP register. `size` is
    /// log2 bytes; `high` selects the upper half of the vector register.
    FpMoveGeneral {
        to_general: bool,
        size: u8,
        high: bool,
        rd: Reg,
        rn: Reg,
    },

    /// ARMv8.0 Cryptographic Extension (`AES`, `PMULL`, `SHA1`, `SHA256`).
    Crypto {
        op: CryptoOp,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },

    /// Advanced SIMD, decoded further by the SIMD executor.
    Simd(u32),

    Undefined,
    /// Stands in for an instruction at the page offset of a breakpoint. The
    /// decode cache inserts it: no encoding decodes to it.
    Trap,
}

const _: () = assert!(std::mem::size_of::<Insn>() <= 16);

fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

fn bit(word: u32, index: u32) -> bool {
    word >> index & 1 != 0
}

fn reg(word: u32, low: u32) -> Reg {
    bits(word, low, 5) as Reg
}

fn signed(word: u32, low: u32, count: u32) -> i32 {
    let shift = 32 - count;
    ((bits(word, low, count) << shift) as i32) >> shift
}

/// Decodes a logical immediate, or `None` for a reserved encoding.
pub fn bitmask(n: bool, immr: u32, imms: u32, wide: bool) -> Option<u64> {
    // The element size comes from the highest set bit of N:NOT(imms).
    let len = 31u32.checked_sub(((n as u32) << 6 | (!imms & 63)).leading_zeros())?;
    if len == 0 || len > 6 || n && !wide {
        return None;
    }
    let size = 1u32 << len;
    let ones = (imms & (size - 1)) + 1;
    if ones == size {
        return None;
    }
    // Rotate within the element, not within 64 bits.
    let low = (1u64 << ones) - 1;
    let rotate = immr & (size - 1);
    let element = if size == 64 {
        low.rotate_right(rotate)
    } else {
        (low >> rotate | low << (size - rotate)) & ((1u64 << size) - 1)
    };
    let mut value = 0;
    let mut filled = 0;
    while filled < 64 {
        value |= element << filled;
        filled += size;
    }
    Some(if wide { value } else { value & 0xffff_ffff })
}

pub fn decode(word: u32) -> Insn {
    match bits(word, 25, 4) {
        0b1000 | 0b1001 => immediate(word),
        0b1010 | 0b1011 => branch(word),
        0b0100 | 0b0110 | 0b1100 | 0b1110 => memory(word),
        0b0101 | 0b1101 => register(word),
        0b0111 | 0b1111 => float(word),
        _ => Insn::Undefined,
    }
}

fn immediate(word: u32) -> Insn {
    let wide = bit(word, 31);
    let (rd, rn) = (reg(word, 0), reg(word, 5));
    let opc = bits(word, 29, 2);
    let (n, immr, imms) = (bit(word, 22), bits(word, 16, 6), bits(word, 10, 6));
    match bits(word, 23, 3) {
        0b000 | 0b001 => Insn::Adr {
            rd,
            page: wide,
            offset: signed(word, 5, 19) << 2 | opc as i32,
        },
        0b010 => Insn::AddSubImm {
            wide,
            sub: bit(word, 30),
            flags: bit(word, 29),
            rd,
            rn,
            imm: bits(word, 10, 12) << (12 * bits(word, 22, 1)),
        },
        0b100 => match bitmask(n, immr, imms, wide) {
            Some(imm) => Insn::LogicImm {
                wide,
                op: [Logic::And, Logic::Orr, Logic::Eor, Logic::And][opc as usize],
                flags: opc == 3,
                rd,
                rn,
                imm,
            },
            None => Insn::Undefined,
        },
        0b101 => {
            let shift = bits(word, 21, 2) as u8 * 16;
            let op = match opc {
                0 => MoveWide::Inverted,
                2 => MoveWide::Zero,
                3 => MoveWide::Keep,
                _ => return Insn::Undefined,
            };
            if !wide && shift >= 32 {
                return Insn::Undefined;
            }
            Insn::MoveWide {
                wide,
                op,
                rd,
                imm: bits(word, 5, 16) as u16,
                shift,
            }
        }
        0b110 => {
            let op = match opc {
                0 => Bitfield::Signed,
                1 => Bitfield::Insert,
                2 => Bitfield::Unsigned,
                _ => return Insn::Undefined,
            };
            if n != wide || !wide && (immr >= 32 || imms >= 32) {
                return Insn::Undefined;
            }
            Insn::Bitfield {
                wide,
                op,
                rd,
                rn,
                immr: immr as u8,
                imms: imms as u8,
            }
        }
        0b111 => {
            if opc != 0 || bit(word, 21) || n != wide || !wide && imms >= 32 {
                return Insn::Undefined;
            }
            Insn::Extract {
                wide,
                rd,
                rn,
                rm: reg(word, 16),
                lsb: imms as u8,
            }
        }
        _ => Insn::Undefined,
    }
}

fn branch(word: u32) -> Insn {
    let rt = reg(word, 0);
    if bits(word, 26, 5) == 0b00101 {
        return Insn::Branch {
            link: bit(word, 31),
            offset: signed(word, 0, 26) << 2,
        };
    }
    if bits(word, 25, 6) & 0b011111 == 0b011010 {
        return Insn::CompareBranch {
            wide: bit(word, 31),
            nonzero: bit(word, 24),
            rt,
            offset: signed(word, 5, 19) << 2,
        };
    }
    if bits(word, 25, 6) & 0b011111 == 0b011011 {
        return Insn::TestBranch {
            nonzero: bit(word, 24),
            rt,
            bit: (bits(word, 31, 1) << 5 | bits(word, 19, 5)) as u8,
            offset: signed(word, 5, 14) << 2,
        };
    }
    match bits(word, 24, 8) {
        0b0101_0100 if !bit(word, 4) => Insn::BranchCond {
            cond: bits(word, 0, 4) as u8,
            offset: signed(word, 5, 19) << 2,
        },
        0b1101_0100 => {
            let imm = bits(word, 5, 16) as u16;
            match (bits(word, 21, 3), bits(word, 0, 5)) {
                (0, 0b00001) => Insn::Svc(imm),
                (0, 0b00010) => Insn::Hvc(imm),
                (0, 0b00011) => Insn::Smc(imm),
                (1, 0b00000) => Insn::Brk(imm),
                _ => Insn::Undefined,
            }
        }
        0b1101_0101 if bits(word, 22, 2) == 0 => system(word),
        0b1101_0110 | 0b1101_0111 => {
            let fixed = bits(word, 16, 5) == 31 && bits(word, 10, 6) == 0 && rt == 0;
            let rn = reg(word, 5);
            match bits(word, 21, 4) {
                0 if fixed => Insn::BranchReg { link: false, rn },
                1 if fixed => Insn::BranchReg { link: true, rn },
                2 if fixed => Insn::BranchReg { link: false, rn },
                4 if fixed && rn == 31 => Insn::Eret,
                _ => Insn::Undefined,
            }
        }
        _ => Insn::Undefined,
    }
}

/// Packs a system instruction's operand fields into a table key.
pub const fn key(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> u16 {
    (op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2) as u16
}

fn system(word: u32) -> Insn {
    let read = bit(word, 21);
    let (op0, op1) = (bits(word, 19, 2), bits(word, 16, 3));
    let (crn, crm, op2) = (bits(word, 12, 4), bits(word, 8, 4), bits(word, 5, 3));
    let rt = reg(word, 0);
    if op0 != 0 {
        return Insn::System {
            read,
            key: key(op0, op1, crn, crm, op2),
            rt,
        };
    }
    if read || rt != 31 {
        return Insn::Undefined;
    }
    match (crn, op1) {
        (4, _) => Insn::MsrImm {
            op1: op1 as u8,
            crm: crm as u8,
            op2: op2 as u8,
        },
        (2, 3) => match crm << 3 | op2 {
            3 => Insn::Wfi,
            hint => Insn::Hint(hint as u8),
        },
        (3, 3) => match op2 {
            2 => Insn::Clrex,
            4 => Insn::Barrier(BarrierKind::Dsb),
            5 => Insn::Barrier(match crm & 3 {
                1 => BarrierKind::DmbLd,
                2 => BarrierKind::DmbSt,
                _ => BarrierKind::DmbFull,
            }),
            6 => Insn::Barrier(BarrierKind::Isb),
            _ => Insn::Undefined,
        },
        _ => Insn::Undefined,
    }
}

fn memory(word: u32) -> Insn {
    let size = bits(word, 30, 2) as u8;
    let vector = bit(word, 26);
    let (rt, rn, rt2) = (reg(word, 0), reg(word, 5), reg(word, 10));
    let opc = bits(word, 22, 2);
    match bits(word, 27, 3) {
        // Advanced SIMD structure loads and stores.
        0b001 if vector => {
            if bit(word, 31) {
                Insn::Undefined
            } else {
                Insn::Simd(word)
            }
        }
        0b001 if !bit(word, 24) => {
            let (load, pair) = (bit(word, 22), bit(word, 21));
            let rs = reg(word, 16);
            match (bit(word, 23), pair, bit(word, 15)) {
                (false, _, _) if !pair || size >= 2 => {
                    if load {
                        Insn::LoadExclusive {
                            size,
                            pair,
                            exclusive: true,
                            rt,
                            rt2,
                            rn,
                        }
                    } else {
                        Insn::StoreExclusive {
                            size,
                            pair,
                            exclusive: true,
                            rs,
                            rt,
                            rt2,
                            rn,
                        }
                    }
                }
                // ARMv8.1 LSE CASP: size in {0 (32-bit pair), 1 (64-bit pair)},
                // Rt2 == 31, and both Rs and Rt must be even registers.
                (false, true, _) if size < 2 && rt2 == 31 && rs & 1 == 0 && rt & 1 == 0 => {
                    Insn::Cas {
                        size: size + 2,
                        pair: true,
                        rs,
                        rt,
                        rn,
                    }
                }
                // ARMv8.1 LSE CAS / CASB / CASH: bit 23 = 1, bit 21 = 1, Rt2 == 31.
                (true, true, _) if rt2 == 31 => Insn::Cas {
                    size,
                    pair: false,
                    rs,
                    rt,
                    rn,
                },
                // Ordered accesses: Rs and Rt2 must be all ones.
                (true, false, true) if rs == 31 && rt2 == 31 => {
                    if load {
                        Insn::LoadExclusive {
                            size,
                            pair,
                            exclusive: false,
                            rt,
                            rt2,
                            rn,
                        }
                    } else {
                        Insn::StoreExclusive {
                            size,
                            pair,
                            exclusive: false,
                            rs,
                            rt,
                            rt2,
                            rn,
                        }
                    }
                }
                _ => Insn::Undefined,
            }
        }
        0b011 if !bit(word, 24) => {
            let address = Address::Literal {
                offset: signed(word, 5, 19) << 2,
            };
            let (size, data) = match (vector, size) {
                (false, 0) => (2, Data::Zero),
                (false, 1) => (3, Data::Zero),
                (false, 2) => (2, Data::Sign64),
                (false, _) => return Insn::Prefetch,
                (true, 3) => return Insn::Undefined,
                (true, s) => (s + 2, Data::Vector),
            };
            Insn::Load {
                size,
                data,
                rt,
                rn: 0,
                address,
                unprivileged: false,
            }
        }
        0b101 if !bit(word, 25) => {
            let load = bit(word, 22);
            let index = match bits(word, 23, 2) {
                0 | 2 => Index::Offset,
                1 => Index::Post,
                _ => Index::Pre,
            };
            let (scale, data) = match (vector, size) {
                (false, 0) => (2, Data::Zero),
                (false, 1) if load && bits(word, 23, 2) != 0 => (2, Data::Sign64),
                (false, 2) => (3, Data::Zero),
                (true, s) if s < 3 => (s + 2, Data::Vector),
                _ => return Insn::Undefined,
            };
            let offset = signed(word, 15, 7) << scale;
            if load {
                Insn::LoadPair {
                    size: scale,
                    data,
                    rt,
                    rt2,
                    rn,
                    offset,
                    index,
                }
            } else {
                Insn::StorePair {
                    size: scale,
                    vector,
                    rt,
                    rt2,
                    rn,
                    offset,
                    index,
                }
            }
        }
        0b111 if !bit(word, 25) => {
            let mut unprivileged = false;
            let scaled = bit(word, 24);
            // ARMv8.1 LSE atomic memory operations (LD<op>/ST<op>/SWP):
            // size 111 0 00 A R 1 Rs o3 opc 00 Rn Rt.
            if !vector && !scaled && bit(word, 21) && bits(word, 10, 2) == 0 {
                let op = match bits(word, 12, 4) {
                    0 => AtomicOp::Add,
                    1 => AtomicOp::Clr,
                    2 => AtomicOp::Eor,
                    3 => AtomicOp::Set,
                    4 => AtomicOp::Smax,
                    5 => AtomicOp::Smin,
                    6 => AtomicOp::Umax,
                    7 => AtomicOp::Umin,
                    8 => AtomicOp::Swp,
                    _ => return Insn::Undefined,
                };
                return Insn::Atomic {
                    size,
                    op,
                    rs: reg(word, 16),
                    rt,
                    rn,
                };
            }
            let (size, load, data) = match (vector, opc) {
                (false, 0) => (size, false, Data::Zero),
                (false, 1) => (size, true, Data::Zero),
                (false, 2) if size == 3 => (size, true, Data::Zero),
                (false, 2) => (size, true, Data::Sign64),
                (false, _) if size < 2 => (size, true, Data::Sign32),
                (true, 0) => (size, false, Data::Vector),
                (true, 1) => (size, true, Data::Vector),
                (true, 2) if size == 0 => (4, false, Data::Vector),
                (true, 3) if size == 0 => (4, true, Data::Vector),
                _ => return Insn::Undefined,
            };
            let prefetch = !vector && size == 3 && opc == 2;
            let address = if scaled {
                Address::Immediate {
                    offset: (bits(word, 10, 12) as i32) << size,
                    index: Index::Offset,
                }
            } else if !bit(word, 21) {
                let index = match bits(word, 10, 2) {
                    0 => Index::Offset,
                    1 => Index::Post,
                    2 => {
                        unprivileged = true;
                        Index::Offset
                    }
                    _ => Index::Pre,
                };
                if prefetch && index != Index::Offset || unprivileged && (vector || prefetch) {
                    return Insn::Undefined;
                }
                Address::Immediate {
                    offset: signed(word, 12, 9),
                    index,
                }
            } else if bits(word, 10, 2) == 2 && bit(word, 14) {
                Address::Register {
                    rm: reg(word, 16),
                    option: bits(word, 13, 3) as u8,
                    shift: if bit(word, 12) { size } else { 0 },
                }
            } else {
                return Insn::Undefined;
            };
            if prefetch {
                Insn::Prefetch
            } else if load {
                Insn::Load {
                    size,
                    data,
                    rt,
                    rn,
                    address,
                    unprivileged,
                }
            } else {
                Insn::Store {
                    size,
                    vector,
                    rt,
                    rn,
                    address,
                    unprivileged,
                }
            }
        }
        _ => Insn::Undefined,
    }
}

fn register(word: u32) -> Insn {
    let wide = bit(word, 31);
    let (rd, rn, rm) = (reg(word, 0), reg(word, 5), reg(word, 16));
    let (sub, flags) = (bit(word, 30), bit(word, 29));
    let shift = [Shift::Lsl, Shift::Lsr, Shift::Asr, Shift::Ror][bits(word, 22, 2) as usize];
    let amount = bits(word, 10, 6) as u8;
    let cond = bits(word, 12, 4) as u8;
    if !bit(word, 28) {
        if !wide && amount >= 32 && !(bit(word, 24) && bit(word, 21)) {
            return Insn::Undefined;
        }
        return match (bit(word, 24), bit(word, 21)) {
            (false, invert) => {
                let opc = bits(word, 29, 2);
                Insn::LogicReg {
                    wide,
                    op: [Logic::And, Logic::Orr, Logic::Eor, Logic::And][opc as usize],
                    invert,
                    flags: opc == 3,
                    rd,
                    rn,
                    rm,
                    shift,
                    amount,
                }
            }
            (true, false) if shift != Shift::Ror => Insn::AddSubShift {
                wide,
                sub,
                flags,
                rd,
                rn,
                rm,
                shift,
                amount,
            },
            (true, true) if bits(word, 22, 2) == 0 && bits(word, 10, 3) <= 4 => {
                Insn::AddSubExtend {
                    wide,
                    sub,
                    flags,
                    rd,
                    rn,
                    rm,
                    option: bits(word, 13, 3) as u8,
                    amount: bits(word, 10, 3) as u8,
                }
            }
            _ => Insn::Undefined,
        };
    }
    match bits(word, 21, 4) {
        0b0000 if !bit(word, 24) && amount == 0 => Insn::AddSubCarry {
            wide,
            sub,
            flags,
            rd,
            rn,
            rm,
        },
        0b0010 if !bit(word, 24) && flags && !bit(word, 10) && !bit(word, 4) => Insn::CondCompare {
            wide,
            sub,
            imm: bit(word, 11),
            rn,
            operand: rm,
            nzcv: bits(word, 0, 4) as u8,
            cond,
        },
        0b0100 if !bit(word, 24) && !flags && !bit(word, 11) => {
            let op = match (sub, bit(word, 10)) {
                (false, false) => Select::Plain,
                (false, true) => Select::Increment,
                (true, false) => Select::Invert,
                (true, true) => Select::Negate,
            };
            Insn::CondSelect {
                wide,
                op,
                rd,
                rn,
                rm,
                cond,
            }
        }
        0b0110 if !bit(word, 24) && !flags => {
            let opcode = bits(word, 10, 6);
            if sub {
                let op = match opcode {
                    _ if rm != 0 => return Insn::Undefined,
                    0 => Unary::Rbit,
                    1 => Unary::Rev16,
                    2 if wide => Unary::Rev32,
                    2 => Unary::Rev,
                    3 if wide => Unary::Rev,
                    4 => Unary::Clz,
                    5 => Unary::Cls,
                    _ => return Insn::Undefined,
                };
                return Insn::Unary { wide, op, rd, rn };
            }
            let op = match opcode {
                2 => Binary::Udiv,
                3 => Binary::Sdiv,
                8 => Binary::Shift(Shift::Lsl),
                9 => Binary::Shift(Shift::Lsr),
                10 => Binary::Shift(Shift::Asr),
                11 => Binary::Shift(Shift::Ror),
                16..=23 if wide == (opcode & 3 == 3) => Binary::Crc {
                    size: (opcode & 3) as u8,
                    castagnoli: opcode & 4 != 0,
                },
                _ => return Insn::Undefined,
            };
            Insn::Binary {
                wide,
                op,
                rd,
                rn,
                rm,
            }
        }
        op if bit(word, 24) && !sub && !flags => {
            let ra = reg(word, 10);
            let negate = bit(word, 15);
            let op = match (op & 7, negate) {
                (0, _) => Multiply::Low,
                (1, _) if wide => Multiply::SignedLong,
                (5, _) if wide => Multiply::UnsignedLong,
                (2, false) if wide => Multiply::SignedHigh,
                (6, false) if wide => Multiply::UnsignedHigh,
                _ => return Insn::Undefined,
            };
            Insn::Multiply {
                wide,
                op,
                sub: negate,
                rd,
                rn,
                rm,
                ra,
            }
        }
        _ => Insn::Undefined,
    }
}

fn decode_crypto(word: u32) -> Option<Insn> {
    let rd = reg(word, 0);
    let rn = reg(word, 5);
    let rm = reg(word, 16);
    // Cryptographic AES (`0100_1110_0010_1000_0_op[2:0]_10_Rn_Rd`).
    if word & 0xffff_fc00 == 0x4e28_4800 {
        return Some(Insn::Crypto {
            op: CryptoOp::Aese,
            rd,
            rn,
            rm: 0,
        });
    }
    if word & 0xffff_fc00 == 0x4e28_5800 {
        return Some(Insn::Crypto {
            op: CryptoOp::Aesd,
            rd,
            rn,
            rm: 0,
        });
    }
    if word & 0xffff_fc00 == 0x4e28_6800 {
        return Some(Insn::Crypto {
            op: CryptoOp::Aesmc,
            rd,
            rn,
            rm: 0,
        });
    }
    if word & 0xffff_fc00 == 0x4e28_7800 {
        return Some(Insn::Crypto {
            op: CryptoOp::Aesimc,
            rd,
            rn,
            rm: 0,
        });
    }
    // 64-bit polynomial multiply (`PMULL`/`PMULL2`, `0Q00_1110_111_Rm_1110_00_Rn_Rd`).
    if word & 0xbfe0_fc00 == 0x0ee0_e000 {
        let op = if bit(word, 30) {
            CryptoOp::Pmull2
        } else {
            CryptoOp::Pmull
        };
        return Some(Insn::Crypto { op, rd, rn, rm });
    }
    // Cryptographic 3-register SHA (`0101_1110_000_Rm_0_op[2:0]_00_Rn_Rd`).
    if word & 0xffe0_8c00 == 0x5e00_0000 {
        let op = match bits(word, 12, 3) {
            0 => CryptoOp::Sha1c,
            1 => CryptoOp::Sha1p,
            2 => CryptoOp::Sha1m,
            3 => CryptoOp::Sha1su0,
            4 => CryptoOp::Sha256h,
            5 => CryptoOp::Sha256h2,
            6 => CryptoOp::Sha256su1,
            _ => return None,
        };
        return Some(Insn::Crypto { op, rd, rn, rm });
    }
    // Cryptographic 2-register SHA (`0101_1110_0010_1000_00_op[2:0]_10_Rn_Rd`).
    if word & 0xffff_8c00 == 0x5e28_0800 {
        let op = match bits(word, 12, 3) {
            0 => CryptoOp::Sha1h,
            1 => CryptoOp::Sha1su1,
            2 => CryptoOp::Sha256su0,
            _ => return None,
        };
        return Some(Insn::Crypto { op, rd, rn, rm: 0 });
    }
    None
}

fn float(word: u32) -> Insn {
    // Scalar floating point occupies x00_1111x with bit 30 clear.
    let scalar = bits(word, 24, 5) & 0b11110 == 0b11110 && !bit(word, 30);
    if !scalar {
        if let Some(crypto) = decode_crypto(word) {
            return crypto;
        }
        return if bit(word, 31) && bits(word, 24, 5) != 0b11110 {
            Insn::Undefined
        } else {
            Insn::Simd(word)
        };
    }
    if bit(word, 29) {
        return Insn::Undefined;
    }
    let wide = bit(word, 31);
    let ty = bits(word, 22, 2);
    let double = ty == 1;
    let (rd, rn, rm) = (reg(word, 0), reg(word, 5), reg(word, 16));
    let cond = bits(word, 12, 4) as u8;
    if bit(word, 24) {
        if wide || ty > 1 {
            return Insn::Undefined;
        }
        return Insn::FpMulAdd {
            double,
            neg_product: bit(word, 21) != bit(word, 15),
            neg_addend: bit(word, 21),
            rd,
            rn,
            rm,
            ra: reg(word, 10),
        };
    }
    let (rmode, opcode) = (bits(word, 19, 2), bits(word, 16, 3));
    if !bit(word, 21) {
        // Fixed-point conversions.
        let scale = bits(word, 10, 6);
        if ty > 1 || !wide && scale < 32 {
            return Insn::Undefined;
        }
        let fbits = (64 - scale) as u8;
        return match (rmode, opcode) {
            (0, 2 | 3) => Insn::IntToFp {
                wide,
                double,
                signed: opcode == 2,
                fbits,
                rd,
                rn,
            },
            (3, 0 | 1) => Insn::FpToInt {
                wide,
                double,
                signed: opcode == 0,
                round: Round::Zero,
                fbits,
                rd,
                rn,
            },
            _ => Insn::Undefined,
        };
    }
    if bits(word, 10, 6) == 0 {
        // Conversions between floating point and integer.
        let round = [Round::Nearest, Round::Plus, Round::Minus, Round::Zero][rmode as usize];
        return match (opcode, rmode, ty) {
            (0 | 1, _, 0 | 1) => Insn::FpToInt {
                wide,
                double,
                signed: opcode == 0,
                round,
                fbits: 0,
                rd,
                rn,
            },
            (2 | 3, 0, 0 | 1) => Insn::IntToFp {
                wide,
                double,
                signed: opcode == 2,
                fbits: 0,
                rd,
                rn,
            },
            (4 | 5, 0, 0 | 1) => Insn::FpToInt {
                wide,
                double,
                signed: opcode == 4,
                round: Round::Away,
                fbits: 0,
                rd,
                rn,
            },
            (6 | 7, 0, 0) if !wide => Insn::FpMoveGeneral {
                to_general: opcode == 6,
                size: 2,
                high: false,
                rd,
                rn,
            },
            (6 | 7, 0, 1) if wide => Insn::FpMoveGeneral {
                to_general: opcode == 6,
                size: 3,
                high: false,
                rd,
                rn,
            },
            (6 | 7, 1, 2) if wide => Insn::FpMoveGeneral {
                to_general: opcode == 6,
                size: 3,
                high: true,
                rd,
                rn,
            },
            _ => Insn::Undefined,
        };
    }
    if wide {
        return Insn::Undefined;
    }
    if bits(word, 10, 5) == 0b10000 {
        let opcode = bits(word, 15, 6);
        if let 4..=7 = opcode {
            let to = [2, 3, 0, 1][(opcode & 3) as usize];
            let from = [2, 3, 0, 1][ty as usize];
            return if to == 0 || from == 0 || to == from {
                Insn::Undefined
            } else {
                Insn::FpConvert { from, to, rd, rn }
            };
        }
        let op = match opcode {
            _ if ty > 1 => return Insn::Undefined,
            0 => FpUnary::Mov,
            1 => FpUnary::Abs,
            2 => FpUnary::Neg,
            3 => FpUnary::Sqrt,
            8 => FpUnary::RoundN,
            9 => FpUnary::RoundP,
            10 => FpUnary::RoundM,
            11 => FpUnary::RoundZ,
            12 => FpUnary::RoundA,
            14 => FpUnary::RoundX,
            15 => FpUnary::RoundI,
            _ => return Insn::Undefined,
        };
        return Insn::FpUnary { double, op, rd, rn };
    }
    if ty > 1 {
        return Insn::Undefined;
    }
    if bits(word, 10, 4) == 0b1000 {
        let opcode2 = bits(word, 0, 5);
        if bits(word, 14, 2) != 0 || opcode2 & 7 != 0 {
            return Insn::Undefined;
        }
        return Insn::FpCompare {
            double,
            signaling: opcode2 & 16 != 0,
            zero: opcode2 & 8 != 0,
            rn,
            rm,
        };
    }
    if bits(word, 10, 3) == 0b100 {
        return if rn != 0 {
            Insn::Undefined
        } else {
            Insn::FpImm {
                double,
                rd,
                imm8: bits(word, 13, 8) as u8,
            }
        };
    }
    match bits(word, 10, 2) {
        1 => Insn::FpCondCompare {
            double,
            signaling: bit(word, 4),
            rn,
            rm,
            nzcv: bits(word, 0, 4) as u8,
            cond,
        },
        2 => {
            let op = match bits(word, 12, 4) {
                0 => FpBinary::Mul,
                1 => FpBinary::Div,
                2 => FpBinary::Add,
                3 => FpBinary::Sub,
                4 => FpBinary::Max,
                5 => FpBinary::Min,
                6 => FpBinary::MaxNum,
                7 => FpBinary::MinNum,
                8 => FpBinary::NegMul,
                _ => return Insn::Undefined,
            };
            Insn::FpBinary {
                double,
                op,
                rd,
                rn,
                rm,
            }
        }
        3 => Insn::FpCondSelect {
            double,
            rd,
            rn,
            rm,
            cond,
        },
        _ => Insn::Undefined,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_immediates() {
        // All ones with N clear leaves no length bit at all.
        assert_eq!(bitmask(false, 0, 0b111111, true), None);
        assert_eq!(bitmask(false, 0, 0b111111, false), None);
        assert_eq!(bitmask(false, 0, 0, false), Some(1));
        assert_eq!(bitmask(false, 0, 0b110000, false), Some(0x0101_0101));
        assert_eq!(bitmask(true, 0, 0, true), Some(1));
        assert_eq!(bitmask(true, 1, 0, true), Some(1 << 63));
        assert_eq!(
            bitmask(false, 0, 0b111100, true),
            Some(0x5555_5555_5555_5555)
        );
        assert_eq!(
            bitmask(false, 1, 0b111100, true),
            Some(0xaaaa_aaaa_aaaa_aaaa)
        );
        assert_eq!(bitmask(false, 0, 7, false), Some(0xff));
        assert_eq!(bitmask(false, 8, 7, false), Some(0xff00_0000));
        assert_eq!(bitmask(true, 0, 63, true), None);
        assert_eq!(bitmask(true, 0, 0, false), None);
        assert_eq!(bitmask(false, 0, 0b111110, true), None);
    }

    #[test]
    fn instructions_stay_compact() {
        assert!(std::mem::size_of::<Insn>() <= 16);
    }

    #[test]
    fn integer_forms() {
        assert_eq!(
            decode(0x910083ff),
            Insn::AddSubImm {
                wide: true,
                sub: false,
                flags: false,
                rd: 31,
                rn: 31,
                imm: 32
            }
        );
        assert_eq!(
            decode(0xd2800020),
            Insn::MoveWide {
                wide: true,
                op: MoveWide::Zero,
                rd: 0,
                imm: 1,
                shift: 0
            }
        );
        assert_eq!(
            decode(0x94000002),
            Insn::Branch {
                link: true,
                offset: 8
            }
        );
        assert_eq!(
            decode(0x54ffffe1),
            Insn::BranchCond {
                cond: 1,
                offset: -4
            }
        );
        assert_eq!(
            decode(0xd65f03c0),
            Insn::BranchReg {
                link: false,
                rn: 30
            }
        );
        assert_eq!(decode(0xd69f03e0), Insn::Eret);
        assert_eq!(decode(0xd503201f), Insn::Hint(0));
        assert_eq!(decode(0xd503207f), Insn::Wfi);
        assert_eq!(decode(0xd4000001), Insn::Svc(0));
    }

    #[test]
    fn unallocated_encodings() {
        // Reserved top-level groups, MOVN with opc 01, 32-bit SBFM with N,
        // ADDG, odd-register CASP, LDRAA, RETAA and the half-precision FADD.
        for word in [
            0x00000000, 0x32800000, 0x13400000, 0x91800000, 0x08217c00, 0xf8200400, 0xd65f0bff,
            0x1ee02800,
        ] {
            assert_eq!(decode(word), Insn::Undefined, "{word:08x}");
        }
    }

    #[test]
    fn memory_forms() {
        assert_eq!(
            decode(0xf9400421),
            Insn::Load {
                size: 3,
                data: Data::Zero,
                rt: 1,
                rn: 1,
                address: Address::Immediate {
                    offset: 8,
                    index: Index::Offset
                },
                unprivileged: false
            }
        );
        assert_eq!(
            decode(0xa9bf7bfd),
            Insn::StorePair {
                size: 3,
                vector: false,
                rt: 29,
                rt2: 30,
                rn: 31,
                offset: -16,
                index: Index::Pre
            }
        );
        assert_eq!(
            decode(0xc85f7c20),
            Insn::LoadExclusive {
                size: 3,
                pair: false,
                exclusive: true,
                rt: 0,
                rt2: 31,
                rn: 1
            }
        );
        assert_eq!(decode(0xf9800020), Insn::Prefetch);
    }

    #[test]
    fn floating_point_forms() {
        assert_eq!(
            decode(0x1e602018),
            Insn::FpCompare {
                double: true,
                signaling: true,
                zero: true,
                rn: 0,
                rm: 0
            }
        );
        assert_eq!(
            decode(0x1e622820),
            Insn::FpBinary {
                double: true,
                op: FpBinary::Add,
                rd: 0,
                rn: 1,
                rm: 2
            }
        );
        assert_eq!(
            decode(0x9e670020),
            Insn::FpMoveGeneral {
                to_general: false,
                size: 3,
                high: false,
                rd: 0,
                rn: 1
            }
        );
        assert_eq!(
            decode(0x1e22c020),
            Insn::FpConvert {
                from: 2,
                to: 3,
                rd: 0,
                rn: 1
            }
        );
        assert!(matches!(decode(0x4e208420), Insn::Simd(_)));
    }

    #[test]
    fn barrier_kinds() {
        assert_eq!(decode(0xd503_39bf), Insn::Barrier(BarrierKind::DmbLd));
        assert_eq!(decode(0xd503_3abf), Insn::Barrier(BarrierKind::DmbSt));
        assert_eq!(decode(0xd503_3bbf), Insn::Barrier(BarrierKind::DmbFull));
        assert_eq!(decode(0xd503_3fbf), Insn::Barrier(BarrierKind::DmbFull));
        assert_eq!(decode(0xd503_3f9f), Insn::Barrier(BarrierKind::Dsb));
        assert_eq!(decode(0xd503_3fdf), Insn::Barrier(BarrierKind::Isb));
    }
}
