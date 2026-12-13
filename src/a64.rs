//! A64 integer decode shared by the interpreter and the x86-64 emitter.
//! Register 31 denotes SP here. Resolve XZR at decode time.
pub const ZR: usize = 32;
pub fn z(r: usize) -> usize {
    if r == 31 { ZR } else { r }
}
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Imm(u64),
    Reg(usize, u32, u32),
    Ext(usize, u32, u32),
}
#[derive(Clone, Copy, Debug)]
pub enum Test {
    Always,
    Cond(u32),
    Bit(usize, u64, bool),
}
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Branch(Test, u64, bool),
    Jump(usize, bool),
    Alu {
        d: usize,
        n: usize,
        arg: Arg,
        kind: u32,
        flags: bool,
        wide: bool,
    },
    Select(usize, usize, usize, u32, u32, bool),
    Other(u32),
}
pub const AND: u32 = 0;
pub const OR: u32 = 1;
pub const XOR: u32 = 2;
pub const ADD: u32 = 8;
pub const SUB: u32 = 9;

pub fn sx(x: u64, bits: u32) -> u64 {
    (((x << (64 - bits)) as i64) >> (64 - bits)) as u64
}
pub fn mask(bits: u32) -> u64 {
    u64::MAX >> (64 - bits)
}
pub fn width(wide: bool) -> u32 {
    if wide { 64 } else { 32 }
}
pub fn trim(v: u64, wide: bool) -> u64 {
    if wide { v } else { v as u32 as u64 }
}
pub fn shift(v: u64, k: u32, s: u32, wide: bool) -> u64 {
    let v = trim(v, wide);
    match k {
        0 => v << s,
        1 => v >> s,
        2 => ((sx(v, width(wide)) as i64) >> s) as u64,
        _ if wide => v.rotate_right(s),
        _ => (v as u32).rotate_right(s) as u64,
    }
}
pub fn extend(v: u64, k: u32, s: u32) -> u64 {
    let len = 8 << (k & 3);
    (if k & 4 != 0 {
        sx(v, len)
    } else {
        v & mask(len)
    }) << s
}
fn logical(i: u32, wide: bool) -> Option<u64> {
    let imms = i >> 10 & 63;
    let n = i >> 22 & 1;
    let len = 32 - ((n << 6) | (!imms & 63)).leading_zeros();
    if len < 2 || (!wide && n != 0) {
        return None;
    }
    let size = 1 << (len - 1);
    let ones = (imms & (size - 1)) + 1;
    if ones == size {
        return None;
    }
    let mut pattern = mask(ones);
    let mut step = size;
    while step < 64 {
        pattern |= pattern << step;
        step *= 2;
    }
    Some(pattern.rotate_right(i >> 16 & 63))
}

pub fn decode(i: u32, pc: u64) -> Op {
    let d = (i & 31) as usize;
    let n = (i >> 5 & 31) as usize;
    let m = (i >> 16 & 31) as usize;
    let wide = i >> 31 != 0;
    let op = i >> 29 & 3;
    let s = i >> 10 & 63;
    let k = i >> 22 & 3;
    let rel = |x: u32, b| pc.wrapping_add(sx(x as u64, b) << 2);
    let mov = |v| Op::Alu {
        d: z(d),
        n: ZR,
        arg: Arg::Imm(v),
        kind: OR,
        flags: false,
        wide,
    };
    match i {
        _ if i & 0x7c000000 == 0x14000000 => Op::Branch(Test::Always, rel(i, 26), wide),
        _ if i & 0xff000010 == 0x54000000 => Op::Branch(Test::Cond(i & 15), rel(i >> 5, 19), false),
        _ if i & 0x7e000000 == 0x34000000 => Op::Branch(
            Test::Bit(z(d), mask(width(wide)), i >> 24 & 1 != 0),
            rel(i >> 5, 19),
            false,
        ),
        _ if i & 0x7e000000 == 0x36000000 => Op::Branch(
            Test::Bit(
                z(d),
                1 << ((i >> 19 & 31) | (i >> 26 & 32)),
                i >> 24 & 1 != 0,
            ),
            rel(i >> 5, 14),
            false,
        ),
        _ if matches!(i & 0xfffffc1f, 0xd61f0000 | 0xd63f0000 | 0xd65f0000) => {
            Op::Jump(z(n), i >> 21 & 3 == 1)
        }
        _ if i & 0x1f000000 == 0x10000000 => {
            let delta = sx(((i >> 5 & 0x7ffff) * 4 + op) as u64, 21);
            Op::Alu {
                d: z(d),
                n: ZR,
                arg: Arg::Imm(if wide {
                    (pc & !4095).wrapping_add(delta << 12)
                } else {
                    pc.wrapping_add(delta)
                }),
                kind: OR,
                flags: false,
                wide: true,
            }
        }
        _ if i & 0x1f800000 == 0x12800000 && matches!(op, 0 | 2) => {
            let v = ((i >> 5 & 65535) as u64) << (16 * (i >> 21 & 3));
            mov(if op == 0 { !v } else { v })
        }
        _ if i & 0x1f800000 == 0x11000000 || i & 0x1f000000 == 0x0b000000 => {
            let flags = op & 1 != 0;
            let (n, arg) = if i >> 24 & 31 == 17 {
                (n, Arg::Imm(((i >> 10 & 4095) as u64) << (12 * (k & 1))))
            } else if i >> 21 & 1 != 0 {
                (n, Arg::Ext(z(m), s >> 3, s & 7))
            } else {
                (z(n), Arg::Reg(z(m), k, s))
            };
            Op::Alu {
                d: if flags || matches!(arg, Arg::Reg(..)) {
                    z(d)
                } else {
                    d
                },
                n,
                arg,
                kind: ADD + (op >> 1),
                flags,
                wide,
            }
        }
        _ if i & 0x1f800000 == 0x12000000 || i & 0x1f000000 == 0x0a000000 => {
            let imm = i >> 24 & 31 == 18;
            let arg = if imm {
                let Some(v) = logical(i, wide) else {
                    return Op::Other(i);
                };
                Arg::Imm(v)
            } else {
                Arg::Reg(z(m), k, s)
            };
            let kind =
                (if op == 3 { AND } else { op }) | if !imm && i >> 21 & 1 != 0 { 4 } else { 0 };
            Op::Alu {
                d: if imm && op != 3 { d } else { z(d) },
                n: z(n),
                arg,
                kind,
                flags: op == 3,
                wide,
            }
        }
        _ if i & 0x3fe00800 == 0x1a800000 => Op::Select(
            z(d),
            z(n),
            z(m),
            i >> 12 & 15,
            (i >> 29 & 2) | (i >> 10 & 1),
            wide,
        ),
        _ => Op::Other(i),
    }
}

pub fn condition(f: u32, c: u32) -> bool {
    let [n, z, cflag, v] = [8, 4, 2, 1].map(|b| f & b != 0);
    let yes = match c >> 1 {
        0 => z,
        1 => cflag,
        2 => n,
        3 => v,
        4 => cflag && !z,
        5 => n == v,
        6 => !z && n == v,
        _ => return true,
    };
    yes ^ (c & 1 != 0)
}
pub fn nz(v: u64, wide: bool) -> u32 {
    ((v >> (width(wide) - 1)) as u32 & 1) * 8 + u32::from(v == 0) * 4
}
pub fn add(a: u64, b: u64, carry: bool, wide: bool) -> (u64, u32) {
    let sum = trim(a, wide) as u128 + trim(b, wide) as u128 + carry as u128;
    let r = trim(sum as u64, wide);
    let v = ((a ^ r) & (b ^ r)) >> (width(wide) - 1) & 1;
    (
        r,
        nz(r, wide) | (((sum >> width(wide)) as u32) * 2) | v as u32,
    )
}

#[repr(C)]
pub struct Cpu {
    pub x: [u64; 33],
    pub pc: u64,
    pub f: u32,
}
impl Default for Cpu {
    fn default() -> Self {
        Self {
            x: [0; 33],
            pc: 0,
            f: 0,
        }
    }
}
impl Cpu {
    pub fn integer(&mut self, op: Op) -> bool {
        let mut pc = self.pc.wrapping_add(4);
        let x = &mut self.x;
        match op {
            Op::Branch(test, target, link) => {
                if link {
                    x[30] = pc;
                }
                if match test {
                    Test::Always => true,
                    Test::Cond(c) => condition(self.f, c),
                    Test::Bit(r, m, set) => (x[r] & m != 0) == set,
                } {
                    pc = target;
                }
            }
            Op::Jump(r, link) => {
                let target = x[r];
                if link {
                    x[30] = pc;
                }
                pc = target;
            }
            Op::Alu {
                d,
                n,
                arg,
                kind,
                flags,
                wide,
            } => {
                let a = x[n];
                let mut b = match arg {
                    Arg::Imm(v) => v,
                    Arg::Reg(r, k, s) => shift(x[r], k, s, wide),
                    Arg::Ext(r, k, s) => extend(x[r], k, s),
                };
                if kind & 4 != 0 {
                    b = !b
                }
                let (r, f) = match kind & !4 {
                    ADD => add(a, b, false, wide),
                    SUB => add(a, !b, true, wide),
                    k => {
                        let v = trim(
                            match k {
                                AND => a & b,
                                OR => a | b,
                                XOR => a ^ b,
                                _ => unreachable!(),
                            },
                            wide,
                        );
                        (v, nz(v, wide))
                    }
                };
                if flags {
                    self.f = f
                }
                if d != ZR {
                    x[d] = r
                }
            }
            Op::Select(d, n, m, c, k, wide) => {
                let mut r = x[m];
                if k & 2 != 0 {
                    r = !r
                }
                if k & 1 != 0 {
                    r = r.wrapping_add(1)
                }
                if d != ZR {
                    x[d] = trim(if condition(self.f, c) { x[n] } else { r }, wide)
                }
            }
            Op::Other(i) => {
                if !self.data(i) {
                    return false;
                }
            }
        }
        self.pc = pc;
        true
    }

    fn data(&mut self, i: u32) -> bool {
        let wide = i >> 31 != 0;
        let bits = width(wide);
        let d = z((i & 31) as usize);
        let a = trim(self.x[z((i >> 5 & 31) as usize)], wide);
        let b = trim(self.x[z((i >> 16 & 31) as usize)], wide);
        let s = i >> 10 & 63;
        let op = i >> 29 & 3;
        let r = match i {
            _ if i & 0x7f800000 == 0x72800000 => {
                let shift = 16 * (i >> 21 & 3);
                (self.x[d] & !(65535 << shift)) | (((i >> 5 & 65535) as u64) << shift)
            }
            _ if i & 0x1f800000 == 0x13000000 => {
                let rot = i >> 16 & 63;
                let (offset, len, val) = if s >= rot {
                    (0, s - rot + 1, a >> rot)
                } else {
                    (bits.wrapping_sub(rot) & 63, s + 1, a)
                };
                let v = match op {
                    0 => sx(val, len),
                    1 => {
                        return self.write(
                            d,
                            (self.x[d] & !(mask(len) << offset)) | ((val & mask(len)) << offset),
                            wide,
                        );
                    }
                    2 => val & mask(len),
                    _ => return false,
                };
                v << offset
            }
            _ if i & 0x7fa00000 == 0x13800000 => ((((a as u128) << bits) | b as u128) >> s) as u64,
            _ if i & 0x1f000000 == 0x1b000000 => {
                let acc = self.x[z((i >> 10 & 31) as usize)];
                let v = match i >> 21 & 7 {
                    0 => a.wrapping_mul(b),
                    1 => (a as i32 as i64 * b as i32 as i64) as u64,
                    5 => (a as u32 as u64) * (b as u32 as u64),
                    2 => ((a as i64 as i128 * b as i64 as i128) >> 64) as u64,
                    6 => ((a as u128 * b as u128) >> 64) as u64,
                    _ => return false,
                };
                if i >> 15 & 1 == 0 {
                    acc.wrapping_add(v)
                } else {
                    acc.wrapping_sub(v)
                }
            }
            _ if i & 0x7fe00000 == 0x5ac00000 => match s {
                0 => a.reverse_bits() >> (64 - bits),
                1 => ((a & 0xff00ff00ff00ff) << 8) | ((a >> 8) & 0xff00ff00ff00ff),
                2 => a.swap_bytes().rotate_left(32),
                3 => a.swap_bytes(),
                4 => (a.leading_zeros() - (64 - bits)) as u64,
                5 => {
                    ((a ^ (sx(a, bits) as i64 >> 63) as u64)
                        .wrapping_shl(64 - bits)
                        .leading_zeros()
                        .min(bits)
                        - 1) as u64
                }
                _ => return false,
            },
            _ if i & 0x7fe00000 == 0x1ac00000 => match s {
                2 => a.checked_div(b).unwrap_or(0),
                3 => {
                    if b == 0 {
                        0
                    } else {
                        (sx(a, bits) as i64).wrapping_div(sx(b, bits) as i64) as u64
                    }
                }
                8..=11 => shift(a, s - 8, b as u32 & (bits - 1), wide),
                _ => return false,
            },
            _ if i & 0x1fe0fc00 == 0x1a000000 => {
                let (v, f) = add(a, if op & 2 == 0 { b } else { !b }, self.f & 2 != 0, wide);
                if op & 1 != 0 {
                    self.f = f
                }
                v
            }
            _ if i & 0x3fe00410 == 0x3a400000 => {
                let b = if s & 2 != 0 { (i >> 16 & 31) as u64 } else { b };
                self.f = if condition(self.f, i >> 12 & 15) {
                    add(a, if op & 2 != 0 { !b } else { b }, op & 2 != 0, wide).1
                } else {
                    i & 15
                };
                return true;
            }
            _ => return false,
        };
        self.write(d, r, wide)
    }
    fn write(&mut self, d: usize, r: u64, wide: bool) -> bool {
        if d != ZR {
            self.x[d] = trim(r, wide)
        }
        true
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn carry_and_signed_overflow() {
        assert_eq!(add(0x7fff_ffff, 0, true, false), (0x80000000, 9));
        assert_eq!(add(u64::MAX, 0, true, true), (0, 6));
        assert_eq!(add(0, !1, true, true), (u64::MAX, 8));
        assert!(condition(9, 10));
        assert!(!condition(8, 10));
    }
    #[test]
    fn sp_and_zero() {
        let mut cpu = Cpu::default();
        for i in [0x910083ff, 0x910003e0, 0xeb00001f, 0x9a9f17e1] {
            assert!(cpu.integer(decode(i, cpu.pc)));
        }
        assert_eq!((cpu.x[31], cpu.x[0], cpu.x[1], cpu.x[ZR]), (32, 32, 1, 0));
    }
}
