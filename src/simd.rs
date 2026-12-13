//! AdvSIMD operations over little-endian packed lanes.
use crate::a64::{Cpu, ZR, mask, sx, trim, z};

fn lanes(bits: u32, a: u128, b: u128, op: impl Fn(u64, u64) -> u64) -> u128 {
    let mut result = 0;
    let m = mask(bits);
    for j in 0..128 / bits {
        let offset = j * bits;
        let v = op((a >> offset) as u64 & m, (b >> offset) as u64 & m);
        result |= ((v & m) as u128) << offset;
    }
    result
}
pub fn execute(i: u32, v: &mut [u128; 32], cpu: &mut Cpu) -> bool {
    let d = (i & 31) as usize;
    let n = (i >> 5 & 31) as usize;
    let m = (i >> 16 & 31) as usize;
    let (a, b, old) = (v[n], v[m], v[d]);
    let q = i >> 30 & 1 != 0;
    let u = i >> 29 & 1 != 0;
    let sz = i >> 22 & 3;
    let bits = 8 << sz;
    let len = if q { 128 } else { 64 };
    let result = match i {
        _ if i & 0xbf3ffc00 == 0x0e20a800 => {
            lanes(bits, a, 0, |x, _| 0u64.wrapping_sub(x >> (bits - 1)))
        }

        _ if i & 0x9f20fc00 == 0x0e204400 => lanes(bits, a, b, |x, y| {
            let amount = y as i8;
            if amount >= 0 {
                x.checked_shl(amount as u32).unwrap_or(0)
            } else if u {
                x.checked_shr(amount.unsigned_abs() as u32).unwrap_or(0)
            } else {
                ((sx(x, bits) as i64) >> amount.unsigned_abs().min(63)) as u64
            }
        }),

        _ if i & 0xbfe08c00 == 0x0e000000 => {
            let mut r = 0;
            let count = (i >> 13 & 3) + 1;
            for j in 0..len / 8 {
                let idx = (b >> (j * 8)) as u8 as u32;
                let byte = if idx < 16 * count {
                    v[(n + idx as usize / 16) % 32] >> ((idx % 16) * 8)
                } else if i & 4096 != 0 {
                    old >> (j * 8)
                } else {
                    0
                };
                r |= (byte & 255) << (j * 8)
            }
            r
        }

        _ if i & 0xbf3ffc00 == 0x0e31b800 || i & 0xbf3ffc00 == 0x2e30a800 => {
            let mut r = 0;
            for j in 0..len / bits {
                let x = (a >> (j * bits)) & mask(bits) as u128;
                r = if u { r.max(x) } else { r + x };
            }
            r & mask(bits) as u128
        }

        _ if i & 0xbf3ffc00 == 0x0e214000 && bits < 64 => {
            let mut r = 0;
            for j in 0..64 / bits {
                r |= ((a >> (2 * j * bits)) & mask(bits) as u128) << (j * bits)
            }
            if q {
                (old & u64::MAX as u128) | (r << 64)
            } else {
                r
            }
        }

        _ if i & 0xbf208c00 == 0x0e000800 => {
            let count = len / bits;
            if count < 2 {
                return false;
            }
            let half = i >> 14 & 1;
            let mut r = 0;
            for j in 0..count {
                let index = match i >> 12 & 3 {
                    1 => 2 * j + half,
                    2 => (j & 1) * count + (j & !1) + half,
                    3 => (j & 1) * count + j / 2 + half * (count / 2),
                    _ => return false,
                };
                let value = if index < count { a } else { b };
                r |= ((value >> ((index % count) * bits)) & mask(bits) as u128) << (j * bits);
            }
            r
        }
        _ if i & 0xbf80fc00 == 0x0f008400 => {
            let imm = i >> 16 & 127;
            if !(8..64).contains(&imm) {
                return false;
            }
            let width = 1 << (31 - imm.leading_zeros());
            let mut r = 0;
            for j in 0..64 / width {
                r |= ((a >> (j * width * 2 + 2 * width - imm)) & mask(width) as u128) << (j * width)
            }
            if q {
                (old & u64::MAX as u128) | (r << 64)
            } else {
                r
            }
        }
        _ if i & 0x9f20fc00 == 0x0e20bc00 || i & 0xbf20f400 == 0x2e20a400 => {
            let mut r = 0;
            for j in 0..len / bits {
                let val = if j < len / bits / 2 { a } else { b };
                let x = val >> ((j * bits * 2) % len);
                let l = x & mask(bits) as u128;
                let h = (x >> bits) & mask(bits) as u128;
                r |= ((if u && i & 2048 != 0 {
                    l.min(h)
                } else if u {
                    l.max(h)
                } else {
                    l + h
                }) & mask(bits) as u128)
                    << (j * bits)
            }
            r
        }

        _ if i & 0xff3ffc00 == 0x1e270000 => cpu.x[z(n)] as u32 as u128,
        _ if i & 0xfffffc00 == 0x9e670000 => cpu.x[z(n)] as u128,
        _ if matches!(i & 0xfffffc00, 0x9e660000 | 0x1e260000) => {
            if d != 31 {
                cpu.x[d] = trim(a as u64, i >> 31 != 0)
            }
            return true;
        }
        _ if i & 0x9fe08400 == 0x0e000400 || i & 0xffe0fc00 == 0x5e000400 => {
            let size = m.trailing_zeros();
            if size > 3 {
                return false;
            }
            let width = 8 << size;
            let shift = (m as u32 >> (size + 1)) * width;
            let mask = mask(width) as u128;
            let lane = (a >> shift) & mask;
            let op = i >> 11 & 15;
            if u {
                let value = (a >> ((op >> size) * width)) & mask;
                (old & !(mask << shift)) | (value << shift)
            } else if i >> 28 & 1 != 0 {
                lane
            } else {
                match op {
                    0 => lanes(width, lane, 0, |_, _| lane as u64),
                    1 => lanes(width, 0, 0, |_, _| cpu.x[z(n)]),
                    3 => (old & !(mask << shift)) | (((cpu.x[z(n)] as u128) & mask) << shift),
                    5 | 7 => {
                        if d != 31 {
                            cpu.x[d] = trim(
                                if op == 5 {
                                    sx(lane as u64, width)
                                } else {
                                    lane as u64
                                },
                                q,
                            )
                        }
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        _ if i & 0xbfe08400 == 0x2e000000 => {
            let shift = (i >> 11 & 15) * 8;
            if shift >= len {
                return false;
            }
            if shift == 0 {
                a
            } else {
                (a >> shift) | (b << (len - shift))
            }
        }
        _ if i & 0x9ff80400 == 0x0f000400 => {
            let imm = ((i >> 5 & 31) | (i >> 11 & 224)) as u64;
            let mode = i >> 12 & 15;
            let (width, value) = match mode {
                0..=7 => (32, imm << ((mode >> 1) * 8)),
                8..=11 => (16, imm << ((mode >> 1 & 1) * 8)),
                12 => (32, (imm << 8) | 255),
                13 => (32, (imm << 16) | 65535),
                14 if !u => (8, imm),
                14 => (
                    64,
                    (0..8).fold(0, |v, j| v | (((imm >> j & 1) * 255) << (j * 8))),
                ),
                _ => return false,
            };
            let pattern = lanes(width, 0, 0, |_, _| value);
            if mode < 12 && mode & 1 != 0 {
                if u { old & !pattern } else { old | pattern }
            } else if u && mode != 14 {
                !pattern
            } else {
                pattern
            }
        }
        _ if i & 0x9f800400 == 0x0f000400 => {
            let imm = i >> 16 & 127;
            if imm < 8 {
                return false;
            }
            let width = 1 << (31 - imm.leading_zeros());
            let right = 2 * width - imm;
            let left = imm - width;
            match i >> 11 & 31 {
                0 => lanes(width, a, 0, |x, _| {
                    if u {
                        x.checked_shr(right).unwrap_or(0)
                    } else {
                        ((sx(x, width) as i64) >> right.min(63)) as u64
                    }
                }),
                10 => lanes(width, a, old, |x, y| {
                    (x << left) | if u { y & ((1 << left) - 1) } else { 0 }
                }),
                8 if u => lanes(width, a, old, |x, y| {
                    x.checked_shr(right).unwrap_or(0)
                        | (y & !mask(width).checked_shr(right).unwrap_or(0))
                }),
                _ => return false,
            }
        }
        _ if i & 0x9f3ffc00 == 0x0e200800 => {
            let group = if u { 32 } else { 64 };
            if bits >= group {
                return false;
            }
            lanes(group, a, 0, |x, _| {
                (0..group / bits).fold(0, |v, j| (v << bits) | (x >> (j * bits) & mask(bits)))
            })
        }
        _ if i & 0xbf3ffc00 == 0x0e209800 => {
            lanes(bits, a, 0, |x, _| if x == 0 { u64::MAX } else { 0 })
        }
        _ if i & 0xbffffc00 == 0x2e205800 => !a,
        _ if i & 0xbffffc00 == 0x0e205800 => lanes(8, a, 0, |x, _| x.count_ones() as u64),
        _ if i & 0x9f200400 == 0x0e200400 => match i >> 11 & 31 {
            3 => match sz + 4 * u as u32 {
                0 => a & b,
                1 => a & !b,
                2 => a | b,
                3 => a | !b,
                4 => a ^ b,
                5 => (a & old) | (b & !old),
                6 => (a & b) | (old & !b),
                _ => (a & !b) | (old & b),
            },
            6 | 7 => lanes(bits, a, b, |x, y| {
                let (x, y) = if u {
                    (x, y)
                } else {
                    (x ^ (1 << (bits - 1)), y ^ (1 << (bits - 1)))
                };
                if x > y || i >> 11 & 1 != 0 && x == y {
                    u64::MAX
                } else {
                    0
                }
            }),
            16 => lanes(
                bits,
                a,
                b,
                if u {
                    u64::wrapping_sub
                } else {
                    u64::wrapping_add
                },
            ),
            17 => lanes(bits, a, b, |x, y| {
                if if u { x == y } else { x & y != 0 } {
                    u64::MAX
                } else {
                    0
                }
            }),
            19 => lanes(bits, a, b, u64::wrapping_mul),
            _ => return false,
        },
        _ => return false,
    };
    v[d] = if q { result } else { result as u64 as u128 };
    debug_assert_eq!(cpu.x[ZR], 0);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotate_lanes_and_insert() {
        let mut cpu = Cpu::default();
        let mut v = [0; 32];
        v[4] = 0x80000001000000027fffffff00000081;
        for i in [0x6f390486, 0x6f395486] {
            assert!(execute(i, &mut v, &mut cpu));
        }
        for j in 0..4 {
            assert_eq!(
                (v[6] >> (32 * j)) as u32,
                ((v[4] >> (32 * j)) as u32).rotate_right(7)
            );
        }
        v[3] = v[4];
        v[17] = 9;
        assert!(execute(0x5e180473, &mut v, &mut cpu));
        assert!(execute(0x6e180671, &mut v, &mut cpu));
        assert_eq!(v[17], 0x80000001000000020000000000000009);
    }
}
