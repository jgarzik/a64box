//! Single A64 PE. Commit PC only after all faultable operations succeed.
use crate::{RAM_BASE, a64::*, memory::*};
use memmap2::MmapMut;
use std::error::Error;
const SPSR: usize = 0xc200;
const ELR: usize = 0xc201;
const VBAR: usize = 0xc600;
const ESR: usize = 0xc290;
const FAR: usize = 0xc300;
const SP0: usize = 0xc208;
const SP1: usize = 0xe208;
const PHYS: usize = 0xdf10;
const VIRT: usize = 0xdf18;
struct Machine {
    cpu: Cpu,
    mem: Memory,
    v: [u128; 32],
    ps: u64,
    exclusive: Option<u64>,
    halt: bool,
}
pub fn run(ram: MmapMut, pc: u64, tree: u64) -> Result<(), Box<dyn Error>> {
    let mut m = Machine {
        cpu: Cpu {
            pc,
            ..Default::default()
        },
        mem: Memory::new(ram),
        v: [0; 32],
        ps: 0x3c5,
        exclusive: None,
        halt: false,
    };
    m.cpu.x[0] = tree;
    m.mem.sys[SCTLR] = 0x30d00800;
    let mut count = 0u64;
    let trace = std::env::var_os("ARMEMU_TRACE").is_some();
    while !m.halt {
        count += 1;
        if count & 1023 == 0 {
            m.poll();
        }
        let pc = m.cpu.pc;
        let pa = match m.mem.address(pc, Access::Fetch) {
            Ok(a) => a,
            Err(f) => {
                if pc == m.mem.sys[VBAR] + 0x200 {
                    return Err(format!("unmapped exception vector {pc:x} {f:?}").into());
                }
                m.abort(f, true);
                continue;
            }
        };
        let off = pa.wrapping_sub(RAM_BASE) as usize;
        if off >= m.mem.ram.len() || pc & 3 != 0 {
            return Err(format!("bad fetch {pc:x} -> {pa:x}, lr {:x}", m.cpu.x[30]).into());
        }
        let i = u32::from_le_bytes(m.mem.ram[off..off + 4].try_into().unwrap());
        if trace {
            eprintln!("{pc:016x} {i:08x} {:x?} {:x}", m.cpu.x, m.cpu.f)
        }
        if m.cpu.integer(decode(i, pc)) {
            continue;
        }
        let outcome = m.step(i);
        match outcome{
            Ok(true)=>(),
            Err(f)=>m.abort(f,false),
            Ok(false)=>return Err(format!("unimplemented {i:08x} at {pc:x} pa {pa:x} after {count} instructions, pstate {:x}, x {:x?}",m.ps,m.cpu.x).into())
        }
    }
    Ok(())
}
impl Machine {
    fn state(&mut self, ps: u64) {
        if (ps ^ self.ps) & 1 != 0 {
            let sp = if ps & 1 == 0 { SP0 } else { SP1 };
            self.mem.sys[if sp == SP0 { SP1 } else { SP0 }] = self.cpu.x[31];
            self.cpu.x[31] = self.mem.sys[sp];
        }
        self.cpu.f = (ps >> 28 & 15) as u32;
        self.ps = ps & 0x0fffffff;
        self.mem.el0 = ps & 12 == 0;
    }
    fn exception(&mut self, ec: u64, iss: u64, irq: bool) {
        let offset = if self.mem.el0 {
            0x400
        } else if self.ps & 1 != 0 {
            0x200
        } else {
            0
        };
        self.mem.sys[SPSR] = self.ps | ((self.cpu.f as u64) << 28);
        self.mem.sys[ELR] = self.cpu.pc;
        if !irq {
            self.mem.sys[ESR] = (ec << 26) | (1 << 25) | iss
        }
        self.state(0x3c5 | ((self.cpu.f as u64) << 28));
        self.cpu.pc = self.mem.sys[VBAR].wrapping_add(offset + if irq { 128 } else { 0 });
        self.exclusive = None;
    }
    fn abort(&mut self, Fault(va, iss): Fault, fetch: bool) {
        self.mem.sys[FAR] = va;
        self.exception(
            (if fetch { 32 } else { 36 }) + u64::from(!self.mem.el0),
            iss,
            false,
        )
    }
    fn timer(&self, t: usize) -> u64 {
        let ctl = self.mem.sys[t + 1] & 3;
        ctl | if ctl & 1 != 0 && self.mem.board.now().wrapping_sub(self.mem.sys[t + 2]) as i64 >= 0
        {
            4
        } else {
            0
        }
    }
    fn poll(&mut self) -> bool {
        let (virt, phys) = (self.timer(VIRT) == 5, self.timer(PHYS) == 5);
        let pending = self.mem.board.poll(virt, phys);
        if pending && self.ps & 128 == 0 {
            self.exception(0, 0, true)
        }
        pending
    }
    fn step(&mut self, i: u32) -> Result<bool, Fault> {
        let pc = self.cpu.pc;
        let mut next = pc.wrapping_add(4);
        let d = z((i & 31) as usize);
        if i & 0x3f000000 == 0x0c000000 {
            if !self.structure(i)? {
                return Ok(false);
            }
        } else if i & 0x0e000000 == 0x0e000000 {
            if !crate::simd::execute(i, &mut self.v, &mut self.cpu) {
                return Ok(false);
            }
        } else if i & 0x0a000000 == 0x08000000 {
            if !self.load_store(i)? {
                return Ok(false);
            }
        } else if i == 0xd69f03e0 {
            self.state(self.mem.sys[SPSR]);
            next = self.mem.sys[ELR];
        } else if i & 0xffe0001f == 0xd4000001 {
            self.cpu.pc = next;
            self.exception(0x15, (i >> 5 & 65535) as u64, false);
            return Ok(true);
        } else if i == 0xd4000002 {
            self.cpu.x[0] = match self.cpu.x[0] as u32 {
                0x84000000 => 2,
                0x84000008 | 0x84000009 => {
                    self.halt = true;
                    0
                }
                _ => u64::MAX,
            }
        } else if i == 0xd503207f {
            while !self.poll() {
                std::thread::sleep(std::time::Duration::from_micros(50))
            }
            if self.cpu.pc != pc {
                return Ok(true);
            }
        } else if i & 0xfffff01f == 0xd503201f || i & 0xfffff01f == 0xd503301f {
            if i & 0xff == 0x5f {
                self.exclusive = None
            }
        } else if i & 0xfffff0df == 0xd50340df {
            let bits = (i as u64 >> 2) & 0x3c0;
            if i & 32 == 0 {
                self.ps |= bits
            } else {
                self.ps &= !bits
            }
        } else if i & 0xfffffeff == 0xd50040bf {
            self.state((self.ps & !1) | ((i as u64 >> 8) & 1) | ((self.cpu.f as u64) << 28))
        } else if i & 0xffc00000 == 0xd5000000 {
            let key = (i >> 5 & 65535) as usize;
            let v = self.cpu.x[d];
            if i >> 21 & 1 != 0 {
                let value = match key {
                    0xc000 => 0x411fd070,
                    0xc005 => 0x80000000,
                    0xc020 => 0x11,
                    0xc038 => 0xf001124,
                    0xd801 => 0x8444c004,
                    0xd807 => 4,
                    0xc801 => 0x0a200023,
                    0xc800 => 0x701fe01a,
                    0xc212 => self.ps & 12,
                    0xc210 => self.ps & 1,
                    0xda11 => self.ps & 0x3c0,
                    0xda10 => (self.cpu.f as u64) << 28,
                    0xdf00 => 62500000,
                    0xdf01 | 0xdf02 => self.mem.board.now(),
                    0xdf11 | 0xdf19 => self.timer(key - 1),
                    PHYS | VIRT => {
                        self.mem.sys[key + 2].wrapping_sub(self.mem.board.now()) as u32 as u64
                    }
                    _ => self.mem.sys[key],
                };
                if d != ZR {
                    self.cpu.x[d] = value
                }
            } else {
                match key {
                    0xda11 => self.ps = (self.ps & !0x3c0) | (v & 0x3c0),
                    0xda10 => self.cpu.f = (v >> 28 & 15) as u32,
                    PHYS | VIRT => {
                        self.mem.sys[key + 2] = self.mem.board.now().wrapping_add(sx(v, 32))
                    }
                    SCTLR | TTBR | 0xc101 | TCR => {
                        self.mem.sys[key] = v;
                        self.mem.flush()
                    }
                    0x4400..=0x447f => self.mem.flush(),
                    0x5ba1 => {
                        for j in 0..4 {
                            self.mem.transfer((v & !63) + 16 * j, 16, Some(0))?;
                        }
                    }
                    0x43c0..=0x43c3 => {
                        let access = if key & 1 == 0 {
                            Access::Read
                        } else {
                            Access::Write
                        };
                        self.mem.sys[0xc3a0] = match self.mem.walk(v, access, key & 2 != 0) {
                            Ok(pa) => pa & !4095,
                            Err(f) => 1 | (f << 1),
                        }
                    }
                    _ => self.mem.sys[key] = v,
                }
            }
        } else {
            return Ok(false);
        }
        self.cpu.pc = next;
        Ok(true)
    }
    fn structure(&mut self, i: u32) -> Result<bool, Fault> {
        let d = (i & 31) as usize;
        let n = (i >> 5 & 31) as usize;
        let m = (i >> 16 & 31) as usize;
        let size = 8 << ((i >> 30) & 1);
        let count = match i >> 12 & 15 {
            7 => 1,
            10 => 2,
            6 => 3,
            2 => 4,
            _ => return Ok(false),
        };
        let load = i >> 22 & 1 != 0;
        let mut addr = self.cpu.x[n];
        for j in 0..count {
            let v = &mut self.v[(d + j) % 32];
            let value = self.mem.transfer(addr, size, (!load).then_some(*v))?;
            if load {
                *v = value
            }
            addr = addr.wrapping_add(size as u64)
        }
        if i >> 23 & 1 != 0 {
            self.cpu.x[n] = if m == 31 {
                addr
            } else {
                self.cpu.x[n].wrapping_add(self.cpu.x[m])
            };
        }
        Ok(true)
    }
    fn load_store(&mut self, i: u32) -> Result<bool, Fault> {
        let d = (i & 31) as usize;
        let n = (i >> 5 & 31) as usize;
        let m = z((i >> 16 & 31) as usize);
        let t = (i >> 10 & 31) as usize;
        let vec = i >> 26 & 1 != 0;
        let opc = i >> 22 & 3;
        let sz = i >> 30;
        let mut scale = sz;
        let mut addr = self.cpu.x[n];
        let mut wb = None;
        let mut second = None;
        let mut load = opc & 1 != 0;
        let mut signed = false;
        let mut narrow = false;
        let mut status = None;
        match i >> 27 & 7 {
            3 => {
                if sz == 3 {
                    return Ok(!vec);
                }
                addr = self.cpu.pc.wrapping_add(sx((i >> 5) as u64, 19) << 2);
                signed = !vec && sz == 2;
                scale = if vec { sz + 2 } else { 2 + (sz & 1) };
                load = true;
            }
            5 => {
                second = Some(t);
                signed = !vec && sz == 1;
                scale = if vec { sz + 2 } else { 2 + (sz >> 1) };
                let mode = i >> 23 & 3;
                let updated = addr.wrapping_add(sx((i >> 15) as u64, 7) << scale);
                if mode & 1 != 0 {
                    wb = Some(updated)
                }
                if mode != 1 {
                    addr = updated
                }
            }
            7 => {
                if vec {
                    if opc >= 2 {
                        scale = 4
                    }
                } else if opc >= 2 {
                    if sz == 3 {
                        return Ok(true);
                    }
                    signed = true;
                    narrow = opc == 3;
                    load = true;
                }
                if i >> 24 & 1 != 0 {
                    addr = addr.wrapping_add(((i >> 10 & 4095) as u64) << scale)
                } else if i >> 21 & 1 != 0 {
                    if i >> 10 & 3 != 2 {
                        return Ok(false);
                    }
                    addr =
                        addr.wrapping_add(extend(self.cpu.x[m], i >> 13 & 7, scale * (i >> 12 & 1)))
                } else {
                    let mode = i >> 10 & 3;
                    let updated = addr.wrapping_add(sx((i >> 12) as u64, 9));
                    if mode & 1 != 0 {
                        wb = Some(updated)
                    }
                    if mode != 1 {
                        addr = updated
                    }
                }
            }
            1 if !vec => {
                if i >> 23 & 1 == 0 {
                    if i >> 21 & 1 != 0 {
                        second = Some(t)
                    }
                    if load {
                        self.exclusive = Some(addr)
                    } else if self.exclusive.take() != Some(addr) {
                        if m != ZR {
                            self.cpu.x[m] = 1
                        }
                        return Ok(true);
                    } else {
                        status = Some(m)
                    }
                }
            }
            _ => return Ok(false),
        }
        let size = 1usize << scale;
        let mut values = [0; 2];
        for (j, r) in [Some(d), second].into_iter().flatten().enumerate() {
            let value = if vec {
                self.v[r]
            } else {
                self.cpu.x[z(r)] as u128
            };
            values[j] = self
                .mem
                .transfer(addr, size, if load { None } else { Some(value) })?;
            addr = addr.wrapping_add(size as u64);
        }
        if load {
            for (j, r) in [Some(d), second].into_iter().flatten().enumerate() {
                if vec {
                    self.v[r] = values[j]
                } else if r != 31 {
                    let v = values[j] as u64;
                    self.cpu.x[r] = if signed {
                        trim(sx(v, size as u32 * 8), !narrow)
                    } else {
                        v
                    };
                }
            }
        }
        if let Some(r) = status {
            self.cpu.x[r] = 0
        }
        if let Some(v) = wb {
            self.cpu.x[n] = v
        }
        Ok(true)
    }
}
