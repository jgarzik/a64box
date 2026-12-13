//! Single-CPU virt board. The timer uses the host monotonic clock.
use std::io::{Read, Write};
use std::sync::mpsc::Receiver;
use std::time::Instant;

pub struct Board {
    start: Instant,
    input: Receiver<u8>,
    rx: Option<u8>,
    uart: [u32; 32],
    enabled: u64,
    pending: u64,
    active: u64,
    priority: [u8; 64],
    dist: u32,
    control: u32,
    pmr: u8,
}
impl Board {
    pub fn new() -> Self {
        let (tx, input) = std::sync::mpsc::sync_channel(256);
        std::thread::spawn(move || {
            for b in std::io::stdin().lock().bytes().map_while(Result::ok) {
                if tx.send(b).is_err() {
                    break;
                }
            }
        });
        Self {
            start: Instant::now(),
            input,
            rx: None,
            uart: [0; 32],
            enabled: 65535,
            pending: 0,
            active: 0,
            priority: [0; 64],
            dist: 0,
            control: 0,
            pmr: 0,
        }
    }
    pub fn now(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64 / 16
    }
    fn level(&mut self, id: u32, set: bool) {
        self.pending = (self.pending & !(1 << id)) | ((set as u64) << id);
    }
    pub fn poll(&mut self, virt: bool, phys: bool) -> bool {
        self.level(27, virt);
        self.level(30, phys);
        if self.rx.is_none() {
            self.rx = self.input.try_recv().ok()
        }
        self.level(33, self.uart[14] & self.raw() != 0);
        self.irq() != 1023
    }
    fn raw(&self) -> u32 {
        0x20 | if self.rx.is_some() { 0x50 } else { 0 }
    }
    fn irq(&self) -> u32 {
        let mut best = 1023;
        let mut priority = self.pmr;
        if self.control & self.dist & 1 != 0 {
            let mut set = self.enabled & self.pending & !self.active;
            while set != 0 {
                let id = set.trailing_zeros();
                let p = self.priority[id as usize];
                if p < priority {
                    best = id;
                    priority = p;
                }
                set &= set - 1;
            }
        }
        best
    }
    pub fn io(&mut self, pa: u64, size: usize, write: Option<u64>) -> u64 {
        let w = write.unwrap_or_default() as u32;
        let store = write.is_some();
        let reg = |r: &mut u32| {
            if store {
                *r = w
            }
            *r
        };
        let off = (pa & 65535) as usize;
        (match pa >> 16 {
            0x900 => match off {
                0 if store => {
                    let mut out = std::io::stdout().lock();
                    let _ = out.write_all(&[w as u8]);
                    let _ = out.flush();
                    0
                }
                0 => {
                    let b = self.rx.take();
                    self.rx = self.input.try_recv().ok();
                    b.unwrap_or(0) as u32
                }
                0x18 => 0x80 | if self.rx.is_none() { 16 } else { 0 },
                0x3c => self.raw(),
                0x40 => self.raw() & self.uart[14],
                _ if off < 128 => reg(&mut self.uart[off / 4]),
                0xfe0..=0xfff => [0x11, 0x10, 0x14, 0, 13, 240, 5, 177][(off - 0xfe0) / 4],
                _ => 0,
            },
            0x801 => match off {
                0 => reg(&mut self.control),
                4 => {
                    if store {
                        self.pmr = w as u8
                    }
                    self.pmr as u32
                }
                12 => {
                    let id = self.irq();
                    if id < 64 {
                        self.pending &= !(1 << id);
                        self.active |= 1 << id
                    }
                    id
                }
                16 if store && w & 1023 < 64 => {
                    self.active &= !(1 << (w & 63));
                    0
                }
                24 => self.irq(),
                0xfc => 0x0202043b,
                _ => 0,
            },
            0x800 => match off {
                0 => reg(&mut self.dist),
                4 => 1,
                8 => 0x0200043b,
                0x100..=0x387 if off & 0x7f < 8 => {
                    let r = match off >> 8 {
                        1 => &mut self.enabled,
                        2 => &mut self.pending,
                        _ => &mut self.active,
                    };
                    let shift = (off & 4) * 8;
                    if store {
                        let mask = (w as u64) << shift;
                        if off & 128 == 0 {
                            *r |= mask
                        } else {
                            *r &= !mask
                        }
                    }
                    (*r >> shift) as u32
                }
                0x400..=0x43f => {
                    let mut value = 0;
                    for j in 0..size.min(4).min(0x440 - off) {
                        let p = &mut self.priority[off - 0x400 + j];
                        if store {
                            *p = (w >> (8 * j)) as u8
                        }
                        value |= (*p as u32) << (8 * j)
                    }
                    value
                }
                0x800..=0x83f => 0x01010101,
                0xf00 if store => {
                    if w >> 24 & 3 == 2 || w >> 24 & 3 == 0 && w >> 16 & 1 != 0 {
                        self.pending |= 1 << (w & 15)
                    }
                    0
                }
                0xfe8 => 0x20,
                _ => 0,
            },
            _ => 0,
        }) as u64
    }
}
