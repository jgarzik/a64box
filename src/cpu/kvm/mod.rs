//! Private x86 long-mode execution environment. Only trusted generated code
//! runs here. The ARM address windows never include the monitor or its stack.
use super::{Cpu, mmu::Access};
use crate::{board::RAM_BASE, ram::Ram};
use memmap2::{MmapMut, MmapOptions};
use std::{
    fs::{File, OpenOptions},
    io::{Error, ErrorKind, Result},
    os::fd::{AsRawFd, FromRawFd},
    sync::Arc,
};

const M: usize = 1 << 20;
const SLOT: usize = 8 * M;
const BASE: u64 = 0xffff_8000_0000_0000;
const STATE: u64 = BASE + 2 * M as u64;
const ROOT: usize = 4 * M;
const NX: u64 = 1 << 63;
const PAGE: usize = 4096;
const COUNT: usize = std::mem::offset_of!(Cpu, countdown);
const PF: usize = 128;
const PROBE: usize = 160;
const FAIL: usize = 176;
const START: usize = 256;
const LIMIT: u64 = 1 << 45;
const WRITE: u64 = 2 * LIMIT;

// linux/kvm.h and asm/kvm.h, x86-64 API v12. No pointer-bearing structs.
#[repr(C)]
#[derive(Default)]
struct Segment {
    base: u64,
    limit: u32,
    selector: u16,
    kind: u8,
    present: u8,
    dpl: u8,
    db: u8,
    s: u8,
    l: u8,
    g: u8,
    avl: u8,
    unusable: u8,
    pad: u8,
}
#[repr(C)]
#[derive(Default)]
struct Table {
    base: u64,
    limit: u16,
    pad: [u16; 3],
}
#[repr(C)]
#[derive(Default)]
struct Special {
    cs: Segment,
    ds: Segment,
    es: Segment,
    fs: Segment,
    gs: Segment,
    ss: Segment,
    tr: Segment,
    ldt: Segment,
    gdt: Table,
    idt: Table,
    cr0: u64,
    cr2: u64,
    cr3: u64,
    cr4: u64,
    cr8: u64,
    efer: u64,
    apic: u64,
    irq: [u64; 4],
}
#[repr(C)]
#[derive(Default)]
struct Regs {
    rax: u64,
    rbx: u64,
    rcx: u64,
    rdx: u64,
    rsi: u64,
    rdi: u64,
    rsp: u64,
    rbp: u64,
    r8: u64,
    r9: u64,
    r10: u64,
    r11: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rip: u64,
    rflags: u64,
}
const _: () = {
    assert!(size_of::<Special>() == 312);
    assert!(size_of::<Regs>() == 144);
    assert!(COUNT + 4 < M);
};

fn ioctl(fd: &File, op: u64, arg: usize) -> Result<i32> {
    // SAFETY: private callers pair each ioctl with its UAPI scalar or live buffer.
    let n = unsafe { libc::ioctl(fd.as_raw_fd(), op, arg) };
    if n < 0 {
        Err(Error::last_os_error())
    } else {
        Ok(n)
    }
}
fn device(fd: &File, op: u64, id: usize) -> Result<File> {
    // SAFETY: KVM_CREATE_VM and KVM_CREATE_VCPU return owned descriptors.
    Ok(unsafe { File::from_raw_fd(ioctl(fd, op, id)?) })
}
fn slot(vm: &File, id: u64, pa: u64, len: u64, ptr: *mut u8) -> Result<()> {
    let region = [id, pa, len, ptr as u64];
    ioctl(vm, 0x4020ae46, region.as_ptr() as usize)?;
    Ok(())
}

struct Vm {
    fd: File,
    ram: Arc<Ram>,
    memory: Vec<memmap2::MmapRaw>,
}
pub(crate) struct Vcpu {
    run: MmapMut,
    fd: File,
    vm: Arc<Vm>,
    id: usize,
    next: usize,
    fills: u64,
    entries: u64,
}
pub(crate) fn create(ram: Arc<Ram>, n: usize) -> Result<Vec<Vcpu>> {
    let sys = OpenOptions::new().read(true).write(true).open("/dev/kvm")?;
    if ioctl(&sys, 0xae00, 0)? != 12 {
        return Err(Error::other("expected KVM API 12"));
    }
    let run_size = ioctl(&sys, 0xae04, 0)? as usize;
    if run_size < PAGE {
        return Err(Error::other("short kvm_run"));
    }
    let mut cpuid = [0u64; 1 + 256 * 5];
    cpuid[0] = 256;
    ioctl(&sys, 0xc008ae05, cpuid.as_mut_ptr() as usize)?;
    let mut vm = Vm {
        fd: device(&sys, 0xae01, 0)?,
        ram,
        memory: Vec::new(),
    };
    let ptr = vm
        .ram
        .host_range(RAM_BASE, vm.ram.len() as usize)
        .ok_or_else(|| Error::other("bad RAM base"))?;
    slot(&vm.fd, 0, RAM_BASE, vm.ram.len(), ptr)?;
    for id in 0..n {
        let mut mem = MmapMut::map_anon(SLOT)?;
        slot(
            &vm.fd,
            id as u64 + 1,
            (id * SLOT) as u64,
            SLOT as u64,
            mem.as_mut_ptr(),
        )?;
        vm.memory.push(mem.into());
    }
    let vm = Arc::new(vm);
    (0..n)
        .map(|id| {
            let fd = device(&vm.fd, 0xae41, id)?;
            ioctl(&fd, 0x4008ae90, cpuid.as_ptr() as usize)?;
            // SAFETY: KVM_GET_VCPU_MMAP_SIZE supplies the shared run buffer length.
            let run = unsafe { MmapOptions::new().len(run_size).map_mut(&fd)? };
            let mut v = Vcpu {
                run,
                fd,
                vm: vm.clone(),
                id,
                next: 0,
                fills: 0,
                entries: 0,
            };
            v.init()?;
            Ok(v)
        })
        .collect()
}
impl Vcpu {
    // Each vCPU owns a distinct slot. The KVM thread is stopped whenever the
    // host touches it. No shadow PTE can refer to another runtime slot.
    fn mem(&mut self) -> &mut [u8] {
        // SAFETY: one Vcpu per index, mappings stay pinned in Vm until all
        // descriptors close. No references into a slot survive KVM_RUN.
        unsafe { std::slice::from_raw_parts_mut(self.vm.memory[self.id].as_mut_ptr(), SLOT) }
    }
    fn put(&mut self, off: usize, v: u64) {
        self.mem()[off..off + 8].copy_from_slice(&v.to_le_bytes())
    }
    fn get(&mut self, off: usize) -> u64 {
        u64::from_le_bytes(self.mem()[off..off + 8].try_into().unwrap())
    }
    fn bytes(&mut self, off: usize, b: &[u8]) {
        self.mem()[off..off + b.len()].copy_from_slice(b)
    }
    fn reset(&mut self) {
        let pa = (self.id * SLOT) as u64;
        self.mem()[ROOT..ROOT + 3 * PAGE].fill(0);
        self.put(ROOT + 256 * 8, pa + (ROOT + PAGE) as u64 + 3);
        self.put(ROOT + PAGE, pa + (ROOT + 2 * PAGE) as u64 + 3);
        self.put(ROOT + 2 * PAGE, pa | 0x81); // RX
        self.put(ROOT + 2 * PAGE + 8, (pa + 2 * M as u64) | NX | 0x83); // RW, NX
        self.next = ROOT + 3 * PAGE;
    }
    fn init(&mut self) -> Result<()> {
        self.reset();
        // Reload CR3 before entering a region. Enable SSE/AVX via XSETBV.
        // mov rax,cr3; mov cr3,rax; xor ecx,ecx; xor edx,edx;
        // mov eax,7; xsetbv; call r11; hlt
        self.bytes(
            0,
            &[
                0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8, 0x31, 0xc9, 0x31, 0xd2, 0xb8, 7, 0, 0, 0, 0x0f,
                1, 0xd1, 0x41, 0xff, 0xd3, 0xf4,
            ],
        );
        // #PF: halt for the host, discard error code and return to saved RIP.
        self.bytes(PF, &[0xf4, 0x48, 0x83, 0xc4, 8, 0x48, 0xcf]);
        // T2 probe: touch the selected alias and return success.
        self.bytes(PROBE, &[0x8a, 7, 0xb8, 1, 0, 0, 0, 0xc3]);
        self.bytes(FAIL, &[0x31, 0xc0, 0xc3]);
        self.put(3 * M + 8, 0x00af9b000000ffff);
        self.put(3 * M + 16, 0x00cf93000000ffff);
        let handler = BASE + PF as u64;
        self.put(
            3 * M + PAGE + 14 * 16,
            0x8e00_0008_0000 | (handler & 0xffff),
        );
        self.put(3 * M + PAGE + 14 * 16 + 8, handler >> 32);
        let mut s = Special::default();
        ioctl(&self.fd, 0x8138ae83, &raw mut s as usize)?;
        s.cs = Segment {
            limit: u32::MAX,
            selector: 8,
            kind: 11,
            present: 1,
            s: 1,
            l: 1,
            g: 1,
            ..Default::default()
        };
        for seg in [&mut s.ss, &mut s.ds, &mut s.es, &mut s.fs, &mut s.gs] {
            *seg = Segment {
                limit: u32::MAX,
                selector: 16,
                kind: 3,
                present: 1,
                s: 1,
                db: 1,
                g: 1,
                ..Default::default()
            };
        }
        s.gdt.base = BASE + 3 * M as u64;
        s.gdt.limit = 23;
        s.idt.base = s.gdt.base + PAGE as u64;
        s.idt.limit = 4095;
        s.cr0 = 0x80010033; // paging, WP, protected mode
        s.cr3 = (self.id * SLOT + ROOT) as u64;
        s.cr4 = 0x40620; // PAE, OSFXSR, OSXMMEXCPT, OSXSAVE
        s.efer = 0xd00; // LME, LMA, NXE
        ioctl(&self.fd, 0x4138ae84, &raw const s as usize)?;
        Ok(())
    }
    fn fill(&mut self, cpu: &Cpu, addr: u64) -> bool {
        let write = addr.wrapping_sub(LIMIT) < WRITE;
        let va = if write {
            addr.wrapping_sub(WRITE)
        } else {
            addr
        };
        if va.wrapping_add(LIMIT) >= WRITE || self.next + 3 * PAGE > SLOT {
            return false;
        }
        let ram = &self.vm.ram;
        let access = if write { Access::Write } else { Access::Read };
        let Ok(pa) = cpu
            .regime
            .walk(|p| ram.read_u64(p), va, access, cpu.el == 0)
        else {
            return false;
        };
        let Some(pfn) = ram.pfn(pa) else { return false };
        if write && ram.is_code_page(pfn) {
            return false;
        }
        let base = self.id * SLOT;
        let mut table = ROOT;
        for shift in [39, 30, 21] {
            let off = table + ((addr >> shift) as usize & 511) * 8;
            let entry = self.get(off);
            if entry == 0 {
                table = self.next;
                self.next += PAGE;
                self.mem()[table..table + PAGE].fill(0);
                self.put(off, (base + table) as u64 | 3);
            } else {
                table = (entry as usize & !4095) - base
            }
        }
        self.put(
            table + ((addr >> 12) as usize & 511) * 8,
            (pa & !4095) | NX | if write { 3 } else { 1 },
        );
        self.fills += 1;
        true
    }
    fn execute(&mut self, cpu: &Cpu, entry: usize, t2: bool) -> Result<Regs> {
        let mut r = Regs {
            rip: BASE,
            rflags: 2,
            rsp: BASE + ROOT as u64,
            r11: BASE + entry as u64,
            r12: STATE,
            rdi: STATE,
            rbp: cpu.sp,
            r14: cpu.pc,
            rbx: cpu.countdown as u64,
            ..Default::default()
        };
        ioctl(&self.fd, 0x4090ae82, &raw const r as usize)?;
        loop {
            self.entries += 1;
            match ioctl(&self.fd, 0xae80, 0) {
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                other => other?,
            };
            let reason = u32::from_le_bytes(self.run[8..12].try_into().unwrap());
            ioctl(&self.fd, 0x8090ae81, &raw mut r as usize)?;
            if reason != 5 {
                return Err(Error::other(format!("KVM exit {reason} at {:#x}", r.rip)));
            }
            if r.rip == BASE + 22 {
                return Ok(r);
            }
            if r.rip != BASE + PF as u64 + 1
                || !(BASE + 3 * M as u64 + 8192..=BASE + ROOT as u64 - 48).contains(&r.rsp)
            {
                return Err(Error::other("unexpected KVM halt"));
            }
            let frame = (r.rsp - BASE) as usize;
            let mut s = Special::default();
            ioctl(&self.fd, 0x8138ae83, &raw mut s as usize)?;
            if self.get(frame) & !2 != 0
                || self.get(frame + 8) < BASE
                || self.get(frame + 8) >= STATE
            {
                return Err(Error::other(format!(
                    "unexpected monitor fault at {:#x}",
                    s.cr2
                )));
            }
            if !self.fill(cpu, s.cr2) {
                let recover = if t2 { BASE + FAIL as u64 } else { r.rdi };
                if !(BASE..STATE).contains(&recover) {
                    return Err(Error::other("invalid recovery address"));
                }
                self.put(frame + 8, recover);
            }
        }
    }
}

#[test]
fn hardware_fault_and_retry() {
    if OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .is_err()
    {
        return;
    }
    let ram = Arc::new(Ram::new(RAM_BASE, M).unwrap());
    let cpu = Cpu::new(ram.clone(), 0, 0);
    let mut v = create(ram, 1).unwrap().pop().unwrap();
    // mov eax,[0x40000000]; add eax,42; mov [0x40000000+WRITE],eax; ret
    v.bytes(
        START,
        &[
            0xa1, 0, 0, 0, 0x40, 0, 0, 0, 0, 0x83, 0xc0, 42, 0xa3, 0, 0, 0, 0x40, 0, 0x40, 0, 0,
            0xc3,
        ],
    );
    assert_eq!(v.execute(&cpu, START, false).unwrap().rax, 42);
    assert_eq!(cpu.ram.read_u64(RAM_BASE), Some(42));
    assert_eq!(v.fills, 2);
}
