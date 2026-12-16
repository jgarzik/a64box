//! Private x86 long-mode execution environment. Only trusted generated code
//! runs here. The ARM address windows never include the monitor or its stack.
mod regions;
use super::{Cpu, mmu::Access};
use crate::{
    board::{Board, RAM_BASE},
    ram::Ram,
};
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
const CALL: u64 = 18;
const PF: usize = 128;
const PROBE: usize = 160;
pub(super) const PROBE_ADDR: u64 = BASE + PROBE as u64;
const FAIL: usize = 176;
const START: usize = 256;
pub(super) const WRITE: u64 = 1 << 46;

// linux/kvm.h and asm/kvm.h, x86-64 API v12. No pointer-bearing structs.
const KVM_SET_USER_MEMORY_REGION: u64 = 0x4020ae46;
const KVM_GET_API_VERSION: u64 = 0xae00;
const KVM_GET_VCPU_MMAP_SIZE: u64 = 0xae04;
const KVM_GET_SUPPORTED_CPUID: u64 = 0xc008ae05;
const KVM_CREATE_VM: u64 = 0xae01;
const KVM_CREATE_VCPU: u64 = 0xae41;
const KVM_SET_CPUID2: u64 = 0x4008ae90;
const KVM_GET_SREGS: u64 = 0x8138ae83;
const KVM_SET_SREGS: u64 = 0x4138ae84;
const KVM_SET_REGS: u64 = 0x4090ae82;
const KVM_RUN: u64 = 0xae80;
const KVM_GET_REGS: u64 = 0x8090ae81;
const KVM_CHECK_EXTENSION: u64 = 0xae03;

const KVM_CAP_SYNC_REGS: usize = 74;
const KVM_SYNC_X86_REGS: u64 = 1;
const KVM_EXIT_HLT: u32 = 5;

const PF_VECTOR: usize = 14;
const PF_ERR_WRITE: u64 = 1 << 1;

const PTE_PRESENT: u64 = 1 << 0;
const PTE_RW: u64 = 1 << 1;
const PTE_PS: u64 = 1 << 7;

// kvm_run has a fixed header and a 256-byte exit union before the sync area.
#[repr(C)]
struct Run {
    request: u64,
    reason: u32,
    flags: u32,
    cr8: u64,
    apic_base: u64,
    exit: [u8; 256],
    valid: u64,
    dirty: u64,
    regs: Regs,
}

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
#[derive(Default, Clone, Copy)]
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
    assert!(std::mem::offset_of!(Run, regs) == 304 && size_of::<Run>() <= PAGE);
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
    ioctl(vm, KVM_SET_USER_MEMORY_REGION, region.as_ptr() as usize)?;
    Ok(())
}

struct Vm {
    fd: File,
    ram: Arc<Ram>,
    memory: Vec<memmap2::MmapRaw>,
}
pub(crate) struct Vcpu {
    run: memmap2::MmapRaw,
    sync: bool,
    reload: bool,
    fd: File,
    vm: Arc<Vm>,
    id: usize,
    next: usize,
    fills: u64,
    entries: u64,
    window: u64,
    regions: regions::Regions,
}
pub(crate) fn create(ram: Arc<Ram>, n: usize) -> Result<Vec<Vcpu>> {
    let sys = OpenOptions::new().read(true).write(true).open("/dev/kvm")?;
    if ioctl(&sys, KVM_GET_API_VERSION, 0)? != 12 {
        return Err(Error::other("expected KVM API 12"));
    }
    let sync = ioctl(&sys, KVM_CHECK_EXTENSION, KVM_CAP_SYNC_REGS)? as u64 & KVM_SYNC_X86_REGS != 0;
    let run_size = ioctl(&sys, KVM_GET_VCPU_MMAP_SIZE, 0)? as usize;
    if run_size < PAGE {
        return Err(Error::other("short kvm_run"));
    }
    let mut cpuid = [0u64; 1 + 256 * 5];
    cpuid[0] = 256;
    ioctl(&sys, KVM_GET_SUPPORTED_CPUID, cpuid.as_mut_ptr() as usize)?;
    let mut vm = Vm {
        fd: device(&sys, KVM_CREATE_VM, 0)?,
        ram,
        memory: Vec::with_capacity(n),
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
            let fd = device(&vm.fd, KVM_CREATE_VCPU, id)?;
            ioctl(&fd, KVM_SET_CPUID2, cpuid.as_ptr() as usize)?;
            let run = MmapOptions::new().len(run_size).map_raw(&fd)?;
            let mut v = Vcpu {
                run,
                sync,
                reload: true,
                fd,
                vm: vm.clone(),
                id,
                next: 0,
                fills: 0,
                entries: 0,
                window: 0,
                regions: Default::default(),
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
    fn run_page(&mut self) -> &mut Run {
        // SAFETY: page-aligned vCPU mapping with checked length. Only this
        // thread enters KVM_RUN and no borrow is held across that ioctl.
        unsafe { &mut *self.run.as_mut_ptr().cast::<Run>() }
    }
    fn reset(&mut self) {
        self.reload = true;
        let pa = (self.id * SLOT) as u64;
        self.mem()[ROOT..ROOT + 3 * PAGE].fill(0);
        self.put(
            ROOT + 256 * 8,
            (pa + (ROOT + PAGE) as u64) | PTE_PRESENT | PTE_RW,
        );
        self.put(
            ROOT + PAGE,
            (pa + (ROOT + 2 * PAGE) as u64) | PTE_PRESENT | PTE_RW,
        );
        self.put(ROOT + 2 * PAGE, pa | PTE_PS | PTE_PRESENT); // RX
        self.put(
            ROOT + 2 * PAGE + 8,
            (pa + 2 * M as u64) | NX | PTE_PS | PTE_RW | PTE_PRESENT,
        ); // RW, NX
        self.next = ROOT + 3 * PAGE;
    }
    fn init(&mut self) -> Result<()> {
        self.reset();
        // Reload CR3 after invalidation. Enable SSE/AVX via XSETBV.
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
            3 * M + PAGE + PF_VECTOR * 16,
            0x8e00_0008_0000 | (handler & 0xffff),
        );
        self.put(3 * M + PAGE + PF_VECTOR * 16 + 8, handler >> 32);
        let mut s = Special::default();
        ioctl(&self.fd, KVM_GET_SREGS, &raw mut s as usize)?;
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
        ioctl(&self.fd, KVM_SET_SREGS, &raw const s as usize)?;
        Ok(())
    }
    fn fill(&mut self, cpu: &mut Cpu, board: &Board, addr: u64) -> bool {
        if addr >= 2 * WRITE || self.next + 3 * PAGE > SLOT {
            return false;
        }
        let write = addr >= WRITE;
        let va = self.window | (addr & (WRITE - 1));
        let ram = &self.vm.ram;
        let access = if write { Access::Write } else { Access::Read };
        let Ok(mut mapping) = cpu
            .regime
            .walk_mapping(|p| ram.read_u64(p), va, access, cpu.el == 0)
        else {
            return false;
        };
        if (va >> 55 & 1) == 0 && !mapping.non_global && !cpu.tlb.low_has_global() {
            board.set_low_has_global(cpu.vcpu_index(), true);
            cpu.tlb.mark_low_has_global();
            let Ok(rewalk) = cpu
                .regime
                .walk_mapping(|p| ram.read_u64(p), va, access, cpu.el == 0)
            else {
                return false;
            };
            mapping = rewalk;
        }
        let pa = mapping.pa;
        // The VM maps RAM but not ROM.
        let Some(page) = ram.page_ptr(pa) else {
            return false;
        };
        let pfn = ram.pfn_of_host_ptr(page);
        if write && ram.is_code_page(pfn) {
            return false;
        }
        let base = self.id * SLOT;
        let mut table = ROOT;
        for shift in [39, 30, 21] {
            let off = table + ((addr >> shift) as usize & 511) * 8;
            let entry = self.get(off);
            // Read-only block mappings need no per-PFN code-page guards.
            // A write always uses the separate 4 KiB permission window.
            if shift == 21 && entry == 0 && !write && mapping.shift >= 21 {
                let block = pa & !0x1f_ffff;
                if self.vm.ram.host_range(block, 2 * M).is_some() {
                    self.put(off, block | NX | PTE_PS | PTE_PRESENT);
                    self.fills += 1;
                    return true;
                }
            }
            if entry == 0 {
                table = self.next;
                self.next += PAGE;
                self.mem()[table..table + PAGE].fill(0);
                self.put(off, (base + table) as u64 | PTE_RW | PTE_PRESENT);
            } else {
                table = (entry as usize & !4095) - base
            }
        }
        let perms = if write {
            PTE_RW | PTE_PRESENT
        } else {
            PTE_PRESENT
        };
        self.put(
            table + ((addr >> 12) as usize & 511) * 8,
            (pa & !4095) | NX | perms,
        );
        self.fills += 1;
        true
    }
    fn execute(
        &mut self,
        cpu: &mut Cpu,
        board: &Board,
        code: std::ops::Range<usize>,
        t2: bool,
    ) -> Result<Regs> {
        let region = BASE + code.start as u64..BASE + code.end as u64;
        let mut r = Regs {
            rip: if self.reload { BASE } else { BASE + CALL },
            rflags: 2,
            rsp: BASE + ROOT as u64,
            r11: region.start,
            r12: STATE,
            r13: self.window,
            rsi: self.window,
            rdi: STATE,
            rbp: cpu.sp,
            r14: cpu.pc,
            rbx: cpu.countdown as u64,
            ..Default::default()
        };
        let initial_fills = self.fills;
        self.reload = false;
        if self.sync {
            let run = self.run_page();
            run.valid = KVM_SYNC_X86_REGS;
            run.dirty = KVM_SYNC_X86_REGS;
            run.regs = r;
        } else {
            ioctl(&self.fd, KVM_SET_REGS, &raw const r as usize)?;
        }
        loop {
            self.entries += 1;
            match ioctl(&self.fd, KVM_RUN, 0) {
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                other => other?,
            };
            let reason = self.run_page().reason;
            if self.sync {
                r = self.run_page().regs;
            } else {
                ioctl(&self.fd, KVM_GET_REGS, &raw mut r as usize)?;
            }
            if reason != KVM_EXIT_HLT {
                return Err(Error::other(format!("KVM exit {reason} at {:#x}", r.rip)));
            }
            if r.rip == BASE + CALL + 4 {
                return Ok(r);
            }
            if r.rip != BASE + PF as u64 + 1
                || !(BASE + 3 * M as u64 + 8192..=BASE + ROOT as u64 - 48).contains(&r.rsp)
            {
                return Err(Error::other("unexpected KVM halt"));
            }
            let frame = (r.rsp - BASE) as usize;
            let mut s = Special::default();
            ioctl(&self.fd, KVM_GET_SREGS, &raw mut s as usize)?;
            // Only T2's fixed byte probe has a return address for FAIL.
            // T1 faults directly on the access in the selected alias.
            let rip = self.get(frame + 8);
            let error = self.get(frame);
            let expected = if t2 {
                rip == PROBE_ADDR && error == 0
            } else {
                region.contains(&rip) && error == if s.cr2 >= WRITE { PF_ERR_WRITE } else { 0 }
            };
            if !expected || s.cr2 >= 2 * WRITE {
                return Err(Error::other(format!(
                    "unexpected monitor fault at {:#x}",
                    s.cr2
                )));
            }
            if self.fills - initial_fills > 16 || !self.fill(cpu, board, s.cr2) {
                let recover = if t2 { BASE + FAIL as u64 } else { r.r15 };
                if !t2 && !region.contains(&recover) {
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
    let board = Board::new(ram.clone(), 2, None);
    let mut cpu = Cpu::new(ram.clone(), 0, 0);
    let _ = board.register_vcpu(0);
    board.set_active_asid(0, 9);
    let mut v = create(ram, 1).unwrap().pop().unwrap();
    // mov eax,[0x40000000]; add eax,42; mov [0x40000000+WRITE],eax; ret
    let code = [
        0xa1, 0, 0, 0, 0x40, 0, 0, 0, 0, 0x83, 0xc0, 42, 0xa3, 0, 0, 0, 0x40, 0, 0x40, 0, 0, 0xc3,
    ];
    v.bytes(START, &code);
    let region = START..START + code.len();
    assert_eq!(
        v.execute(&mut cpu, &board, region.clone(), false)
            .unwrap()
            .rax,
        42
    );
    assert_eq!(cpu.ram.read_u64(RAM_BASE), Some(42));
    assert_eq!(v.fills, 2);
    // Filling a low-half global (MMU-off) shadow PTE must publish `low_has_global`
    // so an ASID-filtered shootdown from another vCPU cannot skip this vCPU.
    assert!(cpu.tlb.low_has_global());
    let epoch = board.broadcast_tlbi(crate::board::TlbOp::Page {
        va: RAM_BASE,
        asid: Some(7),
    });
    assert!(!board.all_vcpus_acked_for(1, epoch, Some(7)));
    // A fault in T2 code outside the call to PROBE must never return
    // through FAIL, even if the fault address lies in the ARM window.
    v.reset();
    assert!(v.execute(&mut cpu, &board, region, true).is_err());
}
