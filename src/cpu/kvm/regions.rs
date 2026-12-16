//! A per-vCPU code cache for loops that amortize KVM_RUN. A region has no
//! host pointers, calls to Rust, privilege changes or cross-page code edges.
use super::*;
use crate::board::Board;
use crate::cpu::{
    decode::{Address, Binary, Data, Insn},
    jit,
    mmu::Regime,
};
use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    pa: u64,
    flags: u8,
    t2: bool,
    page_epoch: u64,
    ic_epoch: u64,
}

#[derive(Clone, Copy)]
enum WindowBase {
    Register(u8),
    Literal(i64),
}

#[derive(Clone, Copy)]
struct Region {
    entry: usize,
    end: usize,
    base: WindowBase,
    uses_vec: bool,
}

#[derive(Default)]
pub(super) struct Regions {
    code: HashMap<Key, Option<Region>>,
    end: usize,
    context: Option<(Regime, u8, u64)>,
    invalidations: u64,
    fallback: u64,
    retired: [u64; 2],
    t1: Option<Box<jit::T1Compiler>>,
    t2: Option<Box<jit::Compiler>>,
    scratch: Option<Box<[Insn; 1024]>>,
    scratch_dirty: std::ops::Range<usize>,
}

// Whitelist only instructions with self-contained lowering in both tiers.
// Returns `(end_idx, base, uses_vec)` so the caller can truncate a reusable
// decoded-page scratch buffer at the back edge without allocating per compile.
fn loop_body(page: &[Insn; 1024], start: usize, flags: u8) -> Option<(usize, WindowBase, bool)> {
    let mut memory = None;
    let mut uses_vec = false;
    for (i, &op) in page.iter().enumerate().skip(start).take(256) {
        if !jit::t1_is_lifted(op, flags) || !jit::is_lifted(op, flags) {
            return None;
        }
        match op {
            Insn::Load {
                data,
                address: Address::Literal { offset },
                ..
            } => {
                uses_vec |= data == Data::Vector;
                memory.get_or_insert(WindowBase::Literal(
                    4 * (i - start) as i64 + i64::from(offset),
                ));
            }
            Insn::Load {
                data,
                rn,
                unprivileged: false,
                ..
            }
            | Insn::LoadPair { data, rn, .. } => {
                uses_vec |= data == Data::Vector;
                memory.get_or_insert(WindowBase::Register(rn));
            }
            Insn::Store {
                vector,
                rn,
                unprivileged: false,
                ..
            }
            | Insn::StorePair { vector, rn, .. } => {
                uses_vec |= vector;
                memory.get_or_insert(WindowBase::Register(rn));
            }
            Insn::BranchCond { offset, .. }
            | Insn::CompareBranch { offset, .. }
            | Insn::TestBranch { offset, .. }
            | Insn::Branch {
                link: false,
                offset,
            } => {
                if offset != -4 * ((i - start) as i32) {
                    return None;
                }
                return Some((i, memory?, uses_vec));
            }
            Insn::AddSubImm { .. }
            | Insn::AddSubShift { .. }
            | Insn::AddSubExtend { .. }
            | Insn::AddSubCarry { .. }
            | Insn::LogicImm { .. }
            | Insn::LogicReg { .. }
            | Insn::MoveWide { .. }
            | Insn::Bitfield { .. }
            | Insn::Extract { .. }
            | Insn::Adr { .. }
            | Insn::CondSelect { .. }
            | Insn::CondCompare { .. }
            | Insn::Multiply { .. }
            | Insn::Unary { .. }
            | Insn::Binary {
                op: Binary::Shift(_),
                ..
            }
            | Insn::Prefetch => (),
            _ => return None,
        }
    }
    None
}
impl Vcpu {
    fn compile(&mut self, page: &[Insn; 1024], key: Key) -> Option<Region> {
        let start = (key.pa as usize & 4095) / 4;
        let (end_idx, base, uses_vec) = loop_body(page, start, key.flags)?;
        let regions = &mut self.regions;
        let scratch = regions
            .scratch
            .get_or_insert_with(|| Box::new([Insn::Undefined; 1024]));
        scratch[regions.scratch_dirty.clone()].fill(Insn::Undefined);
        scratch[start..=end_idx].copy_from_slice(&page[start..=end_idx]);
        regions.scratch_dirty = start..end_idx + 1;
        let bytes: &[u8] = if key.t2 {
            regions
                .t2
                .get_or_insert_with(|| Box::new(jit::Compiler::shadow()))
                .compile_region(scratch, start, key.flags, 0, 0)?
        } else {
            regions
                .t1
                .get_or_insert_with(|| Box::new(jit::T1Compiler::shadow()))
                .compile_block(scratch, start, key.flags, Default::default(), None)?
        };
        if bytes.len() > 2 * M - START {
            return None;
        }
        if regions.end + bytes.len() > 2 * M {
            regions.code.clear();
            regions.end = START;
        }
        let entry = regions.end.max(START);
        // SAFETY: one Vcpu per slot index, mappings live in `self.vm` until all
        // descriptors close, and no references survive `KVM_RUN`.
        let slot_mem =
            unsafe { std::slice::from_raw_parts_mut(self.vm.memory[self.id].as_mut_ptr(), SLOT) };
        slot_mem[entry..entry + bytes.len()].copy_from_slice(bytes);
        let end = entry + bytes.len();
        regions.end = end.next_multiple_of(32);
        Some(Region {
            entry,
            end,
            base,
            uses_vec,
        })
    }
    fn run_region(
        &mut self,
        cpu: &mut Cpu,
        board: &Board,
        region: Region,
        t2: bool,
    ) -> Result<u64> {
        let context = (cpu.regime, cpu.el, cpu.tlb.shadow_epoch);
        if self.regions.context != Some(context) || self.next + 3 * PAGE > SLOT {
            self.reset();
            self.regions.context = Some(context);
            self.regions.invalidations += 1;
        }
        // Copy only architectural integer fields, never Rust object metadata.
        let state = 2 * M;
        self.bytes(state + COUNT, &cpu.countdown.to_le_bytes());
        for (i, x) in cpu.x.iter().enumerate() {
            self.put(state + i * 8, *x)
        }
        self.put(state + 248, cpu.sp);
        self.put(state + 256, cpu.pc);
        self.mem()[state + 264] = cpu.nzcv;
        if region.uses_vec {
            for (i, v) in cpu.v.iter().enumerate() {
                self.bytes(state + 288 + i * 16, &v.to_le_bytes());
            }
        }
        let mut status = self.execute(cpu, board, region.entry..region.end, t2)?.rax;
        for (i, x) in cpu.x.iter_mut().enumerate() {
            *x = self.get(state + i * 8)
        }
        cpu.sp = self.get(state + 248);
        cpu.pc = self.get(state + 256);
        cpu.nzcv = self.mem()[state + 264];
        if region.uses_vec {
            for (i, v) in cpu.v.iter_mut().enumerate() {
                let off = state + 288 + i * 16;
                *v = u128::from_le_bytes(self.mem()[off..off + 16].try_into().unwrap());
            }
        }
        let mut left = i32::from_le_bytes(
            self.mem()[state + COUNT..state + COUNT + 4]
                .try_into()
                .unwrap(),
        );
        if t2 && status == jit::EXIT_FAULT {
            // The usual fault epilogue counts the memory instruction. Here
            // the host must still execute it (possibly raising a real abort).
            left += 1;
            status = jit::EXIT_FALLBACK;
        }
        if status == jit::EXIT_FALLBACK {
            self.regions.fallback += 1
        }
        self.regions.retired[t2 as usize] += (cpu.countdown - left) as u64;
        cpu.countdown = left;
        Ok(status)
    }
    pub(in crate::cpu) fn dispatch(
        &mut self,
        cpu: &mut Cpu,
        board: &Board,
        tier: u8,
        flags: u8,
    ) -> Result<Option<u64>> {
        // The shadow tables would hide accesses to watched pages.
        if !cpu.watchpoints.is_empty() {
            return Ok(None);
        }
        let Some(host) = cpu.tlb.lookup(cpu.pc, Access::Fetch, cpu.el == 0) else {
            return Ok(None);
        };
        let pa = cpu.ram.pa_of_host_ptr(host);
        let pfn = cpu.ram.pfn_of_host_ptr(host);
        if !cpu.ram.is_code_page(pfn) {
            return Ok(None);
        }
        let key = Key {
            pa,
            flags,
            t2: tier == 2,
            page_epoch: cpu.ram.page_epoch(pfn),
            ic_epoch: cpu.ram.ic_all_epoch(),
        };
        let cached = self.regions.code.get(&key).copied();
        let entry = if let Some(entry) = cached {
            entry
        } else {
            if self.regions.code.len() >= 16384 {
                self.regions.code.clear();
                self.regions.end = START;
            }
            // A shared JIT hit can bypass this vCPU's decode cache.
            let (insns, _, epoch, ic) = cpu.decode_page_arc(board, pfn);
            let entry = self.compile(&insns, key);
            if epoch != key.page_epoch
                || ic != key.ic_epoch
                || cpu.ram.page_epoch(pfn) != epoch
                || cpu.ram.ic_all_epoch() != ic
                || !cpu.ram.is_code_page(pfn)
            {
                // Re-dispatch after invalidation during compilation. The
                // host JIT hit that brought us here may also be stale.
                cpu.invalidate_fetch();
                return Ok(Some(jit::EXIT_CONTINUE));
            }
            self.regions.code.insert(key, entry);
            entry
        };
        let Some(entry) = entry else {
            return Ok(None);
        };
        let window = match entry.base {
            WindowBase::Register(31) => cpu.sp,
            WindowBase::Register(rn) => cpu.x[rn as usize],
            WindowBase::Literal(offset) => cpu.pc.wrapping_add_signed(offset),
        } & !(WRITE - 1);
        if self.window != window {
            self.window = window;
            self.regions.context = None;
        }
        let fills = self.fills;
        let before = cpu.countdown;
        let status = self.run_region(cpu, board, entry, key.t2)?;
        // Do not repeatedly pay for short, fault-heavy or device loops.
        if ((cached.is_none() && before - cpu.countdown < 128) || self.fills - fills > 16)
            && cpu.jit.mode == jit::JitMode::Async
        {
            self.regions.code.insert(key, None);
        }
        Ok(Some(status))
    }
    pub(in crate::cpu) fn write_counters(&self, out: &mut String) {
        let r = &self.regions;
        let _ = write!(
            out,
            " kvm_entries={} kvm_fills={} kvm_flush={} kvm_fallback={} kvm_t1={} kvm_t2={} kvm_pt_bytes={}",
            self.entries,
            self.fills,
            r.invalidations,
            r.fallback,
            r.retired[0],
            r.retired[1],
            self.next - ROOT
        );
    }
    pub(in crate::cpu) fn restart(&mut self) {
        self.regions.context = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(words: &[u32], mut test: impl FnMut(&mut Cpu, &mut Vcpu, &Board, u8)) {
        if OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/kvm")
            .is_err()
        {
            return;
        }
        for tier in [1, 2] {
            let (mut cpu, board) = crate::cpu::tests::machine();
            let mut v = create(cpu.ram.clone(), 1).unwrap().pop().unwrap();
            for (i, word) in words.iter().enumerate() {
                cpu.ram
                    .write_bytes(cpu.pc + 4 * i as u64, &word.to_le_bytes())
                    .unwrap();
            }
            cpu.fetch_insn_slow(&board).unwrap();
            cpu.x[0] = RAM_BASE + 4096;
            cpu.x[1] = 100;
            cpu.countdown = 1000;
            test(&mut cpu, &mut v, &board, tier);
        }
    }
    // ldr x2,[x0]; add x2,x2,1; str x2,[x0]; subs x1,x1,1; b.ne loop
    const COUNT_LOOP: &[u32] = &[0xf9400002, 0x91000442, 0xf9000002, 0xf1000421, 0x54ffff81];
    #[test]
    fn shadow_compilation_rejects_host_helpers() {
        let mut page = [Insn::Undefined; 1024];
        for (dst, &word) in page.iter_mut().zip(COUNT_LOOP) {
            *dst = crate::cpu::decode::decode(word);
        }
        assert_eq!(loop_body(&page, 0, 0).map(|(_, _, v)| v), Some(false));
        let mut compiler = jit::Compiler::shadow();
        assert!(compiler.compile_region(&page, 0, 0, 0, 0).is_some());
        page[1] = crate::cpu::decode::decode(0x9ac24c42); // crc32x w2,w2,x2
        assert!(matches!(
            page[1],
            Insn::Binary {
                op: Binary::Crc { .. },
                ..
            }
        ));
        assert!(loop_body(&page, 0, 0).is_none());
        assert!(compiler.compile_region(&page, 0, 0, 0, 0).is_none());
    }

    fn dispatch_with_flags(
        cpu: &mut Cpu,
        v: &mut Vcpu,
        board: &Board,
        tier: u8,
    ) -> Result<Option<u64>> {
        let flags = cpu.jit_flags();
        v.dispatch(cpu, board, tier, flags)
    }

    #[test]
    fn both_tiers_refill_and_retire() {
        check(COUNT_LOOP, |cpu, v, board, tier| {
            assert_eq!(
                dispatch_with_flags(cpu, v, board, tier).unwrap(),
                Some(jit::EXIT_CONTINUE)
            );
            assert_eq!(cpu.pc, RAM_BASE + 20);
            assert_eq!(cpu.countdown, 500);
            assert_eq!(cpu.nzcv, 6);
            assert_eq!(cpu.ram.read_u64(cpu.x[0]), Some(100));
            assert_eq!(v.fills, 2);
            assert_eq!(v.regions.retired[(tier - 1) as usize], 500);
            cpu.pc = RAM_BASE;
            cpu.x[1] = 50;
            cpu.ram.mark_code_page(1);
            cpu.tlb
                .evict_write_host_page(cpu.ram.page_ptr_by_pfn(1).unwrap(), 1);
            assert_eq!(
                dispatch_with_flags(cpu, v, board, tier).unwrap(),
                Some(jit::EXIT_FALLBACK)
            );
            assert_eq!((cpu.pc, cpu.countdown, cpu.x[2]), (RAM_BASE + 8, 498, 101));
            assert_eq!(cpu.ram.read_u64(cpu.x[0]), Some(100));
        });
    }
    #[test]
    fn shared_jit_hit_with_literal_load() {
        // ldr x2, pc+4096; subs x1,x1,1; b.ne loop
        check(
            &[0x58008002, 0xf1000421, 0x54ffffc1],
            |cpu, v, board, tier| {
                cpu.invalidate_fetch();
                cpu.decode_cache.invalidate_pfn(0);
                cpu.x[0] = WRITE;
                cpu.ram
                    .write_bytes(RAM_BASE + 4096, &123u64.to_le_bytes())
                    .unwrap();
                assert_eq!(
                    dispatch_with_flags(cpu, v, board, tier).unwrap(),
                    Some(jit::EXIT_CONTINUE)
                );
                assert_eq!((cpu.x[2], cpu.countdown), (123, 700));
            },
        );
    }

    #[test]
    fn fused_store_fault_preserves_dirty_registers() {
        // Fill the register cache, then fault loading the destination page
        // of two STRs or two STPs with uncached source registers.
        for [first, second] in [[0xf9000002, 0xf9000403], [0xa9000c02, 0xa9010c02]] {
            check(
                &[
                    0xd28006e5, 0xd2800846, 0xd28009a7, 0xd2800b08, first, second, 0xf1000421,
                    0x54ffff21,
                ],
                |cpu, v, board, tier| {
                    cpu.x[0] = 0x0900_0000;
                    assert_eq!(
                        dispatch_with_flags(cpu, v, board, tier).unwrap(),
                        Some(jit::EXIT_FALLBACK)
                    );
                    assert_eq!((cpu.pc, cpu.countdown), (RAM_BASE + 16, 996));
                    assert_eq!(cpu.x[5..9], [55, 66, 77, 88]);
                },
            );
        }
    }
    #[test]
    fn precise_exit_after_store() {
        // str x2,[x0],8; ldr x3,[x4]; subs x1,x1,1; b.ne loop
        for addr in [0x9000000, BASE, STATE, RAM_BASE + 8191, WRITE + RAM_BASE] {
            check(
                &[0xf8008402, 0xf9400083, 0xf1000421, 0x54ffffa1],
                |cpu, v, board, tier| {
                    cpu.x[2] = 123;
                    cpu.x[4] = addr;
                    assert_eq!(
                        dispatch_with_flags(cpu, v, board, tier).unwrap(),
                        Some(jit::EXIT_FALLBACK)
                    );
                    assert_eq!(
                        (cpu.pc, cpu.countdown, cpu.x[0]),
                        (RAM_BASE + 4, 999, RAM_BASE + 4104)
                    );
                    assert_eq!(cpu.ram.read_u64(RAM_BASE + 4096), Some(123));
                },
            )
        }
    }
    #[test]
    fn tagged_block_pan_permission_and_tlbi() {
        check(COUNT_LOOP, |cpu, v, board, tier| {
            let table = RAM_BASE + 0x3000;
            let desc = RAM_BASE | 0x441;
            cpu.ram.write_bytes(table + 8, &desc.to_le_bytes()).unwrap();
            cpu.regime = Regime {
                sctlr: 1,
                tcr: 32 | (1 << 37),
                ttbr: [table, 0],
                pan: false,
            };
            cpu.x[0] |= 0xab << 56;
            v.sync = false; // Exercise the ioctl-only register path too.
            assert!(dispatch_with_flags(cpu, v, board, tier).unwrap().is_some());
            assert_eq!(cpu.ram.read_u64(RAM_BASE + 4096), Some(100));
            cpu.pc = RAM_BASE;
            cpu.regime.pan = true;
            assert_eq!(
                dispatch_with_flags(cpu, v, board, tier).unwrap(),
                Some(jit::EXIT_FALLBACK)
            );
            assert_eq!(cpu.pc, RAM_BASE);
            cpu.regime.pan = false;
            cpu.x[1] = 40;
            assert!(dispatch_with_flags(cpu, v, board, tier).unwrap().is_some());
            assert_eq!(cpu.ram.read_u64(RAM_BASE + 4096), Some(140));
            cpu.pc = RAM_BASE;
            cpu.ram
                .write_bytes(table + 8, &(desc | 128).to_le_bytes())
                .unwrap();
            cpu.tlb.flush_page(RAM_BASE + 4096, None);
            assert_eq!(
                dispatch_with_flags(cpu, v, board, tier).unwrap(),
                Some(jit::EXIT_FALLBACK)
            );
            assert_eq!(cpu.pc, RAM_BASE + 8);
            assert_eq!(cpu.ram.read_u64(RAM_BASE + 4096), Some(140));
        });
    }
    #[test]
    fn vector_copy() {
        check(
            &[0x3dc00000, 0x3d800080, 0xf1000421, 0x54ffffa1],
            |cpu, v, board, tier| {
                cpu.sys.cpacr = 3 << 20;
                cpu.x[4] = RAM_BASE + 8192;
                cpu.ram.write_bytes(cpu.x[0], &[0xab; 16]).unwrap();
                assert!(dispatch_with_flags(cpu, v, board, tier).unwrap().is_some());
                assert_eq!(cpu.v[0], u128::from_le_bytes([0xab; 16]));
                assert_eq!(cpu.ram.read_u64(cpu.x[4] + 8), Some(0xabababababababab));
            },
        );
    }
}
