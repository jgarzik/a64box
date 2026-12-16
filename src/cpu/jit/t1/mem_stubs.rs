//! T1 inline memory/atomic emitters and out-of-line cold-stub lowering.

use super::{
    CACHE_REGS, COUNTDOWN_REG, CPU_REG, FlagsKind, RegCache, SHADOW_BASE_REG, SP_REG,
    STACK_SCRATCH, T1Env, USER_TLB_REG, gpr_off,
};
use crate::cpu::decode::{Address, AtomicOp, Data, Index};
use crate::cpu::jit::common::{
    InsnPos, MemRun, MemRunOp, OFF_EXCL_ACTIVE_PTR, OFF_LSE_SLOT, OFF_TLB_MASKS, OFF_TLB_TABLES,
    OFF_V0, atomic_op_code, fence_absorbed_ahead,
};
use crate::cpu::jit::x64_asm::{Cc, Label, Reg};
use crate::cpu::jit::{EXIT_CONTINUE, EXIT_FALLBACK, EXIT_FAULT, EXIT_SP_ALIGN, STATUS_SMC};
use crate::cpu::mmu::Access;

#[derive(Clone, Copy)]
pub(super) enum WritebackKind {
    None,
    Pre(u8),
    Post(u8, i32),
}

pub(super) enum ColdStub {
    Exit {
        lbl: Label,
        idx: usize,
        extra_retired: i64,
        code: u64,
        cache: RegCache,
    },
    SyncEpochsMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        cache: RegCache,
    },
    LdarMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        size: u8,
        cache: RegCache,
    },
    StlrMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        size: u8,
        cache: RegCache,
    },
    LseCasMiss {
        clear_lbl: Label,
        miss_lbl: Label,
        merge: Label,
        pos: InsnPos,
        size: u8,
        rs: u8,
        rt: u8,
        cache: RegCache,
    },
    LseRmwMiss {
        clear_lbl: Label,
        miss_lbl: Label,
        merge: Label,
        pos: InsnPos,
        packed: u32,
        rs: u8,
        rt: u8,
        cache: RegCache,
    },
    Promote {
        lbl: Label,
        ret_lbl: Label,
    },
    CacheMaintMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        cache: RegCache,
    },
    CacheMaintNonOk {
        lbl: Label,
        pos: InsnPos,
        cache: RegCache,
    },
    LoadMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        size: u8,
        data: Data,
        user: bool,
        cache: RegCache,
    },
    StoreMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        bytes: u32,
        user: bool,
        wb: WritebackKind,
        cache: RegCache,
    },
    LoadPairMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        size: u8,
        signed: bool,
        user: bool,
        cache: RegCache,
    },
    StorePairMiss {
        lbl: Label,
        merge: Label,
        pos: InsnPos,
        size: u8,
        user: bool,
        wb: WritebackKind,
        cache: RegCache,
    },
    DirectExit {
        lbl: Label,
        target_idx: usize,
        block_insns: i64,
    },
    SelfLoopExit {
        lbl: Label,
        next_pc_idx: usize,
        block_insns: i64,
        cache: RegCache,
        pack_flags: Option<FlagsKind>,
        intra_lbl: Option<Label>,
        direct_lbl: Option<Label>,
    },
    RsbPatch {
        lbl: Label,
        merge: Label,
        slot_lbl: Label,
    },
    MemRunMiss(MemRunMissSpec),
}

/// Parameters for `ColdStub::MemRunMiss` lowering.
pub(super) struct MemRunMissSpec {
    pub(super) lbl: Label,
    pub(super) merge: Label,
    pub(super) pos: InsnPos,
    pub(super) user: bool,
    pub(super) run_idx: u16,
    pub(super) cache_before: RegCache,
    pub(super) cache_after: RegCache,
}

/// Parameters for shared `LseCasMiss` / `LseRmwMiss` cold-stub lowering.
struct LseMissSpec {
    clear_lbl: Label,
    miss_lbl: Label,
    merge: Label,
    pos: InsnPos,
    tramp: usize,
    rcx_arg: u32,
    rs: u8,
    rt_for_rsi: Option<u8>,
    smc_dst: u8,
    cache: RegCache,
}

impl T1Env<'_> {
    /// Emits alignment check, inline write-TLB probe (`host` -> `Reg::Rsi`),
    /// and asymmetric Dekker LSE entry (`lse_slot` -> `Reg::Rdi`), returning
    /// `(miss_lbl, clear_miss_lbl)` with `Reg::Rdx = va` intact for cold-stub
    /// slow-path completion.
    pub(super) fn emit_lse_enter(&mut self, rn: u8, size: u8, pos: InsnPos) -> (Label, Label) {
        self.emit_base(rn, Reg::Rdx, pos);
        let bytes = 1i64 << size;
        if size >= 1 {
            let unalign_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
            self.a.test_ri(false, Reg::Rdx, (bytes - 1) as i32);
            self.a.jcc(Cc::Ne, unalign_lbl);
        }
        let miss_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, 1, Access::Write, self.user(), miss_lbl);
        self.a.mov_rm(true, Reg::Rdi, CPU_REG, OFF_LSE_SLOT);
        let skip_enter = self.a.label();
        self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.a.jcc(Cc::E, skip_enter);
        self.a.mov_ri64(Reg::Rax, u64::MAX);
        self.a.xchg_mr_size(3, Reg::Rdi, 0, Reg::Rax);
        self.a.bind(skip_enter);
        let clear_miss = self.a.label();
        self.a.mov_rm(true, Reg::Rax, CPU_REG, OFF_EXCL_ACTIVE_PTR);
        self.a.mov_rm(true, Reg::Rax, Reg::Rax, 0);
        self.a.test_rr(true, Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, clear_miss);
        (miss_lbl, clear_miss)
    }

    /// Clears `lse_slot` (in `Reg::Rdi`) on exit from an inline LSE fast path.
    pub(super) fn emit_lse_exit(&mut self) {
        let skip_exit = self.a.label();
        self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.a.jcc(Cc::E, skip_exit);
        self.a.mov_mi64_zero(Reg::Rdi, 0);
        self.a.bind(skip_exit);
    }

    pub(super) fn emit_base(&mut self, rn: u8, dst: Reg, pos: InsnPos) {
        self.read_sp_into(rn, dst, None);
        if rn == 31 && self.sp_align() && !self.sp_aligned_known {
            let stub_lbl = self.push_cold_exit(pos.idx, pos.retired_before + 1, EXIT_SP_ALIGN);
            self.a.test_ri(false, dst, 15);
            self.a.jcc(Cc::Ne, stub_lbl);
            self.sp_aligned_known = true;
        }
    }

    /// Inline single-branch software TLB probe. Clobbers `rcx`, `rdi`.
    pub(super) fn emit_tlb_probe(
        &mut self,
        va_reg: Reg,
        host_dst: Reg,
        bytes: i64,
        access: Access,
        user: bool,
        miss_lbl: Label,
    ) {
        if self.shadow {
            // r13 holds the aligned 64 TiB ARM window base.
            // The full span must fit in one page so only its first access can
            // fault. r15 holds the exact cold continuation for that access.
            use crate::cpu::kvm::WRITE;
            self.a.mov_rr(true, host_dst, va_reg);
            self.a.sub_rr(true, host_dst, SHADOW_BASE_REG);
            self.a.mov_rr(true, Reg::Rcx, host_dst);
            self.a.shr_ri(true, Reg::Rcx, 46);
            self.a.jcc(Cc::Ne, miss_lbl);
            if bytes > 1 {
                self.a.mov_rr(false, Reg::Rcx, host_dst);
                self.a.and_ri(false, Reg::Rcx, 4095);
                self.a.cmp_ri(false, Reg::Rcx, 4096 - bytes as i32);
                self.a.jcc(Cc::A, miss_lbl);
            }
            if access == Access::Write {
                self.a.mov_ri64(Reg::Rcx, WRITE);
                self.a.add_rr(true, host_dst, Reg::Rcx);
            }
            self.a.lea_rip(Reg::R15, miss_lbl);
            return;
        }
        self.a.mov_rr(true, Reg::Rcx, va_reg);
        self.a.shr_ri(true, Reg::Rcx, 8);
        if user && self.user() {
            let kind = (access as i32) + 3;
            self.a
                .mov_rm(true, Reg::Rdi, CPU_REG, OFF_TLB_TABLES + kind * 8);
            self.a.and_rr(true, Reg::Rcx, USER_TLB_REG);
        } else if user {
            let kind = (access as i32) + 3;
            self.a
                .mov_rm(true, Reg::Rdi, CPU_REG, OFF_TLB_TABLES + kind * 8);
            self.a.and_rm(true, Reg::Rcx, CPU_REG, OFF_TLB_MASKS);
        } else {
            let kind = access as i32;
            self.a.mov_rr(true, Reg::Rdi, va_reg);
            self.a.shr_ri(true, Reg::Rdi, 55);
            self.a.and_ri(false, Reg::Rdi, 1);
            self.a
                .and_rm_sib(true, Reg::Rcx, CPU_REG, Reg::Rdi, 8, OFF_TLB_MASKS);
            self.a.shl_ri(false, Reg::Rdi, 3);
            self.a.mov_rm_sib(
                true,
                Reg::Rdi,
                CPU_REG,
                Reg::Rdi,
                8,
                OFF_TLB_TABLES + kind * 8,
            );
        }
        self.a.add_rr(true, Reg::Rdi, Reg::Rcx);

        if bytes > 1 {
            self.a.lea(Reg::Rcx, va_reg, (bytes - 1) as i32);
        } else {
            self.a.mov_rr(true, Reg::Rcx, va_reg);
        }
        self.a.and_ri(true, Reg::Rcx, !4095);
        self.a.cmp_rm(true, Reg::Rcx, Reg::Rdi, 0);
        self.a.jcc(Cc::Ne, miss_lbl);

        self.a.mov_rm(true, host_dst, Reg::Rdi, 8);
        self.a.add_rr(true, host_dst, va_reg);
    }

    pub(super) fn emit_address(&mut self, rn: u8, address: Address, pos: InsnPos) -> WritebackKind {
        match address {
            Address::Immediate { offset, index } => {
                if matches!(index, Index::Offset)
                    && (rn < 31 || !self.sp_align() || self.sp_aligned_known)
                {
                    let (_, base_reg) = self.read_sp_reg(rn, Reg::Rdx, 0);
                    if offset != 0 {
                        self.a.lea(Reg::Rdx, base_reg, offset);
                    } else if base_reg != Reg::Rdx {
                        self.a.mov_rr(true, Reg::Rdx, base_reg);
                    }
                    return WritebackKind::None;
                }
                self.emit_base(rn, Reg::Rdx, pos);
                match index {
                    Index::Offset => {
                        if offset != 0 {
                            self.a.add_ri(true, Reg::Rdx, offset);
                        }
                        WritebackKind::None
                    }
                    Index::Pre => {
                        if offset != 0 {
                            self.a.add_ri(true, Reg::Rdx, offset);
                        }
                        WritebackKind::Pre(rn)
                    }
                    Index::Post => WritebackKind::Post(rn, offset),
                }
            }
            Address::Register { rm, option, shift } => {
                if option == 3
                    && shift <= 3
                    && (rn < 31 || !self.sp_align() || self.sp_aligned_known)
                {
                    let (b_rn, r_rn) = self.read_sp_reg(rn, Reg::Rdx, 0);
                    if rm == 31 {
                        if r_rn != Reg::Rdx {
                            self.a.mov_rr(true, Reg::Rdx, r_rn);
                        }
                    } else {
                        let (_, r_rm) = self.read_zr_reg(rm, Reg::Rcx, b_rn);
                        self.a.lea_sib(Reg::Rdx, r_rn, r_rm, 1u8 << shift, 0);
                    }
                    return WritebackKind::None;
                }
                self.emit_base(rn, Reg::Rdx, pos);
                self.read_zr_into(rm, Reg::Rcx, None);
                self.emit_extend_reg(Reg::Rcx, option, shift);
                self.a.add_rr(true, Reg::Rdx, Reg::Rcx);
                WritebackKind::None
            }
            Address::Literal { offset } => {
                self.emit_pc_offset(Reg::Rdx, pos.idx, offset);
                WritebackKind::None
            }
        }
    }

    pub(super) fn apply_writeback(&mut self, wb: WritebackKind, va_reg: Reg) {
        match wb {
            WritebackKind::None => {}
            WritebackKind::Pre(rn) => self.write_sp(rn, va_reg),
            WritebackKind::Post(rn, offset) => {
                if offset != 0 {
                    self.a.lea(Reg::Rsi, va_reg, offset);
                    self.write_sp(rn, Reg::Rsi);
                } else {
                    self.write_sp(rn, va_reg);
                }
            }
        }
    }

    /// Emits a zero- or sign-extending load from `[base + disp]` into `dst`.
    fn emit_load_extend_rm(&mut self, dst: Reg, base: Reg, disp: i32, size: u8, data: Data) {
        match (data, size) {
            (Data::Zero, 0) => self.a.movzx_rm8(dst, base, disp),
            (Data::Zero, 1) => self.a.movzx_rm16(dst, base, disp),
            (Data::Zero, 2) => self.a.mov_rm(false, dst, base, disp),
            (Data::Zero, _) => self.a.mov_rm(true, dst, base, disp),
            (Data::Sign64, 0) => self.a.movsx_rm8(true, dst, base, disp),
            (Data::Sign64, 1) => self.a.movsx_rm16(true, dst, base, disp),
            (Data::Sign64, 2) => self.a.movsxd_rm32(dst, base, disp),
            (Data::Sign64, _) => self.a.mov_rm(true, dst, base, disp),
            (Data::Sign32, 0) => self.a.movsx_rm8(false, dst, base, disp),
            (Data::Sign32, 1) => self.a.movsx_rm16(false, dst, base, disp),
            (Data::Sign32, _) => self.a.mov_rm(false, dst, base, disp),
            (Data::Vector, _) => unreachable!(),
        }
    }

    /// Extends a loaded value in `src` according to `(data, size)` into `dst`.
    fn emit_extend_reg_loaded(&mut self, dst: Reg, src: Reg, size: u8, data: Data) {
        match (data, size) {
            (Data::Sign64, 0) => self.a.movsx_rr8(true, dst, src),
            (Data::Sign64, 1) => self.a.movsx_rr16(true, dst, src),
            (Data::Sign64, 2) => self.a.movsxd_rr32(dst, src),
            (Data::Sign32, 0) => self.a.movsx_rr8(false, dst, src),
            (Data::Sign32, 1) => self.a.movsx_rr16(false, dst, src),
            (Data::Sign32, _) => self.a.mov_rr(false, dst, src),
            _ if dst != src => self.a.mov_rr(true, dst, src),
            _ => {}
        }
    }

    /// Stores `1 << size` low bytes of `val` into `[base + disp]`.
    fn emit_store_mr_size(&mut self, base: Reg, disp: i32, size: u8, val: Reg) {
        match size {
            0 => self.a.mov_mr8(base, disp, val),
            1 => self.a.mov_mr16(base, disp, val),
            2 => self.a.mov_mr(false, base, disp, val),
            _ => self.a.mov_mr(true, base, disp, val),
        }
    }

    /// Zero-extends the low `1 << size` bytes of `reg` in-place.
    fn emit_zero_extend_size(&mut self, reg: Reg, size: u8) {
        match size {
            0 => self.a.movzx_rr8(reg, reg),
            1 => self.a.movzx_rr16(reg, reg),
            2 => self.a.mov_rr(false, reg, reg),
            _ => {}
        }
    }

    /// Emits a fused memory run (`2..=MAX_MEM_RUN` same-base scalar/pair loads
    /// or stores) under one inline software TLB probe. On miss/cross-page/MMIO/SMC,
    /// `ColdStub::MemRunMiss` replays items sequentially with exact fault/writeback
    /// semantics and syncs `RegCache` before merging.
    pub(super) fn emit_mem_run(&mut self, run: MemRun, pos: InsnPos) {
        let user = self.user();
        let access = if run.is_write {
            Access::Write
        } else {
            Access::Read
        };
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        let pre_off = run.pre_off.unwrap_or(0);
        let post_off = run.post_off.unwrap_or(0);

        // Compute `rdx = va_base = old_base + pre_off` (checking SP alignment once).
        if run.rn == 31 && (!self.sp_align() || self.sp_aligned_known) {
            if pre_off != 0 {
                self.a.lea(Reg::Rdx, SP_REG, pre_off as i32);
            } else {
                self.a.mov_rr(true, Reg::Rdx, SP_REG);
            }
        } else {
            self.emit_base(run.rn, Reg::Rdx, pos);
            if pre_off != 0 {
                self.a.add_ri(true, Reg::Rdx, pre_off as i32);
            }
        }
        // In KVM the first store itself can fault after the span checks.
        // Allocate its sources now so neither read can evict a dirty slot
        // between the recovery snapshot and the faulting instruction.
        if self.shadow && run.is_write {
            let sources = match run.items[0].op {
                MemRunOp::Store { rt, .. } => [rt, 31],
                MemRunOp::StorePair { rt, rt2, .. } => [rt, rt2],
                _ => unreachable!(),
            };
            let (live, next_rel) = self.cur_live_and_next();
            for r in sources {
                if r != 31 {
                    self.cache
                        .get(self.a, r, 0, live, &self.blk_rw[..self.blk_len], next_rel);
                }
            }
        }
        // Snapshot `RegCache` AFTER `emit_base` (which may load `run.rn` and evict
        // an older slot) so `MemRunMiss` flushes the exact live registers at `miss_lbl`.
        let cache_before = self.cache;
        // Compute `rax = va_min = va_base + min_off`, probe TLB into `rsi = host_min`.
        if run.min_off != 0 {
            self.a.lea(Reg::Rax, Reg::Rdx, run.min_off as i32);
        } else {
            self.a.mov_rr(true, Reg::Rax, Reg::Rdx);
        }
        self.emit_tlb_probe(Reg::Rax, Reg::Rsi, run.span, access, user, miss_lbl);

        // Fast path: all `run.len` accesses hit one verified host RAM page.
        for (item_i, item) in run.items[..run.len].iter().enumerate() {
            self.cur_idx = pos.idx + item_i;
            let d = (item.off - run.min_off) as i32;
            self.emit_mem_run_fast_item(item.op, d);
        }
        // Apply base writeback on fast path after all memory accesses succeeded.
        if pre_off != 0 || post_off != 0 {
            let keep_sp = self.sp_aligned_known && run.rn == 31 && ((pre_off + post_off) & 15 == 0);
            if post_off != 0 {
                self.a.add_ri(true, Reg::Rdx, post_off as i32);
            }
            self.write_sp(run.rn, Reg::Rdx);
            if keep_sp {
                self.sp_aligned_known = true;
            }
        }

        let cache_after = self.cache;
        let run_idx = self.mem_runs.len() as u16;
        self.mem_runs.push(run);
        self.stubs.push(ColdStub::MemRunMiss(MemRunMissSpec {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            user,
            run_idx,
            cache_before,
            cache_after,
        }));
        self.a.bind(merge_lbl);
    }

    fn emit_mem_run_fast_item(&mut self, op: MemRunOp, d: i32) {
        match op {
            MemRunOp::Load { size, data, rt } => {
                let (s_rd, r_rd) = if !self.shadow && rt < 31 {
                    self.alloc_dst_zr(rt, Reg::Rax, 0)
                } else {
                    (None, Reg::Rax)
                };
                self.emit_load_extend_rm(r_rd, Reg::Rsi, d, size, data);
                if !self.shadow && rt < 31 {
                    self.commit_dst_zr(rt, s_rd, r_rd);
                } else {
                    self.write_zr(rt, Reg::Rax);
                }
            }
            MemRunOp::LoadPair {
                size,
                data,
                rt,
                rt2,
            } => {
                let signed = data == Data::Sign64;
                if !self.shadow && rt < 31 && rt2 < 31 && rt != rt2 {
                    let (s1, r1) = self.alloc_dst_zr(rt, Reg::Rax, 0);
                    let b1 = s1.map_or(0, |s| 1u8 << s);
                    let (s2, r2) = self.alloc_dst_zr(rt2, Reg::Rcx, b1);
                    self.emit_pair_loads_rm(r1, r2, Reg::Rsi, d, size, signed);
                    self.commit_dst_zr(rt, s1, r1);
                    self.commit_dst_zr(rt2, s2, r2);
                } else {
                    self.emit_pair_loads_rm(Reg::Rax, Reg::Rcx, Reg::Rsi, d, size, signed);
                    self.write_zr(rt, Reg::Rax);
                    self.write_zr(rt2, Reg::Rcx);
                }
            }
            MemRunOp::Store { size, rt, .. } => {
                let r_rt = if !self.shadow && rt < 31 {
                    self.read_zr_reg(rt, Reg::Rax, 0).1
                } else {
                    self.read_zr_into(rt, Reg::Rax, None);
                    Reg::Rax
                };
                self.emit_store_mr_size(Reg::Rsi, d, size, r_rt);
            }
            MemRunOp::StorePair { size, rt, rt2, .. } => {
                let (r1, r2) = if !self.shadow {
                    let (b1, r1) = if rt < 31 {
                        self.read_zr_reg(rt, Reg::Rax, 0)
                    } else {
                        self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                        (0, Reg::Rax)
                    };
                    let r2 = if rt2 < 31 {
                        self.read_zr_reg(rt2, Reg::Rcx, b1).1
                    } else {
                        self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
                        Reg::Rcx
                    };
                    (r1, r2)
                } else {
                    self.read_zr_into(rt, Reg::Rax, None);
                    self.read_zr_into(rt2, Reg::Rcx, None);
                    (Reg::Rax, Reg::Rcx)
                };
                if size == 3 {
                    self.a.mov_mr(true, Reg::Rsi, d, r1);
                    self.a.mov_mr(true, Reg::Rsi, d + 8, r2);
                } else {
                    self.a.mov_mr(false, Reg::Rsi, d, r1);
                    self.a.mov_mr(false, Reg::Rsi, d + 4, r2);
                }
            }
        }
    }

    fn emit_pair_loads_rm(&mut self, r1: Reg, r2: Reg, base: Reg, d: i32, size: u8, signed: bool) {
        if size == 3 {
            self.a.mov_rm(true, r1, base, d);
            self.a.mov_rm(true, r2, base, d + 8);
        } else if signed {
            self.a.movsxd_rm32(r1, base, d);
            self.a.movsxd_rm32(r2, base, d + 4);
        } else {
            self.a.mov_rm(false, r1, base, d);
            self.a.mov_rm(false, r2, base, d + 4);
        }
    }

    pub(super) fn emit_scalar_load(
        &mut self,
        size: u8,
        data: Data,
        rt: u8,
        wb: WritebackKind,
        user: bool,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rax, bytes, Access::Read, user, miss_lbl);
        self.emit_load_extend_rm(Reg::Rax, Reg::Rax, 0, size, data);
        self.stubs.push(ColdStub::LoadMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            size,
            data,
            user,
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.write_zr(rt, Reg::Rax);
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_scalar_store(
        &mut self,
        size: u8,
        wb: WritebackKind,
        user: bool,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, bytes, Access::Write, user, miss_lbl);
        self.emit_store_mr_size(Reg::Rsi, 0, size, Reg::Rax);
        self.stubs.push(ColdStub::StoreMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            bytes: bytes as u32,
            user,
            wb,
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_scalar_load_pair(
        &mut self,
        size: u8,
        signed: bool,
        rt: u8,
        rt2: u8,
        wb: WritebackKind,
        pos: InsnPos,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rsi,
            2 * elem,
            Access::Read,
            self.user(),
            miss_lbl,
        );
        self.emit_pair_loads_rm(Reg::Rax, Reg::Rcx, Reg::Rsi, 0, size, signed);
        self.stubs.push(ColdStub::LoadPairMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            size,
            signed,
            user: self.user(),
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.write_zr(rt, Reg::Rax);
        self.write_zr(rt2, Reg::Rcx);
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_scalar_store_pair(&mut self, size: u8, wb: WritebackKind, pos: InsnPos) {
        let elem = 1i64 << size;
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rdi,
            2 * elem,
            Access::Write,
            self.user(),
            miss_lbl,
        );
        if size == 3 {
            self.a.mov_mr(true, Reg::Rdi, 0, Reg::Rax);
            self.a.mov_mr(true, Reg::Rdi, 8, Reg::Rsi);
        } else {
            self.a.mov_mr(false, Reg::Rdi, 0, Reg::Rax);
            self.a.mov_mr(false, Reg::Rdi, 4, Reg::Rsi);
        }
        self.stubs.push(ColdStub::StorePairMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            size,
            user: self.user(),
            wb,
            cache: self.cache,
        });
        self.a.bind(merge_lbl);
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_vec_load(
        &mut self,
        size: u8,
        rt: u8,
        wb: WritebackKind,
        user: bool,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, bytes, Access::Read, user, miss_lbl);
        let voff = OFF_V0 + ((rt & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 8);
            self.a.mov_mr(true, CPU_REG, voff, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, voff + 8, Reg::Rcx);
        } else {
            self.emit_load_extend_rm(Reg::Rax, Reg::Rsi, 0, size, Data::Zero);
            self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
            self.a.mov_mr(true, CPU_REG, voff, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, voff + 8, Reg::Rcx);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_vec_store(
        &mut self,
        size: u8,
        rt: u8,
        wb: WritebackKind,
        user: bool,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let miss_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, bytes, Access::Write, user, miss_lbl);
        let voff = OFF_V0 + ((rt & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, voff);
            self.a.mov_rm(true, Reg::Rcx, CPU_REG, voff + 8);
            self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax);
            self.a.mov_mr(true, Reg::Rsi, 8, Reg::Rcx);
        } else {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, voff);
            self.emit_store_mr_size(Reg::Rsi, 0, size, Reg::Rax);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_vec_load_pair(
        &mut self,
        size: u8,
        rt: u8,
        rt2: u8,
        wb: WritebackKind,
        pos: InsnPos,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rsi,
            2 * elem,
            Access::Read,
            self.user(),
            miss_lbl,
        );
        let v1 = OFF_V0 + ((rt & 31) as i32) * 16;
        let v2 = OFF_V0 + ((rt2 & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 8);
            self.a.mov_mr(true, CPU_REG, v1, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, v1 + 8, Reg::Rcx);
            self.a.mov_rm(true, Reg::Rax, Reg::Rsi, 16);
            self.a.mov_rm(true, Reg::Rcx, Reg::Rsi, 24);
            self.a.mov_mr(true, CPU_REG, v2, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, v2 + 8, Reg::Rcx);
        } else {
            let wide = size == 3;
            let step = elem as i32;
            self.a.mov_rm(wide, Reg::Rax, Reg::Rsi, 0);
            self.a.mov_rm(wide, Reg::Rcx, Reg::Rsi, step);
            self.a.xor_rr(false, Reg::Rdi, Reg::Rdi);
            self.a.mov_mr(true, CPU_REG, v1, Reg::Rax);
            self.a.mov_mr(true, CPU_REG, v1 + 8, Reg::Rdi);
            self.a.mov_mr(true, CPU_REG, v2, Reg::Rcx);
            self.a.mov_mr(true, CPU_REG, v2 + 8, Reg::Rdi);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_vec_store_pair(
        &mut self,
        size: u8,
        rt: u8,
        rt2: u8,
        wb: WritebackKind,
        pos: InsnPos,
    ) {
        let elem = 1i64 << size;
        let miss_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
        self.emit_tlb_probe(
            Reg::Rdx,
            Reg::Rsi,
            2 * elem,
            Access::Write,
            self.user(),
            miss_lbl,
        );
        let v1 = OFF_V0 + ((rt & 31) as i32) * 16;
        let v2 = OFF_V0 + ((rt2 & 31) as i32) * 16;
        if size == 4 {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, v1);
            self.a.mov_rm(true, Reg::Rcx, CPU_REG, v1 + 8);
            self.a.mov_mr(true, Reg::Rsi, 0, Reg::Rax);
            self.a.mov_mr(true, Reg::Rsi, 8, Reg::Rcx);
            self.a.mov_rm(true, Reg::Rax, CPU_REG, v2);
            self.a.mov_rm(true, Reg::Rcx, CPU_REG, v2 + 8);
            self.a.mov_mr(true, Reg::Rsi, 16, Reg::Rax);
            self.a.mov_mr(true, Reg::Rsi, 24, Reg::Rcx);
        } else {
            let wide = size == 3;
            let step = elem as i32;
            self.a.mov_rm(wide, Reg::Rax, CPU_REG, v1);
            self.a.mov_rm(wide, Reg::Rcx, CPU_REG, v2);
            self.a.mov_mr(wide, Reg::Rsi, 0, Reg::Rax);
            self.a.mov_mr(wide, Reg::Rsi, step, Reg::Rcx);
        }
        self.apply_writeback(wb, Reg::Rdx);
    }

    pub(super) fn emit_ldar(&mut self, size: u8, rt: u8, rn: u8, pos: InsnPos) {
        self.emit_base(rn, Reg::Rdx, pos);
        let bytes = 1i64 << size;
        if size >= 1 {
            let unalign_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
            self.a.test_ri(false, Reg::Rdx, (bytes - 1) as i32);
            self.a.jcc(Cc::Ne, unalign_lbl);
        }
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rax, 1, Access::Read, self.user(), miss_lbl);
        self.emit_load_extend_rm(Reg::Rax, Reg::Rax, 0, size, Data::Zero);
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::LdarMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            size,
            cache: self.cache,
        });
        self.write_zr(rt, Reg::Rax);
    }

    pub(super) fn emit_stlr(&mut self, size: u8, rt: u8, rn: u8, pos: InsnPos) {
        self.emit_base(rn, Reg::Rdx, pos);
        self.load_gpr_no_alloc(rt, Reg::Rax);
        let bytes = 1i64 << size;
        if size >= 1 {
            let unalign_lbl = self.push_cold_exit(pos.idx, pos.retired_before, EXIT_FALLBACK);
            self.a.test_ri(false, Reg::Rdx, (bytes - 1) as i32);
            self.a.jcc(Cc::Ne, unalign_lbl);
        }
        let miss_lbl = self.a.label();
        let merge_lbl = self.a.label();
        self.emit_tlb_probe(Reg::Rdx, Reg::Rsi, 1, Access::Write, self.user(), miss_lbl);
        self.emit_store_mr_size(Reg::Rsi, 0, size, Reg::Rax);
        let absorbed = fence_absorbed_ahead(self.insns, pos.idx + 1, self.blk_start + self.blk_len);
        if !absorbed {
            self.a.lock_add_rsp0();
        }
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::StlrMiss {
            lbl: miss_lbl,
            merge: merge_lbl,
            pos,
            size,
            cache: self.cache,
        });
        self.store_buf_clean = !absorbed;
    }

    pub(super) fn emit_lse_cas(&mut self, size: u8, rs: u8, rt: u8, rn: u8, pos: InsnPos) {
        let (miss_lbl, clear_lbl) = self.emit_lse_enter(rn, size, pos);
        let merge_lbl = self.a.label();
        self.load_gpr_no_alloc(rs, Reg::Rax);
        self.load_gpr_no_alloc(rt, Reg::Rcx);
        self.a.lock_cmpxchg_mr(size, Reg::Rsi, 0, Reg::Rcx);
        self.emit_zero_extend_size(Reg::Rax, size);
        self.emit_lse_exit();
        self.a.bind(merge_lbl);
        self.stubs.push(ColdStub::LseCasMiss {
            clear_lbl,
            miss_lbl,
            merge: merge_lbl,
            pos,
            size,
            rs,
            rt,
            cache: self.cache,
        });
        self.write_zr(rs, Reg::Rax);
    }

    pub(super) fn emit_lse_atomic(
        &mut self,
        size: u8,
        op: AtomicOp,
        rs: u8,
        rt: u8,
        rn: u8,
        pos: InsnPos,
    ) {
        let (miss_lbl, clear_lbl) = self.emit_lse_enter(rn, size, pos);
        let merge_lbl = self.a.label();
        match op {
            AtomicOp::Add | AtomicOp::Swp => {
                self.load_gpr_no_alloc(rs, Reg::Rax);
                if op == AtomicOp::Add {
                    self.a.lock_xadd_mr(size, Reg::Rsi, 0, Reg::Rax);
                } else {
                    self.a.xchg_mr_size(size, Reg::Rsi, 0, Reg::Rax);
                }
                if rt < 31 && size <= 1 {
                    self.emit_zero_extend_size(Reg::Rax, size);
                }
            }
            AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor if rt == 31 => {
                self.load_gpr_no_alloc(rs, Reg::Rax);
                match op {
                    AtomicOp::Clr => {
                        self.a.not(size == 3, Reg::Rax);
                        self.a.lock_and_mr(size, Reg::Rsi, 0, Reg::Rax);
                    }
                    AtomicOp::Set => self.a.lock_or_mr(size, Reg::Rsi, 0, Reg::Rax),
                    AtomicOp::Eor => self.a.lock_xor_mr(size, Reg::Rsi, 0, Reg::Rax),
                    _ => unreachable!(),
                }
            }
            AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor => {
                self.load_gpr_no_alloc(rs, Reg::Rdx);
                if matches!(op, AtomicOp::Clr) {
                    self.a.not(true, Reg::Rdx);
                }
                self.emit_load_extend_rm(Reg::Rax, Reg::Rsi, 0, size, Data::Zero);
                let retry = self.a.label();
                self.a.bind(retry);
                self.a.mov_rr(true, Reg::Rcx, Reg::Rax);
                match op {
                    AtomicOp::Clr => self.a.and_rr(true, Reg::Rcx, Reg::Rdx),
                    AtomicOp::Set => self.a.or_rr(true, Reg::Rcx, Reg::Rdx),
                    AtomicOp::Eor => self.a.xor_rr(true, Reg::Rcx, Reg::Rdx),
                    _ => unreachable!(),
                }
                self.a.lock_cmpxchg_mr(size, Reg::Rsi, 0, Reg::Rcx);
                self.a.jcc(Cc::Ne, retry);
                self.emit_zero_extend_size(Reg::Rax, size);
            }
            _ => unreachable!(),
        }
        self.emit_lse_exit();
        self.a.bind(merge_lbl);
        let op_code = atomic_op_code(op) as u32;
        self.stubs.push(ColdStub::LseRmwMiss {
            clear_lbl,
            miss_lbl,
            merge: merge_lbl,
            pos,
            packed: (size as u32) | (op_code << 8),
            rs,
            rt,
            cache: self.cache,
        });
        if rt < 31 {
            self.write_zr(rt, Reg::Rax);
        }
    }

    /// Emits `next_pc`, `extra_retired`, and `code` and jumps to `self.exit_lbl`.
    fn emit_exit_with(&mut self, next_idx: usize, extra_retired: i64, code: u64) {
        self.emit_insn_pc(Reg::Rax, next_idx);
        self.a.mov_ri32(Reg::Rcx, extra_retired as u32);
        self.a.mov_ri32(Reg::Rdx, code as u32);
        self.a.jmp(self.exit_lbl);
    }

    fn emit_fault_exit(&mut self, pos: InsnPos) {
        self.emit_exit_with(pos.idx, pos.retired_before + 1, EXIT_FAULT);
    }

    /// Commits a `WritebackKind` base update directly to `SP_REG` / `Cpu.arch.x[rn]`
    /// from `Reg::Rdx` (used on cold paths where `RegCache` has already been flushed).
    fn emit_wb_from_rdx(&mut self, wb: WritebackKind) {
        match wb {
            WritebackKind::None => {}
            WritebackKind::Pre(rn) => {
                if rn == 31 {
                    self.a.mov_rr(true, SP_REG, Reg::Rdx);
                } else {
                    self.a.mov_mr(true, CPU_REG, gpr_off(rn), Reg::Rdx);
                }
            }
            WritebackKind::Post(rn, offset) => {
                if offset != 0 {
                    self.a.add_ri(true, Reg::Rdx, offset);
                }
                if rn == 31 {
                    self.a.mov_rr(true, SP_REG, Reg::Rdx);
                } else {
                    self.a.mov_mr(true, CPU_REG, gpr_off(rn), Reg::Rdx);
                }
            }
        }
    }

    /// Converts miss stubs to `EXIT_FALLBACK` in KVM shadow mode so private-VM
    /// code never calls host helpers directly.
    fn lower_shadow_stub(stub: ColdStub) -> ColdStub {
        match stub {
            ColdStub::LoadMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::StoreMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::LoadPairMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::StorePairMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::LdarMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::StlrMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::SyncEpochsMiss {
                lbl, pos, cache, ..
            }
            | ColdStub::MemRunMiss(MemRunMissSpec {
                lbl,
                pos,
                cache_before: cache,
                ..
            }) => ColdStub::Exit {
                lbl,
                idx: pos.idx,
                extra_retired: pos.retired_before,
                cache,
                code: EXIT_FALLBACK,
            },
            other => other,
        }
    }

    pub(super) fn emit_cold_stubs(&mut self) {
        let mut stubs = std::mem::take(self.stubs);
        for stub in stubs.drain(..) {
            let stub = if self.shadow {
                Self::lower_shadow_stub(stub)
            } else {
                stub
            };
            self.emit_one_cold_stub(stub);
        }
        *self.stubs = stubs;
    }

    fn emit_one_cold_stub(&mut self, stub: ColdStub) {
        match stub {
            ColdStub::Exit {
                lbl,
                idx,
                extra_retired,
                code,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.emit_exit_with(idx, extra_retired, code);
            }
            ColdStub::SyncEpochsMiss {
                lbl,
                merge,
                pos,
                cache,
            } => {
                self.a.bind(lbl);
                self.emit_call_tramp(self.tramp.sync_tlb, Reg::Rax);
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, merge);
                cache.emit_flush_snapshot(self.a);
                self.emit_exit_with(pos.idx + 1, pos.retired_before + 1, EXIT_CONTINUE);
            }
            ColdStub::LdarMiss {
                lbl,
                merge,
                pos,
                size,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.a.mov_ri32(Reg::Rcx, size as u32);
                self.emit_call_tramp(self.tramp.ldar_miss, Reg::Rax);
                let fault_lbl = self.a.label();
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc_short(Cc::Ne, fault_lbl);
                self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
                self.a.jmp(merge);
                self.a.bind(fault_lbl);
                self.emit_fault_exit(pos);
            }
            ColdStub::StlrMiss {
                lbl,
                merge,
                pos,
                size,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.a.mov_ri32(Reg::Rcx, size as u32);
                self.emit_call_tramp(self.tramp.stlr_miss, Reg::Rdi);
                self.emit_store_tramp_epilogue(merge, pos, WritebackKind::None);
            }
            ColdStub::LseCasMiss {
                clear_lbl,
                miss_lbl,
                merge,
                pos,
                size,
                rs,
                rt,
                cache,
            } => self.emit_lse_miss_stub(LseMissSpec {
                clear_lbl,
                miss_lbl,
                merge,
                pos,
                tramp: self.tramp.lse_cas_miss,
                rcx_arg: size as u32,
                rs,
                rt_for_rsi: Some(rt),
                smc_dst: rs,
                cache,
            }),
            ColdStub::LseRmwMiss {
                clear_lbl,
                miss_lbl,
                merge,
                pos,
                packed,
                rs,
                rt,
                cache,
            } => self.emit_lse_miss_stub(LseMissSpec {
                clear_lbl,
                miss_lbl,
                merge,
                pos,
                tramp: self.tramp.lse_rmw_miss,
                rcx_arg: packed,
                rs,
                rt_for_rsi: None,
                smc_dst: rt,
                cache,
            }),
            ColdStub::Promote { lbl, ret_lbl } => {
                self.a.bind(lbl);
                self.a.mov_ri32(Reg::Rcx, self.flags as u32);
                self.emit_call_tramp(self.tramp.promote, Reg::Rax);
                self.a.jmp(ret_lbl);
            }
            ColdStub::CacheMaintMiss {
                lbl,
                merge,
                pos,
                cache,
            } => {
                self.a.bind(lbl);
                self.a.mov_ri32(Reg::Rcx, 0);
                self.emit_call_tramp(self.tramp.cache_maint, Reg::Rax);
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, merge);
                cache.emit_flush_snapshot(self.a);
                self.emit_fault_exit(pos);
            }
            ColdStub::CacheMaintNonOk { lbl, pos, cache } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                let smc_lbl = self.a.label();
                self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
                self.a.jcc_short(Cc::E, smc_lbl);
                self.emit_fault_exit(pos);
                self.a.bind(smc_lbl);
                self.emit_exit_with(pos.idx + 1, pos.retired_before + 1, EXIT_CONTINUE);
            }
            ColdStub::LoadMiss {
                lbl,
                merge,
                pos,
                size,
                data,
                user,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.a.mov_ri32(Reg::Rcx, 1u32 << size);
                self.a.mov_ri32(Reg::Rsi, user as u32);
                self.emit_call_tramp(self.tramp.load_miss, Reg::Rax);
                let fault_lbl = self.a.label();
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc_short(Cc::Ne, fault_lbl);
                self.emit_extend_reg_loaded(Reg::Rax, Reg::Rcx, size, data);
                self.a.jmp(merge);
                self.a.bind(fault_lbl);
                self.emit_fault_exit(pos);
            }
            ColdStub::StoreMiss {
                lbl,
                merge,
                pos,
                bytes,
                user,
                wb,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.a.mov_ri32(Reg::Rcx, bytes);
                self.a.mov_ri32(Reg::Rsi, user as u32);
                self.emit_call_tramp(self.tramp.store_miss, Reg::Rdi);
                self.emit_store_tramp_epilogue(merge, pos, wb);
            }
            ColdStub::LoadPairMiss {
                lbl,
                merge,
                pos,
                size,
                signed,
                user,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.a.mov_ri32(Reg::Rcx, size as u32);
                self.a.mov_ri32(Reg::Rax, signed as u32);
                self.a.mov_ri32(Reg::Rsi, user as u32);
                self.emit_call_tramp(self.tramp.ldp_miss, Reg::Rdi);
                let fault_lbl = self.a.label();
                self.a.test_rr(true, Reg::Rax, Reg::Rax);
                self.a.jcc_short(Cc::Ne, fault_lbl);
                self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
                self.a.mov_rr(true, Reg::Rcx, Reg::Rsi);
                self.a.jmp(merge);
                self.a.bind(fault_lbl);
                self.emit_fault_exit(pos);
            }
            ColdStub::StorePairMiss {
                lbl,
                merge,
                pos,
                size,
                user,
                wb,
                cache,
            } => {
                self.a.bind(lbl);
                cache.emit_flush_snapshot(self.a);
                self.a
                    .mov_ri32(Reg::Rcx, (size as u32) | ((user as u32) << 8));
                self.emit_call_tramp(self.tramp.stp_miss, Reg::Rdi);
                self.emit_store_tramp_epilogue(merge, pos, wb);
            }
            ColdStub::SelfLoopExit {
                lbl,
                next_pc_idx,
                block_insns,
                cache,
                pack_flags,
                intra_lbl,
                direct_lbl,
            } => {
                self.a.bind(lbl);
                if let Some(kind) = pack_flags {
                    self.emit_pack_eflags(kind);
                }
                cache.emit_flush_snapshot(self.a);
                if let Some(target_lbl) = intra_lbl {
                    self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                    self.a.jmp(target_lbl);
                } else if let Some(d_lbl) = direct_lbl {
                    self.a.jmp(d_lbl);
                } else {
                    self.emit_exit_with(next_pc_idx, block_insns, EXIT_CONTINUE);
                }
            }
            ColdStub::DirectExit {
                lbl,
                target_idx,
                block_insns,
            } => {
                self.a.bind(lbl);
                let cd_zero_lbl = self.a.label();
                let patch_lbl = self.a.label();
                self.a.sub_ri(false, COUNTDOWN_REG, block_insns as i32);
                self.a.jcc_short(Cc::Le, cd_zero_lbl);

                // Fast path (`countdown > 0`): update `ENTRY_PC_REG` in-place and
                // execute the 8B-aligned patchable `JMP rel32` staying in the T1 frame!
                let delta = ((target_idx as i64) - (self.start_idx as i64)) * 4;
                if delta != 0 {
                    self.a.add_ri(true, super::ENTRY_PC_REG, delta as i32);
                }

                self.a.align(8);
                self.a.bind(patch_lbl);
                self.a.nop8();
                self.a.lea_rip(Reg::Rdx, patch_lbl);
                self.a.mov_ri32(Reg::Rcx, (1u32 << 8) | (self.flags as u32));
                self.emit_jmp_tramp(self.tramp.link_direct_t1, Reg::Rax);

                self.a.bind(cd_zero_lbl);
                self.emit_insn_pc(Reg::Rax, target_idx);
                self.a.xor_rr(false, Reg::Rcx, Reg::Rcx);
                self.a.xor_rr(false, Reg::Rdx, Reg::Rdx);
                self.a.jmp(self.exit_lbl);
            }
            ColdStub::RsbPatch {
                lbl,
                merge,
                slot_lbl,
            } => {
                self.a.bind(lbl);
                // `rdx` already holds `ret_va`; `rsb_patch` preserves `rdx` and returns `rax`.
                self.a.lea_rip(Reg::Rcx, slot_lbl);
                self.a.mov_ri32(Reg::R8, (1u32 << 8) | (self.flags as u32));
                self.emit_call_tramp(self.tramp.rsb_patch, Reg::Rdi);
                self.a.mov_rr(false, Reg::Rcx, Reg::Rax);
                self.a.jmp(merge);
            }
            ColdStub::MemRunMiss(spec) => self.emit_mem_run_miss_stub(spec),
        }
    }

    fn emit_lse_miss_stub(&mut self, spec: LseMissSpec) {
        self.a.bind(spec.clear_lbl);
        let skip = self.a.label();
        self.a.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.a.jcc_short(Cc::E, skip);
        self.a.mov_mi64_zero(Reg::Rdi, 0);
        self.a.bind(skip);
        self.a.bind(spec.miss_lbl);
        spec.cache.emit_flush_snapshot(self.a);
        if spec.rs == 31 {
            self.a.mov_ri64(Reg::Rax, 0);
        } else {
            self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(spec.rs));
        }
        if let Some(rt) = spec.rt_for_rsi {
            if rt == 31 {
                self.a.mov_ri64(Reg::Rsi, 0);
            } else {
                self.a.mov_rm(true, Reg::Rsi, CPU_REG, gpr_off(rt));
            }
        }
        self.a.mov_ri32(Reg::Rcx, spec.rcx_arg);
        self.emit_call_tramp(spec.tramp, Reg::Rdi);
        let non_ok = self.a.label();
        self.a.test_rr(true, Reg::Rax, Reg::Rax);
        self.a.jcc_short(Cc::Ne, non_ok);
        self.a.mov_rr(true, Reg::Rax, Reg::Rcx);
        self.a.jmp(spec.merge);
        self.a.bind(non_ok);
        let smc_lbl = self.a.label();
        self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
        self.a.jcc_short(Cc::E, smc_lbl);
        self.emit_fault_exit(spec.pos);
        self.a.bind(smc_lbl);
        if spec.smc_dst < 31 {
            self.a
                .mov_mr(true, CPU_REG, gpr_off(spec.smc_dst), Reg::Rcx);
        }
        self.emit_exit_with(spec.pos.idx + 1, spec.pos.retired_before + 1, EXIT_CONTINUE);
    }

    fn emit_mem_run_miss_stub(&mut self, spec: MemRunMissSpec) {
        let MemRunMissSpec {
            lbl,
            merge,
            pos,
            user,
            run_idx,
            cache_before,
            cache_after,
        } = spec;
        let run = self.mem_runs[run_idx as usize];
        let pre_off = run.pre_off.unwrap_or(0);
        let post_off = run.post_off.unwrap_or(0);
        self.a.bind(lbl);
        // Flush all pre-run dirty cache slots and preserve `va_base` (`rdx`) on stack.
        cache_before.emit_flush_snapshot(self.a);
        self.a.mov_mr(true, Reg::Rsp, STACK_SCRATCH, Reg::Rdx);

        for (k, item) in run.items[..run.len].iter().enumerate() {
            let cur_pos = InsnPos {
                idx: pos.idx + k,
                retired_before: pos.retired_before + (k as i64),
            };
            let item_wb = if k == 0 && pre_off != 0 {
                WritebackKind::Pre(run.rn)
            } else if k + 1 == run.len && post_off != 0 {
                WritebackKind::Post(run.rn, post_off as i32)
            } else {
                WritebackKind::None
            };
            self.a.mov_rm(true, Reg::Rdx, Reg::Rsp, STACK_SCRATCH);
            if item.off != 0 {
                self.a.add_ri(true, Reg::Rdx, item.off as i32);
            }
            match item.op {
                MemRunOp::Load { size, data, rt } => {
                    self.a.mov_ri32(Reg::Rcx, 1u32 << size);
                    self.a.mov_ri32(Reg::Rsi, user as u32);
                    self.emit_call_tramp(self.tramp.load_miss, Reg::Rax);
                    let fault_lbl = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, fault_lbl);
                    self.emit_extend_reg_loaded(Reg::Rcx, Reg::Rcx, size, data);
                    if rt < 31 {
                        self.a.mov_mr(true, CPU_REG, gpr_off(rt), Reg::Rcx);
                    }
                    let next_lbl = self.a.label();
                    self.a.jmp_short(next_lbl);
                    self.a.bind(fault_lbl);
                    self.emit_fault_exit(cur_pos);
                    self.a.bind(next_lbl);
                }
                MemRunOp::LoadPair {
                    size,
                    data,
                    rt,
                    rt2,
                } => {
                    let signed = data == Data::Sign64;
                    self.a.mov_ri32(Reg::Rcx, size as u32);
                    self.a.mov_ri32(Reg::Rax, signed as u32);
                    self.a.mov_ri32(Reg::Rsi, user as u32);
                    self.emit_call_tramp(self.tramp.ldp_miss, Reg::Rdi);
                    let fault_lbl = self.a.label();
                    self.a.test_rr(true, Reg::Rax, Reg::Rax);
                    self.a.jcc_short(Cc::Ne, fault_lbl);
                    if rt < 31 {
                        self.a.mov_mr(true, CPU_REG, gpr_off(rt), Reg::Rcx);
                    }
                    if rt2 < 31 {
                        self.a.mov_mr(true, CPU_REG, gpr_off(rt2), Reg::Rsi);
                    }
                    let next_lbl = self.a.label();
                    self.a.jmp_short(next_lbl);
                    self.a.bind(fault_lbl);
                    self.emit_fault_exit(cur_pos);
                    self.a.bind(next_lbl);
                }
                MemRunOp::Store { size, rt, .. } => {
                    if rt < 31 {
                        self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(rt));
                    } else {
                        self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                    }
                    self.a.mov_ri32(Reg::Rcx, 1u32 << size);
                    self.a.mov_ri32(Reg::Rsi, user as u32);
                    self.emit_call_tramp(self.tramp.store_miss, Reg::Rdi);
                    let next_lbl = self.a.label();
                    self.emit_store_tramp_epilogue(next_lbl, cur_pos, item_wb);
                    self.a.bind(next_lbl);
                }
                MemRunOp::StorePair { size, rt, rt2, .. } => {
                    if rt < 31 {
                        self.a.mov_rm(true, Reg::Rax, CPU_REG, gpr_off(rt));
                    } else {
                        self.a.xor_rr(false, Reg::Rax, Reg::Rax);
                    }
                    if rt2 < 31 {
                        self.a.mov_rm(true, Reg::Rsi, CPU_REG, gpr_off(rt2));
                    } else {
                        self.a.xor_rr(false, Reg::Rsi, Reg::Rsi);
                    }
                    self.a
                        .mov_ri32(Reg::Rcx, (size as u32) | ((user as u32) << 8));
                    self.emit_call_tramp(self.tramp.stp_miss, Reg::Rdi);
                    let next_lbl = self.a.label();
                    self.emit_store_tramp_epilogue(next_lbl, cur_pos, item_wb);
                    self.a.bind(next_lbl);
                }
            }
            // Commit item-scoped pre/post writeback immediately upon success so
            // any subsequent item fault observes exact architectural base state.
            self.emit_wb_from_rdx(item_wb);
        }

        // Reload `cache_after` slots from `Cpu` so both fast and miss paths
        // enter `merge` with identical `CACHE_REGS` contents.
        for (slot_i, c) in cache_after.slots[..cache_after.cap()].iter().enumerate() {
            if !c.is_empty() {
                self.a
                    .mov_rm(true, CACHE_REGS[slot_i], CPU_REG, gpr_off(c.guest));
            }
        }
        self.a.jmp(merge);
    }

    fn emit_store_tramp_epilogue(&mut self, merge: Label, pos: InsnPos, wb: WritebackKind) {
        let smc_lbl = self.a.label();
        self.a.test_rr(true, Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, merge);
        self.a.cmp_ri(false, Reg::Rax, STATUS_SMC as i32);
        self.a.jcc_short(Cc::E, smc_lbl);

        self.emit_fault_exit(pos);

        self.a.bind(smc_lbl);
        self.emit_wb_from_rdx(wb);
        self.emit_exit_with(pos.idx + 1, pos.retired_before + 1, EXIT_CONTINUE);
    }
}
