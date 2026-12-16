//! Cranelift IR memory, TLB, barrier, and atomic lowering for [`LiftEnv`].
//!
//! Splits guest address computation, inline software-TLB probing, fused
//! same-base memory runs, scalar/vector load-store helpers, and ARMv8
//! exclusive/LSE atomics out of [`super::lift`] so the core lifter focuses
//! on control flow and ALU/system lowering.

use super::super::decode::{Address, AtomicOp, Data, Index, Insn};
use super::super::mmu::Access;
use super::common::{
    InsnPos, MemRun, MemRunOp, OFF_BOARD_TLB_EPOCH, OFF_CPU_CODE_EPOCH, OFF_CPU_PENDING_TLB_ACK,
    OFF_CPU_TLB_EPOCH, OFF_EXCL_ACTIVE_PTR, OFF_LSE_SLOT, OFF_RAM_CODE_EPOCH_PTR, OFF_TLB_MASKS,
    OFF_TLB_TABLES, OFF_V0, atomic_op_code, fence_absorbed_ahead,
};
use super::lift::{HelperSig, LiftEnv, PendingFlags};
use super::{
    EXIT_CONTINUE, EXIT_FAULT, EXIT_SP_ALIGN, STATUS_EXCL_FAIL, STATUS_SMC, jit_atomic_rmw,
    jit_cas, jit_clrex, jit_ldp_slow, jit_ldxr, jit_load_slow, jit_store_slow, jit_stp_slow,
    jit_stxr, jit_sync_tlb, jit_vldp_slow, jit_vload_slow, jit_vstore_slow, jit_vstp_slow,
};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AtomicRmwOp, Block, InstBuilder, MemFlagsData, Value,
    types::{I8, I8X16, I16, I32, I64, I64X2},
};

/// Active Dekker LSE fast-path guard returned by [`LiftEnv::emit_lse_enter`].
struct LseGuard {
    host: Value,
    lse_slot: Value,
    has_slot: Value,
}

/// Parameters for [`LiftEnv::emit_cas_slow`].
struct CasSlow {
    va: Value,
    exp0: Value,
    new0: Value,
    size: u8,
    pair: bool,
    rs: u8,
    rt: u8,
}

impl LiftEnv<'_> {
    /// Branches to the shared exit block with `EXIT_FAULT` when `status != 0`,
    /// otherwise continues to `ok_blk`.
    pub(super) fn emit_fault_check(&mut self, status: Value, pos: InsnPos, ok_blk: Block) {
        let is_fault = self.b.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
        let fault_pc = self.insn_pc(pos.idx);
        let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
        let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
        if matches!(self.pending_flags, PendingFlags::None) {
            self.b.ins().brif(
                is_fault,
                self.exit_blk,
                &[fault_pc.into(), extra.into(), fault_code.into()],
                ok_blk,
                &[],
            );
        } else {
            let fault_blk = self.b.create_block();
            self.b.set_cold_block(fault_blk);
            self.b.ins().brif(is_fault, fault_blk, &[], ok_blk, &[]);
            self.b.switch_to_block(fault_blk);
            self.materialize_pending_into_nzcv();
            self.b.ins().jump(
                self.exit_blk,
                &[fault_pc.into(), extra.into(), fault_code.into()],
            );
        }
    }

    /// Computes base register value, emitting an SP-alignment check when
    /// `rn == 31` and `SCTLR.SA`/`SA0` is set in the block context.
    pub(super) fn emit_base(&mut self, rn: u8, pos: InsnPos) -> Value {
        let base = self.get_reg_sp(rn);
        if rn == 31 && self.sp_align() && !self.sp_aligned_known {
            let rem = self.b.ins().band_imm_u(base, 15);
            let bad = self.b.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
            let ok_blk = self.b.create_block();
            let pc = self.insn_pc(pos.idx);
            let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
            let code = self.b.ins().iconst(I64, EXIT_SP_ALIGN as i64);
            if matches!(self.pending_flags, PendingFlags::None) {
                self.b.ins().brif(
                    bad,
                    self.exit_blk,
                    &[pc.into(), extra.into(), code.into()],
                    ok_blk,
                    &[],
                );
            } else {
                let sp_fault_blk = self.b.create_block();
                self.b.set_cold_block(sp_fault_blk);
                self.b.ins().brif(bad, sp_fault_blk, &[], ok_blk, &[]);
                self.b.switch_to_block(sp_fault_blk);
                self.materialize_pending_into_nzcv();
                self.b
                    .ins()
                    .jump(self.exit_blk, &[pc.into(), extra.into(), code.into()]);
            }
            self.b.switch_to_block(ok_blk);
            self.sp_aligned_known = true;
        }
        base
    }

    /// Computes `(va, writeback)` matching `Cpu::address`.
    pub(super) fn emit_address(
        &mut self,
        rn: u8,
        address: Address,
        pos: InsnPos,
    ) -> (Value, Option<Value>) {
        match address {
            Address::Immediate { offset, index } => {
                let base = self.emit_base(rn, pos);
                let moved = if offset == 0 {
                    base
                } else {
                    self.b.ins().iadd_imm_s(base, offset as i64)
                };
                match index {
                    Index::Offset => (moved, None),
                    Index::Pre => (moved, Some(moved)),
                    Index::Post => (base, Some(moved)),
                }
            }
            Address::Register { rm, option, shift } => {
                let base = self.emit_base(rn, pos);
                let idx_val = self.get_reg(rm);
                let ext = self.emit_extend(idx_val, option, shift);
                (self.b.ins().iadd(base, ext), None)
            }
            Address::Literal { offset } => {
                let delta = ((pos.idx as i64) - (self.start_idx as i64)) * 4 + (offset as i64);
                let va = if delta == 0 {
                    self.entry_pc
                } else {
                    self.b.ins().iadd_imm_s(self.entry_pc, delta)
                };
                (va, None)
            }
        }
    }

    /// Emits a single-branch inline software TLB lookup for `(va, bytes, access, user)`.
    ///
    /// Proof of combined page-crossing + tag check:
    /// `slot` is indexed by `(va >> 12) & (slots - 1)` (where `slots` is a power
    /// of two in `256..=8192`), so `table[slot].tag` can only equal `EMPTY (1)` or
    /// a page address `P` with `(P >> 12) & (slots - 1) == slot`. When `va`
    /// crosses a 4 KiB page boundary, `end_page = (va + bytes - 1) & !4095` lies
    /// on the next page whose low `log2(slots)` VPN bits are
    /// `(slot + 1) & (slots - 1) != slot`, making `tag == end_page` impossible on
    /// any crossing access.
    pub(super) fn emit_tlb_probe(
        &mut self,
        va: Value,
        bytes: i64,
        access: Access,
        user: bool,
        hit_blk: Block,
        miss_blk: Block,
    ) {
        if self.shadow {
            use crate::cpu::kvm::{PROBE_ADDR, WRITE};
            let va = self.b.ins().isub(va, self.board_ptr);
            let valid = self
                .b
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, va, WRITE as i64);
            let offset = self.b.ins().band_imm_u(va, 4095);
            let fits =
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, offset, 4096 - bytes);
            let ok = self.b.ins().band(valid, fits);
            let check = self.b.create_block();
            self.b.ins().brif(ok, check, &[], miss_blk, &[]);
            self.b.switch_to_block(check);
            let alias = if access == Access::Write {
                self.b.ins().iadd_imm_s(va, WRITE as i64)
            } else {
                va
            };
            // A fixed read probe faults before any effects of a fused run.
            // Write aliases are installed only after checking ARM write access.
            let sig = self.sig(HelperSig::R1);
            let probe = self.b.ins().iconst(I64, PROBE_ADDR as i64);
            let call = self.b.ins().call_indirect(sig, probe, &[alias]);
            let hit = self.b.inst_results(call)[0];
            self.b
                .ins()
                .brif(hit, hit_blk, &[alias.into()], miss_blk, &[]);
            return;
        }
        let mem = MemFlagsData::trusted();

        // Select `(mask, table)`: for EL0 (`user == true`) reuse selectively
        // hoisted `masks[0]` and `tables[3|4]` (never reallocated mid-block);
        // for EL1 select `masks[high]` and `tables[high * 8 + kind]`.
        let (mask, table) = if user {
            let m = self
                .user_tlb_mask
                .unwrap_or_else(|| self.b.ins().load(I64, mem, self.cpu_ptr, OFF_TLB_MASKS));
            let tbl = match access {
                Access::Read => self.user_tlb_rd.unwrap_or_else(|| {
                    self.b
                        .ins()
                        .load(I64, mem, self.cpu_ptr, OFF_TLB_TABLES + 3 * 8)
                }),
                Access::Write => self.user_tlb_wr.unwrap_or_else(|| {
                    self.b
                        .ins()
                        .load(I64, mem, self.cpu_ptr, OFF_TLB_TABLES + 4 * 8)
                }),
                Access::Fetch => self
                    .b
                    .ins()
                    .load(I64, mem, self.cpu_ptr, OFF_TLB_TABLES + 5 * 8),
            };
            (m, tbl)
        } else {
            let high_raw = self.b.ins().ushr_imm_u(va, 55);
            let high = self.b.ins().band_imm_u(high_raw, 1);
            let m_off = self.b.ins().ishl_imm_u(high, 3);
            let m_ptr = self.b.ins().iadd(self.cpu_ptr, m_off);
            let m = self.b.ins().load(I64, mem, m_ptr, OFF_TLB_MASKS);
            let t_off = self.b.ins().ishl_imm_u(high, 6);
            let t_ptr = self.b.ins().iadd(self.cpu_ptr, t_off);
            let kind = access as i32;
            let tbl = self
                .b
                .ins()
                .load(I64, mem, t_ptr, OFF_TLB_TABLES + kind * 8);
            (m, tbl)
        };

        // Compute entry pointer: table + ((va >> 8) & mask), where mask = (slots - 1) << 4.
        let shifted = self.b.ins().ushr_imm_u(va, 8);
        let byte_off = self.b.ins().band(shifted, mask);
        let entry_ptr = self.b.ins().iadd(table, byte_off);

        let tag = self.b.ins().load(I64, mem, entry_ptr, 0);
        let end_va = if bytes > 1 {
            self.b.ins().iadd_imm_s(va, bytes - 1)
        } else {
            va
        };
        let end_page = self.b.ins().band_imm_s(end_va, !4095i64);
        let hit = self.b.ins().icmp(IntCC::Equal, tag, end_page);

        // Speculatively load addend from the same cache line as `tag` and pass
        // `host = va + addend` directly into `hit_blk`, saving an entire block!
        let addend = self.b.ins().load(I64, mem, entry_ptr, 8);
        let host = self.b.ins().iadd(va, addend);
        self.b
            .ins()
            .brif(hit, hit_blk, &[host.into()], miss_blk, &[]);
    }

    /// Checks natural alignment for `1 << size` bytes (when `size >= 1`) and
    /// probes the TLB for a single-page access (naturally aligned 1..=8B
    /// accesses never cross a 4 KiB page boundary).
    fn emit_aligned_probe(
        &mut self,
        va: Value,
        size: u8,
        access: Access,
        hit_blk: Block,
        miss_blk: Block,
    ) {
        if size >= 1 {
            let bytes = 1i64 << size;
            let probe_blk = self.b.create_block();
            let low = self.b.ins().band_imm_u(va, bytes - 1);
            let aligned = self.b.ins().icmp_imm_s(IntCC::Equal, low, 0);
            self.b.ins().brif(aligned, probe_blk, &[], miss_blk, &[]);
            self.b.switch_to_block(probe_blk);
        }
        let user = self.user();
        self.emit_tlb_probe(va, 1, access, user, hit_blk, miss_blk);
    }

    /// Extends a zero-extended raw loaded `I64` according to `size` and `data`.
    fn emit_extend_loaded(&mut self, loaded: Value, size: u8, data: Data) -> Value {
        match data {
            Data::Zero => loaded,
            Data::Sign64 => match size {
                0 => {
                    let v = self.b.ins().ireduce(I8, loaded);
                    self.b.ins().sextend(I64, v)
                }
                1 => {
                    let v = self.b.ins().ireduce(I16, loaded);
                    self.b.ins().sextend(I64, v)
                }
                2 => {
                    let v = self.b.ins().ireduce(I32, loaded);
                    self.b.ins().sextend(I64, v)
                }
                _ => loaded,
            },
            Data::Sign32 => {
                let s32 = match size {
                    0 => {
                        let v = self.b.ins().ireduce(I8, loaded);
                        self.b.ins().sextend(I32, v)
                    }
                    1 => {
                        let v = self.b.ins().ireduce(I16, loaded);
                        self.b.ins().sextend(I32, v)
                    }
                    _ => self.b.ins().ireduce(I32, loaded),
                };
                self.b.ins().uextend(I64, s32)
            }
            Data::Vector => unreachable!(),
        }
    }

    /// Direct host-RAM scalar load returning a zero-extended `I64`.
    fn emit_host_load_scalar(&mut self, host: Value, off: i32, size: u8) -> Value {
        let mem = MemFlagsData::trusted();
        match size {
            0 => {
                let v = self.b.ins().load(I8, mem, host, off);
                self.b.ins().uextend(I64, v)
            }
            1 => {
                let v = self.b.ins().load(I16, mem, host, off);
                self.b.ins().uextend(I64, v)
            }
            2 => {
                let v = self.b.ins().load(I32, mem, host, off);
                self.b.ins().uextend(I64, v)
            }
            _ => self.b.ins().load(I64, mem, host, off),
        }
    }

    /// Direct host-RAM scalar store of `1 << size` bytes.
    fn emit_host_store_scalar(&mut self, host: Value, off: i32, size: u8, value: Value) {
        let mem = MemFlagsData::trusted();
        match size {
            0 => {
                let v = self.b.ins().ireduce(I8, value);
                self.b.ins().store(mem, v, host, off);
            }
            1 => {
                let v = self.b.ins().ireduce(I16, value);
                self.b.ins().store(mem, v, host, off);
            }
            2 => {
                let v = self.b.ins().ireduce(I32, value);
                self.b.ins().store(mem, v, host, off);
            }
            _ => {
                self.b.ins().store(mem, value, host, off);
            }
        }
    }

    /// Direct host-RAM vector load (`B`/`H`/`S`/`D`/`Q`) zero-extended to `I8X16`.
    fn emit_host_load_vec(&mut self, host: Value, off: i32, size: u8) -> Value {
        let mem = MemFlagsData::trusted();
        if size >= 4 {
            return self.b.ins().load(I8X16, mem, host, off);
        }
        let lo = self.emit_host_load_scalar(host, off, size);
        let v64 = self.b.ins().scalar_to_vector(I64X2, lo);
        self.vcast(v64, I8X16)
    }

    /// Direct host-RAM vector store (`B`/`H`/`S`/`D`/`Q`) from `I8X16`.
    fn emit_host_store_vec(&mut self, host: Value, off: i32, size: u8, vval: Value) {
        let mem = MemFlagsData::trusted();
        match size {
            0 => {
                let lo = self.b.ins().extractlane(vval, 0);
                self.b.ins().store(mem, lo, host, off);
            }
            1..=3 => {
                let v64 = self.vcast(vval, I64X2);
                let lo = self.b.ins().extractlane(v64, 0);
                self.emit_host_store_scalar(host, off, size, lo);
            }
            _ => {
                self.b.ins().store(mem, vval, host, off);
            }
        }
    }

    /// Direct host-RAM scalar pair load (`LDP`/`LDPSW`).
    fn emit_host_load_pair(
        &mut self,
        host: Value,
        off: i32,
        size: u8,
        data: Data,
    ) -> (Value, Value) {
        let mem = MemFlagsData::trusted();
        if size == 2 {
            let a = self.b.ins().load(I32, mem, host, off);
            let b = self.b.ins().load(I32, mem, host, off + 4);
            if data == Data::Sign64 {
                (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b))
            } else {
                (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b))
            }
        } else {
            let a = self.b.ins().load(I64, mem, host, off);
            let b = self.b.ins().load(I64, mem, host, off + 8);
            (a, b)
        }
    }

    /// Direct host-RAM scalar pair store (`STP`).
    fn emit_host_store_pair(&mut self, host: Value, off: i32, size: u8, v1: Value, v2: Value) {
        let mem = MemFlagsData::trusted();
        if size == 2 {
            let a = self.b.ins().ireduce(I32, v1);
            let b = self.b.ins().ireduce(I32, v2);
            self.b.ins().store(mem, a, host, off);
            self.b.ins().store(mem, b, host, off + 4);
        } else {
            self.b.ins().store(mem, v1, host, off);
            self.b.ins().store(mem, v2, host, off + 8);
        }
    }

    /// Direct host-RAM vector pair load (`LDP S/D/Q`).
    fn emit_host_load_vpair(&mut self, host: Value, off: i32, size: u8) -> (Value, Value) {
        let stride = 1i32 << size;
        let v1 = self.emit_host_load_vec(host, off, size);
        let v2 = self.emit_host_load_vec(host, off + stride, size);
        (v1, v2)
    }

    /// Direct host-RAM vector pair store (`STP S/D/Q`).
    fn emit_host_store_vpair(&mut self, host: Value, off: i32, size: u8, v1: Value, v2: Value) {
        let stride = 1i32 << size;
        self.emit_host_store_vec(host, off, size, v1);
        self.emit_host_store_vec(host, off + stride, size, v2);
    }

    /// Emits a single-TLB-probe fast path for a fused same-base memory run,
    /// falling back to per-instruction slow helpers on TLB miss, page crossing,
    /// MMIO, or code-page writes so faults and writebacks remain 100% exact.
    pub(super) fn emit_mem_run(&mut self, run: &MemRun, first_pos: InsnPos) {
        let base = self.emit_base(run.rn, first_pos);
        let sp_was_aligned = self.sp_aligned_known;
        let eff_base = if let Some(po) = run.pre_off {
            self.b.ins().iadd_imm_s(base, po)
        } else {
            base
        };
        let va_min = if run.min_off == 0 {
            eff_base
        } else {
            self.b.ins().iadd_imm_s(eff_base, run.min_off)
        };
        let final_wb = match (run.pre_off, run.post_off) {
            (_, Some(po)) => Some(self.b.ins().iadd_imm_s(eff_base, po)),
            (Some(_), None) => Some(eff_base),
            (None, None) => None,
        };
        let user = self.user();
        let access = if run.is_write {
            Access::Write
        } else {
            Access::Read
        };

        let saved_pf = self.pending_flags;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va_min, run.span, access, user, hit_blk, miss_blk);

        // Fast path: all `run.len` accesses lie on one verified host RAM page.
        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        for (k, item) in run.items[..run.len].iter().enumerate() {
            let delta = (item.off - run.min_off) as i32;
            self.emit_mem_run_fast_item(host, delta, item.op);
            // Commit item-0 Pre-index writeback immediately after item 0 so a
            // subsequent load into `rn` (e.g. `ldr x0, [x1, #8]!; ldr x1, [x1, #16]`)
            // is never clobbered by the earlier Pre-index update.
            if k == 0 && run.pre_off.is_some() {
                self.set_reg_sp(run.rn, eff_base);
            }
        }
        if run.post_off.is_some()
            && let Some(wb) = final_wb
        {
            self.set_reg_sp(run.rn, wb);
        }
        self.b.ins().jump(merge_blk, &[]);

        // Cold path: execute each instruction in exact order via slow helpers
        // without extra TLB probes so faults, SMC, MMIO, and writebacks are exact.
        self.b.switch_to_block(miss_blk);
        self.pending_flags = saved_pf;
        for (k, item) in run.items[..run.len].iter().enumerate() {
            let pos_k = InsnPos {
                idx: first_pos.idx + k,
                retired_before: first_pos.retired_before + (k as i64),
            };
            let va_k = if item.off == 0 {
                eff_base
            } else {
                self.b.ins().iadd_imm_s(eff_base, item.off)
            };
            let wb_k = if k == 0 && run.pre_off.is_some() {
                Some((run.rn, eff_base))
            } else if k + 1 == run.len && run.post_off.is_some() {
                final_wb.map(|wb| (run.rn, wb))
            } else {
                None
            };
            self.emit_mem_run_slow_item(va_k, user, item.op, wb_k, pos_k);
        }
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(merge_blk);
        self.pending_flags = saved_pf;
        if run.rn == 31 && final_wb.is_some() {
            let aligned_wb =
                (run.pre_off.unwrap_or(0) & 15 == 0) && (run.post_off.unwrap_or(0) & 15 == 0);
            self.sp_aligned_known = sp_was_aligned && aligned_wb;
        }
    }

    /// Emits one fast-path host-RAM access inside [`Self::emit_mem_run`].
    fn emit_mem_run_fast_item(&mut self, host: Value, delta: i32, op: MemRunOp) {
        match op {
            MemRunOp::Load { size, data, rt } => {
                if data == Data::Vector {
                    let v = self.emit_host_load_vec(host, delta, size);
                    self.set_vec(rt, v);
                } else {
                    let raw = self.emit_host_load_scalar(host, delta, size);
                    let val = self.emit_extend_loaded(raw, size, data);
                    self.set_reg(rt, val);
                }
            }
            MemRunOp::LoadPair {
                size,
                data,
                rt,
                rt2,
            } => {
                if data == Data::Vector {
                    let (v1, v2) = self.emit_host_load_vpair(host, delta, size);
                    self.set_vec(rt, v1);
                    self.set_vec(rt2, v2);
                } else {
                    let (v1, v2) = self.emit_host_load_pair(host, delta, size, data);
                    self.set_reg(rt, v1);
                    self.set_reg(rt2, v2);
                }
            }
            MemRunOp::Store { size, vector, rt } => {
                if vector {
                    let vval = self.get_vec(rt);
                    self.emit_host_store_vec(host, delta, size, vval);
                } else {
                    let value = self.get_reg(rt);
                    self.emit_host_store_scalar(host, delta, size, value);
                }
            }
            MemRunOp::StorePair {
                size,
                vector,
                rt,
                rt2,
            } => {
                if vector {
                    let v1 = self.get_vec(rt);
                    let v2 = self.get_vec(rt2);
                    self.emit_host_store_vpair(host, delta, size, v1, v2);
                } else {
                    let v1 = self.get_reg(rt);
                    let v2 = self.get_reg(rt2);
                    self.emit_host_store_pair(host, delta, size, v1, v2);
                }
            }
        }
    }

    /// Emits one cold slow-helper access inside [`Self::emit_mem_run`].
    fn emit_mem_run_slow_item(
        &mut self,
        va_k: Value,
        user: bool,
        op: MemRunOp,
        wb_k: Option<(u8, Value)>,
        pos_k: InsnPos,
    ) {
        let user_v = self.b.ins().iconst(I64, user as i64);
        let ok_blk = self.b.create_block();
        self.b.set_cold_block(ok_blk);

        match op {
            MemRunOp::Load { size, data, rt } => {
                let size_v = self.b.ins().iconst(I64, 1i64 << size);
                if data == Data::Vector {
                    let rt_v = self.b.ins().iconst(I64, rt as i64);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_vload_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_v, rt_v, user_v],
                    );
                    self.emit_fault_check(status, pos_k, ok_blk);
                    self.b.switch_to_block(ok_blk);
                    self.reload_vec(rt);
                } else {
                    let slot = self.out_slot();
                    let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_load_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_v, user_v, out_ptr],
                    );
                    self.emit_fault_check(status, pos_k, ok_blk);
                    self.b.switch_to_block(ok_blk);
                    let raw = self.b.ins().stack_load(I64, I64, slot, 0);
                    let val = self.emit_extend_loaded(raw, size, data);
                    self.set_reg(rt, val);
                }
            }
            MemRunOp::LoadPair {
                size,
                data,
                rt,
                rt2,
            } => {
                let size_user_v = self
                    .b
                    .ins()
                    .iconst(I64, (size as i64) | ((user as i64) << 8));
                if data == Data::Vector {
                    let rt_v = self.b.ins().iconst(I64, rt as i64);
                    let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_vldp_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_user_v, rt_v, rt2_v],
                    );
                    self.emit_fault_check(status, pos_k, ok_blk);
                    self.b.switch_to_block(ok_blk);
                    self.reload_vec(rt);
                    self.reload_vec(rt2);
                } else {
                    let slot = self.out_slot();
                    let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                    let sign_v = self.b.ins().iconst(I64, (data == Data::Sign64) as i64);
                    let status = self.emit_helper_call(
                        HelperSig::R6,
                        jit_ldp_slow as *const () as usize,
                        &[
                            self.cpu_ptr,
                            self.board_ptr,
                            va_k,
                            size_user_v,
                            sign_v,
                            out_ptr,
                        ],
                    );
                    self.emit_fault_check(status, pos_k, ok_blk);
                    self.b.switch_to_block(ok_blk);
                    let r1 = self.b.ins().stack_load(I64, I64, slot, 0);
                    let r2 = self.b.ins().stack_load(I64, I64, slot, 8);
                    self.set_reg(rt, r1);
                    self.set_reg(rt2, r2);
                }
            }
            MemRunOp::Store { size, vector, rt } => {
                let size_v = self.b.ins().iconst(I64, 1i64 << size);
                let status = if vector {
                    self.flush_vec(rt);
                    let rt_v = self.b.ins().iconst(I64, rt as i64);
                    self.emit_helper_call(
                        HelperSig::R6,
                        jit_vstore_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_v, rt_v, user_v],
                    )
                } else {
                    let val = self.get_reg(rt);
                    self.emit_helper_call(
                        HelperSig::R6,
                        jit_store_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_v, val, user_v],
                    )
                };
                self.emit_store_slow_epilogue(status, wb_k, pos_k, ok_blk);
                self.b.switch_to_block(ok_blk);
            }
            MemRunOp::StorePair {
                size,
                vector,
                rt,
                rt2,
            } => {
                let size_user_v = self
                    .b
                    .ins()
                    .iconst(I64, (size as i64) | ((user as i64) << 8));
                let status = if vector {
                    self.flush_vec(rt);
                    if rt2 != rt {
                        self.flush_vec(rt2);
                    }
                    let rt_v = self.b.ins().iconst(I64, rt as i64);
                    let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
                    self.emit_helper_call(
                        HelperSig::R6,
                        jit_vstp_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_user_v, rt_v, rt2_v],
                    )
                } else {
                    let v1 = self.get_reg(rt);
                    let v2 = self.get_reg(rt2);
                    self.emit_helper_call(
                        HelperSig::R6,
                        jit_stp_slow as *const () as usize,
                        &[self.cpu_ptr, self.board_ptr, va_k, size_user_v, v1, v2],
                    )
                };
                self.emit_store_slow_epilogue(status, wb_k, pos_k, ok_blk);
                self.b.switch_to_block(ok_blk);
            }
        }
        if let Some((rn, wb)) = wb_k {
            self.set_reg_sp(rn, wb);
        }
    }

    pub(super) fn emit_load_value(
        &mut self,
        va: Value,
        size: u8,
        data: Data,
        user: bool,
        pos: InsnPos,
    ) -> Value {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, bytes, Access::Read, user, hit_blk, miss_blk);

        // Fast path: direct x86 load from host RAM pointer.
        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let raw = self.emit_host_load_scalar(host, 0, size);
        self.b.ins().jump(merge_blk, &[raw.into()]);

        // Cold path: invoke `jit_load_slow`; on fault jump directly to shared exit.
        self.b.switch_to_block(miss_blk);
        let slot = self.out_slot();
        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
        let size_v = self.b.ins().iconst(I64, bytes);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_load_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, user_v, out_ptr],
        );
        let ok_slow = self.b.create_block();
        self.emit_fault_check(status, pos, ok_slow);

        self.b.switch_to_block(ok_slow);
        let loaded_slow = self.b.ins().stack_load(I64, I64, slot, 0);
        self.b.ins().jump(merge_blk, &[loaded_slow.into()]);

        self.b.switch_to_block(merge_blk);
        let loaded = self.b.block_params(merge_blk)[0];
        self.emit_extend_loaded(loaded, size, data)
    }

    pub(super) fn emit_store_value(
        &mut self,
        va: Value,
        size: u8,
        value: Value,
        user: bool,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, bytes, Access::Write, user, hit_blk, miss_blk);

        // Fast path: direct x86 store to host RAM pointer.
        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        self.emit_host_store_scalar(host, 0, size, value);
        self.b.ins().jump(merge_blk, &[]);

        // Cold path: invoke `jit_store_slow`, handle fault or SMC via shared exit.
        self.b.switch_to_block(miss_blk);
        let size_v = self.b.ins().iconst(I64, bytes);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_store_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, value, user_v],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    pub(super) fn emit_store_slow_epilogue(
        &mut self,
        status: Value,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
        merge_blk: Block,
    ) {
        let is_ok = self.b.ins().icmp_imm_s(IntCC::Equal, status, 0);
        let non_ok_blk = self.b.create_block();
        self.b.set_cold_block(non_ok_blk);
        self.b.ins().brif(is_ok, merge_blk, &[], non_ok_blk, &[]);

        self.b.switch_to_block(non_ok_blk);
        let saved_sp_aligned = self.sp_aligned_known;
        self.materialize_pending_into_nzcv();
        let is_smc = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
        let fault_pc = self.insn_pc(pos.idx);
        let next_pc = self.insn_pc(pos.idx + 1);
        let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
        let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
        let cont_code = self.b.ins().iconst(I64, EXIT_CONTINUE as i64);
        if let Some((rn, wb)) = writeback {
            let smc_blk = self.b.create_block();
            self.b.set_cold_block(smc_blk);
            self.b.ins().brif(
                is_smc,
                smc_blk,
                &[],
                self.exit_blk,
                &[fault_pc.into(), extra.into(), fault_code.into()],
            );
            self.b.switch_to_block(smc_blk);
            self.set_reg_sp(rn, wb);
            self.b.ins().jump(
                self.exit_blk,
                &[next_pc.into(), extra.into(), cont_code.into()],
            );
        } else {
            let pc = self.b.ins().select(is_smc, next_pc, fault_pc);
            let code = self.b.ins().select(is_smc, cont_code, fault_code);
            self.b
                .ins()
                .jump(self.exit_blk, &[pc.into(), extra.into(), code.into()]);
        }
        self.sp_aligned_known = saved_sp_aligned;
    }

    /// Handles a helper returning `STATUS_OK`, `STATUS_SMC`, or `STATUS_FAULT`
    /// where `commit` writes back the helper's architectural result registers
    /// (run on both the SMC-exit path and the normal `ok_blk` path).
    fn emit_status_with_commit(
        &mut self,
        status: Value,
        pos: InsnPos,
        mut commit: impl FnMut(&mut Self),
    ) {
        let is_ok = self.b.ins().icmp_imm_s(IntCC::Equal, status, 0);
        let ok_blk = self.b.create_block();
        let non_ok_blk = self.b.create_block();
        self.b.set_cold_block(non_ok_blk);
        self.b.ins().brif(is_ok, ok_blk, &[], non_ok_blk, &[]);

        self.b.switch_to_block(non_ok_blk);
        let saved_pf = self.pending_flags;
        self.flush_pending_flags();
        let is_smc = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
        let fault_pc = self.insn_pc(pos.idx);
        let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
        let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
        let smc_blk = self.b.create_block();
        self.b.set_cold_block(smc_blk);
        self.b.ins().brif(
            is_smc,
            smc_blk,
            &[],
            self.exit_blk,
            &[fault_pc.into(), extra.into(), fault_code.into()],
        );
        self.b.switch_to_block(smc_blk);
        commit(self);
        let next_pc = self.insn_pc(pos.idx + 1);
        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_CONTINUE);

        self.b.switch_to_block(ok_blk);
        self.pending_flags = saved_pf;
        commit(self);
    }

    fn emit_load_pair(&mut self, va: Value, size: u8, data: Data, pos: InsnPos) -> (Value, Value) {
        let total = 2i64 << size;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I64);
        self.b.append_block_param(merge_blk, I64);
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, total, Access::Read, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let (v1, v2) = self.emit_host_load_pair(host, 0, size, data);
        self.b.ins().jump(merge_blk, &[v1.into(), v2.into()]);

        self.b.switch_to_block(miss_blk);
        let slot = self.out_slot();
        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let sign_v = self.b.ins().iconst(I64, (data == Data::Sign64) as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_ldp_slow as *const () as usize,
            &[
                self.cpu_ptr,
                self.board_ptr,
                va,
                size_user_v,
                sign_v,
                out_ptr,
            ],
        );
        let ok_slow = self.b.create_block();
        self.emit_fault_check(status, pos, ok_slow);

        self.b.switch_to_block(ok_slow);
        let r1 = self.b.ins().stack_load(I64, I64, slot, 0);
        let r2 = self.b.ins().stack_load(I64, I64, slot, 8);
        self.b.ins().jump(merge_blk, &[r1.into(), r2.into()]);

        self.b.switch_to_block(merge_blk);
        let p = self.b.block_params(merge_blk);
        (p[0], p[1])
    }

    fn emit_store_pair(
        &mut self,
        va: Value,
        size: u8,
        v1: Value,
        v2: Value,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let total = 2i64 << size;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, total, Access::Write, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        self.emit_host_store_pair(host, 0, size, v1, v2);
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(miss_blk);
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_stp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_user_v, v1, v2],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    pub(super) fn emit_vload(&mut self, va: Value, size: u8, rt: u8, user: bool, pos: InsnPos) {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let miss_ok_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(miss_blk);
        self.b.set_cold_block(miss_ok_blk);

        self.emit_tlb_probe(va, bytes, Access::Read, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let hit_val = self.emit_host_load_vec(host, 0, size);
        self.b.ins().jump(merge_blk, &[hit_val.into()]);

        self.b.switch_to_block(miss_blk);
        let size_v = self.b.ins().iconst(I64, bytes);
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vload_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, rt_v, user_v],
        );
        self.emit_fault_check(status, pos, miss_ok_blk);

        self.b.switch_to_block(miss_ok_blk);
        let mem = MemFlagsData::trusted();
        let miss_val = self
            .b
            .ins()
            .load(I8X16, mem, self.cpu_ptr, OFF_V0 + (rt as i32) * 16);
        self.b.ins().jump(merge_blk, &[miss_val.into()]);

        self.b.switch_to_block(merge_blk);
        let loaded = self.b.block_params(merge_blk)[0];
        self.set_vec(rt, loaded);
    }

    pub(super) fn emit_vstore(
        &mut self,
        va: Value,
        size: u8,
        rt: u8,
        user: bool,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let bytes = 1i64 << size;
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, bytes, Access::Write, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let vval = self.get_vec(rt);
        self.emit_host_store_vec(host, 0, size, vval);
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(miss_blk);
        self.flush_vec(rt);
        let size_v = self.b.ins().iconst(I64, bytes);
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let user_v = self.b.ins().iconst(I64, user as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vstore_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_v, rt_v, user_v],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    pub(super) fn emit_vload_pair(&mut self, va: Value, size: u8, rt: u8, rt2: u8, pos: InsnPos) {
        let total = 2i64 << size;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let miss_ok_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.append_block_param(merge_blk, I8X16);
        self.b.append_block_param(merge_blk, I8X16);
        self.b.set_cold_block(miss_blk);
        self.b.set_cold_block(miss_ok_blk);

        self.emit_tlb_probe(va, total, Access::Read, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let (h1, h2) = self.emit_host_load_vpair(host, 0, size);
        self.b.ins().jump(merge_blk, &[h1.into(), h2.into()]);

        self.b.switch_to_block(miss_blk);
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vldp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_user_v, rt_v, rt2_v],
        );
        self.emit_fault_check(status, pos, miss_ok_blk);

        self.b.switch_to_block(miss_ok_blk);
        let mem = MemFlagsData::trusted();
        let m1 = self
            .b
            .ins()
            .load(I8X16, mem, self.cpu_ptr, OFF_V0 + (rt as i32) * 16);
        let m2 = self
            .b
            .ins()
            .load(I8X16, mem, self.cpu_ptr, OFF_V0 + (rt2 as i32) * 16);
        self.b.ins().jump(merge_blk, &[m1.into(), m2.into()]);

        self.b.switch_to_block(merge_blk);
        let v1 = self.b.block_params(merge_blk)[0];
        let v2 = self.b.block_params(merge_blk)[1];
        self.set_vec(rt, v1);
        self.set_vec(rt2, v2);
    }

    pub(super) fn emit_vstore_pair(
        &mut self,
        va: Value,
        size: u8,
        rt: u8,
        rt2: u8,
        writeback: Option<(u8, Value)>,
        pos: InsnPos,
    ) {
        let total = 2i64 << size;
        let user = self.user();
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        let miss_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.set_cold_block(miss_blk);

        self.emit_tlb_probe(va, total, Access::Write, user, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let v1 = self.get_vec(rt);
        let v2 = self.get_vec(rt2);
        self.emit_host_store_vpair(host, 0, size, v1, v2);
        self.b.ins().jump(merge_blk, &[]);

        self.b.switch_to_block(miss_blk);
        self.flush_vec(rt);
        if rt2 != rt {
            self.flush_vec(rt2);
        }
        let size_user_v = self
            .b
            .ins()
            .iconst(I64, (size as i64) | ((user as i64) << 8));
        let rt_v = self.b.ins().iconst(I64, rt as i64);
        let rt2_v = self.b.ins().iconst(I64, rt2 as i64);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_vstp_slow as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, size_user_v, rt_v, rt2_v],
        );
        self.emit_store_slow_epilogue(status, writeback, pos, merge_blk);

        self.b.switch_to_block(merge_blk);
        if let Some((rn, wb)) = writeback {
            self.set_reg_sp(rn, wb);
        }
    }

    /// Emits a full x86-64 Store-Load barrier (`lock add dword ptr [rsp + disp], 0`)
    /// against this vCPU's private L1d-hot stack slot, avoiding `mfence`'s full
    /// pipeline serialization stall while draining the store buffer for ARMv8
    /// `DMB SY`, `DSB`, and RCsc `STLR`.
    pub(super) fn emit_store_load_fence(&mut self) {
        let slot = self.out_slot();
        let addr = self.b.ins().stack_addr(I64, slot, 0);
        let zero = self.b.ins().iconst(I32, 0);
        let _ = self
            .b
            .ins()
            .atomic_rmw(I32, MemFlagsData::trusted(), AtomicRmwOp::Add, addr, zero);
    }

    /// Emits an inline TLB/code-epoch staleness check (with optional full
    /// Store-Load fence and `pending_tlb_ack` check). On mismatch, calls
    /// `jit_sync_tlb` and exits cleanly past the instruction.
    pub(super) fn emit_sync_epochs(
        &mut self,
        idx: usize,
        pos: InsnPos,
        emit_fence: bool,
        check_pending: bool,
    ) {
        let mem = MemFlagsData::trusted();
        if emit_fence {
            self.emit_store_load_fence();
        }
        let local_tlb = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_CPU_TLB_EPOCH);
        let global_tlb = self
            .b
            .ins()
            .load(I64, mem, self.board_ptr, OFF_BOARD_TLB_EPOCH);
        let tlb_stale = self.b.ins().icmp(IntCC::NotEqual, local_tlb, global_tlb);
        let local_code = self
            .b
            .ins()
            .load(I64, mem, self.cpu_ptr, OFF_CPU_CODE_EPOCH);
        let code_ptr = self
            .b
            .ins()
            .load(I64, mem, self.cpu_ptr, OFF_RAM_CODE_EPOCH_PTR);
        let global_code = self.b.ins().load(I64, mem, code_ptr, 0);
        let code_stale = self.b.ins().icmp(IntCC::NotEqual, local_code, global_code);
        let mut stale = self.b.ins().bor(tlb_stale, code_stale);
        if check_pending {
            let pending = self
                .b
                .ins()
                .load(I64, mem, self.cpu_ptr, OFF_CPU_PENDING_TLB_ACK);
            let has_pending = self.b.ins().icmp_imm_s(IntCC::NotEqual, pending, 0);
            stale = self.b.ins().bor(stale, has_pending);
        }
        let sync_blk = self.b.create_block();
        let cont_blk = self.b.create_block();
        self.b.set_cold_block(sync_blk);
        self.b.ins().brif(stale, sync_blk, &[], cont_blk, &[]);
        self.b.switch_to_block(sync_blk);
        self.emit_helper_void(
            HelperSig::V2,
            jit_sync_tlb as *const () as usize,
            &[self.cpu_ptr, self.board_ptr],
        );
        let next_pc = self.insn_pc(idx + 1);
        self.emit_exit(next_pc, pos.retired_before + 1, EXIT_CONTINUE);
        self.b.switch_to_block(cont_blk);
    }

    /// Lowers `Load`, `Store`, `LoadPair`, and `StorePair`.
    pub(super) fn lift_mem_insn(&mut self, insn: Insn, pos: InsnPos) {
        match insn {
            Insn::Load {
                size,
                data,
                rt,
                rn,
                address,
                unprivileged,
            } => {
                let (va, writeback) = self.emit_address(rn, address, pos);
                let user = self.user() || unprivileged;
                if data == Data::Vector {
                    self.emit_vload(va, size, rt, user, pos);
                } else {
                    let value = self.emit_load_value(va, size, data, user, pos);
                    self.set_reg(rt, value);
                }
                if let Some(wb) = writeback {
                    self.set_reg_sp(rn, wb);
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
                let (va, writeback) = self.emit_address(rn, address, pos);
                let user = self.user() || unprivileged;
                let wb_pair = writeback.map(|wb| (rn, wb));
                if vector {
                    self.emit_vstore(va, size, rt, user, wb_pair, pos);
                } else {
                    let value = self.get_reg(rt);
                    self.emit_store_value(va, size, value, user, wb_pair, pos);
                }
            }
            Insn::LoadPair {
                size,
                data,
                rt,
                rt2,
                rn,
                offset,
                index,
            } => {
                let (va, writeback) =
                    self.emit_address(rn, Address::Immediate { offset, index }, pos);
                if data == Data::Vector {
                    self.emit_vload_pair(va, size, rt, rt2, pos);
                } else {
                    let (v1, v2) = self.emit_load_pair(va, size, data, pos);
                    self.set_reg(rt, v1);
                    self.set_reg(rt2, v2);
                }
                if let Some(wb) = writeback {
                    let keep_sp_align = self.sp_aligned_known && rn == 31 && (offset & 15 == 0);
                    self.set_reg_sp(rn, wb);
                    if keep_sp_align {
                        self.sp_aligned_known = true;
                    }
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
                let (va, writeback) =
                    self.emit_address(rn, Address::Immediate { offset, index }, pos);
                let keep_sp_align =
                    self.sp_aligned_known && rn == 31 && writeback.is_some() && (offset & 15 == 0);
                let wb_pair = writeback.map(|wb| (rn, wb));
                if vector {
                    self.emit_vstore_pair(va, size, rt, rt2, wb_pair, pos);
                } else {
                    let v1 = self.get_reg(rt);
                    let v2 = self.get_reg(rt2);
                    self.emit_store_pair(va, size, v1, v2, wb_pair, pos);
                }
                if keep_sp_align {
                    self.sp_aligned_known = true;
                }
            }
            _ => unreachable!("non-memory instruction in lift_mem_insn"),
        }
    }

    /// Enters the Dekker-synchronized LSE inline fast path: checks alignment,
    /// probes the write TLB, advertises wildcard occupancy on `lse_slot`, and
    /// verifies no vCPU holds an LL/SC exclusive reservation. Leaves the
    /// builder positioned in the verified fast-path block.
    fn emit_lse_enter(&mut self, va: Value, size: u8, miss_blk: Block) -> LseGuard {
        let hit_blk = self.b.create_block();
        self.b.append_block_param(hit_blk, I64);
        self.emit_aligned_probe(va, size, Access::Write, hit_blk, miss_blk);

        self.b.switch_to_block(hit_blk);
        let host = self.b.block_params(hit_blk)[0];
        let mem = MemFlagsData::trusted();
        let lse_slot = self.b.ins().load(I64, mem, self.cpu_ptr, OFF_LSE_SLOT);
        let has_slot = self.b.ins().icmp_imm_s(IntCC::NotEqual, lse_slot, 0);
        let enter_blk = self.b.create_block();
        let check_blk = self.b.create_block();
        self.b.ins().brif(has_slot, enter_blk, &[], check_blk, &[]);

        self.b.switch_to_block(enter_blk);
        let wild = self.b.ins().iconst(I64, -1);
        let _ = self
            .b
            .ins()
            .atomic_rmw(I64, mem, AtomicRmwOp::Xchg, lse_slot, wild);
        self.b.ins().jump(check_blk, &[]);

        self.b.switch_to_block(check_blk);
        let excl_ptr = self
            .b
            .ins()
            .load(I64, mem, self.cpu_ptr, OFF_EXCL_ACTIVE_PTR);
        let excl_active = self.b.ins().load(I64, mem, excl_ptr, 0);
        let no_excl = self.b.ins().icmp_imm_s(IntCC::Equal, excl_active, 0);
        let fast_blk = self.b.create_block();
        let clear_miss_blk = self.b.create_block();
        self.b.set_cold_block(clear_miss_blk);
        self.b
            .ins()
            .brif(no_excl, fast_blk, &[], clear_miss_blk, &[]);

        self.b.switch_to_block(clear_miss_blk);
        let clear_store_blk = self.b.create_block();
        self.b.set_cold_block(clear_store_blk);
        self.b
            .ins()
            .brif(has_slot, clear_store_blk, &[], miss_blk, &[]);
        self.b.switch_to_block(clear_store_blk);
        let zero64 = self.b.ins().iconst(I64, 0);
        self.b.ins().store(mem, zero64, lse_slot, 0);
        self.b.ins().jump(miss_blk, &[]);

        self.b.switch_to_block(fast_blk);
        LseGuard {
            host,
            lse_slot,
            has_slot,
        }
    }

    /// Clears the per-vCPU LSE Dekker slot after a fast-path `LOCK` instruction.
    fn emit_lse_exit(&mut self, guard: LseGuard) {
        let mem = MemFlagsData::trusted();
        let exit_slot_blk = self.b.create_block();
        let fast_done_blk = self.b.create_block();
        self.b
            .ins()
            .brif(guard.has_slot, exit_slot_blk, &[], fast_done_blk, &[]);
        self.b.switch_to_block(exit_slot_blk);
        let zero64 = self.b.ins().iconst(I64, 0);
        self.b.ins().store(mem, zero64, guard.lse_slot, 0);
        self.b.ins().jump(fast_done_blk, &[]);
        self.b.switch_to_block(fast_done_blk);
    }

    fn emit_cas_slow(&mut self, spec: CasSlow, pos: InsnPos) {
        let slot = self.out_slot();
        self.b.ins().stack_store(I64, spec.exp0, slot, 0);
        self.b.ins().stack_store(I64, spec.new0, slot, 16);
        if spec.pair {
            let exp1 = self.get_reg(spec.rs + 1);
            let new1 = self.get_reg(spec.rt + 1);
            self.b.ins().stack_store(I64, exp1, slot, 8);
            self.b.ins().stack_store(I64, new1, slot, 24);
        }
        let exp_ptr = self.b.ins().stack_addr(I64, slot, 0);
        let new_ptr = self.b.ins().stack_addr(I64, slot, 16);
        let packed = (spec.size as i64) | ((spec.pair as i64) << 8);
        let packed_v = self.b.ins().iconst(I64, packed);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_cas as *const () as usize,
            &[
                self.cpu_ptr,
                self.board_ptr,
                spec.va,
                packed_v,
                exp_ptr,
                new_ptr,
            ],
        );
        self.emit_status_with_commit(status, pos, |this| {
            let old0 = this.b.ins().stack_load(I64, I64, slot, 0);
            this.set_reg(spec.rs, old0);
            if spec.pair {
                let old1 = this.b.ins().stack_load(I64, I64, slot, 8);
                this.set_reg(spec.rs + 1, old1);
            }
        });
    }

    fn emit_atomic_rmw_slow(
        &mut self,
        va: Value,
        size: u8,
        op: AtomicOp,
        operand: Value,
        rt: u8,
        pos: InsnPos,
    ) {
        let slot = self.out_slot();
        let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
        let packed = (size as i64) | ((atomic_op_code(op) as i64) << 8);
        let packed_v = self.b.ins().iconst(I64, packed);
        let status = self.emit_helper_call(
            HelperSig::R6,
            jit_atomic_rmw as *const () as usize,
            &[self.cpu_ptr, self.board_ptr, va, packed_v, operand, out_ptr],
        );
        self.emit_status_with_commit(status, pos, |this| {
            let old = this.b.ins().stack_load(I64, I64, slot, 0);
            this.set_reg(rt, old);
        });
    }

    /// Lowers `Clrex`, `LoadExclusive`, `StoreExclusive`, `Cas`, and `Atomic`.
    pub(super) fn lift_atomic_insn(&mut self, insn: Insn, pos: InsnPos, insns: &[Insn; 1024]) {
        match insn {
            Insn::Clrex => {
                self.emit_helper_void(
                    HelperSig::V1,
                    jit_clrex as *const () as usize,
                    &[self.cpu_ptr],
                );
            }
            Insn::LoadExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => {
                let va = self.emit_base(rn, pos);
                let hit_blk = self.b.create_block();
                self.b.append_block_param(hit_blk, I64);
                let miss_blk = self.b.create_block();
                self.b.set_cold_block(miss_blk);
                let merge_blk = self.b.create_block();
                self.b.append_block_param(merge_blk, I64);

                self.emit_aligned_probe(va, size, Access::Read, hit_blk, miss_blk);

                self.b.switch_to_block(hit_blk);
                let host = self.b.block_params(hit_blk)[0];
                let raw = self.emit_host_load_scalar(host, 0, size);
                self.b.ins().jump(merge_blk, &[raw.into()]);

                self.b.switch_to_block(miss_blk);
                let slot = self.out_slot();
                let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                let packed_v = self.b.ins().iconst(I64, size as i64);
                let status = self.emit_helper_call(
                    HelperSig::R5,
                    jit_ldxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, out_ptr],
                );
                let ok_slow = self.b.create_block();
                self.emit_fault_check(status, pos, ok_slow);
                self.b.switch_to_block(ok_slow);
                let slow_val = self.b.ins().stack_load(I64, I64, slot, 0);
                self.b.ins().jump(merge_blk, &[slow_val.into()]);

                self.b.switch_to_block(merge_blk);
                let val = self.b.block_params(merge_blk)[0];
                self.set_reg(rt, val);
            }
            Insn::LoadExclusive {
                size,
                pair,
                exclusive,
                rt,
                rt2,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let slot = self.out_slot();
                let out_ptr = self.b.ins().stack_addr(I64, slot, 0);
                let packed = (size as i64) | ((pair as i64) << 8) | ((exclusive as i64) << 16);
                let packed_v = self.b.ins().iconst(I64, packed);
                let status = self.emit_helper_call(
                    HelperSig::R5,
                    jit_ldxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, out_ptr],
                );
                let ok_blk = self.b.create_block();
                self.emit_fault_check(status, pos, ok_blk);
                self.b.switch_to_block(ok_blk);
                let v1 = self.b.ins().stack_load(I64, I64, slot, 0);
                self.set_reg(rt, v1);
                if pair {
                    let v2 = self.b.ins().stack_load(I64, I64, slot, 8);
                    self.set_reg(rt2, v2);
                }
            }
            Insn::StoreExclusive {
                size,
                pair: false,
                exclusive: false,
                rt,
                rn,
                ..
            } => {
                let va = self.emit_base(rn, pos);
                let v1 = self.get_reg(rt);
                let hit_blk = self.b.create_block();
                self.b.append_block_param(hit_blk, I64);
                let miss_blk = self.b.create_block();
                self.b.set_cold_block(miss_blk);
                let merge_blk = self.b.create_block();

                self.emit_aligned_probe(va, size, Access::Write, hit_blk, miss_blk);

                self.b.switch_to_block(hit_blk);
                let host = self.b.block_params(hit_blk)[0];
                self.emit_host_store_scalar(host, 0, size, v1);
                // Preserve ARMv8 RCsc ordering between STLR and subsequent LDAR
                // unless an upcoming `DMB SY`/`DSB` in this same basic block
                // unconditionally absorbs the Store-Load fence before any load.
                let absorbed = fence_absorbed_ahead(insns, pos.idx + 1, self.blk_end);
                if !absorbed {
                    self.emit_store_load_fence();
                }
                self.b.ins().jump(merge_blk, &[]);

                self.b.switch_to_block(miss_blk);
                let packed_v = self.b.ins().iconst(I64, size as i64);
                let zero = self.b.ins().iconst(I64, 0);
                let status = self.emit_helper_call(
                    HelperSig::R6,
                    jit_stxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, v1, zero],
                );
                self.emit_store_slow_epilogue(status, None, pos, merge_blk);

                self.b.switch_to_block(merge_blk);
                self.store_buf_clean = !absorbed;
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
                let va = self.emit_base(rn, pos);
                let v1 = self.get_reg(rt);
                let v2 = if pair {
                    self.get_reg(rt2)
                } else {
                    self.b.ins().iconst(I64, 0)
                };
                let packed = (size as i64) | ((pair as i64) << 8) | ((exclusive as i64) << 16);
                let packed_v = self.b.ins().iconst(I64, packed);
                let status = self.emit_helper_call(
                    HelperSig::R6,
                    jit_stxr as *const () as usize,
                    &[self.cpu_ptr, self.board_ptr, va, packed_v, v1, v2],
                );
                let ok_blk = self.b.create_block();
                let non_ok_blk = self.b.create_block();
                self.b.set_cold_block(non_ok_blk);
                let zero = self.b.ins().iconst(I64, 0);
                let is_ok = self.b.ins().icmp(IntCC::Equal, status, zero);
                if exclusive {
                    self.b.append_block_param(ok_blk, I64);
                    self.b
                        .ins()
                        .brif(is_ok, ok_blk, &[zero.into()], non_ok_blk, &[]);
                } else {
                    self.b.ins().brif(is_ok, ok_blk, &[], non_ok_blk, &[]);
                }

                self.b.switch_to_block(non_ok_blk);
                let fault_pc = self.insn_pc(pos.idx);
                let next_pc = self.insn_pc(pos.idx + 1);
                let extra = self.b.ins().iconst(I64, pos.retired_before + 1);
                let fault_code = self.b.ins().iconst(I64, EXIT_FAULT as i64);
                let cont_code = self.b.ins().iconst(I64, EXIT_CONTINUE as i64);
                if exclusive {
                    let is_fail =
                        self.b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, status, STATUS_EXCL_FAIL as i64);
                    let one = self.b.ins().iconst(I64, 1);
                    let fault_or_smc = self.b.create_block();
                    self.b.set_cold_block(fault_or_smc);
                    self.b
                        .ins()
                        .brif(is_fail, ok_blk, &[one.into()], fault_or_smc, &[]);
                    self.b.switch_to_block(fault_or_smc);
                    self.materialize_pending_into_nzcv();
                    let is_smc = self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
                    let smc_blk = self.b.create_block();
                    self.b.set_cold_block(smc_blk);
                    self.b.ins().brif(
                        is_smc,
                        smc_blk,
                        &[],
                        self.exit_blk,
                        &[fault_pc.into(), extra.into(), fault_code.into()],
                    );
                    self.b.switch_to_block(smc_blk);
                    self.set_reg(rs, zero);
                    self.b.ins().jump(
                        self.exit_blk,
                        &[next_pc.into(), extra.into(), cont_code.into()],
                    );
                } else {
                    self.materialize_pending_into_nzcv();
                    let is_smc = self
                        .b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, status, STATUS_SMC as i64);
                    let pc = self.b.ins().select(is_smc, next_pc, fault_pc);
                    let code = self.b.ins().select(is_smc, cont_code, fault_code);
                    self.b
                        .ins()
                        .jump(self.exit_blk, &[pc.into(), extra.into(), code.into()]);
                }

                self.b.switch_to_block(ok_blk);
                if exclusive {
                    let rs_val = self.b.block_params(ok_blk)[0];
                    self.set_reg(rs, rs_val);
                }
            }
            Insn::Cas {
                size,
                pair,
                rs,
                rt,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let exp0 = self.get_reg(rs);
                let new0 = self.get_reg(rt);
                let slow_spec = CasSlow {
                    va,
                    exp0,
                    new0,
                    size,
                    pair,
                    rs,
                    rt,
                };
                if !pair && !self.shadow {
                    let miss_blk = self.b.create_block();
                    self.b.set_cold_block(miss_blk);
                    let merge_blk = self.b.create_block();

                    let guard = self.emit_lse_enter(va, size, miss_blk);
                    let mem = MemFlagsData::trusted();
                    let old_val = match size {
                        0 => {
                            let e = self.b.ins().ireduce(I8, exp0);
                            let n = self.b.ins().ireduce(I8, new0);
                            let o = self.b.ins().atomic_cas(mem, guard.host, e, n);
                            self.b.ins().uextend(I64, o)
                        }
                        1 => {
                            let e = self.b.ins().ireduce(I16, exp0);
                            let n = self.b.ins().ireduce(I16, new0);
                            let o = self.b.ins().atomic_cas(mem, guard.host, e, n);
                            self.b.ins().uextend(I64, o)
                        }
                        2 => {
                            let e = self.b.ins().ireduce(I32, exp0);
                            let n = self.b.ins().ireduce(I32, new0);
                            let o = self.b.ins().atomic_cas(mem, guard.host, e, n);
                            self.b.ins().uextend(I64, o)
                        }
                        _ => self.b.ins().atomic_cas(mem, guard.host, exp0, new0),
                    };
                    self.emit_lse_exit(guard);
                    self.set_reg(rs, old_val);
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(miss_blk);
                    self.emit_cas_slow(slow_spec, pos);
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(merge_blk);
                } else {
                    self.emit_cas_slow(slow_spec, pos);
                }
            }
            Insn::Atomic {
                size,
                op,
                rs,
                rt,
                rn,
            } => {
                let va = self.emit_base(rn, pos);
                let operand = self.get_reg(rs);
                let rmw_op = match op {
                    AtomicOp::Add => Some(AtomicRmwOp::Add),
                    AtomicOp::Clr => Some(AtomicRmwOp::And),
                    AtomicOp::Eor => Some(AtomicRmwOp::Xor),
                    AtomicOp::Set => Some(AtomicRmwOp::Or),
                    AtomicOp::Swp => Some(AtomicRmwOp::Xchg),
                    _ => None,
                };
                if let Some(rmw_op) = rmw_op
                    && !self.shadow
                {
                    let miss_blk = self.b.create_block();
                    self.b.set_cold_block(miss_blk);
                    let merge_blk = self.b.create_block();

                    let guard = self.emit_lse_enter(va, size, miss_blk);
                    let mem = MemFlagsData::trusted();
                    let eff = if matches!(op, AtomicOp::Clr) {
                        self.b.ins().bnot(operand)
                    } else {
                        operand
                    };
                    let old_opt = match size {
                        0 => {
                            let v = self.b.ins().ireduce(I8, eff);
                            let o = self.b.ins().atomic_rmw(I8, mem, rmw_op, guard.host, v);
                            (rt < 31).then(|| self.b.ins().uextend(I64, o))
                        }
                        1 => {
                            let v = self.b.ins().ireduce(I16, eff);
                            let o = self.b.ins().atomic_rmw(I16, mem, rmw_op, guard.host, v);
                            (rt < 31).then(|| self.b.ins().uextend(I64, o))
                        }
                        2 => {
                            let v = self.b.ins().ireduce(I32, eff);
                            let o = self.b.ins().atomic_rmw(I32, mem, rmw_op, guard.host, v);
                            (rt < 31).then(|| self.b.ins().uextend(I64, o))
                        }
                        _ => {
                            let o = self.b.ins().atomic_rmw(I64, mem, rmw_op, guard.host, eff);
                            (rt < 31).then_some(o)
                        }
                    };
                    self.emit_lse_exit(guard);
                    if let Some(old_val) = old_opt {
                        self.set_reg(rt, old_val);
                    }
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(miss_blk);
                    self.emit_atomic_rmw_slow(va, size, op, operand, rt, pos);
                    self.b.ins().jump(merge_blk, &[]);

                    self.b.switch_to_block(merge_blk);
                } else {
                    self.emit_atomic_rmw_slow(va, size, op, operand, rt, pos);
                }
            }
            _ => unreachable!("non-atomic instruction in lift_atomic_insn"),
        }
    }
}
