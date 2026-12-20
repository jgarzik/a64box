# Design

a64box emulates a complete AArch64 machine on x86-64 Linux. This document
gives the architecture top-down: the constraints, the layers, and for each
layer what exists and what it is designed to become.
[doc/roadmap.md](doc/roadmap.md) orders the remaining work.

## Constraints

- **One host.** x86-64-v3 Linux (AVX, AVX2, BMI1/2, F16C, FMA, LZCNT, MOVBE,
  POPCNT, SSE4.2, CMPXCHG16B) is the baseline host, permanently. The build
  enables `-C target-cpu=x86-64-v3` in `.cargo/config.toml` and fails on
  non-Linux/non-x86-64 targets. An assembly check in `.preinit_array`
  (`host.rs`) refuses an older CPU before any compiled Rust code runs.
- **Unmodified guests.** Stock kernels, firmware and distributions run
  without patches. The board follows QEMU's `virt` machine.
- **Correctness first.** No optimization drops a semantic obligation. A
  fast path that is unsafe or architecturally wrong is rejected even when
  it wins a benchmark.
- **SMP.** Runs 1 to 64 concurrent vCPUs (one host thread per vCPU)
  with lock-free shared guest RAM, fine-grained device locks and
  coordinated cross-vCPU invalidation.
- **Bounded resources.** Guests run for months. Every cache and queue has
  a hard limit.
- **Rust runtime.** Semantics, devices and translation use Rust. CI
  rejects C and C++ sources and native-build crates. Host tooling uses
  Python 3. Guest probes use AArch64 assembly.
- **Cohesive modules.** The crate splits only where an interface proves
  useful.

## Layers

```text
        unmodified AArch64 OS and applications
                        |
  CPU core: decode, state, exceptions, system registers    [exists]
                        |
         +--------------+---------------+
         |                              |
  interpreter [exists]         native translation (T1 x86-64, T2 Cranelift) [exists]
         |                     W^X code cache, tail chaining, recovery
         +--------------+---------------+
                        |
  guest memory: software TLB [exists]
                KVM shadow tables [optional]
                        |
  board: GICv2/GICv3, timers, PL011, PL031, PSCI, VirtIO-MMIO, PCI Express
         (blk raw/qcow2 via io_uring, net user/tap, rng), firmware flash [exists]
                        |
                x86-64-v3 Linux host
```

The CPU core and device model are shared by every execution path. The optional KVM
environment reuses both native emitters and the ARM stage-one walker.

## Boot

The loader owns one private, anonymous mapping for guest RAM at
`0x4000_0000` (advised `MADV_HUGEPAGE` for mappings `>= 2 MiB`). It validates the Image header and places the kernel,
initramfs and device tree in disjoint ranges: the kernel at its requested
offset, the initramfs at the next 2 MiB boundary and the tree in the last
2 MiB. Range arithmetic is checked, so oversized or wrapping inputs fail
before any guest byte runs.

The loader separates kernel inspection and layout from copying bytes to
RAM. The `dumpdtb` machine property uses the same layout and tree builder
before any vCPU, debugger, console or device backend starts.

Every launch reads fresh host entropy for `rng-seed` and `kaslr-seed`.
Execution follows the
[arm64 boot protocol](https://docs.kernel.org/arch/arm64/booting.html):
EL1, MMU off, tree address in `x0`.

With firmware (`-bios` or `if=pflash`) the boot CPU instead starts at address
0, in a 64 MiB ROM, and the tree sits at the start of RAM where firmware for
QEMU's `virt` machine looks for it. The ROM extends the RAM mapping and shares
its page numbering, so firmware runs through the TLB, the decode cache and the
JIT like any other code. Only the read and fetch paths resolve ROM addresses.
Writes, DMA and the KVM accelerator never get a pointer to it.

A second 64 MiB bank (`dev/pflash.rs`) holds firmware variables behind the
Intel flash command set. It is a device, so every access to it dispatches to
the board. Changes go through to the image file at once. There is no `fw_cfg`,
and firmware describes the machine to the guest by device tree; ACPI
compatibility is planned future work ([doc/roadmap.md](doc/roadmap.md)).

## CPU core

The core implements A64 at EL0 and EL1 for 1 to 64 processing elements and
supports two selectable virtual CPU profiles: `cortex-a57` (default,
ARMv8.0 with FP, AdvSIMD and CRC32) and `neoverse-n1` (adds ARMv8.1 LSE
atomics, `FEAT_PAN` with selective EL1 data-TLB invalidation, and ARMv8.0
Cryptographic Extensions `AES`/`PMULL`/`SHA1`/`SHA256`).

- **Precise exceptions.** An instruction commits the PC and its register
  writeback only after every faultable operation succeeds. An access that
  crosses a page translates both pages before it writes either.
- **Hot/cold state split.** Architectural registers live in a compact,
  16-byte-aligned `#[repr(C)]` `ArchState` block (800 bytes, with
  compile-time layout assertions) separated from cold debug registers and
  telemetry, providing a fixed vCPU pointer ABI for native translation.
- **Shared decode and page cache.** The decoder follows the Arm ARM
  encoding index and turns each word into a typed operation of at most 16
  bytes (enforced at compile time), cached in a bounded 2-way
  set-associative physical-page `DecodeCache` (up to 2048 4 KiB pages,
  lazily allocated). Keying by physical page frame shares decoded kernel
  and library pages across ASID switches, and a current-page fetch cursor
  skips both TLB lookup and decode on the hot loop. Coherence is enforced
  through `Ram`'s lock-free atomic code-page bitmap and epoch counters:
  decoding a page marks it and evicts matching Write-TLB entries; CPU
  stores to marked pages, DMA writes and `IC` maintenance clear the bit
  and bump the page epoch. AdvSIMD words remain `Insn::Simd(u32)` and decode
  inside their executor so `Insn` stays within 16 bytes.
- **Three outcomes.** An unallocated encoding raises the guest's undefined
  instruction exception. An allocated encoding a64box lacks stops the
  machine with the instruction and PC. Nothing executes as a no-op. Only
  EL1 can hit such a gap: everything EL0 can reach in this profile is
  modelled, so an unknown system register access from EL0 is undefined, and
  no instruction a guest process executes can stop the machine.
- **System registers.** Registers are keyed by their packed encoding. EL0
  access rules and the EL1 trap controls apply before any side effect, and
  registers of absent extensions are undefined, matching the ID registers.
- **Floating point.** Arithmetic runs on host SSE and FMA under an `MXCSR`
  built from `FPCR`, inside one assembly block, so Rust code never sees a
  changed FP environment. Software handles what x86 defines differently:
  NaN selection and the positive default NaN, underflow detected before
  rounding, and flush-to-zero flags. Conversions, rounding, comparisons and
  estimates use integer arithmetic. The host must support FMA.
- **Host features & crypto offload.** a64box targets `x86-64-v3` as its
  baseline (verified by `host.rs` before `main`). On `neoverse-n1`,
  all 16 ARMv8.0 Crypto instructions (`AES`, `PMULL`, `SHA1`, `SHA256`) run
  through hand-coded `#[unsafe(naked)]` x86-64 hardware asm stubs
  (`AES-NI`, `PCLMULQDQ`, `SHA-NI`) selected once at JIT compile time, with
  basic-block fusion of `AESE+AESMC` (`aesenc`) and `AESD+AESIMC` (`aesdec`),
  and bit-exact pure-Rust fallbacks when an optional crypto extension is absent.
- **Exclusive monitor and LSE atomics.** Each vCPU tracks `(va, pa, size,
  value, epoch)` for `LDXR`/`LDXP` against a lock-free 4096-bucket per-16-byte
  ERG version monitor on `Ram` (matching `CTR_EL0.ERG = 2`), and validates
  `STXR`/`STXP` atomically with that granule version check plus real x86
  `LOCK CMPXCHG` / `LOCK CMPXCHG16B` (eliminating atomic-write LL/SC ABA with
  zero instrumentation on ordinary stores). Exceptions, `ERET` and `CLREX`
  clear the reservation. Under `neoverse-n1`, ARMv8.1 LSE
  `CAS`/`CASP`/`SWP`/`LD<op>`/`ST<op>` lower directly to native x86 atomic RMW
  instructions and advance the granule monitor on writes.

### CPU profiles

The target is a set of stable virtual CPU profiles tuned for emulation, not
models of physical cores. A profile is identical on every host; host
features change speed only. The profile is part of translation-cache
identity. Guests select code paths from the ID registers, so a feature is
advertised only when complete.

| Feature | Priority |
|---|---|
| A64 integer, FP and NEON; EL0/EL1; generic timer | Essential |
| 4, 16 and 64 KiB granules, LSE, CRC32, AES, SHA | Standard |
| FP16; dot product | Product target |
| Pointer authentication, BTI, SVE/SVE2, MTE | Later |
| AArch32, EL2 nested virtualization, SME | Not planned |

## Memory

Guest RAM is owned as a lock-free, `Send + Sync` shared `Arc<Ram>` accessed
exclusively via bounds-checked raw pointers (never `&[u8]`/`&mut [u8]`
references over live guest memory), preventing Rust aliasing UB against
cached TLB pointers and allowing concurrent vCPU and DMA access. A
1-bit-per-4 KiB-page atomic bitmap and monotonic epoch counters track pages
that hold cached decoded or translated code. A 4096-bucket array of
monotonic `page_epochs` pairs with the bitmap so same-page self-modifying
code that re-marks a page still invalidates earlier cached decodes and JIT
blocks.

Stage-one translation walks the guest's tables on a miss and fills a
dynamically sized direct-mapped software TLB (`#[repr(C)]`, lazily allocated
per ASID at 256 entries / 24 KiB and doubling up to 8192 entries on conflict
evictions, re-hashing live entries between JIT calls so hoisted table/mask
pointers stay valid, and shrinking oversized inactive sets back to 256 on
eviction or flush) with sparse dirty-slot tracking (a 128-entry `dirty_idx`
list plus 6-bit per-kind `dirty_kinds` mask so `clear()`, wide `flush_range()`,
`clear_el1_data()`, and `evict_write_host_page()` stay O(K) on small tables
and fall back to per-kind scans on overflow) and an exact
1-bit-per-PFN `write_pfns` bitmap so code-page Write-TLB evictions suffer
zero hash-collision false positives. Separate per-kind table pointers and
pre-shifted byte masks (`(slots - 1) << 4`, packed into a single 64-byte
cache line for EL0) make a hit a single `(va >> 8) & mask` index and tag
compare with no shift, permission check, or double indirection.

Only RAM pages enter the TLB. Device addresses always miss, which routes
every MMIO access through the board.

The TLB separates high-half (`TTBR1`) global kernel translations into a
shared table that survives context switches, alongside 32 LRU per-ASID
sets for low-half (`TTBR0`) mappings. When a guest maps non-global
(`nG=1`) high-half pages (such as Linux KPTI on Cortex-A57), the TLB
automatically switches high-half lookups to per-ASID tables so kernel and
user entries both stay warm across context switches without flushing.
`TLBI` by ASID clears one set and returns inactive sets to the head of the
recycle order; writes to `SCTLR` or `TCR` clear everything.

`TLBI` by address respects ASID scoping on `VAE1`/`VALE1` (scanning only
the matching set or shared global table unless global entries exist in
per-ASID tables) and scans all sets on `VAAE1`/`VAALE1`, ignoring the tag
byte. The walker selects a 4, 16 or 64 KiB granule independently for each
address half. The TLB and code caches keep 4 KiB slots so the JIT, code
epochs and RAM tracking share one page size. A single invalidation covers
the entire guest page or block. The TLB tracks block regions in bitmaps.
A collision can widen a flush but cannot leave a stale translation.

### Hardware-assisted translation

The Rust KVM monitor uses the Linux x86 API v12. Each vCPU has an 8 MiB
private slot with RX code, RW non-executable state and stack, and bounded
page tables outside the virtual address windows. Separate read and write
aliases cache only RAM accesses authorized by the stage-one walker. A
monitor page fault exits to the host for refill or precise recovery.

The default software MMU remains authoritative. With `-accel kvm`, each host
vCPU thread also owns one x86 KVM vCPU in the machine's internal VM. At a
poll boundary with a JIT hit, the dispatcher looks for a straight-line loop
of at most 256 instructions ending in a back edge to its entry. Only
self-contained integer operations and ordinary scalar, pair and vector
memory transfers qualify. Other regions retain normal host JIT chaining.
Synchronous debug modes also consider mid-slice JIT hits. Each private
cache holds up to 16,384 decisions and just under 2 MiB of code. It keys
on physical address, tier, JIT flags and page and instruction-cache epochs.
Recycling occurs between runs. Short first runs and excessive faults
disable the region in async mode until cache replacement.

The first memory base register selects an aligned 64 TiB ARM VA range.
For a literal load the PC-relative target selects the range.
The generated code subtracts that base and checks the entire access span
before using a low-canonical read or write alias. The walker gets the full
original VA, including any top byte. A validated RAM block can fill a
2 MiB read mapping. Writes always use 4 KiB pages and exclude tracked
code. The monitor lives in the opposite canonical half. Its page tables
are outside both ranges and unmapped in the monitor itself.

On a miss, the monitor's x86 #PF gate halts. The host either fills the
mapping and retries via IRETQ or redirects to a precise cold exit. T1
keeps a recovery label in r15. Both the faulting instruction and recovery
label must lie in the active region. T2 faults are accepted only at the
fixed read probe, which checks the alias before any side
effect and reuses its fault epilogue. A fused span fits in one page,
so a miss precedes its first effect. T0 handles MMIO, ARM aborts and
cross-page accesses at the first pending instruction. No Rust host
object or native helper pointer is needed in the VM.

A vCPU reuses its root while the translation regime, EL, window and
invalidation generation match. TLBI and code-page write eviction advance
that generation even if no software entry matched. The existing shootdown
protocol waits for other vCPUs to leave their bounded execution slices.
The next entry after invalidation rebuilds the root and reloads CR3.
PCID retention and finer invalidation remain future work.

Invariants for every mode:

- The ARM tables stay authoritative. ARM rules govern permissions, PAN,
  ASIDs, `TLBI` scope, access flags, granules and cross-vCPU coherence.
- No guest address reaches runtime state, code or privileged x86 memory.
  ARM and x86 canonical-address rules differ; tagged addresses and
  address-size faults are handled explicitly.
- A shadow miss populates and resumes. A genuine abort delivers precise
  state, `FAR` and `ESR`.
- Shadow tables are bounded and reclaimable.

## Translation

Native x86-64 translation runs alongside the interpreter (`T0`), which stays
as the semantic reference, cold-block runner and fallback for instructions
not yet lifted (rare AdvSIMD/FP forms, rare system registers and exceptions).

| Tier | Implementation |
|---|---|
| T0 | Interpreter: cold blocks, unlifted instructions, fallback, diagnostics. Exists. |
| T1 | Zero-prologue persistent-frame single-pass multi-block x86-64-v3 emitter for warm and pure-scalar hot regions, with pinned `SP`, fused same-base memory runs, shared trampolines, and selective T2 promotion. Exists. |
| T2 | Cranelift multi-block hot regions on async background workers. Exists. |

Cranelift (`cranelift-codegen` / `cranelift-frontend` / `cranelift-native`,
pure Rust) supplies register allocation and instruction selection for T2.
It does not supply ARM semantics, precise exceptions, the MMU, exclusive
monitors or a code-cache lifecycle. a64box owns those and uses Cranelift
as a compiler library, not as a JIT runtime.

Translation architecture:

- **Epoch-quiescent ping-pong W^X code cache (`WxArena`).** A bounded
  384 MiB anonymous `memfd_create` arena (or 2 MiB under
  `A64BOX_DEBUG=small-cache`) reserves `[0 .. 4096)` at its base for the
  permanent shared T1 trampoline page (so every T1 block reaches trampolines
  via 5-byte PC-relative `call rel32`/`jmp rel32` patched at publish time) and
  splits the remaining space into two equal halves, each
  mapped twice (`PROT_READ|PROT_WRITE` for publication and
  `PROT_READ|PROT_EXEC` for execution, strictly enforcing W^X with no
  `mprotect` churn). When the active half fills, the arena flips to the
  standby half and records a quiescence epoch; once all online vCPUs pass a
  quiescent point (`Cpu::poll`), the retired half is zero-cost reset and
  reused so multi-month runs stay strictly bounded in memory.
- **Shared sharded cache & async compiler pool (`JitCache`).** A 64-shard
  cache-line-padded `RwLock` map (with per-process OS-seeded hashing,
  cache-line-isolated `reclaim_epoch` and per-vCPU quiescence states) keys compiled regions by
  `(phys_addr, context_flags)` where `context_flags` captures EL (`USER`),
  `SCTLR.SA`/`SA0` (`SP_ALIGN`), `CPACR_EL1.FPEN` (`FP_ENABLED`), `SP_SEL`,
  `SCTLR_EL1.DZE` (`DZE`), CPU profile (`LSE`, `CRYPTO`), and
  `CNTKCTL_EL1.EL0VCTEN` (`EL0_VCT`). Entries carry `(page_epoch, ic_all_epoch)`
  and check `Ram::is_code_page` so SMC, DMA writes and `IC IALLU*` invalidate
  stale code immediately. Exact-tagged per-vCPU hotness counters (`T1_THRESHOLD = 16`
  for synchronous T1 compilation, promoting eligible T1 blocks to T2 after 256 hits,
  or `JIT_THRESHOLD = 64` when T1 is disabled via `A64BOX_DEBUG=not1`) prevent
  cold-block modulo collisions before handing an `Arc` of the decoded page to a
  lazily-spawned background worker pool (1–4 threads scaled to spare host cores
  beyond `vcpus`, bounded 512-job queue) without stalling the vCPU.
- **Zero-prologue persistent-frame T1 ABI & selective T2 promotion (`t1.rs`).**
  A single `enter_t1(cpu, board, entry)` trampoline saves callee-saved host
  registers once per execution slice, stores `board` in `Cpu.jit.board_ptr`,
  and pins `CPU_REG` (`r12`), `ENTRY_PC_REG` (`r14`), `COUNTDOWN_REG` (`ebx`),
  `USER_TLB_REG` (`r15`), and guest `SP` (`rbp`) across all T1 blocks (freeing
  callee-saved `r13` as a 5th guest GPR cache slot alongside `r8..r11`, while
  KVM shadow mode retains `r13` as `SHADOW_BASE_REG` with 4 slots). The GPR
  cache uses an O(N) per-block reverse liveness pass for future-aware next-use
  eviction and dead-register write bypass, lowers hot ALU/shift/bitfield/
  immediate-logic/address ops (`UXTB`/`UXTH`/`SXTB`/`SXTH`/`SXTW`, `LSL`/`LSR`/
  `ASR`, `TST` and in-place `AND`/`ORR`/`EOR`, register-offset `[rn, rm, lsl #0..3]`
  `LEA SIB`, and x86-64-v3 BMI1/BMI2 `ANDN`/`SHLX`/`SHRX`/`SARX`/`RORX`)
  directly in cached slots, moves cold `LoadMiss` sign-extension out-of-line,
  fuses `MOVZ`/`MOVN`+`MOVK` constant chains and `ADRP`/`ADR`+`ADD`/`SUB`
  address pairs, eliminates redundant `jmp` on adjacent forward block
  fall-throughs, shares countdown decrements across adjacent conditional
  fall-throughs to preserve `cmp`/`test`+`jcc` macro-fusion, inverts
  multi-block loop exits with 2-byte `jcc_short` so hot backedges fall into
  `sub ebx, N; jg`, and preserves resident GPRs across exact-fit self-loop
  backedges with out-of-line `SelfLoopExit` flushes and cold backedge yields. T1 blocks emit zero
  prologue/epilogue and zero `pc`/`countdown` memory commits across T1→T1
  `JitL1`/`RSB` chains and patched `JMP rel32` direct exits; `L1Slot::rx_off`
  and `RsbEntry::rx_off` carry `ENTRY_TIER2_BIT` (`0x8000_0000`) so T1↔T2
  transitions bridge transparently. T1 compiles up to 16 basic blocks / 256
  instructions / 8 direct exits per 4 KiB page, fuses consecutive same-base
  scalar/pair loads and stores (2–8 instructions within 4 KiB) under one inline
  TLB probe—loading/storing directly into/from cached GPR slots on the fast path
  with sequential slow-path replay and cache resynchronization—lifts hot EL1/EL0
  sysregs (`SPSR_EL1`, `ELR_EL1`, `ESR_EL1`, `FAR_EL1`, `VBAR_EL1`,
  `TTBR0/1_EL1` reads and block-terminating EL1 `MSR TTBR0/1_EL1` via
  `jit_write_ttbr`, `SP_EL0`, `CTR_EL0`, `DAIF` + `DAIFSET`/`DAIFCLR` with
  `EXIT_IRQ_YIELD`, `FPCR`/`FPSR` (when `FP_ENABLED`), and `CNTVCT_EL0`/
  `CNTPCT_EL0` plus EL1 `CNTV_CTL_EL0`/`CNTV_CVAL_EL0`/`CNTV_TVAL_EL0` via a
  compact `clock_now` trampoline), EL1 cache maintenance (`DC CVAC`/`CVAU`/
  `CIVAC` with inline Read-TLB fast path and `IC IVAU`), `DSB`/`ISB` inline
  epoch checks with a `sync_tlb` slow trampoline, `LDAR`/`STLR` with `ldar_miss`/
  `stlr_miss` slow trampolines, and inline ARMv8.1 scalar LSE atomics (`CAS`,
  `LDADD`, `SWP`, `LDCLR`, `LDSET`, `LDEOR` and `ST*`) with `lse_cas_miss`/
  `lse_rmw_miss` slow trampolines, using PC-relative trampoline calls and
  auto-`rel8` short branches for compact L1i footprint and selectively promoting to
  Cranelift T2 only when a region reaches T2-only operations (`AdvSIMD`, `FP`,
  `Crypto`, `CASP`/min-max LSE, `LL/SC`, `CLREX`, `DC ZVA`), keeping pure
  scalar kernel and user code in compact zero-prologue T1.
- **Multi-block intra-page T2 regions, SSA promotion & tail-call chaining (`lift.rs`, `simd_lift.rs`).**
  T2 regions lift up to 24 basic blocks / 384 instructions within one 4 KiB
  page using Cranelift `opt_level = "none"` (measured faster end-to-end
  than `"speed"` due to ~2× lower compile cost and less host spilling) and
  `CallConv::Tail` (with frame pointers enabled). Used GPRs (`X0..X30`),
  `SP`, `NZCV`, and vector registers (`V0..V31` as `I8X16` in host XMM
  registers) are promoted to Cranelift SSA variables with a single shared
  prologue/epilogue; deferred `NZCV` (`PendingFlags`) lowers `CMP`/`CMN`/
  `SUBS`/`ADDS`/`TST`/`ANDS` + `B.cond`/`CSEL`/`FCSEL` directly to native
  compares and skips flag packing on edges whose target overwrites `NZCV`
  before any read or fault, while `sp_aligned_known` deduplicates repeated
  `SP` alignment checks within a block. For intra-page direct
  exits beyond a region's block boundary, T1 and T2 emit 8-byte-aligned
  patchable exit slots (`PATCH_NOP8` atomically CAS-patched via `WxArena::rw`
  into `JMP rel32`, enforcing the same-half invariant `src_half == dst_half`
  so ping-pong reclamation never leaves dangling cross-half links). Each vCPU
  also keeps an inline 256-byte (16 × 16 B) L1d-resident Software Return Stack
  Buffer (`RsbEntry`, sharing `JitL1`'s `(epoch << 16) | (asid_slot << 8) |
  flags` tag) pushed on `BL`/`BLR` via a 4-byte patched return-offset slot and
  popped on `RET`, plus a 1 MiB `JitL1` (65,536 × 16-byte slots, 4 per cache
  line, XOR-hashed by `(va >> 2) ^ (va >> 18)`) for cross-page and indirect
  tail-call chaining. `JitL1` survives EL0/EL1 and KPTI/context switches via
  its ASID-slot and context-flag tag; single-page `TLBI VAE1` scans only the
  affected 1,024-slot window (plus the 16 RSB entries) guarded by a 2-hash
  4096-bit TBI-aware page Bloom filter, `TLBI ASIDE1` skips wiping `JitL1`
  on vCPUs whose TLB sets do not hold that ASID, and `IC IVAU` tracks
  `Board::synced_code_epoch` to coalesce redundant per-cache-line SMP
  `CodeSync` shootdowns while preserving exact SMC coherence.
- **Native AdvSIMD (NEON) & guarded IEEE-754 FP lifting (`simd_lift.rs`).**
  Hot integer AdvSIMD operations (bitwise/ternary select, arithmetic,
  scalar and vector saturating add/sub `SQADD`/`UQADD`/`SQSUB`/`UQSUB`,
  saturating narrows `SQXTUN`/`SQXTN`/`UQXTN` and saturating narrowing shifts
  `SQ[R]SHRUN`/`SQ[R]SHRN`/`UQ[R]SHRN` with branchless `FPSR.QC` tracking,
  halving adds `SHADD`/`UHADD`/`SRHADD`/`URHADD`, absolute difference &
  accumulate `SABD`/`UABD`/`SABA`/`UABA`/`SABDL`/`UABDL`/`SABAL`/`UABAL`,
  min/max, pairwise/long/across reductions including `SADDLP`/`UADDLP`/
  `SADALP`/`UADALP` and `SADDLV`/`UADDLV`, widening & high-narrow 3-diff
  including `ADDHN`/`RADDHN`/`SUBHN`/`RSUBHN`, immediate, rounding
  (`SRSHR`/`URSHR`/`SRSRA`/`URSRA`), and variable (`SSHL`/`USHL`) shifts,
  permutes, extracts, 1–4 register `TBL`/`TBX`, indexed multiply/MLA/MLS,
  and contiguous 1–4 register `LD1`/`ST1`/`LD1R`, 2-register interleaved
  `LD2`/`ST2`, and single-lane `LD1`/`ST1` with inline TLB-probe fast
  paths) and bit-exact scalar FP ops (`FMOV`, `FABS`, `FNEG`, `FCSEL`)
  lift unconditionally into native x86-64-v3 SSE/AVX2 Cranelift IR. Scalar
  and vector FP arithmetic, FMA, sqrt, compares, and conversions (including
  vector/scalar `SCVTF`/`UCVTF` and `FCVTZS`/`FCVTZU`) lift via guarded
  native SSE/FMA fast paths that hoist `FPCR == 0` and sticky `FPSR.IXC == 1`
  checks once per region (refreshed on `MSR FPCR`/`FPSR` and cold slow paths)
  and collapse
  arithmetic guards into a single post-op `min_normal < |res| < Inf` check
  (catching NaN/Inf/zero/overflow/before-rounding underflow), delegating any
  edge case to cold `fp::*`/`simd::execute` helpers without exiting the JIT
  block.
- **Inline software TLB, `PreserveAll` cold helpers, memory-run fusion & precise fault recovery.**
  Scalar and vector loads/stores (plus EL1 `DC CVAC`/`CVAU`/`CIVAC` and
  scalar ARMv8.1 LSE `CAS`/`LDADD`/`SWP`/`LDCLR`/`LDSET`/`LDEOR`) probe
  `Cpu.tlb` inline with a single branch checking
  page match and end-of-access page-boundary containment, falling back to cold
  helpers on TLB misses, cross-page accesses, MMIO, code-page writes, active
  `LDXR` Dekker contention, `CASP`/min-max LSE, and `LL/SC`. All 25 cold memory,
  atomic, cache-maintenance, `TTBR`, RSB, barrier, lazy-`NZCV`, and FP helpers route through
  one process-wide 4 KiB W^X `CallConv::PreserveAll` trampoline page that saves
  and restores volatile GPRs and `xmm0..xmm15` only on the cold path (returning
  status via `Cpu.jit.helper_ret`), eliminating caller-saved register spills and
  reducing callee-saved prologue/epilogue pushes across hot T2 loops. Consecutive
  same-base, same-direction `LDR`/`STR`/`LDP`/`STP` runs
  (up to 8 instructions, including pre-index prologues and post-index
  epilogues) are fused in both T1 and T2 under a single combined-span TLB probe, issuing
  direct host RAM accesses on hit and delegating sequentially to per-instruction
  slow helpers on miss so mid-run page-boundary faults, writebacks, MMIO, and
  SMC remain exact. Faulting helpers record `Cpu::pending_fault` and return a
  fault status to the shared epilogue, which materializes any deferred `NZCV`
  flags and commits exact pre-instruction architectural state before
  `handle_fault` delivers the exception — never replaying completed stores,
  MMIO or atomics.
- **Runtime diagnostics & debug flags.** Only two runtime environment
  variables exist: `A64BOX_STATS=FILE` writes per-second counters,
  30-second host-time profiles, and bounded top-N fallback opcode
  histograms (`fb_top`); `A64BOX_DEBUG` accepts a comma-separated list of
  debug/test-harness flags (`nojit`, `jit-sync`, `t1-sync`, `not1`,
  `small-cache`, `perfmap`) and fails fast on unknown or conflicting flags.

Remaining translation work:

- **Remaining AdvSIMD / FP tail.** Lift rarer AdvSIMD/FP forms (e.g.
  `LD3`/`LD4`/`ST3`/`ST4`, `FMIN`/`FMAX`) only if `fb_top`
  profiling shows material guest time spent in them
  ([doc/roadmap.md](doc/roadmap.md) §12).
- **Persistent translation cache.** Planned
  ([doc/roadmap.md](doc/roadmap.md) §10): cached translation hotness
  profiles first, then an immutable compiled-code cache with the identity
  and trust model described below.

Host features change performance, never guest-visible behaviour. Detect
them at run time and test each fallback on Intel and AMD. BMI2, LZCNT,
AVX2, FMA, AES-NI, SHA and `CMPXCHG16B` map directly onto A64 operations.
AVX-512 and APX double the register files, which matters because AArch64
has 31 general and 32 vector registers against 16 and 16.

A persistent translation cache keys on everything that shapes the code:
guest bytes, CPU profile, translation context, memory mode, compiler
version and host features. Cached entries are native code and need a trust
model beyond a hash.

## SMP

Each vCPU runs on its own host OS thread (1 to 64 vCPUs, brought
up and offlined via PSCI `CPU_ON`/`CPU_OFF`), with its own architectural
state, MMU context, software TLB, decode cache and exclusive reservation.
`Board` is `Send + Sync` with lock-free guest RAM (`Arc<Ram>`), monotonic
clock, cache-line-isolated per-vCPU IRQ-pending hints and atomic dirty
flags so steady-state polling and RAM execution take no locks. Device registers use fine-grained per-device mutexes under a strict
acyclic lock order (`device -> gic -> wake.thread`) so device state and
GIC SPI updates stay atomic.

x86-64 TSO is stronger than the ARM memory model: `DMB *LD` and `DMB *ST`
require only compiler ordering (zero emitted instructions in T1/T2), full
`DMB` (`SY`/`ISH`/`OSH`/`NSH`) emits a private-stack `LOCK ADD` Store-Load
barrier (avoiding `MFENCE` pipeline serialization) without an epoch
exit, `ISB` drains pending TLB/code epochs without a redundant Store-Load
barrier, and `DSB` emits both. Same-block CrossMapping fence coalescing in T1
and T2 absorbs `DMB SY`/`STLR` barriers ahead of a guaranteed `DMB SY`/`DSB`
and elides redundant `DMB SY`/`DSB` barriers while the store buffer remains
clean after a prior barrier or `LOCK` atomic. Non-exclusive `LDAR*`/`STLR*`
take inline alignment-checked software-TLB fast paths in T1 and T2 (with a
Store-Load barrier on `STLR*` to preserve ARMv8 RCsc ordering against
subsequent `LDAR*`). Scalar LSE atomics (`CAS`, `LDADD`, `SWP`, `LDCLR`,
`LDSET`, `LDEOR`, `ST*`) execute inline via native locked x86 instructions
(`LOCK CMPXCHG`, `LOCK XADD`, `XCHG`, `LOCK AND/OR/XOR`) in both T1 and T2,
while `CASP` (`LOCK CMPXCHG16B`), min/max LSE, and LL/SC exclusives validate
against cache-line-isolated per-16-byte-ERG monitors (`Ram::excl_monitors`)
so intervening ABA writes invalidate `STXR` with zero false sharing across
distinct 16-byte ERGs. An asymmetric Dekker fast path pairs per-ERG `holders`
bitmasks and a global `Ram::excl_active_vcpus` mask (updated only on LSE-capable
profiles and only on `None <-> Some` transitions, never on slot-to-slot `LDXR`
switches, and cleared lazily at `Cpu::poll`) with L1-private per-vCPU `lse_slot`
indicators (including wildcard `u64::MAX` for inline JIT LSE) so ARMv8.1 LSE
atomics execute without writing or spinning on `excl_monitors` whenever no vCPU
holds an `LDXR` reservation.

Inner-shareable `TLBI *IS` and `IC IALLUIS`/`IC IVAU` broadcasts push into
a lock-free 256-entry per-slot seqlock shootdown ring with a cache-line-isolated
monotonic `tlb_epoch`. Per Arm ARM D5.10.2, `TLBI *IS` queues its target epoch
and defers completion waiting until `DSB` (coalescing Linux's multi-page
`flush_tlb_range` loops into one wait), filtering low-half ASID-scoped
shootdowns against each sibling vCPU's Dekker-synchronized `active_asid` and
`low_has_global` state. Running vCPUs check `tlb_epoch` lock-free at
poll/barrier boundaries, sleeping `WFI` vCPUs re-sync on wake, and senders
drain incoming shootdowns while waiting so concurrent shootdowns never deadlock.

## Debugging

Guest kernels control software stepping, six breakpoint comparators and
four watchpoint comparators through the EL1 debug registers. These events
enter guest exception vectors independently of the host GDB server. While
`MDSCR_EL1.SS` or `MDE` is set, the vCPU runs in the interpreter. This keeps
instruction boundaries precise without embedding per-vCPU breakpoints in
shared translations. A change to monitor enable or an active watch register
flushes the local TLB. Watched data pages stay uncached even while debug
exceptions are masked, so a change of privilege or context cannot bypass
a watchpoint.

### Host GDB server

`-gdb` starts a server for GDB's remote protocol (`gdb.rs`). It never touches a
vCPU from outside. A held vCPU leaves its run loop between two instructions and
runs the debugger's requests on its own thread (`debug.rs`, `cpu/debug.rs`).
Meanwhile it counts as asleep, as in `WFI`, so other vCPUs can step or run
without waiting for its shootdown acknowledgements. The generic timer stands
still while the whole machine is halted, so a guest sees no stall.

Breakpoints are virtual addresses, so they work before the guest has page
tables. The decode cache replaces the instruction at a breakpoint's page offset
in every page with one that no JIT tier translates. All tiers then reach the
interpreter there, which compares the full PC and otherwise executes the
original instruction. Changing a breakpoint invalidates all translated code,
as `IC IALLU` does. Without breakpoints none of this costs anything, and guest
memory never shows them.

A watchpoint keeps its page out of the software TLB for data, so every access
to that page takes the slow path in every tier, as one to a device does. The
slow path compares the exact range and stops before the access, which is where
the architecture stops and where GDB expects it. Instructions with several
accesses check all of them first. Other pages keep their speed. KVM acceleration
pauses while there are watchpoints, because its tables map whole pages.

The server outlives a machine reset, and so do its breakpoints and watchpoints. A step that
resets the machine, or powers its vCPU off, is reported like any other. The new
machine then waits at its first instruction. Any other reset releases the vCPUs
that the debugger held, because they no longer exist.

## Board

The board exposes an interrupt controller, the generic timers, a PL011 console, a PL031
real-time clock that follows host time, 32 VirtIO-MMIO v2 transports, a PCI
Express root bus, and PSCI over `HVC` for SMP bring-up, power-off, and reset.
The device tree describes exactly the devices present.

The interrupt controller is a GICv2 for up to 8 vCPUs or a GICv3 for up to
64, the width of the per-vCPU bit masks. Both models (`dev/gic/`) build on
one `Bank` of 32 interrupts and differ in routing and CPU interface. GICv3
puts 16 vCPUs in each affinity cluster as QEMU does, has one security state,
and has neither LPIs nor an ITS. It delivers group 1 as IRQ. The core takes no
FIQs, so a guest that enables group 0 stops the machine.

VirtIO block, network and entropy devices attach to either transport. The PCI
transport (`dev/virtio_pci.rs`) translates its common configuration into
VirtIO-MMIO register accesses, so each device model and the virtqueue state
machine exist once. A device records why it interrupts (`Interrupts`), and the
transport turns that into a line or into MSI-X messages. It does so while
holding the device lock, because a level computed under the lock and applied
after it could overwrite a newer one.

The PCI bus (`dev/pci.rs`) is bus 0 of a generic ECAM host at QEMU's addresses
with `highmem-ecam=off`, below 4 GiB. Functions are modern-only, with no I/O
ports, expansion ROMs, bridges or hot plug. Message interrupts go through a
GICv2m frame under both GIC versions. Linux uses the frame under a GICv3
without LPIs, which spares a64box an ITS and its in-memory tables. The bus
master bit is stored but does not gate DMA.

Block and network devices run off-CPU background worker threads (`a64box-blk-N`
and `a64box-net-N`) driven by a pure-Rust Linux `io_uring` ring (`src/io_uring.rs`,
with automatic POSIX fallback only when `io_uring_setup` is denied by seccomp).
VirtIO block devices support multiqueue (`VIRTIO_BLK_F_MQ`, up to 127 queues
with matching 128-vector PCI MSI-X tables), defaulting to `num-queues=auto`
(`= smp`) with optional `workers=M` queue-to-worker fan-in (`q % M`). Block
workers spawn lazily on first queue notify so unused queues cost no host
threads, descriptors or `io_uring` rings; each worker owns an independent
`io_uring` ring and cloned file handle for lock-free raw I/O or shared-metadata
QCOW2 I/O (where allocated `COPIED` reads and in-place writes execute unlocked
in parallel while CoW allocation and refcount-then-L2 metadata flushes
serialize cleanly). VirtIO network devices support multiqueue
(`VIRTIO_NET_F_MQ`, up to 63 RX/TX queue pairs plus one control virtqueue at
index `2 * N`, totaling up to 127 queues and 128 MSI-X vectors) with
`VIRTIO_NET_F_CTRL_VQ`, `CTRL_RX` / `CTRL_RX_EXTRA` (receive MAC/multicast/promisc filtering),
`CTRL_MAC_ADDR`, `CTRL_GUEST_OFFLOADS`, and `NOTF_COAL`/`VQ_NOTF_COAL`
(independent per-queue packet-count and microsecond interrupt moderation).
Network devices default to `queues=auto` (`min(smp, 63)`) and `workers=auto`
(`= queues` on `user`, `1` on single-fd `tap`). On `user`, worker 0 starts
eagerly to own `hostfwd` listeners and process the control virtqueue
asynchronously, while workers `1..M` spawn lazily on first queue notify; each
shard owns an independent `io_uring` ring and TCP/UDP flow tables sharing
cluster-wide atomic limits (`MAX_TCP_CONNS = 128`, `MAX_TOTAL_TCP_BUF = 32 MiB`,
`MAX_UDP_FLOWS = 64`), symmetric 4-tuple flow hashing pins RX/TX traffic to a
single pair and shard, and bounded per-shard inboxes forward cross-queue TX
frames and accepted `hostfwd` streams. Boot image loading (`src/loader.rs`),
host console stdin (`src/console.rs`), raw and QCOW2 v2/v3 storage (batched
`READV`/`WRITEV`, `FALLOCATE`, and strict refcount-then-L2 metadata writeback),
and user/TAP networking (`RECV`/`SEND`/`RECVMSG`/`SENDMSG`/`ACCEPT`/`POLL_ADD`
+ `eventfd` wakeup, RFC-7323 TCP Window Scale, and `CSUM`/`TSO4` offloads on
`user`) all run through `io_uring`. VirtIO split rings support
`VIRTIO_F_RING_INDIRECT_DESC` (including direct-then-indirect chains per
VirtIO 1.2 §2.7.5.3.2, capped at 1024 total descriptors per chain) and
`VIRTIO_F_RING_EVENT_IDX` (both `avail.used_event` interrupt suppression and
race-free `used.avail_event` arming with `SeqCst` barriers per VirtIO 1.2
§2.7.7.2 / §2.7.13.1), alongside `VRING_AVAIL_F_NO_INTERRUPT` fallback, and
batch used-ring notifications per drain pass. Every address the guest puts in a
virtqueue ring is bounds-checked against RAM before use; a ring the device
cannot follow marks the device as needing reset and touches nothing else.

Timers derive from the host monotonic clock rather than an instruction
count, so guest time tracks wall time. The CPU loop polls for interrupts at
a fixed instruction interval. `WFI` parks the host thread until a timer
deadline or console input. A helper thread reads stdin into a bounded queue
and unparks the CPU thread, so input never blocks the CPU loop and never
waits for it. Devices are plain structs that the board dispatches to by
address range, with no dynamic dispatch on the access path.

The target is a versioned QEMU `virt` baseline: VirtIO block and
network over MMIO and PCI, raw and QCOW2 images, UEFI firmware, user-mode
networking and TAP. Supported QEMU command lines work after substituting
the executable. Unsupported options fail with a clear error. Model queries
such as `-device help` validate option syntax and return before guest setup
so they need no images or access to host devices. Device
infrastructure comes from the [rust-vmm](https://github.com/rust-vmm)
crates where they fit an emulated ARM machine.

## Correctness

A kernel boot shows little. Correctness comes from comparison with
independent oracles: pinned QEMU, physical AArch64 hardware and the ARM
specification. The interpreter checks translated code, but logic shared
between them is not independent.

Differential tests generate random instructions and sequences, compare
registers, memory and exceptions, and keep each minimized failure as a
regression test. `tools/difftest` does this today for single instructions
of every implemented class, against QEMU, on each CI run. Where the
architecture leaves a choice, a64box makes the choice QEMU makes.
Concurrent tests accept every outcome ARM permits.

## Security

a64box is a security boundary. Guest instructions, memory, addresses,
firmware, device inputs and disk images are untrusted. The loader
validates every range. Guest addresses resolve only to guest RAM or device
dispatch. Generated code obeys W^X with validated entry targets. KVM
isolation is an extra layer, not proof of safety. All guest-to-host boundaries
(CPU/MMU/JIT, VirtIO-MMIO, QCOW2 backing chains, `io_uring`, and `UserNet`/TAP)
enforce explicit allocation/request caps, directory confinement on QCOW2 backing
files (requiring explicit `EXT_BACKING_FORMAT` header extensions), and
`O_NOFOLLOW`/`O_NONBLOCK` file opening. No formal external security audit has
taken place yet.

The map below enumerates every boundary named above, plus the surfaces the
fuzz campaign covers. For each: the untrusted input that arrives, what
validates it, and how failure surfaces. Failure is always an error, a
guest-visible exception, or a machine stop — never a silent no-op.

| Boundary | Untrusted input | Validation | Failure mode |
|---|---|---|---|
| Guest instructions | Every word fetched from guest memory | The decoder maps unallocated and reserved encodings to `Undefined`. The JIT lift gates (`jit::is_lifted`, `t1::is_lifted`) are pinned to lifter coverage by `src/cpu/jit/lift_gate_tests.rs` over single-insn compilation regions: a false gate makes both tiers refuse, and a true gate makes the T2 lifter compile without panicking and - in debug builds, where the Cranelift IR verifier is on - emit verified IR. Multi-insn contexts (fusion pairs, flag carry-over, direct linking) are outside this pin | `Fault::Undefined`/`Fault::Unimplemented` reaches the guest; `Unimplemented` stops the machine with `unimplemented instruction … at …`. A refused region falls back to the T0 interpreter — a speed choice, not a correctness one |
| Guest addresses | Every load, store and fetch VA | VAs resolve only to guest RAM or device dispatch; MMU walks are bounds-checked against the ranges the loader validated at boot | Out-of-range or permission-violating accesses reach the guest as `Fault::Abort`; they never resolve to host memory |
| Generated code | JIT-emitted bytes | W^X dual-mapped code arena; entry targets validated before transfer | Invalid entries are unreachable. No single mapping is both writable and executable, but a writable alias of the code persists for the arena's lifetime (the emission path), so host write primitives that reach the alias can alter live code |
| VirtIO-MMIO rings | Descriptor chains, avail/used indices, guest-supplied buffer addresses | Ring reads are bounds-checked (`peek_avail` returns `Result`); `QUEUE_MAX` = 256 descriptors per ring, `RNG_QUEUE_MAX` = 64; buffer addresses resolve only through guest RAM | A malformed ring yields `Err(())`; the device reports no request or a device error to the guest |
| QCOW2 images | Headers, L1/L2 tables, backing file paths | `MAX_BACKING_DEPTH` = 16, `MAX_TABLE_BYTES` = 32 MiB, `O_NOFOLLOW`/`O_NONBLOCK` opens, directory confinement, explicit `EXT_BACKING_FORMAT` extensions | Image open is rejected with an error |
| `io_uring` | SQEs and completions | Submission queue capped at `MAX_SQ_ENTRIES` = 256; ring and op failures are `Result`s | Surfaces as I/O errors, never a host panic |
| `UserNet` | Host-injected packets; guest-originated sends | `MAX_TCP_CONNS` = 128; a global `MAX_TOTAL_TCP_BUF` = 32 MiB across connections plus per-connection caps, with saturating arithmetic; IPv4 fragments and spoofed UDP senders are rejected (the latter means unexpected host-side peers sending to an established flow's socket, not guest source-address spoofing) | Segments drop as Linux TCP drops them (out-of-window, early data); caps bound host heap growth |
| TAP | Guest-originated and host-injected Ethernet frames | No content filtering: `TapBackend::send_frame` writes the guest frame straight to the TAP fd, and `recv_frame` returns host frames unexamined (ring buffer addresses are still bounds-checked against RAM by the shared VirtIO path) | A guest can send arbitrary Ethernet frames — fragments, forged source addresses — to the host interface; isolation relies on host-side bridge or firewall rules, not a64box |
| Platform MMIO | Guest MMIO reads/writes (GIC, PL011, PL031, flash, ECAM) | Dispatch is bounded by device address ranges; GIC bank indices derive from the GIC's own pending-interrupt scan, so a bank always exists; pflash rejects invalid program widths before slicing the bus word | An unmapped bus access returns `None`, which the MMU turns into `Fault::Abort` |
| Firmware, FDT, CLI | FDT blobs, kernel/initrd images, command lines | The loader validates every range; CLI parsing is strict | Startup is rejected before any guest code runs |

Defense in depth: `src/fuzz_tests.rs` covers the seven untrusted surfaces —
decoder, VirtIO rings, qcow2, `UserNet`, platform MMIO, PCI configuration,
loader/FDT/CLI — and CI runs a time-boxed structured fuzzing campaign
(`tools/fuzz`, the "Structured fuzzing campaign" job). `SECURITY.md` carries
the operational guidance — unprivileged user, cgroup limits, no `-s`/`-gdb`
for untrusted guests — and the supported-versions table.

## Prior art

Published speedups predate current QEMU and show feasibility only.

- [QEMU TCG](https://www.qemu.org/docs/master/devel/tcg.html): the baseline.
  It already chains blocks and optimizes its IR.
- [Captive](https://www.usenix.org/conference/atc19/presentation/spink):
  AArch64 on x86-64 with hardware-assisted translation, single core.
- [Poletaev et al.](https://www.mathnet.ru/eng/tisp1089): QEMU's MMU on host
  mappings. Steady-state gains, slower boot.
- [Dynarmic](https://github.com/azahar-emu/dynarmic): ARM recompilation,
  fastmem and flag handling.
- [Microlift](https://github.com/microlift/microlift): machine-code lifting
  through a modified Cranelift ABI.
