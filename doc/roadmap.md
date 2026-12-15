# Roadmap

Remaining work, nearest first. Booting a kernel is a milestone; the first
useful release is the QEMU replacement, and a production designation needs
the performance and reliability milestones as well.
[DESIGN.md](../DESIGN.md) explains the design each milestone builds.

## Milestones

### Interpreter speed

The per-page decode cache, global/32-set LRU KPTI-aware TLB, and T2 JIT are
in place, and a full Ubuntu 26.04 LTS arm64 install-to-QCOW2 and post-install
OS boot over SSH complete cleanly (beating QEMU TCG across boot and server
workloads). Milestone complete.

### Architecture core

ARMv8.1 LSE atomics, `FEAT_PAN`, and ARMv8.0 Cryptographic Extensions
(`AES`, `PMULL`, `SHA1`, `SHA256` with hand-coded x86-64 hardware asm stubs
and AES round fusion) are implemented and differentially verified under
`-cpu neoverse-n1`, alongside RISU multi-block/fault/SMC (`tools/risu`) and
bare-metal architectural/SMP litmus tests (`tools/archtest`). Remaining:

- Model software step, hardware breakpoints and watchpoints, so `gdb` and
  `perf` breakpoints inside the guest work instead of stopping the machine.

### Native translation

A two-tier JIT — a zero-prologue persistent-frame single-pass `T1` x86-64-v3
emitter (up to 16 blocks / 256 instructions / 8 direct exits, pinned guest `SP`,
fused same-base memory runs, lifted zero-side-effect EL1 sysregs, shared
permanent trampolines, and selective promotion of `AdvSIMD`/`FP`/`Crypto`/`LSE`/
`LL/SC`/`DC ZVA`/`CNTVCT` regions) paired with an async Cranelift `T2` backend
— with an epoch-quiescent two-half ping-pong W^X shared code
cache (384 MiB, or 2 MiB under `ARMEMU_DEBUG=small-cache`), 64-shard
physical-address cache (24-byte compact entries), dynamically sized per-ASID
fast TLB (`256..8192` entries with per-kind tables and pre-shifted byte masks),
multi-block intra-page region lifting (up to 24 blocks / 384 instructions in
`T2`) with `V0..V31` `I8X16` SSA promotion, hot integer AdvSIMD (NEON,
including `LD1`/`ST1`/`LD2`/`ST2`/`LD1R` and single-lane `LD1`/`ST1`) and
guarded bit-exact scalar/vector IEEE-754 FP lifting, cross-block lazy `NZCV`
compare-branch lowering, `CallConv::PreserveAll` cold-helper trampolines, `SP`
alignment check deduplication, inline single-branch software TLB with same-base
memory-run TLB fusion in both `T1` and `T2`, inline `LDAR`/`STLR` and x86-64
TSO barrier specialization, direct patchable intra-page `JMP rel32` block
linking, per-vCPU L1d-resident Software RSB, 64K-slot XOR-hashed tail-call
`JitL1` with exact page-scoped invalidation and `ENTRY_TIER2_BIT` T1↔T2
dispatch, coalesced `IC IVAU` SMP `CodeSync` shootdowns, deferred-fault precise
recovery, per-PFN `page_epochs` SMC/DMA coherence, direct x86-64 crypto asm +
AES round fusion, and opt-in `ARMEMU_DEBUG=perfmap` / `ARMEMU_STATS` `fb_top`
fallback profiling is in place and beats QEMU 8.2.2 TCG/MTTCG across all 19
Ubuntu 26.04 dev and host-to-guest PostgreSQL E2E stages (reaching ~2× QEMU
end-to-end across both suites). Remaining translation work:

- Lift remaining AdvSIMD/FP edge-case forms only as `fb_top` profiling
  identifies hot workloads.
- Expand experimental `-accel kvm` beyond single-page memory loops where
  measured workload coverage and VM transition cost justify it.

### SMP

Multi-threaded SMP (1–8 vCPUs on GICv2, PSCI `CPU_ON`/`CPU_OFF`/`SYSTEM_RESET`,
real barriers, ABA-safe per-16B-ERG LL/SC + LSE atomics, deadlock-free
`TLBI *IS`/`IC IALLUIS` shootdowns, and epoch-quiescent concurrent shared JIT
reclamation) is in place and validated by `tests/integration.rs`,
`tools/archtest`, and `tools/soak`. Remaining SMP work:

- Add GICv3 (for >8 vCPUs) and the 16 KiB and 64 KiB translation granules.

### Usable virtual machine

Multi-drive `virtio-blk` (async off-CPU `io_uring` worker with coalesced
`READV`/`WRITEV`, `FALLOCATE`, and R/W QCOW2 v2/v3 with zlib compression,
backing CoW overlays, and cached metadata writeback), `virtio-net`
(`io_uring` worker with rootless `-netdev user` WScale/`CSUM`/`TSO4` +
Linux `-netdev tap`), `virtio-rng`, in-place PSCI `SYSTEM_RESET` reboot, and
`io_uring` boot/console I/O are in place, verified end-to-end across Ubuntu
26.04 LTS (`bench-pg`, `bench-storage`, `bench-net`, `bench-fp`, `bench-ci`)
and Alpine Linux aarch64 (`bench-alpine`). Remaining:

- Add UEFI firmware boot (`pflash`) and VirtIO-PCI transport to boot untouched
  cloud images, BSDs, and U-Boot directly without extracting `-kernel`/`-initrd`.
- Extend the verified Ubuntu 26.04 LTS & Alpine testbeds to multi-day
  sustained soak runs.

### Hardware-assisted memory

- Compare userspace and KVM shadow mappings under churn before selecting an
  accelerator.

### QEMU replacement

- Accept common QEMU command lines. Run real install and CI workflows
  without guest changes.

### Performance and reliability

- Measure sustained server throughput, recovery, isolation and resource
  bounds on Intel and AMD hosts under mixed workloads.
- Show end-to-end wins over contemporary QEMU on the workloads in
  [benchmark.md](benchmark.md).
- Soak a mixed database, file and network workload for 30 days.
- Complete a security review.

## Research experiments

These experiments resolve the main compiler and memory risks cheaply. Most
need no guest OS. Each delivers source, tests, commands, machine details,
raw data and a decision. Run the fault-recovery and memory experiments
early; their results shape every milestone after the architecture core.

### Baseline

- Pin QEMU, Cranelift and toolchain versions. Record host hardware, kernel
  and KVM capability.
- Review QEMU's x86 lowering, multithreaded TCG, software TLB and `virt`
  board.
- Audit licenses before reusing any code.
- Profile QEMU's generated code for the benchmark workloads.

```bash
perf record -g -k 1 -- qemu-system-aarch64 -accel tcg -machine virt \
    -cpu cortex-a72 -m 1024 -nographic -jitdump -kernel kernel.elf
perf inject --jit -i perf.data -o perf.jit.data
perf report -i perf.jit.data
```

### Code quality and compile cost

`experiments/` measures per-block compile latency for direct emission and
Cranelift on register-only blocks. Still open:

- Collect representative A64 sequences from Linux, libc, compilers and
  OpenSSL: arithmetic, flags, branches, memory, atomics, NEON and crypto.
- Compare generated code with QEMU's and with hand-written references at
  equal semantics. Never compare unchecked code with checked code.
- Record code size, spills, latency percentiles and throughput across
  optimization levels and region sizes.
- Measure first-use latency over large cold working sets, not only hot
  loops.

### Block chaining and register ABI

- Build a small cache and dispatcher with a pinned state pointer, tail
  calls, direct and indirect links and multi-block regions.
- Compare against a flush-and-reload ABI over millions of transitions,
  indirect calls and returns.
- Decide whether upstream Cranelift suffices or needs an ABI patch.

### Precise fault and interrupt recovery

This is the highest-risk experiment.

- Emit faulting loads and stores with earlier guest-state changes held in
  registers. Trigger real page faults and recover exact state.
- Compare eager checkpoints, trap metadata with value locations, and a
  custom recovery map, under optimization and spilling.
- Verify fault-and-resume, genuine aborts, cross-page accesses,
  asynchronous interrupts and the absence of duplicated side effects, in
  userspace and inside KVM.

### Memory fast path

- Compare a software TLB, userspace fastmem and KVM shadow mappings with
  equal address validation.
- Run sequential, random, pointer-chasing, mixed and multi-vCPU access
  patterns.
- Measure first touch, steady state, address-space switches, mapping churn,
  shootdowns, nested walks and VM exits.
- Prove guest addresses cannot reach emulator memory.
- Decide where each mode wins. If KVM loses, keep it optional.

### Memory model and floating point

- Prototype LSE, exclusive monitors, barriers and ordered accesses. Compare
  conservative atomics with specialized lowering.
- Run ARM litmus tests and contended atomics, including reservation
  invalidation and ABA.
- Tabulate FP and NEON operations by lowering: native, custom or software.

### Code cache lifecycle

- Build a bounded executable cache with concurrent publication, linking,
  invalidation and reclamation. Stress vCPU and compiler-worker races and
  guest code changes.
- Verify host-to-KVM relocation, the helper ABI and cache-entry identity.
- Measure synchronous compile misses against background compilation.

### Decision gates

| Gate | Pass condition |
|---|---|
| Correctness | No unexplained differential failures in tested scope |
| Fault recovery | Precise faults without global state flushes |
| Code quality | Sustained execution competitive with QEMU; gaps explained |
| Cold translation | Cold end-to-end performance competitive with QEMU |
| Block chaining | Linked hot paths bypass the dispatcher |
| SMP | No global lock; ordering and atomics validated |
| Hardware memory | Measured benefit on sustained representative workloads |
| Lifecycle | Bounded, race-safe, reclaimable code cache |
| Extensibility | A path to special x86 instructions and wider register files |

Use upstream Cranelift where it passes. Add a narrow patch set where the
limits are tractable. Build a custom backend only for measured constraints
with no cheaper fix. Reject an unsafe or architecturally incorrect fast
path even when it wins.
