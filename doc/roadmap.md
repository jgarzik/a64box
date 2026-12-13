# Roadmap

Remaining work, nearest first. Booting a kernel is a milestone; the first
useful release is the QEMU replacement, and a production designation needs
the performance and reliability milestones as well.
[DESIGN.md](../DESIGN.md) explains the design each milestone builds.

## Milestones

### Interpreter speed

The live ISO reaches its installer in 43 minutes, against 7 on QEMU. The
per-page decode cache and global/32-set LRU KPTI-aware TLB are in place.
Remaining work in this milestone:

- Run an install to completion and boot the installed system.

### Architecture core

- Extend the differential tests from single instructions to exception
  entry and return, system registers, translation faults and sequences.
- Model software step, hardware breakpoints and watchpoints, so `gdb` and
  `perf` breakpoints inside the guest work instead of stopping the machine.
- Add the cryptographic extension (ARMv8.1 LSE atomics are implemented
  under `-cpu neoverse-n1`), and advertise each feature once it passes.
- Validate exclusive monitors and code invalidation against independent
  oracles.

### Native translation

A Cranelift JIT (`T2`) with a 128 MiB dual-mapped W^X shared code cache,
64-shard physical-address cache, multi-block intra-page region lifting,
inline single-branch software TLB, tail-call `JitL1` block chaining,
deferred-fault precise recovery, per-PFN `page_epochs` SMC/DMA coherence
and an async background compiler pool is in place and beats QEMU 8.2.2
TCG/MTTCG across SMP 1/4/8 workloads. Remaining translation work:

- Lift hot AdvSIMD and floating-point sequences (with exact `FPCR`/`FPSR`
  and NaN semantics).
- Add epoch-quiescent code-cache reclamation when the 128 MiB arena fills
  on multi-month runs.
- Evaluate whether cold-heavy workloads still benefit from a direct T1
  emitter.

### SMP

Multi-threaded SMP (1–8 vCPUs on GICv2, PSCI `CPU_ON`/`CPU_OFF`, real
barriers, atomic LL/SC + LSE, deadlock-free `TLBI *IS`/`IC IALLUIS`
shootdowns, and concurrent shared JIT publication/invalidation) is in
place. Remaining SMP work:

- Add GICv3 (for >8 vCPUs) and the 16 KiB and 64 KiB translation granules.
- Soak concurrent JIT code-cache reclamation under high SMC/shootdown churn.

### Usable virtual machine

- Add VirtIO networking, UEFI firmware boot and QCOW2 images.
- Move disk I/O off the CPU thread.
- Boot an Ubuntu cloud image and reach it over SSH.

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
