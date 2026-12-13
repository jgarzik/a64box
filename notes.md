# armemu — Architecture, Research, and Engineering Handoff

**Date:** 2026-12-13  
**Audience:** AI coding agents and project engineers  
**Status:** Founder-approved mission; proposed architecture; pre-prototype research  
**Primary decision:** Use Cranelift as the initial JIT compiler, subject to explicit
correctness and performance gates. Own the emulator runtime and retain the ability to
extend or replace code generation.

## 1. Executive summary

armemu is a high-performance, general-purpose AArch64 full-system emulator, permanently
and exclusively targeting x86-64 hosts. Initially target modern Ubuntu Linux on Intel
and AMD hardware. The project should become a practical near-drop-in replacement for
`qemu-system-aarch64` for common ARM guest OS, kernel development, server, and ARM CI
runner workloads.

**Booting a kernel is a development milestone, not the product acceptance criterion.**
The product must run unmodified guest operating systems and arbitrary compatible
applications under sustained, parallel load, with bounded resource usage, reliable I/O,
and long-term stability. A representative north-star workload is an unmodified Ubuntu
AArch64 server running PostgreSQL and mixed workloads for weeks or months on x86-64,
with substantially better performance than contemporary QEMU TCG.

The opportunity is to combine:

- AArch64-to-x86-64 specialized dynamic binary translation (DBT).
- Hardware-assisted address translation using the x86 MMU, potentially within KVM.
- Adaptive compilation, hot-region optimization, and cross-block register residency.
- Correct, scalable guest SMP and efficient modern virtual devices.
- Aggressive use of host-specific CPU features, with no portability tax for other host
  architectures.
- Practical compatibility with common QEMU `virt` machine workflows.

Cranelift appears capable of supplying much of the compiler infrastructure. It does not
solve ARM architectural semantics, precise guest exceptions, the MMU, exclusive
monitors, code-cache lifecycle, or virtual hardware. Those remain armemu responsibilities.

## 2. Locked project requirements versus proposals

### 2.1 Locked by the founder

- Project name: `armemu`.
- Host ISA: x86-64 forever. Other host architectures are explicitly out of scope.
- Guest ISA: AArch64; full-system emulation rather than only Linux userspace emulation.
- Initial host environment: modern Ubuntu Linux on x86-64, including machines with
  Intel VT-x/EPT or AMD-V/NPT and KVM.
- Product target: useful near-drop-in replacement for common QEMU ARM guest OS and ARM
  GitHub runner-style use cases.
- Long-running unmodified guest OSes, SMP, architectural correctness, bounded resources,
  and efficient I/O are first-class goals.
- Any useful x86-64-specific instruction, CPU feature, MMU technique, or architecture
  optimization is permitted and on-mission. Host portability is not a goal.
- Performance must be evaluated against contemporary QEMU, not just historical papers.

### 2.2 Proposed design defaults (not irreversible commitments)

- Rust implementation, with assembly and generated native code where warranted.
- x86-64-v3 initial baseline; runtime feature detection and optional optimized paths.
  Validate actual target-machine coverage before making this a hard requirement.
- Two x86-64 execution environments: ordinary Linux userspace and an optional KVM-backed
  runtime. This is a proposed deployment flexibility decision, not a second host ISA.
- Upstream Cranelift first; maintain a narrow patch set or contribute upstream if needed.
- Thin ARM-aware semantic IR shared by the interpreter/JIT lowerings as appropriate.
- Custom executable-code cache, dispatcher, linker, and fault-recovery infrastructure.
- Versioned QEMU `virt` compatibility baseline and stable virtual CPU profiles.
- 4/16/64 KiB ARM granules, GICv3, UEFI, VirtIO storage/network, raw/QCOW2 disk support
  as product-level targets; incremental implementation is expected.

Do not interpret the proposed crate layout, performance targets, exact CPU profile,
compiler tiers, or implementation order as founder-approved immutable specifications.

## 3. QEMU baseline and the performance opportunity

On an x86-64 host, QEMU AArch64 full-system emulation uses TCG (Tiny Code Generator),
not native KVM execution of ARM instructions. TCG decodes AArch64 instructions into its
IR, optimizes, allocates registers, emits x86 code, and caches translation blocks (TBs).
It can chain blocks directly and supports multithreaded TCG (MTTCG).

Relevant QEMU areas to inspect in the pinned version:

| Location | Role |
|---|---|
| `target/arm/tcg/` | ARM instruction translation |
| `target/arm/` | Architectural state and MMU/system semantics |
| `tcg/`, `tcg/i386/` | Generic IR, optimization, x86 host backend |
| `accel/tcg/` | Execution, TB management, software TLB, SMP |
| `hw/arm/virt.c` | Reference virtual machine |
| `hw/intc/`, `hw/virtio/` | Interrupt controllers and devices |

QEMU is a mature competitive baseline, not an interpreter. Many attractive optimizations
already exist in TCG. Do not assume a new backend is faster merely because it is written
in Rust or specializes in a single ISA pair.

Primary structural opportunity: ordinary guest RAM loads/stores in QEMU full-system
mode normally execute a software TLB fast path (tag/flags check, address adjustment,
then native memory access). A hardware-shadow-MMU design could remove much of this
per-access software overhead when mappings are stable.

Other opportunities include register and flag residency across blocks, efficient indirect
branch handling, region optimization, native host instructions for guest SIMD/crypto,
reduced translation overhead via reusable caches, and I/O offload.

## 4. Reference research and existing projects

Historical measurements are evidence of feasibility, **not predictions against current
QEMU**. Recheck primary papers and exact benchmark configurations before quoting numbers
in public documentation. No armemu prototype has been benchmarked in this discussion.

| Reference | Relevance |
|---|---|
| CAPTIVE (2016), [DOI](https://doi.org/10.1145/2996798) | Hardware-assisted cross-architecture virtualization; previously reported historical average ~2.5x, up to ~5.88x versus QEMU. |
| CAPTIVE (2019), [USENIX ATC paper](https://www.usenix.org/conference/atc19/presentation/spink) | AArch64 Linux on x86-64; reported SPEC CPU2006 historical speedups of ~2.21x integer and ~6.49x FP; single-core research implementation. |
| Poletaev et al. (2025), [paper](https://www.mathnet.ru/eng/tisp1089), [DOI](https://doi.org/10.15514/ISPRAS-2025-37(6)-35) | Hardware-accelerated QEMU MMU via Linux mappings. Reported ~1.63x Nbench overall, ~2.71x numeric sort, but OS boot throughput ~0.85x (duration ~18% longer). Mapping churn matters. |
| [QEMU](https://github.com/qemu/qemu) | Reference implementation, performance baseline, machine compatibility and differential testing. |
| [HQEMU](https://github.com/sailfish009/hqemu) | Historical hybrid DBT with background optimizing compilation. |
| [Dynarmic](https://github.com/azahar-emu/dynarmic) | ARM recompiler techniques, fastmem, register and flag handling; not a general-purpose full-system replacement. |
| [arm64emu-system](https://github.com/sylirre/arm64emu-system) | Compact full-system AArch64 emulator with interpreter/JIT; useful implementation reference. |
| [Microlift](https://github.com/microlift/microlift) | Rust machine-code lifting to Cranelift; extremely relevant to ABI, block chaining and register synchronization. |
| [Cloud Hypervisor](https://github.com/cloud-hypervisor/cloud-hypervisor), [rust-vmm](https://github.com/rust-vmm) | Reusable Rust VMM components and modern device architecture. |

Microlift was identified in the previous research as a userspace-oriented DBT project
with early-stage ARM support and a modified Cranelift for wider register-passing ABI and
spin-loop hints. Inspect its actual current code and license (previously reported
GPL-3.0) before relying on these details or reusing code. Its existence is evidence that
Cranelift is viable for DBT, not proof that it meets full-system exception/MMU requirements.

## 5. High-level system architecture

```text
Unmodified AArch64 OS + applications
                 |
      ARM architectural core
  decoder / state / exceptions / MMU / atomics
                 |
       ARM-aware semantic layer
                 |
     +-----------+------------+
     |                        |
 reference interpreter    Cranelift lowering
                          native x86 code
                               |
                       armemu JIT runtime
                   code cache / linker / recovery
                       /                 \
        Linux userspace runtime       KVM x86 runtime
        software TLB / fastmem       shadow x86 page tables
                       \                 /
                  guest physical memory
                           |
            virtual devices / host I/O / VMM
                           |
                   x86-64 Linux host
```

The CPU core must not depend unnecessarily on Linux userspace. Both execution environments
share the same ARM semantics, compiler infrastructure, device model and guest-visible
CPU profiles. Avoid constructing a generic multi-host-ISA framework.

Keep host-side management, devices, disk images, network and (preferably) compiler workers
in ordinary Linux userspace. The internal KVM runtime should be small and focused on native
execution, page-table management, faults, and communication with the VMM.

## 6. Memory virtualization: central research pillar

### 6.1 KVM is useful, but it does not execute ARM instructions

KVM runs an internal x86-64 VM containing the armemu execution runtime. Translated x86
instructions execute natively in this VM. The runtime can manage x86 page tables, CR3,
PCID, and page-fault handling, while KVM manages second-stage EPT/NPT translation.

```text
ARM guest VA (normalized where necessary)
    -> x86 virtual address
    -> armemu-managed x86 shadow page tables
    -> internal VM guest physical address
    -> KVM-managed EPT/NPT
    -> host physical RAM
```

The ARM page tables remain authoritative. Shadow x86 page tables cache their effective
semantics. On a compatible mapping, ordinary translated guest loads and stores should
be able to execute as ordinary native x86 memory operations. The hardware handles
address translation, permissions and cached TLB entries; software handles semantic gaps.

Potential mapping relationships:

| ARM architectural concept | x86 runtime strategy |
|---|---|
| TTBR0/TTBR1 and TCR | Shadow address-space identity and configuration |
| SCTLR.M | Physical versus translated memory mode |
| ARM ASID | Cached shadow address spaces and PCID where appropriate |
| TLBI | Targeted shadow invalidation and cross-vCPU TLB shootdown |
| Data abort | Native fault recovery or explicit software exception |
| MMIO | Protected/unmapped range and explicit device dispatch |

KVM does not automatically accelerate the emulated ARM MMU. armemu must construct and
maintain the shadow mappings. Privileged operations can still cause VM exits; hardware
nested walks, invalidation, and memory pressure may offset gains. Measure them.

### 6.2 Hybrid memory strategy

1. **Physical fast path:** MMU-disabled boot or compatible physical access. Direct RAM
   mapping with proper bounds/protection and device checks.
2. **Software MMU:** Authoritative ARM translation implementation plus efficient per-vCPU
   software TLB; baseline and fallback for complex or high-churn cases.
3. **Hardware MMU:** Demand-populated x86 shadow mappings for compatible stable workloads.
4. **Linux userspace fastmem:** Evaluate host virtual-memory mappings independently from
   KVM. Useful when `/dev/kvm` is unavailable or the KVM path does not win.

Consider adaptive selection per address space or translation context, not necessarily a
single global mode. Specialize generated code and correctly invalidate/recompile when
its memory-mode assumptions change. Start with explicit modes before adaptive heuristics.

### 6.3 Correctness and scalability traps

- ARM and x86 canonical address rules differ; support top-byte-ignore, tagged addresses,
  TTBR selection and address-size faults correctly. LA57 may simplify layout but is optional.
- Guest mappings must not expose internal runtime state, code, or privileged x86 memory.
  Do not allow arbitrary guest VA values to become unconstrained ring-0 host addresses.
  Design and test address isolation and fault validation as a foundational requirement.
- ARM permissions, PAN, unprivileged accesses, access/dirty flags, memory types, alignment,
  4/16/64 KiB granules, and cross-page operations do not map perfectly to x86 paging.
- Distinguish shadow mapping misses (populate and resume) from genuine ARM aborts
  (recover precise state and synthesize FAR/ESR/exception PC).
- Correctly implement ARM page-table visibility, ASID reuse, TLBI scope, barriers, and
  cross-vCPU coherence. Do not replace ARM architectural rules with x86 rules.
- Keep shadow tables bounded and reclaimable. Evaluate huge mappings only where guest
  permissions, alignment, invalidation and dirty tracking permit.
- Provide safe instruction fetch and code invalidation, including aliases and guest
  instruction-cache maintenance. DMA and device writes must participate as required.
- Measure shadow page faults, invalidations, nested page walks, mapping churn, VM exits,
  PCID reuse and memory footprint. Boot is only one workload.

## 7. Cranelift: technology decision and constraints

### 7.1 Recommended initial choice

Adopt Cranelift for initial native code generation, contingent on focused experiments.
Do not build a full custom compiler before demonstrating a need. Cranelift provides SSA,
register allocation (`regalloc2`), spills, legalization, instruction selection, optimization,
SIMD, x86 code emission and relocation metadata. It is not tied to executing WebAssembly.

Use Cranelift as a **compiler library**, not as the complete emulator JIT runtime.

| Crate | Recommendation |
|---|---|
| [`cranelift-codegen`](https://docs.rs/cranelift-codegen/) | Primary native compiler; consume machine code and metadata directly. |
| [`cranelift-frontend`](https://docs.rs/cranelift-frontend/) | SSA and IR building. |
| [`cranelift-native`](https://docs.rs/cranelift-native/) | Initial host feature/ISA configuration; mask to actual runtime capabilities. |
| [`cranelift-jit`](https://docs.rs/cranelift-jit/) | Prototype only; not the production cache/runtime. |
| [`cranelift-module`](https://docs.rs/cranelift-module/) | Optional symbol/module support. |
| [`cranelift-object`](https://docs.rs/cranelift-object/) | Optional AOT/object generation. |
| [`cranelift-assembler-x64`](https://docs.rs/cranelift-assembler-x64/) | Evaluate for direct native emission. |
| [`regalloc2`](https://github.com/bytecodealliance/regalloc2) | Cranelift dependency; potential direct use in future custom backend. |
| [`iced-x86`](https://github.com/icedland/iced) | Evaluate for x86 instruction encoding and disassembly. |

Cranelift is part of [Wasmtime](https://github.com/bytecodealliance/wasmtime), with an
Apache-2.0 WITH LLVM-exception license; confirm dependency-specific licensing and pin
an exact tested release/commit. Do not assume all other reference projects have compatible
licenses. No code from external emulator projects has been selected for incorporation.

### 7.2 Preserve ARM semantics before lowering

Do not couple instruction decoding directly to Cranelift's FunctionBuilder. Use a thin
semantic representation that retains ARM register aliases, NZCV, memory access type,
ordering, privilege, potential exceptions, system effects, FP environment, and guest PC.

Examples: `AddWithFlags`, `LoadGuestMemory`, `StoreGuestMemory`, `LoadExclusive`,
`StoreExclusive`, `MemoryBarrier`, `ReadSystemRegister`, `WriteSystemRegister`,
`FloatingPointAdd`, and `ExceptionCheckpoint`.

The semantic layer should not become a second general-purpose optimizer. Let Cranelift
handle conventional optimization. Maintain authoritative, testable ARM semantics and
clear lowering contracts. A shared generated semantic description may help avoid
interpreter/JIT drift, but retain independent correctness oracles.

### 7.3 Compilation tiers

| Tier | Proposed implementation |
|---|---|
| T0 | Reference interpreter, rare instructions, fallback and diagnostic execution. |
| T1 | Cranelift small blocks with measured low-latency optimization settings. |
| T2 | Cranelift multi-block hot regions with ARM-specific analysis and profile-guided region selection. |
| T3 | Optional specialized emitter/backend or Cranelift extensions, only after measured need. |

Cranelift `opt_level` settings include `none`, `speed`, and `speed_and_size` in the
reviewed API. Verify against the pinned version. T1 versus T2 primarily differs in
region scope and front-end strategy, not simply an optimizer switch. A direct emitter
for T1 plus Cranelift for T2 is a valid alternative if cold compile latency is too high.

Prefer background optimization workers for hot code, with bounded queues, cancellation,
publication generations and resource budgets. Avoid blocking vCPUs unnecessarily.

### 7.4 Block chaining and guest register residency

A function-oriented compiler is not automatically an efficient DBT compiler. Avoid a
full guest register flush/reload at every block transition. Investigate:

- `enable_pinned_reg` / R15 for a per-vCPU state pointer (verify pinned API).
- Cranelift tail-call convention and `return_call_indirect` for block chaining.
- A fixed translation-block ABI with documented live-in/out state and recovery rules.
- Hot regions compiled as one function for cross-block register allocation.
- Direct links, indirect target caches and guest return-address prediction; validate
  target/context/generation before using cached entries.
- A custom wide register-passing ABI only if measurements justify it. Tail calls alone
  do not guarantee guest register residency or eliminate all prologues/spills.

Microlift's reported ABI modifications are a useful precedent. Benchmark upstream
first; a small fork may be preferable to reimplementing register allocation.

### 7.5 Precise exception recovery: highest compiler risk

Example:

```asm
add x0, x0, #1
add x1, x1, #2
ldr x2, [x3]       // fault here
add x4, x4, #3
```

At a genuine ARM abort, X0 and X1 must contain their updates; X2 and X4 must retain
prior values; exception PC, FAR and ESR must be correct. The native compiler may hold
values in registers or stack slots, fold them into constants or eliminate them.

Cranelift exposes code offsets/source locations, trap sites, stack maps, and some
value-label/debug metadata, but these do not automatically reconstruct arbitrary
architectural state at every potentially faulting native instruction.

Strategies:

1. Start with explicit guest-state commits at fault-capable boundaries and correct
   compiler-visible ordering. Establish the correctness baseline.
2. Develop native-PC-indexed recovery metadata for live guest registers, flags, stack
   slots, constants, and permitted rematerialization expressions. May require custom
   Cranelift instructions, metadata or register allocator integration.
3. Only replay demonstrably replay-safe sequences. Never duplicate MMIO, completed
   stores or atomics. Handle partial multi-access instruction semantics explicitly.
4. For a recoverable shadow mapping miss, resume native execution without full guest
   state reconstruction if the instruction can safely be retried.

Cranelift memory flags control trapping and motion assumptions; use them carefully.
Explicitly test optimizer behavior, not just emitted source locations. Include interrupts,
helper calls, cross-page accesses, native register spills, multiple vCPUs, and invalidation.

If efficient precise recovery requires a compiler patch, that is likely justified. If
it cannot be made reliable, reconsider Cranelift's role on fault-capable hot paths.

### 7.6 Memory ordering and atomics

The inspected Cranelift standard atomic operations were described as sequentially
consistent. Verify the pinned IR definitions and x86 lowering. Conservative ordering
is acceptable for initial correctness where ARM permits the stronger behavior, but
may materially hurt SMP performance (notably release stores).

AArch64 relaxed/acquire/release/acq_rel and barriers need both compiler and hardware
ordering semantics. Plain native MOV may satisfy many ARM acquire/release operations
on ordinary write-back RAM under x86 TSO, but plain IR loads/stores may be reordered
by the optimizer. Implement proper compiler barriers or finer-grained atomic lowering.
Never generalize ordinary-RAM ordering rules to devices or all memory attributes.

LSE mappings (conditional on alignment, widths and semantics): CAS -> LOCK CMPXCHG;
CASP -> CMPXCHG16B for 128-bit pairs; LDADD -> LOCK XADD; SWP -> memory XCHG;
LDSET/LDCLR -> suitable native atomic operations or CAS loops.

LDXR/STXR exclusive monitors are not supplied by Cranelift or ordinary x86 CAS. A
value-only CAS may miss intervening writes restoring the previous value (ABA). Study
ARM-permitted failure behavior, granules, invalidation by competing writes, DMA,
forward progress and synchronization. Prove the algorithm against ARM requirements
without imposing a global lock or expensive unconditional instrumentation on all stores
if possible. Do not claim correctness from a passing uncontended CAS benchmark.

### 7.7 Floating-point and SIMD semantics

Ordinary Cranelift FP operations do not in general model ARM FPCR/FPSR, arbitrary
rounding modes, FP exception flags/traps, flush-to-zero, default NaNs, or every NEON
semantic. Changing MXCSR is not sufficient if compiler optimizations assume a fixed FP
environment. Even default-mode operations may need explicit FPSR status handling.

Proposed hybrid: native SIMD where semantically proven; explicit status handling and
specialized x86 helpers for compatible modes; software FP for incompatible cases;
custom lowerings for special instructions. Evaluate a vetted software FP implementation
and licensing. Test NaN payload/default behavior, signaling NaNs, denormals, rounding,
exceptions, conversions, saturation/QC, and changes to FPCR across blocks.

### 7.8 Host ISA features and Cranelift limitations

The previously inspected x86 backend supported numerous BMI/AVX/FMA/AVX-512 features,
but ordinary vector register allocation was reported as limited to XMM0-XMM15 even with
AVX-512. Check the current pinned backend rather than assuming a permanent restriction.
The [APX tracking issue](https://github.com/bytecodealliance/wasmtime/issues/12157) is
relevant to expanded register files, three-operand forms and new encodings.

Evaluate Cranelift's ISLE lowering rules for custom x86 operations, including AES/SHA,
CRC, bit permutations, saturation, spin hints, flags, memory ordering and AVX-512.
Prefer upstream contributions or narrow maintained patches to a divergent hard fork.

Suggested patch priority (only after tests): fault-state recovery; DBT calling convention;
fine-grained ordering; expanded vector register allocation; x86 intrinsics; additional
pinned registers; optimized linking; APX. Track upstream changes and patch burden.

### 7.9 Own the JIT runtime

The standard JITModule abstraction was reported to support whole-module memory freeing,
not ordinary fine-grained reclamation suitable for our workload. Verify the current API.
Use the raw `Context` / `CompiledCode` APIs to obtain bytes, relocations, traps and
metadata. Install them into armemu-managed executable memory.

Required custom runtime capabilities:

- W^X executable mapping policy and safe code publication.
- Strictly bounded code, metadata, shadow mapping and profile caches.
- Concurrent invalidation, block unlinking, safe reclamation (epochs or equivalent),
  no use-after-free across vCPUs and compiler workers.
- Host-PC-to-guest-PC/state recovery; generation tracking and context-sensitive keys.
- Relocations, helper ABI, stack alignment, code range constraints and CPU feature keys.
- Shared host/KVM code pages; runtime-address relocations, not host pointers blindly
  copied into the internal VM. Validate code and entry points before publication.
- Interrupt/safepoint latency, profiling, debugging, persistent cache validation.

Compile outside KVM initially: host compiler workers emit bytes for the CPU features
actually exposed to the internal x86 VM. Shared memory request queues and code cache
connect the two environments. Measure cold translation miss/VM-exit cost. Core codegen
was reported to support `no_std`; verify exact crate feature combinations if compiling
inside KVM becomes necessary.

## 8. x86-64 specialization roadmap

Host features should generally change performance, not the semantics of a stable advertised
ARM CPU profile. Detect available instructions and OS-enabled state (CPUID/XCR0, plus
KVM guest capabilities). Test fallbacks independently on Intel and AMD.

| Feature | Opportunity |
|---|---|
| BMI1/BMI2, LZCNT, POPCNT | Integer bit operations and flag-independent shifts |
| SSE4, AVX2, FMA3 | NEON and compatible floating-point operations |
| CMPXCHG16B | Aligned paired atomics |
| AES-NI, SHA, VAES, GFNI | Crypto and bit transformations |
| AVX-512 + VL | Expanded register file, predication and vector operations |
| LA57 | More flexible address-space layout |
| PCID/INVPCID | Shadow address-space retention and targeted TLB invalidation |
| EPT/NPT, VPID/AMD ASIDs | Hardware memory virtualization and reduced flushes |
| Invariant TSC | Efficient virtual timer implementation with correct scaling |
| Intel APX | Future 32 GPRs, three-operand and no-flags instruction forms |

Example integer mappings (subject to architectural semantics): ADD -> ADD/LEA;
CLZ -> LZCNT; LSLV/LSRV/ASRV -> SHLX/SHRX/SARX; EXTR -> SHRD; CSEL -> CMOVcc;
REV -> BSWAP. ARM shifts, zero registers, W/X aliases, carry semantics and exception
behavior must be accounted for. ARM CRC32 includes both IEEE CRC32 and CRC32C;
x86 SSE4.2 CRC32 computes only CRC32C.

AArch64 has 31 GPRs plus SP and 32 NEON registers. Conventional x86-64 has 16 GPRs
and 16 XMM registers; AVX-512 exposes 32 vector registers and APX expands the GPR
file to 32 on compatible hardware. These are particularly attractive for reducing
spills and persistent guest-register residency. Do not assume Cranelift already uses
all of them. Design register interfaces to accommodate expanded register sets.

Important compiler optimizations:

- Lazy NZCV computation, flag forwarding, and ARM subtraction carry/borrow conversion.
- Cross-block register caching and dead architectural state elimination, while preserving
  precise exception and interrupt checkpoints.
- Efficient guest conditional branches, direct linking and indirect target caches.
- Guarded guest return-address predictor; handle arbitrary guest LR changes and invalidation.
- Instruction-pair fusion, constant propagation, and x86 effective-address folding.
- SIMD, crypto and bit-manipulation specialization with correct status and exception behavior.
- Conservative memory barrier elimination only when both compiler and hardware permit it.
- Spin-loop recognition and host scheduling hints without weakening guest progress guarantees.
- Hot-region optimization and persistent translation caching.

Later consider microarchitecture-specific tuning profiles (e.g. Zen 3/4/5, Sapphire
Rapids, Granite Rapids) and installation-time calibration. Optimize for measured cycles,
not simply a shorter instruction sequence; wide SIMD may have frequency or execution
port costs on some host CPUs.

## 9. SMP and long-running execution

Design for SMP from day one even if early milestones run one vCPU.

- One host execution thread per active guest vCPU; translated code executes concurrently
  against shared guest physical RAM.
- Per-vCPU architectural state, MMU context, interrupt state, software TLB and exclusive
  monitor; shared code cache where translation contexts permit.
- No global emulator lock on ordinary RAM access or native execution.
- Asynchronous compiler and I/O workers with bounded queues and resource budgets.
- Correct guest interprocessor interrupts, timer delivery, PSCI, WFI/WFE/SEV behavior,
  memory ordering, atomicity and forward progress.
- Coordinated guest TLB invalidation and generated-code invalidation. A native code block
  must not execute after it is invalid under the relevant ARM architectural rules.
- Safe code-cache reclamation even when another vCPU is inside or about to enter a block.
- Explicit synchronization for device DMA, page-table changes and code publication.
- Track long-running memory consumption, descriptor counts, threads, translation churn,
  and latency under sustained load; no monotonic unbounded growth.

Use memory-model litmus tests, contended atomics, futex/scheduler benchmarks and native
ARM as independent references. A successful SMP boot alone is not a correctness result.

## 10. Guest CPU profiles and architecture scope

Define a valid, stable virtual ARM CPU profile optimized for emulation rather than
requiring exact simulation of every physical Cortex model. Linux and libraries use ARM
feature registers/HWCAP to select faster code paths, so advertise LSE and crypto early
once correct. Do not advertise unimplemented or partially implemented instructions.

| Feature | Proposed priority |
|---|---|
| ARMv8-A base A64 integer, FP and NEON | Essential |
| EL0/EL1, exceptions, system registers, generic timer | Essential |
| LSE, CRC32, AES, SHA | Early priority |
| 4/16/64 KiB granules and appropriate VA sizes | Product target |
| ARMv8.2 FP16, dot product | High priority after core coverage |
| Pointer authentication | Later, guided by guest compatibility |
| SVE/SVE2 | Later; x86 vector/predication opportunities |
| MTE | Later; significant memory-semantic complexity |
| AArch32, guest nested virtualization/EL2 | Not initial targets |

Some firmware and kernel boot flows may require EL2/EL3-visible behavior or a PSCI
conduit. Determine the exact minimum exception-level and firmware contract for chosen
QEMU `virt` configurations rather than assuming EL0/EL1 alone can boot every image.

Example CLI names: `armemu-v1`, `armemu-v2`, `max`. Stable profiles should be consistent
across supported host CPUs; `max` may expose additional implemented features. CPU model
and feature set must be explicit, tested, and incorporated into translation-cache identity.

## 11. Virtual machine compatibility and I/O

Aim for common supported QEMU command lines to work after replacing the executable.
For example, the eventual target (not a currently implemented CLI):

```bash
armemu \
    -machine virt \
    -cpu max \
    -smp 8 \
    -m 8G \
    -bios QEMU_EFI.fd \
    -drive file=ubuntu-arm64.qcow2,format=qcow2,if=virtio \
    -netdev user,id=net0,hostfwd=tcp::2222-:22 \
    -device virtio-net-pci,netdev=net0 \
    -nographic
```

Select a versioned QEMU `virt` compatibility baseline. Support explicit options and fail
clearly for unsupported combinations; never silently ignore important options. Validate
with real QEMU-compatible firmware and guest images, not just a custom test kernel.

| Feature | Proposed product priority |
|---|---|
| `virt`, common CLI, DTB, PSCI, direct kernel/initrd boot | P0 |
| PL011 UART, ARM timer, GICv3; GICv2 if needed | P0 |
| VirtIO block/network, MMIO and PCI transports | P0 |
| Raw and QCOW2 images, UEFI/EDK2 firmware | P0 |
| User-mode NAT, port forwarding, TAP | P0 |
| Guest reboot, shutdown, persistent storage, bounded resources | P0 |
| QMP subset, GDB remote, snapshots, ACPI | P1 (promote ACPI if guest boot requires it) |
| libvirt, live migration, virtio-fs | P2 |
| Graphics, legacy devices | Low priority / out of initial scope |

Avoid reinventing commodity device infrastructure. Evaluate:

- `kvm-ioctls`, `kvm-bindings`, `vm-memory`, `event-manager`, rust-vmm VirtIO crates,
  `vhost`, `vhost-user`, `linux-loader`, `vm-fdt`.
- TAP/vhost-net, eventfd, asynchronous block I/O (including io_uring), memfd, hugepages,
  existing EDK2 firmware, `qemu-img` and compatible QCOW2 libraries or backends.
- VirtIO RNG, console, multiqueue and host-side batching as appropriate.

Check whether reused crates assume native KVM ARM execution or a particular machine layout.
KVM irqfd delivers internal x86 interrupts, not ARM GIC interrupts directly. Bridge
notifications correctly into the emulated ARM interrupt controller; ensure ordering and
DMA semantics. Verify feature negotiation, IOMMU assumptions, queue validation, disk flush
semantics, crash consistency and safe handling of malformed descriptors.

Reference: [Linux KVM API](https://docs.kernel.org/virt/kvm/api.html),
[QEMU Arm virt documentation](https://www.qemu.org/docs/master/system/arm/virt.html),
[rust-vmm](https://github.com/rust-vmm), [Cloud Hypervisor](https://github.com/cloud-hypervisor/cloud-hypervisor).

## 12. CI, snapshots and persistent translation caches

A common workload is an x86-64 GitHub Actions runner executing an ARM VM to compile and
run software. Existing [VM Actions](https://github.com/vmactions) workflows are an
adoption target. Native hosted ARM runners also exist; armemu's value is full guest
control, custom kernels, reproducibility and leveraging existing x86 capacity.

This is distinct from qemu-user/binfmt and Docker cross-architecture userspace
emulation. Do not imply armemu initially replaces those tools. A userspace execution
backend for full-system armemu still runs a complete guest OS; it is not qemu-user.

Optional future first-party action (illustrative, does not exist yet):

```yaml
jobs:
  arm64-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: armemu/ubuntu-vm@v1
        with:
          vcpus: 4
          memory: 8G
          run: |
            uname -m
            cargo test --release
```

Investigate copy-on-write base images, initialized VM snapshots, and persistent JIT
caches to accelerate repeated CI jobs and kernel builds. These are secondary optimizations,
not assumptions limiting general-purpose execution.

A persistent translation cache should use content-derived identities that include guest
code bytes (including all covered pages), guest CPU profile and translation context,
PC-dependent semantics/relocations, memory mode, relevant system-register assumptions,
compiler/backend/version, runtime ABI and host features/tuning. Cache entries must be
validated, safely relocatable and bounded. Untrusted native-code cache entries are a
host-code execution risk; establish a trust model rather than trusting a hash alone.

AOT preparation from ELF symbols and executable sections may accelerate known images;
always retain DBT for dynamically loaded, relocated and runtime-generated code. Don't
assume reliable static code discovery for arbitrary binaries.

## 13. Correctness, security and testing strategy

Treat armemu as a software CPU and a security boundary, not merely a fast boot utility.

### Correctness oracles

- QEMU TCG, pinned to a tested release/commit.
- Physical AArch64 hardware with matching architectural feature subsets.
- Official ARM architecture descriptions/ASL and concurrency model; evaluate Sail.
- A simple interpreter independent enough to detect JIT lowering bugs.

Generate randomized instructions and sequences, compare registers, memory, exceptions,
and permitted outcomes; minimize failures into permanent regression cases. Avoid comparing
architecturally unspecified state or demanding identical single outcomes for concurrent
programs when multiple outcomes are legal. Shared lifter/interpreter logic is not a
fully independent oracle.

Test instruction decoding, illegal/reserved encodings, W/X aliasing, system registers,
precise exception PC and syndrome, memory granules/permissions, cross-page accesses,
FP corner cases, memory-ordering litmus tests, exclusive monitors, instruction-cache
maintenance, SMP, device DMA, VirtIO descriptor validation, filesystem and DB recovery.
Run Linux kselftests, Linux Test Project, guest package and kernel builds, stress-ng,
and long mixed-workload soak tests. Include KVM and userspace paths and Intel/AMD hosts.

### Security and resource management

- Untrusted guest RAM/addresses, guest instructions, firmware, device inputs and disk
  images must not escape into trusted runtime memory or host capabilities.
- Establish native-code W^X policy, safe instruction encoding, validated indirect entry
  targets, and race-free publication/reclamation. Audit unsafe Rust boundaries.
- KVM isolation is an additional boundary, not proof that the emulator is secure. A
  malicious ARM guest must not gain control of the internal x86 runtime or host VMM.
- Restrict host process privileges, exposed file descriptors and device backend access.
  Evaluate seccomp/sandboxing and resource limits for production.
- Enforce bounded translation caches, shadow tables, profile data, queues, disk-image
  metadata, and worker counts. Expose telemetry for pressure and evictions.
- Design for shutdown/reboot, fault injection, storage durability and cleanup from the
  beginning. No claims of production security without review and tests.

## 14. Benchmark methodology and performance targets

Use contemporary QEMU TCG and record the exact version/commit, build options, host CPU,
KVM availability, CPU affinity, governor, guest image, vCPU/RAM settings, machine model,
CPU features, storage/network configuration and benchmark scripts. Compare equivalent
workloads; separately label improvements from virtual hardware or feature-profile changes.
Use cold/warm translation caches and report both. Use repeated measurements and distributions,
not one favorable run. Report memory consumption and CPU use as well as throughput.

| Workload | Measurement |
|---|---|
| Bare-metal kernels and OS boot | Time to defined guest readiness / test completion |
| SPEC CPU (if licensed), open CPU suites | Sustained integer/FP performance |
| Linux kernel, GCC/LLVM or Rust builds | Real-world CI wall time and throughput |
| PostgreSQL pgbench, Redis | Server workloads and contention |
| STREAM, pointer chasing, lmbench | Memory throughput and latency |
| hackbench, futex tests | Scheduling and SMP scalability |
| OpenSSL speed, vector kernels | Crypto and SIMD |
| fio, iperf3 | Storage and network performance, latency |
| Concurrent VM boots and builds | VM density and aggregate throughput |
| stress-ng, mixed database/file/network workload | Soak reliability, bounded resources |

Scale across 1/2/4/8/16/32 vCPUs where host capacity allows. Compare physical ARM too
for context, not as the sole baseline. Record native instructions/cycles per guest
instruction (account for instrumentation overhead), JIT latency and code size, spill
counts, dispatch overhead, software TLB misses, shadow faults, VM exits, invalidation
costs, host memory and code-cache occupancy.

Illustrative ambitions relative to QEMU TCG, **not measured estimates or promises**:

| Workload | Stretch target |
|---|---:|
| Cold boot | 1.5-2x |
| General CPU and compilation | 2-3x |
| Memory-intensive workloads | 2-4x |
| SIMD/crypto | 2-5x |
| Favorable optimized hot loops | 3-6x |
| Long-term correctness/stability | At least equivalent within tested scope |

Do not multiply overlapping optimization gains. Use Amdahl's law with measured cost
fractions. Prioritize representative end-to-end improvements over microbenchmark wins.
A 30-day mixed-workload soak is a proposed production-readiness gate, not a claim that
armemu already achieves multi-month reliability.

## 15. Immediate research assignments: do before major implementation

The initial engineering phase is designed to resolve the key compiler/MMU architecture
risks cheaply. These can largely be tested without booting a complete OS. Build runnable
reproducible experiments and report results, not just theoretical analysis.

### E0 — Establish the baseline and pin dependencies

- Record source revisions, host hardware, Ubuntu/kernel versions, KVM capability and
  Cranelift crates/version. Inspect the referenced research and current implementations.
- Review QEMU TCG x86 lowering, MTTCG, software TLB, `virt`, profiling support, and
  Microlift's actual Cranelift patch set. Record source paths and permanent links.
- Audit licenses before code reuse. Select compiler crates and feature flags.
- Establish simple benchmark harness and differential testing harness.

Example QEMU profiling (verify CLI with chosen version):

```bash
perf record -g -k 1 -- qemu-system-aarch64 \
    -accel tcg -machine virt -cpu cortex-a72 -smp 1 -m 1024 \
    -nographic -jitdump -kernel kernel.elf
perf inject --jit -i perf.data -o perf.jit.data
perf report -i perf.jit.data
```

### E1 — Cranelift code quality and compilation cost

- Create representative A64 sequences from Linux, libc, LLVM/GCC, Rust and OpenSSL:
  ALU, flags, branches, memory, stack frames, atomics, NEON, crypto.
- Lift to CLIF, compare with QEMU generated x86 and hand-optimized references. Match
  semantics including faults and state commits; don't compare unchecked code to checked code.
- Record IR, generated assembly, code bytes, spills, compile latency percentiles, cycles,
  host instructions, and throughput. Compare `none`, `speed`, and region sizes.
- Compare first-use translation latency and warm execution. Include large cold-code
  working sets and many guest processes, not only hot arithmetic loops.

### E2 — Block chaining and register ABI

- Implement a tiny custom cache and dispatcher with pinned state pointer, tail calls,
  direct/indirect linking and multi-block regions. Compare to a naive flush/reload ABI.
- Exercise millions of block transitions, indirect calls and returns. Measure stack usage,
  register spills, prologues/epilogues, cycle costs and code size.
- Determine whether upstream Cranelift suffices, or a DBT ABI patch is necessary.

### E3 — Precise fault and interrupt recovery (highest go/no-go risk)

- Emit real potentially faulting loads/stores with prior guest-state changes resident in
  SSA values. Trigger page faults and recover exact architectural state.
- Compare eager checkpoints, source/trap metadata plus value locations, and a custom
  recovery-map prototype. Test optimizer effects and register spills.
- Verify both fault-resume and real abort, cross-page accesses, asynchronous interruption,
  and no duplicate side effects. Repeat inside KVM and ordinary Linux userspace.
- Report whether public APIs suffice and the scope of any compiler patch required.

### E4 — Memory fast-path experiment

- Compare QEMU-style software TLB, userspace mappings/fastmem, and KVM shadow mappings
  using equivalent address validation and access semantics.
- Exercise sequential, random, pointer-chasing, mixed read/write and multi-vCPU workloads.
- Measure first touch, steady-state TLB hits, address-space switching, mapping churn,
  shootdowns, nested page walks, VM exits, memory cost and protection faults.
- Prove guest-address isolation from emulator code/data; test malicious invalid addresses.
- Determine when to use a hardware mapping versus software MMU. If KVM loses, retain
  architecture flexibility; do not force it onto all execution paths.

### E5 — SMP memory model and FP correctness

- Prototype LSE and exclusive-monitor strategies, memory barriers, acquire/release and
  compiler ordering. Compare conservative CLIF atomics to specialized native lowering.
- Run ARM litmus tests and contended atomics, including reservation invalidation, ABA,
  forward progress and relevant DMA interactions. Verify permitted ARM outcomes.
- Evaluate FP modes/status tracking, NEON semantics, crypto, native helper costs, and
  Cranelift feature gaps. Produce a matrix of direct, custom and software fallbacks.

### E6 — Code cache lifecycle and KVM publication

- Implement bounded executable cache with concurrent publication, linking, unlinking,
  invalidation and safe reclamation. Stress vCPU/compile-worker races and guest code changes.
- Verify host-to-KVM relocations, helper ABI, actual KVM CPU features, W^X policy, and
  cache entry identity. Measure synchronous compile miss and background worker costs.
- Optionally demonstrate persistent-cache reuse across repeated guest runs.

### Deliverables for this research phase

For each experiment, provide source code, test cases, commands, machine specifications,
raw data, a concise analysis, and a decision. Store generated disassemblies and relevant
plots/CSV files in the repository or reproducible benchmark artifacts.

Proposed compiler decision gates:

| Gate | Pass condition |
|---|---|
| Correctness | No unexplained differential failures within tested scope |
| Fault recovery | Precise faults with a credible efficient path beyond global state flushes |
| Native code quality | Competitive sustained execution with QEMU; explain gaps |
| Cold translation | Competitive end-to-end cold performance or viable cheaper T1 alternative |
| Block chaining | Linked hot paths avoid central dispatcher round trips |
| SMP | No global lock on ordinary execution; ordering and atomics validated |
| Hardware memory | Meaningful measured benefit in representative sustained workloads |
| Lifecycle | Strictly bounded, race-safe and reclaimable code cache |
| Extensibility | Credible path to special x86 instructions and expanded register files |

Decision tree: use upstream Cranelift if it passes; add a narrow patch set if identified
limitations are tractable; use direct-emitter T1 + Cranelift T2 if compile latency is the
issue; consider a custom backend only for measured constraints that cannot be economically
solved otherwise. Reject an unsafe or architecturally incorrect fast path even if it wins.

## 16. Proposed source organization

This is a conceptual Rust workspace, not a requirement to create dozens of crates on day
one. Start with cohesive modules and split crates where interfaces become useful. Avoid
speculative abstractions, particularly for nonexistent non-x86 host targets.

```text
armemu/
  Cargo.toml
  crates/
    arm-arch/          # architectural state and semantics
    arm-decode/        # A64 decoding (possibly generated)
    arm-interp/        # reference interpreter
    arm-mmu/           # authoritative ARM translation and permissions
    arm-atomic/        # atomics and exclusive monitors
    armemu-ir/         # thin ARM-aware semantic operations
    jit-cranelift/     # CLIF lowering and core compiler interface
    jit-runtime/       # dispatcher, linking, ABI and fault recovery
    jit-cache/         # bounded code cache / persistence
    jit-x86-helpers/   # specialized x86 helpers, feature detection
    runtime-linux/    # userspace execution environment
    runtime-kvm/      # internal x86 VM / privileged runtime
    shadow-mmu/       # x86 shadow mappings
    fastmem/          # userspace memory acceleration
    machine-virt/     # versioned virtual platform
    devices/          # GIC, timers, UART, PSCI integration
    virtio/          # device and host-I/O integration
    armemu-cli/       # supported QEMU CLI / management
  experiments/       # E0-E6 research prototypes
  tests/             # instruction, MMU, SMP, Linux, differential, soak
  benchmarks/        # repeatable QEMU comparison
  docs/              # architecture decisions and evidence
```

Prefer `no_std` + `alloc` for runtime/core pieces where useful for internal KVM execution;
host compiler and VMM may use `std`. Reject non-x86-64 hosts at build/configuration time.

## 17. Proposed engineering roadmap

| Milestone | Exit gate |
|---|---|
| M0 Research | E0-E6 results; compiler/runtime/MMU decisions with measured evidence |
| M1 Architecture core | Instruction, state, exception and differential tests |
| M2 Native JIT | Representative native execution; bounded code cache prototype |
| M3 Minimal VM | Unmodified single-vCPU Linux boot with basic devices |
| M4 Parallel SMP | Concurrent multi-vCPU Linux, atomics and coherence tests |
| M5 Usable VM | Ubuntu cloud image/UEFI, persistent disk, network and SSH |
| M6 Hardware acceleration | Correct KVM shadow MMU and measured sustained benefits |
| M7 QEMU replacement | Supported real QEMU/CI workflows run without guest changes |
| M8 Performance release | Representative end-to-end wins over contemporary QEMU |
| M9 Production reliability | Soak, fault recovery, resource bounds, security review |

M0 hardware-MMU and fault-recovery prototypes should run early even though their complete
integration is scheduled later. SMP requirements shape M1 onward. M3 is not a public MVP.
A useful first release is M7 with adequate correctness, stability, and performance gates;
M8/M9 may be required for a production-quality designation.

## 18. Instructions to the receiving AI coding agent

1. Treat the founder-locked mission as binding; do not redefine armemu into a kernel-only
   emulator, qemu-user substitute, portable host backend, or benchmark demo.
2. Start with the research phase and check the current repository before creating new
   structure. Preserve existing work and record assumptions. Produce architecture decision
   records for Cranelift, fault recovery, memory acceleration, block ABI, and SMP atomics.
3. Prefer reuse of proven components, but verify licensing, semantics, public APIs and
   current upstream status. Do not copy GPL code into a differently licensed project
   without an explicit licensing decision.
4. Keep architecture correctness and security ahead of speed. Demonstrate wins with
   matched baseline configurations and reproducible tests. Never silently omit a semantic
   obligation to make an optimization pass a benchmark.
5. Surface major irreversible architecture changes, license choices, minimum hardware
   requirements, or proposed scope reductions for founder review. Routine experiment
   implementation, measurement and documentation can proceed autonomously.
6. Initial deliverable: a concise research report and runnable proof-of-concept experiments,
   with ranked conclusions about upstream Cranelift versus extensions versus alternative
   emitters, and a recommended implementation sequence. Do not prematurely build a full
   bespoke compiler or a production KVM unikernel before validating the hardest risks.

## 19. Reference starting points

These URLs are consolidated from the prior discussion and known project documentation.
The handoff is a synthesis, not a fresh verification of every upstream source. Validate
specific claims against exact commits and primary papers during E0.

- QEMU source: https://github.com/qemu/qemu
- TCG internals: https://www.qemu.org/docs/master/devel/tcg.html
- MTTCG: https://www.qemu.org/docs/master/devel/multi-thread-tcg.html
- QEMU Arm virt: https://www.qemu.org/docs/master/system/arm/virt.html
- CAPTIVE 2016: https://doi.org/10.1145/2996798
- CAPTIVE 2019: https://www.usenix.org/conference/atc19/presentation/spink
- Hardware acceleration of QEMU MMU (2025): https://www.mathnet.ru/eng/tisp1089
- KVM API: https://docs.kernel.org/virt/kvm/api.html
- Wasmtime / Cranelift source: https://github.com/bytecodealliance/wasmtime
- Cranelift codegen: https://docs.rs/cranelift-codegen/
- Cranelift frontend: https://docs.rs/cranelift-frontend/
- Cranelift JIT: https://docs.rs/cranelift-jit/
- Cranelift APX tracking: https://github.com/bytecodealliance/wasmtime/issues/12157
- Register allocator: https://github.com/bytecodealliance/regalloc2
- Microlift: https://github.com/microlift/microlift
- Dynarmic: https://github.com/azahar-emu/dynarmic
- HQEMU: https://github.com/sailfish009/hqemu
- arm64emu-system: https://github.com/sylirre/arm64emu-system
- Rust VMM: https://github.com/rust-vmm
- Cloud Hypervisor: https://github.com/cloud-hypervisor/cloud-hypervisor
- iced-x86: https://github.com/icedland/iced
- VM Actions: https://github.com/vmactions

## 20. Final decision summary and open risks

**Locked mission:** a high-performance, general-purpose, long-running AArch64 full-system
emulator on x86-64 forever, with SMP and practical QEMU compatibility.

**Provisional technical direction:** Cranelift core compiler plus an armemu-owned native
execution/runtime infrastructure; ARM-aware semantics; aggressive x86 specialization;
software MMU baseline plus experimental hardware-assisted MMU; modern reused VMM/device
components; measured adaptive compilation and optimization.

**Most important unresolved questions:** efficient precise guest fault recovery through
Cranelift; cross-block register residency and compile latency; safe hardware shadow-MMU
coherence under SMP; correct efficient exclusive monitors and memory ordering; full FP
semantics; KVM isolation and runtime overhead; and actual end-to-end performance versus
modern QEMU. No prototype, benchmark result, or production readiness is established by
this document. The architecture, CPU baseline, specific dependencies, and targets are
proposals to validate, not completed implementations.

Do not build a compiler merely because we are building a CPU emulator. Build the parts
of a compiler and runtime existing compilers cannot provide, and use measurements to
justify every major departure from upstream Cranelift.
