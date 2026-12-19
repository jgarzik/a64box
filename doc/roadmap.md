# Roadmap

Remaining work, drivers first: write and validate the device work called for
below, then the cheap measurements that gate the deferred decisions, then
isolation, operations and hardening. Completed architecture, translation, SMP
and device details live in [DESIGN.md](../DESIGN.md); benchmark harnesses and
methodology live in [benchmark.md](benchmark.md); the evidence behind the
isolation and fastmem decisions lives in
[experiments.md](experiments.md). Ordering informed by an external high-level
review (2026-12), distilled here rather than copied.

## 1. Multiqueue VirtIO and ring optimizations

The most concrete performance gap in the source: one block queue per disk
(`VirtioMmio<1>`), one RX/TX pair per NIC (`VirtioMmio<2>`), and a 32-bit
`causes` word whose config-change bit is 31, leaving at most 31 queue-cause
slots. Asynchronous workers and io_uring already exist; parallel I/O
processing does not.

- **Generalized queue infrastructure.** Bounded, configurable queue count
  behind `VirtioMmio`, with an interrupt representation that scales past 31
  causes. Guest vCPUs, VirtIO queues, backend worker threads and host CPUs
  stay independent, separately configurable quantities.
- **Multiqueue block.** `VIRTIO_BLK_F_MQ`, configurable queue count,
  independent per-queue state, configurable queue-to-worker mapping,
  per-worker io_uring instances, per-queue MSI-X vectors where supported, and
  cross-queue flush/ordering coordination.
- **Multiqueue networking.** `VIRTIO_NET_F_MQ`, multiple RX/TX queue pairs,
  control virtqueue, per-queue eventfd signalling, configurable network
  workers, receive-side flow distribution, independent interrupt moderation.
- **Ring features.** `VIRTIO_F_RING_EVENT_IDX` and
  `VIRTIO_F_RING_INDIRECT_DESC` early; `VIRTIO_F_RING_PACKED` benchmarked;
  `IN_ORDER`, `RING_RESET`, `MRG_RXBUF`, `CTRL_VQ`, `RSS` and `HOST_TSO6` as
  they pay off. The objective is to minimise MMIO accesses, worker wakeups,
  emulated interrupt injections, contended atomics and cache-line bouncing —
  each of which costs more here than on a native host because handling a
  guest interrupt also means executing translated kernel code.
- **Validation.** Cross-queue durability and ordering tests alongside the
  existing crash-recovery suite; basic it-works level before anything else.

## 2. Storage driver features

The block foundation is strong (raw, R/W QCOW2, io_uring, batching, flush,
metadata ordering, crash-recovery testing). Advertised features are only
version negotiation, segment limits, flush and optional read-only; the next
layer exposes capability efficiently.

- **Backings and cache policy.** Direct I/O to avoid redundant host page
  caching, raw block-device backing (LVM/NVMe partitions), configurable cache
  policy for the performance/durability tradeoff.
- **Feature bits.** `VIRTIO_BLK_F_BLK_SIZE`, `_TOPOLOGY`, `_DISCARD`,
  `_WRITE_ZEROES`; registered io_uring files and buffer pools; I/O rate
  limits.
- **Direct guest-buffer I/O.** `READV`/`WRITEV` against validated guest
  scatter-gather buffers where lifetime, alignment and concurrent mutation
  permit, with bounded bounce buffers otherwise. Requires the shared-memory
  model in [DESIGN.md](../DESIGN.md) to settle reference safety over live
  guest memory first.
- **Validation.** Extend `tools/bench-storage` (fio, crash recovery,
  `qemu-img check`) per new feature; queue-depth sweeps (QD1/QD64) for
  latency and parallelism.

## 3. Networking drivers

- **TAP path.** Multiqueue TAP (`IFF_MULTI_QUEUE`, one fd per queue), virtio
  net headers (`IFF_VNET_HDR`, `TUNSETVNETHDRSZ`, `TUNSETOFFLOAD`) to carry
  segmentation and checksum metadata through the path, batched packet
  submission and completion, event index. The userspace backend already has
  IPv4 TSO and checksum offload; extend rather than replace.
- **vhost-net.** Architecturally viable — the queue, guest-memory and kick
  model is guest-ISA-agnostic — but external DMA writers must first honour
  the code-page epoch/bitmap protocol and the shared-memory model in
  [DESIGN.md](../DESIGN.md) so accelerator writes cannot bypass JIT
  code-invalidation assumptions. Design this explicitly before enabling it;
  keep the userspace backend for security-sensitive deployments.
- **IPv6** userspace networking for compatibility.
- **Validation.** `tools/bench-net` (hostfwd HTTP/TLS, echo churn, NAT
  throughput, UDP burst) plus iperf3 and TCP request-response latency.

## 4. virtio-fs and vsock

- **virtio-fs.** Frontend interoperating with an existing `virtiofsd` over
  vhost-user. No DAX initially; explicitly opt-in with restricted host paths
  and permissions; immutable source exports and isolated writable scratch for
  untrusted builds. Use cases: source trees, build artifacts, package caches,
  CI workspaces.
- **vsock.** Host-guest control channel without IP configuration: execution
  agents, CI job control, log collection, health reporting, shutdown
  coordination. A small optional guest agent over vsock considerably
  simplifies GitHub Actions automation.
- **Validation.** Interoperability smoke tests against `virtiofsd` and a
  minimal guest agent; file-transfer and control-loop digests.

## 5. Measurement enablers

Cheap work that runs alongside the driver sections and gates the decisions
below; none of it blocks driver writing.

- **JIT-aware performance attribution.** `A64BOX_DEBUG=perfmap` already
  emits block-level `/tmp/perf-<pid>.map` lines. Extend T1/T2 to emit
  metadata associating host address ranges with their purpose (guest
  arithmetic, SIMD, inline software-TLB translation, guest memory access,
  register spills, dispatch and chaining, exception bookkeeping, interrupt
  polling, atomics), integrate with `perf`, and answer: of every 100 host
  cycles, how many are useful computation and how many are emulation? This
  re-measures what E5 could not (§7) and decides whether the fastmem
  deferral stands.
- **MMIO-exit and IPC-crossing counts.** The number every isolation cost
  estimate depends on ([experiments.md](experiments.md), "Next smallest
  experiment"): count MMIO exits and supervisor crossings per second per
  subsystem during the sustained workload.
- **Re-baseline against current QEMU.** Published results use QEMU 8.2.2;
  add the current release, and a64box with and without `-accel kvm`, keeping
  the matched-machine methodology of [benchmark.md](benchmark.md).
- **SMP scaling curve.** 1→64 vCPU scaling for parallel workloads, with
  per-thread identity and device-notification counters, so §8's scheduling
  work has a baseline.
- **I/O benchmark depth.** Queue-depth and latency sweeps (fio QD1/QD64,
  iperf3, TCP request-response) on the existing storage and net suites.

## 6. Guest RAM backing

First-class backing abstraction behind the current anonymous mapping (already
advised `MADV_HUGEPAGE` for mappings `>= 2 MiB`): anonymous THP, `memfd` (shared
executor and device processes), hugetlbfs, file-backed private mappings
(snapshot experiments). QEMU-compatible `-mem-prealloc` / `-mem-path`,
configurable preallocation, `MAP_POPULATE` or parallel first-touch, NUMA-local
allocation, optional memory locking, host memory accounting. Host page size
is independent of guest granule and 4 KiB code-page tracking. Benchmark per
§5 on PostgreSQL, large compiles and mmap-heavy workloads before committing
to a default.

## 7. Executor isolation

- **Process-isolated executor.** Share guest RAM through a `memfd` between a
  supervisor process and an executor process. Decide on the IPC-crossing
  measurement above before building anything (E6 priced a crossing at
  ~3.3 us; the crossing count is still unmeasured).
- **Sandbox mechanics.** Unprivileged execution, `no_new_privs`, cgroups v2
  limits, PID and mount namespaces, seccomp-BPF and Landlock per process,
  `SCM_RIGHTS` descriptor delegation, memfd size seals, W^X for generated
  code. io_uring stays in appropriately constrained I/O processes: syscall
  restriction alone is not a sandbox while a process retains powerful async
  I/O.
- **Boundary discipline.** Guest loads and stores, software-TLB operations,
  GIC register accesses, timer reads, instruction dispatch and guest atomics
  stay executor-local. The boundary carries batched device operations,
  management requests and exceptional events only. Device backends treat
  shared guest RAM as mutable, untrusted input.
- **Fastmem, protection-key domains and software fault isolation remain
  deferred, provisionally.** E5's "≈1% of host time" bounds out-of-line
  emulator code only; the inline translation path lives inside JIT-generated
  code and is unmeasured. §5's attribution work decides whether the deferral
  stands. A process split is defence in depth, not equivalence with
  hardware-backed virtualization.

## 8. SMP scheduling, timers and idle

- **Thread identity.** Stable names (`a64box-vcpu-N`, `a64box-jit-N`,
  `a64box-blk-N`, `a64box-net-N`, `a64box-main`; block and net workers are
  already named) and host TID exposure through the management interface (§9)
  for external affinity and resource control.
- **Hybrid-core scheduling.** Benchmark P-core/E-core assignment on the
  285K — guest execution vs asynchronous T2 compilation vs network and
  storage workers — against unrestricted Linux scheduling. Cranelift
  compilation is a natural E-core background candidate.
- **Adaptive interrupt polling.** Adjust the fixed instruction interval from
  pending-interrupt state, next timer deadline, execution rate, sync pressure
  and idle state, preserving strict bounds on interrupt responsiveness.
- **Adaptive WFI.** Brief poll for imminent work, then yield, then park
  (KVM halt-polling style). A completely idle guest should consume almost no
  host CPU; a small configurable polling budget serves latency-sensitive
  server workloads.

## 9. QMP-compatible management

A useful QMP subset over a local Unix domain socket, before any independent
REST API. Phase one: `qmp_capabilities`, `query-version`, `query-status`,
`query-cpus-fast`, `query-memory-size-summary`, `query-block`,
`query-blockstats`, `query-machines`, `query-cpu-definitions`,
`query-commands`, `stop`, `cont`, `system_reset`, `system_powerdown`,
`quit`. Phase two: asynchronous lifecycle events, snapshot commands, guest
memory inspection, device discovery and configuration, resource statistics,
and vendor-specific JIT/MMU statistics. Path toward existing QEMU automation,
VM orchestration, CI infrastructure and eventually libvirt.

## 10. Persistent translation cache

Boot and CI re-encounter identical machine code (kernel, glibc, systemd,
GCC, LLVM, Python, Git, OpenSSL, PostgreSQL). Start with cached translation
hotness profiles — simpler, and it improves T2 promotion decisions — then an
immutable compiled-code cache keyed on guest instruction bytes, CPU profile,
translation context, guest PC assumptions, host CPU features, JIT and ABI
version and compilation policy, with host pointers reconstructed safely on
load. Cached machine code is a sensitive executable artifact: private to a
trust domain, with strict ownership, integrity, compatibility and W^X
controls. [DESIGN.md](../DESIGN.md) already gates this on cold-heavy
profiling; §5 supplies that profiling.

## 11. VM snapshots and rapid restore

- **Disk snapshots.** The QCOW2 implementation already provides much of the
  mechanism.
- **Full machine snapshots.** Save AArch64 register and system-register
  state, guest RAM, GIC, timer, VirtIO queue and device configuration,
  firmware variables and clock/lifecycle state. Do not save host machine-code
  pointers, JIT state, host fd numbers, io_uring internals or thread
  identities; reconstruct them on restore. Incremental dirty bitmaps land
  here.
- **Rapid restore for CI.** `--restore` a booted, provisioned, SSH-ready
  image with copy-on-write mappings, demand paging and selective prefetching.
  Clones must handle entropy reseeding, unique machine identity, credentials,
  network identity, clock adjustment and outstanding external connections.
  Eliminating repeated boot and provisioning may be worth more than another
  20% of instruction speed. Live migration deferred until this matures.

## 12. Selective translation and accelerator work

- **AdvSIMD / FP tail.** Lift remaining AdvSIMD/FP edge-case forms only when
  `fb_top` profiling identifies hot workloads.
- **CPU profile expansion.** Pointer authentication and Branch Target
  Identification first, then SVE/SVE2 at 128/256-bit guest lengths and MTE,
  each gated on an opcode-coverage audit. Never advertise a feature whose
  complete observable behaviour is not implemented (EL2 and SME not planned).
- **KVM shadow acceleration.** Expand `-accel kvm` beyond single-page memory
  loops only where measured workload coverage and VM transition cost justify
  it.

## 13. Firmware and ACPI compatibility

ACPI and enhanced firmware compatibility for guests and tooling that expect
it. This revises the device-tree-only stance recorded in
[DESIGN.md](../DESIGN.md) ("there is no `fw_cfg` and no ACPI"); update that
document when the work starts.

## 14. Production hardening

- **Host coverage.** Measure sustained server throughput, recovery, isolation
  and resource bounds on both Intel and AMD hosts under mixed workloads.
  `tools/check-host --report` records what a given host has.
- **Formal qualification.** Extend the [mixed workloads](benchmark.md#sustained-load)
  and [planned workloads](benchmark.md#planned-workloads) into 24-hour,
  7-day and 30-day qualification runs on Ubuntu 26.04 LTS and Alpine,
  including PostgreSQL integrity verification, real-world CI workloads,
  repeated reboots and an idle overnight check. Verify resource bounds and
  data integrity after reboot, and publish machine-readable per-release
  results.
- **Security review.** Complete a full emulator security review, extended to
  the isolation architecture of §7.

## Considered and deferred

| Item | Disposition |
|---|---|
| VFIO device passthrough | Deferred. Sequence: native accelerated VirtIO → vhost-net → vhost-user → hardware vDPA investigation → VFIO. Software-MMU and code-invalidation semantics must be settled first; interesting research direction, not a prerequisite for beating QEMU TCG. |
| vhost-user, hardware vDPA | After vhost-net proves out (§3). |
| NUMA-aware execution | Revisit with guest RAM backing (§6). |
| VirtIO-SCSI | P3; only if large-disk configurations demand it. |
| Live migration | Deferred until snapshots mature (§11). |
| Full QEMU CLI compatibility | Demand-driven subset only; unsupported options fail with a clear error (current policy). |
| AArch32, other host or guest ISAs | Non-goals (README). |
| Legacy IDE/network controllers, USB, audio, graphics acceleration | Out of scope. |
| Windows/macOS guest compatibility | Deferred; the target is unmodified AArch64 Linux servers. |
| Arbitrary virtual PCIe topology | Deferred. |
| Deterministic replay | Separate future project. |