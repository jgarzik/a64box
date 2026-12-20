# Experiment log

Running record for the isolation and fastmem research. Each entry states the
hypothesis, the measurement and the verdict, so a later session continues from
data instead of rediscovering the terrain. Decisions that change the product go
to [roadmap.md](roadmap.md); this file keeps the evidence.

Measurement host: Intel Core Ultra 9 285K (GenuineIntel), kernel
6.8.0-155-generic, Ubuntu. `/dev/kvm` is read/write for an ordinary user. PKU
and OSPKE are present. Nothing here is measured on an AMD host.

## Source under test

`userspace-mmu-faults.md` ranks nine user-space fault mechanisms for a64box and
proposes an architecture built on protection keys and hardware virtualization.
It states it could not retrieve DESIGN.md or the implementation, and labels its
cost ordering "qualitative estimates, not measured a64box benchmarks". Every
claim in it is therefore treated as a hypothesis, not a finding.

## E1. Protection keys are available here but not guaranteed

**Hypothesis.** MPK is attractive for a64box, and PKU is not part of the
x86-64-v3 baseline the project mandates.

**Measurement.** `pku` and `ospke` both appear in `/proc/cpuinfo` flags on this
host. Neither is in the baseline that `.cargo/config.toml` enables or that
`host.rs` verifies, and `tools/check-host --report` now lists them separately.

**Verdict.** Viable here, unguaranteed in general. Any protection-key work must
detect at runtime and degrade, never assume. Consistent with the source
document, which reaches the same conclusion independently.

## E2. userfaultfd is restricted and the cited feature does not exist here

**Hypothesis.** `userfaultfd` read-write protection mode makes it close to a
conventional externally managed MMU.

**Measurement.** The kernel is 6.8.0-155. The document places read-write
protection notifications at "Linux 7.2", a release this host cannot have.
`/proc/sys/vm/unprivileged_userfaultfd` is `0`, so an unprivileged process
needs `CAP_SYS_PTRACE` to create a descriptor at all.

**Verdict.** Unavailable on this host, and the version the document cites could
not be confirmed. Recorded as unavailable rather than as a negative result:
this says nothing about whether the mechanism would work elsewhere. The source
document itself calls userfaultfd "complementary ... rather than a complete
replacement", since it mediates pages rather than individual operations, so
effort here is deprioritized.

## E3. /proc/cpuinfo cannot establish the x86-64-v3 baseline

**Hypothesis.** A host report can be derived from `/proc/cpuinfo`.

**Measurement.** `lzcnt` does not appear in this host's flag list at all,
although the kernel exposes it on leaf `0x8000_0001` ECX bit 5 and `host.rs`
checks it in assembly from `.preinit_array` before any compiled Rust runs.

**Verdict.** False. `tools/check-host --report` therefore does not re-derive
the baseline from cpuinfo. It reports the gate as passed when `a64box
--version` runs at all, which is the authoritative check, and lists only the
optional features that differ between vendors.

## E4. The software MMU's slow path is already rare

**Hypothesis.** Fastmem and protection keys are worth building because
a64box pays for translation often enough that removing it wins.

**Measurement.** Boot the Ubuntu Server 26.04.1 arm64 kernel from the ISO's
`vmlinuz` and `initrd` with `-m 2048 -smp 4 -cpu neoverse-n1` and
`A64BOX_STATS`. Counters are cumulative, so the final line is the total. Over
2,625,082,631 guest instructions in about 57 seconds of host wall time:

| Counter | Value | Share |
|---|---:|---:|
| Guest instructions | 2,625,082,631 | |
| TLB page walks (`misses`) | 1,699,638 | 0.065%, one per 1,544 instructions |
| Interpreter steps (`t0`) | 8,786,424 | 0.33% |
| JIT fallbacks (`jfb`) | 8,786 | 0.0003% |
| JIT blocks compiled | 33,037 | 534 ms compile, 56 MiB code |
| JIT block executions (`jex`) | 2,313,766 | 1,134 instructions each |
| TLB page flushes | 205,568 | |

**Verdict.** The premise is only half right. The *slow* path is already rare,
so a mechanism whose payoff is avoiding page walks has little to avoid: at
1,699,638 walks, even a fault costing thousands of cycles is amortized over
1,134 instructions per JIT block. What fastmem would actually remove is the
*hit* path, the per-access lookup that runs on the other 99.935% of the time.
Frequency data cannot bound that. Only host-time attribution can, which is E5.

**Caveat.** This guest aborted on a multipath configuration error, so the
profile is kernel boot, not the sustained server load the project targets. Boot
is translation-heavy early and I/O-heavy later; the mix differs from months of
PostgreSQL. Treat these rates as one point, not the distribution.

## E5. Under sustained load the emulator is 1.28% of host time

**Hypothesis.** The per-access translation path is expensive enough that
removing it, or protecting it, changes the picture.

**Measurement.** Build a symbolized release binary into a separate target
directory (`CARGO_PROFILE_RELEASE_DEBUG=1`, `CARGO_PROFILE_RELEASE_STRIP=none`)
so the repo's stripped binary is untouched, then `perf record -F 999 -g` two
workloads. The release profile strips symbols, so the debug and strip
overrides are both required before any symbol resolves.

| Phase | JIT-generated code | a64box itself | kernel | libc |
|---|---:|---:|---:|---:|
| Kernel boot | 57.42% | 31.97% | 8.83% | 1.61% |
| Sustained mixed load | 98.27% | 1.28% | 0.18% | 0.06% |

The sustained workload is four BusyBox arithmetic loops plus two `dd` streams
in the initramfs shell reached with `break=pre-multipath`, on 4 vCPUs.

Within the boot phase the emulator's own time is spread across
`JitCache::lookup_entry` (5.56%), `jit_ldxr` (4.05%), `Cpu::resolve` (2.21%),
`atomic_load_exclusive` (1.53%) and `TlbTable::grow` (0.74%). Under sustained
load the largest remaining emulator entries are `Cpu::run` (0.25%),
`jit_stp_slow` (0.22%) and `JitCache::lookup_entry` (0.21%); `Cpu::resolve`
falls below 0.05% and does not appear.

**Verdict.** The translation path is not the bottleneck, and the two phases
disagree sharply about where time goes. Boot is emulator-heavy because it
translates and compiles. Steady state is almost entirely native: the guest runs
at 98.27% and the whole emulator, MMU included, costs 1.28%.

That inverts the source document's priorities. Fastmem (T2), protection-key
domains (T1) and software fault isolation (T5) all attack the memory-access
path. Under sustained load that path is already native and the emulator's share
of it is about one percent, so adding domain switches, bounds checks or fault
recovery to it costs more than it could save. All three are deferred.

T6 moves the other way. A separate executor process is affordable precisely
because the executor is 98% native and supervisor crossings are rare, so an
IPC-per-exit model has little to amortize. T3 loses its performance motivation
entirely; whatever value hardware virtualization retains here is isolation, not
speed.

**Caveats.** The workload is BusyBox loops and `dd` in an initramfs, not the
PostgreSQL-under-mixed-load target; it is CPU and memory bound but lacks a real
server's syscall and I/O mix. The boot-phase guest aborted on a multipath
configuration error before reaching a shell. Everything here is one Intel host.
perf attributes JIT code to the code arena without symbol names, so this splits
native from emulator work, which is what these theories need, but it cannot say
which guest instructions are hot. It also cannot bound the inline translation
cost: the software-TLB hit path, block dispatch and register spills are emitted
inside JIT-generated code and counted there as guest work, so "the whole
emulator, MMU included, costs 1.28%" measures out-of-line emulator code only.
The fastmem and SFI deferrals that leaned on this figure are provisional
pending the attribution work in [roadmap.md](roadmap.md).

## E6. One supervisor crossing costs about 3.3 microseconds

**Hypothesis.** T6 is affordable if a supervisor and executor crossing is cheap
enough that rare exits dominate.

**Measurement.** Ping-pong two processes over shared memory plus two eventfds,
which is the wakeup path the source document proposes: one process writes a
request into shared memory, signals an eventfd, and the other services the
request and signals back. The mechanism is symmetric; `tools/bench-ipc` times
supervisor-initiated crossings. The payload lives in shared memory, so only
the two wakeup syscalls are timed. 20,000 round trips after a 2,000-iteration
warm-up, dropping the first 500:

| Statistic | Round trip |
|---|---:|
| p50 | 3.31 us |
| p90 | 4.33 us |
| p99 | 4.60 us |
| min | 2.57 us |
| max | 1341 us |

The maximum is a scheduler preemption, not the mechanism.

**Verdict.** The crossing is cheap in absolute terms and, more usefully, it is
the *same order of magnitude* as the alternatives it would replace: a host
SIGSEGV delivery and recovery, or a KVM exit to the supervisor. So T6 does not
trade performance for isolation the way the source document's cost ordering
implies. It buys a genuine hardware-enforced address-space boundary at roughly
the price of a hardware fault, which is why E5 promoted it while demoting the
mechanisms that add cost to a path that is already native.

This is a cost measurement, not a viability verdict. The decisive number is
still missing: how many crossings a real workload needs. E4 counted TLB walks
and JIT fallbacks but not MMIO exits, and MMIO is what would actually cross.

**Caveats.** Timed from Python, so the figure includes interpreter overhead per
syscall and is an upper bound on the true cost. Two processes on one host, not
the shared-memory ring buffer a real implementation would use. One Intel host.

**Reproducibility.** The harness is committed as `tools/bench-ipc` and runs
the documented protocol: 2,000 warm-up crossings, then 20,000 timed ones,
dropping the first 500. A re-run on this host (python 3.12.3, kernel
6.8.0-155-generic, under `nice`) gave p50 3.48 us, p90 3.59, p99 3.79, min
2.83, max 566.65: the same mechanism, run-to-run variation of a few hundred
nanoseconds against the run above, and the usual preemption outlier at the
max.

## E7. Multiqueue virtio-net matches 1Q latency and beats QEMU 8.2.2 by 2.3x-5.3x

**Hypothesis.** Auto-scaling `virtio-net` to `queues=min(smp, 63)` with
flow-sharded `UserNet` workers (`workers=queues`) distributes Linux RX/TX
queues across vCPUs, passes live `ethtool` CVQ reconfiguration without
regressions relative to single-queue (`mq=off`), and stays faster than QEMU
8.2.2 on every `tools/bench-net` stage.

**Measurement.** Ubuntu 26.04 LTS arm64 (`neoverse-n1`, 4 vCPUs, 2 GiB RAM),
sequential runs with no `nice` on one host. First, PCI transport (`virtio-net-pci`)
comparing `mq=off` (1Q), `queues=4,workers=1` (MQ4-W1), and the auto-scaled
default `queues=4,workers=4` (MQ4-W4), 2-run medians:

| Stage | PCI 1Q | PCI MQ4-W1 | PCI MQ4-W4 |
|---|---:|---:|---:|
| `boot_to_ssh` | 17.82s | 16.34s | 16.48s |
| `net_hostfwd_http` | 0.18s | 0.19s | 0.17s |
| `net_hostfwd_tls` | 0.08s | 0.08s | 0.07s |
| `net_bidi_churn` | 0.15s | 0.16s | 0.15s |
| `net_outbound_nat` (32 MiB) | 2.20s | 2.29s | 2.23s |
| `net_udp_burst` (400 pkt) | 0.81s | 0.85s | 0.86s |
| `total_s` | 30.05s | 28.89s | 29.29s |
| `peak_rss_mib` | 1618 MiB | 1677 MiB | 1665 MiB |

Second, matched MMIO A/B against QEMU 8.2.2 (default auto-scaled MQ4-W4 on
a64box, 2-run medians, alternating order):

| Stage | a64box | QEMU 8.2.2 | Speedup |
|---|---:|---:|---:|
| `boot_to_ssh` | 16.68s | 59.75s | 3.58x |
| `net_hostfwd_http` | 0.18s | 0.85s | 4.71x |
| `net_hostfwd_tls` | 0.08s | 0.18s | 2.31x |
| `net_bidi_churn` | 0.15s | 0.71s | 4.76x |
| `net_outbound_nat` (32 MiB) | 2.61s | 11.19s | 4.28x |
| `net_udp_burst` (400 pkt) | 0.99s | 5.23s | 5.30x |
| `total_s` | 30.65s | 117.16s | 3.82x |
| `peak_rss_mib` | 1676 MiB | 2227 MiB | 0.75x RSS |

Third, `tools/bench-net --check-mq` on both `virtio-net-pci` (MSI-X) and
`virtio-net-device` verified `ethtool -l` reporting `max=4 cur=4`, 16 concurrent
flows hitting all 4 RX and 4 TX queues (`active_rx=4 active_tx=4`), live
`ethtool -L` resizes (`4 -> 2 -> 1 -> 4`), global and per-queue `ethtool -C`
coalescing, dynamic `ethtool -K` offload toggles, and live MAC changes over
the control virtqueue.

**Verdict.** Confirmed, with one key bug surfaced and fixed by the measurement.
Initial MQ4-W4 runs stalled on ~50% of 32 MiB outbound NAT transfers (20-58s)
while 1Q and MQ4-W1 did not. Guest `ss -tinp` showed out-of-order segments
(`rcv_ooopack`) with zero host retransmits or RX drops: Linux transmitted
consecutive ACKs for a single TCP flow across different TX queues, and an
older ACK arriving via the cross-shard inbox overwrote `guest_window` with a
larger earlier window, causing the user-mode TCP stack to send past Linux's
receive window. Enforcing RFC 9293 section 3.10.7.4 window-update ordering
(updating `guest_window` only when `ack` advances or taking `max` on equal
`ack`) and draining cross-shard inbox frames before local TX batches eliminated
the stall across all 10 post-fix MQ4-W4 runs (2.23-2.66s on every 32 MiB
transfer).

On single-stream and light-concurrency workloads, MQ4-W4 stays within noise of
1Q while enabling 4-queue parallelism and full CVQ control.

**Caveats.** `bench-net` exercises short bursts and one 32 MiB download rather
than sustained multi-stream saturation across many connections, so it proves
MQ correctness and non-regression rather than peak aggregate scaling across
dozens of concurrent flows. `UserNet` only; single-fd TAP remains on one
worker until `IFF_MULTI_QUEUE`. Two runs per configuration on one host.

**Reproducibility.** Run `tools/bench-net --only a64box --runs 1
--net-transport pci --check-mq` (and `mmio`), the three `--runs 2
--net-transport pci` variants (`--no-mq`, `--net-queues 4 --net-workers 1`,
`--net-queues 4 --net-workers 4`), and `tools/bench-net --runs 2
--net-transport mmio` for the QEMU A/B comparison.

## Theory queue

Each theory below gets a baseline, a measurement and a verdict before it
influences anything. None is merged on assertion.

| # | Theory | Smallest decisive experiment | Status |
|---|--------|------------------------------|--------|
| T1 | A protection-key domain switch is cheap enough to sit on a hot path | Measure `WRPKRU` round-trip cost; measure how often a64box would need a switch | **deferred (provisional)** — E5 bounds out-of-line emulator time only; the inline path is unmeasured |
| T2 | A costly fault wins if it removes instructions from many later accesses | Measure host SIGSEGV delivery and recovery cost against a64box's real TLB-miss and MMIO rate | **deferred (provisional)** — E4 gives the rate; E5's no-headroom reading covers out-of-line code only |
| T3 | Running translated code inside a small KVM guest beats exiting to the supervisor | Measure `KVM_RUN` entry and exit cost against T1 and T2 dispatch | performance motivation gone per E5; only isolation value remains |
| T4 | userfaultfd can back lazy guest RAM and dirty tracking | Blocked by E2 on this host | unavailable |
| T5 | Sandbox-relative addressing costs only a few extra instructions in T1 | Count emitted instructions for the current memory path against an SFI variant | **deferred** — same reasoning as T1 and T2 |
| T6 | A separate executor process is affordable if IPC crossings stay rare | Measure IPC crossing cost against the current exit frequency | **survivor** — E6 prices a crossing at 3.3 us; crossing count still unmeasured |

E4 settled the demand side: faults and exits are rare in frequency. E5 settled
the supply side for out-of-line code: under sustained load the emulator's own
code is 1.28% of host time, while the inline translation path remains
unmeasured. Together they defer the mechanisms that would add cost to the
out-of-line path, and they leave one worth testing.

## Next smallest experiment

E6 priced the crossing at 3.3 us but could not price the workload. The missing
number is how many crossings a real guest needs, because that is what decides
whether T6 is affordable: at 3.3 us each, 1,000 crossings per second cost 0.33%
of a core and 100,000 cost 33%.

The smallest decisive step is to count MMIO exits during the sustained workload
E5 already runs, which needs a counter a64box does not have yet. Counting them
is cheaper and more informative than building a prototype executor, and it is
the number every isolation mechanism's cost estimate depends on.