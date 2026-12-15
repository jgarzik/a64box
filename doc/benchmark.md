# Benchmarking against QEMU

`tools/bench` times cold boots and checked guest workloads on armemu and on
QEMU's TCG with matched machine configurations.

## Configuration

Both engines boot the same Ubuntu Server 26.04.1 kernel and initramfs with
matching `-smp` (default 1, up to 8), `-cpu` (`cortex-a57` or
`neoverse-n1`), 2048 MiB RAM, a GICv2, a serial console and the command
line `console=ttyAMA0 break=pre-multipath quiet`. QEMU runs `virt-8.2`.
armemu exposes fewer peripherals, so boot times compare the complete
configurations, device discovery included.

Compare against a pinned QEMU release built with its default TCG backend.

```bash
./configure --target-list=aarch64-softmmu --disable-docs --disable-werror \
    --disable-gtk --disable-sdl --disable-tools --disable-user \
    --disable-download
ninja -C build qemu-system-aarch64
```

## Run

Prepare the boot files as the [user guide](user-guide.md) shows and build the
release binary. Run on an otherwise idle host, pinned to one CPU from the
allowed affinity set.

```bash
taskset -c 2 tools/bench target/ubuntu --runs 6 \
    --qemu /path/to/qemu/build/qemu-system-aarch64 > samples.jsonl
```

Each run starts a fresh process with an empty translation cache and a warm
host file cache. Engines alternate order between rounds. Pass `--smp N`
(1–8) to benchmark parallel workloads across vCPUs, `--cpu cortex-a57` or
`--cpu neoverse-n1` to compare profiles, `--only qemu` or `--only armemu`
to measure one engine, and `--armemu PATH` to select a binary.

## Measurements

- **Boot.** Elapsed time from launch to the BusyBox prompt. This runs the
  distribution `/init` up to the rescue hook before storage discovery.
- **SHA-512.** Four hashes of the guest's `sha512sum` binary.
- **gzip.** Four gzip round trips of BusyBox, verified with SHA-512.
- **Host CPU time** for the whole run and **peak resident memory** from
  `VmHWM` just before guest shutdown.

The harness verifies the kernel version, the architecture, `init` as PID 1,
every digest and a clean PSCI power-off. A failed check aborts the run.
Each workload includes process startup and serial command handling.

## Output

Stdout carries one JSON line per sample, then the medians and the
armemu-to-QEMU ratios. Stderr carries the shell transcript as evidence. The
exit status is non-zero when any armemu median exceeds the QEMU median by
more than 10%.

## Hardware MMU comparison

Use `--kvm` to include the experimental x86 KVM backend. The AArch64 QEMU
baseline on this host uses TCG. The three-way harness rotates launch order
each round. With `--only armemu --kvm` it compares just the two armemu modes.

```bash
taskset -c 2 tools/bench target/ubuntu --runs 3 --kvm
taskset -c 0-7 tools/bench target/ubuntu --runs 3 --kvm --smp 4 --cpu neoverse-n1
taskset -c 2 tools/bench-mmu --runs 3
```

`tools/bench-mmu` builds a bare-metal image for each pattern and runs
the same image on all three engines. It times the whole process, including
startup and construction of a 4,096-page ring in a 1 GiB ARM block.
The guest follows 33,554,432 dependent pointers, checks its return address
after each batch, and verifies the sum of all addresses. Sequential visits
use page stride 1. Permuted visits use stride 2,053. The churn case adds
a full local TLBI and barriers every 65,536 loads. This tests translation
invalidation cost with stable descriptors. `tools/archtest --kvm` separately
checks actual remapping and SMP shootdowns.

The microbenchmark enables counters for both armemu modes and rejects a
KVM run with no shadow fills or fewer than 67,108,864 instructions retired
in the VM. This prevents ring setup alone from passing the check. Compare
`kvm_t1` and `kvm_t2` with the guest's 134,217,728 inner-loop instructions.
For Linux workloads take a separate coverage sample with `ARMEMU_STATS`.
A KVM launch alone says little about the fraction of time spent in KVM.

## Method

- Compare against contemporary QEMU on equivalent configurations. Label
  separately any gain that comes from different virtual hardware or a
  different CPU feature profile.
- Record the QEMU version and build options, armemu commit, host CPU,
  kernel, governor, affinity, guest image and machine settings with every
  published result.
- Report distributions over repeated runs, with cold and warm translation
  caches, and memory and CPU use beside throughput.
- Prefer end-to-end workloads over microbenchmarks. Do not multiply
  overlapping gains; apply Amdahl's law to measured cost fractions.
- Compare physical ARM hardware for context, not as the baseline.

## Elaborate A/B E2E suites (Storage, Net, FP/SIMD, CI, Alpine, PostgreSQL)

Provision reusable, SHA-256 verified guest testbeds once under `~/.cache/armemu`
(preserved across `cargo clean`):

```bash
tools/guest-prep
```

This creates:
- `~/.cache/armemu/alpine/` — Alpine Linux aarch64 `virt` microVM (`musl`).
- `~/.cache/armemu/ubuntu-26.04/` — Ubuntu 26.04 LTS arm64 cloud image
  (`base.qcow2` with `fio`, `gcc`, `numpy`, `ffmpeg`, `nginx`, `git`, `sqlite3`,
  `zstd`, `openssl`, `postgresql` pre-installed).

All suites below run alternating armemu vs QEMU TCG rounds on disposable CoW
overlays, verify exact data/oracle digests and `qemu-img check`, and fail
non-zero if armemu is slower than QEMU on any stage:

- **`tools/bench-alpine`**: Alpine Linux aarch64 (`musl` libc) microVM boot,
  raw + QCOW2 SHA-256 I/O, UserNet DHCP + 16 MiB HTTP verification, Linux
  container primitives (`overlayfs` + `unshare` PID/UTS/mount namespaces), and
  live in-place PSCI `reboot` with persisted disk verification.
- **`tools/bench-storage`**: Multi-drive raw + compressed-backing QCOW2 CoW
  `fio` (`crc32c` verified sequential 64K + 4-job random 4K + `fsync` storm),
  ext4 1,200-file metadata/fsync tree, deliberate unclean `SIGKILL` crash
  recovery + ext4 journal replay + `fsck.ext4 -fn` + `qemu-img check`.
- **`tools/bench-net`**: Concurrent `hostfwd` HTTP & TLS HTTPS (`nginx`),
  24-stream bidirectional echo + half-close + 32× abrupt `RST` churn +
  slow-reader backpressure, 32 MiB outbound NAT + 60 requests, and 400-packet
  UDP echo burst.
- **`tools/bench-fp`**: OpenBLAS/NumPy `f64`/`f32` GEMM, linear solve, SVD,
  and 2D FFT; compiled AArch64 C N-body, Mandelbrot, 2D Jacobi PDE, and trig
  kernels; strict IEEE-754 rounding-mode/FMA/subnormal/NaN/`fenv` oracle; and
  `ffmpeg` NEON encode/decode SHA-256 framehash — all cross-checked bit-exact
  against QEMU.
- **`tools/bench-ci`**: Parallel 32-unit `gcc -O2` C project build + pthreads,
  signals, and `mmap`/`mprotect` test suite; 100-commit `git` + `fsck` +
  `tar | zstd` round-trip; and OpenSSL + SQLite 40k-row + Python3 stdlib
  workload with cross-engine digest verification.
- **`tools/bench-pg`**: Host-to-guest PostgreSQL E2E harness (`psql`/`pgbench`
  over `hostfwd :5432`) exercising bulk `COPY` SHA-256, concurrent OLTP RW/RO,
  analytical joins/JSONB queries, and reboot durability + `qemu-img check`.

```bash
tools/bench-alpine --runs 2
tools/bench-storage --runs 2
tools/bench-net --runs 2
tools/bench-fp --runs 2
tools/bench-ci --runs 2
tools/bench-pg ~/.cache/armemu/ubuntu-26.04 --runs 2 --json-out pg-results.json
```

## Planned workloads

| Workload | Measures |
|---|---|
| Kernel and OS boot | Time to defined guest readiness |
| SPEC CPU, open CPU suites | Sustained integer and FP performance |
| Kernel, GCC/LLVM and Rust builds | CI wall time |
| PostgreSQL pgbench, Redis | Server throughput and contention |
| STREAM, pointer chasing, lmbench | Memory throughput and latency |
| hackbench, futex tests | Scheduling and SMP scaling |
| OpenSSL speed, vector kernels | Crypto and SIMD |
| fio, iperf3 | Storage and network |
| Concurrent VM boots and builds | Density and aggregate throughput |
| stress-ng, mixed server load | Soak reliability and resource bounds |

Scale from 1 to 32 vCPUs where the host allows. For engine work, also
record host instructions and cycles per guest instruction, compile latency,
code size, dispatch overhead, TLB misses, shadow faults, VM exits and
code-cache occupancy.

## Targets

Ambitions relative to QEMU TCG. None is a measurement.

| Workload | Target speedup |
|---|---:|
| Cold boot | 1.5–2x |
| General CPU and compilation | 2–3x |
| Memory-intensive | 2–4x |
| SIMD and crypto | 2–5x |
| Optimized hot loops | 3–6x |

Correctness and stability must at least match QEMU within tested scope.
