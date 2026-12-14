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

## Host-to-guest PostgreSQL E2E benchmark

`tools/bench-pg` drives real host `psql` and `pgbench` (from
`postgresql-client`) over rootless UserNet `hostfwd` (`:5432`) into an
unmodified Ubuntu 26.04 aarch64 guest running PostgreSQL on a disposable QCOW2
CoW overlay, alternating armemu and QEMU TCG. It exercises SMP CPU, VirtIO-Blk
(QCOW2 + WAL `fsync`), and VirtIO-Net simultaneously across bulk `COPY`
round-trip SHA-256 verification, concurrent OLTP read-write and read-only
transactions, analytical joins/sorts/JSONB queries with cross-engine digest
checks, and a full reboot durability check followed by `qemu-img check`.

```bash
# Prepare a reusable PostgreSQL QCOW2 base overlay once:
tools/bench-pg target/ubuntu-installed \
    --prepare-base target/ubuntu-installed/ubuntu-26.04-pg.qcow2

# Run matched alternating armemu vs QEMU A/B rounds:
tools/bench-pg target/ubuntu-installed --runs 2 --json-out pg-results.json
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
