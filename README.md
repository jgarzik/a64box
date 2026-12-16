# a64box

[![CI](https://github.com/jgarzik/a64box/actions/workflows/rust.yml/badge.svg)](https://github.com/jgarzik/a64box/actions/workflows/rust.yml)
[![Release](https://img.shields.io/github/v/release/jgarzik/a64box)](https://github.com/jgarzik/a64box/releases)
[![crates.io](https://img.shields.io/crates/v/a64box.svg)](https://crates.io/crates/a64box)
[![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)
[![MSRV: 1.96](https://img.shields.io/badge/rust-1.96%2B-orange.svg)](Cargo.toml)

a64box is a fast, pure-Rust full-system AArch64 emulator for x86-64-v3 Linux
hosts. It targets `qemu-system-aarch64` workloads — ARM servers, kernel
development, and CI runners — without QEMU's host-portability overhead.

By specializing for one host ISA (`x86-64-v3` Linux), a64box can use every
x86-64-v3 instruction, CPU feature, and Linux kernel facility directly:

- Two-tier x86-64 JIT (fast single-pass `T1` + Cranelift `T2`) with native
  NEON/FP/Crypto lowering and a reference interpreter oracle.
- Optional x86 KVM shadow page tables (`-accel kvm`) for translated memory
  loops, with the software MMU retained as the default.
- Guest SMP (1–64 vCPUs, GICv2 or GICv3) with precise exceptions,
  architectural memory ordering, and `cortex-a57` / `neoverse-n1` CPU
  profiles.
- Modern VirtIO block (`raw` and R/W `qcow2`), network (rootless `user` NAT
  and `tap`), and RNG devices over MMIO and PCI Express, backed by Linux
  `io_uring`.
- Boots a kernel directly, or an unmodified cloud image through UEFI firmware.
- Debugging of guest kernels with GDB (`-s`, `-S`, `-gdb`): breakpoints
  (including before page tables are enabled), watchpoints (`watch`, `rwatch`,
  `awatch`), and per-vCPU threads.
- Drop-in QEMU `virt` command-line compatibility.

The yardstick is an unmodified Ubuntu AArch64 server running PostgreSQL
under mixed load for months.

## Performance

Median wall times against QEMU 8.2.2 (TCG) on an Intel Core Ultra 9 285K with
4 vCPUs (see [doc/benchmark.md](doc/benchmark.md) for methodology and
reproduction with `tools/bench` and `tools/bench-ci`):

| Workload | a64box | QEMU | Speedup |
|---|---:|---:|---:|
| Ubuntu 26.04 kernel boot to initramfs shell | 1.5 s | 3.4 s | 2.3x |
| Ubuntu 26.04 boot to SSH | 17.4 s | 62.2 s | 3.6x |
| Parallel C build and tests | 3.7 s | 9.4 s | 2.5x |
| git, tar and zstd | 5.3 s | 26.9 s | 5.1x |
| OpenSSL, SQLite and Python | 1.8 s | 7.1 s | 3.9x |

## Host requirements

- **CPU & OS:** x86-64-v3 Linux (`AVX2`, `BMI1`, `BMI2`, `FMA`, `F16C`,
  `MOVBE`, `LZCNT`, `CMPXCHG16B`). Optional `AES-NI`, `PCLMULQDQ`, and
  `SHA-NI` accelerate guest ARMv8 Crypto automatically.
- **Runtime / build:** glibc 2.34+ and libgcc for prebuilt binaries (single
  binary, no extra runtime files); Rust 1.96+ (2024 edition) to build from
  source.
- **Accelerator:** No privileges or KVM required by default; `-accel kvm`
  requires read/write access to `/dev/kvm`.

## Goals

- Run unmodified AArch64 operating systems and applications under sustained,
  parallel load for weeks.
- Stay architecturally correct: precise exceptions, SMP memory ordering, and
  floating-point semantics come before speed.
- Accept common QEMU `virt` command lines and boot flows.
- Beat contemporary QEMU TCG on matched, reproducible end-to-end workloads.

## Non-goals

- Hosts other than x86-64-v3 Linux, or guests other than AArch64.
- User-mode emulation in the style of `qemu-user`.
- A kernel-boot demo. Booting Linux is a milestone, not the product.

## Quick start

Each [release](https://github.com/jgarzik/a64box/releases) ships a `.deb`, an
`.rpm`, binary and source tarballs with GitHub build provenance attestations,
a container image at `ghcr.io/jgarzik/a64box`, and the crate can be installed
with `cargo install --locked a64box`. See the
[admin guide](doc/admin-guide.md#install).

To build from source, install Rust 1.96 or newer. Then boot an arm64 `Image`
with an initramfs:

```bash
cargo build --release --locked
target/release/a64box -kernel Image -initrd initrd \
    -cpu neoverse-n1 -smp 4 -append "console=ttyAMA0" -m 2048
```

Add `-accel kvm` to try hardware address translation on supported hosts
with read/write access to `/dev/kvm`. The guest remains AArch64. See the
[user guide](doc/user-guide.md) for coverage and limitations.

The serial console uses stdin and stdout. See the
[user guide](doc/user-guide.md) for all options, disks, networking, and
extracting Ubuntu boot files with `tools/ubuntu`.

For development, run the test suite and bare-metal checks:

```bash
cargo fmt --check
cargo test --release --locked
tools/check-entry
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for differential testing
(`tools/difftest`, `tools/risu`, `tools/archtest`), fuzzing, soak tests,
and debugging (`A64BOX_STATS`, `A64BOX_DEBUG`).

## Documentation

| Reader | Start here |
|---|---|
| Users | [doc/user-guide.md](doc/user-guide.md): options, disks, networking, boot files |
| Admins | [doc/admin-guide.md](doc/admin-guide.md): install, host setup, operations |
| Security | [SECURITY.md](SECURITY.md): supported versions, threat model, private reporting |
| Developers and agents | [CONTRIBUTING.md](CONTRIBUTING.md): setup, test suites, debugging |
| Architects | [DESIGN.md](DESIGN.md): layers, invariants, trade-offs |
| Planning | [doc/roadmap.md](doc/roadmap.md): remaining milestones and open work |
| Performance | [doc/benchmark.md](doc/benchmark.md): measurement against QEMU |

## License

Original a64box code uses [GPL-3.0-only](LICENSE).
