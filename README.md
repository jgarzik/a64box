# armemu

armemu is a full-system AArch64 emulator for x86-64 Linux hosts. It aims to
replace `qemu-system-aarch64` for common ARM guest, kernel development,
server and CI runner workloads, and to run them substantially faster than
QEMU's TCG.

QEMU pays for host portability. armemu supports one host ISA, so every x86-64
instruction, CPU feature and MMU technique is available to it:

- Dynamic translation specialized for the AArch64-to-x86-64 pair.
- Guest address translation on the x86 MMU, optionally inside KVM.
- Adaptive compilation with guest registers held across blocks.
- Scalable guest SMP and modern VirtIO devices.

The yardstick is an unmodified Ubuntu AArch64 server running PostgreSQL
under mixed load for months.

## Goals

- Run unmodified AArch64 operating systems and their applications under
  sustained, parallel load for weeks.
- Stay architecturally correct: precise exceptions, SMP memory ordering and
  floating-point semantics come before speed.
- Accept common QEMU `virt` command lines and boot flows.
- Beat contemporary QEMU on matched, reproducible end-to-end workloads.

## Non-goals

- Hosts other than x86-64, and guests other than AArch64. The first
  supported host is Ubuntu on Intel and AMD CPUs.
- User-mode emulation in the style of `qemu-user`.
- A kernel-boot demo. Booting Linux is a milestone, not the product.

## Status

armemu is an early prototype. A Cranelift x86-64 JIT (`T2`, dual-mapped W^X
code cache, inline software TLB, tail-call block chaining and async
background compilation) backed by a Rust reference interpreter (`T0`)
executes 1–8 vCPUs (SMP) at EL0 and EL1 on a minimal `virt` board with a
GICv2, generic timers, PL011 console, PL031 RTC and PSCI, supporting both
`cortex-a57` (default) and `neoverse-n1` (ARMv8.1 LSE atomics) profiles.
On matched Ubuntu 26.04.1 initramfs benchmarks against QEMU 8.2.2
TCG/MTTCG (Intel Core Ultra 9 285K, 3-run medians), armemu runs at
1.02–1.08× on SMP boot, 1.52–2.30× on SHA-512 and 1.14–2.85× on gzip while
using ~240–305 MiB less peak RSS. Differential tests check every
implemented instruction class (including LSE atomics) against QEMU. A
VirtIO block device attaches one raw disk image. The guest has no network
device yet, and hardware-assisted memory (KVM shadow tables) is planned
next. The [roadmap](doc/roadmap.md) lists what remains.

## Quick start

Install a stable Rust toolchain, then build and boot an uncompressed arm64
`Image`, usually with an initramfs.

```bash
cargo build --release
target/release/armemu -kernel Image -initrd initrd \
    -append "console=ttyAMA0" -m 2048
```

The serial console uses stdin and stdout. The
[user guide](doc/user-guide.md) covers every option and shows how to
extract Ubuntu boot files with `tools/ubuntu`.

## Development

```bash
cargo fmt --check
cargo test --release --locked
tools/check-entry
tools/difftest
```

`tools/check-entry` runs the same bare-metal guest on QEMU and armemu.
`tools/difftest` runs random instructions on both and compares the results.
Set `ARMEMU_TRACE=1` to log every executed instruction with register state.
[CONTRIBUTING.md](CONTRIBUTING.md) covers setup and debugging in full.

## Documentation

| Reader | Start here |
|---|---|
| Users | [doc/user-guide.md](doc/user-guide.md): options, boot files, limits |
| Admins | [doc/admin-guide.md](doc/admin-guide.md): install, resources, security |
| Developers and agents | [CONTRIBUTING.md](CONTRIBUTING.md): setup, checks, debugging |
| Architects | [DESIGN.md](DESIGN.md): layers, invariants, trade-offs |

[doc/roadmap.md](doc/roadmap.md) lists milestones and open research.
[doc/benchmark.md](doc/benchmark.md) covers measurement against QEMU.

## License

Original armemu code uses [GPL-3.0-only](LICENSE).
