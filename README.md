# armemu

armemu is a full-system AArch64 emulator for x86-64-v3 Linux hosts. It aims to
replace `qemu-system-aarch64` for common ARM guest, kernel development,
server and CI runner workloads, and to run them substantially faster than
QEMU's TCG.

QEMU pays for host portability. armemu supports one host ISA (`x86-64-v3`
Linux), so every x86-64-v3 instruction, CPU feature and MMU technique is
available to it:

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

- Hosts other than x86-64-v3 Linux, and guests other than AArch64. The first
  supported host is Ubuntu on Intel and AMD CPUs.
- User-mode emulation in the style of `qemu-user`.
- A kernel-boot demo. Booting Linux is a milestone, not the product.

## Status

armemu runs unmodified AArch64 Linux servers with a Cranelift x86-64 JIT
(`T2`, epoch-quiescent ping-pong dual-mapped W^X code cache, inline software
TLB, native AdvSIMD/NEON and guarded bit-exact scalar/vector IEEE-754 FP
lifting, deferred `NZCV` compare-branch lowering, 64K XOR-hashed `JitL1`
tail-call block chaining and async background compilation) backed by a
Rust reference interpreter (`T0`) across 1–8 vCPUs (SMP) at EL0 and EL1.

Supported machine and CPU features:
- **CPU profiles:** `cortex-a57` (default, ARMv8.0 FP/AdvSIMD/CRC32) and
  `neoverse-n1` (adds ARMv8.1 LSE atomics, `FEAT_PAN`, and ARMv8.0 Crypto
  `AES`/`PMULL`/`SHA1`/`SHA256` with hand-coded x86-64 AES-NI/PCLMULQDQ/SHA-NI
  asm stubs and fused `AESE+AESMC` / `AESD+AESIMC` rounds).
- **Platform:** GICv2, generic timers, PL011 console, PL031 RTC, PSCI, and an
  8-slot VirtIO-MMIO v2 bus.
- **Storage:** Multi-drive `virtio-blk-device` with off-CPU async worker using
  Linux `io_uring` (coalesced `READV`/`WRITEV`, `FALLOCATE`, and automatic POSIX
  fallback), supporting both `raw` and pure-Rust R/W `qcow2` v2/v3 (zlib
  compressed clusters, backing CoW overlays, and cached L2/refcount writeback).
- **Networking & entropy:** `virtio-net-device` backed by `io_uring` (`eventfd`
  wakeup, `POLL_ADD`/`RECV`/`SEND`/`ACCEPT`) with rootless `-netdev user`
  (ARP/IPv4/ICMP/DHCP/DNS/TCP+UDP NAT, RFC-7323 Window Scale, `CSUM`/`TSO4`
  offloads, and `hostfwd`) and Linux `-netdev tap`, plus `virtio-rng-device`.
- **Unified `io_uring` I/O:** Boot image loading, block storage, networking, and
  console stdin all use `src/io_uring.rs` by default.

Verification covers single-instruction differential testing (`tools/difftest`
on T0 and Cranelift T2), RISU multi-block/fault/SMC testing (`tools/risu`),
bare-metal architectural and 4-vCPU SMP litmus tests (`tools/archtest`),
structured fuzzing (`cargo test` / `tools/fuzz`), and end-to-end Linux guest
soak testing (`tools/soak`). The [roadmap](doc/roadmap.md) lists remaining
work (UEFI, GICv3, KVM shadow tables).

## Quick start

Install Rust 1.96 or newer, then build and boot an uncompressed arm64
`Image`, usually with an initramfs (or download a verified release tarball
from GitHub Releases).

```bash
cargo build --release --locked
target/release/armemu -kernel Image -initrd initrd \
    -cpu neoverse-n1 -smp 4 -append "console=ttyAMA0" -m 2048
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
ARMEMU_DEBUG=jit-sync tools/difftest --count 50
tools/risu
tools/archtest
```

`tools/check-entry` and `tools/archtest` run bare-metal architectural and
4-vCPU SMP litmus guests on QEMU and armemu. `tools/difftest` and `tools/risu`
differentially compare single instructions and multi-block/fault/SMC programs
across QEMU, T0 and Cranelift T2. Set `ARMEMU_STATS=FILE` to log per-second
counters and PC profiles. [CONTRIBUTING.md](CONTRIBUTING.md) covers
setup, fuzzing (`tools/fuzz`), soak testing (`tools/soak`) and debugging.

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
