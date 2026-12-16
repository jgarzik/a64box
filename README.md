# a64box

a64box is a fast, pure-Rust full-system AArch64 emulator for x86-64-v3 Linux
hosts. It targets `qemu-system-aarch64` workloads — ARM servers, kernel
development, and CI runners — without QEMU's host-portability overhead.

By specializing for one host ISA (`x86-64-v3` Linux), a64box can use every
x86-64-v3 instruction, CPU feature, and Linux kernel facility directly:

- Cranelift-based x86-64 JIT with native NEON/FP/Crypto lowering and a
  reference interpreter oracle.
- Optional x86 KVM shadow page tables for translated memory
  loops, with the software MMU retained as the default.
- Guest SMP (1–64 vCPUs, GICv2 or GICv3) with precise exceptions,
  architectural memory ordering, and `cortex-a57` / `neoverse-n1` CPU
  profiles.
- Modern VirtIO block (`raw` and R/W `qcow2`), network (rootless `user` NAT
  and `tap`), and RNG devices backed by Linux `io_uring`.
- Boots a kernel directly, or an unmodified cloud image through UEFI firmware.
- Debugging of guest kernels with GDB (`-s`, `-S`).
- Drop-in QEMU `virt` command-line compatibility.

The yardstick is an unmodified Ubuntu AArch64 server running PostgreSQL
under mixed load for months.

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

Each [release](https://github.com/jgarzik/a64box/releases) has a `.deb`, an
`.rpm` and a tarball, there is a container image at `ghcr.io/jgarzik/a64box`,
and the crate can be installed with `cargo install --locked a64box`. See the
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
| Admins | [doc/admin-guide.md](doc/admin-guide.md): install, host setup, security |
| Developers and agents | [CONTRIBUTING.md](CONTRIBUTING.md): setup, test suites, debugging |
| Architects | [DESIGN.md](DESIGN.md): layers, invariants, trade-offs |
| Planning | [doc/roadmap.md](doc/roadmap.md): remaining milestones and open work |
| Performance | [doc/benchmark.md](doc/benchmark.md): measurement against QEMU |

## License

Original a64box code uses [GPL-3.0-only](LICENSE).
