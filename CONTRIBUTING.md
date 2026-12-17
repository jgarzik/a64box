# Contributing

Thanks for your interest in a64box. The project is young, so instruction
coverage, tests against independent oracles and device work all move it
forward. This guide serves human developers and coding agents alike.

Read the [README](README.md) for scope, [DESIGN.md](DESIGN.md) for the
architecture and [doc/roadmap.md](doc/roadmap.md) for open work. Load the
other documents only when a task needs them.

## Setup

a64box builds on x86-64-v3 Linux with current stable Rust. The guest checks
and benchmark also need Python 3 and these Ubuntu packages.

```bash
sudo apt install binutils-aarch64-linux-gnu gdb-multiarch qemu-efi-aarch64 \
    qemu-system-arm qemu-user-static qemu-utils xorriso zstd
```

## Build and test

Run every check before you commit. CI and release builds share the checks in
[the check action](.github/actions/check/action.yml).

```bash
python3 tests/soak.py
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
cargo test --locked
cargo build --release --locked
tools/check-host
tools/check-entry
tools/check-gicv3
tools/check-uefi
tools/check-gdb --gdb gdb-multiarch
tools/difftest
A64BOX_DEBUG=t1-sync tools/difftest --count 50
A64BOX_DEBUG=jit-sync tools/difftest --count 50
tools/risu --count 40
tools/archtest
```

On a KVM host, add `--kvm` to `tools/archtest` to exercise both tiers and
check that the VM retired ARM instructions. The same switch selects KVM
for the JIT runs in `tools/difftest`, `tools/risu`, `tools/boot-live` and
`tools/soak`. Short probes may stay entirely on the software path.

The debug-profile test run keeps integer overflow checks on (including the
structured fuzz tests in `src/fuzz_tests.rs`; run `tools/fuzz` for scaled
multi-seed fuzzing and `tools/soak target/boot` for end-to-end Linux guest
soak testing). Guest input must never panic a64box, and an unchecked sum of
guest-supplied values only shows up there.

`tools/package` puts the release files in `target/dist`, and
`tools/check-packages` installs them in their distributions, builds the
container image and boots a guest with each. They need Docker and the Ubuntu
packages `dpkg-dev` and `rpm`. Run them when you change `packaging/`, the
documents that they install, or the libraries that a64box links.

`tools/check-host` runs the release binary on emulated older CPUs and checks
that it refuses to start with a message.

`tools/check-entry` assembles `tests/entry.S` and boots it on QEMU and on
a64box. The guest checks the boot registers, the device tree magic, a
self-directed GIC interrupt and a stage-one translation fault with `ERET`
recovery. It reports over the PL011 and powers down through PSCI. Pass
`--qemu PATH` or `--a64box PATH` to select binaries.

`tools/check-gicv3` runs `tests/gicv3.S` on both engines with 18 vCPUs. The
guest prints every GICv3 register it observes, and the two traces must match.

`tools/check-uefi` holds the same UEFI shell session on both engines: EDK2
boots from flash, lists the PCI devices, stores a variable and reads it back
after a reset. Pass `--firmware DIRECTORY` if AAVMF is not in
`/usr/share/AAVMF`.

`tools/check-gdb` holds GDB remote protocol sessions with each engine, and
every answer must match. One debugs `tests/gdb.S`. The other sets watchpoints
in `tests/watch.S`, which accesses memory with every kind of instruction. With
`--gdb`, a real GDB debugs that guest as `tests/gdb_session.py` says.

To test the guest kernel's debug interface, run
`ssh HOST python3 - < tests/guest_debug.py` against an AArch64 Linux guest.
The test uses `ptrace` to step a child, stop at its next instruction, then
watch and resume a store. It needs Python 3 and permission to trace a child.

`tools/difftest` is the instruction oracle. It draws random encodings from
each A64 instruction class and runs every one alone, from random register
and memory contents, on QEMU and on a64box. The bare-metal runner in
`tests/difftest.S` hashes the general and vector registers, flags, `FPSR`,
any exception syndrome and a memory window after each case. The tool lists
the cases whose hashes differ with a disassembly and the differing values.
Name classes to restrict the run, and pass `--count`, `--seed` or `--list`
to steer it. Add a class there with every new instruction group.

Prepare guest boot files with `tools/guest-prep` (cached under
`~/.cache/a64box`, preserved across `cargo clean`) or as the
[user guide](doc/user-guide.md) shows for an end-to-end boot.
[doc/benchmark.md](doc/benchmark.md) describes the timed A/B comparisons with
QEMU: `tools/bench`, `tools/bench-io-net`, `tools/bench-alpine`,
`tools/bench-storage`, `tools/bench-net`, `tools/bench-fp`, `tools/bench-ci`,
and the host-to-guest PostgreSQL E2E harness `tools/bench-pg` (requires host
`postgresql-client` and `qemu-utils`).

`tools/boot-live` is the full-system acceptance test. It boots the Ubuntu
live ISO as a VirtIO disk through systemd and passes when the installer's
first screen appears on the serial console with no failed unit. It takes
several minutes and requires the Ubuntu live ISO, too heavy for CI, so run it
before a change to translation, exceptions or devices is merged:

```bash
tools/boot-live target/boot ubuntu-26.04.1-live-server-arm64.iso
```

Pass `--engine qemu` to run the same boot on the reference emulator. A unit
that fails on a64box and not on QEMU is an emulation bug, however much it
looks like a timeout.

## Debugging

- **Unimplemented instructions.** a64box always exits with the encoding,
  PC and instruction count. Decode the encoding with
  `aarch64-linux-gnu-objdump`, then add the semantics with a unit test and
  a `tools/difftest` class.
- **Statistics and profile.** Set `A64BOX_STATS=FILE` to write one line of
  counters a second: instructions, JIT compilations/executions/fallbacks,
  idle waits, interrupts, TLB misses and flushes, and exceptions by ESR
  class. Every 30 lines a `profile` line gives the share of host time
  spent at EL0, at EL1 and at each EL1 address (to 64 bytes), followed by
  `fb_top` (bounded top-N unlifted fallback opcode histogram). Boot with
  `nokaslr` and resolve the addresses against the guest's `/proc/kallsyms`
  to see which kernel functions the time went to.
- **Debug and test-harness flags.** Set `A64BOX_DEBUG` to a comma-separated
  subset of `nojit` (pure T0 interpreter), `jit-sync` (synchronous T2 compile
  on first hit), `t1-sync` (synchronous T1 x86-64 compile on first hit),
  `not1` (disable T1 tier in async mode), `small-cache` (2 MiB two-half W^X
  arena for reclamation stress), and `perfmap` (emit `/tmp/perf-<pid>.map`
  JIT symbols). Unknown or conflicting flags fail fast at startup.
- **A shell inside a full boot.** Add `systemd.debug_shell=ttyAMA0` to the
  kernel command line for a root shell on the console while systemd is
  still starting, and ask the guest with `top` or `journalctl`.
- **A debugger.** Boot with `-s -S` and attach GDB, as the
  [user guide](doc/user-guide.md#debugging-a-guest) shows. Compare with the
  same session on QEMU to see where the guest's path diverges.
- **Reference behaviour.** Run the same guest under QEMU with `-machine
  virt-8.2,gic-version=2 -cpu cortex-a57`, the configuration the checks use.

## Changes

- Keep commits small and bisectable. Each one builds and passes the checks.
- Keep decoders, lifters and pure device logic in safe Rust. The crate
  denies `unsafe_code` by default. Each `#[expect(unsafe_code)]` marks a
  module or function that needs review at one of five boundaries.
  - Guest RAM and decoded pages in `ram.rs`, `cpu/mmu/`, `cpu/cache.rs`
    and `cpu/mod.rs`.
  - W^X code storage, JIT dispatch and helpers in `cpu/jit/` and `cpu/mod.rs`.
  - Host instructions in `cpu/crypto.rs`, `cpu/fp.rs`, `cpu/exec.rs` and
    `host.rs`.
  - Linux system calls in `cpu/kvm/`, `io_uring.rs`, `console.rs`, `loader.rs`,
    `dev/net_tap.rs` and `dev/virtio.rs`.
  - Scatter-gather DMA in `dev/virtio_blk.rs` and `dev/qcow2.rs`.
- Prefer typed function pointers over `transmute` and `libc` over hand-coded
  syscall `asm!`.
- Write a one-line summary, then a body covering what changed, why, and how
  you verified it.
- Add a test with every semantic change. Prefer checks against an
  independent oracle such as QEMU over self-consistency.
- Back performance claims with matched QEMU baselines and reproducible
  commands. Never drop a semantic obligation to win a benchmark.
- Reuse proven components, but check the license, semantics and upstream
  status first.
- Raise scope reductions, license changes, new hardware requirements and
  irreversible architecture changes in an issue before writing code.
- Update affected documentation in the same commit. Record a design
  decision in `DESIGN.md` and remove the finished item from the roadmap.
- Keep the runtime in Rust. CI rejects C and C++ sources and the `cc`,
  `cmake` and `bindgen` crates.
- Open pull requests against `main`.

## Comparing release builds

CI remaps the checkout, Cargo home and active Rust sysroot paths while
preserving relative source filenames and line numbers. To compare two
builds, extract the same source archive into two directories without spaces.
Run these commands in each directory with the same Rust toolchain (including
`rust-src` state), linker and locked dependencies.

```bash
flags="--remap-path-prefix=$PWD=/a64box"
flags+=" --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
flags+=" --remap-path-prefix=$(rustc --print sysroot)=/rust"
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="$flags" \
    cargo build --release --locked
sha256sum target/release/a64box
```

The target-specific variable preserves the CPU flags in
[`.cargo/config.toml`](.cargo/config.toml). Unset `RUSTFLAGS` and
`CARGO_ENCODED_RUSTFLAGS` first if your environment sets either one.

## Releasing

1. Bump `version` in `Cargo.toml`, refresh `Cargo.lock` (`cargo check --offline`),
   and merge through a PR with green CI on `main`.
2. Verify `target/release/a64box --version` matches the target version.
3. Write the release notes into an annotated tag that matches `Cargo.toml`.
   The first line becomes the title and the rest the notes. Keep Markdown
   headings with `--cleanup=verbatim`:
   `git tag -a vX.Y.Z --cleanup=verbatim -F NOTES && git push origin vX.Y.Z`.
4. `.github/workflows/release.yml` re-runs the full gate, builds and
   install-tests the source and binary tarballs, `.deb`, `.rpm` and container
   image, and signs their build provenance. It then pushes the image to
   `ghcr.io` and publishes the GitHub Release with the notes from the tag.

Contributions use the project license, [GPL-3.0-only](LICENSE).
