# Contributing

Thanks for your interest in armemu. The project is young, so instruction
coverage, tests against independent oracles and device work all move it
forward. This guide serves human developers and coding agents alike.

Read the [README](README.md) for scope, [DESIGN.md](DESIGN.md) for the
architecture and [doc/roadmap.md](doc/roadmap.md) for open work. Load the
other documents only when a task needs them.

## Setup

armemu builds on x86-64-v3 Linux with a stable Rust toolchain that supports
the 2024 edition. The guest checks and benchmark also need Python 3 and these
Ubuntu packages.

```bash
sudo apt install binutils-aarch64-linux-gnu qemu-system-arm xorriso zstd
```

## Build and test

Run every check before you commit. CI runs the same formatting and test
steps.

```bash
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
cargo test --locked
cargo build --release --locked
tools/check-entry
tools/difftest
ARMEMU_JIT_THRESHOLD=1 tools/difftest --count 50
tools/risu --count 40
tools/archtest
```

The debug-profile test run keeps integer overflow checks on (including the
structured fuzz tests in `src/fuzz_tests.rs`; run `tools/fuzz` for scaled
multi-seed fuzzing and `tools/soak target/boot` for end-to-end Linux guest
soak testing). Guest input must never panic armemu, and an unchecked sum of
guest-supplied values only shows up there.

`tools/check-entry` assembles `tests/entry.S` and boots it on QEMU and on
armemu. The guest checks the boot registers, the device tree magic, a
self-directed GIC interrupt and a stage-one translation fault with `ERET`
recovery. It reports over the PL011 and powers down through PSCI. Pass
`--qemu PATH` or `--armemu PATH` to select binaries.

`tools/difftest` is the instruction oracle. It draws random encodings from
each A64 instruction class and runs every one alone, from random register
and memory contents, on QEMU and on armemu. The bare-metal runner in
`tests/difftest.S` hashes the general and vector registers, flags, `FPSR`,
any exception syndrome and a memory window after each case. The tool lists
the cases whose hashes differ with a disassembly and the differing values.
Name classes to restrict the run, and pass `--count`, `--seed` or `--list`
to steer it. Add a class there with every new instruction group.

Prepare Ubuntu boot files as the [user guide](doc/user-guide.md) shows for
an end-to-end boot. [doc/benchmark.md](doc/benchmark.md) describes the timed
comparison with QEMU.

`tools/boot-live` is the full-system acceptance test. It boots the Ubuntu
live ISO as a VirtIO disk through systemd and passes when the installer's
first screen appears on the serial console with no failed unit. It takes
about half an hour, too long for CI, so run it before a change to
translation, exceptions or devices is merged:

```bash
tools/boot-live target/boot ubuntu-26.04.1-live-server-arm64.iso
```

Pass `--engine qemu` to run the same boot on the reference emulator. A unit
that fails on armemu and not on QEMU is an emulation bug, however much it
looks like a timeout.

The translation experiment lives in its own crate with its own lock file.

```bash
cargo run --release --locked --manifest-path experiments/Cargo.toml
```

## Debugging

- **Unimplemented instructions.** armemu exits with the encoding, PC and
  instruction count. Decode the encoding with `aarch64-linux-gnu-objdump`,
  then add the semantics with a unit test and a `tools/difftest` class.
  Pass `--lenient` to raise an undefined-instruction exception in the
  guest instead, which lets one run collect every gap.
- **Instruction trace.** Set `ARMEMU_TRACE=1` to print the PC, encoding,
  exception level, flags and general registers for every instruction on
  stderr. The trace is large; bound it with a small guest or `head`.
- **Statistics and profile.** Set `ARMEMU_STATS=FILE` to write one line of
  counters a second: instructions, JIT compilations/executions/fallbacks,
  idle waits, interrupts, TLB misses and flushes, and exceptions by ESR
  class. Every 30 lines a `profile` line gives the share of host time
  spent at EL0, at EL1 and at each EL1 address, to 64 bytes. Boot with
  `nokaslr` and resolve the addresses against the guest's `/proc/kallsyms`
  to see which kernel functions the time went to.
- **JIT tuning and debugging.** Set `ARMEMU_JIT=0` to run purely in the T0
  reference interpreter, `ARMEMU_JIT_THRESHOLD=N` (default `64`; `1`
  enables synchronous compilation) to control hotness promotion,
  `ARMEMU_JIT_SYNC=1` to force synchronous compilation, or
  `ARMEMU_JIT_OPT=none|speed` to switch Cranelift's optimization level.
- **A shell inside a full boot.** Add `systemd.debug_shell=ttyAMA0` to the
  kernel command line for a root shell on the console while systemd is
  still starting, and ask the guest with `top` or `journalctl`.
- **Reference behaviour.** Run the same guest under QEMU with `-machine
  virt-8.2,gic-version=2 -cpu cortex-a57`, the configuration the checks use.

## Changes

- Keep commits small and bisectable. Each one builds and passes the checks.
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

Contributions use the project license, [GPL-3.0-only](LICENSE).
