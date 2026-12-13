# Translation strategy

Run `cargo run --release --locked --manifest-path experiments/Cargo.toml`.
The experiment compiles 10,000 distinct register-only blocks with reusable
Cranelift contexts. It includes IR construction and code generation. The
result excludes decode, installation, memory checks and interrupt delivery.

On the Core Ultra 9 285K with Rust 1.100 and Cranelift 0.136.7, the initial
run emitted 359,998 bytes at both settings.

| Optimization | Median ns | p95 ns | Total ns |
| --- | ---: | ---: | ---: |
| none | 10,736 | 11,100 | 107,763,011 |
| speed | 13,929 | 14,375 | 139,296,554 |

At that rate, compiling 100,000 small blocks costs about a second before
execution. A preliminary TCG boot takes about three seconds. Evaluate the
direct x86 emitter in the Apache-2.0 arm64emu-system core for cold code.
Cranelift remains a candidate for hot regions. Its compilation latency alone
cannot predict execution throughput or prove precise fault recovery.

[Microlift](https://github.com/microlift/microlift) targets user mode and
describes its A64 support as early. Its custom calling convention needs a
compiler fork. A full-system CPU already has exception, MMU and block-link
contracts that can be exercised with the distribution kernel.

## Guest checks

Build the release binary, then run `tools/check-entry` with GNU arm64
binutils and QEMU installed. The assembly guest checks boot registers, the
FDT magic, a self-directed GIC interrupt and a stage-1 translation fault.
It checks register state and syndrome in the handler, resumes with `ERET`
and reports the result over PL011 before powering down.

Run `taskset -c 2 tools/bench target/ubuntu` on an otherwise idle host.
Choose a CPU in the allowed affinity set. Both scripts accept `--qemu PATH`
and `--armemu PATH`. The benchmark exits unsuccessfully if any median
elapsed time exceeds the corresponding QEMU median by more than 10%.
It prints individual samples as JSON lines to stdout and shell evidence
to stderr. Redirect stdout to keep a machine-readable record.
