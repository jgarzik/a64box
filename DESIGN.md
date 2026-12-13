# Execution design

Target x86-64 Linux exclusively. Implement architectural semantics, devices
and native translation in Rust. Use Python 3 for host tooling and AArch64
assembly for independent guest probes.

The loader owns a private, page-aligned RAM mapping. Place the Linux Image,
initramfs and device tree in disjoint validated ranges. Supply entropy and
a KASLR seed on every launch. The board follows the
[arm64 boot protocol](https://docs.kernel.org/arch/arm64/booting.html).

## Compiler choice

Use direct emission for first execution. On a Core Ultra 9 285K, run
`cargo run --release --offline` in experiments/ after fetching dependencies.
For 10,000 short add, rotate and XOR blocks, direct emission took 37 ns
median versus 10,965 ns for Cranelift without optimization and 14,047 ns
with speed optimization. Each emitter wrote into a reserved buffer. The
test then ran each block once and checked the destination, source and PC.
The native template uses 26 bytes per block. It measures a lower bound on
compilation cost. It excludes decode, address translation, links and faults.
Evaluate those costs in the system engine with the Ubuntu workload.
