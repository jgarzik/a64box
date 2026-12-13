# Execution design

Target x86-64 Linux exclusively. Implement architectural semantics, devices
and native translation in Rust. Use Python 3 for host tooling and AArch64
assembly for independent guest probes.

The loader owns a private, page-aligned RAM mapping. Place the Linux Image,
initramfs and device tree in disjoint validated ranges. Supply entropy and
a KASLR seed on every launch. The board follows the
[arm64 boot protocol](https://docs.kernel.org/arch/arm64/booting.html).
