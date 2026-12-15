# Roadmap

Remaining work, nearest first. Completed architecture, translation, SMP, and
device details live in [DESIGN.md](../DESIGN.md); benchmark harnesses and
methodology live in [benchmark.md](benchmark.md).

## Guest boot and hardware expansion

- **UEFI and VirtIO-PCI.** Add UEFI firmware boot (`pflash`) and a VirtIO-PCI
  transport so untouched cloud images, BSDs, and U-Boot boot directly without
  extracting `-kernel`/`-initrd`, and lift the 8-device VirtIO-MMIO limit.
- **Larger SMP and page granules.** Add GICv3 (for >8 vCPUs) and the 16 KiB
  and 64 KiB translation granules.

## Guest debugging

- **Hardware debug.** Model software step, hardware breakpoints, and
  watchpoints so `gdb` and `perf` breakpoints inside the guest work instead of
  stopping the machine.

## Selective translation and accelerator work

- **AdvSIMD / FP tail.** Lift remaining AdvSIMD/FP edge-case forms only when
  `fb_top` profiling identifies hot workloads.
- **KVM shadow acceleration.** Expand experimental `-accel kvm` beyond
  single-page memory loops only where measured workload coverage and VM
  transition cost justify it.

## Production hardening

- **Host coverage.** Measure sustained server throughput, recovery, isolation,
  and resource bounds on both Intel and AMD hosts under mixed workloads.
- **Long-duration soak.** Extend the verified Ubuntu 26.04 LTS and Alpine
  testbeds to multi-day and 30-day mixed database, file, and network soaks.
- **Security review.** Complete a full emulator security review.
