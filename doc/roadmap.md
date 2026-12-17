# Roadmap

Remaining work, nearest first. Completed architecture, translation, SMP, and
device details live in [DESIGN.md](../DESIGN.md); benchmark harnesses and
methodology live in [benchmark.md](benchmark.md).

## Selective translation and accelerator work

- **AdvSIMD / FP tail.** Lift remaining AdvSIMD/FP edge-case forms only when
  `fb_top` profiling identifies hot workloads.
- **KVM shadow acceleration.** Expand `-accel kvm` beyond single-page memory
  loops only where measured workload coverage and VM transition cost justify
  it.

## Production hardening

- **Host coverage.** Measure sustained server throughput, recovery, isolation,
  and resource bounds on both Intel and AMD hosts under mixed workloads.
- **Long-duration soak.** Run the [mixed workloads](benchmark.md#sustained-load)
  on Ubuntu 26.04 LTS and Alpine for multiple days and for 30 days. Verify
  resource bounds and data integrity after reboot.
- **Security review.** Complete a full emulator security review.
