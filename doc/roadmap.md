# Roadmap

Remaining work, nearest first. Completed architecture, translation, SMP, and
device details live in [DESIGN.md](../DESIGN.md); benchmark harnesses and
methodology live in [benchmark.md](benchmark.md); the evidence behind the
isolation direction live in [experiments.md](experiments.md).

## Selective translation and accelerator work

- **AdvSIMD / FP tail.** Lift remaining AdvSIMD/FP edge-case forms only when
  `fb_top` profiling identifies hot workloads.
- **KVM shadow acceleration.** Expand `-accel kvm` beyond single-page memory
  loops only where measured workload coverage and VM transition cost justify
  it.

## Executor isolation

- **Process-isolated executor.** Share guest RAM through a `memfd` between a
  supervisor process and an executor process. Decide it on an IPC-crossing
  microbenchmark before building anything. Fastmem, protection-key domains and
  software fault isolation are deferred: they would add cost to a memory path
  that is already about one percent of host time under sustained load.

## Production hardening

- **Host coverage.** Measure sustained server throughput, recovery, isolation,
  and resource bounds on both Intel and AMD hosts under mixed workloads.
  `tools/check-host --report` records what a given host has.
- **Long-duration soak.** Run the [mixed workloads](benchmark.md#sustained-load)
  on Ubuntu 26.04 LTS and Alpine for multiple days and for 30 days. Verify
  resource bounds and data integrity after reboot.
- **Security review.** Complete a full emulator security review.
