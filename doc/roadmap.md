# Server roadmap

- Validate A64 instructions, FP status, precise exceptions, exclusive
  monitors and code invalidation against independent oracles.
- Measure Cranelift hot regions and software TLB costs. Compare userspace
  and KVM shadow mappings under churn before selecting an accelerator.
- Move global CPU caches into explicit execution contexts. Validate
  concurrent invalidation, interrupt delivery and memory ordering before
  enabling SMP. Add GICv3 and additional translation granules.
- Extend direct boot with VirtIO storage and networking, UEFI, persistent
  disks and common QEMU command lines. Exercise installs and CI jobs.
- Measure sustained server throughput, recovery, isolation and resource
  bounds on Intel and AMD hosts under mixed workloads.
