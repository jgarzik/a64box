# Archived C engine measurements

These results apply exclusively to the retired arm64emu-system integration.
Use checkout `29fc8ac` for reproduction.


The [raw samples](ubuntu-26.04.1.jsonl) compare armemu at `29fc8ac` with
[QEMU 11.1.4](https://download.qemu.org/qemu-11.1.4.tar.xz) on an Intel Core
Ultra 9 285K running Ubuntu 24.04.5 and Linux 6.8.0-155-generic. Both use
one vCPU, 2048 MiB, GICv2, a serial console and the same kernel, initrd and
command line. QEMU uses `virt-8.2` and `cortex-a57`. The armemu board exposes
fewer peripherals and a 4 KiB, A64-only profile with the same AES, PMULL,
SHA1, SHA2 and CRC32 capabilities. Boot includes machine initialization and
device discovery, so these times compare the complete configurations.

## Reproduce

Use the [quick start](../README.md) to prepare the release binary and boot
files. Build QEMU from its signed release with libfdt development headers
installed, the default native TCG backend and these options.

```bash
./configure --target-list=aarch64-softmmu --disable-docs --disable-werror \
    --disable-gtk --disable-sdl --disable-tools --disable-user \
    --disable-download
ninja -C build qemu-system-aarch64
```

Run from the armemu checkout with the host governor set to `powersave`.
Each pair runs sequentially on CPU 2. Pair order alternates. Each process
starts with an empty translation cache and shares the host's warm file cache.

```bash
taskset -c 2 tools/bench target/ubuntu --runs 6 \
    --qemu /path/to/qemu-11.1.4/build/qemu-system-aarch64
```

The host measures elapsed time from launch to the BusyBox prompt with
`console=ttyAMA0 break=pre-multipath quiet`. This runs the distribution
`/init` until the rescue hook before storage discovery. The harness verifies
the kernel version, architecture and `init` as PID 1. It then measures
four SHA-512 hashes of the guest's `sha512sum` binary and four gzip round
trips of BusyBox with SHA-512 verification. Each workload includes process
startup and serial command handling. Host CPU time covers the whole run.
Peak resident memory comes from Linux `VmHWM` just before guest shutdown.

## Results

Six fresh processes per engine completed all digest checks and shut down
via PSCI. The table reports medians. The timing range for shell readiness
was 2.683–2.731 s for armemu and 3.383–4.052 s for QEMU.

| Metric | armemu | QEMU TCG |
| --- | ---: | ---: |
| Launch to rescue shell | 2.706 s | 3.408 s |
| SHA-512 batch | 0.866 s | 4.242 s |
| gzip round-trip batch | 0.614 s | 0.658 s |
| Host CPU time | 4.199 s | 8.358 s |
| Peak RSS | 583,644 KiB | 840,086 KiB |
