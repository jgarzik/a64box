# Admin guide

How to build, install and operate armemu on a host. For guest options, see
the [user guide](user-guide.md).

## Host requirements

- x86-64-v3 Linux host CPU (AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE,
  POPCNT, SSE4.2, `CMPXCHG16B`). `.cargo/config.toml` builds with
  `-C target-cpu=x86-64-v3` and startup verifies all required features.
  Optional `AES-NI`, `PCLMULQDQ` and `SHA-NI` extensions accelerate guest
  ARMv8 Crypto automatically when present.
- Rust 1.96 or newer (2024 edition).
- The default accelerator needs no privileges or KVM. TAP networking
  requires a pre-configured TAP device.
- `-accel kvm` requires an x86 KVM host with virtualization
  enabled and read/write access to `/dev/kvm`. Use the distribution's KVM
  group permissions. Each vCPU reserves another 8 MiB for the monitor,
  code, stack and shadow page tables, plus host-side cache metadata.
  The hardware tests run automatically when the device can be opened.

## Install

armemu is a single binary that links only glibc 2.34 or newer and libgcc, and
needs no runtime files. Each [release](https://github.com/jgarzik/armemu/releases)
has it in these forms:

| Form | For |
|---|---|
| `armemu_VERSION-1_amd64.deb` | Debian 12, Ubuntu 22.04, and later |
| `armemu-VERSION-1.x86_64.rpm` | RHEL 9 and its rebuilds, Fedora |
| `armemu-vVERSION-x86_64-unknown-linux-gnu.tar.gz` | Any other distribution |
| `ghcr.io/jgarzik/armemu:VERSION` | Docker |

```bash
sudo apt install ./armemu_VERSION-1_amd64.deb
sudo dnf install ./armemu-VERSION-1.x86_64.rpm
```

The RPM has no GPG signature, so `rpm -i` refuses it on current Fedora. `dnf`
accepts a local file. Check any download against `SHA256SUMS`, and its origin
with GitHub's build provenance:

```bash
sha256sum --ignore-missing -c SHA256SUMS
gh attestation verify FILE --repo jgarzik/armemu
```

To build from source, let Cargo fetch a release:

```bash
cargo install --locked --git https://github.com/jgarzik/armemu --tag vVERSION
```

Or build a checkout:

```bash
cargo build --release --locked
install -m 755 target/release/armemu /usr/local/bin/
```

The `armemu` crate on crates.io is a different project.

### Container image

The image starts in `/work`, so mount the directory with the guest's files
there. `--user` keeps new files yours.

```bash
docker run --rm -it --user "$(id -u):$(id -g)" -v "$PWD:/work" \
    ghcr.io/jgarzik/armemu:VERSION -kernel Image -initrd initrd -nographic
```

- Add `--device /dev/kvm` for `-accel kvm`. With `--user`, also add
  `--group-add` with the group ID that owns the device.
- Docker's default seccomp profile blocks `io_uring`. armemu then uses
  ordinary system calls for disks and networking.
- Inside a container, `-s` listens on the container's own loopback interface.
  Use `-gdb tcp:0.0.0.0:1234` with `-p 127.0.0.1:1234:1234`, and name
  `0.0.0.0` in `hostfwd` in the same way.

## Resource use

- **Memory.** Guest RAM is one private anonymous mapping of the `-m` size,
  populated on first touch. Firmware adds up to 128 MiB. Budget the full size plus bounded emulator
  caches: up to ~40 MiB per vCPU lazily allocated for the decode cache,
  software TLB and `JitL1`, plus a bounded dual-mapped ping-pong W^X JIT code
  cache (384 MiB, demand-paged and automatically reclaimed across quiescent
  epochs).
- **CPU.** One host thread per online vCPU (`-smp 1..=64`) consumes a core
  while busy and sleeps in `WFI` when idle. 1 to 4 lazily-spawned
  background compiler threads (scaled to spare host cores beyond `vcpus`)
  translate hot blocks asynchronously. Each
  attached VirtIO block or network device runs one dedicated `io_uring`
  worker thread (`armemu-blk` / `armemu-net`), and one thread reads stdin
  via `io_uring`.
- **Files.** The kernel, initramfs and firmware code are read at each guest
  boot and closed. Writable `-drive` images and `ARMEMU_STATS` logs are the only files
  armemu writes.
- **Entropy.** Each launch reads 40 bytes from Linux `getrandom(2)`.

## Process control

The exit status is zero after a guest power-off or reset and non-zero on a
usage error, a boot-file error or an emulation stop. When stdin is a
terminal, armemu installs `SIGINT`, `SIGTERM` and `SIGHUP` handlers only to
restore terminal mode before exiting; under non-interactive supervision
(piped stdin) it installs no signal handlers, and `SIGTERM` and `SIGINT`
end the process at once with no guest shutdown.

Run guests under a supervisor that captures stdout as the console log and
stderr as diagnostics.

## Security

Treat a guest as untrusted code that armemu has **not** been reviewed to
contain. Until a security review exists:

- Run each guest as an unprivileged user with no access to sensitive files.
- Apply cgroup memory and CPU limits; armemu sets none itself.
- Keep `-s` and `-gdb` off in production. The debugging server has no
  authentication.
- Do not boot kernels or initramfs images from untrusted sources on hosts
  that hold secrets.

[DESIGN.md](../DESIGN.md) states the security model armemu is built toward.
Security fixes target the latest `0.8.x` release; report suspected
vulnerabilities privately via GitHub Security Advisories rather than opening a
public issue.

## Performance comparison

[benchmark.md](benchmark.md) describes how to time armemu against QEMU on
the same host.
