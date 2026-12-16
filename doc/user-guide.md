# User guide

How to boot a guest with armemu. For installation and host setup, see the
[admin guide](admin-guide.md).

## Synopsis

```bash
armemu -kernel Image [-initrd initrd] [-append CMDLINE] [-m MiB|N[M|G]]
       [-drive file=FILE[,format=raw|qcow2][,if=virtio|none][,id=ID][,readonly=on]]
       [-netdev user,id=ID[,hostfwd=tcp|udp:[ADDR]:HPORT-[GADDR]:GPORT]
        | tap,id=ID,ifname=IF|fd=N]
       [-device virtio-blk-device,drive=ID | virtio-net-device,netdev=ID[,mac=...]
        | virtio-rng-device]
       [-M|-machine virt[,gic-version=2|3|max][,accel=tcg|kvm]] [-cpu cortex-a57|neoverse-n1]
       [-smp 1..=64] [-nographic] [-nodefaults] [-display none]
       [-serial stdio|mon:stdio] [-monitor none] [-no-reboot]
       [-accel tcg[,thread=multi]|kvm | -enable-kvm] [--version] [--help]
```

| Option | Meaning |
|---|---|
| `-kernel FILE` | arm64 Linux `Image`: raw, gzip or gzip EFI zboot. Required. |
| `-initrd FILE` | Initial ramdisk. |
| `-append TEXT` | Kernel command line. Default `console=ttyAMA0`. |
| `-m SIZE` | Guest RAM, 128 MiB–64 GiB (`2048`, `2048M`, `4G`, `size=4G`). Default 2048 MiB. |
| `-drive OPTIONS` | Disk image (`raw` or R/W `qcow2` v2/v3) on a VirtIO block device. Repeatable (up to 8 total VirtIO devices). |
| `-netdev OPTIONS` | Network backend: rootless `user` (`10.0.2.0/24` NAT + `hostfwd`) or Linux `tap` (`ifname=`/`fd=`). |
| `-device OPTIONS` | Attach `virtio-blk-device`, `virtio-net-device`, or `virtio-rng-device` to the 8-slot VirtIO-MMIO bus. |
| `-cpu MODEL` | `cortex-a57` (default, ARMv8.0) or `neoverse-n1` (adds LSE atomics, `FEAT_PAN`, and ARMv8.0 Crypto `AES`/`PMULL`/`SHA1`/`SHA256`). |
| `-smp SPEC` | Number of vCPUs, 1–64 (`4`, `cpus=4`, `4,cores=4,threads=1,sockets=1`). Default 1. |
| `-accel tcg[,thread=multi]` | Default armemu JIT and software MMU. |
| `-accel kvm`, `-enable-kvm` | Experimental hardware-assisted address translation. |
| `-M`/`-machine virt[,gic-version=...][,accel=...]` | Virt board (accepts versioned `virt-*` aliases). GICv2 serves up to 8 vCPUs and is the default there. GICv3 (`3` or `max`) serves up to 64 and is the default above 8. |
| `-nographic`, `-nodefaults`, `-display none`, `-serial stdio\|mon:stdio`, `-monitor none` | Accepted for drop-in QEMU headless console compatibility. |
| `-no-reboot` | Exit cleanly on PSCI `SYSTEM_RESET` instead of rebooting in place. |
| `--version`, `-version` | Print `armemu VERSION` and exit. |
| `--help` | Print command-line usage and exit. |

Option names match `qemu-system-aarch64`. Any other option or value is an
error; armemu never ignores an argument.

## Experimental KVM acceleration

On x86-64 Linux, KVM runs translated x86 code for selected single-page
memory loops. Both profiles and all vCPU counts retain the
same ARM CPU and devices. Code outside these loops, atomics, and accesses
requiring special handling continue through the software engine. Linux
workloads can spend most of their time there. VM transitions and mapping
churn can make this option slower. Measure your workload before choosing it.

An explicit KVM request fails on initialization errors and conflicts with
`ARMEMU_DEBUG=nojit`. Set `ARMEMU_STATS=FILE` to check vCPU 0. `kvm_t1`
and `kvm_t2` count ARM instructions retired in the VM. `kvm_entries`
counts run attempts, `kvm_fills` counts new mappings, `kvm_flush` counts
root resets, `kvm_fallback` counts exits requesting interpretation, and
`kvm_pt_bytes` reports currently allocated page-table bytes.

## Guest machine

| Component | Provided |
|---|---|
| CPU | 1–64 cores (`cortex-a57` ARMv8.0 or `neoverse-n1` + LSE atomics, `FEAT_PAN`, AES/PMULL/SHA1/SHA256); FP, AdvSIMD, CRC32; EL0/EL1; 4 KiB pages |
| Interrupts | GICv2, or GICv3 with system registers (no LPIs or ITS) |
| Timers | ARM generic timers on host wall-clock time |
| Console | PL011 at `ttyAMA0` |
| Clock | PL031 real-time clock that follows host time |
| Storage | Multi-drive VirtIO block devices over MMIO (`raw` and R/W `qcow2` v2/v3 with zlib compression and backing CoW, via `io_uring`) |
| Network | VirtIO-net over MMIO via `io_uring`, with rootless `-netdev user` (ARP/IPv4/ICMP/DHCP/DNS/TCP+UDP NAT, WScale, `CSUM`/`TSO4`, `hostfwd`) or Linux `-netdev tap` |
| Entropy | VirtIO-RNG (`/dev/hwrng`) via `-device virtio-rng-device` |
| Power | PSCI `CPU_ON`/`CPU_OFF`/`AFFINITY_INFO` for SMP, plus power-off and reset |

## Disks

`-drive` takes QEMU's comma-separated options (repeatable, up to 8 total
VirtIO devices across block, net and rng). armemu accepts:

| Option | Meaning |
|---|---|
| `file=FILE` | The image. Required. |
| `format=raw\|qcow2` | Raw image (default) or QCOW2 v2/v3 (R/W, zlib-compressed clusters, backing CoW overlays). |
| `if=virtio` | Attach to a VirtIO block slot immediately. The default. |
| `if=none,id=ID` | Declare only; attach with `-device virtio-blk-device,drive=ID`. |
| `readonly=on` | Open the image read-only and tell the guest. |
| `media=cdrom` | Same as `readonly=on`. |

The guest sees drives as `/dev/vda`, `/dev/vdb`, etc. Block I/O runs on an
off-CPU worker thread backed by Linux `io_uring` (with automatic POSIX
`pread`/`pwrite` fallback when `io_uring` is blocked by seccomp).

## Networking

Attach a network interface with `-netdev` and `-device virtio-net-device`:

```bash
armemu -kernel Image -initrd initrd \
    -netdev user,id=n0,hostfwd=tcp:127.0.0.1:2222-:22 \
    -device virtio-net-device,netdev=n0
```

- `user`: rootless virtual LAN (`10.0.2.0/24`, guest DHCP `10.0.2.15`,
  gateway/host alias `10.0.2.2`, DNS proxy `10.0.2.3`), driven by `io_uring`
  with outbound non-blocking TCP/UDP NAT, RFC-7323 Window Scale, `CSUM`/`TSO4`
  offloads, and `hostfwd=tcp|udp:[hostaddr]:hostport-[guestaddr]:guestport`.
- `tap,id=ID,ifname=tap0` (or `fd=N`): attaches to a pre-configured Linux
  TAP interface (`IFF_TAP | IFF_NO_PI`) driven by `io_uring`.

## Boot files

The kernel must be a little-endian, 4 KiB-page arm64 `Image`. armemu unpacks
a gzip `vmlinuz` and a gzip EFI zboot image itself. Unpack other forms first, such as a
zstd zboot image or the PE wrapper around Ubuntu's `vmlinuz`.

`tools/ubuntu` extracts both files from the Ubuntu Server 26.04.1 arm64
live ISO after verifying its checksum. It needs `xorriso`, `zstd` and
`aarch64-linux-gnu-objcopy`.

```bash
tools/ubuntu ubuntu-26.04.1-live-server-arm64.iso target/ubuntu
armemu -kernel target/ubuntu/Image -initrd target/ubuntu/initrd \
    -append "console=ttyAMA0 break=pre-multipath"
```

To boot the live system instead of stopping in the initramfs, attach the
ISO as a disk and drop the `break=` argument. Give the guest 4096 MiB.

```bash
armemu -m 4096 -kernel target/ubuntu/Image -initrd target/ubuntu/initrd \
    -drive file=ubuntu-26.04.1-live-server-arm64.iso,format=raw,media=cdrom \
    -append "console=ttyAMA0 systemd.default_device_timeout_sec=1800"
```

systemd starts, and the installer's first screen appears on the console.
The `systemd.` timeout argument provides extra headroom on slower hosts.

## Console

Guest serial output goes to stdout and stdin feeds the guest. Diagnostics
go to stderr.

When stdin is a terminal, armemu puts it in raw mode: every key reaches the
guest, Ctrl-C included, and the guest echoes and edits the line. Ctrl-A is
the escape key, as in QEMU.

| Keys | Effect |
|---|---|
| Ctrl-A x | Exit armemu. |
| Ctrl-A Ctrl-A | Send Ctrl-A to the guest. |

armemu restores the terminal when it exits. Piped input passes through
unchanged. A guest `poweroff -f` also ends the process.

## Limitations

- Up to 8 VirtIO-MMIO devices, direct-kernel boot only (no UEFI/PCI yet).

The [roadmap](roadmap.md) tracks each of these.

## Troubleshooting

| Message | Cause |
|---|---|
| `unsupported argument` | An option armemu does not implement. |
| `boot files exceed guest RAM` | Raise `-m`, or shrink the initramfs. |
| `unimplemented instruction XXXXXXXX at ...` | The guest ran an instruction armemu lacks. Report the encoding. |
| `this host lacks x86-64-v3 CPU features` | The host CPU predates x86-64-v3 (AVX2/BMI1/BMI2/FMA/LZCNT/POPCNT/SSE4.2/CX16), which armemu requires. |

Set `ARMEMU_STATS=FILE` to record per-second counters, PC profiles and fallback
opcode histograms when preparing a bug report.
