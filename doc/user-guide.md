# User guide

How to boot a guest with a64box. For installation and host setup, see the
[admin guide](admin-guide.md).

## Synopsis

```bash
a64box -kernel Image [-initrd initrd] [-append CMDLINE] | -bios FILE
       [-drive if=pflash,file=FILE,format=raw[,unit=0|1][,readonly=on]]
       [-m MiB|N[M|G]]
       [-drive file=FILE[,format=raw|qcow2][,if=virtio|none][,id=ID][,readonly=on]]
       [-netdev user,id=ID[,hostfwd=tcp|udp:[ADDR]:HPORT-[GADDR]:GPORT]
        | tap,id=ID,ifname=IF|fd=N]
       [-device virtio-blk-pci|virtio-blk-device,drive=ID[,num-queues=N|auto][,workers=M|auto]
        | virtio-net-pci|virtio-net-device,netdev=ID[,mac=...][,queues=N|auto][,workers=M|auto][,mq=on|off][,vectors=N]
        | virtio-rng-pci|virtio-rng-device[,event_idx=on|off][,indirect_desc=on|off]]
       [-M|-machine virt[,gic-version=2|3|max][,accel=tcg|kvm][,dumpdtb=FILE]]
       [-cpu cortex-a57|neoverse-n1]
       [-smp 1..=64] [-nographic] [-nodefaults] [-display none]
       [-serial stdio|mon:stdio] [-monitor none] [-no-reboot]
       [-accel tcg[,thread=multi]|kvm | -enable-kvm]
       [-s | -gdb tcp:[HOST]:PORT] [-S] [-version] [-help]
a64box -machine|-cpu|-accel|-netdev|-device help
```

| Option | Meaning |
|---|---|
| `-kernel FILE` | arm64 Linux `Image`: raw, gzip or gzip EFI zboot. Required for direct boot. |
| `-bios FILE` | Firmware to boot instead of a kernel. See [UEFI firmware](#uefi-firmware). |
| `-initrd FILE` | Initial ramdisk. |
| `-append TEXT` | Kernel command line. Default `console=ttyAMA0`. |
| `-m SIZE` | Guest RAM, 128 MiB–64 GiB (`2048`, `2048M`, `4G`, `size=4G`). Default 2048 MiB. |
| `-drive OPTIONS` | Disk image (`raw` or R/W `qcow2` v2/v3) on a VirtIO block device. Repeatable. |
| `-netdev OPTIONS` | Network backend: rootless `user` (`10.0.2.0/24` NAT + `hostfwd`) or Linux `tap` (`ifname=`/`fd=`). |
| `-device OPTIONS` | Attach a VirtIO block, network or entropy device. See [Devices](#devices). |
| `-cpu MODEL` | `cortex-a57` (default, ARMv8.0) or `neoverse-n1` (adds LSE atomics, `FEAT_PAN`, and ARMv8.0 Crypto `AES`/`PMULL`/`SHA1`/`SHA256`). |
| `-smp SPEC` | Number of vCPUs, 1–64 (`4`, `cpus=4`, `4,cores=4,threads=1,sockets=1`). Default 1. |
| `-accel tcg[,thread=multi]` | Default a64box JIT and software MMU. |
| `-accel kvm`, `-enable-kvm` | Hardware-assisted address translation. See [KVM acceleration](#kvm-acceleration). |
| `-M`/`-machine virt[,gic-version=...][,accel=...]` | Virt board (accepts versioned `virt-*` aliases). GICv2 serves up to 8 vCPUs and is the default there. GICv3 (`3` or `max`) serves up to 64 and is the default above 8. |
| `-nographic`, `-nodefaults`, `-display none`, `-serial stdio\|mon:stdio`, `-monitor none` | Accepted for drop-in QEMU headless console compatibility. |
| `-machine virt,dumpdtb=FILE` | Write the guest device tree and exit. |
| `-no-reboot` | Exit cleanly on PSCI `SYSTEM_RESET` instead of rebooting in place. |
| `-gdb tcp:[HOST]:PORT` | Serve GDB. See [Debugging a guest](#debugging-a-guest). |
| `-s` | Short for `-gdb tcp::1234`. |
| `-S` | Wait for the debugger before the first instruction. |
| `-version` | Print `a64box VERSION` and exit. |
| `-help`, `-h` | Print command-line usage and exit. |

Option names match `qemu-system-aarch64`. Any other option or value is an
error; a64box never ignores an argument.

Run `a64box -cpu help` to list CPU models. You can also pass `help` to
`-machine` (`-M`), `-accel`, `-netdev` and `-device`. These queries list
the choices built into a64box without opening guest files or checking
host permissions. For example, `-accel help` lists `kvm` even when the
current user cannot open `/dev/kvm`.

## KVM acceleration

On x86-64 Linux, KVM runs translated x86 code for selected single-page
memory loops. Both profiles and all vCPU counts retain the
same ARM CPU and devices. Code outside these loops, atomics, and accesses
requiring special handling continue through the software engine. Linux
workloads can spend most of their time there. VM transitions and mapping
churn can make this option slower. Measure your workload before choosing it.

An explicit KVM request fails on initialization errors and conflicts with
`A64BOX_DEBUG=nojit`. Set `A64BOX_STATS=FILE` to check vCPU 0. `kvm_t1`
and `kvm_t2` count ARM instructions retired in the VM. `kvm_entries`
counts run attempts, `kvm_fills` counts new mappings, `kvm_flush` counts
root resets, `kvm_fallback` counts exits requesting interpretation, and
`kvm_pt_bytes` reports currently allocated page-table bytes.

## Guest machine

| Component | Provided |
|---|---|
| CPU | 1–64 cores (`cortex-a57` ARMv8.0 or `neoverse-n1` + LSE atomics, `FEAT_PAN`, AES/PMULL/SHA1/SHA256); FP, AdvSIMD, CRC32; EL0/EL1; 4, 16 and 64 KiB pages |
| Interrupts | GICv2, or GICv3 with system registers (no LPIs or ITS) |
| Timers | ARM generic timers on host wall-clock time |
| Console | PL011 at `ttyAMA0` |
| Clock | PL031 real-time clock that follows host time |
| PCI | One PCI Express root bus with 31 device slots, MSI-X and INTx |
| Firmware | 64 MiB of ROM and a 64 MiB flash bank for variables, with `-bios` or `if=pflash` |
| Storage | Multi-drive VirtIO block devices over MMIO or PCI (`raw` and R/W `qcow2` v2/v3 with zlib compression and backing CoW, via `io_uring`) |
| Network | VirtIO-net over MMIO or PCI via `io_uring`, with rootless `-netdev user` (ARP/IPv4/ICMP/DHCP/DNS/TCP+UDP NAT, WScale, `CSUM`/`TSO4`, `hostfwd`) or Linux `-netdev tap` |
| Entropy | VirtIO-RNG (`/dev/hwrng`) via `-device virtio-rng-pci` or `virtio-rng-device` |
| Power | PSCI `CPU_ON`/`CPU_OFF`/`AFFINITY_INFO` for SMP, plus power-off and reset |

## Devices

Each VirtIO device comes in two models that differ only in how they attach:

| PCI model | MMIO model | Options |
|---|---|---|
| `virtio-blk-pci` | `virtio-blk-device` | `drive=ID`, `num-queues=N\|auto`, `workers=M\|auto` |
| `virtio-net-pci` | `virtio-net-device` | `netdev=ID`, `mac=ADDRESS`, `queues=N\|auto`, `workers=M\|auto`, `mq=on\|off`, `vectors=N` (PCI) |
| `virtio-rng-pci` | `virtio-rng-device` | |

As in QEMU, a name without a suffix such as `virtio-blk` means the PCI model.
Every VirtIO device accepts `event_idx=on|off` and `indirect_desc=on|off` (both
`on` by default). The PCI models also take `addr=SLOT`, a hexadecimal device
number from 1 to 1f, and `bus=pcie.0`. Without `addr=`, devices fill the free
slots in order. Guests usually number disks and interfaces by slot. Up to 31
PCI and 32 MMIO devices fit.

## Disks

`-drive` takes QEMU's comma-separated options and is repeatable. a64box
accepts:

| Option | Meaning |
|---|---|
| `file=FILE` | The image. Required. |
| `format=raw\|qcow2` | Raw image (default) or QCOW2 v2/v3 (R/W, zlib-compressed clusters, backing CoW overlays). |
| `if=virtio` | Attach as a VirtIO-MMIO disk. The default. QEMU attaches it to PCI instead. |
| `if=none,id=ID` | Declare only; attach with `-device virtio-blk-pci,drive=ID` or `virtio-blk-device`. |
| `readonly=on` | Open the image read-only and tell the guest. |
| `media=cdrom` | Same as `readonly=on`. |
| `if=pflash` | Firmware code or variables. See [UEFI firmware](#uefi-firmware). |

The guest sees drives as `/dev/vda`, `/dev/vdb`, etc. Block devices default to
`num-queues=auto` (matching `-smp`, up to 127 queues with `VIRTIO_BLK_F_MQ`)
and `workers=auto` (one backend thread per active queue, or capped with
`workers=M` via round-robin `queue % M`). Workers spawn lazily on first queue
use and run on Linux `io_uring` (with automatic POSIX `pread`/`pwrite`
fallback when `io_uring` is blocked by seccomp).

## Networking

Attach a network interface with `-netdev` and `-device`:

```bash
a64box -kernel Image -initrd initrd \
    -netdev user,id=n0,hostfwd=tcp:127.0.0.1:2222-:22 \
    -device virtio-net-pci,netdev=n0
```

- `user`: rootless virtual LAN (`10.0.2.0/24`, guest DHCP `10.0.2.15`,
  gateway/host alias `10.0.2.2`, DNS proxy `10.0.2.3`), driven by `io_uring`
  with outbound non-blocking TCP/UDP NAT, RFC-7323 Window Scale, `CSUM`/`TSO4`
  offloads, flow-sharded multi-worker parallelism (`workers=M|auto`), and
  `hostfwd=tcp|udp:[hostaddr]:hostport-[guestaddr]:guestport`.
- `tap,id=ID,ifname=tap0` (or `fd=N`): attaches to a pre-configured Linux
  TAP interface (`IFF_TAP | IFF_NO_PI`) driven by `io_uring`.

Network devices default to `queues=auto` (`min(smp, 63)` RX/TX pairs, enabling
`VIRTIO_NET_F_MQ`, `CTRL_VQ`, `CTRL_RX`, `CTRL_MAC_ADDR`, `CTRL_GUEST_OFFLOADS`
on `user`, and `NOTF_COAL`/`VQ_NOTF_COAL` whenever `queues > 1` or `mq=on`) and
`workers=auto` (one flow-sharded `UserNet` worker per pair, spawned lazily on
first queue notify, or `1` for single-fd `tap`). Pass `mq=off` for a single
RX/TX pair without a control virtqueue, or `vectors=N` (`0..=128`) on
`virtio-net-pci` to override MSI-X vector count (`0` disables MSI-X).

## UEFI firmware

Firmware finds the boot loader on the disk, so an unmodified cloud image boots
without extracting its kernel. On Ubuntu and Debian the `qemu-efi-aarch64`
package has the firmware. Keep a copy of the variables for each guest:

```bash
cp /usr/share/AAVMF/AAVMF_VARS.fd vars.fd
a64box -m 4096 -smp 4 \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/AAVMF/AAVMF_CODE.fd \
    -drive if=pflash,format=raw,file=vars.fd \
    -drive if=none,id=d0,format=qcow2,file=cloudimg-arm64.img \
    -device virtio-blk-pci,drive=d0 \
    -netdev user,id=n0 -device virtio-net-pci,netdev=n0
```

The first `if=pflash` drive, or `unit=0`, is the firmware code. The guest can
never change it, with or without `readonly=on`. The second, or `unit=1`, holds
the variables and must be exactly 64 MiB. `-bios FILE` is another way to give
the code. Without a variables image, they last until a64box exits.

Firmware gets a device tree but no ACPI tables, and excludes `-kernel`,
`-initrd` and `-append`.

## Inspect the device tree

Use `dumpdtb` to inspect the configured hardware without starting the guest.
For example, view the CPU and interrupt controller nodes with `dtc` from
the `device-tree-compiler` package.

```bash
a64box -machine virt,gic-version=3,dumpdtb=virt.dtb -smp 18 -m 2048
dtc -I dtb -O dts virt.dtb
```

The dump replaces the output file. You can omit the kernel and firmware.
Supply `-kernel`, `-initrd` and `-append` as for a direct boot to include the
initramfs addresses and boot arguments. The dump checks the hardware
configuration without opening disk or network backends. Each boot and dump
gets fresh random seeds.

## Boot files

The kernel must be a little-endian arm64 `Image`. a64box unpacks
a gzip `vmlinuz` and a gzip EFI zboot image itself. Unpack other forms first, such as a
zstd zboot image or the PE wrapper around Ubuntu's `vmlinuz`.

`tools/ubuntu` extracts both files from the Ubuntu Server 26.04.1 arm64
live ISO after verifying its checksum. It needs `xorriso`, `zstd` and
`aarch64-linux-gnu-objcopy`.

```bash
tools/ubuntu ubuntu-26.04.1-live-server-arm64.iso target/ubuntu
a64box -kernel target/ubuntu/Image -initrd target/ubuntu/initrd \
    -append "console=ttyAMA0 break=pre-multipath"
```

To boot the live system instead of stopping in the initramfs, attach the
ISO as a disk and drop the `break=` argument. Give the guest 4096 MiB.

```bash
a64box -m 4096 -kernel target/ubuntu/Image -initrd target/ubuntu/initrd \
    -drive file=ubuntu-26.04.1-live-server-arm64.iso,format=raw,media=cdrom \
    -append "console=ttyAMA0 systemd.default_device_timeout_sec=1800"
```

systemd starts, and the installer's first screen appears on the console.
The `systemd.` timeout argument provides extra headroom on slower hosts.

## Console

Guest serial output goes to stdout and stdin feeds the guest. Diagnostics
go to stderr.

When stdin is a terminal, a64box puts it in raw mode: every key reaches the
guest, Ctrl-C included, and the guest echoes and edits the line. Ctrl-A is
the escape key, as in QEMU.

| Keys | Effect |
|---|---|
| Ctrl-A x | Exit a64box. |
| Ctrl-A Ctrl-A | Send Ctrl-A to the guest. |

a64box restores the terminal when it exits. Piped input passes through
unchanged. A guest `poweroff -f` also ends the process.

## Debugging a guest

Inside Linux, use `gdb` or `perf` with guest software stepping, six hardware
breakpoints and four watchpoints per vCPU. The vCPU runs in the interpreter
while the kernel enables single stepping or monitor debug events. Address
comparators can link to a context ID. Unlinked context and VMID breakpoints
are unsupported.

### Connecting from the host

With `-s`, GDB attaches to the running machine. Add `-S` to debug from the
first instruction:

```bash
a64box -s -S -kernel Image -initrd initrd -append "console=ttyAMA0 nokaslr"
gdb-multiarch vmlinux -ex "target remote :1234" -ex "break start_kernel" -ex continue
```

Each vCPU that is powered on appears as a thread. Breakpoints work in kernel
and user code, also before the kernel turns on its page tables. Steps,
registers and memory work as with QEMU. So do `watch`, `rwatch` and `awatch`,
and only accesses to the watched pages slow the guest down. GDB can read and
write RAM, but not device registers. Guest time stands still while the machine
is halted.

Without a host name the server listens on the loopback interface only, unlike
QEMU, which listens on all of them. Anyone who can connect controls the guest
completely. When GDB disconnects without `detach`, the machine stays as it is,
so another session can continue.

## Limitations

- Firmware gets no ACPI tables, so guests that need them do not boot
  (ACPI compatibility is planned: [roadmap §13](roadmap.md)).
- PCI has no bridges, hot plug or expansion ROMs, and only VirtIO devices.

## Troubleshooting

| Message | Cause |
|---|---|
| `unsupported argument` | An option a64box does not implement. |
| `boot files exceed guest RAM` | Raise `-m`, or shrink the initramfs. |
| `unimplemented instruction XXXXXXXX at ...` | The guest ran an instruction a64box lacks. Report the encoding. |
| `this host lacks x86-64-v3 CPU features` | The host CPU predates x86-64-v3 (AVX2/BMI1/BMI2/FMA/LZCNT/POPCNT/SSE4.2/CX16), which a64box requires. |

Set `A64BOX_STATS=FILE` to record per-second counters, PC profiles and fallback
opcode histograms when preparing a bug report.
