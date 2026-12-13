# User guide

How to boot a guest with armemu. For installation and host setup, see the
[admin guide](admin-guide.md).

## Synopsis

```bash
armemu -kernel Image [-initrd initrd] [-append CMDLINE] [-m MiB]
       [-drive file=FILE,format=raw,if=virtio[,readonly=on]]
       [-machine virt] [-cpu cortex-a57|neoverse-n1] [-smp 1..=8] [-nographic]
```

| Option | Meaning |
|---|---|
| `-kernel FILE` | Uncompressed arm64 Linux `Image`. Required. |
| `-initrd FILE` | Initial ramdisk. |
| `-append TEXT` | Kernel command line. Default `console=ttyAMA0`. |
| `-m MiB` | Guest RAM, 128–65536. Default 2048. |
| `-drive OPTIONS` | One raw disk image on a VirtIO block device. |
| `-device virtio-blk-device,drive=ID` | Attaches a drive declared with `if=none,id=ID`. |
| `-cpu MODEL` | `cortex-a57` (default, ARMv8.0) or `neoverse-n1` (adds LSE atomics). |
| `-smp N` | Number of vCPUs, 1–8 (GICv2). Default 1. |
| `-machine virt`, `-nographic` | Accepted for QEMU compatibility. |

Option names match `qemu-system-aarch64`. Any other option or value is an
error; armemu never ignores an argument.

## Guest machine

| Component | Provided |
|---|---|
| CPU | 1–8 cores (`cortex-a57` ARMv8.0 or `neoverse-n1` + LSE atomics); FP, AdvSIMD, CRC32; EL0/EL1; 4 KiB pages |
| Interrupts | GICv2 |
| Timers | ARM generic timers on host wall-clock time |
| Console | PL011 at `ttyAMA0` |
| Clock | PL031 real-time clock that follows host time |
| Storage | One VirtIO block device over MMIO, when `-drive` is given |
| Power | PSCI `CPU_ON`/`CPU_OFF`/`AFFINITY_INFO` for SMP, plus power-off and reset |

The guest has no network device.

## Disks

`-drive` takes QEMU's comma-separated options. armemu accepts these:

| Option | Meaning |
|---|---|
| `file=FILE` | The image. Required. |
| `format=raw` | The only format. It is also the default. |
| `if=virtio` | Attach to the VirtIO block device. The default. |
| `if=none,id=ID` | Declare only; attach with `-device virtio-blk-device,drive=ID`. |
| `readonly=on` | Open the image read-only and tell the guest. |
| `media=cdrom` | Same as `readonly=on`. |

The guest sees the disk as `/dev/vda`. Without `readonly=on`, guest writes
go straight to the image file. armemu serves each request before the guest
continues, so a slow host disk slows the guest.

## Boot files

The kernel must be a little-endian, 4 KiB-page arm64 `Image`. A compressed
`vmlinuz` or an EFI zboot image fails with
`expected an uncompressed arm64 Linux Image`; decompress it first.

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
The `systemd.` timeout argument provides extra headroom when running
without JIT (`ARMEMU_JIT=0`) or on slower hosts.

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

- The CPU has no cryptographic extension. Its ID registers say so, and
  guests fall back to generic code.
- AdvSIMD and floating-point instructions currently fall back to the
  reference interpreter rather than native JIT code.
- Up to 8 vCPUs (GICv2), one raw disk, no network, no UEFI.

The [roadmap](roadmap.md) tracks each of these.

## Troubleshooting

| Message | Cause |
|---|---|
| `unsupported argument` | An option armemu does not implement. |
| `boot files exceed guest RAM` | Raise `-m`, or shrink the initramfs. |
| `unimplemented instruction XXXXXXXX at ...` | The guest ran an instruction armemu lacks. Report the encoding. |
| `this host lacks FMA` | The host CPU predates x86-64-v3, which armemu requires. |

Set `ARMEMU_TRACE=1` to log every executed instruction to stderr when
preparing a report.
