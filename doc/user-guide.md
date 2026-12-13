# User guide

How to boot a guest with armemu. For installation and host setup, see the
[admin guide](admin-guide.md).

## Synopsis

```bash
armemu -kernel Image [-initrd initrd] [-append CMDLINE] [-m MiB]
       [-machine virt] [-smp 1] [-nographic]
```

| Option | Meaning |
|---|---|
| `-kernel FILE` | Uncompressed arm64 Linux `Image`. Required. |
| `-initrd FILE` | Initial ramdisk. |
| `-append TEXT` | Kernel command line. Default `console=ttyAMA0`. |
| `-m MiB` | Guest RAM, 128–65536. Default 2048. |
| `-machine virt`, `-smp 1`, `-nographic` | Accepted for QEMU compatibility. |

Option names match `qemu-system-aarch64`. Any other option or value is an
error; armemu never ignores an argument.

## Guest machine

| Component | Provided |
|---|---|
| CPU | One ARMv8.0 core with FP, AdvSIMD and CRC32; EL0 and EL1; 4 KiB pages |
| Interrupts | GICv2 |
| Timers | ARM generic timers on host wall-clock time |
| Console | PL011 at `ttyAMA0` |
| Power | PSCI power-off and reset; both end the process |

The guest has no disk or network device. Everything it needs must be in the
initramfs.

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

## Console

Guest serial output goes to stdout and stdin feeds the guest. The terminal
stays in its normal line mode, so input reaches the guest a line at a time.
Diagnostics go to stderr. Exit with a guest `poweroff -f`, or interrupt the
process.

## Limitations

- The CPU has no cryptographic extension. Its ID registers say so, and
  guests fall back to generic code.
- Execution is interpreted. Expect it to be slower than QEMU.
- One vCPU, no storage, no network, no UEFI.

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
