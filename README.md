# armemu

armemu boots AArch64 Linux on x86-64 Linux using dynamic translation. The
direct-boot machine runs one vCPU with a GICv2, architected timer, PL011
serial console and PSCI. It targets kernel development and rescue work.
The [roadmap](doc/roadmap.md) covers the general-purpose server target.

## Boot Ubuntu Server

Install Rust, a C compiler, Python 3.11 or later, `xorriso`, `zstd` and
`binutils-aarch64-linux-gnu`. Use the standard [Ubuntu Server 26.04.1 arm64
ISO](https://cdimage.ubuntu.com/ubuntu/releases/26.04.1/release/).
The extraction tool verifies its SHA-256 and creates a new boot directory.

```bash
cargo build --release --locked
tools/ubuntu ~/tmp/ubuntu-26.04.1-live-server-arm64.iso* target/ubuntu
target/release/armemu -machine virt -smp 1 -m 2048 -nographic \
    -kernel target/ubuntu/Image -initrd target/ubuntu/initrd \
    -append 'console=ttyAMA0 break=pre-multipath quiet'
```

Wait for the `(initramfs)` prompt. Run `uname -a` and `cat /proc/1/comm`.
Type `poweroff -f` to shut down or press Ctrl-A then X to quit. To start the
shell directly as PID 1, replace `break=pre-multipath` with `rdinit=/bin/sh`.

The CLI requires an uncompressed little-endian arm64 Linux `Image` and an
initramfs. RAM ranges from 128 to 3072 MiB and defaults to 2048. The guest
uses 4 KiB pages. Use trusted guest images during development.

Run `cargo test --locked` for loader tests. See [design](DESIGN.md) for
runtime boundaries, [research](doc/research.md) for compiler measurements
and the [Ubuntu benchmark](doc/benchmark.md) for guest performance.

## License

Original armemu code uses [GPL-3.0-only](LICENSE). The imported CPU and
device library retains its [Apache-2.0 license](vendor/arm64emu/LICENSE)
and [notices](vendor/arm64emu/NOTICE).
