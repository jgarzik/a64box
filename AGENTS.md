# Agent guide

Follow [CONTRIBUTING.md](CONTRIBUTING.md); it applies to agents unchanged.
Read [DESIGN.md](DESIGN.md) before changing behaviour and
[doc/roadmap.md](doc/roadmap.md) before choosing work.

Rules that are easy to miss:

- The host is x86-64-v3 Linux only. Add no portability layers.
- The runtime is Rust only. Add no C, C++ or native-build crates.
- An unimplemented instruction must stop the machine, never act as a no-op.
- Every semantic change carries a test.
- Never weaken semantics to pass a benchmark or a boot.
