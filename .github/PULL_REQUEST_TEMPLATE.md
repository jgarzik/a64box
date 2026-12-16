## Summary

<!-- Explain what changed, why, and key design trade-offs. -->

## Verification

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --release --locked --all-targets -- -D warnings`
- [ ] `cargo test --release --locked` and `cargo test --locked`
- [ ] Relevant guest/oracle checks (`tools/check-*`, `tools/difftest`, `tools/risu`, `tools/archtest`)
- [ ] Every semantic change carries a test (preferring QEMU/architectural oracle checks)
- [ ] Pure-Rust runtime preserved (no C/C++ sources or `cc`/`cmake`/`bindgen` crates)
- [ ] Documentation updated (`DESIGN.md`, `doc/roadmap.md`, guides) where affected
