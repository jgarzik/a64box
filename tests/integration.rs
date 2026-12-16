//! Consolidated integration test binary for a64box.
//!
//! All Rust integration tests live under `tests/integration/` as submodules of
//! this single binary so `cargo test` compiles once and runs every end-to-end
//! test in parallel.

#[path = "integration/boot.rs"]
mod boot;
#[path = "integration/cli_psci.rs"]
mod cli_psci;
#[path = "integration/common.rs"]
mod common;
#[path = "integration/firmware.rs"]
mod firmware;
#[path = "integration/fp_simd.rs"]
mod fp_simd;
#[path = "integration/gdb.rs"]
mod gdb;
#[path = "integration/net_user.rs"]
mod net_user;
#[path = "integration/smp_modes.rs"]
mod smp_modes;
#[path = "integration/storage.rs"]
mod storage;
