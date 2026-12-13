fn main() {
    assert_eq!(std::env::var("CARGO_CFG_TARGET_ARCH").unwrap(), "x86_64");
    assert_eq!(std::env::var("CARGO_CFG_TARGET_OS").unwrap(), "linux");
    let root = std::path::Path::new("vendor/arm64emu/src");
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-changed=src/engine.c");
    let mut cc = cc::Build::new();
    cc.extra_warnings(false)
        .include(root)
        .file("src/engine.c")
        .flag("-fno-strict-aliasing");
    for file in [
        "cpu",
        "decode",
        "exception",
        "exec_fpsimd",
        "sysreg",
        "memory",
        "mmu",
        "jit/backend_x86_64",
        "jit/frontend",
        "jit/jit",
        "jit/predecode",
        "devices/gicv2",
        "devices/timer",
        "devices/pl011",
        "devices/psci",
        "console",
        "tty",
    ] {
        cc.file(root.join(file).with_extension("c"));
    }
    // The core uses weak symbols for system registers and firmware hooks.
    cc.cargo_metadata(false).compile("cpu");
    println!(
        "cargo:rustc-link-search=native={}",
        std::env::var("OUT_DIR").unwrap()
    );
    println!("cargo:rustc-link-lib=static:+whole-archive=cpu");
    println!("cargo:rustc-link-lib=m");
}
