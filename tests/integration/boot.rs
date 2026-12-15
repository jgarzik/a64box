//! Basic boot, unimplemented-instruction stop, and CLI rejection tests.

use super::common::{TempDir, armemu, armemu_env, hello_image};
use std::time::Duration;

#[test]
fn guest_prints_and_powers_off() {
    let dir = TempDir::new("boot-hello");
    let kernel = dir.write("hello.img", &hello_image(b"hello\n"));
    let output = armemu(&["-m", "128", "-kernel", kernel.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"hello\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn unimplemented_instruction_stops_the_machine() {
    // mrs x0, s3_0_c15_c0_0: implementation-defined register armemu lacks.
    let dir = TempDir::new("boot-gap");
    let mut bytes = hello_image(b"");
    bytes[68..72].copy_from_slice(&0xd538_f000u32.to_le_bytes());
    let kernel = dir.write("gap.img", &bytes);
    let output = armemu(&["-m", "128", "-kernel", kernel.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let message = String::from_utf8(output.stderr).unwrap();
    assert!(
        message.contains("unimplemented instruction d538f000 at 40000044"),
        "{message}"
    );
}

#[test]
fn rejects_bad_invocations() {
    let dir = TempDir::new("boot-reject");
    let help = armemu(&["--help"]);
    assert!(help.status.success());
    assert!(
        String::from_utf8(help.stdout)
            .unwrap()
            .starts_with("armemu -kernel")
    );

    for flag in ["--version", "-version"] {
        let ver = armemu(&[flag]);
        assert!(ver.status.success());
        assert_eq!(
            String::from_utf8(ver.stdout).unwrap().trim(),
            concat!("armemu ", env!("CARGO_PKG_VERSION"))
        );
    }

    let unknown = armemu(&["-kernel", "Image", "-cpu", "max"]);
    assert_eq!(unknown.status.code(), Some(1));
    assert!(
        String::from_utf8(unknown.stderr)
            .unwrap()
            .contains("unsupported argument")
    );

    // Invalid ARMEMU_DEBUG flags must fail fast instead of silently acting as no-ops.
    let kernel = dir.write("bad-debug.img", &hello_image(b""));
    let bad_debug = armemu_env(
        &["-m", "128", "-kernel", kernel.to_str().unwrap()],
        &[("ARMEMU_DEBUG", "bogus")],
        Duration::from_secs(15),
    );
    assert_eq!(bad_debug.status.code(), Some(1));
    assert!(
        String::from_utf8(bad_debug.stderr)
            .unwrap()
            .contains("unknown ARMEMU_DEBUG flag")
    );

    let missing = armemu(&["-kernel", "/nonexistent/Image"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(
        String::from_utf8(missing.stderr)
            .unwrap()
            .contains("/nonexistent/Image")
    );

    let not_an_image = dir.write("junk.img", &[0; 128]);
    let output = armemu(&["-kernel", not_an_image.to_str().unwrap()]);
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("uncompressed arm64 Linux Image")
    );
}
