//! End-to-end runs of the armemu binary with a hand-assembled guest.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// An arm64 Image that prints `text` on the PL011 and powers off.
fn image(text: &[u8]) -> Vec<u8> {
    let mut words = vec![
        0x1400_0010, // b +64, over the header
    ];
    words.resize(16, 0);
    words.push(0xd2a1_2001); // movz x1, #0x0900, lsl #16
    for &byte in text {
        words.push(0x5280_0002 | (byte as u32) << 5); // movz w2, #byte
        words.push(0x3900_0022); // strb w2, [x1]
    }
    words.extend([
        0xd2b0_8000, // movz x0, #0x8400, lsl #16
        0xf280_0100, // movk x0, #8: PSCI SYSTEM_OFF
        0xd400_0002, // hvc #0
    ]);
    let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    bytes[16..24].copy_from_slice(&4096u64.to_le_bytes());
    bytes[24..32].copy_from_slice(&2u64.to_le_bytes());
    bytes[56..60].copy_from_slice(b"ARM\x64");
    bytes
}

fn write(name: &str, bytes: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("armemu-boot-{}-{name}", std::process::id()));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
    path
}

/// Runs armemu to completion. A guest that never stops fails the test
/// instead of hanging it.
fn armemu(args: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_armemu"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("armemu {args:?} did not exit");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    child.wait_with_output().unwrap()
}

#[test]
fn guest_prints_and_powers_off() {
    let kernel = write("hello", &image(b"hello\n"));
    let output = armemu(&["-m", "128", "-kernel", kernel.to_str().unwrap()]);
    std::fs::remove_file(kernel).unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"hello\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn unimplemented_instruction_stops_the_machine() {
    // mrs x0, s3_0_c15_c0_0: an implementation-defined register armemu
    // has no model for. Guessing a value would hide the gap.
    let mut bytes = image(b"");
    bytes[68..72].copy_from_slice(&0xd538_f000u32.to_le_bytes());
    let kernel = write("gap", &bytes);
    let output = armemu(&["-m", "128", "-kernel", kernel.to_str().unwrap()]);
    std::fs::remove_file(kernel).unwrap();
    assert_eq!(output.status.code(), Some(1));
    let message = String::from_utf8(output.stderr).unwrap();
    assert!(
        message.contains("unimplemented instruction d538f000 at 40000044"),
        "{message}"
    );
}

#[test]
fn rejects_bad_invocations() {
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
    let kernel = write("bad-debug", &image(b""));
    let bad_debug = Command::new(env!("CARGO_BIN_EXE_armemu"))
        .args(["-m", "128", "-kernel", kernel.to_str().unwrap()])
        .env("ARMEMU_DEBUG", "bogus")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    std::fs::remove_file(kernel).unwrap();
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

    let not_an_image = write("junk", &[0; 128]);
    let output = armemu(&["-kernel", not_an_image.to_str().unwrap()]);
    std::fs::remove_file(not_an_image).unwrap();
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("uncompressed arm64 Linux Image")
    );
}
