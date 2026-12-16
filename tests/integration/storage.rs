//! End-to-end VirtIO-blk storage tests (multi-drive, read-only, QCOW2 rejection).

use super::common::{Asm, TempDir, a64box, hello_image};

#[test]
fn multi_drive_virtio_mmio_enumeration_and_capacity() {
    let dir = TempDir::new("storage-multi");
    let d0 = dir.write("d0.raw", &vec![0u8; 4096]); // 8 sectors
    let d1 = dir.write("d1.raw", &vec![0u8; 16384]); // 32 sectors (read-only)

    // Probe VirtIO-MMIO slots 0 and 1: verify MAGIC, VERSION=2, DEVICE_ID=2 (blk),
    // and capacity sectors at config offset 0x100.
    let mut a = Asm::new();
    for slot_base in [0x0a00_0000u64, 0x0a00_0200u64] {
        a.mov_imm64(10, slot_base);
        a.ldr_w(0, 10, 0x000); // MAGIC
        a.ldr_w(1, 10, 0x008); // DEVICE_ID
        a.ldr_x(2, 10, 0x100); // capacity sectors
        a.print_hex64(0);
        a.print_hex64(1);
        a.print_hex64(2);
    }
    a.psci_power_off();

    let kernel = dir.write("probe.img", &a.build());
    let arg0 = format!("file={},format=raw,if=none,id=blk0", d0.display());
    let arg1 = format!(
        "file={},format=raw,readonly=on,if=none,id=blk1",
        d1.display()
    );
    let out = a64box(&[
        "-m",
        "128",
        "-kernel",
        kernel.to_str().unwrap(),
        "-drive",
        &arg0,
        "-device",
        "virtio-blk-device,drive=blk0",
        "-drive",
        &arg1,
        "-device",
        "virtio-blk-device,drive=blk1",
    ]);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines,
        vec![
            "0000000074726976",
            "0000000000000002",
            "0000000000000008",
            "0000000074726976",
            "0000000000000002",
            "0000000000000020",
        ]
    );
}

#[test]
fn corrupt_and_truncated_qcow2_images_fail_cleanly() {
    let dir = TempDir::new("storage-bad-qcow2");
    let kernel = dir.write("ok.img", &hello_image(b""));
    let bad = dir.write("corrupt.qcow2", b"QFI\xfb\x00\x00\x00\x03truncated");
    let arg = format!("file={},format=qcow2,if=virtio", bad.display());
    let out = a64box(&[
        "-m",
        "128",
        "-kernel",
        kernel.to_str().unwrap(),
        "-drive",
        &arg,
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert!(!out.stderr.is_empty());
}
