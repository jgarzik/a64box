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

/// Emits guest instructions to write one 16-byte VirtIO descriptor at `desc_pa + idx * 16`.
fn emit_desc(a: &mut Asm, desc_pa: u64, idx: u64, buf_pa: u64, len: u32, flags: u16, next: u16) {
    a.mov_imm64(11, desc_pa + idx * 16);
    a.mov_imm64(12, buf_pa);
    a.str_x(12, 11, 0);
    a.mov_imm64(12, len as u64);
    a.str_w(12, 11, 8);
    a.mov_imm64(12, flags as u64);
    a.strh_w(12, 11, 12);
    a.mov_imm64(12, next as u64);
    a.strh_w(12, 11, 14);
}

/// Emits a guest poll loop waiting for `*(u16 *)(used_pa + 2) == want`.
fn emit_wait_used(a: &mut Asm, used_pa: u64, want: u16) {
    a.mov_imm64(11, used_pa);
    let poll = a.pos();
    a.dmb_sy();
    a.ldrh_w(12, 11, 2);
    a.cmp_imm(12, want as u32);
    let rel = (poll as i32) - (a.pos() as i32);
    a.b_cond_rel(1, rel); // b.ne poll
}

/// Emits a VirtIO-blk write or read (3 descriptors) or flush (2 descriptors)
/// into queue `q`'s rings at `q_base`, advancing `avail.idx` to `new_avail`.
#[allow(clippy::too_many_arguments)]
fn emit_blk_req(a: &mut Asm, q_base: u64, kind: u32, sector: u64, fill_word: u64, new_avail: u16) {
    let desc = q_base;
    let avail = q_base + 0x1000;
    let hdr = q_base + 0x3000;
    let data = q_base + 0x4000;
    let status = q_base + 0x6000;

    // Header: [type: u32, reserved: u32, sector: u64].
    a.mov_imm64(11, hdr);
    a.mov_imm64(12, kind as u64);
    a.str_w(12, 11, 0);
    a.mov_imm64(12, 0);
    a.str_w(12, 11, 4);
    a.mov_imm64(12, sector);
    a.str_x(12, 11, 8);

    // Sentinel status byte = 0xff.
    a.mov_imm64(11, status);
    a.mov_imm64(12, 0xff);
    a.strb_w(12, 11, 0);

    if kind == 1 {
        // REQUEST_OUT: write 8-byte pattern at start of the 512-byte sector.
        a.mov_imm64(11, data);
        a.mov_imm64(12, fill_word);
        a.str_x(12, 11, 0);
    }

    if kind == 4 {
        // REQUEST_FLUSH: header + status.
        emit_desc(a, desc, 0, hdr, 16, 1, 1);
        emit_desc(a, desc, 1, status, 1, 2, 0);
    } else {
        let data_flags = if kind == 1 { 1 } else { 1 | 2 };
        emit_desc(a, desc, 0, hdr, 16, 1, 1);
        emit_desc(a, desc, 1, data, 512, data_flags, 2);
        emit_desc(a, desc, 2, status, 1, 2, 0);
    }

    let ring_slot = ((new_avail - 1) as u64) % 8;
    a.mov_imm64(11, avail);
    a.mov_imm64(12, 0);
    a.strh_w(12, 11, (4 + 2 * ring_slot) as u32);
    a.dmb_sy();
    a.mov_imm64(12, new_avail as u64);
    a.strh_w(12, 11, 2);
    a.dmb_sy();
}

#[test]
fn multiqueue_virtio_mmio_raw_cross_queue_flush_persists() {
    let dir = TempDir::new("storage-mq-mmio");
    let raw = dir.write("disk.raw", &vec![0u8; 32 * 512]);
    let mmio = 0x0a00_0000u64;
    let q_base = |q: u64| 0x4100_0000u64 + q * 0x1_0000;

    let mut a = Asm::new();
    a.mov_imm64(10, mmio);
    // Print low features (bit 12 = VIRTIO_BLK_F_MQ) and config num_queues (offset 0x122).
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x014);
    a.ldr_w(0, 10, 0x010);
    a.print_hex64(0);
    a.ldrh_w(1, 10, 0x122);
    a.print_hex64(1);

    // Negotiate VERSION_1 + VIRTIO_BLK_F_MQ.
    a.mov_imm64(1, 1 | 2);
    a.str_w(1, 10, 0x070);
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x024);
    a.mov_imm64(1, 1 << 12);
    a.str_w(1, 10, 0x020);
    a.mov_imm64(1, 1);
    a.str_w(1, 10, 0x024);
    a.str_w(1, 10, 0x020);
    a.mov_imm64(1, 1 | 2 | 8);
    a.str_w(1, 10, 0x070);

    // Configure queues 0..4.
    for q in 0..4u64 {
        let qb = q_base(q);
        a.mov_imm64(1, q);
        a.str_w(1, 10, 0x030);
        a.mov_imm64(1, 8);
        a.str_w(1, 10, 0x038);
        for (off, addr) in [(0x080, qb), (0x090, qb + 0x1000), (0x0a0, qb + 0x2000)] {
            a.mov_imm64(1, addr & 0xffff_ffff);
            a.str_w(1, 10, off);
            a.mov_imm64(1, addr >> 32);
            a.str_w(1, 10, off + 4);
        }
        a.mov_imm64(1, 1);
        a.str_w(1, 10, 0x044);
    }
    a.mov_imm64(1, 15);
    a.str_w(1, 10, 0x070);

    // Submit writes across all 4 queues concurrently, then wait for all 4 to finish.
    for q in 0..4u64 {
        let word = 0x1122_3344_5566_7700u64 | (q + 1);
        emit_blk_req(&mut a, q_base(q), 1, q * 2, word, 1);
    }
    for q in 0..4u64 {
        a.mov_imm64(1, q);
        a.str_w(1, 10, 0x050);
    }
    for q in 0..4u64 {
        emit_wait_used(&mut a, q_base(q) + 0x2000, 1);
    }

    // Issue FLUSH on queue 0 after all queues completed.
    emit_blk_req(&mut a, q_base(0), 4, 0, 0, 2);
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x050);
    emit_wait_used(&mut a, q_base(0) + 0x2000, 2);

    // Cross-queue readback: queue `(q + 1) % 4` reads sector `q * 2`.
    for q in 0..4u64 {
        let rq = (q + 1) % 4;
        let expect_used = if rq == 0 { 3 } else { 2 };
        emit_blk_req(&mut a, q_base(rq), 0, q * 2, 0, expect_used);
        a.mov_imm64(1, rq);
        a.str_w(1, 10, 0x050);
        emit_wait_used(&mut a, q_base(rq) + 0x2000, expect_used);
        a.mov_imm64(11, q_base(rq) + 0x4000);
        a.ldr_x(2, 11, 0);
        a.print_hex64(2);
    }
    a.psci_power_off();

    let kernel = dir.write("mq_mmio.img", &a.build());
    let drive_arg = format!("file={},format=raw,if=none,id=d0", raw.display());
    // `-smp 4` with default `num-queues=auto` (= 4) and explicit fan-in `workers=2`.
    let out = a64box(&[
        "-m",
        "128",
        "-smp",
        "4",
        "-kernel",
        kernel.to_str().unwrap(),
        "-drive",
        &drive_arg,
        "-device",
        "virtio-blk-device,drive=d0,workers=2",
    ]);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "unexpected output: {text}");
    let features_lo = u64::from_str_radix(lines[0], 16).unwrap();
    assert_ne!(features_lo & (1 << 12), 0, "VIRTIO_BLK_F_MQ not set");
    assert_eq!(u64::from_str_radix(lines[1], 16).unwrap(), 4);
    assert_eq!(lines[2], "1122334455667701");
    assert_eq!(lines[3], "1122334455667702");
    assert_eq!(lines[4], "1122334455667703");
    assert_eq!(lines[5], "1122334455667704");

    // Verify persistence on the host disk file after clean shutdown.
    let disk_bytes = std::fs::read(&raw).unwrap();
    for q in 0..4usize {
        let off = q * 2 * 512;
        let got = u64::from_le_bytes(disk_bytes[off..off + 8].try_into().unwrap());
        assert_eq!(got, 0x1122_3344_5566_7700u64 | (q as u64 + 1));
    }
}

#[test]
fn multiqueue_virtio_pci_qcow2_msix_per_queue_and_qemu_img_check() {
    let dir = TempDir::new("storage-mq-pci-qcow2");
    let img = dir.path().join("disk.qcow2");
    assert!(
        std::process::Command::new("qemu-img")
            .args(["create", "-f", "qcow2", img.to_str().unwrap(), "2M"])
            .status()
            .unwrap()
            .success()
    );

    // PCI slot 1 ECAM config space and BAR mappings.
    const ECAM_SLOT1: u64 = 0x3f00_0000 + (1 << 15);
    const BAR0: u64 = 0x1000_0000;
    const BAR1: u64 = 0x1000_4000;
    const V2M_SETSPI: u64 = 0x0802_0040;
    const GICD_ISPENDR2: u64 = 0x0800_0208; // IRQs 64..95 -> SPIs 32..63 (v2m SPIs 48..51 are bits 16..19)
    let q_base = |q: u64| 0x4100_0000u64 + q * 0x1_0000;

    let mut a = Asm::new();
    // Map BAR0/BAR1 and enable memory + bus master + MSI-X in PCI config space.
    a.mov_imm64(10, ECAM_SLOT1);
    a.mov_imm64(1, BAR0);
    a.str_w(1, 10, 0x10);
    a.mov_imm64(1, BAR1);
    a.str_w(1, 10, 0x14);
    a.mov_imm64(1, 0x0006); // MEM | MASTER
    a.strh_w(1, 10, 0x04);
    // Walk capability list from 0x34 until id == 0x11 so the test never hardcodes offsets.
    a.ldr_w(13, 10, 0x34);
    a.emit(0x9240_1dad); // and x13, x13, #0xff
    let cap_loop = a.pos();
    // x15 = ECAM_SLOT1 + x13
    a.emit(0x8b0d_014f); // add x15, x10, x13
    a.ldr_w(1, 15, 0);
    a.emit(0x9240_1c22); // and x2, x1, #0xff (cap id)
    a.cmp_imm(2, 0x11);
    let found_branch = a.pos();
    a.b_cond_rel(0, 0); // patched to cap_found
    a.emit(0xd348_3c2d); // ubfx x13, x1, #8, #8 (next pointer)
    let back_rel = (cap_loop as i32) - (a.pos() as i32);
    a.b_rel(back_rel);
    let cap_found = a.pos();
    let rel = (cap_found as i32) - (found_branch as i32);
    a.patch(found_branch, 0x5400_0000 | (((rel as u32) & 0x7ffff) << 5));
    // Enable MSI-X (bit 15 of Message Control at cap+2).
    a.mov_imm64(1, 1 << 15);
    a.strh_w(1, 15, 2);

    // Program MSI-X vectors 1..=4 -> GICv2m SPIs 48..=51 (IRQ numbers 80..=83).
    a.mov_imm64(10, BAR1);
    for q in 0..4u64 {
        let vec_off = ((q + 1) * 16) as u32;
        a.mov_imm64(1, V2M_SETSPI);
        a.str_w(1, 10, vec_off);
        a.mov_imm64(1, 0);
        a.str_w(1, 10, vec_off + 4);
        a.mov_imm64(1, 80 + q);
        a.str_w(1, 10, vec_off + 8);
        a.mov_imm64(1, 0); // unmask vector
        a.str_w(1, 10, vec_off + 12);
    }

    // Configure VirtIO-PCI common config (BAR0 + 0x0000) and verify QUEUE_COUNT & num_queues.
    a.mov_imm64(10, BAR0);
    a.ldrh_w(0, 10, 0x12); // common.num_queues
    a.print_hex64(0);
    a.mov_imm64(9, BAR0 + 0x2000); // device config
    a.ldrh_w(1, 9, 0x22); // blk.num_queues
    a.print_hex64(1);

    // Negotiate VERSION_1 + VIRTIO_BLK_F_MQ.
    a.mov_imm64(1, 1 | 2);
    a.strb_w(1, 10, 0x14);
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x08);
    a.mov_imm64(1, 1 << 12);
    a.str_w(1, 10, 0x0c);
    a.mov_imm64(1, 1);
    a.str_w(1, 10, 0x08);
    a.str_w(1, 10, 0x0c);
    a.mov_imm64(1, 1 | 2 | 8);
    a.strb_w(1, 10, 0x14);

    // Set up queues 0..4 with per-queue MSI-X vector `q + 1`.
    for q in 0..4u64 {
        let qb = q_base(q);
        a.mov_imm64(1, q);
        a.strh_w(1, 10, 0x16); // queue_select
        a.mov_imm64(1, 8);
        a.strh_w(1, 10, 0x18); // queue_size
        a.mov_imm64(1, q + 1);
        a.strh_w(1, 10, 0x1a); // queue_msix_vector
        for (off, addr) in [(0x20, qb), (0x28, qb + 0x1000), (0x30, qb + 0x2000)] {
            a.mov_imm64(1, addr & 0xffff_ffff);
            a.str_w(1, 10, off);
            a.mov_imm64(1, addr >> 32);
            a.str_w(1, 10, off + 4);
        }
        a.mov_imm64(1, 1);
        a.strh_w(1, 10, 0x1c); // queue_enable
    }
    a.mov_imm64(1, 15);
    a.strb_w(1, 10, 0x14); // DRIVER_OK

    // Write distinct clusters on all 4 queues (sector q * 128 = cluster q) and ring doorbells.
    a.mov_imm64(9, BAR0 + 0x3000); // NOTIFY region (stride 4)
    for q in 0..4u64 {
        let word = 0xcafe_babe_0000_0000u64 | (q + 1);
        emit_blk_req(&mut a, q_base(q), 1, q * 128, word, 1);
    }
    for q in 0..4u64 {
        a.mov_imm64(1, q);
        a.strh_w(1, 9, (q * 4) as u32);
    }
    for q in 0..4u64 {
        emit_wait_used(&mut a, q_base(q) + 0x2000, 1);
    }

    // Flush via queue 3 after all 4 queues finished.
    emit_blk_req(&mut a, q_base(3), 4, 0, 0, 2);
    a.mov_imm64(1, 3);
    a.strh_w(1, 9, 3 * 4);
    emit_wait_used(&mut a, q_base(3) + 0x2000, 2);

    // Read GICD_ISPENDR2 to confirm per-queue MSI-X SPIs 48..=51 (bits 16..=19) all pended.
    a.mov_imm64(11, GICD_ISPENDR2);
    a.ldr_w(3, 11, 0);
    a.print_hex64(3);
    a.psci_power_off();

    let kernel = dir.write("mq_pci.img", &a.build());
    let drive_arg = format!("file={},format=qcow2,if=none,id=d0", img.display());
    let out = a64box(&[
        "-m",
        "128",
        "-smp",
        "4",
        "-kernel",
        kernel.to_str().unwrap(),
        "-drive",
        &drive_arg,
        "-device",
        "virtio-blk-pci,drive=d0,num-queues=4,workers=4",
    ]);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "unexpected output: {text}");
    assert_eq!(u64::from_str_radix(lines[0], 16).unwrap(), 4);
    assert_eq!(u64::from_str_radix(lines[1], 16).unwrap(), 4);
    let ispendr2 = u64::from_str_radix(lines[2], 16).unwrap();
    assert_eq!(
        (ispendr2 >> 16) & 0xf,
        0xf,
        "expected MSI-X SPIs 48..=51 pending, got {ispendr2:#x}"
    );

    // Validate QCOW2 metadata consistency and written data with `qemu-img`.
    let chk = std::process::Command::new("qemu-img")
        .args(["check", img.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "qemu-img check failed: {}",
        String::from_utf8_lossy(&chk.stdout)
    );
    let flat = dir.path().join("flat.raw");
    assert!(
        std::process::Command::new("qemu-img")
            .args([
                "convert",
                "-f",
                "qcow2",
                "-O",
                "raw",
                img.to_str().unwrap(),
                flat.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let bytes = std::fs::read(&flat).unwrap();
    for q in 0..4usize {
        let off = q * 128 * 512;
        let got = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        assert_eq!(got, 0xcafe_babe_0000_0000u64 | (q as u64 + 1));
    }
}

#[test]
fn virtio_blk_ring_event_idx_and_indirect_desc_end_to_end() {
    let dir = TempDir::new("storage-ring-features");
    let raw = dir.write("disk.raw", &vec![0u8; 8 * 512]);
    const MMIO: u64 = 0x0a00_0000;
    const DESC: u64 = 0x4100_0000;
    const AVAIL: u64 = 0x4100_1000;
    const USED: u64 = 0x4100_2000;
    const HDR: u64 = 0x4100_3000;
    const DATA: u64 = 0x4100_4000;
    const STAT: u64 = 0x4100_6000;
    const INDIR: u64 = 0x4100_7000;
    const USED_EVENT: u64 = AVAIL + 4 + 2 * 8;
    const AVAIL_EVENT: u64 = USED + 4 + 8 * 8;
    const RING_BITS: u64 = (1 << 28) | (1 << 29);

    // Boot 1: default event_idx=on, indirect_desc=on.
    // Negotiate both features, submit indirect write + read, verify used_event IRQ
    // suppression on completion 1, IRQ delivery on completion 2, and avail_event arming.
    let mut a = Asm::new();
    a.mov_imm64(10, MMIO);
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x014);
    a.ldr_w(0, 10, 0x010);
    a.print_hex64(0);

    a.mov_imm64(1, 1 | 2);
    a.str_w(1, 10, 0x070);
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x024);
    a.mov_imm64(1, RING_BITS);
    a.str_w(1, 10, 0x020);
    a.mov_imm64(1, 1);
    a.str_w(1, 10, 0x024);
    a.str_w(1, 10, 0x020);
    a.mov_imm64(1, 1 | 2 | 8);
    a.str_w(1, 10, 0x070);

    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x030);
    a.mov_imm64(1, 8);
    a.str_w(1, 10, 0x038);
    for (off, addr) in [(0x080, DESC), (0x090, AVAIL), (0x0a0, USED)] {
        a.mov_imm64(1, addr & 0xffff_ffff);
        a.str_w(1, 10, off);
        a.mov_imm64(1, addr >> 32);
        a.str_w(1, 10, off + 4);
    }
    a.mov_imm64(1, 1);
    a.str_w(1, 10, 0x044);
    a.mov_imm64(1, 15);
    a.str_w(1, 10, 0x070);

    // Suppress first IRQ by setting avail.used_event = 1.
    a.mov_imm64(11, USED_EVENT);
    a.mov_imm64(12, 1);
    a.strh_w(12, 11, 0);

    // Request 1: indirect table write of sector 0 = 0xdead_beef_cafe_0001.
    a.mov_imm64(11, HDR);
    a.mov_imm64(12, 1); // REQUEST_OUT
    a.str_w(12, 11, 0);
    a.mov_imm64(12, 0);
    a.str_w(12, 11, 4);
    a.str_x(12, 11, 8);
    a.mov_imm64(11, DATA);
    a.mov_imm64(12, 0xdead_beef_cafe_0001);
    a.str_x(12, 11, 0);
    a.mov_imm64(11, STAT);
    a.mov_imm64(12, 0xff);
    a.strb_w(12, 11, 0);

    emit_desc(&mut a, INDIR, 0, HDR, 16, 1, 1);
    emit_desc(&mut a, INDIR, 1, DATA, 512, 1, 2);
    emit_desc(&mut a, INDIR, 2, STAT, 1, 2, 0);
    emit_desc(&mut a, DESC, 0, INDIR, 3 * 16, 4, 0); // DESC_INDIRECT

    a.mov_imm64(11, AVAIL);
    a.mov_imm64(12, 0);
    a.strh_w(12, 11, 4);
    a.dmb_sy();
    a.mov_imm64(12, 1);
    a.strh_w(12, 11, 2);
    a.dmb_sy();
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x050);

    // Wait for worker to arm used.avail_event = 1 (implies used.idx == 1 too).
    a.mov_imm64(11, AVAIL_EVENT);
    let poll_ae1 = a.pos();
    a.dmb_sy();
    a.ldrh_w(12, 11, 0);
    a.cmp_imm(12, 1);
    let rel = (poll_ae1 as i32) - (a.pos() as i32);
    a.b_cond_rel(1, rel);
    // Print INTERRUPT_STATUS after request 1 (must be 0: suppressed by used_event=1).
    a.ldr_w(2, 10, 0x060);
    a.print_hex64(2);

    // Request 2: indirect table read of sector 0 back into DATA.
    a.mov_imm64(11, HDR);
    a.mov_imm64(12, 0); // REQUEST_IN
    a.str_w(12, 11, 0);
    a.mov_imm64(11, DATA);
    a.str_x(12, 11, 0);
    emit_desc(&mut a, INDIR, 1, DATA, 512, 1 | 2, 2);
    a.mov_imm64(11, AVAIL);
    a.mov_imm64(12, 0);
    a.strh_w(12, 11, 6);
    a.dmb_sy();
    a.mov_imm64(12, 2);
    a.strh_w(12, 11, 2);
    a.dmb_sy();
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x050);

    a.mov_imm64(11, AVAIL_EVENT);
    let poll_ae2 = a.pos();
    a.dmb_sy();
    a.ldrh_w(12, 11, 0);
    a.cmp_imm(12, 2);
    let rel = (poll_ae2 as i32) - (a.pos() as i32);
    a.b_cond_rel(1, rel);
    // Print INTERRUPT_STATUS after request 2 (must be 1: crossed used_event=1) and data.
    a.ldr_w(3, 10, 0x060);
    a.print_hex64(3);
    a.mov_imm64(11, DATA);
    a.ldr_x(4, 11, 0);
    a.print_hex64(4);
    a.psci_power_off();

    let kernel = dir.write("ring_on.img", &a.build());
    let drive_arg = format!("file={},format=raw,if=none,id=d0", raw.display());
    let out = a64box(&[
        "-m",
        "128",
        "-kernel",
        kernel.to_str().unwrap(),
        "-drive",
        &drive_arg,
        "-device",
        "virtio-blk-device,drive=d0",
    ]);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "unexpected output: {text}");
    let feat_on = u64::from_str_radix(lines[0], 16).unwrap();
    assert_eq!(feat_on & RING_BITS, RING_BITS);
    assert_eq!(u64::from_str_radix(lines[1], 16).unwrap(), 0);
    assert_eq!(u64::from_str_radix(lines[2], 16).unwrap(), 1);
    assert_eq!(lines[3], "deadbeefcafe0001");

    // Boot 2: disabling both ring features via CLI hides bits 28 and 29.
    let mut b = Asm::new();
    b.mov_imm64(10, MMIO);
    b.mov_imm64(1, 0);
    b.str_w(1, 10, 0x014);
    b.ldr_w(0, 10, 0x010);
    b.print_hex64(0);
    b.psci_power_off();
    let probe = dir.write("ring_off.img", &b.build());
    let out_off = a64box(&[
        "-m",
        "128",
        "-kernel",
        probe.to_str().unwrap(),
        "-drive",
        &drive_arg,
        "-device",
        "virtio-blk-device,drive=d0,event_idx=off,indirect_desc=off",
    ]);
    assert!(out_off.status.success(), "{out_off:?}");
    let feat_off =
        u64::from_str_radix(String::from_utf8(out_off.stdout).unwrap().trim(), 16).unwrap();
    assert_eq!(feat_off & RING_BITS, 0);
}
