//! Drop-in QEMU CLI flags and in-place PSCI `SYSTEM_RESET` reboot tests.

use super::common::{Asm, TempDir, a64box, hello_image};

/// Emits a bare-metal VirtIO-MMIO v2 single-sector read or write helper at `slot_base`.
/// Uses `x10 = slot_base`, `x11 = queue_base` (`0x4010_0000`), `x12 = req_hdr`, `x13 = data_buf`,
/// `x14 = status_buf`.
fn emit_virtio_blk_init(a: &mut Asm, slot_base: u64, queue_base: u64) {
    a.mov_imm64(10, slot_base);
    a.mov_imm64(11, queue_base);
    // Reset, ACK|DRIVER
    a.str_w(31, 10, 0x070);
    a.movz(1, 3, 0);
    a.str_w(1, 10, 0x070);
    // Driver features high word: FEATURE_VERSION_1 (bit 0 of word 1)
    a.movz(1, 1, 0);
    a.str_w(1, 10, 0x024);
    a.str_w(1, 10, 0x020);
    // FEATURES_OK (0x0b)
    a.movz(1, 0x0b, 0);
    a.str_w(1, 10, 0x070);
    // Queue 0, size 8
    a.str_w(31, 10, 0x030);
    a.movz(1, 8, 0);
    a.str_w(1, 10, 0x038);
    // Desc = queue_base + 0x000, Avail = +0x100, Used = +0x200 (all < 4 GiB)
    a.str_w(11, 10, 0x080);
    a.str_w(31, 10, 0x084);
    a.add_imm(1, 11, 0x100);
    a.str_w(1, 10, 0x090);
    a.str_w(31, 10, 0x094);
    a.add_imm(1, 11, 0x200);
    a.str_w(1, 10, 0x0a0);
    a.str_w(31, 10, 0x0a4);
    // Queue ready = 1, DRIVER_OK = 0x0f
    a.movz(1, 1, 0);
    a.str_w(1, 10, 0x044);
    a.movz(1, 0x0f, 0);
    a.str_w(1, 10, 0x070);
}

/// Issues a synchronous 1-sector VirtIO-blk request (req_type: 0=IN, 1=OUT, 4=FLUSH) at sector 0.
/// `avail_slot` is the 1-based expected used index after completion.
fn emit_virtio_blk_io(
    a: &mut Asm,
    req_type: u32,
    data_pa: u64,
    hdr_pa: u64,
    status_pa: u64,
    avail_idx_after: u16,
) {
    // Write request header (type, reserved=0, sector=0)
    a.mov_imm64(12, hdr_pa);
    a.movz(1, req_type as u16, 0);
    a.str_w(1, 12, 0);
    a.str_w(31, 12, 4);
    a.str_x(31, 12, 8);

    // Status sentinel = 0xff
    a.mov_imm64(14, status_pa);
    a.movz(1, 0xff, 0);
    a.strb_w(1, 14, 0);

    // Desc 0: header (16 bytes, NEXT=1 -> next=1)
    a.str_x(12, 11, 0);
    a.movz(1, 16, 0);
    a.str_w(1, 11, 8);
    a.movz(1, 1, 0); // DESC_NEXT
    a.strh_w(1, 11, 12);
    a.movz(1, 1, 0);
    a.strh_w(1, 11, 14);

    // Desc 1: data (512 bytes, NEXT | WRITE if IN -> next=2)
    a.mov_imm64(13, data_pa);
    a.str_x(13, 11, 16);
    a.movz(1, 512, 0);
    a.str_w(1, 11, 24);
    let data_flags = if req_type == 0 { 3u16 } else { 1u16 };
    a.movz(1, data_flags, 0);
    a.strh_w(1, 11, 28);
    a.movz(1, 2, 0);
    a.strh_w(1, 11, 30);

    // Desc 2: status (1 byte, WRITE=2)
    a.str_x(14, 11, 32);
    a.movz(1, 1, 0);
    a.str_w(1, 11, 40);
    a.movz(1, 2, 0); // DESC_WRITE
    a.strh_w(1, 11, 44);
    a.strh_w(31, 11, 46);

    // Avail ring entry at slot (avail_idx_after - 1) % 8 -> head 0
    let slot = ((avail_idx_after - 1) % 8) as u32;
    a.strh_w(31, 11, 0x104 + slot * 2);
    a.dmb_sy();
    a.movz(1, avail_idx_after, 0);
    a.strh_w(1, 11, 0x102);
    a.dmb_sy();
    // Notify queue 0
    a.str_w(31, 10, 0x050);

    // Spin until used.idx == avail_idx_after
    let spin = a.pos();
    a.ldrh_w(2, 11, 0x202);
    a.cmp_imm(2, avail_idx_after as u32);
    let back = (spin as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, back); // b.ne spin
    a.dmb_sy();
}

#[test]
fn dropin_qemu_cli_flags_boot_cleanly() {
    let dir = TempDir::new("cli-dropin");
    let kernel = dir.write("ok.img", &hello_image(b"DROPIN_OK\n"));
    let output = a64box(&[
        "-M",
        "virt-8.2,gic-version=2",
        "-accel",
        "tcg,thread=multi",
        "-nodefaults",
        "-display",
        "none",
        "-serial",
        "mon:stdio",
        "-monitor",
        "none",
        "-m",
        "256M",
        "-smp",
        "cpus=2,cores=2,threads=1,sockets=1",
        "-cpu",
        "neoverse-n1",
        "-kernel",
        kernel.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"DROPIN_OK\n");
}

#[test]
fn psci_reset_with_no_reboot_exits_immediately() {
    let dir = TempDir::new("psci-noreboot");
    let mut a = Asm::new();
    a.print_str(b"RESET_ONCE\n");
    a.psci_reset();
    let kernel = dir.write("reset.img", &a.build());
    let output = a64box(&[
        "-m",
        "128",
        "-no-reboot",
        "-kernel",
        kernel.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"RESET_ONCE\n");
}

#[test]
fn psci_system_reset_reboots_in_place_and_persists_disk_writes() {
    let dir = TempDir::new("psci-reboot");
    let disk = dir.write("state.raw", &vec![0u8; 4096]);

    // Bare-metal guest:
    // 1. Read sector 0 from VirtIO-blk slot 0 (0x0a00_0000).
    // 2. If dword0 == 0x5245_4254 ("REBT"), print "BOOT2_OK\n" and PSCI SYSTEM_OFF.
    // 3. Otherwise write 0x5245_4254 to sector 0, flush, print "BOOT1_RESET\n", and PSCI SYSTEM_RESET!
    let mut a = Asm::new();
    emit_virtio_blk_init(&mut a, 0x0a00_0000, 0x4010_0000);
    emit_virtio_blk_io(&mut a, 0, 0x4011_0000, 0x4010_1000, 0x4010_1100, 1);

    a.mov_imm64(13, 0x4011_0000);
    a.ldr_w(3, 13, 0);
    a.mov_imm64(4, 0x5245_4254);
    a.cmp_reg(3, 4);
    let branch_to_boot2 = a.pos();
    a.emit(0); // patched b.eq -> boot2

    // Boot 1 path: write marker to sector 0 and reboot in place.
    a.str_w(4, 13, 0);
    emit_virtio_blk_io(&mut a, 1, 0x4011_0000, 0x4010_1000, 0x4010_1100, 2);
    a.print_str(b"BOOT1_RESET\n");
    a.psci_reset();

    // Boot 2 path: marker persisted across reset!
    let boot2_pos = a.pos();
    let rel = (boot2_pos as i32) - (branch_to_boot2 as i32);
    a.patch(
        branch_to_boot2,
        0x5400_0000 | (((rel as u32) & 0x7ffff) << 5), // b.eq
    );
    a.print_str(b"BOOT2_OK\n");
    a.psci_power_off();

    let kernel = dir.write("reboot.img", &a.build());
    let drive_arg = format!("file={},format=raw,if=virtio", disk.display());
    let output = a64box(&[
        "-m",
        "128",
        "-kernel",
        kernel.to_str().unwrap(),
        "-drive",
        &drive_arg,
    ]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"BOOT1_RESET\nBOOT2_OK\n");

    // Verify host disk file actually has the persisted marker.
    let raw = std::fs::read(&disk).unwrap();
    assert_eq!(&raw[0..4], &0x5245_4254u32.to_le_bytes());
}

#[test]
fn dumpdtb_describes_the_machine_without_starting_it() {
    let dir = TempDir::new("dumpdtb");
    let path = dir.path().join("virt.dtb");
    let machine = format!("virt,dumpdtb={}", path.display());
    let out = a64box(&["-M", &machine, "-smp", "18", "-device", "virtio-rng-device"]);
    assert!(out.status.success(), "{:?}", out.stderr);
    let tree = std::fs::read(&path).unwrap();
    assert_eq!(&tree[..4], &0xd00d_feedu32.to_be_bytes());
    assert_eq!(&tree[4..8], &(tree.len() as u32).to_be_bytes());
    for name in ["cpu@101", "arm,gic-v3", "virtio_mmio@a000000"] {
        assert!(
            tree.windows(name.len()).any(|s| s == name.as_bytes()),
            "{name}"
        );
    }

    let kernel = dir.write("Image", &hello_image(b"must not run"));
    let initrd = dir.write("initrd", b"data");
    let out = a64box(&[
        "-machine",
        &machine,
        "-kernel",
        kernel.to_str().unwrap(),
        "-initrd",
        initrd.to_str().unwrap(),
        "-append",
        "test_bootargs",
    ]);
    assert!(out.status.success() && out.stdout.is_empty());
    let tree = std::fs::read(&path).unwrap();
    for name in ["linux,initrd-start", "linux,initrd-end", "test_bootargs"] {
        assert!(tree.windows(name.len()).any(|s| s == name.as_bytes()));
    }
    for bad in ["virt,dumpdtb=", "virt,dumpdtb=a,dumpdtb=b"] {
        assert!(!a64box(&["-M", bad]).status.success());
    }
}
