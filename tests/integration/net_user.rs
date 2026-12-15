//! End-to-end VirtIO-net (`-netdev user` + `hostfwd`) and VirtIO-rng integration tests.

use super::common::{Asm, TempDir, armemu_env};
use std::net::TcpListener;
use std::time::Duration;

fn free_port() -> u16 {
    let sock = TcpListener::bind("127.0.0.1:0").unwrap();
    sock.local_addr().unwrap().port()
}

#[test]
fn virtio_net_user_mac_and_virtio_rng_entropy_work_across_tiers() {
    let dir = TempDir::new("net-rng");

    // Slot 0 (0x0a00_0000): virtio-net-device (DEVICE_ID=1), MAC bytes at 0x100..0x106.
    // Slot 1 (0x0a00_0200): virtio-rng-device (DEVICE_ID=4), pull 16 random bytes via virtqueue 0.
    let mut a = Asm::new();
    // Net probe
    a.mov_imm64(10, 0x0a00_0000);
    a.ldr_w(0, 10, 0x008); // DEVICE_ID == 1
    a.ldr_w(1, 10, 0x100); // MAC[0..4]
    a.ldrh_w(2, 10, 0x104); // MAC[4..6]
    a.print_hex64(0);
    a.print_hex64(1);
    a.print_hex64(2);

    // RNG probe + 16-byte entropy request
    a.mov_imm64(10, 0x0a00_0200);
    a.ldr_w(0, 10, 0x008); // DEVICE_ID == 4
    a.print_hex64(0);

    a.mov_imm64(11, 0x4010_0000); // queue base
    a.mov_imm64(12, 0x4011_0000); // entropy destination
    a.str_x(31, 12, 0);
    a.str_x(31, 12, 8);
    // Reset, ACK|DRIVER, VERSION_1, FEATURES_OK
    a.str_w(31, 10, 0x070);
    a.movz(1, 3, 0);
    a.str_w(1, 10, 0x070);
    a.movz(1, 1, 0);
    a.str_w(1, 10, 0x024);
    a.str_w(1, 10, 0x020);
    a.movz(1, 0x0b, 0);
    a.str_w(1, 10, 0x070);
    // Queue 0, size 8
    a.str_w(31, 10, 0x030);
    a.movz(1, 8, 0);
    a.str_w(1, 10, 0x038);
    a.str_w(11, 10, 0x080);
    a.str_w(31, 10, 0x084);
    a.add_imm(1, 11, 0x100);
    a.str_w(1, 10, 0x090);
    a.str_w(31, 10, 0x094);
    a.add_imm(1, 11, 0x200);
    a.str_w(1, 10, 0x0a0);
    a.str_w(31, 10, 0x0a4);
    a.movz(1, 1, 0);
    a.str_w(1, 10, 0x044);
    a.movz(1, 0x0f, 0);
    a.str_w(1, 10, 0x070);

    // Desc 0: writable 16-byte buffer at 0x4011_0000
    a.str_x(12, 11, 0);
    a.movz(1, 16, 0);
    a.str_w(1, 11, 8);
    a.movz(1, 2, 0); // DESC_WRITE
    a.strh_w(1, 11, 12);
    a.strh_w(31, 11, 14);
    // Avail slot 0 -> desc 0, avail.idx = 1, notify queue 0
    a.strh_w(31, 11, 0x104);
    a.dmb_sy();
    a.movz(1, 1, 0);
    a.strh_w(1, 11, 0x102);
    a.dmb_sy();
    a.str_w(31, 10, 0x050);
    // Wait used.idx == 1
    let spin = a.pos();
    a.ldrh_w(2, 11, 0x202);
    a.cmp_imm(2, 1);
    let back = (spin as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, back);
    a.dmb_sy();

    a.ldr_x(3, 12, 0);
    a.ldr_x(4, 12, 8);
    a.print_hex64(3);
    a.print_hex64(4);
    a.psci_power_off();

    let kernel = dir.write("net_rng.img", &a.build());
    let mut entropies = Vec::new();
    for debug_mode in ["nojit", "t1-sync", "jit-sync"] {
        let port = free_port();
        let netdev = format!("user,id=n0,hostfwd=tcp:127.0.0.1:{port}-:8080");
        let out = armemu_env(
            &[
                "-m",
                "128",
                "-kernel",
                kernel.to_str().unwrap(),
                "-netdev",
                &netdev,
                "-device",
                "virtio-net-device,netdev=n0,mac=52:54:00:aa:bb:cc",
                "-device",
                "virtio-rng-device",
            ],
            &[("ARMEMU_DEBUG", debug_mode)],
            Duration::from_secs(30),
        );
        assert!(out.status.success(), "mode {debug_mode} failed: {out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 6, "{text}");
        assert_eq!(lines[0], "0000000000000001"); // virtio-net
        assert_eq!(lines[1], "00000000aa005452"); // MAC[0..4] LE
        assert_eq!(lines[2], "000000000000ccbb"); // MAC[4..6] LE
        assert_eq!(lines[3], "0000000000000004"); // virtio-rng
        let e = format!("{}{}", lines[4], lines[5]);
        assert_ne!(e, "0".repeat(32), "virtio-rng returned all zeros");
        entropies.push(e);
    }
    // Two independent boots should not return the exact same 128-bit entropy.
    assert_ne!(entropies[0], entropies[1]);
}
