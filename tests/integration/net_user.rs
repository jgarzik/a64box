//! End-to-end VirtIO-net (`-netdev user` + `hostfwd`) and VirtIO-rng integration tests.

use super::common::{Asm, TempDir, a64box_env, unused_address};
use std::time::Duration;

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
        let address = unused_address();
        let netdev = format!("user,id=n0,hostfwd=tcp:{address}-:8080");
        let out = a64box_env(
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
            &[("A64BOX_DEBUG", debug_mode)],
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

#[test]
fn virtio_net_pci_multiqueue_cvq_msix_and_cross_queue_arp() {
    let dir = TempDir::new("net-mq-pci");

    const ECAM_SLOT1: u64 = 0x3f00_0000 + (1 << 15);
    const BAR0: u64 = 0x1000_0000;
    const BAR1: u64 = 0x1000_4000;
    const V2M_SETSPI: u64 = 0x0802_0040;
    const GICD_ISPENDR2: u64 = 0x0800_0208; // IRQs 64..95 -> SPIs 80..82 are bits 16..18
    let q_base = |q: u64| 0x4100_0000u64 + q * 0x1_0000;

    let mut a = Asm::new();
    // Map BAR0/BAR1 and enable MEM | MASTER + MSI-X.
    a.mov_imm64(10, ECAM_SLOT1);
    a.mov_imm64(1, BAR0);
    a.str_w(1, 10, 0x10);
    a.mov_imm64(1, BAR1);
    a.str_w(1, 10, 0x14);
    a.mov_imm64(1, 0x0006);
    a.strh_w(1, 10, 0x04);
    // Walk capability list to MSI-X (id == 0x11).
    a.ldr_w(13, 10, 0x34);
    a.emit(0x9240_1dad); // and x13, x13, #0xff
    let cap_loop = a.pos();
    a.emit(0x8b0d_014f); // add x15, x10, x13
    a.ldr_w(1, 15, 0);
    a.emit(0x9240_1c22); // and x2, x1, #0xff
    a.cmp_imm(2, 0x11);
    let found_branch = a.pos();
    a.b_cond_rel(0, 0);
    a.emit(0xd348_3c2d); // ubfx x13, x1, #8, #8
    let back_rel = (cap_loop as i32) - (a.pos() as i32);
    a.b_rel(back_rel);
    let cap_found = a.pos();
    let rel = (cap_found as i32) - (found_branch as i32);
    a.patch(found_branch, 0x5400_0000 | (((rel as u32) & 0x7ffff) << 5));
    a.mov_imm64(1, 1 << 15);
    a.strh_w(1, 15, 2);

    // Program MSI-X vectors 1 (RX0 -> IRQ 80), 2 (TX3 -> IRQ 81), 3 (CVQ -> IRQ 82).
    a.mov_imm64(10, BAR1);
    for (vec, irq) in [(1u64, 80u64), (2, 81), (3, 82)] {
        let off = (vec * 16) as u32;
        a.mov_imm64(1, V2M_SETSPI);
        a.str_w(1, 10, off);
        a.mov_imm64(1, 0);
        a.str_w(1, 10, off + 4);
        a.mov_imm64(1, irq);
        a.str_w(1, 10, off + 8);
        a.mov_imm64(1, 0);
        a.str_w(1, 10, off + 12);
    }

    // Print common.num_queues (9) and net.max_virtqueue_pairs (4).
    a.mov_imm64(10, BAR0);
    a.ldrh_w(0, 10, 0x12);
    a.print_hex64(0);
    a.mov_imm64(9, BAR0 + 0x2000);
    a.ldrh_w(1, 9, 0x08);
    a.print_hex64(1);

    // Negotiate VERSION_1 | MAC | STATUS | CTRL_VQ | MQ | CTRL_MAC_ADDR | NOTF_COAL | VQ_NOTF_COAL.
    a.mov_imm64(1, 1 | 2);
    a.strb_w(1, 10, 0x14);
    a.mov_imm64(1, 0);
    a.str_w(1, 10, 0x08);
    let low_feats = (1u64 << 5) | (1 << 16) | (1 << 17) | (1 << 22) | (1 << 23);
    a.mov_imm64(1, low_feats);
    a.str_w(1, 10, 0x0c);
    a.mov_imm64(1, 1);
    a.str_w(1, 10, 0x08);
    let hi_feats = 1u64 | (1 << (52 - 32)) | (1 << (53 - 32));
    a.mov_imm64(1, hi_feats);
    a.str_w(1, 10, 0x0c);
    a.mov_imm64(1, 1 | 2 | 8);
    a.strb_w(1, 10, 0x14);

    // Configure queues 0 (RX0, vec 1), 7 (TX3, vec 2), and 8 (CVQ, vec 3).
    for (q, vec) in [(0u64, 1u64), (7, 2), (8, 3)] {
        let qb = q_base(q);
        a.mov_imm64(1, q);
        a.strh_w(1, 10, 0x16); // queue_select
        a.mov_imm64(1, 8);
        a.strh_w(1, 10, 0x18); // queue_size
        a.mov_imm64(1, vec);
        a.strh_w(1, 10, 0x1a); // queue_msix_vector
        a.mov_imm64(1, qb);
        a.str_w(1, 10, 0x20);
        a.str_w(31, 10, 0x24);
        a.mov_imm64(1, qb + 0x1000);
        a.str_w(1, 10, 0x28);
        a.str_w(31, 10, 0x2c);
        a.mov_imm64(1, qb + 0x2000);
        a.str_w(1, 10, 0x30);
        a.str_w(31, 10, 0x34);
        a.mov_imm64(1, 1);
        a.strh_w(1, 10, 0x1c); // queue_enable
    }
    a.mov_imm64(1, 1 | 2 | 8 | 4); // DRIVER_OK
    a.strb_w(1, 10, 0x14);

    let emit_wait = |a: &mut Asm, used_pa: u64, want: u16| {
        a.mov_imm64(12, used_pa);
        let spin = a.pos();
        a.ldrh_w(2, 12, 2);
        a.cmp_imm(2, want as u32);
        let back = (spin as i32) - (a.pos() as i32);
        a.b_cond_rel(0x1, back);
        a.dmb_sy();
    };

    let emit_cvq = |a: &mut Asm, slot: u16, out_pa: u64, out_len: u32, in_pa: u64, in_len: u32| {
        let qb = q_base(8);
        let d0 = (slot as u64 * 2) % 8;
        let d1 = (d0 + 1) % 8;
        a.mov_imm64(11, qb + d0 * 16);
        a.mov_imm64(1, out_pa);
        a.str_x(1, 11, 0);
        a.mov_imm64(1, out_len as u64);
        a.str_w(1, 11, 8);
        a.mov_imm64(1, 1); // DESC_NEXT
        a.strh_w(1, 11, 12);
        a.mov_imm64(1, d1);
        a.strh_w(1, 11, 14);

        a.mov_imm64(11, qb + d1 * 16);
        a.mov_imm64(1, in_pa);
        a.str_x(1, 11, 0);
        a.mov_imm64(1, in_len as u64);
        a.str_w(1, 11, 8);
        a.mov_imm64(1, 2); // DESC_WRITE
        a.strh_w(1, 11, 12);
        a.strh_w(31, 11, 14);

        a.mov_imm64(11, qb + 0x1000);
        a.mov_imm64(1, d0);
        a.strh_w(1, 11, 4 + ((slot as u32 % 8) * 2));
        a.dmb_sy();
        a.mov_imm64(1, (slot + 1) as u64);
        a.strh_w(1, 11, 2);
        a.dmb_sy();
        a.mov_imm64(11, BAR0 + 0x3000);
        a.mov_imm64(1, 8);
        a.str_w(1, 11, 8 * 4);
        emit_wait(a, qb + 0x2000, slot + 1);
    };

    // CVQ cmd 0: MQ_VQ_PAIRS_SET(4) -> [4, 0, 4, 0]
    let cmd0_out = 0x4200_0000u64;
    let cmd0_in = 0x4200_0100u64;
    a.mov_imm64(11, cmd0_out);
    a.mov_imm64(1, 0x0004_0004);
    a.str_w(1, 11, 0);
    a.mov_imm64(11, cmd0_in);
    a.mov_imm64(1, 0xa5);
    a.strb_w(1, 11, 0);
    emit_cvq(&mut a, 0, cmd0_out, 4, cmd0_in, 1);

    // CVQ cmd 1: MAC_ADDR_SET(52:54:00:de:ad:be) -> [1, 1, 52, 54, 00, de, ad, be]
    let cmd1_out = 0x4200_0200u64;
    let cmd1_in = 0x4200_0300u64;
    a.mov_imm64(11, cmd1_out);
    a.mov_imm64(1, 0xbe_ad_de_00_54_52_01_01u64);
    a.str_x(1, 11, 0);
    a.mov_imm64(11, cmd1_in);
    a.mov_imm64(1, 0xa5);
    a.strb_w(1, 11, 0);
    emit_cvq(&mut a, 1, cmd1_out, 8, cmd1_in, 1);

    // CVQ cmd 2: NOTF_COAL_VQ_SET(vqn=2, max_packets=5, max_usecs=77)
    let cmd2_out = 0x4200_0400u64;
    let cmd2_in = 0x4200_0500u64;
    a.mov_imm64(11, cmd2_out);
    // bytes 0..2: class=6, cmd=2; bytes 2..6: vqn=2, rsv=0;
    // bytes 6..10: max_packets=5; bytes 10..14: max_usecs=77 (VirtIO 1.3 §5.1.6.7)
    a.mov_imm64(1, 0x0000_0002_0206u64);
    a.str_x(1, 11, 0);
    a.mov_imm64(1, 5);
    a.strh_w(1, 11, 6);
    a.strh_w(31, 11, 8);
    a.mov_imm64(1, 77);
    a.strh_w(1, 11, 10);
    a.strh_w(31, 11, 12);
    a.mov_imm64(11, cmd2_in);
    a.mov_imm64(1, 0xa5);
    a.strb_w(1, 11, 0);
    emit_cvq(&mut a, 2, cmd2_out, 14, cmd2_in, 1);

    // CVQ cmd 3: NOTF_COAL_VQ_GET(vqn=2) -> 9-byte reply
    let cmd3_out = 0x4200_0600u64;
    let cmd3_in = 0x4200_0700u64;
    a.mov_imm64(11, cmd3_out);
    a.mov_imm64(1, 0x0000_0002_0306u64);
    a.str_x(1, 11, 0);
    emit_cvq(&mut a, 3, cmd3_out, 6, cmd3_in, 9);

    // Print CVQ acks (0, 0, 0), updated MAC words, and VQ_GET (usecs, pkts, ack).
    a.mov_imm64(11, cmd0_in);
    a.ldr_w(0, 11, 0);
    a.and_imm_0xf(0, 0);
    a.print_hex64(0);
    a.mov_imm64(9, BAR0 + 0x2000);
    a.ldr_w(0, 9, 0);
    a.ldrh_w(1, 9, 4);
    a.print_hex64(0);
    a.print_hex64(1);
    a.mov_imm64(11, cmd3_in);
    a.ldr_x(0, 11, 0); // max_packets (low 32) | max_usecs (high 32)
    a.print_hex64(0);

    // Post one RX buffer on RX0 (queue 0).
    let rx_buf = 0x4201_0000u64;
    let q0 = q_base(0);
    a.mov_imm64(11, q0);
    a.mov_imm64(1, rx_buf);
    a.str_x(1, 11, 0);
    a.mov_imm64(1, 2048);
    a.str_w(1, 11, 8);
    a.mov_imm64(1, 2); // DESC_WRITE
    a.strh_w(1, 11, 12);
    a.strh_w(31, 11, 14);
    a.mov_imm64(11, q0 + 0x1000);
    a.strh_w(31, 11, 4);
    a.dmb_sy();
    a.mov_imm64(1, 1);
    a.strh_w(1, 11, 2);
    a.dmb_sy();
    a.mov_imm64(11, BAR0 + 0x3000);
    a.str_w(31, 11, 0);

    // Build 12-byte virtio_net_hdr + 42-byte ARP request for 10.0.2.2 on TX3 (queue 7 -> worker 3!).
    let tx_buf = 0x4202_0000u64;
    let mut pkt = [0u8; 12 + 42];
    let new_mac = [0x52u8, 0x54, 0x00, 0xde, 0xad, 0xbe];
    pkt[12..18].copy_from_slice(&[0xff; 6]);
    pkt[18..24].copy_from_slice(&new_mac);
    pkt[24..26].copy_from_slice(&0x0806u16.to_be_bytes());
    pkt[26..34].copy_from_slice(&[0, 1, 8, 0, 6, 4, 0, 1]);
    pkt[34..40].copy_from_slice(&new_mac);
    pkt[40..44].copy_from_slice(&[10, 0, 2, 15]);
    pkt[50..54].copy_from_slice(&[10, 0, 2, 2]);
    a.mov_imm64(11, tx_buf);
    for (i, chunk) in pkt.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        a.mov_imm64(1, u64::from_le_bytes(word));
        a.str_x(1, 11, (i * 8) as u32);
    }

    let q7 = q_base(7);
    a.mov_imm64(11, q7);
    a.mov_imm64(1, tx_buf);
    a.str_x(1, 11, 0);
    a.mov_imm64(1, pkt.len() as u64);
    a.str_w(1, 11, 8);
    a.strh_w(31, 11, 12);
    a.strh_w(31, 11, 14);
    a.mov_imm64(11, q7 + 0x1000);
    a.strh_w(31, 11, 4);
    a.dmb_sy();
    a.mov_imm64(1, 1);
    a.strh_w(1, 11, 2);
    a.dmb_sy();
    a.mov_imm64(11, BAR0 + 0x3000);
    a.mov_imm64(1, 7);
    a.str_w(1, 11, 7 * 4);

    // Wait for TX3 completion AND ARP reply on RX0!
    emit_wait(&mut a, q7 + 0x2000, 1);
    emit_wait(&mut a, q0 + 0x2000, 1);

    // Print first 8 bytes of ARP reply (dst MAC = 52:54:00:de:ad:be + src MAC[0..2] = 52:55)
    // and GICD_ISPENDR2 bits 16..18 (all three distinct MSI-X SPIs 80, 81, 82).
    a.mov_imm64(11, rx_buf + 12);
    a.ldr_x(0, 11, 0);
    a.print_hex64(0);
    // Wait for all three MSI-X writes (SPIs 80, 81, 82 -> GICD_ISPENDR2 bits 16..18)
    // to land after the final RX0 used-ring DMA update.
    a.mov_imm64(11, GICD_ISPENDR2);
    a.mov_imm64(2, 0b111 << 16);
    let wait_irq = a.pos();
    a.ldr_w(0, 11, 0);
    a.emit(0x8a02_0001); // and x1, x0, x2
    a.cmp_reg(1, 2);
    let back = (wait_irq as i32) - (a.pos() as i32);
    a.b_cond_rel(0x1, back); // b.ne wait_irq
    a.print_hex64(0);
    a.psci_power_off();

    let kernel = dir.write("net_mq_pci.img", &a.build());
    let out = a64box_env(
        &[
            "-m",
            "128",
            "-smp",
            "4",
            "-kernel",
            kernel.to_str().unwrap(),
            "-netdev",
            "user,id=n0",
            "-device",
            "virtio-net-pci,netdev=n0,queues=4,workers=4",
        ],
        &[],
        Duration::from_secs(30),
    );
    assert!(out.status.success(), "net-mq-pci failed: {out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 8, "{text}");
    assert_eq!(lines[0], "0000000000000009"); // 2*4 + 1 CVQ
    assert_eq!(lines[1], "0000000000000004"); // max_virtqueue_pairs
    assert_eq!(lines[2], "0000000000000000"); // CTRL_OK
    assert_eq!(lines[3], "00000000de005452"); // updated MAC[0..4]
    assert_eq!(lines[4], "000000000000bead"); // updated MAC[4..6]
    assert_eq!(lines[5], "0000004d00000005"); // max_usecs=77 (hi32) | max_packets=5 (lo32)
    assert_eq!(lines[6], "5552beadde005452"); // ARP reply dst=new_mac, src[0..2]=52:55
    let ispend = u64::from_str_radix(lines[7], 16).unwrap();
    assert_eq!(
        ispend & (0b111 << 16),
        0b111 << 16,
        "expected MSI-X SPIs 80 (RX0), 81 (TX3), and 82 (CVQ) pending, got {ispend:#x}"
    );
}
