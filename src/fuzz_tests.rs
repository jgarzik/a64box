//! Structured seeded fuzz tests covering every untrusted input and guest
//! MMIO / DMA attack surface:
//! 1. A64 instruction decoder (`cpu::decode`)
//! 2. VirtIO-MMIO rings & descriptors (`blk`, `net`, `rng`)
//! 3. QCOW2 v2/v3 parser, L1/L2/refcount walker, and compressed cluster decoder
//! 4. `UserNet` Ethernet/ARP/IPv4/ICMP/DHCP/DNS/UDP/TCP parser
//! 5. Platform MMIO (`GICv2`, `GICv3`, `PL011`, `PL031`, flash, `Board` bus)
//! 6. PCI configuration space (ECAM BARs, virtio PCI messages)
//! 7. Linux Image loader, FDT builder, and CLI argument parser
//!
//! Runs deterministically in CI under `cargo test` (with overflow checks in
//! debug mode and optimized in release). Set `A64BOX_FUZZ_SEED` and
//! `A64BOX_FUZZ_SCALE` (via `tools/fuzz`) for long-running campaigns.

use crate::board::{Board, Devices, FLASH_BASE, FLASH_SIZE, RAM_BASE, Topology};
use crate::cli::parse;
use crate::cpu::decode::key;
use crate::cpu::decode::{Insn, decode};
use crate::dev::VirtioDev;
use crate::dev::gic::{Gic, Version};
use crate::dev::net_user::UserNet;
use crate::dev::pflash::Pflash;
use crate::dev::pl011::Pl011;
use crate::dev::pl031::Pl031;
use crate::dev::qcow2::Qcow2Disk;
use crate::dev::virtio::{BlockBackend, VirtioBlock};
use crate::dev::virtio_net::{NetBackend, VirtioNet};
use crate::dev::virtio_rng::VirtioRng;
use crate::fdt;
use crate::loader;
use crate::ram::Ram;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

struct Rng(u64);

impl Rng {
    fn from_env(salt: u64) -> Self {
        let base = std::env::var("A64BOX_FUZZ_SEED")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0x5eed_cafe_1234_5678);
        Self(base ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    #[inline]
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    fn mutate_bytes(&mut self, buf: &mut Vec<u8>) {
        let ops = 1 + self.range(6);
        for _ in 0..ops {
            if buf.is_empty() {
                buf.push(self.next_u64() as u8);
                continue;
            }
            match self.range(5) {
                0 => {
                    let i = self.range(buf.len());
                    buf[i] ^= 1u8 << self.range(8);
                }
                1 => {
                    let i = self.range(buf.len());
                    buf[i] = self.next_u64() as u8;
                }
                2 => {
                    // Interesting boundary bytes / integers
                    let i = self.range(buf.len());
                    let vals = [0u8, 1, 0x7f, 0x80, 0xfe, 0xff];
                    buf[i] = vals[self.range(vals.len())];
                }
                3 if buf.len() > 1 => {
                    let new_len = self.range(buf.len());
                    buf.truncate(new_len);
                }
                _ => {
                    if buf.len() < 4096 {
                        let extra = 1 + self.range(16);
                        for _ in 0..extra {
                            buf.push(self.next_u64() as u8);
                        }
                    }
                }
            }
        }
    }
}

fn fuzz_scale() -> usize {
    std::env::var("A64BOX_FUZZ_SCALE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1)
}

fn temp_file(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("a64box-fuzz-{}-{tag}", std::process::id()))
}

#[test]
fn fuzz_a64_decoder() {
    let mut rng = Rng::from_env(1);
    let iters = 50_000 * fuzz_scale();
    // Seed corpus spanning every A64 encoding family (ALU, branch, sys, mem, LSE, FP, SIMD, Crypto).
    let seeds: [u32; 16] = [
        0x9100_83ff, // add sp, sp, #32
        0xd280_0020, // movz x0, #1
        0x9400_0002, // bl +8
        0xd538_0000, // mrs x0, midr_el1
        0xd500_419f, // msr pan, #1
        0xf940_0000, // ldr x0, [x0]
        0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
        0xc85f_fc00, // ldaxr x0, [x0]
        0xc8a0_7c41, // cas x0, x1, [x2]
        0xf820_0041, // ldadd x0, x1, [x2]
        0x1e20_2800, // fadd s0, s0, s0
        0x4e20_8400, // add v0.16b, v0.16b, v0.16b
        0x4e28_4841, // aese v1.16b, v2.16b
        0x0ee3_e041, // pmull v1.1q, v2.1d, v3.1d
        0x5e03_4041, // sha256h q1, q2, v3.4s
        0x5e28_2841, // sha256su0 v1.4s, v2.4s
    ];
    let mut defined = 0usize;
    for i in 0..iters {
        let word = if i % 2 == 0 {
            let mut w = seeds[rng.range(seeds.len())];
            for _ in 0..(1 + rng.range(4)) {
                w ^= 1u32 << rng.range(32);
            }
            w
        } else {
            rng.next_u32()
        };
        let insn = decode(word);
        if !matches!(insn, Insn::Undefined) {
            defined += 1;
        }
    }
    assert!(defined > 0);
    assert!(std::mem::size_of::<Insn>() <= 16);
}

#[test]
fn fuzz_virtio_mmio_rings() {
    let mut rng = Rng::from_env(2);
    let iters = 200 * fuzz_scale();
    let ram = Arc::new(Ram::new(RAM_BASE, 1 << 20).unwrap());

    let disk_path = temp_file("virtio-fuzz.raw");
    {
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&disk_path)
            .unwrap();
        f.set_len(64 * 1024).unwrap();
    }
    let disk = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&disk_path)
        .unwrap();
    let blk = VirtioBlock::new(disk, false).unwrap();
    let rng_dev = VirtioRng::default();
    let net_backend = UserNet::new([0x52, 0x54, 0, 0x12, 0x34, 0x56], &[]).unwrap();
    let net = VirtioNet::new(
        [0x52, 0x54, 0, 0x12, 0x34, 0x56],
        NetBackend::User(Box::new(net_backend)),
    );
    let mut devs = [
        VirtioDev::Block(blk),
        VirtioDev::Rng(rng_dev),
        VirtioDev::Net(net),
    ];

    let mmio_offsets: [u64; 18] = [
        0x00, 0x04, 0x08, 0x0c, 0x10, 0x14, 0x20, 0x24, 0x30, 0x34, 0x38, 0x44, 0x50, 0x60, 0x64,
        0x70, 0x80, 0x100,
    ];

    for _ in 0..iters {
        // Fill guest RAM ring region with chaotic descriptors (cycles, OOB, huge lengths, wrapping).
        let desc_base = RAM_BASE + 0x1000;
        let avail_base = RAM_BASE + 0x2000;
        let used_base = RAM_BASE + 0x3000;
        for d in 0..16u64 {
            let addr = match rng.range(5) {
                0 => RAM_BASE + (rng.next_u64() & 0xfff00),
                1 => u64::MAX - (rng.next_u64() & 0xff),
                2 => 0,
                3 => RAM_BASE + (1 << 20) - 8,
                _ => rng.next_u64(),
            };
            let len = match rng.range(4) {
                0 => 0,
                1 => 16,
                2 => 512,
                _ => rng.next_u32(),
            };
            let flags = (rng.next_u32() & 7) as u16;
            let next = (rng.next_u32() & 31) as u16; // can form cycles or OOB next!
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&addr.to_le_bytes());
            raw[8..12].copy_from_slice(&len.to_le_bytes());
            raw[12..14].copy_from_slice(&flags.to_le_bytes());
            raw[14..16].copy_from_slice(&next.to_le_bytes());
            ram.write_bytes(desc_base + d * 16, &raw).unwrap();
        }
        let avail_idx = (rng.next_u32() & 31) as u16;
        ram.write_bytes(avail_base + 2, &avail_idx.to_le_bytes())
            .unwrap();
        for i in 0..16u64 {
            let head = (rng.next_u32() & 31) as u16;
            ram.write_bytes(avail_base + 4 + i * 2, &head.to_le_bytes())
                .unwrap();
        }

        // Program queue addresses, negotiate VERSION_1 + optional ring features
        // (INDIRECT_DESC | EVENT_IDX), and fire random MMIO writes + notify.
        for dev in &mut devs {
            dev.write(0x70, 0, &ram); // reset
            dev.write(0x70, 1 | 2, &ram); // ACK | DRIVER
            dev.write(0x24, 0, &ram);
            let mut low_feat = 0u64;
            if rng.range(2) == 0 {
                low_feat |= 1u64 << 28; // FEATURE_RING_INDIRECT_DESC
            }
            if rng.range(2) == 0 {
                low_feat |= 1u64 << 29; // FEATURE_RING_EVENT_IDX
            }
            dev.write(0x20, low_feat, &ram);
            dev.write(0x24, 1, &ram);
            dev.write(0x20, 1, &ram); // FEATURE_VERSION_1
            dev.write(0x70, 0x0f, &ram); // ACK | DRIVER | FEATURES_OK | DRIVER_OK
            dev.write(0x30, rng.range(3) as u64, &ram); // queue_sel (0, 1, or invalid 2)
            dev.write(0x38, 16, &ram); // queue_num
            dev.write(0x80, desc_base & 0xffff_ffff, &ram);
            dev.write(0x84, desc_base >> 32, &ram);
            dev.write(0x90, avail_base & 0xffff_ffff, &ram);
            dev.write(0x94, avail_base >> 32, &ram);
            dev.write(0xa0, used_base & 0xffff_ffff, &ram);
            dev.write(0xa4, used_base >> 32, &ram);
            dev.write(0x44, 1, &ram); // queue_ready
            dev.write(0x50, rng.range(3) as u64, &ram); // queue_notify
            for _ in 0..8 {
                let off = mmio_offsets[rng.range(mmio_offsets.len())];
                let _ = dev.read(off, 4);
                dev.write(off, rng.next_u32() as u64, &ram);
            }
            let _ = dev.interrupt();
        }
    }
    let _ = std::fs::remove_file(&disk_path);
}

#[test]
fn fuzz_qcow2_parser_and_io() {
    let mut rng = Rng::from_env(3);
    let iters = 250 * fuzz_scale();
    let path = temp_file("qcow2-fuzz.img");

    // Minimal valid QCOW2 v3 header seed (512-byte clusters, 64 KiB virtual disk,
    // L1 at offset 512, refcount table at offset 1024, refcount block at offset 1536).
    let mut seed = vec![0u8; 4096];
    seed[0..4].copy_from_slice(b"QFI\xfb");
    seed[4..8].copy_from_slice(&3u32.to_be_bytes()); // version 3
    seed[20..24].copy_from_slice(&9u32.to_be_bytes()); // cluster_bits = 9 (512B)
    seed[24..32].copy_from_slice(&(64 * 1024u64).to_be_bytes()); // virtual size
    seed[36..40].copy_from_slice(&2u32.to_be_bytes()); // l1_size = 2
    seed[40..48].copy_from_slice(&512u64.to_be_bytes()); // l1_table_offset = cluster 1
    seed[48..56].copy_from_slice(&1024u64.to_be_bytes()); // refcount_table_offset = cluster 2
    seed[56..60].copy_from_slice(&1u32.to_be_bytes()); // refcount_table_clusters = 1
    seed[96..100].copy_from_slice(&4u32.to_be_bytes()); // refcount_order = 4 (16-bit)
    seed[100..104].copy_from_slice(&104u32.to_be_bytes()); // header_length = 104
    // Point refcount_table[0] -> cluster 3 (offset 1536) with clusters 0..=3 refcount = 1.
    seed[1024..1032].copy_from_slice(&1536u64.to_be_bytes());
    for c in 0..4usize {
        seed[1536 + c * 2..1536 + c * 2 + 2].copy_from_slice(&1u16.to_be_bytes());
    }

    let ram = Ram::new(RAM_BASE, 64 * 1024).unwrap();
    for _ in 0..iters {
        let mut img = seed.clone();
        rng.mutate_bytes(&mut img);
        // Occasionally keep magic intact so mutations penetrate deeper into L1/L2/refcounts.
        if img.len() >= 4 && rng.range(3) != 0 {
            img[0..4].copy_from_slice(b"QFI\xfb");
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&img).unwrap();
        }
        if let Ok(mut disk) = Qcow2Disk::open(&path, false) {
            let off = (rng.next_u64() & 0x3ffff) & !511;
            let _ = disk.read_segments(&ram, &[(RAM_BASE, 512, off)]);
            let _ = disk.write_segments(&ram, &[(RAM_BASE, 512, off)]);
            let _ = disk.flush();
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn fuzz_usernet_frames() {
    let mut rng = Rng::from_env(4);
    let iters = 4_000 * fuzz_scale();
    let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let mut net = UserNet::new(mac, &[]).unwrap();

    // Seed templates: ARP request, ICMP echo, DHCP discover, TCP SYN.
    let mut arp = vec![0u8; 42];
    arp[0..6].copy_from_slice(&[0xff; 6]);
    arp[6..12].copy_from_slice(&mac);
    arp[12..14].copy_from_slice(&0x0806u16.to_be_bytes());
    arp[14..16].copy_from_slice(&1u16.to_be_bytes());
    arp[16..18].copy_from_slice(&0x0800u16.to_be_bytes());
    arp[18] = 6;
    arp[19] = 4;
    arp[20..22].copy_from_slice(&1u16.to_be_bytes());
    arp[22..28].copy_from_slice(&mac);
    arp[28..32].copy_from_slice(&[10, 0, 2, 15]);
    arp[38..42].copy_from_slice(&[10, 0, 2, 2]);

    let mut icmp = vec![0u8; 54];
    icmp[0..6].copy_from_slice(&[0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    icmp[6..12].copy_from_slice(&mac);
    icmp[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    icmp[14] = 0x45;
    icmp[16..18].copy_from_slice(&40u16.to_be_bytes());
    icmp[23] = 1; // ICMP
    icmp[26..30].copy_from_slice(&[10, 0, 2, 15]);
    icmp[30..34].copy_from_slice(&[10, 0, 2, 2]);
    icmp[34] = 8; // Echo Request

    let mut udp = vec![0u8; 70];
    udp[0..14].copy_from_slice(&icmp[0..14]);
    udp[14] = 0x45;
    udp[16..18].copy_from_slice(&56u16.to_be_bytes());
    udp[23] = 17; // UDP
    udp[26..30].copy_from_slice(&[10, 0, 2, 15]);
    udp[30..34].copy_from_slice(&[10, 0, 2, 3]);
    udp[36..38].copy_from_slice(&53u16.to_be_bytes());
    udp[38..40].copy_from_slice(&36u16.to_be_bytes());

    let mut tcp = vec![0u8; 64];
    tcp[0..14].copy_from_slice(&icmp[0..14]);
    tcp[14] = 0x45;
    tcp[16..18].copy_from_slice(&50u16.to_be_bytes());
    tcp[23] = 6; // TCP
    tcp[26..30].copy_from_slice(&[10, 0, 2, 15]);
    tcp[30..34].copy_from_slice(&[10, 0, 2, 2]);
    tcp[46] = 0x50; // data offset = 5
    tcp[47] = 0x02; // SYN

    let seeds = [&arp, &icmp, &udp, &tcp];

    for i in 0..iters {
        let mut frame = if i % 4 == 0 {
            let len = rng.range(1600);
            (0..len).map(|_| rng.next_u64() as u8).collect()
        } else {
            let mut f = seeds[rng.range(seeds.len())].clone();
            rng.mutate_bytes(&mut f);
            f
        };
        net.send_frame(&frame);
        frame.clear();
        if i % 32 == 0 {
            let mut rx = [0u8; 2048];
            while net.recv_frame(&mut rx).is_some() {}
        }
    }
}

#[test]
fn fuzz_platform_mmio() {
    let mut rng = Rng::from_env(5);
    let iters = 10_000 * fuzz_scale();
    let ram = Arc::new(Ram::new(RAM_BASE, 1 << 20).unwrap());
    let devices = Devices {
        flash: Some(Pflash::blank()),
        ..Devices::default()
    };
    let board = Board::with_devices(ram, Version::V2, 4, devices);
    let mut gics = [Version::V2, Version::V3].map(|version| Gic::new(version, 4));
    let mut uart = Pl011::default();
    let mut rtc = Pl031::default();

    for _ in 0..iters {
        let vcpu = rng.range(4);
        let size = 1usize << rng.range(4); // 1, 2, 4, 8
        let val = rng.next_u64();

        // Direct device MMIO fuzzing
        let g_off = (rng.next_u64() & 0x1_1fff) & !3;
        let redistributor = 0xa_0000 + (rng.next_u64() & 0x7_fffc);
        let interface = key(3, 0, 12, 8 + rng.range(5) as u32, rng.range(8) as u32);
        for gic in &mut gics {
            for offset in [g_off, redistributor] {
                let _ = gic.read(vcpu, offset, size);
                gic.write(vcpu, offset, size, val);
            }
            let _ = gic.read_interface(vcpu, interface);
            let _ = gic.write_interface(vcpu, interface, val);
        }

        let u_off = (rng.next_u64() & 0xfff) & !3;
        let _ = uart.read(u_off);
        uart.write(u_off, val);

        let r_off = (rng.next_u64() & 0xfff) & !3;
        let _ = rtc.read(r_off, 1_000_000);
        rtc.write(r_off, val, 1_000_000);

        // Flash commands mean something only in sequence, so mostly send those.
        let commands = [
            0x10, 0x20, 0x40, 0x50, 0x60, 0x70, 0x90, 0x98, 0xd0, 0xe8, 0xff,
        ];
        let command = match rng.range(4) {
            0 => val,
            1 => rng.range(8) as u64,
            _ => commands[rng.range(commands.len())] * 0x1_0001,
        };
        let f_addr = FLASH_BASE + rng.next_u64() % (FLASH_SIZE + 8) - 4;
        let _ = board.read(vcpu, f_addr, size.min(4));
        let _ = board.write(vcpu, f_addr, size.min(4), command);

        // Full board MMIO bus fuzzing across all device regions & unmapped gaps
        let base = match rng.range(6) {
            0 => 0x0800_0000, // GICD
            1 => 0x0801_0000, // GICC
            2 => 0x0900_0000, // PL011
            3 => 0x0901_0000, // PL031
            4 => 0x0a00_0000, // VirtIO-MMIO slots
            _ => rng.next_u64() & 0x3fff_ffff,
        };
        let addr = base + (rng.next_u64() & 0x3fff);
        let _ = board.read(vcpu, addr, size);
        let _ = board.write(vcpu, addr, size, val);
    }
}

#[test]
fn fuzz_pci_configuration_bars_and_messages() {
    use crate::dev::pci::{self, PciBus, tests::FakeHost};

    let mut rng = Rng::from_env(8);
    let ram = Ram::new(RAM_BASE, 1 << 20).unwrap();
    let host = FakeHost::default();
    let disk_path = temp_file("pci-fuzz-disk.img");
    for _ in 0..40 * fuzz_scale() {
        std::fs::write(&disk_path, vec![0u8; 4096]).unwrap();
        let disk = VirtioBlock::new(File::open(&disk_path).unwrap(), true).unwrap();
        let bus = PciBus::new(vec![
            (1, VirtioDev::Block(disk)),
            (9, VirtioDev::Rng(Default::default())),
        ]);
        let mut bases = [pci::MEMORY_BASE; 2];
        for _ in 0..400 {
            // Mostly aim at decoded registers, sometimes anywhere.
            let slot = [1u64, 9, 2][rng.range(3)] << 15;
            let pa = match rng.range(5) {
                0 | 1 => pci::ECAM_BASE + slot + rng.range(0x80) as u64,
                2 | 3 => bases[rng.range(2)] + rng.range(0x5000) as u64,
                _ => pci::MEMORY_BASE + rng.next_u32() as u64 % 0x3000_0000,
            };
            let size = 1 << rng.range(3);
            if rng.range(2) == 0 {
                bus.read(pa, size, &host);
            } else {
                let value = match rng.range(3) {
                    0 => rng.next_u32() as u64,
                    1 => rng.range(16) as u64,
                    _ => RAM_BASE + (rng.range(1 << 20) as u64 & !15),
                };
                bus.write(pa, size, value, &ram, &host);
            }
            // Map the BARs often enough that memory accesses land in them.
            if rng.range(16) == 0 {
                let bar = rng.range(2);
                bases[bar] = pci::MEMORY_BASE + (rng.range(16) as u64) * 0x4000;
                let at = pci::ECAM_BASE + slot;
                bus.write(at + 0x10 + 4 * bar as u64, 4, bases[bar], &ram, &host);
                bus.write(at + 4, 2, 6, &ram, &host);
            }
        }
        host.messages.lock().unwrap().clear();
    }
    let _ = std::fs::remove_file(&disk_path);
}

#[test]
fn fuzz_loader_fdt_and_cli() {
    let mut rng = Rng::from_env(6);
    let iters = 500 * fuzz_scale();
    let ram = Ram::new(RAM_BASE, 4 << 20).unwrap();
    let img_path = temp_file("loader-fuzz.img");

    let mut machine = Topology {
        vcpus: 1,
        gic: Version::V2,
        virtio: 1,
        firmware: false,
    };

    // 1. Mutated Linux arm64 Image headers into loader::load
    let mut valid_hdr = vec![0u8; 128];
    valid_hdr[8..16].copy_from_slice(&0x80000u64.to_le_bytes());
    valid_hdr[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
    valid_hdr[56..60].copy_from_slice(b"ARM\x64");
    for _ in 0..iters {
        let mut blob = valid_hdr.clone();
        rng.mutate_bytes(&mut blob);
        if blob.len() >= 60 && rng.range(2) == 0 {
            blob[56..60].copy_from_slice(b"ARM\x64");
        }
        {
            let mut f = File::create(&img_path).unwrap();
            f.write_all(&blob).unwrap();
        }
        let _ = loader::load(&ram, &img_path, None, "console=ttyAMA0", &machine);
    }
    let _ = std::fs::remove_file(&img_path);

    // 2. FDT builder edge configurations
    let seed = [0x42u8; 40];
    for (gic, vcpus) in [
        (Version::V2, 1),
        (Version::V2, 8),
        (Version::V3, 1),
        (Version::V3, 64),
    ] {
        for virtio in [0, 1, 8, 32] {
            machine = Topology {
                vcpus,
                gic,
                virtio,
                firmware: virtio % 2 == 0,
            };
            let dtb = fdt::build(64 << 20, None, "console=ttyAMA0", &seed, &machine).unwrap();
            assert!(dtb.len() >= 40);
            assert_eq!(&dtb[0..4], &0xd00d_feed_u32.to_be_bytes());
        }
    }

    // 3. CLI parser fuzzing
    let flags = [
        "-kernel", "-initrd", "-append", "-m", "-smp", "-cpu", "-drive", "-netdev", "-device",
        "--help", "-bogus", "",
    ];
    let values = [
        "Image",
        "0",
        "999999999999",
        "cortex-a57",
        "neoverse-n1",
        "file=a,format=qcow2,readonly=on,if=none,id=d0",
        "file=a,format=bogus",
        "user,id=n0,hostfwd=tcp:127.0.0.1:0-:22",
        "user,id=n0,hostfwd=bad",
        "tap,id=n1,ifname=tap0",
        "tap,id=n1,fd=notanint",
        "virtio-blk-device,drive=d0",
        "virtio-net-device,netdev=n0,mac=52:54:00:12:34:56",
        "virtio-net-device,netdev=n0,mac=zz:zz",
        "virtio-rng-device",
        "virtio-rng-pci,addr=3",
        "virtio-blk-pci,drive=d0,addr=1f",
        "unknown-device",
    ];
    for _ in 0..iters {
        let mut argv: Vec<OsString> = vec!["a64box".into()];
        let n = rng.range(8);
        for _ in 0..n {
            if rng.range(2) == 0 {
                argv.push(flags[rng.range(flags.len())].into());
            } else {
                argv.push(values[rng.range(values.len())].into());
            }
        }
        let _ = parse(argv);
    }
}
