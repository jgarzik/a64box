//! Direct Linux boot: places the kernel, initramfs and device tree in RAM.

use crate::board::{RAM_BASE, ROM_SIZE, Topology};
use crate::cli::Boot;
use crate::cpu::crc32;
use crate::io_uring::IoRing;
use crate::ram::Ram;
use miniz_oxide::inflate::{TINFLStatus, decompress_to_vec_with_limit};
use std::error::Error;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek};
use std::os::fd::AsRawFd;
use std::path::Path;

const ALIGN: u64 = 2 << 20;
/// Bytes of host entropy per boot: `rng-seed`, then `kaslr-seed`.
const SEED: usize = 40;

/// Offsets from the base of RAM.
#[derive(Debug, PartialEq, Eq)]
pub struct Layout {
    pub kernel: u64,
    pub initrd: u64,
    pub tree: u64,
}

impl Layout {
    /// Validates an arm64 Image header and lays out the boot files.
    pub fn new(
        image: &[u8; 64],
        kernel_len: u64,
        initrd_len: u64,
        ram: u64,
    ) -> Result<Self, &'static str> {
        if kernel_len < 64 || &image[56..60] != b"ARM\x64" {
            return Err("expected an arm64 Linux Image, raw, gzip or EFI zboot");
        }
        let field = |i| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        let (kernel, size, flags) = (field(8), field(16), field(24));
        if kernel & 3 != 0 || size == 0 || flags & 1 != 0 {
            return Err("expected a little-endian arm64 Image with image_size");
        }
        let overflow = "boot files exceed guest RAM";
        let initrd = kernel
            .checked_add(size.max(kernel_len))
            .and_then(|end| end.checked_next_multiple_of(ALIGN))
            .ok_or(overflow)?;
        let tree = ram.checked_sub(ALIGN).ok_or(overflow)? & !(ALIGN - 1);
        if initrd.checked_add(initrd_len).ok_or(overflow)? > tree {
            return Err(overflow);
        }
        Ok(Self {
            kernel,
            initrd,
            tree,
        })
    }
}

fn open(path: &Path) -> Result<(File, u64), Box<dyn Error>> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = file.metadata()?.len();
    Ok((file, size))
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().unwrap()))
}

/// Offset of the deflate stream in a gzip member (RFC 1952).
fn gzip_body(data: &[u8]) -> Option<usize> {
    const DEFLATE: u8 = 8;
    const FIXED_HEADER: usize = 10;
    let flags = *data.get(3)?;
    let (header_crc, extra, name, comment) = (2, 4, 8, 16);
    if data[2] != DEFLATE || flags & 0xe0 != 0 {
        return None;
    }

    let mut at = FIXED_HEADER;
    if flags & extra != 0 {
        let len = data.get(at..at + 2)?;
        at += 2 + u16::from_le_bytes(len.try_into().unwrap()) as usize;
    }
    for field in [name, comment] {
        if flags & field != 0 {
            at += data.get(at..)?.iter().position(|&byte| byte == 0)? + 1;
        }
    }
    if flags & header_crc != 0 {
        at += 2;
    }
    Some(at)
}

/// Unpacks one gzip member of at most `limit` bytes and checks its trailer.
fn gunzip(data: &[u8], limit: usize) -> Result<Vec<u8>, &'static str> {
    const TRAILER: usize = 8;
    let corrupt = "corrupt gzip kernel";
    let end = data.len().checked_sub(TRAILER).ok_or(corrupt)?;
    let start = gzip_body(data).ok_or(corrupt)?;
    let body = data.get(start..end).ok_or(corrupt)?;

    let image = decompress_to_vec_with_limit(body, limit).map_err(|e| match e.status {
        TINFLStatus::HasMoreOutput => "the unpacked kernel exceeds guest RAM",
        _ => corrupt,
    })?;
    let stored = (u32_at(data, end), u32_at(data, end + 4));
    if stored != (Some(crc32(&image)), Some(image.len() as u32)) {
        return Err(corrupt);
    }
    Ok(image)
}

/// The compressed payload of an EFI zboot image, or `None` for other files.
fn zboot_payload(data: &[u8]) -> Option<Result<&[u8], Box<dyn Error>>> {
    if !data.starts_with(b"MZ") || data.get(4..8)? != b"zimg" {
        return None;
    }
    let compression = data.get(24..56)?.split(|&byte| byte == 0).next()?;
    if compression != b"gzip" {
        let name = String::from_utf8_lossy(compression);
        return Some(Err(
            format!("unsupported EFI zboot compression {name:?}").into()
        ));
    }
    let start = u32_at(data, 8)? as usize;
    let len = u32_at(data, 12)? as usize;
    let payload = start.checked_add(len).and_then(|end| data.get(start..end));
    Some(payload.ok_or_else(|| "corrupt EFI zboot header".into()))
}

/// Unpacks a gzip or EFI zboot kernel. Returns `None` for a raw `Image`.
fn unpack(file: &mut File, limit: usize) -> Result<Option<Vec<u8>>, Box<dyn Error>> {
    const GZIP: [u8; 2] = [0x1f, 0x8b];
    let mut magic = [0; 8];
    let compressed = match file.read_exact(&mut magic) {
        Ok(()) => magic.starts_with(&GZIP) || &magic[4..] == b"zimg",
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => false,
        Err(e) => return Err(e.into()),
    };
    file.rewind()?;
    if !compressed {
        return Ok(None);
    }

    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    let member = zboot_payload(&data).transpose()?.unwrap_or(&data);
    if !member.starts_with(&GZIP) {
        return Err("corrupt EFI zboot payload".into());
    }
    Ok(Some(gunzip(member, limit)?))
}

/// Fills `buf` with host entropy via Linux `getrandom(2)`.
pub fn fill_random(buf: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        // SAFETY: `buf[done..]` is valid writable memory of `buf.len() - done` bytes.
        let n = unsafe {
            libc::getrandom(
                buf[done..].as_mut_ptr().cast::<libc::c_void>(),
                buf.len() - done,
                0,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        done += n as usize;
    }
    Ok(())
}

fn device_tree(
    ram: u64,
    topology: &Topology,
    initrd: Option<std::ops::Range<u64>>,
    cmdline: &str,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut seed = [0; SEED];
    fill_random(&mut seed)?;
    let tree = crate::fdt::build(ram, initrd, cmdline, &seed, topology)?;
    if tree.len() as u64 > ALIGN {
        return Err("device tree exceeds 2 MiB".into());
    }
    Ok(tree)
}

/// Build the same tree as a boot without allocating guest RAM or opening
/// device backends. Only direct boot needs file sizes to place the initrd.
pub fn dump_dtb(
    path: &Path,
    ram: u64,
    topology: &Topology,
    boot: Option<&Boot>,
) -> Result<(), Box<dyn Error>> {
    let tree = match boot {
        Some(Boot::Kernel {
            kernel,
            initrd,
            cmdline,
        }) => prepare_kernel(kernel, initrd.as_deref(), cmdline, ram, topology)?.tree,
        _ => device_tree(ram, topology, None, "")?,
    };
    std::fs::write(path, tree).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

/// Puts firmware in ROM and the device tree at the start of RAM, where
/// firmware for QEMU's `virt` machine looks for it.
pub fn load_firmware(
    ram: &Ram,
    firmware: &Path,
    topology: &Topology,
) -> Result<(), Box<dyn Error>> {
    let name = firmware.display();
    let image = std::fs::read(firmware).map_err(|error| format!("{name}: {error}"))?;
    ram.load_rom(&image)
        .ok_or_else(|| format!("{name}: larger than a {} MiB flash bank", ROM_SIZE >> 20))?;

    let tree = device_tree(ram.len(), topology, None, "")?;
    ram.write_bytes(RAM_BASE, &tree)
        .ok_or("device tree exceeds guest RAM")?;
    Ok(())
}

struct KernelPlan {
    ring: IoRing,
    kernel: File,
    kernel_len: u64,
    header: [u8; 64],
    unpacked: Option<Vec<u8>>,
    initrd: Option<(File, u64)>,
    layout: Layout,
    tree: Vec<u8>,
}

fn prepare_kernel(
    kernel: &Path,
    initrd: Option<&Path>,
    cmdline: &str,
    ram: u64,
    topology: &Topology,
) -> Result<KernelPlan, Box<dyn Error>> {
    let (mut kernel, file_len) = open(kernel)?;
    let unpacked = unpack(&mut kernel, ram as usize)?;
    let kernel_len = unpacked
        .as_ref()
        .map_or(file_len, |image| image.len() as u64);
    let initrd = initrd.map(open).transpose()?;
    let initrd_len = initrd.as_ref().map_or(0, |(_, len)| *len);
    let mut ring = IoRing::new(8);
    let mut header = [0; 64];
    match &unpacked {
        Some(image) => {
            let start = image.first_chunk().ok_or("truncated arm64 Linux Image")?;
            header = *start;
        }
        None => ring.read_exact_at(kernel.as_raw_fd(), 0, &mut header)?,
    }
    let layout = Layout::new(&header, kernel_len, initrd_len, ram)?;

    let start = RAM_BASE + layout.initrd;
    let range = initrd.is_some().then_some(start..start + initrd_len);
    let tree = device_tree(ram, topology, range, cmdline)?;
    Ok(KernelPlan {
        ring,
        kernel,
        kernel_len,
        header,
        unpacked,
        initrd,
        layout,
        tree,
    })
}

/// Loads the boot files and returns the entry point and tree address.
pub fn load(
    ram: &Ram,
    kernel: &Path,
    initrd: Option<&Path>,
    cmdline: &str,
    topology: &Topology,
) -> Result<(u64, u64), Box<dyn Error>> {
    let mut plan = prepare_kernel(kernel, initrd, cmdline, ram.len(), topology)?;
    let start = RAM_BASE + plan.layout.initrd;
    let missing = "boot files exceed guest RAM";
    let kernel_pa = RAM_BASE + plan.layout.kernel;
    if let Some(image) = &plan.unpacked {
        ram.write_bytes(kernel_pa, image).ok_or(missing)?;
    } else {
        ram.write_bytes(kernel_pa, &plan.header).ok_or(missing)?;
        ram.read_from_fd_with_ring(
            &mut plan.ring,
            kernel_pa + 64,
            plan.kernel.as_raw_fd(),
            64,
            (plan.kernel_len - 64) as usize,
        )
        .ok_or(missing)??;
    }
    if let Some((file, len)) = &plan.initrd {
        ram.read_from_fd_with_ring(&mut plan.ring, start, file.as_raw_fd(), 0, *len as usize)
            .ok_or(missing)??;
    }
    let tree_address = RAM_BASE + plan.layout.tree;
    ram.write_bytes(tree_address, &plan.tree).ok_or(missing)?;
    Ok((kernel_pa, tree_address))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::gic::Version;

    const MACHINE: Topology = Topology {
        vcpus: 2,
        gic: Version::V2,
        virtio: 1,
        firmware: false,
    };

    fn header(offset: u64, size: u64, flags: u64) -> [u8; 64] {
        let mut bytes = [0; 64];
        bytes[8..16].copy_from_slice(&offset.to_le_bytes());
        bytes[16..24].copy_from_slice(&size.to_le_bytes());
        bytes[24..32].copy_from_slice(&flags.to_le_bytes());
        bytes[56..60].copy_from_slice(b"ARM\x64");
        bytes
    }

    #[test]
    fn reserves_loaded_bytes_and_uninitialized_data() {
        for (size, length) in [(ALIGN, 64), (64, ALIGN)] {
            let image = header(0x80000, size, 10);
            let layout = Layout::new(&image, length, ALIGN, 4 * ALIGN).unwrap();
            assert_eq!(
                layout,
                Layout {
                    kernel: 0x80000,
                    initrd: 2 * ALIGN,
                    tree: 3 * ALIGN
                }
            );
            assert!(Layout::new(&image, length, ALIGN + 1, 4 * ALIGN).is_err());
        }
        for flags in [0, 2, 4, 6] {
            assert!(Layout::new(&header(0, 64, flags), 64, 0, 4 * ALIGN).is_ok());
        }
    }

    #[test]
    fn rejects_wrong_format_and_wrapping_ranges() {
        for image in [
            [0; 64],
            header(0, 64, 1),
            header(0, 64, 7),
            header(1, 64, 0),
            header(0, 0, 0),
            header(4, u64::MAX, 0),
            header(0, u64::MAX, 0),
        ] {
            assert!(Layout::new(&image, 64, 1, 4 * ALIGN).is_err());
        }
        let image = header(0, 64, 0);
        assert!(Layout::new(&image, 64, u64::MAX, 4 * ALIGN).is_err());
        assert!(Layout::new(&image, 63, 0, 4 * ALIGN).is_err());
    }

    /// A gzip member with every optional header field and a stored block.
    fn gzip(payload: &[u8]) -> Vec<u8> {
        let len = payload.len() as u16;
        let mut out = vec![0x1f, 0x8b, 8, 0x1e, 0, 0, 0, 0, 0, 3];
        out.extend_from_slice(b"\x02\0xx");
        out.extend_from_slice(b"name\0comment\0");
        out.extend_from_slice(b"hc");
        out.push(1);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32(payload).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out
    }

    fn zboot(compression: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0; 64];
        out[..8].copy_from_slice(b"MZ\0\0zimg");
        out[8..12].copy_from_slice(&64u32.to_le_bytes());
        out[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        out[24..24 + compression.len()].copy_from_slice(compression);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn unpacks_gzip_and_rejects_damage() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let good = gzip(b"kernel");
        assert_eq!(gunzip(&good, 6).unwrap(), b"kernel");
        assert!(gunzip(&good, 5).unwrap_err().contains("exceeds guest RAM"));
        for len in 0..good.len() {
            assert!(gunzip(&good[..len], 64).is_err(), "truncated to {len}");
        }
        for at in [2, 3, good.len() - 12, good.len() - 8, good.len() - 4] {
            let mut bad = good.clone();
            bad[at] ^= 0x80;
            assert!(gunzip(&bad, 64).is_err(), "damaged byte {at}");
        }
    }

    #[test]
    fn finds_the_zboot_payload() {
        assert!(zboot_payload(b"\x1f\x8b").is_none());
        let image = zboot(b"gzip", b"payload");
        assert_eq!(zboot_payload(&image).unwrap().unwrap(), b"payload");
        let error = zboot_payload(&zboot(b"zstd", b"")).unwrap().unwrap_err();
        assert!(error.to_string().contains("zstd"));
        let short = &image[..image.len() - 1];
        assert!(zboot_payload(short).unwrap().is_err());
    }

    #[test]
    fn loads_compressed_kernels() {
        let dir = std::env::temp_dir().join(format!("a64box-gzip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut image = header(0x80000, 4096, 2).to_vec();
        image.resize(4096, 0xbb);
        let member = gzip(&image);
        let kernel = dir.join("vmlinuz");
        for file in [zboot(b"gzip", &member), member] {
            std::fs::write(&kernel, file).unwrap();
            let ram = Ram::new(RAM_BASE, 8 << 20).unwrap();
            let (entry, _) = load(&ram, &kernel, None, "", &MACHINE).unwrap();
            let mut loaded = vec![0; 4096];
            ram.read_bytes(entry, &mut loaded).unwrap();
            assert_eq!(loaded, image);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loads_files_and_tree_into_ram() {
        let dir = std::env::temp_dir().join(format!("a64box-loader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (kernel, initrd) = (dir.join("Image"), dir.join("initrd"));
        let mut image = header(0x80000, 4096, 2).to_vec();
        image.resize(4096, 0xaa);
        std::fs::write(&kernel, &image).unwrap();
        std::fs::write(&initrd, b"ramdisk").unwrap();
        let ram = Ram::new(RAM_BASE, 8 << 20).unwrap();
        let (entry, tree) =
            load(&ram, &kernel, Some(&initrd), "console=ttyAMA0", &MACHINE).unwrap();
        assert_eq!((entry, tree), (RAM_BASE + 0x80000, RAM_BASE + (6 << 20)));
        let mut byte = [0u8; 1];
        ram.read_bytes(entry + 4095, &mut byte).unwrap();
        assert_eq!(byte, [0xaa]);
        let mut rd = [0u8; 7];
        ram.read_bytes(RAM_BASE + ALIGN, &mut rd).unwrap();
        assert_eq!(&rd, b"ramdisk");
        // The flattened tree starts with its big-endian magic.
        let mut magic = [0u8; 4];
        ram.read_bytes(tree, &mut magic).unwrap();
        assert_eq!(magic, [0xd0, 0x0d, 0xfe, 0xed]);
        assert!(load(&ram, &dir.join("missing"), None, "", &MACHINE).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
