//! Direct Linux boot: places the kernel, initramfs and device tree in RAM.

use crate::board::RAM_BASE;
use crate::io_uring::IoRing;
use crate::ram::Ram;
use std::error::Error;
use std::fs::File;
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
            return Err("expected an uncompressed arm64 Linux Image");
        }
        let field = |i| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        let (kernel, size, flags) = (field(8), field(16), field(24));
        if kernel & 3 != 0 || size == 0 || !matches!(flags & 7, 0 | 2) {
            return Err("expected a little-endian 4 KiB arm64 Image with image_size");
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

/// Loads the boot files and returns the entry point and tree address.
pub fn load(
    ram: &Ram,
    kernel: &Path,
    initrd: Option<&Path>,
    cmdline: &str,
    virtio_count: usize,
    vcpus: usize,
) -> Result<(u64, u64), Box<dyn Error>> {
    let (kernel, kernel_len) = open(kernel)?;
    let initrd = initrd.map(open).transpose()?;
    let initrd_len = initrd.as_ref().map_or(0, |(_, len)| *len);
    let mut ring = IoRing::new(8);
    let mut header = [0; 64];
    ring.read_exact_at(kernel.as_raw_fd(), 0, &mut header)?;
    let layout = Layout::new(&header, kernel_len, initrd_len, ram.len())?;

    let start = RAM_BASE + layout.initrd;
    let mut seed = [0; SEED];
    fill_random(&mut seed)?;
    let range = initrd.is_some().then_some(start..start + initrd_len);
    let tree = crate::fdt::build(ram.len(), range, cmdline, &seed, virtio_count, vcpus)?;
    if tree.len() as u64 > ALIGN {
        return Err("device tree exceeds 2 MiB".into());
    }

    let missing = "boot files exceed guest RAM";
    let kernel_pa = RAM_BASE + layout.kernel;
    ram.write_bytes(kernel_pa, &header).ok_or(missing)?;
    ram.read_from_fd_with_ring(
        &mut ring,
        kernel_pa + 64,
        kernel.as_raw_fd(),
        64,
        (kernel_len - 64) as usize,
    )
    .ok_or(missing)??;
    if let Some((file, len)) = &initrd {
        ram.read_from_fd_with_ring(&mut ring, start, file.as_raw_fd(), 0, *len as usize)
            .ok_or(missing)??;
    }
    let tree_address = RAM_BASE + layout.tree;
    ram.write_bytes(tree_address, &tree).ok_or(missing)?;
    Ok((kernel_pa, tree_address))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // The initramfs is optional.
        assert!(Layout::new(&header(0, 64, 0), 64, 0, 4 * ALIGN).is_ok());
    }

    #[test]
    fn rejects_wrong_format_and_wrapping_ranges() {
        for image in [
            [0; 64],
            header(0, 64, 1),
            header(0, 64, 4),
            header(0, 64, 6),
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

    #[test]
    fn loads_files_and_tree_into_ram() {
        let dir = std::env::temp_dir().join(format!("armemu-loader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (kernel, initrd) = (dir.join("Image"), dir.join("initrd"));
        let mut image = header(0x80000, 4096, 2).to_vec();
        image.resize(4096, 0xaa);
        std::fs::write(&kernel, &image).unwrap();
        std::fs::write(&initrd, b"ramdisk").unwrap();
        let ram = Ram::new(RAM_BASE, 8 << 20).unwrap();
        let (entry, tree) = load(&ram, &kernel, Some(&initrd), "console=ttyAMA0", 1, 2).unwrap();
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
        assert!(load(&ram, &dir.join("missing"), None, "", 0, 1).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
