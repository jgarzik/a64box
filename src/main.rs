mod tree;

use std::error::Error;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

const RAM_BASE: u64 = 0x4000_0000;
const ALIGN: u64 = 2 << 20;
const USAGE: &str = "armemu -kernel Image -initrd initrd [-append CMDLINE] [-m MiB] [-machine virt] [-smp 1] [-nographic]";

unsafe extern "C" {
    fn armemu_run(ram: *mut u8, len: usize, entry: u64, dtb: u64) -> i32;
}

struct Layout {
    kernel: u64,
    initrd: u64,
    tree: u64,
}

impl Layout {
    fn new(
        image: &[u8; 64],
        kernel_len: u64,
        initrd_len: u64,
        ram: u64,
    ) -> Result<Self, &'static str> {
        if kernel_len < 64 || &image[56..60] != b"ARM\x64" {
            return Err("expected an uncompressed arm64 Linux Image");
        }
        let field = |i| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        let kernel = field(8);
        let size = field(16);
        let flags = field(24);
        if kernel & 3 != 0 || size == 0 || !matches!(flags & 7, 0 | 2) {
            return Err("expected a little-endian 4 KiB arm64 Image with image_size");
        }
        let overflow = "boot files exceed guest RAM";
        let initrd = kernel
            .checked_add(size.max(kernel_len))
            .and_then(|end| end.checked_next_multiple_of(ALIGN))
            .ok_or(overflow)?;
        let tree = ram.checked_sub(ALIGN).ok_or(overflow)? & !(ALIGN - 1);
        if initrd_len == 0 || initrd.checked_add(initrd_len).ok_or(overflow)? > tree {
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

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut kernel = None;
    let mut initrd = None;
    let mut mib = 2048;
    let mut cmdline = "console=ttyAMA0".to_owned();
    while let Some(option) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match option.to_str() {
            Some("-kernel") => kernel = Some(value()?),
            Some("-initrd") => initrd = Some(value()?),
            Some("-append") => cmdline = value()?.into_string().map_err(|_| USAGE)?,
            Some("-m") => mib = value()?.to_str().ok_or(USAGE)?.parse::<u64>()?,
            Some("-machine") if value()? == "virt" => (),
            Some("-smp") if value()? == "1" => (),
            Some("-nographic") => (),
            Some("--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unsupported argument {option:?}\n{USAGE}").into()),
        }
    }
    if !(128..=3072).contains(&mib) || cmdline.len() >= 2048 {
        return Err("expected 128–3072 MiB and a command line under 2048 bytes".into());
    }
    let ram = mib << 20;
    let (mut kernel, kernel_len) = open(Path::new(&kernel.ok_or(USAGE)?))?;
    let (mut initrd, initrd_len) = open(Path::new(&initrd.ok_or(USAGE)?))?;
    let mut header = [0; 64];
    kernel.read_exact(&mut header)?;
    let layout = Layout::new(&header, kernel_len, initrd_len, ram)?;
    let start = RAM_BASE + layout.initrd;
    let mut seed = [0; 40];
    File::open("/dev/urandom")?.read_exact(&mut seed)?;
    let tree = tree::build(ram, start..start + initrd_len, &cmdline, &seed)?;
    if tree.len() as u64 > ALIGN {
        return Err("device tree exceeds 2 MiB".into());
    }

    // Populate the final guest mapping directly. The engine's software TLB
    // reserves the low 12 bits of each host page address for permissions.
    let mut memory = memmap2::MmapMut::map_anon(ram as usize)?;
    let image = &mut memory[layout.kernel as usize..][..kernel_len as usize];
    image[..64].copy_from_slice(&header);
    kernel.read_exact(&mut image[64..])?;
    initrd.read_exact(&mut memory[layout.initrd as usize..][..initrd_len as usize])?;
    memory[layout.tree as usize..][..tree.len()].copy_from_slice(&tree);
    drop((kernel, initrd));

    // SAFETY: the mapping is page aligned and exclusively borrowed for this
    // synchronous invocation. The process runs a single engine instance.
    let status = unsafe {
        armemu_run(
            memory.as_mut_ptr(),
            memory.len(),
            RAM_BASE + layout.kernel,
            RAM_BASE + layout.tree,
        )
    };
    match status {
        0 => Ok(()),
        2 => Err("guest requested reset".into()),
        _ => Err("cannot initialize x86-64 translator".into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("armemu: {error}");
            ExitCode::FAILURE
        }
    }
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
            assert_eq!(layout.kernel, 0x80000);
            assert_eq!(layout.initrd, 2 * ALIGN);
            assert_eq!(layout.tree, 3 * ALIGN);
            assert!(Layout::new(&image, length, ALIGN + 1, 4 * ALIGN).is_err());
        }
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
        assert!(Layout::new(&image, 64, 0, 4 * ALIGN).is_err());
    }
}
