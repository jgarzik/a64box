//! armemu: a full-system AArch64 emulator for x86-64 Linux.

mod board;
mod console;
mod cpu;
mod dev;
mod fdt;
#[allow(dead_code)]
mod io_uring;
mod loader;
mod ram;

use board::{Board, RAM_BASE};
use cpu::{Profile, Stop};
use std::error::Error;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("armemu requires x86-64 Linux");

const USAGE: &str = "armemu -kernel Image [-initrd FILE] [-append CMDLINE] [-m MiB] \
[-drive file=FILE,format=raw,if=virtio[,readonly=on]] [-machine virt] [-cpu cortex-a57|neoverse-n1] [-smp 1..=8] [-nographic]";
const MAX_MIB: u64 = 64 << 10;
const MAX_SMP: usize = 8;

#[derive(Debug, PartialEq, Eq)]
struct Config {
    kernel: PathBuf,
    initrd: Option<PathBuf>,
    cmdline: String,
    mib: u64,
    smp: usize,
    cpu: Profile,
    drive: Option<Drive>,
    /// Report unimplemented instructions to the guest as undefined.
    lenient: bool,
}

/// A raw disk image on the VirtIO block device.
#[derive(Debug, PartialEq, Eq)]
struct Drive {
    path: PathBuf,
    read_only: bool,
    /// `if=none`: attached by a `-device` naming this identifier.
    detached: Option<String>,
}

/// Parses a QEMU `-drive` option list.
fn parse_drive(text: &str) -> Result<Drive, String> {
    let mut path = None;
    let (mut read_only, mut detached, mut id) = (false, false, String::new());
    for item in text.split(',') {
        match item.split_once('=') {
            Some(("file", value)) if !value.is_empty() => path = Some(PathBuf::from(value)),
            Some(("format", "raw")) | Some(("if", "virtio")) | Some(("media", "disk")) => (),
            Some(("readonly", "off")) => read_only = false,
            Some(("readonly", "on")) | Some(("media", "cdrom")) => read_only = true,
            Some(("if", "none")) => detached = true,
            Some(("id", value)) => id = value.to_owned(),
            _ => return Err(format!("unsupported drive option {item:?}")),
        }
    }
    let path = path.ok_or("a drive needs file=FILE")?;
    Ok(Drive {
        path,
        read_only,
        detached: detached.then_some(id),
    })
}

/// Parses the command line. `Ok(None)` means help was requested.
fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Config>, String> {
    let mut args = args.into_iter();
    let mut kernel = None;
    let mut initrd = None;
    let mut mib = 2048;
    let mut smp = 1;
    let mut cpu = Profile::CortexA57;
    let mut cmdline = "console=ttyAMA0".to_owned();
    let mut lenient = false;
    let (mut drive, mut device) = (None, None);
    let usage = || USAGE.to_owned();
    while let Some(option) = args.next() {
        let mut value = || args.next().ok_or_else(usage);
        match option.to_str() {
            Some("-kernel") => kernel = Some(PathBuf::from(value()?)),
            Some("-initrd") => initrd = Some(PathBuf::from(value()?)),
            Some("-append") => cmdline = value()?.into_string().map_err(|_| usage())?,
            Some("-m") => {
                mib = value()?
                    .to_str()
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(usage)?
            }
            Some("-drive") if drive.is_none() => {
                drive = Some(parse_drive(value()?.to_str().ok_or_else(usage)?)?)
            }
            Some("-device") if device.is_none() => {
                let text = value()?.into_string().map_err(|_| usage())?;
                let id = text.strip_prefix("virtio-blk-device,drive=");
                device = Some(id.ok_or(format!("unsupported device {text:?}"))?.to_owned());
            }
            Some("-machine") if value()? == "virt" => (),
            Some("-cpu") => {
                let model = value()?;
                cpu = match model.to_str() {
                    Some("cortex-a57") => Profile::CortexA57,
                    Some("neoverse-n1") => Profile::NeoverseN1,
                    _ => return Err(format!("unsupported argument {model:?}\n{USAGE}")),
                };
            }
            Some("-smp") => {
                smp = value()?
                    .to_str()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| (1..=MAX_SMP).contains(&n))
                    .ok_or_else(|| format!("expected -smp 1..={MAX_SMP}"))?
            }
            Some("-nographic") => (),
            Some("--lenient") => lenient = true,
            Some("--help") => return Ok(None),
            _ => return Err(format!("unsupported argument {option:?}\n{USAGE}")),
        }
    }
    if !(128..=MAX_MIB).contains(&mib) || cmdline.len() >= 2048 {
        return Err(format!(
            "expected 128–{MAX_MIB} MiB and a command line under 2048 bytes"
        ));
    }
    // A detached drive and the device that names it come as a pair.
    if drive
        .as_ref()
        .and_then(|drive: &Drive| drive.detached.clone())
        != device
    {
        return Err(
            "expected -device virtio-blk-device,drive=ID for a drive with if=none,id=ID".into(),
        );
    }
    Ok(Some(Config {
        kernel: kernel.ok_or_else(usage)?,
        initrd,
        cmdline,
        mib,
        smp,
        cpu,
        drive,
        lenient,
    }))
}

fn open_drive(drive: &Drive) -> Result<dev::virtio::VirtioBlock, Box<dyn Error>> {
    let file = std::fs::File::options()
        .read(true)
        .write(!drive.read_only)
        .open(&drive.path)
        .map_err(|e| format!("{}: {e}", drive.path.display()))?;
    Ok(dev::virtio::VirtioBlock::new(file, drive.read_only)?)
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    if !cpu::host_supported() {
        return Err("this host lacks FMA, which armemu requires".into());
    }
    let ram = Arc::new(ram::Ram::new(RAM_BASE, (config.mib << 20) as usize)?);
    let disk = config.drive.as_ref().map(open_drive).transpose()?;
    let (entry, tree) = loader::load(
        &ram,
        &config.kernel,
        config.initrd.as_deref(),
        &config.cmdline,
        disk.is_some(),
        config.smp,
    )?;
    let board = Arc::new(Board::new(Arc::clone(&ram), config.smp, disk));
    let wake = Arc::clone(&board);
    board.attach_console(console::start(move || wake.notify_console()));
    let trace = std::env::var_os("ARMEMU_TRACE").is_some_and(|value| value == "1");
    let stats = if let Some(path) = std::env::var_os("ARMEMU_STATS") {
        let log = std::fs::File::create(&path)
            .map_err(|error| format!("{}: {error}", std::path::Path::new(&path).display()))?;
        Some(cpu::Stats::new(Box::new(log)))
    } else {
        None
    };
    let (stop, instructions) = cpu::run_machine(
        &board,
        entry,
        tree,
        config.cpu,
        config.lenient,
        trace,
        stats,
    );
    board.poll();
    match stop {
        Stop::PowerOff | Stop::Reset | Stop::CpuOff => Ok(()),
        Stop::Unimplemented { word, pc } => Err(format!(
            "unimplemented instruction {word:08x} at {pc:x} after {instructions} instructions",
        )
        .into()),
    }
}

fn main() -> ExitCode {
    let result = match parse(std::env::args_os().skip(1)) {
        Ok(Some(config)) => run(config),
        Ok(None) => {
            println!("{USAGE}");
            Ok(())
        }
        Err(message) => Err(message.into()),
    };
    match result {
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

    fn args(list: &[&str]) -> Result<Option<Config>, String> {
        parse(list.iter().map(OsString::from))
    }

    #[test]
    fn accepts_qemu_style_options() {
        let config = args(&[
            "-machine",
            "virt",
            "-cpu",
            "neoverse-n1",
            "-smp",
            "4",
            "-nographic",
            "-m",
            "512",
            "-kernel",
            "Image",
            "-initrd",
            "rd",
            "-append",
            "quiet",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(
            config,
            Config {
                kernel: "Image".into(),
                initrd: Some("rd".into()),
                cmdline: "quiet".into(),
                mib: 512,
                smp: 4,
                cpu: Profile::NeoverseN1,
                drive: None,
                lenient: false,
            }
        );
        let minimal = args(&["-kernel", "Image"]).unwrap().unwrap();
        assert_eq!(
            (minimal.initrd, minimal.mib, minimal.smp, minimal.cpu),
            (None, 2048, 1, Profile::CortexA57)
        );
        assert_eq!(args(&["--help"]), Ok(None));
    }

    #[test]
    fn drives() {
        let drive =
            |text| args(&["-kernel", "Image", "-drive", text]).map(|c| c.unwrap().drive.unwrap());
        assert_eq!(
            drive("file=disk.img,format=raw,if=virtio"),
            Ok(Drive {
                path: "disk.img".into(),
                read_only: false,
                detached: None
            })
        );
        assert!(drive("file=a.iso,media=cdrom").unwrap().read_only);
        assert!(drive("file=a.img,readonly=on").unwrap().read_only);
        assert!(drive("format=raw").is_err());
        assert!(drive("file=a.qcow2,format=qcow2").is_err());
        assert!(drive("file=a.img,if=ide").is_err());
        assert!(drive("file=a.img,cache=none").is_err());
        // A detached drive needs its device, and the names must agree.
        assert!(drive("file=a.img,if=none,id=d0").is_err());
        let pair = |id| {
            args(&[
                "-kernel",
                "Image",
                "-drive",
                "file=a.img,if=none,id=d0",
                "-device",
                id,
            ])
        };
        assert!(pair("virtio-blk-device,drive=d0").is_ok());
        assert!(pair("virtio-blk-device,drive=d1").is_err());
        assert!(pair("virtio-net-device").is_err());
        assert!(args(&["-kernel", "Image", "-device", "virtio-blk-device,drive=d0"]).is_err());
        let twice = ["-kernel", "Image", "-drive", "file=a", "-drive", "file=b"];
        assert!(args(&twice).is_err());
    }

    #[test]
    fn rejects_what_it_cannot_honour() {
        assert!(args(&[]).is_err());
        assert!(args(&["-kernel"]).is_err());
        assert!(args(&["-kernel", "Image", "-smp", "0"]).is_err());
        assert!(args(&["-kernel", "Image", "-smp", "9"]).is_err());
        assert!(args(&["-kernel", "Image", "-machine", "raspi3b"]).is_err());
        assert!(args(&["-kernel", "Image", "-m", "64"]).is_err());
        assert!(args(&["-kernel", "Image", "-m", "lots"]).is_err());
        assert!(args(&["-kernel", "Image", "-cpu", "max"]).is_err());
        assert!(args(&["-kernel", "Image", "-append", &"x".repeat(2048)]).is_err());
    }
}
