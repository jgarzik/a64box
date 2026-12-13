//! armemu: a full-system AArch64 emulator for x86-64 Linux.

mod board;
mod cpu;
mod dev;
mod fdt;
mod loader;
mod ram;

use board::{Board, RAM_BASE};
use cpu::{Cpu, Stop};
use std::error::Error;
use std::ffi::OsString;
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("armemu requires x86-64 Linux");

const USAGE: &str = "armemu -kernel Image [-initrd FILE] [-append CMDLINE] [-m MiB] \
[-machine virt] [-smp 1] [-nographic]";
const MAX_MIB: u64 = 64 << 10;

#[derive(Debug, PartialEq, Eq)]
struct Config {
    kernel: PathBuf,
    initrd: Option<PathBuf>,
    cmdline: String,
    mib: u64,
    /// Report unimplemented instructions to the guest as undefined.
    lenient: bool,
}

/// Parses the command line. `Ok(None)` means help was requested.
fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Config>, String> {
    let mut args = args.into_iter();
    let mut kernel = None;
    let mut initrd = None;
    let mut mib = 2048;
    let mut cmdline = "console=ttyAMA0".to_owned();
    let mut lenient = false;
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
            Some("-machine") if value()? == "virt" => (),
            Some("-smp") if value()? == "1" => (),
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
    Ok(Some(Config {
        kernel: kernel.ok_or_else(usage)?,
        initrd,
        cmdline,
        mib,
        lenient,
    }))
}

/// Forwards stdin to the board and wakes the CPU thread for each byte.
fn console() -> std::sync::mpsc::Receiver<u8> {
    let (tx, rx) = std::sync::mpsc::sync_channel(256);
    let cpu_thread = std::thread::current();
    std::thread::spawn(move || {
        for byte in std::io::stdin().lock().bytes().map_while(Result::ok) {
            if tx.send(byte).is_err() {
                break;
            }
            cpu_thread.unpark();
        }
    });
    rx
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    if !cpu::host_supported() {
        return Err("this host lacks FMA, which armemu requires".into());
    }
    let mut ram = ram::Ram::new(RAM_BASE, (config.mib << 20) as usize)?;
    let (entry, tree) = loader::load(
        &mut ram,
        &config.kernel,
        config.initrd.as_deref(),
        &config.cmdline,
    )?;
    let mut board = Board::new(ram, Some(console()))?;
    let mut cpu = Cpu::new(entry, tree);
    cpu.lenient = config.lenient;
    cpu.trace = std::env::var_os("ARMEMU_TRACE").is_some_and(|value| value == "1");
    let stop = cpu.run(&mut board);
    board.poll();
    match stop {
        Stop::PowerOff | Stop::Reset => Ok(()),
        Stop::Unimplemented { word, pc } => Err(format!(
            "unimplemented instruction {word:08x} at {pc:x} after {} instructions",
            cpu.instructions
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
            "-smp",
            "1",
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
                lenient: false,
            }
        );
        let minimal = args(&["-kernel", "Image"]).unwrap().unwrap();
        assert_eq!((minimal.initrd, minimal.mib), (None, 2048));
        assert_eq!(args(&["--help"]), Ok(None));
    }

    #[test]
    fn rejects_what_it_cannot_honour() {
        assert!(args(&[]).is_err());
        assert!(args(&["-kernel"]).is_err());
        assert!(args(&["-kernel", "Image", "-smp", "2"]).is_err());
        assert!(args(&["-kernel", "Image", "-machine", "raspi3b"]).is_err());
        assert!(args(&["-kernel", "Image", "-m", "64"]).is_err());
        assert!(args(&["-kernel", "Image", "-m", "lots"]).is_err());
        assert!(args(&["-kernel", "Image", "-cpu", "max"]).is_err());
        assert!(args(&["-kernel", "Image", "-append", &"x".repeat(2048)]).is_err());
    }
}
