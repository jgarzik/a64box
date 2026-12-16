//! armemu: a full-system AArch64 emulator for x86-64 Linux.

mod board;
mod console;
mod cpu;
mod dev;
mod fdt;
#[cfg(test)]
mod fuzz_tests;
mod host;
mod io_uring;
mod loader;
mod ram;

use board::{Board, MAX_VIRTIO, RAM_BASE, Topology};
use cpu::{Profile, Stop};
use dev::{
    VirtioDev, gic,
    net_tap::TapBackend,
    net_user::{HostFwd, UserNet},
    virtio::VirtioBlock,
    virtio_net::{NetBackend, VirtioNet},
    virtio_rng::VirtioRng,
};
use std::error::Error;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, Weak};

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("armemu requires x86-64 Linux");

const VERSION: &str = concat!("armemu ", env!("CARGO_PKG_VERSION"));
const USAGE: &str = "armemu -kernel Image [-initrd FILE] [-append CMDLINE] [-m MiB|N[M|G]] \
[-drive file=FILE,format=raw|qcow2,if=virtio|none[,id=ID][,readonly=on]] \
[-netdev user,id=ID[,hostfwd=tcp|udp::H-:G] | tap,id=ID,ifname=NAME|fd=N] \
[-device virtio-blk-device,drive=ID | virtio-net-device,netdev=ID[,mac=..] | virtio-rng-device] \
[-M|-machine virt[,gic-version=2|3|max][,accel=tcg|kvm]] [-accel tcg[,thread=multi]|kvm] [-enable-kvm] \
[-cpu cortex-a57|neoverse-n1] [-smp 1..=64] [-nographic] [-nodefaults] [-display none] \
[-serial stdio|mon:stdio] [-monitor none] [-no-reboot] [--version] [--help]";
const MAX_MIB: u64 = 64 << 10;
const MAX_SMP: usize = 64;

#[derive(Debug, PartialEq, Eq)]
enum NetdevSpec {
    User { id: String, forwards: Vec<HostFwd> },
    TapIf { id: String, ifname: String },
    TapFd { id: String, fd: i32 },
}

impl NetdevSpec {
    fn id(&self) -> &str {
        match self {
            Self::User { id, .. } | Self::TapIf { id, .. } | Self::TapFd { id, .. } => id,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct NetDeviceSpec {
    netdev: String,
    mac: [u8; 6],
}

#[derive(Debug, PartialEq, Eq)]
struct Config {
    kvm: bool,
    no_reboot: bool,
    kernel: PathBuf,
    initrd: Option<PathBuf>,
    cmdline: String,
    mib: u64,
    smp: usize,
    gic: gic::Version,
    cpu: Profile,
    drives: Vec<Drive>,
    netdevs: Vec<NetdevSpec>,
    net_devices: Vec<NetDeviceSpec>,
    rng_count: usize,
}

/// Parses a QEMU `-m` memory size (`2048`, `2048M`, `2G`, `size=4G`) into MiB.
fn parse_mem_mib(text: &str) -> Result<u64, String> {
    let raw = text.strip_prefix("size=").unwrap_or(text);
    if raw.is_empty() {
        return Err(format!("invalid memory size {text:?}"));
    }
    let (digits, shift) = if let Some(n) = raw
        .strip_suffix("GiB")
        .or_else(|| raw.strip_suffix("GB"))
        .or_else(|| raw.strip_suffix('G'))
        .or_else(|| raw.strip_suffix('g'))
    {
        (n, 10u32)
    } else if let Some(n) = raw
        .strip_suffix("MiB")
        .or_else(|| raw.strip_suffix("MB"))
        .or_else(|| raw.strip_suffix('M'))
        .or_else(|| raw.strip_suffix('m'))
    {
        (n, 0u32)
    } else {
        (raw, 0u32)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid memory size {text:?}"));
    }
    let val: u64 = digits
        .parse()
        .map_err(|_| format!("invalid memory size {text:?}"))?;
    val.checked_mul(1u64 << shift)
        .ok_or_else(|| format!("memory size overflows: {text:?}"))
}

/// Parses a QEMU `-accel` option (`tcg`, `tcg,thread=multi`, `kvm`).
fn parse_accel(text: &str) -> Result<bool, String> {
    let mut parts = text.split(',');
    let kind = parts.next().unwrap_or("");
    match kind {
        "tcg" => {
            for item in parts {
                match item {
                    "thread=multi" | "thread=single" => (),
                    _ => return Err(format!("unsupported -accel option {item:?}")),
                }
            }
            Ok(false)
        }
        "kvm" => {
            if let Some(extra) = parts.next() {
                return Err(format!("unsupported -accel option {extra:?}"));
            }
            Ok(true)
        }
        _ => Err("expected -accel tcg or kvm".into()),
    }
}

/// What a `-machine` option selects. Unnamed properties keep their defaults.
#[derive(Debug, Default, PartialEq, Eq)]
struct MachineSpec {
    kvm: Option<bool>,
    gic: Option<gic::Version>,
}

/// Parses a QEMU `-machine` / `-M` option (`virt`, `virt-8.2`, `virt,gic-version=3,accel=...`).
fn parse_machine(text: &str) -> Result<MachineSpec, String> {
    let mut parts = text.split(',');
    let kind = parts.next().unwrap_or("");
    let is_virt = kind == "virt"
        || kind
            .strip_prefix("virt-")
            .is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit() || b == b'.'));
    if !is_virt {
        return Err(format!("unsupported machine {text:?}"));
    }
    let mut spec = MachineSpec::default();
    for item in parts {
        match item.split_once('=') {
            Some(("gic-version", "2")) => spec.gic = Some(gic::Version::V2),
            Some(("gic-version", "3" | "max")) => spec.gic = Some(gic::Version::V3),
            Some(("accel", a)) => {
                let enable = parse_accel(a)?;
                if spec.kvm.replace(enable).is_some() {
                    return Err("duplicate accelerator selection".into());
                }
            }
            _ => return Err(format!("unsupported machine option {item:?}")),
        }
    }
    Ok(spec)
}

/// QEMU's default: GICv2 while it can serve every vCPU, otherwise GICv3.
fn choose_gic(requested: Option<gic::Version>, smp: usize) -> Result<gic::Version, String> {
    let version = requested.unwrap_or(if smp <= gic::Version::V2.max_cpus() {
        gic::Version::V2
    } else {
        gic::Version::V3
    });
    if smp > version.max_cpus() {
        let limit = version.max_cpus();
        return Err(format!("gic-version=2 supports at most {limit} vCPUs"));
    }
    Ok(version)
}

/// Parses a QEMU `-smp` option (`4`, `cpus=4`, `4,cores=4,threads=1,sockets=1`).
fn parse_smp(text: &str) -> Result<usize, String> {
    let mut cpus = None;
    let mut cores = None;
    let mut threads = None;
    let mut sockets = None;
    for (idx, item) in text.split(',').enumerate() {
        if let Some((k, v)) = item.split_once('=') {
            let n = v
                .parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("invalid -smp value {item:?}"))?;
            match k {
                "cpus" => cpus = Some(n),
                "cores" => cores = Some(n),
                "threads" => threads = Some(n),
                "sockets" => sockets = Some(n),
                _ => return Err(format!("unsupported -smp option {item:?}")),
            }
        } else if idx == 0 {
            let n = item
                .parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("expected -smp 1..={MAX_SMP}"))?;
            cpus = Some(n);
        } else {
            return Err(format!("unsupported -smp option {item:?}"));
        }
    }
    let topology = match (sockets, cores, threads) {
        (None, None, None) => None,
        (s, c, t) => Some(
            s.unwrap_or(1)
                .checked_mul(c.unwrap_or(1))
                .and_then(|v| v.checked_mul(t.unwrap_or(1)))
                .ok_or_else(|| format!("invalid -smp topology {text:?}"))?,
        ),
    };
    let count = match (cpus, topology) {
        (Some(n), Some(t)) if n != t => {
            return Err(format!("-smp cpus={n} disagrees with topology {t}"));
        }
        (Some(n), _) | (None, Some(n)) => n,
        (None, None) => return Err(format!("expected -smp 1..={MAX_SMP}")),
    };
    if !(1..=MAX_SMP).contains(&count) {
        return Err(format!("expected -smp 1..={MAX_SMP}"));
    }
    Ok(count)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DriveFormat {
    Raw,
    Qcow2,
}

/// A disk image attached to a VirtIO block device.
#[derive(Debug, PartialEq, Eq)]
struct Drive {
    path: PathBuf,
    format: DriveFormat,
    read_only: bool,
    /// `if=none`: attached by a `-device` naming this identifier.
    detached: Option<String>,
}

/// Parses a QEMU `-drive` option list.
fn parse_drive(text: &str) -> Result<Drive, String> {
    let mut path = None;
    let mut format = DriveFormat::Raw;
    let (mut read_only, mut detached, mut id) = (false, false, String::new());
    for item in text.split(',') {
        match item.split_once('=') {
            Some(("file", value)) if !value.is_empty() => path = Some(PathBuf::from(value)),
            Some(("format", "raw")) => format = DriveFormat::Raw,
            Some(("format", "qcow2")) => format = DriveFormat::Qcow2,
            Some(("if", "virtio")) => detached = false,
            Some(("media", "disk")) => (),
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
        format,
        read_only,
        detached: detached.then_some(id),
    })
}

fn parse_mac(text: &str) -> Result<[u8; 6], String> {
    let parts: Vec<&str> = text.split(':').collect();
    if parts.len() != 6 {
        return Err(format!("invalid MAC address {text:?}"));
    }
    let mut mac = [0u8; 6];
    for (slot, part) in mac.iter_mut().zip(parts) {
        if part.len() != 2 || !part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid MAC address {text:?}"));
        }
        *slot =
            u8::from_str_radix(part, 16).map_err(|_| format!("invalid MAC address {text:?}"))?;
    }
    if mac == [0; 6] || mac[0] & 1 != 0 {
        return Err(format!(
            "MAC address must be unicast and non-zero: {text:?}"
        ));
    }
    Ok(mac)
}

fn parse_netdev(text: &str) -> Result<NetdevSpec, String> {
    let mut items = text.split(',');
    let kind = items.next().ok_or("empty -netdev")?;
    let mut id = String::new();
    match kind {
        "user" => {
            let mut forwards = Vec::new();
            for item in items {
                match item.split_once('=') {
                    Some(("id", v)) if !v.is_empty() => id = v.to_owned(),
                    Some(("hostfwd", v)) => forwards.push(HostFwd::parse(v)?),
                    _ => return Err(format!("unsupported netdev option {item:?}")),
                }
            }
            if id.is_empty() {
                return Err("-netdev user requires id=ID".into());
            }
            Ok(NetdevSpec::User { id, forwards })
        }
        "tap" => {
            let mut ifname = None;
            let mut fd = None;
            for item in items {
                match item.split_once('=') {
                    Some(("id", v)) if !v.is_empty() => id = v.to_owned(),
                    Some(("ifname", v)) if !v.is_empty() => ifname = Some(v.to_owned()),
                    Some(("fd", v)) => {
                        let parsed = v
                            .parse::<i32>()
                            .ok()
                            .filter(|&n| n > 2)
                            .ok_or_else(|| format!("invalid tap fd {v:?}"))?;
                        fd = Some(parsed);
                    }
                    Some(("script", "no")) | Some(("downscript", "no")) => (),
                    _ => return Err(format!("unsupported netdev option {item:?}")),
                }
            }
            if id.is_empty() {
                return Err("-netdev tap requires id=ID".into());
            }
            match (ifname, fd) {
                (Some(ifname), None) => Ok(NetdevSpec::TapIf { id, ifname }),
                (None, Some(fd)) => Ok(NetdevSpec::TapFd { id, fd }),
                _ => Err("-netdev tap requires exactly one of ifname=NAME or fd=N".into()),
            }
        }
        _ => Err(format!("unsupported netdev type {kind:?}")),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Run(Box<Config>),
    Help,
    Version,
}

/// Parses the command line.
fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Action, String> {
    let mut args = args.into_iter();
    let mut kernel = None;
    let mut kvm = None;
    let mut gic = None;
    let mut no_reboot = false;
    let mut initrd = None;
    let mut mib = 2048;
    let mut smp = 1;
    let mut cpu = Profile::CortexA57;
    let mut cmdline = "console=ttyAMA0".to_owned();
    let mut drives: Vec<Drive> = Vec::new();
    let mut blk_devices: Vec<String> = Vec::new();
    let mut netdevs: Vec<NetdevSpec> = Vec::new();
    let mut net_devices: Vec<NetDeviceSpec> = Vec::new();
    let mut rng_count = 0usize;
    let mut show_help = false;
    let mut show_version = false;
    let usage = || USAGE.to_owned();
    while let Some(option) = args.next() {
        let mut value = || args.next().ok_or_else(usage);
        match option.to_str() {
            Some("-accel" | "-enable-kvm") => {
                let enable = if option == "-enable-kvm" {
                    true
                } else {
                    parse_accel(value()?.to_str().ok_or_else(usage)?)?
                };
                if kvm.replace(enable).is_some() {
                    return Err("duplicate accelerator selection".into());
                }
            }
            Some("-kernel") => kernel = Some(PathBuf::from(value()?)),
            Some("-initrd") => initrd = Some(PathBuf::from(value()?)),
            Some("-append") => cmdline = value()?.into_string().map_err(|_| usage())?,
            Some("-m") => {
                mib = parse_mem_mib(value()?.to_str().ok_or_else(usage)?)?;
            }
            Some("-drive") => {
                drives.push(parse_drive(value()?.to_str().ok_or_else(usage)?)?);
            }
            Some("-netdev") => {
                netdevs.push(parse_netdev(value()?.to_str().ok_or_else(usage)?)?);
            }
            Some("-device") => {
                let text = value()?.into_string().map_err(|_| usage())?;
                if let Some(rest) = text.strip_prefix("virtio-blk-device,") {
                    let mut drive_id = None;
                    for item in rest.split(',') {
                        match item.split_once('=') {
                            Some(("drive", id)) if !id.is_empty() => drive_id = Some(id.to_owned()),
                            Some(("id", id)) if !id.is_empty() => (),
                            _ => return Err(format!("unsupported device option {item:?}")),
                        }
                    }
                    let id = drive_id.ok_or_else(|| format!("unsupported device {text:?}"))?;
                    blk_devices.push(id);
                } else if let Some(rest) = text.strip_prefix("virtio-net-device,") {
                    let mut netdev_id = None;
                    let idx = net_devices.len() as u8;
                    let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56u8.wrapping_add(idx)];
                    for item in rest.split(',') {
                        match item.split_once('=') {
                            Some(("netdev", id)) if !id.is_empty() => {
                                netdev_id = Some(id.to_owned())
                            }
                            Some(("mac", m)) => mac = parse_mac(m)?,
                            Some(("id", id)) if !id.is_empty() => (),
                            _ => return Err(format!("unsupported device option {item:?}")),
                        }
                    }
                    let netdev = netdev_id.ok_or_else(|| format!("unsupported device {text:?}"))?;
                    net_devices.push(NetDeviceSpec { netdev, mac });
                } else if text == "virtio-rng-device" || text.starts_with("virtio-rng-device,") {
                    if let Some(rest) = text.strip_prefix("virtio-rng-device,") {
                        for item in rest.split(',') {
                            match item.split_once('=') {
                                Some(("id", id)) if !id.is_empty() => (),
                                _ => return Err(format!("unsupported device option {item:?}")),
                            }
                        }
                    }
                    rng_count += 1;
                } else {
                    return Err(format!("unsupported device {text:?}"));
                }
            }
            Some("-machine" | "-M") => {
                let spec = parse_machine(value()?.to_str().ok_or_else(usage)?)?;
                gic = spec.gic.or(gic);
                if let Some(enable) = spec.kvm
                    && kvm.replace(enable).is_some()
                {
                    return Err("duplicate accelerator selection".into());
                }
            }
            Some("-cpu") => {
                let model = value()?;
                cpu = match model.to_str() {
                    Some("cortex-a57") => Profile::CortexA57,
                    Some("neoverse-n1") => Profile::NeoverseN1,
                    _ => return Err(format!("unsupported argument {model:?}\n{USAGE}")),
                };
            }
            Some("-smp") => {
                smp = parse_smp(value()?.to_str().ok_or_else(usage)?)?;
            }
            Some("-nographic" | "-nodefaults") => (),
            Some("-display") => {
                let val = value()?;
                if val != "none" {
                    return Err(format!(
                        "unsupported -display {val:?} (only 'none' is supported)"
                    ));
                }
            }
            Some("-serial") => {
                let val = value()?;
                if val != "stdio" && val != "mon:stdio" {
                    return Err(format!(
                        "unsupported -serial {val:?} (only 'stdio' and 'mon:stdio' are supported)"
                    ));
                }
            }
            Some("-monitor") => {
                let val = value()?;
                if val != "none" {
                    return Err(format!(
                        "unsupported -monitor {val:?} (only 'none' is supported)"
                    ));
                }
            }
            Some("-no-reboot") => no_reboot = true,
            Some("--help") => show_help = true,
            Some("--version" | "-version") => show_version = true,
            _ => return Err(format!("unsupported argument {option:?}\n{USAGE}")),
        }
    }
    if show_help {
        return Ok(Action::Help);
    }
    if show_version {
        return Ok(Action::Version);
    }
    if !(128..=MAX_MIB).contains(&mib) || cmdline.len() >= 2048 {
        return Err(format!(
            "expected 128–{MAX_MIB} MiB and a command line under 2048 bytes"
        ));
    }
    // Every `if=none` drive must match a unique `-device virtio-blk-device,drive=ID`.
    let mut detached_ids: Vec<&str> = Vec::new();
    for drive in &drives {
        if let Some(id) = &drive.detached {
            if id.is_empty() || detached_ids.contains(&id.as_str()) {
                return Err(format!("invalid or duplicate drive id {id:?}"));
            }
            detached_ids.push(id.as_str());
        }
    }
    let mut matched = vec![false; detached_ids.len()];
    for dev_id in &blk_devices {
        let Some(pos) = detached_ids.iter().position(|&id| id == dev_id.as_str()) else {
            return Err(format!(
                "expected -drive if=none,id={dev_id} for -device virtio-blk-device,drive={dev_id}"
            ));
        };
        if matched[pos] {
            return Err(format!("duplicate -device for drive {dev_id:?}"));
        }
        matched[pos] = true;
    }
    if matched.iter().any(|&m| !m) {
        return Err(
            "expected -device virtio-blk-device,drive=ID for a drive with if=none,id=ID".into(),
        );
    }
    // Every `-netdev` must match a unique `-device virtio-net-device,netdev=ID`.
    let mut netdev_ids: Vec<&str> = Vec::new();
    for nd in &netdevs {
        let id = nd.id();
        if netdev_ids.contains(&id) {
            return Err(format!("duplicate netdev id {id:?}"));
        }
        netdev_ids.push(id);
    }
    let mut net_matched = vec![false; netdev_ids.len()];
    for dev in &net_devices {
        let Some(pos) = netdev_ids.iter().position(|&id| id == dev.netdev.as_str()) else {
            return Err(format!(
                "expected -netdev ...,id={} for -device virtio-net-device,netdev={}",
                dev.netdev, dev.netdev
            ));
        };
        if net_matched[pos] {
            return Err(format!("duplicate -device for netdev {:?}", dev.netdev));
        }
        net_matched[pos] = true;
    }
    if net_matched.iter().any(|&m| !m) {
        return Err("expected -device virtio-net-device,netdev=ID for every -netdev".into());
    }
    if drives.len() + net_devices.len() + rng_count > MAX_VIRTIO {
        return Err(format!("at most {MAX_VIRTIO} VirtIO devices are supported"));
    }
    Ok(Action::Run(Box::new(Config {
        kvm: kvm.unwrap_or(false),
        no_reboot,
        kernel: kernel.ok_or_else(usage)?,
        initrd,
        cmdline,
        mib,
        smp,
        gic: choose_gic(gic, smp)?,
        cpu,
        drives,
        netdevs,
        net_devices,
        rng_count,
    })))
}

fn open_net(spec: &NetdevSpec, mac: [u8; 6]) -> Result<VirtioNet, Box<dyn Error>> {
    let backend = match spec {
        NetdevSpec::User { forwards, .. } => {
            NetBackend::User(Box::new(UserNet::new(mac, forwards)?))
        }
        NetdevSpec::TapIf { ifname, .. } => NetBackend::Tap(TapBackend::open_ifname(ifname)?),
        NetdevSpec::TapFd { fd, .. } => NetBackend::Tap(TapBackend::from_existing_fd(*fd)?),
    };
    Ok(VirtioNet::new(mac, backend))
}

fn open_drive(drive: &Drive) -> Result<VirtioBlock, Box<dyn Error>> {
    match drive.format {
        DriveFormat::Raw => {
            let file = std::fs::File::options()
                .read(true)
                .write(!drive.read_only)
                .open(&drive.path)
                .map_err(|e| format!("{}: {e}", drive.path.display()))?;
            Ok(VirtioBlock::new(file, drive.read_only)?)
        }
        DriveFormat::Qcow2 => {
            let disk = dev::qcow2::Qcow2Disk::open(&drive.path, drive.read_only)
                .map_err(|e| format!("{}: {e}", drive.path.display()))?;
            Ok(VirtioBlock::from_backend(Box::new(disk), drive.read_only))
        }
    }
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    cpu::jit::init_debug_from_env()?;
    if config.kvm && cpu::jit::debug_flags().jit_mode == cpu::jit::JitMode::Off {
        return Err("-accel kvm requires the JIT".into());
    }
    let stats_file = if let Some(path) = std::env::var_os("ARMEMU_STATS") {
        let log = std::fs::File::create(&path)
            .map_err(|error| format!("{}: {error}", std::path::Path::new(&path).display()))?;
        Some(log)
    } else {
        None
    };

    // Start the host stdin reader once so it survives PSCI `SYSTEM_RESET` reboots.
    let wake_board: Arc<Mutex<Weak<Board>>> = Arc::new(Mutex::new(Weak::new()));
    let wake_cb = Arc::clone(&wake_board);
    let initial_console = console::start(move || {
        if let Some(board) = wake_cb.lock().unwrap().upgrade() {
            board.notify_console();
        }
    });
    let quit_flag = Arc::clone(&initial_console.quit);
    let mut console_input = Some(initial_console.input);

    loop {
        let ram = Arc::new(ram::Ram::new(RAM_BASE, (config.mib << 20) as usize)?);
        let accelerators = if config.kvm {
            cpu::kvm::create(ram.clone(), config.smp)
                .map_err(|e| format!("KVM initialization (/dev/kvm): {e}"))?
        } else {
            Vec::new()
        };
        let mut devices =
            Vec::with_capacity(config.drives.len() + config.net_devices.len() + config.rng_count);
        for drive in &config.drives {
            devices.push(VirtioDev::Block(open_drive(drive)?));
        }
        for net_dev in &config.net_devices {
            let spec = config
                .netdevs
                .iter()
                .find(|n| n.id() == net_dev.netdev)
                .expect("validated netdev id");
            devices.push(VirtioDev::Net(open_net(spec, net_dev.mac)?));
        }
        for _ in 0..config.rng_count {
            devices.push(VirtioDev::Rng(VirtioRng::default()));
        }
        let (entry, tree) = loader::load(
            &ram,
            &config.kernel,
            config.initrd.as_deref(),
            &config.cmdline,
            &Topology {
                vcpus: config.smp,
                gic: config.gic,
                virtio: devices.len(),
            },
        )?;
        let board = Arc::new(Board::with_devices(
            Arc::clone(&ram),
            config.gic,
            config.smp,
            devices,
        ));
        board.start_io_workers();
        *wake_board.lock().unwrap() = Arc::downgrade(&board);
        board.attach_console(console_input.take(), Arc::clone(&quit_flag));
        let stats = stats_file
            .as_ref()
            .map(|f| f.try_clone().map(|c| cpu::Stats::new(Box::new(c))))
            .transpose()?;
        let (stop, instructions) =
            cpu::run_machine(&board, entry, tree, config.cpu, stats, accelerators);
        board.poll();
        console_input = board.detach_console_input();
        *wake_board.lock().unwrap() = Weak::new();
        // Drop `board` (joining I/O workers, flushing QCOW2, closing hostfwd sockets)
        // before deciding whether to reboot.
        drop(board);
        match stop {
            Stop::Accelerator(e) => return Err(format!("KVM execution failed: {e}").into()),
            Stop::PowerOff | Stop::CpuOff => return Ok(()),
            Stop::Reset => {
                if config.no_reboot || quit_flag.load(Ordering::Relaxed) {
                    return Ok(());
                }
            }
            Stop::Unimplemented { word, pc } => {
                return Err(format!(
                    "unimplemented instruction {word:08x} at {pc:x} after {instructions} instructions",
                )
                .into());
            }
        }
    }
}

fn main() -> ExitCode {
    let result = match parse(std::env::args_os().skip(1)) {
        Ok(Action::Run(config)) => run(*config),
        Ok(Action::Help) => {
            println!("{USAGE}");
            Ok(())
        }
        Ok(Action::Version) => {
            println!("{VERSION}");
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

    fn args(list: &[&str]) -> Result<Action, String> {
        parse(list.iter().map(OsString::from))
    }

    fn run_config(list: &[&str]) -> Config {
        match args(list).unwrap() {
            Action::Run(cfg) => *cfg,
            other => panic!("expected Action::Run, got {other:?}"),
        }
    }

    #[test]
    fn accepts_qemu_style_options() {
        let config = run_config(&[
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
        ]);
        assert_eq!(
            config,
            Config {
                kvm: false,
                no_reboot: false,
                kernel: "Image".into(),
                initrd: Some("rd".into()),
                cmdline: "quiet".into(),
                mib: 512,
                smp: 4,
                gic: gic::Version::V2,
                cpu: Profile::NeoverseN1,
                drives: Vec::new(),
                netdevs: Vec::new(),
                net_devices: Vec::new(),
                rng_count: 0,
            }
        );
        let minimal = run_config(&["-kernel", "Image"]);
        assert_eq!(
            (
                minimal.initrd,
                minimal.mib,
                minimal.smp,
                minimal.cpu,
                minimal.no_reboot
            ),
            (None, 2048, 1, Profile::CortexA57, false)
        );
        let qemu_dropin = run_config(&[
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
            "4G",
            "-smp",
            "cpus=4,cores=4,threads=1,sockets=1",
            "-no-reboot",
            "-kernel",
            "Image",
        ]);
        assert_eq!(qemu_dropin.mib, 4096);
        assert_eq!(qemu_dropin.smp, 4);
        assert!(!qemu_dropin.kvm);
        assert!(qemu_dropin.no_reboot);
        assert!(run_config(&["-M", "virt,gic-version=2,accel=kvm", "-kernel", "Image"]).kvm);
        let gic = |smp| run_config(&["-kernel", "Image", "-smp", smp]).gic;
        assert_eq!((gic("8"), gic("9")), (gic::Version::V2, gic::Version::V3));
        let v3 = run_config(&["-M", "virt,gic-version=3", "-kernel", "Image"]);
        assert_eq!((v3.gic, v3.smp), (gic::Version::V3, 1));
        assert_eq!(args(&["--help"]), Ok(Action::Help));
        assert_eq!(args(&["--version"]), Ok(Action::Version));
        assert_eq!(args(&["-version"]), Ok(Action::Version));
    }

    #[test]
    fn parse_mem_and_topology_pure_unit() {
        assert_eq!(parse_mem_mib("128"), Ok(128));
        assert_eq!(parse_mem_mib("512M"), Ok(512));
        assert_eq!(parse_mem_mib("512m"), Ok(512));
        assert_eq!(parse_mem_mib("512MiB"), Ok(512));
        assert_eq!(parse_mem_mib("2G"), Ok(2048));
        assert_eq!(parse_mem_mib("2g"), Ok(2048));
        assert_eq!(parse_mem_mib("2GiB"), Ok(2048));
        assert_eq!(parse_mem_mib("size=4G"), Ok(4096));
        assert!(parse_mem_mib("").is_err());
        assert!(parse_mem_mib("G").is_err());
        assert!(parse_mem_mib("-512").is_err());
        assert!(parse_mem_mib("1024K").is_err());
        assert!(parse_mem_mib("18446744073709551615G").is_err());

        let machine = |text| parse_machine(text).unwrap();
        assert_eq!(machine("virt"), MachineSpec::default());
        assert_eq!(
            machine("virt-8.2,gic-version=2").gic,
            Some(gic::Version::V2)
        );
        assert_eq!(machine("virt,gic-version=max").gic, Some(gic::Version::V3));
        assert_eq!(machine("virt,accel=tcg").kvm, Some(false));
        assert_eq!(machine("virt,accel=kvm").kvm, Some(true));
        assert!(parse_machine("virt,gic-version=4").is_err());
        assert!(parse_machine("virt-").is_err());
        assert!(parse_machine("virt-abc").is_err());
        assert!(parse_machine("virt,virtualization=on").is_err());
        assert!(parse_machine("virt,accel=tcg,accel=kvm").is_err());

        assert_eq!(parse_smp("1"), Ok(1));
        assert_eq!(parse_smp("8"), Ok(8));
        assert_eq!(parse_smp("cpus=4"), Ok(4));
        assert_eq!(parse_smp("cores=4,threads=1,sockets=1"), Ok(4));
        assert_eq!(parse_smp("4,cores=2,sockets=2"), Ok(4));
        assert!(parse_smp("0").is_err());
        assert_eq!(parse_smp("64"), Ok(64));
        assert!(parse_smp("65").is_err());
        assert!(parse_smp("4,cores=2,sockets=1").is_err());
        assert!(parse_smp("cpus=0").is_err());
        assert!(parse_smp("4,maxcpus=8").is_err());

        assert_eq!(parse_accel("tcg"), Ok(false));
        assert_eq!(parse_accel("tcg,thread=multi"), Ok(false));
        assert_eq!(parse_accel("tcg,thread=single"), Ok(false));
        assert_eq!(parse_accel("kvm"), Ok(true));
        assert!(parse_accel("tcg,tb-size=64").is_err());
        assert!(parse_accel("kvm,kernel-irqchip=off").is_err());
        assert!(parse_accel("hvf").is_err());
    }

    #[test]
    fn accelerator_options() {
        assert!(!run_config(&["-kernel", "Image"]).kvm);
        assert!(!run_config(&["-kernel", "Image", "-accel", "tcg"]).kvm);
        assert!(!run_config(&["-kernel", "Image", "-accel", "tcg,thread=multi"]).kvm);
        assert!(run_config(&["-kernel", "Image", "-accel", "kvm"]).kvm);
        assert!(run_config(&["-kernel", "Image", "-enable-kvm"]).kvm);
        assert!(args(&["-kernel", "Image", "-accel", "hvf"]).is_err());
        assert!(args(&["-kernel", "Image", "-enable-kvm", "-accel", "tcg"]).is_err());
        assert!(args(&["-kernel", "Image", "-M", "virt,accel=kvm", "-accel", "tcg"]).is_err());
    }

    #[test]
    fn drives() {
        let drive = |text| {
            args(&["-kernel", "Image", "-drive", text]).map(|a| match a {
                Action::Run(c) => c.drives.into_iter().next().unwrap(),
                other => panic!("expected Action::Run, got {other:?}"),
            })
        };
        assert_eq!(
            drive("file=disk.img,format=raw,if=virtio"),
            Ok(Drive {
                path: "disk.img".into(),
                format: DriveFormat::Raw,
                read_only: false,
                detached: None
            })
        );
        assert_eq!(
            drive("file=cloud.qcow2,format=qcow2"),
            Ok(Drive {
                path: "cloud.qcow2".into(),
                format: DriveFormat::Qcow2,
                read_only: false,
                detached: None
            })
        );
        assert!(drive("file=a.iso,media=cdrom").unwrap().read_only);
        assert!(drive("file=a.img,readonly=on").unwrap().read_only);
        assert!(drive("format=raw").is_err());
        assert!(drive("file=a.vmdk,format=vmdk").is_err());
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
        // Multiple drives and virtio-rng-device are supported up to MAX_VIRTIO.
        let multi = run_config(&[
            "-kernel",
            "Image",
            "-drive",
            "file=root.img,format=raw,if=virtio",
            "-drive",
            "file=seed.iso,media=cdrom,if=none,id=cidata",
            "-device",
            "virtio-blk-device,drive=cidata",
            "-device",
            "virtio-rng-device,id=rng0",
        ]);
        assert_eq!(multi.drives.len(), 2);
        assert_eq!(multi.rng_count, 1);

        // User-mode networking with hostfwd and TAP networking CLI parsing.
        let net = run_config(&[
            "-kernel",
            "Image",
            "-netdev",
            "user,id=n0,hostfwd=tcp::2222-:22",
            "-device",
            "virtio-net-device,netdev=n0,mac=52:54:00:01:02:03",
            "-netdev",
            "tap,id=n1,ifname=tap0,script=no,downscript=no",
            "-device",
            "virtio-net-device,netdev=n1",
        ]);
        assert_eq!(net.netdevs.len(), 2);
        assert_eq!(net.net_devices.len(), 2);
        assert_eq!(net.net_devices[0].mac, [0x52, 0x54, 0x00, 0x01, 0x02, 0x03]);
        assert!(args(&["-kernel", "Image", "-netdev", "user,id=n0"]).is_err());
        assert!(args(&["-kernel", "Image", "-device", "virtio-net-device,netdev=n0"]).is_err());
    }

    #[test]
    fn rejects_what_it_cannot_honour() {
        assert!(args(&[]).is_err());
        assert!(args(&["-kernel"]).is_err());
        assert!(args(&["-kernel", "Image", "-smp", "0"]).is_err());
        assert!(args(&["-kernel", "Image", "-smp", "65"]).is_err());
        let v2 = "virt,gic-version=2";
        assert!(args(&["-kernel", "Image", "-M", v2, "-smp", "9"]).is_err());
        assert!(args(&["-kernel", "Image", "-machine", "raspi3b"]).is_err());
        assert!(args(&["-kernel", "Image", "-M", "virt,gic-version=4"]).is_err());
        assert!(args(&["-kernel", "Image", "-display", "gtk"]).is_err());
        assert!(args(&["-kernel", "Image", "-serial", "file:out.log"]).is_err());
        assert!(args(&["-kernel", "Image", "-monitor", "stdio"]).is_err());
        assert!(args(&["-kernel", "Image", "-m", "64"]).is_err());
        assert!(args(&["-kernel", "Image", "-m", "lots"]).is_err());
        assert!(args(&["-kernel", "Image", "-cpu", "max"]).is_err());
        assert!(args(&["-kernel", "Image", "-append", &"x".repeat(2048)]).is_err());
        assert!(args(&["--version", "--bogus"]).is_err());
        assert!(args(&["-version", "--bogus"]).is_err());
        assert!(args(&["--help", "--bogus"]).is_err());
        // Strict MAC, TAP fd, and drive option validation.
        assert!(parse_mac("+1:02:03:04:05:06").is_err());
        assert!(parse_mac("1:02:03:04:05:06").is_err());
        assert!(parse_mac("01:00:00:00:00:00").is_err());
        assert!(parse_mac("00:00:00:00:00:00").is_err());
        assert!(args(&["-kernel", "Image", "-netdev", "tap,id=n0,fd=0"]).is_err());
        assert!(args(&["-kernel", "Image", "-netdev", "tap,id=n0,fd=-1"]).is_err());
        let d = parse_drive("file=a.img,if=none,id=d0,if=virtio").unwrap();
        assert_eq!(d.detached, None);
    }
}
