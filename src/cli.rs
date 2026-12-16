//! The QEMU-compatible command line.

use crate::board::MAX_VIRTIO;
use crate::cpu::Profile;
use crate::dev::{gic, net_user::HostFwd};
use std::ffi::OsString;
use std::path::PathBuf;

pub const VERSION: &str = concat!("armemu ", env!("CARGO_PKG_VERSION"));
pub const USAGE: &str = "armemu -kernel Image [-initrd FILE] [-append CMDLINE] [-m MiB|N[M|G]] \
[-drive file=FILE,format=raw|qcow2,if=virtio|none[,id=ID][,readonly=on]] \
[-netdev user,id=ID[,hostfwd=tcp|udp::H-:G] | tap,id=ID,ifname=NAME|fd=N] \
[-device virtio-blk-device,drive=ID | virtio-net-device,netdev=ID[,mac=..] | virtio-rng-device] \
[-M|-machine virt[,gic-version=2|3|max][,accel=tcg|kvm]] [-accel tcg[,thread=multi]|kvm] [-enable-kvm] \
[-cpu cortex-a57|neoverse-n1] [-smp 1..=64] [-nographic] [-nodefaults] [-display none] \
[-serial stdio|mon:stdio] [-monitor none] [-no-reboot] [-version] [-help]";
const MAX_MIB: u64 = 64 << 10;
const MAX_SMP: usize = 64;

#[derive(Debug, PartialEq, Eq)]
pub enum NetdevSpec {
    User { id: String, forwards: Vec<HostFwd> },
    TapIf { id: String, ifname: String },
    TapFd { id: String, fd: i32 },
}

impl NetdevSpec {
    pub fn id(&self) -> &str {
        match self {
            Self::User { id, .. } | Self::TapIf { id, .. } | Self::TapFd { id, .. } => id,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct NetDeviceSpec {
    pub netdev: String,
    pub mac: [u8; 6],
}

#[derive(Debug, PartialEq, Eq)]
pub struct Config {
    pub kvm: bool,
    pub no_reboot: bool,
    pub kernel: PathBuf,
    pub initrd: Option<PathBuf>,
    pub cmdline: String,
    pub mib: u64,
    pub smp: usize,
    pub gic: gic::Version,
    pub cpu: Profile,
    pub drives: Vec<Drive>,
    pub netdevs: Vec<NetdevSpec>,
    pub net_devices: Vec<NetDeviceSpec>,
    pub rng_count: usize,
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
pub enum DriveFormat {
    Raw,
    Qcow2,
}

/// A disk image attached to a VirtIO block device.
#[derive(Debug, PartialEq, Eq)]
pub struct Drive {
    pub path: PathBuf,
    pub format: DriveFormat,
    pub read_only: bool,
    /// `if=none`: attached by a `-device` naming this identifier.
    pub detached: Option<String>,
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
pub enum Action {
    Run(Box<Config>),
    Help,
    Version,
}

/// Splits `key=value` items, as QEMU option lists write them.
fn properties(list: &str) -> impl Iterator<Item = (&str, &str)> {
    list.split(',')
        .filter(|item| !item.is_empty())
        .map(|item| item.split_once('=').unwrap_or((item, "")))
}

/// A parsed `-device` option.
#[derive(Debug, PartialEq, Eq)]
enum Device {
    Block {
        drive: String,
    },
    Net {
        netdev: String,
        mac: Option<[u8; 6]>,
    },
    Rng,
}

fn parse_device(text: &str) -> Result<Device, String> {
    let (model, list) = text.split_once(',').unwrap_or((text, ""));
    let (mut drive, mut netdev, mut mac) = (None, None, None);
    for (key, value) in properties(list) {
        match (model, key) {
            (_, "id") if !value.is_empty() => (),
            ("virtio-blk-device", "drive") => drive = Some(value.to_owned()),
            ("virtio-net-device", "netdev") => netdev = Some(value.to_owned()),
            ("virtio-net-device", "mac") => mac = Some(parse_mac(value)?),
            _ => return Err(format!("unsupported option {key:?} in -device {text:?}")),
        }
    }
    let missing = |key| format!("-device {model} needs {key}=ID");
    match model {
        "virtio-blk-device" => Ok(Device::Block {
            drive: drive.ok_or_else(|| missing("drive"))?,
        }),
        "virtio-net-device" => Ok(Device::Net {
            netdev: netdev.ok_or_else(|| missing("netdev"))?,
            mac,
        }),
        "virtio-rng-device" => Ok(Device::Rng),
        _ => Err(format!("unsupported device {text:?}")),
    }
}

/// Requires each back end to have a distinct ID and exactly one front end.
fn check_pairs(kind: &str, backends: &[&str], devices: &[&str]) -> Result<(), String> {
    for (i, id) in backends.iter().enumerate() {
        if id.is_empty() || backends[..i].contains(id) {
            return Err(format!("invalid or duplicate {kind} id {id:?}"));
        }
        match devices.iter().filter(|device| *device == id).count() {
            1 => (),
            0 => return Err(format!("expected a -device with {kind}={id}")),
            _ => return Err(format!("duplicate -device for {kind} {id:?}")),
        }
    }
    match devices.iter().find(|id| !backends.contains(id)) {
        Some(id) => Err(format!("no {kind} has the id {id:?} that a -device names")),
        None => Ok(()),
    }
}

/// QEMU's default MAC address for the network device at `index`.
fn default_mac(index: usize) -> [u8; 6] {
    [
        0x52,
        0x54,
        0x00,
        0x12,
        0x34,
        0x56u8.wrapping_add(index as u8),
    ]
}

/// The options seen so far. `None` means that the default applies.
#[derive(Default)]
struct Options {
    kernel: Option<PathBuf>,
    initrd: Option<PathBuf>,
    cmdline: Option<String>,
    mib: Option<u64>,
    smp: Option<usize>,
    cpu: Option<Profile>,
    kvm: Option<bool>,
    gic: Option<gic::Version>,
    no_reboot: bool,
    drives: Vec<Drive>,
    netdevs: Vec<NetdevSpec>,
    devices: Vec<Device>,
    help: bool,
    version: bool,
}

impl Options {
    /// Applies one option. `value` fetches its argument.
    fn apply(
        &mut self,
        option: &OsString,
        mut value: impl FnMut() -> Result<OsString, String>,
    ) -> Result<(), String> {
        let mut text = || value()?.into_string().map_err(|_| USAGE.to_owned());
        // QEMU accepts one dash or two.
        let name = option.to_str().and_then(|name| name.strip_prefix('-'));
        let name = name.map(|name| name.strip_prefix('-').unwrap_or(name));
        match name {
            Some("accel") => self.select_kvm(parse_accel(&text()?)?)?,
            Some("enable-kvm") => self.select_kvm(true)?,
            Some("kernel") => self.kernel = Some(value()?.into()),
            Some("initrd") => self.initrd = Some(value()?.into()),
            Some("append") => self.cmdline = Some(text()?),
            Some("m") => self.mib = Some(parse_mem_mib(&text()?)?),
            Some("smp") => self.smp = Some(parse_smp(&text()?)?),
            Some("drive") => self.drives.push(parse_drive(&text()?)?),
            Some("netdev") => self.netdevs.push(parse_netdev(&text()?)?),
            Some("device") => self.devices.push(parse_device(&text()?)?),
            Some("machine" | "M") => {
                let spec = parse_machine(&text()?)?;
                self.gic = spec.gic.or(self.gic);
                if let Some(kvm) = spec.kvm {
                    self.select_kvm(kvm)?;
                }
            }
            Some("cpu") => {
                self.cpu = Some(match text()?.as_str() {
                    "cortex-a57" => Profile::CortexA57,
                    "neoverse-n1" => Profile::NeoverseN1,
                    model => return Err(format!("unsupported argument {model:?}\n{USAGE}")),
                });
            }
            Some("no-reboot") => self.no_reboot = true,
            Some("nographic" | "nodefaults") => (),
            Some("display" | "monitor") => only(option, &text()?, &["none"])?,
            Some("serial") => only(option, &text()?, &["stdio", "mon:stdio"])?,
            Some("help" | "h") => self.help = true,
            Some("version") => self.version = true,
            _ => return Err(format!("unsupported argument {option:?}\n{USAGE}")),
        }
        Ok(())
    }

    fn select_kvm(&mut self, kvm: bool) -> Result<(), String> {
        match self.kvm.replace(kvm) {
            Some(_) => Err("duplicate accelerator selection".into()),
            None => Ok(()),
        }
    }

    fn check_devices(&self) -> Result<(), String> {
        let detached: Vec<&str> = self
            .drives
            .iter()
            .filter_map(|drive| drive.detached.as_deref())
            .collect();
        let netdevs: Vec<&str> = self.netdevs.iter().map(NetdevSpec::id).collect();
        let (mut drive_users, mut netdev_users) = (Vec::new(), Vec::new());
        for device in &self.devices {
            match device {
                Device::Block { drive } => drive_users.push(drive.as_str()),
                Device::Net { netdev, .. } => netdev_users.push(netdev.as_str()),
                Device::Rng => (),
            }
        }
        check_pairs("drive", &detached, &drive_users)?;
        check_pairs("netdev", &netdevs, &netdev_users)?;

        let attached = self.drives.len() - detached.len();
        if attached + self.devices.len() > MAX_VIRTIO {
            return Err(format!("at most {MAX_VIRTIO} VirtIO devices are supported"));
        }
        Ok(())
    }

    fn finish(self) -> Result<Config, String> {
        let mib = self.mib.unwrap_or(2048);
        let cmdline = self.cmdline.unwrap_or_else(|| "console=ttyAMA0".into());
        if !(128..=MAX_MIB).contains(&mib) || cmdline.len() >= 2048 {
            return Err(format!(
                "expected 128–{MAX_MIB} MiB and a command line under 2048 bytes"
            ));
        }
        let smp = self.smp.unwrap_or(1);

        let mut net_devices = Vec::new();
        let mut rng_count = 0;
        for device in self.devices {
            match device {
                Device::Block { .. } => (),
                Device::Net { netdev, mac } => {
                    let mac = mac.unwrap_or_else(|| default_mac(net_devices.len()));
                    net_devices.push(NetDeviceSpec { netdev, mac });
                }
                Device::Rng => rng_count += 1,
            }
        }
        Ok(Config {
            kvm: self.kvm.unwrap_or(false),
            no_reboot: self.no_reboot,
            kernel: self.kernel.ok_or_else(|| USAGE.to_owned())?,
            initrd: self.initrd,
            cmdline,
            mib,
            smp,
            gic: choose_gic(self.gic, smp)?,
            cpu: self.cpu.unwrap_or(Profile::CortexA57),
            drives: self.drives,
            netdevs: self.netdevs,
            net_devices,
            rng_count,
        })
    }
}

/// Rejects an argument that asks for something armemu does not do.
fn only(option: &OsString, value: &str, supported: &[&str]) -> Result<(), String> {
    if supported.contains(&value) {
        return Ok(());
    }
    let supported = supported.join(" or ");
    Err(format!(
        "unsupported {option:?} {value:?}, expected {supported}"
    ))
}

/// Parses the command line.
pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Action, String> {
    let mut args = args.into_iter();
    let mut options = Options::default();
    while let Some(option) = args.next() {
        options.apply(&option, || args.next().ok_or_else(|| USAGE.to_owned()))?;
    }
    if options.help {
        return Ok(Action::Help);
    }
    if options.version {
        return Ok(Action::Version);
    }
    options.check_devices()?;
    Ok(Action::Run(Box::new(options.finish()?)))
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
        assert_eq!(args(&["-help"]), Ok(Action::Help));
        assert_eq!(args(&["-h"]), Ok(Action::Help));
        assert_eq!(run_config(&["--kernel", "Image", "--smp", "2"]).smp, 2);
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
        let twice = ["virtio-blk-device,drive=d0"; 2];
        let drive = ["-kernel", "Image", "-drive", "file=a.img,if=none,id=d0"];
        assert!(args(&[&drive[..], &["-device", twice[0], "-device", twice[1]]].concat()).is_err());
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
