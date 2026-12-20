//! The QEMU-compatible command line.

use crate::board::{MAX_VIRTIO, Topology};
use crate::cpu::Profile;
use crate::dev::{
    gic,
    net_user::HostFwd,
    pci::{self, Msix},
    virtio::{MAX_QUEUE_COUNT, RingFeatures},
    virtio_net::MAX_NET_QUEUE_PAIRS,
};
use std::ffi::OsString;
use std::path::PathBuf;

pub const VERSION: &str = concat!("a64box ", env!("CARGO_PKG_VERSION"));
pub const USAGE: &str = "a64box -kernel Image [-initrd FILE] [-append CMDLINE] | -bios FILE \
[-drive if=pflash,file=FILE,format=raw[,unit=0|1][,readonly=on]] [-m MiB|N[M|G]] \
[-drive file=FILE,format=raw|qcow2,if=virtio|none[,id=ID][,readonly=on]] \
[-netdev user,id=ID[,hostfwd=tcp|udp::H-:G] | tap,id=ID,ifname=NAME|fd=N] \
[-device virtio-blk-pci|virtio-blk-device,drive=ID[,num-queues=N|auto][,workers=M|auto] \
| virtio-net-pci|virtio-net-device,netdev=ID[,mac=..][,queues=N|auto][,workers=M|auto][,mq=on|off][,vectors=N] \
| virtio-rng-pci|virtio-rng-device [,event_idx=on|off][,indirect_desc=on|off][,addr=SLOT]] \
[-M|-machine virt[,gic-version=2|3|max][,accel=tcg|kvm][,dumpdtb=FILE]] [-accel tcg[,thread=multi]|kvm] [-enable-kvm] \
[-s | -gdb tcp:[HOST]:PORT] [-S] [-cpu cortex-a57|neoverse-n1] [-smp 1..=64] [-nographic] [-nodefaults] [-display none] \
[-serial stdio|mon:stdio] [-monitor none] [-no-reboot] [-version] [-help]
a64box -machine|-cpu|-accel|-netdev|-device help";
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

/// Where a VirtIO device attaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Mmio,
    /// The device number on PCI bus 0.
    Pci(usize),
}

#[derive(Debug, PartialEq, Eq)]
pub struct NetDeviceSpec {
    pub netdev: String,
    pub mac: [u8; 6],
    pub transport: Transport,
    /// Resolved RX/TX queue-pair count (`1..=MAX_NET_QUEUE_PAIRS`), defaulting to `min(smp, 63)`.
    pub queues: usize,
    /// Resolved backend worker count (`1..=queues`), defaulting to `queues` for `user` and `1` for `tap`.
    pub workers: usize,
    /// Whether `VIRTIO_NET_F_MQ` + `VIRTIO_NET_F_CTRL_VQ` are advertised.
    pub mq: bool,
    /// Optional PCI MSI-X vector count override (`vectors=0..=128`, PCI only).
    pub vectors: Option<usize>,
    pub ring_features: RingFeatures,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RngDeviceSpec {
    pub transport: Transport,
    pub ring_features: RingFeatures,
}

/// What the boot CPU runs first.
#[derive(Debug, PartialEq, Eq)]
pub enum Boot {
    Kernel {
        kernel: PathBuf,
        initrd: Option<PathBuf>,
        cmdline: String,
    },
    Firmware {
        code: PathBuf,
        /// The flash image for variables. They do not persist without one.
        variables: Option<Drive>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub struct Config {
    pub kvm: bool,
    pub no_reboot: bool,
    /// Where to listen for a debugger, as a host and a port.
    pub gdb: Option<(String, u16)>,
    /// Wait for the debugger before the first instruction.
    pub halted: bool,
    pub boot: Boot,
    pub mib: u64,
    pub smp: usize,
    pub gic: gic::Version,
    pub cpu: Profile,
    pub drives: Vec<Drive>,
    pub netdevs: Vec<NetdevSpec>,
    pub net_devices: Vec<NetDeviceSpec>,
    /// One entropy device for each element.
    pub rngs: Vec<RngDeviceSpec>,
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
    dumpdtb: Option<PathBuf>,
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
            Some(("dumpdtb", path)) if !path.is_empty() && spec.dumpdtb.is_none() => {
                spec.dumpdtb = Some(path.into());
            }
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

/// An image of a disk, or of a flash bank.
#[derive(Debug, PartialEq, Eq)]
pub struct Drive {
    pub path: PathBuf,
    pub format: DriveFormat,
    pub read_only: bool,
    /// `if=none`: attached by a `-device` naming this identifier.
    pub detached: Option<String>,
    pub transport: Transport,
    /// Resolved virtqueue count (`1..=MAX_QUEUE_COUNT`), defaulting to `smp` (`auto`).
    pub queues: usize,
    /// Resolved backend worker count (`1..=queues`), defaulting to `queues` (`auto`).
    pub workers: usize,
    /// Advertised VirtIO ring features (`event_idx`, `indirect_desc`).
    pub ring_features: RingFeatures,
}

/// Which flash bank an `if=pflash` drive fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    /// The first free one, as without `unit=`.
    Next,
    Unit(usize),
}

/// Parses a QEMU `-drive` option list. Flash images also name their bank.
fn parse_drive(text: &str) -> Result<(Drive, Option<Bank>), String> {
    let mut path = None;
    let mut format = DriveFormat::Raw;
    let (mut read_only, mut detached, mut id) = (false, false, String::new());
    let (mut pflash, mut unit) = (false, Bank::Next);
    for item in text.split(',') {
        match item.split_once('=') {
            Some(("file", value)) if !value.is_empty() => path = Some(PathBuf::from(value)),
            Some(("format", "raw")) => format = DriveFormat::Raw,
            Some(("format", "qcow2")) => format = DriveFormat::Qcow2,
            Some(("if", "virtio")) => (detached, pflash) = (false, false),
            Some(("if", "pflash")) => (detached, pflash) = (false, true),
            Some(("unit", "0")) => unit = Bank::Unit(0),
            Some(("unit", "1")) => unit = Bank::Unit(1),
            Some(("media", "disk")) => (),
            Some(("readonly", "off")) => read_only = false,
            Some(("readonly", "on")) | Some(("media", "cdrom")) => read_only = true,
            Some(("if", "none")) => (detached, pflash) = (true, false),
            Some(("id", value)) => id = value.to_owned(),
            _ => return Err(format!("unsupported drive option {item:?}")),
        }
    }
    let path = path.ok_or("a drive needs file=FILE")?;
    if pflash && format != DriveFormat::Raw {
        return Err("a flash image must have format=raw".into());
    }
    if !pflash && unit != Bank::Next {
        return Err("unit= needs if=pflash".into());
    }
    let drive = Drive {
        path,
        format,
        read_only,
        detached: detached.then_some(id),
        transport: Transport::Mmio,
        queues: 1,
        workers: 1,
        ring_features: RingFeatures::default(),
    };
    Ok((drive, pflash.then_some(unit)))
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
    DumpDtb {
        path: PathBuf,
        ram: u64,
        topology: Topology,
        boot: Option<Boot>,
    },
    Print(&'static str),
}

/// Splits `key=value` items, as QEMU option lists write them.
fn properties(list: &str) -> impl Iterator<Item = (&str, &str)> {
    list.split(',')
        .filter(|item| !item.is_empty())
        .map(|item| item.split_once('=').unwrap_or((item, "")))
}

/// A parsed `-device` option.
#[derive(Debug, PartialEq, Eq)]
struct Device {
    front_end: FrontEnd,
    bus: Bus,
    ring_features: RingFeatures,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bus {
    Mmio,
    /// The slot is the next free one unless `addr=` names it.
    Pci(Option<usize>),
}

#[derive(Debug, PartialEq, Eq)]
enum FrontEnd {
    Block {
        drive: String,
        num_queues: Option<usize>,
        workers: Option<usize>,
    },
    Net {
        netdev: String,
        mac: Option<[u8; 6]>,
        queues: Option<usize>,
        workers: Option<usize>,
        mq: Option<bool>,
        vectors: Option<usize>,
    },
    Rng,
}

fn parse_auto_count(option: &str, value: &str, max: usize) -> Result<Option<usize>, String> {
    if value == "auto" {
        return Ok(None);
    }
    value
        .parse::<usize>()
        .ok()
        .filter(|&n| (1..=max).contains(&n))
        .map(Some)
        .ok_or_else(|| format!("invalid {option}={value:?}, expected auto or 1..={max}"))
}

fn parse_on_off(option: &str, value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("invalid {option}={value:?}, expected on or off")),
    }
}

fn parse_device(text: &str) -> Result<Device, String> {
    let (model, list) = text.split_once(',').unwrap_or((text, ""));
    // Without a suffix QEMU picks the PCI model.
    let (kind, mut bus) = if let Some(kind) = model.strip_suffix("-device") {
        (kind, Bus::Mmio)
    } else {
        (model.strip_suffix("-pci").unwrap_or(model), Bus::Pci(None))
    };
    let (mut drive, mut num_queues, mut workers, mut netdev, mut mac, mut mq, mut vectors) =
        (None, None, None, None, None, None, None);
    let mut ring_features = RingFeatures::default();
    for (key, value) in properties(list) {
        match (kind, key) {
            (_, "id") if !value.is_empty() => (),
            (_, "addr") if bus != Bus::Mmio => bus = Bus::Pci(Some(parse_slot(value)?)),
            (_, "bus") if bus != Bus::Mmio && value == "pcie.0" => (),
            (_, "event_idx") => ring_features.event_idx = parse_on_off("event_idx", value)?,
            (_, "indirect_desc") => {
                ring_features.indirect_desc = parse_on_off("indirect_desc", value)?;
            }
            ("virtio-blk", "drive") => drive = Some(value.to_owned()),
            ("virtio-blk", "num-queues") => {
                num_queues = parse_auto_count("num-queues", value, MAX_QUEUE_COUNT)?;
            }
            ("virtio-blk", "workers") => {
                workers = parse_auto_count("workers", value, MAX_QUEUE_COUNT)?;
            }
            ("virtio-net", "netdev") => netdev = Some(value.to_owned()),
            ("virtio-net", "mac") => mac = Some(parse_mac(value)?),
            ("virtio-net", "queues") => {
                num_queues = parse_auto_count("queues", value, MAX_NET_QUEUE_PAIRS)?;
            }
            ("virtio-net", "workers") => {
                workers = parse_auto_count("workers", value, MAX_NET_QUEUE_PAIRS)?;
            }
            ("virtio-net", "mq") => mq = Some(parse_on_off("mq", value)?),
            ("virtio-net", "vectors") if bus != Bus::Mmio => {
                let n = value
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n <= Msix::MAX_VECTORS)
                    .ok_or_else(|| {
                        format!(
                            "invalid vectors={value:?}, expected 0..={}",
                            Msix::MAX_VECTORS
                        )
                    })?;
                vectors = Some(n);
            }
            _ => return Err(format!("unsupported option {key:?} in -device {text:?}")),
        }
    }
    let missing = |key| format!("-device {model} needs {key}=ID");
    let front_end = match kind {
        "virtio-blk" => FrontEnd::Block {
            drive: drive.ok_or_else(|| missing("drive"))?,
            num_queues,
            workers,
        },
        "virtio-net" => FrontEnd::Net {
            netdev: netdev.ok_or_else(|| missing("netdev"))?,
            mac,
            queues: num_queues,
            workers,
            mq,
            vectors,
        },
        "virtio-rng" => FrontEnd::Rng,
        _ => return Err(format!("unsupported device {text:?}")),
    };
    Ok(Device {
        front_end,
        bus,
        ring_features,
    })
}

/// Parses a PCI address, which QEMU writes as hexadecimal `SLOT[.FUNCTION]`.
fn parse_slot(text: &str) -> Result<usize, String> {
    let slot = text.strip_suffix(".0").unwrap_or(text);
    let digits = slot.strip_prefix("0x").unwrap_or(slot);
    usize::from_str_radix(digits, 16)
        .ok()
        .filter(|slot| (1..pci::SLOTS).contains(slot))
        .ok_or_else(|| format!("invalid PCI address {text:?}, expected 1 to 1f"))
}

/// Gives every PCI device a slot. Explicit addresses win, and the others take
/// the lowest free slots in order.
fn assign_transports(devices: &[Device]) -> Result<Vec<Transport>, String> {
    let mut used = [false; pci::SLOTS];
    used[0] = true;
    for device in devices {
        if let Bus::Pci(Some(slot)) = device.bus
            && std::mem::replace(&mut used[slot], true)
        {
            return Err(format!("two devices have the PCI address {slot:#x}"));
        }
    }
    let mut assign = |device: &Device| match device.bus {
        Bus::Mmio => Ok(Transport::Mmio),
        Bus::Pci(Some(slot)) => Ok(Transport::Pci(slot)),
        Bus::Pci(None) => {
            let free = used.iter().position(|used| !used);
            let slot = free.ok_or("no PCI slot is free")?;
            used[slot] = true;
            Ok(Transport::Pci(slot))
        }
    };
    devices.iter().map(&mut assign).collect()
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
    bios: Option<PathBuf>,
    /// Flash images for the firmware code and its variables.
    flash: [Option<Drive>; 2],
    mib: Option<u64>,
    smp: Option<usize>,
    cpu: Option<Profile>,
    kvm: Option<bool>,
    gic: Option<gic::Version>,
    dumpdtb: Option<PathBuf>,
    no_reboot: bool,
    gdb: Option<(String, u16)>,
    halted: bool,
    drives: Vec<Drive>,
    netdevs: Vec<NetdevSpec>,
    devices: Vec<Device>,
    help: Option<&'static str>,
    version: bool,
}

/// List the choices compiled into this binary, even without a guest image.
fn model_help(option: &str) -> Option<&'static str> {
    Some(match option {
        "M" | "machine" => "Supported machines:\nvirt                 ARM Virtual Machine",
        "cpu" => "Available CPUs:\n  cortex-a57\n  neoverse-n1",
        "accel" => "Accelerators supported in a64box:\ntcg\nkvm",
        "netdev" => "Available netdev backend types:\ntap\nuser",
        "device" => {
            r#"VirtIO devices:
name "virtio-blk-device", bus virtio-bus
name "virtio-blk-pci", bus PCI, alias "virtio-blk"
name "virtio-net-device", bus virtio-bus
name "virtio-net-pci", bus PCI, alias "virtio-net"
name "virtio-rng-device", bus virtio-bus
name "virtio-rng-pci", bus PCI, alias "virtio-rng""#
        }
        _ => return None,
    })
}

impl Options {
    /// Applies one option and consumes its argument if needed.
    fn apply(
        &mut self,
        option: &OsString,
        args: &mut std::iter::Peekable<impl Iterator<Item = OsString>>,
    ) -> Result<(), String> {
        // QEMU accepts one dash or two.
        let name = option.to_str().and_then(|name| name.strip_prefix('-'));
        let name = name.map(|name| name.strip_prefix('-').unwrap_or(name));
        if args.peek().is_some_and(|arg| arg == "help")
            && let Some(help) = name.and_then(model_help)
        {
            args.next();
            self.help = Some(help);
            return Ok(());
        }
        let mut value = || args.next().ok_or_else(|| USAGE.to_owned());
        let mut text = || value()?.into_string().map_err(|_| USAGE.to_owned());
        match name {
            Some("accel") => self.select_kvm(parse_accel(&text()?)?)?,
            Some("enable-kvm") => self.select_kvm(true)?,
            Some("kernel") => self.kernel = Some(value()?.into()),
            Some("initrd") => self.initrd = Some(value()?.into()),
            Some("append") => self.cmdline = Some(text()?),
            Some("m") => self.mib = Some(parse_mem_mib(&text()?)?),
            Some("smp") => self.smp = Some(parse_smp(&text()?)?),
            Some("bios") => self.bios = Some(value()?.into()),
            Some("drive") => match parse_drive(&text()?)? {
                (drive, None) => self.drives.push(drive),
                (drive, Some(bank)) => self.add_flash(drive, bank)?,
            },
            Some("netdev") => self.netdevs.push(parse_netdev(&text()?)?),
            Some("device") => self.devices.push(parse_device(&text()?)?),
            Some("machine" | "M") => {
                let spec = parse_machine(&text()?)?;
                self.gic = spec.gic.or(self.gic);
                if let Some(path) = spec.dumpdtb
                    && self.dumpdtb.replace(path).is_some()
                {
                    return Err("duplicate dumpdtb path".into());
                }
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
            Some("s") => self.gdb = parse_gdb("tcp::1234")?,
            Some("gdb") => self.gdb = parse_gdb(&text()?)?,
            Some("S") => self.halted = true,
            Some("nographic" | "nodefaults") => (),
            Some("display" | "monitor") => only(option, &text()?, &["none"])?,
            Some("serial") => only(option, &text()?, &["stdio", "mon:stdio"])?,
            Some("help" | "h") => self.help = Some(USAGE),
            Some("version") => self.version = true,
            _ => return Err(format!("unsupported argument {option:?}\n{USAGE}")),
        }
        Ok(())
    }

    fn add_flash(&mut self, drive: Drive, bank: Bank) -> Result<(), String> {
        let unit = match bank {
            Bank::Unit(unit) => unit,
            Bank::Next => self.flash.iter().take_while(|bank| bank.is_some()).count(),
        };
        match self.flash.get_mut(unit) {
            Some(bank @ None) => *bank = Some(drive),
            Some(_) => return Err(format!("two images for flash unit {unit}")),
            None => return Err("only two flash units exist".into()),
        }
        Ok(())
    }

    fn select_kvm(&mut self, kvm: bool) -> Result<(), String> {
        match self.kvm.replace(kvm) {
            Some(_) => Err("duplicate accelerator selection".into()),
            None => Ok(()),
        }
    }

    fn check_devices(&self) -> Result<usize, String> {
        let detached: Vec<&str> = self
            .drives
            .iter()
            .filter_map(|drive| drive.detached.as_deref())
            .collect();
        let netdevs: Vec<&str> = self.netdevs.iter().map(NetdevSpec::id).collect();
        let (mut drive_users, mut netdev_users) = (Vec::new(), Vec::new());
        for device in &self.devices {
            match &device.front_end {
                FrontEnd::Block { drive, .. } => drive_users.push(drive.as_str()),
                FrontEnd::Net { netdev, .. } => netdev_users.push(netdev.as_str()),
                FrontEnd::Rng => (),
            }
        }
        check_pairs("drive", &detached, &drive_users)?;
        check_pairs("netdev", &netdevs, &netdev_users)?;

        let on_mmio = |device: &&Device| device.bus == Bus::Mmio;
        let attached = self.drives.len() - detached.len();
        let count = attached + self.devices.iter().filter(on_mmio).count();
        if count > MAX_VIRTIO {
            return Err(format!("at most {MAX_VIRTIO} VirtIO-MMIO devices fit"));
        }
        Ok(count)
    }

    /// Decides between a kernel and firmware.
    fn boot(&mut self) -> Result<Option<Boot>, String> {
        let [code, variables] = std::mem::take(&mut self.flash);
        let code = match (self.bios.take(), code) {
            (Some(_), Some(_)) => return Err("-bios and flash unit 0 are the same memory".into()),
            (bios, code) => bios.or(code.map(|drive| drive.path)),
        };
        if let Some(code) = code {
            if self.kernel.is_some() || self.initrd.is_some() || self.cmdline.is_some() {
                return Err("firmware boots from a disk, not from -kernel".into());
            }
            return Ok(Some(Boot::Firmware { code, variables }));
        }
        if variables.is_some() {
            return Err("flash unit 1 needs firmware in unit 0 or -bios".into());
        }

        if self.kernel.is_none() && self.initrd.is_none() && self.cmdline.is_none() {
            return Ok(None);
        }
        let cmdline = self.cmdline.take();
        let cmdline = cmdline.unwrap_or_else(|| "console=ttyAMA0".into());
        if cmdline.len() >= 2048 {
            return Err("expected a command line under 2048 bytes".into());
        }
        Ok(Some(Boot::Kernel {
            kernel: self.kernel.take().ok_or_else(|| USAGE.to_owned())?,
            initrd: self.initrd.take(),
            cmdline,
        }))
    }

    fn finish(mut self) -> Result<Action, String> {
        let virtio = self.check_devices()?;
        let mib = self.mib.unwrap_or(2048);
        if !(128..=MAX_MIB).contains(&mib) {
            return Err(format!("expected 128–{MAX_MIB} MiB of RAM"));
        }
        if self.halted && self.gdb.is_none() {
            return Err("-S waits for a debugger, so it needs -s or -gdb".into());
        }
        let boot = self.boot()?;
        let smp = self.smp.unwrap_or(1);

        let gic = choose_gic(self.gic, smp)?;
        let transports = assign_transports(&self.devices)?;
        if let Some(path) = self.dumpdtb {
            let topology = Topology {
                vcpus: smp,
                gic,
                virtio,
                firmware: matches!(boot, Some(Boot::Firmware { .. })),
            };
            return Ok(Action::DumpDtb {
                path,
                ram: mib << 20,
                topology,
                boot,
            });
        }
        let boot = boot.ok_or_else(|| USAGE.to_owned())?;
        let default_queues = smp.min(MAX_QUEUE_COUNT);
        for drive in &mut self.drives {
            drive.queues = default_queues;
            drive.workers = default_queues;
        }
        let mut net_devices = Vec::new();
        let mut rngs = Vec::new();
        for (device, transport) in self.devices.into_iter().zip(transports) {
            match device.front_end {
                FrontEnd::Block {
                    drive,
                    num_queues,
                    workers,
                } => {
                    let queues = num_queues.unwrap_or(default_queues);
                    let workers = workers.unwrap_or(queues);
                    if workers > queues {
                        return Err(format!("workers={workers} exceeds num-queues={queues}"));
                    }
                    let mut drives = self.drives.iter_mut();
                    let drive = drives
                        .find(|d| d.detached.as_ref() == Some(&drive))
                        .expect("checked drive id");
                    drive.transport = transport;
                    drive.queues = queues;
                    drive.workers = workers;
                    drive.ring_features = device.ring_features;
                }
                FrontEnd::Net {
                    netdev,
                    mac,
                    queues,
                    workers,
                    mq,
                    vectors,
                } => {
                    let (queues, mq) = if mq == Some(false) {
                        if let Some(q) = queues.filter(|&q| q > 1) {
                            return Err(format!("mq=off conflicts with queues={q}"));
                        }
                        (1, false)
                    } else {
                        let q = queues.unwrap_or_else(|| smp.min(MAX_NET_QUEUE_PAIRS));
                        let mq_enabled = mq.unwrap_or(q > 1);
                        (q, mq_enabled)
                    };
                    let is_tap = self
                        .netdevs
                        .iter()
                        .find(|n| n.id() == netdev)
                        .is_some_and(|n| !matches!(n, NetdevSpec::User { .. }));
                    let workers = if is_tap {
                        if let Some(w) = workers.filter(|&w| w > 1) {
                            return Err(format!(
                                "workers={w} is not supported with single-fd tap netdev"
                            ));
                        }
                        1
                    } else {
                        let w = workers.unwrap_or(queues);
                        if w > queues {
                            return Err(format!("workers={w} exceeds queues={queues}"));
                        }
                        w
                    };
                    net_devices.push(NetDeviceSpec {
                        netdev,
                        mac: mac.unwrap_or_else(|| default_mac(net_devices.len())),
                        transport,
                        queues,
                        workers,
                        mq,
                        vectors,
                        ring_features: device.ring_features,
                    });
                }
                FrontEnd::Rng => rngs.push(RngDeviceSpec {
                    transport,
                    ring_features: device.ring_features,
                }),
            }
        }
        Ok(Action::Run(Box::new(Config {
            kvm: self.kvm.unwrap_or(false),
            no_reboot: self.no_reboot,
            gdb: self.gdb,
            halted: self.halted,
            boot,
            mib,
            smp,
            gic,
            cpu: self.cpu.unwrap_or(Profile::CortexA57),
            drives: self.drives,
            netdevs: self.netdevs,
            net_devices,
            rngs,
        })))
    }
}

/// Parses where to listen for a debugger. Without a host, that is the
/// loopback interface: a debugger controls the guest completely.
fn parse_gdb(text: &str) -> Result<Option<(String, u16)>, String> {
    if text == "none" {
        return Ok(None);
    }
    let error = || format!("unsupported -gdb {text:?}, expected tcp:[HOST]:PORT");
    let mut parts = text.split(',');
    let address = parts.next().and_then(|part| part.strip_prefix("tcp:"));
    let (host, port) = address.and_then(|a| a.rsplit_once(':')).ok_or_else(error)?;
    // QEMU's ways to ask for a server that does not wait for its client.
    if !parts.all(|part| matches!(part, "server" | "server=on" | "nowait" | "wait=off")) {
        return Err(error());
    }
    let host = match host {
        "" => "127.0.0.1",
        host => host.trim_start_matches('[').trim_end_matches(']'),
    };
    Ok(Some((host.into(), port.parse().map_err(|_| error())?)))
}

/// Rejects an argument that asks for something a64box does not do.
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
    let mut args = args.into_iter().peekable();
    let mut options = Options::default();
    while let Some(option) = args.next() {
        options.apply(&option, &mut args)?;
    }
    if let Some(help) = options.help {
        return Ok(Action::Print(help));
    }
    if options.version {
        return Ok(Action::Print(VERSION));
    }
    options.finish()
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
                gdb: None,
                halted: false,
                boot: Boot::Kernel {
                    kernel: "Image".into(),
                    initrd: Some("rd".into()),
                    cmdline: "quiet".into(),
                },
                mib: 512,
                smp: 4,
                gic: gic::Version::V2,
                cpu: Profile::NeoverseN1,
                drives: Vec::new(),
                netdevs: Vec::new(),
                net_devices: Vec::new(),
                rngs: Vec::new(),
            }
        );
        let minimal = run_config(&["-kernel", "Image"]);
        assert_eq!(
            (
                minimal.boot,
                minimal.mib,
                minimal.smp,
                minimal.cpu,
                minimal.no_reboot
            ),
            (
                Boot::Kernel {
                    kernel: "Image".into(),
                    initrd: None,
                    cmdline: "console=ttyAMA0".into(),
                },
                2048,
                1,
                Profile::CortexA57,
                false
            )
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
        assert_eq!(
            run_config(&["-kernel", "Image", "-append", "help"]).boot,
            Boot::Kernel {
                kernel: "Image".into(),
                initrd: None,
                cmdline: "help".into()
            }
        );
        assert_eq!(args(&["--help"]), Ok(Action::Print(USAGE)));
        assert_eq!(args(&["-help"]), Ok(Action::Print(USAGE)));
        assert_eq!(args(&["-h"]), Ok(Action::Print(USAGE)));
        assert_eq!(run_config(&["--kernel", "Image", "--smp", "2"]).smp, 2);
        assert_eq!(args(&["--version"]), Ok(Action::Print(VERSION)));
        assert_eq!(args(&["-version"]), Ok(Action::Print(VERSION)));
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
                detached: None,
                transport: Transport::Mmio,
                queues: 1,
                workers: 1,
                ring_features: RingFeatures::default(),
            })
        );
        assert_eq!(
            drive("file=cloud.qcow2,format=qcow2"),
            Ok(Drive {
                path: "cloud.qcow2".into(),
                format: DriveFormat::Qcow2,
                read_only: false,
                detached: None,
                transport: Transport::Mmio,
                queues: 1,
                workers: 1,
                ring_features: RingFeatures::default(),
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
        assert_eq!(
            multi.rngs,
            [RngDeviceSpec {
                transport: Transport::Mmio,
                ring_features: RingFeatures::default(),
            }]
        );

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
    fn firmware_options() {
        let boot = |list: &[&str]| run_config(list).boot;
        let code = |boot| match boot {
            Boot::Firmware { code, variables } => (code, variables.map(|drive| drive.path)),
            other => panic!("expected firmware, got {other:?}"),
        };
        assert_eq!(code(boot(&["-bios", "fw"])), ("fw".into(), None));
        let (first, second) = ("if=pflash,file=code,readonly=on", "if=pflash,file=vars");
        let both = ("code".into(), Some("vars".into()));
        assert_eq!(code(boot(&["-drive", first, "-drive", second])), both);
        let [vars, fw] = ["if=pflash,unit=1,file=vars", "if=pflash,unit=0,file=code"];
        assert_eq!(code(boot(&["-drive", vars, "-drive", fw])), both);
        assert_eq!(code(boot(&["-drive", vars, "-bios", "code"])), both);

        assert!(args(&["-drive", vars]).is_err());
        assert!(args(&["-drive", vars, "-kernel", "Image"]).is_err());
        assert!(args(&["-bios", "fw", "-kernel", "Image"]).is_err());
        assert!(args(&["-bios", "fw", "-append", "quiet"]).is_err());
        assert!(args(&["-bios", "fw", "-drive", fw]).is_err());
        assert!(args(&["-drive", fw, "-drive", fw]).is_err());
        assert!(args(&["-drive", first, "-drive", second, "-drive", second]).is_err());
        assert!(parse_drive("if=pflash,file=a,format=qcow2").is_err());
        assert!(parse_drive("if=virtio,file=a,unit=1").is_err());
    }

    #[test]
    fn debugger_options() {
        let debug = |list: &[&str]| {
            let config = run_config(&[&["-kernel", "Image"], list].concat());
            (config.gdb, config.halted)
        };
        let at = |host: &str, port| Some((host.to_owned(), port));
        assert_eq!(debug(&[]), (None, false));
        assert_eq!(debug(&["-s", "-S"]), (at("127.0.0.1", 1234), true));
        let full = "tcp:0.0.0.0:99,server=on,wait=off";
        assert_eq!(debug(&["-gdb", full]), (at("0.0.0.0", 99), false));
        assert_eq!(debug(&["-gdb", "tcp:[::1]:99"]), (at("::1", 99), false));
        assert_eq!(debug(&["-gdb", "none"]), (None, false));
        for bad in [
            "stdio",
            "tcp:1234",
            "tcp::0x10",
            "tcp::99999",
            "tcp::1,wait=on",
        ] {
            assert!(args(&["-kernel", "Image", "-gdb", bad]).is_err(), "{bad}");
        }
        assert!(args(&["-kernel", "Image", "-S"]).is_err());
    }

    #[test]
    fn pci_devices_get_slots() {
        let drive = ["-kernel", "Image", "-drive", "file=a.img,if=none,id=d0"];
        let config = |devices: &[&str]| {
            let options = devices.iter().flat_map(|device| ["-device", device]);
            let list: Vec<&str> = drive.into_iter().chain(options).collect();
            args(&list).map(|action| match action {
                Action::Run(config) => *config,
                other => panic!("expected Action::Run, got {other:?}"),
            })
        };
        let blk = "virtio-blk-pci,drive=d0";
        let mixed = config(&["virtio-rng", blk, "virtio-rng-pci,bus=pcie.0,addr=0x1.0"]).unwrap();
        assert_eq!(mixed.drives[0].transport, Transport::Pci(3));
        assert_eq!(
            mixed.rngs,
            [
                RngDeviceSpec {
                    transport: Transport::Pci(2),
                    ring_features: RingFeatures::default(),
                },
                RngDeviceSpec {
                    transport: Transport::Pci(1),
                    ring_features: RingFeatures::default(),
                },
            ]
        );

        for bad in [
            &[blk, "virtio-rng-pci,addr=0"][..],
            &[blk, "virtio-rng-pci,addr=20"],
            &[blk, "virtio-rng-pci,addr=1.1"],
            &[blk, "virtio-rng-device,addr=1"],
            &[blk, "virtio-rng-pci,addr=4", "virtio-rng-pci,addr=4"],
            &[blk, "virtio-gpu-pci"],
        ] {
            assert!(config(bad).is_err(), "{bad:?}");
        }
        // One slot is the host bridge, and the disk takes another.
        let many = |n| [&[blk][..], &vec!["virtio-rng-pci"; n]].concat();
        assert!(config(&many(30)).is_ok());
        assert!(config(&many(31)).is_err());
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
        let (d, _) = parse_drive("file=a.img,if=none,id=d0,if=virtio").unwrap();
        assert_eq!(d.detached, None);
    }

    #[test]
    fn virtio_blk_multiqueue_and_worker_options() {
        // Default num-queues=auto follows `-smp`.
        let auto = run_config(&[
            "-kernel",
            "Image",
            "-smp",
            "4",
            "-drive",
            "file=a.raw,format=raw,if=virtio",
            "-drive",
            "file=b.qcow2,format=qcow2,if=none,id=d1",
            "-device",
            "virtio-blk-pci,drive=d1",
        ]);
        assert_eq!((auto.drives[0].queues, auto.drives[0].workers), (4, 4));
        assert_eq!((auto.drives[1].queues, auto.drives[1].workers), (4, 4));

        // Explicit overrides decouple queues, workers, and vCPUs.
        let custom = run_config(&[
            "-kernel",
            "Image",
            "-smp",
            "2",
            "-drive",
            "file=a.raw,if=none,id=d0",
            "-device",
            "virtio-blk-pci,drive=d0,num-queues=8,workers=2",
            "-drive",
            "file=b.raw,if=none,id=d1",
            "-device",
            "virtio-blk-device,drive=d1,num-queues=auto,workers=1",
        ]);
        assert_eq!((custom.drives[0].queues, custom.drives[0].workers), (8, 2));
        assert_eq!((custom.drives[1].queues, custom.drives[1].workers), (2, 1));

        // Reject invalid queue/worker counts and workers > num-queues.
        for bad in [
            "virtio-blk-pci,drive=d0,num-queues=0",
            "virtio-blk-pci,drive=d0,num-queues=128",
            "virtio-blk-pci,drive=d0,num-queues=abc",
            "virtio-blk-pci,drive=d0,workers=0",
            "virtio-blk-pci,drive=d0,workers=128",
            "virtio-blk-pci,drive=d0,num-queues=2,workers=4",
            "virtio-blk-device,drive=d0,workers=3", // default smp=1 => queues=1 < workers=3
        ] {
            let res = args(&[
                "-kernel",
                "Image",
                "-drive",
                "file=a.raw,if=none,id=d0",
                "-device",
                bad,
            ]);
            assert!(res.is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn virtio_ring_feature_toggles() {
        let cfg = run_config(&[
            "-kernel",
            "Image",
            "-drive",
            "file=a.raw,if=none,id=d0",
            "-device",
            "virtio-blk-pci,drive=d0,event_idx=off,indirect_desc=on",
            "-netdev",
            "user,id=n0",
            "-device",
            "virtio-net-device,netdev=n0,indirect_desc=off",
            "-device",
            "virtio-rng-pci,event_idx=off,indirect_desc=off",
        ]);
        assert_eq!(
            cfg.drives[0].ring_features,
            RingFeatures {
                indirect_desc: true,
                event_idx: false,
            }
        );
        assert_eq!(
            cfg.net_devices[0].ring_features,
            RingFeatures {
                indirect_desc: false,
                event_idx: true,
            }
        );
        assert_eq!(
            cfg.rngs[0].ring_features,
            RingFeatures {
                indirect_desc: false,
                event_idx: false,
            }
        );

        for bad in [
            "virtio-rng-pci,event_idx=yes",
            "virtio-rng-device,indirect_desc=0",
            "virtio-rng-pci,event_idx=",
        ] {
            assert!(
                args(&["-kernel", "Image", "-device", bad]).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn virtio_net_multiqueue_workers_mq_and_vectors() {
        // Auto-scales queues and user workers to smp (capped at 63), enabling MQ for smp > 1.
        let auto = run_config(&[
            "-kernel",
            "Image",
            "-smp",
            "4",
            "-netdev",
            "user,id=n0",
            "-device",
            "virtio-net-pci,netdev=n0",
            "-netdev",
            "tap,id=n1,ifname=tap0",
            "-device",
            "virtio-net-device,netdev=n1",
        ]);
        assert_eq!(auto.net_devices[0].queues, 4);
        assert_eq!(auto.net_devices[0].workers, 4);
        assert!(auto.net_devices[0].mq);
        assert_eq!(auto.net_devices[0].vectors, None);
        assert_eq!(auto.net_devices[1].queues, 4);
        assert_eq!(auto.net_devices[1].workers, 1);
        assert!(auto.net_devices[1].mq);

        // smp=1 defaults to 1 pair, mq=false unless mq=on is requested.
        let single = run_config(&[
            "-kernel",
            "Image",
            "-netdev",
            "user,id=n0",
            "-device",
            "virtio-net-pci,netdev=n0",
            "-netdev",
            "user,id=n1",
            "-device",
            "virtio-net-pci,netdev=n1,mq=on,vectors=6",
        ]);
        assert_eq!(
            (single.net_devices[0].queues, single.net_devices[0].mq),
            (1, false)
        );
        assert_eq!(
            (
                single.net_devices[1].queues,
                single.net_devices[1].mq,
                single.net_devices[1].vectors,
            ),
            (1, true, Some(6))
        );

        // Explicit queues/workers/mq=off/vectors=0.
        let custom = run_config(&[
            "-kernel",
            "Image",
            "-smp",
            "8",
            "-netdev",
            "user,id=n0",
            "-device",
            "virtio-net-pci,netdev=n0,queues=6,workers=2,vectors=0",
            "-netdev",
            "user,id=n1",
            "-device",
            "virtio-net-pci,netdev=n1,mq=off",
        ]);
        assert_eq!(
            (
                custom.net_devices[0].queues,
                custom.net_devices[0].workers,
                custom.net_devices[0].mq,
                custom.net_devices[0].vectors,
            ),
            (6, 2, true, Some(0))
        );
        assert_eq!(
            (
                custom.net_devices[1].queues,
                custom.net_devices[1].workers,
                custom.net_devices[1].mq,
            ),
            (1, 1, false)
        );

        // Reject invalid combinations.
        for bad in [
            "virtio-net-pci,netdev=n0,queues=0",
            "virtio-net-pci,netdev=n0,queues=64",
            "virtio-net-pci,netdev=n0,mq=off,queues=2",
            "virtio-net-pci,netdev=n0,queues=2,workers=4",
            "virtio-net-pci,netdev=n0,vectors=129",
            "virtio-net-device,netdev=n0,vectors=4",
        ] {
            let res = args(&[
                "-kernel",
                "Image",
                "-smp",
                "4",
                "-netdev",
                "user,id=n0",
                "-device",
                bad,
            ]);
            assert!(res.is_err(), "expected error for {bad:?}");
        }
        assert!(
            args(&[
                "-kernel",
                "Image",
                "-smp",
                "4",
                "-netdev",
                "tap,id=t0,ifname=tap0",
                "-device",
                "virtio-net-pci,netdev=t0,workers=2",
            ])
            .is_err()
        );
    }
}
