//! armemu: a full-system AArch64 emulator for x86-64 Linux.

mod board;
mod cli;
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

use board::{Board, Devices, RAM_BASE, Topology};
use cli::{Action, Config, Drive, DriveFormat, NetdevSpec, Transport};
use cpu::Stop;
use dev::{
    VirtioDev,
    net_tap::TapBackend,
    net_user::UserNet,
    virtio::VirtioBlock,
    virtio_net::{NetBackend, VirtioNet},
    virtio_rng::VirtioRng,
};
use std::error::Error;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, Weak};

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("armemu requires x86-64 Linux");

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

fn open_devices(config: &Config) -> Result<Devices, Box<dyn Error>> {
    let mut devices = Devices::default();
    let mut attach = |transport, device| match transport {
        Transport::Mmio => devices.mmio.push(device),
        Transport::Pci(slot) => devices.pci.push((slot, device)),
    };
    for drive in &config.drives {
        attach(drive.transport, VirtioDev::Block(open_drive(drive)?));
    }
    for net_dev in &config.net_devices {
        let mut netdevs = config.netdevs.iter();
        let spec = netdevs
            .find(|netdev| netdev.id() == net_dev.netdev)
            .expect("validated netdev id");
        let device = open_net(spec, net_dev.mac)?;
        attach(net_dev.transport, VirtioDev::Net(device));
    }
    for &transport in &config.rngs {
        attach(transport, VirtioDev::Rng(VirtioRng::default()));
    }
    Ok(devices)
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
        let devices = open_devices(&config)?;
        let (entry, tree) = loader::load(
            &ram,
            &config.kernel,
            config.initrd.as_deref(),
            &config.cmdline,
            &Topology {
                vcpus: config.smp,
                gic: config.gic,
                virtio: devices.mmio.len(),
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
    let result = match cli::parse(std::env::args_os().skip(1)) {
        Ok(Action::Run(config)) => run(*config),
        Ok(Action::Help) => {
            println!("{}", cli::USAGE);
            Ok(())
        }
        Ok(Action::Version) => {
            println!("{}", cli::VERSION);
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
