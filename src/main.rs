//! a64box: a full-system AArch64 emulator for x86-64 Linux.

#![deny(unsafe_code)]

mod board;
mod cli;
#[expect(unsafe_code)]
mod console;
mod cpu;
mod debug;
mod dev;
mod fdt;
#[cfg(test)]
mod fuzz_tests;
mod gdb;
#[expect(unsafe_code)]
mod host;
#[expect(unsafe_code)]
mod io_uring;
#[expect(unsafe_code)]
mod loader;
#[expect(unsafe_code)]
mod ram;

use board::{Board, Devices, RAM_BASE, ROM_BASE, ROM_SIZE, Topology};
use cli::{Action, Boot, Config, Drive, DriveFormat, NetdevSpec, Transport};
use cpu::Stop;
use dev::{
    VirtioDev,
    net_tap::TapBackend,
    net_user::UserNet,
    pflash::Pflash,
    virtio::VirtioBlock,
    virtio_net::{NetBackend, VirtioNet},
    virtio_rng::VirtioRng,
};
use std::error::Error;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, Weak};

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("a64box requires x86-64 Linux");

fn open_net(spec: &NetdevSpec, net_dev: &cli::NetDeviceSpec) -> Result<VirtioNet, Box<dyn Error>> {
    let backend = match spec {
        NetdevSpec::User { forwards, .. } => NetBackend::User(Box::new(UserNet::new_sharded(
            net_dev.mac,
            forwards,
            net_dev.workers,
        )?)),
        NetdevSpec::TapIf { ifname, .. } => NetBackend::Tap(TapBackend::open_ifname(ifname)?),
        NetdevSpec::TapFd { fd, .. } => NetBackend::Tap(TapBackend::from_existing_fd(*fd)?),
    };
    let mut net = VirtioNet::with_queues(
        net_dev.mac,
        backend,
        net_dev.queues,
        net_dev.workers,
        net_dev.mq,
    );
    if let Some(vectors) = net_dev.vectors {
        net.set_pci_vectors(vectors);
    }
    Ok(net)
}

fn open_drive(drive: &Drive) -> Result<VirtioBlock, Box<dyn Error>> {
    match drive.format {
        DriveFormat::Raw => {
            let file = std::fs::File::options()
                .read(true)
                .write(!drive.read_only)
                .open(&drive.path)
                .map_err(|e| format!("{}: {e}", drive.path.display()))?;
            Ok(VirtioBlock::with_queues(
                file,
                drive.read_only,
                drive.queues,
                drive.workers,
            )?)
        }
        DriveFormat::Qcow2 => {
            let disk = dev::qcow2::Qcow2Disk::open(&drive.path, drive.read_only)
                .map_err(|e| format!("{}: {e}", drive.path.display()))?;
            Ok(VirtioBlock::from_backend_with_queues(
                Box::new(disk),
                drive.read_only,
                drive.queues,
                drive.workers,
            ))
        }
    }
}

/// The flash bank for firmware variables, when the machine has firmware.
fn open_flash(boot: &Boot) -> Result<Option<Pflash>, Box<dyn Error>> {
    let drive = match boot {
        Boot::Kernel { .. } => return Ok(None),
        Boot::Firmware {
            variables: None, ..
        } => return Ok(Some(Pflash::blank())),
        Boot::Firmware {
            variables: Some(drive),
            ..
        } => drive,
    };
    let flash = std::fs::File::options()
        .read(true)
        .write(!drive.read_only)
        .open(&drive.path)
        .and_then(|file| Pflash::open(file, drive.read_only))
        .map_err(|error| format!("{}: {error}", drive.path.display()))?;
    Ok(Some(flash))
}

fn open_devices(config: &Config) -> Result<Devices, Box<dyn Error>> {
    let mut devices = Devices::default();
    let mut attach = |transport, device| match transport {
        Transport::Mmio => devices.mmio.push(device),
        Transport::Pci(slot) => devices.pci.push((slot, device)),
    };
    for drive in &config.drives {
        let mut dev = VirtioDev::Block(open_drive(drive)?);
        dev.set_ring_features(drive.ring_features);
        attach(drive.transport, dev);
    }
    for net_dev in &config.net_devices {
        let mut netdevs = config.netdevs.iter();
        let spec = netdevs
            .find(|netdev| netdev.id() == net_dev.netdev)
            .expect("validated netdev id");
        let mut dev = VirtioDev::Net(open_net(spec, net_dev)?);
        dev.set_ring_features(net_dev.ring_features);
        attach(net_dev.transport, dev);
    }
    for rng_dev in &config.rngs {
        let mut dev = VirtioDev::Rng(VirtioRng::default());
        dev.set_ring_features(rng_dev.ring_features);
        attach(rng_dev.transport, dev);
    }
    Ok(devices)
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    let start = |address: &(String, u16)| {
        let (host, port) = address;
        gdb::Server::start(address, config.smp, config.halted)
            .map_err(|error| format!("debugger at {host}:{port}: {error}"))
    };
    let server = config.gdb.as_ref().map(start).transpose()?;
    let result = run_machines(&config, server.as_ref());
    if let Some(server) = server {
        server.finish(result.is_err().into());
    }
    result
}

/// Runs the machine, and another one after each reset.
fn run_machines(config: &Config, server: Option<&gdb::Server>) -> Result<(), Box<dyn Error>> {
    cpu::jit::init_debug_from_env()?;
    if config.kvm && cpu::jit::debug_flags().jit_mode == cpu::jit::JitMode::Off {
        return Err("-accel kvm requires the JIT".into());
    }
    let stats_file = if let Some(path) = std::env::var_os("A64BOX_STATS") {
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

    let mut flash = open_flash(&config.boot)?;
    let rom_size = match &config.boot {
        Boot::Kernel { .. } => 0,
        Boot::Firmware { .. } => ROM_SIZE as usize,
    };

    loop {
        let ram_size = (config.mib << 20) as usize;
        let ram = ram::Ram::with_rom(RAM_BASE, ram_size, ROM_BASE, rom_size)?;
        let ram = Arc::new(ram);
        let accelerators = if config.kvm {
            cpu::kvm::create(ram.clone(), config.smp)
                .map_err(|e| format!("KVM initialization (/dev/kvm): {e}"))?
        } else {
            Vec::new()
        };
        let mut devices = open_devices(config)?;
        devices.flash = flash.take();
        let topology = Topology {
            vcpus: config.smp,
            gic: config.gic,
            virtio: devices.mmio.len(),
            firmware: devices.flash.is_some(),
        };
        let (entry, tree) = match &config.boot {
            Boot::Kernel {
                kernel,
                initrd,
                cmdline,
            } => loader::load(&ram, kernel, initrd.as_deref(), cmdline, &topology)?,
            Boot::Firmware { code, .. } => {
                loader::load_firmware(&ram, code, &topology)?;
                (ROM_BASE, 0)
            }
        };
        let stats = stats_file
            .as_ref()
            .map(|f| f.try_clone().map(|c| cpu::Stats::new(Box::new(c))))
            .transpose()?;
        let board = Arc::new(Board::with_devices(
            Arc::clone(&ram),
            config.gic,
            config.smp,
            devices,
        ));
        board.start_io_workers();
        *wake_board.lock().unwrap() = Arc::downgrade(&board);
        board.attach_console(console_input.take(), Arc::clone(&quit_flag));
        if let Some(gdb::Server { debugger, .. }) = server {
            board.attach_debugger(Arc::clone(debugger));
            debugger.attach(Arc::clone(&board));
        }
        let (stop, instructions) =
            cpu::run_machine(&board, entry, tree, config.cpu, stats, accelerators);
        if let Some(gdb::Server { debugger, .. }) = server {
            debugger.detach();
        }
        board.poll();
        console_input = board.detach_console_input();
        flash = board.detach_flash();
        if let Some(flash) = &mut flash {
            flash.reset();
        }
        *wake_board.lock().unwrap() = Weak::new();
        // Join all I/O workers while main still holds its `Arc<Board>` so no
        // worker inside an interrupt sink can drop the last `Arc<Board>` on
        // its own thread, then drop `board` (flushing QCOW2 metadata and
        // closing hostfwd sockets) before deciding whether to reboot.
        board.stop_io_workers();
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
        Ok(Action::DumpDtb {
            path,
            ram,
            topology,
            boot,
        }) => loader::dump_dtb(&path, ram, &topology, boot.as_ref()),
        Ok(Action::Print(text)) => {
            println!("{text}");
            Ok(())
        }
        Err(message) => Err(message.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("a64box: {error}");
            ExitCode::FAILURE
        }
    }
}
