//! The debugging server. `tools/check-gdb` compares it with QEMU's.

use super::common::{Asm, TempDir, unused_address};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Where the kernel's first instruction after its header is.
const ENTRY: u64 = 0x4000_0040;
const PC: usize = 32;

struct Guest {
    child: Child,
    address: String,
    _dir: TempDir,
}

impl Guest {
    /// Boots `code`, halted before its first instruction.
    fn boot(name: &str, code: Asm, options: &[&str]) -> Self {
        Self::boot_in_mode(name, code, options, "")
    }

    /// The same with a value for `A64BOX_DEBUG`.
    fn boot_in_mode(name: &str, code: Asm, options: &[&str], mode: &str) -> Self {
        let dir = TempDir::new(name);
        let kernel = dir.write("guest.img", &code.build());
        let address = unused_address();
        let child = Command::new(env!("CARGO_BIN_EXE_a64box"))
            .args(["-m", "128", "-S", "-gdb", &format!("tcp:{address}")])
            .args(options)
            .arg("-kernel")
            .arg(kernel)
            .env_remove("A64BOX_STATS")
            .env("A64BOX_DEBUG", mode)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        Self {
            child,
            address,
            _dir: dir,
        }
    }

    fn connect(&self) -> Client {
        let deadline = Instant::now() + Duration::from_secs(10);
        let stream = loop {
            match TcpStream::connect(&self.address) {
                Ok(stream) => break stream,
                Err(error) if error.kind() == ErrorKind::ConnectionRefused => {
                    assert!(Instant::now() < deadline, "no debugging server");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("{error}"),
            }
        };
        let limit = Some(Duration::from_secs(20));
        stream.set_read_timeout(limit).unwrap();
        stream.set_nodelay(true).unwrap();
        Client {
            input: BufReader::new(stream.try_clone().unwrap()),
            output: stream,
        }
    }

    /// Waits for a clean exit and returns the console output.
    fn finish(mut self) -> String {
        let deadline = Instant::now() + Duration::from_secs(20);
        while self.child.try_wait().unwrap().is_none() {
            assert!(Instant::now() < deadline, "the guest did not end");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(self.child.wait().unwrap().success());
        let mut text = String::new();
        let console = self.child.stdout.as_mut().unwrap();
        console.read_to_string(&mut text).unwrap();
        text
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Client {
    input: BufReader<TcpStream>,
    output: TcpStream,
}

impl Client {
    fn send(&mut self, body: &str) {
        let sum = body.bytes().fold(0u8, |sum, byte| sum.wrapping_add(byte));
        let packet = format!("${body}#{sum:02x}");
        self.output.write_all(packet.as_bytes()).unwrap();
    }

    fn receive(&mut self) -> String {
        let mut body = Vec::new();
        self.input.read_until(b'$', &mut body).unwrap();
        body.clear();
        self.input.read_until(b'#', &mut body).unwrap();
        assert_eq!(body.pop(), Some(b'#'), "the server hung up");
        self.input.read_exact(&mut [0; 2]).unwrap();
        self.output.write_all(b"+").unwrap();
        String::from_utf8(body).unwrap()
    }

    fn ask(&mut self, body: &str) -> String {
        self.send(body);
        self.receive()
    }

    fn interrupt(&mut self) -> String {
        self.output.write_all(b"\x03").unwrap();
        self.receive()
    }

    fn register(&mut self, number: usize) -> u64 {
        let text = self.ask(&format!("p{number:x}"));
        u64::from_str_radix(&text, 16).unwrap().swap_bytes()
    }
}

/// Counts in x9 for ever, through WFI if asked.
fn counter(wfi: bool) -> Asm {
    let mut a = Asm::new();
    a.mov_imm64(9, 0);
    a.add_imm(9, 9, 1);
    if wfi {
        a.emit(0xd503_207f);
    }
    a.b_rel(if wfi { -2 } else { -1 });
    a
}

#[test]
fn a_halted_machine_waits_and_a_step_passes_wfi() {
    let guest = Guest::boot("gdb-wfi", counter(true), &[]);
    let mut gdb = guest.connect();
    assert_eq!(gdb.ask("?"), "T05thread:01;");
    assert_eq!(gdb.register(PC), 0x4000_0000);
    for pc in [0, 4, 8, 12, 4, 8].map(|offset| ENTRY + offset) {
        assert_eq!(gdb.ask("vCont;s:1"), "T05thread:01;");
        assert_eq!(gdb.register(PC), pc);
    }
    assert_eq!(gdb.register(9), 2);

    // An idle vCPU also halts at once, past the WFI that it sleeps in.
    gdb.send("c");
    std::thread::sleep(Duration::from_millis(50));
    let asked = Instant::now();
    assert_eq!(gdb.interrupt(), "T02thread:01;");
    assert!(asked.elapsed() < Duration::from_secs(5));
    assert_eq!(gdb.register(PC), ENTRY + 12);

    assert_eq!(gdb.ask("M30000000000,4:00000000"), "E14");
    // A read ends with the memory, and never touches a device.
    assert_eq!(gdb.ask("m47fffffe,4").len(), 4);
    assert_eq!(gdb.ask("m9000000,4"), "E14");
    assert_eq!(gdb.ask("P21=00000000").len(), 2);
    assert_eq!(gdb.ask("P21=0f000000"), "E22");
    gdb.send("k");
    guest.finish();
}

#[test]
fn guest_time_stands_still_while_halted() {
    let mut a = Asm::new();
    a.emit(0xd53b_e049); // mrs x9, cntvct_el0
    a.b_rel(-1);
    let guest = Guest::boot("gdb-clock", a, &[]);
    let mut gdb = guest.connect();
    let mut step_to_time = || {
        gdb.ask("vCont;s:1");
        gdb.ask("vCont;s:1");
        gdb.register(9)
    };
    step_to_time();
    let before = step_to_time();
    std::thread::sleep(Duration::from_millis(400));
    let after = step_to_time();
    assert!(after > before);
    let milliseconds = (after - before) / 62_500;
    assert!(milliseconds < 300, "{milliseconds} ms passed");
}

#[test]
fn breakpoints_outlive_the_client_but_not_a_detach() {
    let mut a = Asm::new();
    a.mov_imm64(9, 0);
    a.print_str(b"ran\n");
    a.psci_power_off();
    let guest = Guest::boot("gdb-detach", a, &[]);

    let mut first = guest.connect();
    assert_eq!(first.ask(&format!("Z1,{ENTRY:x},4")), "OK");
    assert_eq!(first.ask("c"), "T05thread:01;");
    drop(first);

    // The machine stays halted for the next client, even at a breakpoint.
    let mut second = guest.connect();
    assert_eq!(second.register(PC), ENTRY);
    assert_eq!(second.ask("vCont;s:1"), "T05thread:01;");
    assert_eq!(second.register(PC), ENTRY + 4);
    assert_eq!(second.ask("D"), "OK");
    assert_eq!(guest.finish(), "ran\n");
}

/// Boots vCPUs 1 to 3 into the loop that vCPU 0 enters last.
fn smp_counter() -> (Asm, u64) {
    let mut a = Asm::new();
    let mut entries = Vec::new();
    for vcpu in 1..4 {
        a.mov_imm64(0, 0xc400_0003); // CPU_ON
        a.mov_imm64(1, vcpu);
        entries.push(a.pos());
        a.emit(0);
        a.mov_imm64(3, 0);
        a.hvc0();
    }
    let target = a.pos();
    for entry in entries {
        // adr x2, target
        let distance = 4 * (target - entry) as u32;
        a.patch(entry, 0x1000_0002 | (distance >> 2) << 5);
    }
    a.mov_imm64(9, 0);
    let top = a.pos();
    a.add_imm(9, 9, 1);
    a.add_imm(10, 9, 1);
    a.b_rel(-2);
    (a, 0x4000_0000 + 4 * top as u64)
}

#[test]
fn four_vcpus_halt_step_and_trap_together() {
    for mode in ["nojit", "t1-sync", "jit-sync", ""] {
        let (code, top) = smp_counter();
        let guest = Guest::boot_in_mode("gdb-smp", code, &["-smp", "4"], mode);
        let mut gdb = guest.connect();
        gdb.send("c");
        std::thread::sleep(Duration::from_millis(100));
        assert!(gdb.interrupt().starts_with("T02"));
        assert_eq!(gdb.ask("qfThreadInfo"), "m01,02,03,04");

        for _ in 0..20 {
            assert_eq!(gdb.ask(&format!("Z0,{top:x},4")), "OK");
            let stop = gdb.ask("vCont;c");
            assert!(stop.starts_with("T05thread:0"), "{mode}: {stop}");
            assert_eq!(gdb.register(PC), top, "{mode}");
            assert_eq!(gdb.ask(&format!("z0,{top:x},4")), "OK");

            // One vCPU steps while the others run, then again alone.
            let thread = &stop[10..12];
            let counted = gdb.register(9);
            let only = format!("T05thread:{thread};");
            assert_eq!(gdb.ask(&format!("vCont;s:{thread};c")), only, "{mode}");
            assert_eq!(gdb.register(PC), top + 4, "{mode}");
            assert_eq!(gdb.ask(&format!("vCont;s:{thread}")), only, "{mode}");
            assert_eq!(gdb.register(10), counted + 2, "{mode}");

            gdb.send("vCont;c");
            std::thread::sleep(Duration::from_millis(1));
            assert!(gdb.interrupt().starts_with("T02"), "{mode}");
        }
        assert_eq!(gdb.ask("vKill;1"), "OK");
        guest.finish();
    }
}

#[test]
fn restoring_all_registers_keeps_the_other_stack_pointer() {
    const SP: usize = 31;
    let mut a = Asm::new();
    a.emit(0xd538_4109); // mrs x9, sp_el0
    a.b_rel(-1);
    let guest = Guest::boot("gdb-sp", a, &[]);
    let mut gdb = guest.connect();
    assert_eq!(gdb.ask("vCont;s:1"), "T05thread:01;");
    assert_eq!(gdb.ask("P1f=0030000000000000"), "OK");
    let kernel = gdb.ask("g");
    // EL1t uses SP_EL0.
    assert_eq!(gdb.ask("P21=c4030000"), "OK");
    assert_eq!(gdb.ask("P1f=0020000000000000"), "OK");
    assert_eq!(gdb.ask(&format!("G{kernel}")), "OK");
    assert_eq!(gdb.register(SP), 0x3000);
    assert_eq!(gdb.ask("vCont;s:1"), "T05thread:01;");
    assert_eq!(gdb.register(9), 0x2000);
}

#[test]
fn a_vcpu_that_ends_its_step_by_stopping_is_reported() {
    const PSCI_OFF: u32 = 0x8400_0002;
    const PSCI_RESET: u32 = 0x8400_0009;
    const RESET_PC: u64 = 0x4000_0000;

    // The second vCPU makes the PSCI call that the debugger puts in x0.
    let mut a = Asm::new();
    a.mov_imm64(0, 0xc400_0003); // CPU_ON
    a.mov_imm64(1, 1);
    a.emit(0x1000_0082); // adr x2, call
    a.mov_imm64(3, 0);
    a.hvc0();
    a.b_rel(0);
    let call = 0x4000_0000 + 4 * a.pos() as u64;
    a.hvc0();
    a.b_rel(-1);
    let guest = Guest::boot("gdb-psci", a, &["-smp", "2"]);
    let mut gdb = guest.connect();
    let mut call_from_second = |function: u32, motion: &str, stop_at: Option<u64>| {
        assert_eq!(gdb.ask(&format!("Z0,{call:x},4")), "OK");
        assert_eq!(gdb.ask("vCont;c"), "T05thread:02;");
        assert_eq!(gdb.register(PC), call);
        assert_eq!(gdb.ask(&format!("z0,{call:x},4")), "OK");
        let function = u64::from(function).swap_bytes();
        assert_eq!(gdb.ask(&format!("P0={function:016x}")), "OK");
        if let Some(pc) = stop_at {
            assert_eq!(gdb.ask(&format!("Z0,{pc:x},4")), "OK");
        }
        let stop = gdb.ask(motion);
        if let Some(pc) = stop_at {
            assert_eq!(gdb.ask(&format!("z0,{pc:x},4")), "OK");
        }
        (stop, gdb.register(PC), gdb.ask("qfThreadInfo"))
    };

    // A reset leaves the first vCPU, at the first instruction.
    let first = |pc| ("T05thread:01;".to_string(), pc, "m01".to_string());
    for motion in ["vCont;s:2", "vCont;s:2;c"] {
        let stopped = call_from_second(PSCI_RESET, motion, None);
        assert_eq!(stopped, first(RESET_PC), "{motion}");
    }
    // Holding the other vCPU does not hold the machine after the reset.
    let stopped = call_from_second(PSCI_RESET, "vCont;c:2", Some(ENTRY));
    assert_eq!(stopped, first(ENTRY));

    let (stop, _, threads) = call_from_second(PSCI_OFF, "vCont;s:2", None);
    assert_eq!((stop.as_str(), threads.as_str()), ("T05thread:01;", "m01"));
    assert_eq!(gdb.ask("vKill;1"), "OK");
    guest.finish();
}

#[test]
fn a_watchpoint_stops_the_vcpu_that_accesses() {
    const WATCHED: u64 = 0x4100_0000;
    for mode in ["nojit", "t1-sync", "jit-sync", ""] {
        // The first vCPU reads next to the word that the second one counts in.
        let mut a = Asm::new();
        a.mov_imm64(0, 0xc400_0003); // CPU_ON
        a.mov_imm64(1, 1);
        a.emit(0x1000_0002); // adr x2, .
        a.add_imm(2, 2, 32); // to the second loop
        a.mov_imm64(3, 0);
        a.hvc0();
        a.mov_imm64(1, WATCHED);
        a.emit(0xf940_0422); // ldr x2, [x1, #8]
        a.b_rel(-1);
        a.mov_imm64(1, WATCHED);
        a.add_imm(9, 9, 1);
        let store = 0x4000_0000 + 4 * a.pos() as u64;
        a.emit(0xf900_0029); // str x9, [x1]
        a.b_rel(-2);
        let guest = Guest::boot_in_mode("gdb-watch", a, &["-smp", "2"], mode);
        let mut gdb = guest.connect();
        gdb.send("vCont;c");
        std::thread::sleep(Duration::from_millis(50));
        assert!(gdb.interrupt().starts_with("T02"));

        let watch = format!("2,{WATCHED:x},8");
        let hit = format!("T05thread:02;watch:{WATCHED:x};");
        let word = |gdb: &mut Client| {
            let bytes = gdb.ask(&format!("m{WATCHED:x},8"));
            u64::from_str_radix(&bytes, 16).unwrap().swap_bytes()
        };
        for _ in 0..20 {
            assert_eq!(gdb.ask(&format!("Z{watch}")), "OK");
            assert_eq!(gdb.ask("vCont;c"), hit, "{mode}");
            assert_eq!(gdb.register(PC), store, "{mode}");
            let count = gdb.register(9);
            assert_eq!(word(&mut gdb), count - 1, "{mode}");
            assert_eq!(gdb.ask(&format!("z{watch}")), "OK");
            assert_eq!(gdb.ask("vCont;s:2"), "T05thread:02;", "{mode}");
            assert_eq!(word(&mut gdb), count, "{mode}");
        }
        // A read does not stop for a write watchpoint, nor one without bytes.
        assert_eq!(gdb.ask(&format!("Z2,{:x},8", WATCHED + 8)), "OK");
        assert_eq!(gdb.ask(&format!("Z2,{WATCHED:x},0")), "E22");
        gdb.send("vCont;c");
        std::thread::sleep(Duration::from_millis(5));
        assert!(gdb.interrupt().starts_with("T02"), "{mode}");
        // Detaching removes them all, so the count goes on until the next
        // connection halts the machine.
        let before = word(&mut gdb);
        assert_eq!(gdb.ask(&format!("Z4,{WATCHED:x},10")), "OK");
        assert_eq!(gdb.ask("D"), "OK");
        drop(gdb);
        std::thread::sleep(Duration::from_millis(20));
        assert!(word(&mut guest.connect()) > before + 1, "{mode}");
    }
}

#[test]
fn a_store_exclusive_succeeds_after_its_watchpoint() {
    const WATCHED: u64 = 0x4100_0000;
    for mode in ["nojit", "t1-sync", "jit-sync", ""] {
        let mut a = Asm::new();
        a.mov_imm64(1, WATCHED);
        a.emit(0xc85f_7c20); // ldxr x0, [x1]
        a.add_imm(0, 0, 1);
        let store = 0x4000_0000 + 4 * a.pos() as u64;
        a.emit(0xc802_7c20); // stxr w2, x0, [x1]
        a.b_rel(-3);
        let guest = Guest::boot_in_mode("gdb-exclusive", a, &[], mode);
        let mut gdb = guest.connect();
        let watch = format!("2,{WATCHED:x},8");
        let hit = format!("T05thread:01;watch:{WATCHED:x};");
        let mut last = 0;
        for round in 0..20 {
            assert_eq!(gdb.ask(&format!("Z{watch}")), "OK");
            assert_eq!(gdb.ask("vCont;c"), hit, "{mode} {round}");
            assert_eq!(gdb.register(PC), store, "{mode} {round}");
            let count = gdb.register(0);
            assert!(count > last, "{mode} {round}");
            // GDB removes the watchpoint and steps. The store must succeed, or
            // a guest that retries never gets past it.
            assert_eq!(gdb.ask(&format!("z{watch}")), "OK");
            assert_eq!(gdb.ask("vCont;s:1"), "T05thread:01;", "{mode} {round}");
            assert_eq!(gdb.register(2), 0, "{mode} {round}");
            let bytes = gdb.ask(&format!("m{WATCHED:x},8"));
            let stored = u64::from_str_radix(&bytes, 16).unwrap().swap_bytes();
            assert_eq!(stored, count, "{mode} {round}");
            last = count;
            // Let the guest run freely, so that it also gets to compiled code.
            if round % 5 == 4 {
                gdb.send("vCont;c");
                std::thread::sleep(Duration::from_millis(10));
                assert!(gdb.interrupt().starts_with("T02"), "{mode} {round}");
            }
        }
    }
}

#[test]
fn a_busy_port_is_an_error() {
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("tcp::{}", taken.local_addr().unwrap().port());
    let dir = TempDir::new("gdb-port");
    let kernel = dir.write("guest.img", &counter(false).build());
    let kernel = kernel.to_str().unwrap();
    let output = super::common::a64box(&["-gdb", &address, "-kernel", kernel]);
    assert!(!output.status.success());
    let errors = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(errors.contains("debugger at 127.0.0.1"), "{errors}");
}

#[test]
fn malformed_packets_get_an_answer() {
    let guest = Guest::boot("gdb-malformed", counter(false), &[]);
    let mut gdb = guest.connect();
    for packet in [
        "p",
        "p44",
        "pfffffffffffffffff",
        "P",
        "P0=",
        "P0=00",
        "Pzz=00",
        "G0",
        "Gzz",
        "m",
        "m,",
        "m0",
        "mx,4",
        "M0,4",
        "M0,4:00",
        "M0,1:0",
        "X0",
        "X0,9:abc",
        "Z0",
        "Z0,2,4",
        "Z0,zz,4",
        "H",
        "Hg9",
        "Hx1",
        "T",
        "T0",
        "T9",
        "vCont",
        "vCont;",
        "vCont;x",
        "vCont;c:9",
        "vCont;s:zz",
        "qThreadExtraInfo,0",
        "Z2,0",
        "Z3,0,0",
        "Z4,x,1",
        "qXfer:features:read:target.xml:zz,1",
        "qXfer:features:read:target.xml:ffffff,1",
    ] {
        let reply = gdb.ask(packet);
        assert!(reply.starts_with('E'), "{packet}: {reply}");
    }
    for packet in [
        "!",
        "_",
        "vFile:open",
        "qRcmd,00",
        "Z5,0,4",
        "qXfer:memory-map:read::0,9",
    ] {
        assert_eq!(gdb.ask(packet), "", "{packet}");
    }
    // A bad checksum asks for the packet again.
    gdb.output.write_all(b"$g#00").unwrap();
    let mut answer = [0; 1];
    gdb.input.read_exact(&mut answer).unwrap();
    while answer == *b"+" {
        gdb.input.read_exact(&mut answer).unwrap();
    }
    assert_eq!(answer, *b"-");
    assert_eq!(gdb.ask("m4000000000000000,ffffffffffffffff"), "E14");
    assert_eq!(gdb.ask("?"), "T05thread:01;");
}
