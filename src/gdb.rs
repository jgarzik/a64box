//! A debugging server for GDB's remote serial protocol, as QEMU's `-gdb`.
//!
//! Each vCPU is a thread whose ID is its index plus one. The machine is either
//! running, or halted with the debugger asking questions (all-stop mode). One
//! thread serves the protocol and hears about everything through one channel:
//! what the client sends, and which vCPU trapped.

use crate::cpu::debug::Register;
use crate::debug::{Debugger, Motion, Watch, Watchpoint};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Largest packet body in either direction.
const PACKET_SIZE: usize = 4096;
/// The byte a client sends by itself to halt a running machine.
const INTERRUPT: u8 = 3;

const SIGINT: u8 = 2;
const SIGTRAP: u8 = 5;

/// Error replies. GDB only shows the number, which follows Linux's `errno`.
const BAD_ADDRESS: &str = "E14";
const INVALID: &str = "E22";

enum Event {
    Connected(TcpStream),
    Received(Vec<u8>),
    Disconnected,
    Trapped(usize, Option<Watchpoint>),
    /// The machine is gone. Carries the exit status and where to acknowledge.
    Finished(u8, Sender<()>),
}

/// A running server.
pub struct Server {
    pub debugger: Arc<Debugger>,
    events: Sender<Event>,
}

impl Server {
    /// Listens on `address`, a host and a port. With `halted` the machine
    /// waits for the debugger before its first instruction.
    pub fn start(address: &(String, u16), vcpus: usize, halted: bool) -> io::Result<Self> {
        let listener = TcpListener::bind((address.0.as_str(), address.1))?;
        let (events, inbox) = channel();
        let traps = Mutex::new(events.clone());
        let debugger = Arc::new(Debugger::new(vcpus, halted, move |vcpu, watchpoint| {
            let _ = traps.lock().unwrap().send(Event::Trapped(vcpu, watchpoint));
        }));

        let session = Session {
            debugger: Arc::clone(&debugger),
            client: None,
            decoder: Decoder::default(),
            running: !halted,
            vcpu: 0,
            breakpoints: BTreeSet::new(),
            watchpoints: BTreeSet::new(),
            stop: (SIGTRAP, 0),
            last_reply: Vec::new(),
        };
        let clients = events.clone();
        std::thread::Builder::new()
            .name("a64box-gdb-rx".into())
            .spawn(move || listen(&listener, &clients))?;
        std::thread::Builder::new()
            .name("a64box-gdb".into())
            .spawn(move || session.serve(&inbox))?;
        Ok(Self { debugger, events })
    }

    /// Tells the client that the machine ended.
    pub fn finish(&self, status: u8) {
        self.debugger.finish();
        let (done, wait) = channel();
        if self.events.send(Event::Finished(status, done)).is_ok() {
            // A client that stopped reading must not keep a64box alive.
            let _ = wait.recv_timeout(Duration::from_secs(1));
        }
    }
}

/// Accepts one client at a time and forwards what it sends.
fn listen(listener: &TcpListener, events: &Sender<Event>) {
    for client in listener.incoming() {
        let Ok(mut client) = client else { continue };
        let _ = client.set_nodelay(true);
        let Ok(writer) = client.try_clone() else {
            continue;
        };
        if events.send(Event::Connected(writer)).is_err() {
            return;
        }
        let mut buffer = [0; PACKET_SIZE];
        while let Ok(size @ 1..) = client.read(&mut buffer) {
            if events
                .send(Event::Received(buffer[..size].to_vec()))
                .is_err()
            {
                return;
            }
        }
        if events.send(Event::Disconnected).is_err() {
            return;
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Input {
    Packet(Vec<u8>),
    Interrupt,
    /// A packet with a wrong checksum.
    Damaged,
    /// The client wants the last reply again.
    Repeat,
}

/// Splits the byte stream into packets.
#[derive(Default)]
struct Decoder {
    state: Decoding,
    body: Vec<u8>,
    sum: u8,
}

#[derive(Default)]
enum Decoding {
    #[default]
    Idle,
    Body,
    Escaped,
    Checksum(Option<u8>),
}

impl Decoder {
    fn feed(&mut self, byte: u8) -> Option<Input> {
        match self.state {
            Decoding::Idle => match byte {
                b'$' => {
                    self.body.clear();
                    self.sum = 0;
                    self.state = Decoding::Body;
                }
                INTERRUPT => return Some(Input::Interrupt),
                b'-' => return Some(Input::Repeat),
                _ => (),
            },
            Decoding::Body if byte == b'#' => self.state = Decoding::Checksum(None),
            Decoding::Body | Decoding::Escaped => {
                self.sum = self.sum.wrapping_add(byte);
                let escaped = matches!(self.state, Decoding::Escaped);
                if byte == b'}' && !escaped {
                    self.state = Decoding::Escaped;
                    return None;
                }
                self.state = Decoding::Body;
                // Keep a little more than the limit, for the packet's header.
                if self.body.len() < 2 * PACKET_SIZE {
                    self.body.push(if escaped { byte ^ 0x20 } else { byte });
                }
            }
            Decoding::Checksum(None) => self.state = Decoding::Checksum(Some(byte)),
            Decoding::Checksum(Some(high)) => {
                self.state = Decoding::Idle;
                let good = unhex(&[high, byte]).is_some_and(|sum| sum == [self.sum]);
                return Some(match good {
                    true => Input::Packet(std::mem::take(&mut self.body)),
                    false => Input::Damaged,
                });
            }
        }
        None
    }
}

/// Frames a reply.
fn encode(body: &[u8]) -> Vec<u8> {
    let mut packet = vec![b'$'];
    for &byte in body {
        match byte {
            b'$' | b'#' | b'}' | b'*' => packet.extend([b'}', byte ^ 0x20]),
            _ => packet.push(byte),
        }
    }
    let sum = packet[1..].iter().fold(0u8, |sum, &b| sum.wrapping_add(b));
    packet.extend(format!("#{sum:02x}").bytes());
    packet
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &[u8]) -> Option<Vec<u8>> {
    let digit = |byte: u8| (byte as char).to_digit(16).map(|digit| digit as u8);
    let pairs = text.chunks(2);
    pairs
        .map(|pair| match *pair {
            [high, low] => Some(digit(high)? << 4 | digit(low)?),
            _ => None,
        })
        .collect()
}

fn number(text: &str) -> Option<u64> {
    u64::from_str_radix(text, 16).ok()
}

/// Two hexadecimal numbers with a separator.
fn pair(text: &str, separator: char) -> Option<(u64, u64)> {
    let (first, second) = text.split_once(separator)?;
    Some((number(first)?, number(second)?))
}

/// Which vCPUs a thread ID names. GDB uses 0 for any and -1 for all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Threads {
    All,
    One(usize),
}

fn threads(text: &str) -> Option<Threads> {
    match text {
        "-1" | "0" => Some(Threads::All),
        _ => Some(Threads::One(number(text)?.checked_sub(1)? as usize)),
    }
}

/// Parses the actions after `vCont`. The first one that names a thread counts.
fn motions(actions: &str) -> Option<Vec<(Threads, Motion)>> {
    let actions = actions.strip_prefix(';')?.split(';');
    actions
        .map(|action| {
            let (action, who) = match action.split_once(':') {
                Some((action, who)) => (action, threads(who)?),
                None => (action, Threads::All),
            };
            // The guest has no signals, so one to deliver means nothing.
            let motion = match action.as_bytes().first()? {
                b'c' | b'C' => Motion::Continue,
                b's' | b'S' => Motion::Step,
                _ => return None,
            };
            Some((who, motion))
        })
        .collect()
}

/// Describes the registers in the order of [`Register::from_number`].
fn target_description() -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?><!DOCTYPE target SYSTEM \"gdb-target.dtd\">\
         <target version=\"1.0\"><architecture>aarch64</architecture>\
         <feature name=\"org.gnu.gdb.aarch64.core\">",
    );
    for n in 0..31 {
        xml += &format!("<reg name=\"x{n}\" bitsize=\"64\"/>");
    }
    xml += "<reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\"/>\
            <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\
            <flags id=\"cpsr_flags\" size=\"4\">";
    for (name, first, last) in [
        ("SP", 0, 0),
        ("EL", 2, 3),
        ("F", 6, 6),
        ("I", 7, 7),
        ("A", 8, 8),
        ("D", 9, 9),
        ("IL", 20, 20),
        ("PAN", 22, 22),
        ("V", 28, 28),
        ("C", 29, 29),
        ("Z", 30, 30),
        ("N", 31, 31),
    ] {
        xml += &format!("<field name=\"{name}\" start=\"{first}\" end=\"{last}\"/>");
    }
    xml += "</flags><reg name=\"cpsr\" bitsize=\"32\" type=\"cpsr_flags\"/></feature>\
            <feature name=\"org.gnu.gdb.aarch64.fpu\">";
    // The type that lets users pick a view, such as $v0.d.f[1].
    let views = [
        (
            "d",
            64,
            &[("f", "ieee_double"), ("u", "uint64"), ("s", "int64")][..],
        ),
        (
            "s",
            32,
            &[("f", "ieee_single"), ("u", "uint32"), ("s", "int32")],
        ),
        ("h", 16, &[("u", "uint16"), ("s", "int16")]),
        ("b", 8, &[("u", "uint8"), ("s", "int8")]),
        ("q", 128, &[("u", "uint128"), ("s", "int128")]),
    ];
    for (view, bits, elements) in views {
        for (kind, element) in elements {
            let count = 128 / bits;
            xml += &format!("<vector id=\"{view}{kind}\" type=\"{element}\" count=\"{count}\"/>");
        }
    }
    for (view, _, elements) in views {
        xml += &format!("<union id=\"v{view}\">");
        for (kind, _) in elements {
            xml += &format!("<field name=\"{kind}\" type=\"{view}{kind}\"/>");
        }
        xml += "</union>";
    }
    xml += "<union id=\"aarch64v\">";
    for (view, _, _) in views {
        xml += &format!("<field name=\"{view}\" type=\"v{view}\"/>");
    }
    xml += "</union>";
    for n in 0..32 {
        xml += &format!("<reg name=\"v{n}\" bitsize=\"128\" type=\"aarch64v\"/>");
    }
    xml + "<reg name=\"fpsr\" bitsize=\"32\"/><reg name=\"fpcr\" bitsize=\"32\"/>\
           </feature></target>"
}

struct Session {
    debugger: Arc<Debugger>,
    client: Option<TcpStream>,
    decoder: Decoder,
    running: bool,
    /// The vCPU that register and memory packets mean.
    vcpu: usize,
    breakpoints: BTreeSet<u64>,
    watchpoints: BTreeSet<Watchpoint>,
    /// The signal and the vCPU of the last halt.
    stop: (u8, usize),
    last_reply: Vec<u8>,
}

impl Session {
    fn serve(mut self, inbox: &Receiver<Event>) {
        if !self.running {
            self.debugger.halt();
        }
        for event in inbox {
            match event {
                Event::Connected(client) => {
                    self.client = Some(client);
                    self.decoder = Decoder::default();
                    // The client expects a halted machine, and asks why.
                    self.halt(SIGTRAP, None);
                }
                Event::Received(bytes) => {
                    for byte in bytes {
                        if let Some(input) = self.decoder.feed(byte) {
                            self.handle(input);
                        }
                    }
                }
                // The machine stays as it is, and the next client takes over.
                Event::Disconnected => self.client = None,
                Event::Trapped(vcpu, watchpoint) if self.running => {
                    if self.halt(SIGTRAP, Some(vcpu)) {
                        match watchpoint {
                            Some(watchpoint) => self.reply_watch(&watchpoint),
                            None => self.reply_stop(),
                        }
                    }
                }
                Event::Trapped(..) => (),
                Event::Finished(status, done) => {
                    self.reply(&format!("W{status:02x}"));
                    let _ = done.send(());
                }
            }
        }
    }

    fn handle(&mut self, input: Input) {
        match input {
            Input::Interrupt => {
                if self.running && self.halt(SIGINT, None) {
                    self.reply_stop();
                }
            }
            Input::Damaged => self.send(b"-"),
            Input::Repeat => {
                let reply = std::mem::take(&mut self.last_reply);
                self.send(&reply);
                self.last_reply = reply;
            }
            Input::Packet(packet) => {
                self.send(b"+");
                // A client that talks to a running machine wants it halted.
                if self.running && !self.halt(SIGINT, None) {
                    return;
                }
                if let Some(reply) = self.execute(&packet) {
                    self.reply(&reply);
                }
            }
        }
    }

    fn send(&mut self, bytes: &[u8]) {
        // The receiving thread notices when the client is gone.
        if let Some(client) = &mut self.client {
            let _ = client.write_all(bytes);
        }
    }

    fn reply(&mut self, body: &str) {
        self.last_reply = encode(body.as_bytes());
        let reply = std::mem::take(&mut self.last_reply);
        self.send(&reply);
        self.last_reply = reply;
    }

    fn reply_stop(&mut self) {
        let (signal, vcpu) = self.stop;
        self.reply(&format!("T{signal:02x}thread:{:02x};", vcpu + 1));
    }

    /// Tells which watchpoint stopped the selected vCPU. GDB then steps over
    /// the access by itself and compares the values.
    fn reply_watch(&mut self, watchpoint: &Watchpoint) {
        let (signal, vcpu) = self.stop;
        let kind = match watchpoint.kind {
            Watch::Write => "watch",
            Watch::Read => "rwatch",
            Watch::Any => "awatch",
        };
        let address = watchpoint.address;
        self.reply(&format!(
            "T{signal:02x}thread:{:02x};{kind}:{address:x};",
            vcpu + 1
        ));
    }

    /// Halts the machine and selects the vCPU that caused it. Returns false
    /// when there is no machine any more.
    fn halt(&mut self, signal: u8, cause: Option<usize>) -> bool {
        if !self.debugger.halt() {
            return false;
        }
        self.running = false;
        let halted = self.debugger.halted();
        let preferred = cause.unwrap_or(self.vcpu);
        self.vcpu = match halted.contains(&preferred) {
            true => preferred,
            false => *halted.first().unwrap_or(&0),
        };
        self.stop = (signal, self.vcpu);
        true
    }

    fn resume(&mut self, motion: impl Fn(usize) -> Motion) {
        self.running = true;
        self.debugger.resume(motion);
    }

    fn set_breakpoints(&self) {
        let addresses = self.breakpoints.iter().copied().collect();
        self.debugger.set_breakpoints(addresses);
    }

    fn set_watchpoints(&self) {
        let watchpoints = self.watchpoints.iter().copied().collect();
        self.debugger.set_watchpoints(watchpoints);
    }

    fn clear_traps(&mut self) {
        self.breakpoints.clear();
        self.set_breakpoints();
        self.watchpoints.clear();
        self.set_watchpoints();
    }

    /// Runs one command. `None` sends no reply, because the machine runs or
    /// is gone.
    fn execute(&mut self, packet: &[u8]) -> Option<String> {
        let (&command, body) = packet.split_first()?;
        if command == b'X' {
            return Some(self.write_binary(body).unwrap_or(INVALID.into()));
        }
        // Apart from binary data, the protocol is ASCII.
        let Ok(body) = std::str::from_utf8(body) else {
            return Some(INVALID.into());
        };
        let reply = match command {
            b'?' => {
                // A new client does not know about earlier breakpoints.
                self.clear_traps();
                self.reply_stop();
                return None;
            }
            b'c' | b's' | b'C' | b'S' => return self.move_one(command, body),
            b'k' => {
                self.debugger.kill();
                return None;
            }
            b'D' => {
                self.clear_traps();
                self.reply("OK");
                self.resume(|_| Motion::Continue);
                return None;
            }
            b'g' => self.read_registers(),
            b'G' => self.write_registers(body),
            b'p' => self.read_register(body),
            b'P' => self.write_register(body),
            b'm' => self.read_memory(body),
            b'M' => self.write_hex(body),
            b'Z' | b'z' => self.change_trap(command == b'Z', body),
            b'H' => self.select(body),
            b'T' => threads(body).map(|who| match who {
                Threads::One(vcpu) if self.debugger.halted().contains(&vcpu) => "OK".into(),
                _ => INVALID.into(),
            }),
            b'v' => return self.execute_verbose(body),
            b'q' => self.query(body),
            // An empty reply means that the command is not supported.
            _ => Some(String::new()),
        };
        Some(reply.unwrap_or(INVALID.into()))
    }

    /// The old commands to continue or step, with an optional address.
    fn move_one(&mut self, command: u8, body: &str) -> Option<String> {
        let address = match command {
            b'C' | b'S' => body.split_once(';').map_or("", |(_, address)| address),
            _ => body,
        };
        if !address.is_empty() {
            let Some(pc) = number(address) else {
                return Some(INVALID.into());
            };
            let set_pc = move |cpu: &mut crate::cpu::Cpu| cpu.set_register(Register::Pc, pc.into());
            self.debugger.run_on(self.vcpu, move |cpu, _| set_pc(cpu));
        }
        if command.eq_ignore_ascii_case(&b's') {
            let stepping = self.vcpu;
            self.resume(move |vcpu| match vcpu == stepping {
                true => Motion::Step,
                false => Motion::Continue,
            });
        } else {
            self.resume(|_| Motion::Continue);
        }
        None
    }

    fn execute_verbose(&mut self, body: &str) -> Option<String> {
        if body == "Cont?" {
            return Some("vCont;c;C;s;S".into());
        }
        if let Some(actions) = body.strip_prefix("Cont") {
            let Some(motions) = motions(actions) else {
                return Some(INVALID.into());
            };
            let motion = move |vcpu| {
                let mut motions = motions.iter();
                let found = motions
                    .find(|(who, _)| matches!(who, Threads::All) || *who == Threads::One(vcpu));
                found.map_or(Motion::Stay, |&(_, motion)| motion)
            };
            // Without a vCPU to move, no stop would ever follow.
            let halted = self.debugger.halted();
            if halted.iter().all(|&vcpu| motion(vcpu) == Motion::Stay) {
                return Some(INVALID.into());
            }
            self.resume(motion);
            return None;
        }
        if body.starts_with("Kill") {
            self.reply("OK");
            self.debugger.kill();
            return None;
        }
        Some(String::new())
    }

    fn query(&mut self, body: &str) -> Option<String> {
        let (name, rest) = body.split_once([':', ',']).unwrap_or((body, ""));
        Some(match name {
            "Supported" => {
                format!("PacketSize={PACKET_SIZE:x};qXfer:features:read+;vContSupported+")
            }
            "Attached" => "1".into(),
            "C" => format!("QC{:02x}", self.vcpu + 1),
            "fThreadInfo" => {
                let halted = self.debugger.halted();
                let ids: Vec<_> = halted.iter().map(|id| format!("{:02x}", id + 1)).collect();
                format!("m{}", ids.join(","))
            }
            "sThreadInfo" => "l".into(),
            "ThreadExtraInfo" => match threads(rest)? {
                Threads::One(vcpu) => hex(format!("CPU#{vcpu}").as_bytes()),
                Threads::All => return None,
            },
            "Xfer" => {
                let Some(window) = rest.strip_prefix("features:read:target.xml:") else {
                    return Some(String::new());
                };
                let (offset, size) = pair(window, ',')?;
                let description = target_description();
                let rest = description.get(offset as usize..)?;
                // Leave room for the framing.
                let size = (size as usize).min(PACKET_SIZE - 16);
                match rest.get(..size) {
                    Some(part) if part.len() < rest.len() => format!("m{part}"),
                    _ => format!("l{rest}"),
                }
            }
            _ => String::new(),
        })
    }

    fn select(&mut self, body: &str) -> Option<String> {
        // `Hc` precedes the old commands, which follow the selection too.
        let who = threads(body.strip_prefix(['g', 'c'])?)?;
        if let Threads::One(vcpu) = who {
            let halted = self.debugger.halted();
            self.vcpu = *halted.iter().find(|&&id| id == vcpu)?;
        }
        Some("OK".into())
    }

    fn read_registers(&self) -> Option<String> {
        self.debugger.run_on(self.vcpu, |cpu, _| {
            let registers = (0..Register::COUNT).filter_map(Register::from_number);
            registers
                .map(|register| hex(&cpu.register(register).to_le_bytes()[..register.size()]))
                .collect()
        })
    }

    fn write_registers(&self, body: &str) -> Option<String> {
        let bytes = unhex(body.as_bytes())?;
        let written = self.debugger.run_on(self.vcpu, move |cpu, _| {
            let mut rest = &bytes[..];
            let mut values = Vec::new();
            for register in (0..Register::COUNT).filter_map(Register::from_number) {
                // A client may leave out registers at the end.
                let Some((value, next)) = rest.split_at_checked(register.size()) else {
                    break;
                };
                values.push((register, little_endian(value)));
                rest = next;
            }
            // PSTATE selects the stack pointer that SP means, so it goes first.
            values.sort_by_key(|&(register, _)| register != Register::Pstate);
            values
                .into_iter()
                .try_for_each(|(register, value)| cpu.set_register(register, value))
        });
        written?.map(|()| "OK".into())
    }

    fn read_register(&self, body: &str) -> Option<String> {
        let register = Register::from_number(number(body)? as usize)?;
        let value = self
            .debugger
            .run_on(self.vcpu, move |cpu, _| cpu.register(register))?;
        Some(hex(&value.to_le_bytes()[..register.size()]))
    }

    fn write_register(&self, body: &str) -> Option<String> {
        let (register, value) = body.split_once('=')?;
        let register = Register::from_number(number(register)? as usize)?;
        let value = unhex(value.as_bytes()).filter(|value| value.len() == register.size())?;
        let value = little_endian(&value);
        let written = self
            .debugger
            .run_on(self.vcpu, move |cpu, _| cpu.set_register(register, value));
        written?.map(|()| "OK".into())
    }

    fn read_memory(&self, body: &str) -> Option<String> {
        let (address, size) = pair(body, ',')?;
        // A reply may hold less than the client asked for.
        let size = (size as usize).min(PACKET_SIZE / 2);
        let bytes = self
            .debugger
            .run_on(self.vcpu, move |cpu, _| cpu.debug_read(address, size))?;
        if bytes.is_empty() && size > 0 {
            return Some(BAD_ADDRESS.into());
        }
        Some(hex(&bytes))
    }

    fn write_hex(&self, body: &str) -> Option<String> {
        let (header, data) = body.split_once(':')?;
        self.write_memory(header, unhex(data.as_bytes())?)
    }

    fn write_binary(&self, body: &[u8]) -> Option<String> {
        let colon = body.iter().position(|&byte| byte == b':')?;
        let header = std::str::from_utf8(&body[..colon]).ok()?;
        self.write_memory(header, body[colon + 1..].to_vec())
    }

    fn write_memory(&self, header: &str, bytes: Vec<u8>) -> Option<String> {
        let (address, size) = pair(header, ',')?;
        if size != bytes.len() as u64 {
            return None;
        }
        let written = self
            .debugger
            .run_on(self.vcpu, move |cpu, _| cpu.debug_write(address, &bytes))?;
        Some(if written { "OK" } else { BAD_ADDRESS }.into())
    }

    /// Inserts or removes a breakpoint or a watchpoint.
    fn change_trap(&mut self, insert: bool, body: &str) -> Option<String> {
        let (kind, range) = body.split_once(',')?;
        let (address, length) = pair(range, ',')?;
        let kind = match kind {
            // Software and hardware breakpoints are the same here.
            "0" | "1" => {
                let address = Some(address).filter(|address| address % 4 == 0)?;
                match insert {
                    true => self.breakpoints.insert(address),
                    false => self.breakpoints.remove(&address),
                };
                self.set_breakpoints();
                return Some("OK".into());
            }
            "2" => Watch::Write,
            "3" => Watch::Read,
            "4" => Watch::Any,
            _ => return Some(String::new()),
        };
        let watchpoint = Watchpoint {
            kind,
            address,
            length: Some(length).filter(|&length| length > 0)?,
        };
        match insert {
            true => self.watchpoints.insert(watchpoint),
            false => self.watchpoints.remove(&watchpoint),
        };
        self.set_watchpoints();
        Some("OK".into())
    }
}

fn little_endian(bytes: &[u8]) -> u128 {
    let bytes = bytes.iter().rev();
    bytes.fold(0, |value, &byte| value << 8 | byte as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(bytes: &[u8]) -> Vec<Input> {
        let mut decoder = Decoder::default();
        bytes.iter().filter_map(|&b| decoder.feed(b)).collect()
    }

    #[test]
    fn packets() {
        assert_eq!(encode(b"OK"), b"$OK#9a");
        let binary = b"X0,4:}$#*\x03-";
        let mut stream = b"+".to_vec();
        stream.extend(encode(binary));
        stream.extend(b"\x03$g#00-$g#67");
        let expected = [
            Input::Packet(binary.to_vec()),
            Input::Interrupt,
            Input::Damaged,
            Input::Repeat,
            Input::Packet(b"g".to_vec()),
        ];
        assert_eq!(decode(&stream), expected);
        // An endless packet does not take endless memory, and fails.
        let mut decoder = Decoder::default();
        decoder.feed(b'$');
        for _ in 0..10 * PACKET_SIZE {
            assert_eq!(decoder.feed(b'a'), None);
        }
        assert!(decoder.body.len() <= 2 * PACKET_SIZE);
    }

    #[test]
    fn numbers() {
        assert_eq!(unhex(b"00fF"), Some(vec![0, 255]));
        assert_eq!(unhex(b"0"), None);
        assert_eq!(unhex(b"0g"), None);
        assert_eq!(
            pair("ffff800008000000,40", ','),
            Some((0xffff_8000_0800_0000, 64))
        );
        assert_eq!(little_endian(&[1, 2, 3]), 0x03_0201);
        assert_eq!(threads("-1"), Some(Threads::All));
        assert_eq!(threads("0a"), Some(Threads::One(9)));
        assert_eq!(threads("x"), None);
    }

    #[test]
    fn the_first_matching_action_counts() {
        let one = Threads::One(1);
        let expected = vec![(one, Motion::Step), (Threads::All, Motion::Continue)];
        assert_eq!(motions(";s:2;c"), Some(expected.clone()));
        assert_eq!(motions(";S05:2;C05:-1"), Some(expected));
        assert_eq!(motions(";t:1"), None);
        assert_eq!(motions(""), None);
    }

    #[test]
    fn describes_every_register() {
        let xml = target_description();
        assert_eq!(xml.matches("<reg ").count(), Register::COUNT);
        for tag in ["feature", "union", "flags", "target"] {
            let opened = xml.matches(&format!("<{tag} ")).count();
            assert_eq!(xml.matches(&format!("</{tag}>")).count(), opened, "{tag}");
        }
        assert!(Register::from_number(Register::COUNT).is_none());
    }
}
