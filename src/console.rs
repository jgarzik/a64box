//! The host side of the serial console: stdin to the guest.
//!
//! On a terminal, stdin switches to raw mode so the guest sees every key,
//! Ctrl-C included, and does its own echo and line editing. As in QEMU's
//! `-nographic` mode, Ctrl-A is the escape key: Ctrl-A x leaves armemu and
//! Ctrl-A Ctrl-A sends one Ctrl-A. Piped input passes through untouched.

use crate::io_uring::IoRing;
use std::io::ErrorKind;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TrySendError, sync_channel};
use std::sync::{Arc, OnceLock};

const ESCAPE: u8 = 1;

/// What one input byte asks for.
#[derive(Debug, PartialEq, Eq)]
enum Key {
    Send(u8),
    Nothing,
    Quit,
}

/// Decoder for the Ctrl-A escape sequences.
#[derive(Default)]
struct Escape {
    armed: bool,
}

impl Escape {
    fn feed(&mut self, byte: u8) -> Key {
        if std::mem::take(&mut self.armed) {
            return match byte {
                b'x' | b'X' => Key::Quit,
                ESCAPE => Key::Send(ESCAPE),
                _ => Key::Nothing,
            };
        }
        self.armed = byte == ESCAPE;
        if self.armed {
            Key::Nothing
        } else {
            Key::Send(byte)
        }
    }
}

/// Terminal settings to put back when the process ends.
static SAVED: OnceLock<libc::termios> = OnceLock::new();

extern "C" fn restore() {
    if let Some(saved) = SAVED.get() {
        // SAFETY: `saved` is a termios that tcgetattr filled in.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, saved) };
    }
}

extern "C" fn restore_and_exit(signal: libc::c_int) {
    restore();
    // SAFETY: _exit is async-signal-safe and does not return.
    unsafe { libc::_exit(128 + signal) }
}

/// Switches a terminal on stdin to raw mode. Returns whether it did.
fn raw_mode() -> bool {
    // SAFETY: plain libc calls on file descriptor 0 with valid pointers.
    unsafe {
        let mut settings = std::mem::zeroed();
        if libc::isatty(0) != 1 || libc::tcgetattr(0, &mut settings) != 0 {
            return false;
        }
        let _ = SAVED.set(settings);
        // Raw input; output keeps newline translation for host messages.
        libc::cfmakeraw(&mut settings);
        settings.c_oflag |= libc::OPOST;
        if libc::tcsetattr(0, libc::TCSANOW, &settings) != 0 {
            return false;
        }
        libc::atexit(restore);
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = restore_and_exit as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            libc::sigaction(signal, &action, std::ptr::null_mut());
        }
    }
    true
}

/// Host console channel and cooperative quit flag for `Ctrl-A x`.
pub struct Console {
    pub input: Receiver<u8>,
    pub quit: Arc<AtomicBool>,
}

/// Starts the reader thread. It invokes `wake` for each received byte or
/// cooperative quit request.
pub fn start(wake: impl Fn() + Send + 'static) -> Console {
    let (tx, rx) = sync_channel(256);
    let quit = Arc::new(AtomicBool::new(false));
    let quit_flag = Arc::clone(&quit);
    let mut escape = raw_mode().then(Escape::default);
    std::thread::spawn(move || {
        let mut ring = IoRing::new(8);
        let mut buf = [0u8; 64];
        loop {
            let n = match ring.read_stream(libc::STDIN_FILENO, &mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            };
            for &byte in &buf[..n] {
                let interactive = escape.is_some();
                let key = escape
                    .as_mut()
                    .map_or(Key::Send(byte), |escape| escape.feed(byte));
                match key {
                    Key::Send(byte) if interactive => match tx.try_send(byte) {
                        Ok(()) => wake(),
                        // Drop overrun bytes in interactive TTY mode (matching UART RX FIFO
                        // overrun) so a stalled guest can never lock out `Ctrl-A x`.
                        Err(TrySendError::Full(_)) => (),
                        Err(TrySendError::Disconnected(_)) => return,
                    },
                    Key::Send(byte) if tx.send(byte).is_err() => return,
                    Key::Send(_) => wake(),
                    Key::Nothing => (),
                    Key::Quit => {
                        // First Ctrl-A x requests a clean shutdown; a second one forces exit.
                        if quit_flag.swap(true, Ordering::SeqCst) {
                            std::process::exit(0);
                        }
                        wake();
                    }
                }
            }
        }
    });
    Console { input: rx, quit }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_sequences() {
        let mut escape = Escape::default();
        let mut keys = |bytes: &[u8]| bytes.iter().map(|&b| escape.feed(b)).collect::<Vec<_>>();
        assert_eq!(keys(b"a\x03"), [Key::Send(b'a'), Key::Send(3)]);
        assert_eq!(keys(b"\x01\x01"), [Key::Nothing, Key::Send(1)]);
        assert_eq!(keys(b"\x01c"), [Key::Nothing, Key::Nothing]);
        assert_eq!(keys(b"x\x01x"), [Key::Send(b'x'), Key::Nothing, Key::Quit]);
    }
}
