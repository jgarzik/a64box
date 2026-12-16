//! Halts vCPUs for a debugger and runs its requests on their threads.
//!
//! Each vCPU owns its registers and TLB, so the debugger never touches them
//! from outside. A held vCPU stops between two instructions and takes
//! [`Order`]s until one releases it. The [`Debugger`] outlives the [`Board`]:
//! breakpoints and a halted state carry over a machine reset.

use crate::board::Board;
use crate::cpu::{Cpu, Stop};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::Duration;

/// The accesses that a watchpoint stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Watch {
    Write,
    Read,
    Any,
}

/// A range of virtual addresses whose accesses halt the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Watchpoint {
    pub kind: Watch,
    pub address: u64,
    pub length: u64,
}

impl Watchpoint {
    /// Whether `[va, va + size)` overlaps the range. The top byte can be a
    /// tag, and every address that translates repeats bit 55 there otherwise.
    pub fn overlaps(&self, va: u64, size: u64) -> bool {
        let distance = |from: u64, to: u64| to.wrapping_sub(from) << 8 >> 8;
        distance(self.address, va) < self.length || distance(va, self.address) < size
    }
}

type Job = Box<dyn FnOnce(&mut Cpu, &Board) + Send>;

/// What a halted vCPU does next.
pub enum Order {
    /// Run a request and stay halted.
    Run(Job),
    /// Execute one instruction and halt again.
    Step,
    Continue,
}

/// How a vCPU moves when the machine resumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    Stay,
    Step,
    Continue,
}

#[derive(Default)]
struct Station {
    /// The vCPU waits for orders. An order to move ends this at once, even
    /// if the vCPU's thread takes it later.
    halted: bool,
    order: Option<Order>,
}

struct State {
    /// The current machine. A reset replaces it.
    board: Option<Arc<Board>>,
    stations: Vec<Station>,
    breakpoints: Arc<[u64]>,
    watchpoints: Arc<[Watchpoint]>,
    /// The debugger let the machine go, and nothing has halted it since.
    running: bool,
    finished: bool,
}

pub struct Debugger {
    state: Mutex<State>,
    changed: Condvar,
    /// The vCPUs that must halt. Their threads check this without a lock.
    holds: Box<[AtomicBool]>,
    on_trap: Box<dyn Fn(usize, Option<Watchpoint>) + Send + Sync>,
}

impl Debugger {
    /// A `halted` machine waits for the debugger before its first instruction.
    /// `on_trap` hears which vCPU halted by itself: after a step, at a
    /// breakpoint, or before an access that the given watchpoint stops.
    pub fn new(
        vcpus: usize,
        halted: bool,
        on_trap: impl Fn(usize, Option<Watchpoint>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            state: Mutex::new(State {
                board: None,
                stations: (0..vcpus).map(|_| Station::default()).collect(),
                breakpoints: Arc::new([]),
                watchpoints: Arc::new([]),
                running: !halted,
                finished: false,
            }),
            changed: Condvar::new(),
            holds: (0..vcpus).map(|_| AtomicBool::new(halted)).collect(),
            on_trap: Box::new(on_trap),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    /// Starts to debug `board`.
    pub fn attach(&self, board: Arc<Board>) {
        self.state().board = Some(board);
    }

    /// Lets go of the board once its vCPUs have ended.
    pub fn detach(&self) {
        let mut state = self.state();
        state.board = None;
        state.stations.fill_with(Station::default);
        // A running machine also runs after a reset, even if the debugger
        // held some of its vCPUs.
        if state.running {
            self.hold_all(false);
        }
    }

    /// No machine will follow the last one.
    pub fn finish(&self) {
        self.state().finished = true;
        self.changed.notify_all();
    }

    /// Makes halted vCPUs notice that the machine is stopping.
    pub fn wake(&self) {
        // Taking the lock orders this after a vCPU's decision to wait.
        drop(self.state());
        self.changed.notify_all();
    }

    fn hold_all(&self, held: bool) {
        for hold in &self.holds {
            hold.store(held, Ordering::Release);
        }
    }

    // The vCPU side.

    #[inline]
    pub fn holds(&self, vcpu: usize) -> bool {
        self.holds[vcpu].load(Ordering::Acquire)
    }

    pub fn breakpoints(&self) -> Arc<[u64]> {
        Arc::clone(&self.state().breakpoints)
    }

    pub fn watchpoints(&self) -> Arc<[Watchpoint]> {
        Arc::clone(&self.state().watchpoints)
    }

    /// Holds the machine, also across a reset, and reports that `vcpu`
    /// trapped. The report comes before the vCPU halts or powers off, so
    /// [`Self::halt`] returns after every report. Those that arrive while the
    /// machine is halted are therefore old news.
    pub fn trap(&self, vcpu: usize, watchpoint: Option<Watchpoint>) {
        let mut state = self.state();
        state.running = false;
        self.hold_all(true);
        drop(state);
        (self.on_trap)(vcpu, watchpoint);
    }

    /// Blocks a held vCPU until its next order. `None` means that the machine
    /// is stopping.
    pub fn next_order(&self, vcpu: usize, board: &Board) -> Option<Order> {
        let mut state = self.state();
        // An order can already wait here for a vCPU that was slow to take it.
        if state.stations[vcpu].order.is_none() {
            state.stations[vcpu].halted = true;
            self.changed.notify_all();
        }
        loop {
            if board.is_stopped() {
                let dropped = std::mem::take(&mut state.stations[vcpu]).order;
                drop(state);
                if matches!(dropped, Some(Order::Step)) {
                    self.trap(vcpu, None);
                }
                return None;
            }
            if let Some(order) = state.stations[vcpu].order.take() {
                return Some(order);
            }
            state = self.changed.wait(state).unwrap();
        }
    }

    // The debugger side.

    /// Halts every vCPU that is powered on, and guest time. Returns false
    /// when the machine is gone.
    pub fn halt(&self) -> bool {
        let mut state = self.state();
        state.running = false;
        self.hold_all(true);
        loop {
            if state.finished {
                return false;
            }
            if let Some(board) = &state.board {
                let vcpus = state.stations.iter().enumerate();
                let settled = vcpus
                    .clone()
                    .all(|(id, station)| station.halted || board.cpu_is_on(id) == Some(false));
                if settled && vcpus.into_iter().any(|(_, station)| station.halted) {
                    board.clock.halt();
                    return true;
                }
                board.wake_all();
            }
            // A vCPU that powers off, and a machine that resets, do not signal.
            let pause = Duration::from_millis(5);
            state = self.changed.wait_timeout(state, pause).unwrap().0;
        }
    }

    /// Moves the halted vCPUs. `motion` also applies to those that are
    /// powered off, for when they start.
    pub fn resume(&self, motion: impl Fn(usize) -> Motion) {
        let mut state = self.state();
        state.running = true;
        if let Some(board) = &state.board {
            board.clock.resume();
        }
        for (id, station) in state.stations.iter_mut().enumerate() {
            let motion = motion(id);
            self.holds[id].store(motion != Motion::Continue, Ordering::Release);
            if station.halted && motion != Motion::Stay {
                station.halted = false;
                station.order = Some(match motion {
                    Motion::Step => Order::Step,
                    _ => Order::Continue,
                });
            }
        }
        drop(state);
        self.changed.notify_all();
    }

    /// The vCPUs that are halted, so not those that are powered off.
    pub fn halted(&self) -> Vec<usize> {
        let state = self.state();
        let vcpus = state.stations.iter().enumerate();
        vcpus.filter(|(_, s)| s.halted).map(|(id, _)| id).collect()
    }

    /// Runs `job` on a halted vCPU's thread. `None` if it is not halted.
    pub fn run_on<R: Send + 'static>(
        &self,
        vcpu: usize,
        job: impl FnOnce(&mut Cpu, &Board) -> R + Send + 'static,
    ) -> Option<R> {
        let (reply, result) = mpsc::channel();
        let mut state = self.state();
        let station = state.stations.get_mut(vcpu).filter(|s| s.halted)?;
        station.order = Some(Order::Run(Box::new(move |cpu, board| {
            let _ = reply.send(job(cpu, board));
        })));
        drop(state);
        self.changed.notify_all();
        // A vCPU that stops instead drops the job, which ends the wait.
        result.recv().ok()
    }

    /// Replaces the breakpoints of a halted machine.
    pub fn set_breakpoints(&self, addresses: Vec<u64>) {
        let mut state = self.state();
        state.breakpoints = addresses.into();
        // Every vCPU adopts the new set before it runs, so code decoded or
        // translated with the old set only needs to become unreachable.
        if let Some(board) = &state.board {
            board.ram.bump_ic_all_epoch();
        }
    }

    /// Replaces the watchpoints of a halted machine. Every vCPU adopts them
    /// before it runs.
    pub fn set_watchpoints(&self, watchpoints: Vec<Watchpoint>) {
        self.state().watchpoints = watchpoints.into();
    }

    /// Powers off a halted machine.
    pub fn kill(&self) {
        // A vCPU does it, so that the debugger never keeps the board alive
        // after its vCPUs end: dropping the board flushes the disks.
        if let Some(&vcpu) = self.halted().first() {
            self.run_on(vcpu, |_, board| board.request_stop(Stop::PowerOff));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ram::Ram;

    #[test]
    fn watchpoints_cover_their_bytes_and_ignore_tags() {
        let watch = |address| Watchpoint {
            kind: Watch::Any,
            address,
            length: 4,
        };
        let low = watch(0x1000);
        for (va, size, expected) in [
            (0x1000, 1, true),
            (0x1003, 1, true),
            (0x1004, 1, false),
            (0xfff, 1, false),
            (0xff8, 8, false),
            (0xff9, 8, true),
            (0, 4096, false),
            (0x1000, 4096, true),
            (0xab00_0000_0000_1002, 2, true),
        ] {
            assert_eq!(low.overlaps(va, size), expected, "{va:#x}+{size}");
        }
        let high = watch(0xffff_8000_0000_1000);
        assert!(high.overlaps(0x12ff_8000_0000_1000, 8));
        assert!(!high.overlaps(0x0000_8000_0000_1000, 8));
    }

    #[test]
    fn a_resumed_vcpu_is_not_halted_before_its_thread_wakes() {
        let ram = Arc::new(Ram::new(0x4000_0000, 1 << 20).unwrap());
        let board = Arc::new(Board::new(ram, 1, None));
        let debugger = Debugger::new(1, true, |_, _| ());
        debugger.attach(Arc::clone(&board));

        // Stand in for a vCPU whose thread has not been scheduled since it
        // halted.
        debugger.state().stations[0].halted = true;
        assert_eq!(debugger.halted(), [0]);
        debugger.resume(|_| Motion::Continue);
        assert!(debugger.halted().is_empty());
        // A request must not replace the order to continue.
        assert_eq!(debugger.run_on(0, |_, _| ()), None);
        let order = debugger.next_order(0, &board);
        assert!(matches!(order, Some(Order::Continue)));
        assert!(debugger.halted().is_empty());
    }
}
