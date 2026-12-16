//! Shared dual-mapped W^X arena, sharded block index, and async T2 compile pool.

use super::lift::Compiler;
use super::t1::{self, T1Trampolines};
use super::{
    CODE_CACHE_BYTES, JitFn, PATCH_NOP8, SMALL_CODE_CACHE_BYTES, TRAMP_BYTES, code_addr_to_fn,
    debug_flags,
};
use crate::cpu::decode::Insn;
use crate::ram::Ram;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Error, Write};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::JoinHandle;

const SHARDS: usize = 64;

/// Dual-mapped W^X anonymous memory arena backed by one Linux `memfd`.
pub(super) struct WxArena {
    pub(super) rw: NonNull<u8>,
    pub(super) rx: NonNull<u8>,
    len: usize,
}

// SAFETY: `rw` bulk writes are serialized by `JitCache::arena_state` and only
// target freshly allocated unshared ranges; live direct-link and RSB slot
// patching (`try_patch_direct_jump`, `try_patch_u32_slot`) uses aligned
// `AtomicU64`/`AtomicU32` CAS on disjoint already-published slots in the
// caller's active half. `rx` is read/executed concurrently after Release/Acquire
// publication.
unsafe impl Send for WxArena {}
unsafe impl Sync for WxArena {}

impl WxArena {
    pub(super) fn new(len: usize) -> std::io::Result<Self> {
        // SAFETY: standard Linux `memfd_create`, `ftruncate`, `mmap`, `close`.
        unsafe {
            let fd = libc::memfd_create(c"a64box-jit".as_ptr(), libc::MFD_CLOEXEC);
            if fd < 0 {
                return Err(Error::last_os_error());
            }
            if libc::ftruncate(fd, len as libc::off_t) != 0 {
                let err = Error::last_os_error();
                libc::close(fd);
                return Err(err);
            }
            let rw = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if rw == libc::MAP_FAILED {
                let err = Error::last_os_error();
                libc::close(fd);
                return Err(err);
            }
            let rx = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                fd,
                0,
            );
            let rx_err = if rx == libc::MAP_FAILED {
                Some(Error::last_os_error())
            } else {
                None
            };
            libc::close(fd);
            if let Some(err) = rx_err {
                libc::munmap(rw, len);
                return Err(err);
            }
            Ok(Self {
                rw: NonNull::new_unchecked(rw.cast()),
                rx: NonNull::new_unchecked(rx.cast()),
                len,
            })
        }
    }
}

impl Drop for WxArena {
    fn drop(&mut self) {
        // SAFETY: `rw` and `rx` were mapped with `self.len` bytes in `WxArena::new`.
        unsafe {
            libc::munmap(self.rx.as_ptr().cast(), self.len);
            libc::munmap(self.rw.as_ptr().cast(), self.len);
        }
    }
}

pub(super) const ENTRY_TIER2_BIT: u32 = 1 << 31;
const ENTRY_PROMOTABLE_BIT: u32 = 1 << 30;
const ENTRY_OFF_MASK: u32 = 0x3fff_ffff;

/// Compact 24-byte `JitCache` shard entry. `rx_off_tier` packs
/// `(rx_off & 0x3fff_ffff)` with bit 31 set for T2 Cranelift entries and
/// bit 30 set for promotable T1 entries.
#[derive(Clone, Copy)]
struct Entry {
    pfn: u32,
    rx_off_tier: u32,
    page_epoch: u64,
    ic_all_epoch: u64,
}

const _: () = {
    assert!(std::mem::size_of::<Entry>() == 24);
};

impl Entry {
    #[inline]
    fn new(
        pfn: usize,
        rx_off: usize,
        tier: u8,
        promotable: bool,
        page_epoch: u64,
        ic_all_epoch: u64,
    ) -> Self {
        debug_assert!(pfn <= u32::MAX as usize);
        debug_assert!(rx_off <= (ENTRY_OFF_MASK as usize));
        let flag = if tier >= 2 {
            ENTRY_TIER2_BIT
        } else if promotable {
            ENTRY_PROMOTABLE_BIT
        } else {
            0
        };
        Self {
            pfn: pfn as u32,
            rx_off_tier: (rx_off as u32) | flag,
            page_epoch,
            ic_all_epoch,
        }
    }

    #[inline]
    fn tier(self) -> u8 {
        if self.rx_off_tier & ENTRY_TIER2_BIT != 0 {
            2
        } else {
            1
        }
    }

    #[inline]
    fn promotable(self) -> bool {
        (self.rx_off_tier & ENTRY_PROMOTABLE_BIT) != 0
    }

    #[inline]
    unsafe fn func(self, rx_base: usize) -> JitFn {
        let off = (self.rx_off_tier & ENTRY_OFF_MASK) as usize;
        // SAFETY: caller guarantees `rx_base` is the owning `WxArena::rx`.
        unsafe { code_addr_to_fn(rx_base + off) }
    }
}

#[inline]
pub fn block_key(phys_addr: u64, flags: u8) -> u64 {
    debug_assert!(phys_addr & 3 == 0);
    (phys_addr >> 2) | ((flags as u64) << 40)
}

#[inline]
fn shard_index(key: u64) -> usize {
    ((key ^ (key >> 10)) as usize) & (SHARDS - 1)
}

const MAX_PENDING_JOBS: usize = 512;

/// One asynchronous Cranelift compilation request.
pub struct CompileJob {
    pub phys_addr: u64,
    pub flags: u8,
    pub pfn: usize,
    pub page_epoch: u64,
    pub ic_all_epoch: u64,
    pub start_idx: usize,
    pub insns: Arc<[Insn; 1024]>,
}

/// Fast non-cryptographic `u64` hasher for internal `JitCache` shards, seeded
/// once per process from OS entropy so guests cannot craft hash collisions.
fn fast_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| {
        let mut bytes = [0u8; 8];
        if crate::loader::fill_random(&mut bytes).is_ok() {
            u64::from_ne_bytes(bytes) | 1
        } else {
            0x9e37_79b9_7f4a_7c15
        }
    })
}

struct FastHasher(u64);

impl Default for FastHasher {
    #[inline]
    fn default() -> Self {
        Self(fast_hash_seed())
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (b as u64);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (i ^ self.0).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<FastHasher>>;

struct CompileQueue {
    jobs: VecDeque<CompileJob>,
    in_flight: FastSet<u64>,
    shutdown: bool,
}

struct ArenaState {
    cursor: usize,
    active_half: usize,
    reclaims: u64,
}

/// Cache-line-isolated `JitCache` shard preventing false sharing between
/// adjacent `RwLock` reader counters across vCPUs.
#[repr(align(64))]
struct AlignedShard(RwLock<FastMap<u64, Entry>>);

/// Cache-line-isolated per-vCPU quiescence state preventing false sharing on
/// `WFI` sleep/wake transitions.
#[repr(align(64))]
struct VcpuJitState {
    epoch: AtomicU64,
    active: AtomicBool,
}

/// Cache-line-isolated reclaim epoch off the mutable stats cache line.
#[repr(align(64))]
struct AlignedEpoch(AtomicU64);

pub(super) struct JitInner {
    ram: Arc<Ram>,
    arena: WxArena,
    t1_tramp: T1Trampolines,
    pub(super) half_len: usize,
    arena_state: Mutex<ArenaState>,
    shards: [AlignedShard; SHARDS],
    queue: Mutex<CompileQueue>,
    cvar: Condvar,
    reclaim_epoch: AlignedEpoch,
    vcpu_states: Box<[VcpuJitState]>,
    compiled: AtomicUsize,
    compile_ns: AtomicU64,
    used_bytes: AtomicUsize,
    /// Optional `/tmp/perf-<pid>.map` handle when `A64BOX_DEBUG=perfmap` is set.
    perfmap: Option<Mutex<File>>,
}

fn open_perfmap() -> Option<Mutex<File>> {
    if !debug_flags().perfmap {
        return None;
    }
    let path = format!("/tmp/perf-{}.map", std::process::id());
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
        .map(Mutex::new)
}

#[inline]
pub(super) fn write_perfmap_line(
    w: &mut impl Write,
    rx_addr: usize,
    len: usize,
    phys_addr: u64,
    flags: u8,
) {
    let _ = writeln!(
        w,
        "{rx_addr:x} {len:x} a64box_jit_{phys_addr:012x}_f{flags:02x}"
    );
}

impl JitInner {
    fn all_vcpus_quiesced(&self, target: u64) -> bool {
        std::sync::atomic::fence(Ordering::SeqCst);
        for st in &self.vcpu_states {
            if st.active.load(Ordering::Acquire) && st.epoch.load(Ordering::Acquire) < target {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn publish(
        &self,
        phys_addr: u64,
        flags: u8,
        pfn: usize,
        page_epoch: u64,
        ic_all_epoch: u64,
        machine_code: &[u8],
        tramp_relocs: &[(u32, u16)],
        tier: u8,
        promotable: bool,
    ) -> Option<(JitFn, u8)> {
        if machine_code.is_empty() || machine_code.len() > self.half_len {
            return None;
        }
        let key = block_key(phys_addr, flags);
        let mut st = self.arena_state.lock().unwrap();
        // Never allow T1 to downgrade a live, valid T2 Cranelift entry.
        let rx_base = self.arena.rx.as_ptr() as usize;
        if tier < 2 {
            let shard = self.shards[shard_index(key)].0.read().unwrap();
            if let Some(&existing) = shard.get(&key)
                && existing.tier() >= 2
                && existing.pfn as usize == pfn
                && existing.page_epoch == page_epoch
                && existing.ic_all_epoch == ic_all_epoch
            {
                // SAFETY: `existing` was published into `self.arena.rx`.
                return Some((unsafe { existing.func(rx_base) }, existing.tier()));
            }
        }
        let mut half_base = TRAMP_BYTES + st.active_half * self.half_len;
        let half_end = half_base + self.half_len;
        let mut aligned = (st.cursor + 15) & !15;
        let mut end = aligned.checked_add(machine_code.len())?;
        if end > half_end {
            // Attempt epoch-quiescent flip to the inactive half of the W^X arena.
            let cur_epoch = self.reclaim_epoch.0.load(Ordering::Acquire);
            if !self.all_vcpus_quiesced(cur_epoch) {
                return None;
            }
            for shard in &self.shards {
                shard.0.write().unwrap().clear();
            }
            st.active_half ^= 1;
            st.reclaims += 1;
            half_base = TRAMP_BYTES + st.active_half * self.half_len;
            aligned = half_base;
            end = aligned + machine_code.len();
            self.reclaim_epoch.0.fetch_add(1, Ordering::Release);
        }
        // SAFETY: `[aligned .. end)` lies exclusively in the quiescent active half
        // under `self.arena_state`.
        unsafe {
            let dst = self.arena.rw.as_ptr().add(aligned);
            std::ptr::copy_nonoverlapping(machine_code.as_ptr(), dst, machine_code.len());
            for &(pos, target_off) in tramp_relocs {
                let pos = pos as usize;
                debug_assert!((target_off as usize) < TRAMP_BYTES);
                debug_assert!(pos + 4 <= machine_code.len());
                let next_off = aligned + pos + 4;
                let rel = i32::try_from((target_off as isize) - (next_off as isize))
                    .expect("trampoline target out of rel32 range");
                std::ptr::copy_nonoverlapping(rel.to_le_bytes().as_ptr(), dst.add(pos), 4);
            }
        }
        st.cursor = end;
        self.used_bytes.store(end - half_base, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        // SAFETY: `rx + aligned` aliases the just-written x86-64 function in the
        // `PROT_READ | PROT_EXEC` mapping and matches the `JitFn` SysV ABI.
        // Hold `arena_state` across `shard.insert` (preserving `arena_state -> shards`
        // lock order) so a concurrent arena flip cannot clear `shards` before we insert
        // a pointer from the retired half.
        let rx_addr = unsafe { self.arena.rx.as_ptr().add(aligned) as usize };
        let func = unsafe { code_addr_to_fn(rx_addr) };
        if let Some(perfmap) = &self.perfmap
            && let Ok(mut f) = perfmap.lock()
        {
            write_perfmap_line(&mut *f, rx_addr, machine_code.len(), phys_addr, flags);
        }
        let mut shard = self.shards[shard_index(key)].0.write().unwrap();
        shard.insert(
            key,
            Entry::new(pfn, aligned, tier, promotable, page_epoch, ic_all_epoch),
        );
        self.compiled.fetch_add(1, Ordering::Relaxed);
        Some((func, tier))
    }

    fn worker_loop(self: Arc<Self>) {
        let mut compiler = Compiler::default();
        // Reused across every T2 compile on this worker (zero per-job heap alloc).
        let mut code_buf: Vec<u8> = Vec::with_capacity(4096);
        loop {
            let job = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if q.shutdown {
                        return;
                    }
                    if let Some(job) = q.jobs.pop_front() {
                        break job;
                    }
                    q = self.cvar.wait(q).unwrap();
                }
            };
            let key = block_key(job.phys_addr, job.flags);
            struct InFlightGuard<'a> {
                queue: &'a Mutex<CompileQueue>,
                key: u64,
            }
            impl Drop for InFlightGuard<'_> {
                fn drop(&mut self) {
                    let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                    q.in_flight.remove(&self.key);
                }
            }
            let _guard = InFlightGuard {
                queue: &self.queue,
                key,
            };
            if self.ram.is_code_page(job.pfn)
                && self.ram.page_epoch(job.pfn) == job.page_epoch
                && self.ram.ic_all_epoch() == job.ic_all_epoch
            {
                let t0 = std::time::Instant::now();
                code_buf.clear();
                let compiled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Some(c) = compiler.compile_region(
                        &job.insns,
                        job.start_idx,
                        job.flags,
                        self.t1_tramp.link_direct,
                        self.t1_tramp.enter_t1,
                    ) {
                        code_buf.extend_from_slice(c);
                        true
                    } else {
                        false
                    }
                }));
                match compiled {
                    Ok(true) => {
                        self.compile_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        if self.ram.is_code_page(job.pfn)
                            && self.ram.page_epoch(job.pfn) == job.page_epoch
                            && self.ram.ic_all_epoch() == job.ic_all_epoch
                        {
                            let _ = self.publish(
                                job.phys_addr,
                                job.flags,
                                job.pfn,
                                job.page_epoch,
                                job.ic_all_epoch,
                                &code_buf,
                                &[],
                                2,
                                false,
                            );
                        }
                    }
                    Ok(false) => (),
                    Err(_) => {
                        // Reset compiler state after an unexpected Cranelift panic so the
                        // worker stays alive and guest code falls back cleanly to T0.
                        compiler = Compiler::default();
                    }
                }
            }
        }
    }
}

/// Shared, thread-safe, W^X compiled-code cache owned by [`Board`], with a
/// lazily spawned background Cranelift compiler pool.
pub struct JitCache {
    pub(super) inner: Arc<JitInner>,
    workers_started: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl Drop for JitCache {
    fn drop(&mut self) {
        {
            let mut q = self.inner.queue.lock().unwrap();
            q.shutdown = true;
            q.jobs.clear();
        }
        self.inner.cvar.notify_all();
        let workers = std::mem::take(&mut *self.workers.lock().unwrap());
        for handle in workers {
            let _ = handle.join();
        }
    }
}

impl JitCache {
    pub fn new(ram: Arc<Ram>, vcpus: usize) -> std::io::Result<Self> {
        let bytes = if debug_flags().small_cache {
            SMALL_CODE_CACHE_BYTES
        } else {
            CODE_CACHE_BYTES
        };
        Self::with_capacity(ram, vcpus, bytes)
    }

    pub fn with_capacity(ram: Arc<Ram>, vcpus: usize, bytes: usize) -> std::io::Result<Self> {
        let half_len = (bytes.max(64 * 1024) & !8191) / 2;
        let len = TRAMP_BYTES + 2 * half_len;
        assert!(
            len <= (ENTRY_OFF_MASK as usize) + 1,
            "JIT arena capacity {len} exceeds 1 GiB Entry offset range"
        );
        let arena = WxArena::new(len)?;
        let (tramp_code, offs) = t1::build_shared_trampolines();
        assert!(
            tramp_code.len() <= TRAMP_BYTES,
            "shared T1 trampolines ({} B) exceed {} B page",
            tramp_code.len(),
            TRAMP_BYTES
        );
        // SAFETY: `[0 .. TRAMP_BYTES)` is permanently reserved at the base of
        // `arena` and is never written again after this copy + Release fence.
        unsafe {
            std::ptr::copy_nonoverlapping(tramp_code.as_ptr(), arena.rw.as_ptr(), tramp_code.len());
        }
        std::sync::atomic::fence(Ordering::Release);
        let tramp_base = arena.rx.as_ptr() as usize;
        let t1_tramp = T1Trampolines {
            arena_rx_base: tramp_base,
            enter_t1: tramp_base + offs.enter_t1_off,
            epilogue: tramp_base,
            epilogue_ret: tramp_base + offs.ret_off,
            promote: tramp_base + offs.promote_off,
            link_direct: tramp_base + offs.link_direct_off,
            link_direct_t1: tramp_base + offs.link_direct_t1_off,
            rsb_patch: tramp_base + offs.rsb_patch_off,
            load_miss: tramp_base + offs.load_miss_off,
            store_miss: tramp_base + offs.store_miss_off,
            ldp_miss: tramp_base + offs.ldp_miss_off,
            stp_miss: tramp_base + offs.stp_miss_off,
            cache_maint: tramp_base + offs.cache_maint_off,
            write_ttbr: tramp_base + offs.write_ttbr_off,
            clock_now: tramp_base + offs.clock_now_off,
            sync_tlb: tramp_base + offs.sync_tlb_off,
            ldar_miss: tramp_base + offs.ldar_miss_off,
            stlr_miss: tramp_base + offs.stlr_miss_off,
            lse_cas_miss: tramp_base + offs.lse_cas_miss_off,
            lse_rmw_miss: tramp_base + offs.lse_rmw_miss_off,
        };
        Ok(Self {
            inner: Arc::new(JitInner {
                ram,
                arena,
                t1_tramp,
                half_len,
                arena_state: Mutex::new(ArenaState {
                    cursor: TRAMP_BYTES,
                    active_half: 0,
                    reclaims: 0,
                }),
                shards: std::array::from_fn(|_| {
                    AlignedShard(RwLock::new(FastMap::with_capacity_and_hasher(
                        64,
                        Default::default(),
                    )))
                }),
                queue: Mutex::new(CompileQueue {
                    jobs: VecDeque::with_capacity(64),
                    in_flight: FastSet::with_capacity_and_hasher(64, Default::default()),
                    shutdown: false,
                }),
                cvar: Condvar::new(),
                reclaim_epoch: AlignedEpoch(AtomicU64::new(0)),
                vcpu_states: (0..vcpus)
                    .map(|_| VcpuJitState {
                        epoch: AtomicU64::new(0),
                        active: AtomicBool::new(false),
                    })
                    .collect(),
                compiled: AtomicUsize::new(0),
                compile_ns: AtomicU64::new(0),
                used_bytes: AtomicUsize::new(0),
                perfmap: open_perfmap(),
            }),
            workers_started: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
        })
    }

    #[inline]
    pub fn reclaim_epoch(&self) -> u64 {
        self.inner.reclaim_epoch.0.load(Ordering::Acquire)
    }

    #[inline]
    pub fn ack_reclaim(&self, vcpu: usize, epoch: u64) {
        if let Some(slot) = self.inner.vcpu_states.get(vcpu) {
            slot.epoch.store(epoch, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_vcpu_active(&self, vcpu: usize, active: bool) {
        if let Some(slot) = self.inner.vcpu_states.get(vcpu) {
            slot.active.store(active, Ordering::SeqCst);
        }
    }

    #[cfg(test)]
    pub fn reclaim_count(&self) -> u64 {
        self.inner.arena_state.lock().unwrap().reclaims
    }

    #[inline]
    pub fn rx_base(&self) -> usize {
        self.inner.arena.rx.as_ptr() as usize
    }

    #[inline]
    pub fn t1_trampolines(&self) -> T1Trampolines {
        self.inner.t1_tramp
    }

    pub fn record_compile_ns(&self, ns: u64) {
        self.inner.compile_ns.fetch_add(ns, Ordering::Relaxed);
    }

    /// Returns `(compiled_regions, compile_ms, code_cache_kib)`.
    pub fn stats(&self) -> (usize, u64, usize) {
        (
            self.inner.compiled.load(Ordering::Relaxed),
            self.inner.compile_ns.load(Ordering::Relaxed) / 1_000_000,
            self.inner.used_bytes.load(Ordering::Relaxed) / 1024,
        )
    }

    /// Number of compiled regions published into this cache.
    #[cfg(test)]
    pub fn compiled_count(&self) -> usize {
        self.inner.compiled.load(Ordering::Relaxed)
    }

    /// Looks up a valid compiled region for `(phys_addr, flags)`, returning
    /// `(fn_ptr, observed_code_epoch, tier, promotable)` if present and coherent.
    pub(super) fn lookup_entry(
        &self,
        ram: &Ram,
        phys_addr: u64,
        flags: u8,
    ) -> Option<(JitFn, u64, u8, bool)> {
        let key = block_key(phys_addr, flags);
        let cur_code = ram.code_epoch();
        let cur_ic = ram.ic_all_epoch();
        let shard = self.inner.shards[shard_index(key)].0.read().unwrap();
        let &entry = shard.get(&key)?;
        let pfn = entry.pfn as usize;
        if entry.ic_all_epoch == cur_ic
            && entry.page_epoch == ram.page_epoch(pfn)
            && ram.is_code_page(pfn)
        {
            // SAFETY: `entry` lives in `self.inner.arena.rx`.
            let func = unsafe { entry.func(self.inner.arena.rx.as_ptr() as usize) };
            return Some((func, cur_code, entry.tier(), entry.promotable()));
        }
        None
    }

    /// Looks up a valid compiled region for `(phys_addr, flags)`, returning
    /// `(fn_ptr, observed_code_epoch, tier)` if present and coherent with `ram`.
    pub fn lookup_tier(&self, ram: &Ram, phys_addr: u64, flags: u8) -> Option<(JitFn, u64, u8)> {
        self.lookup_entry(ram, phys_addr, flags)
            .map(|(f, ep, tier, _)| (f, ep, tier))
    }

    #[cfg(test)]
    pub fn lookup(&self, ram: &Ram, phys_addr: u64, flags: u8) -> Option<(JitFn, u64)> {
        self.lookup_tier(ram, phys_addr, flags)
            .map(|(f, ep, _)| (f, ep))
    }

    /// Queues `job` for asynchronous background compilation (lazily spawning
    /// compiler worker threads on first use). Returns immediately so the vCPU
    /// never stalls on Cranelift codegen.
    pub fn enqueue(&self, job: CompileJob) {
        let key = block_key(job.phys_addr, job.flags);
        let spawn = {
            let mut q = self.inner.queue.lock().unwrap();
            if q.shutdown || q.jobs.len() >= MAX_PENDING_JOBS || !q.in_flight.insert(key) {
                return;
            }
            q.jobs.push_back(job);
            true
        };
        if spawn {
            if !self.workers_started.load(Ordering::Acquire) {
                self.start_workers();
            }
            self.inner.cvar.notify_one();
        }
    }

    #[cold]
    fn start_workers(&self) {
        let mut workers = self.workers.lock().unwrap();
        if workers.is_empty() {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2);
            let vcpus = self.inner.vcpu_states.len();
            let n = avail.saturating_sub(vcpus).clamp(1, 4);
            workers.reserve_exact(n);
            for i in 0..n {
                let inner = Arc::clone(&self.inner);
                if let Ok(h) = std::thread::Builder::new()
                    .name(format!("a64box-jit-{i}"))
                    .spawn(move || inner.worker_loop())
                {
                    workers.push(h);
                }
            }
            if !workers.is_empty() {
                self.workers_started.store(true, Ordering::Release);
            }
        }
    }

    /// Allocates space in the W^X arena, copies `machine_code` into the `RW`
    /// mapping, publishes the corresponding `RX` function pointer into the
    /// sharded table with compilation `tier` (`1` = T1, `2` = T2), and returns
    /// `(func, actual_tier)` (`actual_tier` is `2` if a live T2 entry already
    /// existed and prevented downgrade).
    #[allow(clippy::too_many_arguments)]
    pub fn publish_tier_promotable(
        &self,
        phys_addr: u64,
        flags: u8,
        pfn: usize,
        page_epoch: u64,
        ic_all_epoch: u64,
        machine_code: &[u8],
        tramp_relocs: &[(u32, u16)],
        tier: u8,
        promotable: bool,
    ) -> Option<(JitFn, u8)> {
        self.inner.publish(
            phys_addr,
            flags,
            pfn,
            page_epoch,
            ic_all_epoch,
            machine_code,
            tramp_relocs,
            tier,
            promotable,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish_tier(
        &self,
        phys_addr: u64,
        flags: u8,
        pfn: usize,
        page_epoch: u64,
        ic_all_epoch: u64,
        machine_code: &[u8],
        tier: u8,
    ) -> Option<(JitFn, u8)> {
        self.publish_tier_promotable(
            phys_addr,
            flags,
            pfn,
            page_epoch,
            ic_all_epoch,
            machine_code,
            &[],
            tier,
            false,
        )
    }

    /// Atomically patches an 8-byte-aligned `PATCH_NOP8` slot inside `WxArena`
    /// into a direct `JMP rel32` (`e9 disp32 90 90 90`) targeting `target_rx_addr`.
    /// Enforces the same-half invariant (`src_half == dst_half`) so ping-pong
    /// reclamation can never leave a dangling link across arena halves.
    pub fn try_patch_direct_jump(&self, patch_rx_addr: usize, target_rx_addr: usize) -> bool {
        let rx_base = self.inner.arena.rx.as_ptr() as usize;
        let len = self.inner.arena.len;
        let Some(patch_off) = patch_rx_addr.checked_sub(rx_base) else {
            return false;
        };
        let Some(target_off) = target_rx_addr.checked_sub(rx_base) else {
            return false;
        };
        if patch_off < TRAMP_BYTES
            || target_off < TRAMP_BYTES
            || (patch_off & 7) != 0
            || patch_off + 8 > len
            || target_off >= len
        {
            return false;
        }
        if ((patch_off - TRAMP_BYTES) / self.inner.half_len)
            != ((target_off - TRAMP_BYTES) / self.inner.half_len)
        {
            return false;
        }
        let Ok(rel32) = i32::try_from((target_off as isize) - (patch_off as isize + 5)) else {
            return false;
        };
        let b = rel32.to_le_bytes();
        let jmp_word = u64::from_le_bytes([0xe9, b[0], b[1], b[2], b[3], 0x90, 0x90, 0x90]);
        let nop_word = u64::from_le_bytes(PATCH_NOP8);
        // SAFETY: `patch_off` is 8-byte aligned and in-bounds of `arena.rw`; the
        // calling vCPU is actively executing in `patch_off`'s half, preventing
        // epoch-quiescent reclamation of this half during the atomic CAS.
        unsafe {
            let slot = AtomicU64::from_ptr(self.inner.arena.rw.as_ptr().add(patch_off).cast());
            slot.compare_exchange(nop_word, jmp_word, Ordering::Release, Ordering::Relaxed)
                .is_ok()
        }
    }

    /// Atomically patches a 4-byte-aligned trailing RSB return-offset slot
    /// (`u32::MAX` -> `target_rx_off`) inside `WxArena`, enforcing the same-half
    /// invariant so surviving blocks never cache offsets into a reclaimed half.
    pub fn try_patch_u32_slot(&self, slot_rx_addr: usize, target_rx_off: u32) -> bool {
        let rx_base = self.inner.arena.rx.as_ptr() as usize;
        let len = self.inner.arena.len;
        let Some(slot_off) = slot_rx_addr.checked_sub(rx_base) else {
            return false;
        };
        let target_off = (target_rx_off & !ENTRY_TIER2_BIT) as usize;
        if slot_off < TRAMP_BYTES
            || target_off < TRAMP_BYTES
            || (slot_off & 3) != 0
            || slot_off + 4 > len
            || target_off >= len
        {
            return false;
        }
        if ((slot_off - TRAMP_BYTES) / self.inner.half_len)
            != ((target_off - TRAMP_BYTES) / self.inner.half_len)
        {
            return false;
        }
        // SAFETY: `slot_off` is 4-byte aligned and in-bounds of `arena.rw`; the
        // calling vCPU is actively executing in `slot_off`'s half.
        unsafe {
            let slot = AtomicU32::from_ptr(self.inner.arena.rw.as_ptr().add(slot_off).cast());
            slot.compare_exchange(
                u32::MAX,
                target_rx_off,
                Ordering::Release,
                Ordering::Relaxed,
            )
            .is_ok()
        }
    }

    /// Publishes a T2 region (convenience wrapper over [`Self::publish_tier`]).
    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        &self,
        phys_addr: u64,
        flags: u8,
        pfn: usize,
        page_epoch: u64,
        ic_all_epoch: u64,
        machine_code: &[u8],
    ) -> Option<JitFn> {
        self.publish_tier(
            phys_addr,
            flags,
            pfn,
            page_epoch,
            ic_all_epoch,
            machine_code,
            2,
        )
        .map(|(f, _)| f)
    }
}
