//! Pure-Rust QCOW2 v2/v3 block backend using Linux `io_uring` and `miniz_oxide`.
//!
//! Supports standard, unallocated, zero, and zlib-compressed clusters, plus
//! read-only backing file chains (copy-on-write overlays) and refcount-tracked
//! cluster allocation on writes so `qemu-img check` validates modified images
//! cleanly. Unsupported features (encryption, external data files, zstd,
//! extended L2, writable snapshots) are rejected with an explicit error.

use crate::dev::virtio::{BlockBackend, RawDisk, SECTOR};
use crate::io_uring::{IoRing, IoSegment};
use crate::ram::Ram;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const QCOW_MAGIC: u32 = 0x5146_49fb;
const QCOW_OFLAG_COPIED: u64 = 1 << 63;
const QCOW_OFLAG_COMPRESSED: u64 = 1 << 62;
const QCOW_L2_ZERO: u64 = 1;
const L1_OFFSET_MASK: u64 = 0x00ff_ffff_ffff_fe00;
const L2_OFFSET_MASK: u64 = 0x00ff_ffff_ffff_fe00;
const EXT_BACKING_FORMAT: u32 = 0xe279_2aca;
const MAX_BACKING_DEPTH: usize = 16;
const L2_CACHE_MAX: usize = 64;

enum BackingDisk {
    Raw(RawDisk),
    Qcow2(Box<Qcow2Disk>),
}

impl BackingDisk {
    fn read_exact_bytes(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Raw(raw) => raw.read_exact_bytes(offset, buf),
            Self::Qcow2(qcow) => qcow.read_exact_bytes(offset, buf),
        }
    }
}

impl RawDisk {
    /// Reads `buf.len()` bytes at `offset` (zero-filling past EOF for shorter backing files).
    pub(crate) fn read_exact_bytes(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let limit = self.sectors() * SECTOR;
        if offset >= limit {
            buf.fill(0);
            return Ok(());
        }
        let avail = ((limit - offset) as usize).min(buf.len());
        self.read_host_bytes(offset, &mut buf[..avail])?;
        if avail < buf.len() {
            buf[avail..].fill(0);
        }
        Ok(())
    }
}

/// Pure-Rust QCOW2 v2/v3 image backend.
pub struct Qcow2Disk {
    file: File,
    ring: IoRing,
    read_only: bool,
    version: u32,
    cluster_bits: u32,
    cluster_size: usize,
    virtual_size: u64,
    l1_table_offset: u64,
    l1_table: Vec<u64>,
    l2_entries: usize,
    /// Bounded cache of L2 tables keyed by cluster-aligned file offset.
    l2_cache: HashMap<u64, Vec<u64>>,
    /// L2 table offsets modified in `l2_cache` pending batched writeback on `flush()`/`Drop`.
    dirty_l2: HashSet<u64>,
    refcount_table_offset: u64,
    refcount_table: Vec<u64>,
    /// Bounded cache of refcount blocks keyed by cluster-aligned file offset.
    rb_cache: HashMap<u64, Vec<u8>>,
    /// Refcount block offsets modified in `rb_cache` pending batched writeback.
    dirty_rb: HashSet<u64>,
    refcount_bits: u32,
    refcounts_per_block: u64,
    /// Next free cluster index in the image file (monotonically grows on allocation).
    next_cluster: u64,
    /// End of preallocated extent in the host file (`FALLOC_FL_KEEP_SIZE`).
    prealloc_end: u64,
    backing: Option<BackingDisk>,
}

impl Drop for Qcow2Disk {
    fn drop(&mut self) {
        if !self.read_only {
            let _ = self.flush_metadata();
        }
    }
}

impl Qcow2Disk {
    pub fn open(path: &Path, read_only: bool) -> io::Result<Self> {
        let mut visited = HashSet::new();
        Self::open_depth(path, read_only, 0, &mut visited)
    }

    fn open_depth(
        path: &Path,
        read_only: bool,
        depth: usize,
        visited: &mut HashSet<(u64, u64)>,
    ) -> io::Result<Self> {
        if depth > MAX_BACKING_DEPTH {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 backing file chain exceeds maximum depth",
            ));
        }
        // Open non-blocking so a FIFO/special file cannot hang open(), and use
        // O_NOFOLLOW for untrusted backing paths.
        let flags = if depth > 0 {
            libc::O_NONBLOCK | libc::O_NOFOLLOW
        } else {
            libc::O_NONBLOCK
        };
        let file = File::options()
            .read(true)
            .write(!read_only)
            .custom_flags(flags)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 image must be a regular file",
            ));
        }
        if !visited.insert((meta.dev(), meta.ino())) {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "cyclic qcow2 backing file chain",
            ));
        }
        let file_len = meta.len();
        if file_len < 72 {
            return Err(Error::new(ErrorKind::InvalidData, "qcow2 image too short"));
        }
        let mut ring = IoRing::new(64);
        let fd = file.as_raw_fd();
        let header_read = (file_len as usize).min(104);
        let mut hdr = [0u8; 104];
        ring.read_exact_at(fd, 0, &mut hdr[..header_read])?;

        let magic = u32::from_be_bytes(hdr[0..4].try_into().unwrap());
        if magic != QCOW_MAGIC {
            return Err(Error::new(ErrorKind::InvalidData, "invalid qcow2 magic"));
        }
        let version = u32::from_be_bytes(hdr[4..8].try_into().unwrap());
        if version != 2 && version != 3 {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("unsupported qcow2 version {version}"),
            ));
        }
        let backing_offset = u64::from_be_bytes(hdr[8..16].try_into().unwrap());
        let backing_size = u32::from_be_bytes(hdr[16..20].try_into().unwrap());
        let cluster_bits = u32::from_be_bytes(hdr[20..24].try_into().unwrap());
        if !(9..=21).contains(&cluster_bits) {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("invalid qcow2 cluster_bits {cluster_bits}"),
            ));
        }
        let cluster_size = 1usize << cluster_bits;
        let virtual_size = u64::from_be_bytes(hdr[24..32].try_into().unwrap());
        let crypt_method = u32::from_be_bytes(hdr[32..36].try_into().unwrap());
        if crypt_method != 0 {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "encrypted qcow2 images are not supported",
            ));
        }
        let l1_size = u32::from_be_bytes(hdr[36..40].try_into().unwrap()) as usize;
        let l1_table_offset = u64::from_be_bytes(hdr[40..48].try_into().unwrap());
        let refcount_table_offset = u64::from_be_bytes(hdr[48..56].try_into().unwrap());
        let refcount_table_clusters = u32::from_be_bytes(hdr[56..60].try_into().unwrap()) as usize;
        let nb_snapshots = u32::from_be_bytes(hdr[60..64].try_into().unwrap());
        if !read_only && nb_snapshots != 0 {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "writable qcow2 images with internal snapshots are not supported",
            ));
        }

        let (refcount_order, header_length, autoclear) = if version == 3 {
            if header_read < 104 {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "truncated qcow2 v3 header",
                ));
            }
            let incompat = u64::from_be_bytes(hdr[72..80].try_into().unwrap());
            // Bit 0 is dirty bit (allowed only read-only); bits 1+ (corrupt, external data,
            // zstd, extended L2) are unsupported.
            if incompat & !1 != 0 || (!read_only && (incompat & 1) != 0) {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("unsupported qcow2 incompatible_features {incompat:#x}"),
                ));
            }
            let autoclear = u64::from_be_bytes(hdr[88..96].try_into().unwrap());
            let refcount_order = u32::from_be_bytes(hdr[96..100].try_into().unwrap());
            let header_length = u32::from_be_bytes(hdr[100..104].try_into().unwrap());
            if refcount_order > 6 || header_length < 104 || (header_length as u64) > file_len {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "invalid qcow2 v3 refcount_order or header_length",
                ));
            }
            (refcount_order, header_length as u64, autoclear)
        } else {
            (4, 72, 0)
        };

        let refcount_bits = 1u32 << refcount_order;
        let refcounts_per_block = ((cluster_size as u64) * 8) / (refcount_bits as u64);
        let l2_entries = cluster_size / 8;
        let cluster_mask = (cluster_size as u64) - 1;
        if (l1_table_offset & cluster_mask) != 0
            || (refcount_table_offset & cluster_mask) != 0
            || (l1_size > 0 && l1_table_offset == 0)
            || (refcount_table_clusters > 0 && refcount_table_offset == 0)
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid or unaligned qcow2 L1 or refcount table offset",
            ));
        }

        // Validate L1 table size against virtual_size and image bounds.
        let max_l1_entries = 4 * 1024 * 1024; // 32 MiB cap against hostile headers
        if l1_size > max_l1_entries {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 l1_size exceeds limit",
            ));
        }
        let l1_bytes = l1_size
            .checked_mul(8)
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "qcow2 l1_size overflow"))?;
        if l1_bytes > 0
            && l1_table_offset
                .checked_add(l1_bytes as u64)
                .is_none_or(|end| end > file_len)
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 L1 table exceeds file length",
            ));
        }
        let mut l1_raw = vec![0u8; l1_bytes];
        if !l1_raw.is_empty() {
            ring.read_exact_at(fd, l1_table_offset, &mut l1_raw)?;
        }
        let l1_table: Vec<u64> = l1_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_be_bytes(*c))
            .collect();
        drop(l1_raw);

        // Read refcount table.
        let rt_bytes = refcount_table_clusters
            .checked_mul(cluster_size)
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "qcow2 refcount table overflow"))?;
        if rt_bytes > 32 * 1024 * 1024 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 refcount table exceeds limit",
            ));
        }
        if rt_bytes > 0
            && refcount_table_offset
                .checked_add(rt_bytes as u64)
                .is_none_or(|end| end > file_len)
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 refcount table exceeds file length",
            ));
        }
        let mut rt_raw = vec![0u8; rt_bytes];
        if !rt_raw.is_empty() {
            ring.read_exact_at(fd, refcount_table_offset, &mut rt_raw)?;
        }
        let refcount_table: Vec<u64> = rt_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_be_bytes(*c))
            .collect();
        drop(rt_raw);

        // Parse optional header extensions (for backing_file format).
        let backing_fmt =
            parse_backing_format(&mut ring, fd, header_length, backing_offset, file_len)?;

        // Open read-only backing file if present.
        let backing = if backing_offset != 0 && backing_size != 0 {
            if backing_size > 1023
                || backing_offset
                    .checked_add(backing_size as u64)
                    .is_none_or(|end| end > file_len)
            {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "invalid qcow2 backing file name range",
                ));
            }
            let mut name_bytes = vec![0u8; backing_size as usize];
            ring.read_exact_at(fd, backing_offset, &mut name_bytes)?;
            let name = String::from_utf8(name_bytes).map_err(|_| {
                Error::new(ErrorKind::InvalidData, "non-UTF8 qcow2 backing file path")
            })?;
            let backing_path = resolve_backing_path(path, &name)?;
            Some(open_backing(
                &backing_path,
                backing_fmt.as_deref(),
                depth + 1,
                visited,
            )?)
        } else {
            None
        };

        // Per QCOW2 v3 spec, clear unknown autoclear features when opening R/W.
        if !read_only && version == 3 && autoclear != 0 {
            ring.write_all_at(fd, 88, &0u64.to_be_bytes())?;
        }

        let next_cluster = file_len.div_ceil(cluster_size as u64).max(1);
        Ok(Self {
            file,
            ring,
            read_only,
            version,
            cluster_bits,
            cluster_size,
            virtual_size,
            l1_table_offset,
            l1_table,
            l2_entries,
            l2_cache: HashMap::with_capacity(L2_CACHE_MAX),
            dirty_l2: HashSet::new(),
            refcount_table_offset,
            refcount_table,
            rb_cache: HashMap::with_capacity(16),
            dirty_rb: HashSet::new(),
            refcount_bits,
            refcounts_per_block,
            next_cluster,
            prealloc_end: file_len,
            backing,
        })
    }

    fn validate_cluster_offset(&self, offset: u64) -> io::Result<()> {
        let mask = (self.cluster_size as u64) - 1;
        let max_end = self.next_cluster.saturating_mul(self.cluster_size as u64);
        if offset < (self.cluster_size as u64)
            || (offset & mask) != 0
            || offset > L2_OFFSET_MASK
            || offset
                .checked_add(self.cluster_size as u64)
                .is_none_or(|end| end > max_end)
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid qcow2 cluster offset",
            ));
        }
        Ok(())
    }

    fn alloc_cluster_offset(&mut self) -> io::Result<(u64, u64)> {
        let cluster = self.next_cluster;
        let offset = cluster
            .checked_shl(self.cluster_bits)
            .filter(|&off| off <= L2_OFFSET_MASK && off >= (self.cluster_size as u64))
            .ok_or_else(|| Error::new(ErrorKind::OutOfMemory, "qcow2 cluster offset overflow"))?;
        self.next_cluster = cluster
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::OutOfMemory, "qcow2 cluster index overflow"))?;
        let need_end = offset.saturating_add(self.cluster_size as u64);
        if need_end > self.prealloc_end {
            const PREALLOC_CHUNK: u64 = 2 << 20; // 2 MiB contiguous extents
            let start = self.prealloc_end.max(offset);
            let len = need_end.saturating_sub(start).max(PREALLOC_CHUNK);
            if self
                .ring
                .fallocate(self.file.as_raw_fd(), libc::FALLOC_FL_KEEP_SIZE, start, len)
                .is_ok()
            {
                self.prealloc_end = start.saturating_add(len);
            } else {
                // Filesystem doesn't support `fallocate`; don't retry every cluster.
                self.prealloc_end = u64::MAX;
            }
        }
        Ok((cluster, offset))
    }

    fn flush_dirty_rb(&mut self) -> io::Result<()> {
        if self.dirty_rb.is_empty() {
            return Ok(());
        }
        let mut offsets: Vec<u64> = self.dirty_rb.iter().copied().collect();
        offsets.sort_unstable();
        let mut segs: Vec<IoSegment> = Vec::with_capacity(offsets.len());
        for rb_offset in offsets {
            if let Some(raw) = self.rb_cache.get(&rb_offset) {
                segs.push(IoSegment {
                    ptr: raw.as_ptr().cast_mut(),
                    len: raw.len(),
                    file_offset: rb_offset,
                });
            }
        }
        if !segs.is_empty() {
            // SAFETY: `self.rb_cache` is not mutated during `rw_batch`.
            unsafe { self.ring.rw_batch(self.file.as_raw_fd(), &segs, true) }?;
        }
        self.dirty_rb.clear();
        Ok(())
    }

    fn flush_dirty_l2(&mut self) -> io::Result<()> {
        if self.dirty_l2.is_empty() {
            return Ok(());
        }
        let mut offsets: Vec<u64> = self.dirty_l2.iter().copied().collect();
        offsets.sort_unstable();
        let mut l2_bufs: Vec<(u64, Vec<u8>)> = Vec::with_capacity(offsets.len());
        for l2_offset in offsets {
            if let Some(entries) = self.l2_cache.get(&l2_offset) {
                let mut raw = Vec::with_capacity(self.cluster_size);
                for &e in entries {
                    raw.extend_from_slice(&e.to_be_bytes());
                }
                l2_bufs.push((l2_offset, raw));
            }
        }
        let mut segs: Vec<IoSegment> = Vec::with_capacity(l2_bufs.len());
        for (off, raw) in &mut l2_bufs {
            segs.push(IoSegment {
                ptr: raw.as_mut_ptr(),
                len: raw.len(),
                file_offset: *off,
            });
        }
        if !segs.is_empty() {
            // SAFETY: `l2_bufs` is not mutated during `rw_batch`.
            unsafe { self.ring.rw_batch(self.file.as_raw_fd(), &segs, true) }?;
        }
        self.dirty_l2.clear();
        Ok(())
    }

    /// Flushes dirty metadata in strict QCOW2 crash-consistency order:
    /// Phase 1: sorted refcount blocks, Phase 2: sorted L2 tables.
    fn flush_metadata(&mut self) -> io::Result<()> {
        self.flush_dirty_rb()?;
        self.flush_dirty_l2()?;
        Ok(())
    }

    fn load_rb(&mut self, rb_offset: u64) -> io::Result<&mut Vec<u8>> {
        self.validate_cluster_offset(rb_offset)?;
        if !self.rb_cache.contains_key(&rb_offset) {
            if self.rb_cache.len() >= L2_CACHE_MAX {
                self.flush_metadata()?;
                self.rb_cache.clear();
            }
            let mut raw = vec![0u8; self.cluster_size];
            self.ring
                .read_exact_at(self.file.as_raw_fd(), rb_offset, &mut raw)?;
            self.rb_cache.insert(rb_offset, raw);
        }
        Ok(self.rb_cache.get_mut(&rb_offset).unwrap())
    }

    fn load_l2(&mut self, l2_offset: u64) -> io::Result<&[u64]> {
        self.validate_cluster_offset(l2_offset)?;
        if !self.l2_cache.contains_key(&l2_offset) {
            if self.l2_cache.len() >= L2_CACHE_MAX {
                self.flush_metadata()?;
                self.l2_cache.clear();
            }
            let mut raw = vec![0u8; self.cluster_size];
            self.ring
                .read_exact_at(self.file.as_raw_fd(), l2_offset, &mut raw)?;
            let entries: Vec<u64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_be_bytes(*c))
                .collect();
            self.l2_cache.insert(l2_offset, entries);
        }
        Ok(self.l2_cache.get(&l2_offset).unwrap())
    }

    fn l2_entry(&mut self, guest_cluster: u64) -> io::Result<u64> {
        let l1_idx = (guest_cluster / self.l2_entries as u64) as usize;
        let l2_idx = (guest_cluster % self.l2_entries as u64) as usize;
        let l1_entry = self.l1_table.get(l1_idx).copied().unwrap_or(0);
        let l2_offset = l1_entry & L1_OFFSET_MASK;
        if l2_offset == 0 {
            return Ok(0);
        }
        let l2 = self.load_l2(l2_offset)?;
        Ok(l2[l2_idx])
    }

    fn read_compressed_cluster(&mut self, l2_entry: u64) -> io::Result<Vec<u8>> {
        let csize_shift = 62 - (self.cluster_bits - 8);
        let coffset = l2_entry & ((1u64 << csize_shift) - 1);
        let nb_csectors = ((l2_entry >> csize_shift) & ((1u64 << (self.cluster_bits - 8)) - 1)) + 1;
        let csize = (nb_csectors * 512).saturating_sub(coffset & 511) as usize;
        let file_len = self.file.metadata()?.len();
        if coffset >= file_len || csize == 0 || csize > self.cluster_size * 2 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid qcow2 compressed cluster descriptor",
            ));
        }
        let to_read = csize.min((file_len - coffset) as usize);
        let mut compressed = vec![0u8; to_read];
        self.ring
            .read_exact_at(self.file.as_raw_fd(), coffset, &mut compressed)?;
        let mut out =
            miniz_oxide::inflate::decompress_to_vec_with_limit(&compressed, self.cluster_size)
                .map_err(|_| {
                    Error::new(ErrorKind::InvalidData, "qcow2 deflate decompression failed")
                })?;
        if out.len() < self.cluster_size {
            out.resize(self.cluster_size, 0);
        }
        Ok(out)
    }

    fn read_cluster_slice(
        &mut self,
        guest_cluster: u64,
        in_cluster: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
        let entry = self.l2_entry(guest_cluster)?;
        if entry & QCOW_OFLAG_COMPRESSED != 0 {
            let full = self.read_compressed_cluster(entry)?;
            dst.copy_from_slice(&full[in_cluster..in_cluster + dst.len()]);
            return Ok(());
        }
        // Standard cluster descriptor: bit 0 marks an explicit zero cluster (v3).
        if self.version >= 3 && (entry & QCOW_L2_ZERO) != 0 {
            dst.fill(0);
            return Ok(());
        }
        let host_offset = entry & L2_OFFSET_MASK;
        if host_offset != 0 {
            self.validate_cluster_offset(host_offset)?;
            let pos = host_offset
                .checked_add(in_cluster as u64)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "qcow2 host offset overflow"))?;
            self.ring.read_exact_at(self.file.as_raw_fd(), pos, dst)?;
            return Ok(());
        }
        if let Some(backing) = &mut self.backing {
            let guest_off = guest_cluster * (self.cluster_size as u64) + (in_cluster as u64);
            backing.read_exact_bytes(guest_off, dst)?;
        } else {
            dst.fill(0);
        }
        Ok(())
    }

    pub(crate) fn read_exact_bytes(
        &mut self,
        mut offset: u64,
        mut dst: &mut [u8],
    ) -> io::Result<()> {
        while !dst.is_empty() {
            if offset >= self.virtual_size {
                dst.fill(0);
                return Ok(());
            }
            let guest_cluster = offset >> self.cluster_bits;
            let in_cluster = (offset as usize) & (self.cluster_size - 1);
            let max_rem = (self.virtual_size - offset) as usize;
            let take = dst.len().min(self.cluster_size - in_cluster).min(max_rem);
            self.read_cluster_slice(guest_cluster, in_cluster, &mut dst[..take])?;
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn set_refcount(&mut self, cluster_idx: u64, value: u8) -> io::Result<()> {
        let rt_idx = (cluster_idx / self.refcounts_per_block) as usize;
        let rb_idx = cluster_idx % self.refcounts_per_block;
        if rt_idx >= self.refcount_table.len() {
            return Err(Error::new(
                ErrorKind::OutOfMemory,
                "qcow2 refcount table full",
            ));
        }
        let mut rb_offset = self.refcount_table[rt_idx] & L1_OFFSET_MASK;
        if rb_offset == 0 {
            if value == 0 {
                return Ok(());
            }
            // Allocate a new refcount block cluster and record its own refcount = 1.
            let (rb_cluster, new_rb_offset) = self.alloc_cluster_offset()?;
            rb_offset = new_rb_offset;
            let mut zero_block = vec![0u8; self.cluster_size];
            if rb_cluster / self.refcounts_per_block == rt_idx as u64 {
                set_refcount_in_buf(
                    &mut zero_block,
                    rb_cluster % self.refcounts_per_block,
                    self.refcount_bits,
                    1,
                );
            }
            if self.rb_cache.len() >= L2_CACHE_MAX {
                self.flush_metadata()?;
                self.rb_cache.clear();
            }
            // Write the zeroed refcount block to disk BEFORE pointing the on-disk
            // refcount table at it so an abnormal exit never leaves a dangling entry.
            let fd = self.file.as_raw_fd();
            self.ring.write_all_at(fd, rb_offset, &zero_block)?;
            let rt_pos = self
                .refcount_table_offset
                .checked_add((rt_idx as u64) * 8)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "refcount table overflow"))?;
            self.ring
                .write_all_at(fd, rt_pos, &rb_offset.to_be_bytes())?;
            self.refcount_table[rt_idx] = rb_offset;
            self.rb_cache.insert(rb_offset, zero_block);
            if rb_cluster / self.refcounts_per_block != rt_idx as u64 {
                self.set_refcount(rb_cluster, 1)?;
            }
        }
        let refcount_bits = self.refcount_bits;
        let rb = self.load_rb(rb_offset)?;
        set_refcount_in_buf(rb, rb_idx, refcount_bits, value);
        self.dirty_rb.insert(rb_offset);
        Ok(())
    }

    fn dec_refcount(&mut self, cluster_idx: u64) -> io::Result<()> {
        let rt_idx = (cluster_idx / self.refcounts_per_block) as usize;
        let rb_idx = cluster_idx % self.refcounts_per_block;
        let Some(&rt_entry) = self.refcount_table.get(rt_idx) else {
            return Ok(());
        };
        let rb_offset = rt_entry & L1_OFFSET_MASK;
        if rb_offset == 0 {
            return Ok(());
        }
        let refcount_bits = self.refcount_bits;
        let rb = self.load_rb(rb_offset)?;
        if refcount_bits >= 8 {
            let bytes = (refcount_bits / 8) as usize;
            let pos = (rb_idx as usize) * bytes;
            if pos + bytes <= rb.len() {
                let mut raw = [0u8; 8];
                raw[8 - bytes..].copy_from_slice(&rb[pos..pos + bytes]);
                let cur = u64::from_be_bytes(raw);
                if cur > 0 {
                    let next = (cur - 1).to_be_bytes();
                    rb[pos..pos + bytes].copy_from_slice(&next[8 - bytes..]);
                    self.dirty_rb.insert(rb_offset);
                }
            }
        } else {
            let per_byte = (8 / refcount_bits) as u64;
            let byte_off = (rb_idx / per_byte) as usize;
            let shift = (rb_idx % per_byte) as u32 * refcount_bits;
            let field_mask = (1u8 << refcount_bits) - 1;
            if byte_off < rb.len() {
                let cur = (rb[byte_off] >> shift) & field_mask;
                if cur > 0 {
                    rb[byte_off] = (rb[byte_off] & !(field_mask << shift)) | ((cur - 1) << shift);
                    self.dirty_rb.insert(rb_offset);
                }
            }
        }
        Ok(())
    }

    fn alloc_zero_cluster(&mut self) -> io::Result<u64> {
        let (cluster, offset) = self.alloc_cluster_offset()?;
        let zeros = vec![0u8; self.cluster_size];
        self.ring
            .write_all_at(self.file.as_raw_fd(), offset, &zeros)?;
        self.set_refcount(cluster, 1)?;
        Ok(offset)
    }

    fn ensure_l2_for_write(&mut self, l1_idx: usize) -> io::Result<u64> {
        if l1_idx >= self.l1_table.len() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "qcow2 write beyond L1 table",
            ));
        }
        let l1_entry = self.l1_table[l1_idx];
        let cur_offset = l1_entry & L1_OFFSET_MASK;
        if cur_offset != 0 && (l1_entry & QCOW_OFLAG_COPIED) != 0 {
            return Ok(cur_offset);
        }
        // Allocate a fresh L2 table (copying existing L2 if shared/non-COPIED).
        let new_l2_offset = self.alloc_zero_cluster()?;
        let mut l2_entries = vec![0u64; self.l2_entries];
        if cur_offset != 0 {
            let existing = self.load_l2(cur_offset)?.to_vec();
            let mut raw = vec![0u8; self.cluster_size];
            for (i, &e) in existing.iter().enumerate() {
                // Cleared COPIED flag on shared child clusters.
                let shared = e & !QCOW_OFLAG_COPIED;
                l2_entries[i] = shared;
                raw[i * 8..(i + 1) * 8].copy_from_slice(&shared.to_be_bytes());
            }
            self.ring
                .write_all_at(self.file.as_raw_fd(), new_l2_offset, &raw)?;
        }
        // Persist refcount for the new L2 cluster BEFORE updating the on-disk L1 table.
        self.flush_dirty_rb()?;
        let new_l1 = new_l2_offset | QCOW_OFLAG_COPIED;
        self.ring.write_all_at(
            self.file.as_raw_fd(),
            self.l1_table_offset + (l1_idx as u64) * 8,
            &new_l1.to_be_bytes(),
        )?;
        self.l1_table[l1_idx] = new_l1;
        if self.l2_cache.len() >= L2_CACHE_MAX {
            self.flush_metadata()?;
            self.l2_cache.clear();
        }
        self.l2_cache.insert(new_l2_offset, l2_entries);
        Ok(new_l2_offset)
    }

    fn write_cluster_slice(
        &mut self,
        guest_cluster: u64,
        in_cluster: usize,
        src: &[u8],
    ) -> io::Result<()> {
        if self.read_only {
            return Err(Error::new(
                ErrorKind::PermissionDenied,
                "qcow2 image is read-only",
            ));
        }
        let l1_idx = (guest_cluster / self.l2_entries as u64) as usize;
        let l2_idx = (guest_cluster % self.l2_entries as u64) as usize;
        let l2_offset = self.ensure_l2_for_write(l1_idx)?;
        let cur_l2 = self.load_l2(l2_offset)?[l2_idx];

        let is_writable_in_place = (cur_l2 & QCOW_OFLAG_COMPRESSED) == 0
            && (cur_l2 & QCOW_OFLAG_COPIED) != 0
            && (cur_l2 & L2_OFFSET_MASK) != 0
            && !(self.version >= 3 && (cur_l2 & QCOW_L2_ZERO) != 0);

        let host_offset = if is_writable_in_place {
            cur_l2 & L2_OFFSET_MASK
        } else {
            // Copy-on-write: read full cluster if partial write, then allocate new cluster.
            let mut full = if in_cluster == 0 && src.len() == self.cluster_size {
                vec![0u8; self.cluster_size]
            } else {
                let mut buf = vec![0u8; self.cluster_size];
                self.read_cluster_slice(guest_cluster, 0, &mut buf)?;
                buf
            };
            full[in_cluster..in_cluster + src.len()].copy_from_slice(src);
            let (cluster, new_offset) = self.alloc_cluster_offset()?;
            let fd = self.file.as_raw_fd();
            self.ring.write_all_at(fd, new_offset, &full)?;
            self.set_refcount(cluster, 1)?;
            let new_l2 = new_offset | QCOW_OFLAG_COPIED;
            if let Some(entries) = self.l2_cache.get_mut(&l2_offset) {
                entries[l2_idx] = new_l2;
                self.dirty_l2.insert(l2_offset);
            } else {
                self.flush_dirty_rb()?;
                self.ring.write_all_at(
                    fd,
                    l2_offset + (l2_idx as u64) * 8,
                    &new_l2.to_be_bytes(),
                )?;
            }
            // Release refcount of the previous cluster if it was a standard or compressed
            // cluster in this image (prevents leaked-cluster reports in `qemu-img check`).
            self.release_old_l2_refcount(cur_l2);
            return Ok(());
        };

        self.validate_cluster_offset(host_offset)?;
        self.ring.write_all_at(
            self.file.as_raw_fd(),
            host_offset + (in_cluster as u64),
            src,
        )?;
        Ok(())
    }

    fn release_old_l2_refcount(&mut self, cur_l2: u64) {
        if (cur_l2 & QCOW_OFLAG_COMPRESSED) != 0 {
            let csize_shift = 62 - (self.cluster_bits - 8);
            let coffset = cur_l2 & ((1u64 << csize_shift) - 1);
            let nb_csectors =
                ((cur_l2 >> csize_shift) & ((1u64 << (self.cluster_bits - 8)) - 1)) + 1;
            let csize = (nb_csectors * 512).saturating_sub(coffset & 511);
            let first_c = coffset >> self.cluster_bits;
            let last_c = coffset.saturating_add(csize.saturating_sub(1)) >> self.cluster_bits;
            for c in first_c..=last_c {
                let _ = self.dec_refcount(c);
            }
        } else {
            let old_off = cur_l2 & L2_OFFSET_MASK;
            if old_off >= (self.cluster_size as u64) {
                let _ = self.dec_refcount(old_off >> self.cluster_bits);
            }
        }
    }

    fn read_segments_direct(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
        let mut io_segs: Vec<IoSegment> = Vec::with_capacity(segs.len());
        let mut scratch: Vec<u8> = Vec::new();
        for &(pa, len, file_offset) in segs {
            ram.host_range(pa, len)?;
            if len == 0 {
                continue;
            }
            let mut done = 0usize;
            while done < len {
                let off = file_offset.checked_add(done as u64)?;
                let rem = len - done;
                if off >= self.virtual_size {
                    ram.fill_bytes(pa + done as u64, rem, 0)?;
                    break;
                }
                let guest_cluster = off >> self.cluster_bits;
                let in_cluster = (off as usize) & (self.cluster_size - 1);
                let max_rem = (self.virtual_size - off) as usize;
                let take = rem.min(self.cluster_size - in_cluster).min(max_rem);
                let Ok(entry) = self.l2_entry(guest_cluster) else {
                    return Some(false);
                };
                if (entry & QCOW_OFLAG_COMPRESSED) != 0 {
                    let Ok(full) = self.read_compressed_cluster(entry) else {
                        return Some(false);
                    };
                    ram.write_bytes(pa + done as u64, &full[in_cluster..in_cluster + take])?;
                } else if self.version >= 3 && (entry & QCOW_L2_ZERO) != 0 {
                    ram.fill_bytes(pa + done as u64, take, 0)?;
                } else {
                    let host_offset = entry & L2_OFFSET_MASK;
                    if host_offset != 0 {
                        if self.validate_cluster_offset(host_offset).is_err() {
                            return Some(false);
                        }
                        let Some(pos) = host_offset.checked_add(in_cluster as u64) else {
                            return Some(false);
                        };
                        io_segs.push(IoSegment {
                            ptr: ram.host_range(pa + done as u64, take)?,
                            len: take,
                            file_offset: pos,
                        });
                    } else if let Some(backing) = &mut self.backing {
                        scratch.resize(take, 0);
                        if backing.read_exact_bytes(off, &mut scratch).is_err() {
                            return Some(false);
                        }
                        ram.write_bytes(pa + done as u64, &scratch)?;
                    } else {
                        ram.fill_bytes(pa + done as u64, take, 0)?;
                    }
                }
                done += take;
            }
        }
        let ok = if io_segs.is_empty() {
            true
        } else {
            // SAFETY: Every pointer came from `ram.host_range(pa, len)` and `ram` outlives this call.
            unsafe { self.ring.rw_batch(self.file.as_raw_fd(), &io_segs, false) }.is_ok()
        };
        for &(pa, len, _) in segs {
            if len > 0 {
                ram.invalidate_code_range(pa, len);
            }
        }
        Some(ok)
    }

    fn write_segments_direct(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
        if self.read_only {
            return Some(false);
        }
        // Validate every guest RAM range and virtual offset upfront before mutating metadata.
        for &(pa, len, file_offset) in segs {
            ram.host_range(pa, len)?;
            if file_offset
                .checked_add(len as u64)
                .is_none_or(|end| end > self.virtual_size)
            {
                return Some(false);
            }
        }

        // Detect which guest clusters are completely overwritten sequentially `[0..cluster_size)`
        // by this request so newly allocated clusters skip zero-fill and copy-on-write reads.
        let mut full_clusters: HashMap<u64, usize> = HashMap::new();
        for &(_, len, file_offset) in segs {
            let mut done = 0usize;
            while done < len {
                let off = file_offset.checked_add(done as u64)?;
                let gc = off >> self.cluster_bits;
                let in_c = (off as usize) & (self.cluster_size - 1);
                let take = (len - done).min(self.cluster_size - in_c);
                full_clusters
                    .entry(gc)
                    .and_modify(|cov| {
                        if *cov == in_c {
                            *cov += take;
                        } else {
                            *cov = usize::MAX;
                        }
                    })
                    .or_insert_with(|| if in_c == 0 { take } else { usize::MAX });
                done += take;
            }
        }
        let is_full_overwrite = |gc: u64, cluster_size: usize| -> bool {
            full_clusters.get(&gc).copied() == Some(cluster_size)
        };

        let mut data_segs: Vec<IoSegment> = Vec::with_capacity(segs.len());
        let mut pending_allocs: Vec<(u64, u64, u64, usize, u64, u64)> = Vec::new();
        let mut pending_offsets: HashMap<u64, u64> = HashMap::new();
        // (guest_cluster, new_host_offset, l2_offset, l2_idx, cur_l2, new_cluster_idx)
        let mut cow_scratch: Vec<u8> = Vec::new();

        for &(pa, len, file_offset) in segs {
            let mut done = 0usize;
            while done < len {
                let off = file_offset.checked_add(done as u64)?;
                let gc = off >> self.cluster_bits;
                let in_c = (off as usize) & (self.cluster_size - 1);
                let take = (len - done).min(self.cluster_size - in_c);

                // Reuse cluster already allocated earlier in this same scatter-gather request.
                if let Some(&new_off) = pending_offsets.get(&gc) {
                    data_segs.push(IoSegment {
                        ptr: ram.host_range(pa + done as u64, take)?,
                        len: take,
                        file_offset: new_off + in_c as u64,
                    });
                    done += take;
                    continue;
                }

                let l1_idx = (gc / self.l2_entries as u64) as usize;
                let l2_idx = (gc % self.l2_entries as u64) as usize;
                let Ok(l2_offset) = self.ensure_l2_for_write(l1_idx) else {
                    return Some(false);
                };
                let Ok(cur_l2) = self.load_l2(l2_offset).map(|l2| l2[l2_idx]) else {
                    return Some(false);
                };
                let is_writable_in_place = (cur_l2 & QCOW_OFLAG_COMPRESSED) == 0
                    && (cur_l2 & QCOW_OFLAG_COPIED) != 0
                    && (cur_l2 & L2_OFFSET_MASK) != 0
                    && !(self.version >= 3 && (cur_l2 & QCOW_L2_ZERO) != 0);

                if is_writable_in_place {
                    let host_offset = cur_l2 & L2_OFFSET_MASK;
                    if self.validate_cluster_offset(host_offset).is_err() {
                        return Some(false);
                    }
                    data_segs.push(IoSegment {
                        ptr: ram.host_range(pa + done as u64, take)?,
                        len: take,
                        file_offset: host_offset + in_c as u64,
                    });
                } else if is_full_overwrite(gc, self.cluster_size) {
                    let Ok((cluster_idx, new_offset)) = self.alloc_cluster_offset() else {
                        return Some(false);
                    };
                    pending_allocs.push((gc, new_offset, l2_offset, l2_idx, cur_l2, cluster_idx));
                    pending_offsets.insert(gc, new_offset);
                    data_segs.push(IoSegment {
                        ptr: ram.host_range(pa + done as u64, take)?,
                        len: take,
                        file_offset: new_offset + in_c as u64,
                    });
                } else {
                    // Partial copy-on-write cluster: handle via single-cluster RMW helper.
                    cow_scratch.resize(take, 0);
                    ram.read_bytes(pa + done as u64, &mut cow_scratch)?;
                    if self.write_cluster_slice(gc, in_c, &cow_scratch).is_err() {
                        return Some(false);
                    }
                }
                done += take;
            }
        }

        // 1. Submit ALL data writes directly from guest RAM in one `io_uring_enter`.
        let fd = self.file.as_raw_fd();
        if !data_segs.is_empty()
            // SAFETY: Every pointer came from `ram.host_range` and `ram` outlives this call.
            && unsafe { self.ring.rw_batch(fd, &data_segs, true) }.is_err()
        {
            return Some(false);
        }

        // 2. Update cached refcount blocks and L2 tables in memory (flushed in strict
        //    refcount-then-L2 order on `flush()` / `Drop` / cache eviction).
        if !pending_allocs.is_empty() {
            for &(_, new_offset, l2_offset, l2_idx, cur_l2, cluster_idx) in &pending_allocs {
                if self.set_refcount(cluster_idx, 1).is_err() {
                    return Some(false);
                }
                let new_l2 = new_offset | QCOW_OFLAG_COPIED;
                if let Some(entries) = self.l2_cache.get_mut(&l2_offset) {
                    entries[l2_idx] = new_l2;
                    self.dirty_l2.insert(l2_offset);
                } else {
                    if self.flush_dirty_rb().is_err() {
                        return Some(false);
                    }
                    if self
                        .ring
                        .write_all_at(fd, l2_offset + (l2_idx as u64) * 8, &new_l2.to_be_bytes())
                        .is_err()
                    {
                        return Some(false);
                    }
                }
                // Release old cluster refcount immediately per committed entry so a
                // subsequent failure in this batch never leaks already-replaced clusters.
                self.release_old_l2_refcount(cur_l2);
            }
        }
        Some(true)
    }
}

impl BlockBackend for Qcow2Disk {
    fn sectors(&self) -> u64 {
        self.virtual_size / SECTOR
    }

    fn read_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
        self.read_segments_direct(ram, segs)
    }

    fn write_segments(&mut self, ram: &Ram, segs: &[(u64, usize, u64)]) -> Option<bool> {
        self.write_segments_direct(ram, segs)
    }

    fn flush(&mut self) -> bool {
        self.flush_metadata().is_ok() && self.ring.fdatasync(self.file.as_raw_fd()).is_ok()
    }
}

fn set_refcount_in_buf(buf: &mut [u8], idx: u64, refcount_bits: u32, val: u8) {
    if refcount_bits >= 8 {
        let bytes = (refcount_bits / 8) as usize;
        let pos = (idx as usize) * bytes;
        if pos + bytes <= buf.len() {
            buf[pos..pos + bytes - 1].fill(0);
            buf[pos + bytes - 1] = val;
        }
    } else {
        let per_byte = (8 / refcount_bits) as u64;
        let byte_off = (idx / per_byte) as usize;
        let shift = (idx % per_byte) as u32 * refcount_bits;
        let mask = ((1u8 << refcount_bits) - 1) << shift;
        if byte_off < buf.len() {
            buf[byte_off] = (buf[byte_off] & !mask) | ((val << shift) & mask);
        }
    }
}

fn parse_backing_format(
    ring: &mut IoRing,
    fd: std::os::fd::RawFd,
    start: u64,
    backing_offset: u64,
    file_len: u64,
) -> io::Result<Option<String>> {
    let mut pos = start;
    let limit = if backing_offset > start {
        backing_offset.min(file_len)
    } else {
        file_len
    };
    let mut ext_hdr = [0u8; 8];
    let mut count = 0usize;
    while pos + 8 <= limit && count < 64 {
        count += 1;
        ring.read_exact_at(fd, pos, &mut ext_hdr)?;
        let ext_type = u32::from_be_bytes(ext_hdr[0..4].try_into().unwrap());
        let ext_len = u32::from_be_bytes(ext_hdr[4..8].try_into().unwrap()) as u64;
        pos += 8;
        if ext_type == 0 {
            break;
        }
        let padded = ext_len
            .checked_next_multiple_of(8)
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "qcow2 extension overflow"))?;
        if pos.checked_add(padded).is_none_or(|end| end > limit) {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "qcow2 header extension out of bounds",
            ));
        }
        if ext_type == EXT_BACKING_FORMAT && ext_len <= 64 {
            let mut fmt_bytes = vec![0u8; ext_len as usize];
            ring.read_exact_at(fd, pos, &mut fmt_bytes)?;
            let fmt = String::from_utf8(fmt_bytes)
                .map_err(|_| Error::new(ErrorKind::InvalidData, "non-UTF8 backing format"))?;
            return Ok(Some(fmt));
        }
        pos += padded;
    }
    Ok(None)
}

fn resolve_backing_path(image: &Path, backing: &str) -> io::Result<PathBuf> {
    if backing.is_empty() || backing.contains('\0') {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "invalid qcow2 backing file path",
        ));
    }
    let image_dir = image
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()?;
    let bp = Path::new(backing);
    let candidate = if bp.is_absolute() {
        bp.to_path_buf()
    } else {
        image_dir.join(bp)
    };
    let canon = candidate.canonicalize()?;
    if !canon.starts_with(&image_dir) {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            "qcow2 backing file escapes image directory",
        ));
    }
    Ok(canon)
}

fn open_backing(
    path: &Path,
    format: Option<&str>,
    depth: usize,
    visited: &mut HashSet<(u64, u64)>,
) -> io::Result<BackingDisk> {
    match format {
        Some("qcow2") => Ok(BackingDisk::Qcow2(Box::new(Qcow2Disk::open_depth(
            path, true, depth, visited,
        )?))),
        Some("raw") => {
            let file = File::options()
                .read(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
                .open(path)?;
            let meta = file.metadata()?;
            if !meta.file_type().is_file() {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "qcow2 raw backing file must be a regular file",
                ));
            }
            if !visited.insert((meta.dev(), meta.ino())) {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "cyclic qcow2 backing file chain",
                ));
            }
            Ok(BackingDisk::Raw(RawDisk::new(file)?))
        }
        Some(other) => Err(Error::new(
            ErrorKind::Unsupported,
            format!("unsupported qcow2 backing format {other:?}"),
        )),
        None => Err(Error::new(
            ErrorKind::InvalidData,
            "qcow2 backing file requires an explicit backing format header extension",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("armemu-qcow2-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn qcow2_rw_compressed_and_backing_cow_match_qemu_img() {
        if Command::new("qemu-img").arg("--version").output().is_err() {
            return;
        }
        let dir = temp_dir("interop");
        let raw_base = dir.join("base.raw");
        let comp_qcow = dir.join("base-compressed.qcow2");
        let overlay = dir.join("overlay.qcow2");

        // Build a 1 MiB raw image with deterministic pattern spanning 16 clusters.
        let mut raw_data = vec![0u8; 1024 * 1024];
        for (i, b) in raw_data.iter_mut().enumerate() {
            // Mix compressible runs and varied bytes across clusters.
            *b = if (i / 65536) % 2 == 0 {
                ((i / 512) & 0xff) as u8
            } else {
                0x42
            };
        }
        std::fs::write(&raw_base, &raw_data).unwrap();

        // Convert to zlib-compressed QCOW2 v3.
        assert!(
            Command::new("qemu-img")
                .args(["convert", "-c", "-f", "raw", "-O", "qcow2"])
                .args([raw_base.to_str().unwrap(), comp_qcow.to_str().unwrap()])
                .status()
                .unwrap()
                .success()
        );

        // Read back the compressed image via Qcow2Disk and verify byte-for-byte.
        let mut base_disk = Qcow2Disk::open(&comp_qcow, true).unwrap();
        assert_eq!(base_disk.sectors(), 2048);
        let mut got = vec![0u8; raw_data.len()];
        base_disk.read_exact_bytes(0, &mut got).unwrap();
        assert_eq!(got, raw_data);

        // Create a CoW overlay backed by the compressed QCOW2 image.
        assert!(
            Command::new("qemu-img")
                .args(["create", "-f", "qcow2", "-F", "qcow2", "-b"])
                .arg(&comp_qcow)
                .arg(&overlay)
                .status()
                .unwrap()
                .success()
        );

        let ram = Ram::new(0x4000_0000, 2 << 20).unwrap();
        let mut ov = Qcow2Disk::open(&overlay, false).unwrap();
        // Partial write inside cluster 0 + full cluster write at cluster 3.
        let patch = [0xa5u8; 4096];
        ram.write_bytes(0x4000_0000, &patch).unwrap();
        let full_c3 = [0x3cu8; 65536];
        ram.write_bytes(0x4001_0000, &full_c3).unwrap();
        assert_eq!(
            ov.write_segments(
                &ram,
                &[(0x4000_0000, 4096, 512), (0x4001_0000, 65536, 3 * 65536)]
            ),
            Some(true)
        );
        assert!(ov.flush());
        drop(ov);

        // Verify `qemu-img check` accepts our modified QCOW2 image cleanly!
        let check = Command::new("qemu-img")
            .args(["check", overlay.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            check.status.success(),
            "qemu-img check failed: {}",
            String::from_utf8_lossy(&check.stderr)
        );

        // Re-open and verify patched + unpatched bytes match expected ground truth.
        let mut expected = raw_data;
        expected[512..512 + 4096].copy_from_slice(&patch);
        expected[3 * 65536..4 * 65536].copy_from_slice(&full_c3);
        let mut ov2 = Qcow2Disk::open(&overlay, true).unwrap();
        let mut verify = vec![0u8; expected.len()];
        ov2.read_exact_bytes(0, &mut verify).unwrap();
        assert_eq!(verify, expected);

        // Scatter-gather 32x 4 KiB descriptors covering 2 full clusters (clusters 4..6)
        // in one batched `write_segments`, then read back via `read_segments` and verify
        // both byte-exact round-trip and `qemu-img check`.
        let sg_data: Vec<u8> = (0..131072).map(|i| ((i * 73) ^ (i >> 5)) as u8).collect();
        ram.write_bytes(0x4004_0000, &sg_data).unwrap();
        let sg_segs: Vec<(u64, usize, u64)> = (0..32)
            .map(|i| {
                (
                    0x4004_0000 + (i as u64) * 4096,
                    4096,
                    4 * 65536 + (i as u64) * 4096,
                )
            })
            .collect();
        let mut ov3 = Qcow2Disk::open(&overlay, false).unwrap();
        assert_eq!(ov3.write_segments(&ram, &sg_segs), Some(true));
        // Overwrite in-place via scatter-gather batch as well.
        assert_eq!(ov3.write_segments(&ram, &sg_segs), Some(true));
        let rd_segs: Vec<(u64, usize, u64)> = (0..32)
            .map(|i| {
                (
                    0x4008_0000 + (i as u64) * 4096,
                    4096,
                    4 * 65536 + (i as u64) * 4096,
                )
            })
            .collect();
        assert_eq!(ov3.read_segments(&ram, &rd_segs), Some(true));
        let mut sg_back = vec![0u8; sg_data.len()];
        ram.read_bytes(0x4008_0000, &mut sg_back).unwrap();
        assert_eq!(sg_back, sg_data);
        assert!(ov3.flush());
        drop(ov3);

        let check2 = Command::new("qemu-img")
            .args(["check", overlay.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            check2.status.success(),
            "qemu-img check after SG batch failed: {}",
            String::from_utf8_lossy(&check2.stderr)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_corrupt_and_unsupported_qcow2_headers() {
        let dir = temp_dir("corrupt");
        let p = dir.join("bad.qcow2");
        // Too short.
        std::fs::write(&p, b"QFI\xfb").unwrap();
        assert!(Qcow2Disk::open(&p, true).is_err());
        // Bad magic.
        std::fs::write(&p, vec![0u8; 128]).unwrap();
        assert!(Qcow2Disk::open(&p, true).is_err());
        // Unsupported incompatible feature (zstd bit 3).
        let mut hdr = vec![0u8; 128];
        hdr[0..4].copy_from_slice(&QCOW_MAGIC.to_be_bytes());
        hdr[4..8].copy_from_slice(&3u32.to_be_bytes());
        hdr[20..24].copy_from_slice(&16u32.to_be_bytes());
        hdr[72..80].copy_from_slice(&(1u64 << 3).to_be_bytes());
        hdr[96..100].copy_from_slice(&4u32.to_be_bytes());
        hdr[100..104].copy_from_slice(&104u32.to_be_bytes());
        std::fs::write(&p, &hdr).unwrap();
        assert!(Qcow2Disk::open(&p, true).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_backing_escape_cycle_missing_format_and_oob_l2_offset() {
        let dir = temp_dir("security");
        let sub = dir.join("images");
        std::fs::create_dir_all(&sub).unwrap();
        let outside = dir.join("secret.raw");
        std::fs::write(&outside, b"TOP_SECRET_HOST_DATA").unwrap();

        let build_v3 =
            |backing: &str, backing_fmt: Option<&str>, l2_entry: Option<u64>| -> Vec<u8> {
                // cluster_bits = 12 (4096 bytes): cluster 0 = header, cluster 1 = L1, cluster 2 = refcount table, cluster 3 = L2
                let mut img = vec![0u8; 4 * 4096];
                img[0..4].copy_from_slice(&QCOW_MAGIC.to_be_bytes());
                img[4..8].copy_from_slice(&3u32.to_be_bytes());
                img[20..24].copy_from_slice(&12u32.to_be_bytes()); // cluster_bits = 12
                img[24..32].copy_from_slice(&(65536u64).to_be_bytes()); // virtual_size
                img[36..40].copy_from_slice(&1u32.to_be_bytes()); // l1_size
                img[40..48].copy_from_slice(&4096u64.to_be_bytes()); // l1_table_offset
                img[48..56].copy_from_slice(&8192u64.to_be_bytes()); // refcount_table_offset
                img[56..60].copy_from_slice(&1u32.to_be_bytes()); // refcount_table_clusters
                img[96..100].copy_from_slice(&4u32.to_be_bytes()); // refcount_order = 4
                img[100..104].copy_from_slice(&104u32.to_be_bytes()); // header_length
                let mut pos = 104usize;
                if let Some(fmt) = backing_fmt {
                    img[pos..pos + 4].copy_from_slice(&EXT_BACKING_FORMAT.to_be_bytes());
                    img[pos + 4..pos + 8].copy_from_slice(&(fmt.len() as u32).to_be_bytes());
                    pos += 8;
                    img[pos..pos + fmt.len()].copy_from_slice(fmt.as_bytes());
                    pos += fmt.len().next_multiple_of(8);
                    // End-of-extensions marker.
                    pos += 8;
                }
                if !backing.is_empty() {
                    img[8..16].copy_from_slice(&(pos as u64).to_be_bytes());
                    img[16..20].copy_from_slice(&(backing.len() as u32).to_be_bytes());
                    img[pos..pos + backing.len()].copy_from_slice(backing.as_bytes());
                }
                if let Some(l2_val) = l2_entry {
                    // L1[0] -> cluster 3 (offset 12288)
                    img[4096..4104].copy_from_slice(&(12288u64 | QCOW_OFLAG_COPIED).to_be_bytes());
                    img[12288..12296].copy_from_slice(&l2_val.to_be_bytes());
                }
                img
            };

        // 1. Backing file escaping image directory via `..` must be rejected.
        let esc = sub.join("escape.qcow2");
        std::fs::write(&esc, build_v3("../secret.raw", Some("raw"), None)).unwrap();
        assert_eq!(
            Qcow2Disk::open(&esc, true).err().unwrap().kind(),
            ErrorKind::PermissionDenied
        );

        // 2. Backing file missing explicit format extension must be rejected (no auto-probing).
        let local_raw = sub.join("local.raw");
        std::fs::write(&local_raw, vec![0u8; 4096]).unwrap();
        let nofmt = sub.join("nofmt.qcow2");
        std::fs::write(&nofmt, build_v3("local.raw", None, None)).unwrap();
        assert_eq!(
            Qcow2Disk::open(&nofmt, true).err().unwrap().kind(),
            ErrorKind::InvalidData
        );

        // 3. Self-referential backing cycle must fail immediately via inode cycle check.
        let cyc = sub.join("self.qcow2");
        std::fs::write(&cyc, build_v3("self.qcow2", Some("qcow2"), None)).unwrap();
        assert_eq!(
            Qcow2Disk::open(&cyc, true).err().unwrap().kind(),
            ErrorKind::InvalidData
        );

        // 4. Out-of-bounds L2 host_offset (1 TiB on a 16 KiB image) must fail on read and write
        //    without inflating the host file.
        let oob = sub.join("oob.qcow2");
        let huge_off = (1u64 << 40) | QCOW_OFLAG_COPIED;
        std::fs::write(&oob, build_v3("", None, Some(huge_off))).unwrap();
        let mut disk = Qcow2Disk::open(&oob, false).unwrap();
        let ram = Ram::new(0x4000_0000, 65536).unwrap();
        assert_eq!(
            disk.read_segments(&ram, &[(0x4000_0000, 512, 0)]),
            Some(false)
        );
        assert_eq!(
            disk.write_segments(&ram, &[(0x4000_0000, 512, 0)]),
            Some(false)
        );
        drop(disk);
        assert_eq!(std::fs::metadata(&oob).unwrap().len(), 4 * 4096);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refcount_buf_and_backing_format_pure_unit() {
        // Test set_refcount_in_buf across every supported refcount width (1..=64 bits).
        for bits in [1u32, 2, 4, 8, 16, 32, 64] {
            let mut buf = vec![0u8; 64];
            let val = if bits == 1 { 1 } else { 3 };
            set_refcount_in_buf(&mut buf, 0, bits, val);
            set_refcount_in_buf(&mut buf, 3, bits, val);
            // Clearing index 0 must leave index 3 intact.
            set_refcount_in_buf(&mut buf, 0, bits, 0);
            assert!(buf.iter().any(|&b| b != 0), "width {bits}: idx 3 cleared");
            set_refcount_in_buf(&mut buf, 3, bits, 0);
            assert!(buf.iter().all(|&b| b == 0), "width {bits}: residual bits");
            // Out-of-bounds index must never panic.
            set_refcount_in_buf(&mut buf, 10_000, bits, 1);
        }

        // Test parse_backing_format on synthetic QCOW2 header files via IoRing.
        let dir = temp_dir("ext");
        let mut ring = IoRing::new(8);
        let p_empty = dir.join("empty.bin");
        std::fs::write(&p_empty, vec![0u8; 256]).unwrap();
        let f_empty = File::open(&p_empty).unwrap();
        assert_eq!(
            parse_backing_format(&mut ring, f_empty.as_raw_fd(), 104, 0, 256).unwrap(),
            None
        );

        let mut hdr = vec![0u8; 256];
        // Unknown extension skipped, followed by EXT_BACKING_FORMAT = "qcow2".
        hdr[104..108].copy_from_slice(&0x1234_5678u32.to_be_bytes());
        hdr[108..112].copy_from_slice(&3u32.to_be_bytes()); // padded to 8 bytes
        hdr[120..124].copy_from_slice(&EXT_BACKING_FORMAT.to_be_bytes());
        hdr[124..128].copy_from_slice(&5u32.to_be_bytes());
        hdr[128..133].copy_from_slice(b"qcow2");
        let p_ok = dir.join("ok.bin");
        std::fs::write(&p_ok, &hdr).unwrap();
        let f_ok = File::open(&p_ok).unwrap();
        assert_eq!(
            parse_backing_format(&mut ring, f_ok.as_raw_fd(), 104, 0, 256)
                .unwrap()
                .as_deref(),
            Some("qcow2")
        );

        // Truncated extension length beyond end_off must error cleanly.
        let mut bad = vec![0u8; 128];
        bad[104..108].copy_from_slice(&EXT_BACKING_FORMAT.to_be_bytes());
        bad[108..112].copy_from_slice(&64u32.to_be_bytes());
        let p_bad = dir.join("bad.bin");
        std::fs::write(&p_bad, &bad).unwrap();
        let f_bad = File::open(&p_bad).unwrap();
        assert!(parse_backing_format(&mut ring, f_bad.as_raw_fd(), 104, 0, 128).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn three_level_backing_chain_cow_and_cross_cluster_io_match_qemu_img() {
        if std::process::Command::new("qemu-img")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let dir = temp_dir("chain3");
        let base_raw = dir.join("base.raw");
        let mid_qcow = dir.join("mid.qcow2");
        let top_qcow = dir.join("top.qcow2");

        // 512 KiB base raw filled with deterministic pattern.
        let mut base = vec![0u8; 512 * 1024];
        for (i, b) in base.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31)) ^ (i >> 8)) as u8;
        }
        std::fs::write(&base_raw, &base).unwrap();

        let status = std::process::Command::new("qemu-img")
            .args([
                "create",
                "-f",
                "qcow2",
                "-b",
                "base.raw",
                "-F",
                "raw",
                mid_qcow.to_str().unwrap(),
            ])
            .status()
            .expect("qemu-img required");
        assert!(status.success());

        // Write cluster 1 (64 KiB..128 KiB) into mid_qcow via armemu's Qcow2Disk.
        let mid_patch: Vec<u8> = (0..65536).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        {
            let mut mid = Qcow2Disk::open(&mid_qcow, false).unwrap();
            let ram = Ram::new(0x4000_0000, 128 * 1024).unwrap();
            ram.write_bytes(0x4000_0000, &mid_patch).unwrap();
            assert_eq!(
                mid.write_segments(&ram, &[(0x4000_0000, 65536, 65536)]),
                Some(true)
            );
            assert!(mid.flush());
        }

        // Create top_qcow backed by mid_qcow (3-level chain: top -> mid -> base.raw).
        let status = std::process::Command::new("qemu-img")
            .args([
                "create",
                "-f",
                "qcow2",
                "-b",
                "mid.qcow2",
                "-F",
                "qcow2",
                top_qcow.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success());

        // Perform a cross-cluster write straddling cluster 0/1/2 (offset 64 KiB - 512, len 66560)
        // in top_qcow, then verify both armemu reads and `qemu-img check` + `qemu-img convert`.
        let mut expected = base.clone();
        expected[65536..131072].copy_from_slice(&mid_patch);
        let top_patch: Vec<u8> = (0..66560).map(|i| ((i * 13 + 0xA5) & 0xff) as u8).collect();
        expected[65024..65024 + 66560].copy_from_slice(&top_patch);

        {
            let mut top = Qcow2Disk::open(&top_qcow, false).unwrap();
            let ram = Ram::new(0x4000_0000, 512 * 1024).unwrap();
            ram.write_bytes(0x4000_0000, &top_patch).unwrap();
            assert_eq!(
                top.write_segments(&ram, &[(0x4000_0000, top_patch.len(), 65024)]),
                Some(true)
            );
            assert!(top.flush());

            // Read back full 512 KiB via Qcow2Disk and compare byte-for-byte.
            assert_eq!(
                top.read_segments(&ram, &[(0x4000_0000, 512 * 1024, 0)]),
                Some(true)
            );
            let mut got = vec![0u8; 512 * 1024];
            ram.read_bytes(0x4000_0000, &mut got).unwrap();
            assert_eq!(got, expected);
        }

        // Independently validate with `qemu-img check` and flatten with `qemu-img convert`.
        for img in [&mid_qcow, &top_qcow] {
            let chk = std::process::Command::new("qemu-img")
                .args(["check", img.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                chk.status.success(),
                "qemu-img check failed: {}",
                String::from_utf8_lossy(&chk.stdout)
            );
        }
        let flat = dir.join("flat.raw");
        let conv = std::process::Command::new("qemu-img")
            .args([
                "convert",
                "-f",
                "qcow2",
                "-O",
                "raw",
                top_qcow.to_str().unwrap(),
                flat.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(conv.success());
        assert_eq!(std::fs::read(&flat).unwrap(), expected);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
