// SPDX-License-Identifier: AGPL-3.0-only

//! Content-addressed NVMe block store (requirements §5, E2/E3).
//!
//! Stores sealed KV blocks, SSM snapshots and tail records as individual
//! files addressed by their 128-bit chain key:
//! `<root>/<model_hash_prefix>/<key[0..2]>/<key_hex>.<kind>`.
//!
//! A record with an existing key is never written twice (NVM-3). Writes
//! are atomic — tmp file, `fdatasync`, `rename` (NVM-5) — and O_DIRECT
//! with 4-KiB-aligned buffers where the filesystem supports it, falling
//! back to buffered I/O otherwise (dev-container seccomp / tmpfs;
//! NVM-4's fallback arm). Reads validate the header binding (NVM-7) and
//! the payload checksum (NVM-6); invalid files are deleted on sight.
//!
//! CPU-only by design: payloads arrive as host buffers (the scheduler
//! does the D2H copy) and keys as raw `[u8; 16]`, so the store has no
//! dependency on spark-runtime or CUDA.

mod fsio;
mod gc;
mod header;
mod index;
mod retain;
mod sweep;
mod writer;

pub use gc::GcOutcome;
pub use header::{ALIGN, AlignedBuf, FORMAT_VERSION, HEADER_LEN, Header, Kind, align_up};
pub use index::IndexEntry;
pub use writer::{StoreWriter, WriteJob};

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use xxhash_rust::xxh3::xxh3_64;

use fsio::{read_header, walk_files, write_direct};
use index::Index;

/// Store configuration. All values are explicit (PCND) — the CLI layer
/// owns the defaults.
#[derive(Clone)]
pub struct BlockStoreConfig {
    /// Root directory (`--nvme-cache-dir`).
    pub root: PathBuf,
    /// Model hash binding every record (snapshot `model_version_hash`
    /// domain — covers checkpoint revision).
    pub model_hash: [u8; 32],
    /// KV layout hash (dtypes, geometry, block size, RoPE, format).
    pub layout_hash: [u8; 32],
    /// How long a record is kept past its last use when the session that
    /// used it asked for nothing else (`session_ttl_hours`).
    pub session_ttl: Duration,
    /// Free-space floor in percent of the filesystem (`nvme_min_free_pct`).
    pub min_free_pct: u8,
    /// Daily write budget in bytes; exceeded → warn (NVM-12). None = off.
    pub write_budget_per_day: Option<u64>,
}

/// Read result: validated header + payload.
pub struct StoreRecord {
    pub header: Header,
    pub payload: Vec<u8>,
}

/// Telemetry snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoreStats {
    pub entries: usize,
    pub total_bytes: u64,
    pub written_today: u64,
    pub free_bytes: u64,
    pub fs_total_bytes: u64,
    /// Records deleted before their deadline because the filesystem ran
    /// below its free-space floor, since the store was opened.
    pub pressure_evicted_total: u64,
}

pub struct BlockStore {
    cfg: BlockStoreConfig,
    model_dir: PathBuf,
    index: Mutex<Index>,
    index_path: PathBuf,
    /// Free/total bytes of the filesystem at `root`. Swappable for tests.
    free_space: fn(&Path) -> (u64, u64),
    /// Set once the daily budget warning fired for the current day.
    budget_warned_day: Mutex<u64>,
    /// Deadlines asked for records that are still in the write queue,
    /// applied when the record arrives (see [`BlockStore::retain`]).
    pending_keep: Mutex<std::collections::HashMap<[u8; 16], u64>>,
    pressure_evicted_total: std::sync::atomic::AtomicU64,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)] // statvfs field widths differ per target
fn fs_free_space(path: &Path) -> (u64, u64) {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap_or_default();
    // SAFETY: statvfs writes into the zeroed out-param on success only.
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut st) == 0 {
            let frsize = if st.f_frsize > 0 {
                st.f_frsize
            } else {
                st.f_bsize
            } as u64;
            (st.f_bavail as u64 * frsize, st.f_blocks as u64 * frsize)
        } else {
            (u64::MAX, u64::MAX)
        }
    }
}

#[cfg(not(unix))]
fn fs_free_space(_path: &Path) -> (u64, u64) {
    (u64::MAX, u64::MAX)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

impl BlockStore {
    /// Open (or create) the store: set up directories, delete leftover
    /// tmp files (NVM-5), load the index file or rebuild it by scanning
    /// (NVM-8, mtime fallback).
    pub fn open(cfg: BlockStoreConfig) -> Result<BlockStore> {
        let model_dir = cfg.root.join(hex(&cfg.model_hash[..8]));
        std::fs::create_dir_all(&model_dir)
            .with_context(|| format!("create {}", model_dir.display()))?;
        let index_path = model_dir.join("index.atlbsix");

        // NVM-5: tmp files are half-written records from a crash.
        let mut tmp_removed = 0usize;
        for entry in walk_files(&model_dir) {
            if entry.extension().and_then(|e| e.to_str()) == Some("tmp") {
                let _ = std::fs::remove_file(&entry);
                tmp_removed += 1;
            }
        }
        if tmp_removed > 0 {
            tracing::info!("block-store: removed {tmp_removed} leftover tmp file(s)");
        }

        let index = match Index::load(&index_path) {
            Ok(idx) => {
                tracing::info!(
                    "block-store: index loaded ({} entries, {})",
                    idx.len(),
                    model_dir.display(),
                );
                idx
            }
            Err(e) => {
                if index_path.exists() {
                    tracing::warn!("block-store: index file unreadable ({e:#}); rescanning");
                } else {
                    tracing::info!(
                        "block-store: no index file; scanning {}",
                        model_dir.display()
                    );
                }
                Self::scan(&model_dir)?
            }
        };

        Ok(BlockStore {
            model_dir,
            index: Mutex::new(index),
            index_path,
            cfg,
            free_space: fs_free_space,
            budget_warned_day: Mutex::new(u64::MAX),
            pending_keep: Mutex::new(std::collections::HashMap::new()),
            pressure_evicted_total: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Directory scan fallback: read every record header; `last_access`
    /// comes from the file mtime (NVM-8).
    fn scan(model_dir: &Path) -> Result<Index> {
        let mut idx = Index::default();
        let mut invalid = 0usize;
        for path in walk_files(model_dir) {
            let Some(kind) = path
                .extension()
                .and_then(|e| e.to_str())
                .and_then(Kind::from_ext)
            else {
                continue;
            };
            match read_header(&path) {
                Ok(h) if h.kind == kind => {
                    let meta = std::fs::metadata(&path)?;
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    idx.insert(
                        h.key,
                        IndexEntry {
                            kind,
                            pred: h.pred,
                            file_len: meta.len(),
                            token_count: h.token_count,
                            last_access: mtime,
                            keep_until: 0,
                        },
                    );
                }
                _ => {
                    invalid += 1;
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        if invalid > 0 {
            tracing::warn!("block-store scan: deleted {invalid} invalid record file(s)");
        }
        tracing::info!("block-store scan: {} record(s) indexed", idx.len());
        Ok(idx)
    }

    fn record_path(&self, key: &[u8; 16], kind: Kind) -> PathBuf {
        let k = hex(key);
        self.model_dir
            .join(&k[..2])
            .join(format!("{k}.{}", kind.ext()))
    }

    /// NVM-3: whether a record exists (used by the persist queue to skip
    /// writes, and by KV-7 eviction as the "is persisted" predicate).
    pub fn contains(&self, key: &[u8; 16], kind: Kind) -> bool {
        self.index.lock().expect("index lock").contains(key, kind)
    }

    /// Index entry for a key (no file I/O) — the session-state probe
    /// reads token counts from here.
    pub fn entry(&self, key: &[u8; 16], kind: Kind) -> Option<IndexEntry> {
        self.index
            .lock()
            .expect("index lock")
            .get(key, kind)
            .copied()
    }

    /// A use of the chain ending at `key` without reading payload
    /// (NVM-9): recency now, deadline the default lifetime from now.
    pub fn touch(&self, key: &[u8; 16]) {
        let now = now_secs();
        let until = now.saturating_add(self.cfg.session_ttl.as_secs());
        self.index
            .lock()
            .expect("index lock")
            .keep_chain(key, now, until);
    }

    /// Write a record (atomically, O_DIRECT where possible) and sync it.
    /// Returns `false` when the key already existed and nothing was
    /// written (NVM-3 — recency is refreshed instead).
    pub fn put(
        &self,
        kind: Kind,
        key: [u8; 16],
        pred: [u8; 16],
        token_count: u32,
        payload: &[u8],
    ) -> Result<bool> {
        self.put_with(kind, key, pred, token_count, payload, true)
    }

    /// [`put`](Self::put) without the per-record sync, for the write queue:
    /// a sync per record limits the store to ≈ 220 records/s (55 MB/s at
    /// 244-KiB blocks, measured on the GB10's NVMe; 1.2 GB/s without). The
    /// queue calls [`sync_written`](Self::sync_written) when it runs empty.
    /// A record lost to a crash before that is a cache miss; one written
    /// partially fails its checksum on read and is deleted (NVM-6).
    pub fn put_unsynced(
        &self,
        kind: Kind,
        key: [u8; 16],
        pred: [u8; 16],
        token_count: u32,
        payload: &[u8],
    ) -> Result<bool> {
        self.put_with(kind, key, pred, token_count, payload, false)
    }

    /// Flush everything written to the store's filesystem to the device.
    pub fn sync_written(&self) {
        let Ok(dir) = std::fs::File::open(&self.model_dir) else {
            return;
        };
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: `dir` is an open descriptor for the call's duration.
            if unsafe { libc::syncfs(dir.as_raw_fd()) } == 0 {
                return;
            }
        }
        let _ = dir.sync_all();
    }

    fn put_with(
        &self,
        kind: Kind,
        key: [u8; 16],
        pred: [u8; 16],
        token_count: u32,
        payload: &[u8],
        sync: bool,
    ) -> Result<bool> {
        let now = now_secs();
        {
            let mut idx = self.index.lock().expect("index lock");
            if idx.contains(&key, kind) {
                idx.keep_chain(&key, now, self.deadline_for_new(&key, now));
                return Ok(false);
            }
        }

        let header = Header {
            kind,
            model_hash: self.cfg.model_hash,
            layout_hash: self.cfg.layout_hash,
            key,
            pred,
            token_count,
            payload_len: payload.len() as u64,
            payload_xxh3: xxh3_64(payload),
        };
        let mut buf = AlignedBuf::zeroed(HEADER_LEN + payload.len());
        header.encode_into(buf.as_mut_slice());
        buf.as_mut_slice()[HEADER_LEN..].copy_from_slice(payload);

        let path = self.record_path(&key, kind);
        let dir = path.parent().expect("record path has parent");
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let tmp = path.with_extension("tmp");
        write_direct(&tmp, &buf, sync).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;

        let file_len = buf.aligned_len() as u64;
        {
            let mut idx = self.index.lock().expect("index lock");
            idx.insert(
                key,
                IndexEntry {
                    kind,
                    pred,
                    file_len,
                    token_count,
                    last_access: now,
                    keep_until: self.deadline_for_new(&key, now),
                },
            );
            idx.record_written(file_len, now);
            self.check_write_budget(&idx);
        }
        Ok(true)
    }

    /// Read + validate a record. Any header-binding failure (NVM-7) or
    /// payload-checksum failure (NVM-6) deletes the file and returns
    /// `None` — the caller's restore chain ends here and recomputes.
    pub fn get(&self, key: &[u8; 16], kind: Kind) -> Option<StoreRecord> {
        let path = self.record_path(key, kind);
        let mut data = Vec::new();
        match std::fs::File::open(&path).and_then(|mut f| f.read_to_end(&mut data)) {
            Ok(_) => {}
            Err(_) => {
                // File missing but indexed → index is stale; drop the entry.
                self.index.lock().expect("index lock").remove(key, kind);
                return None;
            }
        }
        let invalidate = |why: &str| {
            tracing::warn!("block-store: invalidating {} ({why})", path.display());
            let _ = std::fs::remove_file(&path);
            self.index.lock().expect("index lock").remove(key, kind);
        };
        let header = match Header::decode(&data) {
            Ok(h) => h,
            Err(e) => {
                invalidate(&format!("header: {e}"));
                return None;
            }
        };
        if header.model_hash != self.cfg.model_hash
            || header.layout_hash != self.cfg.layout_hash
            || header.kind != kind
            || header.key != *key
        {
            invalidate("model/layout/key binding mismatch");
            return None;
        }
        let plen = header.payload_len as usize;
        if data.len() < HEADER_LEN + plen {
            invalidate("payload truncated");
            return None;
        }
        let payload = &data[HEADER_LEN..HEADER_LEN + plen];
        if xxh3_64(payload) != header.payload_xxh3 {
            invalidate("payload checksum mismatch");
            return None;
        }
        self.index
            .lock()
            .expect("index lock")
            .touch_chain(key, now_secs());
        Some(StoreRecord {
            header,
            payload: payload.to_vec(),
        })
    }

    /// Persist the index when dirty (called every ~60 s by the writer
    /// thread; NVM-8).
    pub fn persist_index(&self) -> Result<()> {
        let mut idx = self.index.lock().expect("index lock");
        if idx.dirty {
            idx.save(&self.index_path)?;
        }
        Ok(())
    }

    pub fn stats(&self) -> StoreStats {
        let idx = self.index.lock().expect("index lock");
        let (free, total) = (self.free_space)(&self.cfg.root);
        StoreStats {
            entries: idx.len(),
            total_bytes: idx.total_bytes(),
            written_today: idx.written_today,
            free_bytes: free,
            fs_total_bytes: total,
            pressure_evicted_total: self
                .pressure_evicted_total
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    fn check_write_budget(&self, idx: &Index) {
        let Some(budget) = self.cfg.write_budget_per_day else {
            return;
        };
        if idx.written_today > budget {
            let mut warned = self.budget_warned_day.lock().expect("budget lock");
            if *warned != idx.budget_day {
                *warned = idx.budget_day;
                tracing::warn!(
                    written_gb = idx.written_today as f64 / 1e9,
                    budget_gb = budget as f64 / 1e9,
                    "block-store: daily NVMe write budget exceeded (NVM-12)"
                );
            }
        }
    }

    #[cfg(test)]
    fn set_free_space_probe(&mut self, f: fn(&Path) -> (u64, u64)) {
        self.free_space = f;
    }
}

#[cfg(test)]
mod tests;
