// SPDX-License-Identifier: AGPL-3.0-only

//! TTL expiry in the store directories of the models that are NOT loaded.
//!
//! [`BlockStore::run_gc`] works on the index of the loaded model. With one
//! model in memory at a time, the records of every other model would
//! otherwise outlive the TTL until that model is loaded again — and those
//! of a model (or checkpoint revision, or KV layout) that never comes back
//! would stay for good. This pass walks the sibling directories under the
//! store root and deletes the records whose last access is older than the
//! TTL. Last access is the directory's index entry (kept up to date while
//! that model was loaded), or the file's mtime where no entry exists.

use std::path::Path;
use std::time::UNIX_EPOCH;

use super::header::Kind;
use super::index::Index;
use super::{BlockStore, GcOutcome, now_secs, walk_files};

/// A store directory is named by 8 bytes of the model hash in hex; nothing
/// else under the root is touched.
fn is_store_dir(name: &str) -> bool {
    name.len() == 16 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn key_of(path: &Path) -> Option<[u8; 16]> {
    let stem = path.file_stem()?.to_str()?;
    if stem.len() != 32 {
        return None;
    }
    let mut key = [0u8; 16];
    for (i, b) in key.iter_mut().enumerate() {
        *b = u8::from_str_radix(stem.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(key)
}

impl BlockStore {
    /// Expire the records of every other model's directory. `expired` and
    /// `bytes_freed` of the result are filled.
    pub fn sweep_other_models(&self) -> GcOutcome {
        self.sweep_other_models_at(now_secs())
    }

    pub(super) fn sweep_other_models_at(&self, now: u64) -> GcOutcome {
        let ttl = self.cfg.session_ttl.as_secs();
        let mut out = GcOutcome::default();
        let Ok(dirs) = std::fs::read_dir(&self.cfg.root) else {
            return out;
        };
        for dir in dirs.flatten().map(|d| d.path()) {
            let named = dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_store_dir);
            if !named || !dir.is_dir() || dir == self.model_dir {
                continue;
            }
            let index_path = dir.join("index.atlbsix");
            let mut index = Index::load(&index_path).ok();
            let mut left = 0usize;
            for path in walk_files(&dir) {
                let Some(kind) = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .and_then(Kind::from_ext)
                else {
                    continue;
                };
                let Ok(meta) = std::fs::metadata(&path) else {
                    continue;
                };
                let key = key_of(&path);
                let indexed = key
                    .and_then(|k| index.as_ref().and_then(|i| i.get(&k, kind)))
                    .map(|e| e.deadline(ttl));
                let deadline = indexed.unwrap_or_else(|| {
                    meta.modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_secs())
                        .saturating_add(ttl)
                });
                if now <= deadline {
                    left += 1;
                    continue;
                }
                if std::fs::remove_file(&path).is_err() {
                    left += 1;
                    continue;
                }
                out.expired += 1;
                out.bytes_freed += meta.len();
                if let (Some(k), Some(i)) = (key, index.as_mut()) {
                    i.remove(&k, kind);
                }
            }
            if left == 0 {
                // Nothing of this model is left: drop the index and the
                // (now empty) directories. `remove_dir` refuses a directory
                // that still holds anything.
                let _ = std::fs::remove_file(&index_path);
                if let Ok(subs) = std::fs::read_dir(&dir) {
                    for sub in subs.flatten() {
                        let _ = std::fs::remove_dir(sub.path());
                    }
                }
                let _ = std::fs::remove_dir(&dir);
            } else if let Some(i) = index.as_mut().filter(|i| i.dirty)
                && let Err(e) = i.save(&index_path)
            {
                tracing::warn!("block-store sweep: index of {}: {e:#}", dir.display());
            }
        }
        if out.expired > 0 {
            tracing::info!(
                expired = out.expired,
                freed_mb = out.bytes_freed / (1 << 20),
                "block-store GC (other models)"
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BlockStore, BlockStoreConfig, Kind, now_secs};
    use std::path::Path;
    use std::time::Duration;

    const DAY: u64 = 86_400;

    fn cfg(root: &Path, model: u8) -> BlockStoreConfig {
        BlockStoreConfig {
            root: root.to_path_buf(),
            model_hash: [model; 32],
            layout_hash: [9; 32],
            session_ttl: Duration::from_secs(30 * DAY),
            min_free_pct: 0,
            write_budget_per_day: None,
        }
    }

    fn records(dir: &Path) -> usize {
        super::walk_files(dir)
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e != "atlbsix"))
            .count()
    }

    #[test]
    fn expires_records_of_models_that_are_not_loaded() {
        let root = tempfile::tempdir().unwrap();
        // Model 1 wrote two chains and was unloaded (index persisted).
        let other = BlockStore::open(cfg(root.path(), 1)).unwrap();
        other.put(Kind::Kv, [1; 16], [0; 16], 16, &[1; 10]).unwrap();
        other.put(Kind::Kv, [2; 16], [0; 16], 16, &[2; 10]).unwrap();
        other.persist_index().unwrap();
        let other_dir = other.model_dir.clone();
        drop(other);
        // Model 2 is loaded and has a record of its own.
        let active = BlockStore::open(cfg(root.path(), 2)).unwrap();
        active
            .put(Kind::Kv, [3; 16], [0; 16], 16, &[3; 10])
            .unwrap();
        // A foreign directory under the root is never touched.
        let foreign = root.path().join("lost+found");
        std::fs::create_dir(&foreign).unwrap();
        std::fs::write(foreign.join("x.kv"), b"x").unwrap();

        let now = now_secs();
        assert_eq!(active.sweep_other_models_at(now + 29 * DAY).expired, 0);
        assert_eq!(records(&other_dir), 2);

        let out = active.sweep_other_models_at(now + 31 * DAY);
        assert_eq!(out.expired, 2);
        assert!(out.bytes_freed > 0);
        assert!(!other_dir.exists(), "emptied store directory is removed");
        assert!(
            active.contains(&[3; 16], Kind::Kv),
            "loaded model untouched"
        );
        assert!(foreign.join("x.kv").exists());
    }

    #[test]
    fn keeps_recent_records_and_rewrites_the_index() {
        let root = tempfile::tempdir().unwrap();
        let other = BlockStore::open(cfg(root.path(), 1)).unwrap();
        other.put(Kind::Kv, [1; 16], [0; 16], 16, &[1; 10]).unwrap();
        other.put(Kind::Kv, [2; 16], [0; 16], 16, &[2; 10]).unwrap();
        {
            let mut idx = other.index.lock().unwrap();
            let mut e = *idx.get(&[1; 16], Kind::Kv).unwrap();
            e.last_access = 1; // long ago; the file's mtime is now
            e.keep_until = 1;
            idx.insert([1; 16], e);
        }
        other.persist_index().unwrap();
        drop(other);
        let active = BlockStore::open(cfg(root.path(), 2)).unwrap();
        assert_eq!(active.sweep_other_models().expired, 1);

        // Loading model 1 again finds exactly the surviving record.
        let again = BlockStore::open(cfg(root.path(), 1)).unwrap();
        assert!(!again.contains(&[1; 16], Kind::Kv));
        assert!(again.contains(&[2; 16], Kind::Kv));
    }
}
