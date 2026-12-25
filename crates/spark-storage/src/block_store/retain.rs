// SPDX-License-Identifier: AGPL-3.0-only

//! How long a record is kept: the deadline a session asks for its chain
//! (`X-Atlas-Session-Retention-H` at the API), or the store's default
//! lifetime. Deadlines only ever move forward, so data shared by several
//! sessions stays as long as any of them needs it.

use std::time::Duration;

use super::{BlockStore, now_secs};

/// Bound of [`BlockStore::retain`]'s memory of queued records.
const PENDING_KEEP_MAX: usize = 1 << 16;

impl BlockStore {
    /// A session used the records of `keys` (its chain, in any order) and
    /// wants them kept for `keep` from now; `None` asks for the default
    /// lifetime. A record another session needs longer keeps the longer
    /// deadline. Keys whose record is still in the write queue get the
    /// deadline when the record arrives.
    pub fn retain(&self, keys: &[[u8; 16]], keep: Option<Duration>) {
        let now = now_secs();
        let until = now.saturating_add(keep.unwrap_or(self.cfg.session_ttl).as_secs());
        let mut missing = Vec::new();
        {
            let mut idx = self.index.lock().expect("index lock");
            for key in keys {
                if !idx.keep_key(key, now, until) {
                    missing.push(*key);
                }
            }
        }
        if missing.is_empty() {
            return;
        }
        let mut pending = self.pending_keep.lock().expect("pending lock");
        if pending.len() + missing.len() > PENDING_KEEP_MAX {
            // Deadlines that passed, or whose record never arrived.
            pending.retain(|_, u| *u >= now);
            if pending.len() + missing.len() > PENDING_KEEP_MAX {
                pending.clear();
            }
        }
        for key in missing {
            let slot = pending.entry(key).or_insert(0);
            *slot = (*slot).max(until);
        }
    }

    /// Deadline of a record written now: what a session asked for while
    /// the record was queued, else the default lifetime.
    pub(super) fn deadline_for_new(&self, key: &[u8; 16], now: u64) -> u64 {
        self.pending_keep
            .lock()
            .expect("pending lock")
            .get(key)
            .copied()
            .filter(|u| *u > now)
            .unwrap_or_else(|| now.saturating_add(self.cfg.session_ttl.as_secs()))
    }
}
