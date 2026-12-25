// SPDX-License-Identifier: AGPL-3.0-only

//! What happened to prefill steps that had two or more streams: stacked in
//! one forward, refused before any stream was touched, or given up midway.
//! Process-wide counters, read by the server's `/internal/state`, so a node
//! shows whether stacked prefill is taken without its log.

use std::sync::atomic::{AtomicU64, Ordering};

static GROUPS: AtomicU64 = AtomicU64::new(0);
static STACKED: AtomicU64 = AtomicU64::new(0);
static INELIGIBLE: AtomicU64 = AtomicU64::new(0);
static BAILED: AtomicU64 = AtomicU64::new(0);
static TOKEN_SERIAL: AtomicU64 = AtomicU64::new(0);
static LAST_REASON: parking_lot::Mutex<String> = parking_lot::Mutex::new(String::new());

/// Whether prompts that arrive together are prefilled in one stacked
/// forward: `ATLAS_PREFILL_CODISPATCH=1`. Off unless set.
pub fn enabled() -> bool {
    std::env::var("ATLAS_PREFILL_CODISPATCH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// The scheduler held two or more new requests back to prefill them together.
pub fn group_formed() {
    GROUPS.fetch_add(1, Ordering::Relaxed);
}

/// A step ran all its streams in one stacked forward.
pub fn stacked() {
    STACKED.fetch_add(1, Ordering::Relaxed);
}

/// The stacked path was not taken; the streams ran one after the other.
pub fn ineligible(reason: String) {
    INELIGIBLE.fetch_add(1, Ordering::Relaxed);
    *LAST_REASON.lock() = reason;
}

/// The stacked path started and gave up; the streams ran one after the other.
pub fn bailed(reason: String) {
    BAILED.fetch_add(1, Ordering::Relaxed);
    *LAST_REASON.lock() = reason;
}

/// A token-serial family (its own prefill path) ran the streams in turn.
pub fn token_serial() {
    TOKEN_SERIAL.fetch_add(1, Ordering::Relaxed);
}

/// Counters since process start and the reason of the last step that was
/// not stacked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub enabled: bool,
    pub groups: u64,
    pub stacked: u64,
    pub ineligible: u64,
    pub bailed: u64,
    pub token_serial: u64,
    pub last_reason: String,
}

pub fn snapshot() -> Snapshot {
    Snapshot {
        enabled: enabled(),
        groups: GROUPS.load(Ordering::Relaxed),
        stacked: STACKED.load(Ordering::Relaxed),
        ineligible: INELIGIBLE.load(Ordering::Relaxed),
        bailed: BAILED.load(Ordering::Relaxed),
        token_serial: TOKEN_SERIAL.load(Ordering::Relaxed),
        last_reason: LAST_REASON.lock().clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_that_was_not_stacked_leaves_its_reason() {
        let before = snapshot();
        stacked();
        ineligible("chunk lengths differ".into());
        bailed("stream 1 hit the cache".into());
        let after = snapshot();
        assert!(after.stacked > before.stacked);
        assert!(after.ineligible > before.ineligible);
        assert!(after.bailed > before.bailed);
        assert_eq!(after.last_reason, "stream 1 hit the cache");
    }
}
