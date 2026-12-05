// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_MTP_TIMING=1`: how long a token-serial verify takes on the host
//! until every kernel is queued (n-gram rows read, launches issued) against
//! the time until its argmax is back. Enqueue close to the total means the
//! step waits on the host (launches, reads), and a CUDA graph or a row
//! cache would pay; a much larger total means the GPU work dominates. One
//! summary line every [`PERIOD`] verifies; no effect when unset.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const PERIOD: u64 = 25;

static ENQUEUE_US: AtomicU64 = AtomicU64::new(0);
static TOTAL_US: AtomicU64 = AtomicU64::new(0);
static COUNT: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| std::env::var("ATLAS_MTP_TIMING").ok().as_deref() == Some("1"))
}

pub(super) fn record(enqueued: Duration, total: Duration) {
    if !enabled() {
        return;
    }
    let us = |d: Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
    ENQUEUE_US.fetch_add(us(enqueued), Ordering::Relaxed);
    TOTAL_US.fetch_add(us(total), Ordering::Relaxed);
    if (COUNT.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(PERIOD) {
        let per = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / 1000.0 / PERIOD as f64;
        let (enqueue, total) = (per(&ENQUEUE_US), per(&TOTAL_US));
        tracing::info!(
            "serial verify timing [{PERIOD} verifies]: enqueue {enqueue:.2} ms, total {total:.2} ms"
        );
    }
}
