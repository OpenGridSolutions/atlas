// SPDX-License-Identifier: AGPL-3.0-only

//! Process-global KV-pool residency counters for /v1/stats (Plan.md
//! Phase S).
//!
//! These are the numbers of the MAIN model's pool: one per process, so a
//! global is the honest representation — the same pattern as
//! `gpu::baseline_free_bytes`. A second model in the process (a sidecar)
//! is built inside [`Unreported`]: its pool and its budget stay out of
//! these numbers, for the pool's whole life. The pool publishes its totals at
//! construction, the free-block count on every free-list mutation
//! (single mutator thread — the scheduler — so Relaxed stores suffice
//! and the value is always `free_blocks.len()`, never an incremental
//! delta that could drift), and clears on drop. The /v1/stats handler
//! reads a snapshot from any thread.

use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    static UNREPORTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, what the calling thread builds reports nothing here: a
/// sidecar's pool must not replace the main model's numbers (nor clear them
/// when it is dropped). The pool remembers the decision made at its
/// construction (`PagedKvCache::reports_stats`).
pub struct Unreported {
    was: bool,
}

impl Unreported {
    pub fn enter() -> Self {
        Self {
            was: UNREPORTED.with(|u| u.replace(true)),
        }
    }
}

impl Drop for Unreported {
    fn drop(&mut self) {
        UNREPORTED.with(|u| u.set(self.was));
    }
}

/// Whether what the calling thread builds right now reports here.
pub fn reporting() -> bool {
    !UNREPORTED.with(|u| u.get())
}

static TOTAL_BLOCKS: AtomicUsize = AtomicUsize::new(0);
static BLOCK_SIZE_TOKENS: AtomicUsize = AtomicUsize::new(0);
static BYTES_PER_BLOCK: AtomicUsize = AtomicUsize::new(0);
static SSM_BYTES_PER_SEQ: AtomicUsize = AtomicUsize::new(0);
static FREE_BLOCKS: AtomicUsize = AtomicUsize::new(0);
static POOL_BYTES: AtomicUsize = AtomicUsize::new(0);
// What the LAST KV-budget computation saw (factory::build): the free-now
// input and the resulting budget. THIS pair is what the follow-up
// /proc/meminfo budget fix moves — /v1/stats exposes it so the fix has a
// before/after metric at the exact decision point. Persists across
// unload (deliberately: it documents the last decision, not residency).
static BUDGET_FREE_NOW: AtomicUsize = AtomicUsize::new(0);
static BUDGET_BYTES: AtomicUsize = AtomicUsize::new(0);

/// One live reading of the resident pool. `used_blocks` moves with
/// active sequences.
#[derive(Debug, Clone, Copy)]
pub struct KvPoolSnapshot {
    pub total_blocks: usize,
    pub used_blocks: usize,
    pub reserved_bytes: usize,
}

/// Called by `PagedKvCache::new` with the block count and the exact
/// device bytes it allocated across all layer pools.
pub fn publish_pool(total_blocks: usize, pool_bytes: usize) {
    if !reporting() {
        return;
    }
    TOTAL_BLOCKS.store(total_blocks, Ordering::Relaxed);
    FREE_BLOCKS.store(total_blocks, Ordering::Relaxed);
    POOL_BYTES.store(pool_bytes, Ordering::Relaxed);
}

/// Called after every `free_blocks` mutation with the current length.
/// Pool geometry for the capacity profile (MEM-9): tokens per block and
/// all-layer bytes per block.
pub fn publish_pool_geometry(block_size_tokens: usize, bytes_per_block: usize) {
    if !reporting() {
        return;
    }
    BLOCK_SIZE_TOKENS.store(block_size_tokens, Ordering::Relaxed);
    BYTES_PER_BLOCK.store(bytes_per_block, Ordering::Relaxed);
}

/// Fixed per-sequence SSM state bytes (S_ssm, 0 for attention-only).
pub fn publish_ssm_bytes_per_seq(bytes: usize) {
    if !reporting() {
        return;
    }
    SSM_BYTES_PER_SEQ.store(bytes, Ordering::Relaxed);
}

/// `(block_size_tokens, bytes_per_block, ssm_bytes_per_seq)`.
pub fn pool_geometry() -> (usize, usize, usize) {
    (
        BLOCK_SIZE_TOKENS.load(Ordering::Relaxed),
        BYTES_PER_BLOCK.load(Ordering::Relaxed),
        SSM_BYTES_PER_SEQ.load(Ordering::Relaxed),
    )
}

pub fn set_free_blocks(n: usize) {
    FREE_BLOCKS.store(n, Ordering::Relaxed);
}

/// Called by `PagedKvCache::drop` — no pool, no numbers.
pub fn clear() {
    TOTAL_BLOCKS.store(0, Ordering::Relaxed);
    FREE_BLOCKS.store(0, Ordering::Relaxed);
    POOL_BYTES.store(0, Ordering::Relaxed);
}

// Todo.md 0.5: the FULL gate decision of the last budget computation, so
// the test bench can assert 0.1–0.4 from outside via /v1/stats.
static BUDGET_USED_SO_FAR: AtomicUsize = AtomicUsize::new(0);
static BUDGET_TOTAL: AtomicUsize = AtomicUsize::new(0);
static BUDGET_BASELINE: AtomicUsize = AtomicUsize::new(0);
static BUDGET_COTENANTS: AtomicUsize = AtomicUsize::new(0);
// 1-based so 0 = "no decision published yet" (matches BUDGET_FREE_NOW).
static BUDGET_SOURCE: AtomicUsize = AtomicUsize::new(0);

/// How the last budget's `used_so_far` was derived (mirror of
/// `spark_model::factory::kv_budget::UsedSource`, passed as a code so the
/// crates stay decoupled).
#[derive(Debug, Clone, Copy)]
pub struct BudgetDecision {
    pub used_so_far: usize,
    pub total_budget: usize,
    /// 0 = no baseline was available.
    pub baseline_free: usize,
    pub cotenants: usize,
    /// "raw" | "manual" | "auto_baseline" | "auto_implausible".
    pub source: &'static str,
}

/// Called by `factory::build` each time the KV budget is computed.
pub fn publish_budget_inputs(free_now_bytes: usize, kv_budget_bytes: usize) {
    if !reporting() {
        return;
    }
    BUDGET_FREE_NOW.store(free_now_bytes, Ordering::Relaxed);
    BUDGET_BYTES.store(kv_budget_bytes, Ordering::Relaxed);
}

/// Companion to `publish_budget_inputs`: the gate decision itself.
/// `source_code`: 1=raw, 2=manual, 3=auto_baseline, 4=auto_implausible.
pub fn publish_budget_decision(
    used_so_far: usize,
    total_budget: usize,
    baseline_free: Option<usize>,
    cotenants: usize,
    source_code: u8,
) {
    if !reporting() {
        return;
    }
    BUDGET_USED_SO_FAR.store(used_so_far, Ordering::Relaxed);
    BUDGET_TOTAL.store(total_budget, Ordering::Relaxed);
    BUDGET_BASELINE.store(baseline_free.unwrap_or(0), Ordering::Relaxed);
    BUDGET_COTENANTS.store(cotenants, Ordering::Relaxed);
    BUDGET_SOURCE.store(source_code as usize, Ordering::Relaxed);
}

/// The last gate decision; `None` before the first budget computation.
pub fn budget_decision() -> Option<BudgetDecision> {
    let source = match BUDGET_SOURCE.load(Ordering::Relaxed) {
        1 => "raw",
        2 => "manual",
        3 => "auto_baseline",
        4 => "auto_implausible",
        _ => return None,
    };
    Some(BudgetDecision {
        used_so_far: BUDGET_USED_SO_FAR.load(Ordering::Relaxed),
        total_budget: BUDGET_TOTAL.load(Ordering::Relaxed),
        baseline_free: BUDGET_BASELINE.load(Ordering::Relaxed),
        cotenants: BUDGET_COTENANTS.load(Ordering::Relaxed),
        source,
    })
}

/// `(free_now_bytes, kv_budget_bytes)` of the last budget computation;
/// `None` before the first model load.
pub fn budget_inputs() -> Option<(usize, usize)> {
    match BUDGET_FREE_NOW.load(Ordering::Relaxed) {
        0 => None,
        f => Some((f, BUDGET_BYTES.load(Ordering::Relaxed))),
    }
}

/// `None` when no pool is resident.
pub fn snapshot() -> Option<KvPoolSnapshot> {
    let total = TOTAL_BLOCKS.load(Ordering::Relaxed);
    if total == 0 {
        return None;
    }
    let free = FREE_BLOCKS.load(Ordering::Relaxed).min(total);
    Some(KvPoolSnapshot {
        total_blocks: total,
        used_blocks: total - free,
        reserved_bytes: POOL_BYTES.load(Ordering::Relaxed),
    })
}
