// SPDX-License-Identifier: AGPL-3.0-only

//! Memory heartbeat (Todo.md Phase 1.3): one compact INFO line per
//! minute on target `mem` — the grep-able time profile that replaces a
//! dashboard (`grep 'mem:' logs/atlas-*.log`). A threshold breach logs
//! WARN once when it starts and again each time it deepens by
//! [`STEP_GB`]; that routes it into critical.log and the push channel as
//! the early warning for cases A1/A2/A8 (OOM, watchdog kill, swap
//! thrashing). While the state merely lasts, the line stays INFO.
//!
//! Interval: `ATLAS_MEM_HEARTBEAT_SECS` (default 60, 0 = off).
//! Thresholds: `ATLAS_MEM_WARN_AVAIL_GB` (default 8),
//! `ATLAS_MEM_WARN_SWAP_GB` (default 2).

use std::sync::Arc;

use crate::main_modules::hotswap::HotswapCtx;

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// A breach is reported again once it is this much deeper than at the
/// last warning, and it ends once the values are this far above the
/// thresholds (so a value hovering at a threshold does not flap).
const STEP_GB: f64 = 1.0;

/// What one heartbeat tick has to report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Signal {
    Normal,
    /// Fell below a threshold: warn.
    Entered,
    /// Still below and [`STEP_GB`] deeper than at the last warning: warn.
    Worsened,
    /// Still below, no deeper than already reported.
    StillLow,
    /// Back above the thresholds.
    Recovered,
}

/// Turns the per-tick readings into warnings on change instead of one
/// warning per tick. Negative readings mean "unknown" and never count as
/// low.
struct LowMemory {
    warn_avail_gb: f64,
    warn_swap_gb: f64,
    /// Readings at the last warning while the breach lasts.
    warned: Option<(f64, f64)>,
}

impl LowMemory {
    fn new(warn_avail_gb: f64, warn_swap_gb: f64) -> Self {
        Self {
            warn_avail_gb,
            warn_swap_gb,
            warned: None,
        }
    }

    fn observe(&mut self, avail_gb: f64, swap_gb: f64) -> Signal {
        let below = |v: f64, limit: f64| v >= 0.0 && v < limit;
        let Some((warned_avail, warned_swap)) = self.warned else {
            if below(avail_gb, self.warn_avail_gb) || below(swap_gb, self.warn_swap_gb) {
                self.warned = Some((avail_gb, swap_gb));
                return Signal::Entered;
            }
            return Signal::Normal;
        };
        if !below(avail_gb, self.warn_avail_gb + STEP_GB)
            && !below(swap_gb, self.warn_swap_gb + STEP_GB)
        {
            self.warned = None;
            return Signal::Recovered;
        }
        if below(avail_gb, warned_avail - STEP_GB) || below(swap_gb, warned_swap - STEP_GB) {
            self.warned = Some((avail_gb, swap_gb));
            return Signal::Worsened;
        }
        Signal::StillLow
    }
}

pub(crate) fn spawn(hotswap: Option<Arc<HotswapCtx>>) -> Option<tokio::task::JoinHandle<()>> {
    let secs = env_f64("ATLAS_MEM_HEARTBEAT_SECS", 60.0);
    if secs <= 0.0 {
        tracing::info!("Memory heartbeat disabled (ATLAS_MEM_HEARTBEAT_SECS=0)");
        return None;
    }
    let warn_avail_gb = env_f64("ATLAS_MEM_WARN_AVAIL_GB", 8.0);
    let warn_swap_gb = env_f64("ATLAS_MEM_WARN_SWAP_GB", 2.0);
    tracing::info!(
        "Memory heartbeat: every {secs:.0}s on target 'mem' \
         (WARN below {warn_avail_gb} GB available / {warn_swap_gb} GB swap-free)"
    );
    Some(tokio::spawn(async move {
        let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
        let mut tick = tokio::time::interval(std::time::Duration::from_secs_f64(secs));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut low = LowMemory::new(warn_avail_gb, warn_swap_gb);
        loop {
            tick.tick().await;
            let mem = spark_runtime::meminfo::read();
            let cuda = spark_runtime::cuda_backend::cuda_mem_get_info_raw();
            let pool = spark_runtime::kv_stats::snapshot();
            let (avail_gb, swap_gb) = mem
                .map(|m| (gib(m.mem_available), gib(m.swap_free)))
                .unwrap_or((-1.0, -1.0));
            let cuda_free_gb = cuda.map(|(f, _)| gib(f)).unwrap_or(-1.0);
            let (pool_used, pool_total) = pool
                .map(|p| (p.used_blocks as i64, p.total_blocks as i64))
                .unwrap_or((-1, -1));
            let (arena_used_gb, arena_cap_gb) = hotswap
                .as_ref()
                .map(|c| (gib(c.arena.used()), gib(c.arena.capacity())))
                .unwrap_or((-1.0, -1.0));
            let rss_mib = std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find_map(|l| l.strip_prefix("VmRSS:"))
                        .and_then(|r| r.split_whitespace().next())
                        .and_then(|kb| kb.parse::<i64>().ok())
                })
                .map_or(-1, |kb| kb / 1024);
            // Device allocations made after the model build: memory the KV
            // budget never saw (live now / high-water mark since the build).
            let allocs = spark_runtime::cuda_backend::alloc_stats();
            let late_alloc_mib = (allocs.late_live_bytes >> 20) as i64;
            let late_peak_mib = (allocs.late_peak_bytes >> 20) as i64;
            macro_rules! beat {
                ($level:ident, $msg:literal) => {
                    tracing::$level!(
                        target: "mem",
                        avail_gb, swap_gb, cuda_free_gb, pool_used, pool_total,
                        arena_used_gb, arena_cap_gb, rss_mib, late_alloc_mib, late_peak_mib,
                        $msg
                    )
                };
            }
            match low.observe(avail_gb, swap_gb) {
                Signal::Normal => beat!(info, "heartbeat"),
                Signal::Entered => {
                    beat!(
                        warn,
                        "memory LOW — below warn threshold (early A1/A2/A8 signal)"
                    )
                }
                Signal::Worsened => beat!(warn, "memory LOW — still falling"),
                Signal::StillLow => beat!(info, "heartbeat (memory still low)"),
                Signal::Recovered => beat!(info, "heartbeat (memory recovered)"),
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lasting_breach_warns_once() {
        let mut low = LowMemory::new(8.0, 2.0);
        assert_eq!(low.observe(20.0, 8.0), Signal::Normal);
        assert_eq!(low.observe(7.2, 8.0), Signal::Entered);
        for _ in 0..1000 {
            assert_eq!(low.observe(7.0, 7.9), Signal::StillLow);
        }
    }

    #[test]
    fn a_deepening_breach_warns_per_step() {
        let mut low = LowMemory::new(8.0, 2.0);
        assert_eq!(low.observe(7.2, 8.0), Signal::Entered);
        assert_eq!(low.observe(6.5, 8.0), Signal::StillLow);
        assert_eq!(low.observe(6.1, 8.0), Signal::Worsened);
        assert_eq!(low.observe(5.5, 8.0), Signal::StillLow);
        // Swap running out is a breach of its own.
        assert_eq!(low.observe(5.5, 6.9), Signal::Worsened);
        assert_eq!(low.observe(5.5, 6.5), Signal::StillLow);
    }

    #[test]
    fn recovery_needs_a_margin_and_rearms_the_warning() {
        let mut low = LowMemory::new(8.0, 2.0);
        assert_eq!(low.observe(7.0, 8.0), Signal::Entered);
        assert_eq!(low.observe(8.5, 8.0), Signal::StillLow, "inside the margin");
        assert_eq!(low.observe(9.0, 8.0), Signal::Recovered);
        assert_eq!(low.observe(9.0, 8.0), Signal::Normal);
        assert_eq!(low.observe(7.0, 8.0), Signal::Entered);
    }

    #[test]
    fn swap_alone_triggers_and_unknown_readings_do_not() {
        let mut low = LowMemory::new(8.0, 2.0);
        assert_eq!(low.observe(-1.0, -1.0), Signal::Normal);
        assert_eq!(low.observe(20.0, 1.5), Signal::Entered);
        assert_eq!(low.observe(-1.0, -1.0), Signal::Recovered);
    }
}
