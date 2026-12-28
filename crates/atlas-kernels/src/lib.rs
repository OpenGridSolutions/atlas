// SPDX-License-Identifier: AGPL-3.0-only

#![deny(warnings)]
#![deny(clippy::all)]

//! Atlas CUDA kernel PTX modules.
//!
//! Single source of truth for embedded PTX. The `spark-runtime`
//! (pure Rust engine) and benchmarks consume these.
//!
//! PTX modules are grouped by [`KernelTarget`] — each `(H, M_q)`
//! tuple maps to a distinct set of hyperoptimized kernels.
//!
//! Constants, `ptx_modules()`, and `all_ptx_sets()` are auto-generated
//! by `build.rs` from the `kernels/{hw}/{model}/{quant}/` directories.
//! When `ATLAS_TARGET_MODEL=*` or `ATLAS_TARGET_QUANT=*`, multiple
//! targets are compiled and available at runtime.

use atlas_core::target::KernelTarget;

// Auto-generated: per-target PTX constants, ptx_modules() function,
// and all_ptx_sets() for multi-target builds.
// NOTE: cargo does NOT track this build-script-generated include! as a
// recompile trigger, so when build.rs regenerates target_ptx.rs (e.g. the
// module set changes) this lib can keep a STALE embedded set. Any edit to
// this file (or `cargo clean -p atlas-kernels`) forces a fresh recompile
// against the current OUT_DIR/target_ptx.rs.
include!(concat!(env!("OUT_DIR"), "/target_ptx.rs"));

/// Content fingerprint of the generated kernel set, emitted by `build.rs` as a
/// `rustc-env`. Referencing it here makes cargo recompile this crate whenever
/// the kernel set changes — closing the `include!`-not-tracked staleness hole
/// that silently embedded a stale module list (the 98-vs-99 regression).
pub const KERNEL_SET_HASH: &str = env!("ATLAS_KERNEL_SET_HASH");

// ═══════════════════════════════════════════════════════════════════
// Target-aware PTX grouping
// ═══════════════════════════════════════════════════════════════════

/// Per-category sampling defaults from MODEL.toml.
#[derive(Debug, Clone, Copy)]
pub struct SamplingCategory {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Multiplicative penalty on already-seen tokens (1.0 = disabled).
    /// Populated from MODEL.toml `[sampling.*].repetition_penalty` via build.rs.
    pub repetition_penalty: f32,
    /// DRY (Don't-Repeat-Yourself) sampler parameters. Penalises tokens
    /// that extend repeated n-grams past `dry_allowed_length` with an
    /// exponential `dry_multiplier * dry_base^(match_len - allowed)` —
    /// the targeted fix for phrase-level attractors (e.g. the
    /// ```` ```bash cd … cargo test ``` ```` fence-narration loop
    /// observed in Qwen3.5-35B-A3B-FP8 opencode sessions at turn ≥ 8).
    ///
    /// `presence_penalty` on its own is a FLAT per-unique-token hit
    /// (does not scale with repetition count), so it can't break a
    /// phrase attractor where individual tokens already paid their
    /// penalty once. DRY scales with the repeat-length and is the
    /// published remedy (oobabooga/text-generation-webui#5677, used in
    /// llama.cpp / Aphrodite / TabbyAPI).
    ///
    /// `dry_multiplier = 0.0` disables DRY for this category (default
    /// for every preset unless MODEL.toml sets it explicitly).
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: u32,
    /// LZ penalty (arXiv:2504.20131). Per-extension n-gram penalty
    /// over a 256-token rolling window. Frequency-weighted and length-
    /// scaled, so it correctly distinguishes "phrase loop" from
    /// "legitimate vocabulary reuse" without the flat-per-token
    /// `presence_penalty` regression. 0.0 = disabled. SGLang reference
    /// strength = 0.2 (lossless on AIME/GPQA).
    pub lz_penalty: f32,
    /// min_p of the mode when the model card names one (`sampling_per_mode`
    /// models use it); `None`: the server default applies.
    pub min_p: Option<f32>,
}

/// Model-specific sampling presets loaded from MODEL.toml `[sampling.*]`.
#[derive(Debug, Clone, Copy)]
pub struct SamplingPresets {
    pub thinking_text: SamplingCategory,
    pub thinking_coding: SamplingCategory,
    pub non_thinking: SamplingCategory,
    /// Tool-calling preset: model-recommended sampling for agentic tasks.
    /// Qwen3.5 recommends temperature=0.6 (NOT greedy) to avoid repetition loops.
    pub tools: SamplingCategory,
}

impl Default for SamplingPresets {
    fn default() -> Self {
        let default_cat = SamplingCategory {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            // DRY defaults = disabled (multiplier 0.0). Per-MODEL.toml
            // tools presets opt in when the model needs it.
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            lz_penalty: 0.0,
            min_p: None,
        };
        let tools_cat = SamplingCategory {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            lz_penalty: 0.0,
            min_p: None,
        };
        Self {
            thinking_text: default_cat,
            thinking_coding: default_cat,
            non_thinking: default_cat,
            tools: tools_cat,
        }
    }
}

mod behavior;
pub use behavior::*;

/// Declares which `(model_type, hidden_size)` pairs a kernel target supports.
/// Parsed from `[[model_types]]` in MODEL.toml at build time.
pub struct ModelTypeMatch {
    pub model_type: &'static str,
    /// `None` = wildcard (matches any hidden_size not caught by a more specific entry).
    pub hidden_size: Option<usize>,
}

/// DFlash speculative-decoding pairing for a target model.
/// Runtime cost constants from `[estimate]` in MODEL.toml — the SSOT the
/// admission estimate (`accepted_processing_time`) reads. Calibrated
/// once on the box with `tests/estimate_calibration.py`, committed, never
/// learned at runtime. A field left at 0 means "not calibrated": an
/// estimate that needs it is unavailable rather than guessed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimateProfile {
    /// Prefill throughput (prompt tokens per second, batch 1).
    pub prefill_tok_s: f64,
    /// Decode step time in ms at batch sizes 1, 2, 4, 8.
    pub decode_step_ms: [f64; 4],
    /// OCR: p90 wall time per page (seconds), one page in flight.
    pub ocr_page_secs_p90: f64,
    /// OCR: p90 generated tokens per page (informational).
    pub ocr_page_tokens_p90: u32,
}

/// Parsed from `[dflash]` in MODEL.toml at build time. `None` when the
/// model has no DFlash drafter associated.
#[derive(Debug, Clone)]
pub struct DflashConfig {
    /// HuggingFace id (or local path) of the drafter checkpoint.
    pub draft_model: &'static str,
    /// Block size γ (parallel draft tokens per step). Defaults to 16.
    pub gamma: usize,
    /// Drafter sliding-window size in tokens. 0 = full attention.
    pub window_size: usize,
    /// Token id used to fill the γ "to-be-predicted" positions during
    /// drafter forward. From the drafter's `dflash_config.mask_token_id`.
    pub mask_token_id: u32,
    /// Target-side layer indices to capture intermediate hidden states from
    /// (shallow-to-deep). The drafter's `fc` projection consumes the stack
    /// of these hiddens. From the drafter's `dflash_config.target_layer_ids`.
    pub target_layer_ids: &'static [usize],
}

/// Kernel modules hyperoptimized for a specific (H, M_q) target.
///
/// Each blob is the compiled kernel for one module, emitted uniformly as
/// `&'static [u8]` by build.rs (`include_bytes!`). NVIDIA PTX is ASCII
/// text but valid as bytes; SCALE/AMD and Metal produce binary objects.
/// The runtime registry sniffs text-vs-binary per blob at load time.
pub struct TargetPtxSet {
    pub target: KernelTarget,
    pub modules: Vec<(&'static str, &'static [u8])>,
    pub sampling: SamplingPresets,
    pub behavior: ModelBehavior,
    /// HuggingFace checkpoint id from `[model].hf_id` in MODEL.toml
    /// ("" when the key is absent). Exact-id selection beats the
    /// `(model_type, hidden_size)` matching — see `ptx_for_model_id`.
    pub hf_id: &'static str,
    pub model_type_matches: Vec<ModelTypeMatch>,
    /// DFlash drafter pairing for this model. `None` when the MODEL.toml has
    /// no `[dflash]` section. Consumed by spark-server when `--dflash` is
    /// set without an explicit `--draft-model` flag.
    pub dflash: Option<DflashConfig>,
    /// `[estimate]` cost constants; `None` when the MODEL.toml has none.
    pub estimate: Option<EstimateProfile>,
    /// `[serving].sessions`: sessions kept warm in the KV pool. The server
    /// splits the pool into this many equal context windows at load time.
    pub sessions: Option<u32>,
    /// `[serving].moe_prefill_transpose`: whether the loader builds the
    /// transposed MoE expert copies for prefill (`None`: by free memory).
    pub moe_prefill_transpose: Option<bool>,
    /// `[serving].concurrency`: simultaneous requests per node the server
    /// reports to clients for this model (`None`: no value declared).
    pub concurrency: Option<u32>,
    /// `[serving].decode_graphs_multiseq`: replay decode steps of two or
    /// more sequences as a CUDA graph (`None`: not released, eager path).
    pub decode_graphs_multiseq: Option<bool>,
    /// `[serving].sidecars`: the checkpoint ids that may be loaded next to
    /// this model when it is switched in with sidecars. Empty: none.
    pub sidecars: &'static [&'static str],
    /// `[serving.sidecar]`: what the model runs with as a sidecar; `None`:
    /// it cannot be one.
    pub sidecar: Option<SidecarServing>,
}

/// `[serving.sidecar]` of a MODEL.toml (docs/design/sidecar-models.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SidecarServing {
    /// Sequences the sidecar serves at a time.
    pub sessions: u32,
    /// Context window per sequence in tokens; `None`: the model's own.
    pub window: Option<u32>,
    /// Device memory a main model keeps free for it, in GiB: its weights,
    /// its KV pool and its working buffers.
    pub reserve_gib: u32,
}

/// The `[estimate]` profile of the target whose `[model].hf_id` equals
/// `hf_id` exactly. `None` when no target matches or the target carries
/// no profile.
pub fn estimate_for_hf_id(hf_id: &str) -> Option<EstimateProfile> {
    all_ptx_sets()
        .into_iter()
        .find(|t| !t.hf_id.is_empty() && t.hf_id == hf_id)
        .and_then(|t| t.estimate)
}

/// `[serving].concurrency` of the target whose `[model].hf_id` equals
/// `hf_id` exactly. `None` when no target matches or it declares none.
pub fn concurrency_for_hf_id(hf_id: &str) -> Option<u32> {
    all_ptx_sets()
        .into_iter()
        .find(|t| !t.hf_id.is_empty() && t.hf_id == hf_id)
        .and_then(|t| t.concurrency)
}

/// All compiled kernel targets and their PTX module sets.
///
/// Returns one entry per target compiled at build time.
/// Single-target builds return one entry; wildcard builds return all.
pub fn available_targets() -> Vec<TargetPtxSet> {
    all_ptx_sets()
}

/// Find the PTX module set for a target whose model name contains `needle`.
///
/// Returns `None` if no compiled target matches.
pub fn ptx_for_model(needle: &str) -> Option<TargetPtxSet> {
    all_ptx_sets()
        .into_iter()
        .find(|t| t.target.model.contains(needle))
}

/// Find the PTX module set whose MODEL.toml `hf_id` exactly matches the
/// requested model id (ASCII case-insensitive), then fall back to
/// `(model_type, hidden_size)` matching via [`ptx_for_config`].
///
/// The hf_id pass exists because `(model_type, hidden_size)` is not
/// unique: the dense 27B family (qwen3.5-27b / qwen3.6-27b) both parse to
/// `(qwen3_5, 5120)`, and first-match-wins on that pair would hand one
/// checkpoint the other's bundle (wrong sampling presets, wrong
/// default_kv_dtype). Targets
/// without an `hf_id` key participate only in the config fallback.
pub fn ptx_for_model_id(
    model_id: &str,
    model_type: &str,
    hidden_size: usize,
) -> Option<TargetPtxSet> {
    all_ptx_sets()
        .into_iter()
        .find(|t| !t.hf_id.is_empty() && t.hf_id.eq_ignore_ascii_case(model_id))
        .or_else(|| ptx_for_config(model_type, hidden_size))
}

/// Find the PTX module set matching a `(model_type, hidden_size)` pair.
///
/// Matching rules:
/// 1. Exact match on `(model_type, Some(hidden_size))` wins
/// 2. Wildcard match `(model_type, None)` is fallback
/// 3. Returns `None` if no compiled target matches
pub fn ptx_for_config(model_type: &str, hidden_size: usize) -> Option<TargetPtxSet> {
    let targets = all_ptx_sets();
    // Exact match first (specific hidden_size)
    let exact = targets.iter().position(|t| {
        t.model_type_matches
            .iter()
            .any(|m| m.model_type == model_type && m.hidden_size == Some(hidden_size))
    });
    if let Some(idx) = exact {
        return targets.into_iter().nth(idx);
    }
    // Wildcard fallback (hidden_size == None)
    let wildcard = targets.iter().position(|t| {
        t.model_type_matches
            .iter()
            .any(|m| m.model_type == model_type && m.hidden_size.is_none())
    });
    wildcard.and_then(|idx| targets.into_iter().nth(idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ptx_modules_non_empty() {
        for (name, blob) in ptx_modules() {
            assert!(
                !blob.is_empty(),
                "PTX module '{name}' is empty — nvcc compilation may have failed"
            );
            // Blobs are `&[u8]` (uniform across backends). For the NVIDIA
            // build under test the bytes are ASCII PTX, so decode and check
            // the `.version` directive; on a non-text backend this lossily
            // decodes to "" and the assert would (correctly) not apply.
            let ptx = std::str::from_utf8(blob).unwrap_or("");
            assert!(
                ptx.contains(".version"),
                "PTX module '{name}' doesn't contain .version directive"
            );
        }
    }

    // These tests assert that PTX modules were actually compiled into the
    // crate at build time. They require nvcc + a real CUDA toolchain — the
    // CI host runs with `ATLAS_SKIP_BUILD=1`, which emits an empty stub
    // registry by design (so `cargo check` / `cargo clippy` / `cargo test`
    // can run on hosts without a GPU). Mark them `#[ignore]` so default
    // `cargo test` is green; they're still exercised on a developer
    // machine via `cargo test -p atlas-kernels -- --ignored` after a
    // real PTX build.

    #[test]
    #[ignore = "requires nvcc and ATLAS_SKIP_BUILD unset"]
    fn module_count_matches_cu_files() {
        let count = ptx_modules().len();
        assert!(count >= 31, "Expected at least 31 PTX modules, got {count}");
    }

    #[test]
    #[ignore = "requires nvcc and ATLAS_SKIP_BUILD unset"]
    fn available_targets_non_empty() {
        let targets = available_targets();
        assert!(!targets.is_empty(), "No kernel targets available");
        assert!(
            targets.iter().any(|t| t.target.quant == "nvfp4"),
            "Expected at least one NVFP4 target"
        );
    }

    #[test]
    #[ignore = "requires nvcc and ATLAS_SKIP_BUILD unset"]
    fn all_targets_have_modules() {
        for t in available_targets() {
            assert!(
                t.modules.len() >= 31,
                "Target {} has only {} modules (expected >= 31)",
                t.target,
                t.modules.len()
            );
        }
    }

    #[test]
    #[ignore = "requires nvcc and ATLAS_SKIP_BUILD unset"]
    fn ptx_for_model_lookup() {
        let found = ptx_for_model("qwen3-next-80b");
        assert!(
            found.is_some(),
            "ptx_for_model('qwen3-next-80b') should find the default target"
        );
    }
}
