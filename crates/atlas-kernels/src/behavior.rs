// SPDX-License-Identifier: AGPL-3.0-only

//! Per-model behaviour flags (MODEL.toml `[behavior]`) and the rollback
//! constants that go with them.

/// Model-specific behavior flags from MODEL.toml `[behavior]`.
#[derive(Debug, Clone)]
pub struct ModelBehavior {
    /// Allow thinking when tools are active. Default: true.
    pub thinking_in_tools: bool,
    /// Maximum thinking budget (tokens). Default: 256.
    pub max_thinking_budget: u32,
    /// Default thinking state for this model when the client request does not
    /// specify a reasoning_effort / thinking parameter. Typical values:
    /// - thinking-first models (Mistral Small 4, Qwen3.5, …): `true`
    /// - instruct-only models with no `<think>` tokens: `false`
    ///
    /// Overridden per-request by `reasoning_effort`, and globally by the
    /// `--disable-thinking` CLI flag.
    pub thinking_default: bool,
    /// Default FP8 KV calibration tokens (0 = disabled).
    pub fp8_kv_calibration_tokens: usize,
    /// Default KV cache dtype from MODEL.toml (e.g., "bf16", "fp8").
    /// When non-empty, overrides the CLI default for models that need
    /// higher precision. User can still override with explicit --kv-cache-dtype.
    pub default_kv_dtype: &'static str,
    /// Default MTP head precision from MODEL.toml ("bf16"/"fp8"/"nvfp4").
    /// Empty = use the built-in default (bf16 — highest acceptance rate).
    /// Explicit --mtp-quantization still wins, same contract as
    /// `default_kv_dtype`.
    pub default_mtp_quantization: &'static str,
    /// Default num_drafts for speculative decoding (0 = use CLI default).
    /// K = num_drafts + 1 (num_drafts=1 → K=2 verifies 2 tokens per step).
    /// Optimal K varies per model; benchmarks sometimes show K=2 beats K=3.
    /// User override with --num-drafts still wins.
    pub default_num_drafts: u32,
    /// Skip the `<tool_call>\n` steering prefix in the chat template's
    /// generation prompt. Some Nemotron variants (Super 120B) weren't
    /// trained on qwen3_coder XML and emit a `<tool_call>` token loop
    /// when the prefix forces them into that structure. Default: false
    /// (keep the existing Nemotron-Nano-correct behavior).
    pub disable_tool_steering: bool,
    /// Per-model tool-call parser override. Empty string = use the
    /// `tool_defaults.toml` mapping for this `model_type`. Set in MODEL.toml
    /// `[behavior].tool_call_parser` when one variant of a model_type needs
    /// a different parser than its siblings (e.g. Nemotron-Super-120B uses
    /// `bare_json` while Nemotron-Nano-30B stays on `qwen3_coder`).
    pub tool_call_parser: &'static str,
    /// Enable the content-loop watchdog (period-N token-repetition detector
    /// at `decode_logits_step.rs:230`). Default: `false` — most models
    /// terminate cleanly via EOS / `max_tokens` without it. Models with a
    /// known prose-attractor failure mode (Qwen3.5-35B-A3B's "Running:```bash
    /// cmd```Executing:" loop, observed during agentic Claude Code sessions)
    /// should set this `true` in MODEL.toml `[behavior]`.
    ///
    /// The watchdog has false-positives on legitimate structured output
    /// (chess board JS init `{color:BLACK,type:'P'},` × 8, HTML tables,
    /// JSON arrays of similar objects, multiplication tables). Enable only
    /// when the model has been observed to need it.
    pub enable_loop_watchdog: bool,
    /// Server-side min-p FLOOR (0.0 = disabled). Applied as `min_p.max(floor)`
    /// AFTER request/preset resolution, so it binds even when a client sends
    /// `min_p = 0` (or omits it on a server without `--default-min-p`). On
    /// drift-prone quantized models (FP8 / NVFP4 lm-head) an unfloored tail
    /// lets the degenerate low-probability tail be sampled into repetition
    /// loops + argmax-flip garbling on long generation — the Claude-Code
    /// failure mode. MEASURED 2026-06-07 (nvfp4-head@64k): 0.05 turned 4 loop-
    /// watchdog fires → 0. Set in MODEL.toml `[behavior]`.
    pub min_p_floor: f32,
    /// Server-side temperature CEILING (0.0 = disabled). `temperature.min(max)`
    /// AFTER resolution — defense-in-depth net against a client sending a high
    /// temperature; min_p_floor is the dominant lever. Set in MODEL.toml.
    pub temperature_max: f32,
    /// Default temperature, top_p and top_k per mode from the `[sampling.*]`
    /// sections (thinking -> `thinking_text`, no thinking -> `non_thinking`)
    /// instead of `generation_config.json`, for models whose card gives
    /// values per mode. Set in MODEL.toml `[behavior] sampling_per_mode`.
    pub sampling_per_mode: bool,
    /// Thinking-loop watchdog: substring-occurrence count that trips a
    /// forced `</think>`. Default 3 (historical `THINK_LOOP_MIN_REPEATS`).
    pub think_loop_min_repeats: u32,
    /// Thinking-loop watchdog: trailing-token scan window. Default 160.
    pub think_loop_scan_window: u32,
    /// F2 confidence-run early-stop enabled. Default `true`. Set false
    /// for models whose deterministic code drafting trips the heuristic.
    pub confidence_early_stop: bool,
    /// F2 confidence run length before arming forced `</think>`.
    /// Default 30.
    pub confidence_run_length: u32,
    /// Fuzzy-repetition detector Hamming tolerance divisor: a
    /// `pattern_len`-token window tolerates `pattern_len / div`
    /// mismatches. Default 12 (~8%).
    pub fuzzy_repeat_tolerance_div: u32,
    /// Cap on free-text tokens between successive `<tool_call>` opens in
    /// `tool_choice=auto`. Default 384. Agentic coding may want larger.
    pub max_inter_tool_prose: u32,
    /// Unconditional per-generation cap on post-`</think>` content tokens
    /// for tool-active requests (grammar attached). Bounds a runaway where
    /// a grammar-legal-but-never-closing tool value burns to `max_tokens`
    /// (the dominant opencode `webserver_ok` 360s-timeout cause). Default
    /// 100_000 — effectively unbounded, the historical no-op — so a model
    /// that sets nothing is byte-identical to before. Set a small value
    /// (e.g. 1536) per-model to backstop the runaway. Never caps plain
    /// chat: the runtime gate also requires `grammar_state.is_some()`.
    pub max_post_think_content_tokens: u32,
    /// TSCG (Tool-Schema Compilation) enabled — compile tool JSON
    /// schemas to compact function signatures before prompting.
    /// Default `false`; the TAS operator is tokenizer-specific so
    /// enable + verify per model. arXiv:2605.04107.
    pub tscg: bool,
    /// Disable XGrammar tool-call constrained decoding for this model.
    /// Default `false`. Escape hatch for the "structure snowballing"
    /// alignment tax (arXiv:2604.06066) — a few models tool-call more
    /// reliably unconstrained. When `true`, tool calls are parsed but
    /// not grammar-enforced.
    pub disable_tool_grammar: bool,
    /// Phase-C: when a decode-time watchdog (content-loop, fuzzy-repeat,
    /// inter-tool prose) detects degeneration, roll the sequence back to
    /// the last well-formed boundary and let generation re-steer, instead
    /// of hard-stopping the response. Default `true` (recovers responses,
    /// especially mid-tool-call — arXiv:2603.27905 ATLAS-RTC). Set `false`
    /// to keep the legacy hard-stop behavior. Capped at
    /// [`crate::ROLLBACK_RESTEER_CAP`] rollbacks per sequence, after which
    /// the hard-stop fires regardless.
    pub rollback_resteer: bool,
    /// Phase-C ROM (arXiv:2603.22016) scaffold. Path to a trained
    /// repetition-onset detection head artifact. Empty string = no ROM
    /// head; the F2 confidence heuristic stays as the fallback. A trained
    /// artifact can be dropped in later via MODEL.toml
    /// `[behavior].rom_head` without further code changes — the runtime
    /// loads it through the `RomHead` trait seam. The detector
    /// itself is intentionally NOT implemented (no per-model trained head
    /// is available); only the optional hook is wired.
    pub rom_head: &'static str,
    /// Tier 5c (2026-05-26): one-shot tool-call re-roll on hard
    /// validation failure. When `true`, `validate_tool_calls` errors on
    /// the chat path fire a single retry inference with the same
    /// grammar spec + a correction nudge appended to the prompt. If the
    /// retry produces valid tool calls, they replace the failed call
    /// before the response leaves the server. Default `true` — the
    /// blocking-path canonical-probe trace shows a write-→bash recovery
    /// path that's strictly better than the previous "`[atlas]` Tool call
    /// rejected" content fallback. Set `false` per-model when a
    /// specific model is known to ALWAYS get tool args right on the
    /// first attempt (extra inference round-trip cost is wasted there).
    pub tool_retry: bool,
    /// Take every token whose text contains a CJK character (Han,
    /// Hiragana/Katakana, Hangul, Bopomofo, CJK and full-width
    /// punctuation) out of the distribution at every position, answer and
    /// thinking alike. For models that drift into Chinese inside other
    /// languages (Qwen4 on German prompts: about 4 of 10 answers). Default
    /// `false`: a model with the flag cannot write in these scripts at all.
    pub suppress_cjk_tokens: bool,
    /// Speculative decoding with the checkpoint's MTP head, released per
    /// model (the server has no global switch). The head is built when the
    /// model loads; the scheduler still measures verify against decode and
    /// drafts only when it pays, and a request can opt out
    /// (`"speculative": false`). Release a model only after checking that
    /// its verify path keeps the output (temperature 0 identical, logprobs
    /// equal). Default `false`.
    pub speculative: bool,
}

/// Phase-C: maximum number of watchdog-triggered rollbacks a single
/// sequence may perform before the watchdog reverts to a hard stop.
/// Bounds the worst case where re-steering re-enters the same attractor
/// — without this a degenerate sequence could rollback indefinitely.
pub const ROLLBACK_RESTEER_CAP: u32 = 2;

/// Phase-C: number of boundary SSM-state snapshots retained per sequence in
/// the decode-rollback ring (hybrid GDN/Mamba models). DECOUPLED from
/// [`ROLLBACK_RESTEER_CAP`]: the cap bounds how many times we re-steer, but
/// the ring must retain enough *boundary* snapshots that a clean PRE-loop
/// boundary survives long enough to roll back to. Sizing it at the old
/// `CAP + 1 = 3` meant a loop spanning ≥3 sentence/newline boundaries evicted
/// the clean boundary before the fuzzy detector (3 repeats) fired, forcing a
/// `NoSsmSnapshot` decline → hard-stop (observed: Claude-Code @ nvfp4-head,
/// 2026-06-07). 8 covers the 3-repeat detector with margin at modest cost
/// (8 × max_batch × per-layer GDN state, allocated once). Pure-attention
/// models ignore this (their ring is 0; they roll back to any boundary).
pub const DECODE_ROLLBACK_RING_SLOTS: usize = 8;

impl Default for ModelBehavior {
    fn default() -> Self {
        Self {
            thinking_in_tools: true,
            max_thinking_budget: 256,
            thinking_default: false,
            fp8_kv_calibration_tokens: 0,
            default_kv_dtype: "",
            default_mtp_quantization: "",
            default_num_drafts: 0,
            disable_tool_steering: false,
            tool_call_parser: "",
            enable_loop_watchdog: false,
            min_p_floor: 0.0,
            temperature_max: 0.0,
            sampling_per_mode: false,
            think_loop_min_repeats: 3,
            think_loop_scan_window: 160,
            confidence_early_stop: true,
            confidence_run_length: 30,
            fuzzy_repeat_tolerance_div: 12,
            max_inter_tool_prose: 384,
            max_post_think_content_tokens: 100_000,
            tscg: false,
            disable_tool_grammar: false,
            rollback_resteer: true,
            rom_head: "",
            tool_retry: true,
            suppress_cjk_tokens: false,
            speculative: false,
        }
    }
}
