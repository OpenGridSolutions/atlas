// SPDX-License-Identifier: AGPL-3.0-only

//! Shared application state passed to all HTTP handlers.

use std::sync::Arc;

use tokio::sync::mpsc;

use crate::api::InferenceRequest;
use crate::tokenizer::ChatTokenizer;
use crate::{
    auth, conversation_store, rate_limiter, reasoning_parser, request_dumper, response_store,
    tool_parser,
};

/// Every piece of per-model CPU state a request handler reads. Swapped
/// atomically at model hot-swap time (Task 6 Phase 1.1): handlers take ONE
/// snapshot per request via [`AppState::runtime`] so a swap mid-request can
/// never mix model A's tokenizer with model B's masks or defaults.
///
/// CLI-derived, model-independent values (tool_max_tokens,
/// vision_max_pixels, auto_compact_threshold, …) stay on
/// [`AppState`] — move a field here only if a different model would need a
/// different value.
pub struct ModelRuntime {
    pub tokenizer: ChatTokenizer,
    pub model_name: String,
    /// Vision config for VL models — None for text-only models.
    pub vision_config: Option<atlas_core::config::VisionConfig>,
    /// Default sampling temperature from generation_config.json.
    pub default_temperature: f32,
    /// Default top-k from generation_config.json.
    pub default_top_k: u32,
    /// Default top-p from generation_config.json.
    pub default_top_p: f32,
    /// Default top-n-sigma from generation_config.json or CLI.
    pub default_top_n_sigma: f32,
    /// Default min-p from generation_config.json or CLI.
    pub default_min_p: f32,
    /// Tool call parser. None = tool calling disabled.
    /// F69 (2026-04-29): Arc instead of Box so the same instance can
    /// be cloned into per-request `GrammarSpec::ToolCall { parser, … }`
    /// for symmetric grammar dispatch via the trait.
    pub tool_call_parser: Option<std::sync::Arc<dyn tool_parser::ToolCallParser>>,
    /// Reasoning parser for thinking block detection. None = no thinking support.
    pub reasoning_parser: Option<Box<dyn reasoning_parser::ReasoningParser>>,
    /// Token ID for end-of-thinking — used to split thinking from content in blocking path.
    /// Derived from reasoning_parser.end_token_id() at startup.
    pub think_end_token_id: Option<u32>,
    /// Token ID for `<think>` — used to detect template-injected
    /// thinking-mode start so we can flip `enable_thinking=true` even
    /// when the request didn't ask for it. MiniMax M2's chat template
    /// always appends `<think>\n` at `add_generation_prompt`, so the
    /// model is implicitly inside thinking from token 1; without this
    /// detection Atlas would never enforce `max_thinking_budget` and
    /// the model can ramble for the full `max_tokens`.
    pub think_start_token_id: Option<u32>,
    /// Model-specific sampling presets from MODEL.toml (per-category
    /// defaults). Per kernel target — and the target is selected per
    /// model, so these swap with the model.
    pub sampling_presets: atlas_kernels::SamplingPresets,
    /// Token ID for `<tool_call>` — used for logit bias boost when tools are active.
    pub tool_call_start_token_id: Option<u32>,
    /// Context window in tokens (prompt + thinking + answer per sequence).
    /// Per model: derived from MODEL.toml `[serving].sessions` and the KV
    /// pool this model was loaded with, unless `--max-seq-len` pins it.
    pub max_seq_len: usize,
    /// Model-specific behavior overrides from MODEL.toml `[behavior]`
    /// (with CLI overlays applied). Embedded at build time via atlas-kernels.
    pub behavior: atlas_kernels::ModelBehavior,
}

/// Shared application state accessible from all HTTP handlers.
pub struct AppState {
    /// Per-model runtime state (tokenizer, chat template, sampling
    /// defaults, …), replaced atomically on model hot-swap. The read
    /// path is hot — `ArcSwap::load_full` is lock-free. Read it ONCE
    /// per request ([`AppState::runtime`]) and thread the snapshot
    /// through the request's phases. The cell is `Arc`-shared with the
    /// scheduler-side reload closure, which installs the new model's
    /// runtime during a swap.
    pub runtime: Arc<arc_swap::ArcSwap<ModelRuntime>>,
    pub request_tx: mpsc::Sender<InferenceRequest>,
    /// Handle of the scheduler behind `request_tx` (its load and liveness).
    pub scheduler: crate::scheduler::SchedulerHandle,
    /// The sidecar model that serves next to the main model, if one is in
    /// (docs/design/sidecar-models.md). Handlers reach a model through
    /// [`AppState::serving_for`], never through this field.
    pub gen_sidecar: arc_swap::ArcSwapOption<crate::main_modules::gen_sidecar::GenSidecar>,
    /// What a sidecar's scheduler takes over from the main one's start.
    pub sidecar_env: crate::main_modules::gen_sidecar::SidecarEnv,
    /// The main model was switched in WITH sidecars: its KV pool leaves
    /// room for one, and the switch endpoint may bring one in.
    pub sidecar_mode: std::sync::atomic::AtomicBool,
    /// One sidecar change at a time (and none during a main switch's
    /// unload of the sidecar).
    pub sidecar_lock: tokio::sync::Mutex<()>,
    /// Optional vLLM-style image area cap applied before vision patching.
    pub vision_max_pixels: Option<usize>,
    /// Max output tokens for tool-calling requests (CLI --tool-max-tokens);
    /// `None`: no cap beyond the context window.
    pub tool_max_tokens: Option<usize>,
    /// Card of the boot model (`GET /v1/models` without hot-swap).
    pub boot_card: crate::main_modules::model_card::ModelCard,
    /// Thinking budget the operator set (`--max-thinking-budget`), enforced
    /// on requests that name none; `None`: the model ends thinking itself.
    pub operator_max_thinking_budget: Option<u32>,
    /// E7 context compaction configuration (`--default-context-policy`,
    /// `--compaction-*`).
    pub compaction: crate::compaction::CompactionConfig,
    /// Compaction entries (RAM index in front of the `.cmp` records).
    pub compaction_index: std::sync::Arc<crate::compaction::CompactionIndex>,
    /// Readiness flag: true after model is loaded and scheduler is running.
    pub model_ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Explicit model switch: in-flight count, switch phase, desired
    /// model (docs/design/cluster-master.md §3).
    pub switch: std::sync::Arc<crate::switch::SwitchState>,
    /// Keep-alive cadence of SSE streams that wait for a compaction.
    pub sse_keepalive: std::time::Duration,
    /// Role, node name and peers (`--role`, `--node-name`, `--peers`).
    pub cluster: crate::cluster::ClusterConfig,
    /// Session records of this node (id, last use, retention).
    pub sessions: std::sync::Arc<crate::session::SessionStore>,
    /// The master role: node table, peer client, coordination. `None`
    /// on a worker and on a single node.
    pub master: Option<std::sync::Arc<crate::cluster::master::Master>>,
    /// Where the desired model is kept across restarts. `None` on a
    /// worker — the master tells it what to load.
    pub desired_store: Option<std::sync::Arc<crate::cluster::desired::DesiredStore>>,
    /// This node's name (`cluster.node_name`), in every id, log line and
    /// notification that has to be attributed to a machine.
    pub node_name: String,
    /// AUTH-3: honour proxy-injected headers (`X-Forwarded-Proto` in the
    /// `/convert` check URL).
    pub trust_proxy_headers: bool,
    /// Boot CLI snapshot — the text-sidecar loader reuses the boot
    /// phases (weight loader, KV dtype resolution), which are
    /// args-parameterised.
    pub serve_args: std::sync::Arc<crate::cli::ServeArgs>,
    /// Global kill switch for thinking / reasoning output. When true,
    /// thinking is forced OFF regardless of the request body or the
    /// model's MODEL.toml default. Wired from `--disable-thinking`.
    pub disable_thinking: bool,
    /// Server-level default chat template kwargs applied when the client
    /// sends no thinking parameters. Overridden per-request by the request
    /// body. Wired from `--default-chat-template-kwargs`.
    pub default_chat_template_kwargs: Option<crate::openai::ChatTemplateKwargs>,
    /// Shared in-memory store for stateful Responses API resume
    /// (`previous_response_id`) and opt-in Chat-Completions storage
    /// (`store: true`). Bounded LRU + TTL; env-configured at startup.
    pub response_store: Arc<response_store::ResponseStore>,
    /// Per-identity rate limiter. Pure passthrough when both
    /// ATLAS_RATE_LIMIT_RPM and ATLAS_RATE_LIMIT_TPM are 0 (default).
    pub rate_limiter: Arc<rate_limiter::RateLimiter>,
    /// Conversations API store (items indexed by conv_id).
    pub conversation_store: Arc<conversation_store::ConversationStore>,
    /// Request/response dumper for `--dump`. None = disabled (zero
    /// overhead; handler call sites short-circuit on Option::None).
    pub dump_writer: Option<request_dumper::DumpHandle>,
    /// Bearer-token auth configuration. `Some` ⇒ `--require-auth` was set
    /// and the middleware enforces `Authorization: Bearer <token>` against
    /// the loaded set. `None` ⇒ auth is disabled (every request passes).
    pub auth: Option<Arc<auth::AuthConfig>>,
    /// Hot-swap context (weights arena + snapshot/unload/load state).
    /// `None` ⇒ `--weights-arena-gb 0`; /admin/models endpoints answer 503.
    pub hotswap: Option<Arc<crate::main_modules::hotswap::HotswapCtx>>,
    /// Model ids from ATLAS_PRESEED_TRANSCRIBE (Plan.md Phase K). Served
    /// by the Whisper sidecar on /v1/audio/transcriptions — never part of
    /// the arena swap registry. Used for the endpoint's model check and
    /// for the "categorized as transcribe" 400 on foreign endpoints.
    pub transcribe_models: Vec<String>,
    /// Model ids from ATLAS_PRESEED_IMAGE (Todo 3.2). Served by the
    /// Qwen-Image sidecar on /v1/images/generations — like the transcribe
    /// models, never part of the arena swap registry.
    pub image_models: Vec<String>,
    /// Datalab-compatible `/convert` job service (job store, result
    /// cache, page fan-out config).
    pub convert: Arc<crate::api::convert::ConvertService>,
    /// Capacity ledger behind `accepted_processing_time`: estimate +
    /// reservation under one lock (docs/design/deadline-admission.md).
    pub ledger: Arc<crate::arena_sched::CapacityLedger>,
}

impl AppState {
    /// One consistent per-model snapshot for this request. Take it once at
    /// handler entry and pass it down — re-loading mid-request could
    /// observe a hot-swap and mix two models' tokenizers/defaults.
    pub fn runtime(&self) -> Arc<ModelRuntime> {
        self.runtime.load_full()
    }

    /// Context window of the model that is loaded right now.
    pub fn max_seq_len(&self) -> usize {
        self.runtime.load().max_seq_len
    }

    /// Who serves `model_id`: the sidecar when it is that model, the main
    /// model otherwise (the gate in front has settled that the model is
    /// loaded). Take it once per request, like [`AppState::runtime`].
    pub fn serving_for(&self, model_id: &str) -> Serving {
        match self.gen_sidecar.load_full() {
            Some(sidecar) if sidecar.model_id == model_id => Serving {
                runtime: Arc::clone(&sidecar.runtime),
                request_tx: sidecar.request_tx.clone(),
                scheduler: sidecar.scheduler.clone(),
                sidecar: true,
                _in_flight: Some(sidecar.enter()),
            },
            _ => Serving {
                runtime: self.runtime(),
                request_tx: self.request_tx.clone(),
                scheduler: self.scheduler.clone(),
                sidecar: false,
                _in_flight: None,
            },
        }
    }

    /// The loaded sidecar's id, if one is in.
    pub fn gen_sidecar_model(&self) -> Option<String> {
        self.gen_sidecar.load().as_ref().map(|s| s.model_id.clone())
    }
}

/// One model's serving side for one request: what the prompt is prepared
/// with and where the request is queued.
pub struct Serving {
    pub runtime: Arc<ModelRuntime>,
    pub request_tx: mpsc::Sender<InferenceRequest>,
    pub scheduler: crate::scheduler::SchedulerHandle,
    /// The sidecar serves this request (else the main model).
    pub sidecar: bool,
    /// Keeps the sidecar loaded until this request is done with it.
    _in_flight: Option<crate::main_modules::gen_sidecar::InFlight>,
}

/// Re-export for convenience in api.rs / anthropic.rs.
pub type ModelBehavior = atlas_kernels::ModelBehavior;
