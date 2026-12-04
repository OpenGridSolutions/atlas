// SPDX-License-Identifier: AGPL-3.0-only

//! Hot-swap context shared between the admin endpoints and the scheduler
//! (HOTSWAP_MVP_PLAN.md Tasks 3–5). Holds the process-lifetime weights
//! arena, its manifest, and the swap state machine.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use anyhow::{Context, Result};
use spark_runtime::snapshot::{
    SnapshotWriteStats, model_version_hash, snapshot_file_name, write_snapshot,
};
use spark_runtime::weights_arena::{ArenaTensorEntry, WeightsArena};

/// Server-side model lifecycle state. Reported by `GET /admin/models` and
/// gates the inference endpoints (503 while not `Running`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SwapState {
    Running = 0,
    Draining = 1,
    NoModel = 2,
    Loading = 3,
}

impl SwapState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Draining => "draining",
            Self::NoModel => "unloaded",
            Self::Loading => "loading",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Draining,
            2 => Self::NoModel,
            3 => Self::Loading,
            _ => Self::Running,
        }
    }
}

/// Identity of the model currently occupying the arena. Swapped as one
/// unit by the reloader when a different model is installed (Task 6 / 1.3).
#[derive(Clone)]
pub struct ActiveModel {
    /// HF id of the model occupying the arena.
    pub model_id: String,
    /// Identity of (model id, revision, arena layout version).
    pub model_hash: [u8; 32],
}

/// Serving category of a registered model (Plan.md Phase K). Assigned
/// explicitly by the `ATLAS_PRESEED_<CATEGORY>` env var a model was listed
/// in — never guessed from the model name or config. Each category maps to
/// exactly one endpoint; requesting a model on a foreign endpoint is a 400.
/// `Transcribe` and `Image` never appear in the swap registry (Whisper and
/// the Qwen-Image pipeline are served by resident sidecars, outside the
/// arena) but participate in endpoint checks and error messages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModelCategory {
    Generative,
    Embed,
    Rerank,
    Transcribe,
    Translate,
    Ocr,
    Image,
}

impl ModelCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelCategory::Generative => "generative",
            ModelCategory::Embed => "embed",
            ModelCategory::Rerank => "rerank",
            ModelCategory::Transcribe => "transcribe",
            ModelCategory::Translate => "translate",
            ModelCategory::Ocr => "ocr",
            ModelCategory::Image => "image",
        }
    }

    /// The one endpoint this category is served on.
    pub fn endpoint(self) -> &'static str {
        match self {
            ModelCategory::Generative => "/v1/chat/completions",
            ModelCategory::Embed => "/v1/embeddings",
            ModelCategory::Rerank => "/v1/rerank",
            ModelCategory::Transcribe => "/v1/audio/transcriptions",
            ModelCategory::Translate => "/v1/translate",
            ModelCategory::Ocr => "/v1/ocr",
            ModelCategory::Image => "/v1/images/generations",
        }
    }

    /// The env var whose JSON list assigns this category.
    pub fn env_var(self) -> &'static str {
        match self {
            ModelCategory::Generative => "ATLAS_PRESEED_GENERATIVE",
            ModelCategory::Embed => "ATLAS_PRESEED_EMBED",
            ModelCategory::Rerank => "ATLAS_PRESEED_RERANK",
            ModelCategory::Transcribe => "ATLAS_PRESEED_TRANSCRIBE",
            ModelCategory::Translate => "ATLAS_PRESEED_TRANSLATE",
            ModelCategory::Ocr => "ATLAS_PRESEED_OCR",
            ModelCategory::Image => "ATLAS_PRESEED_IMAGE",
        }
    }
}

/// One entry of the boot-time model registry (Task 6 Phase 2): the boot
/// model plus every preseeded model. Only registered models may be
/// lazy-loaded at request time — an unregistered id is a 404, never an
/// implicit safetensors init.
#[derive(Clone)]
pub struct RegisteredModel {
    pub model_id: String,
    pub model_hash: [u8; 32],
    /// Category from the env var this model was preseeded under (Phase K);
    /// enforced at every endpoint via [`ModelCategory::endpoint`].
    pub category: ModelCategory,
    /// `[estimate]` profile of the kernel target that serves this model,
    /// resolved through the same `ptx_for_model_id` selection the loader
    /// uses (exact hf_id, else `(model_type, hidden_size)`). A checkpoint
    /// served by a sibling target's bundle (Qwen3-Next-Thinking / Coder on
    /// qwen3-next-80b-a3b) inherits that target's constants; an hf_id-only
    /// lookup would miss them. `None` = not calibrated.
    pub estimate: Option<atlas_kernels::EstimateProfile>,
    /// What the model can do, for `GET /v1/models`; `None` until the model
    /// passed the registration checks.
    pub card: Option<crate::main_modules::model_card::ModelCard>,
}

/// Request-time lazy-swap coordination (Task 6 Phase 3.2). Concurrency
/// contract:
/// - requests for the model being swapped IN wait on `done` and then
///   proceed (exactly one swap runs — no double-swap);
/// - requests for a THIRD model while a swap is in flight are rejected
///   with 503 + `Retry-After` (deliberate: queueing them would serialize
///   unbounded A/B/C thrash where every request pays a multi-second swap;
///   an honest 503 lets clients back off and re-batch by model).
pub enum LazyPhase {
    Idle,
    Swapping {
        to: String,
        /// Notified when the swap settles (success or failure). Waiters
        /// re-check state afterwards — a failed swap leaves the target
        /// inactive and the next waiter claims a retry.
        done: Arc<tokio::sync::Notify>,
    },
}

/// Shared hot-swap state. Constructed at boot when the weights arena is
/// enabled; `None` in `AppState` means `--weights-arena-gb 0` and every
/// /admin/models endpoint answers 503.
pub struct HotswapCtx {
    pub arena: Arc<WeightsArena>,
    /// Arena layout recorded by the boot migration or the last snapshot
    /// load (name-sorted order).
    pub manifest: parking_lot::RwLock<Arc<Vec<ArenaTensorEntry>>>,
    /// Model currently occupying the arena; replaced on a different-model
    /// swap together with `manifest`.
    pub active: parking_lot::RwLock<ActiveModel>,
    /// Boot model + preseeded models, fixed at boot. Lazy request-time
    /// swaps and the listing APIs only ever see these.
    pub registry: Vec<RegisteredModel>,
    /// True when a preseed list was configured: the request-time lazy-load
    /// interceptor is active and unregistered model ids get a 404. False =
    /// single-model behaviour, byte-identical to before Phase 3.
    pub lazy_enabled: bool,
    /// Lazy-swap state machine (`Idle` | `Swapping{to}`) — see [`LazyPhase`].
    pub lazy_phase: parking_lot::Mutex<LazyPhase>,
    /// When the current active model became resident. Read at unload to
    /// attribute residency seconds to the outgoing model
    /// (`atlas_model_residency_seconds_total`), reset on load.
    pub active_since: parking_lot::Mutex<std::time::Instant>,
    pub snapshot_dir: PathBuf,
    state: AtomicU8,
    /// Serializes admin operations (snapshot/unload/load) against each other.
    pub admin_lock: tokio::sync::Mutex<()>,
    /// Pushes control commands into (and wakes) the scheduler loop.
    pub scheduler: crate::scheduler::SchedulerHandle,
    /// The router-level readiness gate (also read by /health).
    pub model_ready: Arc<std::sync::atomic::AtomicBool>,
}

impl HotswapCtx {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        arena: Arc<WeightsArena>,
        manifest: Vec<ArenaTensorEntry>,
        model_id: String,
        model_revision: &str,
        registry: Vec<RegisteredModel>,
        lazy_enabled: bool,
        snapshot_dir: PathBuf,
        scheduler: crate::scheduler::SchedulerHandle,
        model_ready: Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        let model_hash = model_version_hash(&model_id, model_revision);
        Self {
            arena,
            manifest: parking_lot::RwLock::new(Arc::new(manifest)),
            active: parking_lot::RwLock::new(ActiveModel {
                model_id,
                model_hash,
            }),
            registry,
            lazy_enabled,
            lazy_phase: parking_lot::Mutex::new(LazyPhase::Idle),
            active_since: parking_lot::Mutex::new(std::time::Instant::now()),
            snapshot_dir,
            state: AtomicU8::new(SwapState::Running as u8),
            admin_lock: tokio::sync::Mutex::new(()),
            scheduler,
            model_ready,
        }
    }

    /// Registry entry for `model_id`, if registered.
    pub fn registered(&self, model_id: &str) -> Option<&RegisteredModel> {
        self.registry.iter().find(|m| m.model_id == model_id)
    }

    pub fn state(&self) -> SwapState {
        SwapState::from_u8(self.state.load(Ordering::Acquire))
    }

    pub fn set_state(&self, s: SwapState) {
        self.state.store(s as u8, Ordering::Release);
    }

    /// Snapshot of the active model's identity (one consistent read).
    pub fn active_model(&self) -> ActiveModel {
        self.active.read().clone()
    }

    /// Default on-disk location for the ACTIVE model's snapshot.
    pub fn snapshot_path(&self) -> PathBuf {
        let active = self.active_model();
        self.snapshot_path_for(&active.model_id, &active.model_hash)
    }

    /// On-disk snapshot location for an arbitrary (model, hash).
    pub fn snapshot_path_for(&self, model_id: &str, model_hash: &[u8; 32]) -> PathBuf {
        self.snapshot_dir
            .join(snapshot_file_name(model_id, model_hash))
    }

    /// Blocking snapshot write (call from `spawn_blocking`). Requires the
    /// admin lock to be held by the caller; safe while serving (weights are
    /// read-only during inference).
    pub fn snapshot_blocking(&self) -> Result<(PathBuf, SnapshotWriteStats)> {
        let active = self.active_model();
        let path = self.snapshot_path_for(&active.model_id, &active.model_hash);
        let manifest = self.manifest.read().clone();
        let stats = write_snapshot(&path, &self.arena, &manifest, active.model_hash)
            .with_context(|| format!("writing snapshot {}", path.display()))?;
        tracing::info!(
            "Snapshot written: {} ({:.2} GiB in {} ms, {:.2} GiB/s, xxh3 {:#018x}, O_DIRECT {})",
            path.display(),
            stats.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            stats.duration_ms,
            stats.bytes as f64
                / (1024.0 * 1024.0 * 1024.0)
                / (stats.duration_ms.max(1) as f64 / 1000.0),
            stats.payload_xxh3,
            stats.o_direct,
        );
        Ok((path, stats))
    }
}
