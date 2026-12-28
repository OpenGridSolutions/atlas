// SPDX-License-Identifier: AGPL-3.0-only

//! Switching the sidecar next to the main model
//! (docs/design/sidecar-models.md §5).
//!
//! A main model is switched in with or without sidecars. With sidecars,
//! `POST /admin/models/switch {"model": <sidecar>}` brings ONE of the
//! models its MODEL.toml lists in next to it; the main model stays loaded
//! and keeps serving. A sidecar goes out when another one comes in or when
//! a main model is switched in.
//!
//! Two kinds of sidecar share the rule. A model with a scheduler of its
//! own (`main_modules::gen_sidecar`: OCR, embeddings, rerank) and Whisper,
//! which lives in its slot (`api::audio`).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use atlas_kernels::SidecarServing;

use crate::main_modules::AppState;
use crate::main_modules::hotswap::{ModelCategory, SwapState};

/// How `model` runs as a sidecar.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SidecarKind {
    /// Its own scheduler next to the main one.
    Scheduler {
        category: ModelCategory,
        spec: SidecarServing,
    },
    /// Whisper in its slot.
    Whisper,
}

/// A switch request that brings a sidecar in.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SidecarPlan {
    pub model: String,
    pub kind: SidecarKind,
}

/// Whether a switch to `model` is a sidecar switch. Pure: `mode_on` — the
/// main model was switched in with sidecars; `main_running` — it is loaded
/// and serving; `allowed` — its MODEL.toml `[serving].sidecars`;
/// `can_be_sidecar` — the model declares `[serving.sidecar]`; `as_main` —
/// the request asked for it as the main model.
pub(crate) fn is_sidecar_switch(
    mode_on: bool,
    main_running: bool,
    allowed: &[&str],
    model: &str,
    can_be_sidecar: bool,
    as_main: bool,
) -> bool {
    !as_main && mode_on && main_running && can_be_sidecar && allowed.contains(&model)
}

/// The kernel target of `model` on this server: by checkpoint id, else by
/// its config. Reads the model cache.
fn target_of(state: &AppState, model: &str) -> Option<atlas_kernels::TargetPtxSet> {
    if state.transcribe_models.iter().any(|m| m == model) {
        return atlas_kernels::ptx_for_config("whisper", 1280);
    }
    let dir =
        crate::model_resolver::resolve_model_dir(model, state.serve_args.cache_dir.as_deref())
            .ok()?;
    let (config, _) = crate::main_modules::serve_phases::load_model_config(&dir).ok()?;
    atlas_kernels::ptx_for_model_id(model, &config.model_type, config.hidden_size)
}

/// The sidecars the model allows next to it (`[serving].sidecars`).
pub(crate) fn allowed_sidecars(state: &AppState, main_model: &str) -> &'static [&'static str] {
    target_of(state, main_model).map_or(&[], |t| t.sidecars)
}

/// What the main model keeps free when it is switched in with sidecars:
/// the largest reserve among the models it allows. An entry that cannot be
/// a sidecar on this server is an error — the mode would promise a model
/// that can never be loaded.
pub(crate) fn mode_reserve_bytes(state: &AppState, main_model: &str) -> Result<usize, String> {
    let allowed = allowed_sidecars(state, main_model);
    if allowed.is_empty() {
        return Err(format!(
            "'{main_model}' allows no sidecars (its MODEL.toml has no [serving].sidecars)"
        ));
    }
    let mut largest = 0u32;
    for id in allowed {
        let spec = target_of(state, id)
            .and_then(|t| t.sidecar)
            .ok_or_else(|| {
                format!(
                    "'{main_model}' lists sidecar '{id}', which is not on this server or \
                     declares no [serving.sidecar]"
                )
            })?;
        largest = largest.max(spec.reserve_gib);
    }
    Ok((largest as usize) << 30)
}

/// Decides whether a switch to `model` brings a sidecar in.
pub(crate) fn plan(state: &AppState, model: &str, as_main: bool) -> Option<SidecarPlan> {
    let ctx = state.hotswap.as_ref()?;
    let main_running = ctx.state() == SwapState::Running;
    let main = ctx.active_model().model_id;
    let mode_on = state.sidecar_mode.load(Ordering::Acquire);
    // Cheap exits before the model cache is read.
    if as_main || !mode_on || !main_running || model == main {
        return None;
    }
    let allowed = allowed_sidecars(state, &main);
    let spec = target_of(state, model).and_then(|t| t.sidecar);
    if !is_sidecar_switch(
        mode_on,
        main_running,
        allowed,
        model,
        spec.is_some(),
        as_main,
    ) {
        return None;
    }
    let kind = if state.transcribe_models.iter().any(|m| m == model) {
        SidecarKind::Whisper
    } else {
        SidecarKind::Scheduler {
            category: ctx.registered(model)?.category,
            spec: spec?,
        }
    };
    Some(SidecarPlan {
        model: model.to_string(),
        kind,
    })
}

/// The sidecar that is in next to the main model, if any.
pub(crate) fn loaded_sidecar(state: &AppState) -> Option<String> {
    if let Some(id) = state.gen_sidecar_model() {
        return Some(id);
    }
    // Whisper in its slot counts as a sidecar only while a main model runs.
    let main_running = state
        .hotswap
        .as_ref()
        .is_some_and(|c| c.state() == SwapState::Running);
    main_running.then(crate::sidecars::resident_model).flatten()
}

/// Takes the sidecar out, whichever kind it is: no new request reaches it,
/// the running ones finish, then its memory is released. The caller holds
/// `state.sidecar_lock`.
pub(crate) async fn unload_current(state: &AppState) -> Option<String> {
    let mut unloaded = None;
    if let Some(sidecar) = state.gen_sidecar.swap(None) {
        unloaded = Some(sidecar.model_id.clone());
        let _ = tokio::task::spawn_blocking(move || {
            sidecar.wait_idle();
            sidecar.unload();
        })
        .await;
    }
    let slot_model = crate::sidecars::resident_model();
    if slot_model.is_some()
        && tokio::task::spawn_blocking(crate::sidecars::unload_all_blocking)
            .await
            .unwrap_or(0)
            > 0
    {
        unloaded = unloaded.or(slot_model);
    }
    unloaded
}

/// Outcome of a sidecar switch on this node.
#[derive(Debug)]
pub(crate) struct SidecarOutcome {
    pub model: String,
    pub ok: bool,
    pub duration_ms: u64,
    pub replaced: Option<String>,
    pub error: Option<String>,
}

impl SidecarOutcome {
    pub fn json(&self, node: &str, main_model: Option<&str>) -> serde_json::Value {
        serde_json::json!({
            "sidecar": self.model,
            "ok": self.ok,
            "duration_ms": self.duration_ms,
            "replaced": self.replaced,
            "error": self.error,
            "model": main_model,
            "node": node,
        })
    }
}

/// Brings `plan.model` in next to the main model. The main model is not
/// touched and keeps serving. Returns `Err` when a main switch is running.
pub(crate) async fn run(state: Arc<AppState>, plan: SidecarPlan) -> Result<SidecarOutcome, String> {
    if let Some(target) = state.switch.switching_to() {
        return Err(target);
    }
    let _lock = state.sidecar_lock.lock().await;
    let t0 = std::time::Instant::now();
    let done = |ok: bool, replaced: Option<String>, error: Option<String>| SidecarOutcome {
        model: plan.model.clone(),
        ok,
        duration_ms: t0.elapsed().as_millis() as u64,
        replaced,
        error,
    };
    if loaded_sidecar(&state).as_deref() == Some(plan.model.as_str()) {
        return Ok(done(true, None, None));
    }
    let replaced = unload_current(&state).await;
    let loaded = match plan.kind.clone() {
        SidecarKind::Whisper => super::audio::load_as_sidecar()
            .await
            .map_err(|e| format!("{e:#}")),
        SidecarKind::Scheduler { category, spec } => {
            let args = Arc::clone(&state.serve_args);
            let env = state.sidecar_env;
            let id = plan.model.clone();
            let built = tokio::task::spawn_blocking(move || {
                crate::main_modules::gen_sidecar::load(&args, env, &id, category, spec)
            })
            .await
            .map_err(|e| format!("sidecar load task failed: {e}"))
            .and_then(|r| r.map_err(|e| format!("{e:#}")));
            built.map(|sidecar| state.gen_sidecar.store(Some(sidecar)))
        }
    };
    let outcome = match loaded {
        Ok(()) => done(true, replaced, None),
        Err(why) => done(false, replaced, Some(why)),
    };
    if outcome.ok {
        tracing::info!(
            target: "hotswap",
            event = "sidecar_switch_complete",
            node = %state.node_name,
            sidecar = %outcome.model,
            replaced = outcome.replaced.as_deref().unwrap_or("<none>"),
            duration_ms = outcome.duration_ms,
            "sidecar switch complete"
        );
    } else {
        tracing::error!(
            target: "hotswap",
            event = "sidecar_switch_failed",
            node = %state.node_name,
            sidecar = %outcome.model,
            "sidecar switch failed: {}",
            outcome.error.as_deref().unwrap_or("unknown error")
        );
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::is_sidecar_switch;

    const ALLOWED: [&str; 2] = ["a/ocr", "b/embed"];

    #[test]
    fn a_listed_model_comes_in_as_a_sidecar_when_the_mode_is_on() {
        assert!(is_sidecar_switch(
            true, true, &ALLOWED, "a/ocr", true, false
        ));
    }

    /// The main model was switched in WITHOUT sidecars: nothing may run
    /// next to it, the request is a main switch.
    #[test]
    fn without_the_mode_every_switch_is_a_main_switch() {
        assert!(!is_sidecar_switch(
            false, true, &ALLOWED, "a/ocr", true, false
        ));
    }

    #[test]
    fn a_model_the_main_model_does_not_list_is_a_main_switch() {
        assert!(!is_sidecar_switch(
            true, true, &ALLOWED, "c/other", true, false
        ));
    }

    #[test]
    fn a_listed_model_without_a_sidecar_declaration_is_a_main_switch() {
        assert!(!is_sidecar_switch(
            true, true, &ALLOWED, "a/ocr", false, false
        ));
    }

    #[test]
    fn asked_for_as_the_main_model_it_is_a_main_switch() {
        assert!(!is_sidecar_switch(
            true, true, &ALLOWED, "a/ocr", true, true
        ));
    }

    #[test]
    fn with_no_main_model_running_there_is_nothing_to_stand_next_to() {
        assert!(!is_sidecar_switch(
            true, false, &ALLOWED, "a/ocr", true, false
        ));
    }
}
