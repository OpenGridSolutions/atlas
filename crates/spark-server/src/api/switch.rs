// SPDX-License-Identifier: AGPL-3.0-only

//! `POST /admin/models/switch` and `GET /admin/models/switch` — the only
//! way a model changes on this node (docs/design/cluster-master.md §3).
//!
//! Sequence: claim the switch (a second call gets 409) → refuse new work
//! → wait for the requests in flight (`drain_max_s` bounds the wait;
//! absent = no bound) → unload + load through the existing hot-swap
//! machinery → reopen. A failed load restores the previous model and the
//! node reports `switch_failed`.
//!
//! The switch runs detached from the HTTP request: a caller that
//! disconnects does not stop it, and `GET` shows what it is waiting for.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use super::sidecar_gate::SidecarKind;
use crate::main_modules::AppState;
use crate::main_modules::hotswap::SwapState;
use crate::switch::{SwitchOutcome, SwitchStage, outcome_json};

/// The one model in memory: the arena model, or — with the arena empty —
/// a resident sidecar. `None` while draining/loading or when empty.
pub(crate) fn loaded_model(state: &AppState) -> Option<String> {
    match state.hotswap.as_ref() {
        Some(ctx) => match ctx.state() {
            SwapState::Running => Some(ctx.active_model().model_id),
            SwapState::NoModel => crate::sidecars::resident_model(),
            _ => None,
        },
        // No arena: the boot model is the only model there ever is.
        None => state
            .model_ready
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(|| state.runtime().model_name.clone()),
    }
}

/// Body of `POST /admin/models/switch`.
#[derive(serde::Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SwitchRequest {
    pub model: String,
    /// Upper bound in seconds for waiting on requests in flight. Absent:
    /// wait until they finished. When it expires, what is still running
    /// is ended with `finish_reason: "model_swap"`.
    #[serde(default)]
    pub drain_max_s: Option<u64>,
}

/// Why a switch did not start.
#[derive(Debug, PartialEq)]
pub(crate) enum SwitchRefusal {
    /// Hot-swap is off (`--weights-arena-gb 0`).
    Unavailable,
    NotRegistered {
        available: Vec<String>,
    },
    NotLoadable(String),
    Busy {
        target: String,
    },
}

impl SwitchRefusal {
    pub fn status(&self) -> StatusCode {
        match self {
            Self::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
            Self::NotRegistered { .. } | Self::NotLoadable(_) => StatusCode::NOT_FOUND,
            Self::Busy { .. } => StatusCode::CONFLICT,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::Unavailable => "switch_unavailable",
            Self::NotRegistered { .. } => "model_not_found",
            Self::NotLoadable(_) => "model_not_loadable",
            Self::Busy { .. } => "switch_in_progress",
        }
    }

    pub fn message(&self, model: &str) -> String {
        match self {
            Self::Unavailable => {
                "model switching is unavailable: weights arena disabled (--weights-arena-gb 0)"
                    .into()
            }
            Self::NotRegistered { available } => format!(
                "model '{model}' is not registered on this server; available: {}",
                available.join(", ")
            ),
            Self::NotLoadable(why) => format!("model '{model}' cannot be loaded: {why}"),
            Self::Busy { target } => {
                format!("a switch to '{target}' is already running; retry after it finished")
            }
        }
    }

    fn into_response(self, node: &str, model: &str) -> Response {
        let body = serde_json::json!({
            "error": {
                "message": self.message(model),
                "type": "invalid_request_error",
                "param": "model",
                "code": self.code(),
            },
            "node": node,
        });
        let code = super::lazy_swap::error_code_header(self.code());
        (self.status(), code, Json(body)).into_response()
    }
}

/// What kind of load `model` needs on this node.
enum Target {
    Arena,
    Sidecar(SidecarKind),
}

async fn resolve_target(state: &AppState, model: &str) -> Result<Target, SwitchRefusal> {
    let ctx = state.hotswap.as_ref().ok_or(SwitchRefusal::Unavailable)?;
    if let Some(reg) = ctx.registered(model) {
        // A switch that must fail would cost the loaded model for nothing.
        let loaded_now = ctx.state() == SwapState::Running && ctx.active_model().model_id == model;
        let snapshot = ctx.snapshot_path_for(model, &reg.model_hash);
        if !loaded_now && !snapshot.exists() {
            return Err(SwitchRefusal::NotLoadable(format!(
                "no snapshot at {}",
                snapshot.display()
            )));
        }
        return Ok(Target::Arena);
    }
    let kind = if state.transcribe_models.iter().any(|m| m == model) {
        SidecarKind::Whisper
    } else if state.image_models.iter().any(|m| m == model) {
        SidecarKind::Image
    } else {
        let mut available: Vec<String> = ctx.registry.iter().map(|m| m.model_id.clone()).collect();
        available.extend(state.transcribe_models.iter().cloned());
        available.extend(state.image_models.iter().cloned());
        return Err(SwitchRefusal::NotRegistered { available });
    };
    if crate::sidecars::resident_model().as_deref() != Some(model)
        && let Err(e) = super::sidecar_gate::loadable(kind, model).await
    {
        return Err(SwitchRefusal::NotLoadable(format!("{e:#}")));
    }
    Ok(Target::Sidecar(kind))
}

/// Whether this node could load `model` at all (registered, snapshot or
/// checkpoint present). Changes nothing.
pub(crate) async fn can_load(state: &AppState, model: &str) -> Result<(), SwitchRefusal> {
    resolve_target(state, model).await.map(drop)
}

/// Run one switch on this node to its end. Also the entry the master
/// uses for its own engine.
pub(crate) async fn run_switch(
    state: Arc<AppState>,
    model: String,
    drain_max: Option<Duration>,
) -> Result<SwitchOutcome, SwitchRefusal> {
    let target = resolve_target(&state, &model).await?;
    let claim = state
        .switch
        .begin(&model)
        .map_err(|b| SwitchRefusal::Busy { target: b.target })?;
    if let Target::Sidecar(kind) = target {
        super::sidecar_gate::register_kind(&model, kind);
    }
    let Some(ctx) = state.hotswap.clone() else {
        return Err(SwitchRefusal::Unavailable);
    };
    // Detached: the switch finishes even when the caller goes away.
    let task = tokio::spawn(async move {
        let from = loaded_model(&state);
        if from.as_deref() == Some(model.as_str()) {
            return claim.finish(0, None);
        }
        tracing::info!(
            target: "hotswap",
            event = "switch_begin",
            from = from.as_deref().unwrap_or("<none>"),
            to = %model,
            in_flight = state.switch.inflight(),
            "model switch: waiting for requests in flight"
        );
        let aborted = state.switch.wait_idle(drain_max).await;
        claim.set_stage(SwitchStage::Loading);
        let error = match super::lazy_swap::swap_to(&ctx, &model).await {
            Ok(()) => None,
            Err(resp) => {
                let why = response_message(resp).await;
                // The node keeps serving what it served before.
                let restored = match from.as_deref() {
                    Some(prev) => match super::lazy_swap::swap_to(&ctx, prev).await {
                        Ok(()) => format!("previous model '{prev}' restored"),
                        Err(r) => format!(
                            "restoring '{prev}' ALSO failed: {}",
                            response_message(r).await
                        ),
                    },
                    None => "no previous model to restore".to_string(),
                };
                Some(format!("{why}; {restored}"))
            }
        };
        let outcome = claim.finish(aborted, error);
        report(&state, from.as_deref(), &outcome);
        outcome
    });
    Ok(task.await.unwrap_or_else(|join| SwitchOutcome {
        target: String::new(),
        ok: false,
        duration_ms: 0,
        aborted_requests: 0,
        error: Some(format!("switch task failed: {join}")),
    }))
}

/// Log + event for a finished switch. The observer decides what is pushed.
fn report(state: &AppState, from: Option<&str>, o: &SwitchOutcome) {
    let node = state.node_name.as_str();
    if o.ok {
        tracing::info!(
            target: "hotswap",
            event = "switch_complete",
            node,
            from = from.unwrap_or("<none>"),
            to = %o.target,
            duration_ms = o.duration_ms,
            aborted_requests = o.aborted_requests,
            "model switch complete"
        );
        crate::observe::emit(
            crate::observe::Event::new(
                3,
                "model_switch_complete",
                format!(
                    "{node}: switched to {} in {:.1} s",
                    o.target,
                    o.duration_ms as f64 / 1000.0
                ),
            )
            .model(o.target.clone())
            .detail(outcome_json(o)),
        );
    } else {
        let why = o.error.as_deref().unwrap_or("unknown error");
        tracing::error!(
            target: "hotswap",
            event = "switch_failed",
            node,
            from = from.unwrap_or("<none>"),
            to = %o.target,
            "model switch failed: {why}"
        );
        crate::observe::emit(
            crate::observe::Event::new(
                5,
                "model_switch_failed",
                format!("{node}: switch to {} failed: {why}", o.target),
            )
            .model(o.target.clone())
            .detail(outcome_json(o)),
        );
    }
}

/// The `error.message` of an OpenAI-shaped error response.
async fn response_message(resp: Response) -> String {
    let status = resp.status();
    let body = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap_or_default();
    serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| format!("HTTP {status}"))
}

/// Parse the request body; the model is mandatory, nothing is defaulted.
pub(crate) fn parse_request(body: &[u8]) -> Result<SwitchRequest, String> {
    let req: SwitchRequest =
        serde_json::from_slice(body).map_err(|e| format!("invalid switch request: {e}"))?;
    if req.model.trim().is_empty() {
        return Err("invalid switch request: 'model' must not be empty".into());
    }
    Ok(req)
}

/// `[serving].concurrency` of `model`: how many requests this node should
/// be given at the same time. `None`: unknown model or none declared.
/// Models outside the arena registry (speech, image) are found by their
/// id among the kernel targets.
pub(crate) fn concurrency_of(state: &AppState, model: &str) -> Option<u32> {
    let card = state
        .hotswap
        .as_ref()
        .and_then(|ctx| ctx.registered(model))
        .and_then(|m| m.card.as_ref());
    match card {
        Some(card) => card.concurrency,
        None => atlas_kernels::concurrency_for_hf_id(model),
    }
}

/// Response document of a finished switch on this node. `concurrency` is
/// what the client may send at once to the model that is loaded now.
pub(crate) fn outcome_body(
    node: &str,
    concurrency: Option<u32>,
    o: &SwitchOutcome,
) -> serde_json::Value {
    let mut v = outcome_json(o);
    v["node"] = serde_json::Value::String(node.to_string());
    v["concurrency"] = concurrency.into();
    v
}

/// POST /admin/models/switch — answers when the switch finished. On the
/// master this switches the whole cluster and answers when every node
/// answered; on a worker or a single node it switches this node.
pub async fn switch_model(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let req = match parse_request(&body) {
        Ok(r) => r,
        Err(msg) => {
            return super::compact::openai_error_response(StatusCode::BAD_REQUEST, msg);
        }
    };
    let node = state.node_name.clone();
    let st = Arc::clone(&state);
    let drain_max = req.drain_max_s.map(Duration::from_secs);
    if let Some(master) = state.master.clone() {
        return super::cluster::cluster_switch(master, state, req.model, drain_max).await;
    }
    let store = state.desired_store.clone();
    match run_switch(state, req.model.clone(), drain_max).await {
        Ok(o) => {
            // A single node remembers what it serves across restarts; a
            // worker is told again by its master.
            if o.ok
                && let Some(store) = store
                && let Err(e) = store.set_model(Some(&o.target))
            {
                tracing::error!("switch: could not store the desired model: {e:#}");
            }
            let status = if o.ok {
                StatusCode::OK
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            let concurrency = loaded_model(&st).and_then(|m| concurrency_of(&st, &m));
            (status, Json(outcome_body(&node, concurrency, &o))).into_response()
        }
        Err(refusal) => refusal.into_response(&node, &req.model),
    }
}

/// GET /admin/models/switch — desired and loaded model, a running switch
/// with its stage, and the last outcome.
pub async fn switch_status(State(state): State<Arc<AppState>>) -> Response {
    let loaded = loaded_model(&state);
    let mut v = state.switch.status_json(loaded.as_deref());
    v["concurrency"] = loaded
        .as_deref()
        .and_then(|m| concurrency_of(&state, m))
        .into();
    v["node"] = serde_json::Value::String(state.node_name.clone());
    v["condition"] = serde_json::Value::String(node_condition(&state).as_str().to_string());
    Json(v).into_response()
}

/// Condition of this node for `/health` and the master.
pub(crate) fn node_condition(state: &AppState) -> crate::switch::NodeCondition {
    let loaded = loaded_model(state);
    let changing = state.switch.switching_to().is_some()
        || state
            .hotswap
            .as_ref()
            .is_some_and(|c| matches!(c.state(), SwapState::Draining | SwapState::Loading));
    crate::switch::condition(
        changing,
        state.switch.desired().as_deref(),
        loaded.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_needs_a_model_and_takes_an_optional_bound() {
        assert_eq!(
            parse_request(br#"{"model":"a/b"}"#).unwrap(),
            SwitchRequest {
                model: "a/b".into(),
                drain_max_s: None
            }
        );
        assert_eq!(
            parse_request(br#"{"model":"a/b","drain_max_s":30}"#)
                .unwrap()
                .drain_max_s,
            Some(30)
        );
        assert!(parse_request(b"{}").is_err());
        assert!(parse_request(br#"{"model":" "}"#).is_err());
        // A typo must not silently turn a bounded wait into an unbounded one.
        assert!(parse_request(br#"{"model":"a","drain_max":30}"#).is_err());
    }

    #[test]
    fn refusals_map_to_distinct_statuses() {
        assert_eq!(
            SwitchRefusal::Busy { target: "x".into() }.status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            SwitchRefusal::NotRegistered { available: vec![] }.status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            SwitchRefusal::Unavailable.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        let msg = SwitchRefusal::NotRegistered {
            available: vec!["m1".into(), "m2".into()],
        }
        .message("zz");
        assert!(msg.contains("zz") && msg.contains("m1, m2"));
    }

    #[test]
    fn outcome_body_names_the_node() {
        let o = SwitchOutcome {
            target: "m".into(),
            ok: false,
            duration_ms: 1200,
            aborted_requests: 1,
            error: Some("boom".into()),
        };
        let v = outcome_body("dgx002", Some(2), &o);
        assert_eq!(v["node"], "dgx002");
        assert_eq!(v["concurrency"], 2);
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "boom");
        assert_eq!(v["aborted_requests"], 1);
    }

    /// Every refusal of a switch carries its code as a header too — a
    /// client that retries on `switch_in_progress` need not read the body.
    #[test]
    fn a_refused_switch_names_its_code_in_the_header() {
        let resp = SwitchRefusal::Busy { target: "x".into() }.into_response("dgx1", "y");
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        assert_eq!(
            resp.headers()[crate::cluster::middleware::ERROR_CODE_HEADER],
            "switch_in_progress"
        );
    }
}
