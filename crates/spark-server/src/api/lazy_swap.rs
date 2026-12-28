// SPDX-License-Identifier: AGPL-3.0-only

//! Request-time model gate.
//!
//! Called by every inference handler BEFORE the per-request
//! [`ModelRuntime`] snapshot is taken and before anything is enqueued to
//! the scheduler:
//!
//! - requested model == loaded model → pass through;
//! - requested model registered but not loaded → 409 `model_not_loaded`
//!   naming the loaded model. Models change only on
//!   `POST /admin/models/switch`, never because a request asked;
//! - a switch (or admin unload/load) is running → 503 + `Retry-After`;
//! - requested model not registered → 404 with a JSON body listing the
//!   available models.
//!
//! Only active in multi-model mode (`HotswapCtx.lazy_enabled`, i.e. a
//! preseed list was configured). Without it this is a pass-through and
//! single-model behaviour is unchanged.
//!
//! [`swap_to`] is the unload→load sequence the switch endpoint runs.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use super::compact::openai_error_response;
use crate::main_modules::AppState;
use crate::main_modules::hotswap::{HotswapCtx, ModelCategory, SwapState};

/// Response-header name carrying the swap latency a request paid.
pub const SWAP_HEADER: &str = "x-atlas-model-swap";

/// Ensure `requested` is the loaded model AND belongs to the endpoint's
/// category. `Ok(None)` lets the request through; `Err(response)`
/// short-circuits. Nothing here waits or swaps.
pub async fn ensure_model_active(
    state: &Arc<AppState>,
    requested: &str,
    required: ModelCategory,
    _streaming: bool,
) -> Result<Option<u64>, Response> {
    crate::observe::request_model::note(requested);
    let Some(ctx) = state.hotswap.as_ref() else {
        return Ok(None);
    };
    if !ctx.lazy_enabled || requested.is_empty() {
        // Single-model mode: whatever is loaded serves — unless an admin
        // unload took it out.
        return match ctx.state() {
            SwapState::Running => Ok(None),
            other => Err(model_unavailable(other)),
        };
    }
    // Category gate BEFORE the active-model fast path — a mis-categorized
    // request must 400 even when its model happens to be resident.
    let Some(reg) = ctx.registered(requested) else {
        // Sidecar models (transcribe, image) are configured but never in
        // the swap registry; give them the categorized 400 rather than a
        // generic 404.
        if state.transcribe_models.iter().any(|m| m == requested) {
            return Err(category_mismatch(
                requested,
                ModelCategory::Transcribe,
                required,
            ));
        }
        if state.image_models.iter().any(|m| m == requested) {
            return Err(category_mismatch(requested, ModelCategory::Image, required));
        }
        let available: Vec<&str> = ctx.registry.iter().map(|m| m.model_id.as_str()).collect();
        let body = serde_json::json!({
            "error": {
                "message": format!(
                    "model '{requested}' is not registered on this server; available: {}",
                    available.join(", ")
                ),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            },
            "available_models": available,
        });
        return Err((StatusCode::NOT_FOUND, axum::Json(body)).into_response());
    };
    if reg.category != required {
        return Err(category_mismatch(requested, reg.category, required));
    }
    // The sidecar that is in next to the main model serves its own model.
    if state.gen_sidecar_model().as_deref() == Some(requested) {
        return Ok(None);
    }
    // Models change only on `POST /admin/models/switch`: a request for
    // anything but the loaded model is refused at once, never queued and
    // never a reason to swap (docs/design/cluster-master.md §3).
    match resident_verdict(
        ctx.state(),
        &ctx.active_model().model_id,
        crate::sidecars::resident_model().as_deref(),
        requested,
    ) {
        Resident::Yes => Ok(None),
        Resident::Changing => Err(model_switching(
            state.switch.switching_to().as_deref(),
            Some(requested),
        )),
        Resident::Other(loaded) => Err(model_not_loaded(requested, loaded.as_deref())),
    }
}

/// Whether the requested model is the one in memory.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Resident {
    Yes,
    /// The arena is draining or loading; nothing can be served right now.
    Changing,
    /// Another model (named) or none is loaded.
    Other(Option<String>),
}

/// Pure residency check: arena state + arena model + resident sidecar
/// against the requested id.
pub(crate) fn resident_verdict(
    arena_state: SwapState,
    arena_model: &str,
    sidecar: Option<&str>,
    requested: &str,
) -> Resident {
    match arena_state {
        SwapState::Running if arena_model == requested => Resident::Yes,
        SwapState::Running => Resident::Other(Some(arena_model.to_string())),
        SwapState::NoModel if sidecar == Some(requested) => Resident::Yes,
        SwapState::NoModel => Resident::Other(sidecar.map(str::to_string)),
        SwapState::Draining | SwapState::Loading => Resident::Changing,
    }
}

/// 503 + Retry-After: single-model server whose model is unloaded or
/// mid-reload (admin unload/load).
fn model_unavailable(state: SwapState) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!("no model available (state: {}); retry shortly", state.as_str()),
            "type": "server_error",
            "param": null,
            "code": "model_unavailable",
        },
        "state": state.as_str(),
    });
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [(axum::http::header::RETRY_AFTER, "1")],
        axum::Json(body),
    )
        .into_response()
}

/// 409: the requested model is not the loaded one. Names the loaded
/// model so the client can tell a wrong request from a missing switch.
pub(crate) fn model_not_loaded(requested: &str, loaded: Option<&str>) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!(
                "model '{requested}' is not loaded (loaded: {}); models change only via \
                 POST /admin/models/switch",
                loaded.unwrap_or("none"),
            ),
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_loaded",
        },
        "loaded_model": loaded,
    });
    let mut resp = (StatusCode::CONFLICT, axum::Json(body)).into_response();
    // For the cluster master: why, and what this node holds instead.
    let headers = resp.headers_mut();
    headers.insert(
        crate::cluster::middleware::ERROR_CODE_HEADER,
        axum::http::HeaderValue::from_static("model_not_loaded"),
    );
    if let Some(v) = loaded.and_then(|l| axum::http::HeaderValue::from_str(l).ok()) {
        headers.insert(crate::cluster::middleware::LOADED_MODEL_HEADER, v);
    }
    resp
}

/// The refusal's code as a header, for clients that route on it without
/// reading the body.
pub(crate) fn error_code_header(code: &'static str) -> [(axum::http::HeaderName, &'static str); 1] {
    [(
        axum::http::HeaderName::from_static(crate::cluster::middleware::ERROR_CODE_HEADER),
        code,
    )]
}

/// 503 + Retry-After: a model switch is running. `requested` is the model
/// the request named, where the refusing layer has read it; the gates in
/// front of the handlers refuse before the body is parsed and pass `None`.
pub(crate) fn model_switching(target: Option<&str>, requested: Option<&str>) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!(
                "a model switch{} is running; {} cannot be served right now — \
                 retry after it finished",
                target.map(|t| format!(" to '{t}'")).unwrap_or_default(),
                requested.map_or_else(|| "requests".to_string(), |m| format!("'{m}'")),
            ),
            "type": "server_error",
            "param": "model",
            "code": "model_switching",
        },
        "switching_to": target,
    });
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [
            (axum::http::header::RETRY_AFTER, SWITCH_RETRY_AFTER_SECS),
            (
                axum::http::HeaderName::from_static(crate::cluster::middleware::ERROR_CODE_HEADER),
                "model_switching",
            ),
        ],
        axum::Json(body),
    )
        .into_response()
}

/// `Retry-After` of every "switch is running" refusal.
pub(crate) const SWITCH_RETRY_AFTER_SECS: &str = "5";

/// Perform (or piggyback on) the unload→load sequence. Serialized against
/// admin snapshot/unload/load operations by the same `admin_lock`.
pub(crate) async fn swap_to(ctx: &Arc<HotswapCtx>, target: &str) -> Result<(), Response> {
    let _admin = ctx.admin_lock.lock().await;
    // A sidecar target loads outside the arena, as the only model in memory.
    if let Some(kind) = super::sidecar_gate::kind_of(target) {
        return super::sidecar_gate::load_exclusive(ctx, kind, target)
            .await
            .map_err(|e| swap_error(format!("load '{target}' failed: {e:#}")));
    }
    // Re-check under the lock: a concurrent request may have completed
    // this exact swap while we waited.
    if ctx.state() == SwapState::Running && ctx.active_model().model_id == target {
        return Ok(());
    }
    unload_arena(ctx).await.map_err(swap_error)?;

    // The scheduler unloads a resident sidecar before it loads `target`.
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    ctx.scheduler
        .push_control(crate::scheduler::ControlMsg::Load {
            model: Some(target.to_string()),
            reply: reply_tx,
        });
    match tokio::time::timeout(std::time::Duration::from_secs(900), reply_rx).await {
        Ok(Ok(Ok(_stats))) => Ok(()),
        Ok(Ok(Err(e))) => Err(swap_error(format!("load '{target}' failed: {e:#}"))),
        Ok(Err(_)) => Err(swap_error("load reply channel dropped (scheduler died?)")),
        Err(_) => Err(swap_error(format!("load '{target}' timed out after 900 s"))),
    }
}

/// Drain and unload the active arena model (empty/short drain; in-flight
/// decode gets the existing 2 s grace, then finish_reason "model_swap").
/// Returns `true` when a model was unloaded, `false` when the arena was
/// already empty. The caller holds `admin_lock`.
pub(super) async fn unload_arena(ctx: &Arc<HotswapCtx>) -> anyhow::Result<bool> {
    match ctx.state() {
        SwapState::NoModel => return Ok(false),
        SwapState::Running => {}
        other => anyhow::bail!(
            "cannot unload the arena model: state is '{}' (want 'running' or 'unloaded')",
            other.as_str()
        ),
    }
    ctx.set_state(SwapState::Draining);
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    ctx.scheduler
        .push_control(crate::scheduler::ControlMsg::Unload { reply: reply_tx });
    match tokio::time::timeout(std::time::Duration::from_secs(60), reply_rx).await {
        Ok(Ok(Ok(_stats))) => {}
        Ok(Ok(Err(e))) => anyhow::bail!("unload failed: {e:#}"),
        Ok(Err(_)) => anyhow::bail!("unload reply channel dropped (scheduler died?)"),
        Err(_) => anyhow::bail!("unload timed out after 60 s"),
    }
    // The scheduler flips to NoModel just after replying.
    for _ in 0..100 {
        if ctx.state() == SwapState::NoModel {
            return Ok(true);
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    anyhow::bail!("arena did not reach 'unloaded' after the unload reply")
}

/// The Phase-K category 400: names the model's actual category, the
/// endpoint that refused it, and the endpoint that serves it. Never a
/// silent fallback.
fn category_mismatch(requested: &str, actual: ModelCategory, required: ModelCategory) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!(
                "model '{requested}' is categorized as {} and not available on {}; \
                 use {} instead",
                actual.as_str(),
                required.endpoint(),
                actual.endpoint(),
            ),
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_wrong_category",
        },
        "model_category": actual.as_str(),
        "model_endpoint": actual.endpoint(),
    });
    (StatusCode::BAD_REQUEST, axum::Json(body)).into_response()
}

fn swap_error(msg: impl std::fmt::Display) -> Response {
    openai_error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!("lazy model swap failed: {msg}"),
    )
}

/// Attach the swap-latency header to a response (no-op when `ms` is None).
pub fn attach_swap_header(mut resp: Response, ms: Option<u64>) -> Response {
    if let Some(ms) = ms
        && let Ok(v) = axum::http::HeaderValue::from_str(&ms.to_string())
    {
        resp.headers_mut()
            .insert(axum::http::HeaderName::from_static(SWAP_HEADER), v);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn json_of(resp: Response) -> (StatusCode, Option<String>, serde_json::Value) {
        let status = resp.status();
        let retry = resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let body = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        (status, retry, serde_json::from_slice(&body).unwrap())
    }

    #[test]
    fn only_the_loaded_model_is_resident() {
        use Resident::*;
        assert_eq!(resident_verdict(SwapState::Running, "a", None, "a"), Yes);
        assert_eq!(
            resident_verdict(SwapState::Running, "a", None, "b"),
            Other(Some("a".into()))
        );
        // Empty arena: nothing is loaded, the stale arena id does not count.
        assert_eq!(
            resident_verdict(SwapState::NoModel, "a", None, "a"),
            Other(None)
        );
        // A resident sidecar is the loaded model while the arena is empty.
        assert_eq!(
            resident_verdict(SwapState::NoModel, "a", Some("whisper"), "whisper"),
            Yes
        );
        assert_eq!(
            resident_verdict(SwapState::NoModel, "a", Some("whisper"), "a"),
            Other(Some("whisper".into()))
        );
        for st in [SwapState::Draining, SwapState::Loading] {
            assert_eq!(resident_verdict(st, "a", None, "a"), Changing);
        }
    }

    #[tokio::test]
    async fn a_model_that_is_not_loaded_is_a_409_naming_the_loaded_one() {
        let (status, retry, v) = json_of(model_not_loaded("b", Some("a"))).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(retry.is_none(), "retrying does not help without a switch");
        assert_eq!(v["error"]["code"], "model_not_loaded");
        assert_eq!(v["loaded_model"], "a");
        // The master reads the reason and the loaded model from headers.
        let resp = model_not_loaded("b", Some("a"));
        assert_eq!(resp.headers()["x-atlas-error-code"], "model_not_loaded");
        assert_eq!(resp.headers()["x-atlas-loaded-model"], "a");
        let (_, _, v) = json_of(model_not_loaded("b", None)).await;
        assert!(v["loaded_model"].is_null());
    }

    #[tokio::test]
    async fn a_running_switch_is_a_503_with_retry_after() {
        let (status, retry, v) = json_of(model_switching(Some("b"), Some("a"))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry.as_deref(), Some(SWITCH_RETRY_AFTER_SECS));
        assert_eq!(v["error"]["code"], "model_switching");
        assert_eq!(v["switching_to"], "b");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("'a' cannot")
        );
    }

    /// The gate in front of the handlers has not read the body: its
    /// refusal must not put a placeholder where a model name belongs.
    #[tokio::test]
    async fn a_refusal_before_the_body_was_read_names_no_model() {
        let (_, _, v) = json_of(model_switching(Some("b"), None)).await;
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("to 'b' is running; requests cannot"),
            "{message}"
        );
    }
}
