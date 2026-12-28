// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Json, Response, Sse};
use futures::StreamExt;
use std::sync::Arc;
use tokio_stream::wrappers::ReceiverStream;

use super::chat_stream::chat_completions_stream;
use super::responses_stream::responses_endpoint_stream;
use super::responses_translate::{
    build_responses_usage, emit, find_frame_end, translate_chat_response_to_responses,
};
use super::stored::extract_assistant_incoming_message;
use crate::AppState;
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, ModelInfo, ModelListResponse, Usage,
};
use crate::tool_parser;

// Sibling-cluster items hoisted from the original `api.rs`. These uses
// give every sub-file access to helpers that the un-split file took for
// granted via single-module visibility.
use super::chat::chat_completions_inner;
use super::compact::{compact_messages, openai_error_response, openai_error_response_with_param};
use super::completions::not_supported;
use super::inference_impl::{extract_thinking, strip_stop_sequences, tokenize_stop_sequences};
use super::inference_types::{
    GrammarSpec, InferenceRequest, InferenceResponse, StreamEvent, TokenLogprobs,
};
use super::sanitizer::{
    F7_STALL_REFUSE_THRESHOLD, F7_STALL_WARN_THRESHOLD, F7StallBuckets, ToolKind, classify_tool,
    extract_bash_final_action, primary_arg_for_tool, sanitize_content_chunk,
};
use super::strip::strip_thinking_tags;

// Re-export sibling helpers via crate::api::* for short paths.
use super::inference_types::*;
use super::sanitizer::*;

pub async fn cancel_response(axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    openai_error_response_with_param(
        StatusCode::BAD_REQUEST,
        format!(
            "Response '{id}' cannot be cancelled: Atlas completes responses synchronously. Cancel only applies when the request was created with `background: true`, which this server does not support."
        ),
        Some("id"),
        Some("response_not_cancellable"),
    )
}

/// GET /metrics — Prometheus metrics endpoint.
pub async fn metrics_handler() -> impl IntoResponse {
    use prometheus::Encoder;
    use std::fmt::Write;

    let encoder = prometheus::TextEncoder::new();
    let metric_families = prometheus::gather();
    let mut buffer = Vec::new();
    encoder.encode(&metric_families, &mut buffer).unwrap();
    let mut text = String::from_utf8(buffer).unwrap_or_default();

    // Prefix cache counters (global atomics from spark-runtime)
    let hits = spark_runtime::prefix_cache::cache_hit_count();
    let misses = spark_runtime::prefix_cache::cache_miss_count();
    let hit_tokens = spark_runtime::prefix_cache::cache_hit_tokens_total();
    let total = hits + misses;
    let hit_rate = if total > 0 {
        hits as f64 / total as f64
    } else {
        0.0
    };

    let _ = write!(
        text,
        "\
        # HELP atlas_prefix_cache_hits_total Prefix cache lookups that found cached blocks\n\
        # TYPE atlas_prefix_cache_hits_total counter\n\
        atlas_prefix_cache_hits_total {hits}\n\
        # HELP atlas_prefix_cache_misses_total Prefix cache lookups with no match\n\
        # TYPE atlas_prefix_cache_misses_total counter\n\
        atlas_prefix_cache_misses_total {misses}\n\
        # HELP atlas_prefix_cache_hit_tokens_total Tokens reused from prefix cache\n\
        # TYPE atlas_prefix_cache_hit_tokens_total counter\n\
        atlas_prefix_cache_hit_tokens_total {hit_tokens}\n\
        # HELP atlas_prefix_cache_hit_rate Prefix cache hit rate (0-1)\n\
        # TYPE atlas_prefix_cache_hit_rate gauge\n\
        atlas_prefix_cache_hit_rate {hit_rate:.4}\n"
    );

    // Entropy monitoring (global atomics from spark-runtime sampler)
    let entropy = spark_runtime::sampler::last_entropy();
    let low_entropy = spark_runtime::sampler::low_entropy_token_count();
    let total_sampled = spark_runtime::sampler::total_sampled_token_count();
    let low_ratio = if total_sampled > 0 {
        low_entropy as f64 / total_sampled as f64
    } else {
        0.0
    };

    let _ = write!(
        text,
        "\
        # HELP atlas_token_entropy_last Most recent per-token entropy (nats)\n\
        # TYPE atlas_token_entropy_last gauge\n\
        atlas_token_entropy_last {entropy:.4}\n\
        # HELP atlas_low_entropy_tokens_total Tokens with entropy below 0.3\n\
        # TYPE atlas_low_entropy_tokens_total counter\n\
        atlas_low_entropy_tokens_total {low_entropy}\n\
        # HELP atlas_low_entropy_ratio Fraction of tokens with entropy below 0.3\n\
        # TYPE atlas_low_entropy_ratio gauge\n\
        atlas_low_entropy_ratio {low_ratio:.4}\n"
    );

    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        text,
    )
}

/// GET /health — readiness probe (503 while model is loading).
pub async fn health(State(state): State<Arc<AppState>>) -> Response {
    // Sticky CUDA error (Todo.md 1.4, case D1): the context is poisoned,
    // every request will fail until restart — tell orchestrators 503
    // once instead of streaming per-request 500s.
    if let Some(detail) = spark_runtime::cuda_err::sticky() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "cuda_context_poisoned",
                "detail": detail,
                "action": "restart the server",
            })),
        )
            .into_response();
    }
    // Node identity + switch condition ride on every answer: the master
    // routes by `condition` and `model`, operators see which machine
    // answered. The HTTP status stays 200 whenever the process can take
    // a switch — an empty or mismatched node is alive, just not serving.
    let decorate = |mut v: serde_json::Value| {
        v["node"] = state.node_name.clone().into();
        v["role"] = state.cluster.role.as_str().into();
        let condition = super::switch::node_condition(&state);
        v["status"] = status_under(condition, v["status"].as_str()).into();
        v["condition"] = condition.as_str().into();
        v["desired_model"] = state.switch.desired().into();
        // Sidecars (docs/design/sidecar-models.md): whether the main model
        // was switched in with room for one, and which one is in.
        v["sidecars_enabled"] = state
            .sidecar_mode
            .load(std::sync::atomic::Ordering::Acquire)
            .into();
        v["sidecar"] = super::sidecar_switch::loaded_sidecar(&state).into();
        v
    };
    // TEL-2: swap lifecycle states. `draining`/`swapping` answer 200 —
    // the server is alive; requests are refused by the gate meanwhile.
    if let Some(ctx) = state.hotswap.as_ref() {
        use crate::main_modules::hotswap::SwapState;
        match ctx.state() {
            SwapState::Draining => {
                return Json(decorate(
                    serde_json::json!({"status": "draining", "model": null}),
                ))
                .into_response();
            }
            SwapState::Loading => {
                return Json(decorate(
                    serde_json::json!({"status": "swapping", "model": null}),
                ))
                .into_response();
            }
            SwapState::NoModel if ctx.lazy_enabled => {
                // Empty arena (or a resident sidecar): a model gets here
                // only through POST /admin/models/switch.
                return Json(decorate(serde_json::json!({
                    "status": "ready",
                    "model": crate::sidecars::resident_model(),
                })))
                .into_response();
            }
            _ => {}
        }
    }
    if state.model_ready.load(std::sync::atomic::Ordering::Relaxed) {
        Json(decorate(
            serde_json::json!({"status": "ready", "model": &state.runtime().model_name}),
        ))
        .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(decorate(
                serde_json::json!({"status": "loading", "model": null}),
            )),
        )
            .into_response()
    }
}

/// `status` never says `ready` while a switch runs: between the unload and
/// the load nothing is in memory, and the engine's own state (empty, with
/// no switch of its own under way) would read as ready.
fn status_under(condition: crate::switch::NodeCondition, status: Option<&str>) -> String {
    match (condition, status) {
        (crate::switch::NodeCondition::Switching, Some("ready")) => "swapping".into(),
        (_, status) => status.unwrap_or_default().into(),
    }
}

/// GET /health/live — liveness probe (always 200).
pub async fn health_live() -> &'static str {
    "ok"
}

/// POST /tokenize — tokenize text or chat messages, return token IDs and count.
pub async fn tokenize(
    State(state): State<Arc<AppState>>,
    req: Result<Json<crate::openai::TokenizeRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(r) => r,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid request JSON: {e}"),
            );
        }
    };

    let rt = state.runtime();
    let tokens = if let Some(ref prompt) = req.prompt {
        match rt.tokenizer.encode(prompt) {
            Ok(t) => t,
            Err(e) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("Tokenization error: {e}"),
                );
            }
        }
    } else if let Some(ref messages) = req.messages {
        let json_messages: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content.text}))
            .collect();
        match rt.tokenizer.apply_chat_template_jinja(
            &json_messages,
            None,
            false,
            rt.behavior.disable_tool_steering,
        ) {
            Ok(t) => t,
            Err(e) => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("Tokenization error: {e}"),
                );
            }
        }
    } else {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "Either 'prompt' or 'messages' is required".to_string(),
        );
    };

    let count = tokens.len();
    Json(crate::openai::TokenizeResponse { tokens, count }).into_response()
}

/// Request body for POST /detokenize.
#[derive(serde::Deserialize)]
pub struct DetokenizeRequest {
    tokens: Vec<u32>,
}

/// POST /detokenize — decode token IDs back to text.
pub async fn detokenize(
    State(state): State<Arc<AppState>>,
    req: Result<Json<DetokenizeRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(r) => r,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid request JSON: {e}"),
            );
        }
    };
    match state.runtime().tokenizer.decode(&req.tokens) {
        Ok(text) => Json(serde_json::json!({"text": text})).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::status_under;
    use crate::switch::NodeCondition;

    #[test]
    fn health_is_not_ready_while_a_switch_runs() {
        assert_eq!(
            status_under(NodeCondition::Switching, Some("ready")),
            "swapping"
        );
        assert_eq!(
            status_under(NodeCondition::Switching, Some("draining")),
            "draining"
        );
        assert_eq!(status_under(NodeCondition::Ready, Some("ready")), "ready");
        assert_eq!(status_under(NodeCondition::NoModel, Some("ready")), "ready");
    }
}
