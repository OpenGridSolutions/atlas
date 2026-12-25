// SPDX-License-Identifier: AGPL-3.0-only

//! `GET /v1/models` and `GET /v1/models/{id}`: every registered model with
//! what it can do.
//!
//! The OpenAI fields (`id`, `object`, `created`, `owned_by`) stay; the
//! capability fields follow the names OpenRouter's models listing uses
//! (`context_length`, `architecture.input_modalities`, `top_provider`,
//! `supported_parameters`, `default_parameters`, `reasoning`), so clients
//! that read those understand them; what OpenRouter has no field for is in
//! `atlas`. The values come from [`ModelCard`], built at registration from
//! what the server applies. Client contract: docs/design/models-endpoint.md.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use super::compact::openai_error_response;
use crate::AppState;
use crate::main_modules::hotswap::{ModelCategory, SwapState};
use crate::main_modules::model_card::{ModelCard, SamplingCard};

/// Request parameters every generative model honors (OpenRouter names).
const GENERATIVE_PARAMETERS: [&str; 15] = [
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "logit_bias",
    "stop",
    "seed",
    "response_format",
    "logprobs",
    "top_logprobs",
    "min_tokens",
];

/// Atlas request fields beyond OpenRouter's vocabulary.
const ATLAS_PARAMETERS: [&str; 7] = [
    "max_completion_tokens",
    "speculative",
    "top_n_sigma",
    "reasoning_effort",
    "chat_template_kwargs",
    "accepted_processing_time",
    "repetition_detection",
];

/// One model in the listing; `loaded`: it is the model in memory now, with
/// `window` its exact per-session context.
fn entry(id: &str, card: &ModelCard, loaded: bool, window: Option<usize>) -> Value {
    let context = window.unwrap_or(card.native_context);
    let generative = card.category == ModelCategory::Generative;
    let mut inputs = vec!["text"];
    if card.images {
        inputs.push("image");
    }
    let output = match card.category {
        ModelCategory::Embed => "embeddings",
        ModelCategory::Rerank => "scores",
        _ => "text",
    };
    let mut parameters: Vec<&str> = Vec::new();
    if generative {
        parameters.extend(GENERATIVE_PARAMETERS);
        if card.reasoning.is_some() {
            parameters.push("reasoning");
        }
        if card.tool_parser.is_some() {
            parameters.extend(["tools", "tool_choice"]);
        }
    }
    let default_mode = match &card.reasoning {
        Some(r) if r.default_enabled => &card.sampling_thinking,
        _ => &card.sampling_non_thinking,
    };
    let mut out = json!({
        "id": id,
        "object": "model",
        "created": crate::openai::unix_timestamp(),
        "owned_by": "atlas-spark",
        "name": id,
        "hugging_face_id": id,
        "context_length": context,
        "architecture": {
            "modality": format!("{}->{output}", inputs.join("+")),
            "input_modalities": inputs,
            "output_modalities": [output],
            "tokenizer": "Other",
            "instruct_type": null,
        },
        "top_provider": {
            "context_length": context,
            "max_completion_tokens": if generative { json!(context) } else { Value::Null },
            "is_moderated": false,
        },
        "per_request_limits": null,
        "supported_parameters": parameters,
        "default_parameters": if generative { sampling(default_mode) } else { Value::Null },
        "endpoints": [card.category.endpoint()],
        "atlas": atlas_block(card, loaded, window),
    });
    if let (true, Some(r)) = (generative, &card.reasoning) {
        out["reasoning"] = json!({
            "mandatory": false,
            "default_enabled": r.default_enabled,
            "supported_efforts": r.efforts,
            "default_effort": r.default_effort,
        });
    }
    out
}

fn sampling(s: &SamplingCard) -> Value {
    serde_json::to_value(s).unwrap_or(Value::Null)
}

fn atlas_block(card: &ModelCard, loaded: bool, window: Option<usize>) -> Value {
    use spark_model::vision_preprocess::{HARD_MAX_PIXELS, MIN_PIXELS, VISION_MAX_PATCHES};
    let generative = card.category == ModelCategory::Generative;
    let max_pixels = card
        .vision_max_pixels
        .map_or(HARD_MAX_PIXELS as usize, |p| {
            p.min(HARD_MAX_PIXELS as usize)
        });
    let image = if card.images {
        json!({
            "supported": true,
            "part_type": "image_url",
            "sources": ["data_url", "base64"],
            "url_fetch": false,
            "min_pixels": MIN_PIXELS,
            "max_pixels": max_pixels,
            "max_patches": VISION_MAX_PATCHES,
            "max_images_per_request": null,
        })
    } else {
        json!({ "supported": false })
    };
    let mut block = json!({
        "category": card.category.as_str(),
        "loaded": loaded,
        "concurrency_per_node": card.concurrency,
        "context": {
            "native": card.native_context,
            "sessions": card.sessions,
            "per_session": window,
        },
        "inputs": {
            "text": { "supported": true },
            "image": image,
            "video": { "supported": false },
            "audio": { "supported": false },
        },
    });
    if !generative {
        return block;
    }
    let mut modes = json!({
        "source": if card.sampling_per_mode { "model_card_per_mode" } else { "generation_config" },
        "thinking": sampling(&card.sampling_thinking),
        "non_thinking": sampling(&card.sampling_non_thinking),
    });
    if let Some(tools) = &card.sampling_tools {
        modes["tools"] = sampling(tools);
    }
    block["sampling"] = modes;
    block["parameters"] = json!(ATLAS_PARAMETERS);
    block["max_tokens_default"] = json!("rest_of_context");
    if let Some(r) = &card.reasoning {
        block["reasoning"] = json!({
            "switch": ["chat_template_kwargs.enable_thinking", "reasoning.effort: none"],
            "efforts_change_template_level": !r.efforts.is_empty(),
            "forced_end": "only with a budget the client names (thinking.budget_tokens, thinking_token_budget)",
        });
    }
    block["tools"] = json!({
        "supported": card.tool_parser.is_some(),
        "parser": card.tool_parser,
        "tool_choice": ["auto", "none", "required", "function"],
        "parallel_tool_calls": false,
    });
    block["speculative"] = json!({
        "available": card.speculative,
        "request_field": "speculative",
    });
    block
}

/// Every model the server can serve, in listing order.
fn listing(state: &AppState) -> Vec<(String, Value)> {
    let window = state.max_seq_len();
    let mut out: Vec<(String, Value)> = match state.hotswap.as_ref() {
        Some(ctx) => {
            let active = ctx.active_model();
            let running = ctx.state() == SwapState::Running;
            ctx.registry
                .iter()
                .map(|m| {
                    let loaded = running && active.model_id == m.model_id && window > 0;
                    let value = match &m.card {
                        Some(card) => entry(&m.model_id, card, loaded, loaded.then_some(window)),
                        None => minimal(&m.model_id, m.category),
                    };
                    (m.model_id.clone(), value)
                })
                .collect()
        }
        None => {
            let id = state.runtime().model_name.clone();
            let value = entry(
                &id,
                &state.boot_card,
                window > 0,
                (window > 0).then_some(window),
            );
            vec![(id, value)]
        }
    };
    for (ids, category) in [
        (&state.transcribe_models, ModelCategory::Transcribe),
        (&state.image_models, ModelCategory::Image),
    ] {
        for id in ids {
            if !out.iter().any(|(known, _)| known == id) {
                out.push((id.clone(), minimal(id, category)));
            }
        }
    }
    out
}

/// A model served outside the arena (transcription, image generation).
fn minimal(id: &str, category: ModelCategory) -> Value {
    let mut atlas = crate::main_modules::model_card::sidecar_category(category);
    atlas["concurrency_per_node"] = atlas_kernels::concurrency_for_hf_id(id).into();
    json!({
        "id": id,
        "object": "model",
        "created": crate::openai::unix_timestamp(),
        "owned_by": "atlas-spark",
        "endpoints": [category.endpoint()],
        "atlas": atlas,
    })
}

/// GET /v1/models
pub async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let data: Vec<Value> = listing(&state).into_iter().map(|(_, v)| v).collect();
    Json(json!({ "object": "list", "data": data }))
}

/// GET /v1/models/{model_id}
pub async fn get_model(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(model_id): axum::extract::Path<String>,
) -> Response {
    match listing(&state).into_iter().find(|(id, _)| *id == model_id) {
        Some((_, value)) => Json(value).into_response(),
        None => openai_error_response(
            StatusCode::NOT_FOUND,
            format!("The model '{model_id}' does not exist"),
        ),
    }
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;
