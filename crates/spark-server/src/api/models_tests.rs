// SPDX-License-Identifier: AGPL-3.0-only

use serde_json::json;

use super::entry;
use crate::main_modules::hotswap::ModelCategory;
use crate::main_modules::model_card::{ModelCard, ReasoningCard, SamplingCard};

fn sampling(temperature: f32, top_p: f32, presence: f32) -> SamplingCard {
    SamplingCard {
        temperature,
        top_p,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: presence,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
    }
}

/// Qwen4 as registered: text only, thinks by default at level high, XML
/// tool calls, values per mode from its card.
fn qwen4() -> ModelCard {
    ModelCard {
        category: ModelCategory::Generative,
        native_context: 1_048_576,
        sessions: Some(4),
        concurrency: Some(4),
        images: false,
        vision_max_pixels: None,
        reasoning: Some(ReasoningCard {
            default_enabled: true,
            efforts: vec!["high".into(), "low".into(), "xhigh".into()],
            default_effort: Some("high".into()),
        }),
        tool_parser: Some("qwen3_xml".into()),
        sampling_per_mode: true,
        sampling_thinking: sampling(1.0, 0.95, 0.0),
        sampling_non_thinking: sampling(0.7, 0.8, 1.5),
        sampling_tools: None,
        speculative: false,
    }
}

#[test]
fn a_text_only_thinking_model_reports_what_it_takes_and_its_defaults() {
    let v = entry("RadixArk/Qwen4-35B-A3B-NVFP4", &qwen4(), false, None);
    assert_eq!(v["object"], "model");
    assert_eq!(v["context_length"], 1_048_576);
    assert_eq!(v["architecture"]["input_modalities"], json!(["text"]));
    assert_eq!(v["architecture"]["modality"], "text->text");
    assert_eq!(v["atlas"]["inputs"]["image"]["supported"], false);
    assert_eq!(v["atlas"]["inputs"]["video"]["supported"], false);
    assert_eq!(v["reasoning"]["default_enabled"], true);
    assert_eq!(v["reasoning"]["default_effort"], "high");
    // Thinking is the default mode, so its values are the defaults.
    assert_eq!(v["default_parameters"]["temperature"], 1.0);
    let non = &v["atlas"]["sampling"]["non_thinking"];
    assert_eq!(
        (
            non["temperature"].as_f64(),
            non["presence_penalty"].as_f64()
        ),
        (Some(0.699999988079071), Some(1.5))
    );
    assert_eq!(v["atlas"]["sampling"]["source"], "model_card_per_mode");
    assert!(v["atlas"]["sampling"].get("tools").is_none());
    let params = v["supported_parameters"].as_array().unwrap();
    for p in ["temperature", "reasoning", "tools", "tool_choice"] {
        assert!(params.contains(&json!(p)), "{p}");
    }
    assert_eq!(v["atlas"]["loaded"], false);
    assert_eq!(
        v["atlas"]["context"]["per_session"],
        serde_json::Value::Null
    );
    assert_eq!(v["atlas"]["speculative"]["available"], false);
    assert_eq!(v["atlas"]["speculative"]["request_field"], "speculative");
}

#[test]
fn a_loaded_model_reports_its_exact_window() {
    let v = entry("m", &qwen4(), true, Some(1_048_576));
    assert_eq!(v["atlas"]["loaded"], true);
    assert_eq!(v["atlas"]["context"]["per_session"], 1_048_576);
    assert_eq!(v["top_provider"]["max_completion_tokens"], 1_048_576);
}

#[test]
fn a_vision_model_lists_image_input_with_its_limits() {
    let mut card = qwen4();
    card.images = true;
    card.vision_max_pixels = Some(1_000_000);
    let v = entry("vl", &card, false, None);
    assert_eq!(
        v["architecture"]["input_modalities"],
        json!(["text", "image"])
    );
    assert_eq!(v["architecture"]["modality"], "text+image->text");
    let image = &v["atlas"]["inputs"]["image"];
    assert_eq!(image["sources"], json!(["data_url", "base64"]));
    assert_eq!(image["url_fetch"], false);
    assert_eq!(image["max_pixels"], 1_000_000);
}

#[test]
fn other_categories_report_no_chat_parameters() {
    let mut card = qwen4();
    card.category = ModelCategory::Embed;
    let v = entry("embed", &card, false, None);
    assert_eq!(
        v["architecture"]["output_modalities"],
        json!(["embeddings"])
    );
    assert_eq!(v["supported_parameters"], json!([]));
    assert!(v.get("reasoning").is_none());
    assert!(v["atlas"].get("sampling").is_none());
    assert_eq!(v["endpoints"], json!(["/v1/embeddings"]));
}

#[test]
fn a_model_with_a_tools_preset_lists_it_and_drops_tool_fields_without_a_parser() {
    let mut card = qwen4();
    card.sampling_per_mode = false;
    card.sampling_tools = Some(sampling(0.6, 0.9, 0.0));
    card.tool_parser = None;
    card.reasoning = None;
    let v = entry("m", &card, false, None);
    assert_eq!(v["atlas"]["sampling"]["source"], "generation_config");
    assert_eq!(
        v["atlas"]["sampling"]["tools"]["top_p"].as_f64(),
        Some(0.8999999761581421)
    );
    let params = v["supported_parameters"].as_array().unwrap();
    assert!(!params.contains(&json!("tools")) && !params.contains(&json!("reasoning")));
    assert_eq!(v["atlas"]["tools"]["supported"], false);
    assert!(v.get("reasoning").is_none());
    // Without thinking the non-thinking values are the defaults.
    assert_eq!(v["default_parameters"]["presence_penalty"], 1.5);
}
