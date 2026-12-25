// SPDX-License-Identifier: AGPL-3.0-only

//! What a registered model can do, for `GET /v1/models`.
//!
//! Every value is computed by the functions the server uses when it loads
//! the model and serves a request (vision gate, reasoning format, tool-call
//! parser, template effort levels, sampling preset selection), from the
//! model's `config.json`, its compiled MODEL.toml and `generation_config.json`
//! — at registration, so it is known before the model is loaded.

use std::path::Path;

use atlas_core::config::ModelConfig;

use crate::cli;
use crate::main_modules::hotswap::ModelCategory;

/// Default sampling values of one mode.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SamplingCard {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
}

/// Reasoning of a model that thinks.
#[derive(Debug, Clone, PartialEq)]
pub struct ReasoningCard {
    /// Thinking is on when a request does not say.
    pub default_enabled: bool,
    /// Effort names a request may give that change the model's thinking
    /// (the template's levels); empty when the template has none.
    pub efforts: Vec<String>,
    /// The template level for a request that names no effort.
    pub default_effort: Option<String>,
}

/// What a registered model can do.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCard {
    pub category: ModelCategory,
    /// `max_position_embeddings` of the checkpoint.
    pub native_context: usize,
    /// `[serving].sessions` of the kernel target.
    pub sessions: Option<u32>,
    /// `[serving].concurrency` of the kernel target: simultaneous requests
    /// per node reported to clients; `None`: none declared.
    pub concurrency: Option<u32>,
    /// Image input is served (vision tower present and built).
    pub images: bool,
    /// `--vision-max-pixels`, if set.
    pub vision_max_pixels: Option<usize>,
    pub reasoning: Option<ReasoningCard>,
    /// Name of the tool-call parser; `None`: tool calling is off.
    pub tool_parser: Option<String>,
    /// Defaults per mode come from the card (`sampling_per_mode`) rather
    /// than `generation_config.json`.
    pub sampling_per_mode: bool,
    pub sampling_thinking: SamplingCard,
    pub sampling_non_thinking: SamplingCard,
    /// Only when the model selects a separate preset for tool turns.
    pub sampling_tools: Option<SamplingCard>,
    /// A draft head for speculative decoding would be built: released
    /// (MODEL.toml `[behavior] speculative`, or `--dflash`) and with
    /// draft-head weights the model family can use.
    pub speculative: bool,
}

/// The checkpoint carries an MTP head. The loaders decide on the tensor
/// (`load_mtp_weights` checks `mtp.fc.weight`), not on the config: some
/// checkpoints ship the head without `mtp_num_hidden_layers` (e.g.
/// Qwen3-Next-80B). Only the shard headers are read.
fn has_mtp_weights(model_dir: &Path, config: &ModelConfig) -> bool {
    config.capabilities().has_mtp
        || spark_runtime::fast_weights::locate_tensors(model_dir, |n| n == "mtp.fc.weight")
            .is_ok_and(|found| !found.is_empty())
}

/// A minimal card for a model served outside the arena (transcription,
/// image generation sidecars).
pub fn sidecar_category(category: ModelCategory) -> serde_json::Value {
    serde_json::json!({ "category": category.as_str() })
}

/// The card of a generative or other arena model.
pub fn build(
    args: &cli::ServeArgs,
    category: ModelCategory,
    model_dir: &Path,
    config: &ModelConfig,
    ptx_set: &atlas_kernels::TargetPtxSet,
) -> ModelCard {
    let behavior = &ptx_set.behavior;
    let defaults = super::serve_phases::load_sampling_defaults(model_dir, args);
    let presets = &ptx_set.sampling;
    let per_mode = behavior.sampling_per_mode;
    let card_for = |thinking: bool, tools: bool| {
        let preset = crate::api::chat::select_preset_from(presets, per_mode, thinking, tools);
        let (temperature, top_k, top_p) = if per_mode {
            (preset.temperature, preset.top_k, preset.top_p)
        } else {
            (defaults.temperature, defaults.top_k, defaults.top_p)
        };
        SamplingCard {
            temperature,
            top_p,
            top_k,
            min_p: match (per_mode, preset.min_p) {
                (true, Some(card)) => card,
                _ => defaults.min_p,
            },
            presence_penalty: preset.presence_penalty,
            frequency_penalty: preset.frequency_penalty,
            repetition_penalty: preset.repetition_penalty,
        }
    };
    let supports_thinking = config.capabilities().supports_thinking;
    let thinks = !args.disable_thinking
        && super::serve_phases::reasoning_format_for(&config.model_type, supports_thinking)
            .is_some();
    let reasoning = thinks.then(|| {
        let levels = crate::tokenizer::TemplateEffort::for_model_type(&config.model_type);
        ReasoningCard {
            default_enabled: behavior.thinking_default,
            efforts: if levels.has_levels() {
                levels.request_efforts()
            } else {
                Vec::new()
            },
            default_effort: levels
                .has_levels()
                .then(|| levels.default_level().to_string()),
        }
    });
    let tool_parser = super::serve_phases::resolve_tool_call_parser(args, ptx_set, config)
        .ok()
        .flatten()
        .map(|p| p.name().to_string());
    let speculative = super::serve_phases::speculative_for(args, ptx_set)
        && (has_mtp_weights(model_dir, config) || ptx_set.dflash.is_some())
        && spark_model::factory::loader_for_config(config)
            .is_ok_and(|loader| loader.supports_draft_head());
    ModelCard {
        category,
        native_context: config.max_position_embeddings,
        sessions: ptx_set.sessions,
        concurrency: ptx_set.concurrency,
        images: super::serve_phases::serves_vision(config, ptx_set),
        vision_max_pixels: super::serve::resolve_vision_max_pixels(args).ok().flatten(),
        reasoning,
        tool_parser,
        sampling_per_mode: per_mode,
        sampling_thinking: card_for(true, false),
        sampling_non_thinking: card_for(false, false),
        sampling_tools: (!per_mode).then(|| card_for(false, true)),
        speculative,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-tensor checkpoint (`model.safetensors`) in a temp dir.
    fn checkpoint_with(tensor: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let header =
            format!(r#"{{"{tensor}":{{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}}}"#);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend([0u8, 0]);
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        dir
    }

    #[test]
    fn mtp_head_in_the_checkpoint_counts_without_the_config_field() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.mtp_num_hidden_layers = 0;
        assert!(has_mtp_weights(
            checkpoint_with("mtp.fc.weight").path(),
            &config
        ));
        assert!(!has_mtp_weights(
            checkpoint_with("lm_head.weight").path(),
            &config
        ));
    }

    #[test]
    fn config_field_alone_counts() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.mtp_num_hidden_layers = 1;
        assert!(has_mtp_weights(
            checkpoint_with("lm_head.weight").path(),
            &config
        ));
    }
}
