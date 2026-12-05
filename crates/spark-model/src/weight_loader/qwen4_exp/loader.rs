// SPDX-License-Identifier: AGPL-3.0-only

//! Weight loader of the `qwen4_exp` family (Qwen3.8-Flash-Next, Qwen4).

use anyhow::{Result, bail};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::inventory::{self, LM};
use super::tensors::table;
use crate::layer::TransformerLayer;
use crate::layers::qwen4_exp::Qwen4ExpShared;
use crate::weight_loader::{ModelWeightLoader, TensorFilter};
use crate::weight_map::{DenseWeight, MtpWeights};

pub struct Qwen4ExpWeightLoader;

/// Whether the index keys of the sparse attention are stored in FP8: with a
/// quantised KV cache, as the reference deployment of the model does; a
/// BF16 cache keeps them in BF16 as well.
pub fn index_keys_fp8(kv_dtype: KvCacheDtype) -> bool {
    kv_dtype == KvCacheDtype::Nvfp4
}

impl ModelWeightLoader for Qwen4ExpWeightLoader {
    fn supports_tp(&self) -> bool {
        false
    }

    fn load_layers(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        layer_kv_dtypes: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>> {
        // Per attention layer BF16 or NVFP4, so boundary layers can stay at
        // full precision (--kv-high-precision-layers).
        if let Some(other) = layer_kv_dtypes
            .iter()
            .find(|d| !matches!(d, KvCacheDtype::Bf16 | KvCacheDtype::Nvfp4))
        {
            bail!(
                "the qwen4_exp family reads a BF16 or NVFP4 KV cache, not {other} \
                 (--kv-cache-dtype bf16 | nvfp4)"
            );
        }
        let compressed = super::layers::has_compressed_expert_scales(store, 0);
        let shared = Qwen4ExpShared::new(gpu, config, compressed)?;
        tracing::info!(
            "qwen4_exp: {:.1} MiB working memory (expert scales {})",
            shared.scratch_bytes() as f64 / (1024.0 * 1024.0),
            if compressed {
                "compressed, expanded per token"
            } else {
                "plain"
            }
        );
        super::layers::load_layers(store, config, gpu, &shared, 0..config.num_hidden_layers)
    }

    fn load_embedding(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        Ok(DenseWeight {
            weight: table(
                store,
                &format!("{LM}.embed_tokens.weight"),
                WeightDtype::BF16,
                config.vocab_size,
                config.hidden_size,
            )?,
        })
    }

    /// The model has no final norm: the last layer's mixer produces the
    /// LM-head input and [`Self::final_norm_kernel`] passes it through.
    fn load_final_norm(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        Ok(DenseWeight {
            weight: DevicePtr::NULL,
        })
    }

    fn load_lm_head(&self, store: &WeightStore, config: &ModelConfig) -> Result<DenseWeight> {
        Ok(DenseWeight {
            weight: table(
                store,
                "lm_head.weight",
                WeightDtype::BF16,
                config.vocab_size,
                config.hidden_size,
            )?,
        })
    }

    /// The family's draft head is not the Qwen-shaped `MtpWeights`; it is
    /// built by [`Self::build_serial_draft_head`].
    fn load_mtp_weights(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<MtpWeights>> {
        Ok(None)
    }

    /// Index data of the sparse attention: per KV block the raw keys of
    /// the group of `ratio` tokens being filled and the index key of every
    /// group. A quantised (NVFP4) cache keeps the index keys in FP8.
    fn kv_aux_block_bytes(
        &self,
        config: &ModelConfig,
        kv_block_size: usize,
        kv_dtype: KvCacheDtype,
    ) -> usize {
        config.qwen4_exp.as_ref().map_or(0, |q| {
            q.index_block_bytes(kv_block_size, index_keys_fp8(kv_dtype))
        })
    }

    fn tensor_filter(&self) -> Option<TensorFilter> {
        Some(inventory::FILTER)
    }

    fn token_serial(&self) -> bool {
        true
    }

    /// v1 (2026-12-05): the vision tower (`model.visual.*`) is in the
    /// arena; snapshots written before lack it.
    fn arena_layout(&self) -> &'static str {
        "qwen4-exp-v1-vision"
    }

    /// The Qwen3-VL tower (vLLM builds `Qwen3_VisionTransformer` for this
    /// family); `None` for a checkpoint without one.
    fn load_vision_encoder(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<crate::layers::VisionEncoder>> {
        crate::weight_loader::qwen3_vl_tower::load_qwen3_vl_tower(store, config, gpu)
    }

    /// The MTP head is built from the checkpoint's `mtp.*` tensors
    /// ([`super::mtp`]).
    fn supports_draft_head(&self) -> bool {
        true
    }

    fn build_serial_draft_head(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        layers: &[Box<dyn TransformerLayer>],
        kv_layer: usize,
    ) -> Result<Option<std::sync::Arc<dyn crate::serial_draft::SerialDraftHead>>> {
        if !super::mtp::has_draft_head(store) {
            return Ok(None);
        }
        let head = super::mtp::build_draft_head(store, config, gpu, layers, kv_layer)?;
        tracing::info!(
            "qwen4_exp: MTP draft head built (KV layer {kv_layer}, {:.1} MiB input working memory)",
            head.scratch_bytes() as f64 / (1024.0 * 1024.0)
        );
        Ok(Some(std::sync::Arc::new(head)))
    }

    fn serial_prefill_rows(&self) -> usize {
        crate::layers::qwen4_exp::PREFILL_ROWS
    }

    fn final_norm_kernel(&self) -> (&'static str, &'static str) {
        ("gated_residual", "gr_passthrough")
    }
}
