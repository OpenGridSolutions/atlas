// SPDX-License-Identifier: AGPL-3.0-only

mod load_layers;

use anyhow::Result;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::WeightStore;

use super::ModelWeightLoader;
use crate::layer::TransformerLayer;
use crate::weight_map::{
    DenseWeight, MtpWeights, dense, dense_auto, detect_nvfp4_variant, load_mtp,
};

pub struct Qwen35WeightLoader;

impl ModelWeightLoader for Qwen35WeightLoader {
    fn supports_tp(&self) -> bool {
        // FullAttention layers are TP-sharded across all 3 quant paths
        // (FP8 native, NVFP4-from-disk, BF16 → NVFP4). LinearAttention
        // (GDN SSM) layers run full-replica per rank — functionally
        // correct (same hidden in → same SSM out across ranks) but
        // wastes SSM weight memory. Acceptable trade-off: SSM weights
        // are a small fraction of total model size for Qwen3.5-A3B
        // (most parameters are in routed MoE experts which are
        // EP-sharded). Future work: GDN HeadParallel sharding would
        // recover the per-rank SSM memory.
        true
    }

    fn load_layers(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        layer_kv_dtypes: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>> {
        load_layers::load_layers(self, store, config, gpu, layer_kv_dtypes)
    }

    fn load_embedding(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        let prefix = &config.weight_prefix;
        dense_auto(store, &format!("{prefix}.embed_tokens.weight"), gpu)
    }

    fn load_final_norm(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        let prefix = &config.weight_prefix;
        dense_auto(store, &format!("{prefix}.norm.weight"), gpu)
    }

    fn load_lm_head(&self, store: &WeightStore, config: &ModelConfig) -> Result<DenseWeight> {
        // lm_head location varies by quantizer:
        //   Sehyo: "lm_head.weight"
        //   Kbenkhaled: "language_model.lm_head.weight"
        for pattern in &[
            "lm_head.weight",
            "language_model.lm_head.weight",
            "model.lm_head.weight",
        ] {
            if store.contains(pattern) {
                return dense(store, pattern);
            }
        }
        let prefix = &config.weight_prefix;
        dense(store, &format!("{prefix}.embed_tokens.weight"))
    }

    fn load_mtp_weights(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<MtpWeights>> {
        if !store.contains("mtp.fc.weight") {
            tracing::info!("No MTP weights found — speculative decoding disabled");
            return Ok(None);
        }
        let variant = detect_nvfp4_variant(store, config);
        tracing::info!(
            "Loading MTP weights ({} experts, variant={:?})...",
            config.num_experts,
            variant
        );
        let mtp = load_mtp(store, config.num_experts, gpu, variant)?;
        tracing::info!(
            "MTP weights loaded: fc=[2048,4096], {} experts, attn layer",
            mtp.experts.len(),
        );
        Ok(Some(mtp))
    }

    /// Load the Qwen3.6 ViT tower. Returns `None` when `config.vision` is
    /// `None` (Qwen3.5 text-only). Otherwise matches the Qwen3-VL shape
    /// exactly (27 blocks, `model.visual.*` prefix, optional deepstack
    /// merger list + final merger) but auto-dequants FP8 per-channel
    /// weights to BF16 for blocks 4+. Blocks 0-3 are exempted in the
    /// checkpoint's `modules_to_not_convert` list and stay BF16 on disk.
    fn load_vision_encoder(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<crate::layers::VisionEncoder>> {
        super::qwen3_vl_tower::load_qwen3_vl_tower(store, config, gpu)
    }
}
