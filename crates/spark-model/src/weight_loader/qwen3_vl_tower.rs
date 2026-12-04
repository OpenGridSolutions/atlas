// SPDX-License-Identifier: AGPL-3.0-only

//! The Qwen3-VL vision tower (`model.visual.*`): 27 pre-norm ViT blocks,
//! optional deepstack mergers, the final 2x2 merger. Shared by the
//! Qwen3.5/3.6 and Qwen4 loaders; FP8 per-channel blocks are dequantised to
//! BF16 at load.

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::{WeightDtype, WeightStore};

use crate::weight_map::DenseWeight;

fn vision_dense_auto(
    store: &WeightStore,
    prefix: &str,
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    let name = format!("{prefix}.weight");
    let w = store.get(&name)?;
    match w.dtype {
        WeightDtype::BF16 | WeightDtype::FP8E4M3 => {
            crate::weight_map::dense_auto_fp8_or_bf16(store, prefix, gpu)
        }
        WeightDtype::FP32 => crate::weight_map::dense_f32_safe(store, &name, gpu),
        other => anyhow::bail!("vision_dense_auto: unsupported dtype {other:?} for {name}"),
    }
}

fn vision_tensor_dense_auto(
    store: &WeightStore,
    name: &str,
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    let w = store.get(name)?;
    match w.dtype {
        WeightDtype::BF16 => Ok(DenseWeight { weight: w.ptr }),
        WeightDtype::FP32 => crate::weight_map::dense_f32_safe(store, name, gpu),
        other => anyhow::bail!("vision_tensor_dense_auto: unsupported dtype {other:?} for {name}"),
    }
}

/// The tower of a checkpoint with `config.vision`; `None` without one or
/// when its tensors are absent (served text-only).
pub(in crate::weight_loader) fn load_qwen3_vl_tower(
    store: &WeightStore,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Option<crate::layers::VisionEncoder>> {
    let vcfg = match &config.vision {
        Some(v) => v.clone(),
        None => return Ok(None),
    };
    // AEON-7's v2 NVFP4 re-quant (and other multimodal-preserved
    // checkpoints quantized via AutoModelForImageTextToText) keeps
    // the canonical nested layout `model.language_model.visual.*`
    // instead of the flat `model.visual.*` form. Probe the canonical
    // tensor under both prefixes; first hit wins.
    let vp = if store.contains("model.visual.patch_embed.proj.weight") {
        "model.visual"
    } else if store.contains("model.language_model.visual.patch_embed.proj.weight") {
        "model.language_model.visual"
    } else {
        tracing::warn!(
            "Vision encoder tensors absent under both `model.visual.*` and \
             `model.language_model.visual.*`; skipping vision tower (text-only mode)"
        );
        return Ok(None);
    };

    let patch_embed_w =
        vision_tensor_dense_auto(store, &format!("{vp}.patch_embed.proj.weight"), gpu)?;
    let patch_embed_b =
        vision_tensor_dense_auto(store, &format!("{vp}.patch_embed.proj.bias"), gpu)?;
    let pos_embed = vision_tensor_dense_auto(store, &format!("{vp}.pos_embed.weight"), gpu)?;
    let pos_embed_shape = store.get(&format!("{vp}.pos_embed.weight"))?.shape.clone();
    let num_position_embeddings = pos_embed_shape
        .first()
        .copied()
        .context("pos_embed shape missing rows")?;

    let mut blocks = Vec::with_capacity(vcfg.depth);
    for i in 0..vcfg.depth {
        let bp = format!("{vp}.blocks.{i}");
        blocks.push(crate::layers::ViTBlock {
            norm1_w: vision_tensor_dense_auto(store, &format!("{bp}.norm1.weight"), gpu)?.weight,
            norm1_b: vision_tensor_dense_auto(store, &format!("{bp}.norm1.bias"), gpu)?.weight,
            qkv_w: vision_dense_auto(store, &format!("{bp}.attn.qkv"), gpu)?.weight,
            qkv_b: vision_tensor_dense_auto(store, &format!("{bp}.attn.qkv.bias"), gpu)?.weight,
            proj_w: vision_dense_auto(store, &format!("{bp}.attn.proj"), gpu)?.weight,
            proj_b: vision_tensor_dense_auto(store, &format!("{bp}.attn.proj.bias"), gpu)?.weight,
            norm2_w: vision_tensor_dense_auto(store, &format!("{bp}.norm2.weight"), gpu)?.weight,
            norm2_b: vision_tensor_dense_auto(store, &format!("{bp}.norm2.bias"), gpu)?.weight,
            fc1_w: vision_dense_auto(store, &format!("{bp}.mlp.linear_fc1"), gpu)?.weight,
            fc1_b: vision_tensor_dense_auto(store, &format!("{bp}.mlp.linear_fc1.bias"), gpu)?
                .weight,
            fc2_w: vision_dense_auto(store, &format!("{bp}.mlp.linear_fc2"), gpu)?.weight,
            fc2_b: vision_tensor_dense_auto(store, &format!("{bp}.mlp.linear_fc2.bias"), gpu)?
                .weight,
        });
    }

    let mut deepstack = Vec::with_capacity(vcfg.deepstack_visual_indexes.len());
    for i in 0..vcfg.deepstack_visual_indexes.len() {
        let mp = format!("{vp}.deepstack_merger_list.{i}");
        deepstack.push(crate::layers::MergerLayer {
            norm_w: vision_tensor_dense_auto(store, &format!("{mp}.norm.weight"), gpu)?.weight,
            norm_b: vision_tensor_dense_auto(store, &format!("{mp}.norm.bias"), gpu)?.weight,
            fc1_w: vision_dense_auto(store, &format!("{mp}.linear_fc1"), gpu)?.weight,
            fc1_b: vision_tensor_dense_auto(store, &format!("{mp}.linear_fc1.bias"), gpu)?.weight,
            fc2_w: vision_dense_auto(store, &format!("{mp}.linear_fc2"), gpu)?.weight,
            fc2_b: vision_tensor_dense_auto(store, &format!("{mp}.linear_fc2.bias"), gpu)?.weight,
        });
    }

    let mp = format!("{vp}.merger");
    let merger = crate::layers::MergerLayer {
        norm_w: vision_tensor_dense_auto(store, &format!("{mp}.norm.weight"), gpu)?.weight,
        norm_b: vision_tensor_dense_auto(store, &format!("{mp}.norm.bias"), gpu)?.weight,
        fc1_w: vision_dense_auto(store, &format!("{mp}.linear_fc1"), gpu)?.weight,
        fc1_b: vision_tensor_dense_auto(store, &format!("{mp}.linear_fc1.bias"), gpu)?.weight,
        fc2_w: vision_dense_auto(store, &format!("{mp}.linear_fc2"), gpu)?.weight,
        fc2_b: vision_tensor_dense_auto(store, &format!("{mp}.linear_fc2.bias"), gpu)?.weight,
    };

    let deepstack_indexes = vcfg.deepstack_visual_indexes.clone();
    let ve = crate::layers::VisionEncoder::new(
        patch_embed_w.weight,
        patch_embed_b.weight,
        pos_embed.weight,
        num_position_embeddings,
        blocks,
        deepstack,
        deepstack_indexes,
        merger,
        vcfg.hidden_size,
        vcfg.num_heads,
        vcfg.spatial_merge_size,
        vcfg.out_hidden_size,
        vcfg.intermediate_size,
        gpu,
    )?;
    tracing::info!(
        "Qwen3-VL vision tower loaded: depth={}, hidden={}, heads={}",
        vcfg.depth,
        vcfg.hidden_size,
        vcfg.num_heads,
    );
    Ok(Some(ve))
}
