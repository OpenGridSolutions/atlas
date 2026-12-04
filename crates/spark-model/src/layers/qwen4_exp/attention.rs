// SPDX-License-Identifier: AGPL-3.0-only

//! Gated sparse attention: a query attends to the tokens of the index blocks
//! it selects plus the incomplete block at the end. While no more blocks are
//! visible than a query may select, that is the whole context.
//!
//! A layer's K/V live in the paged cache as BF16 or as NVFP4 (per layer, so
//! some layers can stay at full precision). Attention always reads what the
//! cache holds: an NVFP4 layer attends to the quantised values, also for the
//! token it has just written.
//!
//! The pieces here take one query at a time; the decode step uses them
//! directly, the prefill path once the context has outgrown full attention.

use anyhow::{Result, bail};
use atlas_core::config::{ModelConfig, Qwen4ExpConfig};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::kv_cache::{KvCacheDtype, PagedKvCache};

use super::kernels::{Kernels, linear};
use super::qsa_buffers::QsaBuffers;
use super::scratch::{SEL_BLOCK, Scratch, sel_rows};
use super::weights::AttnWeights;
use crate::layer::AttnMetadataDev;
use crate::layers::ops;
use crate::weight_map::DenseWeight;

/// Geometry and cache planes of one attention layer.
#[derive(Clone, Copy)]
pub(super) struct AttnGeom {
    pub nq: u32,
    pub nkv: u32,
    pub hd: u32,
    pub eps: f32,
    pub rot: u32,
    pub theta: f32,
    /// Tokens per KV block, tokens per index block.
    pub bs: u32,
    pub ratio: u32,
    /// Index query heads, their width, blocks a query may select.
    pub heads: u32,
    pub dim: u32,
    pub topk: u32,
    pub max_blocks: u32,
    pub sel_blocks: u32,
    pub aux_block_bytes: u64,
    pub aux: DevicePtr,
    pub k_pool: DevicePtr,
    pub v_pool: DevicePtr,
    pub cache_stride: u64,
    /// Set for an NVFP4 layer.
    pub nvfp4: Option<Nvfp4Blocks>,
    /// 1: the index keys in the aux plane are FP8, 0: BF16.
    pub key_fp8: u32,
}

/// Byte layout of an NVFP4 KV block: `data_section` bytes of packed codes,
/// then the scales; `stride` bytes per block.
#[derive(Clone, Copy)]
pub(super) struct Nvfp4Blocks {
    pub stride: u64,
    pub data_section: u64,
}

impl AttnGeom {
    pub(super) fn new(
        config: &ModelConfig,
        q: &Qwen4ExpConfig,
        w: &AttnWeights,
        kv: &PagedKvCache,
    ) -> Result<Self> {
        let (bs, ratio) = (kv.block_size(), q.indexer_compress_ratio);
        let Some(aux) = kv.aux_pool_ptr(w.attn_idx) else {
            bail!("qwen4_exp attention needs the KV cache's index plane");
        };
        let key_fp8 = crate::weight_loader::qwen4_exp::index_keys_fp8(kv.dtype());
        if !bs.is_multiple_of(ratio) || kv.aux_block_bytes() != q.index_block_bytes(bs, key_fp8) {
            bail!("KV block size {bs} does not fit index blocks of {ratio} tokens");
        }
        let row = config.num_key_value_heads * config.head_dim;
        let nvfp4 = match kv.dtype_for_layer(w.attn_idx) {
            KvCacheDtype::Bf16 => None,
            KvCacheDtype::Nvfp4 => {
                if !row.is_multiple_of(16) {
                    bail!("NVFP4 KV needs a multiple of 16 values per token, got {row}");
                }
                Some(Nvfp4Blocks {
                    stride: kv.block_stride_bytes_for_layer(w.attn_idx) as u64,
                    data_section: (bs * row / 2) as u64,
                })
            }
            other => bail!(
                "qwen4_exp attention reads a BF16 or NVFP4 KV cache, layer {} has {other}",
                w.attn_idx
            ),
        };
        Ok(Self {
            nvfp4,
            key_fp8: u32::from(key_fp8),
            nq: config.num_attention_heads as u32,
            nkv: config.num_key_value_heads as u32,
            hd: config.head_dim as u32,
            eps: config.rms_norm_eps as f32,
            rot: config.rotary_dim() as u32,
            theta: config.rope_theta as f32,
            bs: bs as u32,
            ratio: ratio as u32,
            heads: q.indexer_n_heads as u32,
            dim: q.indexer_head_dim as u32,
            topk: q.indexer_top_blocks() as u32,
            max_blocks: (config.max_position_embeddings / ratio) as u32,
            sel_blocks: sel_rows(q).div_ceil(SEL_BLOCK) as u32,
            aux_block_bytes: kv.aux_block_bytes() as u64,
            aux,
            k_pool: kv.k_pool_ptr(w.attn_idx),
            v_pool: kv.v_pool_ptr(w.attn_idx),
            cache_stride: kv.cache_stride() as u64,
        })
    }

    /// Tokens from the start of a sequence for which every query still
    /// attends the whole context.
    pub(super) fn full_attention_tokens(&self) -> usize {
        ((self.topk + 1) * self.ratio - 1) as usize
    }
}

/// Writes the keys and values of `n` tokens (`[n, nkv * hd]` BF16 each)
/// into the layer's cache at `slot` (i64 per token), in the layer's format.
#[allow(clippy::too_many_arguments)]
pub(super) fn cache_write(
    gpu: &dyn GpuBackend,
    k: &Kernels,
    g: &AttnGeom,
    key: DevicePtr,
    value: DevicePtr,
    slot: DevicePtr,
    n: u32,
    stream: u64,
) -> Result<()> {
    let row = g.nkv * g.hd;
    match g.nvfp4 {
        None => ops::reshape_and_cache(
            gpu,
            k.reshape_and_cache,
            key,
            value,
            g.k_pool,
            g.v_pool,
            slot,
            n,
            g.nkv,
            g.hd,
            g.bs,
            row,
            row,
            g.cache_stride,
            stream,
        ),
        Some(b) => ops::reshape_and_cache_nvfp4(
            gpu,
            k.reshape_and_cache_nvfp4,
            key,
            value,
            g.k_pool,
            g.v_pool,
            slot,
            n,
            g.nkv,
            g.hd,
            g.bs,
            row,
            row,
            b.stride,
            b.data_section,
            stream,
        ),
    }
}

/// Stores the index keys of `n` consecutive tokens: the index key of every
/// index block these tokens complete, and the raw keys of the incomplete
/// block they end in. `index_qk` holds `[n, (heads + 1) * dim]`, `positions`
/// the tokens' positions.
#[allow(clippy::too_many_arguments)]
pub(super) fn index_write(
    gpu: &dyn GpuBackend,
    k: &Kernels,
    g: &AttnGeom,
    w: &AttnWeights,
    index_qk: DevicePtr,
    block_table: DevicePtr,
    positions: DevicePtr,
    n: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, k.qsa_index_raw)
        .grid([n, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(index_qk)
        .arg_ptr(g.aux)
        .arg_ptr(block_table)
        .arg_ptr(positions)
        .arg_u64(g.aux_block_bytes)
        .arg_u32(g.bs)
        .arg_u32(g.dim)
        .arg_u32(g.heads)
        .arg_u32(g.ratio)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.qsa_index_pool)
        .grid([n, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(index_qk)
        .arg_ptr(w.index_k_norm)
        .arg_ptr(g.aux)
        .arg_ptr(block_table)
        .arg_ptr(positions)
        .arg_u64(g.aux_block_bytes)
        .arg_u32(g.bs)
        .arg_u32(g.ratio)
        .arg_u32(g.dim)
        .arg_u32(g.rot)
        .arg_f32(g.theta)
        .arg_f32(g.eps)
        .arg_u32(g.heads)
        .arg_u32(g.key_fp8)
        .launch(stream)
}

/// `n` queries (at most `bufs.queries`): each scores the visible index
/// blocks, selects, gathers the selected tokens' K/V and attends over them.
/// Query t is `query + t * q_dim` (normed, rotated), its index queries
/// `index_qk + t * index_width`, its position `positions[t]` (u32 on the
/// device); its result goes to `out + t * q_dim`. Every query computes what
/// it computes alone. K/V and index keys up to each token must already be
/// in the cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_attend(
    gpu: &dyn GpuBackend,
    k: &Kernels,
    bufs: &QsaBuffers,
    config: &ModelConfig,
    q: &Qwen4ExpConfig,
    g: &AttnGeom,
    w: &AttnWeights,
    (query, index_qk, positions, out): (DevicePtr, DevicePtr, DevicePtr, DevicePtr),
    block_table: DevicePtr,
    n: u32,
    stream: u64,
) -> Result<()> {
    if n == 0 || n > bufs.queries {
        anyhow::bail!(
            "select_attend of {n} queries, buffers hold {}",
            bufs.queries
        );
    }
    let (scores_stride, selected_stride, out_stride) = super::qsa_buffers::strides(config, q);
    let index_width = (g.heads + 1) * g.dim;
    KernelLaunch::new(gpu, k.qsa_score)
        .grid([g.max_blocks.div_ceil(256), n, 1])
        .block([256, 1, 1])
        .arg_ptr(index_qk)
        .arg_ptr(w.index_q_norm)
        .arg_ptr(g.aux)
        .arg_ptr(block_table)
        .arg_ptr(positions)
        .arg_ptr(bufs.scores)
        .arg_u64(g.aux_block_bytes)
        .arg_u32(g.bs)
        .arg_u32(g.ratio)
        .arg_u32(g.dim)
        .arg_u32(g.heads)
        .arg_u32(g.rot)
        .arg_f32(g.theta)
        .arg_f32(g.eps)
        .arg_u32(g.key_fp8)
        .arg_u32(index_width)
        .arg_u32(scores_stride)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.qsa_select)
        .grid([1, n, 1])
        .block([1024, 1, 1])
        .arg_ptr(bufs.scores)
        .arg_ptr(positions)
        .arg_ptr(bufs.selected)
        .arg_ptr(bufs.count)
        .arg_u32(g.ratio)
        .arg_u32(g.topk)
        .arg_u32(scores_stride)
        .arg_u32(selected_stride)
        .launch(stream)?;
    // The scratch cache is BF16 either way; NVFP4 rows are dequantised.
    let gather = KernelLaunch::new(
        gpu,
        if g.nvfp4.is_some() {
            k.qsa_gather_nvfp4
        } else {
            k.qsa_gather
        },
    )
    .grid([g.topk + 1, n, 1])
    .block([256, 1, 1])
    .arg_ptr(bufs.selected)
    .arg_ptr(bufs.count)
    .arg_ptr(positions)
    .arg_ptr(block_table)
    .arg_ptr(g.k_pool)
    .arg_ptr(g.v_pool)
    .arg_ptr(bufs.k)
    .arg_ptr(bufs.v)
    .arg_ptr(bufs.tokens)
    .arg_u32(g.bs)
    .arg_u32(g.ratio)
    .arg_u32(g.nkv * g.hd)
    .arg_u32(g.topk);
    match g.nvfp4 {
        Some(b) => gather.arg_u64(b.stride).arg_u64(b.data_section),
        None => gather,
    }
    .arg_u32(selected_stride)
    .arg_u64(out_stride)
    .launch(stream)?;
    ops::paged_decode_attn_bf16(
        gpu,
        k.paged_decode,
        query,
        bufs.k,
        bufs.v,
        out,
        bufs.block_table,
        bufs.tokens,
        g.sel_blocks,
        n,
        g.nq,
        g.nkv,
        g.hd,
        SEL_BLOCK as u32,
        1.0 / (g.hd as f32).sqrt(),
        g.nq * g.hd,
        0,
        stream,
    )
}

/// Attention sublayer for one token: reads `scratch.x`, writes `scratch.y`.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    gpu: &dyn GpuBackend,
    k: &Kernels,
    s: &Scratch,
    config: &ModelConfig,
    q: &Qwen4ExpConfig,
    w: &AttnWeights,
    kv: &PagedKvCache,
    meta: &AttnMetadataDev,
    stream: u64,
) -> Result<()> {
    let g = AttnGeom::new(config, q, w, kv)?;
    let q_dim = (g.nq * g.hd) as usize;
    let gate = s.qg.offset(q_dim * 2);

    linear(gpu, k, s.x, &w.q, s.qg, stream)?;
    // per head [query | gate] -> [all queries | all gates]
    ops::deinterleave_qg(
        gpu,
        k.deinterleave_qg,
        s.qg,
        1,
        g.nq,
        g.hd,
        2 * g.nq * g.hd,
        stream,
    )?;
    linear(gpu, k, s.x, &w.k, s.k, stream)?;
    linear(gpu, k, s.x, &w.v, s.v, stream)?;
    let (qn, kn) = (
        DenseWeight { weight: w.q_norm },
        DenseWeight { weight: w.k_norm },
    );
    ops::rms_norm(gpu, k.rms_norm, s.qg, &qn, s.qg, g.nq, g.hd, g.eps, stream)?;
    ops::rms_norm(gpu, k.rms_norm, s.k, &kn, s.k, g.nkv, g.hd, g.eps, stream)?;
    ops::rope(
        gpu,
        k.rope,
        s.qg,
        s.k,
        meta.positions,
        1,
        g.nq,
        g.nkv,
        g.hd,
        g.rot,
        g.theta,
        stream,
    )?;
    cache_write(gpu, k, &g, s.k, s.v, meta.slot, 1, stream)?;

    linear(gpu, k, s.x, &w.index_qk, s.index_qk, stream)?;
    index_write(
        gpu,
        k,
        &g,
        w,
        s.index_qk,
        meta.block_table,
        meta.positions,
        1,
        stream,
    )?;
    select_attend(
        gpu,
        k,
        &QsaBuffers::single(s),
        config,
        q,
        &g,
        w,
        (s.qg, s.index_qk, meta.positions, s.attn_out),
        meta.block_table,
        1,
        stream,
    )?;
    ops::sigmoid_gate_mul(
        gpu,
        k.sigmoid_gate_mul,
        s.attn_out,
        gate,
        s.attn_gated,
        g.nq * g.hd,
        stream,
    )?;
    linear(gpu, k, s.attn_gated, &w.o, s.y, stream)
}
