// SPDX-License-Identifier: AGPL-3.0-only

//! Working memory of the sparse attention's block selection
//! ([`super::attention::select_attend`]) for a group of queries: the decode
//! step's single query, or up to [`QSA_GROUP`] queries of a prefill chunk at
//! once. Every query gets its own slice of each buffer; the kernels address
//! them by the query's index (`blockIdx.y`) and the strides below.

use anyhow::{Context, Result};
use atlas_core::config::{ModelConfig, Qwen4ExpConfig};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::scratch::{SEL_BLOCK, Scratch, sel_rows};

/// Queries of a prefill chunk that select and attend in one set of launches.
pub(super) const QSA_GROUP: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct QsaBuffers {
    /// Queries the buffers hold.
    pub queries: u32,
    /// FP32 `[queries, max_blocks]`.
    pub scores: DevicePtr,
    /// i32 `[queries, topk]`, i32 `[queries]`.
    pub selected: DevicePtr,
    pub count: DevicePtr,
    /// i32 `[queries]`: rows gathered per query.
    pub tokens: DevicePtr,
    /// BF16 `[queries, sel_blocks * SEL_BLOCK, kv_dim]` each.
    pub k: DevicePtr,
    pub v: DevicePtr,
    /// i32 `[queries, sel_blocks]`: query q's pages are
    /// `q * sel_blocks .. (q + 1) * sel_blocks`.
    pub block_table: DevicePtr,
}

/// Elements of the per-query strides: (scores, selected, gathered rows).
pub(super) fn strides(config: &ModelConfig, q: &Qwen4ExpConfig) -> (u32, u32, u64) {
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let sel_blocks = sel_rows(q).div_ceil(SEL_BLOCK);
    (
        (config.max_position_embeddings / q.indexer_compress_ratio) as u32,
        q.indexer_top_blocks() as u32,
        (sel_blocks * SEL_BLOCK * kv_dim) as u64,
    )
}

impl QsaBuffers {
    /// The decode step's buffers (one query) in its working memory.
    pub(super) fn single(s: &Scratch) -> Self {
        Self {
            queries: 1,
            scores: s.index_scores,
            selected: s.index_selected,
            count: s.index_count,
            tokens: s.sel_tokens,
            k: s.sel_k,
            v: s.sel_v,
            block_table: s.sel_block_table,
        }
    }

    /// Buffers for `queries` queries; returns them and their bytes.
    pub(super) fn group(
        gpu: &dyn GpuBackend,
        config: &ModelConfig,
        q: &Qwen4ExpConfig,
        queries: usize,
    ) -> Result<(Self, usize)> {
        let (scores, topk, rows) = strides(config, q);
        let sel_blocks = sel_rows(q).div_ceil(SEL_BLOCK);
        let sizes = [
            queries * scores as usize * 4,
            queries * topk as usize * 4,
            queries * 4,
            queries * 4,
            queries * rows as usize * 2,
            queries * rows as usize * 2,
            queries * sel_blocks * 4,
        ];
        let bytes: usize = sizes.iter().map(|b| b.div_ceil(256) * 256).sum();
        let base = gpu
            .alloc(bytes)
            .with_context(|| format!("sparse-attention group memory ({bytes} bytes)"))?;
        let mut at = 0usize;
        let mut next = |len: usize| {
            let p = base.offset(at);
            at += len.div_ceil(256) * 256;
            p
        };
        let b = Self {
            queries: queries as u32,
            scores: next(sizes[0]),
            selected: next(sizes[1]),
            count: next(sizes[2]),
            tokens: next(sizes[3]),
            k: next(sizes[4]),
            v: next(sizes[5]),
            block_table: next(sizes[6]),
        };
        let table: Vec<u8> = (0..(queries * sel_blocks) as i32)
            .flat_map(i32::to_le_bytes)
            .collect();
        gpu.copy_h2d(&table, b.block_table)?;
        Ok((b, bytes))
    }
}
