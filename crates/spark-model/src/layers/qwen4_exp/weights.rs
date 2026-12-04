// SPDX-License-Identifier: AGPL-3.0-only

//! Weight views of one `qwen4_exp` decoder layer. Every pointer refers to a
//! checkpoint tensor in the format it was stored in; only the small norm
//! weights are converted to FP32 where a checkpoint stores them as BF16.
//!
//! The family's checkpoints differ in their formats (Qwen3.8-Flash-Next:
//! MXFP8 linears, compressed expert scales, NVFP4 table; Qwen4: BF16
//! linears, plain expert scales, FP8 table). The variants below are chosen
//! by the loader from the dtypes of the tensors.

use spark_runtime::gpu::DevicePtr;

/// Linear `[n, k]` in one of the family's two formats.
#[derive(Debug, Clone, Copy)]
pub struct Linear {
    /// E4M3 (MXFP8) or BF16 `[n, k]`.
    pub weight: DevicePtr,
    /// MXFP8: one exponent byte per 32 columns, `[n, k / 32]`. `None` for a
    /// BF16 weight.
    pub scale: Option<DevicePtr>,
    pub n: u32,
    pub k: u32,
}

/// Stream mixer of one site (before attention/GDN, before the MoE, final).
#[derive(Debug, Clone, Copy)]
pub struct Mixer {
    /// FP32 `[hc * H]` (converted at load when the checkpoint has BF16).
    pub norm_w: DevicePtr,
    /// BF16 `[rank, hc * H]`.
    pub down: DevicePtr,
    /// BF16 `[hc * H, rank]`.
    pub up: DevicePtr,
    /// BF16 `[hc, hc * H]`; absent in the final mixer.
    pub inject: Option<DevicePtr>,
}

/// Gated-delta-net sublayer.
#[derive(Debug, Clone, Copy)]
pub struct GdnWeights {
    pub qkv: Linear,
    pub z: Linear,
    pub a: Linear,
    pub b: Linear,
    pub out: Linear,
    /// BF16 `[conv_dim, d_conv]`.
    pub conv: DevicePtr,
    /// BF16 `[num_v_heads]`.
    pub a_log: DevicePtr,
    /// BF16 `[num_v_heads]`.
    pub dt_bias: DevicePtr,
    /// BF16 `[value_head_dim]`.
    pub norm: DevicePtr,
}

/// Attention sublayer.
#[derive(Debug, Clone, Copy)]
pub struct AttnWeights {
    /// `[2 * nq * hd, H]`, per head `[query | gate]`.
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    /// BF16 `[head_dim]`, weight (1 + w).
    pub q_norm: DevicePtr,
    /// BF16 `[head_dim]`, weight (1 + w).
    pub k_norm: DevicePtr,
    /// Indexer projection `[(index heads + 1) * index dim, H]`: the index
    /// queries, then the token's raw index key.
    pub index_qk: Linear,
    /// BF16 `[index dim]`, weight (1 + w).
    pub index_q_norm: DevicePtr,
    /// BF16 `[index dim]`, weight (1 + w).
    pub index_k_norm: DevicePtr,
    /// Index among the attention layers (selects the KV pool).
    pub attn_idx: usize,
}

/// Device tables of one routed-expert projection (gate, up or down).
#[derive(Debug, Clone, Copy)]
pub struct ExpertProj {
    /// u64 `[E]`: packed NVFP4 weights.
    pub packed_ptrs: DevicePtr,
    /// f32 `[E]`: `weight_scale_2`.
    pub scale2: DevicePtr,
    pub scales: ExpertScales,
}

/// csf-compressed block scales of one projection.
#[derive(Debug, Clone, Copy)]
pub struct CsfScales {
    /// u64 `[E]`: csf `fixed` streams.
    pub fixed_ptrs: DevicePtr,
    /// u64 `[E]`: csf exception records.
    pub exc_ptrs: DevicePtr,
    /// u32 `[E]`: number of exception records.
    pub exc_counts: DevicePtr,
    /// Largest entry of `exc_counts`.
    pub max_exc: u32,
}

/// Block scales (E4M3, one per 16 weights) of the routed experts of one
/// projection.
#[derive(Debug, Clone, Copy)]
pub enum ExpertScales {
    /// Compressed in the checkpoint; the routed experts' scales are expanded
    /// into the working memory before every use.
    Csf(CsfScales),
    /// u64 `[E]`: the experts' `[rows, cols / 16]` scale tensors.
    Plain(DevicePtr),
}

/// MoE block.
#[derive(Debug, Clone, Copy)]
pub struct MoeWeights {
    /// BF16 `[E, H]`.
    pub router: DevicePtr,
    /// BF16 `[1, H]`.
    pub shared_gate: DevicePtr,
    pub sh_gate: Linear,
    pub sh_up: Linear,
    pub sh_down: Linear,
    pub gate: ExpertProj,
    pub up: ExpertProj,
    pub down: ExpertProj,
}

/// What a layer runs between its two mixers' first halves.
#[derive(Debug, Clone, Copy)]
pub enum Sublayer {
    Gdn(GdnWeights),
    Attn(AttnWeights),
}

/// N-gram layer weights (the table rows stay on disk).
#[derive(Debug, Clone, Copy)]
pub struct PleWeights {
    /// BF16 `[hc * H, E]`.
    pub key_proj: DevicePtr,
    /// BF16 `[H, E]`.
    pub value_proj: DevicePtr,
    /// BF16 `[hc * H, taps]`.
    pub conv: DevicePtr,
    /// FP32 `[hc * H]` each.
    pub w_key: DevicePtr,
    pub w_query: DevicePtr,
    pub w_conv: DevicePtr,
    pub table: TableFormat,
}

/// Row format of the n-gram table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TableFormat {
    /// Row = `head_dim / 2` bytes of FP4 codes plus `head_dim / 16` E4M3
    /// block scales (a second plane); `scale2` is the table's global scale.
    Nvfp4 { scale2: f32 },
    /// Row = `head_dim` E4M3 values; `scale` is the table's scale.
    Fp8 { scale: f32 },
}

impl TableFormat {
    /// Bytes of one row in each plane of a table shard.
    pub fn plane_row_bytes(&self, head_dim: usize) -> Vec<usize> {
        match self {
            Self::Nvfp4 { .. } => vec![head_dim / 2, head_dim / 16],
            Self::Fp8 { .. } => vec![head_dim],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TableFormat;

    #[test]
    fn table_rows_have_the_plane_sizes_of_their_format() {
        // Qwen3.8-Flash-Next: 160 values per row as 80 bytes of FP4 codes
        // plus 10 block scales.
        assert_eq!(
            TableFormat::Nvfp4 { scale2: 1.0 }.plane_row_bytes(160),
            vec![80, 10]
        );
        // Qwen4: 128 FP8 values per row, no second plane.
        assert_eq!(
            TableFormat::Fp8 { scale: 1.0 }.plane_row_bytes(128),
            vec![128]
        );
    }
}
