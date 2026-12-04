// SPDX-License-Identifier: AGPL-3.0-only

//! MoE for a chunk of tokens: reads `scratch.x` (BF16 `[T, H]`), writes
//! `scratch.y`.

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::Pass;
use crate::layers::ops;
use crate::layers::qwen4_exp::scratch::expert_scale_dims;
use crate::layers::qwen4_exp::sublayers::{Routed, routed_scales};
use crate::layers::qwen4_exp::weights::MoeWeights;
use crate::weight_map::DenseWeight;

/// MoE: tokens are grouped by expert, so each routed expert's weights are
/// read once for all tokens that chose it.
pub(in crate::layers::qwen4_exp) fn moe(
    p: &Pass<'_>,
    config: &ModelConfig,
    w: &MoeWeights,
) -> Result<()> {
    let (gpu, s, s1, stream, n) = (p.gpu, p.s, p.s1, p.stream, p.n);
    let h = config.hidden_size as u32;
    let (e, top_k) = (config.num_experts as u32, config.num_experts_per_tok as u32);
    let inter = config.moe_intermediate_size as u32;
    let [gate_up_dims, down_dims] = expert_scale_dims(config);
    let routed_rows = n * top_k;
    let mark = |stage| super::timing::mark(gpu, stream, stage);
    if n <= super::FEW_ROWS {
        return moe_few_rows(p, config, w);
    }

    // Router logits in FP32 (same tiles and launch as the BF16 GEMM).
    ops::dense_gemm_bf16_pipelined(
        gpu,
        p.pk.router_gemm,
        s.x,
        &DenseWeight { weight: w.router },
        s.router,
        n,
        e,
        h,
        stream,
    )
    .context("MoE router")?;
    mark("moe_router")?;
    ops::moe_topk_softmax_batched(
        gpu,
        p.pk.moe_topk,
        s.router,
        s.expert_ids,
        s.expert_weights,
        e,
        top_k,
        config.norm_topk_prob,
        n,
        stream,
    )?;
    ops::moe_sort_by_expert(
        gpu,
        p.pk.moe_sort,
        s.expert_ids,
        s.sorted_tokens,
        s.sorted_experts,
        s.expert_offsets,
        s.token_to_perm,
        routed_rows,
        e,
        top_k,
        stream,
    )?;
    mark("moe_topk_sort")?;
    let routed = Routed::Offsets(s.expert_offsets, e);
    let mut scale_ptrs = [DevicePtr::NULL; 3];
    for (ptrs, (proj, slots, slot_ptrs, dims)) in scale_ptrs.iter_mut().zip([
        (&w.gate, s1.gate_scales, s1.gate_scale_ptrs, gate_up_dims),
        (&w.up, s1.up_scales, s1.up_scale_ptrs, gate_up_dims),
        (&w.down, s1.down_scales, s1.down_scale_ptrs, down_dims),
    ]) {
        *ptrs = routed_scales(gpu, p.k, proj, routed, slots, slot_ptrs, dims, stream)?;
    }
    let [gate_scales, up_scales, down_scales] = scale_ptrs;
    mark("moe_scales")?;
    // An expert serves at most every token of the chunk once.
    let m_tiles = n.div_ceil(64);
    for (proj, slot_ptrs, out) in [
        (&w.gate, gate_scales, s.expert_gate),
        (&w.up, up_scales, s.expert_up),
    ] {
        ops::moe_w4a16_grouped_gemm_ptrtable(
            gpu,
            p.pk.moe_grouped,
            s.x,
            proj.packed_ptrs,
            slot_ptrs,
            proj.scale2,
            out,
            s.expert_offsets,
            s.sorted_tokens,
            e,
            inter,
            h,
            m_tiles,
            stream,
        )?;
    }
    let swiglu = |gate: DevicePtr, up: DevicePtr, len: u32| {
        KernelLaunch::new(gpu, p.k.swiglu_mul)
            .grid([len.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(gate)
            .arg_ptr(up)
            .arg_ptr(up)
            .arg_u32(len)
            .launch(stream)
    };
    mark("moe_gate_up")?;
    swiglu(s.expert_gate, s.expert_up, routed_rows * inter)?;
    ops::moe_w4a16_grouped_gemm_ptrtable(
        gpu,
        p.pk.moe_grouped,
        s.expert_up,
        w.down.packed_ptrs,
        down_scales,
        w.down.scale2,
        s.expert_down,
        s.expert_offsets,
        DevicePtr::NULL,
        e,
        h,
        inter,
        m_tiles,
        stream,
    )?;
    mark("moe_down")?;
    ops::moe_unpermute_reduce_indexed(
        gpu,
        p.pk.moe_unpermute,
        s.expert_down,
        s.y,
        s.token_to_perm,
        s.expert_weights,
        h,
        n,
        top_k,
        stream,
    )?;
    mark("moe_unpermute")?;
    shared_expert(p, config, w)
}

/// Shared expert, `down(silu(gate(x)) * up(x))`, blended into `y` with its
/// gate.
fn shared_expert(p: &Pass<'_>, config: &ModelConfig, w: &MoeWeights) -> Result<()> {
    let (gpu, s, stream, n) = (p.gpu, p.s, p.stream, p.n);
    let h = config.hidden_size as u32;
    shared_expert_ffn(p, config, w)?;
    ops::moe_batched_blend(
        gpu,
        p.pk.moe_blend,
        s.y,
        s.sh_down,
        s.x,
        w.shared_gate,
        h,
        n,
        stream,
    )?;
    super::timing::mark(gpu, stream, "moe_shared")
}

/// `sh_down = down(silu(gate(x)) * up(x))` for every row.
fn shared_expert_ffn(p: &Pass<'_>, config: &ModelConfig, w: &MoeWeights) -> Result<()> {
    let (gpu, s, stream, n) = (p.gpu, p.s, p.stream, p.n);
    let sh_inter = config.shared_expert_intermediate_size as u32;
    p.linear(s.x, &w.sh_gate, s.sh_gate)?;
    p.linear(s.x, &w.sh_up, s.sh_up)?;
    KernelLaunch::new(gpu, p.k.swiglu_mul)
        .grid([(n * sh_inter).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(s.sh_gate)
        .arg_ptr(s.sh_up)
        .arg_ptr(s.sh_up)
        .arg_u32(n * sh_inter)
        .launch(stream)?;
    p.linear(s.sh_up, &w.sh_down, s.sh_down)
}

/// MoE of a chunk of at most [`super::FEW_ROWS`] tokens: every (token,
/// routed expert) pair is one slot of decode-style expert GEMVs, so each
/// routed expert's weights are read once per pair and nothing is sorted.
fn moe_few_rows(p: &Pass<'_>, config: &ModelConfig, w: &MoeWeights) -> Result<()> {
    let (gpu, s, s1, stream, n) = (p.gpu, p.s, p.s1, p.stream, p.n);
    let h = config.hidden_size as u32;
    let (e, top_k) = (config.num_experts as u32, config.num_experts_per_tok as u32);
    let inter = config.moe_intermediate_size as u32;
    let [gate_up_dims, down_dims] = expert_scale_dims(config);
    let slots = n * top_k;
    let mark = |stage| super::timing::mark(gpu, stream, stage);

    p.rows_gemv(p.pk.rows_gemv_f32, s.x, w.router, s.router, e, h)?;
    mark("moe_router")?;
    // Top-k per row with the decode kernel: slot t * top_k + j holds row
    // t's j-th expert, in decode order.
    for t in 0..n as usize {
        let at = t * top_k as usize * 4;
        ops::moe_topk_softmax(
            gpu,
            p.k.moe_topk,
            s.router.offset(t * e as usize * 4),
            s.expert_ids.offset(at),
            s.expert_weights.offset(at),
            e,
            top_k,
            config.norm_topk_prob,
            stream,
        )?;
    }
    mark("moe_topk_sort")?;
    let routed = Routed::Ids(s.expert_ids, slots);
    let mut scale_ptrs = [DevicePtr::NULL; 3];
    for (ptrs, (proj, slot_buf, slot_ptrs, dims)) in scale_ptrs.iter_mut().zip([
        (&w.gate, s1.gate_scales, s1.gate_scale_ptrs, gate_up_dims),
        (&w.up, s1.up_scales, s1.up_scale_ptrs, gate_up_dims),
        (&w.down, s1.down_scales, s1.down_scale_ptrs, down_dims),
    ]) {
        *ptrs = routed_scales(gpu, p.k, proj, routed, slot_buf, slot_ptrs, dims, stream)?;
    }
    let [gate_scales, up_scales, down_scales] = scale_ptrs;
    mark("moe_scales")?;
    KernelLaunch::new(gpu, p.pk.moe_gate_up_rows)
        .grid([inter.div_ceil(4), slots, 2])
        .block([128, 1, 1])
        .arg_ptr(s.x)
        .arg_ptr(w.gate.packed_ptrs)
        .arg_ptr(gate_scales)
        .arg_ptr(w.gate.scale2)
        .arg_ptr(s.expert_gate)
        .arg_ptr(w.up.packed_ptrs)
        .arg_ptr(up_scales)
        .arg_ptr(w.up.scale2)
        .arg_ptr(s.expert_up)
        .arg_ptr(s.expert_ids)
        .arg_u32(inter)
        .arg_u32(h)
        .arg_u32(top_k)
        .launch(stream)?;
    mark("moe_gate_up")?;
    ops::moe_expert_gemv_silu_down(
        gpu,
        p.k.moe_silu_down,
        s.expert_gate,
        s.expert_up,
        w.down.packed_ptrs,
        down_scales,
        w.down.scale2,
        s.expert_down,
        s.expert_ids,
        h,
        inter,
        slots,
        stream,
    )?;
    mark("moe_down")?;
    shared_expert_ffn(p, config, w)?;
    // Weighted sum of the row's experts plus the gated shared expert, per
    // row with the decode kernel.
    for t in 0..n as usize {
        let (row, slot0) = (t * h as usize * 2, t * top_k as usize);
        ops::moe_weighted_sum_blend(
            gpu,
            p.k.moe_blend,
            s.y.offset(row),
            s.expert_down.offset(slot0 * h as usize * 2),
            s.expert_weights.offset(slot0 * 4),
            s.sh_down.offset(row),
            s.x.offset(row),
            w.shared_gate,
            h,
            top_k,
            h,
            stream,
        )?;
    }
    mark("moe_shared")
}
