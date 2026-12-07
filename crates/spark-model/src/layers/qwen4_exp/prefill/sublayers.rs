// SPDX-License-Identifier: AGPL-3.0-only

//! GDN and attention for a chunk of tokens (the MoE is in `moe.rs`). Each
//! reads the mixed streams
//! `scratch.x` (BF16 `[T, H]`) and writes `scratch.y` (BF16 `[T, H]`).

use anyhow::Result;
use atlas_core::config::{ModelConfig, Qwen4ExpConfig};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::kv_cache::PagedKvCache;

use super::Pass;
use crate::layer::{AttnMetadataDev, SsmLayerState};
use crate::layers::ops;
use crate::layers::qwen4_exp::attention::{AttnGeom, cache_write, index_write, select_attend};
use crate::layers::qwen4_exp::sublayers::GDN_L2_EPS;
use crate::layers::qwen4_exp::weights::{AttnWeights, GdnWeights};
use crate::weight_map::DenseWeight;

/// Gated delta net: the recurrence runs over the chunk in one launch and
/// leaves the sequence state where a decode step continues. `states`: the
/// chunk's sequence, or (rows of different sequences, a few-row chunk) one
/// state per row.
pub(in crate::layers::qwen4_exp) fn gdn(
    p: &Pass<'_>,
    config: &ModelConfig,
    sigmoid_gate: bool,
    w: &GdnWeights,
    states: &[&SsmLayerState],
) -> Result<()> {
    let state = states[0];
    if states.len() > 1 && (states.len() != p.n as usize || p.n > super::FEW_ROWS) {
        anyhow::bail!("{} states for a chunk of {} rows", states.len(), p.n);
    }
    let (gpu, s, stream, n) = (p.gpu, p.s, p.stream, p.n);
    let (nk, nv) = (
        config.linear_num_key_heads as u32,
        config.linear_num_value_heads as u32,
    );
    let (kd, vd) = (
        config.linear_key_head_dim as u32,
        config.linear_value_head_dim as u32,
    );
    let key_dim = (nk * kd) as usize;
    let conv_dim = 2 * nk * kd + nv * vd;
    // wide = [q | k | v] per token, mid_a = z, mid_b = recurrence output.
    let (qkv, z, core, normed) = (s.wide, s.mid_a, s.mid_b, s.mid_c);

    let mark = |stage| super::timing::mark(gpu, stream, stage);
    p.linear(s.x, &w.qkv, qkv)?;
    p.linear(s.x, &w.z, z)?;
    p.linear(s.x, &w.a, s.gdn_a)?;
    p.linear(s.x, &w.b, s.gdn_b)?;
    mark("gdn_in_proj")?;
    KernelLaunch::new(gpu, p.k.gdn_gates_split)
        .grid([n, 1, 1])
        .block([64, 1, 1])
        .arg_ptr(s.gdn_a)
        .arg_ptr(s.gdn_b)
        .arg_ptr(w.a_log)
        .arg_ptr(w.dt_bias)
        .arg_ptr(s.decay)
        .arg_ptr(s.beta)
        .arg_u32(nv)
        .launch(stream)?;
    mark("gdn_gates")?;
    if n <= super::FEW_ROWS {
        return gdn_rows(p, config, sigmoid_gate, w, states, (qkv, z, normed));
    }
    // Conv over [q | k | v] with SiLU, in place; then q and k heads are
    // L2-normalised.
    ops::conv1d_update_prefill(
        gpu,
        p.pk.conv1d,
        state.conv_state,
        qkv,
        &DenseWeight { weight: w.conv },
        DevicePtr::NULL,
        qkv,
        conv_dim,
        config.linear_conv_kernel_dim as u32,
        n,
        conv_dim,
        conv_dim,
        stream,
    )?;
    mark("gdn_conv")?;
    ops::l2_norm(
        gpu,
        p.pk.l2_norm,
        qkv,
        2 * nk,
        kd,
        GDN_L2_EPS,
        n,
        conv_dim,
        stream,
    )?;
    mark("gdn_l2")?;
    ops::gdn_prefill_persistent(
        gpu,
        p.pk.gdn,
        state.h_state,
        qkv,
        qkv.offset(key_dim * 2),
        qkv.offset(2 * key_dim * 2),
        s.decay,
        s.beta,
        core,
        1,
        n,
        nk,
        nv,
        kd,
        vd,
        conv_dim,
        conv_dim,
        nv,
        stream,
    )?;
    mark("gdn_kernel")?;
    KernelLaunch::new(gpu, p.pk.gdn_out_norm_bf16)
        .grid([n * nv, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(core)
        .arg_ptr(z)
        .arg_ptr(w.norm)
        .arg_ptr(normed)
        .arg_u32(vd)
        .arg_f32(config.rms_norm_eps as f32)
        .arg_u32(u32::from(sigmoid_gate))
        .launch(stream)?;
    mark("gdn_out_norm")?;
    p.linear(normed, &w.out, s.y)?;
    mark("gdn_out_proj")
}

/// GDN of a few-row chunk after its projections and gates: convolution,
/// recurrence and output norm token by token with the decode kernels, so
/// the state passes through every row. When the sequence's layer state has
/// per-row slots (`{h,conv}_state_intermediates`, a speculative verify
/// step), the state after every row is stored there; the model then keeps
/// the state after the last accepted token without running it again. The
/// n-gram history in the convolution slot is stored by the n-gram layer.
/// With one state per row (rows of different sequences) every row advances
/// its own sequence's state.
fn gdn_rows(
    p: &Pass<'_>,
    config: &ModelConfig,
    sigmoid_gate: bool,
    w: &GdnWeights,
    states: &[&SsmLayerState],
    (qkv, z, normed): (DevicePtr, DevicePtr, DevicePtr),
) -> Result<()> {
    let (gpu, s, s1, stream, n) = (p.gpu, p.s, p.s1, p.stream, p.n as usize);
    let (nk, nv) = (
        config.linear_num_key_heads as u32,
        config.linear_num_value_heads as u32,
    );
    let (kd, vd) = (
        config.linear_key_head_dim as u32,
        config.linear_value_head_dim as u32,
    );
    let key_dim = (nk * kd) as usize;
    let conv_dim = 2 * nk * kd + nv * vd;
    let value_dim = (nv * vd) as usize;
    let (hb, gb) = (config.ssm_h_state_bytes(), config.gdn_conv_state_bytes());
    let multi = states.len() > 1;
    let keep = !multi
        && states[0].h_state_intermediates.len() >= n
        && states[0].conv_state_intermediates.len() >= n;
    for t in 0..n {
        let state = if multi { states[t] } else { states[0] };
        ops::conv1d_update_l2norm(
            gpu,
            p.k.conv1d_l2norm_f32,
            state.conv_state,
            qkv.offset(t * conv_dim as usize * 2),
            &DenseWeight { weight: w.conv },
            s1.conv_out,
            conv_dim,
            config.linear_conv_kernel_dim as u32,
            1,
            2 * nk * kd,
            kd,
            GDN_L2_EPS,
            stream,
        )?;
        ops::gdn_decode(
            gpu,
            p.k.gdn_decode_f32,
            state.h_state,
            s1.conv_out,
            s1.conv_out.offset(key_dim * 4),
            s1.conv_out.offset(2 * key_dim * 4),
            s.decay.offset(t * nv as usize * 4),
            s.beta.offset(t * nv as usize * 4),
            s1.core,
            1,
            nk,
            nv,
            kd,
            vd,
            stream,
        )?;
        KernelLaunch::new(gpu, p.k.gdn_out_norm)
            .grid([nv, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(s1.core)
            .arg_ptr(z.offset(t * value_dim * 2))
            .arg_ptr(w.norm)
            .arg_ptr(normed.offset(t * value_dim * 2))
            .arg_u32(vd)
            .arg_f32(config.rms_norm_eps as f32)
            .arg_u32(u32::from(sigmoid_gate))
            .launch(stream)?;
        if keep {
            let h_row = state.h_state_intermediates[t];
            gpu.copy_d2d_async(state.h_state, h_row, hb, stream)?;
            let conv_row = state.conv_state_intermediates[t];
            gpu.copy_d2d_async(state.conv_state, conv_row, gb, stream)?;
        }
    }
    super::timing::mark(gpu, stream, "gdn_kernel")?;
    p.linear(normed, &w.out, s.y)?;
    super::timing::mark(gpu, stream, "gdn_out_proj")
}

/// Attention for tokens at positions `start..start + n`. K/V and index keys
/// of the whole chunk are stored first. Queries that still see the whole
/// context run as one causal attention pass over the cache; beyond that every
/// query selects its own blocks.
///
/// `multi`: the rows are the next token of `n` different sequences instead
/// (a few-row chunk). Row `t` is at `positions[t]`, writes its K/V to
/// `slot[t]` and reads its sequence's blocks through row `t` of the block
/// tables (`[n, max_blocks_per_seq]`); `start` is unused.
pub(in crate::layers::qwen4_exp) fn attention(
    p: &Pass<'_>,
    config: &ModelConfig,
    q: &Qwen4ExpConfig,
    w: &AttnWeights,
    kv: &PagedKvCache,
    meta: &AttnMetadataDev,
    start: usize,
    multi: bool,
) -> Result<()> {
    let (gpu, s, stream, n) = (p.gpu, p.s, p.stream, p.n);
    let g = AttnGeom::new(config, q, w, kv)?;
    if multi && (n > super::FEW_ROWS || meta.num_seqs != n) {
        anyhow::bail!("{n} rows of {} sequences", meta.num_seqs);
    }
    let q_dim = g.nq * g.hd;
    let index_width = ((g.heads + 1) * g.dim) as usize;
    // wide = per head [query | gate], then [.. | all gates]; mid_a = queries,
    // mid_b = attention output, mid_c = gated output.
    let (qg, queries, out, gated) = (s.wide, s.mid_a, s.mid_b, s.mid_c);
    let gates = qg.offset(q_dim as usize * 2);
    let mark = |stage| super::timing::mark(gpu, stream, stage);

    p.linear(s.x, &w.q, qg)?;
    ops::deinterleave_qg_split(
        gpu,
        p.pk.deinterleave_split,
        qg,
        queries,
        n,
        g.nq,
        g.hd,
        2 * q_dim,
        stream,
    )?;
    p.linear(s.x, &w.k, s.k)?;
    p.linear(s.x, &w.v, s.v)?;
    mark("attn_qkv_proj")?;
    let (qn, kn) = (
        DenseWeight { weight: w.q_norm },
        DenseWeight { weight: w.k_norm },
    );
    let norm = p.k.rms_norm;
    ops::rms_norm(
        gpu,
        norm,
        queries,
        &qn,
        queries,
        n * g.nq,
        g.hd,
        g.eps,
        stream,
    )?;
    ops::rms_norm(gpu, norm, s.k, &kn, s.k, n * g.nkv, g.hd, g.eps, stream)?;
    ops::rope(
        gpu,
        p.k.rope,
        queries,
        s.k,
        meta.positions,
        n,
        g.nq,
        g.nkv,
        g.hd,
        g.rot,
        g.theta,
        stream,
    )?;
    mark("attn_norm_rope")?;
    cache_write(gpu, p.k, &g, s.k, s.v, meta.slot, n, stream)?;
    mark("attn_cache_write")?;
    p.linear(s.x, &w.index_qk, s.index_qk)?;
    if !multi {
        index_write(
            gpu,
            p.k,
            &g,
            w,
            s.index_qk,
            meta.block_table,
            meta.positions,
            n,
            stream,
        )?;
    }

    mark("attn_index")?;
    let end = start + n as usize;
    let inv_sqrt_d = 1.0 / (g.hd as f32).sqrt();
    if multi {
        // Index write and block selection row by row, each through its own
        // sequence's block table, as that sequence's decode step does them.
        let table_bytes = meta.max_blocks_per_seq as usize * 4;
        for t in 0..n as usize {
            let (index_qk, position) = (
                s.index_qk.offset(t * index_width * 2),
                meta.positions.offset(t * 4),
            );
            let table = meta.block_table.offset(t * table_bytes);
            index_write(gpu, p.k, &g, w, index_qk, table, position, 1, stream)?;
            let row = (
                queries.offset(t * q_dim as usize * 2),
                index_qk,
                position,
                out.offset(t * q_dim as usize * 2),
            );
            select_attend(gpu, p.k, &s.qsa, config, q, &g, w, row, table, 1, stream)?;
        }
    } else if end <= g.full_attention_tokens() && n > super::FEW_ROWS {
        // (A few-row chunk attends query by query like decode,
        // select_attend, so a verify step computes exactly what the decode
        // steps would.)
        match g.nvfp4 {
            None => ops::prefill_attention_paged(
                gpu,
                p.pk.attn_paged,
                queries,
                g.k_pool,
                g.v_pool,
                out,
                meta.block_table,
                n,
                end as u32,
                start as u32,
                g.nq,
                g.nkv,
                g.hd,
                g.bs,
                0,
                inv_sqrt_d,
                stream,
            )?,
            Some(b) => ops::prefill_attention_paged_nvfp4(
                gpu,
                p.pk.attn_paged_nvfp4,
                queries,
                g.k_pool,
                g.v_pool,
                out,
                meta.block_table,
                n,
                end as u32,
                start as u32,
                g.nq,
                g.nkv,
                g.hd,
                g.bs,
                0,
                inv_sqrt_d,
                b.stride,
                b.data_section,
                stream,
            )?,
        }
    } else {
        // Groups of queries, each computing what it computes alone.
        let group = s.qsa.queries as usize;
        let mut t = 0usize;
        while t < n as usize {
            let len = group.min(n as usize - t);
            select_attend(
                gpu,
                p.k,
                &s.qsa,
                config,
                q,
                &g,
                w,
                (
                    queries.offset(t * q_dim as usize * 2),
                    s.index_qk.offset(t * index_width * 2),
                    meta.positions.offset(t * 4),
                    out.offset(t * q_dim as usize * 2),
                ),
                meta.block_table,
                len as u32,
                stream,
            )?;
            t += len;
        }
    }
    mark("attn_core")?;
    ops::sigmoid_gate_mul_batched(
        gpu,
        p.pk.sigmoid_gate_mul,
        out,
        gates,
        gated,
        q_dim,
        2 * q_dim,
        n,
        stream,
    )?;
    p.linear(gated, &w.o, s.y)?;
    mark("attn_out_proj")
}
