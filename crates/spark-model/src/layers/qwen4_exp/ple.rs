// SPDX-License-Identifier: AGPL-3.0-only

//! N-gram layer (PLE): fetches a token's table rows from disk and adds the
//! gated, convolved n-gram features to the streams.
//!
//! The fetch is host work and runs before the decode graph
//! ([`Ple::prepare`]); the kernels then read the rows from a fixed staging
//! buffer.

use anyhow::Result;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::row_table::{RowRead, RowSource};

use super::kernels::{Kernels, StreamDims};
use super::prefill::Pass;
use super::scratch::Scratch;
use super::weights::{PleWeights, TableFormat};
use crate::layers::ops;
use crate::weight_loader::qwen4_exp::ngram::NgramHasher;
use crate::weight_map::DenseWeight;

/// The convolution histories a chunk's rows read and advance.
pub(super) enum RowHistory<'a> {
    /// Consecutive tokens of one sequence: its history, and (a speculative
    /// verify step) a slot per row for the history after that row.
    Chunk(DevicePtr, &'a [DevicePtr]),
    /// Every row the next token of another sequence: each one's history.
    Seqs(&'a [DevicePtr]),
}

pub struct Ple {
    pub weights: PleWeights,
    pub hasher: NgramHasher,
    /// Table planes, `weights.table.plane_row_bytes().len()` per shard in
    /// that order (NVFP4: packed rows, row scales; FP8: rows).
    pub rows: Mutex<Box<dyn RowSource>>,
    pub head_dim: u32,
    pub taps: u32,
    pub dilation: u32,
}

impl Ple {
    fn state_len(&self) -> u32 {
        (self.taps - 1) * self.dilation
    }

    /// Reads the table rows of `tokens` (which follow `history`) and uploads
    /// them token by token: the first plane to `rows_dev`, the block scales
    /// of an NVFP4 table to `scales_dev`, both from token row `row` on.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &self,
        history: &[u32],
        tokens: &[u32],
        gpu: &dyn GpuBackend,
        rows_dev: DevicePtr,
        scales_dev: DevicePtr,
        row: usize,
        stream: u64,
    ) -> Result<()> {
        // The hash reads a token and its context_len predecessors.
        let ctx = self.hasher.context_len();
        let mut window: Vec<u32> = history[history.len().saturating_sub(ctx)..].to_vec();
        let heads = self.hasher.heads();
        let plane_bytes = self.weights.table.plane_row_bytes(self.head_dim as usize);
        let planes = plane_bytes.len() as u32;
        // One read list: plane by plane, the rows of every token.
        let mut addresses = Vec::with_capacity(tokens.len() * heads);
        let mut ids = Vec::with_capacity(heads);
        for &token in tokens {
            window.push(token);
            let from = window.len().saturating_sub(ctx + 1);
            ids.clear();
            self.hasher.row_ids(&window[from..], &mut ids)?;
            addresses.extend(ids.iter().map(|id| self.hasher.address(*id)));
        }
        let mut reads = Vec::with_capacity(plane_bytes.len() * addresses.len());
        for plane in 0..planes {
            reads.extend(addresses.iter().map(|a| RowRead {
                plane: planes * a.shard as u32 + plane,
                row: a.row as u64,
            }));
        }
        let mut bytes = vec![0u8; addresses.len() * plane_bytes.iter().sum::<usize>()];
        self.rows.lock().read_rows(&reads, &mut bytes)?;
        let (rows, scales) = bytes.split_at(addresses.len() * plane_bytes[0]);
        gpu.copy_h2d_async(rows, rows_dev.offset(row * heads * plane_bytes[0]), stream)?;
        if scales.is_empty() {
            return Ok(());
        }
        let at = row * heads * plane_bytes[1];
        gpu.copy_h2d_async(scales, scales_dev.offset(at), stream)
    }

    /// Table rows of `n` tokens (staged by [`Self::prepare`]) -> BF16
    /// embedding `[n, heads * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn decode_rows(
        &self,
        gpu: &dyn GpuBackend,
        k: &Kernels,
        rows: DevicePtr,
        scales: DevicePtr,
        emb: DevicePtr,
        n: u32,
        stream: u64,
    ) -> Result<()> {
        let heads = self.hasher.heads() as u32;
        match self.weights.table {
            TableFormat::Nvfp4 { scale2 } => KernelLaunch::new(gpu, k.ple_decode_rows)
                .grid([n, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(rows)
                .arg_ptr(scales)
                .arg_ptr(emb)
                .arg_u32(heads)
                .arg_u32(self.head_dim)
                .arg_f32(scale2)
                .launch(stream),
            TableFormat::Fp8 { scale } => KernelLaunch::new(gpu, k.ple_decode_rows_fp8)
                .grid([n, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(rows)
                .arg_ptr(emb)
                .arg_u32(heads * self.head_dim)
                .arg_f32(scale)
                .launch(stream),
        }
    }

    /// The n-gram features of a chunk: `p.s.streams += ple(streams, rows)`
    /// for `p.n` tokens whose rows are staged in the prefill scratch.
    /// `first_position` holds the first token's position (u32 on the
    /// device), for rows of different sequences every row's.
    pub(super) fn forward_prefill(
        &self,
        p: &Pass<'_>,
        d: StreamDims,
        history: RowHistory<'_>,
        first_position: DevicePtr,
    ) -> Result<()> {
        let (w, s) = (&self.weights, p.s);
        let heads = self.hasher.heads() as u32;
        let emb = heads * self.head_dim;
        let channels = d.hc * d.hidden;
        // key -> gate_u, value -> y: both are free until the first mixer runs.
        let (key, value) = (s.gate_u, s.y);
        self.decode_rows(
            p.gpu,
            p.k,
            s.ple_rows,
            s.ple_row_scales,
            s.ple_emb,
            p.n,
            p.stream,
        )?;
        p.gemm(s.ple_emb, w.key_proj, key, channels, emb)?;
        p.gemm(s.ple_emb, w.value_proj, value, d.hidden, emb)?;
        KernelLaunch::new(p.gpu, p.k.ple_gate)
            .grid([p.n, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(key)
            .arg_ptr(value)
            .arg_ptr(s.streams)
            .arg_ptr(w.w_key)
            .arg_ptr(w.w_query)
            .arg_ptr(w.w_conv)
            .arg_ptr(s.ple_gated)
            .arg_ptr(s.ple_conv_in)
            .arg_u32(d.hidden)
            .arg_u32(d.hc)
            .arg_f32(d.eps)
            .launch(p.stream)?;
        if let RowHistory::Seqs(states) = history {
            // Every row is the next token of another sequence: its own
            // history, read and advanced as a decode step does.
            let row = channels as usize * 4;
            for (t, &state) in states.iter().enumerate().take(p.n as usize) {
                let conv_in = s.ple_conv_in.offset(t * row);
                self.conv(
                    p.gpu,
                    p.k,
                    p.s1,
                    (
                        s.ple_gated.offset(t * row),
                        conv_in,
                        s.streams.offset(t * row),
                    ),
                    state,
                    first_position.offset(t * 4),
                    channels,
                    1,
                    p.stream,
                )?;
                self.update_state(p.gpu, p.k, p.s1, conv_in, state, channels, 1, p.stream)?;
            }
            return Ok(());
        }
        let RowHistory::Chunk(state, row_states) = history else {
            unreachable!()
        };
        self.conv(
            p.gpu,
            p.k,
            p.s1,
            (s.ple_gated, s.ple_conv_in, s.streams),
            state,
            first_position,
            channels,
            p.n,
            p.stream,
        )?;
        // History after every row of the chunk, built from the history
        // before it (still in `state` until the update below) and the rows'
        // inputs: the per-row slots of a speculative verify step.
        let bytes = channels as usize * self.state_len() as usize * 4;
        for (t, &row) in row_states.iter().enumerate().take(p.n as usize) {
            p.gpu.copy_d2d_async(state, row, bytes, p.stream)?;
            self.update_state(
                p.gpu,
                p.k,
                p.s1,
                s.ple_conv_in,
                row,
                channels,
                t as u32 + 1,
                p.stream,
            )?;
        }
        self.update_state(
            p.gpu,
            p.k,
            p.s1,
            s.ple_conv_in,
            state,
            channels,
            p.n,
            p.stream,
        )
    }

    /// `state` <- its last `state_len` values after appending the first
    /// `n` rows of `conv_in`, per channel.
    #[allow(clippy::too_many_arguments)]
    fn update_state(
        &self,
        gpu: &dyn GpuBackend,
        k: &Kernels,
        s: &Scratch,
        conv_in: DevicePtr,
        state: DevicePtr,
        channels: u32,
        n: u32,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, k.ple_state_update)
            .grid([channels.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(conv_in)
            .arg_ptr(state)
            .arg_ptr(s.zero_u32)
            .arg_u64(0)
            .arg_u32(channels)
            .arg_u32(n)
            .arg_u32(self.state_len())
            .launch(stream)
    }

    /// Convolution over the token axis for `n` consecutive tokens of one
    /// sequence, reading the history in `state`; `bufs` = (gated, conv_in,
    /// streams). The caller then updates the history.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        gpu: &dyn GpuBackend,
        k: &Kernels,
        s: &Scratch,
        (gated, conv_in, streams): (DevicePtr, DevicePtr, DevicePtr),
        state: DevicePtr,
        first_position: DevicePtr,
        channels: u32,
        n: u32,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, k.ple_conv_add)
            .grid([channels.div_ceil(256), n, 1])
            .block([256, 1, 1])
            .arg_ptr(gated)
            .arg_ptr(conv_in)
            .arg_ptr(self.weights.conv)
            .arg_ptr(state)
            .arg_ptr(s.zero_u32)
            .arg_ptr(first_position)
            .arg_ptr(streams)
            .arg_u64(0)
            .arg_u32(channels)
            .arg_u32(n)
            .arg_u32(self.taps)
            .arg_u32(self.dilation)
            .launch(stream)
    }

    /// `streams += ple(streams, rows)` for one token at `positions[0]`.
    /// `state` is the sequence's convolution history, FP32
    /// `[hc * H, state_len]`, oldest value first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        gpu: &dyn GpuBackend,
        k: &Kernels,
        s: &Scratch,
        d: StreamDims,
        streams: DevicePtr,
        state: DevicePtr,
        positions: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let w = &self.weights;
        let heads = self.hasher.heads() as u32;
        let emb = heads * self.head_dim;
        let channels = d.hc * d.hidden;
        self.decode_rows(gpu, k, s.ple_rows, s.ple_row_scales, s.ple_emb, 1, stream)?;
        let (key_w, value_w) = (
            DenseWeight { weight: w.key_proj },
            DenseWeight {
                weight: w.value_proj,
            },
        );
        ops::dense_gemv(
            gpu,
            k.dense_gemv,
            s.ple_emb,
            &key_w,
            s.ple_key,
            channels,
            emb,
            stream,
        )?;
        ops::dense_gemv(
            gpu,
            k.dense_gemv,
            s.ple_emb,
            &value_w,
            s.ple_value,
            d.hidden,
            emb,
            stream,
        )?;
        KernelLaunch::new(gpu, k.ple_gate)
            .grid([1, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(s.ple_key)
            .arg_ptr(s.ple_value)
            .arg_ptr(streams)
            .arg_ptr(w.w_key)
            .arg_ptr(w.w_query)
            .arg_ptr(w.w_conv)
            .arg_ptr(s.ple_gated)
            .arg_ptr(s.ple_conv_in)
            .arg_u32(d.hidden)
            .arg_u32(d.hc)
            .arg_f32(d.eps)
            .launch(stream)?;
        self.conv(
            gpu,
            k,
            s,
            (s.ple_gated, s.ple_conv_in, streams),
            state,
            positions,
            channels,
            1,
            stream,
        )?;
        self.update_state(gpu, k, s, s.ple_conv_in, state, channels, 1, stream)
    }
}
