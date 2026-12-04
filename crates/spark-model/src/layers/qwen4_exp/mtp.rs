// SPDX-License-Identifier: AGPL-3.0-only

//! MTP draft head of the `qwen4_exp` family: input stage + one decoder layer.
//!
//! ```text
//! e        = fc_embedding(rmsnorm(embedding(token)))        [H]
//! s[i]     = fc_hidden(rmsnorm(target streams)[i])          [hc, H]   one RMS over hc * H
//! streams  = s + e (on every stream)
//! streams  = layer(streams)    attention + MoE, same code as the target's layers
//! hidden   = mixer(streams)    -> the target's LM head; `streams` feed the next draft step
//! ```
//!
//! Reference: vLLM `qwen4_exp/nvidia/mtp.py` (`Qwen4ExpMultiTokenPredictor`).
//! The norms are Gemma-style (weight 1 + w). Driven by `model::serial_spec`.

use std::sync::Arc;

use anyhow::{Result, bail};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::weights::Linear;
use super::{PREFILL_ROWS, Qwen4ExpLayer, Qwen4ExpShared};
use crate::layer::{ForwardContext, TransformerLayer};
use crate::layers::ops;
use crate::serial_draft::SerialDraftHead;
use crate::weight_map::DenseWeight;

/// Weights of the input stage.
pub struct MtpInputWeights {
    /// FP32 `[H]`, weight (1 + w).
    pub norm_embedding: DevicePtr,
    /// FP32 `[hc * H]`, weight (1 + w).
    pub norm_hidden: DevicePtr,
    /// BF16 `[H, H]`.
    pub fc_embedding: Linear,
    /// BF16 `[H, H]`, applied to every stream.
    pub fc_hidden: Linear,
}

struct InputKernels {
    norm_f32: KernelHandle,
    norm_bf16: KernelHandle,
    combine: KernelHandle,
}

/// Working memory of the input stage, for up to [`PREFILL_ROWS`] pairs.
struct InputScratch {
    pair_streams: DevicePtr,
    pair_embeddings: DevicePtr,
    normed_hidden: DevicePtr,
    projected_hidden: DevicePtr,
    normed_embedding: DevicePtr,
    projected_embedding: DevicePtr,
}

pub struct Qwen4MtpHead {
    shared: Arc<Qwen4ExpShared>,
    layer: Qwen4ExpLayer,
    input: MtpInputWeights,
    kernels: InputKernels,
    scratch: InputScratch,
    hidden: u32,
    hc: u32,
    eps: f32,
}

impl Qwen4MtpHead {
    pub fn new(gpu: &dyn GpuBackend, layer: Qwen4ExpLayer, input: MtpInputWeights) -> Result<Self> {
        for (name, w) in [
            ("fc_embedding", &input.fc_embedding),
            ("fc_hidden", &input.fc_hidden),
        ] {
            if w.scale.is_some() || w.n != w.k {
                bail!("MTP {name}: expected a square BF16 matrix");
            }
        }
        let shared = layer.shared.clone();
        let d = shared.dims;
        let (h, hc, rows) = (d.hidden as usize, d.hc as usize, PREFILL_ROWS);
        let k = |f: &str| gpu.kernel("qwen4_mtp", f);
        let scratch = InputScratch {
            pair_streams: gpu.alloc(rows * hc * h * 4)?,
            pair_embeddings: gpu.alloc(rows * h * 2)?,
            normed_hidden: gpu.alloc(rows * hc * h * 2)?,
            projected_hidden: gpu.alloc(rows * hc * h * 2)?,
            normed_embedding: gpu.alloc(rows * h * 2)?,
            projected_embedding: gpu.alloc(rows * h * 2)?,
        };
        Ok(Self {
            kernels: InputKernels {
                norm_f32: k("mtp_norm_f32")?,
                norm_bf16: k("mtp_norm_bf16")?,
                combine: k("mtp_combine")?,
            },
            scratch,
            layer,
            input,
            hidden: d.hidden,
            hc: d.hc,
            eps: d.eps,
            shared,
        })
    }

    /// Bytes of the head's working memory (input stage only; the layer uses
    /// the family's shared working memory).
    pub fn scratch_bytes(&self) -> usize {
        let (h, hc) = (self.hidden as usize, self.hc as usize);
        PREFILL_ROWS * h * (hc * 4 + 2 + hc * 2 * 2 + 2 * 2)
    }

    fn gemm(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        w: &Linear,
        out: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        ops::dense_gemm_bf16_pipelined(
            gpu,
            self.shared.prefill_kernels.gemm,
            x,
            &DenseWeight { weight: w.weight },
            out,
            rows,
            w.n,
            w.k,
            stream,
        )
    }
}

impl SerialDraftHead for Qwen4MtpHead {
    fn row_bytes(&self) -> usize {
        (self.hc * self.hidden) as usize * 4
    }

    fn max_rows(&self) -> usize {
        PREFILL_ROWS
    }

    fn prefill_streams(&self) -> DevicePtr {
        self.shared.prefill_streams()
    }

    fn pair_streams(&self) -> DevicePtr {
        self.scratch.pair_streams
    }

    fn pair_embeddings(&self) -> DevicePtr {
        self.scratch.pair_embeddings
    }

    fn prepare(&self, ctx: &ForwardContext, n: u32, out: DevicePtr, stream: u64) -> Result<()> {
        if n == 0 || n as usize > PREFILL_ROWS {
            bail!("MTP input stage takes 1..={PREFILL_ROWS} pairs, got {n}");
        }
        let gpu = ctx.gpu;
        let (s, k, h, hc) = (&self.scratch, &self.kernels, self.hidden, self.hc);
        KernelLaunch::new(gpu, k.norm_f32)
            .grid([n, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(s.pair_streams)
            .arg_ptr(self.input.norm_hidden)
            .arg_ptr(s.normed_hidden)
            .arg_u32(hc * h)
            .arg_f32(self.eps)
            .launch(stream)?;
        // One projection for all streams: rows = pairs * hc.
        self.gemm(
            gpu,
            s.normed_hidden,
            &self.input.fc_hidden,
            s.projected_hidden,
            n * hc,
            stream,
        )?;
        KernelLaunch::new(gpu, k.norm_bf16)
            .grid([n, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(s.pair_embeddings)
            .arg_ptr(self.input.norm_embedding)
            .arg_ptr(s.normed_embedding)
            .arg_u32(h)
            .arg_f32(self.eps)
            .launch(stream)?;
        self.gemm(
            gpu,
            s.normed_embedding,
            &self.input.fc_embedding,
            s.projected_embedding,
            n,
            stream,
        )?;
        KernelLaunch::new(gpu, k.combine)
            .grid([h.div_ceil(256), n, 1])
            .block([256, 1, 1])
            .arg_ptr(s.projected_hidden)
            .arg_ptr(s.projected_embedding)
            .arg_ptr(out)
            .arg_u32(h)
            .arg_u32(hc)
            .launch(stream)
    }

    fn layer(&self) -> &dyn TransformerLayer {
        &self.layer
    }
}
