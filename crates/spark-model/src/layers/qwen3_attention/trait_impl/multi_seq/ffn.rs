// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 7: residual + post-norm + MoE/dense FFN.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::ctx::MultiSeqCtx;
use crate::layers::ops;
use crate::layers::qwen3_attention::Qwen3AttentionLayer;

impl Qwen3AttentionLayer {
    pub(super) fn ms_phase_ffn(&self, c: &MultiSeqCtx<'_>, o_out: DevicePtr) -> Result<()> {
        let MultiSeqCtx {
            fwd,
            n,
            stream,
            h,
            eps,
            bf16,
            hidden,
            residual,
            ..
        } = *c;

        if self.ffn.is_none() {
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                o_out,
                (n * h) as u32,
                stream,
            )?;
            return Ok(());
        }
        // MLA models (Mistral-Small-4) route the FFN through the
        // sequential per-token branch below, NOT the fused `forward_k2`
        // / `forward_k3` batched-MoE kernels. The batched-MoE K=2/K=3
        // path has a pre-existing crash for Mistral-Small-4's MoE config
        // (illegal address in `moe_expert_silu_down_shared_batch2`) — it
        // was never exercised because Mistral always ran at batch=1. The
        // sequential branch calls `FfnComponent::forward` (the proven
        // single-token MoE path used by `decode()`), processing each
        // sequence's normed input independently, so the batched MLA
        // attention path (issue #84) gets correct, isolated FFN output
        // without depending on the buggy batched-MoE kernels. Fixing the
        // batched-MoE kernel is tracked separately (out of #84 scope).
        let force_seq_ffn = self.mla.is_some();
        if let Some(post_ffn) =
            sandwich_ffn_norm(self.post_ffn_out_norm.as_ref(), self.moe_ffn.is_some())
        {
            // Sandwich norms (Gemma dense): the FFN output is normed before
            // it joins the residual. The fused K=2/K=3 kernels below read the
            // NVFP4 weights and know no such norm; the N-token GEMM path
            // reads the weights the single-sequence decode reads.
            let normed2 = fwd.buffers.norm_output();
            ops::residual_add_rms_norm(
                fwd.gpu,
                self.residual_add_rms_norm_k,
                hidden,
                o_out,
                &self.post_attn_norm,
                normed2,
                residual,
                n as u32,
                h as u32,
                eps,
                stream,
            )?;
            self.ffn.forward_prefill(normed2, n, fwd, stream)?;
            let ffn_out = fwd.buffers.moe_output();
            ops::rms_norm(
                fwd.gpu,
                self.rms_norm_k,
                ffn_out,
                post_ffn,
                ffn_out,
                n as u32,
                h as u32,
                eps,
                stream,
            )?;
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                ffn_out,
                (n * h) as u32,
                stream,
            )?;
        } else if n == 3 && !force_seq_ffn {
            let normed2 = fwd.buffers.norm_output();
            ops::residual_add_rms_norm(
                fwd.gpu,
                self.residual_add_rms_norm_k,
                hidden,
                o_out,
                &self.post_attn_norm,
                normed2,
                residual,
                3,
                h as u32,
                eps,
                stream,
            )?;
            self.ffn.forward_k3(normed2, fwd, stream)?;
            let moe_out = fwd.buffers.moe_output();
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                moe_out,
                (3 * h) as u32,
                stream,
            )?;
        } else if n == 2 && !force_seq_ffn {
            let normed2 = fwd.buffers.norm_output();
            ops::residual_add_rms_norm(
                fwd.gpu,
                self.residual_add_rms_norm_k,
                hidden,
                o_out,
                &self.post_attn_norm,
                normed2,
                residual,
                2,
                h as u32,
                eps,
                stream,
            )?;
            self.ffn.forward_k2(normed2, fwd, stream)?;
            let moe_out = fwd.buffers.moe_output();
            ops::residual_add(
                fwd.gpu,
                self.residual_add_k,
                hidden,
                moe_out,
                (2 * h) as u32,
                stream,
            )?;
        } else {
            // CONCURRENT-DECODE BUG (sibling of qwen3_ssm.rs:1102 fix):
            // the per-seq hidden/residual stride must match the residual
            // element size. The residual stream is always BF16, so the stride
            // is `i * h * 2`; a hardcoded `i * h * 4` would over-stride into
            // the wrong batch slot for i>=1.
            let residual_elem = 2usize;
            for i in 0..n {
                let hidden_i = hidden.offset(i * h * residual_elem);
                let o_out_i = o_out.offset(i * h * bf16); // BF16 attn output
                let residual_i = residual.offset(i * h * residual_elem);
                let normed2_i = fwd.buffers.norm_output().offset(i * h * bf16);
                ops::residual_add_rms_norm(
                    fwd.gpu,
                    self.residual_add_rms_norm_k,
                    hidden_i,
                    o_out_i,
                    &self.post_attn_norm,
                    normed2_i,
                    residual_i,
                    1,
                    h as u32,
                    eps,
                    stream,
                )?;
            }
            // Phase B+C: per-token MoE + residual. The generic grouped-GEMM
            // (forward_prefill) is a NET LOSS for this 256-expert MoE at
            // small batch — per-expert M ~1 and the sort/permute/ptr-table
            // overhead dominates (measured: attention block ~40ms vs ~20ms
            // per-token at N=4 on GB10). N=2/3 already take the fused
            // forward_k2/k3 branches above; this `else` only sees N>=4 (or
            // MLA, which must avoid the batched-MoE kernels anyway), so the
            // per-token path — identical to decode()'s MoE — is fastest here
            // until a true batched-EP MoE kernel exists. Mirrors the SSM
            // dispatch in qwen3_ssm/trait_decode_multi_seq.rs. Each forward()
            // writes moe_output[0]; consume it immediately before the next
            // iteration overwrites it.
            let normed_base = fwd.buffers.norm_output();
            for i in 0..n {
                let hidden_i = hidden.offset(i * h * residual_elem);
                let normed2_i = normed_base.offset(i * h * bf16);
                let moe_out = self.ffn.forward(normed2_i, fwd, stream)?;
                ops::residual_add(
                    fwd.gpu,
                    self.residual_add_k,
                    hidden_i,
                    moe_out,
                    h as u32,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// The norm of the FFN output when this layer is a plain sandwich-norm layer
/// (Gemma-3): one dense FFN whose output is normed before the residual add.
/// A layer with a second MoE FFN (Gemma-4 26B) combines two outputs under
/// that norm and is not served by this route.
fn sandwich_ffn_norm<T>(post_ffn_out_norm: Option<T>, has_second_ffn: bool) -> Option<T> {
    post_ffn_out_norm.filter(|_| !has_second_ffn)
}

#[cfg(test)]
mod tests {
    use super::sandwich_ffn_norm;

    /// TranslateGemma, 2026-12-26: two requests decoding together took the
    /// fused K=2 route, which skips the norm, and produced garbage.
    #[test]
    fn a_layer_with_a_normed_ffn_output_takes_the_sandwich_route() {
        assert_eq!(sandwich_ffn_norm(Some(7), false), Some(7));
    }

    #[test]
    fn layers_without_that_norm_or_with_two_ffns_keep_their_route() {
        assert_eq!(sandwich_ffn_norm(None::<u8>, false), None);
        assert_eq!(sandwich_ffn_norm(Some(7), true), None);
    }
}
