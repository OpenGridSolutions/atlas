// SPDX-License-Identifier: AGPL-3.0-only

//! Speculative decoding for token-serial families with a draft head
//! (`crate::serial_draft`). Design: docs/design/qwen4-moe-port.md §5f.
//!
//! * **Verify** `[last token, drafts…]` runs as one prefill chunk of the
//!   family with logits for every row ([`TransformerModel::serial_verify`]).
//! * **Rollback.** Only the recurrent state needs it: every GDN layer's
//!   state and convolution history (the n-gram history lives behind the
//!   latter in the same slot). KV, index keys and the raw-key ring are
//!   written by position and rewritten by any later pass over the same
//!   position before a query reads them. During the verify step the GDN
//!   layers store the state after every row in per-row slots; when a draft
//!   is rejected the slot of the last accepted token becomes the live state
//!   ([`TransformerModel::serial_commit`]), nothing runs again.
//! * **Draft head input.** Every row the target processes (prefill chunk,
//!   decode step, accepted verify rows) is handed to the head, which runs
//!   its attention layer over it ([`TransformerModel::feed_draft_rows`]); the
//!   last row's streams stay with the sequence as the next draft's input.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use spark_runtime::gpu::{DevicePtr, KernelHandle};
use spark_runtime::kv_cache::PagedKvCache;

use super::block_mgmt::ensure_blocks_through_decode;
use super::token_serial::{DECODE_BLOCK_TABLE_AT, RowLogits};
use super::types::TransformerModel;
use crate::layer::{AttnMetadataDev, EmptyLayerState, SsmLayerState};
use crate::layers::ops;
use crate::serial_draft::{
    SERIAL_VERIFY_ROWS, SerialDraftHead, SerialDraftProposer, SerialDraftState,
};
use crate::traits::{Model, SequenceState};
use crate::weight_map::QuantizedWeight;

/// A token-serial draft head and the per-row state slots of a verify step.
pub(crate) struct SerialDraft {
    pub head: Arc<dyn SerialDraftHead>,
    /// [`SERIAL_VERIFY_ROWS`] slots of one sequence's recurrent state,
    /// [`serial_row_state_bytes`] in all.
    pub rows: DevicePtr,
    /// NVFP4 copy of a BF16 main LM head for the draft steps (a quarter of
    /// its bytes); drafts are always verified with the main head.
    pub lm_head_nvfp4: Option<QuantizedWeight>,
    /// Few-row BF16 GEMV (`qwen4_rows.cu`): every row bit-identical to the
    /// decode LM head's `dense_gemv_bf16`, the weight read once.
    pub rows_gemv: Option<KernelHandle>,
}

/// Bytes of one sequence's recurrent state: every GDN layer's state and
/// convolution slot (which holds the n-gram history too).
fn recurrent_state_bytes(config: &atlas_core::config::ModelConfig) -> usize {
    config.num_ssm_layers() * (config.ssm_h_state_bytes() + config.ssm_conv_state_bytes())
}

/// Bytes of the per-row state slots of a verify step.
pub fn serial_row_state_bytes(config: &atlas_core::config::ModelConfig) -> usize {
    SERIAL_VERIFY_ROWS * recurrent_state_bytes(config)
}

/// Which draft pairs `n` rows at `first_pos..` make: pair `j` = (streams
/// before row `j`, token of row `j`) at position `first_pos + j - 1`. Row 0
/// pairs with the carry, so it is left out when the carry is not the row
/// right before. Returns (rows left out, pairs, position of the first pair).
pub(crate) fn pair_plan(
    first_pos: usize,
    n: usize,
    carry_pos: Option<usize>,
) -> (usize, usize, usize) {
    let has_carry = first_pos > 0 && carry_pos == Some(first_pos - 1);
    let skip = usize::from(!has_carry).min(n);
    (skip, n - skip, (first_pos + skip).saturating_sub(1))
}

/// The streams of the last row handed to the head, and its position.
fn carry_of(seq: &mut SequenceState) -> Option<(DevicePtr, Option<usize>)> {
    let state = seq.proposer_state.as_mut()?;
    let s = state.as_any_mut().downcast_mut::<SerialDraftState>()?;
    Some((s.carry, s.carry_pos))
}

fn set_carry_pos(seq: &mut SequenceState, pos: usize) {
    if let Some(s) = seq
        .proposer_state
        .as_mut()
        .and_then(|s| s.as_any_mut().downcast_mut::<SerialDraftState>())
    {
        s.carry_pos = Some(pos);
    }
}

impl TransformerModel {
    /// Installs a token-serial draft head; `rows` holds
    /// [`serial_row_state_bytes`]; `lm_head_nvfp4`: the draft steps' LM head
    /// when the main one is BF16.
    pub fn install_serial_draft(
        &mut self,
        head: Arc<dyn SerialDraftHead>,
        rows: DevicePtr,
        lm_head_nvfp4: Option<QuantizedWeight>,
    ) {
        self.proposer = Some(Arc::new(SerialDraftProposer { head: head.clone() }));
        let rows_gemv = self.gpu.kernel("qwen4_rows", "dense_gemv_bf16_rows").ok();
        self.serial_draft = Some(SerialDraft {
            head,
            rows,
            lm_head_nvfp4,
            rows_gemv,
        });
    }

    /// LM head over the `n` rows of a verify step exactly as the decode
    /// step's LM head computes each row, when that one is the plain BF16
    /// GEMV. False: not applicable, the caller runs its own LM head.
    pub(super) fn serial_rows_lm_head(
        &self,
        normed: DevicePtr,
        n: usize,
        stream: u64,
    ) -> Result<bool> {
        let Some(kernel) = self.serial_draft.as_ref().and_then(|d| d.rows_gemv) else {
            return Ok(false);
        };
        let bf16_head = self.lm_head_nvfp4.is_none()
            && self.lm_head_fp8.is_none()
            && !self.use_fp32_logits
            && self.logit_softcap_kernel.0 == 0;
        if !bf16_head || n > SERIAL_VERIFY_ROWS {
            return Ok(false);
        }
        let (v, h) = (
            self.config.vocab_size as u32,
            self.config.hidden_size as u32,
        );
        spark_runtime::kernel_args::KernelLaunch::new(self.gpu.as_ref(), kernel)
            .grid([v.div_ceil(4), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(normed)
            .arg_ptr(self.lm_head_weight.weight)
            .arg_ptr(self.buffers.logits())
            .arg_u32(v)
            .arg_u32(h)
            .arg_u32(n as u32)
            .launch(stream)?;
        Ok(true)
    }

    pub(crate) fn has_serial_draft(&self) -> bool {
        self.serial_draft.is_some()
    }

    /// Points every GDN layer state of `seq` at the per-row slots (`on`) or
    /// takes the slots away again. Row `t`'s slot of a layer holds its state
    /// and convolution slot after row `t` (layout: row, then GDN layer, then
    /// state and convolution).
    fn set_row_slots(&self, seq: &mut SequenceState, on: bool) -> Result<()> {
        let d = self.serial_draft.as_ref().context("no draft head")?;
        let (hb, cb) = (
            self.config.ssm_h_state_bytes(),
            self.config.ssm_conv_state_bytes(),
        );
        let per_row = recurrent_state_bytes(&self.config);
        let mut at = 0usize;
        for state in seq.layer_states.iter_mut() {
            let Some(ssm) = state.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            ssm.h_state_intermediates.clear();
            ssm.conv_state_intermediates.clear();
            if on {
                for row in 0..SERIAL_VERIFY_ROWS {
                    let base = d.rows.offset(row * per_row + at);
                    ssm.h_state_intermediates.push(base);
                    ssm.conv_state_intermediates.push(base.offset(hb));
                }
            }
            at += hb + cb;
        }
        Ok(())
    }

    /// Makes row `row`'s slots the live recurrent state of `seq`.
    fn take_row_state(&self, seq: &SequenceState, row: usize) -> Result<()> {
        let d = self.serial_draft.as_ref().context("no draft head")?;
        let (hb, cb) = (
            self.config.ssm_h_state_bytes(),
            self.config.ssm_conv_state_bytes(),
        );
        let base = d.rows.offset(row * recurrent_state_bytes(&self.config));
        let stream = self.gpu.default_stream();
        let mut at = 0usize;
        for state in &seq.layer_states {
            let Some(ssm) = state.as_any().downcast_ref::<SsmLayerState>() else {
                continue;
            };
            self.gpu
                .copy_d2d_async(base.offset(at), ssm.h_state, hb, stream)?;
            self.gpu
                .copy_d2d_async(base.offset(at + hb), ssm.conv_state, cb, stream)?;
            at += hb + cb;
        }
        Ok(())
    }

    /// Hands `tokens.len()` rows the target just processed (positions
    /// `first_pos..`, their streams at `rows`, FP32 `[n, hc, H]`) to the draft
    /// head. Pair `j` = (streams before row `j`, token of row `j`) at
    /// position `first_pos + j - 1`; the streams before row 0 are the
    /// sequence's carry, so pair 0 is left out when the carry is not the row
    /// right before. The last row becomes the new carry.
    pub(super) fn feed_draft_rows(
        &self,
        seq: &mut SequenceState,
        rows: DevicePtr,
        first_pos: usize,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        stream: u64,
    ) -> Result<()> {
        let (Some(d), Some((carry, carry_pos))) = (self.serial_draft.as_ref(), carry_of(seq))
        else {
            return Ok(());
        };
        let (head, n) = (&d.head, tokens.len());
        if n == 0 {
            return Ok(());
        }
        if n > head.max_rows() {
            bail!("{n} rows exceed the draft head's {}", head.max_rows());
        }
        let (rb, h) = (head.row_bytes(), self.config.hidden_size);
        let (skip, pairs, p0) = pair_plan(first_pos, n, carry_pos);
        if pairs > 0 {
            let ps = head.pair_streams();
            if skip == 0 {
                self.gpu.copy_d2d_async(carry, ps, rb, stream)?;
            }
            if n > 1 {
                let dst = ps.offset((1 - skip) * rb);
                self.gpu.copy_d2d_async(rows, dst, (n - 1) * rb, stream)?;
            }
        }
        // The last row becomes the carry now: for prefill and verify rows
        // `rows` is the family's shared prefill buffer, which the head's
        // layer overwrites below.
        self.gpu
            .copy_d2d_async(rows.offset((n - 1) * rb), carry, rb, stream)?;
        if pairs > 0 {
            for (j, &token) in tokens.iter().enumerate().skip(skip) {
                self.embed(
                    token,
                    head.pair_embeddings().offset((j - skip) * h * 2),
                    stream,
                )?;
            }
            head.prepare(
                &self.serial_ctx(None),
                pairs as u32,
                head.prefill_streams(),
                stream,
            )?;
            let meta = self.upload_rows_meta(seq, p0, pairs, kv.block_size(), stream)?;
            let ctx = self.serial_ctx(Some(meta));
            head.layer().prefill(
                self.buffers.hidden_states(),
                self.buffers.residual(),
                pairs,
                &mut EmptyLayerState,
                kv,
                p0,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                0,
                &ctx,
                stream,
            )?;
        }
        set_carry_pos(seq, first_pos + n - 1);
        Ok(())
    }

    /// After a decode step: the step's row goes to the draft head.
    pub(super) fn feed_draft_after_decode(&self, seq: &mut SequenceState) -> Result<()> {
        if self.serial_draft.is_none() || seq.seq_len == 0 {
            return Ok(());
        }
        let token = *seq
            .tokens
            .last()
            .context("decoded sequence has no tokens")?;
        let stream = self.gpu.default_stream();
        let mut kv = self.kv_cache.lock();
        let pos = seq.seq_len - 1;
        self.feed_draft_rows(
            seq,
            self.buffers.hc_streams(),
            pos,
            &[token],
            &mut kv,
            stream,
        )
    }

    /// Verify step: backs the recurrent state up, then runs `tokens` (the
    /// last token and the drafts) as one chunk with logits for every row
    /// (BF16 `[n, vocab]` in the logits buffer). Returns each row's argmax.
    pub(super) fn serial_verify(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
    ) -> Result<Vec<u32>> {
        if tokens.is_empty() || tokens.len() > SERIAL_VERIFY_ROWS {
            bail!(
                "verify of {} tokens (at most {SERIAL_VERIFY_ROWS})",
                tokens.len()
            );
        }
        self.set_row_slots(seq, true)?;
        let run = self.prefill_rows(tokens, seq, RowLogits::All, false, None);
        self.set_row_slots(seq, false)?;
        run?;
        let stream = self.gpu.default_stream();
        self.argmax_batch(self.buffers.logits(), tokens.len(), stream)
    }

    /// After a verify step. The scheduler has cut the sequence to the
    /// accepted tokens: the last `accepted` of `seq.tokens`, out of the
    /// `verified` the step ran. The accepted rows go to the draft head; when
    /// a draft was rejected, the per-row slot of the last accepted token
    /// becomes the live recurrent state.
    pub(super) fn serial_commit(
        &self,
        seq: &mut SequenceState,
        accepted: usize,
        verified: usize,
    ) -> Result<()> {
        let d = self.serial_draft.as_ref().context("no draft head")?;
        if accepted == 0 || accepted > verified || accepted > seq.seq_len {
            bail!("commit of {accepted} accepted out of {verified} verified tokens");
        }
        let start = seq.seq_len - accepted;
        let tokens = seq.tokens[start..].to_vec();
        if accepted < verified {
            self.take_row_state(seq, accepted - 1)?;
        }
        let stream = self.gpu.default_stream();
        let rows = d.head.prefill_streams();
        let mut kv = self.kv_cache.lock();
        self.feed_draft_rows(seq, rows, start, &tokens, &mut kv, stream)
    }

    /// Metadata of one decode position (the decode step's layout).
    fn upload_decode_meta(
        &self,
        seq: &SequenceState,
        pos: usize,
        bs: usize,
        stream: u64,
    ) -> Result<AttnMetadataDev> {
        let base = self.buffers.scratch().offset(DECODE_BLOCK_TABLE_AT - 256);
        let block = seq
            .physical_block_for(pos / bs)
            .unwrap_or(self.dummy_kv_block);
        let slot = block as i64 * bs as i64 + (pos % bs) as i64;
        let mut head = Vec::with_capacity(20);
        head.extend((pos as u32).to_le_bytes());
        head.resize(8, 0);
        head.extend(slot.to_le_bytes());
        head.extend(((pos + 1) as i32).to_le_bytes());
        self.gpu.copy_h2d_async(&head, base, stream)?;
        let table: Vec<u8> = seq
            .block_table
            .iter()
            .flat_map(|&b| (b as i32).to_le_bytes())
            .collect();
        self.gpu.copy_h2d_async(&table, base.offset(256), stream)?;
        Ok(AttnMetadataDev {
            positions: base,
            positions_h: base,
            positions_w: base,
            slot: base.offset(8),
            seq_len: base.offset(16),
            block_table: base.offset(256),
            max_blocks_per_seq: seq.block_table.len() as u32,
            num_seqs: 1,
        })
    }

    /// Up to `num_drafts` greedy drafts after `token` (the sampled, not yet
    /// processed token at position `seq.seq_len`). Empty when the head has
    /// not seen the row before it.
    pub(super) fn serial_propose(
        &self,
        token: u32,
        num_drafts: usize,
        seq: &mut SequenceState,
    ) -> Result<Vec<u32>> {
        let d = self.serial_draft.as_ref().context("no draft head")?;
        let Some((carry, carry_pos)) = carry_of(seq) else {
            return Ok(Vec::new());
        };
        if num_drafts == 0 || seq.seq_len == 0 || carry_pos != Some(seq.seq_len - 1) {
            return Ok(Vec::new());
        }
        let (head, stream, t) = (&d.head, self.gpu.default_stream(), seq.seq_len - 1);
        let (streams, hidden) = (self.buffers.hc_streams(), self.buffers.hidden_states());
        let mut kv = self.kv_cache.lock();
        let bs = kv.block_size();
        ensure_blocks_through_decode(
            seq,
            (t + num_drafts - 1) / bs,
            &mut kv,
            self.prefix_cache.as_ref(),
            self.gpu.as_ref(),
            stream,
        )?;
        let mut drafts = Vec::with_capacity(num_drafts);
        let mut prev = token;
        for j in 0..num_drafts {
            let pos = t + j;
            // Step 1 starts from the target's streams, later steps from the
            // head's own (left in the decode streams buffer by its layer).
            let src = if j == 0 { carry } else { streams };
            self.gpu
                .copy_d2d_async(src, head.pair_streams(), head.row_bytes(), stream)?;
            self.embed(prev, head.pair_embeddings(), stream)?;
            head.prepare(&self.serial_ctx(None), 1, streams, stream)?;
            let meta = self.upload_decode_meta(seq, pos, bs, stream)?;
            let ctx = self.serial_ctx(Some(meta));
            head.layer().decode(
                hidden,
                self.buffers.residual(),
                &mut EmptyLayerState,
                &mut kv,
                pos,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                &ctx,
                stream,
            )?;
            // The family has no final norm (pass-through kernel), as in the
            // target's own LM-head path.
            let normed = self.buffers.norm_output();
            ops::rms_norm(
                self.gpu.as_ref(),
                self.rms_norm_kernel,
                hidden,
                &self.final_norm,
                normed,
                1,
                self.config.hidden_size as u32,
                self.config.rms_norm_eps as f32,
                stream,
            )?;
            let logits = match &d.lm_head_nvfp4 {
                Some(q) => {
                    let (v, h) = (self.config.vocab_size, self.config.hidden_size);
                    let out = self.buffers.logits();
                    let k = self.w4a16_gemv_kernel;
                    ops::w4a16_gemv(
                        self.gpu.as_ref(),
                        k,
                        normed,
                        q,
                        out,
                        v as u32,
                        h as u32,
                        stream,
                    )?;
                    out
                }
                None => self.lm_head(normed, stream)?,
            };
            prev = self.argmax_on_device(logits, stream)?;
            drafts.push(prev);
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::pair_plan;

    #[test]
    fn rows_pair_with_the_carry_when_it_is_the_row_before() {
        // Decode step at 10 after row 9: one pair (row 9's streams, token 10)
        // at position 9.
        assert_eq!(pair_plan(10, 1, Some(9)), (0, 1, 9));
        // Verify rows 10..14 after row 9: four pairs from position 9.
        assert_eq!(pair_plan(10, 4, Some(9)), (0, 4, 9));
    }

    #[test]
    fn the_first_row_is_left_out_without_its_predecessor() {
        // Prompt start: nothing before row 0.
        assert_eq!(pair_plan(0, 512, None), (1, 511, 0));
        // A gap (the carry is older): rows pair among themselves only.
        assert_eq!(pair_plan(20, 3, Some(17)), (1, 2, 20));
        // A single row without its predecessor makes no pair.
        assert_eq!(pair_plan(0, 1, None), (1, 0, 0));
    }
}
