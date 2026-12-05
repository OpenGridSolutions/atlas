// SPDX-License-Identifier: AGPL-3.0-only

//! Prefix reuse for token-serial families (qwen4_exp).
//!
//! Their per-sequence state is what the hybrid models have (recurrent state
//! and convolution history per linear layer, here with the n-gram history
//! behind it, in the sequence's state-pool slot) plus data in the KV blocks
//! (K/V, index keys, the draft head's layer). So the generic pieces serve
//! them: chained block keys, the prefix cache, and state snapshots
//! (`SsmSnapshotPool`). What differs is where a sequence may resume: only
//! at a BLOCK boundary. A block is a multiple of the index group (4
//! tokens), so no partial group's raw keys are needed there, and the
//! sequence owns every block it writes afterwards. Snapshots are therefore
//! taken at block boundaries only: at the end of every prefill chunk that
//! is block-aligned and at the last block boundary before the prompt's
//! final token; decode checkpoints only when a step ends on a boundary.

use anyhow::Result;

use super::types::TransformerModel;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Called for every prefill chunk; on the first (`start == 0`) looks the
    /// prompt up in the prefix cache and restores the deepest usable state.
    /// Returns the token position computation resumes at (0: nothing
    /// reused); `seq` then holds the tokens, blocks and state up to there.
    pub(super) fn serial_resume(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        start: usize,
        stream: u64,
    ) -> Result<usize> {
        if start != 0 {
            return Ok(seq.marconi_skip_to);
        }
        seq.cached_prefix_tokens = 0;
        seq.prompt_len = tokens.len();
        let mut kv = self.kv_cache.lock();
        let bs = kv.block_size();
        let (skip, _) =
            self.prefill_b_prefix_lookup(tokens, seq, 0, tokens.len(), &mut kv, stream)?;
        // Usable: on a block boundary and before the final token (whose
        // logits the prefill must compute).
        let keep = if skip.is_multiple_of(bs) && skip < tokens.len() {
            skip
        } else {
            0
        };
        if skip > 0 && keep == 0 {
            // The lookup restored a state the sequence cannot resume from.
            self.ssm_pool
                .zero_slot(seq.slot_idx, self.gpu.as_ref(), stream)?;
        }
        // Blocks behind the resume point are recomputed into blocks of the
        // sequence's own: hand the matched ones back.
        while seq.block_table.len() > keep / bs {
            if let Some(block) = seq.block_table.pop() {
                kv.dec_ref(block);
            }
        }
        seq.disk_block_ids.truncate(keep / bs);
        seq.marconi_skip_to = keep;
        seq.marconi_exact_snap = None;
        seq.cached_prefix_tokens = keep;
        seq.tokens.clear();
        seq.tokens.extend_from_slice(&tokens[..keep]);
        seq.seq_len = keep;
        seq.kv_valid_tokens = keep;
        if keep > 0 {
            tracing::info!(
                "Prefix reuse: resuming at token {keep} of {} ({} blocks from the cache)",
                tokens.len(),
                keep / bs
            );
        }
        Ok(keep)
    }

    /// State checkpoint after the chunk `[at, at + n)` when it ends on a
    /// block boundary (`prefill_b_save_checkpoint` decides which boundaries:
    /// here every chunk end, and the prompt's tail boundary).
    pub(super) fn serial_checkpoint(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        at: usize,
        n: usize,
        stream: u64,
    ) -> Result<()> {
        if !self.prefix_cache.is_active() {
            return Ok(());
        }
        let mut kv = self.kv_cache.lock();
        if !(at + n).is_multiple_of(kv.block_size()) {
            return Ok(());
        }
        self.prefill_b_save_checkpoint(tokens, seq, &mut kv, at, n, true, stream)
    }
}
