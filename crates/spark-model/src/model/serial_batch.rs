// SPDX-License-Identifier: AGPL-3.0-only

//! Joint decode step for token-serial families (qwen4_exp): the next token
//! of up to [`SERIAL_VERIFY_ROWS`] sequences as the rows of one pass.
//!
//! One after the other, every sequence's decode step reads all the weights
//! again, so the step time grows with the number of sessions (Qwen4 on
//! GB10: 45.5 / 88.6 / 174.4 ms for 1 / 2 / 4). The family's few-row chunk
//! path (built for the speculative verify step) reads every weight once for
//! all rows and computes each row exactly as a decode step does; here its
//! rows belong to different sequences. What is per sequence — recurrent
//! state, n-gram history, KV slot, block table, position — is addressed row
//! by row (`TransformerLayer::decode_multi_seq`).

use anyhow::{Result, bail};
use spark_runtime::gpu::DevicePtr;

use super::block_mgmt::ensure_blocks_through_decode;
use super::token_serial::{DECODE_BLOCK_TABLE_AT, RowLogits};
use super::types::TransformerModel;
use crate::layer::{AttnMetadataDev, LayerState};
use crate::serial_draft::SERIAL_VERIFY_ROWS;
use crate::traits::SequenceState;

/// Row of the draft head's pair staging the step's rows are parked at while
/// the head takes them over sequence by sequence (it stages one pair at
/// row 0 and overwrites the family's shared row buffer).
const DRAFT_PARK_ROW: usize = 8;

impl TransformerModel {
    /// Whether a decode batch of `n` sequences runs as one joint step.
    pub(super) fn serial_batch_fits(&self, n: usize) -> bool {
        self.token_serial
            && self.serial_prefill_rows > 1
            && (2..=SERIAL_VERIFY_ROWS).contains(&n)
            && !self.use_fp32_logits
    }

    /// Positions (u32 `[n]`), KV slots (i64 `[n]`) and block tables (i32
    /// `[n, max_blocks]`) of the sequences' next tokens.
    fn upload_seqs_meta(
        &self,
        seqs: &[&mut SequenceState],
        bs: usize,
        stream: u64,
    ) -> Result<AttnMetadataDev> {
        let n = seqs.len();
        let (slot_at, table_at) = ((n * 4).next_multiple_of(8), DECODE_BLOCK_TABLE_AT);
        let max_blocks = seqs.iter().map(|s| s.block_table.len()).max().unwrap_or(0);
        if table_at + n * max_blocks * 4 > self.buffers.scratch_bytes() {
            bail!("block tables of {n} sequences ({max_blocks} blocks) exceed the scratch");
        }
        let scratch = self.buffers.scratch();
        let mut meta = Vec::with_capacity(slot_at + n * 8);
        meta.extend(seqs.iter().flat_map(|s| (s.seq_len as u32).to_le_bytes()));
        meta.resize(slot_at, 0);
        for seq in seqs {
            let block = seq
                .physical_block_for(seq.seq_len / bs)
                .unwrap_or(self.dummy_kv_block);
            let slot = block as i64 * bs as i64 + (seq.seq_len % bs) as i64;
            meta.extend(slot.to_le_bytes());
        }
        self.gpu.copy_h2d_async(&meta, scratch, stream)?;
        let mut tables = Vec::with_capacity(n * max_blocks * 4);
        for seq in seqs {
            let pad = max_blocks - seq.block_table.len();
            let blocks = seq.block_table.iter().copied();
            let padded = blocks.chain(std::iter::repeat_n(self.dummy_kv_block, pad));
            tables.extend(padded.flat_map(|b| (b as i32).to_le_bytes()));
        }
        self.gpu
            .copy_h2d_async(&tables, scratch.offset(table_at), stream)?;
        Ok(AttnMetadataDev {
            positions: scratch,
            positions_h: scratch,
            positions_w: scratch,
            slot: scratch.offset(slot_at),
            seq_len: scratch,
            block_table: scratch.offset(table_at),
            max_blocks_per_seq: max_blocks as u32,
            num_seqs: n as u32,
        })
    }

    /// Decodes `tokens[i]` for `seqs[i]`, all in one pass. Returns the
    /// logits, BF16 `[n, vocab]`, row `i` for sequence `i`.
    pub(super) fn serial_decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
    ) -> Result<DevicePtr> {
        let n = tokens.len();
        if !self.serial_batch_fits(n) || seqs.len() != n {
            bail!(
                "joint decode step of {n} tokens for {} sequences",
                seqs.len()
            );
        }
        // The stream the single decode step and the chunks use.
        let stream = self.gpu.default_stream();
        let (gpu, h) = (self.gpu.as_ref(), self.config.hidden_size);
        let hidden = self.buffers.hidden_states();
        // Host work first (n-gram table rows), sequence by sequence into
        // the rows of the chunk staging.
        for (i, seq) in seqs.iter().enumerate() {
            self.prepare_layers_at(seq, &tokens[i..=i], true, i, stream)?;
        }
        let mut kv = self.kv_cache.lock();
        let bs = kv.block_size();
        for seq in seqs.iter_mut() {
            let block = seq.seq_len / bs;
            let cache = self.prefix_cache.as_ref();
            ensure_blocks_through_decode(seq, block, &mut kv, cache, gpu, stream)?;
        }
        let meta = self.upload_seqs_meta(seqs, bs, stream)?;
        for (i, &token) in tokens.iter().enumerate() {
            self.embed(token, hidden.offset(i * h * 2), stream)?;
        }
        let ctx = self.serial_ctx(Some(meta));
        let seq_lens: Vec<usize> = seqs.iter().map(|s| s.seq_len).collect();
        for (l, layer) in self.layers.iter().enumerate() {
            let mut states: Vec<&mut (dyn LayerState + 'static)> = seqs
                .iter_mut()
                .map(|s| s.layer_states[l].as_mut())
                .collect();
            layer.decode_multi_seq(
                hidden,
                self.buffers.residual(),
                n,
                &mut states,
                &mut kv,
                &seq_lens,
                &[],
                &ctx,
                stream,
            )?;
        }
        self.rows_logits(n, RowLogits::All, stream)?;
        for (seq, &token) in seqs.iter_mut().zip(tokens) {
            seq.tokens.push(token);
            seq.seq_len += 1;
        }
        // Every row goes to the draft head, as after a single decode step
        // (`feed_draft_after_decode`), so a session that is alone again
        // later drafts from a complete history.
        if let Some(d) = &self.serial_draft {
            let (rows, rb) = (d.head.prefill_streams(), d.head.row_bytes());
            if d.head.max_rows() < DRAFT_PARK_ROW + n {
                bail!("draft head staging too small to park {n} rows");
            }
            let park = d.head.pair_streams().offset(DRAFT_PARK_ROW * rb);
            gpu.copy_d2d_async(rows, park, n * rb, stream)?;
            for (i, seq) in seqs.iter_mut().enumerate() {
                let pos = seq.seq_len - 1;
                let row = park.offset(i * rb);
                self.feed_draft_rows(seq, row, pos, &tokens[i..=i], &mut kv, stream)?;
            }
        }
        Ok(self.buffers.logits())
    }
}
