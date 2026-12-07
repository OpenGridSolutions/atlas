// SPDX-License-Identifier: AGPL-3.0-only

//! Support for model families that advance their per-sequence state
//! themselves (`ModelWeightLoader::token_serial`): layers with a decode step
//! and, optionally, a plain chunk prefill.
//!
//! Such a model runs a prompt through `decode` token by token, or — when the
//! family declares a chunk size — through the layers' `prefill` in chunks of
//! one sequence. It serves a batch sequence by sequence and never looks up
//! the prefix cache: the state is only ever advanced in prompt order, so no
//! path can leave it out of step with the KV cache.

use anyhow::{Result, bail};
use spark_runtime::gpu::{DevicePtr, KernelHandle};

use super::block_mgmt::ensure_blocks_through_prefill;
use super::types::TransformerModel;
use crate::layer::{AttnMetadataDev, DecodePrep, ForwardContext};
use crate::layers::ops;
use crate::traits::{Model, PrefillSlice, SequenceState};

/// Offset of the block table in the arena scratch (as in the decode step).
pub(super) const DECODE_BLOCK_TABLE_AT: usize = 32768 + 256;

/// The rows of a prefill chunk the LM head runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RowLogits {
    None,
    Last,
    /// Every row, into consecutive rows of the logits buffer (verify).
    All,
}

impl TransformerModel {
    /// Installs what the weight loader declares about its model family: the
    /// token-serial mode, the largest prefill chunk its layers take (1 = the
    /// layers only decode) and the kernel that stands in for the final norm.
    pub fn set_family_traits(
        &mut self,
        token_serial: bool,
        serial_prefill_rows: usize,
        final_norm_kernel: KernelHandle,
    ) {
        self.token_serial = token_serial;
        self.serial_prefill_rows = serial_prefill_rows;
        self.rms_norm_kernel = final_norm_kernel;
    }

    /// Runs every layer's host-side preparation for processing `tokens` next.
    fn prepare_layers(
        &self,
        seq: &SequenceState,
        tokens: &[u32],
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        self.prepare_layers_at(seq, tokens, prefill, 0, stream)
    }

    /// [`Self::prepare_layers`] for tokens that take the chunk's rows from
    /// `row` on (a chunk whose rows belong to different sequences).
    pub(super) fn prepare_layers_at(
        &self,
        seq: &SequenceState,
        tokens: &[u32],
        prefill: bool,
        row: usize,
        stream: u64,
    ) -> Result<()> {
        let prep = DecodePrep {
            history: &seq.tokens,
            tokens,
            prefill,
            row,
            gpu: self.gpu.as_ref(),
            stream,
        };
        for layer in &self.layers {
            layer.prepare_decode(&prep)?;
        }
        Ok(())
    }

    /// Context of a token-serial forward pass with the given metadata.
    pub(super) fn serial_ctx(&self, meta: Option<AttnMetadataDev>) -> ForwardContext<'_> {
        ForwardContext {
            buffers: &self.buffers,
            gpu: self.gpu.as_ref(),
            config: &self.config,
            attn_metadata: meta,
            profile: self.profile,
            comm: self.comm_ref(),
            graph_capture: false,
            gdn_exact_replay: false,
            token_ids: None,
        }
    }

    /// Uploads the metadata of `n` consecutive positions from `start`:
    /// positions u32[n] at the scratch start, KV slots i64[n] behind them
    /// (on an 8-byte boundary), the block table where the decode step keeps
    /// it. Blocks must be allocated through `start + n - 1`.
    pub(super) fn upload_rows_meta(
        &self,
        seq: &SequenceState,
        start: usize,
        n: usize,
        bs: usize,
        stream: u64,
    ) -> Result<AttnMetadataDev> {
        let (slot_at, table_at) = ((n * 4).next_multiple_of(8), DECODE_BLOCK_TABLE_AT);
        if n > self.buffers.max_batch_tokens() || slot_at + n * 8 > table_at {
            bail!("prefill chunk of {n} tokens exceeds the buffers");
        }
        let scratch = self.buffers.scratch();
        let mut meta = Vec::with_capacity(n * 12);
        meta.extend((start..start + n).flat_map(|p| (p as u32).to_le_bytes()));
        meta.resize(slot_at, 0);
        for p in start..start + n {
            let block = seq
                .physical_block_for(p / bs)
                .unwrap_or(self.dummy_kv_block);
            let slot = block as i64 * bs as i64 + (p % bs) as i64;
            meta.extend(slot.to_le_bytes());
        }
        self.gpu.copy_h2d_async(&meta, scratch, stream)?;
        let table: Vec<u8> = seq
            .block_table
            .iter()
            .flat_map(|&b| (b as i32).to_le_bytes())
            .collect();
        self.gpu
            .copy_h2d_async(&table, scratch.offset(table_at), stream)?;
        Ok(AttnMetadataDev {
            positions: scratch,
            positions_h: scratch,
            positions_w: scratch,
            slot: scratch.offset(slot_at),
            seq_len: scratch,
            block_table: scratch.offset(table_at),
            max_blocks_per_seq: seq.block_table.len() as u32,
            num_seqs: 1,
        })
    }

    /// Runs every layer's host-side preparation for decoding `token` next.
    pub(crate) fn prepare_layers_for_decode(
        &self,
        seq: &SequenceState,
        token: u32,
        stream: u64,
    ) -> Result<()> {
        self.prepare_layers(seq, &[token], false, stream)
    }

    /// Appends `tokens` to the sequence through the layers' `prefill` in one
    /// chunk; `logits` selects the rows the LM head runs on. With
    /// `feed_draft` the rows also go to the draft head (`serial_spec`).
    /// `image_rows_before`: for prompt chunks, the image placeholders of the
    /// prompt before this chunk (their rows are taken); `None` for generated
    /// tokens, whose placeholders are never replaced.
    pub(super) fn prefill_rows(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        logits: RowLogits,
        feed_draft: bool,
        image_rows_before: Option<usize>,
    ) -> Result<()> {
        // The stream decode uses, so chunks and decode steps stay in order.
        let stream = self.gpu.default_stream();
        let (gpu, n, start) = (self.gpu.as_ref(), tokens.len(), seq.seq_len);
        let h = self.config.hidden_size;
        let hidden = self.buffers.hidden_states();
        // Host work first (n-gram table rows from disk): it overlaps the GPU
        // work still queued for the previous chunk. Every upload below from
        // pageable memory waits for that work to finish.
        self.prepare_layers(seq, tokens, true, stream)?;
        let mut kv_cache = self.kv_cache.lock();
        let bs = kv_cache.block_size();
        ensure_blocks_through_prefill(
            seq,
            (start + n - 1) / bs,
            &mut kv_cache,
            self.prefix_cache.as_ref(),
            gpu,
            stream,
        )?;

        let meta = self.upload_rows_meta(seq, start, n, bs, stream)?;
        for (i, &token) in tokens.iter().enumerate() {
            self.embed(token, hidden.offset(i * h * 2), stream)?;
        }
        if let Some(before) = image_rows_before {
            self.overlay_image_rows(tokens, before, hidden, stream)?;
        }
        let ctx = self.serial_ctx(Some(meta));
        for (i, layer) in self.layers.iter().enumerate() {
            layer.prefill(
                hidden,
                self.buffers.residual(),
                n,
                seq.layer_states[i].as_mut(),
                &mut kv_cache,
                start,
                &mut seq.block_table,
                &mut seq.disk_block_ids,
                &mut seq.disk_last_offloaded_per_layer,
                0,
                &ctx,
                stream,
            )?;
        }
        self.rows_logits(n, logits, stream)?;
        if feed_draft && let Some(d) = &self.serial_draft {
            let rows = d.head.prefill_streams();
            self.feed_draft_rows(seq, rows, start, tokens, &mut kv_cache, stream)?;
        }
        seq.tokens.extend_from_slice(tokens);
        seq.seq_len += n;
        Ok(())
    }

    /// Final norm and LM head over the rows `logits` selects of an
    /// `n`-row chunk whose final hidden states the layers left in the
    /// hidden buffer.
    pub(super) fn rows_logits(&self, n: usize, logits: RowLogits, stream: u64) -> Result<()> {
        let (gpu, h) = (self.gpu.as_ref(), self.config.hidden_size);
        let hidden = self.buffers.hidden_states();
        let normed = self.buffers.norm_output();
        let (first, rows) = match logits {
            RowLogits::None => (0, 0),
            RowLogits::Last => (n - 1, 1),
            RowLogits::All => (0, n),
        };
        if rows > 0 {
            ops::rms_norm(
                gpu,
                self.rms_norm_kernel,
                hidden.offset(first * h * 2),
                &self.final_norm,
                normed,
                rows as u32,
                h as u32,
                self.config.rms_norm_eps as f32,
                stream,
            )?;
        }
        match logits {
            RowLogits::None => {}
            RowLogits::Last => {
                self.lm_head(normed, stream)?;
            }
            RowLogits::All => {
                if !self.serial_rows_lm_head(normed, n, stream)? {
                    self.lm_head_batched(normed, n as u32, self.buffers.logits(), stream)?;
                }
            }
        }
        Ok(())
    }

    /// Replaces the embeddings of the chunk's image placeholder tokens by
    /// the vision tower's rows (unscaled; the layers copy them into every
    /// residual stream as they do token embeddings). The k-th placeholder
    /// of the prompt takes row `vision_row_base + k`, `before` placeholders
    /// precede the chunk, so an image may span chunks.
    fn overlay_image_rows(
        &self,
        tokens: &[u32],
        before: usize,
        hidden: spark_runtime::gpu::DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let Some(pad) = self.image_pad_id() else {
            return Ok(());
        };
        let Some(ve) = &self.vision_encoder else {
            return Ok(());
        };
        if !tokens.contains(&pad) {
            return Ok(());
        }
        let encoded = *self.vision_embed_patches.lock();
        let base = *self.vision_row_base.lock();
        let h = self.config.hidden_size;
        anyhow::ensure!(
            ve.out_hidden_size == h,
            "vision rows of width {} for hidden size {h}",
            ve.out_hidden_size
        );
        let mut row = before;
        for (i, _) in tokens.iter().enumerate().filter(|(_, t)| **t == pad) {
            anyhow::ensure!(
                row < encoded,
                "image placeholder {row} of the prompt, but {encoded} image rows encoded"
            );
            self.gpu.copy_d2d_async(
                ve.buf_out.offset((base + row) * h * 2),
                hidden.offset(i * h * 2),
                h * 2,
                stream,
            )?;
            row += 1;
        }
        Ok(())
    }

    /// The image placeholder token, when the model has a vision tower.
    fn image_pad_id(&self) -> Option<u32> {
        self.vision_encoder.as_ref()?;
        let pad = self.config.vision.as_ref()?.image_pad_token_id;
        (pad != 0).then_some(pad)
    }

    /// Prefill of `tokens[start..start + len]` in prompt order; `tokens` is
    /// the whole prompt. Returns the logits of the last token processed.
    pub(crate) fn prefill_token_serial(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        start: usize,
        len: usize,
        _stream: u64,
    ) -> Result<DevicePtr> {
        // Everything here runs on the backend's own stream, whatever stream
        // the caller names: the chunks do (`prefill_rows`, `decode`), so the
        // state restore and the checkpoints must be ordered on it too.
        let stream = self.gpu.default_stream();
        // Tokens before `resume` come from the prefix cache (`serial_resume`).
        let resume = self.serial_resume(tokens, seq, start, stream)?;
        let bs = self.kv_cache.lock().block_size();
        // Last block boundary before the prompt's final token: a state
        // checkpoint there serves the next request with this prompt.
        let tail = (tokens.len().saturating_sub(1) / bs) * bs;
        let rows = self.serial_prefill_rows;
        let pad = self.image_pad_id();
        let is_pad = |t: &u32| Some(*t) == pad;
        let (mut at, end) = (start.max(resume), start + len);
        let mut image_rows = tokens[..at.min(tokens.len())]
            .iter()
            .filter(|t| is_pad(t))
            .count();
        while at < end {
            // Chunks end at multiples of `rows` (block-aligned) and at the
            // tail boundary, where checkpoints are taken.
            let mut stop = end.min((at / rows + 1) * rows);
            if at < tail {
                stop = stop.min(tail);
            }
            let n = stop - at;
            let chunk = &tokens[at..at + n];
            // A lone image placeholder needs the chunk path (decode embeds
            // the token itself).
            if n == 1 && !is_pad(&chunk[0]) {
                self.decode(tokens[at], seq, stream)?;
            } else {
                let logits = if at + n == end {
                    RowLogits::Last
                } else {
                    RowLogits::None
                };
                self.prefill_rows(chunk, seq, logits, true, Some(image_rows))?;
            }
            image_rows += chunk.iter().filter(|t| is_pad(t)).count();
            seq.kv_valid_tokens = seq.kv_valid_tokens.max(at + n);
            self.serial_checkpoint(tokens, seq, at, n, stream)?;
            at += n;
        }
        seq.kv_valid_tokens = seq.kv_valid_tokens.max(start + len);
        if end == tokens.len() {
            self.serial_cache_prompt(tokens, seq);
        }
        Ok(self.decode_logits_ptr())
    }

    /// The mixed step (decode batch + prefill chunks). Token-serial models
    /// stage both kinds of logits in the same rows of the logits buffer
    /// (row 0 up), so running them one after the other let the second
    /// overwrite the first: a running session drew its next token from a
    /// joining session's prefill logits, and the two traded tokens for a
    /// few steps. Here the prefill runs first and its rows are kept on the
    /// host; the decode batch then fills rows `0..n_decode` and the prefill
    /// rows follow at `n_decode..`. Other models keep the default.
    pub(super) fn mixed_forward_batch_dispatch(
        &self,
        decode_tokens: &[u32],
        decode_seqs: &mut [&mut SequenceState],
        prefill_streams: &mut [PrefillSlice<'_>],
        stream: u64,
    ) -> Result<crate::traits::MixedBatchResult> {
        if !self.token_serial {
            return crate::traits::mixed_forward_batch_serial(
                self,
                decode_tokens,
                decode_seqs,
                prefill_streams,
                stream,
            );
        }
        // Decode and prefill run on the backend's own stream whatever the
        // caller names; the staging copies must wait on that stream.
        let stream = self.gpu.default_stream();
        let (nd, np) = (decode_tokens.len(), prefill_streams.len());
        let logits = self.decode_logits_ptr();
        let elem = if self.decode_logits_fp32() { 4 } else { 2 };
        let row_bytes = self.config.vocab_size * elem;
        let rows = self.buffers.max_batch_tokens().min(32);
        if nd + np > rows {
            bail!("{nd} decode and {np} prefill rows exceed the {rows} logits rows");
        }
        // Rows 0..np, already synchronised by the token-serial prefill.
        let prefill = self.prefill_batch_chunk(prefill_streams, stream)?;
        let mut kept = vec![0u8; np * row_bytes];
        for (i, p) in prefill.iter().enumerate() {
            self.gpu.copy_d2h_on_stream(
                *p,
                &mut kept[i * row_bytes..(i + 1) * row_bytes],
                stream,
            )?;
        }
        let decode_logits = if nd > 0 {
            self.decode_batch(decode_tokens, decode_seqs, stream)?
        } else {
            DevicePtr::NULL
        };
        let first = logits.offset(nd * row_bytes);
        self.gpu.copy_h2d_async(&kept, first, stream)?;
        self.gpu.synchronize(stream)?;
        Ok(crate::traits::MixedBatchResult {
            decode_logits,
            prefill_logits: (0..np).map(|i| first.offset(i * row_bytes)).collect(),
        })
    }

    /// Token-serial stand-in for the batched prefill: one stream after the
    /// other. Every stream gets its own logits row, because the caller
    /// samples only after all streams have run.
    pub(crate) fn prefill_batch_token_serial(
        &self,
        streams: &mut [PrefillSlice<'_>],
        _stream: u64,
    ) -> Result<Vec<DevicePtr>> {
        use std::sync::atomic::Ordering;
        // The chunks run on the backend's own stream; wait on that one.
        let stream = self.gpu.default_stream();
        let n = streams.len();
        let logits = self.decode_logits_ptr();
        let elem = if self.decode_logits_fp32() { 4 } else { 2 };
        let row_bytes = self.config.vocab_size * elem;
        let rows = self.buffers.max_batch_tokens().min(32);
        if n > rows {
            bail!("{n} concurrent prefills exceed the {rows} logits rows");
        }
        // As in the per-sequence decode fallback: no graph capture while
        // several state slots take turns on one stream.
        let prev_suppress = self.suppress_graphs.swap(n > 1, Ordering::Relaxed);
        let result = (|| -> Result<()> {
            let mut staged = vec![0u8; n * row_bytes];
            for (i, s) in streams.iter_mut().enumerate() {
                self.prefill_token_serial(
                    s.prompt_tokens,
                    s.seq,
                    s.chunk_start,
                    s.chunk_len,
                    stream,
                )?;
                self.gpu.copy_d2h_on_stream(
                    logits,
                    &mut staged[i * row_bytes..(i + 1) * row_bytes],
                    stream,
                )?;
            }
            self.gpu.copy_h2d_async(&staged, logits, stream)?;
            self.gpu.synchronize(stream)
        })();
        self.suppress_graphs.store(prev_suppress, Ordering::Relaxed);
        result?;
        Ok((0..n).map(|i| logits.offset(i * row_bytes)).collect())
    }
}
