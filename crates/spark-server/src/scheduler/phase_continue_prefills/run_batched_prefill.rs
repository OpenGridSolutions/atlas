// SPDX-License-Identifier: AGPL-3.0-only

//! Q12 batched-prefill step: advance every prefilling stream by one chunk
//! in a single `model.prefill_batch_chunk` call. Records first-token sample
//! in `completed_indices` for any stream that just finished its last chunk.
//!
//! Phase 4a (default-impl wiring): the model's default `prefill_batch_chunk`
//! loops over single-stream `prefill_chunk`. No kernel batching yet — the
//! behavioural win is fairness (every stream advances per iteration vs the
//! FIFO `prefilling.first_mut()` starvation). Phase 2/3 replace the default
//! impl with batched kernel dispatch for true L2-amortised throughput.

use spark_model::traits::{Model, PrefillSlice};
use spark_runtime::gpu::DevicePtr;
use std::time::Instant;

use super::super::sample_first_token;
use super::super::types::PrefillInProgress;

/// One chunk length for every stream of a co-dispatched step, and whether it
/// is the last chunk of all of them; `None` when no common chunk is worth a
/// stacked forward. `remaining` is each stream's tokens still to prefill,
/// `budget` the tokens one step may process over all streams together.
///
/// Prompts of different lengths share a chunk as long as every stream keeps
/// at least one token for later: the last chunk samples the first token and
/// closes the sequence, which a stream cannot do in a step that is not its
/// last. The tails then run per stream.
pub(super) fn shared_chunk(remaining: &[usize], budget: usize) -> Option<(usize, bool)> {
    let n = remaining.len();
    let shortest = *remaining.iter().min()?;
    let longest = *remaining.iter().max()?;
    if n < 2 || shortest == 0 {
        return None;
    }
    let per_stream = budget / n;
    if shortest == longest && shortest <= per_stream {
        return Some((shortest, true));
    }
    let open = if shortest == longest {
        shortest
    } else {
        shortest - 1
    };
    // Intermediate chunks end on a GDN WY4 boundary (4 tokens).
    let chunk = (open.min(per_stream) / 4) * 4;
    (chunk >= MIN_SHARED_CHUNK).then_some((chunk, false))
}

/// Below this a shared chunk costs more in staging than it saves.
const MIN_SHARED_CHUNK: usize = 16;

pub(super) fn run_batched_prefill_step(
    model: &dyn Model,
    prefilling: &mut [PrefillInProgress],
    completed_indices: &mut Vec<(usize, Option<u32>)>,
    max_prefill_tokens: usize,
    prefill_stream: u64,
    prefill_event: u64,
) {
    // Per-chunk InnerQ finalize poll — see `phase_continue_prefills::poll_innerq`.
    super::poll_innerq();
    // Build per-stream chunk_len (capped at max_prefill_tokens) and
    // is_last_chunk flag, then construct PrefillSlice borrowing each
    // stream's prompt_tokens and seq.
    //
    // Capture per-stream chunk_len up-front so we can advance
    // `chunk_offset` after the model call (the slices borrow `&mut p.seq`
    // but not `&mut p.chunk_offset`, so post-call mutation is permitted
    // once the slices vec is dropped).
    let n = prefilling.len();
    let mut chunk_lens: Vec<usize> = Vec::with_capacity(n);
    let mut is_last_flags: Vec<bool> = Vec::with_capacity(n);
    // Co-dispatch (ATLAS_PREFILL_CODISPATCH=1): streams at the same offset
    // get ONE shared geometry, so the kernel-batched path is eligible
    // (check_kernel_batched_eligible requires identical chunk_len /
    // chunk_start / is_last across streams) — also for prompts of different
    // lengths, see `shared_chunk`. Streams at different offsets keep
    // per-stream geometry, which the dispatcher runs one after the other.
    let shared_geom: Option<(usize, bool)> = if super::super::codispatch_enabled()
        && !model.is_mla()
        && prefilling
            .iter()
            .all(|p| p.chunk_offset == prefilling[0].chunk_offset)
    {
        let remaining: Vec<usize> = prefilling
            .iter()
            .map(|p| p.prompt_tokens.len() - p.chunk_offset)
            .collect();
        shared_chunk(&remaining, max_prefill_tokens)
    } else {
        None
    };
    for p in prefilling.iter() {
        let (chunk_len, is_last) = if let Some((cl, il)) = shared_geom {
            (cl, il)
        } else {
            let remaining = p.prompt_tokens.len() - p.chunk_offset;
            // Same MLA correctness gate as `run_standard_chunk_loop` — MLA
            // models lack a paged-MLA prefill kernel so multi-chunk prefill
            // silently corrupts attention. Force single-chunk for MLA.
            let effective_max = if model.is_mla() {
                remaining
            } else {
                max_prefill_tokens
            };
            let mut chunk_len = remaining.min(effective_max);
            let is_last = p.chunk_offset + chunk_len >= p.prompt_tokens.len();
            // Align intermediate chunks to GDN WY4 boundary (4 tokens).
            if !is_last && chunk_len >= 4 {
                chunk_len = (chunk_len / 4) * 4;
            }
            (chunk_len, is_last)
        };
        chunk_lens.push(chunk_len);
        is_last_flags.push(is_last);
    }

    // Build PrefillSlice borrows. Each slice borrows `&p.prompt_tokens`
    // (immutable) and `&mut p.seq` from a distinct `&mut PrefillInProgress`,
    // which is sound because the fields are disjoint.
    let mut slices: Vec<PrefillSlice<'_>> = prefilling
        .iter_mut()
        .enumerate()
        .map(|(i, p)| PrefillSlice {
            prompt_tokens: &p.prompt_tokens,
            seq: &mut p.seq,
            chunk_start: p.chunk_offset,
            chunk_len: chunk_lens[i],
            is_last_chunk: is_last_flags[i],
            capture_hidden: p.capture_hidden,
            pooled_hidden: None,
        })
        .collect();

    let t0_batch = Instant::now();
    let logits_per_stream = match model.prefill_batch_chunk(&mut slices, prefill_stream) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("Batched prefill error (streams={n}): {e:#}");
            // Mark every stream as failed so they get freed in
            // `promote_completed_prefills`.
            for i in 0..n {
                completed_indices.push((i, None));
            }
            return;
        }
    };
    // The model read each stream's pooled vector right after that stream's
    // own finalize; the shared norm buffer holds only the last one by now.
    let mut pooled: Vec<Option<Vec<f32>>> =
        slices.iter_mut().map(|s| s.pooled_hidden.take()).collect();
    drop(slices); // release the &mut p.seq borrows so we can advance chunk_offset

    // Sync prefill stream → default stream so subsequent decode sees
    // the prefill writes. Mirrors the existing single-stream path.
    let _ = model.record_event(prefill_event, prefill_stream);
    let _ = model.stream_wait_event(model.default_stream(), prefill_event);

    debug_assert_eq!(
        logits_per_stream.len(),
        n,
        "prefill_batch_chunk returned wrong logit count"
    );

    // Advance offsets and sample first token where the chunk just completed.
    for (i, p) in prefilling.iter_mut().enumerate() {
        p.chunk_offset += chunk_lens[i];
        if !is_last_flags[i] {
            continue;
        }
        let logits = logits_per_stream[i];
        if logits == DevicePtr::NULL {
            tracing::error!(
                "Batched prefill: stream {i} marked is_last but model returned NULL logits",
            );
            completed_indices.push((i, None));
            continue;
        }
        // #131: grammar-constrain the FIRST token (and advance the matcher);
        // no-op without a grammar.
        p.pooled_hidden = pooled[i].take();
        match sample_first_token(
            model,
            logits,
            p.temperature,
            p.top_k,
            p.top_p,
            &p.eos_tokens,
            p.grammar_state.as_mut(),
            p.starts_in_thinking,
        ) {
            Ok(first) => {
                tracing::info!(
                    "Batched prefill[{i}/{n}] first token: {first} (chunk_len={}, total_tokens={})",
                    chunk_lens[i],
                    p.prompt_tokens.len(),
                );
                crate::scheduler::sample_step::probe_first_token_into(
                    model, logits, p, false, first,
                );
                completed_indices.push((i, Some(first)));
            }
            Err(e) => {
                tracing::error!("Batched prefill[{i}] sampling: {e:#}");
                completed_indices.push((i, None));
            }
        }
    }

    let elapsed = t0_batch.elapsed().as_micros();
    if elapsed > 1000 {
        tracing::debug!("Batched prefill step: {n} streams, {elapsed}µs total");
    }
}

#[cfg(test)]
mod tests {
    use super::shared_chunk;

    #[test]
    fn equal_prompts_that_fit_finish_in_one_shared_chunk() {
        assert_eq!(shared_chunk(&[300, 300, 300], 8192), Some((300, true)));
    }

    #[test]
    fn prompts_of_different_lengths_share_all_but_the_tails() {
        // Two OCR pages: 4145 and 4597 tokens, 8192 per step.
        let (chunk, last) = shared_chunk(&[4145, 4597], 8192).unwrap();
        assert_eq!((chunk, last), (4096, false));
        // Second step: 49 and 501 left — every stream keeps a token.
        assert_eq!(shared_chunk(&[49, 501], 8192), Some((48, false)));
        // Then 1 and 453: nothing left to share, the tails run per stream.
        assert_eq!(shared_chunk(&[1, 453], 8192), None);
    }

    #[test]
    fn the_step_budget_is_split_between_the_streams() {
        let (chunk, last) = shared_chunk(&[5000; 8], 8192).unwrap();
        assert_eq!((chunk, last), (1024, false));
        assert!(chunk * 8 <= 8192);
    }

    #[test]
    fn a_shared_chunk_ends_on_a_four_token_boundary() {
        let (chunk, last) = shared_chunk(&[103, 250], 8192).unwrap();
        assert_eq!((chunk % 4, last), (0, false));
        assert!(chunk < 103);
    }

    #[test]
    fn one_stream_or_a_finished_one_shares_nothing() {
        assert_eq!(shared_chunk(&[300], 8192), None);
        assert_eq!(shared_chunk(&[0, 300], 8192), None);
        assert_eq!(shared_chunk(&[], 8192), None);
    }
}
