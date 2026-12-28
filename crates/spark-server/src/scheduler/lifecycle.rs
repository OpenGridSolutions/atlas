// SPDX-License-Identifier: AGPL-3.0-only

//! Sequence lifecycle: finish, errors, swap-out, resume.

use super::*;

/// Send final response and free GPU resources for a completed sequence.
pub fn finish_sequence(model: &dyn Model, a: &mut ActiveSeq) {
    finish_sequence_with_reason(model, a, None)
}

/// Like [`finish_sequence`], but `reason_override` replaces the locally
/// computed finish_reason — the hot-swap drain finishes still-running
/// sequences with `"model_swap"` (HOTSWAP_MVP_PLAN.md Task 4).
pub fn finish_sequence_with_reason(
    model: &dyn Model,
    a: &mut ActiveSeq,
    reason_override: Option<&str>,
) {
    let last_tok = a.output_tokens.last().copied();
    let is_eos = last_tok.is_some_and(|t| a.eos_tokens.contains(&t));
    let is_tool_call_end = last_tok == a.tool_call_end_token;
    let reason = reason_override.unwrap_or(if is_eos {
        "stop"
    } else if is_tool_call_end {
        "tool_calls"
    } else {
        "length"
    });
    // PR C: a sequence that ended on EOS without producing anything is a
    // quality anomaly worth a record (model/template drift).
    if a.output_tokens.len() <= 1 && reason == "stop" {
        crate::observe::emit(crate::observe::Event::new(
            2,
            "empty_output",
            format!(
                "sequence finished on EOS with {} output token(s) after {:?}",
                a.output_tokens.len(),
                a.request_start.elapsed()
            ),
        ));
    }
    match &mut a.sink {
        ResponseSink::Streaming(tx) => {
            let ttft_ms = a.decode_start.duration_since(a.request_start).as_secs_f64() * 1000.0;
            let decode_ms = a.decode_start.elapsed().as_secs_f64() * 1000.0;
            if let Err(e) = tx.blocking_send(StreamEvent::Done {
                finish_reason: reason.to_string(),
                prompt_tokens: 0, // prompt_tokens tracked by API layer
                completion_tokens: a.output_tokens.len(),
                time_to_first_token_ms: ttft_ms,
                decode_time_ms: decode_ms,
                reasoning_tokens: a.thinking_tokens,
                cached_prompt_tokens: a.cached_prompt_tokens,
            }) {
                tracing::warn!(
                    "finish_sequence: streaming Done send failed (receiver dropped): {e}"
                );
            }
        }
        ResponseSink::Blocking(tx) => {
            if let Some(tx) = tx.take() {
                let ttft_ms = a.decode_start.duration_since(a.request_start).as_secs_f64() * 1000.0;
                let decode_ms = a.decode_start.elapsed().as_secs_f64() * 1000.0;
                if tx
                    .send(Ok(InferenceResponse {
                        output_tokens: a.output_tokens.clone(),
                        finish_reason: reason.to_string(),
                        time_to_first_token_ms: ttft_ms,
                        decode_time_ms: decode_ms,
                        logprobs: std::mem::take(&mut a.logprobs_data),
                        reasoning_tokens: a.thinking_tokens,
                        cached_prompt_tokens: a.cached_prompt_tokens,
                        probed_logits: a.probed_logits.take().unwrap_or_default(),
                        pooled_hidden: a.pooled_hidden.take().unwrap_or_default(),
                    }))
                    .is_err()
                {
                    tracing::warn!(
                        "finish_sequence: blocking response send failed (receiver dropped)"
                    );
                }
            }
        }
    }
    let decode_s = a.decode_start.elapsed().as_secs_f64();
    let n = a.output_tokens.len();
    let tps = if decode_s > 0.0 {
        n as f64 / decode_s
    } else {
        0.0
    };
    let ttft_ms = a.decode_start.duration_since(a.request_start).as_secs_f64() * 1000.0;
    if n > 0 && tps.is_finite() {
        crate::metrics::TOKENS_PER_SECOND.observe(tps);
    }
    tracing::info!("Done: {n} tokens ({reason}) {tps:.1} tok/s, TTFT={ttft_ms:.1}ms");
    // ATLAS_MEM_DEBUG: snapshot the block holdings before the release so
    // on_finish can report released/freed/kept-by-cache. Only measured when
    // the guard exists (zero cost otherwise).
    let mem_acct = a
        .mem
        .as_ref()
        .map(|_| (a.seq.block_table.len(), model.num_free_blocks()));
    // Cache the full sequence (prompt + generated) in the prefix cache.
    // Must happen BEFORE free_sequence() so block indices are still valid.
    // Enables multi-turn sessions to reuse KV cache for prior assistant responses.
    model.cache_sequence(&mut a.seq);
    // NVMe tier (NVM-1, DRN-6): persist this sequence's blocks while they
    // are still HBM-resident. Runs for normal finishes AND the hot-swap
    // "model_swap" abort — DRN-2's generated-token chain included.
    crate::kv_tier::with_scheduler(|t| t.persist_sequence(model, &mut a.seq));
    if let Err(e) = model.free_sequence(&mut a.seq) {
        tracing::error!("free_sequence: {e:#}");
    }
    if let Some((held_before, free_before)) = mem_acct {
        crate::memdebug::on_finish(
            &mut a.mem,
            reason,
            crate::memdebug::FinishBlockAccounting {
                held_before,
                freed_to_pool: model.num_free_blocks().saturating_sub(free_before),
                held_after: a.seq.block_table.len(),
            },
            a.output_tokens.len(),
            a.thinking_tokens,
            model,
        );
    }
    // EP: signal worker to free+realloc its mirrored sequence.
    if let Err(e) = model.ep_broadcast_cmd_for_seq(a.seq.slot_idx as u32, 0xFFFFFFF1) {
        tracing::error!("EP broadcast free+realloc: {e:#}");
    }
}

/// Send error to client and free GPU resources.
pub fn send_error(model: &dyn Model, a: &mut ActiveSeq, msg: &str) {
    match &mut a.sink {
        ResponseSink::Streaming(tx) => {
            if let Err(e) = tx.blocking_send(StreamEvent::Error(msg.to_string())) {
                tracing::warn!("send_error: streaming Error send failed (receiver dropped): {e}");
            }
        }
        ResponseSink::Blocking(tx) => {
            if let Some(tx) = tx.take()
                && tx.send(Err(anyhow::anyhow!("{msg}"))).is_err()
            {
                tracing::warn!("send_error: blocking Error send failed (receiver dropped)");
            }
        }
    }
    let mem_acct = a
        .mem
        .as_ref()
        .map(|_| (a.seq.block_table.len(), model.num_free_blocks()));
    if let Err(e) = model.free_sequence(&mut a.seq) {
        tracing::error!("send_error: free_sequence: {e:#}");
    }
    if let Some((held_before, free_before)) = mem_acct {
        crate::memdebug::on_finish(
            &mut a.mem,
            "error",
            crate::memdebug::FinishBlockAccounting {
                held_before,
                freed_to_pool: model.num_free_blocks().saturating_sub(free_before),
                held_after: a.seq.block_table.len(),
            },
            a.output_tokens.len(),
            a.thinking_tokens,
            model,
        );
    }
    if let Err(e) = model.ep_broadcast_cmd_for_seq(a.seq.slot_idx as u32, 0xFFFFFFF1) {
        tracing::error!("send_error: ep_broadcast free+realloc: {e:#}");
    }
}

/// Send an error directly to a ResponseSink that hasn't been attached
/// to an ActiveSeq yet. Used by prefill_request when it fails AFTER
/// extracting the sink from the InferenceRequest but BEFORE building
/// an ActiveSeq. Without this the sender is silently dropped, producing
/// a misleading "Inference cancelled" error on the client side.
pub fn send_error_to_sink(sink: &mut ResponseSink, msg: &str) {
    match sink {
        ResponseSink::Streaming(tx) => {
            if let Err(e) = tx.blocking_send(StreamEvent::Error(msg.to_string())) {
                tracing::warn!(
                    "send_error_to_sink: streaming Error send failed (receiver dropped): {e}"
                );
            }
        }
        ResponseSink::Blocking(tx) => {
            if let Some(tx) = tx.take()
                && tx.send(Err(anyhow::anyhow!("{msg}"))).is_err()
            {
                tracing::warn!("send_error_to_sink: blocking Error send failed (receiver dropped)");
            }
        }
    }
}

/// Swap out an active sequence to disk, freeing its GPU blocks.
///
/// Removes the sequence at `victim_idx` from `active`, saves its state
/// to a swap file, frees GPU resources, and returns a `SwappedSeq`.
pub fn swap_out_sequence(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    victim_idx: usize,
    spill: &mut KvSpillManager,
) -> Result<SwappedSeq> {
    let mut a = active.swap_remove(victim_idx);

    // Compact the swapped-in sequence (same logic as retire path).
    if victim_idx < active.len() && active[victim_idx].seq.slot_idx != victim_idx {
        model.compact_sequence(&mut active[victim_idx].seq, victim_idx)?;
        // Disown the victim's migrated slot BEFORE the fallible save below: sets
        // the reuse sentinel AND neutralizes the RAII guard so a `?`-early-
        // return (create_file/save_sequence_state error) that drops `a` cannot
        // double-release the slot now owned by the swapped-in sequence.
        model.detach_slot_for_reuse(&mut a.seq);
    }

    let (swap_id, mut writer) = spill.create_file()?;
    model.save_sequence_state(&a.seq, &mut writer)?;
    drop(writer);
    spill.record_usage(swap_id);

    let num_blocks = a.seq.block_table.len();
    let seq_len = a.seq.seq_len;
    let tokens = a.seq.tokens.clone();

    // ATLAS_MEM_DEBUG: consume the guard — this is a regular exit (blocks
    // freed below, state continues on disk under a fresh resumed guard).
    crate::memdebug::on_swap_out(&mut a.mem, num_blocks);

    // Free GPU resources (KV blocks + SSM slot).
    let slot_idx = a.seq.slot_idx as u32;
    model.free_sequence(&mut a.seq)?;
    let _ = model.ep_broadcast_cmd_for_seq(slot_idx, 0xFFFFFFF1);
    // Keep the key chain (free_sequence already released its cache refs);
    // the resumed sequence needs the same identity, media digests included.
    let block_keys = std::mem::take(&mut a.seq.block_keys);

    Ok(SwappedSeq {
        tokens,
        block_keys,
        session_hash: a.session_hash,
        seq_len,
        num_blocks,
        last_token: a.last_token,
        output_tokens: a.output_tokens,
        remaining: a.remaining,
        min_tokens: a.min_tokens,
        eos_tokens: a.eos_tokens,
        sink: a.sink,
        temperature: a.temperature,
        top_k: a.top_k,
        top_p: a.top_p,
        top_n_sigma: a.top_n_sigma,
        min_p: a.min_p,
        repetition_penalty: a.repetition_penalty,
        presence_penalty: a.presence_penalty,
        frequency_penalty: a.frequency_penalty,
        repetition_penalty_window: 256,
        lz_penalty: DEFAULT_LZ_PENALTY,
        dry_multiplier: a.dry_multiplier,
        dry_base: a.dry_base,
        dry_allowed_length: a.dry_allowed_length,
        dry_sequence_breakers: a.dry_sequence_breakers,
        logit_bias: a.logit_bias,
        inside_thinking: a.inside_thinking,
        enable_thinking: a.enable_thinking,
        thinking_budget: a.thinking_budget,
        repetition_detection: a.repetition_detection,
        spontaneous_think_budget: a.spontaneous_think_budget,
        thinking_tokens: a.thinking_tokens,
        force_end_thinking: a.force_end_thinking,
        sentence_defer_count: a.sentence_defer_count,
        consecutive_confident: a.consecutive_confident,
        in_code_fence: a.in_code_fence,
        think_end_token: a.think_end_token,
        think_start_token: a.think_start_token,
        code_fence_token: a.code_fence_token,
        think_ended: a.think_ended,
        think_just_ended: a.think_just_ended,
        think_skip_count: a.think_skip_count,
        require_tool_call: a.require_tool_call,
        tool_request: a.tool_request,
        tools_present: a.tools_present,
        suppress_tool_call: a.suppress_tool_call,
        disable_mtp: a.disable_mtp,
        content_started: a.content_started,
        content_tokens: a.content_tokens,
        prose_tokens_since_last_tool: a.prose_tokens_since_last_tool,
        think_watchdog_fires: a.think_watchdog_fires,
        rollback_count: a.rollback_count,
        tool_call_start_token: a.tool_call_start_token,
        tool_call_opened: a.tool_call_opened,
        tool_call_end_token: a.tool_call_end_token,
        last_token_time: a.last_token_time,
        request_start: a.request_start,
        decode_start: a.decode_start,
        seed: a.seed,
        top_logprobs: a.top_logprobs,
        logprobs_data: a.logprobs_data,
        timeout_at: a.timeout_at,
        swap_id,
        cached_prompt_tokens: a.cached_prompt_tokens,
    })
}

/// Resume a swapped-out sequence by restoring its state from disk.
/// Resume every swapped-out sequence the pool can take back, reclaiming
/// LRU prefix-cache blocks first. The headroom term (+1 per then-active
/// sequence) keeps the decode-time guard from re-spilling the same
/// sequence on the next step (ping-pong).
pub fn swap_in_ready(
    model: &dyn Model,
    spill: &mut KvSpillManager,
    swapped: &mut Vec<SwappedSeq>,
    active: &mut Vec<ActiveSeq>,
    max_batch_size: usize,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
) {
    let mut resumed_any = true;
    while resumed_any && !swapped.is_empty() && active.len() < max_batch_size {
        resumed_any = false;
        let fits = |s: &SwappedSeq| {
            let needed = s.num_blocks + active.len() + 1;
            model.reclaim_free_blocks(needed) >= needed
        };
        if let Some(idx) = swapped.iter().position(fits) {
            let s = swapped.remove(idx);
            match resume_swapped_seq(think_end_token, think_start_token, model, s, spill) {
                Ok(a) => {
                    tracing::info!(
                        "Swap-in: restored seq (seq_len={}, blocks={})",
                        a.seq.seq_len,
                        a.seq.block_table.len(),
                    );
                    active.push(a);
                    resumed_any = true;
                }
                Err(e) => tracing::error!("Swap-in failed: {e:#}"),
            }
        }
    }
}

pub fn resume_swapped_seq(
    _think_end_token: Option<u32>,
    _think_start_token: Option<u32>,
    model: &dyn Model,
    s: SwappedSeq,
    spill: &mut KvSpillManager,
) -> Result<ActiveSeq> {
    let mut seq = model.alloc_sequence()?;
    let mut reader = spill.open_file(s.swap_id)?;
    model.restore_sequence_state(&mut seq, s.num_blocks, &mut reader)?;
    drop(reader);
    spill.remove_file(s.swap_id)?;

    // Restore CPU-side metadata.
    seq.tokens = s.tokens;
    seq.block_keys = s.block_keys;
    seq.seq_len = s.seq_len;

    // ATLAS_MEM_DEBUG: fresh guard (fresh ID, resumed=true) — the pre-swap
    // portion of this request was already accounted by `on_swap_out`.
    let mut mem = crate::memdebug::new_seq_resumed();
    crate::memdebug::on_resumed(&mut mem, &seq);

    Ok(ActiveSeq {
        seq,
        session_hash: s.session_hash,
        last_token: s.last_token,
        output_tokens: s.output_tokens,
        remaining: s.remaining,
        min_tokens: s.min_tokens,
        eos_tokens: s.eos_tokens,
        finished: false,
        sink: s.sink,
        // cancel_flag isn't preserved across spill/restore — the
        // original stream is long gone by the time a swapped-out seq
        // resumes from disk, so the live guards don't apply here.
        cancel_flag: None,
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        top_n_sigma: s.top_n_sigma,
        min_p: s.min_p,
        repetition_penalty: s.repetition_penalty,
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
        repetition_penalty_window: 256,
        lz_penalty: DEFAULT_LZ_PENALTY,
        dry_multiplier: s.dry_multiplier,
        dry_base: s.dry_base,
        dry_allowed_length: s.dry_allowed_length,
        dry_sequence_breakers: s.dry_sequence_breakers,
        logit_bias: s.logit_bias,
        inside_thinking: s.inside_thinking,
        enable_thinking: s.enable_thinking,
        thinking_budget: s.thinking_budget,
        repetition_detection: s.repetition_detection,
        spontaneous_think_budget: s.spontaneous_think_budget,
        thinking_tokens: s.thinking_tokens,
        force_end_thinking: s.force_end_thinking,
        sentence_defer_count: s.sentence_defer_count,
        consecutive_confident: s.consecutive_confident,
        in_code_fence: s.in_code_fence,
        think_end_token: s.think_end_token,
        think_start_token: s.think_start_token,
        code_fence_token: s.code_fence_token,
        think_ended: s.think_ended,
        think_just_ended: s.think_just_ended,
        think_skip_count: s.think_skip_count,
        require_tool_call: s.require_tool_call,
        tool_request: s.tool_request,
        tools_present: s.tools_present,
        suppress_tool_call: s.suppress_tool_call,
        disable_mtp: s.disable_mtp,
        content_started: false,
        content_tokens: 0,
        prose_tokens_since_last_tool: 0,
        think_watchdog_fires: s.think_watchdog_fires,
        rollback_count: s.rollback_count,
        // Decode-rollback SSM snapshots are GPU-resident and not part of
        // the disk swap image — a resumed sequence starts with an empty
        // ring. New boundary snapshots accrue as it decodes again; until
        // one exists, a hybrid-model rollback declines to the hard stop
        // (correct: there is no live snapshot to restore).
        ssm_rollback_ring: SsmDecodeRing::new(model.decode_rollback_ring_slots()),
        tool_call_start_token: s.tool_call_start_token,
        tool_call_opened: s.tool_call_opened,
        // Resumed sequences re-enter outside any tool body — even if
        // the snapshot was mid-tool-call, the sample path needs a
        // safe default. Cleared at next emit if we re-cross a marker.
        inside_tool_body: false,
        tool_call_completed: false,
        post_completion_tool_opens: 0,
        tool_body_streak_tokens: 0,
        inside_parameter_body: false,
        param_body_chars_emitted: 0,
        tool_call_end_token: s.tool_call_end_token,
        // Grammar state is not serializable; resumed sequences use legacy fallback.
        grammar_state: None,
        pending_drafts: Vec::new(),
        last_token_time: Instant::now(),
        request_start: s.request_start,
        decode_start: s.decode_start,
        seed: s.seed,
        top_logprobs: s.top_logprobs,
        logprobs_data: s.logprobs_data,
        timeout_at: s.timeout_at,
        adaptive: crate::adaptive_sampler::AdaptiveSamplingState::new(s.temperature),
        // Probe/capture requests finish in the tick they become active
        // and can never be swapped out (types.rs doc) — nothing to restore.
        probed_logits: None,
        pooled_hidden: None,
        cached_prompt_tokens: s.cached_prompt_tokens,
        mem,
    })
}
