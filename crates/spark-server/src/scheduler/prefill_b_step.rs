// SPDX-License-Identifier: AGPL-3.0-only

//! prefill_request (single-shot prefill).

use super::*;

/// Prefill a new request and return an ActiveSeq ready for batched decode.
/// Returns None if the sequence completed during prefill (EOS on first token).
pub fn prefill_request(
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    code_fence_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    model: &dyn Model,
    mut req: InferenceRequest,
    eos_tokens: &[u32],
    grammar_engine: &mut Option<GrammarEngine>,
    spontaneous_think_budget: u32,
) -> Result<Option<ActiveSeq>> {
    // Merge user-supplied stop tokens with model EOS tokens.
    let stop_tokens = req.take_stop_tokens();
    // Logit probe + pooled-hidden capture (multiclass 1.3) — extracted
    // after prefill below.
    let logit_probe = req.take_logit_probe();
    let capture_hidden = req.capture_hidden();
    let eos_tokens = if stop_tokens.is_empty() {
        eos_tokens.to_vec()
    } else {
        let mut merged = eos_tokens.to_vec();
        merged.extend(stop_tokens);
        merged.sort_unstable();
        merged.dedup();
        merged
    };
    let eos_tokens = &eos_tokens;

    let top_k = req.top_k();
    let top_p = req.top_p();
    let top_n_sigma = req.top_n_sigma();
    let min_p = req.min_p();
    let repetition_penalty = req.repetition_penalty();
    let presence_penalty = req.presence_penalty();
    let frequency_penalty = req.frequency_penalty();
    let _dry_multiplier = req.dry_multiplier();
    let _dry_base = req.dry_base();
    let _dry_allowed_length = req.dry_allowed_length();
    let req_lz_penalty = req.lz_penalty();
    let logit_bias = req.logit_bias().to_vec();
    let req_min_tokens = req.min_tokens();
    let req_session_hash = req.session_hash();
    let req_retention = req.retention();
    let req_enable_thinking = req.enable_thinking();
    let req_thinking_budget = req.thinking_budget();
    let req_repetition_detection = req.repetition_detection();
    if req_enable_thinking {
        tracing::info!("Thinking enabled, budget={:?}", req_thinking_budget);
    }
    let req_require_tool_call = req.require_tool_call();
    let req_tools_present = req.tools_present();
    let req_suppress_tool_call = req.suppress_tool_call();
    let req_disable_mtp = req.disable_mtp();
    let req_seed = req.seed();
    let req_top_logprobs = req.top_logprobs();
    let req_timeout_at = req.timeout_at();
    let grammar_spec = req.take_grammar_spec();
    let mut grammar_state = compile_grammar_state(grammar_engine, &grammar_spec, eos_tokens);
    let (prompt_tokens, max_tokens, mut sink, image_pixels, temperature, cancel_flag) = match req {
        InferenceRequest::Streaming {
            prompt_tokens,
            max_tokens,
            temperature,
            token_tx,
            image_pixels,
            cancel_flag,
            ..
        } => (
            prompt_tokens,
            max_tokens,
            ResponseSink::Streaming(token_tx),
            image_pixels,
            temperature,
            Some(cancel_flag),
        ),
        InferenceRequest::Blocking {
            prompt_tokens,
            max_tokens,
            temperature,
            response_tx,
            image_pixels,
            ..
        } => (
            prompt_tokens,
            max_tokens,
            ResponseSink::Blocking(Some(response_tx)),
            image_pixels,
            temperature,
            None,
        ),
    };

    let request_start = Instant::now();
    tracing::info!(
        "Prefilling: {} prompt tokens, max_tokens={max_tokens}",
        prompt_tokens.len(),
    );
    // `sink` was extracted from `req` above. From here on, ANY error must
    // be surfaced to the client via `sink` BEFORE returning Err, otherwise
    // the client sees the misleading "Inference cancelled" error from the
    // API layer when the channel drops silently.
    let mut seq = match model.alloc_sequence() {
        Ok(s) => s,
        Err(e) => {
            let msg = format!("alloc_sequence failed: {e:#}");
            send_error_to_sink(&mut sink, &msg);
            return Err(e);
        }
    };
    seq.session_hash = req_session_hash;
    seq.retention = req_retention;
    // Chained block keys (KV-3/KV-4) — see prefill_a_step.
    {
        let media_digests = crate::session::chain_digests(&image_pixels, req_retention);
        model.init_block_keys(&mut seq, &prompt_tokens, &media_digests);
    }

    // Guard: free SSM slot on any error after allocation (Bug #16).
    // (first token, probed logits, pooled hidden) — multiclass 1.3 — and
    // the first token's logprobs when requested.
    type FirstTokenOutputs = (
        u32,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
        Option<crate::api::TokenLogprobs>,
    );
    let prefill_result = (|| -> Result<FirstTokenOutputs> {
        // Vision: encode images and store embeddings for prefill token overwrite.
        if !image_pixels.is_empty() {
            model.prepare_vision_embed(&image_pixels)?;
        }

        // EP: broadcast prefill command + tokens to worker (bulk, single NCCL op).
        model.ep_broadcast_cmd_for_seq(seq.slot_idx as u32, 0xFFFFFFF0)?;
        model.ep_broadcast_cmd(prompt_tokens.len() as u32)?;
        model.ep_broadcast_cmd(0)?; // chunk_start = 0 (non-chunked)
        model.ep_broadcast_cmd(prompt_tokens.len() as u32)?; // full prompt length
        model.ep_broadcast_tokens(&prompt_tokens)?;

        let logits = model.prefill(&prompt_tokens, &mut seq, 0)?;
        // #131: constrain the FIRST token with the grammar too (and advance
        // the matcher). The plain decode loop only masks/accepts tokens 2..N,
        // so without this a leading prose token escapes before the grammar's
        // opening `{`. No-op vs `sample_token` when no grammar is active.
        let tok = sample_first_token(
            model,
            logits,
            temperature,
            top_k,
            top_p,
            eos_tokens,
            grammar_state.as_mut(),
            req_enable_thinking && think_end_token.is_some(),
        )?;
        // Logit probe (multiclass 1.3) while the logits buffer is live;
        // failure degrades to an empty result rather than killing the seq.
        let probed = logit_probe.as_ref().map(|ids| {
            probe_logits(model, logits, ids).unwrap_or_else(|e| {
                tracing::error!("logit probe failed: {e:#}");
                Vec::new()
            })
        });
        let pooled = capture_hidden.then(|| {
            model.pooled_hidden_f32().unwrap_or_else(|e| {
                tracing::error!("pooled-hidden capture failed: {e:#}");
                Vec::new()
            })
        });
        let lp = first_token_logprobs(model, logits, tok, eos_tokens, req_top_logprobs);
        Ok((tok, probed, pooled, lp))
    })();

    let (first, probed_logits, pooled_hidden, first_logprobs) = match prefill_result {
        Ok(token) => token,
        Err(e) => {
            let msg = format!("prefill failed: {e:#}");
            send_error_to_sink(&mut sink, &msg);
            if let Err(free_err) = model.free_sequence(&mut seq) {
                tracing::error!(
                    "prefill_b_step: free_sequence (after prefill error): {free_err:#}"
                );
            }
            if let Err(bcast_err) = model.ep_broadcast_cmd_for_seq(seq.slot_idx as u32, 0xFFFFFFF1)
            {
                tracing::error!(
                    "prefill_b_step: ep_broadcast (after prefill error): {bcast_err:#}"
                );
            }
            return Err(e);
        }
    };

    // Spontaneous <think>: if the first token is <think> and thinking was not
    // requested, suppress it and enter thinking mode on the ActiveSeq.
    let spontaneous_think = !req_enable_thinking && think_start_token == Some(first);
    // See prefill_a_step: `</think>` as the first token ends the thinking.
    let first_closes_think = req_enable_thinking && think_end_token == Some(first);
    let first_logprobs =
        first_logprobs.filter(|_| !spontaneous_think && !eos_tokens.contains(&first));
    if !spontaneous_think
        && let ResponseSink::Streaming(ref tx) = sink
        && let Err(e) = tx.blocking_send(first_event(first, first_logprobs.clone()))
    {
        tracing::warn!("prefill_b_step: first-token send failed (receiver dropped): {e}");
    }

    let output_tokens = if spontaneous_think {
        vec![]
    } else {
        vec![first]
    };

    // When grammar is active, disable legacy require_tool_call (grammar handles EOS).
    let use_legacy_tool_call =
        req_require_tool_call && grammar_state.is_none() && tool_call_start_token.is_some();
    // F4: sticky tool-request flag — grammar attached OR legacy tool path.
    // Computed before `grammar_state` is moved into the ActiveSeq below.
    let tool_request = grammar_state.is_some() || use_legacy_tool_call;

    let now = Instant::now();
    let cached_prompt_tok = seq.cached_prefix_tokens as u32;
    // ATLAS_MEM_DEBUG: single-shot prefill completed here.
    let mut mem = crate::memdebug::new_seq();
    crate::memdebug::on_prefill_complete(&mut mem, &seq, prompt_tokens.len());

    if !spontaneous_think && (eos_tokens.contains(&first) || max_tokens <= 1) {
        let mut a = ActiveSeq {
            seq,
            session_hash: req_session_hash,
            last_token: first,
            output_tokens,
            remaining: 0,
            min_tokens: req_min_tokens,
            eos_tokens: eos_tokens.to_vec(),
            finished: true,
            sink,
            cancel_flag: cancel_flag.clone(),
            temperature,
            top_k,
            top_p,
            top_n_sigma,
            min_p,
            repetition_penalty,
            repetition_penalty_window: 256,
            presence_penalty,
            frequency_penalty,
            lz_penalty: req_lz_penalty,
            dry_multiplier: DEFAULT_DRY_MULTIPLIER,
            dry_base: DEFAULT_DRY_BASE,
            dry_allowed_length: DEFAULT_DRY_ALLOWED_LENGTH,
            dry_sequence_breakers: Vec::new(),
            logit_bias: logit_bias.clone(),
            pending_drafts: Vec::new(),
            inside_thinking: req_enable_thinking && think_end_token.is_some(),
            enable_thinking: req_enable_thinking,
            thinking_budget: req_thinking_budget,
            repetition_detection: req_repetition_detection,
            spontaneous_think_budget,
            thinking_tokens: 0,
            cached_prompt_tokens: cached_prompt_tok,
            force_end_thinking: false,
            sentence_defer_count: 0,
            consecutive_confident: 0,
            in_code_fence: false,
            think_end_token,
            think_start_token,
            code_fence_token,
            think_ended: !req_enable_thinking && think_end_token.is_some(),
            think_just_ended: false,
            think_skip_count: 0,
            require_tool_call: use_legacy_tool_call,
            tool_request,
            tools_present: req_tools_present,
            suppress_tool_call: req_suppress_tool_call,
            disable_mtp: req_disable_mtp,
            content_started: false,
            content_tokens: 0,
            prose_tokens_since_last_tool: 0,
            think_watchdog_fires: 0,
            rollback_count: 0,
            ssm_rollback_ring: SsmDecodeRing::new(model.decode_rollback_ring_slots()),
            tool_call_start_token,
            tool_call_opened: false,
            inside_tool_body: false,
            tool_call_completed: false,
            post_completion_tool_opens: 0,
            tool_body_streak_tokens: 0,
            inside_parameter_body: false,
            param_body_chars_emitted: 0,
            tool_call_end_token,
            grammar_state,
            last_token_time: now,
            request_start,
            decode_start: now,
            seed: req_seed,
            top_logprobs: req_top_logprobs,
            logprobs_data: first_logprobs.iter().cloned().collect(),
            timeout_at: req_timeout_at,
            adaptive: crate::adaptive_sampler::AdaptiveSamplingState::new(temperature),
            probed_logits: probed_logits.clone(),
            pooled_hidden: pooled_hidden.clone(),
            mem,
        };
        finish_sequence(model, &mut a);
        return Ok(None);
    }

    Ok(Some(ActiveSeq {
        seq,
        session_hash: req_session_hash,
        last_token: first,
        output_tokens,
        remaining: max_tokens - 1,
        min_tokens: req_min_tokens,
        eos_tokens: eos_tokens.to_vec(),
        finished: false,
        sink,
        cancel_flag,
        temperature,
        top_k,
        top_p,
        top_n_sigma,
        min_p,
        repetition_penalty,
        repetition_penalty_window: 256,
        presence_penalty,
        frequency_penalty,
        lz_penalty: req_lz_penalty,
        dry_multiplier: DEFAULT_DRY_MULTIPLIER,
        dry_base: DEFAULT_DRY_BASE,
        dry_allowed_length: DEFAULT_DRY_ALLOWED_LENGTH,
        dry_sequence_breakers: Vec::new(),
        logit_bias,
        pending_drafts: Vec::new(),
        inside_thinking: (spontaneous_think || (req_enable_thinking && think_end_token.is_some()))
            && !first_closes_think,
        enable_thinking: req_enable_thinking,
        thinking_budget: if spontaneous_think {
            Some(spontaneous_think_budget)
        } else {
            req_thinking_budget
        },
        repetition_detection: req_repetition_detection,
        spontaneous_think_budget,
        thinking_tokens: 0,
        cached_prompt_tokens: cached_prompt_tok,
        force_end_thinking: false,
        sentence_defer_count: 0,
        consecutive_confident: 0,
        in_code_fence: false,
        think_end_token,
        think_start_token,
        code_fence_token,
        think_ended: if spontaneous_think {
            false
        } else {
            (!req_enable_thinking && think_end_token.is_some()) || first_closes_think
        },
        think_just_ended: first_closes_think,
        think_skip_count: 0,
        require_tool_call: use_legacy_tool_call,
        tool_request,
        tools_present: req_tools_present,
        suppress_tool_call: req_suppress_tool_call,
        disable_mtp: req_disable_mtp,
        content_started: false,
        content_tokens: 0,
        prose_tokens_since_last_tool: 0,
        think_watchdog_fires: 0,
        rollback_count: 0,
        ssm_rollback_ring: SsmDecodeRing::new(model.decode_rollback_ring_slots()),
        tool_call_start_token,
        tool_call_opened: false,
        inside_tool_body: false,
        tool_call_completed: false,
        post_completion_tool_opens: 0,
        tool_body_streak_tokens: 0,
        inside_parameter_body: false,
        param_body_chars_emitted: 0,
        tool_call_end_token,
        grammar_state,
        last_token_time: now,
        request_start,
        decode_start: now,
        seed: req_seed,
        top_logprobs: req_top_logprobs,
        logprobs_data: first_logprobs.into_iter().collect(),
        timeout_at: req_timeout_at,
        adaptive: crate::adaptive_sampler::AdaptiveSamplingState::new(temperature),
        probed_logits,
        pooled_hidden,
        mem,
    }))
}
