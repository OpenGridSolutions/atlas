// SPDX-License-Identifier: AGPL-3.0-only

//! Speculative verification that keeps the output distribution.
//!
//! The verify steps used to accept a draft only when it equalled the
//! post-pipeline argmax — exact for temperature 0, but for a sampled
//! request it replaced sampling by greedy decoding on every verified token.
//! Here each position's distribution is built exactly as the normal decode
//! path builds it (logits pipeline + penalties with the history up to that
//! position, then temperature / top-k / top-p / min-p), and the draft is
//! kept with probability p(draft); on rejection the token is drawn from p
//! without the draft (`Distribution::verify_draft`). After the last kept
//! draft the bonus token is drawn from its position's distribution. The
//! emitted tokens are distributed exactly as without speculation.

use spark_model::traits::Model;
use spark_runtime::sampler::{Distribution, SamplingParams, sampling_distribution, uniform_pair};

use crate::scheduler::ActiveSeq;
use crate::scheduler::decode_logits_seq::force_temp_zero_enabled;
use crate::scheduler::helpers::bf16_to_f32;
use crate::scheduler::logit_processors::LogitsContext;
use crate::scheduler::sample_step::{PositionKind, penalty_params_for};

/// The tokens a verify step emits, for positions `0..argmax_ids.len()`:
/// on the first rejected draft the list ends with the replacement token
/// (which differs from that draft); if every draft is kept, the last entry
/// is the bonus token. Greedy requests keep the argmax rule
/// ([`super::verify_pipeline_helper::verify_pick_all_with_pipeline`]).
pub fn verify_tokens(
    model: &dyn Model,
    argmax_ids: &[u32],
    drafts: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
) -> Vec<u32> {
    let sampled = a.temperature > 0.0 && !force_temp_zero_enabled();
    if !sampled || argmax_ids.is_empty() {
        return super::verify_pipeline_helper::verify_pick_all_with_pipeline(
            model, argmax_ids, a, ctx,
        );
    }
    match verify_positions(model, argmax_ids.len(), drafts, a, ctx, false) {
        Some((picks, _)) => picks,
        None => argmax_ids.to_vec(),
    }
}

/// [`verify_tokens`] where every position, at every temperature, goes
/// through the decode step's own processing and sampler
/// (`decode_logits_seq::process_seq_logits`): exact ties are broken as
/// decode breaks them, and each emitted token's logprobs are taken from the
/// same processed logits decode reports them from. For models whose verify
/// rows compute exactly what decode steps compute (token-serial families).
/// `None` when the logits cannot be read.
pub fn verify_tokens_exact(
    model: &dyn Model,
    rows: usize,
    drafts: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
) -> Option<(Vec<u32>, Vec<Option<crate::api::TokenLogprobs>>)> {
    verify_positions(model, rows, drafts, a, ctx, a.top_logprobs.is_some())
}

fn verify_positions(
    model: &dyn Model,
    k: usize,
    drafts: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    want_logprobs: bool,
) -> Option<(Vec<u32>, Vec<Option<crate::api::TokenLogprobs>>)> {
    if k == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let vocab = model.vocab_size();
    // `decode_verify_*` writes BF16 logits `[k, vocab]`.
    let mut buf = vec![0u8; k * vocab * 2];
    model
        .copy_logits_to_host(model.logits_buffer_ptr(), &mut buf)
        .ok()?;
    let history_len = a.output_tokens.len();
    let grammar_before = a.grammar_state.as_ref().map(|gs| gs.num_history_steps());
    let mut picks = Vec::with_capacity(k);
    let mut logprobs = Vec::with_capacity(k);
    for i in 0..k {
        let slice = &buf[i * vocab * 2..(i + 1) * vocab * 2];
        // Per-token seed as in the normal path (seed + tokens so far).
        let step_seed = a.seed.map(|s| s.wrapping_add(a.output_tokens.len() as u64));
        let (dist, processed) = position_distribution(slice, vocab, a, ctx, step_seed);
        let (u_accept, u_draw) = uniform_pair(step_seed);
        let lp = |token: u32| {
            a.top_logprobs
                .filter(|_| want_logprobs)
                .map(|n| super::logprobs::extract_logprobs_from_f32(&processed, token, n as usize))
        };
        let token = match drafts.get(i) {
            Some(&draft) => {
                let (token, kept) = dist.verify_draft(draft, u_accept, u_draw);
                if !kept {
                    logprobs.push(lp(token));
                    picks.push(token);
                    break;
                }
                token
            }
            None => dist.draw(u_draw),
        };
        logprobs.push(lp(token));
        picks.push(token);
        // `</think>` ends the step: the positions behind it were not
        // processed as content (grammar and thinking masks follow
        // `inside_thinking`, which `emit_token` flips only afterwards).
        let closes_thinking = a.inside_thinking && ctx.think_end_token == Some(token);
        if i + 1 == k || closes_thinking {
            break;
        }
        // The next position sees this token as emitted: penalty history
        // and grammar state.
        a.output_tokens.push(token);
        if let Some(gs) = a.grammar_state.as_mut()
            && !a.inside_thinking
            && !gs.accept_token(token)
        {
            break;
        }
    }
    // Ended early without a rejection (the grammar refused a kept token):
    // the response ends there (`emit_token`'s own grammar check ends it on
    // that token), so no further position is emitted.
    a.output_tokens.truncate(history_len);
    if let (Some(before), Some(gs)) = (grammar_before, a.grammar_state.as_mut()) {
        let advanced = gs.num_history_steps().saturating_sub(before);
        if advanced > 0 {
            gs.rollback(advanced);
        }
    }
    Some((picks, logprobs))
}

/// The distribution the normal decode path would sample this position
/// from (`decode_logits_seq::process_seq_logits`), and the processed
/// (masked, penalised) logits it reports logprobs from.
fn position_distribution(
    bf16: &[u8],
    vocab: usize,
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    step_seed: Option<u64>,
) -> (Distribution, Vec<f32>) {
    let mut logits: Vec<f32> = (0..vocab)
        .map(|j| bf16_to_f32(bf16[j * 2], bf16[j * 2 + 1]))
        .collect();
    let params = penalty_params_for(
        a,
        PositionKind::FinalDecode,
        a.temperature,
        step_seed,
        a.logit_bias.clone(),
    );
    if let Some(forced) = crate::scheduler::logit_processors::process_position_logits(
        &mut logits,
        a,
        ctx,
        &params,
        PositionKind::FinalDecode,
    ) {
        return (Distribution::Greedy(forced), logits);
    }
    // Penalties and bias are already applied; the sampler only shapes.
    let shape = SamplingParams {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        top_n_sigma: params.top_n_sigma,
        min_p: params.min_p,
        seed: params.seed,
        ..SamplingParams::greedy(0)
    };
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    (sampling_distribution(&bytes, &shape, &[]), logits)
}
