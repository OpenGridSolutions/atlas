// SPDX-License-Identifier: AGPL-3.0-only
//
// Core sampling pipeline (`sample_with_params_history` + seeded
// implementation). Split out of `sampler.rs` to keep the parent file
// under the 500-line cap. The parent re-exports these via `pub use`.

use super::{SamplingParams, apply_penalties_and_bias, read_f32, record_entropy};

pub fn sample_with_params_history(
    data: &[u8],
    params: &SamplingParams,
    token_history: &[u32],
) -> u32 {
    sample_with_params_seeded(data, params, token_history, params.seed)
}

/// The distribution a token is drawn from, after penalties, bias,
/// top-n-sigma, temperature, top-k, min-p and top-p.
#[derive(Debug, Clone, PartialEq)]
pub enum Distribution {
    /// Temperature 0 (or nothing survived filtering): this token.
    Greedy(u32),
    /// Token ids with unnormalized weights, in the sampler's order.
    Weighted(Vec<(u32, f32)>),
}

impl Distribution {
    /// Probability of `token`.
    pub fn prob(&self, token: u32) -> f32 {
        match self {
            Self::Greedy(t) => f32::from(u8::from(*t == token)),
            Self::Weighted(w) => {
                let sum: f32 = w.iter().map(|p| p.1).sum();
                if sum <= 0.0 {
                    return 0.0;
                }
                w.iter().find(|p| p.0 == token).map_or(0.0, |p| p.1 / sum)
            }
        }
    }

    /// The token at cumulative probability `u` (`0 <= u < 1`).
    pub fn draw(&self, u: f32) -> u32 {
        match self {
            Self::Greedy(t) => *t,
            Self::Weighted(probs) => {
                let sum: f32 = probs.iter().map(|p| p.1).sum();
                let threshold = u * sum;
                let mut cumsum = 0.0f32;
                for &(idx, prob) in probs {
                    cumsum += prob;
                    if cumsum >= threshold {
                        return idx;
                    }
                }
                probs.last().map_or(0, |p| p.0)
            }
        }
    }

    /// Speculative sampling with a fixed draft token (Leviathan et al.,
    /// with a one-hot draft distribution): the draft is kept with
    /// probability p(draft) (`u_accept`); otherwise the emitted token is
    /// drawn from p with the draft removed (`u_resample`). Either way the
    /// emitted token is distributed exactly as p. Returns the token and
    /// whether it is the draft.
    pub fn verify_draft(&self, draft: u32, u_accept: f32, u_resample: f32) -> (u32, bool) {
        if u_accept < self.prob(draft) {
            return (draft, true);
        }
        let residual = match self {
            // p(draft) = 0 here, so the residual is p itself.
            Self::Greedy(t) => return (*t, false),
            Self::Weighted(w) => {
                Self::Weighted(w.iter().copied().filter(|p| p.0 != draft).collect())
            }
        };
        match &residual {
            Self::Weighted(w) if !w.is_empty() => (residual.draw(u_resample), false),
            // p was concentrated on the draft; u_accept fell on the boundary.
            _ => (draft, true),
        }
    }
}

/// Two uniform numbers in [0, 1) for one speculative verification
/// (`Distribution::verify_draft`): from `seed` when the request has one,
/// else from the thread RNG.
pub fn uniform_pair(seed: Option<u64>) -> (f32, f32) {
    use rand::Rng;
    match seed {
        Some(s) => {
            use rand::SeedableRng;
            let mut rng = rand::rngs::StdRng::seed_from_u64(s ^ 0x5DEE_CE66_D1CE_4E5B);
            (rng.r#gen::<f32>(), rng.r#gen::<f32>())
        }
        None => {
            let mut rng = rand::thread_rng();
            (rng.r#gen::<f32>(), rng.r#gen::<f32>())
        }
    }
}

/// Core sampling pipeline with explicit seed control.
/// `seed` overrides the RNG for deterministic sampling. None = thread_rng.
pub fn sample_with_params_seeded(
    data: &[u8],
    params: &SamplingParams,
    token_history: &[u32],
    seed: Option<u64>,
) -> u32 {
    let random_val: f32 = if let Some(s) = seed {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(s);
        rng.r#gen::<f32>()
    } else {
        rand::random::<f32>()
    };
    sampling_distribution(data, params, token_history).draw(random_val)
}

/// The distribution `sample_with_params_seeded` draws from: FP32 logits
/// `data` (4 bytes each) through the whole pipeline.
pub fn sampling_distribution(
    data: &[u8],
    params: &SamplingParams,
    token_history: &[u32],
) -> Distribution {
    let n = data.len() / 4;
    let top_k = params.top_k as usize;
    let top_p = params.top_p;
    let top_n_sigma = params.top_n_sigma;
    let min_p = params.min_p;

    // Read raw logits into a mutable vec for in-place modifications.
    // Penalties (repetition / presence / frequency / LZ / DRY) and
    // logit_bias are applied to `raw_logits` BEFORE the greedy bypass
    // below, so they take effect even at `temperature == 0.0`. Atlas
    // previously short-circuited to `argmax(raw_logits)` for greedy,
    // silently dropping caller-configured penalties — the 2026-05-01
    // sweep showed this caused Gemma-4-31B's haiku to enter a
    // repetition loop ("la... la... laaaL!") even with the model's
    // configured `repetition_penalty=1.1` because the harness uses
    // `temperature=0`. HF Transformers, vLLM, and llama.cpp all run
    // LogitsProcessor (penalties + bias) before greedy argmax — Atlas
    // is the outlier here.
    let mut raw_logits: Vec<f32> = (0..n).map(|i| read_f32(data, i)).collect();

    // ── 0. Penalties (repetition / presence / frequency / LZ / DRY) +
    //       logit bias, applied in place via the shared SSOT helper.
    // Identical behavior to the previous inline block; the same helper is
    // now also invoked on the MTP verify + bootstrap paths so all three
    // emit/verify sites apply the same penalties+bias+history.
    apply_penalties_and_bias(&mut raw_logits, params, token_history);

    // ── Greedy bypass (post-penalty argmax) ──
    // At `temperature == 0.0` we return argmax of the penalty/bias-modified
    // logits. We bypass top_n_sigma, temperature scaling, top_k, top_p,
    // min_p — all of those either filter (set values to -inf) or apply
    // monotonic transforms, neither of which can re-order the maximum. Only
    // penalties + logit_bias actually re-order logits, so as long as those
    // ran first, this argmax is correct AND respects caller config.
    if params.temperature <= 0.0 {
        return Distribution::Greedy(
            raw_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0),
        );
    }
    let temperature = params.temperature;

    // ── 1. Top-n-sigma: filter noise in logit space (temperature-invariant) ──
    // Keep tokens with logit >= mean - n*sigma. Filters NVFP4 quantization noise.
    if top_n_sigma > 0.0 {
        let sum: f32 = raw_logits.iter().sum();
        let mean = sum / n as f32;
        let var: f32 = raw_logits.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
        let sigma = var.sqrt();
        if sigma > 0.0 {
            let threshold = mean - top_n_sigma * sigma;
            for logit in raw_logits.iter_mut() {
                if *logit < threshold {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }

    // ── 2. Temperature scaling ──
    let mut logits: Vec<(u32, f32)> = raw_logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite()) // Skip -inf tokens from top-n-sigma
        .map(|(i, v)| (i as u32, v / temperature))
        .collect();

    if logits.is_empty() {
        // Fallback: if top-n-sigma filtered everything, use argmax of original
        return Distribution::Greedy(
            raw_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0),
        );
    }

    // ── 3. Rank-dependent filtering (top-k / min-p / top-p) ──
    // These need descending order — but a full O(n·log n) sort of the whole
    // ~248K vocab every token is wasteful when top_k caps survivors at a small
    // k (the model default here is top_k=20; a full sort was ~2.3ms/tok). Use
    // an O(n) quickselect to isolate the top-k, then sort only those k. Pure
    // temperature sampling (no top_k/top_p/min_p) needs no ordering at all —
    // the multinomial draw below is order-independent — so skip sorting.
    let cmp_desc =
        |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal);
    let sorted = if top_k > 0 && top_k < logits.len() {
        // Quickselect the top-k into [0, top_k) (O(n)), drop the rest, then
        // sort just the k survivors (O(k·log k)). Identical result to
        // full-sort-then-truncate; min-p/top-p below run over these k.
        logits.select_nth_unstable_by(top_k, cmp_desc);
        logits.truncate(top_k);
        logits.sort_unstable_by(cmp_desc);
        true
    } else if min_p > 0.0 || top_p < 1.0 {
        // No top-k cap, but min-p/top-p still need full descending order.
        logits.sort_unstable_by(cmp_desc);
        true
    } else {
        false
    };

    // ── 4. Softmax ──
    // `sorted` ⇒ logits[0] is the max; otherwise reduce for it. min_p/top_p
    // below are only reachable when `sorted` is true, so their reliance on
    // descending order still holds.
    let max_val = if sorted {
        logits[0].1
    } else {
        logits
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .map(|&(idx, logit)| (idx, (logit - max_val).exp()))
        .collect();

    // ── 4b. Entropy: H = -Σ p·ln(p) over the post-softmax distribution ──
    {
        let sum: f32 = probs.iter().map(|p| p.1).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let h: f32 = probs
                .iter()
                .map(|&(_, w)| {
                    let p = w * inv;
                    if p > 1e-10 { -p * p.ln() } else { 0.0 }
                })
                .sum();
            record_entropy(h);
        }
    }

    // ── 5. Min-p: keep tokens with prob >= min_p * max_prob ──
    if min_p > 0.0 {
        let max_prob = probs[0].1; // Already sorted descending
        let threshold = min_p * max_prob;
        probs.retain(|p| p.1 >= threshold);
    }

    // ── 6. Top-p (nucleus) ──
    if top_p < 1.0 {
        let sum: f32 = probs.iter().map(|p| p.1).sum();
        let mut cumsum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, &(_, prob)) in probs.iter().enumerate() {
            cumsum += prob / sum;
            if cumsum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff);
    }

    Distribution::Weighted(probs)
}
