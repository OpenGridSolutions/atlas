// SPDX-License-Identifier: AGPL-3.0-only

//! The sampling distribution and exact draft verification.

use super::*;

fn logits(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn params(temperature: f32, top_k: u32, top_p: f32, min_p: f32) -> SamplingParams {
    SamplingParams {
        temperature,
        top_k,
        top_p,
        min_p,
        ..SamplingParams::greedy(16)
    }
}

/// Deterministic uniform numbers in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn u(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

#[test]
fn sampling_draws_from_the_distribution_it_reports() {
    let data = logits(&[2.0, 1.0, 0.5, -1.0, 3.0]);
    let p = params(0.8, 0, 1.0, 0.0);
    let dist = sampling_distribution(&data, &p, &[]);
    for seed in 0..50u64 {
        let token = sample_with_params_seeded(&data, &p, &[], Some(seed));
        assert!(dist.prob(token) > 0.0);
    }
    let total: f32 = (0..5).map(|t| dist.prob(t)).sum();
    assert!((total - 1.0).abs() < 1e-5, "{total}");
    // Temperature 0: the argmax.
    assert_eq!(
        sampling_distribution(&data, &params(0.0, 0, 1.0, 0.0), &[]),
        Distribution::Greedy(4)
    );
}

#[test]
fn filters_remove_tokens_from_the_distribution() {
    let data = logits(&[2.0, 1.0, 0.5, -1.0, 3.0]);
    let dist = sampling_distribution(&data, &params(1.0, 2, 1.0, 0.0), &[]);
    let kept: Vec<u32> = (0..5).filter(|t| dist.prob(*t) > 0.0).collect();
    assert_eq!(kept, vec![0, 4], "top-k 2 keeps the two best");
}

/// Speculative sampling must not change what is emitted: over many draws
/// the emitted tokens follow p, whatever the draft.
#[test]
fn verifying_any_draft_emits_tokens_distributed_as_p() {
    let data = logits(&[2.0, 1.0, 0.5, -1.0, 3.0, 0.0]);
    let dist = sampling_distribution(&data, &params(0.9, 0, 0.95, 0.02), &[]);
    let want: Vec<f32> = (0..6).map(|t| dist.prob(t)).collect();
    let mut rng = Lcg(7);
    let draws = 200_000;
    for draft in 0..6u32 {
        let mut counts = [0usize; 6];
        let mut accepted = 0usize;
        for _ in 0..draws {
            let (token, kept) = dist.verify_draft(draft, rng.u(), rng.u());
            counts[token as usize] += 1;
            accepted += usize::from(kept);
            assert_eq!(kept, token == draft);
        }
        for t in 0..6 {
            let got = counts[t] as f32 / draws as f32;
            assert!(
                (got - want[t]).abs() < 0.006,
                "draft {draft} token {t}: {got} vs {}",
                want[t]
            );
        }
        // The draft is kept with probability p(draft).
        let rate = accepted as f32 / draws as f32;
        assert!(
            (rate - want[draft as usize]).abs() < 0.006,
            "draft {draft}: {rate}"
        );
    }
}

#[test]
fn greedy_verification_keeps_only_the_argmax() {
    let dist = Distribution::Greedy(3);
    assert_eq!(dist.verify_draft(3, 0.99, 0.5), (3, true));
    assert_eq!(dist.verify_draft(1, 0.0, 0.5), (3, false));
}

#[test]
fn a_draft_holding_all_probability_is_kept() {
    let dist = Distribution::Weighted(vec![(5, 1.0)]);
    assert_eq!(dist.verify_draft(5, 0.999_999, 0.3), (5, true));
    assert_eq!(dist.verify_draft(2, 0.1, 0.3), (5, false));
}
