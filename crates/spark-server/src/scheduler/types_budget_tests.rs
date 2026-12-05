// SPDX-License-Identifier: AGPL-3.0-only

//! The generation budget counter (`types::consume_budget`).

use super::types::consume_budget;

#[test]
fn consume_budget_decrements_to_zero() {
    let mut r = 2usize;
    assert!(consume_budget(&mut r));
    assert_eq!(r, 1);
    assert!(consume_budget(&mut r));
    assert_eq!(r, 0);
}

#[test]
fn consume_budget_at_zero_signals_finish_and_never_wraps() {
    // Regression: a bare `remaining -= 1` at 0 wrapped to usize::MAX in
    // release builds, unbounding generation (issue #94 ngram runaway),
    // and panicked in debug builds.
    let mut r = 0usize;
    assert!(!consume_budget(&mut r));
    assert_eq!(r, 0);
}
