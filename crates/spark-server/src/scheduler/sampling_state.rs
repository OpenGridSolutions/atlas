// SPDX-License-Identifier: AGPL-3.0-only

//! What a model's tokenizer and `[behavior]` settle for sampling: the
//! token masks, the hard-stop tokens and the watchdog settings.
//!
//! They belong to ONE model. A scheduler thread serves one model at a
//! time, so the state lives with the thread: the scheduler installs the
//! state of its model when it starts and after every swap, and the decode
//! path reads it through the accessors in `helpers` and `cjk_mask`. Two
//! schedulers in one process (a main model and a sidecar) therefore never
//! see each other's settings — as process globals the model loaded last
//! set them for both.

use std::cell::RefCell;
use std::sync::Arc;

use super::helpers::{DigitTok, WatchdogParams};

/// The sampling state of one model. `Default` is "nothing set": no masks,
/// no hard stops, loop watchdog off, historical watchdog parameters.
#[derive(Clone, Default)]
pub struct SamplingState {
    /// `<|im_start|>` as a single token: ends the turn wherever it is sampled.
    pub im_start_hard_stop: Option<u32>,
    /// `<tool_response>` as a single token (used behind its kill switch).
    pub tool_response_hard_stop: Option<u32>,
    /// `[behavior].enable_loop_watchdog`.
    pub enable_loop_watchdog: bool,
    /// `[behavior]` watchdog tunables.
    pub watchdog: WatchdogParams,
    /// Ids that decode to a pure digit run.
    pub numeric_token_mask: Option<Arc<[bool]>>,
    /// Their values, parallel to the mask.
    pub numeric_token_values: Option<Arc<[Option<DigitTok>]>>,
    /// Ids whose text toggles a code fence.
    pub fence_token_mask: Option<Arc<[bool]>>,
    /// Ids that end in a newline or sentence boundary.
    pub boundary_token_mask: Option<Arc<[bool]>>,
    /// Ids that end in an alphanumeric character.
    pub mid_word_token_mask: Option<Arc<[bool]>>,
    /// Ids that carry CJK text (`[behavior].suppress_cjk_tokens`); `None`: off.
    pub cjk_mask: Option<Arc<[bool]>>,
}

thread_local! {
    static CURRENT: RefCell<Arc<SamplingState>> = RefCell::new(Arc::new(SamplingState::default()));
}

/// Makes `state` the sampling state of the calling thread. The scheduler
/// calls it for its model at start and after every swap.
pub fn install(state: Arc<SamplingState>) {
    CURRENT.with(|c| *c.borrow_mut() = state);
}

/// Reads the calling thread's sampling state.
pub(super) fn with<R>(f: impl FnOnce(&SamplingState) -> R) -> R {
    CURRENT.with(|c| f(&c.borrow()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_without_an_installed_state_has_nothing_set() {
        std::thread::spawn(|| {
            with(|s| {
                assert!(s.cjk_mask.is_none() && s.numeric_token_mask.is_none());
                assert!(!s.enable_loop_watchdog);
                assert_eq!(s.im_start_hard_stop, None);
            });
        })
        .join()
        .unwrap();
    }

    /// The case two schedulers in one process depend on: what one thread
    /// installs, the other does not see.
    #[test]
    fn two_threads_keep_their_own_state() {
        let cjk: Arc<[bool]> = Arc::from(vec![true, false]);
        let a = std::thread::spawn(move || {
            install(Arc::new(SamplingState {
                enable_loop_watchdog: true,
                cjk_mask: Some(cjk),
                im_start_hard_stop: Some(7),
                ..SamplingState::default()
            }));
            with(|s| {
                (
                    s.enable_loop_watchdog,
                    s.cjk_mask.is_some(),
                    s.im_start_hard_stop,
                )
            })
        });
        let b = std::thread::spawn(|| {
            install(Arc::new(SamplingState::default()));
            with(|s| {
                (
                    s.enable_loop_watchdog,
                    s.cjk_mask.is_some(),
                    s.im_start_hard_stop,
                )
            })
        });
        assert_eq!(a.join().unwrap(), (true, true, Some(7)));
        assert_eq!(b.join().unwrap(), (false, false, None));
    }

    #[test]
    fn a_new_state_replaces_the_old_one_completely() {
        std::thread::spawn(|| {
            let mask: Arc<[bool]> = Arc::from(vec![true]);
            install(Arc::new(SamplingState {
                boundary_token_mask: Some(mask),
                ..SamplingState::default()
            }));
            // The next model's tokenizer yields no boundary mask: none stays.
            install(Arc::new(SamplingState::default()));
            with(|s| assert!(s.boundary_token_mask.is_none()));
        })
        .join()
        .unwrap();
    }
}
