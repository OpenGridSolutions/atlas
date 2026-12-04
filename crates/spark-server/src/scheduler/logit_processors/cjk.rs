// SPDX-License-Identifier: AGPL-3.0-only

//! CJK token suppression ([`crate::scheduler::cjk_mask`]): masked tokens get
//! probability zero at every position. Last stage, after the grammar
//! bitmask, so a grammar that admits only CJK text keeps its tokens.

use super::{LogitsContext, LogitsProcessor, ProcessorOutcome};
use crate::scheduler::ActiveSeq;

pub struct CjkSuppress;

impl LogitsProcessor for CjkSuppress {
    fn apply(
        &self,
        logits: &mut [f32],
        _a: &mut ActiveSeq,
        _ctx: &LogitsContext,
    ) -> ProcessorOutcome {
        crate::scheduler::cjk_mask::apply(logits);
        ProcessorOutcome::Continue
    }

    fn name(&self) -> &'static str {
        "cjk_suppress"
    }
}
