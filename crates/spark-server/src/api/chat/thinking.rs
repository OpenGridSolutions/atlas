// SPDX-License-Identifier: AGPL-3.0-only
//
// Resolve `(enable_thinking, thinking_budget)` for a single
// request. The budget is `None` (no forced `</think>`) unless the client or
// the operator set one. Precedence (highest wins):
//   1. `--disable-thinking` CLI flag (forces OFF for every request)
//   2. Request body (`reasoning_effort`, `thinking.budget_tokens`, …)
//   3. MODEL.toml `[behavior].thinking_default`
//
// Lifted out of `chat::chat_completions_inner` (wave 4g).

use std::sync::Arc;

use crate::openai::ChatCompletionRequest;
use crate::{AppState, ModelRuntime};

pub(super) fn resolve_thinking(
    state: &Arc<AppState>,
    rt: &ModelRuntime,
    req: &ChatCompletionRequest,
    tools_active: bool,
) -> (bool, Option<u32>) {
    if state.disable_thinking {
        return (false, None);
    }
    let (et, tb) = req.resolve_thinking(rt.behavior.thinking_default);
    // `thinking_in_tools=false` is the MODEL.toml DEFAULT for tool-
    // active turns: it suppresses thinking when the client is silent.
    let et =
        if tools_active && !rt.behavior.thinking_in_tools && !req.thinking_explicitly_requested() {
            false
        } else {
            et
        };
    // The model ends its thinking itself. A budget is enforced only when
    // someone asked for one: the client (`thinking.budget_tokens`,
    // `thinking_token_budget`, `chat_template_kwargs.thinking_budget`) or
    // the operator (`--max-thinking-budget`).
    let budget = if et {
        tb.or(state.operator_max_thinking_budget)
    } else {
        None
    };
    (et, budget)
}
