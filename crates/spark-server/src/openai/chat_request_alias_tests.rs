// SPDX-License-Identifier: AGPL-3.0-only

//! Field aliases of the chat request.

use super::chat_request::ChatCompletionRequest;

fn base(extra: &str) -> String {
    format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"max_tokens":16{extra}}}"#
    )
}

#[test]
fn max_thinking_tokens_aliases_thinking_token_budget() {
    // Several clients send `max_thinking_tokens`; it must map to the
    // budget instead of being silently dropped (community report 2026-06).
    let req: ChatCompletionRequest =
        serde_json::from_str(&base(r#","max_thinking_tokens":128"#)).unwrap();
    assert_eq!(req.thinking_token_budget, Some(128));
}

#[test]
fn canonical_thinking_token_budget_still_works() {
    let req: ChatCompletionRequest =
        serde_json::from_str(&base(r#","thinking_token_budget":256"#)).unwrap();
    assert_eq!(req.thinking_token_budget, Some(256));
}
