// SPDX-License-Identifier: AGPL-3.0-only

//! Tools without parameters, and tools whose parameters are all optional.
//!
//! The body rule demanded at least one `<parameter=…>` block with a free
//! name and a non-empty value for every tool. A model calling a tool that
//! takes no arguments had to invent one (`dummy1`) — or, having opened the
//! call, put its whole answer to the user into that parameter.

use super::*;
use xgrammar::{CompiledGrammar, GrammarMatcher};

fn tool(name: &str, parameters: serde_json::Value) -> ToolDefinition {
    ToolDefinition {
        tool_type: "function".to_string(),
        function: crate::tool_parser::FunctionDefinition {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
        },
    }
}

fn compiled() -> CompiledGrammar {
    let tools = vec![
        tool(
            "read_guideline",
            serde_json::json!({"type": "object", "properties": {}}),
        ),
        tool(
            "search_catalog",
            serde_json::json!({"type": "object", "properties": {"kind": {"type": "string"}}}),
        ),
        tool(
            "upsert_item",
            serde_json::json!({
                "type": "object",
                "properties": {"area": {"type": "string"}, "key": {"type": "string"}},
                "required": ["area", "key"]
            }),
        ),
    ];
    let vocab = test_vocab();
    let mut engine = GrammarEngine::new(&vocab, &[130i32]).unwrap();
    engine
        .compile_qwen3_coder_tool_grammar(&tools, true, "</parameter>")
        .expect("compile must succeed")
}

fn accepts(compiled: &CompiledGrammar, input: &str) -> bool {
    let mut matcher =
        GrammarMatcher::new(compiled, None, true, -1).expect("GrammarMatcher::new failed");
    matcher.accept_string(input, false) && matcher.is_terminated()
}

fn call(name: &str, body: &str) -> String {
    format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
}

#[test]
fn a_tool_without_parameters_is_called_without_any() {
    let g = compiled();
    assert!(accepts(&g, &call("read_guideline", "")));
    // No invented parameter, and no room for prose inside the call.
    assert!(!accepts(
        &g,
        &call("read_guideline", "<parameter=dummy1>\nx\n</parameter>\n")
    ));
}

#[test]
fn optional_parameters_may_be_left_out() {
    let g = compiled();
    assert!(accepts(&g, &call("search_catalog", "")));
    assert!(accepts(
        &g,
        &call("search_catalog", "<parameter=kind>\narea\n</parameter>\n")
    ));
}

#[test]
fn required_parameters_still_need_a_parameter_block() {
    let g = compiled();
    assert!(!accepts(&g, &call("upsert_item", "")));
    assert!(accepts(
        &g,
        &call(
            "upsert_item",
            "<parameter=area>\nqb5\n</parameter>\n<parameter=key>\nqb5.item-09\n</parameter>\n"
        )
    ));
}
