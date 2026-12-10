// SPDX-License-Identifier: AGPL-3.0-only

//! Call boundaries the model does not mark with its wrapper tokens:
//! several `<function=…>` blocks inside one `<tool_call>` wrapper, and a
//! bare block in front of a wrapped one. Every block is one call and none
//! of the markup reaches the content, at any chunking.

use super::super::*;

fn function_block(key: &str) -> String {
    format!(
        "<function=upsert_item>\n<parameter=area>\nqb5\n</parameter>\n\
         <parameter=key>\n{key}\n</parameter>\n</function>"
    )
}

/// (number of calls, `key` argument of each call, content) of `text` fed
/// in `chunk`-byte slices.
fn run(text: &str, chunk: usize) -> (Vec<String>, String) {
    let mut det = StreamingToolDetector::new();
    let mut outputs = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let end = (i + chunk).min(text.len());
        outputs.extend(det.process(&text[i..end]));
        i = end;
    }
    outputs.extend(det.flush());

    let mut args: Vec<String> = Vec::new();
    let mut content = String::new();
    for o in &outputs {
        match o {
            DetectorOutput::Content(c) => content.push_str(c),
            DetectorOutput::ToolCall(tc, idx) => {
                assert_eq!(*idx, args.len(), "call index");
                assert_eq!(tc.function.name, "upsert_item");
                args.push(tc.function.arguments.clone());
            }
            DetectorOutput::ToolCallStart { name, idx, .. } => {
                assert_eq!(*idx, args.len(), "call index");
                assert_eq!(name, "upsert_item");
                args.push(String::new());
            }
            DetectorOutput::ToolCallDelta { args: a, idx } => args[*idx].push_str(a),
            DetectorOutput::ToolCallArgsFragment { fragment, idx } => args[*idx].push_str(fragment),
            DetectorOutput::ToolCallEnd { .. } => {}
        }
    }
    let keys = args
        .iter()
        .map(|a| {
            let v: serde_json::Value =
                serde_json::from_str(a).unwrap_or_else(|e| panic!("bad args {a:?}: {e}"));
            assert_eq!(v["area"], "qb5");
            v["key"].as_str().unwrap_or_default().to_string()
        })
        .collect();
    (keys, content)
}

fn assert_no_markup(content: &str, ctx: &str) {
    for tag in [
        "<function",
        "<parameter",
        "</function>",
        "</parameter>",
        "tool_call>",
    ] {
        assert!(
            !content.contains(tag),
            "{ctx}: {tag} in content {content:?}"
        );
    }
}

#[test]
fn several_functions_in_one_wrapper_are_several_calls() {
    let text = format!(
        "<tool_call>\n{}\n{}\n{}\n</tool_call>",
        function_block("a"),
        function_block("b"),
        function_block("c"),
    );
    for chunk in [1, 3, 7, 64, text.len()] {
        let (keys, content) = run(&text, chunk);
        assert_eq!(keys, ["a", "b", "c"], "chunk {chunk}");
        assert_no_markup(&content, &format!("chunk {chunk}"));
    }
}

#[test]
fn bare_function_in_front_of_a_wrapped_one() {
    let text = format!(
        "Entwurf:\n{}\n<tool_call>\n{}\n</tool_call>",
        function_block("a"),
        function_block("b"),
    );
    for chunk in [1, 3, 7, 64, text.len()] {
        let (keys, content) = run(&text, chunk);
        assert_eq!(keys, ["a", "b"], "chunk {chunk}");
        assert_no_markup(&content, &format!("chunk {chunk}"));
        assert!(
            content.starts_with("Entwurf:"),
            "chunk {chunk}: {content:?}"
        );
    }
}

#[test]
fn compact_blocks_on_one_line() {
    let block = |k: &str| {
        format!(
            "<function=upsert_item><parameter=area>qb5</parameter>\
             <parameter=key>{k}</parameter></function>"
        )
    };
    let text = format!("<tool_call>{}{}</tool_call>", block("a"), block("b"));
    for chunk in [1, 5, text.len()] {
        let (keys, content) = run(&text, chunk);
        assert_eq!(keys, ["a", "b"], "chunk {chunk}");
        assert_no_markup(&content, &format!("chunk {chunk}"));
    }
}

#[test]
fn blocking_parser_sees_the_same_calls() {
    let wrapped = format!(
        "<tool_call>\n{}\n{}\n</tool_call>",
        function_block("a"),
        function_block("b"),
    );
    let mixed = format!(
        "Entwurf:\n{}\n<tool_call>\n{}\n</tool_call>",
        function_block("a"),
        function_block("b"),
    );
    for text in [wrapped, mixed] {
        let (content, calls) = parse_tool_calls(&text);
        let keys: Vec<String> = calls
            .iter()
            .map(|c| {
                let v: serde_json::Value = serde_json::from_str(&c.function.arguments).unwrap();
                v["key"].as_str().unwrap_or_default().to_string()
            })
            .collect();
        assert_eq!(keys, ["a", "b"], "{text:?}");
        assert_no_markup(&content.unwrap_or_default(), &text);
    }
}
