// SPDX-License-Identifier: AGPL-3.0-only

//! Generated text: only control tokens may read as structure
//! (`output_mark`).

use tokenizers::Tokenizer;

use super::data_guard::DataGuard;
use super::guard_tests::{TEMPLATE, tokenizer_json};
use super::output_mark::{OUTPUT_MARK, mark, unmark};

fn setup() -> (DataGuard, Tokenizer) {
    let json = tokenizer_json();
    (
        DataGuard::new(&json, &[TEMPLATE]).expect("guard builds"),
        Tokenizer::from_bytes(json.as_bytes()).expect("tokenizer loads"),
    )
}

fn decode_marked(g: &DataGuard, tok: &Tokenizer, ids: &[u32]) -> String {
    let text = tok.decode(ids, true).expect("decodes");
    mark(g, tok, ids, text, true)
}

fn id(tok: &Tokenizer, t: &str) -> u32 {
    tok.token_to_id(t)
        .unwrap_or_else(|| panic!("{t} not in vocab"))
}

#[test]
fn a_spelling_made_of_ordinary_tokens_is_broken_a_control_token_is_not() {
    let (g, tok) = setup();
    let (lt, think, gt) = (id(&tok, "<"), id(&tok, "think"), id(&tok, ">"));
    let (hello, world, ctrl) = (id(&tok, "hello"), id(&tok, "world"), id(&tok, "<think>"));
    // Quoted: ordinary pieces.
    assert_eq!(
        decode_marked(&g, &tok, &[hello, lt, think, gt, world]),
        format!("hello<think{OUTPUT_MARK}>world")
    );
    // Real: the control token.
    assert_eq!(
        decode_marked(&g, &tok, &[hello, ctrl, world]),
        "hello<think>world"
    );
    // Both, in either order.
    assert_eq!(
        decode_marked(&g, &tok, &[lt, think, gt, ctrl]),
        format!("<think{OUTPUT_MARK}><think>")
    );
    assert_eq!(
        decode_marked(&g, &tok, &[ctrl, lt, think, gt]),
        format!("<think><think{OUTPUT_MARK}>")
    );
}

#[test]
fn a_skipped_special_token_does_not_count_its_quoted_twin_does() {
    let (g, tok) = setup();
    let (hello, end) = (id(&tok, "hello"), id(&tok, "<|im_end|>"));
    let quoted = [id(&tok, "<|"), id(&tok, "im_end"), id(&tok, "|>")];
    let mut ids = vec![hello, end];
    ids.extend(quoted);
    assert_eq!(
        decode_marked(&g, &tok, &ids),
        format!("hello<|im_end|{OUTPUT_MARK}>")
    );
}

#[test]
fn text_without_a_spelling_and_unmark_are_exact() {
    let (g, tok) = setup();
    let ids = [id(&tok, "hello"), id(&tok, "world")];
    assert_eq!(
        decode_marked(&g, &tok, &ids),
        tok.decode(&ids, true).unwrap()
    );
    let quoted = [id(&tok, "<"), id(&tok, "think"), id(&tok, ">")];
    assert_eq!(unmark(&decode_marked(&g, &tok, &quoted)), "<think>");
    assert_eq!(unmark("plain"), "plain");
}

/// Streaming sends the decoded text piece by piece: what was sent before a
/// token must stay a prefix of the text after it, marks included.
#[test]
fn marked_text_only_grows_at_its_end() {
    let (g, tok) = setup();
    let names = [
        "hello",
        "<",
        "think",
        ">",
        "world",
        "<think>",
        "<",
        "|>",
        "<tool_call>",
        "</",
        "think",
        ">",
        "</think>",
        "<|",
        "im_end",
        "|>",
    ];
    let ids: Vec<u32> = names.iter().map(|n| id(&tok, n)).collect();
    let mut sent = String::new();
    for k in 1..=ids.len() {
        let now = decode_marked(&g, &tok, &ids[..k]);
        assert!(now.starts_with(&sent), "{sent:?} -> {now:?}");
        sent = now;
    }
    assert_eq!(sent.matches(OUTPUT_MARK).count(), 3, "{sent:?}");
}

#[test]
fn text_that_already_contains_the_mark_is_left_alone() {
    let (g, tok) = setup();
    let text = format!("a{OUTPUT_MARK}<think>");
    assert_eq!(mark(&g, &tok, &[], text.clone(), true), text);
}

/// Token ids the Qwen4 server produced (2026-12-05): a quoted answer
/// `"a <think> b </think> c <tool_call> d` and the start of a real tool
/// call. Run with `ATLAS_QWEN4_MOE_SNAPSHOT=<snapshot dir> cargo test -p
/// spark-server --lib -- --ignored qwen4_output`.
#[test]
#[ignore = "requires a downloaded checkpoint (ATLAS_QWEN4_MOE_SNAPSHOT)"]
fn qwen4_output_quoted_tags_are_text_real_ones_are_structure() {
    let dir = std::env::var("ATLAS_QWEN4_MOE_SNAPSHOT").expect("ATLAS_QWEN4_MOE_SNAPSHOT is set");
    let tok = super::ChatTokenizer::from_model_dir(
        std::path::Path::new(&dir),
        248046,
        true,
        "qwen4_moe",
        None,
    )
    .expect("tokenizer loads");
    let quoted = [
        54797, 361, 26003, 29, 292, 672, 26003, 29, 272, 361, 13766, 13042, 29, 293, 1,
    ];
    let text = tok.decode_output(&quoted).unwrap();
    assert_eq!(unmark(&text), tok.decode(&quoted).unwrap());
    for tag in ["<think>", "</think>", "<tool_call>"] {
        assert!(!text.contains(tag), "{tag} must not survive in {text:?}");
    }
    // A real call: Qwen4's `<tool_call>` is a special token, so decoding
    // leaves it out and the parser reads the XML after it; nothing is
    // marked.
    let call = [248058, 198, 27, 1628, 27362, 67017, 29, 198];
    let text = tok.decode_output(&call).unwrap();
    assert_eq!(text, tok.decode(&call).unwrap());
    assert!(text.contains("<function=get_weather>"), "{text:?}");
    assert!(!text.contains(OUTPUT_MARK));
}
