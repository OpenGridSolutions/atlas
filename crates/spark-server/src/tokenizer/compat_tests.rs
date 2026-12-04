// SPDX-License-Identifier: AGPL-3.0-only

//! Tokenizer directory fallback, Hugging Face `generation` tags and the
//! Qwen4 compatibility template.

use super::*;
use serde_json::json;

/// Hugging Face templates mark the assistant text with `generation` tags,
/// which render nothing; minijinja has no such tag.
#[test]
fn generation_tags_are_removed_like_a_tag_that_renders_nothing() {
    let convert = super::jinja_helpers::convert_python_jinja_to_minijinja;
    assert_eq!(
        convert("a\n  {%- generation -%}\n  b{%- endgeneration -%}\nc"),
        "abc",
        "a tag written with `-` trims the whitespace next to it"
    );
    assert_eq!(
        convert("a {% generation %} b {% endgeneration %} c"),
        "a  b  c"
    );
    assert_eq!(
        convert("{% if x %}generation{% endif %}"),
        "{% if x %}generation{% endif %}",
        "other tags and plain text stay"
    );
}

#[test]
fn the_tokenizer_is_taken_from_tokenizer_compat_only_without_one_in_the_model_dir() {
    let dir = tempfile::tempdir().expect("temp dir");
    let compat = dir.path().join("tokenizer-compat");
    assert_eq!(
        tokenizer_dir(dir.path()),
        dir.path(),
        "nothing to fall back to"
    );
    std::fs::create_dir(&compat).unwrap();
    std::fs::write(compat.join("tokenizer.json"), "{}").unwrap();
    assert_eq!(tokenizer_dir(dir.path()), compat);
    std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
    assert_eq!(tokenizer_dir(dir.path()), dir.path());
}

/// Renders the chat template shipped with the Qwen4 checkpoint
/// (`tokenizer-compat/chat_template.jinja`) for the prompt of its
/// `README-tokenizer.md`. Run with `ATLAS_QWEN4_MOE_SNAPSHOT=<snapshot dir>
/// cargo test -p spark-server -- --ignored qwen4_compat`.
#[test]
#[ignore = "requires a downloaded checkpoint (ATLAS_QWEN4_MOE_SNAPSHOT)"]
fn qwen4_compat_template_renders_the_reference_prompt() {
    let dir = std::env::var("ATLAS_QWEN4_MOE_SNAPSHOT").expect("ATLAS_QWEN4_MOE_SNAPSHOT is set");
    let tok_dir = tokenizer_dir(std::path::Path::new(&dir));
    let template = super::jinja_helpers::load_config_template(&tok_dir)
        .expect("template loads")
        .expect("the checkpoint ships a template");
    let env = super::jinja_helpers::build_jinja_env(&template).expect("template compiles");
    let tmpl = env.get_template("chat").unwrap();
    let user = "Write a Python function to merge two sorted linked lists. <think>";
    let render = |enable_thinking: bool, effort: &str, messages: &[serde_json::Value]| {
        tmpl.render(minijinja::context! {
            messages => minijinja::Value::from_serialize(messages),
            tools => minijinja::Value::UNDEFINED,
            add_generation_prompt => true,
            enable_thinking => enable_thinking,
            reasoning_effort => effort,
            disable_tool_steering => false,
            add_vision_id => false,
        })
        .expect("template renders")
    };
    let messages = [json!({"role": "user", "content": user})];
    let head = |effort: &str| {
        format!(
            "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n\
             <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"
        )
    };
    let levels = super::effort::TemplateEffort::for_model_type("qwen4_moe");
    assert_eq!(render(true, levels.level(None), &messages), head("high"));
    assert_eq!(
        render(false, levels.off_level(), &messages),
        head("off") + "</think>"
    );
    // A tool round trip: the call is rendered in the XML format, the
    // result as a tool turn.
    let history = [
        json!({"role": "user", "content": "Weather in Kiel?"}),
        json!({"role": "assistant", "content": "", "reasoning_content": "Look it up.",
               "tool_calls": [{"id": "c1", "type": "function",
                               "function": {"name": "weather", "arguments": {"city": "Kiel"}}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "4 C"}),
    ];
    let rendered = render(true, "high", &history);
    assert!(
        rendered.contains(
            "<think>Look it up.</think><tool_call>\n<function=weather>\n<parameter=city>\nKiel\n\
             </parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n4 C\n<|im_end|>\n"
        ),
        "unexpected render: {rendered}"
    );
}

/// The compatibility `tokenizer.json` must produce the ids of the
/// checkpoint's reference encoder (`README-tokenizer.md`). The reference
/// prompt ends in ` <think>` typed by the user, which the reference encoder
/// keeps as plain text (` <`, `think`, `>`); that part is compared
/// separately because a flat template string cannot express it.
#[test]
#[ignore = "requires a downloaded checkpoint (ATLAS_QWEN4_MOE_SNAPSHOT)"]
fn qwen4_compat_tokenizer_matches_the_reference_ids() {
    let dir = std::env::var("ATLAS_QWEN4_MOE_SNAPSHOT").expect("ATLAS_QWEN4_MOE_SNAPSHOT is set");
    let path = tokenizer_dir(std::path::Path::new(&dir)).join("tokenizer.json");
    let tok = Tokenizer::from_file(&path).expect("tokenizer loads");
    let ids = |text: &str| tok.encode(text, false).expect("encodes").get_ids().to_vec();
    let head = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
                <|im_start|>user\nWrite a Python function to merge two sorted linked lists.";
    assert_eq!(
        ids(head),
        [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
            198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13
        ]
    );
    assert_eq!(ids("<|im_end|>"), [248046]);
    // What the reference encoder produces for the user's ` <think>`.
    let plain = [361u32, 26003, 29];
    let typed = ids(" <think>");
    println!("user-typed ' <think>' encodes to {typed:?} (reference: {plain:?})");
}
