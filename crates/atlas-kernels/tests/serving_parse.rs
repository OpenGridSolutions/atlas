// SPDX-License-Identifier: AGPL-3.0-only

//! `[serving].sessions` in MODEL.toml: the number of sessions the server
//! keeps warm in the KV pool for a model (the context window per session
//! is derived from it at load time). Exercises the build-script parser
//! directly, so it runs without compiled kernel targets.

#[path = "../build_serving.rs"]
mod build_serving;

use build_serving::{
    parse_serving, serving_concurrency, serving_decode_graphs_multiseq,
    serving_moe_prefill_transpose, serving_sessions,
};

fn kernel_dir(model: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../kernels/gb10")
        .join(model)
}

#[test]
fn sessions_are_read_from_the_serving_section() {
    let toml = "[model]\nname = \"x\"\n\n[serving]\nsessions = 11\n";
    assert_eq!(serving_sessions(toml, "test"), Some(11));
}

#[test]
fn absent_section_means_no_session_count() {
    assert_eq!(serving_sessions("[model]\nname = \"x\"\n", "test"), None);
}

/// Speech and image models declare a `[serving]` section without sessions.
#[test]
fn section_without_sessions_means_no_session_count() {
    assert_eq!(
        serving_sessions("[serving]\nconcurrency = 16\n", "test"),
        None
    );
}

#[test]
#[should_panic(expected = "[serving].sessions must be an integer")]
fn non_integer_sessions_is_a_build_error() {
    serving_sessions("[serving]\nsessions = \"many\"\n", "test");
}

#[test]
#[should_panic(expected = "[serving].sessions must be at least 1")]
fn zero_sessions_is_a_build_error() {
    serving_sessions("[serving]\nsessions = 0\n", "test");
}

#[test]
#[should_panic(expected = "unknown key [serving].session ")]
fn misspelled_serving_key_is_a_build_error() {
    serving_sessions("[serving]\nsession = 4\n", "test");
}

#[test]
fn moe_prefill_transpose_is_read_from_the_serving_section() {
    let toml = "[serving]\nsessions = 11\nmoe_prefill_transpose = false\n";
    assert_eq!(serving_moe_prefill_transpose(toml, "test"), Some(false));
    assert_eq!(serving_sessions(toml, "test"), Some(11));
}

#[test]
fn absent_moe_prefill_transpose_leaves_the_decision_to_the_loader() {
    let toml = "[serving]\nsessions = 11\n";
    assert_eq!(serving_moe_prefill_transpose(toml, "test"), None);
    assert_eq!(
        serving_moe_prefill_transpose("[model]\nname = \"x\"\n", "test"),
        None
    );
}

#[test]
fn concurrency_is_read_from_the_serving_section() {
    let toml = "[serving]\nsessions = 11\nconcurrency = 2\n";
    assert_eq!(serving_concurrency(toml, "test"), Some(2));
    assert_eq!(serving_sessions(toml, "test"), Some(11));
}

#[test]
fn absent_concurrency_means_no_value() {
    assert_eq!(
        serving_concurrency("[serving]\nsessions = 11\n", "test"),
        None
    );
    assert_eq!(serving_concurrency("[model]\nname = \"x\"\n", "test"), None);
}

#[test]
#[should_panic(expected = "[serving].concurrency must be at least 1")]
fn zero_concurrency_is_a_build_error() {
    serving_concurrency("[serving]\nsessions = 4\nconcurrency = 0\n", "test");
}

#[test]
#[should_panic(expected = "[serving].moe_prefill_transpose must be true or false")]
fn non_boolean_moe_prefill_transpose_is_a_build_error() {
    serving_moe_prefill_transpose(
        "[serving]\nsessions = 4\nmoe_prefill_transpose = 0\n",
        "test",
    );
}

/// Every token-serving target of the GB10 deployment declares its session
/// count; the non-token models (speech, image) have none.
#[test]
fn deployment_targets_declare_sessions() {
    for model in [
        "qwen3-next-80b-a3b",
        "qwen3-vl-30b-a3b",
        "qwen3.8-flash-next",
        "qwen4-35b-a3b",
        "chandra-ocr-2",
        "qwen3-dense-8b",
        "qwen3-vl-dense-8b",
        "translategemma-12b",
    ] {
        assert!(
            parse_serving(&kernel_dir(model)).sessions.is_some(),
            "kernels/gb10/{model}/MODEL.toml has no [serving].sessions"
        );
    }
    for model in ["whisper-large-v3", "qwen-image-2.1"] {
        assert_eq!(
            parse_serving(&kernel_dir(model)).sessions,
            None,
            "kernels/gb10/{model}/MODEL.toml: a non-token model has no sessions"
        );
    }
}

/// The 80B's transposed MoE copies (40.5 GiB) would take most of its KV
/// pool, so its MODEL.toml pins the decision instead of leaving it to the
/// free memory at load time.
#[test]
fn qwen3_next_80b_pins_moe_prefill_transpose_off() {
    assert_eq!(
        parse_serving(&kernel_dir("qwen3-next-80b-a3b")).moe_prefill_transpose,
        Some(false)
    );
}

/// Every served target tells clients how many requests to send at once,
/// the non-token models included.
#[test]
fn deployment_targets_declare_concurrency() {
    for model in [
        "qwen3-next-80b-a3b",
        "qwen3-vl-30b-a3b",
        "qwen3.8-flash-next",
        "qwen4-35b-a3b",
        "chandra-ocr-2",
        "qwen3-dense-8b",
        "qwen3-vl-dense-8b",
        "translategemma-12b",
        "whisper-large-v3",
        "qwen-image-2.1",
    ] {
        assert!(
            parse_serving(&kernel_dir(model)).concurrency.is_some(),
            "kernels/gb10/{model}/MODEL.toml has no [serving].concurrency"
        );
    }
}

#[test]
fn decode_graphs_multiseq_is_read_from_the_serving_section() {
    let toml = "[serving]\nsessions = 11\ndecode_graphs_multiseq = true\n";
    assert_eq!(serving_decode_graphs_multiseq(toml, "test"), Some(true));
    assert_eq!(
        serving_decode_graphs_multiseq("[serving]\nsessions = 11\n", "test"),
        None
    );
}

#[test]
#[should_panic(expected = "[serving].decode_graphs_multiseq must be true or false")]
fn non_boolean_decode_graphs_multiseq_is_a_build_error() {
    serving_decode_graphs_multiseq("[serving]\ndecode_graphs_multiseq = 1\n", "test");
}

/// Chandra is the only model released for graph replay of batched decode
/// steps; every other target keeps the eager path until it was compared.
#[test]
fn only_chandra_replays_batched_decode_as_a_graph() {
    assert_eq!(
        parse_serving(&kernel_dir("chandra-ocr-2")).decode_graphs_multiseq,
        Some(true)
    );
    for model in ["qwen3-next-80b-a3b", "qwen4-35b-a3b", "qwen3-vl-30b-a3b"] {
        assert_eq!(
            parse_serving(&kernel_dir(model)).decode_graphs_multiseq,
            None,
            "kernels/gb10/{model}/MODEL.toml"
        );
    }
}
