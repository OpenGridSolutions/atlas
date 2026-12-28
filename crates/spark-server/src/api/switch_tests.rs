// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

#[test]
fn request_needs_a_model_and_takes_an_optional_bound() {
    assert_eq!(
        parse_request(br#"{"model":"a/b"}"#).unwrap(),
        SwitchRequest {
            model: "a/b".into(),
            drain_max_s: None,
            sidecars: false,
            role: None,
        }
    );
    assert_eq!(
        parse_request(br#"{"model":"a/b","drain_max_s":30}"#)
            .unwrap()
            .drain_max_s,
        Some(30)
    );
    assert!(parse_request(b"{}").is_err());
    assert!(parse_request(br#"{"model":" "}"#).is_err());
    // A typo must not silently turn a bounded wait into an unbounded one.
    assert!(parse_request(br#"{"model":"a","drain_max":30}"#).is_err());
}

#[test]
fn request_says_whether_the_model_takes_sidecars_and_its_role() {
    let with = parse_request(br#"{"model":"a/b","sidecars":true}"#).unwrap();
    assert!(with.sidecars && with.role.is_none());
    let main = parse_request(br#"{"model":"a/ocr","role":"main"}"#).unwrap();
    assert_eq!(main.role, Some(SwitchRole::Main));
    assert!(!main.sidecars);
    // Only "main" is a role; a sidecar needs no word for it.
    assert!(parse_request(br#"{"model":"a","role":"sidecar"}"#).is_err());
    assert!(parse_request(br#"{"model":"a","sidecars":"yes"}"#).is_err());
}

#[test]
fn refusals_map_to_distinct_statuses() {
    assert_eq!(
        SwitchRefusal::Busy { target: "x".into() }.status(),
        StatusCode::CONFLICT
    );
    assert_eq!(
        SwitchRefusal::NotRegistered { available: vec![] }.status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        SwitchRefusal::Unavailable.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let msg = SwitchRefusal::NotRegistered {
        available: vec!["m1".into(), "m2".into()],
    }
    .message("zz");
    assert!(msg.contains("zz") && msg.contains("m1, m2"));
}

#[test]
fn outcome_body_names_the_node() {
    let o = SwitchOutcome {
        target: "m".into(),
        ok: false,
        duration_ms: 1200,
        aborted_requests: 1,
        error: Some("boom".into()),
    };
    let v = outcome_body("dgx002", Some(2), &o);
    assert_eq!(v["node"], "dgx002");
    assert_eq!(v["concurrency"], 2);
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"], "boom");
    assert_eq!(v["aborted_requests"], 1);
}

/// Every refusal of a switch carries its code as a header too — a
/// client that retries on `switch_in_progress` need not read the body.
#[test]
fn a_refused_switch_names_its_code_in_the_header() {
    let resp = SwitchRefusal::Busy { target: "x".into() }.into_response("dgx1", "y");
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(
        resp.headers()[crate::cluster::middleware::ERROR_CODE_HEADER],
        "switch_in_progress"
    );
}
