// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::Arc;
use std::time::Duration;

use super::*;

#[test]
fn work_is_admitted_until_a_switch_begins() {
    let s = Arc::new(SwitchState::default());
    let g1 = s.try_enter().expect("idle node admits work");
    assert_eq!(s.inflight(), 1);
    let claim = s.begin("model-b").expect("no switch running");
    // The request admitted before the switch keeps running …
    assert_eq!(s.inflight(), 1);
    // … new work is refused and names the target.
    let refused = s.try_enter().err().expect("refused while switching");
    assert_eq!(refused.target, "model-b");
    drop(g1);
    assert_eq!(s.inflight(), 0);
    claim.finish(0, None);
    assert!(s.try_enter().is_ok(), "node reopens after the switch");
}

#[test]
fn a_second_switch_is_rejected_while_one_runs() {
    let s = Arc::new(SwitchState::default());
    let claim = s.begin("model-b").unwrap();
    let busy = s.begin("model-c").err().expect("second switch refused");
    assert_eq!(busy.target, "model-b");
    // The refused call must not overwrite what was asked for.
    assert_eq!(s.desired().as_deref(), Some("model-b"));
    claim.finish(0, None);
    assert!(s.begin("model-c").is_ok());
}

#[test]
fn outcome_is_recorded_and_desired_survives_a_failure() {
    let s = Arc::new(SwitchState::default());
    let claim = s.begin("model-b").unwrap();
    let out = claim.finish(2, Some("load failed".into()));
    assert!(!out.ok);
    assert_eq!(out.aborted_requests, 2);
    assert_eq!(s.last().unwrap(), out);
    assert_eq!(s.desired().as_deref(), Some("model-b"));
    assert!(s.switching_to().is_none());
}

#[test]
fn a_dropped_claim_reopens_the_node() {
    let s = Arc::new(SwitchState::default());
    drop(s.begin("model-b").unwrap());
    assert!(s.switching_to().is_none());
    assert!(s.try_enter().is_ok());
    let last = s.last().unwrap();
    assert!(!last.ok);
    assert!(last.error.unwrap().contains("interrupted"));
}

#[tokio::test]
async fn wait_idle_returns_when_the_last_request_ends() {
    let s = Arc::new(SwitchState::default());
    let g = s.try_enter().unwrap();
    let s2 = Arc::clone(&s);
    let waiter = tokio::spawn(async move { s2.wait_idle(None).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        !waiter.is_finished(),
        "unbounded wait holds while in flight"
    );
    drop(g);
    let left = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("wait ends once idle")
        .unwrap();
    assert_eq!(left, 0);
}

#[tokio::test]
async fn wait_idle_with_a_bound_reports_what_is_still_running() {
    let s = Arc::new(SwitchState::default());
    let _g1 = s.try_enter().unwrap();
    let _g2 = s.try_enter().unwrap();
    let left = s.wait_idle(Some(Duration::from_millis(40))).await;
    assert_eq!(left, 2);
}

#[test]
fn node_condition_follows_desired_and_loaded() {
    use NodeCondition::*;
    assert_eq!(condition(true, Some("a"), Some("a")), Switching);
    assert_eq!(condition(false, Some("a"), Some("a")), Ready);
    assert_eq!(condition(false, Some("b"), Some("a")), SwitchFailed);
    assert_eq!(condition(false, Some("b"), None), SwitchFailed);
    // Boot model without a switch call yet.
    assert_eq!(condition(false, None, Some("a")), Ready);
    assert_eq!(condition(false, None, None), NoModel);
}

#[test]
fn only_model_work_counts_as_in_flight() {
    use axum::http::Method;
    for p in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/ocr",
        "/v1/embeddings",
        "/v1/audio/transcriptions",
        "/v1/images/generations",
        "/convert",
    ] {
        assert!(is_work_request(&Method::POST, p), "{p}");
    }
    // Reachable during a switch: status, health, polling, stored objects.
    assert!(!is_work_request(&Method::GET, "/health"));
    assert!(!is_work_request(&Method::POST, "/admin/models/switch"));
    assert!(!is_work_request(&Method::GET, "/admin/models/switch"));
    assert!(!is_work_request(&Method::GET, "/convert/abc"));
    assert!(!is_work_request(&Method::GET, "/v1/models"));
    assert!(!is_work_request(&Method::GET, "/v1/responses/resp_1"));
    // The session probe is read-only and answers for whatever is loaded.
    assert!(!is_work_request(&Method::POST, "/v1/atlas/session/state"));
    assert!(!is_work_request(
        &Method::POST,
        "/internal/observe/selftest"
    ));
}

#[test]
fn status_document_names_target_and_stage() {
    let s = Arc::new(SwitchState::default());
    let _g = s.try_enter().unwrap();
    let claim = s.begin("model-b").unwrap();
    claim.set_stage(SwitchStage::Loading);
    let j = s.status_json(Some("model-a"));
    assert_eq!(j["desired_model"], "model-b");
    assert_eq!(j["loaded_model"], "model-a");
    assert_eq!(j["in_flight_requests"], 1);
    assert_eq!(j["switch"]["target"], "model-b");
    assert_eq!(j["switch"]["stage"], "loading");
    claim.finish(0, None);
    let j = s.status_json(Some("model-b"));
    assert!(j["switch"].is_null());
    assert_eq!(j["last_switch"]["ok"], true);
}
