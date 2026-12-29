// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

#[test]
fn a_wrong_model_request_is_the_clients_error_not_the_nodes() {
    // The peer holds the cluster's model; the client asked for another.
    assert_eq!(
        peer_verdict(Some("model_not_loaded"), Some("m"), Some("m")),
        PeerVerdict::Deliver
    );
}

#[test]
fn a_node_without_the_clusters_model_is_bypassed() {
    assert!(matches!(
        peer_verdict(Some("model_not_loaded"), Some("old"), Some("m")),
        PeerVerdict::Reroute(_)
    ));
    assert!(matches!(
        peer_verdict(Some("model_not_loaded"), None, Some("m")),
        PeerVerdict::Reroute(_)
    ));
    // Before the first switch nodes may hold different models: try on.
    assert!(matches!(
        peer_verdict(Some("model_not_loaded"), Some("a"), None),
        PeerVerdict::Reroute(_)
    ));
    assert!(matches!(
        peer_verdict(Some("model_switching"), None, Some("m")),
        PeerVerdict::Reroute(_)
    ));
}

#[test]
fn ordinary_answers_and_errors_are_delivered() {
    assert_eq!(peer_verdict(None, None, Some("m")), PeerVerdict::Deliver);
    assert_eq!(
        peer_verdict(Some("model_not_found"), None, Some("m")),
        PeerVerdict::Deliver
    );
}

#[tokio::test]
async fn no_node_is_a_503_with_retry_after() {
    let resp = no_node_available(None);
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(resp.headers().contains_key(axum::http::header::RETRY_AFTER));
    let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["code"], "no_node_available");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/admin/models/switch")
    );
}

// ── End to end: client → master → worker over real sockets ──

use std::sync::atomic::Ordering;

use axum::Router;
use axum::body::Bytes;
use axum::http::{HeaderMap, Method};

use crate::cluster::forward::PeerHttp;
use crate::cluster::forward::tests::serve;
use crate::cluster::master::tests::{Cluster, cluster};

/// The master as an HTTP server: the routing core in front of a handler
/// that stands for the master's own engine.
async fn master_url(c: &Cluster) -> String {
    let (master, local) = (Arc::clone(&c.master), c.local.clone());
    let app = Router::new()
        .fallback(|req: Request| async move {
            axum::Json(serde_json::json!({
                "served_by": "dgx1",
                "path": req.uri().path(),
            }))
        })
        .layer(axum::middleware::from_fn(
            move |req: Request, next: Next| {
                let (master, local) = (Arc::clone(&master), local.clone());
                async move { route(&master, local.as_ref(), 1 << 20, req, |r| next.run(r)).await }
            },
        ));
    serve(app).await
}

struct Answer {
    status: StatusCode,
    code: Option<String>,
    json: serde_json::Value,
}

async fn call(base: &str, method: Method, path: &str, session: Option<&str>, body: &str) -> Answer {
    let mut headers = HeaderMap::new();
    if let Some(s) = session {
        headers.insert("x-atlas-session", s.parse().unwrap());
    }
    let resp = PeerHttp::default()
        .forward(
            base,
            &method,
            path,
            &headers,
            Bytes::from(body.to_string()),
            "test-client",
        )
        .await
        .unwrap();
    let status = resp.status();
    let code = resp
        .headers()
        .get(ERROR_CODE_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    Answer {
        status,
        code,
        json: serde_json::from_slice(&bytes).unwrap_or_default(),
    }
}

async fn switched(names: &[&'static str]) -> (Cluster, String) {
    let c = cluster(names).await;
    let report = c
        .master
        .switch_cluster(c.local.clone(), "m".into(), None, false)
        .await
        .unwrap();
    assert!(report.ok());
    let url = master_url(&c).await;
    (c, url)
}

const CHAT: &str = r#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#;

#[tokio::test]
async fn a_session_id_meets_the_node_that_issued_it() {
    let (_c, url) = switched(&["dgx002", "dgx003"]).await;
    for node in ["dgx002", "dgx003", "dgx1"] {
        let sid = format!("sess_{node}-0001");
        for _ in 0..3 {
            let a = call(&url, Method::POST, "/v1/chat/completions", Some(&sid), CHAT).await;
            assert_eq!(a.status, StatusCode::OK);
            assert_eq!(a.json["served_by"], node, "session {sid}");
        }
    }
}

#[tokio::test]
async fn stored_objects_are_fetched_from_the_node_in_their_id() {
    let (_c, url) = switched(&["dgx002"]).await;
    let a = call(&url, Method::GET, "/v1/responses/resp_dgx002-77", None, "").await;
    assert_eq!(a.json["served_by"], "dgx002");
    assert_eq!(a.json["path"], "/v1/responses/resp_dgx002-77");
    let a = call(&url, Method::GET, "/convert/dgx1-abcdef", None, "").await;
    assert_eq!(a.json["served_by"], "dgx1");
}

#[tokio::test]
async fn a_conversation_without_a_session_id_stays_on_one_node() {
    let (_c, url) = switched(&["dgx002", "dgx003"]).await;
    let turn = |n: usize| {
        let mut msgs = vec![serde_json::json!({"role":"user","content":"first question"})];
        for i in 0..n {
            msgs.push(serde_json::json!({"role":"assistant","content":format!("a{i}")}));
            msgs.push(serde_json::json!({"role":"user","content":format!("q{i}")}));
        }
        serde_json::json!({"model":"m","messages":msgs}).to_string()
    };
    let first = call(&url, Method::POST, "/v1/chat/completions", None, &turn(0)).await;
    let node = first.json["served_by"].clone();
    for n in 1..6 {
        let a = call(&url, Method::POST, "/v1/chat/completions", None, &turn(n)).await;
        assert_eq!(a.json["served_by"], node, "turn {n}");
    }
}

#[tokio::test]
async fn a_dead_node_costs_a_recompute_not_an_error() {
    let (c, url) = switched(&["dgx002", "dgx003"]).await;
    // dgx002 dies after the switch: point its entry at a closed port.
    let dead = crate::cluster::forward::tests::dead_url().await;
    let cfg = crate::cluster::config::ClusterConfig {
        role: crate::cluster::config::Role::Master,
        node_name: "dgx1".into(),
        peers: vec![
            crate::cluster::config::Peer {
                name: "dgx002".into(),
                url: dead,
            },
            c.master.nodes.peer("dgx003").unwrap().peer.clone(),
        ],
    };
    let dir = tempfile::tempdir().unwrap();
    let store =
        Arc::new(crate::cluster::desired::DesiredStore::open(&dir.path().join("s.json")).unwrap());
    store.set_model(Some("m"), false).unwrap();
    let master = Master::new(&cfg, store, PeerHttp::new(Duration::from_millis(300)));
    for n in ["dgx002", "dgx003"] {
        master.nodes.set_status(
            n,
            crate::cluster::nodes::PeerStatus {
                reachable: true,
                serving: true,
                model: Some("m".into()),
                sidecar: None,
                condition: Some("ready".into()),
                last_error: None,
            },
        );
    }
    let c2 = Cluster {
        master: Arc::clone(&master),
        ..c
    };
    let _ = url;
    let url = master_url(&c2).await;
    let a = call(
        &url,
        Method::POST,
        "/v1/chat/completions",
        Some("sess_dgx002-1"),
        CHAT,
    )
    .await;
    assert_eq!(a.status, StatusCode::OK);
    assert_ne!(a.json["served_by"], "dgx002");
    let st = master.nodes.peer("dgx002").unwrap().status();
    assert!(!st.serving && !st.reachable, "taken out of rotation");
}

#[tokio::test]
async fn a_restarted_worker_is_bypassed_until_it_has_the_model_again() {
    let (c, url) = switched(&["dgx002"]).await;
    *c.workers[0].model.lock() = None; // restarted: empty arena
    let a = call(
        &url,
        Method::POST,
        "/v1/chat/completions",
        Some("sess_dgx002-1"),
        CHAT,
    )
    .await;
    assert_eq!(a.status, StatusCode::OK, "the client sees no error");
    assert_eq!(a.json["served_by"], "dgx1");
    assert_eq!(c.workers[0].requests.load(Ordering::Acquire), 1);
    assert!(!c.master.nodes.peer("dgx002").unwrap().status().serving);
    // Out of rotation: the next request does not even try it.
    call(
        &url,
        Method::POST,
        "/v1/chat/completions",
        Some("sess_dgx002-1"),
        CHAT,
    )
    .await;
    assert_eq!(c.workers[0].requests.load(Ordering::Acquire), 1);
}

#[tokio::test]
async fn asking_for_another_model_is_answered_409_and_costs_no_node() {
    let (c, url) = switched(&["dgx002"]).await;
    let other = r#"{"model":"other","messages":[{"role":"user","content":"x"}]}"#;
    let a = call(
        &url,
        Method::POST,
        "/v1/chat/completions",
        Some("sess_dgx002-1"),
        other,
    )
    .await;
    assert_eq!(a.status, StatusCode::CONFLICT);
    assert_eq!(a.code.as_deref(), Some("model_not_loaded"));
    assert_eq!(a.json["loaded_model"], "m");
    assert!(c.master.nodes.peer("dgx002").unwrap().status().serving);
}

#[tokio::test]
async fn work_is_refused_while_the_cluster_switches_but_status_stays_reachable() {
    let (c, url) = switched(&["dgx002"]).await;
    c.workers[0].switch_delay_ms.store(400, Ordering::Release);
    let (master, local) = (Arc::clone(&c.master), c.local.clone());
    let running =
        tokio::spawn(async move { master.switch_cluster(local, "m2".into(), None, false).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let a = call(&url, Method::POST, "/v1/chat/completions", None, CHAT).await;
    assert_eq!(a.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(a.code.as_deref(), Some("model_switching"));
    assert_eq!(a.json["switching_to"], "m2");
    // Not work: answered by the master itself, switch or not.
    let h = call(&url, Method::GET, "/health", None, "").await;
    assert_eq!(h.json["served_by"], "dgx1");
    assert!(running.await.unwrap().unwrap().ok());
    // Reopened on the new model.
    let chat2 = r#"{"model":"m2","messages":[{"role":"user","content":"hello"}]}"#;
    let a = call(&url, Method::POST, "/v1/chat/completions", None, chat2).await;
    assert_eq!(a.status, StatusCode::OK);
}

#[tokio::test]
async fn a_cluster_without_a_serving_node_answers_503() {
    let c = cluster(&["dgx002"]).await; // never switched, nothing loaded
    let url = master_url(&c).await;
    let a = call(&url, Method::POST, "/v1/chat/completions", None, CHAT).await;
    assert_eq!(a.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(a.json["error"]["code"], "no_node_available");
}

#[tokio::test]
async fn new_sessions_spread_over_all_nodes() {
    let (_c, url) = switched(&["dgx002", "dgx003"]).await;
    let mut seen = std::collections::HashSet::new();
    for i in 0..40 {
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": format!("conversation {i}")}],
        })
        .to_string();
        let a = call(&url, Method::POST, "/v1/chat/completions", None, &body).await;
        seen.insert(a.json["served_by"].as_str().unwrap().to_string());
    }
    assert_eq!(
        seen.len(),
        3,
        "master and both workers take sessions: {seen:?}"
    );
}
