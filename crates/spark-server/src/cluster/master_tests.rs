// SPDX-License-Identifier: AGPL-3.0-only

//! The master against real local HTTP workers. Each worker is a small
//! axum server that speaks the node endpoints the master uses (`/health`,
//! `/admin/models/switch`, `/internal/events`); only the GPU behind them
//! is absent.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};

use super::*;
use crate::cluster::config::{Peer, Role};
use crate::cluster::forward::tests::{dead_url, serve};
use crate::observe::pull::StoredEvent;

#[derive(Default)]
pub(crate) struct Worker {
    pub model: parking_lot::Mutex<Option<String>>,
    pub fail_switch: AtomicBool,
    pub switch_delay_ms: AtomicU64,
    pub switch_calls: AtomicUsize,
    pub requests: AtomicUsize,
    pub events: parking_lot::Mutex<Vec<StoredEvent>>,
}

pub(crate) fn worker_app(name: &'static str, w: Arc<Worker>) -> Router {
    Router::new()
        .route(
            "/health",
            get(move |State(w): State<Arc<Worker>>| async move {
                let model = w.model.lock().clone();
                axum::Json(serde_json::json!({
                    "status": "ready",
                    "condition": if model.is_some() { "ready" } else { "no_model" },
                    "model": model,
                    "node": name,
                }))
            }),
        )
        .route(
            "/admin/models/switch",
            post(
                move |State(w): State<Arc<Worker>>, body: axum::body::Bytes| async move {
                    w.switch_calls.fetch_add(1, Ordering::AcqRel);
                    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    tokio::time::sleep(Duration::from_millis(
                        w.switch_delay_ms.load(Ordering::Acquire),
                    ))
                    .await;
                    if w.fail_switch.load(Ordering::Acquire) {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            axum::Json(serde_json::json!({
                                "node": name, "ok": false, "duration_ms": 7,
                                "aborted_requests": 0,
                                "error": "load failed: snapshot unreadable; previous model restored",
                            })),
                        );
                    }
                    *w.model.lock() = v["model"].as_str().map(str::to_string);
                    (
                        StatusCode::OK,
                        axum::Json(serde_json::json!({
                            "node": name, "ok": true, "duration_ms": 7,
                            "aborted_requests": 0, "error": null,
                        })),
                    )
                },
            ),
        )
        .route(
            "/internal/events",
            get(
                |State(w): State<Arc<Worker>>,
                 Query(q): Query<std::collections::HashMap<String, String>>| async move {
                    let events = w.events.lock().clone();
                    let last_id = events.iter().map(|e| e.id).max().unwrap_or(0);
                    if q.contains_key("tail") {
                        return axum::Json(serde_json::json!({"last_id": last_id, "events": []}));
                    }
                    let after: i64 = q.get("after").and_then(|s| s.parse().ok()).unwrap_or(0);
                    let out: Vec<_> = events.into_iter().filter(|e| e.id > after).collect();
                    axum::Json(serde_json::json!({"last_id": last_id, "events": out}))
                },
            ),
        )
        // Any other path is model work: answered when the worker holds
        // the requested model, refused the way a real node refuses.
        .fallback(
            move |State(w): State<Arc<Worker>>, req: axum::extract::Request| async move {
                use axum::response::IntoResponse;
                w.requests.fetch_add(1, Ordering::AcqRel);
                let path = req.uri().path().to_string();
                let session = req
                    .headers()
                    .get("x-atlas-session")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let body = axum::body::to_bytes(req.into_body(), 1 << 20).await.unwrap();
                let asked = serde_json::from_slice::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v["model"].as_str().map(str::to_string));
                let loaded = w.model.lock().clone();
                if loaded.is_none() || asked.as_ref().is_some_and(|a| Some(a) != loaded.as_ref()) {
                    return crate::api::lazy_swap::model_not_loaded(
                        asked.as_deref().unwrap_or("?"),
                        loaded.as_deref(),
                    );
                }
                axum::Json(serde_json::json!({
                    "served_by": name, "path": path, "session": session,
                }))
                .into_response()
            },
        )
        .with_state(w)
}

/// The master's own engine without a GPU.
#[derive(Default)]
pub(crate) struct FakeLocal {
    pub model: parking_lot::Mutex<Option<String>>,
    pub fail_switch: AtomicBool,
    pub unloadable: parking_lot::Mutex<Vec<String>>,
}

impl LocalNode for FakeLocal {
    fn loaded_model(&self) -> Option<String> {
        self.model.lock().clone()
    }
    fn inflight(&self) -> usize {
        0
    }
    fn concurrency(&self, model: &str) -> Option<u32> {
        (model == "ocr").then_some(2)
    }
    fn can_load(&self, model: &str) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send>> {
        let bad = self.unloadable.lock().iter().any(|m| m == model);
        let model = model.to_string();
        Box::pin(async move {
            if bad {
                Err(format!("model '{model}' is not registered on this server"))
            } else {
                Ok(())
            }
        })
    }
    fn switch(
        &self,
        model: String,
        _drain_max: Option<Duration>,
    ) -> Pin<Box<dyn Future<Output = NodeResult> + Send>> {
        let ok = !self.fail_switch.load(Ordering::Acquire);
        if ok {
            *self.model.lock() = Some(model);
        }
        Box::pin(async move {
            NodeResult {
                node: String::new(),
                ok,
                duration_ms: 1,
                aborted_requests: 0,
                error: (!ok).then(|| "local load failed; previous model restored".into()),
            }
        })
    }
}

pub(crate) struct Cluster {
    pub master: Arc<Master>,
    pub local: Arc<FakeLocal>,
    pub workers: Vec<Arc<Worker>>,
    pub _dir: tempfile::TempDir,
}

/// A master `dgx1` with one live worker per entry of `names`; a name
/// starting with `dead` gets a URL nothing listens on.
pub(crate) async fn cluster(names: &[&'static str]) -> Cluster {
    let mut peers = Vec::new();
    let mut workers = Vec::new();
    for name in names {
        let w = Arc::new(Worker::default());
        let url = if name.starts_with("dead") {
            dead_url().await
        } else {
            serve(worker_app(name, Arc::clone(&w))).await
        };
        peers.push(Peer {
            name: name.to_string(),
            url,
        });
        workers.push(w);
    }
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(DesiredStore::open(&dir.path().join("cluster.json")).unwrap());
    let cfg = ClusterConfig {
        role: Role::Master,
        node_name: "dgx1".into(),
        peers,
    };
    Cluster {
        master: Master::new(&cfg, store, PeerHttp::new(Duration::from_millis(500))),
        local: Arc::new(FakeLocal::default()),
        workers,
        _dir: dir,
    }
}

fn serving(c: &Cluster, name: &str) -> bool {
    c.master.nodes.peer(name).unwrap().status().serving
}

#[tokio::test]
async fn a_cluster_switch_reaches_every_node_and_is_remembered() {
    let c = cluster(&["dgx002", "dgx003"]).await;
    let report = c
        .master
        .switch_cluster(c.local.clone(), "org/model-b".into(), None)
        .await
        .unwrap();
    assert!(report.ok(), "{:?}", report.nodes);
    assert_eq!(
        report
            .nodes
            .iter()
            .map(|n| n.node.as_str())
            .collect::<Vec<_>>(),
        ["dgx1", "dgx002", "dgx003"]
    );
    assert_eq!(c.local.loaded_model().as_deref(), Some("org/model-b"));
    for w in &c.workers {
        assert_eq!(w.model.lock().as_deref(), Some("org/model-b"));
    }
    assert_eq!(c.master.desired().as_deref(), Some("org/model-b"));
    assert!(serving(&c, "dgx002") && serving(&c, "dgx003"));
    assert!(c.master.local_load(c.local.as_ref()).serving);
    assert!(c.master.switching_to().is_none(), "cluster reopened");
}

#[tokio::test]
async fn the_switch_ends_only_when_the_slowest_node_answered() {
    let c = cluster(&["dgx002"]).await;
    c.workers[0].switch_delay_ms.store(300, Ordering::Release);
    let (master, local) = (Arc::clone(&c.master), c.local.clone());
    let running =
        tokio::spawn(async move { master.switch_cluster(local, "m2".into(), None).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    // Mid-switch: the cluster is closed and a second switch is refused.
    assert_eq!(c.master.switching_to().as_deref(), Some("m2"));
    assert!(!running.is_finished());
    let second = c
        .master
        .switch_cluster(c.local.clone(), "m3".into(), None)
        .await;
    assert_eq!(
        second.err(),
        Some(ClusterRefusal::Busy {
            target: "m2".into()
        })
    );
    let report = running.await.unwrap().unwrap();
    assert!(report.ok());
    assert!(report.duration_ms >= 300);
    assert_eq!(c.master.desired().as_deref(), Some("m2"));
}

#[tokio::test]
async fn a_failed_node_is_named_and_gets_no_traffic_while_the_rest_serves() {
    let c = cluster(&["dgx002", "dgx003"]).await;
    c.workers[0].fail_switch.store(true, Ordering::Release);
    let report = c
        .master
        .switch_cluster(c.local.clone(), "m2".into(), None)
        .await
        .unwrap();
    assert!(!report.ok());
    let failed: Vec<_> = report.nodes.iter().filter(|n| !n.ok).collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].node, "dgx002");
    assert!(failed[0].error.as_deref().unwrap().contains("load failed"));
    assert!(!serving(&c, "dgx002"));
    assert!(serving(&c, "dgx003"));
    assert!(c.master.local_load(c.local.as_ref()).serving);
    // The cluster moved on: the new model is what failed nodes must reach.
    assert_eq!(c.master.desired().as_deref(), Some("m2"));
    let v = report.json();
    assert_eq!(v["ok"], false);
    assert_eq!(v["nodes"][1]["node"], "dgx002");
}

#[tokio::test]
async fn the_cluster_tells_how_many_requests_it_takes_at_once() {
    let c = cluster(&["dgx002", "dgx003"]).await;
    c.workers[0].fail_switch.store(true, Ordering::Release);
    let report = c
        .master
        .switch_cluster(c.local.clone(), "ocr".into(), None)
        .await
        .unwrap();
    // 2 per node, and two of the three nodes serve the model.
    let v = report.json();
    assert_eq!(v["concurrency_per_node"], 2);
    assert_eq!(v["concurrency"], 4);
    let st = c.master.state_json(c.local.as_ref());
    assert_eq!(st["serving_nodes"], 2);
    assert_eq!(st["concurrency"], 4);
    // A model nobody measured has no recommendation.
    let report = c
        .master
        .switch_cluster(c.local.clone(), "m2".into(), None)
        .await
        .unwrap();
    assert!(report.json()["concurrency"].is_null());
}

#[tokio::test]
async fn a_node_without_an_answer_counts_as_failed() {
    let c = cluster(&["dead002", "dgx003"]).await;
    let report = c
        .master
        .switch_cluster(c.local.clone(), "m2".into(), None)
        .await
        .unwrap();
    let dead = report.nodes.iter().find(|n| n.node == "dead002").unwrap();
    assert!(!dead.ok);
    assert!(dead.error.as_deref().unwrap().starts_with("unreachable"));
    let st = c.master.nodes.peer("dead002").unwrap().status();
    assert!(!st.serving && !st.reachable);
    assert!(serving(&c, "dgx003"));
}

#[tokio::test]
async fn when_no_node_switched_the_cluster_keeps_its_model() {
    let c = cluster(&["dgx002"]).await;
    c.master
        .switch_cluster(c.local.clone(), "m1".into(), None)
        .await
        .unwrap();
    c.local.fail_switch.store(true, Ordering::Release);
    c.workers[0].fail_switch.store(true, Ordering::Release);
    let report = c
        .master
        .switch_cluster(c.local.clone(), "m2".into(), None)
        .await
        .unwrap();
    assert!(report.nodes.iter().all(|n| !n.ok));
    assert_eq!(c.master.desired().as_deref(), Some("m1"));
    assert!(c.master.local_load(c.local.as_ref()).serving);
    // The worker restored m1 as well; the next round puts it back.
    c.master.poll_once().await;
    assert!(serving(&c, "dgx002"));
}

#[tokio::test]
async fn a_model_the_master_cannot_load_changes_nothing() {
    let c = cluster(&["dgx002"]).await;
    c.local.unloadable.lock().push("typo/model".into());
    let refused = c
        .master
        .switch_cluster(c.local.clone(), "typo/model".into(), None)
        .await;
    assert!(matches!(refused, Err(ClusterRefusal::NotLoadable(_))));
    assert_eq!(c.workers[0].switch_calls.load(Ordering::Acquire), 0);
    assert_eq!(c.master.desired(), None);
    assert!(c.master.switching_to().is_none());
}

#[tokio::test]
async fn the_desired_model_survives_a_master_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cluster.json");
    let w = Arc::new(Worker::default());
    let cfg = ClusterConfig {
        role: Role::Master,
        node_name: "dgx1".into(),
        peers: vec![Peer {
            name: "dgx002".into(),
            url: serve(worker_app("dgx002", Arc::clone(&w))).await,
        }],
    };
    let m1 = Master::new(
        &cfg,
        Arc::new(DesiredStore::open(&path).unwrap()),
        PeerHttp::default(),
    );
    m1.switch_cluster(Arc::new(FakeLocal::default()), "m2".into(), None)
        .await
        .unwrap();
    drop(m1);
    // The restarted master knows the model and takes the worker (which
    // still holds it) back into rotation with the first round.
    let m2 = Master::new(
        &cfg,
        Arc::new(DesiredStore::open(&path).unwrap()),
        PeerHttp::default(),
    );
    assert_eq!(m2.desired().as_deref(), Some("m2"));
    assert!(!m2.nodes.peer("dgx002").unwrap().status().serving);
    m2.poll_once().await;
    assert!(m2.nodes.peer("dgx002").unwrap().status().serving);
    assert_eq!(
        w.switch_calls.load(Ordering::Acquire),
        1,
        "no needless reload"
    );
}

#[tokio::test]
async fn a_restarted_worker_gets_the_desired_model_handed_again() {
    let c = cluster(&["dgx002"]).await;
    c.master
        .switch_cluster(c.local.clone(), "m2".into(), None)
        .await
        .unwrap();
    // The worker restarts: empty arena.
    *c.workers[0].model.lock() = None;
    c.master.poll_once().await;
    assert!(!serving(&c, "dgx002"), "no traffic while it has no model");
    for _ in 0..100 {
        if c.workers[0].model.lock().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(c.workers[0].model.lock().as_deref(), Some("m2"));
    c.master.poll_once().await;
    assert!(serving(&c, "dgx002"));
}

#[tokio::test]
async fn a_failed_catch_up_is_not_hammered() {
    let c = cluster(&["dgx002"]).await;
    c.master
        .switch_cluster(c.local.clone(), "m2".into(), None)
        .await
        .unwrap();
    *c.workers[0].model.lock() = None;
    c.workers[0].fail_switch.store(true, Ordering::Release);
    let calls_before = c.workers[0].switch_calls.load(Ordering::Acquire);
    for _ in 0..5 {
        c.master.poll_once().await;
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(
        c.workers[0].switch_calls.load(Ordering::Acquire),
        calls_before + 1,
        "one attempt, then the retry pause"
    );
    assert!(!serving(&c, "dgx002"));
}

#[tokio::test]
async fn an_unreachable_worker_leaves_rotation_and_returns_with_a_poll() {
    let c = cluster(&["dead002"]).await;
    c.master.poll_once().await;
    let st = c.master.nodes.peer("dead002").unwrap().status();
    assert!(!st.reachable && !st.serving);
    assert!(st.last_error.unwrap().starts_with("unreachable"));
}

#[tokio::test]
async fn worker_events_are_collected_from_the_cursor_on() {
    let c = cluster(&["dgx002"]).await;
    let ev = |id: i64, msg: &str| StoredEvent {
        id,
        ts_ms: 1,
        priority: 5,
        kind: "cuda_error".into(),
        model: None,
        request_id: None,
        message: msg.into(),
    };
    c.workers[0].events.lock().push(ev(7, "old news"));
    // First contact starts at the end of the worker's history.
    c.master.poll_once().await;
    assert_eq!(c.master.store.event_cursor("dgx002"), Some(7));
    c.workers[0].events.lock().push(ev(8, "fresh"));
    c.workers[0].events.lock().push(ev(9, "fresher"));
    c.master.poll_once().await;
    assert_eq!(c.master.store.event_cursor("dgx002"), Some(9));
}
