// SPDX-License-Identifier: AGPL-3.0-only

//! The master role (docs/design/cluster-master.md §5): one model for the
//! whole cluster, changed only by a coordinated switch.
//!
//! [`Master::switch_cluster`]: close the cluster for new work → switch
//! the master's own engine and every peer in parallel → wait for ALL of
//! them → reopen and report per node. A node without an OK gets no
//! traffic until a later switch on it succeeds ([`super::monitor`] hands
//! it the desired model again).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::Method;

use super::config::ClusterConfig;
use super::desired::DesiredStore;
use super::forward::PeerHttp;
pub(super) use super::master_sidecar::PeerSwitch;
use super::nodes::{LocalLoad, NodeTable, PeerStatus};

/// Result of a switch on one node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeResult {
    pub node: String,
    pub ok: bool,
    pub duration_ms: u64,
    pub aborted_requests: usize,
    pub error: Option<String>,
}

impl NodeResult {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "node": self.node,
            "ok": self.ok,
            "duration_ms": self.duration_ms,
            "aborted_requests": self.aborted_requests,
            "error": self.error,
        })
    }
}

/// The master's own engine, as far as coordination needs it. The serve
/// process implements it over its `AppState`; nothing here touches a GPU.
pub trait LocalNode: Send + Sync + 'static {
    fn loaded_model(&self) -> Option<String>;
    fn inflight(&self) -> usize;
    /// `[serving].concurrency` of `model` — the same on every node, since
    /// all nodes run the same build.
    fn concurrency(&self, model: &str) -> Option<u32>;
    /// Whether this node could load `model` at all. Checked before the
    /// cluster is closed: a model the master cannot load is refused.
    fn can_load(&self, model: &str) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
    /// A main switch of this node; `sidecars`: with room for a sidecar.
    fn switch(
        &self,
        model: String,
        drain_max: Option<Duration>,
        sidecars: bool,
    ) -> Pin<Box<dyn Future<Output = NodeResult> + Send>>;
    /// Brings `sidecar` in next to this node's main model.
    fn switch_sidecar(&self, sidecar: String) -> Pin<Box<dyn Future<Output = NodeResult> + Send>>;
    /// The sidecar that is in next to this node's main model.
    fn loaded_sidecar(&self) -> Option<String>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum ClusterRefusal {
    /// Another cluster switch is running.
    Busy { target: String },
    /// The master itself cannot load the model.
    NotLoadable(String),
    /// The desired model could not be written to disk.
    State(String),
}

#[derive(Clone, Debug)]
pub struct ClusterReport {
    pub model: String,
    pub duration_ms: u64,
    pub nodes: Vec<NodeResult>,
    /// Simultaneous requests one node should get for `model`.
    pub concurrency_per_node: Option<u32>,
}

impl ClusterReport {
    pub fn ok(&self) -> bool {
        self.nodes.iter().all(|n| n.ok)
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "model": self.model,
            "ok": self.ok(),
            "duration_ms": self.duration_ms,
            "concurrency_per_node": self.concurrency_per_node,
            "concurrency": total_concurrency(
                self.concurrency_per_node,
                self.nodes.iter().filter(|n| n.ok).count(),
            ),
            "nodes": self.nodes.iter().map(NodeResult::json).collect::<Vec<_>>(),
        })
    }
}

/// What a client may send at once to the whole cluster: the per-node value
/// times the nodes that serve the model.
fn total_concurrency(per_node: Option<u32>, serving_nodes: usize) -> Option<u64> {
    per_node.map(|c| u64::from(c) * serving_nodes as u64)
}

/// Seconds a node may take for unload + load after its drain; the node's
/// own limits (60 s unload, 900 s load) sit below this.
const LOAD_ALLOWANCE: Duration = Duration::from_secs(1000);

pub struct Master {
    pub nodes: NodeTable,
    pub http: PeerHttp,
    pub store: Arc<DesiredStore>,
    /// Target of the cluster switch that is running, if any.
    pub(super) switching: parking_lot::Mutex<Option<String>>,
    /// Peers with a catch-up switch in flight, and when a failed one may
    /// be tried again.
    pub(super) catchup: parking_lot::Mutex<std::collections::HashMap<String, CatchUp>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum CatchUp {
    Running,
    RetryAt(Instant),
}

/// Releases the cluster gate when the switch ends, however it ends.
pub(super) struct Gate<'a>(pub(super) &'a Master);

impl Drop for Gate<'_> {
    fn drop(&mut self) {
        *self.0.switching.lock() = None;
    }
}

impl Master {
    pub fn new(cfg: &ClusterConfig, store: Arc<DesiredStore>, http: PeerHttp) -> Arc<Self> {
        Arc::new(Self {
            nodes: NodeTable::new(&cfg.node_name, &cfg.peers),
            http,
            store,
            switching: parking_lot::Mutex::new(None),
            catchup: parking_lot::Mutex::new(std::collections::HashMap::new()),
        })
    }

    pub fn desired(&self) -> Option<String> {
        self.store.model()
    }

    /// Main model, mode and sidecar the cluster is meant to serve.
    pub fn target(&self) -> crate::cluster::desired::Target {
        self.store.target()
    }

    /// Target of the running cluster switch.
    pub fn switching_to(&self) -> Option<String> {
        self.switching.lock().clone()
    }

    /// The master's own engine for the picker: it serves when it holds
    /// the desired model (any model, before the first switch).
    pub fn local_load(&self, local: &dyn LocalNode) -> LocalLoad {
        let loaded = local.loaded_model();
        let serving = match (self.desired(), &loaded) {
            (Some(d), Some(l)) => d == *l,
            (None, Some(_)) => true,
            (_, None) => false,
        };
        LocalLoad {
            serving,
            inflight: local.inflight(),
        }
    }

    /// Whether a peer with this health answer may get traffic.
    pub(super) fn peer_serves(&self, condition: Option<&str>, model: Option<&str>) -> bool {
        condition == Some("ready")
            && match self.desired() {
                Some(d) => model == Some(d.as_str()),
                None => model.is_some(),
            }
    }

    /// Switch one peer and fold every way it can fail into a result.
    pub(super) async fn switch_peer(
        &self,
        name: &str,
        url: &str,
        model: &str,
        drain_max: Option<Duration>,
    ) -> NodeResult {
        let kind = PeerSwitch::Main {
            sidecars: false,
            as_main: false,
        };
        self.switch_peer_as(name, url, model, drain_max, kind).await
    }

    /// Switch one peer's main model (with or without sidecars) or the
    /// sidecar next to it.
    pub(super) async fn switch_peer_as(
        &self,
        name: &str,
        url: &str,
        model: &str,
        drain_max: Option<Duration>,
        kind: PeerSwitch,
    ) -> NodeResult {
        let t0 = Instant::now();
        let mut body = kind.body(model);
        if let Some(d) = drain_max {
            body["drain_max_s"] = d.as_secs().into();
        }
        // Without a drain bound the node waits for its requests as long
        // as they run, and so does the master.
        let limit = drain_max.map(|d| d + LOAD_ALLOWANCE);
        let fail = |error: String| NodeResult {
            node: name.to_string(),
            ok: false,
            duration_ms: t0.elapsed().as_millis() as u64,
            aborted_requests: 0,
            error: Some(error),
        };
        match self
            .http
            .call_json(
                url,
                Method::POST,
                "/admin/models/switch",
                Some(&body),
                limit,
            )
            .await
        {
            Ok((status, v)) if status.is_success() && v["ok"] == true => NodeResult {
                node: name.to_string(),
                ok: true,
                duration_ms: v["duration_ms"].as_u64().unwrap_or(0),
                aborted_requests: v["aborted_requests"].as_u64().unwrap_or(0) as usize,
                error: None,
            },
            Ok((status, v)) => {
                let why = v["error"]
                    .as_str()
                    .or_else(|| v["error"]["message"].as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("HTTP {status}"));
                let mut r = fail(why);
                r.aborted_requests = v["aborted_requests"].as_u64().unwrap_or(0) as usize;
                r
            }
            Err(e) => fail(e.to_string()),
        }
    }

    /// Record what a finished switch means for a peer's place in rotation.
    pub(super) fn apply_peer_result(&self, r: &NodeResult, model: &str) {
        if r.ok {
            self.nodes.set_status(
                &r.node,
                PeerStatus {
                    reachable: true,
                    serving: self.desired().as_deref() == Some(model),
                    model: Some(model.to_string()),
                    sidecar: None,
                    condition: Some("ready".into()),
                    last_error: None,
                },
            );
        } else {
            let why = r.error.as_deref().unwrap_or("switch failed");
            self.nodes
                .mark_not_serving(&r.node, !why.starts_with("unreachable"), why);
        }
    }

    /// Coordinated switch of the whole cluster. Answers when every node
    /// answered.
    pub async fn switch_cluster(
        self: &Arc<Self>,
        local: Arc<dyn LocalNode>,
        model: String,
        drain_max: Option<Duration>,
        sidecars: bool,
    ) -> Result<ClusterReport, ClusterRefusal> {
        local
            .can_load(&model)
            .await
            .map_err(ClusterRefusal::NotLoadable)?;
        {
            let mut g = self.switching.lock();
            if let Some(target) = g.as_ref() {
                return Err(ClusterRefusal::Busy {
                    target: target.clone(),
                });
            }
            *g = Some(model.clone());
        }
        let _gate = Gate(self);
        let t0 = Instant::now();
        let previous = self.target();
        // Written first: a master that dies mid-switch comes back heading
        // for the new model, not the old one.
        self.store
            .set_model(Some(&model), sidecars)
            .map_err(|e| ClusterRefusal::State(format!("{e:#}")))?;

        let local_name = self.nodes.local_name().to_string();
        let local_fut = async {
            let mut r = local.switch(model.clone(), drain_max, sidecars).await;
            r.node = local_name;
            r
        };
        let peer_futs = self.nodes.peers().iter().map(|p| {
            let (name, url) = (p.peer.name.clone(), p.peer.url.clone());
            let model = model.clone();
            async move {
                // The nodes may hold a main model that lists this one.
                let kind = PeerSwitch::Main {
                    sidecars,
                    as_main: previous.sidecars,
                };
                self.switch_peer_as(&name, &url, &model, drain_max, kind)
                    .await
            }
        });
        let (local_result, peer_results) =
            tokio::join!(local_fut, futures::future::join_all(peer_futs));

        let mut nodes = vec![local_result];
        nodes.extend(peer_results);
        if !nodes.iter().any(|n| n.ok) {
            // Nobody switched; every node restored what it had. Keep
            // serving that instead of taking the whole cluster out.
            if let Err(e) = self.store.restore(&previous) {
                tracing::error!("cluster: could not restore the desired model: {e:#}");
            }
        }
        for r in nodes.iter().skip(1) {
            self.apply_peer_result(r, &model);
        }
        let report = ClusterReport {
            concurrency_per_node: local.concurrency(&model),
            model,
            duration_ms: t0.elapsed().as_millis() as u64,
            nodes,
        };
        self.report(&report);
        Ok(report)
    }

    /// One event per failed node, one for the switch as a whole.
    pub(super) fn report(&self, report: &ClusterReport) {
        for n in report.nodes.iter().filter(|n| !n.ok) {
            let why = n.error.as_deref().unwrap_or("unknown error");
            tracing::error!(
                target: "hotswap",
                event = "cluster_switch_node_failed",
                node = %n.node,
                model = %report.model,
                "cluster switch: node failed: {why}"
            );
            crate::observe::emit(
                crate::observe::Event::new(
                    5,
                    "cluster_switch_node_failed",
                    format!(
                        "switch to {} failed on {}: {why} — the node gets no traffic",
                        report.model, n.node
                    ),
                )
                .node(n.node.clone())
                .model(report.model.clone())
                .detail(n.json()),
            );
        }
        let ok = report.nodes.iter().filter(|n| n.ok).count();
        tracing::info!(
            target: "hotswap",
            event = "cluster_switch_complete",
            model = %report.model,
            nodes_ok = ok,
            nodes_total = report.nodes.len(),
            duration_ms = report.duration_ms,
            "cluster switch finished"
        );
        crate::observe::emit(
            crate::observe::Event::new(
                3,
                "cluster_switch_complete",
                format!(
                    "cluster switched to {} on {ok} of {} nodes in {:.1} s",
                    report.model,
                    report.nodes.len(),
                    report.duration_ms as f64 / 1000.0
                ),
            )
            .model(report.model.clone())
            .detail(report.json()),
        );
    }

    /// Document of `GET /cluster/state`.
    pub fn state_json(&self, local: &dyn LocalNode) -> serde_json::Value {
        let load = self.local_load(local);
        let workers = self.nodes.state_json();
        let serving = usize::from(load.serving)
            + workers
                .as_array()
                .map_or(0, |w| w.iter().filter(|n| n["serving"] == true).count());
        let per_node = self.desired().and_then(|m| local.concurrency(&m));
        let target = self.target();
        serde_json::json!({
            "desired_model": target.model,
            "sidecars_enabled": target.sidecars,
            "desired_sidecar": target.sidecar,
            "serving_nodes": serving,
            "concurrency_per_node": per_node,
            "concurrency": total_concurrency(per_node, serving),
            "switching_to": self.switching_to(),
            "master": {
                "node": self.nodes.local_name(),
                "model": local.loaded_model(),
                "sidecar": local.loaded_sidecar(),
                "serving": load.serving,
                "in_flight_requests": load.inflight,
            },
            "workers": workers,
        })
    }
}

#[cfg(test)]
#[path = "master_tests.rs"]
pub(crate) mod tests;
