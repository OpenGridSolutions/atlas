// SPDX-License-Identifier: AGPL-3.0-only

//! The master's part in sidecars (docs/design/sidecar-models.md): what a
//! switch asks of a peer, and the switch of the sidecar on every node.

use std::sync::Arc;
use std::time::Instant;

use super::master::{ClusterRefusal, ClusterReport, Gate, LocalNode, Master};

/// What a switch asks of a peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PeerSwitch {
    /// Its main model; `sidecars`: with room for a sidecar. `as_main`: the
    /// peer may hold a main model that lists this one as a sidecar, so the
    /// request says that the main model is meant.
    Main { sidecars: bool, as_main: bool },
    /// The sidecar next to its main model.
    Sidecar,
}

impl PeerSwitch {
    /// Body of the peer's `POST /admin/models/switch`.
    pub(super) fn body(self, model: &str) -> serde_json::Value {
        match self {
            Self::Main { sidecars: true, .. } => {
                serde_json::json!({ "model": model, "sidecars": true })
            }
            Self::Main {
                sidecars: false,
                as_main: true,
            } => serde_json::json!({ "model": model, "role": "main" }),
            // The body every version of a node understands.
            Self::Main {
                sidecars: false,
                as_main: false,
            }
            | Self::Sidecar => serde_json::json!({ "model": model }),
        }
    }
}

impl Master {
    /// Brings `sidecar` in next to the main model on every node. The main
    /// model is not touched and keeps serving; a node that fails keeps its
    /// place in rotation for the main model (the monitor tries again).
    pub async fn switch_cluster_sidecar(
        self: &Arc<Self>,
        local: Arc<dyn LocalNode>,
        sidecar: String,
    ) -> Result<ClusterReport, ClusterRefusal> {
        {
            let mut g = self.switching.lock();
            if let Some(target) = g.as_ref() {
                return Err(ClusterRefusal::Busy {
                    target: target.clone(),
                });
            }
            *g = Some(sidecar.clone());
        }
        let _gate = Gate(self);
        let t0 = Instant::now();
        let previous = self.target();
        self.store
            .set_sidecar(Some(&sidecar))
            .map_err(|e| ClusterRefusal::State(format!("{e:#}")))?;
        let local_name = self.nodes.local_name().to_string();
        let local_fut = async {
            let mut r = local.switch_sidecar(sidecar.clone()).await;
            r.node = local_name;
            r
        };
        let peer_futs = self.nodes.peers().iter().map(|p| {
            let (name, url) = (p.peer.name.clone(), p.peer.url.clone());
            let sidecar = sidecar.clone();
            async move {
                self.switch_peer_as(&name, &url, &sidecar, None, PeerSwitch::Sidecar)
                    .await
            }
        });
        let (local_result, peer_results) =
            tokio::join!(local_fut, futures::future::join_all(peer_futs));
        for r in peer_results.iter().filter(|r| r.ok) {
            self.nodes.set_sidecar(&r.node, Some(sidecar.clone()));
        }
        let mut nodes = vec![local_result];
        nodes.extend(peer_results);
        if !nodes.iter().any(|n| n.ok)
            && let Err(e) = self.store.restore(&previous)
        {
            tracing::error!("cluster: could not restore the desired sidecar: {e:#}");
        }
        let report = ClusterReport {
            concurrency_per_node: local.concurrency(&sidecar),
            model: sidecar,
            duration_ms: t0.elapsed().as_millis() as u64,
            nodes,
        };
        self.report(&report);
        Ok(report)
    }
}

#[cfg(test)]
#[path = "master_sidecar_tests.rs"]
mod tests;
