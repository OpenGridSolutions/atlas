// SPDX-License-Identifier: AGPL-3.0-only

//! The master's view of the nodes: who may get traffic, how busy each
//! one is, and which node a conversation without a session id met last.
//!
//! A peer serves when its last health answer said so, the last switch on
//! it succeeded, and no forward to it failed since. The master's own
//! engine is not tracked here — its state is read live.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::config::Peer;
use super::route::{RouteKey, rendezvous_score};

/// Conversations remembered for clients without a session id.
const AFFINITY_CAP: usize = 50_000;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PeerStatus {
    /// Last health poll or forward reached the node.
    pub reachable: bool,
    /// May get traffic: reachable, loaded model is the desired one.
    pub serving: bool,
    pub model: Option<String>,
    /// The sidecar that is in next to the node's main model.
    pub sidecar: Option<String>,
    pub condition: Option<String>,
    pub last_error: Option<String>,
}

pub struct PeerEntry {
    pub peer: Peer,
    inflight: AtomicUsize,
    status: parking_lot::Mutex<PeerStatus>,
}

impl PeerEntry {
    pub fn status(&self) -> PeerStatus {
        self.status.lock().clone()
    }

    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }
}

/// Counts one forwarded request against its node until dropped.
pub struct PeerGuard(Arc<PeerEntry>);

impl Drop for PeerGuard {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Where a request goes.
#[derive(Clone)]
pub enum Target {
    Local,
    Peer(Arc<PeerEntry>),
}

impl Target {
    pub fn name<'a>(&'a self, local: &'a str) -> &'a str {
        match self {
            Target::Local => local,
            Target::Peer(p) => &p.peer.name,
        }
    }
}

/// The master's own engine as the picker sees it.
#[derive(Clone, Copy, Debug)]
pub struct LocalLoad {
    pub serving: bool,
    pub inflight: usize,
}

pub struct NodeTable {
    local_name: String,
    peers: Vec<Arc<PeerEntry>>,
    affinity: parking_lot::Mutex<HashMap<u64, (String, Instant)>>,
    /// Rotates the tie-break of keyless requests.
    spread: AtomicUsize,
}

impl NodeTable {
    pub fn new(local_name: &str, peers: &[Peer]) -> Self {
        Self {
            local_name: local_name.to_string(),
            peers: peers
                .iter()
                .map(|p| {
                    Arc::new(PeerEntry {
                        peer: p.clone(),
                        inflight: AtomicUsize::new(0),
                        // Assumed reachable until a poll says otherwise, so
                        // a node that is down at boot is reported; it
                        // serves only once a poll confirmed its model.
                        status: parking_lot::Mutex::new(PeerStatus {
                            reachable: true,
                            ..PeerStatus::default()
                        }),
                    })
                })
                .collect(),
            affinity: parking_lot::Mutex::new(HashMap::new()),
            spread: AtomicUsize::new(0),
        }
    }

    pub fn local_name(&self) -> &str {
        &self.local_name
    }

    pub fn peers(&self) -> &[Arc<PeerEntry>] {
        &self.peers
    }

    pub fn peer(&self, name: &str) -> Option<&Arc<PeerEntry>> {
        self.peers.iter().find(|p| p.peer.name == name)
    }

    /// All node names, the master first.
    pub fn names(&self) -> Vec<&str> {
        std::iter::once(self.local_name.as_str())
            .chain(self.peers.iter().map(|p| p.peer.name.as_str()))
            .collect()
    }

    /// Replace a peer's status; returns the previous one so the caller can
    /// report transitions.
    pub fn set_status(&self, name: &str, status: PeerStatus) -> Option<PeerStatus> {
        let entry = self.peer(name)?;
        Some(std::mem::replace(&mut *entry.status.lock(), status))
    }

    /// The sidecar a finished sidecar switch left on the peer.
    pub fn set_sidecar(&self, name: &str, sidecar: Option<String>) {
        if let Some(entry) = self.peer(name) {
            entry.status.lock().sidecar = sidecar;
        }
    }

    /// Take a peer out of rotation after a failed forward or switch.
    pub fn mark_not_serving(&self, name: &str, reachable: bool, why: &str) -> Option<PeerStatus> {
        let entry = self.peer(name)?;
        let mut st = entry.status.lock();
        let before = st.clone();
        st.serving = false;
        st.reachable = reachable;
        st.last_error = Some(why.to_string());
        Some(before)
    }

    /// Count a forward against `entry`.
    pub fn enter(entry: &Arc<PeerEntry>) -> PeerGuard {
        entry.inflight.fetch_add(1, Ordering::AcqRel);
        PeerGuard(Arc::clone(entry))
    }

    fn eligible(&self, local: LocalLoad, exclude: &[String]) -> Vec<(Target, usize)> {
        let mut out = Vec::new();
        if local.serving && !exclude.contains(&self.local_name) {
            out.push((Target::Local, local.inflight));
        }
        for p in &self.peers {
            if p.status.lock().serving && !exclude.contains(&p.peer.name) {
                out.push((Target::Peer(Arc::clone(p)), p.inflight()));
            }
        }
        out
    }

    /// Pick the node for `key`. `exclude` holds nodes that already failed
    /// this request. `None`: nobody can serve.
    pub fn pick(&self, key: &RouteKey, local: LocalLoad, exclude: &[String]) -> Option<Target> {
        let eligible = self.eligible(local, exclude);
        if eligible.is_empty() {
            return None;
        }
        let by_name = |name: &str| {
            eligible
                .iter()
                .find(|(t, _)| t.name(&self.local_name) == name)
                .map(|(t, _)| t.clone())
        };
        let seed = match key {
            // The node in the id serves if it can; otherwise the request
            // starts over on another node (a recompute, not an error).
            RouteKey::Node(n) => {
                if let Some(t) = by_name(n) {
                    return Some(t);
                }
                self.spread.fetch_add(1, Ordering::Relaxed) as u64
            }
            RouteKey::Conversation(h) => {
                let known = self.affinity.lock().get(h).map(|(n, _)| n.clone());
                if let Some(t) = known.as_deref().and_then(by_name) {
                    self.remember(*h, t.name(&self.local_name));
                    return Some(t);
                }
                *h
            }
            RouteKey::Any => self.spread.fetch_add(1, Ordering::Relaxed) as u64,
        };
        // Least loaded; equal load falls to the rendezvous order of the key.
        let min = eligible.iter().map(|(_, n)| *n).min()?;
        let target = eligible
            .into_iter()
            .filter(|(_, n)| *n == min)
            .max_by_key(|(t, _)| rendezvous_score(seed, t.name(&self.local_name)))
            .map(|(t, _)| t)?;
        if let RouteKey::Conversation(h) = key {
            self.remember(*h, target.name(&self.local_name));
        }
        Some(target)
    }

    fn remember(&self, key: u64, node: &str) {
        let mut map = self.affinity.lock();
        if map.len() >= AFFINITY_CAP && !map.contains_key(&key) {
            // Drop the older half; conversations still running re-enter
            // with their next turn.
            let mut ages: Vec<Instant> = map.values().map(|(_, t)| *t).collect();
            ages.sort_unstable();
            let cut = ages[ages.len() / 2];
            map.retain(|_, (_, t)| *t > cut);
        }
        map.insert(key, (node.to_string(), Instant::now()));
    }

    /// Status document for `GET /cluster/state`.
    pub fn state_json(&self) -> serde_json::Value {
        serde_json::Value::Array(
            self.peers
                .iter()
                .map(|p| {
                    let st = p.status();
                    serde_json::json!({
                        "node": p.peer.name,
                        "url": p.peer.url,
                        "reachable": st.reachable,
                        "serving": st.serving,
                        "model": st.model,
                        "sidecar": st.sidecar,
                        "condition": st.condition,
                        "in_flight_requests": p.inflight(),
                        "last_error": st.last_error,
                    })
                })
                .collect(),
        )
    }
}

#[cfg(test)]
#[path = "nodes_tests.rs"]
mod tests;
