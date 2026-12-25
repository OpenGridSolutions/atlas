// SPDX-License-Identifier: AGPL-3.0-only

//! The master's periodic look at its workers
//! (docs/design/cluster-master.md §5/§6). Every round, per worker:
//!
//! - reachability and loaded model from `/health`, with a notification
//!   when a node drops out and when it is back;
//! - a worker without the desired model (it restarted, or its last
//!   switch failed) gets the switch handed to it again and is back in
//!   rotation once it answered OK;
//! - the worker's own events since the last round, pushed under the
//!   worker's name — workers send no notifications themselves.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::Method;

use super::master::{CatchUp, Master};
use super::nodes::{PeerEntry, PeerStatus};
use crate::observe::pull::StoredEvent;

/// Bound of one health or event call.
const POLL_LIMIT: Duration = Duration::from_secs(3);
/// Pause before a failed catch-up switch is tried again.
const CATCHUP_RETRY: Duration = Duration::from_secs(60);
/// Events fetched per round and worker.
const EVENT_BATCH: usize = 200;
/// Events below this priority stay on the worker (they are not pushed
/// there either).
const EVENT_MIN_PRIORITY: u8 = 3;

impl Master {
    /// Start the loop. Runs for the life of the process.
    pub fn spawn_monitor(self: &Arc<Self>, interval: Duration) {
        let master = Arc::clone(self);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                master.poll_once().await;
            }
        });
    }

    /// One round over all workers, in parallel.
    pub async fn poll_once(self: &Arc<Self>) {
        // A cluster switch reports for itself; polling nodes mid-switch
        // would only flap their state.
        if self.switching_to().is_some() {
            return;
        }
        futures::future::join_all(self.nodes.peers().iter().map(|p| self.poll_peer(p))).await;
    }

    async fn poll_peer(self: &Arc<Self>, entry: &Arc<PeerEntry>) {
        let (name, url) = (&entry.peer.name, &entry.peer.url);
        let before = entry.status();
        match self
            .http
            .call_json(url, Method::GET, "/health", None, Some(POLL_LIMIT))
            .await
        {
            Err(e) => {
                self.nodes.set_status(
                    name,
                    PeerStatus {
                        reachable: false,
                        serving: false,
                        model: None,
                        condition: None,
                        last_error: Some(e.to_string()),
                    },
                );
                if before.reachable {
                    tracing::error!("cluster: node '{name}' is not reachable: {e}");
                    crate::observe::emit(
                        crate::observe::Event::new(
                            5,
                            "node_unreachable",
                            format!("{name} does not answer ({e}); it gets no traffic"),
                        )
                        .node(name.clone()),
                    );
                }
            }
            Ok((status, v)) => {
                let condition = v["condition"].as_str().map(str::to_string);
                let model = v["model"].as_str().map(str::to_string);
                let serving =
                    status.is_success() && self.peer_serves(condition.as_deref(), model.as_deref());
                self.nodes.set_status(
                    name,
                    PeerStatus {
                        reachable: true,
                        serving,
                        model: model.clone(),
                        condition: condition.clone(),
                        last_error: if serving {
                            None
                        } else {
                            before.last_error.clone()
                        },
                    },
                );
                if !before.reachable {
                    tracing::info!("cluster: node '{name}' is reachable again");
                    crate::observe::emit(
                        crate::observe::Event::new(
                            3,
                            "node_back",
                            format!(
                                "{name} answers again (model: {})",
                                model.as_deref().unwrap_or("none")
                            ),
                        )
                        .node(name.clone()),
                    );
                }
                self.collect_events(entry).await;
                if status.is_success() && condition.as_deref() != Some("switching") {
                    self.catch_up(entry, model.as_deref());
                }
            }
        }
    }

    /// Hand the desired model to a worker that does not have it.
    fn catch_up(self: &Arc<Self>, entry: &Arc<PeerEntry>, loaded: Option<&str>) {
        let Some(desired) = self.desired() else {
            return;
        };
        let name = entry.peer.name.clone();
        if loaded == Some(desired.as_str()) {
            self.catchup.lock().remove(&name);
            return;
        }
        {
            let mut g = self.catchup.lock();
            match g.get(&name) {
                Some(CatchUp::Running) => return,
                Some(CatchUp::RetryAt(t)) if Instant::now() < *t => return,
                _ => {}
            }
            g.insert(name.clone(), CatchUp::Running);
        }
        let master = Arc::clone(self);
        let url = entry.peer.url.clone();
        tokio::spawn(async move {
            tracing::info!("cluster: handing '{desired}' to node '{name}'");
            // The node gets no traffic from the master, so there is
            // nothing of the cluster's to wait for.
            let r = master.switch_peer(&name, &url, &desired, None).await;
            // A cluster switch that started meanwhile decides for itself.
            if master.desired().as_deref() == Some(desired.as_str()) {
                master.apply_peer_result(&r, &desired);
            }
            if r.ok {
                master.catchup.lock().remove(&name);
                crate::observe::emit(
                    crate::observe::Event::new(
                        3,
                        "node_caught_up",
                        format!("{name} loaded {desired} and is back in rotation"),
                    )
                    .node(name)
                    .model(desired),
                );
            } else {
                master.catchup.lock().insert(
                    name.clone(),
                    CatchUp::RetryAt(Instant::now() + CATCHUP_RETRY),
                );
                let why = r.error.unwrap_or_else(|| "unknown error".into());
                tracing::error!("cluster: node '{name}' could not load '{desired}': {why}");
                crate::observe::emit(
                    crate::observe::Event::new(
                        5,
                        "node_catch_up_failed",
                        format!("{name} could not load {desired}: {why} — it gets no traffic"),
                    )
                    .node(name)
                    .model(desired),
                );
            }
        });
    }

    /// Fetch the worker's events after the stored cursor and re-emit them
    /// under its name.
    async fn collect_events(&self, entry: &PeerEntry) {
        let name = &entry.peer.name;
        let path = match self.store.event_cursor(name) {
            Some(after) => format!(
                "/internal/events?after={after}&min_priority={EVENT_MIN_PRIORITY}&limit={EVENT_BATCH}"
            ),
            // First contact: start at the end, history is not news.
            None => "/internal/events?tail=1".to_string(),
        };
        let Ok((status, v)) = self
            .http
            .call_json(&entry.peer.url, Method::GET, &path, None, Some(POLL_LIMIT))
            .await
        else {
            return; // the health poll reports reachability
        };
        if !status.is_success() {
            return; // worker without an event store
        }
        let events: Vec<StoredEvent> =
            serde_json::from_value(v["events"].clone()).unwrap_or_default();
        let mut cursor = v["last_id"].as_i64().filter(|_| events.is_empty());
        for ev in events {
            cursor = Some(cursor.map_or(ev.id, |c| c.max(ev.id)));
            let mut out = crate::observe::Event::new(ev.priority, &ev.kind, ev.message);
            out.ts_ms = ev.ts_ms;
            out.node = Some(name.clone());
            out.model = ev.model;
            out.request_id = ev.request_id;
            crate::observe::emit(out);
        }
        if let Some(id) = cursor
            && self.store.event_cursor(name) != Some(id)
            && let Err(e) = self.store.set_event_cursor(name, id)
        {
            tracing::warn!("cluster: could not store the event cursor of '{name}': {e:#}");
        }
    }
}
