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

use super::master::{CatchUp, Master, PeerSwitch};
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
                        sidecar: None,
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
                        sidecar: v["sidecar"].as_str().map(str::to_string),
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
                    let held = crate::cluster::desired::Target {
                        model: model.clone(),
                        sidecars: v["sidecars_enabled"] == true,
                        sidecar: v["sidecar"].as_str().map(str::to_string),
                    };
                    self.catch_up(entry, &held);
                }
            }
        }
    }

    /// Hand the desired model — and the sidecar next to it — to a worker
    /// that does not have them.
    fn catch_up(self: &Arc<Self>, entry: &Arc<PeerEntry>, held: &crate::cluster::desired::Target) {
        let name = entry.peer.name.clone();
        let Some((desired, kind)) = next_step(&self.target(), held) else {
            self.catchup.lock().remove(&name);
            return;
        };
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
            let r = master
                .switch_peer_as(&name, &url, &desired, None, kind)
                .await;
            // A cluster switch that started meanwhile decides for itself;
            // a sidecar does not change a node's place in rotation.
            if kind != PeerSwitch::Sidecar && master.desired().as_deref() == Some(desired.as_str())
            {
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

/// What a worker that holds `held` has to be told next to reach `target`:
/// first its main model in the right mode, then the sidecar. `None`: it is
/// there. A sidecar the target does not name is left alone — it goes out
/// with the next main switch.
pub(super) fn next_step(
    target: &crate::cluster::desired::Target,
    held: &crate::cluster::desired::Target,
) -> Option<(String, PeerSwitch)> {
    let model = target.model.as_ref()?;
    if held.model.as_ref() != Some(model) || held.sidecars != target.sidecars {
        return Some((
            model.clone(),
            PeerSwitch::Main {
                sidecars: target.sidecars,
                // A worker in the mode would take a listed model for a
                // sidecar.
                as_main: held.sidecars,
            },
        ));
    }
    match &target.sidecar {
        Some(sidecar) if held.sidecar.as_ref() != Some(sidecar) => {
            Some((sidecar.clone(), PeerSwitch::Sidecar))
        }
        _ => None,
    }
}

#[cfg(test)]
mod next_step_tests {
    use super::next_step;
    use crate::cluster::desired::Target;
    use crate::cluster::master::PeerSwitch;

    fn t(model: &str, sidecars: bool, sidecar: Option<&str>) -> Target {
        Target {
            model: Some(model.into()),
            sidecars,
            sidecar: sidecar.map(str::to_string),
        }
    }

    #[test]
    fn a_worker_without_the_model_gets_it_in_the_cluster_mode() {
        let step = next_step(&t("main", true, Some("ocr")), &Target::default());
        assert_eq!(
            step,
            Some((
                "main".into(),
                PeerSwitch::Main {
                    sidecars: true,
                    as_main: false
                }
            ))
        );
    }

    /// The model is right but it was loaded without room for a sidecar.
    #[test]
    fn a_worker_in_the_wrong_mode_loads_its_model_again() {
        let step = next_step(&t("main", true, None), &t("main", false, None));
        assert_eq!(
            step,
            Some((
                "main".into(),
                PeerSwitch::Main {
                    sidecars: true,
                    as_main: false
                }
            ))
        );
    }

    #[test]
    fn then_it_gets_the_sidecar() {
        let step = next_step(&t("main", true, Some("ocr")), &t("main", true, None));
        assert_eq!(step, Some(("ocr".into(), PeerSwitch::Sidecar)));
        let other = next_step(
            &t("main", true, Some("ocr")),
            &t("main", true, Some("embed")),
        );
        assert_eq!(other, Some(("ocr".into(), PeerSwitch::Sidecar)));
    }

    #[test]
    fn a_worker_that_matches_gets_nothing_and_a_stray_sidecar_is_left_alone() {
        assert_eq!(
            next_step(&t("main", true, Some("ocr")), &t("main", true, Some("ocr"))),
            None
        );
        assert_eq!(
            next_step(&t("main", true, None), &t("main", true, Some("ocr"))),
            None
        );
        assert_eq!(next_step(&Target::default(), &t("main", false, None)), None);
    }

    /// The cluster left the mode for a model the old main model listed: the
    /// worker, still in the mode, must not take it for a sidecar switch.
    #[test]
    fn a_worker_still_in_the_mode_is_told_that_the_main_model_is_meant() {
        let step = next_step(&t("ocr", false, None), &t("main", true, None));
        assert_eq!(
            step,
            Some((
                "ocr".into(),
                PeerSwitch::Main {
                    sidecars: false,
                    as_main: true
                }
            ))
        );
    }
}
