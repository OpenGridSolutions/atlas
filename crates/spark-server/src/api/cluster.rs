// SPDX-License-Identifier: AGPL-3.0-only

//! HTTP surface of the cluster roles: the master's switch of every node
//! and its view of the cluster, and the event feed a master collects
//! from a worker.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use crate::main_modules::AppState;

/// What the master switches on every node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClusterSwitch {
    /// The main model; `sidecars`: with room for a sidecar.
    Main { sidecars: bool },
    /// The sidecar next to the main model.
    Sidecar,
}

/// The master's switch: every node, then one answer. 200 only when all
/// nodes switched; 502 with the same per-node list otherwise.
pub(super) async fn cluster_switch(
    master: Arc<crate::cluster::master::Master>,
    state: Arc<AppState>,
    model: String,
    drain_max: Option<Duration>,
    kind: ClusterSwitch,
) -> Response {
    use crate::cluster::master::ClusterRefusal;
    let node = state.node_name.clone();
    let local = Arc::new(crate::cluster::middleware::LocalEngine(state));
    let answer = match kind {
        ClusterSwitch::Main { sidecars } => {
            master
                .switch_cluster(local, model.clone(), drain_max, sidecars)
                .await
        }
        ClusterSwitch::Sidecar => master.switch_cluster_sidecar(local, model.clone()).await,
    };
    match answer {
        Ok(report) => {
            let status = if report.ok() {
                StatusCode::OK
            } else {
                StatusCode::BAD_GATEWAY
            };
            (status, Json(report.json())).into_response()
        }
        Err(refusal) => {
            let (status, code, message) = match refusal {
                ClusterRefusal::Busy { target } => (
                    StatusCode::CONFLICT,
                    "switch_in_progress",
                    format!(
                        "a cluster switch to '{target}' is already running; retry after it \
                         finished"
                    ),
                ),
                ClusterRefusal::NotLoadable(why) => {
                    (StatusCode::NOT_FOUND, "model_not_loadable", why)
                }
                ClusterRefusal::State(why) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "cluster_state_unwritable",
                    format!("the desired model could not be stored: {why}"),
                ),
            };
            let body = serde_json::json!({
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": code,
                },
                "node": node,
            });
            (
                status,
                super::lazy_swap::error_code_header(code),
                Json(body),
            )
                .into_response()
        }
    }
}

/// GET /cluster/state — the master's view: desired model, a running
/// switch, its own engine and every worker.
pub async fn cluster_state(State(state): State<Arc<AppState>>) -> Response {
    let Some(master) = state.master.clone() else {
        return super::compact::openai_error_response(
            StatusCode::NOT_FOUND,
            format!(
                "this node is a {}, not a master; ask the master for the cluster state",
                state.cluster.role.as_str()
            ),
        );
    };
    let local = crate::cluster::middleware::LocalEngine(state);
    Json(master.state_json(&local)).into_response()
}

/// Query of `GET /internal/events`.
#[derive(serde::Deserialize, Debug, Default)]
pub struct EventsQuery {
    /// Return events with a larger id.
    #[serde(default)]
    after: i64,
    #[serde(default)]
    min_priority: Option<u8>,
    #[serde(default)]
    limit: Option<usize>,
    /// Present: return no events, only `last_id` (a master's first
    /// contact starts at the end of the history).
    #[serde(default)]
    tail: Option<u8>,
}

/// GET /internal/events — this node's stored events after a cursor. The
/// master collects them and sends the notifications a worker does not
/// send itself.
pub async fn internal_events(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(q): axum::extract::Query<EventsQuery>,
) -> Response {
    let Some(db) = state.serve_args.event_db.clone() else {
        return super::compact::openai_error_response(
            StatusCode::NOT_FOUND,
            "this node keeps no event store (--event-db is not set)".to_string(),
        );
    };
    let read = tokio::task::spawn_blocking(move || {
        use crate::observe::pull;
        let last_id = pull::last_event_id(&db)?;
        let events = if q.tail.is_some() {
            Vec::new()
        } else {
            pull::events_after(
                &db,
                q.after,
                q.min_priority.unwrap_or(1),
                q.limit.unwrap_or(200).clamp(1, 1000),
            )?
        };
        anyhow::Ok((last_id, events))
    })
    .await;
    match read {
        Ok(Ok((last_id, events))) => Json(serde_json::json!({
            "node": state.node_name,
            "last_id": last_id,
            "events": events,
        }))
        .into_response(),
        Ok(Err(e)) => super::compact::openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("event store read failed: {e:#}"),
        ),
        Err(e) => super::compact::openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("event store read task failed: {e}"),
        ),
    }
}
