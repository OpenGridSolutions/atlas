// SPDX-License-Identifier: AGPL-3.0-only

//! The master's place in the request path
//! (docs/design/cluster-master.md §4). One middleware in front of the
//! ordinary router decides per request: answer with the own engine —
//! then the request simply continues into the same handlers every node
//! runs, no detour over a socket — or pass it on to a peer.
//!
//! A peer that cannot be reached, or that turns out not to hold the
//! cluster's model, is taken out of rotation and the request starts over
//! on another node as a new session: a recompute, never an error the
//! client has to handle.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::master::{LocalNode, Master, NodeResult};
use super::nodes::{NodeTable, Target};
use super::route::{RouteKey, is_routable, route_key};
use crate::main_modules::AppState;
use crate::main_modules::middleware::GuardedBody;

/// Response header of a node's refusal, so the master can tell why
/// without reading the body.
pub const ERROR_CODE_HEADER: &str = "x-atlas-error-code";
/// Model the refusing node holds (`model_not_loaded`).
pub const LOADED_MODEL_HEADER: &str = "x-atlas-loaded-model";

/// The master's own engine behind the coordination interface.
pub struct LocalEngine(pub Arc<AppState>);

impl LocalNode for LocalEngine {
    fn loaded_model(&self) -> Option<String> {
        crate::api::switch::loaded_model(&self.0)
    }

    fn inflight(&self) -> usize {
        self.0.switch.inflight()
    }

    fn concurrency(&self, model: &str) -> Option<u32> {
        crate::api::switch::concurrency_of(&self.0, model)
    }

    fn can_load(&self, model: &str) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send>> {
        let (state, model) = (Arc::clone(&self.0), model.to_string());
        Box::pin(async move {
            crate::api::switch::can_load(&state, &model)
                .await
                .map_err(|r| r.message(&model))
        })
    }

    fn loaded_sidecar(&self) -> Option<String> {
        crate::api::sidecar_switch::loaded_sidecar(&self.0)
    }

    fn switch_sidecar(&self, sidecar: String) -> Pin<Box<dyn Future<Output = NodeResult> + Send>> {
        let state = Arc::clone(&self.0);
        Box::pin(async move {
            let node = state.node_name.clone();
            let fail = |error: String| NodeResult {
                node: node.clone(),
                ok: false,
                duration_ms: 0,
                aborted_requests: 0,
                error: Some(error),
            };
            let (st, id) = (Arc::clone(&state), sidecar.clone());
            let plan = tokio::task::spawn_blocking(move || {
                crate::api::sidecar_switch::plan(&st, &id, false)
            })
            .await
            .ok()
            .flatten();
            let Some(plan) = plan else {
                return fail(format!(
                    "'{sidecar}' cannot come in as a sidecar: the main model is not loaded \
                     with sidecars or does not list it"
                ));
            };
            match crate::api::sidecar_switch::run(state, plan).await {
                Ok(o) => NodeResult {
                    node: node.clone(),
                    ok: o.ok,
                    duration_ms: o.duration_ms,
                    aborted_requests: 0,
                    error: o.error,
                },
                Err(target) => fail(format!("a switch to '{target}' is running")),
            }
        })
    }

    fn switch(
        &self,
        model: String,
        drain_max: Option<Duration>,
        sidecars: bool,
    ) -> Pin<Box<dyn Future<Output = NodeResult> + Send>> {
        let state = Arc::clone(&self.0);
        Box::pin(async move {
            let node = state.node_name.clone();
            match crate::api::switch::run_switch(
                state,
                model.clone(),
                drain_max,
                crate::api::switch::MainMode { sidecars },
            )
            .await
            {
                Ok(o) => NodeResult {
                    node,
                    ok: o.ok,
                    duration_ms: o.duration_ms,
                    aborted_requests: o.aborted_requests,
                    error: o.error,
                },
                Err(refusal) => NodeResult {
                    node,
                    ok: false,
                    duration_ms: 0,
                    aborted_requests: 0,
                    error: Some(refusal.message(&model)),
                },
            }
        })
    }
}

/// 503 + Retry-After: no node can take the request right now.
fn no_node_available(desired: Option<&str>) -> Response {
    let message = match desired {
        Some(m) => format!("no node is serving '{m}' right now; retry shortly"),
        None => "no node has a model loaded; switch the cluster to one with \
                 POST /admin/models/switch"
            .to_string(),
    };
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": null,
            "code": "no_node_available",
        },
    });
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [(axum::http::header::RETRY_AFTER, "5")],
        axum::Json(body),
    )
        .into_response()
}

/// What a peer's answer means for the request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PeerVerdict {
    /// Hand the answer to the client.
    Deliver,
    /// The peer does not hold the cluster's model or is mid-switch: take
    /// it out of rotation and try another node.
    Reroute(&'static str),
}

/// Decide from the refusal headers of a peer's answer. A 409 from a peer
/// that DOES hold the cluster's model is the client's doing (it asked
/// for another model) and is delivered.
pub(crate) fn peer_verdict(
    code: Option<&str>,
    peer_model: Option<&str>,
    desired: Option<&str>,
) -> PeerVerdict {
    match code {
        Some("model_switching") => PeerVerdict::Reroute("a switch is running on the node"),
        Some("model_not_loaded") if desired.is_none() || peer_model != desired => {
            PeerVerdict::Reroute("the node does not hold the cluster's model")
        }
        _ => PeerVerdict::Deliver,
    }
}

pub(crate) async fn cluster_route_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(master) = state.master.clone() else {
        return next.run(req).await;
    };
    let local = LocalEngine(Arc::clone(&state));
    route(
        &master,
        &local,
        crate::main_modules::serve_router::max_body_bytes(),
        req,
        |req| next.run(req),
    )
    .await
}

/// Route one request: `serve_local` answers with the master's own
/// engine, everything else is passed on to a peer.
pub(crate) async fn route<F, Fut>(
    master: &Master,
    local: &dyn LocalNode,
    max_body: usize,
    req: Request,
    serve_local: F,
) -> Response
where
    F: FnOnce(Request) -> Fut,
    Fut: Future<Output = Response>,
{
    if !is_routable(req.method(), req.uri().path()) {
        return serve_local(req).await;
    }
    // The cluster is closed for new work from the moment a switch was
    // accepted until every node answered.
    if crate::switch::is_work_request(req.method(), req.uri().path())
        && let Some(target) = master.switching_to()
    {
        return crate::api::lazy_swap::model_switching(Some(&target), None);
    }

    let (parts, body) = req.into_parts();
    let bytes = match axum::body::to_bytes(body, max_body).await {
        Ok(b) => b,
        Err(e) => {
            return crate::api::compact::openai_error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("request body could not be read: {e}"),
            );
        }
    };
    let names = master.nodes.names();
    let mut key = route_key(
        &parts.method,
        parts.uri.path(),
        &parts.headers,
        &bytes,
        &names,
    );
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str().to_string())
        .unwrap_or_else(|| parts.uri.path().to_string());
    let own_name = master.nodes.local_name().to_string();
    let mut exclude: Vec<String> = Vec::new();
    let mut last_refusal: Option<Response> = None;

    loop {
        let Some(target) = master.nodes.pick(&key, master.local_load(local), &exclude) else {
            return last_refusal.unwrap_or_else(|| no_node_available(master.desired().as_deref()));
        };
        let entry = match target {
            Target::Local => {
                return serve_local(Request::from_parts(parts, Body::from(bytes))).await;
            }
            Target::Peer(entry) => entry,
        };
        let name = entry.peer.name.clone();
        let guard = NodeTable::enter(&entry);
        let answer = master
            .http
            .forward(
                &entry.peer.url,
                &parts.method,
                &path_and_query,
                &parts.headers,
                bytes.clone(),
                &own_name,
            )
            .await;
        let resp = match answer {
            Ok(resp) => resp,
            Err(e) => {
                let why = e.to_string();
                let before = master.nodes.mark_not_serving(&name, false, &why);
                tracing::error!("cluster: forward to '{name}' failed: {why}");
                if before.is_some_and(|b| b.reachable) {
                    crate::observe::emit(
                        crate::observe::Event::new(
                            5,
                            "node_unreachable",
                            format!(
                                "{name} did not take a forwarded request ({why}); it gets no \
                                 traffic and the request went to another node"
                            ),
                        )
                        .node(name.clone()),
                    );
                }
                exclude.push(name);
                // What the node held is out of reach: a new session.
                if matches!(key, RouteKey::Node(_)) {
                    key = RouteKey::Any;
                }
                continue;
            }
        };
        let header = |h: &str| resp.headers().get(h).and_then(|v| v.to_str().ok());
        let verdict = peer_verdict(
            header(ERROR_CODE_HEADER),
            header(LOADED_MODEL_HEADER),
            master.desired().as_deref(),
        );
        if let PeerVerdict::Reroute(why) = verdict {
            tracing::warn!("cluster: '{name}' refused a forwarded request: {why}");
            master.nodes.mark_not_serving(&name, true, why);
            exclude.push(name);
            if matches!(key, RouteKey::Node(_)) {
                key = RouteKey::Any;
            }
            last_refusal = Some(resp);
            continue;
        }
        let (head, body) = resp.into_parts();
        return Response::from_parts(head, Body::new(GuardedBody::new(body, guard)));
    }
}

#[cfg(test)]
#[path = "middleware_tests.rs"]
mod tests;
