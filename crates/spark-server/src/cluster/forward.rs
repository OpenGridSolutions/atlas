// SPDX-License-Identifier: AGPL-3.0-only

//! HTTP to the peers (SBIO: the only place the master talks to another
//! node). Two shapes:
//!
//! - [`PeerHttp::forward`] passes a client request on and hands the
//!   peer's response back as it arrives — SSE streams flow through
//!   unchanged, there is no time limit, and dropping the response (the
//!   client went away) closes the connection to the peer, which ends the
//!   request there.
//! - [`PeerHttp::call_json`] is the control channel (health, switch,
//!   events): small JSON in, small JSON out, with an optional bound.

use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;

/// Marks a request the master passed on (logs on the peer).
pub const FORWARDED_BY: &str = "x-atlas-forwarded-by";

#[derive(Debug)]
pub enum PeerError {
    /// No response head: connect failed, connection reset, bad URL.
    Unreachable(String),
    /// The bound of a control call expired.
    Timeout,
    /// The control call answered something that is not JSON.
    BadResponse(String),
}

impl std::fmt::Display for PeerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreachable(e) => write!(f, "unreachable: {e}"),
            Self::Timeout => write!(f, "no answer within the time limit"),
            Self::BadResponse(e) => write!(f, "unexpected answer: {e}"),
        }
    }
}

#[derive(Clone)]
pub struct PeerHttp {
    client: Client<HttpConnector, Body>,
}

impl Default for PeerHttp {
    fn default() -> Self {
        Self::new(Duration::from_secs(5))
    }
}

/// Headers that belong to one hop and must not travel on.
fn hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

impl PeerHttp {
    pub fn new(connect_timeout: Duration) -> Self {
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(connect_timeout));
        connector.set_nodelay(true);
        Self {
            client: Client::builder(TokioExecutor::new()).build(connector),
        }
    }

    fn uri(base: &str, path_and_query: &str) -> Result<Uri, PeerError> {
        format!("{base}{path_and_query}")
            .parse()
            .map_err(|e| PeerError::Unreachable(format!("bad peer URL: {e}")))
    }

    /// Pass a request on to `base`. The response body is the peer's body,
    /// streamed.
    pub async fn forward(
        &self,
        base: &str,
        method: &Method,
        path_and_query: &str,
        headers: &HeaderMap,
        body: Bytes,
        forwarded_by: &str,
    ) -> Result<Response<Body>, PeerError> {
        let mut req = Request::builder()
            .method(method.clone())
            .uri(Self::uri(base, path_and_query)?);
        for (k, v) in headers {
            if !hop_by_hop(k) {
                req = req.header(k, v);
            }
        }
        let req = req
            .header(FORWARDED_BY, forwarded_by)
            .body(Body::from(body))
            .map_err(|e| PeerError::Unreachable(format!("building the request: {e}")))?;
        let resp = self
            .client
            .request(req)
            .await
            .map_err(|e| PeerError::Unreachable(format!("{e}")))?;
        let (mut parts, incoming) = resp.into_parts();
        parts.headers.remove("connection");
        parts.headers.remove("keep-alive");
        parts.headers.remove("transfer-encoding");
        Ok(Response::from_parts(parts, Body::new(incoming)))
    }

    /// Control call: `body` (if any) as JSON, the answer parsed as JSON
    /// together with its status. `limit == None` waits as long as the
    /// peer keeps the connection open.
    pub async fn call_json(
        &self,
        base: &str,
        method: Method,
        path: &str,
        body: Option<&serde_json::Value>,
        limit: Option<Duration>,
    ) -> Result<(StatusCode, serde_json::Value), PeerError> {
        let payload = match body {
            Some(v) => Bytes::from(v.to_string()),
            None => Bytes::new(),
        };
        let req = Request::builder()
            .method(method)
            .uri(Self::uri(base, path)?)
            .header("content-type", "application/json")
            .body(Body::from(payload))
            .map_err(|e| PeerError::Unreachable(format!("building the request: {e}")))?;
        let exchange = async {
            let resp = self
                .client
                .request(req)
                .await
                .map_err(|e| PeerError::Unreachable(format!("{e}")))?;
            let status = resp.status();
            let bytes = axum::body::to_bytes(Body::new(resp.into_body()), 8 << 20)
                .await
                .map_err(|e| PeerError::Unreachable(format!("reading the answer: {e}")))?;
            let v = serde_json::from_slice(&bytes).map_err(|e| {
                PeerError::BadResponse(format!("HTTP {status}, body is not JSON: {e}"))
            })?;
            Ok((status, v))
        };
        match limit {
            Some(d) => tokio::time::timeout(d, exchange)
                .await
                .unwrap_or(Err(PeerError::Timeout)),
            None => exchange.await,
        }
    }
}

#[cfg(test)]
#[path = "forward_tests.rs"]
pub(crate) mod tests;
