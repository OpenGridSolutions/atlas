// SPDX-License-Identifier: AGPL-3.0-only

//! The forwarder against real local HTTP servers (no mocks): what a
//! client of the master would see when its request is served by a peer.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures::StreamExt;

use super::*;

/// Serve `app` on an ephemeral local port; returns its base URL.
pub(crate) async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

/// A port nothing listens on.
pub(crate) async fn dead_url() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{addr}")
}

#[tokio::test]
async fn a_forwarded_request_arrives_with_body_headers_and_marker() {
    let app = Router::new().route(
        "/v1/echo",
        post(|headers: HeaderMap, body: Bytes| async move {
            axum::Json(serde_json::json!({
                "body": String::from_utf8_lossy(&body),
                "retention": headers.get("x-atlas-session-retention-h").and_then(|v| v.to_str().ok()),
                "by": headers.get(FORWARDED_BY).and_then(|v| v.to_str().ok()),
                "session": headers.get("x-atlas-session").and_then(|v| v.to_str().ok()),
            }))
        }),
    );
    let base = serve(app).await;
    let mut headers = HeaderMap::new();
    headers.insert("x-atlas-session-retention-h", "48".parse().unwrap());
    headers.insert("x-atlas-session", "sess_dgx002-1".parse().unwrap());
    headers.insert("host", "atlas.example".parse().unwrap());
    let resp = PeerHttp::default()
        .forward(
            &base,
            &Method::POST,
            "/v1/echo?x=1",
            &headers,
            Bytes::from_static(b"{\"q\":1}"),
            "dgx1",
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(v["body"], "{\"q\":1}");
    assert_eq!(v["retention"], "48");
    assert_eq!(v["by"], "dgx1");
    assert_eq!(v["session"], "sess_dgx002-1");
}

#[tokio::test]
async fn status_and_headers_of_the_peer_reach_the_client() {
    let app = Router::new().route(
        "/v1/x",
        get(|| async {
            (
                StatusCode::CONFLICT,
                [
                    ("x-atlas-error-code", "model_not_loaded"),
                    ("retry-after", "5"),
                ],
                "nope",
            )
        }),
    );
    let base = serve(app).await;
    let resp = PeerHttp::default()
        .forward(
            &base,
            &Method::GET,
            "/v1/x",
            &HeaderMap::new(),
            Bytes::new(),
            "dgx1",
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(resp.headers()["x-atlas-error-code"], "model_not_loaded");
    assert_eq!(resp.headers()["retry-after"], "5");
}

#[tokio::test]
async fn sse_chunks_flow_through_as_they_are_produced() {
    let app = Router::new().route(
        "/v1/stream",
        post(|| async {
            let stream = futures::stream::unfold(0u32, |i| async move {
                if i == 3 {
                    return None;
                }
                if i > 0 {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                Some((
                    Ok::<_, Infallible>(Bytes::from(format!("data: {i}\n\n"))),
                    i + 1,
                ))
            });
            Response::builder()
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(stream))
                .unwrap()
        }),
    );
    let base = serve(app).await;
    let t0 = std::time::Instant::now();
    let resp = PeerHttp::default()
        .forward(
            &base,
            &Method::POST,
            "/v1/stream",
            &HeaderMap::new(),
            Bytes::new(),
            "dgx1",
        )
        .await
        .unwrap();
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    let mut body = resp.into_body().into_data_stream();
    let first = body.next().await.unwrap().unwrap();
    assert_eq!(&first[..], b"data: 0\n\n");
    assert!(
        t0.elapsed() < Duration::from_millis(140),
        "the first chunk must not wait for the whole stream ({:?})",
        t0.elapsed()
    );
    let mut rest = Vec::new();
    while let Some(c) = body.next().await {
        rest.extend_from_slice(&c.unwrap());
    }
    assert_eq!(rest, b"data: 1\n\ndata: 2\n\n");
}

/// Sets the flag when the peer's response stream is dropped.
struct Dropped(Arc<AtomicBool>);
impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[tokio::test]
async fn a_client_that_goes_away_ends_the_request_on_the_peer() {
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    let app = Router::new().route(
        "/v1/stream",
        post(move || {
            let guard = Dropped(Arc::clone(&flag));
            async move {
                let stream = futures::stream::unfold(guard, |g| async move {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Some((Ok::<_, Infallible>(Bytes::from_static(b"data: x\n\n")), g))
                });
                Body::from_stream(stream).into_response()
            }
        }),
    );
    let base = serve(app).await;
    let resp = PeerHttp::default()
        .forward(
            &base,
            &Method::POST,
            "/v1/stream",
            &HeaderMap::new(),
            Bytes::new(),
            "dgx1",
        )
        .await
        .unwrap();
    let mut body = resp.into_body().into_data_stream();
    body.next().await.unwrap().unwrap();
    drop(body); // the client disconnected
    for _ in 0..100 {
        if dropped.load(Ordering::Acquire) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the peer kept generating after the client went away");
}

#[tokio::test]
async fn an_unreachable_peer_is_an_error_not_a_hang() {
    let base = dead_url().await;
    let err = PeerHttp::new(Duration::from_millis(500))
        .forward(
            &base,
            &Method::GET,
            "/health",
            &HeaderMap::new(),
            Bytes::new(),
            "dgx1",
        )
        .await
        .expect_err("nothing listens there");
    assert!(matches!(err, PeerError::Unreachable(_)), "{err}");
}

#[tokio::test]
async fn control_calls_return_status_and_json_and_honour_their_bound() {
    let app = Router::new()
        .route(
            "/admin/models/switch",
            post(|body: Bytes| async move {
                let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    axum::Json(serde_json::json!({"ok": false, "model": v["model"]})),
                )
            }),
        )
        .route(
            "/slow",
            get(|| async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                axum::Json(serde_json::json!({}))
            }),
        )
        .route("/text", get(|| async { "not json" }));
    let base = serve(app).await;
    let http = PeerHttp::default();
    let (status, v) = http
        .call_json(
            &base,
            Method::POST,
            "/admin/models/switch",
            Some(&serde_json::json!({"model": "m"})),
            None,
        )
        .await
        .unwrap();
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(v["model"], "m");
    let slow = http
        .call_json(
            &base,
            Method::GET,
            "/slow",
            None,
            Some(Duration::from_millis(100)),
        )
        .await;
    assert!(matches!(slow, Err(PeerError::Timeout)));
    let text = http
        .call_json(&base, Method::GET, "/text", None, None)
        .await;
    assert!(matches!(text, Err(PeerError::BadResponse(_))));
}
