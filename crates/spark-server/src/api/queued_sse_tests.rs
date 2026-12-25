// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the deferred SSE response of a compacting request:
//! immediate `: compacting`, keep-alives, and in-stream `error` events
//! once the HTTP status is committed.

use std::time::Duration;

use axum::body::{Body, BodyDataStream, Bytes};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;

use super::{Inner, respond_while_compacting};

fn sse_inner(chunks: &'static [&'static str]) -> Inner {
    Box::pin(async move {
        let stream = futures::stream::iter(
            chunks
                .iter()
                .map(|c| Ok::<_, std::convert::Infallible>(Bytes::from_static(c.as_bytes()))),
        );
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Body::from_stream(stream))
            .unwrap()
    })
}

fn json_error_inner(status: StatusCode, body: &'static str) -> Inner {
    Box::pin(
        async move { (status, [(header::CONTENT_TYPE, "application/json")], body).into_response() },
    )
}

fn open(resp: Response) -> BodyDataStream {
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );
    resp.into_body().into_data_stream()
}

async fn next_chunk(stream: &mut BodyDataStream) -> Option<String> {
    let chunk = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("a chunk within 2 s")?;
    Some(String::from_utf8(chunk.expect("body error").to_vec()).unwrap())
}

async fn drain(stream: &mut BodyDataStream) -> String {
    let mut out = String::new();
    while let Some(c) = next_chunk(stream).await {
        out.push_str(&c);
    }
    out
}

/// The JSON payload of the SSE `error` event in `text`.
fn error_payload(text: &str) -> serde_json::Value {
    let line = text
        .lines()
        .skip_while(|l| *l != "event: error")
        .find(|l| l.starts_with("data: {"))
        .unwrap_or_else(|| panic!("no error event in {text:?}"));
    serde_json::from_str(&line["data: ".len()..]).unwrap()
}

/// CMP-10: HTTP 200 + SSE head + `: compacting` arrive before the inner
/// handler answers; its SSE body is spliced in verbatim afterwards.
#[tokio::test]
async fn compacting_comment_arrives_before_the_inner_stream() {
    let inner = sse_inner(&["data: {\"a\":1}\n\n", "data: [DONE]\n\n"]);
    let mut body = open(respond_while_compacting(Duration::from_secs(30), inner));
    assert_eq!(
        next_chunk(&mut body).await.as_deref(),
        Some(": compacting\n\n")
    );
    let rest = drain(&mut body).await;
    assert_eq!(rest, "data: {\"a\":1}\n\ndata: [DONE]\n\n");
}

/// Keep-alive comments tick while the inner handler is still working.
#[tokio::test]
async fn keepalive_comments_tick_while_compacting() {
    let inner: Inner = Box::pin(async {
        tokio::time::sleep(Duration::from_millis(120)).await;
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/event-stream")],
            "data: [DONE]\n\n",
        )
            .into_response()
    });
    let mut body = open(respond_while_compacting(Duration::from_millis(20), inner));
    let rest = drain(&mut body).await;
    assert!(
        rest.matches(": compacting\n\n").count() >= 3,
        "expected several keep-alives, got {rest:?}"
    );
    assert!(rest.ends_with("data: [DONE]\n\n"), "{rest:?}");
}

/// A non-SSE inner response (validation error after the head is out)
/// cannot change the committed status — it becomes an `error` event
/// carrying the original status and body.
#[tokio::test]
async fn non_sse_inner_response_is_wrapped_as_an_error_event() {
    let inner = json_error_inner(
        StatusCode::BAD_REQUEST,
        r#"{"error":{"message":"prompt too long"}}"#,
    );
    let mut body = open(respond_while_compacting(Duration::from_secs(30), inner));
    let rest = drain(&mut body).await;
    let payload = error_payload(&rest);
    assert_eq!(payload["error"]["code"], "http_400");
    assert!(
        payload["error"]["message"]
            .as_str()
            .unwrap()
            .contains("prompt too long")
    );
    assert!(rest.ends_with("data: [DONE]\n\n"), "{rest:?}");
}
