// SPDX-License-Identifier: AGPL-3.0-only

//! The model a request named, carried from the model gates back to the
//! observability middleware so a failed request is recorded and pushed
//! with its model. A task-local: the handler runs inside the middleware's
//! future, and nothing has to be threaded through every handler's error
//! paths.

use std::future::Future;
use std::sync::Mutex;

tokio::task_local! {
    static REQUEST_MODEL: Mutex<Option<String>>;
}

/// Run `fut` and return its output with the model noted while it ran.
pub async fn capture<F: Future>(fut: F) -> (F::Output, Option<String>) {
    REQUEST_MODEL
        .scope(Mutex::new(None), async {
            let out = fut.await;
            let model = REQUEST_MODEL.with(|m| m.lock().ok().and_then(|mut m| m.take()));
            (out, model)
        })
        .await
}

/// Record the model of the request being handled. Outside [`capture`]
/// (background jobs such as the `/convert` worker) this does nothing.
pub fn note(model: &str) {
    if model.is_empty() {
        return;
    }
    let _ = REQUEST_MODEL.try_with(|m| {
        if let Ok(mut m) = m.lock() {
            *m = Some(model.to_string());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{capture, note};

    #[tokio::test]
    async fn the_noted_model_comes_back_with_the_output() {
        let (out, model) = capture(async {
            note("datalab-to/chandra-ocr-2");
            500
        })
        .await;
        assert_eq!(out, 500);
        assert_eq!(model.as_deref(), Some("datalab-to/chandra-ocr-2"));
    }

    #[tokio::test]
    async fn no_model_without_a_note_and_requests_do_not_share_one() {
        let (_, first) = capture(async { note("a") }).await;
        let (_, second) = capture(async {}).await;
        assert_eq!(first.as_deref(), Some("a"));
        assert_eq!(second, None);
        let (_, empty) = capture(async { note("") }).await;
        assert_eq!(empty, None);
    }

    #[tokio::test]
    async fn a_note_outside_a_request_is_ignored() {
        note("background-job");
    }
}
