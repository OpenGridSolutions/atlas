// SPDX-License-Identifier: AGPL-3.0-only

//! Node-local state of the explicit model switch
//! (docs/design/cluster-master.md §3).
//!
//! Models change only on `POST /admin/models/switch`. This module holds
//! what the HTTP layer needs to make that safe without touching the GPU:
//!
//! - the in-flight count of work requests (a request is in flight from
//!   its admission until the last byte of its response body);
//! - the switch phase — while a switch runs, new work is refused and a
//!   second switch is rejected;
//! - the model the operator asked for last (`desired`), so `/health` can
//!   tell "serving what was asked" from "the last switch failed".
//!
//! Pure state: the drain/unload/load itself lives in `api::switch`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// What a running switch is waiting for (reported by the status endpoint).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchStage {
    /// Waiting for in-flight requests to finish.
    Draining,
    /// Unload + load in progress.
    Loading,
}

impl SwitchStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Draining => "draining",
            Self::Loading => "loading",
        }
    }
}

#[derive(Clone, Debug)]
struct Running {
    target: String,
    started: Instant,
    stage: SwitchStage,
}

/// Outcome of the last finished switch on this node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwitchOutcome {
    pub target: String,
    pub ok: bool,
    pub duration_ms: u64,
    /// Requests that were still running when `drain_max_s` expired and
    /// were ended with `finish_reason: "model_swap"`.
    pub aborted_requests: usize,
    pub error: Option<String>,
}

#[derive(Default)]
struct Inner {
    running: Option<Running>,
    desired: Option<String>,
    last: Option<SwitchOutcome>,
}

/// Why new work was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Switching {
    pub target: String,
}

pub struct SwitchState {
    inner: parking_lot::Mutex<Inner>,
    inflight: AtomicUsize,
    idle: tokio::sync::Notify,
}

impl Default for SwitchState {
    fn default() -> Self {
        Self {
            inner: parking_lot::Mutex::new(Inner::default()),
            inflight: AtomicUsize::new(0),
            idle: tokio::sync::Notify::new(),
        }
    }
}

/// Keeps one work request counted as in flight until dropped.
pub struct InflightGuard(Arc<SwitchState>);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if self.0.inflight.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.idle.notify_waiters();
        }
    }
}

/// Exclusive right to run the switch; releasing it records the outcome
/// and reopens the node for work.
pub struct SwitchClaim {
    state: Arc<SwitchState>,
    target: String,
    started: Instant,
    finished: bool,
}

impl SwitchClaim {
    pub fn set_stage(&self, stage: SwitchStage) {
        if let Some(r) = self.state.inner.lock().running.as_mut() {
            r.stage = stage;
        }
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// End the switch with its result.
    pub fn finish(mut self, aborted_requests: usize, error: Option<String>) -> SwitchOutcome {
        let outcome = SwitchOutcome {
            target: self.target.clone(),
            ok: error.is_none(),
            duration_ms: self.started.elapsed().as_millis() as u64,
            aborted_requests,
            error,
        };
        let mut g = self.state.inner.lock();
        g.running = None;
        g.last = Some(outcome.clone());
        self.finished = true;
        outcome
    }
}

impl Drop for SwitchClaim {
    fn drop(&mut self) {
        // A claim dropped without `finish` (handler future cancelled,
        // panic) must not leave the node closed forever.
        if !self.finished {
            let mut g = self.state.inner.lock();
            g.running = None;
            g.last = Some(SwitchOutcome {
                target: self.target.clone(),
                ok: false,
                duration_ms: self.started.elapsed().as_millis() as u64,
                aborted_requests: 0,
                error: Some("switch was interrupted before it finished".into()),
            });
        }
    }
}

impl SwitchState {
    /// Admit one work request, unless a switch is running. Taken under
    /// the same lock `begin` uses, so no request slips in after a switch
    /// started counting.
    pub fn try_enter(self: &Arc<Self>) -> Result<InflightGuard, Switching> {
        let g = self.inner.lock();
        if let Some(r) = g.running.as_ref() {
            return Err(Switching {
                target: r.target.clone(),
            });
        }
        self.inflight.fetch_add(1, Ordering::AcqRel);
        Ok(InflightGuard(Arc::clone(self)))
    }

    /// Start a switch to `target`. Refused while another one runs.
    pub fn begin(self: &Arc<Self>, target: &str) -> Result<SwitchClaim, Switching> {
        let mut g = self.inner.lock();
        if let Some(r) = g.running.as_ref() {
            return Err(Switching {
                target: r.target.clone(),
            });
        }
        let started = Instant::now();
        g.running = Some(Running {
            target: target.to_string(),
            started,
            stage: SwitchStage::Draining,
        });
        g.desired = Some(target.to_string());
        Ok(SwitchClaim {
            state: Arc::clone(self),
            target: target.to_string(),
            started,
            finished: false,
        })
    }

    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }

    /// Wait until no work request is in flight. `max == None` waits
    /// without a bound. Returns the number still in flight when the wait
    /// ended (0 = drained).
    pub async fn wait_idle(&self, max: Option<Duration>) -> usize {
        let deadline = max.map(|d| Instant::now() + d);
        loop {
            let notified = self.idle.notified();
            let n = self.inflight();
            if n == 0 {
                return 0;
            }
            // The notify is an accelerator; the bounded sleep covers a
            // guard dropped between the count read and the registration.
            let mut nap = Duration::from_millis(200);
            if let Some(d) = deadline {
                let left = d.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return n;
                }
                nap = nap.min(left);
            }
            let _ = tokio::time::timeout(nap, notified).await;
        }
    }

    /// Target of the running switch, if any.
    pub fn switching_to(&self) -> Option<String> {
        self.inner.lock().running.as_ref().map(|r| r.target.clone())
    }

    /// The model asked for last; `None` until the first switch.
    pub fn desired(&self) -> Option<String> {
        self.inner.lock().desired.clone()
    }

    /// Record the model this node is meant to serve without running a
    /// switch (boot model, restored state).
    pub fn set_desired(&self, model: Option<String>) {
        self.inner.lock().desired = model;
    }

    pub fn last(&self) -> Option<SwitchOutcome> {
        self.inner.lock().last.clone()
    }

    /// Status document of `GET /admin/models/switch`.
    pub fn status_json(&self, loaded: Option<&str>) -> serde_json::Value {
        let g = self.inner.lock();
        serde_json::json!({
            "desired_model": g.desired,
            "loaded_model": loaded,
            "in_flight_requests": self.inflight(),
            "switch": g.running.as_ref().map(|r| serde_json::json!({
                "target": r.target,
                "stage": r.stage.as_str(),
                "elapsed_ms": r.started.elapsed().as_millis() as u64,
            })),
            "last_switch": g.last.as_ref().map(outcome_json),
        })
    }
}

pub fn outcome_json(o: &SwitchOutcome) -> serde_json::Value {
    serde_json::json!({
        "model": o.target,
        "ok": o.ok,
        "duration_ms": o.duration_ms,
        "aborted_requests": o.aborted_requests,
        "error": o.error,
    })
}

/// Node condition for `/health` and the master's routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeCondition {
    /// The desired model is loaded and serving.
    Ready,
    /// A switch is running.
    Switching,
    /// Nothing is loaded and nothing was asked for yet.
    NoModel,
    /// The loaded model is not the desired one (the last switch failed).
    SwitchFailed,
}

impl NodeCondition {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Switching => "switching",
            Self::NoModel => "no_model",
            Self::SwitchFailed => "switch_failed",
        }
    }
}

/// Derive the node condition from the switch state and the loaded model.
pub fn condition(switching: bool, desired: Option<&str>, loaded: Option<&str>) -> NodeCondition {
    if switching {
        return NodeCondition::Switching;
    }
    match (desired, loaded) {
        (Some(d), Some(l)) if d == l => NodeCondition::Ready,
        (Some(_), _) => NodeCondition::SwitchFailed,
        (None, Some(_)) => NodeCondition::Ready,
        (None, None) => NodeCondition::NoModel,
    }
}

/// Requests that need the loaded model (or occupy the GPU) and therefore
/// count as in flight and are refused while a switch runs. Everything
/// else — health, metrics, admin, introspection, stored objects, job
/// polling — stays reachable during a switch.
pub fn is_work_request(method: &axum::http::Method, path: &str) -> bool {
    const WORK: [&str; 16] = [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/embeddings",
        "/v1/rerank",
        "/rerank",
        "/v1/translate",
        "/v1/ocr",
        "/v1/audio/transcriptions",
        "/v1/images/generations",
        "/v1/images/edits",
        "/tokenize",
        "/detokenize",
        "/convert",
    ];
    method == axum::http::Method::POST && WORK.contains(&path)
}

#[cfg(test)]
#[path = "switch_tests.rs"]
mod tests;
