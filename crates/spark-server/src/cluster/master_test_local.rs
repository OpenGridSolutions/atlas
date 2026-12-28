// SPDX-License-Identifier: AGPL-3.0-only

//! The master's own engine for the cluster tests: no GPU behind it.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::cluster::master::{LocalNode, NodeResult};

/// The master's own engine without a GPU.
#[derive(Default)]
pub(crate) struct FakeLocal {
    pub model: parking_lot::Mutex<Option<String>>,
    pub sidecars: AtomicBool,
    pub sidecar: parking_lot::Mutex<Option<String>>,
    pub fail_switch: AtomicBool,
    pub unloadable: parking_lot::Mutex<Vec<String>>,
}

impl LocalNode for FakeLocal {
    fn loaded_model(&self) -> Option<String> {
        self.model.lock().clone()
    }
    fn inflight(&self) -> usize {
        0
    }
    fn concurrency(&self, model: &str) -> Option<u32> {
        (model == "ocr").then_some(2)
    }
    fn can_load(&self, model: &str) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send>> {
        let bad = self.unloadable.lock().iter().any(|m| m == model);
        let model = model.to_string();
        Box::pin(async move {
            if bad {
                Err(format!("model '{model}' is not registered on this server"))
            } else {
                Ok(())
            }
        })
    }
    fn loaded_sidecar(&self) -> Option<String> {
        self.sidecar.lock().clone()
    }
    fn switch_sidecar(&self, sidecar: String) -> Pin<Box<dyn Future<Output = NodeResult> + Send>> {
        let ok = self.sidecars.load(Ordering::Acquire) && !self.fail_switch.load(Ordering::Acquire);
        if ok {
            *self.sidecar.lock() = Some(sidecar);
        }
        Box::pin(async move {
            NodeResult {
                node: String::new(),
                ok,
                duration_ms: 1,
                aborted_requests: 0,
                error: (!ok).then(|| "the main model takes no sidecars".into()),
            }
        })
    }
    fn switch(
        &self,
        model: String,
        _drain_max: Option<Duration>,
        sidecars: bool,
    ) -> Pin<Box<dyn Future<Output = NodeResult> + Send>> {
        let ok = !self.fail_switch.load(Ordering::Acquire);
        if ok {
            *self.model.lock() = Some(model);
            self.sidecars.store(sidecars, Ordering::Release);
            *self.sidecar.lock() = None;
        }
        Box::pin(async move {
            NodeResult {
                node: String::new(),
                ok,
                duration_ms: 1,
                aborted_requests: 0,
                error: (!ok).then(|| "local load failed; previous model restored".into()),
            }
        })
    }
}
