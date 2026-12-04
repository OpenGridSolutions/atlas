// SPDX-License-Identifier: AGPL-3.0-only

//! Opt-in stage timing of the family's prefill path
//! (`ATLAS_QWEN4_STAGE_TIMING=1`, read once). Every stage boundary then
//! synchronizes the stream and books the time since the previous boundary
//! to the stage it closes; without the variable a boundary costs one
//! relaxed flag read. For profiling only: the synchronization serializes
//! the GPU work.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

/// (stage, milliseconds, calls) in order of first appearance.
pub type StageTimes = Vec<(&'static str, f64, u32)>;

static ON: OnceLock<bool> = OnceLock::new();

thread_local! {
    static STATE: RefCell<(Option<Instant>, StageTimes)> = const { RefCell::new((None, Vec::new())) };
}

pub fn enabled() -> bool {
    *ON.get_or_init(|| std::env::var("ATLAS_QWEN4_STAGE_TIMING").is_ok_and(|v| v == "1"))
}

/// Starts timing at the current point of the stream.
pub(in crate::layers::qwen4_exp) fn start(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    gpu.synchronize(stream)?;
    STATE.with(|s| s.borrow_mut().0 = Some(Instant::now()));
    Ok(())
}

/// Books the time since the previous boundary to `stage`.
pub(in crate::layers::qwen4_exp) fn mark(
    gpu: &dyn GpuBackend,
    stream: u64,
    stage: &'static str,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    gpu.synchronize(stream)?;
    let now = Instant::now();
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(t) = s.0 {
            let ms = (now - t).as_secs_f64() * 1e3;
            match s.1.iter_mut().find(|e| e.0 == stage) {
                Some(e) => {
                    e.1 += ms;
                    e.2 += 1;
                }
                None => s.1.push((stage, ms, 1)),
            }
        }
        s.0 = Some(now);
    });
    Ok(())
}

/// The stage times booked on this thread since the last call.
pub fn take() -> StageTimes {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.0 = None;
        std::mem::take(&mut s.1)
    })
}
