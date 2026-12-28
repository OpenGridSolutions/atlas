// SPDX-License-Identifier: AGPL-3.0-only

//! The process's one stream for sidecar models.

use anyhow::Result;

use super::AtlasCudaBackend;

impl AtlasCudaBackend {
    /// Switch this handle onto the process's ONE sidecar stream (created on
    /// first use). A sidecar model is loaded and unloaded many times; a
    /// private stream per load would leave a stream and its per-stream
    /// scratch (the cuBLASLt workspace) behind each time. One sidecar runs
    /// at a time, so one stream serves them all.
    pub fn use_sidecar_stream(&mut self) -> Result<()> {
        static SIDECAR_STREAM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if let Some(stream) = SIDECAR_STREAM.get() {
            self.default_stream = *stream;
            return Ok(());
        }
        self.use_private_stream()?;
        // A racing first use keeps the stream that won.
        self.default_stream = *SIDECAR_STREAM.get_or_init(|| self.default_stream);
        Ok(())
    }
}
