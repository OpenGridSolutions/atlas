// SPDX-License-Identifier: AGPL-3.0-only

//! Weight loading from safetensors files (SBIO IORouter for filesystem I/O).

use crate::gpu::{DevicePtr, GpuBackend};
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::path::Path;

/// Advise the OS to evict a file's pages from the page cache.
///
/// On GB10 (unified memory), mmap'd safetensors share the GPU memory pool.
/// After copying tensors to GPU, the mmap pages linger in the page cache,
/// consuming memory that should be available for KV cache and inference buffers.
/// This function tells the kernel those pages are no longer needed.
#[cfg(target_os = "linux")]
pub(crate) fn evict_page_cache(file: &std::fs::File) {
    use std::os::unix::io::AsRawFd;
    // POSIX_FADV_DONTNEED = 4 on Linux (POSIX standard).
    // macOS lacks posix_fadvise — see the non-linux branch below.
    const POSIX_FADV_DONTNEED: libc::c_int = 4;
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn evict_page_cache(_file: &std::fs::File) {
    // No-op: macOS/BSD have no posix_fadvise. Apple Silicon UMA already
    // shares page cache with the GPU pool, so eviction is unnecessary.
}

/// Whether `ATLAS_SKIP_OOM_PREFLIGHT` downgrades the pre-flight `bail!` to a warning.
///
/// On GB10's unified memory, `cudaMemGetInfo` (and `/proc/meminfo MemAvailable`)
/// cannot see reclaimable UVM pages left by a previous process, so `free_memory()`
/// under-reports badly after a restart — a false OOM on a model that fits.
/// Skipping the estimate trades a bad up-front prediction for the measured
/// safety nets: [`check_oom_guard`] runs after every shard (unconditionally —
/// including after the managed-memory fallback engages), and per-tensor
/// allocation failures fall back to `cuMemAllocManaged`.
pub fn skip_oom_preflight() -> bool {
    std::env::var("ATLAS_SKIP_OOM_PREFLIGHT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Data type of a weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    BF16,
    FP32,
    FP8E4M3,
    FP8E8M0,
    UInt8,
    Int64,
    UInt32,
}

impl WeightDtype {
    pub fn byte_size(self) -> usize {
        match self {
            Self::BF16 => 2,
            Self::FP32 => 4,
            Self::FP8E4M3 => 1,
            Self::FP8E8M0 => 1,
            Self::UInt8 => 1,
            Self::Int64 => 8,
            Self::UInt32 => 4,
        }
    }

    /// Stable numeric code for the snapshot manifest (ATLASRAW format).
    /// Do not renumber — bump the snapshot `format_version` instead.
    pub fn to_code(self) -> u8 {
        match self {
            Self::BF16 => 0,
            Self::FP32 => 1,
            Self::FP8E4M3 => 2,
            Self::FP8E8M0 => 3,
            Self::UInt8 => 4,
            Self::Int64 => 5,
            Self::UInt32 => 6,
        }
    }

    /// Inverse of [`Self::to_code`].
    pub fn from_code(code: u8) -> Result<Self> {
        Ok(match code {
            0 => Self::BF16,
            1 => Self::FP32,
            2 => Self::FP8E4M3,
            3 => Self::FP8E8M0,
            4 => Self::UInt8,
            5 => Self::Int64,
            6 => Self::UInt32,
            other => bail!("unknown WeightDtype code {other}"),
        })
    }

    fn from_safetensors(dtype: safetensors::Dtype) -> Result<Self> {
        match dtype {
            safetensors::Dtype::BF16 => Ok(Self::BF16),
            safetensors::Dtype::F32 => Ok(Self::FP32),
            safetensors::Dtype::U8 => Ok(Self::UInt8),
            // I8: raw 1-byte container for 4-bit-packed NVFP4 (DeepSeek-V4 MTP
            // experts). Treat as UInt8 — signedness is irrelevant for packed FP4.
            safetensors::Dtype::I8 => Ok(Self::UInt8),
            safetensors::Dtype::F8_E4M3 => Ok(Self::FP8E4M3),
            safetensors::Dtype::F8_E8M0 => Ok(Self::FP8E8M0),
            safetensors::Dtype::I64 => Ok(Self::Int64),
            // U32: exception records of csf-compressed NVFP4 block scales
            // (Qwen3.8-Flash-Next routed experts).
            safetensors::Dtype::U32 => Ok(Self::UInt32),
            other => bail!("Unsupported safetensors dtype: {other:?}"),
        }
    }
}

/// A weight tensor on the GPU.
pub struct WeightTensor {
    pub ptr: DevicePtr,
    pub shape: Vec<usize>,
    pub dtype: WeightDtype,
}

impl WeightTensor {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_size(&self) -> usize {
        self.num_elements() * self.dtype.byte_size()
    }
}

/// A checkpoint tensor that is not loaded: where its bytes are on disk.
/// Used for tables whose rows are read on demand (`crate::row_table`).
#[derive(Debug, Clone, PartialEq)]
pub struct DiskTensor {
    /// Checkpoint file holding the tensor.
    pub path: std::path::PathBuf,
    /// Byte offset of the tensor's data in that file.
    pub data_offset: u64,
    pub shape: Vec<usize>,
    pub dtype: WeightDtype,
}

/// All model weights loaded onto the GPU, keyed by HuggingFace name.
pub struct WeightStore {
    weights: HashMap<String, WeightTensor>,
    /// Tensors deliberately left on disk, keyed like `weights`.
    on_disk: HashMap<String, DiskTensor>,
}

impl WeightStore {
    /// Create an empty weight store (for testing).
    pub fn empty() -> Self {
        Self {
            weights: HashMap::new(),
            on_disk: HashMap::new(),
        }
    }

    /// Crate-internal: wrap a pre-built map. Used by alternate loaders
    /// (e.g. `fast_weights::FastSafetensorsLoader`).
    pub(crate) fn from_map(weights: HashMap<String, WeightTensor>) -> Self {
        Self {
            weights,
            on_disk: HashMap::new(),
        }
    }

    /// Records tensors that stay on disk (see [`DiskTensor`]). A name must
    /// not be both loaded and on disk.
    pub fn register_on_disk(&mut self, tensors: Vec<(String, DiskTensor)>) -> Result<()> {
        for (name, t) in tensors {
            if self.weights.contains_key(&name) {
                bail!("tensor '{name}' is loaded and cannot also be registered as on-disk");
            }
            self.on_disk.insert(name, t);
        }
        Ok(())
    }

    /// Location of a tensor that was left on disk. Fails fast if unknown.
    pub fn on_disk(&self, name: &str) -> Result<&DiskTensor> {
        self.on_disk
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor '{name}' is not registered as on-disk"))
    }

    /// Names of the tensors left on disk.
    pub fn on_disk_names(&self) -> impl Iterator<Item = &str> {
        self.on_disk.keys().map(String::as_str)
    }

    /// Adds a tensor that was put on the device after loading (e.g. read
    /// from disk on demand). A name may be added once.
    pub fn insert(&mut self, name: String, tensor: WeightTensor) -> Result<()> {
        if self.weights.contains_key(&name) || self.on_disk.contains_key(&name) {
            bail!("tensor '{name}' is already in the store");
        }
        self.weights.insert(name, tensor);
        Ok(())
    }

    /// Get a weight tensor by name. Fails fast if not found.
    pub fn get(&self, name: &str) -> Result<&WeightTensor> {
        self.weights
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Weight '{name}' not found in store"))
    }

    /// Check if a weight exists.
    pub fn contains(&self, name: &str) -> bool {
        self.weights.contains_key(name)
    }

    /// Number of loaded weights.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True if no weights are loaded.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Iterator over all weight names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.weights.keys().map(|s| s.as_str())
    }

    /// Total bytes across all weight tensors on the GPU.
    pub fn total_bytes(&self) -> usize {
        self.weights.values().map(|w| w.byte_size()).sum()
    }

    /// Check if any tensor has FP8 dtype.
    pub fn has_fp8_weights(&self) -> bool {
        self.weights
            .values()
            .any(|w| matches!(w.dtype, WeightDtype::FP8E4M3))
    }

    /// Tensor names in sorted order. The arena migration and the snapshot
    /// manifest both need a deterministic layout; HashMap iteration order is
    /// not reproducible across processes.
    pub fn sorted_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.weights.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    /// Mutable tensor access for the arena migration (re-points `ptr` at an
    /// arena view). Crate-internal: the pointer field must not be mutable
    /// from outside loader/arena code.
    pub(crate) fn get_mut(&mut self, name: &str) -> Option<&mut WeightTensor> {
        self.weights.get_mut(name)
    }
}

/// SBIO IORouter trait for weight loading.
pub trait WeightLoader {
    fn load(
        &self,
        model_dir: &Path,
        gpu: &dyn GpuBackend,
        oom_reserve_bytes: usize,
    ) -> Result<WeightStore>;
}

/// Loads weights from safetensors files using mmap.
pub struct SafetensorsLoader {
    /// EP rank (0-based). Only used when ep_world_size > 1.
    pub ep_rank: usize,
    /// EP world size. When > 1, remote expert tensors are skipped.
    pub ep_world_size: usize,
    /// Total number of MoE experts in the model (for EP partitioning).
    pub num_experts: usize,
    /// Override for the peak memory multiplier in the pre-flight OOM check.
    /// Set from QuantFormat::peak_memory_multiplier() in the caller.
    /// When None, the pre-flight uses its own heuristic (1.3x NVFP4 / 1.5x FP8).
    pub peak_memory_multiplier: Option<f64>,
    /// Model-specific filter: tensors it names are not loaded (tables that
    /// stay on disk, parts of a checkpoint the model code does not use).
    /// `None` loads every tensor.
    pub skip_tensor: Option<fn(&str) -> bool>,
}

impl Default for SafetensorsLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetensorsLoader {
    /// Create a loader with no expert parallelism (loads all tensors).
    pub fn new() -> Self {
        Self {
            ep_rank: 0,
            ep_world_size: 1,
            num_experts: 0,
            peak_memory_multiplier: None,
            skip_tensor: None,
        }
    }

    /// Create a loader with EP-aware filtering.
    pub fn with_ep(ep_rank: usize, ep_world_size: usize, num_experts: usize) -> Self {
        Self {
            ep_rank,
            ep_world_size,
            num_experts,
            peak_memory_multiplier: None,
            skip_tensor: None,
        }
    }

    /// Check if a tensor should be skipped: by the model's filter, or under
    /// EP `*.experts.{E}.*` tensors where E is not in local range.
    /// MTP head experts are never skipped (small, fully replicated).
    fn should_skip_tensor(&self, name: &str) -> bool {
        if self.skip_tensor.is_some_and(|skip| skip(name)) {
            return true;
        }
        if self.ep_world_size <= 1 {
            return false;
        }
        // MTP head experts are small — always replicate, never shard.
        if name.starts_with("mtp.") {
            return false;
        }
        // Parse expert index from patterns like "*.experts.42.gate_proj*"
        if let Some(idx) = parse_expert_index(name) {
            let per_rank = self.num_experts / self.ep_world_size;
            let local_start = self.ep_rank * per_rank;
            let local_end = if self.ep_rank == self.ep_world_size - 1 {
                self.num_experts
            } else {
                local_start + per_rank
            };
            idx < local_start || idx >= local_end
        } else {
            false // Non-expert tensors are always loaded (replicated)
        }
    }
}

/// Parse expert index from tensor name (e.g. "model.layers.3.mlp.experts.42.gate_proj.weight" → 42).
pub(crate) fn parse_expert_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        if *part == "experts" && i + 1 < parts.len() {
            return parts[i + 1].parse().ok();
        }
    }
    None
}

#[cfg(test)]
mod dtype_tests;
mod loader;
pub mod mlx_int8;
pub(crate) use loader::{check_oom_guard, estimate_has_fp8, estimate_load_bytes};
