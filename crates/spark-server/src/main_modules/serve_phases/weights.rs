// SPDX-License-Identifier: AGPL-3.0-only

//! Weight-store loading: main checkpoint, prefix auto-detect, DFlash drafter.

use std::path::Path;

use anyhow::{Context, Result};

use atlas_core::config::ModelConfig;

use crate::cli;

pub(crate) fn quant_multiplier(config: &ModelConfig) -> Option<f64> {
    // The qwen4_exp family computes every weight in its checkpoint format:
    // no derived copies are built at load time.
    if config.model_type == "minimax_m2"
        || config.model_type == "step3p7"
        || config.qwen4_exp.is_some()
    {
        Some(1.02)
    } else if config
        .quantization_config
        .as_ref()
        .is_some_and(|qc| qc.quant_method == "fp8")
    {
        Some(1.05)
    } else {
        None
    }
}

pub(crate) fn load_weight_store(
    args: &cli::ServeArgs,
    config: &ModelConfig,
    model_dir: &Path,
    gpu: &dyn spark_runtime::gpu::GpuBackend,
    ep_rank: usize,
    ep_size: usize,
    oom_reserve_bytes: usize,
) -> Result<spark_runtime::weights::WeightStore> {
    use spark_runtime::weights::WeightLoader;
    let mult = quant_multiplier(config);
    // Families that leave part of the checkpoint on disk or unused.
    let filter = spark_model::factory::loader_for_config(config)?.tensor_filter();
    let skip_tensor = filter.map(|f| f.skip);
    let use_fast_load =
        !args.no_fast_load && std::env::var("ATLAS_FAST_LOAD").ok().as_deref() != Some("0");
    let mut store = if use_fast_load {
        #[cfg(unix)]
        {
            tracing::info!("Using fast weight loader (O_DIRECT + pipelined read/copy)");
            let mut loader = if ep_size > 1 {
                spark_runtime::fast_weights::FastSafetensorsLoader::with_ep(
                    ep_rank,
                    ep_size,
                    config.num_experts,
                )
            } else {
                spark_runtime::fast_weights::FastSafetensorsLoader::new()
            };
            loader.peak_memory_multiplier = mult;
            loader.skip_tensor = skip_tensor;
            loader.prefetch_shards = args.fast_load_prefetch_shards
                || std::env::var("ATLAS_FAST_LOAD_PREFETCH_SHARDS")
                    .ok()
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            if loader.prefetch_shards {
                tracing::info!("Fast weight loader shard prefetch/readahead enabled");
            }
            loader
                .load(model_dir, gpu, oom_reserve_bytes)
                .context("Failed to load model weights (fast loader)")?
        }
        #[cfg(not(unix))]
        {
            anyhow::bail!("--fast-load requires a Unix host (needs O_DIRECT / posix_fadvise)");
        }
    } else {
        let mut loader = if ep_size > 1 {
            spark_runtime::weights::SafetensorsLoader::with_ep(ep_rank, ep_size, config.num_experts)
        } else {
            spark_runtime::weights::SafetensorsLoader::new()
        };
        loader.peak_memory_multiplier = mult;
        loader.skip_tensor = skip_tensor;
        loader
            .load(model_dir, gpu, oom_reserve_bytes)
            .context("Failed to load model weights")?
    };
    register_on_disk_tensors(&mut store, config, model_dir)?;
    tracing::info!("Loaded {} weight tensors", store.len());
    Ok(store)
}

/// Records where the tensors are that the model's family leaves in the
/// checkpoint files (`TensorFilter::on_disk`). Every path that builds a
/// weight store calls this: the safetensors load above and the snapshot
/// reload of a model switch, which restores only the loaded tensors.
pub(crate) fn register_on_disk_tensors(
    store: &mut spark_runtime::weights::WeightStore,
    config: &ModelConfig,
    model_dir: &Path,
) -> Result<()> {
    let Some(filter) = spark_model::factory::loader_for_config(config)?.tensor_filter() else {
        return Ok(());
    };
    let on_disk = spark_runtime::fast_weights::locate_tensors(model_dir, filter.on_disk)?;
    tracing::info!(
        "{} tensors stay on disk and are read on demand",
        on_disk.len()
    );
    store.register_on_disk(on_disk)
}

/// Arena + manifest produced by the post-load migration; consumed by the
/// hot-swap admin endpoints (snapshot/unload/load).
#[cfg(unix)]
pub(crate) struct ArenaState {
    pub arena: std::sync::Arc<spark_runtime::weights_arena::WeightsArena>,
    pub manifest: Vec<spark_runtime::weights_arena::ArenaTensorEntry>,
}

/// Migrate the loaded weight store into a process-lifetime mmap arena
/// (HOTSWAP_MVP_PLAN.md Task 2). Returns `None` when disabled
/// (`--weights-arena-gb 0`), which also disables hot-swap.
#[cfg(unix)]
pub(crate) fn migrate_weights_to_arena(
    args: &cli::ServeArgs,
    gpu: &dyn spark_runtime::gpu::GpuBackend,
    store: &mut spark_runtime::weights::WeightStore,
) -> Result<Option<ArenaState>> {
    use spark_runtime::weights_arena::{WeightsArena, migrate_weight_store};

    if args.weights_arena_gb <= 0.0 {
        tracing::info!("Weights arena disabled (--weights-arena-gb 0) — hot-swap unavailable");
        return Ok(None);
    }
    let capacity = (args.weights_arena_gb * 1024.0 * 1024.0 * 1024.0) as usize;
    let need = store.total_bytes();
    // Bump padding is < 256 B per tensor; 1.01x covers it with margin.
    if (need as f64 * 1.01) as usize > capacity {
        anyhow::bail!(
            "weights ({:.2} GiB) do not fit the {:.1} GiB arena — \
             raise --weights-arena-gb",
            need as f64 / (1024.0 * 1024.0 * 1024.0),
            args.weights_arena_gb,
        );
    }

    let arena = WeightsArena::new(capacity, args.arena_host_register)?;
    // Free-guard first: from here on, gpu.free() of any arena interior
    // pointer (e.g. the MoE-transpose paths, trace §4.1) is a no-op.
    arena.protect_on(gpu);
    // Functional GPU-touch assertion, NOT cuPointerGetAttribute (which
    // reports status 1 on unregistered mmap even though access works).
    arena.ats_self_test(gpu)?;
    tracing::info!(
        "Weights arena: base {}, {:.1} GiB, host_registered={} — ATS self-test OK",
        arena.base(),
        arena.capacity() as f64 / (1024.0 * 1024.0 * 1024.0),
        arena.host_registered(),
    );

    let (manifest, stats) = migrate_weight_store(gpu, &arena, store)?;
    tracing::info!(
        "Arena migration: {} tensors → {} memcpys in {} shards, {:.2} GiB in {} ms \
         ({:.2} GiB/s), arena used {:.2} GiB, freed {} loader allocations",
        stats.tensors,
        stats.copies,
        stats.shards,
        stats.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        stats.duration_ms,
        stats.bytes as f64
            / (1024.0 * 1024.0 * 1024.0)
            / (stats.duration_ms.max(1) as f64 / 1000.0),
        stats.arena_used as f64 / (1024.0 * 1024.0 * 1024.0),
        stats.freed_ptrs,
    );

    Ok(Some(ArenaState {
        arena: std::sync::Arc::new(arena),
        manifest,
    }))
}

pub(crate) fn auto_detect_weight_prefix(
    store: &spark_runtime::weights::WeightStore,
    config: &mut ModelConfig,
) {
    if config.weight_prefix.is_empty() && config.nested_config {
        config.weight_prefix = if store.contains("language_model.model.embed_tokens.weight") {
            "language_model.model".to_string()
        } else if store.contains("model.language_model.embed_tokens.weight") {
            "model.language_model".to_string()
        } else {
            let scanned = store
                .names()
                .find(|k| k.contains(".layers.0."))
                .and_then(|k| k.split(".layers.0.").next())
                .map(|s| s.to_string());
            if let Some(ref prefix) = scanned {
                tracing::info!("Auto-detected weight prefix: '{prefix}'");
            }
            scanned.unwrap_or_else(|| "model".to_string())
        };
    }
    if !config.weight_prefix.is_empty() {
        tracing::info!("Weight prefix: {}", config.weight_prefix);
    }
}

pub(crate) fn load_dflash_drafter(
    args: &cli::ServeArgs,
    ptx_set: &atlas_kernels::TargetPtxSet,
    gpu: &dyn spark_runtime::gpu::GpuBackend,
) -> Result<
    Option<(
        spark_runtime::weights::WeightStore,
        spark_model::weight_loader::DflashConfig,
    )>,
> {
    use spark_runtime::weights::WeightLoader;
    if !args.dflash {
        return Ok(None);
    }
    let drafter_id = args
        .draft_model
        .clone()
        .or_else(|| ptx_set.dflash.as_ref().map(|d| d.draft_model.to_string()))
        .context(
            "--dflash set but no drafter HF id provided: pass --draft-model <ID> \
             or use a target whose MODEL.toml has a [dflash] section",
        )?;
    tracing::info!("DFlash: resolving drafter '{drafter_id}'");
    let drafter_dir =
        crate::model_resolver::resolve_model_dir(&drafter_id, args.cache_dir.as_deref())
            .context("Failed to resolve DFlash drafter checkpoint")?;
    let drafter_config_json = std::fs::read_to_string(drafter_dir.join("config.json"))
        .with_context(|| {
            format!(
                "Failed to read drafter config.json at {}",
                drafter_dir.display()
            )
        })?;
    let drafter_config =
        spark_model::weight_loader::dflash_loader::parse_dflash_config(&drafter_config_json)?;
    let mut loader = spark_runtime::weights::SafetensorsLoader::new();
    loader.peak_memory_multiplier = None;
    let drafter_store = loader
        .load(&drafter_dir, gpu, 0)
        .context("Failed to load DFlash drafter weights")?;
    tracing::info!(
        "DFlash drafter store: {} tensors, {} bytes",
        drafter_store.len(),
        drafter_store.total_bytes()
    );
    Ok(Some((drafter_store, drafter_config)))
}
