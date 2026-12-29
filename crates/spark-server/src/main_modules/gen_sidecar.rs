// SPDX-License-Identifier: AGPL-3.0-only

//! A sidecar model with its own scheduler, next to the main model
//! (docs/design/sidecar-models.md).
//!
//! The sidecar is a full model served by a second `scheduler::run` loop on
//! its own thread: its own request channel, tokenizer runtime, context
//! window and KV pool. It is built the way a swap target is built
//! (`prepare_swap_target`, `serve_phases::build_model`) — only its sizes
//! come from its MODEL.toml `[serving.sidecar]`, and its weights live in
//! ordinary device memory instead of the weights arena.
//!
//! What keeps it apart from the main model:
//!
//! * **Stream.** It computes on the process's sidecar stream; the main
//!   model captures its decode graphs on the shared one.
//! * **Allocations.** Everything its thread allocates, while loading and
//!   while serving, belongs to it (`SidecarAllocs`): a switch of the main
//!   model frees none of it, and unloading the sidecar frees all of it.
//! * **Numbers.** Its KV pool is not the one the process reports
//!   (`kv_stats::Unreported`); it binds no NVMe tier and spills into its own
//!   directory (`SchedulerRole::Sidecar`).
//!
//! One sidecar at a time: the caller unloads the one that is in before it
//! loads another.

use std::sync::Arc;

use anyhow::{Context, Result};

use crate::main_modules::ModelRuntime;
use crate::main_modules::hotswap::ModelCategory;

/// Owner of the sidecar's device allocations in the sidecar ledger.
const ALLOC_OWNER: &str = "gen-sidecar";

/// What the sidecar's scheduler needs from the server's boot besides the
/// CLI: the sizes the main model's scheduler was started with.
#[derive(Clone, Copy, Debug)]
pub struct SidecarEnv {
    pub max_prefill_tokens: usize,
    pub max_batch_tokens: usize,
}

/// A loaded sidecar: where its requests go and what they are prepared with.
pub struct GenSidecar {
    pub model_id: String,
    pub category: ModelCategory,
    pub runtime: Arc<ModelRuntime>,
    pub request_tx: tokio::sync::mpsc::Sender<crate::api::InferenceRequest>,
    pub scheduler: crate::scheduler::SchedulerHandle,
    /// Seconds the load took.
    pub load_secs: f64,
    /// Requests that hold the sidecar right now ([`GenSidecar::enter`]).
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
    /// The scheduler thread; taken by [`GenSidecar::unload`].
    thread: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// One request's hold on the sidecar; released when dropped.
pub struct InFlight(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl GenSidecar {
    /// A request starts to use the sidecar.
    pub fn enter(&self) -> InFlight {
        self.in_flight
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        InFlight(Arc::clone(&self.in_flight))
    }

    /// Blocks until no request holds the sidecar. The caller has taken it
    /// out of `AppState` first, so no new request can enter.
    pub fn wait_idle(&self) {
        while self.in_flight.load(std::sync::atomic::Ordering::Acquire) > 0 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Stops the sidecar's scheduler and waits until its memory is free.
    /// The caller has made sure no request for it is in flight.
    pub fn unload(&self) {
        self.scheduler.close();
        if let Some(thread) = self.thread.lock().take()
            && thread.join().is_err()
        {
            tracing::error!("sidecar '{}': scheduler thread panicked", self.model_id);
        }
    }
}

/// KV pool of a sidecar: what its reserve leaves after the weights and a
/// fixed share for buffers, state pools, working memory and the copies a
/// load quantizes (measured next to Qwen4: Chandra 4.5 GiB, the dense 8B
/// models 5.1 GiB).
pub(crate) fn pool_bytes(reserve_gib: u32, checkpoint_bytes: u64) -> Result<usize> {
    const WORKING_BYTES: u64 = 6 << 30;
    const MIN_POOL_BYTES: u64 = 1 << 30;
    let reserve = u64::from(reserve_gib) << 30;
    let pool = reserve
        .saturating_sub(checkpoint_bytes)
        .saturating_sub(WORKING_BYTES);
    anyhow::ensure!(
        pool >= MIN_POOL_BYTES,
        "[serving.sidecar].reserve_gib = {reserve_gib} leaves no KV pool: the checkpoint is \
         {:.1} GiB and {} GiB are kept for buffers and state",
        checkpoint_bytes as f64 / (1u64 << 30) as f64,
        WORKING_BYTES >> 30,
    );
    Ok(pool as usize)
}

/// Loads `model_id` as the sidecar and starts its scheduler. Blocking;
/// returns when the sidecar serves, or with the reason it could not load
/// (nothing of it stays allocated then).
#[cfg(feature = "cuda")]
pub fn load(
    args: &Arc<crate::cli::ServeArgs>,
    env: SidecarEnv,
    model_id: &str,
    category: ModelCategory,
    spec: atlas_kernels::SidecarServing,
) -> Result<Arc<GenSidecar>> {
    let t0 = std::time::Instant::now();
    let model_dir = crate::model_resolver::resolve_model_dir(model_id, args.cache_dir.as_deref())
        .with_context(|| format!("resolving sidecar '{model_id}'"))?;
    let checkpoint_bytes = super::text_sidecar::checkpoint_bytes(&model_dir);
    let pool = pool_bytes(spec.reserve_gib, checkpoint_bytes)?;

    // The sidecar's sizes, in the terms the build reads them from the CLI.
    let mut sidecar_args = (**args).clone();
    sidecar_args.kv_pool_gb = Some(pool as f64 / (1u64 << 30) as f64);
    sidecar_args.max_batch_size = spec.sessions as usize;
    sidecar_args.max_seq_len = None;
    sidecar_args.high_speed_swap = false;
    sidecar_args.ssm_cache_slots = 0;
    let sidecar_args = Arc::new(sidecar_args);

    let (request_tx, request_rx) =
        tokio::sync::mpsc::channel::<crate::api::InferenceRequest>(args.max_num_seqs.max(1));
    let handle = crate::scheduler::SchedulerHandle::new();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<ModelRuntime>>();

    let thread_handle = handle.clone();
    let thread_args = Arc::clone(&sidecar_args);
    let id = model_id.to_string();
    let thread = std::thread::Builder::new()
        .name(format!("atlas-gen-sidecar-{}", id.replace('/', "_")))
        .spawn(move || {
            // For the life of the thread: its allocations are the sidecar's,
            // its pool is not the one the process reports.
            let _owned = spark_runtime::cuda_backend::SidecarAllocs::enter(ALLOC_OWNER);
            let _quiet = spark_runtime::kv_stats::Unreported::enter();
            match build(&thread_args, env, &id, &model_dir, spec) {
                Ok(built) => {
                    let _ = ready_tx.send(Ok(built.runtime));
                    crate::scheduler::run(
                        crate::scheduler::SchedulerRole::Sidecar,
                        built.model,
                        request_rx,
                        thread_handle,
                        None,
                        Arc::new(std::sync::atomic::AtomicBool::new(true)),
                        Box::new(|_| anyhow::bail!("a sidecar's scheduler loads no other model")),
                        built.params,
                        spec.sessions as usize,
                        Box::new(crate::scheduling_policy::FifoPolicy),
                        env.max_prefill_tokens,
                        env.max_batch_tokens,
                        false,
                        false,
                        0,
                        None,
                        thread_args.block_size,
                        thread_args.adaptive_sampling,
                        crate::session_manager::SessionSsmManager::new(600),
                        None,
                        std::time::Duration::from_millis(thread_args.drain_grace_ms.max(1)),
                        thread_args.growth_reserve_pct,
                        None,
                    );
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
            // The model is dropped by now (the scheduler owned it, or the
            // build failed): hand back whatever it did not free itself.
            let (freed, failed) = spark_runtime::cuda_backend::free_sidecar_allocs(ALLOC_OWNER);
            tracing::info!(
                target: "hotswap",
                event = "sidecar_released",
                model = %id,
                freed,
                failed,
                "sidecar '{id}': device allocations released"
            );
        })
        .context("spawn sidecar scheduler thread")?;

    let runtime = match ready_rx.recv() {
        Ok(Ok(runtime)) => runtime,
        Ok(Err(e)) => {
            let _ = thread.join();
            return Err(e.context(format!("loading sidecar '{model_id}'")));
        }
        Err(_) => {
            let _ = thread.join();
            anyhow::bail!("sidecar '{model_id}': the load thread ended without an answer");
        }
    };
    let load_secs = t0.elapsed().as_secs_f64();
    tracing::info!(
        target: "hotswap",
        event = "sidecar_loaded",
        model = %model_id,
        sessions = spec.sessions,
        window = runtime.max_seq_len,
        pool_gib = pool as f64 / (1u64 << 30) as f64,
        load_secs,
        "sidecar '{model_id}' serves next to the main model"
    );
    Ok(Arc::new(GenSidecar {
        model_id: model_id.to_string(),
        category,
        runtime: Arc::new(runtime),
        request_tx,
        scheduler: handle,
        load_secs,
        in_flight: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        thread: parking_lot::Mutex::new(Some(thread)),
    }))
}

#[cfg(not(feature = "cuda"))]
pub fn load(
    _args: &Arc<crate::cli::ServeArgs>,
    _env: SidecarEnv,
    model_id: &str,
    _category: ModelCategory,
    _spec: atlas_kernels::SidecarServing,
) -> Result<Arc<GenSidecar>> {
    anyhow::bail!("sidecar '{model_id}': this build has no CUDA backend")
}

#[cfg(feature = "cuda")]
struct Built {
    model: Box<dyn spark_model::traits::Model>,
    params: crate::scheduler::SchedulerModelParams,
    runtime: ModelRuntime,
}

/// Builds the sidecar on the calling (sidecar) thread.
#[cfg(feature = "cuda")]
fn build(
    args: &crate::cli::ServeArgs,
    env: SidecarEnv,
    model_id: &str,
    model_dir: &std::path::Path,
    spec: atlas_kernels::SidecarServing,
) -> Result<Built> {
    use crate::main_modules::serve_phases;

    let prep = serve_phases::prepare_swap_target(args, model_id)?;
    let mut backend = spark_runtime::cuda_backend::AtlasCudaBackend::new_for_target(
        &prep.target_key,
        &prep.modules,
    )?;
    backend.use_sidecar_stream()?;
    {
        let gpu: &dyn spark_runtime::gpu::GpuBackend = &backend;
        gpu.bind_to_thread()?;
    }

    let mut config = prep.config;
    let mut store =
        serve_phases::load_weight_store(args, &config, model_dir, &backend, 0, 1, 2 << 30)?;
    serve_phases::register_on_disk_tensors(&mut store, &config, model_dir)?;
    serve_phases::auto_detect_weight_prefix(&store, &mut config);
    {
        let mut distinct = vec![prep.kv_dtype];
        for d in &prep.layer_dtypes {
            if !distinct.contains(d) {
                distinct.push(*d);
            }
        }
        for d in distinct {
            spark_model::layers::qwen3_attention::validate_required_kv_kernels(
                &backend,
                d,
                config.head_dim,
            )
            .context("kv-cache kernel preflight failed for the sidecar")?;
        }
    }

    let window = spec
        .window
        .map_or(config.max_position_embeddings, |w| w as usize);
    let inference_reserve =
        serve_phases::preflight_reserve(args, &config, false, usize::MAX, window)
            .context("inference-reserve computation failed for the sidecar")?
            .inference_reserve;
    let spark_model::factory::BuiltModel { model, max_seq_len } = serve_phases::build_model(
        args,
        model_id,
        &config,
        &store,
        Box::new(backend),
        env.max_batch_tokens,
        prep.kv_dtype,
        inference_reserve,
        prep.layer_dtypes.clone(),
        None,
        Arc::new(spark_runtime::prefix_cache::NoPrefixCaching),
        None,
        None,
        prep.default_mtp_quantization,
        spark_model::factory::ContextWindow::Fixed(window),
        false,
    )?;

    // Image input only when the tower was actually built.
    let vision_config = prep
        .model_runtime
        .vision_config
        .clone()
        .filter(|_| model.has_vision_encoder());
    let mut params = prep.scheduler_params;
    // No draft head is built for a sidecar.
    params.speculative = false;
    Ok(Built {
        model,
        params,
        runtime: ModelRuntime {
            max_seq_len,
            vision_config,
            ..prep.model_runtime
        },
    })
}

#[cfg(test)]
mod tests {
    use super::pool_bytes;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_pool_is_what_the_reserve_leaves_after_weights_and_working_memory() {
        // Chandra: 22 GiB reserve, 10 GiB checkpoint, 6 GiB working → 6 GiB.
        assert_eq!(pool_bytes(22, 10 * GIB).unwrap() as u64, 6 * GIB);
    }

    #[test]
    fn a_reserve_that_leaves_no_pool_is_refused() {
        assert!(pool_bytes(16, 10 * GIB).is_err());
        assert!(pool_bytes(8, 10 * GIB).is_err());
        assert!(pool_bytes(17, 10 * GIB).is_ok());
    }
}
