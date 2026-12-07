// SPDX-License-Identifier: AGPL-3.0-only
//! Where the time of a `qwen4_exp` prefill chunk goes.
//!
//! Loads the first decoder layers of a checkpoint with the production
//! loader (default 4: GDN, GDN with the n-gram layer, GDN, attention — one
//! period of the 40-layer model) and runs chunks of 1, 4, 31, 128 and 512
//! tokens through `Qwen4ExpLayer::prefill`, a 512-token chunk behind 2560
//! tokens (sparse block selection), a 4-token chunk behind a 512-token
//! context (the shape of a speculative verify step) and decode steps for
//! comparison. Per chunk it prints the time per layer, the host
//! preparation (n-gram table rows) and the per-stage breakdown of the
//! family's stage timing. Embeddings are random: only the time matters.
//!
//! Usage (the stage timing must be switched on):
//!   ATLAS_QWEN4_STAGE_TIMING=1 cargo run --release -p spark-model \
//!       --features cuda,gpu-examples --example qwen4_prefill_timing -- <snapshot_dir> [layers]
use std::time::Instant;

use anyhow::{Context, Result, bail};
use atlas_core::config::{LayerType, ModelConfig};
use spark_model::layer::{
    AttnMetadataDev, DecodePrep, EmptyLayerState, ForwardContext, LayerState, SsmLayerState,
    TransformerLayer,
};
use spark_model::layers::qwen4_exp::{Qwen4ExpShared, take_stage_times};
use spark_model::weight_loader::qwen4_exp::inventory;
use spark_model::weight_loader::qwen4_exp::layers::{has_compressed_expert_scales, load_layers};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
use spark_runtime::weights::WeightLoader;

#[path = "qwen4_support/mod.rs"]
mod support;

const BLOCK: usize = 16;
const MAX_ROWS: usize = 512;
const KV_BLOCKS: usize = 256;
const REPS: usize = 3;

/// Layers whose weights are loaded (set from the command line).
static LAYERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4);

fn skip(name: &str) -> bool {
    let n = LAYERS.load(std::sync::atomic::Ordering::Relaxed);
    let layers = format!("{}.layers.", inventory::LM);
    // Layer tensors of the first `n` layers; outside the layers only the
    // final mixer (the last layer applies it), not embedding or LM head.
    let keep = match name.strip_prefix(&layers) {
        Some(rest) => rest
            .split('.')
            .next()
            .and_then(|i| i.parse::<usize>().ok())
            .is_some_and(|i| i < n),
        None => name.starts_with(&format!("{}.hyper_connection_mixer.", inventory::LM)),
    };
    !keep || inventory::skip_tensor(name)
}

fn token(pos: usize) -> u32 {
    1000 + (pos as u32 * 7919) % 200_000
}

fn new_states(
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
    n: usize,
) -> Result<Vec<Box<dyn LayerState>>> {
    let mut states: Vec<Box<dyn LayerState>> = Vec::new();
    for i in 0..n {
        if config.layer_type(i) != LayerType::LinearAttention {
            states.push(Box::new(EmptyLayerState));
            continue;
        }
        let (hb, cb) = (config.ssm_h_state_bytes(), config.ssm_conv_state_bytes());
        let (h_state, conv_state) = (gpu.alloc(hb)?, gpu.alloc(cb)?);
        gpu.memset(h_state, 0, hb)?;
        gpu.memset(conv_state, 0, cb)?;
        states.push(Box::new(SsmLayerState {
            h_state,
            conv_state,
            h_state_checkpoint: None,
            conv_state_checkpoint: None,
            h_state_intermediates: Vec::new(),
            conv_state_intermediates: Vec::new(),
        }));
    }
    Ok(states)
}

struct Bench<'a> {
    gpu: &'a dyn GpuBackend,
    config: &'a ModelConfig,
    buffers: &'a BufferArena,
    layers: &'a [Box<dyn TransformerLayer>],
    /// Positions u32 @0, KV slots i64 @4096, length i32 @8192, table @12288.
    meta: DevicePtr,
    seed: u64,
}

impl Bench<'_> {
    /// Random BF16 embeddings for `n` rows and the metadata of positions
    /// `start..start + n` (block table = identity).
    fn stage(&mut self, start: usize, n: usize) -> Result<ForwardContext<'_>> {
        let h = self.config.hidden_size;
        let mut emb = Vec::with_capacity(n * h * 2);
        for _ in 0..n * h {
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = ((self.seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.04;
            emb.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let gpu = self.gpu;
        gpu.copy_h2d(&emb, self.buffers.hidden_states())?;
        let pos: Vec<u8> = (start..start + n)
            .flat_map(|p| (p as u32).to_le_bytes())
            .collect();
        let slots: Vec<u8> = (start..start + n)
            .flat_map(|p| (p as i64).to_le_bytes())
            .collect();
        let table: Vec<u8> = (0..KV_BLOCKS as i32)
            .flat_map(|b| b.to_le_bytes())
            .collect();
        gpu.copy_h2d(&pos, self.meta)?;
        gpu.copy_h2d(&slots, self.meta.offset(4096))?;
        gpu.copy_h2d(&((start + n) as i32).to_le_bytes(), self.meta.offset(8192))?;
        gpu.copy_h2d(&table, self.meta.offset(12288))?;
        Ok(ForwardContext {
            buffers: self.buffers,
            gpu,
            config: self.config,
            attn_metadata: Some(AttnMetadataDev {
                positions: self.meta,
                positions_h: self.meta,
                positions_w: self.meta,
                slot: self.meta.offset(4096),
                seq_len: self.meta.offset(8192),
                block_table: self.meta.offset(12288),
                max_blocks_per_seq: KV_BLOCKS as u32,
                num_seqs: 1,
            }),
            profile: false,
            comm: None,
            graph_capture: false,
            gdn_exact_replay: false,
            token_ids: None,
        })
    }

    /// Host preparation of the layers for tokens `start..start + n`; ms.
    fn prepare(&self, start: usize, n: usize, prefill: bool) -> Result<f64> {
        let history: Vec<u32> = (0..start).map(token).collect();
        let tokens: Vec<u32> = (start..start + n).map(token).collect();
        let stream = self.gpu.default_stream();
        let t = Instant::now();
        let prep = DecodePrep {
            history: &history,
            tokens: &tokens,
            prefill,
            row: 0,
            gpu: self.gpu,
            stream,
        };
        for l in self.layers {
            l.prepare_decode(&prep)?;
        }
        self.gpu.synchronize(stream)?;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    }

    /// One chunk through every layer: (host prep ms, ms per layer).
    fn prefill(
        &mut self,
        kv: &mut PagedKvCache,
        states: &mut [Box<dyn LayerState>],
        start: usize,
        n: usize,
    ) -> Result<(f64, Vec<f64>)> {
        let stream = self.gpu.default_stream();
        let (hidden, residual) = (self.buffers.hidden_states(), self.buffers.residual());
        let prep_ms = self.prepare(start, n, true)?;
        let (gpu, layers) = (self.gpu, self.layers);
        let ctx = self.stage(start, n)?;
        let mut bt: Vec<u32> = (0..KV_BLOCKS as u32).collect();
        let (mut disk, mut off) = (Vec::new(), Vec::new());
        let mut per_layer = Vec::new();
        for (i, l) in layers.iter().enumerate() {
            gpu.synchronize(stream)?;
            let t = Instant::now();
            l.prefill(
                hidden,
                residual,
                n,
                states[i].as_mut(),
                kv,
                start,
                &mut bt,
                &mut disk,
                &mut off,
                0,
                &ctx,
                stream,
            )?;
            gpu.synchronize(stream)?;
            per_layer.push(t.elapsed().as_secs_f64() * 1e3);
        }
        Ok((prep_ms, per_layer))
    }

    /// One decode step at `pos`: (host prep ms, ms per layer).
    fn decode(
        &mut self,
        kv: &mut PagedKvCache,
        states: &mut [Box<dyn LayerState>],
        pos: usize,
    ) -> Result<(f64, Vec<f64>)> {
        let stream = self.gpu.default_stream();
        let (hidden, residual) = (self.buffers.hidden_states(), self.buffers.residual());
        let prep_ms = self.prepare(pos, 1, false)?;
        let (gpu, layers) = (self.gpu, self.layers);
        let ctx = self.stage(pos, 1)?;
        let mut bt: Vec<u32> = (0..KV_BLOCKS as u32).collect();
        let (mut disk, mut off) = (Vec::new(), Vec::new());
        let mut per_layer = Vec::new();
        for (i, l) in layers.iter().enumerate() {
            gpu.synchronize(stream)?;
            let t = Instant::now();
            l.decode(
                hidden,
                residual,
                states[i].as_mut(),
                kv,
                pos,
                &mut bt,
                &mut disk,
                &mut off,
                &ctx,
                stream,
            )?;
            gpu.synchronize(stream)?;
            per_layer.push(t.elapsed().as_secs_f64() * 1e3);
        }
        Ok((prep_ms, per_layer))
    }
}

fn report(what: &str, prep: f64, per_layer: &[f64], stages: Option<&[(&'static str, f64, u32)]>) {
    let total: f64 = per_layer.iter().sum();
    let layers: Vec<String> = per_layer.iter().map(|ms| format!("{ms:.2}")).collect();
    println!(
        "{what}: {total:.2} ms in {} layers [{}] + host prep {prep:.2} ms",
        per_layer.len(),
        layers.join(", ")
    );
    if let Some(stages) = stages {
        let mut s = stages.to_vec();
        s.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (name, ms, calls) in s {
            println!("    {name:<18} {ms:8.2} ms  ({calls} calls)");
        }
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = a
        .get(1)
        .context("usage: qwen4_prefill_timing <snapshot_dir> [layers]")?;
    let n_layers: usize = a.get(2).map_or(4, |s| s.parse().unwrap());
    if !spark_model::layers::qwen4_exp::stage_timing_enabled() {
        bail!("set ATLAS_QWEN4_STAGE_TIMING=1");
    }
    let config =
        atlas_core::config::parse_config(&std::fs::read_to_string(format!("{dir}/config.json"))?)?;
    let q_cfg = config
        .qwen4_exp
        .clone()
        .context("not a qwen4_exp checkpoint")?;
    if n_layers == 0 || n_layers > config.num_hidden_layers {
        bail!("layers must be 1..={}", config.num_hidden_layers);
    }
    LAYERS.store(n_layers, std::sync::atomic::Ordering::Relaxed);
    let be = support::backend_for(support::kernel_target(&config.model_type)?)?;
    let gpu: &dyn GpuBackend = &be;

    let mut loader = spark_runtime::fast_weights::FastSafetensorsLoader::new();
    loader.skip_tensor = Some(skip);
    loader.peak_memory_multiplier = Some(1.02);
    let mut store = loader.load(std::path::Path::new(dir), gpu, 1 << 30)?;
    store.register_on_disk(spark_runtime::fast_weights::locate_tensors(
        std::path::Path::new(dir),
        inventory::is_ngram_table_row_tensor,
    )?)?;
    let compressed = has_compressed_expert_scales(&store, 0);
    let shared = Qwen4ExpShared::new(gpu, &config, compressed)?;
    let layers = load_layers(&store, &config, gpu, &shared, 0..n_layers)?;
    println!(
        "=== qwen4 prefill timing: {} layers, {:.2} GiB weights ===",
        n_layers,
        store.total_bytes() as f64 / (1u64 << 30) as f64
    );

    let buffers = BufferArena::new(&config, MAX_ROWS, KV_BLOCKS * BLOCK, BLOCK, gpu)?;
    let kv_dtype = KvCacheDtype::Nvfp4;
    let mut kv = PagedKvCache::new(
        KvCacheConfig {
            block_size: BLOCK,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            num_layers: config.num_attention_layers(),
            dtype: kv_dtype,
            layer_dtypes: Vec::new(),
            layer_dims: Vec::new(),
            cache_blocks_per_seq: None,
        },
        KV_BLOCKS,
        gpu,
    )?;
    kv.alloc_aux(
        q_cfg.index_block_bytes(
            BLOCK,
            spark_model::weight_loader::qwen4_exp::index_keys_fp8(kv_dtype),
        ),
        gpu,
    )?;
    let mut bench = Bench {
        gpu,
        config: &config,
        buffers: &buffers,
        layers: &layers,
        meta: gpu.alloc(16384)?,
        seed: 1,
    };

    // Chunks from position 0; the last repetition is reported.
    for n in [1usize, 4, 31, 128, 512] {
        let mut last = (0.0, Vec::new());
        for _ in 0..REPS {
            let mut states = new_states(gpu, &config, n_layers)?;
            take_stage_times();
            last = bench.prefill(&mut kv, &mut states, 0, n)?;
        }
        let stages = take_stage_times();
        report(
            &format!("prefill {n:>3} tokens"),
            last.0,
            &last.1,
            Some(&stages),
        );
    }

    // Beyond the full-attention range (2051 tokens): a 512-token chunk
    // behind 2560 tokens of context takes the block-selection path.
    let mut long = new_states(gpu, &config, n_layers)?;
    for c in 0..5 {
        bench.prefill(&mut kv, &mut long, c * 512, 512)?;
    }
    take_stage_times();
    let (prep, per) = bench.prefill(&mut kv, &mut long, 2560, 512)?;
    let stages = take_stage_times();
    report("prefill 512 at 2560+", prep, &per, Some(&stages));

    // Verify shape: 4 tokens behind a 512-token context; then decode.
    let mut states = new_states(gpu, &config, n_layers)?;
    bench.prefill(&mut kv, &mut states, 0, 512)?;
    let mut at = 512;
    for _ in 0..REPS {
        take_stage_times();
        let (prep, per) = bench.prefill(&mut kv, &mut states, at, 4)?;
        let stages = take_stage_times();
        if at == 512 + 4 * (REPS - 1) {
            report("verify   4 at 512+", prep, &per, Some(&stages));
        }
        at += 4;
    }
    for i in 0..REPS {
        let (prep, per) = bench.decode(&mut kv, &mut states, at)?;
        if i == REPS - 1 {
            report(&format!("decode   1 at {at}"), prep, &per, None);
        }
        at += 1;
    }
    Ok(())
}
