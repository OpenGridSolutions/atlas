// SPDX-License-Identifier: AGPL-3.0-only
//! The per-row state slots of a speculative verify step on real weights.
//!
//! A verify step runs the last token and up to three drafts as one few-row
//! chunk; the GDN layers (and the n-gram layer's history) store the
//! recurrent state after every row in per-row slots, and a rejected draft
//! makes the slot of the last accepted token the live state instead of
//! running the accepted tokens again. This checks that slot `t` of a
//! four-row chunk equals, bit for bit, the live state after a chunk of only
//! the first `t + 1` of those tokens, for every GDN layer of the first four
//! layers (GDN, GDN with the n-gram layer, GDN, attention).
//!
//! Usage:
//!   cargo run --release -p spark-model --features cuda,gpu-examples \
//!       --example qwen4_verify_rows_microtest -- <snapshot_dir>
use anyhow::{Context, Result};
use spark_model::layer::{LayerState, SsmLayerState};
use spark_model::layers::qwen4_exp::Qwen4ExpShared;
use spark_model::weight_loader::qwen4_exp::inventory;
use spark_model::weight_loader::qwen4_exp::layers::{has_compressed_expert_scales, load_layers};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
use spark_runtime::weights::WeightLoader;

#[allow(dead_code)] // the shared harness also serves the layers microtest
#[path = "qwen4_support/layer_seq.rs"]
mod layer_seq;
#[path = "qwen4_support/mod.rs"]
mod support;
use layer_seq::{Seq, new_states};

const EOS: u32 = 248044;
const TOKENS: [u32; 12] = [
    9707, 1917, 11, 419, 374, EOS, 264, 1273, 13, 2585, 1558, 419,
];
const BLOCK: usize = 16;
const LAYERS: usize = 4;
/// Prompt before the verify chunk, and the chunk.
const CONTEXT: usize = 6;
const ROWS: usize = spark_model::serial_draft::SERIAL_VERIFY_ROWS;

fn skip(name: &str) -> bool {
    let keep = (0..LAYERS).any(|i| name.starts_with(&format!("{}.layers.{i}.", inventory::LM)));
    !keep || inventory::skip_tensor(name)
}

fn ssm(state: &dyn LayerState) -> Option<&SsmLayerState> {
    state.as_any().downcast_ref::<SsmLayerState>()
}

fn main() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .context("usage: qwen4_verify_rows_microtest <snapshot_dir>")?;
    let dir = dir.as_str();
    let config =
        atlas_core::config::parse_config(&std::fs::read_to_string(format!("{dir}/config.json"))?)?;
    let q_cfg = config
        .qwen4_exp
        .clone()
        .context("not a qwen4_exp checkpoint")?;
    support::reference::init(&config)?;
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
    let shared = Qwen4ExpShared::new(gpu, &config, has_compressed_expert_scales(&store, 0))?;
    let layers = load_layers(&store, &config, gpu, &shared, 0..LAYERS)?;
    let buffers = BufferArena::new(&config, TOKENS.len(), 64, BLOCK, gpu)?;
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
        16,
        gpu,
    )?;
    kv.alloc_aux(
        q_cfg.index_block_bytes(
            BLOCK,
            spark_model::weight_loader::qwen4_exp::index_keys_fp8(kv_dtype),
        ),
        gpu,
    )?;
    let meta = gpu.alloc(8192)?;
    let new_seq = |block: u32| -> Result<Seq<'_>> {
        Ok(Seq {
            gpu,
            config: &config,
            buffers: &buffers,
            shared: &shared,
            layers: &layers,
            dir,
            meta,
            states: new_states(gpu, &config, LAYERS)?,
            block_table: vec![block],
        })
    };
    let (hb, cb, gb) = (
        config.ssm_h_state_bytes(),
        config.ssm_conv_state_bytes(),
        config.gdn_conv_state_bytes(),
    );
    println!("=== qwen4 verify rows microtest: {CONTEXT} context tokens, {ROWS}-row chunk ===");

    // Verify chunk with per-row slots.
    let mut a = new_seq(1)?;
    a.prefill(&mut kv, 0, CONTEXT, |_, _, _| {})?;
    let mut slots: Vec<Vec<(DevicePtr, DevicePtr)>> = Vec::new();
    for state in a.states.iter_mut() {
        let mut layer = Vec::new();
        if let Some(s) = state.as_any_mut().downcast_mut::<SsmLayerState>() {
            for _ in 0..ROWS {
                let (h, c) = (gpu.alloc(hb)?, gpu.alloc(cb)?);
                s.h_state_intermediates.push(h);
                s.conv_state_intermediates.push(c);
                layer.push((h, c));
            }
        }
        slots.push(layer);
    }
    a.prefill(&mut kv, CONTEXT, ROWS, |_, _, _| {})?;
    gpu.synchronize(gpu.default_stream())?;

    let mut ok = true;
    for t in 0..ROWS {
        // The same context, then only the first t + 1 rows.
        let mut b = new_seq(2 + t as u32)?;
        b.prefill(&mut kv, 0, CONTEXT, |_, _, _| {})?;
        b.prefill(&mut kv, CONTEXT, t + 1, |_, _, _| {})?;
        gpu.synchronize(gpu.default_stream())?;
        for (i, state) in b.states.iter().enumerate() {
            let Some(live) = ssm(state.as_ref()) else {
                continue;
            };
            let (h_slot, c_slot) = slots[i][t];
            // The n-gram layer's history lives behind the GDN convolution;
            // other layers leave that part of the slot unused.
            let conv_bytes = if q_cfg.ple_layers.contains(&i) {
                cb
            } else {
                gb
            };
            for (what, got, want, len) in [
                ("state", h_slot, live.h_state, hb),
                ("convolution", c_slot, live.conv_state, conv_bytes),
            ] {
                let (got, want) = (
                    support::download(gpu, got, len)?,
                    support::download(gpu, want, len)?,
                );
                let differing = got
                    .chunks(4)
                    .zip(want.chunks(4))
                    .filter(|(g, w)| g != w)
                    .count();
                let same = differing == 0;
                ok &= same;
                println!(
                    "  row {t} layer {i} {what:<11}: {}",
                    if same {
                        "equal".to_string()
                    } else {
                        format!("{differing} of {} words differ FAIL", len / 4)
                    }
                );
            }
        }
    }
    support::finish(ok)
}
