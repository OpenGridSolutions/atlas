// SPDX-License-Identifier: AGPL-3.0-only
//! The joint decode step of several sequences on real weights.
//!
//! `Qwen4ExpLayer::decode_multi_seq` runs the next token of several
//! sequences as the rows of one few-row pass. This checks, for the first
//! four layers (GDN, GDN with the n-gram layer, GDN, attention), that every
//! row's residual streams after every layer and every sequence's recurrent
//! state afterwards equal, bit for bit, what the sequence's own decode
//! steps give. The sequences read the same token list at different
//! positions (different contexts), so their rows differ in token, position,
//! state and KV block.
//!
//! Usage:
//!   cargo run --release -p spark-model --features cuda,gpu-examples \
//!       --example qwen4_multi_seq_microtest -- <snapshot_dir>
use anyhow::{Context, Result};
use spark_model::layer::{AttnMetadataDev, DecodePrep, ForwardContext, LayerState, SsmLayerState};
use spark_model::layers::qwen4_exp::Qwen4ExpShared;
use spark_model::weight_loader::qwen4_exp::inventory;
use spark_model::weight_loader::qwen4_exp::layers::{has_compressed_expert_scales, load_layers};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
use spark_runtime::weights::WeightLoader;

#[allow(dead_code)] // the shared harness also serves the layers microtest
#[path = "qwen4_support/layer_seq.rs"]
mod layer_seq;
#[path = "qwen4_support/mod.rs"]
mod support;
use layer_seq::{Quiet, Seq, new_states};
use support::reference::{self, dims};
use support::{f32_to_bf16, f32s, le16};

const EOS: u32 = 248044;
const TOKENS: [u32; 12] = [
    9707, 1917, 11, 419, 374, EOS, 264, 1273, 13, 2585, 1558, 419,
];
const BLOCK: usize = 16;
const LAYERS: usize = 4;
/// Context length of each sequence before the joint steps.
const CONTEXTS: [usize; 3] = [6, 3, 1];
const STEPS: usize = 4;

fn skip(name: &str) -> bool {
    let keep = (0..LAYERS).any(|i| name.starts_with(&format!("{}.layers.{i}.", inventory::LM)));
    !keep || inventory::skip_tensor(name)
}

fn main() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .context("usage: qwen4_multi_seq_microtest <snapshot_dir>")?;
    let dir = dir.as_str();
    let config =
        atlas_core::config::parse_config(&std::fs::read_to_string(format!("{dir}/config.json"))?)?;
    let q_cfg = config
        .qwen4_exp
        .clone()
        .context("not a qwen4_exp checkpoint")?;
    reference::init(&config)?;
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
    let n = CONTEXTS.len();
    let row = dims().hc * dims().h;
    let stream = gpu.default_stream();
    println!("=== qwen4 multi-seq microtest: {n} sequences, {STEPS} joint steps ===");

    // Reference: every sequence alone. want[s][step][layer] = streams.
    let mut want: Vec<Vec<Vec<Vec<f32>>>> = Vec::new();
    let mut alone = Vec::new();
    for (s, &context) in CONTEXTS.iter().enumerate() {
        let mut seq = new_seq(1 + s as u32)?;
        seq.prefill(&mut kv, 0, context, |_, _, _| {})?;
        let mut steps = Vec::new();
        for step in 0..STEPS {
            let mut per_layer = Vec::new();
            seq.decode(&mut kv, context + step, |_, streams| {
                per_layer.push(streams)
            })?;
            steps.push(per_layer);
        }
        want.push(steps);
        alone.push(seq);
    }

    // Joint: fresh sequences in other blocks, the same contexts.
    let mut joint = Vec::new();
    for (s, &context) in CONTEXTS.iter().enumerate() {
        let mut seq = new_seq(8 + s as u32)?;
        seq.prefill(&mut kv, 0, context, |_, _, _| {})?;
        joint.push(seq);
    }
    let mut ok = true;
    for step in 0..STEPS {
        let mut q = Quiet::new();
        // Stage: embeddings, positions, slots, block tables, n-gram rows.
        let (mut emb, mut pos_b, mut slot_b, mut bt) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (s, seq) in joint.iter().enumerate() {
            let pos = CONTEXTS[s] + step;
            let e = reference::embedding(dir, TOKENS[pos])?;
            emb.extend(e.iter().map(|v| f32_to_bf16(*v as f32)));
            pos_b.extend((pos as u32).to_le_bytes());
            let slot = seq.block_table[pos / BLOCK] as i64 * BLOCK as i64 + (pos % BLOCK) as i64;
            slot_b.extend(slot.to_le_bytes());
            bt.extend(
                seq.block_table
                    .iter()
                    .flat_map(|b| (*b as i32).to_le_bytes()),
            );
            let prep = DecodePrep {
                history: &TOKENS[..pos],
                tokens: &TOKENS[pos..=pos],
                prefill: true,
                row: s,
                gpu,
                stream,
            };
            for l in layers.iter() {
                l.prepare_decode(&prep)?;
            }
        }
        gpu.copy_h2d(&le16(&emb), buffers.hidden_states())?;
        gpu.copy_h2d(&pos_b, meta)?;
        gpu.copy_h2d(&slot_b, meta.offset(1024))?;
        gpu.copy_h2d(&bt, meta.offset(4096))?;
        gpu.synchronize(stream)?;
        let ctx = ForwardContext {
            buffers: &buffers,
            gpu,
            config: &config,
            attn_metadata: Some(AttnMetadataDev {
                positions: meta,
                positions_h: meta,
                positions_w: meta,
                slot: meta.offset(1024),
                seq_len: meta.offset(2048),
                block_table: meta.offset(4096),
                max_blocks_per_seq: 1,
                num_seqs: n as u32,
            }),
            profile: false,
            comm: None,
            graph_capture: false,
            gdn_exact_replay: false,
            token_ids: None,
        };
        let seq_lens: Vec<usize> = (0..n).map(|s| CONTEXTS[s] + step).collect();
        for (i, l) in layers.iter().enumerate() {
            let mut states: Vec<&mut (dyn LayerState + 'static)> =
                joint.iter_mut().map(|s| s.states[i].as_mut()).collect();
            l.decode_multi_seq(
                buffers.hidden_states(),
                buffers.residual(),
                n,
                &mut states,
                &mut kv,
                &seq_lens,
                &[],
                &ctx,
                stream,
            )?;
            gpu.synchronize(stream)?;
            let got = f32s(&support::download(
                gpu,
                shared.prefill_streams(),
                n * row * 4,
            )?);
            for s in 0..n {
                let name = format!("step {step} layer {i} sequence {s}");
                q.add(&name, &got[s * row..(s + 1) * row], &want[s][step][i], 1.0);
            }
        }
        ok &= q.done(&format!(
            "step {step}: streams of every row after every layer"
        ));
    }

    // States after the last step.
    let (hb, cb, gb) = (
        config.ssm_h_state_bytes(),
        config.ssm_conv_state_bytes(),
        config.gdn_conv_state_bytes(),
    );
    for s in 0..n {
        for i in 0..LAYERS {
            let ssm = |st: &dyn LayerState| {
                st.as_any()
                    .downcast_ref::<SsmLayerState>()
                    .map(|x| (x.h_state, x.conv_state))
            };
            let (Some(a), Some(j)) = (
                ssm(alone[s].states[i].as_ref()),
                ssm(joint[s].states[i].as_ref()),
            ) else {
                continue;
            };
            let conv = if q_cfg.ple_layers.contains(&i) {
                cb
            } else {
                gb
            };
            for (what, x, y, len) in [("state", a.0, j.0, hb), ("convolution", a.1, j.1, conv)] {
                let same = support::download(gpu, x, len)? == support::download(gpu, y, len)?;
                ok &= same;
                if !same {
                    println!("  sequence {s} layer {i} {what}: differs FAIL");
                }
            }
        }
    }
    println!("  recurrent states after {STEPS} steps compared");
    support::finish(ok)
}
