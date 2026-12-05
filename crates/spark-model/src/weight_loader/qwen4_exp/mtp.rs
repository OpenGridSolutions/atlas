// SPDX-License-Identifier: AGPL-3.0-only

//! The MTP (draft) head of a `qwen4_exp` checkpoint.
//!
//! All `mtp.*` tensors stay in the checkpoint files ([`super::inventory`]);
//! they are read only when a server builds the head (MODEL.toml `speculative`), so the
//! weights arena and its snapshot do not change. The head's routed experts
//! come in one of two forms: BF16 stacked (`[E, 2 * inter, H]` gate/up,
//! `[E, H, inter]` down; Qwen4), quantised to NVFP4 here, the format the
//! family's expert kernels read (that affects only how good the drafts are:
//! every draft is verified against the target model); or NVFP4 per expert
//! with plain block scales (Qwen3.8-Flash-Next), used as they are.

use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{Context, Result, bail};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{DiskTensor, WeightDtype, WeightStore, WeightTensor};

use super::layers::{attention, u64_table, upload};
use super::tensors::{f32_vector, linear, mixer, tensor};
use crate::layer::TransformerLayer;
use crate::layers::qwen4_exp::weights::{ExpertProj, ExpertScales, MoeWeights, Sublayer};
use crate::layers::qwen4_exp::{MtpInputWeights, Qwen4ExpLayer, Qwen4MtpHead};

/// A tensor every checkpoint with a draft head carries.
pub const PROBE: &str = "mtp.fc_hidden.weight";
const GATE_UP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
const DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";
const LAYER: &str = "mtp.layers.0";
/// The first NVFP4 expert of a head whose experts are stored per expert.
const PER_EXPERT_PROBE: &str = "mtp.layers.0.mlp.experts.0.gate_proj.weight";

/// Whether the checkpoint has a draft head.
pub fn has_draft_head(store: &WeightStore) -> bool {
    store.on_disk_names().any(|n| n == PROBE)
}

/// Builds the head. `layers` are the target's layers (their shared working
/// memory is reused); `kv_layer` is the head's attention layer in the KV
/// cache.
pub fn build_draft_head(
    store: &WeightStore,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
    layers: &[Box<dyn TransformerLayer>],
    kv_layer: usize,
) -> Result<Qwen4MtpHead> {
    let Some(q) = config.qwen4_exp.as_ref() else {
        bail!("qwen4_exp draft head needs the family parameters of the config");
    };
    let shared = layers
        .iter()
        .find_map(|l| l.as_any()?.downcast_ref::<Qwen4ExpLayer>())
        .map(|l| l.shared.clone())
        .context("draft head: the target has no qwen4_exp layers")?;
    let head = upload_dense_tensors(store, gpu)?;
    let moe = if head.contains(PER_EXPERT_PROBE) {
        super::layers::moe(&head, gpu, &shared, config, &format!("{LAYER}.mlp"))?
    } else {
        moe(&head, store, gpu, config)?
    };
    let (h, hc, rank) = (config.hidden_size, config.hc_mult, q.hc_lowrank);
    let layer = Qwen4ExpLayer {
        shared,
        layer_idx: config.num_hidden_layers,
        is_first: false,
        ple: None,
        attn_mixer: mixer(
            &head,
            gpu,
            &format!("{LAYER}.attn_hyper_connection"),
            h,
            hc,
            rank,
            true,
        )?,
        sublayer: Sublayer::Attn(attention(
            &head,
            config,
            &format!("{LAYER}.self_attn"),
            kv_layer,
            q,
        )?),
        mlp_mixer: mixer(
            &head,
            gpu,
            &format!("{LAYER}.mlp_hyper_connection"),
            h,
            hc,
            rank,
            true,
        )?,
        moe,
        final_mixer: Some(mixer(
            &head,
            gpu,
            "mtp.hyper_connection_mixer",
            h,
            hc,
            rank,
            false,
        )?),
    };
    let input = MtpInputWeights {
        norm_embedding: f32_vector(&head, gpu, "mtp.pre_fc_norm_embedding.weight", h)?,
        norm_hidden: f32_vector(&head, gpu, "mtp.pre_fc_norm_hidden.weight", hc * h)?,
        fc_embedding: linear(&head, "mtp.fc_embedding", h, h)?,
        fc_hidden: linear(&head, "mtp.fc_hidden", h, h)?,
    };
    Qwen4MtpHead::new(gpu, layer, input)
}

/// Reads `len` bytes of an on-disk tensor starting `at` bytes into its data.
fn read_disk(file: &File, t: &DiskTensor, at: usize, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    file.read_exact_at(&mut buf, t.data_offset + at as u64)
        .with_context(|| format!("read {} bytes from {}", len, t.path.display()))?;
    Ok(buf)
}

/// Every `mtp.*` tensor except the stacked BF16 experts, uploaded into a
/// store of their own so the family's tensor helpers read them by name.
/// One allocation holds them all (a per-expert head has thousands of small
/// tensors), each at a 256-byte boundary.
fn upload_dense_tensors(store: &WeightStore, gpu: &dyn GpuBackend) -> Result<WeightStore> {
    let mut names: Vec<String> = store
        .on_disk_names()
        .filter(|n| n.starts_with("mtp.") && *n != GATE_UP && *n != DOWN)
        .map(str::to_string)
        .collect();
    names.sort();
    let mut at = Vec::with_capacity(names.len());
    let mut total = 0usize;
    for name in &names {
        let t = store.on_disk(name)?;
        let len = t.shape.iter().product::<usize>() * t.dtype.byte_size();
        at.push((total, len));
        total += len.div_ceil(256) * 256;
    }
    let mut head = WeightStore::empty();
    if total == 0 {
        return Ok(head);
    }
    let base = gpu
        .alloc(total)
        .with_context(|| format!("draft head tensors ({total} bytes)"))?;
    let mut files: std::collections::HashMap<std::path::PathBuf, File> = Default::default();
    for (name, (offset, len)) in names.into_iter().zip(at) {
        let t = store.on_disk(&name)?;
        let file = match files.entry(t.path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(File::open(&t.path).with_context(|| format!("open {}", t.path.display()))?)
            }
        };
        let ptr = base.offset(offset);
        gpu.copy_h2d(&read_disk(file, t, 0, len)?, ptr)?;
        let tensor = WeightTensor {
            ptr,
            shape: t.shape.clone(),
            dtype: t.dtype,
        };
        head.insert(name, tensor)?;
    }
    Ok(head)
}

fn moe(
    head: &WeightStore,
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
) -> Result<MoeWeights> {
    let (h, e) = (config.hidden_size, config.num_experts);
    let sh = config.shared_expert_intermediate_size;
    let mlp = format!("{LAYER}.mlp");
    let [gate, up, down] = quantized_experts(store, gpu, config)?;
    Ok(MoeWeights {
        router: tensor(
            head,
            &format!("{mlp}.gate.weight"),
            WeightDtype::BF16,
            &[e, h],
        )?,
        shared_gate: tensor(
            head,
            &format!("{mlp}.shared_expert_gate.weight"),
            WeightDtype::BF16,
            &[1, h],
        )?,
        sh_gate: linear(head, &format!("{mlp}.shared_expert.gate_proj"), sh, h)?,
        sh_up: linear(head, &format!("{mlp}.shared_expert.up_proj"), sh, h)?,
        sh_down: linear(head, &format!("{mlp}.shared_expert.down_proj"), h, sh)?,
        gate,
        up,
        down,
    })
}

fn expect_shape(t: &DiskTensor, name: &str, shape: &[usize]) -> Result<()> {
    if t.dtype != WeightDtype::BF16 || t.shape != shape {
        bail!(
            "{name}: expected BF16 {shape:?}, checkpoint has {:?} {:?}",
            t.dtype,
            t.shape
        );
    }
    Ok(())
}

/// NVFP4 copy of one projection for all experts: packed `[E, rows, cols/2]`,
/// block scales `[E, rows, cols/16]`, one second-level scale per expert.
struct Quantized {
    packed: DevicePtr,
    scales: DevicePtr,
    scale2: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Quantized {
    fn new(gpu: &dyn GpuBackend, experts: usize, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self {
            packed: gpu.alloc(experts * rows * cols / 2)?,
            scales: gpu.alloc(experts * rows * cols / 16)?,
            scale2: Vec::with_capacity(experts),
            rows,
            cols,
        })
    }

    fn proj(&self, gpu: &dyn GpuBackend) -> Result<ExpertProj> {
        let e = self.scale2.len();
        let (pb, sb) = (self.rows * self.cols / 2, self.rows * self.cols / 16);
        let packed: Vec<u64> = (0..e).map(|i| self.packed.offset(i * pb).0).collect();
        let scales: Vec<u64> = (0..e).map(|i| self.scales.offset(i * sb).0).collect();
        let scale2: Vec<u8> = self.scale2.iter().flat_map(|s| s.to_le_bytes()).collect();
        Ok(ExpertProj {
            packed_ptrs: u64_table(gpu, &packed)?,
            scale2: upload(gpu, &scale2)?,
            scales: ExpertScales::Plain(u64_table(gpu, &scales)?),
        })
    }
}

/// Quantises the BF16 matrix at `src` (`[rows, cols]`) as expert `e` of `q`:
/// second-level scale = absmax / (6 * 448), as the checkpoints' NVFP4.
fn quantize_into(
    gpu: &dyn GpuBackend,
    kernels: (KernelHandle, KernelHandle),
    absmax: DevicePtr,
    src: DevicePtr,
    q: &mut Quantized,
    stream: u64,
) -> Result<()> {
    let (absmax_k, quant_k) = kernels;
    let (rows, cols) = (q.rows, q.cols);
    let total = rows * cols;
    gpu.memset(absmax, 0, 4)?;
    KernelLaunch::new(gpu, absmax_k)
        .grid([(total / 256).clamp(1, 1024) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src)
        .arg_ptr(absmax)
        .arg_u32(total as u32)
        .launch(stream)?;
    gpu.synchronize(stream)?;
    let mut max = [0u8; 4];
    gpu.copy_d2h(absmax, &mut max)?;
    let max = f32::from_le_bytes(max);
    let scale2 = if max > 0.0 { max / (6.0 * 448.0) } else { 1.0 };
    let e = q.scale2.len();
    KernelLaunch::new(gpu, quant_k)
        .grid([rows as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src)
        .arg_ptr(q.packed.offset(e * total / 2))
        .arg_ptr(q.scales.offset(e * total / 16))
        .arg_f32(scale2)
        .arg_u32(rows as u32)
        .arg_u32(cols as u32)
        .launch(stream)?;
    q.scale2.push(scale2);
    Ok(())
}

/// The routed experts' gate, up and down projections in NVFP4.
fn quantized_experts(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
) -> Result<[ExpertProj; 3]> {
    let (h, e, inter) = (
        config.hidden_size,
        config.num_experts,
        config.moe_intermediate_size,
    );
    let (gu, dn) = (store.on_disk(GATE_UP)?, store.on_disk(DOWN)?);
    expect_shape(gu, GATE_UP, &[e, 2 * inter, h])?;
    expect_shape(dn, DOWN, &[e, h, inter])?;
    let kernels = (
        gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
        gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")?,
    );
    let (gu_file, dn_file) = (File::open(&gu.path)?, File::open(&dn.path)?);
    let stream = gpu.default_stream();
    let expert_bytes = 2 * inter * h * 2; // gate + up, BF16; down is half of it
    let staging = gpu.alloc(expert_bytes)?;
    let absmax = gpu.alloc(4)?;
    let mut q = [
        Quantized::new(gpu, e, inter, h)?,
        Quantized::new(gpu, e, inter, h)?,
        Quantized::new(gpu, e, h, inter)?,
    ];
    let result = (|| -> Result<()> {
        for x in 0..e {
            // gate rows [0, inter), up rows [inter, 2 * inter).
            gpu.copy_h2d(
                &read_disk(&gu_file, gu, x * expert_bytes, expert_bytes)?,
                staging,
            )?;
            quantize_into(gpu, kernels, absmax, staging, &mut q[0], stream)?;
            let up = staging.offset(inter * h * 2);
            quantize_into(gpu, kernels, absmax, up, &mut q[1], stream)?;
            gpu.synchronize(stream)?;
            let down = read_disk(&dn_file, dn, x * h * inter * 2, h * inter * 2)?;
            gpu.copy_h2d(&down, staging)?;
            quantize_into(gpu, kernels, absmax, staging, &mut q[2], stream)?;
            gpu.synchronize(stream)?;
        }
        Ok(())
    })();
    gpu.free(staging)?;
    gpu.free(absmax)?;
    result.context("quantising the draft head's experts")?;
    Ok([q[0].proj(gpu)?, q[1].proj(gpu)?, q[2].proj(gpu)?])
}
