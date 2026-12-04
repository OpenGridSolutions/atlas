// SPDX-License-Identifier: AGPL-3.0-only

//! Strict tensor access for the `qwen4_exp` loader: every tensor is checked
//! against the dtype and shape the model code assumes; a deviation aborts
//! the load instead of mis-reading memory later.

use anyhow::{Result, bail};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use crate::layers::qwen4_exp::weights::{Linear, Mixer};

/// Device pointer of `name`, which must have exactly `dtype` and `shape`.
pub(super) fn tensor(
    store: &WeightStore,
    name: &str,
    dtype: WeightDtype,
    shape: &[usize],
) -> Result<DevicePtr> {
    let t = store.get(name)?;
    if t.dtype != dtype || t.shape != shape {
        bail!(
            "{name}: expected {dtype:?} {shape:?}, checkpoint has {:?} {:?}",
            t.dtype,
            t.shape
        );
    }
    Ok(t.ptr)
}

/// Device pointer of a `[rows, cols]` table with at least `min_rows` rows.
/// The token embedding and the LM head have one row per id of the model's
/// vocabulary, which may be larger than the tokenizer's (`config.vocab_size`
/// follows the tokenizer).
pub(super) fn table(
    store: &WeightStore,
    name: &str,
    dtype: WeightDtype,
    min_rows: usize,
    cols: usize,
) -> Result<DevicePtr> {
    let t = store.get(name)?;
    if t.dtype != dtype || t.shape.len() != 2 || t.shape[0] < min_rows || t.shape[1] != cols {
        bail!(
            "{name}: expected {dtype:?} [>= {min_rows}, {cols}], checkpoint has {:?} {:?}",
            t.dtype,
            t.shape
        );
    }
    Ok(t.ptr)
}

/// Linear `[n, k]` in the format the checkpoint stores it in: BF16, or
/// MXFP8 (E4M3 weight plus one scale byte per 32 columns).
pub(super) fn linear(store: &WeightStore, prefix: &str, n: usize, k: usize) -> Result<Linear> {
    let name = format!("{prefix}.weight");
    match store.get(&name)?.dtype {
        WeightDtype::BF16 => Ok(Linear {
            weight: tensor(store, &name, WeightDtype::BF16, &[n, k])?,
            scale: None,
            n: n as u32,
            k: k as u32,
        }),
        WeightDtype::FP8E4M3 => mxfp8(store, prefix, n, k),
        other => bail!("{name}: expected BF16 or MXFP8 (E4M3), checkpoint has {other:?}"),
    }
}

/// MXFP8 linear `[n, k]`: E4M3 weight plus one scale byte per 32 columns.
fn mxfp8(store: &WeightStore, prefix: &str, n: usize, k: usize) -> Result<Linear> {
    if !k.is_multiple_of(32) {
        bail!("{prefix}: MXFP8 needs a multiple of 32 columns, got {k}");
    }
    Ok(Linear {
        weight: tensor(
            store,
            &format!("{prefix}.weight"),
            WeightDtype::FP8E4M3,
            &[n, k],
        )?,
        scale: Some(tensor(
            store,
            &format!("{prefix}.weight_scale"),
            WeightDtype::UInt8,
            &[n, k / 32],
        )?),
        n: n as u32,
        k: k as u32,
    })
}

/// BF16 values as FP32 bytes (exact: BF16 is the upper half of an FP32).
pub(super) fn bf16_to_f32_bytes(bf16: &[u8]) -> Vec<u8> {
    bf16.chunks_exact(2)
        .flat_map(|c| [0, 0, c[0], c[1]])
        .collect()
}

/// Device pointer of an FP32 vector of `len` norm weights. A checkpoint
/// that stores them as BF16 gets a converted copy: the kernels that read
/// them take FP32.
pub(super) fn f32_vector(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    name: &str,
    len: usize,
) -> Result<DevicePtr> {
    match store.get(name)?.dtype {
        WeightDtype::FP32 => tensor(store, name, WeightDtype::FP32, &[len]),
        WeightDtype::BF16 => {
            let bytes =
                bf16_to_f32_bytes(&host_bytes(store, gpu, name, WeightDtype::BF16, &[len])?);
            let ptr = gpu.alloc(bytes.len())?;
            gpu.copy_h2d(&bytes, ptr)?;
            Ok(ptr)
        }
        other => bail!("{name}: expected FP32 or BF16, checkpoint has {other:?}"),
    }
}

/// Stream mixer under `prefix`; `inject` is absent in the final mixer.
#[allow(clippy::too_many_arguments)]
pub(super) fn mixer(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    prefix: &str,
    hidden: usize,
    hc: usize,
    rank: usize,
    inject: bool,
) -> Result<Mixer> {
    let wide = hc * hidden;
    Ok(Mixer {
        norm_w: f32_vector(store, gpu, &format!("{prefix}.hc_norm.weight"), wide)?,
        down: tensor(
            store,
            &format!("{prefix}.input_mix_weight_down.weight"),
            WeightDtype::BF16,
            &[rank, wide],
        )?,
        up: tensor(
            store,
            &format!("{prefix}.input_mix_weight_up.weight"),
            WeightDtype::BF16,
            &[wide, rank],
        )?,
        inject: if inject {
            Some(tensor(
                store,
                &format!("{prefix}.block_inject_weight.weight"),
                WeightDtype::BF16,
                &[hc, wide],
            )?)
        } else {
            None
        },
    })
}

/// Host copy of a small device tensor.
pub(super) fn host_bytes(
    store: &WeightStore,
    gpu: &dyn GpuBackend,
    name: &str,
    dtype: WeightDtype,
    shape: &[usize],
) -> Result<Vec<u8>> {
    let ptr = tensor(store, name, dtype, shape)?;
    let mut out = vec![0u8; shape.iter().product::<usize>() * dtype.byte_size()];
    gpu.copy_d2h(ptr, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::bf16_to_f32_bytes;

    #[test]
    fn bf16_widens_to_the_same_value() {
        // 1.0, -2.5, 0.0 and the smallest BF16 step above 1.0.
        let values = [1.0f32, -2.5, 0.0, 1.0078125];
        let bf16: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let wide: Vec<f32> = bf16_to_f32_bytes(&bf16)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(wide, values);
    }
}
