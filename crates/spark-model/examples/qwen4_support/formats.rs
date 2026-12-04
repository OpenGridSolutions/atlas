// SPDX-License-Identifier: AGPL-3.0-only
//! Checkpoint tensors as dense f32 for the CPU reference, in every weight
//! format of the family: BF16, MXFP8, NVFP4 with plain or csf-compressed
//! block scales.

use anyhow::Result;

use super::{bf16_to_f32, e2m1, e4m3, f32s, read_tensor, u16s};

pub(super) fn bf16_tensor(dir: &str, name: &str) -> Result<Vec<f32>> {
    Ok(u16s(&read_tensor(dir, name, "BF16")?.1)
        .into_iter()
        .map(bf16_to_f32)
        .collect())
}
pub(super) fn f32_tensor(dir: &str, name: &str) -> Result<Vec<f32>> {
    Ok(f32s(&read_tensor(dir, name, "F32")?.1))
}
/// Norm weights: FP32 in one checkpoint, BF16 in the other.
pub(super) fn norm_tensor(dir: &str, name: &str) -> Result<Vec<f32>> {
    f32_tensor(dir, name).or_else(|_| bf16_tensor(dir, name))
}
/// A linear's weight as dense f32, from BF16 or MXFP8.
pub(super) fn linear_w(dir: &str, prefix: &str) -> Result<Vec<f32>> {
    bf16_tensor(dir, &format!("{prefix}.weight")).or_else(|_| mxfp8(dir, prefix))
}
/// MXFP8 weight as dense f32: e4m3(byte) * 2^(scale - 127), scale per 32 columns.
fn mxfp8(dir: &str, prefix: &str) -> Result<Vec<f32>> {
    let (shape, w) = read_tensor(dir, &format!("{prefix}.weight"), "F8_E4M3")?;
    let (_, s) = read_tensor(dir, &format!("{prefix}.weight_scale"), "U8")?;
    let k = shape[1];
    Ok(w.iter()
        .enumerate()
        .map(|(i, b)| {
            (e4m3(*b) * 2f64.powi(s[(i / k) * (k / 32) + (i % k) / 32] as i32 - 127)) as f32
        })
        .collect())
}
/// Block scales `[rows, in_dim / 16]` of a routed-expert weight: a plain
/// E4M3 tensor, or csf-compressed (a base byte per 16 rows plus a 4-bit code
/// per scale, then exception records).
fn expert_scales(dir: &str, prefix: &str, rows: usize, cols: usize) -> Result<Vec<u8>> {
    if let Ok((_, plain)) = read_tensor(dir, &format!("{prefix}.weight_scale"), "F8_E4M3") {
        return Ok(plain);
    }
    let (_, fixed) = read_tensor(dir, &format!("{prefix}.weight_scale.nvfp4_csf_fixed"), "U8")?;
    let (_, exc) = read_tensor(
        dir,
        &format!("{prefix}.weight_scale.nvfp4_csf_exceptions"),
        "U32",
    )?;
    let slab = 16 * (1 + cols / 2);
    let mut scales = vec![0u8; rows * cols];
    for r in 0..rows {
        let sl = &fixed[(r / 16) * slab..(r / 16 + 1) * slab];
        for c in 0..cols {
            let code = (sl[16 + (r % 16) * (cols / 2) + c / 2] >> (4 * (c & 1))) & 0xF;
            scales[r * cols + c] = sl[r % 16] + code;
        }
    }
    for rec in exc.chunks_exact(4) {
        let rec = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        scales[(rec & 0xFF_FFFF) as usize] = (rec >> 24) as u8;
    }
    Ok(scales)
}
/// Routed-expert weight as dense f32 `[rows, in_dim]`:
/// e2m1(nibble) * e4m3(block scale) * weight_scale_2.
pub(super) fn nvfp4(dir: &str, prefix: &str, rows: usize, in_dim: usize) -> Result<Vec<f32>> {
    let (_, packed) = read_tensor(dir, &format!("{prefix}.weight"), "U8")?;
    let scale2 = f32s(&read_tensor(dir, &format!("{prefix}.weight_scale_2"), "F32")?.1)[0] as f64;
    let cols = in_dim / 16;
    let scales = expert_scales(dir, prefix, rows, cols)?;
    Ok((0..rows * in_dim)
        .map(|i| {
            let (r, c) = (i / in_dim, i % in_dim);
            let nib = (packed[r * (in_dim / 2) + c / 2] >> (4 * (c & 1))) & 0xF;
            (e2m1(nib) * e4m3(scales[r * cols + c / 16]) * scale2) as f32
        })
        .collect())
}

/// Nearest FP8 E4M3 code of a non-negative value (ties to the even code,
/// saturating at the largest finite value), as the device conversion rounds.
pub fn e4m3_encode(v: f32) -> u8 {
    let mut best = 0u8;
    for code in 1..0x7Fu8 {
        let (d_new, d_best) = ((e4m3(code) - v as f64).abs(), (e4m3(best) - v as f64).abs());
        if d_new < d_best || (d_new == d_best && code % 2 == 0) {
            best = code;
        }
    }
    best
}

/// What an NVFP4 KV cache returns for a row of BF16 values: per group of 16,
/// scale = e4m3(absmax / 6), every value rounded to the FP4 E2M1 grid
/// (0, 0.5, 1, 1.5, 2, 3, 4, 6) times that scale. Computed in f32 like the
/// cache-write kernel; ties go where its comparisons send them.
pub fn nvfp4_round_trip(row: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(row.len());
    for group in row.chunks(16) {
        let absmax = group.iter().fold(0.0f32, |m, v| m.max((*v as f32).abs()));
        let scale = e4m3(e4m3_encode(absmax * (1.0 / 6.0))) as f32;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for v in group {
            let x = *v as f32 * inv;
            let a = x.abs();
            let code = u8::from(a > 0.25)
                + u8::from(a >= 0.75)
                + u8::from(a > 1.25)
                + u8::from(a >= 1.75)
                + u8::from(a > 2.5)
                + u8::from(a >= 3.5)
                + u8::from(a > 5.0);
            let mag = e2m1(code) as f32 * scale;
            out.push(if x.is_sign_negative() { -mag } else { mag } as f64);
        }
    }
    out
}
