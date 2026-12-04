// SPDX-License-Identifier: AGPL-3.0-only
//! CPU reference of the n-gram layer (PLE), split from `reference.rs`.

use anyhow::Result;

use super::reference::{
    bf16_tensor, dims, f32_tensor, matvec, norm_tensor, r16, r16v, rms1p, silu,
};
use super::{e2m1, e4m3, read_at, read_tensor, sigmoid};

const TAPS: usize = 4;
const DIL: usize = 3;

pub struct Ple {
    dir: String,
    prefix: String,
    key_proj: Vec<f32>,
    value_proj: Vec<f32>,
    conv: Vec<f32>,
    w_key: Vec<f32>,
    w_query: Vec<f32>,
    w_conv: Vec<f32>,
    scale: f64,
    mult: Vec<i64>,
    sizes: Vec<i64>,
    offs: Vec<i64>,
    /// Normalised conv inputs of all earlier tokens, `[dims().hc * dims().h]` each.
    hist: Vec<Vec<f64>>,
}
impl Ple {
    pub fn load(dir: &str, p: &str) -> Result<Self> {
        let i64s = |n: &str| -> Result<Vec<i64>> {
            let b = read_tensor(dir, &format!("{p}.ple_embedding.{n}"), "I64")?.1;
            Ok(b.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
                .collect())
        };
        Ok(Self {
            dir: dir.to_string(),
            prefix: p.to_string(),
            key_proj: bf16_tensor(dir, &format!("{p}.key_proj.weight"))?,
            value_proj: bf16_tensor(dir, &format!("{p}.value_proj.weight"))?,
            conv: bf16_tensor(dir, &format!("{p}.conv1d.weight"))?,
            w_key: norm_tensor(dir, &format!("{p}.norm_key.weight"))?,
            w_query: norm_tensor(dir, &format!("{p}.norm_query.weight"))?,
            w_conv: norm_tensor(dir, &format!("{p}.norm_conv.weight"))?,
            // NVFP4 table: global scale `weight_scale_2`; FP8 table: `weight_scale`.
            scale: f32_tensor(
                dir,
                &format!("{p}.ple_embedding.ngram_embedding.weight_scale_2"),
            )
            .or_else(|_| {
                f32_tensor(
                    dir,
                    &format!("{p}.ple_embedding.ngram_embedding.weight_scale"),
                )
            })?[0] as f64,
            mult: i64s("layer_multipliers")?,
            sizes: i64s("ngram_heads_vocab_sizes")?,
            offs: i64s("ngram_heads_offsets")?,
            hist: Vec::new(),
        })
    }
    /// The token's n-gram embedding, read from the table on disk.
    fn embedding(&self, tok: i64, prev: i64, prev2: i64) -> Result<Vec<f64>> {
        let prev2 = if prev == dims().eos {
            dims().eos
        } else {
            prev2
        };
        let bi = tok.wrapping_mul(self.mult[0]) ^ prev.wrapping_mul(self.mult[1]);
        let tri = bi ^ prev2.wrapping_mul(self.mult[2]);
        let table = format!("{}.ple_embedding.ngram_embedding", self.prefix);
        let fp8 = super::locate(&self.dir, &format!("{table}.shard_0.weight"), "F8_E4M3");
        let shard_rows = match &fp8 {
            Ok(loc) => loc.shape[0],
            Err(_) => super::locate(&self.dir, &format!("{table}.shard_0.weight"), "U8")?.shape[0],
        } as i64;
        let (heads, head_dim) = (dims().ngram_heads, dims().ngram_head_dim);
        let mut emb = Vec::with_capacity(heads * head_dim);
        for h in 0..heads {
            let id =
                (if h < heads / 2 { bi } else { tri }).rem_euclid(self.sizes[h]) + self.offs[h];
            let (shard, row) = (id / shard_rows, (id % shard_rows) as u64);
            let name = format!("{table}.shard_{shard}.weight");
            if fp8.is_ok() {
                // FP8 row: one E4M3 byte per value.
                let w = super::locate(&self.dir, &name, "F8_E4M3")?;
                let row = read_at(&w, row * head_dim as u64, head_dim)?;
                emb.extend(row.iter().map(|b| r16(e4m3(*b) * self.scale)));
                continue;
            }
            let w = super::locate(&self.dir, &name, "U8")?;
            let s = super::locate(&self.dir, &format!("{name}_scale"), "F8_E4M3")?;
            let rows = read_at(&w, row * (head_dim as u64 / 2), head_dim / 2)?;
            let scales = read_at(&s, row * (head_dim as u64 / 16), head_dim / 16)?;
            for j in 0..head_dim {
                let nib = (rows[j / 2] >> (4 * (j & 1))) & 0xF;
                emb.push(r16(e2m1(nib) * e4m3(scales[j / 16]) * self.scale));
            }
        }
        Ok(emb)
    }
    pub fn forward(&mut self, streams: &mut [f64], tok: i64, prev: i64, prev2: i64) -> Result<()> {
        let emb = self.embedding(tok, prev, prev2)?;
        let key = r16v(matvec(
            &self.key_proj,
            dims().hc * dims().h,
            dims().ngram_heads * dims().ngram_head_dim,
            &emb,
        ));
        let value = r16v(matvec(
            &self.value_proj,
            dims().h,
            dims().ngram_heads * dims().ngram_head_dim,
            &emb,
        ));
        let (mut gated, mut conv_in) = (
            vec![0.0f64; dims().hc * dims().h],
            vec![0.0f64; dims().hc * dims().h],
        );
        for s in 0..dims().hc {
            let r = s * dims().h..(s + 1) * dims().h;
            let kn = rms1p(&key[r.clone()], &self.w_key[r.clone()]);
            let qn = rms1p(&streams[r.clone()], &self.w_query[r.clone()]);
            let d = kn.iter().zip(&qn).map(|(a, b)| a * b).sum::<f64>() / (dims().h as f64).sqrt();
            let g = sigmoid(d.abs().max(1e-6).sqrt() * if d == 0.0 { 0.0 } else { d.signum() });
            let gv: Vec<f64> = value.iter().map(|v| g * v).collect();
            conv_in[r.clone()].copy_from_slice(&rms1p(&gv, &self.w_conv[r.clone()]));
            gated[r].copy_from_slice(&gv);
        }
        self.hist.push(conv_in);
        let t = self.hist.len() - 1;
        for c in 0..dims().hc * dims().h {
            // taps at t - 9, t - 6, t - 3, t; missing history is zero
            let y: f64 = (0..TAPS)
                .filter_map(|k| {
                    t.checked_sub(DIL * (TAPS - 1 - k))
                        .map(|j| self.conv[c * TAPS + k] as f64 * self.hist[j][c])
                })
                .sum();
            streams[c] += gated[c] + silu(y);
        }
        Ok(())
    }
}
