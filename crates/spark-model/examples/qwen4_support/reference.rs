// SPDX-License-Identifier: AGPL-3.0-only
//! CPU reference of the decoder layers of the `qwen4_exp` family
//! (Qwen3.8-Flash-Next, Qwen4), written from the
//! published model definition and independent of the GPU kernels. It reads
//! the weights of the checkpoint directly and computes in f64; values are
//! rounded to BF16 wherever the model's activations are BF16 tensors.

use anyhow::Result;

#[allow(unused_imports)] // each microtest uses a different subset
pub use super::dims::{dims, init};
pub(super) use super::formats::{bf16_tensor, f32_tensor, linear_w, norm_tensor, nvfp4};
use super::{bf16_to_f32, f32_to_bf16, read_at, sigmoid, u16s};

pub const EPS: f64 = 1e-6;
const LM: &str = "model.language_model";

/// Round to the nearest BF16 value.
pub fn r16(v: f64) -> f64 {
    bf16_to_f32(f32_to_bf16(v as f32)) as f64
}
pub(super) fn r16v(v: Vec<f64>) -> Vec<f64> {
    v.into_iter().map(r16).collect()
}
pub(super) fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}
/// y = W x for a row-major `[n, k]` matrix.
pub(super) fn matvec(w: &[f32], n: usize, k: usize, x: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|r| {
            w[r * k..(r + 1) * k]
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * b)
                .sum()
        })
        .collect()
}
/// RMS norm over the whole slice with weight (1 + w).
pub(super) fn rms1p(x: &[f64], w: &[f32]) -> Vec<f64> {
    let rs = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + EPS).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| v * rs * (1.0 + *w as f64))
        .collect()
}

pub struct Mixer {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Option<Vec<f32>>,
}
impl Mixer {
    pub fn load(dir: &str, prefix: &str, inject: bool) -> Result<Self> {
        Ok(Self {
            norm: norm_tensor(dir, &format!("{prefix}.hc_norm.weight"))?,
            down: bf16_tensor(dir, &format!("{prefix}.input_mix_weight_down.weight"))?,
            up: bf16_tensor(dir, &format!("{prefix}.input_mix_weight_up.weight"))?,
            inject: if inject {
                Some(bf16_tensor(
                    dir,
                    &format!("{prefix}.block_inject_weight.weight"),
                )?)
            } else {
                None
            },
        })
    }
    /// (sublayer input rounded to BF16, injection weights).
    pub fn mix(&self, streams: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut n = Vec::with_capacity(dims().hc * dims().h);
        for i in 0..dims().hc {
            n.extend(rms1p(
                &streams[i * dims().h..(i + 1) * dims().h],
                &self.norm[i * dims().h..(i + 1) * dims().h],
            ));
        }
        let act: Vec<f64> = matvec(&self.down, dims().rank, dims().hc * dims().h, &n)
            .into_iter()
            .map(|v| silu(v / dims().hc as f64))
            .collect();
        let gate = matvec(&self.up, dims().hc * dims().h, dims().rank, &act);
        let mixed = (0..dims().h)
            .map(|d| {
                r16((0..dims().hc)
                    .map(|i| sigmoid(gate[i * dims().h + d]) * n[i * dims().h + d])
                    .sum::<f64>()
                    / dims().hc as f64)
            })
            .collect();
        let inj = self.inject.as_ref().map_or(Vec::new(), |w| {
            matvec(w, dims().hc, dims().hc * dims().h, &n)
                .into_iter()
                .map(|v| 2.0 * sigmoid(v / dims().hc as f64))
                .collect()
        });
        (mixed, inj)
    }
}

fn post(streams: &mut [f64], y: &[f64], inj: &[f64]) {
    for i in 0..dims().hc {
        for d in 0..dims().h {
            streams[i * dims().h + d] += y[d] * inj[i];
        }
    }
}

pub struct Gdn {
    qkv: Vec<f32>,
    z: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    out: Vec<f32>,
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    /// Last three conv inputs per channel, oldest first.
    hist: Vec<[f64; 3]>,
    /// Recurrent state `[dims().nv][dims().kd (key)][dims().kd (value)]`.
    state: Vec<f64>,
}
impl Gdn {
    fn load(dir: &str, p: &str) -> Result<Self> {
        Ok(Self {
            qkv: linear_w(dir, &format!("{p}.in_proj_qkv"))?,
            z: linear_w(dir, &format!("{p}.in_proj_z"))?,
            a: linear_w(dir, &format!("{p}.in_proj_a"))?,
            b: linear_w(dir, &format!("{p}.in_proj_b"))?,
            out: linear_w(dir, &format!("{p}.out_proj"))?,
            conv: bf16_tensor(dir, &format!("{p}.conv1d.weight"))?,
            a_log: bf16_tensor(dir, &format!("{p}.A_log"))?,
            dt_bias: bf16_tensor(dir, &format!("{p}.dt_bias"))?,
            norm: bf16_tensor(dir, &format!("{p}.norm.weight"))?,
            hist: vec![[0.0; 3]; dims().conv()],
            state: vec![0.0; dims().nv * dims().kd * dims().kd],
        })
    }
    fn forward(&mut self, x: &[f64]) -> Vec<f64> {
        let qkv = r16v(matvec(&self.qkv, dims().conv(), dims().h, x));
        let z = r16v(matvec(&self.z, dims().val(), dims().h, x));
        let a = r16v(matvec(&self.a, dims().nv, dims().h, x));
        let b = r16v(matvec(&self.b, dims().nv, dims().h, x));
        // causal depthwise conv (kernel 4) + SiLU
        let mut c = vec![0.0f64; dims().conv()];
        for ch in 0..dims().conv() {
            let w = &self.conv[ch * 4..ch * 4 + 4];
            let h = &mut self.hist[ch];
            c[ch] = silu(
                w[0] as f64 * h[0]
                    + w[1] as f64 * h[1]
                    + w[2] as f64 * h[2]
                    + w[3] as f64 * qkv[ch],
            );
            *h = [h[1], h[2], qkv[ch]];
        }
        let l2 = |v: &mut [f64]| {
            let rs = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            v.iter_mut().for_each(|x| *x *= rs);
        };
        for hd in 0..2 * dims().nk {
            l2(&mut c[hd * dims().kd..(hd + 1) * dims().kd]);
        }
        let (q, rest) = c.split_at(dims().key());
        let (k, v) = rest.split_at(dims().key());
        let mut core = vec![0.0f64; dims().val()];
        for vh in 0..dims().nv {
            let kh = vh / (dims().nv / dims().nk);
            let (qh, kh_v) = (
                &q[kh * dims().kd..(kh + 1) * dims().kd],
                &k[kh * dims().kd..(kh + 1) * dims().kd],
            );
            let beta = sigmoid(b[vh]);
            let sp = (a[vh] + self.dt_bias[vh] as f64).exp().ln_1p();
            let decay = (-(self.a_log[vh] as f64).exp() * sp).exp();
            let s = &mut self.state[vh * dims().kd * dims().kd..(vh + 1) * dims().kd * dims().kd];
            s.iter_mut().for_each(|x| *x *= decay);
            for d in 0..dims().kd {
                let mem: f64 = (0..dims().kd).map(|i| s[i * dims().kd + d] * kh_v[i]).sum();
                let delta = (v[vh * dims().kd + d] - mem) * beta;
                for i in 0..dims().kd {
                    s[i * dims().kd + d] += kh_v[i] * delta;
                }
            }
            for d in 0..dims().kd {
                core[vh * dims().kd + d] = (0..dims().kd)
                    .map(|i| s[i * dims().kd + d] * qh[i])
                    .sum::<f64>()
                    / (dims().kd as f64).sqrt();
            }
        }
        // gated RMS norm per value head: w * rmsnorm(core) * sigmoid(z)
        let mut normed = vec![0.0f64; dims().val()];
        for vh in 0..dims().nv {
            let o = &core[vh * dims().kd..(vh + 1) * dims().kd];
            let rs = 1.0 / (o.iter().map(|x| x * x).sum::<f64>() / dims().kd as f64 + EPS).sqrt();
            for d in 0..dims().kd {
                normed[vh * dims().kd + d] =
                    r16(o[d] * rs * self.norm[d] as f64 * sigmoid(z[vh * dims().kd + d]));
            }
        }
        r16v(matvec(&self.out, dims().h, dims().val(), &normed))
    }
}

pub struct Attn {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// The layer's KV cache stores NVFP4: keys and values are attended as
    /// the cache returns them.
    kv_nvfp4: bool,
    /// Cached keys / values per token: `[dims().nkv * dims().hd]` each.
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
}
fn rope(x: &mut [f64], pos: usize) {
    for i in 0..dims().rot / 2 {
        let ang = pos as f64 * dims().theta.powf(-2.0 * i as f64 / dims().rot as f64);
        let (a, b) = (x[i], x[i + dims().rot / 2]);
        x[i] = r16(a * ang.cos() - b * ang.sin());
        x[i + dims().rot / 2] = r16(b * ang.cos() + a * ang.sin());
    }
}
impl Attn {
    fn load(dir: &str, p: &str, kv_nvfp4: bool) -> Result<Self> {
        Ok(Self {
            kv_nvfp4,
            q: linear_w(dir, &format!("{p}.q_proj"))?,
            k: linear_w(dir, &format!("{p}.k_proj"))?,
            v: linear_w(dir, &format!("{p}.v_proj"))?,
            o: linear_w(dir, &format!("{p}.o_proj"))?,
            q_norm: bf16_tensor(dir, &format!("{p}.q_norm.weight"))?,
            k_norm: bf16_tensor(dir, &format!("{p}.k_norm.weight"))?,
            keys: Vec::new(),
            values: Vec::new(),
        })
    }
    fn forward(&mut self, x: &[f64], pos: usize) -> Vec<f64> {
        let qg = r16v(matvec(&self.q, 2 * dims().nq * dims().hd, dims().h, x));
        let mut k = r16v(matvec(&self.k, dims().nkv * dims().hd, dims().h, x));
        let v = r16v(matvec(&self.v, dims().nkv * dims().hd, dims().h, x));
        for h in 0..dims().nkv {
            let n = r16v(rms1p(&k[h * dims().hd..(h + 1) * dims().hd], &self.k_norm));
            k[h * dims().hd..(h + 1) * dims().hd].copy_from_slice(&n);
            rope(&mut k[h * dims().hd..(h + 1) * dims().hd], pos);
        }
        if self.kv_nvfp4 {
            self.keys.push(super::formats::nvfp4_round_trip(&k));
            self.values.push(super::formats::nvfp4_round_trip(&v));
        } else {
            self.keys.push(k);
            self.values.push(v);
        }
        let mut gated = vec![0.0f64; dims().nq * dims().hd];
        for h in 0..dims().nq {
            // per head [query | gate]
            let mut q = r16v(rms1p(
                &qg[h * 2 * dims().hd..h * 2 * dims().hd + dims().hd],
                &self.q_norm,
            ));
            rope(&mut q, pos);
            let gate = &qg[h * 2 * dims().hd + dims().hd..(h + 1) * 2 * dims().hd];
            let kvh = h / (dims().nq / dims().nkv);
            let scores: Vec<f64> = self
                .keys
                .iter()
                .map(|k| {
                    q.iter()
                        .zip(&k[kvh * dims().hd..(kvh + 1) * dims().hd])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        / (dims().hd as f64).sqrt()
                })
                .collect();
            let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f64 = p.iter().sum();
            for d in 0..dims().hd {
                let o: f64 = p
                    .iter()
                    .zip(&self.values)
                    .map(|(p, v)| p / sum * v[kvh * dims().hd + d])
                    .sum();
                gated[h * dims().hd + d] = r16(r16(o) * sigmoid(gate[d]));
            }
        }
        r16v(matvec(&self.o, dims().h, dims().nq * dims().hd, &gated))
    }
}

pub struct Moe {
    dir: String,
    prefix: String,
    router: Vec<f32>,
    shared_gate: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_up: Vec<f32>,
    sh_down: Vec<f32>,
    /// Experts routed to by the last call, best first, and their weights.
    pub last_experts: Vec<usize>,
    pub last_weights: Vec<f64>,
    /// Router logit of each routed expert minus the best logit left out,
    /// in BF16 steps at that logit.
    pub last_margins: Vec<f64>,
}
impl Moe {
    fn load(dir: &str, p: &str) -> Result<Self> {
        Ok(Self {
            dir: dir.to_string(),
            prefix: p.to_string(),
            router: bf16_tensor(dir, &format!("{p}.gate.weight"))?,
            shared_gate: bf16_tensor(dir, &format!("{p}.shared_expert_gate.weight"))?,
            sh_gate: linear_w(dir, &format!("{p}.shared_expert.gate_proj"))?,
            sh_up: linear_w(dir, &format!("{p}.shared_expert.up_proj"))?,
            sh_down: linear_w(dir, &format!("{p}.shared_expert.down_proj"))?,
            last_experts: Vec::new(),
            last_weights: Vec::new(),
            last_margins: Vec::new(),
        })
    }
    fn forward(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        // The router logits stay unrounded (FP32 in the engines): rounding
        // them to BF16 would decide between experts a BF16 step apart.
        let logits = matvec(&self.router, dims().e, dims().h, x);
        let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
        let probs: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
        let total: f64 = probs.iter().sum();
        let mut order: Vec<usize> = (0..dims().e).collect();
        order.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap().then(a.cmp(b)));
        let top = &order[..dims().top_k];
        let top_sum: f64 = top.iter().map(|e| probs[*e] / total).sum();
        let mut y = vec![0.0f64; dims().h];
        for &e in top {
            let p = format!("{}.experts.{e}", self.prefix);
            let gate = r16v(matvec(
                &nvfp4(&self.dir, &format!("{p}.gate_proj"), dims().inter, dims().h)?,
                dims().inter,
                dims().h,
                x,
            ));
            let up = r16v(matvec(
                &nvfp4(&self.dir, &format!("{p}.up_proj"), dims().inter, dims().h)?,
                dims().inter,
                dims().h,
                x,
            ));
            let act: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let down = r16v(matvec(
                &nvfp4(&self.dir, &format!("{p}.down_proj"), dims().h, dims().inter)?,
                dims().h,
                dims().inter,
                &act,
            ));
            let w = probs[e] / total / top_sum;
            y.iter_mut().zip(&down).for_each(|(y, d)| *y += w * d);
        }
        self.last_experts = top.to_vec();
        self.last_weights = top.iter().map(|e| probs[*e] / total / top_sum).collect();
        let left_out = logits[order[dims().top_k]];
        let step = 2f64.powi(left_out.abs().max(f64::MIN_POSITIVE).log2().floor() as i32 - 7);
        self.last_margins = top.iter().map(|e| (logits[*e] - left_out) / step).collect();
        let g = r16v(matvec(&self.sh_gate, dims().inter, dims().h, x));
        let u = r16v(matvec(&self.sh_up, dims().inter, dims().h, x));
        let act: Vec<f64> = g.iter().zip(&u).map(|(g, u)| r16(silu(*g) * u)).collect();
        let shared = r16v(matvec(&self.sh_down, dims().h, dims().inter, &act));
        let sg = sigmoid(
            self.shared_gate
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * b)
                .sum(),
        );
        Ok((0..dims().h).map(|d| r16(y[d] + sg * shared[d])).collect())
    }
}

pub enum Sub {
    Gdn(Box<Gdn>),
    Attn(Box<Attn>),
}

/// One decoder layer of the reference model with its per-sequence state.
pub struct Layer {
    ple: Option<super::reference_ple::Ple>,
    attn_mixer: Mixer,
    sub: Sub,
    mlp_mixer: Mixer,
    pub moe: Moe,
}
impl Layer {
    /// `is_attention` and `has_ple` come from the checkpoint's config;
    /// `kv_nvfp4` says whether an attention layer's KV cache is NVFP4.
    pub fn load(
        dir: &str,
        i: usize,
        is_attention: bool,
        has_ple: bool,
        kv_nvfp4: bool,
    ) -> Result<Self> {
        let lp = format!("{LM}.layers.{i}");
        Ok(Self {
            ple: if has_ple {
                Some(super::reference_ple::Ple::load(dir, &format!("{lp}.ple"))?)
            } else {
                None
            },
            attn_mixer: Mixer::load(dir, &format!("{lp}.attn_hyper_connection"), true)?,
            sub: if is_attention {
                Sub::Attn(Box::new(Attn::load(
                    dir,
                    &format!("{lp}.self_attn"),
                    kv_nvfp4,
                )?))
            } else {
                Sub::Gdn(Box::new(Gdn::load(dir, &format!("{lp}.linear_attn"))?))
            },
            mlp_mixer: Mixer::load(dir, &format!("{lp}.mlp_hyper_connection"), true)?,
            moe: Moe::load(dir, &format!("{lp}.mlp"))?,
        })
    }
    /// Advances `streams` (`[dims().hc * dims().h]`) by this layer for the token at `pos`.
    /// `ctx` = (token, previous token, token before that), EOS before the start.
    pub fn forward(&mut self, streams: &mut [f64], pos: usize, ctx: (i64, i64, i64)) -> Result<()> {
        if let Some(ple) = &mut self.ple {
            ple.forward(streams, ctx.0, ctx.1, ctx.2)?;
        }
        let (x, inj) = self.attn_mixer.mix(streams);
        let y = match &mut self.sub {
            Sub::Gdn(g) => g.forward(&x),
            Sub::Attn(a) => a.forward(&x, pos),
        };
        post(streams, &y, &inj);
        let (x, inj) = self.mlp_mixer.mix(streams);
        let y = self.moe.forward(&x)?;
        post(streams, &y, &inj);
        Ok(())
    }
}

/// BF16 embedding row of `token`, as f64.
pub fn embedding(dir: &str, token: u32) -> Result<Vec<f64>> {
    let loc = super::locate(dir, &format!("{LM}.embed_tokens.weight"), "BF16")?;
    let b = read_at(&loc, token as u64 * (dims().h as u64 * 2), dims().h * 2)?;
    Ok(u16s(&b)
        .into_iter()
        .map(|x| bf16_to_f32(x) as f64)
        .collect())
}
