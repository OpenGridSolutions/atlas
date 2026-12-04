// SPDX-License-Identifier: AGPL-3.0-only
//! Sizes of the model the CPU reference computes, read from its config.

use anyhow::{Context, Result, bail};

/// Sizes of the model under test, from its `config.json`.
#[derive(Debug, Clone)]
pub struct Dims {
    pub h: usize,
    pub hc: usize,
    pub rank: usize,
    pub nk: usize,
    pub nv: usize,
    pub kd: usize,
    pub nq: usize,
    pub nkv: usize,
    pub hd: usize,
    pub rot: usize,
    pub theta: f64,
    pub e: usize,
    pub top_k: usize,
    pub inter: usize,
    pub ngram_heads: usize,
    pub ngram_head_dim: usize,
    pub eos: i64,
}
impl Dims {
    pub fn key(&self) -> usize {
        self.nk * self.kd
    }
    pub fn val(&self) -> usize {
        self.nv * self.kd
    }
    pub fn conv(&self) -> usize {
        2 * self.key() + self.val()
    }
}
static DIMS: std::sync::OnceLock<Dims> = std::sync::OnceLock::new();

/// Fixes the sizes for this process; call once before loading a layer.
pub fn init(config: &atlas_core::config::ModelConfig) -> Result<()> {
    let q = config
        .qwen4_exp
        .as_ref()
        .context("not a config of the qwen4_exp family")?;
    if config.shared_expert_intermediate_size != config.moe_intermediate_size
        || config.linear_key_head_dim != config.linear_value_head_dim
    {
        bail!("the reference assumes equal expert widths and equal GDN head dims");
    }
    let dims = Dims {
        h: config.hidden_size,
        hc: config.hc_mult,
        rank: q.hc_lowrank,
        nk: config.linear_num_key_heads,
        nv: config.linear_num_value_heads,
        kd: config.linear_key_head_dim,
        nq: config.num_attention_heads,
        nkv: config.num_key_value_heads,
        hd: config.head_dim,
        rot: config.rotary_dim(),
        theta: config.rope_theta,
        e: config.num_experts,
        top_k: config.num_experts_per_tok,
        inter: config.moe_intermediate_size,
        ngram_heads: q.ngram_heads(),
        ngram_head_dim: q.ngram_head_dim(),
        eos: config.eos_token_id as i64,
    };
    DIMS.set(dims).ok().context("reference sizes set twice")
}
/// The sizes set by [`init`].
pub fn dims() -> &'static Dims {
    DIMS.get().expect("reference::init was not called")
}
