// SPDX-License-Identifier: AGPL-3.0-only

//! Whether this attention layer can take a stacked prefill step (several
//! prompts in one forward), asked BEFORE the streams are set up.
//!
//! The stacked path gives up inside the layer for the cases below. By then
//! every stream has its blocks allocated and its cache lookup done, so a
//! layer that says no at that point leaves streams no single-stream path can
//! take over. This is the same list, as a question without side effects.

use spark_runtime::kv_cache::{KvCacheDtype, PagedKvCache};

use super::Qwen3AttentionLayer;

/// What the layer is and has, as far as the stacked path cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StackedTraits {
    pub mla: bool,
    pub hyper_connections: bool,
    pub high_speed_swap: bool,
    pub head_dim_over_256: bool,
    /// The stacked attention kernel for this layer's KV precision and
    /// chunk size: `None` if there is none, else whether it is loaded.
    pub kernel_loaded: Option<bool>,
}

/// Why a layer with these traits cannot run a stacked step; `None` if it can.
pub(super) fn refusal(
    t: StackedTraits,
    first_chunk: bool,
    first_chunk_allowed: bool,
) -> Option<&'static str> {
    if t.mla {
        return Some("MLA layer");
    }
    if t.head_dim_over_256 {
        return Some("head_dim > 256");
    }
    if t.high_speed_swap {
        return Some("high-speed swap engaged");
    }
    if first_chunk && t.hyper_connections {
        return Some("hyper-connection layer at the first chunk");
    }
    if first_chunk && !first_chunk_allowed {
        return Some("first chunk not released for stacking");
    }
    match t.kernel_loaded {
        None => Some("no stacked attention kernel for this KV precision and chunk size"),
        Some(false) => Some("stacked attention kernel not loaded"),
        Some(true) => None,
    }
}

impl Qwen3AttentionLayer {
    pub(super) fn stacked_refusal(
        &self,
        chunk_len: usize,
        first_chunk: bool,
        kv_cache: &PagedKvCache,
    ) -> Option<String> {
        // Same choice as `prefill_attention_paged_attn_batched`.
        let kernel = match (self.kv_dtype, chunk_len >= 256) {
            (KvCacheDtype::Nvfp4, false) => Some(self.prefill_attn_paged_nvfp4_batched_k),
            (KvCacheDtype::Fp8, false) => Some(self.prefill_attn_paged_fp8_batched_k),
            (KvCacheDtype::Fp8, true) => Some(self.prefill_attn_paged_fp8_batched_64_k),
            (KvCacheDtype::Bf16, false) => Some(self.prefill_attn_paged_batched_k),
            (KvCacheDtype::Bf16, true) => Some(self.prefill_attn_paged_batched_64_k),
            _ => None,
        };
        let traits = StackedTraits {
            mla: self.mla.is_some(),
            hyper_connections: self.hc.is_some(),
            high_speed_swap: self.high_speed_swap_engaged(kv_cache),
            head_dim_over_256: self.head_dim_override.is_some_and(|hd| hd > 256),
            kernel_loaded: kernel.map(|k| k.0 != 0),
        };
        refusal(
            traits,
            first_chunk,
            crate::prefill_stack_stats::first_chunk_stacked(),
        )
        .map(|why| format!("attention layer {}: {why}", self.attn_layer_idx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: StackedTraits = StackedTraits {
        mla: false,
        hyper_connections: false,
        high_speed_swap: false,
        head_dim_over_256: false,
        kernel_loaded: Some(true),
    };

    #[test]
    fn a_plain_layer_takes_later_chunks() {
        assert_eq!(refusal(PLAIN, false, false), None);
    }

    /// The fault of 2026-12-25: the eligibility check let the first chunk
    /// through, the layer refused it after the streams were set up.
    #[test]
    fn the_first_chunk_needs_its_release() {
        assert!(refusal(PLAIN, true, false).is_some());
        assert_eq!(refusal(PLAIN, true, true), None);
    }

    #[test]
    fn a_layer_without_its_kernel_refuses() {
        let none = StackedTraits {
            kernel_loaded: None,
            ..PLAIN
        };
        let unloaded = StackedTraits {
            kernel_loaded: Some(false),
            ..PLAIN
        };
        assert!(refusal(none, false, true).is_some());
        assert!(refusal(unloaded, false, true).is_some());
    }

    #[test]
    fn special_layers_refuse() {
        for t in [
            StackedTraits { mla: true, ..PLAIN },
            StackedTraits {
                head_dim_over_256: true,
                ..PLAIN
            },
            StackedTraits {
                high_speed_swap: true,
                ..PLAIN
            },
        ] {
            assert!(refusal(t, false, true).is_some(), "{t:?}");
        }
        let hc = StackedTraits {
            hyper_connections: true,
            ..PLAIN
        };
        assert!(refusal(hc, true, true).is_some());
        assert_eq!(refusal(hc, false, true), None);
    }
}
