// SPDX-License-Identifier: AGPL-3.0-only

//! Draft heads of token-serial model families
//! (`ModelWeightLoader::token_serial`, the `qwen4_exp` family).
//!
//! Such a head is one decoder layer of the family plus an input stage. A
//! draft *pair* is (residual streams of the target after position `p`, the
//! token at `p + 1`); its position is `p`. The model drives the head
//! (`model::serial_spec`): it hands every row the target processes to the
//! head, so the head's attention layer — a layer of the shared KV cache —
//! has an entry for every accepted position, and it runs the draft steps.
//! The head only computes; it owns no sequence state. Per sequence the model
//! keeps the streams of the last processed target row ([`SerialDraftState`]).

use std::any::Any;
use std::sync::Arc;

use anyhow::{Result, bail};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use crate::layer::{ForwardContext, TransformerLayer};
use crate::speculative::{DraftProposer, ProposerState};

/// Most tokens of one verify step (the last token and up to three drafts).
/// The family's few-row chunk path covers exactly this many rows and leaves
/// the recurrent state after every row where the sequence's layer states
/// point (`SsmLayerState::{h,conv}_state_intermediates`).
pub const SERIAL_VERIFY_ROWS: usize = 4;

/// What the model needs from a token-serial draft head.
pub trait SerialDraftHead: Send + Sync {
    /// Bytes of one row of residual streams (FP32 `[hc, H]`).
    fn row_bytes(&self) -> usize;
    /// Most pairs one prefill call of the head's layer takes.
    fn max_rows(&self) -> usize;
    /// Where the target's prefill leaves the streams of its rows, and where
    /// the head layer's prefill reads its input streams (FP32 `[T, hc, H]`;
    /// the family's shared prefill working memory).
    fn prefill_streams(&self) -> DevicePtr;
    /// Head-owned buffer for the target streams of the pairs
    /// (FP32 `[max_rows, hc, H]`).
    fn pair_streams(&self) -> DevicePtr;
    /// Head-owned buffer for the embeddings of the pairs' tokens
    /// (BF16 `[max_rows, H]`).
    fn pair_embeddings(&self) -> DevicePtr;
    /// Computes the input streams of `n` pairs from [`Self::pair_streams`]
    /// and [`Self::pair_embeddings`] into `out` (FP32 `[n, hc, H]`).
    fn prepare(&self, ctx: &ForwardContext, n: u32, out: DevicePtr, stream: u64) -> Result<()>;
    /// The head's decoder layer (attention type, ends in its own mixer).
    fn layer(&self) -> &dyn TransformerLayer;
}

/// Per-sequence state: the streams of the last target row handed to the
/// head and its position. `carry_pos` is `None` until the first row.
pub struct SerialDraftState {
    pub carry: DevicePtr,
    pub carry_pos: Option<usize>,
}

impl ProposerState for SerialDraftState {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Stands in the model's proposer slot for a token-serial head: allocates
/// and frees the per-sequence state. Drafting runs through the model
/// (`model::serial_spec`), never through [`DraftProposer::propose`].
pub struct SerialDraftProposer {
    pub head: Arc<dyn SerialDraftHead>,
}

impl DraftProposer for SerialDraftProposer {
    fn alloc_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn ProposerState>> {
        let carry = gpu.alloc(self.head.row_bytes())?;
        Ok(Box::new(SerialDraftState {
            carry,
            carry_pos: None,
        }))
    }

    fn propose(
        &self,
        _last_token: u32,
        _target_hidden: DevicePtr,
        _position: usize,
        _num_drafts: usize,
        _state: &mut dyn ProposerState,
        _ctx: &ForwardContext,
        _stream: u64,
        _draft_embed_target: Option<DevicePtr>,
        _grammar_bitmask: Option<&[i32]>,
        _target_hidden_stack: Option<DevicePtr>,
    ) -> Result<Vec<u32>> {
        bail!("a token-serial draft head drafts through the model (model::serial_spec)")
    }

    /// The model re-feeds accepted rows itself; nothing to trim.
    fn after_verify(
        &self,
        _num_accepted: usize,
        _state: &mut dyn ProposerState,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    fn free_state(&self, gpu: &dyn GpuBackend, state: &mut dyn ProposerState) -> Result<()> {
        if let Some(s) = state.as_any_mut().downcast_mut::<SerialDraftState>()
            && s.carry != DevicePtr::NULL
        {
            gpu.free(s.carry)?;
            s.carry = DevicePtr::NULL;
            s.carry_pos = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spark_runtime::gpu::mock::MockGpuBackend;

    /// A head that only knows its row size (the proposer needs nothing else).
    struct RowsOnly;

    impl SerialDraftHead for RowsOnly {
        fn row_bytes(&self) -> usize {
            4 * 2048 * 4
        }
        fn max_rows(&self) -> usize {
            1
        }
        fn prefill_streams(&self) -> DevicePtr {
            DevicePtr::NULL
        }
        fn pair_streams(&self) -> DevicePtr {
            DevicePtr::NULL
        }
        fn pair_embeddings(&self) -> DevicePtr {
            DevicePtr::NULL
        }
        fn prepare(&self, _: &ForwardContext, _: u32, _: DevicePtr, _: u64) -> Result<()> {
            Ok(())
        }
        fn layer(&self) -> &dyn TransformerLayer {
            unreachable!("the proposer never runs the layer")
        }
    }

    #[test]
    fn the_state_holds_a_carry_row_until_it_is_freed() {
        let gpu = MockGpuBackend::new();
        let proposer = SerialDraftProposer {
            head: Arc::new(RowsOnly),
        };
        let mut state = proposer.alloc_state(&gpu).unwrap();
        let s = state.as_any().downcast_ref::<SerialDraftState>().unwrap();
        assert_ne!(s.carry, DevicePtr::NULL);
        assert_eq!(s.carry_pos, None);
        proposer.free_state(&gpu, state.as_mut()).unwrap();
        let s = state.as_any().downcast_ref::<SerialDraftState>().unwrap();
        assert_eq!(s.carry, DevicePtr::NULL);
        // Freeing twice is harmless.
        proposer.free_state(&gpu, state.as_mut()).unwrap();
    }

    #[test]
    fn trimming_after_a_verify_leaves_the_state() {
        let gpu = MockGpuBackend::new();
        let proposer = SerialDraftProposer {
            head: Arc::new(RowsOnly),
        };
        let mut state = proposer.alloc_state(&gpu).unwrap();
        proposer.after_verify(2, state.as_mut(), 0).unwrap();
        let s = state.as_any().downcast_ref::<SerialDraftState>().unwrap();
        assert_ne!(s.carry, DevicePtr::NULL);
    }
}
