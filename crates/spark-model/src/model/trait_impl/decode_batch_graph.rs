// SPDX-License-Identifier: AGPL-3.0-only

//! When a decode step of two or more sequences may run as a CUDA graph.
//!
//! A captured step has device addresses baked in. Everything that changes
//! per step (tokens, positions, block tables) sits at fixed addresses that
//! are refreshed before the replay — except the per-sequence SSM state:
//! position `i` of the batch reads and writes the pool slot that the
//! sequence at position `i` held when the graph was captured, and every
//! position past the real sequences uses the pool's dummy slot.
//!
//! So a graph fits a step exactly when
//!
//! - it was captured for the same number of real sequences (a graph
//!   captured for 3 sequences has the dummy slot at position 3, where a
//!   4th sequence would need its own), which is why graphs are stored by
//!   the number of sequences, and
//! - the sequence at position `i` holds pool slot `i`, at capture and at
//!   replay. The scheduler keeps active sequences in slots `0..n` in batch
//!   order; a step where that does not hold (a sequence joined out of
//!   order) runs eagerly instead, with the same result.

use super::super::types::TransformerModel;
use crate::traits::SequenceState;

/// Whether position `i` holds SSM pool slot `i` for every sequence.
/// `slots[i]` is the slot the sequence at batch position `i` owns.
pub(super) fn slots_in_batch_order(slots: &[Option<usize>]) -> bool {
    slots.iter().enumerate().all(|(i, s)| *s == Some(i))
}

impl TransformerModel {
    /// Whether this decode step of `seqs.len()` sequences may be captured
    /// as a CUDA graph or replayed from one.
    pub(super) fn batch_graph_allowed(&self, seqs: &[&mut SequenceState]) -> bool {
        let released = self.config.decode_graphs_multiseq
            || std::env::var("ATLAS_DECODE_GRAPHS_MULTISEQ")
                .ok()
                .as_deref()
                == Some("1");
        if !released {
            return false;
        }
        // Without SSM layers nothing per-sequence is baked into the graph.
        if self.config.num_ssm_layers() == 0 {
            return true;
        }
        let slots: Vec<Option<usize>> = seqs
            .iter()
            .map(|s| s.ssm_slot.as_ref().and_then(|g| g.idx()))
            .collect();
        let in_order = slots_in_batch_order(&slots);
        if !in_order {
            tracing::debug!("batched decode: SSM slots {slots:?} not in batch order, eager step");
        }
        in_order
    }
}

#[cfg(test)]
mod tests {
    use super::slots_in_batch_order;

    #[test]
    fn sequences_in_their_own_slots_may_use_a_graph() {
        assert!(slots_in_batch_order(&[Some(0), Some(1)]));
        assert!(slots_in_batch_order(&[Some(0), Some(1), Some(2), Some(3)]));
    }

    /// A page that finished left slot 0 free and the next one took it:
    /// the batch order no longer matches the slots.
    #[test]
    fn a_sequence_out_of_order_forces_the_eager_step() {
        assert!(!slots_in_batch_order(&[Some(1), Some(0)]));
        assert!(!slots_in_batch_order(&[Some(0), Some(2)]));
    }

    #[test]
    fn a_sequence_without_a_slot_forces_the_eager_step() {
        assert!(!slots_in_batch_order(&[Some(0), None]));
    }
}
