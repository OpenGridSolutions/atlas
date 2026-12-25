// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, bail};
use atlas_core::config::{LayerType, ModelConfig};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::{DevicePtr, GpuBackend, GraphHandle, KernelHandle};
use spark_runtime::kv_cache::PagedKvCache;

use super::super::block_mgmt::{
    apply_evicted_blocks, ensure_blocks_through_decode, ensure_blocks_through_prefill,
    extract_layer_refs, reuse_prefix_match_disk_ids,
};
use super::super::ssm_pool::SsmStatePool;
use super::super::ssm_snapshot::SsmSnapshotPool;
use super::super::types::{PinnedMetaStaging, TransformerModel};
use crate::layer::{
    AttnMetadataDev, ForwardContext, GdnPrefillBuffers, LayerState, SsmLayerState, TransformerLayer,
};
use crate::layers::ops;
use crate::speculative::DraftProposer;
use crate::traits::{ChunkedPrefillPageMetadata, Model, SequenceState};
use crate::weight_map::{DenseWeight, MtpWeights, QuantizedWeight};

impl TransformerModel {
    pub(super) fn cache_sequence_dispatch(&self, seq: &mut SequenceState) {
        let bs = self.kv_cache.lock().block_size();
        // Only cache if the sequence has block-aligned content worth caching.
        // Sequences shorter than one block have no reusable KV blocks.
        if seq.tokens.len() >= bs && !seq.block_table.is_empty() {
            // Prompt tokens were already inserted + ref-bumped by prefill.
            // Only generated tokens past `prompt_len` are "newly seq-owned"
            // at this point — pass prompt_len as matched_tokens so insert
            // skips re-bumping the prompt portion.
            //
            // Phase 6.3 sliding-window: when HSS has slid older blocks out,
            // `block_table` no longer parallels `tokens` from index 0 — the
            // physical IDs at the front of block_table now hold WRITES for
            // recent positions, not the historical prompt. Skip cache_sequence
            // insert in that case to avoid populating the radix tree with
            // mis-correlated entries. (Disk-side ref counting via
            // `apply_evicted_blocks` keeps the disk_block_ids alive
            // independently when the prefix cache later evicts.)
            // Skip when the prefix cache is a no-op (`--enable-prefix-caching`
            // off): the manual inc_ref below would never get a paired dec_ref
            // from cache eviction, leaking the seq's blocks every request.
            // Also skip when HSS sliding has occurred (front of block_table no
            // longer parallels tokens) and on vision prompts.
            // Keep the key chain extended over the generated tokens; the
            // chain covers media via digests, so vision sequences are
            // admitted (an uncacheable chain no-ops inside the cache).
            seq.block_keys.extend_to(&seq.tokens);
            if self.prefix_cache.is_active()
                && seq.block_keys.is_cacheable()
                && seq.hss_window_start() == 0
            {
                // #155: leaf snapshot at FULL length (prompt + generated) so
                // the next warm hit restores at this turn's END and replays
                // ~nothing. Save logic + the secondary-stream ordering guard
                // live in decode_checkpoint.rs (finish_leaf_snapshot).
                let finish_snap = self.finish_leaf_snapshot(seq);
                // Token-serial families resume at block boundaries only:
                // no tail entry for the trailing partial block (see
                // `serial_cache_prompt`).
                let cached_len = if self.token_serial {
                    seq.tokens.len() / bs * bs
                } else {
                    seq.tokens.len()
                };
                let keys = seq.block_keys.view(&seq.tokens, cached_len);
                let acquired = if let Some(snap_id) = finish_snap {
                    let (displaced, acquired) = self.prefix_cache.insert_with_snapshot(
                        &keys,
                        &seq.block_table,
                        &seq.disk_block_ids,
                        snap_id,
                        seq.session_hash,
                        seq.prompt_len,
                    );
                    if let Some(old) = displaced {
                        self.ssm_snapshots.free(old);
                    }
                    acquired
                } else {
                    self.prefix_cache.insert(
                        &keys,
                        &seq.block_table,
                        &seq.disk_block_ids,
                        seq.prompt_len,
                    )
                };
                super::super::block_mgmt::cache_acquires_disk_refs(&acquired);
                // Bump KV block ref_counts so the prefix cache "owns" a reference.
                // This keeps blocks alive after free_sequence drops the sequence's ref.
                // Eviction (return_evicted_block) releases these refs when nodes are removed.
                // Only blocks the cache actually maps: a key that already had
                // a node keeps that node's block, and this sequence's own
                // copy of the same content (recomputed past a Marconi SSM
                // boundary hit) would otherwise carry a ref nobody releases
                // — one block leaked per warm revisit (memdebug KV LEAK).
                let mapped = self.prefix_cache.mapped_blocks(&keys);
                let mut kv = self.kv_cache.lock();
                let num_cached_blocks = (seq.tokens.len() / bs)
                    .min(seq.block_table.len())
                    .min(mapped.len());
                for (i, &block_idx) in seq.block_table[..num_cached_blocks].iter().enumerate() {
                    if mapped[i] == block_idx {
                        kv.inc_ref(block_idx);
                    }
                }
            }
        }
    }

    pub(super) fn free_sequence_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        // Release prefix cache refs before freeing blocks.
        // dec_ref will only actually free blocks whose ref_count hits 0
        // CRITICAL: release SSM slot FIRST to prevent slot leak if later
        // operations fail (e.g. after sticky CUDA error 700). The slot is a
        // CPU-side resource; its release must not be gated on GPU success.
        //
        // Slot-reuse sentinel: the scheduler sets `slot_idx = usize::MAX` on a
        // retired sequence AFTER `compact_sequence` migrated this sequence's
        // pool slot to the surviving (swapped-in) sequence. In that case THIS
        // sequence no longer owns the slot — the survivor's guard does — so we
        // must NOT release it (that would be a double-release: the survivor's
        // guard still owns the same index). We still `take()` the guard to make
        // its Drop a no-op, but discard the index without pushing it back.
        //
        // On the normal teardown path (`slot_idx < max_slots`), `take()` yields
        // the owned index and we release it exactly once. `take()` also makes
        // the guard's Drop a no-op so abort/panic cannot double-release.
        let slot_reused_by_compact = seq.slot_idx >= self.ssm_pool.max_slots;
        let taken = seq.ssm_slot.as_mut().and_then(|g| g.take());
        let slot_to_release = if slot_reused_by_compact { None } else { taken };
        if let Some(slot) = slot_to_release {
            let stream = self.gpu.default_stream();
            if let Err(e) = self.ssm_pool.zero_slot(slot, self.gpu.as_ref(), stream) {
                tracing::error!("free_sequence: ssm_pool.zero_slot({slot}): {e:#}");
            }
            if let Err(e) = self.gpu.synchronize(stream) {
                tracing::error!("free_sequence: gpu.synchronize after zero_slot({slot}): {e:#}");
            }
            self.ssm_pool.release_slot(slot);
        }

        // Release prefix cache refs before freeing blocks.
        // (i.e., blocks not shared with the prefix cache).
        seq.block_keys.extend_to(&seq.tokens);
        {
            let keys = seq.block_keys.view(&seq.tokens, seq.tokens.len());
            self.prefix_cache.release(&keys);
        }
        if !seq.block_table.is_empty() {
            self.kv_cache.lock().free_blocks(&seq.block_table);
            seq.block_table.clear();
        }

        // --high-speed-swap: release disk-side refs for every block this
        // sequence ever held (Phase 6.1.c). disk_block_ids are layer-
        // agnostic (each ID indexes a slot in *every* layer's file), so
        // one dec_disk_ref per ID covers all layers' data simultaneously.
        // The orchestrator's free list only reclaims an ID when its
        // refcount hits 0, so sequences sharing a prefix correctly keep
        // each other's disk blocks alive via ref-counting.
        if !seq.disk_block_ids.is_empty() {
            // with_local returns Option<Result>: None when HSS isn't engaged
            // (no-op, fine), Some(Err) when the closure failed (advisory).
            if let Some(Err(e)) = spark_storage::with_local(|hss| {
                for &disk_id in &seq.disk_block_ids {
                    hss.dec_disk_ref(disk_id);
                }
                Ok(())
            }) {
                tracing::error!("free_sequence: spark_storage dec_disk_ref batch: {e:#}");
            }
            seq.disk_block_ids.clear();
            for v in seq.disk_last_offloaded_per_layer.iter_mut() {
                *v = 0;
            }
        }

        // All SSM buffers (h_state, conv_state, checkpoints, intermediates) belong
        // to the pool — do NOT gpu.free() them. Just clear the references.
        for state in &mut seq.layer_states {
            if let Some(ssm) = state.as_any_mut().downcast_mut::<SsmLayerState>() {
                ssm.h_state = DevicePtr(0);
                ssm.conv_state = DevicePtr(0);
                ssm.h_state_checkpoint = None;
                ssm.conv_state_checkpoint = None;
                ssm.h_state_intermediates.clear();
                ssm.conv_state_intermediates.clear();
            }
        }

        // Invalidate cached CUDA graphs that reference this sequence's slot
        // — the graph was captured with this slot's KV/SSM pointers baked in,
        // and replaying after the slot is freed would read stale data.
        // decode_graph is keyed by slot, so drop only this slot's entry.
        // (parking_lot::Mutex::lock() never poisons, so the previous `if let
        // Ok(...) = .lock()` graceful-recovery branch is unreachable.)
        if let Some(graph) = self.decode_graph.lock().remove(&seq.slot_idx)
            && let Err(e) = self.gpu.destroy_graph(graph)
        {
            tracing::error!(
                "free_sequence: destroy_graph(decode_graph[{}]): {e:#}",
                seq.slot_idx
            );
        }
        // batch_decode_graphs is keyed by sequence count, not slot — but the captured
        // graphs DO contain per-slot SSM pointers from the active set at capture
        // time. Drop them all (they'll be re-captured on next batched decode).
        for (_, graph) in self.batch_decode_graphs.lock().drain() {
            if let Err(e) = self.gpu.destroy_graph(graph) {
                tracing::error!("free_sequence: destroy_graph(batch_decode_graphs entry): {e:#}");
            }
        }
        // Verify graphs are now slot-keyed (sibling of decode_graph fix).
        // Drop only this slot's entry to preserve other concurrent seqs' graphs.
        for graph_mutex in [
            &self.verify2_graph,
            &self.verify3_graph,
            &self.verify4_graph,
        ] {
            if let Some(graph) = graph_mutex.lock().remove(&seq.slot_idx)
                && let Err(e) = self.gpu.destroy_graph(graph)
            {
                tracing::error!(
                    "free_sequence: destroy_graph(verify[{}]): {e:#}",
                    seq.slot_idx
                );
            }
        }

        // Free proposer state (KV cache blocks + per-seq device buffers).
        if let Some(ref proposer) = self.proposer
            && let Some(ref mut pstate) = seq.proposer_state
        {
            proposer.free_state(self.gpu.as_ref(), pstate.as_mut())?;
        }

        self.free_chunked_prefill_meta(seq)?;

        Ok(())
    }

    /// Disown a retired sequence's SSM slot because `compact_sequence` migrated
    /// it to a surviving sequence. Takes the slot out of this sequence's RAII
    /// guard WITHOUT releasing it (the survivor's guard now owns it) and sets
    /// the `slot_idx = usize::MAX` reuse sentinel. Must be called by the
    /// scheduler immediately after a successful `compact_sequence` that reuses
    /// THIS sequence's slot, and BEFORE any fallible step (e.g. swap-out
    /// `save_sequence_state`) that could drop the sequence early — otherwise the
    /// guard's Drop would re-release the migrated slot (double-release).
    pub(super) fn detach_slot_for_reuse_dispatch(&self, seq: &mut SequenceState) {
        if let Some(g) = seq.ssm_slot.as_mut() {
            // Discard the owned index without pushing it to the free list.
            let _ = g.take();
        }
        seq.slot_idx = usize::MAX;
    }

    pub(super) fn compact_sequence_dispatch(
        &self,
        seq: &mut SequenceState,
        new_slot: usize,
    ) -> Result<()> {
        let old_slot = seq.slot_idx;
        if old_slot == new_slot {
            return Ok(());
        }

        let stream = self.gpu.default_stream();
        self.ssm_pool
            .copy_slot(old_slot, new_slot, self.gpu.as_ref(), stream)?;

        // Update ALL SsmLayerState pool pointers to point at the new slot.
        // BUG FIX: previously only h_state and conv_state were repointed, leaving
        // the MTP checkpoint and intermediate pointers aimed at the OLD slot.
        // After release_slot, that old slot is reallocatable to a NEW sequence,
        // and any subsequent MTP save_hidden / start_checkpoint_async on this seq
        // would write into the new occupant's pool memory — cross-seq corruption.
        let has_mtp = self.ssm_pool.has_mtp;
        let num_intermediates = self.ssm_pool.num_intermediates;
        let mut ssm_layer_idx = 0usize;
        for (i, state) in seq.layer_states.iter_mut().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                if let Some(ssm) = state.as_any_mut().downcast_mut::<SsmLayerState>() {
                    ssm.h_state = self.ssm_pool.h_state(ssm_layer_idx, new_slot);
                    ssm.conv_state = self.ssm_pool.conv_state(ssm_layer_idx, new_slot);
                    if has_mtp {
                        if ssm.h_state_checkpoint.is_some() {
                            ssm.h_state_checkpoint =
                                Some(self.ssm_pool.h_checkpoint(ssm_layer_idx, new_slot));
                        }
                        if ssm.conv_state_checkpoint.is_some() {
                            ssm.conv_state_checkpoint =
                                Some(self.ssm_pool.conv_checkpoint(ssm_layer_idx, new_slot));
                        }
                        if !ssm.h_state_intermediates.is_empty() {
                            ssm.h_state_intermediates.clear();
                            for t in 0..num_intermediates {
                                ssm.h_state_intermediates.push(self.ssm_pool.h_intermediate(
                                    ssm_layer_idx,
                                    new_slot,
                                    t,
                                ));
                            }
                        }
                        if !ssm.conv_state_intermediates.is_empty() {
                            ssm.conv_state_intermediates.clear();
                            for t in 0..num_intermediates {
                                ssm.conv_state_intermediates
                                    .push(self.ssm_pool.conv_intermediate(
                                        ssm_layer_idx,
                                        new_slot,
                                        t,
                                    ));
                            }
                        }
                    }
                }
                ssm_layer_idx += 1;
            }
        }

        seq.slot_idx = new_slot;
        // BUG FIX: synchronize before releasing the old slot. copy_slot is async
        // (queued D2D), so without this barrier, claim_slot() in the next request
        // could hand the old_slot back to a new sequence while the copy's source
        // reads are still in flight — cross-seq race that produces partial data.
        self.gpu.synchronize(stream)?;
        // Slot-migration is an ownership TRANSFER, not a free: this sequence
        // keeps a live slot (the NEW one). Take the old idx out of the guard so
        // its Drop won't re-release it, release the old slot exactly once, then
        // re-point the guard at the new slot it now owns. This preserves the
        // exactly-once invariant: old_slot is pushed here (once) and new_slot
        // will be pushed by whichever path later frees THIS sequence (once).
        // Claim the NEW slot EXCLUSIVELY (bug-2 fix): if the migration target
        // is on the free list (a slot freed by a retiring sequence in the
        // two-phase retire compaction), remove it so it is never simultaneously
        // owned (by this guard) and free. Without this, a later release of this
        // slot double-pushes it and `claim_slot` hands the same slot to two
        // sequences → shared GDN state → cross-stream content bleed. A no-op
        // for the ownership-TRANSFER caller (lifecycle swap-out), where the
        // target is owned by the retiring victim and not on the free list.
        self.ssm_pool.claim_specific(new_slot);
        if let Some(g) = seq.ssm_slot.as_mut() {
            // Guard owned `old_slot`; drop that ownership before releasing.
            let owned = g.take();
            debug_assert_eq!(
                owned,
                Some(old_slot),
                "compact_sequence: guard owned {owned:?}, expected old_slot {old_slot}"
            );
            self.ssm_pool.release_slot(old_slot);
            g.migrate(new_slot);
        } else {
            // No guard (e.g. mock model with no SSM pool): preserve the legacy
            // explicit release so behavior is unchanged where there is no guard.
            self.ssm_pool.release_slot(old_slot);
        }
        Ok(())
    }

    /// NVMe-restore import (BAT-6): upload `(logical_block, payload)`
    /// pairs into freshly allocated KV blocks and register them in the
    /// radix cache as cache-owned entries. Only the contiguous run
    /// starting exactly after the current RAM match is accepted — a gap
    /// would create unreachable (and unsound) tree nodes. Aborts cleanly
    /// on pool exhaustion; already-imported blocks stay cached.
    pub(super) fn import_cached_blocks_dispatch(
        &self,
        prompt_tokens: &[u32],
        chain: &mut spark_runtime::block_keys::BlockKeyChain,
        payloads: &[(usize, Vec<u8>)],
    ) -> Result<usize> {
        chain.extend_to(prompt_tokens);
        if !chain.is_cacheable() || !self.prefix_cache.is_active() {
            return Ok(0);
        }
        let view = chain.view(prompt_tokens, prompt_tokens.len());
        let bs = view.block_size();
        if bs == 0 {
            return Ok(0);
        }
        let num_keys = view.full_keys().len();
        let ram_blocks = self.prefix_cache.peek_matched_tokens(&view) / bs;

        let mut sorted: Vec<&(usize, Vec<u8>)> = payloads.iter().collect();
        sorted.sort_by_key(|p| p.0);

        // Dummy entries for the already-cached prefix: `insert` never
        // reads block_table[i] for pre-existing nodes.
        let mut block_table = vec![u32::MAX; ram_blocks];
        let mut imported = 0usize;
        let t0 = std::time::Instant::now();
        {
            let gpu = self.gpu.as_ref();
            let mut kv = self.kv_cache.lock();
            // K, V and the auxiliary data of every layer, as
            // `export_kv_block_dispatch` wrote them.
            let aux = kv.aux_block_bytes();
            let expected_len: usize = (0..kv.num_layers())
                .map(|l| kv.block_stride_bytes_for_layer(l) * 2 + aux)
                .sum();
            for (next, (idx, payload)) in (ram_blocks..).zip(sorted) {
                if *idx != next || *idx >= num_keys {
                    break;
                }
                if payload.len() != expected_len {
                    tracing::warn!(
                        "nvme-restore: payload length {} != expected {expected_len}                          at block {idx} — chain ends here",
                        payload.len(),
                    );
                    break;
                }
                // Pool pressure: reclaim LRU prefix-cache blocks (persisted
                // first) before giving up — a cache-full pool otherwise
                // shrinks every restore to the handful of free blocks.
                let block_idx = match kv.try_alloc_block() {
                    Some(b) => b,
                    None => {
                        let evicted = self.prefix_cache.evict(1);
                        super::super::block_mgmt::apply_evicted_blocks(evicted, &mut kv);
                        match kv.alloc_block() {
                            Ok(b) => b,
                            Err(_) => break, // truly exhausted — keep what we have
                        }
                    }
                };
                let mut off = 0usize;
                let mut write_ok = true;
                for l in 0..kv.num_layers() {
                    let stride = kv.block_stride_bytes_for_layer(l);
                    if let Err(e) = kv.write_block_async(
                        l,
                        block_idx,
                        &payload[off..off + stride],
                        &payload[off + stride..off + 2 * stride],
                        gpu,
                        self.restore_stream,
                    ) {
                        tracing::error!("nvme-restore: write_block failed: {e:#}");
                        write_ok = false;
                        break;
                    }
                    off += 2 * stride;
                    if aux > 0 {
                        if let Err(e) = kv.write_aux_block_async(
                            l,
                            block_idx,
                            &payload[off..off + aux],
                            gpu,
                            self.restore_stream,
                        ) {
                            tracing::error!("nvme-restore: aux write failed: {e:#}");
                            write_ok = false;
                            break;
                        }
                        off += aux;
                    }
                }
                if !write_ok {
                    kv.free_block(block_idx);
                    break;
                }
                block_table.push(block_idx);
                imported += 1;
            }
        }
        if imported == 0 {
            return Ok(0);
        }
        // Fence: everything queued on the restore stream becomes visible
        // to the default stream GPU-side; the prefill stream fences via
        // `restore_fence` before the request is admitted. No host sync.
        let gpu = self.gpu.as_ref();
        gpu.record_event(self.restore_event, self.restore_stream)?;
        gpu.stream_wait_event(gpu.default_stream(), self.restore_event)?;
        let covered = (ram_blocks + imported) * bs;
        // Register as cache-owned (matched_tokens = covered → no
        // seq-owned ref bump; nodes settle at the cache baseline).
        let v = chain.view(prompt_tokens, covered);
        let _ = self.prefix_cache.insert(&v, &block_table, &[], covered);
        tracing::info!(
            "nvme-restore: imported {imported} block(s) ({} tokens cached, {} from RAM) \
             in {:.1} ms (async, fenced)",
            covered,
            ram_blocks * bs,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(covered)
    }

    /// NVMe-tier persist payload: K, V and the auxiliary data (where the
    /// cache has an aux plane) of every attention layer for ONE logical
    /// block, concatenated in layer order. The counterpart import re-splits
    /// by each layer's `block_stride_bytes_for_layer` and the aux size.
    pub(super) fn export_kv_block_dispatch(
        &self,
        seq: &SequenceState,
        logical_block: usize,
    ) -> Result<Vec<u8>> {
        let gpu = self.gpu.as_ref();
        let Some(block_idx) = seq.physical_block_for(logical_block) else {
            anyhow::bail!("logical block {logical_block} not HBM-resident (HSS window)");
        };
        let kv = self.kv_cache.lock();
        let mut out = Vec::new();
        for layer_idx in 0..kv.num_layers() {
            let (k_data, v_data) = kv.read_block(layer_idx, block_idx, gpu)?;
            out.extend_from_slice(&k_data);
            out.extend_from_slice(&v_data);
            out.extend_from_slice(&kv.read_aux_block(layer_idx, block_idx, gpu)?);
        }
        Ok(out)
    }

    pub(super) fn save_sequence_state_dispatch(
        &self,
        seq: &SequenceState,
        writer: &mut dyn std::io::Write,
    ) -> Result<()> {
        // The swap format holds K/V and recurrent state only.
        if self.kv_cache.lock().aux_block_bytes() > 0 {
            anyhow::bail!("sequence swap is not supported for models with a KV aux plane");
        }
        let gpu = self.gpu.as_ref();

        // Phase 1: Copy all KV block data from GPU to host buffers under the lock.
        let kv_buffers = {
            let kv = self.kv_cache.lock();
            let mut bufs = Vec::with_capacity(seq.block_table.len() * kv.num_layers());
            for &block_idx in &seq.block_table {
                for layer_idx in 0..kv.num_layers() {
                    bufs.push(kv.read_block(layer_idx, block_idx, gpu)?);
                }
            }
            bufs
        }; // Lock released here.

        // Phase 2: Write KV data to disk (no lock held).
        for (k_data, v_data) in &kv_buffers {
            writer.write_all(k_data)?;
            writer.write_all(v_data)?;
        }

        // Phase 3: Copy SSM states from GPU to host, then write to disk.
        for (i, layer_state) in seq.layer_states.iter().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                let ssm = layer_state
                    .as_any()
                    .downcast_ref::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;

                let mut h_buf = vec![0u8; self.ssm_pool.h_bytes];
                let mut c_buf = vec![0u8; self.ssm_pool.conv_bytes];
                gpu.copy_d2h(ssm.h_state, &mut h_buf)?;
                gpu.copy_d2h(ssm.conv_state, &mut c_buf)?;
                writer.write_all(&h_buf)?;
                writer.write_all(&c_buf)?;
            }
        }

        writer.flush()?;
        Ok(())
    }

    pub(super) fn restore_sequence_state_dispatch(
        &self,
        seq: &mut SequenceState,
        num_blocks: usize,
        reader: &mut dyn std::io::Read,
    ) -> Result<()> {
        let gpu = self.gpu.as_ref();

        // Phase 1: Read all KV block data from disk into host buffers.
        let (num_layers, layer_strides) = {
            let kv = self.kv_cache.lock();
            let n = kv.num_layers();
            let strides: Vec<usize> = (0..n).map(|i| kv.block_stride_bytes_for_layer(i)).collect();
            (n, strides)
        };

        let mut kv_buffers = Vec::with_capacity(num_blocks * num_layers);
        for _ in 0..num_blocks {
            for layer_idx in 0..num_layers {
                let stride = layer_strides[layer_idx];
                let mut k_data = vec![0u8; stride];
                let mut v_data = vec![0u8; stride];
                reader.read_exact(&mut k_data)?;
                reader.read_exact(&mut v_data)?;
                kv_buffers.push((k_data, v_data));
            }
        }

        // Phase 2: Allocate blocks and write data under the lock.
        {
            let mut kv = self.kv_cache.lock();
            let mut new_block_table = Vec::with_capacity(num_blocks);
            let mut buf_idx = 0;
            for _ in 0..num_blocks {
                let block_idx = kv.alloc_block()?;
                for layer_idx in 0..num_layers {
                    let (ref k_data, ref v_data) = kv_buffers[buf_idx];
                    kv.write_block(layer_idx, block_idx, k_data, v_data, gpu)?;
                    buf_idx += 1;
                }
                new_block_table.push(block_idx);
            }
            seq.block_table = new_block_table;
        } // Lock released here.

        // Phase 3: Read SSM state data from disk and upload to GPU.
        for (i, layer_state) in seq.layer_states.iter_mut().enumerate() {
            if self.config.layer_type(i) == LayerType::LinearAttention {
                let ssm = layer_state
                    .as_any_mut()
                    .downcast_mut::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;

                let mut h_buf = vec![0u8; self.ssm_pool.h_bytes];
                let mut c_buf = vec![0u8; self.ssm_pool.conv_bytes];
                reader.read_exact(&mut h_buf)?;
                reader.read_exact(&mut c_buf)?;
                gpu.copy_h2d(&h_buf, ssm.h_state)?;
                gpu.copy_h2d(&c_buf, ssm.conv_state)?;
            }
        }

        Ok(())
    }

    pub(super) fn num_free_blocks_dispatch(&self) -> usize {
        self.kv_cache.lock().num_free_blocks()
    }

    /// Same LRU eviction the allocation helpers fall back to, run ahead
    /// of a pool-pressure decision: cache-held blocks are reclaimable
    /// capacity, not occupancy.
    pub(super) fn reclaim_free_blocks_dispatch(&self, needed: usize) -> usize {
        let mut kv = self.kv_cache.lock();
        let free = kv.num_free_blocks();
        if free >= needed {
            return free;
        }
        let evicted = self.prefix_cache.evict(needed - free);
        super::super::block_mgmt::apply_evicted_blocks(evicted, &mut kv);
        kv.num_free_blocks()
    }
}
