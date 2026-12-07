// SPDX-License-Identifier: AGPL-3.0-only

//! Single-threaded radix-tree state — wrapped behind a `Mutex` in the
//! [`super::RadixTree`] public API. Nodes are keyed by their chained
//! 128-bit [`BlockKey`] (KV-3): the key is a function of the ENTIRE
//! causal prefix *including media digests*, so key equality implies the
//! block's content is reusable — two prompts with identical token IDs
//! but different images diverge at the first media block and never share
//! a node. Each node holds one physical KV block index.

use std::collections::HashMap;

use crate::block_keys::BlockKey;
use crate::prefix_cache::EvictGuard;

type NodeId = usize;

pub(super) struct RadixNode {
    /// Children keyed by the child block's chain key.
    children: HashMap<BlockKey, NodeId>,
    /// Physical KV cache block index stored at this node.
    block_idx: u32,
    /// `--high-speed-swap` disk-block ID (Phase 6.1.e). `u32::MAX` when HSS
    /// is not in use. The cache holds a refcount on this disk_id (bumped
    /// at insert time, dropped at evict time) parallel to its physical-
    /// block ref bookkeeping.
    disk_block_id: u32,
    /// Number of active sequences referencing this node.
    ref_count: u32,
    /// Monotonic access counter for LRU eviction.
    last_access: u64,
    /// Parent node (None for root).
    parent: Option<NodeId>,
    /// Chain key that leads from parent to this node (for cleanup).
    parent_key: Option<BlockKey>,
}

/// Inner state protected by mutex.
pub(super) struct RadixTreeInner {
    nodes: Vec<RadixNode>,
    /// Indices of deleted nodes available for reuse.
    free_nodes: Vec<NodeId>,
    root: NodeId,
    access_counter: u64,
}

impl RadixTreeInner {
    pub(super) fn new() -> Self {
        let root = RadixNode {
            children: HashMap::new(),
            block_idx: u32::MAX,     // sentinel — root has no block
            disk_block_id: u32::MAX, // sentinel — root has no disk slot either
            ref_count: 0,
            last_access: 0,
            parent: None,
            parent_key: None,
        };
        Self {
            nodes: vec![root],
            free_nodes: Vec::new(),
            root: 0,
            access_counter: 0,
        }
    }

    pub(super) fn next_access(&mut self) -> u64 {
        self.access_counter += 1;
        self.access_counter
    }

    pub(super) fn alloc_node(&mut self, node: RadixNode) -> NodeId {
        if let Some(id) = self.free_nodes.pop() {
            self.nodes[id] = node;
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(node);
            id
        }
    }

    /// Walk the tree along the chain keys. Returns
    /// (matched_blocks, matched_disk_block_ids, matched_tokens). The
    /// disk-id vec parallels matched_blocks; entries are `u32::MAX` on
    /// nodes that were inserted before HSS engaged (caller's
    /// responsibility to filter / treat MAX as "no disk-side ref to
    /// bump"). Full blocks only: the trailing partial block of a sequence
    /// is never cached. The cache holds no KV reference on it, and the
    /// sequence that would take it over writes its own tokens behind the
    /// shared part — so the entry outlived its block (freed, handed to
    /// another sequence) or was overwritten by a second user. Sharing
    /// part of a block needs copy-on-write; until then a repeated prompt
    /// recomputes its last `len % block_size` tokens.
    pub(super) fn walk(&self, keys: &[BlockKey], block_size: usize) -> (Vec<u32>, Vec<u32>, usize) {
        let mut current = self.root;
        let mut matched_blocks = Vec::new();
        let mut matched_disk = Vec::new();
        let mut matched_tokens = 0;

        for key in keys {
            match self.nodes[current].children.get(key) {
                Some(&child) if self.nodes[child].ref_count > 0 => {
                    // Key chain matches AND block is still live — safe to reuse.
                    matched_blocks.push(self.nodes[child].block_idx);
                    matched_disk.push(self.nodes[child].disk_block_id);
                    matched_tokens += block_size;
                    current = child;
                }
                _ => break,
            }
        }

        (matched_blocks, matched_disk, matched_tokens)
    }

    /// Physical blocks of the nodes along `keys`, stopping at the first
    /// missing node. See `PrefixCache::mapped_blocks`.
    pub(super) fn mapped_blocks(&self, keys: &[BlockKey]) -> Vec<u32> {
        let mut current = self.root;
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            match self.nodes[current].children.get(key) {
                Some(&child) => {
                    out.push(self.nodes[child].block_idx);
                    current = child;
                }
                None => break,
            }
        }
        out
    }

    /// Increment ref_count on all full-block nodes along the matched path.
    pub(super) fn inc_refs(&mut self, keys: &[BlockKey], num_blocks: usize) {
        let access = self.next_access();
        let mut current = self.root;

        for key in keys.iter().take(num_blocks) {
            if let Some(&child) = self.nodes[current].children.get(key) {
                self.nodes[child].ref_count += 1;
                self.nodes[child].last_access = access;
                current = child;
            } else {
                break;
            }
        }
    }

    /// Decrement ref_count on all full-block nodes along the matched path.
    pub(super) fn dec_refs(&mut self, keys: &[BlockKey]) {
        let mut current = self.root;

        for key in keys {
            if let Some(&child) = self.nodes[current].children.get(key) {
                if self.nodes[child].ref_count > 0 {
                    self.nodes[child].ref_count -= 1;
                }
                current = child;
            } else {
                break;
            }
        }
    }

    /// Insert blocks into the tree. Skips blocks that already exist.
    /// Snapshot storage is handled externally by SsmSnapshotIndex.
    ///
    /// `keys` are the chain keys of the sequence's full blocks; a
    /// trailing partial block in `block_table` is not cached (see `walk`).
    ///
    /// `matched_tokens` is the prefix length the inserting sequence already
    /// acquired via `lookup()`'s `inc_refs` (those nodes' ref_count was
    /// bumped by walk and will be balanced by the eventual `release`). For
    /// blocks past that offset the inserting sequence holds no walk-ref but
    /// `release` will still dec_ref them — so we pre-bump here to keep the
    /// cache's baseline ref (=1) alive across the release. Without this the
    /// very first sequence to cache a prompt immediately renders its own
    /// cache entry un-findable on exit (`walk` requires `ref_count > 0`).
    pub(super) fn insert(
        &mut self,
        keys: &[BlockKey],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        matched_tokens: usize,
    ) -> Vec<u32> {
        let access = self.next_access();
        let mut current = self.root;
        let num_blocks = keys.len().min(block_table.len());
        // disk_block_ids may be empty (HSS off) or parallel to block_table.
        // When empty, every node's disk_block_id stays at u32::MAX sentinel.
        let hss_active = !disk_block_ids.is_empty();
        debug_assert!(
            !hss_active || disk_block_ids.len() == block_table.len(),
            "disk_block_ids length mismatch: {} vs {}",
            disk_block_ids.len(),
            block_table.len(),
        );

        // Issue #17: collect disk_ids on which the cache newly takes an
        // ownership ref. Caller `inc_disk_ref`s these so the swap allocator's
        // refcount tracks the cache's reachability. Two acquisition events:
        //   1. New node creation with a real disk_id.
        //   2. Existing node, MAX → real disk_id (first-time HSS population).
        // Re-insertion of an already-cached (node, disk_id) pair is NOT an
        // acquisition — the cache's ref already covers it.
        let mut newly_acquired: Vec<u32> = Vec::new();

        for (i, key) in keys.iter().take(num_blocks).enumerate() {
            let token_start = i * block_size;
            let is_seq_owned = token_start >= matched_tokens;
            let disk_id = if hss_active {
                disk_block_ids[i]
            } else {
                u32::MAX
            };

            if let Some(&child) = self.nodes[current].children.get(key) {
                // Node exists — key equality means identical content, so
                // only refresh access time and ensure the cache's ref is
                // still held (ref_count >= 1).
                self.nodes[child].last_access = access;
                if self.nodes[child].ref_count == 0 {
                    self.nodes[child].ref_count = 1; // restore cache's ref
                }
                if is_seq_owned {
                    self.nodes[child].ref_count += 1;
                }
                // First-time HSS population on a pre-existing node: stash
                // the disk_id. (This happens when the cache was built
                // pre-HSS and a later HSS-enabled sequence touches the
                // same prefix — defensive, shouldn't fire under normal
                // operation since cache_blocks_per_seq is set at startup.)
                if hss_active && self.nodes[child].disk_block_id == u32::MAX && disk_id != u32::MAX
                {
                    self.nodes[child].disk_block_id = disk_id;
                    newly_acquired.push(disk_id);
                }
                current = child;
            } else {
                let node = RadixNode {
                    children: HashMap::new(),
                    block_idx: block_table[i],
                    disk_block_id: disk_id,
                    ref_count: if is_seq_owned { 2 } else { 1 },
                    last_access: access,
                    parent: Some(current),
                    parent_key: Some(*key),
                };
                let child_id = self.alloc_node(node);
                self.nodes[current].children.insert(*key, child_id);
                if hss_active && disk_id != u32::MAX {
                    newly_acquired.push(disk_id);
                }
                current = child_id;
            }
        }

        newly_acquired
    }

    /// Evict up to `num_blocks` LRU zero-ref leaf nodes.
    /// Returns physical block indices that were freed plus parallel
    /// disk-block IDs (Phase 6.1.e). When HSS isn't in use, every disk_id
    /// in the result is `u32::MAX` and the caller should ignore them; the
    /// public-trait wrapper filters those out into the returned
    /// `EvictedBlocks::disk_block_ids`.
    ///
    /// Strict LRU. The KV-7 `guard` ("is this block persisted?") is
    /// advisory only: an unpersisted block is still just cache — its
    /// persist job holds a host copy — so skipping it would only invert
    /// the LRU order. That inversion was observed on-box: while a
    /// session's writes were still queued, its leaf (unpersisted tail)
    /// was skipped and the freshly NVMe-restored chain — the newest
    /// entry — was evicted first, so restores never hit. The guard now
    /// only feeds the debug counter of unpersisted evictions.
    pub(super) fn evict(
        &mut self,
        num_blocks: usize,
        guard: Option<&EvictGuard>,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut freed_phys = Vec::new();
        let mut freed_disk = Vec::new();
        if num_blocks == 0 {
            return (freed_phys, freed_disk);
        }
        let mut unpersisted = 0usize;

        loop {
            if freed_phys.len() >= num_blocks {
                break;
            }

            let mut best: Option<(NodeId, u64)> = None;
            for (id, node) in self.nodes.iter().enumerate() {
                if id == self.root {
                    continue;
                }
                if node.ref_count <= 1 && node.children.is_empty() && node.block_idx != u32::MAX {
                    match best {
                        None => best = Some((id, node.last_access)),
                        Some((_, best_access)) if node.last_access < best_access => {
                            best = Some((id, node.last_access));
                        }
                        _ => {}
                    }
                }
            }

            match best {
                Some((node_id, _)) => {
                    if let Some(g) = guard {
                        let node = &self.nodes[node_id];
                        let persisted = node.parent_key.as_ref().is_none_or(|k| g(&k.0, false));
                        if !persisted {
                            unpersisted += 1;
                        }
                    }
                    let block = self.nodes[node_id].block_idx;
                    let disk = self.nodes[node_id].disk_block_id;
                    freed_phys.push(block);
                    freed_disk.push(disk);

                    if let Some(parent_id) = self.nodes[node_id].parent
                        && let Some(key) = self.nodes[node_id].parent_key
                    {
                        self.nodes[parent_id].children.remove(&key);
                    }

                    self.nodes[node_id].block_idx = u32::MAX;
                    self.nodes[node_id].disk_block_id = u32::MAX;
                    self.nodes[node_id].children.clear();
                    self.nodes[node_id].parent = None;
                    self.nodes[node_id].parent_key = None;
                    self.free_nodes.push(node_id);
                }
                None => break,
            }
        }
        if unpersisted > 0 {
            tracing::debug!(
                requested = num_blocks,
                freed = freed_phys.len(),
                unpersisted,
                "prefix-cache evict: LRU victims not yet on the NVMe tier (recompute later)"
            );
        }

        (freed_phys, freed_disk)
    }

    pub(super) fn num_entries(&self) -> usize {
        // Count non-root, non-deleted nodes.
        self.nodes
            .iter()
            .enumerate()
            .filter(|(id, n)| *id != self.root && n.block_idx != u32::MAX)
            .count()
    }
}
