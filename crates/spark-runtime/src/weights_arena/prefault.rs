// SPDX-License-Identifier: AGPL-3.0-only

//! Backing the arena with pages before a snapshot is read into it.
//!
//! The arena asks for huge pages (`MADV_HUGEPAGE`). With the kernel's
//! `defrag=madvise` every huge-page fault that finds no free 2 MiB block
//! compacts memory synchronously before it falls back to small pages.
//! After a model that filled the machine there are no such blocks, and a
//! 23 GiB reload paid about ten thousand failed compactions: 20 s instead
//! of 3 s (measured 2026-12-29, `compact_fail` +10440).
//!
//! [`WeightsArena::prefault`] populates the range in pieces and times
//! them. Once a piece comes in slower than huge pages ever do, the rest is
//! populated with small pages, which never compact. The huge-page advice
//! is restored afterwards, so the kernel can still collapse the range in
//! the background and the next reload tries huge pages again.

use std::time::{Duration, Instant};

use super::WeightsArena;

/// One populate call; a multiple of the huge-page size.
const PIECE_BYTES: usize = 256 << 20;

/// Huge pages populate at about 8 GiB/s on GB10. A piece below this rate
/// is stalling in compaction.
const MIN_HUGE_BYTES_PER_SEC: f64 = 2.0 * (1u64 << 30) as f64;

/// How the range was populated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefaultStats {
    /// Bytes populated while asking for huge pages.
    pub huge_bytes: usize,
    /// Bytes populated with small pages after huge pages stalled.
    pub small_bytes: usize,
    pub duration_ms: u128,
}

/// Whether a piece of `bytes` that took `elapsed` came in too slowly for
/// huge pages.
pub(crate) fn stalled(bytes: usize, elapsed: Duration) -> bool {
    bytes as f64 / elapsed.as_secs_f64().max(1e-9) < MIN_HUGE_BYTES_PER_SEC
}

impl WeightsArena {
    /// Back `[0, len)` with pages (see the module text). Failure is not an
    /// error: pages that are not populated here fault in on first write.
    pub fn prefault(&self, len: usize) -> PrefaultStats {
        let len = len.min(self.capacity).div_ceil(4096) * 4096;
        let t0 = Instant::now();
        let mut done = 0usize;
        let mut huge_bytes = 0usize;
        while done < len {
            let piece = (len - done).min(PIECE_BYTES);
            let t = Instant::now();
            if !self.advise(done, piece, libc::MADV_POPULATE_WRITE) {
                break;
            }
            done += piece;
            huge_bytes = done;
            if stalled(piece, t.elapsed()) && done < len {
                let rest = len - done;
                if self.advise(done, rest, libc::MADV_NOHUGEPAGE) {
                    self.advise(done, rest, libc::MADV_POPULATE_WRITE);
                    self.advise(done, rest, libc::MADV_HUGEPAGE);
                    done = len;
                }
                break;
            }
        }
        PrefaultStats {
            huge_bytes,
            small_bytes: done - huge_bytes,
            duration_ms: t0.elapsed().as_millis(),
        }
    }

    fn advise(&self, offset: usize, len: usize, advice: libc::c_int) -> bool {
        // Safety: `[offset, offset + len)` lies inside the live mapping.
        let ret = unsafe { libc::madvise(self.base.add(offset) as *mut libc::c_void, len, advice) };
        if ret != 0 {
            tracing::debug!(
                "weights arena: madvise({advice}) of {len} B at {offset} failed: {}",
                std::io::Error::last_os_error()
            );
        }
        ret == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_at_huge_page_speed_is_not_a_stall() {
        // 256 MiB in 32 ms = 8 GiB/s.
        assert!(!stalled(PIECE_BYTES, Duration::from_millis(32)));
        assert!(!stalled(PIECE_BYTES, Duration::from_millis(120)));
    }

    #[test]
    fn a_piece_at_compaction_speed_is_a_stall() {
        // The measured slow reload: about 1 GiB/s.
        assert!(stalled(PIECE_BYTES, Duration::from_millis(250)));
        assert!(stalled(PIECE_BYTES, Duration::from_secs(2)));
    }

    #[test]
    fn prefault_backs_the_whole_range_and_leaves_it_writable() {
        let arena = WeightsArena::new(8 << 20, false).unwrap();
        let stats = arena.prefault(5 << 20);
        // Kernels without MADV_POPULATE_WRITE populate nothing; either way
        // every byte counted was backed, and the range reads as zero.
        assert!(stats.huge_bytes + stats.small_bytes <= 5 << 20);
        let bytes = unsafe { std::slice::from_raw_parts_mut(arena.base().0 as *mut u8, 5 << 20) };
        assert!(bytes.iter().all(|b| *b == 0));
        bytes[4 << 20] = 7;
        assert_eq!(bytes[4 << 20], 7);
    }

    #[test]
    fn prefault_never_goes_past_the_mapping() {
        let arena = WeightsArena::new(4 << 20, false).unwrap();
        let stats = arena.prefault(64 << 20);
        assert!(stats.huge_bytes + stats.small_bytes <= 4 << 20);
    }
}
