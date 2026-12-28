// SPDX-License-Identifier: AGPL-3.0-only

//! One value per CUDA stream.
//!
//! Work on one stream runs in order; work on two streams runs at the same
//! time. Scratch memory a library call uses asynchronously on the caller's
//! stream is therefore safe to share between calls of one stream and never
//! between two. With one model in the process there was one stream; a
//! sidecar computes on its own.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::Result;

pub struct PerStream<T: Copy> {
    values: Mutex<Option<HashMap<u64, T>>>,
}

impl<T: Copy> Default for PerStream<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> PerStream<T> {
    pub const fn new() -> Self {
        Self {
            values: Mutex::new(None),
        }
    }

    /// The value of `stream`; `init` makes it the first time the stream asks.
    pub fn get_or_try_init(&self, stream: u64, init: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut guard = self.values.lock().expect("per-stream values poisoned");
        let values = guard.get_or_insert_with(HashMap::new);
        if let Some(v) = values.get(&stream) {
            return Ok(*v);
        }
        let v = init()?;
        values.insert(stream, v);
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_keeps_its_value_and_two_streams_never_share_one() {
        let ws: PerStream<u64> = PerStream::new();
        let mut next = 100u64;
        let mut alloc = || {
            next += 1;
            Ok(next)
        };
        let main = ws.get_or_try_init(1, &mut alloc).unwrap();
        let sidecar = ws.get_or_try_init(2, &mut alloc).unwrap();
        assert_ne!(main, sidecar);
        assert_eq!(ws.get_or_try_init(1, &mut alloc).unwrap(), main);
        assert_eq!(ws.get_or_try_init(2, &mut alloc).unwrap(), sidecar);
    }

    #[test]
    fn a_failed_init_leaves_the_stream_without_a_value() {
        let ws: PerStream<u64> = PerStream::new();
        assert!(
            ws.get_or_try_init(1, || anyhow::bail!("no memory"))
                .is_err()
        );
        assert_eq!(ws.get_or_try_init(1, || Ok(7)).unwrap(), 7);
    }
}
