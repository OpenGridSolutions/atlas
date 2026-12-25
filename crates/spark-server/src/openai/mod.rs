// SPDX-License-Identifier: AGPL-3.0-only

//! OpenAI-compatible API types.

mod annotations;
mod chat_message;
mod chat_request;
#[cfg(test)]
mod chat_request_alias_tests;
mod chat_response;
mod completions;
pub mod embeddings;
pub mod rerank;
mod responses;
mod responses_lowering;
mod stream_chunk;

#[cfg(test)]
mod tests;

pub use annotations::*;
pub use chat_message::*;
pub use chat_request::*;
pub use chat_response::*;
pub use completions::*;
pub use responses::*;
pub use responses_lowering::*;
pub use stream_chunk::*;

/// Generate a new completion ID for SSE streaming.
pub fn new_completion_id() -> String {
    format!("cmpl-{}", object_uuid())
}

pub fn unix_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Generate a new chunk ID for SSE streaming.
pub fn new_chunk_id() -> String {
    format!("chatcmpl-{}", object_uuid())
}

/// Read random bytes from the OS (Linux: getrandom syscall).
pub(crate) fn getrandom(buf: &mut [u8]) -> Result<(), ()> {
    use std::fs::File;
    use std::io::Read;
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .map_err(|_| ())
}

/// Unique part of an id for something this node keeps or streams
/// (completions, stored responses, conversations): a UUID tagged with the
/// node's name, so the cluster master can route a follow-up to the node
/// that issued it (`cluster::ident`).
pub(crate) fn object_uuid() -> String {
    crate::cluster::ident::tag(uuid_v4())
}

/// UUID v4 generation using OS randomness (no external crate needed).
pub(crate) fn uuid_v4() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(()) = getrandom(&mut bytes) {
        bytes[6] = (bytes[6] & 0x0F) | 0x40; // version 4
        bytes[8] = (bytes[8] & 0x3F) | 0x80; // variant 1
    } else {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        bytes = t.to_le_bytes();
    }
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}
