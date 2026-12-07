// SPDX-License-Identifier: AGPL-3.0-only

//! File helpers of the block store: aligned writes, header reads, the
//! walk over the two-level shard layout.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::Result;

use super::header::{AlignedBuf, HEADER_LEN, Header};

/// Write an aligned buffer to `path`, trying O_DIRECT first and falling
/// back to buffered I/O (tmpfs and some filesystems reject O_DIRECT).
/// With `sync`, `fdatasync`s before returning (NVM-5).
pub(super) fn write_direct(path: &Path, buf: &AlignedBuf, sync: bool) -> Result<()> {
    use std::io::Write;
    #[cfg(target_os = "linux")]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(f) => f,
            Err(_) => std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)?,
        }
    };
    #[cfg(not(target_os = "linux"))]
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;

    let mut file = file;
    file.write_all(buf.aligned_slice())?;
    if sync {
        file.sync_data()?;
    }
    Ok(())
}

pub(super) fn read_header(path: &Path) -> Result<Header> {
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; HEADER_LEN];
    f.read_exact(&mut buf)?;
    Header::decode(&buf)
}

/// Depth-limited file walk over the two-level shard layout.
pub(super) fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Ok(sub) = std::fs::read_dir(&p) {
                for e in sub.flatten() {
                    let sp = e.path();
                    if sp.is_file() {
                        out.push(sp);
                    }
                }
            }
        } else if p.is_file() {
            out.push(p);
        }
    }
    out
}
