// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn cfg(root: &Path) -> BlockStoreConfig {
    BlockStoreConfig {
        root: root.to_path_buf(),
        model_hash: [7; 32],
        layout_hash: [9; 32],
        session_ttl: Duration::from_secs(24 * 3600),
        min_free_pct: 10,
        write_budget_per_day: None,
    }
}

fn key(n: u8) -> [u8; 16] {
    [n; 16]
}

#[test]
fn put_get_roundtrip_and_dedup() {
    let dir = tempfile::tempdir().unwrap();
    let store = BlockStore::open(cfg(dir.path())).unwrap();
    let payload = vec![0xAB; 5000];

    assert!(store.put(Kind::Kv, key(1), key(0), 16, &payload).unwrap());
    // NVM-3: second put of the same key writes nothing.
    assert!(!store.put(Kind::Kv, key(1), key(0), 16, &payload).unwrap());

    let rec = store.get(&key(1), Kind::Kv).unwrap();
    assert_eq!(rec.payload, payload);
    assert_eq!(rec.header.pred, key(0));
    assert_eq!(rec.header.token_count, 16);
    assert!(store.contains(&key(1), Kind::Kv));
    assert!(!store.contains(&key(1), Kind::Ssm));
}

#[test]
fn corrupt_payload_is_deleted_on_read() {
    let dir = tempfile::tempdir().unwrap();
    let store = BlockStore::open(cfg(dir.path())).unwrap();
    store
        .put(Kind::Kv, key(1), key(0), 16, &[1, 2, 3, 4])
        .unwrap();

    // Flip a payload byte on disk.
    let path = store.record_path(&key(1), Kind::Kv);
    let mut data = std::fs::read(&path).unwrap();
    data[HEADER_LEN] ^= 0xFF;
    std::fs::write(&path, &data).unwrap();

    assert!(store.get(&key(1), Kind::Kv).is_none(), "NVM-6");
    assert!(!path.exists(), "corrupt file must be deleted");
    assert!(!store.contains(&key(1), Kind::Kv));
}

#[test]
fn foreign_layout_is_deleted_on_read() {
    let dir = tempfile::tempdir().unwrap();
    let store = BlockStore::open(cfg(dir.path())).unwrap();
    store.put(Kind::Kv, key(1), key(0), 16, &[5; 64]).unwrap();

    let mut other = cfg(dir.path());
    other.layout_hash = [1; 32];
    let store2 = BlockStore::open(other).unwrap();
    assert!(store2.get(&key(1), Kind::Kv).is_none(), "NVM-7");
    assert!(!store2.contains(&key(1), Kind::Kv) || store.contains(&key(1), Kind::Kv));
}

#[test]
fn index_scan_rebuild_matches() {
    let dir = tempfile::tempdir().unwrap();
    {
        let store = BlockStore::open(cfg(dir.path())).unwrap();
        store.put(Kind::Kv, key(1), key(0), 16, &[1; 100]).unwrap();
        store.put(Kind::Tail, key(2), key(1), 4, &[2; 100]).unwrap();
        // Deliberately do NOT persist the index.
    }
    let store = BlockStore::open(cfg(dir.path())).unwrap();
    assert!(store.contains(&key(1), Kind::Kv));
    assert!(store.contains(&key(2), Kind::Tail));
    let rec = store.get(&key(2), Kind::Tail).unwrap();
    assert_eq!(rec.header.pred, key(1));
}

#[test]
fn index_file_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let store = BlockStore::open(cfg(dir.path())).unwrap();
        store.put(Kind::Kv, key(3), key(0), 16, &[3; 32]).unwrap();
        store.persist_index().unwrap();
    }
    let store = BlockStore::open(cfg(dir.path())).unwrap();
    assert!(store.contains(&key(3), Kind::Kv));
}

#[test]
fn tmp_files_removed_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join(hex(&[7u8; 8]));
    let shard = model_dir.join("ab");
    std::fs::create_dir_all(&shard).unwrap();
    let tmp = shard.join("abcd.tmp");
    std::fs::write(&tmp, b"half-written").unwrap();
    let _store = BlockStore::open(cfg(dir.path())).unwrap();
    assert!(!tmp.exists(), "NVM-5 startup cleanup");
}

#[test]
fn stats_report_entries_and_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let store = BlockStore::open(cfg(dir.path())).unwrap();
    store.put(Kind::Kv, key(1), key(0), 16, &[0; 5000]).unwrap();
    let st = store.stats();
    assert_eq!(st.entries, 1);
    assert_eq!(st.total_bytes, (HEADER_LEN + align_up(5000)) as u64);
    assert_eq!(st.written_today, st.total_bytes);
}
