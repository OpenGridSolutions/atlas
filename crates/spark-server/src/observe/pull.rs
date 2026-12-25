// SPDX-License-Identifier: AGPL-3.0-only

//! Reading events back out of the store, for the cluster master
//! (docs/design/cluster-master.md §6): a worker sends no notifications;
//! the master asks it for everything after the last id it has seen and
//! pushes that under the worker's name. Because the store is a file, an
//! event written just before the worker's process ended is still there
//! after the restart.
//!
//! A separate read-only connection per call — the observer thread owns
//! the writing one, and WAL lets a reader run beside it.

use std::path::Path;

use rusqlite::{Connection, OpenFlags, params};

/// One stored event with its id (the cursor).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StoredEvent {
    pub id: i64,
    pub ts_ms: u64,
    pub priority: u8,
    pub kind: String,
    pub model: Option<String>,
    pub request_id: Option<String>,
    pub message: String,
}

/// Events with `id > after`, oldest first, at most `limit`, at or above
/// `min_priority`. Blocking — call from `spawn_blocking`.
pub fn events_after(
    db: &Path,
    after: i64,
    min_priority: u8,
    limit: usize,
) -> anyhow::Result<Vec<StoredEvent>> {
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let mut stmt = conn.prepare(
        "SELECT id, ts_ms, priority, kind, model, request_id, message FROM events \
         WHERE id > ?1 AND priority >= ?2 ORDER BY id ASC LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![after, min_priority as i64, limit as i64], |r| {
        Ok(StoredEvent {
            id: r.get(0)?,
            ts_ms: r.get::<_, i64>(1)?.max(0) as u64,
            priority: r.get::<_, i64>(2)?.clamp(1, 5) as u8,
            kind: r.get(3)?,
            model: r.get(4)?,
            request_id: r.get(5)?,
            message: r.get(6)?,
        })
    })?;
    Ok(rows.collect::<Result<Vec<_>, _>>()?)
}

/// Highest event id in the store (0 when empty) — where a master that
/// meets a worker for the first time starts, so it does not push history.
pub fn last_event_id(db: &Path) -> anyhow::Result<i64> {
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    Ok(conn.query_row("SELECT COALESCE(MAX(id), 0) FROM events", [], |r| r.get(0))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::Event;
    use crate::observe::store::{EventStore, SqliteStore};

    #[test]
    fn events_come_back_after_the_cursor_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("events.db");
        let mut store = SqliteStore::open(&db).unwrap();
        store.insert_event(&Event::new(5, "cuda_error", "one").model("m"), false);
        store.insert_event(&Event::new(1, "host_memory", "quiet"), false);
        store.insert_event(&Event::new(4, "request_failed", "three"), false);

        assert_eq!(last_event_id(&db).unwrap(), 3);
        let all = events_after(&db, 0, 3, 100).unwrap();
        assert_eq!(
            all.iter().map(|e| e.message.as_str()).collect::<Vec<_>>(),
            ["one", "three"],
            "priority 1 stays on the worker"
        );
        assert_eq!(all[0].model.as_deref(), Some("m"));
        let rest = events_after(&db, all[0].id, 3, 100).unwrap();
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].kind, "request_failed");
        assert!(events_after(&db, 3, 1, 100).unwrap().is_empty());
        assert_eq!(events_after(&db, 0, 1, 2).unwrap().len(), 2);
    }

    #[test]
    fn an_event_written_before_a_restart_is_still_collectable() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("events.db");
        {
            let mut store = SqliteStore::open(&db).unwrap();
            store.insert_event(&Event::new(5, "scheduler_stall", "last words"), false);
        } // process ends
        let _reopened = SqliteStore::open(&db).unwrap();
        let got = events_after(&db, 0, 3, 10).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].message, "last words");
    }

    #[test]
    fn a_store_from_before_the_node_column_is_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("old.db");
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute_batch(
                "CREATE TABLE events (id INTEGER PRIMARY KEY, ts_ms INTEGER NOT NULL, \
                 priority INTEGER NOT NULL, kind TEXT NOT NULL, model TEXT, request_id TEXT, \
                 message TEXT NOT NULL, detail TEXT, notified INTEGER NOT NULL);",
            )
            .unwrap();
        }
        let mut store = SqliteStore::open(&db).unwrap();
        store.insert_event(&Event::new(4, "k", "after migration").node("dgx002"), false);
        assert_eq!(
            events_after(&db, 0, 1, 10).unwrap()[0].message,
            "after migration"
        );
    }
}
