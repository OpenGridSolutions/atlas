// SPDX-License-Identifier: AGPL-3.0-only

//! Embedded SQLite event store (design doc §7): one file on NVMe,
//! queryable after the fact by request id, kind or time window.
//!
//! Tables: `events` (every anomaly, pushed or not), `snapshots`
//! (`/internal/state` + memory every 30 s and on urgent events),
//! `requests` (one row per finished HTTP request). Size is bounded by
//! deleting the oldest rows once the file exceeds the cap.

use std::path::Path;

use rusqlite::{Connection, params};

use super::{Event, RequestRecord};

pub trait EventStore: Send {
    fn insert_event(&mut self, ev: &Event, notified: bool);
    fn insert_request(&mut self, r: &RequestRecord);
    fn insert_snapshot(&mut self, trigger: &str, state: &serde_json::Value);
    /// Trim oldest rows until the stored data fits `max_bytes`.
    fn enforce_size(&mut self, max_bytes: u64);
    /// Delete the events of `kind` recorded before `before_ms`.
    fn expire(&mut self, kind: &str, before_ms: u64);
}

pub struct NoopStore;

impl EventStore for NoopStore {
    fn insert_event(&mut self, _ev: &Event, _notified: bool) {}
    fn insert_request(&mut self, _r: &RequestRecord) {}
    fn insert_snapshot(&mut self, _trigger: &str, _state: &serde_json::Value) {}
    fn enforce_size(&mut self, _max_bytes: u64) {}
    fn expire(&mut self, _kind: &str, _before_ms: u64) {}
}

pub struct SqliteStore {
    conn: Connection,
}

/// Value of `PRAGMA auto_vacuum` for the incremental mode.
const AUTO_VACUUM_INCREMENTAL: u64 = 2;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts_ms INTEGER NOT NULL,
    priority INTEGER NOT NULL,
    kind TEXT NOT NULL,
    model TEXT,
    request_id TEXT,
    message TEXT NOT NULL,
    detail TEXT,
    notified INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts_ms);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind, ts_ms);
CREATE INDEX IF NOT EXISTS events_rid ON events(request_id);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY,
    ts_ms INTEGER NOT NULL,
    trigger TEXT NOT NULL,
    state TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS snapshots_ts ON snapshots(ts_ms);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    ts_ms INTEGER NOT NULL,
    request_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    status INTEGER NOT NULL,
    elapsed_ms INTEGER NOT NULL,
    model TEXT
);
CREATE INDEX IF NOT EXISTS requests_ts ON requests(ts_ms);
CREATE INDEX IF NOT EXISTS requests_rid ON requests(request_id);
";

impl SqliteStore {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        // `auto_vacuum` only takes effect on a file that has no header yet,
        // and switching to WAL already writes one: it has to come first.
        conn.execute_batch("PRAGMA auto_vacuum=INCREMENTAL;")?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        conn.execute_batch(SCHEMA)?;
        let store = Self { conn };
        store.migrate_node_column()?;
        store.migrate_auto_vacuum()?;
        Ok(store)
    }

    /// Stores created before events carried their node get the column.
    fn migrate_node_column(&self) -> anyhow::Result<()> {
        let has = self
            .conn
            .prepare("SELECT 1 FROM pragma_table_info('events') WHERE name = 'node'")?
            .exists([])?;
        if !has {
            self.conn
                .execute_batch("ALTER TABLE events ADD COLUMN node TEXT;")?;
        }
        Ok(())
    }

    /// Files written before the pragma order was fixed have `auto_vacuum`
    /// off: deleted rows never shrank them. Rebuild such a file once.
    fn migrate_auto_vacuum(&self) -> anyhow::Result<()> {
        if self.pragma("PRAGMA auto_vacuum") == AUTO_VACUUM_INCREMENTAL {
            return Ok(());
        }
        self.conn
            .execute_batch("PRAGMA auto_vacuum=INCREMENTAL; VACUUM;")?;
        self.run_to_end("PRAGMA wal_checkpoint(TRUNCATE)");
        Ok(())
    }

    fn pragma(&self, pragma: &str) -> u64 {
        self.conn
            .query_row(pragma, [], |r| r.get::<_, i64>(0))
            .unwrap_or(0)
            .max(0) as u64
    }

    /// Step a statement through all of its rows (`incremental_vacuum`
    /// frees one page per step).
    fn run_to_end(&self, sql: &str) {
        let Ok(mut stmt) = self.conn.prepare(sql) else {
            return;
        };
        let Ok(mut rows) = stmt.query([]) else {
            return;
        };
        while let Ok(Some(_)) = rows.next() {}
    }

    #[cfg(test)]
    pub fn in_memory() -> anyhow::Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(SCHEMA)?;
        let store = Self { conn };
        store.migrate_node_column()?;
        Ok(store)
    }

    pub fn file_bytes(&self) -> u64 {
        self.pragma("PRAGMA page_count") * self.pragma("PRAGMA page_size")
    }

    /// Bytes held by rows and indexes: the file without its free pages.
    /// Deleting rows lowers this at once; the file only follows when the
    /// free pages are handed back.
    pub fn live_bytes(&self) -> u64 {
        let pages = self
            .pragma("PRAGMA page_count")
            .saturating_sub(self.pragma("PRAGMA freelist_count"));
        pages * self.pragma("PRAGMA page_size")
    }

    pub fn count(&self, table: &str) -> u64 {
        self.conn
            .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap_or(0)
            .max(0) as u64
    }

    /// Delete the oldest fifth of every table.
    fn trim(&mut self) {
        for table in ["events", "snapshots", "requests"] {
            let n = self.count(table);
            if n == 0 {
                continue;
            }
            let drop = (n / 5).max(1);
            let _ = self.conn.execute(
                &format!(
                    "DELETE FROM {table} WHERE id IN (SELECT id FROM {table} ORDER BY id ASC LIMIT ?1)"
                ),
                params![drop as i64],
            );
        }
    }
}

impl EventStore for SqliteStore {
    fn insert_event(&mut self, ev: &Event, notified: bool) {
        let detail = if ev.detail.is_null() {
            None
        } else {
            Some(ev.detail.to_string())
        };
        if let Err(e) = self.conn.execute(
            "INSERT INTO events (ts_ms, priority, kind, model, request_id, message, detail, notified, node) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                ev.ts_ms as i64,
                ev.priority as i64,
                ev.kind,
                ev.model,
                ev.request_id,
                ev.message,
                detail,
                notified as i64,
                ev.node
            ],
        ) {
            tracing::warn!(target: "observe", "event store insert failed: {e}");
        }
    }

    fn insert_request(&mut self, r: &RequestRecord) {
        let _ = self.conn.execute(
            "INSERT INTO requests (ts_ms, request_id, endpoint, status, elapsed_ms, model) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                r.ts_ms as i64,
                r.request_id,
                r.endpoint,
                r.status as i64,
                r.elapsed_ms as i64,
                r.model
            ],
        );
    }

    fn insert_snapshot(&mut self, trigger: &str, state: &serde_json::Value) {
        let _ = self.conn.execute(
            "INSERT INTO snapshots (ts_ms, trigger, state) VALUES (?1, ?2, ?3)",
            params![super::now_ms() as i64, trigger, state.to_string()],
        );
    }

    fn enforce_size(&mut self, max_bytes: u64) {
        let mut guard = 0;
        while self.live_bytes() > max_bytes && guard < 8 {
            self.trim();
            guard += 1;
        }
        if guard > 0 {
            self.run_to_end("PRAGMA incremental_vacuum");
        }
    }

    fn expire(&mut self, kind: &str, before_ms: u64) {
        let _ = self.conn.execute(
            "DELETE FROM events WHERE kind = ?1 AND ts_ms < ?2",
            params![kind, before_ms as i64],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_trim() {
        let mut s = SqliteStore::in_memory().unwrap();
        for i in 0..50 {
            let ev = Event::new(3, "kv_tier", format!("event {i}"))
                .model("m")
                .request_id(format!("r{i}"))
                .detail(serde_json::json!({"i": i}));
            s.insert_event(&ev, i % 2 == 0);
            s.insert_request(&RequestRecord {
                ts_ms: 1,
                request_id: format!("r{i}"),
                endpoint: "/convert".into(),
                status: if i % 10 == 0 { 503 } else { 200 },
                elapsed_ms: 12,
                model: None,
            });
        }
        s.insert_snapshot("periodic", &serde_json::json!({"ok": true}));
        assert_eq!(s.count("events"), 50);
        assert_eq!(s.count("requests"), 50);
        assert_eq!(s.count("snapshots"), 1);
        let notified: i64 = s
            .conn
            .query_row("SELECT COUNT(*) FROM events WHERE notified = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(notified, 25);
        let by_rid: String = s
            .conn
            .query_row(
                "SELECT message FROM events WHERE request_id = 'r7'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(by_rid, "event 7");
        s.trim();
        assert_eq!(s.count("events"), 40);
        assert_eq!(s.count("requests"), 40);
        assert_eq!(s.count("snapshots"), 0, "1/5 of 1 rounds up to 1");
        // A cap below the current size trims repeatedly but terminates.
        s.enforce_size(1);
        assert!(s.count("events") < 40);
    }

    #[test]
    fn expire_drops_only_old_events_of_the_kind() {
        let mut s = SqliteStore::in_memory().unwrap();
        let at = |kind: &str, ts_ms: u64| {
            let mut ev = Event::new(2, kind, "m").detail(serde_json::json!({"avail_gb": 7.2}));
            ev.ts_ms = ts_ms;
            ev
        };
        s.insert_event(&at("host_memory", 1_000), false);
        s.insert_event(&at("host_memory", 5_000), false);
        s.insert_event(&at("cuda_error", 1_000), true);
        s.expire("host_memory", 5_000);
        let left: Vec<(String, i64, String)> = s
            .conn
            .prepare("SELECT kind, ts_ms, detail FROM events ORDER BY id")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(left.len(), 2);
        assert_eq!(left[0].0, "host_memory");
        assert_eq!(left[0].1, 5_000, "the row at the cutoff stays");
        assert!(left[0].2.contains("avail_gb"), "measured values are kept");
        assert_eq!(left[1].0, "cuda_error", "other kinds are never expired");
    }

    const MIB: u64 = 1 << 20;

    fn fill_snapshots(s: &mut SqliteStore, n: usize) {
        let blob = serde_json::json!({ "pad": "x".repeat(16 * 1024) });
        for _ in 0..n {
            s.insert_snapshot("periodic", &blob);
        }
    }

    #[test]
    fn file_shrinks_after_trim_and_keeps_new_rows() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = SqliteStore::open(&dir.path().join("events.db")).unwrap();
        assert_eq!(s.pragma("PRAGMA auto_vacuum"), AUTO_VACUUM_INCREMENTAL);
        fill_snapshots(&mut s, 400);
        assert!(s.file_bytes() > 4 * MIB);
        s.enforce_size(4 * MIB);
        assert!(s.file_bytes() <= 4 * MIB, "free pages are handed back");
        let kept = s.count("snapshots");
        assert!(kept > 0 && kept < 400);
        // The next size check must leave what fits alone.
        s.insert_event(&Event::new(3, "host_memory", "low"), true);
        s.enforce_size(4 * MIB);
        assert_eq!(s.count("events"), 1);
        assert_eq!(s.count("snapshots"), kept);
    }

    /// A file from before the pragma-order fix: `auto_vacuum` off, grown
    /// past the cap and emptied by the size check without ever shrinking.
    #[test]
    fn file_without_auto_vacuum_is_rebuilt_and_stops_losing_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA auto_vacuum=INCREMENTAL;")
                .unwrap();
            conn.execute_batch(SCHEMA).unwrap();
            let mut old = SqliteStore { conn };
            assert_eq!(old.pragma("PRAGMA auto_vacuum"), 0);
            fill_snapshots(&mut old, 400);
            old.conn.execute("DELETE FROM snapshots", []).unwrap();
            assert!(
                old.file_bytes() > 4 * MIB,
                "deleting rows left the file large"
            );
        }
        let mut s = SqliteStore::open(&path).unwrap();
        assert_eq!(s.pragma("PRAGMA auto_vacuum"), AUTO_VACUUM_INCREMENTAL);
        assert!(s.file_bytes() < MIB);
        assert!(std::fs::metadata(&path).unwrap().len() < MIB);
        s.insert_event(&Event::new(3, "host_memory", "low"), true);
        s.enforce_size(4 * MIB);
        assert_eq!(s.count("events"), 1);
    }
}
