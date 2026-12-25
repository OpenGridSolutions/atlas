// SPDX-License-Identifier: AGPL-3.0-only

//! Client sessions of this node (docs/design/cluster-master.md §3).
//!
//! The node that serves a conversation issues its session id
//! (`sess_<node>-<uuid>`) and answers every chat-type request with it in
//! `X-Atlas-Session`. A client that sends the id back is recognised by
//! the master and reaches this node again, where the conversation's
//! cache lies. With `X-Atlas-Session-Retention-H` the client says how
//! long that cache is to be kept after the last use; the value stays
//! with the session until the client sends another.
//!
//! The record of a session (id, model, last use, retention) is kept in
//! SQLite next to the NVMe store, so both survive a restart and a model
//! switch. What a session's cache consists of is not recorded: the store
//! is addressed by content, the request's own prompt names the chain.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use rusqlite::{Connection, OptionalExtension, params};

use crate::cluster::route::SESSION_HEADER;
use crate::main_modules::AppState;

/// Request header: hours to keep the session's cache after its last use.
pub const RETENTION_HEADER: &str = "x-atlas-session-retention-h";
/// Prefix of a session id; the node name follows.
pub const SESSION_PREFIX: &str = "sess_";

tokio::task_local! {
    /// Retention of the session the current request belongs to.
    static RETENTION: Option<Duration>;
}

/// Cache lifetime the session of the request being handled asked for.
/// `None`: no session context, or the session wants the default.
pub fn current_retention() -> Option<Duration> {
    RETENTION.try_with(|r| *r).ok().flatten()
}

/// Retention of a request whose result is never continued (an OCR page):
/// nothing of it is kept — no prefix-cache entry, no state points while it
/// decodes, no record on the NVMe store.
pub const KEEP_NOTHING: Duration = Duration::ZERO;

/// The image digests that key a request's cache chain. A request that
/// keeps nothing gets none: a chain with an image run and no digest for it
/// is uncacheable (`BlockKeyChain::new`), which is the one switch every
/// cache, state-point and persist path already honours. Requests without
/// images are not affected.
pub fn chain_digests(
    images: &[(Vec<f32>, usize, usize)],
    retention: Option<Duration>,
) -> Vec<spark_runtime::block_keys::MediaDigest> {
    if retention == Some(KEEP_NOTHING) {
        return Vec::new();
    }
    crate::api::inference_impl::media_digests_of(images)
}

/// Requests that belong to a conversation and get a session id.
pub fn is_session_request(method: &Method, path: &str) -> bool {
    method == Method::POST
        && matches!(
            path,
            "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages"
        )
}

/// The session a request was assigned to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub id: String,
    /// The id was issued by this call (none sent, unknown, expired or
    /// from another node).
    pub issued: bool,
    /// Retention of the session, when the client ever asked for one.
    pub retention: Option<Duration>,
}

pub struct SessionStore {
    conn: parking_lot::Mutex<Connection>,
    node: String,
    default_retention: Duration,
    last_purge: parking_lot::Mutex<u64>,
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    model TEXT,
    created INTEGER NOT NULL,
    last_use INTEGER NOT NULL,
    retention_s INTEGER
);
CREATE INDEX IF NOT EXISTS sessions_last_use ON sessions(last_use);
";

/// Seconds between two sweeps of expired session records.
const PURGE_EVERY_SECS: u64 = 600;

impl SessionStore {
    /// `path` = `None`: records live in memory only (a node without the
    /// NVMe store keeps no cache across a restart either).
    pub fn open(
        path: Option<&Path>,
        node: &str,
        default_retention: Duration,
    ) -> anyhow::Result<Self> {
        let conn = match path {
            Some(p) => {
                let conn = Connection::open(p)?;
                conn.pragma_update(None, "journal_mode", "WAL")?;
                conn.pragma_update(None, "synchronous", "NORMAL")?;
                conn
            }
            None => Connection::open_in_memory()?,
        };
        conn.execute_batch(SCHEMA)?;
        Ok(Self {
            conn: parking_lot::Mutex::new(conn),
            node: node.to_string(),
            default_retention,
            last_purge: parking_lot::Mutex::new(0),
        })
    }

    /// Assign a request to its session: the one the client named when it
    /// is this node's, known and within its retention; a new one
    /// otherwise. `asked` is the retention of this request's header.
    pub fn resolve(
        &self,
        sent: Option<&str>,
        asked: Option<Duration>,
        model: Option<&str>,
        now: u64,
    ) -> anyhow::Result<Resolved> {
        let conn = self.conn.lock();
        let own = sent.filter(|id| {
            id.strip_prefix(SESSION_PREFIX)
                .and_then(|rest| rest.strip_prefix(self.node.as_str()))
                .is_some_and(|rest| rest.starts_with('-'))
        });
        if let Some(id) = own {
            let row: Option<(u64, Option<u64>)> = conn
                .query_row(
                    "SELECT last_use, retention_s FROM sessions WHERE id = ?1",
                    params![id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            if let Some((last_use, stored)) = row {
                let stored = stored.map(Duration::from_secs);
                let lifetime = stored.unwrap_or(self.default_retention);
                if now <= last_use.saturating_add(lifetime.as_secs()) {
                    let retention = asked.or(stored);
                    conn.execute(
                        "UPDATE sessions SET last_use = ?2, retention_s = ?3, \
                         model = COALESCE(?4, model) WHERE id = ?1",
                        params![id, now, retention.map(|d| d.as_secs()), model],
                    )?;
                    return Ok(Resolved {
                        id: id.to_string(),
                        issued: false,
                        retention,
                    });
                }
            }
        }
        let id = format!(
            "{SESSION_PREFIX}{}",
            crate::cluster::ident::tag_with(&self.node, &crate::openai::uuid_v4())
        );
        conn.execute(
            "INSERT INTO sessions (id, model, created, last_use, retention_s) \
             VALUES (?1, ?2, ?3, ?3, ?4)",
            params![id, model, now, asked.map(|d| d.as_secs())],
        )?;
        self.purge_if_due(&conn, now);
        Ok(Resolved {
            id,
            issued: true,
            retention: asked,
        })
    }

    fn purge_if_due(&self, conn: &Connection, now: u64) {
        let mut last = self.last_purge.lock();
        if now.saturating_sub(*last) < PURGE_EVERY_SECS {
            return;
        }
        *last = now;
        if let Err(e) = conn.execute(
            "DELETE FROM sessions WHERE last_use + COALESCE(retention_s, ?2) < ?1",
            params![now, self.default_retention.as_secs()],
        ) {
            tracing::warn!("session store: purge failed: {e}");
        }
    }

    /// Number of stored session records (for `/internal/state`).
    pub fn count(&self) -> u64 {
        self.conn
            .lock()
            .query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0))
            .unwrap_or(0)
    }
}

/// Parse `X-Atlas-Session-Retention-H`: whole hours, 1 ..= `max_hours`.
pub fn parse_retention(headers: &HeaderMap, max_hours: u64) -> Result<Option<Duration>, String> {
    let Some(raw) = headers.get(RETENTION_HEADER) else {
        return Ok(None);
    };
    let hours = raw
        .to_str()
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .ok_or_else(|| format!("{RETENTION_HEADER} must be a whole number of hours"))?;
    if hours == 0 || hours > max_hours {
        return Err(format!(
            "{RETENTION_HEADER} must be between 1 and {max_hours} (hours), got {hours}"
        ));
    }
    Ok(Some(Duration::from_secs(hours * 3600)))
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Every chat-type request runs inside its session: the id goes out in
/// the response header, the retention travels with the request into the
/// cache. One place for the OpenAI, Responses and Anthropic surfaces.
pub(crate) async fn session_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if !is_session_request(req.method(), req.uri().path()) {
        return next.run(req).await;
    }
    let asked = match parse_retention(req.headers(), state.serve_args.session_retention_max_hours) {
        Ok(a) => a,
        Err(msg) => {
            return crate::api::compact::openai_error_response(StatusCode::BAD_REQUEST, msg);
        }
    };
    let sent = req
        .headers()
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let model = crate::api::switch::loaded_model(&state);
    let store = Arc::clone(&state.sessions);
    let resolved = tokio::task::spawn_blocking(move || {
        store.resolve(sent.as_deref(), asked, model.as_deref(), now_secs())
    })
    .await;
    let resolved = match resolved {
        Ok(Ok(r)) => r,
        // A broken session store must not cost the request: it is served
        // without a session (default cache lifetime, no id).
        Ok(Err(e)) => {
            tracing::error!("session store: {e:#}");
            return RETENTION.scope(asked, next.run(req)).await;
        }
        Err(e) => {
            tracing::error!("session store task: {e}");
            return RETENTION.scope(asked, next.run(req)).await;
        }
    };
    let mut resp = RETENTION.scope(resolved.retention, next.run(req)).await;
    if let Ok(v) = HeaderValue::from_str(&resolved.id) {
        resp.headers_mut().insert(SESSION_HEADER, v);
    }
    resp
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
