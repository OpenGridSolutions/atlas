// SPDX-License-Identifier: AGPL-3.0-only

//! What decides where a request goes (docs/design/cluster-master.md §4).
//! Pure: method, path, headers and body in, a [`RouteKey`] out.
//!
//! Order of evidence:
//! 1. an id in the path (`/v1/responses/{id}`, `/convert/{id}`, …) —
//!    the object lives on the node named in the id;
//! 2. the session id the client sends back (`X-Atlas-Session`);
//! 3. an id in the body (`previous_response_id`, `conversation`);
//! 4. the start of the conversation (model + system prompt + first
//!    message) for clients that keep no session id, so follow-ups of one
//!    conversation meet the same node;
//! 5. nothing — any node will do.

use axum::http::{HeaderMap, Method};

use super::ident::node_of_id;

/// Session id header, request and response.
pub const SESSION_HEADER: &str = "x-atlas-session";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteKey {
    /// An id names the node that holds the object or session.
    Node(String),
    /// Hash of the conversation start.
    Conversation(u64),
    /// No affinity.
    Any,
}

/// Path prefixes whose next segment is an id issued by a node.
const ID_PATHS: [&str; 4] = [
    "/v1/responses/",
    "/v1/chat/completions/",
    "/v1/conversations/",
    "/convert/",
];

/// The id segment of an object path, if `path` is one.
fn path_id(path: &str) -> Option<&str> {
    ID_PATHS.iter().find_map(|p| {
        let rest = path.strip_prefix(p)?;
        let id = rest.split('/').next()?;
        (!id.is_empty()).then_some(id)
    })
}

/// Requests the master distributes: model work and everything addressed
/// to an object a node keeps. Health, metrics, admin and introspection
/// are always answered by the master itself.
pub fn is_routable(method: &Method, path: &str) -> bool {
    crate::switch::is_work_request(method, path)
        || path_id(path).is_some()
        || (method == Method::POST && path == "/v1/conversations")
}

/// Endpoints whose body is a conversation that grows turn by turn.
fn conversation_head(path: &str, v: &serde_json::Value) -> Option<String> {
    let model = v.get("model").and_then(|m| m.as_str()).unwrap_or("");
    let head = match path {
        "/v1/chat/completions" => {
            let msgs = v.get("messages")?.as_array()?;
            let first = msgs.first()?;
            let role = first.get("role").and_then(|r| r.as_str()).unwrap_or("");
            // A system/developer message alone is shared by many
            // conversations; the first real turn tells them apart.
            if matches!(role, "system" | "developer") {
                serde_json::json!([first, msgs.get(1)])
            } else {
                serde_json::json!([first])
            }
        }
        "/v1/messages" => {
            let first = v.get("messages")?.as_array()?.first()?;
            serde_json::json!([v.get("system"), first])
        }
        "/v1/responses" => {
            let input = v.get("input")?;
            let first = match input.as_array() {
                Some(items) => items.first()?.clone(),
                None => input.clone(),
            };
            serde_json::json!([v.get("instructions"), first])
        }
        "/v1/completions" => {
            let prompt = v.get("prompt")?.as_str()?;
            let end = prompt
                .char_indices()
                .nth(512)
                .map(|(i, _)| i)
                .unwrap_or(prompt.len());
            serde_json::json!([&prompt[..end]])
        }
        _ => return None,
    };
    Some(format!("{model}\n{head}"))
}

fn hash64(s: &str) -> u64 {
    let h = blake3::hash(s.as_bytes());
    u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// An id-valued body field: a bare string or `{"id": "..."}`.
fn body_id<'v>(v: &'v serde_json::Value, field: &str) -> Option<&'v str> {
    let f = v.get(field)?;
    f.as_str().or_else(|| f.get("id")?.as_str())
}

/// Derive the route key. `nodes` are all node names of the cluster, the
/// master included.
pub fn route_key(
    method: &Method,
    path: &str,
    headers: &HeaderMap,
    body: &[u8],
    nodes: &[&str],
) -> RouteKey {
    let named = |id: &str| node_of_id(id, nodes.iter().copied()).map(|n| RouteKey::Node(n.into()));
    if let Some(key) = path_id(path).and_then(named) {
        return key;
    }
    if let Some(key) = headers
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(named)
    {
        return key;
    }
    if method != Method::POST || body.is_empty() {
        return RouteKey::Any;
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(body) else {
        return RouteKey::Any; // multipart uploads and the like
    };
    for field in ["previous_response_id", "conversation"] {
        if let Some(key) = body_id(&v, field).and_then(named) {
            return key;
        }
    }
    match conversation_head(path, &v) {
        Some(head) => RouteKey::Conversation(hash64(&head)),
        None => RouteKey::Any,
    }
}

/// Stable tie-break between equally loaded nodes: rendezvous hashing, so
/// the same key prefers the same node as long as the node set is stable.
pub fn rendezvous_score(key: u64, node: &str) -> u64 {
    hash64(&format!("{key:016x}:{node}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODES: [&str; 2] = ["dgx1", "dgx002"];

    fn key(method: Method, path: &str, hdr: &[(&'static str, &str)], body: &str) -> RouteKey {
        let mut h = HeaderMap::new();
        for (k, v) in hdr {
            h.insert(*k, v.parse().unwrap());
        }
        route_key(&method, path, &h, body.as_bytes(), &NODES)
    }

    #[test]
    fn object_paths_follow_the_node_in_the_id() {
        for path in [
            "/v1/responses/resp_dgx002-abc",
            "/v1/responses/resp_dgx002-abc/input_items",
            "/v1/chat/completions/chatcmpl-dgx002-abc",
            "/v1/conversations/conv_dgx002-abc/items",
            "/convert/dgx002-0123abcd",
        ] {
            assert_eq!(
                key(Method::GET, path, &[], ""),
                RouteKey::Node("dgx002".into()),
                "{path}"
            );
        }
        // An id of no known node has no affinity.
        assert_eq!(
            key(Method::GET, "/v1/responses/resp_abc", &[], ""),
            RouteKey::Any
        );
    }

    #[test]
    fn the_session_header_beats_the_conversation_start() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(
            key(
                Method::POST,
                "/v1/chat/completions",
                &[(SESSION_HEADER, "sess_dgx002-77")],
                body
            ),
            RouteKey::Node("dgx002".into())
        );
    }

    #[test]
    fn body_ids_route_to_the_node_that_stored_the_object() {
        assert_eq!(
            key(
                Method::POST,
                "/v1/responses",
                &[],
                r#"{"model":"m","previous_response_id":"resp_dgx1-9","input":"x"}"#
            ),
            RouteKey::Node("dgx1".into())
        );
        assert_eq!(
            key(
                Method::POST,
                "/v1/responses",
                &[],
                r#"{"model":"m","conversation":{"id":"conv_dgx002-9"},"input":"x"}"#
            ),
            RouteKey::Node("dgx002".into())
        );
    }

    #[test]
    fn follow_ups_of_one_conversation_share_a_key() {
        let turn1 = r#"{"model":"m","messages":[{"role":"system","content":"S"},{"role":"user","content":"first"}]}"#;
        let turn2 = r#"{"model":"m","messages":[{"role":"system","content":"S"},{"role":"user","content":"first"},{"role":"assistant","content":"a"},{"role":"user","content":"second"}]}"#;
        let other = r#"{"model":"m","messages":[{"role":"system","content":"S"},{"role":"user","content":"another"}]}"#;
        let k1 = key(Method::POST, "/v1/chat/completions", &[], turn1);
        let k2 = key(Method::POST, "/v1/chat/completions", &[], turn2);
        let k3 = key(Method::POST, "/v1/chat/completions", &[], other);
        assert!(matches!(k1, RouteKey::Conversation(_)));
        assert_eq!(k1, k2);
        // Same system prompt, different first turn: a different conversation.
        assert_ne!(k1, k3);
    }

    #[test]
    fn anthropic_and_responses_bodies_have_a_conversation_start() {
        let m1 = r#"{"model":"m","system":"S","messages":[{"role":"user","content":"q"}]}"#;
        let m2 = r#"{"model":"m","system":"S","messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"},{"role":"user","content":"r"}]}"#;
        assert_eq!(
            key(Method::POST, "/v1/messages", &[], m1),
            key(Method::POST, "/v1/messages", &[], m2)
        );
        let r1 = r#"{"model":"m","instructions":"I","input":[{"role":"user","content":"q"}]}"#;
        assert!(matches!(
            key(Method::POST, "/v1/responses", &[], r1),
            RouteKey::Conversation(_)
        ));
    }

    #[test]
    fn requests_without_a_conversation_have_no_affinity() {
        assert_eq!(
            key(
                Method::POST,
                "/v1/embeddings",
                &[],
                r#"{"model":"e","input":["a"]}"#
            ),
            RouteKey::Any
        );
        assert_eq!(
            key(Method::POST, "/v1/ocr", &[], "--multipart--"),
            RouteKey::Any
        );
    }

    #[test]
    fn the_master_answers_health_and_admin_itself() {
        assert!(is_routable(&Method::POST, "/v1/chat/completions"));
        assert!(is_routable(&Method::GET, "/convert/dgx1-abc"));
        assert!(is_routable(&Method::DELETE, "/v1/responses/resp_dgx1-abc"));
        assert!(is_routable(&Method::POST, "/v1/conversations"));
        for p in [
            "/health",
            "/metrics",
            "/admin/models/switch",
            "/internal/state",
            "/v1/models",
        ] {
            assert!(!is_routable(&Method::GET, p), "{p}");
            assert!(!is_routable(&Method::POST, p), "{p}");
        }
    }

    #[test]
    fn rendezvous_scores_are_stable_and_node_specific() {
        assert_eq!(rendezvous_score(7, "dgx1"), rendezvous_score(7, "dgx1"));
        assert_ne!(rendezvous_score(7, "dgx1"), rendezvous_score(7, "dgx002"));
    }
}
