// SPDX-License-Identifier: AGPL-3.0-only

//! Pure-function tests for the request middleware: the bearer gate
//! (AUTH-1), the loopback rule
//! behind `--trust-proxy-headers` (AUTH-4) and the swap gate.
//! Catalogue: T-SEC-05, T-SEC-09.

use axum::http::{HeaderMap, HeaderValue, StatusCode};

use super::middleware::{bearer_rejection, is_loopback_bind, needs_auth};
use crate::auth::AuthConfig;

fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in pairs {
        h.insert(*k, HeaderValue::from_str(v).unwrap());
    }
    h
}

/// T-SEC-05: `--trust-proxy-headers` + non-loopback bind must refuse to
/// start — this is the predicate `serve()` bails on.
#[test]
fn trust_proxy_headers_requires_a_loopback_bind() {
    for ok in ["127.0.0.1", "localhost", "::1"] {
        assert!(is_loopback_bind(ok), "{ok}");
    }
    for bad in ["0.0.0.0", "10.0.0.5", "::", "192.168.1.2", ""] {
        assert!(!is_loopback_bind(bad), "{bad}");
    }
}

/// T-SEC-09: introspection and admin surfaces sit behind the bearer gate;
/// the scrape/liveness endpoints stay open.
#[test]
fn introspection_and_admin_paths_need_auth() {
    for p in [
        "/v1/chat/completions",
        "/v1/atlas/session/state",
        "/internal/state",
        "/admin/models",
        "/admin/models/unload",
        "/tokenize",
        "/detokenize",
        "/convert",
        "/convert/abc123",
    ] {
        assert!(needs_auth(p), "{p}");
    }
    for p in ["/health", "/health/live", "/metrics"] {
        assert!(!needs_auth(p), "{p}");
    }
}

#[test]
fn bearer_gate_distinguishes_missing_and_invalid() {
    let cfg = AuthConfig::from_inline("sk-atlas-test-token-0123456789").unwrap();
    let (s, code, _) = bearer_rejection(&cfg, &HeaderMap::new()).unwrap();
    assert_eq!((s, code), (StatusCode::UNAUTHORIZED, "missing_api_key"));
    let (s, code, _) =
        bearer_rejection(&cfg, &headers(&[("authorization", "Bearer wrong")])).unwrap();
    assert_eq!((s, code), (StatusCode::UNAUTHORIZED, "invalid_api_key"));
    assert!(
        bearer_rejection(
            &cfg,
            &headers(&[("authorization", "Bearer sk-atlas-test-token-0123456789")])
        )
        .is_none()
    );
    // Whitespace around the token is tolerated.
    assert!(
        bearer_rejection(
            &cfg,
            &headers(&[("authorization", "Bearer  sk-atlas-test-token-0123456789 ")])
        )
        .is_none()
    );
    // Any other scheme counts as absent, not as invalid.
    let (_, code, _) = bearer_rejection(&cfg, &headers(&[("authorization", "Basic abc")])).unwrap();
    assert_eq!(code, "missing_api_key");
    // Datalab clients (/convert) carry the token as X-API-Key.
    assert!(
        bearer_rejection(
            &cfg,
            &headers(&[("x-api-key", "sk-atlas-test-token-0123456789")])
        )
        .is_none()
    );
    let (_, code, _) = bearer_rejection(&cfg, &headers(&[("x-api-key", "wrong")])).unwrap();
    assert_eq!(code, "invalid_api_key");
}
