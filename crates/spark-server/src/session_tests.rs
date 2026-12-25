// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

const DAY: Duration = Duration::from_secs(86_400);

fn store() -> SessionStore {
    SessionStore::open(None, "dgx002", DAY).unwrap()
}

#[test]
fn a_new_session_carries_the_nodes_name() {
    let s = store();
    let r = s.resolve(None, None, Some("m"), 1_000).unwrap();
    assert!(r.issued);
    assert!(r.id.starts_with("sess_dgx002-"), "{}", r.id);
    assert_eq!(
        crate::cluster::ident::node_of_id(&r.id, ["dgx1", "dgx002"]),
        Some("dgx002")
    );
    assert_eq!(r.retention, None);
}

#[test]
fn a_known_session_is_kept_and_its_use_extends_it() {
    let s = store();
    let id = s.resolve(None, None, None, 1_000).unwrap().id;
    // 23 h later: still inside the default 24 h, counted from last use.
    let t1 = 1_000 + 23 * 3600;
    let r = s.resolve(Some(&id), None, None, t1).unwrap();
    assert_eq!((r.id.as_str(), r.issued), (id.as_str(), false));
    // Another 23 h: only alive because the use above moved the deadline.
    let r = s.resolve(Some(&id), None, None, t1 + 23 * 3600).unwrap();
    assert!(!r.issued);
}

#[test]
fn an_expired_or_unknown_session_gets_a_new_id() {
    let s = store();
    let id = s.resolve(None, None, None, 1_000).unwrap().id;
    let r = s.resolve(Some(&id), None, None, 1_000 + 25 * 3600).unwrap();
    assert!(r.issued);
    assert_ne!(r.id, id);
    let r = s
        .resolve(Some("sess_dgx002-never-issued"), None, None, 5)
        .unwrap();
    assert!(r.issued);
    // Not an id at all.
    assert!(s.resolve(Some("garbage"), None, None, 5).unwrap().issued);
}

#[test]
fn a_session_of_another_node_is_not_adopted() {
    let s = store();
    // Reached this node because its own was gone: a new session here.
    let r = s.resolve(Some("sess_dgx003-1234"), None, None, 5).unwrap();
    assert!(r.issued);
    assert!(r.id.starts_with("sess_dgx002-"));
    // A node whose name merely starts with this node's name.
    let r = s.resolve(Some("sess_dgx0021-1234"), None, None, 5).unwrap();
    assert!(r.issued);
}

#[test]
fn the_retention_stays_with_the_session_until_the_client_changes_it() {
    let s = store();
    let week = Duration::from_secs(7 * 86_400);
    let r = s.resolve(None, Some(week), None, 1_000).unwrap();
    assert_eq!(r.retention, Some(week));
    // Three days later, without the header: still the week.
    let t = 1_000 + 3 * 86_400;
    let r2 = s.resolve(Some(&r.id), None, None, t).unwrap();
    assert!(!r2.issued);
    assert_eq!(r2.retention, Some(week));
    // The client shortens it to an hour; two hours later it is gone.
    let hour = Duration::from_secs(3600);
    let r3 = s.resolve(Some(&r.id), Some(hour), None, t).unwrap();
    assert_eq!(r3.retention, Some(hour));
    assert!(s.resolve(Some(&r.id), None, None, t + 7200).unwrap().issued);
}

#[test]
fn sessions_survive_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sessions.sqlite");
    let id = {
        let s = SessionStore::open(Some(&path), "dgx002", DAY).unwrap();
        s.resolve(
            None,
            Some(Duration::from_secs(3 * 86_400)),
            Some("m"),
            1_000,
        )
        .unwrap()
        .id
    };
    let s = SessionStore::open(Some(&path), "dgx002", DAY).unwrap();
    let r = s
        .resolve(Some(&id), None, Some("other-model"), 1_000 + 2 * 86_400)
        .unwrap();
    assert!(
        !r.issued,
        "known after the restart, and after a model switch"
    );
    assert_eq!(r.retention, Some(Duration::from_secs(3 * 86_400)));
}

#[test]
fn expired_records_are_swept() {
    let s = store();
    let old = s.resolve(None, None, None, 1_000).unwrap().id;
    let kept = s
        .resolve(None, Some(Duration::from_secs(30 * 86_400)), None, 1_000)
        .unwrap()
        .id;
    assert_eq!(s.count(), 2);
    // The next new session, two days on, triggers the sweep.
    s.resolve(None, None, None, 1_000 + 2 * 86_400).unwrap();
    assert_eq!(s.count(), 2, "the default-lifetime record is gone");
    assert!(
        s.resolve(Some(&old), None, None, 1_000 + 2 * 86_400)
            .unwrap()
            .issued
    );
    assert!(
        !s.resolve(Some(&kept), None, None, 1_000 + 2 * 86_400)
            .unwrap()
            .issued
    );
}

#[test]
fn the_retention_header_is_checked() {
    let h = |v: &str| {
        let mut m = HeaderMap::new();
        m.insert(RETENTION_HEADER, v.parse().unwrap());
        m
    };
    assert_eq!(parse_retention(&HeaderMap::new(), 720), Ok(None));
    assert_eq!(
        parse_retention(&h("48"), 720),
        Ok(Some(Duration::from_secs(48 * 3600)))
    );
    for bad in ["0", "721", "-1", "1.5", "soon"] {
        let err = parse_retention(&h(bad), 720).unwrap_err();
        assert!(err.contains(RETENTION_HEADER), "{bad}: {err}");
    }
}

#[test]
fn only_conversation_requests_get_a_session() {
    assert!(is_session_request(&Method::POST, "/v1/chat/completions"));
    assert!(is_session_request(&Method::POST, "/v1/messages"));
    assert!(is_session_request(&Method::POST, "/v1/responses"));
    assert!(!is_session_request(&Method::POST, "/v1/embeddings"));
    assert!(!is_session_request(&Method::POST, "/convert"));
    assert!(!is_session_request(&Method::GET, "/v1/chat/completions"));
}

#[tokio::test]
async fn the_retention_is_visible_inside_the_request_only() {
    assert_eq!(current_retention(), None);
    let seen = RETENTION
        .scope(Some(DAY), async { current_retention() })
        .await;
    assert_eq!(seen, Some(DAY));
    assert_eq!(current_retention(), None);
}

/// One image run of `pads` placeholder tokens between two text tokens.
fn page_chain(digests: &[spark_runtime::block_keys::MediaDigest]) -> bool {
    const PAD: u32 = 7;
    let mut prompt = vec![1u32];
    prompt.extend(std::iter::repeat_n(PAD, 40));
    prompt.push(2);
    let seed = spark_runtime::block_keys::BlockKey([0u8; 16]);
    spark_runtime::block_keys::BlockKeyChain::new(seed, 16, &prompt, PAD, digests).is_cacheable()
}

#[test]
fn a_page_that_keeps_nothing_gets_an_uncacheable_chain() {
    let images = vec![(vec![0.5f32; 64], 4usize, 4usize)];
    let kept = chain_digests(&images, None);
    assert_eq!(kept.len(), 1);
    assert!(page_chain(&kept), "a session's image is cached");
    let day = Some(Duration::from_secs(24 * 3600));
    assert_eq!(chain_digests(&images, day), kept);

    let none = chain_digests(&images, Some(KEEP_NOTHING));
    assert!(none.is_empty());
    assert!(
        !page_chain(&none),
        "nothing of the page may be cached or stored"
    );
}
