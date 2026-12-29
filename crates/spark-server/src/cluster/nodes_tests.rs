// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn table() -> NodeTable {
    let t = NodeTable::new(
        "dgx1",
        &[
            Peer {
                name: "dgx002".into(),
                url: "http://10.0.0.2:11434".into(),
            },
            Peer {
                name: "dgx003".into(),
                url: "http://10.0.0.3:11434".into(),
            },
        ],
    );
    for n in ["dgx002", "dgx003"] {
        t.set_status(
            n,
            PeerStatus {
                reachable: true,
                serving: true,
                model: Some("m".into()),
                sidecar: None,
                condition: Some("ready".into()),
                last_error: None,
            },
        );
    }
    t
}

const IDLE: LocalLoad = LocalLoad {
    serving: true,
    inflight: 0,
};

fn name(t: &NodeTable, target: Option<Target>) -> Option<String> {
    target.map(|x| x.name(t.local_name()).to_string())
}

#[test]
fn an_id_goes_to_its_node_whatever_the_load() {
    let t = table();
    let p = t.peer("dgx002").unwrap();
    let _busy: Vec<_> = (0..5).map(|_| NodeTable::enter(p)).collect();
    let got = t.pick(&RouteKey::Node("dgx002".into()), IDLE, &[]);
    assert_eq!(name(&t, got).as_deref(), Some("dgx002"));
    let got = t.pick(&RouteKey::Node("dgx1".into()), IDLE, &[]);
    assert_eq!(name(&t, got).as_deref(), Some("dgx1"));
}

#[test]
fn a_node_that_cannot_serve_turns_the_request_into_a_new_session() {
    let t = table();
    t.mark_not_serving("dgx002", false, "connection refused");
    let got = name(&t, t.pick(&RouteKey::Node("dgx002".into()), IDLE, &[])).unwrap();
    assert_ne!(got, "dgx002");
    // The master's own engine out of service: the id falls to a peer.
    let down = LocalLoad {
        serving: false,
        inflight: 0,
    };
    let got = name(&t, t.pick(&RouteKey::Node("dgx1".into()), down, &[])).unwrap();
    assert_ne!(got, "dgx1");
}

#[test]
fn new_work_goes_to_the_least_loaded_node() {
    let t = table();
    let _a = NodeTable::enter(t.peer("dgx002").unwrap());
    let busy_local = LocalLoad {
        serving: true,
        inflight: 3,
    };
    for _ in 0..8 {
        let got = t.pick(&RouteKey::Any, busy_local, &[]);
        assert_eq!(name(&t, got).as_deref(), Some("dgx003"));
    }
}

#[test]
fn keyless_requests_spread_over_equally_loaded_nodes() {
    let t = table();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..64 {
        seen.insert(name(&t, t.pick(&RouteKey::Any, IDLE, &[])).unwrap());
    }
    assert_eq!(seen.len(), 3, "all three nodes get work: {seen:?}");
}

#[test]
fn a_conversation_stays_on_its_node_when_load_shifts() {
    let t = table();
    let key = RouteKey::Conversation(0xfeed);
    let first = name(&t, t.pick(&key, IDLE, &[])).unwrap();
    // Load every other node less than the chosen one would suggest moving.
    let _busy: Vec<_> = match t.peer(&first) {
        Some(p) => (0..4).map(|_| NodeTable::enter(p)).collect(),
        None => Vec::new(),
    };
    let local = LocalLoad {
        serving: true,
        inflight: if first == "dgx1" { 4 } else { 0 },
    };
    for _ in 0..5 {
        assert_eq!(name(&t, t.pick(&key, local, &[])).unwrap(), first);
    }
}

#[test]
fn a_conversation_moves_only_when_its_node_drops_out() {
    let t = table();
    let key = RouteKey::Conversation(42);
    let first = name(&t, t.pick(&key, IDLE, &[])).unwrap();
    let second = name(&t, t.pick(&key, IDLE, std::slice::from_ref(&first))).unwrap();
    assert_ne!(first, second);
    // The move is remembered: the follow-up meets the new node.
    assert_eq!(name(&t, t.pick(&key, IDLE, &[first])).unwrap(), second);
}

#[test]
fn nobody_serving_yields_no_target() {
    let t = table();
    t.mark_not_serving("dgx002", true, "switch failed");
    t.mark_not_serving("dgx003", false, "unreachable");
    let down = LocalLoad {
        serving: false,
        inflight: 0,
    };
    assert!(t.pick(&RouteKey::Any, down, &[]).is_none());
    assert!(
        t.pick(&RouteKey::Any, IDLE, &["dgx1".to_string()])
            .is_none()
    );
}

#[test]
fn status_changes_report_the_previous_state() {
    let t = table();
    let before = t
        .mark_not_serving("dgx002", false, "connection refused")
        .unwrap();
    assert!(before.serving && before.reachable);
    let st = t.peer("dgx002").unwrap().status();
    assert!(!st.serving && !st.reachable);
    assert_eq!(st.last_error.as_deref(), Some("connection refused"));
    assert!(t.mark_not_serving("nope", false, "x").is_none());
}

#[test]
fn in_flight_counts_follow_the_guards() {
    let t = table();
    let p = t.peer("dgx002").unwrap();
    let g1 = NodeTable::enter(p);
    let g2 = NodeTable::enter(p);
    assert_eq!(p.inflight(), 2);
    drop(g1);
    drop(g2);
    assert_eq!(p.inflight(), 0);
}
