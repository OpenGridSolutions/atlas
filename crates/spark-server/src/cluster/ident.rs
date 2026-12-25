// SPDX-License-Identifier: AGPL-3.0-only

//! Node name inside ids. Every id a node hands out for something it
//! keeps (stored responses, conversations, sessions, conversion jobs)
//! carries the node's name, so the master can route a follow-up to the
//! node that holds the object — without a lookup table and without
//! rewriting response bodies or streams.
//!
//! Shape: `<object prefix><node>-<uuid>`, e.g. `resp_dgx002-6f1c…`.

use std::sync::OnceLock;

static NODE: OnceLock<String> = OnceLock::new();

/// Set once at boot from `--node-name`.
pub fn set_node(name: &str) {
    let _ = NODE.set(name.to_string());
}

/// Tag a fresh unique part with this node's name. Without a configured
/// name (unit tests) the unique part is returned as it is.
pub fn tag(unique: String) -> String {
    match NODE.get() {
        Some(n) => tag_with(n, &unique),
        None => unique,
    }
}

pub fn tag_with(node: &str, unique: &str) -> String {
    format!("{node}-{unique}")
}

/// Object prefixes in front of the node tag.
const PREFIXES: [&str; 7] = [
    "chatcmpl-",
    "cmpl-",
    "resp_",
    "conv_",
    "msg_",
    "sess_",
    "job_",
];

/// The node that issued `id`, if it names one of `nodes`. The longest
/// matching name wins (`dgx1` vs `dgx10`).
pub fn node_of_id<'a>(id: &str, nodes: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let rest = PREFIXES
        .iter()
        .find_map(|p| id.strip_prefix(p))
        .unwrap_or(id);
    nodes
        .into_iter()
        .filter(|n| {
            rest.strip_prefix(n)
                .is_some_and(|tail| tail.starts_with('-') && tail.len() > 1)
        })
        .max_by_key(|n| n.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODES: [&str; 3] = ["dgx1", "dgx10", "dgx002"];

    #[test]
    fn ids_of_every_object_kind_name_their_node() {
        let u = "6f1c2d3e-0000-4000-8000-000000000000";
        for prefix in PREFIXES {
            let id = format!("{prefix}{}", tag_with("dgx002", u));
            assert_eq!(node_of_id(&id, NODES), Some("dgx002"), "{id}");
        }
        // Conversion jobs may carry no object prefix.
        assert_eq!(node_of_id(&tag_with("dgx1", u), NODES), Some("dgx1"));
    }

    #[test]
    fn the_longest_node_name_wins() {
        assert_eq!(node_of_id("resp_dgx10-abc", NODES), Some("dgx10"));
        assert_eq!(node_of_id("resp_dgx1-abc", NODES), Some("dgx1"));
    }

    #[test]
    fn foreign_and_untagged_ids_name_no_node() {
        assert_eq!(node_of_id("resp_6f1c2d3e-0000-4000-8000", NODES), None);
        assert_eq!(node_of_id("resp_dgx7-abc", NODES), None);
        assert_eq!(node_of_id("resp_dgx1", NODES), None);
        assert_eq!(node_of_id("resp_dgx1-", NODES), None);
        assert_eq!(node_of_id("", NODES), None);
    }
}
