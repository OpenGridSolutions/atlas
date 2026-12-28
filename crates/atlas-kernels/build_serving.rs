// SPDX-License-Identifier: AGPL-3.0-only

//! `[serving]` section of MODEL.toml: what the model's serving block holds.
//!
//! `sessions` — how many sessions the server keeps warm in the KV pool.
//! The context window per session is not stored — the server derives it at
//! load time by splitting the KV pool into `sessions` equal windows (capped
//! at the model's native maximum), so the count stays valid when the pool
//! size changes.
//!
//! `moe_prefill_transpose` — whether the loader builds transposed copies of
//! the MoE expert weights for prefill. They cost memory the KV pool would
//! otherwise get; without the key the loader decides by the free memory it
//! sees at load time.
//!
//! `concurrency` — how many requests one node should be given at the same
//! time for this model. The server reports it to clients (model switch
//! answer, `/v1/models`, `/cluster/state`); requests beyond it are queued,
//! not refused. Absent: the server reports no value.
//!
//! `decode_graphs_multiseq` — whether a decode step for two or more
//! sequences is captured as a CUDA graph and replayed (one launch instead
//! of every kernel of every layer). Off unless the model's MODEL.toml sets
//! it: each model is released for it only after its batched output was
//! compared against the eager path on the GPU.
//!
//! `sidecars` — the models that may be loaded NEXT TO this one when it is
//! switched in with sidecars (docs/design/sidecar-models.md): a list of
//! checkpoint ids. Absent: none.
//!
//! `[serving.sidecar]` — makes the model usable as a sidecar and says what
//! it runs with then: `sessions` (sequences at a time, each with the
//! model's whole window or `window` tokens when given) and `reserve_gib`
//! (the device memory a main model keeps free for it: weights, KV pool,
//! working buffers). Absent: the model cannot be a sidecar.
//!
//! Free of `super::` imports on purpose: `tests/serving_parse.rs` compiles
//! this file directly.

/// The `[serving]` values of one MODEL.toml. All `None` when the file or
/// the section is absent (models without a token window, targets that keep
/// the server's window flag).
#[derive(Default, Clone)]
pub(super) struct ServingRaw {
    pub(super) sessions: Option<u32>,
    pub(super) moe_prefill_transpose: Option<bool>,
    pub(super) concurrency: Option<u32>,
    pub(super) decode_graphs_multiseq: Option<bool>,
    pub(super) sidecars: Vec<String>,
    pub(super) as_sidecar: Option<SidecarRaw>,
}

/// `[serving.sidecar]` of one MODEL.toml.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SidecarRaw {
    pub(super) sessions: u32,
    pub(super) window: Option<u32>,
    pub(super) reserve_gib: u32,
}

pub(super) fn parse_serving(model_dir: &std::path::Path) -> ServingRaw {
    let model_toml_path = model_dir.join("MODEL.toml");
    if !model_toml_path.exists() {
        return ServingRaw::default();
    }
    let origin = model_toml_path.display().to_string();
    let content =
        std::fs::read_to_string(&model_toml_path).unwrap_or_else(|e| panic!("{origin}: {e}"));
    ServingRaw {
        sessions: serving_sessions(&content, &origin),
        moe_prefill_transpose: serving_moe_prefill_transpose(&content, &origin),
        concurrency: serving_concurrency(&content, &origin),
        decode_graphs_multiseq: serving_decode_graphs_multiseq(&content, &origin),
        sidecars: serving_sidecars(&content, &origin),
        as_sidecar: serving_as_sidecar(&content, &origin),
    }
}

const KNOWN_KEYS: [&str; 6] = [
    "sessions",
    "moe_prefill_transpose",
    "concurrency",
    "decode_graphs_multiseq",
    "sidecars",
    "sidecar",
];

const SIDECAR_KEYS: [&str; 3] = ["sessions", "window", "reserve_gib"];

/// The `[serving]` table of MODEL.toml `content`. A section that is present
/// but malformed is a build error, never a silent default; `origin` names
/// the file in the message.
fn serving_table(content: &str, origin: &str) -> Option<toml::Table> {
    let toml: toml::Value = toml::from_str(content).unwrap_or_else(|e| panic!("{origin}: {e}"));
    let table = toml
        .get("serving")?
        .as_table()
        .unwrap_or_else(|| panic!("{origin}: [serving] must be a table"))
        .clone();
    if let Some(key) = table.keys().find(|k| !KNOWN_KEYS.contains(&k.as_str())) {
        panic!(
            "{origin}: unknown key [serving].{key} (known: {})",
            KNOWN_KEYS.join(", ")
        );
    }
    Some(table)
}

/// The session count declared in MODEL.toml `content`; `None` when the
/// key is absent (models without a token window: speech, image).
pub(super) fn serving_sessions(content: &str, origin: &str) -> Option<u32> {
    let sessions = serving_table(content, origin)?
        .get("sessions")?
        .as_integer()
        .unwrap_or_else(|| panic!("{origin}: [serving].sessions must be an integer"));
    assert!(
        (1..=i64::from(u32::MAX)).contains(&sessions),
        "{origin}: [serving].sessions must be at least 1, got {sessions}"
    );
    Some(sessions as u32)
}

/// `[serving].moe_prefill_transpose` of MODEL.toml `content`; `None` when
/// the key is absent.
pub(super) fn serving_moe_prefill_transpose(content: &str, origin: &str) -> Option<bool> {
    let value = serving_table(content, origin)?
        .get("moe_prefill_transpose")?
        .as_bool()
        .unwrap_or_else(|| {
            panic!("{origin}: [serving].moe_prefill_transpose must be true or false")
        });
    Some(value)
}

/// `[serving].concurrency` of MODEL.toml `content`; `None` when the key is
/// absent.
pub(super) fn serving_concurrency(content: &str, origin: &str) -> Option<u32> {
    let value = serving_table(content, origin)?
        .get("concurrency")?
        .as_integer()
        .unwrap_or_else(|| panic!("{origin}: [serving].concurrency must be an integer"));
    assert!(
        (1..=i64::from(u32::MAX)).contains(&value),
        "{origin}: [serving].concurrency must be at least 1, got {value}"
    );
    Some(value as u32)
}

/// `[serving].decode_graphs_multiseq` of MODEL.toml `content`; `None` when
/// the key is absent.
pub(super) fn serving_decode_graphs_multiseq(content: &str, origin: &str) -> Option<bool> {
    let value = serving_table(content, origin)?
        .get("decode_graphs_multiseq")?
        .as_bool()
        .unwrap_or_else(|| {
            panic!("{origin}: [serving].decode_graphs_multiseq must be true or false")
        });
    Some(value)
}

/// `[serving].sidecars` of MODEL.toml `content`: the checkpoint ids that may
/// be loaded next to this model; empty when the key is absent.
pub(super) fn serving_sidecars(content: &str, origin: &str) -> Vec<String> {
    let Some(value) = serving_table(content, origin).and_then(|t| t.get("sidecars").cloned())
    else {
        return Vec::new();
    };
    let list = value
        .as_array()
        .unwrap_or_else(|| panic!("{origin}: [serving].sidecars must be a list of model ids"));
    let ids: Vec<String> = list
        .iter()
        .map(|v| {
            v.as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| panic!("{origin}: [serving].sidecars holds model ids (strings)"))
                .to_string()
        })
        .collect();
    let mut seen = ids.clone();
    seen.sort();
    seen.dedup();
    assert!(
        seen.len() == ids.len(),
        "{origin}: [serving].sidecars names a model twice"
    );
    ids
}

/// `[serving.sidecar]` of MODEL.toml `content`; `None` when the section is
/// absent (the model cannot be a sidecar).
pub(super) fn serving_as_sidecar(content: &str, origin: &str) -> Option<SidecarRaw> {
    let value = serving_table(content, origin)?.get("sidecar")?.clone();
    let table = value
        .as_table()
        .unwrap_or_else(|| panic!("{origin}: [serving.sidecar] must be a table"));
    if let Some(key) = table.keys().find(|k| !SIDECAR_KEYS.contains(&k.as_str())) {
        panic!(
            "{origin}: unknown key [serving.sidecar].{key} (known: {})",
            SIDECAR_KEYS.join(", ")
        );
    }
    let positive = |key: &str| -> Option<u32> {
        let v = table
            .get(key)?
            .as_integer()
            .unwrap_or_else(|| panic!("{origin}: [serving.sidecar].{key} must be an integer"));
        assert!(
            (1..=i64::from(u32::MAX)).contains(&v),
            "{origin}: [serving.sidecar].{key} must be at least 1, got {v}"
        );
        Some(v as u32)
    };
    let required = |key: &str| {
        positive(key).unwrap_or_else(|| panic!("{origin}: [serving.sidecar] needs `{key}`"))
    };
    Some(SidecarRaw {
        sessions: required("sessions"),
        window: positive("window"),
        reserve_gib: required("reserve_gib"),
    })
}
