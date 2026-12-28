// SPDX-License-Identifier: AGPL-3.0-only

//! The model the cluster is meant to serve, kept across restarts
//! (docs/design/cluster-master.md §5). Written on every accepted switch;
//! read at boot, when the node loads it into its own engine and — as the
//! master — hands it to workers that came up empty.
//!
//! One small JSON file, replaced atomically (write + rename), so a crash
//! mid-write leaves the previous value.

use std::path::{Path, PathBuf};

#[derive(serde::Serialize, serde::Deserialize, Debug, Default, PartialEq, Eq)]
struct Stored {
    /// `None`: no switch was ever asked for.
    model: Option<String>,
    /// The main model was switched in with sidecars
    /// (docs/design/sidecar-models.md).
    #[serde(default)]
    sidecars: bool,
    /// The sidecar that is meant to be in next to the main model.
    #[serde(default)]
    sidecar: Option<String>,
    /// Per worker: id of the last event the master collected from it.
    #[serde(default)]
    event_cursors: std::collections::BTreeMap<String, i64>,
}

/// What the cluster is meant to serve.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Target {
    pub model: Option<String>,
    /// The main model takes sidecars.
    pub sidecars: bool,
    /// The sidecar that is meant to be in.
    pub sidecar: Option<String>,
}

pub struct DesiredStore {
    path: PathBuf,
    state: parking_lot::Mutex<Stored>,
}

impl DesiredStore {
    /// Load `path`. A missing file is an empty state; an unreadable one
    /// is an error — silently forgetting the cluster's model would leave
    /// every node without traffic.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let state = match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| {
                anyhow::anyhow!("{}: not a valid cluster state file: {e}", path.display())
            })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Stored::default(),
            Err(e) => anyhow::bail!("{}: {e}", path.display()),
        };
        Ok(Self {
            path: path.to_path_buf(),
            state: parking_lot::Mutex::new(state),
        })
    }

    pub fn model(&self) -> Option<String> {
        self.state.lock().model.clone()
    }

    /// A main switch: the model, whether it takes sidecars, and — since a
    /// main switch takes the sidecar out — no sidecar.
    pub fn set_model(&self, model: Option<&str>, sidecars: bool) -> anyhow::Result<()> {
        let mut g = self.state.lock();
        g.model = model.map(str::to_string);
        g.sidecars = sidecars && model.is_some();
        g.sidecar = None;
        self.write(&g)
    }

    /// What the cluster is meant to serve: main model, mode, sidecar.
    pub fn target(&self) -> Target {
        let g = self.state.lock();
        Target {
            model: g.model.clone(),
            sidecars: g.sidecars,
            sidecar: g.sidecar.clone(),
        }
    }

    /// Puts a whole target back (a switch that no node followed).
    pub fn restore(&self, target: &Target) -> anyhow::Result<()> {
        let mut g = self.state.lock();
        g.model = target.model.clone();
        g.sidecars = target.sidecars;
        g.sidecar = target.sidecar.clone();
        self.write(&g)
    }

    /// The sidecar next to the main model. Ignored without the mode: there
    /// is nothing a sidecar could stand next to.
    pub fn set_sidecar(&self, sidecar: Option<&str>) -> anyhow::Result<()> {
        let mut g = self.state.lock();
        g.sidecar = sidecar.filter(|_| g.sidecars).map(str::to_string);
        self.write(&g)
    }

    /// `None`: the master never collected from this node.
    pub fn event_cursor(&self, node: &str) -> Option<i64> {
        self.state.lock().event_cursors.get(node).copied()
    }

    pub fn set_event_cursor(&self, node: &str, id: i64) -> anyhow::Result<()> {
        let mut g = self.state.lock();
        g.event_cursors.insert(node.to_string(), id);
        self.write(&g)
    }

    fn write(&self, state: &Stored) -> anyhow::Result<()> {
        if let Some(dir) = self.path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self.path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(state)?)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_desired_model_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state/cluster.json");
        let s = DesiredStore::open(&path).unwrap();
        assert_eq!(s.model(), None);
        s.set_model(Some("org/model-a"), false).unwrap();
        s.set_event_cursor("dgx002", 41).unwrap();
        drop(s);
        let s = DesiredStore::open(&path).unwrap();
        assert_eq!(s.model().as_deref(), Some("org/model-a"));
        assert_eq!(s.event_cursor("dgx002"), Some(41));
        assert_eq!(s.event_cursor("dgx003"), None);
    }

    #[test]
    fn a_corrupt_state_file_stops_the_boot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cluster.json");
        std::fs::write(&path, b"{ not json").unwrap();
        let err = DesiredStore::open(&path)
            .err()
            .expect("must not be ignored");
        assert!(format!("{err}").contains("not a valid cluster state file"));
    }

    #[test]
    fn a_file_without_cursors_loads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cluster.json");
        std::fs::write(&path, br#"{"model":"m"}"#).unwrap();
        assert_eq!(
            DesiredStore::open(&path).unwrap().model().as_deref(),
            Some("m")
        );
    }

    #[test]
    fn mode_and_sidecar_survive_a_restart_and_a_main_switch_ends_the_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cluster.json");
        let s = DesiredStore::open(&path).unwrap();
        s.set_model(Some("main"), true).unwrap();
        s.set_sidecar(Some("ocr")).unwrap();
        drop(s);
        let s = DesiredStore::open(&path).unwrap();
        assert_eq!(
            s.target(),
            Target {
                model: Some("main".into()),
                sidecars: true,
                sidecar: Some("ocr".into())
            }
        );
        // Any main switch takes the sidecar out.
        s.set_model(Some("main"), true).unwrap();
        assert_eq!(s.target().sidecar, None);
        // Without the mode a sidecar is not recorded.
        s.set_model(Some("main"), false).unwrap();
        s.set_sidecar(Some("ocr")).unwrap();
        assert_eq!(s.target().sidecar, None);
    }

    /// A state file written before sidecars existed loads as "no mode".
    #[test]
    fn a_file_without_the_sidecar_fields_loads_without_the_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cluster.json");
        std::fs::write(&path, br#"{"model":"m"}"#).unwrap();
        let t = DesiredStore::open(&path).unwrap().target();
        assert_eq!((t.sidecars, t.sidecar), (false, None));
    }
}
