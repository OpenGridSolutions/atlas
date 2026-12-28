// SPDX-License-Identifier: AGPL-3.0-only

//! What the cluster role adds to the boot of `spark serve`.
//!
//! - every role: the node name goes into the ids this node issues;
//! - master and single: the desired model is read back from disk and
//!   loaded into the own engine, so a restart needs no manual switch;
//! - master: the round over the workers starts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use super::config::{ClusterConfig, Role};
use super::desired::DesiredStore;
use super::forward::PeerHttp;
use super::master::Master;
use crate::main_modules::AppState;

pub struct ClusterParts {
    pub master: Option<Arc<Master>>,
    pub desired_store: Option<Arc<DesiredStore>>,
}

/// Default location of the state file, next to the model snapshots.
pub fn state_file(explicit: Option<&PathBuf>, snapshot_dir: &str) -> PathBuf {
    explicit
        .cloned()
        .unwrap_or_else(|| PathBuf::from(snapshot_dir).join("cluster-state.json"))
}

/// Build the role-specific parts before the application state exists.
pub fn prepare(cfg: &ClusterConfig, state_file: &std::path::Path) -> anyhow::Result<ClusterParts> {
    super::ident::set_node(&cfg.node_name);
    let desired_store = match cfg.role {
        // A worker is told what to load; it keeps nothing of its own.
        Role::Worker => None,
        Role::Single | Role::Master => Some(Arc::new(DesiredStore::open(state_file)?)),
    };
    let master = match (cfg.role, &desired_store) {
        (Role::Master, Some(store)) => {
            Some(Master::new(cfg, Arc::clone(store), PeerHttp::default()))
        }
        _ => None,
    };
    Ok(ClusterParts {
        master,
        desired_store,
    })
}

/// Start what runs for the life of the process. Called once the boot
/// (weights, preseed) is through and before the listener opens.
pub fn start(state: &Arc<AppState>, poll: Duration) {
    let target = state
        .desired_store
        .as_ref()
        .map(|s| s.target())
        .unwrap_or_default();
    if let Some(model) = target.model.clone() {
        state.switch.set_desired(Some(model.clone()));
        let state = Arc::clone(state);
        tokio::spawn(async move {
            tracing::info!(
                "Cluster: loading the desired model '{model}' after the restart{}",
                if target.sidecars {
                    " (with sidecars)"
                } else {
                    ""
                }
            );
            // Outcome and failure are logged and reported by the switch.
            let main = crate::api::switch::run_switch(
                Arc::clone(&state),
                model.clone(),
                None,
                crate::api::switch::MainMode {
                    sidecars: target.sidecars,
                },
            )
            .await;
            // The sidecar that was in comes back next to it.
            if let (Ok(outcome), Some(sidecar)) = (&main, target.sidecar.clone())
                && outcome.ok
            {
                let (st, id) = (Arc::clone(&state), sidecar.clone());
                let plan = tokio::task::spawn_blocking(move || {
                    crate::api::sidecar_switch::plan(&st, &id, false)
                })
                .await
                .ok()
                .flatten();
                match plan {
                    Some(plan) => {
                        tracing::info!("Cluster: bringing sidecar '{sidecar}' back in");
                        let _ = crate::api::sidecar_switch::run(Arc::clone(&state), plan).await;
                    }
                    None => tracing::error!(
                        "Cluster: the stored sidecar '{sidecar}' cannot come in next to '{model}'"
                    ),
                }
            }
            if let Err(refusal) = main {
                let why = refusal.message(&model);
                tracing::error!("Cluster: the desired model cannot be loaded: {why}");
                crate::observe::emit(
                    crate::observe::Event::new(
                        5,
                        "model_switch_failed",
                        format!("{}: desired model after restart: {why}", state.node_name),
                    )
                    .model(model),
                );
            }
        });
    }
    if let Some(master) = state.master.as_ref() {
        master.spawn_monitor(poll);
        tracing::info!(
            "Cluster: master of {} worker(s), round every {} s",
            master.nodes.peers().len(),
            poll.as_secs()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::config::Peer;

    fn cfg(role: Role, peers: Vec<Peer>) -> ClusterConfig {
        ClusterConfig {
            role,
            node_name: "dgx1".into(),
            peers,
        }
    }

    #[test]
    fn the_state_file_defaults_to_the_snapshot_directory() {
        assert_eq!(
            state_file(None, "/snap"),
            PathBuf::from("/snap/cluster-state.json")
        );
        let explicit = PathBuf::from("/etc/atlas/state.json");
        assert_eq!(state_file(Some(&explicit), "/snap"), explicit);
    }

    #[test]
    fn roles_get_their_parts() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("s.json");
        let single = prepare(&cfg(Role::Single, vec![]), &file).unwrap();
        assert!(single.master.is_none() && single.desired_store.is_some());
        let worker = prepare(&cfg(Role::Worker, vec![]), &file).unwrap();
        assert!(worker.master.is_none() && worker.desired_store.is_none());
        let peer = Peer {
            name: "dgx002".into(),
            url: "http://127.0.0.1:1".into(),
        };
        let master = prepare(&cfg(Role::Master, vec![peer]), &file).unwrap();
        assert!(master.desired_store.is_some());
        assert_eq!(master.master.unwrap().nodes.names(), ["dgx1", "dgx002"]);
    }
}
