// SPDX-License-Identifier: AGPL-3.0-only

//! The master and sidecars, against the local HTTP workers of
//! `master_tests`.

use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::cluster::master::tests::cluster;

fn serving(c: &crate::cluster::master::tests::Cluster, name: &str) -> bool {
    c.master.nodes.peer(name).unwrap().status().serving
}

#[tokio::test]
async fn the_master_switches_the_mode_and_the_sidecar_on_every_node() {
    let c = cluster(&["dgx002"]).await;
    let report = c
        .master
        .switch_cluster(c.local.clone(), "main".into(), None, true)
        .await
        .unwrap();
    assert!(report.ok());
    assert!(c.workers[0].sidecars.load(Ordering::Acquire));
    assert_eq!(c.master.target().sidecars, true);

    let report = c
        .master
        .switch_cluster_sidecar(c.local.clone(), "ocr".into())
        .await
        .unwrap();
    assert!(report.ok(), "{:?}", report.nodes);
    // Next to the main model on both nodes; the main model is untouched.
    assert_eq!(c.workers[0].sidecar.lock().as_deref(), Some("ocr"));
    assert_eq!(c.workers[0].model.lock().as_deref(), Some("main"));
    assert_eq!(c.local.sidecar.lock().as_deref(), Some("ocr"));
    assert_eq!(c.master.target().sidecar.as_deref(), Some("ocr"));
    assert!(serving(&c, "dgx002"), "a sidecar switch takes no node out");
    let state = c.master.state_json(c.local.as_ref());
    assert_eq!(state["workers"][0]["sidecar"], "ocr");
    assert_eq!(state["master"]["sidecar"], "ocr");
    assert_eq!(state["desired_sidecar"], "ocr");

    // A main switch ends the sidecar everywhere.
    c.master
        .switch_cluster(c.local.clone(), "main".into(), None, false)
        .await
        .unwrap();
    assert_eq!(c.master.target().sidecar, None);
    assert_eq!(*c.workers[0].sidecar.lock(), None);
}

/// A worker that restarted comes back without model: the monitor hands it
/// the main model in the cluster's mode, then the sidecar.
#[tokio::test]
async fn a_worker_that_lost_everything_gets_the_mode_and_then_the_sidecar() {
    let c = cluster(&["dgx002"]).await;
    c.master
        .switch_cluster(c.local.clone(), "main".into(), None, true)
        .await
        .unwrap();
    c.master
        .switch_cluster_sidecar(c.local.clone(), "ocr".into())
        .await
        .unwrap();
    // The worker restarts.
    *c.workers[0].model.lock() = None;
    *c.workers[0].sidecar.lock() = None;
    c.workers[0].sidecars.store(false, Ordering::Release);
    c.workers[0].switch_bodies.lock().clear();

    for _ in 0..2 {
        c.master.poll_once().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let bodies = c.workers[0].switch_bodies.lock().clone();
    assert_eq!(bodies.len(), 2, "{bodies:?}");
    assert_eq!(
        bodies[0],
        serde_json::json!({"model": "main", "sidecars": true})
    );
    assert_eq!(bodies[1], serde_json::json!({"model": "ocr"}));
    assert_eq!(c.workers[0].sidecar.lock().as_deref(), Some("ocr"));
}

/// The cluster leaves the mode for a model the old main model listed as a
/// sidecar: the nodes are told that the main model is meant.
#[tokio::test]
async fn leaving_the_mode_for_a_listed_model_is_a_main_switch_on_the_nodes() {
    let c = cluster(&["dgx002"]).await;
    c.master
        .switch_cluster(c.local.clone(), "main".into(), None, true)
        .await
        .unwrap();
    c.workers[0].switch_bodies.lock().clear();
    c.master
        .switch_cluster(c.local.clone(), "ocr".into(), None, false)
        .await
        .unwrap();
    let bodies = c.workers[0].switch_bodies.lock().clone();
    assert_eq!(
        bodies,
        [serde_json::json!({"model": "ocr", "role": "main"})]
    );
    assert_eq!(c.workers[0].model.lock().as_deref(), Some("ocr"));
    assert_eq!(*c.workers[0].sidecar.lock(), None);
}
