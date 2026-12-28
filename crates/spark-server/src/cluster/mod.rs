// SPDX-License-Identifier: AGPL-3.0-only

//! Cluster roles (docs/design/cluster-master.md): one program, started as
//! `single`, `worker` or `master`. A worker knows nothing about the
//! cluster but its own name; the master knows the other nodes.

pub mod boot;
pub mod config;
pub mod desired;
pub mod forward;
pub mod ident;
pub mod master;
mod master_sidecar;
pub mod middleware;
pub mod monitor;
pub mod nodes;
pub mod route;

pub use config::{ClusterConfig, Role};
