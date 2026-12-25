// SPDX-License-Identifier: AGPL-3.0-only

//! Deterministic completion-time estimate behind
//! `accepted_processing_time`: [`estimate`] computes it, [`ledger`]
//! reserves capacity under one lock (docs/design/deadline-admission.md).
//! The pressure-based swap dispatcher that used to live here is gone —
//! models change only on `POST /admin/models/switch`.

pub mod estimate;
pub mod ledger;

pub use estimate::{Estimate, EstimateError, Snapshot, WorkProfile};
pub use ledger::{CapacityLedger, Reservation, Verdict};
