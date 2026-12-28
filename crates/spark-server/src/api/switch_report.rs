// SPDX-License-Identifier: AGPL-3.0-only

//! Log line and event of a finished model switch on this node.

use super::outcome_json;
use crate::main_modules::AppState;
use crate::switch::SwitchOutcome;

/// Log + event for a finished switch. The observer decides what is pushed.
pub(super) fn report(state: &AppState, from: Option<&str>, o: &SwitchOutcome) {
    let node = state.node_name.as_str();
    if o.ok {
        tracing::info!(
            target: "hotswap",
            event = "switch_complete",
            node,
            from = from.unwrap_or("<none>"),
            to = %o.target,
            duration_ms = o.duration_ms,
            aborted_requests = o.aborted_requests,
            "model switch complete"
        );
        crate::observe::emit(
            crate::observe::Event::new(
                3,
                "model_switch_complete",
                format!(
                    "{node}: switched to {} in {:.1} s",
                    o.target,
                    o.duration_ms as f64 / 1000.0
                ),
            )
            .model(o.target.clone())
            .detail(outcome_json(o)),
        );
    } else {
        let why = o.error.as_deref().unwrap_or("unknown error");
        tracing::error!(
            target: "hotswap",
            event = "switch_failed",
            node,
            from = from.unwrap_or("<none>"),
            to = %o.target,
            "model switch failed: {why}"
        );
        crate::observe::emit(
            crate::observe::Event::new(
                5,
                "model_switch_failed",
                format!("{node}: switch to {} failed: {why}", o.target),
            )
            .model(o.target.clone())
            .detail(outcome_json(o)),
        );
    }
}
