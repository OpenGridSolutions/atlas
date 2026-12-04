// SPDX-License-Identifier: AGPL-3.0-only

//! Whether a model is served with its vision tower: the single rule the
//! load path, the swap path and `/v1/models` share.

/// A checkpoint that ships a vision tower (`config.vision`) is served with
/// it only when its kernel target was built with the `vision_encoder`
/// module; otherwise it is served text-only and image input is refused.
pub(crate) fn serves_vision(
    config: &atlas_core::config::ModelConfig,
    ptx_set: &atlas_kernels::TargetPtxSet,
) -> bool {
    config.vision.is_some()
        && ptx_set
            .modules
            .iter()
            .any(|(name, _)| *name == "vision_encoder")
}
