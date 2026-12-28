//! Compatibility revision of resolved graphics pipeline replay.
//!
//! Keep this value for changes to counters, scheduling, logging, cache policy and UI.
//! Increment it for key layout/meaning changes, or pipeline creation assumptions not
//! fully represented by the saved Record and its exact Vulkan Contract. The audit is
//! in docs/GRAPHICS-REPLAY-CONTRACT.md. Translator, schema and device checks remain
//! independent, as does Contract::require_match.
//!
//! The initial value is the old whole-source hash of 5ffecf317. Keeping that token
//! preserves its existing replay directory; it is now an explicit compatibility id.
pub(crate) const REVISION: u64 = 0x8ffa_a21e_2ef0_51b8;

#[cfg(test)]
#[test]
fn build_and_runtime_use_the_same_replay_revision() {
    assert_eq!(env!("PRISM5_GFX_CONTRACT"), format!("{REVISION:016x}"));
}
