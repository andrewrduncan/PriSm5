use std::sync::OnceLock;

/// Periodic comparison after admission. `1` checks every eligible item and
/// `0` disables periodic comparisons. Initial certification is independent.
pub(super) fn interval() -> u64 {
    static INTERVAL: OnceLock<u64> = OnceLock::new();
    *INTERVAL.get_or_init(|| std::env::var("DS_NATIVE_VERIFY_EVERY").ok().and_then(|value| value.parse().ok()).unwrap_or(64))
}

/// Whether the next eligible item reaches the sample interval.
pub(super) fn due(completed_since_sample: u64, interval: u64) -> bool {
    interval != 0 && completed_since_sample >= interval - 1
}
