//! Test-only preparation phase measurements. All scopes compile out of production.
use std::{cell::Cell, time::Instant};
pub(super) const N: usize = 12;
pub(super) const NAMES: [&str; N] = [
    "full_total",
    "lean_plan_total",
    "lean_resources_nodes_parts",
    "lean_scalar_nodes",
    "lean_fact_lookups",
    "lean_allocate_insert",
    "analysis",
    "full_plan_and_facts",
    "full_descriptors",
    "full_depth_views",
    "full_translation_hash_lookup",
    "full_scalar_result",
];
thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static NS: Cell<[u64; N]> = const { Cell::new([0; N]) };
}
pub(super) fn enable(on: bool) {
    ON.with(|v| v.set(on));
}
pub(super) fn take() -> [u64; N] {
    NS.with(|v| v.replace([0; N]))
}
pub(super) struct Scope(usize, Option<Instant>);
impl Scope {
    pub(super) fn new(slot: usize) -> Self {
        Self(slot, ON.with(|v| v.get()).then(Instant::now))
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            NS.with(|v| {
                let mut ns = v.get();
                ns[self.0] += t.elapsed().as_nanos() as u64;
                v.set(ns);
            });
        }
    }
}
