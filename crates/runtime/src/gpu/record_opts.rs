//! Recording switches (opt-in unless noted). None changes guest memory reads or queue ordering.
use std::time::{Duration, Instant};

#[cfg(unix)]
pub fn tsc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RECORD_TSC").ok().as_deref() == Some("1"))
}

/// A stage's binding facts come from its translation (`BindingFacts`, made with it), not from a
/// scan of its bindings at each bind. On by default since 2026-12-23 on both systems; was opt-in
/// on Linux only, from the start of the history (squashed, so no reason is recorded). The facts
/// are made in one place (`shaders::translated`) from the same bindings and plan the translation
/// keeps, and nothing changes those afterwards, so both ways give the same answers.
/// `DS_RECORD_STATIC_BIND=0`: the scan, until the DeS texture-streaming and Madden gates (R2) pass
/// and the scan goes.
pub fn static_bind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RECORD_STATIC_BIND").ok().as_deref() != Some("0"))
}

/// A default-off switch read once (`DS_REC_*=1`).
macro_rules! rec_switch {
    ($(#[$m:meta])* $name:ident, $var:literal) => {
        $(#[$m])*
        #[inline]
        pub fn $name() -> bool {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var($var).ok().as_deref() == Some("1"))
        }
    };
}

/// On by default (`DS_REC_PAGE_WORDS=0` turns it off): the GPU-written page map (`GpuPages`)
/// marked and tested a 64-page word at a time instead of page by page. Same bits, same answers.
#[inline]
pub fn page_words() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REC_PAGE_WORDS").ok().as_deref() != Some("0"))
}

rec_switch!(
    /// `DS_REC_COPY_RING=1`: the copy kernel's diagnostic ring of recent copies (`forward`)
    /// skipped when another recorder holds it, and the queue name not allocated per copy.
    copy_ring, "DS_REC_COPY_RING");

rec_switch!(
    /// `DS_REC_REPAGED_LOAD=1`: `mem::take_repaged` reads its pending flag before swapping it.
    repaged_load, "DS_REC_REPAGED_LOAD");

/// Elapsed statistics only. Never use this for guest clocks, submission deadlines or waits.
/// Diagnostics retain Instant. No lazy calibration here: memory tests can precede time::init.
#[derive(Clone, Copy)]
pub enum Timer {
    Host(Instant),
    #[cfg(unix)]
    Tsc { start: u64, ns_per_tick: f64 },
}
impl Timer {
    #[inline]
    pub fn start() -> Self {
        #[cfg(unix)]
        if tsc() && !super::timeline::on() && !super::exec::profiling_on() {
            static INVARIANT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let invariant = *INVARIANT.get_or_init(crate::hostarch::constant_rate_cycles);
            if invariant {
                if let Some(hz) = crate::hle::kernel::time::initialized_tsc_hz().filter(|&h| h > 0) {
                    return Self::Tsc { start: crate::hostarch::cycles(), ns_per_tick: 1e9 / hz as f64 };
                }
            }
        }
        Self::Host(Instant::now())
    }
    #[inline]
    pub fn elapsed(&self) -> Duration {
        match *self {
            Self::Host(t) => t.elapsed(),
            #[cfg(unix)]
            Self::Tsc { start, ns_per_tick } => ticks_elapsed(start, crate::hostarch::cycles(), ns_per_tick),
        }
    }
}
#[cfg(any(unix, test))]
fn ticks_elapsed(start: u64, end: u64, ns_per_tick: f64) -> Duration {
    Duration::from_nanos((end.saturating_sub(start) as f64 * ns_per_tick) as u64)
}

/// Facts derived only from an immutable translation/plan, never from a guest descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingFacts {
    pub res_info: usize, pub addr_info: usize,
    pub marks: bool, pub address: bool, pub storage_image: bool, pub uniform: bool,
    /// Descriptors its bindings take in a push descriptor set (`exec::push_fits`: every draw and
    /// dispatch asked it of the bindings).
    pub push_bindings: u32,
    /// One of its plan's resources is written (draws asked it of every resource, twice).
    pub mem_writes: bool,
}
impl BindingFacts {
    pub fn new(plan: &rdna::analysis::Plan, bindings: &[rdna::translate::Binding]) -> Self {
        use rdna::translate::{self, BindingKind as B};
        let mut f = Self { res_info: translate::res_info_offset(plan) as usize,
            addr_info: translate::addr_info_offset(plan) as usize, marks: false, address: false, storage_image: false, uniform: false, push_bindings: 0,
            mem_writes: plan.resources.iter().any(|r| r.written) };
        for b in bindings {
            if !matches!(b.kind, B::Address(_)) {
                f.push_bindings += super::exec::binding_count(b.kind);
            }
            match b.kind {
                B::Marks => f.marks = true,
                B::Address(_) => f.address = true,
                B::StorageImage(_) | B::StorageImageMips(_) | B::StorageImageArray(_) => f.storage_image = true,
                B::SgprUniform => f.uniform = true,
                _ => {}
            }
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timer_conversion_and_backwards_counter() {
        assert_eq!(ticks_elapsed(100, 4100, 0.25), Duration::from_nanos(1000));
        assert_eq!(ticks_elapsed(100, 99, 0.25), Duration::ZERO);
    }
    #[test]
    fn binding_facts_follow_plan_and_exact_binding_kinds() {
        use rdna::{analysis::{Plan, ScalarLoad, Ptr}, translate::{Binding, BindingKind as B}};
        let plan = Plan { loads: vec![ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 8 }, ScalarLoad { ptr: Ptr::User(2), offset: 32, dwords: 4 }], ..Plan::default() };
        let f = BindingFacts::new(&plan, &[]);
        assert_eq!(f.res_info, 44);
        assert_eq!(f.addr_info, 46);
        assert!(!f.marks && !f.address && !f.storage_image && !f.uniform);
        // (Push descriptors: as exec::binding_count counts them, address bindings none.)
        let f = BindingFacts::new(&plan, &[Binding { binding: 0, kind: B::Address(0) }, Binding { binding: 1, kind: B::SgprUniform }, Binding { binding: 2, kind: B::StorageImageMips(1) }]);
        assert_eq!(f.push_bindings, 1 + rdna::translate::MIP_VIEWS);
        for (i, kind) in [B::Marks, B::Address(2), B::StorageImageMips(3), B::SgprUniform].into_iter().enumerate() {
            let f = BindingFacts::new(&plan, &[Binding { binding: 7, kind }]);
            assert_eq!([f.marks, f.address, f.storage_image, f.uniform], std::array::from_fn(|j| i == j));
        }
        assert!(!BindingFacts::new(&plan, &[Binding { binding: 0, kind: B::CubeFaces(0) }]).storage_image);
    }
}
