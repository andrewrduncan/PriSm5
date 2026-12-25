//! Runtime timeline hooks for the platform memory-table lock.
pub use ::platform::memlock::*;

pub(crate) fn timeline_on() -> bool { crate::gpu::timeline::on() }

pub(crate) fn note_wait(us: u64, site: &'static std::panic::Location<'static>) {
    crate::gpu::timeline::note_locked(us * 1000);
    crate::gpu::timeline::span_ago(us, || format!("wait: memory table ({}:{})", site.file().rsplit('/').next().unwrap_or(""), site.line()));
}
