//! The runtime's side of the native backend's hang watchdog (MAIN 19:51; the code is in
//! backend-amd `watchdog`): on for the standalone native backend and `DS_NATIVE_ONLY=1`, or
//! with `DS_NATIVE_WATCHDOG=1`, off with `DS_NATIVE_WATCHDOG=0`; `DS_NATIVE_WATCHDOG_SECS` (default 3). A trip writes the stalled
//! queues' last IBs to `<run dir>/native-hang/` and ends the process through the
//! normal shutdown with `EXIT_NATIVE_HANG` (an `_exit` backstop if shutdown blocks).

use std::time::Duration;

/// The process ended because the native watchdog saw a queue stop progressing.
pub const EXIT_NATIVE_HANG: i32 = 19;

/// `DS_NATIVE_ONLY=1`.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ONLY").as_deref() == Ok("1"))
}

/// The watchdog's dumps, then the title's newest unmaps and protection changes
/// (`native-hang/unmaps.txt`): GPU work on memory the title just freed shows there.
fn write_dumps(t: &backend_amd::watchdog::Trip, dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = backend_amd::watchdog::write_dumps(t, dir);
    let p = dir.join("native-hang").join("unmaps.txt");
    let mut text = String::from("newest unmap and protection notes, newest first\n");
    for n in crate::mem::recent_unmaps(64) {
        text.push_str(&n);
        text.push('\n');
    }
    if std::fs::write(&p, text).is_ok() {
        out.push(p);
    }
    out
}

fn on_trip(t: backend_amd::watchdog::Trip) {
    for st in &t.stalled {
        crate::error!("native watchdog: queue {:?} stalled at {} of {} for {:.1} s: native submission stopped", st.queue, st.completed, st.submitted, st.stalled_for.as_secs_f64());
    }
    for (q, s, c) in &t.others {
        crate::info!("native watchdog: queue {q:?} at {c} of {s}");
    }
    if let Some(dir) = crate::run_dir() {
        for p in write_dumps(&t, dir) {
            crate::info!("native watchdog: last IBs in {}", p.display());
        }
    }
    // The normal shutdown persists and exits; should it block on the stalled GPU, end anyway.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(10));
        crate::error!("native watchdog: shutdown did not finish in 10 s; exit {EXIT_NATIVE_HANG}");
        crate::log::flush();
        unsafe { libc::_exit(EXIT_NATIVE_HANG) };
    });
    crate::shutdown(EXIT_NATIVE_HANG);
}

/// A post-mortem when native submission failed or the device was lost (`why`): every queue's
/// last IBs to `<run dir>/native-hang/`, when the watchdog ran (it keeps them).
pub fn post_mortem(why: &str) {
    if !backend_amd::watchdog::running() {
        return;
    }
    let t = backend_amd::watchdog::snapshot();
    crate::error!("native post-mortem ({why}): last IBs of {} queues", t.stalled.len());
    if let Some(dir) = crate::run_dir() {
        for p in write_dumps(&t, dir) {
            crate::info!("native post-mortem: last IBs in {}", p.display());
        }
    }
}

/// At shutdown: GPU work outstanding with no progress for a second (the runner quit on kernel
/// fault lines before the watchdog's limit) gets the watchdog's dump. A healthy queue finishes
/// its outstanding work well within that.
pub fn exit_check() {
    if let Some(t) = backend_amd::watchdog::stalled_at_exit(Duration::from_secs(1)) {
        crate::error!("native post-mortem (quit with stalled GPU work): last IBs of {} queues", t.stalled.len());
        if let Some(dir) = crate::run_dir() {
            for p in write_dumps(&t, dir) {
                crate::info!("native post-mortem: last IBs in {}", p.display());
            }
        }
    }
}

/// Starts the watchdog: always for the standalone native backend (`standalone`) and native-only,
/// on request (`DS_NATIVE_WATCHDOG=1`) beside Vulkan; `DS_NATIVE_WATCHDOG=0` turns it off.
pub fn start_watchdog(standalone: bool) {
    if !wanted(standalone, on(), std::env::var("DS_NATIVE_WATCHDOG").ok().as_deref()) {
        return;
    }
    let secs = std::env::var("DS_NATIVE_WATCHDOG_SECS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|s| *s > 0.0).unwrap_or(3.0);
    crate::info!("native watchdog: on, {secs} s without timeline progress stops native submission");
    backend_amd::watchdog::start(Duration::from_secs_f64(secs), Duration::from_millis(250), Box::new(on_trip));
}

fn wanted(standalone: bool, native_only: bool, env: Option<&str>) -> bool {
    match env {
        Some("0") => false,
        Some("1") => true,
        _ => standalone || native_only,
    }
}

#[cfg(test)]
mod tests {
    use super::wanted;

    #[test]
    fn the_watchdog_guards_standalone_native_unless_turned_off() {
        assert!(wanted(true, false, None));
        assert!(wanted(false, true, None));
        assert!(!wanted(false, false, None));
        assert!(wanted(false, false, Some("1")));
        assert!(!wanted(true, true, Some("0")));
    }
}
