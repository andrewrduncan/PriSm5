//! `DS_OVERDUE=<ms>` (diagnosis): while a frame has been due for that long, a line every 30 ms of
//! what the title's threads and the command processors are at: `hitch:` lines say which work of the
//! emulator's overlapped a long frame, and most of one may be none of it (`unexplained`).

use std::time::{Duration, Instant};

/// Threads that have waited longer than this wait for no frame.
const OUTSIDE: f32 = 1.5;

pub fn start() {
    let Some(ms) = std::env::var("DS_OVERDUE").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&v| v > 0) else { return };
    let run = move || {
        crate::log::set_thread_name("overdue");
        let (mut flip, mut since, mut said) = (crate::gpu::capture::flips(), Instant::now(), 0);
        loop {
            std::thread::sleep(Duration::from_millis(5));
            let now = crate::gpu::capture::flips();
            if now != flip {
                (flip, since, said) = (now, Instant::now(), 0);
                continue;
            }
            let late = since.elapsed().as_millis() as u64;
            // (A picture that stands still, a load: enough was said.)
            if late < ms + said * 30 || said >= 12 {
                continue;
            }
            said += 1;
            let mut s = String::new();
            let threads: Vec<_> = crate::thread::THREADS.try_lock().map(|t| t.iter().copied().collect()).unwrap_or_default();
            for t in threads {
                if t.exited.try_lock().is_none_or(|e| e.is_some()) {
                    continue;
                }
                let w = crate::thread::describe_wait(t);
                let waited = w.as_deref().and_then(|w| w.strip_prefix("blocked ")?.split_once('s')?.0.parse::<f32>().ok());
                if waited.is_none_or(|w| w < OUTSIDE) {
                    s.push_str(&format!(" | {}: {}", t.name(), w.as_deref().unwrap_or("runs").chars().take(150).collect::<String>()));
                }
            }
            crate::info!("overdue: flip {} after {late} ms: {}{s}", flip + 1, crate::gpu::queues_line());
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            crate::info!("overdue stacks: flip {} after {late} ms:{}", flip + 1, crate::platform::hang::macos::stacks_of(&["gpu-gfx", "gpu-submit", "gpu-release"]));
        }
    };
    if let Err(e) = std::thread::Builder::new().name("overdue".into()).spawn(run) {
        crate::warn!("DS_OVERDUE: no thread ({e})");
    }
}
