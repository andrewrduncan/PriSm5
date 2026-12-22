//! Per-movie deltas between the first and last presentations while Bink is active.
//! The regular 300-flip counters and the runtime's frametimes window stay intact.
use super::{TIMES, Timings};
use std::sync::Mutex;

#[derive(Default)]
struct Window {
    evictions: Option<u64>,
    moved: Option<u64>,
    first: u64,
    last: u64,
    last_us: u64,
    intervals: Vec<u64>,
    before: Timings,
    after: Timings,
}

impl Window {
    fn record(&mut self, flip: u64, us: u64, times: &Timings) {
        if self.last == 0 {
            self.first = flip;
            self.before = times.clone();
        } else {
            self.intervals.push(us.saturating_sub(self.last_us));
            self.after.clone_from(times);
        }
        self.last = flip;
        self.last_us = us;
    }

    fn report(mut self) -> Option<String> {
        let n = self.intervals.len();
        let total: u64 = self.intervals.iter().sum();
        if total == 0 { return None; }
        self.intervals.sort_unstable();
        let ms = |pct: usize| self.intervals[(n * pct).div_ceil(100) - 1] as f64 / 1000.0;
        let mut rows = Vec::new();
        for (name, (count, duration)) in self.after {
            let (c, d) = self.before.get(name).copied().unwrap_or_default();
            if count > c { rows.push((duration.saturating_sub(d), name, count - c)); }
        }
        rows.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let cpu = rows.into_iter().map(|(d, name, count)| format!(
            "{name} {:.2}/flip {:.3} ms/flip", count as f64 / n as f64, d.as_secs_f64() * 1000.0 / n as f64
        )).collect::<Vec<_>>().join("; ");
        Some(format!("native movie flips {}..{} ({n} intervals) {:.2} flips/s p50 {:.2} ms p95 {:.2} ms\nnative movie CPU: {cpu}",
            self.first, self.last, n as f64 * 1e6 / total as f64, ms(50), ms(95)))
    }
}

// Global device totals, so an eviction here may also belong to a different client.
fn counter(dev: &super::Device, id: u32) -> Option<u64> {
    let mut value = 0u64;
    // SAFETY: AMDGPU_INFO_VRAM_USAGE, AMDGPU_INFO_NUM_BYTES_MOVED and AMDGPU_INFO_NUM_EVICTIONS return one u64.
    let rc = unsafe { (dev.drm.f.amdgpu_query_info)(dev.dev, id, 8, (&mut value as *mut u64).cast()) };
    (rc == 0).then_some(value)
}

fn delta(before: &Timings, after: &Timings, key: &str) -> (u64, u128) {
    let (c, d) = after.get(key).copied().unwrap_or_default();
    let (n, t) = before.get(key).copied().unwrap_or_default();
    (c.saturating_sub(n), d.saturating_sub(t).as_micros())
}

#[test]
fn tail_deltas_exclude_startup_and_absent_work() {
    let t = |n| std::time::Duration::from_micros(n);
    let a = Timings::from([("wait", (5, t(111)))]);
    let b = Timings::from([("wait", (9, t(144))), ("read", (1, t(80000)))]);
    assert_eq!(delta(&a, &b, "read"), (1, 80000));
    assert_eq!(delta(&a, &b, "wait"), (4, 33));
    assert_eq!(delta(&a, &b, "miss"), (0, 0));
}

pub(super) fn sample(playing: bool, flip: u64, us: u64, dev: &super::Device) {
    static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
    let mut state = WINDOW.lock().unwrap();
    if playing {
        let w = state.get_or_insert_with(Window::default);
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var("DS_NATIVE_VRAM_TRACE").as_deref() == Ok("1")) {
            let evictions = counter(dev, 0x18);
            let used = counter(dev, 0x10);
            let moved = counter(dev, 0x0f);
            let times = TIMES.lock().unwrap().clone();
            if w.last != 0 {
                let prev = if w.intervals.is_empty() { &w.before } else { &w.after };
                let d = |k| delta(prev, &times, k);
                let ev = w.evictions.zip(evictions).and_then(|(a, b)| b.checked_sub(a));
                let bytes = w.moved.zip(moved).and_then(|(a, b)| b.checked_sub(a));
                eprintln!("native tail {}..{} us={} bar={:?} private={:?} miss={:?} table={:?} evictions={ev:?} used={used:?} moved={bytes:?}",
                    w.last, flip, us.saturating_sub(w.last_us), d("shadow: CPU retile from VRAM"),
                    d("shadow: private wait"), d("table: program miss"), d("table_for"));
            }
            w.evictions = evictions;
            w.moved = moved;
            w.record(flip, us, &times);
        } else {
            w.record(flip, us, &TIMES.lock().unwrap());
        }
    } else if let Some(window) = state.take() {
        drop(state);
        if let Some(report) = window.report() { eprintln!("{report}"); }
    }
}

#[test]
fn movie_excludes_startup_and_reports_nearest_rank_and_cpu_deltas() {
    let mut w = Window::default();
    let mut times = Timings::new();
    for i in 0..=20 {
        times.insert("queue submit", (500 + 3 * i, std::time::Duration::from_millis(100 + i)));
        w.record(100 + i, 500_000 + i * (i + 1) * 500, &times);
    }
    let report = w.report().unwrap();
    assert!(report.contains("100..120 (20 intervals) 95.24 flips/s p50 10.00 ms p95 19.00 ms"));
    assert!(report.contains("queue submit 3.00/flip 1.000 ms/flip"));
}
