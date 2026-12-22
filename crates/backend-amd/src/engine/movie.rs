//! Per-movie deltas between the first and last presentations while Bink is active.
//! The regular 300-flip counters and the runtime's frametimes window stay intact.
use super::{TIMES, Timings};
use std::sync::Mutex;

#[derive(Default)]
struct Window {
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

pub(super) fn sample(playing: bool, flip: u64, us: u64) {
    static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
    let mut state = WINDOW.lock().unwrap();
    if playing {
        state.get_or_insert_with(Window::default).record(flip, us, &TIMES.lock().unwrap());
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
