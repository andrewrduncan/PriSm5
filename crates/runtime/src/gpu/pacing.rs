//! Frame pacing: the intervals between presented flips (host time at the
//! vblank that shows each frame), for the `frametimes` control command
//! (statistics since the last one; flips/s alone hide stalls and uneven
//! frames), with the window's hitches by cause (`gpu::hitch`) and other
//! processes' load on the machine meanwhile (`hostload`).

use parking_lot::Mutex;

/// The vblank period the intervals are counted in (60 Hz).
const VBLANK_US: f64 = 1_000_000.0 / 60.0;

struct State {
    /// The last flip's time (us) and number.
    last: Option<(u64, u64)>,
    /// Intervals since the window began: (us, number of the flip ending it).
    intervals: Vec<(u32, u64)>,
    capture: Option<FrameWindow>,
}

static STATE: Mutex<State> = Mutex::new(State { last: None, intervals: Vec::new(), capture: None });

fn epoch_ns() -> u128 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() }

struct FrameWindow {
    count: usize,
    first: Option<(u64, u64)>,
    previous: u64,
    begin_epoch_ns: u128,
    end_epoch_ns: u128,
    rows: Vec<(u64, u64)>,
}
impl FrameWindow {
    fn new(count: usize) -> Self { Self { count, first: None, previous: 0, begin_epoch_ns: 0, end_epoch_ns: 0, rows: Vec::with_capacity(count) } }
    fn flip(&mut self, n: u64, us: u64) -> bool {
        if self.first.is_none() { self.first = Some((n, us)); self.begin_epoch_ns = epoch_ns(); }
        else { self.rows.push((n, us.saturating_sub(self.previous))); }
        self.previous = us;
        let done = self.rows.len() == self.count;
        if done { self.end_epoch_ns = epoch_ns(); }
        done
    }
    fn save(self) {
        std::thread::spawn(move || {
            let (first, begin) = self.first.unwrap();
            let last = self.rows.last().unwrap().0;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !super::hitch::capture_ready(last) && std::time::Instant::now() < deadline { std::thread::sleep(std::time::Duration::from_millis(20)); }
            let gpu: Vec<_> = super::hitch::capture_take().into_iter().filter(|r| self.rows.binary_search_by_key(&r.0, |r| r.0).is_ok()).collect();
            let complete = gpu.len() == self.count && gpu.iter().all(|r| r.2);
            let data = serde_json::json!({"first_boundary_flip":first,"last_flip":last,"begin_process_us":begin,"end_process_us":self.previous,
                "count":self.count,"begin_epoch_ns":self.begin_epoch_ns,"end_epoch_ns":self.end_epoch_ns,"frame_flip_us":self.rows,"gpu_flip_busy_us_complete":gpu,"gpu_complete":complete,
                "note":"GPU busy is the union of timestamp spans clipped to each presented interval. Missing or incomplete GPU rows invalidate a GPU speed verdict."});
            if let Some(dir) = crate::run_dir() {
                let path = dir.join(format!("frame-window-{first}.json"));
                if let Err(e) = std::fs::write(&path, data.to_string()) { crate::warn!("frame window: {e}"); }
                else { crate::info!("frame window: {} intervals, GPU complete {complete}, -> {}", self.count, path.display()); }
            }
        });
    }
}

/// Arm an exact presented-frame interval independently of ordinary `frametimes` resets.
/// Serialization happens after the measured interval, once the existing GPU timestamps arrive.
pub fn capture(count: usize) -> Result<(), String> {
    if !(1..=60000).contains(&count) { return Err("frame window count must be 1..60000".into()); }
    let mut s = STATE.lock();
    if s.capture.is_some() { return Err("a frame window is already armed".into()); }
    super::hitch::capture_begin()?;
    s.capture = Some(FrameWindow::new(count));
    Ok(())
}

/// Flip `n` was presented at `us` (the title's process time, which stands still in a pause).
pub fn note_flip(n: u64, us: u64) {
    let mut s = STATE.lock();
    if let Some((t, _)) = s.last {
        let d = us.saturating_sub(t).min(u32::MAX as u64) as u32;
        if s.intervals.len() < 1 << 20 {
            s.intervals.push((d, n));
        }
    }
    s.last = Some((us, n));
    let complete = s.capture.as_mut().is_some_and(|w| w.flip(n, us));
    let window = if complete { s.capture.take() } else { None };
    drop(s);
    crate::perfhud::note_flip(us);
    super::hitch::flip(n);
    super::fe2::census_sample();
    super::pagetable::page_in_misses();
    super::pagetable::retry_leaves();
    super::pagetable::note_regions();
    super::pagetable::count_lookups();
    crate::hle::libs::missing::flip_events(n);
    if let Some(window) = window { window.save(); }
}

/// The window's statistics (one line), and a new window.
pub fn report_and_reset() -> String {
    let iv = std::mem::take(&mut STATE.lock().intervals);
    let hitches = super::hitch::window_report_and_reset();
    let gpu = super::hitch::gpu_window_clause();
    let host = crate::hostload::window_report_and_reset() + &crate::displayclock::window_clause() + &super::shaders::lean_memo_window() + &super::images::tex_census_window() + &super::firsttex::window_clause();
    #[cfg(gpu_metal)]
    let passes = super::hal::metal::backend::gpu::passes_clause(iv.len() as u64) + &super::hal::metal::backend::gpu::quiet_clause(iv.len() as u64);
    #[cfg(not(gpu_metal))]
    let passes = String::new();
    let cpu = passes + &super::threadcpu::frames_window_clause(iv.len() as u64) + &super::threadcpu::frames_detail_clause(iv.len() as u64) + &super::exec::title_barriers_clause(iv.len() as u64) + &super::cp::past_wait_window_clause(iv.len() as u64);
    if iv.is_empty() {
        return "no flips".into();
    }
    let mut ms: Vec<f64> = iv.iter().map(|&(d, _)| d as f64 / 1000.0).collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = ms.len();
    let pct = |p: f64| ms[((p / 100.0 * n as f64).ceil() as usize).clamp(1, n) - 1];
    let total: f64 = ms.iter().sum();
    let median = pct(50.0);
    // Stalls: intervals over twice the median.
    let stalls: Vec<f64> = ms.iter().copied().filter(|&x| x > 2.0 * median).collect();
    // Intervals by vblanks shown (1 = 60 fps).
    let mut by = [0u64; 9];
    for &(d, _) in &iv {
        let v = ((d as f64 / VBLANK_US).round() as usize).clamp(1, 9);
        by[v - 1] += 1;
    }
    let by: Vec<String> = by.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(i, c)| format!("{}{}:{c}", i + 1, if i == 8 { "+" } else { "" })).collect();
    let mut worst = iv.clone();
    worst.sort_by(|a, b| b.0.cmp(&a.0));
    let worst: Vec<String> = worst.iter().take(5).map(|&(d, f)| format!("{:.0} ms (flip {f})", d as f64 / 1000.0)).collect();
    format!(
        "{n} intervals, {:.2} flips/s; ms mean {:.1}, p50 {:.1}, p90 {:.1}, p99 {:.1}, max {:.1}; by vblanks {}; stalls (>2x median) {} ({:.0} ms); worst {}; {hitches}{gpu}{cpu}{host}",
        n as f64 * 1000.0 / total,
        total / n as f64,
        median,
        pct(90.0),
        pct(99.0),
        ms[n - 1],
        by.join(" "),
        stalls.len(),
        stalls.iter().sum::<f64>(),
        worst.join(", ")
    )
}

/// Start/end an isolated relay interval, excluding the gap before its first flip.
#[cfg(unix)]
pub fn take_intervals() -> Vec<(u32, u64)> {
    let mut s = STATE.lock();
    s.last = None;
    std::mem::take(&mut s.intervals)
}

#[cfg(test)]
mod frame_window_tests {
    use super::FrameWindow;
    #[test]
    fn exact_window_excludes_the_gap_before_arming_and_keeps_each_presented_interval() {
        let mut w = FrameWindow::new(3);
        assert!(!w.flip(40, 9000));
        assert!(!w.flip(41, 9100));
        assert!(!w.flip(43, 9400));
        assert!(w.flip(44, 9450));
        assert_eq!(w.first, Some((40, 9000)));
        assert_eq!(w.rows, [(41, 100), (43, 300), (44, 50)]);
    }
}
