//! File traffic of the title by API and file extension (diagnostics: what it
//! loads and streams, e.g. texture chunks). The first few events of each
//! (API, extension, kind) are logged by the callers; `status()` joins the
//! status report.

use parking_lot::Mutex;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub enum What {
    /// A file opened (kernel) or a path resolved to an id (APR).
    Open,
    Read,
    /// An open or resolve that failed.
    Fail,
}

/// (API, extension) -> [opened, reads, bytes read, failed].
static STATS: Mutex<Option<HashMap<(&'static str, String), [u64; 4]>>> = Mutex::new(None);

// Optional per-file APR size distribution for choosing a future archive
// profile from actual streaming behaviour. Counts logical requested bytes.
const READ_SIZE_LIMITS: [u64; 4] = [64 << 10, 256 << 10, 1 << 20, (2 << 20) - 1];
type ReadSizeBins = [[u64; 2]; READ_SIZE_LIMITS.len() + 1];
static APR_READ_HIST: Mutex<Option<HashMap<String, ReadSizeBins>>> = Mutex::new(None);

fn read_hist_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_APR_READ_HIST").ok().as_deref() == Some("1"))
}

fn record_read_size(bins: &mut ReadSizeBins, bytes: u64) {
    let i = READ_SIZE_LIMITS.partition_point(|&limit| limit < bytes);
    bins[i][0] += 1;
    bins[i][1] += bytes;
}

fn read_hist_status() -> String {
    let g = APR_READ_HIST.lock();
    let Some(hist) = g.as_ref() else { return String::new() };
    let mut rows: Vec<_> = hist.iter().collect();
    rows.sort_unstable_by(|a,b| a.0.cmp(b.0));
    let mut s = String::from("    APR_SIZE_HIST buckets count:bytes <=64KiB <=256KiB <=1MiB <2MiB >=2MiB (cumulative)\n");
    for (path, bins) in rows {
        use std::fmt::Write;
        let _ = writeln!(s, "    APR_SIZE_HIST\t{}\t{}",
            path.replace(['\t','\r','\n'], " "),
            bins.iter().map(|[count, bytes]| format!("{count}:{bytes}")).collect::<Vec<_>>().join("\t"));
    }
    s
}

/// Events of one (API, extension, kind) reported to the caller for logging.
const LOG_FIRST: u64 = 8;

fn extension(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(i) if i > 0 => name[i..].to_ascii_lowercase(),
        _ => "(none)".into(),
    }
}

/// `DS_TRACE_IO=<substring>`: every event on a path containing it is
/// reported for logging (e.g. `.ctxc` for texture chunks).
fn traced(path: &str) -> bool {
    static PAT: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PAT.get_or_init(|| std::env::var("DS_TRACE_IO").ok().filter(|p| !p.is_empty())).as_deref().is_some_and(|p| path.contains(p))
}

/// Counts an event; true for the first `LOG_FIRST` of its API, extension
/// and kind and for traced paths (the caller logs those).
pub fn note(api: &'static str, path: &str, what: What, bytes: u64) -> bool {
    let trace = traced(path);
    let mut g = STATS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((api, extension(path))).or_insert([0; 4]);
    let k = match what {
        What::Open => 0,
        What::Read => {
            e[2] += bytes;
            1
        }
        What::Fail => 3,
    };
    e[k] += 1;
    let log = e[k] <= LOG_FIRST || trace;
    drop(g);
    if api == "apr" && matches!(what, What::Read) && read_hist_enabled() {
        let mut hist = APR_READ_HIST.lock();
        let bins = hist.get_or_insert_with(HashMap::new).entry(path.to_owned()).or_default();
        record_read_size(bins, bytes);
    }
    log
}

/// Window counters for APR submissions: count, total ns, maximum ns.
type Timing = [u64; 3];
const APR_WORKERS: usize = 16;
// Millisecond upper bounds, with finer bins around normal streaming times
// and enough range for burst stalls. p99 is an upper bound, capped by max.
const BINS_MS: [u64; 32] = [1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,80,96,128,160,192,256,320,384,512,640,768,1024,1536,2048,4096,8192];
#[derive(Clone, Copy)]
struct Histogram([u64; BINS_MS.len() + 1]);
impl Histogram {
    const EMPTY: Self = Self([0; BINS_MS.len() + 1]);
    fn note(&mut self, d: std::time::Duration) {
        let ns = d.as_nanos() as u64;
        self.0[BINS_MS.partition_point(|&ms| ns > ms * 1_000_000)] += 1;
    }
    fn p99(&self, timing: Timing) -> f64 {
        if timing[0] == 0 { return 0.0; }
        let rank = timing[0] - timing[0] / 100;
        let mut count = 0;
        for (i, n) in self.0.iter().enumerate() {
            count += n;
            if count >= rank {
                return BINS_MS.get(i).map_or(timing[2], |ms| (ms * 1_000_000).min(timing[2])) as f64 / 1e6;
            }
        }
        timing[2] as f64 / 1e6
    }
}
impl Default for Histogram {
    fn default() -> Self { Self::EMPTY }
}


struct Window {
    last: Option<(std::time::Instant, [u64; 4])>,
    steps: [Timing; 3],
    workers: [[Timing; 2]; APR_WORKERS],
    hist: [Histogram; 2],
    worker_hist: [[Histogram; 2]; APR_WORKERS],
}

static WINDOW: Mutex<Window> = Mutex::new(Window { last: None, steps: [[0; 3]; 3], workers: [[[0; 3]; 2]; APR_WORKERS], hist: [Histogram::EMPTY; 2], worker_hist: [[Histogram::EMPTY; 2]; APR_WORKERS] });

fn record(t: &mut Timing, duration: std::time::Duration) {
    let ns = duration.as_nanos() as u64;
    *t = [t[0] + 1, t[1] + ns, t[2].max(ns)];
}

pub fn apr_worker(worker: usize, queued: std::time::Duration, run: std::time::Duration) {
    let mut w = WINDOW.lock();
    record(&mut w.steps[0], queued);
    record(&mut w.steps[1], run);
    record(&mut w.workers[worker][0], queued);
    record(&mut w.workers[worker][1], run);
    w.hist[0].note(queued);
    w.hist[1].note(run);
    w.worker_hist[worker][0].note(queued);
    w.worker_hist[worker][1].note(run);
}

pub fn apr_waited(duration: std::time::Duration) {
    record(&mut WINDOW.lock().steps[2], duration);
}

fn step(name: &str, x: Timing) -> String {
    format!("{name} {} times, {:.2} ms each, longest {:.1} ms", x[0], x[1] as f64 / 1e6 / x[0].max(1) as f64, x[2] as f64 / 1e6)
}

fn window(secs: f64, costs: [u64; 4], steps: [Timing; 3]) -> String {
    let secs = secs.max(0.001);
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64 / secs;
    let ms = |ns: u64| ns as f64 / 1e6 / secs;
    format!(
        "    file i/o in the last {secs:.1} s: archive {:.1} MiB/s stored, {:.1} MiB/s decompressed; per second, over all threads: {:.1} ms in reads, {:.1} ms decompressing; file submissions: {}; {}; {}\n",
        mib(costs[1]), mib(costs[3]), ms(costs[0]), ms(costs[2]),
        step("queued", steps[0]), step("run", steps[1]), step("waited for by a title thread", steps[2])
    )
}

fn thread_lines(secs: f64, mut threads: Vec<(String, [u64; 10])>) -> String {
    let secs = secs.max(0.001);
    // Scoped decode workers are created for individual large reads; group
    // their completed lifetimes by role rather than flooding status with IDs.
    let (mut helpers, mut helper_count) = ([0u64; 10], 0);
    threads.retain(|(name, costs)| {
        if !name.starts_with("zar-decode ") { return true; }
        helper_count += 1;
        for (total, cost) in helpers.iter_mut().zip(costs) { *total += cost; }
        false
    });
    if helper_count != 0 { threads.push((format!("zar-decode ({helper_count} scoped threads)"), helpers)); }
    threads.sort_by_key(|(_, c)| std::cmp::Reverse(c[0] + c[2] + c[4] + c[6] + c[8]));
    let ms = |ns: u64| ns as f64 / 1e6 / secs;
    let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64 / secs;
    let mut s = String::new();
    for (name, c) in threads {
        s.push_str(&format!("    archive thread {name}: read {:.2} ms/s {:.2} MiB/s; zstd {:.2} ms/s {:.2} MiB/s out; stored copy {:.2} ms/s {:.2} MiB/s; GDeflate CPU {:.2} ms/s {:.2} MiB/s; GPU batch {:.2} ms/s {:.2} MiB/s\n", ms(c[0]), mib(c[1]), ms(c[2]), mib(c[3]), ms(c[4]), mib(c[5]), ms(c[6]), mib(c[7]), ms(c[8]), mib(c[9])));
    }
    s
}

fn window_status() -> String {
    // Serialize taking all windows so concurrent status/RPC reports do not
    // consume each other's counters or reverse the elapsed interval.
    let mut w = WINDOW.lock();
    let now = dsconfig::zar::COSTS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    let at = std::time::Instant::now();
    let steps = std::mem::take(&mut w.steps);
    let workers = std::mem::take(&mut w.workers);
    let hist = std::mem::take(&mut w.hist);
    let worker_hist = std::mem::take(&mut w.worker_hist);
    let threads = dsconfig::zar::take_thread_costs();
    let Some((prev_at, prev)) = w.last.replace((at, now)) else { return String::new() };
    drop(w);
    let costs = std::array::from_fn(|i| now[i].saturating_sub(prev[i]));
    let secs = at.duration_since(prev_at).as_secs_f64();
    let mut s = window(secs, costs, steps);
    s.push_str(&format!("    file i/o APR p99 upper bound: queued {:.2} ms, run {:.2} ms\n", hist[0].p99(steps[0]), hist[1].p99(steps[1])));
    for (n, [queued, run]) in workers.into_iter().enumerate() {
        if queued[0] != 0 || run[0] != 0 {
            s.push_str(&format!("    file i/o apr{n}: {}; {}; p99 upper bound queued {:.2} ms, run {:.2} ms\n", step("queued", queued), step("run", run), worker_hist[n][0].p99(queued), worker_hist[n][1].p99(run)));
        }
    }
    s.push_str(&thread_lines(secs, threads));
    if dsconfig::zar::apr_pipeline_enabled() {
        let (bytes, peak, readers) = super::libs::ampr::pipeline_status();
        let (workers, busy, peak_busy) = dsconfig::zar::decode_pool_status();
        s.push_str(&format!("    APR pipeline: {bytes} bytes in flight, peak {peak}; {readers} read-ahead workers busy; archive decode pool {busy}/{workers} busy, peak {peak_busy}\n"));
    }
    #[cfg(gpu_vulkan)]
    if crate::gpu::vk::gdeflate::small_batch_enabled() {
        let (batches, tiles, fallbacks, pending, mean_wait) = crate::gpu::vk::gdeflate::small_batch_status();
        s.push_str(&format!("    GDeflate small batches: {batches} batches, {tiles} tiles, {:.1} tiles/batch, {fallbacks} CPU fallbacks, {pending} pending tiles, {mean_wait:.3} ms mean collection wait (cumulative)\n", tiles as f64 / batches.max(1) as f64));
    }
    s
}

/// One line per API with its busiest extensions (by bytes, then opens).
pub fn status() -> String {
    let g = STATS.lock();
    let mut s = String::new();
    if let Some(m) = g.as_ref() {
        for api in ["apr", "kernel"] {
            let mut v: Vec<(&String, &[u64; 4])> = m.iter().filter(|((a, _), _)| *a == api).map(|((_, e), x)| (e, x)).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(|a, b| b.1[2].cmp(&a.1[2]).then(b.1[0].cmp(&a.1[0])).then(a.0.cmp(b.0)));
            let list: Vec<String> = v
                .iter()
                .take(16)
                .map(|(e, x)| {
                    let fail = if x[3] > 0 { format!(", {} failed", x[3]) } else { String::new() };
                    format!("{e} {} opened, {} reads {:.1} MiB{fail}", x[0], x[1], x[2] as f64 / (1u64 << 20) as f64)
                })
                .collect();
            s.push_str(&format!("    file i/o ({api}): {}\n", list.join("; ")));
        }
    }
    drop(g);
    s + &window_status() + &read_hist_status()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apr_read_size_boundary_histogram() {
        let mut bins = ReadSizeBins::default();
        for size in [1, 64 << 10, (64 << 10) + 1, 256 << 10, (256 << 10) + 1, 1 << 20, (1 << 20) + 1, (2 << 20) - 1, 2 << 20] {
            record_read_size(&mut bins, size);
        }
        assert_eq!(bins.map(|b| b[0]), [2, 2, 2, 2, 1]);
        assert_eq!(bins[4][1], 2 << 20);
    }


    #[test]
    fn p99_is_an_upper_bound_without_overstating_max() {
        let mut h = Histogram::EMPTY;
        let mut timing = [0; 3];
        for ms in (1..=100).chain([917]) {
            let d = std::time::Duration::from_millis(ms);
            h.note(d);
            record(&mut timing, d);
        }
        assert_eq!(h.p99(timing), 128.0);
        let mut h = Histogram::EMPTY;
        let mut t = [0; 3];
        let d = std::time::Duration::from_micros(123);
        h.note(d); record(&mut t, d);
        assert_eq!(h.p99(t), 0.123);
    }

    #[test]
    fn window_reports_rates_and_worker_timing() {
        let s = window(2.0, [4_000_000, 2 << 20, 20_000_000, 8 << 20], [[2, 1_000_000, 900_000], [1, 3_000_000, 3_000_000], [0; 3]]);
        assert!(s.contains("archive 1.0 MiB/s stored, 4.0 MiB/s decompressed"), "{s}");
        assert!(s.contains("2.0 ms in reads, 10.0 ms decompressing"), "{s}");
        assert!(s.contains("queued 2 times, 0.50 ms each, longest 0.9 ms"), "{s}");
        let s = thread_lines(2.0, vec![("apr0 ThreadId(1)".into(), [4_000_000, 2<<20, 20_000_000, 8<<20, 2_000_000, 1<<20, 4_000_000, 2<<20, 8_000_000, 4<<20]), ("zar-decode ThreadId(2)".into(), [0, 0, 4_000_000, 2<<20, 0, 0, 0, 0, 0, 0]), ("zar-decode ThreadId(3)".into(), [0, 0, 6_000_000, 4<<20, 0, 0, 0, 0, 0, 0])]);
        assert!(s.contains("apr0 ThreadId(1): read 2.00 ms/s 1.00 MiB/s; zstd 10.00 ms/s 4.00 MiB/s out; stored copy 1.00 ms/s 0.50 MiB/s"));
        assert!(s.contains("GDeflate CPU 2.00 ms/s 1.00 MiB/s; GPU batch 4.00 ms/s 2.00 MiB/s"));
        assert!(s.contains("zar-decode (2 scoped threads): read 0.00 ms/s 0.00 MiB/s; zstd 5.00 ms/s 3.00 MiB/s out"));
    }
}
