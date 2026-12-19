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
    e[k] <= LOG_FIRST || trace
}

/// A step of the title's file submissions (APR), timed.
#[derive(Clone, Copy)]
pub enum Step {
    /// Handed over, until its worker began it.
    Queued,
    /// Its commands run: the reads, and waits its records ask for.
    Run,
    /// A title thread's blocking wait for one. (A title that polls a result or waits for an event
    /// is not seen here.)
    Waited,
}

/// Per `Step` since the last report: times, ns, the longest ns.
static STEPS: Mutex<[[u64; 3]; 3]> = Mutex::new([[0; 3]; 3]);

pub fn time(step: Step, d: std::time::Duration) {
    let ns = d.as_nanos() as u64;
    let mut g = STEPS.lock();
    let e = &mut g[step as usize];
    *e = [e[0] + 1, e[1] + ns, e[2].max(ns)];
}

/// What the last report had: when, and the archive's costs.
static LAST: Mutex<Option<(std::time::Instant, [u64; 4])>> = Mutex::new(None);

/// The line of one window of `secs`: the archive's costs in it and the submissions' steps.
fn window(secs: f64, costs: [u64; 4], steps: [[u64; 3]; 3]) -> String {
    let secs = secs.max(0.001);
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64 / secs;
    let ms = |ns: u64| ns as f64 / 1e6 / secs;
    let step = |name: &str, x: [u64; 3]| format!("{name} {} times, {:.2} ms each, longest {:.1} ms", x[0], x[1] as f64 / 1e6 / x[0].max(1) as f64, x[2] as f64 / 1e6);
    format!(
        "    file i/o in the last {secs:.1} s: archive {:.1} MiB/s stored, {:.1} MiB/s decompressed; per second, over all threads: {:.1} ms in reads, {:.1} ms decompressing; file submissions: {}; {}; {}\n",
        mib(costs[1]),
        mib(costs[3]),
        ms(costs[0]),
        ms(costs[2]),
        step("queued", steps[0]),
        step("run", steps[1]),
        step("waited for by a title thread", steps[2])
    )
}

fn window_status() -> String {
    let now = dsconfig::zar::COSTS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    let steps = std::mem::take(&mut *STEPS.lock());
    let Some((at, was)) = LAST.lock().replace((std::time::Instant::now(), now)) else { return String::new() };
    let mut d = now;
    for (x, w) in d.iter_mut().zip(was) {
        *x = x.saturating_sub(w);
    }
    window(at.elapsed().as_secs_f64(), d, steps)
}

/// One line per API with its busiest extensions (by bytes, then opens).
pub fn status() -> String {
    let g = STATS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut s = String::new();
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
    drop(g);
    s + &window_status()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_window_is_per_second() {
        let s = super::window(2.0, [4_000_000, 2 << 20, 20_000_000, 8 << 20], [[2, 1_000_000, 900_000], [1, 3_000_000, 3_000_000], [0; 3]]);
        assert!(s.contains("archive 1.0 MiB/s stored, 4.0 MiB/s decompressed"), "{s}");
        assert!(s.contains("2.0 ms in reads, 10.0 ms decompressing"), "{s}");
        assert!(s.contains("queued 2 times, 0.50 ms each, longest 0.9 ms"), "{s}");
        assert!(s.contains("waited for by a title thread 0 times, 0.00 ms each"), "{s}");
    }
}
