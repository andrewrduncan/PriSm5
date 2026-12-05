//! Marker census (`DS_MARKER_CENSUS=1`, diagnosis): the title's own GPU debug markers
//! (`PUSH_MARKER` / `SET_MARKER` private packets, the CP's marker stack) name its passes. Every
//! draw and dispatch is counted under its queue and the innermost markers, with the wall time
//! its packet took to record (`Cp::packet`): which passes the frame's commands belong to, and
//! which of them are costly to record (the stutter's most frequent cause is graphics waiting on a
//! compute queue's recording; a native renderer needs the pass inventory).
//!
//! Counts go into a table per thread, merged into the shared one every `FLUSH` commands and read
//! by the status report (`line`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Commands a thread counts before merging into the shared table.
const FLUSH: u32 = 2048;
/// Markers kept from the innermost.
const DEPTH: usize = 3;
/// Rows the report prints.
const ROWS: usize = 40;

/// [draws, dispatches, ns recording, longest ns].
type Counts = [u64; 4];

static SHARED: parking_lot::Mutex<Option<HashMap<(String, String), Counts>>> = parking_lot::Mutex::new(None);
static COMMANDS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static LOCAL: RefCell<(HashMap<(String, String), Counts>, u32)> = RefCell::new((HashMap::new(), 0));
}

/// The census is on (`DS_MARKER_CENSUS=1`).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MARKER_CENSUS").ok().as_deref() == Some("1"))
}

/// A queue's name without its worker suffix (`gpu-gfx-par3` -> `gpu-gfx`).
fn queue_of(name: &str) -> &str {
    match name.rfind("-par") {
        Some(i) if name[i + 4..].bytes().all(|b| b.is_ascii_digit()) => &name[..i],
        _ => name,
    }
}

/// The innermost `DEPTH` markers, outermost first ("(none)" without any).
fn path_of(markers: &[String]) -> String {
    if markers.is_empty() {
        return "(none)".into();
    }
    let from = markers.len().saturating_sub(DEPTH);
    let mut s = markers[from..].join(" > ");
    if s.len() > 120 {
        let mut cut = 120;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
    s
}

/// A draw or dispatch recorded on queue `name` under `markers` in `ns`.
pub fn record(name: &str, markers: &[String], dispatch: bool, ns: u64) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let c = l.0.entry((queue_of(name).to_string(), path_of(markers))).or_default();
        c[dispatch as usize] += 1;
        c[2] += ns;
        c[3] = c[3].max(ns);
        l.1 += 1;
        if l.1 >= FLUSH {
            l.1 = 0;
            let mine = std::mem::take(&mut l.0);
            merge(mine);
        }
    });
    COMMANDS.fetch_add(1, Ordering::Relaxed);
}

fn merge(mine: HashMap<(String, String), Counts>) {
    let mut g = SHARED.lock();
    let t = g.get_or_insert_with(HashMap::new);
    for (k, v) in mine {
        let c = t.entry(k).or_default();
        for i in 0..3 {
            c[i] += v[i];
        }
        c[3] = c[3].max(v[3]);
    }
}

/// The rows of `table` with the most recording time, formatted.
fn report(table: &HashMap<(String, String), Counts>, rows: usize) -> String {
    let mut v: Vec<(&(String, String), &Counts)> = table.iter().collect();
    v.sort_by(|a, b| b.1[2].cmp(&a.1[2]));
    let total: u64 = table.values().map(|c| c[2]).sum::<u64>().max(1);
    let mut s = String::new();
    for ((q, path), c) in v.into_iter().take(rows) {
        let n = (c[0] + c[1]).max(1);
        s.push_str(&format!(
            "      {:>5.1}% {:>9.1} ms  {:>8} draws {:>8} dispatches  {:>6.1} us each, longest {:>7.2} ms  {q}: {path}\n",
            100.0 * c[2] as f64 / total as f64,
            c[2] as f64 / 1e6,
            c[0],
            c[1],
            c[2] as f64 / n as f64 / 1e3,
            c[3] as f64 / 1e6
        ));
    }
    s
}

/// Status part ("" when off): the passes with the most recording time so far (threads' tables
/// not yet merged excluded).
pub fn line() -> String {
    if !on() {
        return String::new();
    }
    let g = SHARED.lock();
    let Some(t) = g.as_ref() else { return String::new() };
    format!("    marker census (`DS_MARKER_CENSUS`): {} commands, {} queue/marker rows; by recording time:\n{}", COMMANDS.load(Ordering::Relaxed), t.len(), report(t, ROWS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queues_and_paths() {
        assert_eq!(queue_of("gpu-gfx-par3"), "gpu-gfx");
        assert_eq!(queue_of("gpu-acb0x50-par12"), "gpu-acb0x50");
        assert_eq!(queue_of("gpu-acb0x50"), "gpu-acb0x50");
        assert_eq!(queue_of("gpu-parse"), "gpu-parse");
        assert_eq!(path_of(&[]), "(none)");
        let m: Vec<String> = ["Frame", "Scene", "Shadows", "Cascade 2"].iter().map(|s| s.to_string()).collect();
        assert_eq!(path_of(&m), "Scene > Shadows > Cascade 2");
        let long = vec!["é".repeat(100)];
        assert!(path_of(&long).len() <= 120);
    }

    #[test]
    fn report_orders_by_time() {
        let mut t = HashMap::new();
        t.insert(("gpu-gfx".to_string(), "A".to_string()), [10, 0, 1_000_000, 200_000]);
        t.insert(("gpu-acb0x50".to_string(), "B".to_string()), [0, 5, 3_000_000, 900_000]);
        let r = report(&t, 10);
        let (a, b) = (r.find(": A").unwrap(), r.find(": B").unwrap());
        assert!(b < a, "{r}");
        assert!(r.contains("75.0%"), "{r}");
    }
}
