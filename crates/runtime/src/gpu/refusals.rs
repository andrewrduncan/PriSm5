//! Programs this build refuses (`shaders::refused`), kept for its next sessions
//! (`shader-refused.txt` beside the learned specs, `precompile::set_store`).
//!
//! Whether a program is refused is known only once it is analysed whole: six compute programs of
//! GTA VI cost one queue 70 ms where its film begins, 34 ms the dearest, in every session, to be
//! turned down. A list is good for one translator and one set of rules (`RULES`, the source that
//! refuses): another build finds none and makes its own, so a program it has learned to run is
//! never held back. Not used or written with a switch set that changes plans or the rules.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The translator's source and that of the rules (build.rs).
const RULES: &str = concat!("PRISM5-REFUSED1 ", env!("PRISM5_REFUSAL_RULES"));
const SWITCHES: [&str; 3] = ["DS_PICKED_WRITES", "DS_RUNTIME_BUFFER_WRITES", "DS_GPU_LENGTHS"];

/// By plan key: the microseconds its analysis took, and why it is refused.
type List = HashMap<u64, (u64, String)>;
static STATE: OnceLock<(std::path::PathBuf, Mutex<List>)> = OnceLock::new();
/// [Programs refused from the list, the us their analyses took when it was made, programs
/// analysed and then refused, the us that took].
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static TOLD: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

fn head() -> String {
    format!("{RULES} {}", rdna::SOURCE_HASH)
}

fn line(key: u64, us: u64, why: &str) -> String {
    let rest = format!("{key:016x} {us} {why}");
    format!("R {:016x} {rest}", super::precompile::fnv64(rest.as_bytes()))
}

fn encode(head: &str, l: &List) -> String {
    let mut lines: Vec<String> = l.iter().map(|(k, (us, why))| line(*k, *us, why)).collect();
    lines.sort_unstable();
    lines.iter().fold(format!("{head}\n"), |s, l| s + l + "\n")
}

/// The list of `text` if it is one of `head`, without the lines that are torn.
fn parse(head: &str, text: &str) -> List {
    let mut lines = text.lines();
    if lines.next() != Some(head) {
        return List::new();
    }
    lines
        .filter_map(|l| {
            let (h, rest) = l.strip_prefix("R ")?.split_once(' ')?;
            if u64::from_str_radix(h, 16).ok()? != super::precompile::fnv64(rest.as_bytes()) {
                return None;
            }
            let mut w = rest.splitn(3, ' ');
            Some((u64::from_str_radix(w.next()?, 16).ok()?, (w.next()?.parse().ok()?, w.next()?.to_string())))
        })
        .collect()
}

/// Opens the list in `dir` (once, at startup).
pub fn open(dir: &std::path::Path) {
    if super::trcache::translator_switch().is_some() || SWITCHES.iter().any(|v| std::env::var_os(v).is_some()) {
        return;
    }
    let path = dir.join("shader-refused.txt");
    let l = std::fs::read_to_string(&path).map(|t| parse(&head(), &t)).unwrap_or_default();
    let _ = STATE.set((path, Mutex::new(l)));
}

/// Why an earlier session refused the plan `key`, if it did.
pub fn known(key: u64) -> Option<String> {
    let (us, why) = STATE.get()?.1.lock().get(&key).cloned()?;
    if TOLD.lock().get_or_insert_with(Default::default).insert(key) {
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(us, Relaxed);
    }
    Some(why)
}

/// The plan `key`, analysed in `took`, is refused for `why`.
pub fn note(key: u64, took: std::time::Duration, why: &str) {
    let us = took.as_micros() as u64;
    STATS[2].fetch_add(1, Relaxed);
    STATS[3].fetch_add(us, Relaxed);
    let Some((path, list)) = STATE.get() else { return };
    if why.contains(['\n', '\r']) || list.lock().insert(key, (us, why.to_string())).is_some() {
        return;
    }
    super::aside::later(move || {
        let text = encode(&head(), &list.lock());
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, path)).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    });
}

pub fn status() -> String {
    let [known, saved, made, took] = [0, 1, 2, 3].map(|i| STATS[i].load(Relaxed));
    if known + made == 0 {
        return String::new();
    }
    format!("    programs refused: {known} by an earlier session's list (their analyses took {:.1} ms then), {made} after their analysis ({:.1} ms)\n", saved as f64 / 1e3, took as f64 / 1e3)
}

#[cfg(test)]
#[test]
fn a_list_of_refused_programs_is_good_for_its_own_build() {
    let l: List = [(0x12, (34_100, "resource 43 is written through a descriptor picked from a list".to_string())), (u64::MAX, (7, "a b  c".to_string()))].into();
    let text = encode("H 1", &l);
    assert_eq!(parse("H 1", &text), l);
    // Another translator's or other rules': none of it.
    assert!(parse("H 2", &text).is_empty() && parse("H 1", "").is_empty());
    // A torn or changed line is left out, the others stay.
    assert_eq!(parse("H 1", &text[..text.len() - 3]).len(), 1);
    assert_eq!(parse("H 1", &text.replace("resource 43", "resource 44")).len(), 1);
}
