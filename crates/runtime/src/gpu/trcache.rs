//! Translations kept across runs (`<cache>/translations/<translator hash>/
//! <plan key>-<spec hash>.tr`, deflated). A warm boot translated every
//! program the title loads again: ~75 s of the precompile threads' CPU a
//! boot besides their pipelines' creation, and an area's new programs at
//! its arrival (FINDINGS.md 2026-11-04 afternoon). A translation's output
//! depends only on the program's code and analysis (the plan key holds its
//! code hash and user-data layout), the spec (its hash; the program's
//! address is not in it: `Spec::code_base`) and the translator's code
//! (`rdna::SOURCE_HASH` names the store; stores of other hashes stay beside
//! it up to `OTHER_STORES_BYTES`). Off while a switch the translator reads from the
//! environment is set (`TRANSLATOR_ENV`); `DS_TRCACHE=0`: off.
//! `DS_TRCACHE_VERIFY=1`: each translation loaded is made again and compared
//! (status line).
//!
//! Loads ahead of use ([`preload`]): a load is a file read, an inflate and a decode of up to
//! 3.7 MiB of SPIR-V, 1 to 12 ms on the thread that records the draw (GTA VI's frame
//! breakdown of 2026-12-20: ~2,200 loads a run, 11.6 ms each in game). Each run writes the
//! names it loads, in order (`order.new`, `order.lst` at the next start); the next run's
//! `trcache-preload` threads decode them in that order from startup on, keeping at most
//! `DS_TRCACHE_PRELOAD_MB` (256) decoded and not yet taken, and [`load`] takes a decoded one
//! in microseconds. `DS_TRCACHE_PRELOAD=0`: off.

use parking_lot::{Condvar, Mutex};
use rdna::translate::{Binding, BindingKind, Output};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR: OnceLock<PathBuf> = OnceLock::new();

const MAGIC: &[u8; 8] = b"DSTRANS4";

/// Environment switches the translator reads (`rdna`; the dumps write files
/// while translating): any of them set keeps the store off.
pub(crate) const TRANSLATOR_ENV: [&str; 40] = [
    "DS_VS_FIRST_LANE",
    "DS_WAVE_SG_READS",
    "DS_FF1_PROVED",
    "DS_WIDE_EXEC_BLOCKS",
    "DS_SCC_VALUES",
    "DS_NATIVE_MASKS_PARTS",
    "DS_TR_PICK",
    "DS_LANE_LOOPS",
    "DS_PAGE_RUNS",
    "DS_LANE_FAST",
    "DS_WATERFALL_LANES",
    "DS_SPILL_LANES",
    "DS_WATCHDOG_VGPRS",
    "DS_WAVE_SUBGROUPS",
    "DS_SUBGROUP_VOTES",
    "DS_BARRIER_DIAG",
    "DS_BARRIER_CENSUS",
    "DS_FUNNEL_LOADS",
    "DS_EXEC_CONSTS",
    "DS_XCHG_SLOTS",
    "DS_EXEC_PARTIAL",
    "DS_LOOP_LIMIT",
    "DS_LOCKSTEP",
    "DS_LOCKSTEP_OFF",
    "DS_MASKED_SKIP",
    "DS_MASK_VALUES",
    "DS_SGWAVE",
    "DS_WAVEMASK",
    "DS_TR_OPS16",
    "DS_TR_NATIVE_F16",
    "DS_TR_PKRTZ",
    "RDNA_KNOWN_ACTIVE",
    "RDNA_LANE_GUARDS",
    "RDNA_SGPR_UBO",
    "RDNA_SG_APPENDS",
    "RDNA_KERNEL_DUMP",
    "RDNA_MARKS_DUMP",
    "RDNA_RT_FORMAT_DUMP",
    "RDNA_D3OR2D_DUMP",
    "RDNA_SKIP_ATOMIC64",
];

/// [loaded, their ns, stored, bytes stored, not in the store, unreadable,
/// verified equal, verified different, ns reading the file, loads over 5 ms].
static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Translations stored (new) so far: the self-play's per-step yield (`prepplay`).
pub fn stored_count() -> u64 {
    STATS[2].load(Ordering::Relaxed)
}

/// Work waiting for the `trcache-write` thread.
enum Job {
    /// A translation: its file and its encoding (deflated there).
    Entry(PathBuf, Vec<u8>),
    /// A line added to the end of a text file of the store (`append`).
    Line(PathBuf, String),
}
static QUEUE: Mutex<Vec<Job>> = Mutex::new(Vec::new());
static QUEUED: Condvar = Condvar::new();
static PENDING: AtomicU64 = AtomicU64::new(0);

/// The first translator switch set in the environment (`TRANSLATOR_ENV`):
/// translations then differ from the stores' under the same keys, so the
/// translation store is off and the pipeline store (keyed by program and
/// spec, not by the SPIR-V) is off too unless `DS_PIPELINE_DIR` names one.
pub fn translator_switch() -> Option<&'static str> {
    TRANSLATOR_ENV.iter().copied().find(|v| std::env::var_os(v).is_some())
}

/// Translations decoded ahead of their use, by file name, and their size; the names taken
/// or loaded directly this run (never decoded ahead after that).
#[derive(Default)]
struct Ready {
    map: std::collections::HashMap<String, Output>,
    bytes: usize,
    used: std::collections::HashSet<String>,
    /// The kept lists of loads, the last run's first (`ORDER_FILES`), each with its names;
    /// the one being decoded, the next name of it, and a count that changes when another list
    /// is taken (what was decoded for the list before is dropped).
    lists: Vec<(Vec<String>, std::collections::HashSet<String>)>,
    active: usize,
    next: usize,
    epoch: u64,
    /// This run's loads found in each list, and how often the list was changed.
    votes: [u32; ORDER_FILES.len()],
    changes: u32,
    /// `tune store_ahead`: files being decoded for a run's programs (`want`), those a load waits
    /// for, and those decoded so, with when and their size: a budget of their own
    /// (`WANT_BYTES`, not the read-ahead's `bytes`), and dropped when nobody took them for
    /// `WANT_KEEP` (a program has up to `WANT_FILES` files decoded, one or two are taken).
    flight: std::collections::HashSet<String>,
    waiting: std::collections::HashSet<String>,
    wanted: std::collections::HashMap<String, (std::time::Instant, usize)>,
    wanted_bytes: usize,
}

/// `tune store_ahead`: the room for files decoded for a run's programs, and how long one waits
/// to be taken.
const WANT_BYTES: usize = 64 << 20;
const WANT_KEEP: std::time::Duration = std::time::Duration::from_secs(20);

/// The wanted files decoded `WANT_KEEP` or longer before `now`, oldest first.
fn expired(wanted: &std::collections::HashMap<String, (std::time::Instant, usize)>, now: std::time::Instant) -> Vec<String> {
    let mut v: Vec<(std::time::Instant, &String)> = wanted.iter().filter(|(_, (t, _))| now.duration_since(*t) >= WANT_KEEP).map(|(n, (t, _))| (*t, n)).collect();
    v.sort_unstable();
    v.into_iter().map(|(_, n)| n.clone()).collect()
}

#[test]
fn wanted_files_nobody_took_for_twenty_seconds_go_oldest_first() {
    let t0 = std::time::Instant::now();
    let at = |s: u64| t0 + std::time::Duration::from_secs(s);
    let w: std::collections::HashMap<String, (std::time::Instant, usize)> = [("b", at(5)), ("a", at(0)), ("c", at(30))].into_iter().map(|(n, t)| (n.to_string(), (t, 1))).collect();
    assert_eq!(expired(&w, at(19)), Vec::<String>::new());
    assert_eq!(expired(&w, at(25)), ["a", "b"]);
    assert_eq!(expired(&w, at(60)), ["a", "b", "c"]);
}

/// Drops the files decoded for runs that nobody took within `WANT_KEEP` (counted).
fn expire_wanted(r: &mut Ready) {
    for n in expired(&r.wanted, std::time::Instant::now()) {
        if let Some((_, size)) = r.wanted.remove(&n) {
            r.map.remove(&n);
            r.wanted_bytes = r.wanted_bytes.saturating_sub(size);
            WANT_STATS[6].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The lists of loads kept in a store's directory: the last run's, and those of up to two
/// runs before it that loaded other files (another set of translation switches, another
/// title's area: runs that alternate between two sets each find their own list).
const ORDER_FILES: [&str; 3] = ["order.lst", "order.1", "order.2"];

static READY: Mutex<Option<Ready>> = Mutex::new(None);
static TAKEN: Condvar = Condvar::new();
/// This run's loads in order, appended to `order.new`.
static ORDER: Mutex<Option<std::fs::File>> = Mutex::new(None);
/// [decoded ahead, taken from those, their decode ns, names in the list being decoded, times
/// another kept list was taken].
static DECODED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn preload_mb() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("DS_TRCACHE_PRELOAD").ok().as_deref() {
        Some("0") => 0,
        _ => std::env::var("DS_TRCACHE_PRELOAD_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(256),
    })
}

/// (plan key, spec hash) of a store file's name.
fn keys_of(name: &str) -> Option<(u64, u64)> {
    let stem = name.strip_suffix(".tr")?;
    let mut it = stem.split('-');
    Some((u64::from_str_radix(it.next()?, 16).ok()?, u64::from_str_radix(it.next()?, 16).ok()?))
}

/// Starts the loads ahead of use (module notes): last run's list (`order.new`) takes the
/// place of the kept list most of its names are in (unless it is much shorter: a run that
/// ended early), or becomes a list of its own, the newest (`ORDER_FILES`); this run's begins,
/// and the threads decode the newest list in order until this run's loads show another list
/// to be the one (`take_ahead`).
fn preload(dir: &std::path::Path) {
    if preload_mb() == 0 {
        return;
    }
    let new = dir.join("order.new");
    let lines = |p: &std::path::Path| {
        // (A name once: a list may repeat one a run loaded for two programs.)
        let mut seen = std::collections::HashSet::new();
        std::fs::read_to_string(p).map(|s| s.lines().filter(|l| keys_of(l).is_some() && seen.insert(l.to_string())).map(str::to_string).collect::<Vec<_>>()).unwrap_or_default()
    };
    let last = lines(&new);
    let mut kept: Vec<Vec<String>> = ORDER_FILES.iter().map(|f| lines(&dir.join(f))).filter(|l| !l.is_empty()).collect();
    let before = kept.clone();
    kept_with(&mut kept, last);
    if kept != before {
        for (k, f) in ORDER_FILES.iter().enumerate() {
            match kept.get(k) {
                Some(l) => {
                    let _ = std::fs::write(dir.join(f), l.join("\n") + "\n");
                }
                None => {
                    let _ = std::fs::remove_file(dir.join(f));
                }
            }
        }
    }
    let _ = std::fs::remove_file(&new);
    *ORDER.lock() = std::fs::OpenOptions::new().create(true).append(true).open(&new).ok();
    DECODED[3].store(kept.first().map_or(0, |l| l.len()) as u64, Ordering::Relaxed);
    let none = kept.is_empty();
    *READY.lock() = Some(Ready { lists: kept.into_iter().map(|l| (l.clone(), l.into_iter().collect())).collect(), ..Ready::default() });
    if none {
        return;
    }
    let budget = preload_mb() << 20;
    for t in 0..2 {
        let dir = dir.to_path_buf();
        let _ = std::thread::Builder::new().name(format!("trcache-preload-{t}")).spawn(move || {
            let began = std::time::Instant::now();
            loop {
                let (name, epoch) = {
                    let mut g = READY.lock();
                    loop {
                        let Some(r) = g.as_mut() else { return };
                        // (Room first: what was decoded waits to be taken.)
                        if r.bytes >= budget {
                            TAKEN.wait_for(&mut g, std::time::Duration::from_millis(500));
                            continue;
                        }
                        match r.lists[r.active].0.get(r.next) {
                            Some(n) => {
                                r.next += 1;
                                if !r.used.contains(n) {
                                    break (n.clone(), r.epoch);
                                }
                            }
                            // (The list's end: another list may still be taken while the run
                            // is young.)
                            None if began.elapsed().as_secs() < 300 && r.lists.len() > 1 && r.changes < 2 => {
                                TAKEN.wait_for(&mut g, std::time::Duration::from_millis(500));
                            }
                            None => return,
                        }
                    }
                };
                let Some((plan_key, spec_hash)) = keys_of(&name) else { continue };
                let t0 = std::time::Instant::now();
                // (The bytes the read-ahead holds, `read_file`, else the file.)
                let Ok(z) = read_file(&dir.join(&name)) else { continue };
                let Some(out) = miniz_oxide::inflate::decompress_to_vec(&z).ok().and_then(|b| decode(&b, plan_key, spec_hash)) else { continue };
                let size = out.spirv.len() * 4;
                let mut r = READY.lock();
                let Some(r) = r.as_mut() else { return };
                if r.epoch == epoch && !r.used.contains(&name) {
                    r.bytes += size;
                    r.map.insert(name, out);
                    DECODED[0].fetch_add(1, Ordering::Relaxed);
                    DECODED[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        });
    }
}

/// The kept lists (`ORDER_FILES`, newest first) with the last run's list `last` taken in: in
/// the place of the list half of its names are in, at the front (the newer one, unless that
/// run ended early: a list under half as long is dropped), else as a list of its own at the
/// front, the oldest of three going (a list of a few names that fits none is dropped).
fn kept_with(kept: &mut Vec<Vec<String>>, last: Vec<String>) {
    if last.is_empty() {
        return;
    }
    let names: std::collections::HashSet<&String> = last.iter().collect();
    let same = kept.iter().position(|k| k.iter().filter(|n| names.contains(n)).count() * 2 >= last.len());
    match same {
        Some(g) => {
            let old = kept.remove(g);
            kept.insert(0, if last.len() * 2 >= old.len() { last } else { old });
        }
        None if last.len() >= 64 || kept.is_empty() => {
            kept.insert(0, last);
            kept.truncate(ORDER_FILES.len());
        }
        None => {}
    }
}

#[cfg(test)]
mod store_tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    /// Three translator versions in one home: each finds its store again while they fit beside
    /// each other, and past that the longest unused goes, never the one in use.
    #[test]
    fn other_translators_stores_stay_within_their_budget() {
        let base = std::env::temp_dir().join(format!("prism5-stores-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let store = |name: &str| base.join(name);
        // (A store's folder has the time of the files made in it: the times set are after all of those.)
        let hour = SystemTime::now() + Duration::from_secs(3600);
        let used = |name: &str, at: u64| {
            let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(store(name).join(USED_FILE)).unwrap();
            file.set_modified(hour + Duration::from_secs(at)).unwrap();
        };
        let make = |name: &str, at: u64| {
            std::fs::create_dir_all(store(name)).unwrap();
            std::fs::write(store(name).join("1-2.tr"), [0; 1000]).unwrap();
            used(name, at);
        };
        let left = || ["a", "b", "c"].map(|n| store(n).join("1-2.tr").exists());
        (make("a", 100), make("b", 200), make("c", 300));
        assert_eq!(prune_others(&base, &store("c"), 2000), (2, 0));
        assert_eq!(left(), [true, true, true]);
        // Back to the first one, the oldest of them: in use, it stays, and `b` is the longest unused.
        assert_eq!(prune_others(&base, &store("a"), 1000), (1, 1));
        assert_eq!(left(), [true, false, true]);
        // It counts from its last use, not from when it was made.
        (make("b", 200), used("a", 400));
        assert_eq!(prune_others(&base, &store("c"), 1000), (1, 1));
        assert_eq!(left(), [true, false, true]);
        // No room at all: only the one in use.
        assert_eq!(prune_others(&base, &store("c"), 0), (0, 1));
        assert_eq!(left(), [false, false, true]);
        // Nor one that another session has in use, until that ends.
        (make("a", 100), make("b", 200));
        let other = lock_store(&store("a")).unwrap();
        assert!(last_used(&store("a")) < hour && last_used(&store("b")) > hour);
        assert_eq!(prune_others(&base, &store("c"), 0), (1, 1));
        assert_eq!(left(), [true, false, true]);
        drop(other);
        assert_eq!(prune_others(&base, &store("c"), 0), (0, 1));
        assert_eq!(left(), [false, false, true]);
        std::fs::remove_dir_all(&base).unwrap();
    }
}

#[cfg(test)]
mod order_tests {
    use super::kept_with;

    fn l(tag: &str, n: usize) -> Vec<String> {
        (0..n).map(|k| format!("{tag}{k:04x}-0.tr")).collect()
    }

    #[test]
    fn a_run_of_another_set_keeps_the_lists_of_both() {
        let mut kept = vec![l("a", 200)];
        kept_with(&mut kept, l("b", 150));
        assert_eq!(kept, vec![l("b", 150), l("a", 200)]);
        // The first set again: its list comes to the front, the other stays.
        let mut again = l("a", 190);
        again.push("c0000-0.tr".into());
        kept_with(&mut kept, again.clone());
        assert_eq!(kept, vec![again, l("b", 150)]);
        // A run that ended early leaves its set's list as it was, at the front.
        kept_with(&mut kept, l("b", 40));
        assert_eq!(kept[0], l("b", 150));
        assert_eq!(kept.len(), 2);
        // A fourth set: the oldest list goes.
        kept_with(&mut kept, l("d", 100));
        kept_with(&mut kept, l("e", 100));
        assert_eq!(kept, vec![l("e", 100), l("d", 100), l("b", 150)]);
        // A few loads that fit no list are not one.
        kept_with(&mut kept, l("f", 10));
        assert_eq!(kept[0], l("e", 100));
        // Nothing loaded: nothing changes.
        kept_with(&mut kept, Vec::new());
        assert_eq!(kept.len(), 3);
    }
}

/// Appends `name` to this run's list of loads, aside (`super::aside`: this is a drawing thread's
/// path).
fn note_order(name: &str) {
    let line = format!("{name}\n");
    super::aside::later(move || {
        if let Some(f) = ORDER.lock().as_mut() {
            use std::io::Write;
            let _ = f.write_all(line.as_bytes());
        }
    });
}

#[cfg(test)]
#[test]
fn a_standing_disk_does_not_hold_a_load() {
    let file = std::env::temp_dir().join(format!("prism5-order-aside-{}", std::process::id()));
    let was = ORDER.lock().replace(std::fs::File::create(&file).unwrap());
    let held = super::aside::hold();
    // (Written by this thread it would be there now; with the disk standing it would hang here.)
    assert!(take_ahead("0000000000000001-0000000000000002.tr").is_none());
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "");
    drop(held);
    assert!(super::aside::flush(std::time::Duration::from_secs(20)));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "0000000000000001-0000000000000002.tr\n");
    *ORDER.lock() = was;
    std::fs::remove_file(file).unwrap();
}

/// Notes a load of the file `name` for the next run's list and takes its translation if it
/// was decoded ahead.
fn take_ahead(name: &str) -> Option<Output> {
    note_order(name);
    let mut g = READY.lock();
    // (Being decoded for its run, `want`: waited for, a few ms at most, not decoded twice.)
    if g.as_ref().is_some_and(|r| !r.map.contains_key(name) && r.flight.contains(name)) {
        let t = std::time::Instant::now();
        if let Some(r) = g.as_mut() {
            r.waiting.insert(name.to_string());
        }
        while g.as_ref().is_some_and(|r| r.flight.contains(name)) && t.elapsed() < std::time::Duration::from_millis(40) {
            TAKEN.wait_for(&mut g, std::time::Duration::from_millis(2));
        }
        if let Some(r) = g.as_mut() {
            r.waiting.remove(name);
        }
        WANT_STATS[4].fetch_add(1, Ordering::Relaxed);
        WANT_STATS[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let r = g.as_mut()?;
    r.used.insert(name.to_string());
    // (Which kept list this run follows: the one its loads are in. Another than the one being
    // decoded, clearly so: that one from its start, and what was decoded goes. cw6,
    // 2026-12-20, after four runs with other translation switches: 984 decoded, 0 taken,
    // 259 MiB waiting for nobody and the threads waiting for room.)
    for (k, l) in r.lists.iter().enumerate() {
        if l.1.contains(name) {
            r.votes[k] += 1;
        }
    }
    let best = (0..r.lists.len()).max_by_key(|&k| r.votes[k]).unwrap_or(0);
    if best != r.active && r.changes < 2 && r.votes[best] >= 16 && r.votes[best] >= 4 * r.votes[r.active] {
        r.active = best;
        r.next = 0;
        r.epoch += 1;
        r.changes += 1;
        r.map.clear();
        r.bytes = 0;
        r.wanted.clear();
        r.wanted_bytes = 0;
        DECODED[3].store(r.lists[best].0.len() as u64, Ordering::Relaxed);
        DECODED[4].fetch_add(1, Ordering::Relaxed);
        TAKEN.notify_all();
        crate::info!("translation store: this run's loads are in another kept list ({} of them, {} in the one decoded so far): decoding that one, {} names", r.votes[best], r.votes.iter().enumerate().filter(|&(k, _)| k != best).map(|(_, v)| *v).max().unwrap_or(0), r.lists[best].0.len());
        return None;
    }
    let out = r.map.remove(name)?;
    if let Some((_, size)) = r.wanted.remove(name) {
        r.wanted_bytes = r.wanted_bytes.saturating_sub(size);
        WANT_STATS[3].fetch_add(1, Ordering::Relaxed);
    } else {
        r.bytes = r.bytes.saturating_sub(out.spirv.len() * 4);
    }
    TAKEN.notify_all();
    Some(out)
}

/// `tune store_ahead`: [programs asked for, programs with files in the store, files decoded for
/// them, of those taken by a load, loads that waited for one being decoded, their wait ns, files
/// dropped untaken after `WANT_KEEP`, addresses asked again after a mapping change, of those
/// with other code there].
pub static WANT_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// [loads decoded on the thread that needed them, their ns, loads taken decoded (waits included),
/// their ns, re-analyses after a load (`shaders::translate_now`), their ns, `note_shapes` ns
/// before every translation] (always counted: what a program loaded from the store costs, and
/// where; the pipelines: `exec::PIPES_NS`).
pub static LOAD_SPLIT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The programs a run's chunks will meet, asked for at its start (`tune store_ahead`), and
/// those asked before, by address: `mem::MAP_GEN` when asked and the code hash found there (0
/// until a thread has hashed it). An address is asked again once the mappings have changed
/// since (a title streaming other code to the same address); its files are looked for again
/// only if the hash there is another.
struct Want {
    addrs: std::collections::VecDeque<u64>,
    asked: std::collections::HashMap<u64, (u64, u64)>,
}
static WANT: Mutex<Option<Want>> = Mutex::new(None);
static WANTED: Condvar = Condvar::new();
/// The store's files by program (the plan key's low 48 bits: code hash and plan mode; the high
/// bits hold the user data layout), used last first, made at the first `want`, kept with each
/// file stored.
static BY_PROGRAM: Mutex<Option<std::collections::HashMap<u64, Vec<String>>>> = Mutex::new(None);
const PROGRAM_BITS: u64 = (1 << 48) - 1;
/// The files decoded for one program: those it used last (a program has a file for each spec
/// it met; one or two in a scene).
const WANT_FILES: usize = 4;
/// The threads that decode them, in parallel (one worker met 30 loads one after another in
/// NBA's 471 ms frame, 3-6 ms each).
const WANT_THREADS: usize = 4;

/// The programs at `addrs` (in the order a run meets them) asked for: their files in the store
/// decoded ahead by `WANT_THREADS` threads into the decoded map `take_ahead` serves, unless this
/// run had them already. For the command processor planning a run: no file and no hash here.
pub fn want(addrs: impl IntoIterator<Item = u64>) {
    if preload_mb() == 0 || DIR.get().is_none() {
        return;
    }
    let mut g = WANT.lock();
    let first = g.is_none();
    let w = g.get_or_insert_with(|| Want { addrs: Default::default(), asked: Default::default() });
    let moves = crate::mem::MAP_GEN.load(Ordering::Acquire);
    let (mut n, mut queued) = (0, false);
    let mut last = 0;
    for a in addrs {
        let before = std::mem::replace(&mut last, a);
        if a != 0 && a != before {
            match ask(&mut w.asked, a, moves) {
                Ask::First => n += 1,
                Ask::Again => {
                    WANT_STATS[7].fetch_add(1, Ordering::Relaxed);
                }
                Ask::No => continue,
            }
            w.addrs.push_back(a);
            queued = true;
        }
    }
    drop(g);
    if first {
        for t in 0..WANT_THREADS {
            let _ = std::thread::Builder::new().name(format!("trcache-want-{t}")).spawn(want_thread);
        }
    }
    WANT_STATS[0].fetch_add(n, Ordering::Relaxed);
    if queued {
        WANTED.notify_all();
    }
}

/// What `want` does with an address met again.
#[derive(Debug, PartialEq)]
enum Ask {
    /// Never asked: asked.
    First,
    /// Asked under other mappings (`mem::MAP_GEN`): asked again, the hash found kept.
    Again,
    /// Asked under these mappings.
    No,
}

fn ask(asked: &mut std::collections::HashMap<u64, (u64, u64)>, a: u64, moves: u64) -> Ask {
    match asked.entry(a) {
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert((moves, 0));
            Ask::First
        }
        std::collections::hash_map::Entry::Occupied(mut o) if o.get().0 != moves => {
            o.get_mut().0 = moves;
            Ask::Again
        }
        _ => Ask::No,
    }
}

/// An address asked again: whether the code hash `h` found there now is new (its files are then
/// looked for), kept for the next time.
fn hashed(e: &mut (u64, u64), h: u64) -> bool {
    std::mem::replace(&mut e.1, h) != h
}

#[test]
fn an_address_is_asked_again_once_the_mappings_change_and_looked_up_only_for_other_code() {
    let mut m = std::collections::HashMap::new();
    assert_eq!(ask(&mut m, 0x1000, 7), Ask::First);
    assert_eq!(ask(&mut m, 0x1000, 7), Ask::No);
    assert!(hashed(m.get_mut(&0x1000).unwrap(), 0xaa));
    // (A mapping changed: asked again; the same code there needs nothing, other code does.)
    assert_eq!(ask(&mut m, 0x1000, 8), Ask::Again);
    assert!(!hashed(m.get_mut(&0x1000).unwrap(), 0xaa));
    assert_eq!(ask(&mut m, 0x1000, 9), Ask::Again);
    assert!(hashed(m.get_mut(&0x1000).unwrap(), 0xbb));
    assert_eq!(ask(&mut m, 0x1000, 9), Ask::No);
}

fn want_thread() {
    loop {
        let a = {
            let mut g = WANT.lock();
            loop {
                if let Some(a) = g.as_mut().and_then(|w| w.addrs.pop_front()) {
                    break a;
                }
                WANTED.wait(&mut g);
            }
        };
        // (A copy of the words read by a call that fails instead of faulting: an address unmapped
        // by now, or while it is read, gives an error here, `shaders::code_copy`.)
        let Ok(h) = super::shaders::program_hash_uncached(a) else { continue };
        // (Asked again after a mapping change: the same code there needs nothing more.)
        {
            let mut g = WANT.lock();
            let Some(e) = g.as_mut().and_then(|w| w.asked.get_mut(&a)) else { continue };
            let again = e.1 != 0;
            if !hashed(e, h) {
                continue;
            }
            if again {
                WANT_STATS[8].fetch_add(1, Ordering::Relaxed);
            }
        }
        let names = files_of(h);
        if !names.is_empty() {
            WANT_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        for name in names {
            decode_wanted(name);
        }
    }
}

/// The store's files of the program with code hash `h` (`BY_PROGRAM`).
fn files_of(h: u64) -> Vec<String> {
    let mut g = BY_PROGRAM.lock();
    let m = g.get_or_insert_with(|| {
        let files = DIR.get().and_then(|d| std::fs::read_dir(d).ok()).into_iter().flat_map(|rd| rd.flatten()).filter_map(|e| {
            let t = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            Some((e.file_name().into_string().ok()?, t))
        });
        by_program(files, own_name)
    });
    let mut v = m.get(&((h ^ super::shaders::plan_mode(h)) & PROGRAM_BITS)).cloned().unwrap_or_default();
    v.truncate(WANT_FILES);
    v
}

/// Files (name, last used) by program, used last first: those of this run's kind only (a file
/// made with other device settings has its suffixes, `path`; `own` gives the name of keys).
fn by_program(files: impl Iterator<Item = (String, std::time::SystemTime)>, own: impl Fn(u64, u64) -> Option<String>) -> std::collections::HashMap<u64, Vec<String>> {
    let mut m: std::collections::HashMap<u64, Vec<(std::time::SystemTime, String)>> = Default::default();
    for (name, t) in files {
        if let Some((plan_key, _)) = keys_of(&name).filter(|&(p, h)| own(p, h).as_deref() == Some(name.as_str())) {
            m.entry(plan_key & PROGRAM_BITS).or_default().push((t, name));
        }
    }
    m.into_iter()
        .map(|(k, mut v)| {
            v.sort_unstable_by(|a, b| b.cmp(a));
            (k, v.into_iter().map(|(_, n)| n).collect())
        })
        .collect()
}

#[test]
fn a_programs_files_are_its_own_kind_newest_first() {
    let t = |s: u64| std::time::UNIX_EPOCH + std::time::Duration::from_secs(s);
    let own = |p: u64, h: u64| Some(format!("{p:016x}-{h:016x}-nf3.tr"));
    // (Program 0x1234 with two user data layouts, high bits; another program; a file of other device settings.)
    let files = [
        ("0000000000001234-00000000000000aa-nf3.tr", 5),
        ("0001000000001234-00000000000000bb-nf3.tr", 9),
        ("0000000000001234-00000000000000cc.tr", 20),
        ("0000000000005678-00000000000000dd-nf3.tr", 1),
        ("order.lst", 30),
    ];
    let m = by_program(files.iter().map(|&(n, s)| (n.to_string(), t(s))), own);
    assert_eq!(m.len(), 2);
    assert_eq!(m[&0x1234], ["0001000000001234-00000000000000bb-nf3.tr", "0000000000001234-00000000000000aa-nf3.tr"]);
    assert_eq!(m[&0x5678].len(), 1);
}

/// A file stored this run, kept in `BY_PROGRAM` (once made) as the program's newest.
fn note_stored(plan_key: u64, spec_hash: u64) {
    if let Some(m) = BY_PROGRAM.lock().as_mut() {
        let Some(name) = own_name(plan_key, spec_hash) else { return };
        let v = m.entry(plan_key & PROGRAM_BITS).or_default();
        if !v.contains(&name) {
            v.insert(0, name);
        }
    }
}

/// The figures of what a program loaded from the store cost (`LOAD_SPLIT`) and of the loads
/// asked for at a run's start (`tune store_ahead`, `WANT_STATS`).
pub fn load_split_line() -> String {
    if DIR.get().is_none() {
        return String::new();
    }
    let l: Vec<u64> = LOAD_SPLIT.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let w: Vec<u64> = WANT_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let each = |n: u64, ns: u64| ns as f64 / n.max(1) as f64 / 1000.0;
    let (pn, pns) = (super::exec::PIPES_CREATED.iter().map(|c| c.load(Ordering::Relaxed)).sum::<u64>(), super::exec::PIPES_NS.iter().map(|c| c.load(Ordering::Relaxed)).sum::<u64>());
    let ahead = if super::tune::store_ahead() == 0 {
        String::new()
    } else {
        format!(
            "; asked at a run's start: {} programs, {} with files, {} files decoded, {} of them taken, {} dropped untaken; {} loads waited for one ({:.0} us each); asked again after a mapping change {}, other code there {}",
            w[0], w[1], w[2], w[3], w[6], w[4], each(w[4], w[5]), w[7], w[8]
        )
    };
    format!(
        "    store loads: {} decoded where needed ({:.0} us each), {} taken decoded ({:.0} us each), {} re-analysed after loading ({:.0} us each); shapes noted {:.0} ms in all; pipelines {} ({:.0} us each){ahead}\n",
        l[0], each(l[0], l[1]), l[2], each(l[2], l[3]), l[4], each(l[4], l[5]), l[6] as f64 / 1e6, pn, each(pn, pns)
    )
}

/// One file decoded for `want`, unless this run loaded it, has it decoded, or decodes it.
fn decode_wanted(name: String) {
    {
        let mut g = READY.lock();
        let Some(r) = g.as_mut() else { return };
        // (Room of their own: those nobody took for a while give theirs up first.)
        expire_wanted(r);
        if r.wanted_bytes >= WANT_BYTES || r.used.contains(&name) || r.map.contains_key(&name) || !r.flight.insert(name.clone()) {
            return;
        }
    }
    let out = (|| {
        let (plan_key, spec_hash) = keys_of(&name)?;
        let z = read_file(&DIR.get()?.join(&name)).ok()?;
        miniz_oxide::inflate::decompress_to_vec(&z).ok().and_then(|b| decode(&b, plan_key, spec_hash))
    })();
    let mut g = READY.lock();
    let Some(r) = g.as_mut() else { return };
    r.flight.remove(&name);
    if let Some(out) = out {
        // (One loaded meanwhile is not kept, unless a load waits for it.)
        if !r.used.contains(&name) || r.waiting.contains(&name) {
            let size = out.spirv.len() * 4;
            r.wanted_bytes += size;
            r.wanted.insert(name.clone(), (std::time::Instant::now(), size));
            r.map.insert(name, out);
            WANT_STATS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
    TAKEN.notify_all();
}

/// Whether a load or the decoding ahead has had the store file `p` already (the read-ahead
/// then does not hold its bytes).
fn had(p: &std::path::Path) -> bool {
    let Some(name) = p.file_name().and_then(|n| n.to_str()) else { return false };
    READY.lock().as_ref().is_some_and(|r| r.used.contains(name) || r.map.contains_key(name))
}

/// Whether this translator's store was made in this session (a translator of another source
/// hash made the earlier ones: every program is translated again).
static FRESH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn fresh() -> bool {
    FRESH.load(Ordering::Relaxed)
}

/// Where the store lives (set once at startup; none: translations are not
/// kept). Prunes the stores of other translator hashes in the background (`prune_others`).
fn store_dir(base: &std::path::Path) -> Result<PathBuf, String> {
    if std::env::var("DS_TRCACHE").ok().as_deref() == Some("0") {
        return Err("translation store: off (DS_TRCACHE=0)".into());
    }
    if let Some(v) = translator_switch() {
        return Err(format!("translation store: off while {v} is set"));
    }
    Ok(base.join(rdna::SOURCE_HASH))
}

pub fn set_dir(base: PathBuf) {
    let dir = match store_dir(&base) {
        Ok(dir) => dir,
        Err(e) => {
            crate::info!("{e}");
            return;
        }
    };
    FRESH.store(!dir.exists(), Ordering::Relaxed);
    if std::fs::create_dir_all(&dir).is_err() || DIR.set(dir.clone()).is_err() {
        return;
    }
    mark_used(&dir);
    super::holes::keep_in(&dir);
    preload(&dir);
    let _ = std::thread::Builder::new().name("trcache-prune".into()).spawn(move || {
        let (kept, removed) = prune_others(&base, &dir, OTHER_STORES_BYTES);
        let (mut n, mut bytes) = (0u64, 0u64);
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                // (A write a run did not finish: its temporary file.)
                if e.path().extension().is_some_and(|x| x == "tmp") {
                    let _ = std::fs::remove_file(e.path());
                    continue;
                }
                // (The lists of loads, `preload`, are not translations.)
                if e.path().extension().is_none_or(|x| x != "tr") {
                    continue;
                }
                if let Ok(m) = e.metadata() {
                    n += 1;
                    bytes += m.len();
                }
            }
        }
        crate::info!("translation store {}: {n} translations, {} MiB (of other translator versions: {kept} stores kept, {removed} removed)", rdna::SOURCE_HASH, bytes >> 20);
        warm(&dir);
    });
}

/// Bytes the stores of other translator versions may take together, beside the one in use. A
/// store is 300 to 500 MiB after one title: some versions stay, and a build tried in between,
/// or one gone back to, finds its translations again.
const OTHER_STORES_BYTES: u64 = 2 << 30;

/// A store's file that every session using it gives the time of its start and holds locked
/// (shared) until its end.
const USED_FILE: &str = "used";
/// This session's lock on its store.
static IN_USE: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// Opens and locks a store's `USED_FILE`, with the time now.
fn lock_store(store: &std::path::Path) -> std::io::Result<std::fs::File> {
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(store.join(USED_FILE))?;
    file.set_modified(std::time::SystemTime::now())?;
    // (Waits: another session's `in_use` holds it for an instant.)
    file.lock_shared()?;
    Ok(file)
}

fn mark_used(store: &std::path::Path) {
    match lock_store(store) {
        Ok(file) => *IN_USE.lock() = Some(file),
        Err(e) => crate::warn!("translation store {}: not marked as in use: {e}", store.display()),
    }
}

/// Whether a session, of this process or another, has the store in use.
fn in_use(store: &std::path::Path) -> bool {
    std::fs::OpenOptions::new().write(true).open(store.join(USED_FILE)).is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock)))
}

/// When a store was last used: its `USED_FILE`, or a file made in it since (an offline fill, and
/// stores from before that file).
fn last_used(store: &std::path::Path) -> std::time::SystemTime {
    let time = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
    time(store).max(time(&store.join(USED_FILE)))
}

/// Removes the stores under `base` of other translator versions than `own`'s, the longest unused
/// first, until the rest take at most `budget` bytes. One that another session has in use stays
/// whatever it takes. (kept, removed).
fn prune_others(base: &std::path::Path, own: &std::path::Path, budget: u64) -> (usize, usize) {
    // (A store is flat: its files are all there is.)
    let size = |store: &std::path::Path| -> u64 {
        std::fs::read_dir(store).map(|rd| rd.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0)
    };
    let mut others: Vec<(std::time::SystemTime, std::path::PathBuf)> = std::fs::read_dir(base)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && p != own).map(|p| (last_used(&p), p)).collect())
        .unwrap_or_default();
    others.sort_by(|a, b| b.cmp(a));
    let (mut kept, mut removed, mut bytes) = (0, 0, 0u64);
    for (_, store) in others {
        // (Past the first that doesn't fit, all are older: they go too.)
        if bytes <= budget {
            bytes += size(&store);
            if bytes <= budget {
                kept += 1;
                continue;
            }
        }
        if in_use(&store) {
            kept += 1;
        } else {
            removed += std::fs::remove_dir_all(&store).is_ok() as usize;
        }
    }
    (kept, removed)
}

/// An offline fill uses the ordinary store namespace without warming or pruning it.
#[cfg(unix)]
pub(super) fn open_prebuild(base: PathBuf) -> Result<(), String> {
    let dir = store_dir(&base)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    mark_used(&dir);
    DIR.set(dir).map_err(|_| "translation store already initialized".into())
}

/// Reads the store's files ahead into the page cache (`read_ahead`): in GTA VI's first
/// cutscenes a load took 11.6 ms on average once the title streamed its archive (fb1), against
/// 1 ms for the first ones; on the rig's disk a store file read cold takes ~6.5 ms even idle.
/// `DS_TRCACHE_WARM=0`: not.
fn warm(dir: &std::path::Path) {
    if std::env::var("DS_TRCACHE_WARM").ok().as_deref() == Some("0") {
        return;
    }
    read_ahead("translation store", dir, &["tr"], 768 << 20);
}

/// Files read ahead (`read_ahead`) and not used yet, by path, with the bytes they hold.
static AHEAD: Mutex<Option<std::collections::HashMap<PathBuf, Vec<u8>>>> = Mutex::new(None);
/// [loads served from `AHEAD`, bytes held now].
pub static AHEAD_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of a file the read-ahead holds (given up: a file is used once a session), else
/// the file read now.
pub fn read_file(p: &std::path::Path) -> std::io::Result<Vec<u8>> {
    read_file_origin(p).map(|(bytes, _)| bytes)
}

pub(super) fn read_file_origin(p: &std::path::Path) -> std::io::Result<(Vec<u8>, bool)> {
    if let Some(b) = AHEAD.lock().as_mut().and_then(|m| m.remove(p)) {
        AHEAD_STATS[0].fetch_add(1, Ordering::Relaxed);
        AHEAD_STATS[1].fetch_sub(b.len() as u64, Ordering::Relaxed);
        return Ok((b, true));
    }
    std::fs::read(p).map(|b| (b, false))
}

/// Reads the files of `dir` with one of the extensions `exts` and holds their bytes until a load
/// takes them (`read_file`): those used last (modified last: the stores touch a file when
/// they use it) up to `budget` bytes, in the order they were last used (a session's first uses
/// first), by several threads at once (one reader at a time left the disk mostly idle: 14.5 MB/s
/// for files of ~95 KB on the rig). Small files read cold one at a time made GTA VI's
/// translation loads 11.6 ms and its pipeline-binary loads 14.2 ms each in its first cutscenes
/// (fb1, 2026-12-20). Not the page cache: there a file read once was gone again by the scene
/// that needed it, the title's streaming having gone through it (sp3: 2,900 read ahead, still
/// 9.1 ms of each load's 10.4 reading the file).
pub fn read_ahead(what: &str, dir: &std::path::Path, exts: &[&str], budget: u64) {
    let t = std::time::Instant::now();
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| exts.iter().any(|w| x == *w)))
                .filter_map(|e| {
                    let m = e.metadata().ok()?;
                    Some((m.modified().ok()?, m.len(), e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    let all = files.len();
    // (Where the directory has the last run's list of loads, `preload`'s, only its files: those
    // are decoded ahead from these bytes, and the others' bytes were held all session for
    // nobody; ~150 MiB of 766 on GTA VI's store, pa5 2026-12-20. Reviews TW-3.)
    // (Every kept list's, `ORDER_FILES`, the newest list's first: which of them this run
    // follows shows only with its loads.)
    let mut names: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for f in ORDER_FILES {
        for n in std::fs::read_to_string(dir.join(f)).unwrap_or_default().lines() {
            let k = names.len();
            names.entry(n.to_string()).or_insert(k);
        }
    }
    let listed: Option<std::collections::HashMap<String, usize>> = Some(names).filter(|m| !m.is_empty());
    let place = |f: &PathBuf| listed.as_ref().and_then(|m| f.file_name().and_then(|n| n.to_str()).and_then(|n| m.get(n).copied()));
    if listed.is_some() && preload_mb() != 0 {
        files.retain(|f| place(&f.2).is_some());
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));
    let mut sum = 0u64;
    let keep = files.iter().take_while(|f| {
        sum += f.1;
        sum <= budget
    }).count();
    files.truncate(keep);
    files.reverse();
    // (In the order the last run loaded them: the files' times say only which session used
    // them last.)
    if listed.is_some() {
        files.sort_by_key(|f| place(&f.2).unwrap_or(usize::MAX));
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let bytes = AtomicU64::new(0);
    std::thread::scope(|sc| {
        for k in 0..8 {
            let (files, next, bytes) = (&files, &next, &bytes);
            let _ = std::thread::Builder::new().name(format!("readahead{k}")).spawn_scoped(sc, move || {
                // (The lowest best-effort disk priority: the title's own loading reads first. A
                // cold read-ahead took 16 + 38 s of the boot on the rig, c191b.)
                #[cfg(target_os = "linux")]
                unsafe {
                    const IOPRIO_WHO_PROCESS: libc::c_long = 1;
                    const BEST_EFFORT_LOWEST: libc::c_long = (2 << 13) | 7;
                    libc::syscall(libc::SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0 as libc::c_long, BEST_EFFORT_LOWEST);
                }
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    // (One decoded ahead or loaded meanwhile: its bytes would be held for nobody.)
                    if had(&f.2) {
                        continue;
                    }
                    if let Ok(b) = std::fs::read(&f.2) {
                        bytes.fetch_add(b.len() as u64, Ordering::Relaxed);
                        AHEAD_STATS[1].fetch_add(b.len() as u64, Ordering::Relaxed);
                        AHEAD.lock().get_or_insert_with(Default::default).insert(f.2.clone(), b);
                    }
                }
            });
        }
    });
    crate::info!(
        "{what}: {} of {all} files read ahead ({} MiB, the last used up to {} MiB) in {:.1} s",
        files.len(),
        bytes.load(Ordering::Relaxed) >> 20,
        budget >> 20,
        t.elapsed().as_secs_f64()
    );
}

fn path(plan_key: u64, spec_hash: u64) -> Option<PathBuf> {
    // (Translations made with 64-bit image atomics on, a device setting: kept apart.)
    let wide = if rdna::translate::image_int64_atomics() { "-i64" } else { "" };
    // (And those made with Float64 on.)
    let f64s = if rdna::translate::float64() { "-f64" } else { "" };
    // (And with 64-bit buffer atomics on.)
    let b64s = if rdna::translate::buffer_int64_atomics() { "-b64" } else { "" };
    // (And with a device clock to read, by its rate.)
    let clock = match rdna::translate::shader_clock_div() {
        0 => String::new(),
        n => format!("-c{n}"),
    };
    // (And with the device's own float instructions, by the parts used.)
    let native = match rdna::translate::native_float() {
        0 => String::new(),
        parts => format!("-nf{parts}"),
    };
    // (And for a driver with high device addresses, whose loads check them.)
    let high = if rdna::translate::high_addresses() { "-ha" } else { "" };
    // (And with the device's own f32 -> f16 conversion, `set_native_f16`.)
    let h16 = if rdna::translate::native_f16() { "-h16" } else { "" };
    // (And without the mirror's pages, `set_mirror_pages`.)
    let nm = if rdna::translate::mirror_pages() { "" } else { "-nm" };
    // (And with lookups counted, `set_pt_count`.)
    let ptc = if rdna::translate::pt_count() { "-ptc" } else { "" };
    DIR.get().map(|d| d.join(format!("{plan_key:016x}-{spec_hash:016x}{wide}{f64s}{b64s}{clock}{native}{high}{h16}{nm}{ptc}.tr")))
}

/// The file name `path` gives.
fn own_name(plan_key: u64, spec_hash: u64) -> Option<String> {
    path(plan_key, spec_hash)?.file_name()?.to_str().map(str::to_string)
}

/// `DS_TRCACHE_VERIFY=1`: translations loaded are made again and compared.
pub fn verify() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TRCACHE_VERIFY").ok().as_deref() == Some("1"))
}

/// The stored translation of (`plan_key`, `spec_hash`), if any.
pub fn load(plan_key: u64, spec_hash: u64) -> Option<Output> {
    let p = path(plan_key, spec_hash)?;
    let t = std::time::Instant::now();
    if let Some(out) = p.file_name().and_then(|n| n.to_str()).and_then(take_ahead) {
        let ns = t.elapsed().as_nanos() as u64;
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(ns, Ordering::Relaxed);
        DECODED[1].fetch_add(1, Ordering::Relaxed);
        LOAD_SPLIT[2].fetch_add(1, Ordering::Relaxed);
        LOAD_SPLIT[3].fetch_add(ns, Ordering::Relaxed);
        return Some(out);
    }
    let Ok(z) = read_file(&p) else {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let read = t.elapsed().as_nanos() as u64;
    let out = miniz_oxide::inflate::decompress_to_vec(&z).ok().and_then(|b| decode(&b, plan_key, spec_hash));
    if out.is_some() {
        let ns = t.elapsed().as_nanos() as u64;
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(ns, Ordering::Relaxed);
        STATS[8].fetch_add(read, Ordering::Relaxed);
        STATS[9].fetch_add((ns > 5_000_000) as u64, Ordering::Relaxed);
        LOAD_SPLIT[0].fetch_add(1, Ordering::Relaxed);
        LOAD_SPLIT[1].fetch_add(ns, Ordering::Relaxed);
    } else {
        STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Waits while more than `n` translations wait for the `trcache-write` thread: a producer that
/// can outrun the disk (`precompile::translate_ahead`: 1.2 GB queued during GTA VI's boot)
/// paces itself so.
pub fn wait_backlog(n: u64) {
    while PENDING.load(Ordering::Acquire) > n {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Whether the store's file of this translation is written (None: the store is off).
pub fn written(plan_key: u64, spec_hash: u64) -> Option<bool> {
    path(plan_key, spec_hash).map(|p| p.exists())
}

/// Keeps `out` as the translation of (`plan_key`, `spec_hash`): deflated and
/// written by the `trcache-write` thread.
pub fn store(plan_key: u64, spec_hash: u64, out: &Output) {
    let Some(p) = path(plan_key, spec_hash) else { return };
    let bytes = encode(out, plan_key, spec_hash);
    note_stored(plan_key, spec_hash);
    queue(Job::Entry(p, bytes));
}

/// Adds `line` (with its newline) to the end of the store's text file `p`, on the
/// `trcache-write` thread: a disk that stalls holds up no thread that draws (`holes::note`).
pub fn append(p: PathBuf, line: String) {
    queue(Job::Line(p, line));
}

fn queue(job: Job) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("trcache-write".into()).spawn(writer);
    });
    PENDING.fetch_add(1, Ordering::Release);
    QUEUE.lock().push(job);
    QUEUED.notify_one();
}

fn writer() {
    loop {
        let items = {
            let mut q = QUEUE.lock();
            while q.is_empty() {
                QUEUED.wait(&mut q);
            }
            std::mem::take(&mut *q)
        };
        for job in items {
            match job {
                Job::Entry(p, bytes) => {
                    let _ = write_entry(&p, &bytes);
                    PENDING.fetch_sub(1, Ordering::Release);
                    super::shaders::release_written();
                }
                Job::Line(p, line) => {
                    use std::io::Write;
                    let _ = std::fs::OpenOptions::new().append(true).open(&p).and_then(|mut f| f.write_all(line.as_bytes()));
                    PENDING.fetch_sub(1, Ordering::Release);
                }
            }
        }
    }
}

/// Lines handed to `append` reach the end of the file in order, written by the writer thread.
#[test]
fn appended_lines_reach_the_file_in_order_from_the_writer_thread() {
    let p = std::env::temp_dir().join(format!("prism5-append-test-{}.lst", std::process::id()));
    std::fs::write(&p, "first\n").unwrap();
    append(p.clone(), "00000000000000aa 1\n".into());
    append(p.clone(), "00000000000000bb 6\n".into());
    let t = std::time::Instant::now();
    while std::fs::read_to_string(&p).unwrap().lines().count() < 3 && t.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let text = std::fs::read_to_string(&p).unwrap();
    let _ = std::fs::remove_file(&p);
    assert_eq!(text, "first\n00000000000000aa 1\n00000000000000bb 6\n");
}

fn write_entry(p: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let z = miniz_oxide::deflate::compress_to_vec(bytes, 1);
    let tmp = p.with_extension(format!("{}.tmp", std::process::id()));
    let result = std::fs::write(&tmp, &z).and_then(|_| std::fs::rename(&tmp, p));
    if result.is_ok() {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(z.len() as u64, Ordering::Relaxed);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// On return the result is in the same store the live translator reads.
#[cfg(unix)]
pub(super) fn store_prebuilt(plan: u64, spec: u64, out: &Output) -> Result<(), String> {
    let p = path(plan, spec).ok_or("translation store is disabled")?;
    write_entry(&p, &encode(out, plan, spec)).map_err(|e| format!("{}: {e}", p.display()))
}

/// Drain queued AND in-flight writes before Linux's process-lifetime workers end.
/// Work still translating may enqueue later; a bounded shutdown never waits forever.
#[cfg(unix)]
pub fn flush() {
    let start = std::time::Instant::now();
    while PENDING.load(Ordering::Acquire) != 0 && start.elapsed() < std::time::Duration::from_secs(5) {
        QUEUED.notify_one();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    crate::info!("translation store shutdown: {} writes pending after {}ms", PENDING.load(Ordering::Acquire), start.elapsed().as_millis());
}

/// `verify`: the translation loaded against the one made again.
pub fn note_verify(loaded: &Output, fresh: &Output, what: impl FnOnce() -> String) {
    if encode(loaded, 0, 0) == encode(fresh, 0, 0) {
        STATS[6].fetch_add(1, Ordering::Relaxed);
    } else if STATS[7].fetch_add(1, Ordering::Relaxed) < 8 {
        crate::warn!("translation store: {} differs from its translation made again", what());
    }
}

/// One status line ("" when the store is off).
pub fn status() -> String {
    if DIR.get().is_none() {
        return String::new();
    }
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let verified = if verify() { format!("; verified {} equal, {} different", s[6], s[7]) } else { String::new() };
    let a: Vec<u64> = DECODED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let verified = if preload_mb() == 0 {
        verified
    } else {
        let waiting = READY.lock().as_ref().map_or(0, |r| r.bytes >> 20);
        format!("{verified}; ahead of use: {} of the followed list's {} decoded ({:.0} us each), {} taken, {waiting} MiB waiting, another kept list taken {} times", a[0], a[3], a[2] as f64 / a[0].max(1) as f64 / 1000.0, a[1], a[4])
    };
    format!(
        "    translation store: {} loaded ({:.0} us each, {:.0} of them reading the file; {} over 5 ms; files read ahead: {} used, {} MiB held), {} stored ({} MiB), {} not stored yet, {} unreadable{verified}; {} let go after their pipelines went to the store only ({} wait for their file)\n",
        s[0],
        s[1] as f64 / s[0].max(1) as f64 / 1000.0,
        s[8] as f64 / s[0].max(1) as f64 / 1000.0,
        s[9],
        AHEAD_STATS[0].load(Ordering::Relaxed),
        AHEAD_STATS[1].load(Ordering::Relaxed) >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        super::shaders::RELEASED[0].load(Ordering::Relaxed),
        super::shaders::RELEASED[1].load(Ordering::Relaxed)
    )
}

fn kind_code(k: BindingKind) -> (u8, usize) {
    match k {
        BindingKind::SgprData => (0, 0),
        BindingKind::SgprUniform => (1, 0),
        BindingKind::Buffer(i) => (2, i),
        BindingKind::Image(i) => (3, i),
        BindingKind::ImageAlt(i) => (4, i),
        BindingKind::StorageImage(i) => (5, i),
        BindingKind::StorageImageMips(i) => (6, i),
        BindingKind::ImageArray(i) => (7, i),
        BindingKind::Sampler(i) => (8, i),
        BindingKind::CompareSampler(i) => (9, i),
        BindingKind::Gds => (10, 0),
        BindingKind::Debug => (11, 0),
        BindingKind::Watchdog => (12, 0),
        BindingKind::LodStats => (13, 0),
        BindingKind::Address(i) => (14, i),
        BindingKind::Marks => (15, 0),
        BindingKind::CubeFaces(i) => (16, i),
        BindingKind::LdsSlices => (17, 0),
        BindingKind::StorageImageArray(i) => (18, i),
        BindingKind::Missed => (19, 0),
        BindingKind::CubeFacesArray(i) => (20, i),
    }
}

fn kind_of(tag: u8, i: usize) -> Option<BindingKind> {
    Some(match tag {
        0 => BindingKind::SgprData,
        1 => BindingKind::SgprUniform,
        2 => BindingKind::Buffer(i),
        3 => BindingKind::Image(i),
        4 => BindingKind::ImageAlt(i),
        5 => BindingKind::StorageImage(i),
        6 => BindingKind::StorageImageMips(i),
        7 => BindingKind::ImageArray(i),
        8 => BindingKind::Sampler(i),
        9 => BindingKind::CompareSampler(i),
        10 => BindingKind::Gds,
        11 => BindingKind::Debug,
        12 => BindingKind::Watchdog,
        13 => BindingKind::LodStats,
        14 => BindingKind::Address(i),
        15 => BindingKind::Marks,
        16 => BindingKind::CubeFaces(i),
        17 => BindingKind::LdsSlices,
        18 => BindingKind::StorageImageArray(i),
        19 => BindingKind::Missed,
        20 => BindingKind::CubeFacesArray(i),
        _ => return None,
    })
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// An output as bytes: the keys, every field, then a hash of them.
fn encode(o: &Output, plan_key: u64, spec_hash: u64) -> Vec<u8> {
    let mut w = Vec::with_capacity(96 + 4 * o.spirv.len() + 16 * o.bindings.len());
    let u32s = |w: &mut Vec<u8>, v: u32| w.extend_from_slice(&v.to_le_bytes());
    w.extend_from_slice(MAGIC);
    w.extend_from_slice(&plan_key.to_le_bytes());
    w.extend_from_slice(&spec_hash.to_le_bytes());
    u32s(&mut w, o.spirv.len() as u32);
    for &x in &o.spirv {
        u32s(&mut w, x);
    }
    u32s(&mut w, o.bindings.len() as u32);
    for b in &o.bindings {
        let (tag, i) = kind_code(b.kind);
        u32s(&mut w, b.binding);
        w.push(tag);
        w.extend_from_slice(&(i as u64).to_le_bytes());
    }
    u32s(&mut w, o.params);
    u32s(&mut w, o.mrt_mask);
    u32s(&mut w, o.param_mask);
    w.push(o.writes_depth as u8);
    u32s(&mut w, o.warnings.len() as u32);
    for s in &o.warnings {
        u32s(&mut w, s.len() as u32);
        w.extend_from_slice(s.as_bytes());
    }
    w.push(o.sgpr_pc.is_some() as u8);
    u32s(&mut w, o.sgpr_pc.unwrap_or(0));
    w.push(o.batched as u8);
    u32s(&mut w, o.masked_skips);
    w.push(o.lockstep as u8);
    w.push(o.wave_masks as u8);
    w.push(o.sg_waves as u8);
    u32s(&mut w, o.sg_appends);
    u32s(&mut w, o.known_active);
    w.extend_from_slice(&o.unchecked_res.to_le_bytes());
    u32s(&mut w, o.in_mask);
    // (`Spec::bary_gs`: its per-vertex locations and barycentrics.)
    match &o.bary_gs {
        Some(io) => {
            w.push(1);
            u32s(&mut w, io.per_vertex.len() as u32);
            for (l, [a, b]) in &io.per_vertex {
                u32s(&mut w, *l);
                u32s(&mut w, *a);
                u32s(&mut w, *b);
            }
            u32s(&mut w, io.bary[0]);
            u32s(&mut w, io.bary[1]);
        }
        None => w.push(0),
    }
    // (`Output::guest_reads`, only when set: entries written before it read the same.)
    if o.guest_reads {
        w.push(1);
    }
    let h = fnv(&w);
    w.extend_from_slice(&h.to_le_bytes());
    w
}

/// `encode`'s inverse for the keys asked (None: another key, a short or
/// damaged file).
fn decode(b: &[u8], plan_key: u64, spec_hash: u64) -> Option<Output> {
    if b.len() < MAGIC.len() + 24 || &b[..8] != MAGIC {
        return None;
    }
    let (body, tail) = b.split_at(b.len() - 8);
    if fnv(body) != u64::from_le_bytes(tail.try_into().ok()?) {
        return None;
    }
    struct R<'a>(&'a [u8]);
    impl<'a> R<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            if self.0.len() < n {
                return None;
            }
            let (a, rest) = self.0.split_at(n);
            self.0 = rest;
            Some(a)
        }
        fn u8(&mut self) -> Option<u8> {
            self.take(1).map(|a| a[0])
        }
        fn u32(&mut self) -> Option<u32> {
            self.take(4).map(|a| u32::from_le_bytes(a.try_into().unwrap()))
        }
        fn u64(&mut self) -> Option<u64> {
            self.take(8).map(|a| u64::from_le_bytes(a.try_into().unwrap()))
        }
    }
    let mut r = R(&body[8..]);
    if r.u64()? != plan_key || r.u64()? != spec_hash {
        return None;
    }
    let n = r.u32()? as usize;
    let words = r.take(4 * n)?;
    let spirv: Vec<u32> = words.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let nb = r.u32()? as usize;
    let mut bindings = Vec::with_capacity(nb.min(4096));
    for _ in 0..nb {
        let binding = r.u32()?;
        let tag = r.u8()?;
        let i = r.u64()? as usize;
        bindings.push(Binding { binding, kind: kind_of(tag, i)? });
    }
    let params = r.u32()?;
    let mrt_mask = r.u32()?;
    let param_mask = r.u32()?;
    let writes_depth = r.u8()? != 0;
    let nw = r.u32()? as usize;
    let mut warnings = Vec::with_capacity(nw.min(256));
    for _ in 0..nw {
        let len = r.u32()? as usize;
        warnings.push(String::from_utf8(r.take(len)?.to_vec()).ok()?);
    }
    let has_pc = r.u8()? != 0;
    let pc = r.u32()?;
    let batched = r.u8()? != 0;
    let masked_skips = r.u32()?;
    let lockstep = r.u8()? != 0;
    let wave_masks = r.u8()? != 0;
    let sg_waves = r.u8()? != 0;
    let sg_appends = r.u32()?;
    let known_active = r.u32()?;
    let unchecked_res = r.u64()?;
    let in_mask = r.u32()?;
    let bary_gs = if r.u8()? != 0 {
        let n = r.u32()? as usize;
        let mut per_vertex = Vec::with_capacity(n.min(32));
        for _ in 0..n {
            per_vertex.push((r.u32()?, [r.u32()?, r.u32()?]));
        }
        Some(rdna::translate::gs::BaryIo { per_vertex, bary: [r.u32()?, r.u32()?] })
    } else {
        None
    };
    let guest_reads = !r.0.is_empty() && r.u8()? != 0;
    if !r.0.is_empty() {
        return None;
    }
    Some(Output {
        spirv,
        bindings,
        params,
        mrt_mask,
        param_mask,
        writes_depth,
        warnings,
        sgpr_pc: has_pc.then_some(pc),
        batched,
        masked_skips,
        lockstep,
        wave_masks,
        sg_waves,
        // (A statistic, not stored: the cached module is what it is either way.)
        pair_waves: false,
        sg_appends,
        known_active,
        unchecked_res,
        in_mask,
        bary_gs,
        guest_reads,
        // (Not stored: from the code and its plan at the load, `shaders::translate_kept`.)
        hook_loads: Vec::new(),
        sampler_images: Vec::new(),
        lod_free: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let o = Output {
            spirv: vec![0x0723_0203, 1, 2, 3, 0xFFFF_FFFF],
            bindings: vec![Binding { binding: 0, kind: BindingKind::SgprData }, Binding { binding: 3, kind: BindingKind::Buffer(7) }, Binding { binding: 9, kind: BindingKind::CompareSampler(2) }, Binding { binding: 10, kind: BindingKind::CubeFaces(4) }],
            params: 4,
            mrt_mask: 0b101,
            param_mask: 0xF0,
            writes_depth: true,
            warnings: vec!["a warning".into()],
            sgpr_pc: Some(12),
            batched: true,
            masked_skips: 3,
            lockstep: true,
            wave_masks: false,
            sg_waves: true,
            pair_waves: false,
            sg_appends: 2,
            known_active: 99,
            unchecked_res: 0b101,
            in_mask: 0b1011,
            bary_gs: Some(rdna::translate::gs::BaryIo { per_vertex: vec![(1, [4, 5])], bary: [6, 7] }),
            guest_reads: true,
            hook_loads: Vec::new(),
        sampler_images: Vec::new(),
            lod_free: 0,
        };
        let b = encode(&o, 0x1234, 0x5678);
        let d = decode(&b, 0x1234, 0x5678).expect("decodes");
        assert_eq!(encode(&d, 0x1234, 0x5678), b);
        assert_eq!(d.in_mask, 0b1011);
        assert_eq!(d.bary_gs, o.bary_gs);
        assert!(d.guest_reads);
        // An entry without the flag (as written before it existed) reads as false.
        let plain = encode(&Output { guest_reads: false, ..d.clone() }, 0x1234, 0x5678);
        assert!(!decode(&plain, 0x1234, 0x5678).expect("decodes").guest_reads);
        assert!(decode(&b, 0x1234, 0x5679).is_none());
        let mut bad = b.clone();
        bad[20] ^= 1;
        assert!(decode(&bad, 0x1234, 0x5678).is_none());
        let z = miniz_oxide::deflate::compress_to_vec(&b, 1);
        assert_eq!(miniz_oxide::inflate::decompress_to_vec(&z).unwrap(), b);
    }
}
