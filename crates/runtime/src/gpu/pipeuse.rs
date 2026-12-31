//! Which pipelines recent sessions used (`<shader-spec store>.used`), so the
//! precompile (`gpu::precompile`) keeps alive only those it will likely
//! need. Every pipeline costs the driver host memory while it lives: ~2.6
//! MiB made from pipeline binaries, ~0.5 MiB through cache files (`prism5
//! --compile-bench` with `DS_CB_MEMTEST`, FINDINGS.md 2026-11-09); a
//! precompile of every learned spec and recipe made ~15,000 pipelines a
//! boot, ~2,000 of them used, and the process committed 73 GB.
//!
//! The file holds lines `<session> <key> <world>` (a pipeline map key: compute
//! `push_key(translation key, push mode)`, graphics the pipeline-state
//! hash; the world the title last loaded, `1-1`, absent before one and in
//! files of before 2026-12-01), one per pipeline and world a session used,
//! appended every 10 s by a background thread. A session's number is the
//! file's highest plus one. "Recent": used in one of the last
//! `DS_PIPE_RECENT` sessions (default 16), or in the world being played in one
//! of the last `DS_PIPE_RECENT_VISITS` sessions that visited it (default 8):
//! a level's stored pipelines are made ahead at its load however long ago it
//! was last played (docs/SHADERS.md P1.1; until then a level left for 16
//! sessions had its stored pipelines made again at their first draws).

use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();

struct State {
    session: u64,
    recent: HashSet<u64>,
    /// The keys each world used in its last `keep_visits` visiting sessions.
    by_world: HashMap<String, HashSet<u64>>,
    /// The keys the last `ahead_sessions` sessions used, with their place in the order of first
    /// use in the last of those that used them (`ahead_rank`).
    latest: HashMap<u64, u32>,
}

/// Sessions whose pipelines a session's start makes ahead (`precompile::pipelines_ahead`):
/// `DS_PIPE_AHEAD_SESSIONS`, default 2 (the last session, then the preceding one).
fn ahead_sessions() -> u64 {
    std::env::var("DS_PIPE_AHEAD_SESSIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(2)
}

// Order whole sessions newest first, and each session by first use. Repeated
// uses in another world must not move a key later in that session.
fn ahead_order(placed: &HashMap<u64, (u64, u32)>, top: u64, back: u64) -> HashMap<u64, u32> {
    let mut keys: Vec<_> = placed.iter().filter(|(_, (s, _))| back > 0 && top.saturating_sub(*s) < back)
        .map(|(&key, &(session, rank))| (std::cmp::Reverse(session), rank, key)).collect();
    keys.sort_unstable();
    keys.into_iter().enumerate().map(|(rank, (_, _, key))| (key, rank as u32)).collect()
}

/// The place of the pipeline of `key` in the order in which one of the last sessions first
/// used its pipelines (the file's lines are appended as they are first used), None when none
/// of them used it.
pub fn ahead_rank(key: u64) -> Option<u32> {
    state().latest.get(&key).copied()
}

/// The worlds the title loaded this session (their ids: index + 1) and the current one's id (0:
/// none yet), set at each "Loading world" line (`note_world`).
static WORLDS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static WORLD: AtomicU64 = AtomicU64::new(0);

static STATE: OnceLock<State> = OnceLock::new();
/// Keys used this session, noted once each a world, and those not written yet (key, world id).
static NOTED: Mutex<Option<super::fx::Set<(u64, u64)>>> = Mutex::new(None);
static PENDING: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// [keys used this session (once a world), keys written, recent keys loaded, lines read, keys of
/// the worlds' recent visits loaded, answers recent only for the world being played].
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    /// Keys this thread noted already in the current world (its id first: no global lock after
    /// a key's first use on a thread in a world).
    static HERE: std::cell::RefCell<(u64, super::fx::Set<u64>)> = std::cell::RefCell::new((0, Default::default()));
}

/// The usage file beside the shader-spec store (`precompile::set_store`).
pub fn set_path(store: &std::path::Path) {
    let mut name = store.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".used");
    if PATH.set(store.with_file_name(name)).is_ok() {
        // (Opened here, not at the first question about a past use: a session whose store is empty
        // asks none, and none of its uses were written: GTA VI's first 45 minutes, 2026-12-29.)
        let _ = std::thread::Builder::new().name("pipe-uses-open".into()).spawn(|| {
            state();
        });
    }
}

fn keep_sessions() -> u64 {
    std::env::var("DS_PIPE_RECENT").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

fn keep_visits() -> usize {
    std::env::var("DS_PIPE_RECENT_VISITS").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
}

/// The title loads world `name` (its "Loading world 1-1 (area:2 block:0)" line, `fs`): the uses
/// noted from now on are this world's, and `recent` answers for it too.
pub fn note_world(name: &str) {
    let name: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(24).collect();
    if name.is_empty() {
        return;
    }
    let mut w = WORLDS.lock();
    let id = match w.iter().position(|n| *n == name) {
        Some(i) => i + 1,
        None => {
            w.push(name);
            w.len()
        }
    } as u64;
    WORLD.store(id, Ordering::Release);
}

/// The current world's name, if the title loaded one.
fn world_name(id: u64) -> Option<String> {
    (id > 0).then(|| WORLDS.lock().get(id as usize - 1).cloned()).flatten()
}

fn state() -> &'static State {
    STATE.get_or_init(|| {
        let mut last: HashMap<u64, u64> = HashMap::new();
        // Per world: the sessions that visited it, and each key's last session there.
        let mut visits: HashMap<String, std::collections::BTreeSet<u64>> = HashMap::new();
        let mut world_last: HashMap<String, HashMap<u64, u64>> = HashMap::new();
        let mut top = 0u64;
        let mut lines = 0u64;
        // Each key's last session and its place among that session's lines.
        let mut placed: HashMap<u64, (u64, u32)> = HashMap::new();
        let mut places: HashMap<u64, u32> = HashMap::new();
        if let Some(text) = PATH.get().and_then(|p| std::fs::read_to_string(p).ok()) {
            for l in text.lines() {
                let mut it = l.split_whitespace();
                let (Some(s), Some(k)) = (it.next().and_then(|s| s.parse::<u64>().ok()), it.next().and_then(|k| u64::from_str_radix(k, 16).ok())) else { continue };
                lines += 1;
                top = top.max(s);
                let e = last.entry(k).or_insert(0);
                *e = (*e).max(s);
                let n = places.entry(s).or_insert(0);
                let e = placed.entry(k).or_insert((s, *n));
                if s > e.0 {
                    *e = (s, *n);
                }
                *n += 1;
                if let Some(w) = it.next() {
                    visits.entry(w.to_string()).or_default().insert(s);
                    let e = world_last.entry(w.to_string()).or_default().entry(k).or_insert(0);
                    *e = (*e).max(s);
                }
            }
        }
        let session = top + 1;
        let keep = keep_sessions();
        let recent: HashSet<u64> = last.iter().filter(|&(_, &s)| s + keep >= session).map(|(&k, _)| k).collect();
        // A world's window: its last `keep_visits` visiting sessions.
        let first_kept = |w: &str| visits.get(w).and_then(|v| v.iter().rev().nth(keep_visits().saturating_sub(1)).copied()).unwrap_or(0);
        // (`DS_PIPE_RECENT_VISITS=0`: none, the sessions' rule alone.)
        let by_world: HashMap<String, HashSet<u64>> = world_last
            .iter()
            .filter(|_| keep_visits() > 0)
            .map(|(w, keys)| {
                let from = first_kept(w);
                (w.clone(), keys.iter().filter(|&(_, &s)| s >= from).map(|(&k, _)| k).collect())
            })
            .collect();
        // A file of many repeated or old lines is written again with each
        // key's last session (keys older than four times the window go) and,
        // for each world, each key's last session in the world's window.
        let world_lines: usize = world_last.values().map(|m| m.len()).sum();
        if lines > 2 * (last.len() + world_lines) as u64 + 4096 {
            if let Some(p) = PATH.get() {
                let mut out = String::new();
                // A rewrite must preserve first-use order too: hash-map iteration
                // would scramble the next boot's preparation ranks.
                let mut rows: Vec<(u64, u32, u64, &str)> = Vec::new();
                for (&k, &s) in &last {
                    if s + 4 * keep >= session {
                        rows.push((s, placed[&k].1, k, ""));
                    }
                }
                for (w, keys) in &world_last {
                    let from = first_kept(w);
                    for (k, s) in keys {
                        if *s >= from {
                            rows.push((*s, placed[k].1, *k, w.as_str()));
                        }
                    }
                }
                rows.sort_unstable();
                for (s, _, k, w) in rows {
                    out.push_str(&format!("{s} {k:016x} {w}\n"));
                }
                let tmp = p.with_extension("used.tmp");
                if std::fs::write(&tmp, out).is_ok() {
                    let _ = std::fs::rename(&tmp, p);
                }
            }
        }
        STATS[2].store(recent.len() as u64, Ordering::Relaxed);
        STATS[3].store(lines, Ordering::Relaxed);
        STATS[4].store(by_world.values().map(|s| s.len() as u64).sum(), Ordering::Relaxed);
        crate::info!(
            "gpu: pipeline uses: session {session}, {} pipelines used in the last {keep} sessions, {} worlds with their last {} visits' ({} keys) ({lines} lines read)",
            recent.len(),
            by_world.len(),
            keep_visits(),
            STATS[4].load(Ordering::Relaxed)
        );
        let _ = std::thread::Builder::new().name("pipe-uses".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            flush();
        });
        let back = ahead_sessions();
        let latest = ahead_order(&placed, top, back);
        State { session, recent, by_world, latest }
    })
}

/// Whether a recent session used the pipeline of `key`, or a recent visit of the world being
/// played (`note_world`).
pub fn recent(key: u64) -> bool {
    let s = state();
    if s.recent.contains(&key) {
        return true;
    }
    let here = world_name(WORLD.load(Ordering::Acquire)).and_then(|w| s.by_world.get(&w)).is_some_and(|k| k.contains(&key));
    if here {
        STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    here
}

/// A draw or dispatch used the pipeline of `key`; `first` is called at its first use this session.
#[inline]
pub fn note_with(key: u64, first: impl FnOnce()) {
    let world = WORLD.load(Ordering::Relaxed);
    if HERE.with(|h| {
        let h = h.borrow();
        h.0 == world && h.1.contains(&key)
    }) {
        return;
    }
    if note_slow(key, world) {
        first();
    }
}

#[cold]
fn note_slow(key: u64, world: u64) -> bool {
    HERE.with(|h| {
        let mut h = h.borrow_mut();
        if h.0 != world {
            *h = (world, Default::default());
        }
        h.1.insert(key);
    });
    // Keep insertion and enqueue in one order across recording threads.
    let mut noted = NOTED.lock();
    let noted = noted.get_or_insert_with(Default::default);
    let first = noted.insert((key, world));
    if first {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        PENDING.lock().push((key, world));
    }
    first
}

/// Appends the keys used since the last flush.
pub fn flush() {
    super::precompile::used::flush();
    let keys = std::mem::take(&mut *PENDING.lock());
    if keys.is_empty() {
        return;
    }
    let Some(p) = PATH.get() else { return };
    let s = state().session;
    let mut out = String::with_capacity(keys.len() * 30);
    for (k, w) in &keys {
        match world_name(*w) {
            Some(name) => out.push_str(&format!("{s} {k:016x} {name}\n")),
            None => out.push_str(&format!("{s} {k:016x}\n")),
        }
    }
    match std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(out.as_bytes())) {
        Ok(()) => {
            STATS[1].fetch_add(keys.len() as u64, Ordering::Relaxed);
        }
        Err(e) => {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                crate::warn!("gpu: pipeline uses not stored in {} ({e})", p.display());
            }
        }
    }
}

/// Status line part.
pub fn line() -> String {
    if STATE.get().is_none() {
        return String::new();
    }
    format!(
        "pipeline uses (session {}): {} pipelines used this session (once a world), {} written; {} used in recent sessions, {} in the worlds' recent visits; {} kept or made ahead only for the world being played",
        state().session,
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        STATS[2].load(Ordering::Relaxed),
        STATS[4].load(Ordering::Relaxed),
        STATS[5].load(Ordering::Relaxed)
    )
}

#[test]
fn ahead_uses_only_the_last_session_in_first_use_order() {
    let placed = HashMap::from([(10, (4, 0)), (20, (5, 7)), (30, (5, 2)), (40, (3, 0))]);
    let last = ahead_order(&placed, 5, 1);
    assert_eq!(last, HashMap::from([(30, 0), (20, 1)]));
    assert_eq!(ahead_order(&placed, 5, 2), HashMap::from([(30, 0), (20, 1), (10, 2)]));
    // A short title-screen-only session must not discard the previous film's work.
    let short = HashMap::from([(10, (4, 0)), (20, (4, 7)), (30, (5, 0))]);
    assert_eq!(ahead_order(&short, 5, 2), HashMap::from([(30, 0), (10, 1), (20, 2)]));
    assert!(ahead_order(&placed, 5, 0).is_empty());
    assert!(ahead_order(&HashMap::new(), 0, 1).is_empty());
}
