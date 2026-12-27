//! Diagnosis (`drawlog on|off`): every draw and dispatch as it is recorded, so that a picture
//! that lacks surfaces can be compared with the one beside it: which draws are missing, which had
//! other arguments, which were recorded and dropped. The CPU knows all of it: indirect counts and
//! arguments are waited for and read here. Written at `off` into the run's directory: records of
//! WORDS little-endian u32 (`drawlog-<flip>.bin`), and the outcomes' names (`.txt`).

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

pub static ON: AtomicBool = AtomicBool::new(false);
pub const WORDS: usize = 18;
/// Records kept at most (~300 MB).
const MOST: usize = 4 << 20;

struct Log {
    records: Vec<[u32; WORDS]>,
    names: std::collections::HashMap<String, u32>,
    left_out: u64,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// What a record says beside its flip, its thread and its outcome.
/// `kind`: 1 a draw, 2 a dispatch, 3 a multi-draw packet (`args`: its count in memory, the count
/// used, the first draw executed here, the draws recorded, the hash of its argument records).
pub struct Entry<'a> {
    pub kind: u32,
    pub by: &'a str,
    pub packet: u64,
    pub programs: [u64; 2],
    /// Depth target, first colour target (their registers), a hash of the depth and viewport state.
    pub targets: [u32; 3],
    pub args: [u32; 6],
    pub outcome: &'a str,
}

pub fn note(e: Entry) {
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) as u32;
    let mut g = LOG.lock();
    let Some(l) = g.as_mut() else { return };
    if l.records.len() >= MOST {
        l.left_out += 1;
        return;
    }
    // (Numbers in an outcome, addresses above all, would make each one its own name.)
    let mut id = |s: &str| {
        let s: String = s.split(|c: char| c.is_ascii_digit()).next().unwrap_or("").chars().take(80).collect();
        let n = l.names.len() as u32;
        *l.names.entry(s).or_insert(n)
    };
    let (by, outcome) = (id(&e.by.replace(|c: char| c.is_ascii_digit(), "n")), id(e.outcome));
    let [a, b, c, d, f, g_] = e.args;
    let [z, t, s] = e.targets;
    l.records.push([
        flip, e.kind, by, outcome, e.packet as u32, (e.packet >> 32) as u32, (e.programs[0] >> 8) as u32, (e.programs[1] >> 8) as u32, z, t, s, a, b, c, d, f, g_,
        // (A worker's part or a thread's, to put what one thread recorded in its order.)
        THREAD.with(|t| *t),
    ]);
}

static THREADS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
thread_local! {
    static THREAD: u32 = THREADS.fetch_add(1, Ordering::Relaxed);
}

/// FNV-1a over words.
pub fn hash(words: impl Iterator<Item = u32>) -> u32 {
    words.fold(0x811C_9DC5, |h, w| (h ^ w).wrapping_mul(0x0100_0193).rotate_left(5))
}

/// `drawlog on|off`: what was written, at `off`.
pub fn switch(on: bool, flip: u64) -> Option<String> {
    if on {
        *LOG.lock() = Some(Log { records: Vec::with_capacity(1 << 20), names: Default::default(), left_out: 0 });
        ON.store(true, Ordering::Relaxed);
        return None;
    }
    ON.store(false, Ordering::Relaxed);
    let l = LOG.lock().take()?;
    let dir = crate::run_dir()?;
    let bytes: Vec<u8> = l.records.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let mut names: Vec<(u32, String)> = l.names.into_iter().map(|(s, n)| (n, s)).collect();
    names.sort();
    let text: String = names.iter().map(|(n, s)| format!("{n}\t{s}\n")).collect();
    let name = format!("drawlog-{flip}");
    let written = std::fs::write(dir.join(format!("{name}.bin")), bytes).and_then(|()| std::fs::write(dir.join(format!("{name}.txt")), text));
    Some(format!("{name}: {} records of {WORDS} words, {} left out, {written:?}", l.records.len(), l.left_out))
}

#[test]
fn a_hash_tells_order_and_value() {
    assert_ne!(hash([1, 2].into_iter()), hash([2, 1].into_iter()));
    assert_ne!(hash([0].into_iter()), hash([0, 0].into_iter()));
}
