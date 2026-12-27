//! Diagnosis (`drawlog on|off`): every draw and dispatch as it is recorded, so that a picture
//! that lacks surfaces can be compared with the one beside it: which draws are missing, which had
//! other arguments, which were recorded and dropped. The CPU knows all of it: indirect counts and
//! arguments are waited for and read here. Written at `off` into the run's directory: records of
//! WORDS little-endian u32 (`drawlog-<flip>.bin`), and the names by their hash (`.txt`).
//! Work recorded ahead carries the flip queued then, not its own: frames are told by submission
//! (a chunk's by its run's), and what was dropped to be recorded again by the lines around it.
//! Each thread writes a buffer of its own.

use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub static ON: AtomicBool = AtomicBool::new(false);
pub const WORDS: usize = 20;
/// Records a thread keeps at most (80 MB).
const MOST: usize = 1 << 20;

/// Kinds of record beside 1 to 3 (`Entry::kind`): what this thread recorded from here on may be
/// dropped (a chunk, or work past a run or a label wait); all since its last such line was; a
/// parallel run was split (`args`: its first packet), by the submission it is of.
pub const HELD: u32 = 4;
pub const DROPPED: u32 = 5;
pub const RUN: u32 = 6;

#[derive(Default)]
struct Local {
    thread: u32,
    records: Vec<[u32; WORDS]>,
    names: std::collections::HashMap<u32, String>,
    left_out: u64,
}

/// The buffers of the log going on, and its number.
static ALL: Mutex<Vec<Arc<Mutex<Local>>>> = Mutex::new(Vec::new());
static NUMBER: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MINE: RefCell<(u64, Arc<Mutex<Local>>)> = RefCell::new((0, Default::default()));
    /// The parallel run this thread records a chunk of, and the chunk (0: a command processor's own).
    static CHUNK: Cell<(u32, u32)> = const { Cell::new((0, 0)) };
}

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// What a record says beside its flip, its thread and its outcome.
/// `kind`: 1 a draw, 2 a dispatch, 3 a multi-draw packet (`args`: its count in memory, the count
/// used, the first draw executed here, the draws recorded, the hash of its argument records).
#[derive(Default)]
pub struct Entry<'a> {
    pub kind: u32,
    pub by: &'a str,
    pub packet: u64,
    pub programs: [u64; 2],
    /// Depth target, first colour target (their registers), a hash of the depth and viewport state.
    pub targets: [u32; 3],
    pub args: [u32; 6],
    pub outcome: &'a str,
    /// The command processor's submission (a worker's record takes its run and chunk instead).
    pub sub: u64,
}

/// (Numbers in an outcome, addresses above all, would make each one its own name: up to the first
/// digit; a queue's name whole.)
fn name(l: &mut Local, s: &str) -> u32 {
    let h = hash(s.bytes().map(u32::from));
    l.names.entry(h).or_insert_with(|| s.to_string());
    h
}

pub fn note(e: Entry) {
    let number = NUMBER.load(Ordering::Relaxed);
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != number {
            static THREADS: AtomicU32 = AtomicU32::new(0);
            let l = Local { thread: THREADS.fetch_add(1, Ordering::Relaxed), records: Vec::with_capacity(1 << 16), ..Default::default() };
            *m = (number, Arc::new(Mutex::new(l)));
            ALL.lock().push(m.1.clone());
        }
        let mut l = m.1.lock();
        if l.records.len() >= MOST {
            l.left_out += 1;
            return;
        }
        let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) as u32;
        let outcome = e.outcome.split(|c: char| c.is_ascii_digit()).next().unwrap_or("");
        let (by, outcome) = (name(&mut l, e.by), name(&mut l, outcome));
        let (run, part) = CHUNK.with(|c| c.get());
        let [a, b, c, d, f, g] = e.args;
        let [z, t, s] = e.targets;
        let thread = l.thread;
        l.records.push([
            flip, e.kind, by, outcome, e.packet as u32, (e.packet >> 32) as u32, (e.programs[0] >> 8) as u32, (e.programs[1] >> 8) as u32, z, t, s, a, b, c, d, f, g,
            thread, run, if run != 0 { part } else { e.sub as u32 },
        ]);
    });
}

/// This thread records chunk `part` of parallel run `run` from here on (0: none).
pub fn chunk(run: u64, part: usize) {
    CHUNK.with(|c| c.set((run as u32, part as u32)));
    if run != 0 && on() {
        note(Entry { kind: HELD, ..Default::default() });
    }
}

/// `HELD` or `DROPPED` for this thread.
pub fn mark(kind: u32) {
    if on() {
        note(Entry { kind, ..Default::default() });
    }
}

/// FNV-1a over words.
pub fn hash(words: impl Iterator<Item = u32>) -> u32 {
    words.fold(0x811C_9DC5, |h, w| (h ^ w).wrapping_mul(0x0100_0193).rotate_left(5))
}

/// `drawlog on|off`: what was written, at `off`.
pub fn switch(on: bool, flip: u64) -> Option<String> {
    if on {
        ALL.lock().clear();
        NUMBER.fetch_add(1, Ordering::SeqCst);
        ON.store(true, Ordering::SeqCst);
        return None;
    }
    if !ON.swap(false, Ordering::SeqCst) {
        return None;
    }
    let all = std::mem::take(&mut *ALL.lock());
    let dir = crate::run_dir()?;
    let (mut bytes, mut names, mut left, mut n) = (Vec::new(), std::collections::BTreeMap::new(), 0, 0);
    for l in all {
        let l = std::mem::take(&mut *l.lock());
        bytes.extend(l.records.iter().flatten().flat_map(|w| w.to_le_bytes()));
        n += l.records.len();
        left += l.left_out;
        names.extend(l.names);
    }
    let text: String = names.iter().map(|(n, s)| format!("{n}\t{s}\n")).collect();
    let name = format!("drawlog-{flip}");
    let written = std::fs::write(dir.join(format!("{name}.bin")), bytes).and_then(|()| std::fs::write(dir.join(format!("{name}.txt")), text));
    Some(format!("{name}: {n} records of {WORDS} words, {left} left out, {written:?}"))
}

#[test]
fn a_hash_tells_order_and_value() {
    assert_ne!(hash([1, 2].into_iter()), hash([2, 1].into_iter()));
    assert_ne!(hash([0].into_iter()), hash([0, 0].into_iter()));
}
