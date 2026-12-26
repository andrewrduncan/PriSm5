//! Stores to guest memory that no binding lists: a program with a buffer descriptor only it knows
//! when it runs, or an address it computes (`shaders::Translated::writes_unbound`).
//!
//! Between commands on the GPU nothing is missing for them: the title's barriers are full ones, a
//! batch begins with one, and a label wait orders whole batches. But what reads guest memory on the
//! CPU while a command is recorded asks the lists of written ranges first (`Exec::snapshot_as`,
//! `Exec::pre_copy`, `Exec::sync_for`), and such a store is on none of them: a small buffer it is
//! about to fill was copied as it was before.
//!
//! With `tune unlisted_reads` a batch that holds such a program lists `PLACE` too, where no memory
//! is ever mapped. The lists then carry it as they do any range (open, closed, submitted, done), and
//! "may an unfinished batch store anywhere" is a question about `PLACE`:
//! - 1: what is read meanwhile is counted, nothing else changes;
//! - 2: a dispatch binds its read-only buffers in place then, where the GPU's own order holds, and
//!   takes no copy of them. Draws keep their copies: the title's CPU writes their constants anew for
//!   the next frame before the GPU has read them;
//! - 3: everything read on the CPU waits for that batch first (exact, and as slow as it sounds).
//!
//! Not covered: a store of an earlier chunk of the same parallel run its worker has not recorded
//! yet (copies taken beside one are counted at the chunk's turn, `missed`), and (at 2) the
//! descriptors and scalar data read on the CPU.
//!
//! What walks the lists compares addresses, looks them up in tables of its own or skips what lies
//! outside the ranges it keeps; none reads or protects the memory of a range.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The range a batch with such a program lists beside what it writes: in the first 64 KiB, which
/// neither Linux (`mmap_min_addr`) nor Windows maps for anyone.
pub const PLACE: (u64, u64) = (0x1000, 4);
const _: () = assert!(PLACE.0 + PLACE.1 <= 0x1_0000);

/// Whether such a program was ever recorded: until then there is nothing to ask.
static SEEN: AtomicBool = AtomicBool::new(false);

/// How a command read while such a batch was unfinished (`note`).
pub const COPIED_NOW: usize = 0;
pub const COPIED_AT_START: usize = 1;
pub const IN_PLACE: usize = 2;
pub const BY_CPU: usize = 3;
const NAMES: [&str; 4] = ["copied while recording", "copied at the batch's start", "bound in place", "descriptors and data read by the CPU"];

static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Batches' programs of the kind recorded.
static WRITERS: AtomicU64 = AtomicU64::new(0);
/// Copies the CPU took in chunks of parallel runs behind an earlier chunk with such a program,
/// which it had not recorded yet: dispatches', draws'; and those of held runs' chunks, whose
/// order is not looked at.
static MISSED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The chunks with any.
static MISSED_CHUNKS: AtomicU64 = AtomicU64::new(0);
/// By (reading program, how): how often, and the largest read (at 1 only: a lock per binding).
static READERS: Mutex<Option<HashMap<(u64, usize), (u64, u64)>>> = Mutex::new(None);

/// A program that stores where no binding lists is recorded.
pub fn writer() {
    WRITERS.fetch_add(1, Ordering::Relaxed);
    SEEN.store(true, Ordering::Release);
}

pub fn seen() -> bool {
    SEEN.load(Ordering::Acquire)
}

/// `program` read [base, base + size) while an unfinished batch may store there.
pub fn note(program: u64, how: usize, base: u64, size: u64) {
    COUNTS[how].fetch_add(1, Ordering::Relaxed);
    if super::tune::unlisted_reads() != 1 {
        return;
    }
    let mut g = READERS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    let first = !m.contains_key(&(program, how));
    if first && m.len() >= 4096 {
        return;
    }
    let e = m.entry((program, how)).or_default();
    *e = (e.0 + 1, e.1.max(size));
    let known = m.len();
    drop(g);
    if first && known <= 60 {
        crate::info!("gpu: program {program:#x} reads {base:#x}+{size:#x} while a batch that may store anywhere is unfinished: {}", NAMES[how]);
    }
}

/// A chunk of a parallel run took `copies` (dispatches', draws') while no such batch was known,
/// and at its turn an earlier part of the run holds one. `held`: a held run's, not judged.
pub fn missed(copies: [u32; 2], held: bool) {
    if copies == [0; 2] {
        return;
    }
    if held {
        MISSED[2].fetch_add(copies[0] as u64 + copies[1] as u64, Ordering::Relaxed);
        return;
    }
    MISSED[0].fetch_add(copies[0] as u64, Ordering::Relaxed);
    MISSED[1].fetch_add(copies[1] as u64, Ordering::Relaxed);
    MISSED_CHUNKS.fetch_add(1, Ordering::Relaxed);
}

/// Status line.
pub fn line() -> String {
    if !seen() {
        return String::new();
    }
    let mut v: Vec<((u64, usize), (u64, u64))> = READERS.lock().iter().flatten().map(|(k, c)| (*k, *c)).collect();
    v.sort_unstable_by_key(|(k, c)| (std::cmp::Reverse(c.0), *k));
    let all: Vec<String> = NAMES.iter().zip(&COUNTS).map(|(n, c)| format!("{} {n}", c.load(Ordering::Relaxed))).collect();
    let top: Vec<String> = v.iter().take(16).map(|((p, how), (n, size))| format!("{p:#x} {n} {} (up to {size} bytes)", NAMES[*how])).collect();
    let missed = MISSED.each_ref().map(|c| c.load(Ordering::Relaxed));
    format!(
        "    reads while a batch that may store anywhere was unfinished (`tune unlisted_reads` {}): {} such programs recorded; {}; copies in {} chunks behind an earlier chunk with one, not known then: {} dispatches', {} draws' ({} in held chunks, order not looked at); {}\n",
        super::tune::unlisted_reads(),
        WRITERS.load(Ordering::Relaxed),
        all.join(", "),
        MISSED_CHUNKS.load(Ordering::Relaxed),
        missed[0],
        missed[1],
        missed[2],
        top.join(", ")
    )
}
