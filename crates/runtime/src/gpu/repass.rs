//! Clear passes given again over memory nobody wrote since (`tune block_pass_again`).
//!
//! A single-colour fast clear stores its colour at the start of every 256-byte block of an image's
//! memory (`verify::block_origin_fill`): scattered 4-byte stores over the bus, 130,560 of them for a
//! 4K image. A title that clears the same image to the same colour in every frame, and draws into
//! it only on the card, has us store the same bytes where they still stand. Whether that is so is
//! counted here, and what else wrote the range in between; nothing is left out yet.

use std::panic::Location;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use parking_lot::Mutex;

/// Ranges followed at most (a title clears a few images this way).
const RANGES: usize = 16;

/// A pass's range since its last run.
#[derive(Clone, Debug, PartialEq)]
struct Entry {
    base: u64,
    bytes: u64,
    element: Vec<u8>,
    /// The moment its CPU writes are followed from (`precache::watch`).
    since: u64,
    /// The first write by the card or the command processor since then, a remap as well: where it
    /// was noted.
    written: Option<&'static Location<'static>>,
}

static ENTRIES: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);
/// The entries' bounds: most writes end at these two loads.
static LO: AtomicU64 = AtomicU64::new(u64::MAX);
static HI: AtomicU64 = AtomicU64::new(0);

/// What a pass found: [the first of its range, the same bytes still there, another length or
/// colour, written by the CPU, written by the card, bytes of the second].
static FOUND: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Writes taken for a pass's own, by place: exactly its range noted outside it (at a stretch's
/// commit, or another's), a part of it noted inside.
static SAME_RANGE: Mutex<Vec<(&'static Location<'static>, u64)>> = Mutex::new(Vec::new());
/// The writers of `FOUND[4]`.
static WRITERS: Mutex<Vec<(&'static Location<'static>, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The range of the pass this thread records now: its own writes are none of another's.
    static OWN: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// While it lives, this thread records the pass over its range.
pub struct Recording(());

impl Drop for Recording {
    fn drop(&mut self) {
        OWN.with(|o| o.set((0, 0)));
    }
}

fn add(list: &Mutex<Vec<(&'static Location<'static>, u64)>>, at: &'static Location<'static>) {
    let mut g = list.lock();
    if let Some(x) = g.iter_mut().find(|x| x.0 == at) {
        x.1 += 1;
        return;
    }
    if g.len() < 32 {
        g.push((at, 1));
    }
}

/// A recognised pass is recorded now over [base, base + bytes): judged against its last run, and
/// followed anew from here.
pub fn pass(base: u64, bytes: u64, element: &[u8]) -> Recording {
    pass_with(base, bytes, element, super::precache::unwritten_since, super::precache::watch)
}

fn pass_with(base: u64, bytes: u64, element: &[u8], unwritten: impl Fn(u64, u64, u64) -> bool, watch: impl Fn(u64, u64) -> u64) -> Recording {
    OWN.with(|o| o.set((base, bytes)));
    let last = ENTRIES.lock().iter().find(|e| e.base == base).cloned();
    let kind = match &last {
        None => 0,
        Some(e) if e.bytes != bytes || e.element != element => 2,
        Some(Entry { written: Some(at), .. }) => {
            add(&WRITERS, at);
            4
        }
        Some(e) if !unwritten(base, bytes, e.since) => 3,
        Some(_) => 1,
    };
    FOUND[kind].fetch_add(1, Relaxed);
    if kind == 1 {
        FOUND[5].fetch_add(bytes, Relaxed);
    }
    // (The mark first: a CPU write between it and the entry counts as one after the pass.)
    let since = watch(base, bytes);
    let entry = Entry { base, bytes, element: element.to_vec(), since, written: None };
    let mut g = ENTRIES.lock();
    match g.iter().position(|e| e.base == base) {
        Some(i) => g[i] = entry,
        None => {
            if g.len() >= RANGES {
                g.remove(0);
            }
            g.push(entry);
        }
    }
    LO.fetch_min(base, AcqRel);
    HI.fetch_max(base + bytes, AcqRel);
    COUNT.store(g.len(), Release);
    Recording(())
}

/// Guest [a, a + n) is written by the card or the command processor, or mapped anew.
#[inline]
#[track_caller]
pub fn written(a: u64, n: u64) {
    if COUNT.load(Relaxed) != 0 && n != 0 && a < HI.load(Relaxed) && a.saturating_add(n) > LO.load(Relaxed) {
        written_near(a, n, Location::caller());
    }
}

fn written_near(a: u64, n: u64, at: &'static Location<'static>) {
    let own = OWN.with(|o| o.get());
    // (Of the pass being recorded here: a part of its range too, as a binding's placement notes it.)
    let ours = own.1 != 0 && a >= own.0 && a.saturating_add(n) <= own.0 + own.1;
    let mut same = ours && own != (a, n);
    for e in ENTRIES.lock().iter_mut().filter(|e| e.base < a.saturating_add(n) && a < e.base + e.bytes) {
        if (a, n) == (e.base, e.bytes) {
            same |= own != (a, n);
        } else if e.written.is_none() && !ours {
            e.written = Some(at);
        }
    }
    if same {
        add(&SAME_RANGE, at);
    }
}

/// The status line ("" before any pass was judged).
pub fn line() -> String {
    let f: [u64; 6] = std::array::from_fn(|i| FOUND[i].load(Relaxed));
    let all: u64 = f[..5].iter().sum();
    if all == 0 {
        return String::new();
    }
    let places = |l: &Mutex<Vec<(&'static Location<'static>, u64)>>| {
        let mut v = l.lock().clone();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        v.iter().take(6).map(|(l, n)| format!("{}:{} {n}", l.file().rsplit('/').next().unwrap_or(""), l.line())).collect::<Vec<_>>().join(", ")
    };
    format!(
        "\n    clear passes given again (`tune block_pass_again`, counted only): {all} passes, {} with the same bytes still there ({} MiB of range), {} the first, {} another length or colour, {} written by the CPU since, {} by the card or mapped anew ({}); taken for its own: {}",
        f[1], f[5] >> 20, f[0], f[2], f[3], f[4], places(&WRITERS), places(&SAME_RANGE)
    )
}

#[cfg(test)]
#[test]
fn a_pass_over_memory_nobody_wrote_is_found_again() {
    // (Far from any other test's ranges.)
    let (b, n) = (0x7E_0000_0000u64, 0x1_0000u64);
    let judged = |element: &[u8], cpu_clean: bool| {
        let before: [u64; 5] = std::array::from_fn(|i| FOUND[i].load(Relaxed));
        let r = pass_with(b, n, element, |_, _, since| since == 7 && cpu_clean, |_, _| 7);
        // (Its own writes, noted while it is recorded.)
        written(b, n);
        written(b + 8, 4);
        drop(r);
        (0..5).find(|&i| FOUND[i].load(Relaxed) != before[i]).unwrap()
    };
    assert_eq!(judged(&[1; 4], true), 0, "the first");
    assert_eq!(judged(&[1; 4], true), 1, "the same again");
    assert_eq!(judged(&[2; 4], true), 2, "another colour");
    assert_eq!(judged(&[2; 4], false), 3, "the CPU wrote");
    written(b + 0x100, 4);
    assert_eq!(judged(&[2; 4], true), 4, "the card wrote one word");
    written(b + n, 4);
    written(b - 4, 4);
    assert_eq!(judged(&[2; 4], true), 1, "its neighbours are none of it");
    // A stretch's commit notes the pass's own range once more: counted apart, no write by another.
    written(b, n);
    assert_eq!(judged(&[2; 4], true), 1);
    assert!(SAME_RANGE.lock().iter().any(|x| x.1 >= 1));
}
