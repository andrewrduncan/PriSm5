//! `tune first_tex` (`DS_FIRST_TEX`, default 0): what textures met for the first time cost under
//! the image cache's one lock (`images::with`), by step, and how long threads waited for that
//! lock by the waiter's thread class, with the longest single wait: per flip beside each frame of 60 ms or more (`first-tex:` lines, as `hitch:` lines go),
//! per frametimes window, and on the status line since the start (FIRST-TEXTURE.md, 25 Dec).
//!
//! The steps are timed where they run under the lock: an image's creation, its memory (a slab's
//! room or an allocation of its own), its bind (`create_image`, a texture's only), its upload and
//! submission when not left for after the lock, `reap`'s wait for older uploads' fences, its
//! write tracking, its sampled hashes, and a new view of any image. `reap`'s wait and the views
//! are counted whenever they happen (both under the lock whether or not a texture is new).
//! Counting only: nothing is changed by it.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Create = 0,
    SlabMemory,
    OwnMemory,
    Bind,
    Upload,
    ReapWait,
    Watch,
    Hash,
    View,
}

const STEPS: usize = 9;
const NAMES: [&str; STEPS] = ["create", "slab memory", "own memory", "bind", "upload+submit", "reap wait", "watch", "hash", "view"];

/// The waiters' thread classes (`images::hold_class`).
const CLASSES: usize = 4;
const CLASS_NAMES: [&str; CLASSES] = ["graphics", "workers", "compute", "other"];

/// first textures, their ns under the lock (whole), ns by step, waits for the lock (>= 1 us) and
/// their ns by the waiter's class; the longest single wait (ns << 2 | class: the larger ns wins).
struct Acc {
    first: AtomicU64,
    held: AtomicU64,
    steps: [AtomicU64; STEPS],
    waits: [AtomicU64; CLASSES],
    wait_ns: [AtomicU64; CLASSES],
    longest: AtomicU64,
}

impl Acc {
    const fn new() -> Self {
        Acc {
            first: AtomicU64::new(0),
            held: AtomicU64::new(0),
            steps: [const { AtomicU64::new(0) }; STEPS],
            waits: [const { AtomicU64::new(0) }; CLASSES],
            wait_ns: [const { AtomicU64::new(0) }; CLASSES],
            longest: AtomicU64::new(0),
        }
    }
    /// The summed fields, then the longest (kept as a maximum).
    fn fields(&self) -> impl Iterator<Item = &AtomicU64> {
        [&self.first, &self.held].into_iter().chain(self.steps.iter()).chain(self.waits.iter()).chain(self.wait_ns.iter()).chain([&self.longest])
    }
    /// Its values, and zeroes it (each field taken at once: nothing added meanwhile is lost).
    fn take(&self) -> Vec<u64> {
        self.fields().map(|f| f.swap(0, Relaxed)).collect()
    }
    fn add(&self, v: &[u64]) {
        for (i, (f, x)) in self.fields().zip(v).enumerate() {
            if i == LONGEST {
                f.fetch_max(*x, Relaxed);
            } else {
                f.fetch_add(*x, Relaxed);
            }
        }
    }
    fn get(&self) -> Vec<u64> {
        self.fields().map(|f| f.load(Relaxed)).collect()
    }
}

/// Where the figures sit in `Acc::take`'s values.
const STEP0: usize = 2;
const WAITS0: usize = STEP0 + STEPS;
const WAIT_NS0: usize = WAITS0 + CLASSES;
const LONGEST: usize = WAIT_NS0 + CLASSES;

/// This flip's, this window's, and since the start.
static FLIP: Acc = Acc::new();
static WINDOW: Acc = Acc::new();
static TOTAL: Acc = Acc::new();

#[inline]
pub fn on() -> bool {
    super::tune::first_tex()
}

/// A clock for a step, when counting.
#[inline]
pub fn start() -> Option<Instant> {
    on().then(Instant::now)
}

/// A step that began at `t` (from `start`) ends.
#[inline]
pub fn end(s: Step, t: Option<Instant>) {
    if let Some(t) = t {
        step_ns(s, t.elapsed().as_nanos() as u64);
    }
}

pub fn step_ns(s: Step, ns: u64) {
    FLIP.steps[s as usize].fetch_add(ns, Relaxed);
}

/// A thread of `class` (`images::hold_class`: graphics, workers, compute, other) waited `ns` for
/// the image cache's lock.
pub fn lock_wait(ns: u64, class: usize) {
    if ns >= 1000 {
        let c = class.min(CLASSES - 1);
        FLIP.waits[c].fetch_add(1, Relaxed);
        FLIP.wait_ns[c].fetch_add(ns, Relaxed);
        FLIP.longest.fetch_max(ns << 2 | c as u64, Relaxed);
    }
}

/// A texture met for the first time, from its creation on: counted, with its time, when dropped.
pub struct First(Instant);

impl First {
    pub fn new() -> Self {
        First(Instant::now())
    }
}

impl Drop for First {
    fn drop(&mut self) {
        FLIP.first.fetch_add(1, Relaxed);
        FLIP.held.fetch_add(self.0.elapsed().as_nanos() as u64, Relaxed);
    }
}

fn text(v: &[u64]) -> String {
    let ms = |ns: u64| ns as f64 / 1e6;
    let steps: Vec<String> = (0..STEPS).filter(|&k| v[STEP0 + k] > 0).map(|k| format!("{} {:.1}", NAMES[k], ms(v[STEP0 + k]))).collect();
    let waits: Vec<String> = (0..CLASSES).filter(|&c| v[WAITS0 + c] > 0).map(|c| format!("{} {} of {:.1} ms", CLASS_NAMES[c], v[WAITS0 + c], ms(v[WAIT_NS0 + c]))).collect();
    let longest = if v[LONGEST] == 0 { String::new() } else { format!("; longest wait {:.1} ms ({})", ms(v[LONGEST] >> 2), CLASS_NAMES[(v[LONGEST] & 3) as usize]) };
    format!(
        "{} first textures, {:.1} ms under the image lock; steps under the lock, ms: {}; waits for the image lock: {}{}",
        v[0],
        ms(v[1]),
        if steps.is_empty() { "none".to_string() } else { steps.join(", ") },
        if waits.is_empty() { "none".to_string() } else { waits.join(", ") },
        longest
    )
}

/// Flip `n`, `us` after the one before (`hitch::flip`): this flip's figures go to the window's and
/// the total, and beside a frame of 60 ms or more they are logged.
pub fn flip(n: u64, us: u64) {
    if !on() {
        return;
    }
    if let Some(line) = roll(n, us) {
        crate::info!("{line}");
    }
}

fn roll(n: u64, us: u64) -> Option<String> {
    let v = FLIP.take();
    WINDOW.add(&v);
    TOTAL.add(&v);
    (us >= 60_000).then(|| format!("first-tex: flip {n} took {:.0} ms: {}", us as f64 / 1e3, text(&v)))
}

/// The status line's (since the start; "" when off).
pub fn status_line() -> String {
    if !on() {
        return String::new();
    }
    format!("    first textures since the start: {}\n", text(&TOTAL.get()))
}

/// The frametimes window's clause since the last ("" when off).
pub fn window_clause() -> String {
    if !on() {
        return String::new();
    }
    format!("; first textures: {}", text(&WINDOW.take()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flip's steps, first textures and lock waits roll into the window and the total, and a
    /// frame of 60 ms or more names them; a shorter one doesn't (statics shared: deltas only, one
    /// test).
    #[test]
    fn a_flips_first_textures_roll_up_and_long_frames_name_them() {
        let total0 = TOTAL.get();
        {
            let _f = First::new();
            step_ns(Step::Create, 2_000_000);
            step_ns(Step::OwnMemory, 3_000_000);
            step_ns(Step::ReapWait, 500_000);
        }
        lock_wait(4_000_000, 1);
        lock_wait(1_500_000, 0);
        lock_wait(2_500_000, 1);
        lock_wait(500, 0); // under 1 us: not a wait
        let line = roll(7, 75_000).expect("a 75 ms frame is named");
        assert!(line.starts_with("first-tex: flip 7 took 75 ms: 1 first textures"), "{line}");
        assert!(line.contains("create 2.0, own memory 3.0, reap wait 0.5"), "{line}");
        assert!(line.contains("waits for the image lock: graphics 1 of 1.5 ms, workers 2 of 6.5 ms; longest wait 4.0 ms (workers)"), "{line}");
        step_ns(Step::View, 1_000_000);
        assert!(roll(8, 33_000).is_none(), "a 33 ms frame is not named");
        let d: Vec<u64> = TOTAL.get().iter().zip(&total0).map(|(a, b)| a - b).collect();
        assert_eq!(d[0], 1, "first textures");
        assert_eq!(d[STEP0 + Step::Create as usize], 2_000_000);
        assert_eq!(d[STEP0 + Step::View as usize], 1_000_000, "the second flip's view");
        assert_eq!((d[WAITS0 + 1], d[WAIT_NS0 + 1]), (2, 6_500_000), "two workers' waits");
        assert!(TOTAL.get()[LONGEST] >> 2 >= 4_000_000, "the longest kept as a maximum");
        assert!(text(&TOTAL.get()).contains("ms under the image lock"));
    }
}
