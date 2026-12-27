//! Diagnosis (`DS_BONE_WATCH=<bones>,<job records>,<draw records>`, hex guest addresses): where the
//! bones a skinned draw reads go wrong. An engine computes every bone of a frame into one buffer on
//! a compute queue; the jobs take their output place from one buffer of 128-byte instance records,
//! the draws theirs from another copy of it (`PLACE_AT`). Copied on the card, out of the mirror, at
//! barriers that are recorded anyway:
//! - `After`: the bones and the jobs' records, once jobs have written bones (on whichever recorder);
//! - `Before`: the bones and the draws' records, once the draws' records are written, before the
//!   frame's draws;
//! - `End`: the same at the frame's flip, after its draws.
//!
//! Each copy ends with a stamp written by the card: one that is missing later belongs to commands
//! never submitted (a parallel chunk dropped at its turn). Compared some frames later on a thread
//! of its own (`compare`); nothing waits here. The copies add barriers, so a fault that no longer
//! shows with the watch on proves nothing.

use super::hal;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// An instance record's size, how many there are, and the byte its bones' place is at.
const RECORD: u64 = 128;
const RECORDS: u64 = 19_968;
const PLACE_AT: usize = 0x60;
/// A bone: three rows of four floats.
const BONE: u64 = 48;
const BONES: u64 = 524_288;
/// Bones copied: a window from a little before the lowest place seen last.
const WINDOW: u64 = 87_040;
const MARGIN: u64 = 4_096;
/// The most bones one instance is taken to have.
const PART: u32 = 512;
const STAMP: u64 = 64;
const RECORDS_AT: u64 = STAMP;
const BONES_AT: u64 = RECORDS_AT + RECORD * RECORDS;
const SLOT: u64 = BONES_AT + BONE * WINDOW;
/// Places for the copies after the jobs, before the draws and at the flip, each kind its own: one
/// kind's many never leave another without.
const PLACES: [std::ops::Range<usize>; 3] = [0..44, 44..56, 56..64];
const SLOTS: usize = 64;
/// Frames after which a copy is compared, and after which its place is used again (a comparison that
/// falls behind finds its copies' stamps changed: `intact`).
const DUE: u64 = 4;
const FREE: u64 = 8;
/// Frames before the compared one whose copies after the jobs are looked at.
const BACK: u64 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Point {
    After,
    Before,
    End,
}

fn watched() -> Option<[u64; 3]> {
    static AT: OnceLock<Option<[u64; 3]>> = OnceLock::new();
    *AT.get_or_init(|| parse(&std::env::var("DS_BONE_WATCH").ok()?))
}

fn parse(v: &str) -> Option<[u64; 3]> {
    let a: Vec<u64> = v.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect();
    a.try_into().ok()
}

#[inline]
pub fn on() -> bool {
    watched().is_some()
}

/// What a write of [a, a + n) makes due: 1 a copy after bone jobs, 2 one before the draws.
#[inline]
pub fn due(a: u64, n: u64) -> u8 {
    let Some([bones, _, draws]) = watched() else { return 0 };
    let meets = |b: u64, len: u64| a < b + len && b < a.saturating_add(n);
    meets(bones, BONE * BONES) as u8 | (meets(draws, RECORD * RECORDS) as u8) << 1
}

#[derive(Clone, Copy)]
struct Taken {
    point: Point,
    flip: u64,
    /// The stamp the card writes, one of its own for every copy.
    stamp: u32,
    /// The first bone copied.
    first: u64,
    /// Recorded by a parallel worker: its run and chunk.
    chunk: Option<(u64, usize)>,
}

struct State {
    buf: hal::Buffer,
    ptr: usize,
    slots: Vec<Option<Taken>>,
    next: u32,
    /// The first bone of the next copies' window.
    first: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Frames compared, copies made, copies without a place, copies never executed, parts compared,
/// frames not compared for want of a copy (`MISSED`), comparisons thrown away (`intact`).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// The last flips a copy found no place in.
static MISSED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Findings: see `line`.
static FOUND: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Parts whose bones before the draws are those of the copy after jobs 0, 1, 2, 3+ flips older.
static AGE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The same of the places the draws' records name, against the jobs' records.
static PLACE_AGE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static DROPPED: Mutex<Vec<(u64, usize, &'static str)>> = Mutex::new(Vec::new());

thread_local! {
    static CHUNK: std::cell::Cell<Option<(u64, usize)>> = const { std::cell::Cell::new(None) };
}

/// This thread records chunk `c` (its run, its place in it) from here on.
pub fn chunk(c: Option<(u64, usize)>) {
    if on() {
        CHUNK.with(|x| x.set(c));
    }
}

/// A chunk was dropped at its turn.
pub fn dropped(run: u64, chunk: usize, why: &'static str) {
    if on() {
        let mut g = DROPPED.lock();
        if g.len() >= 4096 {
            g.drain(..2048);
        }
        g.push((run, chunk, why));
    }
}

/// The place of a copy of `point` in frame `flip`: the one this recorder's earlier copy of the
/// frame has (its commands run in order, and only the newest counts), else one whose copy is old.
fn place(slots: &[Option<Taken>], point: Point, flip: u64, chunk: Option<(u64, usize)>) -> Option<usize> {
    let mine = PLACES[point as usize].clone();
    let own = |c: &Taken| (c.point, c.flip, c.chunk) == (point, flip, chunk);
    mine.clone().find(|&k| slots[k].as_ref().is_some_and(own)).or_else(|| mine.clone().find(|&k| slots[k].is_none_or(|c| c.flip + FREE <= flip)))
}

/// Whether every copy looked at (its slot, its stamp) is still the one that was: a place used again
/// has its stamp cleared before the card writes there.
fn intact(used: &[(usize, u32)], stamp: impl Fn(usize) -> u32) -> bool {
    std::sync::atomic::fence(Ordering::Acquire);
    used.iter().all(|&(k, s)| stamp(k) == s)
}

/// Whether places of the frames looked at with `flip` may be in use again already, copies of frame
/// `latest` being made: a copy gone before the comparison began would be missed by nobody.
fn too_late(flip: u64, latest: u64) -> bool {
    flip + FREE <= latest + BACK
}

/// Whether a copy of the frames looked at with `flip` found no place.
fn missed(list: &[u64], flip: u64) -> Option<u64> {
    list.iter().copied().find(|&m| m <= flip && m + BACK >= flip)
}

/// Records the copies of `point` into `cmd`, outside a rendering instance and between two full
/// barriers of the caller's.
pub fn record(cmd: hal::CmdBuffer, point: Point, flip: u64) {
    let (Some([bones, jobs, draws]), Some((mirror, _))) = (watched(), super::resident::mirror_buffer()) else { return };
    let records = if point == Point::After { jobs } else { draws };
    if !super::resident::holds_range(bones, BONE * BONES) || !super::resident::holds_range(records, RECORD * RECORDS) {
        return;
    }
    let mut g = STATE.lock();
    if g.is_none() {
        match hal::host_buffer(SLOT * SLOTS as u64, hal::BufUsage::TRANSFER_DST) {
            Ok((buf, _mem, ptr)) => *g = Some(State { buf, ptr: ptr as usize, slots: vec![None; SLOTS], next: 0, first: 0 }),
            Err(e) => {
                crate::warn!("bone watch: no host buffer ({e})");
                return;
            }
        }
    }
    let s = g.as_mut().unwrap();
    // (A frame without skinned draws, a title screen's: nothing to compare its end with.)
    if point == Point::End && !s.slots.iter().flatten().any(|c| c.point == Point::Before && c.flip == flip) {
        return;
    }
    let chunk = CHUNK.with(|x| x.get());
    let Some(k) = place(&s.slots, point, flip, chunk) else {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        let mut m = MISSED.lock();
        if m.last() != Some(&flip) {
            if m.len() >= 64 {
                m.remove(0);
            }
            m.push(flip);
        }
        return;
    };
    s.next = s.next.wrapping_add(1).max(1);
    let c = Taken { point, flip, stamp: s.next, first: s.first, chunk };
    s.slots[k] = Some(c);
    let at = SLOT * k as u64;
    // (Its last copy is `FREE` frames old, or this recorder's own, which runs before this one.)
    unsafe { std::ptr::write_volatile((s.ptr as *mut u8).add(at as usize) as *mut u32, 0) };
    std::sync::atomic::fence(Ordering::Release);
    let cmd = hal::Cmd::raw(cmd);
    cmd.copy_buffer(mirror, s.buf, &[
        hal::BufferCopy { src_offset: super::resident::mirror_at(records), dst_offset: at + RECORDS_AT, size: RECORD * RECORDS },
        hal::BufferCopy { src_offset: super::resident::mirror_at(bones + BONE * c.first), dst_offset: at + BONES_AT, size: BONE * WINDOW },
    ]);
    cmd.fill_buffer(s.buf, at, 4, c.stamp);
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
}

/// One copy as the comparison sees it.
#[derive(Clone, Copy)]
struct View<'a> {
    flip: u64,
    chunk: Option<(u64, usize)>,
    records: &'a [u32],
    first: u32,
    bones: &'a [u32],
}

impl<'a> View<'a> {
    fn place(&self, instance: usize) -> u32 {
        self.records[(instance * RECORD as usize + PLACE_AT) / 4]
    }
    fn part(&self, place: u32, n: u32) -> Option<&'a [u32]> {
        let at = place.checked_sub(self.first)? as usize * 12;
        self.bones.get(at..at + 12 * n as usize)
    }
}

#[derive(Default, Debug, PartialEq)]
struct Found {
    parts: u64,
    /// The draws' record names a place no job's record of these copies names for that instance.
    elsewhere: Vec<(usize, u32)>,
    /// By how many flips the newest job's record naming the draws' place is older, and the
    /// instances whose is two flips older or more.
    place_age: [u64; 4],
    late: Vec<(usize, u32, u64)>,
    /// Outside the window copied.
    outside: u64,
    /// Before the draws not what any copy after the jobs held.
    unlike: Vec<(usize, u32, u32)>,
    /// Not the same after the draws as before them.
    changed: Vec<(usize, u32, u32)>,
    /// Bones no body has, before the draws: (instance, bone, already so after the jobs).
    wild: Vec<(usize, u32, bool)>,
    /// By how many flips the newest equal copy after the jobs is older.
    age: [u64; 4],
}

/// A bone that is no finite number, or stretches or moves by more than a scene's body does.
fn wild(b: &[u32]) -> bool {
    b.chunks_exact(4).any(|r| {
        let f = [0, 1, 2, 3].map(|i| f32::from_bits(r[i]));
        let n = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        !(n <= 64.0 && f[3].abs() <= 1000.0)
    })
}

/// The bones of every instance as the draws found them (`before`) and left them (`end`), against
/// what the jobs had written (`after`, newest first).
fn compare(before: View, end: Option<View>, after: &[View]) -> Found {
    let mut out = Found::default();
    let count = before.records.len() / (RECORD as usize / 4);
    // (Records without bones hold 0 or all ones there.)
    let mut places: Vec<(u32, usize)> = (0..count).map(|i| (before.place(i), i)).filter(|p| p.0 != 0 && (p.0 as u64) < BONES).collect();
    places.sort_unstable();
    for k in 0..places.len() {
        let (p, i) = places[k];
        match after.iter().find(|a| a.place(i) == p) {
            Some(a) => {
                let age = before.flip.saturating_sub(a.flip);
                out.place_age[age.min(3) as usize] += 1;
                if age >= 2 {
                    out.late.push((i, p, age));
                }
            }
            None => out.elsewhere.push((i, p)),
        }
        // A part goes to the next place in use.
        let next = places[k + 1..].iter().map(|x| x.0).find(|&x| x != p);
        let n = next.map_or(1, |x| (x - p).min(PART));
        let Some(b) = before.part(p, n) else {
            out.outside += 1;
            continue;
        };
        out.parts += 1;
        match after.iter().find(|a| a.part(p, n) == Some(b)) {
            Some(a) => out.age[before.flip.saturating_sub(a.flip).min(3) as usize] += 1,
            None => {
                let near = after.iter().find_map(|a| a.part(p, n));
                let bone = near.and_then(|a| (0..n).find(|&j| a[12 * j as usize..][..12] != b[12 * j as usize..][..12])).unwrap_or(0);
                out.unlike.push((i, p, bone));
            }
        }
        if let Some(e) = end.and_then(|e| e.part(p, n)) {
            if let Some(j) = (0..n).find(|&j| e[12 * j as usize..][..12] != b[12 * j as usize..][..12]) {
                out.changed.push((i, p, j));
            }
        }
        if let Some(j) = (0..n).find(|&j| wild(&b[12 * j as usize..][..12])) {
            let same = after.iter().any(|a| a.part(p + j, 1).is_some_and(wild));
            out.wild.push((i, p + j, same));
        }
    }
    out
}

/// The main queue flips frame `flip`: the copies of the frame `DUE` flips ago are compared.
pub fn flipped(flip: u64) {
    static TO: OnceLock<std::sync::mpsc::SyncSender<u64>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<u64>(2);
        std::thread::Builder::new().name("bone-watch".into()).spawn(move || rx.iter().for_each(report)).ok();
        tx
    });
    // (A comparison that falls behind leaves frames out: `COUNTS[0]` says how many were made.)
    if flip > DUE {
        to.try_send(flip - DUE).ok();
    }
}

fn report(flip: u64) {
    let (ptr, list) = {
        let g = STATE.lock();
        let Some(s) = g.as_ref() else { return };
        (s.ptr, s.slots.iter().enumerate().filter_map(|(k, c)| c.map(|c| (k, c))).collect::<Vec<_>>())
    };
    let words = |at: u64, n: u64| unsafe { std::slice::from_raw_parts((ptr as *const u8).add(at as usize) as *const u32, (n / 4) as usize) };
    let ran = |k: usize, c: &Taken| unsafe { std::ptr::read_volatile((ptr as *const u8).add(SLOT as usize * k) as *const u32) } == c.stamp;
    let view = |k: usize, c: &Taken| View { flip: c.flip, chunk: c.chunk, records: words(SLOT * k as u64 + RECORDS_AT, RECORD * RECORDS), first: c.first as u32, bones: words(SLOT * k as u64 + BONES_AT, BONE * WINDOW) };
    for (k, c) in &list {
        if c.flip == flip && !ran(*k, c) {
            COUNTS[3].fetch_add(1, Ordering::Relaxed);
            let why = c.chunk.and_then(|(r, i)| DROPPED.lock().iter().rev().find(|d| (d.0, d.1) == (r, i)).map(|d| d.2));
            crate::info!("bone watch: flip {flip}: a copy {:?} in chunk {:?} never ran ({})", c.point, c.chunk, why.unwrap_or("no drop noted"));
        }
    }
    if too_late(flip, list.iter().map(|(_, c)| c.flip).max().unwrap_or(0)) {
        COUNTS[6].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let Some(m) = missed(&MISSED.lock(), flip) {
        COUNTS[5].fetch_add(1, Ordering::Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 40 {
            crate::info!("bone watch: flip {flip} not compared: a copy of flip {m} found no place");
        }
        return;
    }
    let newest = |p: Point| list.iter().filter(|(k, c)| c.point == p && c.flip == flip && ran(*k, c)).max_by_key(|(_, c)| c.stamp);
    let Some((bk, bc)) = newest(Point::Before) else { return };
    let mut after: Vec<&(usize, Taken)> = list.iter().filter(|(k, c)| c.point == Point::After && c.flip <= flip && c.flip + BACK >= flip && ran(*k, c)).collect();
    after.sort_by_key(|(_, c)| std::cmp::Reverse(c.stamp));
    let end = newest(Point::End);
    let used: Vec<(usize, u32)> = after.iter().map(|x| **x).chain([(*bk, *bc)]).chain(end.copied()).map(|(k, c)| (k, c.stamp)).collect();
    let after: Vec<View> = after.iter().map(|(k, c)| view(*k, c)).collect();
    let before = view(*bk, bc);
    let f = compare(before, end.map(|(k, c)| view(*k, c)), &after);
    let shown: Vec<Option<Vec<f32>>> = f.wild.iter().take(2).map(|w| before.part(w.1, 1).map(|b| b.iter().map(|&x| f32::from_bits(x)).collect())).collect();
    // The next copies' window: from the lowest place in use.
    let low = (0..RECORDS as usize).map(|i| before.place(i)).filter(|&p| p != 0 && (p as u64) < BONES).min();
    if !intact(&used, |k| unsafe { std::ptr::read_volatile((ptr as *const u8).add(SLOT as usize * k) as *const u32) }) {
        COUNTS[6].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let (Some(low), Some(s)) = (low, STATE.lock().as_mut()) {
        s.first = (low as u64).saturating_sub(MARGIN).min(BONES - WINDOW);
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[4].fetch_add(f.parts, Ordering::Relaxed);
    for (c, n) in AGE.iter().zip(f.age) {
        c.fetch_add(n, Ordering::Relaxed);
    }
    for (c, n) in PLACE_AGE.iter().zip(f.place_age) {
        c.fetch_add(n, Ordering::Relaxed);
    }
    let n = [f.elsewhere.len() as u64, f.outside, f.unlike.len() as u64, f.changed.len() as u64, f.wild.len() as u64, f.wild.iter().filter(|w| w.2).count() as u64];
    for (c, n) in FOUND.iter().zip(n) {
        c.fetch_add(n, Ordering::Relaxed);
    }
    static LINES: AtomicU64 = AtomicU64::new(0);
    let old = !f.late.is_empty() || f.age[2] + f.age[3] != 0;
    if (old || n.iter().any(|&x| x != 0)) && LINES.fetch_add(1, Ordering::Relaxed) < 400 {
        let from: Vec<String> = after.iter().map(|a| format!("{}{}", a.flip, a.chunk.map_or(String::new(), |c| format!(" chunk {}/{}", c.0, c.1)))).collect();
        let first = |v: &[(usize, u32, u32)]| v.iter().take(4).map(|x| format!("{}@{}+{}", x.0, x.1, x.2)).collect::<Vec<_>>().join(" ");
        crate::info!(
            "bone watch: flip {flip}: {} parts; places' age {:?} late [{}], elsewhere {} {:?}, outside {}, unlike the jobs' {} [{}], changed while drawn {} [{}], wild {} {:?}; age {:?}; copies after jobs: {}",
            f.parts,
            f.place_age,
            f.late.iter().take(4).map(|x| format!("{}@{} {} flips", x.0, x.1, x.2)).collect::<Vec<_>>().join(" "),
            n[0],
            &f.elsewhere[..f.elsewhere.len().min(4)],
            n[1],
            n[2],
            first(&f.unlike),
            n[3],
            first(&f.changed),
            n[4],
            &f.wild[..f.wild.len().min(4)],
            f.age,
            from.join(", ")
        );
        for (&(i, p, wrong), b) in f.wild.iter().zip(&shown) {
            crate::info!("bone watch: flip {flip}: instance {i} bone {p} {} after the jobs: {b:?}", if wrong { "wild already" } else { "right" });
        }
    }
}

/// The status line ("" when off).
pub fn line() -> String {
    if !on() {
        return String::new();
    }
    let v = |c: &[AtomicU64]| c.iter().map(|x| x.load(Ordering::Relaxed)).collect::<Vec<_>>();
    let (c, f, a) = (v(&COUNTS), v(&FOUND), v(&AGE));
    format!(
        "    bone watch: {} frames compared ({} not, for want of a copy; {} too late, their copies overwritten), {} copies ({} without a place, {} never ran), {} parts: places named by the jobs 0/1/2/3+ flips older: {:?}, {} named elsewhere by the draws, {} outside the window, {} unlike the jobs', {} changed while drawn, {} wild ({} already after the jobs); equal to the copy after jobs 0/1/2/3+ flips older: {:?}\n",
        c[0], c[5], c[6], c[1], c[2], c[3], c[4], v(&PLACE_AGE), f[0], f[1], f[2], f[3], f[4], f[5], a
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 3;

    /// Records with these places, and bones that each hold `mark` + their number.
    fn copy(places: [u32; N], mark: f32) -> (Vec<u32>, Vec<u32>) {
        let mut r = vec![0u32; N * RECORD as usize / 4];
        for (i, p) in places.iter().enumerate() {
            r[(i * RECORD as usize + PLACE_AT) / 4] = *p;
        }
        (r, (0..64 * 12).map(|i| (mark + (i / 12) as f32 / 64.0).to_bits()).collect())
    }

    fn view(c: &(Vec<u32>, Vec<u32>), flip: u64) -> View<'_> {
        View { flip, chunk: None, records: &c.0, first: 0, bones: &c.1 }
    }

    #[test]
    fn a_frame_drawn_from_the_last_jobs_bones_shows_nothing() {
        let (old, new) = (copy([0, 8, 24], 0.5), copy([0, 8, 24], 1.0));
        let f = compare(view(&new, 5), Some(view(&new, 5)), &[view(&new, 4), view(&old, 3)]);
        assert_eq!(f, Found { parts: 2, age: [0, 2, 0, 0], place_age: [0, 2, 0, 0], ..Default::default() });
    }

    #[test]
    fn each_way_bones_go_wrong_is_told_from_the_others() {
        let (old, new) = (copy([0, 8, 24], 0.5), copy([0, 8, 24], 1.0));
        // The draws find the frame before's: equal, but older.
        let f = compare(view(&old, 5), None, &[view(&new, 4), view(&old, 3)]);
        assert_eq!((f.age, f.unlike.len()), ([0, 0, 2, 0], 0));
        // One bone of the second part is neither.
        let mut torn = new.clone();
        torn.1[12 * 10] = 3f32.to_bits();
        let f = compare(view(&torn, 5), Some(view(&new, 5)), &[view(&new, 4)]);
        assert_eq!((f.unlike.as_slice(), f.changed.as_slice()), (&[(1, 8, 2)][..], &[(1, 8, 2)][..]));
        // The draws' record names another place than the jobs'.
        let moved = copy([0, 9, 24], 1.0);
        assert_eq!(compare(view(&moved, 5), None, &[view(&new, 4)]).elsewhere, [(1, 9)]);
        // A bone no body has: computed so, or only found so.
        let mut bad = new.clone();
        bad.1[12 * 24 + 3] = f32::NAN.to_bits();
        assert_eq!(compare(view(&bad, 5), None, &[view(&new, 4)]).wild, [(2, 24, false)]);
        assert_eq!(compare(view(&bad, 5), None, &[view(&bad, 4)]).wild, [(2, 24, true)]);
    }

    #[test]
    fn a_draws_record_a_frame_behind_shows_by_its_places_age() {
        // The jobs moved instance 1 from 8 to 10 last frame; its draw still looks at 8.
        let (old, new) = (copy([0, 8, 24], 1.0), copy([0, 10, 24], 1.0));
        let f = compare(view(&old, 5), None, &[view(&new, 4), view(&old, 3)]);
        assert_eq!((f.place_age, f.late.as_slice()), ([0, 1, 1, 0], &[(1, 8, 2)][..]));
        assert!(f.elsewhere.is_empty());
        // Drawn from where the last jobs put it: nothing is late.
        let f = compare(view(&new, 5), None, &[view(&new, 4), view(&old, 3)]);
        assert_eq!((f.place_age, f.late.len()), ([0, 2, 0, 0], 0));
    }

    #[test]
    fn a_copy_overwritten_while_it_was_read_is_told() {
        let mut stamps = [7u32, 8, 9];
        let used = [(0, 7), (2, 9)];
        assert!(intact(&used, |k| stamps[k]));
        // (One not looked at may change.)
        stamps[1] = 0;
        assert!(intact(&used, |k| stamps[k]));
        // On time a frame's copies are all there; a frame later the oldest may be gone.
        assert!(!too_late(20, 20 + DUE) && too_late(20, 21 + DUE));
        // Cleared as its place is taken again, then stamped anew.
        for s in [0, 10] {
            stamps[2] = s;
            assert!(!intact(&used, |k| stamps[k]));
        }
    }

    #[test]
    fn many_copies_after_jobs_leave_the_others_their_places() {
        let mut slots: Vec<Option<Taken>> = vec![None; SLOTS];
        let mut take = |point, flip, chunk| {
            let k = place(&slots, point, flip, chunk)?;
            slots[k] = Some(Taken { point, flip, stamp: 1, first: 0, chunk });
            Some(k)
        };
        for i in 0..PLACES[0].len() {
            assert!(take(Point::After, 20, Some((1, i))).is_some());
        }
        assert_eq!(take(Point::After, 20, None), None);
        // A recorder's second copy of the frame goes where its first is.
        assert_eq!(take(Point::After, 20, Some((1, 3))), Some(3));
        assert!(take(Point::Before, 20, None).is_some() && take(Point::End, 20, None).is_some());
        // Not before the old ones are done with.
        assert_eq!(take(Point::After, 20 + FREE - 1, None), None);
        assert!(take(Point::After, 20 + FREE, None).is_some());
        assert_eq!([missed(&[20], 19), missed(&[20], 20), missed(&[20], 20 + BACK), missed(&[20], 21 + BACK)], [None, Some(20), Some(20), None]);
    }

    #[test]
    fn the_watch_names_three_addresses() {
        assert_eq!(parse("0x2213000000,2237400000, 0x2237000000"), Some([0x22_1300_0000, 0x22_3740_0000, 0x22_3700_0000]));
        assert_eq!(parse("2213000000"), None);
    }
}
