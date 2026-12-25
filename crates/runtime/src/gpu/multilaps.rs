//! `DS_STEP_LAPS=1`: what the draws of a multi-draw packet cost, its first against the ones after
//! it. Every eighth packet is not timed: its draws are compared with the one before instead (the
//! hashes would be in the times).

use super::exec::{draw::draw_sig, DRAW_STEP_NAMES};
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const STEPS: usize = DRAW_STEP_NAMES.len();

/// Draws of one place in their packets: how many, their time (ns), those that opened a batch, those
/// that took the draw before's state (buffer-delta), and their steps.
#[derive(Clone, Copy, Default)]
struct Place {
    draws: u64,
    wall: u64,
    opened: u64,
    delta: u64,
    steps: [u64; STEPS],
}

/// The packets of a pair of programs: timed ones, then what the others' following draws differ in
/// from the draw before: [nothing, user data only, buffers, images].
#[derive(Clone, Copy, Default)]
struct Pair {
    packets: u64,
    /// The packets' own time (ns): count, arguments, the waits for their writers.
    own: u64,
    /// The first draw, the following ones.
    places: [Place; 2],
    compared: u64,
    differ: [u64; 4],
    /// The compared packets' following draws, per stage (vertex, pixel): [draws, those whose every
    /// read an earlier draw of the packet made, those with an earlier one's descriptors and
    /// images, ranges read, of them read before in the packet, words read, of them read before].
    again: [[u64; 7]; 2],
}

struct Now {
    begun: Instant,
    compare: bool,
    sig: Option<[u64; 5]>,
    progs: (u64, u64),
    draws: u64,
    got: Pair,
    /// Ranges read and resources met in this packet (compared packets), per stage.
    seen: [(HashSet<(u64, u64)>, HashSet<u64>); 2],
}

thread_local! {
    static NOW: RefCell<Option<Now>> = const { RefCell::new(None) };
}

static PACKETS: AtomicU64 = AtomicU64::new(0);
static FROM: AtomicU64 = AtomicU64::new(0);
static PAIRS: Mutex<Option<HashMap<(u64, u64), Pair>>> = Mutex::new(None);

/// What the pixel preparation's reads of a following draw are for, by pixel program: draws looked
/// at, then per kind (ranges, words). The kinds as `shaders::read_origins` names them, the loads
/// split by whether the program only calculates with them, what nothing names by its length.
type Kinds = std::collections::BTreeMap<&'static str, (u64, u64)>;
static KINDS: Mutex<Option<HashMap<u64, (u64, Kinds)>>> = Mutex::new(None);

fn note_kinds(p: &super::shaders::Prepared) {
    let plan = &p.tr.plan;
    let mut got = Kinds::new();
    for (what, a, n) in super::shaders::read_origins(p) {
        let _ = a;
        let index = what.split(' ').nth(1).and_then(|k| k.parse::<usize>().ok());
        let kind = match what.split(' ').next() {
            Some("load") if what.contains(" pointer ") => "a load's pointer",
            Some("load") if index.is_some_and(|k| plan.load_data.get(k) == Some(&true)) => "constants only calculated with",
            Some("load") => "loads a descriptor or pointer needs",
            Some("resource") if what.contains(" words") => "a descriptor's words and pointers",
            Some("resource") => "a descriptor in one piece",
            _ if n == 32 => "unnamed, 8 words (an image of a table)",
            _ if n == 16 => "unnamed, 4 words",
            _ if n <= 8 => "unnamed, 1 or 2 words",
            _ if n % 32 == 0 => "unnamed, images of a table in a row",
            _ => "unnamed, other lengths",
        };
        let e = got.entry(kind).or_default();
        e.0 += 1;
        e.1 += n / 4;
    }
    let mut g = KINDS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(p.addr & 0xFFFF_FFFF_FFFF).or_default();
    e.0 += 1;
    for (k, v) in got {
        let x = e.1.entry(k).or_default();
        x.0 += v.0;
        x.1 += v.1;
    }
}

fn kinds(ps: u64) -> String {
    let g = KINDS.lock();
    let Some((draws, k)) = g.as_ref().and_then(|m| m.get(&(ps & 0xFFFF_FFFF_FFFF))) else { return String::new() };
    let each = |v: u64| v as f64 / (*draws).max(1) as f64;
    let mut v: Vec<_> = k.iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    format!("; what a following draw reads for its pixel program ({draws} draws looked at): {}", v.iter().map(|(k, x)| format!("{k} {:.1} ranges of {:.0} words", each(x.0), each(x.1))).collect::<Vec<_>>().join(", "))
}

/// A packet begins (graphics; `progs`: its vertex and pixel programs).
pub(super) fn begin(progs: (u64, u64)) {
    if super::exec::laps() {
        let compare = PACKETS.fetch_add(1, Relaxed) % 8 == 7;
        NOW.with(|n| *n.borrow_mut() = Some(Now { begun: Instant::now(), compare, sig: None, progs, draws: 0, got: Pair::default(), seen: Default::default() }));
    }
}

/// When a draw of the packet begins (None: no packet, or one not timed).
pub(super) fn draw_begins() -> Option<Instant> {
    NOW.with(|n| n.borrow().as_ref().is_some_and(|n| !n.compare)).then(Instant::now)
}

/// The draw begun at `t` is recorded.
pub(super) fn draw_ends(t: Option<Instant>) {
    NOW.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            let p = &mut n.got.places[(n.draws > 0) as usize];
            p.draws += 1;
            p.wall += t.map_or(0, |t| t.elapsed().as_nanos() as u64);
            n.draws += 1;
        }
    });
}

/// Its steps (`exec::Laps`), whether it opened its batch and whether it was a buffer-delta draw.
pub(super) fn steps(local: &[u64], opened: bool, delta: bool) {
    NOW.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            let p = &mut n.got.places[(n.draws > 0) as usize];
            p.opened += opened as u64;
            p.delta += delta as u64;
            for (a, b) in p.steps.iter_mut().zip(local) {
                *a += b;
            }
        }
    });
}

/// Its prepared stages, compared with the draw before's where the packet is one of those.
pub(super) fn prepared(vs: &super::shaders::Prepared, ps: Option<&super::shaders::Prepared>) {
    NOW.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut().filter(|n| n.compare) {
            let sig = draw_sig(vs, ps);
            if let Some(last) = n.sig.replace(sig) {
                let k = if sig[3] != last[3] { 3 } else if sig[2] != last[2] { 2 } else { (sig[4] != last[4]) as usize };
                n.got.differ[k] += 1;
            }
            for (k, p) in [Some(vs), ps].into_iter().enumerate() {
                let Some(p) = p else { continue };
                let (ranges, sets) = &mut n.seen[k];
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for r in p.found.resources.iter() {
                    match r {
                        super::shaders::Resolved::Buffer(v) => v.hash(&mut h),
                        super::shaders::Resolved::Global(a, n) => (a, n).hash(&mut h),
                        super::shaders::Resolved::Image(t) => t.hash(&mut h),
                        super::shaders::Resolved::ImageTable(e) => e.hash(&mut h),
                        super::shaders::Resolved::Sampler(s) => s.hash(&mut h),
                    }
                }
                let met = !sets.insert(h.finish());
                let (mut old, mut words, mut old_words) = (0, 0, 0);
                for &(a, b) in p.found.reads.iter() {
                    words += b / 4;
                    if ranges.contains(&(a, b)) {
                        old += 1;
                        old_words += b / 4;
                    }
                }
                ranges.extend(p.found.reads.iter().copied());
                if k == 1 && n.draws % 16 == 5 {
                    note_kinds(p);
                }
                if n.draws > 0 {
                    let all = p.found.reads.len() as u64;
                    for (a, b) in n.got.again[k].iter_mut().zip([1, (old == all) as u64, met as u64, all, old, words, old_words]) {
                        *a += b;
                    }
                }
            }
        }
    });
}

/// The packet is done.
pub(super) fn end() {
    let Some(n) = NOW.with(|n| n.borrow_mut().take()) else { return };
    let mut g = PAIRS.lock();
    let p = g.get_or_insert_with(HashMap::new).entry(n.progs).or_default();
    if n.compare {
        p.compared += 1;
        for (a, b) in p.differ.iter_mut().zip(n.got.differ) {
            *a += b;
        }
        for (a, b) in p.again.iter_mut().flatten().zip(n.got.again.iter().flatten()) {
            *a += b;
        }
        return;
    }
    p.packets += 1;
    p.own += (n.begun.elapsed().as_nanos() as u64).saturating_sub(n.got.places.iter().map(|x| x.wall).sum());
    for (a, b) in p.places.iter_mut().zip(n.got.places) {
        a.draws += b.draws;
        a.wall += b.wall;
        a.opened += b.opened;
        a.delta += b.delta;
        for (a, b) in a.steps.iter_mut().zip(b.steps) {
            *a += b;
        }
    }
}

pub(super) fn reset() {
    FROM.store(super::FRAMES.load(Relaxed), Relaxed);
    *PAIRS.lock() = None;
    *KINDS.lock() = None;
}

/// Flips since the last `reset`.
pub(super) fn flips() -> u64 {
    super::FRAMES.load(Relaxed).saturating_sub(FROM.load(Relaxed)).max(1)
}

fn place(p: &Place) -> String {
    let n = p.draws.max(1) as f64 * 1e3;
    let mut s: Vec<(&str, f64)> = DRAW_STEP_NAMES.iter().zip(p.steps).map(|(name, v)| (*name, v as f64 / n)).collect();
    s.push(("outside the steps", p.wall.saturating_sub(p.steps.iter().sum()) as f64 / n));
    s.sort_by(|a, b| b.1.total_cmp(&a.1));
    let list: Vec<String> = s.iter().filter(|x| x.1 >= 0.05).map(|(name, v)| format!("{name} {v:.2}")).collect();
    format!("{:.1} us ({} draws, {} opened a batch, {} buffer-delta): {}", p.wall as f64 / n, p.draws, p.opened, p.delta, list.join(", "))
}

fn again(a: &[[u64; 7]; 2]) -> String {
    let part = |name: &str, v: &[u64; 7]| {
        let pc = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        format!(
            "; {name}: every read made before in the packet {:.0} %, resources met before in it {:.0} %, ranges read before {:.0} % of {:.1} a draw, words {:.0} % of {:.0}",
            pc(v[1], v[0]), pc(v[2], v[0]), pc(v[4], v[3]), v[3] as f64 / v[0].max(1) as f64, pc(v[6], v[5]), v[5] as f64 / v[0].max(1) as f64
        )
    };
    part("vertex", &a[0]) + &part("pixel", &a[1])
}

/// Status part.
pub(super) fn line() -> String {
    let g = PAIRS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let flips = flips() as f64;
    let wall = |p: &Pair| p.own + p.places[0].wall + p.places[1].wall;
    let mut all = Pair::default();
    for p in m.values() {
        all.packets += p.packets;
        all.own += p.own;
        all.compared += p.compared;
        for (a, b) in all.differ.iter_mut().zip(p.differ) {
            *a += b;
        }
        for (a, b) in all.again.iter_mut().flatten().zip(p.again.iter().flatten()) {
            *a += b;
        }
        for (a, b) in all.places.iter_mut().zip(p.places) {
            (a.draws, a.wall, a.opened, a.delta) = (a.draws + b.draws, a.wall + b.wall, a.opened + b.opened, a.delta + b.delta);
            for (a, b) in a.steps.iter_mut().zip(b.steps) {
                *a += b;
            }
        }
    }
    let show = |p: &Pair, ps: u64| {
        format!(
            "{:.1} packets/flip of {:.1} draws, {:.2} ms/flip, a packet's own part {:.1} us; first draw {}; following draws {}; following draws against the one before ({} packets compared): the same {}, user data only {}, buffers {}, images {}{}",
            p.packets as f64 / flips, (p.places[0].draws + p.places[1].draws) as f64 / p.packets.max(1) as f64, wall(p) as f64 / flips / 1e6, p.own as f64 / p.packets.max(1) as f64 / 1e3,
            place(&p.places[0]), place(&p.places[1]), p.compared, p.differ[0], p.differ[1], p.differ[2], p.differ[3], again(&p.again) + &kinds(ps)
        )
    };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|(_, p)| std::cmp::Reverse(wall(p)));
    let mut s = format!("    multi-draw packets by step (`DS_STEP_LAPS`, all recorders, seven of eight timed, {flips} flips): {}\n", show(&all, 0));
    for ((vs, ps), p) in v.iter().take(10) {
        s += &format!("      multi-draw vs {vs:#x} ps {ps:#x}: {}\n", show(p, *ps));
    }
    s
}
