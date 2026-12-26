//! The jump catcher by its output (`tune hash_draws` 3, with `DS_REPLAY_HASH=1` and a frame
//! replay): names the draw that puts a giant piece into the picture by what it draws, not by
//! what it reads.
//!
//! Before and after each draw (outside the render pass, between barriers) the queue's own command
//! buffer copies a 32 x 18 grid of single texels of every target the draw is bound to (its colour
//! attachments and its depth), at the centres of the shown picture's signature blocks
//! (`videoout::shown_picture`) mapped into the pass's render area, into the executor's host
//! staging buffer (`Exec::replay_points`). Read after the iteration's quiesce.
//!
//! Two uses:
//! - Ranking (once, the second iteration with points): the replayed frame already shows giant
//!   pieces, so each draw is ranked by the points it changed on a target and, on 32-bit integer
//!   targets (visibility ids), by how many of them took one same value (one id over many points:
//!   one huge triangle). The first ranks' index, vertex bindings and user words are written out
//!   from guest memory at once (`replay-rank.txt`, `rank-<n>-*.bin`).
//! - A jump: good iterations set each draw's points per target; a point that differs between
//!   good iterations is masked for that draw (noise per point). At a counted jump only the points
//!   under the picture's changed blocks are compared, in recording order: the first copy that
//!   differs while the copy before it on the same target did not names the step: a draw (its
//!   after-copy differs, its before-copy not) or work between two draws (its before-copy
//!   differs). Written to `replay-points.txt` with the values and the draw's inputs.
//!
//! Diagnosis only: nothing is copied without `DS_REPLAY_HASH=1` and `tune hash_draws` 3.

use super::hal;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// The point grid: the picture signature's blocks.
pub const GW: u32 = 32;
pub const GH: u32 = 18;
pub const POINTS: usize = (GW * GH) as usize;
/// A block changed by more than this (of 255) counts (the replay's jump rule).
pub const CHANGED_LUMA: u8 = 24;

/// Points on: the replay's iteration is hashed with `tune hash_draws` 3 or more.
pub fn on() -> bool {
    super::replay_hash::draws() >= 3
}

/// Staging bytes per executor: `DS_REPLAY_POINTS_MIB` (default 64).
fn staging_bytes() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("DS_REPLAY_POINTS_MIB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&v| v > 0).unwrap_or(64) << 20)
}

/// A draw named across iterations: queue, programs and its place among the draws of that program
/// pair in the iteration (plain indices shift between iterations).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct DrawId {
    pub queue: String,
    pub vs: u64,
    pub ps: u64,
    pub code: u64,
    pub nth: u32,
}

/// What a draw was, for the reports: arguments, the vertex program's user words, the vertex
/// bindings it reads (resource, guest base, bytes).
#[derive(Clone, Debug, Default)]
pub struct DrawFacts {
    pub count: u32,
    pub instances: u32,
    pub index: Option<(u64, u32)>,
    pub user: Vec<u32>,
    pub ranges: Vec<(u32, u64, u64)>,
    /// The arguments' guest address when the GPU takes them (an indirect draw: `count` and
    /// `instances` are then only the most it may draw).
    pub indirect: Option<u64>,
}

impl DrawFacts {
    /// Triangles drawn (a list's; at least 1); None for an indirect draw (its count unknown here).
    pub fn triangles(&self) -> Option<u64> {
        self.indirect.is_none().then(|| (self.count as u64 / 3).max(1) * self.instances.max(1) as u64)
    }
}

/// One target's points copied before or after a draw: where in the staging buffer, and what.
#[derive(Clone)]
pub struct Shot {
    pub id: DrawId,
    /// The draw's order in its queue in this iteration.
    pub order: u32,
    pub after: bool,
    /// Colour attachment 0..7, 8: depth.
    pub slot: u8,
    pub base: u64,
    pub format: hal::Format,
    pub bpp: u32,
    pub area: (u32, u32),
    pub at: u64,
    pub facts: Arc<DrawFacts>,
}

/// A shot read back: one value per point (texels wider than 8 bytes folded).
#[derive(Clone)]
struct Taken {
    shot: Shot,
    vals: Vec<u64>,
}

struct Staging {
    buffer: hal::Buffer,
    ptr: *mut u8,
    used: u64,
    pending: Vec<Shot>,
}
// The pointer is used by its executor and, after the queues are idle, the replay thread.
unsafe impl Send for Staging {}

static STAGINGS: Mutex<BTreeMap<String, Staging>> = Mutex::new(BTreeMap::new());
/// Per iteration: draws per (queue, vs, ps, code) and per queue.
static NTH: Mutex<BTreeMap<(String, u64, u64, u64), u32>> = Mutex::new(BTreeMap::new());
static ORDER: Mutex<BTreeMap<String, u32>> = Mutex::new(BTreeMap::new());
/// This iteration's shots, read back.
static ITER: Mutex<Vec<Taken>> = Mutex::new(Vec::new());
/// The good value of each (draw, after, slot) and its noise mask.
struct Good {
    vals: Vec<u64>,
    noisy: Vec<bool>,
}
static GOOD: Mutex<BTreeMap<(DrawId, bool, u8), Good>> = Mutex::new(BTreeMap::new());
static GOOD_ITS: AtomicU32 = AtomicU32::new(0);
static ITERS_WITH_POINTS: AtomicU32 = AtomicU32::new(0);
static RANKED: AtomicU32 = AtomicU32::new(0);
static CAUGHT: AtomicU32 = AtomicU32::new(0);
static LEFT_OUT: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

/// A target left out (counted by why: no room, compressed, other mip level).
pub fn left_out(why: &'static str) {
    *LEFT_OUT.lock().entry(why).or_insert(0) += 1;
}

/// A new iteration: draw counters from 0, last iteration's shots dropped.
pub fn begin_iteration() {
    NTH.lock().clear();
    ORDER.lock().clear();
    ITER.lock().clear();
}

/// The next draw of `queue`: its name across iterations and its order in the queue.
pub fn begin_draw(queue: &str, vs: u64, ps: u64, code: u64) -> (DrawId, u32) {
    let nth = {
        let mut g = NTH.lock();
        let c = g.entry((queue.to_string(), vs, ps, code)).or_insert(0);
        *c += 1;
        *c - 1
    };
    let order = {
        let mut g = ORDER.lock();
        let c = g.entry(queue.to_string()).or_insert(0);
        *c += 1;
        *c - 1
    };
    (DrawId { queue: queue.to_string(), vs, ps, code, nth }, order)
}

/// The grid's texel coordinates in a render area of `area` on an image of `size` (clamped).
pub fn point_xy(area: (u32, u32), size: (u32, u32), p: usize) -> (u32, u32) {
    let (bx, by) = ((p as u32) % GW, (p as u32) / GW);
    let x = ((2 * bx + 1) as u64 * area.0 as u64 / (2 * GW) as u64) as u32;
    let y = ((2 * by + 1) as u64 * area.1 as u64 / (2 * GH) as u64) as u32;
    (x.min(size.0.saturating_sub(1)), y.min(size.1.saturating_sub(1)))
}

/// The copy regions of the grid: one texel each, `bpp` bytes apart from `at`.
pub fn regions(area: (u32, u32), size: (u32, u32), aspect: hal::Aspects, bpp: u32, at: u64) -> Vec<hal::BufferImageCopy> {
    (0..POINTS)
        .map(|p| {
            let (x, y) = point_xy(area, size, p);
            hal::BufferImageCopy::default()
                .buffer_offset(at + p as u64 * bpp as u64)
                .image_subresource(hal::ImageLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_offset(hal::Offset3D { x: x as i32, y: y as i32, z: 0 })
                .image_extent(hal::Extent3D { width: 1, height: 1, depth: 1 })
        })
        .collect()
}

/// Room for one target's points in executor `name`'s staging buffer: (buffer, offset).
pub fn reserve(name: &str, bpp: u32) -> Result<Option<(hal::Buffer, u64)>, String> {
    let mut g = STAGINGS.lock();
    if !g.contains_key(name) {
        let (buffer, _mem, ptr) = hal::host_buffer(staging_bytes(), hal::BufUsage::TRANSFER_DST)?;
        g.insert(name.to_string(), Staging { buffer, ptr, used: 0, pending: Vec::new() });
    }
    let s = g.get_mut(name).unwrap();
    let at = s.used.next_multiple_of(16);
    let len = POINTS as u64 * bpp as u64;
    if at + len > staging_bytes() {
        left_out("staging full");
        return Ok(None);
    }
    s.used = at + len;
    Ok(Some((s.buffer, at)))
}

pub fn note(name: &str, s: Shot) {
    if let Some(st) = STAGINGS.lock().get_mut(name) {
        st.pending.push(s);
    }
}

/// One point's value from `bpp` bytes (wider texels folded by FNV-1a).
pub fn value(b: &[u8]) -> u64 {
    if b.len() <= 8 {
        let mut w = [0u8; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    } else {
        b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
    }
}

/// After the iteration's quiesce: reads every executor's shots.
pub fn end_iteration() {
    let mut out = Vec::new();
    for s in STAGINGS.lock().values_mut() {
        s.used = 0;
        for shot in std::mem::take(&mut s.pending) {
            let n = POINTS * shot.bpp as usize;
            let b = unsafe { std::slice::from_raw_parts(s.ptr.add(shot.at as usize), n) };
            let vals = b.chunks(shot.bpp as usize).map(value).collect();
            out.push(Taken { shot, vals });
        }
    }
    out.sort_by(|a, b| (&a.shot.id.queue, a.shot.order, a.shot.after, a.shot.slot).cmp(&(&b.shot.id.queue, b.shot.order, b.shot.after, b.shot.slot)));
    *ITER.lock() = out;
}

/// The signature blocks that changed by more than `CHANGED_LUMA`.
pub fn changed_blocks(sig: &[u8], last: &[u8]) -> Vec<usize> {
    sig.iter().zip(last).enumerate().filter(|(_, (a, b))| a.abs_diff(**b) > CHANGED_LUMA).map(|(i, _)| i).collect()
}

/// One draw's change on one target: points changed from its before- to its after-copy, and the
/// most frequent new value among them (with its count).
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub changed: usize,
    pub same: usize,
    pub value: u64,
}

pub fn change(before: &[u64], after: &[u64]) -> Change {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    let mut changed = 0;
    for (b, a) in before.iter().zip(after) {
        if a != b {
            changed += 1;
            *counts.entry(*a).or_insert(0) += 1;
        }
    }
    let (value, same) = counts.into_iter().max_by_key(|&(v, n)| (n, std::cmp::Reverse(v))).unwrap_or((0, 0));
    Change { changed, same, value }
}

/// Settles a good iteration: the first sets each value, a later different point is noise.
fn settle(good: &mut BTreeMap<(DrawId, bool, u8), Good>, shots: &[Taken]) {
    for t in shots {
        let k = (t.shot.id.clone(), t.shot.after, t.shot.slot);
        match good.get_mut(&k) {
            None => {
                good.insert(k, Good { vals: t.vals.clone(), noisy: vec![false; t.vals.len()] });
            }
            Some(g) => {
                for (p, v) in t.vals.iter().enumerate() {
                    if g.vals.get(p) != Some(v) {
                        if let Some(n) = g.noisy.get_mut(p) {
                            *n = true;
                        }
                    }
                }
            }
        }
    }
}

/// The step that first differs under `blocks`: (index into `shots`, differing points). A copy
/// differs when an unmasked point under the blocks is not its good value; it is the step when the
/// copy before it on the same target (queue and image) did not differ. Copies without a good value
/// are passed over.
fn first_step(good: &BTreeMap<(DrawId, bool, u8), Good>, shots: &[Taken], blocks: &[usize]) -> Option<(usize, Vec<usize>)> {
    let mut prev_differed: BTreeMap<(&str, u64, u8), bool> = BTreeMap::new();
    for (i, t) in shots.iter().enumerate() {
        let Some(g) = good.get(&(t.shot.id.clone(), t.shot.after, t.shot.slot)) else { continue };
        let diff: Vec<usize> = blocks.iter().copied().filter(|&p| !g.noisy.get(p).copied().unwrap_or(true) && t.vals.get(p) != g.vals.get(p)).collect();
        let target = (t.shot.id.queue.as_str(), t.shot.base, t.shot.slot.min(8));
        let before = prev_differed.insert(target, !diff.is_empty()).unwrap_or(false);
        if !diff.is_empty() && !before {
            return Some((i, diff));
        }
    }
    None
}

fn slot_text(s: u8) -> String {
    if s == 8 { "depth".to_string() } else { format!("colour {s}") }
}

fn draw_text(t: &Shot) -> String {
    let f = &t.facts;
    format!(
        "{} draw {} (vs {:#x} ps {:#x} code {:016x} n {}): {}{} {} x {} instances{}",
        t.id.queue,
        t.order,
        t.id.vs,
        t.id.ps,
        t.id.code,
        t.id.nth,
        f.indirect.map(|a| format!("INDIRECT (arguments {a:#x}; counts are the most) ")).unwrap_or_default(),
        if f.index.is_some() { "indices" } else { "vertices" },
        f.count,
        f.instances,
        f.index.map(|(a, s)| format!(", index buffer {a:#x} ({s}-byte)")).unwrap_or_default()
    )
}

/// The draw's inputs from guest memory into `<prefix>-*.bin`; lines saying what was written.
fn dump_inputs(prefix: &str, f: &DrawFacts) -> Vec<String> {
    let mut out = vec![format!("  user words: {:08x?}", f.user)];
    let Some(dir) = crate::run_dir() else { return out };
    let mut put = |name: String, base: u64, len: u64| {
        if len == 0 {
            return;
        }
        if super::exec::guest_mapped(base, len) {
            let b = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(base) as *const u8, len as usize) }.to_vec();
            let _ = std::fs::write(dir.join(&name), b);
            out.push(format!("  {name}: guest {base:#x}+{len:#x}"));
        } else {
            out.push(format!("  {name}: guest {base:#x}+{len:#x} not readable"));
        }
    };
    if let Some((a, s)) = f.index {
        put(format!("{prefix}-index.bin"), a, f.count as u64 * s as u64);
    }
    for &(r, base, len) in &f.ranges {
        put(format!("{prefix}-res{r}.bin"), base, len.min(16 << 20));
    }
    out
}

/// The ranking's order: one value over many points on 32-bit integer targets first, then points
/// per triangle (indirect draws, whose count is unknown here, after all direct ones).
fn rank_order(ta: &Shot, ca: &Change, tb: &Shot, cb: &Change) -> std::cmp::Ordering {
    let ids = |f: hal::Format| matches!(f, hal::Format::R32_UINT);
    let sa = if ids(ta.format) { ca.same } else { 0 };
    let sb = if ids(tb.format) { cb.same } else { 0 };
    let per = |t: &Shot, c: &Change| t.facts.triangles().map(|tr| c.changed as f64 / tr as f64).unwrap_or(-1.0);
    sb.cmp(&sa).then(per(tb, cb).partial_cmp(&per(ta, ca)).unwrap_or(std::cmp::Ordering::Equal))
}

/// A draw's change as 18 rows of 32: '#' a point now `value`, '+' changed otherwise, '.' not.
pub fn mask(before: &[u64], after: &[u64], value: u64) -> Vec<String> {
    (0..GH as usize)
        .map(|y| {
            (0..GW as usize)
                .map(|x| {
                    let p = y * GW as usize + x;
                    match (before.get(p), after.get(p)) {
                        (Some(b), Some(a)) if a != b && *a == value => '#',
                        (Some(b), Some(a)) if a != b => '+',
                        _ => '.',
                    }
                })
                .collect()
        })
        .collect()
}

/// Ranks one iteration's draws by their change on each target (see the module).
fn rank(shots: &[Taken], i: u32) {
    let mut rows: Vec<(usize, Change, usize)> = Vec::new();
    for (k, t) in shots.iter().enumerate().filter(|(_, t)| t.shot.after) {
        let Some(b) = shots[..k].iter().rev().find(|u| !u.shot.after && u.shot.id == t.shot.id && u.shot.slot == t.shot.slot) else { continue };
        let c = change(&b.vals, &t.vals);
        if c.changed > 0 {
            rows.push((k, c, b.vals.len()));
        }
    }
    rows.sort_by(|a, b| rank_order(&shots[a.0].shot, &a.1, &shots[b.0].shot, &b.1));
    // (The picture of this iteration beside the masks.)
    let pic = format!("rank-{i}");
    let _ = crate::hle::libs::videoout::shown_picture(Some(&pic));
    let mut text = vec![format!(
        "replay rank: iteration {i} (picture {pic}): {} draw changes on {} copies; by one value over many points (32-bit integer targets), then points per triangle (indirect draws left out of that: their count is unknown here); mask: '#' the one value, '+' changed otherwise, '.' unchanged",
        rows.len(),
        shots.len()
    )];
    for (n, (k, c, _)) in rows.iter().take(40).enumerate() {
        let t = &shots[*k].shot;
        let per = t.facts.triangles().map(|tr| format!("{tr} triangles ({:.2} points per triangle)", c.changed as f64 / tr as f64)).unwrap_or_else(|| "triangles unknown (indirect)".to_string());
        text.push(format!(
            "{n}: {}; {} {:#x} {:?} area {}x{}: {} points changed, {per}, {} of them one value {:#x}",
            draw_text(t),
            slot_text(t.slot),
            t.base,
            t.format,
            t.area.0,
            t.area.1,
            c.changed,
            c.same,
            c.value
        ));
        let before = shots[..*k].iter().rev().find(|u| !u.shot.after && u.shot.id == t.id && u.shot.slot == t.slot).map(|u| u.vals.as_slice()).unwrap_or(&[]);
        text.extend(mask(before, &shots[*k].vals, c.value).into_iter().map(|r| format!("    {r}")));
        if n < 3 {
            text.extend(dump_inputs(&format!("rank-{n}"), &t.facts));
        }
    }
    for l in text.iter().filter(|l| !l.starts_with(' ')).take(8) {
        crate::info!("{l}");
    }
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join("replay-rank.txt"), text.join("\n") + "\n");
    }
}

/// After each iteration's picture: ranking once, good values, and at the first counted jump the
/// step (see the module). `sig`/`last`: this and the previous picture's signature.
pub fn picture(i: u32, jump: bool, sig: &[u8], last: Option<&[u8]>) {
    if super::tune::hash_draws() < 3 || !super::replay_hash::enabled() {
        return;
    }
    let shots = std::mem::take(&mut *ITER.lock());
    if shots.is_empty() {
        return;
    }
    let n = ITERS_WITH_POINTS.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 50 == 1 {
        crate::info!("replay points: iteration {i}: {} target copies of {} draws", shots.len(), shots.iter().filter(|t| t.shot.after).map(|t| (&t.shot.id.queue, t.shot.order)).collect::<std::collections::BTreeSet<_>>().len());
    }
    if n == 2 && RANKED.fetch_add(1, Ordering::Relaxed) == 0 {
        rank(&shots, i);
    }
    let mut good = GOOD.lock();
    if !jump {
        if n >= 2 {
            settle(&mut good, &shots);
            GOOD_ITS.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    let Some(last) = last else { return };
    if GOOD_ITS.load(Ordering::Relaxed) < 3 || CAUGHT.load(Ordering::Relaxed) > 0 {
        return;
    }
    let blocks = changed_blocks(sig, last);
    let masked = good.values().map(|g| g.noisy.iter().filter(|&&x| x).count()).sum::<usize>();
    let all = good.values().map(|g| g.noisy.len()).sum::<usize>();
    let mut text = vec![format!(
        "replay points: jump at iteration {i}: {} blocks changed; {} good iterations, {masked} of {all} points masked as noise",
        blocks.len(),
        GOOD_ITS.load(Ordering::Relaxed)
    )];
    match first_step(&good, &shots, &blocks) {
        None => text.push("  no copy differs under the changed blocks: the step lies after the last draw (compute or later)".to_string()),
        Some((k, diff)) => {
            CAUGHT.fetch_add(1, Ordering::Relaxed);
            let t = &shots[k];
            let g = good.get(&(t.shot.id.clone(), t.shot.after, t.shot.slot)).unwrap();
            text.push(format!(
                "  {}: {}; {} {:#x} {:?} area {}x{}: {} of {} block points differ",
                if t.shot.after { "the draw" } else { "between the draws (before this one)" },
                draw_text(&t.shot),
                slot_text(t.shot.slot),
                t.shot.base,
                t.shot.format,
                t.shot.area.0,
                t.shot.area.1,
                diff.len(),
                blocks.len()
            ));
            for &p in diff.iter().take(16) {
                text.push(format!("    point {p} ({}, {}): {:#x}, good {:#x}", p as u32 % GW, p as u32 / GW, t.vals[p], g.vals[p]));
            }
            text.extend(dump_inputs("point", &t.shot.facts));
        }
    }
    for l in text.iter().take(6) {
        crate::info!("{l}");
    }
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join("replay-points.txt"), text.join("\n") + "\n");
    }
}

/// The end of the replay: counts.
pub fn report() {
    if super::tune::hash_draws() < 3 || !super::replay_hash::enabled() {
        return;
    }
    crate::info!(
        "replay points: {} iterations with points, {} good; caught {}; targets left out {:?}",
        ITERS_WITH_POINTS.load(Ordering::Relaxed),
        GOOD_ITS.load(Ordering::Relaxed),
        CAUGHT.load(Ordering::Relaxed),
        *LEFT_OUT.lock()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(order: u32, after: bool, base: u64) -> Shot {
        Shot {
            id: DrawId { queue: "gfx".into(), vs: 1, ps: 2, code: 3, nth: order },
            order,
            after,
            slot: 0,
            base,
            format: hal::Format::R32_UINT,
            bpp: 4,
            area: (64, 36),
            at: 0,
            facts: Arc::new(DrawFacts { count: 3, instances: 1, ..Default::default() }),
        }
    }

    #[test]
    fn points_sit_at_block_centres_inside_the_area_and_image() {
        assert_eq!(point_xy((64, 36), (64, 36), 0), (1, 1));
        assert_eq!(point_xy((64, 36), (64, 36), POINTS - 1), (63, 35));
        // A render area smaller than the image: the points stay inside the area.
        assert_eq!(point_xy((32, 18), (64, 36), POINTS - 1), (31, 17));
        // An image smaller than the area: clamped.
        assert_eq!(point_xy((64, 36), (16, 9), POINTS - 1), (15, 8));
        let r = regions((64, 36), (64, 36), hal::Aspects::COLOR, 4, 256);
        assert_eq!(r.len(), POINTS);
        assert_eq!(r[1].buffer_offset, 260);
    }

    #[test]
    fn one_value_over_many_points_is_counted() {
        let before = vec![0u64; 8];
        let after = vec![7, 7, 7, 0, 5, 7, 0, 0];
        assert_eq!(change(&before, &after), Change { changed: 5, same: 4, value: 7 });
    }

    #[test]
    fn the_first_differing_step_is_named_and_noise_is_masked() {
        let mk = |s: Shot, v: &[u64]| {
            let mut vals = vec![0u64; POINTS];
            vals[..v.len()].copy_from_slice(v);
            Taken { shot: s, vals }
        };
        let good_it = |p1: u64| vec![mk(shot(0, false, 0x100), &[0, 0]), mk(shot(0, true, 0x100), &[1, p1]), mk(shot(1, false, 0x100), &[1, p1]), mk(shot(1, true, 0x100), &[2, 2])];
        let mut good = BTreeMap::new();
        settle(&mut good, &good_it(1));
        // Point 1 after draw 0 differs between good iterations: noise there.
        settle(&mut good, &good_it(9));
        // A jump: point 0 wrong from draw 1's after-copy on (and an echo in nothing later).
        let bad = vec![mk(shot(0, false, 0x100), &[0, 0]), mk(shot(0, true, 0x100), &[1, 5]), mk(shot(1, false, 0x100), &[1, 1]), mk(shot(1, true, 0x100), &[3, 2])];
        let (k, diff) = first_step(&good, &bad, &[0, 1]).unwrap();
        assert_eq!((bad[k].shot.order, bad[k].shot.after, diff), (1, true, vec![0]));
        // Point 1 of draw 0's after-copy (noise) alone names nothing.
        assert!(first_step(&good, &bad[..2], &[1]).is_none());
        // A later copy on the same target that still differs (the echo) is not named.
        let echo = vec![bad[0].clone(), bad[1].clone(), mk(shot(1, false, 0x100), &[9, 1]), mk(shot(1, true, 0x100), &[9, 2])];
        let (k, _) = first_step(&good, &echo, &[0]).unwrap();
        assert_eq!((echo[k].shot.order, echo[k].shot.after), (1, false));
    }

    #[test]
    fn indirect_draws_rank_after_direct_ones_and_masks_show_the_value() {
        let direct = shot(0, true, 0x100);
        let mut indirect = shot(1, true, 0x100);
        indirect.facts = Arc::new(DrawFacts { count: 3, instances: 1, indirect: Some(0x40), ..Default::default() });
        let c = Change { changed: 9, same: 0, value: 0 };
        assert_eq!(indirect.facts.triangles(), None);
        assert_eq!(rank_order(&direct, &c, &indirect, &c), std::cmp::Ordering::Less);
        // One value over many points goes first, indirect or not.
        let big = Change { changed: 9, same: 9, value: 5 };
        assert_eq!(rank_order(&indirect, &big, &direct, &c), std::cmp::Ordering::Less);
        let mut after = vec![0u64; POINTS];
        after[0] = 5;
        after[33] = 6;
        let m = mask(&vec![0u64; POINTS], &after, 5);
        assert_eq!((m.len(), &m[0][..2], &m[1][..2]), (18, "#.", ".+"));
    }

    #[test]
    fn changed_blocks_follow_the_jump_rule() {
        let a = vec![10u8, 50, 100];
        let b = vec![10u8, 80, 70];
        assert_eq!(changed_blocks(&a, &b), vec![1, 2]);
        assert_eq!(changed_blocks(&a, &a), Vec::<usize>::new());
    }
}
