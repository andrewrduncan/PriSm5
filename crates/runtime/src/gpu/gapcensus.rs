//! What ends each gap on the card (`tune gap_census`, default 0, live; no profiler needed).
//!
//! The card's side is `hitch`'s batch spans, which every run has (they make "GPU busy per
//! frame"): per finished frame, the holes in their union over all queues, and over the graphics
//! queues alone. A hole of `MIN_US` or more is named by the batch that ends it, through the
//! submission records `exec` keeps (`exec::gap_cause`, the same `gap_kind` / `gap_lead` /
//! `SUBMITTED_AT` its profile reads):
//! - inside one submission (between batches handed over together);
//! - handed over before the hole began, so on the card already: what it still waited for there
//!   (compute work, the copy queue, a batch's effects on the CPU, nothing named);
//! - handed over after the hole began, so late: what its command processor was doing when the
//!   hole began (`cp_wait` and `cp_record` keep each CP's last waits and recordings): a label
//!   (and which queue writes it), collecting parallel chunks, a batch slot, recording, or
//!   nothing, idle with no submission of the title queued. Then the title's submission that
//!   ended that idling is looked up (`title_submit`) with the last blocking wait of the thread
//!   that made it (`title_wait`): a display (flip or vblank) event, a GPU (end-of-pipe) event, a
//!   user event, a mutex, a condition variable, a semaphore or event flag, a sleep, or none
//!   (it was computing).
//!
//! Each `frametimes` report gets a clause per flip rate (`videoout::FLIP_RATE`: the title's own
//! 30 fps rhythm, rate 1, waits on purpose and is kept apart), and the frames over
//! `LONG_FRAME_US` listed one by one with their holes.

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};

/// Holes on the card counted one by one from this length, us.
pub const MIN_US: u64 = 1000;
/// Frames listed one by one from this length, us.
pub const LONG_FRAME_US: u64 = 60_000;

pub fn on() -> bool {
    super::tune::gap_census()
}

// ---- The title threads' blocking waits.

/// What a title thread waited for last before it handed a submission over (`title_wait`).
pub const TITLE_KINDS: [&str; 9] = ["no wait (computing)", "display event", "GPU event", "user event", "other event", "mutex", "condition variable", "semaphore or event flag", "sleep"];

#[derive(Clone, Copy, Default)]
struct TitleWait {
    kind: u8,
    obj: u64,
    end: u64,
    us: u32,
}

thread_local! {
    static LAST_WAIT: std::cell::Cell<TitleWait> = const { std::cell::Cell::new(TitleWait { kind: 0, obj: 0, end: 0, us: 0 }) };
}

/// A blocking wait of a title thread that began at `t0` ended now: kind (`TITLE_KINDS`) and
/// what it waited on (an event's filter and ident, a handle). Waits under 50 us are left out.
pub fn title_wait(kind: u8, obj: u64, t0: std::time::Instant) {
    if !on() {
        return;
    }
    let us = t0.elapsed().as_micros() as u64;
    if us < 50 {
        return;
    }
    let end = super::hitch::now_us();
    LAST_WAIT.with(|w| w.set(TitleWait { kind, obj, end, us: us.min(u32::MAX as u64) as u32 }));
}

/// An event queue wait's kind by the first event it returned (`TITLE_KINDS`).
pub fn event_kind(filter: i16) -> u8 {
    use crate::hle::kernel::equeue::{EVFILT_DISPLAY, EVFILT_GRAPHICS, EVFILT_USER};
    match filter {
        EVFILT_DISPLAY => 1,
        EVFILT_GRAPHICS => 2,
        EVFILT_USER => 3,
        _ => 4,
    }
}

struct TitleSub {
    queue: u32,
    at: u64,
    wait: TitleWait,
}

static TITLE_SUBS: Mutex<VecDeque<TitleSub>> = Mutex::new(VecDeque::new());

/// The calling title thread hands a submission to `queue` over now.
pub fn title_submit(queue: u32) {
    if !on() {
        return;
    }
    let wait = LAST_WAIT.with(|w| w.get());
    let mut g = TITLE_SUBS.lock();
    if g.len() >= 4096 {
        g.pop_front();
    }
    g.push_back(TitleSub { queue, at: super::hitch::now_us(), wait });
}

/// The guest queue id of a command processor's name (`gpu-gfx`, `gpu-acb0x20`; workers' names
/// `-parN` are their CP's).
fn queue_of(cp: &str) -> Option<u32> {
    let cp = cp.split("-par").next()?;
    if cp == "gpu-gfx" {
        Some(super::GFX)
    } else {
        u32::from_str_radix(cp.strip_prefix("gpu-acb0x")?, 16).ok()
    }
}

// ---- The command processors' waits and recordings.

/// What a command processor was doing (`cp_wait`, `cp_record`).
const CP_KINDS: [&str; 7] = ["label", "collecting chunks", "batch slot", "recording", "chunk turn", "other wait", "idle (no title submission queued)"];

struct CpSpan {
    cp: u8,
    kind: u8,
    /// The queue writing an awaited label (`CP_NAMES`; 255: none named).
    writer: u8,
    t0: u64,
    t1: u64,
}

struct Cps {
    names: Vec<String>,
    spans: VecDeque<CpSpan>,
}

static CPS: Mutex<Cps> = Mutex::new(Cps { names: Vec::new(), spans: VecDeque::new() });

fn cp_id(c: &mut Cps, name: &str) -> u8 {
    match c.names.iter().position(|n| n == name) {
        Some(i) => i as u8,
        None if c.names.len() < 250 => {
            c.names.push(name.to_string());
            (c.names.len() - 1) as u8
        }
        None => 250,
    }
}

fn push(c: &mut Cps, s: CpSpan) {
    if c.spans.len() >= 16384 {
        c.spans.pop_front();
    }
    c.spans.push_back(s);
}

/// A wait of command processor `cp` that took `d` ended now (`timeline::Wait::end`; `name` its
/// timeline span's).
pub fn cp_wait(cp: &str, d: std::time::Duration, name: &str) {
    let t1 = super::hitch::now_us();
    let t0 = t1.saturating_sub(d.as_micros() as u64);
    let (kind, writer) = wait_kind(name);
    let mut c = CPS.lock();
    let id = cp_id(&mut c, cp);
    let writer = writer.map_or(255, |w| cp_id(&mut c, w));
    push(&mut c, CpSpan { cp: id, kind, writer, t0, t1 });
}

/// Command processor `cp` recorded batch `seq` from `t0` (us, `hitch::now_us`) until now.
pub fn cp_record(cp: &str, t0: u64) {
    let t1 = super::hitch::now_us();
    let mut c = CPS.lock();
    let id = cp_id(&mut c, cp);
    push(&mut c, CpSpan { cp: id, kind: 3, writer: 255, t0, t1 });
}

/// A wait's kind (`CP_KINDS`) by its timeline name, and the queue a label's writer is.
fn wait_kind(name: &str) -> (u8, Option<&str>) {
    if let Some(i) = name.find("written by ") {
        let w = name[i + 11..].split(|c: char| c == ')' || c == ' ' || c == ',').next();
        return (0, w);
    }
    if name.contains("label") {
        (0, None)
    } else if name.contains("parallel chunk") {
        (1, None)
    } else if name.contains("batch slot") {
        (2, None)
    } else if name.contains("chunk turn") {
        (4, None)
    } else {
        (5, None)
    }
}

/// What command processor `cp` was doing at `t` (us): a kind of `CP_KINDS` and a label's
/// writer's name.
fn cp_at(c: &Cps, cp: &str, t: u64) -> (u8, Option<String>) {
    let Some(id) = c.names.iter().position(|n| n == cp) else { return (6, None) };
    for s in c.spans.iter().rev() {
        if s.t1 + 2_000_000 < t {
            break;
        }
        if s.cp as usize == id && s.t0 <= t && t < s.t1 {
            return (s.kind, c.names.get(s.writer as usize).cloned());
        }
    }
    (6, None)
}

// ---- Holes per frame.

/// The causes a hole is counted under, by name: a map kept small (a few dozen names).
#[derive(Default)]
struct Window {
    frames: u64,
    frame_us: u64,
    busy_us: u64,
    /// All holes, those of `MIN_US` or more (us, count), and the graphics queues' own holes.
    holes_us: u64,
    big: [u64; 2],
    gfx_us: u64,
    causes: Vec<(String, u64, u64)>,
}

impl Window {
    fn add(&mut self, cause: &str, us: u64) {
        match self.causes.iter_mut().find(|c| c.0 == cause) {
            Some(c) => {
                c.1 += us;
                c.2 += 1;
            }
            None => self.causes.push((cause.to_string(), us, 1)),
        }
    }
}

struct Census {
    /// By flip rate 0, 1, 2.
    w: [Window; 3],
    long: Vec<String>,
}

static CENSUS: Mutex<Census> = Mutex::new(Census { w: [const { Window { frames: 0, frame_us: 0, busy_us: 0, holes_us: 0, big: [0; 2], gfx_us: 0, causes: Vec::new() } }; 3], long: Vec::new() });

/// The title's flip rate now (`videoout`: 0 every vblank allowed, 1 every second, 2 every third).
pub static FLIP_RATE: AtomicU32 = AtomicU32::new(0);

/// A batch span for `frame` (`hitch`): start, end (us), queue name, sequence.
pub type Span<'a> = (u64, u64, &'a str, u64);

/// The holes in the union of `spans` (sorted by start) that reach into [a, b): for each, where it
/// really began (a hole may begin in the frame before), its part inside the frame, and the span
/// that ended last before it and the one that ends it (None: none in `spans` yet).
fn holes<'a>(spans: &[Span<'a>], a: u64, b: u64) -> Vec<(u64, u64, u64, Option<Span<'a>>, Option<Span<'a>>)> {
    type Hole<'b> = (u64, u64, u64, Option<Span<'b>>, Option<Span<'b>>);
    fn clip<'b>(out: &mut Vec<Hole<'b>>, a: u64, b: u64, from: u64, to: u64, prev: Option<Span<'b>>, next: Option<Span<'b>>) {
        let (x, y) = (from.max(a), to.min(b));
        if x < y {
            out.push((from, x, y, prev, next));
        }
    }
    let mut out: Vec<Hole<'a>> = Vec::new();
    let mut end: Option<u64> = None;
    let mut prev: Option<Span> = None;
    for s in spans {
        let e = end.unwrap_or(a.min(s.0));
        if s.0 > e {
            clip(&mut out, a, b, e, s.0, prev, Some(*s));
        }
        if end.is_none_or(|e| s.1 > e) {
            end = Some(s.1.max(e));
            prev = Some(*s);
        }
    }
    let e = end.unwrap_or(a);
    if e < b {
        clip(&mut out, a, b, e, b, prev, None);
    }
    out
}

/// A frame from `a` to `b` (us) finished with `busy` us on the card (`hitch::take_pending`);
/// `spans` all queues' batches around it, sorted by start.
pub fn frame(n: u64, a: u64, b: u64, busy: u64, spans: &[Span]) {
    let rate = (FLIP_RATE.load(Ordering::Relaxed) as usize).min(2);
    let all = holes(spans, a, b);
    let gfx: Vec<Span> = spans.iter().copied().filter(|s| s.2.starts_with("gpu-gfx")).collect();
    let gfx_us: u64 = holes(&gfx, a, b).iter().map(|h| h.2 - h.1).sum();
    let mut named = Vec::new();
    {
        let cps = CPS.lock();
        let subs = TITLE_SUBS.lock();
        for &(real, h0, h1, prev, next) in &all {
            // (Its whole length decides, its part in this frame is counted.)
            if next.map_or(b, |n| n.0) - real < MIN_US {
                continue;
            }
            named.push((h1 - h0, cause(real, prev, next, &cps, &subs)));
        }
    }
    let mut c = CENSUS.lock();
    let w = &mut c.w[rate];
    w.frames += 1;
    w.frame_us += b - a;
    w.busy_us += busy;
    w.holes_us += all.iter().map(|h| h.2 - h.1).sum::<u64>();
    w.gfx_us += gfx_us;
    for (us, why) in &named {
        w.big[0] += us;
        w.big[1] += 1;
        w.add(why, *us);
    }
    if b - a >= LONG_FRAME_US && c.long.len() < 64 {
        let list: Vec<String> = named.iter().map(|(us, why)| format!("{:.1} ms {why}", *us as f64 / 1e3)).collect();
        c.long.push(format!("flip {n} {:.0} ms (rate {rate}): busy {:.1} ms, holes {}", (b - a) as f64 / 1e3, busy as f64 / 1e3, if list.is_empty() { "none of 1 ms".to_string() } else { list.join(", ") }));
    }
}

/// The cause of a hole from `h0` ended by `next` (after `prev`).
fn cause(h0: u64, prev: Option<Span>, next: Option<Span>, cps: &Cps, subs: &VecDeque<TitleSub>) -> String {
    let Some(next) = next else { return "not ended yet".into() };
    if next.2 == "uploads" {
        return "ended by texture uploads".into();
    }
    match super::exec::gap_cause(prev.map_or(0, |p| p.3), next.3, h0) {
        (0, ..) => "inside one submission".into(),
        (1, lead, waits) => {
            let w = if waits & 1 != 0 {
                "compute work"
            } else if waits & 2 != 0 {
                "the copy queue"
            } else if waits & 4 != 0 {
                "a batch's CPU effects"
            } else {
                "nothing named"
            };
            format!("on the card already, waiting for {w} (handed over {lead})")
        }
        (2, ..) => {
            let main = next.2.split("-par").next().unwrap_or(next.2);
            let (k, writer) = cp_at(cps, main, h0);
            match k {
                0 => format!("late: {main} waited for a label{}", writer.map_or(String::new(), |w| format!(" from {w}"))),
                6 => {
                    // The title's submission to that queue that came after the hole began.
                    let q = queue_of(main);
                    match subs.iter().find(|s| Some(s.queue) == q && s.at >= h0) {
                        Some(s) if s.wait.end != 0 && s.wait.end <= s.at => format!(
                            "late: title, last waited for {} ({:.1} ms, ended {:.1} ms before the submission)",
                            TITLE_KINDS[s.wait.kind as usize % TITLE_KINDS.len()],
                            s.wait.us as f64 / 1e3,
                            (s.at - s.wait.end) as f64 / 1e3
                        ),
                        Some(_) => "late: title, no wait of its own".into(),
                        None => "late: title, its submission not seen".into(),
                    }
                }
                _ => format!("late: {main} {}", CP_KINDS[k as usize]),
            }
        }
        _ => "not known".into(),
    }
}

/// The `frametimes` clause since the last one (empty while off and nothing counted).
pub fn window_clause() -> String {
    let mut c = CENSUS.lock();
    let ws = std::mem::take(&mut c.w);
    let long = std::mem::take(&mut c.long);
    let mut out = String::new();
    for (rate, w) in ws.iter().enumerate() {
        if w.frames == 0 {
            continue;
        }
        let per = |us: u64| us as f64 / w.frames as f64 / 1e3;
        let mut causes: Vec<&(String, u64, u64)> = w.causes.iter().collect();
        causes.sort_by(|a, b| b.1.cmp(&a.1));
        let by: Vec<String> = causes.iter().map(|(n, us, k)| format!("{n} {:.2} ({k})", per(*us))).collect();
        out.push_str(&format!(
            "; gap census, flip rate {rate}, {} frames: frame {:.1} ms, busy {:.1}, holes {:.2} (of them >= 1 ms {:.2} in {} holes), graphics queues alone idle {:.2}; by cause, ms a frame: {}",
            w.frames,
            per(w.frame_us),
            per(w.busy_us),
            per(w.holes_us),
            per(w.big[0]),
            w.big[1],
            per(w.gfx_us),
            if by.is_empty() { "none".into() } else { by.join(", ") }
        ));
    }
    if !long.is_empty() {
        out.push_str(&format!("; frames over {} ms: {}", LONG_FRAME_US / 1000, long.join(" | ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Holes are what no span covers inside the frame, each with where it began and the spans
    /// around it; one begun in the frame before keeps its real start.
    #[test]
    fn holes_lie_between_the_spans_union() {
        let s: Vec<Span> = vec![(0, 50, "gpu-gfx", 1), (40, 100, "gpu-acb0x20", 2), (130, 150, "gpu-gfx", 3), (150, 160, "gpu-gfx", 4), (300, 400, "gpu-gfx", 5)];
        let h = holes(&s, 20, 350);
        assert_eq!(h.iter().map(|h| (h.0, h.1, h.2)).collect::<Vec<_>>(), vec![(100, 100, 130), (160, 160, 300)]);
        assert_eq!(h[0].3.map(|p| p.3), Some(2), "the one ending last before it");
        assert_eq!(h[0].4.map(|p| p.3), Some(3));
        let h = holes(&s, 200, 350);
        assert_eq!(h.iter().map(|h| (h.0, h.1, h.2, h.4.map(|n| n.3))).collect::<Vec<_>>(), vec![(160, 200, 300, Some(5))], "begun before the frame");
        let h = holes(&s[..4], 120, 200);
        assert_eq!(h.last().map(|h| (h.0, h.1, h.2, h.4.is_none())), Some((160, 160, 200, true)), "not ended yet");
    }

    #[test]
    fn a_label_wait_names_its_writer() {
        assert_eq!(wait_kind("wait: label 0x800016600e0 (written by gpu-acb0x20)"), (0, Some("gpu-acb0x20")));
        assert_eq!(wait_kind("CP wait: label 0x8 written by gpu-gfx"), (0, Some("gpu-gfx")));
        assert_eq!(wait_kind("wait: parallel chunk (settling at next run)").0, 1);
        assert_eq!(wait_kind("wait: batch slot (3, initial gpu, 8 slots, compute false)").0, 2);
        assert_eq!(queue_of("gpu-acb0x20-par3"), Some(0x20));
        assert_eq!(queue_of("gpu-gfx-par1"), Some(super::super::GFX));
    }
}
