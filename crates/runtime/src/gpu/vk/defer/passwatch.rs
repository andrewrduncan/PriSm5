//! Diagnosis (`DS_PASS_WATCH=<base>[,<base>..]`, hex guest addresses of images): everything that
//! touches the host images at these bases, in the order the driver gets it (`digest::emitted`'s
//! place: after cuts and fusing), with its command buffer: rendering instances with their load
//! operations and draws, dispatches that store to or read them, clears, copies, image barriers,
//! and between a clear of the first base and the second indirect store to it all barriers. The
//! image cache's own events (`images::trace_image_event`) and the submissions stand between.
//!
//! Kept in a ring and written only when the answer is there: the first base is filled twice a
//! frame by one indirect dispatch, the second time with few groups. Its group counts are the ones
//! the command processor read, or come back with the batch (`verify::card_args`): nothing waits
//! here. A second fill of more than `MANY` groups writes the ring to `passwatch-<flip>.txt` in the
//! run's directory, once the frames recorded until then have reached the driver (`AFTER`); one
//! ring of usual frames is written early (`passwatch-usual.txt`).

use super::*;
use std::collections::{HashMap, HashSet, VecDeque};

const KEEP: usize = 20_000;
const MANY: u32 = 2_000;
/// Files written at most.
const FILES: u32 = 12;
/// Clears of the first base still to reach the driver before a ring is written.
const AFTER: u64 = 3;
/// The clear at which the usual ring is written.
const USUAL: u64 = 300;

fn bases() -> &'static [u64] {
    static BASES: OnceLock<Vec<u64>> = OnceLock::new();
    BASES.get_or_init(|| parse(&std::env::var("DS_PASS_WATCH").unwrap_or_default()))
}

fn parse(v: &str) -> Vec<u64> {
    v.split(',').filter_map(|b| u64::from_str_radix(b.trim().trim_start_matches("0x"), 16).ok()).filter(|&b| b != 0).collect()
}

#[inline]
pub fn on() -> bool {
    !bases().is_empty()
}

#[inline]
pub fn base(b: u64) -> bool {
    bases().contains(&b)
}

#[derive(Default)]
struct State {
    /// Watched host images: handle -> (base, what it is).
    images: HashMap<u64, (u64, String)>,
    /// Every view made: view -> image.
    views: HashMap<u64, u64>,
    ring: VecDeque<(u64, String)>,
    at: u64,
    /// Command buffers with events since they were last submitted.
    touched: HashSet<u64>,
    /// The program that fills the first base by an indirect dispatch.
    fill: u64,
    /// Its argument addresses, with the last group counts of each.
    took: HashMap<u64, VecDeque<u32>>,
    fills: u64,
    files: u32,
    /// Fills recorded since the last clear recorded: a fill's place in its frame.
    place: u64,
    /// Clears that reached the driver, and the rings to write: (at which clear, the file).
    clears: u64,
    due: Vec<(u64, String)>,
    /// Rings are written (`passwatch on`): camera cuts on the way to the scene fill much too.
    armed: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Between a clear of the first base and the second fill after it: fills still to come.
static WINDOW: AtomicU64 = AtomicU64::new(0);

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    f(STATE.lock().get_or_insert_default())
}

impl State {
    fn push(&mut self, cb: u64, text: String) {
        if self.ring.len() >= KEEP {
            self.ring.pop_front();
        }
        self.at += 1;
        if cb != 0 {
            self.touched.insert(cb);
        }
        self.ring.push_back((self.at, if cb != 0 { format!("buffer {cb:x}: {text}") } else { text }));
    }

    fn image(&self, i: vk::Image) -> Option<String> {
        self.images.get(&i.as_raw()).map(|(b, what)| format!("{b:#x} (image {:x}, {what})", i.as_raw()))
    }

    fn view(&self, v: vk::ImageView) -> Option<String> {
        self.image(vk::Image::from_raw(*self.views.get(&v.as_raw())?))
    }

    /// A fill's group count: `at` its place in its frame, or its arguments' address.
    fn count(&mut self, at: u64, n: u32, flip: u64) {
        self.fills += 1;
        let usual = self.usual(at, n);
        self.push(0, format!("COUNT flip {flip}: fill {at:#x} has {n} groups (usual {usual:?})"));
        if self.fills <= 4 || self.fills % 1024 == 0 {
            crate::info!("pass watch: {} fills seen; flip {flip}, fill {at:#x}: {n} groups, usual {usual:?}", self.fills);
        }
        if self.armed && unusual(usual, n) && self.files < FILES {
            self.files += 1;
            let other: Vec<String> = self.took.iter().filter(|(a, _)| **a != at).map(|(a, q)| format!("{a:#x} {:?}", q.iter().rev().take(4).collect::<Vec<_>>())).collect();
            let name = format!("passwatch-{flip}.txt");
            crate::info!("pass watch: HOLE at flip {flip}: fill {at:#x} has {n} groups, usual {usual:?}; the others' last (newest first): {}; to {name}", other.join(", "));
            self.due.push((self.clears + AFTER, name));
        }
    }

    /// A clear reached the driver: the rings to write now.
    fn clear_came(&mut self) -> Vec<(String, String)> {
        self.clears += 1;
        if self.armed && self.clears == USUAL {
            self.due.push((USUAL, "passwatch-usual.txt".into()));
        }
        let clears = self.clears;
        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.due).into_iter().partition(|d| d.0 <= clears);
        self.due = later;
        if now.is_empty() {
            return Vec::new();
        }
        let text: String = self.ring.iter().map(|(at, t)| format!("{at} {t}\n")).collect();
        now.into_iter().map(|(_, n)| (n, text.clone())).collect()
    }

    /// The usual count at `addr` (the middle one of the last), before `n` joins them.
    fn usual(&mut self, addr: u64, n: u32) -> Option<u32> {
        let q = self.took.entry(addr).or_default();
        let mut v: Vec<u32> = q.iter().copied().collect();
        v.sort_unstable();
        if q.len() >= 33 {
            q.pop_front();
        }
        q.push_back(n);
        (v.len() >= 9).then(|| v[v.len() / 2])
    }
}

/// Host image `image` stands for the guest image at `b` from now on (each image that joins the
/// cache: a handle given again to another image leaves the list).
pub fn image(image: vk::Image, b: u64, what: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    with(|s| {
        if base(b) {
            let what = what();
            s.push(0, format!("image {:x} now stands for {b:#x}: {what}", image.as_raw()));
            s.images.insert(image.as_raw(), (b, what));
        } else {
            s.images.remove(&image.as_raw());
        }
    });
}

pub fn view(view: vk::ImageView, image: vk::Image) {
    if on() {
        with(|s| s.views.insert(view.as_raw(), image.as_raw()));
    }
}

/// `passwatch on`: rings are written from here on.
pub fn arm() {
    with(|s| {
        s.armed = true;
        s.clears = 0;
        s.due.clear();
    });
}

/// An event of the CPU's side (no command of a buffer).
pub fn event(text: std::fmt::Arguments) {
    if on() {
        let thread = std::thread::current();
        with(|s| s.push(0, format!("[{}] {text}", thread.name().unwrap_or("?"))));
    }
}

/// A dispatch of `cs` just recorded into `cb`: which watched images it stores to and reads.
pub fn dispatch(cb: vk::CommandBuffer, cs: u64, stored: &[vk::Image], bound: &[vk::Image], indirect: bool, read_here: Option<u32>, how: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    let text = with(|s| {
        let st: Vec<String> = stored.iter().filter_map(|&i| s.image(i)).collect();
        let rd: Vec<String> = bound.iter().filter(|i| !stored.contains(i)).filter_map(|&i| s.image(i)).collect();
        if st.is_empty() && rd.is_empty() {
            return None;
        }
        let first = stored.iter().any(|i| s.images.get(&i.as_raw()).is_some_and(|x| x.0 == bases()[0]));
        let sized = indirect || read_here.is_some();
        if first && sized {
            s.fill = cs;
            s.place += 1;
            if let Some(n) = read_here {
                let (flip, place) = (crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, s.place);
                s.count(place, n, flip);
            }
        } else if first {
            s.place = 0;
        }
        let kind = match (first, sized) {
            (true, true) => "FILL",
            (true, false) => "STORE",
            _ => "dispatch",
        };
        Some(format!("{kind} cs {cs:#x} {}: stores to [{}], reads [{}]", how(), st.join("; "), rd.join("; ")))
    });
    if let Some(text) = text
        && !record(cb, |l| {
            let s = l.put_str(&text);
            l.ops.push(Op::Note(s));
        })
    {
        noted(cb, &text);
    }
}

/// A note reached its place in the driver's order.
fn noted(cb: vk::CommandBuffer, text: &str) {
    let clear = text.starts_with("STORE");
    if clear {
        WINDOW.store(2, Ordering::Relaxed);
    } else if text.starts_with("FILL") {
        let _ = WINDOW.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(1)));
    }
    let due = with(|s| {
        s.push(cb.as_raw(), text.to_string());
        if clear { s.clear_came() } else { Vec::new() }
    });
    for (name, text) in due {
        let done = crate::run_dir().map(|d| std::fs::write(d.join(&name), text));
        crate::info!("pass watch: {name} written: {done:?}");
    }
}

/// What a command buffer has open, on the thread that hands its commands over.
#[derive(Default, Clone, Copy)]
struct Open {
    watched: bool,
    pipeline: u64,
    draws: u32,
}

thread_local! {
    static OPEN: RefCell<HashMap<u64, Open>> = RefCell::new(HashMap::new());
}

fn items<T: Copy>(l: &List, s: Span) -> Vec<T> {
    if s.n == 0 {
        return Vec::new();
    }
    // SAFETY: `List::put` wrote `n` of them there.
    unsafe { std::slice::from_raw_parts(l.arena.as_ptr().add(s.at as usize).cast::<T>(), s.n as usize) }.to_vec()
}

#[inline]
pub(super) fn emitted(cb: vk::CommandBuffer, op: &Op, l: &List) {
    if on() {
        look(cb, op, l);
    }
}

fn look(cb: vk::CommandBuffer, op: &Op, l: &List) {
    let raw = cb.as_raw();
    let open = |f: &mut dyn FnMut(&mut Open)| OPEN.with(|o| f(o.borrow_mut().entry(raw).or_default()));
    let drawn = |what: std::fmt::Arguments| {
        let mut now = Open::default();
        open(&mut |o| {
            o.draws += o.watched as u32;
            now = *o;
        });
        if now.watched {
            with(|s| s.push(raw, format!("  draw {} pipeline {:x}: {what}", now.draws, now.pipeline)));
        }
    };
    let one = |i: &vk::Image, what: &str| {
        with(|s| {
            if let Some(t) = s.image(*i) {
                s.push(raw, format!("{what} {t}"));
            }
        })
    };
    match *op {
        Op::Begin(..) => {
            OPEN.with(|o| o.borrow_mut().remove(&raw));
        }
        Op::BindPipeline(vk::PipelineBindPoint::GRAPHICS, p) => open(&mut |o| o.pipeline = p.as_raw()),
        Op::BeginRendering(flags, area, layers, _, colors, depth, stencil) => {
            let c: Vec<vk::RenderingAttachmentInfo<'static>> = items(l, colors);
            let z: Vec<vk::RenderingAttachmentInfo<'static>> = if depth == NONE { Vec::new() } else { items(l, Span { at: depth, n: 1 }) };
            with(|s| {
                let mut t = Vec::new();
                for (name, a) in c.iter().map(|a| ("colour", a)).chain(z.iter().map(|a| ("depth", a))) {
                    if let Some(v) = s.view(a.image_view) {
                        // SAFETY: plain numbers of the union either way.
                        let clear = if a.load_op == vk::AttachmentLoadOp::CLEAR { format!(" to {:x?}", unsafe { a.clear_value.color.uint32 }) } else { String::new() };
                        t.push(format!("{name} {v} load {:?}{clear} store {:?}", a.load_op, a.store_op));
                    }
                }
                open(&mut |o| {
                    o.watched = !t.is_empty();
                    o.draws = 0;
                });
                if !t.is_empty() {
                    let e = area.extent;
                    s.push(raw, format!("BEGIN pass {}x{} layers {layers} flags {flags:?} stencil {}: {}", e.width, e.height, stencil != NONE, t.join("; ")));
                }
            });
        }
        Op::EndRendering => {
            let mut was = Open::default();
            open(&mut |o| {
                was = *o;
                o.watched = false;
            });
            if was.watched {
                with(|s| s.push(raw, format!("END pass after {} draws", was.draws)));
            }
        }
        Op::Draw(a, b, x, y) => drawn(format_args!("vertices {a} instances {b} first {x} {y}")),
        Op::DrawIndexed(a, b, x, y, z) => drawn(format_args!("indices {a} instances {b} first {x} {y} {z}")),
        Op::DrawIndirect(_, o, n, _) => drawn(format_args!("indirect at {o:#x} x{n}")),
        Op::DrawIndexedIndirect(_, o, n, _) => drawn(format_args!("indexed indirect at {o:#x} x{n}")),
        Op::DrawIndirectCount(_, o, _, k, n, _) => drawn(format_args!("indirect at {o:#x}, count at {k:#x}, most {n}")),
        Op::DrawIndexedIndirectCount(_, o, _, k, n, _) => drawn(format_args!("indexed indirect at {o:#x}, count at {k:#x}, most {n}")),
        Op::DrawMeshTasks(x, y, z) => drawn(format_args!("mesh {x} {y} {z}")),
        Op::DrawMeshTasksIndirect(_, o, n, _) => drawn(format_args!("mesh indirect at {o:#x} x{n}")),
        Op::ClearAttachments(..) => drawn(format_args!("CLEAR of attachments")),
        Op::BeginConditional(..) => with(|s| {
            if s.touched.contains(&raw) {
                s.push(raw, "conditional begins".into());
            }
        }),
        Op::ClearColorImage(ref i, _, v, _) => {
            // SAFETY: plain numbers of the union either way.
            one(i, &format!("CLEAR colour to {:x?} of", unsafe { v.uint32 }))
        }
        Op::ClearDepthStencilImage(ref i, _, v, _) => one(i, &format!("CLEAR depth to {} of", v.depth)),
        Op::CopyImage(ref a, _, ref b, _, _) => {
            one(a, "COPY out of");
            one(b, "COPY into");
        }
        Op::BlitImage(ref a, _, ref b, _, _, _) => {
            one(a, "BLIT out of");
            one(b, "BLIT into");
        }
        Op::CopyBufferToImage(_, ref i, _, _) => one(i, "UPLOAD into"),
        Op::CopyImageToBuffer(ref i, _, _, _) => one(i, "copy to a buffer of"),
        Op::Barrier(src, dst, _, m, b, i) => {
            for x in items::<vk::ImageMemoryBarrier<'static>>(l, i) {
                one(&x.image, &format!("IMAGE BARRIER {:?} -> {:?}, {src:?} -> {dst:?}, of", x.old_layout, x.new_layout));
            }
            if WINDOW.load(Ordering::Relaxed) != 0 {
                with(|s| {
                    if s.touched.contains(&raw) {
                        let m: Vec<String> = items::<vk::MemoryBarrier<'static>>(l, m).iter().map(|m| format!("{:?} -> {:?}", m.src_access_mask, m.dst_access_mask)).collect();
                        s.push(raw, format!("barrier {src:?} -> {dst:?} [{}], {} buffers, {} images", m.join("; "), b.n, i.n));
                    }
                });
            }
        }
        Op::External(..) => with(|s| {
            if s.touched.contains(&raw) {
                s.push(raw, "host code records here".into());
            }
        }),
        Op::Note(t) => {
            // SAFETY: `List::put_str` wrote it, ended by a 0.
            let t = unsafe { CStr::from_ptr(l.arena.as_ptr().add(t.at as usize).cast::<c_char>()) }.to_string_lossy().into_owned();
            noted(cb, &t);
        }
        _ => {}
    }
}

/// Command buffers handed to a queue, while its lock is held.
pub(super) fn submitted(queue: usize, buffers: &[vk::CommandBuffer]) {
    if on() {
        with(|s| {
            let v: Vec<String> = buffers.iter().map(|b| format!("{:x}{}", b.as_raw(), if s.touched.remove(&b.as_raw()) { "*" } else { "" })).collect();
            if v.iter().any(|x| x.ends_with('*')) {
                s.push(0, format!("SUBMITTED to queue {queue}: {}", v.join(" ")));
            }
        });
    }
}

/// The group counts the card took for the indirect dispatch of `cs` with its arguments at `addr`,
/// recorded at `flip`; its batch has completed.
pub fn took(addr: u64, cs: u64, n: u32, flip: u64) {
    with(|s| {
        if cs == s.fill {
            s.count(addr, n, flip);
        }
    });
}

fn unusual(usual: Option<u32>, n: u32) -> bool {
    n > MANY && usual.is_some_and(|u| u < MANY / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_second_fill_is_told_from_the_first() {
        let mut s = State::default();
        let mut hits = Vec::new();
        for k in 0..40u32 {
            let first = s.usual(0x50, 7100 + k);
            let second = if k == 30 { 14_634 } else { 100 + k };
            let u = s.usual(0x60, second);
            hits.extend(unusual(first, 7100 + k).then_some((k, 1)));
            hits.extend(unusual(u, second).then_some((k, 2)));
        }
        assert_eq!(hits, [(30, 2)]);
        // (Too few to know what is usual: no answer.)
        assert_eq!(State::default().usual(0x50, 9000), None);
    }

    #[test]
    fn a_ring_is_written_some_clears_after_its_hole() {
        let mut s = State::default();
        for flip in 0..12 {
            s.count(2, 100, flip);
        }
        s.count(2, 14_634, 11);
        assert!(s.due.is_empty());
        s.armed = true;
        s.count(1, 14_634, 12);
        assert!(s.due.is_empty());
        s.count(2, 14_634, 12);
        assert_eq!(s.due, [(AFTER, "passwatch-12.txt".to_string())]);
        let n: Vec<usize> = (0..AFTER + 1).map(|_| s.clear_came().len()).collect();
        assert_eq!(n, [0, 0, 1, 0]);
    }

    #[test]
    fn the_ring_keeps_the_newest_and_bases_are_read_as_hex() {
        let mut s = State::default();
        for k in 0..KEEP + 5 {
            s.push(k as u64 % 3, format!("{k}"));
        }
        assert_eq!((s.ring.len(), s.ring[0].0, s.at), (KEEP, 6, KEEP as u64 + 5));
        assert_eq!(s.touched.len(), 2);
        assert_eq!(parse("0x2001f70000, 20016c0000,,x"), [0x20_01f7_0000, 0x20_016c_0000]);
    }
}
