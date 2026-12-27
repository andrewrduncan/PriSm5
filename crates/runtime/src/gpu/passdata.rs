//! Diagnosis (`DS_PASS_DATA=1`, control `passdata on|off`): do a depth prepass and the colour
//! draws that test EQUAL against it read the same data on the card?
//!
//! The first time a prepass draw binds one of the tables the EQUAL draws share, the range as the
//! draw binds it (the copy it reads, not guest memory) is copied into host memory on the card's
//! timeline (phase A); again at its first use by an EQUAL draw (B) and near its last (C). The heads
//! of the first such prepass draw's other ranges (view constants among them) are taken at A and B.
//! A thread compares the copies once the card has written them and logs one line a frame, with the
//! flip, what differs between the phases, which copies were bound, and the entries that hold
//! another value in this frame alone (the frames before and after agree).
//!
//! Which tables: those bound by a tenth of the EQUAL draws of the frame before. The copies end the
//! rendering instance and put full barriers around themselves, so this changes the timing it
//! watches; the copies cost some milliseconds a frame.

use super::hal;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if std::env::var("DS_PASS_DATA").ok().as_deref() == Some("1") {
            ON.store(true, Ordering::Relaxed);
        }
    });
    ON.load(Ordering::Relaxed)
}

pub fn set(v: bool) {
    on();
    ON.store(v, Ordering::Relaxed);
}

/// A table is at least and at most this large; the tables of one phase together at most `PHASE`.
const TABLE: std::ops::RangeInclusive<u64> = 1 << 16..=25 << 20;
const PHASE: u64 = 36 << 20;
/// Bytes taken of a range that is no table, and how many of them a frame.
const HEAD: u64 = 4096;
const HEADS: usize = 24;
/// The flags of a slot's copies (one dword each, written after the copies), then the copies.
const FLAGS: usize = 256;
const SLOT: u64 = 4 * FLAGS as u64 + 3 * PHASE + 2 * HEADS as u64 * HEAD;
const SLOTS: usize = 4;

/// A range as a draw binds it.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub base: u64,
    pub size: u64,
    pub buffer: hal::Buffer,
    pub offset: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Prepass,
    Equal,
}

/// One range copied at one phase.
#[derive(Clone, Copy, Debug)]
struct Sample {
    phase: usize,
    from: Placed,
    /// Its place in the slot, its bytes and its flag.
    at: u64,
    n: u64,
    flag: usize,
    vs: u64,
    /// The batch the recording executor's work goes into at the earliest.
    seq: u64,
}

/// Copies for the caller to record: into `to`, then `value` into the dword at `flag`.
pub struct Job {
    pub to: hal::Buffer,
    pub copies: Vec<(Placed, u64, u64)>,
    pub flag: u64,
    pub value: u32,
}

struct Slot {
    buffer: hal::Buffer,
    ptr: usize,
}

struct Frame {
    flip: u64,
    slot: usize,
    ptr: usize,
    value: u32,
    flags: usize,
    samples: Vec<Sample>,
    prepass: u32,
    equal: u32,
}

#[derive(Default)]
struct State {
    slots: Vec<Slot>,
    /// The depth surface the EQUAL draws test, and the tables, both from the frame before.
    depth: u64,
    tables: Vec<(u64, u64, u32)>,
    /// This frame's EQUAL draws by depth surface, and their bindings of each large range.
    depths: HashMap<u64, u32>,
    uses: HashMap<u64, (u64, u32)>,
    cur: Option<Frame>,
    used: u64,
    value: u32,
    skipped: u32,
    tx: Option<std::sync::mpsc::Sender<Frame>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static BUSY: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
static FAILED: AtomicU32 = AtomicU32::new(0);

/// The tables of the next frame: bound by a tenth of the EQUAL draws, the most used first.
fn choose(uses: &HashMap<u64, (u64, u32)>, equal: u32) -> Vec<(u64, u64, u32)> {
    let mut v: Vec<(u64, u64, u32)> = uses.iter().filter(|(_, u)| u.1 * 10 >= equal).map(|(&b, &(n, c))| (b, n, c)).collect();
    v.sort_by_key(|&(b, _, c)| (std::cmp::Reverse(c), b));
    let mut left = PHASE;
    v.retain(|&(_, n, _)| {
        let fits = n <= left;
        left -= if fits { n } else { 0 };
        fits
    });
    v
}

impl State {
    fn begin(&mut self, flip: u64) {
        if let Some(f) = self.cur.take() {
            self.depth = self.depths.iter().max_by_key(|&(_, &n)| n).map_or(0, |(&d, _)| d);
            self.tables = choose(&self.uses, f.equal);
            if f.samples.is_empty() || self.tx.as_ref().is_none_or(|tx| tx.send(f).is_err()) {
                self.skipped += 1;
            }
        }
        self.depths.clear();
        self.uses.clear();
        self.used = 4 * FLAGS as u64;
        self.value = self.value.wrapping_add(1).max(1);
        // (A frame without a slot still teaches the next one its tables.)
        let slot = (0..self.slots.len()).find(|&k| !BUSY[k].load(Ordering::Acquire));
        self.cur = Some(Frame { flip, slot: slot.unwrap_or(usize::MAX), ptr: slot.map_or(0, |k| self.slots[k].ptr), value: self.value, flags: 0, samples: Vec::new(), prepass: 0, equal: 0 });
    }

    fn draw(&mut self, flip: u64, depth: u64, kind: Kind, vs: u64, seq: u64, placed: &[Placed]) -> Option<Job> {
        // A frame begins at the first prepass draw after the EQUAL ones of the frame before (the
        // flip's number moves at another moment than the drawing).
        let new = self.cur.as_ref().is_none_or(|f| if self.depth == 0 { f.flip != flip } else { kind == Kind::Prepass && depth == self.depth && f.equal > 0 });
        if new {
            self.begin(flip);
        }
        let f = self.cur.as_mut()?;
        if kind == Kind::Equal {
            *self.depths.entry(depth).or_default() += 1;
            if self.depth == 0 || depth == self.depth {
                f.equal += 1;
                for p in placed.iter().filter(|p| TABLE.contains(&p.size)) {
                    let u = self.uses.entry(p.base).or_insert((p.size, 0));
                    *u = (u.0.max(p.size), u.1 + 1);
                }
            }
        }
        if depth != self.depth || self.depth == 0 || f.slot == usize::MAX || f.flags == FLAGS {
            return None;
        }
        if kind == Kind::Prepass {
            f.prepass += 1;
        } else if f.prepass == 0 {
            // (The frame the depth surface was learned in, begun by an EQUAL draw: nothing to compare with.)
            return None;
        }
        let mut want: Vec<(usize, Placed, u64)> = Vec::new();
        let taken = |f: &Frame, base: u64, phase: usize| f.samples.iter().any(|s| s.phase == phase && s.from.base == base);
        for &(base, size, uses) in &self.tables {
            let Some(p) = placed.iter().find(|p| p.base == base) else { continue };
            let phase = match kind {
                Kind::Prepass => 0,
                Kind::Equal if !taken(f, base, 1) => 1,
                Kind::Equal if self.uses.get(&base).is_some_and(|u| u.1 * 10 >= uses * 9) => 2,
                Kind::Equal => continue,
            };
            if !taken(f, base, phase) {
                want.push((phase, *p, p.size.min(size)));
            }
        }
        // The other ranges: of the first prepass draw with a table, and where EQUAL draws bind the
        // same ones again.
        let others = placed.iter().filter(|p| p.size > 0 && !self.tables.iter().any(|t| t.0 == p.base));
        if kind == Kind::Prepass && f.samples.is_empty() && !want.is_empty() {
            let mut seen: Vec<u64> = Vec::new();
            for p in others {
                if seen.len() < HEADS && !seen.contains(&p.base) {
                    seen.push(p.base);
                    want.push((0, *p, p.size.min(HEAD)));
                }
            }
        } else if kind == Kind::Equal {
            for p in others {
                if taken(f, p.base, 0) && !taken(f, p.base, 1) && !want.iter().any(|w| w.1.base == p.base) {
                    want.push((1, *p, p.size.min(HEAD)));
                }
            }
        }
        want.retain_mut(|w| {
            w.2 &= !3;
            w.2 > 0
        });
        if want.is_empty() {
            return None;
        }
        let mut copies = Vec::with_capacity(want.len());
        for (phase, from, n) in want {
            let at = self.used.next_multiple_of(64);
            if at + n > SLOT {
                continue;
            }
            self.used = at + n;
            f.samples.push(Sample { phase, from, at, n, flag: f.flags, vs, seq });
            copies.push((from, at, n));
        }
        if copies.is_empty() {
            return None;
        }
        let flag = 4 * f.flags as u64;
        f.flags += 1;
        BUSY[f.slot].store(true, Ordering::Release);
        Some(Job { to: self.slots[f.slot].buffer, copies, flag, value: f.value })
    }
}

/// A draw about to be recorded; the copies to record before it.
pub fn draw(flip: u64, depth: u64, kind: Kind, vs: u64, seq: u64, placed: &[Placed]) -> Option<Job> {
    let mut g = STATE.lock();
    if g.is_none() {
        let mut s = State::default();
        for _ in 0..SLOTS {
            match hal::host_buffer(SLOT, hal::BufUsage::TRANSFER_DST) {
                Ok((buffer, _, ptr)) => {
                    unsafe { std::ptr::write_bytes(ptr, 0, 4 * FLAGS) };
                    s.slots.push(Slot { buffer, ptr: ptr as usize });
                }
                Err(e) => crate::warn!("pass data: no buffer: {e}"),
            }
        }
        let (tx, rx) = std::sync::mpsc::channel();
        s.tx = std::thread::Builder::new().name("pass-data".into()).spawn(move || compare_frames(rx)).ok().map(|_| tx);
        crate::info!("pass data: on, {} slots of {} MiB", s.slots.len(), SLOT >> 20);
        *g = Some(s);
    }
    g.as_mut().unwrap().draw(flip, depth, kind, vs, seq, placed)
}

/// Where two copies differ: differing dwords, 4 KiB pages with one, the first and last byte offset.
#[derive(Default, Clone, Copy, PartialEq, Debug)]
struct Diff {
    dwords: u32,
    pages: u32,
    first: usize,
    last: usize,
}

/// The dwords of the slices (of equal length) for which `differ` holds, looked for in the 4 KiB
/// pages where the first two differ.
fn diff(a: &[u8], b: &[u8], c: Option<&[u8]>) -> Diff {
    let n = a.len().min(b.len()).min(c.map_or(usize::MAX, |c| c.len())) & !3;
    let mut d = Diff::default();
    for p in (0..n).step_by(4096) {
        let e = (p + 4096).min(n);
        if a[p..e] == b[p..e] {
            continue;
        }
        let before = d.dwords;
        for o in (p..e).step_by(4) {
            // (With a third copy: `b` differs from both `a` and `c`, which agree.)
            if a[o..o + 4] != b[o..o + 4] && c.is_none_or(|c| c[o..o + 4] == a[o..o + 4]) {
                if d.dwords == 0 {
                    d.first = o;
                }
                d.last = o;
                d.dwords += 1;
            }
        }
        d.pages += (d.dwords > before) as u32;
    }
    d
}

fn words(b: &[u8], at: usize) -> String {
    let at = at & !15;
    b.get(at..(at + 16).min(b.len())).unwrap_or(&[]).chunks_exact(4).map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap()))).collect::<Vec<_>>().join(" ")
}

/// A frame's tables on the CPU: (guest base, phase) and its bytes.
type Kept = (u64, HashMap<(u64, usize), Vec<u8>>);

fn compare_frames(rx: std::sync::mpsc::Receiver<Frame>) {
    let mut kept: Vec<Kept> = Vec::new();
    for f in rx {
        let flags = f.ptr as *const u32;
        let until = std::time::Instant::now() + std::time::Duration::from_secs(4);
        let done = || (0..f.flags).all(|k| unsafe { std::ptr::read_volatile(flags.add(k)) } == f.value);
        while !done() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        if !done() {
            // (Its slot stays taken: the card may still write it.)
            crate::warn!("pass data: flip {}: copies not written after 4 s, slot {} given up ({} so far)", f.flip, f.slot, FAILED.fetch_add(1, Ordering::Relaxed) + 1);
            continue;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let bytes = |s: &Sample| unsafe { std::slice::from_raw_parts((f.ptr + s.at as usize) as *const u8, s.n as usize) };
        let mut out: Vec<String> = Vec::new();
        let mut same = 0;
        for a in &f.samples {
            for b in f.samples.iter().filter(|b| b.from.base == a.from.base && b.phase > a.phase) {
                let d = diff(bytes(a), bytes(b), None);
                let copy = |s: &Sample| format!("{:?}+{:#x} vs {:#x} batch {}", s.from.buffer, s.from.offset, s.vs, s.seq);
                let moved = a.from.buffer != b.from.buffer || a.from.offset != b.from.offset;
                if d.dwords == 0 && !moved {
                    same += 1;
                    continue;
                }
                let names = ["A", "B", "C"];
                let mut s = format!("{:#x}+{:#x} {}-{}: {} dwords in {} pages", a.from.base, a.n, names[a.phase], names[b.phase], d.dwords, d.pages);
                if d.dwords > 0 {
                    s += &format!(" at {:#x}..{:#x}, [{}] then [{}]", d.first, d.last, words(bytes(a), d.first), words(bytes(b), d.first));
                }
                if moved || d.dwords > 0 {
                    s += &format!(" ({} | {})", copy(a), copy(b));
                }
                out.push(s);
            }
        }
        crate::info!("pass data: flip {} ({} prepass, {} EQUAL draws, {} copies): {same} the same{}{}", f.flip, f.prepass, f.equal, f.samples.len(), if out.is_empty() { "" } else { "; " }, out.join("; "));
        // Entries that hold another value in one frame alone.
        let now: HashMap<(u64, usize), Vec<u8>> = f.samples.iter().filter(|s| s.n >= *TABLE.start()).map(|s| ((s.from.base, s.phase), bytes(s).to_vec())).collect();
        if let [x, y] = &kept[..] {
            for (k, was) in &x.1 {
                if let (Some(mid), Some(new)) = (y.1.get(k), now.get(k)) {
                    let d = diff(was, mid, Some(new));
                    if d.dwords > 0 {
                        crate::info!("pass data: flip {} ALONE {:#x} phase {}: {} dwords in {} pages at {:#x}..{:#x}: [{}], before and after [{}]", y.0, k.0, k.1, d.dwords, d.pages, d.first, d.last, words(mid, d.first), words(was, d.first));
                    }
                }
            }
            kept.remove(0);
        }
        kept.push((f.flip, now));
        BUSY[f.slot].store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placed(base: u64, size: u64) -> Placed {
        Placed { base, size, buffer: hal::Buffer::default(), offset: base & 0xFFFF }
    }

    #[test]
    fn differences_are_counted_by_dword_and_page() {
        let a = vec![0u8; 12288];
        let mut b = a.clone();
        assert_eq!(diff(&a, &b, None), Diff::default());
        b[4100] = 1;
        b[8192] = 2;
        b[8195] = 2;
        assert_eq!(diff(&a, &b, None), Diff { dwords: 2, pages: 2, first: 4100, last: 8192 });
        // One frame alone: the frame after agrees with the one before at 8192 only.
        let mut c = a.clone();
        c[4100] = 1;
        assert_eq!(diff(&a, &b, Some(&c)), Diff { dwords: 1, pages: 1, first: 8192, last: 8192 });
    }

    #[test]
    fn each_table_is_taken_at_its_first_and_late_uses() {
        let mut s = State { slots: vec![Slot { buffer: hal::Buffer::default(), ptr: 0 }], ..Default::default() };
        let (table, view, rare) = (placed(0x2213000000, 1 << 20), placed(0xec00001000, 512), placed(0x1d00000000, 1 << 20));
        // The frame that teaches: twenty EQUAL draws, one of them with a table of its own.
        for k in 0..20 {
            let p = if k == 0 { vec![table, view, rare] } else { vec![table, view] };
            assert!(s.draw(7, 0x2000, Kind::Equal, 1, 1, &p).is_none());
        }
        assert!(s.draw(8, 0x2000, Kind::Equal, 1, 1, &[table]).is_none());
        assert_eq!((s.depth, s.tables.clone()), (0x2000, vec![(table.base, table.size, 20)]));
        // The next one: a depth surface that is not the EQUAL draws' takes nothing.
        assert!(s.draw(8, 0x3000, Kind::Prepass, 1, 1, &[table]).is_none());
        let j = s.draw(8, 0x2000, Kind::Prepass, 1, 1, &[table, view]).unwrap();
        assert_eq!(j.copies.iter().map(|c| (c.0.base, c.2)).collect::<Vec<_>>(), [(table.base, table.size), (view.base, 512)]);
        assert!(s.draw(8, 0x2000, Kind::Prepass, 1, 1, &[table, view]).is_none());
        let j = s.draw(9, 0x2000, Kind::Equal, 1, 1, &[view, table]).unwrap();
        assert_eq!((j.copies.len(), j.flag), (2, 4), "first EQUAL use, though the flip moved on");
        let late = (0..20).filter(|_| s.draw(9, 0x2000, Kind::Equal, 1, 1, &[table, view]).is_some()).count();
        assert_eq!(late, 1, "near the last use, once");
        BUSY[0].store(false, Ordering::Release);
    }
}
