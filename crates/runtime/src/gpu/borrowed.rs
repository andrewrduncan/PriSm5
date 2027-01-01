//! Guest memory outside the mirror's span, held at places of the span the title maps nothing at
//! ("step C": what the card writes there stays in video memory, its readers need no copy).
//!
//! A title may reserve a large block at a fixed address past the span. All the mirror does (written
//! marks, write-back, protection, uploads) goes by the span's page numbers, so such a block borrows
//! numbers: guest `a` in it has those of `a - lo + at`, one offset for the whole block, set once a
//! session. No borrowed place ever has a second owner, so nothing known about a place (marks,
//! hashes, known fills, held pages) can be taken for another block's. Only chunks of 64 MiB opened
//! ([`Window::open`]) are held: the rest of the block costs no video memory.
//!
//! The page table has two entries for a page of it. The one at its borrowed number holds the page's
//! own guest memory: the write-back stores there, no program's address leads to it. The one in the
//! directory's leaf is what programs that compute addresses load by.
//!
//! `resident` asks the session's window ([`get`]) for addresses past the span. It is made at the
//! title's own reservation of the block ([`made_for`]), before anything is mapped there, at places
//! nothing was ever known of. A reservation of ours keeps them so.

use super::resident::{MIRROR_BASE, MIRROR_END};
use std::sync::atomic::{AtomicU64, Ordering};

const SHIFT: u32 = super::resident::SLOT_SHIFT;
const CHUNK: u64 = 1 << SHIFT;
const WORDS: usize = (((MIRROR_END - MIRROR_BASE) >> SHIFT) as usize).div_ceil(64);

/// A block and the span addresses it borrows; fixed once made, but for the chunks opened.
pub struct Window {
    /// The guest block's whole chunks.
    lo: u64,
    hi: u64,
    /// The span address `lo` borrows.
    at: u64,
    /// By chunk of the block: opened once (its places answer from then on, also when closed).
    given: [AtomicU64; WORDS],
    /// By chunk: closed to new readers and writers.
    closed: [AtomicU64; WORDS],
    /// The title asked for the places: no chunk is opened any more. Held while a chunk is opened
    /// and while the window ends, so that no place is given out by both (nothing else is locked
    /// under it).
    ended: parking_lot::Mutex<bool>,
}

/// The session's window. Set at most once, before any work that may use it.
static WINDOW: std::sync::OnceLock<Window> = std::sync::OnceLock::new();

/// The session's window, if it has one.
#[inline]
pub fn get() -> Option<&'static Window> {
    #[cfg(test)]
    if let Some(w) = TEST.with(|t| t.get()) {
        return Some(w);
    }
    WINDOW.get()
}

/// Blocks smaller than this get no window.
const LEAST: u64 = 1 << 30;

/// The title reserved [lo, lo+len): its window, if it is large, past the span and the session has
/// none yet (`tune borrow_places`).
pub fn made_for(lo: u64, len: u64) {
    if len < LEAST || lo < MIRROR_END || !super::tune::borrow_places() || WINDOW.get().is_some() {
        return;
    }
    // (Held pages, front end 4: their holding and releasing go by the span alone. With both, a page
    // of a window could be held and never released to a CPU that reads it.)
    if super::fe2::c4_wanted() {
        crate::info!("gpu: no places of the mirror for the block at {lo:#x}+{len:#x}: pages are held in this session (DS_C4)");
        return;
    }
    // (Under the map's lock from the look to our reservation: nothing is mapped there in between.)
    let mut st = crate::mem::MEM.lock();
    // (Asked again under it: another reservation may have been first.)
    if WINDOW.get().is_some() || UNLISTED.load(Ordering::SeqCst) {
        return;
    }
    // (Nor the pages of the mirror's self-tests, which may run after this.)
    let taken: Vec<(u64, u64)> = st.vmas_over(MIRROR_BASE, MIRROR_END).map(|v| (v.start, v.end())).chain([(super::resident::TESTS_FROM, MIRROR_END)]).collect();
    let cold = |a: u64, b: u64| super::fe2::never_known(a, b) && super::pagetable::never_mapped(a, b);
    let Some(w) = cold_window(lo, lo + len, taken, cold) else {
        crate::info!("gpu: no places of the mirror free for the block at {lo:#x}+{len:#x}");
        return;
    };
    let (at, end) = w.borrowed();
    use crate::mem::{Vma, VmaKind};
    st.vmas.insert(at, Vma { start: at, size: end - at, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: ::platform::guestmem::BORROWED_NAME.to_string(), slots: 0, off: 0, born: 0 });
    crate::info!("gpu: the block at {:#x}..{:#x} borrows the mirror's places of {at:#x}..{end:#x}", w.lo, w.hi);
    let _ = WINDOW.set(w);
    // (Such a program recorded meanwhile found no window to end: one of the two sees the other.)
    if UNLISTED.load(Ordering::SeqCst) {
        WINDOW.get().map(Window::end);
    }
    // (Not under the map's lock: the table's own comes first elsewhere. What is mapped meanwhile
    // is in the table's list, `pagetable::open_borrowed`.)
    drop(st);
    let Some(w) = WINDOW.get() else { return };
    let open: Vec<(u64, u64)> = match super::tune::borrow_open() {
        2 => vec![(w.lo, w.hi)],
        3 => asked_chunks(&std::env::var("DS_BORROW_CHUNKS").unwrap_or_default(), w.lo, w.hi),
        _ => Vec::new(),
    };
    let chunks: u64 = open.iter().map(|&(a, b)| (b - a) >> SHIFT).sum();
    let all = open.iter().all(|&(a, b)| super::pagetable::open_borrowed(a, b - a));
    crate::info!("gpu: {chunks} of the window's {} chunks asked for, {}", (w.hi - w.lo) >> SHIFT, if all { "open" } else { "NOT all opened: it has ended" });
}

/// The chunks within [lo, hi) that the ranges of `list` touch ("start-end,.." in hex, guest
/// addresses), joined: a race's choice, by a count made before (`DS_BORROW_CHUNKS`).
fn asked_chunks(list: &str, lo: u64, hi: u64) -> Vec<(u64, u64)> {
    let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let mut v: Vec<(u64, u64)> = list
        .split(',')
        .filter_map(|r| r.split_once('-').and_then(|(a, b)| Some((hex(a)?, hex(b)?))))
        .filter(|&(a, b)| a < b)
        .map(|(a, b)| chunks_of(a, b - a))
        .map(|(a, b)| (a.max(lo), b.min(hi)))
        .filter(|&(a, b)| a < b)
        .collect();
    v.sort_unstable();
    v.dedup_by(|b, a| {
        let join = b.0 <= a.1;
        if join {
            a.1 = a.1.max(b.1);
        }
        join
    });
    v
}

/// A window at the highest free piece whose every chunk is `cold`: `taken` says what is mapped now,
/// not what was.
fn cold_window(lo: u64, hi: u64, mut taken: Vec<(u64, u64)>, cold: impl Fn(u64, u64) -> bool) -> Option<Window> {
    loop {
        let w = Window::new(lo, hi, &taken)?;
        let (at, end) = w.borrowed();
        // (The lowest one that is not: the next try lies below it.)
        match (at..end).step_by(CHUNK as usize).find(|&a| !cold(a, a + CHUNK)) {
            Some(a) => taken.push((a, a + CHUNK)),
            None => return Some(w),
        }
    }
}

/// The title is about to have [a, a+len): the window gives its places back if they are among it.
/// False: it cannot, the mapping must be refused.
pub fn give_way(a: u64, len: u64) -> bool {
    let Some(w) = WINDOW.get() else { return true };
    let (at, end) = w.borrowed();
    if a >= end || a.saturating_add(len) <= at || w.end() {
        return true;
    }
    crate::error!("gpu: the title maps {a:#x}+{len:#x}, places the block at {:#x} borrowed and uses: refused", w.lo);
    false
}

#[cfg(test)]
thread_local! {
    /// A test's window, on its own thread alone.
    static TEST: std::cell::Cell<Option<&'static Window>> = const { std::cell::Cell::new(None) };
    /// Runs once in this thread's next `open`, after it looked and before it marks a chunk.
    static OPENING: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn test_set(w: Option<&'static Window>) {
    TEST.with(|t| t.set(w));
}

/// A program was recorded that may store where no binding lists (`shaders::Translated::writes_unbound`).
static UNLISTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `program` may store where no binding lists: no window is made, and none opens a chunk, from now
/// on. In the span such a store goes to guest memory and the mirror alike; in a window it follows
/// the directory's leaf alone, and the other copy is stale. A chunk open already stays so: the
/// session's picture is not to be trusted then, and the log says it (`tune borrow_places` is off
/// by default until the translator stores to both there as well).
pub fn unlisted_write(program: u64) {
    if UNLISTED.load(Ordering::Relaxed) || UNLISTED.swap(true, Ordering::SeqCst) {
        return;
    }
    if !WINDOW.get().is_none_or(Window::end) {
        crate::error!("gpu: WINDOW VOID: program {program:#x} stores to addresses it computes while chunks of a window are open: what this session shows and measures does not count");
    }
}

/// Asks for ranges across the edge of an opened chunk ([`Window::reaches_out`]).
static EDGES: AtomicU64 = AtomicU64::new(0);

/// The first ones are named: a race that has them chose its chunks badly.
#[cold]
fn note_edge(base: u64, size: u64) {
    let n = EDGES.fetch_add(1, Ordering::Relaxed);
    if n < 16 || n.is_power_of_two() {
        crate::warn!("gpu: WINDOW EDGE: {base:#x}+{size:#x} lies partly in an opened chunk (ask {})", n + 1);
    }
}

/// The whole chunks guest [base, base+size) touches.
pub fn chunks_of(base: u64, size: u64) -> (u64, u64) {
    (base & !(CHUNK - 1), base.saturating_add(size).next_multiple_of(CHUNK))
}

impl Window {
    /// For the whole chunks within guest block [lo, hi), at the highest free piece of the span:
    /// `taken` are the title's mappings and reservations. The chunks at its ends that hold other
    /// addresses too stay out. None: no whole chunk in it, not wholly past the span (`resident`
    /// asks for those alone), no piece free, or the span is packed (its places are not one piece).
    ///
    /// `taken` says what is there now, not what was: whoever makes the session's window proves that
    /// nothing is known yet of the places borrowed.
    pub fn new(lo: u64, hi: u64, taken: &[(u64, u64)]) -> Option<Self> {
        if lo >= hi || lo < MIRROR_END || rdna::translate::block_packed() {
            return None;
        }
        let (lo, hi) = (lo.checked_next_multiple_of(CHUNK)?, hi & !(CHUNK - 1));
        if lo >= hi {
            return None;
        }
        let n = hi - lo;
        let mut at = MIRROR_END.checked_sub(n)? & !(CHUNK - 1);
        // (Down past every mapping in the way until none is: each step passes one for good.)
        while let Some(&(a, _)) = taken.iter().find(|&&(a, b)| a < at + n && b > at) {
            at = a.checked_sub(n)? & !(CHUNK - 1);
        }
        (at >= MIRROR_BASE).then(|| Self { lo, hi, at, given: [const { AtomicU64::new(0) }; WORDS], closed: [const { AtomicU64::new(0) }; WORDS], ended: Default::default() })
    }

    /// Ends it, so that the title may have the places borrowed. False: a chunk was opened, work of
    /// it may be under way, and the places stay taken.
    fn end(&self) -> bool {
        let mut ended = self.ended.lock();
        *ended = true;
        self.given.iter().all(|w| w.load(Ordering::Acquire) == 0)
    }

    /// The span addresses borrowed: no mapping may be given there (one the title fixes there must
    /// end the window first).
    pub fn borrowed(&self) -> (u64, u64) {
        (self.at, self.at + (self.hi - self.lo))
    }

    fn bit(&self, a: u64) -> Option<(usize, u64)> {
        (a >= self.lo && a < self.hi).then(|| {
            let c = (a - self.lo) >> SHIFT;
            (c as usize / 64, 1 << (c % 64))
        })
    }

    /// Opens the chunks of guest [base, base+size): false if a part lies outside the block or was
    /// closed before (a closed chunk stays so).
    pub fn open(&self, base: u64, size: u64) -> bool {
        let ended = self.ended.lock();
        if *ended || !self.all(base, size, |w, b| self.closed[w].load(Ordering::Acquire) & b == 0) {
            return false;
        }
        #[cfg(test)]
        if let Some(f) = OPENING.with(|o| o.take()) {
            f();
        }
        // (From here on `span_of` answers: only for a window that has not ended.)
        self.all(base, size, |w, b| {
            self.given[w].fetch_or(b, Ordering::AcqRel);
            true
        })
    }

    /// Closes `a`'s chunk: no new reader or writer; its places keep answering, for work recorded
    /// with them and for what is still to be written back.
    pub fn close(&self, a: u64) {
        if let Some((w, b)) = self.bit(a) {
            self.closed[w].fetch_or(b, Ordering::AcqRel);
        }
    }

    fn all(&self, base: u64, size: u64, mut f: impl FnMut(usize, u64) -> bool) -> bool {
        let Some(end) = base.checked_add(size) else { return false };
        if size == 0 || base < self.lo || end > self.hi {
            return false;
        }
        let mut a = base & !(CHUNK - 1);
        while a < end {
            let Some((w, b)) = self.bit(a) else { return false };
            if !f(w, b) {
                return false;
            }
            a += CHUNK;
        }
        true
    }

    /// The span address guest `a` borrows (None: not in an opened chunk).
    #[inline]
    pub fn span_of(&self, a: u64) -> Option<u64> {
        let (w, b) = self.bit(a)?;
        (self.given[w].load(Ordering::Acquire) & b != 0).then(|| a - self.lo + self.at)
    }

    /// The guest address that borrows span address `s` ([`Self::span_of`]'s inverse).
    #[inline]
    pub fn guest_of(&self, s: u64) -> Option<u64> {
        let (at, end) = self.borrowed();
        if s < at || s >= end {
            return None;
        }
        let a = s - at + self.lo;
        self.span_of(a).map(|_| a)
    }

    /// The parts of guest [lo, hi) in opened chunks, joined: (start, end, span address of start).
    pub fn parts(&self, lo: u64, hi: u64) -> Vec<(u64, u64, u64)> {
        let mut v: Vec<(u64, u64, u64)> = Vec::new();
        let (mut a, hi) = (lo.max(self.lo), hi.min(self.hi));
        while a < hi {
            let e = ((a & !(CHUNK - 1)) + CHUNK).min(hi);
            if let Some(s) = self.span_of(a) {
                match v.last_mut() {
                    Some(l) if l.1 == a => l.1 = e,
                    _ => v.push((a, e, s)),
                }
            }
            a = e;
        }
        v
    }

    /// Whether guest [base, base+size) may be placed now: every chunk of it opened, none closed.
    pub fn takes(&self, base: u64, size: u64) -> bool {
        let takes = self.all(base, size, |w, b| self.given[w].load(Ordering::Acquire) & b != 0 && self.closed[w].load(Ordering::Acquire) & b == 0);
        if !takes && self.reaches_out(base, size) {
            note_edge(base, size);
        }
        takes
    }

    /// Whether guest [base, base+size) lies partly in opened chunks and partly not: it is not placed,
    /// its users go by guest memory while the opened part's pages lie in the mirror.
    fn reaches_out(&self, base: u64, size: u64) -> bool {
        let end = base.saturating_add(size);
        let held: u64 = self.parts(base, end).iter().map(|&(a, b, _)| b - a).sum();
        held != 0 && held != end - base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block past the span, no whole chunk at either end; its whole chunks are four from `IN` on.
    const LO: u64 = MIRROR_END + 100 * CHUNK + 0x3f_0000;
    const HI: u64 = LO + 5 * CHUNK;
    const IN: u64 = MIRROR_END + 101 * CHUNK;

    fn window(taken: &[(u64, u64)]) -> Option<Window> {
        Window::new(LO, HI, taken)
    }

    #[test]
    fn an_opened_chunks_addresses_go_both_ways_in_one_piece() {
        let Some(w) = window(&[]) else { return assert!(rdna::translate::block_packed()) };
        let (at, end) = w.borrowed();
        assert!(end == MIRROR_END && end - at == 4 * CHUNK && at % CHUNK == 0);
        assert_eq!((w.span_of(IN), w.guest_of(at)), (None, None), "not opened");
        // (From the first chunk over one edge into the second.)
        assert!(w.open(IN + 8, CHUNK));
        for a in [IN, IN + CHUNK - 1, IN + CHUNK, IN + CHUNK + 4097] {
            let s = w.span_of(a).unwrap();
            assert!(s >= at && s < end && s - at == a - IN && w.guest_of(s) == Some(a));
        }
        assert_eq!(w.span_of(IN + 2 * CHUNK), None, "the next chunk is not opened");
        assert_eq!(w.parts(0, u64::MAX), [(IN, IN + 2 * CHUNK, at)], "joined, the opened alone");
        assert_eq!((w.parts(IN + 4096, IN + 8192), w.parts(IN + 2 * CHUNK, HI)), (vec![(IN + 4096, IN + 8192, at + 4096)], vec![]));
        assert!(w.takes(IN, 2 * CHUNK) && !w.takes(IN, 2 * CHUNK + 1) && !w.takes(IN, 0));
        // (Neither end is overstepped, nor does an address wrap.)
        assert!(!w.open(IN + 3 * CHUNK, 2 * CHUNK) && !w.takes(IN, u64::MAX));
        assert!(w.span_of(at).is_none() && w.guest_of(end).is_none() && w.guest_of(at - 1).is_none());
    }

    #[test]
    fn chunks_that_hold_other_addresses_too_stay_out() {
        let Some(w) = window(&[]) else { return assert!(rdna::translate::block_packed()) };
        assert!(!w.open(LO, 4096) && !w.open(HI - 4096, 4096) && !w.open(IN - 8, 16));
        assert_eq!((w.span_of(LO), w.span_of(HI - 1)), (None, None));
    }

    #[test]
    fn a_closed_chunk_keeps_its_places_and_is_never_opened_again() {
        let Some(w) = window(&[]) else { return assert!(rdna::translate::block_packed()) };
        assert!(w.open(IN, 2 * CHUNK));
        let s = w.span_of(IN + 5);
        w.close(IN);
        assert!(!w.takes(IN, 4096) && !w.takes(IN, 2 * CHUNK) && w.takes(IN + CHUNK, 4096));
        assert!(s.is_some() && w.span_of(IN + 5) == s, "what is still to be written back finds its page");
        assert!(!w.open(IN, 4096) && !w.takes(IN, 4096));
    }

    #[test]
    fn it_lies_where_the_title_has_nothing() {
        let top = (MIRROR_END - 2 * CHUNK, MIRROR_END - CHUNK);
        let low = (MIRROR_END - 8 * CHUNK, MIRROR_END - 5 * CHUNK + 1);
        let Some(w) = window(&[low, top]) else { return assert!(rdna::translate::block_packed()) };
        let (at, end) = w.borrowed();
        assert!([low, top].iter().all(|&(a, b)| b <= at || a >= end));
        assert_eq!(end, low.0, "between the two is too little room");
        assert!(window(&[(MIRROR_BASE, MIRROR_END)]).is_none(), "nothing free");
    }

    #[test]
    fn it_takes_only_places_nothing_was_known_of() {
        if rdna::translate::block_packed() {
            return;
        }
        // (Two chunks used once and free again: the window lies below the lower of them.)
        let used = [MIRROR_END - CHUNK, MIRROR_END - 3 * CHUNK];
        let w = cold_window(LO, HI, vec![], |a, _| !used.contains(&a)).unwrap();
        assert_eq!(w.borrowed().1, used[1]);
        assert!(cold_window(LO, HI, vec![], |_, _| false).is_none(), "none cold: no window");
    }

    #[test]
    fn it_ends_only_while_no_chunk_was_opened() {
        let Some(w) = window(&[]) else { return assert!(rdna::translate::block_packed()) };
        assert!(w.end() && !w.open(IN, 4096) && w.span_of(IN).is_none(), "ended: never opened again");
        let w = window(&[]).unwrap();
        assert!(w.open(IN, 4096) && !w.end(), "in use: the places stay taken");
        assert!(w.span_of(IN).is_some() && !w.open(IN + CHUNK, 4096));
    }

    /// The title names the places just as a chunk is being opened: the window may not end with
    /// success and the chunk's addresses answer after it.
    #[test]
    fn an_end_during_an_open_waits_and_is_refused() {
        let Some(w) = window(&[]) else { return assert!(rdna::translate::block_packed()) };
        let w: &'static Window = Box::leak(Box::new(w));
        let (say, hear) = std::sync::mpsc::channel();
        let hear = std::rc::Rc::new(hear);
        let h = hear.clone();
        OPENING.with(|o| {
            o.set(Some(Box::new(move || {
                std::thread::spawn(move || say.send(w.end()));
                assert!(h.recv_timeout(std::time::Duration::from_millis(200)).is_err(), "it ended in the middle of the open");
            })))
        });
        assert!(w.open(IN, 4096));
        assert_eq!(hear.recv_timeout(std::time::Duration::from_secs(10)), Ok(false), "the chunk is open: the places stay taken");
        assert!(w.span_of(IN).is_some() && !w.open(IN + CHUNK, 4096));
        // The other way round: ended first, nothing answers.
        let w = window(&[]).unwrap();
        assert!(w.end() && !w.open(IN, 4096) && !w.takes(IN, 4096) && w.span_of(IN).is_none());
    }

    #[test]
    fn a_range_across_an_opened_chunks_edge_is_seen() {
        let w = window(&[]).unwrap();
        assert!(!w.reaches_out(IN, 2 * CHUNK), "nothing opened");
        assert!(w.open(IN, CHUNK));
        assert!(!w.reaches_out(IN, CHUNK) && !w.reaches_out(IN + CHUNK, CHUNK) && !w.reaches_out(IN + 4, 0));
        assert!(w.reaches_out(IN + CHUNK - 4, 8) && w.reaches_out(IN - 4, 8) && !w.takes(IN - 4, 8));
    }

    #[test]
    fn a_races_list_names_whole_chunks_of_the_window() {
        let (lo, hi) = (MIRROR_END + 100 * CHUNK, MIRROR_END + 110 * CHUNK);
        let hex = |a: u64, b: u64| format!("{a:#x}-{b:x}");
        let list = [hex(lo + 5 * CHUNK + 1, lo + 5 * CHUNK + 2), hex(lo + 2 * CHUNK, lo + 3 * CHUNK), hex(lo + 2 * CHUNK + 9, lo + 3 * CHUNK + 1), hex(lo - CHUNK, lo + 1), hex(hi - 1, hi + CHUNK)].join(",");
        assert_eq!(asked_chunks(&list, lo, hi), [(lo, lo + CHUNK), (lo + 2 * CHUNK, lo + 4 * CHUNK), (lo + 5 * CHUNK, lo + 6 * CHUNK), (hi - CHUNK, hi)]);
        for none in ["", "x-y", "5", &hex(hi, hi + 1), &hex(lo + 2, lo + 1)] {
            assert!(asked_chunks(none, lo, hi).is_empty(), "{none}");
        }
    }

    #[test]
    fn what_it_cannot_hold_is_refused() {
        for (lo, hi) in [
            (LO, LO),
            (HI, LO),
            (LO, LO + 4096),
            (LO, LO + CHUNK),                 // no whole chunk in it
            (0, MIRROR_BASE),                 // below the span
            (MIRROR_BASE + CHUNK, MIRROR_BASE + 2 * CHUNK), // in it
            (MIRROR_END - CHUNK, HI),         // partly in it
            (MIRROR_END, MIRROR_END + (MIRROR_END - MIRROR_BASE) + CHUNK), // larger than it
            (LO, u64::MAX),
            (u64::MAX - 1, u64::MAX),
        ] {
            assert!(Window::new(lo, hi, &[]).is_none(), "{lo:#x}..{hi:#x}");
        }
    }
}
