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
//! `resident` asks the session's window ([`get`]) for addresses past the span. None is made yet.

use super::resident::{MIRROR_BASE, MIRROR_END};
use std::sync::atomic::{AtomicU64, Ordering};

const SHIFT: u32 = super::resident::SLOT_SHIFT;
const CHUNK: u64 = 1 << SHIFT;
const WORDS: usize = (((MIRROR_END - MIRROR_BASE) >> SHIFT) as usize).div_ceil(64);

/// A block and the span addresses it borrows; fixed once made, but for the chunks opened.
pub struct Window {
    /// The guest block, whole chunks.
    lo: u64,
    hi: u64,
    /// The span address `lo` borrows.
    at: u64,
    /// By chunk of the block: opened once (its places answer from then on, also when closed).
    given: [AtomicU64; WORDS],
    /// By chunk: closed to new readers and writers.
    closed: [AtomicU64; WORDS],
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

#[cfg(test)]
thread_local! {
    /// A test's window, on its own thread alone.
    static TEST: std::cell::Cell<Option<&'static Window>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn test_set(w: Option<&'static Window>) {
    TEST.with(|t| t.set(w));
}

impl Window {
    /// For guest block [lo, hi) at the highest free piece of the span: `taken` are the title's
    /// mappings and reservations. None: it is not wholly outside the span, or no piece is free.
    pub fn new(lo: u64, hi: u64, taken: &[(u64, u64)]) -> Option<Self> {
        let (lo, hi) = (lo & !(CHUNK - 1), hi.checked_next_multiple_of(CHUNK)?);
        if lo >= hi || lo < MIRROR_END && hi > MIRROR_BASE {
            return None;
        }
        let n = hi - lo;
        let mut at = MIRROR_END.checked_sub(n)? & !(CHUNK - 1);
        // (Down past every mapping in the way until none is: each step passes one for good.)
        while let Some(&(a, _)) = taken.iter().find(|&&(a, b)| a < at + n && b > at) {
            at = a.checked_sub(n)? & !(CHUNK - 1);
        }
        (at >= MIRROR_BASE).then(|| Self { lo, hi, at, given: [const { AtomicU64::new(0) }; WORDS], closed: [const { AtomicU64::new(0) }; WORDS] })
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
        self.all(base, size, |w, b| self.closed[w].load(Ordering::Acquire) & b == 0)
            && self.all(base, size, |w, b| {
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

    /// Whether guest [base, base+size) may be placed now: every chunk of it opened, none closed.
    pub fn takes(&self, base: u64, size: u64) -> bool {
        self.all(base, size, |w, b| self.given[w].load(Ordering::Acquire) & b != 0 && self.closed[w].load(Ordering::Acquire) & b == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (A block past the span, no whole number of chunks at either end.)
    const LO: u64 = MIRROR_END + 100 * CHUNK + 0x3f_0000;
    const HI: u64 = LO + 5 * CHUNK;

    #[test]
    fn an_opened_chunks_addresses_go_both_ways_in_one_piece() {
        let w = Window::new(LO, HI, &[]).unwrap();
        let (at, end) = w.borrowed();
        assert!(end == MIRROR_END && end - at == 6 * CHUNK && (LO & !(CHUNK - 1)).wrapping_sub(at) % CHUNK == 0);
        assert_eq!((w.span_of(LO), w.guest_of(at + 0x3f_0000)), (None, None), "not opened");
        // (From the first chunk over two edges into the third.)
        assert!(w.open(LO + 8, 2 * CHUNK));
        for a in [LO, LO + CHUNK, LO + CHUNK + 4097, LO + 2 * CHUNK] {
            let s = w.span_of(a).unwrap();
            assert!(s >= at && s < end && s % CHUNK == a % CHUNK && w.guest_of(s) == Some(a));
        }
        assert_eq!(w.span_of(LO + 2 * CHUNK).unwrap() - w.span_of(LO).unwrap(), 2 * CHUNK, "one piece");
        assert_eq!(w.span_of(LO + 3 * CHUNK), None, "the next chunk is not opened");
        assert!(w.takes(LO, 2 * CHUNK) && !w.takes(LO, 3 * CHUNK) && !w.takes(LO, 0));
        // (Neither end is overstepped, nor does an address wrap.)
        assert!(!w.open(HI, 2 * CHUNK) && !w.takes(LO, u64::MAX) && w.span_of(at).is_none() && w.guest_of(end).is_none() && w.guest_of(at - 1).is_none());
    }

    #[test]
    fn a_closed_chunk_keeps_its_places_and_is_never_opened_again() {
        let w = Window::new(LO, HI, &[]).unwrap();
        assert!(w.open(LO, 2 * CHUNK));
        let s = w.span_of(LO + 5);
        w.close(LO);
        assert!(!w.takes(LO, 4096) && !w.takes(LO, 2 * CHUNK) && w.takes(LO + CHUNK, 4096));
        assert!(s.is_some() && w.span_of(LO + 5) == s, "what is still to be written back finds its page");
        assert!(!w.open(LO, 4096) && !w.takes(LO, 4096));
    }

    #[test]
    fn it_lies_where_the_title_has_nothing() {
        let top = (MIRROR_END - 2 * CHUNK, MIRROR_END - CHUNK);
        let low = (MIRROR_END - 10 * CHUNK, MIRROR_END - 9 * CHUNK + 1);
        let w = Window::new(LO, HI, &[low, top]).unwrap();
        assert_eq!(w.borrowed().1, top.0, "right below the upper one");
        let (at, end) = w.borrowed();
        assert!([low, top].iter().all(|&(a, b)| b <= at || a >= end));
        assert!(Window::new(LO, HI, &[(MIRROR_BASE, MIRROR_END)]).is_none(), "nothing free");
        assert!(Window::new(MIRROR_BASE + CHUNK, MIRROR_BASE + 2 * CHUNK, &[]).is_none(), "in the span already");
        assert!(Window::new(MIRROR_END - CHUNK, HI, &[]).is_none(), "partly in the span");
        assert!(Window::new(MIRROR_END, MIRROR_END + (MIRROR_END - MIRROR_BASE) + CHUNK, &[]).is_none(), "larger than the span");
        assert!(Window::new(LO, u64::MAX, &[]).is_none());
    }
}
