//! Forwarded copies (`tune forward_copies`). The title fills its per-view
//! constant blocks (the graphics queue's 0x1008880010 at the courtyard gate:
//! a 4x4 matrix at +0xc0, image descriptors at +0xa00..+0xc00) with a small
//! compute kernel that copies CPU-staged words, `if (i < cb[0]) dst[i] =
//! src[i % cb[1]]` over 32-bit elements (cs 0x1008881200 in 01.007.000).
//! Draws then resolve descriptors and constants from the block, and the
//! command processor waited for the copy to complete on the GPU before each
//! draw that read a freshly copied block (~1 ms each, ~12 ms per frame at the
//! gate: FINDINGS.md 2026-10-14). The copy's result is known when it is
//! recorded (its control block and source are written by the CPU): later
//! reads of the destination by the graphics queue's command processor and
//! its parallel workers (stage preparations and their checks) take these
//! words instead of waiting. The copy itself still runs on the GPU in order.
//! An entry ends when other GPU work or a CP write touches its destination
//! (later in the stream: the words would be stale), when a reader finds a
//! word that is neither the destination's old word (the copy has not run)
//! nor the copied one (it has): the title's CPU rewrote it, or once its
//! batch completed: memory then holds the words, which are compared
//! (`STATS`); a destination whose copy did not land is not forwarded again
//! (unless a few words missed, or its inputs were unchanged: `completed`).

use parking_lot::{Mutex, RwLock};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::shaders::{Prepared, Resolved};

/// What readers take of an entry, fixed when it is made. Shared, so a
/// thread's copy of the entries costs one reference count per entry: the
/// copy is made again at every change (a few hundred a frame), on up to nine
/// threads, and cloning these fields one by one was ~6% of the graphics
/// command processor's time with its workers, 2026-12-21.
struct Fwd {
    base: u64,
    words: Arc<[u32]>,
    /// The destination's words when the copy was recorded.
    old: Arc<[u32]>,
    /// The words of earlier copies into the same destination that the
    /// GPU may not have run yet when this one was recorded (at most
    /// EARLIER_MAX): memory holds one of them until this copy runs, which
    /// is not a sign of the title's rewrite (several copies into one block
    /// are recorded before the GPU runs the first; such reads had dropped
    /// the entry, and later readers waited for the GPU).
    earlier: Arc<[Arc<[u32]>]>,
}

impl Fwd {
    fn bytes(&self) -> u64 {
        4 * self.words.len() as u64
    }
}

/// The words a copy leaves at `base` as the command processor computed them
/// (`fwd`, whose fields it reads as its own).
#[derive(Clone)]
struct Entry {
    id: u64,
    fwd: Arc<Fwd>,
    /// The batch that performs the copy (0 while it is being recorded).
    seq: u64,
    program: u64,
    hash: u64,
    /// What it was computed from: the source's words and the control block.
    from: Inputs,
    /// Diagnostics: how the dispatch bound its destination, the recording
    /// queue, and the home write-backs so far when it was recorded.
    how: &'static str,
    queue: Arc<str>,
    write_backs: u64,
    /// The flip it was recorded at (diagnostics).
    flip: u64,
}

impl Entry {
    /// The entry for words `r` of it alone (under the same id: its batch dates and drops it).
    fn part(&self, r: std::ops::Range<usize>) -> Entry {
        let cut = |w: &Arc<[u32]>| -> Arc<[u32]> { w.get(r.clone()).unwrap_or_default().into() };
        let fwd = Fwd { base: self.base + 4 * r.start as u64, words: cut(&self.words), old: cut(&self.old), earlier: self.earlier.iter().map(cut).collect() };
        Entry { fwd: Arc::new(fwd), ..self.clone() }
    }
}

impl std::ops::Deref for Entry {
    type Target = Fwd;
    fn deref(&self) -> &Fwd {
        &self.fwd
    }
}

/// A copy's inputs as read when it was recorded.
#[derive(Clone)]
pub struct Inputs {
    src: u64,
    stride: u64,
    src_words: Vec<u32>,
    cb: u64,
    count: u64,
    modulus: u64,
}

static ENTRIES: RwLock<Vec<Entry>> = RwLock::new(Vec::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);
static GEN: AtomicU64 = AtomicU64::new(1);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
/// Where the live entries' destinations lie, [SPAN[0], SPAN[1]) (set with
/// every change of `ENTRIES`, under its lock): a read outside it and the
/// thread's held entries overlaps none, and `uncovered` answers without
/// making the thread's copy of the entries again (made again after every
/// change: ~1,400 a flip at the vista, ~3-4% of the graphics command
/// processor's time, 2026-10-28).
static SPAN: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];

/// `SPAN` and `SHARED` for the entries `g` (under the entries' lock, before `GEN` moves).
fn note_span(g: &[Entry]) {
    let v: Arc<Vec<LocalEntry>> = Arc::new(g.iter().map(|e| e.fwd.clone()).collect());
    let (lo, hi) = span_of(&v);
    SPAN[0].store(lo, Ordering::Release);
    SPAN[1].store(hi, Ordering::Release);
    // (The list it replaces is dropped after the lock.)
    let old = SHARED.lock().replace((v, (lo, hi)));
    drop(old);
}
/// At most this many entries live (the oldest goes first): `DS_FORWARD_MAX`, default 256 (64 lost the
/// Outpost Passage's per-view tables: more copies than that between a table's copy and its
/// read, ~11 ms of graphics waits a frame, 2026-12-08). (An
/// evicted entry only costs its readers the wait it spared them.)
fn max_entries() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_FORWARD_MAX").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 1).unwrap_or(256))
}

/// [copies forwarded, entries ended by a later write, entries retired after
/// their batch, words served, stage reads that needed no wait thanks to
/// them, words compared equal after the copy ran, words still as before the
/// copy then (it did not land), copies not forwarded (inputs GPU work still
/// writes, odd formats or sizes), entries ended because a reader found the
/// title had rewritten the destination, words the title rewrote after the
/// copy ran, entries not compared because their destination lies in a
/// video-memory home].
pub static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// A copy kernel's words checked against memory once its batch completed
/// (`DS_FE2_CHECK_COPIES`). Never served to readers.
struct Check {
    id: u64,
    base: u64,
    words: Vec<u32>,
    /// The destination's words when the copy was recorded.
    old: Vec<u32>,
    /// Its batch (0 until submitted).
    seq: u64,
    /// What it checks (a worker's buffer update, or a copy left a dispatch:
    /// `add_check`) and the recording queue (diagnostics).
    what: &'static str,
    queue: Arc<str>,
}

static CHECKS: Mutex<Vec<Check>> = Mutex::new(Vec::new());
static CHECK_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Live checks per 64 KiB page of their destinations, by a hash of the
/// page: a write whose pages all count 0 ends none (no lock taken).
static CHECK_PAGES: [std::sync::atomic::AtomicU32; 1024] = [const { std::sync::atomic::AtomicU32::new(0) }; 1024];

fn check_pages(base: u64, n: u64) -> impl Iterator<Item = &'static std::sync::atomic::AtomicU32> {
    let (first, last) = (base >> 16, (base + n.max(1) - 1) >> 16);
    // At most every slot once (a range over 1024 pages counts them all).
    let pages = (last - first + 1).min(1024);
    (0..pages).map(move |k| &CHECK_PAGES[((first + k).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize])
}

fn check_untrack(c: &Check) {
    for slot in check_pages(c.base, 4 * c.words.len() as u64) {
        slot.fetch_sub(1, Ordering::AcqRel);
    }
}
/// At most this many checks wait for their batches (the oldest goes first).
const MAX_CHECKS: usize = 4096;
/// The workers' buffer updates: [recorded, words, words equal after their
/// batch completed, words still as before (it did not land), words other
/// than both (rewritten since), checks ended by a later write].
pub static CHECK_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Resource indices of a recognized copy kernel.
#[derive(Clone, Copy)]
struct Roles {
    src: usize,
    dst: usize,
    cb: usize,
}

/// The copy kernel's code hash once recognized (0: not yet).
static COPY_HASH: AtomicU64 = AtomicU64::new(0);

/// Recent copy-kernel dispatches of every queue (diagnostics of copies that
/// did not land): (queue, destination, bytes, flip), the newest last.
static RECENT_COPIES: Mutex<std::collections::VecDeque<(Arc<str>, u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// A dispatch of `p` on queue `queue` (`exec`, every queue): a copy
/// kernel's goes into `RECENT_COPIES` with its destination.
/// Whether `code_hash` is the copy kernel's (once a dispatch of it was recognized).
#[inline]
pub fn is_copy_hash(code_hash: u64) -> bool {
    code_hash != 0 && COPY_HASH.load(Ordering::Relaxed) == code_hash
}

pub fn note_dispatch(p: &Prepared, groups: [u32; 3], queue: &str) -> Option<(u64, u64)> {
    let h = COPY_HASH.load(Ordering::Acquire);
    if h == 0 || p.code_hash != h {
        return None;
    }
    let r = roles(p)?;
    let Some(Resolved::Buffer(dst)) = p.found.resources.get(r.dst) else { return None };
    let bytes = (groups[0] as u64 * 64).min(dst.num_records as u64) * 4;
    if super::record_opts::copy_ring() {
        // The ring is diagnostics only: a recorder that finds it busy leaves this copy out of it
        // rather than wait, and the queue's name is this thread's, made once.
        thread_local! {
            static NAME: RefCell<Option<Arc<str>>> = const { RefCell::new(None) };
        }
        if let Some(mut g) = RECENT_COPIES.try_lock() {
            let name = NAME.with(|n| n.borrow_mut().get_or_insert_with(|| Arc::from(queue)).clone());
            let name = if &*name == queue { name } else { Arc::from(queue) };
            if g.len() >= 512 {
                g.pop_front();
            }
            g.push_back((name, dst.base, bytes, super::FRAMES.load(Ordering::Relaxed)));
        }
        return Some((dst.base, bytes));
    }
    let mut g = RECENT_COPIES.lock();
    if g.len() >= 512 {
        g.pop_front();
    }
    g.push_back((Arc::from(queue), dst.base, bytes, super::FRAMES.load(Ordering::Relaxed)));
    Some((dst.base, bytes))
}

/// The recent copies over [a, a+n) (`RECENT_COPIES`), newest first.
fn copies_over(a: u64, n: u64) -> String {
    let g = RECENT_COPIES.lock();
    let v: Vec<String> = g.iter().rev().filter(|c| c.1 < a + n && a < c.1 + c.2).take(8).map(|c| format!("{} {:#x}+{:#x} at flip {}", c.0, c.1, c.2, c.3)).collect();
    if v.is_empty() { "none in the ring".into() } else { v.join("; ") }
}

/// Recognition per program code hash (Some: the copy kernel).
static PROGRAMS: Mutex<Option<HashMap<u64, Option<Roles>>>> = Mutex::new(None);
/// (program hash, destination) pairs whose forwarded words once differed
/// from memory: not forwarded again.
static DISTRUSTED: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);

thread_local! {
    /// The answers of `PROGRAMS` this thread was given.
    static ROLES_HERE: RefCell<super::fx::Map<u64, Option<Roles>>> = RefCell::new(Default::default());
    /// This thread reads guest memory for the graphics queue.
    static HERE: Cell<bool> = const { Cell::new(false) };
    /// This thread's copy of the entries: (generation, the entries'
    /// forwarded words, the span [lo, hi) they lie in).
    static LOCAL: RefCell<(u64, Arc<Vec<LocalEntry>>, (u64, u64))> = RefCell::new((0, Arc::new(Vec::new()), (0, 0)));
}

/// The entries as every thread without a held view sees them, with their span: published at
/// every change (`note_span`), so a reader takes the list without building it or waiting for
/// another thread that does. (Readers had built it on demand once a `GEN` under this lock; the
/// others spun or slept meanwhile, ~2% of the graphics threads' time, 2026-12-21.)
static SHARED: Mutex<Option<Shared>> = Mutex::new(None);
type Shared = (Arc<Vec<LocalEntry>>, (u64, u64));

fn span_of(v: &[LocalEntry]) -> (u64, u64) {
    v.iter().fold((u64::MAX, 0), |(lo, hi), e| (lo.min(e.base), hi.max(e.base + e.bytes())))
}

/// `SHARED`. It is no older than `GEN` was when the caller read it before: each change publishes
/// it before `GEN` moves, and `GEN` only rises.
fn shared_entries() -> (Arc<Vec<LocalEntry>>, (u64, u64)) {
    match &*SHARED.lock() {
        Some((v, span)) => (v.clone(), *span),
        None => (Arc::new(Vec::new()), (u64::MAX, 0)),
    }
}

/// Diagnostics (traced waits): the forwarding state over [a, a+n) as this
/// thread sees it.
pub fn describe(a: u64, n: u64) -> String {
    let here = HERE.with(|h| h.get());
    let global: Vec<String> = ENTRIES.read().iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64).map(|e| format!("{:#x}+{:#x} batch {}", e.base, 4 * e.words.len(), e.seq)).collect();
    let local = if active() { with_local_span(|v, _| v.iter().filter(|e| e.base < a + n && a < e.base + e.bytes()).count()) } else { 0 };
    format!("forwarding here {here}, entries {} (global: {}), this thread's copy {local}", COUNT.load(Ordering::Acquire), if global.is_empty() { "none".to_string() } else { global.join(", ") })
}

/// The graphics command processor's own view while it records past a
/// parallel run (`Exec::past_begin`, `tune forward_held`): the run's workers
/// record earlier commands at the same time, so the copies it forwards meanwhile
/// stay its own (`entries`), and the global entries its writes end are only
/// hidden from it (`hidden`, by id); the stretch's commit publishes both
/// (`hold_commit`), its drop forgets them (`hold_drop`).
#[derive(Default)]
struct Held {
    entries: Vec<Entry>,
    hidden: Vec<u64>,
    /// Bumped at each change (this thread's view is cached by it and GEN).
    version: u64,
}

thread_local! {
    static HELD: RefCell<Option<Held>> = const { RefCell::new(None) };
}

/// Whether this thread records with a held view (`hold_begin`).
pub fn held() -> bool {
    HELD.with(|h| h.borrow().is_some())
}

/// A held stretch begins on this thread (the graphics CP past a run).
pub fn hold_begin() {
    HELD.with(|h| *h.borrow_mut() = Some(Held::default()));
}

/// The held stretch is committed: its entries become global (submitted with
/// its batches next, `submitted`) and the global entries its writes ended go.
pub fn hold_commit() {
    if let Some(held) = HELD.with(|h| h.borrow_mut().take()) {
        publish(held);
    }
}

/// A held stretch's entries become global and the global entries its
/// writes ended go (`hold_commit`).
fn publish(held: Held) {
    if held.entries.is_empty() && held.hidden.is_empty() {
        return;
    }
    let mut g = ENTRIES.write();
    g.retain(|e| !held.hidden.contains(&e.id));
    for e in held.entries {
        let end = e.base + 4 * e.words.len() as u64;
        g.retain(|x| !(x.base < end && e.base < x.base + 4 * x.words.len() as u64));
        if g.len() >= max_entries() {
            g.remove(0);
        }
        g.push(e);
        HELD_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    COUNT.store(g.len(), Ordering::Release);
    note_span(&g);
    GEN.fetch_add(1, Ordering::AcqRel);
}

/// The held stretch is dropped (recorded again from where it began): what it
/// forwarded is forgotten, the global entries are as they were.
pub fn hold_drop() {
    if let Some(held) = HELD.with(|h| h.borrow_mut().take()) {
        HELD_STATS[2].fetch_add(held.entries.len() as u64, Ordering::Relaxed);
    }
}

/// [copies forwarded in held stretches, published at their commit, dropped].
pub static HELD_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The calling thread records for the graphics queue (its command processor
/// or one of its parallel workers): its reads may take forwarded words.
/// `DS_FORWARD_COMPUTE` (default 1; 0 turns it off): the compute queues' command processors and workers read forwarded
/// words too (entries are global and every queue's GPU writes end them; a forwarded word is
/// what memory holds once the copy's batch completed, which they otherwise waited for: the
/// per-view tables at the Outpost Passage, ~70 ms of compute-queue waits a frame, 2026-12-08).
pub fn compute_reads() -> bool {
    compute_level() >= 1
}

/// `DS_FORWARD_COMPUTE=2`: the compute queues' command processors also forward their own copy
/// kernels' results (entries made there; every queue's writes end them alike).
pub fn compute_makes() -> bool {
    compute_level() >= 2
}

fn compute_level() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var("DS_FORWARD_COMPUTE").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

pub fn enable_here() {
    HERE.with(|h| h.set(true));
}

/// Whether reads on this thread may take forwarded words now (cheap).
#[inline]
pub fn active() -> bool {
    (COUNT.load(Ordering::Acquire) != 0 || HELD.with(|h| h.borrow().as_ref().is_some_and(|x| !x.entries.is_empty()))) && HERE.with(|h| h.get())
}

type LocalEntry = Arc<Fwd>;

/// Earlier copies' words an entry keeps (`Entry::earlier`).
const EARLIER_MAX: usize = 8;

/// Entries a write ended (`written`): destination, words, and their words
/// with their own earlier ones, for the next copy into that destination
/// (`add`).
static RECENT: Mutex<Vec<(u64, usize, Arc<[Arc<[u32]>]>)>> = Mutex::new(Vec::new());
const RECENT_MAX: usize = 16;

/// Whether guest memory's word `mem` at word `k` of an entry is one it can
/// hold before the entry's copy runs: the old word or an earlier copy's.
#[inline]
fn before_copy(old: &[u32], earlier: &[Arc<[u32]>], k: usize, mem: u32) -> bool {
    old.get(k) == Some(&mem) || earlier.iter().any(|e| e.get(k) == Some(&mem))
}

/// This thread's copy of the entries with the span they lie in (a read
/// outside it overlaps none: the entries are destinations within the
/// per-view block).
fn with_local_span<R>(f: impl FnOnce(&[LocalEntry], (u64, u64)) -> R) -> R {
    // A held view's own generation is mixed in (its entries and hidden ones).
    let held_gen = HELD.with(|h| h.borrow().as_ref().map_or(0, |x| x.version.wrapping_add(1) << 40));
    let generation = GEN.load(Ordering::Acquire) ^ held_gen;
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.0 != generation {
            let own: Option<Vec<LocalEntry>> = HELD.with(|h| {
                h.borrow().as_ref().map(|x| {
                    let g = ENTRIES.read();
                    x.entries
                        .iter()
                        .chain(g.iter().filter(|e| !x.hidden.contains(&e.id) && !x.entries.iter().any(|p| p.base < e.base + 4 * e.words.len() as u64 && e.base < p.base + 4 * p.words.len() as u64)))
                        .map(|e| e.fwd.clone())
                        .collect()
                })
            });
            (l.1, l.2) = match own {
                Some(v) => {
                    let span = span_of(&v);
                    (Arc::new(v), span)
                }
                None => shared_entries(),
            };
            l.0 = generation;
        }
        f(&l.1, l.2)
    })
}

/// The entry at `base` is stale: a reader found a destination word that is
/// neither the old nor the copied one (the title's CPU rewrote it).
fn drop_stale(base: u64) {
    let in_held = HELD.with(|h| {
        let mut h = h.borrow_mut();
        let Some(x) = h.as_mut() else { return false };
        let before = x.entries.len();
        x.entries.retain(|e| e.base != base);
        if x.entries.len() != before {
            x.version += 1;
            true
        } else {
            false
        }
    });
    if in_held {
        STATS[8].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut g = ENTRIES.write();
    let before = g.len();
    if trace_on(base, 4) {
        trace_life(format_args!("entry at {base:#x} dropped as stale (a word neither old nor copied)"));
    }
    g.retain(|e| e.base != base);
    if g.len() != before {
        STATS[8].fetch_add(1, Ordering::Relaxed);
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// A shader-input reader's memo of this thread's forwarding over one preparation
/// (`tune::fast_read`): the span its entries lie in, [lo, hi) (empty: forwarding is not
/// active here), as of generation `generation`. A read outside it takes guest memory's
/// words as they are, which is what `overlay` and `word_or` answer then: their copy of the
/// entries is made again only when `GEN` or this thread's held view moves, and within one
/// preparation the held view moves only when they end a stale entry (`drop_stale`), after
/// which the memo is taken again. (Recording, which adds and ends entries otherwise, does
/// not run while a reader lives. `DS_FAST_READ=2` checks every answer the memo gives.)
#[derive(Clone, Copy)]
pub struct Memo {
    generation: u64,
    lo: u64,
    hi: u64,
}

impl Memo {
    /// Taken at the first read (`GEN` starts at 1).
    pub const fn new() -> Memo {
        Memo { generation: 0, lo: 0, hi: 0 }
    }

    /// Whether [addr, end) lies outside every entry as of the memo, and the memo holds.
    #[inline(always)]
    fn misses(&self, addr: u64, end: u64) -> bool {
        (end <= self.lo || self.hi <= addr) && GEN.load(Ordering::Acquire) == self.generation
    }

    /// Whether no copy recorded and not yet run writes into [lo, hi) now (the memo taken again
    /// when it is an older one).
    pub fn clear_of(&mut self, lo: u64, hi: u64) -> bool {
        if GEN.load(Ordering::Acquire) != self.generation {
            self.take();
        }
        self.misses(lo, hi)
    }

    /// Taken again (the generation read first: a change meanwhile leaves it behind, and
    /// the next read takes the full path).
    #[inline(never)]
    fn take(&mut self) {
        let generation = GEN.load(Ordering::Acquire);
        let (lo, hi) = if active() { with_local_span(|_, span| span) } else { (u64::MAX, 0) };
        *self = Memo { generation, lo, hi };
    }
}

/// [memo answers checked against the full path (`DS_FAST_READ=2`), of them differing].
pub static MEMO_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `overlay` with a reader's memo (`Memo`).
#[inline]
pub fn overlay_memo(m: &mut Memo, addr: u64, out: &mut [u32]) {
    let end = addr + 4 * out.len() as u64;
    if m.misses(addr, end) {
        if super::tune::fast_read() >= 2 {
            check_memo(m, addr, out);
        }
        return;
    }
    overlay(addr, out);
    m.take();
}

/// `word_or` with a reader's memo (`Memo`).
#[inline]
pub fn word_or_memo(m: &mut Memo, addr: u64, mem: u32) -> u32 {
    if m.misses(addr, addr + 4) {
        if super::tune::fast_read() >= 2 {
            check_memo(m, addr, &mut [mem]);
        }
        return mem;
    }
    let w = word_or(addr, mem);
    m.take();
    w
}

/// `DS_FAST_READ=2`: the full path's answer where the memo left `out` as read.
#[cold]
fn check_memo(m: &Memo, addr: u64, out: &mut [u32]) {
    let mut full = out.to_vec();
    overlay(addr, &mut full);
    MEMO_STATS[0].fetch_add(1, Ordering::Relaxed);
    // (A change meanwhile may differ rightly: counted only while the memo still holds.)
    if full != out && GEN.load(Ordering::Acquire) == m.generation {
        if MEMO_STATS[1].fetch_add(1, Ordering::Relaxed) < 20 {
            crate::info!("forward memo: a read at {addr:#x} ({} words) outside the memo's span {:#x}..{:#x} takes forwarded words", out.len(), m.lo, m.hi);
        }
    }
}

/// The word a reader takes at `addr` (4-byte aligned) given `mem`, what
/// guest memory holds there: the copied word while memory still holds the
/// destination's old word (the copy has not run) or that word itself.
#[inline]
pub fn word_or(addr: u64, mem: u32) -> u32 {
    if !active() {
        return mem;
    }
    let hit = with_local_span(|v, (lo, hi)| {
        if addr < lo || hi <= addr {
            return None;
        }
        v.iter().find(|e| e.base <= addr && addr < e.base + e.bytes()).map(|e| {
            let k = ((addr - e.base) / 4) as usize;
            (e.base, e.words[k], before_copy(&e.old, &e.earlier, k, mem))
        })
    });
    match hit {
        Some((_, w, known)) if mem == w || known => {
            STATS[3].fetch_add(1, Ordering::Relaxed);
            w
        }
        Some((base, ..)) => {
            drop_stale(base);
            mem
        }
        None => mem,
    }
}

/// Replaces the words of `out` (read at `addr` from guest memory) that
/// entries cover, entry by entry: all of an entry's words in range, or none
/// when one of them shows the title rewrote the destination (the entry ends).
pub fn overlay(addr: u64, out: &mut [u32]) {
    if !active() {
        return;
    }
    let end = addr + 4 * out.len() as u64;
    let mut stale = Vec::new();
    let n = with_local_span(|v, (lo, hi)| {
        if end <= lo || hi <= addr {
            return 0;
        }
        let mut n = 0u64;
        for e in v {
            let (lo, hi) = (addr.max(e.base), end.min(e.base + e.bytes()));
            if lo >= hi {
                continue;
            }
            let ok = (lo..hi).step_by(4).all(|a| {
                let (i, k) = (((a - addr) / 4) as usize, ((a - e.base) / 4) as usize);
                out[i] == e.words[k] || before_copy(&e.old, &e.earlier, k, out[i])
            });
            if !ok {
                stale.push(e.base);
                continue;
            }
            for a in (lo..hi).step_by(4) {
                out[((a - addr) / 4) as usize] = e.words[((a - e.base) / 4) as usize];
                n += 1;
            }
        }
        n
    });
    for base in stale {
        drop_stale(base);
    }
    if n > 0 {
        STATS[3].fetch_add(n, Ordering::Relaxed);
    }
}

/// `reads` without the parts entries cover (the reader took the forwarded
/// words there, so GPU work writing them need not complete first). None:
/// nothing covered (use `reads` as they are).
pub fn uncovered(reads: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    if !active() {
        return None;
    }
    // Reads outside every entry need not make this thread's copy. (A span
    // read while it changes can only miss a cover: the reads are then
    // waited for as without forwarding.)
    let (lo, hi) = (SPAN[0].load(Ordering::Acquire), SPAN[1].load(Ordering::Acquire));
    let held = HELD.with(|h| h.borrow().as_ref().is_some_and(|x| x.entries.iter().any(|e| reads.iter().any(|&(a, n)| e.base < a + n && a < e.base + 4 * e.words.len() as u64))));
    if !held && !reads.iter().any(|&(a, n)| a < hi && lo < a + n) {
        return None;
    }
    with_local_span(|v, (lo, hi)| {
        if !reads.iter().any(|&(a, n)| a < hi && lo < a + n && v.iter().any(|e| e.base < a + n && a < e.base + e.bytes())) {
            return None;
        }
        let mut out = Vec::with_capacity(reads.len());
        let mut covered = 0u64;
        // The entries over one read, clipped to it (one buffer for all: this
        // allocated a vector per read and entry, ~1.6% of the graphics
        // command processor's time at the vista, 2026-10-28).
        let mut over: Vec<(u64, u64)> = Vec::new();
        for &(a, n) in reads {
            let end = a + n;
            over.clear();
            over.extend(v.iter().filter(|e| e.base < end && a < e.base + e.bytes()).map(|e| (e.base.max(a), (e.base + e.bytes()).min(end))));
            if over.is_empty() {
                out.push((a, n));
                continue;
            }
            // Pieces of [a, end) outside every entry, in order.
            over.sort_unstable();
            let (mut at, before) = (a, out.len());
            for &(s, e) in &over {
                if s > at {
                    out.push((at, s - at));
                }
                at = at.max(e);
            }
            if at < end {
                out.push((at, end - at));
            }
            if out.len() == before {
                covered += 1;
            }
        }
        STATS[4].fetch_add(covered, Ordering::Relaxed);
        Some(out)
    })
}

/// Cache validation compares the preparation's coalesced read ranges. If
/// forwarding overlaps one, a fresh reader could encounter a stale entry
/// after consuming an earlier word of it. Leave that ordering to the reader.
#[cfg(gpu_metal)]
pub(super) fn validate_unforwarded(reads: &[(u64, u64)], validate: impl FnOnce() -> bool) -> bool {
    if reads.is_empty() {
        return validate();
    }
    let before = GEN.load(Ordering::Acquire);
    uncovered(reads).is_none() && validate() && GEN.load(Ordering::Acquire) == before
}

/// What is known of a program whose bound buffer covers structures a command processor wrote
/// (`claimed`): the times it was found to have left them alone, or that it did write one.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Claim {
    Harmless(u32),
    Writes,
}

impl Claim {
    /// Times a program must have left such structures alone before they outlive its writes.
    const LEARN: u32 = 16;
    fn trusted(self) -> bool {
        matches!(self, Claim::Harmless(n) if n >= Self::LEARN)
    }
    /// After a look at a structure once the program ran: its words the same, or not.
    fn seen(self, same: bool) -> Claim {
        match (self, same) {
            (Claim::Harmless(n), true) => Claim::Harmless(n.saturating_add(1)),
            _ => Claim::Writes,
        }
    }
}

/// A structure looked at once the batch `seq` (0: not submitted yet), in which `program` ran with
/// a buffer over it, has completed.
struct Trial {
    id: u64,
    seq: u64,
    base: u64,
    words: Arc<[u32]>,
    program: u64,
    /// Another program's buffer covered it since: a difference says nothing about this one.
    mixed: bool,
}

static CLAIMS: Mutex<Option<HashMap<u64, Claim>>> = Mutex::new(None);
static TRIALS: Mutex<Vec<Trial>> = Mutex::new(Vec::new());
static TRIAL_COUNT: AtomicUsize = AtomicUsize::new(0);
const MAX_TRIALS: usize = 256;
/// [structures kept past a program's buffer, looked at: the same, different, different but not
/// this program's doing for sure].
static CLAIM_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether a buffer [a, a + n) bound for writing is so much larger than a structure inside it that
/// it says little about a write to it: a ray tracing build binds its whole scratch memory, with
/// the structures its programs are steered by in it.
fn covers_loosely(base: u64, bytes: u64, a: u64, n: u64) -> bool {
    a <= base && base + bytes <= a.saturating_add(n) && n >= 16 * bytes
}

/// `written` for the buffers a program binds for writing, [a, a + n) being all it could reach
/// (`tune forward_claims`). A command processor's structures inside a much larger buffer stay
/// forwarded once the program was found to leave them alone `Claim::LEARN` times; they are looked
/// at again after every such batch, and the first difference ends that for the program. Returns
/// the ids to date with the batch (`submitted`).
#[track_caller]
pub fn claimed(program: u64, a: u64, n: u64) -> Vec<u64> {
    let mut ids = Vec::new();
    if program == 0 {
        written(a, n);
        return ids;
    }
    if super::tune::forward_claims() && COUNT.load(Ordering::Acquire) != 0 {
        let fits = |e: &Entry| e.program == 0 && covers_loosely(e.base, 4 * e.words.len() as u64, a, n);
        let mut over: Vec<(u64, u64, Arc<[u32]>)> = Vec::new();
        HELD.with(|h| {
            let h = h.borrow();
            let hidden: &[u64] = h.as_ref().map_or(&[], |x| &x.hidden);
            over.extend(ENTRIES.read().iter().filter(|e| fits(e) && !hidden.contains(&e.id)).map(|e| (e.id, e.base, e.words.clone())));
            if let Some(x) = h.as_ref() {
                over.extend(x.entries.iter().filter(|e| fits(e)).map(|e| (e.id, e.base, e.words.clone())));
            }
        });
        if !over.is_empty() {
            let state = *CLAIMS.lock().get_or_insert_with(HashMap::new).entry(program).or_insert(Claim::Harmless(0));
            if state != Claim::Writes {
                let mut t = TRIALS.lock();
                for (_, base, words) in &over {
                    for x in t.iter_mut().filter(|x| x.base == *base) {
                        x.mixed = true;
                    }
                    if t.len() < MAX_TRIALS {
                        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                        t.push(Trial { id, seq: 0, base: *base, words: words.clone(), program, mixed: false });
                        ids.push(id);
                    }
                }
                TRIAL_COUNT.store(t.len(), Ordering::Release);
            }
            if state.trusted() {
                // (Retired with the program's batch, not with the write's: until then the
                // program's buffer has their readers wait.)
                let keep: Vec<u64> = over.iter().map(|x| x.0).collect();
                if !held() {
                    for e in ENTRIES.write().iter_mut().filter(|e| keep.contains(&e.id)) {
                        e.seq = 0;
                    }
                }
                CLAIM_STATS[0].fetch_add(keep.len() as u64, Ordering::Relaxed);
                written_but(a, n, &keep);
                ids.extend(keep);
                return ids;
            }
        }
    }
    written_but(a, n, &[]);
    ids
}

/// Looks at the structures whose programs' batches up to `done` completed (`claimed`).
fn complete_trials(done: u64) {
    let due: Vec<Trial> = {
        let mut t = TRIALS.lock();
        let (due, keep) = std::mem::take(&mut *t).into_iter().partition(|x| x.seq != 0 && x.seq <= done);
        *t = keep;
        TRIAL_COUNT.store(t.len(), Ordering::Release);
        due
    };
    for x in due {
        if !super::cp::guest_readable(x.base, 4 * x.words.len() as u64) {
            continue;
        }
        // SAFETY: readable just now; a race with a writer shows as a difference.
        let same = x.words.iter().enumerate().all(|(k, &w)| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((x.base + 4 * k as u64)) as u64) as *const u32) } == w);
        if !same && x.mixed {
            CLAIM_STATS[3].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        CLAIM_STATS[1 + !same as usize].fetch_add(1, Ordering::Relaxed);
        let mut g = CLAIMS.lock();
        let c = g.get_or_insert_with(HashMap::new).entry(x.program).or_insert(Claim::Harmless(0));
        let was = *c;
        *c = was.seen(same);
        if c.trusted() != was.trusted() {
            crate::info!(
                "gpu: program {:#x}, whose buffer covers structures the command processor wrote: {}",
                x.program,
                if same { "left them alone so far; their readers no longer wait for it" } else { "wrote one; their readers wait for it again" }
            );
        }
    }
}

/// The words of a block of `len` at `base` before and after those a write of [a, a + n) touches.
fn words_beside(base: u64, len: usize, a: u64, n: u64) -> [Option<std::ops::Range<usize>>; 2] {
    let first = (a.saturating_sub(base) / 4).min(len as u64) as usize;
    let end = (a.saturating_add(n).saturating_sub(base).div_ceil(4)).min(len as u64) as usize;
    [(first > 0).then_some(0..first), (end < len).then_some(end..len)]
}

/// GPU work or a CP write recorded later in the stream writes [a, a + n):
/// entries it overlaps end.
#[track_caller]
pub fn written(a: u64, n: u64) {
    // (Words written over a structure being looked at: its look is off.)
    if n != 0 && TRIAL_COUNT.load(Ordering::Acquire) != 0 {
        let mut t = TRIALS.lock();
        t.retain(|x| !(x.base < a.saturating_add(n) && a < x.base + 4 * x.words.len() as u64));
        TRIAL_COUNT.store(t.len(), Ordering::Release);
    }
    written_but(a, n, &[]);
}

/// A command processor's write of [a, a + n) that `record` records: what was forwarded there ends
/// first, so that an entry `record` makes for its own words stays. (Told of the write afterwards,
/// it ended that one too, a few microseconds old: no memory copy's words ever reached a reader.
/// GTA VI's recorder waited so for two copies a frame, some 7 ms on the boat, 2027-01-01.)
#[track_caller]
pub fn rewrite(a: u64, n: u64, record: impl FnOnce() -> bool) -> bool {
    written(a, n);
    record()
}

/// `written`, the entries `spare` left as they are.
#[track_caller]
fn written_but(a: u64, n: u64, spare: &[u64]) {
    if n != 0 && CHECK_COUNT.load(Ordering::Acquire) != 0 && (n > 1024 << 16 || check_pages(a, n).any(|slot| slot.load(Ordering::Acquire) != 0)) {
        let mut g = CHECKS.lock();
        let before = g.len();
        g.retain(|c| {
            let keep = !(c.base < a + n && a < c.base + 4 * c.words.len() as u64);
            if !keep {
                check_untrack(c);
            }
            keep
        });
        CHECK_STATS[5].fetch_add((before - g.len()) as u64, Ordering::Relaxed);
        CHECK_COUNT.store(g.len(), Ordering::Release);
    }
    if n == 0 {
        return;
    }
    // A held view: its own entries end; global ones are hidden from it.
    let handled = HELD.with(|h| {
        let mut h = h.borrow_mut();
        let Some(x) = h.as_mut() else { return false };
        let hit = |b: u64, len: usize| b < a + n && a < b + 4 * len as u64;
        let before = x.entries.len();
        x.entries.retain(|e| !hit(e.base, e.words.len()) || spare.contains(&e.id));
        let mut changed = x.entries.len() != before;
        if COUNT.load(Ordering::Acquire) != 0 {
            for e in ENTRIES.read().iter().filter(|e| hit(e.base, e.words.len()) && !spare.contains(&e.id)) {
                if !x.hidden.contains(&e.id) {
                    x.hidden.push(e.id);
                    changed = true;
                }
            }
        }
        if changed {
            x.version += 1;
            STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        true
    });
    if handled || COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    // (Most writes end no entry: looked for under the read lock first. Every written range of
    // every recording thread took the write lock and walked the entries, ~2% of the graphics
    // workers' busy samples at Castlewall, 2026-11-16 night; an entry added meanwhile is one
    // the write lock would have seen only by the same race.)
    if super::tune::lane() && !ENTRIES.read().iter().any(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64 && !spare.contains(&e.id)) {
        return;
    }
    let mut g = ENTRIES.write();
    let before = g.len();
    if trace_on(a, n) {
        for e in g.iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64) {
            trace_end(e.base, 4 * e.words.len() as u64, e.seq, a, n);
        }
    }
    if super::tune::forward_earlier() {
        // The next copy into the same destination takes them as words memory
        // may hold before it runs (usually this write is that copy's own).
        let mut r = RECENT.lock();
        for e in g.iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64 && !spare.contains(&e.id)) {
            r.retain(|x| x.0 != e.base);
            let mut v: Vec<Arc<[u32]>> = e.earlier.iter().cloned().collect();
            v.push(e.words.clone());
            if v.len() > EARLIER_MAX {
                v.drain(..v.len() - EARLIER_MAX);
            }
            r.push((e.base, e.words.len(), v.into()));
            if r.len() > RECENT_MAX {
                r.remove(0);
            }
        }
    }
    // (What a later write leaves of a command processor's structure stays: the programs of a ray
    // tracing build take its first words as their own and find their buffers through the others.)
    let mut left: Vec<Entry> = Vec::new();
    let mut ended = 0u64;
    g.retain(|e| {
        let keep = !(e.base < a + n && a < e.base + 4 * e.words.len() as u64) || spare.contains(&e.id);
        if !keep {
            ended += 1;
            if e.program == 0 {
                left.extend(words_beside(e.base, e.words.len(), a, n).into_iter().flatten().map(|r| e.part(r)));
            }
        }
        keep
    });
    g.append(&mut left);
    g.truncate(max_entries().max(before));
    if ended > 0 {
        STATS[1].fetch_add(ended, Ordering::Relaxed);
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// `DS_TRACE_FORWARD` (a destination range) from `DS_TRACE_NOTE_FROM` (a
/// flip) on: whether a write over [a, a+n) is traced.
fn trace_on(a: u64, n: u64) -> bool {
    static AT: std::sync::OnceLock<(u64, u64, u64)> = std::sync::OnceLock::new();
    let (lo, hi, from) = *AT.get_or_init(|| {
        let v = std::env::var("DS_TRACE_FORWARD").unwrap_or_default();
        let num = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        let (lo, hi) = match v.split_once('-') {
            Some((x, y)) => (num(x).unwrap_or(0), num(y).unwrap_or(0)),
            None => num(&v).map_or((0, 0), |x| (x, x + 1)),
        };
        let from = std::env::var("DS_TRACE_NOTE_FROM").ok();
        (lo, hi, if from.as_deref() == Some("sync") { u64::MAX } else { from.and_then(|v| v.parse().ok()).unwrap_or(0) })
    });
    // `DS_TRACE_NOTE_FROM=sync`: while `tune trace_sync` traces waits.
    let now = if from == u64::MAX { super::tune::get_trace_sync() } else { super::FRAMES.load(Ordering::Relaxed) >= from };
    lo != 0 && a < hi && lo < a.saturating_add(n) && now
}

/// An entry a later write ended (`trace_on`), with the caller of `written`
/// (who wrote).
#[track_caller]
fn trace_end(base: u64, bytes: u64, seq: u64, a: u64, n: u64) {
    let l = std::panic::Location::caller();
    trace_life(format_args!("entry {base:#x}+{bytes:#x} (batch {seq}) ended by a write of {a:#x}+{n:#x} (at {}:{})", l.file(), l.line()));
}

/// The first 300 traced entry events (`trace_on`), with the thread and flip.
fn trace_life(what: std::fmt::Arguments) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 300 {
        crate::info!("forward: {what} (flip {})", super::FRAMES.load(Ordering::Relaxed));
    }
}

/// The copy kernel's roles, if the program is it (cached by code hash).
/// `p` is the copy kernel (profiling: its dispatch steps apart).
pub fn is_copy_kernel(p: &Prepared) -> bool {
    roles(p).is_some()
}

fn roles(p: &Prepared) -> Option<Roles> {
    let insts = &p.found.insts;
    let key = p.code_hash;
    // (Asked for every dispatch, up to three times: some 3,000 a frame in GTA VI. What a program is
    // never changes, so each thread keeps the answers it was given and takes no lock again.)
    if let Some(r) = ROLES_HERE.with(|m| m.borrow().get(&key).copied()) {
        return r;
    }
    let known = PROGRAMS.lock().get_or_insert_with(HashMap::new).get(&key).copied();
    if let Some(r) = known {
        ROLES_HERE.with(|m| m.borrow_mut().insert(key, r));
        return r;
    }
    let r = recognize(insts, &p.found.tr.plan);
    if r.is_some() {
        COPY_HASH.store(key, Ordering::Release);
        crate::info!("gpu: cs {:#x} (code hash {key:#018x}) is a guarded modulo copy: its results are forwarded to later reads (`tune forward_copies`)", p.addr);
    }
    PROGRAMS.lock().get_or_insert_with(HashMap::new).insert(key, r);
    r
}

/// `if (i < cb[0]) dst[i] = src[i % cb[1]]`, as the title's compiler emits
/// it for 64-lane groups (the unsigned remainder through a reciprocal),
/// with nothing else touching memory.
fn recognize(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Option<Roles> {
    const SEQUENCE: [&str; 26] = [
        "v_lshl_add_u32",
        "s_buffer_load_dword",
        "v_cmpx_gt_u32",
        "s_cbranch_execz",
        "s_buffer_load_dword",
        "v_cvt_f32_u32",
        "s_sub_i32",
        "v_rcp_iflag_f32",
        "v_mul_f32",
        "v_cvt_u32_f32",
        "v_readfirstlane_b32",
        "s_mul_i32",
        "s_mul_hi_u32",
        "v_add_u32",
        "v_mul_hi_u32",
        "v_mul_lo_u32",
        "v_sub_u32",
        "v_cmp_le_u32",
        "v_subrev_u32",
        "v_cndmask_b32",
        "v_cmp_le_u32",
        "v_subrev_u32",
        "v_cndmask_b32",
        "buffer_load_format_x",
        "buffer_store_format_x",
        "s_endpgm",
    ];
    let body: Vec<&rdna::Inst> = insts.iter().filter(|i| !matches!(i.name(), Some("s_inst_prefetch" | "s_waitcnt" | "s_nop"))).collect();
    if body.len() != SEQUENCE.len() || body.iter().zip(SEQUENCE).any(|(i, s)| i.name() != Some(s)) {
        return None;
    }
    // The control block's two words at offsets 0 and 4 of one descriptor.
    let (l0, l1) = (body[1], body[4]);
    if l0.smem_sbase() != l1.smem_sbase() || l0.smem_offset() != 0 || l1.smem_offset() != 4 {
        return None;
    }
    let cb = plan.inst_res.get(&l0.pc)?.0;
    let src = plan.inst_res.get(&body[23].pc)?.0;
    let dst = plan.inst_res.get(&body[24].pc)?.0;
    (cb != src && cb != dst && src != dst && plan.resources.get(dst)?.written && !plan.resources.get(src)?.written).then_some(Roles { src, dst, cb })
}

/// Formats a copy moves unchanged: 32_UINT, 32_SINT, 32_FLOAT.
fn plain32(format: u8) -> bool {
    matches!(format, 20..=22)
}

/// Reads guest words [a, a + 4 * out.len()) (4-byte aligned, readable) as
/// the title may be writing them: volatile loads of 16 bytes where they fit
/// (each 4-byte word whole, as a word-at-a-time read would see it), the
/// rest a word at a time.
unsafe fn read_words(a: u64, out: &mut [u32]) {
    let mut k = 0usize;
    // (To a 16-byte boundary first: aligned vector loads.)
    while k < out.len() && (a + 4 * k as u64) % 16 != 0 {
        out[k] = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * k as u64)) as u64) as *const u32) };
        k += 1;
    }
    while k + 4 <= out.len() {
        let q = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * k as u64)) as u64) as *const [u32; 4]) };
        out[k..k + 4].copy_from_slice(&q);
        k += 4;
    }
    while k < out.len() {
        out[k] = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * k as u64)) as u64) as *const u32) };
        k += 1;
    }
}

/// The words a dispatch of `p` with `groups` (64-lane groups along X) will
/// leave at its destination, when `p` is the copy kernel and its control
/// block and source can be read now (`busy`: GPU work or a deferred CP write
/// still writes one of those ranges). (destination base, words).
pub fn compute(p: &Prepared, groups: [u32; 3], local: [u32; 3], busy: impl Fn(&[(u64, u64)]) -> bool) -> Option<(u64, Vec<u32>, Inputs)> {
    let r = roles(p)?;
    let buf = |i: usize| match p.found.resources.get(i) {
        Some(Resolved::Buffer(v)) => Some(*v),
        _ => None,
    };
    let (src, dst, cb) = (buf(r.src)?, buf(r.dst)?, buf(r.cb)?);
    if DISTRUSTED.lock().as_ref().is_some_and(|d| d.contains(&(p.code_hash, dst.base))) {
        return None;
    }
    let refuse = || {
        STATS[7].fetch_add(1, Ordering::Relaxed);
        None
    };
    if local != [64, 1, 1] || groups[1] != 1 || groups[2] != 1 || !plain32(src.format) || !plain32(dst.format) || dst.stride != 4 || src.stride < 4 || src.add_tid || dst.add_tid {
        return refuse();
    }
    if !super::cp::guest_readable(cb.base, 8) {
        return refuse();
    }
    let n = unsafe { std::ptr::read_volatile(::platform::guestspace::host(cb.base as u64) as *const u32) } as u64;
    let m = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((cb.base + 4)) as u64) as *const u32) } as u64;
    let count = n.min(groups[0] as u64 * 64).min(dst.num_records as u64);
    let in_src = m.min(src.num_records as u64);
    if m == 0 || count == 0 || count > 1 << 16 || in_src > 1 << 16 {
        return refuse();
    }
    let src_bytes = (in_src - 1) * src.stride as u64 + 4;
    let inputs = [(cb.base, 8), (src.base, src_bytes)];
    if busy(&inputs) || super::homes::any_stale(&inputs) || !super::cp::guest_readable(src.base, src_bytes) {
        trace_refusal(dst.base, 4 * count, &inputs, &busy);
        return refuse();
    }
    let src_words: Vec<u32> = if src.stride == 4 {
        let mut v = vec![0u32; in_src as usize];
        unsafe { read_words(src.base, &mut v) };
        v
    } else {
        (0..in_src).map(|j| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((src.base + j * src.stride as u64)) as u64) as *const u32) }).collect()
    };
    // dst[i] = src[i % m], zero past the source's records: the source's
    // words a period at a time (a division per word was most of this).
    let mut words: Vec<u32> = Vec::with_capacity(count as usize);
    while (words.len() as u64) < count {
        let k = (count - words.len() as u64).min(m) as usize;
        let have = k.min(src_words.len());
        words.extend_from_slice(&src_words[..have]);
        words.resize(words.len() + (k - have), 0);
    }
    Some((dst.base, words, Inputs { src: src.base, stride: src.stride as u64, src_words, cb: cb.base, count: n, modulus: m }))
}

/// `DS_TRACE_FORWARD=<hex address>[-<hex end>]`: the first 60 copies into
/// the range that could not be forwarded, with which input was still
/// written (diagnosis: what a reader of the copy then waits for).
fn trace_refusal(dst: u64, bytes: u64, inputs: &[(u64, u64); 2], busy: &impl Fn(&[(u64, u64)]) -> bool) {
    static AT: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let (lo, hi) = *AT.get_or_init(|| {
        let v = std::env::var("DS_TRACE_FORWARD").unwrap_or_default();
        let num = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        match v.split_once('-') {
            Some((a, b)) => (num(a).unwrap_or(0), num(b).unwrap_or(0)),
            None => num(&v).map_or((0, 0), |x| (x, x + 1)),
        }
    });
    if lo == 0 || dst >= hi || dst + bytes <= lo {
        return;
    }
    // From `DS_TRACE_NOTE_FROM` (a flip) on, as the write-note trace.
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if super::FRAMES.load(Ordering::Relaxed) < *FROM.get_or_init(|| std::env::var("DS_TRACE_NOTE_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 60 {
        return;
    }
    let what = |r: (u64, u64)| {
        let mut v = Vec::new();
        if busy(&[r]) {
            v.push("written by GPU work or a CP write not done");
        }
        if super::homes::any_stale(&[r]) {
            v.push("a home's newer data");
        }
        if v.is_empty() { "free".to_string() } else { v.join(", ") }
    };
    crate::info!(
        "forward: copy into {dst:#x}+{bytes:#x} not forwarded: counts {:#x}+8 {}, source {:#x}+{:#x} {} (flip {})",
        inputs[0].0,
        what(inputs[0]),
        inputs[1].0,
        inputs[1].1,
        what(inputs[1]),
        super::FRAMES.load(Ordering::Relaxed)
    );
}

/// Starts forwarding `words` at `base` (written by the dispatch of `program`
/// just recorded, after its own writes were noted); returns the entry's id.
/// Copies forwarded by the engine allocator owning their destination's MiB
/// (`engine::owner`; 0: none known), with their words (status line): which
/// allocations hold the per-view blocks (front end 4's targets).
static BY_OWNER: [[AtomicU64; 2]; 256] = [const { [const { AtomicU64::new(0) }; 2] }; 256];

pub fn add(base: u64, words: Vec<u32>, program: u64, hash: u64, from: Inputs, how: &'static str, queue: &str) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let o = &BY_OWNER[crate::engine::owner(base) as usize];
    o[0].fetch_add(1, Ordering::Relaxed);
    o[1].fetch_add(words.len() as u64, Ordering::Relaxed);
    let n = words.len() as u64;
    let old: Arc<[u32]> = if super::cp::guest_readable(base, 4 * n) {
        let mut v = vec![0u32; n as usize];
        unsafe { read_words(base, &mut v) };
        v.into()
    } else {
        Arc::from(Vec::new())
    };
    if held() {
        return add_held(id, base, words, program, hash, from, how, queue, old);
    }
    let mut g = ENTRIES.write();
    let end = base + 4 * words.len() as u64;
    // An entry this copy replaces (same destination and length, not retired:
    // the GPU may not have run its copy yet): its words and its own earlier
    // ones remain what memory can hold before this copy runs.
    let earlier: Arc<[Arc<[u32]>]> = match g.iter().find(|e| e.base == base && e.words.len() as u64 == n) {
        Some(e) if super::tune::forward_earlier() => {
            let mut v: Vec<Arc<[u32]>> = e.earlier.iter().cloned().collect();
            v.push(e.words.clone());
            if v.len() > EARLIER_MAX {
                v.drain(..v.len() - EARLIER_MAX);
            }
            v.into()
        }
        // One this copy's own write ended a moment ago (`written`).
        _ if super::tune::forward_earlier() => {
            let mut r = RECENT.lock();
            match r.iter().position(|x| x.0 == base && x.1 as u64 == n) {
                Some(i) => r.remove(i).2,
                None => Arc::from(Vec::new()),
            }
        }
        _ => Arc::from(Vec::new()),
    };
    g.retain(|e| !(e.base < end && base < e.base + 4 * e.words.len() as u64));
    if g.len() >= max_entries() {
        g.remove(0);
    }
    if trace_on(base, 4 * n) {
        trace_life(format_args!("entry {id} {base:#x}+{:#x} made by {queue}", 4 * n));
    }
    g.push(Entry { id, fwd: Arc::new(Fwd { base, words: words.into(), old, earlier }), seq: 0, program, hash, from, how, queue: queue.into(), write_backs: super::homes::WRITE_BACKS.load(Ordering::Relaxed), flip: super::FRAMES.load(Ordering::Relaxed) });
    COUNT.store(g.len(), Ordering::Release);
    note_span(&g);
    GEN.fetch_add(1, Ordering::AcqRel);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    id
}

/// The bytes a command processor's write must have to be forwarded (a label or a pair of words is
/// not worth an entry: entries are few, `max_entries`).
const CP_BYTES: std::ops::RangeInclusive<u64> = 16..=4096;

/// Whether a command processor's write of `bytes` at `dst` is one to forward (`add_cp`).
pub fn takes_cp(dst: u64, bytes: u64) -> bool {
    CP_BYTES.contains(&bytes) && bytes % 4 == 0 && dst % 4 == 0 && !DISTRUSTED.lock().as_ref().is_some_and(|r| r.contains(&(0, dst)))
}

/// `add` for words a command processor has the GPU store at `dst` in order with its work, given in
/// its packet (a title writes a structure this way and runs the programs that find their buffers
/// through it: ray tracing builds); returns the entry's id.
pub fn add_cp(dst: u64, words: Vec<u32>, queue: &str) -> u64 {
    // (No source in memory to look at when the stored words are checked, `completed`.)
    let from = Inputs { src: 0, stride: 4, src_words: Vec::new(), cb: 0, count: 0, modulus: 0 };
    add(dst, words, 0, 0, from, "a command processor's write", queue)
}

/// `add` on a thread with a held view: the entry is its own; its earlier
/// words come from the entry it replaces there, else from the global one
/// over the destination (hidden from it or not), else from `RECENT`.
#[allow(clippy::too_many_arguments)]
fn add_held(id: u64, base: u64, words: Vec<u32>, program: u64, hash: u64, from: Inputs, how: &'static str, queue: &str, old: Arc<[u32]>) -> u64 {
    let n = words.len() as u64;
    let end = base + 4 * n;
    let chain = |e: &Entry| -> Arc<[Arc<[u32]>]> {
        let mut v: Vec<Arc<[u32]>> = e.earlier.iter().cloned().collect();
        v.push(e.words.clone());
        if v.len() > EARLIER_MAX {
            v.drain(..v.len() - EARLIER_MAX);
        }
        v.into()
    };
    HELD.with(|h| {
        let mut h = h.borrow_mut();
        let x = h.as_mut().expect("held view");
        let earlier: Arc<[Arc<[u32]>]> = if !super::tune::forward_earlier() {
            Arc::from(Vec::new())
        } else if let Some(e) = x.entries.iter().find(|e| e.base == base && e.words.len() as u64 == n) {
            chain(e)
        } else if let Some(e) = ENTRIES.read().iter().find(|e| e.base == base && e.words.len() as u64 == n) {
            chain(e)
        } else {
            let mut r = RECENT.lock();
            match r.iter().position(|y| y.0 == base && y.1 as u64 == n) {
                Some(i) => r.remove(i).2,
                None => Arc::from(Vec::new()),
            }
        };
        x.entries.retain(|e| !(e.base < end && base < e.base + 4 * e.words.len() as u64));
        if x.entries.len() >= max_entries() {
            x.entries.remove(0);
        }
        if trace_on(base, 4 * n) {
            trace_life(format_args!("entry {id} {base:#x}+{:#x} made by {queue} (held)", 4 * n));
        }
        x.entries.push(Entry { id, fwd: Arc::new(Fwd { base, words: words.into(), old, earlier }), seq: 0, program, hash, from, how, queue: queue.into(), write_backs: super::homes::WRITE_BACKS.load(Ordering::Relaxed), flip: super::FRAMES.load(Ordering::Relaxed) });
        x.version += 1;
    });
    STATS[0].fetch_add(1, Ordering::Relaxed);
    HELD_STATS[0].fetch_add(1, Ordering::Relaxed);
    id
}

/// Starts a check of a parallel worker's buffer update, or of a copy left a
/// dispatch on a queue whose copies are not forwarded (`fe2::check_copies`:
/// a stale source in the mirror shows as words still as before) (`Check`);
/// its id.
pub fn add_check(base: u64, words: Vec<u32>, what: &'static str, queue: &str) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let n = words.len() as u64;
    let old: Vec<u32> = if super::cp::guest_readable(base, 4 * n) { (0..n).map(|k| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((base + 4 * k)) as u64) as *const u32) }).collect() } else { Vec::new() };
    CHECK_STATS[0].fetch_add(1, Ordering::Relaxed);
    CHECK_STATS[1].fetch_add(n, Ordering::Relaxed);
    let mut g = CHECKS.lock();
    if g.len() >= MAX_CHECKS {
        let c = g.remove(0);
        check_untrack(&c);
    }
    for slot in check_pages(base, 4 * n) {
        slot.fetch_add(1, Ordering::AcqRel);
    }
    g.push(Check { id, base, words, old, seq: 0, what, queue: queue.into() });
    CHECK_COUNT.store(g.len(), Ordering::Release);
    id
}

/// Drops the entries of batches that were never submitted (what the
/// graphics command processor recorded past a label wait, dropped).
pub fn drop_entries(ids: &[u64]) {
    if !ids.is_empty() && TRIAL_COUNT.load(Ordering::Acquire) != 0 {
        let mut t = TRIALS.lock();
        t.retain(|x| !ids.contains(&x.id));
        TRIAL_COUNT.store(t.len(), Ordering::Release);
    }
    if ids.is_empty() || COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = ENTRIES.write();
    let before = g.len();
    for e in g.iter().filter(|e| ids.contains(&e.id) && trace_on(e.base, 4 * e.words.len() as u64)) {
        trace_life(format_args!("entry {} {:#x} dropped (its batch was not submitted)", e.id, e.base));
    }
    g.retain(|e| !ids.contains(&e.id));
    if g.len() != before {
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// Drops the checks of batches that were never submitted.
pub fn drop_checks(ids: &[u64]) {
    if ids.is_empty() || CHECK_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = CHECKS.lock();
    g.retain(|c| {
        let keep = !ids.contains(&c.id);
        if !keep {
            check_untrack(c);
        }
        keep
    });
    CHECK_COUNT.store(g.len(), Ordering::Release);
}

/// The batch holding these entries' copies was submitted as `seq`.
pub fn submitted(ids: &[u64], seq: u64) {
    if ids.is_empty() {
        return;
    }
    if CHECK_COUNT.load(Ordering::Acquire) != 0 {
        let mut g = CHECKS.lock();
        for c in g.iter_mut() {
            if c.seq == 0 && ids.contains(&c.id) {
                c.seq = seq;
            }
        }
    }
    if TRIAL_COUNT.load(Ordering::Acquire) != 0 {
        for x in TRIALS.lock().iter_mut().filter(|x| ids.contains(&x.id)) {
            x.seq = seq;
        }
    }
    let mut g = ENTRIES.write();
    for e in g.iter_mut() {
        if ids.contains(&e.id) {
            e.seq = seq;
            if trace_on(e.base, 4 * e.words.len() as u64) {
                trace_life(format_args!("entry {} {:#x} submitted in batch {seq}", e.id, e.base));
            }
        }
    }
}

/// Batches up to `done` completed: their entries' words are compared with
/// memory (the GPU copied them by now) and the entries end.
pub fn completed(done: u64) {
    if CHECK_COUNT.load(Ordering::Acquire) != 0 {
        complete_checks(done);
    }
    if TRIAL_COUNT.load(Ordering::Acquire) != 0 {
        complete_trials(done);
    }
    if COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let due: Vec<Entry> = {
        let mut g = ENTRIES.write();
        if !g.iter().any(|e| e.seq != 0 && e.seq <= done) {
            return;
        }
        let (due, keep): (Vec<Entry>, Vec<Entry>) = std::mem::take(&mut *g).into_iter().partition(|e| e.seq != 0 && e.seq <= done);
        for e in due.iter().filter(|e| trace_on(e.base, 4 * e.words.len() as u64)) {
            trace_life(format_args!("entry {} {:#x} retired (batch {} done, {done} completed)", e.id, e.base, e.seq));
        }
        *g = keep;
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
        due
    };
    for e in due {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        if !super::cp::guest_readable(e.base, 4 * e.words.len() as u64) {
            continue;
        }
        // A destination in a video-memory home: the copy wrote the home,
        // and guest memory holds the old words until a reader on the CPU side
        // has the home written back (`homes`): nothing to compare here (these
        // were all the "did not land" reports of 5-2 loads, FINDINGS.md
        // 2026-10-16).
        if super::homes::overlaps(e.base, 4 * e.words.len() as u64) {
            STATS[10].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let mut differ = 0u64;
        let mut rewritten = 0u64;
        let mut first = None;
        for (k, &w) in e.words.iter().enumerate() {
            let now = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((e.base + 4 * k as u64)) as u64) as *const u32) };
            if now == w {
                continue;
            }
            if e.old.get(k) == Some(&now) && e.old[k] != w {
                differ += 1;
                first.get_or_insert((k, w, now));
            } else {
                rewritten += 1;
            }
        }
        STATS[9].fetch_add(rewritten, Ordering::Relaxed);
        STATS[5].fetch_add(e.words.len() as u64 - differ - rewritten, Ordering::Relaxed);
        if let Some((k, w, now)) = first {
            STATS[6].fetch_add(differ, Ordering::Relaxed);
            // What changed since the copy was recorded: its source, its
            // control block, or neither (then something else wrote the
            // destination, or the GPU copied other words).
            let f = &e.from;
            let src_now: Vec<u32> = if super::cp::guest_readable(f.src, (f.src_words.len() as u64).saturating_sub(1) * f.stride + 4) {
                (0..f.src_words.len() as u64).map(|j| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((f.src + j * f.stride)) as u64) as *const u32) }).collect()
            } else {
                Vec::new()
            };
            let src_changed = src_now.iter().zip(&f.src_words).filter(|(a, b)| a != b).count();
            let cb_now = if super::cp::guest_readable(f.cb, 8) { unsafe { [std::ptr::read_volatile(::platform::guestspace::host(f.cb as u64) as *const u32), std::ptr::read_volatile(::platform::guestspace::host(((f.cb + 4)) as u64) as *const u32)] } } else { [0, 0] };
            // A few words (at most 2, or 1 in 512) as before, or any number
            // with the copy's source and control block as when it was
            // recorded: memory missed them, not the forwarded result (the GPU
            // copied what the readers were given; a write of the previous
            // frame's block over the copy's in the two Doran boots of
            // 2026-11-06, 4 words of the per-view block and a whole 110-word
            // copy in three boots of 2026-11-07): the destination stays
            // forwarded, its readers taking the words the copy computes
            // rather than memory's (refusing it never mended memory and
            // slowed those boots 5-20% for good). A destination missing words
            // with unchanged inputs a fourth time within MISS_WINDOW flips is
            // refused (a copy the forwarding computed wrongly would miss at
            // every frame; such misses came about once a boot-hour, the
            // mirror then holding the title's later words, 2026-11-07, so a
            // count for the whole session would refuse a long session's block
            // in the end). Logged and counted (`TOLERATED`).
            let few = differ <= 2.max(e.words.len() as u64 / 512);
            let same_inputs = !src_now.is_empty() && src_changed == 0 && cb_now[0] as u64 == f.count && cb_now[1] as u64 == f.modulus;
            let misses = if few || !same_inputs {
                0
            } else {
                let flip = super::FRAMES.load(Ordering::Relaxed);
                let mut g = MISSES.lock();
                let c = g.get_or_insert_with(HashMap::new).entry((e.hash, e.base)).or_insert((0, flip));
                // (A window of MISS_WINDOW flips from its first miss.)
                if flip.saturating_sub(c.1) > MISS_WINDOW {
                    *c = (0, flip);
                }
                c.0 += 1;
                c.0
            };
            let keep = few || (same_inputs && misses <= 3);
            if keep {
                TOLERATED[0].fetch_add(1, Ordering::Relaxed);
                TOLERATED[1].fetch_add(differ, Ordering::Relaxed);
            }
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::warn!(
                    "gpu: forwarded copy to {:#x} (cs {:#x}, batch {}): {differ} of {} words still as before the copy after it ran, first dword {k}: forwarded {w:#x}, memory {now:#x}; source {:#x} ({} words, stride {}): {src_changed} words changed since recorded{}; control block {:#x}: count {} modulus {} when recorded, {} {} now; last CP write to the source: {}; destination bound {} by {}, in a home now: {}, home write-backs since: {}; {}",
                    e.base,
                    e.program,
                    e.seq,
                    e.words.len(),
                    f.src,
                    f.src_words.len(),
                    f.stride,
                    if src_now.is_empty() { " (unreadable now)" } else { "" },
                    f.cb,
                    f.count,
                    f.modulus,
                    cb_now[0],
                    cb_now[1],
                    super::cp::last_write_info(f.src).unwrap_or_else(|| "none".into()),
                    e.how,
                    e.queue,
                    super::homes::overlaps(e.base, 4 * e.words.len() as u64),
                    super::homes::WRITE_BACKS.load(Ordering::Relaxed).saturating_sub(e.write_backs),
                    if few {
                        "the destination stays forwarded (a few words)".to_string()
                    } else if keep {
                        format!("the destination stays forwarded (its inputs as recorded: memory missed the copy's words; {misses} of 3 such within {MISS_WINDOW} flips tolerated)")
                    } else {
                        "this destination is no longer forwarded".to_string()
                    }
                );
                crate::warn!("gpu: the recent copies over {:#x} (recorded at flip {}, now {}): {}", e.base, e.flip, super::FRAMES.load(Ordering::Relaxed), copies_over(e.base, 4 * e.words.len() as u64));
                // (Whether the title unmapped the destination since: GPU
                // writes into a window imported before would not reach the
                // memory mapped there now.)
                let unmaps = crate::mem::unmaps_covering(e.base);
                crate::warn!("gpu: unmaps covering {:#x}: {}", e.base, if unmaps.is_empty() { "none noted".to_string() } else { unmaps.join("; ") });
                // The same words in the mirror (where the GPU's copy wrote
                // them): the copy's there means the write-back lost them,
                // the old ones that the copy never wrote there (later copies
                // into the block may have written it since). Read on a thread
                // of its own: the completion thread must not wait for the GPU
                // (batches may wait for its signals).
                let a = (e.base + 4 * k as u64) & !15;
                let first = ((a - e.base) / 4) as usize;
                let copied: Vec<u32> = e.words.iter().skip(first).take(4).copied().collect();
                let before: Vec<u32> = e.old.iter().skip(first).take(4).copied().collect();
                if (super::resident::MIRROR_BASE..super::resident::MIRROR_END).contains(&a) {
                    let _ = std::thread::Builder::new().name("forward-check".into()).spawn(move || {
                        let hex = |v: &[u32]| v.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>().join(" ");
                        match super::resident::readback_now(a, 16) {
                            Ok(b) => {
                                let m: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                                crate::warn!("gpu: the mirror at {a:#x} after the copy that did not land: {} (the copy's {}, before it {})", hex(&m), hex(&copied), hex(&before));
                                // Where the write-back would have stored them.
                                crate::warn!("gpu: imports at the copy that did not land: {}", super::exec::import_diag(a));
                            }
                            Err(err) => crate::warn!("gpu: the mirror at {a:#x} not read back: {err}"),
                        }
                    });
                }
            }
            if !keep {
                DISTRUSTED.lock().get_or_insert_with(HashSet::new).insert((e.hash, e.base));
            }
        }
    }
}

/// Copies whose words still as before after they ran (a few, or with their
/// inputs unchanged) kept their destination forwarded: [copies, words].
static TOLERATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// (program hash, destination) pairs: copies whose words memory missed with
/// their inputs unchanged, and the flip their window began (the fourth within
/// MISS_WINDOW flips refuses the destination).
static MISSES: Mutex<Option<HashMap<(u64, u64), (u32, u64)>>> = Mutex::new(None);

/// Flips over which a destination's misses with unchanged inputs are counted
/// (~1-2 minutes of play).
const MISS_WINDOW: u64 = 3600;

/// Batches up to `done` completed: their workers' buffer updates are
/// compared with memory.
fn complete_checks(done: u64) {
    let due: Vec<Check> = {
        let mut g = CHECKS.lock();
        if !g.iter().any(|c| c.seq != 0 && c.seq <= done) {
            return;
        }
        let (due, keep): (Vec<Check>, Vec<Check>) = std::mem::take(&mut *g).into_iter().partition(|c| c.seq != 0 && c.seq <= done);
        *g = keep;
        for c in &due {
            check_untrack(c);
        }
        CHECK_COUNT.store(g.len(), Ordering::Release);
        due
    };
    for c in due {
        if !super::cp::guest_readable(c.base, 4 * c.words.len() as u64) {
            continue;
        }
        let (mut equal, mut stale, mut other) = (0u64, 0u64, 0u64);
        for (k, &w) in c.words.iter().enumerate() {
            let now = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((c.base + 4 * k as u64)) as u64) as *const u32) };
            if now == w {
                equal += 1;
            } else if c.old.get(k) == Some(&now) {
                stale += 1;
            } else {
                other += 1;
            }
        }
        CHECK_STATS[2].fetch_add(equal, Ordering::Relaxed);
        CHECK_STATS[3].fetch_add(stale, Ordering::Relaxed);
        CHECK_STATS[4].fetch_add(other, Ordering::Relaxed);
        if stale > 0 {
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::warn!("gpu: {} to {:#x} ({}, batch {}): {stale} of {} words still as before it after it ran", c.what, c.base, c.queue, c.seq, c.words.len());
            }
        }
    }
}

/// The status line ("" when nothing was forwarded).
pub fn status_line() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if s[0] == 0 && s[7] == 0 {
        return String::new();
    }
    let names: std::collections::HashMap<u8, String> = crate::engine::allocators().into_iter().map(|a| (a.id, a.name)).collect();
    let mut owners: Vec<(u8, u64, u64)> = (0..256usize).map(|i| (i as u8, BY_OWNER[i][0].load(Ordering::Relaxed), BY_OWNER[i][1].load(Ordering::Relaxed))).filter(|x| x.1 > 0).collect();
    owners.sort_by(|a, b| b.1.cmp(&a.1));
    let owners: Vec<String> = owners.iter().take(6).map(|&(i, n, w)| format!("{} {n} ({w} words)", names.get(&i).cloned().unwrap_or_else(|| format!("owner {i}")))).collect();
    let k: Vec<u64> = CHECK_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    forwarded copies: {} made ({} not: inputs still written or odd shapes), {} ended by later writes, {} by the title's rewrites, {} retired after their batch ({} into a video-memory home, not compared); {} words served, {} stage reads with no wait for the copy; after the copies ran {} words equal, {} as before the copy (it did not land; {} copies of a few such words or unchanged inputs kept forwarded, {} words), {} rewritten since; checked after their batches {} ({} words; {} words equal, {} as before, {} rewritten; {} checks ended by later writes); past parallel runs {} (published {}, dropped {}); destinations by engine allocator: {}\n",
        s[0], s[7], s[1], s[8], s[2], s[10], s[3], s[4], s[5], s[6],
        TOLERATED[0].load(Ordering::Relaxed),
        TOLERATED[1].load(Ordering::Relaxed),
        s[9], k[0], k[1], k[2], k[3], k[4], k[5],
        HELD_STATS[0].load(Ordering::Relaxed),
        HELD_STATS[1].load(Ordering::Relaxed),
        HELD_STATS[2].load(Ordering::Relaxed),
        owners.join(", ")
    ) + &claim_line() + &memo_line()
}

/// `tune forward_claims` ("" before any).
fn claim_line() -> String {
    let s: Vec<u64> = CLAIM_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if s.iter().all(|&x| x == 0) {
        return String::new();
    }
    let (ok, bad) = CLAIMS.lock().as_ref().map_or((0, 0), |m| (m.values().filter(|c| c.trusted()).count(), m.values().filter(|c| **c == Claim::Writes).count()));
    format!("    structures under a program's larger buffer: {} kept forwarded; looked at after it ran: {} the same, {} different ({} more with another program's buffer over them too); programs trusted {ok}, refused {bad}\n", s[0], s[1], s[2], s[3])
}

/// `DS_FAST_READ=2`: the readers' memo answers checked ("" otherwise).
fn memo_line() -> String {
    let (n, d) = (MEMO_STATS[0].load(Ordering::Relaxed), MEMO_STATS[1].load(Ordering::Relaxed));
    if n == 0 {
        return String::new();
    }
    format!("    forwarding memo of the shader-input readers (`DS_FAST_READ=2`): {n} answers checked against the full path, {d} differing\n")
}

/// Held by the tests that add entries: one that looks at the entries' span while another changes it
/// may miss its own (harmless outside tests: its reads are waited for, `uncovered`).
#[cfg(test)]
static TEST_TURN: Mutex<()> = Mutex::new(());

#[test]
fn small_aligned_cp_writes_are_forwarded() {
    assert!(takes_cp(0x1000, 0xe0), "a build's structure");
    assert!(!takes_cp(0x1000, 8), "a label");
    assert!(!takes_cp(0x1000, 8192), "a buffer");
    assert!(!takes_cp(0x1002, 32) && !takes_cp(0x1000, 18), "not whole words");
}

#[test]
fn a_forwarded_cp_write_covers_its_readers_until_written_again() {
    let to = vec![0u32; 4];
    let dst = to.as_ptr() as u64;
    let _turn = TEST_TURN.lock();
    enable_here();
    let id = add_cp(dst, vec![7, 8, 9, 10], "test");
    let left = uncovered(&[(dst, 16)]);
    // (Other tests run beside this one: nothing here depends on the number of entries.)
    assert!(left.is_some_and(|l| l.is_empty()), "nothing left to wait for");
    written(dst + 4, 4);
    assert!(uncovered(&[(dst + 4, 4)]).is_none_or(|l| !l.is_empty()), "a later write ends what it covers");
    assert!(uncovered(&[(dst, 4), (dst + 8, 8)]).is_some_and(|l| l.is_empty()), "and leaves the words beside it");
    drop_entries(&[id]);
}

/// A memory copy's own write ends what was forwarded there before it, not its own words.
#[test]
fn a_copys_own_write_leaves_its_words_forwarded() {
    let to = vec![0u32; 4];
    let dst = to.as_ptr() as u64;
    let _turn = TEST_TURN.lock();
    enable_here();
    let mut ids = vec![add_cp(dst, vec![1, 2, 3, 4], "test")];
    assert!(rewrite(dst, 16, || {
        ids.push(add_cp(dst, vec![7, 8, 9, 10], "test"));
        true
    }));
    assert!(uncovered(&[(dst, 16)]).is_some_and(|l| l.is_empty()), "the copy's readers need not wait");
    // (Memory as it is before this copy has run: the older copy's words, still known as such.)
    assert_eq!((0..4).map(|k| word_or(dst + 4 * k, k as u32 + 1)).collect::<Vec<_>>(), [7, 8, 9, 10]);
    // (One that forwards nothing, its source still being written, leaves nothing older either.)
    assert!(rewrite(dst, 16, || true));
    assert!(uncovered(&[(dst, 16)]).is_none_or(|l| !l.is_empty()), "no older words under it");
    drop_entries(&ids);
}

#[test]
fn a_structure_outlives_a_larger_buffer_once_its_program_is_known() {
    assert!(covers_loosely(0x1020, 0xe0, 0x1000, 0x40_0000), "a build's scratch memory");
    assert!(!covers_loosely(0x1020, 0xe0, 0x1020, 0xe0), "the structure itself");
    assert!(!covers_loosely(0x1020, 0xe0, 0x1030, 0x40_0000), "a part of it outside");
    let mut c = Claim::Harmless(0);
    for _ in 0..Claim::LEARN {
        assert!(!c.trusted());
        c = c.seen(true);
    }
    assert!(c.trusted());
    c = c.seen(false);
    assert!(!c.trusted() && !c.seen(true).trusted(), "one write ends it for good");
}

#[test]
fn a_structure_spared_by_a_write_still_covers_its_readers() {
    let to = vec![0u32; 4];
    let dst = to.as_ptr() as u64;
    let _turn = TEST_TURN.lock();
    enable_here();
    let id = add_cp(dst, vec![1, 2, 3, 4], "test");
    written_but(dst - 64, 4096, &[id]);
    assert!(uncovered(&[(dst, 16)]).is_some_and(|l| l.is_empty()));
    written_but(dst - 64, 4096, &[]);
    assert!(uncovered(&[(dst, 16)]).is_none_or(|l| !l.is_empty()));
    drop_entries(&[id]);
}

#[test]
fn a_write_leaves_the_words_beside_it() {
    assert_eq!(words_beside(0x1000, 56, 0x1000, 24), [None, Some(6..56)]);
    assert_eq!(words_beside(0x1000, 56, 0x1010, 8), [Some(0..4), Some(6..56)]);
    assert_eq!(words_beside(0x1000, 56, 0x0FF0, 0x1000), [None, None], "covered whole");
    assert_eq!(words_beside(0x1000, 4, 0x1005, 1), [Some(0..1), Some(2..4)], "a part of a word takes it whole");
    assert_eq!(words_beside(0x1000, 4, 0x100C, u64::MAX), [Some(0..3), None]);
}

#[cfg(test)]
mod quick_maps_race {
    use super::*;

    /// A look at a table with 64-bit keys, its standard hash against ours: label addresses under a
    /// lock (`cp::WAITED` and the like), and a program's roles from the shared table under its lock
    /// against this thread's own answers.
    /// `cargo test --release -- --ignored --nocapture quick_maps_race`
    #[test]
    #[ignore]
    fn quick_maps_race() {
        let labels: Vec<u64> = (0..4096u64).map(|i| 0xfb_0000_0000 + i * 64 + (i % 7) * 0x10000).collect();
        let programs: Vec<u64> = (0..700u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234).collect();
        let slow: Mutex<HashMap<u64, u64>> = Mutex::new(labels.iter().map(|&k| (k, k)).collect());
        let quick: Mutex<super::super::fx::Map<u64, u64>> = Mutex::new(labels.iter().map(|&k| (k, k)).collect());
        let shared: Mutex<HashMap<u64, Option<Roles>>> = Mutex::new(programs.iter().map(|&k| (k, None)).collect());
        ROLES_HERE.with(|m| *m.borrow_mut() = programs.iter().map(|&k| (k, None)).collect());
        const N: usize = 400_000;
        let time = |f: &dyn Fn(usize) -> u64| {
            let t = std::time::Instant::now();
            let mut sum = 0u64;
            for i in 0..N {
                sum = sum.wrapping_add(f(std::hint::black_box(i.wrapping_mul(40503))));
            }
            std::hint::black_box(sum);
            (t.elapsed().as_nanos() as f64 / N as f64, sum)
        };
        let label = |new: bool| {
            if new {
                time(&|i| quick.lock().get(&labels[i % labels.len()]).copied().unwrap())
            } else {
                time(&|i| slow.lock().get(&labels[i % labels.len()]).copied().unwrap())
            }
        };
        let role = |new: bool| {
            if new {
                time(&|i| ROLES_HERE.with(|m| m.borrow().get(&programs[i % programs.len()]).copied()).unwrap().is_none() as u64)
            } else {
                time(&|i| shared.lock().get(&programs[i % programs.len()]).copied().unwrap().is_none() as u64)
            }
        };
        for (what, ask) in [("a label looked up", &label as &dyn Fn(bool) -> (f64, u64)), ("a program's roles", &role)] {
            ask(false);
            ask(true);
            let (mut a, mut b, mut won) = (Vec::new(), Vec::new(), 0);
            for i in 0..36u32 {
                let first = i.wrapping_mul(2654435761) >> 31 == 1;
                let (x, y) = (ask(first), ask(!first));
                assert_eq!(x.1, y.1, "the same answers");
                let (o, n) = if first { (y.0, x.0) } else { (x.0, y.0) };
                won += (n < o) as u32;
                a.push(o);
                b.push(n);
            }
            a.sort_by(f64::total_cmp);
            b.sort_by(f64::total_cmp);
            eprintln!("RACE {what}: {:.1} -> {:.1} ns, faster in {won} of 36 pairs", a[18], b[18]);
        }
    }
}
