//! The lean lane's stage preparation (ROUTE60.md "2026-11-16 midday"; `tune lean`).
//!
//! `super::prepare` interprets a program's analysis plan for every command: it walks the plan's
//! pointer trees (`Ptr`) through the reader's pointer list and chain memo, looks its per-plan
//! facts up in thread-local maps, builds a whole specialization and finds the translation by
//! comparing or hashing it. Here a plan is compiled once per thread into flat operations (pointer
//! chain nodes, per-resource reads and decode rules, scalar loads) with those facts folded in,
//! and the translation is found by the stage template's number and the resource specializations
//! in a small table. The memory reads go through the same reader primitives in the same order,
//! so the read ranges, words, unread ranges and data loads are the full path's; anything this
//! path does not handle (image tables, unreadable chains, words without a provenance, diagnoses,
//! a translation not seen yet on this thread) returns None and the full path runs.
//! `DS_LEAN_CHECK=1` prepares every stage both ways and compares the results.

use super::super::desc::{Tsharp, Vsharp};
use super::{pool, DataLoad, Found, Local, Prepared, Reader, Resolved, Translated, UserData};
use rdna::analysis::{Plan, Prov, Ptr, ResKind};
use rdna::translate::{self, ImageDim, ResSpec, Spec, Stage};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Pointer chain nodes a compiled plan holds at most with `tune lean_chains` 0 (plans with more
/// take the full path), and the most the join path (`join_items`, one bit a node) takes.
const MAX_NODES: usize = 48;

/// Pointer chain nodes a compiled plan holds at most with `tune lean_chains` 1 or 2 (a node's
/// number is a u16; NBA's largest pixel plans: ~2,000 by place, ~1,000 distinct).
const WIDE_NODES: usize = 8192;

/// `tune lean_chains` (#21, default 0): 0 the lane's limits as before (48 nodes, no pointer made
/// of two computed words); 1 plans of up to `WIDE_NODES` nodes and `Ptr::Words` pointers take
/// the lane; 2 as 1, and every lean preparation is made by the full path too and compared
/// (`DS_LEAN_CHECK=1`'s comparison, read ranges as covered bytes).
fn lean_tables() -> u64 {
    super::super::tune::lean_tables()
}

/// `tune lean_learned` (#22, default 0): learned image tables take the lane too (with `lean_tables`).
fn lean_learned() -> u64 {
    super::super::tune::lean_learned()
}

/// What a plan is compiled for: bit 0 `lean_chains`, bit 1 `lean_tables`, bit 2 `lean_learned` (a
/// change compiles it again).
fn lane_mode() -> u8 {
    (lean_chains() != 0) as u8 | ((lean_tables() != 0) as u8) << 1 | ((lean_learned() != 0) as u8) << 2
}

fn lean_chains() -> u64 {
    super::super::tune::lean_chains()
}

/// `DS_LEAN_COSTS=1` (diagnosis, #21): preparations and cycles by program, of every lean one
/// (made here) and of every preparation the lane left to the full path (`prepare_stage`), for the status line's table: [program, lean count, lean cycles, full
/// count, full cycles] in slots by program (one program a slot; a later one does not displace it).
pub(super) fn costs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_COSTS").ok().as_deref() == Some("1"))
}

/// (Then the program's lean shape, `LAST_SHAPE`: resources, image tables, scalar loads, chain
/// nodes, SGPR data words; then, of its lean preparations, the words read, those at an address
/// the program's last preparation on the thread read too, and the preparations whose ranges were
/// all its last one's, `note_same`.)
/// Then the program's data-only scalar loads and their dwords (`Plan::load_data`), and of its lean
/// preparations the reader's read calls and the readability checks its spans did not answer.
/// Then of the data-only loads its lean preparations read: the runs their guest ranges merge
/// into, and the runs that are one copy (consecutive both in guest memory and in the SGPR data).
static COSTS: [[AtomicU64; 19]; 512] = [const { [const { AtomicU64::new(0) }; 19] }; 512];

thread_local! {
    /// The last lean preparation's data-only load runs (`data_runs`), for `cost_note`.
    static LAST_RUNS: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
}

/// Of data-only loads as (SGPR data dword, guest address, dwords) in the plan's order: the runs
/// their guest ranges merge into, and the runs of loads that follow each other both in guest
/// memory and in the SGPR data (one copy each).
fn data_runs(loads: &[(u32, u64, u32)]) -> [u64; 2] {
    let mut copies = 0u64;
    let mut last: Option<(u32, u64)> = None;
    for &(sgpr, addr, dwords) in loads {
        if last != Some((sgpr, addr)) {
            copies += 1;
        }
        last = Some((sgpr + dwords, addr + 4 * dwords as u64));
    }
    let mut r: Vec<(u64, u64)> = loads.iter().map(|&(_, a, d)| (a, a + 4 * d as u64)).collect();
    r.sort_unstable();
    let mut runs = 0u64;
    let mut end = 0u64;
    for (a, e) in r {
        if runs == 0 || a > end {
            runs += 1;
            end = e;
        } else {
            end = end.max(e);
        }
    }
    [runs, copies]
}

thread_local! {
    /// The last lean preparation's shape (`DS_LEAN_COSTS`): resources, image tables, scalar
    /// loads, chain nodes, SGPR data words.
    static LAST_SHAPE: Cell<[u32; 7]> = const { Cell::new([0; 7]) };
    /// The ranges each program's last lean preparation on the thread read (`note_same`), sorted.
    static LAST_READS: std::cell::RefCell<super::super::fx::Map<u64, Vec<(u64, u64)>>> = std::cell::RefCell::new(Default::default());
}

/// Words in ranges `a` (as `(address, bytes)`) that ranges `b` also cover, each word once (a
/// preparation's reads may overlap: a word read twice).
fn covered_words(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let disjoint = |r: &[(u64, u64)]| -> Vec<(u64, u64)> { covered(r).into_iter().map(|(s, e)| (s, e - s)).collect() };
    let (a, b) = (disjoint(a), disjoint(b));
    let (mut j, mut n) = (0, 0u64);
    for &(s, len) in &a {
        let e = s + len;
        while j < b.len() && b[j].0 + b[j].1 <= s {
            j += 1;
        }
        let mut k = j;
        while k < b.len() && b[k].0 < e {
            // (A later range by start can end before this one starts: nothing shared.)
            n += e.min(b[k].0 + b[k].1).saturating_sub(s.max(b[k].0)) / 4;
            k += 1;
        }
    }
    n
}

/// Of a lean preparation of the program at `addr` that read `reads` (`DS_LEAN_COSTS`): its
/// words, those at an address the program's last one on this thread read too, and whether its
/// ranges were all that one's.
fn note_same(addr: u64, reads: &[(u64, u64)]) -> [u64; 3] {
    let mut now = reads.to_vec();
    now.sort_unstable();
    let words = now.iter().map(|r| r.1 / 4).sum::<u64>();
    LAST_READS.with(|m| {
        let mut m = m.borrow_mut();
        let last = m.entry(addr).or_default();
        let same = covered_words(&now, last);
        let all = (!last.is_empty() && *last == now) as u64;
        *last = now;
        [words, same, all]
    })
}

/// Notes one preparation of the program at `addr`: `full` 0 lean, 1 full path; `same`: a lean
/// one's `note_same`; `reads`: its `read_tally` difference.
pub(super) fn cost_note(addr: u64, full: usize, cycles: u64, same: [u64; 3], reads: [u64; 2]) {
    let mut s = ((addr >> 8) ^ (addr >> 17)) as usize & 511;
    for _ in 0..8 {
        let e = &COSTS[s];
        let a = e[0].load(Ordering::Relaxed);
        if a == addr || (a == 0 && e[0].compare_exchange(0, addr, Ordering::Relaxed, Ordering::Relaxed).is_ok()) {
            e[1 + 2 * full].fetch_add(1, Ordering::Relaxed);
            e[2 + 2 * full].fetch_add(cycles, Ordering::Relaxed);
            if full == 0 {
                for (k, v) in LAST_SHAPE.with(|c| c.get()).into_iter().enumerate() {
                    e[5 + k].store(v as u64, Ordering::Relaxed);
                }
                for (k, v) in same.into_iter().enumerate() {
                    e[12 + k].fetch_add(v, Ordering::Relaxed);
                }
                for (k, v) in reads.into_iter().enumerate() {
                    e[15 + k].fetch_add(v, Ordering::Relaxed);
                }
                for (k, v) in LAST_RUNS.with(|c| c.get()).into_iter().enumerate() {
                    e[17 + k].fetch_add(v, Ordering::Relaxed);
                }
            }
            return;
        }
        s = (s + 1) & 511;
    }
}

/// The costliest 16 programs of the table (`costs_on`): count and ns a preparation each way.
fn costs_line() -> String {
    if !costs_on() {
        return String::new();
    }
    let hz = super::super::threadcpu::tsc_hz();
    let mut v: Vec<[u64; 19]> = COSTS.iter().map(|e| e.each_ref().map(|c| c.load(Ordering::Relaxed))).filter(|e| e[0] != 0).collect();
    v.sort_by_key(|e| std::cmp::Reverse(e[2] + e[4]));
    let each = |n: u64, c: u64| if n == 0 { "-".to_string() } else { format!("{n} x {:.1} us", c as f64 * 1e6 / hz / n as f64) };
    let rows: Vec<String> = v.iter().take(16).map(|e| format!("      {:#x}: lean {}, full path {}; lean shape: {} resources ({} image tables), {} scalar loads, {} chain nodes, {} SGPR data words, of them data-only loads {} ({} dwords); words read {:.0} a preparation, at the last one's addresses {:.1}%, all its ranges again {:.1}%; reads {:.0} a preparation, {:.1} of them past the reader's spans; data-only loads in {:.1} guest runs, {:.1} copies a preparation\n", e[0], each(e[1], e[2]), each(e[3], e[4]), e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12] as f64 / e[1].max(1) as f64, 100.0 * e[13] as f64 / e[12].max(1) as f64, 100.0 * e[14] as f64 / e[1].max(1) as f64, e[15] as f64 / e[1].max(1) as f64, e[16] as f64 / e[1].max(1) as f64, e[17] as f64 / e[1].max(1) as f64, e[18] as f64 / e[1].max(1) as f64)).collect();
    format!("    preparations by program (`DS_LEAN_COSTS`; `tune lean_chains` {}):\n{}", lean_chains(), rows.concat())
}

/// Empties the table (a profile reset, `reset_cycles`).
fn costs_reset() {
    for e in &COSTS {
        for c in e {
            c.store(0, Ordering::Relaxed);
        }
    }
}

thread_local! {
    /// Why `root_of` last failed: 1 a pointer of two computed words (with `lean_chains` 0), 2 the
    /// node cap, 3 a pointer of two words one of which has no rule here.
    static ROOT_FAIL: Cell<u8> = const { Cell::new(0) };
}

/// Where a pointer or word comes from: a user-data pair, a chain node's value, a
/// program-relative address, or two user-data words with bits cleared (`Ptr::Pair`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Root {
    User(u16),
    Node(u16),
    Pc(u64),
    Pair(u16, u16, u32),
}

/// A pointer read at `off` from `from` (one structurally distinct `Ptr::Mem` of the plan), or
/// (`words`) made of two descriptor-word rules, low and high (`Ptr::Words`, `lean_chains`).
#[derive(Clone, Copy, Debug)]
struct Node {
    from: Root,
    off: u32,
    /// The pointer's bits kept (48 of a V#'s address, `Ptr::Base`).
    mask: u64,
    words: Option<(Word, Word)>,
    /// The pointer's structural hash (`super::ptr_hash`): equal ones are found by it first.
    hash: u64,
}

/// How a descriptor dword is made (`Reader::eval`).
#[derive(Clone, Copy, Debug)]
enum Word {
    User(u16),
    Const(u32),
    Mem(Root, u32),
    PtrLo(Root, u32),
    PtrHi(Root, u32),
    /// No provenance the lean path evaluates (the full path reports it).
    Bad,
    /// Word `.1` (0 low, 1 high) of the `Ptr::Words` node `.0`, an expression or a record's word:
    /// made by the full path's own evaluator (`Reader::eval`), as it makes it there.
    Full(u16, bool),
}

/// A resource: its descriptor's first dword's pointer and offset when read from memory, whether
/// its dwords are one block behind it, and each dword's rule.
struct Res {
    kind: ResKind,
    first: Option<(Root, u32)>,
    block: bool,
    n: u8,
    words: [Word; 8],
    written: bool,
    /// Globals: the bytes their constant-offset loads read (`Resource::extent`).
    extent: Option<u64>,
    /// A buffer whose V# the program takes from its registers when it runs (`Resource::runtime`;
    /// read-only here: written ones are refused by the full path); `formatted`: read with format
    /// conversion (the translation's run-time format then).
    runtime: Option<bool>,
    /// Some word has no rule here (a draw-time expression, a record's word, a table entry): the
    /// words are resolved by the full path's rules (`shaders::resource_words`, `DS_LEAN_EXPR=1`).
    delegate: bool,
    /// `super::picked_whole` of its words.
    whole: bool,
    /// A read-only image table the lane takes (`lean_tables`): its instructions' facts, and whether
    /// the plan lists records that pick its entries (then taken only when listed whole).
    table: Option<(super::ImageFacts, bool)>,
    /// A learned table (`translate::learned_table` with `Learn::Tables`, `lean_learned`): bound as
    /// the full path binds it (`shaders::learned_arm`).
    learned: bool,
}

/// A scalar load: `dwords` at `off` from `from`; `data`: `Plan::load_data`.
#[derive(Clone, Copy)]
struct Load {
    from: Root,
    off: u32,
    dwords: u32,
    data: bool,
}

/// A translation this thread found for a template (by its content key) and resource
/// specializations, with its own plan's scalar loads compiled against the plan's nodes.
struct TrEntry {
    tkey: u64,
    resources: Vec<ResSpec>,
    tr: Arc<Local<Translated>>,
    loads: Vec<Load>,
    sgpr_dwords: usize,
    code_base: usize,
    res_info: usize,
    /// The translation's plan's resource count (the info blocks it initializes).
    nres: usize,
}

/// A plan compiled for one thread.
pub(super) struct LeanPlan {
    key: u64,
    /// `lane_mode` it was compiled in.
    wide_mode: u8,
    /// Uses what only `lean_chains` allows (more than `MAX_NODES` nodes, `Ptr::Words`).
    wide: bool,
    nodes: RefCell<Build>,
    res: Vec<Res>,
    fmt_mask: u64,
    dim3: u64,
    dim2: (u64, u64),
    cmp: u64,
    /// The plan supports the lean path (no image tables, no errors).
    ok: bool,
    /// Why not (`WHY_NAMES`), the first reason found.
    why: u8,
    /// Every reason found (bit n: `WHY_NAMES[n]`; a plan's scalar loads to their first refused).
    whys: u16,
    hints: Cell<[u32; 3]>,
    trs: RefCell<Vec<TrEntry>>,
    /// The next entry `learn` replaces when `trs` is full.
    next: Cell<usize>,
    /// `DS_LEAN_REPEATS=1`: the last preparation's user data and words read (a census of
    /// preparations that repeat the one before on this thread).
    last: RefCell<(Vec<u32>, Vec<u32>, u64)>,
    /// Per buffer resource: the format and swizzle `single_format` last answered for, with
    /// the thread's format-memo generation and the answer.
    single: RefCell<Vec<Option<(u32, u64, bool)>>>,
    /// The analysis plan, for the words resolved by the full path's rules (`Res::delegate`).
    plan: Arc<Plan>,
    /// Translations `learn` added (`runs_of` plans again when it moves).
    learned: Cell<usize>,
    /// `lean_runs`: the plan's runs (`runs_of`).
    runs: RefCell<Option<Rc<RunPlan>>>,
}

// The lean path's coverage switches DS_LEAN_EXPR, DS_LEAN_PAIR and DS_LEAN_RUNTIME were added
// switched off (2026-12-18) and are on by default since, at Andrew's decision after alternating
// on/off runs on the evo with all three together: Wolverine +10.5% (8.52 vs 7.71 fps over 4
// pairs), Demon's Souls and STAR WARS Galactic Racer unchanged; DS_LEAN_CHECK clean in all three.

/// `DS_LEAN_EXPR` (on by default; `=0` off): a resource with words of draw-time expressions, records or table entries
/// takes the lean path, those words resolved by the full path's rules (`shaders::resource_words`).
/// Off: the whole preparation takes the full path. STAR WARS Galactic Racer: ~1M preparations a
/// run (about a quarter of them) fell back so.
fn lean_expr() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_EXPR").ok().as_deref() != Some("0"))
}

/// `DS_LEAN_PAIR` (on by default; `=0` off): pointers made of two user-data words (`Ptr::Pair`) are roots of the lean
/// path's chains and loads; off: their plans take the full path ("scalar loads", "pointer chain").
fn lean_pair() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_PAIR").ok().as_deref() != Some("0"))
}

/// `DS_LEAN_RUNTIME` (on by default; `=0` off): read-only buffers whose descriptor the program
/// holds in its registers at run time take the lean path; off: their plans take the full path.
fn lean_runtime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_RUNTIME").ok().as_deref() != Some("0"))
}

/// Lean preparations that fell back as unreadable or unevaluable, by where: [a resource's
/// descriptor pointer, a descriptor word, an image of no known dimension, an image table, a
/// scalar load's pointer] (`FAIL_NAMES`).
static FAIL_AT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const FAIL_NAMES: [&str; 5] = ["descriptor pointer", "descriptor word", "image dimension", "image table", "scalar load pointer"];

/// Preparations left to the full path by the plan's reason: [-, plan errors, image table, runtime
/// resource, open resource, pointer chain too deep, scalar loads not compiled, buffer picked from records].
static WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// The same preparations by every reason their plan has (`LeanPlan::whys`), and by the reason when
/// it is the plan's only one (what the lane would take with that reason gone).
static WHY_ALL: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static WHY_ONLY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const WHY_NAMES: [&str; 12] = ["-", "plan errors", "image table", "runtime resource", "open resource", "pointer chain", "scalar loads", "picked buffer", "pointer of computed words", "more chain nodes than the cap", "pointer of words without a rule", "learned image table"];

/// Translations kept per plan (round robin).
const TRS_PER_PLAN: usize = 16;

/// Direct-mapped slots of compiled plans per thread.
const PLAN_SLOTS: usize = 1024;

thread_local! {
    static PLANS: RefCell<Vec<Option<Rc<LeanPlan>>>> = const { RefCell::new(Vec::new()) };
    /// The resource specializations of the preparation in progress (the translation's key).
    static RES_SPECS: RefCell<Vec<ResSpec>> = const { RefCell::new(Vec::new()) };
}

/// [preparations served, fell back (plan unsupported), fell back (translation not in the
/// table), fell back (unreadable or unevaluable), fell back (diagnosis), checked, differing,
/// of those equal at a second lean read, still differing then].
pub static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn slot(key: u64) -> usize {
    ((key ^ (key >> 21) ^ (key >> 43)) as usize) & (PLAN_SLOTS - 1)
}

/// `DS_LEAN_CHECK=1`: every stage prepared both ways and compared (`compare`).
pub(super) fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_CHECK").ok().as_deref() == Some("1")) || lean_chains() == 2 || lean_tables() == 2 || lean_learned() == 2 || super::super::tune::lean_runs() == 2
}

/// The root a pointer comes from, adding its chain's nodes (inner first).
/// A plan's nodes while it is compiled, with an index by chain hash: finding a chain's node costs
/// one lookup, not a search of the nodes so far (a wide plan has thousands).
#[derive(Default)]
struct Build {
    v: Vec<(Ptr, Node)>,
    at: std::collections::HashMap<u64, Vec<u16>>,
}

impl Build {
    fn find(&self, h: u64, p: &Ptr) -> Option<u16> {
        self.at.get(&h)?.iter().copied().find(|&i| &self.v[i as usize].0 == p)
    }

    fn push(&mut self, p: Ptr, n: Node) -> u16 {
        let i = self.v.len() as u16;
        self.at.entry(n.hash).or_default().push(i);
        self.v.push((p, n));
        i
    }

}

impl std::ops::Deref for Build {
    type Target = Vec<(Ptr, Node)>;
    fn deref(&self) -> &Self::Target {
        &self.v
    }
}

fn root_of(p: &Ptr, nodes: &mut Build) -> Option<Root> {
    match p {
        Ptr::User(k) => Some(Root::User(*k)),
        Ptr::Pc(o) => Some(Root::Pc(*o)),
        // (`DS_LEAN_PAIR=1`: the low and high halves from two user-data words, as `Reader::ptr`.)
        Ptr::Pair(lo, hi, clear) if lean_pair() => Some(Root::Pair(*lo, *hi, *clear)),
        Ptr::Pair(..) => None,
        Ptr::Words(w) => {
            if lean_chains() == 0 {
                ROOT_FAIL.with(|c| c.set(1));
                return None;
            }
            let h = super::ptr_hash(p);
            if let Some(i) = nodes.find(h, p) {
                return Some(Root::Node(i));
            }
            let (lo, hi) = (word_of(&w[0], nodes), word_of(&w[1], nodes));
            // (A word of an expression or a record: the full path's evaluator makes it. This
            // node's number is the next one: nothing is pushed in between.)
            let at = nodes.len() as u16;
            let full = |x: Word, p: &Prov, high: bool| match x {
                Word::Bad if matches!(p, Prov::Expr(_) | Prov::Record(_)) => Word::Full(at, high),
                x => x,
            };
            let (lo, hi) = (full(lo, &w[0], false), full(hi, &w[1], true));
            if matches!(lo, Word::Bad) || matches!(hi, Word::Bad) {
                ROOT_FAIL.with(|c| c.set(3));
                return None;
            }
            if nodes.len() >= WIDE_NODES {
                ROOT_FAIL.with(|c| c.set(2));
                return None;
            }
            Some(Root::Node(nodes.push(p.clone(), Node { from: Root::Pc(0), off: 0, mask: u64::MAX, words: Some((lo, hi)), hash: h })))
        }
        Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
            let h = super::ptr_hash(p);
            if let Some(i) = nodes.find(h, p) {
                return Some(Root::Node(i));
            }
            let from = root_of(inner, nodes)?;
            if nodes.len() >= if lean_chains() == 0 { MAX_NODES } else { WIDE_NODES } {
                ROOT_FAIL.with(|c| c.set(2));
                return None;
            }
            Some(Root::Node(nodes.push(p.clone(), Node { from, off: *off, mask: if matches!(p, Ptr::Base(..)) { 0xFFFF_FFFF_FFFF } else { u64::MAX }, words: None, hash: h })))
        }
    }
}

fn word_of(p: &Prov, nodes: &mut Build) -> Word {
    match p {
        Prov::User(k) => Word::User(*k),
        Prov::Const(c) => Word::Const(*c),
        Prov::Mem(ptr, off) => root_of(ptr, nodes).map_or(Word::Bad, |r| Word::Mem(r, *off)),
        Prov::PtrLo(ptr, b) => root_of(ptr, nodes).map_or(Word::Bad, |r| Word::PtrLo(r, *b)),
        Prov::PtrHi(ptr, b) => root_of(ptr, nodes).map_or(Word::Bad, |r| Word::PtrHi(r, *b)),
        // Draw-time expressions are evaluated by the full path only.
        Prov::Unknown | Prov::Table(..) | Prov::Expr(_) | Prov::Record(_) => Word::Bad,
    }
}

fn compile_loads(plan: &Plan, nodes: &mut Build) -> Option<Vec<Load>> {
    let mut v = Vec::with_capacity(plan.loads.len());
    for (j, l) in plan.loads.iter().enumerate() {
        v.push(Load { from: root_of(&l.ptr, nodes)?, off: l.offset, dwords: l.dwords, data: plan.load_data.get(j).copied().unwrap_or(false) });
    }
    Some(v)
}

/// This thread's compiled plan for `key` (compiled from the full path's per-plan facts on
/// first use; None while the full path has not made the plan).
fn plan_for(key: u64, insts: &[rdna::Inst], stage: Stage) -> Option<Rc<LeanPlan>> {
    let s = slot(key);
    let wide_mode = lane_mode();
    let hit = PLANS.with(|t| t.borrow().get(s).and_then(|e| e.as_ref().filter(|p| p.key == key && p.wide_mode == wide_mode).cloned()));
    if hit.is_some() {
        return hit;
    }
    let plan: Arc<Plan> = super::LOCAL_PLANS.with(|c| c.borrow().get(&key).map(|p| (**p).clone()))?;
    let mut nodes = Build::default();
    let mut res = Vec::with_capacity(plan.resources.len());
    let mut ok = plan.errors.is_empty();
    let mut why: u8 = if ok { 0 } else { 1 };
    // (Every reason the plan has, not only the first: `WHY_ALL`.)
    let mut whys: u16 = (!ok as u16) << 1;
    ROOT_FAIL.with(|c| c.set(0));
    // (A pointer chain's reason by `root_of`: [pointer chain, of computed words, node cap,
    // computed words without a rule].)
    let chain_why = || [5u8, 8, 9, 10][ROOT_FAIL.with(|c| c.get()) as usize];
    for (i, r) in plan.resources.iter().enumerate() {
        // (`DS_LEAN_RUNTIME=1`: read-only runtime buffers take the lean path.
        // Wolverine: 90% of the preparations left to the full path, 2.3 us there vs 0.9 here.)
        let runtime_ok = r.runtime && r.kind == ResKind::Buffer && !r.written && lean_runtime();
        let learned = r.kind == ResKind::ImageTable && (translate::learned_table(&plan, i, translate::Learn::Tables) || translate::learned_table(&plan, i, translate::Learn::Pools));
        let table_ok = r.kind == ResKind::ImageTable && !r.written && (!learned || lean_learned() != 0) && lean_tables() != 0;
        let table = table_ok.then(|| (super::image_facts_of(key, insts, &plan, i), r.table.is_some_and(|pc| plan.table_picks.contains_key(&pc))));
        if r.kind == ResKind::ImageTable && !table_ok || (r.runtime && !runtime_ok) || r.open || r.picked {
            let w = if r.kind == ResKind::ImageTable { if learned && lean_tables() != 0 { 11 } else { 2 } } else if r.picked { 7 } else if r.runtime { 3 } else { 4 };
            if ok {
                why = w;
            }
            whys |= 1 << w;
            ok = false;
        }
        ROOT_FAIL.with(|c| c.set(0));
        let first = match r.dwords.first() {
            Some(Prov::Mem(p, off)) => match root_of(p, &mut nodes) {
                Some(rt) => Some((rt, *off)),
                None => {
                    if ok {
                        why = chain_why();
                    }
                    whys |= 1 << chain_why();
                    ok = false;
                    None
                }
            },
            _ => None,
        };
        let mut words = [Word::Bad; 8];
        for (k, p) in r.dwords.iter().take(8).enumerate() {
            words[k] = word_of(p, &mut nodes);
        }
        // (Only words without a rule here for a reason other than a pointer chain too deep: those
        // the full path resolves through chains this plan does not hold.)
        let no_rule = |p: &Prov| matches!(p, Prov::Unknown | Prov::Table(..) | Prov::Expr(_) | Prov::Record(_));
        let delegate = lean_expr() && r.dwords.len() <= 8 && r.dwords.iter().any(no_rule) && r.dwords.iter().zip(&words).all(|(p, w)| !matches!(w, Word::Bad) || no_rule(p));
        res.push(Res { kind: r.kind, first, block: plan.blocks.get(i).copied().unwrap_or(false), n: r.dwords.len().min(8) as u8, words, written: r.written, extent: r.extent.map(|e| e as u64), runtime: r.runtime.then_some(r.formatted), delegate, whole: delegate && super::picked_whole(&r.dwords), table, learned: r.kind == ResKind::ImageTable && translate::learned_table(&plan, i, translate::Learn::Tables) });
    }
    ROOT_FAIL.with(|c| c.set(0));
    if compile_loads(&plan, &mut nodes).is_none() {
        let w = if ROOT_FAIL.with(|c| c.get()) == 0 { 6 } else { chain_why() };
        if ok {
            why = w;
        }
        whys |= 1 << w;
        ok = false;
    }
    let has_buffers = plan.resources.iter().any(|r| r.kind == ResKind::Buffer);
    let fmt_mask = if has_buffers { super::LOCAL_FORMATS.with(|c| *c.borrow_mut().entry(key).or_insert_with(|| super::shared_scan(1, key, || super::format_resources(insts, &plan)))) } else { 0 };
    let compute = stage == Stage::Compute;
    let any_image = plan.resources.iter().any(|r| r.kind == ResKind::Image);
    let dim3 = if compute && any_image { super::LOCAL_DIM3.with(|c| *c.borrow_mut().entry(key).or_insert_with(|| super::d3_resources(insts, &plan))) } else { 0 };
    let dim2 = if any_image { super::LOCAL_DIM2.with(|c| *c.borrow_mut().entry(key).or_insert_with(|| super::d2_resources(insts, &plan))) } else { (0, 0) };
    let cmp = if any_image { super::compare_images(key, insts, &plan) } else { 0 };
    let n = plan.resources.len();
    let wide = nodes.len() > MAX_NODES || nodes.iter().any(|(_, n)| n.words.is_some());
    let lp = Rc::new(LeanPlan {
        key,
        wide_mode,
        wide,
        nodes: RefCell::new(nodes),
        res,
        fmt_mask,
        dim3,
        dim2,
        cmp,
        ok,
        why,
        whys,
        hints: Cell::new(super::READ_HINTS.with(|h| h.borrow().get(&key).copied().unwrap_or([0; 3]))),
        trs: RefCell::new(Vec::new()),
        next: Cell::new(0),
        last: RefCell::new((Vec::new(), Vec::new(), 0)),
        single: RefCell::new(vec![None; n]),
        plan,
        learned: Cell::new(0),
        runs: RefCell::new(None),
    });
    PLANS.with(|t| {
        let mut t = t.borrow_mut();
        if t.is_empty() {
            t.resize(PLAN_SLOTS, None);
        }
        t[s] = Some(lp.clone());
    });
    Some(lp)
}

/// A node's value, read once per preparation (`Reader::ptr`'s order: the chain it comes from
/// first, then its two words).
/// The values of a preparation's nodes: entry i holds node i's value when its stamp is this
/// preparation's (the arrays are the thread's, kept across preparations: nothing to clear).
#[derive(Default)]
struct Vals {
    v: Vec<u64>,
    at: Vec<u32>,
    stamp: u32,
    /// `lean_runs`: the program's runs (None: off), and per run whether this preparation read it
    /// (`run_at` == stamp: read into `buf` at the run's place; `run_bad` == stamp: refused, its
    /// pieces read one by one).
    runs: Option<Rc<RunPlan>>,
    run_at: Vec<u32>,
    run_bad: Vec<u32>,
    buf: Vec<u32>,
}

impl Vals {
    /// This thread's arrays for a preparation of `n` nodes (given back by `put_vals`).
    fn take(n: usize) -> Vals {
        let mut v = VALS.with(|c| c.take());
        v.stamp = v.stamp.wrapping_add(1);
        if v.stamp == 0 {
            v.at.iter_mut().for_each(|a| *a = 0);
            v.run_at.iter_mut().for_each(|a| *a = 0);
            v.run_bad.iter_mut().for_each(|a| *a = 0);
            v.stamp = 1;
        }
        v.runs = None;
        if v.v.len() < n {
            v.v.resize(n, 0);
            v.at.resize(n, 0);
        }
        v
    }

    #[inline(always)]
    fn get(&self, i: usize) -> Option<u64> {
        (self.at[i] == self.stamp).then(|| self.v[i])
    }

    #[inline(always)]
    fn set(&mut self, i: usize, x: u64) {
        self.v[i] = x;
        self.at[i] = self.stamp;
    }
    /// Reads with the program's runs from here on (`lean_runs`).
    fn use_runs(&mut self, r: Rc<RunPlan>) {
        let n = r.spans.len();
        if self.run_at.len() < n {
            self.run_at.resize(n, 0);
            self.run_bad.resize(n, 0);
        }
        if self.buf.len() < r.words {
            self.buf.resize(r.words, 0);
        }
        self.runs = Some(r);
    }
}

/// `lean_runs`: a program's runs, planned once (again when its plan learns nodes or
/// translations): per base (a root) the byte ranges [lo, hi) from it that its pieces (chain
/// pointers, descriptor words and blocks, scalar loads of every translation it knows) cover, each
/// close enough to the next (`RUN_GAP`) and not longer than `RUN_MAX`. A range one piece alone
/// covers is no run (that piece reads as before).
#[derive(Default)]
struct RunPlan {
    /// The plan's (node count, translations learned) it was made for.
    version: (usize, usize),
    /// Per root, the range of `spans` that are its runs: by node, by user-data pair, others.
    by_node: Vec<(u32, u32)>,
    by_user: Vec<(u32, u32)>,
    other: Vec<(Root, u32, u32)>,
    /// (lo, hi, the run's first dword in a preparation's buffer).
    spans: Vec<(u32, u32, u32)>,
    /// The buffer's dwords (all runs).
    words: usize,
}

/// Bytes of a gap a run may span (read, never noted).
const RUN_GAP: u32 = 64;
/// A run's most bytes.
const RUN_MAX: u32 = 2048;

/// [pieces read from a run, runs read, runs refused (not readable as a whole, or a forwarded
/// copy reaches in), pieces compared (`lean_runs` 2), of them differing].
static RUN_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl RunPlan {
    /// The runs of `pieces` (root, byte offset, bytes).
    fn new(version: (usize, usize), nodes: usize, mut pieces: Vec<(Root, u32, u32)>) -> RunPlan {
        let mut p = RunPlan { version, by_node: vec![(0, 0); nodes], ..Default::default() };
        pieces.retain(|&(_, off, n)| off % 4 == 0 && n % 4 == 0 && n > 0);
        let key = |r: &Root| match *r {
            Root::Node(i) => (0u8, i as u64, 0u64),
            Root::User(k) => (1, k as u64, 0),
            Root::Pc(o) => (2, o, 0),
            Root::Pair(lo, hi, c) => (3, (lo as u64) << 16 | hi as u64, c as u64),
        };
        pieces.sort_unstable_by_key(|&(r, off, n)| (key(&r), off, n));
        let mut i = 0;
        while i < pieces.len() {
            let root = pieces[i].0;
            let first = p.spans.len() as u32;
            while i < pieces.len() && pieces[i].0 == root {
                let (lo, mut hi) = (pieces[i].1, pieces[i].1 + pieces[i].2);
                let mut count = 1;
                i += 1;
                while i < pieces.len() && pieces[i].0 == root && pieces[i].1 <= hi + RUN_GAP && pieces[i].1.max(hi).saturating_add(pieces[i].2) - lo <= RUN_MAX {
                    // (A piece inside the run so far counts as one more piece too.)
                    hi = hi.max(pieces[i].1 + pieces[i].2);
                    count += 1;
                    i += 1;
                }
                if count > 1 {
                    p.spans.push((lo, hi, p.words as u32));
                    p.words += ((hi - lo) / 4) as usize;
                }
            }
            let range = (first, p.spans.len() as u32);
            if range.0 == range.1 {
                continue;
            }
            match root {
                Root::Node(k) if (k as usize) < nodes => p.by_node[k as usize] = range,
                Root::User(k) => {
                    let k = k as usize;
                    if p.by_user.len() <= k {
                        p.by_user.resize(k + 1, (0, 0));
                    }
                    p.by_user[k] = range;
                }
                _ => p.other.push((root, range.0, range.1)),
            }
        }
        p
    }

    /// The run that holds `bytes` at `off` from `root`.
    #[inline]
    fn find(&self, root: Root, off: u32, bytes: u32) -> Option<usize> {
        let (a, b) = match root {
            Root::Node(i) => *self.by_node.get(i as usize)?,
            Root::User(k) => *self.by_user.get(k as usize)?,
            _ => self.other.iter().find(|o| o.0 == root).map(|o| (o.1, o.2))?,
        };
        (a as usize..b as usize).find(|&k| self.spans[k].0 <= off && off.checked_add(bytes).is_some_and(|e| e <= self.spans[k].1))
    }
}

/// The pieces a plan reads from each base: its nodes' pointers and words, its resources' blocks
/// and words, and the scalar loads of its translations.
fn run_pieces(nodes: &[(Ptr, Node)], res: &[Res], trs: &[TrEntry]) -> Vec<(Root, u32, u32)> {
    let mut v = Vec::new();
    let word = |w: &Word, v: &mut Vec<(Root, u32, u32)>| {
        if let Word::Mem(r, off) = *w {
            v.push((r, off, 4));
        }
    };
    for (_, n) in nodes {
        match &n.words {
            Some((lo, hi)) => {
                word(lo, &mut v);
                word(hi, &mut v);
            }
            None => v.push((n.from, n.off, 8)),
        }
    }
    for r in res {
        if let Some((root, off)) = r.first {
            if r.block {
                v.push((root, off, 4 * r.n as u32));
            }
        }
        r.words[..r.n as usize].iter().for_each(|w| word(w, &mut v));
    }
    for e in trs {
        v.extend(e.loads.iter().map(|l| (l.from, l.off, 4 * l.dwords)));
    }
    v
}

/// The plan's runs, made again when its nodes or translations changed (`lean_runs`).
fn runs_of(lp: &LeanPlan) -> Rc<RunPlan> {
    let version = (lp.nodes.borrow().v.len(), lp.learned.get());
    if let Some(r) = lp.runs.borrow().as_ref().filter(|r| r.version == version) {
        return r.clone();
    }
    let r = Rc::new(RunPlan::new(version, version.0, run_pieces(&lp.nodes.borrow().v, &lp.res, &lp.trs.borrow())));
    *lp.runs.borrow_mut() = Some(r.clone());
    r
}

/// `out.len()` dwords at `off` from `root` (whose value is `b`), as `rd.read_into(b + off, out)`
/// reads and notes them: from the run that holds them when `lean_runs` gives the preparation
/// runs (read at the first of its pieces asked for), else, or when the run was refused, as
/// before.
#[inline]
fn piece(rd: &mut Reader, vals: &mut Vals, root: Root, b: u64, off: u32, out: &mut [u32]) -> bool {
    let Some(runs) = vals.runs.as_ref() else {
        return rd.read_into(b.wrapping_add(off as u64), out);
    };
    let Some(k) = runs.find(root, off, 4 * out.len() as u32) else {
        return rd.read_into(b.wrapping_add(off as u64), out);
    };
    let (lo, hi, at) = runs.spans[k];
    let stamp = vals.stamp;
    if vals.run_bad[k] == stamp {
        return rd.read_into(b.wrapping_add(off as u64), out);
    }
    let at = at as usize;
    if vals.run_at[k] != stamp {
        let n = ((hi - lo) / 4) as usize;
        if b.checked_add(hi as u64).is_none() || !rd.fill_run(b + lo as u64, &mut vals.buf[at..at + n]) {
            vals.run_bad[k] = stamp;
            RUN_STATS[2].fetch_add(1, Ordering::Relaxed);
            return rd.read_into(b.wrapping_add(off as u64), out);
        }
        vals.run_at[k] = stamp;
        RUN_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    let from = at + ((off - lo) / 4) as usize;
    out.copy_from_slice(&vals.buf[from..from + out.len()]);
    let addr = b + off as u64;
    if super::super::tune::lean_runs() == 2 {
        // (The run was clear of forwarded copies: a piece on its own reads guest memory as it is.)
        let differ = out.iter().enumerate().find_map(|(i, &w)| {
            let now = unsafe { std::ptr::read_volatile((addr + 4 * i as u64) as *const u32) };
            (w != now).then_some((i, w, now))
        });
        RUN_STATS[3].fetch_add(1, Ordering::Relaxed);
        if let Some((i, w, now)) = differ {
            // (May be the title writing between the run's read and this one: address and program
            // tell a word that changes there from a wrong place in the run.)
            if RUN_STATS[4].fetch_add(1, Ordering::Relaxed) < 20 {
                crate::info!("lean runs: program {:#x}: word {:#x} ({} of a piece of {} at {off} from its base, run [{lo}, {hi})) was {w:#x} in the run, {now:#x} read on its own", rd.code_base, addr + 4 * i as u64, i, out.len());
            }
        }
    }
    RUN_STATS[0].fetch_add(1, Ordering::Relaxed);
    rd.note_words(addr, out);
    true
}

/// The status line of `lean_runs`.
fn runs_line() -> String {
    let [pieces, read, refused, compared, differing] = RUN_STATS.each_ref().map(|c| c.load(Ordering::Relaxed));
    if pieces + refused == 0 {
        return String::new();
    }
    format!("    lean runs (`tune lean_runs`): {pieces} pieces read from {read} runs, {refused} runs refused (read piece by piece); compared on their own {compared}, differing {differing}\n")
}

thread_local! {
    static VALS: RefCell<Vals> = RefCell::new(Vals::default());
}

/// Gives a preparation's arrays back to the thread.
struct ValsBack(Vals);

impl Drop for ValsBack {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        VALS.with(|c| *c.borrow_mut() = v);
    }
}

impl std::ops::Deref for ValsBack {
    type Target = Vals;
    fn deref(&self) -> &Vals {
        &self.0
    }
}

impl std::ops::DerefMut for ValsBack {
    fn deref_mut(&mut self) -> &mut Vals {
        &mut self.0
    }
}

fn node_val<'a>(i: usize, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    if let Some(v) = vals.get(i) {
        return Some(v);
    }
    let n = nodes[i].1;
    if let Some((lo, hi)) = n.words {
        // (As `Reader::ptr_direct` for `Ptr::Words`: the low word, then the high one.)
        let v = eval_word(lo, nodes, vals, rd, user, code_base)? as u64 | (eval_word(hi, nodes, vals, rd, user, code_base)? as u64) << 32;
        vals.set(i, v);
        return Some(v);
    }
    let b = root_val(n.from, nodes, vals, rd, user, code_base)?;
    let base = b + n.off as u64;
    // (The pointer's two words in one read: the full path's two reads of consecutive words make
    // the same range and words.)
    let mut w = [0u32; 2];
    if base % 4 != 0 || !piece(rd, vals, n.from, b, n.off, &mut w) {
        return None;
    }
    let v = (w[0] as u64 | (w[1] as u64) << 32) & n.mask;
    vals.set(i, v);
    Some(v)
}

fn root_val<'a>(r: Root, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    match r {
        Root::User(k) => Some((*user.get(k as usize)? as u64) | ((*user.get(k as usize + 1)? as u64) << 32)),
        Root::Pc(o) => Some(code_base + o),
        Root::Pair(lo, hi, clear) => Some((*user.get(lo as usize)? & !clear) as u64 | (*user.get(hi as usize)? as u64 & 0xFFFF) << 32),
        Root::Node(i) => node_val(i as usize, nodes, vals, rd, user, code_base),
    }
}

fn eval_word<'a>(w: Word, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u32> {
    match w {
        Word::User(k) => user.get(k as usize).copied(),
        Word::Const(c) => Some(c),
        Word::Mem(r, off) => {
            let b = root_val(r, nodes, vals, rd, user, code_base)?;
            if vals.runs.is_none() {
                return rd.u32(b + off as u64);
            }
            // (As `Reader::u32`: one aligned word.)
            let mut w = [0u32; 1];
            ((b + off as u64) % 4 == 0 && piece(rd, vals, r, b, off, &mut w)).then_some(w[0])
        }
        Word::PtrLo(r, b) => Some((root_val(r, nodes, vals, rd, user, code_base)? + b as u64) as u32),
        Word::PtrHi(r, b) => Some(((root_val(r, nodes, vals, rd, user, code_base)? + b as u64) >> 32) as u32),
        Word::Bad => None,
        Word::Full(i, high) => match &nodes[i as usize].0 {
            Ptr::Words(w) => rd.eval(&w[high as usize], user),
            _ => None,
        },
    }
}

/// The lean preparation of a stage: its program, user data, stage kind and user-data layout,
/// and its template's content key (`super::tmpl_key`): Some when this path made it, None for
/// the full path.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(addr: u64, insts: &Arc<Local<Vec<rdna::Inst>>>, code_hash: u64, user: &[u32], stage: Stage, user_sgprs: u16, user_base: u16, tkey: u64) -> Option<Result<Prepared, String>> {
    if tkey == 0 || super::fmt_census_on() || super::super::slotcensus::on() || super::armed_census_on() {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let tally0 = if costs_on() { super::read_tally() } else { [0; 2] };
    let t0 = crate::hostarch::cycles();
    let r = RES_SPECS.with(|r| {
        let mut specs = r.borrow_mut();
        prepare_with(addr, insts, code_hash, user, stage, user_sgprs, user_base, tkey, &mut specs)
    });
    if r.is_some() {
        let c = crate::hostarch::cycles().wrapping_sub(t0);
        time(0, c);
        if stage == Stage::Fragment {
            pixel(0, c);
        }
        if costs_on() {
            let same = match &r {
                Some(Ok(p)) => note_same(addr, &p.reads),
                _ => [0; 3],
            };
            let t = super::read_tally();
            cost_note(addr, 0, c, same, [t[0] - tally0[0], t[1] - tally0[1]]);
        }
        if twice_on() {
            // The same preparation again on warm caches: what it costs without its misses.
            PHASE_FIRST.with(|c| c.set(false));
            let t1 = crate::hostarch::cycles();
            let r2 = RES_SPECS.with(|r| {
                let mut specs = r.borrow_mut();
                prepare_with(addr, insts, code_hash, user, stage, user_sgprs, user_base, tkey, &mut specs)
            });
            PHASE_FIRST.with(|c| c.set(true));
            if r2.is_some() {
                time(3, crate::hostarch::cycles().wrapping_sub(t1));
            }
        }
    }
    r
}

/// With `DS_LEAN_TWICE`: cycles of a lean preparation's phases [plan and reader, resources,
/// depth views and translation, scalar loads and SGPR data, result], and preparations timed.
static PHASES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    static PHASE_LOCAL: Cell<[u64; 6]> = const { Cell::new([0; 6]) };
    /// The preparation in progress is the first of the two (`DS_LEAN_TWICE`): its phases are timed.
    static PHASE_FIRST: Cell<bool> = const { Cell::new(true) };
}

/// `DS_LEAN_REPEATS=1`: [lean preparations, with the user data of the plan's last one on this
/// thread, of those with its words read too, of those with its translation too, the words alone].
static REPEATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `DS_LEAN_POS=1`: a census of lean preparations against the last one made for the same packet
/// (guest address) and plan, usually the previous frame's: [made, same user data, and same words
/// read, and same translation, same words and translation with other user data, first at their
/// packet]. The title rebuilds nearly the same command stream every frame (`DS_PM4_CENSUS`).
static POS_REPEATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// (packet address, plan) -> hashes of (user data, words read) and the translation.
static POS_LAST: parking_lot::Mutex<Option<std::collections::HashMap<(u64, u64), (u64, u64, u64)>>> = parking_lot::Mutex::new(None);

pub(in crate::gpu) fn pos_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_POS").ok().as_deref() == Some("1"))
}

fn fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100_0000_01b3))
}

fn pos_note(plan: u64, user: &[u32], words: &[u32], tr: u64) {
    let at = super::super::cp::packet_at();
    let now = (fnv(user), fnv(words), tr);
    let mut g = POS_LAST.lock();
    let m = g.get_or_insert_with(Default::default);
    POS_REPEATS[0].fetch_add(1, Ordering::Relaxed);
    match m.insert((at, plan), now) {
        None => {
            POS_REPEATS[5].fetch_add(1, Ordering::Relaxed);
        }
        Some(last) => {
            if last.0 == now.0 {
                POS_REPEATS[1].fetch_add(1, Ordering::Relaxed);
                if last.1 == now.1 {
                    POS_REPEATS[2].fetch_add(1, Ordering::Relaxed);
                    if last.2 == now.2 {
                        POS_REPEATS[3].fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else if last.1 == now.1 && last.2 == now.2 {
                POS_REPEATS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn repeats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_REPEATS").ok().as_deref() == Some("1"))
}

/// `DS_LEAN_TWICE=1` (a diagnosis): each lean preparation made twice, the second on warm caches
/// timed apart (`time` kind 3).
fn twice_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_TWICE").ok().as_deref() == Some("1"))
}

/// Cycles and preparations: [lean, full path with the lane off, full path for what the lane
/// left] (`time`).
static CYCLES: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

thread_local! {
    static CYC_LOCAL: Cell<[(u64, u64); 4]> = const { Cell::new([(0, 0); 4]) };
}

/// Adds one preparation's cycles to kind `k` (0 lean, 1 the full path with the lane off, 2 the
/// full path for what the lane left).
/// Pixel-stage preparations' cycles and count, lean (0) and on the full path (1), since the last
/// profile reset (`reset_cycles`), and the flip counter then: the status line's CPU per frame.
static PIXEL: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
static PIXEL_FLIP: AtomicU64 = AtomicU64::new(0);

/// Notes a pixel-stage preparation's cycles (`k` 0 lean, 1 full path): only while profiling
/// (`profile reset` .. `report`, `DS_STEP_LAPS`).
pub(super) fn pixel(k: usize, cycles: u64) {
    if !super::prep_laps_on() {
        return;
    }
    PIXEL[k][0].fetch_add(cycles, Ordering::Relaxed);
    PIXEL[k][1].fetch_add(1, Ordering::Relaxed);
}

fn pixel_line() -> String {
    let frames = super::super::FRAMES.load(Ordering::Relaxed).saturating_sub(PIXEL_FLIP.load(Ordering::Relaxed)).max(1);
    let hz = super::super::threadcpu::tsc_hz();
    let ms = |k: usize| PIXEL[k][0].load(Ordering::Relaxed) as f64 * 1e3 / hz / frames as f64;
    let n = |k: usize| PIXEL[k][1].load(Ordering::Relaxed) / frames;
    format!("    pixel-stage preparation CPU per frame over {frames} flips (`tune lean_chains` {}): {:.2} ms ({:.2} ms lean x {} a frame, {:.2} ms full path x {} a frame)\n", lean_chains(), ms(0) + ms(1), ms(0), n(0), ms(1), n(1))
}

pub(super) fn time(k: usize, cycles: u64) {
    CYC_LOCAL.with(|c| {
        let mut v = c.get();
        v[k].0 += cycles;
        v[k].1 += 1;
        if v[k].1 >= 4096 {
            CYCLES[k][0].fetch_add(v[k].0, Ordering::Relaxed);
            CYCLES[k][1].fetch_add(v[k].1, Ordering::Relaxed);
            v[k] = (0, 0);
        }
        c.set(v);
    });
}

/// `profile reset`: the cycle sums emptied.
pub fn reset_cycles() {
    for k in &CYCLES {
        for c in k {
            c.store(0, Ordering::Relaxed);
        }
    }
    for c in PHASES.iter().chain(REPEATS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    costs_reset();
    for c in PIXEL.iter().flatten() {
        c.store(0, Ordering::Relaxed);
    }
    PIXEL_FLIP.store(super::super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
}

#[allow(clippy::too_many_arguments)]
fn prepare_with(addr: u64, insts: &Arc<Local<Vec<rdna::Inst>>>, code_hash: u64, user: &[u32], stage: Stage, user_sgprs: u16, user_base: u16, tkey: u64, specs: &mut Vec<ResSpec>) -> Option<Result<Prepared, String>> {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::ShaderPrepare);
    let phases = twice_on() && PHASE_FIRST.with(|c| c.get());
    let mut tp = if phases { crate::hostarch::cycles() } else { 0 };
    let mut detail = super::super::timeline::detail_mark();
    let mut mark = |k: usize| {
        if detail.is_some() {
            const NAMES: [&str; 5] = ["prepare/plan and reader", "prepare/resources", "prepare/depth and translation", "prepare/scalar loads", "prepare/result"];
            super::super::timeline::detail_lap(detail, NAMES[k]);
            detail = super::super::timeline::detail_mark();
        }
        if phases {
            let t = crate::hostarch::cycles();
            PHASE_LOCAL.with(|c| {
                let mut v = c.get();
                v[k] += t.wrapping_sub(tp);
                c.set(v);
            });
            tp = t;
        }
    };
    let plan_key = code_hash ^ (user_sgprs as u64) << 48 ^ (user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    let lp = plan_for(plan_key, insts, stage)?;
    if !lp.ok {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        WHY[(lp.why as usize).min(WHY_NAMES.len() - 1)].fetch_add(1, Ordering::Relaxed);
        for b in (1..WHY_NAMES.len()).filter(|_| super::prep_laps_on()) {
            if lp.whys & (1 << b) != 0 {
                WHY_ALL[b].fetch_add(1, Ordering::Relaxed);
                if lp.whys.count_ones() == 1 {
                    WHY_ONLY[b].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        return None;
    }
    let map_gen = crate::mem::MAP_GEN.load(Ordering::Acquire);
    let images_gen = super::super::images::GPU_IMAGES_GEN.load(Ordering::Acquire);
    let mut rd = Reader::lean(addr, lp.hints.get());
    rd.load_spans();
    let nodes_ref = lp.nodes.borrow();
    let nodes: &[(Ptr, Node)] = &nodes_ref;
    let mut vals = ValsBack(Vals::take(nodes.len()));
    let code_base = addr;
    let nres = lp.res.len();
    let mut resources = pool::resolved(nres);
    let mut res_addrs = pool::addrs(nres);
    specs.clear();
    let mut picks: Vec<(usize, Vec<u32>)> = Vec::new();
    // (Learned tables, `lean_learned`: as the full path, `shaders::learned_rest`.)
    let mut learn = translate::Learn::No;
    let mut learned: Vec<(usize, Vec<u32>, u32)> = Vec::new();
    let mut bound_whole: Vec<usize> = Vec::new();
    let compute = stage == Stage::Compute;
    let mut specialized = 0u64;
    mark(0);
    let fail = |resources: Vec<Resolved>, res_addrs: Vec<Option<u64>>| {
        pool::put_resolved(resources);
        pool::put_addrs(res_addrs);
        STATS[3].fetch_add(1, Ordering::Relaxed);
    };
    if super::super::tune::lean_runs() != 0 {
        vals.use_runs(runs_of(&lp));
    }
    let mut first_base = 0u64;
    for (i, r) in lp.res.iter().enumerate() {
        let mut w = [0u32; 8];
        let src = match r.first {
            Some((root, off)) => match root_val(root, nodes, &mut vals, &mut rd, user, code_base) {
                Some(b) => {
                    first_base = b;
                    Some(b + off as u64)
                }
                None => {
                    FAIL_AT[0].fetch_add(1, Ordering::Relaxed);
                    fail(resources, res_addrs);
                    return None;
                }
            },
            None => None,
        };
        res_addrs.push(src);
        let n = r.n as usize;
        let block = r.block
            && match (src, r.first) {
                (Some(a), Some((root, off))) => a % 4 == 0 && piece(&mut rd, &mut vals, root, first_base, off, &mut w[..n]),
                (Some(a), None) => rd.read_into(a, &mut w[..n]),
                _ => false,
            };
        if !block && r.delegate {
            if super::resource_words(&mut rd, &lp.plan, i, Some(r.whole), user, &mut w).is_err() {
                FAIL_AT[1].fetch_add(1, Ordering::Relaxed);
                fail(resources, res_addrs);
                return None;
            }
        } else if !block {
            for k in 0..n {
                match eval_word(r.words[k], nodes, &mut vals, &mut rd, user, code_base) {
                    Some(x) => w[k] = x,
                    None => {
                        FAIL_AT[1].fetch_add(1, Ordering::Relaxed);
                        fail(resources, res_addrs);
                        return None;
                    }
                }
            }
        }
        match r.kind {
            ResKind::Buffer => {
                let mut v = Vsharp::decode(&w);
                if super::count_in_doubt(&v) {
                    v.num_records = super::believed_count(addr, &lp.plan, i, user, &v);
                }
                let (format, dst_sel) = if let Some(formatted) = r.runtime {
                    // (As the full path: its V# is in the program's registers, format included.)
                    if formatted { (translate::FORMAT_RT, 0) } else { (0, 0) }
                } else if lp.fmt_mask & (1 << i.min(63)) == 0 {
                    (0, 0)
                } else if compute && translate::rt_format_entry(v.format as u16) != 0 {
                    let want = (v.format as u32) << 16 | v.dst_sel as u32;
                    let fgen = super::FMT_GEN.with(|g| g.get());
                    let memo = lp.single.borrow()[i];
                    let single = match memo {
                        Some((f, g, ans)) if f == want && g == fgen => ans,
                        _ => {
                            let ans = super::single_format(code_hash, i, v.format, v.dst_sel);
                            let g2 = super::FMT_GEN.with(|g| g.get());
                            lp.single.borrow_mut()[i] = Some((want, g2, ans));
                            ans
                        }
                    };
                    if single {
                        if i < 64 {
                            specialized |= 1 << i;
                        }
                        (v.format, v.dst_sel)
                    } else {
                        (translate::FORMAT_RT, 0)
                    }
                } else {
                    (v.format, v.dst_sel)
                };
                specs.push(ResSpec::Buffer { format, dst_sel });
                resources.push(Resolved::Buffer(v));
            }
            ResKind::Global => {
                specs.push(ResSpec::Global);
                resources.push(Resolved::Global(w[0] as u64 | ((w[1] as u64) << 32), r.extent));
            }
            ResKind::Image => {
                let t = Tsharp::decode(&w);
                // (A picked T# naming no usable texture is a null image with its instructions'
                // dimension on the full path: left to it.)
                if r.delegate && !r.written && matches!(lp.plan.resources[i].dwords[0], Prov::Expr(_)) && (t.base == 0 || super::super::images::vk_format(t.format).is_none() || ImageDim::from_type(t.ty, t.depth).is_none()) {
                    FAIL_AT[2].fetch_add(1, Ordering::Relaxed);
                    fail(resources, res_addrs);
                    return None;
                }
                // (None bound, as the full path has it: `ResKind::Image` in `prepare`. The
                // dimension is known once that path met such a slot of this program.)
                let dim = ImageDim::from_type(t.ty, t.depth).filter(|_| t.base != 0);
                let none = dim.is_none() || !r.written && (t.is_fmask() || super::odd_null() && super::super::images::vk_format(t.format).is_none());
                if none {
                    let known = if !r.written || super::super::hal::caps().robust_null { super::table_dim_known(lp.key, i) } else { None };
                    let Some(dim) = known else {
                        FAIL_AT[2].fetch_add(1, Ordering::Relaxed);
                        fail(resources, res_addrs);
                        return None;
                    };
                    let (dim, class) = if r.written { (dim, translate::NumClass::Float) } else { super::null_shape(lp.key, i, dim) };
                    specs.push(ResSpec::Image { dim, class, depth: true, order: 0 });
                    resources.push(Resolved::Image(Tsharp::decode(&[0; 8])));
                    continue;
                }
                let Some(dim) = dim else { unreachable!("an image without a type is none") };
                let dim = if compute && matches!(t.ty, 9 | 10) && !r.written && lp.dim3 & super::low_bit(i) != 0 { ImageDim::D3OrD2 } else { dim };
                let dim = if matches!(dim, ImageDim::D2 | ImageDim::D2Array) && !r.written && super::dim_by_instructions() {
                    let bit = super::low_bit(i);
                    if lp.dim2.1 & bit != 0 {
                        ImageDim::D2Array
                    } else if lp.dim2.0 & bit != 0 {
                        ImageDim::D2
                    } else {
                        dim
                    }
                } else {
                    dim
                };
                let order = if r.written { super::super::images::shader_order(t.format, t.dst_sel) } else { 0 };
                specs.push(ResSpec::Image { dim, class: super::num_class(t.format), depth: true, order });
                resources.push(Resolved::Image(t));
            }
            ResKind::Sampler => {
                specs.push(ResSpec::Sampler);
                resources.push(Resolved::Sampler([w[0], w[1], w[2], w[3]]));
            }
            ResKind::ImageTable if r.table.is_some() => {
                // (The full path's own loop, `table_entries`: the same reads in the same order. A
                // table its records pick from, not listed whole, is left to the full path: its
                // picks walk the records.)
                let (facts, listed) = r.table.unwrap();
                let res = &lp.plan.resources[i];
                let sh = super::table_shape(res, &w);
                let whole = res.dwords.len() == 4 && !sh.cut;
                // (No pool here: a pool is a table the records pick from, left to the full path.)
                let arm = super::table_arm(r.learned, false, listed, whole, sh.cut, super::super::tune::learn_tables());
                if arm == super::TableArm::Records {
                    FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                    fail(resources, res_addrs);
                    return None;
                }
                let l = &res.layout;
                let offset = |k: u64| u32::try_from(l.start as i64 + l.stride as i64 * k as i64 - l.first() as i32 as i64).ok();
                // (A learned table not listed and cut: the entries learned so far, read now as the
                // full path reads them; a table still learning binds its list as it stands.)
                let mut number = 0;
                let picked: Option<Vec<u32>> = match arm {
                    super::TableArm::Whole => Some((0..sh.n).filter_map(offset).collect()),
                    super::TableArm::List => {
                        let (k, p) = super::learned_list(lp.key, res, i, &w);
                        number = k;
                        if learn == translate::Learn::No {
                            learn = translate::Learn::Tables;
                        }
                        Some(p)
                    }
                    _ => None,
                };
                let n = picked.as_ref().map_or(sh.n, |p| p.len() as u64);
                let tbase = if picked.is_some() { Vsharp::decode(&w).base } else { sh.tbase + l.start as u64 };
                match super::table_entries(&mut rd, res, i, tbase, l.stride as u64, n, sh.stop, sh.cut, picked.as_deref(), facts, addr, stage) {
                    Ok((entries, dim, class)) => {
                        specs.push(ResSpec::Image { dim, class, depth: false, order: 0 });
                        resources.push(Resolved::ImageTable(entries));
                        match picked {
                            Some(p) if r.learned => learned.push((i, p, number)),
                            Some(p) => picks.push((i, p)),
                            None if r.learned => bound_whole.push(i),
                            None => {}
                        }
                    }
                    Err(_) => {
                        FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                        fail(resources, res_addrs);
                        return None;
                    }
                }
            }
            ResKind::ImageTable => {
                FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                fail(resources, res_addrs);
                return None;
            }
        }
    }
    mark(1);
    // Depth views for the images comparison instructions sample.
    let mut cmp_images = 0u64;
    let mut cmp_depth = 0u64;
    if super::super::tune::cmp_emulate() && resources.iter().any(|r| matches!(r, Resolved::Image(_))) {
        cmp_images = lp.cmp;
        for (r, s) in resources.iter().zip(specs.iter_mut()) {
            if let (Resolved::Image(_), ResSpec::Image { depth, .. }) = (r, s) {
                *depth = false;
            }
        }
        if cmp_images != 0 {
            for (i, (r, s)) in resources.iter().zip(specs.iter_mut()).enumerate() {
                if let (Resolved::Image(t), ResSpec::Image { depth, .. }) = (r, s) {
                    if i < 64 && cmp_images & (1 << i) != 0 {
                        *depth = super::super::images::depth_view(t);
                        if *depth {
                            cmp_depth |= 1 << i;
                        }
                    }
                }
            }
        }
    }
    super::learned_rest(&lp.plan, learn, &picks, bound_whole, &mut resources, &mut learned);
    // The translation by template and resource specializations, and learning (`spec.learn`, part
    // of a translation's identity as on the full path).
    let found_tr = {
        let trs = lp.trs.borrow();
        trs.iter().position(|e| e.tkey == tkey && e.resources == *specs && e.tr.spec.learn == learn)
    };
    let Some(ti) = found_tr else {
        fail(resources, res_addrs);
        STATS[3].fetch_sub(1, Ordering::Relaxed);
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let _ = specialized;
    mark(2);
    let trs = lp.trs.borrow();
    let te = &trs[ti];
    if costs_on() {
        let plan = &te.tr.plan;
        let data = plan.loads.iter().zip(&plan.load_data).filter(|(_, d)| **d);
        let (dn, dw) = data.fold((0u32, 0u32), |(n, w), (l, _)| (n + 1, w + l.dwords));
        LAST_SHAPE.with(|c| c.set([lp.res.len() as u32, lp.res.iter().filter(|r| r.table.is_some()).count() as u32, te.loads.len() as u32, nodes.len() as u32, te.sgpr_dwords as u32, dn, dw]));
    }
    let tr = te.tr.clone();
    // Scalar-load data.
    let mut sgpr_data = pool::words(te.sgpr_dwords.max(translate::SGPR_DATA_USER as usize));
    sgpr_data.extend_from_slice(user);
    sgpr_data.resize(translate::SGPR_DATA_USER as usize, 0);
    let mut data_loads = pool::loads(te.loads.iter().filter(|l| l.data).count());
    for l in &te.loads {
        let start = sgpr_data.len();
        sgpr_data.resize(start + l.dwords as usize, 0);
        let Some(b) = root_val(l.from, nodes, &mut vals, &mut rd, user, code_base) else {
            // (The full path leaves the words zero and goes on; its unread ranges differ.)
            drop(trs);
            pool::put_words(sgpr_data);
            pool::put_loads(data_loads);
            FAIL_AT[4].fetch_add(1, Ordering::Relaxed);
            fail(resources, res_addrs);
            return None;
        };
        let word = rd.words.len();
        if !piece(&mut rd, &mut vals, l.from, b, l.off, &mut sgpr_data[start..]) {
            for k in 0..l.dwords as usize {
                sgpr_data[start + k] = rd.u32(b + l.off as u64 + 4 * k as u64).unwrap_or(0);
            }
        }
        if l.data && rd.words.len() == word + l.dwords as usize {
            data_loads.push(DataLoad { sgpr: start as u32, addr: b + l.off as u64, dwords: l.dwords, word: word as u32 });
        }
    }
    if costs_on() {
        let d: Vec<(u32, u64, u32)> = data_loads.iter().map(|l| (l.sgpr, l.addr, l.dwords)).collect();
        LAST_RUNS.with(|c| c.set(data_runs(&d)));
    }
    sgpr_data.resize(te.sgpr_dwords, 0);
    sgpr_data[te.code_base] = addr as u32;
    sgpr_data[te.code_base + 1] = (addr >> 32) as u32;
    for k in 0..te.nres {
        sgpr_data[te.res_info + translate::RES_INFO_DWORDS as usize * k + 3] = u32::MAX;
    }
    // (Whole tables' entry lists, as the full path writes them.)
    for (r, p) in &picks {
        let Some(at) = translate::pick_info_offset(&te.tr.plan, *r) else { continue };
        let list = &mut sgpr_data[at as usize..][..translate::IMAGE_TABLE_LEN as usize];
        list.fill(u32::MAX);
        list[..p.len()].copy_from_slice(p);
    }
    super::write_learned(&mut sgpr_data, &te.tr.plan, learn, &learned);
    for (k, r) in resources.iter().enumerate() {
        match r {
            Resolved::Image(t) => {
                sgpr_data[te.res_info + translate::RES_INFO_DWORDS as usize * k] = super::super::lodstats::info(t);
                super::super::lodstats::note(&t.raw);
            }
            // (As the full path: each entry's, in its table's slot; `table_entries` noted them.)
            Resolved::ImageTable(entries) => {
                let at = (translate::lod_info_offset(&te.tr.plan) + translate::IMAGE_TABLE_LEN * translate::table_slot(&te.tr.plan, k)) as usize;
                for (j, t) in entries.iter().enumerate().take(translate::IMAGE_TABLE_LEN as usize) {
                    sgpr_data[at + j] = t.as_ref().map(super::super::lodstats::info).unwrap_or(0);
                }
            }
            _ => {}
        }
    }
    drop(trs);
    mark(3);
    if pos_on() {
        pos_note(Arc::as_ptr(&lp.plan) as u64, user, &rd.words, Arc::as_ptr(&tr) as u64);
    }
    if repeats_on() {
        let mut last = lp.last.borrow_mut();
        let same_user = last.0.as_slice() == user;
        let same_words = last.1 == rd.words;
        let same_tr = last.2 == Arc::as_ptr(&tr) as u64;
        REPEATS[0].fetch_add(1, Ordering::Relaxed);
        if same_user {
            REPEATS[1].fetch_add(1, Ordering::Relaxed);
            if same_words {
                REPEATS[2].fetch_add(1, Ordering::Relaxed);
                if same_tr {
                    REPEATS[3].fetch_add(1, Ordering::Relaxed);
                }
            }
        } else if same_words {
            REPEATS[4].fetch_add(1, Ordering::Relaxed);
        }
        last.0.clear();
        last.0.extend_from_slice(user);
        last.1.clear();
        last.1.extend_from_slice(&rd.words);
        last.2 = Arc::as_ptr(&tr) as u64;
    }
    let used = [rd.reads.len() as u32, rd.words.len() as u32, 0];
    lp.hints.set(used);
    rd.save_spans();
    let Reader { reads, words, unread, chain_vals, .. } = rd;
    drop(nodes_ref);
    pool::put_addrs(chain_vals);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    let found = Arc::new(Found { insts: insts.clone(), tr, resources, res_addrs, reads, words, unread, data_loads });
    mark(4);
    if phases {
        PHASE_LOCAL.with(|c| {
            let mut v = c.get();
            v[5] += 1;
            if v[5] >= 4096 {
                for (a, b) in PHASES.iter().zip(v.iter()) {
                    a.fetch_add(*b, Ordering::Relaxed);
                }
                v = [0; 6];
            }
            c.set(v);
        });
    }
    Some(Ok(Prepared {
        stage,
        addr,
        found,
        sgpr_data,
        user: UserData::new(user),
        map_gen,
        images_gen,
        cmp_images,
        cmp_depth,
        code_hash,
        ahead: 1,
    }))
}

/// A joined run's first command as `join_items` compares later ones with it (`tune join`,
/// `Exec::join_fast`): its user data and, from the first later command on, what its plan's
/// pointer chains held.
pub(in crate::gpu) struct JoinFirst {
    pub user: [u32; 16],
    vals: [u64; MAX_NODES],
    have: u64,
    ready: bool,
}

impl JoinFirst {
    pub fn new(user: [u32; 16]) -> JoinFirst {
        JoinFirst { user, vals: [0; MAX_NODES], have: 0, ready: false }
    }
}

/// This command's chain values beside the first command's (`join_items`): a node whose
/// pointer is the first's holds the first's value without a read.
struct JNodes<'a> {
    vals: [u64; MAX_NODES],
    have: u64,
    same: u64,
    user: &'a [u32; 16],
    first: &'a JoinFirst,
}

fn jnode(i: usize, nodes: &[(Ptr, Node)], s: &mut JNodes, rd: &mut Reader, code_base: u64) -> Option<bool> {
    if s.have & (1 << i) != 0 {
        return Some(s.same & (1 << i) != 0);
    }
    let n = nodes[i].1;
    let (base, parent_same) = jroot(n.from, nodes, s, rd, code_base)?;
    let first_has = s.first.have & (1 << i) != 0;
    if parent_same {
        if !first_has {
            return None;
        }
        s.vals[i] = s.first.vals[i];
        s.have |= 1 << i;
        s.same |= 1 << i;
        return Some(true);
    }
    let a = base + n.off as u64;
    let mut w = [0u32; 2];
    if a % 4 != 0 || !rd.read_into(a, &mut w) {
        return None;
    }
    let v = (w[0] as u64 | (w[1] as u64) << 32) & n.mask;
    s.vals[i] = v;
    s.have |= 1 << i;
    let eq = first_has && v == s.first.vals[i];
    if eq {
        s.same |= 1 << i;
    }
    Some(eq)
}

/// A root's value and whether it is the first command's.
fn jroot(r: Root, nodes: &[(Ptr, Node)], s: &mut JNodes, rd: &mut Reader, code_base: u64) -> Option<(u64, bool)> {
    match r {
        Root::User(k) => {
            let k = k as usize;
            let (lo, hi) = (*s.user.get(k)?, *s.user.get(k + 1)?);
            let eq = s.first.user[k] == lo && s.first.user[k + 1] == hi;
            Some(((lo as u64) | ((hi as u64) << 32), eq))
        }
        Root::Pc(o) => Some((code_base + o, true)),
        Root::Pair(lo, hi, clear) => {
            let (l, h) = (*s.user.get(lo as usize)?, *s.user.get(hi as usize)?);
            let eq = s.first.user.get(lo as usize) == Some(&l) && s.first.user.get(hi as usize) == Some(&h);
            Some(((l & !clear) as u64 | (h as u64 & 0xFFFF) << 32, eq))
        }
        Root::Node(i) => {
            let same = jnode(i as usize, nodes, s, rd, code_base)?;
            Some((s.vals[i as usize], same))
        }
    }
}

fn jword(w: Word, nodes: &[(Ptr, Node)], s: &mut JNodes, rd: &mut Reader, code_base: u64) -> Option<u32> {
    match w {
        Word::User(k) => s.user.get(k as usize).copied(),
        Word::Const(c) => Some(c),
        Word::Mem(r, off) => {
            let (b, _) = jroot(r, nodes, s, rd, code_base)?;
            rd.u32(b + off as u64)
        }
        Word::PtrLo(r, b) => Some((jroot(r, nodes, s, rd, code_base)?.0 + b as u64) as u32),
        Word::PtrHi(r, b) => Some(((jroot(r, nodes, s, rd, code_base)?.0 + b as u64) >> 32) as u32),
        // (Joins take no plan with word nodes, `join_items`.)
        Word::Bad | Word::Full(..) => None,
    }
}

/// `DS_JOIN_KEYS=1` (a census, `Exec::join_keys_note`): whether a joined command's own data
/// repeats across frames.
pub(in crate::gpu) fn join_keys_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_JOIN_KEYS").ok().as_deref() == Some("1"))
}

thread_local! {
    /// `DS_JOIN_KEYS`: a hash of the scalar loads the last `join_items` read under differing
    /// pointers.
    static JOIN_CONTENT: Cell<u64> = const { Cell::new(0) };
}

/// `DS_JOIN_KEYS`: the last `join_items`' hash of the loads it read.
pub(in crate::gpu) fn join_content() -> u64 {
    JOIN_CONTENT.with(|c| c.get())
}

/// `tune join` (`Exec::join_fast`): the part of a compute stage's preparation that differs
/// from its run's first command (`first`, its translation and resources; `jf`). A pointer
/// that is the first command's is taken to hold what it held then (checked on the title's
/// commands: equal roots gave equal resources and loads in every case, FINDINGS.md
/// 2026-11-17 midday), so only the chains under differing pointers are read. `block`: the
/// first command's SGPR data, into which this command's user words and the loads under
/// differing pointers are written. `items`: the resources resolved here (read-only buffers
/// of the first's format where the translation depends on it). `reads`: what was read.
/// The mask of those resources; None: not on this path (no compiled plan or translation on
/// this thread, something unreadable, a differing resource that is written or no buffer,
/// another format): the full preparation runs.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu) fn join_items(addr: u64, code_hash: u64, user: &[u32; 16], user_sgprs: u16, user_base: u16, first: &Found, jf: &mut JoinFirst, block: &mut [u32], items: &mut Vec<(usize, Resolved)>, reads: &mut Vec<(u64, u64)>) -> Option<u64> {
    let plan_key = code_hash ^ (user_sgprs as u64) << 48 ^ (user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    let lp = plan_for(plan_key, &first.insts, Stage::Compute)?;
    if !lp.ok {
        return None;
    }
    let trs = lp.trs.borrow();
    let te = trs.iter().find(|e| Arc::ptr_eq(&e.tr, &first.tr))?;
    let nodes_ref = lp.nodes.borrow();
    let nodes: &[(Ptr, Node)] = &nodes_ref;
    if te.sgpr_dwords != block.len() || nodes.len() > MAX_NODES || nodes.iter().any(|(_, n)| n.words.is_some()) || lp.res.len() != first.resources.len() {
        return None;
    }
    let put = |rd: Reader| -> (Vec<(u64, u64)>, bool) {
        let Reader { reads, words, unread, chain_vals, .. } = rd;
        let ok = unread.is_empty();
        pool::put_words(words);
        pool::put_pairs(unread);
        pool::put_addrs(chain_vals);
        (reads, ok)
    };
    // The first command's chain values, once a run.
    if !jf.ready {
        let mut v = ValsBack(Vals::take(nodes.len()));
        let mut rd0 = Reader::lean(addr, [0; 3]);
        rd0.load_spans();
        jf.have = 0;
        for i in 0..nodes.len() {
            if let Some(x) = node_val(i, nodes, &mut v, &mut rd0, &jf.user, addr) {
                jf.vals[i] = x;
            }
        }
        for i in 0..nodes.len() {
            if v.get(i).is_some() {
                jf.have |= 1 << i;
            }
        }
        jf.ready = true;
        pool::put_pairs(put(rd0).0);
    }
    let mut rd = Reader::lean(addr, lp.hints.get());
    rd.load_spans();
    let mut s = JNodes { vals: [0; MAX_NODES], have: 0, same: 0, user, first: jf };
    let out = join_items_in(addr, &lp, nodes, te, first, &mut s, &mut rd, block, items);
    rd.save_spans();
    let (r, ok) = put(rd);
    reads.clear();
    reads.extend_from_slice(&r);
    pool::put_pairs(r);
    if ok {
        out
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn join_items_in(addr: u64, lp: &LeanPlan, nodes: &[(Ptr, Node)], te: &TrEntry, first: &Found, s: &mut JNodes, rd: &mut Reader, block: &mut [u32], items: &mut Vec<(usize, Resolved)>) -> Option<u64> {
    let mut mask = 0u64;
    items.clear();
    for (i, r) in lp.res.iter().enumerate() {
        let n = r.n as usize;
        // The first command's when every pointer and user word of its descriptor is.
        let mut same = true;
        let src = match r.first {
            Some((root, off)) => {
                let (b, sm) = jroot(root, nodes, s, rd, addr)?;
                same &= sm;
                Some(b + off as u64)
            }
            None => None,
        };
        for k in 0..n {
            match r.words[k] {
                Word::User(u) => same &= s.user.get(u as usize) == s.first.user.get(u as usize),
                Word::Const(_) => {}
                Word::Mem(rt, _) | Word::PtrLo(rt, _) | Word::PtrHi(rt, _) => same &= jroot(rt, nodes, s, rd, addr)?.1,
                Word::Bad | Word::Full(..) => return None,
            }
        }
        if same {
            continue;
        }
        if i >= 64 || r.written || !matches!(r.kind, ResKind::Buffer | ResKind::Global) {
            return None;
        }
        let mut w = [0u32; 8];
        let block_read = r.block && src.is_some_and(|b| rd.read_into(b, &mut w[..n]));
        if !block_read {
            for k in 0..n {
                w[k] = jword(r.words[k], nodes, s, rd, addr)?;
            }
        }
        if r.kind == ResKind::Buffer {
            let mut v = Vsharp::decode(&w);
            if super::count_in_doubt(&v) {
                v.num_records = super::believed_count(addr, &lp.plan, i, &s.user[..], &v);
            }
            if lp.fmt_mask & (1 << i) != 0 {
                match first.resources.get(i) {
                    Some(Resolved::Buffer(f)) if f.format == v.format && f.dst_sel == v.dst_sel => {}
                    _ => return None,
                }
            }
            items.push((i, Resolved::Buffer(v)));
        } else {
            items.push((i, Resolved::Global(w[0] as u64 | ((w[1] as u64) << 32), r.extent)));
        }
        mask |= 1 << i;
    }
    // This command's user words, and the loads under differing pointers.
    if block.len() < translate::SGPR_DATA_USER as usize {
        return None;
    }
    block[..16].copy_from_slice(&s.user[..]);
    let mut at = translate::SGPR_DATA_USER as usize;
    let keys = join_keys_on();
    let mut content = 0u64;
    for l in &te.loads {
        let n = l.dwords as usize;
        let (b, sm) = jroot(l.from, nodes, s, rd, addr)?;
        if at + n > block.len() {
            return None;
        }
        if !sm {
            let a = b + l.off as u64;
            if !rd.read_into(a, &mut block[at..at + n]) {
                for k in 0..n {
                    block[at + k] = rd.u32(a + 4 * k as u64).unwrap_or(0);
                }
            }
            if keys {
                for &w in &block[at..at + n] {
                    content = (content ^ w as u64).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
                }
            }
        }
        at += n;
    }
    if keys {
        JOIN_CONTENT.with(|c| c.set(content));
    }
    Some(mask)
}

/// After the full path prepared a stage that this path left to it: its translation recorded
/// for the template and resource specializations, when the translation is the one the full
/// path finds for that specialization (not a run-time variant standing in for one).
pub(super) fn learn(p: &Prepared, spec: &Spec, tkey: u64) {
    if tkey == 0 || p.tr.spec.resources != spec.resources || p.tr.spec.learn != spec.learn {
        return;
    }
    let plan_key = p.code_hash ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(p.code_hash);
    let s = slot(plan_key);
    let wide_mode = lane_mode();
    let Some(lp) = PLANS.with(|t| t.borrow().get(s).and_then(|e| e.as_ref().filter(|q| q.key == plan_key && q.wide_mode == wide_mode).cloned())) else { return };
    if !lp.ok {
        return;
    }
    let mut trs = lp.trs.borrow_mut();
    if trs.iter().any(|e| e.tkey == tkey && e.resources == spec.resources && e.tr.spec.learn == p.tr.spec.learn) {
        return;
    }
    let loads = {
        let mut nodes = lp.nodes.borrow_mut();
        match compile_loads(&p.tr.plan, &mut nodes) {
            Some(l) => l,
            None => return,
        }
    };
    let e = TrEntry {
        tkey,
        resources: spec.resources.clone(),
        tr: p.found.tr.clone(),
        loads,
        sgpr_dwords: translate::sgpr_data_dwords(&p.tr.plan) as usize,
        code_base: translate::code_base_offset(&p.tr.plan) as usize,
        res_info: translate::res_info_offset(&p.tr.plan) as usize,
        nres: p.tr.plan.resources.len(),
    };
    lp.learned.set(lp.learned.get() + 1);
    if trs.len() < TRS_PER_PLAN {
        trs.push(e);
    } else {
        let k = lp.next.get() % TRS_PER_PLAN;
        lp.next.set(k + 1);
        trs[k] = e;
    }
}

/// `DS_LEAN_CHECK=1`: the lean preparation against the full path's; false (logged, the first
/// 40) when they differ. `second`: a second lean preparation after a difference (one in the
/// words alone that this one does not show is the title's data read twice moments apart).
pub(super) fn compare(a: &Prepared, b: &Prepared, second: bool) -> bool {
    if !second && (STATS[5].fetch_add(1, Ordering::Relaxed) + 1) & 0xF_FFFF == 0 {
        crate::info!("{}", check_line());
    }
    let diffs = differences(a, b);
    if diffs.is_empty() {
        if second {
            STATS[7].fetch_add(1, Ordering::Relaxed);
        }
        return true;
    }
    if STATS[6 + 2 * second as usize].fetch_add(1, Ordering::Relaxed) < 40 {
        crate::info!("lean check: {:?} {:#x}: the {} lean preparation differs in {}", a.stage, a.addr, if second { "second" } else { "first" }, diffs.join(", "));
    }
    false
}

/// Of the differences left after the second lean read: [gone when both were made again (the
/// title's writes), there every time (a wrong rule)].
static SETTLED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `DS_LEAN_CHECK=1`: a difference left after the second lean read, both preparations made again:
/// `agreed` when they were the same once.
pub(super) fn settled(b: &Prepared, agreed: bool) {
    let n = SETTLED[!agreed as usize].fetch_add(1, Ordering::Relaxed);
    if !agreed && n < 40 {
        crate::warn!("lean check: {:?} {:#x}: the lean preparation differs EVERY time: a wrong rule", b.stage, b.addr);
    }
}

/// `DS_LEAN_CHECK=1`'s counts so far (logged every 2^20 checks).
fn check_line() -> String {
    let [made, first, _, second] = [5, 6, 7, 8].map(|k: usize| STATS[k].load(Ordering::Relaxed));
    let [gone, every] = SETTLED.each_ref().map(|c| c.load(Ordering::Relaxed));
    format!("lean check: {made} preparations made both ways, {first} differing, {second} still at a second lean read; made again: {gone} the same (the title was writing), {every} differing every time; data loads the same but at other places in the words read {}", ORDER_ONLY.load(Ordering::Relaxed))
}

/// Whether the two preparations are the same.
pub(super) fn same(a: &Prepared, b: &Prepared) -> bool {
    differences(a, b).is_empty()
}

/// The bytes read ranges cover, as sorted disjoint ranges (the same reads in another order, or a
/// word read twice, cover the same).
fn covered(r: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = r.iter().map(|&(a, n)| (a, a + n)).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, e) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(e),
            _ => out.push((a, e)),
        }
    }
    out
}

/// The same scalar loads into the same SGPRs from the same addresses with the same words, wherever
/// in its preparation's words each one's are (`DataLoad::word` is a place in them: another read
/// order moves it). Counted (`ORDER_ONLY`) when that alone told them apart.
fn same_data_loads(a: &Prepared, b: &Prepared) -> bool {
    let words = |p: &Prepared, l: &super::DataLoad| p.words.get(l.word as usize..(l.word + l.dwords) as usize).map(|w| w.to_vec());
    let same = a.data_loads.len() == b.data_loads.len()
        && a.data_loads.iter().zip(&b.data_loads).all(|(x, y)| (x.sgpr, x.addr, x.dwords) == (y.sgpr, y.addr, y.dwords) && words(a, x) == words(b, y));
    if same {
        ORDER_ONLY.fetch_add(1, Ordering::Relaxed);
    }
    same
}

/// Checked preparations whose read ranges, words or data loads' places in the words differed
/// only by the order of the reads (the same bytes, words and loads).
static ORDER_ONLY: AtomicU64 = AtomicU64::new(0);

/// The words read by address (in `reads`' order; a word read twice: its last value).
fn by_addr(reads: &[(u64, u64)], words: &[u32]) -> std::collections::BTreeMap<u64, u32> {
    let mut m = std::collections::BTreeMap::new();
    let mut it = words.iter();
    for &(a, n) in reads {
        for k in 0..n / 4 {
            if let Some(&w) = it.next() {
                m.insert(a + 4 * k, w);
            }
        }
    }
    m
}

fn differences(a: &Prepared, b: &Prepared) -> Vec<&'static str> {
    let same_tr = Arc::ptr_eq(&a.found.tr.0, &b.found.tr.0) || a.tr.spec == b.tr.spec;
    [
        (!same_tr, "translation"),
        (a.resources != b.resources, "resources"),
        (a.res_addrs != b.res_addrs, "resource addresses"),
        (a.reads != b.reads && covered(&a.reads) != covered(&b.reads), "reads"),
        (a.words != b.words && by_addr(&a.reads, &a.words) != by_addr(&b.reads, &b.words), "words"),
        (a.unread != b.unread, "unread"),
        (a.data_loads != b.data_loads && !same_data_loads(a, b), "data loads"),
        (a.sgpr_data != b.sgpr_data, "sgpr data"),
        (a.cmp_images != b.cmp_images || a.cmp_depth != b.cmp_depth, "compared images"),
        (a.user != b.user, "user data"),
    ]
    .into_iter()
    .filter(|x| x.0)
    .map(|x| x.1)
    .collect()
}

/// Status line ("" before any lean preparation).
pub fn status() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let hz = super::super::threadcpu::tsc_hz();
    let per = |k: usize| {
        let (c, n) = (CYCLES[k][0].load(Ordering::Relaxed), CYCLES[k][1].load(Ordering::Relaxed));
        if n == 0 { "-".to_string() } else { format!("{:.0} ns ({n})", c as f64 * 1e9 / hz / n as f64) }
    };
    let ph: Vec<u64> = PHASES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let phase_line = if ph[5] == 0 {
        String::new()
    } else {
        let ns = |c: u64| c as f64 * 1e9 / hz / ph[5] as f64;
        format!(
            "    lean preparation by phase (`DS_LEAN_TWICE`, {} timed): plan and reader {:.0} ns, resources {:.0}, depth views and translation {:.0}, scalar loads and SGPR data {:.0}, result {:.0}
",
            ph[5], ns(ph[0]), ns(ph[1]), ns(ph[2]), ns(ph[3]), ns(ph[4])
        )
    };
    let r: Vec<u64> = REPEATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let phase_line = if r[0] == 0 {
        phase_line
    } else {
        phase_line
            + &format!(
                "    lean preparations repeating the plan's last one on their thread (`DS_LEAN_REPEATS`): {} made, same user data {}, and same words read {}, and same translation {}; same words with other user data {}
",
                r[0], r[1], r[2], r[3], r[4]
            )
    };
    let p: Vec<u64> = POS_REPEATS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    let phase_line = if p[0] == 0 {
        phase_line
    } else {
        phase_line
            + &format!(
                "    lean preparations against the last one at their packet (`DS_LEAN_POS`): {} made ({} first there), same user data {}, and same words read {}, and same translation {}; same words and translation with other user data {}\n",
                p[0], p[5], p[1], p[2], p[3], p[4]
            )
    };
    let timing = pixel_line() + &costs_line() + &runs_line() + &phase_line + &format!("    stage preparation cycles (since the last profile reset): lean {}, full path with the lane off {}, full path for what the lane left {}, lean again on warm caches {}
", per(0), per(1), per(2), per(3));
    if s.iter().all(|&x| x == 0) {
        return timing;
    }
    let why: Vec<String> = (1..WHY_NAMES.len()).map(|k| format!("{} {} (in all {}, the only one {})", WHY_NAMES[k], WHY[k].load(Ordering::Relaxed), WHY_ALL[k].load(Ordering::Relaxed), WHY_ONLY[k].load(Ordering::Relaxed))).collect();
    format!(
        "    lean stage preparations (`tune lean`; unsupported by reason: {}): {} made here, left to the full path: {} unsupported plans, {} translations not in the table, {} unreadable or unevaluable ({}), {} diagnoses; checked {}, differing {} (equal at a second lean read {}, still differing {})\n",
        why.join(", "),
        s[0], s[1], s[2], s[3],
        FAIL_NAMES.iter().zip(&FAIL_AT).map(|(n, c)| format!("{n} {}", c.load(Ordering::Relaxed))).collect::<Vec<_>>().join(", "),
        s[4], s[5], s[6], s[7], s[8]
    ) + &timing
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::analysis::Shared;

    /// Guest memory for the chains: at `a` 70 pointers (to 16-byte records at `a + 0x1000`, whose
    /// first two words are the record's number times 3, plus 1 and 2), at `a + 0x2000` the two
    /// words of `a + 0x1000`. Mapped and written once: the tests that share it run on any thread.
    fn memory() -> u64 {
        static ONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *ONCE.get_or_init(map_memory)
    }

    fn map_memory() -> u64 {
        crate::mem::reserve_guest_range().unwrap();
        let a = crate::mem::GUEST_BASE + 0x0310_0000;
        let len = 4 * crate::mem::PAGE;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
        crate::mem::MEM.lock().map(a, len, crate::mem::VmaKind::Internal, prot, 0, 0, "lean chains test").unwrap();
        unsafe {
            for i in 0..70u64 {
                *((a + 8 * i) as *mut u64) = a + 0x1000 + 16 * i;
                *((a + 0x1000 + 16 * i) as *mut u32) = 3 * i as u32 + 1;
                *((a + 0x1004 + 16 * i) as *mut u32) = 3 * i as u32 + 2;
            }
            *((a + 0x2000) as *mut u64) = a + 0x1000;
        }
        a
    }

    /// 70 pointers read from the user pointer, each followed one step further (140 nodes, past
    /// the lane's old cap of 48), one made of two words read from memory and a pointer read
    /// through it, and a chain equal to the first one, made anew.
    fn chains() -> Vec<Ptr> {
        let user = Shared::new(Ptr::User(0));
        let mut v: Vec<Ptr> = (0..70u32).map(|i| Ptr::Mem(Shared::new(Ptr::Mem(user.clone(), 8 * i)), 0)).collect();
        let words = Ptr::Words(Shared::new([Prov::Mem(Ptr::User(0), 0x2000), Prov::Mem(Ptr::User(0), 0x2004)]));
        v.push(Ptr::Mem(Shared::new(words.clone()), 16 * 5));
        v.push(words);
        v.push(Ptr::Mem(Shared::new(Ptr::Mem(Shared::new(Ptr::User(0)), 0)), 0));
        v
    }

    /// The covered bytes and values of the full path's reader against the lean nodes' (one
    /// preparation each), and the node count.
    fn both(a: u64) -> (Vec<Option<u64>>, Vec<Option<u64>>, Vec<(u64, u64)>, Vec<(u64, u64)>, usize) {
        let user = [a as u32, (a >> 32) as u32];
        let ch = chains();
        let mut full = Reader::new(0);
        let want: Vec<Option<u64>> = ch.iter().map(|p| full.ptr(p, &user)).collect();
        let mut nodes = Build::default();
        let roots: Vec<Root> = ch.iter().map(|p| root_of(p, &mut nodes).expect("compiled")).collect();
        let nodes = nodes.v;
        let mut vals = ValsBack(Vals::take(nodes.len()));
        let mut rd = Reader::lean(0, [0; 3]);
        let got: Vec<Option<u64>> = roots.iter().map(|&r| root_val(r, &nodes, &mut vals, &mut rd, &user, 0)).collect();
        (want, got, covered(&full.reads), covered(&rd.reads), nodes.len())
    }

    #[test]
    fn runs_join_close_pieces_of_one_base_and_leave_lone_ones() {
        use super::{RunPlan, RUN_GAP};
        let p = RunPlan::new((0, 0), 2, vec![
            (Root::Node(0), 8, 4),
            (Root::Node(0), 0, 8),
            (Root::Node(0), 200, 4),
            (Root::User(2), 0, 16),
            (Root::User(2), 16 + RUN_GAP, 8),
            (Root::User(4), 0, 4),
            (Root::User(4), 4 + RUN_GAP + 4, 4),
            (Root::Pc(0x40), 0, 4),
            (Root::Node(1), 2, 4),
            (Root::Node(1), 6, 4),
        ]);
        // Node 0: [0, 12) a run, 200 alone; user pair 2: one run across a gap of RUN_GAP; user
        // pair 4: too far apart; the program's own data: one piece; node 1: not aligned.
        assert_eq!(p.spans, vec![(0, 12, 0), (0, 16 + RUN_GAP + 8, 3)]);
        assert_eq!(p.words, 3 + (24 + RUN_GAP as usize) / 4);
        assert_eq!(p.find(Root::Node(0), 4, 8), Some(0));
        assert_eq!(p.find(Root::Node(0), 8, 8), None, "past the run's end");
        assert_eq!(p.find(Root::Node(0), 200, 4), None);
        assert_eq!(p.find(Root::User(2), 16 + RUN_GAP, 8), Some(1));
        assert_eq!(p.find(Root::User(4), 0, 4), None);
        assert_eq!(p.find(Root::Pc(0x40), 0, 4), None);
    }

    /// Values reading with the runs of `pieces`.
    fn run_vals(pieces: Vec<(Root, u32, u32)>) -> ValsBack {
        let mut vals = ValsBack(Vals::take(1));
        vals.use_runs(Rc::new(super::RunPlan::new((0, 0), 1, pieces)));
        vals
    }

    #[test]
    fn pieces_read_from_a_run_note_only_their_own_words() {
        let mut vals = run_vals(vec![(Root::User(0), 0, 8), (Root::User(0), 8, 4), (Root::User(0), 32, 4)]);
        // (The chain tests' records: words 0, 1 of record k are 3k + 1, 3k + 2.)
        let b = memory() + 0x1000;
        let mut rd = Reader::lean(0, [0; 3]);
        let mut one = Reader::lean(0, [0; 3]);
        let (mut w, mut w1) = ([0u32; 2], [0u32; 1]);
        assert!(super::piece(&mut rd, &mut vals, Root::User(0), b, 0, &mut w));
        assert!(super::piece(&mut rd, &mut vals, Root::User(0), b, 32, &mut w1));
        assert_eq!((w, w1), ([1, 2], [7]));
        assert_eq!(vals.run_at[0], vals.stamp, "read as a run");
        assert!(one.read_into(b, &mut [0; 2]) && one.read_into(b + 32, &mut [0; 1]));
        // The gap between them (bytes 8-32) was read with the run but is not noted.
        assert_eq!((rd.reads.clone(), rd.words.clone()), (one.reads.clone(), one.words.clone()));
        assert_eq!(rd.reads, vec![(b, 8), (b + 32, 4)]);
    }

    #[test]
    fn a_forwarded_copy_in_a_run_has_its_pieces_read_one_by_one() {
        let mut vals = run_vals(vec![(Root::User(0), 0, 8), (Root::User(0), 16, 16), (Root::User(0), 32, 4)]);
        // (A page of the chain tests' memory nothing else reads: zeros.)
        let b = memory() + 0x3000;
        let _turn = crate::gpu::forward::TEST_TURN.lock();
        crate::gpu::forward::enable_here();
        let id = crate::gpu::forward::add_cp(b + 16, vec![7, 8, 9, 10], "test");
        let mut rd = Reader::lean(0, [0; 3]);
        let (mut a, mut c, mut d) = ([0u32; 2], [0u32; 4], [0u32; 1]);
        let ok = super::piece(&mut rd, &mut vals, Root::User(0), b, 0, &mut a)
            && super::piece(&mut rd, &mut vals, Root::User(0), b, 16, &mut c)
            && super::piece(&mut rd, &mut vals, Root::User(0), b, 32, &mut d);
        crate::gpu::forward::drop_entries(&[id]);
        assert!(ok);
        assert_eq!(vals.run_bad[0], vals.stamp, "the run refused");
        // Each piece as `read_into` reads it: the forwarded words where the copy lies, guest
        // memory beside it.
        assert_eq!((a, c, d), ([0, 0], [7, 8, 9, 10], [0]));
    }

    #[test]
    fn data_loads_merge_into_guest_runs_and_into_copies_only_when_both_sides_follow_on() {
        use super::data_runs;
        // (SGPR dword, guest address, dwords): two loads consecutive on both sides are one copy.
        assert_eq!(data_runs(&[(0, 0x1000, 4), (4, 0x1010, 4)]), [1, 1]);
        // Consecutive in guest memory, not in the SGPR data: one run, two copies.
        assert_eq!(data_runs(&[(0, 0x1000, 4), (8, 0x1010, 4)]), [1, 2]);
        // Out of order in the plan but adjacent in memory: one guest run, two copies.
        assert_eq!(data_runs(&[(0, 0x1010, 4), (4, 0x1000, 4)]), [1, 2]);
        // Overlapping loads merge; a gap makes a second run.
        assert_eq!(data_runs(&[(0, 0x1000, 8), (8, 0x1010, 4), (12, 0x2000, 2)]), [2, 3]);
        assert_eq!(data_runs(&[]), [0, 0]);
    }

    #[test]
    fn words_at_the_last_preparations_addresses_are_counted_once_each() {
        use super::covered_words;
        // (Ranges as (address, bytes), sorted; partial overlaps count the shared words only.)
        assert_eq!(covered_words(&[(0x1000, 16)], &[(0x1000, 16)]), 4);
        assert_eq!(covered_words(&[(0x1000, 16)], &[(0x1008, 16)]), 2);
        assert_eq!(covered_words(&[(0x1000, 16), (0x2000, 8)], &[(0x0ff0, 0x20), (0x2004, 4), (0x3000, 4)]), 5);
        assert_eq!(covered_words(&[(0x1000, 16)], &[]), 0);
        assert_eq!(covered_words(&[(0x1000, 4), (0x1010, 4)], &[(0x1000, 0x20)]), 2);
        // A long range first, then a short one inside it that ends before the next read starts.
        assert_eq!(covered_words(&[(0x1100, 4)], &[(0x1000, 0x200), (0x1010, 4)]), 1);
        // Overlapping reads on either side: each word once (never more than the words read).
        assert_eq!(covered_words(&[(0x1000, 16), (0x1004, 8)], &[(0x1000, 8), (0x1000, 16)]), 4);
    }

    #[test]
    fn an_image_tables_arm_is_the_one_the_full_paths_conditions_chose() {
        use super::super::{table_arm, TableArm};
        // (The full path's conditions before `table_arm`: picks when listed and no pool, all
        // offsets if listed whole; else the learned list for a pool or a cut learned table with
        // learning on; else bound whole when learned.)
        for bits in 0..64u32 {
            let [learn, pool, listed, whole, cut, on] = std::array::from_fn(|k| bits >> k & 1 == 1);
            let lt = on as u64 * 2;
            let picked = (listed && !pool).then_some(whole);
            let list = picked.is_none() && (pool || cut && learn && lt > 0);
            let want = match picked {
                Some(true) => TableArm::Whole,
                Some(false) => TableArm::Records,
                None if list => TableArm::List,
                None if learn => TableArm::BoundWhole,
                None => TableArm::Plain,
            };
            assert_eq!(table_arm(learn, pool, listed, whole, cut, lt), want, "{bits:06b}");
        }
        // (What the lane takes: a learned table cut and unlisted binds the learned list, listed
        // whole all its offsets, whole and unlisted bound whole; picked by records it is left.)
        assert_eq!(table_arm(true, false, false, false, true, 2), TableArm::List);
        assert_eq!(table_arm(true, false, true, true, false, 2), TableArm::Whole);
        assert_eq!(table_arm(true, false, false, true, false, 2), TableArm::BoundWhole);
        assert_eq!(table_arm(true, false, true, false, true, 2), TableArm::Records);
        assert_eq!(table_arm(true, false, false, false, true, 0), TableArm::BoundWhole);
    }

    #[test]
    fn wide_plans_and_pointers_of_words_read_what_the_full_path_reads() {
        let a = memory();
        assert!(crate::gpu::tune::set("lean_chains", 1));
        let (want, got, full_reads, lean_reads, n) = both(a);
        assert_eq!(want, got);
        assert!(got.iter().all(|v| v.is_some()));
        assert_eq!(got[5], Some((16 | 17u64 << 32) as u64));
        assert_eq!(got[71], Some(a + 0x1000));
        // (Record 5's two words, read through the pointer of two words.)
        assert_eq!(got[70], got[5]);
        assert_eq!(full_reads, lean_reads, "the same bytes read");
        // (Equal chains are one node: 70 x 2, the word pointer, the pointer read through it.)
        assert_eq!(n, 142);
        // A second preparation on the thread's arrays: values of the first are not taken.
        let (_, again, _, _, _) = both(a);
        assert_eq!(again, got);

        // With the old limits: the pointer of two words and the 49th node are refused, by reason.
        assert!(crate::gpu::tune::set("lean_chains", 0));
        let ch = chains();
        let mut nodes = Build::default();
        ROOT_FAIL.with(|c| c.set(0));
        assert!(root_of(&ch[71], &mut nodes).is_none());
        assert_eq!(ROOT_FAIL.with(|c| c.get()), 1);
        let mut nodes = Build::default();
        ROOT_FAIL.with(|c| c.set(0));
        assert!(ch.iter().take(70).map(|p| root_of(p, &mut nodes)).any(|r| r.is_none()));
        assert_eq!(ROOT_FAIL.with(|c| c.get()), 2);
        assert_eq!(nodes.len(), MAX_NODES);
    }

    /// A pointer whose low word is an expression (user word 0 plus 0x1000) and whose high word is
    /// user word 1, followed one step: its expression is made by the full path's evaluator, with
    /// the value and the bytes read as the full path's.
    #[test]
    fn a_pointer_of_an_expression_word_reads_what_the_full_path_reads() {
        use rdna::analysis::{BinOp, Expr};
        let a = memory();
        assert!(crate::gpu::tune::set("lean_chains", 1));
        let user = [a as u32, (a >> 32) as u32];
        let lo = Prov::Expr(Shared::new(Expr::Bin(BinOp::Add, Shared::new(Expr::Leaf(Prov::User(0))), Shared::new(Expr::Leaf(Prov::Const(0x1000))))));
        let words = Shared::new(Ptr::Words(Shared::new([lo, Prov::User(1)])));
        let ch = [Ptr::Mem(words.clone(), 16), (*words).clone()];
        let mut full = Reader::new(0);
        let want: Vec<Option<u64>> = ch.iter().map(|p| full.ptr(p, &user)).collect();
        let mut nodes = Build::default();
        let roots: Vec<Root> = ch.iter().map(|p| root_of(p, &mut nodes).expect("compiled")).collect();
        assert!(nodes.iter().any(|(_, n)| matches!(n.words, Some((Word::Full(_, false), Word::User(1))))));
        let nodes = nodes.v;
        let mut vals = ValsBack(Vals::take(nodes.len()));
        let mut rd = Reader::lean(0, [0; 3]);
        let got: Vec<Option<u64>> = roots.iter().map(|&r| root_val(r, &nodes, &mut vals, &mut rd, &user, 0)).collect();
        assert_eq!(want, got);
        assert_eq!(got[1], Some(a + 0x1000));
        assert_eq!(got[0], Some((4 | 5u64 << 32) as u64));
        assert_eq!(covered(&full.reads), covered(&rd.reads));
    }

    #[test]
    fn covered_bytes_ignore_order_and_words_read_twice() {
        assert_eq!(covered(&[(8, 4), (0, 8), (4, 4)]), vec![(0, 12)]);
        assert_eq!(covered(&[(0, 4), (16, 4)]), vec![(0, 4), (16, 20)]);
        let m = by_addr(&[(0, 8), (0, 4)], &[1, 2, 3]);
        assert_eq!(m.get(&0), Some(&3));
        assert_eq!(m.get(&4), Some(&2));
    }
}
