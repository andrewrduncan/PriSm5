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
use rdna::analysis::{bfe, bfe64, buf_place, BinOp, CmpOp, Expr, Plan, Prov, Ptr, RecordWord, ResKind, Shared};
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

/// Learned image tables and those a draw's records pick from take the lane too (`tune lean_learned`).
fn learned_too() -> bool {
    lean_tables() != 0 && super::super::tune::lean_learned() != 0
}

/// What a plan is compiled for: bit 0 `lean_chains`, bit 1 `lean_tables`, bit 2 `lean_learned`, bit 3
/// `group_picks` (a change compiles it again).
fn lane_mode() -> u8 {
    (lean_chains() != 0) as u8 | ((lean_tables() != 0) as u8) << 1 | (learned_too() as u8) << 2 | ((super::super::tune::group_picks() != 0) as u8) << 3
}

fn lean_chains() -> u64 {
    super::super::tune::lean_chains()
}

/// `DS_LEAN_COSTS=1` (diagnosis, #21): preparations and cycles by program, of plans only
/// `lean_chains` lets the lane take (made here) and of every preparation the lane left to the full
/// path (`prepare_stage`), for the status line's table: [program, lean count, lean cycles, full
/// count, full cycles] in slots by program (one program a slot; a later one does not displace it).
pub(super) fn costs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_COSTS").ok().as_deref() == Some("1"))
}

static COSTS: [[AtomicU64; 5]; 512] = [const { [const { AtomicU64::new(0) }; 5] }; 512];

/// Notes one preparation of the program at `addr`: `full` 0 lean, 1 full path.
pub(super) fn cost_note(addr: u64, full: usize, cycles: u64) {
    let mut s = ((addr >> 8) ^ (addr >> 17)) as usize & 511;
    for _ in 0..8 {
        let e = &COSTS[s];
        let a = e[0].load(Ordering::Relaxed);
        if a == addr || (a == 0 && e[0].compare_exchange(0, addr, Ordering::Relaxed, Ordering::Relaxed).is_ok()) {
            e[1 + 2 * full].fetch_add(1, Ordering::Relaxed);
            e[2 + 2 * full].fetch_add(cycles, Ordering::Relaxed);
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
    let mut v: Vec<[u64; 5]> = COSTS.iter().map(|e| e.each_ref().map(|c| c.load(Ordering::Relaxed))).filter(|e| e[0] != 0).collect();
    v.sort_by_key(|e| std::cmp::Reverse(e[2] + e[4]));
    let each = |n: u64, c: u64| if n == 0 { "-".to_string() } else { format!("{n} x {:.1} us", c as f64 * 1e6 / hz / n as f64) };
    let rows: Vec<String> = v.iter().take(16).map(|e| format!("      {:#x}: lean (newly covered) {}, full path {}\n", e[0], each(e[1], e[2]), each(e[3], e[4]))).collect();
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
    /// The last lean preparation's plan used what only `lean_chains` allows.
    static LAST_WIDE: Cell<bool> = const { Cell::new(false) };
    /// Why `root_of` last failed: 1 a pointer of two computed words (with `lean_chains` 0), 2 the
    /// node cap, 3 a pointer of two words one of which has no rule here.
    static ROOT_FAIL: Cell<u8> = const { Cell::new(0) };
}

/// Where a pointer or word comes from: a user-data pair, a chain node's value, a
/// program-relative address, or two user-data words with bits cleared (`Ptr::Pair`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Root {
    User(u16),
    Node(u16),
    Pc(u64),
    Pair(u16, u16, u32),
}

/// A pointer read at `off` from `from` (one structurally distinct `Ptr::Mem` of the plan), or
/// (`words`) made of two descriptor-word rules, low and high (`Ptr::Words`, `lean_chains`).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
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
#[cfg_attr(test, derive(PartialEq, Eq))]
enum Word {
    User(u16),
    Const(u32),
    Mem(Root, u32),
    PtrLo(Root, u32),
    PtrHi(Root, u32),
    /// No provenance the lean path evaluates (the full path reports it).
    Bad,
    /// Word `.1` (0 low, 1 high) of the `Ptr::Words` node `.0`, an expression or a record's word:
    /// part `.2` of the plan (`Part`); by the full path's own evaluator (`Reader::eval`) with
    /// `tune shared_parts` 0 and where the plan has no such part (`NO_PART`).
    Full(u16, bool, u16),
}

/// One step of the values a program computes before it uses them as descriptor words, pointers or
/// offsets (`rdna::analysis::Expr`, and the chains and record words they are made from). A plan
/// holds each distinct part once, however many expressions have it, and a preparation works it out
/// once, when first asked for (`part_val`): the side a `Select` does not take is not looked at.
/// The full path follows each expression as a tree, every shared part again: a sports title's pixel programs
/// make every texture pointer from one table's address and read that address 188 to 266 times
/// a draw (2026-12-25).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Part {
    Const(u32),
    User(u16),
    /// A pointer the lane has a root for.
    Root(Root),
    /// The pointer read at `.1` behind pointer `.0`, its bits `.2` kept (`Ptr::Mem`, `Ptr::Base`).
    PtrMem(u16, u32, u64),
    /// The pointer made of two words, low and high (`Ptr::Words`).
    PtrWords(u16, u16),
    /// The dword at `.1` behind pointer `.0`.
    Mem(u16, u32),
    /// The low and the high half of pointer `.0` plus `.1`.
    Lo(u16, u32),
    Hi(u16, u32),
    Bin(BinOp, u16, u16),
    Bfe(u16, u16),
    Bfe64(u16, u16, u16, bool),
    Select(CmpOp, u16, u32, u16, u16),
    /// `Expr::When`; without its other side, no value there.
    When(CmpOp, u16, u16, u16, Option<u16>),
    /// The dword at pointer `.0` plus `.1` plus the value of `.2` (`Expr::Load`).
    Load(u16, u32, u16),
    Buf(BufPart),
    Record(RecordPart),
    /// No value (`Prov::Unknown`, `Prov::Table`).
    Nothing,
}

/// `rdna::analysis::BufLoad` of parts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct BufPart {
    base: u16,
    word1: u16,
    records: u16,
    at: u32,
    reg: u16,
}

/// `rdna::analysis::RecordWord` of parts, and the word itself for its rule.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct RecordPart {
    word: Shared<RecordWord>,
    base: u16,
    word1: u16,
    records: u16,
    from: u16,
    first: u16,
}

/// No part: the plan has as many as a u16 numbers.
const NO_PART: u16 = u16::MAX;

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
    /// `delegate`: its words as parts of the plan (None: too many parts; the full path's rules).
    parts: Option<[u16; 8]>,
    /// Its first word is an expression (`super::resource_words`: a picked T#).
    expr: bool,
    /// A read-only image table the lane takes (`lean_tables`): its instructions' facts, and whether
    /// the plan lists records that pick its entries (then taken only when listed whole).
    table: Option<(super::ImageFacts, bool, bool)>,
    image_dim: Option<super::ImageDimKey>,
}

/// A scalar load: `dwords` at `off` from `from`; `data`: `Plan::load_data`.
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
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
    /// `Spec::learn` of the translation (the template's key has none: `StageTables`).
    learn: translate::Learn,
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
    /// `super::formats_at_run_time`.
    many: bool,
    fmt_wide: u64,
    /// `super::uses`; empty for other stages than compute.
    uses: std::sync::Arc<Vec<super::Use>>,
    dim3: u64,
    dim2: (u64, u64),
    cmp: u64,
    /// `super::PickGroup` of its tables (`tune lean_learned`).
    group: Option<super::PickGroup>,
    /// The plan supports the lean path (no image tables, no errors).
    ok: bool,
    /// Why not (`WHY_NAMES`), the first reason found.
    why: u8,
    /// Every reason found (bit n: `WHY_NAMES[n]`; a plan's scalar loads to their first refused).
    whys: u16,
    hints: Cell<[u32; 3]>,
    trs: RefCell<Ring<TrEntry>>,
    /// The translations `trs` gave up (`tr_id`): a later miss of one is a miss the table caused.
    dropped_trs: RefCell<std::collections::HashSet<(u64, u64)>>,
    /// `DS_LEAN_REPEATS=1`: the last preparation's user data and words read (a census of
    /// preparations that repeat the one before on this thread).
    last: RefCell<(Vec<u32>, Vec<u32>, u64)>,
    /// Per buffer resource: the format and swizzle `single_format` last answered for, with
    /// the thread's format-memo generation and the answer.
    single: RefCell<Vec<Option<(u32, u64, bool)>>>,
    /// The analysis plan, for the words resolved by the full path's rules (`Res::delegate`).
    plan: Arc<Plan>,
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
/// Picked textures that are none (`tune picked_null`): [bound so by the short way, among the
/// preparations made both ways (`compare`), of those the ones that differed].
static PICKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const FAIL_NAMES: [&str; 5] = ["descriptor pointer", "descriptor word", "image dimension", "image table", "scalar load pointer"];

/// Preparations left to the full path by the plan's reason: [-, plan errors, image table, runtime
/// resource, open resource, pointer chain too deep, scalar loads not compiled, buffer picked from records].
static WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// The same preparations by every reason their plan has (`LeanPlan::whys`), and by the reason when
/// it is the plan's only one (what the lane would take with that reason gone).
static WHY_ALL: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static WHY_ONLY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const WHY_NAMES: [&str; 12] = ["-", "plan errors", "image table", "runtime resource", "open resource", "pointer chain", "scalar loads", "picked buffer", "pointer of computed words", "more chain nodes than the cap", "pointer of words without a rule", "learned image table"];

/// Translations initially kept per plan (round robin); recurring evictions grow the ring.
const TRS_PER_PLAN: usize = 16;
const MAX_TRS_PER_PLAN: usize = 256;

#[cfg(test)]
const PLAN_SLOTS: usize = table::INITIAL_SLOTS;
/// Dropped plan keys a thread remembers for the 'compiled again' count (`DROPPED_PLANS`).
const DROPPED_KEEP: usize = 1 << 16;

thread_local! {
    static PLANS: RefCell<Table<Rc<LeanPlan>>> = const { RefCell::new(Table::new()) };
    /// Keys this thread's plan table dropped for another (a later compile of one compiles it again).
    static DROPPED_PLANS: RefCell<std::collections::HashSet<u64>> = RefCell::new(std::collections::HashSet::new());
    /// The resource specializations of the preparation in progress (the translation's key).
    static RES_SPECS: RefCell<Vec<ResSpec>> = const { RefCell::new(Vec::new()) };
}

/// [preparations served, fell back (plan unsupported), fell back (translation not in the
/// table), fell back (unreadable or unevaluable), fell back (diagnosis), checked, differing,
/// of those equal at a second lean read, still differing then].
pub static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Lean preparations made with their plan's shared parts (`tune shared_parts`).
static PARTED: AtomicU64 = AtomicU64::new(0);
/// Descriptor words whose parts were numbered when a plan was made: how many, cycles, the longest.
static NUMBERED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[path = "shaders_lean_table.rs"]
mod table;
use table::{Ring, Table};

/// The plan table's entries a key may take (`tune lean_ways`: 1 direct-mapped, 2, 4 or 8).
fn ways() -> usize {
    match super::super::tune::lean_ways() {
        8.. => 8,
        4..=7 => 4,
        2..=3 => 2,
        _ => 1,
    }
}

/// The lean lane's memos (status line since the start, `memo_window` per frametimes window):
/// [plans compiled, of them keys this thread's table had dropped (compiled again), plans dropped
/// for another key, translations not found, of them a combination its plan had dropped,
/// translations dropped for another].
pub static MEMO: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static MEMO_AT_WINDOW: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn memo_text(v: &[u64]) -> String {
    format!(
        "lean memos: plans compiled {} (again after their slot went to another: {}), dropped {}; translations not found {} (one its plan had dropped: {}), dropped {}",
        v[0], v[1], v[2], v[3], v[4], v[5]
    )
}

/// The status line's part (since the start; "" before any plan).
pub fn memo_line() -> String {
    let v: Vec<u64> = MEMO.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v[0] == 0 {
        return String::new();
    }
    format!("    {} (since the start)\n", memo_text(&v))
}

/// The frametimes window's clause: the memos since the last window ("" when nothing moved).
pub fn memo_window() -> String {
    let v: Vec<u64> = MEMO.iter().zip(MEMO_AT_WINDOW.iter()).map(|(c, a)| {
        let now = c.load(Ordering::Relaxed);
        now - a.swap(now, Ordering::Relaxed)
    }).collect();
    if v.iter().all(|&x| x == 0) {
        return String::new();
    }
    format!("; {}", memo_text(&v))
}

/// A translation's key in a plan's dropped set: its template and resource specializations.
fn tr_id(tkey: u64, resources: &[ResSpec], learn: translate::Learn) -> (u64, u64) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    resources.hash(&mut h);
    learn.hash(&mut h);
    (tkey, h.finish())
}

/// `DS_LEAN_CHECK=1`: every stage prepared both ways and compared (`compare`).
pub(super) fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_CHECK").ok().as_deref() == Some("1")) || lean_chains() == 2 || lean_tables() == 2 || super::super::tune::lean_learned() == 2
}

/// The root a pointer comes from, adding its chain's nodes (inner first).
/// A plan's nodes while it is compiled, with an index by chain hash: finding a chain's node costs
/// one lookup, not a search of the nodes so far (a wide plan has thousands).
#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
struct Build {
    v: Vec<(Ptr, Node)>,
    at: std::collections::HashMap<u64, Vec<u16>>,
    /// The plan's distinct parts, those a part is made from before it, and each one's number.
    parts: Vec<Part>,
    part_at: std::collections::HashMap<Part, u16>,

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

    /// The number of `p`, new or the one it has.
    fn part(&mut self, p: Part) -> Option<u16> {
        if let Some(&i) = self.part_at.get(&p) {
            return Some(i);
        }
        let i = u16::try_from(self.parts.len()).ok().filter(|&i| i != NO_PART)?;
        self.parts.push(p.clone());
        self.part_at.insert(p, i);
        Some(i)
    }

    /// A pointer's part: the lane's node where there is one already (none is made here: a plan's
    /// nodes are counted), else the chain's own parts.
    fn ptr_part(&mut self, p: &Ptr) -> Option<u16> {
        if matches!(p, Ptr::Mem(..) | Ptr::Base(..) | Ptr::Words(_)) {
            if let Some(i) = self.find(super::ptr_hash(p), p) {
                return self.part(Part::Root(Root::Node(i)));
            }
        }
        let part = match p {
            Ptr::User(k) => Part::Root(Root::User(*k)),
            Ptr::Pc(o) => Part::Root(Root::Pc(*o)),
            Ptr::Pair(lo, hi, clear) => Part::Root(Root::Pair(*lo, *hi, *clear)),
            Ptr::Mem(inner, off) => Part::PtrMem(self.ptr_part(inner)?, *off, u64::MAX),
            Ptr::Base(inner, off) => Part::PtrMem(self.ptr_part(inner)?, *off, 0xFFFF_FFFF_FFFF),
            Ptr::Words(w) => Part::PtrWords(self.prov_part(&w[0])?, self.prov_part(&w[1])?),
        };
        self.part(part)
    }

    /// A whole descriptor word's part, its numbering timed (`NUMBERED`).
    fn number(&mut self, p: &Prov) -> Option<u16> {
        let t = crate::hostarch::cycles();
        let part = self.prov_part(p);
        let c = crate::hostarch::cycles().wrapping_sub(t);
        for (k, v) in [(0, 1), (1, c)] {
            NUMBERED[k].fetch_add(v, Ordering::Relaxed);
        }
        NUMBERED[2].fetch_max(c, Ordering::Relaxed);
        part
    }

    /// A descriptor word's part.
    fn prov_part(&mut self, p: &Prov) -> Option<u16> {
        let part = match p {
            Prov::User(k) => Part::User(*k),
            Prov::Const(c) => Part::Const(*c),
            Prov::Mem(p, off) => Part::Mem(self.ptr_part(p)?, *off),
            Prov::PtrLo(p, b) => Part::Lo(self.ptr_part(p)?, *b),
            Prov::PtrHi(p, b) => Part::Hi(self.ptr_part(p)?, *b),
            Prov::Expr(e) => return self.expr_part(e),
            Prov::Record(w) => Part::Record(RecordPart {
                word: w.clone(),
                base: self.ptr_part(&w.base)?,
                word1: self.prov_part(&w.word1)?,
                records: self.prov_part(&w.records)?,
                from: self.prov_part(&w.from)?,
                first: self.prov_part(&w.first)?,
            }),
            Prov::Unknown | Prov::Table(..) => Part::Nothing,
        };
        self.part(part)
    }

    fn expr_part(&mut self, e: &Expr) -> Option<u16> {
        let part = match e {
            Expr::Leaf(p) => return self.prov_part(p),
            Expr::Bin(op, a, b) => Part::Bin(*op, self.expr_part(a)?, self.expr_part(b)?),
            Expr::Bfe(v, spec) => Part::Bfe(self.expr_part(v)?, self.expr_part(spec)?),
            Expr::Bfe64(lo, hi, spec, high) => Part::Bfe64(self.expr_part(lo)?, self.expr_part(hi)?, self.expr_part(spec)?, *high),
            Expr::Select(op, a, c, t, f) => Part::Select(*op, self.expr_part(a)?, *c, self.expr_part(t)?, self.expr_part(f)?),
            Expr::When(op, a, b, t, f) => {
                let (a, b, t) = (self.expr_part(a)?, self.expr_part(b)?, self.expr_part(t)?);
                let f = match f {
                    Some(f) => Some(self.expr_part(f)?),
                    None => None,
                };
                Part::When(*op, a, b, t, f)
            }
            Expr::Load(p, bias, off) => Part::Load(self.ptr_part(p)?, *bias, self.expr_part(off)?),
            Expr::Buf(l) => Part::Buf(BufPart {
                base: self.ptr_part(&l.base)?,
                word1: self.prov_part(&l.word1)?,
                records: self.prov_part(&l.records)?,
                at: l.at,
                reg: self.expr_part(&l.reg)?,
            }),
        };
        self.part(part)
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
            let mut full = |x: Word, p: &Prov, high: bool| match x {
                Word::Bad if matches!(p, Prov::Expr(_) | Prov::Record(_)) => Word::Full(at, high, nodes.number(p).unwrap_or(NO_PART)),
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

/// The parts of a resource's words (at most 8).
fn part_numbers(nodes: &mut Build, dwords: &[Prov]) -> Option<[u16; 8]> {
    let mut v = [NO_PART; 8];
    for (p, at) in dwords.iter().zip(&mut v) {
        *at = nodes.number(p)?;
    }
    Some(v)
}

#[cfg(test)]
thread_local! { static SCALAR_LAST: Cell<bool> = const { Cell::new(true) }; }

fn compile_loads(plan: &Plan, nodes: &mut Build) -> Option<Vec<Load>> {
    #[cfg(test)]
    if !SCALAR_LAST.with(|v| v.get()) {
        return compile_loads_original(plan, nodes);
    }
    compile_loads_last(plan, nodes)
}

#[cfg(test)]
fn compile_loads_original(plan: &Plan, nodes: &mut Build) -> Option<Vec<Load>> {
    let mut v = Vec::with_capacity(plan.loads.len());
    for (j, l) in plan.loads.iter().enumerate() {
        v.push(Load {
            from: root_of(&l.ptr, nodes)?,
            off: l.offset,
            dwords: l.dwords,
            data: plan.load_data.get(j).copied().unwrap_or(false),
        });
    }
    Some(v)
}

/// Repeated loads at different offsets often share their pointer tree.
/// A compiled root stays valid: nodes and parts are only appended.
fn compile_loads_last(plan: &Plan, nodes: &mut Build) -> Option<Vec<Load>> {
    let mut previous: Option<(usize, Root)> = None;
    let mut v = Vec::with_capacity(plan.loads.len());
    for (j, l) in plan.loads.iter().enumerate() {
        let from = match previous {
            Some((i, root)) if plan.loads[i].ptr == l.ptr => root,
            _ => root_of(&l.ptr, nodes)?,
        };
        previous = Some((j, from));
        v.push(Load {
            from,
            off: l.offset,
            dwords: l.dwords,
            data: plan.load_data.get(j).copied().unwrap_or(false),
        });
    }
    Some(v)
}

/// This thread's compiled plan for `key` (compiled from the full path's per-plan facts on
/// first use; None while the full path has not made the plan).
fn plan_for(key: u64, insts: &[rdna::Inst], stage: Stage) -> Option<Rc<LeanPlan>> {
    let wide_mode = lane_mode();
    let hit = PLANS.with(|t| t.borrow_mut().get(key, ways(), |p| p.wide_mode == wide_mode));
    if hit.is_some() {
        return hit;
    }
    let plan: Arc<Plan> = super::LOCAL_PLANS.with(|c| c.borrow().get(&key).map(|p| (**p).clone()))?;
    MEMO[0].fetch_add(1, Ordering::Relaxed);
    let repeated = DROPPED_PLANS.with(|d| d.borrow().contains(&key));
    if repeated {
        MEMO[1].fetch_add(1, Ordering::Relaxed);
    }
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
        let learned = r.kind == ResKind::ImageTable && (translate::learned_table(&plan, i, translate::Learn::Tables(0)) || translate::learned_table(&plan, i, translate::Learn::Pools(0)));
        let table_ok = r.kind == ResKind::ImageTable && !r.written && if learned_too() { r.table.is_none_or(|pc| !plan.table_choices.contains_key(&pc)) } else { !learned && lean_tables() != 0 };
        let table = table_ok.then(|| (super::image_facts_of(key, insts, &plan, i), r.table.is_some_and(|pc| plan.table_picks.contains_key(&pc)), r.table.and_then(|pc| plan.table_picks.get(&pc)).is_some_and(|l| l.by_branch())));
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
        let parts = if delegate { part_numbers(&mut nodes, &r.dwords) } else { None };
        let expr = matches!(r.dwords.first(), Some(Prov::Expr(_)));
        res.push(Res { parts, expr, kind: r.kind, first, block: plan.blocks.get(i).copied().unwrap_or(false), n: r.dwords.len().min(8) as u8, words, written: r.written, extent: r.extent.map(|e| e as u64), runtime: r.runtime.then_some(r.formatted), delegate, whole: delegate && super::picked_whole(&r.dwords), table, image_dim: super::image_dim_key(key, insts, &plan, i, stage) });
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
    let fmt_wide = if fmt_mask != 0 && compute { super::LOCAL_WIDE.with(|c| *c.borrow_mut().entry(key).or_insert_with(|| super::shared_scan(super::WIDE_SCAN, key, || super::wide_formats(insts, &plan)))) } else { 0 };
    let any_image = plan.resources.iter().any(|r| r.kind == ResKind::Image);
    let dim3 = if compute && any_image { super::LOCAL_DIM3.with(|c| *c.borrow_mut().entry(key).or_insert_with(|| super::d3_resources(insts, &plan))) } else { 0 };
    let dim2 = if any_image { super::LOCAL_DIM2.with(|c| *c.borrow_mut().entry(key).or_insert_with(|| super::d2_resources(insts, &plan))) } else { (0, 0) };
    let cmp = if any_image { super::compare_images(key, insts, &plan) } else { 0 };
    let group = (learned_too() && super::super::tune::group_picks() != 0 && !plan.table_picks.is_empty()).then(|| super::PickGroup::of(&plan)).flatten();
    let n = plan.resources.len();
    let wide = nodes.len() > MAX_NODES || nodes.iter().any(|(_, n)| n.words.is_some());
    let lp = Rc::new(LeanPlan {
        key,
        wide_mode,
        wide,
        nodes: RefCell::new(nodes),
        res,
        fmt_mask,
        many: compute && super::formats_at_run_time(plan.resources.len(), super::odd_null()),
        fmt_wide,
        uses: if compute { super::uses(key, insts, &plan) } else { Default::default() },
        dim3,
        dim2,
        cmp,
        group,
        ok,
        why,
        whys,
        hints: Cell::new(super::READ_HINTS.with(|h| h.borrow().get(&key).copied().unwrap_or([0; 3]))),
        trs: RefCell::new(Ring::new(TRS_PER_PLAN, MAX_TRS_PER_PLAN)),
        dropped_trs: RefCell::new(std::collections::HashSet::new()),
        last: RefCell::new((Vec::new(), Vec::new(), 0)),
        single: RefCell::new(vec![None; n]),
        plan,
    });
    if let Some(gone) = PLANS.with(|t| t.borrow_mut().put(key, ways(), lp.clone(), repeated)) {
        MEMO[2].fetch_add(1, Ordering::Relaxed);
        DROPPED_PLANS.with(|d| {
            let mut d = d.borrow_mut();
            // (Also triggers table growth on repeated eviction; bounded history.)
            if d.len() >= DROPPED_KEEP {
                d.clear();
            }
            d.insert(gone);
        });
    }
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
}

impl Vals {
    /// This thread's arrays for a preparation of `n` nodes (given back by `put_vals`).
    fn take(n: usize) -> Vals {
        let mut v = VALS.with(|c| c.take());
        v.stamp = v.stamp.wrapping_add(1);
        if v.stamp == 0 {
            v.at.iter_mut().for_each(|a| *a = 0);
            v.stamp = 1;
        }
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

fn node_val<'a>(i: usize, nodes: &'a Build, vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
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
    let base = root_val(n.from, nodes, vals, rd, user, code_base)? + n.off as u64;
    // (The pointer's two words in one read: the full path's two reads of consecutive words make
    // the same range and words.)
    let mut w = [0u32; 2];
    if base % 4 != 0 || !rd.read_into(base, &mut w) {
        return None;
    }
    let v = (w[0] as u64 | (w[1] as u64) << 32) & n.mask;
    vals.set(i, v);
    Some(v)
}

fn root_val<'a>(r: Root, nodes: &'a Build, vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    match r {
        Root::User(k) => Some((*user.get(k as usize)? as u64) | ((*user.get(k as usize + 1)? as u64) << 32)),
        Root::Pc(o) => Some(code_base + o),
        Root::Pair(lo, hi, clear) => Some((*user.get(lo as usize)? & !clear) as u64 | (*user.get(hi as usize)? as u64 & 0xFFFF) << 32),
        Root::Node(i) => node_val(i as usize, nodes, vals, rd, user, code_base),
    }
}

fn eval_word<'a>(w: Word, nodes: &'a Build, vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u32> {
    match w {
        Word::User(k) => user.get(k as usize).copied(),
        Word::Const(c) => Some(c),
        Word::Mem(r, off) => {
            let b = root_val(r, nodes, vals, rd, user, code_base)?;
            rd.u32(b + off as u64)
        }
        Word::PtrLo(r, b) => Some((root_val(r, nodes, vals, rd, user, code_base)? + b as u64) as u32),
        Word::PtrHi(r, b) => Some(((root_val(r, nodes, vals, rd, user, code_base)? + b as u64) >> 32) as u32),
        Word::Bad => None,
        Word::Full(_, _, part) if part != NO_PART && super::super::tune::shared_parts() => part_val(part, nodes, vals, rd, user, code_base).map(|v| v as u32),
        Word::Full(i, high, _) => match &nodes[i as usize].0 {
            Ptr::Words(w) => rd.eval(&w[high as usize], user),
            _ => None,
        },
    }
}

/// A part's value, worked out once a preparation and kept beside the nodes' (`Reader::eval` and
/// `Expr::eval`, whose order and rules these are; None: a read of it failed). Words lie in the low
/// half.
fn part_val<'a>(i: u16, nodes: &'a Build, vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    let p = &nodes.parts[i as usize];
    match p {
        Part::Const(c) => return Some(*c as u64),
        Part::User(k) => return user.get(*k as usize).map(|&v| v as u64),
        Part::Root(r) => return root_val(*r, nodes, vals, rd, user, code_base),
        _ => {}
    }
    let at = nodes.len() + i as usize;
    if let Some(v) = vals.get(at) {
        return Some(v);
    }
    #[cfg(test)]
    PARTS_MADE.with(|c| c.set(c.get() + 1));
    let mut val = |i: u16, rd: &mut Reader<'a>| part_val(i, nodes, vals, rd, user, code_base);
    let v = match p {
        Part::Const(_) | Part::User(_) | Part::Root(_) => unreachable!("answered above"),
        Part::PtrMem(b, off, mask) => {
            let base = val(*b, rd)? + *off as u64;
            let mut w = [0u32; 2];
            if base % 4 != 0 || !rd.read_into(base, &mut w) {
                return None;
            }
            (w[0] as u64 | (w[1] as u64) << 32) & mask
        }
        Part::PtrWords(lo, hi) => {
            let lo = val(*lo, rd)?;
            lo | val(*hi, rd)? << 32
        }
        Part::Mem(b, off) => {
            let b = val(*b, rd)?;
            rd.u32(b + *off as u64)? as u64
        }
        Part::Lo(b, off) => (val(*b, rd)? + *off as u64) as u32 as u64,
        Part::Hi(b, off) => (val(*b, rd)? + *off as u64) >> 32,
        Part::Bin(op, a, b) => {
            let x = val(*a, rd)? as u32;
            op.of(x, val(*b, rd)? as u32) as u64
        }
        Part::Bfe(v, spec) => {
            let v = val(*v, rd)? as u32;
            bfe(v, val(*spec, rd)? as u32) as u64
        }
        Part::Bfe64(lo, hi, spec, high) => {
            let lo = val(*lo, rd)?;
            let v = lo | val(*hi, rd)? << 32;
            bfe64(v, val(*spec, rd)? as u32, *high) as u64
        }
        Part::Select(op, a, c, t, f) => {
            let x = val(*a, rd)? as u32;
            val(if op.holds(x, *c) { *t } else { *f }, rd)?
        }
        Part::When(op, a, b, t, f) => {
            let x = val(*a, rd)? as u32;
            let y = val(*b, rd)? as u32;
            val(if op.holds(x, y) { *t } else { (*f)? }, rd)?
        }
        Part::Load(b, bias, off) => {
            let o = val(*off, rd)? as u32;
            let b = val(*b, rd)?;
            rd.u32(b.wrapping_add(bias.wrapping_add(o) as u64))? as u64
        }
        Part::Buf(l) => match buf_part_place(l, 4, &mut |i| val(i, rd))? {
            Some(at) => {
                let b = val(l.base, rd)?;
                rd.u32(b.wrapping_add(at as u64))? as u64
            }
            None => 0,
        },
        Part::Record(r) => {
            let (word1, records, from) = (val(r.word1, rd)? as u32, val(r.records, rd)? as u32, val(r.from, rd)? as u32);
            let record = val(r.first, rd)? as u32;
            match r.word.place(record, word1, records, from) {
                Some(at) => {
                    let b = val(r.base, rd)?;
                    rd.u32(b + at)? as u64
                }
                // (Past the last record a read gives 0.)
                None => 0,
            }
        }
        Part::Nothing => return None,
    };
    vals.set(at, v);
    Some(v)
}

#[cfg(test)]
thread_local! {
    /// Parts worked out on this thread.
    static PARTS_MADE: Cell<u64> = const { Cell::new(0) };
}

/// `BufLoad::place` of parts.
#[inline]
fn buf_part_place(l: &BufPart, n: u32, val: &mut dyn FnMut(u16) -> Option<u64>) -> Option<Option<u32>> {
    let reg = val(l.reg)? as u32;
    let word1 = val(l.word1)? as u32;
    Some(buf_place(l.at, n, reg, word1, val(l.records)? as u32))
}

/// `super::resource_words` for a resource whose words are parts: the same rules. Err: a word
/// without a value.
#[allow(clippy::too_many_arguments)]
fn part_words<'a>(r: &Res, parts: &[u16; 8], conditional: bool, nodes: &'a Build, vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64, w: &mut [u32; 8]) -> Result<(), ()> {
    let n = r.n as usize;
    let picked = r.kind == ResKind::Image && r.expr;
    if picked && r.whole {
        if let Part::Buf(l) = &nodes.parts[parts[0] as usize] {
            let done = match buf_part_place(l, 4 * n as u32, &mut |i| part_val(i, nodes, vals, rd, user, code_base)) {
                Some(Some(at)) => part_val(l.base, nodes, vals, rd, user, code_base).is_some_and(|b| rd.read_into(b + at as u64, &mut w[..n])),
                Some(None) => {
                    w[..n].fill(0);
                    true
                }
                None => false,
            };
            if done {
                return Ok(());
            }
        }
    }
    for k in 0..n {
        match part_val(parts[k], nodes, vals, rd, user, code_base) {
            Some(v) => w[k] = v as u32,
            None if conditional && matches!(r.kind, ResKind::Buffer | ResKind::Global | ResKind::Sampler) || picked => {
                *w = [0; 8];
                break;
            }
            None => return Err(()),
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) struct ResourcePart { k: usize, start: Option<std::time::Instant> }
#[cfg(test)]
impl Drop for ResourcePart {
    fn drop(&mut self) {
        if let Some(start) = self.start { bench::resource_note(self.k, start.elapsed().as_nanos() as u64); }
    }
}
#[cfg(test)]
pub(super) fn resource_part(k: usize) -> ResourcePart {
    ResourcePart { k, start: bench::profiling().then(std::time::Instant::now) }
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
        if costs_on() && LAST_WIDE.with(|w| w.get()) {
            cost_note(addr, 0, c);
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
    #[cfg(test)]
    bench::phase(0);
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
        #[cfg(test)]
        bench::phase(k + 1);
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
    let nodes: &Build = &nodes_ref;
    let mut vals = ValsBack(Vals::take(nodes.len() + nodes.parts.len()));
    let shared_parts = super::super::tune::shared_parts();
    let parted = shared_parts && !nodes.parts.is_empty();
    LAST_WIDE.with(|w| w.set(lp.wide));
    let code_base = addr;
    let nres = lp.res.len();
    let mut resources = pool::resolved(nres);
    let mut res_addrs = pool::addrs(nres);
    let mut dim_checks = Vec::new();
    specs.clear();
    let mut tables = super::StageTables::new(&lp.plan, plan_key, addr, stage, user, lp.group.as_ref(), translate::Learn::No);
    let learned_tables = learned_too();
    let compute = stage == Stage::Compute;
    let mut specialized = 0u64;
    mark(0);
    let fail = |resources: Vec<Resolved>, res_addrs: Vec<Option<u64>>| {
        pool::put_resolved(resources);
        pool::put_addrs(res_addrs);
        STATS[3].fetch_add(1, Ordering::Relaxed);
    };
    for (i, r) in lp.res.iter().enumerate() {
        #[cfg(test)]
        let descriptor_part = resource_part(0);
        let mut w = [0u32; 8];
        let src = match r.first {
            Some((root, off)) => match root_val(root, nodes, &mut vals, &mut rd, user, code_base) {
                Some(b) => Some(b + off as u64),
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
        let block = r.block && src.is_some_and(|b| rd.read_into(b, &mut w[..n]));
        if !block && r.delegate {
            let bad = match &r.parts {
                Some(parts) if shared_parts => {
                    let conditional = lp.plan.conditional.get(i).copied().unwrap_or(false);
                    part_words(r, parts, conditional, nodes, &mut vals, &mut rd, user, code_base, &mut w).is_err()
                }
                _ => super::resource_words(&mut rd, &lp.plan, i, Some(r.whole), user, &mut w).is_err(),
            };
            if bad {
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
        #[cfg(test)]
        drop(descriptor_part);
        #[cfg(test)]
        let _binding_part = resource_part(match r.kind {
            ResKind::Buffer => 1, ResKind::Global => 2, ResKind::Image => 3,
            ResKind::Sampler => 4, _ => 5,
        });
        match r.kind {
            ResKind::Buffer => {
                let mut v = Vsharp::decode(&w);
                if super::count_in_doubt(&v) {
                    v.num_records = super::believed_count(addr, &lp.plan, i, user, &v);
                }
                let (format, dst_sel) = if let Some(formatted) = r.runtime {
                    // (As the full path: its V# is in the program's registers, format included.)
                    if formatted { (translate::FORMAT_RT, 0) } else { (0, 0) }
                } else if !super::reads_format(lp.fmt_mask, &lp.plan, i) {
                    (0, 0)
                } else if lp.many && super::decodes_at_run_time(v.format) {
                    (translate::FORMAT_RT, 0)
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
                        specialized |= 1 << i.min(63);
                        (v.format, v.dst_sel)
                    } else {
                        (translate::FORMAT_RT, 0)
                    }
                } else if let Some((format, dst_sel)) = compute.then(|| super::null_format(code_hash, i, &v, lp.fmt_wide, || lp.uses[i].format)).flatten() {
                    if format != translate::FORMAT_RT {
                        specialized |= 1 << i.min(63);
                    }
                    (format, dst_sel)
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
                if super::image_dim_check() {
                    // The lean path's former admission differs from the full path's
                    // odd-shape check. Audit the path this preparation actually took.
                    let was_bound = t.has_address() && t.dim().is_some() && !t.is_fmask()
                        && (!super::odd_null() || super::super::images::vk_format(t.format).is_some());
                    super::keep_image_dim_check(&mut dim_checks, i, t, r.image_dim, was_bound);
                }
                let dim_key = super::image_binding_key(r.image_dim, t.dim());
                // (A picked T# naming no usable texture is a null image with its instructions'
                // dimension on the full path: left to it, or bound so here.)
                let picked_none = r.delegate && !r.written && matches!(lp.plan.resources[i].dwords[0], Prov::Expr(_)) && (!t.has_address() || super::super::images::vk_format(t.format).is_none() || t.dim().is_none());
                if picked_none && !super::super::tune::picked_null() {
                    FAIL_AT[2].fetch_add(1, Ordering::Relaxed);
                    fail(resources, res_addrs);
                    return None;
                }
                // (None bound, as the full path has it: `ResKind::Image` in `prepare`. The
                // dimension is known once that path met such a slot of this program.)
                let dim = t.dim().filter(|_| t.has_address());
                let none = picked_none || dim.is_none() || !r.written && (t.is_fmask() || super::odd_null() && super::super::images::vk_format(t.format).is_none());
                if none {
                    let known = if picked_none { super::table_dim_known(lp.key, i) } else if let Some(k) = dim_key { Some(k.dim) } else if !r.written || super::super::hal::caps().null_images { super::table_dim_known(lp.key, i) } else { None };
                    let Some(dim) = known else {
                        FAIL_AT[2].fetch_add(1, Ordering::Relaxed);
                        fail(resources, res_addrs);
                        return None;
                    };
                    let used = super::null_class_of(lp.uses.get(i));
                    let (dim, class) = if r.written { (dim, used) } else { super::image_null_shape(lp.key, i, dim, dim_key, used) };
                    PICKED[0].fetch_add(picked_none as u64, Ordering::Relaxed);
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
                let dim = dim_key.map_or(dim, |k| super::image_key_dim(k, dim));
                let order = if r.written { super::super::images::shader_order(t.format, t.dst_sel) } else { 0 };
                specs.push(ResSpec::Image { dim, class: super::num_class(t.format), depth: true, order });
                resources.push(Resolved::Image(t));
            }
            ResKind::Sampler => {
                specs.push(super::sampler_spec(w[0]));
                resources.push(Resolved::Sampler([w[0], w[1], w[2], w[3]]));
            }
            ResKind::ImageTable if r.table.is_some() => {
                // (The full path's own loop, `table_entries`: the same reads in the same order. A
                // table its records pick from, not listed whole, is left to the full path: its
                // picks walk the records.)
                let (facts, listed, bounded) = r.table.unwrap();
                let res = &lp.plan.resources[i];
                let sh = super::table_shape(res, &w);
                if learned_tables {
                    // (A table past what is bound that the full path would give its resident heap.)
                    #[cfg(gpu_vulkan)]
                    let resident = sh.cut && super::super::rtimages::resident_accepting();
                    #[cfg(not(gpu_vulkan))]
                    let resident = false;
                    let shape = super::TableShape { tbase: sh.tbase + res.layout.start as u64, ..sh };
                    let made = if resident { None } else { tables.table(&mut rd, i, &w, shape, 0, facts, Some(bounded)).ok() };
                    let Some((entries, dim, class)) = made else {
                        FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                        fail(resources, res_addrs);
                        return None;
                    };
                    specs.push(ResSpec::Image { dim, class, depth: false, order: 0 });
                    resources.push(Resolved::ImageTable(entries));
                    continue;
                }
                let whole = res.dwords.len() == 4 && !sh.cut;
                if listed && !whole {
                    FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                    fail(resources, res_addrs);
                    return None;
                }
                let l = &res.layout;
                let offset = |k: u64| u32::try_from(l.start as i64 + l.stride as i64 * k as i64 - l.first() as i32 as i64).ok();
                let picked: Option<Vec<u32>> = listed.then(|| {
                    let mut p = pool::picks(sh.n as usize);
                    p.extend((0..sh.n).filter_map(offset));
                    p
                });
                let n = picked.as_ref().map_or(sh.n, |p| p.len() as u64);
                let tbase = if picked.is_some() { Vsharp::decode(&w).base } else { sh.tbase + l.start as u64 };
                match super::table_entries(&mut rd, res, i, tbase, l.stride as u64, n, sh.stop, sh.cut, picked.as_deref(), facts, addr, stage) {
                    Ok((entries, dim, class)) => {
                        specs.push(ResSpec::Image { dim, class, depth: false, order: 0 });
                        resources.push(Resolved::ImageTable(entries));
                        if let Some(p) = picked {
                            tables.pick_list(i, p);
                        }
                    }
                    Err(_) => {
                        FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                        fail(resources, res_addrs);
                        return None;
                    }
                }
            }
            ResKind::ImageTable | ResKind::RuntimeImage => {
                FAIL_AT[3].fetch_add(1, Ordering::Relaxed);
                fail(resources, res_addrs);
                return None;
            }
        }
    }
    if learned_tables {
        #[cfg(test)]
        let _finish_part = resource_part(10);
        tables.finish(&mut rd, &mut resources);
    }
    let learn = tables.learn;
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
    // The translation by template and resource specializations.
    let found_tr = {
        let trs = lp.trs.borrow();
        trs.iter().position(|e| e.tkey == tkey && e.learn == learn && e.resources == *specs)
    };
    let Some(ti) = found_tr else {
        MEMO[3].fetch_add(1, Ordering::Relaxed);
        if lp.dropped_trs.borrow().contains(&tr_id(tkey, specs, learn)) {
            MEMO[4].fetch_add(1, Ordering::Relaxed);
        }
        fail(resources, res_addrs);
        STATS[3].fetch_sub(1, Ordering::Relaxed);
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let _ = specialized;
    mark(2);
    let trs = lp.trs.borrow();
    let te = &trs[ti];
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
        if !rd.read_into(b + l.off as u64, &mut sgpr_data[start..]) {
            for k in 0..l.dwords as usize {
                sgpr_data[start + k] = rd.u32(b + l.off as u64 + 4 * k as u64).unwrap_or(0);
            }
        }
        if l.data && rd.words.len() == word + l.dwords as usize {
            data_loads.push(DataLoad { sgpr: start as u32, addr: b + l.off as u64, dwords: l.dwords, word: word as u32 });
        }
    }
    sgpr_data.resize(te.sgpr_dwords, 0);
    sgpr_data[te.code_base] = addr as u32;
    sgpr_data[te.code_base + 1] = (addr >> 32) as u32;
    for k in 0..te.nres {
        sgpr_data[te.res_info + translate::RES_INFO_DWORDS as usize * k + 3] = u32::MAX;
    }
    // (Whole tables' entry lists, as the full path writes them.)
    for (r, p) in &tables.picks {
        let Some(at) = translate::pick_info_offset(&te.tr.plan, *r) else { continue };
        let list = &mut sgpr_data[at as usize..][..translate::IMAGE_TABLE_LEN as usize];
        list.fill(u32::MAX);
        list[..p.len()].copy_from_slice(p);
    }
    tables.write_lists(&mut sgpr_data, &te.tr.plan);
    tables.give_back();
    for (k, r) in resources.iter().enumerate() {
        match r {
            Resolved::Image(t) => {
                sgpr_data[te.res_info + translate::RES_INFO_DWORDS as usize * k] = super::super::lodstats::info(t);
                super::super::lodstats::note(&t.raw);
            }
            // (As the full path: each entry's, in its table's slot; `table_entries` noted them.)
            Resolved::ImageTable(entries) => {
                let at = translate::table_lod_offset(&te.tr.plan, k, learn) as usize;
                for (j, t) in entries.iter().enumerate().take(translate::table_len(&te.tr.plan, k, learn) as usize) {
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
    if parted {
        PARTED.fetch_add(1, Ordering::Relaxed);
    }
    let found = Arc::new(Found { insts: insts.clone(), tr, resources, res_addrs, reads, words, unread, data_loads, dim_checks });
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
    // (The first command's template was asked then, not for these.)
    if !super::switch_holds(addr, code_hash) {
        return None;
    }
    let plan_key = code_hash ^ (user_sgprs as u64) << 48 ^ (user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    // (A command that calls another function than the run's first is another program.)
    if !super::same_calls(code_hash, &jf.user, user) {
        return None;
    }
    let lp = plan_for(plan_key, &first.insts, Stage::Compute)?;
    if !lp.ok {
        return None;
    }
    let trs = lp.trs.borrow();
    let te = trs.iter().find(|e| Arc::ptr_eq(&e.tr, &first.tr))?;
    let nodes_ref = lp.nodes.borrow();
    let nodes: &Build = &nodes_ref;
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
    let wide_mode = lane_mode();
    let Some(lp) = PLANS.with(|t| t.borrow_mut().get(plan_key, ways(), |q| q.wide_mode == wide_mode)) else {
        return;
    };
    if !lp.ok {
        return;
    }
    let mut trs = lp.trs.borrow_mut();
    if trs.iter().any(|e| e.tkey == tkey && e.learn == spec.learn && e.resources == spec.resources) {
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
        learn: spec.learn,
        tr: p.found.tr.clone(),
        loads,
        sgpr_dwords: translate::sgpr_data_dwords(&p.tr.plan) as usize,
        code_base: translate::code_base_offset(&p.tr.plan) as usize,
        res_info: translate::res_info_offset(&p.tr.plan) as usize,
        nres: p.tr.plan.resources.len(),
    };
    let repeated = lp.dropped_trs.borrow().contains(&tr_id(tkey, &spec.resources, spec.learn));
    if let Some(gone) = trs.put(e, repeated) {
        MEMO[5].fetch_add(1, Ordering::Relaxed);
        let mut dropped = lp.dropped_trs.borrow_mut();
        if dropped.len() >= DROPPED_KEEP {
            dropped.clear();
        }
        dropped.insert(tr_id(gone.tkey, &gone.resources, gone.learn));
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
    // (Those only `tune lean_learned` lets the lane take, counted apart: what a check of it covered.)
    let plan = &b.tr.plan;
    let learned = |l| (0..plan.resources.len()).any(|i| translate::learned_table(plan, i, l));
    if !second && (learned(translate::Learn::Tables(0)) || learned(translate::Learn::Pools(0))) {
        LEARNED_CHECKED[0].fetch_add(1, Ordering::Relaxed);
        LEARNED_CHECKED[1].fetch_add((b.tr.spec.learn != translate::Learn::No) as u64, Ordering::Relaxed);
        LEARNED_CHECKED[2].fetch_add(!diffs.is_empty() as u64, Ordering::Relaxed);
    }
    if !second && plan.resources.iter().zip(&b.found.resources).any(|(r, v)| r.kind == ResKind::Image && !r.written && matches!(r.dwords[0], Prov::Expr(_)) && matches!(v, Resolved::Image(t) if !t.has_address())) {
        PICKED[1].fetch_add(1, Ordering::Relaxed);
        PICKED[2].fetch_add(!diffs.is_empty() as u64, Ordering::Relaxed);
    }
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

/// Checked preparations of stages with learned image tables (`tune lean_learned`): [in all, bound by
/// learned lists (`Spec::learn`), differing at the first read].
static LEARNED_CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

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
/// What `tune picked_null` did, for the log at `status`; the comparison's own line once it ran.
pub(in crate::gpu) fn picked_line() -> String {
    let [bound, both, off] = PICKED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let line = format!("picked textures that are none: {bound} bound by the short way, {} preparations left to the full path for an image; {both} of the preparations made both ways had one, {off} of them differing at first", FAIL_AT[2].load(Ordering::Relaxed));
    if STATS[5].load(Ordering::Relaxed) == 0 { line } else { format!("{line}; {}", check_line()) }
}

fn check_line() -> String {
    let [made, first, _, second] = [5, 6, 7, 8].map(|k: usize| STATS[k].load(Ordering::Relaxed));
    let [gone, every] = SETTLED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [learned, by_list, off] = LEARNED_CHECKED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let line = format!("lean check: {made} preparations made both ways, {first} differing, {second} still at a second lean read; made again: {gone} the same (the title was writing), {every} differing every time; data loads the same but at other places in the words read {}", ORDER_ONLY.load(Ordering::Relaxed));
    format!("{line}; of stages with learned image tables {learned} ({by_list} bound by learned lists), {off} differing at first")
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
    let n: Vec<u64> = NUMBERED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let ms = |c: u64| c as f64 * 1e3 / hz;
    let parted = format!(
        "    lean preparations made with shared parts (`tune shared_parts` {}): {}; plans' words numbered {}, {:.3} ms in all, the longest {:.3} ms\n",
        super::super::tune::shared_parts() as u8, PARTED.load(Ordering::Relaxed), n[0], ms(n[1]), ms(n[2])
    );
    let timing = parted + &pixel_line() + &costs_line() + &phase_line + &format!("    stage preparation cycles (since the last profile reset): lean {}, full path with the lane off {}, full path for what the lane left {}, lean again on warm caches {}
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

/// The preparation of recorded draws (written by a diagnosis build, branch `vulkan/shared-parts-diag`), without card and game:
/// `DS_BENCH_DRAWS=file[,file] <test binary> bench_recorded_draws --ignored --nocapture --test-threads 1`.
/// Every draw both ways (`tune shared_parts` 0 and 1), compared; then draw 80 over and over by turns.
#[cfg(test)]
mod bench {
    use super::*;
    use crate::gpu::{shaders::RegRead, tune};

    struct Regs<'a> {
        sh: &'a [u32],
        ctx: &'a [u32],
    }
    impl RegRead for Regs<'_> {
        fn sh(&self, i: u32) -> u32 {
            self.sh.get(i as usize).copied().unwrap_or(0)
        }
        fn ctx(&self, a: u32) -> u32 {
            self.ctx.get((a.wrapping_sub(0x28000) / 4) as usize).copied().unwrap_or(0)
        }
    }

    struct Draw {
        sh: Vec<u32>,
        ranges: Vec<(u64, u32)>,
        words: Vec<u32>,
    }

    fn page(a: u64) {
        use crate::mem::{PAGE, PROT_CPU_READ, PROT_CPU_WRITE, PROT_GPU_READ};
        let a = a & !(PAGE - 1);
        if !crate::gpu::cp::guest_readable(a, 4) {
            crate::mem::MEM.lock().map(a, PAGE, crate::mem::VmaKind::Internal, PROT_CPU_READ | PROT_CPU_WRITE | PROT_GPU_READ, 0, 0, "bench").unwrap();
        }
    }

    fn put(a: u64, w: &[u32]) {
        page(a);
        page(a + 4 * w.len() as u64 - 1);
        for (k, &x) in w.iter().enumerate() {
            unsafe { std::ptr::write_volatile(::platform::guestspace::host(((a + 4 * k as u64)) as u64) as *mut u32, x) };
        }
    }

    fn set(d: &Draw) {
        let mut at = 0;
        for &(a, n) in &d.ranges {
            put(a, &d.words[at..at + n as usize / 4]);
            at += n as usize / 4;
        }
    }

    thread_local! {
        static PROFILE: RefCell<Option<(std::time::Instant, [u64; 6])>> = const { RefCell::new(None) };
    }

    thread_local! {
        static RESOURCE: Cell<[[u64; 2]; 19]> = const { Cell::new([[0; 2]; 19]) };
    }
    pub(super) fn profiling() -> bool { PROFILE.with(|p| p.borrow().is_some()) }
    pub(super) fn resource_note(k: usize, ns: u64) {
        RESOURCE.with(|c| { let mut v = c.get(); v[k][0] += ns; v[k][1] += 1; c.set(v); });
    }
    pub(super) fn phase(k: usize) {
        PROFILE.with(|p| {
            if let Some((last, ns)) = p.borrow_mut().as_mut() {
                let now = std::time::Instant::now();
                ns[k] += now.duration_since(*last).as_nanos() as u64;
                *last = now;
            }
        });
    }

    fn evict(cache: &mut [u64]) {
        // Cache pressure only: retain every program, plan and translation memo.
        for x in cache.iter_mut().step_by(8) {
            *x = std::hint::black_box(x.wrapping_add(1));
        }
        std::hint::black_box(&cache);
    }

    #[test]
    #[ignore = "recorded inputs only; no GPU or game; controlled CPU timing"]
    fn bench_cold_resource_parts() {
        crate::mem::reserve_guest_range().unwrap();
        // Block edges, relocation-window edges, alignment refusal and unmapped tails.
        let edge = crate::mem::GUEST_BASE + 0x7d00_0000 + ::platform::guestspace::WINDOW - 16;
        let values: Vec<u32> = (0..513).map(|i| i * 17 + 3).collect();
        put(edge, &values);
        let hole = crate::mem::GUEST_BASE + 0x7f00_0000;
        put(hole, &[17]);
        for (addr, n) in [(edge, 0), (edge, 1), (edge, 4), (edge, 8), (edge, 33), (edge, 513),
                          (edge + 1, 4), (hole + crate::mem::PAGE - 4, 2), (hole + crate::mem::PAGE, 4)] {
            let snapshots = [false, true].map(|on| {
                super::super::DIRECT_READER.with(|c| c.set(on));
                let mut reader = super::super::Reader::new(0);
                let mut out = vec![0xdead_beef; n];
                let ok = reader.read_into(addr, &mut out);
                (ok, out, reader.reads, reader.words, reader.unread)
            });
            assert_eq!(snapshots[0], snapshots[1], "reader block at {addr:#x}, {n} dwords");
        }
        println!("reader_edges,9,equal");
        let comparison_base = crate::mem::GUEST_BASE + 0x6d00_0000;
        let comparison_data: Vec<u32> = (0..32).map(|i| i * 31 + 5).collect();
        put(comparison_base, &comparison_data);
        let cases: Vec<Vec<(u64, u64)>> = vec![vec![], vec![(comparison_base, 0)],
            vec![(comparison_base, 4)], vec![(comparison_base, 32)],
            vec![(comparison_base, 4), (comparison_base + 28, 12)],
            vec![(comparison_base + 16, 16), (comparison_base, 12), (comparison_base + 16, 4)]];
        let mut checked = 0;
        for reads in &cases {
            let expected: Vec<u32> = reads.iter().flat_map(|&(a,n)| {
                let i = ((a - comparison_base)/4) as usize;
                comparison_data[i..i+(n/4) as usize].iter().copied()
            }).collect();
            for length in 0..=expected.len()+2 {
                let mut wanted = expected.clone();
                wanted.resize(length, 0xdead_beef);
                for mismatch in [None, Some(0usize), expected.len().checked_sub(1)] {
                    let mut words = wanted.clone();
                    if let Some(i) = mismatch.filter(|&i| i < words.len()) { words[i] ^= 1; }
                    let answers = [false,true].map(|on| {
                        super::super::DIRECT_PICKS.with(|c| c.set(on));
                        super::super::same_words(reads, &words)
                    });
                    assert_eq!(answers[0], answers[1], "comparison reads={reads:?} expected_len={length}");
                    if mismatch.is_none() && length >= expected.len() {
                        assert_eq!(answers[1], Some(&words[expected.len()..]));
                    }
                    checked += 1;
                }
            }
        }
        super::super::DIRECT_PICKS.with(|c| c.set(true));
        println!("comparison_cases,{checked},equal");

        let mut cache = vec![0u64; 64 * 1024 * 1024 / 8];
        for path in std::env::var("DS_BENCH_DRAWS").expect("DS_BENCH_DRAWS").split(',') {
            let b = std::fs::read(path).unwrap();
            let f: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let (ps, vs) = (f[2] as u64 | (f[3] as u64) << 32, f[4] as u64 | (f[5] as u64) << 32);
            let (na, nb) = (f[6] as usize, f[7] as usize);
            let mut i = 8;
            for (a, n) in [(ps, na), (vs, nb)] {
                for (k, w) in f[i..i + n].chunks(1024).enumerate() { put(a + 4096 * k as u64, w); }
                i += n;
            }
            guest_gpu::shader_metadata::register_shader(ps, 1, 4 * na, Default::default);
            let ctx = f[i..i + 1024].to_vec();
            i += 1024;
            let mut draws = Vec::new();
            while i < f.len() {
                let sh = f[i + 2..i + 258].to_vec();
                let (nu, nr, nw) = (f[i + 258] as usize, f[i + 259] as usize, f[i + 260] as usize);
                i += 261 + nu;
                let ranges = (0..nr).map(|k| (f[i + 3*k] as u64 | (f[i + 3*k+1] as u64) << 32, f[i + 3*k+2])).collect();
                i += 3 * nr;
                draws.push(Draw { sh, ranges, words: f[i..i+nw].to_vec() });
                i += nw;
            }
            let prep = |d: &Draw| super::super::prepare_ps(&Regs { sh: &d.sh, ctx: &ctx });
            // Learn every recorded form before measuring hardware-cache pressure.
            for lean in [0, 1] {
                assert!(tune::set("lean", lean));
                for d in &draws { set(d); prep(d).unwrap(); prep(d).unwrap(); }
            }
            for d in &draws {
                set(d);
                assert!(tune::set("lean", 0));
                let a = prep(d).unwrap();
                assert!(tune::set("lean", 1));
                prep(d).unwrap();
                let b = prep(d).unwrap();
                assert!(differences(&a, &b).is_empty(), "{:?}", differences(&a, &b));
                assert_eq!(a.sgpr_data, b.sgpr_data);
            }
            println!("equal,{ps:016x},{}", draws.len());
            // Exact same-loop results, including the order of reads and words, before speed.
            for d in &draws {
                set(d);
                prep(d).unwrap();
                prep(d).unwrap();
                let before = STATS[0].load(Ordering::Relaxed);
                let two = [false, true].map(|on| {
                    super::super::ONE_WORD_PICKS.with(|c| c.set(on));
                    prep(d).unwrap()
                });
                assert_eq!(STATS[0].load(Ordering::Relaxed) - before, 2, "equality needs the same lean route");
                assert!(differences(&two[0], &two[1]).is_empty());
                assert_eq!(two[0].reads, two[1].reads);
                assert_eq!(two[0].words, two[1].words);
                assert_eq!(two[0].data_loads, two[1].data_loads);
                assert_eq!(two[0].sgpr_data, two[1].sgpr_data);
                assert_eq!((two[0].addr, two[0].code_hash, two[0].map_gen, two[0].images_gen),
                           (two[1].addr, two[1].code_hash, two[1].map_gen, two[1].images_gen));
            }
            println!("scalar_equal,{ps:016x},{}", draws.len());
            println!("pick_shapes,{ps:016x},{:?}", super::super::profile_pick_shapes());
            if std::env::var_os("DS_BENCH_PROFILE_ONLY").is_none() {
            println!("race,program,pair,cold,old_ns,new_ns,count");
            for cold in [false, true] {
                for pair in 0..8 {
                    let mut total = [0u128; 2];
                    let mut counts = [0u64; 2];
                    for on in if pair % 2 == 0 { [0, 1] } else { [1, 0] } {
                        super::super::ONE_WORD_PICKS.with(|c| c.set(on != 0));
                        for d in draws.iter().step_by(if cold { 4 } else { 1 }) {
                            set(d);
                            prep(d).unwrap();
                            if cold { evict(&mut cache); }
                            let before = STATS[0].load(Ordering::Relaxed);
                            let t0 = std::time::Instant::now();
                            for _ in 0..if cold { 1 } else { 8 } {
                                std::hint::black_box(prep(d).unwrap());
                                counts[on] += 1;
                            }
                            total[on] += t0.elapsed().as_nanos();
                            assert_eq!(STATS[0].load(Ordering::Relaxed) - before, if cold { 1 } else { 8 }, "not served by lean lane");
                        }
                    }
                    assert_eq!(counts[0], counts[1]);
                    println!("race,{ps:016x},{pair},{},{:.2},{:.2},{}", cold as u8,
                        total[0] as f64/counts[0] as f64, total[1] as f64/counts[1] as f64, counts[0]);
                }
            }
            }
            super::super::DIRECT_PICKS.with(|c| c.set(true));
            super::super::ONE_WORD_PICKS.with(|c| c.set(true));
            // Both accepted direct readers remain enabled in both arms and in this baseline.
            super::super::DIRECT_READER.with(|c| c.set(true));
            println!("parts,program,pair,cold,outer,plan_reader,resources,depth_translation,scalar,result,total_ns,count");
            for pair in 0..8 {
                for cold in if pair % 2 == 0 { [false,true] } else { [true,false] } {
                    let mut sum = [0u64; 6];
                    let mut detail = [[0u64; 2]; 19];
                    let mut elapsed = 0u128;
                    let mut count = 0;
                    for d in draws.iter().step_by(4) {
                        set(d);
                        prep(d).unwrap();
                        if cold { evict(&mut cache); }
                        RESOURCE.with(|c| c.set([[0; 2]; 19]));
                        PROFILE.with(|p| *p.borrow_mut() = Some((std::time::Instant::now(), [0; 6])));
                        let start = std::time::Instant::now();
                        let p = prep(d).unwrap();
                        elapsed += start.elapsed().as_nanos();
                        let row = PROFILE.with(|p| p.borrow_mut().take().unwrap().1);
                        for (a, b) in sum.iter_mut().zip(row) { *a += b; }
                        let sub = RESOURCE.with(|c| c.get());
                        for (a, b) in detail.iter_mut().zip(sub) { a[0] += b[0]; a[1] += b[1]; }
                        std::hint::black_box(p);
                        count += 1;
                    }
                    println!("parts,{ps:016x},{pair},{},{},{},{},{},{},{},{},{}", cold as u8,
                        sum[0]/count, sum[1]/count, sum[2]/count, sum[3]/count, sum[4]/count, sum[5]/count,
                        elapsed/count as u128, count);
                    for (k, d) in detail.iter().enumerate() {
                        println!("resource,{ps:016x},{pair},{},{k},{},{}", cold as u8, d[0]/count, d[1]/count);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_recorded_draws() {
        crate::mem::reserve_guest_range().unwrap();
        for path in std::env::var("DS_BENCH_DRAWS").expect("DS_BENCH_DRAWS").split(',') {
            let b = std::fs::read(path).unwrap();
            let f: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let (ps, vs) = (f[2] as u64 | (f[3] as u64) << 32, f[4] as u64 | (f[5] as u64) << 32);
            let (na, nb) = (f[6] as usize, f[7] as usize);
            let mut i = 8;
            for (a, n) in [(ps, na), (vs, nb)] {
                for (k, w) in f[i..i + n].chunks(1024).enumerate() {
                    put(a + 4096 * k as u64, w);
                }
                i += n;
            }
            // (The lane takes only programs of a registered shader object.)
            guest_gpu::shader_metadata::register_shader(ps, 1, 4 * na, Default::default);
            let ctx = f[i..i + 1024].to_vec();
            i += 1024;
            let mut draws = Vec::new();
            while i < f.len() {
                let sh = f[i + 2..i + 258].to_vec();
                let (nu, nr, nw) = (f[i + 258] as usize, f[i + 259] as usize, f[i + 260] as usize);
                i += 261 + nu;
                let ranges = (0..nr).map(|k| (f[i + 3 * k] as u64 | (f[i + 3 * k + 1] as u64) << 32, f[i + 3 * k + 2])).collect();
                i += 3 * nr;
                draws.push(Draw { sh, ranges, words: f[i..i + nw].to_vec() });
                i += nw;
            }
            let prep = |d: &Draw| super::super::prepare_ps(&Regs { sh: &d.sh, ctx: &ctx });
            if let Some(Err(why)) = draws.first().map(|d| { set(d); prep(d).map(|_| ()) }) {
                println!("{ps:#x}: left out: {why}");
                continue;
            }
            // (The full path makes the plans and translations; the lane learns them.)
            for on in [0, 1] {
                assert!(tune::set("shared_parts", on));
                for d in &draws {
                    set(d);
                    for _ in 0..2 {
                        prep(d).unwrap();
                    }
                }
            }
            let mut sums = [[0u64; 4]; 2];
            let (mut lean, mut same) = (0, 0);
            for d in &draws {
                set(d);
                let mut got = Vec::new();
                for on in [0, 1u64] {
                    assert!(tune::set("shared_parts", on));
                    // (A setting's change drops the templates the lane starts from: made again first.)
                    prep(d).unwrap();
                    let before = (STATS[0].load(Ordering::Relaxed), PARTS_MADE.with(|c| c.get()), super::super::LEAVES_MADE.with(|c| c.get()));
                    let p = prep(d).unwrap();
                    lean += STATS[0].load(Ordering::Relaxed) - before.0;
                    let s = &mut sums[on as usize];
                    s[0] += p.found.reads.len() as u64;
                    s[1] += p.found.words.len() as u64;
                    s[2] += PARTS_MADE.with(|c| c.get()) - before.1;
                    s[3] += super::super::LEAVES_MADE.with(|c| c.get()) - before.2;
                    got.push(p);
                }
                let recorded: Vec<(u64, u64)> = d.ranges.iter().map(|r| (r.0, r.1 as u64)).collect();
                let c = got.iter().map(|p| covered(&p.found.reads)).collect::<Vec<_>>();
                let d = differences(&got[0], &got[1]);
                assert!(d.is_empty() && got[0].sgpr_data == got[1].sgpr_data, "{d:?}");
                assert_eq!(c[0], c[1]);
                same += (c[1] == covered(&recorded)) as u32;
            }
            let n = draws.len() as u64;
            println!("{ps:#x}: {n} draws, {lean} of {} by the lane, both ways equal; bytes read as recorded in {same}", 2 * n);
            let why: Vec<String> = (1..WHY_NAMES.len()).map(|k| (WHY_NAMES[k], WHY[k].swap(0, Ordering::Relaxed))).filter(|w| w.1 != 0).map(|(k, n)| format!("{k} {n}")).collect();
            println!("  left to the full path as unsupported: {}", if why.is_empty() { "none".into() } else { why.join(", ") });
            for (on, s) in sums.iter().enumerate() {
                println!("  shared_parts {on}: a draw reads {} ranges, {} words; parts worked out {}, tree leaves and loads {}", s[0] / n, s[1] / n, s[2] / n, s[3] / n);
            }
            let d = &draws[draws.len() / 2];
            set(d);
            let mut us = [Vec::new(), Vec::new()];
            for turn in 0..40 {
                let on = [0, 1, 1, 0][turn % 4];
                assert!(tune::set("shared_parts", on as u64));
                let t = std::time::Instant::now();
                for _ in 0..250 {
                    std::hint::black_box(prep(d).unwrap());
                }
                us[on].push(t.elapsed().as_secs_f64() * 4e3);
            }
            for v in &mut us {
                v.sort_by(f64::total_cmp);
            }
            println!("  one draw over and over, us a preparation (median of 20 x 250): 0: {:.2}, 1: {:.2}", us[0][10], us[1][10]);
            // Evict only the compiled lean plan (and its translations). Analysis,
            // code, descriptor memory and the full-path translation remain warm.
            assert!(tune::set("lean", 1));
            prep(d).unwrap();
            println!("memo_replay,program,pair,cold_ns,warm_ns");
            for pair in 0..20 {
                let mut ns = [0u128; 2];
                for j in 0..100 {
                    for cold in if (pair + j) % 2 == 0 { [true,false] } else { [false,true] } {
                        if cold {
                            PLANS.with(|t| {
                                for e in &mut t.borrow_mut().v { *e = None; }
                            });
                        }
                        let t0 = std::time::Instant::now();
                        let p = prep(d).unwrap();
                        ns[(!cold) as usize] += t0.elapsed().as_nanos();
                        std::hint::black_box(p);
                    }
                }
                println!("memo_replay,{ps:016x},{pair},{:.2},{:.2}",ns[0] as f64 / 100.0,ns[1] as f64 / 100.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::analysis::BufLoad;

    #[test]
    fn scalar_load_reuse_preserves_nodes_and_load_parameters() {
        use rdna::analysis::ScalarLoad;
        let pointers = [
            Ptr::User(0),
            Ptr::Pc(16),
            Ptr::Mem(Shared::new(Ptr::User(2)), 8),
            Ptr::Base(Shared::new(Ptr::User(4)), 16),
        ];
        for count in [0, 1, 2, 64] {
            let mut plan = Plan::default();
            plan.loads = (0..count)
                .map(|i| ScalarLoad {
                    ptr: pointers[(i / 2) % pointers.len()].clone(),
                    offset: (i * 4) as u32,
                    dwords: (i % 4 + 1) as u32,
                })
                .collect();
            plan.load_data = (0..count).map(|i| i % 2 == 0).collect();
            for ids in [
                Vec::new(),
                vec![u32::MAX; count],
                vec![0; count],
                (0..count).map(|i| i as u32).collect(),
            ] {
                plan.chain_ids = ids;
                for chain_count in [0, 1, 4, u32::MAX] {
                    plan.chain_count = chain_count;
                    let mut a = Build::default();
                    let mut b = Build::default();
                    let x = compile_loads_original(&plan, &mut a);
                    let y = compile_loads_last(&plan, &mut b);
                    let mut c = Build::default();
                    assert_eq!(x, compile_loads_last(&plan, &mut c));
                    assert_eq!(a.v, c.v);
                    assert_eq!(x, y);
                    assert_eq!(a.v, b.v);
                    assert_eq!(a.parts, b.parts);
                    assert_eq!(a.at, b.at);
                }
            }
        }
        let mut plan = Plan::default();
        plan.loads = vec![
            ScalarLoad {
                ptr: Ptr::Mem(Shared::new(Ptr::User(0)), 8),
                offset: 0,
                dwords: 1
            };
            2
        ];
        plan.chain_count = 1;
        plan.chain_ids = vec![0; 2];
        let mut a = Build::default();
        a.v = (0..WIDE_NODES)
            .map(|i| {
                (
                    Ptr::Pc(i as u64),
                    Node {
                        from: Root::Pc(0),
                        off: 0,
                        mask: 0,
                        words: None,
                        hash: 0,
                    },
                )
            })
            .collect();
        let mut b = a.clone();
        ROOT_FAIL.with(|v| v.set(0));
        let x = compile_loads_original(&plan, &mut a);
        let why = ROOT_FAIL.with(|v| v.get());
        ROOT_FAIL.with(|v| v.set(0));
        let y = compile_loads_last(&plan, &mut b);
        assert!(x.is_none());
        assert_eq!(x, y);
        assert_eq!(why, ROOT_FAIL.with(|v| v.get()));
        assert_eq!(a.v, b.v);
    }

    /// Keys that share a slot (and so a set of any size up to PLAN_SLOTS).
    fn same_slot(n: usize) -> Vec<u64> {
        let want = table::slot::<false>(1, PLAN_SLOTS);
        (1u64..).filter(|&k| table::slot::<false>(k, PLAN_SLOTS) == want).take(n).collect()
    }

    /// Direct-mapped (as before): two keys of one slot displace each other at every put, and each
    /// names the other as displaced. In sets of 4: five keys of one set keep the four used last,
    /// and the one displaced is the least recently used, a get counting as a use.
    #[test]
    fn plan_table_displaces_only_the_least_recently_used_of_a_set() {
        let k = same_slot(5);
        let mut t: Table<u32> = Table::new();
        assert_eq!(t.put(k[0], 1, 10, false), None);
        assert_eq!(t.put(k[1], 1, 11, false), Some(k[0]), "direct-mapped: the slot's key displaced");
        assert_eq!(t.get(k[0], 1, |_| true), None);
        assert_eq!(t.put(k[0], 1, 10, false), Some(k[1]));
        let mut t: Table<u32> = Table::new();
        for (n, &key) in k[..4].iter().enumerate() {
            assert_eq!(t.put(key, 4, n as u32, false), None, "a set of four holds four");
        }
        assert_eq!(t.get(k[0], 4, |_| true), Some(0), "k0 used again: k1 is now the least recent");
        assert_eq!(t.put(k[4], 4, 4, false), Some(k[1]));
        assert_eq!(t.get(k[0], 4, |_| true), Some(0));
        assert_eq!(t.get(k[1], 4, |_| true), None);
        assert_eq!(t.put(k[0], 4, 7, false), None, "the same key replaced in place");
        assert_eq!(t.get(k[0], 4, |&v| v == 7), Some(7));
        assert_eq!(t.get(k[0], 4, |&v| v == 0), None, "`ok` refuses");
    }


    /// `tune lean_chains` is the process's: held by each test that sets it, or one turned it off
    /// under another (2026-12-27).
    static CHAINS_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Guest memory for the chains: at `a` 70 pointers (to 16-byte records at `a + 0x1000`, whose
    /// first two words are the record's number times 3, plus 1 and 2), at `a + 0x2000` the two
    /// words of `a + 0x1000`. Mapped and written once: the tests that share it run on any thread.
    fn memory() -> u64 {
        static ONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *ONCE.get_or_init(map_memory)
    }

    fn map_memory() -> u64 {
        crate::mem::reserve_guest_range().unwrap();
        let len = 4 * crate::mem::PAGE;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
        let mut m = crate::mem::MEM.lock();
        let a = m.find_free(crate::mem::MMAP_BASE, len, crate::mem::PAGE, crate::mem::TITLE_END).unwrap();
        m.map(a, len, crate::mem::VmaKind::Internal, prot, 0, 0, "lean chains test").unwrap();
        drop(m);
        unsafe {
            for i in 0..70u64 {
                *(::platform::guestspace::host(((a + 8 * i)) as u64) as *mut u64) = a + 0x1000 + 16 * i;
                *(::platform::guestspace::host(((a + 0x1000 + 16 * i)) as u64) as *mut u32) = 3 * i as u32 + 1;
                *(::platform::guestspace::host(((a + 0x1004 + 16 * i)) as u64) as *mut u32) = 3 * i as u32 + 2;
            }
            *(::platform::guestspace::host(((a + 0x2000)) as u64) as *mut u64) = a + 0x1000;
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
        let mut vals = ValsBack(Vals::take(nodes.len()));
        let mut rd = Reader::lean(0, [0; 3]);
        let got: Vec<Option<u64>> = roots.iter().map(|&r| root_val(r, &nodes, &mut vals, &mut rd, &user, 0)).collect();
        (want, got, covered(&full.reads), covered(&rd.reads), nodes.len())
    }

    #[test]
    fn wide_plans_and_pointers_of_words_read_what_the_full_path_reads() {
        let a = memory();
        let _switch = CHAINS_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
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
        let a = memory();
        let _switch = CHAINS_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::gpu::tune::set("lean_chains", 1));
        let user = [a as u32, (a >> 32) as u32];
        let lo = Prov::Expr(Shared::new(Expr::Bin(BinOp::Add, Shared::new(Expr::Leaf(Prov::User(0))), Shared::new(Expr::Leaf(Prov::Const(0x1000))))));
        let words = Shared::new(Ptr::Words(Shared::new([lo, Prov::User(1)])));
        let ch = [Ptr::Mem(words.clone(), 16), (*words).clone()];
        let mut full = Reader::new(0);
        let want: Vec<Option<u64>> = ch.iter().map(|p| full.ptr(p, &user)).collect();
        let mut nodes = Build::default();
        let roots: Vec<Root> = ch.iter().map(|p| root_of(p, &mut nodes).expect("compiled")).collect();
        assert!(nodes.iter().any(|(_, n)| matches!(n.words, Some((Word::Full(_, false, _), Word::User(1))))));
        let mut vals = ValsBack(Vals::take(nodes.len() + nodes.parts.len()));
        let mut rd = Reader::lean(0, [0; 3]);
        let got: Vec<Option<u64>> = roots.iter().map(|&r| root_val(r, &nodes, &mut vals, &mut rd, &user, 0)).collect();
        assert_eq!(want, got);
        assert_eq!(got[1], Some(a + 0x1000));
        assert_eq!(got[0], Some((4 | 5u64 << 32) as u64));
        assert_eq!(covered(&full.reads), covered(&rd.reads));
    }

    /// Expressions of every kind that share their leaves, some within one another: each part is worked
    /// out once, with the tree's values; the side a `Select` does not take, unreadable here, is not
    /// looked at, and one it does take gives none.
    #[test]
    fn shared_parts_give_what_the_trees_give_and_are_worked_out_once() {
        let a = memory();
        let user = [a as u32, (a >> 32) as u32, 40, 0];
        let e = |x: Expr| Shared::new(x);
        let leaf = |p: Prov| e(Expr::Leaf(p));
        let (lo, hi) = (leaf(Prov::Mem(Ptr::User(0), 0x2000)), leaf(Prov::Mem(Ptr::User(0), 0x2004)));
        let c = |v: u32| leaf(Prov::Const(v));
        // (Pointers made as the programs make them: an address read from memory plus an offset.)
        let at = |off: u32| {
            let l = Prov::Expr(e(Expr::Bin(BinOp::Add, lo.clone(), c(off))));
            let carry = e(Expr::Bin(BinOp::Carry, lo.clone(), c(off)));
            Ptr::Words(Shared::new([l, Prov::Expr(e(Expr::Bin(BinOp::Add, hi.clone(), carry)))]))
        };
        let nowhere = Ptr::Words(Shared::new([Prov::Const(0x40), Prov::Const(0)]));
        let bad = e(Expr::Load(nowhere, 0, c(0)));
        let half = |take: u32| Expr::Select(CmpOp::Eq, leaf(Prov::User(2)), take, e(Expr::Load(Ptr::User(0), 0x1000, leaf(Prov::User(2)))), bad.clone());
        // (User word 2 is 40: below 41, not below 40.)
        let when = |n: u32, other: Option<Shared<Expr>>| Expr::When(CmpOp::Lt, leaf(Prov::User(2)), c(n), hi.clone(), other);
        let buf = |records: u32| BufLoad { base: Ptr::User(0), word1: Prov::Const(16 << 16), records: Prov::Const(records), at: 0x1000, reg: Expr::Leaf(Prov::User(2)) };
        let record = RecordWord { base: Ptr::User(0), word1: Prov::Const(16 << 16), records: Prov::Const(0x200), at: 4, step: 0, from: Prov::Const(0), first: Prov::Const(0x101), most: rdna::analysis::LIST };
        let word = |x: Expr| Prov::Expr(e(x));
        let mut all: Vec<Prov> = (0..60u32).map(|i| Prov::Mem(at(16 * i), 4)).collect();
        all.extend([
            word(Expr::Bfe(lo.clone(), c(8 << 16 | 4))),
            word(Expr::Bfe(lo.clone(), c(32 << 16))),
            word(Expr::Bfe64(lo.clone(), hi.clone(), c(20 << 16 | 28), false)),
            word(Expr::Bfe64(lo.clone(), hi.clone(), c(40 << 16 | 4), true)),
            word(half(40)),
            word(half(41)),
            word(when(41, Some(bad.clone()))),
            word(when(40, Some(lo.clone()))),
            word(when(40, None)),
            word(when(40, Some(bad.clone()))),
            word(Expr::Buf(Shared::new(buf(0x200)))),
            word(Expr::Buf(Shared::new(buf(4)))),
            word(Expr::Bin(BinOp::Mul, lo.clone(), e(Expr::Bin(BinOp::Shl, hi.clone(), c(3))))),
            Prov::Record(Shared::new(record.clone())),
            Prov::Record(Shared::new(RecordWord { records: Prov::Const(1), ..record })),
            Prov::PtrHi(at(48), 8),
            Prov::Unknown,
        ]);
        let mut full = Reader::new(0);
        let want: Vec<Option<u32>> = all.iter().map(|p| full.eval(p, &user)).collect();
        let mut nodes = Build::default();
        let parts: Vec<u16> = all.iter().map(|p| nodes.prov_part(p).unwrap()).collect();
        let mut vals = ValsBack(Vals::take(nodes.len() + nodes.parts.len()));
        let mut rd = Reader::lean(0, [0; 3]);
        let made = PARTS_MADE.with(|c| c.get());
        let got: Vec<Option<u32>> = parts.iter().map(|&i| part_val(i, &nodes, &mut vals, &mut rd, &user, 0).map(|v| v as u32)).collect();
        assert_eq!(got, want);
        assert_eq!(want.iter().filter(|w| w.is_none()).count(), 4, "the unreadable side taken twice, no other side, and the word without a rule");
        assert_eq!(covered(&full.reads), covered(&rd.reads));
        assert_eq!(rd.reads.iter().filter(|r| r.0 == a + 0x2000).count(), 1, "the address is read once");
        let once = PARTS_MADE.with(|c| c.get()) - made;
        assert!(once <= nodes.parts.len() as u64 + 2, "{once} worked out of {}", nodes.parts.len());
        let read = rd.reads.len();
        let again: Vec<Option<u32>> = parts.iter().map(|&i| part_val(i, &nodes, &mut vals, &mut rd, &user, 0).map(|v| v as u32)).collect();
        assert_eq!(again, want);
        assert_eq!(rd.reads.len(), read, "asked again: nothing is read");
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

/// Programs that call functions far from them.
#[cfg(test)]
mod joined_tests {
    use super::*;
    use crate::gpu::{cp::{Cp, Space}, shaders};
    use rdna::asm::{Asm, Src};

    /// Guest memory at or above `from`.
    fn guest(from: u64) -> u64 {
        crate::mem::reserve_guest_range().unwrap();
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
        let mut m = crate::mem::MEM.lock();
        let a = m.find_free(from, crate::mem::PAGE, crate::mem::PAGE, crate::mem::TITLE_END).unwrap();
        m.map(a, crate::mem::PAGE, crate::mem::VmaKind::Internal, prot, 0, 0, "joined programs test").unwrap();
        a
    }

    fn put(a: u64, words: &[u32]) {
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), ::platform::guestspace::host(a) as *mut u32, words.len()) };
    }

    /// A program the title made a shader object of: only those have templates, and so the short way.
    fn put_program(a: u64, words: &[u32]) {
        put(a, words);
        guest_gpu::shader_metadata::register_shader(a, 0, 4 * words.len(), Default::default);
    }

    /// A function that loads `v[to]` through the V# at s[8:11] and works on it, `len` instructions.
    fn function(to: u16, len: usize) -> Vec<u32> {
        let mut a = Asm::default();
        a.mubuf("buffer_load_dword", to, 0, 8, Src::I(0), 4 * to, false, false);
        for k in 2..len {
            a.vop2("v_xor_b32", to, Src::I((k % 60) as i32), to);
        }
        a.sop1("s_setpc_b64", 0, Src::S(14));
        a.end();
        a.words()
    }

    /// Calls the functions at s[0:1] and s[2:3], stores what the first loaded; without them (`calls`
    /// false) stores alone.
    fn main_program(calls: bool) -> Vec<u32> {
        let mut a = Asm::default();
        if calls {
            a.sop1("s_swappc_b64", 14, Src::S(0));
            a.sop1("s_swappc_b64", 14, Src::S(2));
        }
        a.mubuf("buffer_store_dword", 1, 0, 4, Src::I(0), 0, false, false);
        a.end();
        a.words()
    }

    fn command(code: u64, f: [u64; 2], data: u64) -> Cp {
        let mut cp = Cp::new("joined programs", false);
        for (r, v) in [(0x20C, (code >> 8) as u32), (0x20D, (code >> 40) as u32), (0x212, crate::gpu::rundispatch::RSRC1_TITLE), (0x213, 12 << 1), (0x207, 64), (0x208, 1), (0x209, 1)] {
            cp.write_reg(Space::Sh, r, v);
        }
        let v = |a: u64| [a as u32, (a >> 32) as u32, 1024, 3 << 28 | 20 << 12 | 0xFAC];
        let user = [f[0] as u32, (f[0] >> 32) as u32, f[1] as u32, (f[1] >> 32) as u32].into_iter().chain(v(data)).chain(v(data + 1024));
        for (k, w) in user.enumerate() {
            cp.write_reg(Space::Sh, 0x240 + k as u32, w);
        }
        cp
    }

    /// `join_items` takes a later command as the first one's program only when it calls the same.
    #[test]
    fn commands_that_call_other_functions_are_not_merged() {
        let code = guest(crate::mem::MMAP_BASE);
        let far = guest(code + (5 << 30));
        put_program(code, &main_program(true));
        put(far, &function(1, 9));
        put(far + 0x400, &function(2, 9));
        let p = shaders::prepare_compute(&command(code, [far, far + 0x400], code), false).unwrap();
        let first: [u32; 16] = std::array::from_fn(|k| k as u32 + 1);
        for k in 0..16 {
            let mut other = first;
            other[k] ^= 1;
            assert_eq!(super::super::same_calls(p.code_hash, &first, &other), k >= 4, "user word {k}");
        }
        assert!(super::super::same_calls(p.code_hash ^ 1, &first, &[0; 16]), "a program without calls");
    }

    /// What is kept of a program with far functions is the program: the preparation of a later
    /// start comes to the translation its dispatch looks for. Another word, a function within reach
    /// (its address is part of the name) or the other wave size: none.
    #[test]
    fn a_program_with_far_functions_can_be_made_ahead() {
        use super::super::{decode_named, farkept, names_code};
        let code = guest(crate::mem::MMAP_BASE);
        let far = guest(code + (5 << 30));
        put_program(code, &main_program(true));
        put(far, &function(1, 11));
        put(far + 0x400, &function(2, 13));
        let p = shaders::prepare_compute(&command(code, [far, far + 0x400], code), false).unwrap();
        let form = farkept::kept(p.code_hash).expect("kept under the name it runs by");
        assert!(names_code(&form, p.code_hash) && !names_code(&form, p.code_hash ^ 1));
        assert!(decode_named(&form, p.code_hash).unwrap().iter().all(|i| i.name() != Some("s_swappc_b64")));
        assert!(farkept::alone(&form) && !farkept::alone(&main_program(true)), "kept alive by the start's own job");
        let spec = p.tr.spec.clone();
        let made = shaders::translate_code_for_spec(&form, p.code_hash, spec.clone()).unwrap();
        assert_eq!(made.key, p.tr.key, "the translation the dispatch uses");
        // Its code is kept with its specs, also where a store has those from before (until
        // 2027-01-01 only with specs seen for the first time: 20 programs of a store had none).
        use crate::gpu::precompile;
        let insts = decode_named(&form, p.code_hash).unwrap();
        let plan = shaders::kept_plan(&insts, p.code_hash, spec.user_sgprs, spec.user_base);
        precompile::first_translation(code, &insts, &plan, p.code_hash, &spec);
        assert!(precompile::has_code(p.code_hash), "kept as its specs are learned");
        assert!(precompile::forget_code(p.code_hash));
        precompile::first_translation(code, &insts, &plan, p.code_hash, &spec);
        assert!(precompile::has_code(p.code_hash), "kept though its specs were known");
        let mut other = spec;
        other.wave64 = !other.wave64;
        assert!(shaders::translate_code_for_spec(&form, p.code_hash, other).is_err(), "the other wave size");
        for at in 2..form.len() {
            let mut bad = form.clone();
            bad[at] ^= 1 << 8;
            assert!(!names_code(&bad, p.code_hash), "word {at} of {}", form.len());
            assert!(!names_code(&form[..at], p.code_hash), "cut off at {at}");
        }
        // The same functions elsewhere: the same name.
        let away = guest(far + (1 << 30));
        put(away, &function(1, 11));
        put(away + 0x400, &function(2, 13));
        let q = shaders::prepare_compute(&command(code, [away, away + 0x400], code), false).unwrap();
        assert_eq!(q.code_hash, p.code_hash);
        // One of them within reach: in the program's own page. (Memory asked for near it can lie
        // out of reach, where other tests hold what is between.)
        let near = code + crate::mem::PAGE / 2;
        assert!(4 * main_program(true).len() as u64 <= crate::mem::PAGE / 2);
        put(near, &function(2, 13));
        let n = shaders::prepare_compute(&command(code, [far, near], code), false).unwrap();
        assert!(n.code_hash != p.code_hash && farkept::kept(n.code_hash).is_none(), "named by an address");
    }

    /// The same through `join_items`: a later command with other data is taken, one that calls
    /// another function is not (it got the first one's program until 2026-12-31).
    #[test]
    fn a_later_command_with_another_function_is_prepared_by_itself() {
        let code = guest(crate::mem::MMAP_BASE);
        let data = guest(crate::mem::MMAP_BASE);
        let far = guest(code + (5 << 30));
        put_program(code, &main_program(true));
        put(far, &function(1, 9));
        put(far + 0x400, &function(2, 9));
        put(far + 0x800, &function(1, 15));
        let words = |cp: &Cp| -> [u32; 16] { std::array::from_fn(|k| cp.reg(Space::Sh, 0x240 + k as u32)) };
        let first = command(code, [far, far + 0x400], data);
        let join = |p: &Prepared, later: &Cp| {
            let mut block = p.sgpr_data.clone();
            let (mut items, mut reads) = (Vec::new(), Vec::new());
            let mut jf = JoinFirst::new(words(&first));
            let (us, ub) = (p.tr.spec.user_sgprs, p.tr.spec.user_base);
            join_items(p.addr, p.code_hash, &words(later), us, ub, &p.found, &mut jf, &mut block, &mut items, &mut reads)
        };
        let p = shaders::prepare_compute(&first, false).unwrap();
        // (The first question makes the plan of the short way, the next full preparation its translation.)
        let _ = join(&p, &first);
        let p = shaders::prepare_compute(&first, false).unwrap();
        assert_eq!(join(&p, &first), Some(0), "the same command");
        // (Other data to read, s[8]; a command that writes elsewhere, s[4], is never taken.)
        let mut elsewhere = command(code, [far, far + 0x400], data);
        elsewhere.write_reg(Space::Sh, 0x240 + 8, data as u32 + 2048);
        let other_data = join(&p, &elsewhere);
        assert!(other_data.is_some_and(|m| m != 0), "other data: {other_data:?}");
        assert_eq!(join(&p, &command(code, [far + 0x800, far + 0x400], data)), None, "another function");
        assert_ne!(shaders::prepare_compute(&command(code, [far + 0x800, far + 0x400], data), false).unwrap().code_hash, p.code_hash);
    }
}

/// Textures picked while the program runs.
#[cfg(test)]
mod picked_tests {
    use super::*;
    use crate::gpu::{cp::{Cp, Space}, shaders, tune};
    use rdna::asm::{Asm, Src};

    /// The switch is the process's.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn guest() -> u64 {
        crate::mem::reserve_guest_range().unwrap();
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
        let mut m = crate::mem::MEM.lock();
        let a = m.find_free(crate::mem::MMAP_BASE, crate::mem::PAGE, crate::mem::PAGE, crate::mem::TITLE_END).unwrap();
        m.map(a, crate::mem::PAGE, crate::mem::VmaKind::Internal, prot, 0, 0, "picked textures test").unwrap();
        a
    }

    fn put(a: u64, words: &[u32]) {
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), ::platform::guestspace::host(a) as *mut u32, words.len()) };
    }

    /// s14 = the material's texture number from the constants at s[8:11]; its T# from the table at
    /// s[4:7]; a texel of it stored through s[0:3].
    fn program() -> Vec<u32> {
        let mut a = Asm::default();
        a.raw(&[
            0xf420_0384, 0xfa00_0084, // s_buffer_load_dword s14, s[8:11], 0x84
            0x8f0d_850e, // s_lshl_b32 s13, s14, 5
            0xf42c_0502, 0x1a00_0000, // s_buffer_load_dwordx8 s[20:27], s[4:7], s13
            0xf000_0708, 0x0005_1e26, // image_load v[30:32], v[38:39], s[20:27] dim 2D
        ]);
        a.mubuf("buffer_store_dword", 30, 0, 0, Src::I(0), 0, false, false);
        a.end();
        a.words()
    }

    /// Two dispatches' memory: code, constants (page + 0x1000 k), and the table at + 0x3000: none,
    /// a texture, one of a type but no format, one of a format but no image type, no address.
    struct Scene {
        at: u64,
    }

    impl Scene {
        fn new() -> Scene {
            let at = guest();
            let words = program();
            put(at, &words);
            guest_gpu::shader_metadata::register_shader(at, 0, 4 * words.len(), Default::default);
            let sharp = |base: u64, format: u32, ty: u32| [(base >> 8) as u32, (base >> 40) as u32 | format << 20 | 3 << 30, 15 | 63 << 14, ty << 28 | 0xFAC, 0, 0, 0, 0];
            let real = sharp(at + 0x2000, 56, 9);
            for (k, t) in [[0; 8], real, sharp(at + 0x2000, 0, 9), sharp(at + 0x2000, 56, 3), sharp(0, 56, 9)].iter().enumerate() {
                put(at + 0x3000 + 32 * k as u64, t);
            }
            Scene { at }
        }

        /// The command of the material whose texture is number `k`.
        fn command(&self, k: u32) -> Cp {
            let constants = self.at + 0x1000 + 0x100 * k as u64;
            put(constants + 0x84, &[k]);
            let mut cp = Cp::new("picked textures", false);
            for (r, v) in [(0x20C, (self.at >> 8) as u32), (0x20D, (self.at >> 40) as u32), (0x212, crate::gpu::rundispatch::RSRC1_TITLE), (0x213, 12 << 1), (0x207, 64), (0x208, 1), (0x209, 1)] {
                cp.write_reg(Space::Sh, r, v);
            }
            let v = |a: u64, bytes: u32| [a as u32, (a >> 32) as u32, bytes, 3 << 28 | 20 << 12 | 0xFAC];
            for (n, w) in v(self.at + 0x2800, 1024).into_iter().chain(v(self.at + 0x3000, 1024)).chain(v(constants, 0x100)).enumerate() {
                cp.write_reg(Space::Sh, 0x240 + n as u32, w);
            }
            cp
        }
    }

    fn refused() -> u64 {
        FAIL_AT[2].load(Ordering::Relaxed)
    }

    /// Each kind of no texture, and a texture between them, as the full path prepares it.
    #[test]
    fn a_picked_texture_that_is_none_is_bound_as_the_full_path_binds_it() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let scene = Scene::new();
        let commands: Vec<Cp> = (0..5).map(|k| scene.command(k)).collect();
        let prepare = |c: &Cp| shaders::prepare_compute(c, false).unwrap();
        assert!(tune::set("picked_null", 0));
        let full: Vec<Prepared> = commands.iter().map(prepare).collect();
        let image = full[0].tr.plan.resources.iter().position(|r| r.kind == ResKind::Image).expect("a texture");
        assert!(matches!(full[0].tr.plan.resources[image].dwords[0], Prov::Expr(_)), "picked: {:?}", full[0].tr.plan.resources[image].dwords[0]);
        let none = |p: &Prepared| matches!(&p.found.resources[image], Resolved::Image(t) if !t.has_address());
        assert_eq!(full.iter().map(none).collect::<Vec<_>>(), [true, false, true, true, true]);
        // (Another test that sets a switch or registers a shader meanwhile sends the next
        // preparation past the short way, uncounted: rounds are made until the count is there.)
        const ROUNDS: usize = 100;
        // Without the switch every one that is none is refused, each time.
        let before = refused();
        let mut rounds = 0;
        while rounds < 3 || refused() - before < 12 {
            rounds += 1;
            assert!(rounds <= ROUNDS, "refused {} in {ROUNDS} rounds", refused() - before);
            commands.iter().zip(&full).for_each(|(c, f)| assert!(compare(&prepare(c), f, false)));
        }
        assert!(tune::set("picked_null", 1));
        commands.iter().for_each(|c| drop(prepare(c)));
        let (before, served) = (refused(), STATS[0].load(Ordering::Relaxed));
        let bound = PICKED[0].load(Ordering::Relaxed);
        let mut rounds = 0;
        while rounds < 3 || PICKED[0].load(Ordering::Relaxed) < bound + 12 || STATS[0].load(Ordering::Relaxed) < served + 15 {
            rounds += 1;
            assert!(rounds <= ROUNDS, "the short way did not serve them");
            for (c, f) in commands.iter().zip(&full) {
                let p = prepare(c);
                assert!(compare(&p, f, false));
                assert!(p.tr.spec == f.tr.spec && p.tr.key == f.tr.key);
                assert_eq!(none(&p), none(f));
            }
        }
        assert_eq!(refused(), before);
        assert!(picked_line().starts_with("picked textures"));
        // The descriptor at its place changes: the next preparation has the texture.
        let real: Vec<u32> = (0..8).map(|k| unsafe { *(::platform::guestspace::host(scene.at + 0x3000 + 32 + 4 * k) as *const u32) }).collect();
        put(scene.at + 0x3000, &real);
        assert!(!none(&prepare(&commands[0])));
        assert!(tune::set("picked_null", 1));
    }

    /// A picked texture that is none by the full path (0) and the short way (1), 24 pairs by turns:
    /// `<test binary> race_picked_null --ignored --nocapture --test-threads 1`.
    #[test]
    #[ignore = "a race: processor time only"]
    fn race_picked_null() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let scene = Scene::new();
        const N: usize = 4000;
        // (Number 0 is none; 1 is a texture, which the switch must not touch.)
        for (what, k) in [("none", 0), ("a texture", 1)] {
            let cp = scene.command(k);
            let time = |on: u64| {
                assert!(tune::set("picked_null", on));
                (0..50).for_each(|_| drop(std::hint::black_box(shaders::prepare_compute(&cp, false))));
                let t = std::time::Instant::now();
                (0..N).for_each(|_| drop(std::hint::black_box(shaders::prepare_compute(&cp, false))));
                t.elapsed().as_nanos() as f64 / N as f64
            };
            let mut pairs: Vec<[f64; 2]> = Vec::new();
            for k in 0..24 {
                let mut p = [0.0; 2];
                for on in if k % 2 == 0 { [0, 1] } else { [1, 0] } {
                    p[on] = time(on as u64);
                }
                pairs.push(p);
            }
            let mid = |k: usize| {
                let mut v: Vec<f64> = pairs.iter().map(|p| p[k]).collect();
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            println!("PICKED RACE, {what}: off {:.0} ns, on {:.0} ns, on faster in {} of 24", mid(0), mid(1), pairs.iter().filter(|p| p[1] < p[0]).count());
        }
        assert!(tune::set("picked_null", 1));
    }
}
