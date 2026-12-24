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

/// Pointer chain nodes a compiled plan holds at most (plans with more take the full path; 64:
/// the bits of `Vals::have`; 48 until 2026-12-24).
const MAX_NODES: usize = 64;

/// Where a pointer or word comes from: a user-data pair, a chain node's value, a
/// program-relative address, or two user-data words with bits cleared (`Ptr::Pair`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Root {
    User(u16),
    Node(u16),
    Pc(u64),
    Pair(u16, u16, u32),
}

/// A pointer read at `off` from `from` (one structurally distinct `Ptr::Mem` of the plan).
#[derive(Clone, Copy, Debug)]
struct Node {
    from: Root,
    off: u32,
    /// The pointer's bits kept (48 of a V#'s address, `Ptr::Base`).
    mask: u64,
    /// An address the program computes from words known at the draw (`Ptr::Words`,
    /// `DS_LEAN_WORDS=1`): not a read at `off` from `from`, but the full path's own evaluation of
    /// the node's pointer (`Reader::ptr`).
    words: bool,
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
    nodes: RefCell<Vec<(Ptr, Node)>>,
    res: Vec<Res>,
    fmt_mask: u64,
    dim3: u64,
    dim2: (u64, u64),
    cmp: u64,
    /// The plan supports the lean path (no image tables, no errors).
    ok: bool,
    /// Why not (`WHY_NAMES`), the first reason found.
    why: u8,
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
    /// Some node is a computed address (`Node::words`): every node's value is then kept in the
    /// reader's pointer list too, as the full path keeps it, so that a pointer read by a node and
    /// again inside a computed address is read once, the full path's reads exactly. (Set again
    /// when a translation's scalar loads add nodes, `learn`: a computed address first met there
    /// made 2fd49eb25's four differing pixel programs in NBA 2K27.)
    has_words: Cell<bool>,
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

/// `DS_LEAN_WORDS=1` (off by default): pointers whose two words the program computes from words
/// known at the draw (`Ptr::Words`: a material's address picked by a number in the draw's data,
/// NBA 2K27) are nodes of the lean path's chains, evaluated by the full path's rules; off: their
/// plans take the full path ("pointer chain"). NBA 2K27: 1.5M of 1.7M preparations left to the
/// full path a minute, ~130 us each against ~1.4 us here (rig run 2026-12-24 04:57Z).
fn lean_words() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEAN_WORDS").ok().as_deref() == Some("1"))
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
/// resource, open resource, pointer chain (a computed address without `DS_LEAN_WORDS=1`), scalar
/// loads not compiled, buffer picked from records, pointer chain of more than `MAX_NODES` nodes].
static WHY: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const WHY_NAMES: [&str; 9] = ["-", "plan errors", "image table", "runtime resource", "open resource", "pointer chain", "scalar loads", "picked buffer", "chain over 64 nodes"];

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
    *ON.get_or_init(|| std::env::var("DS_LEAN_CHECK").ok().as_deref() == Some("1"))
}

/// The root a pointer comes from, adding its chain's nodes (inner first).
fn root_of(p: &Ptr, nodes: &mut Vec<(Ptr, Node)>) -> Option<Root> {
    match p {
        Ptr::User(k) => Some(Root::User(*k)),
        Ptr::Pc(o) => Some(Root::Pc(*o)),
        // (`DS_LEAN_PAIR=1`: the low and high halves from two user-data words, as `Reader::ptr`.)
        Ptr::Pair(lo, hi, clear) if lean_pair() => Some(Root::Pair(*lo, *hi, *clear)),
        Ptr::Words(_) if lean_words() => {
            if let Some(i) = nodes.iter().position(|(q, _)| q == p) {
                return Some(Root::Node(i as u16));
            }
            if nodes.len() >= MAX_NODES {
                return None;
            }
            nodes.push((p.clone(), Node { from: Root::Pc(0), off: 0, mask: u64::MAX, words: true }));
            Some(Root::Node((nodes.len() - 1) as u16))
        }
        Ptr::Pair(..) | Ptr::Words(_) => None,
        Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
            if let Some(i) = nodes.iter().position(|(q, _)| q == p) {
                return Some(Root::Node(i as u16));
            }
            let from = root_of(inner, nodes)?;
            if nodes.len() >= MAX_NODES {
                return None;
            }
            nodes.push((p.clone(), Node { from, off: *off, mask: if matches!(p, Ptr::Base(..)) { 0xFFFF_FFFF_FFFF } else { u64::MAX }, words: false }));
            Some(Root::Node((nodes.len() - 1) as u16))
        }
    }
}

fn word_of(p: &Prov, nodes: &mut Vec<(Ptr, Node)>) -> Word {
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

fn compile_loads(plan: &Plan, nodes: &mut Vec<(Ptr, Node)>) -> Option<Vec<Load>> {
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
    let hit = PLANS.with(|t| t.borrow().get(s).and_then(|e| e.as_ref().filter(|p| p.key == key).cloned()));
    if hit.is_some() {
        return hit;
    }
    let plan: Arc<Plan> = super::LOCAL_PLANS.with(|c| c.borrow().get(&key).map(|p| (**p).clone()))?;
    let mut nodes: Vec<(Ptr, Node)> = Vec::new();
    let mut res = Vec::with_capacity(plan.resources.len());
    let mut ok = plan.errors.is_empty();
    let mut why: u8 = if ok { 0 } else { 1 };
    for (i, r) in plan.resources.iter().enumerate() {
        // (`DS_LEAN_RUNTIME=1`: read-only runtime buffers take the lean path.
        // Wolverine: 90% of the preparations left to the full path, 2.3 us there vs 0.9 here.)
        let runtime_ok = r.runtime && r.kind == ResKind::Buffer && !r.written && lean_runtime();
        if r.kind == ResKind::ImageTable || (r.runtime && !runtime_ok) || r.open || r.picked {
            if ok {
                why = if r.kind == ResKind::ImageTable { 2 } else if r.picked { 7 } else if r.runtime { 3 } else { 4 };
            }
            ok = false;
        }
        let first = match r.dwords.first() {
            Some(Prov::Mem(p, off)) => match root_of(p, &mut nodes) {
                Some(rt) => Some((rt, *off)),
                None => {
                    if ok {
                        why = if nodes.len() >= MAX_NODES { 8 } else { 5 };
                    }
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
        res.push(Res { kind: r.kind, first, block: plan.blocks.get(i).copied().unwrap_or(false), n: r.dwords.len().min(8) as u8, words, written: r.written, extent: r.extent.map(|e| e as u64), runtime: r.runtime.then_some(r.formatted), delegate, whole: delegate && super::picked_whole(&r.dwords) });
    }
    if compile_loads(&plan, &mut nodes).is_none() {
        if ok {
            why = 6;
        }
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
    let has_words = nodes.iter().any(|(_, nd)| nd.words);
    let lp = Rc::new(LeanPlan {
        key,
        nodes: RefCell::new(nodes),
        res,
        fmt_mask,
        dim3,
        dim2,
        cmp,
        ok,
        why,
        hints: Cell::new(super::READ_HINTS.with(|h| h.borrow().get(&key).copied().unwrap_or([0; 3]))),
        trs: RefCell::new(Vec::new()),
        next: Cell::new(0),
        last: RefCell::new((Vec::new(), Vec::new(), 0)),
        single: RefCell::new(vec![None; n]),
        plan,
        has_words: Cell::new(has_words),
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
/// The values of a preparation's nodes and which of them are evaluated (bit i: node i).
struct Vals {
    v: [std::mem::MaybeUninit<u64>; MAX_NODES],
    have: u64,
}

fn node_val<'a>(i: usize, lp: &LeanPlan, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    if vals.have & (1 << i) != 0 {
        // SAFETY: bit i of `have` is set only once entry i was written.
        return Some(unsafe { vals.v[i].assume_init() });
    }
    let (p, n) = (&nodes[i].0, nodes[i].1);
    let v = if n.words {
        // (A computed address: the full path's evaluation, its reads and its pointer list.)
        rd.ptr(p, user)?
    } else if lp.has_words.get() {
        // (Kept in the pointer list as the full path keeps it: a computed address that reads
        // this pointer again finds it there, and this node finds one it read.)
        let h = super::ptr_hash(p);
        match rd.ptrs.iter().find(|e| e.1 == h && e.0 == p).map(|e| e.2) {
            Some(v) => v,
            None => {
                let v = read_node(n, lp, nodes, vals, rd, user, code_base)?;
                rd.ptrs.push((p, h, v));
                v
            }
        }
    } else {
        read_node(n, lp, nodes, vals, rd, user, code_base)?
    };
    vals.v[i].write(v);
    vals.have |= 1 << i;
    Some(v)
}

/// A node's pointer read from memory: its two words at `off` from its root.
fn read_node<'a>(n: Node, lp: &LeanPlan, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    let base = root_val(n.from, lp, nodes, vals, rd, user, code_base)? + n.off as u64;
    // (The pointer's two words in one read: the full path's two reads of consecutive words make
    // the same range and words.)
    let mut w = [0u32; 2];
    if base % 4 != 0 || !rd.read_into(base, &mut w) {
        return None;
    }
    Some((w[0] as u64 | (w[1] as u64) << 32) & n.mask)
}

fn root_val<'a>(r: Root, lp: &LeanPlan, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u64> {
    match r {
        Root::User(k) => Some((*user.get(k as usize)? as u64) | ((*user.get(k as usize + 1)? as u64) << 32)),
        Root::Pc(o) => Some(code_base + o),
        Root::Pair(lo, hi, clear) => Some((*user.get(lo as usize)? & !clear) as u64 | (*user.get(hi as usize)? as u64 & 0xFFFF) << 32),
        Root::Node(i) => node_val(i as usize, lp, nodes, vals, rd, user, code_base),
    }
}

fn eval_word<'a>(w: Word, lp: &LeanPlan, nodes: &'a [(Ptr, Node)], vals: &mut Vals, rd: &mut Reader<'a>, user: &[u32], code_base: u64) -> Option<u32> {
    match w {
        Word::User(k) => user.get(k as usize).copied(),
        Word::Const(c) => Some(c),
        Word::Mem(r, off) => {
            let b = root_val(r, lp, nodes, vals, rd, user, code_base)?;
            rd.u32(b + off as u64)
        }
        Word::PtrLo(r, b) => Some((root_val(r, lp, nodes, vals, rd, user, code_base)? + b as u64) as u32),
        Word::PtrHi(r, b) => Some(((root_val(r, lp, nodes, vals, rd, user, code_base)? + b as u64) >> 32) as u32),
        Word::Bad => None,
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
    let t0 = crate::hostarch::cycles();
    let r = RES_SPECS.with(|r| {
        let mut specs = r.borrow_mut();
        prepare_with(addr, insts, code_hash, user, stage, user_sgprs, user_base, tkey, &mut specs)
    });
    if r.is_some() {
        time(0, crate::hostarch::cycles().wrapping_sub(t0));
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
        WHY[(lp.why as usize).min(8)].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let map_gen = crate::mem::MAP_GEN.load(Ordering::Acquire);
    let images_gen = super::super::images::GPU_IMAGES_GEN.load(Ordering::Acquire);
    let nodes_ref = lp.nodes.borrow();
    let nodes: &[(Ptr, Node)] = &nodes_ref;
    let mut rd = Reader::lean(addr, lp.hints.get());
    rd.load_spans();
    // (Not zeroed: `have` says which entries hold values.)
    let mut vals = Vals { v: [std::mem::MaybeUninit::uninit(); MAX_NODES], have: 0 };
    let code_base = addr;
    let nres = lp.res.len();
    let mut resources = pool::resolved(nres);
    let mut res_addrs = pool::addrs(nres);
    specs.clear();
    let compute = stage == Stage::Compute;
    let mut specialized = 0u64;
    mark(0);
    let fail = |resources: Vec<Resolved>, res_addrs: Vec<Option<u64>>| {
        pool::put_resolved(resources);
        pool::put_addrs(res_addrs);
        STATS[3].fetch_add(1, Ordering::Relaxed);
    };
    for (i, r) in lp.res.iter().enumerate() {
        let mut w = [0u32; 8];
        let src = match r.first {
            Some((root, off)) => match root_val(root, &lp, nodes, &mut vals, &mut rd, user, code_base) {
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
            if super::resource_words(&mut rd, &lp.plan, i, Some(r.whole), user, &mut w).is_err() {
                FAIL_AT[1].fetch_add(1, Ordering::Relaxed);
                fail(resources, res_addrs);
                return None;
            }
        } else if !block {
            for k in 0..n {
                match eval_word(r.words[k], &lp, nodes, &mut vals, &mut rd, user, code_base) {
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
    // The translation by template and resource specializations.
    let found_tr = {
        let trs = lp.trs.borrow();
        trs.iter().position(|e| e.tkey == tkey && e.resources == *specs)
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
    let tr = te.tr.clone();
    // Scalar-load data.
    let mut sgpr_data = pool::words(te.sgpr_dwords.max(translate::SGPR_DATA_USER as usize));
    sgpr_data.extend_from_slice(user);
    sgpr_data.resize(translate::SGPR_DATA_USER as usize, 0);
    let mut data_loads = pool::loads(te.loads.iter().filter(|l| l.data).count());
    for l in &te.loads {
        let start = sgpr_data.len();
        sgpr_data.resize(start + l.dwords as usize, 0);
        let Some(b) = root_val(l.from, &lp, nodes, &mut vals, &mut rd, user, code_base) else {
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
    for (k, r) in resources.iter().enumerate() {
        if let Resolved::Image(t) = r {
            sgpr_data[te.res_info + translate::RES_INFO_DWORDS as usize * k] = super::super::lodstats::info(t);
            super::super::lodstats::note(&t.raw);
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
    if n.words {
        return None;
    }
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
        Word::Bad => None,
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
    // (Computed addresses: not compared node by node here; the full preparation.)
    if !lp.ok || lp.has_words.get() {
        return None;
    }
    let trs = lp.trs.borrow();
    let te = trs.iter().find(|e| Arc::ptr_eq(&e.tr, &first.tr))?;
    let nodes_ref = lp.nodes.borrow();
    let nodes: &[(Ptr, Node)] = &nodes_ref;
    if te.sgpr_dwords != block.len() || nodes.len() > MAX_NODES || lp.res.len() != first.resources.len() {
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
        let mut v = Vals { v: [std::mem::MaybeUninit::uninit(); MAX_NODES], have: 0 };
        let mut rd0 = Reader::lean(addr, [0; 3]);
        rd0.load_spans();
        for i in 0..nodes.len() {
            if let Some(x) = node_val(i, &lp, nodes, &mut v, &mut rd0, &jf.user, addr) {
                jf.vals[i] = x;
            }
        }
        jf.have = v.have;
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
                Word::Bad => return None,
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
    if tkey == 0 || p.tr.spec.resources != spec.resources {
        return;
    }
    let plan_key = p.code_hash ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(p.code_hash);
    let s = slot(plan_key);
    let Some(lp) = PLANS.with(|t| t.borrow().get(s).and_then(|e| e.as_ref().filter(|q| q.key == plan_key).cloned())) else { return };
    if !lp.ok {
        return;
    }
    let mut trs = lp.trs.borrow_mut();
    if trs.iter().any(|e| e.tkey == tkey && e.resources == spec.resources) {
        return;
    }
    let loads = {
        let mut nodes = lp.nodes.borrow_mut();
        let l = match compile_loads(&p.tr.plan, &mut nodes) {
            Some(l) => l,
            None => return,
        };
        if nodes.iter().any(|(_, nd)| nd.words) {
            lp.has_words.set(true);
        }
        l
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
        if second && FIRST_DIFFS.fetch_add(1, Ordering::Relaxed) < 10 {
            crate::info!("lean check: {:?} {:#x}: {}", a.stage, a.addr, first_difference(a, b));
        }
    }
    false
}

/// First-difference lines logged (`first_difference`, at most 10).
static FIRST_DIFFS: AtomicU64 = AtomicU64::new(0);

/// Where lean preparation `a` first leaves full preparation `b`'s reads and words: the index,
/// both sides' ranges (address and bytes: 8 a pointer, 4 a word, more a descriptor or a scalar
/// load) around it, and the counts; with the data loads' places. For a rule that differs every
/// time (`DS_LEAN_CHECK=1`).
fn first_difference(a: &Prepared, b: &Prepared) -> String {
    let fmt = |v: &[(u64, u64)], i: usize| -> String {
        v[i.saturating_sub(2)..(i + 3).min(v.len())].iter().map(|&(at, n)| format!("{at:#x}+{n}")).collect::<Vec<_>>().join(" ")
    };
    let mut out = Vec::new();
    match a.reads.iter().zip(&b.reads).position(|(x, y)| x != y).or((a.reads.len() != b.reads.len()).then(|| a.reads.len().min(b.reads.len()))) {
        Some(i) => out.push(format!("reads first differ at {i} of lean {} / full {}: lean [{}] full [{}]", a.reads.len(), b.reads.len(), fmt(&a.reads, i), fmt(&b.reads, i))),
        None => out.push(format!("reads the same ({})", a.reads.len())),
    }
    match a.words.iter().zip(&b.words).position(|(x, y)| x != y).or((a.words.len() != b.words.len()).then(|| a.words.len().min(b.words.len()))) {
        Some(i) => out.push(format!("words first differ at {i} of lean {} / full {}: lean {:x?} full {:x?}", a.words.len(), b.words.len(), &a.words[i.min(a.words.len())..(i + 4).min(a.words.len())], &b.words[i.min(b.words.len())..(i + 4).min(b.words.len())])),
        None => out.push(format!("words the same ({})", a.words.len())),
    }
    let dl = |v: &[DataLoad]| v.iter().take(6).map(|d| format!("{:#x}+{}@{}", d.addr, d.dwords * 4, d.word)).collect::<Vec<_>>().join(" ");
    out.push(format!("data loads lean [{}] full [{}]", dl(&a.data_loads), dl(&b.data_loads)));
    out.join("; ")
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
    format!("lean check: {made} preparations made both ways, {first} differing, {second} still at a second lean read; made again: {gone} the same (the title was writing), {every} differing every time")
}

/// Whether the two preparations are the same.
pub(super) fn same(a: &Prepared, b: &Prepared) -> bool {
    differences(a, b).is_empty()
}

fn differences(a: &Prepared, b: &Prepared) -> Vec<&'static str> {
    let same_tr = Arc::ptr_eq(&a.found.tr.0, &b.found.tr.0) || a.tr.spec == b.tr.spec;
    [
        (!same_tr, "translation"),
        (a.resources != b.resources, "resources"),
        (a.res_addrs != b.res_addrs, "resource addresses"),
        (a.reads != b.reads, "reads"),
        (a.words != b.words, "words"),
        (a.unread != b.unread, "unread"),
        (a.data_loads != b.data_loads, "data loads"),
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
    let timing = phase_line + &format!("    stage preparation cycles (since the last profile reset): lean {}, full path with the lane off {}, full path for what the lane left {}, lean again on warm caches {}
", per(0), per(1), per(2), per(3));
    if s.iter().all(|&x| x == 0) {
        return timing;
    }
    let why: Vec<String> = (1..9).map(|k| format!("{} {}", WHY_NAMES[k], WHY[k].load(Ordering::Relaxed))).collect();
    format!(
        "    lean stage preparations (`tune lean`; unsupported by reason: {}): {} made here, left to the full path: {} unsupported plans, {} translations not in the table, {} unreadable or unevaluable ({}), {} diagnoses; checked {}, differing {} (equal at a second lean read {}, still differing {})\n",
        why.join(", "),
        s[0], s[1], s[2], s[3],
        FAIL_NAMES.iter().zip(&FAIL_AT).map(|(n, c)| format!("{n} {}", c.load(Ordering::Relaxed))).collect::<Vec<_>>().join(", "),
        s[4], s[5], s[6], s[7], s[8]
    ) + &timing
}
