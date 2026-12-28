//! `treecheck <hex cs>:<sgpr>:<hex offset>` (control, diagnosis): at the program's next dispatch,
//! walks the ray tracing trees it traces and logs every link that leads nowhere. The top tree's
//! address is the pointer at `offset` of the memory its user SGPR pair `sgpr` points to.
//!
//! As the PS5 library lays them out (read from GTA VI's walks): a node pointer is its place in
//! 8-byte units with its kind in the low three bits (0-3 a leaf, 4 a box node of 64 bytes, 5 one of
//! 128); the root is 37. A top tree's leaf is the number of an instance: 128 bytes at the offset the
//! header has at 0x30 (their count at 0x70), the object's tree at 48 (in 8-byte units, 54 bits) and
//! its root at 56. An object's leaf is a list of (node pointer, word) pairs, the last one's word
//! from 2^31. No child is -1 or 30. Guest memory as it stands when the dispatch is recorded.

use super::cp::{guest_readable, Cp, Space};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

/// The asked check: program, and SGPR << 32 | offset.
static ASKED: AtomicU64 = AtomicU64::new(0);
static WHERE: AtomicU64 = AtomicU64::new(0);

const ROOT: u32 = 37;
const NONE: [u32; 2] = [u32::MAX, 30];
/// Entries a leaf's list may have before it counts as one without an end.
const LIST: u32 = 256;

pub fn ask(text: &str) -> Result<(), String> {
    let usage = || "usage: treecheck <hex cs>:<sgpr>:<hex offset>".to_string();
    let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
    let mut parts = text.trim().split(':');
    let (cs, sgpr, offset) = (parts.next().and_then(hex), parts.next().and_then(|s| s.parse::<u32>().ok()), parts.next().and_then(hex));
    let (Some(cs), Some(sgpr), Some(offset)) = (cs, sgpr, offset) else { return Err(usage()) };
    if sgpr > 14 || offset > u32::MAX as u64 {
        return Err(usage());
    }
    WHERE.store((sgpr as u64) << 32 | offset, Ordering::Relaxed);
    ASKED.store(cs, Ordering::Release);
    Ok(())
}

/// At each compute dispatch of `cp`, whose program is at `cs`.
#[inline]
pub(super) fn at_dispatch(cp: &Cp, cs: u64) {
    if ASKED.load(Ordering::Relaxed) != cs || cs == 0 || ASKED.compare_exchange(cs, 0, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return;
    }
    let w = WHERE.load(Ordering::Relaxed);
    let (sgpr, offset) = ((w >> 32) as u32, w & 0xFFFF_FFFF);
    let at = cp.reg(Space::Sh, 0x240 + sgpr) as u64 | (cp.reg(Space::Sh, 0x241 + sgpr) as u64 & 0xFFFF) << 32;
    let mut m = Guest::default();
    match m.u64(at + offset) {
        Some(top) => report(&mut m, top),
        None => crate::warn!("treecheck: {cs:#x} has no pointer at {at:#x}+{offset:#x}"),
    }
}

/// Opt-in, bounded guest-header census; no GPU wait, readback or full tree walk.
/// Entries are `cs:sgpr:offset`, separated by commas. Addresses/offsets are hex.
pub(super) fn census(cp: &Cp, cs: u64) {
    use std::sync::OnceLock;
    static CFG: OnceLock<Vec<(u64, u32, u64)>> = OnceLock::new();
    let cfg = CFG.get_or_init(|| std::env::var("DS_TREE_CENSUS").unwrap_or_default().split(',').filter_map(|entry| {
        let mut p = entry.split(':');
        let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
        let cs = hex(p.next()?)?;
        let sgpr = p.next()?.parse::<u32>().ok()?;
        let offset = hex(p.next()?)?;
        (sgpr <= 14 && offset <= u32::MAX as u64 && p.next().is_none()).then_some((cs, sgpr, offset))
    }).collect());
    if !cfg.iter().any(|e| e.0 == cs) { return; }
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1;
    static LAST: parking_lot::Mutex<BTreeMap<(String, u64, u32, u64), u64>> = parking_lot::Mutex::new(BTreeMap::new());
    for &(_, sgpr, offset) in cfg.iter().filter(|e| e.0 == cs) {
        if LAST.lock().insert((cp.name.clone(), cs, sgpr, offset), flip) == Some(flip) { continue; }
        let started = std::time::Instant::now();
        let mut m = Guest::default();
        let table = cp.reg(Space::Sh, 0x240 + sgpr) as u64 | (cp.reg(Space::Sh, 0x241 + sgpr) as u64 & 0xffff) << 32;
        let top = m.u64(table + offset).unwrap_or(0);
        let summary = header_census(&mut m, top);
        let done = super::exec::completed_seq();
        let submitted = super::exec::submitted_prefix();
        let writer = if top != 0 { super::exec::pending_writes(top, 128) } else { None };
        let builds = batch_counts(submitted, done);
        crate::info!("tree census: flip {flip} queue {} cs {cs:#x} user {sgpr}+{offset:#x} top {top:#x} guest-only {summary:?}; top_header_pending_writer {writer:?}; submitted_prefix {submitted} completed_prefix {done}; builder_guest_commands queued/submitted/completed {builds:?}; {} us", cp.name, started.elapsed().as_micros());
    }
}

#[derive(Default, Debug, PartialEq)]
struct HeaderCensus {
    count: Option<u32>,
    inspected: u32,
    unread_instances: u32,
    null_bottom: u32,
    unique_bottom: u32,
    unread_roots: u32,
    zero_roots: u32,
    empty_box_roots: u32,
    invalid_root_kind: u32,
    /// Hash of instance-index, bottom pointer and root; not a geometry identity.
    links_hash: u64,
    truncated: bool,
}

fn header_census(m: &mut dyn Memory, top: u64) -> HeaderCensus {
    let mut s = HeaderCensus::default();
    if top == 0 || top >= (1u64 << 48) - 128 { return s; }
    s.count = m.u32(top + 0x70);
    let (Some(count), Some(offset)) = (s.count, m.u64(top + 0x30)) else { return s; };
    const LIMIT: u32 = 8192;
    s.truncated = count > LIMIT;
    let mut roots = HashSet::new();
    s.links_hash = 0xcbf29ce484222325;
    for k in 0..count.min(LIMIT) {
        let Some(at) = top.checked_add(offset).and_then(|a| a.checked_add(128 * k as u64)) else { s.unread_instances += 1; continue; };
        if at >= (1u64 << 48) - 128 { s.unread_instances += 1; continue; }
        let (Some(p), Some(root)) = (m.u64(at + 48), m.u32(at + 56)) else { s.unread_instances += 1; continue; };
        s.inspected += 1;
        let base = (p & ((1 << 54) - 1)) << 3;
        for w in [k as u64, base, root as u64] { s.links_hash = (s.links_hash ^ w).wrapping_mul(0x100000001b3); }
        if base == 0 { s.null_bottom += 1; continue; }
        if !roots.insert((base, root)) { continue; }
        if root & 7 > 5 { s.invalid_root_kind += 1; continue; }
        let at = base + (root & !7) as u64 * 8;
        let words: Option<Vec<u32>> = (0..4).map(|k| m.u32(at + 4 * k)).collect();
        match words {
            None => s.unread_roots += 1,
            Some(w) if w.iter().all(|&w| w == 0) => s.zero_roots += 1,
            Some(w) if root & 7 >= 4 && w.iter().all(|w| NONE.contains(w)) => s.empty_box_roots += 1,
            _ => (),
        }
    }
    s.unique_bottom = roots.len() as u32;
    s
}

// Guest commands can join one physical dispatch. Completion is the conservative global
// batch prefix, including CP effects; these are NOT engine worklist-job or dispatch counts.
struct BuildCounts {
    completed: u64,
    pending: std::collections::VecDeque<(u64, u64)>,
}
impl BuildCounts {
    fn counts(&mut self, submitted: u64, done: u64) -> [u64; 3] {
        while self.pending.front().is_some_and(|e| e.0 <= done) {
            self.completed += self.pending.pop_front().unwrap().1;
        }
        let mut n = [self.completed; 3];
        for &(seq, count) in &self.pending {
            n[0] += count;
            if seq <= submitted { n[1] += count; }
        }
        n
    }
}
static BUILD_BATCHES: parking_lot::Mutex<BuildCounts> = parking_lot::Mutex::new(BuildCounts { completed: 0, pending: std::collections::VecDeque::new() });
pub(super) fn note_batch(seq: u64, queue: &str, shaders: &[u64]) {
    static ADDRS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let addrs = ADDRS.get_or_init(|| std::env::var("DS_BUILD_CENSUS").unwrap_or_default().split(',').filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).collect());
    if addrs.is_empty() { return; }
    let n = shaders.iter().filter(|s| addrs.contains(s)).count() as u64;
    if n == 0 { return; }
    let mut b = BUILD_BATCHES.lock();
    b.counts(0, super::exec::completed_seq());
    if b.pending.len() >= 65536 { crate::warn!("build census: pending batch limit reached, counts incomplete"); return; }
    b.pending.push_back((seq, n));
    crate::info!("build census: flip {} queue {queue} batch {seq} selected_guest_commands {n}", crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1);
}

fn batch_counts(submitted: u64, done: u64) -> [u64; 3] {
    BUILD_BATCHES.lock().counts(submitted, done)
}

/// Memory read by address, None where there is none.
trait Memory {
    fn u32(&mut self, a: u64) -> Option<u32>;
    fn u64(&mut self, a: u64) -> Option<u64> {
        Some(self.u32(a)? as u64 | (self.u32(a + 4)? as u64) << 32)
    }
}

#[derive(Default)]
struct Guest {
    /// Pages looked at, and whether they can be read.
    pages: std::collections::HashMap<u64, bool>,
}

impl Memory for Guest {
    fn u32(&mut self, a: u64) -> Option<u32> {
        if a % 4 != 0 || a >> 48 != 0 {
            return None;
        }
        let there = *self.pages.entry(a >> 14).or_insert_with(|| guest_readable(a >> 14 << 14, 1 << 14));
        there.then(|| unsafe { (::platform::guestspace::host(a) as *const u32).read_volatile() })
    }
}

/// What a walk of one tree found.
#[derive(Default, Debug)]
struct Found {
    boxes: u32,
    leaves: Vec<u32>,
    entries: u32,
    /// What is wrong, by kind and place (a child's slot), how often, with the first node it is at.
    wrong: BTreeMap<String, (u32, u64)>,
}

impl Found {
    fn bad(&mut self, what: String, at: u64) {
        self.wrong.entry(what).or_insert((0, at)).0 += 1;
    }
}

/// Every node of the tree at `base` from `root`; `lists`: its leaves are lists of nodes (an
/// object's tree).
fn walk(m: &mut dyn Memory, base: u64, root: u32, lists: bool) -> Found {
    let mut f = Found::default();
    let mut seen = HashSet::new();
    let mut todo = vec![(root, 9usize, base)];
    while let Some((node, slot, from)) = todo.pop() {
        let at = base + (node & !7) as u64 * 8;
        if node & 7 < 4 {
            f.leaves.push(node);
            if lists {
                list(m, &mut f, base, node, slot, from);
            }
            continue;
        }
        if node & 7 > 5 {
            f.bad(format!("child {slot} of kind {}", node & 7), from);
            continue;
        }
        if !seen.insert(node) {
            f.bad(format!("child {slot} leads to a node met before"), from);
            continue;
        }
        let children: Option<Vec<u32>> = (0..4).map(|k| m.u32(at + 4 * k)).collect();
        let Some(children) = children else {
            f.bad(format!("child {slot} in no memory"), from);
            continue;
        };
        f.boxes += 1;
        if children.iter().all(|&c| c == 0) {
            f.bad(format!("child {slot} is a node of zeros"), from);
            continue;
        }
        todo.extend(children.into_iter().enumerate().filter(|c| !NONE.contains(&c.1)).map(|(k, c)| (c, k, at)));
    }
    f
}

fn list(m: &mut dyn Memory, f: &mut Found, base: u64, node: u32, slot: usize, from: u64) {
    let at = base + (node & !7) as u64;
    for k in 0..LIST {
        let entry = at + 8 * k as u64;
        let (Some(n), Some(word)) = (m.u32(entry), m.u32(entry + 4)) else {
            return f.bad(format!("list of child {slot} runs into no memory"), from);
        };
        f.entries += 1;
        if n == 0 && word == 0 {
            return f.bad(format!("list of child {slot} has an entry of zeros"), from);
        }
        if m.u32(base + (n & !7) as u64 * 8).is_none() {
            return f.bad(format!("list of child {slot} names a node in no memory"), from);
        }
        if word >= 1 << 31 {
            return;
        }
    }
    f.bad(format!("list of child {slot} has no end"), from)
}

fn words(m: &mut dyn Memory, a: u64, n: u64) -> String {
    (0..n).map(|k| m.u32(a + 4 * k).map_or("-".into(), |w| format!("{w:x}"))).collect::<Vec<_>>().join(" ")
}

fn report(m: &mut dyn Memory, top: u64) {
    let started = std::time::Instant::now();
    let f = walk(m, top, ROOT, false);
    let (offset, count) = (m.u64(top + 0x30).unwrap_or(0), m.u32(top + 0x70).unwrap_or(0));
    crate::info!("treecheck: top tree {top:#x}: {} box nodes, {} leaves, {count} instances at +{offset:#x}; wrong {:x?}; header {}", f.boxes, f.leaves.len(), f.wrong, words(m, top, 32));
    // Object trees by address and root, with the instances of each.
    let mut objects: BTreeMap<(u64, u32), (u32, u32)> = BTreeMap::new();
    let (mut past, mut unread) = (0, 0);
    for leaf in &f.leaves {
        let k = leaf >> 3;
        if k >= count {
            past += 1;
            continue;
        }
        let at = top.wrapping_add(offset) + 128 * k as u64;
        let (Some(p), Some(root)) = (m.u64(at + 48), m.u32(at + 56)) else {
            unread += 1;
            continue;
        };
        objects.entry(((p & ((1 << 54) - 1)) << 3, root)).or_insert((0, k)).0 += 1;
    }
    let (mut good, mut bad, mut boxes, mut entries) = (0u32, 0u32, 0u64, 0u64);
    let mut kinds: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for (&(base, root), &(n, first)) in &objects {
        let f = walk(m, base, root, true);
        boxes += f.boxes as u64;
        entries += f.entries as u64;
        if f.wrong.is_empty() {
            good += 1;
            if good <= 2 {
                crate::info!("treecheck: good tree {base:#x} root {root:#x}: {} box nodes, {} leaves, {} entries; header {}", f.boxes, f.leaves.len(), f.entries, words(m, base, 32));
            }
            continue;
        }
        bad += 1;
        for (what, &(times, _)) in &f.wrong {
            let k = kinds.entry(what.clone()).or_default();
            *k = (k.0 + 1, k.1 + times);
        }
        if bad <= 12 {
            let at = f.wrong.values().next().map_or(0, |w| w.1);
            crate::info!(
                "treecheck: BAD tree {base:#x} root {root:#x} (instance {first}, {n} of them): {} box nodes, {} leaves, {} entries; wrong {:x?}; first bad node {at:#x}: {}; header {}",
                f.boxes, f.leaves.len(), f.entries, f.wrong, words(m, at, 32), words(m, base, 32)
            );
        }
    }
    crate::info!(
        "treecheck: {} object trees: {good} good, {bad} bad; {boxes} box nodes, {entries} list entries; leaves past the instances {past}, instances in no memory {unread}; by kind (trees, times) {kinds:?}; {} ms",
        objects.len(),
        started.elapsed().as_millis()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    const NIL: u32 = NONE[0];
    const LAST: u32 = 1 << 31 | 5;

    #[test]
    fn build_counts_separate_queued_submitted_and_completed_commands() {
        let mut b = BuildCounts { completed: 0, pending: [(2, 7), (4, 3), (6, 5)].into() };
        assert_eq!(b.counts(4, 1), [15, 10, 0]);
        assert_eq!(b.counts(6, 3), [15, 15, 7]);
        assert_eq!(b.pending.len(), 2);
        assert_eq!(b.counts(6, 6), [15, 15, 15]);
        assert!(b.pending.is_empty());
        b.pending.push_back((8, 2));
        assert_eq!(b.counts(6, 6), [17, 15, 15]);
        assert_eq!(b.counts(8, 8), [17, 17, 17]);
    }

    #[test]
    fn header_census_counts_actual_instances_and_bounds_missing_memory() {
        struct Sparse(BTreeMap<u64, u32>);
        impl Memory for Sparse {
            fn u32(&mut self, a: u64) -> Option<u32> { self.0.get(&a).copied() }
        }
        let mut m = Sparse(BTreeMap::from([
            (0x1030, 0x800), (0x1034, 0), (0x1070, 3),
            (0x1830, 0x800), (0x1834, 0), (0x1838, ROOT),
            (0x18b0, 0), (0x18b4, 0), (0x18b8, ROOT),
            (0x4100, 30), (0x4104, 30), (0x4108, 30), (0x410c, 30),
        ]));
        let s = header_census(&mut m, 0x1000);
        assert_eq!((s.count, s.inspected, s.unread_instances), (Some(3), 2, 1));
        assert_eq!((s.unique_bottom, s.null_bottom, s.empty_box_roots), (1, 1, 1));
        assert_eq!((s.zero_roots, s.unread_roots), (0, 0));
        assert!(!s.truncated);
        m.0.insert(0x1070, u32::MAX);
        let s = header_census(&mut m, 0x1000);
        assert!(s.truncated);
        assert_eq!(s.inspected + s.unread_instances, 8192);
        assert_eq!(header_census(&mut m, u64::MAX), HeaderCensus::default());
    }

    struct Words(BTreeMap<u64, u32>);
    impl Memory for Words {
        fn u32(&mut self, a: u64) -> Option<u32> {
            (0x1000..0x3000).contains(&a).then(|| self.0.get(&a).copied().unwrap_or(0))
        }
    }

    /// A root with two leaves' lists: whole; with the parent's link as its fourth child; with a list
    /// that runs on into zeros; with a child in no memory.
    #[test]
    fn a_tree_s_broken_links_are_found() {
        let node = |children: [u32; 4], list_end: u32| {
            let mut w = BTreeMap::new();
            (0..4).for_each(|k| _ = w.insert(0x1000 + 32 * 8 + 4 * k as u64, children[k]));
            // Lists at 0x400 and 0x410 of the tree: two entries, and one.
            for (a, n, x) in [(0x400, 0x200, 5), (0x408, 0x208, list_end), (0x410, 0x210, 1 << 31 | 7)] {
                w.insert(0x1000 + a, n);
                w.insert(0x1004 + a, x);
            }
            walk(&mut Words(w), 0x1000, ROOT, true)
        };
        let whole = node([0x400, 0x410, NIL, NONE[1]], LAST);
        assert_eq!((whole.boxes, whole.leaves.len(), whole.entries, whole.wrong.len()), (1, 2, 3, 0), "{whole:?}");
        let of = |f: Found| f.wrong.into_iter().map(|(k, v)| (k, v.0)).collect::<Vec<_>>();
        assert_eq!(of(node([0x400, 0x410, NIL, ROOT], LAST)), [("child 3 leads to a node met before".to_string(), 1)]);
        assert_eq!(of(node([0x400, NIL, NONE[1], 0x8005], LAST)), [("child 3 in no memory".to_string(), 1)]);
        assert_eq!(of(node([0x410, 0x418, NIL, NONE[1]], LAST)), [("list of child 1 has an entry of zeros".to_string(), 1)]);
    }
}
