//! `DS_REPLAY_HASH=1` (diagnosis, with a frame replay: `gpu::replay`): what each dispatch of
//! the replayed frame read and wrote, compared across iterations, to name the first program whose
//! inputs are equal and whose outputs are not.
//!
//! No processor reads of the title's memory: around each dispatch the queue's own command buffer
//! copies, on the card, every buffer binding the plan marks read (before the dispatch) and every
//! one it marks written (after it) from the very buffer the binding uses (front end 2's mirror, a
//! snapshot, a shadow or imported guest memory alike) into the executor's host-cached staging
//! buffer, between barriers (`Exec::replay_hash_copy`). The staging buffer is read at each
//! iteration's end (after the replay's quiesce). Each range gets two values: FNV-1a over its dwords in order, and
//! an order-free sum (the wrapping sum of a mixed hash of every dword with its value), so a list
//! the program appends in a different order (atomic counters) is told from different contents.
//!
//! Only the programs of a chosen set are copied (`DS_REPLAY_HASH_SET`, control line `hashset`),
//! each binding up to `RANGE_MAX`, into a staging buffer read once after the iteration: no waits
//! inside the frame.
//!
//! Commands are keyed by queue and their index among that queue's chosen dispatches in the
//! iteration.
//! The report (`report`) prints only commands where some value differs between iterations, and
//! per queue the first command whose reads are equal in all iterations and whose writes are not
//! (by the order-free sums). Not covered, listed once: memory a program reaches by an address
//! of its own (unbounded pointers), images (render targets, storage images), draws.
//! Needs one recorded dispatch per command: `tune par 0`, `join 0`, `batch_cs 0` (executors on
//! parallel workers, held or deferred are skipped and counted).

use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REPLAY_HASH").ok().as_deref() == Some("1"))
}

/// Whether iterations are being hashed now (between `begin_iteration` and `end_iteration`).
static ACTIVE: AtomicBool = AtomicBool::new(false);
static ITERATION: AtomicU32 = AtomicU32::new(0);
/// Dispatches skipped (parallel worker, held or deferred executor), bindings not copied
/// (staging too small for one), programs with unbounded pointers seen.
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static TOO_LARGE: AtomicU64 = AtomicU64::new(0);

/// The staging buffer of one executor and its pending copies: read once after each iteration
/// (no waits inside the frame); copies past its end are left out and counted.
pub const STAGING: u64 = 256 << 20;
/// A binding's bytes copied at most (its first 4 MiB: marked "cut" in the report).
pub const RANGE_MAX: u64 = 4 << 20;

/// The programs hashed, by code hash (`DS_REPLAY_HASH_SET`, hex, comma-separated; the control
/// line `hashset <hex,...>` changes it between replays). Empty: none (a set must be chosen:
/// every dispatch of a frame is far more than the staging buffer holds).
static SET: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static SET_READ: std::sync::Once = std::sync::Once::new();

fn parse_set(v: &str) -> Vec<u64> {
    v.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()
}

/// Sets the programs hashed (control line `hashset`).
pub fn set_programs(v: &str) -> usize {
    let s = parse_set(v);
    let n = s.len();
    SET_READ.call_once(|| {});
    *SET.lock() = s;
    n
}

/// Whether program `code` is in the chosen set.
pub fn chosen(code: u64) -> bool {
    SET_READ.call_once(|| {
        if let Ok(v) = std::env::var("DS_REPLAY_HASH_SET") {
            *SET.lock() = parse_set(&v);
        }
    });
    SET.lock().contains(&code)
}

/// One copied range waiting to be hashed: its place in the staging buffer and what it was.
#[derive(Clone)]
pub struct Pending {
    pub at: u64,
    pub len: u64,
    pub key: Key,
    pub what: Range,
}

/// A command: its queue (executor name) and index among the queue's dispatches.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Key {
    pub queue: String,
    pub index: u32,
}

/// A copied binding: resource index, guest base, bytes, read (before) or written (after),
/// where the binding placed it (`Placement` name), the program.
#[derive(Clone, Debug)]
pub struct Range {
    pub res: u32,
    pub base: u64,
    pub len: u64,
    pub after: bool,
    pub placement: String,
    pub cs: u64,
    pub code: u64,
}

/// One executor's staging buffer (host-cached, persistently mapped) and its fill.
pub struct Staging {
    pub buffer: super::hal::Buffer,
    pub ptr: *mut u8,
    pub used: u64,
    pub pending: Vec<Pending>,
}
// The pointer is only used by its executor and, after the queues are idle, the replay thread.
unsafe impl Send for Staging {}

/// Executors' staging buffers by name (made at first use, kept for good).
static STAGINGS: Mutex<BTreeMap<String, Staging>> = Mutex::new(BTreeMap::new());
/// Per command and iteration: the hashes of its ranges, (range, ordered hash, order-free sum).
type Hashes = Vec<(Range, u64, u64)>;
static RESULTS: Mutex<BTreeMap<Key, BTreeMap<u32, Hashes>>> = Mutex::new(BTreeMap::new());
/// Dispatch counters per executor in the current iteration.
static COUNTERS: Mutex<BTreeMap<String, u32>> = Mutex::new(BTreeMap::new());
/// Programs that reach memory by an address of their own (not covered), by (cs, code).
static BY_ADDRESS: Mutex<BTreeMap<(u64, u64), u64>> = Mutex::new(BTreeMap::new());

pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub fn begin_iteration(i: u32) {
    if !enabled() {
        return;
    }
    COUNTERS.lock().clear();
    ITERATION.store(i, Ordering::SeqCst);
    ACTIVE.store(true, Ordering::SeqCst);
}

/// After the replay's quiesce (every queue idle): hashes what is still pending.
pub fn end_iteration() {
    if !enabled() {
        return;
    }
    ACTIVE.store(false, Ordering::SeqCst);
    let names: Vec<String> = STAGINGS.lock().keys().cloned().collect();
    for n in names {
        drain(&n);
    }
}

/// The next dispatch index of executor `name` in this iteration.
pub fn next_index(name: &str) -> u32 {
    let mut g = COUNTERS.lock();
    let c = g.entry(name.to_string()).or_insert(0);
    let i = *c;
    *c += 1;
    i
}

/// A binding larger than `RANGE_MAX`: only its first part is hashed.
static CUT: AtomicU64 = AtomicU64::new(0);
pub fn cut() {
    CUT.fetch_add(1, Ordering::Relaxed);
}

pub fn skipped() {
    SKIPPED.fetch_add(1, Ordering::Relaxed);
}

pub fn by_address(cs: u64, code: u64) {
    *BY_ADDRESS.lock().entry((cs, code)).or_insert(0) += 1;
}

/// Room for `len` bytes in executor `name`'s staging buffer: (buffer, offset), or None when it
/// does not fit (counted).
pub fn reserve(name: &str, len: u64) -> Result<Option<(super::hal::Buffer, u64)>, String> {
    let mut g = STAGINGS.lock();
    if !g.contains_key(name) {
        let (buffer, _mem, ptr) = super::hal::host_buffer(STAGING, super::hal::BufUsage::TRANSFER_DST)?;
        g.insert(name.to_string(), Staging { buffer, ptr, used: 0, pending: Vec::new() });
    }
    let s = g.get_mut(name).unwrap();
    let at = s.used.next_multiple_of(256);
    if at + len > STAGING {
        TOO_LARGE.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    }
    s.used = at + len;
    Ok(Some((s.buffer, at)))
}

pub fn note(name: &str, p: Pending) {
    if let Some(s) = STAGINGS.lock().get_mut(name) {
        s.pending.push(p);
    }
}

/// FNV-1a over the dwords in order, and the order-free sum of a mixed hash of each dword.
pub fn hashes(b: &[u8]) -> (u64, u64) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut sum = 0u64;
    for c in b.chunks(4) {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        let v = u32::from_le_bytes(w) as u64;
        h = (h ^ v).wrapping_mul(0x100_0000_01b3);
        let mut m = v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        m = (m ^ (m >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        m = (m ^ (m >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        sum = sum.wrapping_add(m ^ (m >> 31));
    }
    (h, sum)
}

/// Hashes executor `name`'s pending ranges (its copies have completed: the caller waited for
/// its queue, or every queue is idle) and empties its staging buffer.
pub fn drain(name: &str) {
    let (ptr, pending) = {
        let mut g = STAGINGS.lock();
        let Some(s) = g.get_mut(name) else { return };
        s.used = 0;
        (s.ptr, std::mem::take(&mut s.pending))
    };
    let it = ITERATION.load(Ordering::SeqCst);
    let mut r = RESULTS.lock();
    for p in pending {
        let b = unsafe { std::slice::from_raw_parts(ptr.add(p.at as usize), p.len as usize) };
        let (h, s) = hashes(b);
        r.entry(p.key).or_default().entry(it).or_default().push((p.what, h, s));
    }
}

/// The report after the last iteration (`gpu::replay`).
pub fn report(iterations: u32) {
    if !enabled() {
        return;
    }
    let mut r = RESULTS.lock();
    let mut lines = Vec::new();
    let mut first: BTreeMap<String, String> = BTreeMap::new();
    let mut differing = 0usize;
    for (key, per_it) in r.iter() {
        let all: Vec<&Hashes> = per_it.values().collect();
        if all.len() < 2 {
            continue;
        }
        let side = |h: &Hashes, after: bool| -> Vec<(u32, u64, u64)> { h.iter().filter(|x| x.0.after == after).map(|x| (x.0.res, x.1, x.2)).collect() };
        let reads_same = all.windows(2).all(|w| side(w[0], false).iter().map(|x| (x.0, x.2)).eq(side(w[1], false).iter().map(|x| (x.0, x.2))));
        let writes_same = all.windows(2).all(|w| side(w[0], true).iter().map(|x| (x.0, x.2)).eq(side(w[1], true).iter().map(|x| (x.0, x.2))));
        let ordered_same = all.windows(2).all(|w| side(w[0], false) == side(w[1], false) && side(w[0], true) == side(w[1], true));
        if reads_same && writes_same && ordered_same {
            continue;
        }
        differing += 1;
        let h0 = all[0];
        let prog = h0.first().map_or(String::new(), |x| format!("cs {:#x} code {:016x}", x.0.cs, x.0.code));
        let mut parts = Vec::new();
        for (k, x) in h0.iter().enumerate() {
            let vals: std::collections::BTreeSet<u64> = all.iter().filter_map(|h| h.get(k)).map(|y| y.2).collect();
            let ord: std::collections::BTreeSet<u64> = all.iter().filter_map(|h| h.get(k)).map(|y| y.1).collect();
            if vals.len() > 1 || ord.len() > 1 {
                parts.push(format!("{} res {} {:#x}+{:#x} ({}): {} contents, {} orders", if x.0.after { "write" } else { "read" }, x.0.res, x.0.base, x.0.len, x.0.placement, vals.len(), ord.len()));
            }
        }
        lines.push(format!("{} #{} {prog}: reads {}, writes {}; {}", key.queue, key.index, if reads_same { "equal" } else { "DIFFER" }, if writes_same { "equal" } else { "DIFFER" }, parts.join("; ")));
        if reads_same && !writes_same {
            first.entry(key.queue.clone()).or_insert_with(|| format!("{} #{} {prog}", key.queue, key.index));
        }
    }
    crate::info!(
        "replay hash: programs {:x?}: {} commands over {iterations} iterations, {differing} with values that differ; {} dispatches skipped, {} copies left out (staging full), {} bindings cut to their first {} MiB",
        SET.lock().clone(),
        r.len(),
        SKIPPED.swap(0, Ordering::Relaxed),
        TOO_LARGE.swap(0, Ordering::Relaxed),
        CUT.swap(0, Ordering::Relaxed),
        RANGE_MAX >> 20
    );
    for (q, f) in &first {
        crate::info!("replay hash: {q}: FIRST command with equal reads and differing writes: {f}");
    }
    if first.is_empty() {
        crate::info!("replay hash: no command with equal reads and differing writes");
    }
    let addr: Vec<String> = BY_ADDRESS.lock().iter().map(|((cs, code), n)| format!("cs {cs:#x} code {code:016x} ({n})")).collect();
    if !addr.is_empty() {
        crate::info!("replay hash: programs reaching memory by an address of their own (not covered): {}", addr.join(", "));
    }
    static REPORTS: AtomicU32 = AtomicU32::new(0);
    let n = REPORTS.fetch_add(1, Ordering::Relaxed);
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join(format!("replay-hash-{n}.txt")), lines.join("\n") + "\n");
    }
    crate::info!("replay hash: {} differing commands written to replay-hash-{n}.txt", lines.len());
    // The next replay (another set, live) starts afresh.
    r.clear();
    BY_ADDRESS.lock().clear();
}

/// `DS_REPLAY_ACCESS=1` (diagnosis, with a frame replay): in the replay's first iteration, one
/// ordered list of each command's guest ranges read and written (dispatches: their bindings'
/// `Bound::reads` and writes; draws: their bindings' and the index buffer) and each label event
/// (`cp::label_event`: CP writes and waits of every kind) with its queue; after the iteration,
/// `access_report` lists every read on one queue of a range another queue wrote last with no
/// wait in between, on the reading queue, on a label the writing queue wrote after that write.
/// The order is our command processors' order of processing, not the card's: candidates.
pub fn access_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REPLAY_ACCESS").ok().as_deref() == Some("1"))
}
static ACCESS_ON: AtomicBool = AtomicBool::new(false);

enum Event {
    Label { queue: String, kind: u8, addr: u64 },
    Command { queue: String, what: String, reads: Vec<(u64, u64)>, writes: Vec<(u64, u64)> },
}
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

pub fn access_on() -> bool {
    ACCESS_ON.load(Ordering::Relaxed)
}

/// The replay's first iteration starts / ended (every queue idle).
pub fn access_begin() {
    if access_enabled() {
        EVENTS.lock().clear();
        ACCESS_ON.store(true, Ordering::SeqCst);
    }
}

pub fn access_label(queue: &str, kind: u8, addr: u64) {
    if access_on() {
        EVENTS.lock().push(Event::Label { queue: queue.to_string(), kind, addr: addr & !7 });
    }
}

pub fn access_command(queue: &str, what: String, reads: Vec<(u64, u64)>, writes: Vec<(u64, u64)>) {
    if access_on() {
        EVENTS.lock().push(Event::Command { queue: queue.to_string(), what, reads, writes });
    }
}

/// The pairs, after the first iteration: written to replay-access.txt, counted in the log.
pub fn access_end() {
    if !access_enabled() || !ACCESS_ON.swap(false, Ordering::SeqCst) {
        return;
    }
    let ev = std::mem::take(&mut *EVENTS.lock());
    let lines = access_pairs(&ev);
    let commands = ev.iter().filter(|e| matches!(e, Event::Command { .. })).count();
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join("replay-access.txt"), lines.join("\n") + "\n");
    }
    crate::info!("replay access: {} events ({commands} commands); {} reads of another queue's last write with no wait on its later label, written to replay-access.txt", ev.len(), lines.len());
}

fn access_pairs(ev: &[Event]) -> Vec<String> {
    // Writes so far: (event index, queue, what, range).
    let mut writes: Vec<(usize, &str, &str, (u64, u64))> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for (k, e) in ev.iter().enumerate() {
        let Event::Command { queue, what, reads, writes: w } = e else { continue };
        for &(ra, rn) in reads {
            // The latest earlier write overlapping it.
            let Some(&(wi, wq, ww, (wa, wn))) = writes.iter().rev().find(|x| x.3 .0 < ra + rn && ra < x.3 .0 + x.3 .1) else { continue };
            if wq == queue.as_str() {
                continue;
            }
            // A label the writing queue wrote after the write, waited on by the reading queue after that.
            let synced = ev[wi + 1..k].iter().enumerate().any(|(j, x)| match x {
                Event::Label { queue: lq, kind: b'W', addr } if lq.as_str() == wq => ev[wi + 1 + j + 1..k].iter().any(|y| matches!(y, Event::Label { queue: q2, kind, addr: a2 } if q2 == queue && a2 == addr && *kind != b'W')),
                _ => false,
            });
            if synced {
                continue;
            }
            let lo = ra.max(wa);
            let hi = (ra + rn).min(wa + wn);
            if seen.insert((wq.to_string(), queue.clone(), ww.to_string(), what.clone(), lo >> 12)) {
                out.push(format!("{wq} {ww} wrote, {queue} {what} read {lo:#x}+{:#x} (events {wi} -> {k}): no wait between", hi - lo));
            }
        }
        for &r in w {
            writes.push((k, queue.as_str(), what.as_str(), r));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_free_sum_ignores_dword_order() {
        let a = [1u32, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let b = [3u32, 1, 4, 2].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let c = [3u32, 1, 4, 5].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(hashes(&a).1, hashes(&b).1);
        assert_ne!(hashes(&a).0, hashes(&b).0);
        assert_ne!(hashes(&a).1, hashes(&c).1);
    }

    #[test]
    fn access_pairs_need_a_wait_on_a_later_label() {
        let c = |q: &str, r: Vec<(u64, u64)>, w: Vec<(u64, u64)>| Event::Command { queue: q.into(), what: "x".into(), reads: r, writes: w };
        let l = |q: &str, kind: u8, addr: u64| Event::Label { queue: q.into(), kind, addr };
        // Unsynchronized: listed.
        assert_eq!(access_pairs(&[c("acb", vec![], vec![(0x1000, 0x100)]), c("gfx", vec![(0x1080, 8)], vec![])]).len(), 1);
        // The writer's later label waited on by the reader: not listed.
        assert!(access_pairs(&[c("acb", vec![], vec![(0x1000, 0x100)]), l("acb", b'W', 0x50), l("gfx", b'E', 0x50), c("gfx", vec![(0x1080, 8)], vec![])]).is_empty());
        // A wait on the label before it was written: listed.
        assert_eq!(access_pairs(&[c("acb", vec![], vec![(0x1000, 0x100)]), l("gfx", b'E', 0x50), l("acb", b'W', 0x50), c("gfx", vec![(0x1080, 8)], vec![])]).len(), 1);
        // Same queue: not listed.
        assert!(access_pairs(&[c("gfx", vec![], vec![(0x1000, 0x100)]), c("gfx", vec![(0x1080, 8)], vec![])]).is_empty());
    }
}
