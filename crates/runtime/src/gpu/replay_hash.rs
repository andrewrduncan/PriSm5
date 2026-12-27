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

/// Each executor's staging buffer: `DS_REPLAY_HASH_STAGING_MIB` (default `STAGING`'s 256).
pub fn staging_bytes() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("DS_REPLAY_HASH_STAGING_MIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(STAGING, |m| m.clamp(16, 4096) << 20))
}

/// A draw's binding copied at most: `DS_REPLAY_HASH_DRAW_KIB` (default 64 KiB; the jump catcher;
/// at most 64 MiB, a quarter of the default staging buffer).
pub fn draw_max() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("DS_REPLAY_HASH_DRAW_KIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(64, |k| k.clamp(1, 65536)) << 10)
}

/// TRANSFER_SRC for the buffers vertex inputs are read from that are made without it (the batch's
/// copy supply, snapshot chunks and segments) when `DS_REPLAY_HASH=1`, so the catcher may copy
/// them; empty otherwise (no change of usage outside the diagnosis).
pub fn src_usage() -> super::hal::BufUsage {
    if enabled() { super::hal::BufUsage::TRANSFER_SRC } else { super::hal::BufUsage::empty() }
}

/// `tune hash_draws` inside a hashed replay iteration (0 outside one): 1 every draw through the
/// full path, 2 also the jump catcher's copies.
pub fn draws() -> u64 {
    if active() { super::tune::hash_draws() } else { 0 }
}

thread_local! {
    /// The binding being made is a draw's vertex program's, whose inputs the catcher copies.
    static VS_BIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
pub fn set_vs_bind(on: bool) {
    VS_BIND.with(|c| c.set(on));
}
pub fn vs_bind() -> bool {
    VS_BIND.with(|c| c.get())
}

/// Draws the catcher left out (on a parallel worker, held or deferred executor), and render passes
/// it split: [before a draw that would have stayed in its pass, after each copied draw].
static DRAWS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static SPLITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Copies left out: a source buffer not made with TRANSFER_SRC, by its placement.
static NO_SOURCE: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());
pub fn no_source(placement: &str) {
    *NO_SOURCE.lock().entry(placement.to_string()).or_insert(0) += 1;
}

pub fn draw_skipped() {
    DRAWS_SKIPPED.fetch_add(1, Ordering::Relaxed);
}
pub fn split(after: bool) {
    SPLITS[after as usize].fetch_add(1, Ordering::Relaxed);
}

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
    /// A draw's pixel program (0: a dispatch).
    pub ps: u64,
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
    LAST.lock().clear();
    super::replay_points::begin_iteration();
    if super::tune::hash_draws() >= 2 {
        let ev = std::mem::take(&mut *EVENTS.lock());
        *PREV_EVENTS.lock() = ev;
        let de = std::mem::take(&mut *DRAW_EVENTS.lock());
        *PREV_DRAW_EVENTS.lock() = de;
    }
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
    super::replay_points::end_iteration();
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
        let (buffer, _mem, ptr) = super::hal::host_buffer(staging_bytes(), super::hal::BufUsage::TRANSFER_DST)?;
        g.insert(name.to_string(), Staging { buffer, ptr, used: 0, pending: Vec::new() });
    }
    let s = g.get_mut(name).unwrap();
    let at = s.used.next_multiple_of(256);
    if at + len > staging_bytes() {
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
    let mut d = DRAWS.lock();
    let mut last = LAST.lock();
    for p in pending {
        let b = unsafe { std::slice::from_raw_parts(ptr.add(p.at as usize), p.len as usize) };
        let (h, s) = hashes(b);
        dump_range(it, &p.key, &p.what, b);
        if p.key.queue.ends_with(DRAWS_SUFFIX) {
            let e = d.entry(p.key.clone()).or_default();
            if e.it != it {
                e.it = it;
                e.cur.clear();
                e.ranges.clear();
            }
            e.cur.push(h);
            e.ranges.push(p.what.clone());
            last.push((p, ptr as usize));
            continue;
        }
        r.entry(p.key).or_default().entry(it).or_default().push((p.what, h, s));
    }
}

/// `DS_REPLAY_HASH_DUMP=<hex address>[,..]` (default: none): every copied range that contains one
/// of these addresses is also written, as the card copied it, to the run directory
/// (`hashdump-i<iteration>-<queue>-<index>-<before|after>-r<res>-<base>.bin`), at most
/// `DUMP_MAX` files a run. Diagnosis: the card's own copy of a buffer at a command, for buffers
/// guest memory does not show at that moment.
fn dump_addresses() -> &'static [u64] {
    static A: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    A.get_or_init(|| std::env::var("DS_REPLAY_HASH_DUMP").map(|v| parse_set(&v)).unwrap_or_default())
}
const DUMP_MAX: u32 = 64;
static DUMPED: AtomicU32 = AtomicU32::new(0);

/// The file name a copied range is dumped under when it contains one of `addrs` (`None`: not dumped).
fn dump_name(addrs: &[u64], it: u32, key: &Key, r: &Range) -> Option<String> {
    addrs.iter().any(|&a| a >= r.base && a < r.base + r.len).then(|| {
        let q: String = key.queue.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        format!("hashdump-i{it}-{q}-{}-{}-r{}-{:x}.bin", key.index, if r.after { "after" } else { "before" }, r.res, r.base)
    })
}

fn dump_range(it: u32, key: &Key, r: &Range, b: &[u8]) {
    let addrs = dump_addresses();
    if addrs.is_empty() {
        return;
    }
    if let (Some(name), Some(dir)) = (dump_name(addrs, it, key, r), crate::run_dir()) {
        if DUMPED.fetch_add(1, Ordering::Relaxed) < DUMP_MAX {
            let _ = std::fs::write(dir.join(&name), b);
            crate::info!("replay hash: dumped {name} ({} bytes, {} {:#x})", b.len(), if r.after { "written by" } else { "read by" }, r.cs);
        }
    }
}

#[cfg(test)]
#[test]
fn a_range_holding_a_dump_address_is_named() {
    let key = Key { queue: "gpu-gfx draws".into(), index: 37 };
    let r = Range { res: 3, base: 0x185e150000, len: 0x100000, after: false, placement: String::new(), cs: 0, code: 0, ps: 0 };
    assert_eq!(dump_name(&[0x185e150000], 2, &key, &r).as_deref(), Some("hashdump-i2-gpu_gfx_draws-37-before-r3-185e150000.bin"));
    assert_eq!(dump_name(&[0x185e250000], 2, &key, &r), None, "one past the end");
    assert_eq!(dump_name(&[], 2, &key, &r), None);
}

/// The key suffix of a draw's copies (`Key::queue` is the executor's name and this).
pub const DRAWS_SUFFIX: &str = " draws";

/// A draw's copied ranges in the current iteration (ordered hashes) and the value of the good
/// iterations: `noisy` once two good iterations disagreed (left out of the catch).
#[derive(Default)]
struct DrawState {
    it: u32,
    cur: Vec<u64>,
    ranges: Vec<Range>,
    good: Option<Vec<u64>>,
    noisy: bool,
}
impl DrawState {
    /// A good iteration's value: the first sets it, a different one later makes the draw noisy.
    fn settle_good(&mut self) {
        match &self.good {
            None => self.good = Some(self.cur.clone()),
            Some(g) if *g != self.cur => self.noisy = true,
            _ => {}
        }
    }

    /// The ranges whose value differs from the good one (None: none differ, or no good value).
    fn differing(&self) -> Option<Vec<usize>> {
        let g = self.good.as_ref()?;
        let diff: Vec<usize> = (0..self.cur.len().max(g.len())).filter(|&j| self.cur.get(j) != g.get(j)).collect();
        (!diff.is_empty()).then_some(diff)
    }
}

static DRAWS: Mutex<BTreeMap<Key, DrawState>> = Mutex::new(BTreeMap::new());
/// This iteration's draw copies with their staging buffer's address (read until the next
/// iteration begins: the catch takes its bytes from here).
static LAST: Mutex<Vec<(Pending, usize)>> = Mutex::new(Vec::new());
/// The draw command's place in `EVENTS`, by (key queue, index); the previous iteration's too.
static DRAW_EVENTS: Mutex<BTreeMap<(String, u32), usize>> = Mutex::new(BTreeMap::new());
static PREV_DRAW_EVENTS: Mutex<BTreeMap<(String, u32), usize>> = Mutex::new(BTreeMap::new());
static PREV_EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
/// Good iterations seen (hashed with copies, no jump), jumps with no differing draw input.
static GOOD_ITS: AtomicU32 = AtomicU32::new(0);
static NO_INPUT_JUMPS: AtomicU32 = AtomicU32::new(0);

/// The caught draw: its key, and per differing range its bytes in the jump iteration and guest
/// memory's after it; completed with a good iteration's bytes.
struct Catch {
    key: Key,
    parts: Vec<(usize, Range, Vec<u8>, Option<Vec<u8>>)>,
    text: Vec<String>,
    done: bool,
}
static CATCH: Mutex<Option<Catch>> = Mutex::new(None);

pub fn draw_event(queue: &str, index: u32, ev: usize) {
    DRAW_EVENTS.lock().insert((queue.to_string(), index), ev);
}

/// The n-th copied range of draw `key` in this iteration: its bytes.
fn last_bytes(key: &Key, n: usize) -> Option<Vec<u8>> {
    let last = LAST.lock();
    let (p, ptr) = last.iter().filter(|(p, _)| &p.key == key).nth(n)?;
    Some(unsafe { std::slice::from_raw_parts((*ptr as *const u8).add(p.at as usize), p.len as usize) }.to_vec())
}

fn range_text(r: &Range) -> String {
    let what = if r.res == u32::MAX { "index buffer".to_string() } else { format!("res {}", r.res) };
    format!("{} {what} {:#x}+{:#x} ({})", if r.after { "after" } else { "before" }, r.base, r.len, r.placement)
}

/// The events of `ev` up to `upto` (the draw's own) that wrote or uploaded over [a, a+n), the last
/// 12; then from the last of them on, the write-backs and label writes of its queue and the
/// waits of the draw's queue.
fn writers(ev: &[Event], upto: usize, a: u64, n: u64, draw_queue: &str) -> Vec<String> {
    let over = |x: u64, m: u64| x < a + n && a < x + m;
    let end = upto.min(ev.len().saturating_sub(1));
    let hits: Vec<usize> = (0..=end)
        .filter(|&k| match &ev[k] {
            Event::Command { writes, .. } => writes.iter().any(|&(x, m)| over(x, m)),
            Event::Upload { a: x, e, .. } => over(*x, e - x),
            _ => false,
        })
        .collect();
    let mut out: Vec<String> = hits.iter().rev().take(12).rev().map(|&k| format!("  event {k}: {}", event_text(&ev[k]))).collect();
    if let Some(&l) = hits.last() {
        let wq = match &ev[l] {
            Event::Command { queue, .. } | Event::Upload { queue, .. } => queue.clone(),
            _ => String::new(),
        };
        for k in l + 1..=end {
            let keep = match &ev[k] {
                Event::Scatter { queue } => *queue == wq,
                Event::Label { queue, kind, .. } => (*queue == wq && *kind == b'W') || (queue == draw_queue && *kind != b'W'),
                _ => false,
            };
            if keep && out.len() < 40 {
                out.push(format!("  event {k}: {}", event_text(&ev[k])));
            }
        }
    }
    if out.is_empty() {
        out.push("  (no write or upload of it among the iteration's events)".to_string());
    }
    out
}

fn event_text(e: &Event) -> String {
    match e {
        Event::Label { queue, kind, addr } => format!("{queue} label {} {addr:#x}", *kind as char),
        Event::Command { queue, what, writes, .. } => format!("{queue} {what} writes {:x?}", writes.iter().take(4).collect::<Vec<_>>()),
        Event::Upload { queue, a, e } => format!("{queue} front end 2 upload {a:#x}..{e:#x} (batch prologue)"),
        Event::Scatter { queue } => format!("{queue} front end 2 write-back"),
    }
}

/// After iteration `i`'s picture (`gpu::replay`): `jump` a counted jump in giant pieces. Good
/// iterations set each draw's value (and mark it noisy where they disagree); the first jump after
/// three good iterations names the first draw whose copied inputs differ from the good value
/// (`replay-catch.txt`), and the next good iteration adds its bytes.
pub fn picture(i: u32, jump: bool) {
    // (`hash_draws` 3 copies outputs, not inputs: `replay_points`.)
    if !enabled() || super::tune::hash_draws() != 2 {
        return;
    }
    let mut d = DRAWS.lock();
    let here = d.values().filter(|e| e.it == i).count();
    // (A whole iteration with copies on and no draw copied: the catcher sees nothing. Said at the
    // first, and after five in a row a line the start's script ends on.)
    static EMPTY_RUN: AtomicU32 = AtomicU32::new(0);
    if here == 0 {
        let n = EMPTY_RUN.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            crate::warn!("replay catch: iteration {i} with hash_draws 2 copied no draw");
        }
        if n == 5 {
            crate::warn!("replay catch: STOP: 5 iterations in a row with hash_draws 2 and no draw copied (the last {i})");
        }
        return;
    }
    EMPTY_RUN.store(0, Ordering::Relaxed);
    if !jump {
        if i % 50 == 0 {
            crate::info!("replay catch: iteration {i}: {here} draws copied, {} keyed so far", d.len());
        }
        if i >= 2 {
            for e in d.values_mut().filter(|e| e.it == i) {
                e.settle_good();
            }
            GOOD_ITS.fetch_add(1, Ordering::Relaxed);
        }
        drop(d);
        complete_catch(i);
        return;
    }
    if CATCH.lock().is_some() {
        return;
    }
    let good_its = GOOD_ITS.load(Ordering::Relaxed);
    if good_its < 3 {
        crate::info!("replay catch: jump at iteration {i} after only {good_its} good iterations: not judged");
        return;
    }
    let (mut noisy, mut no_good) = (0, 0);
    let mut cands: Vec<(Key, Vec<usize>)> = Vec::new();
    for (k, e) in d.iter().filter(|(_, e)| e.it == i) {
        if e.noisy {
            noisy += 1;
            continue;
        }
        if e.good.is_none() {
            no_good += 1;
            continue;
        }
        if let Some(diff) = e.differing() {
            cands.push((k.clone(), diff));
        }
    }
    let good_draws = d.values().filter(|e| e.good.is_some()).count();
    let mut text = vec![format!(
        "replay catch: jump at iteration {i} ({good_its} good iterations before): {here} draws copied now, {good_draws} in the good iterations; {noisy} noisy (left out), {no_good} with no good value; {} differ",
        cands.len()
    )];
    if cands.is_empty() {
        let n = NO_INPUT_JUMPS.fetch_add(1, Ordering::Relaxed) + 1;
        text.push(format!("replay catch: no draw's copied inputs differ from the good iterations (jump {n} so); the cause is not in the vertex inputs copied"));
        text.iter().for_each(|t| crate::info!("{t}"));
        return;
    }
    for (k, diff) in cands.iter().take(8) {
        let e = &d[k];
        let r0 = e.ranges.first();
        let parts: Vec<String> = diff.iter().take(6).map(|&j| e.ranges.get(j).map_or(format!("range {j} (not in this iteration)"), range_text)).collect();
        text.push(format!("  {} #{} vs {:#x} code {:016x} ps {:#x}: {}", k.queue, k.index, r0.map_or(0, |r| r.cs), r0.map_or(0, |r| r.code), r0.map_or(0, |r| r.ps), parts.join("; ")));
    }
    let (key, diff) = cands[0].clone();
    let e = &d[&key];
    let mut parts = Vec::new();
    for &j in diff.iter().take(4) {
        let Some(r) = e.ranges.get(j).cloned() else { continue };
        let Some(bad) = last_bytes(&key, j) else { continue };
        let guest = super::exec::guest_mapped(r.base, r.len).then(|| unsafe { std::slice::from_raw_parts(::platform::guestspace::host(r.base) as *const u8, r.len as usize) }.to_vec());
        parts.push((j, r, bad, guest));
    }
    drop(d);
    let draw_queue = key.queue.trim_end_matches(DRAWS_SUFFIX).to_string();
    let ev = EVENTS.lock();
    let at = DRAW_EVENTS.lock().get(&(key.queue.clone(), key.index)).copied();
    let prev = PREV_EVENTS.lock();
    let at_prev = PREV_DRAW_EVENTS.lock().get(&(key.queue.clone(), key.index)).copied();
    for (j, r, _, _) in &parts {
        text.push(format!("writers of range {j} ({}) before the draw (event {at:?}), this iteration:", range_text(r)));
        text.extend(at.map_or(vec!["  (draw event not recorded)".to_string()], |at| writers(&ev, at, r.base, r.len, &draw_queue)));
        text.push(format!("the same in the iteration before (draw event {at_prev:?}):"));
        text.extend(at_prev.map_or(vec!["  (draw event not recorded)".to_string()], |at| writers(&prev, at, r.base, r.len, &draw_queue)));
    }
    drop((ev, prev));
    for t in &text {
        crate::info!("{t}");
    }
    write_catch(&text);
    *CATCH.lock() = Some(Catch { key, parts, text, done: false });
}

/// A good iteration after the catch: the caught draw's bytes then, compared dword by dword with
/// the jump's and guest memory's (`catch-<range>-{bad,good,guest}.bin` beside the text).
fn complete_catch(i: u32) {
    let mut g = CATCH.lock();
    let Some(c) = g.as_mut().filter(|c| !c.done) else { return };
    c.done = true;
    c.text.push(format!("good bytes from iteration {i}:"));
    let dir = crate::run_dir();
    for (j, r, bad, guest) in &c.parts {
        let Some(good) = last_bytes(&c.key, *j) else {
            c.text.push(format!("  range {j}: not copied in iteration {i}"));
            continue;
        };
        let dw = |b: &[u8], k: usize| b.get(4 * k..4 * k + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let n = bad.len().max(good.len()) / 4;
        let differ: Vec<usize> = (0..n).filter(|&k| dw(bad, k) != dw(&good, k)).collect();
        let guest_bad = guest.as_ref().map(|gb| (0..n).filter(|&k| dw(gb, k) == dw(bad, k)).count());
        c.text.push(format!(
            "  range {j} ({}): {} of {n} dwords differ{}",
            range_text(r),
            differ.len(),
            guest_bad.map_or(" (guest memory not mapped)".to_string(), |m| format!("; guest memory after the jump equals the jump's bytes in {m} dwords"))
        ));
        if let (Some(&f), Some(&l)) = (differ.first(), differ.last()) {
            c.text.push(format!("    first differing dword at +{:#x}, last at +{:#x}", 4 * f, 4 * l));
        }
        for &k in differ.iter().take(24) {
            let hex = |v: Option<u32>| v.map_or("--------".to_string(), |v| format!("{v:08x}"));
            c.text.push(format!("    +{:#06x}: jump {} good {} guest {}", 4 * k, hex(dw(bad, k)), hex(dw(&good, k)), hex(guest.as_ref().and_then(|gb| dw(gb, k)))));
        }
        if let Some(dir) = &dir {
            let _ = std::fs::write(dir.join(format!("catch-{j}-bad.bin")), bad);
            let _ = std::fs::write(dir.join(format!("catch-{j}-good.bin")), &good);
            if let Some(gb) = guest {
                let _ = std::fs::write(dir.join(format!("catch-{j}-guest.bin")), gb);
            }
        }
    }
    for t in c.text.iter().skip_while(|t| !t.starts_with("good bytes")) {
        crate::info!("replay catch: {t}");
    }
    write_catch(&c.text);
}

fn write_catch(text: &[String]) {
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join("replay-catch.txt"), text.join("\n") + "\n");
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
    {
        let d = DRAWS.lock();
        crate::info!(
            "replay catch: {} draws keyed, {} noisy across good iterations; {} good iterations; {} draws left out (worker, held, deferred); passes split for the copies: {} before a draw, {} after one; {} jumps with no differing draw input; caught: {}",
            d.len(),
            d.values().filter(|e| e.noisy).count(),
            GOOD_ITS.load(Ordering::Relaxed),
            DRAWS_SKIPPED.load(Ordering::Relaxed),
            SPLITS[0].load(Ordering::Relaxed),
            SPLITS[1].load(Ordering::Relaxed),
            NO_INPUT_JUMPS.load(Ordering::Relaxed),
            CATCH.lock().as_ref().map_or("none".to_string(), |c| format!("{} #{}{}", c.key.queue, c.key.index, if c.done { "" } else { " (no good iteration after it)" }))
        );
    }
    if first.is_empty() {
        crate::info!("replay hash: no command with equal reads and differing writes");
    }
    let ns = NO_SOURCE.lock();
    if !ns.is_empty() {
        crate::info!("replay hash: copies left out, source buffer not made with TRANSFER_SRC (by placement): {:?}", *ns);
    }
    drop(ns);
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
    /// Front end 2's copy of guest [a, e) into the mirror in a batch's prologue (the catcher).
    Upload { queue: String, a: u64, e: u64 },
    /// Front end 2's write-back recorded (the catcher).
    Scatter { queue: String },
}
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

/// Events are kept: the first iteration with `DS_REPLAY_ACCESS=1`, every hashed iteration with
/// the catcher's copies (`tune hash_draws` 2; not both in one replay).
pub fn access_on() -> bool {
    ACCESS_ON.load(Ordering::Relaxed) || draws() >= 2
}

pub fn access_upload(queue: &str, a: u64, e: u64) {
    if access_on() {
        EVENTS.lock().push(Event::Upload { queue: queue.to_string(), a, e });
    }
}

pub fn access_scatter(queue: &str) {
    if access_on() {
        EVENTS.lock().push(Event::Scatter { queue: queue.to_string() });
    }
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

/// Notes a command's ranges; its place among the events.
pub fn access_command(queue: &str, what: String, reads: Vec<(u64, u64)>, writes: Vec<(u64, u64)>) -> usize {
    let mut ev = EVENTS.lock();
    if access_on() {
        ev.push(Event::Command { queue: queue.to_string(), what, reads, writes });
    }
    ev.len().saturating_sub(1)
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

    /// The catcher's draw state: good iterations agree or the draw is noisy; a later iteration
    /// names the ranges that differ from the good value, a missing range included.
    #[test]
    fn a_draw_differs_only_from_an_agreeing_good_value() {
        let mut e = DrawState { cur: vec![1, 2, 3], ..Default::default() };
        assert_eq!(e.differing(), None, "no good value yet");
        e.settle_good();
        e.settle_good();
        assert!(!e.noisy);
        e.cur = vec![1, 9, 3];
        assert_eq!(e.differing(), Some(vec![1]));
        e.cur = vec![1, 2];
        assert_eq!(e.differing(), Some(vec![2]), "a range gone counts");
        e.cur = vec![1, 2, 3];
        assert_eq!(e.differing(), None);
        e.cur = vec![1, 2, 4];
        e.settle_good();
        assert!(e.noisy, "two good iterations that disagree make it noisy");
    }

    /// The writers of a range before the draw: commands that wrote it and uploads over it, then
    /// the writer's later write-backs and label writes and the draw queue's waits.
    #[test]
    fn writers_list_the_last_writes_then_their_sync() {
        let c = |q: &str, w: Vec<(u64, u64)>| Event::Command { queue: q.into(), what: "x".into(), reads: vec![], writes: w };
        let ev = vec![
            c("acb", vec![(0x1000, 0x100)]),
            Event::Upload { queue: "gfx".into(), a: 0x1000, e: 0x2000 },
            Event::Scatter { queue: "gfx".into() },
            Event::Label { queue: "gfx".into(), kind: b'W', addr: 0x50 },
            c("acb", vec![(0x9000, 0x100)]),
            Event::Label { queue: "gfx".into(), kind: b'E', addr: 0x60 },
            c("gfx", vec![]),
        ];
        let w = writers(&ev, 6, 0x1080, 0x10, "gfx");
        assert!(w[0].contains("event 0") && w[1].contains("event 1: gfx front end 2 upload"), "{w:?}");
        assert!(w.iter().any(|l| l.contains("event 2") && l.contains("write-back")));
        assert!(w.iter().any(|l| l.contains("event 5") && l.contains("label E")), "the draw queue's wait: {w:?}");
        assert!(!w.iter().any(|l| l.contains("event 4")), "a write elsewhere is not listed");
        assert!(writers(&ev, 6, 0x7000, 4, "gfx")[0].contains("no write"));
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
