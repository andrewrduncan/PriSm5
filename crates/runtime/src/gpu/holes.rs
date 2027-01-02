//! Read-only buffers whose range goes on past a hole in the guest's mappings.
//!
//! A binding covers one run of mapped memory from its base (`exec::mapping_run`); past the run's
//! end it reads 0. A title's table of V#s (stride 32, a declared range of gigabytes) has
//! reserved, uncommitted 64 KiB pieces among its committed ones, and draws use slots behind
//! them: bound up to the first hole, those slots read 0, and with them the bases of the stream
//! V#s they hold. The hardware reads each page by itself. So a program meeting such a buffer
//! reads it through the guest page table from then on (`Spec::gpu_res`, from a draw-time snapshot
//! of its V#), where each page is there or not and holes read 0. The draw that found the hole
//! keeps the short binding.
//!
//! Programs are known by address and code hash: other code at the address has none of the old
//! code's bits (its first note replaces the entry), and a preparation keeps of the bits only those
//! its plan reads as buffers it doesn't write (`fitting`: the same code under another user-data
//! layout may number its resources otherwise). A note re-prepares its own program only: each
//! record of a prepared stage keeps the bits it was made with (`shaders::holes_hold`).

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Program address -> its code hash and the resources (bit n: resource n) to read through the
/// page table. (Copied once per note, `Arc::make_mut`; threads hold the copy they took.)
static FOUND: Mutex<Option<Arc<HashMap<u64, (u64, u64)>>>> = Mutex::new(None);
/// Programs in `FOUND` (none: `bits` takes no lock).
static FOUND_N: AtomicU64 = AtomicU64::new(0);
/// Programs given the page-table read, resources, stage preparations that took them, of the
/// resources those whose program read nothing else through the page table, and preparations
/// that left bits out for not fitting their plan (for the status line).
pub static HOLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Preparations that found a hole themselves, before a pipeline was made (`shaders::holes_ahead`).
pub static AHEAD: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Set while `scanned` runs.
    static SCANNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f`, a preparation from registers scanned ahead of their command: its tables may not be
/// written yet, so a hole it finds counts for the pipeline it makes and is noted by the command
/// alone (a note lasts the run, a kept bit every later start).
pub fn scanned<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            SCANNED.with(|s| s.set(self.0));
        }
    }
    let _back = Back(SCANNED.with(|s| s.replace(true)));
    f()
}

/// Whether this thread prepares from scanned registers (`scanned`).
pub fn is_scanned() -> bool {
    SCANNED.with(|s| s.get())
}

/// Notes made (`FOUND`'s generation: each thread's copy holds while it stands).
static NOTES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's copy of `FOUND` and the `NOTES` it was taken at: every stage preparation and
    /// every cut binding asks, on all threads, so the shared map's lock is taken only when a
    /// note has been made since.
    static COPY: std::cell::RefCell<(u64, Arc<HashMap<u64, (u64, u64)>>)> = std::cell::RefCell::new((0, Arc::default()));
}

/// The entry at `addr` (code hash, bits), from this thread's copy.
fn entry(addr: u64) -> Option<(u64, u64)> {
    if FOUND_N.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let n = NOTES.load(Ordering::Acquire);
    COPY.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != n {
            // (The count before the copy: a note made during it is taken in again next time.)
            *c = (n, FOUND.lock().clone().unwrap_or_default());
        }
        c.1.get(&addr).copied()
    })
}

/// Resources of program `addr` with code `hash` read through the page table (`Spec::gpu_res`).
pub fn bits(addr: u64, hash: u64) -> u64 {
    entry(addr).filter(|e| e.0 == hash).map_or(0, |e| e.1)
}

/// What a key of the stage whose program lies at `addr` takes (`shaders::prep_memo_key`): its
/// entry's bits and hash, whatever code is there now.
pub fn at(addr: u64) -> u64 {
    entry(addr).map_or(0, |e| e.1 ^ e.0)
}

/// Notes made so far: while it stands, no program's bits changed.
pub fn notes() -> u64 {
    NOTES.load(Ordering::Acquire)
}

/// Whether resource `r` of program `addr` with code `hash` is known already.
pub fn known(addr: u64, hash: u64, r: usize) -> bool {
    r >= 64 || bits(addr, hash) & (1 << r) != 0
}

/// Whether a plan's resource may be read through the page table for a hole in its range: a buffer
/// the program doesn't write, whose range the title gave. (One whose length the program reads
/// itself, `Resource::open`, is bound with a length of ours, `shaders::open_records`: a hole in
/// that says nothing of the buffer, and memory read through the table lacks what work before it
/// in the batch wrote into front end 2's mirror. GTA VI's unpacking of its streamed ray tracing
/// trees read its nodes so, and an office lost its walls to the light.)
pub fn fits(r: &rdna::analysis::Resource) -> bool {
    fits_with(r, written_too())
}

/// `fits` with buffers the program stores to (`written`): the hardware stores to each page by
/// itself as well. Black Flag writes a frame's animated vertices into one of three pieces of a
/// pool of 304 MiB with 92 MiB unmapped between them: bound up to the first hole, two frames of
/// three lost them, and with them every person and sail. (Atomics stay bound: none was met.)
fn fits_with(r: &rdna::analysis::Resource, written: bool) -> bool {
    r.kind == rdna::analysis::ResKind::Buffer && !r.open && (!r.written || written && !r.atomic)
}

/// Whether stores go past a hole too (`DS_HOLES_WRITTEN=0`: not). On Metal, where guest memory
/// has no second copy such a store would have to reach (front end 2's mirror, shadows).
pub fn written_too() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(gpu_metal) && *ON.get_or_init(|| std::env::var("DS_HOLES_WRITTEN").ok().as_deref() != Some("0"))
}

/// The mapped runs in [`base`, `end`): mappings (as in `mapped_behind`) that touch are one.
pub fn runs(base: u64, end: u64, mappings: impl IntoIterator<Item = (u64, u64, bool)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, e, usable) in mappings {
        let (s, e) = (s.max(base), e.min(end));
        if !usable || s >= e {
            continue;
        }
        match out.last_mut() {
            Some(l) if l.1 == s => l.1 = e,
            _ => out.push((s, e)),
        }
    }
    out
}

/// `runs` from the guest's mapping table.
pub fn mapped_runs(base: u64, size: u64) -> Vec<(u64, u64)> {
    mapped_runs_below(base, size, usize::MAX).unwrap_or_default()
}

/// `mapped_runs` when they come from at most `most` mappings of the table; None, without walking the
/// rest, when the range has more.
pub fn mapped_runs_below(base: u64, size: u64, most: usize) -> Option<Vec<(u64, u64)>> {
    use crate::mem::VmaKind;
    let end = base.saturating_add(size);
    let st = crate::mem::mapping_read();
    let usable = |v: &crate::mem::Vma| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0);
    let first = st.find(base).map(usable).filter(|f| f.0 < base);
    let mut met = 0;
    let out = runs(base, end, first.into_iter().chain(st.starting_in(base, end).map(usable)).take(most.saturating_add(1)).inspect(|_| met += 1));
    (met <= most).then_some(out)
}

/// `mapped_runs`; None when the mapping table is held (as `mapped_ahead`).
pub fn mapped_runs_now(base: u64, size: u64) -> Option<Vec<(u64, u64)>> {
    let end = base.saturating_add(size);
    let st = crate::mem::try_mapping_read()?;
    let usable = |v: &crate::mem::Vma| (v.start, v.end(), v.kind != crate::mem::VmaKind::Reserved && v.prot != 0);
    let first = st.find(base).map(usable).filter(|f| f.0 < base);
    Some(runs(base, end, first.into_iter().chain(st.starting_in(base, end).map(usable))))
}

/// How far the guest has memory from `at` on without a hole, `size` at most; None when it has none
/// there or its mapping table is held (asked where a lock of the mirror's may be waited for).
pub fn mapped_ahead(at: u64, size: u64) -> Option<u64> {
    let st = crate::mem::try_mapping_read()?;
    let end = at.saturating_add(size);
    let mut to = at;
    while to < end
        && let Some(v) = st.find(to).filter(|v| v.kind != crate::mem::VmaKind::Reserved && v.prot != 0)
    {
        to = v.end();
    }
    (to > at).then(|| to.min(end) - at)
}

/// Of the resources of a plan (true: a buffer it doesn't write), those the page-table read fits
/// (what `rdna::translate` takes as GPU-resolved).
pub fn fitting(buffers_read_only: impl IntoIterator<Item = bool>) -> u64 {
    buffers_read_only.into_iter().take(64).enumerate().fold(0, |m, (r, ok)| m | (ok as u64) << r)
}

/// Bits a preparation of program `addr` left out for not fitting its plan.
pub fn misfit(addr: u64, bits: u64) {
    if HOLES[4].fetch_add(1, Ordering::Relaxed) < 8 {
        crate::info!("gpu: program {addr:#x}: resources {bits:#x} past a hole don't fit this plan (written, not buffers, or none): read as bound");
    }
}

/// Notes resource `r` of program `addr` with code `hash` as read through the page table from its
/// next preparation on: the records of its prepared stages see the bits change and are made
/// again; other programs' stay. `paged`: the program reads other memory through the page table
/// already.
pub fn note(addr: u64, hash: u64, r: usize, paged: bool) {
    if r >= 64 {
        return;
    }
    let first = {
        let mut g = FOUND.lock();
        let m = Arc::make_mut(g.get_or_insert_with(Arc::default));
        let e = m.entry(addr).or_insert((hash, 0));
        if e.0 != hash {
            // Other code at the address: the old code's bits aren't this one's.
            *e = (hash, 0);
        }
        let first = e.1 == 0;
        if e.1 & (1 << r) != 0 {
            return;
        }
        e.1 |= 1 << r;
        NOTES.fetch_add(1, Ordering::Release);
        first
    };
    if first {
        FOUND_N.fetch_add(1, Ordering::Relaxed);
        HOLES[0].fetch_add(1, Ordering::Relaxed);
    }
    let n = HOLES[1].fetch_add(1, Ordering::Relaxed) + 1;
    if !paged {
        HOLES[3].fetch_add(1, Ordering::Relaxed);
    }
    if n <= 64 {
        crate::info!("gpu: program {addr:#x}: resource {r} goes on past a hole in the guest's mappings: read through the page table from now on{}", if paged { "" } else { " (its first read through it)" });
    }
}

/// Whether the guest has memory mapped in [`run_end`, `end`), behind the end of the mapped run a
/// binding from its base stops at (`mappings`: (start, end, usable) in address order; usable:
/// not a reservation, accessible).
pub fn mapped_behind(run_end: u64, end: u64, mappings: impl IntoIterator<Item = (u64, u64, bool)>) -> bool {
    mappings.into_iter().any(|(s, e, usable)| usable && s < end && e > run_end)
}

/// The bytes of [`base`, `base + size`) up to the end of the last usable mapping in it
/// (`mappings` as in `mapped_behind`); 0 when none is. Looked for from the end: a table's declared
/// range is gigabytes, thousands of mappings, and is asked for again at each change of any.
pub fn mapped_len(base: u64, size: u64, mappings: impl IntoIterator<Item = (u64, u64, bool), IntoIter: DoubleEndedIterator>) -> u64 {
    let end = base.saturating_add(size);
    mappings.into_iter().rev().find(|&(s, e, usable)| usable && s < end && e > base).map_or(0, |(_, e, _)| e.min(end) - base)
}

thread_local! {
    /// `mapped_extent`'s results by (base, size) while the mappings (`generation`) stand: one per
    /// table a thread binds, not only the last (a draw binds several, each a miss in turn).
    static EXTENT: std::cell::RefCell<((u64, u64), HashMap<(u64, u64), u64>)> = std::cell::RefCell::new(((u64::MAX, 0), HashMap::new()));
}

/// `mapped_len` from the guest's mapping table, for the CP-write wait of a GPU-resolved buffer's
/// draw-time snapshot; kept per thread while the mappings (`generation`) stand.
pub fn mapped_extent(base: u64, size: u64, generation: (u64, u64)) -> u64 {
    if let Some(v) = EXTENT.with(|c| {
        let c = c.borrow();
        if c.0 == generation { c.1.get(&(base, size)).copied() } else { None }
    }) {
        return v;
    }
    use crate::mem::VmaKind;
    let st = crate::mem::mapping_read();
    let usable = |v: &crate::mem::Vma| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0);
    let first = st.find(base).map(usable);
    let n = mapped_len(base, size, first.into_iter().chain(st.starting_in(base, base.saturating_add(size)).map(usable)));
    drop(st);
    EXTENT.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation || c.1.len() >= 4096 {
            *c = (generation, HashMap::new());
        }
        c.1.insert((base, size), n);
    });
    n
}

/// Answers about the guest's mappings by range, kept while the mappings (their generation) stand.
#[derive(Default)]
struct Kept {
    generation: (u64, u64),
    answers: HashMap<(u64, u64), bool>,
}

impl Kept {
    const MAX: usize = 4096;

    /// The answer for `range` at `generation`: the one kept, else `ask`'s.
    fn get(&mut self, generation: (u64, u64), range: (u64, u64), ask: impl FnOnce() -> bool) -> bool {
        if self.generation != generation || self.answers.len() >= Self::MAX {
            *self = Kept { generation, answers: HashMap::new() };
        }
        *self.answers.entry(range).or_insert_with(ask)
    }
}

thread_local! {
    /// `guest_mapped_behind`'s answers: a cut binding with nothing behind is never noted, and
    /// would be looked up in the mapping table at every draw that binds it.
    static BEHIND: std::cell::RefCell<Kept> = std::cell::RefCell::new(Kept::default());
}

/// `mapped_behind` from the guest's mapping table, whose `generation` was read before (a change
/// meanwhile leaves an answer kept for a generation already past).
pub fn guest_mapped_behind(run_end: u64, end: u64, generation: (u64, u64)) -> bool {
    use crate::mem::VmaKind;
    BEHIND.with(|k| {
        k.borrow_mut().get(generation, (run_end, end), || {
            let st = crate::mem::mapping_read();
            mapped_behind(run_end, end, st.starting_in(run_end, end).map(|v| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0)))
        })
    })
}

/// Hole bits kept across starts (`DS_HOLES_STORE=0`: not): which bits a start gets depends on
/// which pieces of the title's tables are committed when a draw meets them, so two starts noted
/// them in different orders and made masks the pipeline store didn't hold (NBA on Windows, second
/// start: ps 5,586 instructions with resources 0 and 51 where the first had 0 alone, a driver
/// compile of minutes each). The file (`holes.txt` in the translation store, so one per
/// translator version) holds a plan key (code hash, user-data layout, plan mode: no address)
/// and its bits; a preparation takes the bits every earlier start noted from its first one on
/// (`shaders::stored_holes`), the precompiler too, so the masks settle after one start. Loaded
/// once: what this start notes reaches the next start, not this one (its own notes do, `bits`),
/// but for the background rebuild of the pairs a grown plan is a stage of (`with_kept`).
static STORED: std::sync::OnceLock<HashMap<u64, u64>> = std::sync::OnceLock::new();
/// The file, and everything to write to it (the loaded bits and this start's).
static STORE: std::sync::OnceLock<(std::path::PathBuf, Mutex<(HashMap<u64, u64>, bool)>, parking_lot::Condvar)> = std::sync::OnceLock::new();
/// Plan keys prepared with bits from the file this start, and those bits' count (status line).
static FROM_STORE: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

/// (2: a first version's files hold bits of buffers the mirror serves, noted before their binding.)
const STORE_HEAD: &str = "DSHOLES2";

fn store_on() -> bool {
    std::env::var("DS_HOLES_STORE").ok().as_deref() != Some("0")
}

/// The file's bits: a head, a line per plan key, an end line with the count and a hash of the
/// lines; anything else (torn, old, foreign) is none.
fn parse_store(text: &str) -> HashMap<u64, u64> {
    let mut lines: Vec<&str> = text.lines().collect();
    let Some(end) = lines.pop() else { return HashMap::new() };
    if lines.first() != Some(&STORE_HEAD) {
        return HashMap::new();
    }
    let body = &lines[1..];
    let mut m = HashMap::new();
    for l in body {
        let mut w = l.split(' ');
        let (Some(k), Some(b), None) = (w.next(), w.next(), w.next()) else { return HashMap::new() };
        let (Ok(k), Ok(b)) = (u64::from_str_radix(k, 16), u64::from_str_radix(b, 16)) else { return HashMap::new() };
        m.insert(k, b);
    }
    if end != format!("end {} {:016x}", body.len(), store_hash(body.iter().copied())) {
        return HashMap::new();
    }
    m
}

fn store_hash<'a>(lines: impl Iterator<Item = &'a str>) -> u64 {
    lines.flat_map(|l| l.bytes().chain([b'\n'])).fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

fn encode_store(m: &HashMap<u64, u64>) -> String {
    let mut keys: Vec<_> = m.iter().filter(|e| *e.1 != 0).collect();
    keys.sort_unstable();
    let body: Vec<String> = keys.iter().map(|(k, b)| format!("{k:016x} {b:016x}")).collect();
    format!("{STORE_HEAD}\n{}end {} {:016x}\n", body.iter().map(|l| format!("{l}\n")).collect::<String>(), body.len(), store_hash(body.iter().map(|l| l.as_str())))
}

/// Opens the file in the translation store `dir` (once, at startup).
pub fn open_store(dir: &std::path::Path) {
    if !store_on() {
        return;
    }
    let path = dir.join("holes.txt");
    let (m, from) = match std::fs::read_to_string(&path) {
        Ok(t) => (parse_store(&t), None),
        // (A new translator version's store: the bits of the newest older one.)
        Err(_) => carried(dir).map_or((HashMap::new(), None), |(m, p)| (m, Some(p))),
    };
    if !m.is_empty() {
        let from = from.as_ref().map_or(String::new(), |p| format!(", carried over from {}", p.display()));
        crate::info!("gpu: hole bits of earlier starts: {} programs, {} buffers ({}{from})", m.len(), m.values().map(|b| b.count_ones()).sum::<u32>(), path.display());
    }
    let _ = STORED.set(m.clone());
    // (Carried bits are written to this version's file at once.)
    let carried_over = from.is_some() && !m.is_empty();
    if STORE.set((path, Mutex::new((m, carried_over)), parking_lot::Condvar::new())).is_ok() {
        let _ = std::thread::Builder::new().name("holes-store".into()).spawn(store_writer);
        super::precompile::hole_rebuild_start();
    }
}

/// The bits of the newest `holes.txt` among the other translator versions' stores beside `dir`
/// (an update's new store starts empty, and the precompiler would make the masks without them).
/// A plan key names the code, its user-data layout and plan mode, so a key the new version
/// still meets is the same program; where the new analysis numbers its resources otherwise,
/// `shaders::stored_holes_bits` keeps only bits on read-only buffers of the plan (such a bit
/// costs page-table reads, never a wrong value).
fn carried(dir: &std::path::Path) -> Option<(HashMap<u64, u64>, std::path::PathBuf)> {
    let newest = std::fs::read_dir(dir.parent()?)
        .ok()?
        .flatten()
        .map(|e| e.path().join("holes.txt"))
        .filter(|p| p.parent() != Some(dir))
        .filter_map(|p| Some((p.metadata().ok()?.modified().ok()?, p)))
        .max()?;
    let m = parse_store(&std::fs::read_to_string(&newest.1).ok()?);
    (!m.is_empty()).then_some((m, newest.1))
}

/// Writes the file whenever bits were added: a new file renamed over the old one, off the
/// drawing threads.
fn store_writer() {
    let Some((path, m, cv)) = STORE.get() else { return };
    loop {
        let text = {
            let mut g = m.lock();
            while !g.1 {
                cv.wait(&mut g);
            }
            g.1 = false;
            encode_store(&g.0)
        };
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, path)).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        // (At most one write a second.)
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// Bits earlier starts noted for the plan `plan_key` (the file as loaded); on a thread inside
/// [`with_kept`], this start's kept bits too: the masks the next start will prepare.
pub fn stored(plan_key: u64) -> u64 {
    let file = from_file(plan_key);
    if !WITH_KEPT.with(|w| w.get()) {
        return file;
    }
    // (Only the rebuild's threads come here, never a drawing thread; the lock is held for one
    // lookup, never during a translation or compile.)
    file | STORE.get().map_or(0, |(_, m, _)| m.lock().0.get(&plan_key).copied().unwrap_or(0))
}

/// Bits earlier starts noted for the plan `plan_key`, the file as loaded alone.
pub fn from_file(plan_key: u64) -> u64 {
    STORED.get().and_then(|m| m.get(&plan_key).copied()).unwrap_or(0)
}

thread_local! {
    /// [`stored`] gives this start's kept bits too (`with_kept`).
    static WITH_KEPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with [`stored`] giving the bits of the file and this start's together: the
/// background rebuild (`precompile::hole_rebuild`) makes the masks the next start prepares from
/// its first draw on, while this start's own preparations keep theirs (`bits`, by address).
pub fn with_kept<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            WITH_KEPT.with(|w| w.set(self.0));
        }
    }
    let _back = Back(WITH_KEPT.with(|w| w.replace(true)));
    f()
}

/// Code hashes of plans whose kept bits grew this start, not yet taken (`take_grown`), and
/// how many times a plan's bits grew.
static GROWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
pub static GROWTHS: AtomicU64 = AtomicU64::new(0);

/// Keeps resource `r` of plan `plan_key` (of the code `code_hash`) for the next starts. A bit
/// neither the file nor this start had yet is a mask the next start prepares and no pipeline
/// of this start was made with for the other pairs of that program: its code is handed to the
/// rebuild (`take_grown`).
pub fn keep(plan_key: u64, code_hash: u64, r: usize) {
    let Some((_, m, cv)) = STORE.get() else { return };
    if r >= 64 {
        return;
    }
    let mut g = m.lock();
    if add_bit(&mut g.0, plan_key, r) {
        g.1 = true;
        cv.notify_one();
        drop(g);
        GROWTHS.fetch_add(1, Ordering::Relaxed);
        GROWN.lock().push(code_hash);
    }
}

/// Adds resource `r` to plan `plan_key`'s bits in `m`: whether it is new there.
fn add_bit(m: &mut HashMap<u64, u64>, plan_key: u64, r: usize) -> bool {
    let b = m.entry(plan_key).or_insert(0);
    let new = *b & 1 << r == 0;
    *b |= 1 << r;
    new
}

/// The code hashes [`keep`] handed over since the last call, each once.
pub fn take_grown() -> Vec<u64> {
    let mut v = std::mem::take(&mut *GROWN.lock());
    v.sort_unstable();
    v.dedup();
    v
}

/// A preparation of plan `plan_key` took `bits` from the file that it didn't have otherwise.
pub fn note_stored(plan_key: u64, bits: u64) {
    FROM_STORE.lock().get_or_insert_with(HashMap::new).insert(plan_key, bits);
}

/// Status line part ("" while none).
pub fn line() -> String {
    let [p, r, n, first, misfit] = std::array::from_fn(|k| HOLES[k].load(Ordering::Relaxed));
    if r == 0 && FROM_STORE.lock().is_none() {
        return String::new();
    }
    let misfit = if misfit > 0 { format!("; {misfit} preparations left bits out that their plan doesn't read as buffers") } else { String::new() };
    let stored = FROM_STORE.lock().as_ref().map_or(String::new(), |m| format!("; from earlier starts: {} buffers in {} programs", m.values().map(|b| b.count_ones()).sum::<u32>(), m.len()));
    format!("    buffers past a hole in the guest's mappings, read through the page table: {r} in {p} programs ({first} in programs that read nothing else through it), {n} stage preparations (front end 2's mirror off for them){misfit}{stored}; {} found before a pipeline was made\n", AHEAD.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pools_mapped_pieces_are_found_past_its_holes() {
        // Black Flag's pool: two mappings that touch, a hole, one more; the first page may be gone.
        let maps = [(0x1000, 0x2000, true), (0x2000, 0x3000, true), (0x3000, 0x8000, false), (0x8000, 0xa000, true)];
        assert_eq!(runs(0x1000, 0x9000, maps), [(0x1000, 0x3000), (0x8000, 0x9000)]);
        assert_eq!(runs(0x3000, 0x9000, maps), [(0x8000, 0x9000)], "nothing at its base");
        assert_eq!(runs(0x1800, 0x2000, maps), [(0x1800, 0x2000)]);
        assert_eq!(runs(0x3000, 0x8000, maps), []);
    }

    #[test]
    fn stores_go_past_a_hole_where_the_backend_takes_them_but_atomics_do_not() {
        use rdna::analysis::{Plan, ResKind};
        // buffer_store_dword v1, off, s[0:3], 0; s_endpgm
        let code = rdna::decode_program(&[0xE070_0000, 0x8000_0100, 0xBF81_0000]).unwrap();
        let plan: Plan = rdna::analysis::analyze(&code, 4, 0);
        let mut r = plan.resources.iter().find(|r| r.written).expect("a stored buffer").clone();
        assert!(r.kind == ResKind::Buffer && !r.atomic);
        assert!(fits_with(&r, true) && !fits_with(&r, false));
        r.atomic = true;
        assert!(!fits_with(&r, true));
    }

    /// A new version's store, without a file, takes the newest older version's bits; its own
    /// file, once there, is what it takes.
    #[test]
    fn a_new_translator_version_takes_the_newest_older_versions_hole_bits() {
        let base = std::env::temp_dir().join(format!("prism5-holes-carry-{}", std::process::id()));
        let (old, older, new) = (base.join("aaaa"), base.join("bbbb"), base.join("cccc"));
        for d in [&old, &older, &new] {
            std::fs::create_dir_all(d).unwrap();
        }
        let one = |k: u64, b: u64| encode_store(&HashMap::from([(k, b)]));
        std::fs::write(older.join("holes.txt"), one(1, 0b1)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(old.join("holes.txt"), one(2, 0b11)).unwrap();
        let (m, from) = carried(&new).expect("bits carried over");
        assert_eq!((m, from), (HashMap::from([(2, 0b11)]), old.join("holes.txt")), "the newest file");
        std::fs::write(new.join("holes.txt"), one(3, 0b100)).unwrap();
        assert_eq!(carried(&new).map(|c| c.1), Some(old.join("holes.txt")), "its own file is never carried from");
        std::fs::write(old.join("holes.txt"), "torn").unwrap();
        std::fs::remove_file(older.join("holes.txt")).unwrap();
        assert!(carried(&new).is_none(), "a torn newest file carries nothing");
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// What the rebuild makes a start's grown plans with (the loaded file and this start's
    /// kept bits, `with_kept`) is what the next start loads and prepares from its first draw on:
    /// the same bits, so the same translation keys. Only a bit new to both is a growth.
    #[test]
    fn the_rebuilds_bits_are_the_next_starts_bits() {
        let file = parse_store(&encode_store(&HashMap::from([(7u64, 0b1u64), (9, 0b10)])));
        let mut kept = file.clone();
        let grew: Vec<bool> = [(7u64, 0usize), (7, 51), (8, 3), (7, 51)].iter().map(|&(k, r)| add_bit(&mut kept, k, r)).collect();
        assert_eq!(grew, [false, true, true, false], "a bit of the file or kept already is no growth");
        let rebuild = |k: u64| file.get(&k).copied().unwrap_or(0) | kept.get(&k).copied().unwrap_or(0);
        let next = parse_store(&encode_store(&kept));
        for k in [7, 8, 9, 10] {
            assert_eq!(rebuild(k), next.get(&k).copied().unwrap_or(0), "plan {k}");
        }
        // Outside `with_kept` a thread sees the file alone; inside, the flag is set, and it is
        // back after (a panic inside too).
        assert!(!WITH_KEPT.with(|w| w.get()));
        assert!(with_kept(|| WITH_KEPT.with(|w| w.get())));
        assert!(std::panic::catch_unwind(|| with_kept(|| panic!("inside"))).is_err());
        assert!(!WITH_KEPT.with(|w| w.get()));
    }

    /// The file: what was written is read back; torn, old or foreign text is none, never an
    /// error. Two starts that meet the holes in opposite order leave the same file, so the next
    /// start prepares the same masks; a plan key no start noted (other code at the same address
    /// has another) takes nothing.
    #[test]
    fn hole_bits_kept_across_starts_do_not_depend_on_the_order_they_were_met_in() {
        let notes = [(0xaaaa_0000_0000_0001u64, 0usize), (0xaaaa_0000_0000_0001, 51), (0xbbbb_0000_0000_0002, 21), (0xbbbb_0000_0000_0002, 0)];
        let start = |order: &mut dyn Iterator<Item = &(u64, usize)>| {
            let mut m: HashMap<u64, u64> = HashMap::new();
            for &(k, r) in order {
                *m.entry(k).or_insert(0) |= 1 << r;
            }
            encode_store(&m)
        };
        let (a, b) = (start(&mut notes.iter()), start(&mut notes.iter().rev()));
        assert_eq!(a, b, "the order of the notes shows in the file");
        let m = parse_store(&a);
        assert_eq!(m.get(&0xaaaa_0000_0000_0001), Some(&(1 | 1 << 51)));
        assert_eq!(m.get(&0xbbbb_0000_0000_0002), Some(&(1 | 1 << 21)));
        assert_eq!(m.get(&0xcccc_0000_0000_0003), None, "other code takes nothing");
        assert_eq!(m.len(), 2);
        // (Torn at every byte, or with a line changed: none.)
        for cut in 0..a.len() - 1 {
            assert!(parse_store(&a[..cut]).is_empty(), "a file torn at {cut} was taken");
        }
        assert!(parse_store(&a.replace("0008000000000001", "0008000000000003")).is_empty(), "a changed line was taken");
        assert!(parse_store("DSHOLES0\nend 0 cbf29ce484222325\n").is_empty());
        assert!(parse_store("").is_empty());
        assert_eq!(parse_store(&encode_store(&HashMap::new())), HashMap::new());
    }

    /// A thread's copy of the found programs takes in a note made after it was taken, on that
    /// thread and on another that asked before.
    #[test]
    fn a_note_reaches_every_threads_copy() {
        let (a, b, h) = (0x7e57_0000_1000u64, 0x7e57_0000_2000u64, 0x77);
        note(a, h, 3, true);
        assert_eq!(bits(a, h) & (1 << 3), 1 << 3);
        let other = std::thread::spawn(move || {
            let before = bits(b, h);
            std::thread::park();
            (before, bits(b, h))
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        note(b, h, 5, false);
        other.thread().unpark();
        let (before, after) = other.join().unwrap();
        assert_eq!(before & (1 << 5), 0);
        assert_eq!(after & (1 << 5), 1 << 5);
        assert_eq!(bits(b, h) & (1 << 5), 1 << 5);
    }

    /// Other code at a program's address, which writes resource 2: none of the old code's bits.
    /// And the same code whose plan (another user-data layout) has resource 2 written: the bit
    /// doesn't fit, its preparation reads it as bound (`shaders::prepare`).
    /// A read-only buffer whose length the program reads itself is bound with a length of ours: no
    /// hole in that counts. With the length read by the CPU it is a buffer like any other.
    #[test]
    fn a_length_of_ours_has_no_holes() {
        // s_load_dword s10, s[0:1], 0x10; s_mov_b32 s8, s2; s_mov_b32 s9, s3;
        // s_mov_b32 s11, 0x16204; buffer_load_dword v0, v1, s[8:11], 0 idxen; s_endpgm
        let words = [0xf400_0280, 0xfa00_0010, 0xbe88_0302, 0xbe89_0303, 0xbe8b_03ff, 0x16204, 0xe030_2000, 0x8002_0001, 0xbf81_0000];
        let code = rdna::decode_program(&words).unwrap();
        for (lengths, want) in [(false, true), (true, false)] {
            let plan = rdna::analysis::analyze_opts(&code, 4, 0, true, lengths);
            let r = plan.resources.iter().find(|r| r.kind == rdna::analysis::ResKind::Buffer).unwrap();
            assert_eq!((r.open, fits(r)), (!want, want), "{r:?}");
        }
    }

    #[test]
    fn other_code_at_the_address_has_none_of_its_bits() {
        let (addr, old, new) = (0x7e57_0000_3000u64, 0xa1d, 0xbe7);
        note(addr, old, 2, false);
        assert_eq!(bits(addr, old), 1 << 2);
        assert_eq!(bits(addr, new), 0, "other code at the address");
        assert!(!known(addr, new, 2));
        let before = notes();
        note(addr, new, 4, false);
        assert!(notes() > before);
        assert_eq!(bits(addr, new), 1 << 4, "the new code's own note");
        assert_eq!(bits(addr, old), 0, "the old code's bits went with it");
        // Resources 0..4 of a plan: 2 written, 3 an image.
        let plan = fitting([true, true, false, false, true]);
        assert_eq!(plan, 0b10011);
        assert_eq!((1u64 << 2) & plan, 0, "resource 2, now written, is left out");
        assert_eq!(bits(addr, new) & plan, 1 << 4);
    }

    /// A title's table: committed pieces with a 64 KiB reservation between them, a slot read
    /// behind it.
    #[test]
    fn memory_behind_a_hole_is_found() {
        let base = 0x87f_0000_0000u64;
        let hole = base + 0x60_0000;
        let pieces = [(base, hole, true), (hole, hole + 0x1_0000, false), (hole + 0x1_0000, base + 0x10a_0000, true)];
        let end = base + 0x40000000u64 * 32;
        // The binding stops at the hole (`exec::mapping_run`); behind it is mapped.
        assert!(mapped_behind(hole, end, pieces.iter().copied().filter(|p| p.0 >= hole)));
        // Only the reservation behind: nothing to read.
        assert!(!mapped_behind(hole, end, pieces[1..2].iter().copied()));
        // Mapped, but past the buffer's range.
        assert!(!mapped_behind(hole, hole + 0x1_0000, pieces[2..].iter().copied()));
        // No hole at all: nothing behind.
        assert!(!mapped_behind(base + 0x10a_0000, end, std::iter::empty()));
    }

    /// A 'nothing behind' is asked once while the mappings stand, and again once they changed.
    #[test]
    fn an_answer_is_kept_while_the_mappings_stand() {
        let mut k = Kept::default();
        let range = (0x87f_0060_0000u64, 0x87f_0100_0000u64);
        assert!(!k.get((1, 1), range, || false));
        assert!(!k.get((1, 1), range, || panic!("asked again")));
        assert!(k.get((1, 1), (range.0, range.1 + 0x4000), || true), "another range is its own question");
        assert!(k.get((2, 1), range, || true), "memory mapped behind it since");
        assert!(!k.get((2, 2), range, || false), "a view changed");
    }

    /// A hole that appears after the first bind (the title reserves and commits as it goes): the
    /// first binds see one run and nothing is noted; once a reservation cuts the run, a later
    /// bind finds the memory behind it. (Each frame's binds go through the clamp again: reused
    /// bindings hold within a frame, `exec::bind_gens`.)
    #[test]
    fn a_hole_that_appears_later_is_found_then() {
        let base = 0x87f_0000_0000u64;
        let end = base + 0x100_0000;
        let whole = [(base, end, true)];
        let run_end = whole[0].1;
        assert!(!mapped_behind(run_end, end, std::iter::empty()), "one run to the end: no cut");
        let hole = base + 0xa0_0000;
        let later = [(base, hole, true), (hole, hole + 0x1_0000, false), (hole + 0x1_0000, end, true)];
        assert!(mapped_behind(hole, end, later.iter().copied().filter(|p| p.0 >= hole)));
    }

    /// The CP-write wait of a table's snapshot covers its mapped memory, not its declared range.
    #[test]
    fn the_wait_covers_the_mapped_part() {
        let base = 0x87f_0000_0000u64;
        let hole = base + 0x60_0000;
        let pieces = [(base, hole, true), (hole, hole + 0x1_0000, false), (hole + 0x1_0000, base + 0x10a_0000, true), (base + 0x10a_0000, base + 0x200_0000, false)];
        assert_eq!(mapped_len(base, 0x40000000u64 * 32, pieces), 0x10a_0000);
        assert_eq!(mapped_len(base, 0x1000, pieces), 0x1000, "inside the first piece");
        assert_eq!(mapped_len(base, 1 << 30, pieces[1..2].iter().copied()), 0, "a reservation alone");
        // Of many mappings only those at the end are looked at.
        let looked = std::cell::Cell::new(0);
        let many = (0..10_000u64).map(|i| (base + i * 0x1_0000, base + (i + 1) * 0x1_0000, i < 9_998)).inspect(|_| looked.set(looked.get() + 1));
        assert_eq!(mapped_len(base, 0x40000000u64 * 32, many), 9_998 * 0x1_0000);
        assert_eq!(looked.get(), 3);
    }

    #[test]
    fn a_noted_resource_is_read_through_the_page_table() {
        let (addr, h) = (0x8000_dead_0000, 0x5eed);
        assert_eq!(bits(addr, h), 0);
        note(addr, h, 3, true);
        note(addr, h, 3, true);
        note(addr, h, 70, false);
        assert_eq!(bits(addr, h), 1 << 3);
        assert!(known(addr, h, 3) && !known(addr, h, 2));
    }
}
