//! Direct memory imported once (`DS_IMPORT_ONCE=1`, Linux, section-backed memory).
//!
//! All of the title's direct memory is one memory file whose offset is the physical address
//! (`sections`), and no page a GPU import holds is ever punched out of it (`sections::give_back`
//! keeps what the dma-bufs pin; a host-pointer import turns it off). So each chunk of the file is
//! imported for the GPU once, through a view of the port's own that is never unmapped or
//! protected, and the guest page table is pointed at the chunk holding a page's physical
//! address: a remap changes table entries and makes no driver call.
//!
//! Without it, the windows a remap drops are imported again one by one on the thread that
//! meets the drop (`exec::reimport_dropped`): 13,142 in 5.95 s at a quit to the title, and
//! 47,000 in 91 s at a level load (2026-12-02: the freezes).
//!
//! The title's thread changes the entries with its mappings (`mapped`, `unmapped`), under
//! `mem::MEM`, which every mapping change holds throughout; other threads that make entries
//! (`repoint`) look the mappings up and queue the update under it too. So an entry for a mapping
//! that goes is followed by that change's own update, never the reverse. (2026-12-02: the GPU's
//! threads did this at every remap they met, waiting for the lock that the title's threads held:
//! page checks in hitches rose from 0.9 to 5.5 s in six minutes of play.)
//!
//! Addresses outside the table's span (its directory's) are pointed at too, and as they are
//! mapped: a helper imports the chunks they need (`late`). Programs that compute addresses read
//! there with no binding that would import the memory, and a page the table lacks reads 0. (GTA
//! VI maps its streamed models at 0x400_0000_0000 up in pieces of 64 KiB; its culling programs
//! read 2 billion times through unmapped pages in six minutes, one page a flip being imported
//! after the fact, and culled every mesh: 2026-12-18.)

use rdna::translate::{PT_BASE, PT_END, PT_PAGE_SHIFT, PT_SPACE};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const CHUNK: u64 = 32 << 20;
const PAGE: u64 = 1 << PT_PAGE_SHIFT;
/// A chunk's import failed: not tried again.
const FAILED: u64 = 1;

/// [chunks imported, ns importing, failures, repoints, pages repointed, written runs passed,
/// dropped windows repointed, ns repoints waited for `MEM`, the title's updates].
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Whether the title asks for it (`on`: whether it is in use).
pub(super) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(unix) && std::env::var("DS_IMPORT_ONCE").is_ok_and(|v| v == "1"))
}

/// The pool serves the guest page table.
pub fn on() -> bool {
    wanted() && crate::sections::on() && super::pagetable::made() && !super::exec::DEVICE_LOST.load(Ordering::Relaxed)
}

/// Device address of each chunk (0: not imported, `FAILED`).
static CHUNKS: [AtomicU64; (crate::mem::DMEM_SIZE / CHUNK) as usize] = [const { AtomicU64::new(0) }; (crate::mem::DMEM_SIZE / CHUNK) as usize];
static IMPORTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
/// The buffer over each imported chunk (never freed), by the chunk's number.
static BUFFERS: parking_lot::Mutex<Vec<(u64, super::hal::Buffer)>> = parking_lot::Mutex::new(Vec::new());

/// Pages of the table led to by the pool or a window over them: one bit a page, changed with
/// the updates that change the entries (`pagetable`, under its queue's lock).
static BITS: std::sync::OnceLock<Box<[AtomicU64]>> = std::sync::OnceLock::new();

fn bits() -> &'static [AtomicU64] {
    BITS.get_or_init(|| (0..((PT_END - PT_BASE) >> PT_PAGE_SHIFT).div_ceil(64)).map(|_| AtomicU64::new(0)).collect())
}

/// Table pages [first, first+n) are mapped by the pool (`set`) or left the table.
pub(super) fn note(first: u64, n: u64, set: bool) {
    if !wanted() {
        return;
    }
    let b = bits();
    let (mut p, end) = (first, first + n);
    while p < end {
        let k = (64 - p % 64).min(end - p);
        let mask = (u64::MAX >> (64 - k)) << (p % 64);
        match set {
            true => b[(p / 64) as usize].fetch_or(mask, Ordering::AcqRel),
            false => b[(p / 64) as usize].fetch_and(!mask, Ordering::AcqRel),
        };
        p += k;
    }
}

/// The end of the run of mapped table pages from guest `a`'s on, at most `hi` (`a`: none).
fn run_end(a: u64, hi: u64) -> u64 {
    if a < PT_BASE || hi > PT_END || a >= hi {
        return a;
    }
    let b = bits();
    let (mut p, end) = ((a - PT_BASE) >> PT_PAGE_SHIFT, (hi - PT_BASE).div_ceil(PAGE));
    while p < end {
        let left = 64 - p % 64;
        let ones = (!(b[(p / 64) as usize].load(Ordering::Acquire) >> (p % 64))).trailing_zeros() as u64;
        p += ones.min(left);
        if ones < left {
            break;
        }
    }
    (PT_BASE + (p.min(end) << PT_PAGE_SHIFT)).clamp(a, hi)
}

/// Whether the table leads to guest [a, hi) already or does after its mappings are looked up:
/// the end of the part from `a` on that it does.
pub(super) fn written(a: u64, hi: u64) -> u64 {
    let mut e = run_end(a, hi);
    if e == a {
        // (Nothing cleared: other memory's entries lead to its windows.)
        repoint(a, hi - a, None);
        e = run_end(a, hi);
    }
    if e > a {
        STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    e
}

/// The device address of physical [phys, ..) in its chunk and the bytes left in it, imported
/// when `make` (a driver call: never under `MEM`).
fn chunk(phys: u64, make: bool) -> Option<(u64, u64)> {
    let i = (phys / CHUNK) as usize;
    let c = CHUNKS.get(i)?;
    let mut dev = c.load(Ordering::Acquire);
    if dev == 0 && make {
        let _g = IMPORTING.lock();
        dev = c.load(Ordering::Acquire);
        if dev == 0 {
            dev = import(i as u64).unwrap_or_else(|e| {
                STATS[2].fetch_add(1, Ordering::Relaxed);
                crate::warn!("gpu: direct memory {:#x}+{CHUNK:#x} not imported once: {e}", i as u64 * CHUNK);
                FAILED
            });
            c.store(dev, Ordering::Release);
        }
    }
    (dev > FAILED).then(|| (dev + phys % CHUNK, CHUNK - phys % CHUNK))
}

fn import(i: u64) -> Result<u64, String> {
    audit_start();
    fill_start();
    let t = std::time::Instant::now();
    let usage = super::hal::BufUsage::STORAGE | super::hal::BufUsage::TRANSFER_SRC | super::hal::BufUsage::TRANSFER_DST;
    let at = crate::sections::dmem_view()? + i * CHUNK;
    let (buffer, _mem, va) = super::hal::import_guest(at, CHUNK, usage)?;
    super::hal::note_gpu_range(buffer, va, CHUNK, || format!("direct memory {:#x}+{CHUNK:#x}", i * CHUNK));
    if va == 0 {
        return Err("no device address".into());
    }
    BUFFERS.lock().push((i, buffer));
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    super::hitch::note_since(super::hitch::Kind::Mirror, t, || format!("direct memory chunk {i} imported once"));
    Ok(va)
}

/// The direct mappings of guest [a, e), clipped: (guest, bytes, physical address).
fn direct(st: &crate::mem::MappingRead, a: u64, e: u64) -> Vec<(u64, u64, u64)> {
    st.overlapping(a, e)
        .filter(|v| v.kind == crate::mem::VmaKind::Direct && v.prot != 0)
        .map(|v| {
            let (s, t) = (v.start.max(a), v.end().min(e));
            (s, t - s, v.phys + (s - v.start))
        })
        .collect()
}

/// Where the GPU reaches guest page `p` in a chunk imported here: the chunk's buffer and the offset
/// in it. None: not direct memory, or its chunk is not imported. (The caller's `st` keeps the
/// mapping as it is; the buffer is never freed.)
pub(super) fn place(st: &crate::mem::MappingRead, p: u64) -> Option<(super::hal::Buffer, u64)> {
    let &(_, n, phys) = direct(st, p, p + PAGE).first()?;
    if n != PAGE || chunk(phys, false)?.1 < PAGE {
        return None;
    }
    let buffer = BUFFERS.lock().iter().find(|b| b.0 == phys / CHUNK)?.1;
    Some((buffer, phys % CHUNK))
}

/// `direct` pieces cut at chunk ends, each with its device address; those of chunks not
/// imported are left out.
fn pieces(list: &[(u64, u64, u64)], mut dev: impl FnMut(u64) -> Option<(u64, u64)>) -> Vec<(u64, u64, u64)> {
    let mut out = Vec::new();
    for &(mut g, mut n, mut p) in list {
        while n > 0 {
            let k = (CHUNK - p % CHUNK).min(n);
            if let Some((d, _)) = dev(p) {
                out.push((g, k, d));
            }
            (g, n, p) = (g + k, n - k, p + k);
        }
    }
    out
}

/// The chunks of the direct memory guest [a, e) maps now, imported where they are not (a driver
/// call: with neither `MEM` nor the import list held).
pub(super) fn import_direct(a: u64, e: u64) {
    let (a, e) = (a & !(PAGE - 1), e.min(PT_SPACE).next_multiple_of(PAGE));
    if a < e {
        let need = direct(&crate::mem::mapping_read(), a, e);
        pieces(&need, |p| chunk(p, true));
    }
}

/// `repoint` under the caller's `MEM`, the other pages of [a, a+n) leaving the table in the same
/// update: a chunk not imported yet (`import_direct`) leaves its pages without an entry.
pub(super) fn repoint_under(st: &crate::mem::MappingRead, a: u64, n: u64) {
    let (a, e) = (a & !(PAGE - 1), a.saturating_add(n).min(PT_SPACE).next_multiple_of(PAGE));
    if a >= e {
        return;
    }
    let maps = pieces(&direct(st, a, e), |p| chunk(p, false));
    super::pagetable::repoint(a, e - a, &maps);
    STATS[3].fetch_add(1, Ordering::Relaxed);
    STATS[4].fetch_add(maps.iter().map(|m| m.1 / PAGE).sum(), Ordering::Relaxed);
}

/// Points the table at the direct memory guest [a, a+n) maps now. The ranges pointed at go to `covered`.
pub(super) fn repoint(a: u64, n: u64, covered: Option<&mut Vec<(u64, u64)>>) {
    let (a, e) = (a & !(PAGE - 1), a.saturating_add(n).min(PT_SPACE).next_multiple_of(PAGE));
    if a >= e {
        return;
    }
    // The chunks needed, imported before the lock is taken for the entries.
    let t = std::time::Instant::now();
    let need = direct(&crate::mem::mapping_read(), a, e);
    let waited = t.elapsed();
    pieces(&need, |p| chunk(p, true));
    let t = std::time::Instant::now();
    let st = crate::mem::mapping_read();
    STATS[7].fetch_add((waited + t.elapsed()).as_nanos() as u64, Ordering::Relaxed);
    let maps = pieces(&direct(&st, a, e), |p| chunk(p, false));
    super::pagetable::repoint(a, 0, &maps);
    drop(st);
    STATS[3].fetch_add(1, Ordering::Relaxed);
    STATS[4].fetch_add(maps.iter().map(|m| m.1 / PAGE).sum(), Ordering::Relaxed);
    if let Some(c) = covered {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        c.extend(maps.iter().map(|m| (m.0, m.0 + m.1)));
    }
}

pub(crate) fn mapped_event(event: &gpu_backend::MapEvent<'_>) {
    if event.kind == gpu_backend::MappingKind::Direct && event.protection != 0 {
        mapped(event.range.start, event.range.size, event.physical);
    }
}

/// The title mapped direct memory `phys` at guest [a, a+n) (under `MEM`): its entries, those in
/// chunks not imported yet left to the helper. (Until 2026-12-18 only outside the table's span,
/// inside it they were left to their first use: GTA VI's render heap, once moved into the mirror,
/// had 29,000 written pages a run without an entry when the write-back came to them.)
pub(crate) fn mapped(a: u64, n: u64, phys: u64) {
    if !on() || a >= PT_SPACE {
        return;
    }
    STATS[8].fetch_add(1, Ordering::Relaxed);
    let mut missing = false;
    let maps = pieces(&[(a, n, phys)], |p| chunk(p, false).or_else(|| {
        // (Not those whose import failed.)
        missing |= CHUNKS.get((p / CHUNK) as usize).is_some_and(|c| c.load(Ordering::Acquire) == 0);
        None
    }));
    super::pagetable::repoint(a, 0, &maps);
    if missing {
        late(&[(a, a + n)]);
    }
}

/// The title unmapped guest [a, e) (under `MEM`): its pages leave the table.
pub(crate) fn unmapped(a: u64, e: u64) {
    if on() && a < PT_SPACE {
        STATS[8].fetch_add(1, Ordering::Relaxed);
        super::pagetable::repoint(a, e - a, &[]);
    }
}

/// Whether any of guest [a, e) is outside the table's span.
fn outside(a: u64, e: u64) -> bool {
    a < PT_BASE || e > PT_END
}

/// Ranges whose chunks the helper is to import and point the table at.
static LATE: (parking_lot::Mutex<Vec<(u64, u64)>>, parking_lot::Condvar) = (parking_lot::Mutex::new(Vec::new()), parking_lot::Condvar::new());

/// Hands ranges to the helper (started by the first; it takes `MEM` itself, so callers may hold it).
pub(super) fn late(ranges: &[(u64, u64)]) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    LATE.0.lock().extend_from_slice(ranges);
    LATE.1.notify_one();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("dmem-late".into()).spawn(|| loop {
            let mut list = {
                let mut g = LATE.0.lock();
                while g.is_empty() {
                    LATE.1.wait(&mut g);
                }
                std::mem::take(&mut *g)
            };
            list.sort_unstable();
            for (a, e) in merged(&list) {
                if super::exec::DEVICE_LOST.load(Ordering::Relaxed) {
                    return;
                }
                // (In parts: the mapping lock is held for each.)
                let mut x = a;
                while x < e {
                    let n = (e - x).min(2 * CHUNK);
                    repoint(x, n, None);
                    x += n;
                }
            }
        });
    });
}

/// Sorted ranges, those that touch made one.
fn merged(list: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &(a, e) in list {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(e),
            _ => out.push((a, e)),
        }
    }
    out
}

/// The table was made: the direct memory mapped until now, whose `mapped` came before there was a
/// table (on a thread of its own: whoever made the table may hold `MEM`). Inside its span too: left
/// to its first use there, GTA VI's programs read 21 million times through pages at 0x701b...
/// that had no entry yet, while its opening loaded (Metal, 2026-12-27).
pub(super) fn sync() {
    if !wanted() || !crate::sections::on() {
        return;
    }
    let _ = std::thread::Builder::new().name("dmem-sync".into()).spawn(|| {
        let list: Vec<(u64, u64)> = {
            let st = crate::mem::mapping_read();
            direct(&st, 0, PT_SPACE).into_iter().map(|(g, n, _)| (g, g + n)).collect()
        };
        if !list.is_empty() {
            late(&merged(&list));
        }
    });
}

/// Imports every chunk on a thread of its own (the first import starts it) where the host heap
/// has room for all of them twice: otherwise each is imported at its first use, ~7 ms then.
fn fill_start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    if !super::hal::host_budget().is_some_and(|(used, budget)| budget.saturating_sub(used) >= 2 * crate::mem::DMEM_SIZE) {
        return;
    }
    let _ = std::thread::Builder::new().name("dmem-fill".into()).spawn(|| {
        for i in 0..CHUNKS.len() as u64 {
            if super::exec::DEVICE_LOST.load(Ordering::Relaxed) {
                return;
            }
            chunk(i * CHUNK, true);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    });
}

/// Whether guest [a, e) has usable memory the pool's entries do not lead to.
pub(super) fn other_memory(a: u64, e: u64) -> bool {
    crate::mem::mapping_read().overlapping(a, e).any(|v| {
        let usable = v.kind != crate::mem::VmaKind::Reserved && v.prot != 0;
        let (s, t) = (v.start.max(a), v.end().min(e));
        if usable && outside(s, t) {
            // (No bits there: direct memory in imported chunks has its entries, `mapped`.)
            let led = v.kind == crate::mem::VmaKind::Direct && pieces(&[(s, t - s, v.phys + (s - v.start))], |p| chunk(p, false)).iter().map(|m| m.1).sum::<u64>() == t - s;
            return !led;
        }
        usable && run_end(s, t) < t
    })
}

/// Diagnosis (`pagetable::audit_outside`): the entries the pages of guest [a, a+n) should have now
/// (0: no direct memory in an imported chunk).
pub(super) fn entries(a: u64, n: u64) -> Vec<u64> {
    let mut v = vec![0; (n / PAGE) as usize];
    let list = direct(&crate::mem::mapping_read(), a, a + n);
    for (g, n, dev) in pieces(&list, |p| chunk(p, false)) {
        for k in 0..n / PAGE {
            v[((g - a) / PAGE + k) as usize] = dev + k * PAGE;
        }
    }
    v
}

/// Diagnosis: the 2 MiB blocks outside the table's span that hold direct memory.
pub(super) fn outside_blocks() -> std::collections::BTreeSet<u64> {
    let st = crate::mem::mapping_read();
    let all = direct(&st, 0, PT_BASE).into_iter().chain(direct(&st, PT_END, PT_SPACE));
    all.flat_map(|(g, n, _)| (g >> rdna::translate::PT_DIR_SHIFT)..=((g + n - 1) >> rdna::translate::PT_DIR_SHIFT)).collect()
}

/// Direct memory's physical address behind device address `d`, if a chunk holds it.
pub(super) fn phys_of(d: u64) -> Option<u64> {
    CHUNKS.iter().enumerate().find_map(|(i, c)| {
        let dev = c.load(Ordering::Acquire);
        (dev > FAILED && (dev..dev + CHUNK).contains(&d)).then(|| i as u64 * CHUNK + (d - dev))
    })
}

/// Whether device [va, va+len) lies in a chunk imported here. Its memory is never freed, so entries
/// leading there never lead into freed memory, whichever window had the same address: a window over
/// one piece of direct memory is bound into the chunk's own memory (`vk::hostmem::dmabuf`) and has
/// the address the pool's entries lead to.
pub(super) fn holds(va: u64, len: u64) -> bool {
    in_a_chunk(CHUNKS.iter().map(|c| c.load(Ordering::Acquire)), va, len)
}

fn in_a_chunk(mut chunks: impl Iterator<Item = u64>, va: u64, len: u64) -> bool {
    chunks.any(|dev| dev > FAILED && va >= dev && va.saturating_add(len) <= dev + CHUNK)
}

#[cfg(test)]
#[test]
fn a_range_is_held_by_the_chunk_it_lies_in_whole() {
    let dev = 0xffff_8010_0000_0000u64;
    // (One not imported, one whose import failed, one that is there.)
    let held = |va, len| in_a_chunk([0, FAILED, dev].into_iter(), va, len);
    assert!(held(dev, CHUNK) && held(dev + CHUNK - PAGE, PAGE));
    assert!(!held(dev - PAGE, 2 * PAGE) && !held(dev + CHUNK - PAGE, 2 * PAGE), "past an end of it");
    assert!(!held(dev + CHUNK, PAGE) && !held(0, PAGE) && !held(FAILED, PAGE), "in none");
}

/// GTA VI, 2026-12-29: a window over one piece of direct memory has the address of the pool's chunk;
/// a wider one of its own address replaces it and the pool's entries are written again. At the first
/// one's free they look as if they led into it, and the window listed there is no excuse for them.
/// The chunk is; a window of memory of its own keeps being cleared.
#[cfg(test)]
#[test]
fn the_pools_entries_outlive_a_window_at_the_same_address() {
    use super::pagetable::{leading_ranges_with, Leads};
    let (guest, len, chunk) = (0x404_45f0_0000u64, 0x10_0000u64, 0xffff_8010_0000_0000u64);
    let old = chunk + 0xed_0000;
    let wider = |a: u64| (guest..guest + len + 0x2_0000).contains(&a).then_some((guest, guest + len + 0x2_0000, 0xffff_801e_e664_0000));
    let held = |va| in_a_chunk([chunk].into_iter(), va, len);
    let mut leads = Leads::new();
    leads.set(guest, guest + len, old);
    assert_eq!(leading_ranges_with(&leads, old, len, wider), [(guest, guest + len)], "all of them would be cleared");
    assert!(held(old), "but the pool holds that memory");
    let own = 0xffff_8020_0000_0000u64;
    leads.set(guest, guest + len, own);
    assert_eq!(leading_ranges_with(&leads, own, len, wider), [(guest, guest + len)]);
    assert!(!held(own), "freed with its window: cleared as before");
}

/// `DS_POOL_AUDIT=<s>` (diagnosis): the whole table against the mappings every that many
/// seconds (`exec::pt_audit`).
pub(super) fn audit_start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    let Some(s) = std::env::var("DS_POOL_AUDIT").ok().and_then(|v| v.parse::<u64>().ok()).filter(|s| *s > 0) else { return };
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new().name("pool-audit".into()).spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(s));
        if super::exec::DEVICE_LOST.load(Ordering::Relaxed) {
            return;
        }
        crate::info!("pool audit: {}", super::exec::pt_audit());
    });
}

/// Status part.
pub fn line() -> String {
    if !wanted() {
        return String::new();
    }
    let s = STATS.each_ref().map(|v| v.load(Ordering::Relaxed));
    format!(
        "    direct memory imported once (`DS_IMPORT_ONCE`, {}): {} chunks of {} MiB in {} ms, {} failed; {} repoints of {} pages, {} dropped windows repointed, {} written runs passed without an import; the title's own updates {}, repoints' waits for the memory table {} ms\n",
        if on() { "on" } else { "not in use" }, s[0], CHUNK >> 20, s[1] / 1_000_000, s[2], s[3], s[4], s[6], s[5], s[8], s[7] / 1_000_000
    )
}

/// Guest mappings unmapped while unfinished GPU work writes them: their
/// physical pages (section offset) and the batch: with section-backed memory
/// those writes land in the pages wherever they are mapped next
/// (`section_commit` waits for the batch with `DS_PHYS_WAIT=1`). Counts:
/// [unmapped with writes pending, of them direct, mapped again while
/// pending, waits that ended in time].
static PENDING_REUSE: parking_lot::Mutex<Vec<(bool, u64, u64, u64, u64)>> = parking_lot::Mutex::new(Vec::new());
pub static PENDING_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn phys_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::mem::env_is("DS_PHYS_WAIT", "1"))
}

pub(crate) fn unmapping_event(event: &gpu_backend::UnmapEvent<'_>) {
    use gpu_backend::MappingKind;
    let v = &event.mapping;
    if !matches!(v.kind, MappingKind::Direct | MappingKind::Flexible) {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let Some(seq) = crate::gpu::exec::pending_writes(v.range.start, v.range.size) else { return };
    let direct = v.kind == MappingKind::Direct;
    let n = PENDING_STATS[0].fetch_add(1, Relaxed);
    if direct {
        PENDING_STATS[1].fetch_add(1, Relaxed);
    }
    if n < 16 {
        crate::info!(
            "mem: {:?} {:#x}+{:#x} '{}' unmapped while batch {seq} (completed up to {}) writes it",
            v.kind,
            v.range.start,
            v.range.size,
            v.name,
            crate::gpu::exec::completed_seq()
        );
    }
    if crate::sections::on() {
        let off = if direct { v.physical } else { v.section_offset };
        let mut g = PENDING_REUSE.lock();
        let done = crate::gpu::exec::completed_seq();
        g.retain(|e| e.3 > done);
        if g.len() < 4096 {
            g.push((direct, off, v.range.size, seq, v.range.start));
        }
    }
}

/// A new mapping of section pages [off, off+size) (`direct`: direct memory,
/// else anonymous): GPU work still writing them through an earlier mapping
/// is counted, and waited for with `DS_PHYS_WAIT=1` (at most 250 ms).
pub(crate) fn mapped_over_gpu_writes(addr: u64, size: u64, direct: bool, off: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let hit = {
        let mut g = PENDING_REUSE.lock();
        if g.is_empty() {
            return;
        }
        let done = crate::gpu::exec::completed_seq();
        g.retain(|e| e.3 > done);
        g.iter().filter(|e| e.0 == direct && e.1 < off + size && off < e.1 + e.2).max_by_key(|e| e.3).copied()
    };
    let Some((_, o, n, seq, va)) = hit else { return };
    let k = PENDING_STATS[2].fetch_add(1, Relaxed);
    let waited = phys_wait() && crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(250));
    if waited {
        PENDING_STATS[3].fetch_add(1, Relaxed);
    }
    if k < 16 {
        crate::info!(
            "mem: {} {off:#x}+{size:#x} mapped at {addr:#x} while batch {seq} still writes {o:#x}+{n:#x} through its previous mapping at {va:#x}{}",
            if direct { "direct memory" } else { "anonymous memory" },
            if phys_wait() { if waited { " (waited for it)" } else { " (wait timed out)" } } else { "" }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cut_at_chunks_and_skip_missing() {
        let dev = |p: u64| (p / CHUNK != 1).then(|| (0x1_0000_0000 + p, 0));
        let got = pieces(&[(0x10_0000_0000, 3 * CHUNK, CHUNK / 2)], dev);
        let g = 0x10_0000_0000;
        // Chunk 0's second half, (chunk 1 missing), chunk 2, chunk 3's first half.
        assert_eq!(got, vec![
            (g, CHUNK / 2, 0x1_0000_0000 + CHUNK / 2),
            (g + CHUNK / 2 + CHUNK, CHUNK, 0x1_0000_0000 + 2 * CHUNK),
            (g + CHUNK / 2 + 2 * CHUNK, CHUNK / 2, 0x1_0000_0000 + 3 * CHUNK),
        ]);
    }

    #[test]
    fn touching_ranges_merge() {
        assert_eq!(merged(&[(1, 3), (3, 5), (4, 4), (7, 9)]), vec![(1, 5), (7, 9)]);
        assert!(merged(&[]).is_empty());
    }

    #[test]
    fn runs_follow_the_bits() {
        unsafe { std::env::set_var("DS_IMPORT_ONCE", "1") };
        let at = PT_BASE + 100 * PAGE;
        assert_eq!(run_end(at, at + 300 * PAGE), at);
        note(100, 200, true);
        assert_eq!(run_end(at, at + 300 * PAGE), at + 200 * PAGE);
        assert_eq!(run_end(at + 3 * PAGE, at + 9 * PAGE), at + 9 * PAGE);
        assert_eq!(run_end(at + 8, at + 2 * PAGE - 4), at + 2 * PAGE - 4);
        note(164, 1, false);
        assert_eq!(run_end(at, at + 300 * PAGE), at + 64 * PAGE);
        assert_eq!(run_end(at + 64 * PAGE, at + 300 * PAGE), at + 64 * PAGE);
        // Outside the table: never.
        assert_eq!(run_end(PT_BASE - PAGE, PT_BASE), PT_BASE - PAGE);
        assert_eq!(run_end(PT_END - PAGE, PT_END + PAGE), PT_END - PAGE);
    }
}
