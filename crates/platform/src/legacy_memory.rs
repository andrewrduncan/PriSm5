//! Legacy private guest-memory host operations, including deferral under GPU imports.
//! Mixed-window policy remains behind explicit runtime hooks until its own extraction.
use crate::guestmem::{ChangeKind, GuestMemory, GuestMemoryHooks, MemError, VmObserver, readers_out, repaged, win_prot};
use crate::os::Win32::System::Memory::PAGE_READWRITE;
use crate::vm;
use parking_lot::Mutex;

fn last_error() -> u32 {
    unsafe { crate::os::Win32::Foundation::GetLastError() }
}

pub trait LegacyHostHooks {
    fn mixed(&self) -> bool;
    fn mixed_make(&self, a: u64, e: u64) -> Result<(), u32>;
    fn host_pieces(&self, a: u64, e: u64) -> impl Iterator<Item = (u64, u64)>;
    fn view_window(&self, a: u64) -> bool;
    fn views_on(&self) -> bool;
    fn mixed_window(&self) -> u64;
    fn mixed_view_release(&self, a: u64);
    fn private_parts(&self, a: u64, e: u64) -> Vec<(u64, u64)>;
    fn commit_retry(&self, a: u64, n: u64, prot: u32) -> bool;
}

/// (`host_calls_line`): [commits, ns, decommits, ns, decommits deferred
/// under GPU imports, protection changes, ns, unmap notes, ns].
pub static HOST_CALLS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
/// Adds a call and its time to HOST_CALLS[k], [k + 1].
pub fn note_host_call(observer: &impl VmObserver, k: usize, t0: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    HOST_CALLS[k].fetch_add(1, Relaxed);
    HOST_CALLS[k + 1].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    // (A long one, its waits for the guest memory's readers and armings
    // included, is a hitch cause.)
    observer.note_memory_hitch(t0, || ["a commit", "", "a decommit", "", "", "a protection change", "", "an unmap note"].get(k).copied().unwrap_or("a host memory call").to_string());
}

pub fn host_commit(observer: &impl VmObserver, hooks: &impl LegacyHostHooks, addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let t0 = std::time::Instant::now();
    observer.track_remapped(addr, size, ChangeKind::Commit);
    repaged(addr, size);
    if hooks.mixed() {
        hooks.mixed_make(addr, addr + size).map_err(MemError::HostFailure)?;
    }
    // Parts whose decommit was deferred are still committed with their old
    // contents: a new mapping starts zeroed, as after a decommit.
    let stale = cancel_deferred(addr, addr + size);
    // (Its parts, when long, are hitch causes of their own: `gpu::hitch`.)
    if !stale.is_empty() {
        let t = std::time::Instant::now();
        let _readers_out = readers_out(observer, "commit", addr, size);
        observer.note_memory_hitch(t, || format!("a commit of {addr:#x}+{size:#x} waiting for the guest memory's readers"));
        let t = std::time::Instant::now();
        for &(a, e) in &stale {
            for (a, e) in hooks.host_pieces(a, e).filter(|&(a, _)| !hooks.view_window(a)) {
                if vm::commit(a, e - a, PAGE_READWRITE).is_ok() {
                    unsafe { std::ptr::write_bytes(crate::guestspace::host(a) as *mut u8, 0, (e - a) as usize) };
                }
            }
        }
        observer.note_memory_hitch(t, || format!("a commit of {addr:#x}+{size:#x} zeroing {} bytes left by deferred decommits", stale.iter().map(|r| r.1 - r.0).sum::<u64>()));
    }
    // (Front end 4's held pages there released first: a commit resets their
    // protection.)
    observer.release_held(addr, size);
    let t = std::time::Instant::now();
    let _arm = observer.changing(addr, size);
    observer.note_memory_hitch(t, || format!("a commit of {addr:#x}+{size:#x} waiting for armings"));
    // Pages armed through the host read-write first: whether committing
    // already committed pages resets their protection is not ours to rely
    // on, and `settled` only clears their bits.
    let t = std::time::Instant::now();
    observer.disarm_hosted(addr, size);
    observer.note_memory_hitch(t, || format!("a commit of {addr:#x}+{size:#x}: its disarm"));
    let t = std::time::Instant::now();
    let mut ok = true;
    // (View windows are committed with their views.)
    for (a, e) in hooks.host_pieces(addr, addr + size).filter(|&(a, _)| !hooks.view_window(a)) {
        if vm::commit(a, e - a, win_prot(prot)).is_err() && !hooks.commit_retry(a, e - a, win_prot(prot)) {
            ok = false;
            break;
        }
    }
    observer.note_memory_hitch(t, || format!("a commit of {addr:#x}+{size:#x}: VirtualAlloc"));
    let t = std::time::Instant::now();
    observer.settled(addr, size);
    observer.note_memory_hitch(t, || format!("a commit of {addr:#x}+{size:#x}: its pages' states reset"));
    note_host_call(observer, 0, t0);
    if !ok { Err(MemError::HostFailure(last_error())) } else { Ok(()) }
}

/// Guest ranges [start, end) unmapped while a GPU import covered them: their
/// host pages stay committed until no import does (`retry_deferred`). A
/// decommit under an import that batches in flight still used lost the
/// device at level loads (the title unmaps memory it is done with inside
/// the 64 MiB windows the GPU imports; FINDINGS.md 2026-10-13).
static DEFERRED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
pub static DEFERRED_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// [deferred, decommitted later, mapped again first, bytes deferred].
pub static DEFERRED_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Decommits under GPU imports wait for them (`DS_DEFER_DECOMMIT=0`: at
/// once, as before; for A/B).
pub fn defer_decommits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DEFER_DECOMMIT").ok().as_deref() != Some("0"))
}

/// Removes [start, end) from the deferred decommits; the parts that were
/// deferred (still committed).
fn cancel_deferred(start: u64, end: u64) -> Vec<(u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if DEFERRED_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut d = DEFERRED.lock();
    let mut hit = Vec::new();
    let mut keep = Vec::with_capacity(d.len());
    for &(a, e) in d.iter() {
        if e <= start || end <= a {
            keep.push((a, e));
            continue;
        }
        hit.push((a.max(start), e.min(end)));
        if a < start {
            keep.push((a, start));
        }
        if end < e {
            keep.push((end, e));
        }
    }
    if !hit.is_empty() {
        DEFERRED_STATS[2].fetch_add(hit.len() as u64, Relaxed);
    }
    *d = keep;
    DEFERRED_LEN.store(d.len(), std::sync::atomic::Ordering::Release);
    hit
}

/// Decommits the deferred ranges no import covers any more (the GPU
/// completion thread, after freeing dropped imports).
pub fn retry_deferred<H: GuestMemoryHooks>(observer: &impl VmObserver, hooks: &impl LegacyHostHooks, mem: &crate::memlock::Lock<GuestMemory<H>>) {
    if crate::sections::on() {
        crate::sections::retry_deferred(|a, n, s| observer.import_in_use_in(a, n, s));
        return;
    }
    if hooks.views_on() {
        crate::sections::retry_deferred(|a, n, s| observer.import_in_use_in(a, n, s));
    }
    if DEFERRED_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    // The memory manager's lock: no mapping changes meanwhile.
    let _st = mem.lock();
    let mut d = DEFERRED.lock();
    let mut keep = Vec::new();
    for &(a, e) in d.iter() {
        if observer.import_in_use(a, e - a) {
            keep.push((a, e));
            continue;
        }
        let _readers_out = readers_out(observer, "late decommit", a, e - a);
        let _arm = observer.changing(a, e - a);
        for (a, e) in hooks.host_pieces(a, e) {
            let _ = vm::decommit(a, e - a);
        }
        // Their page states go with them, armed bits too: decommitted pages
        // still marked armed made a disarm over them and their armed
        // neighbours fail (FINDINGS.md 2026-10-27 night).
        observer.settled(a, e - a);
        DEFERRED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    *d = keep;
    DEFERRED_LEN.store(d.len(), std::sync::atomic::Ordering::Release);
}

pub fn host_decommit(observer: &impl VmObserver, hooks: &impl LegacyHostHooks, addr: u64, size: u64) {
    let t0 = std::time::Instant::now();
    // (Front end 4's held pages there: dropped, their pending words dead.)
    observer.drop_held(addr, size);
    observer.track_remapped(addr, size, ChangeKind::Decommit);
    repaged(addr, size);
    // View windows go now (their guest views: imports are of their aliases),
    // the private parts as below.
    let parts = if hooks.views_on() {
        let win = hooks.mixed_window();
        let mut w = addr & !(win - 1);
        while w < addr + size {
            if hooks.view_window(w) {
                hooks.mixed_view_release(w);
            }
            w += win;
        }
        hooks.private_parts(addr, addr + size)
    } else {
        vec![(addr, addr + size)]
    };
    let mut decommitted = false;
    for (addr, end) in parts {
        let size = end - addr;
        if defer_decommits() && observer.import_in_use(addr, size) {
            let mut d = DEFERRED.lock();
            d.push((addr, addr + size));
            DEFERRED_LEN.store(d.len(), std::sync::atomic::Ordering::Release);
            DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            DEFERRED_STATS[3].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            HOST_CALLS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let _readers_out = readers_out(observer, "decommit", addr, size);
        let _arm = observer.changing(addr, size);
        for (a, e) in hooks.host_pieces(addr, addr + size) {
            let _ = vm::decommit(a, e - a);
        }
        observer.settled(addr, size);
        decommitted = true;
    }
    // (Counted as before: deferred decommits are counted apart.)
    if decommitted {
        note_host_call(observer, 2, t0);
    }
}

pub fn host_protect(observer: &impl VmObserver, hooks: &impl LegacyHostHooks, addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let t0 = std::time::Instant::now();
    // Mirror mode: GPU-written dwords reach guest memory before its
    // protection changes (their pages' protections are restored first);
    // front end 4's held pages likewise (released first).
    observer.before_host_access(addr, size);
    observer.release_held(addr, size);
    observer.track_remapped(addr, size, ChangeKind::Protect);
    let _readers_out = readers_out(observer, "protection change", addr, size);
    let _arm = observer.changing(addr, size);
    let (mut failed, mut done) = (None, addr);
    for (a, e) in hooks.host_pieces(addr, addr + size) {
        if let Err(e) = vm::protect(a, e - a, win_prot(prot)) {
            failed = Some(e);
            break;
        }
        done = e;
    }
    // After the change (a failed one left armed pages armed).
    if done > addr {
        observer.settled(addr, done - addr);
    }
    note_host_call(observer, 5, t0);
    match failed { Some(e) => Err(MemError::HostFailure(e)), None => Ok(()) }
}
