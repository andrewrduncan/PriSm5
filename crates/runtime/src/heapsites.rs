//! `DS_HEAP_SITES=<min bytes>` (diagnosis): the host heap's live
//! allocations by allocation site (the requesting host frames), the largest
//! sites logged at intervals. Blocks of at least that many bytes are all
//! tracked, smaller ones one in `SAMPLE` addresses, each counted `SAMPLE`
//! times over (`tracked_at`), so a site's live bytes are whole. The
//! bookkeeping lives in one table of its own, made when the switch is on (no
//! heap use inside the allocator), under a spin lock; allocations made before
//! `main` read the variable go untracked, and frees of untracked blocks are
//! ignored.
//!
//! The sites are logged as offsets in the binary on Linux (`addr2line -e
//! prism5 -fi`), by name or as `prism5+offset` on Windows; then the live
//! blocks by size, and what the heap holds against what is in use.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

/// The smallest tracked size (0: off).
pub static MIN: AtomicUsize = AtomicUsize::new(0);

const FRAMES: usize = 14;
const SITES: usize = 1 << 16;
const PTRS: usize = 1 << 21;
const EMPTY: usize = 0;
const GONE: usize = 1;
/// Size classes of the report, by powers of four from 64 bytes: up to 64, 256, 1 K, 4 K, 16 K,
/// 64 K, 256 K, 1 M, and above.
const CLASSES: usize = 9;

/// The size class of a block of `size` bytes.
fn class(size: usize) -> usize {
    (0..CLASSES - 1).find(|&k| size <= 64 << (2 * k)).unwrap_or(CLASSES - 1)
}

#[derive(Clone, Copy)]
struct Site {
    hash: u64,
    frames: [usize; FRAMES],
    n: u32,
    live: u64,
    count: u64,
    allocs: u64,
}

const NO_SITE: Site = Site { hash: 0, frames: [0; FRAMES], n: 0, live: 0, count: 0, allocs: 0 };

struct Table {
    /// (pointer, size, site + 1).
    ptrs: [(usize, usize, u32); PTRS],
    sites: [Site; SITES],
    nsites: usize,
    /// Live by size (`class`): [blocks, bytes asked for, bytes the heap gave].
    classes: [[u64; 3]; CLASSES],
}

/// The table, made by `start` before anything is tracked (null: off). 58 MiB: as a static it was
/// promised by Windows in every session, the switch on or not. Read and written only under `LOCK`.
static T: AtomicPtr<Table> = AtomicPtr::new(std::ptr::null_mut());
static LOCK: AtomicBool = AtomicBool::new(false);
/// [allocations not tracked (tables full), frees of blocks not found].
static MISSED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn lock() {
    while LOCK.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        std::hint::spin_loop();
    }
}

fn unlock() {
    LOCK.store(false, Ordering::Release);
}

fn slot(p: usize) -> usize {
    (((p >> 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 21)) as usize
}

/// Blocks under the least tracked size are sampled, one in this many addresses.
const SAMPLE: u64 = 64;

/// How many blocks a tracked one of `size` bytes stands for.
fn weight(size: usize) -> u64 {
    if size < MIN.load(Ordering::Relaxed) { SAMPLE } else { 1 }
}

/// Whether the block of `size` bytes at `p` is tracked: by its size, or by its address (the
/// same answer when it is freed).
#[inline]
pub fn tracked_at(p: *mut u8, size: usize) -> bool {
    let m = MIN.load(Ordering::Acquire);
    m != 0 && (size >= m || ((p as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % SAMPLE == 0)
}

/// The C heap (glibc; the graphics driver's too): what its arenas and mappings hold, what is in
/// use, what they keep free.
#[cfg(target_os = "linux")]
fn c_heap() -> String {
    let m = unsafe { libc::mallinfo2() };
    let t = TRIMS.each_ref().map(|a| a.load(Ordering::Relaxed));
    format!("\n    glibc: arenas {} MiB, in use {} MiB, kept free {} MiB (top {} MiB), mapped alone {} MiB; trims {} (free {} MiB before them in all, longest {} us)", m.arena >> 20, m.uordblks >> 20, m.fordblks >> 20, m.keepcost >> 20, m.hblkhd >> 20, t[0], t[1] >> 20, t[2])
}

/// `trim_c_heap`: [trims, bytes kept free before them, longest us].
#[cfg(target_os = "linux")]
static TRIMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Every 30 s, while glibc keeps `TRIM_OVER` or more free in its arenas: their free pages go back
/// to the system (`malloc_trim`). glibc returns them only from the top of the main arena by
/// itself, so what the many threads' arenas freed stayed resident: Demon's Souls' RssAnon rose
/// 1.0 -> 1.9 GB in 11 minutes, 0.25 GB of it live, the rest kept free (leak1, 2026-12-19).
/// `DS_HEAP_TRIM=0`: off.
#[cfg(target_os = "linux")]
pub fn start_trim() {
    const TRIM_OVER: usize = 96 << 20;
    if std::env::var("DS_HEAP_TRIM").ok().as_deref() == Some("0") {
        return;
    }
    let _ = std::thread::Builder::new().name("heap-trim".into()).spawn(|| {
        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(30));
            let free = unsafe { libc::mallinfo2() }.fordblks;
            if free < TRIM_OVER {
                continue;
            }
            let anon = || std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix("RssAnon:")?.trim().strip_suffix(" kB")?.trim().parse::<u64>().ok())).unwrap_or(0) >> 10;
            let before = anon();
            let t = std::time::Instant::now();
            unsafe { libc::malloc_trim(0) };
            let us = t.elapsed().as_micros() as u64;
            let gone = before.saturating_sub(anon());
            let n = TRIMS[0].fetch_add(1, Ordering::Relaxed);
            TRIMS[1].fetch_add(free as u64, Ordering::Relaxed);
            TRIMS[2].fetch_max(us, Ordering::Relaxed);
            if n < 3 || n % 20 == 0 {
                let after = unsafe { libc::mallinfo2() };
                crate::info!("heap: trim {}: {} MiB kept free in glibc's arenas, RssAnon {before} MiB less {gone} in {us} us (arenas {} MiB, in use {} MiB)", n + 1, free >> 20, after.arena >> 20, after.uordblks >> 20);
            }
        }
    });
}

/// (Elsewhere: glibc's arenas are Linux's alone.)
#[cfg(not(target_os = "linux"))]
pub fn start_trim() {}

/// A tracked block was allocated at `p` (frames taken here).
#[cold]
pub fn note_alloc(p: *mut u8, size: usize) {
    if p.is_null() {
        return;
    }
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); FRAMES];
    let n = unsafe { crate::platform::os::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(2, FRAMES as u32, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in &frames[..n] {
        h = (h ^ *f as u64).wrapping_mul(0x100_0000_01b3);
    }
    let h = h | 1;
    let given = crate::heap::given(p, size);
    lock();
    let t = unsafe { &mut *T.load(Ordering::Relaxed) };
    // The site.
    let mut s = (h as usize) % SITES;
    let mut site = None;
    for _ in 0..SITES {
        if t.sites[s].hash == h {
            site = Some(s);
            break;
        }
        if t.sites[s].hash == 0 {
            let e = &mut t.sites[s];
            e.hash = h;
            e.n = n as u32;
            for (k, f) in frames[..n].iter().enumerate() {
                e.frames[k] = *f as usize;
            }
            t.nsites += 1;
            site = Some(s);
            break;
        }
        s = (s + 1) % SITES;
    }
    let Some(s) = site else {
        unlock();
        MISSED[0].fetch_add(1, Ordering::Relaxed);
        return;
    };
    // The block.
    let mut k = slot(p as usize);
    for _ in 0..PTRS {
        let e = &mut t.ptrs[k];
        if e.0 == EMPTY || e.0 == GONE {
            *e = (p as usize, size, s as u32 + 1);
            let st = &mut t.sites[s];
            let w = weight(size);
            st.live += size as u64 * w;
            st.count += w;
            st.allocs += w;
            let c = &mut t.classes[class(size)];
            c[0] += w;
            c[1] += size as u64 * w;
            c[2] += given as u64 * w;
            unlock();
            return;
        }
        k = (k + 1) % PTRS;
    }
    unlock();
    MISSED[0].fetch_add(1, Ordering::Relaxed);
}

/// A tracked block at `p` is freed (or moved by a reallocation).
#[cold]
pub fn note_free(p: *mut u8, size: usize) {
    let given = crate::heap::given(p, size);
    lock();
    let t = unsafe { &mut *T.load(Ordering::Relaxed) };
    let mut k = slot(p as usize);
    for _ in 0..PTRS {
        let e = t.ptrs[k];
        if e.0 == EMPTY {
            break;
        }
        if e.0 == p as usize {
            let st = &mut t.sites[e.2 as usize - 1];
            let w = weight(e.1);
            st.live = st.live.saturating_sub(e.1 as u64 * w);
            st.count = st.count.saturating_sub(w);
            let c = &mut t.classes[class(e.1)];
            for (have, less) in c.iter_mut().zip([1, e.1 as u64, given as u64]) {
                *have = have.saturating_sub(less * w);
            }
            // (Before an empty entry it can be empty too: searches end there.)
            t.ptrs[k] = if t.ptrs[(k + 1) % PTRS].0 == EMPTY { (EMPTY, 0, 0) } else { (GONE, 0, 0) };
            unlock();
            return;
        }
        k = (k + 1) % PTRS;
    }
    unlock();
    MISSED[1].fetch_add(1, Ordering::Relaxed);
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" {
    fn mi_stats_print_out(out: Option<unsafe extern "C" fn(*const std::ffi::c_char, *mut std::ffi::c_void)>, arg: *mut std::ffi::c_void);
}

#[cfg(not(target_os = "linux"))]
static MI_TEXT: parking_lot::Mutex<String> = parking_lot::Mutex::new(String::new());

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn mi_out(msg: *const std::ffi::c_char, _arg: *mut std::ffi::c_void) {
    if msg.is_null() {
        return;
    }
    let t = unsafe { std::ffi::CStr::from_ptr(msg) }.to_string_lossy();
    MI_TEXT.lock().push_str(&t);
}

/// Where this program is loaded (its symbols' offsets count from there).
#[cfg(target_os = "linux")]
fn image_base() -> u64 {
    let mut i: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(report as *const () as _, &mut i) } != 0 { i.dli_fbase as u64 } else { 0 }
}

/// mimalloc's own statistics (its OS-level lines: what it reserved,
/// committed, reset and purged).
#[cfg(not(target_os = "linux"))]
fn mi_lines() -> String {
    MI_TEXT.lock().clear();
    unsafe { mi_stats_print_out(Some(mi_out), std::ptr::null_mut()) };
    let t = std::mem::take(&mut *MI_TEXT.lock());
    t.lines()
        .filter(|l| ["reserved", "committed", "reset", "purged", "touched", "segments", "pages", "mmaps", "heap stats", "normal", "large", "huge", "malloc req", "process"].iter().any(|k| l.trim_start().starts_with(k)))
        .map(|l| format!("\n    mimalloc: {}", l.trim_end()))
        .collect()
}

/// The live blocks by size, one line.
fn by_size(classes: &[[u64; 3]; CLASSES]) -> String {
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let line: Vec<String> = classes
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let to = if k + 1 < CLASSES { format!("up to {}", 64usize << (2 * k)) } else { "above".into() };
            format!("{to}: {} blocks, {:.1} MiB asked, {:.1} given", c[0], mib(c[1]), mib(c[2]))
        })
        .collect();
    format!("\n    by size: {}", line.join("; "))
}

/// Logs the largest sites by live bytes.
pub fn report() {
    const TOP: usize = 60;
    let mut top = [NO_SITE; TOP];
    let (mut live, mut count, nsites, classes);
    {
        lock();
        let t = unsafe { &*T.load(Ordering::Relaxed) };
        live = 0u64;
        count = 0u64;
        nsites = t.nsites;
        classes = t.classes;
        for s in t.sites.iter().filter(|s| s.hash != 0) {
            live += s.live;
            count += s.count;
            // (Insertion into the sorted top list.)
            if s.live > top[TOP - 1].live {
                let mut i = TOP - 1;
                while i > 0 && top[i - 1].live < s.live {
                    top[i] = top[i - 1];
                    i -= 1;
                }
                top[i] = *s;
            }
        }
        unlock();
    }
    let mut out = format!(
        "heap sites: {:.2} GiB live in {count} blocks (all of at least {} bytes, one in {SAMPLE} below) over {nsites} sites ({} not tracked, {} frees not found); the largest:",
        live as f64 / (1u64 << 30) as f64,
        MIN.load(Ordering::Relaxed),
        MISSED[0].load(Ordering::Relaxed),
        MISSED[1].load(Ordering::Relaxed)
    );
    for s in top.iter().filter(|s| s.hash != 0 && s.live > 0) {
        #[cfg(target_os = "linux")]
        {
            let at: Vec<String> = s.frames[..s.n as usize].iter().map(|&f| format!("{:x}", (f as u64).wrapping_sub(image_base()))).collect();
            out.push_str(&format!("\n    site {:016x} {:.1} MiB {} blocks {} allocated @ {}", s.hash, s.live as f64 / (1u64 << 20) as f64, s.count, s.allocs, at.join(" ")));
            continue;
        }
        // (The frames past the allocator's own.)
        #[cfg(not(target_os = "linux"))]
        {
        let names: Vec<String> = s.frames[..s.n as usize].iter().map(|&f| crate::exception::host_symbol(f as u64)).filter(|n| !(n.contains("alloc::") || n.contains("GuardedAlloc") || n.contains("heap::") || n.contains("mi_") || n.contains("__rust"))).take(7).collect();
        out.push_str(&format!("\n    {:.1} MiB in {} blocks ({} allocated): {}", s.live as f64 / (1u64 << 20) as f64, s.count, s.allocs, names.join(" < ")));
        }
    }
    out.push_str(&by_size(&classes));
    #[cfg(target_os = "linux")]
    out.push_str(&c_heap());
    #[cfg(windows)]
    {
        let given: u64 = classes.iter().map(|c| c[2]).sum();
        out.push_str(&crate::mem::heap_commit().map_or("\n    the heap: not mimalloc, not counted".to_string(), |held| format!("\n    the heap holds {} MiB, {} MiB of it in live blocks, {} MiB kept free", held >> 20, given >> 20, held.saturating_sub(given) >> 20)));
        out.push_str(&mi_lines());
    }
    crate::info!("{out}");
}

/// Reads `DS_HEAP_SITES` and starts the reporting thread.
pub fn start() {
    let Some(min) = std::env::var("DS_HEAP_SITES").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0) else { return };
    // (All zeros is the empty table: no block, no site.)
    let table = unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::new::<Table>()) } as *mut Table;
    if table.is_null() {
        crate::warn!("heap sites: no memory for the table; not tracked");
        return;
    }
    T.store(table, Ordering::Relaxed);
    MIN.store(min, Ordering::Release);
    crate::info!("heap sites: tracking live host allocations of at least {min} bytes, one in {SAMPLE} of the smaller ones (DS_HEAP_SITES)");
    let _ = std::thread::Builder::new().name("heap-sites".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(if cfg!(target_os = "linux") { 30 } else { 20 }));
            report();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tracked blocks count by site and size while they live, and leave nothing when freed; a
    /// block below the least size counts for the ones the sample leaves out.
    #[test]
    fn live_blocks_count_by_size() {
        assert_eq!([1, 64, 65, 4096, 1 << 20, (1 << 20) + 1].map(class), [0, 0, 1, 3, 7, 8]);
        let table = unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::new::<Table>()) } as *mut Table;
        T.store(table, Ordering::Relaxed);
        // (Every block of the test's sizes by hand: MIN stays 0, so no other thread's are noted
        // and each counts once.)
        let mut blocks: Vec<Vec<u8>> = [100usize, 5000, 2 << 20].iter().map(|&n| Vec::with_capacity(n)).collect();
        for b in &mut blocks {
            note_alloc(b.as_mut_ptr(), b.capacity());
        }
        let now = || unsafe { (*table).classes };
        assert_eq!((now()[1][..2].to_vec(), now()[4][..2].to_vec(), now()[8][..2].to_vec()), (vec![1, 100], vec![1, 5000], vec![1, 2 << 20]));
        assert!(now().iter().all(|c| c[2] >= c[1]), "a block holds what was asked for");
        assert!(by_size(&now()).contains("up to 256: 1 blocks"));
        for b in &mut blocks {
            note_free(b.as_mut_ptr(), b.capacity());
        }
        assert_eq!(now(), [[0; 3]; CLASSES]);
        assert!(unsafe { (*table).ptrs.iter().all(|e| e.0 != blocks[0].as_ptr() as usize) });
        assert_eq!(MISSED[1].load(Ordering::Relaxed), 0);
    }
}
