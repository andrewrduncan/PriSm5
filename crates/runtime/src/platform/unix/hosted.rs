//! Page arming on Linux, in-process (on by default; `DS_LINUX_ARMING=0` turns it off). Pages the
//! GPU writes stay unarmed on Linux (`fe2::arm_gpu`): arming them too flickered textures for the
//! first ~30 s of a level (2026-11-26); without them, two watched Palace runs showed none and
//! measured 36.5 fps against 34.5 with arming off (2026-11-28).
//!
//! Windows arms guest pages through a debugger-host process: a fault handled inside the process
//! overwrites the 128 bytes below the faulting thread's stack pointer, where the title's leaf
//! functions keep values (`hosted.rs`). Linux has no such hazard: the kernel skips the red zone
//! when it builds a signal frame, and prism5's handlers run on alternate stacks. So the same
//! interface is served here by the process itself:
//!
//! - `arm` sets the pages' bits, then makes them read-only (`arm_noaccess`: no-access). A
//!   write to one raises SIGSEGV; the handler (`linux_fault`, async-signal-safe: atomics and
//!   one mprotect) makes the page read-write, clears its bit and posts it in a ring, and the
//!   access runs again. Front end 2 drains the ring (`drain_faults`) and treats those pages
//!   as written.
//! - `disarm` makes armed pages read-write first and clears their bits after, so a read-only
//!   page never lacks its bit (its write would reach the other handlers). `forget` (after a
//!   mapping change, which set the protection itself) only clears bits.
//! - Remaps exclude the handler through `resident`'s signal-reader gate (`signal_admit`); a
//!   fault refused there goes to the fault service thread (`service_fault`), which waits.
//! - A page armed and not faulted since needs no take for front end 2's checks
//!   (`fe2::word_ok`): what makes arming worth it. Async uffd write protection stays the
//!   tracker underneath: an armed page's write, once allowed, also marks it written there.
//!
//! - Held pages (`hold_by_host`, front end 2's C4) are no-access while their newest words lie in
//!   video memory. The handler leaves a fault on one to the fault service, which has a thread of
//!   its own wait for the release (`wait_released`); the faulting thread sleeps meanwhile and
//!   then runs its access again. Nothing but a release or a mapping change opens a held page.
use parking_lot::{Condvar, Mutex, ReentrantMutex, ReentrantMutexGuard};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

pub const HOLD_RUNS: usize = 1024;
const PAGE: u64 = 4096;
/// Pages per leaf of the bitmap (128 MiB of guest space), as on Windows (`leaf_end`).
const LEAF_PAGES: u64 = 1 << 15;
const LEAF_WORDS: usize = (LEAF_PAGES / 64) as usize;
const L1: usize = ((crate::mem::GUEST_END - crate::mem::GUEST_BASE) / PAGE / LEAF_PAGES) as usize;
/// Fault ring entries.
const RING: usize = 1 << 16;

#[derive(Clone, Copy, Debug)]
pub struct HeldRequest {
    pub page: u64,
    pub write: bool,
    pub suspended: bool,
    pub rip: u64,
    pub tid: u32,
    pub stamp: i64,
}

struct Leaf {
    words: [AtomicU64; LEAF_WORDS],
    /// The held ones of them (their armed bit stays set beside it).
    held: [AtomicU64; LEAF_WORDS],
}

static L1_TABLE: [AtomicPtr<Leaf>; L1] = [const { AtomicPtr::new(std::ptr::null_mut()) }; L1];
/// Bits cleared so far per leaf (`leaf_events`), and in all.
static LEAF_EVENTS: [AtomicU64; L1] = [const { AtomicU64::new(0) }; L1];
static ALL_EVENTS: AtomicU64 = AtomicU64::new(0);
/// The fault ring: entry = page | 1 (written) | 2 (posted), 0 while free; the faulting rip.
static RING_PAGES: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];
static RING_RIPS: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];
static HEAD: AtomicU64 = AtomicU64::new(0);
static TAIL: AtomicU64 = AtomicU64::new(0);
/// [faults answered in the handler, by the service, refused (remap: service), arms, armed pages,
/// disarms, mprotect failures, ring overflows].
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const F_SIGNAL: usize = 0;
const F_SERVICE: usize = 1;
const F_REFUSED: usize = 2;
const S_ARMS: usize = 3;
const S_ARMED_PAGES: usize = 4;
const S_DISARMS: usize = 5;
const S_FAILED: usize = 6;
const S_OVERFLOW: usize = 7;

static ARM: ReentrantMutex<()> = ReentrantMutex::new(());

fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LINUX_ARMING").ok().as_deref() != Some("0"))
}

/// Whether pages are armed (front end 2 then arms, and its checks pass armed pages).
pub fn on() -> bool {
    #[cfg(target_os = "macos")]
    return false;
    #[cfg(not(target_os = "macos"))]
    { wanted() && crate::platform::write_watch::enabled() }
}

pub fn init() {
    if wanted() {
        crate::info!("Linux page arming: {} (in-process write faults)", if on() { "on" } else { "off: needs the async write watch" });
    }
}

pub fn wants_host() -> bool {
    false
}

#[inline]
fn in_range(a: u64) -> bool {
    (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&a)
}

#[inline]
fn leaf_of(a: u64) -> usize {
    ((a - crate::mem::GUEST_BASE) / PAGE / LEAF_PAGES) as usize
}

/// The word and mask of page `a`'s bit; with `create`, its leaf made (never in signal context).
#[inline]
fn bit(a: u64, create: bool) -> Option<(&'static AtomicU64, u64)> {
    if !in_range(a) {
        return None;
    }
    let slot = &L1_TABLE[leaf_of(a)];
    let mut leaf = slot.load(Ordering::Acquire);
    if leaf.is_null() {
        if !create {
            return None;
        }
        let fresh = Box::into_raw(Box::new(Leaf { words: [const { AtomicU64::new(0) }; LEAF_WORDS], held: [const { AtomicU64::new(0) }; LEAF_WORDS] }));
        leaf = match slot.compare_exchange(std::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => fresh,
            Err(other) => {
                drop(unsafe { Box::from_raw(fresh) });
                other
            }
        };
    }
    let page = (a - crate::mem::GUEST_BASE) / PAGE % LEAF_PAGES;
    let leaf: &'static Leaf = unsafe { &*leaf };
    Some((&leaf.words[(page / 64) as usize], 1u64 << (page % 64)))
}

/// The word and mask of page `a`'s held bit, if its leaf exists (async-signal-safe).
#[inline]
fn held_bit(a: u64) -> Option<(&'static AtomicU64, u64)> {
    if !in_range(a) {
        return None;
    }
    let leaf = L1_TABLE[leaf_of(a)].load(Ordering::Acquire);
    if leaf.is_null() {
        return None;
    }
    let page = (a - crate::mem::GUEST_BASE) / PAGE % LEAF_PAGES;
    let leaf: &'static Leaf = unsafe { &*leaf };
    Some((&leaf.held[(page / 64) as usize], 1u64 << (page % 64)))
}

#[inline]
fn is_armed(a: u64) -> bool {
    bit(a, false).is_some_and(|(w, m)| w.load(Ordering::Acquire) & m != 0)
}

fn mprotect(a: u64, n: u64, prot: i32) -> bool {
    unsafe { crate::platform::sys::mprotect( a, n, prot) == 0 }
}

/// Clears the bits of [lo, hi) (counting a leaf event per leaf touched); the pages' protection
/// is the caller's.
fn clear_bits(lo: u64, hi: u64) {
    let mut last = usize::MAX;
    let mut a = lo;
    while a < hi {
        let Some((w, m)) = bit(a, false) else {
            a = leaf_end(a).min(hi);
            continue;
        };
        if w.fetch_and(!m, Ordering::AcqRel) & m != 0 {
            STATS[S_ARMED_PAGES].fetch_sub(1, Ordering::Relaxed);
            let leaf = leaf_of(a);
            if leaf != last {
                LEAF_EVENTS[leaf].fetch_add(1, Ordering::AcqRel);
                ALL_EVENTS.fetch_add(1, Ordering::AcqRel);
                last = leaf;
            }
        }
        a += PAGE;
    }
}

/// Pages held now.
static HELD_PAGES: AtomicU64 = AtomicU64::new(0);
/// Fault answers under way that make a page writable (`answering`).
static ANSWERING: AtomicU64 = AtomicU64::new(0);
/// Somebody serves the requests (`set_held_served`): nothing is held before.
static HELD_SERVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Faults on held pages not yet taken by the release thread, and its call.
static REQUESTS: Mutex<Vec<HeldRequest>> = Mutex::new(Vec::new());
static REQUESTED: Condvar = Condvar::new();
/// The waits for a release: [page, the wait's number, released since]. (Told by the release itself:
/// a page held again before its waiter woke looks as if it had never been released.)
static WAITERS: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());
static RELEASED: Condvar = Condvar::new();
/// Waits for a release: [count, total ns, longest ns]; holds given up because a fault answer
/// was still under way, runs refused because a page of theirs was no longer armed.
static HELD_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static HOLDS_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether page `a`'s newest words lie in video memory (async-signal-safe).
#[inline]
pub fn held(a: u64) -> bool {
    HELD_PAGES.load(Ordering::SeqCst) != 0 && held_bit(a).is_some_and(|(w, m)| w.load(Ordering::SeqCst) & m != 0)
}
pub fn page_held(a: u64) -> bool {
    held(a)
}
pub fn held_pages() -> u64 {
    HELD_PAGES.load(Ordering::Relaxed)
}

/// Runs `f`, which makes page `a` writable for a write fault, unless the page is held (None).
/// A hold sets its bits first and waits for the answers under way: one that began before is
/// over before the page is closed, one that begins later sees the bit. Async-signal-safe.
#[inline]
pub fn answering<T>(a: u64, f: impl FnOnce() -> T) -> Option<T> {
    ANSWERING.fetch_add(1, Ordering::SeqCst);
    let r = if held(a) { None } else { Some(f()) };
    ANSWERING.fetch_sub(1, Ordering::SeqCst);
    r
}

/// Clears the held bits of [lo, hi) and wakes the threads that wait for them.
fn clear_held(lo: u64, hi: u64) {
    if HELD_PAGES.load(Ordering::SeqCst) == 0 {
        return;
    }
    let mut n = 0;
    let mut a = lo;
    while a < hi {
        let Some((w, m)) = held_bit(a) else {
            a = leaf_end(a).min(hi);
            continue;
        };
        n += (w.fetch_and(!m, Ordering::SeqCst) & m != 0) as u64;
        a += PAGE;
    }
    if n != 0 {
        HELD_PAGES.fetch_sub(n, Ordering::SeqCst);
        for w in WAITERS.lock().iter_mut().filter(|w| (lo..hi).contains(&w.0)) {
            w.2 = true;
        }
        RELEASED.notify_all();
    }
}
pub fn splitting(_lo: u64, _hi: u64) {}
pub fn set_held_answered() {}
pub fn set_held_served(on: bool) {
    HELD_SERVED.store(on, Ordering::Release);
}
pub fn set_word_mode() {}

/// Holds off every other arm and disarm (re-entrant).
pub fn arm_lock() -> ReentrantMutexGuard<'static, ()> {
    ARM.lock()
}
pub fn try_arm_lock_for(d: std::time::Duration) -> Option<ReentrantMutexGuard<'static, ()>> {
    ARM.try_lock_for(d)
}

/// Arms guest [base, base+len) (whole pages) against writes: bits set, then read-only.
pub fn arm(base: u64, len: u64) -> Result<(), String> {
    arm_as(base, len, libc::PROT_READ)
}

/// Arms guest [base, base+len) against any access: bits set, then no-access.
pub fn arm_noaccess(base: u64, len: u64) -> Result<(), String> {
    arm_as(base, len, libc::PROT_NONE)
}

fn arm_as(base: u64, len: u64, prot: i32) -> Result<(), String> {
    if !on() {
        return Err("Linux page arming is off (DS_LINUX_ARMING=0)".into());
    }
    let _lock = arm_lock();
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE));
    if lo < crate::mem::GUEST_BASE || hi > crate::mem::GUEST_END || hi <= lo {
        return Err(format!("{lo:#x}..{hi:#x}: outside the guest range"));
    }
    let mut newly = Vec::new();
    for a in (lo..hi).step_by(PAGE as usize) {
        let (w, m) = bit(a, true).expect("inside the guest range");
        if w.fetch_or(m, Ordering::AcqRel) & m == 0 {
            newly.push(a);
        }
    }
    STATS[S_ARMED_PAGES].fetch_add(newly.len() as u64, Ordering::Relaxed);
    // Only the pages this call armed are protected, run by run. A page armed before is
    // read-only already, unless a write fault on it was answered after its bit was looked at
    // above (`answer`, in the signal handler, takes no lock): then it is read-write with its bit
    // cleared, and protecting it again left it read-only with no bit, every later write to it
    // faulting and retried without end (a preparation tour, 2026-12-02: 47.6 million faults on
    // one address in 3 minutes, the game hung).
    let mut i = 0;
    while i < newly.len() {
        let mut j = i + 1;
        while j < newly.len() && newly[j] == newly[j - 1] + PAGE {
            j += 1;
        }
        let (a, e) = (newly[i], newly[j - 1] + PAGE);
        if !mprotect(a, e - a, prot) {
            let err = std::io::Error::last_os_error();
            STATS[S_FAILED].fetch_add(1, Ordering::Relaxed);
            // (This call's pages go back: mprotect stops at the first hole, having changed the
            // mappings before it, so they are made read-write again, then their bits cleared (a
            // set bit on a writable page would pass its writes unseen). Pages armed before keep
            // theirs.)
            for &a in &newly[i..] {
                if mprotect(a, PAGE, libc::PROT_READ | libc::PROT_WRITE) || std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOMEM) {
                    clear_bits(a, a + PAGE);
                }
            }
            return Err(format!("mprotect {a:#x}+{:#x}: {err}", e - a));
        }
        i = j;
    }
    STATS[S_ARMS].fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn hold(_base: u64, _len: u64) -> Result<(), String> {
    Err("unarmed pages are held only through the Windows host".into())
}

/// Holds `runs` (whole pages, armed): no-access from here on, each access waiting for the
/// release. Per run: true held. A run with a page no longer armed is refused (a write came
/// since the caller looked), and all of them when fault answers do not end within 1 ms.
pub fn hold_by_host(runs: &[(u64, u64)]) -> Vec<bool> {
    let mut out = vec![false; runs.len()];
    if !on() || !HELD_SERVED.load(Ordering::Acquire) {
        return out;
    }
    let _lock = arm_lock();
    for (o, &(lo, hi)) in out.iter_mut().zip(runs) {
        *o = lo < hi && lo % PAGE == 0 && hi % PAGE == 0 && (lo..hi).step_by(PAGE as usize).all(|a| is_armed(a) && !held(a));
        if *o {
            // (Counted before the bits are set: `held` asks the count first.)
            HELD_PAGES.fetch_add((hi - lo) / PAGE, Ordering::SeqCst);
            for a in (lo..hi).step_by(PAGE as usize) {
                let (w, m) = held_bit(a).expect("an armed page has its leaf");
                w.fetch_or(m, Ordering::SeqCst);
            }
        }
    }
    let t = std::time::Instant::now();
    let mut quiet = true;
    while ANSWERING.load(Ordering::SeqCst) != 0 {
        if t.elapsed() > std::time::Duration::from_millis(1) {
            quiet = false;
            HOLDS_REFUSED[0].fetch_add(1, Ordering::Relaxed);
            break;
        }
        std::hint::spin_loop();
    }
    for (o, &(lo, hi)) in out.iter_mut().zip(runs) {
        if !*o {
            continue;
        }
        // (A write answered before the bits were seen: the page is writable, its words newer
        // than video memory's. Not held.)
        let armed = quiet && (lo..hi).step_by(PAGE as usize).all(is_armed);
        if armed && mprotect(lo, hi - lo, libc::PROT_NONE) {
            continue;
        }
        *o = false;
        HOLDS_REFUSED[1].fetch_add(1, Ordering::Relaxed);
        if armed {
            // (It stops at the first hole, the pages before it closed: read-only again.)
            for a in (lo..hi).step_by(PAGE as usize) {
                mprotect(a, PAGE, libc::PROT_READ);
            }
        }
        clear_held(lo, hi);
    }
    out
}

/// The end of the 128 MiB of guest space holding `a` (`leaf_events`' unit).
#[inline]
pub fn leaf_end(a: u64) -> u64 {
    let leaf = PAGE * LEAF_PAGES;
    crate::mem::GUEST_BASE + ((a.max(crate::mem::GUEST_BASE) - crate::mem::GUEST_BASE) / leaf + 1) * leaf
}

/// Armed bits cleared so far in the 128 MiB holding `a`: unchanged, no armed page there lost
/// its bit.
#[inline]
pub fn leaf_events(a: u64) -> u64 {
    if !on() || !in_range(a) {
        return 0;
    }
    LEAF_EVENTS[leaf_of(a)].load(Ordering::Acquire)
}

/// The same over all guest memory, counted after the leaf's own.
#[inline]
pub fn all_leaf_events() -> u64 {
    if on() { ALL_EVENTS.load(Ordering::Acquire) } else { 0 }
}

/// Disarms guest [base, base+len): armed pages read-write first, then their bits cleared, run
/// by run (pages not armed keep their protection).
pub fn disarm(base: u64, len: u64) {
    if !on() {
        return;
    }
    let _lock = arm_lock();
    let lo = (base & !(PAGE - 1)).max(crate::mem::GUEST_BASE);
    let hi = base.saturating_add(len).next_multiple_of(PAGE).min(crate::mem::GUEST_END);
    let mut a = lo;
    while a < hi {
        let Some((w, _)) = bit(a, false) else {
            a = leaf_end(a);
            continue;
        };
        let i = (a - crate::mem::GUEST_BASE) / PAGE % 64;
        let rest = w.load(Ordering::Acquire) >> i;
        if rest == 0 {
            a += (64 - i) * PAGE;
            continue;
        }
        a += rest.trailing_zeros() as u64 * PAGE;
        if a >= hi {
            break;
        }
        // (A held page stays held: whoever holds it puts its words back first.)
        if held(a) {
            a += PAGE;
            continue;
        }
        let mut e = a + PAGE;
        while e < hi && is_armed(e) && !held(e) {
            e += PAGE;
        }
        if mprotect(a, e - a, libc::PROT_READ | libc::PROT_WRITE) {
            clear_bits(a, e);
            STATS[S_DISARMS].fetch_add(1, Ordering::Relaxed);
        } else if STATS[S_FAILED].fetch_add(1, Ordering::Relaxed) < 8 {
            crate::warn!("Linux arming: disarming {a:#x}+{:#x} failed ({}): its pages stay armed", e - a, std::io::Error::last_os_error());
        }
        a = e;
    }
}

/// The armed bits of the 64 pages from `a` (a multiple of 64 pages from the guest range's
/// start): bit i for page a + 4096 * i.
#[inline]
pub fn armed_word(a: u64) -> u64 {
    if !on() {
        return 0;
    }
    bit(a, false).map_or(0, |(w, _)| w.load(Ordering::Acquire))
}

/// Whether every page of guest [base, base+len) is armed.
pub fn all_armed(base: u64, len: u64) -> bool {
    if !on() {
        return false;
    }
    let (lo, hi) = (base & !(PAGE - 1), (base + len.max(1)).next_multiple_of(PAGE));
    (lo..hi).step_by(PAGE as usize).all(is_armed)
}

/// Disarms guest [base, base+len) if a page of it is armed (kernel copies and imports need
/// writable pages).
pub fn disarm_if_armed(base: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE).min(crate::mem::GUEST_END));
    let mut a = lo.max(crate::mem::GUEST_BASE);
    while a < hi {
        let end = leaf_end(a).min(hi);
        if bit(a, false).is_some() && (a..end).step_by(PAGE as usize).any(is_armed) {
            disarm(a, end - a);
        }
        a = end;
    }
}

pub fn armed(a: u64) -> bool {
    on() && is_armed(a)
}

/// Guest [base, base+len) changed its mapping or protection: no longer armed (bits cleared,
/// protection left as the change set it).
pub fn forget(base: u64, len: u64) {
    if !on() {
        return;
    }
    let lo = (base & !(PAGE - 1)).max(crate::mem::GUEST_BASE);
    let hi = base.saturating_add(len).next_multiple_of(PAGE).min(crate::mem::GUEST_END);
    if lo < hi {
        clear_bits(lo, hi);
        clear_held(lo, hi);
    }
}

/// Posts page `page`'s fault (async-signal-safe).
fn post(page: u64, write: bool, rip: u64) {
    let h = HEAD.fetch_add(1, Ordering::AcqRel);
    let i = (h % RING as u64) as usize;
    RING_RIPS[i].store(rip, Ordering::Relaxed);
    if RING_PAGES[i].swap(page | write as u64 | 2, Ordering::AcqRel) != 0 {
        // (An entry the reader had not taken yet: overwritten, so faults were lost.)
        STATS[S_OVERFLOW].fetch_add(1, Ordering::Relaxed);
    }
}

/// Ends page `addr`'s arming for an access fault: read-write, then its bit cleared and the
/// fault posted. Async-signal-safe (atomics and one mprotect). False: not an armed page.
fn answer(addr: u64, write: bool, rip: u64) -> bool {
    let page = addr & !(PAGE - 1);
    answering(page, || answer_armed(page, write, rip)).unwrap_or(false)
}

fn answer_armed(page: u64, write: bool, rip: u64) -> bool {
    let Some((w, m)) = bit(page, false) else { return false };
    if w.load(Ordering::Acquire) & m == 0 {
        return false;
    }
    if !mprotect(page, PAGE, libc::PROT_READ | libc::PROT_WRITE) {
        return false;
    }
    // (Two threads faulting on one page both make it writable; the one clearing the bit posts.)
    if w.fetch_and(!m, Ordering::AcqRel) & m != 0 {
        STATS[S_ARMED_PAGES].fetch_sub(1, Ordering::Relaxed);
        LEAF_EVENTS[leaf_of(page)].fetch_add(1, Ordering::AcqRel);
        ALL_EVENTS.fetch_add(1, Ordering::AcqRel);
        post(page, write, rip);
    }
    true
}

/// The SIGSEGV handler's arming path (async-signal-safe): a fault on an armed page, answered
/// here unless a remap holds the signal readers out (then the fault service, `service_fault`).
pub fn linux_fault(addr: u64, write: bool, rip: u64) -> bool {
    if !on() || !in_range(addr) || !is_armed(addr & !(PAGE - 1)) {
        return false;
    }
    if !crate::gpu::resident::signal_admit_page(addr & !(PAGE - 1)) {
        STATS[F_REFUSED].fetch_add(1, Ordering::Relaxed);
        REFUSED_AT.with(|t| t.set(now_ns()));
        return false;
    }
    let ok = answer(addr, write, rip);
    crate::gpu::resident::signal_leave();
    if ok {
        STATS[F_SIGNAL].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

thread_local! {
    /// When this thread's last fault was refused during a remap (0: none waiting).
    static REFUSED_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
/// Refused faults' wait for the service: [count, total ns, longest ns].
pub static REFUSED_WAIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { crate::platform::sys::clock_gettime( libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// The signal handler is done with a fault (async-signal-safe): a refused one's wait counted.
pub fn refused_done() {
    let at = REFUSED_AT.with(|t| t.replace(0));
    if at != 0 {
        let ns = now_ns().saturating_sub(at);
        REFUSED_WAIT[0].fetch_add(1, Ordering::Relaxed);
        REFUSED_WAIT[1].fetch_add(ns, Ordering::Relaxed);
        REFUSED_WAIT[2].fetch_max(ns, Ordering::Relaxed);
    }
}

/// The fault service thread's arming path (outside signal context; may wait for a remap).
pub fn service_fault(addr: u64, write: bool, rip: u64) -> bool {
    if !on() || !in_range(addr) {
        return false;
    }
    let _mapping = crate::gpu::resident::arm_guard();
    let ok = answer(addr, write, rip);
    if ok {
        STATS[F_SERVICE].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

/// Waits until page `addr` was released, whether or not it is held again by then, on a thread of the fault service for the one that
/// touched it (outside signal context). False: it was not held.
pub fn wait_released(addr: u64, write: bool, rip: u64) -> bool {
    let page = addr & !(PAGE - 1);
    if !held(page) {
        return false;
    }
    let stamp = now_ns();
    static NUMBER: AtomicU64 = AtomicU64::new(0);
    let number = NUMBER.fetch_add(1, Ordering::Relaxed);
    let mut asked = None;
    let mut g = WAITERS.lock();
    // (`held` is asked under the lock: a release that comes after it finds this wait listed.)
    g.push((page, number, false));
    while held(page) && !g.iter().any(|w| w.1 == number && w.2) {
        // (Asked again now and then: a release that failed leaves its pages held.)
        if asked.is_none_or(|t: std::time::Instant| t.elapsed() > std::time::Duration::from_millis(250)) {
            asked = Some(std::time::Instant::now());
            REQUESTS.lock().push(HeldRequest { page, write, suspended: false, rip, tid: 0, stamp: stamp as i64 });
            REQUESTED.notify_all();
        }
        RELEASED.wait_for(&mut g, std::time::Duration::from_millis(50));
    }
    g.retain(|w| w.1 != number);
    drop(g);
    let ns = now_ns().saturating_sub(stamp);
    HELD_WAITS[0].fetch_add(1, Ordering::Relaxed);
    HELD_WAITS[1].fetch_add(ns, Ordering::Relaxed);
    HELD_WAITS[2].fetch_max(ns, Ordering::Relaxed);
    true
}

/// The faults on held pages since the last call.
pub fn take_held(out: &mut Vec<HeldRequest>) {
    out.append(&mut REQUESTS.lock());
}
/// Waits up to `ms` for such a fault; whether there is one.
pub fn wait_held(ms: u32) -> bool {
    let mut g = REQUESTS.lock();
    if g.is_empty() {
        REQUESTED.wait_for(&mut g, std::time::Duration::from_millis(ms as u64));
    }
    !g.is_empty()
}

/// The held pages of guest [base, base+len) have their newest words in guest memory (put there
/// by the caller): read-write, then their bits cleared. The pages released.
pub fn release(base: u64, len: u64) -> Result<u64, String> {
    let _lock = arm_lock();
    let lo = (base & !(PAGE - 1)).max(crate::mem::GUEST_BASE);
    let hi = base.saturating_add(len).next_multiple_of(PAGE).min(crate::mem::GUEST_END);
    let (mut a, mut n) = (lo, 0);
    while a < hi {
        if !held(a) {
            a += PAGE;
            continue;
        }
        let mut e = a + PAGE;
        while e < hi && held(e) {
            e += PAGE;
        }
        if !mprotect(a, e - a, libc::PROT_READ | libc::PROT_WRITE) {
            return Err(format!("mprotect {a:#x}+{:#x}: {} (those pages stay held; {n} released)", e - a, std::io::Error::last_os_error()));
        }
        released_bits(a, e - a);
        n += (e - a) / PAGE;
        a = e;
    }
    Ok(n)
}

/// Held pages of guest [base, base+len) the caller made read-write itself (under `arm_lock`):
/// their bits cleared, the waiting threads woken.
pub fn released_bits(base: u64, len: u64) {
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE).min(crate::mem::GUEST_END));
    clear_bits(lo, hi);
    clear_held(lo, hi);
}

/// Its thread wakes by itself once the page is no longer held: the wait until now (ns).
pub fn resume_waiter(r: &HeldRequest) -> Result<u64, String> {
    Ok(now_ns().saturating_sub(r.stamp as u64))
}

/// The faults answered since the last call: (page, a write, the faulting instruction); false
/// when faults were lost (treat all armed pages as touched).
pub fn drain_faults(out: &mut Vec<(u64, bool, u64)>) -> bool {
    if !on() {
        return true;
    }
    let head = HEAD.load(Ordering::Acquire);
    let mut tail = TAIL.load(Ordering::Acquire);
    let mut lost = head.saturating_sub(tail) > RING as u64;
    if lost {
        tail = head - RING as u64;
    }
    while tail < head {
        let i = (tail % RING as u64) as usize;
        let e = RING_PAGES[i].load(Ordering::Acquire);
        if e == 0 {
            // (Claimed by a fault not yet posted: taken next time.)
            break;
        }
        let rip = RING_RIPS[i].load(Ordering::Relaxed);
        RING_PAGES[i].store(0, Ordering::Release);
        out.push((e & !(PAGE - 1), e & 1 != 0, rip));
        tail += 1;
    }
    TAIL.store(tail, Ordering::Release);
    if STATS[S_OVERFLOW].swap(0, Ordering::AcqRel) != 0 {
        lost = true;
    }
    !lost
}

pub fn drain(out: &mut Vec<u64>) -> bool {
    let mut v = Vec::new();
    let ok = drain_faults(&mut v);
    out.extend(v.into_iter().map(|(p, _, _)| p));
    ok
}

/// Write faults on armed pages answered so far.
pub fn faults() -> u64 {
    STATS[F_SIGNAL].load(Ordering::Relaxed) + STATS[F_SERVICE].load(Ordering::Relaxed)
}

pub fn status() -> String {
    if !on() {
        return "Linux page arming off (DS_LINUX_ARMING=0)".into();
    }
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    let w = HELD_WAITS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let held = if HELD_SERVED.load(Ordering::Relaxed) {
        format!(
            "; held pages {} now, {} waits for a release, {:.1} ms in all, {:.2} ms at most; holds given up {}, runs refused {}",
            held_pages(), w[0], w[1] as f64 / 1e6, w[2] as f64 / 1e6, HOLDS_REFUSED[0].load(Ordering::Relaxed), HOLDS_REFUSED[1].load(Ordering::Relaxed)
        )
    } else {
        String::new()
    };
    format!(
        "Linux page arming: {} armed pages now; {} arms, {} disarms, {} failures; faults answered {} in the handler, {} by the service ({} refused during remaps, waiting {:.1} ms in all, {:.2} ms at most; {} let through during remaps, outside their range); {} ring overflows{held}",
        s(S_ARMED_PAGES), s(S_ARMS), s(S_DISARMS), s(S_FAILED), s(F_SIGNAL), s(F_SERVICE), s(F_REFUSED),
        REFUSED_WAIT[1].load(Ordering::Relaxed) as f64 / 1e6, REFUSED_WAIT[2].load(Ordering::Relaxed) as f64 / 1e6,
        crate::gpu::resident::REMAP_OUTSIDE.load(Ordering::Relaxed), s(S_OVERFLOW)
    )
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    const HELD_TEST: &str = "hosted::tests::a_held_page_keeps_its_threads_until_its_words_are_back";

    /// A stuck fault handler or scoped worker cannot unwind its way out. Bound the
    /// isolated process instead, preserving its last phase and reaping all its threads.
    fn held_child(limit: std::time::Duration, stall: bool) -> Result<(std::process::ExitStatus, String), String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("prism5-held-test-{}-{}.log", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let file = std::fs::File::create(&path).map_err(|e| format!("{HELD_TEST}: log: {e}"))?;
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", HELD_TEST, "--nocapture"])
            .env("PRISM5_HELD_TEST", "1").env("DS_SECTIONS", "1").env("DS_RESIDENT", "0")
            .env_remove("DS_LINUX_ARMING").env_remove("DS_LINUX_WRITE_WATCH")
            .stdout(file.try_clone().unwrap()).stderr(file);
        if stall { command.env("PRISM5_HELD_TEST_STALL", "1"); } else { command.env_remove("PRISM5_HELD_TEST_STALL"); }
        let mut child = command.spawn().map_err(|e| format!("{HELD_TEST}: spawn: {e}"))?;
        let end = std::time::Instant::now() + limit;
        let (status, timed_out) = loop {
            match child.try_wait() {
                Ok(Some(status)) => break (status, false),
                Ok(None) if std::time::Instant::now() < end => std::thread::sleep(std::time::Duration::from_millis(10)),
                result => {
                    let _ = child.kill();
                    let status = child.wait().map_err(|e| format!("{HELD_TEST}: reap: {e}"))?;
                    if let Err(e) = result { return Err(format!("{HELD_TEST}: wait: {e}")); }
                    break (status, true);
                }
            }
        };
        let said = std::fs::read(&path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let _ = std::fs::remove_file(path);
        if timed_out { Err(format!("{HELD_TEST}: exceeded {limit:?} deadline; child killed and reaped ({status})\n{said}")) }
        else { Ok((status, said)) }
    }

    #[test]
    fn a_stalled_held_page_test_is_killed_and_named() {
        let error = held_child(std::time::Duration::from_secs(2), true).expect_err("the parked child must time out");
        assert!(error.contains(HELD_TEST) && error.contains("deadline") && error.contains("killed and reaped"), "{error}");
    }

    /// Threads read and write pages while others are held and released over and over: no access
    /// passes a held page, no write is lost, every waiting thread goes on. In a process of its
    /// own (the fault handlers and the write watch are process-wide).
    #[test]
    fn a_held_page_keeps_its_threads_until_its_words_are_back() {
        if std::env::var_os("PRISM5_HELD_TEST").is_none() {
            let (status, said) = held_child(std::time::Duration::from_secs(30), false).unwrap_or_else(|e| panic!("{e}"));
            assert!(status.success(), "{HELD_TEST}: {said}");
            assert!(said.contains("SKIP held pages") || said.contains("held pages: all parts done"), "the test did not run: {said}");
            if said.contains("SKIP held pages") {
                crate::platform::write_watch::not_tested("held pages");
            }
            return;
        }
        if std::env::var_os("PRISM5_HELD_TEST_STALL").is_some() {
            eprintln!("{HELD_TEST}: deliberately stalled child");
            loop { std::thread::park(); }
        }
        eprintln!("{HELD_TEST}: phase setup");
        crate::mem::reserve_guest_range().unwrap();
        crate::gpu::resident::init_linux_faults();
        crate::platform::signals::ensure_installed().unwrap();
        let _stack = crate::platform::signals::SignalStack::new().unwrap();
        if !on() {
            println!("SKIP held pages: no async write watch here");
            return;
        }
        const PAGES: u64 = 8;
        let a = crate::mem::MMAP_BASE + (192 << 20);
        crate::mem::MEM.lock().map(a, PAGES * PAGE, crate::mem::VmaKind::Flexible, 3, 0, 0, "held-test").unwrap();
        let at = |p: u64, i: u64| unsafe { &*(::platform::guestspace::host(a + p * PAGE + i * 8) as *const AtomicU64) };
        for p in 0..PAGES {
            at(p, 0).store(1, Ordering::SeqCst);
        }
        arm(a, PAGES * PAGE).unwrap();
        assert_eq!(hold_by_host(&[(a, a + PAGE)]), [false], "nothing is held that nobody releases");
        set_held_served(true);

        // A disarm leaves a held page closed; a release opens it.
        assert_eq!(hold_by_host(&[(a, a + 2 * PAGE), (a + 4 * PAGE, a + 5 * PAGE)]), [true, true]);
        assert_eq!(held_pages(), 3);
        disarm(a, PAGES * PAGE);
        assert!(held(a) && held(a + PAGE) && held(a + 4 * PAGE) && !armed(a + 2 * PAGE));
        assert_eq!(hold_by_host(&[(a + 2 * PAGE, a + 3 * PAGE)]), [false], "a page no longer armed is not held");
        assert_eq!(release(a, PAGES * PAGE), Ok(3));
        assert_eq!((held_pages(), at(0, 0).load(Ordering::SeqCst)), (0, 1));

        // A held page's words are taken away and garbage put there, through the memory's second
        // view, and come back at its release: a read that gets through sees the garbage, a write that does
        // is overwritten.
        let slot = crate::mem::bridge_aliases(a, a + PAGES * PAGE).unwrap();
        let view = crate::sections::alias_of(a, slot);
        let word = |p: u64, i: usize| unsafe { &*((view + p * PAGE + i as u64 * 8) as *const AtomicU64) };
        const WORDS: usize = PAGE as usize / 8;
        let away: [Mutex<Vec<u64>>; PAGES as usize] = [const { Mutex::new(Vec::new()) }; PAGES as usize];
        let stop = std::sync::atomic::AtomicBool::new(false);
        let holds = AtomicU64::new(0);
        // What a release's words met: [put back to a held page, not put back as nobody held the page
        // any more, of the first: words that were no longer the garbage (an access that got
        // through), and with PRISM5_HELD_STALE=1, which puts the second kind back too: words newer
        // than those, lost by it].
        let met = [const { AtomicU64::new(0) }; 4];
        let stale = std::env::var_os("PRISM5_HELD_STALE").is_some();
        let lost = AtomicU64::new(0);
        eprintln!("{HELD_TEST}: phase concurrent holds and users");
        std::thread::scope(|s| {
            let server = s.spawn(|| {
                let mut reqs = Vec::new();
                while !stop.load(Ordering::SeqCst) || held_pages() != 0 {
                    wait_held(1);
                    take_held(&mut reqs);
                    let ending = stop.load(Ordering::SeqCst);
                    for p in 0..PAGES {
                        if held(a + p * PAGE) && (ending || reqs.iter().any(|r| r.page == a + p * PAGE)) {
                            std::thread::sleep(std::time::Duration::from_micros(50));
                            let _lock = arm_lock();
                            // (Asked again under the lock: a hold sets its bits, finds that a write
                            // was answered meanwhile and gives up. A look without the lock can see
                            // those bits, and the words taken away for the hold before then went
                            // over newer ones: "a write was lost", 6 of 35 runs under load.)
                            let still = held(a + p * PAGE);
                            met[usize::from(!still)].fetch_add(1, Ordering::Relaxed);
                            if !still && !stale {
                                continue;
                            }
                            for (i, &x) in away[p as usize].lock().iter().enumerate() {
                                let was = word(p, i).swap(x, Ordering::SeqCst);
                                if still && was != !0 {
                                    met[2].fetch_add(1, Ordering::Relaxed);
                                } else if !still && was != x {
                                    met[3].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            release(a + p * PAGE, PAGE).unwrap();
                        }
                    }
                    reqs.clear();
                }
            });
            let holder = s.spawn(|| {
                while !stop.load(Ordering::SeqCst) {
                    // (Open for a moment, or a thread woken by a release always finds it closed.)
                    std::thread::sleep(std::time::Duration::from_micros(500));
                    for p in 0..PAGES {
                        let _lock = arm_lock();
                        let (lo, hi) = (a + p * PAGE, a + (p + 1) * PAGE);
                        if held(lo) {
                            continue;
                        }
                        let _ = arm(lo, PAGE);
                        // (Taken away under the lock a release takes too.)
                        if hold_by_host(&[(lo, hi)])[0] {
                            *away[p as usize].lock() = (0..WORDS).map(|i| word(p, i).swap(!0, Ordering::SeqCst)).collect();
                            holds.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
            let users: Vec<_> = (1..5u64)
                .map(|i| {
                    let (at, stop, lost) = (&at, &stop, &lost);
                    s.spawn(move || {
                        let _stack = crate::platform::signals::SignalStack::new().unwrap();
                        let mut n = 0u64;
                        let end = std::time::Instant::now() + std::time::Duration::from_secs(3);
                        while std::time::Instant::now() < end && !stop.load(Ordering::SeqCst) {
                            n += 1;
                            for p in 0..PAGES {
                                let w = at(p, i);
                                // (Counted, not asserted here: a thread that ends by a panic leaves the
                                // others waiting for `stop`.)
                                let got = w.load(Ordering::SeqCst);
                                if got != n - 1 && lost.fetch_add(1, Ordering::Relaxed) < 4 {
                                    eprintln!("page {p}: a write was lost: {got} for {}", n - 1);
                                }
                                w.store(n, Ordering::SeqCst);
                            }
                        }
                        n
                    })
                })
                .collect();
            let rounds: Vec<u64> = users.into_iter().map(|u| u.join().unwrap()).collect();
            stop.store(true, Ordering::SeqCst);
            holder.join().unwrap();
            server.join().unwrap();
            let met = met.each_ref().map(|c| c.load(Ordering::Relaxed));
            println!("held pages: releases that put words back {}, looked at too early {}, words that got through a held page {}, words lost by putting back to an open one {}; holds given up {}; writes lost {}", met[0], met[1], met[2], met[3], HOLDS_REFUSED[1].load(Ordering::Relaxed), lost.load(Ordering::Relaxed));
            assert_eq!((met[2], lost.load(Ordering::Relaxed)), (0, 0), "[through a held page, lost]");
            let waits = HELD_WAITS[0].load(Ordering::Relaxed);
            assert!(waits > 100 && holds.load(Ordering::Relaxed) > 100 && rounds.iter().all(|&n| n > 10), "{waits} waits, rounds {rounds:?}");
            for p in 0..PAGES {
                for (i, &n) in rounds.iter().enumerate() {
                    assert_eq!(at(p, i as u64 + 1).load(Ordering::SeqCst), n);
                }
            }
            println!("held pages done: {} holds, rounds {rounds:?}; {}", holds.load(Ordering::Relaxed), status());
        });

        // A page held again at once after its release: its waiter knows of the release and asks
        // anew, not only when it asks again by the clock (250 ms). (The waiter may also get through
        // between the two: then another one, until 20 waited again.)
        let (mut reqs, mut again, mut longest) = (Vec::new(), 0, std::time::Duration::ZERO);
        eprintln!("{HELD_TEST}: phase immediate rehold");
        for _ in 0..400 {
            if again >= 20 {
                break;
            }
            take_held(&mut reqs);
            let _ = arm(a, PAGE);
            assert_eq!(hold_by_host(&[(a, a + PAGE)]), [true]);
            std::thread::scope(|s| {
                let waiter = s.spawn(|| {
                    let _stack = crate::platform::signals::SignalStack::new().unwrap();
                    at(0, 0).load(Ordering::SeqCst)
                });
                let mut released = None;
                while !waiter.is_finished() {
                    if !wait_held(1) {
                        assert!(released.is_none_or(|t: std::time::Instant| t.elapsed().as_secs() < 5), "no request for a page held again");
                        continue;
                    }
                    take_held(&mut reqs);
                    if let Some(t) = released {
                        (again, longest) = (again + 1, longest.max(t.elapsed()));
                    }
                    let _lock = arm_lock();
                    release(a, PAGE).unwrap();
                    released = Some(std::time::Instant::now());
                    if again < 20 {
                        let _ = arm(a, PAGE);
                        assert_eq!(hold_by_host(&[(a, a + PAGE)]), [true]);
                    }
                }
                release(a, PAGE).unwrap();
                assert_eq!(waiter.join().unwrap(), 1);
            });
        }
        eprintln!("held again at once: {again} waits, the longest {longest:?}");
        assert!(again >= 20 && longest.as_millis() < 200, "{again} waited again, the longest {longest:?}");
        take_held(&mut reqs);

        // A mapping change drops a hold: the thread that waits goes on.
        eprintln!("{HELD_TEST}: phase mapping change");
        arm(a, PAGE).unwrap();
        assert_eq!(hold_by_host(&[(a, a + PAGE)]), [true]);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let _stack = crate::platform::signals::SignalStack::new().unwrap();
                at(0, 0).load(Ordering::SeqCst)
            });
            while !wait_held(100) {}
            assert!(!waiter.is_finished());
            assert!(mprotect(a, PAGE, libc::PROT_READ | libc::PROT_WRITE));
            forget(a, PAGE);
            assert_eq!(waiter.join().unwrap(), 1);
        });
        assert_eq!(held_pages(), 0);
        crate::mem::MEM.lock().unmap_range(a, a + PAGES * PAGE);
        println!("held pages: all parts done");
    }
}
