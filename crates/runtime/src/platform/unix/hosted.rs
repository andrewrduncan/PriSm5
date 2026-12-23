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
//! Held pages (`hold_by_host`, front end 2's C4: GPU-written pages whose newest words stay in
//! the mirror) are no-access with a held bit besides their armed bit. The handler never answers
//! one: it goes to the fault service thread (`signals.rs`), which posts a request for
//! `fe2::c4_release_thread` and waits until the page is released (`serve_held`). A hold and the
//! handler exclude each other through `HOLD_GATE` (the handler takes no lock): a fault during a
//! hold goes to the service thread too, which takes the arm lock the hold holds.
use parking_lot::{ReentrantMutex, ReentrantMutexGuard};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering, AtomicU32};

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

/// Held bits (C4), by leaf as `L1_TABLE`; a held page's armed bit is set too.
static HELD_L1: [AtomicPtr<Leaf>; L1] = [const { AtomicPtr::new(std::ptr::null_mut()) }; L1];
static HELD_NOW: AtomicU64 = AtomicU64::new(0);
/// Signal handlers inside `linux_fault`, plus `HOLDING` while a hold changes pages: a handler
/// finding it set leaves the fault to the service thread.
static HOLD_GATE: AtomicU64 = AtomicU64::new(0);
const HOLDING: u64 = 1 << 63;
/// Requests posted by the fault service thread (`serve_held`, the fallback path).
static HELD_REQS: parking_lot::Mutex<Vec<HeldRequest>> = parking_lot::Mutex::new(Vec::new());
/// Releases so far: a futex word the waiting faults sleep on (`wait_in_handler`, `serve_held`).
static RELEASE_SEQ: AtomicU32 = AtomicU32::new(0);
/// Requests posted so far: a futex word the release thread sleeps on (`wait_held`).
static POST_SEQ: AtomicU32 = AtomicU32::new(0);
/// Held-page faults posted from the signal handler (async-signal-safe): page | write | 2 per
/// slot (0: free), with its rip and time; claimed in order by `HQ_HEAD`, taken by `take_held`.
const HQ: usize = 4096;
static HQ_PAGES: [AtomicU64; HQ] = [const { AtomicU64::new(0) }; HQ];
static HQ_RIPS: [AtomicU64; HQ] = [const { AtomicU64::new(0) }; HQ];
static HQ_STAMPS: [AtomicU64; HQ] = [const { AtomicU64::new(0) }; HQ];
static HQ_TIDS: [AtomicU32; HQ] = [const { AtomicU32::new(0) }; HQ];
/// The last held-page fault whose handler gave up after 20 s: thread id, page.
static STUCK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HQ_HEAD: AtomicU64 = AtomicU64::new(0);
static HQ_TAIL: parking_lot::Mutex<u64> = parking_lot::Mutex::new(0);
/// [held-page faults served, their wait in ns, the longest, releases, pages released, holds
/// refused (a page's armed bit gone), pages held, faults served by the service thread instead
/// of in their own handler].
pub static HELD_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Pages C4 left unheld for another title mapping of their memory (`mem::single_mapped`).
pub static ALIAS_REFUSED: AtomicU64 = AtomicU64::new(0);
/// Held pages a disarm or mapping change ended without their words put back.
pub static HELD_DROPPED: AtomicU64 = AtomicU64::new(0);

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
    // (Found here, outside any handler: `fault_code` only asks whether it was.)
    let (b, e) = crate::exception::host_image();
    crate::info!("host image: {b:#x}..{e:#x}");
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
    bit_in(&L1_TABLE, a, create)
}

/// Page `a`'s held bit (`bit` for `HELD_L1`).
#[inline]
fn held_bit(a: u64, create: bool) -> Option<(&'static AtomicU64, u64)> {
    bit_in(&HELD_L1, a, create)
}

#[inline]
fn bit_in(table: &'static [AtomicPtr<Leaf>; L1], a: u64, create: bool) -> Option<(&'static AtomicU64, u64)> {
    if !in_range(a) {
        return None;
    }
    let slot = &table[leaf_of(a)];
    let mut leaf = slot.load(Ordering::Acquire);
    if leaf.is_null() {
        if !create {
            return None;
        }
        let fresh = Box::into_raw(Box::new(Leaf { words: [const { AtomicU64::new(0) }; LEAF_WORDS] }));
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

/// Whether guest page `a` is held now (lock-free; async-signal-safe).
pub fn page_held(a: u64) -> bool {
    held_bit(a & !(PAGE - 1), false).is_some_and(|(w, m)| w.load(Ordering::Acquire) & m != 0)
}
/// Whether guest page `a` is held now.
pub fn held(a: u64) -> bool {
    page_held(a)
}
/// Pages held now.
pub fn held_pages() -> u64 {
    HELD_NOW.load(Ordering::Relaxed)
}
pub fn splitting(_lo: u64, _hi: u64) {}
pub fn set_held_answered() {}
pub fn set_held_served(_on: bool) {}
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
    Err("hold by runs (`hold_by_host`)".into())
}

/// Holds `runs` (whole pages, armed): per run, true held. Under the arm lock, with the signal
/// handler kept out (`HOLD_GATE`): a run with a page no longer armed (a write fault was answered
/// since the caller looked) is refused; the others get their held bits, then no-access. A run
/// whose protection could not be changed is refused and left as it was.
pub fn hold_by_host(runs: &[(u64, u64)]) -> Vec<bool> {
    let mut out = vec![false; runs.len()];
    if !on() {
        return out;
    }
    let _lock = arm_lock();
    // (Which runs have sections behind them, looked up before the handler is kept out: it takes
    // the mapping table's lock.)
    let runs: Vec<(u64, u64)> = runs.iter().map(|&(lo, hi)| (lo & !(PAGE - 1), hi.next_multiple_of(PAGE))).collect();
    let sectioned: Vec<bool> = runs.iter().map(|&(lo, hi)| lo >= crate::mem::GUEST_BASE && hi <= crate::mem::GUEST_END && hi > lo && stores_through(lo, hi)).collect();
    let _gate = HoldGate::close();
    for (i, &(lo, hi)) in runs.iter().enumerate() {
        if !sectioned[i] {
            continue;
        }
        if !(lo..hi).step_by(PAGE as usize).all(|a| is_armed(a) && !page_held(a)) {
            HELD_STATS[5].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        for a in (lo..hi).step_by(PAGE as usize) {
            let (w, m) = held_bit(a, true).expect("inside the guest range");
            w.fetch_or(m, Ordering::AcqRel);
        }
        if !mprotect(lo, hi - lo, libc::PROT_NONE) {
            STATS[S_FAILED].fetch_add(1, Ordering::Relaxed);
            // (Back to read-only, armed and not held; mprotect stops at the first hole.)
            for a in (lo..hi).step_by(PAGE as usize) {
                let _ = mprotect(a, PAGE, libc::PROT_READ);
                if let Some((w, m)) = held_bit(a, false) {
                    w.fetch_and(!m, Ordering::AcqRel);
                }
            }
            continue;
        }
        let n = (hi - lo) / PAGE;
        HELD_NOW.fetch_add(n, Ordering::Relaxed);
        HELD_STATS[6].fetch_add(n, Ordering::Relaxed);
        out[i] = true;
    }
    out
}

/// `HOLD_GATE` closed for a hold: set, then every handler inside has left.
struct HoldGate;
impl HoldGate {
    fn close() -> HoldGate {
        HOLD_GATE.fetch_or(HOLDING, Ordering::AcqRel);
        while HOLD_GATE.load(Ordering::Acquire) != HOLDING {
            std::hint::spin_loop();
        }
        HoldGate
    }
}
impl Drop for HoldGate {
    fn drop(&mut self) {
        HOLD_GATE.fetch_and(!HOLDING, Ordering::AcqRel);
    }
}

/// Clears the held bits of [lo, hi) that are set (counted), and wakes the waiters.
fn clear_held(lo: u64, hi: u64) -> u64 {
    let mut n = 0;
    for a in (lo..hi).step_by(PAGE as usize) {
        if let Some((w, m)) = held_bit(a, false) {
            if w.fetch_and(!m, Ordering::AcqRel) & m != 0 {
                n += 1;
            }
        }
    }
    if n > 0 {
        HELD_NOW.fetch_sub(n, Ordering::Relaxed);
        HELD_STATS[4].fetch_add(n, Ordering::Relaxed);
    }
    n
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
        let mut e = a + PAGE;
        while e < hi && is_armed(e) {
            e += PAGE;
        }
        if mprotect(a, e - a, libc::PROT_READ | libc::PROT_WRITE) {
            // (Held pages disarmed: their words not put back, counted, as on Windows. Front end
            // 2 releases what its own readers need first.)
            HELD_DROPPED.fetch_add(clear_held(a, e), Ordering::Relaxed);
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
        HELD_DROPPED.fetch_add(clear_held(lo, hi), Ordering::Relaxed);
        clear_bits(lo, hi);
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
/// The code a held page's fault is counted by (async-signal-safe): its instruction, or where a
/// library function such as memcpy faulted, the return address at the top of the stack `sp` when
/// that lies in this program (a leaf function's caller; front end 4's 'other code' faults were
/// ours, 2026-12-23).
fn fault_code(rip: u64, sp: u64) -> u64 {
    let (b, e) = crate::exception::host_image_known();
    if b == 0 || (b..e).contains(&rip) || (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&rip) || sp == 0 || sp % 8 != 0 {
        return rip;
    }
    // SAFETY: the faulting thread's own stack, read in its own handler.
    let ret = unsafe { std::ptr::read_volatile(sp as *const u64) };
    if (b..e).contains(&ret) { ret } else { rip }
}

pub fn linux_fault(addr: u64, write: bool, rip: u64, sp: u64) -> bool {
    if !on() || !in_range(addr) || !is_armed(addr & !(PAGE - 1)) {
        return false;
    }
    // (A held page, or a hold under way: the service thread's, `serve_held` / `service_fault`.)
    if HOLD_GATE.fetch_add(1, Ordering::AcqRel) & HOLDING != 0 {
        HOLD_GATE.fetch_sub(1, Ordering::AcqRel);
        return false;
    }
    if page_held(addr) {
        HOLD_GATE.fetch_sub(1, Ordering::AcqRel);
        return wait_in_handler(addr, write, fault_code(rip, sp));
    }
    let ok = linux_fault_gated(addr, write, rip);
    HOLD_GATE.fetch_sub(1, Ordering::AcqRel);
    ok
}

fn linux_fault_gated(addr: u64, write: bool, rip: u64) -> bool {
    if !crate::remapgate::signal_admit_page(addr & !(PAGE - 1)) {
        STATS[F_REFUSED].fetch_add(1, Ordering::Relaxed);
        REFUSED_AT.with(|t| t.set(now_ns()));
        return false;
    }
    let ok = answer(addr, write, rip);
    crate::remapgate::signal_leave();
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
    let _mapping = crate::remapgate::arm_guard();
    // (Inside `HOLD_GATE` as the handler is, after any hold under way: a page is answered or held,
    // never both. A held page is `serve_held`'s.)
    while HOLD_GATE.fetch_add(1, Ordering::AcqRel) & HOLDING != 0 {
        HOLD_GATE.fetch_sub(1, Ordering::AcqRel);
        std::thread::sleep(std::time::Duration::from_micros(20));
    }
    let held = page_held(addr);
    let ok = !held && answer(addr, write, rip);
    HOLD_GATE.fetch_sub(1, Ordering::AcqRel);
    // (Held since `signals::answer` looked.)
    if held {
        return serve_held(addr, write, rip);
    }
    if ok {
        STATS[F_SERVICE].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

/// A held page's fault, in the faulting thread's own signal handler (async-signal-safe): a
/// request posted for the release thread (`take_held`), then a sleep until the page is no longer
/// held. Only this thread waits, as a suspended one does on Windows; the fault service thread is
/// left to every other fault. False after 20 s, or with the queue full: then the service thread
/// tries (`serve_held`).
fn wait_in_handler(addr: u64, write: bool, rip: u64) -> bool {
    let page = addr & !(PAGE - 1);
    let t0 = now_ns();
    if !post_held(page, write, rip, t0) {
        return false;
    }
    let ok = wait_released(page, t0);
    if !ok {
        STUCK[0].store(crate::platform::sys::gettid() as u64, Ordering::Relaxed);
        STUCK[1].store(page, Ordering::Relaxed);
    }
    if ok {
        let ns = now_ns() - t0;
        HELD_STATS[0].fetch_add(1, Ordering::Relaxed);
        HELD_STATS[1].fetch_add(ns, Ordering::Relaxed);
        HELD_STATS[2].fetch_max(ns, Ordering::Relaxed);
    }
    ok
}

/// Posts a held page's fault for the release thread (async-signal-safe); false if its slot stayed
/// taken for 20 s.
fn post_held(page: u64, write: bool, rip: u64, t0: u64) -> bool {
    let h = HQ_HEAD.fetch_add(1, Ordering::AcqRel);
    let i = (h % HQ as u64) as usize;
    // (The slot is free unless 4096 faults wait at once: then the release thread frees it, taking
    // slots in claim order. Rip and time are written while the slot is still ours.)
    while HQ_PAGES[i].load(Ordering::Acquire) != 0 {
        if now_ns() - t0 > 20_000_000_000 {
            return false;
        }
        let ts = libc::timespec { tv_sec: 0, tv_nsec: 100_000 };
        unsafe { libc::nanosleep(&ts, std::ptr::null_mut()) };
    }
    HQ_RIPS[i].store(rip, Ordering::Relaxed);
    HQ_STAMPS[i].store(t0, Ordering::Relaxed);
    HQ_TIDS[i].store(crate::platform::sys::gettid() as u32, Ordering::Relaxed);
    HQ_PAGES[i].store(page | write as u64 | 2, Ordering::Release);
    POST_SEQ.fetch_add(1, Ordering::AcqRel);
    unsafe { crate::platform::sys::futex_wake(POST_SEQ.as_ptr().cast(), true) };
    true
}

/// Sleeps until `page` is no longer held (true) or 20 s from `t0` have passed (async-signal-safe).
fn wait_released(page: u64, t0: u64) -> bool {
    loop {
        let seq = RELEASE_SEQ.load(Ordering::Acquire);
        if !page_held(page) {
            return true;
        }
        if now_ns() - t0 > 20_000_000_000 {
            return false;
        }
        let ts = libc::timespec { tv_sec: 0, tv_nsec: 50_000_000 };
        unsafe { crate::platform::sys::futex_wait(RELEASE_SEQ.as_ptr().cast(), seq, Some(&ts)) };
    }
}

/// The fault service thread's path for a held page (the handler could not wait: the queue full
/// or its 20 s passed): a request posted, then the same wait.
pub fn serve_held(addr: u64, write: bool, rip: u64) -> bool {
    let page = addr & !(PAGE - 1);
    if !page_held(page) {
        return false;
    }
    let t0 = now_ns();
    HELD_REQS.lock().push(HeldRequest { page, write, suspended: false, rip, tid: 0, stamp: t0 as i64 });
    POST_SEQ.fetch_add(1, Ordering::AcqRel);
    unsafe { crate::platform::sys::futex_wake(POST_SEQ.as_ptr().cast(), true) };
    if !wait_released(page, t0) {
        crate::error!("hosted: held page {page:#x} not released in 20 s (rip {rip:#x}; {})", stuck_note());
        return false;
    }
    let ns = now_ns() - t0;
    HELD_STATS[0].fetch_add(1, Ordering::Relaxed);
    HELD_STATS[1].fetch_add(ns, Ordering::Relaxed);
    HELD_STATS[2].fetch_max(ns, Ordering::Relaxed);
    HELD_STATS[7].fetch_add(1, Ordering::Relaxed);
    true
}

/// The thread whose handler last gave up on a held page, by id and name ("none" if none did).
fn stuck_note() -> String {
    let (tid, page) = (STUCK[0].load(Ordering::Relaxed), STUCK[1].load(Ordering::Relaxed));
    if tid == 0 {
        return "no handler gave up".into();
    }
    let name = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).unwrap_or_default();
    format!("thread {tid} '{}' gave up waiting for page {page:#x} in its handler", name.trim())
}

fn note_release() {
    RELEASE_SEQ.fetch_add(1, Ordering::AcqRel);
    unsafe { crate::platform::sys::futex_wake(RELEASE_SEQ.as_ptr().cast(), true) };
}

/// The requests posted since the last call: the handlers' in claim order (a slot claimed but
/// not yet filled ends the take; it comes in the next), then the service thread's.
pub fn take_held(out: &mut Vec<HeldRequest>) {
    let mut tail = HQ_TAIL.lock();
    let head = HQ_HEAD.load(Ordering::Acquire);
    while *tail < head {
        let i = (*tail % HQ as u64) as usize;
        let v = HQ_PAGES[i].load(Ordering::Acquire);
        if v == 0 {
            break;
        }
        out.push(HeldRequest {
            page: v & !(PAGE - 1),
            write: v & 1 != 0,
            suspended: false,
            rip: HQ_RIPS[i].load(Ordering::Relaxed),
            tid: HQ_TIDS[i].load(Ordering::Relaxed),
            stamp: HQ_STAMPS[i].load(Ordering::Relaxed) as i64,
        });
        HQ_PAGES[i].store(0, Ordering::Release);
        *tail += 1;
    }
    drop(tail);
    out.append(&mut HELD_REQS.lock());
}

fn held_pending() -> bool {
    *HQ_TAIL.lock() < HQ_HEAD.load(Ordering::Acquire) || !HELD_REQS.lock().is_empty()
}

/// Waits up to `ms` for a request (true: one is there).
pub fn wait_held(ms: u32) -> bool {
    let seq = POST_SEQ.load(Ordering::Acquire);
    if held_pending() {
        return true;
    }
    let ts = libc::timespec { tv_sec: (ms / 1000) as i64, tv_nsec: (ms % 1000) as i64 * 1_000_000 };
    unsafe { crate::platform::sys::futex_wait(POST_SEQ.as_ptr().cast(), seq, Some(&ts)) };
    held_pending()
}

/// The held pages of guest [base, base+len) have their newest words in guest memory (put
/// there by the caller): read-write, then their held and armed bits cleared. The pages
/// released; a run whose protection could not be changed stays held.
pub fn release(base: u64, len: u64) -> Result<u64, String> {
    let _lock = arm_lock();
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE));
    let mut n = 0;
    let mut a = lo;
    while a < hi {
        if !page_held(a) {
            a += PAGE;
            continue;
        }
        let mut e = a + PAGE;
        while e < hi && page_held(e) {
            e += PAGE;
        }
        if !mprotect(a, e - a, libc::PROT_READ | libc::PROT_WRITE) {
            STATS[S_FAILED].fetch_add(1, Ordering::Relaxed);
            a = e;
            continue;
        }
        n += clear_held(a, e);
        clear_bits(a, e);
        a = e;
    }
    HELD_STATS[3].fetch_add(1, Ordering::Relaxed);
    note_release();
    Ok(n)
}

/// Held pages of guest [base, base+len) the caller made read-write itself: their held and
/// armed bits cleared (the caller holds the arm lock).
pub fn released_bits(base: u64, len: u64) {
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE));
    clear_held(lo, hi);
    clear_bits(lo, hi);
    note_release();
}

/// A request's page is released (or no longer held): its waiter (`serve_held`) wakes by
/// itself; the wait from the fault (ns).
pub fn resume_waiter(r: &HeldRequest) -> Result<u64, String> {
    note_release();
    Ok((now_ns() as i64 - r.stamp).max(0) as u64)
}

/// Writes `data` into guest memory at `a` whatever its protection: through the file of the
/// section behind it (`pwrite`), so a held page's words are put back while it is still no-access
/// and no other thread is stopped. Guest memory is shared section memory; a page with no section
/// behind it is never held (`hold_by_host`). (`/proc/self/mem` cannot write a shared mapping
/// that is not writable.)
pub fn store_through(a: u64, data: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    let pieces = crate::platform::os::section_pieces(a as usize, data.len()).ok_or_else(|| format!("{a:#x}: no section behind it"))?;
    let mut at = 0usize;
    for p in pieces {
        // SAFETY: borrowed for the write; never closed here (`ManuallyDrop`).
        let f = std::mem::ManuallyDrop::new(unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(std::os::fd::AsRawFd::as_raw_fd(&*p.fd)) });
        let n = p.len as usize;
        f.write_all_at(&data[at..at + n], p.off).map_err(|e| format!("{:#x}: section write: {e}", a + at as u64))?;
        at += n;
    }
    Ok(())
}

/// Whether every page of [lo, hi) has a section behind it (`store_through` can put it back).
fn stores_through(lo: u64, hi: u64) -> bool {
    crate::platform::os::section_pieces(lo as usize, (hi - lo) as usize).is_some()
}

/// Held-page status ("" when none were held).
pub fn held_line() -> String {
    let v: Vec<u64> = HELD_STATS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    if v[6] == 0 {
        return String::new();
    }
    format!(
        "Linux held pages: {} now, {} held in all ({} runs refused); {} faults served ({:.1} us each, longest {:.1} ms; {} by the service thread); {} releases, {} pages; {} dropped by disarms or mapping changes; {} pages left unheld for a second mapping",
        held_pages(), v[6], v[5], v[0], v[1] as f64 / 1e3 / v[0].max(1) as f64, v[2] as f64 / 1e6, v[7], v[3], v[4], HELD_DROPPED.load(Ordering::Relaxed), ALIAS_REFUSED.load(Ordering::Relaxed)
    )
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
    format!(
        "Linux page arming: {} armed pages now; {} arms, {} disarms, {} failures; faults answered {} in the handler, {} by the service ({} refused during remaps, waiting {:.1} ms in all, {:.2} ms at most; {} let through during remaps, outside their range); {} ring overflows",
        s(S_ARMED_PAGES), s(S_ARMS), s(S_DISARMS), s(S_FAILED), s(F_SIGNAL), s(F_SERVICE), s(F_REFUSED),
        REFUSED_WAIT[1].load(Ordering::Relaxed) as f64 / 1e6, REFUSED_WAIT[2].load(Ordering::Relaxed) as f64 / 1e6,
        crate::remapgate::REMAP_OUTSIDE.load(Ordering::Relaxed), s(S_OVERFLOW)
    ) + &match held_line() {
        l if l.is_empty() => String::new(),
        l => format!("; {l}"),
    }
}

#[cfg(test)]
mod held_tests {
    use super::*;

    /// What `store_through` relies on: a write to a section's file reaches a shared mapping of
    /// it that is no-access, seen once the mapping is readable again.
    #[test]
    fn a_no_access_shared_page_takes_a_write_through_its_file() {
        use std::os::unix::fs::FileExt;
        unsafe {
            let fd = libc::memfd_create(c"c4test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            let f = <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(fd);
            f.set_len(PAGE).unwrap();
            let p = libc::mmap(std::ptr::null_mut(), PAGE as usize, libc::PROT_NONE, libc::MAP_SHARED, fd, 0);
            assert_ne!(p, libc::MAP_FAILED);
            f.write_all_at(b"prism5c4", 0).unwrap();
            assert_eq!(libc::mprotect(p, PAGE as usize, libc::PROT_READ), 0);
            assert_eq!(std::slice::from_raw_parts(p as *const u8, 8), b"prism5c4");
            libc::munmap(p, PAGE as usize);
        }
    }

    #[test]
    fn a_library_functions_fault_is_counted_by_its_caller_in_this_program() {
        let (b, e) = crate::exception::host_image();
        assert!(b != 0, "this program's image is found");
        let ours = b + (e - b) / 2;
        let stack = [ours, 0];
        let sp = stack.as_ptr() as u64;
        let lib = 0x7f00_0000_1234;
        assert_eq!(fault_code(lib, sp), ours, "memcpy's caller");
        assert_eq!(fault_code(ours + 8, sp), ours + 8, "our own instruction");
        let other = [0x7f00_0000_9999u64, 0];
        assert_eq!(fault_code(lib, other.as_ptr() as u64), lib, "no caller of ours on top");
        assert_eq!(fault_code(lib, 0), lib);
    }

    /// Faults posted from handlers come out of `take_held` in order, with their details, and
    /// their slots are free again.
    #[test]
    fn held_faults_are_taken_in_order() {
        let mut out = Vec::new();
        take_held(&mut out);
        out.clear();
        assert!(post_held(0x5_0000_1000, true, 0x1234, now_ns()));
        assert!(post_held(0x5_0000_3000, false, 0x5678, now_ns()));
        assert!(wait_held(1));
        take_held(&mut out);
        assert_eq!(out.iter().map(|r| (r.page, r.write, r.rip)).collect::<Vec<_>>(), vec![(0x5_0000_1000, true, 0x1234), (0x5_0000_3000, false, 0x5678)]);
        assert!(!wait_held(1));
        assert!(HQ_PAGES.iter().all(|x| x.load(Ordering::Relaxed) == 0));
    }
}
