//! Which pages of some memory a call wrote: the memory is made read-only before the call,
//! and the first write to each page faults, is noted, and made possible ([`on_fault`], from a
//! signal handler). The function tests use it to put back and compare only what a call
//! changed, instead of a module's whole data every call (eboot.bin: 14 MiB).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Pages of 16 KiB: the host's (and what Rosetta maps by).
pub const PAGE: u64 = 0x4000;

const MAX_RANGES: usize = 8;
const MAX_PAGES: usize = 1 << 16;

static ARMED: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicU64 = AtomicU64::new(0);
static RANGES: [(AtomicU64, AtomicU64); MAX_RANGES] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; MAX_RANGES];
static BITS: [AtomicU64; MAX_PAGES / 64] = [const { AtomicU64::new(0) }; MAX_PAGES / 64];

/// The page-aligned ranges `[start, end)` to watch (up to 8, all within 1 GiB of the first).
pub fn track(ranges: &[(u64, u64)]) {
    disarm();
    COUNT.store(ranges.len().min(MAX_RANGES) as u64, Ordering::SeqCst);
    for (k, &(a, b)) in ranges.iter().take(MAX_RANGES).enumerate() {
        RANGES[k].0.store(a & !(PAGE - 1), Ordering::SeqCst);
        RANGES[k].1.store((b + PAGE - 1) & !(PAGE - 1), Ordering::SeqCst);
    }
}

fn ranges() -> impl Iterator<Item = (u64, u64)> {
    (0..COUNT.load(Ordering::SeqCst) as usize).map(|k| (RANGES[k].0.load(Ordering::SeqCst), RANGES[k].1.load(Ordering::SeqCst)))
}

/// The page's number among the watched pages (they are counted range after range).
fn index(addr: u64) -> Option<usize> {
    let mut n = 0;
    for (a, b) in ranges() {
        if addr >= a && addr < b {
            let i = n + ((addr - a) / PAGE) as usize;
            return (i < MAX_PAGES).then_some(i);
        }
        n += ((b - a) / PAGE) as usize;
    }
    None
}

fn protect(a: u64, len: u64, prot: i32) {
    unsafe { libc::mprotect(a as *mut _, len as usize, prot) };
}

/// Nothing written yet: the watched memory read-only.
pub fn arm() {
    for w in &BITS {
        w.store(0, Ordering::Relaxed);
    }
    ARMED.store(true, Ordering::SeqCst);
    for (a, b) in ranges() {
        protect(a, b - a, libc::PROT_READ);
    }
}

/// The watched memory writable again (the pages written so far stay noted).
pub fn disarm() {
    if ARMED.swap(false, Ordering::SeqCst) {
        for (a, b) in ranges() {
            protect(a, b - a, libc::PROT_READ | libc::PROT_WRITE);
        }
    }
}

/// From a SIGSEGV or SIGBUS handler, the address the fault was at: true when it is a first
/// write to a watched page, now noted and writable, so the access can be retried. An access
/// may run into the next page, so that one is opened too. False for a page already open:
/// the fault is something else (an alignment fault, say).
pub fn on_fault(addr: u64) -> bool {
    if !ARMED.load(Ordering::SeqCst) {
        return false;
    }
    let mut opened = false;
    for p in [addr & !(PAGE - 1), addr.wrapping_add(63) & !(PAGE - 1)] {
        let Some(i) = index(p) else { continue };
        let bit = 1u64 << (i % 64);
        if BITS[i / 64].fetch_or(bit, Ordering::SeqCst) & bit == 0 {
            protect(p, PAGE, libc::PROT_READ | libc::PROT_WRITE);
            opened = true;
        }
    }
    opened
}

/// Makes `[addr, addr + len)` writable where it is watched (for writes that don't fault into
/// [`on_fault`], such as through the kernel).
pub fn before_write(addr: u64, len: u64) {
    // (The first page and the last: an access is never longer than a page. Wrapping, as the
    // address may be anything.)
    on_fault(addr);
    on_fault(addr.wrapping_add(len.max(1) - 1));
}

/// The pages written since [`arm`], in address order.
pub fn written() -> Vec<u64> {
    let mut out = Vec::new();
    let mut n = 0;
    for (a, b) in ranges() {
        let pages = ((b - a) / PAGE) as usize;
        for k in 0..pages {
            let i = n + k;
            if i < MAX_PAGES && BITS[i / 64].load(Ordering::SeqCst) >> (i % 64) & 1 == 1 {
                out.push(a + k as u64 * PAGE);
            }
        }
        n += pages;
    }
    out
}

/// After a call, with `pristine(page)` the page as it was before: a hash of the pages that
/// differ from it (address and content), and those pages put back. Disarms.
pub fn settle(pristine: impl Fn(u64) -> Vec<u8>) -> u64 {
    disarm();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut fnv = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x100_0000_01b3);
        }
    };
    for p in written() {
        let was = pristine(p);
        let now = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, PAGE as usize) };
        if now != was.as_slice() {
            fnv(&p.to_le_bytes());
            fnv(now);
            now.copy_from_slice(&was);
        }
    }
    h
}

/// The page at `p` of an image loaded at `base` as `bytes` (zeros past them).
pub fn page_in(bytes: &[u8], base: u64, p: u64) -> Vec<u8> {
    let mut v = vec![0u8; PAGE as usize];
    let o = (p - base) as usize;
    if o < bytes.len() {
        let n = (bytes.len() - o).min(PAGE as usize);
        v[..n].copy_from_slice(&bytes[o..o + n]);
    }
    v
}
