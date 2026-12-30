//! Which GPU work wrote an address (`DS_WRITE_HIST=1`, diagnosis): the last [`MOST`] ranges the
//! queues noted as written by their commands, with the program, for a crash report of the title's
//! own code that found a word changed. Stores through addresses a program computes itself (the
//! guest page table) name no range and are not here.

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::Instant;

/// Ranges kept: some tens of seconds of GTA VI.
const MOST: usize = 1 << 21;

#[derive(Clone, Copy)]
struct Write {
    base: u64,
    size: u64,
    program: u64,
    flip: u32,
    ms: u32,
}

static LOG: Mutex<VecDeque<Write>> = Mutex::new(VecDeque::new());

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WRITE_HIST").ok().as_deref() == Some("1"))
}

fn now_ms() -> u32 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u32
}

/// A command of `program` (0: not a program's) writes [base, base + size).
pub fn note(base: u64, size: u64, program: u64) {
    if !on() || size == 0 {
        return;
    }
    let w = Write { base, size, program, flip: super::FRAMES.load(std::sync::atomic::Ordering::Relaxed) as u32, ms: now_ms() };
    let mut g = LOG.lock();
    push(&mut g, w, MOST);
}

fn push(log: &mut VecDeque<Write>, w: Write, most: usize) {
    if log.len() >= most {
        log.pop_front();
    }
    log.push_back(w);
}

/// The last writes over [a, a + n), newest first, one line a program and range (how often), and how
/// far back the record goes.
pub fn near(a: u64, n: u64) -> String {
    if !on() {
        return "not kept (DS_WRITE_HIST=1 keeps it)".into();
    }
    lines(&LOG.lock(), a, n, now_ms())
}

/// Every range written that touches [a, a + n), a line each with its program, how often and the last
/// time, in address order.
pub fn within(a: u64, n: u64) -> Vec<String> {
    let mut seen: std::collections::BTreeMap<(u64, u64, u64), (u32, u32, u32)> = Default::default();
    for w in LOG.lock().iter().filter(|w| w.base < a.saturating_add(n) && a < w.base.saturating_add(w.size)) {
        let e = seen.entry((w.base, w.size, w.program)).or_insert((0, 0, 0));
        *e = (e.0 + 1, w.flip, w.ms);
    }
    let now = now_ms();
    seen.into_iter().map(|((b, n, p), (k, flip, ms))| format!("gpu {b:#x}..{:#x} by {p:#x} at flip {flip}, {} ms ago ({k} times)", b.saturating_add(n), now.saturating_sub(ms))).collect()
}

fn lines(log: &VecDeque<Write>, a: u64, n: u64, now: u32) -> String {
    let mut seen: Vec<(Write, u32)> = Vec::new();
    for w in log.iter().rev().filter(|w| w.base < a.saturating_add(n) && a < w.base.saturating_add(w.size)) {
        if let Some(k) = seen.iter().position(|(s, _)| (s.base, s.size, s.program) == (w.base, w.size, w.program)) {
            seen[k].1 += 1;
        } else if seen.len() < 12 {
            seen.push((*w, 1));
        }
    }
    let back = log.front().map_or(0, |w| now.saturating_sub(w.ms));
    let list: Vec<String> =
        seen.iter().map(|(w, k)| format!("{:#x} wrote {:#x}+{:#x} at flip {}, {} ms ago ({k} times)", w.program, w.base, w.size, w.flip, now.saturating_sub(w.ms))).collect();
    format!("[{}] in the last {back} ms ({} ranges)", list.join("; "), log.len())
}

#[cfg(test)]
#[test]
fn the_newest_writer_of_an_address_is_named_first() {
    let mut log = VecDeque::new();
    let w = |base, size, program, ms| Write { base, size, program, flip: 7, ms };
    for x in [w(0x1000, 0x100, 0xA, 1), w(0x1000, 0x100, 0xB, 2), w(0x2000, 0x10, 0xC, 3), w(0x1000, 0x100, 0xB, 4)] {
        push(&mut log, x, 4);
    }
    let s = lines(&log, 0x10F8, 8, 10);
    assert!(s.starts_with("[0xb wrote 0x1000+0x100 at flip 7, 6 ms ago (2 times); 0xa wrote") && !s.contains("0xc") && s.contains("last 9 ms (4 ranges)"), "{s}");
    assert!(lines(&log, 0x1100, 8, 10).starts_with("[]"), "past its end");
    push(&mut log, w(0x3000, 1, 0xD, 5), 4);
    assert!(!lines(&log, 0x1000, 8, 10).contains("0xa "), "the oldest gives way");
}
