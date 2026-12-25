//! Diagnosis (`DS_DRAW_DUMP=1`): what the pixel preparations of a run of consecutive draws read,
//! saved to files, so that one can be repeated without card and game, and so that the words of
//! neighbouring draws can be compared. Each status report arms it anew: per arming the first
//! thread that prepares a program reading `LEAST` ranges or more saves its next `DRAWS`
//! preparations of that program, up to `PROGRAMS` programs, each once.
//!
//! File (little-endian u32): 'DDMP', 1, program's address (2), vertex program's address (2), code
//! words of each (2) and the codes, 1024 context registers from 0x28000; then per draw: 'DRAW',
//! its number among the thread's preparations of any program, 256 persistent-state registers,
//! counts of user words, ranges and words, those: user words, ranges (address 2, bytes), words.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

const LEAST: usize = 400;
const DRAWS: usize = 160;
const PROGRAMS: u32 = 4;

/// Programs still to be taken in this arming.
static LEFT: AtomicU32 = AtomicU32::new(0);
static FILES: AtomicU32 = AtomicU32::new(0);
static TAKEN: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

struct Now {
    addr: u64,
    draws: usize,
    out: Vec<u32>,
}

thread_local! {
    static NOW: RefCell<Option<Now>> = const { RefCell::new(None) };
    static COUNT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DRAW_DUMP").ok().as_deref() == Some("1"))
}

/// Called by the status report: arms it; its line.
pub fn arm() -> String {
    if !on() {
        return String::new();
    }
    TAKEN.lock().clear();
    LEFT.store(PROGRAMS, Relaxed);
    format!("    draw dumps armed (`DS_DRAW_DUMP`); {} files so far\n", FILES.load(Relaxed))
}

fn code(addr: u64, out: &mut Vec<u32>) -> u32 {
    let mut n = 0;
    while n < 16384 && super::cp::guest_readable(addr + 4 * n as u64, 4096) {
        // SAFETY: just checked readable.
        out.extend((0..1024u64).map(|k| unsafe { std::ptr::read_volatile((addr + 4 * (n as u64 + k)) as *const u32) }));
        n += 1024;
    }
    n
}

/// A pixel stage was prepared from `cp`'s registers.
#[inline]
pub fn prepared<R: super::shaders::RegRead + ?Sized>(cp: &R, vs: u64, p: &super::shaders::Prepared) {
    if on() {
        note(cp, vs, p);
    }
}

fn note<R: super::shaders::RegRead + ?Sized>(cp: &R, vs: u64, p: &super::shaders::Prepared) {
    let count = COUNT.with(|c| c.replace(c.get().wrapping_add(1)));
    NOW.with(|now| {
        let mut now = now.borrow_mut();
        if now.is_none() {
            if p.found.reads.len() < LEAST || LEFT.load(Relaxed) == 0 {
                return;
            }
            let mut taken = TAKEN.lock();
            if taken.contains(&p.addr) || taken.len() >= PROGRAMS as usize {
                return;
            }
            taken.push(p.addr);
            LEFT.fetch_sub(1, Relaxed);
            drop(taken);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let (na, nb) = (code(p.addr, &mut a), code(vs, &mut b));
            let mut out = vec![u32::from_le_bytes(*b"DDMP"), 1, p.addr as u32, (p.addr >> 32) as u32, vs as u32, (vs >> 32) as u32, na, nb];
            out.append(&mut a);
            out.append(&mut b);
            out.extend((0..1024).map(|k| cp.ctx(0x28000 + 4 * k)));
            *now = Some(Now { addr: p.addr, draws: 0, out });
        }
        let Some(n) = now.as_mut().filter(|n| n.addr == p.addr) else { return };
        let (user, f) = (p.user.words(), &p.found);
        n.out.extend([u32::from_le_bytes(*b"DRAW"), count]);
        n.out.extend((0..256).map(|i| cp.sh(i)));
        n.out.extend([user.len() as u32, f.reads.len() as u32, f.words.len() as u32]);
        n.out.extend_from_slice(user);
        n.out.extend(f.reads.iter().flat_map(|&(a, b)| [a as u32, (a >> 32) as u32, b as u32]));
        n.out.extend_from_slice(&f.words);
        n.draws += 1;
        if n.draws < DRAWS {
            return;
        }
        let n = now.take().unwrap();
        let bytes: Vec<u8> = n.out.iter().flat_map(|w| w.to_le_bytes()).collect();
        let k = FILES.fetch_add(1, Relaxed);
        if let Some(dir) = crate::run_dir() {
            let path = dir.join(format!("drawdump-{k:02}-{:x}.bin", n.addr));
            match std::fs::write(&path, &bytes) {
                Ok(()) => crate::info!("draw dump: {} draws of ps {:#x}, {} KiB", n.draws, n.addr, bytes.len() >> 10),
                Err(e) => crate::warn!("draw dump {}: {e}", path.display()),
            }
        }
    });
}
