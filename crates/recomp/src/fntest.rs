//! Whole functions tested against x86: a module translated and loaded here, the same image
//! loaded in the x86 oracle, and each function called in both on the same random arguments
//! (pointers into a window of memory both map at the same address, small numbers, anything).
//! A call ends by returning, by calling an import (every import is bound to one address: the
//! state at the call is compared), by a fault or by running too long. Compared: the registers,
//! the x87 state, the window (with the stack) and the image's writable data.

#![cfg(target_arch = "aarch64")]

use crate::difftest::Oracle;
use crate::exec::run_at;
use crate::image::Image;
use crate::state::{Cpu, FN_EXIT, FN_IMAGE, FN_IMPORT, FN_WINDOW, FN_WINDOW_SIZE, TEST_MEM};
use crate::translate::{Translation, translate};
use std::collections::{BTreeMap, HashMap};

unsafe extern "C" {
}

/// How a call ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum End {
    Returned,
    Import,
    /// A memory fault (SIGSEGV or SIGBUS: hosts differ in which).
    Fault,
    Signal(i32),
    Timeout,
}

fn end_of(sig: i32, import: bool) -> End {
    match sig {
        0 => End::Returned,
        _ if import => End::Import,
        libc::SIGSEGV | libc::SIGBUS => End::Fault,
        libc::SIGALRM => End::Timeout,
        s => End::Signal(s),
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The module translated and loaded here, and in the oracle.
pub struct Loaded {
    pub img: Image,
    pub tr: Translation,
    pristine: Vec<u8>,
    lookup: Box<[[u64; 2]]>,
}

fn map(at: u64, len: usize, prot: i32, flags: i32) {
    let p = unsafe { libc::mmap(at as *mut _, len, prot, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED | flags, -1, 0) };
    assert_eq!(p as u64, at, "mapping {at:#x}");
}

pub fn load(img: Image, oracle: &mut Oracle) -> Result<Loaded, String> {
    let tr = translate(&img)?;
    let bytes = img.relocated(FN_IMAGE, FN_IMPORT);
    let span = tr.blob_offset as usize;
    map(FN_IMAGE, span, libc::PROT_READ | libc::PROT_WRITE, 0);
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), FN_IMAGE as *mut u8, bytes.len()) };
    let code_at = FN_IMAGE + tr.blob_offset;
    let code_len = (tr.code.len() * 4).div_ceil(0x4000) * 0x4000;
    // MAP_JIT (written while it runs: see rt::write_code), where asked (MAP_FIXED isn't
    // allowed with it).
    unsafe {
        // (A translation loaded before may be there.)
        libc::munmap(code_at as *mut _, code_len);
        let p = libc::mmap(code_at as *mut _, code_len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0);
        if p as u64 != code_at {
            return Err(format!("the translation's place {code_at:#x} is taken ({p:?})"));
        }
        crate::rt::write_code(code_at, &tr.code);
    }
    map(FN_WINDOW, FN_WINDOW_SIZE, libc::PROT_READ | libc::PROT_WRITE, 0);
    // Where imports are bound, as the oracle has it (code reads data imports there).
    let page = FN_IMPORT & !0x3fff;
    map(page, 0x4000, libc::PROT_READ | libc::PROT_WRITE, 0);
    unsafe { std::ptr::copy_nonoverlapping([0x0fu8, 0x0b].as_ptr(), FN_IMPORT as *mut u8, 2) };
    crate::rt::unregister(FN_IMAGE);
    crate::rt::register(crate::rt::Loaded { base: FN_IMAGE, span: tr.blob_offset, code: code_at, entries: tr.entries.clone(), code_len: 4 * tr.code.len() as u64, stubs: tr.stubs, pcmap: tr.pcmap.clone(), more: None, room: 0 });
    crate::rt::special(FN_EXIT, code_at + 4 * tr.stubs.exit as u64);
    crate::exec::add_guest_code(code_at, code_at + code_len as u64);
    crate::dirty::track(&img.writable.iter().map(|&(a, b)| (FN_IMAGE + a, FN_IMAGE + b)).collect::<Vec<_>>());
    let mut for_oracle = bytes.clone();
    fs_as_gs(&img, &mut for_oracle);
    oracle.load_image(&for_oracle, &img.writable).map_err(|e| format!("oracle: {e}"))?;
    // (Code reading past its image reads the translation here: the same there.)
    let blob: Vec<u8> = tr.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    oracle.mirror(code_at, &blob).map_err(|e| format!("oracle: {e}"))?;
    Ok(Loaded { img, tr, pristine: bytes, lookup: crate::rt::new_lookup() })
}

/// The image as the oracle runs it: every `fs:` prefix made `gs:` (the same length). macOS
/// gives an x86 process no way to set `fs`, but the oracle can point `gs` at the call's thread
/// pointer (`Cpu::fs_base`) while the call runs.
fn fs_as_gs(img: &Image, bytes: &mut [u8]) {
    use iced_x86::Register;
    for (s, e) in img.functions().unwrap_or_default() {
        let mut d = iced_x86::Decoder::with_ip(64, &img.bytes[s as usize..e as usize], s, iced_x86::DecoderOptions::NONE);
        while d.can_decode() {
            let i = d.decode();
            if i.segment_prefix() != Register::FS {
                continue;
            }
            // The legacy prefixes come first (REX, VEX or the opcode after them).
            for k in i.ip()..i.next_ip() {
                match bytes[k as usize] {
                    0x64 => {
                        bytes[k as usize] = 0x65;
                        break;
                    }
                    0x26 | 0x2e | 0x36 | 0x3e | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 => {}
                    _ => break,
                }
            }
        }
    }
}

/// Where the thread pointer of a call is (`fs:0` holds it): in the window's second half, under
/// the stack, with room below it for static TLS.
const TP: u64 = FN_WINDOW + 0x1_4000;

/// A random state for a call: arguments that are pointers into the window, small numbers or
/// anything; the window random with zeros sprinkled (strings end); the stack in the window's top
/// with the way back on it.
fn arrange(rng: &mut Rng) -> (Cpu, Vec<u8>) {
    let mut cpu = Cpu::default();
    for r in cpu.gpr.iter_mut() {
        *r = rng.next();
    }
    let data = FN_WINDOW_SIZE as u64 / 2;
    for &k in &[7usize, 6, 2, 1, 8, 9] {
        cpu.gpr[k] = match rng.below(10) {
            0..=4 => FN_WINDOW + (rng.below(data - 0x400) & ![0, 7, 15][rng.below(3) as usize]),
            5..=7 => rng.below(65),
            // (Unmapped in both processes: a value that happened to point at something mapped in
            // only one would make them differ for nothing.)
            _ => 0x5a5a_0000_0000 + rng.below(1 << 32),
        };
    }
    let mut w = vec![0u8; FN_WINDOW_SIZE];
    for c in w.chunks_mut(8) {
        c.copy_from_slice(&rng.next().to_le_bytes());
    }
    for b in w.iter_mut() {
        if rng.below(12) == 0 {
            *b = 0;
        }
    }
    cpu.fs_base = TP;
    let o = (TP - FN_WINDOW) as usize;
    w[o..o + 8].copy_from_slice(&TP.to_le_bytes());
    let rsp = FN_WINDOW + FN_WINDOW_SIZE as u64 - 0x800 - 8;
    cpu.gpr[4] = rsp;
    let o = (rsp - FN_WINDOW) as usize;
    w[o..o + 8].copy_from_slice(&FN_EXIT.to_le_bytes());
    for x in cpu.xmm.iter_mut() {
        *x = match rng.below(4) {
            0 => [(rng.below(2000) as f64 - 1000.0 + rng.below(1000) as f64 / 1000.0).to_bits(), rng.next()],
            1 => {
                let f = |r: &mut Rng| ((r.below(2000) as f32 - 1000.0) / 7.0).to_bits() as u64;
                [f(rng) | f(rng) << 32, f(rng) | f(rng) << 32]
            }
            _ => [rng.next(), rng.next()],
        };
    }
    for x in cpu.ymm_hi.iter_mut() {
        *x = [rng.next(), rng.next()];
    }
    (cpu, w)
}

/// What differs between the oracle's state after a call (`want`) and ours (`got`).
fn compare(end: End, want: &Cpu, got: &Cpu, ww: &[u8], gw: &[u8], wh: u64, gh: u64) -> Vec<String> {
    let mut d = Vec::new();
    const NAMES: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    for k in 0..16 {
        if want.gpr[k] != got.gpr[k] {
            d.push(format!("{} {:#x} != {:#x}", NAMES[k], got.gpr[k], want.gpr[k]));
        }
    }
    for k in 0..16 {
        if want.xmm[k] != got.xmm[k] {
            d.push(format!("xmm{k} {:x?} != {:x?}", got.xmm[k], want.xmm[k]));
        }
        if want.ymm_hi[k] != got.ymm_hi[k] {
            d.push(format!("ymm{k}.hi {:x?} != {:x?}", got.ymm_hi[k], want.ymm_hi[k]));
        }
    }
    if end == End::Returned {
        // (Rosetta keeps the exception masks set whatever is loaded: compared are FZ, RC, DAZ.)
        if want.mxcsr & 0xe040 != got.mxcsr & 0xe040 {
            d.push(format!("mxcsr {:#x} != {:#x}", got.mxcsr, want.mxcsr));
        }
        if want.x87[0..5] != got.x87[0..5] {
            d.push(format!("x87 control/status/tags {:x?} != {:x?}", &got.x87[0..5], &want.x87[0..5]));
        }
        // (The image holds the registers in stack order: physical register p is st((p - TOP) & 7).)
        let top = (want.x87[3] >> 3) & 7;
        for p in 0..8u8 {
            let r = ((p.wrapping_sub(top)) & 7) as usize;
            if want.x87[4] >> p & 1 != 0 && want.x87[32 + 16 * r..42 + 16 * r] != got.x87[32 + 16 * r..42 + 16 * r] {
                d.push(format!("x87 register {r} {:02x?} != {:02x?}", &got.x87[32 + 16 * r..42 + 16 * r], &want.x87[32 + 16 * r..42 + 16 * r]));
            }
        }
        if wh != gh {
            d.push("the image's writable data differs".into());
        }
    }
    if let Some(p) = ww.iter().zip(gw).position(|(a, b)| a != b) {
        let n = ww.iter().zip(gw).filter(|(a, b)| a != b).count();
        d.push(format!("window: {n} bytes differ, first at {:#x}", FN_WINDOW + p as u64));
    }
    d
}

#[derive(Default)]
pub struct Report {
    pub functions: usize,
    pub calls: usize,
    /// Calls that ended the same way in both with the same state, by how they ended.
    pub same: BTreeMap<String, usize>,
    pub ended_differently: usize,
    /// Calls that differ where Rosetta isn't x86: an `ldmxcsr` of reserved bits (x86 faults,
    /// Rosetta ignores them), an `fprem1` with a quotient of 2^63 or more (Rosetta's is wrong).
    pub rosetta: usize,
    /// Calls that read the clock or the CPU's identity (cpuid), which differ between processes.
    pub read_host: usize,
    /// Calls that wrote over the oracle's own stubs or data.
    pub clobbered: usize,
    /// Calls the oracle died in (Rosetta's own errors).
    pub oracle_died: usize,
    /// Calls that jumped outside the module's code, or that faulted on x86 at an address this
    /// process has memory of its own at.
    pub outside_code: usize,
    pub differed: usize,
    pub failures: Vec<String>,
    /// Functions with any failing call.
    pub failing_functions: usize,
}

/// Calls up to `limit` functions of the loaded module (from `first`), `states` times each.
/// A new oracle with the module loaded as [`load`] loads it.
fn restart(l: &Loaded, oracle: &mut Oracle, base_ms: i64) -> Result<(), String> {
    oracle.respawn().map_err(|e| e.to_string())?;
    let mut for_oracle = l.pristine.clone();
    fs_as_gs(&l.img, &mut for_oracle);
    oracle.load_image(&for_oracle, &l.img.writable).map_err(|e| e.to_string())?;
    let blob: Vec<u8> = l.tr.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    oracle.mirror(FN_IMAGE + l.tr.blob_offset, &blob).map_err(|e| e.to_string())?;
    oracle.set_timeout(base_ms as u64).map_err(|e| e.to_string())
}

/// Whether `a` is mapped here, outside what both processes map alike (the image, the
/// translation, the window, the test pages).
fn host_only(a: u64) -> bool {
    if a == 0 || (a >= TEST_MEM && a < TEST_MEM + 0x40_0000) || (a >= FN_IMAGE && a < FN_IMAGE + (1 << 32)) {
        return false;
    }
    // (mincore fails on memory that isn't mapped.)
    let mut v = 0i8;
    unsafe { libc::mincore((a & !0x3fff) as *mut _, 1, &mut v as *mut i8 as *mut _) == 0 }
}

pub fn run(l: &mut Loaded, oracle: &mut Oracle, skip: usize, limit: usize, states: usize, seed: u64, only: Option<u64>) -> Report {
    // A call's time in the oracle (RECOMP_TIMEOUT_MS, 250 ms by default).
    let base_ms: i64 = std::env::var("RECOMP_TIMEOUT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(250);
    if oracle.set_timeout(base_ms as u64).is_err() {
        return Report::default();
    }
    let mut rep = Report::default();
    let mut shown = 0;
    let names: HashMap<u64, &str> = l.img.symbols.iter().map(|(n, a)| (*a, n.as_str())).collect();
    let funcs = l.img.functions().unwrap_or_default();
    let window = unsafe { std::slice::from_raw_parts_mut(FN_WINDOW as *mut u8, FN_WINDOW_SIZE) };
    for &(f, _) in funcs.iter().filter(|f| only.is_none_or(|o| o == f.0)).skip(skip).take(limit) {
        rep.functions += 1;
        // (Each function's states from the seed and its address: one can be rerun alone.)
        let mut rng = Rng((seed.wrapping_mul(0xd1b5_4a32_d192_ed03) ^ f.wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1);
        for _ in 0..4 {
            rng.next();
        }
        if std::env::var_os("RECOMP_PROGRESS").is_some() {
            eprintln!("function {f:#x}");
        } else if rep.functions % 2000 == 0 {
            // (Long runs: where they are, and what failed so far.)
            eprintln!("{} functions, {} calls; ended differently {}, state differed {}", rep.functions, rep.calls, rep.ended_differently, rep.differed);
            for e in &rep.failures[shown..] {
                eprintln!("FAIL {e}");
            }
            shown = rep.failures.len();
        }
        let mut failed = false;
        for _ in 0..states {
            let (mut cpu, w) = arrange(&mut rng);
            let rip = FN_IMAGE + f;
            let t0 = std::time::Instant::now();
            let called = oracle.call(rip, &cpu, &w);
            let x86_time = t0.elapsed();
            let (mut wsig, mut wat, mut want, mut ww, mut wh) = match called {
                Ok(r) => r,
                Err(e) => {
                    // The oracle died (Rosetta crashes on some code): a new one, and on.
                    rep.calls += 1;
                    rep.oracle_died += 1;
                    if rep.failures.len() < 2000 {
                        rep.failures.push(format!("{f:#x}: the oracle died ({e}); started again"));
                    }
                    if let Err(e) = restart(l, oracle, base_ms) {
                        rep.failures.push(format!("{f:#x}: starting the oracle again failed: {e}"));
                        return rep;
                    }
                    continue;
                }
            };
            // The called code wrote over the oracle's own stubs or their data (it went on past
            // its arguments' memory): x86's end is the oracle's recovery, not comparable.
            if wsig & 0x100 != 0 {
                rep.calls += 1;
                rep.clobbered += 1;
                continue;
            }
            // Ours (the module's data as it was: each call puts back what it changed; the
            // import page as set up, as called code may write anywhere).
            window.copy_from_slice(&w);
            unsafe { std::ptr::copy_nonoverlapping([0x0fu8, 0x0b].as_ptr(), FN_IMPORT as *mut u8, 2) };
            cpu.rip = rip;
            cpu.interp = crate::interp::entry as *const () as u64;
            cpu.resolve = crate::rt::resolve as *const () as u64;
            cpu.lookup = l.lookup.as_mut_ptr() as u64;
            let mut got = cpu;
            crate::rt::take_miss();
            // (Ours gets twice x86's time: a timeout is a matter of speed, not of what is done.)
            let ms = 2 * base_ms;
            let t = libc::itimerval { it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 }, it_value: libc::timeval { tv_sec: ms / 1000, tv_usec: ((ms % 1000) * 1000) as i32 } };
            unsafe { libc::setitimer(libc::ITIMER_REAL, &t, std::ptr::null_mut()) };
            crate::f80::ROSETTA_DIFFERS.set(false);
            crate::interp::READ_HOST.set(false);
            crate::interp::UNDEFINED.with(|u| u.borrow_mut().clear());
            let t1 = std::time::Instant::now();
            crate::dirty::arm();
            let r = run_at(&mut got, FN_IMAGE + l.tr.blob_offset + 4 * l.tr.stubs.enter as u64);
            if std::env::var_os("RECOMP_TIME").is_some() {
                eprintln!("time {f:#x}: x86 {x86_time:.2?} (with the round trip), ours {:.2?} ({} alignment faults so far)", t1.elapsed(), crate::rt::UNALIGNED[0].load(std::sync::atomic::Ordering::Relaxed));
            }
            let off = libc::itimerval { it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 }, it_value: libc::timeval { tv_sec: 0, tv_usec: 0 } };
            unsafe { libc::setitimer(libc::ITIMER_REAL, &off, std::ptr::null_mut()) };
            let miss = crate::rt::take_miss();
            let gsig = r.err().unwrap_or(0);
            let gh = crate::dirty::settle(|p| crate::dirty::page_in(&l.pristine, FN_IMAGE, p));
            let mut wend = end_of(wsig, wsig == libc::SIGILL && wat == FN_IMPORT);
            // (A jump to an address with no code is a fault on x86, and so is hlt: ours is
            // brk #0xf4.)
            let hlt = gsig == libc::SIGTRAP && {
                let w = unsafe { *(crate::exec::trapped_at() as *const u32) };
                let imm = (w >> 5) & 0xffff;
                w & 0xffe0_001f == 0xd420_0000 && (imm == crate::translate::BRK_GP as u32 || imm >= crate::translate::BRK_INT as u32)
            };
            let de = gsig == libc::SIGTRAP && unsafe { *(crate::exec::trapped_at() as *const u32) } == 0xd420_0000 | (crate::lift::BRK_DE as u32) << 5;
            let gend = if de {
                End::Signal(libc::SIGFPE)
            } else if gsig == libc::SIGTRAP && (miss.is_some_and(|m| m != FN_IMPORT) || hlt) {
                End::Fault
            } else { end_of(gsig, gsig == libc::SIGTRAP && miss == Some(FN_IMPORT)) };
            // x86 out of time where ours wasn't: again with longer.
            if wend == End::Timeout && gend != End::Timeout {
                let again = oracle.set_timeout(8 * base_ms as u64).and_then(|_| oracle.call(rip, &cpu, &w));
                let _ = oracle.set_timeout(base_ms as u64);
                match again {
                    Ok(r) => {
                        (wsig, wat, want, ww, wh) = r;
                        wend = end_of(wsig, wsig == libc::SIGILL && wat == FN_IMPORT);
                    }
                    Err(e) => {
                        rep.failures.push(format!("{f:#x}: the oracle failed: {e}"));
                        return rep;
                    }
                }
            }
            rep.calls += 1;
            let name = names.get(&f).copied().unwrap_or("");
            // Calls that read the clock or the CPU's identity: not comparable.
            if crate::interp::READ_HOST.get() {
                rep.read_host += 1;
                continue;
            }
            // x86 faulted where we had memory of our own (the two processes' maps differ away
            // from what the test sets up): not comparable.
            if wend == End::Fault && gend != End::Fault && host_only(oracle.fault_addr) {
                rep.outside_code += 1;
                continue;
            }
            // A jump to an address with no translation (into the module's headers or data, the
            // middle of an instruction, memory that isn't the module's) where x86 went on
            // running whatever was there: the runtime will translate such code when reached.
            // Not comparable either.
            if let Some(m) = miss
                && m != FN_IMPORT
                && wend != End::Fault
                && !(m >= FN_IMAGE && m < FN_IMAGE + l.tr.blob_offset && l.tr.entries.binary_search_by_key(&(m - FN_IMAGE), |e| e.0).is_ok())
            {
                rep.outside_code += 1;
                continue;
            }
            if wend != gend && gend == End::Fault && wend == End::Returned && {
                let code = FN_IMAGE + l.tr.blob_offset;
                let pc = crate::exec::trapped_at();
                pc >= code && l.tr.guest_of(((pc - code) / 4) as u32).is_some_and(|g| {
                    let i = iced_x86::Decoder::with_ip(64, &l.img.bytes[g as usize..], g, iced_x86::DecoderOptions::NONE).decode();
                    matches!(i.mnemonic(), iced_x86::Mnemonic::Ldmxcsr | iced_x86::Mnemonic::Vldmxcsr)
                })
            } {
                rep.rosetta += 1;
                continue;
            }
            if wend != gend {
                rep.ended_differently += 1;
                failed = true;
                if std::env::var_os("RECOMP_DUMP").is_some() {
                    eprintln!("ended differently; before: {:x?}\nours at the end: {:x?}", cpu.gpr, got.gpr);
                }
                if rep.failures.len() < 2000 {
                    let code = FN_IMAGE + l.tr.blob_offset;
                    let pc = crate::exec::trapped_at();
                    let at = if gsig != 0 && pc >= code && pc < code + 4 * l.tr.code.len() as u64 {
                        match l.tr.guest_of(((pc - code) / 4) as u32) {
                            Some(g) => format!(" at guest {g:#x} (host +{:#x})", pc - code),
                            None => format!(" at host +{:#x}", pc - code),
                        }
                    } else if gsig != 0 {
                        format!(" at host {pc:#x}")
                    } else {
                        String::new()
                    };
                    rep.failures.push(format!("{f:#x} {name}: x86 {wend:?} (at {wat:#x}), ours {gend:?}{at}{}", if let Some(m) = miss { format!(" (no translation for {m:#x})") } else { String::new() }));
                }
                continue;
            }
            // (Bytes Rosetta doesn't write, taken as x86 left them.)
            crate::interp::UNDEFINED.with(|u| {
                for &(a, b) in u.borrow().iter() {
                    let (lo, hi) = (a.max(FN_WINDOW), b.min(FN_WINDOW + FN_WINDOW_SIZE as u64));
                    if lo < hi {
                        let (lo, hi) = ((lo - FN_WINDOW) as usize, (hi - FN_WINDOW) as usize);
                        window[lo..hi].copy_from_slice(&ww[lo..hi]);
                    }
                }
            });
            let d = if matches!(wend, End::Returned | End::Import) { compare(wend, &want, &got, &ww, window, wh, gh) } else { Vec::new() };
            // Where we did something Rosetta is known to get wrong, a difference is its.
            if !d.is_empty() && crate::f80::ROSETTA_DIFFERS.get() {
                rep.rosetta += 1;
                continue;
            }
            // (RECOMP_DUMP: the calls that differ, as they began and ended.)
            if !d.is_empty() && std::env::var_os("RECOMP_DUMP").is_some() {
                eprintln!("before: {:x?}", cpu);
                eprintln!("  stack {:02x?}", &w[(cpu.gpr[4] - FN_WINDOW) as usize..(cpu.gpr[4] - FN_WINDOW) as usize + 40]);
                eprintln!("x86:  rflags {:#x} x87 {:02x?}", want.rflags, &want.x87[0..8]);
                eprintln!("ours: rflags {:#x} x87 {:02x?}", got.rflags, &got.x87[0..8]);
                if let Some(p) = ww.iter().zip(window.iter()).position(|(a, b)| a != b) {
                    let (a, b) = (p & !15, (p + 48).min(ww.len()));
                    eprintln!("  window at {:#x}\n  x86  {:02x?}\n  ours {:02x?}", FN_WINDOW + a as u64, &ww[a..b], &window[a..b]);
                }
            }
            if d.is_empty() {
                *rep.same.entry(format!("{wend:?}")).or_default() += 1;
            } else {
                rep.differed += 1;
                failed = true;
                if rep.failures.len() < 2000 {
                    rep.failures.push(format!("{f:#x} {name} ({wend:?}): {}", d.join("; ")));
                }
            }
        }
        if failed {
            rep.failing_functions += 1;
        }
    }
    rep
}
