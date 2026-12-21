//! G4c (`DS_NATIVE_COMPUTE=replace`): an admitted compute dispatch (`gpu::native_cs`) runs
//! natively, through the guest's own buffers in the native VM mirror, instead of translated.
//! The caller has flushed the translated queue (every earlier write complete) and notes the
//! declared write set as GPU-written afterwards. The program is prepared with the dispatch's
//! descriptor snapshots (the program store keys the listing they produce).
//!
//! Trust (ARCH-SPEC §15 (2) plus a runtime proof): a program is replaced only after
//! `DS_NATIVE_COMPUTE_CHECKS` (default 3) clean checks. A check runs the translated dispatch,
//! then the native one over its result: with write-only buffers a second run writes the same
//! bytes, so any byte the native run changes is a mismatch, and bans the program. Programs
//! whose written buffers are also read are never checked, so never trusted.
//! `DS_NATIVE_COMPUTE_CHECKS=0` trusts every admitted program (diagnosis only).

use super::*;
use crate::gpu::native_cs::CsIn;
use backend_amd::pm4::{Dispatch, Ib};
use backend_amd::program::{aco, store};
use backend_amd::queue::{Engine, GpuBuf, Queue};
use parking_lot::Mutex;
use rdna::reenc::{self, ComputeDescriptors, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const REENC_VERSION: u32 = 1;
const CODE_BLOCK: u64 = 4 << 20;
const CODE_PAD: u64 = 8 << 10;

struct Cs {
    q: Queue,
    label: GpuBuf,
    blocks: Vec<GpuBuf>,
    used: u64,
    /// (program, descriptor words) hash -> placed (va, vgprs), or why it cannot run.
    programs: HashMap<u64, Result<(u64, u32), String>>,
    done: u64,
}

static CS: Mutex<Option<Cs>> = Mutex::new(None);
static STOPPED: AtomicBool = AtomicBool::new(false);
/// Replaced, refused, checked dispatches, failed checks, native µs total.
pub static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn replace_max() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_COMPUTE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX))
}

/// Native runs (replacements and checks) allowed per flip, `DS_NATIVE_COMPUTE_PER_FLIP`
/// (default 256): each costs a translated flush and a CPU wait, so a level load's tens of
/// thousands of dispatches a frame would stall the queues (DeS, 2026-12-21).
fn per_flip() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_COMPUTE_PER_FLIP").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}

/// (flip, runs this flip)
static BUDGET: Mutex<(u64, u64)> = Mutex::new((0, 0));

pub fn wanted() -> bool {
    if STOPPED.load(Relaxed) || !matches!(MIRROR.get(), Some(Some(_))) || COUNTS[0].load(Relaxed) >= replace_max() {
        return false;
    }
    let flip = crate::gpu::capture::flips();
    let mut b = BUDGET.lock();
    if b.0 != flip {
        *b = (flip, 0);
    }
    if b.1 >= per_flip() {
        return false;
    }
    b.1 += 1;
    true
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Trust {
    Checking,
    Trusted,
    Banned,
}

fn checks() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_u32("DS_NATIVE_COMPUTE_CHECKS", 3))
}

/// Per program: clean checks so far, or banned.
static TRUST: Mutex<Option<HashMap<u64, Result<u32, String>>>> = Mutex::new(None);

/// `DS_NATIVE_COMPUTE_ONLY=<hex>,...` / `DS_NATIVE_COMPUTE_NOT=<hex>,...`: limit which
/// programs may run natively (bisection).
fn listed(var: &str) -> Option<&'static std::collections::HashSet<u64>> {
    static ONLY: std::sync::OnceLock<Option<std::collections::HashSet<u64>>> = std::sync::OnceLock::new();
    static NOT: std::sync::OnceLock<Option<std::collections::HashSet<u64>>> = std::sync::OnceLock::new();
    let cell = if var == "ONLY" { &ONLY } else { &NOT };
    cell.get_or_init(|| {
        std::env::var(format!("DS_NATIVE_COMPUTE_{var}")).ok().map(|v| v.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect())
    })
    .as_ref()
}

pub fn trust(code_base: u64) -> Trust {
    if listed("ONLY").is_some_and(|s| !s.contains(&code_base)) || listed("NOT").is_some_and(|s| s.contains(&code_base)) {
        return Trust::Banned;
    }
    let n = checks();
    if n == 0 {
        return Trust::Trusted;
    }
    match TRUST.lock().get_or_insert_with(Default::default).get(&code_base) {
        Some(Err(_)) => Trust::Banned,
        Some(Ok(k)) if *k >= n => Trust::Trusted,
        _ => Trust::Checking,
    }
}

fn record(code_base: u64, outcome: Result<(), String>) {
    let mut g = TRUST.lock();
    let e = g.get_or_insert_with(Default::default).entry(code_base).or_insert(Ok(0));
    let msg = match (&mut *e, outcome) {
        (Err(_), _) => return,
        (Ok(k), Ok(())) => {
            *k += 1;
            if *k != checks() {
                return;
            }
            format!("trusted after {k} clean checks")
        }
        (_, Err(why)) => {
            let m = format!("banned: {why}");
            *e = Err(why);
            m
        }
    };
    crate::info!("native compute check: program {code_base:#x} {msg}");
}

/// A dispatch that stays translated for `why` (counted, logged per reason).
pub fn refused(code_base: u64, why: &str) {
    COUNTS[1].fetch_add(1, Relaxed);
    static N: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
    let mut g = N.lock();
    let c = g.get_or_insert_with(Default::default).entry(why.to_string()).or_insert(0);
    *c += 1;
    if *c <= 2 || c.is_power_of_two() {
        crate::info!("native compute replace: translated instead ({}x): program {code_base:#x}: {why}", *c);
    }
}

fn program(cs: &mut Cs, m: &Mirror, d: &CsIn) -> Result<(u64, u32), String> {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(d.code_base, d.rsrc1, d.rsrc2, d.wave, &d.buffers), &mut h);
    let id = std::hash::Hasher::finish(&h);
    if let Some(p) = cs.programs.get(&id) {
        return p.clone();
    }
    let r = (|| {
        let gfx = m.dev.info.gfx.ok_or("no gfx level")?;
        let host = if gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let plan = ComputePlan::new(&d.words, ComputeLaunch { code_base: d.code_base, rsrc1: d.rsrc1, rsrc2: d.rsrc2, wave: d.wave, host }).map_err(|e| e.0)?;
        let samplers: Vec<Option<[u32; 4]>> = vec![None; d.buffers.len()];
        let images: Vec<Option<[u32; 8]>> = vec![None; d.buffers.len()];
        let prepared = reenc::prepare(&plan, ComputeDescriptors::Guest(DescriptorSnapshots { buffers: &d.buffers, samplers: &samplers, images: &images, ..Default::default() })).map_err(|e| e.0)?;
        let bridge = aco::bridge().map_err(|e| format!("STOP ACO bridge: {e}"))?;
        let key = store::Key {
            code: d.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            code_base: d.code_base,
            rsrc1: d.rsrc1,
            rsrc2: d.rsrc2,
            common_words: prepared.common_words,
            listing: prepared.listing,
            decoder: prepared.decoder_id.to_owned(),
            stage: store::Stage::Compute,
            wave: d.wave,
            gfx: aco::gfx_number(gfx),
            reenc: REENC_VERSION,
            bridge: bridge.build_id.clone(),
            flags: aco::COMPUTE_ABI,
            extra: Vec::new(),
        };
        let st = e2_prepare::program_store();
        if let Some(why) = st.quarantined(&key) {
            return Err(format!("quarantined: {why}"));
        }
        let (lifted, _, _) = st.get_or_lift(&key, || bridge.lift_wave(gfx, d.wave, &key.listing, Some(d.rsrc2), 0))?;
        let bytes: Vec<u8> = lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let need = (bytes.len() as u64 + CODE_PAD).next_multiple_of(256);
        if need > CODE_BLOCK {
            return Err("program larger than a code block".to_string());
        }
        if cs.blocks.is_empty() || cs.used + need > CODE_BLOCK {
            cs.blocks.push(GpuBuf::new(&m.dev, CODE_BLOCK, true, false)?);
            cs.used = 0;
        }
        let block = cs.blocks.last().unwrap();
        block.write(cs.used, &bytes);
        let at = block.va + cs.used;
        cs.used += need;
        Ok((at, lifted.vgprs.max(1)))
    })();
    cs.programs.insert(id, r.clone());
    r
}

/// Runs `d` natively in place of the translated dispatch. Err: the translated dispatch runs
/// instead (a message starting with STOP stops further replacement).
pub fn run(d: &CsIn) -> Result<(), String> {
    let Some(Some(m)) = MIRROR.get() else { return Err("no native VM mirror".into()) };
    let t0 = Instant::now();
    let r = run_inner(m, d, false).map(|_| ());
    match &r {
        Ok(_) => {
            COUNTS[0].fetch_add(1, Relaxed);
            COUNTS[4].fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
        }
        Err(e) => {
            COUNTS[1].fetch_add(1, Relaxed);
            if e.starts_with("STOP") {
                STOPPED.store(true, Relaxed);
                crate::error!("native compute replace stopped: {e}");
            } else {
                refused(d.code_base, e);
            }
        }
    }
    let n = COUNTS[0].load(Relaxed);
    if r.is_ok() && (n <= 4 || n.is_power_of_two()) {
        crate::info!(
            "native compute replace: {n} replaced, {} refused, {} checked ({} banned), {:.1} us mean native path; last program {:#x} groups {:?} threads {:?}, writes {:x?}",
            COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed), COUNTS[3].load(Relaxed),
            COUNTS[4].load(Relaxed) as f64 / n.max(1) as f64, d.code_base, d.groups, d.threads, d.writes
        );
    }
    r
}

/// A check, after the translated dispatch completed: the native dispatch over its result must
/// change no byte of the write set. Records the outcome for the program's trust.
pub fn check(d: &CsIn) -> Result<(), String> {
    let Some(Some(m)) = MIRROR.get() else { return Err("no native VM mirror".into()) };
    if d.rmw {
        record(d.code_base, Err("written buffers are also read: not checkable".into()));
        return Err("not checkable".into());
    }
    match run_inner(m, d, true) {
        Ok(Some((before, after))) => {
            COUNTS[2].fetch_add(1, Relaxed);
            let mut at = 0u64;
            let (mut differ, mut first) = (0u64, None);
            for &(va, n) in &d.writes {
                let mut a = vec![0u8; n as usize];
                let mut b = vec![0u8; n as usize];
                before.read(at, &mut a);
                after.read(at, &mut b);
                for k in 0..n as usize {
                    if a[k] != b[k] {
                        differ += 1;
                        first.get_or_insert((va + k as u64, a[k], b[k]));
                    }
                }
                at += n.next_multiple_of(256);
            }
            match first {
                None => {
                    record(d.code_base, Ok(()));
                    Ok(())
                }
                Some((va, t, nat)) => {
                    COUNTS[3].fetch_add(1, Relaxed);
                    let why = format!("{differ} bytes changed by the native run, first at {va:#x} (translated {t:#04x}, native {nat:#04x})");
                    if let Ok(dir) = std::env::var("DS_NATIVE_COMPUTE_DUMP") {
                        let _ = std::fs::create_dir_all(&dir);
                        let bytes: Vec<u8> = d.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(format!("{dir}/cs-{:x}.bin", d.code_base), bytes);
                        let _ = std::fs::write(format!("{dir}/cs-{:x}.txt", d.code_base), format!("program {:#x} rsrc1 {:#x} rsrc2 {:#x} wave{} groups {:?} threads {:?}\nuser {:x?}\nV#s {:x?}\nwrites {:x?}\nreads {:x?}\ndescriptor words {:x?}\n{why}\n", d.code_base, d.rsrc1, d.rsrc2, d.wave, d.groups, d.threads, d.user, d.buffers, d.writes, d.reads, d.desc_reads));
                    }
                    // Put the translated bytes back where the native run changed them.
                    restore(m, d, &before, &after);
                    record(d.code_base, Err(why.clone()));
                    Err(why)
                }
            }
        }
        Ok(None) => Err("no check buffers".into()),
        Err(e) => {
            if e.starts_with("STOP") {
                STOPPED.store(true, Relaxed);
                crate::error!("native compute replace stopped: {e}");
            } else {
                refused(d.code_base, &e);
            }
            Err(e)
        }
    }
}

/// Copies the translated result back over the spans the native run changed (only those: other
/// queues may write other parts of a pool).
fn restore(m: &Mirror, d: &CsIn, before: &GpuBuf, after: &GpuBuf) {
    let gfx12 = m.dev.info.gfx.is_some_and(|g| g.is_gfx12());
    let mut ib = Ib::new(gfx12);
    let mut at = 0u64;
    for &(va, n) in &d.writes {
        let mut a = vec![0u8; n as usize];
        let mut b = vec![0u8; n as usize];
        before.read(at, &mut a);
        after.read(at, &mut b);
        let mut k = 0usize;
        while k < n as usize {
            if a[k] == b[k] {
                k += 1;
                continue;
            }
            let s = k;
            while k < n as usize && a[k] != b[k] {
                k += 1;
            }
            ib.dma_copy(before.va + at + s as u64, va + s as u64, (k - s) as u64);
        }
        at += n.next_multiple_of(256);
    }
    let mut g = CS.lock();
    let Some(cs) = g.as_mut() else { return };
    cs.done += 1;
    let n = cs.done;
    ib.release(cs.label.va, Some(n), true, true);
    let next = cs.q.submitted() + 1;
    let ok = m.vm.with_bo_list(|| check::E2_SUBMITTED.store(next, std::sync::atomic::Ordering::Release), |l| cs.q.submit(&mut ib, &[], l)).ok().and_then(|r| r.ok()).is_some_and(|t| cs.q.wait(t.seq, Duration::from_secs(2)).unwrap_or(false));
    if !ok || cs.label.read_u64(0) != n {
        STOPPED.store(true, Relaxed);
        crate::error!("native compute replace stopped: check restore did not complete");
    }
}

/// Runs `d` natively; with `check`, the write set is copied before and after the dispatch and
/// those two copies are returned.
fn run_inner(m: &Mirror, d: &CsIn, check: bool) -> Result<Option<(GpuBuf, GpuBuf)>, String> {
    let mut g = CS.lock();
    if g.is_none() {
        let q = Queue::new(&m.dev, check::E2_QUEUE, Engine::Compute { ring: 0 })?;
        let _ = check::E2_HANDLE.set(q.handle());
        *g = Some(Cs { q, label: GpuBuf::new(&m.dev, 4096, false, false)?, blocks: Vec::new(), used: 0, programs: HashMap::new(), done: 0 });
    }
    let cs = g.as_mut().unwrap();
    if let Some(why) = crate::gpu::images::native_buffers_alias_images(&d.writes, &d.reads) {
        return Err(why.into());
    }
    let (code_va, vgprs) = program(cs, m, d)?;
    // Mapping held through completion: every declared range must be mirrored now.
    let mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
    for &(va, n) in d.writes.iter().chain(&d.reads) {
        if mapping.phys_run(va, n).is_none() {
            return Err("buffer range not mirrored".into());
        }
    }
    let wbytes: u64 = d.writes.iter().map(|w| w.1.next_multiple_of(256)).sum();
    let scratch = if check {
        if wbytes > 64 << 20 {
            return Err("write set over 64 MiB: not checkable".into());
        }
        Some((GpuBuf::new(&m.dev, wbytes.max(4096), false, false)?, GpuBuf::new(&m.dev, wbytes.max(4096), false, false)?))
    } else {
        None
    };
    let granule = if d.wave == 32 { 8 } else { 4 };
    let disp = Dispatch {
        code_va,
        rsrc1: (d.rsrc1 & !0x3f) | ((d.rsrc1 & 0x3f).max((vgprs - 1) / granule)),
        rsrc2: d.rsrc2,
        rsrc3: 0,
        threads: d.threads,
        groups: d.groups,
        tmpring: 0,
        user: d.user.clone(),
        initiator: d.initiator,
    };
    let gfx12 = m.dev.info.gfx.is_some_and(|g| g.is_gfx12());
    let mut ib = Ib::new(gfx12);
    ib.acquire_inv();
    if let Some((save, _)) = &scratch {
        let mut at = 0;
        for &(va, n) in &d.writes {
            ib.dma_copy(va, save.va + at, n);
            at += n.next_multiple_of(256);
        }
        ib.acquire_inv();
    }
    ib.dispatch(&disp);
    ib.cs_partial_flush();
    if let Some((_, after)) = &scratch {
        ib.acquire_inv();
        let mut at = 0;
        for &(va, n) in &d.writes {
            ib.dma_copy(va, after.va + at, n);
            at += n.next_multiple_of(256);
        }
    }
    cs.done += 1;
    let n = cs.done;
    ib.release(cs.label.va, Some(n), true, true);
    let next = cs.q.submitted() + 1;
    let submit = m.vm.with_bo_list(|| check::E2_SUBMITTED.store(next, std::sync::atomic::Ordering::Release), |l| cs.q.submit(&mut ib, &[], l)).map_err(|e| format!("bo list: {e}"))?;
    let t = submit.map_err(|e| format!("STOP submit: {e:?}"))?;
    if !cs.q.wait(t.seq, Duration::from_secs(2)).map_err(|e| format!("STOP wait: {e:?}"))? {
        std::mem::forget(scratch);
        return Err(format!("STOP native dispatch {:#x} did not complete in 2 s", d.code_base));
    }
    if let Some(f) = m.dev.new_fault() {
        return Err(format!("STOP VM fault {f:?} (program {:#x})", d.code_base));
    }
    if cs.label.read_u64(0) != n {
        return Err("STOP end label missing".into());
    }
    drop(mapping);
    Ok(scratch)
}

