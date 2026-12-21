//! G4c (`DS_NATIVE_COMPUTE=replace`): an admitted compute dispatch (`gpu::native_cs`) runs
//! natively, through the guest's own buffers in the native VM mirror, instead of translated.
//! The caller has flushed the translated queue (every earlier write complete) and notes the
//! declared write set as GPU-written afterwards. The program is prepared with the dispatch's
//! descriptor snapshots (the program store keys the listing they produce).
//!
//! `DS_NATIVE_COMPUTE_VERIFY=N` (with `_EVERY=K`): every K-th dispatch of a program, up to N
//! per program, keeps the native result, restores the write set and lets the translated
//! dispatch run too; the caller then compares the two (`Verify::compare`).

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
    verified: HashMap<u64, u32>,
    done: u64,
}

static CS: Mutex<Option<Cs>> = Mutex::new(None);
static STOPPED: AtomicBool = AtomicBool::new(false);
/// Replaced, refused, verified dispatches, verify mismatches, native µs total.
pub static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn verify_n() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_u32("DS_NATIVE_COMPUTE_VERIFY", 0))
}

fn verify_every() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_u32("DS_NATIVE_COMPUTE_VERIFY_EVERY", 1).max(1))
}

fn replace_max() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_COMPUTE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX))
}

pub fn wanted() -> bool {
    !STOPPED.load(Relaxed) && matches!(MIRROR.get(), Some(Some(_))) && COUNTS[0].load(Relaxed) < replace_max()
}

/// A verified dispatch's native result: the caller runs the translated dispatch, waits for
/// it, then calls `compare`.
pub struct Verify {
    native: GpuBuf,
    pre: GpuBuf,
    ranges: Vec<(u64, u64)>,
    code_base: u64,
    /// Mismatch dump: guest code and a description of the dispatch.
    words: std::sync::Arc<Vec<u32>>,
    about: String,
}

impl Verify {
    pub fn ranges(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    pub fn compare(self) {
        self.compare_noting("")
    }

    pub fn compare_noting(self, note: &str) {
        let mut at = 0u64;
        let (mut differ, mut total, mut first) = (0u64, 0u64, None);
        // Differing bytes: native left the old value / translated left it / both changed it.
        let mut classes = [0u64; 3];
        for &(va, n) in &self.ranges {
            let mut native = vec![0u8; n as usize];
            self.native.read(at, &mut native);
            let mut pre = vec![0u8; n as usize];
            self.pre.read(at, &mut pre);
            // SAFETY: guest memory the caller found readable when the dispatch was admitted;
            // the translated dispatch completed.
            let guest = unsafe { std::slice::from_raw_parts(va as *const u8, n as usize) };
            for (k, (a, b)) in native.iter().zip(guest).enumerate() {
                if a != b {
                    differ += 1;
                    classes[if *a == pre[k] { 0 } else if *b == pre[k] { 1 } else { 2 }] += 1;
                    first.get_or_insert((va + k as u64, *a, *b));
                }
            }
            total += n;
            at += n.next_multiple_of(256);
        }
        COUNTS[2].fetch_add(1, Relaxed);
        if differ != 0 {
            COUNTS[3].fetch_add(1, Relaxed);
        }
        if differ != 0 {
            if let Ok(dir) = std::env::var("DS_NATIVE_COMPUTE_DUMP") {
                let _ = std::fs::create_dir_all(&dir);
                let bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{dir}/cs-{:x}.bin", self.code_base), bytes);
                let mut diff = String::new();
                let mut at = 0u64;
                for &(va, n) in &self.ranges {
                    let mut native = vec![0u8; n as usize];
                    self.native.read(at, &mut native);
                    let mut pre = vec![0u8; n as usize];
                    self.pre.read(at, &mut pre);
                    let guest = unsafe { std::slice::from_raw_parts(va as *const u8, n as usize) };
                    let mut shown = 0;
                    for k in (0..n as usize).step_by(4) {
                        let w = |b: &[u8]| u32::from_le_bytes(b[k..(k + 4).min(b.len())].try_into().unwrap_or([0; 4]));
                        if k + 4 <= n as usize && w(&native) != w(guest) && shown < 24 {
                            diff += &format!("  {:#x} (+{k:#x}): pre {:#010x} native {:#010x} translated {:#010x}\n", va + k as u64, w(&pre), w(&native), w(guest));
                            shown += 1;
                        }
                    }
                    at += n.next_multiple_of(256);
                }
                let _ = std::fs::write(format!("{dir}/cs-{:x}.txt", self.code_base), format!("{}\n{diff}", self.about));
            }
        }
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let n = LOGGED.fetch_add(1, Relaxed) + 1;
        if differ != 0 || n <= 32 || n.is_power_of_two() {
            match first {
                None => crate::info!("native compute verify: program {:#x}: {total} bytes in {} ranges, all equal", self.code_base, self.ranges.len()),
                Some((va, a, b)) => crate::info!("native compute verify: program {:#x}: {differ} of {total} bytes differ in {} ranges, first at {va:#x} (native {a:#04x}, translated {b:#04x}); only translated changed {}, only native changed {}, both {} {note}", self.code_base, self.ranges.len(), classes[0], classes[1], classes[2]),
            }
        }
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

/// Runs `d` natively. Ok(None): replaced. Ok(Some(v)): verify, the translated dispatch must
/// run too, then `v.compare()`. Err: the translated dispatch runs instead (a message starting
/// with STOP stops further replacement).
pub fn run(d: &CsIn) -> Result<Option<Verify>, String> {
    let Some(Some(m)) = MIRROR.get() else { return Err("no native VM mirror".into()) };
    let t0 = Instant::now();
    let r = run_inner(m, d);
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
                static N: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
                let mut g = N.lock();
                let c = g.get_or_insert_with(Default::default).entry(e.clone()).or_insert(0);
                *c += 1;
                if *c <= 2 || c.is_power_of_two() {
                    crate::info!("native compute replace: translated instead ({}x): program {:#x}: {e}", *c, d.code_base);
                }
            }
        }
    }
    let n = COUNTS[0].load(Relaxed);
    if r.is_ok() && (n <= 4 || n.is_power_of_two()) {
        crate::info!(
            "native compute replace: {n} replaced, {} refused, {} verified ({} differ), {:.1} us mean native path; last program {:#x} groups {:?} threads {:?}, writes {:x?}",
            COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed), COUNTS[3].load(Relaxed),
            COUNTS[4].load(Relaxed) as f64 / n.max(1) as f64, d.code_base, d.groups, d.threads, d.writes
        );
    }
    r
}

fn run_inner(m: &Mirror, d: &CsIn) -> Result<Option<Verify>, String> {
    let mut g = CS.lock();
    if g.is_none() {
        let q = Queue::new(&m.dev, check::E2_QUEUE, Engine::Compute { ring: 0 })?;
        let _ = check::E2_HANDLE.set(q.handle());
        *g = Some(Cs { q, label: GpuBuf::new(&m.dev, 4096, false, false)?, blocks: Vec::new(), used: 0, programs: HashMap::new(), verified: HashMap::new(), done: 0 });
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
    let verify = verify_n() > 0 && {
        let c = cs.verified.entry(d.code_base).or_insert(0);
        *c += 1;
        let k = verify_every();
        *c % k == 0 && *c / k <= verify_n()
    };
    let wbytes: u64 = d.writes.iter().map(|w| w.1.next_multiple_of(256)).sum();
    let scratch = if verify && wbytes <= 64 << 20 {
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
    if let Some((save, native)) = &scratch {
        ib.acquire_inv();
        let mut at = 0;
        for &(va, n) in &d.writes {
            ib.dma_copy(va, native.va + at, n);
            ib.dma_copy(save.va + at, va, n);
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
    Ok(scratch.map(|(pre, native)| Verify { native, pre, ranges: d.writes.clone(), code_base: d.code_base, words: d.words.clone(), about: format!("program {:#x} rsrc1 {:#x} rsrc2 {:#x} wave{} groups {:?} threads {:?} initiator {:#x}\nuser {:x?}\nV#s {:x?}\nwrites {:x?}\nreads {:x?}", d.code_base, d.rsrc1, d.rsrc2, d.wave, d.groups, d.threads, d.initiator, d.user, d.buffers, d.writes, d.reads) }))
}
