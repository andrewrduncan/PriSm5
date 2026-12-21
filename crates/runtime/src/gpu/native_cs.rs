//! G4c census (`DS_NATIVE_COMPUTE=census`): which of a title's compute dispatches a native
//! dispatch could replace with a declared write set (ARCH-SPEC §15 (2)). Admitted: every
//! resource is a buffer, and every written buffer's V# is fixed at dispatch time (user data or
//! a constant), so its range is known before the dispatch runs. Images, global stores and
//! picked or run-time V#s are refused (counted per reason). Logged every 300 flips.

use super::cp::{Cp, Space};
use rdna::analysis::{Prov, ResKind};
use rdna::reenc::{ComputeLaunch, ComputePlan, NativeGfx};
use std::collections::HashMap;

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS_NATIVE_COMPUTE").ok().as_deref(), Some("census" | "replace")))
}

/// G4c (`DS_NATIVE_COMPUTE=replace`, with `DS_NATIVE_VM=1`): admitted dispatches run natively
/// instead of translated (`native_vm::cs_native`).
pub fn replace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_COMPUTE").ok().as_deref() == Some("replace"))
}

/// An admitted dispatch with its dispatch-time descriptor snapshots and declared ranges.
pub struct CsIn {
    pub code_base: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub wave: u8,
    pub words: std::sync::Arc<Vec<u32>>,
    pub user: Vec<u32>,
    pub buffers: Vec<Option<[u32; 4]>>,
    pub threads: [u32; 3],
    pub groups: [u32; 3],
    pub initiator: u32,
    /// Byte ranges written (the write set) and read.
    pub writes: Vec<(u64, u64)>,
    pub reads: Vec<(u64, u64)>,
    /// Guest words the descriptors were resolved from (pointer chains, descriptor tables).
    pub desc_reads: Vec<(u64, u64)>,
    /// A written buffer is also read, or overlaps a read range or descriptor words: a second
    /// run is not idempotent, so the program cannot be checked after the translated dispatch.
    pub rmw: bool,
}

fn overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(x, n)| b.iter().any(|&(y, m)| x < y + m && y < x + n))
}

pub fn code_base(cp: &Cp) -> u64 {
    let sh = |a: u32| cp.reg(Space::Sh, (a - 0xB000) / 4);
    (sh(0xB830) as u64) << 8 | (sh(0xB834) as u64 & 0xFF) << 40
}

/// Whether the census admitted the dispatch's program class.
pub fn admitted(cp: &Cp, initiator: u32) -> bool {
    let sh = |a: u32| cp.reg(Space::Sh, (a - 0xB000) / 4);
    let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
    let g = CENSUS.lock();
    g.as_ref().is_some_and(|c| matches!(c.verdicts.get(&(code_base(cp), sh(0xB848), sh(0xB84C), wave)), Some(Ok(()))))
}

/// After the translated queue's flush: resolves the dispatch, writes back video-memory homes
/// over every range it reads or writes and every descriptor word, and resolves it again; the
/// two must agree (None: the translated dispatch runs, counted as a refusal).
pub fn prepare_synced(cp: &Cp, e: &mut super::exec::Exec, groups: [u32; 3], initiator: u32) -> Option<CsIn> {
    let first = match prepare(cp, groups, initiator)? {
        Ok(d) => d,
        Err(why) => {
            crate::native_vm::cs_native::refused(code_base(cp), why);
            return None;
        }
    };
    let all: Vec<(u64, u64)> = first.writes.iter().chain(&first.reads).chain(&first.desc_reads).copied().collect();
    e.sync_for(&all, 1);
    let d = prepare(cp, groups, initiator)?.ok()?;
    if d.buffers != first.buffers || d.desc_reads != first.desc_reads {
        crate::native_vm::cs_native::refused(d.code_base, "descriptors changed when homes were written back");
        return None;
    }
    Some(d)
}

fn read_u32(a: u64, reads: &mut Vec<(u64, u64)>) -> Option<u32> {
    if a & 3 != 0 || !super::cp::guest_readable(a, 4) {
        return None;
    }
    reads.push((a, 4));
    let mut w = [unsafe { std::ptr::read_volatile(a as *const u32) }];
    super::forward::overlay(a, &mut w);
    Some(w[0])
}

fn ptr(p: &rdna::analysis::Ptr, user: &[u32], code_base: u64, reads: &mut Vec<(u64, u64)>) -> Option<u64> {
    use rdna::analysis::Ptr;
    let u = |i: u16| user.get(i as usize).copied();
    match p {
        Ptr::User(i) => Some(u(*i)? as u64 | (u(*i + 1)? as u64) << 32),
        Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
            let b = ptr(inner, user, code_base, reads)? + *off as u64;
            let v = read_u32(b, reads)? as u64 | (read_u32(b + 4, reads)? as u64) << 32;
            Some(if matches!(p, Ptr::Base(..)) { v & 0xFFFF_FFFF_FFFF } else { v })
        }
        Ptr::Pair(lo, hi, clear) => Some((u(*lo)? & !clear) as u64 | (u(*hi)? as u64 & 0xFFFF) << 32),
        Ptr::Pc(o) => Some(code_base + o),
    }
}

fn word(p: &Prov, user: &[u32], code_base: u64, reads: &mut Vec<(u64, u64)>) -> Option<u32> {
    match p {
        Prov::Const(c) => Some(*c),
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Mem(q, off) => {
            let b = ptr(q, user, code_base, reads)?;
            read_u32(b + *off as u64, reads)
        }
        Prov::PtrLo(q, b) => Some((ptr(q, user, code_base, reads)? + *b as u64) as u32),
        Prov::PtrHi(q, b) => Some(((ptr(q, user, code_base, reads)? + *b as u64) >> 32) as u32),
        _ => None,
    }
}

/// The largest buffer range a replaced dispatch may declare.
const RANGE_MAX: u64 = 256 << 20;

/// A V#'s byte range: base, and num_records bytes (stride 0) or records (stride bytes each).
pub fn vsharp_range(v: &[u32; 4]) -> Result<(u64, u64), &'static str> {
    let base = v[0] as u64 | (v[1] as u64 & 0xFFFF) << 32;
    let stride = (v[1] >> 16) & 0x3FFF;
    if v[3] & (1 << 23) != 0 {
        return Err("V# ADD_TID");
    }
    let n = v[2] as u64;
    let size = if stride == 0 { n } else { n * stride as u64 };
    if base == 0 || size == 0 {
        return Err("V# empty");
    }
    if size > RANGE_MAX {
        return Err("V# range over 256 MiB");
    }
    Ok((base, size))
}

/// The replacement candidate for the dispatch the registers describe, or why not (None: not
/// admitted by the census class at all).
pub fn prepare(cp: &Cp, groups: [u32; 3], initiator: u32) -> Option<Result<CsIn, &'static str>> {
    let sh = |a: u32| cp.reg(Space::Sh, (a - 0xB000) / 4);
    let code_base = (sh(0xB830) as u64) << 8 | (sh(0xB834) as u64 & 0xFF) << 40;
    let (rsrc1, rsrc2) = (sh(0xB848), sh(0xB84C));
    let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
    {
        let g = CENSUS.lock();
        if !matches!(g.as_ref()?.verdicts.get(&(code_base, rsrc1, rsrc2, wave)), Some(Ok(()))) {
            return None;
        }
    }
    Some(prepare_admitted(cp, code_base, rsrc1, rsrc2, wave, groups, initiator))
}

fn prepare_admitted(cp: &Cp, code_base: u64, rsrc1: u32, rsrc2: u32, wave: u8, groups: [u32; 3], initiator: u32) -> Result<CsIn, &'static str> {
    let sh = |a: u32| cp.reg(Space::Sh, (a - 0xB000) / 4);
    // COMPUTE_START_X/Y/Z: a dispatch offset is not re-emitted.
    if sh(0xB804) | sh(0xB808) | sh(0xB80C) != 0 {
        return Err("dispatch start offset");
    }
    let words = {
        let mut g = WORDS.lock();
        let m = g.get_or_insert_with(Default::default);
        match m.get(&code_base) {
            Some(w) => w.clone(),
            None => {
                let size = crate::hle::libs::agc::shader_code_size(code_base).unwrap_or_else(|| super::capture::scan_to_endpgm(code_base));
                if size == 0 || !super::cp::guest_readable(code_base, size as u64) {
                    return Err("program code not readable");
                }
                let b = unsafe { std::slice::from_raw_parts(code_base as *const u8, size & !3) };
                let w = std::sync::Arc::new(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>());
                m.insert(code_base, w.clone());
                w
            }
        }
    };
    let n_user = ((rsrc2 >> 1) & 31) as usize;
    let user: Vec<u32> = (0..n_user as u32).map(|i| sh(0xB900 + 4 * i)).collect();
    let plan = ComputePlan::new(&words, ComputeLaunch { code_base, rsrc1, rsrc2, wave, host: NativeGfx::Gfx11 }).map_err(|_| "plan")?;
    let resources = &plan.resources().resources;
    let mut buffers = vec![None; resources.len()];
    let (mut writes, mut reads, mut desc_reads) = (Vec::new(), Vec::new(), Vec::new());
    let mut rmw = false;
    for (i, r) in resources.iter().enumerate() {
        if r.kind != ResKind::Buffer {
            return Err("not a buffer");
        }
        rmw |= r.written && r.read;
        let d: Vec<u32> = r.dwords.iter().map(|p| word(p, &user, code_base, &mut desc_reads)).collect::<Option<_>>().ok_or("V# not resolvable")?;
        let v: [u32; 4] = d.try_into().map_err(|_| "V# size")?;
        let range = vsharp_range(&v)?;
        if !super::cp::guest_readable(range.0, range.1) {
            return Err("buffer range not guest memory");
        }
        if r.written {
            writes.push(range);
        } else {
            reads.push(range);
        }
        buffers[i] = Some(v);
    }
    let threads = [sh(0xB81C), sh(0xB820), sh(0xB824)];
    desc_reads.sort_unstable();
    desc_reads.dedup();
    if overlap(&writes, &desc_reads) {
        return Err("writes over its own descriptor words");
    }
    rmw |= overlap(&writes, &reads);
    Ok(CsIn { code_base, rsrc1, rsrc2, wave, words, user, buffers, threads, groups, initiator, writes, reads, desc_reads, rmw })
}

static WORDS: parking_lot::Mutex<Option<HashMap<u64, std::sync::Arc<Vec<u32>>>>> = parking_lot::Mutex::new(None);

#[derive(Default)]
struct Census {
    verdicts: HashMap<(u64, u32, u32, u8), Result<(), String>>,
    dispatches: u64,
    admitted: u64,
    refused: HashMap<String, u64>,
    programs: HashMap<u64, u64>,
    last_flip: u64,
}

static CENSUS: parking_lot::Mutex<Option<Census>> = parking_lot::Mutex::new(None);

fn classify(code_base: u64, rsrc1: u32, rsrc2: u32, wave: u8) -> Result<(), String> {
    let size = crate::hle::libs::agc::shader_code_size(code_base).unwrap_or_else(|| super::capture::scan_to_endpgm(code_base));
    if size == 0 || !super::cp::guest_readable(code_base, size as u64) {
        return Err("program code not readable".into());
    }
    let b = unsafe { std::slice::from_raw_parts(code_base as *const u8, size & !3) };
    let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let plan = ComputePlan::new(&words, ComputeLaunch { code_base, rsrc1, rsrc2, wave, host: NativeGfx::Gfx11 }).map_err(|e| {
        let s = e.0;
        s.split(':').next().unwrap_or(&s).to_string()
    })?;
    if let Ok(code) = rdna::decode_words(&words) {
        if let Some(shape) = super::verify::special_shape(&code) {
            return Err(format!("translated {shape}"));
        }
    }
    let p = plan.resources();
    if let Some(e) = p.errors.first() {
        return Err(format!("analysis: {}", e.split(':').next().unwrap_or(e)));
    }
    let fixed = |r: &rdna::analysis::Resource| !r.runtime && !r.picked && r.dwords.iter().all(|w| matches!(w, Prov::User(_) | Prov::Const(_) | Prov::Mem(..)));
    for r in &p.resources {
        match r.kind {
            ResKind::Buffer if r.written && !fixed(r) => return Err("written buffer, V# not fixed".into()),
            ResKind::Buffer if r.written && r.atomic => return Err("buffer atomics".into()),
            ResKind::Buffer if !fixed(r) => return Err("read buffer, V# not fixed".into()),
            ResKind::Buffer => {}
            ResKind::Image if r.written => return Err("storage image".into()),
            ResKind::Image | ResKind::Sampler => return Err("sampled image".into()),
            ResKind::Global if r.written => return Err("global stores".into()),
            ResKind::Global => return Err("global loads".into()),
            _ => return Err("descriptor table".into()),
        }
    }
    Ok(())
}

pub fn dispatch(cp: &Cp, initiator: u32) {
    let sh = |a: u32| cp.reg(Space::Sh, (a - 0xB000) / 4);
    let code_base = (sh(0xB830) as u64) << 8 | (sh(0xB834) as u64 & 0xFF) << 40;
    let (rsrc1, rsrc2) = (sh(0xB848), sh(0xB84C));
    let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
    let mut g = CENSUS.lock();
    let c = g.get_or_insert_with(Default::default);
    let flip = super::capture::flips();
    if flip != c.last_flip {
        c.last_flip = flip;
        if flip % 300 == 0 && c.dispatches > 0 {
            let mut top: Vec<_> = c.refused.iter().collect();
            top.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = top.iter().take(10).map(|(w, n)| format!("{w} {n}")).collect();
            let mut progs: Vec<_> = c.programs.iter().collect();
            progs.sort_by(|a, b| b.1.cmp(a.1));
            let progs: Vec<String> = progs.iter().take(8).map(|(p, n)| format!("{p:#x} {n}")).collect();
            crate::info!(
                "native compute census (flip {flip}): {} of {} dispatches admitted (buffers only, fixed written V#s), {} distinct programs; refused: {}; top admitted programs: {}",
                c.admitted, c.dispatches, c.verdicts.len(), top.join("; "), progs.join(", ")
            );
        }
    }
    let v = c.verdicts.entry((code_base, rsrc1, rsrc2, wave)).or_insert_with(|| classify(code_base, rsrc1, rsrc2, wave)).clone();
    c.dispatches += 1;
    match v {
        Ok(()) => {
            c.admitted += 1;
            *c.programs.entry(code_base).or_default() += 1;
        }
        Err(w) => *c.refused.entry(w).or_default() += 1,
    }
}
