//! Native graphics census (`DS_NATIVE_GFX=census`): which draws' register state the host-PM4
//! re-emitter would take natively. On every 30th flip, each draw's nonzero context, SH and
//! UCONFIG registers go through `backend_amd::pm4::reemit::State::from_guest` and
//! `Report::admit`. The verdict is cached per distinct state. Every 300 flips one line gives the
//! sampled draws admitted and the refusal reasons by count. Nothing is submitted; the
//! translated path is unchanged.
//!
//! Programs: the draw's NGG (ES) and pixel programs also go through
//! `rdna::reenc::prepare_graphics` (no lift), host gfx11. Their descriptor dwords are read from
//! guest memory at the draw: the user data, guest memory and pending CP writes, as the
//! translated path reads them. The verdict is cached per (stage, code address, RSRC1/2,
//! descriptor words). At most 64 new preparations run per sampled flip; draws beyond that
//! count as "pending". A draw is fully admitted when its state and both programs are.

use super::cp::{Cp, Space};

/// The register state a draw is admitted from: the live command processor (`Cp`), or a
/// recorded state (a work list's node, for Composite's graphics pieces, R2 05:38Z).
pub trait GfxRegs {
    fn reg(&self, space: Space, index: u32) -> u32;
    /// The registers of `space` up to the highest index written (every later one is zero),
    /// at most `cap`.
    fn regs_written(&self, space: Space, cap: usize) -> &[u32];
}

impl GfxRegs for Cp {
    fn reg(&self, space: Space, index: u32) -> u32 {
        Cp::reg(self, space, index)
    }
    fn regs_written(&self, space: Space, cap: usize) -> &[u32] {
        Cp::regs_written(self, space, cap)
    }
}
use backend_amd::pm4::reemit::State;
use rdna::analysis::{Prov, Ptr, ResKind};
use rdna::reenc::{self, DescriptorSnapshots, Descriptors, GraphicsLaunch, GraphicsPlan, GraphicsStage, NativeGfx};
use crate::native_vm::gfx_shadow::{DrawIn, StageIn};
use parking_lot::Mutex;
use std::collections::HashMap;

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS_NATIVE_GFX").ok().as_deref(), Some("census" | "shadow" | "replace")))
}

/// `DS_NATIVE_GFX=shadow`: the census, plus G4a shadow draws of fully admitted draws
/// (`native_vm::gfx_shadow`).
fn shadow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GFX").ok().as_deref() == Some("shadow"))
}

/// `DS_NATIVE_GFX=replace`: fully admitted direct draws are handed back to the CP
/// (`native_vm::gfx_shadow::replace`), which runs them natively into the translated path's own
/// images instead of drawing them. Every draw is examined, not only on sampled flips.
pub fn replace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GFX").ok().as_deref() == Some("replace"))
}

#[derive(Default)]
struct Census {
    /// State hash -> verdict (None: admitted).
    verdicts: HashMap<u64, Option<String>>,
    draws: u64,
    admitted: u64,
    refused: HashMap<String, u64>,
    last_flip: u64,
    /// (stage, code address, rsrc1, rsrc2, descriptor words hash) -> verdict (None: prepared).
    programs: HashMap<(u8, u64, u32, u32, u64), Option<String>>,
    /// Plain preparations that succeeded, by code, launch and descriptor class: a draw whose
    /// descriptors differ only in what the class leaves out (addresses, sizes) prepares alike.
    class_ok: std::collections::HashSet<(u8, u64, u32, u32, u8, Vec<u32>)>,
    /// Guest code address -> code words (once read).
    code: HashMap<u64, std::sync::Arc<Vec<u32>>>,
    /// (stage, code address, rsrc1, rsrc2, wave) -> the plan's resources (kind, dword
    /// provenance), colour-only replacement proof, or why the plan was refused.
    resources: HashMap<(u8, u64, u32, u32, u8), Result<(std::sync::Arc<Vec<(ResKind, Vec<Prov>)>>, bool, bool, std::sync::Arc<String>, std::sync::Arc<(Vec<bool>, Vec<Option<Option<u32>>>)>), String>>,
    /// Pixel programs (by `programs` key) admitted through the host image table (replace mode).
    host_tables: std::collections::HashSet<(u8, u64, u32, u32, u64)>,
    new_this_flip: u32,
    full: u64,
    pending: u64,
    prog_refused: HashMap<String, u64>,
    /// Fully admitted draws by (ES, PS) code address, and whether direct.
    full_pairs: HashMap<(u64, u64), (u64, u64)>,
}

fn read_u32(a: u64) -> Option<u32> {
    if a & 3 != 0 || !super::cp::guest_readable(a, 4) {
        return None;
    }
    let mut w = [unsafe { std::ptr::read_volatile(a as *const u32) }];
    super::forward::overlay(a, &mut w);
    Some(w[0])
}

fn ptr(p: &Ptr, user: &[u32], code_base: u64) -> Option<u64> {
    let u = |i: u16| user.get(i as usize).copied();
    match p {
        Ptr::User(i) => Some(u(*i)? as u64 | (u(*i + 1)? as u64) << 32),
        Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
            let b = ptr(inner, user, code_base)? + *off as u64;
            let v = read_u32(b)? as u64 | (read_u32(b + 4)? as u64) << 32;
            Some(if matches!(p, Ptr::Base(..)) { v & 0xFFFF_FFFF_FFFF } else { v })
        }
        Ptr::Pair(lo, hi, clear) => Some((u(*lo)? & !clear) as u64 | (u(*hi)? as u64 & 0xFFFF) << 32),
        Ptr::Pc(o) => Some(code_base + o),
    }
}

/// A descriptor dword at the draw; None for provenances the census does not evaluate (tables,
/// computed values): the preparation then has no proof for that resource and says so.
pub(crate) fn word(p: &Prov, user: &[u32], code_base: u64) -> Option<u32> {
    match p {
        Prov::Const(c) => Some(*c),
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Mem(q, off) => read_u32(ptr(q, user, code_base)? + *off as u64),
        Prov::PtrLo(q, b) => Some((ptr(q, user, code_base)? + *b as u64) as u32),
        Prov::PtrHi(q, b) => Some(((ptr(q, user, code_base)? + *b as u64) >> 32) as u32),
        _ => None,
    }
}

impl Census {
    /// One stage of the draw: `lo` is the SH index of SPI_SHADER_PGM_LO, `rsrc`/`user` of its
    /// RSRC1 and USER_DATA_0. None: prepared.
    fn program(&mut self, cp: &(impl GfxRegs + ?Sized), stage: GraphicsStage, lo: u32, rsrc: u32, user_at: u32, wave: u8) -> Result<StageIn, String> {
        let sh = |i: u32| cp.reg(Space::Sh, i);
        let code_base = (sh(lo) as u64) << 8 | (sh(lo + 1) as u64 & 0xFF) << 40;
        let (rsrc1, rsrc2) = (sh(rsrc), sh(rsrc + 1));
        if code_base == 0 {
            return Err("no program".into());
        }
        let words = match self.code.get(&code_base) {
            Some(w) => w.clone(),
            None => {
                let size = crate::hle::libs::agc::shader_code_size(code_base).unwrap_or_else(|| super::capture::scan_to_endpgm(code_base));
                if size == 0 || !super::cp::guest_readable(code_base, size as u64) {
                    return Err("program code not readable".into());
                }
                let b = unsafe { std::slice::from_raw_parts(code_base as *const u8, size & !3) };
                let w = std::sync::Arc::new(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>());
                self.code.insert(code_base, w.clone());
                w
            }
        };
        let user: Vec<u32> = (0..32).map(|i| sh(user_at + i)).collect();
        let launch = GraphicsLaunch { code_base, rsrc1, rsrc2, wave, host: NativeGfx::Gfx11, stage };
        let (resources, color_only, host_ok, host_why, res_info) = self
            .resources
            .entry((stage as u8, code_base, rsrc1, rsrc2, wave))
            .or_insert_with(|| {
                let plan = GraphicsPlan::new(&words, launch).map_err(|e| e.0)?;
                let code = rdna::decode_words(&words).map_err(|e| e.0)?;
                let resources = &plan.resources().resources;
                let fixed = |resource: &rdna::analysis::Resource| !resource.written && !resource.runtime && !resource.picked
                    && resource.dwords.iter().all(|word| matches!(word, Prov::User(_) | Prov::Const(_) | Prov::Mem(..) | Prov::PtrLo(..) | Prov::PtrHi(..)));
                let no_stores = !rdna::translate::writes_memory(&code);
                // A read-only global base whose loads all sit at constant offsets (`extent`):
                // the draw syncs exactly those bytes, as for a buffer's range.
                let fixed_global = |r: &rdna::analysis::Resource| r.kind == ResKind::Global && fixed(r);
                let color_only = no_stores && resources.iter().all(|resource| (resource.kind == ResKind::Buffer && fixed(resource)) || fixed_global(resource));
                // As colour-only, plus read-only images and samplers with fixed descriptors: the
                // host image table route (its views are leased with the draw's target).
                // Image and sampler descriptors may come from guest memory: the draw-time snapshot
                // (resolved below, else refused) is what the translated draw's lookup reads too.
                // Stores only to images (storage views leased with the draw, writable table
                // slots): the host route may take them too.
                let image_stores = !no_stores && resources.iter().any(|r| r.written) && resources.iter().all(|r| !r.written || r.kind == ResKind::Image);
                let host_ok = (no_stores || image_stores) && resources.iter().all(|resource| match resource.kind {
                    ResKind::Buffer => fixed(resource),
                    ResKind::Global => fixed_global(resource),
                    ResKind::Image => !resource.runtime && !resource.picked,
                    ResKind::Sampler => !resource.written && !resource.runtime && !resource.picked,
                    _ => false,
                });
                let writable: Vec<bool> = resources.iter().map(|r| r.kind == ResKind::Image && r.written).collect();
                // Why the host table route is closed (NATIVE 01:34Z), for the skip log.
                let host_why = if !no_stores && !image_stores { "stores other than image stores".to_string() } else {
                    resources.iter().enumerate().find_map(|(i, r)| {
                        let bad = match r.kind {
                            ResKind::Buffer => !fixed(r),
                            ResKind::Global => !fixed_global(r),
                            ResKind::Image => r.runtime || r.picked,
                            ResKind::Sampler => r.written || r.runtime || r.picked,
                            _ => true,
                        };
                        bad.then(|| format!("resource {i} {:?}: written {} runtime {} picked {} dwords {:?}", r.kind, r.written, r.runtime, r.picked, r.dwords))
                    }).unwrap_or_default()
                };
                Ok((std::sync::Arc::new(resources.iter().map(|r| (r.kind, r.dwords.clone())).collect()), color_only, host_ok, std::sync::Arc::new(host_why), std::sync::Arc::new((writable, resources.iter().map(|r| (r.kind == ResKind::Global).then_some(r.extent)).collect()))))
            })
            .clone()?;
        let loop_t0 = std::time::Instant::now();
        let writable = &res_info.0;
        let mut globals: Vec<(u64, u64)> = Vec::new();
        let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (i, r) in resources.iter().enumerate() {
            let Some(d) = r.1.iter().map(|p| word(p, &user, code_base)).collect::<Option<Vec<u32>>>() else { continue };
            // The verdict key leaves out base addresses (V# and T# bases, global pointers):
            // ring-allocated descriptors move every frame. The replacement prepares again with
            // the exact descriptors (`gfx_shadow::stage_host`) and refuses there.
            let mut k = d.clone();
            match r.0 {
                ResKind::Buffer if k.len() >= 2 => {
                    k[0] = 0;
                    k[1] &= !0xFFFF;
                }
                ResKind::Image if k.len() >= 2 => {
                    k[0] = 0;
                    k[1] &= !0xFF;
                }
                ResKind::Global => k.clear(),
                _ => {}
            }
            std::hash::Hash::hash(&(i, &k), &mut h);
            match r.0 {
                ResKind::Buffer => buffers[i] = d.try_into().ok(),
                ResKind::Sampler => samplers[i] = d.try_into().ok(),
                ResKind::Image => images[i] = d.try_into().ok(),
                ResKind::Global => {
                    // Constant offsets: the exact bytes; else the translated path's window.
                    if let (&[lo, hi], Some(extent)) = (d.as_slice(), res_info.1[i]) {
                        let a = (hi as u64) << 32 | lo as u64;
                        match extent {
                            Some(n) => globals.push((a, n as u64)),
                            None => globals.extend(super::exec::global_window(a)),
                        }
                    }
                }
                _ => {}
            }
        }
        if res_info.1.iter().filter(|e| e.is_some()).count() != globals.len() {
            return Err("global base address unresolved".into());
        }
        let key = (stage as u8, code_base, rsrc1, rsrc2, std::hash::Hasher::finish(&h));
        LOOP_NS.fetch_add(loop_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        LOOP_RES.fetch_add(resources.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let host = self.host_tables.contains(&key);
        let input = || StageIn { words: words.clone(), launch, user: user.clone(), buffers: buffers.clone(), samplers: samplers.clone(), images: images.clone(), color_only: color_only || host, host_images: host, writable: if host { writable.to_vec() } else { Vec::new() }, globals: globals.clone() };
        if let Some(v) = self.programs.get(&key) {
            return v.clone().map_or_else(|| Ok(input()), Err);
        }
        let miss_t0 = std::time::Instant::now();
        MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let plan = GraphicsPlan::new(&words, launch).map_err(|e| e.0)?;
        MISS_NS.fetch_add(miss_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let class = reenc::graphics_descriptor_class(&plan, &DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() })
            .ok()
            .map(|c| (stage as u8, code_base, rsrc1, rsrc2, wave, c));
        if class.as_ref().is_some_and(|c| self.class_ok.contains(c)) {
            if self.programs.len() >= 1 << 16 {
                self.programs.clear();
            }
            self.programs.insert(key, None);
            return Ok(input());
        }
        if self.new_this_flip >= 64 {
            return Err("pending".into());
        }
        self.new_this_flip += 1;
        let snapshots = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
        let mut v = reenc::prepare_graphics(&plan, Descriptors::Guest(snapshots)).err().map(|e| e.0);
        if let (None, Some(c)) = (&v, class) {
            if self.class_ok.len() >= 1 << 14 {
                self.class_ok.clear();
            }
            self.class_ok.insert(c);
        }
        // Replace mode: a pixel program refused for its images' host layout, with read-only
        // fixed descriptors and no scratch (one PS system SGPR, the primitive mask), takes the
        // host image table instead.
        let host_candidate = replace() && matches!(stage, GraphicsStage::Pixel) && v.as_deref().is_some_and(|e| e.contains("host image layout") || e.contains("unsupported image instruction"));
        if host_candidate && !(host_ok && rsrc2 & 1 == 0) {
            let why = if !host_ok { format!("host table skipped: {host_why}") } else { "host table skipped: scratch (RSRC2.SCRATCH_EN)".into() };
            crate::info!("native gfx replace: PS {code_base:#x} (rsrc1 {rsrc1:#x} rsrc2 {rsrc2:#x} wave{wave}, {} words): {} ; {why}", words.len(), v.as_deref().unwrap_or(""));
            if let Ok(dir) = std::env::var("DS_NATIVE_GFX_DUMP") {
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(format!("{dir}/ps-{code_base:x}.bin"), words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            }
            v = Some(format!("{} ({why})", v.unwrap_or_default()));
        }
        if host_candidate && host_ok && rsrc2 & 1 == 0 {
            let resolved = resources.iter().enumerate().all(|(i, r)| match r.0 {
                ResKind::Image => images[i].is_some(),
                ResKind::Sampler => samplers[i].is_some(),
                _ => true,
            });
            let views: Vec<bool> = resources.iter().enumerate().map(|(i, r)| resolved && r.0 == ResKind::Image && images[i].is_some()).collect();
            let proof = reenc::HostImageTableProof { resources: &views, writable_resources: &writable, ps_system_sgprs: 1 };
            let snapshots = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
            match reenc::prepare_graphics_host_images(&plan, snapshots, proof) {
                Ok(_) => {
                    v = None;
                    self.host_tables.insert(key);
                }
                Err(e) => {
                    crate::info!("native gfx replace: host table refused PS {code_base:#x} (rsrc1 {rsrc1:#x} rsrc2 {rsrc2:#x} wave{wave}, {} words): {}", words.len(), e.0);
                    if let Ok(dir) = std::env::var("DS_NATIVE_GFX_DUMP") {
                        let _ = std::fs::create_dir_all(&dir);
                        let _ = std::fs::write(format!("{dir}/ps-{code_base:x}.bin"), words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                    }
                    v = Some(format!("{} (host table: {})", v.unwrap_or_default(), e.0));
                }
            }
        }
        self.programs.insert(key, v.clone());
        let host = self.host_tables.contains(&key);
        let input = || StageIn { words: words.clone(), launch, user: user.clone(), buffers: buffers.clone(), samplers: samplers.clone(), images: images.clone(), color_only: color_only || host, host_images: host, writable: if host { writable.to_vec() } else { Vec::new() }, globals: globals.clone() };
        v.map_or_else(|| Ok(input()), Err)
    }
}

/// A refusal reason without its numbers (addresses, indices), so equal causes count together.
fn reason_class(stage: &str, why: &str) -> String {
    let mut s = String::with_capacity(why.len() + 4);
    s.push_str(stage);
    s.push_str(": ");
    let mut digits = false;
    for ch in why.chars().take(90) {
        if ch.is_ascii_hexdigit() && (digits || ch.is_ascii_digit()) {
            if !digits {
                s.push('#');
            }
            digits = true;
        } else {
            digits = false;
            s.push(ch);
        }
    }
    s
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// One draw (called with the CP state at the draw packet). Replace mode: the draw to run
/// natively instead of the translated one, if it qualifies.
pub fn draw(cp: &(impl GfxRegs + ?Sized), args: Option<&super::exec::DrawArgs>) -> Option<DrawIn> {
    let flip = super::capture::flips();
    let mut g = CENSUS.lock();
    let c = g.get_or_insert_with(Census::default);
    if flip != c.last_flip {
        c.last_flip = flip;
        c.new_this_flip = 0;
        if flip % 300 == 0 && c.draws > 0 {
            let mut p: Vec<_> = c.prog_refused.iter().collect();
            p.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = p.iter().take(8).map(|(r, n)| format!("{n}x {r}")).collect();
            crate::info!(
                "native gfx census (flip {flip}): {} of {} sampled draws fully admitted (state and both programs), {} pending, {} distinct programs; program refusals: {}",
                c.full,
                c.draws,
                c.pending,
                c.programs.len(),
                if top.is_empty() { "none".into() } else { top.join("; ") }
            );
            let mut pairs: Vec<_> = c.full_pairs.iter().collect();
            pairs.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = pairs.iter().take(12).map(|((e, p), (n, d))| format!("{e:#x}/{p:#x} {n} ({d} direct)")).collect();
            crate::info!("native gfx census (flip {flip}): {} fully admitted program pairs: {}", c.full_pairs.len(), top.join(", "));
            let mut reasons: Vec<_> = c.refused.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = reasons.iter().take(6).map(|(r, n)| format!("{n}x {r}")).collect();
            crate::info!(
                "native gfx census (flip {flip}): {} of {} sampled draws admitted, {} distinct states; refused: {}",
                c.admitted,
                c.draws,
                c.verdicts.len(),
                if top.is_empty() { "none".into() } else { top.join("; ") }
            );
        }
    }
    if flip % 30 != 0 && !(replace() && crate::native_vm::gfx_shadow::replace_wanted()) {
        if replace() {
            crate::native_vm::gfx_shadow::tally("replacement stopped or capped");
        }
        return None;
    }
    let census_t0 = std::time::Instant::now();
    let mut words: Vec<(u32, u32)> = Vec::with_capacity(512);
    for (space, base, n) in [(Space::Ctx, 0x28000u32, 0x2000usize), (Space::Sh, 0xB000, 0x400), (Space::Uc, 0x30000, 0x4000)] {
        for (i, &v) in cp.regs_written(space, n).iter().enumerate() {
            if v != 0 {
                words.push((base + 4 * i as u32, v));
            }
        }
    }
    // The verdict key: registers whose value (and presence) admission ignores (per-draw user
    // data, addresses copied as-is) are left out, so draws differing only there share a verdict.
    let ignored = admission_ignored();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for &(a, v) in &words {
        if !ignored.get(((a - 0xB000) / 4) as usize).copied().unwrap_or(false) {
            std::hash::Hash::hash(&(a, v), &mut h);
        }
    }
    let key = std::hash::Hasher::finish(&h);
    let census_t1 = std::time::Instant::now();
    let verdict = c
        .verdicts
        .entry(key)
        .or_insert_with(|| {
            VERDICT_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (s, r) = State::from_guest(words.iter().copied());
            r.admit(&s).err()
        })
        .clone();
    c.draws += 1;
    let state_ok = verdict.is_none();
    let mut first_why: Option<String> = None;
    match verdict {
        None => c.admitted += 1,
        Some(why) => {
            first_why = Some(format!("state: {why}"));
            *c.refused.entry(why).or_default() += 1
        }
    }
    // Programs: NGG primitive (ES registers: PGM_LO_ES 0xC8; RSRC and user data in the GS ones,
    // 0x8A and 0x8C) and pixel (0x08, 0x0A, 0x0C). Wave32 bits: VGT_SHADER_STAGES_EN.GS_W32_EN,
    // SPI_PS_IN_CONTROL.PS_W32_EN.
    let ctx = |a: u32| cp.reg(Space::Ctx, (a - 0x28000) / 4);
    let gs_wave = if ctx(0x28B54) & 1 << 22 != 0 { 32 } else { 64 };
    let ps_wave = if ctx(0x286D8) & 1 << 15 != 0 { 32 } else { 64 };
    let es = c.program(cp, GraphicsStage::Primitive, 0xC8, 0x8A, 0x8C, gs_wave);
    let ps = c.program(cp, GraphicsStage::Pixel, 0x08, 0x0A, 0x0C, ps_wave);
    census_profile(census_t1 - census_t0, census_t1.elapsed(), words.len());
    let mut pending = false;
    for (name, r) in [("es", &es), ("ps", &ps)] {
        if let Err(why) = r {
            if why == "pending" {
                pending = true;
            } else {
                let class = reason_class(name, why);
                first_why.get_or_insert_with(|| format!("program: {class}"));
                *c.prog_refused.entry(class).or_default() += 1;
            }
        }
    }
    if pending {
        c.pending += 1;
    } else if state_ok && es.is_ok() && ps.is_ok() {
        c.full += 1;
        let pair = (es.as_ref().map_or(0, |s| s.launch.code_base), ps.as_ref().map_or(0, |s| s.launch.code_base));
        let is_direct = args.is_some_and(|a| a.gpu.is_none() && a.base_vertex.unwrap_or(0) == 0 && a.first_instance == 0 && a.base_inst.is_none());
        let e = c.full_pairs.entry(pair).or_default();
        e.0 += 1;
        e.1 += is_direct as u64;
        // G4a: a direct draw (no GPU-written arguments, no base vertex or first instance).
        let direct = args.filter(|a| a.gpu.is_none() && a.base_vertex.unwrap_or(0) == 0 && a.first_instance == 0 && a.base_inst.is_none());
        if let (true, Some(a), Ok(es), Ok(ps)) = (shadow() || replace(), direct, es, ps) {
            let mask = ctx(0x28238);
            let targets: Vec<(u32, u32, u32, u64, u32)> = (0..8u32)
                .filter(|i| (ctx(0x28C70 + 0x3C * i) >> 2) & 0x1F != 0 && (mask >> (4 * i)) & 0xF != 0)
                .map(|i| {
                    let base = (ctx(0x28C60 + 0x3C * i) as u64) << 8 | (ctx(0x28E40 + 4 * i) as u64 & 0xFF) << 40;
                    (i, ctx(0x28C70 + 0x3C * i), ctx(0x28EC0 + 4 * i), base, ctx(0x28C6C + 0x3C * i))
                })
                .collect();
            let index = a.index.map(|(va, sz)| (va, sz, a.count));
            // A depth or stencil test that can act: a surface (DB_Z_INFO.FORMAT,
            // DB_STENCIL_INFO.FORMAT) and Z_ENABLE or STENCIL_ENABLE. Without a surface the test
            // passes (DeS's draw 8917 enables both with ALWAYS and no depth target).
            let dctl = ctx(0x28800);
            let db_render = ctx(0x28000);
            let depth = super::exec::draw::depth_surface(cp).is_some_and(|surface| {
                let has_z = super::images::aspects(surface.format).contains(super::hal::Aspects::DEPTH) && ctx(0x28040) & 3 != 0;
                let has_s = super::images::has_stencil(surface.format);
                (has_z && (dctl & 2 != 0 || db_render & 1 != 0)) || (has_s && (dctl & 1 != 0 || db_render & 2 != 0))
            });
            // DCC metadata of a single DCC target (CB_COLORn_DCC_BASE, _EXT): the caller checks
            // that the translated path's metadata claim would be a no-op for it.
            let dcc_meta = match targets.as_slice() {
                &[(i, info, ..)] if info & (1 << 28) != 0 => (ctx(0x28C94 + 0x3C * i) as u64) << 8 | (ctx(0x28EA0 + 4 * i) as u64 & 0xFF) << 40,
                _ => 0,
            };
            // A native depth target (G4 depth, DS_NATIVE_GFX_DEPTH=1 until verified in a title): Z_32_FLOAT without a stencil plane, one layer and
            // level, no clear, copy, resummarize or decompress (DB_RENDER_CONTROL [4:0], [12]).
            static DEPTH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let depth_on = *DEPTH_ON.get_or_init(|| std::env::var("DS_NATIVE_GFX_DEPTH").ok().as_deref() == Some("1"));
            let depth_target = if depth && depth_on {
                super::exec::draw::depth_surface(cp).filter(|s| {
                    let planes_ok = match s.format {
                        super::hal::Format::D32_SFLOAT => s.stencil_base == 0,
                        // D32 with its separate S8 plane (DB_STENCIL_INFO).
                        super::hal::Format::D32_SFLOAT_S8_UINT => s.stencil_base != 0 && s.planes[1].is_some(),
                        _ => false,
                    };
                    // DEPTH_CLEAR_ENABLE / STENCIL_CLEAR_ENABLE: whole-surface clears only (CP
                    // fills of the planes ahead of the draw); no copy, resummarize or decompress.
                    let clears_ok = db_render & 3 == 0 || super::exec::draw::scissor(cp, (s.width, s.height)) == (0, 0, s.width as i32, s.height as i32);
                    planes_ok && s.layers == 1 && s.levels == 1 && s.mip == 0 && s.slice == 0
                        && db_render & 0x100c == 0 && clears_ok && s.planes[0].is_some()
                }).map(|s| (s.base, s.width, s.height, s.planes[0].unwrap().sw, s.planes[1].map(|p| (s.stencil_base, p.sw))))
            } else {
                None
            };
            let depth_why: &'static str = if !(depth && depth_target.is_none()) { "" } else if !depth_on { "depth or stencil operation (DS_NATIVE_GFX_DEPTH off)" } else {
                match super::exec::draw::depth_surface(cp) {
                    None => "depth or stencil operation (no surface)",
                    Some(s) if !matches!(s.format, super::hal::Format::D32_SFLOAT | super::hal::Format::D32_SFLOAT_S8_UINT) => {
                        static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
                        let k = format!("{:?} stencil {:#x} {}x{} layers {} levels {}", s.format, s.stencil_base, s.width, s.height, s.layers, s.levels);
                        let mut g = SEEN.lock();
                        if !g.contains(&k) && g.len() < 16 {
                            crate::info!("native gfx replace: depth surface not D32_SFLOAT: {k} (DB_RENDER_CONTROL {db_render:#x})");
                            g.push(k);
                        }
                        "depth or stencil operation (not D32_SFLOAT)"
                    }
                    Some(s) if (s.stencil_base != 0) != s.planes[1].is_some() || (s.format == super::hal::Format::D32_SFLOAT) == (s.stencil_base != 0) => "depth or stencil operation (stencil plane layout)",
                    Some(s) if s.layers != 1 || s.slice != 0 => "depth or stencil operation (layered)",
                    Some(s) if s.levels != 1 || s.mip != 0 => "depth or stencil operation (mipped)",
                    Some(s) if db_render & 0x100c != 0 => {
                        static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
                        let mut g = SEEN.lock();
                        if !g.contains(&db_render) && g.len() < 16 {
                            g.push(db_render);
                            crate::info!("native gfx replace: depth operation DB_RENDER_CONTROL {db_render:#x} DB_DEPTH_CONTROL {dctl:#x} on {:?} {}x{}, {} colour targets (ES {:#x} PS {:#x})", s.format, s.width, s.height, targets.len(), es.launch.code_base, ps.launch.code_base);
                        }
                        "depth or stencil operation (copy or decompress)"
                    }
                    Some(_) if db_render & 3 != 0 => "depth or stencil operation (clear of part of the surface)",
                    Some(_) => "depth or stencil operation (no plane)",
                }
            };
            // Whole-surface clears of the native depth target: (depth bits, stencil) to fill.
            let depth_clear = match depth_target {
                Some((.., stencil)) if db_render & 3 != 0 => Some((
                    (db_render & 1 != 0 && ctx(0x28040) & 3 != 0).then(|| ctx(0x2802C)),
                    (db_render & 2 != 0 && stencil.is_some()).then(|| (ctx(0x28028) & 0xFF) as u8),
                )),
                _ => None,
            };
            let gfx12 = crate::native_vm::gfx_shadow::gfx12_active();
            let gfx1201_depth_veto = gfx12.then(|| {
                let supported_planes = depth_target.is_some_and(|(_, w, h, zsw, stencil)| {
                    (w, h, zsw) == (2560, 1440, 24) && stencil.is_some_and(|(_, sw)| sw == 24)
                });
                gfx1201_depth_veto(title_depth_writer_enabled(), depth, depth_clear.is_some(),
                    supported_planes, !targets.is_empty(), ctx)
            }).flatten();
            // A bound depth surface stays translated outside the opt-in GFX12 writer.
            let gfx1201_depth = gfx12 && gfx1201_depth_veto.is_none();
            let depth = if gfx12 {
                !gfx1201_depth && super::exec::draw::depth_surface(cp).is_some()
            } else {
                depth && depth_target.is_none()
            };
            let depth_target = if gfx12 && !gfx1201_depth { None } else { depth_target };
            let d = DrawIn { regs: words, es, ps, targets, depth, depth_target, count: a.count, instances: a.instances, index, dcc_meta, meta_idle: false, samples: Vec::new(), sample_slots: Vec::new(), storage: Vec::new(), storage_slots: Vec::new(), depth_clear, queued: None, colour_target: None };
            drop(g);
            // No colour target, no depth or stencil test or clear, and neither stage stores: the
            // translated draw returns without drawing (exec::draw "no writable attachments").
            if replace() && d.targets.is_empty() && !d.depth && d.depth_target.is_none() && d.es.color_only && d.ps.color_only
                && !d.es.writable.iter().chain(&d.ps.writable).any(|&w| w) && db_render & 3 == 0 && dctl & 7 == 0 {
                crate::native_vm::gfx_shadow::tally_noop();
                return None;
            }
            if replace() {
                // Refuse known unsupported work before flushing Vulkan.
                let why = if d.targets.len() > 8 || (d.targets.is_empty() && d.depth_target.is_none()) {
                    if d.targets.is_empty() {
                        static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
                        let k = (d.es.launch.code_base, d.ps.launch.code_base);
                        let mut g = SEEN.lock();
                        if !g.contains(&k) && g.len() < 24 {
                            g.push(k);
                            crate::info!("native gfx replace: no attachment: ES {:#x} PS {:#x} {}x{}; CB_TARGET_MASK {mask:#x} CB_COLOR0_INFO {:#x} DB_Z_INFO {:#x} DB_STENCIL_INFO {:#x} DB_DEPTH_CONTROL {dctl:#x} DB_RENDER_CONTROL {db_render:#x} DB_COUNT_CONTROL {:#x} depth surface {}; ES/PS colour-only {}/{}",
                                k.0, k.1, d.count, d.instances.max(1), ctx(0x28C70), ctx(0x28040), ctx(0x28044), ctx(0x28004), super::exec::draw::depth_surface(cp).map_or("none".to_string(), |s| format!("{:?} {}x{}", s.format, s.width, s.height)), d.es.color_only, d.ps.color_only);
                        }
                        "no colour or native depth target"
                    } else { "colour target count" }
                } else if d.depth {
                    if depth_why.is_empty() {
                        gfx1201_depth_veto.unwrap_or("depth or stencil operation")
                    } else {
                        depth_why
                    }
                } else if !d.es.color_only {
                    "ES not colour-only"
                } else if !d.ps.color_only {
                    "PS not colour-only"
                } else {
                    return Some(d);
                };
                note_refusal(why, &d);
                crate::native_vm::gfx_shadow::tally(why);
                return None;
            }
            if crate::native_vm::gfx_shadow::wanted() {
                crate::native_vm::gfx_shadow::draw(d);
            }
            return None;
        }
        if replace() {
            crate::native_vm::gfx_shadow::tally(if direct.is_none() { "indirect, base vertex or first instance" } else { "not in replace or shadow mode" });
        }
        return None;
    }
    if replace() {
        crate::native_vm::gfx_shadow::tally(&if pending { "program pending".to_string() } else { first_why.unwrap_or_else(|| "state or program refused".into()) });
    }
    None
}

/// The title writer's admission checks also provide the reason when the
/// generic depth checks would have accepted the draw.
fn gfx1201_depth_veto(
    writer_enabled: bool, depth_active: bool, clear: bool, supported_planes: bool,
    has_colour: bool, ctx: impl Fn(u32) -> u32,
) -> Option<&'static str> {
    let z_info = ctx(0x28040);
    let depth_control = ctx(0x28800);
    Some(if !writer_enabled {
        "GFX12 depth: title writer disabled"
    } else if z_info & (1 << 29) != 0 {
        "GFX12 depth: HTILE enabled"
    } else if !depth_active {
        "GFX12 depth: bound but inactive"
    } else if clear {
        "GFX12 depth: clear"
    } else if !supported_planes {
        "GFX12 depth: D32S8 plane layout or extent"
    } else if z_info & 0x000f_000f != 3 || ctx(0x28008) != 0 {
        "GFX12 depth: DB_Z_INFO or DB_DEPTH_VIEW"
    } else if depth_control & !0x76 != 0 || depth_control & 6 != 6 {
        "GFX12 depth: DB_DEPTH_CONTROL"
    } else if ctx(0x28000) != 0 || ctx(0x28004) != 0 {
        "GFX12 depth: DB_RENDER_CONTROL or DB_COUNT_CONTROL"
    } else if ctx(0x28048) != ctx(0x28050) || ctx(0x28068) != ctx(0x28070)
        || ctx(0x2804c) != ctx(0x28054) || ctx(0x2806c) != ctx(0x28074)
    {
        "GFX12 depth: read and write bases differ"
    } else if has_colour {
        "GFX12 depth: colour target bound"
    } else {
        return None;
    })
}

#[test]
fn gfx1201_depth_veto_reports_depth_state_ahead_of_colour() {
    let veto = |has_colour, register, value| {
        gfx1201_depth_veto(true, true, false, true, has_colour, |addr| {
            if addr == register { value } else {
                match addr {
                    0x28040 => 3,
                    0x28800 => 6,
                    _ => 0,
                }
            }
        })
    };
    assert_eq!(veto(false, 0, 0), None);
    assert_eq!(veto(true, 0, 0), Some("GFX12 depth: colour target bound"));
    assert_eq!(veto(true, 0x28040, 0x2000_0003), Some("GFX12 depth: HTILE enabled"));
    assert_eq!(veto(true, 0x28800, 7), Some("GFX12 depth: DB_DEPTH_CONTROL"));
    assert_eq!(veto(false, 0x28074, 1), Some("GFX12 depth: read and write bases differ"));
}

/// Logs each early replacement refusal reason once per (reason, ES, PS).
fn note_refusal(why: &'static str, d: &DrawIn) {
    static SEEN: Mutex<Option<std::collections::HashSet<(&'static str, u64, u64)>>> = Mutex::new(None);
    let key = (why, d.es.launch.code_base, d.ps.launch.code_base);
    if SEEN.lock().get_or_insert_with(Default::default).insert(key) {
        crate::info!("native gfx replace: refused early: {why} (ES {:#x}, PS {:#x}, {} targets, {}x{}; PS colour-only {}, host images {}; ES colour-only {})", key.1, key.2, d.targets.len(), d.count, d.instances.max(1), d.ps.color_only, d.ps.host_images, d.es.color_only);
        // DS_NATIVE_GFX_DUMP=<dir>: both programs' guest code, once per refusal.
        if let Ok(dir) = std::env::var("DS_NATIVE_GFX_DUMP") {
            let _ = std::fs::create_dir_all(&dir);
            for (stage, w) in [(&d.es, "es"), (&d.ps, "ps")] {
                let bytes: Vec<u8> = stage.words.iter().flat_map(|x| x.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{dir}/{w}-{:x}.bin", stage.launch.code_base), bytes);
            }
        }
    }
}

/// Why a draw is not admitted for a native piece (R2 05:56Z).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Refused(&'static str),
    /// An image needs a fast clear resolved (Vulkan work) first: Composite ends the piece and
    /// routes the resolve to Vulkan, or routes the draw to Vulkan.
    NeedsResolve(super::images::ImageKey),
    /// Indirect draws go to Vulkan for now (counted).
    Indirect,
}

impl From<super::images::NativeImageAdmissionError> for Why {
    fn from(e: super::images::NativeImageAdmissionError) -> Self {
        match e {
            super::images::NativeImageAdmissionError::NeedsResolve(k) => Why::NeedsResolve(k),
            super::images::NativeImageAdmissionError::Refused(r) => Why::Refused(r),
        }
    }
}

/// An admitted draw, plain data (no guard held): the draw (registers, programs, descriptors
/// and the prepared image tokens in it), its targets' tokens, and what it reads and writes.
/// Submission (the lease, imports, IB, ticket) is a separate step.
pub struct PreparedDraw {
    pub draw: DrawIn,
    pub colour: Vec<super::images::PreparedNativeColourTarget>,
    pub depth: Option<super::images::PreparedNativeDepthTarget>,
    /// Guest ranges of the read-only buffers (V# snapshots and global pointers).
    pub buffer_reads: Vec<(u64, u64)>,
    pub image_reads: Vec<super::images::NativeImageUse>,
    pub image_writes: Vec<super::images::NativeImageUse>,
}

/// Record the complete colour bindings in a refused legacy target group.
/// The observed registers establish the layout class, not the metadata extent.
pub(super) fn note_refused_group_metadata(regs: &(impl GfxRegs + ?Sized), draw: &DrawIn, surfaces: &[super::images::Surface]) {
    static CENSUS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*CENSUS.get_or_init(|| std::env::var_os("DS_NATIVE_GFX_METADATA_CENSUS").is_some_and(|value| value == "1")) { return; }

    type Binding = (usize, bool, u32, [u32; 12], [u32; 3]);
    static SEEN: Mutex<Option<std::collections::HashSet<Binding>>> = Mutex::new(None);
    let ctx = |addr| regs.reg(Space::Ctx, (addr - 0x28000) / 4);
    let control = [ctx(0x28808), ctx(0x28238), ctx(0x2823c)];
    let mut guard = SEEN.lock();
    let seen = guard.get_or_insert_with(Default::default);
    let flip = super::capture::flips();
    let depth = draw.depth_target.is_some();
    for (&(slot, ..), surface) in draw.targets.iter().zip(surfaces) {
        if seen.len() >= 128 { break; }
        let reg = |offset| ctx(0x28c60 + 0x3c * slot + offset);
        // BASE/HI, VIEW, INFO, ATTRIB, DCC_CONTROL, CMASK/HI, DCC_BASE/HI, ATTRIB2/3.
        let words = [reg(0), ctx(0x28e40 + 4 * slot), reg(0xc), reg(0x10), reg(0x14), reg(0x18),
            reg(0x1c), ctx(0x28e60 + 4 * slot), reg(0x34), ctx(0x28ea0 + 4 * slot),
            ctx(0x28ec0 + 4 * slot), ctx(0x28ee0 + 4 * slot)];
        if seen.insert((surfaces.len(), depth, slot, words, control)) {
            let kind = if surface.cmask { "CMASK" } else if surface.meta != 0 { "DCC" } else { "plain" };
            crate::info!("native gfx colour group metadata refusal: flip {flip} targets {} depth {depth} slot {slot} {kind} data {:#x} metadata {:#x} {:?} {}x{} control/target mask/shader mask {control:08x?} CB words {words:08x?}",
                surfaces.len(), surface.base, surface.meta, surface.format, surface.width, surface.height);
        }
    }
}

/// Admits an admitted-state draw (`draw`'s result) for a native piece from register state
/// alone: no Cp, no executor, no Vulkan recording or view creation (MEM's dry preparation).
/// Fast clears pending on any image come back as `Why::NeedsResolve`.
pub fn admit_draw(regs: &(impl GfxRegs + ?Sized), mut d: DrawIn) -> Result<PreparedDraw, Why> {
    use super::images;
    if d.depth {
        return Err(Why::Refused("depth or stencil operation"));
    }
    if d.ps.host_images {
        for (slot, t) in d.ps.images.iter().enumerate() {
            let Some(words) = t else { continue };
            let t = super::desc::Tsharp::decode(words);
            if d.ps.writable.get(slot).copied().unwrap_or(false) {
                d.storage.push(images::prepare_native_storage_dry(&t, None, false)?);
                d.storage_slots.push(slot);
            } else {
                d.samples.push(images::prepare_native_sample_dry(&t, None)?);
                d.sample_slots.push(slot);
            }
        }
    }
    let mut colour = Vec::with_capacity(d.targets.len());
    for k in 0..d.targets.len() {
        let i = d.targets[k].0;
        let s = super::exec::draw::color_surface(regs, i).ok().flatten().ok_or(Why::Refused("no colour surface"))?;
        if s.meta != 0 {
            // DCC/CMASK targets need the qualified metadata span (GTASPEED's DCC layout).
            return Err(Why::Refused("colour target metadata span not qualified"));
        }
        let span = crate::native_vm::gfx_shadow::target_span(&d, k).ok_or(Why::Refused("colour target layout"))?;
        colour.push(images::prepare_native_colour_target_dry(&s, span)?);
    }
    let depth = match crate::native_vm::gfx_shadow::depth_footprint(&d).map_err(Why::Refused)? {
        Some(request) => {
            let z = super::exec::draw::depth_surface(regs).ok_or(Why::Refused("no depth surface"))?;
            if z.meta != 0 {
                return Err(Why::Refused("depth target metadata span not qualified"));
            }
            Some(images::prepare_native_depth_target_dry(&z, request, None)?)
        }
        None => None,
    };
    let buffer_reads = if crate::native_vm::gfx_shadow::gfx12_active() {
        if !title_piece_enabled() {
            return Err(Why::Refused("GFX12 title graphics pieces are disabled"));
        }
        crate::native_vm::gfx_shadow::gfx12_piece::access(&d)
            .map_err(|_| Why::Refused("GFX12 piece shader, effects or Access unproved"))?
    } else {
        let mut reads: Vec<_> = d.es.buffers.iter().chain(&d.ps.buffers).flatten()
            .filter_map(|v| super::native_cs::vsharp_range(v).ok()).collect();
        reads.extend(d.es.globals.iter().chain(&d.ps.globals).copied());
        reads
    };
    if images::native_buffers_alias_images(&[], &buffer_reads).is_some() {
        return Err(Why::Refused("buffer read aliases a GPU-written image"));
    }
    let image_reads: Vec<_> = d.samples.iter().map(|p| p.image_use()).collect();
    let mut image_writes: Vec<_> = colour.iter().map(|c| c.image_use()).chain(d.storage.iter().map(|p| p.image_use())).collect();
    if let Some(z) = &depth {
        image_writes.push(z.image_use.clone());
    }
    if !images::native_draw_image_uses_disjoint(&image_reads, &image_writes) {
        return Err(Why::Refused("draw reads an image it writes"));
    }
    Ok(PreparedDraw { draw: d, colour, depth, buffer_reads, image_reads, image_writes })
}

/// The opt-in title arm excludes other command recorders and presentation
/// while a draw is submitted or compared. CPUs never wait for this exclusive
/// permit on admission: a busy draw can use its translated path.
static TITLE_PIECE_GATE: parking_lot::RwLock<()> = parking_lot::RwLock::new(());
static TITLE_PIECES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn title_piece_requested() -> bool {
    crate::native_vm::gfx_shadow::piece_mode() && !super::front::on()
}

pub(crate) fn title_piece_enabled() -> bool {
    title_piece_requested() && crate::native_vm::gfx_shadow::gfx12_active()
}

pub(crate) fn title_depth_writer_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    title_piece_enabled() && *ENABLED.get_or_init(|| {
        std::env::var_os("DS_NATIVE_GFX_GFX12_D32S8").is_some_and(|value| value == "1")
    })
}

pub(crate) fn title_pieces() -> u64 {
    TITLE_PIECES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) fn note_title_piece() {
    TITLE_PIECES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Wait for the CPU-retired predecessor of a strict sample. Charge every
/// wait to the arm, including attempts that later refuse before submission;
/// a fixed sample ordinal must not stall each subsequent translated draw.
pub(super) fn retire_title_sample_predecessor(point: u64) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    const MAX_ARM_WAIT_US: u64 = 900_000;
    const MAX_SAMPLE_WAIT_US: u64 = 300_000;
    static WAIT_US: AtomicU64 = AtomicU64::new(0);

    if super::exec::DEVICE_LOST.load(Ordering::Acquire) {
        return Err("GFX12 comparison predecessor device lost".into());
    }
    if super::exec::completed_seq() >= point {
        return Ok(());
    }
    // The exclusive title permit held by the caller serializes charges.
    let left = MAX_ARM_WAIT_US.saturating_sub(WAIT_US.load(Ordering::Relaxed));
    if left == 0 {
        return Err("GFX12 comparison predecessor wait budget exhausted".into());
    }
    let start = Instant::now();
    let done = super::exec::wait_done_for(point, Duration::from_micros(left.min(MAX_SAMPLE_WAIT_US)));
    WAIT_US.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
    if !done {
        return Err("GFX12 comparison translated point not retired".into());
    }
    Ok(())
}

/// Keep the reader for any recorder that can run concurrently with the main
/// graphics CP. Use the process configuration even before the mirror exists,
/// so an early recorder is excluded when the first native draw becomes ready.
pub(super) fn title_read() -> Option<parking_lot::RwLockReadGuard<'static, ()>> {
    title_piece_requested().then(|| TITLE_PIECE_GATE.read_recursive())
}

type TitleReader = parking_lot::RwLockReadGuard<'static, ()>;

thread_local! {
    static SUBMISSION_READER: std::cell::RefCell<Option<TitleReader>> = const { std::cell::RefCell::new(None) };
}

pub(super) struct TitleSubmissionPermit(std::marker::PhantomData<TitleReader>);

/// The competing immediate submission normally holds its reader through
/// prewalk, recording and rewind. A guest label can need the graphics CP
/// to advance, so its polling loop may temporarily release the reader.
pub(super) fn title_submission_read() -> Option<TitleSubmissionPermit> {
    let reader = title_read()?;
    SUBMISSION_READER.with(|slot| {
        assert!(slot.replace(Some(reader)).is_none(), "nested native title recorder");
    });
    Some(TitleSubmissionPermit(std::marker::PhantomData))
}

impl Drop for TitleSubmissionPermit {
    fn drop(&mut self) {
        SUBMISSION_READER.with(|slot| drop(slot.take()));
    }
}

/// Call only around a guest label poll. Cache work reached from the poll
/// takes its own reader permit and the original reader is restored before
/// the caller can update its recorder.
pub(super) fn poll_title_label<T>(poll: impl FnOnce() -> T) -> T {
    SUBMISSION_READER.with(|slot| {
        if let Some(reader) = slot.borrow_mut().as_mut() {
            parking_lot::RwLockReadGuard::unlocked(reader, poll)
        } else {
            poll()
        }
    })
}

#[cfg(test)]
#[test]
fn title_label_poll_yields_only_the_submission_reader() {
    let reader = TITLE_PIECE_GATE.read_recursive();
    SUBMISSION_READER.with(|slot| {
        assert!(slot.replace(Some(reader)).is_none());
    });
    let permit = TitleSubmissionPermit(std::marker::PhantomData);
    assert!(TITLE_PIECE_GATE.try_write().is_none());
    poll_title_label(|| {
        assert!(TITLE_PIECE_GATE.try_write().is_some());
        let guarded_work = TITLE_PIECE_GATE.read_recursive();
        assert!(TITLE_PIECE_GATE.try_write().is_none());
        drop(guarded_work);
    });
    assert!(TITLE_PIECE_GATE.try_write().is_none());
    drop(permit);
    assert!(TITLE_PIECE_GATE.try_write().is_some());
}

/// The main graphics CP calls this around the native draw and its sampled
/// reference. Retire the receipt before returning to translated work, even
/// if the graphics packet was the last one in an indirect buffer.
pub(super) fn with_title_writer(draw: impl FnOnce() -> bool) -> Option<bool> {
    let _writer = TITLE_PIECE_GATE.try_write()?;
    let drawn = draw();
    let start = PieceClock::now();
    if let Err(why) = finish_piece_handbacks() {
        super::exec::lose_device();
        crate::fatal_exit(crate::EXIT_DEVICE_LOST, &format!("native gfx12 title piece handback: {why}"));
    }
    if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
        crate::fatal_exit(crate::EXIT_DEVICE_LOST, "native gfx12 title piece stopped");
    }
    if drawn {
        let (wall, cpu) = start.elapsed_us();
        crate::info!("native gfx12 title piece {} retirement: wall {wall:.2} us CPU {cpu:.2} us", title_pieces());
    }
    Some(drawn)
}

#[derive(Clone, Copy)]
pub(crate) struct PieceClock(std::time::Instant, u64);

impl PieceClock {
    fn cpu_ns() -> u64 {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: the kernel initializes the supplied value for this thread.
        if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } != 0 {
            return 0;
        }
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }

    pub(crate) fn now() -> Self {
        Self(std::time::Instant::now(), Self::cpu_ns())
    }

    pub(crate) fn elapsed_us(self) -> (f64, f64) {
        (self.0.elapsed().as_secs_f64() * 1e6, Self::cpu_ns().saturating_sub(self.1) as f64 / 1e3)
    }
}

/// Capture the exact mapped inputs for the sampled replay. A changed input
/// invalidates the comparison even when the output happens to match.
pub(super) fn title_piece_input_snapshot(reads: &[(u64, u64)]) -> Result<Vec<(u64, crate::sections::Sec, u64, Vec<u8>)>, String> {
    let mapping = crate::mem::mapping_read_for(std::time::Duration::from_millis(100))
        .ok_or("GFX12 verification mappings busy")?;
    let total = reads.iter().try_fold(0u64, |n, &(_, size)| n.checked_add(size))
        .ok_or("GFX12 verification input overflow")?;
    if total > 16 << 20 { return Err("GFX12 verification input snapshot too large".into()); }
    reads.iter().map(|&(base, size)| {
        let end = base.checked_add(size).ok_or("GFX12 verification input overflow")?;
        if !mapping.find(base).is_some_and(|vma| end <= vma.end() && vma.prot & crate::mem::PROT_CPU_READ != 0) {
            return Err("GFX12 verification input changed mapping".into());
        }
        let runs = mapping.phys_run(base, size).ok_or("GFX12 verification input backing missing")?;
        let [(section, offset, _)] = runs.as_slice() else { return Err("GFX12 verification input fragmented".into()) };
        // SAFETY: the live mapping guard and CPU protection check cover the input.
        let bytes = unsafe { std::slice::from_raw_parts(base as *const u8, size as usize) }.to_vec();
        Ok((base, *section, *offset, bytes))
    }).collect()
}

/// Graphics image handback receipts. The sequence is the shadow queue's
/// point, but the receipt completes only after Vulkan reacquires the image
/// and the cache has retired its reservation.
pub(super) const PIECE_RECEIPT_QUEUE: gpu_backend::QueueId = gpu_backend::QueueId(0x4e47_0000);

/// The shadow queue's timeline imported into Vulkan (the handback acquires wait on it).
static PIECE_TIMELINE: Mutex<Option<std::sync::Arc<super::vk::image_export::NativeCompletionTimeline>>> = Mutex::new(None);
static PIECE_HANDBACKS: Mutex<std::collections::VecDeque<(u64, super::images::QueuedNativePieceHandback)>> = Mutex::new(std::collections::VecDeque::new());

/// Finishes the queued handbacks whose Vulkan acquire is done, in order.
pub fn poll_piece_handbacks() -> Result<(), String> {
    let mut pending = PIECE_HANDBACKS.lock();
    while pending.front().map(|(_, handback)| handback.ready()).transpose()?.unwrap_or(false) {
        pending.pop_front().unwrap().1.finish()?;
    }
    Ok(())
}

/// A guest mapping writer can drive handback retirement without a later draw.
pub(super) fn piece_receipt_done(seq: u64) -> bool {
    if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
        return true;
    }
    if let Err(error) = poll_piece_handbacks() {
        super::exec::lose_device();
        crate::error!("native gfx piece handback: {error}");
        return true;
    }
    PIECE_HANDBACKS.lock().iter().all(|&(point, _)| point != seq)
}

pub(super) fn wait_piece_receipt(seq: u64, timeout: std::time::Duration) -> gpu_backend::WaitResult {
    use gpu_backend::WaitResult;
    use std::time::{Duration, Instant};
    let start = Instant::now();
    while !piece_receipt_done(seq) {
        let left = timeout.saturating_sub(start.elapsed());
        if left.is_zero() { return WaitResult::Timeout; }
        std::thread::sleep(left.min(Duration::from_micros(100)));
    }
    if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) { WaitResult::Failed }
    else { WaitResult::Complete }
}

/// Waits for every queued handback (its Vulkan acquire) and finishes it: after this no
/// image is reserved by native work, so translated work may use any of them. (The image
/// cache treats a translated use of a reserved image as fatal: the routing owner keeps such
/// work behind the handback.)
pub fn finish_piece_handbacks() -> Result<(), String> {
    let t0 = std::time::Instant::now();
    loop {
        poll_piece_handbacks()?;
        if PIECE_HANDBACKS.lock().is_empty() {
            return Ok(());
        }
        if t0.elapsed() > std::time::Duration::from_secs(2) {
            return Err("STOP piece handback not done in 2 s".into());
        }
        std::thread::yield_now();
    }
}

/// Only a pre-release refusal allows the caller to replay the draw on Vulkan.
#[derive(Debug)]
pub(crate) enum PieceSubmitError {
    Refused(String),
    Terminal(String),
}

impl PieceSubmitError {
    pub(super) fn terminal(why: String) -> Self {
        super::exec::lose_device();
        Self::Terminal(why)
    }

    fn before_release(why: String) -> Self {
        // A failed external release submit can report device loss without
        // producing a release handle. Other preflight refusals are replayable.
        if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) || why.starts_with("STOP ") {
            Self::terminal(why)
        } else {
            Self::Refused(why)
        }
    }
}

/// Runs a Composite graphics piece natively: lease and encode all draws,
/// release ownership, submit one IB and queue the acquire after its ticket.
/// The caller excludes other recorders and presentation through this call.
pub(crate) fn submit_piece(draws: &[PreparedDraw], point: u64) -> Result<gpu_backend::Ticket, PieceSubmitError> {
    Ok(submit_piece_inner(draws, point, None)?.ticket)
}

struct SubmittedGraphicsPiece {
    ticket: gpu_backend::Ticket,
    verification: Option<std::sync::Arc<crate::native_vm::gfx_shadow::PieceVerification>>,
}

#[allow(dead_code)] // The serialized graphics router will consume this outcome.
pub(crate) enum CheckedGraphicsPiece {
    Native(gpu_backend::Ticket),
    TranslatedReference,
}

/// Optionally compare an actual one-draw piece with its Vulkan reference.
/// The verifier's GPU work has no guest completion effects. On a sample,
/// the reference is the one guest draw. An error after release is terminal.
///
/// # Safety
/// The caller excludes other recorders, presentation and overlapping mapping
/// or input changes through the callback and the reference readback. Drain any
/// competing GPU producers first. The draw must have no predicate or external
/// effects. The callback records exactly this draw once, completes its Vulkan
/// batch, and reports an error if the draw could not be recorded or completed.
#[allow(dead_code)] // The current CP caller lacks this transaction-wide exclusion.
pub(crate) unsafe fn submit_piece_checked(
    draw: &PreparedDraw,
    point: u64,
    eligible_draws: &mut u64,
    reference: impl FnOnce() -> Result<(), String>,
) -> Result<CheckedGraphicsPiece, PieceSubmitError> {
    let target = match draw.colour.as_slice() {
        [target] if draw.draw.dcc_meta == 0
            && draw.draw.targets.iter().all(|&(_, info, ..)| info & ((1 << 28) | (1 << 13)) == 0)
            && !draw.draw.depth && draw.depth.is_none() && draw.draw.depth_clear.is_none()
            && draw.draw.storage.is_empty() && draw.draw.samples.is_empty()
            && draw.draw.es.writable.iter().chain(&draw.draw.ps.writable).all(|&w| !w) => Some(*target),
        _ => None,
    };
    // Keep the first sample due if a preflight or release refuses this attempt.
    let mut submitted_draws = *eligible_draws;
    let start = std::time::Instant::now();
    let submitted = submit_piece_inner(std::slice::from_ref(draw), point, target.map(|_| &mut submitted_draws))?;
    *eligible_draws = submitted_draws;
    let Some(sample) = submitted.verification else { return Ok(CheckedGraphicsPiece::Native(submitted.ticket)); };
    let target = target.expect("sample has a prepared colour target");
    match wait_piece_receipt(submitted.ticket.seq, std::time::Duration::from_secs(2)) {
        gpu_backend::WaitResult::Complete => {}
        result => return Err(PieceSubmitError::terminal(format!("graphics piece verification handback: {result:?}"))),
    }
    reference().map_err(PieceSubmitError::terminal)?;
    let _mapping = crate::mem::try_mapping_read()
        .ok_or_else(|| PieceSubmitError::terminal("graphics piece reference: guest mappings busy".into()))?;
    let translated = super::images::native_colour_snapshot(target)
        .map_err(PieceSubmitError::terminal)?;
    // The receipt is published as complete only after the native point and Vulkan acquire.
    let result = unsafe { sample.compare(&translated) }.map_err(PieceSubmitError::terminal)?;
    crate::info!("native gfx piece verify: {} of {} typed bytes differ, {} native bytes changed, first difference {:?}, verifier {:.3} ms",
        result.differing, result.bytes, result.changed, result.first_difference, start.elapsed().as_secs_f64() * 1000.0);
    if result.differing != 0 {
        return Err(PieceSubmitError::terminal("graphics piece reference mismatch".into()));
    }
    Ok(CheckedGraphicsPiece::TranslatedReference)
}

fn submit_piece_inner(draws: &[PreparedDraw], point: u64, verify_count: Option<&mut u64>) -> Result<SubmittedGraphicsPiece, PieceSubmitError> {
    use super::images::NativePieceDrawImages;
    let first = draws.first().ok_or_else(|| PieceSubmitError::before_release("empty graphics piece".into()))?;
    if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
        return Err(PieceSubmitError::Terminal("device lost before native graphics piece".into()));
    }
    poll_piece_handbacks().map_err(PieceSubmitError::terminal)?;
    let mapping = crate::mem::try_mapping_read().ok_or_else(|| PieceSubmitError::before_release("guest mappings busy".into()))?;
    let requests: Vec<NativePieceDrawImages<'_>> = draws
        .iter()
        .map(|p| NativePieceDrawImages { colors: &p.colour, samples: &p.draw.samples, storage: &p.draw.storage, depth: p.depth.as_ref(), reads: &p.buffer_reads, writes: &[] })
        .collect();
    let mut lease = super::images::prepare_native_piece_lease(&requests, &mapping, point)
        .map_err(|e| PieceSubmitError::before_release(format!("piece lease: {e}")))?;
    let ib = {
        let pairs = draws
            .iter()
            .zip(lease.draws())
            .map(|(p, plan)| (&p.draw, plan)).collect::<Vec<_>>();
        crate::native_vm::gfx_shadow::encode_piece(&pairs, verify_count, &first.buffer_reads, &mapping).map_err(PieceSubmitError::before_release)?
    };
    let (fd, release_point) = lease.release().map_err(PieceSubmitError::before_release)?;
    // Ownership has left Vulkan. Without a provable cancellation and acquire
    // there is no safe translated replay, even if the native submit failed.
    let submit_clock = PieceClock::now();
    let submitted = ib.submit(fd, release_point).map_err(PieceSubmitError::terminal)?;
    if title_piece_enabled() {
        let (wall, cpu) = submit_clock.elapsed_us();
        crate::info!("native gfx12 title piece CS submit: wall {wall:.2} us, CPU {cpu:.2} us");
    }
    let ticket = queue_piece_receipt(lease, submitted.point, submitted.timeline, submitted.verification.is_none())
        .map_err(PieceSubmitError::terminal)?;
    drop(mapping);
    Ok(SubmittedGraphicsPiece { ticket, verification: submitted.verification })
}

pub(super) fn queue_piece_receipt(
    lease: super::images::NativePieceLease<'_>,
    seq: u64,
    fd: std::os::fd::OwnedFd,
    written: bool,
) -> Result<gpu_backend::Ticket, String> {
    let timeline = {
        let mut g = PIECE_TIMELINE.lock();
        if g.is_none() {
            *g = Some(super::vk::image_export::NativeCompletionTimeline::import(super::vk::ctx(), fd)?);
        }
        g.clone().unwrap()
    };
    let ticket = gpu_backend::Ticket { queue: PIECE_RECEIPT_QUEUE, seq };
    let handback = lease.queue_handback(ticket, &timeline, written)?;
    PIECE_HANDBACKS.lock().push_back((seq, handback));
    Ok(ticket)
}

/// Census split (logged every 4096 draws): register gather and hash, then state verdict and programs.
/// `reemit::admission_ignores` for byte addresses 0xB000..0x40000, indexed by (addr - 0xB000) / 4.
fn admission_ignored() -> &'static [bool] {
    static T: std::sync::OnceLock<Vec<bool>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..(0x40000 - 0xB000) / 4).map(|i| backend_amd::pm4::reemit::admission_ignores(0xB000 + 4 * i)).collect())
}

static VERDICT_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MISS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOOP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOOP_RES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn census_profile(gather: std::time::Duration, rest: std::time::Duration, words: usize) {
    static SUM: parking_lot::Mutex<(std::time::Duration, std::time::Duration, u64, u64)> = parking_lot::Mutex::new((std::time::Duration::ZERO, std::time::Duration::ZERO, 0, 0));
    let mut g = SUM.lock();
    g.0 += gather;
    g.1 += rest;
    g.2 += 1;
    g.3 += words as u64;
    if g.2 % 4096 == 0 {
        let n = g.2 as f64;
        crate::info!("native gfx census over {} draws: gather and hash {:.3} ms ({:.0} words), verdict and programs {:.3} ms, of which descriptor reads {:.3} ms ({:.1} resources); verdict misses {}, program key misses {} (plan {:.3} ms each)", g.2, g.0.as_secs_f64() * 1e3 / n, g.3 as f64 / n, g.1.as_secs_f64() * 1e3 / n, LOOP_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / n, LOOP_RES.load(std::sync::atomic::Ordering::Relaxed) as f64 / n, VERDICT_MISSES.load(std::sync::atomic::Ordering::Relaxed), MISSES.load(std::sync::atomic::Ordering::Relaxed), MISS_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / MISSES.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64);
    }
}
