//! Synchronized execution and verification of the calibrated GFX12 six-vertex colour draw.

use super::*;
use backend_amd::pm4::gfx::{flush_cb_gfx12, preamble_gfx12};
use backend_amd::pm4::gfx12_state::{ColorLayout, ColorTarget, preallocated_state};
use backend_amd::queue::{ImportedBuf, ImportedSyncobj};
use crate::gpu::{hal, images, tiling};
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};

const FILL: u32 = 0x5a5a_a5a5;
static PENDING: Mutex<Option<Verify>> = Mutex::new(None);
static NEXT_DUMP: AtomicU64 = AtomicU64::new(0);
static VERIFIED: Mutex<Option<std::collections::HashMap<(u64, u64, u64), u32>>> = Mutex::new(None);
static CLEAN_PAIRS: Mutex<Option<std::collections::HashMap<CodePair, u32>>> = Mutex::new(None);

/// Hash table equality compares all shader inputs, fixed descriptor
/// snapshots and guest draw registers, including the colour target identity.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CodePair {
    es: Arc<Vec<u32>>,
    ps: Arc<Vec<u32>>,
    es_layout: (u64, u32, u32, u8),
    ps_layout: (u64, u32, u32, u8),
    es_buffers: Vec<Option<[u32; 4]>>,
    ps_buffers: Vec<Option<[u32; 4]>>,
    es_user: Vec<u32>,
    ps_user: Vec<u32>,
    regs: Vec<(u32, u32)>,
    targets: Vec<(u32, u32, u32, u64, u32)>,
    count: u32,
    optimal: bool,
}

impl CodePair {
    fn new(d: &DrawIn, optimal: bool) -> Self {
        let layout = |s: &StageIn| (s.launch.code_base, s.launch.rsrc1, s.launch.rsrc2, s.launch.wave);
        Self {
            es: d.es.words.clone(),
            ps: d.ps.words.clone(),
            es_layout: layout(&d.es),
            ps_layout: layout(&d.ps),
            es_buffers: d.es.buffers.clone(),
            ps_buffers: d.ps.buffers.clone(),
            es_user: d.es.user.clone(),
            ps_user: d.ps.user.clone(),
            regs: d.regs.clone(),
            targets: d.targets.clone(),
            count: d.count,
            optimal,
        }
    }
}

struct Scratch {
    save: GpuBuf,
    native: GpuBuf,
    before_native: GpuBuf,
    before_translated: GpuBuf,
    dir: PathBuf,
}

enum VerifyScratch {
    Linear(Scratch),
    Optimal(TypedScratch),
}

struct TypedScratch {
    target: images::PreparedNativeColourTarget,
    original: Vec<u8>,
    before_native: Vec<u8>,
    native: Vec<u8>,
    dir: PathBuf,
}

impl TypedScratch {
    fn new(target: images::PreparedNativeColourTarget, dir: PathBuf, size: usize) -> Result<Self, String> {
        let original = images::native_colour_snapshot(target)?;
        if original.len() != size {
            return Err("GFX12 optimal snapshot has unexpected texel size".into());
        }
        dump(&dir, "original.raw", &original)?;
        let before = (|| -> Result<Vec<u8>, String> {
            if verify_fill() {
                images::native_colour_fill(target, [1.0, 2.0, 3.0, 4.0])?;
            }
            let before = images::native_colour_snapshot(target)?;
            if before.len() != size {
                return Err("GFX12 optimal pre-draw snapshot has unexpected texel size".into());
            }
            dump(&dir, "before-native.raw", &before)?;
            Ok(before)
        })();
        let before_native = match before {
            Ok(v) => v,
            Err(e) => {
                if verify_fill() {
                    images::native_colour_restore(target, &original).map_err(|why| format!("STOP optimal sentinel restore: {why}"))?;
                }
                return Err(e);
            }
        };
        Ok(Self { target, original, before_native, native: Vec::new(), dir })
    }

    fn restore_pre_submit(&self) -> Result<(), String> {
        if verify_fill() {
            images::native_colour_restore(self.target, &self.original).map_err(|e| format!("STOP optimal pre-submit restore: {e}"))?;
        }
        Ok(())
    }

    fn finish_native(&mut self) -> Result<usize, String> {
        self.native = images::native_colour_snapshot(self.target).map_err(|e| format!("STOP optimal native snapshot: {e}"))?;
        if self.native.len() != self.before_native.len() {
            return Err("STOP optimal native snapshot has unexpected texel size".into());
        }
        dump(&self.dir, "native.raw", &self.native)?;
        // A typed restore makes the translated oracle start from precisely
        // the same texels as the native draw, regardless of host tiling.
        images::native_colour_restore(self.target, &self.before_native).map_err(|e| format!("STOP optimal oracle restore: {e}"))?;
        let before_translated = images::native_colour_snapshot(self.target).map_err(|e| format!("STOP optimal translated pre-draw snapshot: {e}"))?;
        dump(&self.dir, "before-translated.raw", &before_translated)?;
        if before_translated != self.before_native {
            return Err("STOP GFX12 optimal pre-draw texels differ".into());
        }
        Ok(self.before_native.iter().zip(&self.native).filter(|(a, b)| a != b).count())
    }

    fn finish_translated(self, note: &str) -> Result<String, String> {
        let _mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
        let translated = images::native_colour_snapshot(self.target)?;
        if verify_fill() {
            images::native_colour_restore(self.target, &self.original)?;
        }
        if translated.len() != self.native.len() {
            return Err("STOP GFX12 optimal translated snapshot has unexpected texel size".into());
        }
        dump(&self.dir, "translated.raw", &translated)?;
        let diff = translated.iter().zip(&self.native).filter(|(a, b)| a != b).count();
        let detail = format!("{note}: {diff} of {} bytes differ", translated.len());
        if diff != 0 { return Err(format!("STOP {detail}")); }
        Ok(detail)
    }
}

struct Verify {
    base: u64,
    span: u64,
    backing_id: u64,
    size: u64,
    scratch: VerifyScratch,
    note: String,
    clean_pair: Option<CodePair>,
    replay_original: bool,
    replacement_draw: Option<DrawIn>,
}

fn verify_n() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn replace_enabled() -> bool {
    static REPLACE: OnceLock<bool> = OnceLock::new();
    *REPLACE.get_or_init(|| std::env::var("DS_NATIVE_GFX_GFX12_REPLACE").ok().as_deref() == Some("1"))
}

fn verify_every() -> u32 {
    static K: OnceLock<u32> = OnceLock::new();
    *K.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1))
}

fn verify_fill() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY_FILL").ok().as_deref() == Some("1"))
}

fn dump(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let mut file = std::fs::File::create(dir.join(name)).map_err(|e| format!("STOP verify dump: {e}"))?;
    file.write_all(bytes).and_then(|_| file.sync_all()).map_err(|e| format!("STOP verify dump: {e}"))
}

pub fn verify_pending() -> bool {
    PENDING.lock().is_some()
}

/// Prepare the exact target only for opt-in optimal verification. The
/// existing linear route remains the default and retains its original export.
pub(super) fn prepare_optimal_target(d: &mut DrawIn, surface: &images::Surface) -> Result<(), String> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("DS_NATIVE_GFX_GFX12_OPTIMAL").ok().as_deref() == Some("1")) {
        return Ok(());
    }
    let &[(0, info, dims, _, _)] = d.targets.as_slice() else { return Ok(()) };
    let w = (dims >> 14 & 0x3fff) + 1;
    let h = (dims & 0x3fff) + 1;
    if info != 0x0004_0730 || (w, h) != (1920, 540) { return Ok(()); }
    let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0).map_or(0, |r| r.1);
    let bytes = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
    let span = tiling::layout((attrib3 >> 14) & 31, bytes.trailing_zeros(), w, h, 1, false).ok_or("guest colour tiling")?.size(1);
    d.colour_target = Some(images::prepare_native_colour_target(surface, span)?);
    Ok(())
}

pub(super) fn run(m: &Mirror, d: &DrawIn, expected_backing: Option<u64>) -> Result<String, String> {
    let &[(0, info, dims, base, view)] = d.targets.as_slice() else {
        return Err("GFX12 requires one colour target at slot zero".into());
    };
    let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0).map_or(0, |r| r.1);
    let (h, w) = ((dims & 0x3fff) + 1, ((dims >> 14) & 0x3fff) + 1);
    let primitive = d.regs.iter().find(|r| r.0 == 0x30908).map_or(0, |r| r.1 & 0x3f);
    if m.dev.info.device_id != 0x7550 || d.index.is_some() || d.instances != 1 || d.depth
        || !matches!((d.count, primitive), (6, 4) | (4, 6)) || info != 0x0004_0730 || w != 1920 || h != 540 || base == 0
        || view != 0 || dims >> 28 != 0 || attrib3 & 0x1fff != 0 || (attrib3 >> 24) & 3 != 1
        || !d.es.color_only || !d.ps.color_only
    {
        return Err("GFX12 draw is outside the proved direct RGBA16F class".into());
    }
    let replacement = replace_enabled();
    if replacement && [&d.es, &d.ps].iter().any(|stage| {
        stage.images.iter().any(Option::is_some) || stage.samplers.iter().any(Option::is_some)
    }) {
        return Err("GFX12 replacement requires only guest buffer descriptors".into());
    }
    let optimal = match d.colour_target {
        Some(target) => match images::native_colour_layout(target)? {
            crate::gpu::vk::image_export::ColourLayout::Optimal { attrib3: 0x0101_8000 } => true,
            crate::gpu::vk::image_export::ColourLayout::DrmModifier(0) => false,
            _ => return Err("GFX12 target layout outside calibrated class".into()),
        },
        None => false,
    };
    let pair = replacement.then(|| CodePair::new(d, optimal));
    let root = if let Some(pair) = &pair {
        // A live replacement is certified by K successful comparisons of
        // this exact draw in this process. A sentinel comparison is followed
        // by a real translated replay after the original target is restored.
        if verify_n() == 0 {
            return Err("GFX12 replacement requires verification first".into());
        }
        let clean = CLEAN_PAIRS.lock().as_ref().and_then(|p| p.get(pair)).copied().unwrap_or(0);
        if clean >= verify_n() {
            None
        } else {
            Some(PathBuf::from(std::env::var_os("DS_NATIVE_GFX_VERIFY_DUMPS").ok_or("GFX12 verification requires a dump directory")?))
        }
    } else if verify_n() > 0 {
        let root = PathBuf::from(std::env::var_os("DS_NATIVE_GFX_VERIFY_DUMPS").ok_or("GFX12 verification requires a dump directory")?);
        let verify = {
            let mut g = VERIFIED.lock();
            let count = g.get_or_insert_with(Default::default).entry((d.es.launch.code_base, d.ps.launch.code_base, base)).or_insert(0);
            *count += 1;
            let k = verify_every();
            *count % k == 0 && *count / k <= verify_n()
        };
        if !verify {
            return Err("GFX12 draw is outside the requested verification window".into());
        }
        Some(root)
    } else {
        return Err("GFX12 draw requires guarded verification or replacement".into());
    };
    if expected_backing.is_some() && root.is_some() {
        return Err("GFX12 same-draw replacement has no certificate".into());
    }
    if verify_pending() {
        return Err("GFX12 draw is outside the requested verification window".into());
    }
    let stage_identity = |stage: &StageIn| format!("{:#x}/{:016x}", stage.launch.code_base, crate::gpu::shaders::hash_words(&stage.words));
    let identity = format!("ES {} PS {}", stage_identity(&d.es), stage_identity(&d.ps));
    let format = images::cb_format((info >> 2) & 0x1f, (info >> 8) & 7, (info >> 11) & 3).ok_or("host colour format")?;
    let b = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
    let span = tiling::layout((attrib3 >> 14) & 31, b.trailing_zeros(), w, h, 1, false).ok_or("guest colour tiling")?.size(1);
    let es = stage(m, &d.es, &d.regs)?;
    let ps = stage(m, &d.ps, &d.regs)?;
    let mut g = shadow_state(m)?;
    let sh = g.as_mut().unwrap();
    let (es_p, ps_p) = place(sh, d, &es, &ps)?;
    let mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
    if mapping.phys_run(base, span).is_none() {
        return Err("guest colour target span is not mapped".into());
    }
    if replacement {
        // The graphics census caches code by address. A replacement must still
        // use the bytes currently mapped for this draw, before native submission.
        for stage in [&d.es, &d.ps] {
            let code_base = stage.launch.code_base;
            let len = (stage.words.len() as u64).checked_mul(4).ok_or("GFX12 shader size overflow")?;
            let end = code_base.checked_add(len).ok_or("GFX12 shader address overflow")?;
            if len == 0 || !mapping.find(code_base).is_some_and(|v| {
                v.prot & crate::mem::PROT_CPU_READ != 0 && end <= v.end()
            }) {
                return Err("GFX12 replacement shader is not currently readable".into());
            }
            let current = unsafe { std::slice::from_raw_parts(code_base as *const u32, stage.words.len()) };
            if current != stage.words.as_slice() {
                return Err("GFX12 replacement shader code changed".into());
            }
        }
    }
    // The cache export owns the colour image through the native work, including
    // the restore, and refuses asynchronous or pending translated use.
    let mut typed = if optimal {
        if let Some(root) = &root {
            std::fs::create_dir_all(root).map_err(|e| format!("verify dump directory: {e}"))?;
            let dir = root.join(format!("{}-{:08}", std::process::id(), NEXT_DUMP.fetch_add(1, Relaxed)));
            std::fs::create_dir(&dir).map_err(|e| format!("verify dump directory: {e}"))?;
            let target = d.colour_target.ok_or("missing exact optimal target")?;
            Some(TypedScratch::new(target, dir, (u64::from(w) * u64::from(h) * b) as usize)?)
        } else { None }
    } else { None };
    let lease = match d.colour_target {
        Some(target) => unsafe { images::export_draw_exact_why(target, &[], &[], None, None) },
        None => unsafe { images::export_with_span(base, span) }.ok_or("no exportable colour image"),
    };
    let lease = match lease {
        Ok(lease) => lease,
        Err(e) => {
            if let Some(typed) = &typed { typed.restore_pre_submit()?; }
            return Err(e.into());
        }
    };
    let prepared = (|| -> Result<_, String> {
        if expected_backing.is_some_and(|id| id != lease.backing.id) {
            return Err("GFX12 same-draw colour backing changed".into());
        }
        if lease.extent != [w, h, 1] || lease.mips != 1 || lease.layers != 1
            || lease.vk_format != hal::vulkan::format(format) || lease.backing.offset != 0
        {
            return Err("GFX12 colour backing identity or subresource outside calibrated class".into());
        }
        let layout = if optimal {
            if lease.backing.colour_attrib3() != Some(0x0101_8000) || lease.backing.modifier().is_some()
                || lease.backing.size != 8847360 || (w, h) != (1920, 540) {
                return Err("GFX12 optimal colour allocation outside calibrated class".into());
            }
            ColorLayout::Optimal64Kb
        } else {
            if lease.backing.modifier() != Some(0) || lease.backing.row_pitch != u64::from(w) * b
                || lease.backing.size != u64::from(h) * lease.backing.row_pitch {
                return Err("GFX12 requires the proved tightly packed linear colour backing".into());
            }
            ColorLayout::Linear
        };
        let buf = ImportedBuf::import(&m.dev, lease.backing.fd.as_raw_fd())?;
        let sync = ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd())?;
        let size = lease.backing.size;
        if size > buf.size {
            return Err("GFX12 colour plane exceeds imported allocation".into());
        }
        let state = preallocated_state(&d.regs, ColorTarget { va: buf.va, width: w, height: h, layout },
            &es_p, &ps_p, es.code.len() as u32 * 4, ps.code.len() as u32 * 4, d.count)?;
        let mut ib = Ib::new(true);
        let scratch = if let Some(root) = root.as_ref().filter(|_| !optimal) {
            let mk = || GpuBuf::new(&m.dev, size.next_multiple_of(1 << 16), false, false);
            std::fs::create_dir_all(root).map_err(|e| format!("verify dump directory: {e}"))?;
            let dir = root.join(format!("{}-{:08}", std::process::id(), NEXT_DUMP.fetch_add(1, Relaxed)));
            std::fs::create_dir(&dir).map_err(|e| format!("verify dump directory: {e}"))?;
            let scratch = Scratch { save: mk()?, native: mk()?, before_native: mk()?, before_translated: mk()?, dir };
            ib.dma_copy(buf.va, scratch.save.va, size);
            if verify_fill() {
                ib.dma_fill(buf.va, size, FILL);
            }
            ib.dma_copy(buf.va, scratch.before_native.va, size);
            Some(scratch)
        } else {
            None
        };
        preamble_gfx12(&mut ib, sh.code.va, sh.code.va + 0x20000, sh.ring.va);
        ib.acquire_cache(backend_amd::pm4::CacheInvalidate {
            instruction: sh.code_slots.instruction_invalidate(),
            ..backend_amd::pm4::CacheInvalidate::CONSERVATIVE
        });
        state.emit(&mut ib);
        ib.draw_auto(d.count, 1);
        flush_cb_gfx12(&mut ib);
        Ok((buf, sync, scratch, ib))
    })();
    let (buf, sync, scratch, mut ib) = match prepared {
        Ok(v) => v,
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            if let Some(typed) = &typed { typed.restore_pre_submit()?; }
            return Err(e);
        }
    };
    let size = lease.backing.size;
    let backing_id = lease.backing.id;
    sh.done += 1;
    let n = sh.done as u64;
    sh.label.write(0, &[0; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let waits = [(sync.handle, lease.ready.1)];
    let submit = match m.vm.with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit(&mut ib, &waits, l)) {
        Ok(submit) => submit,
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            if let Some(typed) = &typed { typed.restore_pre_submit()?; }
            return Err(format!("bo list: {e}"));
        }
    };
    let completed = (|| -> Result<(OwnedFd, u64), String> {
        let t = submit.map_err(|e| format!("STOP submit: {e:?}"))?;
        sh.code_slots.submitted();
        GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
        if !matches!(sh.q.wait(t.seq, Duration::from_secs(2)), Ok(true))
            || sh.label.read_u64(0) != n || m.dev.new_fault().is_some()
        {
            return Err("STOP GFX12 draw did not complete cleanly".into());
        }
        let Some(scratch) = &scratch else {
            let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
            return Ok((unsafe { OwnedFd::from_raw_fd(fd) }, t.seq));
        };
        let mut post = Ib::new(true);
        post.dma_copy(buf.va, scratch.native.va, size);
        if verify_fill() {
            post.dma_fill(buf.va, size, FILL);
        } else {
            post.dma_copy(scratch.save.va, buf.va, size);
        }
        post.dma_copy(buf.va, scratch.before_translated.va, size);
        sh.done += 1;
        let n2 = sh.done as u64;
        post.release(sh.label.va, Some(n2), false, true);
        let t2 = m.vm.with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit(&mut post, &[], l))
            .map_err(|e| format!("STOP verify bo list: {e}"))?.map_err(|e| format!("STOP verify submit: {e:?}"))?;
        GFX_SUBMITTED.store(t2.seq, std::sync::atomic::Ordering::Release);
        if !matches!(sh.q.wait(t2.seq, Duration::from_secs(2)), Ok(true))
            || sh.label.read_u64(0) != n2 || m.dev.new_fault().is_some()
        {
            return Err("STOP GFX12 verify restore did not complete cleanly".into());
        }
        let len = size as usize;
        let a = unsafe { std::slice::from_raw_parts(scratch.before_native.cpu, len) };
        let b = unsafe { std::slice::from_raw_parts(scratch.before_translated.cpu, len) };
        dump(&scratch.dir, "before-native.raw", a)?;
        dump(&scratch.dir, "before-translated.raw", b)?;
        dump(&scratch.dir, "original.raw", unsafe { std::slice::from_raw_parts(scratch.save.cpu, len) })?;
        dump(&scratch.dir, "native.raw", unsafe { std::slice::from_raw_parts(scratch.native.cpu, len) })?;
        if a != b || (verify_fill() && !a.chunks_exact(4).all(|word| word == FILL.to_le_bytes())) {
            return Err("STOP GFX12 native and translated pre-draw images differ".into());
        }
        crate::info!("native gfx verify: {len} pre-draw bytes identical before translated replay");
        let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
        Ok((unsafe { OwnedFd::from_raw_fd(fd) }, t2.seq))
    })();
    let (fd, point) = match completed {
        Ok(v) => v,
        Err(e) => {
            // An uncertain native submission can still reference these mappings.
            // Dropping the unfinished lease marks the translated device lost.
            std::mem::forget((buf, sync, scratch));
            return Err(e);
        }
    };
    let outcome = images::native_wrote(lease, fd, point).map_err(|e| format!("STOP handback: {e}"))?;
    drop((buf, sync));
    if outcome != images::NativeWriteOutcome::Current {
        crate::gpu::exec::lose_device();
        return Err("STOP colour target remapped during guarded handoff".into());
    }
    let (scratch, changed, size) = if let Some(mut typed) = typed.take() {
        let changed = typed.finish_native().map_err(|e| format!("STOP optimal verifier: {e}"))?;
        let size = typed.native.len() as u64;
        (VerifyScratch::Optimal(typed), changed, size)
    } else if let Some(scratch) = scratch {
        let len = size as usize;
        let before = unsafe { std::slice::from_raw_parts(scratch.before_native.cpu, len) };
        let after = unsafe { std::slice::from_raw_parts(scratch.native.cpu, len) };
        let changed = before.iter().zip(after).filter(|(x, y)| x != y).count();
        (VerifyScratch::Linear(scratch), changed, size)
    } else {
        return Ok(format!("auto {}x1, target 0 {base:#x}, {identity}", d.count));
    };
    drop(mapping);
    let note = format!("auto {}x1, target 0 {base:#x}, {changed} bytes changed, {identity}", d.count);
    // A zero-change comparison cannot certify that the shader wrote pixels.
    let clean_pair = if changed > 0 { pair } else { None };
    let replay_original = verify_fill();
    let replacement_draw = (replacement && replay_original && clean_pair.is_some()).then(|| d.clone());
    *PENDING.lock() = Some(Verify { base, span, backing_id, size, scratch, note: note.clone(), clean_pair, replay_original, replacement_draw });
    Ok(note)
}

/// Compare the translated draw after the immediate executor has flushed it.
/// Return true only if the original colour image was restored after a
/// successful sentinel comparison and needs its real translated draw.
pub fn verify_after() -> bool {
    let Some(v) = PENDING.lock().take() else { return false };
    let Some(Some(m)) = MIRROR.get() else {
        crate::gpu::exec::lose_device();
        return false;
    };
    let result = match v.scratch {
        VerifyScratch::Optimal(scratch) => scratch.finish_translated(&v.note),
        VerifyScratch::Linear(scratch) => (|| -> Result<String, String> {
            let mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
            let mut g = SHADOW.lock();
            let sh = g.as_mut().ok_or("no shadow state")?;
            let lease = unsafe { images::export_with_span(v.base, v.span) }.ok_or("no exportable image after the translated draw")?;
            let prepare = (|| -> Result<_, String> {
                if lease.backing.id != v.backing_id || lease.backing.modifier() != Some(0)
                    || lease.backing.offset != 0 || lease.backing.size != v.size {
                    return Err("GFX12 colour backing changed during verification".into());
                }
                let buf = ImportedBuf::import(&m.dev, lease.backing.fd.as_raw_fd())?;
                if v.size > buf.size {
                    return Err("GFX12 verification allocation is shorter than the colour plane".into());
                }
                let sync = ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd())?;
                let translated = GpuBuf::new(&m.dev, v.size.next_multiple_of(1 << 16), false, false)?;
                Ok((buf, sync, translated))
            })();
            let (buf, sync, translated) = match prepare {
                Ok(v) => v,
                Err(e) => {
                    unsafe { lease.cancel() }.map_err(|why| format!("STOP verify cancel: {why}"))?;
                    return Err(e);
                }
            };
            let mut ib = Ib::new(true);
            ib.dma_copy(buf.va, translated.va, v.size);
            if verify_fill() {
                ib.dma_copy(scratch.save.va, buf.va, v.size);
            }
            sh.done += 1;
            let n = sh.done as u64;
            ib.release(sh.label.va, Some(n), false, true);
            let waits = [(sync.handle, lease.ready.1)];
            let submit = match m.vm.with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit(&mut ib, &waits, l)) {
                Ok(submit) => submit,
                Err(e) => {
                    unsafe { lease.cancel() }.map_err(|why| format!("STOP verify cancel: {why}"))?;
                    return Err(format!("verify bo list: {e}"));
                }
            };
            let t = match submit {
                Ok(t) => t,
                Err(e) => {
                    std::mem::forget((buf, sync, translated, scratch));
                    return Err(format!("STOP verify submit: {e:?}"));
                }
            };
            GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
            if !matches!(sh.q.wait(t.seq, Duration::from_secs(2)), Ok(true))
                || sh.label.read_u64(0) != n || m.dev.new_fault().is_some()
            {
                std::mem::forget((buf, sync, translated, scratch));
                return Err("STOP verify copy did not complete cleanly".into());
            }
            let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
            let outcome = images::native_wrote(lease, unsafe { OwnedFd::from_raw_fd(fd) }, t.seq).map_err(|e| format!("STOP verify handback: {e}"))?;
            if outcome != images::NativeWriteOutcome::Current {
                return Err("STOP verify colour backing retired during handback".into());
            }
            drop((buf, sync, mapping));
            let len = v.size as usize;
            let a = unsafe { std::slice::from_raw_parts(scratch.native.cpu, len) };
            let b = unsafe { std::slice::from_raw_parts(translated.cpu, len) };
            dump(&scratch.dir, "translated.raw", b)?;
            let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
            let detail = format!("{}: {diff} of {len} bytes differ", v.note);
            if diff != 0 {
                return Err(format!("STOP {detail}"));
            }
            Ok(detail)
        })(),
    };
    match result {
        Ok(s) => {
            let certified = if let Some(pair) = v.clean_pair {
                let mut clean = CLEAN_PAIRS.lock();
                let count = clean.get_or_insert_with(Default::default).entry(pair).or_insert(0);
                *count += 1;
                crate::info!("native gfx verify: shader pair certified {count}/{}", verify_n());
                *count >= verify_n()
            } else {
                false
            };
            crate::info!("native gfx verify: {s}");
            // The sentinel draw has finished and the original target was
            // restored. Execute the same certified draw into that backing
            // before the guest moves on. A pre-submit refusal falls back to
            // the real translated replay in the existing CP verify hook.
            if certified {
                if let Some(draw) = v.replacement_draw {
                    let handled = super::replace_with_expected_backing(draw, Some(v.backing_id));
                    if STOPPED.load(Relaxed) || crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
                        crate::gpu::exec::lose_device();
                        return false;
                    }
                    if handled {
                        return false;
                    }
                }
            }
            v.replay_original
        }
        Err(e) => {
            STOPPED.store(true, Relaxed);
            // A failed translated verification may leave the diagnostic fill
            // in the image. Stop the translated device as well as native work.
            crate::gpu::exec::lose_device();
            crate::info!("native gfx verify: failed: {e}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(stage: GraphicsStage) -> StageIn {
        StageIn {
            words: Arc::new(vec![0xbf81_0000]),
            launch: GraphicsLaunch {
                code_base: 0x3000_0000,
                rsrc1: 0x002c_0000,
                rsrc2: 0,
                wave: 64,
                host: NativeGfx::Gfx11,
                stage,
            },
            user: vec![1; 32],
            buffers: vec![Some([0, 0, 1, 0])],
            samplers: Vec::new(),
            images: Vec::new(),
            color_only: true,
        }
    }

    #[test]
    fn replacement_verification_identity_includes_current_draw_inputs() {
        let mut draw = DrawIn {
            regs: vec![(0x2843c, 0x3f80_0000)],
            es: stage(GraphicsStage::Primitive),
            ps: stage(GraphicsStage::Pixel),
            targets: vec![(0, 0x0004_0730, 0, 0x3825_e0000, 0)],
            depth: false,
            count: 6,
            instances: 1,
            index: None,
            colour_target: None,
        };
        let key = CodePair::new(&draw, false);
        assert!(key == CodePair::new(&draw, false));
        assert!(key != CodePair::new(&draw, true));
        draw.count = 4;
        assert!(key != CodePair::new(&draw, false));
        draw.count = 6;
        draw.ps.user[0] = 2;
        assert!(key != CodePair::new(&draw, false));
        draw.ps.user[0] = 1;
        draw.regs[0].1 = 0x4000_0000;
        assert!(key != CodePair::new(&draw, false));
        draw.regs[0].1 = 0x3f80_0000;
        draw.targets[0].3 += 0x1000;
        assert!(key != CodePair::new(&draw, false));
        draw.targets[0].3 -= 0x1000;
        draw.es.buffers[0] = Some([1, 0, 1, 0]);
        assert!(key != CodePair::new(&draw, false));
        draw.es.buffers[0] = Some([0, 0, 1, 0]);
        draw.es.launch.rsrc1 ^= 1;
        assert!(key != CodePair::new(&draw, false));
        draw.es.launch.rsrc1 ^= 1;
        draw.es.words = Arc::new(vec![0xbf80_0000]);
        assert!(key != CodePair::new(&draw, false));
    }
}
