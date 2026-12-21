//! G4a shadow draws (`DS_NATIVE_GFX=shadow`, with `DS_NATIVE_VM=1`). A fully admitted draw
//! (census verdicts: state, NGG and pixel programs) runs natively on the guest's own memory,
//! through the mirror's same-VA VM. Its colour targets are private linear buffers of the
//! targets' sizes, and depth and stencil are off. The translated path still draws the frame and
//! nothing reads the shadow targets, so this checks live execution only: no fault, end label
//! written, pixels written (dwords that differ from the 0xAB fill). Each (ES, PS) program pair
//! runs once.
//!
//! One draw at a time: submit, wait up to 2 s, check for faults. `DS_NATIVE_GFX_SHADOW_MAX`
//! (default 4) caps the draws per run. A timeout or fault stops shadow draws for the rest of the
//! run.

use super::*;
use crate::gpu::images;
use backend_amd::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES, GFX12_RING_BYTES};
use backend_amd::pm4::reemit::{self, ColorTarget, Program, State};
use backend_amd::pm4::Ib;
use backend_amd::program::{aco, graphics};
use backend_amd::queue::{Engine, GpuBuf, Queue};
use parking_lot::Mutex;
use rdna::reenc::{DescriptorSnapshots, Descriptors, GraphicsLaunch, GraphicsStage, NativeGfx};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

mod gfx12_verify;
pub use gfx12_verify::{verify_after, verify_pending};

/// One stage's inputs, as the census read them at the draw.
#[derive(Clone)]
pub struct StageIn {
    pub words: Arc<Vec<u32>>,
    pub launch: GraphicsLaunch,
    pub user: Vec<u32>,
    pub buffers: Vec<Option<[u32; 4]>>,
    pub samplers: Vec<Option<[u32; 4]>>,
    pub images: Vec<Option<[u32; 8]>>,
    /// Read-only buffers whose descriptor words are fixed user data or constants.
    pub color_only: bool,
}

/// The draw: guest registers (nonzero ctx/SH/UCONFIG), stages, colour targets (index, INFO,
/// ATTRIB2) and the draw arguments.
#[derive(Clone)]
pub struct DrawIn {
    pub regs: Vec<(u32, u32)>,
    pub es: StageIn,
    pub ps: StageIn,
    /// (index, CB_COLOR_INFO, ATTRIB2, guest base, CB_COLOR_VIEW).
    pub targets: Vec<(u32, u32, u32, u64, u32)>,
    /// Depth or stencil test enabled (DB_DEPTH_CONTROL): a replacement draw refuses it.
    pub depth: bool,
    pub count: u32,
    pub instances: u32,
    /// Index buffer address, size of one index (bytes), indices the buffer holds.
    pub index: Option<(u64, u32, u32)>,
    pub colour_target: Option<images::PreparedNativeColourTarget>,
}

struct Shadow {
    q: Queue,
    gfx12: bool,
    code: GpuBuf,
    code_slots: graphics::CodeSlots,
    ring: GpuBuf,
    label: GpuBuf,
    /// Shadow targets by size in bytes.
    rts: Vec<GpuBuf>,
    done: u32,
}

/// Program pairs (ES, PS code address) already shadowed: each pair runs once.
static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
const SENTINEL: u8 = 0xAB;

static SHADOW: Mutex<Option<Shadow>> = Mutex::new(None);
static STOPPED: AtomicBool = AtomicBool::new(false);
pub(super) const GFX_QUEUE: backend_amd::sync::QueueId = backend_amd::sync::QueueId(2);
pub(super) static GFX_SUBMITTED: AtomicU64 = AtomicU64::new(0);
pub(super) static GFX_HANDLE: OnceLock<backend_amd::queue::QueueHandle> = OnceLock::new();

fn max_draws() -> u32 {
    std::env::var("DS_NATIVE_GFX_SHADOW_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

/// Bytes per element of a gfx10.3 colour format (CB_COLOR_INFO.FORMAT), for the formats the
/// shadow takes.
fn bpp(format: u32) -> Option<u64> {
    Some(match format {
        1 => 1,                              // 8
        2 | 3 | 16 | 17 | 18 | 19 => 2,      // 16, 8_8, 5_6_5, 1_5_5_5, 5_5_5_1, 4_4_4_4
        4..=10 | 20 | 21 => 4,               // 32, 16_16, 10_11_11, 11_11_10, 10_10_10_2, 2_10_10_10, 8_8_8_8, 8_24, 24_8
        11 | 12 | 22 => 8,                   // 32_32, 16_16_16_16, X24_8_32_FLOAT
        14 => 16,                            // 32_32_32_32
        _ => return None,
    })
}

/// Whether shadow draws still run (mode on, mirror up, cap not reached, not stopped).
pub fn wanted() -> bool {
    !STOPPED.load(Relaxed) && matches!(MIRROR.get(), Some(Some(_))) && SHADOW.lock().as_ref().is_none_or(|s| s.done < max_draws())
}

fn stage(m: &Mirror, s: &StageIn, regs: &[(u32, u32)]) -> Result<aco::Lifted, String> {
    let gfx = m.dev.info.gfx.ok_or("no gfx level")?;
    let bridge = aco::bridge().map_err(|e| format!("STOP ACO bridge: {e}"))?;
    let snap = DescriptorSnapshots { buffers: &s.buffers, samplers: &s.samplers, images: &s.images, ..Default::default() };
    let read = |a: u32| regs.iter().find(|r| r.0 == a).map_or(0, |r| r.1);
    let mut launch = s.launch;
    let p = if gfx.is_gfx12() {
        launch.host = NativeGfx::Gfx12;
        if matches!(launch.stage, GraphicsStage::Primitive) {
            graphics::prepare_gfx12_passthrough_cached(e2_prepare::program_store(), bridge, &s.words, launch, Descriptors::Guest(snap), read)?
        } else {
            graphics::prepare_cached(e2_prepare::program_store(), bridge, gfx, &s.words, launch, Descriptors::Guest(snap), read)?
        }
    } else {
        graphics::prepare_cached(e2_prepare::program_store(), bridge, gfx, &s.words, launch, Descriptors::Guest(snap), read)?
    };
    Ok(p.program)
}

/// Runs one shadow draw; the line it logs says what happened.
pub fn draw(d: DrawIn) {
    let Some(Some(m)) = MIRROR.get() else { return };
    let pair = (d.es.launch.code_base, d.ps.launch.code_base);
    {
        let mut seen = SEEN.lock();
        if seen.contains(&pair) {
            return;
        }
        seen.push(pair);
    }
    let t0 = Instant::now();
    let r = run(m, &d);
    match r {
        Ok(note) => crate::info!("native gfx shadow: {note}, {:.1} ms with preparation", t0.elapsed().as_secs_f64() * 1e3),
        Err(e) => {
            crate::info!("native gfx shadow: draw not run: {e}");
            if e.starts_with("STOP") {
                STOPPED.store(true, Relaxed);
            }
        }
    }
}

fn run(m: &Mirror, d: &DrawIn) -> Result<String, String> {
    if m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12()) {
        return Err("GFX12 draw requires the synchronized color verifier".into());
    }
    let es = stage(m, &d.es, &d.regs)?;
    let ps = stage(m, &d.ps, &d.regs)?;
    let mut g = shadow_state(m)?;
    let sh = g.as_mut().unwrap();
    let (es_p, ps_p) = place(sh, d, &es, &ps)?;

    // Shadow targets: linear, the guest's size and format.
    let mut targets = [None; 8];
    let mut sizes = Vec::new();
    for &(i, info, attrib2, _, _) in &d.targets {
        let b = bpp((info >> 2) & 0x1f).ok_or_else(|| format!("colour format {} not taken", (info >> 2) & 0x1f))?;
        let (h, w) = ((attrib2 & 0x3fff) as u64 + 1, ((attrib2 >> 14) & 0x3fff) as u64 + 1); // ATTRIB2: MIP0_HEIGHT 0..13, MIP0_WIDTH 14..27
        let size = w.next_multiple_of(256) * h.next_multiple_of(64) * b + (64 << 10);
        let k = sizes.len();
        if sh.rts.len() <= k {
            sh.rts.push(GpuBuf::new(&m.dev, size, false, false)?);
        } else if sh.rts[k].size < size {
            sh.rts[k] = GpuBuf::new(&m.dev, size, false, false)?;
        }
        sh.rts[k].write(0, &vec![SENTINEL; size as usize]);
        targets[i as usize] = Some(ColorTarget { va: sh.rts[k].va, attrib3: 1 << 24 });
        sizes.push((k, size));
    }
    if sizes.is_empty() {
        return Err("no colour target".into());
    }
    let ib = build(sh, d, &es_p, &ps_p, &targets)?;
    let mut ib = ib;
    sh.done += 1;
    let n = sh.done as u64;
    sh.label.write(0, &[0u8; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let t = m.vm.with_bo_list(|| {}, |l| sh.q.submit(&mut ib, &[], l)).map_err(|e| format!("bo list: {e:?}"))?.map_err(|e| format!("submit: {e:?}"))?;
    sh.code_slots.submitted();
    GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
    let t1 = Instant::now();
    let done = sh.q.wait(t.seq, Duration::from_secs(2)).map_err(|e| format!("STOP wait: {e:?}"))?;
    if !done {
        return Err(format!("STOP draw {n} did not complete in 2 s ({} indices{})", d.count, if d.index.is_some() { ", indexed" } else { "" }));
    }
    let gpu_us = t1.elapsed().as_micros();
    if let Some(f) = m.dev.new_fault() {
        return Err(format!("STOP VM fault {f:?}"));
    }
    if sh.label.read_u64(0) != n {
        return Err("STOP end label missing".into());
    }
    let mut written = Vec::new();
    for (k, size) in sizes {
        let p = unsafe { std::slice::from_raw_parts(sh.rts[k].cpu, size as usize) };
        written.push(p.chunks_exact(4).filter(|w| w != &[SENTINEL; 4]).count());
    }
    Ok(format!(
        "draw {n} ran ({} {}x{}, ES {} B v{}, PS {} B v{}, {} targets, changed dwords {written:?}), GPU wait {gpu_us} us",
        if d.index.is_some() { "indexed" } else { "auto" },
        d.count,
        d.instances.max(1),
        es.code.len() * 4,
        es.vgprs,
        ps.code.len() * 4,
        ps.vgprs,
        d.targets.len()
    ))
}

/// The draw's IB without its end label: CLEAR_STATE, preamble, converted guest state with the
/// backend overlay, the draw packet, the colour flush.
fn build(sh: &Shadow, d: &DrawIn, es: &Program, ps: &Program, targets: &[Option<ColorTarget>; 8]) -> Result<Ib, String> {
    let (mut s, report) = State::from_guest(d.regs.iter().copied());
    report.admit(&s)?;
    s.overlay(es, ps, targets);
    let mut ib = Ib::new(false);
    reemit::clear_state(&mut ib);
    preamble_gfx11(&mut ib, sh.code.va, sh.ring.va);
    ib.acquire_cache(backend_amd::pm4::CacheInvalidate {
        instruction: sh.code_slots.instruction_invalidate(),
        ..backend_amd::pm4::CacheInvalidate::CONSERVATIVE
    });
    s.emit(&mut ib);
    match d.index {
        Some((va, size, max)) => ib.draw_indexed(va, max, d.count, size, d.instances.max(1)),
        None => ib.draw_auto(d.count, d.instances.max(1)),
    }
    ib.flush_cb();
    Ok(ib)
}

/// Programs placed and their user data: (ES, PS) for the overlay.
fn place(sh: &mut Shadow, d: &DrawIn, es: &aco::Lifted, ps: &aco::Lifted) -> Result<(Program, Program), String> {
    let ring_info = es.attribute_ring.ok_or("NGG program without an attribute ring")?;
    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let tail = [0x00u8, 0x00, 0x9f, 0xbf].repeat(64); // s_code_end
    if es.code.len() * 4 + 256 > 0x10000 || ps.code.len() * 4 + 256 > 0x10000 {
        return Err("program over 64 KiB".into());
    }
    if sh.code_slots.update(0, &es.code) {
        sh.code.write(0, &bytes(&es.code));
        sh.code.write(es.code.len() as u64 * 4, &tail);
    }
    if sh.code_slots.update(1, &ps.code) {
        sh.code.write(0x10000, &bytes(&ps.code));
        sh.code.write(0x10000 + ps.code.len() as u64 * 4, &tail);
    }
    let granule = |v: u32, wave: u8| (v.max(1) - 1) / if wave == 32 { 8 } else { 4 };
    let user_sgprs = |rsrc2: u32, n: u32| (rsrc2 & !(0x3e | 1 << 27)) | (n & 31) << 1 | (n >> 5 & 1) << 27;
    let mut es_user = d.es.user.clone();
    es_user.resize(ring_info.user_sgpr as usize, 0);
    let mut ring_desc = attr_ring_descriptor(sh.ring.va, if sh.gfx12 { 0xa80000 } else { ATTR_RING_BYTES as u32 });
    if sh.gfx12 {
        if ring_info.param_exports != 1 || ring_info.user_sgpr != 8 || ring_info.host_user_sgprs != 12 {
            return Err("GFX12 attribute ring ABI is outside the proved class".into());
        }
        sh.code.write(0x200a0, &bytes(&ring_desc));
    }
    ring_desc[1] |= (ring_info.param_exports * 16) << 16;
    es_user.extend_from_slice(&ring_desc);
    let ps_n = ((d.ps.launch.rsrc2 >> 1) & 31) as usize;
    Ok((
        Program { va: sh.code.va, rsrc1: (d.es.launch.rsrc1 & !0x3f) | granule(es.vgprs, d.es.launch.wave), rsrc2: user_sgprs(d.es.launch.rsrc2, ring_info.host_user_sgprs), user: es_user },
        Program { va: sh.code.va + 0x10000, rsrc1: (d.ps.launch.rsrc1 & !0x3f) | granule(ps.vgprs, d.ps.launch.wave), rsrc2: d.ps.launch.rsrc2, user: d.ps.user[..ps_n].to_vec() },
    ))
}

fn shadow_state(m: &Mirror) -> Result<parking_lot::MutexGuard<'static, Option<Shadow>>, String> {
    init_shadow_state(m, SHADOW.lock())
}

fn shadow_state_for(m: &Mirror, timeout: Duration) -> Result<parking_lot::MutexGuard<'static, Option<Shadow>>, String> {
    let guard = SHADOW.try_lock_for(timeout).ok_or("native graphics state busy")?;
    init_shadow_state(m, guard)
}

fn init_shadow_state(m: &Mirror, mut g: parking_lot::MutexGuard<'static, Option<Shadow>>) -> Result<parking_lot::MutexGuard<'static, Option<Shadow>>, String> {
    if g.is_none() {
        let q = Queue::new(&m.dev, GFX_QUEUE, Engine::Gfx)?;
        let _ = GFX_HANDLE.set(q.handle());
        let gfx12 = m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12());
        *g = Some(Shadow {
            q,
            gfx12,
            code: GpuBuf::shader_data(&m.dev, 256 << 10, true)?,
            code_slots: graphics::CodeSlots::default(),
            ring: GpuBuf::new(&m.dev, if gfx12 { GFX12_RING_BYTES } else { ATTR_RING_BYTES.next_multiple_of(2 << 20) }, false, false)?,
            label: GpuBuf::new(&m.dev, 4096, false, false)?,
            rts: Vec::new(),
            done: 0,
        });
    }
    Ok(g)
}

static REPLACED: AtomicU64 = AtomicU64::new(0);

/// Exact target preparation for the typed GFX12 verifier.
pub fn gfx12_program_cert_candidate(d: &DrawIn) -> bool {
    gfx12_verify::program_cert_candidate(d)
}

pub fn gfx12_prepare_colour_target(d: &mut DrawIn, surface: &images::Surface) -> Result<(), String> {
    gfx12_verify::prepare_colour_target(d, surface)
}

pub fn gfx12_active() -> bool {
    matches!(MIRROR.get(), Some(Some(m)) if m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12()))
}

fn replace_max() -> u64 {
    std::env::var("DS_NATIVE_GFX_REPLACE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

/// Whether replacement draws still run (mirror up, cap not reached, not stopped).
pub fn replace_wanted() -> bool {
    !STOPPED.load(Relaxed) && matches!(MIRROR.get(), Some(Some(_))) && REPLACED.load(Relaxed) < replace_max()
}

/// G4b (`DS_NATIVE_GFX=replace`, with `DS_NATIVE_VM=1 DS_IMAGE_EXPORT=1`): the draw runs natively
/// into the translated path's own colour images (exported dma-bufs), *instead of* the translated
/// draw. The caller has flushed the translated queue (every earlier Vulkan use submitted and
/// complete) and skips its own draw when this returns true. Refused (false, the translated draw
/// runs): depth or stencil, a colour view, a target without a current exported image, or one
/// whose size, mips, layers or modifier the native target cannot take.
pub fn replace(d: DrawIn) -> bool {
    replace_with_expected_backing(d, None)
}

fn replace_with_expected_backing(d: DrawIn, expected_backing: Option<u64>) -> bool {
    let Some(Some(m)) = MIRROR.get() else { return false };
    if !replace_wanted() {
        return false;
    }
    let t0 = Instant::now();
    let gfx12 = m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12());
    if expected_backing.is_some() && !gfx12 {
        return false;
    }
    let result = if gfx12 { gfx12_verify::run(m, &d, expected_backing) } else { replace_run(m, &d) };
    match result {
        Ok(note) => {
            let n = REPLACED.fetch_add(1, Relaxed) + 1;
            if gfx12 && verify_pending() {
                crate::info!("native gfx verify: native run done ({note}); the translated draw runs next");
                false
            } else {
                crate::info!("native gfx replace: draw {n}: {note}, {:.1} ms with handoff", t0.elapsed().as_secs_f64() * 1e3);
                true
            }
        }
        Err(e) => {
            let stop = e.starts_with("STOP");
            static NOTES: AtomicU64 = AtomicU64::new(0);
            if stop || NOTES.fetch_add(1, Relaxed) < 16 {
                crate::info!("native gfx replace: translated instead: {e}");
            }
            if stop {
                STOPPED.store(true, Relaxed);
                if gfx12 { crate::gpu::exec::lose_device(); }
            }
            gfx12 && crate::gpu::exec::DEVICE_LOST.load(Relaxed)
        }
    }
}

fn replace_run(m: &Mirror, d: &DrawIn) -> Result<String, String> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    if d.depth {
        return Err("depth or stencil test".into());
    }
    // One exported image at a time (the image cache's lease): one colour target.
    let &[(i, info, attrib2, base, view)] = d.targets.as_slice() else {
        return Err(format!("{} colour targets (one taken)", d.targets.len()));
    };
    if view != 0 {
        return Err(format!("target {i}: view {view:#x}"));
    }
    let (h, w) = ((attrib2 & 0x3fff) + 1, ((attrib2 >> 14) & 0x3fff) + 1); // ATTRIB2: MIP0_HEIGHT 0..13, MIP0_WIDTH 14..27
    let b = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
    // Programs before the lease: the lease holds the image cache.
    let es = stage(m, &d.es, &d.regs)?;
    let ps = stage(m, &d.ps, &d.regs)?;
    let mut g = shadow_state(m)?;
    let sh = g.as_mut().unwrap();
    let (es_p, ps_p) = place(sh, d, &es, &ps)?;

    // SAFETY: the caller flushed the translated queue and holds the CP thread, so no
    // translated recording or remap happens until the lease is returned below, on this thread.
    let lease = unsafe { crate::gpu::images::export(base) }.ok_or_else(|| format!("target {i} {base:#x}: no exportable image"))?;
    // Refusals from here hand the image back with cancel (nothing submitted).
    let check = || -> Result<u32, String> {
        if lease.extent[0] != w || lease.extent[1] != h || lease.mips != 1 || lease.layers != 1 {
            return Err(format!("target {i}: image {:?} x{} mips x{} layers, guest {w}x{h}", lease.extent, lease.mips, lease.layers));
        }
        let attrib3 = lease.backing.colour_attrib3().ok_or_else(|| format!("target {i}: layout {:?}", lease.backing.colour_layout))?;
        if lease.backing.modifier() == Some(0) && lease.backing.row_pitch != (w as u64 * b).next_multiple_of(256) {
            return Err(format!("target {i}: linear row pitch {} for {w} x {b} B", lease.backing.row_pitch));
        }
        Ok(attrib3)
    };
    let prepared = check().and_then(|attrib3| {
        let buf = backend_amd::queue::ImportedBuf::import(&m.dev, lease.backing.fd.as_raw_fd())?;
        let sync = backend_amd::queue::ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd())?;
        let mut targets = [None; 8];
        targets[i as usize] = Some(ColorTarget { va: buf.va + lease.backing.offset, attrib3 });
        let ib = build(sh, d, &es_p, &ps_p, &targets)?;
        Ok((buf, sync, ib, attrib3))
    });
    let (buf, sync, mut ib, attrib3) = match prepared {
        Ok(p) => p,
        Err(e) => {
            // SAFETY: nothing was submitted for this lease.
            unsafe { lease.cancel() }.map_err(|c| format!("STOP cancel after '{e}': {c}"))?;
            return Err(e);
        }
    };
    sh.done += 1;
    let n = sh.done as u64;
    sh.label.write(0, &[0u8; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let waits = [(sync.handle, lease.ready.1)];
    let submitted = m.vm.with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit(&mut ib, &waits, l));
    let t = match submitted {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            unsafe { lease.cancel() }.map_err(|c| format!("STOP cancel after a failed submit: {c}"))?;
            return Err(format!("STOP submit: {e:?}"));
        }
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|c| format!("STOP cancel after a failed BO list: {c}"))?;
            return Err(format!("STOP bo list: {e}"));
        }
    };
    sh.code_slots.submitted();
    GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
    // Hand the image back on the native completion (native_wrote waits for it); a hang or
    // fault then fails the handback, which the lease turns into a lost device.
    let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
    // SAFETY: a fresh descriptor from export_fd.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    let t1 = Instant::now();
    let outcome = crate::gpu::images::native_wrote(lease, fd, t.seq).map_err(|e| format!("STOP handback: {e}"))?;
    let gpu_us = t1.elapsed().as_micros();
    if let Some(f) = m.dev.new_fault() {
        return Err(format!("STOP VM fault {f:?}"));
    }
    if sh.label.read_u64(0) != n {
        return Err("STOP end label missing".into());
    }
    drop((buf, sync));
    Ok(format!("{} {}x{}, target {base:#x} attrib3 {attrib3:#x}, {outcome:?}, wait {gpu_us} us", if d.index.is_some() { "indexed" } else { "auto" }, d.count, d.instances.max(1)))
}
