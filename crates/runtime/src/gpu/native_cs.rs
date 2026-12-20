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
    *ON.get_or_init(|| matches!(std::env::var("DS_NATIVE_COMPUTE").ok().as_deref(), Some("census")))
}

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
