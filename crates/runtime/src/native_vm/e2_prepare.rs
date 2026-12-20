//! In-process preparation for explicitly selected native E2 diagnostics.
//! The captured fixture's guest descriptor snapshots and prior oracle gate
//! establish the resource class for this replay. Live titles need the memory
//! owner's generation/ordering proof before using the same preparation API.

use backend_amd::device::GfxLevel;
use backend_amd::program::{aco, store};
use rdna::analysis::{Prov, Ptr, ResKind};
use rdna::reenc::{self, ComputeDescriptors, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

const REENC_VERSION: u32 = 1;

pub(super) fn program_store() -> &'static store::Store {
    static STORE: OnceLock<store::Store> = OnceLock::new();
    STORE.get_or_init(|| store::Store::open(store::Store::default_dir()))
}

fn captured_word(prov: &Prov, user: &[u32], patches: &HashMap<u64, u32>) -> Option<u32> {
    match prov {
        Prov::Const(value) => Some(*value),
        Prov::User(index) => user.get(usize::from(*index)).copied(),
        Prov::Mem(Ptr::User(index), offset) => {
            let index = usize::from(*index);
            let address = u64::from(*user.get(index)?) | u64::from(*user.get(index + 1)?) << 32;
            patches.get(&address.checked_add(u64::from(*offset))?).copied()
        }
        _ => None,
    }
}

fn captured_patches(j: &serde_json::Value) -> Result<HashMap<u64, u32>, String> {
    let mut words = HashMap::new();
    for patch in j["patches"].as_array().ok_or("spec: no patches")? {
        if patch["guest"] != patch["host"] {
            return Err("guest descriptor preparation requires unchanged guest patches".into());
        }
        let address = patch["va"].as_u64().ok_or("spec: patch address missing")?;
        let guest = patch["guest"].as_array().ok_or("spec: guest patch words missing")?;
        for (i, value) in guest.iter().enumerate() {
            let value = u32::try_from(value.as_u64().ok_or("spec: invalid patch word")?).map_err(|_| "spec: patch word overflow")?;
            let at = address.checked_add(4 * i as u64).ok_or("spec: patch address overflow")?;
            if words.insert(at, value).is_some_and(|old| old != value) {
                return Err(format!("conflicting captured descriptor words at {at:#x}"));
            }
        }
    }
    Ok(words)
}

pub(super) fn maybe_prepare(
    gfx: Option<GfxLevel>,
    j: &serde_json::Value,
    guest_code: &[u8],
    code_base: u64,
    rsrc1: u32,
    rsrc2: u32,
    initiator: u32,
    user: &[u32],
) -> Result<Option<(aco::Lifted, store::Key)>, String> {
    let mode = std::env::var("DS_E2_NATIVE_PREPARE").unwrap_or_default();
    if matches!(mode.as_str(), "" | "0") {
        return Ok(None);
    }
    if !matches!(mode.as_str(), "host" | "guest") {
        return Err("DS_E2_NATIVE_PREPARE must be host (proved host patches) or guest (proved guest patches)".into());
    }
    let start = Instant::now();
    let gfx = gfx.ok_or("native device has no recognized gfx level")?;
    let host = match gfx {
        GfxLevel::Gfx11 | GfxLevel::Gfx11_5 => NativeGfx::Gfx11,
        GfxLevel::Gfx12 => NativeGfx::Gfx12,
        _ => return Err("in-process native preparation supports gfx11 and gfx12".into()),
    };
    let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
    let words: Vec<_> = guest_code.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave, host };
    let plan = ComputePlan::new(&words, launch).map_err(|e| e.0)?;
    let prepared = if mode == "host" {
        reenc::prepare(&plan, ComputeDescriptors::HostPatched)
    } else {
        let patches = captured_patches(j)?;
        let resources = &plan.resources().resources;
        let mut buffers = vec![None; resources.len()];
        let mut samplers = vec![None; resources.len()];
        let mut images = vec![None; resources.len()];
        for (index, resource) in resources.iter().enumerate() {
            let Some(dwords) = resource.dwords.iter().map(|p| captured_word(p, user, &patches)).collect::<Option<Vec<_>>>() else {
                continue;
            };
            match resource.kind {
                ResKind::Buffer => buffers[index] = dwords.try_into().ok(),
                ResKind::Sampler => samplers[index] = dwords.try_into().ok(),
                ResKind::Image => images[index] = dwords.try_into().ok(),
                _ => {}
            }
        }
        reenc::prepare(&plan, ComputeDescriptors::Guest(DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() }))
    }.map_err(|e| e.0)?;
    let prepare_us = start.elapsed().as_micros();
    let bridge = aco::bridge()?;
    let key = store::Key {
        code: guest_code.to_vec(), code_base, rsrc1, rsrc2,
        common_words: prepared.common_words,
        listing: prepared.listing,
        decoder: prepared.decoder_id.to_owned(),
        stage: store::Stage::Compute, wave, gfx: aco::gfx_number(gfx),
        reenc: REENC_VERSION, bridge: bridge.build_id.clone(), flags: aco::COMPUTE_ABI,
        extra: Vec::new(),
    };
    let store = program_store();
    let (lifted, source, lift_us) = store.get_or_lift(&key, || bridge.lift_wave(gfx, wave, &key.listing, Some(rsrc2), 0))?;
    println!("e2-spec native prepare: key {} {source:?}, wave{wave}, prepare {prepare_us} us, lookup/lift {lift_us} us, {} code bytes, {} VGPRs", key.id(), lifted.code.len() * 4, lifted.vgprs);
    Ok(Some((lifted, key)))
}

pub(super) fn quarantine(key: Option<&store::Key>, reason: &str) {
    if let Some(key) = key {
        program_store().quarantine(key, reason);
    }
}
