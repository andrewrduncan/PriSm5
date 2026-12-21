//! Native draws in the standalone backend (overhaul, NATIVEC A2–A5).
//!
//! The guest's register state at the draw goes to the host through `regmap` unchanged, render
//! targets and depth included: memory is native-owned (only the host GPU touches it), so the
//! guest's addresses, swizzle modes and metadata stay self-consistent. The backend adds what it
//! owns: the lifted ES (NGG primitive) and PS programs, their user data with the attribute ring,
//! and the graphics preamble. One PM4 sequence per draw on the graphics lane.
use super::*;
use crate::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES};
use crate::pm4::reemit;
use crate::program::graphics;
use guest_gpu::ir::Draw;
use rdna::reenc::{GraphicsLaunch, GraphicsPlan, GraphicsStage};

/// Graphics resources the backend owns: the attribute ring, and prepared stages by their exact
/// inputs (stage, code, launch, descriptor words, store key registers).
#[derive(Default)]
pub(super) struct Gfx {
    ring: OnceLock<Result<GpuBuf, String>>,
    stages: Mutex<HashMap<StageKey, Result<Stage, String>>>,
    pub(super) draws: AtomicU64,
}

type StageKey = (u8, u64, u32, u32, u8, Vec<Option<Vec<u32>>>, Vec<(u32, u32)>);

#[derive(Clone)]
struct Stage {
    va: u64,
    vgprs: u32,
    ring: Option<crate::program::AttributeRing>,
}

/// SH bank indices of the stage registers: (PGM_LO, RSRC1, USER_DATA_0).
const ES: (usize, usize, usize) = (0xC8, 0x8A, 0x8C);
const PS: (usize, usize, usize) = (0x08, 0x0A, 0x0C);

impl NativeBackend {
    pub(super) fn draw(&self, list: &WorkList, work: &guest_gpu::worklist::Work, draw: Draw) -> Result<Item, String> {
        let at = work.node.source.address;
        let state = work.state;
        let control = *list.control(state);
        let (count, index) = match draw {
            Draw::Auto { count } => (count, None),
            Draw::Indexed { count, address } => (count, Some((address, control.index_count))),
            Draw::IndexOffset { count, first } => {
                let size = index_size(list.register(state, Bank::Uconfig, guest_gpu::opcodes::REG_VGT_INDEX_TYPE as usize))?;
                (count, Some((control.index_base + first as u64 * size as u64, control.index_count.saturating_sub(first))))
            }
            Draw::Indirect { .. } | Draw::IndirectMulti { .. } => return Err(format!("{at:#x}: indirect draw (not built yet)")),
            Draw::MultiAuto | Draw::MultiInstanced => return Err(format!("{at:#x}: multi-draw packet")),
        };
        if count == 0 {
            return Err(format!("{at:#x}: empty draw"));
        }
        // The guest's graphics registers at the draw (nonzero only): context, graphics SH (below
        // the compute registers) and UCONFIG.
        let mut regs: Vec<(u32, u32)> = Vec::with_capacity(512);
        for (bank, base, words) in [(Bank::Context, 0x28000u32, 0x400usize), (Bank::Shader, 0xB000, 0x200), (Bank::Uconfig, 0x30000, 0x400)] {
            let mut group = [0u32; guest_gpu::worklist::GROUP_WORDS];
            for g in 0..words / guest_gpu::worklist::GROUP_WORDS {
                list.copy_register_group(state, bank, g, &mut group);
                for (i, &v) in group.iter().enumerate() {
                    if v != 0 {
                        regs.push((base + 4 * (g * guest_gpu::worklist::GROUP_WORDS + i) as u32, v));
                    }
                }
            }
        }
        let read = |a: u32| regs.iter().find(|r| r.0 == a).map_or(0, |r| r.1);
        let sh = |i: usize| list.register(state, Bank::Shader, i);
        let gs_wave = if read(0x28B54) & 1 << 22 != 0 { 32 } else { 64 };
        let ps_wave = if read(0x286D8) & 1 << 15 != 0 { 32 } else { 64 };
        let es = self.gfx_stage(GraphicsStage::Primitive, ES, gs_wave, &sh, &read).map_err(|e| format!("{at:#x}: ES: {e}"))?;
        let ps = self.gfx_stage(GraphicsStage::Pixel, PS, ps_wave, &sh, &read).map_err(|e| format!("{at:#x}: PS: {e}"))?;
        let ring = self.graphics.ring.get_or_init(|| GpuBuf::new(&self.dev, ATTR_RING_BYTES, false, false)).as_ref().map_err(|e| format!("attribute ring: {e}"))?;

        let granule = |v: u32, wave: u8| (v.max(1) - 1) / if wave == 32 { 8 } else { 4 };
        let user_sgprs = |rsrc2: u32, n: u32| (rsrc2 & !(0x3e | 1 << 27)) | (n & 31) << 1 | (n >> 5 & 1) << 27;
        let stage_user = |(_, rsrc, user): (usize, usize, usize)| {
            let rsrc2 = sh(rsrc + 1);
            let n = (((rsrc2 >> 1) & 31) | ((rsrc2 >> 27) & 1) << 5) as usize;
            ((0..n).map(|i| sh(user + i)).collect::<Vec<u32>>(), sh(rsrc), rsrc2)
        };
        let (mut es_user, es_rsrc1, mut es_rsrc2) = stage_user(ES);
        if let Some(r) = es.1.ring {
            es_user.resize(r.user_sgpr as usize, 0);
            let mut d = attr_ring_descriptor(ring.va, ATTR_RING_BYTES as u32);
            d[1] |= (r.param_exports * 16) << 16;
            es_user.extend_from_slice(&d);
            es_rsrc2 = user_sgprs(es_rsrc2, r.host_user_sgprs);
        }
        let (ps_user, ps_rsrc1, ps_rsrc2) = stage_user(PS);

        let mut s = reemit::State::from_guest(regs.iter().copied()).0;
        s.set(0xb320, &[(es.1.va >> 8) as u32]); // SPI_SHADER_PGM_LO_ES (HI from the preamble)
        s.set(0xb228, &[(es_rsrc1 & !0x3f) | granule(es.1.vgprs, gs_wave), es_rsrc2]);
        s.set(0xb230, &es_user);
        s.set(0xb020, &[(ps.1.va >> 8) as u32, (ps.1.va >> 40) as u32 & 0xff, (ps_rsrc1 & !0x3f) | granule(ps.1.vgprs, ps_wave), ps_rsrc2]);
        s.set(0xb030, &ps_user);

        let mut ib = crate::pm4::Ib::new(false);
        reemit::clear_state(&mut ib);
        preamble_gfx11(&mut ib, es.1.va, ring.va);
        s.emit(&mut ib);
        let instances = control.num_instances.max(1);
        match index {
            Some((va, max)) => {
                let size = index_size(list.register(state, Bank::Uconfig, guest_gpu::opcodes::REG_VGT_INDEX_TYPE as usize))?;
                ib.draw_indexed(va, max, count, size, instances)
            }
            None => ib.draw_auto(count, instances),
        }
        ib.flush_cb();
        self.graphics.draws.fetch_add(1, Ordering::Relaxed);
        Ok(Item::Raw(ib.w))
    }

    /// The prepared, placed program of one stage.
    fn gfx_stage(&self, stage: GraphicsStage, (lo, rsrc, user_at): (usize, usize, usize), wave: u8, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32) -> Result<((), Stage), String> {
        let code_base = (sh(lo) as u64) << 8 | (sh(lo + 1) as u64 & 0xFF) << 40;
        if code_base == 0 {
            return Err("no program".into());
        }
        let (rsrc1, rsrc2) = (sh(rsrc), sh(rsrc + 1));
        let user: Vec<u32> = (0..32).map(|i| sh(user_at + i)).collect();
        let words = self.host.program(code_base).ok_or("program code not readable")?;
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = GraphicsLaunch { code_base, rsrc1, rsrc2, wave, host, stage };
        let plan = GraphicsPlan::new(&words, launch).map_err(|e| e.0)?;
        let resources = &plan.resources().resources;
        let (descriptors, _, _) = descriptor_snapshot(self.host.as_ref(), resources, None, &user, code_base, &mut None)?;
        let store_stage = match stage {
            GraphicsStage::Pixel => store::Stage::Pixel,
            GraphicsStage::Primitive => store::Stage::Geometry,
        };
        let key_regs: Vec<(u32, u32)> = store::graphics_key_regs(store_stage).iter().map(|&a| (a, read(a))).collect();
        let key: StageKey = (stage as u8, code_base, rsrc1, rsrc2, wave, descriptors.clone(), key_regs);
        if let Some(v) = self.graphics.stages.lock().unwrap().get(&key) {
            return v.clone().map(|s| ((), s));
        }
        let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
        for (i, (r, d)) in resources.iter().zip(&descriptors).enumerate() {
            let Some(d) = d else { continue };
            match r.kind {
                ResKind::Buffer => buffers[i] = d.as_slice().try_into().ok(),
                ResKind::Sampler => samplers[i] = d.as_slice().try_into().ok(),
                ResKind::Image => images[i] = d.as_slice().try_into().ok(),
                _ => {}
            }
        }
        let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
        let result = graphics::prepare_cached(&self.store, self.bridge, self.gfx, &words, launch, Descriptors::Guest(snap), read)
            .and_then(|p| {
                let placed = self.place(&p.program, Access { reads: None, writes: None })?;
                Ok(Stage { va: placed.va, vgprs: p.program.vgprs, ring: p.program.attribute_ring })
            });
        let mut stages = self.graphics.stages.lock().unwrap();
        if stages.len() >= 8192 {
            stages.clear();
        }
        stages.insert(key, result.clone());
        result.map(|s| ((), s))
    }
}

/// Bytes per index from VGT_INDEX_TYPE.
fn index_size(index_type: u32) -> Result<u32, String> {
    match index_type & 3 {
        0 => Ok(2),
        1 => Ok(4),
        2 => Ok(1),
        t => Err(format!("index type {t}")),
    }
}
