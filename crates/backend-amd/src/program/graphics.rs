//! In-process graphics preparation and persistent store integration. The draw
//! owner supplies descriptor class proofs and the matching guest register state.
use super::{aco, store};
use crate::device::GfxLevel;
use rdna::reenc::{self, Descriptors, GraphicsLaunch, GraphicsPlan, GraphicsStage, NativeGfx};
use std::time::Instant;

const REENC_VERSION: u32 = 1;

pub struct PreparedGraphics {
    pub program: aco::Lifted,
    pub key: store::Key,
    pub source: store::Source,
    pub prepare_us: u64,
    pub lookup_or_lift_us: u64,
}

/// Prepare a graphics stage and retrieve its host code and ABI metadata from
/// the program store. `read_guest_register` supplies the same draw snapshot
/// that the re-emitter will use. Descriptor snapshot validity for every use
/// remains the caller's responsibility.
pub fn prepare_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    gfx: GfxLevel,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: Descriptors<'_>,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedGraphics, String> {
    let host = match gfx {
        GfxLevel::Gfx11 | GfxLevel::Gfx11_5 => NativeGfx::Gfx11,
        GfxLevel::Gfx12 => NativeGfx::Gfx12,
        _ => return Err("graphics preparation requires gfx11 or newer".into()),
    };
    if launch.host != host {
        return Err("graphics launch host does not match selected device".into());
    }
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let prepared = reenc::prepare_graphics(&plan, descriptors).map_err(|e| e.0)?;
    let (stage, lift_stage) = match launch.stage {
        GraphicsStage::Pixel => (store::Stage::Pixel, aco::GraphicsStage::Pixel),
        GraphicsStage::Primitive => (store::Stage::Geometry, aco::GraphicsStage::Primitive { guest_user_sgprs: plan.user_sgprs() as u8 }),
    };
    let key = store::Key {
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        code_base: launch.code_base,
        rsrc1: launch.rsrc1,
        rsrc2: launch.rsrc2,
        common_words: prepared.common_words,
        listing: prepared.listing,
        decoder: prepared.decoder_id.into(),
        stage,
        wave: launch.wave,
        gfx: aco::gfx_number(gfx),
        reenc: REENC_VERSION,
        bridge: bridge.build_id.clone(),
        flags: 0,
        extra: store::graphics_extra(stage, read_guest_register),
    };
    let prepare_us = start.elapsed().as_micros() as u64;
    let (program, source, lookup_or_lift_us) = store.get_or_lift(&key, || {
        bridge.lift_graphics(gfx, launch.wave, lift_stage, &key.listing, 0)
    })?;
    Ok(PreparedGraphics { program, key, source, prepare_us, lookup_or_lift_us })
}


// The graphics shadow currently uses two fixed executable slots. Code is
// published under the owning queue's lock, after prior work retired.
#[derive(Default)]
pub struct CodeSlots {
    words: [Vec<u32>; 2],
    generation: u64,
    submitted: u64,
}

impl CodeSlots {
    /// Record exact contents, returning whether the CPU must rewrite the slot.
    /// The first placement has never been fetched and needs no I$ invalidate.
    pub fn update(&mut self, slot: usize, words: &[u32]) -> bool {
        let previous = &mut self.words[slot];
        if previous.as_slice() == words {
            return false;
        }
        if !previous.is_empty() {
            self.generation = self.generation.checked_add(1).expect("code generation overflow");
        }
        previous.clear();
        previous.extend_from_slice(words);
        true
    }

    pub fn instruction_invalidate(&self) -> bool {
        self.generation != self.submitted
    }

    /// A successfully submitted IB contains any required invalidation. A
    /// refused draw or failed submission leaves it pending for the next IB.
    pub fn submitted(&mut self) {
        self.submitted = self.generation;
    }
}

#[cfg(test)]
mod slot_tests {
    use super::CodeSlots;

    #[test]
    fn reused_code_requires_invalidate_until_submitted() {
        let mut slots = CodeSlots::default();
        assert!(slots.update(0, &[1, 2]));
        assert!(slots.update(1, &[3, 4]));
        assert!(!slots.instruction_invalidate());
        assert!(!slots.update(0, &[1, 2]));
        assert!(slots.update(0, &[5]));
        assert!(slots.instruction_invalidate());
        assert!(!slots.update(0, &[5]));
        assert!(slots.instruction_invalidate());
        slots.submitted();
        assert!(!slots.instruction_invalidate());
        assert!(slots.update(1, &[3, 4, 6]));
        assert!(slots.instruction_invalidate());
    }
}
