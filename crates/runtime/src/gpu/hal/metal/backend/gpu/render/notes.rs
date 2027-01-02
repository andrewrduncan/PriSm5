//! Pixel programs without the emulator's own notes, where the depth they leave matters.
//!
//! A pixel program may note what it missed for the emulator: guest pages not in memory, entries of
//! an image table not bound. On Apple GPUs a pixel program that may write memory, or gives its own
//! depth, and is not tested early leaves a depth of another rounding than any other draw of the same
//! triangle: 2.3% of the pixels are one last bit apart, whether it writes or not and whatever it
//! declares of its depth (M4 Max, 2026-12-31). A pass that tests depth EQUAL over such a pass loses
//! those pixels: some 12,000 dark dots a frame on Black Flag's leaves, whose depth pass cuts them out.
//!
//! So where the title's pixel program writes nothing, the pipeline is made without the notes, and has
//! a twin that has them: drawn after it, tested early against the depth it left, writing no colour,
//! depth or stencil. As the notes repeat until they are answered, the twin follows only draws that may
//! well have some (geometry this pipeline has not drawn before, every draw for some frames after pages
//! came in) and one in `tune metal_quiet`, in turn.
//!
//! A program that gives its own depth, or is tested early, has no such rounding to lose, but the GPU
//! runs one that may write memory for every pixel the triangles cover, hidden or not, whatever the
//! title promised of its depth. Their notes are taken out for that, and the twin is the program as it
//! was.
//!
//! `DS_METAL_NOTES_APART`: the sum of 1 (programs whose depth rounding matters), 2 (those that give
//! their own depth) and 4 (those tested early); 0: the notes stay in.

use super::*;
use crate::gpu::tune;
use std::sync::atomic::AtomicBool;

/// Which programs' notes are taken out (`DS_METAL_NOTES_APART`).
fn which() -> u32 {
    static WHICH: OnceLock<u32> = OnceLock::new();
    *WHICH.get_or_init(|| std::env::var("DS_METAL_NOTES_APART").ok().and_then(|v| v.parse().ok()).unwrap_or(7))
}

/// What the twin is made from.
struct Build {
    stages: Vec<(StageKind, Vec<u32>, String)>,
    colors: Vec<Format>,
    depth: Format,
    topology_class: Topology,
    depth_clamp: bool,
    viewport_clamp: bool,
    fill: u8,
    writes: Option<[bool; 2]>,
}

pub(super) struct Notes {
    build: Build,
    asked: AtomicBool,
    made: OnceLock<Arc<Gfx>>,
    turns: quiet::Turns,
}

/// Twins made; draws of pipelines that have one, and those a twin followed.
static MADE: AtomicU64 = AtomicU64::new(0);
static DRAWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame times line's part, a frame ("" while there are none).
pub fn clause(flips: u64) -> String {
    let [all, twin] = DRAWS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / flips.max(1) as f64);
    if all == 0.0 {
        return String::new();
    }
    format!("; {} pixel programs' notes apart: {all:.0} draws a frame, {twin:.0} with their notes", MADE.load(Ordering::Relaxed))
}

/// The pixel stage of `b` without its notes, and the notes' twin to be. None: nothing to take apart.
pub(super) fn apart(b: &GfxBuild) -> Option<(Vec<u32>, Box<Notes>)> {
    if which() == 0 || b.depth == Format::UNDEFINED || !matches!(b.writes, Some([_, false])) {
        return None;
    }
    let fs = b.stages.iter().find(|s| s.kind == StageKind::Fragment)?;
    let (early, own_depth) = (shader::tests_early(fs.spirv), shader::gives_depth(fs.spirv));
    if which() & (if own_depth { 2 } else if early { 4 } else { 1 }) == 0 {
        return None;
    }
    let plain = shader::without_own_writes(fs.spirv)?;
    let stages = b.stages.iter().map(|s| (s.kind, if s.kind == StageKind::Fragment && !early && !own_depth { shader::with_early_tests(s.spirv) } else { s.spirv.to_vec() }, s.name.clone())).collect();
    let build = Build {
        stages,
        colors: b.colors.to_vec(),
        depth: b.depth,
        topology_class: b.topology_class,
        depth_clamp: b.depth_clamp,
        viewport_clamp: b.viewport_clamp,
        fill: b.fill,
        writes: b.writes,
    };
    Some((plain, Box::new(Notes { build, asked: AtomicBool::new(false), made: OnceLock::new(), turns: quiet::Turns::default() })))
}

impl Notes {
    fn make(&self) -> Result<Arc<Gfx>, String> {
        let b = &self.build;
        let stages: Vec<crate::gpu::hal::GfxStage> = b.stages.iter().map(|(kind, spirv, name)| crate::gpu::hal::GfxStage { kind: *kind, spirv, name: format!("{name} (notes)") }).collect();
        // (No colour.)
        let blend: Vec<BlendState> = b
            .colors
            .iter()
            .map(|_| BlendState {
                enable: false,
                src_color: crate::gpu::hal::BlendFactor::One,
                dst_color: crate::gpu::hal::BlendFactor::Zero,
                color_op: crate::gpu::hal::BlendOp::Add,
                src_alpha: crate::gpu::hal::BlendFactor::One,
                dst_alpha: crate::gpu::hal::BlendFactor::Zero,
                alpha_op: crate::gpu::hal::BlendOp::Add,
                write_mask: 0,
            })
            .collect();
        let g = compile_as(
            &GfxBuild {
                stages: &stages,
                bindings: &[],
                push_mode: false,
                push_constants: &[],
                topology_class: b.topology_class,
                patches: false,
                depth_clamp: b.depth_clamp,
                viewport_clamp: b.viewport_clamp,
                fill: b.fill,
                colors: &b.colors,
                blend: &blend,
                depth: b.depth,
                cache_key: 0,
                code_fingerprint: 0,
                writes: b.writes,
                describe: &|| "a pixel program's notes".into(),
            },
            None,
        )?;
        MADE.fetch_add(1, Ordering::Relaxed);
        Ok(g)
    }

    /// The twin, if it is to follow this draw. `geometry`: as `quiet::pick` has it.
    fn due(&self, g: &Arc<Gfx>, geometry: u64) -> Option<Arc<Gfx>> {
        DRAWS[0].fetch_add(1, Ordering::Relaxed);
        // (Tests: made at once, and after every draw.)
        #[cfg(test)]
        {
            let _ = (g, geometry, &self.asked, &self.turns);
            Some(self.made.get_or_init(|| self.make().unwrap()).clone())
        }
        #[cfg(not(test))]
        {
            let Some(twin) = self.made.get() else {
                if !self.asked.swap(true, Ordering::Relaxed) {
                    let g = g.clone();
                    quiet::later(Box::new(move || {
                        let n = g.notes.as_ref().unwrap();
                        match n.make() {
                            Ok(made) => drop(n.made.set(made)),
                            Err(e) => once!("metal: a pixel program's notes can't be drawn apart, and are lost: {e}"),
                        }
                    }));
                }
                return None;
            };
            let every = tune::metal_quiet();
            if every != 0 && self.turns.why(geometry, every).is_none() {
                return None;
            }
            Some(twin.clone())
        }
    }
}

/// After a draw of `g`: its notes, by drawing `again` with the twin where that is due. (The depth
/// test passes at the depth the draw left; what else it asks is asked again.)
pub(super) fn follow(r: &mut Rec, g: &Arc<Gfx>, geometry: u64, again: impl FnOnce(&mut Rec)) {
    let Some(twin) = g.notes.as_ref().and_then(|n| n.due(g, geometry)) else { return };
    DRAWS[1].fetch_add(1, Ordering::Relaxed);
    let ds = r.gfx.ds;
    r.gfx.ds.write = false;
    r.gfx.ds.stencil = false;
    r.gfx.ds.compare = match ds.compare {
        CompareOp::Less => CompareOp::LessOrEqual,
        CompareOp::Greater => CompareOp::GreaterOrEqual,
        CompareOp::NotEqual => CompareOp::Always,
        c => c,
    };
    r.gfx.pipeline = Some(twin);
    r.gfx.dirty = true;
    again(r);
    r.gfx.ds = ds;
    r.gfx.pipeline = Some(g.clone());
    r.gfx.dirty = true;
}
