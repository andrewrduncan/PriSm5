//! What consecutive draws share (REUSE-MAP P4/S48, P5/S47, S53).
//!
//! A run is a stretch of one list's translation with only draws, state and markers in it: the
//! guest put nothing between them that writes memory or orders work, and the list is not submitted
//! yet, so a second read of the same descriptors through the same user data finds nothing the
//! first could not have found. Every other node, and the start of a list, ends the run
//! (`end`). Nothing here outlives it, so nothing here needs a memory or mapping epoch.
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use super::draw::{Stage, StageProgram};
use super::Access;

/// (stage, code, rsrc1, rsrc2, wave).
pub(super) type Launch = (u8, u64, u32, u32, u8);

/// Everything `gfx_stage` reads of the registers.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct StageInputs {
    pub launch: Launch,
    pub user: [u32; 32],
    /// The store's key registers, then the two the owned-colour rule looks at.
    pub regs: Vec<u32>,
}

/// Image table inputs: its views, its slots, the draw's own targets (gfx12).
type TableInputs = (Vec<(usize, [u32; 8], bool)>, usize, Option<Vec<u64>>);

/// What tells two draws with equal registers apart, beyond their packets' own words. The SGPRs an
/// indirect draw's CP writes must be the same ones: the repeat then writes all that the first did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Kind {
    pub locations: Option<(guest_gpu::ir::Locations, Option<u32>)>,
    pub instances: u32,
    /// The vertex count where the state was checked for it (gfx12, direct draws), else 0.
    pub checked_count: u32,
}

#[derive(Clone)]
pub(super) enum Outcome {
    /// Drawn: the ES user SGPRs in use and what its stages and targets access.
    Drawn { es_user: usize, access: Access },
    NoEffect(Access),
    /// Refused, at this packet.
    Refused(u64, String),
}

pub(super) struct Last {
    pub kind: Kind,
    pub regs: Box<[[u32; 0x400]; 3]>,
    pub outcome: Outcome,
}

#[derive(Default)]
struct Run {
    programs: HashMap<Launch, Arc<StageProgram>>,
    stages: HashMap<StageInputs, (Access, Result<(Option<Vec<(u64, u64)>>, Stage), String>)>,
    tables: HashMap<TableInputs, u64>,
    last: Option<Last>,
}

thread_local! {
    static RUN: RefCell<Run> = RefCell::new(Run::default());
}

thread_local! {
    static GFX12: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether draws share anything: `DS_NATIVE_DRAW_REUSE` (0 or 1), else on gfx11 only (gfx12 waits
/// for its pictures to be compared). Off with the draw logs, the probe and the draw limit, which
/// want each draw's own preparation.
fn on() -> bool {
    static CHOSEN: OnceLock<(bool, Option<bool>)> = OnceLock::new();
    let (whole, chosen) = *CHOSEN.get_or_init(|| (
        ["DS_NATIVE_DRAW_LOG", "DS_NATIVE_DRAW_PROBE", "DS_NATIVE_DRAW_MAX"].iter().all(|v| std::env::var_os(v).is_none()),
        match std::env::var("DS_NATIVE_DRAW_REUSE").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        },
    ));
    whole && chosen.unwrap_or(!GFX12.with(|g| g.get()))
}

/// A list begins.
pub(super) fn begin(gfx12: bool) {
    GFX12.with(|g| g.set(gfx12));
    end();
}

/// Work other than draws and state follows.
pub(super) fn end() {
    RUN.with(|r| {
        let mut r = r.borrow_mut();
        r.programs.clear();
        r.stages.clear();
        r.tables.clear();
        r.last = None;
    });
}

/// The bytes an image is read from changed place (a target or a written view now has a backing of
/// its own): stages and tables made before must be made again. The programs stay.
pub(super) fn images_moved() {
    RUN.with(|r| {
        let mut r = r.borrow_mut();
        r.stages.clear();
        r.tables.clear();
        r.last = None;
    });
}

/// The last item is not a draw's packets: the next draw has none to go on from. (A refusal or a
/// draw without effect can still repeat.)
pub(super) fn no_open_draw() {
    RUN.with(|r| {
        let last = &mut r.borrow_mut().last;
        if matches!(last, Some(Last { outcome: Outcome::Drawn { .. }, .. })) {
            *last = None;
        }
    });
}

pub(super) fn program(key: &Launch) -> Option<Arc<StageProgram>> {
    RUN.with(|r| r.borrow().programs.get(key).cloned())
}

pub(super) fn note_program(key: Launch, p: &Arc<StageProgram>) {
    RUN.with(|r| r.borrow_mut().programs.insert(key, p.clone()));
}

#[allow(clippy::type_complexity)]
pub(super) fn stage(key: &StageInputs) -> Option<(Access, Result<(Option<Vec<(u64, u64)>>, Stage), String>)> {
    if !on() {
        return None;
    }
    RUN.with(|r| r.borrow().stages.get(key).cloned())
}

pub(super) fn note_stage(key: StageInputs, access: &Access, result: &Result<(Option<Vec<(u64, u64)>>, Stage), String>) {
    if on() {
        RUN.with(|r| r.borrow_mut().stages.insert(key, (access.clone(), result.clone())));
    }
}

/// The table made in this run for these views. Its memory and images are kept by the list since.
pub(super) fn table(views: &[(usize, [u32; 8], bool)], slots: usize, targets: Option<&[u64]>, make: impl FnOnce() -> Result<u64, String>) -> Result<u64, String> {
    // (Making the table of a written view marks its image's bytes as moved.)
    let written = views.iter().any(|v| v.2);
    if !on() || written {
        let made = make();
        if written {
            images_moved();
        }
        return made;
    }
    let key: TableInputs = (views.to_vec(), slots, targets.map(<[u64]>::to_vec));
    if let Some(va) = RUN.with(|r| r.borrow().tables.get(&key).copied()) {
        super::time("draw: table reused", std::time::Duration::ZERO);
        return Ok(va);
    }
    let va = make()?;
    RUN.with(|r| r.borrow_mut().tables.insert(key, va));
    Ok(va)
}

/// The outcome of the draw before, if this one has its registers and kind and nothing came between.
pub(super) fn repeats(kind: &Kind, regs: &[[u32; 0x400]; 3]) -> Option<Outcome> {
    if !on() {
        return None;
    }
    RUN.with(|r| r.borrow().last.as_ref().filter(|l| l.kind == *kind && *l.regs == *regs).map(|l| l.outcome.clone()))
}

/// This draw is the one before the next.
pub(super) fn note(kind: Kind, regs: &[[u32; 0x400]; 3], outcome: Option<Outcome>) {
    RUN.with(|r| r.borrow_mut().last = outcome.filter(|_| on()).map(|outcome| Last { kind, regs: Box::new(*regs), outcome }));
}

/// A refusal's reason, for the packet at `at`.
pub(super) fn refusal_at(first: u64, why: &str, at: u64) -> String {
    match why.strip_prefix(&format!("{first:#x}")) {
        Some(rest) => format!("{at:#x}{rest}"),
        None => why.to_string(),
    }
}

/// Whether the hardware runs a draw's pixel stage (Vulkan's rule, `gpu::shaders::ps_runs`): it
/// writes a colour, or DB_SHADER_CONTROL says that the program exports depth, stencil or a sample
/// mask (bits 0-2, 8), can kill (6) or cover (7) or runs though nothing comes of it (9, 10), or
/// alpha makes the coverage. Otherwise the program registers may hold the pass before's.
pub(super) fn ps_runs(target_mask: u32, shader_mask: u32, db_shader: u32, alpha_to_mask: u32) -> bool {
    target_mask & shader_mask != 0 || db_shader & 0x7c7 != 0 || alpha_to_mask & 1 != 0
}

/// `DS_NATIVE_NOOP_PS=0`: such a draw keeps the program its registers name.
pub(super) fn noop_ps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_NOOP_PS").as_deref() != Ok("0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIRECT: Kind = Kind { locations: None, instances: 1, checked_count: 0 };

    fn refused() -> Option<Outcome> {
        Some(Outcome::Refused(0x1000, "0x1000: PS: T# 0x1000".into()))
    }

    #[test]
    fn a_draw_repeats_only_the_one_right_before_it() {
        end();
        let mut regs = [[0u32; 0x400]; 3];
        regs[0][5] = 7;
        assert!(repeats(&DIRECT, &regs).is_none());
        note(DIRECT, &regs, refused());
        assert!(matches!(repeats(&DIRECT, &regs), Some(Outcome::Refused(0x1000, _))));
        // Another register, instance count or set of CP-written SGPRs is another draw.
        for bank in 0..3 {
            let mut other = regs;
            other[bank][0x3ff] ^= 1;
            assert!(repeats(&DIRECT, &other).is_none());
        }
        assert!(repeats(&Kind { instances: 2, ..DIRECT }, &regs).is_none());
        let at = |base_vertex| Kind { locations: Some((guest_gpu::ir::Locations { base_vertex, start_instance: 0 }, None)), ..DIRECT };
        assert!(repeats(&at(0x8c), &regs).is_none());
        note(at(0x8c), &regs, refused());
        assert!(repeats(&at(0x8c), &regs).is_some());
        assert!(repeats(&at(0x8d), &regs).is_none());
        assert!(repeats(&DIRECT, &regs).is_none(), "the CP wrote SGPRs a direct draw reads");
        // Other work, or a draw that leaves no outcome.
        note(DIRECT, &regs, None);
        assert!(repeats(&DIRECT, &regs).is_none());
        note(DIRECT, &regs, refused());
        end();
        assert!(repeats(&DIRECT, &regs).is_none());
    }

    #[test]
    fn gfx12_shares_nothing_unless_told_to() {
        let regs = [[0u32; 0x400]; 3];
        begin(true);
        note(DIRECT, &regs, refused());
        assert!(repeats(&DIRECT, &regs).is_none());
        begin(false);
        note(DIRECT, &regs, refused());
        assert!(repeats(&DIRECT, &regs).is_some());
        end();
    }

    #[test]
    fn a_drawn_repeat_needs_the_draws_item_to_be_the_last() {
        end();
        let regs = [[0u32; 0x400]; 3];
        note(DIRECT, &regs, Some(Outcome::Drawn { es_user: 3, access: Access::default() }));
        assert!(matches!(repeats(&DIRECT, &regs), Some(Outcome::Drawn { es_user: 3, .. })));
        no_open_draw();
        assert!(repeats(&DIRECT, &regs).is_none());
        note(DIRECT, &regs, refused());
        no_open_draw();
        assert!(repeats(&DIRECT, &regs).is_some());
        end();
    }

    #[test]
    fn a_table_is_made_once_a_run_unless_written_or_moved() {
        end();
        let mut made = 0;
        let mut get = |views: &[(usize, [u32; 8], bool)], targets: Option<&[u64]>| {
            table(views, 1, targets, || {
                made += 1;
                Ok(made)
            }).unwrap()
        };
        let read = [(0, [1; 8], false)];
        assert_eq!((get(&read, None), get(&read, None)), (1, 1));
        assert_eq!(get(&read, Some(&[0x1000])), 2, "a target of the draw is not sampled from its own backing");
        assert_eq!(get(&[(0, [2; 8], false)], None), 3);
        // A written view's image takes a backing of its own: tables before it are stale, and its
        // own is made each time.
        let write = [(0, [1; 8], true)];
        assert_eq!((get(&write, None), get(&write, None), get(&read, None)), (4, 5, 6));
        images_moved();
        assert_eq!(get(&read, None), 7);
        end();
        assert_eq!(get(&read, None), 8);
        end();
        assert_eq!(table(&read, 1, None, || Err("busy".into())), Err("busy".to_string()));
        assert_eq!(table(&read, 1, None, || Ok(9)), Ok(9), "a failure is not kept");
        end();
    }

    #[test]
    fn a_refusal_names_the_packet_it_is_for() {
        assert_eq!(refusal_at(0x1000, "0x1000: PS: T# 0x1000", 0x2000), "0x2000: PS: T# 0x1000");
        assert_eq!(refusal_at(0x1000, "over the limit", 0x2000), "over the limit");
    }

    #[test]
    fn the_pixel_stage_runs_for_colour_depth_export_kill_and_side_effects() {
        // (The register values of Vulkan's test of the same rule.)
        assert!(!ps_runs(0, 0, 0, 0xaa00));
        assert!(!ps_runs(0xf, 0, 0x10, 0xaa00));
        for (target, shader, db, alpha) in [(0, 0, 0x20600, 0xaa00), (0, 0, 0x1410, 0xaa00), (0, 0, 1, 0xaa00), (0, 0, 0x50, 0xaa00), (0xf, 0xf, 0, 0xaa00), (0, 0, 0, 0xaa01)] {
            assert!(ps_runs(target, shader, db, alpha));
        }
    }
}
