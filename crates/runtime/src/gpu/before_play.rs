//! What a running title's compute programs need built before play: the list of those it has handed
//! over (`sceAgcCreateShader`), and the build of one. A title gives its whole set at its start (GTA
//! VI 3,854 programs, in 41 starts of up to 14 minutes never one more), so all of them can be built
//! while its time stands still, once; who pauses, on which threads and in how much memory is the
//! caller's.
//!
//! The builds are those the launcher's preparation makes of the same objects
//! (`shaders::object_builds`, `compbench::prepare_compute`): kept in the stores, not in memory, and
//! never what decides a dispatch, whose own key is looked up as ever.
//!
//! A program whose dispatches were recorded, here or in a list, is built as they were; the guess
//! from its object is for the others.
//!
//! Programs done are named in `built-ahead.txt` beside the shader lists, for this translator, device
//! and driver, each with the pipelines it has: one whose pipelines are gone from the store is listed
//! again.

use super::compbench::PreparationOutcome;
use parking_lot::Mutex;
use rdna::translate::{ImageDim, ResSpec, Spec};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Compute programs handed over so far, and how long ago the last (None: none yet).
pub(crate) fn handed_over() -> (usize, Option<std::time::Duration>) {
    super::precompile::objects()
}

/// One build to make.
pub(crate) struct Ahead {
    /// The program's size in words: its share of the work and of the memory.
    pub words: usize,
    /// A build the program's code leaves open beside its likeliest (`build` gives these).
    pub second: bool,
    what: What,
}

enum What {
    Object { addr: u64, hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32 },
    Build { hash: u64, code: Arc<Vec<u32>>, spec: Box<Spec>, of: Arc<Program> },
}

/// A program being built: it is done when the last of its builds is.
struct Program {
    id: u64,
    left: AtomicUsize,
    /// A build failed for a reason that is not the program's: the next start tries again.
    again: AtomicBool,
    keys: Mutex<Vec<u64>>,
}

impl Program {
    fn ended(&self, made: Made) {
        match made {
            Made::Kept(key) => self.keys.lock().push(key),
            Made::Never => {}
            Made::Again => self.again.store(true, Ordering::Relaxed),
        }
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 && !self.again.load(Ordering::Relaxed) {
            note_done(self.id, std::mem::take(&mut *self.keys.lock()));
        }
    }
}

/// What came of a build: its pipeline's key in the store, no build at any time, or none now.
enum Made {
    Kept(u64),
    Never,
    Again,
}

/// A program as an object describes it (another's registers make another key).
fn object_id(hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> u64 {
    super::shaders::hash_words(&[hash as u32, (hash >> 32) as u32, rsrc2, local[0], local[1], local[2], modifier])
}

/// The programs done and their pipelines' keys, read once.
type Done = HashMap<u64, Vec<u64>>;
static DONE: Mutex<Option<Done>> = Mutex::new(None);

fn record_path() -> Option<std::path::PathBuf> {
    super::precompile::store_dir().map(|d| d.join("built-ahead.txt"))
}

/// What the record holds for: another translator, device or driver begins it anew.
fn record_head() -> String {
    let device = super::pcache::preparation_identity(None).unwrap_or_default();
    format!("# programs built before play; {} r{}; {device}", rdna::SOURCE_HASH, super::compbench::PREPARATION_RULES)
}

fn record_line(id: u64, keys: &[u64]) -> String {
    let mut line = format!("{id:016x}");
    keys.iter().for_each(|k| line.push_str(&format!(" {k:016x}")));
    line + " .\n"
}

fn parse_record(text: &str, head: &str) -> Done {
    let mut lines = text.lines();
    if lines.next() != Some(head) {
        return Done::new();
    }
    // (Every line ends in a full stop: one cut short by a power loss is left out.)
    lines
        .filter_map(|l| {
            let mut w = l.strip_suffix(" .")?.split(' ').map(|w| u64::from_str_radix(w, 16).ok());
            Some((w.next()??, w.collect::<Option<Vec<u64>>>()?))
        })
        .collect()
}

fn with_done<R>(f: impl FnOnce(&mut Done) -> R) -> R {
    let mut g = DONE.lock();
    f(g.get_or_insert_with(|| {
        let (Some(p), head) = (record_path(), record_head()) else { return Done::new() };
        let had = std::fs::read_to_string(&p).map(|t| parse_record(&t, &head)).unwrap_or_default();
        if had.is_empty() {
            let _ = std::fs::write(&p, format!("{head}\n"));
        }
        had
    }))
}

fn note_done(id: u64, keys: Vec<u64>) {
    let line = record_line(id, &keys);
    with_done(|d| d.insert(id, keys));
    super::aside::later(move || {
        use std::io::Write;
        if let Some(p) = record_path() {
            let _ = std::fs::OpenOptions::new().append(true).open(p).and_then(|mut f| f.write_all(line.as_bytes()));
        }
    });
}

/// Whether a program is done and the store still has all it was built for.
fn done(id: u64) -> bool {
    let keys = with_done(|d| d.get(&id).cloned());
    keys.is_some_and(|k| k.into_iter().all(super::exec::compute_key_prepared))
}

/// The programs handed over and not built yet, the largest first: they set the end.
pub(crate) fn build_list() -> Vec<Ahead> {
    let mut listed = HashSet::new();
    let mut list = Vec::new();
    for (addr, rsrc2, local, modifier) in super::precompile::object_list() {
        // (A program its title has unmapped again is left out.)
        let Ok((code, _, hash)) = super::shaders::program_copy(addr) else { continue };
        let id = object_id(hash, rsrc2, local, modifier);
        if listed.insert(id) && !done(id) {
            list.push(Ahead { words: code.len(), second: false, what: What::Object { addr, hash, rsrc2, local, modifier } });
        }
    }
    list.sort_by_key(|a| std::cmp::Reverse(a.words));
    list
}

/// Makes one build of `build_list`'s. Beside it the further builds its program needs, for the end of
/// the list. From any thread; the device exists (`hal::ready`) and the session's addresses are set
/// (`fixedva::settled`).
pub(crate) fn build(a: &Ahead) -> (PreparationOutcome, Vec<Ahead>) {
    match &a.what {
        What::Build { hash, code, spec, of } => {
            let (outcome, made) = make(code, *hash, spec);
            of.ended(made);
            (outcome, Vec::new())
        }
        What::Object { addr, hash, rsrc2, local, modifier } => {
            let id = object_id(*hash, *rsrc2, *local, *modifier);
            let Ok((code, insts, now)) = super::shaders::program_copy(*addr) else { return (PreparationOutcome::Skipped, Vec::new()) };
            if now != *hash {
                return (PreparationOutcome::Skipped, Vec::new());
            }
            super::shaders::note_program(&code, &insts, *hash);
            let builds = builds(*addr, &code, &insts, *hash, *rsrc2, *local, *modifier);
            if builds.is_empty() {
                note_done(id, Vec::new());
                return (PreparationOutcome::Skipped, Vec::new());
            }
            let of = Arc::new(Program { id, left: AtomicUsize::new(builds.len()), again: AtomicBool::new(false), keys: Mutex::new(Vec::new()) });
            let code = Arc::new(code);
            let (outcome, made) = make(&code, *hash, &builds[0]);
            of.ended(made);
            let more = builds.into_iter().skip(1).map(|s| Ahead { words: a.words, second: true, what: What::Build { hash: *hash, code: code.clone(), spec: Box::new(s), of: of.clone() } }).collect();
            (outcome, more)
        }
    }
}

/// The builds a program needs, the likeliest first: those its dispatches were recorded with,
/// keyed as dispatches are now, else
/// what its object says (`shaders::object_builds`).
fn builds(addr: u64, code: &[u32], insts: &[rdna::Inst], hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> Vec<Spec> {
    let mut specs = super::precompile::keyed_learned_specs(hash, code);
    // (A record does not say whether its dispatches came by threads.)
    specs.iter_mut().for_each(|s| super::shaders::by_modifier(s, modifier));
    if specs.is_empty() {
        let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
        let plan = rdna::analysis::analyze_opts(insts, user_sgprs, 0, super::shaders::gpu_loads(hash), super::shaders::gpu_lengths());
        specs = super::shaders::object_builds(addr, insts, &plan, hash, rsrc2, local, modifier);
    }
    // (Multisampled storage images: no dispatch of such a program was seen, and their modules need a
    // capability of their own, `precompile::run`.)
    let ms = |s: &Spec| s.resources.iter().any(|r| matches!(r, ResSpec::Image { dim: ImageDim::D2Msaa | ImageDim::D2MsaaArray, .. }));
    let mut out: Vec<Spec> = Vec::new();
    // (Of each the variant every first use has; the measuring one is made beside play.)
    for s in specs.into_iter().filter_map(|g| super::shaders::dispatch_variants(g).into_iter().next()).filter(|s| !ms(s)) {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

fn make(code: &[u32], hash: u64, spec: &Spec) -> (PreparationOutcome, Made) {
    let r = super::shaders::prepared_code(code, hash, spec.clone()).map(|p| p.key()).and_then(|key| Ok((key, super::compbench::prepare_compute(code, hash, spec)?.1)));
    match r {
        Ok((key, outcome)) => (outcome, Made::Kept(key)),
        Err(e) => {
            crate::info!("build before play: program {hash:#018x}: {e}");
            // (A card or a memory that failed says nothing about the program.)
            (PreparationOutcome::Failed, if e.contains("DEVICE") || e.contains("MEMORY") { Made::Again } else { Made::Never })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_holds_for_its_own_translator_and_driver() {
        let (a, b) = (0x0123_4567_89ab_cdefu64, 7u64);
        let text = format!("# head\n{}{}{:016x} 00000000000000", record_line(a, &[1, 2]), record_line(b, &[]), 9);
        assert_eq!(parse_record(&text, "# head"), Done::from([(a, vec![1, 2]), (b, vec![])]), "the cut line is no program");
        assert!(parse_record(&text, "# another driver").is_empty());
        assert!(parse_record("", "# head").is_empty());
    }

    #[test]
    fn a_program_is_done_with_the_last_of_its_builds() {
        let program = |id| Program { id, left: AtomicUsize::new(2), again: AtomicBool::new(false), keys: Mutex::new(Vec::new()) };
        let noted = |id: u64| with_done(|d| d.get(&id).cloned());
        let p = program(0xfeed_0001);
        p.ended(Made::Kept(5));
        assert_eq!(noted(p.id), None, "one build is still to come");
        p.ended(Made::Never);
        assert_eq!(noted(p.id), Some(vec![5]));
        let p = program(0xfeed_0002);
        p.ended(Made::Again);
        p.ended(Made::Kept(6));
        assert_eq!(noted(p.id), None, "the next start tries it again");
    }

    #[test]
    fn a_program_with_other_registers_is_another_entry() {
        let id = object_id(1 << 40, 0x98, [8, 8, 1], 0x8041);
        assert_eq!(id, object_id(1 << 40, 0x98, [8, 8, 1], 0x8041));
        for other in [object_id(1, 0x98, [8, 8, 1], 0x8041), object_id(1 << 40, 0x9A, [8, 8, 1], 0x8041), object_id(1 << 40, 0x98, [8, 1, 8], 0x8041), object_id(1 << 40, 0x98, [8, 8, 1], 0x41)] {
            assert_ne!(id, other);
        }
    }
}
