//! What a running title's programs need built before play: the list of those it has handed over
//! (`sceAgcCreateShader`), and the build of one. Titles hand them over in sets, at their start and as
//! a level loads (GTA VI 3,854 compute programs at once and never one more, Yōtei's in four), so a
//! set can be built whole while the title's time stands still. When, on which threads and in how much
//! memory is the caller's.
//!
//! A compute program is built alone; vertex and pixel programs only as the pairs draws were recorded
//! with, once both are there: nothing in the two says which targets and states they are drawn with.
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

/// Programs of every stage handed over since `build_list` last took them, and how long ago the last
/// (None: none). Many may be built already: whether a set is worth a pause is `build_list`'s to say.
pub(crate) fn handed_over() -> (usize, Option<std::time::Duration>) {
    super::precompile::new_objects()
}

/// What speaks for a build, the surest first: the order to make them in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Why {
    /// Draws or dispatches were recorded with it, here or in a list.
    Recorded,
    /// The likeliest by its program's object and code.
    Guess,
    /// Another its code leaves open.
    Second,
}

/// One build to make.
pub(crate) struct Ahead {
    /// The program's size in words: its share of the work and of the memory.
    pub words: usize,
    pub why: Why,
    what: What,
}

impl Ahead {
    /// Whether nothing recorded speaks for it: not to be begun beside a running title.
    pub(crate) fn is_guess(&self) -> bool {
        self.why != Why::Recorded
    }

    /// The order to build in: the surest first, and of those the largest, which set the end.
    pub(crate) fn order(&self) -> (Why, std::cmp::Reverse<usize>) {
        (self.why, std::cmp::Reverse(self.words))
    }

    /// The number that names what is built, for a trace: a compute program's code hash, or a
    /// recorded graphics pipeline's own.
    pub(crate) fn fingerprint(&self) -> (char, u64) {
        match &self.what {
            What::Recipe { id, .. } => ('g', *id),
            What::Object { hash, .. } | What::Build { hash, .. } => ('c', *hash),
        }
    }
}

enum What {
    /// A recorded graphics pipeline, by its index and the number that names it.
    Recipe { index: usize, id: u64 },
    Object { addr: u64, hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32 },
    Build { hash: u64, code: Arc<Vec<u32>>, spec: Box<Spec>, of: Arc<Program> },
}

/// A program being built: it is done when the last of its builds is.
struct Program {
    id: u64,
    left: AtomicUsize,
    /// A build failed for a reason that is not the program's: the next start tries again.
    again: AtomicBool,
    keys: Mutex<Vec<Key>>,
}

impl Program {
    fn ended(&self, made: Made) {
        match made {
            Made::Kept(key) => self.keys.lock().push(('c', key)),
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
    let id = super::shaders::hash_words(&[hash as u32, (hash >> 32) as u32, rsrc2, local[0], local[1], local[2], modifier]);
    inventory_id(id,super::precompile::shared::loading::revision())
}
fn inventory_id(id:u64,revision:u64)->u64 {
    if revision==0 {id} else {super::shaders::hash_words(&[id as u32,(id>>32) as u32,revision as u32,(revision>>32) as u32])}
}

/// A pipeline of the store: 'c' compute or 'g' graphics, and its key.
type Key = (char, u64);

/// The programs done and their pipelines, read once.
type Done = HashMap<u64, Vec<Key>>;
static DONE: Mutex<Option<Done>> = Mutex::new(None);

fn record_path() -> Option<std::path::PathBuf> {
    super::precompile::store_dir().map(|d| d.join("built-ahead.txt"))
}

/// What the record holds for: another translator, device or driver begins it anew.
fn record_head() -> String {
    #[cfg(gpu_vulkan)]
    let device = super::pcache::preparation_identity(None).unwrap_or_default();
    #[cfg(not(gpu_vulkan))]
    let device = String::new();
    format!("# programs built before play; {} r{}; {device}", rdna::SOURCE_HASH, super::compbench::PREPARATION_RULES)
}

fn record_line(id: u64, keys: &[Key]) -> String {
    let mut line = format!("{id:016x}");
    keys.iter().for_each(|(kind, k)| line.push_str(&format!(" {kind}{k:016x}")));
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
            let hex = |w: &str| u64::from_str_radix(w, 16).ok();
            let mut w = l.strip_suffix(" .")?.split(' ');
            let key = |w: &str| ["c", "g"].iter().find_map(|k| Some((k.chars().next()?, hex(w.strip_prefix(k)?)?)));
            Some((hex(w.next()?)?, w.map(key).collect::<Option<Vec<Key>>>()?))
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

fn note_done(id: u64, keys: Vec<Key>) {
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
    keys.is_some_and(|k| k.into_iter().all(|(kind, k)| if kind == 'g' { super::exec::gfx_key_prepared(k) } else { super::exec::compute_key_prepared(k) }))
}

/// What the programs handed over since the last call still need built, in the order to build it
/// (`Ahead::order`). Reads every new program once: not for a thread the title waits on.
pub(crate) fn build_list() -> Vec<Ahead> {
    let mut listed = HashSet::new();
    let mut list = Vec::new();
    let mut words = HashMap::new();
    let mut drawn = Vec::new();
    for (addr, object) in super::precompile::take_objects() {
        // (A program its title has unmapped again is left out.)
        let Ok((code, _, hash)) = super::shaders::program_copy(addr) else { continue };
        let code=Arc::new(code);
        if super::precompile::shared::loading::active() {
            super::precompile::shared::loading::supplied(hash,code.clone());
        }
        let Some((rsrc2, local, modifier)) = object else {
            words.insert(hash, code.len());
            drawn.push((hash, addr));
            continue;
        };
        let id = object_id(hash, rsrc2, local, modifier);
        if listed.insert(id) && !done(id) {
            let shared = !super::precompile::shared::loading::compute(hash,&code,addr).is_empty();
            let why = if shared || super::precompile::recorded(hash) { Why::Recorded } else { Why::Guess };
            list.push(Ahead { words: code.len(), why, what: What::Object { addr, hash, rsrc2, local, modifier } });
        }
    }
    for (index, id) in super::precompile::recipes_with(&drawn) {
        if !done(id) {
            let (vs, ps) = super::precompile::recipe_codes(index);
            // (One of an earlier set counts nothing: its size is not at hand.)
            let size = |h: u64| words.get(&h).copied().or_else(||super::precompile::shared::loading::known_words(h)).unwrap_or(0);
            let why=if super::precompile::shared::loading::is_secondary(index){Why::Second}else{Why::Recorded};
            list.push(Ahead { words: size(vs) + size(ps), why, what: What::Recipe { index, id } });
        }
    }
    list.sort_by_key(Ahead::order);
    list
}

/// Makes one build of `build_list`'s. `further` gets the other builds its program needs before this
/// one begins, for threads that are free (by `Ahead::order` among the rest; not called for none).
/// From any thread; the device exists (`hal::ready`) and the session's addresses are set
/// (`fixedva::settled`).
pub(crate) fn build(a: &Ahead, further: impl FnOnce(Vec<Ahead>)) -> PreparationOutcome {
    match &a.what {
        What::Recipe { index, id } => {
            let (outcome, key) = super::exec::with_ahead_key(|| super::precompile::prepare_gfx_outcome(*index));
            match (outcome, key) {
                (PreparationOutcome::Built | PreparationOutcome::Hit, Some(k)) => note_done(*id, vec![('g', k)]),
                // (Left out for good, `run_gfx_result`; a failed one is tried again at the next start.)
                (PreparationOutcome::Skipped, _) => note_done(*id, Vec::new()),
                _ => {}
            }
            outcome
        }
        What::Build { hash, code, spec, of } => {
            let (outcome, made) = make(code, *hash, spec);
            of.ended(made);
            outcome
        }
        What::Object { addr, hash, rsrc2, local, modifier } => {
            let id = object_id(*hash, *rsrc2, *local, *modifier);
            let Ok((code, insts, now)) = super::shaders::program_copy(*addr) else { return PreparationOutcome::Skipped };
            if now != *hash {
                return PreparationOutcome::Skipped;
            }
            super::shaders::note_program(&code, &insts, *hash);
            let builds = builds(*addr, &code, &insts, *hash, *rsrc2, *local, *modifier);
            if builds.is_empty() {
                note_done(id, Vec::new());
                return PreparationOutcome::Skipped;
            }
            let of = Arc::new(Program { id, left: AtomicUsize::new(builds.len()), again: AtomicBool::new(false), keys: Mutex::new(Vec::new()) });
            let code = Arc::new(code);
            let mut builds = builds.into_iter();
            let Some(first) = builds.next() else { return PreparationOutcome::Skipped };
            let why = if a.why == Why::Recorded { Why::Recorded } else { Why::Second };
            let more: Vec<Ahead> = builds.map(|s| Ahead { words: a.words, why, what: What::Build { hash: *hash, code: code.clone(), spec: Box::new(s), of: of.clone() } }).collect();
            if !more.is_empty() {
                further(more);
            }
            let (outcome, made) = make(&code, *hash, &first);
            of.ended(made);
            outcome
        }
    }
}

/// The builds a program needs, the likeliest first: those its dispatches were recorded with,
/// keyed as dispatches are now, else
/// what its object says (`shaders::object_builds`).
fn builds(addr: u64, code: &[u32], insts: &[rdna::Inst], hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> Vec<Spec> {
    // (A record does not say whether its dispatches were sized in threads.)
    let mut specs = super::shaders::with_partial(super::precompile::keyed_learned_specs(hash, code), modifier);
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
    fn a_new_recipe_inventory_does_not_inherit_completed_guesses() {
        assert_eq!(inventory_id(7,0),7);
        assert_eq!(inventory_id(7,9),inventory_id(7,9));
        assert_ne!(inventory_id(7,9),inventory_id(7,10));
    }

    #[test]
    fn a_record_holds_for_its_own_translator_and_driver() {
        let (a, b) = (0x0123_4567_89ab_cdefu64, 7u64);
        let text = format!("# head\n{}{}{:016x} 00000000000000", record_line(a, &[('c', 1), ('g', 2)]), record_line(b, &[]), 9);
        assert_eq!(parse_record(&text, "# head"), Done::from([(a, vec![('c', 1), ('g', 2)]), (b, vec![])]), "the cut line is no program");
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
        assert_eq!(noted(p.id), Some(vec![('c', 5)]));
        let p = program(0xfeed_0002);
        p.ended(Made::Again);
        p.ended(Made::Kept(6));
        assert_eq!(noted(p.id), None, "the next start tries it again");
    }

    #[test]
    fn recorded_builds_come_first_then_the_largest() {
        let a = |words, why| Ahead { words, why, what: What::Recipe { index: 0, id: 0 } };
        let mut list = [a(9, Why::Second), a(5, Why::Guess), a(1, Why::Recorded), a(7, Why::Guess), a(3, Why::Recorded)];
        list.sort_by_key(Ahead::order);
        assert_eq!(list.map(|a| a.words), [3, 1, 7, 5, 9]);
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
