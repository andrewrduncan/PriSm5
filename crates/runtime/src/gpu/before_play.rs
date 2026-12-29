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
//! Programs done are named in `built-ahead.txt` beside the shader lists, for this translator, device
//! and driver: a later start lists what is new without looking at a program's code twice.

use super::compbench::PreparationOutcome;
use parking_lot::Mutex;
use rdna::translate::{ImageDim, ResSpec, Spec};
use std::collections::HashSet;
use std::sync::Arc;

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
    Build { hash: u64, code: Arc<Vec<u32>>, spec: Box<Spec> },
}

/// A program as an object describes it (another's registers make another key).
fn object_id(hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> u64 {
    super::shaders::hash_words(&[hash as u32, (hash >> 32) as u32, rsrc2, local[0], local[1], local[2], modifier])
}

/// The programs done, read once: None without a store.
static DONE: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

fn record_path() -> Option<std::path::PathBuf> {
    super::precompile::store_dir().map(|d| d.join("built-ahead.txt"))
}

/// What the record holds for: another translator, device or driver begins it anew.
fn record_head() -> String {
    let device = super::pcache::preparation_identity(None).unwrap_or_default();
    format!("# programs built before play; {} r{}; {device}", rdna::SOURCE_HASH, super::compbench::PREPARATION_RULES)
}

fn parse_record(text: &str, head: &str) -> HashSet<u64> {
    let mut lines = text.lines();
    if lines.next() != Some(head) {
        return HashSet::new();
    }
    // (A line cut short by a power loss is another number or none: its program is looked at again.)
    lines.filter(|l| l.len() == 16).filter_map(|l| u64::from_str_radix(l, 16).ok()).collect()
}

fn with_done<R>(f: impl FnOnce(&mut HashSet<u64>) -> R) -> R {
    let mut g = DONE.lock();
    f(g.get_or_insert_with(|| {
        let (Some(p), head) = (record_path(), record_head()) else { return HashSet::new() };
        let had = std::fs::read_to_string(&p).map(|t| parse_record(&t, &head)).unwrap_or_default();
        if had.is_empty() {
            let _ = std::fs::write(&p, format!("{head}\n"));
        }
        had
    }))
}

fn note_done(id: u64) {
    if with_done(|d| d.insert(id)) {
        super::aside::later(move || {
            use std::io::Write;
            if let Some(p) = record_path() {
                let _ = std::fs::OpenOptions::new().append(true).open(p).and_then(|mut f| f.write_all(format!("{id:016x}\n").as_bytes()));
            }
        });
    }
}

/// The programs handed over and not built yet, the largest first: they set the end.
pub(crate) fn build_list() -> Vec<Ahead> {
    let mut listed = HashSet::new();
    let mut list = Vec::new();
    for (addr, rsrc2, local, modifier) in super::precompile::object_list() {
        // (A program its title has unmapped again is left out.)
        let Ok((code, _, hash)) = super::shaders::program_copy(addr) else { continue };
        let id = object_id(hash, rsrc2, local, modifier);
        if listed.insert(id) && !with_done(|d| d.contains(&id)) {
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
        What::Build { hash, code, spec } => (make(code, *hash, spec).0, Vec::new()),
        What::Object { addr, hash, rsrc2, local, modifier } => {
            let id = object_id(*hash, *rsrc2, *local, *modifier);
            let Ok((code, insts, now)) = super::shaders::program_copy(*addr) else { return (PreparationOutcome::Skipped, Vec::new()) };
            if now != *hash {
                return (PreparationOutcome::Skipped, Vec::new());
            }
            super::shaders::note_program(&code, &insts, *hash);
            let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
            let plan = rdna::analysis::analyze_opts(&insts, user_sgprs, 0, super::shaders::gpu_loads(*hash), super::shaders::gpu_lengths());
            let builds: Vec<Spec> = super::shaders::object_builds(*addr, &insts, &plan, *hash, *rsrc2, *local, *modifier)
                .into_iter()
                // (The variant every first use has; the measuring one is made beside play.)
                .filter_map(|g| super::shaders::dispatch_variants(g).into_iter().next())
                .collect();
            // (Multisampled storage images: no dispatch of such a program was seen, and their
            // modules need a capability of their own, `precompile::run`.)
            let ms = |s: &Spec| s.resources.iter().any(|r| matches!(r, ResSpec::Image { dim: ImageDim::D2Msaa | ImageDim::D2MsaaArray, .. }));
            let mut builds = builds.into_iter();
            let Some(first) = builds.next().filter(|s| !ms(s)) else {
                note_done(id);
                return (PreparationOutcome::Skipped, Vec::new());
            };
            let code = Arc::new(code);
            let (outcome, again) = make(&code, *hash, &first);
            if !again {
                note_done(id);
            }
            let more = builds.map(|s| Ahead { words: a.words, second: true, what: What::Build { hash: *hash, code: code.clone(), spec: Box::new(s) } }).collect();
            (outcome, more)
        }
    }
}

/// The build, and whether a later start is to try it again (a card or a memory that failed says
/// nothing about the program).
fn make(code: &[u32], hash: u64, spec: &Spec) -> (PreparationOutcome, bool) {
    match super::compbench::prepare_compute(code, hash, spec) {
        Ok((_, outcome)) => (outcome, false),
        Err(e) => {
            crate::info!("build before play: program {hash:#018x}: {e}");
            (PreparationOutcome::Failed, e.contains("DEVICE") || e.contains("MEMORY"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_holds_for_its_own_translator_and_driver() {
        let (a, b) = (0x0123_4567_89ab_cdefu64, 7u64);
        let text = format!("# head\n{a:016x}\n{b:016x}\n01234\n");
        assert_eq!(parse_record(&text, "# head"), HashSet::from([a, b]), "the cut line is no program");
        assert!(parse_record(&text, "# another driver").is_empty());
        assert!(parse_record("", "# head").is_empty());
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
