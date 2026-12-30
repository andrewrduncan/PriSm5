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
mod journal;
pub(crate) use journal::{EntryState, entry_states, note_entry, attempt_append, attempt_rows};
pub(super) use journal::append as append_record;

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
    /// One unlisted program's most likely version, outside the held set.
    BackgroundGuess,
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

    pub(crate) fn background_only(&self)->bool { self.why==Why::BackgroundGuess }

    /// The order to build in: the surest first, and of those the largest, which set the end.
    pub(crate) fn order(&self) -> (Why, std::cmp::Reverse<usize>) {
        (self.why, std::cmp::Reverse(self.words))
    }

    /// The number that names what is built, for a trace: a compute program's code hash, or a
    /// recorded graphics pipeline's own.
    pub(crate) fn fingerprint(&self) -> (char, u64) {
        match &self.what {
            What::Recipe { id, .. } => ('g', *id),
            What::Build { hash, .. } => ('c', *hash),
        }
    }
}

enum What {
    /// A recorded graphics pipeline, by its index and the number that names it.
    Recipe { index: usize, id: u64 },
    Build { hash: u64, code: Arc<Vec<u32>>, spec: Box<Spec>, id: u64 },
}

/// A pipeline of the store: 'c' compute or 'g' graphics, and its key.
type Key = (char, u64);

/// The programs done and their pipelines, read once.
type Done = HashMap<u64, Vec<Key>>;
static DONE: Mutex<Option<Done>> = Mutex::new(None);

pub(super) fn record_path() -> Option<std::path::PathBuf> {
    super::precompile::store_dir().map(|d| d.join("built-ahead.txt"))
}

/// What the record holds for: another translator, device or driver begins it anew.
pub(super) fn record_head() -> String {
    #[cfg(gpu_vulkan)]
    let device = super::pcache::preparation_identity(None).unwrap_or_default();
    #[cfg(not(gpu_vulkan))]
    let device = String::new();
    #[cfg(gpu_vulkan)]
    let contract = super::pcache::presence_scope();
    #[cfg(not(gpu_vulkan))]
    let contract = String::new();
    format!("# programs built before play; {} r{}; {device}; native-index-v1 {contract}", rdna::SOURCE_HASH, super::compbench::PREPARATION_RULES)
}

fn record_line(id: u64, keys: &[Key]) -> String {
    let mut line = format!("{id:016x}");
    keys.iter().for_each(|(kind, k)| line.push_str(&format!(" {kind}{k:016x}")));
    line + " .\n"
}

pub(super) fn parse_record(text: &str, head: &str) -> Done {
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
        let text = match journal::read(&p) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(_) => return Done::new(),
        };
        let old_head = text.lines().next();
        let legacy = old_head == head.split_once("; native-index-v1 ").map(|(h,_)| h);
        let had = parse_record(&text, if legacy { old_head.unwrap_or(&head) } else { &head });
        // File receipts share this journal. A valid header with no whole-program row
        // must not erase pipelines completed by a draw, dispatch or interrupted set.
        if text.lines().next() != Some(head.as_str()) {
            // Native filenames alone do not identify a translator. An old translator's
            // unindexed files must not be adopted merely because their driver still matches.
            let strict = if legacy { "" } else { "# native receipts only\n" };
            let mut initial = format!("{head}\n{strict}");
            for (&id,keys) in &had { initial.push_str(&record_line(id,keys)); }
            let _ = std::fs::write(&p, initial);
        }
        had
    }))
}

pub(super) fn ensure_record() {
    with_done(|_| ());
}

pub(super) fn record_text() -> std::io::Result<String> {
    journal::read(&record_path().ok_or_else(|| std::io::Error::other("build journal unavailable"))?)
}

/// Actual native pipeline keys, once for the complete wanted-list comparison. None means
/// unavailable: callers retain ordinary store checks rather than treating it as an empty store.
pub(crate) fn pipeline_snapshot() -> Option<HashSet<(char, u64)>> {
    #[cfg(gpu_vulkan)]
    { super::pcache::presence_snapshot() }
    #[cfg(not(gpu_vulkan))]
    { None }
}

/// Existing compute translation keys can name either native push-descriptor mode.
pub(crate) fn compute_store_keys(key: u64) -> [u64; 2] {
    #[cfg(gpu_vulkan)]
    { super::exec::compute_store_keys(key) }
    #[cfg(not(gpu_vulkan))]
    { [key, key] }
}

/// One lookup of the native index for the complete caller list. Compute keys here are
/// translation keys, just as existing whole-program receipts record them.
pub(crate) fn prepared_many(keys: &[(char, u64)]) -> Vec<bool> {
    let native = pipeline_snapshot();
    keys.iter().map(|&(kind, key)| match &native {
        Some(s) if kind == 'c' => compute_store_keys(key).iter().any(|k| s.contains(&('c', *k))),
        Some(s) => kind == 'g' && s.contains(&(kind, key)),
        None if kind == 'c' => super::exec::compute_key_prepared(key),
        None => kind == 'g' && super::exec::gfx_key_prepared(key),
    }).collect()
}

pub(crate) fn present_many(ids: &[u64]) -> Vec<bool> {
    let entries = with_done(|d| ids.iter().map(|id| d.get(id).cloned()).collect::<Vec<_>>());
    let keys: Vec<_> = entries.iter().flatten().flatten().copied().collect();
    let present = prepared_many(&keys);
    let mut at = 0;
    entries.iter().map(|entry| match entry {
        None => false,
        Some(k) => { let yes = present[at..at+k.len()].iter().all(|p| *p); at += k.len(); yes },
    }).collect()
}

/// Per wanted variant, not only at the last variant of an object. The native receipt and
/// logical mapping are committed together, after the backing file exists and is compatible.
pub(crate) fn note_prepared(id: u64, key: (char, u64)) -> bool {
    ensure_record();
    let Some(path) = record_path() else { return false };
    #[cfg(gpu_vulkan)]
    let Some(mut rows) = super::pcache::prepared_receipt_rows(key) else { return false };
    #[cfg(not(gpu_vulkan))]
    let mut rows = {
        if !prepared_many(&[key])[0] { return false; }
        String::new()
    };
    rows.push_str(&record_line(id, &[key]));
    if append_record(&path, &rows, true).is_err() { return false; }
    with_done(|d| { d.insert(id, vec![key]); });
    true
}

fn note_done(id: u64, keys: Vec<Key>) {
    let line = record_line(id, &keys);
    with_done(|d| d.insert(id, keys));
    super::aside::later(move || {
        if let Some(p) = record_path() {
            let _ = append_record(&p, &line, false);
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
    use super::precompile::shared::reconcile::{self,Work};
    let mut wanted=Vec::new();
    let mut words=HashMap::new();let mut drawn=Vec::new();
    #[cfg(gpu_vulkan)]
    let mut wave_programs=Vec::new();
    for (addr,object) in super::precompile::take_objects() {
        let Ok((code,insts,hash))=super::shaders::program_copy(addr) else {continue};
        let code=Arc::new(code);
        #[cfg(gpu_vulkan)]
        if let Ok(fp)=dsconfig::shader_waves::program_fingerprint(&code){wave_programs.push(fp);}
        if super::precompile::shared::loading::active(){super::precompile::shared::loading::supplied(hash,code.clone());}
        let object=object.filter(|_|!super::precompile::graphics_program(addr,&insts));
        let Some((rsrc2,local,modifier))=object else {words.insert(hash,code.len());drawn.push((hash,addr));continue};
        if !super::precompile::created_matches(addr,rsrc2,local,modifier){continue;}
        let (specs,known)=wanted_builds(addr,&code,&insts,hash,rsrc2,local,modifier);
        for (n,spec) in specs.into_iter().enumerate() {
            let key=super::shaders::key_for_spec(hash,&spec);
            let id=reconcile::compute_id(key);
            let why=if known{Why::Recorded}else if super::precompile::shared::loading::has_list(){Why::BackgroundGuess}else if n==0{Why::Guess}else{Why::Second};
            let work=Ahead{words:code.len(),why,what:What::Build{hash,code:code.clone(),spec:Box::new(spec),id}};
            wanted.push(Work{id,pipeline:Some(('c',key)),value:work});
        }
    }
    for (index,id) in super::precompile::recipes_with(&drawn) {
        let(vs,ps)=super::precompile::recipe_codes(index);
        let size=|h|words.get(&h).copied().or_else(||super::precompile::shared::loading::known_words(h)).unwrap_or(0);
        let why=if super::precompile::shared::loading::is_secondary(index){Why::Second}else{Why::Recorded};
        wanted.push(Work{id,pipeline:None,value:Ahead{words:size(vs)+size(ps),why,what:What::Recipe{index,id}}});
    }
    #[cfg(gpu_vulkan)]
    super::wave_store::observe(wave_programs,wanted.iter().map(|w|(w.id,w.pipeline)).collect());
    let mut list=reconcile::missing(wanted);list.sort_by_key(Ahead::order);list
}

/// The archive uses the same logical/native completion record as preparation.
/// Direct compute keys also cover an already-present build without a logical row.
#[cfg(gpu_vulkan)]
pub(super) fn wave_keys(wanted:&[(u64,Option<Key>)])->Option<Vec<Key>> {
    with_done(|done| {
        let mut keys=HashSet::new();
        for (id,direct) in wanted {
            if let Some(key)=direct {keys.insert(*key);}
            else {keys.extend(done.get(id)?.iter().copied());}
        }
        Some(keys.into_iter().collect())
    })
}

/// Work is already expanded and reconciled, so the initial count is the exact
/// number of builds still missing. Each successful variant has its own receipt.
pub(crate) fn build(a:&Ahead,_further:impl FnOnce(Vec<Ahead>))->PreparationOutcome {
    use super::precompile::shared::guard;
    let id=match &a.what{What::Recipe{id,..}|What::Build{id,..}=>*id};
    guard::run_runtime(id,||match &a.what {
        What::Recipe{index,..}=>{
            let(outcome,key)=super::exec::with_ahead_key(||super::precompile::prepare_gfx_outcome(*index));
            if outcome.ready() {if let Some(key)=key {note_prepared(id,('g',key));}}
            outcome
        }
        What::Build{hash,code,spec,..}=>{
            let(outcome,key)=make(code,*hash,spec);
            if outcome.ready(){if let Some(key)=key{note_prepared(id,('c',key));}}
            outcome
        }
    },guard::completed).unwrap_or_else(|e|match e {
        guard::Error::Quarantined|guard::Error::Busy=>PreparationOutcome::Skipped,
        _=>PreparationOutcome::Failed,
    })
}

/// The builds a program needs, the likeliest first: those its dispatches were recorded with,
/// keyed as dispatches are now, else
/// what its object says (`shaders::object_builds`).
fn wanted_builds(addr: u64, code: &[u32], insts: &[rdna::Inst], hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> (Vec<Spec>,bool) {
    let mut specs = super::precompile::keyed_learned_specs(hash, code, modifier);
    let known=!specs.is_empty() || super::precompile::recorded(hash) || super::precompile::shared::loading::knows_compute(code);
    if !known {
        let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
        let plan = rdna::analysis::analyze_opts(insts, user_sgprs, 0, super::shaders::gpu_loads(hash), super::shaders::gpu_lengths());
        specs = super::shaders::object_builds(addr, insts, &plan, hash, rsrc2, local, modifier);
    }
    // (Multisampled storage images: no dispatch of such a program was seen, and their modules need a
    // capability of their own, `precompile::run`.)
    let ms = |s: &Spec| s.resources.iter().any(|r| matches!(r, ResSpec::Image { dim: ImageDim::D2Msaa | ImageDim::D2MsaaArray, .. }));
    let mut out: Vec<Spec> = Vec::new();
    for s in specs.into_iter().flat_map(super::shaders::variants_ahead).filter(|s| !ms(s)) {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    (limit_unlisted(out,known,super::precompile::shared::loading::has_list()),known)
}

fn limit_unlisted(mut specs:Vec<Spec>,known:bool,has_list:bool)->Vec<Spec> {
    if !known && has_list {specs.truncate(1);}
    specs
}

fn make(code: &[u32], hash: u64, spec: &Spec) -> (PreparationOutcome, Option<u64>) {
    let r = super::shaders::prepared_code(code, hash, spec.clone()).map(|p| p.key()).and_then(|key| Ok((key, super::compbench::prepare_compute(code, hash, spec)?.1)));
    match r {
        Ok((key, outcome)) => (outcome, Some(key)),
        Err(e) => {
            crate::info!("build before play: program {hash:#018x}: {e}");
            // (A card or a memory that failed says nothing about the program.)
            (PreparationOutcome::Failed,None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_holds_for_its_own_translator_and_driver() {
        let (a, b) = (0x0123_4567_89ab_cdefu64, 7u64);
        let text = format!("# head\n{}{}{:016x} 00000000000000", record_line(a, &[('c', 1), ('g', 2)]), record_line(b, &[]), 9);
        assert_eq!(parse_record(&text, "# head"), Done::from([(a, vec![('c', 1), ('g', 2)]), (b, vec![])]), "the cut line is no program");
        assert!(parse_record(&text, "# another driver").is_empty());
        assert!(parse_record("", "# head").is_empty());
    }

    #[test]
    fn recorded_builds_come_first_then_the_largest() {
        let a = |words, why| Ahead { words, why, what: What::Recipe { index: 0, id: 0 } };
        let mut list = [a(9, Why::Second), a(5, Why::Guess), a(1, Why::Recorded), a(7, Why::Guess), a(3, Why::Recorded)];
        list.sort_by_key(Ahead::order);
        assert_eq!(list.map(|a| a.words), [3, 1, 7, 5, 9]);
    }

    #[test]
    fn unlisted_programs_are_one_later_job_and_never_enlarge_the_pause() {
        let a=|why|Ahead{words:100,why,what:What::Recipe{index:0,id:0}};
        let jobs=(0..32).map(|_|a(Why::Recorded)).chain((0..3000).map(|_|a(Why::BackgroundGuess))).collect();
        let (paused,later)=super::super::buildfirst::split_inventory(jobs);
        assert_eq!((paused.len(),later.len()),(32,3000));
        assert!(paused.iter().all(|a|a.why==Why::Recorded));
        let (paused,_)=super::super::buildfirst::split_inventory(vec![a(Why::BackgroundGuess)]);
        assert!(paused.is_empty(),"a set of unlisted objects must not stop the clock");
        let variants=vec![Spec::compute([1,1,1]),Spec::compute([2,1,1])];
        assert_eq!(limit_unlisted(variants.clone(),false,true),[variants[0].clone()]);
        assert_eq!(limit_unlisted(variants.clone(),true,true),variants,"all and only known entries remain");
        assert_eq!(limit_unlisted(variants.clone(),false,false),variants,"games without lists retain full preparation");
    }

    #[test]
    fn build_identity_tracks_settings_and_not_list_positions() {
        use super::super::precompile::shared::reconcile::compute_id;
        assert_eq!(compute_id(71),compute_id(71));
        assert_ne!(compute_id(71),compute_id(72));
    }
}
