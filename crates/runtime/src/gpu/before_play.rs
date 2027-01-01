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
//! A program whose dispatches were recorded, here or in a list, is built as they were.
//! With a shipped list, unlisted programs stay on the ordinary first-use path.
//! Without one, the most likely object version keeps its single low-priority lane.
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
mod unfinished;
pub(crate) use unfinished::end as end_entries;
pub(crate) use unfinished::failed as failed_entries;
#[cfg(unix)]
pub(crate) use unfinished::asked_to_end as asked_to_end_entries;
pub(crate) use journal::{EntryState, entry_states, note_entry, attempt_append, attempt_rows};
pub(super) use journal::append as append_record;
pub(crate) use journal::SuccessBatch;

/// Programs of every stage handed over since `build_list` last took them, and how long ago the last
/// (None: none). Many may be built already: whether a set is worth a pause is `build_list`'s to say.
pub(crate) fn handed_over() -> (usize, Option<std::time::Duration>) {
    super::precompile::new_objects()
}

/// What speaks for a build, the surest first: the order to make them in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Why {
    /// Proven: the title's list names it, or a draw or dispatch is on record as having run it here.
    Recorded,
    /// Another form of one the list names, not known to have run: first in the background lane.
    Second,
    /// Made once without a record that it ran, or the most likely version of a program nothing is
    /// known of: never holds the title.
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
    /// Whether nothing proves that it is needed: never holds the title, made in the background lane.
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

/// Whether the record says exactly this of the entry already.
fn recorded(done: &Done, id: u64, key: Key) -> bool {
    done.get(&id).is_some_and(|had| *had == [key])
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

#[cfg(test)]
thread_local! { pub(crate) static SNAPSHOT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// Actual native pipeline keys, once for the complete wanted-list comparison. None means
/// unavailable: callers retain ordinary store checks rather than treating it as an empty store.
pub(crate) fn pipeline_snapshot() -> Option<HashSet<(char, u64)>> {
    #[cfg(test)]
    SNAPSHOT_CALLS.with(|c| c.set(c.get() + 1));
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
    prepared_in(keys, native.as_ref())
}

/// Resolve against the caller's one current snapshot, retaining ordinary native checks
/// when an index is unavailable. An unavailable index is never an empty store.
pub(crate) fn prepared_in(keys: &[(char, u64)], native: Option<&HashSet<(char, u64)>>) -> Vec<bool> {
    keys.iter().map(|&(kind, key)| match native {
        Some(s) if kind == 'c' => compute_store_keys(key).iter().any(|k| s.contains(&('c', *k))),
        Some(s) => kind == 'g' && s.contains(&(kind, key)),
        None if kind == 'c' => super::exec::compute_key_prepared(key),
        None => kind == 'g' && super::exec::gfx_key_prepared(key),
    }).collect()
}

pub(crate) fn present_many(ids: &[u64]) -> Vec<bool> {
    let native = pipeline_snapshot();
    present_many_in(ids, native.as_ref())
}

/// Logical receipts and direct pipeline keys must see the same store snapshot.
pub(crate) fn present_many_in(ids: &[u64], native: Option<&HashSet<(char, u64)>>) -> Vec<bool> {
    let entries = with_done(|d| ids.iter().map(|id| d.get(id).cloned()).collect::<Vec<_>>());
    let keys: Vec<_> = entries.iter().flatten().flatten().copied().collect();
    let present = prepared_in(&keys, native);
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
    // Recorded so before: every start prepares the whole list again, and a row forced to the drive
    // writes ~100 KiB on btrfs. (Its receipts, should they have changed, are appended without.)
    let already=!super::precompile::shared::guard::force_all()&&with_done(|d|recorded(d,id,key));
    #[cfg(gpu_vulkan)]
    let checking=super::pcache::checking_binaries();
    #[cfg(not(gpu_vulkan))]
    let checking=false;
    if already&&!checking{return true;}
    if !already {rows.push_str(&record_line(id, &[key]));}
    if journal::append_success(&path, &rows).is_err() { return false; }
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

/// The inventory of a set of programs handed over: what they still need built, found by several
/// threads (`help`) and taken in pieces while they look (`take_missing`), so that the pause begins
/// with the first missing build. (Until 2026-12-30 one thread listed the whole set first: 85 to 115 s
/// for GTA VI's 18,881 programs, in which the title ran on and waited for listed shaders one at a time.)
pub(crate) struct Inventory {
    objects: Vec<(u64, Option<(u32, [u32; 3], u32)>)>,
    next: AtomicUsize,
    helpers: AtomicUsize,
    found: Mutex<Vec<super::precompile::shared::reconcile::Work<Ahead>>>,
    /// Builds found so far: a program at two addresses, or a pair seen from both its programs, once.
    seen: Mutex<HashSet<u64>>,
    /// The sizes of the vertex and pixel programs met.
    words: Mutex<HashMap<u64, usize>>,
    /// Compute programs the title's list does not name (address, code hash): not analysed here.
    unlisted: Mutex<Vec<(u64, u64)>>,
}

impl Inventory {
    /// The programs handed over since the last inventory, and for how many threads: one for every 16
    /// programs begun, at most `most`.
    pub(crate) fn of_new(most: usize) -> (Self, usize) {
        let objects = super::precompile::take_objects();
        let helpers = objects.len().div_ceil(16).clamp(1, most);
        (Self::new(objects, helpers), helpers)
    }

    pub(crate) fn new(objects: Vec<(u64, Option<(u32, [u32; 3], u32)>)>, helpers: usize) -> Self {
        Self {
            objects,
            next: AtomicUsize::new(0),
            helpers: AtomicUsize::new(helpers),
            found: Mutex::default(),
            seen: Mutex::default(),
            words: Mutex::default(),
            unlisted: Mutex::default(),
        }
    }

    pub(crate) fn objects(&self) -> usize {
        self.objects.len()
    }

    /// Whether every helper is through: what `take_missing` gives after this is the rest.
    pub(crate) fn finished(&self) -> bool {
        self.helpers.load(Ordering::Acquire) == 0
    }

    /// A helper that could not start: the others do its share, or this thread if it was the last and
    /// none is left.
    pub(crate) fn without_helper(&self, last: bool) {
        if last && self.helpers.load(Ordering::Acquire) == 1 && self.next.load(Ordering::Relaxed) < self.objects.len() {
            self.help();
        } else {
            self.helpers.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// One helper's share, to the end of the set. Reads every program once: not for a thread the
    /// title waits on.
    pub(crate) fn help(&self) {
        struct Gone<'a>(&'a AtomicUsize);
        impl Drop for Gone<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _gone = Gone(&self.helpers);
        while !super::shutting_down() {
            let Some(&(addr, object)) = self.objects.get(self.next.fetch_add(1, Ordering::Relaxed)) else { return };
            let Ok((code, insts, hash)) = super::shaders::program_copy(addr) else { continue };
            let object = object.filter(|_| !super::precompile::graphics_program(addr, &insts));
            if let Some((rsrc2, local, modifier)) = object {
                if !super::precompile::created_matches(addr, rsrc2, local, modifier) {
                    continue;
                }
            }
            self.look_at(addr, Arc::new(code), &insts, hash, object);
        }
    }

    /// Notes what one program needs built.
    pub(crate) fn look_at(&self, addr: u64, code: Arc<Vec<u32>>, insts: &[rdna::Inst], hash: u64, object: Option<(u32, [u32; 3], u32)>) {
        use super::precompile::shared::{loading, reconcile};
        if loading::active() {
            loading::supplied(hash, code.clone());
        }
        let mut found = Vec::new();
        if let Some((rsrc2, local, modifier)) = object {
            // (A program neither the list nor a session names is a guess for the time after the pause:
            // its analysis waits until then too.)
            if !super::precompile::recorded(hash) && !loading::knows_compute(&code) {
                self.unlisted.lock().push((addr, hash));
                return;
            }
            found = compute_work(addr, &code, insts, hash, rsrc2, local, modifier);
        } else {
            self.words.lock().insert(hash, code.len());
            // (Each program is entered before its pairs are looked up: of two helpers with the two
            // programs of a pair, the later finds it.)
            for (index, id) in super::precompile::recipes_with(&[(hash, addr)]) {
                let proven = loading::is_listed(index) || super::precompile::recipe_used(index);
                let (vs, ps) = super::precompile::recipe_codes(index);
                let words = self.words.lock();
                let size = |h| words.get(&h).copied().or_else(|| loading::known_words(h)).unwrap_or(0);
                let why = match proven {
                    false => Why::BackgroundGuess,
                    // (One of the list's other forms that ran here is proven by that.)
                    true if loading::is_secondary(index) && !super::precompile::recipe_used(index) => Why::Second,
                    true => Why::Recorded,
                };
                if super::precompile::shared::loading::has_list() && why!=Why::Recorded {continue;}
                found.push(reconcile::Work { id, pipeline: None, value: Ahead { words: size(vs) + size(ps), why, what: What::Recipe { index, id } } });
            }
        }
        if !found.is_empty() {
            let mut seen = self.seen.lock();
            found.retain(|w| seen.insert(w.id));
            self.found.lock().extend(found);
        }
    }

    /// Whether anything was found since `take_missing`.
    pub(crate) fn has_found(&self) -> bool {
        !self.found.lock().is_empty()
    }

    /// What was found since the last call and is in no store, in the order to build it
    /// (`Ahead::order`).
    pub(crate) fn take_missing(&self) -> Vec<Ahead> {
        let found = std::mem::take(&mut *self.found.lock());
        let direct = super::buildfirst::held() && super::tune::pause_direct();
        let mut list = super::precompile::shared::reconcile::plan_for(direct, found, |w| revalidate(&w.value)).missing;
        list.sort_by_key(Ahead::order);
        list
    }

    #[cfg(test)]
    pub(crate) fn found_ids(&self) -> std::collections::BTreeSet<u64> {
        self.seen.lock().iter().copied().collect()
    }

    pub(crate) fn take_unlisted(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut *self.unlisted.lock())
    }
}

/// The builds of a compute program as work to compare with the stores.
fn compute_work(addr: u64, code: &Arc<Vec<u32>>, insts: &[rdna::Inst], hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> Vec<super::precompile::shared::reconcile::Work<Ahead>> {
    use super::precompile::shared::{loading, reconcile};
    let specs = wanted_builds(addr, code, insts, hash, rsrc2, local, modifier);
    let work = |(spec, proven): (Spec, bool)| {
        let key = super::shaders::key_for_spec(hash, &spec);
        let id = reconcile::compute_id(key);
        let why = if proven { Why::Recorded } else { Why::BackgroundGuess };
        reconcile::Work { id, pipeline: Some(('c', key)), value: Ahead { words: code.len(), why, what: What::Build { hash, code: code.clone(), spec: Box::new(spec), id } } }
    };
    specs.into_iter().map(work).collect()
}

pub(crate) fn guess_work(addr: u64, hash: u64) -> Vec<super::precompile::shared::reconcile::Work<Ahead>> {
    let Some((rsrc2, local, modifier)) = super::precompile::object_of(addr) else { return Vec::new() };
    let Ok((code, insts, now)) = super::shaders::program_copy(addr) else { return Vec::new() };
    if now != hash {
        return Vec::new();
    }
    compute_work(addr, &Arc::new(code), &insts, hash, rsrc2, local, modifier)
}

/// Rehydrate only a finished binary using the current translation and create-info.
fn revalidate(a:&Ahead)->bool {
    // Secondary and speculative variants remain background work; inspecting
    // them must not lengthen the proven set's pause.
    if a.why!=Why::Recorded{return false;}
    #[cfg(gpu_vulkan)]
    { super::pcache::check_binaries(|| {
        let id=match &a.what{What::Recipe{id,..}|What::Build{id,..}=>*id};
        let (outcome,key)=match &a.what {
            What::Recipe{index,..}=>{
                let (o,k)=super::exec::with_ahead_key(||super::precompile::prepare_gfx_outcome(*index));
                (o,k.map(|k|('g',k)))
            },
            What::Build{hash,code,spec,..}=>{
                let Ok(input)=super::shaders::prepared_code(code,*hash,(**spec).clone()) else{return false};
                let key=input.key();
                match super::compbench::prepare_compute(code,*hash,spec) {
                    Ok((_,o))=>(o,Some(('c',key))), Err(_)=>return false,
                }
            }
        };
        outcome.ready()&&key.is_some_and(|k|note_prepared(id,k))
    }) }
    #[cfg(not(gpu_vulkan))]
    { let _=a;false }
}

/// Work is already expanded and reconciled, so the initial count is the exact
/// number of builds still missing. Each successful variant has its own receipt.
pub(crate) fn build(a:&Ahead,_further:impl FnOnce(Vec<Ahead>))->PreparationOutcome {
    use super::precompile::shared::guard;
    if super::precompile::shared::loading::has_list() && a.is_guess() {return PreparationOutcome::Skipped;}
    if super::admission::pressure() { return PreparationOutcome::Skipped; }
    let id=match &a.what{What::Recipe{id,..}|What::Build{id,..}=>*id};
    guard::run_runtime(id,||super::admission::preparing(a.is_guess(), ||match &a.what {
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
    }),guard::completed).unwrap_or_else(|e|match e {
        guard::Error::Quarantined|guard::Error::Busy=>PreparationOutcome::Skipped,
        _=>PreparationOutcome::Failed,
    })
}

/// The builds a program needs, the likeliest first, each with whether it is proven
/// (`precompile::keyed_specs`): those its dispatches were recorded with, keyed as dispatches are now.
fn wanted_builds(addr: u64, code: &[u32], insts: &[rdna::Inst], hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> Vec<(Spec, bool)> {
    if !super::precompile::shared::loading::has_list() {return wanted_without_list(addr,code,insts,hash,rsrc2,local,modifier);}

    let specs=super::precompile::keyed_specs(hash,code,modifier);
    // The complete version is witnessed by a use or a shared-list row. An unknown
    // program stays on the ordinary first-use path, with no guessed native build.
    let _=(addr,insts,rsrc2,local);
    merged(specs.into_iter().filter(|(_,proven)|*proven))
}

fn wanted_without_list(addr: u64, code: &[u32], insts: &[rdna::Inst], hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> Vec<(Spec, bool)> {
    let mut specs = super::precompile::keyed_specs(hash, code, modifier);
    let known = !specs.is_empty() || super::precompile::recorded(hash) || super::precompile::shared::loading::knows_compute(code);
    if !known {
        let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
        let plan = rdna::analysis::analyze_opts(insts, user_sgprs, 0, super::shaders::gpu_loads(hash), super::shaders::gpu_lengths());
        specs = super::shaders::object_builds(addr, insts, &plan, hash, rsrc2, local, modifier).into_iter().map(|s| (s, false)).collect();
    }
    // (Multisampled storage images: no dispatch of such a program was seen, and their modules need a
    // capability of their own, `precompile::run`.)
    let ms = |s: &Spec| s.resources.iter().any(|r| matches!(r, ResSpec::Image { dim: ImageDim::D2Msaa | ImageDim::D2MsaaArray, .. }));
    let out = merged(specs.into_iter().flat_map(|(s, p)| super::shaders::variants_ahead(s).into_iter().map(move |s| (s, p))).filter(|(s, _)| !ms(s)));
    limit_unknown(out, known)
}

fn limit_unknown(mut specs: Vec<(Spec, bool)>, known: bool) -> Vec<(Spec, bool)> {
    if !known {
        specs.truncate(1);
    }
    specs
}

/// Each once, proven if one of the same is.
fn merged(specs: impl Iterator<Item = (Spec, bool)>) -> Vec<(Spec, bool)> {
    let mut out: Vec<(Spec, bool)> = Vec::new();
    for (s, proven) in specs {
        match out.iter_mut().find(|(o, _)| *o == s) {
            Some(o) => o.1 |= proven,
            None => out.push((s, proven)),
        }
    }
    out
}

fn make(code: &[u32], hash: u64, spec: &Spec) -> (PreparationOutcome, Option<u64>) {
    let r = super::shaders::prepared_code(code, hash, spec.clone()).map(|p| p.key()).and_then(|key| Ok((key, super::compbench::prepare_compute(code, hash, spec)?.1)));
    match r {
        Ok((key, outcome)) => (outcome, Some(key)),
        Err(e) => {
            crate::info!("build before play: program {hash:#018x}: {e}");
            // (A card or a memory that failed says nothing about the program.)
            (if e.contains(super::admission::DEFERRED) { PreparationOutcome::Skipped } else { PreparationOutcome::Failed },None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the very same row is left out: another pipeline, kind or a whole program's list is written.
    #[test]
    fn what_the_record_says_already_is_not_written_again() {
        let done = parse_record(&format!("head\n{}{}", record_line(7, &[('g', 1)]), record_line(8, &[('c', 1), ('c', 2)])), "head");
        assert!(recorded(&done, 7, ('g', 1)));
        for (id, key) in [(7, ('g', 2)), (7, ('c', 1)), (8, ('c', 1)), (9, ('g', 1))] {
            assert!(!recorded(&done, id, key), "{id} {key:?}");
        }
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
    fn recorded_builds_come_first_then_the_largest() {
        let a = |words, why| Ahead { words, why, what: What::Recipe { index: 0, id: 0 } };
        let mut list = [a(9, Why::BackgroundGuess), a(5, Why::Second), a(1, Why::Recorded), a(7, Why::Second), a(3, Why::Recorded)];
        list.sort_by_key(Ahead::order);
        assert_eq!(list.map(|a| a.words), [3, 1, 7, 5, 9]);
    }

    #[test]
    fn unlisted_programs_are_not_background_jobs_or_pause_work() {
        let a=|why|Ahead{words:100,why,what:What::Recipe{index:0,id:0}};
        let mut jobs=(0..32).map(|_|a(Why::Recorded)).chain((0..3000).map(|_|a(Why::BackgroundGuess))).chain((0..9).map(|_|a(Why::Second))).collect::<Vec<_>>();
        jobs.sort_by_key(Ahead::order);
        let (paused,later)=super::super::buildfirst::split_inventory_for(jobs,true);
        assert_eq!((paused.len(),later.len()),(32,0));
        assert!(later.is_empty(),"neither guessed programs nor unused sibling formats are built");
        assert!(paused.iter().all(|a|a.why==Why::Recorded));
        let (paused,_)=super::super::buildfirst::split_inventory_for(vec![a(Why::BackgroundGuess)],true);
        assert!(paused.is_empty(),"a set of unlisted objects must not stop the clock");
        let variants=vec![Spec::compute([1,1,1]),Spec::compute([2,1,1])];
        // The proof goes with the version, not with its program.
        let mixed=merged([(variants[0].clone(),false),(variants[1].clone(),false),(variants[0].clone(),true)].into_iter());
        assert_eq!(mixed,[(variants[0].clone(),true),(variants[1].clone(),false)]);
    }

    #[test]
    fn first_object_guess_depends_on_the_titles_list_in_a_fresh_process() {
        const TEST:&str="gpu::before_play::tests::first_object_guess_depends_on_the_titles_list_in_a_fresh_process";
        const CHILD:&str="PRISM_LIST_POLICY_CHILD";
        let Ok(mode)=std::env::var(CHILD) else {
            for mode in ["listed","unlisted"] {
                let status=std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact",TEST,"--nocapture","--test-threads=1"])
                    .env(CHILD,mode).env_remove("DS_SHADER_RECIPES").status().unwrap();
                assert!(status.success(),"list policy failed in {mode} title");
            }
            return;
        };
        let listed=mode=="listed";
        let loading=&super::super::precompile::shared::loading::configure;
        loading(if listed {"PPSA26344"} else {"NO-SHIPPED-LIST"},"02.002.000");
        assert_eq!(super::super::precompile::shared::loading::has_list(),listed);
        let code=[0xBF80_0042,0xBF81_0000];
        let hash=super::super::shaders::hash_words(&code);
        let insts=rdna::decode_program(&code).unwrap();
        let builds=wanted_builds(0,&code,&insts,hash,16,[32,1,1],0);
        if listed {
            assert!(builds.is_empty(),"an unknown object cannot broaden a shipped list");
        } else {
            let plan=rdna::analysis::analyze_opts(&insts,8,0,super::super::shaders::gpu_loads(hash),super::super::shaders::gpu_lengths());
            let first=super::super::shaders::object_builds(0,&insts,&plan,hash,16,[32,1,1],0)
                .into_iter().flat_map(super::super::shaders::variants_ahead).next().unwrap();
            assert_eq!(builds,[(first,false)],"a new unlisted title keeps exactly the first object version");
        }
    }

    #[test]
    fn no_list_keeps_guesses_in_the_later_lane_and_never_in_the_pause() {
        let a=|why|Ahead{words:100,why,what:What::Recipe{index:0,id:0}};
        let (paused,later)=super::super::buildfirst::split_inventory_for(
            vec![a(Why::Recorded),a(Why::BackgroundGuess),a(Why::Second)],false);
        assert_eq!(paused.len(),1);
        assert_eq!(later.len(),2);
        assert!(paused.iter().all(|a|!a.is_guess()));
        assert!(later.iter().all(Ahead::is_guess));
        let versions=vec![(Spec::compute([1,1,1]),false),(Spec::compute([2,1,1]),false)];
        assert_eq!(limit_unknown(versions.clone(),false),versions[..1]);
        assert_eq!(limit_unknown(versions.clone(),true),versions);
    }

    #[test]
    fn build_identity_tracks_settings_and_not_list_positions() {
        use super::super::precompile::shared::reconcile::compute_id;
        assert_eq!(compute_id(71),compute_id(71));
        assert_ne!(compute_id(71),compute_id(72));
    }
    #[cfg(all(target_os="linux",gpu_vulkan))]
    #[test]
    #[ignore="two fresh-process phases, synthetic output and native source/replay counters; exclusive GPU turn"]
    fn current_translation_reuses_equal_binaries_and_builds_changed_ones() {
        use super::super::{shaders,trcache,pcache,hal,exec};
        use rdna::conformance as c;
        let root=std::path::PathBuf::from(std::env::var_os("PRISM_REUSE_CARD_ROOT").expect("owned fixture root"));
        let phase=std::env::var("PRISM_REUSE_CARD_PHASE").unwrap();
        std::fs::create_dir_all(&root).unwrap();
        crate::mem::reserve_guest_range().unwrap();assert!(crate::sections::on());
        super::super::precompile::set_store(root.join("shader-specs.txt"));
        pcache::set_dir(root.join("pipelines"));trcache::set_dir(root.join("translations"));
        hal::init().unwrap();super::super::fixedva::init();assert!(super::super::tune::set("par",0));
        super::super::compile::preparing_only();
        assert!(pcache::reuse_report()["binary_mode"].as_bool().unwrap(),"oracle requires explicit pipeline binaries");
        let cases:Vec<_>=[(248,0),(249,0),(250,0),(249,1)].into_iter().map(|(b,o)|c::relative_mixed_case(false,b,3,1,o)).collect();
        let expected=|case:&c::Case|case.expect.iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>();
        let stage=|case:&c::Case| {
            let copy=|words:&[u32]|{
                let at=super::super::rundispatch::guest(4*words.len() as u64,"shader cache oracle").unwrap();
                unsafe{std::ptr::copy_nonoverlapping(words.as_ptr(),platform::guestspace::host(at) as *mut u32,words.len());}
                at
            };
            let code=copy(&case.code);let input=copy(&case.input);let output=copy(&vec![c::UNWRITTEN;case.expect.len()]);
            let mut cp=super::super::cp::Cp::new("shader cache oracle",false);
            cp.regs.sh[0x207..0x20a].copy_from_slice(&[case.threads(),1,1]);
            cp.regs.sh[0x20c..0x20e].copy_from_slice(&[(code>>8) as u32,(code>>40) as u32]);
            cp.regs.sh[0x212..0x214].copy_from_slice(&[super::super::rundispatch::RSRC1_TITLE,case.rsrc2()]);
            cp.regs.sh[0x240..0x248].copy_from_slice(&case.user_data(input,output));
            shaders::prepare_compute(&cp,case.wave64).unwrap().tr.clone()
        };
        let manifest=root.join("oracle.json");
        if phase=="write" {
            let mut rows=Vec::new();
            for case in &cases {
                assert_eq!(super::super::relative_register_tests::execute(case),expected(case));
                let tr=stage(case);let (plan,spec)=shaders::kept_key(&tr);
                let hash=shaders::hash_words(&case.code);
                assert_eq!(shaders::prepared_code(&case.code,hash,tr.spec.clone()).unwrap().key(),tr.key);
                let native=exec::compute_store_keys(tr.key).into_iter().map(|k|root.join(format!("pipelines/binaries/c{k:016x}.pb"))).find(|p|p.exists()).expect("dispatch and saved spec use the same native key");
                rows.push(serde_json::json!({"hash":hash,"key":tr.key,"plan":plan,"spec_hash":spec,"spec":tr.spec.to_words(),"native":native.file_name().unwrap().to_str().unwrap()}));
            }
            trcache::flush();super::super::aside::flush_at_end();
            let donor=trcache::load(rows[1]["plan"].as_u64().unwrap(),rows[1]["spec_hash"].as_u64().unwrap()).unwrap();
            // A changed old translation, plus a second entry with correct old translation
            // but another program's valid native payload under its filename.
            trcache::store_prebuilt(rows[2]["plan"].as_u64().unwrap(),rows[2]["spec_hash"].as_u64().unwrap(),&donor).unwrap();
            let binaries=root.join("pipelines/binaries");
            for i in [2,3] {std::fs::copy(binaries.join(rows[1]["native"].as_str().unwrap()),binaries.join(rows[i]["native"].as_str().unwrap())).unwrap();}
            let current=root.join("translations").join(rdna::SOURCE_HASH);
            let prior=root.join("translations/previous-output-oracle");std::fs::create_dir_all(&prior).unwrap();
            for e in std::fs::read_dir(&current).unwrap().flatten(){if e.path().extension().is_some_and(|x|x=="tr"){std::fs::rename(e.path(),prior.join(e.file_name())).unwrap();}}
            // Preserve auxiliary hole observations: only the translation epoch is simulated.
            let head=record_head();std::fs::write(root.join("built-ahead.txt"),format!("# older translation epoch\n{head}\n")).unwrap();
            std::fs::write(&manifest,serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
            eprintln!("REUSE_CARD_WRITE four native programs; changed and mixed entries staged");return;
        }
        let rows:Vec<serde_json::Value>=serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        let wanted=|| {
            let list=Inventory::new(Vec::new(),1);
            for i in [0,2,3] {
                let row=&rows[i];let hash=row["hash"].as_u64().unwrap();
                let spec=Spec::from_words(row["spec"].as_str().unwrap()).unwrap();
                let input=shaders::prepared_code(&cases[i].code,hash,spec.clone()).unwrap();
                let key=input.key();assert_eq!(key,row["key"].as_u64().unwrap(),"fixture key must remain stable");
                let id=super::super::precompile::shared::reconcile::compute_id(key);
                list.found.lock().push(super::super::precompile::shared::reconcile::Work{id,pipeline:Some(('c',key)),value:Ahead{words:cases[i].code.len(),why:Why::Recorded,what:What::Build{hash,code:Arc::new(cases[i].code.clone()),spec:Box::new(spec),id}}});
            }
            list.take_missing()
        };
        if phase=="check" {
            let before=pcache::reuse_report()["source_create_calls"].as_u64().unwrap();
            let missing=wanted();assert_eq!(missing.len(),2,"equal native reused; changed and mixed stay missing");
            assert_eq!(pcache::reuse_report()["source_create_calls"].as_u64().unwrap(),before,"inspection cannot compile");
            // Warm only the driver's internal cache. Preparation must still publish
            // the matching explicit variant, rather than certify its wrong base file.
            for a in &missing {
                if let What::Build{hash,code,spec,..}=&a.what {
                    let input=shaders::prepared_code(code,*hash,(**spec).clone()).unwrap();
                    let tr=shaders::translate_code_prepared(input).unwrap();
                    exec::bench_compute_pipeline(&tr).unwrap();
                }
            }
            for a in &missing {assert!(build(a,|_|{}).ready());}
            assert_eq!(pcache::reuse_report()["source_create_calls"].as_u64().unwrap()-before,2,"changed programs are built before first use");
            for i in [0,2,3] {assert_eq!(super::super::relative_register_tests::execute(&cases[i]),expected(&cases[i]),"every output byte of case {i}");}
            assert_eq!(pcache::reuse_report()["source_create_calls"].as_u64().unwrap()-before,2,"first use does not compile late");
            assert!(wanted().is_empty());
            let row=&rows[3];let base=root.join("pipelines/binaries").join(row["native"].as_str().unwrap());
            let old=std::fs::read(&base).unwrap();let global=u32::from_le_bytes(old[8..12].try_into().unwrap()) as usize;
            let old_fp=u64::from_le_bytes(old[12+global..20+global].try_into().unwrap());
            let native=rows[3]["native"].as_str().unwrap();let key=u64::from_str_radix(&native[1..17],16).unwrap();
            let variants:Vec<_>=std::fs::read_dir(root.join("pipelines/binaries")).unwrap().flatten().filter(|e|e.file_name().to_string_lossy()!=native&&e.file_name().to_string_lossy().starts_with(&format!("c{key:016x}."))&&e.path().extension().is_some_and(|x|x=="pb")).collect();
            assert!(!variants.is_empty(),"correct variant lives beside the wrong base");
            for e in variants {std::fs::remove_file(e.path()).unwrap();}
            assert_eq!(std::fs::read(&base).unwrap(),old,"wrong base must not be rewritten under a new fingerprint");
            assert_eq!(wanted().len(),1,"deleting the matching variant cannot expose its wrong base as ready");
            eprintln!("REUSE_CARD_PASS equal=1 changed=1 mixed=1 source_before_first_use=2 late_source=0 outputs=all_bytes old_base_fp={old_fp:016x} deletion_missing=1");
        } else {panic!("unknown phase {phase}");}
        super::super::aside::flush_at_end();trcache::flush();
    }

}
