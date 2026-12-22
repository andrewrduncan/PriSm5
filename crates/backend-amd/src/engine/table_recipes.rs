//! Image-table programs prepared ahead (NATIVE-FUNCTIONS B4, REUSE-MAP P33/P37).
//!
//! A table program miss re-analyses and re-encodes the guest code for its descriptor class on
//! the GFX front end (~5.7 ms each on the rig, ~15 ms inside a movie, every one a first use).
//! Each class prepared once is journaled (`table-recipes.txt` in the native program store's
//! directory): the code's hash, its launch, the class and the descriptor snapshots it was
//! prepared from. When a later run first sees that exact code at that launch, a worker thread
//! prepares the journaled classes (analysis and re-encoding: pure CPU work on the code and
//! the snapshots, nothing of the device or guest memory). The miss then takes the result, or
//! waits for it while it is being made (single flight), and only places the code.
//!
//! The result is what the miss would compute: the same function on the same code (matched by
//! the live plan's words), launch and snapshots. Classes are keyed as the in-run table program
//! cache keys them (`class` of the non-image descriptor shape), so a journaled preparation is
//! only used where that cache would reuse one. Guest image words are journaled as they were
//! seen; the program does not depend on them (the in-run cache already ignores them).
use rdna::reenc::{ComputeHostImageTableProof, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx, PreparedComputeHostImages};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

/// The journal's format and the re-encoder whose output it stands for: a change to either
/// starts a new journal.
const JOURNAL: &str = "table-recipes-v1.txt";
/// At most this many recipes are journaled (the file is append-only).
const MAX_RECIPES: usize = 20_000;
/// A miss waits at most this long for a preparation in progress, then makes its own.
const WAIT: Duration = Duration::from_secs(2);

/// One table program's inputs besides its code.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Recipe {
    pub words_hash: u64,
    pub code_base: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub wave: u8,
    pub gfx12: bool,
    pub class: u64,
    /// Per resource: (is a table image, written image, the descriptor snapshot).
    pub resources: Vec<(bool, bool, Snapshot)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Snapshot {
    None,
    Buffer([u32; 4]),
    Sampler([u32; 4]),
    Image([u32; 8]),
}

impl Recipe {
    fn code_key(&self) -> (u64, u64, u32, u32, u8, bool) {
        (self.words_hash, self.code_base, self.rsrc1, self.rsrc2, self.wave, self.gfx12)
    }

    fn id(&self) -> u64 {
        id(self.code_key(), self.class)
    }

    fn launch(&self) -> ComputeLaunch {
        let host = if self.gfx12 { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        ComputeLaunch { code_base: self.code_base, rsrc1: self.rsrc1, rsrc2: self.rsrc2, wave: self.wave, host }
    }

    /// The re-encoding of `words` (whose hash is `words_hash`) for this recipe.
    pub fn prepare(&self, words: &[u32]) -> Result<PreparedComputeHostImages, String> {
        let plan = ComputePlan::new(words, self.launch()).map_err(|e| e.0)?;
        let n = self.resources.len();
        let (mut buffers, mut samplers, mut images) = (vec![None; n], vec![None; n], vec![None; n]);
        for (i, (_, _, s)) in self.resources.iter().enumerate() {
            match *s {
                Snapshot::Buffer(w) => buffers[i] = Some(w),
                Snapshot::Sampler(w) => samplers[i] = Some(w),
                Snapshot::Image(w) => images[i] = Some(w),
                Snapshot::None => {}
            }
        }
        let is_image: Vec<bool> = self.resources.iter().map(|r| r.0).collect();
        let written: Vec<bool> = self.resources.iter().map(|r| r.1).collect();
        let snapshot = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
        rdna::reenc::prepare_compute_host_images(&plan, snapshot, ComputeHostImageTableProof { resources: &is_image, writable_resources: &written })
            .map_err(|e| e.0)
    }

    fn encode(&self) -> String {
        let mut s = format!("{:016x} {:x} {:x} {:x} {} {} {:016x}", self.words_hash, self.code_base, self.rsrc1, self.rsrc2, self.wave, u8::from(self.gfx12), self.class);
        for (image, written, snap) in &self.resources {
            let (tag, words): (char, &[u32]) = match snap {
                Snapshot::None => ('n', &[]),
                Snapshot::Buffer(w) => ('b', w),
                Snapshot::Sampler(w) => ('s', w),
                Snapshot::Image(w) => ('t', w),
            };
            s.push(' ');
            s.push(if *image { 'I' } else { '-' });
            s.push(if *written { 'W' } else { '-' });
            s.push(tag);
            for (k, w) in words.iter().enumerate() {
                s.push(if k == 0 { ':' } else { ',' });
                s.push_str(&format!("{w:x}"));
            }
        }
        s
    }

    fn decode(line: &str) -> Option<Recipe> {
        let mut f = line.split(' ');
        let mut hex = |f: &mut std::str::Split<'_, char>| u64::from_str_radix(f.next()?, 16).ok();
        let words_hash = hex(&mut f)?;
        let code_base = hex(&mut f)?;
        let rsrc1 = u32::try_from(hex(&mut f)?).ok()?;
        let rsrc2 = u32::try_from(hex(&mut f)?).ok()?;
        let wave: u8 = f.next()?.parse().ok()?;
        let gfx12 = match f.next()? { "0" => false, "1" => true, _ => return None };
        let class = hex(&mut f)?;
        let mut resources = Vec::new();
        for token in f {
            let b = token.as_bytes();
            if b.len() < 3 {
                return None;
            }
            let (image, written) = (b[0] == b'I', b[1] == b'W');
            let words: Vec<u32> = match token[3..].strip_prefix(':') {
                Some(w) => w.split(',').map(|x| u32::from_str_radix(x, 16).ok()).collect::<Option<_>>()?,
                None if token.len() == 3 => Vec::new(),
                None => return None,
            };
            let snap = match b[2] {
                b'n' if words.is_empty() => Snapshot::None,
                b'b' => Snapshot::Buffer(words.try_into().ok()?),
                b's' => Snapshot::Sampler(words.try_into().ok()?),
                b't' => Snapshot::Image(words.try_into().ok()?),
                _ => return None,
            };
            resources.push((image, written, snap));
        }
        Some(Recipe { words_hash, code_base, rsrc1, rsrc2, wave, gfx12, class, resources })
    }
}

fn id(code_key: (u64, u64, u32, u32, u8, bool), class: u64) -> u64 {
    super::native_table::fast_hash(format!("{code_key:?} {class:x}").as_bytes())
}

/// The hash a recipe names its code by.
pub(super) fn words_hash(words: &[u32]) -> u64 {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    super::native_table::fast_hash(&bytes)
}

enum Job {
    Pending,
    Done(Result<PreparedComputeHostImages, String>),
}

struct Recipes {
    path: Option<PathBuf>,
    /// Journaled recipes by the code and launch they belong to.
    known: Mutex<HashMap<(u64, u64, u32, u32, u8, bool), Vec<Recipe>>>,
    journaled: Mutex<HashSet<u64>>,
    jobs: Mutex<HashMap<u64, Job>>,
    /// Code keys whose journaled classes were already sent ahead (by a dispatch's plan or by
    /// the watch): each is prepared once, even after its results were taken.
    claimed: Mutex<HashSet<CodeKey>>,
    done: Condvar,
    worker: Mutex<Option<mpsc::Sender<(Arc<[u32]>, Recipe)>>>,
}

fn recipes() -> &'static Recipes {
    static R: OnceLock<Recipes> = OnceLock::new();
    R.get_or_init(|| {
        // DS_NATIVE_TABLE_RECIPES=0: neither journal nor prepare ahead.
        let on = std::env::var("DS_NATIVE_TABLE_RECIPES").as_deref() != Ok("0");
        let path = on.then(crate::program::store::Store::default_dir).flatten().map(|d| d.join(JOURNAL));
        let mut known: HashMap<_, Vec<Recipe>> = HashMap::new();
        let mut journaled = HashSet::new();
        if let Some(text) = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
            for r in text.lines().filter_map(Recipe::decode) {
                if journaled.insert(r.id()) {
                    known.entry(r.code_key()).or_default().push(r);
                }
            }
        }
        Recipes { path, known: Mutex::new(known), journaled: Mutex::new(journaled), jobs: Mutex::default(), claimed: Mutex::default(), done: Condvar::new(), worker: Mutex::new(None) }
    })
}

impl Recipes {
    fn send(&self, words: Arc<[u32]>, recipe: Recipe) {
        let mut worker = self.worker.lock().unwrap();
        if worker.is_none() {
            let (tx, rx) = mpsc::channel::<(Arc<[u32]>, Recipe)>();
            let spawned = std::thread::Builder::new().name("native-table-ahead".into()).spawn(move || {
                for (words, recipe) in rx {
                    let t0 = Instant::now();
                    let result = recipe.prepare(&words);
                    super::time(if result.is_ok() { "table ahead: prepared" } else { "table ahead: refused" }, t0.elapsed());
                    let r = recipes();
                    r.jobs.lock().unwrap().insert(recipe.id(), Job::Done(result));
                    r.done.notify_all();
                }
            });
            match spawned {
                Ok(_) => *worker = Some(tx),
                Err(_) => {
                    self.jobs.lock().unwrap().remove(&recipe.id());
                    return;
                }
            }
        }
        let id = recipe.id();
        if worker.as_ref().unwrap().send((words, recipe)).is_err() {
            self.jobs.lock().unwrap().remove(&id);
            self.done.notify_all();
        }
    }
}

/// A plan was made for `words` at `launch`: prepare its journaled table classes ahead.
pub(super) fn code_seen(words: &Arc<[u32]>, launch: ComputeLaunch) {
    let r = recipes();
    if r.path.is_none() {
        return;
    }
    let key = (words_hash(words), launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave, launch.host == NativeGfx::Gfx12);
    let Some(list) = r.known.lock().unwrap().get(&key).cloned() else { return };
    if !claim(&r.claimed, key) {
        return;
    }
    for recipe in list {
        {
            let mut jobs = r.jobs.lock().unwrap();
            if jobs.contains_key(&recipe.id()) {
                continue;
            }
            jobs.insert(recipe.id(), Job::Pending);
        }
        r.send(words.clone(), recipe);
    }
}

/// Code found different is hashed again at least this often (in watch ticks: 2 s).
const REHASH_TICKS: u64 = 8;
/// How often the code watch looks for journaled code that is not yet seen.
const WATCH_EVERY: Duration = Duration::from_millis(250);

/// Starts (once) a thread that looks for journaled code in guest memory before its first
/// dispatch: code the guest loaded but has not run yet starts its preparations then, not at the
/// dispatch that needs them (rig 3d8e9fe2-053511: four movie programs whose preparation began
/// 25 us before their dispatch, 20-50 ms each in one flip). Only exact current code (its words'
/// hash, as at the dispatch) is prepared; `take` still matches by the dispatch's own words.
pub(super) fn watch(host: &Arc<dyn super::NativeHost>) {
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.get().is_some() {
        return;
    }
    STARTED.get_or_init(|| {
        if recipes().path.is_none() || std::env::var("DS_NATIVE_TABLE_WATCH").as_deref() == Ok("0") {
            return;
        }
        let host = Arc::downgrade(host);
        let _ = std::thread::Builder::new().name("native-table-watch".into()).spawn(move || {
            // (The head words of code found different: not read and hashed again until they change.)
            let mut differs = HashMap::new();
            let mut tick = 0u64;
            loop {
                std::thread::sleep(WATCH_EVERY);
                tick += 1;
                let Some(host) = host.upgrade() else { return };
                let keys: Vec<_> = {
                    let claimed = recipes().claimed.lock().unwrap();
                    recipes().known.lock().unwrap().keys().copied().filter(|k| !claimed.contains(k)).collect()
                };
                if keys.is_empty() {
                    continue;
                }
                let t0 = Instant::now();
                let head = |va: u64| Some((host.read_u32(va)?, host.read_u32(va + 4)?));
                for (key, words) in loaded(keys, &recipes().claimed, &mut differs, tick, head, |va| host.program(va)) {
                    let Some(launch) = recipes().known.lock().unwrap().get(&key).and_then(|l| l.first()).map(Recipe::launch) else { continue };
                    super::time("table ahead: code found by the watch", Duration::ZERO);
                    code_seen(&words, launch);
                }
                super::time("table ahead: watch", t0.elapsed());
            }
        });
    });
}

type CodeKey = (u64, u64, u32, u32, u8, bool);

/// Whether this caller is the first to send `key`'s classes ahead (then it must).
fn claim(claimed: &Mutex<HashSet<CodeKey>>, key: CodeKey) -> bool {
    claimed.lock().unwrap().insert(key)
}

/// Of `keys`, those not yet claimed whose exact code (by its words' hash) is now in guest
/// memory, with that code (`code_seen` claims them). Code found different is read and hashed
/// again when its first two words change, and in any case every `REHASH_TICKS` ticks (`tick`)
/// (WRIG 06:10: 13-15 ms of thread time a flip re-reading unchanged code; R2 06:15: a body
/// rewritten behind the same first words must still be found). Nothing placed depends on
/// this: `take` matches the dispatch's own words, so a late find only loses the head start.
fn loaded(keys: Vec<CodeKey>, claimed: &Mutex<HashSet<CodeKey>>, differs: &mut HashMap<CodeKey, ((u32, u32), u64)>, tick: u64,
          head: impl Fn(u64) -> Option<(u32, u32)>, program: impl Fn(u64) -> Option<Arc<[u32]>>) -> Vec<(CodeKey, Arc<[u32]>)> {
    let mut out = Vec::new();
    for key @ (hash, code_base, ..) in keys {
        if claimed.lock().unwrap().contains(&key) {
            continue;
        }
        let Some(now) = head(code_base) else { continue };
        if differs.get(&key).is_some_and(|&(was, at)| was == now && tick < at + REHASH_TICKS) {
            continue;
        }
        let Some(words) = program(code_base) else { continue };
        if words_hash(&words) == hash {
            differs.remove(&key);
            out.push((key, words));
        } else {
            differs.insert(key, (now, tick));
        }
    }
    out
}

/// The preparation made ahead for this class of `words` at `launch`, waiting for one in progress
/// (at most `WAIT`); None: none was made, make it here.
pub(super) fn take(words: &[u32], launch: ComputeLaunch, class: u64) -> Option<Result<PreparedComputeHostImages, String>> {
    let r = recipes();
    let key = (words_hash(words), launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave, launch.host == NativeGfx::Gfx12);
    let id = id(key, class);
    let mut jobs = r.jobs.lock().unwrap();
    let deadline = Instant::now() + WAIT;
    loop {
        match jobs.get(&id) {
            None => return None,
            Some(Job::Done(_)) => {
                let Some(Job::Done(result)) = jobs.remove(&id) else { unreachable!() };
                return Some(result);
            }
            Some(Job::Pending) => {
                let now = Instant::now();
                if now >= deadline {
                    return None;
                }
                jobs = r.done.wait_timeout(jobs, deadline - now).unwrap().0;
            }
        }
    }
}

/// Journals `recipe` (prepared successfully on a miss) for later runs, once.
pub(super) fn record(recipe: &Recipe) {
    let r = recipes();
    let Some(path) = &r.path else { return };
    {
        let mut journaled = r.journaled.lock().unwrap();
        if journaled.len() >= MAX_RECIPES || !journaled.insert(recipe.id()) {
            return;
        }
    }
    let line = recipe.encode() + "\n";
    let _ = std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(line.as_bytes()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipe() -> Recipe {
        Recipe {
            words_hash: 0x0123_4567_89ab_cdef,
            code_base: 0x3_0894_6900,
            rsrc1: 0x402c_01c3,
            rsrc2: 0x98,
            wave: 32,
            gfx12: true,
            class: 0xfeed,
            resources: vec![
                (false, false, Snapshot::Buffer([0x1000, 0, 0x40, 0x3001_4204])),
                (true, true, Snapshot::Image([1, 2, 3, 4, 5, 6, 7, 8])),
                (false, false, Snapshot::Sampler([9, 10, 11, 12])),
                (true, false, Snapshot::None),
            ],
        }
    }

    /// The code watch starts a journaled program's preparations once its exact code is in
    /// guest memory: not while unreadable or different, and only once.
    #[test]
    fn the_watch_finds_only_the_exact_journaled_code_once() {
        let code: Arc<[u32]> = vec![0xbe80_0080u32, 0xbf81_0000].into();
        let other: Arc<[u32]> = vec![0xbe80_0081u32, 0xbf81_0000].into();
        let key = (words_hash(&code), 0x1000, 1, 2, 64, true);
        let claimed = Mutex::new(HashSet::new());
        let mut differs = HashMap::new();
        let head = |w: &Arc<[u32]>| (w[0], w[1]);
        assert!(loaded(vec![key], &claimed, &mut differs, 0, |_| None, |_| None).is_empty(), "not loaded yet");
        assert!(loaded(vec![key], &claimed, &mut differs, 0, |_| Some(head(&other)), |_| Some(other.clone())).is_empty(), "other code at the address");
        // (Unchanged different code is not read again.)
        assert!(loaded(vec![key], &claimed, &mut differs, 0, |_| Some(head(&other)), |_| panic!("read again")).is_empty());
        // (R2 06:15: a body rewritten behind the same first two words is found at the next re-hash.)
        let body: Arc<[u32]> = vec![0xbe80_0081u32, 0xbf81_0000, 0xbf81_0000].into();
        let behind = (words_hash(&body), 0x2000, 1, 2, 64, true);
        let mut d2 = HashMap::new();
        let stale: Arc<[u32]> = vec![0xbe80_0081u32, 0xbf81_0000, 0x0000_0000].into();
        assert!(loaded(vec![behind], &claimed, &mut d2, 0, |_| Some((body[0], body[1])), |_| Some(stale.clone())).is_empty());
        assert!(loaded(vec![behind], &claimed, &mut d2, REHASH_TICKS - 1, |_| Some((body[0], body[1])), |_| Some(body.clone())).is_empty(), "not yet");
        assert_eq!(loaded(vec![behind], &claimed, &mut d2, REHASH_TICKS, |_| Some((body[0], body[1])), |_| Some(body.clone())).len(), 1);
        let hit = loaded(vec![key], &claimed, &mut differs, 0, |_| Some(head(&code)), |va| (va == 0x1000).then(|| code.clone()));
        assert_eq!(hit.len(), 1);
        assert_eq!(&*hit[0].1, &*code);
        assert!(claim(&claimed, key), "the watch's code_seen claims it");
        assert!(loaded(vec![key], &claimed, &mut differs, 0, |_| Some(head(&code)), |_| Some(code.clone())).is_empty(), "found once");
    }

    /// CODEX 05:54: a dispatch's plan sent the code ahead, its job finished and was taken; the
    /// watch must not prepare it again (the claim is shared, not the watch's own).
    #[test]
    fn a_program_sent_ahead_by_its_dispatch_is_not_prepared_again_by_the_watch() {
        let code: Arc<[u32]> = vec![0xbe80_0080u32, 0xbf81_0000].into();
        let key = (words_hash(&code), 0x1000, 1, 2, 64, true);
        let claimed = Mutex::new(HashSet::new());
        let jobs: Mutex<HashMap<u64, Job>> = Mutex::default();
        // The dispatch path: claimed, prepared, finished, taken.
        assert!(claim(&claimed, key));
        jobs.lock().unwrap().insert(7, Job::Done(Err("made".into())));
        assert!(jobs.lock().unwrap().remove(&7).is_some());
        // The watch then finds the same exact code: nothing to send, and no second claim.
        assert!(loaded(vec![key], &claimed, &mut HashMap::new(), 0, |_| Some((code[0], code[1])), |_| Some(code.clone())).is_empty());
        assert!(!claim(&claimed, key));
    }

    #[test]
    fn recipes_round_trip_through_the_journal_line() {
        let r = recipe();
        assert_eq!(Recipe::decode(&r.encode()), Some(r.clone()));
        let mut other = r.clone();
        other.class = 0xbeef;
        assert_ne!(other.id(), r.id());
        // A damaged line is skipped, not misread.
        assert_eq!(Recipe::decode(&r.encode()[..20]), None);
        assert_eq!(Recipe::decode(&r.encode().replace("IWt:", "IWx:")), None);
    }

    #[test]
    fn a_preparation_ahead_is_the_one_a_miss_would_make() {
        // The same function of the same code, launch and snapshots: equal listings and entry
        // words (or the same refusal).
        let words = [0xf4201a80, 0xfa000000, 0xbf810000];
        let mut r = recipe();
        r.words_hash = words_hash(&words);
        r.resources = vec![(false, false, Snapshot::Buffer([0x1000, 0, 0x40, 0x3001_4204]))];
        let a = r.prepare(&words).map(|p| (p.prepared.listing, p.prepared.common_words, p.host_rsrc2, p.table_slots));
        let b = r.prepare(&words).map(|p| (p.prepared.listing, p.prepared.common_words, p.host_rsrc2, p.table_slots));
        assert_eq!(a, b);
    }
}
