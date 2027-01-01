//! Where a translation's SPIR-V is: in memory, deflated (`DS_SPIRV_PACKED`), or in the translation
//! store alone (`DS_SPIRV_FROM_STORE=1`, off by default).
//!
//! It is read again only to build a pipeline: a stage's first, another with the same stage, or one
//! made again after it was dropped. Kept for the session it was 456 MiB of GTA VI's heap
//! (counted on Windows, 2026-12-31), the same words as in the store's files. With the switch a
//! thread of its own lets one go from which a pipeline was really made (`Translated::made`; not one
//! only looked at, nor one whose builds all failed) and which no build asked for in `REST` seconds,
//! once its file was read back and held the very same words, if none asked for it meanwhile. A
//! pipeline built after that reads the file; where it is gone or damaged, the program is translated
//! again from its kept instructions, and taken only if the words are the same. Failing that too,
//! the pipeline is not made: the draw is left out, with an error in the log.

use super::{hash_words, kept_key, salt_of, translate, Translated, PROGRAMS, TRANSLATIONS};
use rdna::analysis::GpuLoads;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// Seconds a module stays in memory after a build last asked for it.
const REST: u32 = 60;
/// Modules read back at most in one round, and the seconds between rounds. (With 5 s between them
/// GTA VI's 3,169 modules took until 303 s of its start to go, and Windows' memory was shortest at
/// 68 s: 2026-12-31.)
const ROUND: usize = 64;
const EVERY: u64 = 1;

/// [modules let go, their packed bytes, files read back that did not hold the module, modules read
/// for a pipeline, ns, the longest ns, of them on recording threads, ns, their longest ns, files
/// that failed then, made good by a new translation, pipelines left without their module].
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

pub(super) fn from_store() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SPIRV_FROM_STORE").is_ok_and(|v| v.trim() == "1"))
}

/// Seconds since the first call, from 1 on (0 stands for never).
fn now() -> u32 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs() as u32 + 1
}

/// A translation's module when it is not in `Output::spirv`.
pub(super) struct Kept {
    /// The words deflated; None: as translated (`Output::spirv`), or let go (`hash`).
    packed: parking_lot::Mutex<Option<Arc<[u8]>>>,
    /// `hash_words` of a module let go, 0 while it is in memory.
    hash: AtomicU64,
    /// When a build last asked for it, or it could not go (`now`); 0: never.
    asked: AtomicU32,
    /// How often builds asked for it (counted with `packed` locked: `let_go` compares).
    asks: AtomicU64,
    /// Whether a pipeline was made from it.
    made: AtomicBool,
}

/// A module that may go: its packed words, and `Kept::asks` when it was picked.
type Due = ((u64, u64), Arc<[u8]>, u64);

impl Clone for Kept {
    fn clone(&self) -> Kept {
        let g = self.packed.lock();
        Kept {
            packed: parking_lot::Mutex::new(g.clone()),
            hash: AtomicU64::new(self.hash.load(Relaxed)),
            asked: AtomicU32::new(self.asked.load(Relaxed)),
            asks: AtomicU64::new(self.asks.load(Relaxed)),
            made: AtomicBool::new(self.made.load(Relaxed)),
        }
    }
}

impl Kept {
    pub(super) fn new(packed: Option<Arc<[u8]>>) -> Kept {
        if packed.is_some() && from_store() {
            start();
        }
        Kept { packed: parking_lot::Mutex::new(packed), hash: AtomicU64::new(0), asked: AtomicU32::new(0), asks: AtomicU64::new(0), made: AtomicBool::new(false) }
    }

    /// The packed module and its `asks`, if it is in memory, a pipeline was made from it, and no
    /// build asked for it for `rest` seconds.
    fn at_rest(&self, rest: u32) -> Option<(Arc<[u8]>, u64)> {
        // (Looked at with `packed` locked, as `words` notes them: a build asking between the look and
        // the count would pass for one before it.)
        let g = self.packed.lock();
        if !self.made.load(Relaxed) || now().saturating_sub(self.asked.load(Relaxed)) < rest {
            return None;
        }
        Some((g.clone()?, self.asks.load(Relaxed)))
    }

    /// Lets the module `z` go, picked at `asks`; false: it is another by now, or was asked for since.
    fn let_go(&self, z: &Arc<[u8]>, asks: u64, hash: u64) -> bool {
        let mut g = self.packed.lock();
        if self.asks.load(Relaxed) != asks || !g.as_ref().is_some_and(|p| Arc::ptr_eq(p, z)) {
            return false;
        }
        self.hash.store(hash, Relaxed);
        *g = None;
        true
    }
}

fn inflate(z: &[u8]) -> Vec<u32> {
    let b = miniz_oxide::inflate::decompress_to_vec(z).expect("packed SPIR-V inflates");
    super::SPIRV_INFLATES.fetch_add(1, Relaxed);
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Translated {
    /// The SPIR-V module to build a pipeline from, the very words translated. (`made` says that the
    /// build succeeded.)
    pub fn code(&self) -> Result<Cow<'_, [u32]>, String> {
        self.words(true)
    }

    /// A pipeline was made from `code`, and is kept: the module may leave memory.
    pub fn made(&self) {
        self.kept.made.store(true, Relaxed);
    }

    /// `build` with the module; `made` if it succeeds.
    pub fn build_with<T>(&self, build: impl FnOnce(&[u32]) -> Result<T, String>) -> Result<T, String> {
        let r = build(&self.code()?);
        if r.is_ok() {
            self.made();
        }
        r
    }

    /// The module, for a build or only to be looked at (then nothing is noted of it).
    fn words(&self, build: bool) -> Result<Cow<'_, [u32]>, String> {
        if !self.out.spirv.is_empty() {
            return Ok(Cow::Borrowed(&self.out.spirv));
        }
        let (z, hash) = {
            let g = self.kept.packed.lock();
            if build {
                self.kept.asked.store(now(), Relaxed);
                self.kept.asks.fetch_add(1, Relaxed);
            }
            (g.clone(), self.kept.hash.load(Relaxed))
        };
        match z {
            Some(z) => Ok(Cow::Owned(inflate(&z))),
            None if hash != 0 => self.read_back(hash, build).map(Cow::Owned),
            None => Ok(Cow::Borrowed(&self.out.spirv)),
        }
    }

    /// The module to be looked at (tests, captures), not for a build: nothing where there is none.
    pub fn spirv(&self) -> Cow<'_, [u32]> {
        self.words(false).unwrap_or(Cow::Borrowed(&[]))
    }

    /// The words of a module let go, `hash` their hash: from the store's file, else translated again.
    fn read_back(&self, hash: u64, build: bool) -> Result<Vec<u32>, String> {
        let recording = crate::gpu::shaderpause::recording_waits();
        let t = std::time::Instant::now();
        let key = kept_key(self);
        let read = crate::gpu::trcache::read_code(key.0, key.1).filter(|w| hash_words(w) == hash);
        let ns = t.elapsed().as_nanos() as u64;
        for at in [build.then_some(3), (build && recording.is_some()).then_some(6)].into_iter().flatten() {
            STATS[at].fetch_add(1, Relaxed);
            STATS[at + 1].fetch_add(ns, Relaxed);
            STATS[at + 2].fetch_max(ns, Relaxed);
        }
        if let Some(w) = read {
            return Ok(w);
        }
        STATS[9].fetch_add(1, Relaxed);
        match self.made_again(hash) {
            Some(out) => {
                STATS[10].fetch_add(1, Relaxed);
                crate::warn!("translation store: {:016x}-{:016x} is gone or damaged: translated again, the same words", key.0, key.1);
                crate::gpu::trcache::store(key.0, key.1, &out);
                Ok(out.spirv)
            }
            None => {
                STATS[11].fetch_add(build as u64, Relaxed);
                let e = format!("{:?} program {:#018x}: its translation is gone from the store and could not be made again; what it draws is left out", self.spec.stage, self.program_hash);
                crate::error!("{e}");
                Err(e)
            }
        }
    }

    /// The translation made anew from the program's kept instructions, if its words are the same.
    fn made_again(&self, hash: u64) -> Option<translate::Output> {
        let programs: Vec<_> = {
            let g = PROGRAMS.lock();
            let of = |p: u64| [GpuLoads::Cpu, GpuLoads::Data, GpuLoads::Vsharps].into_iter().any(|m| p ^ salt_of(m) == self.program_hash);
            g.as_ref()?.iter().filter(|(_, p)| of(p.hash)).map(|(&a, p)| (a, p.insts.clone())).collect()
        };
        programs.into_iter().find_map(|(addr, insts)| {
            let spec = translate::Spec { code_base: addr, ..self.spec.clone() };
            translate::translate(&insts, &self.plan, &spec).ok().filter(|o| hash_words(&o.spirv) == hash)
        })
    }
}

/// The thread that lets modules go, started with the first translation kept.
fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("spirv-rest".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(EVERY));
            round(REST);
        });
    });
}

/// Lets go of up to `ROUND` modules that are `due`.
fn round(rest: u32) -> usize {
    release(due(rest))
}

/// Up to `ROUND` modules at rest for `rest` seconds (`Kept::at_rest`).
fn due(rest: u32) -> Vec<Due> {
    // (The packed bytes are taken, not the translation: `release_unused` counts its holders.)
    let g = TRANSLATIONS.lock();
    let Some(m) = g.as_ref() else { return Vec::new() };
    m.iter().filter_map(|(k, t)| t.kept.at_rest(rest).map(|(z, asks)| (*k, z, asks))).take(ROUND).collect()
}

/// Lets go of each once its file was read back (its checksum and keys are checked there) and held
/// the same words, unless a build asked for it since it was picked.
fn release(due: Vec<Due>) -> usize {
    let mut gone = 0;
    for (key, z, asks) in due {
        if crate::gpu::trcache::written(key.0, key.1) != Some(true) {
            again_later(key);
            continue;
        }
        let words = inflate(&z);
        if crate::gpu::trcache::read_code(key.0, key.1).as_deref() != Some(&words[..]) {
            STATS[2].fetch_add(1, Relaxed);
            again_later(key);
            continue;
        }
        let hash = hash_words(&words).max(1);
        if TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&key)).is_some_and(|t| t.kept.let_go(&z, asks, hash)) {
            STATS[0].fetch_add(1, Relaxed);
            STATS[1].fetch_add(z.len() as u64, Relaxed);
            gone += 1;
        }
    }
    gone
}

/// One that cannot go now is looked at again after another `REST` (else such ones would fill every
/// round).
fn again_later(key: (u64, u64)) {
    if let Some(t) = TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&key)) {
        t.kept.asked.store(now(), Relaxed);
    }
}

/// Status line of `DS_SPIRV_FROM_STORE`.
pub(crate) fn status() -> String {
    if !from_store() {
        return String::new();
    }
    let s: [u64; 12] = std::array::from_fn(|i| STATS[i].load(Relaxed));
    let ms = |ns: u64| ns as f64 / 1e6;
    format!(
        "    shader code in the store alone (`DS_SPIRV_FROM_STORE`): {} modules let go ({} MiB), {} files read back did not hold theirs; read for a pipeline {} ({:.1} ms, the longest {:.2} ms), of them on recording threads {} ({:.1} ms, the longest {:.2} ms); {} reads failed, {} made good by translating again, {} pipelines left out\n",
        s[0], s[1] >> 20, s[2], s[3], ms(s[4]), ms(s[5]), s[6], ms(s[7]), ms(s[8]), s[9], s[10], s[11]
    )
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// A module let go is read back word for word; with its file gone, and with it damaged, it is
    /// translated again and stored anew; with the program gone too there is an error, no module.
    /// Nothing goes that was only looked at or whose build failed, nor without its file, nor what a
    /// build asked for while its file was read.
    #[test]
    fn a_module_let_go_comes_back_or_fails_openly() {
        const NAME: &str = "gpu::shaders::code::tests::a_module_let_go_comes_back_or_fails_openly";
        const CHILD: &str = "PRISM_SPIRV_REST_TEST";
        if std::env::var_os(CHILD).is_none() {
            // (A process of its own: the store's place is set once.)
            let status = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"]).env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        let root = std::env::temp_dir().join(format!("prism-spirv-rest-{}", std::process::id()));
        crate::gpu::trcache::set_dir(root.clone());
        let code = [0xbf81_0000u32];
        let hash = hash_words(&code);
        let t = translate_code_for_spec(&code, hash, Spec::compute([4, 2, 1])).unwrap();
        PROGRAMS.lock().get_or_insert_with(HashMap::new).insert(0x1000, Program { words: 1, raw: hash, hash, insts: Arc::new(rdna::decode_program(&code).unwrap()), table: None });
        crate::gpu::trcache::wait_backlog(0);
        let key = kept_key(&t);
        let file = std::fs::read_dir(&root).unwrap().flatten().filter(|e| e.path().is_dir()).flat_map(|e| std::fs::read_dir(e.path()).unwrap().flatten())
            .map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "tr")).unwrap();
        assert_eq!(round(0), 0, "nothing asked for it yet");
        let words = t.spirv().into_owned();
        assert!(words.len() > 5 && words[0] == 0x0723_0203);
        assert_eq!((round(0), t.kept.asks.load(Relaxed)), (0, 0), "only looked at");
        assert_eq!(t.build_with(|w| if w == &words[..] { Err::<(), _>("the driver refuses".to_string()) } else { Ok(()) }), Err("the driver refuses".into()));
        assert_eq!((round(0), t.kept.asks.load(Relaxed)), (0, 1), "its build failed");
        assert_eq!(t.build_with(|w| Ok(w.len())), Ok(words.len()));
        assert_eq!(round(1000), 0, "built just now");
        let away = file.with_extension("away");
        std::fs::rename(&file, &away).unwrap();
        assert_eq!(round(0), 0, "no file");
        std::fs::rename(&away, &file).unwrap();
        let picked = due(0);
        assert_eq!(picked.len(), 1);
        drop(t.code().unwrap());
        assert_eq!(release(picked), 0, "asked for while its file was read");
        assert!(t.kept.packed.lock().is_some());
        let picked = due(0);
        drop(t.spirv());
        assert_eq!(release(picked), 1, "a look does not hold it");
        assert!(t.kept.packed.lock().is_none() && t.out.spirv.is_empty());
        assert_eq!(*t.code().unwrap(), words[..], "from the file");
        assert_eq!(STATS[9].load(Relaxed), 0);
        // Gone, then damaged: made again and stored anew, both times.
        for (n, damaged) in [(1, false), (2, true)] {
            if damaged {
                let mut z = std::fs::read(&file).unwrap();
                let at = z.len() / 2;
                z[at] ^= 0x55;
                std::fs::write(&file, z).unwrap();
            } else {
                std::fs::remove_file(&file).unwrap();
            }
            assert_eq!(*t.code().unwrap(), words[..], "translated again");
            crate::gpu::trcache::wait_backlog(0);
            assert_eq!((STATS[9].load(Relaxed), STATS[10].load(Relaxed)), (n, n));
            assert_eq!(crate::gpu::trcache::read_code(key.0, key.1).as_deref(), Some(&words[..]), "stored anew");
        }
        // The file and the program gone, or another program at its place.
        std::fs::remove_file(&file).unwrap();
        *PROGRAMS.lock() = None;
        assert!(t.code().is_err_and(|e| e.contains("left out")));
        assert_eq!(STATS[11].load(Relaxed), 1);
        assert!(t.spirv().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A module of 40,000 words for a pipeline: inflated from memory, or read from its file (in the
    /// system's cache, and with the file thrown out of it first).
    /// `cargo test --release -- --ignored --nocapture code_from_store_race`
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore]
    fn code_from_store_race() {
        use std::os::fd::AsRawFd;
        let root = std::env::var_os("DS_RACE_DIR").map_or_else(std::env::temp_dir, Into::into).join(format!("prism-spirv-race-{}", std::process::id()));
        crate::gpu::trcache::set_dir(root.clone());
        let code = [0xbf81_0000u32];
        let hash = hash_words(&code);
        let t = translate_code_for_spec(&code, hash, Spec::compute([4, 2, 1])).unwrap();
        crate::gpu::trcache::wait_backlog(0);
        let key = kept_key(&t);
        // (Words as a module's: opcodes and ids that come again and again, some not.)
        let mut out = t.out.clone();
        out.spirv = t.code().unwrap().into_owned();
        let mut x = 9u32;
        while out.spirv.len() < 40_000 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            out.spirv.extend([0x0005_0080 + (x >> 28), 6, out.spirv.len() as u32, x >> 20]);
        }
        crate::gpu::trcache::store(key.0, key.1, &out);
        crate::gpu::trcache::wait_backlog(0);
        let words = out.spirv.clone();
        let file = std::fs::read_dir(&root).unwrap().flatten().filter(|e| e.path().is_dir()).flat_map(|e| std::fs::read_dir(e.path()).unwrap().flatten())
            .map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "tr")).unwrap();
        let packed = pack_spirv(&mut out).unwrap();
        let hash = hash_words(&words);
        let run = |how: usize| {
            if how == 2 {
                let f = std::fs::File::open(&file).unwrap();
                f.sync_all().unwrap();
                unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            }
            let at = std::time::Instant::now();
            let w = if how == 0 { inflate(&packed) } else { crate::gpu::trcache::read_code(key.0, key.1).filter(|w| hash_words(w) == hash).unwrap() };
            let us = at.elapsed().as_nanos() as f64 / 1000.0;
            assert!(w == words, "the same words");
            us
        };
        (0..3).for_each(|h| drop(run(h)));
        let mut all = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..60usize {
            // (The three in another order each time.)
            let o = [[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0], [0, 2, 1], [1, 0, 2]][i.wrapping_mul(2654435761) % 6];
            o.into_iter().for_each(|h| all[h].push(run(h)));
        }
        for l in &mut all {
            l.sort_by(f64::total_cmp);
        }
        eprintln!("RACE module of {} words, {} KiB packed: from memory {:.0} us, from its file {:.0} us (longest {:.0}), file not in the cache {:.0} us (longest {:.0})",
            words.len(), packed.len() >> 10, all[0][30], all[1][30], all[1][59], all[2][30], all[2][59]);
        std::fs::remove_dir_all(root).unwrap();
    }
}
