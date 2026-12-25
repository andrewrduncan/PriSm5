//! A compute program whose table of called functions grew is linked, analysed and compiled again
//! beside the game. Until its new version is ready, the version before it runs, in which a call to
//! one of the new functions returns at once: what they would shade is wrong for a second or two,
//! instead of the game standing for that long (Spider-Man 2's two ray programs at every new set of
//! materials: 69 analyses of 1.3 s on the command processor's thread in a launch of 578 s,
//! 2026-12-23).
//!
//! The first version of a program is made where it is first met. So is one in which a function's
//! code changed at its place: the version before would run the old code on the new code's data.
//! Off by default (`DS_RELINK_ASIDE=1` turns it on): on main a program's callees come from each
//! dispatch's user data, so two dispatches of it with different callees would keep swapping
//! versions, one always missing its function; and a call that returns at once costs picture.

use super::shaders::{Local, hash_words};
use rdna::Inst;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A program with calls: its address, its code's hash, its user SGPRs and where they start.
pub(super) type Id = (u64, u64, u16, u16);
/// A called function: its offset from the program and its words' hash.
type Part = (i64, u64);

/// A linked program: the hash it goes by, its instructions, the functions in it.
#[derive(Clone)]
struct Version {
    key: u64,
    insts: Arc<Vec<Inst>>,
    parts: Vec<Part>,
}

/// The versions of one program: the one that runs, the next one once it is analysed (with the key
/// of its pipeline while that compiles), whether a next one is being made, and the last that did
/// not link.
struct Versions {
    now: Version,
    next: Option<Version>,
    compiling: Option<u64>,
    making: bool,
    failed: Option<u64>,
}

static ALL: parking_lot::Mutex<Option<HashMap<Id, Versions>>> = parking_lot::Mutex::new(None);
/// Programs that have a next version.
static NEXT: AtomicU64 = AtomicU64::new(0);
/// [versions made aside, their ns, preparations that kept the version before meanwhile, versions
/// made where they were met as a function's code had changed, versions that did not link].
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn on() -> bool {
    // (Its tests take it on.)
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RELINK_ASIDE").ok().as_deref() == Some("1"))
}

/// Whether `v` can run in place of a version with `want`: none of its functions has other code at
/// its place there. (One no longer called does no harm.)
fn stands_in(v: &Version, want: &[Part]) -> bool {
    v.parts.iter().all(|p| want.iter().all(|w| w.0 != p.0 || w.1 == p.1))
}

/// The version of `id` to prepare where the one of hash `key`, `main` with `parts`, is wanted: that
/// one, or the one before while it is made. None: the caller makes it (`made` then).
/// `analyse` makes the plan of a linked program, for its preparation to find.
pub(super) fn version(id: Id, key: u64, main: &Arc<Local<Vec<Inst>>>, parts: &[(i64, &[u32])], analyse: impl FnOnce(&Arc<Vec<Inst>>) + Send + 'static) -> Option<(Arc<Vec<Inst>>, u64)> {
    if !on() {
        return None;
    }
    let mut g = ALL.lock();
    let of = g.as_mut()?.get_mut(&id)?;
    if of.now.key == key && of.next.is_none() {
        return Some((of.now.insts.clone(), key));
    }
    let want: Vec<Part> = parts.iter().map(|(o, w)| (*o, hash_words(w))).collect();
    if !stands_in(&of.now, &want) || of.next.as_ref().is_some_and(|n| !stands_in(n, &want)) {
        STATS[3].fetch_add(1, Relaxed);
        return None;
    }
    if let Some(next) = &of.next {
        // (Not while its pipeline compiles; one whose compile failed is met by the dispatch, which
        // reports it.)
        if of.compiling.is_none_or(super::exec::compute_pipe_settled) {
            of.compiling = None;
            return Some((next.insts.clone(), next.key));
        }
    } else if of.failed == Some(key) {
        return None;
    } else if !of.making {
        // The words as they are now: the guest may put something else there meanwhile.
        let own: Vec<(i64, Vec<u32>)> = parts.iter().map(|(o, w)| (*o, w.to_vec())).collect();
        if own.iter().zip(&want).all(|(p, w)| hash_words(&p.1) == w.1) {
            of.making = true;
            let main = main.0.clone();
            let work = move || make(id, key, &main, &own, want, analyse);
            if crate::thread::spawn_host("gpu-relink", 32 << 20, Box::new(work)).is_err() {
                of.making = false;
                return None;
            }
        }
    }
    STATS[2].fetch_add(1, Relaxed);
    Some((of.now.insts.clone(), of.now.key))
}

/// Links and analyses the next version of `id` (a thread of its own, below normal priority).
fn make(id: Id, key: u64, main: &[Inst], parts: &[(i64, Vec<u32>)], hashes: Vec<Part>, analyse: impl FnOnce(&Arc<Vec<Inst>>)) {
    unsafe {
        use crate::platform::os::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let t = std::time::Instant::now();
    let refs: Vec<(i64, &[u32])> = parts.iter().map(|(o, w)| (*o, &w[..])).collect();
    let linked = rdna::pcflow::link(main, &refs).map(Arc::new);
    if let Ok(insts) = &linked {
        analyse(insts);
    }
    let mut g = ALL.lock();
    let Some(of) = g.as_mut().and_then(|m| m.get_mut(&id)) else { return };
    of.making = false;
    match linked {
        Ok(insts) => {
            STATS[0].fetch_add(1, Relaxed);
            STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            crate::info!("compute shader {:#x}: {} functions linked and analysed aside in {} ms ({} instructions)", id.0, hashes.len(), t.elapsed().as_millis(), insts.len());
            if of.next.replace(Version { key, insts, parts: hashes }).is_none() {
                NEXT.fetch_add(1, Relaxed);
            }
            of.compiling = None;
        }
        Err(e) => {
            STATS[4].fetch_add(1, Relaxed);
            of.failed = Some(key);
            crate::warn!("compute shader {:#x}: its functions did not link aside: {}", id.0, e.0);
        }
    }
}

/// The caller of `version` made the version of hash `key` itself: it runs from now on.
pub(super) fn made(id: Id, key: u64, insts: &Arc<Vec<Inst>>, parts: &[(i64, &[u32])]) {
    if !on() {
        return;
    }
    let now = Version { key, insts: insts.clone(), parts: parts.iter().map(|(o, w)| (*o, hash_words(w))).collect() };
    let mut g = ALL.lock();
    let m = g.get_or_insert_with(HashMap::new);
    let making = m.get(&id).is_some_and(|o| o.making);
    if m.insert(id, Versions { now, next: None, compiling: None, making, failed: None }).is_some_and(|o| o.next.is_some()) {
        NEXT.fetch_sub(1, Relaxed);
    }
}

/// Whether the linked program of hash `key` is a next version: the one before can run while its
/// pipeline `pipe` compiles, and does from now on.
pub(super) fn wait_for(key: u64, pipe: u64) -> bool {
    if NEXT.load(Relaxed) == 0 {
        return false;
    }
    let mut g = ALL.lock();
    let Some(of) = g.as_mut().and_then(|m| m.values_mut().find(|o| o.next.as_ref().is_some_and(|n| n.key == key))) else { return false };
    of.compiling = Some(pipe);
    true
}

/// Whether the linked program of hash `key` is a next version.
pub(super) fn is_next(key: u64) -> bool {
    NEXT.load(Relaxed) != 0 && ALL.lock().as_ref().is_some_and(|m| m.values().any(|o| o.next.as_ref().is_some_and(|n| n.key == key)))
}

/// The linked program of hash `key` has its pipeline: a next version is the one that runs now.
pub(super) fn runs(key: u64) {
    if NEXT.load(Relaxed) == 0 {
        return;
    }
    if let Some(of) = ALL.lock().as_mut().and_then(|m| m.values_mut().find(|o| o.next.as_ref().is_some_and(|n| n.key == key))) {
        of.now = of.next.take().expect("found by it");
        of.compiling = None;
        NEXT.fetch_sub(1, Relaxed);
    }
}

/// Status line, empty without any.
pub(super) fn line() -> String {
    let [n, ns, kept, changed, failed] = [0, 1, 2, 3, 4].map(|k| STATS[k].load(Relaxed));
    if n + kept + changed + failed == 0 {
        return String::new();
    }
    format!("    programs linked again beside the game (`DS_RELINK_ASIDE`): {n} versions in {:.1} s, {kept} preparations kept the version before meanwhile; {changed} made where they were met (a function's code had changed), {failed} did not link\n", ns as f64 / 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_stands_in_unless_code_changed_at_its_place() {
        let v = Version { key: 1, insts: Arc::default(), parts: vec![(0x100, 7), (0x200, 8)] };
        assert!(stands_in(&v, &[(0x100, 7), (0x200, 8), (0x300, 9)]));
        assert!(stands_in(&v, &[(0x300, 9)]));
        assert!(!stands_in(&v, &[(0x100, 6), (0x200, 8)]));
    }

    /// The version before runs until the next one is analysed and its pipeline is made.
    #[test]
    fn the_version_before_runs_until_the_next_is_ready() {
        // s_endpgm ; callees: s_setpc_b64 s[30:31]
        let main = Arc::new(Local(Arc::new(rdna::decode_program(&[0xbf81_0000]).unwrap())));
        let ret: &[u32] = &[0xbe80_201e];
        let id = (0x9137_0000_0000, 1, 0, 0);
        let (one, two) = ([(0x100i64, ret)], [(0x100i64, ret), (0x200, ret)]);
        assert!(version(id, 0x9137_0001, &main, &one, |_| ()).is_none());
        made(id, 0x9137_0001, &main.0, &one);
        assert_eq!(version(id, 0x9137_0001, &main, &one, |_| ()).unwrap().1, 0x9137_0001);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        assert_eq!(version(id, 0x9137_0002, &main, &two, move |_| wait.recv().unwrap()).unwrap().1, 0x9137_0001);
        // (Asked for once.)
        assert_eq!(version(id, 0x9137_0002, &main, &two, |_| panic!("made twice")).unwrap().1, 0x9137_0001);
        go.send(()).unwrap();
        let t = std::time::Instant::now();
        while !is_next(0x9137_0002) {
            assert!(t.elapsed().as_secs() < 20);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(version(id, 0x9137_0002, &main, &two, |_| ()).unwrap().1, 0x9137_0002);
        // Its pipeline compiles: the one before again. (A key no pipeline has.)
        assert!(wait_for(0x9137_0002, 0x9137_0000_0000_0003));
        assert_eq!(version(id, 0x9137_0002, &main, &two, |_| ()).unwrap().1, 0x9137_0001);
        runs(0x9137_0002);
        assert!(!is_next(0x9137_0002));
        assert_eq!(version(id, 0x9137_0002, &main, &two, |_| ()).unwrap().1, 0x9137_0002);
    }
}
