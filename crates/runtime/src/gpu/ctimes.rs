//! How long each program's pipelines took to make, kept across sessions and updates
//! (`compile-times.txt` beside the learned specs, `precompile::set_store`).
//!
//! `--precompile-all` and the background preparation make the longest first
//! (`compbench::work_list`), graphics pairs among compute: NBA's dearest pipelines are graphics
//! pairs of 24-28 s each on Windows, which came last when compute went first by code size. Kept
//! by the programs' code hashes, not by pipeline key, so a new translator version (a new store,
//! new keys) still knows which programs were the slow ones. A program's time is the longest of
//! its pipelines made from source (200 ms or more: those made from stored binaries take a
//! millisecond and change nothing).

use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;

/// A compute program (code hash, 0) or a graphics pair (vertex, pixel code hashes; 0: none).
type Key = (u64, u64);

const HEAD: &str = "DSTIMES1";
/// Times under this aren't kept (a pipeline from stored binaries, or a small one).
const MIN_MS: u32 = 200;

/// The keys the file held at the session's start (`made_again`).
static LOADED: std::sync::OnceLock<std::collections::HashSet<Key>> = std::sync::OnceLock::new();
/// This session's pipelines made from source (200 ms or more), and of them those whose programs
/// an earlier session had made too (`line`), and those of them graphics.
static MADE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The file, the times (loaded and since), and whether a write is due.
static STATE: std::sync::OnceLock<(std::path::PathBuf, Mutex<(HashMap<Key, u32>, bool)>, Condvar)> = std::sync::OnceLock::new();

/// The file's times: a head, `c <code> <ms>` / `g <vertex> <pixel> <ms>` lines, an end line with
/// the count and a hash of the lines; anything else (torn, old) is none.
fn parse(text: &str) -> HashMap<Key, u32> {
    let mut lines: Vec<&str> = text.lines().collect();
    let Some(end) = lines.pop() else { return HashMap::new() };
    if lines.first() != Some(&HEAD) {
        return HashMap::new();
    }
    let body = &lines[1..];
    let mut m = HashMap::new();
    for l in body {
        let w: Vec<&str> = l.split(' ').collect();
        let hex = |s: &str| u64::from_str_radix(s, 16).ok();
        let (k, ms) = match w.as_slice() {
            ["c", c, ms] => ((hex(c), Some(0)), ms.parse::<u32>().ok()),
            ["g", v, p, ms] => ((hex(v), hex(p)), ms.parse::<u32>().ok()),
            _ => return HashMap::new(),
        };
        let (Some(a), Some(b), Some(ms)) = (k.0, k.1, ms) else { return HashMap::new() };
        m.insert((a, b), ms);
    }
    if end != format!("end {} {:016x}", body.len(), hash(body.iter().copied())) {
        return HashMap::new();
    }
    m
}

fn hash<'a>(lines: impl Iterator<Item = &'a str>) -> u64 {
    lines.flat_map(|l| l.bytes().chain([b'\n'])).fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// The compute entries are written as `c` lines: a graphics pair always has a vertex stage, and
/// a compute key's second half is 0, which no vertex hash is (`program_hash` of real code).
fn encode(m: &HashMap<Key, u32>) -> String {
    let mut e: Vec<_> = m.iter().collect();
    e.sort_unstable();
    let body: Vec<String> = e.iter().map(|((a, b), ms)| if *b == 0 { format!("c {a:016x} {ms}") } else { format!("g {a:016x} {b:016x} {ms}") }).collect();
    format!("{HEAD}\n{}end {} {:016x}\n", body.iter().map(|l| format!("{l}\n")).collect::<String>(), body.len(), hash(body.iter().map(|l| l.as_str())))
}

/// Opens the file (`compile-times.txt` in `dir`; once, at startup).
pub fn open(dir: &std::path::Path) {
    let path = dir.join("compile-times.txt");
    let m = std::fs::read_to_string(&path).map(|t| parse(&t)).unwrap_or_default();
    let _ = LOADED.set(m.keys().copied().collect());
    if STATE.set((path, Mutex::new((m, false)), Condvar::new())).is_ok() {
        let _ = std::thread::Builder::new().name("compile-times".into()).spawn(writer);
    }
}

/// Writes the file when times were added: a new file renamed over the old one, at most every
/// 5 s, off the threads that make pipelines.
fn writer() {
    let Some((path, m, cv)) = STATE.get() else { return };
    loop {
        let text = {
            let mut g = m.lock();
            while !g.1 {
                cv.wait(&mut g);
            }
            g.1 = false;
            encode(&g.0)
        };
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, path)).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
}

fn note(k: Key, ms: u128) {
    let Some((_, m, cv)) = STATE.get() else { return };
    let ms = ms.min(u32::MAX as u128) as u32;
    if ms < MIN_MS || k.0 == 0 {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    MADE[0].fetch_add(1, Relaxed);
    if LOADED.get().is_some_and(|l| l.contains(&k)) {
        MADE[1].fetch_add(1, Relaxed);
        if k.1 != 0 {
            MADE[2].fetch_add(1, Relaxed);
        }
    }
    let mut g = m.lock();
    let t = g.0.entry(k).or_insert(0);
    if ms > *t {
        *t = ms;
        g.1 = true;
        cv.notify_one();
    }
}

/// A compute pipeline of the program with code hash `code` took `ms`.
pub fn note_compute(code: u64, ms: u128) {
    note((code, 0), ms);
}

/// A graphics pipeline of the vertex and pixel programs with these code hashes (pixel 0: none)
/// took `ms`.
pub fn note_gfx(vs: u64, ps: u64, ms: u128) {
    note((vs, if ps == 0 { 1 } else { ps }), ms);
}

fn get(k: Key) -> u32 {
    STATE.get().and_then(|(_, m, _)| m.lock().0.get(&k).copied()).unwrap_or(0)
}

/// The longest a compute pipeline of program `code` took (0: none kept).
pub fn compute_ms(code: u64) -> u32 {
    get((code, 0))
}

/// The longest a graphics pipeline of the pair took (0: none kept).
pub fn gfx_ms(vs: u64, ps: u64) -> u32 {
    get((vs, if ps == 0 { 1 } else { ps }))
}

/// Status line part: what a preparation (or the store) didn't serve this session ("" while none).
/// Pipelines served from stored binaries are on the binaries' line.
pub fn line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [n, again, gfx] = std::array::from_fn(|k| MADE[k].load(Relaxed));
    if n == 0 {
        return String::new();
    }
    format!("    pipelines made from source (200 ms or more): {n}, of them {again} of programs an earlier session made too ({gfx} graphics pairs): made again, under another spec or mask, or not prepared\n")
}

/// The order to make `n` items in: those with a kept time first, the longest first, the rest
/// as they were (stable), whatever their kind.
pub fn order(times: &[u32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..times.len()).collect();
    o.sort_by_key(|&i| std::cmp::Reverse(times[i]));
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What was written is read back (a graphics pair without a pixel stage too); torn or
    /// changed text is none; the order puts kept times first, longest first, graphics among
    /// compute, and keeps the rest as it was.
    #[test]
    fn compile_times_are_kept_and_order_the_preparation() {
        let m = HashMap::from([((0xaa, 0), 1500), ((0xbb, 0xcc), 24504), ((0xdd, 1), 300)]);
        let t = encode(&m);
        assert_eq!(parse(&t), m);
        for cut in 0..t.len() - 1 {
            assert!(parse(&t[..cut]).is_empty(), "torn at {cut}");
        }
        assert!(parse(&t.replace("24504", "24505")).is_empty());
        assert_eq!(order(&[0, 1500, 0, 24504, 300, 0]), [3, 1, 4, 0, 2, 5]);
    }
}
