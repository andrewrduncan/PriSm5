//! The pipeline store (`gpu::pcache`: Vulkan pipeline caches and binaries kept across runs)
//! without the Vulkan backend: the Metal backend's store (`hal::metal::store`: MSL, an
//! `MTLBinaryArchive` of GPU binaries and the keys built) answers the directory, what is stored
//! and the status line; the crash bookkeeping around driver compiles has nothing to track.
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

pub static CRASH_SKIPS: AtomicU64 = AtomicU64::new(0);
pub static WRITE_FAILS: AtomicU64 = AtomicU64::new(0);

/// How a pipeline is made (`exec::fastpipe`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CreateMode {
    Stored,
    Probe,
    Temporary,
}

/// A hash of SPIR-V words, part by part (the same as the Vulkan store's).
pub fn fingerprint(parts: &[&[u32]]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for p in parts {
        h = (h.rotate_left(5) ^ p.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        for &w in p.iter() {
            h = (h.rotate_left(5) ^ w as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    h
}

/// The code fingerprint of a pipeline made from translations.
pub fn translated_fingerprint(parts: &[&[u32]]) -> u64 {
    fingerprint(parts)
}

pub fn set_dir(dir: PathBuf) {
    crate::gpu::hal::metal::store::set_dir(dir);
}
pub fn set_read_only() {
    crate::gpu::hal::metal::store::set_read_only();
}
pub fn store_unwritable() -> bool {
    false
}
pub fn store_free_bytes() -> Option<u64> {
    None
}
pub fn store_full() -> bool {
    false
}
pub fn stored_cheap(kind: char, key: u64) -> bool {
    crate::gpu::hal::metal::store::stored(kind, key)
}
pub(crate) fn stored_for_precompile(kind: char, key: u64) -> bool {
    crate::gpu::hal::metal::store::stored(kind, key)
}
pub fn binary_counts() -> (u64, u64) {
    (0, 0)
}
pub fn play_counters() -> [u64; 6] {
    [0; 6]
}
pub fn reuse_report() -> serde_json::Value {
    serde_json::Value::Null
}
pub fn made_mix() -> (u64, u64) {
    (0, 0)
}
/// Pipelines being made now on any thread, from the shader's conversion to the GPU's code
/// ([`making`]; `crate::shaderprog`: one the command processor waits for counts too, and is what
/// holds the box up while the picture stands still).
pub fn compiling() -> u64 {
    ACTIVE.load(Ordering::Relaxed)
}

/// Those made on quiet threads ([`quiet_thread`]), which [`compiling`] leaves out.
pub fn compiling_quiet() -> u64 {
    QUIET_ACTIVE.load(Ordering::Relaxed)
}

/// Of [`compiling`], those Apple's compiler works on now ([`from_source`]): the others are loaded
/// from what an earlier start saved.
pub fn compiling_source() -> u64 {
    SOURCE_ACTIVE.load(Ordering::Relaxed)
}

/// Work of Apple's compiler, until dropped (a library's source, a pipeline no archive holds).
pub fn from_source() -> Making {
    let c = if QUIET.with(|q| q.get()) { &SOURCE_QUIET } else { &SOURCE_ACTIVE };
    c.fetch_add(1, Ordering::Relaxed);
    Making(c)
}

static SOURCE_ACTIVE: AtomicU64 = AtomicU64::new(0);
static SOURCE_QUIET: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static QUIET_ACTIVE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread's pipelines count apart: background work for later starts.
pub fn quiet_thread() {
    QUIET.with(|q| q.set(true));
}

/// A pipeline being made, until dropped (the Metal backend holds one around each).
pub struct Making(&'static AtomicU64);

pub fn making() -> Making {
    let c = if QUIET.with(|q| q.get()) { &QUIET_ACTIVE } else { &ACTIVE };
    c.fetch_add(1, Ordering::Relaxed);
    Making(c)
}

impl Drop for Making {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[test]
fn pipelines_being_made_are_counted() {
    // (Threads of their own: other tests make pipelines too, so only the quiet count is exact.)
    std::thread::spawn(|| {
        let m = making();
        assert!(compiling() >= 1);
        drop(m);
        quiet_thread();
        let before = compiling_quiet();
        let m = making();
        assert_eq!(compiling_quiet(), before + 1);
        drop(m);
        assert_eq!(compiling_quiet(), before);
    })
    .join()
    .unwrap();
}

/// Stored binaries are checked ahead of their use on Vulkan alone (`before_play`).
pub(super) fn checking_binaries() -> bool {
    false
}
pub fn status() -> String {
    crate::gpu::hal::metal::store::status()
}
pub fn background_process() {}
pub fn pb_check(_phase: &str) -> i32 {
    0
}

pub fn note_stepped_break() -> bool {
    false
}
pub fn crumb_report() -> Option<String> {
    None
}
pub fn sim_crash_now() -> bool {
    false
}
pub fn crashed_skip(_kind: char, _key: u64) -> bool {
    false
}
pub fn note_crash() {}
pub fn note_crash_suspect() {}
pub fn clear_crash_suspects() {}
pub fn clear_crash_suspects_keep_inflight() {}
