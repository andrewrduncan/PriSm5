//! Diagnosis: what changes the guest's mappings (each change empties what is kept while the
//! mappings stand), and the walks over all of them such changes and requests make.

use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The walks: `find_free`, `direct_release_ranges`, the section index built.
pub const WALKS: [&str; 3] = ["free address looked for", "aliases of physical memory looked for", "section index built"];
static WALKED: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];

/// Counts walk `k` and its time until dropped.
pub struct Walk(usize, Instant);

impl Walk {
    pub fn new(k: usize) -> Self {
        Self(k, Instant::now())
    }
}

impl Drop for Walk {
    fn drop(&mut self) {
        WALKED[self.0][0].fetch_add(1, Relaxed);
        WALKED[self.0][1].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
    }
}

#[derive(Default, Clone, Copy)]
struct Sum {
    calls: u64,
    bytes: u64,
    /// Calls that left every mapping in the range as it was.
    same: u64,
    /// The size of the last one.
    last: u64,
}

type Key = (&'static str, &'static str, u32, String);
static CHANGED: parking_lot::Mutex<Option<HashMap<Key, Sum>>> = parking_lot::Mutex::new(None);

fn thread_name() -> String {
    #[cfg(target_os = "linux")]
    {
        let mut b = [0u8; 16];
        // SAFETY: PR_GET_NAME writes at most 16 bytes, with the terminating zero.
        if unsafe { libc::prctl(libc::PR_GET_NAME, b.as_mut_ptr()) } == 0 {
            let n = b.iter().position(|&c| c == 0).unwrap_or(16);
            return String::from_utf8_lossy(&b[..n]).into_owned();
        }
    }
    std::thread::current().name().unwrap_or("?").to_string()
}

/// A change `what` of `size` bytes asked for at `by`; `same`: it leaves everything as it was.
pub fn changed(what: &'static str, by: &'static Location<'static>, size: u64, same: bool) {
    let key = (what, by.file(), by.line(), thread_name());
    let mut g = CHANGED.lock();
    let m = g.get_or_insert_default();
    if m.len() >= 512 && !m.contains_key(&key) {
        return;
    }
    let s = m.entry(key).or_default();
    s.calls += 1;
    s.bytes += size;
    s.same += same as u64;
    s.last = size;
}

/// Status part (sums since the start: two reports' difference over their flips).
pub fn line() -> String {
    let walks: Vec<String> = WALKS.iter().zip(&WALKED).map(|(n, w)| format!("{n} {} times, {} us", w[0].load(Relaxed), w[1].load(Relaxed) / 1000)).collect();
    let mut v: Vec<(Key, Sum)> = CHANGED.lock().as_ref().map_or_else(Vec::new, |m| m.iter().map(|(k, s)| (k.clone(), *s)).collect());
    v.sort_by_key(|x| std::cmp::Reverse(x.1.calls));
    let list: Vec<String> = v
        .iter()
        .take(24)
        .map(|((what, file, line, thread), s)| format!("{what} {file}:{line} thread '{thread}': {} calls, {} KiB, {} of them no change, last {} KiB", s.calls, s.bytes >> 10, s.same, s.last >> 10))
        .collect();
    format!("    walks over all mappings: {}; mapping calls: {}\n", walks.join(", "), list.join(" | "))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_change_is_counted_by_its_caller() {
        let by = std::panic::Location::caller();
        super::changed("test", by, 4096, false);
        super::changed("test", by, 8192, true);
        let l = super::line();
        assert!(l.contains(&format!("test {}:{}", by.file(), by.line())) && l.contains("2 calls, 12 KiB, 1 of them no change, last 8 KiB"), "{l}");
    }
}
