//! `tune map_range`: caches that were kept only while no guest mapping changed anywhere
//! (`mem::MAP_GEN`) kept while no change touched the ranges their answer rests on
//! (`mem::touched_since`, over the ring of the latest changes). NBA's play changes mappings ~41
//! times a flip, and each change emptied these in every recorder (2026-12-25).
//!
//! An entry carries the generation it was made or last confirmed at; asked at generation `now`
//! (read before the mappings are looked at: a change under way is a change), it holds when `now`
//! is its own, or, with the switch, when no change since touched its ranges; it is then stamped
//! with `now`, so the next question is one comparison. Counted at either setting, so that the
//! switch's worth shows before it is turned on.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `holes::mapped_extent`'s answers.
pub const EXTENT: usize = 0;
/// `holes::guest_mapped_behind`'s answers.
pub const BEHIND: usize = 1;
/// The front-end-2 placement memo (`Exec::fe2_place`).
pub const PLACE: usize = 2;
/// A reused preparation's check of the words it read (`shaders::compare_words`).
pub const WORDS: usize = 3;
/// The last draw's preparation, reused (`Draw::prepare`; macOS only).
#[cfg_attr(not(gpu_metal), allow(dead_code))]
pub const LAST_DRAW: usize = 4;
const NAMES: [&str; 5] = ["mapped lengths", "mapped behind", "placements", "reused preparations' words", "last draw's preparation"];

/// Per cache: [asked, generation changed since the entry, of those a change touched its ranges,
/// ns spent on misses for a changed generation (sampled 1 in `SAMPLE`, scaled)].
static C: [[AtomicU64; 4]; 5] = [const { [const { AtomicU64::new(0) }; 4] }; 5];
const SAMPLE: u64 = 16;

pub fn on() -> bool {
    super::tune::map_range()
}

/// Cache `k` was asked.
#[inline]
pub fn asked(k: usize) {
    C[k][0].fetch_add(1, Relaxed);
}

/// Whether cache `k`'s entry made or confirmed at generation `since` holds at `now`: the same
/// generation, or (switch on) no change since touched `ranges` (address, length). Counted.
pub fn holds(k: usize, since: u64, now: u64, ranges: impl Iterator<Item = (u64, u64)> + Clone) -> bool {
    if since == now {
        return true;
    }
    C[k][1].fetch_add(1, Relaxed);
    let touched = crate::mem::touched_since(since, now, ranges);
    if touched {
        C[k][2].fetch_add(1, Relaxed);
    }
    !touched && on()
}

/// A miss of cache `k` for a changed generation begins: timed one in `SAMPLE`.
#[inline]
pub fn miss_begin(k: usize) -> Option<std::time::Instant> {
    (C[k][1].load(Relaxed) % SAMPLE == 0).then(std::time::Instant::now)
}

/// A miss timed by `miss_begin` ended.
#[inline]
pub fn miss_end(k: usize, t: Option<std::time::Instant>) {
    if let Some(t) = t {
        C[k][3].fetch_add(t.elapsed().as_nanos() as u64 * SAMPLE, Relaxed);
    }
}

/// A miss of cache `k` for a changed generation, timed (sampled) until it is dropped.
pub struct MissTimer(usize, Option<std::time::Instant>);

impl MissTimer {
    pub fn new(k: usize) -> MissTimer {
        MissTimer(k, miss_begin(k))
    }
}

impl Drop for MissTimer {
    fn drop(&mut self) {
        miss_end(self.0, self.1.take());
    }
}

/// The status line's part: per flip (empty while nothing was asked).
pub fn part(flips: u64) -> String {
    let f = flips.max(1) as f64;
    let rows: Vec<String> = (0..5)
        .filter(|&k| C[k][0].load(Relaxed) > 0)
        .map(|k| {
            let c: [u64; 4] = std::array::from_fn(|i| C[k][i].load(Relaxed));
            format!("{} asked {:.0}, generation changed {:.1}, range touched {:.1}, {:.3} ms on misses", NAMES[k], c[0] as f64 / f, c[1] as f64 / f, c[2] as f64 / f, c[3] as f64 / 1e6 / f)
        })
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    format!("; caches over mapping changes, a flip (`tune map_range` {}): {}", if on() { "on" } else { "off" }, rows.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ring's answer, by range: beside it kept; in it, at its edge, unmapped and mapped again
    /// at the same address: touched; the ring run over: touched.
    #[test]
    fn a_change_counts_only_where_it_touches() {
        // (Addresses of its own: other tests note changes meanwhile.)
        let a = 0x7F66_0000_0000u64;
        let r = [(a + 0x10_0000, 0x1_0000u64)];
        let g0 = crate::mem::note_change_for_test(a, a + 0x1000);
        let g1 = crate::mem::note_change_for_test(a + 0x11_0000, a + 0x12_0000);
        assert!(!crate::mem::touched_since(g0, g1, r.iter().copied()), "beside it, right after its end");
        let g2 = crate::mem::note_change_for_test(a + 0xF_0000, a + 0x10_1000);
        assert!(crate::mem::touched_since(g1, g2, r.iter().copied()), "over its first page");
        assert!(!crate::mem::touched_since(g2, g2, r.iter().copied()), "nothing since");
        let g3 = crate::mem::note_change_for_test(a + 0x10_8000, a + 0x10_9000);
        let g4 = crate::mem::note_change_for_test(a + 0x10_8000, a + 0x10_9000);
        assert!(crate::mem::touched_since(g2, g4, r.iter().copied()), "unmapped and mapped again inside it");
        assert!(g3 < g4);
        // A change after `now` (read before the look) is the next question's.
        let g5 = crate::mem::note_change_for_test(a + 0x20_0000, a + 0x20_1000);
        let g6 = crate::mem::note_change_for_test(a + 0x10_0000, a + 0x10_1000);
        assert!(!crate::mem::touched_since(g4, g5, r.iter().copied()), "the touching change came after now");
        assert!(crate::mem::touched_since(g4, g6, r.iter().copied()));
        // More changes than the ring keeps: unknown, so touched.
        let mut g = g5;
        for i in 0..::platform::guestmem::CHANGES_KEEP as u64 + 1 {
            g = crate::mem::note_change_for_test(a + 0x100_0000 + i * 0x1000, a + 0x100_1000 + i * 0x1000);
        }
        assert!(crate::mem::touched_since(g5, g, r.iter().copied()), "ring run over");
    }

    /// Off, a changed generation misses whatever the ranges; counted either way.
    #[test]
    fn off_it_misses_at_any_change_and_counts() {
        let a = 0x7F67_0000_0000u64;
        let g0 = crate::mem::note_change_for_test(a, a + 0x1000);
        let g1 = crate::mem::note_change_for_test(a + 0x5000, a + 0x6000);
        let before = C[EXTENT][1].load(Relaxed);
        assert!(holds(EXTENT, g1, g1, std::iter::empty()));
        assert_eq!(holds(EXTENT, g0, g1, [(a + 0x2000, 0x1000)].into_iter()), on());
        assert!(!holds(EXTENT, g0, g1, [(a + 0x5800, 0x10)].into_iter()));
        assert!(C[EXTENT][1].load(Relaxed) >= before + 2);
    }
}
