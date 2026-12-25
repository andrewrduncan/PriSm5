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

/// Per cache: [asked, past the equality test (generation changed since the entry), ring run
/// over, range touched, untouched, ns of those questions, ns of misses with the range untouched
/// (what the switch saves), ns of other misses for a changed generation]; ns sampled 1 in
/// `SAMPLE`, scaled.
static C: [[AtomicU64; 8]; 5] = [const { [const { AtomicU64::new(0) }; 8] }; 5];
const SAMPLE: u64 = 16;

pub fn on() -> bool {
    super::tune::map_range()
}

/// Cache `k` was asked.
#[inline]
pub fn asked(k: usize) {
    C[k][0].fetch_add(1, Relaxed);
}

/// What became of an entry's mappings (`judge`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    /// Made or confirmed at this generation.
    Same,
    /// Changes since, none over its ranges.
    Untouched,
    Touched,
    /// Changes since, more than the ring keeps.
    Overrun,
}

impl Verdict {
    /// Whether the entry may be used: the same generation; untouched only with the switch.
    pub fn keeps(self) -> bool {
        self == Verdict::Same || (self == Verdict::Untouched && on())
    }

    /// Whether its stamp moves on to `now` (also with the switch off: the counters' shadow).
    pub fn restamps(self) -> bool {
        self == Verdict::Untouched
    }
}

/// Cache `k`'s entry made or confirmed at generation `since`, asked at `now`: its ranges
/// (`mem::merged_ranges`: enclosing, sorted and merged). Counted, the question timed.
pub fn judge(k: usize, since: u64, now: u64, enclosing: (u64, u64), ranges: &[(u64, u64)]) -> Verdict {
    if since == now {
        return Verdict::Same;
    }
    let n = C[k][1].fetch_add(1, Relaxed);
    let t = (n % SAMPLE == 0).then(std::time::Instant::now);
    let v = match crate::mem::touched_since(since, now, enclosing, ranges) {
        crate::mem::Touch::No => Verdict::Untouched,
        crate::mem::Touch::Yes => Verdict::Touched,
        crate::mem::Touch::Overrun => Verdict::Overrun,
    };
    if let Some(t) = t {
        C[k][5].fetch_add(t.elapsed().as_nanos() as u64 * SAMPLE, Relaxed);
    }
    C[k][match v {
        Verdict::Overrun => 2,
        Verdict::Touched => 3,
        _ => 4,
    }]
    .fetch_add(1, Relaxed);
    v
}

/// `judge` for one range [a, a + n).
pub fn judge_one(k: usize, since: u64, now: u64, a: u64, n: u64) -> Verdict {
    let r = (a, a.saturating_add(n));
    judge(k, since, now, r, &[r])
}

/// A miss of cache `k` after verdict `v`, timed (sampled) until it is dropped.
pub struct MissTimer(usize, Verdict, Option<std::time::Instant>);

impl MissTimer {
    /// None unless `v` is a changed generation's.
    pub fn new(k: usize, v: Verdict) -> Option<MissTimer> {
        (v != Verdict::Same).then(|| MissTimer(k, v, (C[k][1].load(Relaxed) % SAMPLE == 0).then(std::time::Instant::now)))
    }
}

impl Drop for MissTimer {
    fn drop(&mut self) {
        if let Some(t) = self.2.take() {
            C[self.0][if self.1 == Verdict::Untouched { 6 } else { 7 }].fetch_add(t.elapsed().as_nanos() as u64 * SAMPLE, Relaxed);
        }
    }
}

/// The status line's part: per flip (empty while nothing was asked).
pub fn part(flips: u64) -> String {
    let f = flips.max(1) as f64;
    let rows: Vec<String> = (0..5)
        .filter(|&k| C[k][0].load(Relaxed) > 0)
        .map(|k| {
            let c: [u64; 8] = std::array::from_fn(|i| C[k][i].load(Relaxed));
            format!(
                "{} asked {:.0}, past the equality test {:.1} (ring run over {:.1}, range touched {:.1}, untouched {:.1}; the questions {:.3} ms), ms on misses: untouched {:.3}, others {:.3}",
                NAMES[k],
                c[0] as f64 / f,
                c[1] as f64 / f,
                c[2] as f64 / f,
                c[3] as f64 / f,
                c[4] as f64 / f,
                c[5] as f64 / 1e6 / f,
                c[6] as f64 / 1e6 / f,
                c[7] as f64 / 1e6 / f
            )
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
    use crate::mem::Touch;

    fn one(a: u64, n: u64) -> ((u64, u64), Vec<(u64, u64)>) {
        crate::mem::merged_ranges(std::iter::once((a, n)))
    }

    /// The ring's answer, by range: beside it untouched; over its first page, unmapped and mapped
    /// again inside it: touched; a change after `now` not yet; the ring run over: its own answer.
    #[test]
    fn a_change_counts_only_where_it_touches() {
        // (Addresses of its own: other tests note changes meanwhile.)
        let a = 0x7F66_0000_0000u64;
        let (e, r) = one(a + 0x10_0000, 0x1_0000);
        let g0 = crate::mem::note_change_for_test(a, a + 0x1000);
        let g1 = crate::mem::note_change_for_test(a + 0x11_0000, a + 0x12_0000);
        assert_eq!(crate::mem::touched_since(g0, g1, e, &r), Touch::No, "beside it, right after its end");
        let g2 = crate::mem::note_change_for_test(a + 0xF_0000, a + 0x10_1000);
        assert_eq!(crate::mem::touched_since(g1, g2, e, &r), Touch::Yes, "over its first page");
        assert_eq!(crate::mem::touched_since(g2, g2, e, &r), Touch::No, "nothing since");
        crate::mem::note_change_for_test(a + 0x10_8000, a + 0x10_9000);
        let g4 = crate::mem::note_change_for_test(a + 0x10_8000, a + 0x10_9000);
        assert_eq!(crate::mem::touched_since(g2, g4, e, &r), Touch::Yes, "unmapped and mapped again inside it");
        let g5 = crate::mem::note_change_for_test(a + 0x20_0000, a + 0x20_1000);
        let g6 = crate::mem::note_change_for_test(a + 0x10_0000, a + 0x10_1000);
        assert_eq!(crate::mem::touched_since(g4, g5, e, &r), Touch::No, "the touching change came after now");
        assert_eq!(crate::mem::touched_since(g4, g6, e, &r), Touch::Yes);
        let mut g = g6;
        for i in 0..::platform::guestmem::CHANGES_KEEP as u64 + 1 {
            g = crate::mem::note_change_for_test(a + 0x100_0000 + i * 0x1000, a + 0x100_1000 + i * 0x1000);
        }
        assert_eq!(crate::mem::touched_since(g6, g, e, &r), Touch::Overrun, "ring run over");
    }

    /// Many ranges: merged and sorted; a change in a gap between two of them, inside the enclosing
    /// range, touches none; one over the second does.
    #[test]
    fn ranges_are_merged_and_a_gap_is_untouched() {
        let a = 0x7F68_0000_0000u64;
        let (e, r) = crate::mem::merged_ranges([(a + 0x9000, 0x1000), (a, 0x2000), (a + 0x1800, 0x1000), (a + 0x5000, 0)].into_iter());
        assert_eq!(r, vec![(a, a + 0x2800), (a + 0x9000, a + 0xA000)]);
        assert_eq!(e, (a, a + 0xA000));
        let g0 = crate::mem::note_change_for_test(a + 0x10_0000, a + 0x10_1000);
        let g1 = crate::mem::note_change_for_test(a + 0x3000, a + 0x9000);
        assert_eq!(crate::mem::touched_since(g0, g1, e, &r), Touch::No, "in the gap");
        let g2 = crate::mem::note_change_for_test(a + 0x9FFF, a + 0xB000);
        assert_eq!(crate::mem::touched_since(g1, g2, e, &r), Touch::Yes, "over the second's last byte");
    }

    /// The verdicts and what they allow: an untouched entry is used only with the switch, but its
    /// stamp moves on either way; a run-over ring is its own verdict.
    #[test]
    fn verdicts_keep_and_restamp() {
        let a = 0x7F67_0000_0000u64;
        let g0 = crate::mem::note_change_for_test(a, a + 0x1000);
        let g1 = crate::mem::note_change_for_test(a + 0x5000, a + 0x6000);
        assert_eq!(judge_one(EXTENT, g1, g1, a + 0x5000, 0x10), Verdict::Same);
        let v = judge_one(EXTENT, g0, g1, a + 0x2000, 0x1000);
        assert_eq!(v, Verdict::Untouched);
        assert_eq!(v.keeps(), on());
        assert!(v.restamps());
        let t = judge_one(EXTENT, g0, g1, a + 0x5800, 0x10);
        assert_eq!(t, Verdict::Touched);
        assert!(!t.keeps() && !t.restamps());
        assert!(Verdict::Same.keeps() && !Verdict::Overrun.keeps());
    }
}
