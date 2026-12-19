//! Image residency (`tune residency`; docs/design/texture-residency.md): the rules, without the
//! cache itself (`images::stream` walks and drops). Video memory keeps a headroom in bytes, by how
//! fast images are made, and each flip drops what is missing to it: first what the title itself
//! let go of, then the longest unused.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MIB: u64 = 1 << 20;
/// The least and the most headroom (the most also an eighth of the budget).
const HEADROOM: (u64, u64) = (256 * MIB, 1024 * MIB);
/// What one flip drops at most: bytes, bytes with under half the headroom left, images.
const A_FLIP: (u64, u64) = (64 * MIB, 256 * MIB);
pub const A_FLIP_IMAGES: usize = 256;
/// The cache is walked for candidates this often, ms.
pub const WALK_MS: u64 = 250;
/// Flips an image must have gone unused to be dropped.
pub const KEEP_FLIPS: u64 = 3;
/// The flips unused a texture must have gone at the most (`keep_flips`), as seconds.
pub const KEEP_MOST_S: u64 = 10;
/// How often `keep_flips` looks at what came back, ms.
pub const KEEP_EVERY_MS: u64 = 2000;

/// The flips unused a texture must have gone to be dropped, from `keep`, by [dropped, made again
/// within `AGAIN_MS`] in the last `KEEP_EVERY_MS` (`short`) and, every `AGAIN_MS`, in the last
/// `AGAIN_MS` (`long`): twice as long while half or more of the short window's come back (the
/// frames' set does not fit: dropping it only uploads it again); back by a quarter only when the
/// long window, which has seen its drops come back or not, had under a tenth come back. Held
/// otherwise, and with too few drops to tell (none: nothing learnt, the room is kept by
/// `note_pressure`). Between `KEEP_FLIPS` and `most`.
pub fn keep_flips(keep: u64, short: [u64; 2], long: Option<[u64; 2]>, most: u64) -> u64 {
    let most = most.max(KEEP_FLIPS);
    let k = if short[0] >= 8 && short[1] * 2 >= short[0] {
        keep * 2
    } else if long.is_some_and(|[d, a]| d >= 8 && a * 10 < d) {
        keep - keep / 4
    } else {
        keep
    };
    k.clamp(KEEP_FLIPS, most)
}
/// The textures the age rule dropped (`Class::Rewritten`, `Unused`: not what the title unmapped or
/// superseded, nor what went for the driver), in cohorts of `KEEP_EVERY_MS` by when they went:
/// [start ms, dropped, made again within `AGAIN_MS`, counted for a rise]. A return is put to the
/// cohort its drop was in (Codex C32): a cohort tells whether to keep longer as soon as half of it
/// is back, and whether to keep shorter only once all of it had `AGAIN_MS` to come back.
pub struct Cohorts(std::collections::VecDeque<[u64; 4]>);

impl Cohorts {
    pub const fn new() -> Self {
        Self(std::collections::VecDeque::new())
    }

    /// A texture the age rule dropped at `ms`.
    pub fn dropped(&mut self, ms: u64) {
        let start = ms - ms % KEEP_EVERY_MS;
        match self.0.back_mut() {
            Some(c) if c[0] == start => c[1] += 1,
            _ => self.0.push_back([start, 1, 0, 0]),
        }
    }

    /// One dropped at `at` made again at `now`.
    pub fn back(&mut self, at: u64, now: u64) {
        if now.saturating_sub(at) > AGAIN_MS {
            return;
        }
        let start = at - at % KEEP_EVERY_MS;
        if let Some(c) = self.0.iter_mut().find(|c| c[0] == start) {
            c[2] += 1;
        }
    }

    /// At `now`: [dropped, back] of the cohorts not yet counted for a rise in which half or more
    /// are back already (`keep_flips`' `short`), and of the cohorts whose returns are all in,
    /// which are forgotten (its `long`, None without any).
    pub fn verdict(&mut self, now: u64) -> ([u64; 2], Option<[u64; 2]>) {
        let mut early = [0, 0];
        for c in self.0.iter().filter(|c| c[3] == 0) {
            early = [early[0] + c[1], early[1] + c[2]];
        }
        let mut long = None::<[u64; 2]>;
        while let Some(c) = self.0.front().filter(|c| now >= c[0] + KEEP_EVERY_MS + AGAIN_MS) {
            let l = long.get_or_insert([0, 0]);
            *l = [l[0] + c[1], l[1] + c[2]];
            self.0.pop_front();
        }
        (early, long)
    }

    /// The cohorts `verdict` counted made the keep longer: not counted for a rise again.
    pub fn risen(&mut self) {
        self.0.iter_mut().for_each(|c| c[3] = 1);
    }
}

/// The age rule's cohorts (`Cohorts`), kept by `images::stream` and its drops.
pub static COHORTS: parking_lot::Mutex<Cohorts> = parking_lot::Mutex::new(Cohorts::new());

/// How long textures merely unused are kept once `churning`, ms; then tried again.
pub const CHURN_PAUSE_MS: u64 = 60_000;
/// Times `churning` began a pause (the log).
pub static CHURN_PAUSES: AtomicU64 = AtomicU64::new(0);

/// Whether dropping textures only uploads them again: kept about as long as may be (`keep` at three
/// quarters of `most` or more: doubling from below need not land on `most`, rs5-on-8g stopped at
/// 384 of 430) and still half or more of the `short` window's drops came back (DeS at 8 GB: 69 %
/// at 10 s).
pub fn churning(keep: u64, most: u64, short: [u64; 2]) -> bool {
    keep * 4 >= most.max(KEEP_FLIPS) * 3 && short[0] >= 8 && short[1] * 2 >= short[0]
}

/// A texture written over whole since its last use goes before others only after this many seconds
/// unused: one the title rewrites every frame is as often found written over.
pub const REWRITTEN_S: u64 = 1;
/// The ages the log counts the textures in use by: flips, then seconds.
pub const IN_USE: ([u64; 3], [u64; 2]) = ([2, 10, 30], [1, 5]);
/// A texture made again within this time of being dropped counts as dropped in vain, ms.
pub const AGAIN_MS: u64 = 10_000;

/// Why an image goes, in this order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Class {
    /// A texture whose guest bytes the title unmapped: goes whatever the room.
    Unmapped = 0,
    /// A texture written over whole since its last use.
    Rewritten = 1,
    /// An image the GPU wrote, its memory written as another since (`Images::superseded`).
    Superseded = 2,
    /// The longest unused texture.
    Unused = 3,
}

/// Render and storage targets have no stand-in (`images::standin`): the headroom keeps the
/// largest made within `TARGET_MS` free for them, `TARGET_MAX` at most.
const TARGET_MS: u64 = 60_000;
const TARGET_MAX: u64 = 256 * MIB;
/// [the largest target made lately, bytes; when, ms].
static TARGET: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A render or storage target of `bytes` was made at `ms`.
pub fn target_made(bytes: u64, ms: u64) {
    let at = TARGET[1].load(Relaxed);
    if bytes >= TARGET[0].load(Relaxed) || ms > at + TARGET_MS {
        TARGET[0].store(bytes.min(TARGET_MAX), Relaxed);
        TARGET[1].store(ms, Relaxed);
    }
}

/// The room kept for targets at `ms` (`target_made`), bytes.
pub fn target_reserve(ms: u64) -> u64 {
    if ms <= TARGET[1].load(Relaxed) + TARGET_MS { TARGET[0].load(Relaxed) } else { 0 }
}

/// The headroom for `busiest` bytes of images made in a second, when a dropped image's memory
/// comes free after `free_ms`, of `budget` bytes: twice what is made in that time.
pub fn headroom(busiest: u64, free_ms: u64, budget: u64) -> u64 {
    let most = HEADROOM.1.min(budget / 8);
    (busiest.saturating_mul(2) / 1000).saturating_mul(free_ms).clamp(HEADROOM.0.min(most), most)
}

/// The bytes to drop this flip, with `room` free and `dying` dropped but not free yet.
pub fn due(room: u64, dying: u64, headroom: u64) -> u64 {
    let missing = headroom.saturating_sub(room.saturating_add(dying));
    missing.min(if room < headroom / 2 { A_FLIP.1 } else { A_FLIP.0 })
}

/// The room for new images: what the budget leaves, and of the memory freed images left behind what
/// `holds` an image of the size made lately. Half of that memory counts however cut up it is: past
/// that more dropped textures would add holes and no room.
pub fn room(left: u64, idle: u64, holds: u64) -> u64 {
    left + holds.min(idle).max(idle / 2)
}

/// What the driver must have left for what uses no hole in a slab (the mirror's blocks, batch slots,
/// large images), bytes.
pub const LEFT: u64 = 256 * MIB;
/// Memory is freed for the driver at most this often, ms: a slab given back can be taken again by
/// the next slab, and emptying one after the other must not become a wheel.
pub const LEFT_MS: u64 = 1000;

/// The slabs that may be emptied, of (its number, its images' bytes, whether all of them may go):
/// the least used first.
pub fn emptiest(slabs: impl Iterator<Item = (u32, u64, bool)>) -> Vec<(u32, u64)> {
    let mut v: Vec<(u32, u64)> = slabs.filter(|s| s.2).map(|s| (s.0, s.1)).collect();
    v.sort_unstable_by_key(|s| (s.1, s.0));
    v
}

/// How long a dropped image's memory takes to come free, by the time between flips: about three
/// flips (the batches in flight), 250 ms to 1 s.
pub fn free_ms(flip_ms: u64) -> u64 {
    (3 * flip_ms).clamp(250, 1000)
}

/// Bytes of images made in video memory, by second.
pub struct Rate {
    secs: [u64; 10],
    at: u64,
    seen: u64,
}

static MADE: AtomicU64 = AtomicU64::new(0);
/// The size half of the bytes made lately came in or more, about: their mean by bytes, averaged.
static SIZE: AtomicU64 = AtomicU64::new(0);

/// An image of `bytes` was made in video memory. (Under the image cache's lock.)
pub fn made(bytes: u64) {
    MADE.fetch_add(bytes, Relaxed);
    SIZE.store(mean_by_bytes(SIZE.load(Relaxed), bytes), Relaxed);
}

/// `mean` after `bytes` more: moved towards it by its share of 256 MiB.
fn mean_by_bytes(mean: u64, bytes: u64) -> u64 {
    let w = bytes.min(256 * MIB);
    ((mean as u128 * (256 * MIB - w) as u128 + bytes as u128 * w as u128) / (256 * MIB) as u128) as u64
}

/// The size of the images made lately, by bytes (`made`).
pub fn size() -> u64 {
    SIZE.load(Relaxed)
}

impl Rate {
    pub const fn new() -> Self {
        Rate { secs: [0; 10], at: 0, seen: 0 }
    }

    /// The busiest of the last ten seconds, at `ms`.
    pub fn busiest(&mut self, ms: u64) -> u64 {
        self.note(ms, MADE.load(Relaxed))
    }

    fn note(&mut self, ms: u64, made: u64) -> u64 {
        let sec = ms / 1000;
        if sec > self.at {
            for s in self.at + 1..=sec.min(self.at + 10) {
                self.secs[(s % 10) as usize] = 0;
            }
            // (More than ten seconds later all of them are empty, whichever were cleared.)
            self.at = sec;
        }
        self.secs[(self.at % 10) as usize] += made.saturating_sub(self.seen);
        self.seen = made;
        self.secs.iter().copied().max().unwrap_or(0)
    }
}

/// The failed last tries for an image (`images::create_in`) are at least this far apart, ms, unless
/// memory came free: with none left every draw asks.
pub const RETRY_MS: u64 = 20;
/// Before a last try dropped images are freed at most this often, ms.
pub const REAP_MS: u64 = 2;

/// The failed last tries: for `RETRY_MS` after one images of that size and more get none.
pub struct Window {
    at: u64,
    size: u64,
}

impl Window {
    pub const fn new() -> Self {
        Window { at: 0, size: u64::MAX }
    }

    pub fn refuses(&self, ms: u64, bytes: u64) -> bool {
        ms < self.at + RETRY_MS && bytes >= self.size
    }

    /// One of `bytes` failed at `ms`.
    pub fn failed(&mut self, ms: u64, bytes: u64) {
        self.size = if ms < self.at + RETRY_MS { self.size.min(bytes) } else { bytes };
        self.at = ms;
    }
}
/// For the log: [images refused and tried once more in the same call, made then].
pub static RETRIED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The longest freeing before a last try, us, since the last line.
pub static REAP_US: AtomicU64 = AtomicU64::new(0);

/// For the log: [textures with memory of their own dropped for the driver, slabs emptied for it],
/// and the flips that did not get the cache.
pub static FOR_DRIVER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub static BUSY: AtomicU64 = AtomicU64::new(0);

/// For the log: [dropped by class ..4], their bytes, dropped in vain (`AGAIN_MS`), flips that found
/// nothing to drop, the longest hold of the cache's lock (us, since the last line).
pub static DROPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub static BYTES: AtomicU64 = AtomicU64::new(0);
pub static AGAIN: AtomicU64 = AtomicU64::new(0);
pub static EMPTY: AtomicU64 = AtomicU64::new(0);
pub static HELD_US: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn textures_are_kept_longer_while_they_come_back() {
        assert_eq!(keep_flips(3, [100, 89], None, 600), 6, "most came back");
        assert_eq!(keep_flips(400, [100, 89], None, 600), 600, "at most");
        assert_eq!(keep_flips(40, [100, 5], None, 600), 40, "few came back so far: their returns are still to come");
        assert_eq!(keep_flips(40, [100, 5], Some([100, 5]), 600), 30, "few came back in 10 s");
        assert_eq!(keep_flips(40, [0, 0], Some([0, 0]), 600), 40, "nothing dropped: held (rs2-on-8g eased back to 6 so)");
        assert_eq!(keep_flips(40, [100, 30], Some([100, 30]), 600), 40, "between");
        assert_eq!(keep_flips(3, [4, 4], None, 600), 3, "too few to tell");
    }

    /// Codex C32: drops late in a window, returns after it, returns with no new drops.
    #[test]
    fn returns_count_for_the_cohort_they_were_dropped_in() {
        let mut c = Cohorts::new();
        (0..100).for_each(|_| c.dropped(1_950));
        assert_eq!(c.verdict(2_000), ([100, 0], None), "none back yet: no verdict to keep shorter");
        (0..90).for_each(|_| c.back(1_950, 3_000));
        let (early, long) = c.verdict(4_000);
        assert_eq!((early, long), ([100, 90], None), "back with no new drops: theirs");
        assert_eq!(keep_flips(10, early, long, 600), 20);
        c.risen();
        assert_eq!(c.verdict(6_000).0, [0, 0], "counted for one rise only");
        c.back(1_950, 13_000);
        assert_eq!(c.verdict(11_999).1, None, "not all of it in before 12 s");
        assert_eq!(c.verdict(12_000).1, Some([100, 90]), "then whole, and forgotten");
        assert_eq!(c.verdict(14_000), ([0, 0], None));
    }

    #[test]
    fn a_cohort_that_did_not_come_back_keeps_shorter_once_matured() {
        let mut c = Cohorts::new();
        (0..50).for_each(|_| c.dropped(5_000));
        c.back(5_000, 5_500);
        let (early, long) = c.verdict(9_000);
        assert_eq!(keep_flips(40, early, long, 600), 40, "young: held");
        let (early, long) = c.verdict(16_000);
        assert_eq!(long, Some([50, 1]));
        assert_eq!(keep_flips(40, early, long, 600), 30);
        c.back(5_000, 30_000);
    }

    #[test]
    fn churning_is_kept_as_long_as_may_be_and_still_back() {
        assert!(churning(600, 600, [20, 14]), "at most and most back");
        assert!(!churning(300, 600, [20, 14]), "may still be kept longer");
        assert!(churning(384, 430, [29, 20]), "doubled to near the most (rs5-on-8g)");
        assert!(!churning(600, 600, [20, 4]), "few back");
        assert!(!churning(600, 600, [4, 4]), "too few to tell");
    }

    #[test]
    fn the_targets_room_is_the_largest_of_the_last_minute() {
        // (The only test of `TARGET`: its times are its own.)
        target_made(64 * MIB, 1_000);
        target_made(32 * MIB, 2_000);
        assert_eq!(target_reserve(2_000), 64 * MIB);
        target_made(1 << 40, 3_000);
        assert_eq!(target_reserve(3_000), TARGET_MAX);
        assert_eq!(target_reserve(3_000 + TARGET_MS + 1), 0);
        target_made(8 * MIB, 3_000 + TARGET_MS + 1);
        assert_eq!(target_reserve(3_000 + TARGET_MS + 1), 8 * MIB);
    }

    #[test]
    fn headroom_follows_the_rate_within_bounds() {
        assert_eq!(headroom(0, 250, 16 << 30), 256 * MIB);
        assert_eq!(headroom(1000 * MIB, 250, 16 << 30) / MIB, 500, "twice a quarter of a second's");
        assert_eq!(headroom(8 << 30, 1000, 16 << 30), 1024 * MIB);
        assert_eq!(headroom(8 << 30, 1000, 4 << 30), 512 * MIB, "an eighth of a small card");
        assert_eq!(headroom(0, 250, 1 << 30), 128 * MIB);
        assert_eq!(headroom(0, 250, 0), 0);
    }

    #[test]
    fn a_flip_drops_what_is_missing_and_no_more() {
        let h = 512 * MIB;
        assert_eq!(due(h, 0, h), 0);
        assert_eq!(due(h - 10 * MIB, 0, h), 10 * MIB);
        assert_eq!(due(300 * MIB, 0, h), 64 * MIB);
        assert_eq!(due(0, 0, h), 256 * MIB, "under half of it: more at once");
        assert_eq!(due(0, 500 * MIB, h), 12 * MIB, "what is on its way out counts");
        assert_eq!(due(0, 2 * h, h), 0);
    }

    #[test]
    fn holes_count_as_room_where_images_fit() {
        assert_eq!(room(100, 0, 0), 100);
        assert_eq!(room(100, 1000, 900), 1000);
        assert_eq!(room(100, 1000, 10), 600, "cut up: half");
    }

    #[test]
    fn the_least_used_slab_that_can_go_is_emptied() {
        assert_eq!(emptiest([(0, 90, true), (1, 10, false), (2, 40, true), (3, 40, true)].into_iter()), [(2, 40), (3, 40), (0, 90)]);
        assert!(emptiest([(0, 90, false)].into_iter()).is_empty());
    }

    #[test]
    fn a_large_image_that_fails_keeps_no_small_one_from_its_last_try() {
        let mut w = Window::new();
        assert!(!w.refuses(1000, 1 << 30));
        w.failed(1000, MIB);
        assert!(w.refuses(1010, 2 * MIB) && w.refuses(1010, MIB) && !w.refuses(1010, 4096));
        w.failed(1015, 4096);
        assert!(w.refuses(1034, 4096) && !w.refuses(1035, 4096));
        w.failed(1040, MIB);
        assert!(!w.refuses(1041, 4096), "a new window has its own size");
    }

    #[test]
    fn the_size_is_that_of_most_bytes() {
        let mut m = 0;
        for _ in 0..200 {
            m = mean_by_bytes(m, 5 * MIB);
            for _ in 0..20 {
                m = mean_by_bytes(m, 4096);
            }
        }
        assert!(m > 4 * MIB && m <= 5 * MIB, "{m}");
    }

    #[test]
    fn the_busiest_second_is_kept_for_ten() {
        let mut r = Rate::new();
        assert_eq!(r.note(5_000, 100), 100);
        assert_eq!(r.note(5_900, 150), 150);
        assert_eq!(r.note(6_000, 160), 150);
        assert_eq!(r.note(14_999, 160), 150);
        assert_eq!(r.note(15_000, 160), 10);
        assert_eq!(r.note(60_000, 167), 7);
    }

    #[test]
    fn what_the_title_let_go_of_goes_first() {
        let mut v = [(Class::Unused, 1), (Class::Superseded, 9), (Class::Unmapped, 7), (Class::Unused, 0), (Class::Rewritten, 8)];
        v.sort_unstable();
        assert_eq!(v.map(|x| x.1), [7, 8, 9, 0, 1]);
    }
}
