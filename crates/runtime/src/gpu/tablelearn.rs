//! Texture tables whose entries only the GPU knows (`Spec::learn`).
//!
//! GTA VI keeps every texture in one table of many thousand T#s. Most programs take their indices
//! from records the CPU can read (`Plan::table_picks`); the decals and dirt of its people, and
//! much of what its rays hit, come from lists found per pixel. Of such a table the entries that
//! the program was seen to use are bound: a lane that finds its own missing reads none and notes
//! the offset (`BindingKind::Missed`), and the program's next preparation after the batch
//! completed binds it.

//!
//! Where `grows` says so a table that is full grows (`Learn::len`: 64 entries, 256, 1024), its
//! programs translated anew; only the longest gives up entries for others.

use rdna::translate::{missed_slot, Learn, IMAGE_TABLE_LEN, MISSED_DWORDS, MISSED_SLOTS};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Entries learned per table that has not grown (the last one bound stays empty: the misses').
const KEPT: usize = IMAGE_TABLE_LEN as usize - 1;
/// Descriptors the learned tables of one program may have together: a batch's pool holds 8192
/// sampled images (`exec::POOL_LIMITS`), for both stages of a draw and what else they bind.
const TOGETHER: u32 = 6144;
/// A full table gives up its oldest entries, at most `TURN` of them in `AGE`, and only those
/// bound for that long; a note that could not be used is taken away after `AGE`, to come again.
const AGE: Duration = Duration::from_secs(2);
const TURN: u32 = 8;
/// A table of at most this many entries starts with its first ones bound: its indices are often
/// small, and a pass that runs once has no second chance. Of a larger one (every texture of GTA
/// VI) the first mean nothing, and binding them costs each draw.
const SEEDED: u64 = 1024;

struct Table {
    /// Where the entry at offset 0 lies, and the bytes from there to the table's end.
    base: u64,
    room: u64,
    /// Offsets in rising order, with when each was learned; none: bound from the start
    /// (`SEEDED`), which gives way to any learned one, the highest first.
    at: Vec<(u32, Option<Instant>)>,
    /// How often it has grown, and how often it may (`most_growth`).
    growth: u8,
    most: u8,
    /// Entries given up since `turn`.
    given: u32,
    turn: Instant,
    /// A table whose entries the draw's records name (`watch`): the address of its program,
    /// whose misses are counted, never learned. 0: learned.
    watched: u64,
}

impl Table {
    /// Entries it holds as long as it is.
    fn kept(&self) -> usize {
        Learn::Tables(self.growth).len() as usize - 1
    }

    /// Whether another entry takes none's place.
    fn spare(&self) -> bool {
        self.at.len() < self.kept() || self.growth < self.most
    }

    /// Adds the entry at `off`; false when there is no room for it now.
    fn add(&mut self, off: u32, now: Instant) -> bool {
        if self.at.binary_search_by_key(&off, |e| e.0).is_ok() {
            return true;
        }
        // (Entries bound from the start go first: they were not asked for.)
        if self.at.len() >= self.kept() && self.growth < self.most && self.at.iter().all(|e| e.1.is_some()) {
            self.growth += 1;
        }
        if self.at.len() >= self.kept() {
            if now.duration_since(self.turn) >= AGE {
                (self.turn, self.given) = (now, 0);
            }
            let Some((k, e)) = self.at.iter().enumerate().min_by_key(|(_, e)| (e.1, std::cmp::Reverse(e.0))) else { return false };
            if let Some(learned) = e.1 {
                if self.given >= TURN || now.duration_since(learned) < AGE {
                    return false;
                }
                self.given += 1;
            }
            self.at.remove(k);
        }
        let k = self.at.partition_point(|e| e.0 < off);
        self.at.insert(k, (off, Some(now)));
        true
    }
}

#[derive(Default)]
struct Tables {
    /// A table's number (its place in `all`, from 1) by plan and resource.
    by: super::fx::Map<(u64, u32), u32>,
    all: Vec<Table>,
    /// Slots holding a note that could not be used.
    idle: Vec<u32>,
    idle_since: Option<Instant>,
}

static TABLES: parking_lot::Mutex<Option<Tables>> = parking_lot::Mutex::new(None);
static NOTES: AtomicPtr<u32> = AtomicPtr::new(std::ptr::null_mut());
/// Entries learned; notes that could not be used (no T# there, or no room); misses of watched
/// tables (`watch`).
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The flips at which notes of missed entries were taken, and how many (the last `MISS_FLIPS`): a
/// texture first used is not in the picture drawn before its note came.
static MISSES: parking_lot::Mutex<std::collections::VecDeque<(u64, u32)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
const MISS_FLIPS: usize = 24;

/// Counts `n` notes taken at `flip`.
fn count_misses(m: &mut std::collections::VecDeque<(u64, u32)>, flip: u64, n: u32) {
    match m.back_mut().filter(|e| e.0 == flip) {
        Some(e) => e.1 += n,
        None => {
            if m.len() == MISS_FLIPS {
                m.pop_front();
            }
            m.push_back((flip, n));
        }
    }
}

/// Programs whose watched tables missed (the first few).
static MISSED_BY: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
const MISSED_BY_KEPT: usize = 8;

/// The binding's memory, zeroed (MISSED_DWORDS).
pub fn set_notes(p: *mut u32) {
    NOTES.store(p, Ordering::Release);
}

/// The number of table `id` (plan, resource), whose offsets count from `base` and which has
/// `room` bytes from there, and the offsets of the entries to bind. `of`: how many
/// entries the table has, and the offset of the k-th (none: before offset 0). `most`: how often it
/// may grow; with the rest, how often it has.
pub fn list(id: (u64, u32), base: u64, room: u64, of: (u64, impl Fn(u64) -> Option<u32>), most: u8) -> (u32, Vec<u32>, u8) {
    if super::tablecensus::on() && let (Some(a), Some(b)) = (of.1(of.0.saturating_sub(2)), of.1(of.0.saturating_sub(1))) {
        super::tablecensus::table(base, room, b.saturating_sub(a));
    }
    let mut g = TABLES.lock();
    let t = g.get_or_insert_with(Tables::default);
    let n = match t.by.get(&id) {
        Some(&n) => n,
        None => {
            t.all.push(Table { base, room, at: seeds(room, of.0, of.1), growth: 0, most, given: 0, turn: Instant::now(), watched: 0 });
            let n = t.all.len() as u32;
            t.by.insert(id, n);
            n
        }
    };
    let e = &mut t.all[n as usize - 1];
    (e.base, e.room) = (base, room);
    (n, e.at.iter().map(|x| x.0).collect(), e.growth)
}

/// Whether full tables grow. Off unless `DS_LEARN_GROW=1`, which a title's pack sets where a
/// material program needs more than 63 textures of a table (`title_packs`): each grown one binds
/// up to 1023, and a title that did without lost a third of its frame rate to them.
pub fn grows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| grows_by(std::env::var("DS_LEARN_GROW").ok().as_deref()))
}

fn grows_by(set: Option<&str>) -> bool {
    set.is_some_and(|v| v != "0")
}

/// Whether a learned spec serves a session where tables grow or not (`grows`): one with grown
/// tables is no draw's where they do not. It stays in the store, for a session where they do.
pub fn serves(learn: Learn, grows: bool) -> bool {
    grows || learn.growth() == 0
}

/// Learned specs passed over at their load because they do not serve this session (`serves`).
pub static PASSED: AtomicU64 = AtomicU64::new(0);

/// `serves` for this session; one that does not is counted.
pub fn serves_here(learn: Learn) -> bool {
    let yes = serves(learn, grows());
    if !yes {
        PASSED.fetch_add(1, Ordering::Relaxed);
    }
    yes
}

/// How often the learned tables of a program may grow (0 where they do not: `grows`).
pub fn most_growth(plan: &rdna::analysis::Plan) -> u8 {
    if !grows() {
        return 0;
    }
    let of = |l: Learn| (0..plan.resources.len()).filter(|&r| rdna::translate::learned_table(plan, r, l)).count() as u32;
    let tables = of(Learn::Tables(0)).max(of(Learn::Pools(0)));
    (0..=Learn::MOST).rev().find(|&g| tables * Learn::Tables(g).len() <= TOGETHER).unwrap_or(0)
}

/// The number of table `id` (plan, resource) of program `program`, whose entries the draw's
/// records name (`rdna::analysis::BufLoad::by_branch`), all of them bound: a lane that misses its
/// entry should not exist, and its note is counted (`line`) with the program, not learned.
pub fn watch(id: (u64, u32), program: u64) -> u32 {
    // (Its own number: the same table, learned when its picks do not stand, has another.)
    let id = (id.0, id.1 | 1 << 31);
    let mut g = TABLES.lock();
    let t = g.get_or_insert_with(Tables::default);
    if let Some(&n) = t.by.get(&id) {
        return n;
    }
    t.all.push(Table { base: 0, room: 0, at: Vec::new(), growth: 0, most: 0, given: 0, turn: Instant::now(), watched: program.max(1) });
    let n = t.all.len() as u32;
    t.by.insert(id, n);
    n
}

/// Whether table number `n` is one `watch` gave.
pub fn is_watched(n: u32) -> bool {
    TABLES.lock().as_ref().and_then(|t| t.all.get((n as usize).checked_sub(1)?)).is_some_and(|e| e.watched != 0)
}

/// The entries a table of `entries` starts with, the k-th at offset `at(k)`.
fn seeds(room: u64, entries: u64, at: impl Fn(u64) -> Option<u32>) -> Vec<(u32, Option<Instant>)> {
    if entries > SEEDED {
        return Vec::new();
    }
    (0..entries).filter_map(at).filter(|&o| o as u64 + 32 <= room).take(KEPT).map(|o| (o, None)).collect()
}

/// Takes the notes the GPU left (after each completed batch).
pub fn collect() {
    let p = NOTES.load(Ordering::Acquire);
    if p.is_null() {
        return;
    }
    let word = |k: u32| unsafe { &*(p.add(k as usize) as *const AtomicU32) };
    let new = word(0).load(Ordering::Acquire) != 0 && word(0).swap(0, Ordering::AcqRel) != 0;
    let mut g = TABLES.lock();
    let Some(t) = g.as_mut() else { return };
    let now = Instant::now();
    if t.idle_since.is_some_and(|s| now.duration_since(s) >= AGE) {
        t.idle_since = None;
        for s in t.idle.drain(..) {
            word(2 + 2 * s).store(0, Ordering::Release);
        }
    }
    if !new {
        return;
    }
    let mut missed = 0;
    for s in 0..MISSED_SLOTS {
        let (n, off) = (word(2 + 2 * s).load(Ordering::Acquire), word(3 + 2 * s).load(Ordering::Acquire));
        if n == 0 || t.idle.contains(&s) {
            continue;
        }
        // (Halves of two notes: the next lane that misses its entry writes it again.)
        let whole = n as usize <= t.all.len() && missed_slot(n, off) == s;
        if whole && t.all[n as usize - 1].watched != 0 {
            let program = t.all[n as usize - 1].watched;
            word(2 + 2 * s).store(0, Ordering::Release);
            STATS[2].fetch_add(1, Ordering::Relaxed);
            let mut by = MISSED_BY.lock();
            if !by.contains(&program) && by.len() < MISSED_BY_KEPT {
                by.push(program);
                crate::info!("gpu: program {program:#x} read a texture its records did not name, offset {off:#x} (a table picked by records a branch bounds: should not happen; the entry read is empty)");
            }
            continue;
        }
        missed += whole as u32;
        let learned = whole && {
            let e = &mut t.all[n as usize - 1];
            let at = e.base + off as u64;
            if super::tablecensus::on() {
                super::tablecensus::miss(at);
            }
            // (One that names no texture yet is bound too while that takes no other's place: it
            // reads empty, and as what the title puts there from then on. Left out, its lanes note
            // it in every frame, and an offset of the same slot whose lanes come earlier in the
            // frame is never seen: a texture that stays black for as long as the view stands still.)
            off as u64 + 32 <= e.room && (names_texture(at) || e.spare() && super::cp::guest_readable(at, 32)) && e.add(off, now)
        };
        if learned || !whole {
            word(2 + 2 * s).store(0, Ordering::Release);
        } else {
            t.idle.push(s);
            t.idle_since.get_or_insert(now);
        }
        if learned && STATS[0].fetch_add(1, Ordering::Relaxed) == 0 {
            crate::info!("gpu: the first texture learned for a table with more than {IMAGE_TABLE_LEN} (tune learn_tables)");
        }
        if whole && !learned {
            STATS[1].fetch_add(1, Ordering::Relaxed);
        }
    }
    if missed > 0 {
        count_misses(&mut MISSES.lock(), super::FRAMES.load(Ordering::Relaxed), missed);
    }
}

/// Whether a usable T# lies at `a`.
fn names_texture(a: u64) -> bool {
    if !super::cp::guest_readable(a, 32) {
        return false;
    }
    let d: [u32; 8] = std::array::from_fn(|k| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * k as u64)) as u64) as *const u32) });
    let t = super::desc::Tsharp::decode(&d);
    t.base != 0 && super::images::vk_format(t.format).is_some()
}

/// Status line ("" before any table).
pub fn line() -> String {
    let g = TABLES.lock();
    let Some(t) = g.as_ref() else { return String::new() };
    let full = t.all.iter().filter(|e| e.at.len() >= e.kept()).count();
    let grown = t.all.iter().filter(|e| e.growth > 0).count();
    let held: usize = t.all.iter().map(|e| e.at.len()).sum();
    let watched = t.all.iter().filter(|e| e.watched != 0).count();
    let v = [0, 1, 2].map(|k| STATS[k].load(Ordering::Relaxed));
    let misses: Vec<String> = MISSES.lock().iter().map(|(f, n)| format!("{f}:{n}")).collect();
    let by: Vec<String> = MISSED_BY.lock().iter().map(|p| format!("{p:#x}")).collect();
    format!(
        "    texture tables read at offsets only the GPU knows: {} tables, {held} entries bound, {grown} tables grown, {full} full, {} learned specs with grown tables passed over; {} entries learned, {} notes without use; misses at the last flips with any [{}]; picked by records a branch bounds: {watched} tables, {} misses{}\n",
        t.all.len() - watched,
        PASSED.load(Ordering::Relaxed),
        v[0],
        v[1],
        misses.join(" "),
        v[2],
        if by.is_empty() { String::new() } else { format!(" (programs {})", by.join(" ")) }
    )
}

/// Bytes of the binding.
pub const BYTES: u64 = MISSED_DWORDS as u64 * 4;

#[cfg(test)]
mod tests {
    use super::*;

    /// Notes of one flip are one entry; the oldest flips give way.
    #[test]
    fn misses_are_counted_by_flip() {
        let mut m = std::collections::VecDeque::new();
        count_misses(&mut m, 7, 2);
        count_misses(&mut m, 7, 3);
        assert_eq!(m, [(7, 5)]);
        for f in 0..MISS_FLIPS as u64 {
            count_misses(&mut m, 8 + f, 1);
        }
        assert_eq!((m.len(), m[0]), (MISS_FLIPS, (8, 1)));
    }

    /// Offsets stay in rising order, once each; a full table changes only entries bound for a
    /// while, the oldest first and a few at a time.
    #[test]
    fn a_full_table_turns_over_slowly() {
        let t0 = Instant::now();
        let mut t = Table { base: 0, room: 1 << 20, at: Vec::new(), growth: 0, most: 0, given: 0, turn: t0, watched: 0 };
        for k in (0..KEPT as u32).rev() {
            assert!(t.add(k * 32, t0 + Duration::from_millis((KEPT as u32 - k) as u64)));
        }
        assert!(t.add(64, t0) && t.at.len() == KEPT && t.at.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(!t.add(9000 * 32, t0 + Duration::from_secs(1)));
        let later = t0 + Duration::from_secs(5);
        let took = (0..20).filter(|k| t.add((9000 + k) * 32, later)).count();
        assert_eq!((took, t.at.len()), (TURN as usize, KEPT));
        // (The first ones learned were the highest.)
        assert!(t.at.iter().all(|e| e.0 < (KEPT as u32 - TURN) * 32 || e.0 >= 9000 * 32));
    }

    /// Tables grow only where asked, and specs learned with grown ones serve only there.
    #[test]
    fn tables_grow_only_where_asked() {
        assert_eq!([None, Some("0"), Some("1")].map(grows_by), [false, false, true]);
        for l in [Learn::No, Learn::Tables(0), Learn::Pools(0)] {
            assert!(serves(l, false) && serves(l, true));
        }
        for l in [Learn::Tables(1), Learn::Tables(2), Learn::Pools(1)] {
            assert!(!serves(l, false) && serves(l, true));
        }
    }

    /// A full table grows as often as it may, at once, and turns over only at its longest; entries
    /// it had from the start go first.
    #[test]
    fn a_full_table_grows() {
        let t0 = Instant::now();
        let mut t = Table { base: 0, room: 1 << 20, at: Vec::new(), growth: 0, most: 1, given: 0, turn: t0, watched: 0 };
        assert!((0..255).all(|k| t.add(k * 32, t0)));
        assert_eq!((t.growth, t.at.len(), t.spare()), (1, 255, false));
        assert!(!t.add(9000 * 32, t0));
        let mut t = Table { base: 0, room: 1 << 20, at: seeds(1 << 20, 200, |k| Some(k as u32 * 32)), growth: 0, most: 1, given: 0, turn: t0, watched: 0 };
        assert!((100..163).all(|k| t.add(k * 32, t0)));
        assert_eq!((t.growth, t.at.len()), (0, KEPT));
        assert!(t.add(163 * 32, t0) && t.growth == 1);
    }

    /// A table of moderate size starts with its first entries; they give way to learned ones at
    /// once, the last first, and not to one another.
    #[test]
    fn first_entries_are_bound_from_the_start() {
        let at = |k: u64| (k > 0).then(|| (k as u32 - 1) * 32);
        assert!(seeds(1 << 20, SEEDED + 1, at).is_empty());
        assert_eq!(seeds(100, 200, at).iter().map(|e| e.0).collect::<Vec<_>>(), [0, 32, 64]);
        let t0 = Instant::now();
        let mut t = Table { base: 0, room: 200 * 32, at: seeds(200 * 32, 200, at), growth: 0, most: 0, given: 0, turn: t0, watched: 0 };
        assert!(t.at.len() == KEPT && t.add(32, t0) && t.at[1].1.is_none());
        // (More than `TURN` of them, with no wait.)
        assert!((100..120).all(|k| t.add(k * 32, t0)));
        assert_eq!(t.at.len(), KEPT);
        assert!((0..KEPT as u32 - 20).all(|k| t.at[k as usize].0 == k * 32));
        assert!((100..120).all(|k| t.at.iter().any(|e| e.0 == k * 32)));
    }

    /// A table picked by records a branch bounds has a number of its own, beside the one its
    /// table is learned under when the picks do not stand; a lane's note of a miss on it is
    /// counted, with its program, and taken away, never learned.
    #[test]
    fn a_watched_tables_miss_is_counted_not_learned() {
        let id = (0x5eed_0000_1234, 7);
        let w = watch(id, 0x8011_9013_d00);
        assert_eq!(watch(id, 0x8011_9013_d00), w);
        let (l, ..) = list(id, 0x1000, 1 << 20, (0, |_| None), 0);
        assert!(l != w && is_watched(w) && !is_watched(l));
        let mut notes = vec![0u32; MISSED_DWORDS as usize];
        set_notes(notes.as_mut_ptr());
        let off = 0x4520;
        let slot = missed_slot(w, off) as usize;
        let before = STATS[2].load(Ordering::Relaxed);
        notes[2 + 2 * slot] = w;
        notes[3 + 2 * slot] = off;
        notes[0] = 1;
        collect();
        set_notes(std::ptr::null_mut());
        assert!(STATS[2].load(Ordering::Relaxed) > before);
        assert_eq!(notes[2 + 2 * slot], 0);
        assert!(MISSED_BY.lock().contains(&0x8011_9013_d00));
        let g = TABLES.lock();
        assert!(g.as_ref().unwrap().all[w as usize - 1].at.is_empty());
        drop(g);
        assert!(line().contains("0x80119013d00"), "{}", line());
    }

        /// Every slot lies in the binding.
    #[test]
    fn slots_are_in_range() {
        assert!((0..50_000u32).all(|k| missed_slot(k % 700 + 1, k * 32) < MISSED_SLOTS));
    }
}
