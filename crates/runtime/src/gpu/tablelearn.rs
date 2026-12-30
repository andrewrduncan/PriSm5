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
//!
//! A table that its own size says fits one step longer is bound whole there and nothing of it is
//! learned (`whole`): Ghost of Yōtei finds the visible parts of its land by the height map of each
//! of some 90 pieces, one entry a piece, in one dispatch a frame. Those past the 63 bound read no
//! height, so their land was found out of sight and left out.

//!
//! A title that writes each frame's descriptors into a ring reads them at a base its constants
//! hold plus a small number (`Plan::table_bases`): such a table's entries are kept as what follows
//! the base, and stand for every frame's.

use rdna::translate::{missed_slot, Learn, Stage, IMAGE_TABLE_LEN, MISSED_DWORDS, MISSED_SLOTS};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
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

/// A table's number as its program notes it: its place in `Tables::all` from 1, and above these
/// bits which of its bases (`Table::nears`) the note counts from.
const NUMBER_BITS: u32 = 20;
/// Bases kept per table, the oldest given up first: more than the draws of one table have in the
/// frames the GPU may still work on.
const NEARS: usize = 256;

fn place(number: u32) -> usize {
    ((number & ((1 << NUMBER_BITS) - 1)) as usize).wrapping_sub(1)
}

struct Table {
    /// Where the entry at offset 0 lies, and the bytes from there to the table's end.
    base: u64,
    room: u64,
    /// Offsets (from the draw's base, where the table has one: `nears`) in rising order, with when each was learned; none: bound from the start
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
    /// The bases its draws had lately, and how many there were in all. None: whole offsets.
    nears: Vec<u32>,
    based: usize,
    /// Goes up with every change of what `list` answers, under the lock (`Kept`).
    stamp: Arc<AtomicU64>,
}

impl Table {
    /// Entries it holds as long as it is.
    fn kept(&self) -> usize {
        Learn::Tables(self.growth).len() as usize - 1
    }

    /// The number of base `near`, noted if it is new.
    fn ticket(&mut self, near: u32) -> u32 {
        if let Some(k) = self.nears.iter().rposition(|&x| x == near) {
            return k as u32;
        }
        let k = self.based % NEARS;
        self.based += 1;
        if k == self.nears.len() {
            self.nears.push(near);
        } else {
            self.nears[k] = near;
            // (Lists kept with this number are another base's.)
            self.stamp.fetch_add(1, Ordering::Release);
        }
        k as u32
    }

    /// Its entries' offsets for a draw whose base is `near`, in rising order.
    fn offsets(&self, near: u32) -> Vec<u32> {
        let whole = self.at.iter().map(|x| x.0.wrapping_add(near));
        if self.based == 0 {
            return whole.collect();
        }
        let mut v: Vec<u32> = whole.filter(|&o| o as u64 + 32 <= self.room).collect();
        v.sort_unstable();
        v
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
        self.stamp.fetch_add(1, Ordering::Release);
        true
    }
}

#[derive(Default)]
struct Tables {
    /// A table's number (its place in `all`, from 1) by plan and resource.
    by: super::fx::Map<(u64, u32), u32>,
    all: Vec<Table>,
    /// Notes that could not be used, by slot: (table's number, offset). Left where they are, their
    /// lanes do not write them again; another note in the slot is taken as any is.
    idle: super::fx::Map<u32, (u32, u32)>,
    idle_since: Option<Instant>,
}

static TABLES: parking_lot::Mutex<Option<Tables>> = parking_lot::Mutex::new(None);
static NOTES: AtomicPtr<u32> = AtomicPtr::new(std::ptr::null_mut());
/// Entries learned; notes that could not be used (no T# there, or no room); misses of watched
/// tables (`watch`).
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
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
/// may grow; with the rest, how often it has. `near`: what the draw's constants say its offsets
/// count from (`Plan::table_bases`).
pub fn list(id: (u64, u32), base: u64, room: u64, near: Option<u32>, of: (u64, impl Fn(u64) -> Option<u32>), most: u8) -> (u32, Vec<u32>, u8) {
    let keep = super::tune::list_memo();
    if keep {
        let known = KEPT_LISTS.with_borrow(|m| {
            m.get(&id).filter(|k| (k.base, k.room, k.near) == (base, room, near) && k.stamp.load(Ordering::Acquire) == k.seen).map(|k| (k.number, super::shaders::pool::picks_of(&k.at), k.growth))
        });
        if let Some(k) = known {
            return k;
        }
    }
    let mut g = TABLES.lock();
    let t = g.get_or_insert_with(Tables::default);
    let n = match t.by.get(&id) {
        Some(&n) => n,
        None => {
            t.all.push(Table { base, room, at: seeds(room, of.0, of.1), growth: 0, most, given: 0, stamp: Default::default(), turn: Instant::now(), watched: 0, nears: Vec::new(), based: 0 });
            let n = t.all.len() as u32;
            t.by.insert(id, n);
            n
        }
    };
    let e = &mut t.all[n as usize - 1];
    if (e.base, e.room) != (base, room) {
        (e.base, e.room) = (base, room);
        e.stamp.fetch_add(1, Ordering::Release);
    }
    // (Entries learned as whole offsets before a base was known say nothing of it.)
    if near.is_some() && e.based == 0 && e.at.iter().any(|x| x.1.is_some()) {
        e.at.clear();
    }
    // (A draw whose base cannot be read counts from 0, as all do of a table without.)
    let n = match near {
        None if e.based == 0 => n,
        near => n | e.ticket(near.unwrap_or(0)) << NUMBER_BITS,
    };
    let (at, growth) = (e.offsets(near.unwrap_or(0)), e.growth);
    if keep {
        let k = Kept { stamp: e.stamp.clone(), seen: e.stamp.load(Ordering::Acquire), base, room, near, number: n, at: at.clone(), growth };
        drop(g);
        KEPT_LISTS.with_borrow_mut(|m| {
            if m.len() >= LISTS_KEPT {
                m.clear();
            }
            m.insert(id, k);
        });
    }
    (n, at, growth)
}

/// What `list` answered a thread (`tune list_memo`): it stands while the table's stamp does,
/// which also changes when another thread asks for the table at another place.
struct Kept {
    stamp: Arc<AtomicU64>,
    seen: u64,
    base: u64,
    room: u64,
    near: Option<u32>,
    number: u32,
    at: Vec<u32>,
    growth: u8,
}

/// Lists a thread keeps at most (GTA VI has some 4,000 tables in all).
const LISTS_KEPT: usize = 8192;

thread_local! {
    static KEPT_LISTS: std::cell::RefCell<super::fx::Map<(u64, u32), Kept>> = std::cell::RefCell::new(Default::default());
}

/// Which programs' full tables grow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grows {
    None,
    /// Those of draws alone: what they miss is on the screen as it is. The dispatches with full
    /// tables mostly shade what rays hit, seen in reflections and bounced light only, and are the
    /// greater part of what growing costs.
    Draws,
    All,
}

impl Grows {
    /// `DS_LEARN_GROW`: unset or 0 none, `draws`, else all.
    fn by(set: Option<&str>) -> Grows {
        match set {
            None | Some("0") => Grows::None,
            Some("draws") => Grows::Draws,
            Some(_) => Grows::All,
        }
    }

    fn within(self, stage: Stage) -> bool {
        match self {
            Grows::None => false,
            Grows::Draws => stage != Stage::Compute,
            Grows::All => true,
        }
    }
}

/// Whether full tables grow in programs of `stage`. Off unless `DS_LEARN_GROW` says so, which a
/// title's pack sets where a material program needs more than 63 textures of a table
/// (`title_packs`): each grown one binds up to 1023, and a title that did without lost a third of
/// its frame rate to them.
pub fn grows(stage: Stage) -> bool {
    static SET: std::sync::OnceLock<Grows> = std::sync::OnceLock::new();
    SET.get_or_init(|| Grows::by(std::env::var("DS_LEARN_GROW").ok().as_deref())).within(stage)
}

/// Whether a learned spec serves a session where its stage's tables grow or not (`grows`): one
/// with grown tables is no draw's where they do not, but for the first step where small ones are
/// bound whole (`wholes`). It stays in the store, for a session where they do.
pub fn serves(learn: Learn, grows: bool, wholes: bool) -> bool {
    grows || learn.growth() <= wholes as u8
}

/// Learned specs passed over at their load because they do not serve this session (`serves`).
pub static PASSED: AtomicU64 = AtomicU64::new(0);

/// `serves` for this session; one that does not is counted.
pub fn serves_here(learn: Learn, stage: Stage) -> bool {
    let yes = serves(learn, grows(stage), super::tune::learn_tables() > 2);
    if !yes {
        PASSED.fetch_add(1, Ordering::Relaxed);
    }
    yes
}

/// The most entries a table bound whole has (`whole`): those of a table grown once.
pub const WHOLE: u64 = (IMAGE_TABLE_LEN as u64) * 4 - 1;

/// Descriptors the learned tables of one stage may have together to be bound whole: a draw has
/// two stages, and both take them from the same pool.
const TOGETHER_WHOLE: u32 = TOGETHER / 2;

/// The offsets of all `entries` entries of a table read at offsets only the GPU knows, the k-th at
/// `at(k)` and `width` bytes long (16 or 32: a T# of 4 or 8 words), of `room` bytes: where they are
/// few enough to be bound at once, and `tables` such tables of a stage find room together (asked for
/// only where the entries are few enough: counting them looks at every resource). None: they are
/// learned (`list`).
pub fn whole(entries: u64, tables: impl FnOnce() -> u32, room: u64, width: u32, at: impl Fn(u64) -> Option<u32>) -> Option<Vec<u32>> {
    let fits = entries <= WHOLE && tables() * Learn::Tables(1).len() <= TOGETHER_WHOLE;
    fits.then(|| {
        let mut p = super::shaders::pool::picks(entries as usize);
        p.extend((0..entries).filter_map(at).filter(|&o| o as u64 + width as u64 <= room));
        p
    })
}

/// Learned tables a program has.
pub fn tables_of(plan: &rdna::analysis::Plan) -> u32 {
    let of = |l: Learn| (0..plan.resources.len()).filter(|&r| rdna::translate::learned_table(plan, r, l)).count() as u32;
    of(Learn::Tables(0)).max(of(Learn::Pools(0)))
}

/// How often the learned tables of a program of `stage` may grow (0 where they do not: `grows`).
pub fn most_growth(plan: &rdna::analysis::Plan, stage: Stage) -> u8 {
    if !grows(stage) {
        return 0;
    }
    let tables = tables_of(plan);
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
    t.all.push(Table { base: 0, room: 0, at: Vec::new(), growth: 0, most: 0, given: 0, stamp: Default::default(), turn: Instant::now(), watched: program.max(1), nears: Vec::new(), based: 0 });
    let n = t.all.len() as u32;
    t.by.insert(id, n);
    n
}

/// Whether table number `n` is one `watch` gave.
pub fn is_watched(n: u32) -> bool {
    TABLES.lock().as_ref().and_then(|t| t.all.get(place(n))).is_some_and(|e| e.watched != 0)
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
        for (s, note) in t.idle.drain() {
            // (Another note that came since stays: it is still to be taken.)
            if (word(2 + 2 * s).load(Ordering::Acquire), word(3 + 2 * s).load(Ordering::Acquire)) == note {
                word(2 + 2 * s).store(0, Ordering::Release);
            }
        }
    }
    if !new {
        return;
    }
    for s in 0..MISSED_SLOTS {
        let (n, off) = (word(2 + 2 * s).load(Ordering::Acquire), word(3 + 2 * s).load(Ordering::Acquire));
        // (Only the note that could not be used is passed over. With its slot passed over, what a
        // full table asked for in vain hid another table's note for `AGE`: Black Flag's rocks were
        // black for seconds, their material's table having room.)
        if n == 0 || t.idle.get(&s) == Some(&(n, off)) {
            continue;
        }
        // (Halves of two notes: the next lane that misses its entry writes it again.)
        let whole = place(n) < t.all.len() && missed_slot(n, off) == s;
        if whole && t.all[place(n)].watched != 0 {
            let program = t.all[place(n)].watched;
            word(2 + 2 * s).store(0, Ordering::Release);
            STATS[2].fetch_add(1, Ordering::Relaxed);
            let mut by = MISSED_BY.lock();
            if !by.contains(&program) && by.len() < MISSED_BY_KEPT {
                by.push(program);
                crate::info!("gpu: program {program:#x} read a texture its records did not name, offset {off:#x} (a table picked by records a branch bounds: should not happen; the entry read is empty)");
            }
            continue;
        }
        let learned = whole && {
            let e = &mut t.all[place(n)];
            let at = e.base + off as u64;
            let near = e.nears.get((n >> NUMBER_BITS) as usize).copied().unwrap_or(0);
            // (One that names no texture yet is bound too while that takes no other's place: it
            // reads empty, and as what the title puts there from then on. Left out, its lanes note
            // it in every frame, and an offset of the same slot whose lanes come earlier in the
            // frame is never seen: a texture that stays black for as long as the view stands still.)
            off as u64 + 32 <= e.room && (names_texture(at) || e.spare() && super::cp::guest_readable(at, 32)) && e.add(off.wrapping_sub(near), now)
        };
        if whole && traced() {
            let e = &t.all[place(n)];
            let at = e.base + off as u64;
            let what = if learned { "learned" } else if !names_texture(at) { "no texture there" } else { "no room" };
            crate::info!("tablelearn: table {} ({} entries) offset {off:#x} slot {s}: {what}; {} slots idle", place(n), e.at.len(), t.idle.len());
        }
        if learned || !whole {
            word(2 + 2 * s).store(0, Ordering::Release);
        } else {
            t.idle.insert(s, (n, off));
            t.idle_since.get_or_insert(now);
        }
        if learned && STATS[0].fetch_add(1, Ordering::Relaxed) == 0 {
            crate::info!("gpu: the first texture learned for a table with more than {IMAGE_TABLE_LEN} (tune learn_tables)");
        }
        if whole && !learned {
            STATS[1].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `DS_TRACE_TABLELEARN=1`: every note taken is logged with what became of it.
fn traced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TRACE_TABLELEARN").ok().as_deref() == Some("1"))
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
    let based = t.all.iter().filter(|e| e.based > 0).count();
    let held: usize = t.all.iter().map(|e| e.at.len()).sum();
    let watched = t.all.iter().filter(|e| e.watched != 0).count();
    let v = [0, 1, 2].map(|k| STATS[k].load(Ordering::Relaxed));
    let by: Vec<String> = MISSED_BY.lock().iter().map(|p| format!("{p:#x}")).collect();
    format!(
        "    texture tables read at offsets only the GPU knows: {} tables ({based} of them from a base in the draw's constants), {held} entries bound, {grown} tables grown, {full} full, {} learned specs with grown tables passed over; {} entries learned, {} notes without use; picked by records a branch bounds: {watched} tables, {} misses{}\n",
        t.all.len() - watched,
        PASSED.load(Ordering::Relaxed),
        v[0],
        v[1],
        v[2],
        if by.is_empty() { String::new() } else { format!(" (programs {})", by.join(" ")) }
    )
}

/// Bytes of the binding.
pub const BYTES: u64 = MISSED_DWORDS as u64 * 4;

#[cfg(test)]
mod tests {
    use super::*;

    /// Offsets stay in rising order, once each; a full table changes only entries bound for a
    /// while, the oldest first and a few at a time.
    #[test]
    fn a_full_table_turns_over_slowly() {
        let t0 = Instant::now();
        let mut t = Table { base: 0, room: 1 << 20, at: Vec::new(), growth: 0, most: 0, given: 0, stamp: Default::default(), turn: t0, watched: 0, nears: Vec::new(), based: 0 };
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
        let each = |set| [Stage::Vertex, Stage::Fragment, Stage::Compute].map(|s| Grows::by(set).within(s));
        assert_eq!([None, Some("0"), Some("1")].map(each), [[false; 3], [false; 3], [true; 3]]);
        assert_eq!(each(Some("draws")), [true, true, false]);
        for l in [Learn::No, Learn::Tables(0), Learn::Pools(0)] {
            assert!([false, true].iter().all(|&w| serves(l, false, w) && serves(l, true, w)));
        }
        for l in [Learn::Tables(1), Learn::Tables(2), Learn::Pools(1)] {
            assert!(!serves(l, false, false) && serves(l, true, false));
            assert_eq!(serves(l, false, true), l.growth() == 1);
        }
    }

    /// A table is bound whole where all its entries fit one step longer, with the program's others:
    /// none is left out, and those before the first a load reaches or past the end have no offset.
    #[test]
    fn a_small_table_is_bound_whole() {
        let at = |k: u64| (k > 0).then(|| (k as u32 - 1) * 440);
        let all = whole(93, || 1, 92 * 440, 32, at).unwrap();
        assert_eq!((all.len(), all[0], all[91]), (92, 0, 91 * 440));
        assert!(all.len() > KEPT);
        assert_eq!(whole(93, || 1, 90 * 440, 32, at).unwrap().len(), 90);
        // (A longer one is refused without the count, which looks at every resource.)
        assert!(whole(WHOLE + 1, || panic!("counted for nothing"), 1 << 20, 32, at).is_none());
    }

    /// The last entry counts where all of it lies in the table, 16 or 32 bytes long, and no byte
    /// less; packed entries and those with other data between.
    #[test]
    fn the_last_entry_of_a_small_table_is_bound() {
        for n in [1, 63, 64, 93, WHOLE] {
            for width in [16u32, 32] {
                for stride in [width, 440] {
                    let at = |k: u64| Some(k as u32 * stride);
                    let room = (n - 1) * stride as u64 + width as u64;
                    let all = whole(n, || 1, room, width, at).unwrap();
                    assert_eq!((all.len() as u64, all.last().copied()), (n, at(n - 1)), "{n} of {width} bytes, {stride} apart");
                    assert_eq!(whole(n, || 1, room - 1, width, at).unwrap().len() as u64, n - 1);
                }
            }
        }
    }

    /// Two stages that both bind as many whole tables as they may fit one descriptor pool, with
    /// room left for what else they bind; one table more, and a stage's are learned.
    #[test]
    fn whole_tables_of_both_stages_fit_a_pool() {
        let at = |k: u64| Some(k as u32 * 32);
        let most = (1..100).rev().find(|&t| whole(93, || t, 1 << 20, 32, at).is_some()).unwrap();
        let (one, pool) = (most * Learn::Tables(1).len(), super::super::exec::sampled_images_a_pool());
        assert!(most >= 8 && whole(93, || most + 1, 1 << 20, 32, at).is_none());
        assert!(2 * one + 2048 <= pool, "{one} a stage, {pool} a pool");
    }

    /// The isolated race of the count of a program's learned tables: asked for by every table (as
    /// until 2027-01-01) against once a stage, and not at all where a table is too long. Same
    /// answers. `cargo test --release learned_tables_counted_once_race -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn learned_tables_counted_once_race() {
        use rdna::analysis::{Prov, ResKind, Resource, TableLayout};
        let res = |kind, dwords| Resource {
            kind,
            dwords,
            written: false,
            read: true,
            formatted: false,
            atomic: false,
            table: None,
            extent: None,
            layout: TableLayout { start: 0, stride: 32, add: 0, count: None, r128: false },
            dim: 0,
            runtime: false,
            open: false,
            picked: false,
        };
        // (A stage of 6 learned tables among 24 resources.)
        let plan = rdna::analysis::Plan {
            resources: (0..24).map(|i| if i % 4 == 0 { res(ResKind::ImageTable, vec![Prov::Const(0); 4]) } else { res(ResKind::Buffer, Vec::new()) }).collect(),
            ..Default::default()
        };
        assert_eq!(tables_of(&plan), 6);
        let at = |k: u64| Some(k as u32 * 32);
        for entries in [8, WHOLE + 1] {
            let (mut old, mut new) = (Vec::new(), Vec::new());
            for turn in 0..14 {
                let once = turn % 2 == 1;
                let (t0, mut sum) = (Instant::now(), 0);
                for _ in 0..20_000 {
                    let mut count = None;
                    for _ in 0..6 {
                        let all = match once {
                            false => {
                                let n = tables_of(std::hint::black_box(&plan));
                                whole(entries, || n, 1 << 20, 32, at)
                            }
                            true => whole(entries, || *count.get_or_insert_with(|| tables_of(std::hint::black_box(&plan))), 1 << 20, 32, at),
                        };
                        sum += all.map_or(1, |a| a.len());
                    }
                }
                if once { &mut new } else { &mut old }.push((t0.elapsed().as_nanos() as f64 / 20_000.0, sum));
            }
            assert!(old.iter().zip(&new).all(|(a, b)| a.1 == b.1));
            let show = |v: &[(f64, usize)]| v.iter().map(|x| format!("{:.0}", x.0)).collect::<Vec<_>>().join(" ");
            println!("RACE {entries} entries, ns a stage: by every table {} | once {}", show(&old), show(&new));
        }
    }

    /// A full table grows as often as it may, at once, and turns over only at its longest; entries
    /// it had from the start go first.
    #[test]
    fn a_full_table_grows() {
        let t0 = Instant::now();
        let mut t = Table { base: 0, room: 1 << 20, at: Vec::new(), growth: 0, most: 1, given: 0, stamp: Default::default(), turn: t0, watched: 0, nears: Vec::new(), based: 0 };
        assert!((0..255).all(|k| t.add(k * 32, t0)));
        assert_eq!((t.growth, t.at.len(), t.spare()), (1, 255, false));
        assert!(!t.add(9000 * 32, t0));
        let mut t = Table { base: 0, room: 1 << 20, at: seeds(1 << 20, 200, |k| Some(k as u32 * 32)), growth: 0, most: 1, given: 0, stamp: Default::default(), turn: t0, watched: 0, nears: Vec::new(), based: 0 };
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
        let mut t = Table { base: 0, room: 200 * 32, at: seeds(200 * 32, 200, at), growth: 0, most: 0, given: 0, stamp: Default::default(), turn: t0, watched: 0, nears: Vec::new(), based: 0 };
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
        let (l, ..) = list(id, 0x1000, 1 << 20, None, (0, |_| None), 0);
        assert!(l != w && is_watched(w) && !is_watched(l));
        let _alone = NOTED.lock();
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

    /// The tests that have `collect` read notes of their own, one at a time.
    static NOTED: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    /// A note a full table cannot use is passed over where it stands, but not another table's in
    /// the same slot: that one is taken at once, also when the first one's time is up meanwhile.
    #[test]
    fn a_refused_note_does_not_hide_anothers() {
        let (full, ..) = list((0x7E57_0003, 1), 0x1000, 1 << 20, None, (9000, |_| None), 0);
        for k in 0..KEPT as u32 {
            assert!(TABLES.lock().as_mut().unwrap().all[place(full)].add(k * 32, Instant::now()));
        }
        let w = watch((0x7E57_0003, 2), 0x7E57_0003_00);
        let off = 9000 * 32;
        let slot = missed_slot(full, off);
        let other = (0..).map(|k| k * 32).find(|&o| missed_slot(w, o) == slot).unwrap();
        let _alone = NOTED.lock();
        let mut notes = vec![0u32; MISSED_DWORDS as usize];
        let p = notes.as_mut_ptr();
        set_notes(p);
        let at = |k: u32| unsafe { &*(p.add(k as usize) as *const AtomicU32) };
        let note = |n: u32, o: u32| {
            at(2 + 2 * slot).store(n, Ordering::Release);
            at(3 + 2 * slot).store(o, Ordering::Release);
            at(0).store(1, Ordering::Release);
            collect();
            at(2 + 2 * slot).load(Ordering::Acquire)
        };
        let parked = || TABLES.lock().as_ref().unwrap().idle.get(&slot).copied();
        assert_eq!((note(full, off), parked()), (full, Some((full, off))));
        assert_eq!(note(full, off), full);
        assert_eq!(note(w, other), 0);
        // (Its time up, and the other's note come in the same turn.)
        assert_eq!(note(full, off), full);
        TABLES.lock().as_mut().unwrap().idle_since = Instant::now().checked_sub(AGE);
        let before = STATS[2].load(Ordering::Relaxed);
        assert_eq!(note(w, other), 0);
        assert!(STATS[2].load(Ordering::Relaxed) > before && parked().is_none());
        set_notes(std::ptr::null_mut());
    }

    /// A ring of descriptors: what one draw's base was seen to be followed by is bound behind every
    /// later one's, where the ring has room; a note counts from its own draw's base.
    #[test]
    fn entries_follow_the_draws_base() {
        let id = (0x7E57_0002, 1);
        let ask = |near| list(id, 0x1000, 9000 * 32, Some(near), (9000, |_| None), 0);
        let (n, at, _) = ask(287 * 32);
        assert!(at.is_empty());
        let (m, ..) = ask(574 * 32);
        assert!(n != m && place(n) == place(m) && !is_watched(m));
        let learn = |n: u32, off: u32| {
            let mut g = TABLES.lock();
            let e = &mut g.as_mut().unwrap().all[place(n)];
            let near = e.nears[(n >> NUMBER_BITS) as usize];
            assert!(e.add(off.wrapping_sub(near), Instant::now()));
        };
        learn(n, (287 + 8) * 32);
        learn(m, (574 + 9) * 32);
        assert_eq!(ask(287 * 32).1, [295 * 32, 296 * 32]);
        assert_eq!(ask(861 * 32).1, [869 * 32, 870 * 32]);
        // (The second one would lie past the ring's end.)
        assert_eq!(ask(8991 * 32).1, [8999 * 32]);
        // One before its base wraps, and the list stays in rising order.
        learn(n, 286 * 32);
        assert_eq!(ask(574 * 32).1, [573 * 32, 582 * 32, 583 * 32]);
        // Far more bases than are kept: the number stays the table's, the list right.
        for k in 0..1000 {
            let (n, at, _) = ask(k * 32);
            assert_eq!((place(n), at.last().copied()), (place(m), Some((k + 9) * 32)));
        }
    }

    /// Every slot lies in the binding.
    #[test]
    fn slots_are_in_range() {
        assert!((0..50_000u32).all(|k| missed_slot(k % 700 + 1, k * 32) < MISSED_SLOTS));
    }

    /// A thread's kept list never outlives a change of its table: an entry learned, another place.
    #[test]
    fn a_kept_list_follows_its_table() {
        let id = (0x7E57_0001, 3);
        let ask = |base| list(id, base, 1 << 20, None, (4, |k| Some(k as u32 * 32)), 0);
        let both = |base| {
            let one = [0, 1, 1].map(|on| {
                assert!(super::super::tune::set("list_memo", on));
                ask(base)
            });
            assert!(one[0] == one[1] && one[1] == one[2], "{one:?}");
            one[0].clone()
        };
        let (n, at, _) = both(0x1000);
        assert_eq!(at, [0, 32, 64, 96]);
        let learn = |off| TABLES.lock().as_mut().unwrap().all[n as usize - 1].add(off, Instant::now());
        assert!(learn(4096));
        assert_eq!(ask(0x1000).1, [0, 32, 64, 96, 4096]);
        // Another thread asks at another place: this one's next answer writes its own again.
        std::thread::spawn(move || list(id, 0x2000, 1 << 20, None, (4, |k| Some(k as u32 * 32)), 0)).join().unwrap();
        ask(0x1000);
        assert_eq!(TABLES.lock().as_ref().unwrap().all[n as usize - 1].base, 0x1000);
        assert!(learn(64) && learn(8192));
        assert_eq!(ask(0x1000).1, [0, 32, 64, 96, 4096, 8192]);
    }

    /// Race of `tune list_memo` alone: threads ask for 500 tables' lists of 20, with about as much
    /// other work between two as a stage's preparation has.
    #[test]
    #[ignore = "a race; run alone"]
    fn race_kept_lists() {
        println!("threads, work between | off, ns a list | on | pairs won");
        for (threads, work) in [(1u64, 0u32), (8, 0), (8, 3000)] {
            let race = |on: u64| -> f64 {
                assert!(super::super::tune::set("list_memo", on));
                let sum = AtomicU64::new(0);
                std::thread::scope(|s| {
                    for n in 0..threads {
                        let sum = &sum;
                        s.spawn(move || {
                            let rounds = if work > 0 { 60_000 } else { 400_000u64 };
                            let (mut x, mut ns) = (n * 0x1234_5678_9ABC + 0xF00D, 0);
                            for r in 0..rounds + 5_000 {
                                (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
                                let id = (0x7ACE_0000 + (x >> 20) % 500, 1);
                                let t = Instant::now();
                                std::hint::black_box(list(id, 0x1000, 1 << 20, None, (20, |k| Some(k as u32 * 32)), 0));
                                // (The first ones fill the thread's own.)
                                ns += if r < 5_000 { 0 } else { t.elapsed().as_nanos() as u64 };
                                for _ in 0..work {
                                    std::hint::black_box(x);
                                }
                            }
                            sum.fetch_add(ns * 1000 / rounds / threads, Ordering::Relaxed);
                        });
                    }
                });
                sum.into_inner() as f64 / 1000.0
            };
            race(1);
            let (mut v, mut won) = ([0.0; 2], 0);
            for p in 0..8 {
                let mut r = [0.0; 2];
                for on in if p % 2 == 0 { [0, 1] } else { [1, 0] } {
                    r[on] = race(on as u64);
                    v[on] += r[on] / 8.0;
                }
                won += (r[1] < r[0]) as u32;
            }
            println!("{threads}, {work} | {:.0} | {:.0} | {won} of 8", v[0], v[1]);
        }
    }
}
