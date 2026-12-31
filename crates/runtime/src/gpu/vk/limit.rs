//! The video memory limit: one number for the launch that everything of this process on the card
//! is counted against, and the account of it (`Ledger`).
//!
//! What counts is the driver's own figure for this process (`heapUsage` of VK_EXT_memory_budget:
//! image slabs with their holes, the mirror's blocks whether their pages are bound or not, the
//! page table, staging, and the driver's own share), read every 20 ms, plus what was asked for
//! since. A request is on the account before the driver is asked (`Ledger::ask`) and off it again
//! if the driver refuses, so two threads never both count on the last room.
//!
//! A request that would pass its class's line (`Class::line`) is refused with no driver call; the
//! caller then takes system memory. So nothing of ours passes the limit; what the driver takes for
//! itself (pipelines' code, the swapchain) can, and `DRIVER_KEEPS` under the limit is left for it.
//! The advanced setting 'Video memory limit' sets a lower limit, `DS_VRAM_LIMIT_MIB=<n>` over it, 0 none (the driver's budget alone, as before).

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

/// What a request for video memory is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    /// Buffers, staging, the page table, render targets and storage images: what a frame cannot
    /// do without.
    Frame,
    /// Blocks of the mirror's pages. (Where sparse buffers take video memory only, NVIDIA, a page
    /// refused is read as zeros: so the mirror too has the reserve.)
    Mirror,
    /// Textures, copies of guest memory.
    Texture,
}

const CLASSES: [Class; 3] = [Class::Frame, Class::Mirror, Class::Texture];

/// What stays free under the limit for the driver's own share, which it takes without asking.
const DRIVER_KEEPS: u64 = 256 << 20;

/// What Windows counts for this process on the card and the driver's figure doesn't have: 604 MiB
/// in one title at any fill of the card and with any program, 370 to 410 in three others
/// (RX 9070 XT, 19 runs, 2026-12-24), of which `DRIVER_KEEPS` covers a part. A limit of 12,288 MiB
/// held by the driver's figure stood at 12,446 in Windows' own, which is the one a player sees.
const UNSEEN: u64 = if cfg!(windows) { 512 << 20 } else { 0 };

/// The limit in the driver's figure for the player's choice `c`, in the system's: less `unseen`.
/// (The automatic limit has its margin under what the system grants, larger than this.)
fn in_drivers_count(c: u64, unseen: u64) -> u64 {
    if c == 0 { 0 } else { c.saturating_sub(unseen).max(1) }
}

/// What only a frame's needs and the mirror may use, for what they ask while memory freed is still
/// held by frames in flight: 6 % of the limit, at least 512 MiB.
fn reserve(limit: u64) -> u64 {
    (limit / 100 * 6).max(512 << 20)
}

impl Class {
    fn name(self) -> &'static str {
        match self {
            Class::Frame => "buffers",
            Class::Mirror => "the mirror",
            Class::Texture => "textures",
        }
    }

    /// How far this class may fill the card under `limit` (0: no limit).
    fn line(self, limit: u64) -> u64 {
        match (limit, self) {
            (0, _) => u64::MAX,
            (l, Class::Texture) => l.saturating_sub(reserve(l)),
            (l, _) => l.saturating_sub(DRIVER_KEEPS),
        }
    }
}

/// What the desktop and other programs keep of the card: 5 %, at least 512 MiB.
fn margin(card: u64) -> u64 {
    (card / 20).max(512 << 20)
}

/// The limit at the start for a card of `card` bytes of which the driver grants this process
/// `granted` (0: not told), and the choice `chosen` (the player's): the smaller of the two, less
/// the margin; a choice below that takes its place, one above it changes nothing.
fn at_start(card: u64, granted: u64, chosen: Option<u64>) -> u64 {
    let room = if granted == 0 { card } else { card.min(granted) };
    let auto = room.saturating_sub(margin(card));
    chosen.map_or(auto, |c| c.min(auto))
}

/// What `granted` leaves of the limit: all of it, unless less than 256 MiB of the grant would be
/// free above it.
fn after(limit: u64, granted: u64) -> u64 {
    const KEEP: u64 = 256 << 20;
    if granted == 0 { limit } else { limit.min(granted.saturating_sub(KEEP)) }
}

/// How much images may take of the PC's memory for want of video memory, of which `free` bytes
/// were free at the start (0: not known): a quarter for textures, at least 1 GiB, at most `most`;
/// what a frame cannot do without may go on to `most`.
pub fn system_cap(free: u64, most: u64, class: Class) -> u64 {
    match class {
        Class::Texture if free != 0 => (free / 4).max(1 << 30).min(most),
        _ => most,
    }
}

/// Whether `size` more bytes may go to the PC's memory for `class`, with `held` there, `free` at
/// the start, `commit` left of Windows' commit (None: no such limit).
pub fn system_takes(class: Class, held: u64, size: u64, free: u64, most: u64, commit: Option<u64>) -> bool {
    held.saturating_add(size) <= system_cap(free, most, class) && commit.is_none_or(|c| c >= commit_keeps(class).saturating_add(size))
}

/// What stays of Windows' commit after a request for `class`: Windows ends the game's own
/// allocations when it runs out (issue #38). An image refused is made again or drawn from
/// elsewhere, a page of the mirror refused is read as zeros: so the mirror's blocks may go on to
/// 1 GiB where everything else stops at 4 (`DS_MIRROR_COMMIT_GIB=4`: the mirror too, as before).
fn commit_keeps(class: Class) -> u64 {
    static MIRROR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    match class {
        Class::Mirror => *MIRROR.get_or_init(|| std::env::var("DS_MIRROR_COMMIT_GIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1).clamp(1, 4) << 30),
        _ => 4 << 30,
    }
}

/// Whether the mirror's blocks, `held` bytes of video memory, have their share of the limit
/// (`percent` of it, `tune mirror_share`), so that `size` more come from the PC's memory where that is possible: what it takes past that,
/// the images lack, and one shader reads less through the mirror than from textures.
pub fn mirror_full(limit: u64, held: u64, size: u64, percent: u64) -> bool {
    limit != 0 && held.saturating_add(size) > limit / 100 * percent
}

/// Whether `size` more bytes leave the card, `used` bytes in use, under the line where the image
/// cache's clean-up starts (`marks`): memory nobody is short of.
pub fn has_room(limit: u64, used: u64, size: u64) -> bool {
    used.saturating_add(size) <= marks(limit).0
}

/// Where the image cache's clean-up starts and where it stops, for a limit (or a budget below it)
/// of `limit` bytes: a little under the textures' line, so that room is made before a request is
/// refused, and 4 % (at least 512 MiB) further down, so that it does not start again at once.
pub fn marks(limit: u64) -> (u64, u64) {
    let start = Class::Texture.line(limit).saturating_sub((limit / 100 * 2).max(128 << 20));
    (start, start.saturating_sub((limit / 100 * 4).max(512 << 20)))
}

/// What the clean-up has to free with `used` bytes in use, the marks `(start, stop)`, and whether
/// a request was refused lately (`refused`: then down to the lower mark too, though the upper one
/// was not reached: the request was larger than what lies between it and the line). Nothing under
/// the lower mark: what is refused there does not fit for its size, and dropping what the title
/// draws with only has it made again.
pub fn to_free(used: u64, (start, stop): (u64, u64), refused: bool) -> u64 {
    if used > start || refused { used.saturating_sub(stop) } else { 0 }
}

/// The account. All sizes in bytes; atomics only, touched where memory is allocated or read.
pub struct Ledger {
    /// The driver's figure at the last reading.
    used: AtomicU64,
    /// Granted by the driver since the start, and how much of that the last reading has in it.
    /// (A sum that only grows and a mark on it: two readings at once cannot take a grant off twice.)
    granted: AtomicU64,
    counted: AtomicU64,
    /// Asked of the driver, not answered yet.
    asked: AtomicU64,
    peak: AtomicU64,
    /// The most past the limit, and for how long in all (ms), by the readings.
    over_most: AtomicU64,
    over_ms: AtomicU64,
    read_at: AtomicU64,
    /// Given back of what was granted (`freed`), so that a reading splits into ours and the
    /// driver's own; that at the last reading and at most, and the limit then.
    freed: AtomicU64,
    own: AtomicU64,
    own_most: AtomicU64,
    limit_then: AtomicU64,
    /// Which `CAUSES` took it past the limit this time (0: it is not past it, else its index + 1),
    /// and per cause: [times, ms].
    why: AtomicU64,
    causes: [[AtomicU64; 2]; CAUSES.len()],
    /// Per class: [requests, bytes asked, bytes refused by the driver, requests past the class's
    /// line, their bytes].
    by: [[AtomicU64; 5]; CLASSES.len()],
}

/// What can take the process past its limit though every request is held to it.
const CAUSES: [&str; 3] = ["the limit fell", "the driver's own share grew", "our own memory grew"];

impl Ledger {
    pub const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Ledger { used: Z, granted: Z, counted: Z, asked: Z, peak: Z, over_most: Z, over_ms: Z, read_at: Z, freed: Z, own: Z, own_most: Z, limit_then: Z, why: Z, causes: [const { [Z; 2] }; CAUSES.len()], by: [const { [Z; 5] }; CLASSES.len()] }
    }

    /// What this process holds of the card as far as known: never less than it does, but for what
    /// the driver takes for itself between two readings.
    pub fn held(&self) -> u64 {
        // (What is asked is read before what is granted: `answered` adds to the second before it
        // takes from the first, so bytes on their way count twice at worst and are never missed.)
        let asked = self.asked.load(Acquire);
        self.used.load(Relaxed) + self.granted.load(Relaxed).saturating_sub(self.counted.load(Relaxed)) + asked
    }

    /// Whether `size` more bytes would pass the class's line.
    pub fn past(&self, class: Class, size: u64, limit: u64) -> bool {
        self.held().saturating_add(size) > class.line(limit)
    }

    /// `size` bytes on the account, before the driver is asked: false, and off it again, when they
    /// pass the class's line. (Two threads asking for the last room at once may both be refused,
    /// never both be let through.)
    #[must_use]
    pub fn ask(&self, class: Class, size: u64, limit: u64) -> bool {
        self.asked.fetch_add(size, Relaxed);
        let c = &self.by[class as usize];
        if self.held() > class.line(limit) {
            self.asked.fetch_sub(size, Relaxed);
            c[3].fetch_add(1, Relaxed);
            c[4].fetch_add(size, Relaxed);
            return false;
        }
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(size, Relaxed);
        self.peak.fetch_max(self.held(), Relaxed);
        true
    }

    /// The driver's answer to `ask`.
    pub fn answered(&self, class: Class, size: u64, granted: bool) {
        // (Granted first: between the two the bytes count twice, never not at all.)
        if granted {
            self.granted.fetch_add(size, Relaxed);
        } else {
            self.by[class as usize][2].fetch_add(size, Relaxed);
        }
        self.asked.fetch_sub(size, Release);
    }

    /// `size` bytes granted earlier were given back to the driver. (The account itself follows at
    /// the next reading: until then it is too high, never too low.)
    pub fn freed(&self, size: u64) {
        self.freed.fetch_add(size, Relaxed);
    }

    /// To be taken before the driver is read (`read`).
    pub fn before_reading(&self) -> u64 {
        self.granted.load(Relaxed)
    }

    /// The driver's figure `used` at `now` ms, read after `before` (`before_reading`): what was
    /// granted by then is in it, what was granted while it was read stays on the account.
    pub fn read(&self, now: u64, used: u64, before: u64, limit: u64) {
        self.used.store(used, Relaxed);
        self.counted.fetch_max(before, Relaxed);
        self.peak.fetch_max(used, Relaxed);
        let last = self.read_at.swap(now, Relaxed);
        let own = used.saturating_sub(before.saturating_sub(self.freed.load(Relaxed)));
        let grew = own.saturating_sub(self.own.swap(own, Relaxed));
        self.own_most.fetch_max(own, Relaxed);
        let limit_then = self.limit_then.swap(limit, Relaxed);
        if limit == 0 || used <= limit {
            self.why.store(0, Relaxed);
            return;
        }
        self.over_most.fetch_max(used - limit, Relaxed);
        if self.why.load(Relaxed) == 0 {
            // (Whichever is enough by itself: without it, it would be under the limit still.)
            let why = if used <= limit_then { 0 } else if used - grew <= limit { 1 } else { 2 };
            self.why.store(why as u64 + 1, Relaxed);
            self.causes[why][0].fetch_add(1, Relaxed);
        }
        if last != 0 {
            let ms = now.saturating_sub(last);
            self.over_ms.fetch_add(ms, Relaxed);
            self.causes[self.why.load(Relaxed).max(1) as usize - 1][1].fetch_add(ms, Relaxed);
        }
    }

    fn line(&self, limit: u64) -> String {
        let mib = |v: u64| v >> 20;
        let by = CLASSES.iter().map(|&c| {
            let [n, asked, refused, past, past_bytes] = [0, 1, 2, 3, 4].map(|k| self.by[c as usize][k].load(Relaxed));
            format!("{} {n} ({} MiB; past the line {past}, {} MiB; refused by the driver {} MiB)", c.name(), mib(asked), mib(past_bytes), mib(refused))
        });
        let causes: Vec<String> = CAUSES
            .iter()
            .zip(&self.causes)
            .filter(|(_, c)| c[0].load(Relaxed) != 0)
            .map(|(name, c)| format!("{name} {} times, {:.1} s", c[0].load(Relaxed), c[1].load(Relaxed) as f64 / 1000.0))
            .collect();
        format!(
            "    video memory limit {} MiB: {} MiB held by the driver's count, at most {}; the driver's own share of it {} MiB, at most {}; {:.1} s past the limit, by at most {} MiB{}; asked for so far: {}\n",
            mib(limit),
            mib(self.held()),
            mib(self.peak.load(Relaxed)),
            mib(self.own.load(Relaxed)),
            mib(self.own_most.load(Relaxed)),
            self.over_ms.load(Relaxed) as f64 / 1000.0,
            mib(self.over_most.load(Relaxed)),
            if causes.is_empty() { String::new() } else { format!(" ({})", causes.join(", ")) },
            by.collect::<Vec<_>>().join(", ")
        )
    }
}

pub static LEDGER: Ledger = Ledger::new();

/// The limit over the launch. A grant that no longer covers it holds requests back at once; once
/// that has lasted `HOLDS_MS`, the limit itself falls, to the most granted in that time, and stays
/// there. (One low reading alone, another program's start, does not make the session's limit.)
pub struct Limit {
    /// 0: not known yet.
    limit: AtomicU64,
    current: AtomicU64,
    /// Since when (ms; 0: not) the grant is short, and the most it left since.
    short_since: AtomicU64,
    short_most: AtomicU64,
}

const HOLDS_MS: u64 = 2000;

impl Limit {
    pub const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Limit { limit: Z, current: Z, short_since: Z, short_most: Z }
    }

    /// A reading of what is `granted`, at `now` ms (from 1).
    fn reading(&self, now: u64, granted: u64) -> u64 {
        let limit = self.limit.load(Relaxed);
        let left = after(limit, granted).max(1);
        self.current.store(left, Relaxed);
        if left >= limit {
            self.short_since.store(0, Relaxed);
            return left;
        }
        let since = self.short_since.load(Relaxed);
        if since == 0 {
            self.short_most.store(left, Relaxed);
            self.short_since.store(now, Relaxed);
            return left;
        }
        let most = self.short_most.fetch_max(left, Relaxed).max(left);
        if now >= since + HOLDS_MS {
            self.limit.store(most, Relaxed);
            self.short_since.store(0, Relaxed);
            crate::info!("gpu: video memory limit {} MiB from now on, {} before: the driver grants {} MiB", most >> 20, limit >> 20, granted >> 20);
        }
        left
    }
}

static LIMIT: Limit = Limit::new();

/// A lower limit than the automatic one, bytes: `DS_VRAM_LIMIT_MIB` (0: no limit), else the
/// player's (the advanced setting 'Video memory limit', read once a start). None: automatic.
fn chosen() -> Option<u64> {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let players = || dsconfig::advanced::VIDEO_MEMORY_LIMIT.chosen(&dsconfig::paths::Paths::current());
        choice(std::env::var("DS_VRAM_LIMIT_MIB").ok().as_deref(), players)
    })
}

/// `chosen` from the switch (MiB) and the setting's key (GB); a switch that is no number counts
/// as not set.
fn choice(switch: Option<&str>, players: impl FnOnce() -> Option<&'static str>) -> Option<u64> {
    let mib = switch.and_then(|v| v.trim().parse::<u64>().ok()).map(|m| m << 20);
    mib.or_else(|| players()?.parse::<u64>().ok().map(|g| g << 30))
}

/// Whether there is a limit (`DS_VRAM_LIMIT_MIB=0`: no).
pub fn on() -> bool {
    chosen() != Some(0)
}

/// The limit requests are held to; 0: none, or not known yet.
pub fn now() -> u64 {
    if on() { LIMIT.current.load(Relaxed) } else { 0 }
}

/// The limit after a reading: set at the first from the card's size, what is granted and
/// `simulated` (`DS_SIM_VRAM_MIB`: that very number, no margin), then only falling (`Limit::reading`).
pub fn settle(now: u64, card: u64, granted: u64, simulated: Option<u64>) -> u64 {
    if LIMIT.limit.load(Relaxed) != 0 {
        return LIMIT.reading(now, granted);
    }
    let first = simulated.unwrap_or_else(|| at_start(card, granted, chosen().filter(|&c| c != 0).map(|c| in_drivers_count(c, UNSEEN)))).max(1);
    match LIMIT.limit.compare_exchange(0, first, Relaxed, Relaxed) {
        Ok(_) => {
            LIMIT.current.store(first, Relaxed);
            crate::info!("gpu: video memory limit {} MiB (the card {} MiB, granted {} MiB{}){}", first >> 20, card >> 20, granted >> 20, if simulated.is_some() { ", DS_SIM_VRAM_MIB".to_string() } else { chosen().filter(|&c| c != 0).map_or(String::new(), |c| format!(", {} MiB chosen, of which {} are the driver's own that it doesn't report", c >> 20, UNSEEN >> 20)) }, if on() { "" } else { "; counted only, DS_VRAM_LIMIT_MIB=0" });
            first
        }
        Err(v) => v,
    }
}

/// The status line ("" before the first reading).
pub fn line() -> String {
    match LIMIT.current.load(Relaxed) {
        0 => String::new(),
        l => LEDGER.line(l),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn m(v: u64) -> u64 {
        v << 20
    }

    #[test]
    fn the_limit_leaves_the_desktop_its_part() {
        assert_eq!(at_start(m(16_304), m(15_500), None), m(15_500) - m(16_304) / 20);
        assert_eq!(at_start(m(8_192), 0, None), m(8_192 - 512), "a small card's margin is 512 MiB");
        assert_eq!(at_start(m(16_304), m(15_500), Some(m(10_240))), m(10_240));
        assert_eq!(at_start(m(8_192), m(7_500), Some(m(12_288))), m(7_500 - 512), "a choice above the card's room is automatic");
        let l = m(10_000);
        assert_eq!(after(l, m(15_000)), l);
        assert_eq!(after(l, m(10_100)), m(10_100 - 256));
        assert_eq!(after(l, 0), l, "not told");
    }

    /// What the system counts beside the driver's figure (606 MiB at most, steady) fits under every
    /// choice with the lines full; the automatic limit is as it was.
    #[test]
    fn a_choice_holds_in_the_systems_count() {
        for gb in [6, 8, 10, 12] {
            let choice = gb << 30;
            let l = at_start(m(16_304), m(15_419), Some(in_drivers_count(choice, m(512))));
            for class in CLASSES {
                assert!(class.line(l) + m(606) <= choice, "{gb} GB, {class:?}");
            }
            assert!(Class::Frame.line(choice) + m(604) > choice, "without it the limit is passed");
        }
        assert_eq!(at_start(m(16_304), m(15_419), None), m(15_419) - m(16_304) / 20);
        assert_eq!(in_drivers_count(0, m(512)), 0, "no limit stays none");
    }

    /// Every choice the app offers is a limit; the switch goes before it.
    #[test]
    fn the_players_choice_is_the_limit() {
        for c in dsconfig::advanced::VIDEO_MEMORY_LIMIT.choices {
            let gb: u64 = c.label.strip_suffix(" GB").unwrap().parse().unwrap();
            assert_eq!(choice(None, || Some(c.key)), Some(gb << 30), "{}", c.key);
        }
        assert_eq!(choice(None, || None), None);
        assert_eq!(choice(Some("9000"), || Some("8")), Some(m(9000)));
        assert_eq!(choice(Some("0"), || Some("8")), Some(0));
        assert_eq!(choice(Some("x"), || Some("8")), Some(8 << 30));
    }

    #[test]
    fn the_limit_only_falls_and_not_for_one_low_reading() {
        let l = Limit::new();
        l.limit.store(m(10_000), Relaxed);
        assert_eq!(l.reading(1, m(15_000)), m(10_000));
        assert_eq!(l.reading(100, m(3_000)), m(2_744), "held back at once");
        assert_eq!(l.reading(150, m(15_000)), m(10_000), "one low reading is over with it");
        l.reading(5_000, m(8_000));
        l.reading(6_000, m(9_000));
        l.reading(7_000, m(8_500));
        assert_eq!(l.limit.load(Relaxed), m(9_000 - 256), "2 s of it: the most granted in them");
        assert_eq!(l.reading(9_000, m(15_000)), m(9_000 - 256), "it does not come back up");
    }

    /// Bytes are counted from the request on, through the driver's answer, to the reading that
    /// has them; what is granted while the driver is read is not lost.
    #[test]
    fn a_request_is_never_off_the_account_in_between() {
        let l = Ledger::new();
        l.read(1, m(1000), l.before_reading(), m(2000));
        assert!(l.ask(Class::Texture, m(64), 0));
        assert_eq!(l.held(), m(1064));
        let before = l.before_reading();
        l.answered(Class::Texture, m(64), true);
        l.read(20, m(1000), before, m(2000));
        assert_eq!(l.held(), m(1064), "granted after the reading began");
        l.read(40, m(1064), l.before_reading(), m(2000));
        assert_eq!(l.held(), m(1064));
        assert!(l.ask(Class::Mirror, m(64), 0));
        l.answered(Class::Mirror, m(64), false);
        assert_eq!(l.held(), m(1064), "refused: off again");
        assert_eq!(l.peak.load(Relaxed), m(1128));
    }

    #[test]
    fn two_readings_at_once_take_a_grant_off_once() {
        let l = Ledger::new();
        let grant = |n| {
            assert!(l.ask(Class::Frame, n, 0));
            l.answered(Class::Frame, n, true);
        };
        grant(m(100));
        let (a, b) = (l.before_reading(), l.before_reading());
        l.read(1, m(100), a, 0);
        grant(m(64));
        l.read(2, m(100), b, 0);
        assert_eq!(l.held(), m(164));
    }

    /// Textures stop at the reserve, the frame's needs and the mirror go on to what is the
    /// driver's; a refused request is off the account.
    #[test]
    fn each_class_stops_at_its_line() {
        let limit = m(8192);
        assert_eq!(Class::Texture.line(limit), m(8192 - 512));
        assert_eq!(Class::Texture.line(m(20_000)), m(20_000 - 1200));
        let l = Ledger::new();
        l.read(1, m(8192 - 512 - 64), 0, limit);
        assert!(l.past(Class::Texture, m(65), limit) && !l.past(Class::Texture, m(64), limit));
        assert!(!l.ask(Class::Texture, m(65), limit));
        assert_eq!(l.held(), m(8192 - 512 - 64));
        for (class, size, fits) in [(Class::Texture, 64, true), (Class::Texture, 1, false), (Class::Mirror, 64, true), (Class::Frame, 192, true), (Class::Frame, 1, false), (Class::Mirror, 1, false)] {
            assert_eq!(l.ask(class, m(size), limit), fits, "{class:?} {size}");
            if fits {
                l.answered(class, m(size), true);
            }
        }
        assert_eq!(l.held(), limit - DRIVER_KEEPS);
        assert!(!l.past(Class::Frame, m(100_000), 0), "no limit");
    }

    #[test]
    fn the_pcs_memory_has_a_limit_too() {
        let (gb, most) = (1u64 << 30, 8u64 << 30);
        let takes = |class, held, free, commit| system_takes(class, held, m(64), free, most, commit);
        assert!(takes(Class::Texture, 2 * gb, 12 * gb, None));
        assert!(!takes(Class::Texture, 3 * gb, 12 * gb, None), "a quarter of what was free");
        assert!(takes(Class::Frame, 3 * gb, 12 * gb, None), "a render target all the same");
        assert!(!takes(Class::Frame, 8 * gb, 12 * gb, None));
        assert!(takes(Class::Texture, 7 * gb, 60 * gb, None) && !takes(Class::Texture, 8 * gb, 60 * gb, None));
        assert!(!takes(Class::Frame, 0, 12 * gb, Some(4 * gb)) && takes(Class::Frame, 0, 12 * gb, Some(5 * gb)), "the commit kept for the game");
        assert!(!takes(Class::Texture, 0, 12 * gb, Some(2 * gb)) && takes(Class::Mirror, 0, 12 * gb, Some(2 * gb)), "a page of the mirror goes on where images stop");
        assert!(!takes(Class::Mirror, 0, 12 * gb, Some(gb)) && !takes(Class::Mirror, 8 * gb, 12 * gb, None), "but not without an end");
        assert!(takes(Class::Texture, 7 * gb, 0, None), "not known: as before");
    }

    #[test]
    fn the_marks_lie_under_the_textures_line() {
        for l in [6, 8, 10, 12, 16, 24].map(|g| g << 30) {
            let (start, stop) = marks(l);
            assert!(stop + (512 << 20) <= start && start + (128 << 20) <= Class::Texture.line(l), "{l}");
            assert!(stop > l / 2, "{l}");
        }
    }

    /// A set of images that comes back every few flips and does not all fit: with the marks the
    /// clean-up ends; asking for a GiB at every look while requests are refused, as before, it
    /// went on at any fill (one race on a 16 GB card, 2026-12-23: 93 GB evicted).
    #[test]
    fn the_clean_up_ends_under_the_lower_mark() {
        let marks = marks(8 << 30);
        assert_eq!(to_free(marks.0, marks, false), 0);
        let mut used = marks.0 + m(100);
        let n = to_free(used, marks, false);
        used -= n;
        assert_eq!(used, marks.1);
        assert_eq!(to_free(used, marks, true), 0, "refused all the same: nothing more to drop");
        used += m(300);
        assert_eq!(to_free(used, marks, false), 0, "what came back does not start it again");
        assert_eq!(to_free(used, marks, true), m(300));
    }

    /// Four threads on the last room: what is let through never passes the line.
    #[test]
    fn the_last_room_goes_out_once() {
        let l = Ledger::new();
        let limit = 1 << 30;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..2000 {
                        if l.ask(Class::Frame, 1 << 20, limit) {
                            l.answered(Class::Frame, 1 << 20, true);
                        }
                    }
                });
            }
        });
        assert!(l.held() <= Class::Frame.line(limit));
        assert!(l.held() > Class::Frame.line(limit) - (8 << 20), "and it is used");
    }

    #[test]
    fn two_threads_both_count() {
        let l = Ledger::new();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for i in 0..1000 {
                        assert!(l.ask(Class::Frame, 3, 0));
                        l.answered(Class::Frame, 3, i % 2 == 0);
                    }
                });
            }
        });
        assert_eq!(l.held(), 4 * 500 * 3);
    }

    #[test]
    fn the_mirror_has_a_share() {
        let block = m(64);
        assert!(!mirror_full(m(8192), m(2368), block, 30) && mirror_full(m(8192), m(2432), block, 30));
        assert!(!mirror_full(m(14_700), m(3_900), block, 30), "what a large title takes on a 16 GB card");
        assert!(mirror_full(m(13_811), m(4_416), block, 30) && !mirror_full(m(13_811), m(7_104), block, 60), "a title that reads much of its memory directly");
        assert!(!mirror_full(0, m(90_000), block, 30), "no limit");
        // (A 16 GB card: 10.2 GiB in use is room, 12.7 is where images begin to be given back.)
        assert!(has_room(m(13_811), m(10_244), block) && !has_room(m(13_811), m(12_700), block));
        let (start, _) = marks(m(8192));
        assert!(has_room(m(8192), start - block, block) && !has_room(m(8192), start - block + 1, block));
    }

    /// Every way past the limit is told by its cause.
    #[test]
    fn past_the_limit_has_a_cause() {
        let l = Ledger::new();
        let limit = m(1000);
        assert!(l.ask(Class::Frame, m(600), 0));
        l.answered(Class::Frame, m(600), true);
        let times = |l: &Ledger| [0, 1, 2].map(|c| l.causes[c][0].load(Relaxed));
        l.read(1, m(900), l.before_reading(), limit);
        assert_eq!(l.own.load(Relaxed), m(300));
        l.read(20, m(1100), l.before_reading(), limit);
        assert_eq!(times(&l), [0, 1, 0], "nothing more of ours: the driver's");
        l.read(40, m(1150), l.before_reading(), limit);
        assert_eq!((times(&l), l.causes[1][1].load(Relaxed)), ([0, 1, 0], 39), "still the same time");
        l.freed(m(300));
        l.read(60, m(850), l.before_reading(), limit);
        assert_eq!(l.own.load(Relaxed), m(550));
        l.read(80, m(850), l.before_reading(), m(800));
        assert_eq!(times(&l), [1, 1, 0]);
        l.read(100, m(700), l.before_reading(), m(800));
        assert!(l.ask(Class::Frame, m(400), 0));
        l.answered(Class::Frame, m(400), true);
        l.read(120, m(1100), l.before_reading(), m(800));
        assert_eq!(times(&l), [1, 1, 1]);
        assert!(l.line(limit).contains("the driver's own share grew 1 times"));
    }

    #[test]
    fn time_past_the_limit_is_the_readings_own() {
        let l = Ledger::new();
        l.read(100, m(900), 0, m(1000));
        l.read(120, m(1100), 0, m(1000));
        l.read(150, m(1300), 0, m(1000));
        l.read(2170, m(1500), 0, m(1000));
        l.read(2190, m(1000), 0, m(1000));
        assert_eq!((l.over_ms.load(Relaxed), l.over_most.load(Relaxed)), (2070, m(500)));
        assert!(l.line(m(1000)).contains("2.1 s past the limit, by at most 500 MiB"));
    }
}
