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
//! `DS_VRAM_LIMIT_MIB=<n>` sets a lower limit, 0 none (the driver's budget alone, as before).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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

/// The limit after a reading of what is granted: it only falls, when the grant leaves less than
/// 256 MiB above it.
fn after(limit: u64, granted: u64) -> u64 {
    const KEEP: u64 = 256 << 20;
    if granted == 0 { limit } else { limit.min(granted.saturating_sub(KEEP)) }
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
    /// Per class: [requests, bytes asked, bytes refused by the driver, requests past the class's
    /// line, their bytes].
    by: [[AtomicU64; 5]; CLASSES.len()],
}

impl Ledger {
    pub const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Ledger { used: Z, granted: Z, counted: Z, asked: Z, peak: Z, over_most: Z, over_ms: Z, read_at: Z, by: [const { [Z; 5] }; CLASSES.len()] }
    }

    /// What this process holds of the card as far as known: never less than it does, but for what
    /// the driver takes for itself between two readings.
    pub fn held(&self) -> u64 {
        self.used.load(Relaxed) + self.granted.load(Relaxed).saturating_sub(self.counted.load(Relaxed)) + self.asked.load(Relaxed)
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
        self.asked.fetch_sub(size, Relaxed);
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
        if limit != 0 && used > limit {
            self.over_most.fetch_max(used - limit, Relaxed);
            if last != 0 {
                self.over_ms.fetch_add(now.saturating_sub(last), Relaxed);
            }
        }
    }

    fn line(&self, limit: u64) -> String {
        let mib = |v: u64| v >> 20;
        let by = CLASSES.iter().map(|&c| {
            let [n, asked, refused, past, past_bytes] = [0, 1, 2, 3, 4].map(|k| self.by[c as usize][k].load(Relaxed));
            format!("{} {n} ({} MiB; past the line {past}, {} MiB; refused by the driver {} MiB)", c.name(), mib(asked), mib(past_bytes), mib(refused))
        });
        format!(
            "    video memory limit {} MiB: {} MiB held by the driver's count, at most {}; {:.1} s past the limit, by at most {} MiB; asked for so far: {}\n",
            mib(limit),
            mib(self.held()),
            mib(self.peak.load(Relaxed)),
            self.over_ms.load(Relaxed) as f64 / 1000.0,
            mib(self.over_most.load(Relaxed)),
            by.collect::<Vec<_>>().join(", ")
        )
    }
}

pub static LEDGER: Ledger = Ledger::new();

/// The limit now; 0 before the first reading.
static LIMIT: AtomicU64 = AtomicU64::new(0);

/// `DS_VRAM_LIMIT_MIB`: a lower limit than the automatic one; 0: none.
fn chosen() -> Option<u64> {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var("DS_VRAM_LIMIT_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|m| m << 20))
}

/// Whether there is a limit (`DS_VRAM_LIMIT_MIB=0`: no).
pub fn on() -> bool {
    chosen() != Some(0)
}

/// The limit requests are held to; 0: none, or not known yet.
pub fn now() -> u64 {
    if on() { LIMIT.load(Relaxed) } else { 0 }
}

/// The limit after a reading: set at the first from the card's size, what is granted and
/// `simulated` (`DS_SIM_VRAM_MIB`: that very number, no margin), then only falling.
pub fn settle(card: u64, granted: u64, simulated: Option<u64>) -> u64 {
    let now = LIMIT.load(Relaxed);
    if now != 0 {
        return LIMIT.fetch_min(after(now, granted).max(1), Relaxed).min(after(now, granted).max(1));
    }
    let first = simulated.unwrap_or_else(|| at_start(card, granted, chosen().filter(|&c| c != 0))).max(1);
    match LIMIT.compare_exchange(0, first, Relaxed, Relaxed) {
        Ok(_) => {
            crate::info!("gpu: video memory limit {} MiB (the card {} MiB, granted {} MiB{}){}", first >> 20, card >> 20, granted >> 20, if simulated.is_some() { ", DS_SIM_VRAM_MIB" } else { "" }, if on() { "" } else { "; counted only, DS_VRAM_LIMIT_MIB=0" });
            first
        }
        Err(v) => v,
    }
}

/// The status line ("" before the first reading).
pub fn line() -> String {
    match LIMIT.load(Relaxed) {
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
    fn the_limit_leaves_the_desktop_its_part_and_only_falls() {
        assert_eq!(at_start(m(16_304), m(15_500), None), m(15_500) - m(16_304) / 20);
        assert_eq!(at_start(m(8_192), 0, None), m(8_192 - 512), "a small card's margin is 512 MiB");
        assert_eq!(at_start(m(16_304), m(15_500), Some(m(10_240))), m(10_240));
        assert_eq!(at_start(m(8_192), m(7_500), Some(m(12_288))), m(7_500 - 512), "a choice above the card's room is automatic");
        let l = m(10_000);
        assert_eq!(after(l, m(15_000)), l);
        assert_eq!(after(l, m(10_100)), m(10_100 - 256));
        assert_eq!(after(after(l, m(9_000)), m(15_000)), m(9_000 - 256), "it does not come back up");
        assert_eq!(after(l, 0), l, "not told");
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
