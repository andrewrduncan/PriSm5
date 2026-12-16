//! Controller recordings: `DS_INPUT_RECORD=<file>` writes what the controllers do,
//! `DS_INPUT_REPLAY=<file>` plays it back in their place.
//!
//! Loading times differ between runs, so a recording is not one timeline: it is cut at marks, the
//! moments the title reaches (its first frame, a movie beginning, a text box opening, a save
//! mounted), and input times count from the last mark. A replay that comes to a mark waits until
//! the title reaches it too, what was held then still held: the hold may be what gets it there (an
//! intro skipped by holding a button; released at the mark, the replay waited for ever).
//!
//! Times are the title's frames (flips) since the mark: over a frame that took long the title
//! turns and walks by a frame, not by the time that passed, and a replay by the clock drifted off
//! course within seconds. (`DS_INPUT_CLOCK=ms` replays by the clock.)
//!
//! `DS_INPUT_START=<draws a frame>:<frames>` adds the mark `start`, the last one: the first time
//! the title draws at least so much for so many frames in a row (a level, loaded and shown). What
//! follows is one count of frames from there, however long the loading before it took.
//!
//! A recording begins with a short rumble, at the title's first frame. While one is made or
//! played the keyboard is not read (it is not recorded).
//!
//! Lines: `mark <name>`, `<frames>/<ms since the mark> <buttons hex> <lt> <rt> <lx> <ly> <rx> <ry>`
//! (a controller state, XInput's values, held until the next line; the milliseconds alone in
//! recordings from before) and `end <frames>/<ms>`; `#` comments.

use crate::platform::controller::{XINPUT_GAMEPAD, XINPUT_STATE};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

type Pad = (u16, u8, u8, i16, i16, i16, i16);
const REST: Pad = (0, 0, 0, 0, 0, 0, 0);

/// A moment since the last mark: frames and milliseconds.
type At = (u64, u64);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Line {
    Mark(String),
    State(At, Pad),
    End(At),
}

/// The title's frames so far.
fn flips() -> u64 {
    crate::gpu::FRAMES.load(Relaxed)
}

/// `frames/ms`, or the milliseconds alone (frames of a title at 60 a second then).
fn parse_at(w: &str) -> Option<At> {
    match w.split_once('/') {
        Some((f, ms)) => Some((f.parse().ok()?, ms.parse().ok()?)),
        None => w.parse::<u64>().ok().map(|ms| (ms * 60 / 1000, ms)),
    }
}

struct Recorder {
    out: std::fs::File,
    base: Instant,
    base_flip: u64,
    last: Pad,
}

struct Player {
    lines: VecDeque<Line>,
    base: Instant,
    base_flip: u64,
    by_clock: bool,
    now: Pad,
    packet: u32,
    /// Times each mark was reached, and how many of them the replay has used.
    reached: HashMap<String, u32>,
    used: HashMap<String, u32>,
    waiting: Option<Instant>,
    done: bool,
}

fn parse(text: &str) -> Result<VecDeque<Line>, String> {
    let mut v = VecDeque::new();
    for (n, l) in text.lines().enumerate() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let bad = || format!("line {}: '{l}'", n + 1);
        let w: Vec<&str> = l.split_whitespace().collect();
        v.push_back(match w[0] {
            "mark" => Line::Mark(w.get(1).ok_or_else(bad)?.to_string()),
            "end" => Line::End(w.get(1).and_then(|x| parse_at(x)).ok_or_else(bad)?),
            _ if w.len() == 8 => {
                let i = |k: usize| w[k].parse::<i16>().map_err(|_| bad());
                let b = |k: usize| w[k].parse::<u8>().map_err(|_| bad());
                Line::State(parse_at(w[0]).ok_or_else(bad)?, (u16::from_str_radix(w[1], 16).map_err(|_| bad())?, b(2)?, b(3)?, i(4)?, i(5)?, i(6)?, i(7)?))
            }
            _ => return Err(bad()),
        });
    }
    Ok(v)
}

impl Player {
    fn new(lines: VecDeque<Line>, now: Instant, by_clock: bool) -> Player {
        Player { lines, base: now, base_flip: 0, by_clock, now: REST, packet: 1, reached: HashMap::new(), used: HashMap::new(), waiting: None, done: false }
    }

    /// The controller at `now`. Every stick move due is taken at once (one a poll, they queued up
    /// behind a slower title and the presses after them came late), a change of buttons one a
    /// poll, so that a press never vanishes between two polls.
    fn poll(&mut self, now: Instant, flip: u64) -> Pad {
        let pressed = |p: &Pad| (p.0, p.1 > 30, p.2 > 30);
        let mut changed = false;
        loop {
            let (ms, frames) = (now.saturating_duration_since(self.base).as_millis() as u64, flip.saturating_sub(self.base_flip));
            let by_clock = self.by_clock;
            let due = |t: At| if by_clock { t.1 <= ms } else { t.0 <= frames };
            match self.lines.front() {
                Some(Line::Mark(m)) => {
                    let used = self.used.get(m).copied().unwrap_or(0);
                    if self.reached.get(m).copied().unwrap_or(0) <= used {
                        if self.waiting.is_none() {
                            self.waiting = Some(now);
                            crate::info!("input replay: waiting for mark {m}");
                        }
                        return self.now;
                    }
                    let waited = self.waiting.take().map_or(0, |t| now.saturating_duration_since(t).as_millis());
                    crate::info!("input replay: mark {m} reached (waited {waited} ms)");
                    self.used.insert(m.clone(), used + 1);
                    self.base = now;
                    self.base_flip = flip;
                    self.lines.pop_front();
                }
                Some(&Line::State(t, p)) if due(t) => {
                    if pressed(&p) != pressed(&self.now) {
                        if changed {
                            return self.now;
                        }
                        changed = true;
                    }
                    self.lines.pop_front();
                    self.set(p);
                }
                Some(&Line::End(t)) if due(t) => {
                    self.lines.pop_front();
                }
                Some(_) => return self.now,
                None => {
                    if !self.done {
                        self.done = true;
                        self.set(REST);
                        crate::info!("input replay: done");
                    }
                    return self.now;
                }
            }
        }
    }

    /// The starting point: the count begins here, and what the recording had left before it
    /// (loading took it longer) is over.
    fn start(&mut self, now: Instant, flip: u64) {
        let Some(at) = self.lines.iter().position(|l| *l == Line::Mark("start".into())) else { return };
        let held = self.lines.iter().take(at).rev().find_map(|l| if let Line::State(_, p) = l { Some(*p) } else { None });
        self.lines.drain(..=at);
        if let Some(p) = held {
            self.set(p);
        }
        (self.base, self.base_flip, self.waiting) = (now, flip, None);
        crate::info!("input replay: start reached, {at} line(s) before it left out");
    }

    fn set(&mut self, p: Pad) {
        if p != self.now {
            self.now = p;
            self.packet = self.packet.wrapping_add(1);
        }
    }
}

/// `DS_INPUT_START`: draws a frame, frames in a row.
fn start_at() -> Option<(u64, u64)> {
    static S: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *S.get_or_init(|| {
        let v = std::env::var("DS_INPUT_START").ok()?;
        let r = v.split_once(':').and_then(|(d, n)| Some((d.trim().parse().ok()?, n.trim().parse().ok()?)));
        if r.is_none() {
            crate::error!("DS_INPUT_START ignored: '{v}' (want draws:frames)");
        }
        r
    })
}

static STARTED: AtomicBool = AtomicBool::new(false);

/// A recording is made or played.
pub fn on() -> bool {
    recorder().is_some() || player().is_some()
}

/// Frames in a row with at least `draws` draws, from the totals at each frame.
struct Steady {
    last: u64,
    run: u64,
}

impl Steady {
    fn frame(&mut self, total: u64, draws: u64) -> u64 {
        self.run = if total.saturating_sub(self.last) >= draws { self.run + 1 } else { 0 };
        self.last = total;
        self.run
    }
}

/// The title showed a frame.
pub fn frame() {
    static STEADY: Mutex<Steady> = Mutex::new(Steady { last: 0, run: 0 });
    static FIRST: AtomicBool = AtomicBool::new(true);
    if FIRST.swap(false, Relaxed) && recorder().is_some() && player().is_none() {
        crate::info!("input recording: begun (rumble)");
        let _ = std::thread::Builder::new().name("input-start".into()).spawn(|| {
            // (Until a controller has been read there is none to rumble.)
            for _ in 0..100 {
                if super::pad_connected() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            super::rumble(0xFFFF, 0xFFFF);
            std::thread::sleep(Duration::from_millis(800));
            super::rumble(0, 0);
        });
    }
    let Some((draws, frames)) = start_at() else { return };
    if STARTED.load(Relaxed) {
        return;
    }
    if STEADY.lock().frame(crate::gpu::cp::DRAWS.load(Relaxed), draws) >= frames {
        reach("start");
        STARTED.store(true, Relaxed);
        crate::info!("input start: the starting point is reached");
    }
}

fn recorder() -> Option<&'static Mutex<Recorder>> {
    static R: OnceLock<Option<Mutex<Recorder>>> = OnceLock::new();
    R.get_or_init(|| {
        let path = std::env::var_os("DS_INPUT_RECORD")?;
        match std::fs::File::create(&path) {
            Ok(mut out) => {
                let _ = writeln!(out, "# PriSm5 controller recording");
                crate::info!("input recording to {}", std::path::Path::new(&path).display());
                Some(Mutex::new(Recorder { out, base: Instant::now(), base_flip: flips(), last: REST }))
            }
            Err(e) => {
                crate::error!("DS_INPUT_RECORD ignored: {e}");
                None
            }
        }
    })
    .as_ref()
}

fn player() -> Option<&'static Mutex<Player>> {
    static P: OnceLock<Option<Mutex<Player>>> = OnceLock::new();
    P.get_or_init(|| {
        let path = std::env::var_os("DS_INPUT_REPLAY")?;
        match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| parse(&t)) {
            Ok(lines) => {
                crate::info!("input replay: {} lines", lines.len());
                Some(Mutex::new(Player::new(lines, Instant::now(), std::env::var("DS_INPUT_CLOCK").is_ok_and(|v| v == "ms"))))
            }
            Err(e) => {
                crate::error!("DS_INPUT_REPLAY ignored: {e}");
                None
            }
        }
    })
    .as_ref()
}

/// The title reached `name` (one word); nothing past the starting point, the last mark.
pub fn mark(name: &str) {
    if !STARTED.load(Relaxed) {
        reach(name);
    }
}

fn reach(name: &str) {
    if let Some(r) = recorder() {
        let mut r = r.lock();
        let _ = writeln!(r.out, "mark {name}");
        r.base = Instant::now();
        r.base_flip = flips();
    }
    if let Some(p) = player() {
        let mut p = p.lock();
        if name == "start" {
            p.start(Instant::now(), flips());
        } else {
            *p.reached.entry(name.to_string()).or_default() += 1;
        }
    }
}

fn write_state(r: &mut Recorder, p: Pad) {
    let (frames, ms) = (flips().saturating_sub(r.base_flip), r.base.elapsed().as_millis());
    let _ = writeln!(r.out, "{frames}/{ms} {:04x} {} {} {} {} {} {}", p.0, p.1, p.2, p.3, p.4, p.5, p.6);
}

/// The replay's controller, when one plays (the real ones are not read then).
pub fn replayed() -> Option<XINPUT_STATE> {
    let mut p = player()?.lock();
    let g = p.poll(Instant::now(), flips());
    let s = XINPUT_STATE { dwPacketNumber: p.packet, Gamepad: XINPUT_GAMEPAD { wButtons: g.0, bLeftTrigger: g.1, bRightTrigger: g.2, sThumbLX: g.3, sThumbLY: g.4, sThumbRX: g.5, sThumbRY: g.6 } };
    drop(p);
    // (With `DS_INPUT_RECORD` too: what the replay gave the title, to compare with the recording.)
    record(&s.Gamepad);
    Some(s)
}

/// The controllers' state into the recording, when it changed.
pub fn record(g: &XINPUT_GAMEPAD) {
    static FIRST: OnceLock<()> = OnceLock::new();
    let Some(r) = recorder() else { return };
    FIRST.get_or_init(|| {
        // (How long the recording lasts, kept up to date: the title can be closed at any time.)
        let _ = std::thread::Builder::new().name("input-record".into()).spawn(|| loop {
            std::thread::sleep(Duration::from_secs(1));
            let mut r = recorder().unwrap().lock();
            let p = r.last;
            write_state(&mut r, p);
        });
    });
    let p = (g.wButtons, g.bLeftTrigger, g.bRightTrigger, g.sThumbLX, g.sThumbLY, g.sThumbRX, g.sThumbRY);
    let mut r = r.lock();
    if p != r.last {
        r.last = p;
        write_state(&mut r, p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_waits_for_marks_and_keeps_every_press() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut p = Player::new(parse("# c\nmark movie\n100 1000 0 0 0 0 0 0\n110 0000 0 0 0 0 0 0\nmark box\n0 0000 0 0 5 -6 0 0\nend 50").unwrap(), t0, true);
        assert_eq!(p.poll(at(5000), 0), REST, "the mark is not reached");
        p.reached.insert("movie".into(), 1);
        assert_eq!(p.poll(at(6000), 0), REST);
        // Both changes are due: the press is seen first, the release at the next poll.
        assert_eq!(p.poll(at(6200), 0).0, 0x1000);
        assert_eq!(p.poll(at(6201), 0).0, 0);
        assert_eq!(p.poll(at(9000), 0), REST);
        p.reached.insert("box".into(), 1);
        assert_eq!(p.poll(at(9100), 0).4, -6);
        assert_eq!(p.poll(at(9160), 0), REST);
        assert!(p.done);
        // Stick moves due together: the last of them, and the press after them, in one poll.
        let mut p = Player::new(parse("10 0000 0 0 1 0 0 0\n20 0000 0 0 2 0 0 0\n30 1000 0 0 3 0 0 0\n40 0000 0 0 4 0 0 0\nend 50").unwrap(), t0, true);
        assert_eq!(p.poll(at(45), 0), (0x1000, 0, 0, 3, 0, 0, 0));
        assert_eq!(p.poll(at(46), 0), (0, 0, 0, 4, 0, 0, 0));
        // A button held when a mark is come to stays held until the title reaches it.
        let mut p = Player::new(parse("100 1000 0 0 0 0 0 0\nmark movie\n80 0000 0 0 0 0 0 0\nend 90").unwrap(), t0, true);
        assert_eq!(p.poll(at(100), 0).0, 0x1000);
        assert_eq!(p.poll(at(4000), 0).0, 0x1000);
        p.reached.insert("movie".into(), 1);
        assert_eq!(p.poll(at(4100), 0).0, 0x1000);
        assert_eq!(p.poll(at(4180), 0).0, 0);
        assert!(parse("1 2 3").is_err());
        let mut s = Steady { last: 0, run: 0 };
        assert_eq!([100, 3200, 6300, 6400, 9500].map(|t| s.frame(t, 3000)), [0, 1, 2, 0, 1]);
        // The starting point ends what was left before it and begins the count.
        let mut p = Player::new(parse("5/80 1000 0 0 0 0 0 0\n90/1500 0000 0 0 7 0 0 0\nmark start\n3/50 2000 0 0 0 0 0 0\nend 4/60").unwrap(), t0, false);
        assert_eq!(p.poll(at(0), 5).0, 0x1000);
        p.start(at(10), 60);
        assert_eq!(p.poll(at(20), 62), (0, 0, 0, 7, 0, 0, 0));
        assert_eq!(p.poll(at(30), 63).0, 0x2000);
        // By frames: a frame that takes a second is one frame.
        let mut p = Player::new(parse("mark movie\n10/160 1000 0 0 0 0 0 0\n12/195 0000 0 0 0 0 0 0\nend 13/200").unwrap(), t0, false);
        p.reached.insert("movie".into(), 1);
        assert_eq!(p.poll(at(0), 100).0, 0);
        assert_eq!(p.poll(at(5000), 109).0, 0);
        assert_eq!(p.poll(at(5001), 110).0, 0x1000);
        assert_eq!(p.poll(at(9000), 111).0, 0x1000);
        assert_eq!(p.poll(at(9001), 112).0, 0);
    }
}
