//! Game threads that search for work without ever sleeping (`tune search_rest <us>`, 0: off).
//!
//! On the console a title has its cores to itself, and some let their workers look for the next
//! job in a closed loop. Here such workers take the processors from the threads that feed the
//! card: Demon's Souls' 13 keep 14 of them busy and the title runs at 35 fps instead of 60 (12b,
//! 2027-01-01). This finds such threads in any title by what they do, and lets them rest for a
//! moment each time they are caught searching:
//!
//! 1. Every 2 s: which of the title's threads ran, or stood ready to, over 80 % of the time? Fewer
//!    than `LEAST`: nothing else happens (no signal is ever sent). (Not 'and never waited': Demon's Souls'
//!    searchers do wait now and then, at most 3 of 13 passed that.)
//! 2. Those are looked at for 0.7 s (a signal notes where each one stands). At least `LEAST` must
//!    stand within the same `PLACE` bytes of the title's code in over half of their own looks.
//!    Else they are left alone for 30 s.
//! 3. That alone does not tell searchers from a pool at work in one hot loop: the title's frames
//!    do. A trial of six parts of `PART`, without and with rests (`WITH`), and the rests are kept
//!    only if they bring clearly more frames (`verdict`). Else nobody is touched for `REFUSED`,
//!    then twice that, and so on. Kept rests are tried again once the frames have fallen well below
//!    what they were (`Level`), and go only if they now cost frames (`costs`).
//! 4. A thread that passed and is caught in that place rests for `search_rest` us inside the
//!    signal's handler; `AGAIN` after it went on it is looked at again. Caught anywhere else it
//!    goes straight on, and the next look comes after twice the pause, up to `SELDOM`: a thread
//!    that has found work is hardly disturbed. Work that arrives meanwhile waits for the rest's end.
//!
//! The handler touches its slot and sleeps: no lock, no allocation. It rests only in the title's
//! own code, so never while the runtime works for that thread.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Searching threads it takes for anything to happen.
const LEAST: usize = 4;
/// The size of the place they search in (`tune search_place`; 0: this). A pool's own code for taking
/// work and for waiting for it lies together, in more than one function.
const PLACE: u64 = 4096;
static SIZE: AtomicU64 = AtomicU64::new(PLACE);
/// Looks a thread needs before it is judged.
const LOOKS: usize = 10;
const TICK: Duration = Duration::from_secs(2);
const LEARN: Duration = Duration::from_millis(700);
const LEARN_EVERY: Duration = Duration::from_millis(2);
const AGAIN: Duration = Duration::from_micros(10);
const SELDOM: Duration = Duration::from_millis(1);
const LEAVE_ALONE: Duration = Duration::from_secs(30);
/// The trial's parts: how long each is, and which are with rests.
const PART: Duration = Duration::from_millis(500);
const WITH: [bool; 6] = [false, true, true, false, false, true];
/// How long nobody is touched after a trial that brought nothing: at first, and at most.
const REFUSED: Duration = Duration::from_secs(300);
const REFUSED_MOST: Duration = Duration::from_secs(3600);

/// What a trial says (each part's frames and seconds): keep the rests if the parts with them have
/// at least 8 % more frames a second together and more in each neighbouring pair. None: too few
/// frames in a part to say anything (loading, a picture that stands).
fn verdict(parts: &[(u64, f64); 6]) -> Option<bool> {
    if parts.iter().any(|p| p.0 < 5 || p.1 <= 0.0) {
        return None;
    }
    let rate = |k: usize| parts[k].0 as f64 / parts[k].1;
    let mut sum = [0.0; 2];
    for (k, &with) in WITH.iter().enumerate() {
        sum[with as usize] += rate(k);
    }
    let each = (0..3).all(|i| {
        let (a, b) = (rate(2 * i), rate(2 * i + 1));
        if WITH[2 * i] { a > b } else { b > a }
    });
    Some(each && sum[1] >= 1.08 * sum[0])
}

/// Kept rests are asked again only when there may be something to gain: the title's frames have
/// fallen well below what they were with the rests. (A pool that begins to work in the very place
/// it searched in would otherwise be slowed for good; a trial at fixed times would show as a dip.)
struct Level {
    /// Frames a second with the rests: the best since the last verdict.
    best: f64,
    /// Ticks in a row under `FALLEN` of that.
    low: u32,
    /// No trial before then, and how long after the next verdict.
    not_before: Instant,
    gap: Duration,
}

const FALLEN: f64 = 0.85;
const LOW_TICKS: u32 = 3;
const ASK_AGAIN: Duration = Duration::from_secs(60);
const ASK_AGAIN_MOST: Duration = Duration::from_secs(600);

impl Level {
    fn new(now: Instant) -> Level {
        Level { best: 0.0, low: 0, not_before: now + ASK_AGAIN, gap: ASK_AGAIN }
    }

    /// A tick's frames a second: whether to try again. (Under 10 a second the title loads or shows
    /// a still picture: nothing to judge.)
    fn tick(&mut self, fps: f64, now: Instant) -> bool {
        if fps >= self.best * FALLEN {
            self.best = self.best.max(fps);
            self.low = 0;
        } else if fps >= 10.0 {
            self.low += 1;
        }
        self.low >= LOW_TICKS && now >= self.not_before
    }

    /// The rests were kept once more: what they bring here is the new measure.
    fn kept(&mut self, now: Instant) {
        self.gap = (self.gap * 2).min(ASK_AGAIN_MOST);
        (self.best, self.low, self.not_before) = (0.0, 0, now + self.gap);
    }
}

/// Asked again: do the rests cost frames now? (Every pair says so, and by `COSTS` in all. As many
/// with as without is no reason to drop them: in a scene the card limits they bring nothing, and
/// the next scene would start without them.)
fn costs(parts: &[(u64, f64); 6]) -> bool {
    let rate = |k: usize| parts[k].0 as f64 / parts[k].1;
    let sum = |with: bool| (0..6).filter(|&k| WITH[k] == with).map(rate).sum::<f64>();
    let each = (0..3).all(|i| {
        let (a, b) = (rate(2 * i), rate(2 * i + 1));
        if WITH[2 * i] { b > a } else { a > b }
    });
    each && sum(false) >= COSTS * sum(true)
}

const COSTS: f64 = 1.04;

struct Trial {
    part: usize,
    began: Instant,
    /// The frame count as the part began.
    from: u64,
    parts: [(u64, f64); 6],
}

struct Slot {
    /// The thread's id (0: free).
    tid: AtomicI32,
    /// A signal is on its way, or its handler runs.
    busy: AtomicBool,
    /// The thread the last signal went to (a slot given up with a look under way no longer
    /// names it).
    sent: AtomicI32,
    /// Where the last look found the thread.
    at: AtomicU64,
    /// It passed: it rests when caught in the place.
    rests: AtomicBool,
    rested: AtomicU64,
}

const SLOTS: usize = 64;
static SLOT: [Slot; SLOTS] = [const {
    Slot { tid: AtomicI32::new(0), busy: AtomicBool::new(false), sent: AtomicI32::new(0), at: AtomicU64::new(0), rests: AtomicBool::new(false), rested: AtomicU64::new(0) }
}; SLOTS];
/// The place's first byte (0: none).
static AT: AtomicU64 = AtomicU64::new(0);
static REST_NS: AtomicU64 = AtomicU64::new(0);
/// The rests are on (not in a trial's part without them).
static RESTING: AtomicBool = AtomicBool::new(false);

fn signal() -> i32 {
    crate::platform::sys::rt_signal(9)
}

/// The looked-at thread: notes where it stands, and rests there if it is to.
extern "C" fn on_look(_signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
    let errno = unsafe { libc::__errno_location() };
    let saved = unsafe { *errno };
    let k = unsafe { (*info).si_value().sival_ptr } as usize;
    let Some(s) = SLOT.get(k) else { return };
    // (Given up with this look under way: nothing to note. No other thread gets the slot before
    // `busy` ends below, so it is ended here in every case.)
    if s.tid.load(Ordering::Acquire) == unsafe { libc::gettid() } {
        let uc = unsafe { &*(context as *const libc::ucontext_t) };
        let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
        s.at.store(rip, Ordering::Relaxed);
        let place = AT.load(Ordering::Acquire);
        if place != 0 && RESTING.load(Ordering::Acquire) && rip.wrapping_sub(place) < SIZE.load(Ordering::Relaxed) && s.rests.load(Ordering::Acquire) {
            s.rested.fetch_add(1, Ordering::Relaxed);
            let mut t = libc::timespec { tv_sec: 0, tv_nsec: REST_NS.load(Ordering::Relaxed).min(5_000_000) as i64 };
            while t.tv_nsec > 0 && unsafe { libc::nanosleep(&t, &mut t) } != 0 && unsafe { *errno } == libc::EINTR {}
        }
    }
    s.busy.store(false, Ordering::Release);
    unsafe { *errno = saved };
}

/// Once, before the first look.
fn arm() -> bool {
    unsafe {
        let mut a: libc::sigaction = std::mem::zeroed();
        a.sa_sigaction = on_look as *const () as usize;
        // (On the thread's signal stack, so the title's own stack stays untouched.)
        a.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART | libc::SA_ONSTACK;
        libc::sigemptyset(&mut a.sa_mask);
        // (A guest exception that comes during a rest waits for its end: its handler needs the
        // title's own registers, `hle::kernel::guest_exception`.)
        libc::sigaddset(&mut a.sa_mask, crate::platform::sys::rt_signal(8));
        libc::sigaction(signal(), &a, std::ptr::null_mut()) == 0
    }
}

/// Looks at slot `k`'s thread; false when it is gone.
fn look(k: usize) -> bool {
    let s = &SLOT[k];
    let tid = s.tid.load(Ordering::Relaxed);
    s.sent.store(tid, Ordering::Relaxed);
    s.busy.store(true, Ordering::Release);
    unsafe {
        let mut i: libc::siginfo_t = std::mem::zeroed();
        i.si_signo = signal();
        i.si_code = libc::SI_QUEUE;
        // (The kernel's layout: three ints and their padding, pid and uid, then the value.)
        *(&raw mut i).cast::<u64>().add(3) = k as u64;
        let sent = libc::syscall(libc::SYS_rt_tgsigqueueinfo, libc::getpid(), tid, signal(), &i) == 0;
        if !sent {
            s.busy.store(false, Ordering::Release);
        }
        sent
    }
}

/// Slots whose look will never be answered, as its thread ended first, are free again.
fn forget_ended() {
    for s in &SLOT {
        if s.busy.load(Ordering::Acquire) && !std::path::Path::new(&format!("/proc/self/task/{}", s.sent.load(Ordering::Relaxed))).exists() {
            s.busy.store(false, Ordering::Release);
        }
    }
}

/// The pause before the next look at a thread that passed: short after one that found it
/// searching, else twice the last one.
fn pause_after(last: Duration, caught: bool) -> Duration {
    if caught { AGAIN } else { (last * 2).clamp(AGAIN, SELDOM) }
}

/// Nanoseconds a thread ran or stood ready to run so far. (The second too: where the searchers are
/// more than the processors none of them gets 80 % of one.)
fn wanted_to_run(tid: i32) -> Option<u64> {
    wanted_of(&std::fs::read_to_string(format!("/proc/self/task/{tid}/schedstat")).ok()?)
}

/// Of a `schedstat` line: time run, time waited for a processor, turns.
fn wanted_of(line: &str) -> Option<u64> {
    let mut f = line.split_whitespace().map(|v| v.parse::<u64>().ok());
    Some(f.next()?? + f.next()??)
}

/// The place of `looks` (slot, address): the `PLACE` bytes of the title's code (`code`: is it?)
/// holding most of them, or `known`, with the slots that stood there in over half of at least
/// `LOOKS` looks of their own. None: fewer than `LEAST` of them in a new place.
fn place_of(looks: &[(usize, u64)], known: u64, code: impl Fn(u64) -> bool) -> Option<(u64, Vec<usize>)> {
    let size = SIZE.load(Ordering::Relaxed);
    let place = if known != 0 {
        known
    } else {
        let mut at: Vec<u64> = looks.iter().map(|l| l.1).filter(|&a| code(a)).collect();
        at.sort_unstable();
        let held = |&a: &u64| at.partition_point(|&b| b < a + size) - at.partition_point(|&b| b < a);
        at.iter().copied().max_by_key(held)?
    };
    let mut n = [(0usize, 0usize); SLOTS];
    for &(k, a) in looks {
        n[k].0 += 1;
        n[k].1 += (a.wrapping_sub(place) < size && code(a)) as usize;
    }
    let who: Vec<usize> = (0..SLOTS).filter(|&k| n[k].0 >= LOOKS && 2 * n[k].1 > n[k].0).collect();
    (who.len() >= if known != 0 { 1 } else { LEAST }).then_some((place, who))
}

/// Where the threads looked at stood most, by 256 bytes, for the log.
fn spots(looks: &[(usize, u64)], code: impl Fn(u64) -> bool) -> String {
    let mut n: HashMap<u64, usize> = HashMap::new();
    for l in looks {
        *n.entry(if code(l.1) { l.1 & !255 } else { 0 }).or_default() += 1;
    }
    let mut v: Vec<_> = n.into_iter().collect();
    v.sort_by_key(|&(a, n)| (std::cmp::Reverse(n), a));
    v.iter().take(4).map(|&(a, n)| format!("{} {n}x", if a == 0 { "outside its code".into() } else { crate::loader::describe_addr(a).to_string() })).collect::<Vec<_>>().join(", ")
}

/// The thread that watches and looks (`tune search_rest`).
struct Watch {
    /// What each had run, or stood ready to, at the last tick.
    last: HashMap<i32, u64>,
    /// Threads judged and left alone, until when.
    alone: HashMap<i32, Instant>,
    /// When each slot is looked at next (None: a look is under way).
    due: [Option<Instant>; SLOTS],
    /// The pause before the last look at each, and its rests by then.
    pause: [(Duration, u64); SLOTS],
    learning: Option<Instant>,
    looks: Vec<(usize, u64)>,
    rested: u64,
    quiet: u32,
    trial: Option<Trial>,
    /// The rests are kept: what they brought, and the frames at the last tick.
    level: Option<Level>,
    frames_then: Option<u64>,
    /// Nobody is touched until then, and for how long after the next trial that brings nothing.
    not_before: Option<Instant>,
    refused: Duration,
    /// The title's threads, its frames so far, and whether an address is its code.
    tids: fn() -> Vec<i32>,
    frames: fn() -> u64,
    code: fn(u64) -> bool,
}

impl Watch {
    fn new() -> Watch {
        Watch { last: HashMap::new(), alone: HashMap::new(), due: [None; SLOTS], pause: [(AGAIN, 0); SLOTS], learning: None, looks: Vec::new(), rested: 0, quiet: 0, trial: None, level: None, frames_then: None, not_before: None, refused: REFUSED, tids: title_threads, frames: title_frames, code: title_code }
    }

    fn free(&mut self, k: usize) {
        SLOT[k].rests.store(false, Ordering::Release);
        SLOT[k].tid.store(0, Ordering::Release);
        self.due[k] = None;
    }

    fn stop(&mut self) {
        AT.store(0, Ordering::Release);
        RESTING.store(false, Ordering::Release);
        self.trial = None;
        self.level = None;
        for k in 0..SLOTS {
            self.free(k);
        }
        self.learning = None;
        self.looks.clear();
    }

    /// The title's threads that wanted a processor over 80 % of the time since the last tick, `over`
    /// ago, and are not in a slot.
    fn suspects(&mut self, tids: &[i32], over: Duration, now: Instant) -> Vec<i32> {
        let mut next = HashMap::new();
        let mut found = Vec::new();
        for &tid in tids {
            let Some(ran) = wanted_to_run(tid) else { continue };
            let busy = self.last.get(&tid).is_some_and(|&o| ran.saturating_sub(o) as u128 * 10 > over.as_nanos() * 8);
            let slotted = SLOT.iter().any(|s| s.tid.load(Ordering::Relaxed) == tid);
            if busy && !slotted && self.alone.get(&tid).is_none_or(|&t| now >= t) {
                found.push(tid);
            }
            next.insert(tid, ran);
        }
        self.last = next;
        found
    }

    fn tick(&mut self, over: Duration) {
        let now = Instant::now();
        if self.trial.is_some() {
            self.frames_then = None;
            return;
        }
        let frames = (self.frames)();
        let then = self.frames_then.replace(frames);
        if let (Some(l), Some(then)) = (&mut self.level, then) {
            if l.tick(frames.saturating_sub(then) as f64 / over.as_secs_f64(), now) {
                crate::info!("searching threads: fewer frames than the rests once brought ({:.1} a second): tried again", l.best);
                self.try_from_here(now);
                return;
            }
        }
        if self.not_before.is_some_and(|t| now < t) {
            self.last.clear();
            return;
        }
        let tids = (self.tids)();
        forget_ended();
        self.alone.retain(|_, t| now < *t);
        let found = self.suspects(&tids, over, now);
        for k in 0..SLOTS {
            let tid = SLOT[k].tid.load(Ordering::Relaxed);
            if tid != 0 && !tids.contains(&tid) {
                self.free(k);
            }
        }
        let place = AT.load(Ordering::Relaxed);
        if place != 0 {
            // (Nobody searches there any more: as if never found.)
            let rested = SLOT.iter().map(|s| s.rested.load(Ordering::Relaxed)).sum::<u64>();
            self.quiet = if rested - self.rested < 20 { self.quiet + 1 } else { 0 };
            self.rested = rested;
            if self.quiet >= 5 {
                crate::info!("searching threads: none at {} for 10 s, {rested} rests so far; watching again", crate::loader::describe_addr(place));
                self.stop();
                return;
            }
        }
        if self.learning.is_none() && found.len() >= if place != 0 { 1 } else { LEAST } {
            let mut free = (0..SLOTS).filter(|&k| SLOT[k].tid.load(Ordering::Relaxed) == 0 && !SLOT[k].busy.load(Ordering::Acquire)).collect::<Vec<_>>().into_iter();
            for (tid, k) in found.into_iter().zip(&mut free) {
                SLOT[k].at.store(0, Ordering::Relaxed);
                SLOT[k].tid.store(tid, Ordering::Release);
                self.due[k] = Some(now);
            }
            self.looks.clear();
            self.learning = Some(now + LEARN);
        }
    }

    /// The looks are in: who rests, and where.
    fn judge(&mut self) {
        self.learning = None;
        let known = AT.load(Ordering::Relaxed);
        let found = place_of(&self.looks, known, self.code);
        let who = found.as_ref().map_or(&[][..], |f| &f.1);
        for k in 0..SLOTS {
            let s = &SLOT[k];
            let tid = s.tid.load(Ordering::Relaxed);
            if tid == 0 || s.rests.load(Ordering::Relaxed) {
                continue;
            }
            if who.contains(&k) {
                s.rests.store(true, Ordering::Release);
            } else {
                self.alone.insert(tid, Instant::now() + LEAVE_ALONE);
                self.free(k);
            }
        }
        if let Some((place, who)) = found {
            self.quiet = 0;
            AT.store(place, Ordering::Release);
            crate::info!("searching threads: {} more {} {} (`tune search_rest` {} us)", who.len(), if known == 0 { "tried at" } else { "rest at" }, crate::loader::describe_addr(place), REST_NS.load(Ordering::Relaxed) / 1000);
            if known == 0 {
                self.try_from_here(Instant::now());
            }
        } else {
            crate::info!("searching threads: {} looks, no common place: left alone; they stood at {}", self.looks.len(), spots(&self.looks, self.code));
        }
        self.looks.clear();
    }

    fn try_from_here(&mut self, now: Instant) {
        RESTING.store(WITH[0], Ordering::Release);
        self.trial = Some(Trial { part: 0, began: now, from: (self.frames)(), parts: [(0, 0.0); 6] });
    }

    /// The trial goes on to its next part, or ends with the verdict.
    fn try_on(&mut self) {
        let Some(t) = &mut self.trial else { return };
        let took = t.began.elapsed();
        if took < PART {
            return;
        }
        let frames = (self.frames)();
        t.parts[t.part] = (frames.saturating_sub(t.from), took.as_secs_f64());
        t.part += 1;
        if let Some(&with) = WITH.get(t.part) {
            RESTING.store(with, Ordering::Release);
            (t.from, t.began) = (frames, Instant::now());
            return;
        }
        let parts = t.parts;
        let said = verdict(&parts);
        let list = parts.iter().zip(WITH).map(|(p, w)| format!("{}{:.1}", if w { "+" } else { "-" }, p.0 as f64 / p.1)).collect::<Vec<_>>().join(" ");
        self.trial = None;
        self.rested = SLOT.iter().map(|s| s.rested.load(Ordering::Relaxed)).sum();
        if said == Some(true) {
            crate::info!("searching threads: the rests bring frames and are kept (fps without - and with +: {list})");
            self.refused = REFUSED;
            match &mut self.level {
                Some(l) => l.kept(Instant::now()),
                None => self.level = Some(Level::new(Instant::now())),
            }
            RESTING.store(true, Ordering::Release);
            return;
        }
        if let (false, Some(l)) = (said.is_some() && costs(&parts), &mut self.level) {
            // (Asked again, and they do no harm here, or the moment says nothing: as it was.)
            crate::info!("searching threads: the rests cost no frames and stay (fps without - and with +: {list})");
            l.kept(Instant::now());
            RESTING.store(true, Ordering::Release);
            return;
        }
        let wait = if said.is_some() { self.refused } else { LEAVE_ALONE };
        crate::info!("searching threads: {}, left alone for {} s (fps without - and with +: {list})", if said.is_some() { "the rests bring no frames" } else { "too few frames to judge" }, wait.as_secs());
        if said.is_some() {
            self.refused = (self.refused * 2).min(REFUSED_MOST);
        }
        self.stop();
        self.not_before = Some(Instant::now() + wait);
    }

    /// One pass of the watching thread's loop; how long it may sleep after it.
    fn step(&mut self, ticked: &mut Instant) -> Duration {
        let over = ticked.elapsed();
        if over >= TICK {
            *ticked = Instant::now();
            self.tick(over);
        }
        if self.learning.is_some_and(|t| Instant::now() >= t) {
            self.judge();
        }
        self.try_on();
        if !self.round() {
            TICK.saturating_sub(ticked.elapsed())
        } else if AT.load(Ordering::Relaxed) == 0 || !RESTING.load(Ordering::Relaxed) {
            Duration::from_micros(200)
        } else {
            Duration::from_micros(3)
        }
    }

    /// One round over the slots; whether any thread is being looked at.
    fn round(&mut self) -> bool {
        let mut any = false;
        for k in 0..SLOTS {
            let s = &SLOT[k];
            if s.tid.load(Ordering::Relaxed) == 0 {
                continue;
            }
            any = true;
            if s.busy.load(Ordering::Acquire) {
                continue;
            }
            let now = Instant::now();
            let rests = s.rests.load(Ordering::Relaxed);
            // (A part without rests is one without looks.)
            if rests && self.due[k].is_some() && !RESTING.load(Ordering::Relaxed) {
                continue;
            }
            match self.due[k] {
                None => {
                    if !rests {
                        self.looks.push((k, s.at.load(Ordering::Relaxed)));
                    }
                    let rested = s.rested.load(Ordering::Relaxed);
                    let (last, before) = self.pause[k];
                    self.pause[k] = (pause_after(last, rested != before), rested);
                    self.due[k] = Some(now + if rests { self.pause[k].0 } else { LEARN_EVERY });
                }
                Some(t) if now >= t => {
                    self.due[k] = None;
                    if !look(k) {
                        self.free(k);
                    }
                }
                Some(_) => {}
            }
        }
        any
    }
}

fn title_threads() -> Vec<i32> {
    crate::thread::THREADS.lock().iter().map(|t| t.host_tid.load(Ordering::Relaxed) as i32).filter(|&t| t != 0).collect()
}

fn title_frames() -> u64 {
    crate::gpu::FRAMES.load(Ordering::Relaxed)
}

fn title_code(a: u64) -> bool {
    crate::loader::module_at(a).is_some()
}

/// Starts the watching thread (`linux_main`). Off, it wakes every 2 s and looks at the switch.
pub fn start() {
    let run = || {
        let mut w = Watch::new();
        let (mut armed, mut ticked) = (false, Instant::now());
        // (Its short sleeps end when they should, not 50 us later.)
        unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1usize, 0, 0, 0) };
        loop {
            let rest = crate::gpu::tune::search_rest();
            if rest == 0 || (!armed && !arm()) {
                if armed {
                    w.stop();
                }
                w = Watch::new();
                std::thread::sleep(TICK);
                ticked = Instant::now();
                continue;
            }
            armed = true;
            REST_NS.store(rest * 1000, Ordering::Relaxed);
            SIZE.store(match crate::gpu::tune::search_place() { 0 => PLACE, n => n.clamp(64, 65_536) }, Ordering::Relaxed);
            std::thread::sleep(w.step(&mut ticked));
        }
    };
    if let Err(e) = std::thread::Builder::new().name("search-watch".into()).spawn(run) {
        crate::warn!("searching threads: no thread to watch them: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: u64 = 0x80_0000;
    fn code(a: u64) -> bool {
        (CODE..CODE + 0x10_0000).contains(&a)
    }
    /// 20 looks at thread `k`, `there` of them in the place at `at`, the others far apart.
    fn thread(k: usize, at: u64, there: usize) -> Vec<(usize, u64)> {
        (0..20).map(|i| (k, if i < there { at + 37 * i as u64 } else { CODE + 0x8000 + (k * 20 + i) as u64 * 0x900 })).collect()
    }

    #[test]
    fn four_threads_in_one_place_are_found_and_no_others() {
        let at = CODE + 0x3b85;
        let mut looks: Vec<_> = (0..5).flat_map(|k| thread(k, at, 15)).collect();
        looks.extend(thread(7, at, 8));
        // (Few looks, all there: not judged.)
        looks.extend((0..9).map(|_| (9, at)));
        let (place, who) = place_of(&looks, 0, code).unwrap();
        assert!(place >= at - PLACE && place <= at, "{place:#x}");
        assert_eq!(who, [0, 1, 2, 3, 4]);
        assert!(place_of(&looks[..60], 0, code).is_none(), "three are too few");
        assert_eq!(place_of(&looks[..20], at, code).unwrap().1, [0], "one more joins a known place");
    }

    /// Ten take, three wait for work two functions before (Demon's Souls' pool): all are found.
    #[test]
    fn two_functions_of_one_pool_are_one_place() {
        let (wait, take) = (CODE + 0x3b640, CODE + 0x3b85f);
        let mut looks: Vec<_> = (0..10).flat_map(|k| thread(k, take, 20)).collect();
        looks.extend((10..13).flat_map(|k| thread(k, wait, 20)));
        let (place, who) = place_of(&looks, 0, code).unwrap();
        assert_eq!((place, who.len()), (wait, 13));
        assert!(spots(&looks, |_| false).starts_with("outside its code 260x"));
    }

    #[test]
    fn work_in_many_places_and_host_code_are_left_alone() {
        let spread: Vec<_> = (0..8).flat_map(|k| thread(k, CODE, 3)).collect();
        assert!(place_of(&spread, 0, code).is_none());
        // (All of them in one loop of each its own.)
        let own: Vec<_> = (0..8).flat_map(|k| thread(k, CODE + 0x10_00 * k as u64, 20)).collect();
        assert!(place_of(&own, 0, code).is_none());
        let host: Vec<_> = (0..8).flat_map(|k| thread(k, 0x7f00_0000_0000, 20)).collect();
        assert!(place_of(&host, 0, code).is_none());
        assert!(place_of(&[], 0, code).is_none());
    }

    #[test]
    fn waiting_for_a_processor_counts_as_wanting_one() {
        assert_eq!(wanted_of("1000 300 7\n"), Some(1300));
        assert_eq!(wanted_of("1000\n"), None);
        assert!(wanted_to_run(unsafe { libc::gettid() }).is_some());
        assert!(wanted_to_run(i32::MAX).is_none());
    }

    #[test]
    fn kept_rests_are_asked_again_only_when_the_frames_have_fallen() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut l = Level::new(t0);
        assert!((1..500).all(|n| !l.tick(if n % 9 == 0 { 45.0 } else { 60.0 }, at(2 * n))), "a dip now and then is none");
        assert!((500..600).all(|n| !l.tick(2.0, at(2 * n))), "a title that loads");
        assert_eq!([0, 2, 4].map(|s| l.tick(40.0, at(1200 + s))), [false, false, true], "6 s well below");
        l.kept(at(1210));
        assert!((0..50).all(|n| !l.tick(40.0, at(1212 + 2 * n))), "40 is the measure now");
        assert!((0..8).all(|n| !l.tick(30.0, at(1312 + 2 * n))), "two minutes after a verdict nothing is asked");
        assert!(l.tick(30.0, at(1331)));
        let mut young = Level::new(t0);
        young.tick(60.0, at(1));
        assert!((1..28).all(|n| !young.tick(30.0, at(2 * n))), "nor in the first minute");
        for _ in 0..9 {
            young.kept(t0);
        }
        assert_eq!(young.gap, ASK_AGAIN_MOST);
    }

    #[test]
    fn kept_rests_go_only_if_they_cost_frames() {
        // without, with, with, without, without, with
        let p = |f: [u64; 6]| f.map(|n| (n, 0.5));
        assert!(!costs(&p([20, 20, 20, 20, 20, 20])), "a scene the card limits");
        assert!(!costs(&p([17, 30, 30, 17, 17, 30])), "they still help");
        assert!(costs(&p([30, 20, 20, 30, 30, 20])));
        assert!(!costs(&p([30, 20, 20, 30, 20, 21])), "not in every pair");
        assert!(!costs(&p([101, 100, 100, 101, 101, 100])), "one in a hundred is chance");
    }

    #[test]
    fn rests_are_kept_only_for_more_frames() {
        // (Frames in each half second, in the order of `WITH`: - + + - - +.)
        let said = |f: [u64; 6]| verdict(&f.map(|n| (n, 0.5)));
        assert_eq!(said([17, 30, 30, 18, 17, 30]), Some(true), "Demon's Souls, 35 and 60 fps");
        assert_eq!(said([30, 30, 30, 30, 30, 30]), Some(false), "at its limit");
        assert_eq!(said([30, 20, 20, 30, 30, 20]), Some(false), "a pool at work");
        assert_eq!(said([20, 21, 21, 20, 20, 21]), Some(false), "too little to tell");
        assert_eq!(said([17, 30, 30, 18, 40, 30]), Some(false), "one pair against it");
        assert_eq!(said([17, 30, 30, 4, 17, 30]), None, "a picture that stood");
    }

    static TOY_RUN: AtomicBool = AtomicBool::new(false);
    static TOY_FRAMES: AtomicU64 = AtomicU64::new(0);
    static TOY_LEFT: AtomicU64 = AtomicU64::new(0);
    static TOY_TABLE: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
    static TOY_TIDS: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());

    /// Looks for a job in an empty table, and sleeps for a moment now and then.
    #[inline(never)]
    fn toy_search() {
        let mut n = 0u64;
        while TOY_RUN.load(Ordering::Relaxed) {
            for e in &TOY_TABLE {
                n += 1 + e.load(Ordering::Relaxed);
            }
            if n % (256 * 2_000_000) == 0 {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }
    /// Takes pieces of the frame's work until none is left: all workers in this one loop.
    #[inline(never)]
    fn toy_pool() {
        while TOY_RUN.load(Ordering::Relaxed) {
            if TOY_LEFT.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)).is_ok() {
                toy_work(20_000);
                if TOY_DONE.fetch_add(1, Ordering::AcqRel) + 1 == TOY_PIECES {
                    TOY_DONE.store(0, Ordering::Release);
                    TOY_FRAMES.fetch_add(1, Ordering::Relaxed);
                    TOY_LEFT.store(TOY_PIECES, Ordering::Release);
                }
            }
        }
    }
    static TOY_DONE: AtomicU64 = AtomicU64::new(0);
    const TOY_PIECES: u64 = 4000;
    #[inline(always)]
    fn toy_work(n: u64) {
        let mut x = 1u64;
        for _ in 0..n {
            x = std::hint::black_box(x.wrapping_mul(31));
        }
    }

    /// The whole rule on three titles of its own: `cargo test -- --ignored toy_titles --nocapture`.
    /// Searchers that take the processors from the frames (kept), a pool that makes the frames in
    /// one hot loop (refused), searchers beside a title at its limit (refused).
    #[test]
    #[ignore]
    fn toy_titles() {
        assert!(arm());
        unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1usize, 0, 0, 0) };
        REST_NS.store(500_000, Ordering::SeqCst);
        let cpus = std::thread::available_parallelism().unwrap().get();
        let mut ok = true;
        for (name, searchers, pool, makers, limit, want) in [
            ("searchers in the way", (cpus + cpus / 2).min(SLOTS - 4), 0, cpus / 2, false, true),
            ("a pool at work in one loop", 0, cpus.min(SLOTS - 4), 0, false, false),
            ("searchers, title at its limit", cpus / 2, 0, 1, true, false),
        ] {
            TOY_RUN.store(true, Ordering::SeqCst);
            TOY_LEFT.store(TOY_PIECES, Ordering::SeqCst);
            TOY_DONE.store(0, Ordering::SeqCst);
            TOY_TIDS.lock().unwrap().clear();
            let mut all = Vec::new();
            for (n, f) in [(searchers, toy_search as fn()), (pool, toy_pool as fn())] {
                for _ in 0..n {
                    all.push(std::thread::spawn(move || {
                        let _stack = crate::platform::signals::SignalStack::new().unwrap();
                        TOY_TIDS.lock().unwrap().push(unsafe { libc::gettid() });
                        f();
                    }));
                }
            }
            // (The frames' makers: known to nobody, as our own threads are.)
            for _ in 0..makers {
                all.push(std::thread::spawn(move || {
                    while TOY_RUN.load(Ordering::Relaxed) {
                        toy_work(if limit { 1_000_000 } else { 20_000_000 });
                        TOY_FRAMES.fetch_add(1, Ordering::Relaxed);
                        std::thread::sleep(Duration::from_millis(if limit { 16 } else { 1 }));
                    }
                }));
            }
            let mut w = Watch::new();
            w.tids = || TOY_TIDS.lock().unwrap().clone();
            w.frames = || TOY_FRAMES.load(Ordering::Relaxed);
            w.code = |_| true;
            let (t0, mut ticked, mut tried) = (Instant::now(), Instant::now(), false);
            while t0.elapsed() < Duration::from_secs(12) && !(tried && w.trial.is_none()) {
                std::thread::sleep(w.step(&mut ticked).min(Duration::from_millis(5)));
                tried |= w.trial.is_some();
            }
            let kept = tried && AT.load(Ordering::Relaxed) != 0 && RESTING.load(Ordering::Relaxed);
            eprintln!("toy {name}: tried {tried}, kept {kept}, wanted {want}, after {:.1} s", t0.elapsed().as_secs_f64());
            ok &= tried && kept == want;
            w.stop();
            TOY_RUN.store(false, Ordering::SeqCst);
            for t in all {
                t.join().unwrap();
            }
            forget_ended();
        }
        assert!(ok);
    }

    #[test]
    fn a_thread_at_work_is_looked_at_seldom() {
        let mut p = AGAIN;
        let all: Duration = (0..1000).map(|_| { p = pause_after(p, false); p }).sum();
        assert!(p == SELDOM && all > Duration::from_millis(990), "{all:?}");
        assert_eq!(pause_after(p, true), AGAIN);
    }

    /// What honest work pays for being looked at: `cargo test -- --ignored race_looks --nocapture`.
    #[test]
    #[ignore]
    fn race_looks_at_a_working_thread() {
        assert!(arm());
        static RUN: AtomicBool = AtomicBool::new(true);
        static TID: AtomicI32 = AtomicI32::new(0);
        static DONE: AtomicU64 = AtomicU64::new(0);
        let t = std::thread::spawn(|| {
            let _stack = crate::platform::signals::SignalStack::new().unwrap();
            TID.store(unsafe { libc::gettid() }, Ordering::SeqCst);
            let mut x = 1u64;
            while RUN.load(Ordering::Relaxed) {
                for _ in 0..1000 {
                    x = std::hint::black_box(x.wrapping_mul(31));
                }
                DONE.fetch_add(1, Ordering::Relaxed);
            }
        });
        while TID.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1usize, 0, 0, 0) };
        let (k, s) = (SLOTS - 2, &SLOT[SLOTS - 2]);
        s.tid.store(TID.load(Ordering::SeqCst), Ordering::SeqCst);
        let turn = |grows: Option<bool>| {
            let (t0, d0, mut looks, mut pause) = (Instant::now(), DONE.load(Ordering::Relaxed), 0, AGAIN);
            while t0.elapsed() < Duration::from_millis(500) {
                let Some(grows) = grows else {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                };
                assert!(look(k));
                looks += 1;
                while s.busy.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                pause = if grows { pause_after(pause, false) } else { AGAIN };
                std::thread::sleep(pause);
            }
            ((DONE.load(Ordering::Relaxed) - d0) as f64 / t0.elapsed().as_secs_f64() / 1000.0, looks)
        };
        for i in 0..8 {
            let order = [[None, Some(false), Some(true)], [Some(true), None, Some(false)]][i % 2];
            let mut r = [(0.0, 0); 3];
            for o in order {
                r[match o { None => 0, Some(false) => 1, Some(true) => 2 }] = turn(o);
            }
            eprintln!("looks race {i}: none {:.1}; every 10 us {:.1} ({:+.1} %, {} looks); growing {:.1} ({:+.1} %, {} looks)", r[0].0, r[1].0, (r[1].0 / r[0].0 - 1.0) * 100.0, r[1].1, r[2].0, (r[2].0 / r[0].0 - 1.0) * 100.0, r[2].1);
        }
        s.tid.store(0, Ordering::SeqCst);
        RUN.store(false, Ordering::SeqCst);
        t.join().unwrap();
    }

    /// The signal finds its slot, notes the place and rests only a thread that may.
    #[test]
    fn a_look_rests_only_who_passed() {
        assert!(arm());
        static RUN: AtomicBool = AtomicBool::new(true);
        static TID: AtomicI32 = AtomicI32::new(0);
        let t = std::thread::spawn(|| {
            let _stack = crate::platform::signals::SignalStack::new().unwrap();
            TID.store(unsafe { libc::gettid() }, Ordering::SeqCst);
            let mut x = 1u64;
            while RUN.load(Ordering::Relaxed) {
                x = std::hint::black_box(x.wrapping_mul(31));
            }
        });
        while TID.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let k = SLOTS - 1;
        let s = &SLOT[k];
        let once = || {
            assert!(look(k));
            let t0 = Instant::now();
            while s.busy.load(Ordering::Acquire) {
                assert!(t0.elapsed() < Duration::from_secs(5), "no answer");
                std::hint::spin_loop();
            }
            t0.elapsed()
        };
        REST_NS.store(2_000_000, Ordering::SeqCst);
        s.tid.store(TID.load(Ordering::SeqCst), Ordering::SeqCst);
        once();
        let at = s.at.load(Ordering::SeqCst);
        assert!(at != 0 && s.rested.load(Ordering::SeqCst) == 0);
        AT.store(at - PLACE / 2, Ordering::SeqCst);
        RESTING.store(true, Ordering::SeqCst);
        once();
        assert_eq!(s.rested.load(Ordering::SeqCst), 0, "in the place, but it did not pass");
        s.rests.store(true, Ordering::SeqCst);
        let took = once();
        assert_eq!(s.rested.load(Ordering::SeqCst), 1);
        assert!(took >= Duration::from_millis(2), "{took:?}");
        AT.store(0, Ordering::SeqCst);
        once();
        assert_eq!(s.rested.load(Ordering::SeqCst), 1, "no place: no rest");
        // Slots given up with a look under way are free again once it ended (as `Watch::stop`).
        for _ in 0..500 {
            s.tid.store(TID.load(Ordering::SeqCst), Ordering::SeqCst);
            assert!(look(k));
            s.tid.store(0, Ordering::SeqCst);
            let t0 = Instant::now();
            while s.busy.load(Ordering::Acquire) {
                assert!(t0.elapsed() < Duration::from_secs(5), "the slot is lost");
                std::hint::spin_loop();
            }
        }
        s.tid.store(TID.load(Ordering::SeqCst), Ordering::SeqCst);
        RUN.store(false, Ordering::SeqCst);
        t.join().unwrap();
        // (Joined is a moment before the kernel has let go of it: a look may still go out to it then.
        // Nobody answers that one, and its slot is free again all the same.)
        let t0 = Instant::now();
        while look(k) {
            while s.busy.load(Ordering::Acquire) {
                forget_ended();
                assert!(t0.elapsed() < Duration::from_secs(5), "the slot of a thread that ended under a look is lost");
            }
        }
        // (It ended with a look under way: nobody else ends that one.)
        s.busy.store(true, Ordering::SeqCst);
        forget_ended();
        assert!(!s.busy.load(Ordering::SeqCst), "the slot of an ended thread is lost");
        s.sent.store(unsafe { libc::gettid() }, Ordering::SeqCst);
        s.busy.store(true, Ordering::SeqCst);
        forget_ended();
        assert!(s.busy.load(Ordering::SeqCst), "a living thread still answers");
        s.busy.store(false, Ordering::SeqCst);
        s.rests.store(false, Ordering::SeqCst);
        s.tid.store(0, Ordering::SeqCst);
    }
}
