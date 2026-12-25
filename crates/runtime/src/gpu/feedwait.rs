//! What the title goes on after when the graphics command processor has no packets (profiling,
//! `DS_PROFILE_GPU=1`): each wait for a title submission is set against what was delivered to the
//! title during it, and the last thing delivered before the submission names it: a flip done, an
//! end-of-pipe interrupt or a label of ours, or nothing (the title's own CPU time). The wait is
//! told in two parts, up to that delivery and from it to the submission: the last delivery is not
//! always what the title waited for, but one it answers within `SOON_US` very likely is. Beside it
//! the time from the end of a batch on the card to the delivery of its effects.

use parking_lot::Mutex;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Flip,
    Interrupt,
    Label,
}

const NAMES: [&str; 4] = ["a flip done", "an end-of-pipe interrupt", "a label written", "nothing (its own CPU)"];
/// A submission this soon after a delivery counts as its answer.
const SOON_US: u64 = 200;
/// Waits are settled this long after their end: a label the card wrote is noted only once its
/// batch's end is known.
const SETTLE_US: u64 = 100_000;
/// Deliveries and ends kept.
const KEPT: usize = 16_384;

#[derive(Default)]
struct Feed {
    /// Deliveries (us, kind) as they were noted: those of the card's own writes come late.
    events: VecDeque<(u64, Kind)>,
    /// Waits not settled yet: (from, submitted, woken).
    waits: VecDeque<(u64, u64, u64)>,
    /// By `NAMES`: [waits, us up to the delivery, us from it to the submission, answered soon].
    by: [[u64; 4]; 4],
    /// Us from the submissions to the command processor's going on.
    woken: u64,
    /// The last batches' ends on the card: (sequence, us).
    ends: VecDeque<(u64, u64)>,
    /// From a batch's end to its effects' delivery, interrupts and other effects apart:
    /// [batches, us, longest].
    late: [[u64; 3]; 2],
    /// The flip count at the last reset.
    from: u64,
}

static FEED: Mutex<Option<Feed>> = Mutex::new(None);

impl Feed {
    fn wait(&mut self, from: u64, submitted: u64, woken: u64) {
        self.waits.push_back((from, submitted.clamp(from, woken), woken));
        self.settle(woken.saturating_sub(SETTLE_US));
    }

    /// Classes the waits that ended by `until`.
    fn settle(&mut self, until: u64) {
        while let Some(&(from, at, woken)) = self.waits.front().filter(|w| w.2 <= until) {
            self.waits.pop_front();
            let last = self.events.iter().filter(|e| e.0 > from && e.0 <= at).max_by_key(|e| e.0);
            let (k, before) = match last {
                Some(&(t, k)) => (k as usize, t - from),
                None => (3, 0),
            };
            let c = &mut self.by[k];
            c[0] += 1;
            c[1] += before;
            c[2] += at - from - before;
            c[3] += (k < 3 && at - from - before <= SOON_US) as u64;
            self.woken += woken - at;
        }
    }

    fn event(&mut self, at: u64, kind: Kind) {
        if self.events.len() >= KEPT {
            self.events.pop_front();
        }
        self.events.push_back((at, kind));
    }

    fn line(&self, flips: u64) -> String {
        let per = |us: u64| us as f64 / flips.max(1) as f64 / 1000.0;
        let parts: Vec<String> = self.by.iter().zip(NAMES).map(|(c, name)| {
            if name == NAMES[3] {
                format!("{name} {:.2} ms ({:.1} waits)", per(c[2]), c[0] as f64 / flips.max(1) as f64)
            } else {
                format!("{name} {:.2} ms ({:.1} waits; {:.2} up to it, {:.2} from it; {:.0}% go on within {SOON_US} us)", per(c[1] + c[2]), c[0] as f64 / flips.max(1) as f64, per(c[1]), per(c[2]), 100.0 * c[3] as f64 / c[0].max(1) as f64)
            }
        }).collect();
        let late: Vec<String> = self.late.iter().zip(["with interrupts", "with other effects"]).map(|(l, name)| {
            format!("{name} {:.2} ms (longest {:.2}; {:.1} batches a flip)", l[1] as f64 / l[0].max(1) as f64 / 1000.0, l[2] as f64 / 1000.0, l[0] as f64 / flips.max(1) as f64)
        }).collect();
        format!("    no packets for the graphics command processor per flip ({:.2} ms in all), by what the title was given last before it went on: {}; going on after the submission {:.2} ms; from a batch's end on the card to its effects' delivery: {}\n",
            per(self.by.iter().map(|c| c[1] + c[2]).sum::<u64>() + self.woken), parts.join(", "), per(self.woken), late.join(", "))
    }
}

fn with(f: impl FnOnce(&mut Feed)) {
    if super::exec::profiling_on() {
        f(FEED.lock().get_or_insert_with(Feed::default));
    }
}

/// The graphics command processor waited from `from` (us, `hitch::now_us`) for a submission made
/// `ago` before now.
pub fn waited(from: u64, ago: std::time::Duration) {
    let now = super::hitch::now_us();
    with(|f| f.wait(from, now.saturating_sub(ago.as_micros() as u64), now));
}

/// The title was given `kind` just now.
pub fn delivered(kind: Kind) {
    let now = super::hitch::now_us();
    with(|f| f.event(now, kind));
}

/// Batch `seq` ended on the card at `at` (us).
pub fn batch_ended(seq: u64, at: u64) {
    with(|f| {
        if f.ends.len() >= KEPT {
            f.ends.pop_front();
        }
        f.ends.push_back((seq, at));
    });
}

/// The CP effects of batch `seq` are delivered: `effects` of them, `interrupts` of these raised;
/// `card_labels`: the card itself wrote labels in it (they count from its end).
pub fn effects_done(seq: u64, effects: usize, interrupts: u64, card_labels: bool) {
    let now = super::hitch::now_us();
    with(|f| {
        let end = f.ends.iter().rev().find(|e| e.0 == seq).map(|e| e.1);
        if let Some(end) = end.filter(|_| card_labels) {
            f.event(end, Kind::Label);
        }
        if effects as u64 > interrupts {
            f.event(now, Kind::Label);
        }
        if let Some(end) = end.filter(|_| effects > 0) {
            let l = &mut f.late[(interrupts == 0) as usize];
            let us = now.saturating_sub(end);
            l[0] += 1;
            l[1] += us;
            l[2] = l[2].max(us);
        }
    });
}

/// The profile's line since the last reset.
pub fn line(flips_now: u64) -> String {
    let mut g = FEED.lock();
    let Some(f) = g.as_mut() else { return String::new() };
    f.settle(super::hitch::now_us().saturating_sub(SETTLE_US));
    f.line(flips_now.saturating_sub(f.from))
}

pub fn reset(flips_now: u64) {
    if let Some(f) = FEED.lock().as_mut() {
        *f = Feed { from: flips_now, events: std::mem::take(&mut f.events), ends: std::mem::take(&mut f.ends), ..Default::default() };
    }
}

#[cfg(test)]
mod feed_wait_tests {
    use super::*;

    /// A wait goes to the last delivery inside it and before the submission, in two parts; one
    /// noted late still counts; without any it is the title's own.
    #[test]
    fn waits_by_the_last_delivery() {
        let mut f = Feed::default();
        f.event(900, Kind::Flip);
        // Nothing inside 1000..3000 (the flip came before it).
        f.wait(1000, 3000, 3010);
        // An interrupt, then a flip 100 us before the submission; a label after it.
        f.event(4500, Kind::Interrupt);
        f.event(4900, Kind::Flip);
        f.event(5050, Kind::Label);
        f.wait(4000, 5000, 5100);
        // A label the card wrote at 7000, noted after the wait's end.
        f.wait(6000, 9000, 9000);
        f.event(7000, Kind::Label);
        assert_eq!(f.by, [[0; 4]; 4], "none is settled before its deliveries can be known");
        f.settle(10_000);
        assert_eq!(f.by[Kind::Flip as usize], [1, 900, 100, 1]);
        assert_eq!(f.by[Kind::Interrupt as usize], [0; 4]);
        assert_eq!(f.by[Kind::Label as usize], [1, 1000, 2000, 0]);
        assert_eq!(f.by[3], [1, 0, 2000, 0]);
        assert_eq!(f.woken, 110);
        let s = f.line(2);
        assert!(s.contains("(3.06 ms in all)") && s.contains("a flip done 0.50 ms (0.5 waits; 0.45 up to it, 0.05 from it; 100% go on within 200 us)"), "{s}");
    }
}
