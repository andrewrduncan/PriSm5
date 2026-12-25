//! `tune short_census` (diagnosis; NBA's play, 2026-12-25): the graphics command processor's
//! runs too short to share, which come one or two commands at a time between parallel runs the
//! title's partial flushes end (~50 a flip), each after a wait for the run before's chunks.
//! Counted at each such border: whether the stretch after it could have joined the run before
//! as far as images go, and why not; how long the joined run would have been; how long the
//! command processor waited for the chunks there.
//!
//! Images by base: those a run's parts write (attachments, written storage images) and sample,
//! noted while they record (`note_*`, per thread), joined into the run (`Run::census`); then
//! those the command processor's own stretch after the border writes and samples. Joinable:
//! the stretch samples nothing the run wrote and writes nothing the run used. (`gfx_handshakes`
//! joined such runs and showed single-frame faults in NBA, 2026-12-25 00:42Z: image-cache
//! state changes in recording order, which this counts first.)

use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::BTreeMap;

pub fn on() -> bool {
    super::tune::short_census()
}

/// Images by base, written and sampled.
#[derive(Default, Clone)]
pub struct Images {
    pub written: Vec<u64>,
    pub sampled: Vec<u64>,
}

impl Images {
    fn add(l: &mut Vec<u64>, b: u64) {
        if !l.contains(&b) {
            l.push(b);
        }
    }

    pub fn join(&mut self, o: Images) {
        for b in o.written {
            Self::add(&mut self.written, b);
        }
        for b in o.sampled {
            Self::add(&mut self.sampled, b);
        }
    }
}

thread_local! {
    /// What this thread records now writes and samples (None: not noting).
    static NOTE: RefCell<Option<Images>> = const { RefCell::new(None) };
}

/// This thread starts noting (what it noted before is dropped).
pub fn begin() {
    NOTE.with(|n| *n.borrow_mut() = Some(Images::default()));
}

/// What this thread noted since `begin`; noting ends.
pub fn take() -> Option<Images> {
    NOTE.with(|n| n.borrow_mut().take())
}

/// Whether this thread notes now (cheap: one thread-local read).
#[inline]
pub fn noting() -> bool {
    NOTE.with(|n| n.borrow().is_some())
}

/// A command's images: `written` and `sampled` by base.
pub fn note(written: impl IntoIterator<Item = u64>, sampled: impl IntoIterator<Item = u64>) {
    NOTE.with(|n| {
        let mut n = n.borrow_mut();
        let Some(i) = n.as_mut() else { return };
        for b in written {
            Images::add(&mut i.written, b);
        }
        for b in sampled {
            Images::add(&mut i.sampled, b);
        }
    });
}

/// A stage's images: written (stored to) or sampled.
fn stage_images(p: &super::shaders::Prepared, w: &mut Vec<u64>, r: &mut Vec<u64>) {
    for (i, res) in p.resources.iter().enumerate() {
        let super::shaders::Resolved::Image(t) = res else { continue };
        if p.tr.plan.resources.get(i).is_some_and(|x| x.written) {
            w.push(t.base);
        } else {
            r.push(t.base);
        }
    }
}

/// A draw's images while noting: its attachments `targets` written, its stages' images.
pub fn note_draw(vs: &super::shaders::Prepared, ps: Option<&super::shaders::Prepared>, targets: impl Iterator<Item = u64>) {
    if !noting() {
        return;
    }
    let (mut w, mut r): (Vec<u64>, Vec<u64>) = (targets.collect(), Vec::new());
    stage_images(vs, &mut w, &mut r);
    if let Some(ps) = ps {
        stage_images(ps, &mut w, &mut r);
    }
    note(w, r);
}

/// A dispatch's images while noting.
pub fn note_dispatch(p: &super::shaders::Prepared) {
    if !noting() {
        return;
    }
    let (mut w, mut r) = (Vec::new(), Vec::new());
    stage_images(p, &mut w, &mut r);
    note(w, r);
}

/// Why the stretch after a border could not join the run before it (as far as images go).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Joinable,
    /// It samples (or writes over) an image the run wrote.
    UsesWritten,
    /// It writes an image the run only sampled.
    WritesUsed,
}

/// The verdict for a stretch's images `after` behind a run's images `before`.
pub fn verdict(before: &Images, after: &Images) -> Verdict {
    let hit = |l: &[u64], b: &u64| l.contains(b);
    if after.sampled.iter().chain(&after.written).any(|b| hit(&before.written, b)) {
        Verdict::UsesWritten
    } else if after.written.iter().any(|b| hit(&before.sampled, b)) {
        Verdict::WritesUsed
    } else {
        Verdict::Joinable
    }
}

/// A border open on the graphics command processor: the run before it.
pub struct Border {
    /// What ended the run (`par::end_name`'s numbering).
    pub why: usize,
    /// Its commands.
    pub n: usize,
    /// The command processor's wait for its chunks, ns (gone past: added once it settles).
    pub wait_ns: u64,
    /// The run: its parts' images (`Run::census`), all in once its chunks are collected.
    pub run: std::sync::Arc<super::par::Run>,
    /// The stretch after it, once planned: its commands (None: not yet planned).
    pub next: Option<usize>,
}

/// By what ended the run before: [borders, the next run long enough to share, of the short ones
/// joinable, sampling what the run wrote, writing what it sampled, uncounted (held work, a
/// stopped chunk, another border before it was judged), ns waited at short borders, of them at joinable ones, joined length up to
/// 64 commands, 192, 512, more].
static BY: Mutex<BTreeMap<usize, [u64; 12]>> = Mutex::new(BTreeMap::new());

fn count(why: usize, f: impl FnOnce(&mut [u64; 12])) {
    f(BY.lock().entry(why).or_default());
}

/// A border opened: the run before was collected.
pub fn opened(why: usize) {
    count(why, |c| c[0] += 1);
}

/// The border's stretch was long enough to share: not this census's.
pub fn next_long(why: usize) {
    count(why, |c| c[1] += 1);
}

/// The border was left uncounted (held work, a stopped chunk, another border before it was
/// judged).
pub fn other(why: usize) {
    count(why, |c| c[5] += 1);
}

/// A short stretch after `b`, its images `after`, ended: counted.
pub fn judged(b: &Border, after: &Images) {
    let v = verdict(&b.run.census.lock(), after);
    let joined = b.n + b.next.unwrap_or(0);
    count(b.why, |c| {
        c[match v {
            Verdict::Joinable => 2,
            Verdict::UsesWritten => 3,
            Verdict::WritesUsed => 4,
        }] += 1;
        c[6] += b.wait_ns;
        if v == Verdict::Joinable {
            c[7] += b.wait_ns;
        }
        c[8 + bucket(joined)] += 1;
    });
}

/// A joined run's length class: up to 64 commands, 192, 512, more.
fn bucket(joined: usize) -> usize {
    [64, 192, 512].iter().position(|&m| joined < m).unwrap_or(3)
}

/// The runs' status line's part (empty while off or nothing was counted).
pub fn part(flips: u64) -> String {
    let g = BY.lock();
    if g.is_empty() {
        return String::new();
    }
    let n = flips.max(1) as f64;
    let rows: Vec<String> = g
        .iter()
        .map(|(&w, c)| {
            format!(
                "{} {:.1} a flip: next long {:.1}, short {:.1} (joinable {:.1}, sampling what the run wrote {:.1}, writing what it sampled {:.1}), uncounted {:.1}; waited {:.2} ms a flip, {:.2} of it at joinable ones; joined up to 64 / 192 / 512 / more: {} / {} / {} / {}",
                super::par::end_name(w),
                c[0] as f64 / n,
                c[1] as f64 / n,
                (c[2] + c[3] + c[4]) as f64 / n,
                c[2] as f64 / n,
                c[3] as f64 / n,
                c[4] as f64 / n,
                c[5] as f64 / n,
                c[6] as f64 / 1e6 / n,
                c[7] as f64 / 1e6 / n,
                c[8],
                c[9],
                c[10],
                c[11]
            )
        })
        .collect();
    format!("; graphics runs ended by an event and the short stretch after them (`tune short_census`): {}", rows.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn im(w: &[u64], s: &[u64]) -> Images {
        Images { written: w.to_vec(), sampled: s.to_vec() }
    }

    #[test]
    fn a_stretch_is_joinable_only_apart_from_the_runs_images() {
        let run = im(&[0x100], &[0x200]);
        assert_eq!(verdict(&run, &im(&[0x300], &[0x400])), Verdict::Joinable);
        assert_eq!(verdict(&run, &im(&[], &[0x100])), Verdict::UsesWritten, "samples what the run drew");
        assert_eq!(verdict(&run, &im(&[0x100], &[])), Verdict::UsesWritten, "draws over it again");
        assert_eq!(verdict(&run, &im(&[0x200], &[])), Verdict::WritesUsed, "writes what the run sampled");
        assert_eq!(verdict(&run, &im(&[], &[0x200])), Verdict::Joinable, "both only sample it");
    }

    #[test]
    fn joined_lengths_fall_in_their_class() {
        assert_eq!([0, 63, 64, 191, 192, 511, 512, 5000].map(bucket), [0, 0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn noting_is_per_thread_and_ends_at_its_take() {
        assert!(!noting());
        note([1], [2]);
        assert!(take().is_none());
        begin();
        note([1, 1], [2]);
        std::thread::spawn(|| note([9], [9])).join().unwrap();
        let i = take().unwrap();
        assert_eq!((i.written, i.sampled), (vec![1], vec![2]));
        assert!(!noting());
    }
}
