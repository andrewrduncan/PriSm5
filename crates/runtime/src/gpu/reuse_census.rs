//! Diagnosis (`DS_PROFILE_REPEATS=1` with the profiler): how a frame's stage preparations
//! compare with the previous frame's, as the groundwork for reusing recorded work between
//! frames (branch rec-speed).
//!
//! Each preparation is matched with the one of the previous frame that used the same program
//! the same n-th time in its frame (stage class, program address, occurrence), and classed:
//!
//! - identical: the same user data and the same bytes in every range read;
//! - rewritten in place: the same user data (so the same ranges), some bytes changed;
//! - relocated, same content: other user data, ranges of the same sizes holding the same bytes
//!   (a per-frame ring of constants written again with equal values);
//! - relocated, changed: other user data, ranges of the same sizes, some bytes changed;
//! - other shape: the ranges read differ in number or size;
//! - new: nothing to match in the previous frame.
//!
//! Replaying recorded work as it was serves the first class alone; with the addresses patched
//! (the recorded work's descriptors pointing into the new ranges) the third as well; the
//! changed classes need the data, not the recording, to be refreshed.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::hash::Hasher;

/// The classes, in `Class` order.
pub const CLASS_NAMES: [&str; 6] = ["identical", "rewritten in place", "relocated, same content", "relocated, changed", "other shape", "new"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Identical = 0,
    Rewritten = 1,
    RelocatedSame = 2,
    RelocatedChanged = 3,
    OtherShape = 4,
    New = 5,
}

/// One preparation, as compared.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    /// The incoming spec's hash (a different spec is another shape).
    pub spec: u64,
    pub user: Vec<u32>,
    /// The ranges read: (address, bytes) and a hash of their contents.
    pub ranges: Vec<(u64, u64)>,
    pub hashes: Vec<u64>,
}

/// Classes `cur` against its previous-frame counterpart `prev` (with the count of ranges whose
/// bytes changed, for the changed classes).
pub fn classify(prev: Option<&Entry>, cur: &Entry) -> (Class, usize) {
    let Some(prev) = prev else { return (Class::New, 0) };
    if prev.spec != cur.spec || prev.ranges.len() != cur.ranges.len() || prev.ranges.iter().zip(&cur.ranges).any(|(a, b)| a.1 != b.1) {
        return (Class::OtherShape, 0);
    }
    let changed = prev.hashes.iter().zip(&cur.hashes).filter(|(a, b)| a != b).count();
    let same_user = prev.user == cur.user && prev.ranges == cur.ranges;
    let class = match (same_user, changed == 0) {
        (true, true) => Class::Identical,
        (true, false) => Class::Rewritten,
        (false, true) => Class::RelocatedSame,
        (false, false) => Class::RelocatedChanged,
    };
    (class, changed)
}

/// Per stage class: counts by `Class`, ranges compared and ranges changed (changed classes).
#[derive(Default)]
struct Counts {
    by_class: [u64; 6],
    ranges: u64,
    changed: u64,
    /// User data words compared and differing (relocated classes).
    words: u64,
    words_differing: u64,
}

#[derive(Default)]
struct State {
    frame: u64,
    cur: HashMap<(u8, u64), Vec<Entry>>,
    prev: HashMap<(u8, u64), Vec<Entry>>,
    counts: [Counts; 4],
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// At most this many ranges are hashed for one preparation (the rest is left out of both sides).
const MAX_RANGES: usize = 1024;

fn content_hash(a: u64, n: u64) -> u64 {
    let mut h = super::fx::FxHasher::default();
    if super::cp::guest_readable(a, n) {
        let mut k = 0;
        while k + 4 <= n {
            h.write_u32(unsafe { std::ptr::read_volatile((a + k) as *const u32) });
            k += 4;
        }
    } else {
        h.write_u64(u64::MAX);
    }
    h.finish()
}

/// Notes one preparation of stage class `slot` (0-3, as `shaders::stat_slot`).
pub fn note(slot: usize, addr: u64, spec: u64, user: &[u32], reads: &[(u64, u64)]) {
    let reads = &reads[..reads.len().min(MAX_RANGES)];
    let entry = Entry { spec, user: user.to_vec(), ranges: reads.to_vec(), hashes: reads.iter().map(|&(a, n)| content_hash(a, n)).collect() };
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if st.frame != frame {
        st.prev = std::mem::take(&mut st.cur);
        st.frame = frame;
    }
    let key = (slot as u8, addr);
    let nth = st.cur.get(&key).map_or(0, |v| v.len());
    let (class, changed) = classify(st.prev.get(&key).and_then(|v| v.get(nth)), &entry);
    let c = &mut st.counts[slot.min(3)];
    c.by_class[class as usize] += 1;
    if matches!(class, Class::Rewritten | Class::RelocatedChanged) {
        c.ranges += entry.ranges.len() as u64;
        c.changed += changed as u64;
    }
    if matches!(class, Class::RelocatedSame | Class::RelocatedChanged) {
        let p = &st.prev[&key][nth];
        c.words += entry.user.len() as u64;
        c.words_differing += p.user.iter().zip(&entry.user).filter(|(a, b)| a != b).count() as u64;
    }
    st.cur.entry(key).or_default().push(entry);
}

/// The profile report's line (empty when nothing was noted).
pub fn line() -> String {
    let g = STATE.lock();
    let Some(st) = g.as_ref() else { return String::new() };
    const STAGES: [&str; 4] = ["vertex", "pixel", "compute (graphics queue)", "compute (compute queues)"];
    let parts: Vec<String> = st
        .counts
        .iter()
        .zip(STAGES)
        .filter(|(c, _)| c.by_class.iter().sum::<u64>() > 0)
        .map(|(c, name)| {
            let total = c.by_class.iter().sum::<u64>().max(1) as f64;
            let classes: Vec<String> = CLASS_NAMES.iter().zip(c.by_class).map(|(n, k)| format!("{n} {:.0}%", 100.0 * k as f64 / total)).collect();
            format!(
                "{name}: {} (changed classes: {:.0}% of ranges changed; relocated: {:.0}% of user words differ)",
                classes.join(", "),
                100.0 * c.changed as f64 / c.ranges.max(1) as f64,
                100.0 * c.words_differing as f64 / c.words.max(1) as f64
            )
        })
        .collect();
    format!("    preparations against the previous frame's same program and use (`reuse_census`): {}\n", parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(user: &[u32], ranges: &[(u64, u64)], hashes: &[u64]) -> Entry {
        Entry { spec: 1, user: user.to_vec(), ranges: ranges.to_vec(), hashes: hashes.to_vec() }
    }

    #[test]
    fn classes() {
        let a = e(&[1, 2], &[(0x1000, 16)], &[7]);
        assert_eq!(classify(None, &a), (Class::New, 0));
        assert_eq!(classify(Some(&a), &a), (Class::Identical, 0));
        assert_eq!(classify(Some(&a), &e(&[1, 2], &[(0x1000, 16)], &[8])), (Class::Rewritten, 1));
        assert_eq!(classify(Some(&a), &e(&[1, 3], &[(0x2000, 16)], &[7])), (Class::RelocatedSame, 0));
        assert_eq!(classify(Some(&a), &e(&[1, 3], &[(0x2000, 16)], &[9])), (Class::RelocatedChanged, 1));
        assert_eq!(classify(Some(&a), &e(&[1, 2], &[(0x1000, 32)], &[7])), (Class::OtherShape, 0));
        assert_eq!(classify(Some(&a), &e(&[1, 2], &[(0x1000, 16), (0x3000, 4)], &[7, 1])), (Class::OtherShape, 0));
        let mut b = a.clone();
        b.spec = 2;
        assert_eq!(classify(Some(&a), &b), (Class::OtherShape, 0));
    }
}
