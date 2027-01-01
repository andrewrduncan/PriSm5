//! Marked pages of a texture compared before its upload is asked for (`tune page_sums`).
//!
//! The write watch marks whole pages. A page the game writes in every frame marks each texture whose
//! range holds it: small ones that share the page with other data, and large ones of which only the
//! small levels are loaded while the game keeps other things in the place of the large. Each such
//! mark sent the texture to a helper thread, which hashed every (mip, layer) the page touches (a
//! level of 1 MiB for one page) and nearly always found nothing to copy, and the batches waited for
//! it. Here the marked pages' own bytes, as far as they belong to the texture, are compared with
//! what they were when the image was last known to hold them.
//!
//! A sum counts only once a full check that began after it was taken has copied nothing and the
//! bytes still have it then: so long the image holds what memory does. They are forgotten where an
//! image takes other contents, whatever the switch says: every upload under the cache's lock, every
//! deferred one that copies, an image made anew, one the GPU held or cleared (`other_contents`);
//! and at every mark of another kind.

use super::hal;
use super::images::ImageKey;
use parking_lot::Mutex;
use super::fx::Map as HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const PAGE: u64 = 4096;
/// Marks over more pages than this go the long way at once.
const MOST: usize = 8;
/// Textures remembered; with more all are forgotten.
const TEXTURES: usize = 4096;

struct Sum {
    page: u64,
    sum: u64,
    /// The image is known to hold these bytes.
    sure: bool,
}

struct Sums {
    image: hal::Image,
    pages: Vec<Sum>,
}

static SUMS: Mutex<Option<HashMap<ImageKey, Sums>>> = Mutex::new(None);
/// Whether there ever was a sum (without one, nothing takes the lock).
static USED: AtomicBool = AtomicBool::new(false);
/// [marks found to change nothing, marks sent the long way, sums made sure, forgotten for a copy].
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The pages `marks` lie on, each once. None: too many, or a mark of unknown extent.
fn pages(marks: &[(u64, u64)]) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for &(a, n) in marks {
        if n == 0 || n > MOST as u64 * PAGE {
            return None;
        }
        let mut p = a & !(PAGE - 1);
        while p < a + n {
            if !out.contains(&p) {
                out.push(p);
            }
            p += PAGE;
        }
    }
    (!out.is_empty() && out.len() <= MOST).then_some(out)
}

/// The part of page `p` that lies in the texture's `range` (base, bytes).
fn own(p: u64, range: (u64, u64)) -> Option<(u64, u64)> {
    let (a, b) = (p.max(range.0), (p + PAGE).min(range.0 + range.1));
    (a < b).then(|| (a, b - a))
}

/// Whether the texture's own bytes in the pages of `marks` are those its `image` is known to hold.
/// Where not, they are remembered for `checked`. `sum(a, n)`: of `n` bytes at `a`, None where they
/// can't be read. The caller has armed the watch again before this: a write from now on marks anew.
fn same(s: &mut HashMap<ImageKey, Sums>, key: &ImageKey, image: hal::Image, range: (u64, u64), marks: &[(u64, u64)], sum: impl Fn(u64, u64) -> Option<u64>) -> bool {
    // (A texture of unknown extent owns no page, which says nothing.)
    let now = pages(marks).filter(|_| range.1 > 0).and_then(|ps| ps.iter().filter_map(|&p| own(p, range).map(|o| (p, o))).map(|(p, (a, n))| sum(a, n).map(|h| (p, h))).collect::<Option<Vec<_>>>());
    let Some(now) = now else {
        s.remove(key);
        return false;
    };
    if s.len() >= TEXTURES && !s.contains_key(key) {
        s.clear();
    }
    let e = s.entry(*key).or_insert_with(|| Sums { image, pages: Vec::new() });
    if e.image != image {
        *e = Sums { image, pages: Vec::new() };
    }
    if now.iter().all(|&(p, h)| e.pages.iter().any(|x| x.page == p && x.sum == h && x.sure)) {
        return true;
    }
    // (Pages of earlier marks stay: what the image holds of them is not in question.)
    e.pages.retain(|x| x.sure && !now.iter().any(|n| n.0 == x.page));
    if e.pages.len() + now.len() > 4 * MOST {
        e.pages.clear();
    }
    e.pages.extend(now.into_iter().map(|(page, sum)| Sum { page, sum, sure: false }));
    false
}

/// The full check `same` sent the texture to has ended: with `copied` the image holds other bytes
/// than before, else those it was compared with.
fn checked(s: &mut HashMap<ImageKey, Sums>, key: &ImageKey, image: hal::Image, range: (u64, u64), copied: bool, sum: impl Fn(u64, u64) -> Option<u64>) -> u64 {
    if copied || s.get(key).is_none_or(|e| e.image != image) {
        s.remove(key);
        return 0;
    }
    let e = s.get_mut(key).unwrap();
    e.pages.retain_mut(|x| {
        x.sure = x.sure || own(x.page, range).and_then(|(a, n)| sum(a, n)) == Some(x.sum);
        x.sure
    });
    e.pages.len() as u64
}

fn read_sum(a: u64, n: u64) -> Option<u64> {
    (crate::mem::rg_page_readable(a, n) == Some(true)).then(|| super::images::hash_bytes(a, n as usize))
}

/// `same` for a mark by the CPU over the texture `key` in `range`.
pub(super) fn unchanged(key: &ImageKey, image: hal::Image, range: (u64, u64), marks: &[(u64, u64)]) -> bool {
    let _readers = crate::mem::guest_readers_recursive();
    USED.store(true, Relaxed);
    let same = same(SUMS.lock().get_or_insert_with(HashMap::default), key, image, range, marks, read_sum);
    COUNTS[!same as usize].fetch_add(1, Relaxed);
    same
}

/// `checked`, by the thread that ends the texture's re-upload.
pub(super) fn upload_ended(key: &ImageKey, image: hal::Image, range: (u64, u64), copied: bool) {
    if !USED.load(Relaxed) {
        return;
    }
    // (Before the lock, as in `unchanged`.)
    let _readers = (!copied).then(crate::mem::guest_readers_recursive);
    let mut g = SUMS.lock();
    let Some(s) = g.as_mut().filter(|s| s.contains_key(key)) else { return };
    if copied {
        COUNTS[3].fetch_add(1, Relaxed);
    }
    COUNTS[2].fetch_add(checked(s, key, image, range, copied, read_sum), Relaxed);
}

/// The texture takes contents another way: nothing is known of its pages.
pub(super) fn forget(key: &ImageKey) {
    if !USED.load(Relaxed) {
        return;
    }
    if let Some(s) = SUMS.lock().as_mut() {
        s.remove(key);
    }
}

/// Whether any page of `key` is known to be what its image holds.
#[cfg(test)]
pub(super) fn knows(key: &ImageKey) -> bool {
    SUMS.lock().as_ref().and_then(|s| s.get(key)).is_some_and(|e| e.pages.iter().any(|p| p.sure))
}

/// Their part of the status line.
pub(super) fn line() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(0) + c(1) == 0 {
        return String::new();
    }
    format!("\n      marked pages compared first (`tune page_sums`): {} marks changed nothing of their texture, {} went to the full check; {} page sums made sure, {} textures' forgotten for a copy", c(0), c(1), c(2), c(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const R: (u64, u64) = (0x10e00, 0x3000);

    struct Memory(RefCell<std::collections::BTreeMap<u64, u64>>);
    impl Memory {
        fn sum(&self) -> impl Fn(u64, u64) -> Option<u64> + '_ {
            |a, n| Some(self.0.borrow().range(a..a + n).fold(7, |h, (k, v)| h * 31 + k * 3 + v))
        }
        fn set(&self, a: u64, v: u64) {
            self.0.borrow_mut().insert(a, v);
        }
    }
    fn start() -> (HashMap<ImageKey, Sums>, ImageKey, hal::Image, Memory) {
        let key = ImageKey { base: R.0, format: hal::Format::R8G8B8A8_UNORM, width: 64, height: 48, layers: 1, levels: 1, ty3d: false, cube: false, samples: 1 };
        (HashMap::default(), key, hal::Image::default(), Memory(Default::default()))
    }

    #[test]
    fn a_page_counts_once_a_full_check_found_nothing() {
        let (mut s, k, i, m) = start();
        let mark = [(0x12000, PAGE)];
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
        // (Not checked yet: the image may hold other bytes.)
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
        assert_eq!(checked(&mut s, &k, i, R, false, m.sum()), 1);
        assert!(same(&mut s, &k, i, R, &mark, m.sum()));
        m.set(0x12008, 5);
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
        // The check copied it: nothing is known until one that copies nothing.
        checked(&mut s, &k, i, R, true, m.sum());
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
        checked(&mut s, &k, i, R, false, m.sum());
        assert!(same(&mut s, &k, i, R, &mark, m.sum()));
        // What it was before is not what the image holds.
        m.set(0x12008, 0);
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
    }

    #[test]
    fn a_write_during_the_check_leaves_the_page_unsure() {
        let (mut s, k, i, m) = start();
        let mark = [(0x12000, PAGE)];
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
        m.set(0x12010, 9);
        assert_eq!(checked(&mut s, &k, i, R, false, m.sum()), 0);
        m.set(0x12010, 0);
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()));
    }

    #[test]
    fn only_the_textures_own_bytes_of_a_page_count() {
        let (mut s, k, i, m) = start();
        let mark = [(0x10000, PAGE)];
        same(&mut s, &k, i, R, &mark, m.sum());
        checked(&mut s, &k, i, R, false, m.sum());
        m.set(0x10df8, 1);
        assert!(same(&mut s, &k, i, R, &mark, m.sum()), "its neighbour in the page");
        m.set(0x10e00, 1);
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()), "its own first bytes");
    }

    #[test]
    fn another_image_unreadable_bytes_and_wide_marks_go_the_long_way() {
        let (mut s, k, i, m) = start();
        assert!(!same(&mut s, &k, i, (0, 0), &[(0x12000, PAGE)], m.sum()), "a texture of unknown extent");
        let mark = [(0x12000, PAGE)];
        same(&mut s, &k, i, R, &mark, m.sum());
        checked(&mut s, &k, i, R, false, m.sum());
        assert!(!same(&mut s, &k, i, R, &mark, |_, _| None));
        assert!(!same(&mut s, &k, i, R, &mark, m.sum()), "forgotten with it");
        checked(&mut s, &k, i, R, false, m.sum());
        assert!(!same(&mut s, &k, i, (0x10e00, 1 << 20), &[(0x12000, 64 * PAGE)], m.sum()));
        assert!(pages(&[(0x12000, 0)]).is_none() && pages(&[]).is_none());
        assert_eq!(pages(&[(0x12800, 0x1000), (0x12000, 8)]), Some(vec![0x12000, 0x13000]));
    }
}
