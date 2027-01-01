//! A large image table's views, found again as a whole (`tune table_memo`).
//!
//! A learned table that grew (`tablelearn`) binds up to 1023 textures with every draw that reads
//! it, and seldom changes from one draw to the next. Entry by entry (`exec::table_hits`) each
//! draw looked every one of them up in the thread's view memo: in GTA VI's boat ride some 200,000
//! look-ups a frame on the recording thread alone (profile of 2027-01-01). Here the thread keeps
//! the table's bindings with the words they were found for. They are handed out again when the
//! words are the same and every distinct view still holds, by the same rule as a single view's
//! memo (`images::ViewMemo::miss`); a view that does not is looked up anew, it alone.
use super::{desc::Tsharp, hal, images};
mod census;
#[cfg(all(test, gpu_vulkan))]
mod small_race;
pub(super) use census::observe as census;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Entries from which on a table is kept whole: one that grew at least once. The many small ones
/// (GTA VI has over 4,000) would push each other out.
pub const LEAST: usize = 64;
/// Tables a thread keeps at most; full, it forgets all of them. One of 1023 entries takes some
/// 200 KiB.
const KEPT: usize = 32;
/// No view: the entry is the dummy of the declaration's kind.
const NONE: u16 = u16::MAX;

/// What of a declaration decides its entries' views besides their words: dimension and number
/// class, and whether multisampled images are real.
pub type Kind = (rdna::translate::ImageDim, rdna::translate::NumClass, bool);

struct Kept {
    kind: Kind,
    none: hal::ImageView,
    /// The entries' words as the view memo reads them (all 0: no entry).
    words: Vec<[u32; 8]>,
    /// Which of `views` an entry has (`NONE`: the dummy).
    of: Vec<u16>,
    /// The distinct views, and the first entry of each.
    views: Vec<(images::HeldView, u16)>,
    /// As long as the binding (`count`), the dummy behind the last entry.
    infos: Vec<hal::ImageBinding>,
    /// The frame the images' use was last noted in.
    used: u64,
}

thread_local! {
    static TABLES: std::cell::RefCell<super::fx::Map<u64, Kept>> = std::cell::RefCell::new(Default::default());
}

/// Tables handed out again; of them, with views looked up anew; those views; tables made; given
/// up, a view being in no memo of the thread; compared (`tune table_memo` 2), and different.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub fn line() -> String {
    let v: Vec<u64> = STATS.iter().map(|c| c.load(Relaxed)).collect();
    if v[0] + v[3] + v[4] == 0 {
        return census::line();
    }
    format!("    large image tables kept whole (tune table_memo): {} handed out again ({} of them with {} views looked up anew), {} made, {} given up; compared {}, different {}\n", v[0], v[1], v[2], v[3], v[4], v[5], v[6]) + &census::line()
}

/// Counts a comparison with the look-up entry by entry.
pub fn compared(same: bool) {
    STATS[5].fetch_add(1, Relaxed);
    if !same && STATS[6].fetch_add(1, Relaxed) < 8 {
        crate::warn!("table_memo: a table kept whole differs from its entries' own views");
    }
}

fn words(t: &Option<Tsharp>) -> [u32; 8] {
    t.as_ref().map_or([0; 8], images::memo_raw)
}

/// Where a table is kept: by its length, kind and a few of its entries. Two tables that agree in
/// those take each other's place, no more: the words are compared whole.
fn place(kind: &Kind, count: usize, entries: &[Option<Tsharp>]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = super::fx::FxHasher::default();
    (entries.len(), count, kind).hash(&mut h);
    for k in 0..8 {
        words(&entries[k * (entries.len() - 1) / 7]).hash(&mut h);
    }
    h.finish()
}

/// The bindings of a table of `entries` (`LEAST` and more) in a binding of `count`, written to
/// `infos`, its images added to `images`. `none`: the dummy; `want`: as what an entry is viewed
/// (None: the dummy is bound for it); `find`: one view from the thread's memo. False: a view is in
/// no memo of this thread, nothing was added.
#[allow(clippy::too_many_arguments)]
pub fn bindings(
    kind: Kind,
    none: hal::ImageView,
    count: usize,
    entries: &[Option<Tsharp>],
    frame: u64,
    want: impl Fn(&Tsharp) -> Option<Option<hal::ViewDim>>,
    find: impl Fn(&Tsharp, Option<hal::ViewDim>) -> Option<images::HeldView>,
    images: &mut Vec<hal::Image>,
    infos: &mut Vec<hal::ImageBinding>,
) -> bool {
    TABLES.with_borrow_mut(|m| {
        let at = place(&kind, count, entries);
        let same = m.get(&at).is_some_and(|k| {
            (k.kind, k.none, k.infos.len(), k.words.len()) == (kind, none, count, entries.len()) && k.words.iter().zip(entries).all(|(w, t)| *w == words(t))
        });
        if !same {
            if m.len() >= KEPT && !m.contains_key(&at) {
                m.clear();
            }
            let Some(k) = make(kind, none, count, entries, &want, &find) else {
                m.remove(&at);
                STATS[4].fetch_add(1, Relaxed);
                return false;
            };
            STATS[3].fetch_add(1, Relaxed);
            m.insert(at, k);
        }
        let Some(k) = m.get_mut(&at) else { return false };
        if same && !renew(k, entries, frame, &want, &find) {
            m.remove(&at);
            STATS[4].fetch_add(1, Relaxed);
            return false;
        }
        if k.used != frame {
            k.used = frame;
            k.views.iter().for_each(|(v, _)| v.note_use(frame));
        }
        images.extend(k.views.iter().map(|(v, _)| v.image()));
        infos.clear();
        infos.extend_from_slice(&k.infos);
        true
    })
}

fn make(
    kind: Kind,
    none: hal::ImageView,
    count: usize,
    entries: &[Option<Tsharp>],
    want: &impl Fn(&Tsharp) -> Option<Option<hal::ViewDim>>,
    find: &impl Fn(&Tsharp, Option<hal::ViewDim>) -> Option<images::HeldView>,
) -> Option<Kept> {
    let mut by: super::fx::Map<[u32; 8], u16> = Default::default();
    by.reserve(entries.len());
    let mut k = Kept { kind, none, words: entries.iter().map(words).collect(), of: vec![NONE; entries.len()], views: Vec::new(), infos: vec![hal::image_binding(none); count], used: u64::MAX };
    for (i, t) in entries.iter().enumerate() {
        let Some((t, as_)) = t.as_ref().and_then(|t| Some((t, want(t)?))) else { continue };
        // (What an entry is viewed as follows from its words and the table's kind.)
        let v = match by.get(&k.words[i]) {
            Some(&v) => v,
            None => {
                k.views.push((find(t, as_)?, i as u16));
                let v = (k.views.len() - 1) as u16;
                by.insert(k.words[i], v);
                v
            }
        };
        k.of[i] = v;
        if let Some(b) = k.infos.get_mut(i) {
            *b = hal::image_binding(k.views[v as usize].0.view());
        }
    }
    Some(k)
}

/// Looks up anew the views of `k` that hold no longer; false when one is in no memo.
fn renew(
    k: &mut Kept,
    entries: &[Option<Tsharp>],
    frame: u64,
    want: &impl Fn(&Tsharp) -> Option<Option<hal::ViewDim>>,
    find: &impl Fn(&Tsharp, Option<hal::ViewDim>) -> Option<images::HeldView>,
) -> bool {
    let any = images::scrubbing();
    let mut anew = 0;
    for v in 0..k.views.len() {
        let (held, first) = k.views[v];
        if held.holds(frame, any) {
            continue;
        }
        let Some(now) = entries[first as usize].as_ref().and_then(|t| find(t, want(t)?)) else { return false };
        anew += 1;
        k.views[v].0 = now;
        // (Its use in this frame is noted by the look-up.)
        if now.view() != held.view() {
            for (b, _) in k.infos.iter_mut().zip(&k.of).filter(|(_, o)| **o == v as u16) {
                *b = hal::image_binding(now.view());
            }
        }
    }
    STATS[0].fetch_add(1, Relaxed);
    if anew != 0 {
        STATS[1].fetch_add(1, Relaxed);
        STATS[2].fetch_add(anew, Relaxed);
    }
    true
}

#[cfg(all(test, gpu_vulkan))]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use rdna::translate::{ImageDim, NumClass};

    const KIND: Kind = (ImageDim::D2, NumClass::Float, false);

    fn texture(at: u32, n: u32) -> Tsharp {
        Tsharp::decode(&[at + n * 64, 56 << 20, 0, 9 << 28 | 0xFAC, 0, 0, 0, 0])
    }
    fn raw(n: u64) -> hal::ImageView {
        hal::ImageView::from_raw(n)
    }
    fn keys(infos: &[hal::ImageBinding]) -> Vec<hal::ImageView> {
        infos.iter().map(hal::binding_view).collect()
    }

    /// A table kept whole gives what its entries give one by one: duplicates, holes and the dummy
    /// behind the last; again without a look-up; and another table's words are never taken for it.
    #[test]
    fn a_table_is_found_again_whole() {
        let asked = std::cell::Cell::new(0);
        let entries: Vec<_> = (0..100u32).map(|i| (i % 7 != 3).then(|| texture(0x7_9400_00, i % 40))).collect();
        let held: Vec<_> = (0..60u32).map(|n| images::HeldView::sample(texture(0x7_9400_00, n).base, 1000 + n as u64, 5)).collect();
        let of = |t: &Tsharp| ((t.raw[0] - 0x7_9400_00) / 64) as usize;
        let find = |t: &Tsharp, _: Option<hal::ViewDim>| {
            asked.set(asked.get() + 1);
            Some(held[of(t)])
        };
        let get = |e: &[Option<Tsharp>], frame| {
            let (mut im, mut infos) = (Vec::new(), Vec::new());
            assert!(bindings(KIND, raw(1), 127, e, frame, |_| Some(None), find, &mut im, &mut infos));
            (keys(&infos), im.len())
        };
        let own = |e: &[Option<Tsharp>]| -> Vec<hal::ImageView> { (0..127).map(|i| e.get(i).and_then(|t| t.as_ref()).map_or(raw(1), |t| raw(1000 + of(t) as u64))).collect() };
        let (a, n) = get(&entries, 5);
        assert_eq!((a, asked.get()), (own(&entries), n), "one look-up for each texture");
        assert_eq!(get(&entries, 5), (own(&entries), n));
        assert_eq!(asked.get(), n, "no look-up the second time");
        // (An entry `place` does not look at, so both are kept at one place.)
        let mut other = entries.clone();
        other[1] = Some(texture(0x7_9400_00, 50));
        assert_eq!(get(&other, 5).0, own(&other));
        assert_eq!(get(&entries, 5).0, own(&entries));
    }

    /// A view that holds no longer is looked up anew, it alone, in all its entries; a use is noted
    /// in every frame; and a view in no memo gives the table up.
    #[test]
    fn a_changed_texture_is_looked_up_anew() {
        let entries: Vec<_> = (0..80u32).map(|i| Some(texture(0x7_9500_00, i % 20))).collect();
        let base = texture(0x7_9500_00, 4).base;
        let (now, asked) = (std::cell::Cell::new(2000), std::cell::Cell::new(0));
        let first = images::HeldView::sample(texture(0x7_9500_00, 0).base, 2000, 5);
        let find = |t: &Tsharp, _: Option<hal::ViewDim>| {
            asked.set(asked.get() + 1);
            let n = (t.raw[0] - 0x7_9500_00) as u64 / 64;
            match (now.get(), n) {
                (0, _) => None,
                (_, 0) => Some(first),
                (b, n) => Some(images::HeldView::sample(t.base, b + n, 6)),
            }
        };
        let get = |frame| {
            let mut infos = Vec::new();
            bindings(KIND, raw(1), 80, &entries, frame, |_| Some(None), find, &mut Vec::new(), &mut infos).then(|| keys(&infos))
        };
        // (Other tests' images move the generation of all: tried until it stood still.)
        let ok = (0..1000).any(|_| {
            now.set(2000);
            get(6).unwrap();
            asked.set(0);
            now.set(3000);
            images::change_at(base);
            let v = get(6).unwrap();
            asked.get() == 1 && (0..80).all(|i| v[i] == raw(if i % 20 == 4 { 3004 } else { 2000 + i as u64 % 20 }))
        });
        assert!(ok, "only the texture that changed, in all four of its entries");
        if images::scrubbing() {
            get(9).unwrap();
            assert_eq!(first.used(), 9);
        }
        now.set(0);
        images::change_at(base);
        assert!(get(9).is_none());
    }

    /// A large table's bindings kept whole against entry by entry, over the thread's real view
    /// memo: 48 pairs in an order by lot, 4 tables in turn as a frame's draws read them.
    /// `cargo test --release -- --ignored --nocapture kept_table_race`.
    #[test]
    #[ignore = "a race; run alone"]
    fn kept_table_race() {
        use super::super::{exec, tune};
        let t = |n: u32| Tsharp::decode(&[0x7_9600_00 + n * 64, 56 << 20, 0, 9 << 28 | 0xFAC, 0, 0, 0, 0]);
        for (n, images) in [(1000usize, 1000u32), (1000, 400), (600, 600), (200, 200)] {
            let tables: Vec<Vec<Option<Tsharp>>> = (0..4u32).map(|k| (0..n as u32).map(|i| (i % 9 != 3).then(|| t((i * 7 + k * 300) % images + k * 200))).collect()).collect();
            let frame = 5;
            let mut round = |memo: u64| {
                assert!(tune::set("table_memo", memo));
                let (mut ims, mut spare, mut sum) = (Vec::new(), Vec::new(), 0);
                let at = std::time::Instant::now();
                for d in 0..400 {
                    ims.clear();
                    let infos = exec::table_infos((KIND.0, KIND.1), raw(1), 1023, std::hint::black_box(&tables[d % 4]), frame, &mut ims, &mut exec::SeenViews::new(), &mut spare).expect("every view is in the memo");
                    sum += hal::binding_view(&infos[17]).as_raw();
                    spare.push(infos);
                }
                (at.elapsed().as_nanos() as f64 / 400.0, std::hint::black_box(sum))
            };
            let (mut took, mut won, mut lot) = ([Vec::new(), Vec::new()], 0, 0x9e37_79b9_7f4a_7c15u64);
            for _ in 0..48 {
                // (Images of other tests move the generations: made anew for each pair.)
                tables.iter().flatten().flatten().for_each(|t| images::HeldView::sample(t.base, t.base >> 8, frame).remember(t, None));
                (round(0), round(1));
                lot = lot.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                let mut p = [(0.0, 0); 2];
                for k in if lot >> 63 == 0 { [0, 1] } else { [1, 0] } {
                    p[k] = round(k as u64);
                }
                assert_eq!(p[0].1, p[1].1, "the same bindings");
                won += (p[1].0 < p[0].0) as u32;
                (0..2).for_each(|k| took[k].push(p[k].0));
            }
            took.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
            eprintln!("KEPT {n} entries of {images} textures: entry by entry {:.0} ns a draw, whole {:.0} (medians), whole faster in {won} of 48", took[0][24], took[1][24]);
        }
        assert!(tune::set("table_memo", 0));
    }
}
