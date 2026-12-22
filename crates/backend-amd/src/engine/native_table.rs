//! Standalone native compute over images the host cannot use in place (standard swizzle
//! modes, compressed written views): each view becomes a native linear shadow (MEM's
//! `LinearImagePlan`), the program reads its T#s from a host table
//! (`prepare_compute_host_images`), and a written shadow goes back to the guest's bytes when
//! its dispatch retires. Shadows are kept per exact T# for one flip, so readers later in the
//! flip see an earlier writer's texels before its write-back.

use super::host_images::HostComputeProgram;
use super::*;
use crate::native_images::{Gfx11Swizzle, GuestTexture, ImageUse, LinearImagePlan, NativeImage, NativeImagePool};
use std::cell::{Cell, RefCell};

/// DS_NATIVE_SHADOW_RELOAD=1: a written-back shadow is hashed and uploaded again at its next
/// use, as before its cache entry took the written bytes' hash (A/B).
static RELOAD_AFTER_WRITE_BACK: OnceLock<bool> = OnceLock::new();

thread_local! {
    /// The write-backs this thread does now are for the guest's CPU (`write_back`).
    static FOR_CPU: Cell<bool> = const { Cell::new(false) };
}

/// What a submitted list must keep alive until it retires.
pub(super) enum Keep {
    /// A shadow; `true`: written by the list, retiled into the guest's bytes on retirement.
    Image(Arc<NativeImage>, bool),
    Table(Arc<GpuBuf>),
}

thread_local! {
    /// The keeps of the list being translated on this thread (`translate` to `try_submit`).
    pub(super) static PENDING: RefCell<Vec<Keep>> = const { RefCell::new(Vec::new()) };
    /// The current node's private colour spans, and the accepted ones of the list.
    static NODE_PRIVATE: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
    static LIST_PRIVATE: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };

    /// The guest ranges the list being submitted on this thread writes (`table_before_writes`).
    static WRITES: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// `checked` of a shadow whose guest bytes a known GPU write changes: checked again at its
/// next use, after that write completes.
const STALE: u64 = u64::MAX;

// Read-only shadows created together otherwise become due on the same flip.
// A phase can bring the next check forward. A missed phase (unused view)
// never extends its existing four-flip deadline. Use address bits above the
// alignment so adjacent large allocations do not all select the same flip.
fn shadow_phase(base_256: u32) -> u64 {
    u64::from(base_256.wrapping_mul(0x9e37_79b9) >> 30)
}

fn reuse_by_age(checked: u64, generation: u64, phase: Option<u64>) -> bool {
    checked != STALE && generation.checked_sub(checked).is_some_and(|age|
        age == 0 || (age < 4 && phase != Some(generation & 3)))
}

#[test]
fn phased_checks_only_shorten_the_first_interval_of_a_continuous_reader() {
    for start in 0..4 {
        for phase in 0..4 {
            let phase = Some(phase);
            let mut checked = start;
            let mut due = Vec::new();
            for generation in start..=start + 16 {
                assert!(!reuse_by_age(STALE, generation, phase));
                assert!(reuse_by_age(generation, generation, phase));
                assert!(!reuse_by_age(generation, generation + 4, phase));
                assert!(!reuse_by_age(generation, generation + 7, phase));
                if !reuse_by_age(checked, generation, phase) {
                    checked = generation;
                    due.push(generation);
                }
            }
            assert_eq!(due.len(), 4);
            assert!(due.iter().all(|n| Some(n & 3) == phase));
            assert!(due.windows(2).all(|w| w[1] - w[0] == 4));
        }
        for age in 0..8 {
            assert_eq!(reuse_by_age(start, start + age, None), age < 4);
        }
    }
    for step in [256, 4096, 65536, 131072] {
        let phases: HashSet<_> = (0..64).map(|i| shadow_phase(i * step)).collect();
        assert_eq!(phases.len(), 4);
    }
}

// Reject a map racing the current scan. Across flips use the VM's narrower
// backing generation so unrelated streaming mappings do not discard all watches.
static MAP_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(super) fn mapping_changed() {
    MAP_EPOCH.fetch_add(1, Ordering::AcqRel);
}

// A follower shares a completed refresh only within one CPU visibility
// interval. Kernel marks themselves are rearmed on every successful scan.
static VIEW_EPOCH: AtomicU64 = AtomicU64::new(1);
pub(super) fn end_view_epoch() { VIEW_EPOCH.fetch_add(1, Ordering::AcqRel); }
static REFRESH: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

pub(crate) fn reuse_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_WATCH").as_deref() == Ok("1"))
}

#[derive(Default)]
struct WriteNotes(Vec<(u64, u64)>);

impl WriteNotes {
    fn repeat(&mut self, writes: &[(u64, u64)]) -> bool {
        if self.0 == writes { return true; }
        self.0.clear();
        if writes.len() <= 64 { self.0.extend_from_slice(writes); }
        false
    }
    fn changed(&mut self) { self.0.clear(); }
}

#[test]
fn repeated_notes_expire_on_refresh_or_write_set_change() {
    let mut notes = WriteNotes::default();
    let writes = [(4096, 8192)];
    assert!(!notes.repeat(&writes));
    assert!(notes.repeat(&writes));
    assert!(!notes.repeat(&[(4096, 8193)]));
    notes.changed();
    assert!(!notes.repeat(&[(4096, 8193)]));
}

#[derive(Clone)]
struct ShadowWatch {
    range: std::ops::Range<u64>,
    epoch: u64,
    token: u64,
    hashed: u64,
    source_mode: Option<u32>,
    view_epoch: u64,
    hot: u8,
}

fn all_hot(r: &std::ops::Range<u64>, pages: &[u64]) -> bool {
    let count = (r.end.div_ceil(4096) - r.start / 4096) as usize;
    (1..=16).contains(&count) && pages.len() == count
        && pages.iter().enumerate().all(|(i, p)| *p == (r.start / 4096 + i as u64) * 4096)
}

#[test]
fn hot_ranges_require_every_page() {
    assert!(all_hot(&(1..8192), &[0, 4096]));
    assert!(!all_hot(&(1..8192), &[0]));
    assert!(!all_hot(&(0..17*4096), &(0..17*4096).step_by(4096).collect::<Vec<_>>()));
}

impl ShadowWatch {
    fn share(&self, range: &std::ops::Range<u64>, backing: Option<u64>, generation: u64, mode: Option<u32>, view: u64) -> bool {
        self.view_epoch == view && backing.is_some_and(|id| self.valid(range, id, generation, mode))
    }

    fn valid(&self, range: &std::ops::Range<u64>, epoch: u64, generation: u64, source_mode: Option<u32>) -> bool {
        // A CPU watch does not see unreported GPU stores. Keep a periodic
        // full comparison as a backstop in addition to known write barriers.
        self.range == *range && self.epoch == epoch && self.source_mode == source_mode
            && generation.saturating_sub(self.hashed) < 32
    }
}

#[test]
fn shadow_watch_expires_on_remap_extent_change_or_full_refresh() {
    let w = ShadowWatch { range: 0x1040..0x2800, epoch: 1, token: 42, hashed: 3, source_mode: Some(27), view_epoch: 1, hot: 0 };
    assert!(w.share(&w.range, Some(1), 7, Some(27), 1));
    assert!(!w.share(&w.range, Some(1), 7, Some(27), 2));
    assert!(!w.share(&w.range, None, 7, Some(27), 1));
    assert!(!w.share(&w.range, Some(2), 7, Some(27), 1));
    assert!(w.valid(&w.range, 1, 7, Some(27)));
    assert!(!w.valid(&w.range, 1, 7, None));
    assert!(!w.valid(&w.range, 2, 7, Some(27)));
    assert!(!w.valid(&(0x1040..0x2801), 1, 7, Some(27)));
    assert!(!w.valid(&w.range, 1, 35, Some(27)));
}

// Residency follows actual submissions, independently of the content
// check (STALE is u64::MAX) and of CPU-side lookups by refused draws.
// A submission in generation g protects the image through the boundary
// at g+1. Two further idle flips are enough to release it at g+3.
const IDLE_FLIPS: u64 = 2;

// A refused node may leave keeps for the lifetime of the submission.
// Ranges refer to the append-only list, not to VAs: a later accepted
// node can still use the same image.
#[derive(Default)]
pub(super) struct RefusedKeeps(Vec<std::ops::Range<usize>>);

impl RefusedKeeps {
    pub(super) fn record(&mut self, start: usize, end: usize) {
        if start < end { self.0.push(start..end); }
    }

    fn contains(&self, index: usize) -> bool {
        let next = self.0.partition_point(|r| r.end <= index);
        self.0.get(next).is_some_and(|r| r.contains(&index))
    }
}

#[derive(Default)]
struct ImageUses {
    last: HashMap<u64, u64>,
    generation: u64,
}

impl ImageUses {
    fn submit(&mut self, va: u64, generation: u64, index: usize, refused: &RefusedKeeps) {
        if !refused.contains(index) { self.last.insert(va, generation); }
    }

    fn expire(&mut self, generation: u64) {
        self.generation = generation;
        self.last.retain(|_, last| generation.saturating_sub(*last) < 120);
    }

    // A pending or retiring list, another lookup, or a failed publication
    // owns a separate Arc. All must keep the cache binding too.
    fn idle<T>(&self, va: u64, image: &Arc<T>, owners: usize) -> bool {
        self.last.get(&va).is_none_or(|last| self.generation.saturating_sub(*last) > IDLE_FLIPS)
            && Arc::strong_count(image) == owners
    }
}

// REUSE-MAP T33: Vulkan images::note_refused, make_room and evict_longest_unused.
// Cache the size of a cold miss, never a decision about guest contents. Only
// gfx12 texture reads use this memo. Their storage key determines the size.
#[derive(Default)]
struct TextureRoom {
    refused: HashMap<[u32; 8], u64>,
    wanted: u64,
}

impl TextureRoom {
    fn miss(&mut self, key: [u32; 8], bytes: u64) {
        if self.refused.len() >= 4096 { self.refused.clear(); }
        self.refused.insert(key, bytes);
        self.wanted = self.wanted.max(bytes);
    }

    fn blocked(&mut self, key: &[u32; 8], cached: bool, used: u64, cap: u64) -> bool {
        let Some(&bytes) = self.refused.get(key) else { return false };
        if cached || bytes <= cap.saturating_sub(used) { return false; }
        // Retry eviction at the next flip as pending owners may have retired.
        self.wanted = self.wanted.max(bytes);
        true
    }

    // Native has a separate admission cap for sampled textures. Apply the
    // watermarks there, before compute inputs or outputs lose their reserve.
    fn sweep(&mut self, used: u64, cap: u64) -> (u64, u64) {
        let wanted = std::mem::take(&mut self.wanted);
        if wanted > cap.saturating_sub(used) && wanted <= cap {
            (IDLE_FLIPS + 1, (2 * wanted).clamp(128 << 20, 512 << 20))
        } else if used > cap * 85 / 100 {
            (30, used - cap * 75 / 100)
        } else {
            (120, 0)
        }
    }
}

// Only clean, unreferenced textures with actual submissions reach this
// list. Never use the validation stamp: it may be STALE or refreshed on a
// refused draw. Oldest first, with stable ordering for a tied generation.
fn victims(mut idle: Vec<(u64, [u32; 8], u64)>, mut bytes: u64) -> Vec<[u32; 8]> {
    idle.sort_unstable();
    let mut out = Vec::new();
    for (_, key, size) in idle {
        if bytes == 0 { break; }
        out.push(key);
        bytes = bytes.saturating_sub(size);
    }
    out
}

#[test]
fn refused_texture_retries_on_room_or_reuse() {
    let mut room = TextureRoom::default();
    let key = [1; 8];
    let mut other = key;
    other[7] += 1;
    room.miss(key, 2 << 16);
    assert!(room.blocked(&key, false, 9 << 16, 10 << 16));
    assert!(!room.blocked(&other, false, 9 << 16, 10 << 16));
    assert!(!room.blocked(&key, true, 9 << 16, 10 << 16), "cached shadow may hash-hit");
    assert!(!room.blocked(&key, false, 8 << 16, 10 << 16), "exact fit after release");
}

#[test]
fn texture_pressure_uses_admission_cap_and_oldest_first() {
    let mut room = TextureRoom::default();
    let mib = 1 << 20;
    assert_eq!(room.sweep(85 * mib, 100 * mib), (120, 0));
    assert_eq!(room.sweep(90 * mib, 100 * mib), (30, 15 * mib));
    room.miss([0; 8], 80 * mib);
    assert_eq!(room.sweep(50 * mib, 100 * mib), (3, 160 * mib));
    assert_eq!(room.sweep(50 * mib, 100 * mib), (120, 0));
    assert!(room.blocked(&[0; 8], false, 50 * mib, 100 * mib));
    assert_eq!(room.sweep(50 * mib, 100 * mib).0, 3);
    let candidates = vec![(8, [1; 8], 8), (3, [2; 8], 6), (4, [3; 8], 8)];
    assert_eq!(victims(candidates, 10), vec![[2; 8], [3; 8]]);
}

#[test]
fn budget_preflight_refuses_only_misses_that_cannot_fit() {
    assert!(budget_preflight_refuses(false, || false), "cold and no room: no read, no hash");
    assert!(!budget_preflight_refuses(false, || true), "cold with room: upload as before");
    // A cached shadow may still match its hash, which needs no room: never asked.
    assert!(!budget_preflight_refuses(true, || panic!("a reusable shadow must not consult the budget")));
}

#[test]
fn budget_inventory_counts_surfaces_held_under_several_keys() {
    let key = |w0: u32, w1: u32| [w0, w1, 0, 0, 0, 0, 0, 0];
    let entries = vec![
        (key(1, 0xa9 << 20), 0x100, 3 << 20, "2048x2048 Bc1Unorm".to_string()),
        (key(1, 0xaa << 20), 0x100, 3 << 20, "2048x2048 Bc1Srgb".to_string()),
        (key(2, 0), 0x200, 16 << 20, "1920x1080 Rgba16Float".to_string()),
    ];
    let lines = cache_inventory(&entries);
    assert_eq!(lines[0], "3 entries, 22 MiB, 2 distinct guest bases; 2 entries share a base, 3 MiB beyond the largest of each");
    assert!(lines[1].starts_with("base 0x100: 2 keys, words [1] differ"), "{}", lines[1]);
    assert_eq!(lines[2], "1 x 1920x1080 Rgba16Float: 16 MiB");
}

#[test]
fn submitted_image_outlives_unused_decode_even_when_stale() {
    let mut uses = ImageUses::default();
    let decode = Arc::new(1);
    let output = Arc::new(2);
    let mut refused = RefusedKeeps::default();
    refused.record(0, 2);
    refused.record(3, 3);
    refused.record(4, 5);
    uses.submit(1, 10, 0, &refused);
    uses.submit(2, 10, 1, &refused);
    uses.submit(2, 10, 2, &refused);
    uses.expire(11);
    assert!(uses.idle(1, &decode, 1), "a refused draw did not use the decode");
    assert!(!uses.idle(2, &output, 1));
    uses.submit(2, 11, 3, &refused);
    uses.submit(2, 12, 4, &refused); // refused again, must still expire at 14
    uses.expire(13);
    assert!(!uses.idle(2, &output, 1));
    uses.expire(14);
    let pending = output.clone();
    assert!(!uses.idle(2, &output, 1));
    let dirty = output.clone();
    assert!(!uses.idle(2, &output, 2), "do not publish across pending use");
    drop(pending);
    assert!(uses.idle(2, &output, 2), "cache + dirty may publish");
    assert!(!uses.idle(2, &output, 1), "failed publication keeps ownership");
    drop(dirty);
    assert!(uses.idle(2, &output, 1));
}

#[derive(Default)]
pub(super) struct TableState {
    programs: HashMap<(u64, u64), Result<Arc<HostComputeProgram>, String>>,
    /// Per exact T#: its shadow, the guest bytes' hash it was uploaded from, and the flip it
    /// was last checked in (checked again once per flip).
    images: HashMap<[u32; 8], (Arc<NativeImage>, Option<u64>, u64)>,
    uses: ImageUses,
    room: TextureRoom,
    notes: WriteNotes,
    watches: HashMap<[u32; 8], ShadowWatch>,
    /// Tables by their exact words (a flip's dispatches repeat them).
    tables: HashMap<Vec<[u32; 8]>, Arc<GpuBuf>>,
    pool: Option<Arc<NativeImagePool>>,
    constant_texel: Option<Arc<GpuBuf>>,
    retiring: Vec<(sync::Ticket, Vec<Keep>)>,
    generation: u64,
    /// Written shadows whose lists retired, written back at the next flip (by guest base).
    dirty: HashMap<u64, Arc<NativeImage>>,
    /// Write-backs under way (outside the lock): readers of their bytes wait for them.
    writing: Vec<(u64, u64, u64)>,
    writing_next: u64,
    /// Guest ranges submitted work writes, until it completes: an upload from them waits.
    writers: Vec<(u64, u64, sync::Ticket)>,
    /// What the host CPU or a kernel wrote, for the DCC strip guard.
    host_written: Spans,
    /// Counts and microseconds: (dispatches, hashes, hash µs, uploads, upload µs, upload bytes,
    /// write-backs, write-back µs, new tables).
    pub(super) stats: [u64; 10],
}

/// The PS5 GPU's pipes (log2) for XOR swizzle modes: what the Vulkan path assumes too.
pub(super) const GUEST_PIPES_LOG2: u32 = 4;

/// Shadow memory for one flip's images (GTT).
const POOL_BYTES: u64 = 3 << 30;

/// The budget in use: `DS_NATIVE_SHADOW_POOL_MIB`, else `POOL_BYTES`. (The default is from when
/// every shadow was in system memory; on a card most are now in its own.)
fn pool_bytes() -> u64 {
    pool_setting(std::env::var("DS_NATIVE_SHADOW_POOL_MIB").ok().as_deref())
}

fn pool_setting(mib: Option<&str>) -> u64 {
    mib.and_then(|m| m.parse::<u64>().ok()).filter(|m| (256..=16384).contains(m)).map_or(POOL_BYTES, |m| m << 20)
}

#[test]
fn the_shadow_budget_takes_a_sane_setting_only() {
    assert_eq!(pool_setting(None), 3 << 30);
    assert_eq!(pool_setting(Some("6144")), 6 << 30);
    for bad in ["", "0", "99999999", "6g", "18446744073709551615"] {
        assert_eq!(pool_setting(Some(bad)), POOL_BYTES);
    }
}

/// A fast content hash for change detection: four independent lanes of 8 bytes, and surfaces
/// over 4 MiB hashed in 1 MiB pieces on several threads (the pieces' hashes combined in order).
pub(crate) fn fast_hash(bytes: &[u8]) -> u64 {
    const PIECE: usize = 1 << 20;
    if bytes.len() <= 4 * PIECE {
        return lanes_hash(bytes);
    }
    let pieces: Vec<&[u8]> = bytes.chunks(PIECE).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = pieces.len().div_ceil(threads);
    let mut hashes = vec![0u64; pieces.len()];
    std::thread::scope(|scope| {
        for (out, group) in hashes.chunks_mut(per).zip(pieces.chunks(per)) {
            scope.spawn(move || {
                for (h, piece) in out.iter_mut().zip(group) {
                    *h = lanes_hash(piece);
                }
            });
        }
    });
    hashes.iter().fold(bytes.len() as u64, |acc, &h| (acc ^ h).rotate_left(23).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn lanes_hash(bytes: &[u8]) -> u64 {
    const K: u64 = 0xbf58_476d_1ce4_e5b9;
    let mut h = [0x9e37_79b9_7f4a_7c15u64 ^ bytes.len() as u64, 0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b, 0x3c6e_f372_fe94_f82b];
    let mut blocks = bytes.chunks_exact(32);
    for c in &mut blocks {
        for (lane, h) in h.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[lane * 8..lane * 8 + 8].try_into().unwrap());
            *h = (*h ^ w).rotate_left(29).wrapping_mul(K);
        }
    }
    let mut out = h[0] ^ h[1].rotate_left(16) ^ h[2].rotate_left(32) ^ h[3].rotate_left(48);
    for &b in blocks.remainder() {
        out = (out ^ u64::from(b)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    out.wrapping_mul(K) ^ (out >> 31)
}

// Compare only an already layout-checked shadow. A first take records the
// full guest hash for the next recheck. Never treat two absent hashes as a hit.
fn detile_check<T: Clone>(bytes: &[u8], known: Option<&(T, Option<u64>)>) -> (u64, Option<T>) {
    let hash = fast_hash(bytes);
    let hit = known.filter(|(_, h)| *h == Some(hash)).map(|(image, _)| image.clone());
    (hash, hit)
}

#[cfg(test)]
mod hash_tests {
    use super::fast_hash;

    #[test]
    fn periodic_detile_check_uses_only_a_matching_full_hash() {
        let mut guest = [3u8; 4097];
        let (hash, first) = super::detile_check::<u32>(&guest, None);
        assert_eq!(first, None);
        assert_eq!(super::detile_check(&guest, Some(&(7, None))).1, None);
        let cached = (7, Some(hash));
        assert_eq!(super::detile_check(&guest, Some(&cached)).1, Some(7));
        guest[4096] ^= 1;
        let (new, hit) = super::detile_check(&guest, Some(&cached));
        assert_eq!(hit, None);
        assert_ne!(new, hash);
        assert_eq!(super::detile_check(&guest, Some(&(8, Some(new)))).1, Some(8));
    }

    #[test]
    fn hash_sees_one_changed_byte_anywhere() {
        for len in [0usize, 7, 32, 100, 4 << 20, (9 << 20) + 13] {
            let mut bytes: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
            let h = fast_hash(&bytes);
            assert_eq!(h, fast_hash(&bytes));
            for at in [0, len / 2, len.saturating_sub(1)] {
                if len == 0 { continue }
                bytes[at] ^= 1;
                assert_ne!(h, fast_hash(&bytes), "len {len} at {at}");
                bytes[at] ^= 1;
            }
        }
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;

    #[test]
    fn movie_store_and_sample_share_bytes_with_distinct_typed_views() {
        let planes = [
            ([0x046f_e000, 0xc010_0000, 0x021b_c3bf, 0x9050_0204, 0, 0x0070_0000, 0, 0], 1, 5),
            ([0x0470_5f80, 0xc0e0_0000, 0x010d_c1df, 0x9050_022c, 0, 0x0070_0000, 0, 0], 14, 18),
        ];
        for (read, unorm, uint) in planes {
            let mut write = read;
            write[1] = (write[1] & !(0x1ff << 20)) | uint << 20;
            let key = storage_key(write);
            assert_eq!(key, storage_key(read));
            for (gfx, shift) in [(GfxLevel::Gfx11_5, 20), (GfxLevel::Gfx12, 17)] {
                let plan = LinearImagePlan::new(gfx, GuestTexture::decode(key), Some(GUEST_PIPES_LOG2)).unwrap();
                let descriptor = plan.descriptor(gfx, 0x200_0000, plan.size()).unwrap();
                let read_view = plane_view_format(gfx, descriptor, read);
                let write_view = plane_view_format(gfx, descriptor, write);
                assert_eq!(read_view[1] >> shift & 0xff, unorm);
                assert_eq!(write_view[1] >> shift & 0xff, uint);
                assert_eq!(read_view[1] ^ write_view[1], (unorm ^ uint) << shift);
                assert_eq!(read_view[2..], write_view[2..]);
            }
        }
    }
}

/// Byte ranges as sorted disjoint spans, at most `Spans::CAP` of them: past that the two
/// closest spans merge, so the set only grows (an absent byte stays a proof it was not added).
#[derive(Default)]
pub(crate) struct Spans(Vec<(u64, u64)>);

impl Spans {
    const CAP: usize = 4096;

    pub(crate) fn insert(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let v = &mut self.0;
        let i = v.partition_point(|s| s.1 < start);
        let mut j = i;
        let (mut s, mut e) = (start, end);
        while j < v.len() && v[j].0 <= end {
            s = s.min(v[j].0);
            e = e.max(v[j].1);
            j += 1;
        }
        v.splice(i..j, [(s, e)]);
        while v.len() > Self::CAP {
            let k = (0..v.len() - 1).min_by_key(|&k| v[k + 1].0 - v[k].1).unwrap();
            v[k].1 = v[k + 1].1;
            v.remove(k + 1);
        }
    }

    pub(crate) fn overlaps(&self, start: u64, end: u64) -> bool {
        let i = self.0.partition_point(|s| s.1 <= start);
        self.0.get(i).is_some_and(|s| s.0 < end)
    }
}

/// The keys of `ranges` that overlap `[start, end)`.
/// The guest ranges of the written shadows a node added to `PENDING` from `from`.
fn node_written_ranges(from: usize) -> Vec<std::ops::Range<u64>> {
    PENDING.with(|p| p.borrow().get(from..).unwrap_or(&[]).iter().filter_map(|k| match k {
        Keep::Image(image, true) => Some(image.guest_range()),
        _ => None,
    }).collect())
}

/// A node was refused after it added keeps from `from`: their images stay alive until the list
/// retires, but none of them is a writer (CODEX 07:33: a refused node never becomes the
/// latest writer of a surface).
/// A draw renders a private colour target standing for the guest range `span` (its Access
/// write, for ordering). The guest's bytes there are not written: the span is no raw write
/// (MAIN 07:51: the movie's 2D views wrote back a shadow every flip for it, 6.4 ms).
pub(super) fn private_colour_span(span: (u64, u64)) {
    NODE_PRIVATE.with(|n| n.borrow_mut().push(span));
}

/// `writes` without the accepted private colour spans of this list (`private`), one for one.
fn raw_writes(writes: &[(u64, u64)], private: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut private = private.to_vec();
    writes.iter().copied().filter(|w| match private.iter().position(|p| p == w) {
        Some(i) => { private.swap_remove(i); false }
        None => true,
    }).collect()
}

impl NativeBackend {
    /// The known writes of a list with its accepted private colour spans taken out.
    pub(super) fn list_raw_writes(writes: &[(u64, u64)]) -> Vec<(u64, u64)> {
        if crate::watchdog::diag_off("private-colour-not-raw") {
            return writes.to_vec();
        }
        LIST_PRIVATE.with(|l| raw_writes(writes, &l.borrow()))
    }
}

/// A list starts: no private colour spans yet.
pub(super) fn start_list_private() {
    NODE_PRIVATE.with(|n| n.borrow_mut().clear());
    LIST_PRIVATE.with(|l| l.borrow_mut().clear());
}

fn commit_node_private() {
    let spans = NODE_PRIVATE.with(|n| std::mem::take(&mut *n.borrow_mut()));
    LIST_PRIVATE.with(|l| l.borrow_mut().extend(spans));
}

pub(super) fn refuse_node_writes(from: usize) {
    NODE_PRIVATE.with(|n| n.borrow_mut().clear());
    super::draw::refuse_node_rendered();
    super::depth::refuse_node_depth();
    PENDING.with(|p| demote_writers(p.borrow_mut().iter_mut().map(|k| match k {
        Keep::Image(_, written) => Some(written),
        Keep::Table(_) => None,
    }), from));
}

/// Clears the writer flag of every keep from `from` on (refused, still kept alive).
fn demote_writers<'a>(flags: impl Iterator<Item = Option<&'a mut bool>>, from: usize) {
    for flag in flags.skip(from).flatten() {
        *flag = false;
    }
}

/// Which lists of `queues` (in submission order) retire now: on each queue, those before its
/// first one not `done` (asked once each, in order); never a later one past an unfinished one.
fn retire_in_queue_order<Q: PartialEq + Copy>(queues: &[Q], mut done: impl FnMut(usize) -> bool) -> Vec<bool> {
    let mut blocked: Vec<Q> = Vec::new();
    queues.iter().enumerate().map(|(i, q)| {
        if blocked.contains(q) {
            return false;
        }
        let finished = done(i);
        if !finished {
            blocked.push(*q);
        }
        finished
    }).collect()
}

/// The newest tier with a writer decides: this list's (`pending`), then running lists (last
/// is newest), then the dirty shadow. Within a list, its last writer (program order).
/// Running lists are ordered only on one queue (MEM 07:20): different writers in lists of
/// different queues are ambiguous too.
fn latest_writer<T, Q: PartialEq>(pending: Vec<Vec<Arc<T>>>, retiring: Vec<(Q, Vec<Arc<T>>)>, dirty: Option<Arc<T>>) -> Option<Arc<T>> {
    // (Different writers within one list have no proved order between them (descriptor
    // order is not program order, MEM 07:44; barriers between nodes not proved kept, R2
    // 07:45): ambiguous.)
    let one = |images: Vec<Arc<T>>| -> Option<Option<Arc<T>>> {
        let mut images = images.into_iter();
        let first = images.next()?;
        Some(images.all(|i| Arc::ptr_eq(&i, &first)).then_some(first))
    };
    if let Some(found) = pending.into_iter().rev().find_map(one) {
        return found;
    }
    let lists: Vec<(Q, Vec<Arc<T>>)> = retiring.into_iter().filter(|(_, images)| !images.is_empty()).collect();
    if let Some((queue, newest)) = lists.last() {
        let found = one(newest.clone())??;
        let ordered = lists.iter().all(|(q, images)| q == queue || images.iter().all(|i| Arc::ptr_eq(i, &found)));
        return ordered.then_some(found);
    }
    dirty
}

pub(crate) fn overlapping(ranges: impl Iterator<Item = (u64, std::ops::Range<u64>)>, start: u64, end: u64) -> Vec<u64> {
    ranges.filter(|(_, r)| r.start < end && start < r.end).map(|(k, _)| k).collect()
}

/// What this backend last saw in (or wrote to) the guest pages under written shadows: a hash per
/// whole 4 KiB page. A page that no longer matches was written by the guest's CPU since, whose
/// bytes are newer than the shadow's: the guest frees a surface and its allocator reuses the
/// memory without telling the GPU, and a later write-back must not land there.
#[derive(Default)]
pub(super) struct SeenPages(HashMap<u64, u64>);

const SEEN_PAGE: usize = 4096;

/// The whole pages of `[start, start + len)`: guest address and offset.
fn whole_pages(start: u64, len: usize) -> impl Iterator<Item = (u64, usize)> {
    let first = (start.next_multiple_of(SEEN_PAGE as u64) - start) as usize;
    (first..len).step_by(SEEN_PAGE).filter(move |at| at + SEEN_PAGE <= len).map(move |at| (start + at as u64, at))
}

impl SeenPages {
    fn record(&mut self, start: u64, bytes: &[u8]) {
        for (va, at) in whole_pages(start, bytes.len()) {
            self.0.insert(va, lanes_hash(&bytes[at..at + SEEN_PAGE]));
        }
    }

    /// Copies `new` over `guest` (at guest address `start`) except the bytes `keep` and the
    /// pages the CPU has written since they were last seen. Returns the pages it left.
    /// (Edges that are not whole pages, and pages never seen, are copied. Each page is checked
    /// right before its copy, and a page left alone is never written, not even with its own
    /// bytes: the CPU may be writing it now.)
    fn write_back(&mut self, start: u64, guest: &mut [u8], new: &[u8], keep: std::ops::Range<usize>) -> Vec<u64> {
        assert_eq!(guest.len(), new.len());
        let mut left = Vec::new();
        let copy = |guest: &mut [u8], a: usize, b: usize| {
            for (a, b) in [(a, b.min(keep.start)), (a.max(keep.end), b)] {
                if a < b {
                    guest[a..b].copy_from_slice(&new[a..b]);
                }
            }
        };
        let mut done = 0;
        for (va, at) in whole_pages(start, guest.len()) {
            let end = at + SEEN_PAGE;
            if done < at {
                copy(guest, done, at);
            }
            done = end;
            // (Pages the host wrote part of differ for that reason: `keep` covers those bytes.)
            let kept = keep.start < end && at < keep.end;
            if !kept && self.0.get(&va).is_some_and(|&seen| seen != lanes_hash(&guest[at..end])) {
                left.push(va);
                continue;
            }
            copy(guest, at, end);
            self.0.insert(va, lanes_hash(&guest[at..end]));
        }
        if done < guest.len() {
            copy(guest, done, guest.len());
        }
        left
    }
}

// An accepted private submit either completes or stops in wait_private.
// A refused one left the guest untouched and can use the normal CPU path.
fn completed_retile<T>(attempt: Option<Result<T, String>>) -> Option<T> {
    match attempt? {
        Ok(published) => Some(published),
        Err(e) => {
            eprintln!("native retile refused, falling back: {e}");
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Publication { Cpu, Front, Reads, Writes, Refresh, Retry }

impl Publication {
    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "retile: guest CPU",
            Self::Front => "retile: front end",
            Self::Reads => "retile: submit reads",
            Self::Writes => "retile: raw writes",
            Self::Refresh => "retile: refresh shadow",
            Self::Retry => "retile: compute retry",
        }
    }
}

// Keep a single timeline span. The breakdown partitions the existing
// aggregate in the same locked snapshot, including across flip boundaries.
fn count_retile(times: &mut super::Timings, reason: &'static str, elapsed: std::time::Duration) {
    for key in ["shadow: GPU retile", reason] {
        let entry = times.entry(key).or_default();
        entry.0 += 1;
        entry.1 += elapsed;
    }
}

#[test]
fn gpu_retile_reasons_partition_the_existing_total() {
    use std::time::Duration;
    use Publication::*;
    let mut times = super::Timings::new();
    for (i, reason) in [Cpu, Front, Reads, Writes, Refresh, Retry, Reads].into_iter().enumerate() {
        count_retile(&mut times, reason.label(), Duration::from_micros(i as u64 + 1));
    }
    assert_eq!(times.len(), 7);
    assert_eq!(times["retile: submit reads"], (2, Duration::from_micros(10)));
    assert_eq!(times["retile: raw writes"], (1, Duration::from_micros(4)));
    assert_eq!(times["shadow: GPU retile"], (7, Duration::from_micros(28)));
}

// Publish the new equation before allowing in-place readers again. An
// absent mapping or failed CPU conversion still belongs to the shadow.
/// `owned`: another writer still holds exactly `range`, which stays shadowed.
fn publish_layout(range: std::ops::Range<u64>, published: bool, mode: Option<u32>, owned: bool) -> bool {
    if !published { return false; }
    reenc::unmark_host_tiled(range.start, range.end - range.start);
    if let Some(sw) = mode {
        reenc::mark_host_tiled(range.start, sw);
    }
    if !owned {
        reenc::unmark_shadowed(range.start, range.end);
    }
    true
}

#[cfg(test)]
mod spans_tests {
    use super::{SeenPages, Spans, completed_retile, publish_layout, reenc};

    /// MEM/R2 07:16: the shadow a colour target renders into is the surface's latest writer,
    /// never any image at its base; two writers in the newest tier refuse.
    /// CODEX 07:23: tickets 10 and 11 of one queue; 10 is not done when asked, then both
    /// finish before 11 is asked. 11 must not retire ahead of 10 (its writer would turn dirty
    /// while the older one is still a running list); another queue is not held back.
    /// CODEX 07:33: A was committed by an earlier node; node B then adds its own writer of
    /// the same surface and is refused (a later texture over budget, or the VM guard after
    /// its table). A stays the latest writer; B's image stays alive but writes nothing.
    #[test]
    fn a_refused_node_never_becomes_the_latest_writer() {
        use std::sync::Arc;
        let (a, b) = (Arc::new('A'), Arc::new('B'));
        let mut pending = vec![(a.clone(), true), (b.clone(), true)];
        let node_b = 1;
        super::demote_writers(pending.iter_mut().map(|(_, w)| Some(w)), node_b);
        assert_eq!(pending.len(), 2, "B is still kept alive");
        let writers: Vec<_> = pending.iter().filter(|(_, w)| *w).map(|(i, _)| i.clone()).collect();
        assert!(Arc::ptr_eq(&super::latest_writer::<_, u8>(vec![writers], vec![], None).unwrap(), &a));
        // An accepted B beside A in one list: ambiguous, so no shadow is taken.
        assert!(super::latest_writer::<_, u8>(vec![vec![a.clone(), b.clone()]], vec![], None).is_none());
    }

    /// MAIN 07:51: a private colour target's span is ordered (Access) but no raw write of the
    /// guest's bytes, one for one: a real write of the same span still counts, and a refused
    /// draw's span never takes a real write out.
    #[test]
    fn a_private_colour_span_is_no_raw_write() {
        let (cb, other) = ((0x3815_0000_0u64, 0x10_0000u64), (0x3b36_0000_0u64, 0x1000u64));
        assert_eq!(super::raw_writes(&[cb, other], &[cb]), vec![other]);
        assert_eq!(super::raw_writes(&[cb, other, cb], &[cb]), vec![other, cb], "a real write of the same span stays");
        // CODEX 07:54: the submit filters the shader writes only, then appends CP writes, so a
        // CP fill of the same span is never taken out.
        let mut known = super::raw_writes(&[cb], &[cb]);
        known.push(cb); // a CP fill
        assert_eq!(known, vec![cb]);
        super::start_list_private();
        super::private_colour_span(cb);
        super::refuse_node_writes(usize::MAX);
        super::private_colour_span(other);
        super::commit_node_private();
        assert_eq!(super::LIST_PRIVATE.with(|l| l.borrow().clone()), vec![other], "only the accepted node's span");
        super::start_list_private();
        assert!(super::LIST_PRIVATE.with(|l| l.borrow().is_empty()));
    }

    #[test]
    fn a_queue_retires_its_lists_in_order() {
        let mut asked = Vec::new();
        let mut finished = [false, false, true];
        let retire = super::retire_in_queue_order(&[0u8, 0, 1], |i| {
            asked.push(i);
            let r = finished[i];
            finished = [true; 3]; // 10 and 11 finish right after the first ask
            r
        });
        assert_eq!(retire, vec![false, false, true]);
        assert_eq!(asked, vec![0, 2], "11 is not asked past an unfinished 10");
        assert_eq!(super::retire_in_queue_order(&[0u8, 0, 0], |_| true), vec![true; 3]);
        assert_eq!(super::retire_in_queue_order(&[0u8, 1, 0], |i| i != 1), vec![true, false, true]);
    }

    #[test]
    fn a_colour_target_takes_the_latest_writer_or_none() {
        use std::sync::Arc;
        let (a, b, c) = (Arc::new(1), Arc::new(2), Arc::new(3));
        assert!(super::latest_writer::<i32, u8>(vec![], vec![], None).is_none(), "no fallback");
        assert!(Arc::ptr_eq(&super::latest_writer::<_, u8>(vec![], vec![], Some(c.clone())).unwrap(), &c));
        assert!(Arc::ptr_eq(&super::latest_writer(vec![], vec![(0u8, vec![a.clone()]), (0, vec![b.clone()])], Some(c.clone())).unwrap(), &b));
        assert!(Arc::ptr_eq(&super::latest_writer(vec![vec![a.clone(), a.clone()]], vec![(0u8, vec![b.clone()])], Some(c.clone())).unwrap(), &a));
        // Two writers in this list: ambiguous (MEM 07:44, R2 07:45).
        assert!(super::latest_writer::<_, u8>(vec![vec![a.clone(), b.clone()]], vec![], Some(c.clone())).is_none(), "one list, two writers");
        assert!(super::latest_writer(vec![], vec![(0u8, vec![b.clone()]), (0, vec![a.clone(), c.clone()])], Some(c.clone())).is_none(), "a running list has no node order");
        // MEM 07:20: lists on different queues are not ordered by their order here.
        assert!(super::latest_writer(vec![], vec![(0u8, vec![a.clone()]), (1, vec![b.clone()])], None).is_none(), "two queues");
        assert!(Arc::ptr_eq(&super::latest_writer(vec![], vec![(0u8, vec![b.clone()]), (1, vec![b.clone()])], None).unwrap(), &b), "one writer");
    }

    /// E-retire (MEM 07:44/07:47): B displaced A at the same [base, end); A's write-back
    /// publishes, but B still owns the range: it is never unmarked, not even for a moment.
    #[test]
    fn publishing_a_displaced_writer_keeps_the_new_one_shadowed() {
        let (base, end) = (0x7123_0abc_0000u64, 0x7123_0abc_4000u64);
        reenc::mark_shadowed(base, end); // A, then B over the same range
        assert!(publish_layout(base..end, true, None, true));
        assert!(reenc::shadowed(base), "B still owns the range");
        assert!(publish_layout(base..end, true, None, false));
        assert!(!reenc::shadowed(base), "B's own publication unmarks it");
    }

    #[test]
    fn rejected_retile_uses_cpu_before_publishing_written_layout() {
        let base = 0x7000_0020_0000;
        let end = base + 4096;
        reenc::mark_shadowed(base, end);
        reenc::mark_host_tiled(base, 16);
        let mut guest = [0; 4];
        let published = completed_retile(Some(Err("refused".into()))).or_else(|| {
            assert!(reenc::shadowed(base) && reenc::host_tiled(base, 16));
            assert!(!reenc::host_tiled(base, 27));
            guest.copy_from_slice(&[1, 2, 3, 4]);
            Some(())
        });
        assert!(publish_layout(base..end, published.is_some(), Some(27), false));
        assert_eq!(guest, [1, 2, 3, 4]);
        assert!(!reenc::shadowed(base) && !reenc::host_tiled(base, 16));
        assert!(reenc::host_tiled(base, 27));
        reenc::unmark_host_tiled(base, 4096);
    }

    #[test]
    fn identical_image_encodes_on_first_publication_after_four_failed_write_backs() {
        use super::super::{Retries, RetryKey};
        use rdna::reenc::{ComputeLaunch, ComputePlan, DescriptorSnapshots, Descriptors, NativeGfx};
        let words = [0xf080_0f08, 0x0040_0514, 0xbf81_0000];
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c00c7, rsrc2: 24, wave: 64, host: NativeGfx::Gfx11 };
        let plan = ComputePlan::new(&words, launch).unwrap();
        let (image, sampler) = plan.resources().inst_res[&0];
        let mut images = vec![None; plan.resources().resources.len()];
        let mut samplers = vec![None; images.len()];
        let view = [0x4000, (56 << 20) | 0x70, 0, 9 << 28, 0, 0, 0, 0];
        let base = reenc::tsharp_base(&view);
        let end = base + 4096;
        images[image] = Some(view);
        samplers[sampler.unwrap()] = Some([0; 4]);
        let mut retries = Retries::default();
        let key = RetryKey(1, view.to_vec());
        reenc::mark_shadowed(base, end);
        for available in [false, false, false, false, true] {
            assert!(retries.worth_a_flush(&key));
            let published = publish_layout(base..end, available, None, false);
            let prepared = reenc::prepare(&plan, Descriptors::Guest(DescriptorSnapshots {
                images: &images, samplers: &samplers, ..Default::default()
            }));
            retries.note(key.clone(), published, prepared.is_ok(), plan.impossible_image_layout(&images));
            assert_eq!(prepared.is_ok(), available, "first publication must permit encoding: {:?}", prepared.as_ref().err().map(|e| &e.0));
        }
        assert!(!reenc::shadowed(base));
    }

    #[test]
    fn unmapped_shadow_keeps_ownership_and_guest_layout_until_retry() {
        let base = 0x7000_0030_0000;
        let end = base + 4096;
        reenc::mark_shadowed(base, end);
        reenc::mark_host_tiled(base, 16);
        assert!(!publish_layout(base..end, false, Some(27), false));
        assert!(reenc::shadowed(base) && reenc::host_tiled(base, 16));
        assert!(!reenc::host_tiled(base, 27));
        assert!(publish_layout(base..end, true, Some(27), false));
        assert!(!reenc::shadowed(base) && reenc::host_tiled(base, 27));
        reenc::unmark_host_tiled(base, 4096);
    }

    /// The rig's startup crash (R2): a surface freed by the guest, its memory reused by the
    /// guest's allocator, and the surface's shadow written back over a slab's free list.
    #[test]
    fn a_write_back_leaves_pages_the_cpu_wrote_since() {
        let start = 0x41a8_0000u64;
        let mut guest = vec![1u8; 4 * 4096];
        let mut seen = SeenPages::default();
        seen.record(start, &guest);
        // One pointer stored by the CPU in page 2.
        guest[2 * 4096 + 0xfe0..2 * 4096 + 0xfe8].copy_from_slice(&0x41a8_0000u64.to_le_bytes());
        let reused = guest[2 * 4096..3 * 4096].to_vec();
        assert_eq!(seen.write_back(start, &mut guest, &[5u8; 4 * 4096], 0..0).len(), 1);
        assert!(guest[..2 * 4096].iter().chain(&guest[3 * 4096..]).all(|&b| b == 5));
        assert_eq!(guest[2 * 4096..3 * 4096], reused[..]);
        // Our own write-back is not a CPU write: the next one lands on the other pages.
        assert_eq!(seen.write_back(start, &mut guest, &[6u8; 4 * 4096], 0..0).len(), 1);
        assert!(guest[..2 * 4096].iter().all(|&b| b == 6));
        // Once a new shadow is uploaded from them, the CPU's bytes are the seen ones.
        seen.record(start, &guest);
        assert_eq!(seen.write_back(start, &mut guest, &[7u8; 4 * 4096], 0..0).len(), 0);
        assert!(guest.iter().all(|&b| b == 7));
    }

    #[test]
    fn unaligned_surfaces_write_back_their_edges() {
        let start = 0x10_0100u64;
        let mut guest = vec![1u8; 3 * 4096];
        let mut seen = SeenPages::default();
        seen.record(start, &guest);
        assert_eq!(seen.write_back(start, &mut guest, &[5u8; 3 * 4096], 0..0).len(), 0);
        assert!(guest.iter().all(|&b| b == 5));
        // Smaller than a page.
        let mut small = vec![1u8; 256];
        assert_eq!(seen.write_back(start, &mut small, &[9u8; 256], 0..0).len(), 0);
        assert!(small.iter().all(|&b| b == 9));
    }

    #[test]
    fn spans_see_later_pages_and_stay_supersets_past_the_cap() {
        let mut s = Spans::default();
        s.insert(0x10_0000 + 5 * 4096, 0x10_0000 + 5 * 4096 + 8);
        // A metadata range starting pages earlier sees a write in a later page.
        assert!(s.overlaps(0x10_0000, 0x10_0000 + 64 * 4096));
        assert!(!s.overlaps(0x10_0000, 0x10_0000 + 5 * 4096));
        assert!(!s.overlaps(0x10_0000 + 5 * 4096 + 8, 0x20_0000));
        // Merging neighbours.
        s.insert(0x10_0000 + 5 * 4096 + 8, 0x10_0000 + 6 * 4096);
        assert_eq!(s.0.len(), 1);
        // Saturation: every inserted span is still covered.
        let mut s = Spans::default();
        let spans: Vec<(u64, u64)> = (0..3 * Spans::CAP as u64).map(|i| (i * 1000 + (i * 7919 % 300), i * 1000 + 400 + (i * 7919 % 300))).collect();
        for &(a, b) in &spans {
            s.insert(a, b);
        }
        assert!(s.0.len() <= Spans::CAP);
        for &(a, b) in &spans {
            assert!(s.overlaps(a, b) && s.overlaps(b - 1, b) && s.overlaps(a, a + 1));
        }
        assert!(s.0.windows(2).all(|w| w[0].1 < w[1].0));
    }

    #[test]
    fn a_read_takes_every_dirty_shadow_it_touches() {
        let dirty = [(0x1000u64, 0x1000..0x3000), (0x8000, 0x8000..0x9000), (0x3000, 0x3000..0x4000)];
        // A subrange inside one shadow, a range across two, a range touching none.
        assert_eq!(super::overlapping(dirty.iter().cloned(), 0x2000, 0x2004), vec![0x1000]);
        assert_eq!(super::overlapping(dirty.iter().cloned(), 0x2ffc, 0x3004), vec![0x1000, 0x3000]);
        assert!(super::overlapping(dirty.iter().cloned(), 0x4000, 0x8000).is_empty());
    }

    #[test]
    fn write_back_keeps_the_hosts_newer_bytes() {
        // Guest: the host just wrote bytes 4..8 (0xee). The shadow holds GPU-newer bytes (0x55)
        // for the whole range: after the write-back, the host's bytes stay and the rest is the
        // shadow's.
        let mut guest = vec![0u8; 16];
        guest[4..8].fill(0xee);
        SeenPages::default().write_back(0x1000, &mut guest, &[0x55; 16], 4..8);
        assert_eq!(&guest[..4], &[0x55; 4]);
        assert_eq!(&guest[4..8], &[0xee; 4]);
        assert_eq!(&guest[8..], &[0x55; 8]);
        // The same in whole pages: only the host's bytes stay.
        let mut guest = vec![0u8; 2 * 4096];
        let mut seen = SeenPages::default();
        seen.record(0x1000, &guest);
        guest[100..5000].fill(0xee);
        assert_eq!(seen.write_back(0x1000, &mut guest, &[0x55; 2 * 4096], 100..5000).len(), 0);
        assert!(guest[..100].iter().chain(&guest[5000..]).all(|&b| b == 0x55) && guest[100..5000].iter().all(|&b| b == 0xee));
    }
}

/// The shadow's identity: the guest view with its window fields cleared (mip window, base array
/// layer, MIN_LOD), so every view of one surface (a mip-chain pass's per-level views) shares
/// one shadow and its writes; `view_descriptor` puts the window back.
static LOG_VIEWS_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn dumped(address: u64) -> bool {
    dumped_addresses().contains(&address)
}

fn dumped_addresses() -> &'static [u64] {
    static AT: OnceLock<Vec<u64>> = OnceLock::new();
    AT.get_or_init(|| std::env::var("DS_NATIVE_DUMP_SHADOWS").map(|v| parse_addresses(&v)).unwrap_or_default())
}

fn parse_addresses(text: &str) -> Vec<u64> {
    text.split(',').filter_map(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()).collect()
}

/// A view whose base is the address, or in the 64 MiB before it (a mip or slice of it).
fn near_view(base: u64, address: u64) -> bool {
    base <= address && address - base < 64 << 20
}

#[test]
fn dumped_shadows_are_named_by_hex_addresses() {
    assert_eq!(parse_addresses("0x38d700000,381500000,x"), [0x38d700000, 0x381500000]);
    assert!(near_view(0x38d700000, 0x38d700000) && near_view(0x38d6f0000, 0x38d700000));
    assert!(!near_view(0x38d710000, 0x38d700000) && !near_view(0x380000000, 0x38d700000));
}

/// What the shadow cache holds, for the first budget refusal: totals, the bytes held by
/// entries that share a guest base with another (one surface under several keys: format,
/// swizzle or metadata words differ), and the ten largest (description) groups.
fn cache_inventory(entries: &[([u32; 8], u64, u64, String)]) -> Vec<String> {
    let total: u64 = entries.iter().map(|e| e.2).sum();
    let mut by_base: HashMap<u64, Vec<&([u32; 8], u64, u64, String)>> = HashMap::new();
    for e in entries {
        by_base.entry(e.1).or_default().push(e);
    }
    let (mut shared, mut extra) = (0usize, 0u64);
    let mut examples = Vec::new();
    let mut bases: Vec<_> = by_base.values().filter(|g| g.len() > 1).collect();
    bases.sort_by_key(|g| g[0].1);
    for group in bases {
        shared += group.len();
        let largest = group.iter().map(|e| e.2).max().unwrap_or(0);
        extra += group.iter().map(|e| e.2).sum::<u64>() - largest;
        if examples.len() < 4 {
            let differ: Vec<usize> = (0..8).filter(|&w| group[0].0[w] != group[1].0[w]).collect();
            examples.push(format!("base {:#x}: {} keys, words {differ:?} differ ({:08x?} / {:08x?})", group[0].1, group.len(), group[0].0, group[1].0));
        }
    }
    let mut groups: HashMap<&str, (usize, u64)> = HashMap::new();
    for e in entries {
        let g = groups.entry(e.3.as_str()).or_default();
        g.0 += 1;
        g.1 += e.2;
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by(|a, b| b.1.1.cmp(&a.1.1).then(a.0.cmp(b.0)));
    let mut out = vec![format!(
        "{} entries, {} MiB, {} distinct guest bases; {shared} entries share a base, {} MiB beyond the largest of each",
        entries.len(), total >> 20, by_base.len(), extra >> 20,
    )];
    out.extend(examples);
    out.extend(groups.iter().take(10).map(|(d, (n, b))| format!("{n} x {d}: {} MiB", b >> 20)));
    out
}

/// Refuse before reading when nothing cached could be reused and the pool would not fit it.
fn budget_preflight_refuses(reusable: bool, fits: impl FnOnce() -> bool) -> bool {
    !reusable && !fits()
}

fn storage_key(mut words: [u32; 8]) -> [u32; 8] {
    words[1] &= !(0xfff << 8);
    words[3] &= !0x000f_f000;
    words[4] &= !(0x1fff << 16);
    // R8 and RG8 movie planes use UINT stores and UNORM samples over the
    // same texels. Both interpretations use the same tiled guest bytes and
    // linear shadow bytes. The table restores the interpretation per view.
    let format = GuestTexture::decode(words).format();
    let storage_format = match format {
        5 => 1,
        18 => 14,
        _ => format,
    };
    words[1] = (words[1] & !(0x1ff << 20)) | u32::from(storage_format) << 20;
    words
}

fn plane_view_format(gfx: GfxLevel, mut descriptor: [u32; 8], words: [u32; 8]) -> [u32; 8] {
    use crate::program::graphics::HostImageFormat;
    let format = match GuestTexture::decode(words).format() {
        5 => HostImageFormat::R8Uint,
        18 => HostImageFormat::Rg8Uint,
        _ => return descriptor,
    };
    let shift = if gfx.is_gfx12() { 17 } else { 20 };
    descriptor[1] = (descriptor[1] & !(0xff << shift)) | (format as u32) << shift;
    descriptor
}

/// The shadow's gfx11 descriptor narrowed to the guest view `words` (as LinearImagePlan's own
/// view fields: mip window, array window, MIN_LOD).
fn view_descriptor(mut d: [u32; 8], words: &[u32; 8]) -> [u32; 8] {
    d[3] = (d[3] & !0x000f_f000) | (words[3] & 0x000f_f000);
    if matches!(d[3] >> 28, 11 | 13) {
        d[4] = words[4] & 0x1fff_1fff;
    }
    let min_lod = (words[1] >> 8) & 4095;
    d[5] = (d[5] & !(31 << 27)) | (min_lod & 31) << 27;
    d[6] = (d[6] & !0x3ff) | min_lod >> 5;
    d
}

/// A non-mipped 1×1 sampled view whose selectors use only the hardware zero and one values.
/// Its backing bytes are immaterial, even when its guest address aliases a full plane.
pub(super) fn gfx12_constant_texel(words: [u32; 8]) -> Option<u16> {
    let texture = GuestTexture::decode(words);
    let selectors = (words[3] & 0xfff) as u16;
    (texture.format() == 1 && texture.dimensions() == (1, 1)
        && words[3] >> 12 == 0x90500 && words[4] == 0 && words[5] == 0x0070_0000
        && words[6] == 0 && words[7] == 0
        && (0..4).all(|channel| (selectors >> (channel * 3)) & 7 <= 1)).then_some(selectors)
}

#[test]
fn gfx12_constant_texels_do_not_alias_the_movie_plane() {
    let constant = [0x0461_f0a0, 0x0010_0000, 0, 0x9050_0249, 0, 0x0070_0000, 0, 0];
    assert_eq!(gfx12_constant_texel(constant), Some(0x249));
    let mut zero = constant;
    zero[3] &= !0xfff;
    assert_eq!(gfx12_constant_texel(zero), Some(0));
    let mut reads_memory = constant;
    reads_memory[3] = 0x9050_0204;
    assert_eq!(gfx12_constant_texel(reads_memory), None);
    let mut full_plane = constant;
    full_plane[1] = 0xc010_0000;
    full_plane[2] = 0x021b_c3bf;
    assert_eq!(gfx12_constant_texel(full_plane), None);
}

fn program_shape(kind: ResKind, words: Option<&[u32]>) -> Vec<u32> {
    match (kind, words) {
        // V# base and size stay dynamic. Stride, format and type shape the code.
        (ResKind::Buffer | ResKind::ImageTable, Some(&[_, w1, _, w3])) => vec![w1 >> 16, w3],
        // A scalar s_load table uses a base pair, like GLOBAL. DispatchInputs
        // passes neither address to re-encoding. Keep the live pair in descriptors
        // for access tracking and distinguish an unresolved snapshot below.
        (ResKind::ImageTable, Some(&[_, _])) | (ResKind::Global, Some(_)) => vec![1],
        (_, d) => d.unwrap_or(&[]).to_vec(),
    }
}

#[test]
fn scalar_table_base_is_dynamic_but_descriptor_shape_still_matters() {
    let class = |d: &[u32]| program_shape(ResKind::ImageTable, Some(d));
    let first = class(&[0xc7525a70, 4]);
    assert_eq!(first, class(&[0xc7324590, 5]));
    assert_ne!(first, program_shape(ResKind::ImageTable, None));
    let buffer = class(&[1, 4, 128, 0x5204]);
    assert_ne!(first, buffer);
    assert_eq!(buffer, class(&[2, 5, 64, 0x5204]));
    assert_ne!(buffer, class(&[1, 0x10004, 128, 0x5204]));
    assert_ne!(buffer, class(&[1, 4, 128, 0x1204]));
    assert_eq!(program_shape(ResKind::Sampler, Some(&[1, 2, 3, 4])), vec![1, 2, 3, 4]);
}

fn hash_words<'a>(words: impl Iterator<Item = &'a [u32]>) -> u64 {
    let mut h = Fnv::new();
    for w in words {
        h.add(w);
        h.add(&[0xffff_ffff]);
    }
    h.0
}

impl NativeBackend {
    pub(super) fn table_fault_memory_status(&self, out: &mut String) {
        use std::fmt::Write;
        let Ok(state) = self.table.try_lock() else {
            out.push_str("native image shadow state unavailable: table lock busy\n");
            return;
        };
        let mut dirty: Vec<_> = state.dirty.values().map(|image| image.guest_range()).collect();
        dirty.sort_unstable_by_key(|range| range.start);
        let _ = writeln!(out, "native image shadow generation {}, {} dirty, {} lists retiring, {} writing back",
            state.generation, dirty.len(), state.retiring.len(), state.writing.len());
        for range in dirty.iter().take(256) {
            let _ = writeln!(out, "dirty guest {:#x}..{:#x}", range.start, range.end);
        }
        let mut seen = HashSet::new();
        for (ticket, keeps) in state.retiring.iter().rev() {
            for keep in keeps {
                if let Keep::Image(image, true) = keep {
                    let range = image.guest_range();
                    if seen.len() < 256 && seen.insert((range.start, range.end)) {
                        let _ = writeln!(out, "submitted guest {:#x}..{:#x}, queue {} ticket {}",
                            range.start, range.end, ticket.queue.0, ticket.seq);
                    }
                }
            }
        }
        for &(start, end, _) in state.writing.iter().take(256) {
            let _ = writeln!(out, "write-back guest {start:#x}..{end:#x}");
        }
    }

    /// A flip: release unused shadows once their users and dirty writes retire.
    ///
    /// Written shadows go back into the guest's bytes lazily (unless
    /// DS_NATIVE_SHADOW_WRITEBACK=1, every flip): when another view's shadow reads their range,
    /// and when they leave the cache. Until then the shadow is the surface's only current copy
    /// and every reader of that exact view uses it. (A guest CPU read in between sees old bytes.)
    pub(super) fn table_flip(&self) {
        static EVERY_FLIP: OnceLock<bool> = OnceLock::new();
        let every_flip = *EVERY_FLIP.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_WRITEBACK").as_deref() == Ok("1"));
        // (Registered as being written in the same lock: a reader of these bytes waits for them.)
        let flush = {
            let mut t = self.table.lock().unwrap();
            t.generation += 1;
            let generation = t.generation;
            t.uses.expire(generation);
            let images = if every_flip {
                std::mem::take(&mut t.dirty).into_values().collect()
            } else {
                // A replaced entry can still be dirty without being in
                // images. Count only the exact cached Arc and dirty owner.
                let mut leaving = Vec::new();
                for (image, ..) in t.images.values() {
                    let base = image.guest_range().start;
                    if t.uses.idle(image.host_va(), image, 2)
                        && t.dirty.get(&base).is_some_and(|d| Arc::ptr_eq(d, image))
                    {
                        leaving.push(base);
                    }
                }
                leaving.extend(t.dirty.iter().filter_map(|(&base, image)|
                    t.uses.idle(image.host_va(), image, 1).then_some(base)));
                leaving.into_iter().filter_map(|base| t.dirty.remove(&base)).collect()
            };
            Self::start_writing(&mut t, images)
        };
        // (Every flip: the eager mode is for the guest's CPU.)
        FOR_CPU.with(|f| f.set(every_flip));
        self.finish_writing(flush, if every_flip { "retile: flip" } else { "retile: eviction" });
        FOR_CPU.with(|f| f.set(false));
        let mut t = self.table.lock().unwrap();
        // Recheck after the unlocked publication: another list could
        // have acquired or submitted an image in the meantime.
        let TableState { images, watches, uses, pool, room, generation, .. } = &mut *t;
        let (used, cap) = pool.as_ref().map_or((0, 0), |p| p.texture_room());
        let (age, mut want) = room.sweep(used, cap);
        let mut released = Vec::new();
        let mut idle = Vec::new();
        images.retain(|key, (image, ..)| {
            let va = image.host_va();
            if !uses.idle(va, image, 1) { return true; }
            // Retain clean inputs only. Outputs still follow publication
            // above; even a failed write-back has its own Arc.
            if image.vram_extent().is_some() && !image.pages_seen() && let Some(&last) = uses.last.get(&va) {
                if want != 0 && generation.saturating_sub(last) >= age {
                    idle.push((last, *key, image.allocation_size()));
                }
                return true;
            }
            uses.last.remove(&va);
            want = want.saturating_sub(image.allocation_size());
            released.push(image.clone());
            false
        });
        for key in victims(idle, want) {
            if let Some((image, ..)) = images.remove(&key) {
                uses.last.remove(&image.host_va());
                released.push(image);
            }
        }
        watches.retain(|key, _| images.contains_key(key));
        let bytes: u64 = released.iter().map(|image| image.allocation_size()).sum();
        let count = released.len();
        if t.tables.len() > 4096 {
            t.tables.clear();
        }
        drop(t);
        // BO destruction can enter the kernel. Do it outside the table lock.
        if count != 0 {
            let start = Instant::now();
            drop(released);
            super::time("shadow: idle eviction", start.elapsed());
            if std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
                eprintln!("native idle eviction: {count} images, {bytes} bytes");
            }
        }
    }

    /// Dispatch `index` through the host image table, or why it cannot, with what it reads and
    /// writes in guest memory (written images count as their guest ranges: a shadow goes back).
    /// `table_dispatch_attempt`; a refused attempt's shadows are no writers (MEM 07:41: an
    /// in-place fallback may still succeed in the same node).
    pub(super) fn table_dispatch(&self, list: &WorkList, index: usize, before: &Option<Vec<(u64, u64)>>, inputs: Option<DispatchInputs>) -> Result<(Item, super::Access, Option<Vec<(u64, u64)>>), String> {
        let kept = PENDING.with(|p| p.borrow().len());
        let result = self.table_dispatch_attempt(list, index, before, inputs);
        if result.is_err() {
            refuse_node_writes(kept);
        }
        result
    }

    fn table_dispatch_attempt(&self, list: &WorkList, index: usize, before: &Option<Vec<(u64, u64)>>, inputs: Option<DispatchInputs>) -> Result<(Item, super::Access, Option<Vec<(u64, u64)>>), String> {
        if crate::watchdog::diag_off("cs-table") {
            return Err("refused by DS_NATIVE_DIAG_OFF".into());
        }
        let work = &list.work()[index];
        let (groups, initiator, args) = match work.node.op {
            Op::Dispatch(GuestDispatch::Direct { groups, initiator }) => (groups, initiator, None),
            Op::Dispatch(GuestDispatch::Indirect { arguments, initiator }) => ([0; 3], initiator, Some(indirect_args(list, work.state, arguments))),
            _ => return Err("not a dispatch".into()),
        };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        let (rsrc1, rsrc2) = (r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
        if rsrc2 & 1 != 0 {
            return Err("image-table program uses scratch".into());
        }
        let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
        let user: Vec<u32> = (0..((rsrc2 >> 1) & 31) as usize).map(|i| r(sh::USER_DATA_0 + i)).collect();
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave, host };
        let t0 = std::time::Instant::now();
        let reused = inputs.is_some();
        let DispatchInputs { info, descriptors, buffers, samplers, images } =
            DispatchInputs::for_table(inputs, &self.code, self.host.as_ref(), launch, &user)?;
        super::time(if reused { "table: reused snapshot" } else { "table: descriptors" }, t0.elapsed());
        let plan = info.plan.as_ref().map_err(Clone::clone)?;
        let resources = &plan.resources().resources;
        let is_image: Vec<bool> = resources.iter().map(|res| res.kind == ResKind::Image).collect();
        let written: Vec<bool> = resources.iter().map(|res| res.kind == ResKind::Image && res.written).collect();
        static TRACE_MOVIE: OnceLock<bool> = OnceLock::new();
        if *TRACE_MOVIE.get_or_init(|| std::env::var("DS_NATIVE_BINK_TRACE").as_deref() == Ok("1"))
            && images.iter().zip(&written).any(|(words, &write)| {
                write && words.is_some_and(|words| {
                    let tex = GuestTexture::decode(words);
                    matches!(tex.format(), 5 | 18) && (words[3] >> 20) & 31 == 5 && tex.dimensions().0 >= 1280
                })
            })
        {
            static SEEN: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);
            let mut seen = SEEN.lock().unwrap();
            let seen = seen.get_or_insert_with(Default::default);
            let packet = work.node.source.address;
            if seen.len() < 128 && seen.insert((code_base, packet)) {
                eprintln!("native movie plane producer: packet {packet:#x} CS {code_base:#x} wave {wave} groups {groups:?} indirect {args:x?} descriptors {descriptors:08x?} image writes {written:?}");
            }
        }
        // The program depends on the non-image descriptors (V# and S# conversion).
        // (Not a V#'s base or size, which the shim leaves dynamic: its format, type and stride.)
        let shape: Vec<Vec<u32>> = resources.iter().zip(&descriptors).filter(|(res, _)| res.kind != ResKind::Image)
            .map(|(res, d)| program_shape(res.kind, d.as_deref())).collect();
        let class = hash_words(shape.iter().map(Vec::as_slice));
        let cached = self.table.lock().unwrap().programs.get(&(info.id, class)).cloned();
        super::time(if cached.is_some() { "table: program hit" } else { "table: program miss" }, std::time::Duration::ZERO);
        if cached.is_none() && std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                eprintln!("native table program miss: code {code_base:#x} id {:#x} class {class:#x} shape {shape:x?}", info.id);
            }
        }
        let program = match cached {
            Some(p) => p?,
            None => {
                let snapshot = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
                // (Which non-image words make a known program miss again: for the class key.)
                {
                    static SEEN: Mutex<Option<HashMap<u64, (Vec<Vec<u32>>, u32)>>> = Mutex::new(None);
                    let mut seen = SEEN.lock().unwrap();
                    let seen = seen.get_or_insert_with(Default::default);
                    match seen.get_mut(&info.id) {
                        Some((old, n)) if *n < 6 => {
                            *n += 1;
                            let diff: Vec<String> = old.iter().zip(&shape).enumerate().filter(|(_, (a, b))| a != b)
                                .map(|(i, (a, b))| format!("non-image res {i}: {a:08x?} -> {b:08x?}")).collect();
                            eprintln!("native table program miss again: plan {} {}", info.id, diff.join("; "));
                            *old = shape.clone();
                        }
                        Some(_) => {}
                        None => { seen.insert(info.id, (shape.clone(), 0)); }
                    }
                }
                let t_miss = Instant::now();
                // Prepared ahead from an earlier run's journal (B4), else here and journaled.
                let made = match super::table_recipes::take(&info.words, launch, class) {
                    Some(Ok(prepared)) => {
                        super::time("table: program ahead", std::time::Duration::ZERO);
                        self.finish_host_compute_program(&info.words, launch, resources.iter().map(|res| res.kind), prepared)
                    }
                    _ => {
                        let made = self.prepare_host_compute_program(&info.words, launch, snapshot,
                            reenc::ComputeHostImageTableProof { resources: &is_image, writable_resources: &written });
                        if made.is_ok() {
                            use super::table_recipes::{Recipe, Snapshot};
                            let resources = (0..resources.len()).map(|i| (is_image[i], written[i], match (buffers[i], samplers[i], images[i]) {
                                (Some(b), _, _) => Snapshot::Buffer(b),
                                (_, Some(s), _) => Snapshot::Sampler(s),
                                (_, _, Some(t)) => Snapshot::Image(t),
                                _ => Snapshot::None,
                            })).collect();
                            super::table_recipes::record(&Recipe {
                                words_hash: super::table_recipes::words_hash(&info.words),
                                code_base: launch.code_base, rsrc1: launch.rsrc1, rsrc2: launch.rsrc2, wave: launch.wave,
                                gfx12: launch.host == NativeGfx::Gfx12, class, resources,
                            });
                        }
                        made
                    }
                }.map(Arc::new);
                super::time(if made.is_ok() { "table: program miss" } else { "table: program miss (refused)" }, t_miss.elapsed());
                self.table.lock().unwrap().programs.insert((info.id, class), made.clone());
                made?
            }
        };
        super::time("table: program", t0.elapsed());
        let views: Vec<(usize, [u32; 8], bool)> = program.image_slots().iter()
            .map(|&slot| Ok((slot, images[slot].ok_or("image-table T# has no snapshot")?, written[slot])))
            .collect::<Result<_, String>>()?;
        let t0 = std::time::Instant::now();
        let kept = PENDING.with(|p| p.borrow().len());
        let table = self.build_texture_table(&views, program.table_slots(), None, ImageUse::ComputeInput);
        super::time(if table.is_ok() { "table_for" } else { "table_for refused" }, t0.elapsed());
        let (va, slots) = table?;
        self.log_dumped_views(work.node.source.address, code_base, &views);
        let mut d = Dispatch {
            code_va: code_base,
            rsrc1,
            rsrc2,
            rsrc3: 0,
            threads: [r(sh::NUM_THREAD_X), r(sh::NUM_THREAD_X + 1), r(sh::NUM_THREAD_X + 2)],
            groups,
            tmpring: 0,
            user,
            initiator,
        };
        let t_tail = std::time::Instant::now();
        program.bind_table(&mut d, va, slots)?;
        super::note_host_code(d.code_va, code_base, "table");
        self.table.lock().unwrap().stats[0] += 1;
        let mut access = super::access(resources, &descriptors, &info.bounded_buffers);
        // For later command reads. A written shadow counts as its guest range: those bytes change
        // once it goes back. (Off GFX12 a written view may be bound in place instead: unknown.)
        let shadows = (self.gfx.is_gfx12() && !resources.iter().zip(&written).any(|(res, &w)| res.kind == ResKind::Image && res.atomic && !w))
            .then(|| PENDING.with(|p| p.borrow()[kept..].iter().filter_map(|k| match k {
                Keep::Image(image, true) => Some((image.guest_range().start, image.guest_range().end - image.guest_range().start)),
                _ => None,
            }).collect()));
        let writes = super::launch_writes(resources, info.stray_writes, &info.bounded_buffers, &info.indexed_buffers, &d.user, code_base, shadows,
            &mut |va| self.settled_word(va, before));
        if let Some(args) = args {
            access.add(&super::Access { reads: Some(vec![(args, 12)]), writes: Some(Vec::new()) });
        }
        // (MAIN 06:31: ~80 us of each image-table dispatch had no timer: binding, access, writes.)
        super::time("table: bind, access and writes", t_tail.elapsed());
        Ok((match args {
            None => Item::Dispatch(d),
            Some(args) => Item::DispatchIndirect { d, args },
        }, access, writes))
    }

    /// `DS_NATIVE_DUMP_SHADOWS=ADDR[,ADDR...]` (hex; with `DS_NATIVE_DUMP_TARGETS`, at its flips):
    /// every shadow over one of those guest addresses, as DIR/FLIP-shadow-NAME-STATE-gFLIP.raw
    /// (`NativeImage::dump`; the state: dirty = newer than guest memory, and the flip it was last
    /// checked in). The image-table dispatches of the next flip that view one are printed.
    pub(super) fn dump_shadows(&self, flip: u64, dir: &std::path::Path) {
        let at = dumped_addresses();
        if at.is_empty() {
            return;
        }
        let mut found: Vec<(Arc<NativeImage>, bool, u64)> = Vec::new();
        {
            let t = self.table.lock().unwrap();
            let wanted = |image: &Arc<NativeImage>| at.iter().any(|a| image.guest_range().contains(a));
            for image in t.dirty.values().filter(|i| wanted(i)) {
                found.push((image.clone(), true, 0));
            }
            for (image, _, seen) in t.images.values().filter(|(i, ..)| wanted(i)) {
                match found.iter_mut().find(|(f, ..)| Arc::ptr_eq(f, image)) {
                    Some(f) => f.2 = *seen,
                    None => found.push((image.clone(), false, *seen)),
                }
            }
        }
        for (image, dirty, seen) in found {
            let (name, bytes) = image.dump();
            let name = format!("{flip}-shadow-{name}-{}-g{seen}.raw", if dirty { "dirty" } else { "clean" });
            if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(dir.join(&name), bytes)) {
                eprintln!("native shadow dump {name}: {e}");
            }
        }
        LOG_VIEWS_AT.store(flip, Ordering::Relaxed);
    }

    /// Whether this is the flip after a dump, whose work on the dumped addresses is printed.
    pub(super) fn logging_dumped(&self) -> bool {
        let at = LOG_VIEWS_AT.load(Ordering::Relaxed);
        at != 0 && self.skipped.flips.load(Ordering::Relaxed) == at
    }

    pub(super) fn log_dumped_fill(&self, packet: u64, item: &Item) {
        if let Item::DmaFill { dst, bytes, value } = item
            && self.logging_dumped()
            && dumped_addresses().iter().any(|&a| near_view(*dst, a) && dst + bytes > a || *dst >= a && dst - a < 32 << 20)
        {
            eprintln!("native fill near a dumped address: packet {packet:#x} {dst:#x}+{bytes:#x} value {value:#x}");
        }
    }

    /// One line for each view over a dumped address, in the flip after a dump.
    fn log_dumped_views(&self, packet: u64, code: u64, views: &[(usize, [u32; 8], bool)]) {
        super::draw::note_dump_program(code);
        if !self.logging_dumped() {
            return;
        }
        let at = LOG_VIEWS_AT.load(Ordering::Relaxed);
        for (slot, words, written) in views {
            let texture = GuestTexture::decode(*words);
            if dumped_addresses().iter().any(|&a| near_view(texture.base(), a)) {
                let shadow = self.table.lock().unwrap().images.get(&storage_key(*words)).map(|(image, _, seen)| (image.host_va(), *seen));
                eprintln!("native view after flip {at}: packet {packet:#x} CS {code:#x} slot {slot} {} {:#x} T# {words:08x?} shadow {shadow:x?}",
                    if *written { "writes" } else { "reads" }, texture.base());
            }
        }
    }

/// A host image table for `views` (slot, guest T#, written) in `slots` slots: its address,
    /// kept (with its shadows) until the list that uses it retires. A view usable in place gets
    /// its converted guest T#, the rest a native linear shadow.
    pub(super) fn table_for(&self, views: &[(usize, [u32; 8], bool)], slots: usize) -> Result<(u64, usize), String> {
        self.build_texture_table(views, slots, None, ImageUse::Texture)
    }

    pub(super) fn array_colour_shadow(&self, words: [u32; 8]) -> Result<Arc<NativeImage>, String> {
        self.shadow(storage_key(words), ImageUse::Output)
    }

    pub(super) fn publish_array_colour(&self, image: Arc<NativeImage>) {
        let r = image.guest_range();
        // (Marked shadowed, and private colours invalidated, when the draw is accepted.)
        // Later LOADs must see this writer. Including it in direct VM writes
        // would invalidate the very shadow holding the new pixels.
        super::note_shader_writes(Some(&[(r.start, r.end - r.start)]));
        PENDING.with(|p| p.borrow_mut().push(Keep::Image(image, true)));
    }

    /// A node was accepted: its written shadows (`PENDING` from `from`) become the surfaces'
    /// writers. Readers of those bytes take the shadow from here on, and private colour
    /// targets of them are older (CODEX 07:33: never before the node is accepted).
    pub(super) fn commit_node_writes(&self, from: usize) {
        for range in node_written_ranges(from) {
            reenc::mark_shadowed(range.start, range.end);
            self.invalidate_gfx12_colours(range.start, range.end);
        }
        // (Private colour targets the node rendered: newer than the guest's bytes from here.)
        self.commit_node_rendered();
        self.commit_node_depth();
        commit_node_private();
    }

    pub(super) fn table_for_gfx12_draw(&self, views: &[(usize, [u32; 8], bool)], slots: usize, render_targets: &[u64]) -> Result<(u64, usize), String> {
        // A later slot can make the entire table impossible. Check before
        // preparing earlier slots, but never bypass a private backing or a
        // cached image (including a stale image that might hash-hit).
        let blocked = {
            let mut t = self.table.lock().unwrap();
            let TableState { images, pool, room, .. } = &mut *t;
            if room.refused.is_empty() { None } else {
                pool.as_ref().and_then(|pool| {
                    let (used, cap) = pool.texture_room();
                    views.iter().find_map(|&(_, words, written)| {
                        if written { return None; }
                        let key = storage_key(words);
                        room.blocked(&key, images.contains_key(&key), used, cap).then_some(words)
                    })
                })
            }
        };
        if let Some(words) = blocked
            && gfx12_constant_texel(words).is_none()
            && self.gfx12_colour_sample(words, render_targets).is_none()
            && self.gfx12_depth_sample(words).is_none()
        {
            super::time("shadow: refused table memo", Duration::ZERO);
            return Err("native image GTT budget".into());
        }
        self.build_texture_table(views, slots, Some(render_targets), ImageUse::Texture)
    }

    fn build_texture_table(&self, views: &[(usize, [u32; 8], bool)], slots: usize, render_targets: Option<&[u64]>, input: ImageUse) -> Result<(u64, usize), String> {
        let mut table = vec![[0u32; 8]; slots];
        let mut keeps = Vec::new();
        for &(slot, words, written) in views {
            if !written {
                if self.gfx.is_gfx12() && let Some(selectors) = gfx12_constant_texel(words) {
                    use crate::program::graphics::{host_image_2d_descriptor, HostImage2d, HostImageFormat};
                    let mut state = self.table.lock().unwrap();
                    if state.constant_texel.is_none() {
                        let buffer = GpuBuf::shader_data(&self.dev, 4096, false)?;
                        buffer.write(0, &[0; 128]);
                        state.constant_texel = Some(Arc::new(buffer));
                    }
                    let buffer = state.constant_texel.as_ref().unwrap();
                    table[slot] = host_image_2d_descriptor(self.gfx, HostImage2d {
                        va: buffer.va, size: buffer.size, width: 1, height: 1,
                        row_pitch: 128, modifier: 0, format: HostImageFormat::R8Unorm, dst_sel: selectors,
                    }).ok_or("cannot bind constant gfx1201 sample")?;
                    continue;
                }
                // (A dispatch reads what earlier draws left in a private colour target as a draw does:
                // the guest's own bytes there are older.)
                if let Some(descriptor) = self.gfx.is_gfx12().then(|| self.gfx12_colour_sample(words, render_targets.unwrap_or(&[]))
                    .or_else(|| self.gfx12_depth_sample(words))).flatten()
                {
                    table[slot] = descriptor;
                    continue;
                }
            }
            let place = !self.gfx.is_gfx12() && reenc::in_place_view(NativeGfx::Gfx11, &words, written);
            match place.then(|| reenc::gfx11_host_tsharp(&words)).flatten() {
                Some(host) => {
                    if written {
                        reenc::mark_host_tiled(((words[0] as u64) | ((words[1] as u64) & 0xff) << 32) << 8, (words[3] >> 20) & 31);
                    }
                    table[slot] = host;
                    self.table.lock().unwrap().stats[9] += 1;
                }
                None => {
                    let image = self.shadow(storage_key(words), if written { ImageUse::Output } else { input })?;
                    if written && std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
                        static SEEN: Mutex<Option<std::collections::HashSet<[u32; 8]>>> = Mutex::new(None);
                        if SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(words) {
                            eprintln!("native written shadow: T# {words:08x?}");
                        }
                    }
                    let descriptor = plane_view_format(self.gfx, image.descriptor(), words);
                    table[slot] = if self.gfx.is_gfx12() {
                        crate::native_images::gfx12_shadow_view(
                            descriptor, words[3] & 0x000f_f000, words[4], (words[1] >> 8) & 4095,
                        )
                    } else {
                        view_descriptor(descriptor, &words)
                    };
                    static TRACE_PLANES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *TRACE_PLANES.get_or_init(|| std::env::var("DS_NATIVE_MOVIE_PLANES").as_deref() == Ok("1")) {
                        let texture = GuestTexture::decode(words);
                        if matches!(texture.format(), 1 | 5 | 14 | 18) && (words[3] >> 20) & 31 == 5 {
                            let host = reenc::tsharp_base(&table[slot]);
                            static SEEN: Mutex<Option<std::collections::HashSet<(u64, u64, u16, bool)>>> = Mutex::new(None);
                            let mut seen = SEEN.lock().unwrap();
                            let seen = seen.get_or_insert_with(Default::default);
                            if seen.len() < 256 && seen.insert((texture.base(), host, texture.format(), written)) {
                                eprintln!("native movie plane: guest {:#x} format {} {}x{} written {written} host {host:#x} descriptor {:08x?}",
                                    texture.base(), texture.format(), texture.dimensions().0, texture.dimensions().1, table[slot]);
                            }
                        }
                    }
                    // (A written one is marked shadowed, and private colours of it invalidated,
                    // when its node is accepted: `commit_node_writes`, CODEX 07:33.)
                    keeps.push(Keep::Image(image, written));
                }
            }
        }
        let t0 = Instant::now();
        let cached = self.table.lock().unwrap().tables.get(&table).cloned();
        super::time("table: memory lookup", t0.elapsed());
        let memory = match cached {
            Some(m) => m,
            None => {
                let data: Vec<u8> = table.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
                let m = Arc::new(GpuBuf::shader_data(&self.dev, data.len() as u64, false)?);
                m.write(0, &data);
                crate::watchdog::note_table(m.va, &table.iter().flatten().copied().collect::<Vec<u32>>());
                let mut t = self.table.lock().unwrap();
                t.tables.insert(table.clone(), m.clone());
                t.stats[8] += 1;
                m
            }
        };
        let va = memory.va;
        keeps.push(Keep::Table(memory));
        PENDING.with(|p| p.borrow_mut().extend(keeps));
        Ok((va, slots))
    }

    /// The host CPU or a kernel wrote `[start, start + size)`: its bytes are newer than any
    /// shadow of them (dirty shadows there are dropped, not written back over them, and every
    /// shadow there is checked again at its next use).
    pub(super) fn table_host_wrote(&self, start: u64, size: u64) {
        let end = start.saturating_add(size);
        self.invalidate_gfx12_colours(start, end);
        let partial: Vec<Arc<NativeImage>> = {
            let mut t = self.table.lock().unwrap();
            t.host_written.insert(start, end);
            let hit: Vec<u64> = t.dirty.iter().filter(|(_, image)| {
                let r = image.guest_range();
                r.start < end && start < r.end
            }).map(|(b, _)| *b).collect();
            let mut partial = Vec::new();
            for base in hit {
                let image = t.dirty.remove(&base).unwrap();
                let r = image.guest_range();
                // (Covered whole: the host's bytes are newer everywhere, the shadow is dropped.)
                reenc::unmark_shadowed(r.start, r.end);
                if !(start <= r.start && r.end <= end) {
                    partial.push(image);
                }
            }
            for (image, _, checked) in t.images.values_mut() {
                let r = image.guest_range();
                if r.start < end && start < r.end {
                    *checked = STALE;
                }
            }
            partial
        };
        let pool = self.write_back_pool();
        // Partly covered: the shadow's other bytes are newer than the guest's, the host's
        // bytes newer than the shadow's: write back around them.
        for image in partial {
            let r = image.guest_range();
            let keep = (start.max(r.start) - r.start) as usize..(end.min(r.end) - r.start) as usize;
            let cpu = self.cpu_pages(r.start, r.end);
            self.host.with_guest_bytes_mut(r.start, r.end - r.start, &mut |bytes| {
                if let Some(bytes) = bytes {
                    if let Err(e) = self.write_back_over(&image, bytes, keep.clone(), false, cpu.as_ref(), pool.as_deref(), "retile: partial host overwrite") {
                        eprintln!("native shadow write-back {:#x}: {e}", r.start);
                    }
                }
            });
        }
    }

    /// The written shadow that last wrote the surface at guest `base`: this list's own writers
    /// first (PENDING), then lists still running (newest first), then dirty ones. None when
    /// none, or when the newest tier holds more than one image at that base (ambiguous) (MEM,
    /// R2 07:16: no fallback to any image at the base).
    pub(super) fn latest_written_shadow(&self, base: u64) -> Option<Arc<NativeImage>> {
        if !reenc::shadowed(base) {
            return None;
        }
        let at = |image: &Arc<NativeImage>| image.guest_range().start == base;
        let written = |keeps: &[Keep]| keeps.iter().filter_map(|k| match k {
            Keep::Image(image, true) if at(image) => Some(image.clone()),
            _ => None,
        }).collect::<Vec<_>>();
        // (This list's writers as one group: R2 07:45, program order between its nodes holds
        // only with every guest barrier between them kept, not proved yet.)
        let pending: Vec<Vec<Arc<NativeImage>>> = vec![PENDING.with(|p| written(&p.borrow()))];
        let t = self.table.lock().unwrap();
        let retiring: Vec<(sync::QueueId, Vec<Arc<NativeImage>>)> = t.retiring.iter().map(|(ticket, keeps)| (ticket.queue, written(keeps))).collect();
        latest_writer(pending, retiring, t.dirty.get(&base).cloned())
    }

    /// The written shadow that holds the surface at guest `base`'s latest bytes (`shadowed`):
    /// a native draw targeting `base` renders into it, so shadow readers see the draw too.
    pub(super) fn written_shadow_at(&self, base: u64) -> Option<Arc<NativeImage>> {
        if !reenc::shadowed(base) {
            return None;
        }
        let t = self.table.lock().unwrap();
        t.dirty.get(&base).cloned()
            .or_else(|| t.images.values().map(|(image, _, _)| image).find(|image| image.guest_range().start == base).cloned())
    }

    /// The front end (or the host) reads `[start, end)` next: dirty shadows over it go back to
    /// the guest's bytes first (ARCH 00:05, R2 00:06 (b)). Lists still running are
    /// `pending_writer`'s; completed ones are retired here first.
    /// `table_make_current` for the guest's CPU: write-backs in the equation it reads.
    pub(super) fn table_make_current_for_cpu(&self, start: u64, end: u64) {
        FOR_CPU.with(|f| f.set(true));
        self.publish_ranges(&[(start, end)], Publication::Cpu);
        FOR_CPU.with(|f| f.set(false));
    }

    pub(super) fn table_make_current(&self, start: u64, end: u64) {
        self.publish_ranges(&[(start, end)], Publication::Front);
    }

    /// `table_make_current` for several ranges `[start, end)` at once (a list's reads).
    pub(super) fn table_make_current_all(&self, ranges: &[(u64, u64)]) {
        self.publish_ranges(ranges, Publication::Reads);
    }

    // Only a retry needs positive evidence: every requested shadow must
    // have been published by this call, not merely absent from dirty.
    fn publish_ranges(&self, ranges: &[(u64, u64)], cause: Publication) -> bool {
        {
            let t = self.table.lock().unwrap();
            if t.dirty.is_empty() && t.retiring.is_empty() && t.writing.is_empty() {
                return false;
            }
        }
        self.table_retire();
        let hit = {
            let mut t = self.table.lock().unwrap();
            let mut bases: Vec<u64> = ranges.iter()
                .flat_map(|&(a, b)| overlapping(t.dirty.iter().map(|(k, d)| (*k, d.guest_range())), a, b))
                .collect();
            bases.sort_unstable();
            bases.dedup();
            let images = bases.into_iter().filter_map(|b| t.dirty.remove(&b)).collect();
            Self::start_writing(&mut t, images)
        };
        let covered = cause == Publication::Retry && !ranges.is_empty() && ranges.iter().all(|&(a, b)|
            hit.iter().any(|(_, image)| image.guest_range() == (a..b)));
        let published = self.finish_writing(hit, cause.label());
        for &(a, b) in ranges {
            self.wait_writing(a, b);
        }
        covered && published
    }

    /// The pool for `write_back_over`. Taken before the guest's bytes are held, and waited for: a
    /// write-back without it has the CPU read the shadow, which may be in video memory.
    fn write_back_pool(&self) -> Option<Arc<NativeImagePool>> {
        self.table.lock().unwrap().pool.clone()
    }

    /// `image`'s texels over the guest's `bytes` of its range, except `keep` and the pages the
    /// CPU has written since the shadow took them (`SeenPages`). Returns how many pages it left.
    fn write_back_over(&self, image: &NativeImage, bytes: &mut [u8], keep: std::ops::Range<usize>, for_cpu: bool, cpu: Option<&HashSet<u64>>, pool: Option<&NativeImagePool>, why: &'static str) -> Result<usize, String> {
        // (Retiled over a copy, so bytes between texels stay as they are; its memory is kept:
        // surfaces are tens of MiB, and fresh pages cost more than the copy.)
        thread_local!(static COPY: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
        let range = image.guest_range();
        let min = crate::native_images::retile_min(&self.dev);
        let publish = |guest: &mut [u8], new: &[u8]| {
            self.seen_pages.lock().unwrap().write_back(range.start, guest, new, keep.clone())
        };
        let mut fallback = "threshold";
        let gpu = if min > 0 && bytes.len() as u64 >= min {
            let t0 = Instant::now();
            fallback = if pool.is_some() { "converter" } else { "table" };
            let result = completed_retile(pool.and_then(|pool| pool.try_retile(image, bytes, for_cpu, publish)));
            if result.is_some() {
                let elapsed = t0.elapsed();
                super::step("shadow: GPU retile", elapsed);
                count_retile(&mut super::TIMES.lock().unwrap(), why, elapsed);
            }
            result
        } else { None };
        let left = match gpu {
            Some(left) => left,
            None => COPY.with(|copy| {
                let mut new = copy.borrow_mut();
                new.clear();
                new.extend_from_slice(bytes);
                let start = Instant::now();
                if for_cpu { image.write_back_all_for_cpu(&mut new)? } else { image.write_back_all(&mut new)? }
                if let Some((width, height)) = image.vram_extent() {
                    let elapsed = start.elapsed();
                    super::time("shadow: CPU retile from VRAM", elapsed);
                    static LOG: OnceLock<bool> = OnceLock::new();
                    if *LOG.get_or_init(|| std::env::var("DS_NATIVE_VRAM_TRACE").as_deref() == Ok("1")) {
                        eprintln!("native VRAM read flip={} base={:#x} size={} extent={width}x{height} us={} fallback={fallback} cpu={for_cpu} thread={:?} why={why}",
                            self.skipped.flips.load(Ordering::Relaxed), range.start, bytes.len(), elapsed.as_micros(), std::thread::current().name());
                    }
                }
                Ok::<_, String>(publish(bytes, &new))
            })?,
        };
        if !left.is_empty() {
            static N: AtomicU64 = AtomicU64::new(0);
            let who = match cpu {
                None => String::from("writer not watched"),
                Some(cpu) => {
                    let other: Vec<u64> = left.iter().copied().filter(|va| !cpu.contains(va)).collect();
                    let first = other.first().map_or(String::new(), |va| format!(", first {va:#x}"));
                    format!("{} by the CPU, {} by no CPU store{first}", left.len() - other.len(), other.len())
                }
            };
            if N.fetch_add(1, Ordering::Relaxed) < 64 {
                eprintln!("native shadow write-back {:#x}..{:#x}: {} pages changed since the shadow took them stay as they are ({who})", range.start, range.end, left.len());
            }
        }
        Ok(left.len())
    }

    /// DS_NATIVE_SEEN_WHO=1 (diagnosis): asks the CPU write watch who changed the pages a
    /// write-back leaves. A page no CPU store reached was written by the GPU without an
    /// ordering edge to the shadow. (The watch's scans are shared, so an overlapping one in
    /// between leaves the question open rather than answered wrongly.)
    fn watch_pages(&self, start: u64, end: u64) {
        static ON: OnceLock<bool> = OnceLock::new();
        if *ON.get_or_init(|| std::env::var("DS_NATIVE_SEEN_WHO").as_deref() == Ok("1")) {
            let token = self.host.shadow_scan(start, end - start, None).map(|(token, _)| token);
            let mut tokens = self.seen_tokens.lock().unwrap();
            match token {
                Some(token) => tokens.insert((start, end), token),
                None => tokens.remove(&(start, end)),
            };
        }
    }

    /// The pages the CPU has stored to since `watch_pages`; None when that is not known.
    fn cpu_pages(&self, start: u64, end: u64) -> Option<HashSet<u64>> {
        let token = self.seen_tokens.lock().unwrap().remove(&(start, end))?;
        let (_, pages) = self.host.shadow_scan(start, end - start, Some(token))?;
        Some(pages?.into_iter().map(|va| va & !(SEEN_PAGE as u64 - 1)).collect())
    }

    /// The host's own GFX11 swizzle topology (GB_ADDR_CONFIG), when known.
    pub(super) fn host_swizzle(&self) -> Option<Gfx11Swizzle> {
        self.dev.info.gb_addr_config.and_then(Gfx11Swizzle::from_gb_addr_config)
    }

    /// Retile a written shadow into the guest's bytes: in the host's own equation when the
    /// shadow says so (`retile_in_host`), except for the guest's CPU (`for_cpu`).
    fn write_back(&self, image: &NativeImage, why: &'static str) -> bool {
        let for_cpu = FOR_CPU.with(|f| f.get());
        if std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            if n < 40 {
                eprintln!("native write-back {:#x}..{:#x}: {why}", image.guest_range().start, image.guest_range().end);
            }
            // (MAIN 06:41: which surfaces go back, and for which reader, across a whole run:
            // the most frequent every 256 write-backs.)
            static BY: Mutex<Option<HashMap<(u64, u64, &'static str), u64>>> = Mutex::new(None);
            let mut by = BY.lock().unwrap();
            let by = by.get_or_insert_with(Default::default);
            *by.entry((image.guest_range().start, image.guest_range().end, why)).or_default() += 1;
            if (n + 1) % 256 == 0 {
                let mut top: Vec<_> = by.iter().map(|(k, v)| (*v, *k)).collect();
                top.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                let line: Vec<String> = top.iter().take(10).map(|(v, (a, b, w))| format!("{a:#x}..{b:#x} {w} x{v}")).collect();
                eprintln!("native write-backs after {}: {}", n + 1, line.join("; "));
            }
        }
        let t0 = Instant::now();
        let range = image.guest_range();
        let mut written_hash = None;
        // (Asked before the copy, whose own stores would count as the CPU's; and outside the
        // guest mapping's guard, which the scan takes itself.)
        let cpu = self.cpu_pages(range.start, range.end);
        let pool = self.write_back_pool();
        let mut skipped_pages = false;
        self.host.with_guest_bytes_mut(range.start, range.end - range.start, &mut |bytes| {
            if let Some(bytes) = bytes {
                match self.write_back_over(image, bytes, 0..0, for_cpu, cpu.as_ref(), pool.as_deref(), why) {
                    // (With pages left as the CPU wrote them the shadow is not what they hold:
                    // its entry is checked, and taken again, at its next use.)
                    Ok(0) => written_hash = Some(fast_hash(bytes)),
                    Ok(_) => skipped_pages = true,
                    Err(e) => eprintln!("native shadow write-back {:#x}: {e}", range.start),
                }
            }
        });
        let mode = if for_cpu { image.host_mode() } else { image.written_host_mode() };
        // (E-retire, MEM 07:44/07:47: B displaced A at the same [base, end) and still owns
        // those bytes: A's publication must not unmark them. Decided and published under the
        // table lock, so B's own publication cannot interleave; the mark is never dropped.)
        let t = self.table.lock().unwrap();
        let other_owner = |i: &Arc<NativeImage>| !std::ptr::eq(Arc::as_ptr(i), image) && i.guest_range() == range;
        let owned = t.dirty.get(&range.start).is_some_and(other_owner)
            || t.retiring.iter().flat_map(|(_, keeps)| keeps).any(|k| matches!(k, Keep::Image(i, true) if other_owner(i)));
        if !publish_layout(range.clone(), written_hash.is_some() || skipped_pages, mode, owned) {
            return false;
        }
        drop(t);
        self.watch_pages(range.start, range.end);
        let mut t = self.table.lock().unwrap();
        // The guest's bytes now hold exactly this shadow: its cache entry takes their hash, so
        // its next use keeps it rather than uploading what it already holds (evo r11: 13,253
        // uploads, 51 s in 240 s, mostly shadows read back after their own write-back).
        if let Some(hash) = written_hash.filter(|_| !RELOAD_AFTER_WRITE_BACK.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_RELOAD").as_deref() == Ok("1"))) {
            let generation = t.generation;
            t.notes.changed();
            for entry in t.images.values_mut() {
                if std::ptr::eq(Arc::as_ptr(&entry.0), image) {
                    entry.1 = Some(hash);
                    entry.2 = generation;
                }
            }
        }
        if skipped_pages {
            // Neither the pre-dispatch hash nor a prior clean take represents
            // this mixture of CPU pages and newly retiled GPU output.
            let TableState { images, watches, .. } = &mut *t;
            for (key, (cached, hash, checked)) in images {
                if std::ptr::eq(Arc::as_ptr(cached), image) {
                    *hash = None;
                    *checked = STALE;
                    watches.remove(key);
                }
            }
        }
        t.stats[6] += 1;
        t.stats[7] += t0.elapsed().as_micros() as u64;
        true
    }

    /// The shadow of the view `words`: checked against the guest's bytes once a flip and
    /// uploaded again only when they changed.
    fn shadow(&self, words: [u32; 8], usage: ImageUse) -> Result<Arc<NativeImage>, String> {
        match self.shadow_checked(words, usage, false)? {
            Some(image) => Ok(image),
            // The CPU wrote under a shadow that also holds newer texels. Those go back first,
            // around the CPU's pages; then a new shadow is taken from both.
            None => {
                let (start, end) = {
                    let t = self.table.lock().unwrap();
                    let range = t.images.get(&words).map_or(0..0, |(image, _, _)| image.guest_range());
                    (range.start, range.end)
                };
                self.table_wait_shadow_writers(start, end, None);
                self.publish_ranges(&[(start, end)], Publication::Refresh);
                self.shadow_checked(words, usage, true)?.ok_or_else(|| "shadow: not settled".into())
            }
        }
    }

    /// `shadow`; None when the CPU changed the bytes under a shadow whose texels have not gone
    /// back yet (never when `settled`).
    fn shadow_checked(&self, words: [u32; 8], usage: ImageUse, settled: bool) -> Result<Option<Arc<NativeImage>>, String> {
        let written = usage == ImageUse::Output;
        let t_lookup = Instant::now();
        let (generation, known, pool) = {
            let mut t = self.table.lock().unwrap();
            super::time("shadow: lock wait", t_lookup.elapsed());
            let generation = t.generation;
            let known = match t.images.get(&words) {
                // (Rechecked every 4 flips: a later change shows up to 4 flips late.)
                // (A shadow about to be written for the first time needs its guest pages seen.)
                Some((image, _, checked)) if (!written || image.pages_seen()) && {
                    static SPREAD: OnceLock<bool> = OnceLock::new();
                    let spread = *SPREAD.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_SPREAD").as_deref() != Ok("0"));
                    let phase = (spread && !written && !image.pages_seen()).then(|| shadow_phase(words[0]));
                    reuse_by_age(*checked, generation, phase)
                } => return Ok(Some(image.clone())),
                Some((image, hash, _)) => Some((image.clone(), *hash)),
                None => None,
            };
            let dev = self.dev.clone();
            let pool = t.pool.get_or_insert_with(|| Arc::new(NativeImagePool::new(dev, pool_bytes()))).clone();
            (generation, known, pool)
        };
        // Native-owned memory never holds DCC data: native writes are uncompressed (every T#
        // conversion strips COMPRESSION_EN), so the guest's compression flags and metadata
        // address describe nothing; the shadow reads the plain texels.
        // (Written views too: the shadow is linear and uncompressed, retiled by the CPU; the
        // in-place guard against compressed writes is untouched.)
        let mut plain = words;
        // (Unless the host CPU or a kernel wrote its metadata: then compressed bytes may be
        // real, R2 22:12.)
        let texture = GuestTexture::decode(words);
        if let Some(meta) = texture.metadata_base() {
            // (The metadata's extent, generously: DCC keeps a byte per 256 bytes of data;
            // a 64 KiB floor covers alignment and the HTILE/CMASK-sized cases.)
            let data = texture.gfx11_data_range().map_or(0, |r| r.end - r.start);
            if self.table.lock().unwrap().host_written.overlaps(meta, meta + (data / 64).max(64 << 10)) {
                return Err("shadow: compression metadata written by the host".into());
            }
        }
        if reenc::native_owned() {
            plain[6] &= !0xfff0_0000;
            plain[7] = 0;
        }
        // Bytes a native view wrote in an XOR mode follow the host's own equation, not the
        // guest's (NATIVE 02:21, the evo 64KB_R_X fixture): detile and retile them with it. An
        // unknown host topology refuses (R2 02:22). (GFX12 hosts: unchanged, own CB backing.)
        let sw = (plain[3] >> 20) & 31;
        let host_mode = (!self.gfx.is_gfx12() && (16..=27).contains(&sw) && reenc::host_tiled(texture.base(), sw)).then_some(sw);
        let host_swizzle = match host_mode {
            Some(_) => Some(self.host_swizzle().ok_or("shadow: host-tiled surface and an unknown host GB_ADDR_CONFIG")?),
            None => None,
        };
        let t_plan = Instant::now();
        let plan = LinearImagePlan::new_with(self.gfx, GuestTexture::decode(plain), Some(GUEST_PIPES_LOG2), host_swizzle);
        super::time("shadow: plan", t_plan.elapsed());
        let plan = plan.map_err(|e| {
            // The first T#s of each refusal, for the shadow owner (the skip table drops hex).
            static SEEN: Mutex<Option<HashMap<(&'static str, u32, u32, u32, u32), u32>>> = Mutex::new(None);
            let mut seen = SEEN.lock().unwrap();
            let seen = seen.get_or_insert_with(Default::default);
            if seen.len() < 64 && !seen.contains_key(&(e, plain[3] & 0xf3f0_0000, plain[5], plain[6], plain[7])) {
                seen.insert((e, plain[3] & 0xf3f0_0000, plain[5], plain[6], plain[7]), 1);
                eprintln!("native shadow refused ({e}): T# {:08x?} (as {:08x?})", words, plain);
            }
            format!("shadow: {e}")
        })?;
        let range = plan.guest_range();
        // (Submitted work that writes these bytes finishes first: the upload reads its result.)
        self.table_wait_writers(range.start, range.end);
        // (So do earlier lists still writing another view's shadow of them: GTASPEED/WCODEX
        // 01:47, a decoder's UINT plane read as UNORM. Then that shadow is dirty, below.)
        self.table_wait_shadow_writers(range.start, range.end, known.as_ref().map(|(image, _)| image));
        // Another view's written shadow over these bytes goes back first.
        let mine = known.as_ref().map(|(image, _)| image.clone());
        let others = {
            let mut t = self.table.lock().unwrap();
            let hit: Vec<u64> = t.dirty.iter().filter(|(_, d)| {
                let r = d.guest_range();
                r.start < range.end && range.start < r.end && !mine.as_ref().is_some_and(|m| Arc::ptr_eq(m, d))
            }).map(|(b, _)| *b).collect();
            let images: Vec<Arc<NativeImage>> = hit.into_iter().filter_map(|b| t.dirty.remove(&b)).collect();
            // (MAIN 07:51, the movie with 2D views: which pairs of views of the same bytes
            // write each other back, by T#, the first 48 pairs under DS_NATIVE_TABLE_LOG=1.)
            if !images.is_empty() && std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
                static SEEN: Mutex<Option<HashSet<([u32; 8], [u32; 8])>>> = Mutex::new(None);
                let mut seen = SEEN.lock().unwrap();
                let seen = seen.get_or_insert_with(Default::default);
                for image in &images {
                    let theirs = t.images.iter().find(|(_, e)| Arc::ptr_eq(&e.0, image)).map_or([0; 8], |(k, _)| *k);
                    if seen.len() < 48 && seen.insert((theirs, words)) {
                        let r = image.guest_range();
                        eprintln!("native overlap write-back {:#x}..{:#x} (view T# {theirs:08x?}) for view T# {words:08x?} over {:#x}..{:#x}",
                            r.start, r.end, range.start, range.end);
                    }
                }
            }
            Self::start_writing(&mut t, images)
        };
        let t_wb = Instant::now();
        self.finish_writing(others, "retile: overlapping view");
        self.wait_writing(range.start, range.end);
        super::time("shadow: overlap write-back", t_wb.elapsed());
        // (Those write-backs set the bytes' equation: plan again if it changed.)
        let host_now = (!self.gfx.is_gfx12() && (16..=27).contains(&sw) && reenc::host_tiled(texture.base(), sw)).then_some(sw);
        let plan = if host_now == host_mode {
            plan
        } else {
            let host_swizzle = match host_now {
                Some(_) => Some(self.host_swizzle().ok_or("shadow: host-tiled surface and an unknown host GB_ADDR_CONFIG")?),
                None => None,
            };
            LinearImagePlan::new_with(self.gfx, GuestTexture::decode(plain), Some(GUEST_PIPES_LOG2), host_swizzle).map_err(|e| format!("shadow: {e}"))?
        };
        // A written view goes back in the host's own equation, as the same view written in
        // place would leave it: later in-place views of the surface then read it (not refused
        // as guest-tiled XOR). DS_NATIVE_SHADOW_GUEST_RETILE=1 keeps the guest's (A/B).
        let mut plan = plan.for_use(usage);
        static GUEST_RETILE: OnceLock<bool> = OnceLock::new();
        if written && !self.gfx.is_gfx12() && reenc::host_implements_swizzle_mode(NativeGfx::Gfx11, sw) && (16..=27).contains(&sw)
            && !*GUEST_RETILE.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_GUEST_RETILE").as_deref() == Ok("1"))
        {
            if let Some(host) = self.host_swizzle() {
                plan.retile_in_host(GuestTexture::decode(plain), host);
            }
        }
        // (A cached shadow in the other equation is not reused.)
        // (A shadow whose own write-back left the bytes in `host_now`'s equation matches too:
        // the hash then says whether they are still its.)
        drop(mine);
        let mut known = known.filter(|(image, _)| (image.host_mode() == host_now || image.written_host_mode() == host_now)
            && (!written || image.written_host_mode() == plan.written_host_mode()));
        if written {
            self.watch_pages(range.start, range.end);
        }
        // Only skip the old periodic full hash after an armed, exclusive,
        // unchanged watch. Known GPU/host invalidations (STALE) still force
        // a read. The VM check and scan must run outside the table lock.
        // Serialize only the slow refresh, after all producer waits. Never
        // hold the table lock while waiting for a concurrent refresher.
        let view_epoch = VIEW_EPOCH.load(Ordering::Acquire);
        let _refresh = reuse_enabled().then(|| REFRESH[((range.start >> 16) & 63) as usize].lock().unwrap());
        let len = range.end - range.start;
        let backing = if len >= 4096 && reuse_enabled() {
            self.queues.vm().shadow_generation(range.start, len)
        } else { None };
        if backing.is_some() {
            let t = self.table.lock().unwrap();
            if let Some((image, _, checked)) = t.images.get(&words)
                && *checked == generation && t.watches.get(&words).is_some_and(|w|
                    w.share(&range, backing, generation, host_now, view_epoch))
                && (!written || image.written_host_mode() == plan.written_host_mode())
                && (!written || image.pages_seen())
                && view_epoch == VIEW_EPOCH.load(Ordering::Acquire)
            {
                super::time("shadow: shared refresh", t_lookup.elapsed());
                return Ok(Some(image.clone()));
            }
        }
        let epoch = MAP_EPOCH.load(Ordering::Acquire);
        let mut arm = None;
        let mut partial = None;
        let mut hot_upload = false;
        if len >= 4096 && reuse_enabled()
        {
            let start = Instant::now();
            let prior = self.table.lock().unwrap().watches.remove(&words)
                .filter(|w| backing.is_some_and(|id| w.valid(&range, id, generation, host_now)));
            if !written && prior.as_ref().is_some_and(|w| w.hot >= 2 && generation < w.hashed + 8) {
                // Recently rewritten small textures: bypass both the scan
                // and hash. No clean proof survives an unconditional upload.
                hot_upload = true;
                arm = prior;
            } else if let Some(id) = backing
                && let Some((token, dirty)) = self.host.shadow_scan(range.start, len, prior.as_ref().map(|w| w.token))
            {
                let clean = dirty.as_ref().is_some_and(Vec::is_empty);
                if clean && let (Some(old), Some((image, hash))) = (prior.as_ref(), &known) {
                    let mut t = self.table.lock().unwrap();
                    if let Some((current, current_hash, checked)) = t.images.get_mut(&words)
                        && *checked != STALE && Arc::ptr_eq(current, image) && current_hash == hash
                        && (!written || image.pages_seen())
                        && epoch == MAP_EPOCH.load(Ordering::Acquire)
                    {
                        *checked = generation;
                        t.notes.changed();
                        t.watches.insert(words, ShadowWatch { token, view_epoch, hot: 0, ..old.clone() });
                        super::time("shadow: clean watch hit", start.elapsed());
                        return Ok(Some(image.clone()));
                    }
                }
                let mut hot = 0;
                if !written && epoch == MAP_EPOCH.load(Ordering::Acquire)
                    && let Some(pages) = dirty.filter(|p| !p.is_empty())
                    && let Some((old, _)) = known.as_ref()
                {
                    let mut t = self.table.lock().unwrap();
                    if let Some((current, _, checked)) = t.images.get(&words)
                        && *checked != STALE && Arc::ptr_eq(current, old)
                    {
                        if all_hot(&range, &pages) {
                            hot = prior.as_ref().map_or(1, |w| w.hot.saturating_add(1));
                        }
                        // Only the table and our lookup may own the image.
                        // A submitted or pending list retains a separate Arc.
                        if !old.pages_seen() && plan.can_refresh_slices() && pages.len() <= 64 && Arc::strong_count(old) == 2 {
                            let (image, _, _) = t.images.remove(&words).unwrap();
                            known = None;
                            partial = Some((image, pages));
                        }
                    }
                }
                arm = Some(ShadowWatch { range: range.clone(), epoch: id, token, hashed: generation, source_mode: host_now, view_epoch, hot });
            }
            super::time(if arm.is_some() { "shadow: watch dirty or cold" } else { "shadow: watch unavailable" }, start.elapsed());
        }
        // A guaranteed miss (no cached shadow to match, no slices to refresh) the budget cannot
        // take: refused before the bytes are read and hashed. (A hit never needs room.)
        if budget_preflight_refuses(known.is_some() || partial.is_some(), || pool.fits(&plan)) {
            if self.gfx.is_gfx12() && usage == ImageUse::Texture {
                self.table.lock().unwrap().room.miss(words, plan.size().next_multiple_of(1 << 16));
            }
            super::time("shadow: budget refused before read", Duration::ZERO);
            return Err("native image GTT budget".into());
        }
        let t_read = Instant::now();
        let mut plan = Some(plan);
        let mut result = Err(format!("shadow source {:#x}..{:#x} is not readable", range.start, range.end));
        let mut timing = [0u64; 3];
        // (Its texels are only in the shadow, or about to be.)
        let ahead = !settled && known.as_ref().is_some_and(|(image, _)| {
            let t = self.table.lock().unwrap();
            t.dirty.values().any(|d| Arc::ptr_eq(d, image))
                || t.retiring.iter().any(|(_, keeps)| keeps.iter().any(|k| matches!(k, Keep::Image(i, true) if Arc::ptr_eq(i, image))))
        });
        let mut unsettled = false;
        let mut take = |bytes: &[u8]| {
            let t0 = Instant::now();
            if hot_upload && !ahead {
                result = pool.upload(plan.take().unwrap(), bytes).map(|image| (image, None));
                timing[1] = t0.elapsed().as_micros() as u64 + 1;
                timing[2] = bytes.len() as u64;
                super::time("shadow: hot upload", t0.elapsed());
                return;
            }
            if let Some((mut image, pages)) = partial.take()
                && Arc::get_mut(&mut image).is_some_and(|i| i.refresh_slices(bytes, &pages))
            {
                result = Ok((image, None));
                timing[1] = t0.elapsed().as_micros() as u64 + 1;
                super::time("shadow: partial upload", t0.elapsed());
                return;
            }
            // Unless DS_NATIVE_GPU_SHADOW_HASH=0: a periodic check of a read-only
            // view can reuse its BO before allocating or dispatching again.
            // Use the same guarded bytes and full hash as the CPU path.
            static CHECK: OnceLock<bool> = OnceLock::new();
            let mut checked_hash = None;
            if !written && !ahead && *CHECK.get_or_init(|| std::env::var("DS_NATIVE_GPU_SHADOW_HASH").as_deref() != Ok("0"))
                && pool.gpu_candidate(plan.as_ref().unwrap(), bytes)
            {
                let (hash, hit) = detile_check(bytes, known.as_ref());
                timing[0] = t0.elapsed().as_micros() as u64;
                if let Some(image) = hit {
                    result = Ok((image, Some(hash)));
                    super::time("shadow: detile hash hit", t0.elapsed());
                    return;
                }
                super::time("shadow: detile hash miss", t0.elapsed());
                checked_hash = Some(hash);
            }
            // A newer shadow must settle before the GPU reads guest memory.
            // Snapshot first-writer pages before dispatch, under the same guard.
            if !ahead {
                let dispatch = if checked_hash.is_some() { Instant::now() } else { t0 };
                let upload = pool.try_gpu_upload(self.queues.vm(), &mut plan, bytes, || {
                    if written {
                        self.seen_pages.lock().unwrap().record(range.start, bytes);
                    }
                });
                match upload {
                    Ok(Some(image)) => {
                        if written {
                            image.set_pages_seen();
                        }
                        result = Ok((image, checked_hash));
                        timing[1] = dispatch.elapsed().as_micros() as u64 + 1;
                        timing[2] = bytes.len() as u64;
                        super::time("shadow: GPU detile", dispatch.elapsed());
                        return;
                    }
                    Ok(None) => {}
                    Err(error) => {
                        result = Err(error);
                        return;
                    }
                }
            }
            let hash = checked_hash.unwrap_or_else(|| {
                let hash = fast_hash(bytes);
                timing[0] = t0.elapsed().as_micros() as u64;
                hash
            });
            result = match &known {
                Some((image, h)) if *h == Some(hash) => {
                    if written && !image.pages_seen() {
                        self.seen_pages.lock().unwrap().record(range.start, bytes);
                        image.set_pages_seen();
                    }
                    Ok((image.clone(), Some(hash)))
                }
                _ if ahead => {
                    unsettled = true;
                    return;
                }
                _ => {
                    let t1 = Instant::now();
                    let r = pool.upload(plan.take().unwrap(), bytes).map(|image| (image, Some(hash)));
                    if let (true, Ok((image, _))) = (written, &r) {
                        self.seen_pages.lock().unwrap().record(range.start, bytes);
                        image.set_pages_seen();
                    }
                    timing[1] = t1.elapsed().as_micros() as u64 + 1;
                    timing[2] = bytes.len() as u64;
                    r
                }
            };
        };
        let mut contiguous = false;
        self.host.with_guest_bytes(range.start, range.end - range.start, &mut |bytes| {
            if let Some(bytes) = bytes {
                contiguous = true;
                take(bytes);
            }
        });
        if unsettled {
            return Ok(None);
        }
        // Partly resident (reserved or uncommitted pages inside): those read as zeros. Hashed
        // in place, span by span; copied out only when they changed.
        if !contiguous {
            let mut hash = None;
            let t0 = Instant::now();
            self.host.with_guest_spans(range.start, range.end - range.start, &mut |spans| {
                hash = spans.map(|spans| spans.iter().fold(0x5bd1_e995u64, |h, (at, bytes)| {
                    (h ^ at.rotate_left(17) ^ fast_hash(bytes)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                }));
            });
            timing[0] = t0.elapsed().as_micros() as u64;
            match (hash, &known) {
                (Some(h), Some((image, k))) if Some(h) == *k && (!written || image.pages_seen()) => result = Ok((image.clone(), Some(h))),
                (Some(h), _) => {
                    if let Some(bytes) = self.host.copy_guest_bytes_sparse(range.start, range.end - range.start) {
                        let t1 = Instant::now();
                        result = pool.upload(plan.take().unwrap(), &bytes).map(|image| (image, Some(h)));
                        if let (true, Ok((image, _))) = (written, &result) {
                            self.seen_pages.lock().unwrap().record(range.start, &bytes);
                            image.set_pages_seen();
                        }
                        timing[1] = t1.elapsed().as_micros() as u64 + 1;
                        timing[2] = bytes.len() as u64;
                    }
                }
                (None, _) => {}
            }
        }
        super::time(if contiguous { "shadow: read+hash+upload" } else { "shadow: sparse read+hash+upload" }, t_read.elapsed());
        if result.is_err() && std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
            let mem = GuestTexture::decode(plain).gfx11_data_range();
            eprintln!("native shadow source unreadable {:#x}..{:#x} (MEM extent {mem:x?}): T# {words:08x?}", range.start, range.end);
        }
        if result.as_ref().is_err_and(|e| e.contains("GTT budget")) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                let t = self.table.lock().unwrap();
                let entries: Vec<_> = t.images.iter().map(|(key, (image, _, _))| (*key, image.guest_range().start, image.allocation_size(), image.describe())).collect();
                drop(t);
                for line in cache_inventory(&entries) {
                    eprintln!("native image budget inventory: {line}");
                }
            });
        }
        let (image, hash) = result?;
        if t_read.elapsed() >= super::STEP_MIN {
            super::step(&format!("shadow take {:#x} {} KiB fmt {} written {written} {} hash {} us upload {} us", range.start, len >> 10, (words[1] >> 20) & 511,
                known.as_ref().map_or("new", |(_, h)| if h.is_some() { "recheck" } else { "recheck without hash" }), timing[0], timing[1]), t_read.elapsed());
        }
        let mut t = self.table.lock().unwrap();
        t.stats[1] += 1;
        t.stats[2] += timing[0];
        if timing[1] != 0 {
            t.stats[3] += 1;
            t.stats[4] += timing[1];
            t.stats[5] += timing[2];
        }
        t.watches.remove(&words);
        if contiguous && let Some(watch) = arm && epoch == MAP_EPOCH.load(Ordering::Acquire) {
            t.watches.insert(words, watch);
        }
        t.notes.changed();
        t.room.refused.remove(&words);
        // On a new allocation the driver may recycle an old VA. A hit or
        // in-place refresh retains its existing use stamp.
        if plan.is_none() { t.uses.last.remove(&image.host_va()); }
        t.images.insert(words, (image.clone(), hash, generation));
        Ok(Some(image))
    }

    /// After a submission: its keeps wait for `ticket`; retired lists write their shadows back.
    /// Before a list whose known GPU writes are `writes` is submitted (CODEXDEV 01:43, the
    /// fence/dirty-shadow ordering): shadows newer than those bytes go back to them first, so
    /// the GPU writes land on top: dirty ones now, ones earlier lists are still writing once
    /// those lists finish. Clean shadows of them are checked again after the list completes
    /// (`table_submitted` records it; `shadow` waits for it).
    pub(super) fn table_before_writes(&self, writes: &[(u64, u64)]) {
        let writes: Vec<(u64, u64)> = writes.iter().filter(|w| w.1 != 0).map(|&(va, n)| (va, va.saturating_add(n))).collect();
        WRITES.with(|w| *w.borrow_mut() = writes.clone());
        if writes.is_empty() {
            return;
        }
        let hits = |r: std::ops::Range<u64>| writes.iter().any(|&(a, b)| r.start < b && a < r.end);
        let earlier: Vec<sync::Ticket> = {
            let mut t = self.table.lock().unwrap();
            if t.dirty.is_empty() && t.retiring.is_empty() && t.images.is_empty() {
                return;
            }
            // Only the idempotent STALE notes repeat. Never skip recording
            // WRITES, waiting on tickets, or flushing newly dirty shadows.
            if !reuse_enabled() || !t.notes.repeat(&writes) {
                for entry in t.images.values_mut() {
                    if hits(entry.0.guest_range()) {
                        entry.2 = STALE;
                    }
                }
            }
            t.retiring.iter().filter(|(_, keeps)| keeps.iter().any(|k| matches!(k, Keep::Image(image, true) if hits(image.guest_range()))))
                .map(|(ticket, _)| *ticket).collect()
        };
        for ticket in earlier {
            if !matches!(self.queues.wait(ticket, std::time::Duration::from_secs(5)), Ok(true)) {
                eprintln!("native shadow: an earlier shadow writer did not finish in 5 s; its write-back may land over a later GPU write");
            }
        }
        self.publish_ranges(&writes, Publication::Writes);
    }

    /// The written shadows holding `bases` go back to the guest's bytes, once the lists still
    /// writing them finish (a shadow this list writes stays: its readers keep refusing).
    pub(super) fn table_flush_shadowed(&self, bases: &[u64]) -> bool {
        let mut ranges: Vec<(u64, u64)> = bases.iter().flat_map(|&b| reenc::shadowed_ranges(b)).collect();
        ranges.sort_unstable();
        ranges.dedup();
        let mut done = !bases.is_empty();
        for &(start, end) in &ranges {
            done &= self.table_wait_shadow_writers(start, end, None);
        }
        // Always attempt all write-backs, even on timeout. A timeout,
        // competing publisher or new writer invalidates the retry evidence.
        let published = self.publish_ranges(&ranges, Publication::Retry);
        if !done || !published || self.queues.device_lost().is_some() { return false; }
        let overlaps = |r: std::ops::Range<u64>| ranges.iter().any(|&(a, b)| a < r.end && r.start < b);
        let pending = |k: &Keep| matches!(k, Keep::Image(image, true) if overlaps(image.guest_range()));
        if PENDING.with(|p| p.borrow().iter().any(pending)) { return false; }
        let t = self.table.lock().unwrap();
        !t.dirty.values().any(|image| overlaps(image.guest_range()))
            && !t.writing.iter().any(|&(a, b, _)| overlaps(a..b))
            && !t.retiring.iter().any(|(_, keeps)| keeps.iter().any(pending))
            && bases.iter().all(|&base| ranges.iter().any(|&(a, b)| a <= base && base < b))
            && !ranges.iter().any(|&(a, b)| reenc::shadowed_overlap(a, b))
    }

    /// Waits for earlier lists that write a shadow (other than `mine`) over `[start, end)`,
    /// then retires them.
    fn table_wait_shadow_writers(&self, start: u64, end: u64, mine: Option<&Arc<NativeImage>>) -> bool {
        let tickets: Vec<sync::Ticket> = {
            let t = self.table.lock().unwrap();
            t.retiring.iter().filter(|(_, keeps)| keeps.iter().any(|k| matches!(k, Keep::Image(image, true)
                if !mine.is_some_and(|m| Arc::ptr_eq(m, image)) && { let r = image.guest_range(); r.start < end && start < r.end })))
                .map(|(ticket, _)| *ticket).collect()
        };
        if tickets.is_empty() {
            return true;
        }
        let t0 = Instant::now();
        let mut done = true;
        for ticket in tickets {
            done &= matches!(self.queues.wait(ticket, std::time::Duration::from_secs(5)), Ok(true));
        }
        self.table_retire();
        super::time("shadow: wait for shadow writers", t0.elapsed());
        done
    }

    /// Waits for submitted work that writes `[start, end)` (and forgets completed writers).
    fn table_wait_writers(&self, start: u64, end: u64) {
        let pending: Vec<sync::Ticket> = {
            let mut t = self.table.lock().unwrap();
            if t.writers.is_empty() {
                return;
            }
            let queues = &self.queues;
            t.writers.retain(|w| !queues.done(w.2));
            t.writers.iter().filter(|w| w.0 < end && start < w.1).map(|w| w.2).collect()
        };
        let t0 = Instant::now();
        for ticket in pending {
            let _ = self.queues.wait(ticket, std::time::Duration::from_secs(5));
        }
        super::time("shadow: wait for GPU writers", t0.elapsed());
    }

    pub(super) fn table_submitted(&self, ticket: Option<sync::Ticket>, refused: &RefusedKeeps) {
        let keeps = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
        let writes = WRITES.with(|w| std::mem::take(&mut *w.borrow_mut()));
        let mut t = self.table.lock().unwrap();
        if let Some(ticket) = ticket {
            t.writers.extend(writes.into_iter().map(|(a, b)| (a, b, ticket)));
        }
        match ticket {
            Some(ticket) if !keeps.is_empty() => {
                let generation = t.generation;
                for (index, keep) in keeps.iter().enumerate() {
                    if let Keep::Image(image, _) = keep {
                        t.uses.submit(image.host_va(), generation, index, refused);
                    }
                }
                t.retiring.push((ticket, keeps));
            }
            Some(_) => {}
            // (A failed submission's work may still run: never free what it may use.)
            None => std::mem::forget(keeps),
        }
        drop(t);
        self.table_retire();
    }

    /// Lists that completed: their written shadows become dirty (written back lazily).
    fn table_retire(&self) {
        // (Completed lists turn dirty in one lock: a reader never sees a shadow in neither list.)
        let displaced = {
            let mut t = self.table.lock().unwrap();
            if t.retiring.is_empty() {
                return;
            }
            let retiring = std::mem::take(&mut t.retiring);
            let mut displaced = Vec::new();
            // (CODEX 07:23: completion is asked per ticket while it advances; a later list
            // of a queue that finished between two asks must not turn dirty before an earlier
            // one still waiting, or the older writer looks newest. Each queue retires in order.)
            let queues: Vec<sync::QueueId> = retiring.iter().map(|(ticket, _)| ticket.queue).collect();
            let retire = retire_in_queue_order(&queues, |i| self.queues.done(retiring[i].0));
            for ((ticket, keeps), retire) in retiring.into_iter().zip(retire) {
                if !retire {
                    t.retiring.push((ticket, keeps));
                    continue;
                }
                for keep in keeps {
                    if let Keep::Image(image, true) = keep {
                        // (Another view's written shadow at the same base goes back first.)
                        if let Some(old) = t.dirty.insert(image.guest_range().start, image.clone()) {
                            if !Arc::ptr_eq(&old, &image) {
                                displaced.push(old);
                            }
                        }
                    }
                }
            }
            Self::start_writing(&mut t, displaced)
        };
        self.finish_writing(displaced, "retile: displaced at its base");
    }

    /// Registers `images` as being written back (the caller took them out of `dirty` in the
    /// same lock).
    fn start_writing(t: &mut TableState, images: Vec<Arc<NativeImage>>) -> Vec<(u64, Arc<NativeImage>)> {
        images.into_iter().map(|image| {
            let id = t.writing_next;
            t.writing_next += 1;
            let r = image.guest_range();
            t.writing.push((r.start, r.end, id));
            (id, image)
        }).collect()
    }

    fn finish_writing(&self, images: Vec<(u64, Arc<NativeImage>)>, why: &'static str) -> bool {
        let mut complete = true;
        for (id, image) in images {
            let published = self.write_back(&image, why);
            complete &= published;
            let mut t = self.table.lock().unwrap();
            if !published {
                // Retain ownership before releasing waiters. A newer writer at
                // this base already owns the next write-back if one retired.
                t.dirty.entry(image.guest_range().start).or_insert(image);
            }
            t.writing.retain(|w| w.2 != id);
        }
        complete
    }

    /// Waits for write-backs other threads have under way over `[start, end)`.
    fn wait_writing(&self, start: u64, end: u64) {
        while self.table.lock().unwrap().writing.iter().any(|w| w.0 < end && start < w.1) {
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }
}
