//! Guest images on the GPU: one VkImage per guest surface (address,
//! format, size, layers, levels), shared by every use of that memory as a
//! texture, storage image or render target. Images first used as textures
//! are uploaded from guest memory (detiled with `tiling`); images the GPU
//! writes are owned by the GPU from then on. Samplers come from S#.
//!
//! All images stay in VK_IMAGE_LAYOUT_GENERAL; work is ordered by the
//! executor's global memory barriers.

use crate::gpu::hal;
use super::desc::Tsharp;
/// Views made with a MIN_LOD clamp (`vk::Ctx::view_min_lod`).
pub static VIEW_MIN_LOD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

use super::planes::{ImageClear, PlaneTiling, Planes};
use super::tiling;
use super::vk::ctx;
use ash::vk;
use parking_lot::Mutex;
use super::fx::Map as HashMap;

/// Changes whenever what `Images::lookup` finds for a key may change (images
/// added or removed, an image turning GPU-written, stencil links, a depth
/// plane's newer image: `Images::newer_depth`): the
/// per-thread lookup memos (`tls`) and the global write notes depend on it.
pub static LOOKUP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Changes when the GPU-written images (render targets, storage images,
/// their aliases at the same addresses) change: what `Images::depth_view`
/// answers for a texture depends only on them (texture keys have color
/// formats; uploads, which stream all the time, do not move it).
pub static GPU_IMAGES_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// GPU_IMAGES_GEN's moves by cause (`gpu_images_changed`), for the memo line: every move makes
/// every thread's view memo miss once for each view (the rig, 2026-12-19: ~6.5 moves and ~340
/// misses a flip, 4-5 % of the recorders' time in `view_as_format`).
static GPU_GEN_WHY: [std::sync::atomic::AtomicU64; GPU_GEN_CAUSES.len()] = [const { std::sync::atomic::AtomicU64::new(0) }; GPU_GEN_CAUSES.len()];
const GPU_GEN_CAUSES: [&str; 11] = [
    "given back to guest memory",
    "taken for the GPU",
    "placement changed",
    "promoted",
    "GPU image made",
    "GPU image dropped",
    "becomes a render target",
    "stencil alias changed",
    "becomes a storage image",
    "16-bit depth",
    "layers merged",
];

fn gpu_images_changed(why: usize) {
    GPU_GEN_WHY[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    GPU_IMAGES_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Generations of the images by address (4,096 buckets): a bucket moves when an image at an
/// address in it is added or removed (`map_insert`, `map_remove`) or a depth plane's newer image
/// changes (`depth_side_changed`). With GPU_IMAGES_GEN they hold
/// what a T#'s lookup finds (`Images::lookup` looks at its own address, and at another only
/// through the GPU-written images' stencil aliases).
static BASE_GENS: [std::sync::atomic::AtomicU32; 4096] = [const { std::sync::atomic::AtomicU32::new(0) }; 4096];

fn base_gen(base: u64) -> &'static std::sync::atomic::AtomicU32 {
    &BASE_GENS[((base >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize]
}

/// What reads of the depth plane at `base` find changed (`Images::newer_depth`).
fn depth_side_changed(base: u64) {
    base_gen(base).fetch_add(1, std::sync::atomic::Ordering::Release);
    LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// A sampled view's memo (`view_hit`, `Images::view`): it holds while the images at the T#'s
/// address (`base_gen`), the GPU-written images (`gpu_gen`) and the image's own tracked region
/// (`region`, None for images without one: GPU-written) keep their generations, and in its frame
/// unless textures are scrubbed. `stale`: made when the image's region was not known before its
/// lookup (a new image): good for that call only.
#[derive(Clone, Copy)]
struct ViewMemo {
    frame: u64,
    gpu_gen: u64,
    base_gen: u32,
    region: Option<&'static std::sync::atomic::AtomicU32>,
    region_gen: u32,
    stale: bool,
    view: hal::ImageView,
    image: hal::Image,
    used: UseStamp,
}

/// How often the CPU wrote a texture anew of late (`Images::rewritten`).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Rewrites {
    /// Re-uploads for CPU writes, each at most `GAP` frames after the one before.
    times: u32,
    /// The frame of the last one, and the one its write marks were last taken in at a use.
    last: u64,
    checked: u64,
}

impl Rewrites {
    const GAP: u64 = 60;

    /// A re-upload for CPU writes in `frame`.
    fn note(&mut self, frame: u64) {
        let on = frame.saturating_sub(self.last) <= Self::GAP;
        self.times = if on { self.times.saturating_add(1) } else { 1 };
        self.last = frame;
    }

    /// The CPU writes this texture again and again (a movie's planes, an atlas drawn by the CPU):
    /// its uses look for writes themselves. The scrubber comes by every few frames at best, and
    /// until then a use would show what the texture's memory held before.
    fn live(&self, frame: u64) -> bool {
        self.times >= 2 && frame.saturating_sub(self.last) <= Self::GAP
    }
}

#[test]
fn textures_written_again_and_again_are_live() {
    let mut r = Rewrites::default();
    r.note(100);
    assert!(!r.live(100));
    r.note(107);
    assert!(r.live(107) && r.live(107 + Rewrites::GAP) && !r.live(108 + Rewrites::GAP));
    // Streamed in once more much later: not live.
    r.note(900);
    assert!(!r.live(900));
}

/// A memo made for one call (stale) misses under its own reason (8), apart from the GPU-written
/// images' generation (3); a current one holds.
#[test]
fn a_memo_for_one_call_misses_apart_from_generation_moves() {
    use std::sync::atomic::Ordering::Acquire;
    let t = Tsharp { base: 0x7_7000_0000, ..Tsharp::decode(&[0; 8]) };
    let m = ViewMemo {
        frame: 5,
        gpu_gen: GPU_IMAGES_GEN.load(Acquire),
        base_gen: base_gen(t.base).load(Acquire),
        region: None,
        region_gen: 0,
        stale: false,
        view: hal::ImageView::default(),
        image: hal::Image::default(),
        used: UseStamp::new(5),
    };
    assert_eq!(m.miss(&t, 5, false), 0);
    assert_eq!(ViewMemo { stale: true, ..m }.miss(&t, 5, false), 8);
    assert_eq!(ViewMemo { gpu_gen: m.gpu_gen.wrapping_sub(1), ..m }.miss(&t, 5, false), 3);
    assert_eq!(m.miss(&t, 6, false), 2);
}

/// Memos of views onto a GPU-written image at the T#'s address under another key hold like the
/// image's own (`DS_MEMO_GPU_ALIAS=0`: made for one call, as before).
fn memo_gpu_alias() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MEMO_GPU_ALIAS").ok().as_deref() != Some("0"))
}

/// A texture's borrow counts in its address's bucket while it lasts; others' buckets stay empty.
#[test]
fn borrow_buckets_count_their_textures() {
    let t = Tsharp { base: 0x7_6543_2100, ..Tsharp::decode(&[0; 8]) };
    let b = borrow_bucket(t.base);
    let before = b.load(std::sync::atomic::Ordering::Acquire);
    b.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    assert_ne!(b.load(std::sync::atomic::Ordering::Acquire), 0);
    b.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    assert_eq!(b.load(std::sync::atomic::Ordering::Acquire), before);
    assert!(!maybe_borrowed(std::iter::empty()));
}

/// `DS_CMP_ALWAYS=1` (diagnosis): comparison samplers always pass (`ImageCache::sampler`).
fn cmp_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CMP_ALWAYS").ok().as_deref() == Some("1"))
}

impl ViewMemo {
    /// 0 when it holds for `t` in `frame`, else why not (`memo_note`'s kinds: 2 another frame,
    /// 3 the GPU-written images changed, 8 it was made for one call (stale), 7 an image at its
    /// address changed, 4 its region changed).
    fn miss(&self, t: &Tsharp, frame: u64, any_frame: bool) -> usize {
        use std::sync::atomic::Ordering::Acquire;
        if !(any_frame || self.frame == frame) {
            2
        } else if self.stale {
            8
        } else if self.gpu_gen != GPU_IMAGES_GEN.load(Acquire) {
            3
        } else if self.base_gen != base_gen(t.base).load(Acquire) {
            7
        } else if self.region.is_some_and(|g| g.load(Acquire) != self.region_gen) {
            4
        } else {
            0
        }
    }
}

/// Overwritten images given their guest bytes in the command stream (`Exec::reload_on_gpu`).
static OVERWRITE_IN_STREAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Reloads left to the CPU (`Images::gpu_reloads`): [only marked writes covered the image, depth or
/// no layout, a layout or parts of its own, not mapped whole].
static RELOAD_REFUSED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Fast clears and overwritten images pending (published at the end of
/// every `with`): draws check them without the lock while both are 0.
static PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `DS_TRACE_CLEARS=1` (diagnosis): fast clears made pending and applied, with the flip and
/// thread (`trace clears` lines).
pub(crate) static CLEAR_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// DS_TRACE_IMAGE=<hex base> (diagnosis): the base whose host images' making,
/// copies into, overwrites, reloads and drops are logged.
fn traced_image(base: u64) -> bool {
    static WATCH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let w = *WATCH.get_or_init(|| std::env::var("DS_TRACE_IMAGE").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0));
    // `DS_TRACE_IMAGE=overwritten`: the first image uploaded again after a buffer write covered
    // it (addresses move from run to run).
    w != 0 && base == w || TRACE_FIRST_OVERWRITTEN.load(std::sync::atomic::Ordering::Relaxed) == base && base != 0
}

/// `traced_image`'s base under `DS_TRACE_IMAGE=overwritten` (0: none yet).
static TRACE_FIRST_OVERWRITTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn trace_image_event(k: &ImageKey, what: std::fmt::Arguments) {
    crate::info!("images: trace {:#x} ({}x{}x{} {:?}): {what} at frame {} [{}]", k.base, k.width, k.height, k.layers, k.format, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed), std::thread::current().name().unwrap_or("?"));
}

pub fn trace_clears() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static FLIPS: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    CLEAR_PROBE.load(std::sync::atomic::Ordering::Relaxed)
        || *ON.get_or_init(|| std::env::var("DS_TRACE_CLEARS").is_ok_and(|v| v == "1"))
        || FLIPS.get_or_init(|| {
            let value = std::env::var("DS_TRACE_CLEARS_FLIPS").ok()?;
            let (a, b) = value.split_once(':')?;
            let (a, b) = (a.parse::<u64>().ok()?, b.parse::<u64>().ok()?);
            (a <= b && b - a <= 8).then_some((a, b))
        }).is_some_and(|(a, b)| {
            let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1;
            (a..=b).contains(&flip)
        })
}

/// Bisect the metadata handoff added upstream: bit 0 colour targets, bit 1 depth targets.
/// 3 is unchanged behaviour; 0 restores the old bind/resolve path, not a rendering fix.
fn meta_claim_kind(mask: u8, format: hal::Format) -> bool {
    mask & if is_depth(format) { 2 } else { 1 } != 0
}

pub(crate) fn meta_claim_enabled(format: hal::Format) -> bool {
    static MASK: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mask = *MASK.get_or_init(|| {
        // On Linux the colour handoff overexposed the scene (mean brightness of the saved
        // tunnel scene 0.60 with it, 0.07 without; depth handoff alone is fine), so Linux
        // claims depth only until the colour case is understood. Windows keeps upstream's 3.
        let default = if cfg!(unix) { 2 } else { 3 };
        let mask = std::env::var("DS_META_CLAIMS").ok().and_then(|v| v.parse::<u8>().ok()).filter(|&v| v <= 3).unwrap_or(default);
        crate::info!("images: metadata claim mask {mask} (1 colour, 2 depth; 3 upstream default, 2 the Linux default); claim rebind invalidation {}", meta_claim_rebind());
        mask
    });
    meta_claim_kind(mask, format)
}

/// Diagnostic candidate: use the attachment-binding generation protocol on a claim too.
/// The upstream claim updates NOTE_GEN but bypasses bind_clear_metadata's LOOKUP_GEN.
fn meta_claim_rebind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_META_CLAIM_REBIND").ok().as_deref() == Some("1"))
}

fn bind_claim_metadata(map: &mut std::collections::BTreeMap<u64, (ImageKey, [u32; 2])>, meta: u64, binding: (ImageKey, [u32; 2]), invalidate: bool) -> bool {
    if invalidate { bind_clear_metadata(map, meta, binding) } else { map.insert(meta, binding) != Some(binding) }
}

/// A pending fast clear: its metadata address, the value a fill gave it (None: a write of
/// unknown data), and the value of a fill that such a write replaced, kept aside for the use
/// (`merge_clear`). The block is read at the image's use: one code throughout is a later clear
/// (a fill kernel's other codes and CP DMA fills reach us only as unknown writes), anything else
/// is other data over the block, and the kept fill's clear stands (2026-11-18 night: the title
/// reuses metadata blocks an image no longer uses). The kept value lives in the entry, so it
/// moves and ends with it (2026-11-19: a table of its own outlived entries dropped elsewhere).
/// The fourth field: the layers whose metadata the writes covered, a bit a layer, for a layered
/// depth surface whose HTILE is laid out layer by layer (`meta_layer_bytes`); 0: the whole image.
pub type PendingClear = (u64, Option<u32>, Option<u32>, u128);

/// Bytes at the start of a surface's metadata that tell a fast clear's code when no fill gave it.
pub const CLEAR_SAMPLE: u64 = 64;

/// Two pending clears' layers together (0, the whole image, wins).
fn union_layers(a: u128, b: u128) -> u128 {
    if a == 0 || b == 0 { 0 } else { a | b }
}

/// A colour target's fast clear of code 0 as applied: the target's address, the clear words it
/// amounts to, the frame.
pub struct ZeroClear {
    base: u64,
    words: [u32; 2],
    frame: u64,
}

/// The colour code 0 stands for, as clear words: in a CMASK the CB_COLOR_CLEAR_WORD (`clear`) of
/// the target bound when its tiles are read, in DCC zero whatever they are.
pub fn zero_code_words(cmask: bool, clear: [u32; 2]) -> [u32; 2] {
    if cmask { clear } else { [0, 0] }
}

/// Whether a target at `base` bound now, for which code 0 means `words`, is owed the clear `c`
/// again. A clear applied before its target is bound (at a parallel run's start) takes the
/// metadata's kind and clear words from the last target that had the block, and transient memory
/// gives it to another: STAR WARS Galactic Racer's decal colour buffer (CMASK, cleared to
/// (0, 0, 0, 1)) got the (0, 0, 0, 0) of a DCC target that had its address before, which says
/// "under a black decal" everywhere: the compute-shaded scenery went black for one frame in 16
/// (2026-12-16). Only in the frame of the clear, and while a CMASK target was not drawn to since
/// (the entry goes then; so a CMASK target also takes a clear that went to another image, the
/// block's last one).
fn clear_owed(c: &ZeroClear, base: u64, cmask: bool, clear: [u32; 2], frame: u64) -> bool {
    c.frame == frame && if c.base == base { c.words != zero_code_words(cmask, clear) } else { cmask }
}

/// A fill of a block no target known has as metadata (`Images::note_loose_fill`).
#[derive(Clone, Copy)]
struct LooseFill {
    /// The word stored all over the block.
    word: u32,
    /// Its bytes.
    len: u64,
    /// `FRAMES` at the fill.
    frame: u64,
    /// A later write's range covers the block: what it holds is read when the fill is used.
    doubted: bool,
}

/// A fill a held executor recorded of a block no image was known to have as metadata: its own
/// until it commits (`Images::apply_held_fills`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeldFill {
    pub base: u64,
    pub len: u64,
    pub word: u32,
    /// As `LooseFill::doubted`.
    pub doubted: bool,
    /// The stretch stopped at a use of the block's image: nothing it recorded came after.
    pub waited: bool,
}

impl HeldFill {
    /// Adds `f` to `fills`, in the place of an earlier one of the same block.
    pub fn add(fills: &mut Vec<HeldFill>, f: HeldFill) {
        fills.retain(|x| x.base != f.base);
        fills.push(f);
    }

    /// The fills `writes` came after and may have changed.
    pub fn doubt(fills: &mut [HeldFill], writes: &[(u64, u64)]) {
        for f in fills {
            f.doubted |= writes.iter().any(|&(b, n)| f.base >= b && f.base < b.saturating_add(n));
        }
    }
}

#[cfg(test)]
#[test]
fn a_held_stretch_keeps_its_last_fill_of_each_block() {
    let f = |base, word| HeldFill { base, len: 0x1000, word, doubted: false, waited: false };
    let mut v = Vec::new();
    HeldFill::add(&mut v, f(0x10000, 0));
    HeldFill::add(&mut v, f(0x20000, 0));
    HeldFill::doubt(&mut v, &[(0x8000, 0x8001)]);
    assert_eq!(v.iter().map(|x| x.doubted).collect::<Vec<_>>(), [true, false], "only the block written over");
    HeldFill::add(&mut v, f(0x10000, 0x8080_8080));
    assert_eq!(v, [f(0x20000, 0), f(0x10000, 0x8080_8080)], "filled again: its word, no doubt");
}

impl LooseFill {
    /// Whether the fill may be of the frame recorded at `now`: `FRAMES` moves when a frame is
    /// shown, so also between a fill and the bind it is for.
    fn recent(&self, now: u64) -> bool {
        now.saturating_sub(self.frame) <= 1
    }
}

/// Notes a pending fast clear of `key` (its metadata at `meta`; `v` the value a fill gave,
/// None: a write of unknown data; `layers` the layers it covers, 0 all), replacing the one
/// pending but for its layers, which add up; a fill's value an unknown write replaces at the
/// same metadata is kept aside in the entry for its use.
pub fn merge_clear<S: std::hash::BuildHasher>(map: &mut std::collections::HashMap<ImageKey, PendingClear, S>, key: ImageKey, meta: u64, v: Option<u32>, layers: u128) {
    let prev = map.get(&key).copied();
    // (Layers that meet: either clear is the whole image's (0), or their masks overlap. A fill
    // kept aside answers only for the layers it filled: one layer's value must not clear another
    // layer an unknown write reached, the release review of 2026-11-19.)
    let meets = |pl: u128| pl == 0 || layers == 0 || pl & layers != 0;
    let kept = match (v, prev) {
        (None, Some((m, Some(old), _, pl))) if m == meta && meets(pl) => Some(old),
        (None, Some((m, None, kept, pl))) if m == meta && meets(pl) => kept,
        _ => None,
    };
    // A fill of another value than the pending one's over fewer layers than it pends: no one
    // value holds for them all, so none is taken (each run reads its own back when recorded).
    let covers = |pl: u128| layers == 0 || (pl != 0 && pl & !layers == 0);
    let v = match (v, prev) {
        (Some(x), Some((m, pv, _, pl))) if m == meta && pv != Some(x) && !covers(pl) => None,
        _ => v,
    };
    let layers = prev.map_or(layers, |e| union_layers(e.3, layers));
    map.insert(key, (meta, v, kept, layers));
}

/// Merges a pending clear `e` noted later (a held stretch's, a chunk's) into `map`: its own
/// fill or kept fill wins; with neither, it is an unknown write over what `map` holds. The
/// layers add up.
pub fn merge_pending<S: std::hash::BuildHasher>(map: &mut std::collections::HashMap<ImageKey, PendingClear, S>, key: ImageKey, e: PendingClear) {
    match e {
        (meta, None, None, layers) => merge_clear(map, key, meta, None, layers),
        // (The stretch's fill: with `merge_clear`'s layer rules, so that one value never answers
        // for layers another value filled: the release review of 2026-11-20.)
        (meta, Some(v), _, layers) => merge_clear(map, key, meta, Some(v), layers),
        (meta, None, kept, layers) => {
            let prev = map.get(&key).copied();
            // (The stretch's kept value answers only for its own layers: the map's layers pending
            // at that metadata must lie inside them.)
            let kept = match prev {
                Some((m, _, _, pl)) if m == meta && !(layers == 0 || (pl != 0 && pl & !layers == 0)) => None,
                _ => kept,
            };
            let layers = prev.map_or(layers, |p| union_layers(p.3, layers));
            map.insert(key, (meta, None, kept, layers));
        }
    }
}

/// The HTILE bytes a layer of a layered depth image takes (4 bytes an 8x8 tile), when its
/// layers' metadata is laid out one after another from the surface's metadata address: the
/// hardware addresses a slice's HTILE past the ones before it. The title binds every layer of
/// its shadow atlas (1024x1024, 80 layers) with the atlas's one address and clears a layer by
/// filling that layer's 64 KiB (2026-11-19: a fill of layer 0's cleared all 80 here, the
/// cached shadows of the others with it, and fills of the others cleared nothing: lights lost
/// their shadows for a frame, the menu's preview view making it happen often). Sizes whose
/// layers are whole 64 KiB blocks only (the ones measured); others keep whole-image clears.
pub fn meta_layer_bytes(k: &ImageKey) -> Option<u64> {
    // (`tune layer_clears 0` / `DS_LAYER_CLEARS=0`: whole-image clears, as before.)
    // (One mip level only: a mip-mapped array lays its levels' metadata out otherwise.)
    if !is_depth(k.format) || k.layers <= 1 || k.layers > 128 || k.levels != 1 || k.ty3d || !super::tune::layer_clears() {
        return None;
    }
    let s = k.width.div_ceil(8) as u64 * k.height.div_ceil(8) as u64 * 4;
    (s > 0 && s % (64 << 10) == 0).then_some(s)
}

/// The layers of a layered surface (metadata at `meta`, `per` bytes a layer, `layers`) whose
/// metadata starts inside [b, e) (`fill`: with its first dword inside), a bit a layer; 0: none.
fn layers_reached(meta: u64, per: u64, layers: u32, b: u64, e: u64, fill: bool) -> u128 {
    let mut mask = 0u128;
    for j in 0..layers.min(128) {
        let at = meta + j as u64 * per;
        if at >= b && at < e && (!fill || at + 4 <= e) {
            mask |= 1u128 << j;
        }
    }
    mask
}

/// The word of a metadata block whose first dwords `words` hold one byte value throughout, as
/// a fast clear leaves it (DCC codes 00, 40, 80, C0, 10, 20 and FF; HTILE 0 and all ones);
/// None: other data (`Exec::record_fast_clears`, CP DMA fills).
/// The word of an HTILE block whose first dwords `words` all hold it: HTILE states are whole
/// words (`htile_clears`; Astro Bot's depth clears fill 0xfffffff0), not byte codes.
pub fn uniform_htile(words: &[u32]) -> Option<u32> {
    let first = *words.first()?;
    words.iter().all(|&w| w == first).then_some(first)
}

pub fn uniform_word(words: &[u32]) -> Option<u32> {
    let first = *words.first()?;
    (first.to_le_bytes().iter().all(|&x| x == first as u8) && words.iter().all(|&w| w == first)).then_some(first)
}

#[cfg(test)]
mod clear_tests {
    use super::*;

    fn key(base: u64) -> ImageKey {
        ImageKey { base, format: hal::Format::R8_UNORM, width: 512, height: 512, layers: 1, levels: 1, ty3d: false, cube: false }
    }

    #[test]
    fn metadata_claim_controls_separate_colour_and_depth() {
        for (mask, colour, depth) in [(0, false, false), (1, true, false), (2, false, true), (3, true, true)] {
            assert_eq!(meta_claim_kind(mask, hal::Format::R16G16B16A16_SFLOAT), colour);
            assert_eq!(meta_claim_kind(mask, hal::Format::D32_SFLOAT_S8_UINT), depth);
        }
    }

    #[test]
    fn fractional_ui_clear_after_metadata_rebind() {
        // CPU offscreen model: 240x135 logical at 1.6 density, two moving UI rectangles.
        // Vulkan is deliberately not needed; exercise the real attachment memo invalidation
        // and pending-clear routing. Merely repainting the new rectangle leaves a trail.
        let mut a = key(0x1000); a.width = 384; a.height = 216;
        let mut b = a; b.width = 240; b.height = 135;
        let surface = Surface { base: a.base, format: a.format, width: a.width, height: a.height,
            layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None; 2], meta: 0x8000, cmask: false, clear: [0; 2] };
        let target = Target { key: a, image: hal::Image::default(), view: hal::ImageView::default(),
            used: UseStamp::new(0), format: a.format, width: a.width, height: a.height };
        let mut metadata = std::collections::BTreeMap::new();
        assert!(bind_clear_metadata(&mut metadata, surface.meta, (a, [0; 2])));
        tls(|m| { m.targets.insert(surface_key(&surface), target); });
        let mut pixels = vec![0u8; 384 * 216];
        for x in 32..64 { pixels[32 * 384 + x] = 255; }
        // A differently sized incarnation is bound between frames.
        assert!(bind_clear_metadata(&mut metadata, surface.meta, (b, [0; 2])));
        let cached = tls(|m| m.targets.get(&surface_key(&surface)).copied());
        assert!(cached.is_none(), "stale attachment would leave the clear routed to the other image");
        assert!(bind_clear_metadata(&mut metadata, surface.meta, (a, [0; 2])));
        let mut pending = std::collections::HashMap::new();
        merge_clear(&mut pending, metadata[&surface.meta].0, surface.meta, Some(0), 0);
        if pending.remove(&a).is_some() { pixels.fill(0); }
        for x in 48..80 { pixels[48 * 384 + x] = 255; }
        assert!(pixels[32 * 384 + 32..32 * 384 + 64].iter().all(|v| *v == 0));
        assert!(pixels[48 * 384 + 48..48 * 384 + 80].iter().all(|v| *v == 255));
        let generation = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
        assert!(!bind_clear_metadata(&mut metadata, surface.meta, (a, [0; 2])));
        assert_eq!(LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire), generation);
        // Same image with different clear words must invalidate too.
        assert!(bind_clear_metadata(&mut metadata, surface.meta, (a, [1; 2])));
        // Upstream's new claim path can change the binding without expiring a cached target.
        // The opt-in rebind candidate follows the existing attachment protocol instead.
        tls(|m| { m.targets.insert(surface_key(&surface), target); });
        assert!(bind_claim_metadata(&mut metadata, surface.meta, (b, [0; 2]), false));
        assert!(tls(|m| m.targets.contains_key(&surface_key(&surface))));
        assert!(bind_claim_metadata(&mut metadata, surface.meta, (a, [0; 2]), true));
        assert!(tls(|m| m.targets.get(&surface_key(&surface)).is_none()));
        assert_eq!(metadata[&surface.meta], (a, [0; 2]));
    }

    #[test]
    fn a_clear_takes_the_words_of_the_target_that_uses_it() {
        const ALPHA: [u32; 2] = [0xff00_0000, 0];
        // Read as the DCC of the block's last target, used as the CMASK of the next.
        let c = ZeroClear { base: 0x1000, words: zero_code_words(false, ALPHA), frame: 7 };
        assert!(clear_owed(&c, 0x1000, true, ALPHA, 7));
        assert!(!clear_owed(&c, 0x1000, false, ALPHA, 7), "DCC's zero is zero whatever the words");
        assert!(!clear_owed(&c, 0x1000, true, [0, 0], 7), "the same colour is there already");
        assert!(!clear_owed(&c, 0x1000, true, ALPHA, 8), "an earlier frame's clear");
        // It went to the image that had the block before.
        assert!(clear_owed(&c, 0x2000, true, [0, 0], 7));
        assert!(!clear_owed(&c, 0x2000, false, [0, 0], 7), "a DCC target may have been drawn to since");
    }

    #[test]
    fn others_room_only_when_it_fits() {
        const GIB: u64 = 1 << 30;
        // (This RTX 4090: others ~6 GB beside ours ~11 of 24: the room as before.)
        assert_eq!(others_room(6 * GIB, 11 * GIB, 24 * GIB), Some(18 * GIB));
        // (Issue #5's 12 GB card: others counted at 11.7 and 38 GB beside ours ~5.8: not taken.)
        assert_eq!(others_room(11 * GIB + 700 * (1 << 20), 5 * GIB + 800 * (1 << 20), 12 * GIB), None);
        assert_eq!(others_room(38 * GIB, 5 * GIB, 12 * GIB), None);
        // (Exactly full still counts; one byte more does not.)
        assert_eq!(others_room(4 * GIB, 8 * GIB, 12 * GIB), Some(8 * GIB));
        assert_eq!(others_room(4 * GIB + 1, 8 * GIB, 12 * GIB), None);
        assert_eq!(others_room(u64::MAX, 1, 12 * GIB), None);
    }

    #[test]
    fn others_taken_holds_against_our_overshoot() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let (margin, heap24, heap12) = (512 * MIB, 24 * GIB + 142 * MIB, 12 * GIB + 115 * MIB);
        // (2026-11-02's case: others 7.8 GB really resident, ours past their limit at 20 GB:
        // still taken, the room kept.)
        let floor24 = 11 * GIB + 700 * MIB;
        assert_eq!(others_taken(7 * GIB + 800 * MIB, 20 * GIB, heap24, margin, floor24), Some(heap24 - 7 * GIB - 800 * MIB));
        // (This PC tonight: others 6.1 GB beside ours 11: taken as before.)
        assert!(others_taken(6 * GIB + 100 * MIB, 11 * GIB, heap24, margin, floor24).is_some());
        // (dwm's leak, others counted at 22 GB: not taken; the floor's eviction cost hitches.)
        assert_eq!(others_taken(22 * GIB, 11 * GIB, heap24, margin, floor24), None);
        // (Issue #5's 12 GB card: 11.7 and 38 GB counted beside ours 5.8: not taken.)
        let floor12 = 5 * GIB + 600 * MIB;
        assert_eq!(others_taken(11 * GIB + 700 * MIB, 5 * GIB + 800 * MIB, heap12, margin, floor12), None);
        assert_eq!(others_taken(38 * GIB, 5 * GIB + 800 * MIB, heap12, margin, floor12), None);
        // (A small real count on that card: taken.)
        assert!(others_taken(GIB, 6 * GIB, heap12, margin, floor12).is_some());
    }

    #[test]
    fn uniform_words() {
        assert_eq!(uniform_word(&[0x4040_4040; 16]), Some(0x4040_4040));
        assert_eq!(uniform_word(&[0; 16]), Some(0));
        assert_eq!(uniform_word(&[u32::MAX; 1]), Some(u32::MAX));
        assert_eq!(uniform_word(&[0x3F80_0000; 16]), None);
        let mut w = [0x8080_8080u32; 16];
        w[9] = 0x8080_8000;
        assert_eq!(uniform_word(&w), None);
        assert_eq!(uniform_word(&[]), None);
    }

    #[test]
    fn fill_kept_aside() {
        let mut m: HashMap<ImageKey, PendingClear> = HashMap::default();
        let k = key(0x7_0000_0000);
        // A fill, then other data over the block: the write replaces it, the fill's value kept.
        merge_clear(&mut m, k, 0x2000, Some(0), 0);
        merge_clear(&mut m, k, 0x2000, None, 0);
        assert_eq!(m.get(&k), Some(&(0x2000, None, Some(0), 0)));
        // More unknown writes keep it.
        merge_clear(&mut m, k, 0x2000, None, 0);
        assert_eq!(m.get(&k), Some(&(0x2000, None, Some(0), 0)));
        // A later fill takes the place of the one kept aside.
        merge_clear(&mut m, k, 0x2000, Some(u32::MAX), 0);
        assert_eq!(m.get(&k), Some(&(0x2000, Some(u32::MAX), None, 0)));
        // An unknown write with no fill before keeps nothing aside; nor does one at other
        // metadata (the image rendered with another block).
        let k2 = key(0x7_0010_0000);
        merge_clear(&mut m, k2, 0x3000, None, 0);
        assert_eq!(m.get(&k2), Some(&(0x3000, None, None, 0)));
        merge_clear(&mut m, k, 0x2800, None, 0);
        assert_eq!(m.get(&k), Some(&(0x2800, None, None, 0)));
        // Taken (used or dropped), nothing stays behind for a later unknown write.
        m.remove(&k);
        merge_clear(&mut m, k, 0x2000, None, 0);
        assert_eq!(m.get(&k), Some(&(0x2000, None, None, 0)));
    }

    #[test]
    fn held_entries_merge() {
        let k = key(0x7_0020_0000);
        // A stretch that filled v1 and then wrote other data, over a committed fill v0: v1 kept.
        let mut c: HashMap<ImageKey, PendingClear> = HashMap::default();
        merge_clear(&mut c, k, 0x4000, Some(0x40), 0);
        let mut h: HashMap<ImageKey, PendingClear> = HashMap::default();
        merge_clear(&mut h, k, 0x4000, Some(0x80), 0);
        merge_clear(&mut h, k, 0x4000, None, 0);
        merge_pending(&mut c, k, h[&k]);
        assert_eq!(c.get(&k), Some(&(0x4000, None, Some(0x80), 0)));
        // A stretch that only wrote other data over a committed fill: the committed one kept.
        let mut c: HashMap<ImageKey, PendingClear> = HashMap::default();
        merge_clear(&mut c, k, 0x4000, Some(0x40), 0);
        merge_pending(&mut c, k, (0x4000, None, None, 0));
        assert_eq!(c.get(&k), Some(&(0x4000, None, Some(0x40), 0)));
        // A stretch's own fill wins.
        merge_pending(&mut c, k, (0x4000, Some(0xC0), None, 0));
        assert_eq!(c.get(&k), Some(&(0x4000, Some(0xC0), None, 0)));
    }

    /// An array drawn a layer at a time is one image that grows, not an image a layer.
    #[test]
    fn colour_arrays_grow() {
        let k = |layers, format| ImageKey { base: 0x1000, format, width: 260, height: 260, layers, levels: 1, ty3d: false, cube: false };
        let (srgb, unorm, r16) = (hal::Format::B8G8R8A8_SRGB, hal::Format::B8G8R8A8_UNORM, hal::Format::R16_UNORM);
        let at = [(k(1, srgb), true), (k(2, srgb), true)];
        assert_eq!(array_to_grow(at.iter().copied(), &k(3, srgb)), Some(k(2, srgb)));
        // Enough layers already, also through a view of the same texel size.
        assert_eq!(array_to_grow(at.iter().copied(), &k(2, srgb)), None);
        assert_eq!(array_to_grow(at.iter().copied(), &k(1, unorm)), None);
        assert_eq!(array_to_grow(at.iter().copied(), &k(3, unorm)), Some(k(2, srgb)));
        // Another texel size, another size, or an image only the CPU filled: none to grow.
        assert_eq!(array_to_grow(at.iter().copied(), &k(3, r16)), None);
        assert_eq!(array_to_grow(at.iter().copied(), &ImageKey { width: 132, ..k(3, srgb) }), None);
        assert_eq!(array_to_grow([(k(1, srgb), false)].into_iter(), &k(2, srgb)), None);
    }

    #[test]
    fn layer_clears() {
        // The shadow atlas: 1024x1024 D32, 80 layers, 64 KiB of HTILE a layer.
        let atlas = ImageKey { base: 0x10_ab90_0000, format: hal::Format::D32_SFLOAT, width: 1024, height: 1024, layers: 80, levels: 1, ty3d: false, cube: false };
        let per = meta_layer_bytes(&atlas).unwrap();
        assert_eq!(per, 0x10000);
        let m = 0x10_0820_0000u64;
        // Layer 0's fill reaches layer 0 alone, layer 5's layer 5, the 4 layers of a cascade map
        // all 4.
        assert_eq!(layers_reached(m, per, 80, m, m + per, true), 1);
        assert_eq!(layers_reached(m, per, 80, m + 5 * per, m + 6 * per, true), 1 << 5);
        assert_eq!(layers_reached(m, per, 4, m, m + 4 * per, true), 0xF);
        // A fill ending inside a layer's first dword does not reach it.
        assert_eq!(layers_reached(m, per, 80, m + per - 8, m + per + 2, true), 0);
        // One layer image and colour images: whole-image clears.
        assert_eq!(meta_layer_bytes(&ImageKey { layers: 1, ..atlas }), None);
        assert_eq!(meta_layer_bytes(&ImageKey { format: hal::Format::R16G16B16A16_SFLOAT, ..atlas }), None);
        // Pending layers add up; a whole-image clear wins.
        let mut c: HashMap<ImageKey, PendingClear> = HashMap::default();
        merge_clear(&mut c, atlas, m, Some(0), 1);
        merge_clear(&mut c, atlas, m, Some(0), 1 << 5);
        assert_eq!(c[&atlas].3, 1 | 1 << 5);
        merge_pending(&mut c, atlas, (m, Some(0), None, 0));
        assert_eq!(c[&atlas].3, 0);
        // A mip-mapped depth array: whole-image clears (its levels' metadata lies otherwise).
        assert_eq!(meta_layer_bytes(&ImageKey { levels: 2, ..atlas }), None);
    }

    /// Fills of layers keep their values to their layers: a value kept aside answers only for
    /// the layers it filled, and fills of other values over other layers take none.
    #[test]
    fn layer_merges() {
        let atlas = ImageKey { base: 0x10_ab90_0000, format: hal::Format::D32_SFLOAT, width: 1024, height: 1024, layers: 80, levels: 1, ty3d: false, cube: false };
        let m = 0x10_0820_0000u64;
        let mut c: HashMap<ImageKey, PendingClear> = HashMap::default();
        // Layer 3 filled, then an unknown write reaching layer 5 only: layer 3's value is not
        // kept for it.
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_clear(&mut c, atlas, m, None, 1 << 5);
        assert_eq!(c[&atlas], (m, None, None, 1 << 3 | 1 << 5));
        // An unknown write over the filled layer keeps the fill aside.
        c.clear();
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_clear(&mut c, atlas, m, None, 1 << 3);
        assert_eq!(c[&atlas], (m, None, Some(0), 1 << 3));
        // Two layers filled with other values: no one value for both.
        c.clear();
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_clear(&mut c, atlas, m, Some(u32::MAX), 1 << 5);
        assert_eq!(c[&atlas], (m, None, None, 1 << 3 | 1 << 5));
        // The same value, or a later fill over every pending layer: that value.
        c.clear();
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_clear(&mut c, atlas, m, Some(0), 1 << 5);
        assert_eq!(c[&atlas], (m, Some(0), None, 1 << 3 | 1 << 5));
        merge_clear(&mut c, atlas, m, Some(u32::MAX), 1 << 3 | 1 << 5 | 1 << 7);
        assert_eq!(c[&atlas], (m, Some(u32::MAX), None, 1 << 3 | 1 << 5 | 1 << 7));
        // A layer's unknown write, then its fill, then another layer's: no one value (each run
        // reads its own back when recorded: a flush at the use, never another layer's value).
        // (Since 2026-11-21 callers note a fill's own range as the fill alone,
        // `note_meta_writes_but_fill`: per-layer fills of one value merge as just above.)
        c.clear();
        merge_clear(&mut c, atlas, m, None, 1 << 3);
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_clear(&mut c, atlas, m, None, 1 << 5);
        merge_clear(&mut c, atlas, m, Some(0), 1 << 5);
        assert_eq!(c[&atlas], (m, None, None, 1 << 3 | 1 << 5));
        // A held stretch's fill of another value over another layer: no one value either.
        c.clear();
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_pending(&mut c, atlas, (m, Some(u32::MAX), None, 1 << 5));
        assert_eq!(c[&atlas], (m, None, None, 1 << 3 | 1 << 5));
        // A stretch's kept value answers only where it covers the map's pending layers.
        c.clear();
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_pending(&mut c, atlas, (m, None, Some(u32::MAX), 1 << 5));
        assert_eq!(c[&atlas], (m, None, None, 1 << 3 | 1 << 5));
        c.clear();
        merge_clear(&mut c, atlas, m, Some(0), 1 << 3);
        merge_pending(&mut c, atlas, (m, None, Some(u32::MAX), 1 << 3 | 1 << 5));
        assert_eq!(c[&atlas], (m, None, Some(u32::MAX), 1 << 3 | 1 << 5));
    }
}

/// Whether any fast clear or overwrite reload is pending.
pub fn any_pending() -> bool {
    PENDING.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// The images with a fast clear or an overwrite reload pending (published
/// by `with`), and its generation.
static PENDING_SET: Mutex<Option<std::sync::Arc<super::fx::Set<ImageKey>>>> = Mutex::new(None);
static PENDING_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static PENDING_TLS: std::cell::RefCell<(u64, std::sync::Arc<super::fx::Set<ImageKey>>)> = std::cell::RefCell::new((u64::MAX, std::sync::Arc::new(Default::default())));
}

/// The metadata addresses fast clears are pending on (`pending_meta_hit`), published with
/// `PENDING_SET`.
static PENDING_META_SET: Mutex<Option<std::sync::Arc<super::fx::Set<u64>>>> = Mutex::new(None);

thread_local! {
    static PENDING_META_TLS: std::cell::RefCell<(u64, std::sync::Arc<super::fx::Set<u64>>)> = std::cell::RefCell::new((u64::MAX, std::sync::Arc::new(Default::default())));
}

/// Fast clears a target took over from another image sharing its metadata (`Images::claim_meta`):
/// [the cache's, a held executor's own].
pub static META_CLAIMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a fast clear is pending on metadata `meta` under any image (without the cache's lock).
pub fn pending_meta_hit(meta: u64) -> bool {
    if meta == 0 || !any_pending() {
        return false;
    }
    let g = PENDING_GEN.load(std::sync::atomic::Ordering::Acquire);
    PENDING_META_TLS.with(|t| {
        let mut t = t.borrow_mut();
        if t.0 != g {
            *t = (g, PENDING_META_SET.lock().clone().unwrap_or_default());
        }
        t.1.contains(&meta)
    })
}

/// Whether any of `keys` has a fast clear or an overwrite reload pending
/// (`clears_pending || overwrites_pending` without the cache's lock).
pub fn pending_hit(keys: &[ImageKey]) -> bool {
    if !any_pending() {
        return false;
    }
    let g = PENDING_GEN.load(std::sync::atomic::Ordering::Acquire);
    PENDING_TLS.with(|t| {
        let mut t = t.borrow_mut();
        if t.0 != g {
            *t = (g, PENDING_SET.lock().clone().unwrap_or_default());
        }
        keys.iter().any(|k| t.1.contains(k))
    })
}

type SurfaceKey = (u64, i32, u32, u32, u32, u32, bool, u32, u32, u64, u64, [u32; 2]);

fn surface_key(s: &Surface) -> SurfaceKey {
    (s.base, s.format.as_raw(), s.width, s.height, s.layers, s.levels, s.ty3d, s.mip, s.slice, s.stencil_base, s.meta, s.clear)
}

/// Register a target's clear-metadata binding. Attachment and fixed-draw memos must not
/// hide a later rebind after another layout/image used the same metadata allocation.
/// NOTE_GEN alone invalidates write notes, not those attachment lookups.
pub(crate) static METADATA_REBINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn bind_clear_metadata(map: &mut std::collections::BTreeMap<u64, (ImageKey, [u32; 2])>, meta: u64, binding: (ImageKey, [u32; 2])) -> bool {
    let previous = map.insert(meta, binding);
    if previous == Some(binding) { return false; }
    if previous.is_some() {
        METADATA_REBINDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        if trace_clears() {
            crate::info!("trace clears: metadata {meta:#x} rebound from {:?} to {:?}; attachment memos invalidated", previous, binding);
        }
    }
    true
}

/// Entries the memos of T# lookups hold before they are emptied (the
/// per-thread `Tls::keys` and `Tls::views`, the cache's `key_memo` and
/// `view_memo`); they are made with room for that many, so an insert never
/// grows them. Growing one rehashed it under the cache's lock: 1-6 ms on
/// one recording thread while every other one waited for that lock (the
/// vista's stalled graphics runs; FINDINGS.md 2026-11-09). Their entries
/// are T#s, whose words change as the title streams (the memos filled to
/// this cap within minutes).
const MEMO_CAP: usize = 1 << 16;

/// A T#'s words as the memos of T# lookups key it: without the hardware LOD
/// statistics' fields (word 5 bit 25, LOD_HDW_CNT_EN; word 6 bits 0..7, the
/// counter bank: `lodstats`), which the title's streamer changes every frame
/// for the textures it lends banks to and which neither the image nor its
/// view depends on (each preparation reads them from the T# itself). Keyed
/// with them, 98% of the T#s new to a thread's memo at the vista differed
/// from one it held only there (~190 a flip; in-run x1.013, FINDINGS.md
/// 2026-11-09).
#[inline]
fn memo_raw(t: &Tsharp) -> [u32; 8] {
    let mut r = t.raw;
    r[5] &= !(1 << 25);
    r[6] &= !0xFF;
    r
}

/// `memo_raw` for a view as `want` (`Images::view_as`), in the bits it leaves out: a 2D texture's
/// own view handed to a program that declares a 2D array reads as anything (Wolverine's sparks
/// were plain squares, 2026-12-17).
#[inline]
fn view_key(t: &Tsharp, want: Option<hal::ViewDim>) -> [u32; 8] {
    let mut r = memo_raw(t);
    r[6] |= want.map_or(0, |d| d as u32 + 1);
    r
}

#[cfg(test)]
#[test]
fn a_view_of_another_dimension_has_its_own_memo() {
    let t = Tsharp::decode(&[0x1234, 0, 0, 9 << 28, 0, 1 << 25, 0x1FF, 0]);
    assert_eq!(view_key(&t, None), memo_raw(&t));
    let keys = [view_key(&t, None), view_key(&t, Some(hal::ViewDim::D2)), view_key(&t, Some(hal::ViewDim::D2Array))];
    assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2]);
}

/// A memo of T# lookups made with room for MEMO_CAP entries.
fn memo_map<K, V>() -> HashMap<K, V> {
    memo_map_of(MEMO_CAP)
}

fn memo_map_of<K, V>(cap: usize) -> HashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, Default::default())
}

/// The per-thread memos' cap (`Tls::keys`, `Tls::views`): with the LOD
/// statistics' fields out of their keys they hold a thread's live T#s;
/// 4,096 and 65,536 measured level at the vista (FINDINGS.md 2026-11-09),
/// this one a quarter of the latter's memory a thread.
const TLS_MEMO_CAP: usize = 1 << 14;

fn tls_cap() -> usize {
    TLS_MEMO_CAP
}

/// Per-thread memos of the lookups every draw repeats (the recording
/// threads of a parallel run all wanted the cache's one lock, which made
/// every draw step 1.5-2x slower with three workers). Keys, targets, depth
/// growth and GPU-written bases hold while LOOKUP_GEN does (`gen`); views
/// also need the frame and the tracker's generation (`view`'s refresh);
/// samplers are never dropped.
#[derive(Default)]
struct Tls {
    lookup_gen: u64,
    /// The cap `keys` and `views` were made with (`tls_cap`).
    cap: usize,
    /// Resolved keys with the generations they hold for (GPU_IMAGES_GEN, the T#'s `base_gen`).
    keys: HashMap<([u32; 8], bool), (Option<ImageKey>, u64, u32)>,
    targets: HashMap<SurfaceKey, Target>,
    grows: HashMap<(u64, u32, u32, i32, u32), Option<ImageKey>>,
    merges: HashMap<ImageKey, Option<ImageKey>>,
    /// Of the published GPU-written bases (`GPU_BASES_GEN`, kept in `gpu_base_gen`).
    gpu_base: HashMap<u64, bool>,
    gpu_base_gen: u64,
    depth_feed: HashMap<u64, bool>,
    views: HashMap<[u32; 8], ViewMemo>,
    samplers: HashMap<([u32; 4], bool, u32), hal::Sampler>,
}

/// The PC settings' texture filtering: 0 the title's own, otherwise the anisotropy (8, 16) its
/// mipmapped surface samplers get (new samplers from the next bind; `pcsettings::apply`).
pub static ANISO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

thread_local! {
    static TLS: std::cell::RefCell<Tls> = std::cell::RefCell::new(Tls { cap: tls_cap(), keys: memo_map_of(tls_cap()), views: memo_map_of(tls_cap()), ..Tls::default() });
}

/// `f` on this thread's memos, those valid for one LOOKUP_GEN emptied if
/// it moved.
fn tls<R>(f: impl FnOnce(&mut Tls) -> R) -> R {
    TLS.with(|t| {
        let mut t = t.borrow_mut();
        let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
        if t.lookup_gen != g {
            t.lookup_gen = g;
            t.targets.clear();
            t.grows.clear();
            t.merges.clear();
            t.depth_feed.clear();
        }
        f(&mut t)
    })
}

/// Memo statistics (DS_PROFILE_GPU; `profile report`): view lookups [hit,
/// not memoized, other frame, image-cache generation moved, write-tracking
/// generation moved], key lookups [hit, miss], and the generations at the
/// last `profile reset` [lookup, tracking].
/// [7]: views missed as an image at their address changed (split from [3]); [8]: as their memo
/// was made for one call only (`ViewMemo::stale`, split from [3]).
static MEMO_STATS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
static GPU_GEN_AT_RESET: [std::sync::atomic::AtomicU64; GPU_GEN_CAUSES.len()] = [const { std::sync::atomic::AtomicU64::new(0) }; GPU_GEN_CAUSES.len()];
static MEMO_GENS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static TRACK_WHY_AT_RESET: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn memo_note(k: usize) {
    if super::exec::profiling_on() {
        MEMO_STATS[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Clears the memo statistics (`profile reset`).
pub fn reset_memo_stats() {
    for c in MEMO_STATS.iter().chain(ONE_CALL.iter()) {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    super::exec::reset_locked_binds();
    MEMO_GENS[0].store(LOOKUP_GEN.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
    MEMO_GENS[1].store(super::track::GEN.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
    for (r, c) in TRACK_WHY_AT_RESET.iter().zip(super::track::GEN_WHY.iter()) {
        r.store(c.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
    }
    for (r, c) in GPU_GEN_AT_RESET.iter().zip(GPU_GEN_WHY.iter()) {
        r.store(c.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
    }
}

/// One profile line on the per-thread memos.
/// View memos made for one call (`view_as`), by why no tracked image was found: [the T# has no
/// key, no image under its key, the key's image is gone, the view is of another image than the
/// GPU-written one at the key (exact), than the GPU-written one an alias or depth lookup named,
/// than the CPU-uploaded one at the key, a texture the CPU rewrites often (`rewritten` live), its
/// tracked region another than before the lookup].
static ONE_CALL: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

pub fn memo_stats_line() -> String {
    let s: Vec<u64> = MEMO_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    format!(
        "    image memos: views hit {}, missed {} (not memoized {}, other frame {}, GPU-written images changed {}, made for one call (no tracked region known: aliases, new images) {} (no key, none under it, its image gone, another than the GPU-written one at the key, than the GPU-written one an alias named, than the uploaded one at the key, CPU-rewritten texture, region changed: {:?}), an image at the address changed {}, write tracking changed {}); GPU-written images' generation moved by: {}; keys hit {}, missed {}; generations since reset: image cache {}, write tracking {} (forced dirty, page not writable, CPU write fault, host write, GPU write, remap: {:?})\n",
        s[0],
        s[1] + s[2] + s[3] + s[4] + s[7] + s[8],
        s[1],
        s[2],
        s[3],
        s[8],
        ONE_CALL.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)),
        s[7],
        s[4],
        GPU_GEN_CAUSES
            .iter()
            .zip(GPU_GEN_WHY.iter().zip(GPU_GEN_AT_RESET.iter()))
            .map(|(w, (c, r))| (w, c.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(r.load(std::sync::atomic::Ordering::Relaxed))))
            .filter(|&(_, n)| n > 0)
            .map(|(w, n)| format!("{w} {n}"))
            .collect::<Vec<String>>()
            .join(", "),
        s[5],
        s[6],
        LOOKUP_GEN.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(MEMO_GENS[0].load(std::sync::atomic::Ordering::Relaxed)),
        super::track::GEN.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(MEMO_GENS[1].load(std::sync::atomic::Ordering::Relaxed)),
        super::track::GEN_WHY.iter().zip(TRACK_WHY_AT_RESET.iter()).map(|(c, r)| c.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(r.load(std::sync::atomic::Ordering::Relaxed))).collect::<Vec<u64>>()
    )
}

/// `Images::view_as` from this thread's memo (sampled views only).
pub fn view_hit(t: &Tsharp, want: Option<hal::ViewDim>, frame: u64) -> Option<(hal::ImageView, hal::Image)> {
    #[cfg(target_os = "linux")]
    debug_assert!(!super::vk::image_export::active(), "Vulkan image memo access during native handoff");
    let any_frame = scrubbing();
    let e = tls(|m| m.views.get(&view_key(t, want)).copied());
    let k = e.map_or(1, |e| e.miss(t, frame, any_frame));
    memo_note(k);
    if k == 1 && tsharp_diff_on() {
        tsharp_diff(t);
    }
    if k == 0 {
        e.map(|e| {
            e.used.stamp(frame);
            (e.view, e.image)
        })
    } else {
        None
    }
}

thread_local! {
    /// The views `Images::dummy_view` gave this thread, by number class and dimension (made once,
    /// never dropped).
    static DUMMY_VIEWS: std::cell::RefCell<[[Option<hal::ImageView>; 5]; 3]> = const { std::cell::RefCell::new([[None; 5]; 3]) };
}

/// The dimension of the view bound for an image without a texture, whose program declares `dim`.
fn dummy_dim(dim: rdna::translate::ImageDim) -> hal::ViewDim {
    use rdna::translate::ImageDim as D;
    match dim {
        D::D1 | D::D2 | D::D2Msaa => hal::ViewDim::D2,
        D::D1Array | D::D2Array | D::D2MsaaArray => hal::ViewDim::D2Array,
        D::Cube => hal::ViewDim::Cube,
        D::CubeArray => hal::ViewDim::CubeArray,
        D::D3 | D::D3OrD2 => hal::ViewDim::D3,
    }
}

/// `Images::dummy_view` from this thread's memo.
pub fn dummy_hit((dim, class): (rdna::translate::ImageDim, rdna::translate::NumClass)) -> Option<hal::ImageView> {
    DUMMY_VIEWS.with(|c| c.borrow()[class as usize][dummy_dim(dim) as usize])
}

/// `DS_TSHARP_DIFF=1` (diagnosis): a T# this thread's view memo did not
/// hold is compared with the last one it saw at the same base address; the
/// dwords that differ are counted (`tsharp_diff_line`) and the first 24
/// pairs logged: which T# words the title changes for one texture.
fn tsharp_diff_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TSHARP_DIFF").ok().as_deref() == Some("1"))
}

/// [misses, misses with an earlier T# at the base, then per dword the
/// misses where it differed].
static TSHARP_DIFF: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
/// The bits that differed, per dword (OR of the pairs' XORs).
static TSHARP_XOR: [std::sync::atomic::AtomicU32; 8] = [const { std::sync::atomic::AtomicU32::new(0) }; 8];

thread_local! {
    static LAST_AT_BASE: std::cell::RefCell<HashMap<u64, [u32; 8]>> = std::cell::RefCell::new(HashMap::default());
}

fn tsharp_diff(t: &Tsharp) {
    use std::sync::atomic::Ordering::Relaxed;
    TSHARP_DIFF[0].fetch_add(1, Relaxed);
    let before = LAST_AT_BASE.with(|m| m.borrow_mut().insert(t.base, t.raw));
    let Some(b) = before.filter(|b| *b != t.raw) else { return };
    TSHARP_DIFF[1].fetch_add(1, Relaxed);
    for i in 0..8 {
        if b[i] != t.raw[i] {
            TSHARP_DIFF[2 + i].fetch_add(1, Relaxed);
            TSHARP_XOR[i].fetch_or(b[i] ^ t.raw[i], Relaxed);
        }
    }
    // Pairs that differ only in dwords 5-7 (the first 24 of them too).
    static LOGGED_HI: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if b[..5] == t.raw[..5] && LOGGED_HI.fetch_add(1, Relaxed) < 24 {
        let w = |r: &[u32; 8]| r.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ");
        crate::info!("images: T# at {:#x} changed in dwords 5-7: [{}] -> [{}]", t.base, w(&b), w(&t.raw));
    }
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, Relaxed) < 24 {
        let w = |r: &[u32; 8]| r.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ");
        crate::info!("images: T# at {:#x} changed: [{}] -> [{}]", t.base, w(&b), w(&t.raw));
    }
}

/// The T# change census (`DS_TSHARP_DIFF`; "" when off).
pub fn tsharp_diff_line() -> String {
    if !tsharp_diff_on() {
        return String::new();
    }
    use std::sync::atomic::Ordering::Relaxed;
    let v: Vec<u64> = TSHARP_DIFF.iter().map(|c| c.load(Relaxed)).collect();
    let x: Vec<String> = TSHARP_XOR.iter().map(|c| format!("{:08x}", c.load(Relaxed))).collect();
    format!("    T#s new to a thread's view memo (`DS_TSHARP_DIFF`): {}, {} of them another T# at a base seen before; differing dwords 0-7: {:?}; bits that differed: [{}]\n", v[0], v[1], &v[2..], x.join(" "))
}

/// The part of a sampler's key the PC settings decide: the texture filtering's anisotropy and the
/// surfaces' extra level-of-detail bias below the title's render size (`upscale::mip_bias`, 1/16
/// steps) above it.
fn sampler_key_extra() -> u32 {
    let aniso = ANISO.load(std::sync::atomic::Ordering::Relaxed) as u32;
    let bias16 = super::upscale::mip_bias16();
    aniso | ((bias16 as u32 & 0xff) << 8)
}

/// The title's own biases on its surface textures' samplers, counted over the first 512 made and
/// logged once (diagnosis: whether its samplers already sharpen for its own TAA's upscale).
fn note_title_bias(bias: f32) {
    static SEEN: parking_lot::Mutex<(u32, Vec<(i32, u32)>)> = parking_lot::Mutex::new((0, Vec::new()));
    let mut g = SEEN.lock();
    if g.0 >= 512 {
        return;
    }
    g.0 += 1;
    let q = (bias * 16.0).round() as i32;
    match g.1.iter_mut().find(|(v, _)| *v == q) {
        Some((_, n)) => *n += 1,
        None => g.1.push((q, 1)),
    }
    if g.0 == 512 {
        let mut v = g.1.clone();
        v.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let list: Vec<String> = v.iter().take(8).map(|(b, n)| format!("{:+.2} x{n}", *b as f32 / 16.0)).collect();
        crate::info!("samplers: the title's own biases on its first 512 surface samplers: {}", list.join(", "));
    }
}

/// `Images::sampler` from this thread's memo.
pub fn sampler_hit(s: [u32; 4], compare: bool) -> Option<hal::Sampler> {
    sampler_hit_floored(s, compare, 0)
}

/// `Images::sampler_floored` from this thread's memo.
pub fn sampler_hit_floored(s: [u32; 4], compare: bool, floor: u8) -> Option<hal::Sampler> {
    let extra = sampler_key_extra() | (floor as u32) << 24;
    tls(|m| m.samplers.get(&(s, compare, extra)).copied())
}

/// Where views have no least level of detail (Metal): the level of detail, from the view's first
/// level and in sixteenths, its sampling keeps off - the levels of a texture made without its top
/// levels (`dropped`) that hold no memory, and the T#'s MIN_LOD (where its mips' streaming stops
/// the sampling). The samplers they are sampled with keep off them (`Images::sampler_floored`,
/// `exec`'s bindings).
static VIEW_FLOOR: parking_lot::RwLock<Option<HashMap<hal::ImageView, u8>>> = parking_lot::RwLock::new(None);
/// A view has a floor (`VIEW_FLOOR`): the bindings look for them.
static FLOORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether any view has a floor (`view_floor`).
pub fn floors_on() -> bool {
    FLOORS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Views being destroyed: their floors go (a later view may take the same handle).
pub fn forget_floors<'a>(views: impl IntoIterator<Item = &'a hal::ImageView>) {
    if !floors_on() {
        return;
    }
    if let Some(m) = VIEW_FLOOR.write().as_mut() {
        for v in views {
            m.remove(v);
        }
    }
}

/// The level of detail from `v`'s first level its sampling keeps off, in sixteenths
/// (`VIEW_FLOOR`; 0: none).
pub fn view_floor(v: hal::ImageView) -> u8 {
    if !floors_on() {
        return 0;
    }
    VIEW_FLOOR.read().as_ref().and_then(|m| m.get(&v).copied()).unwrap_or(0)
}

/// `Images::resolved_key` from this thread's memo (None: not memoized).
pub fn key_hit(t: &Tsharp, storage: bool) -> Option<Option<ImageKey>> {
    use std::sync::atomic::Ordering::Acquire;
    let r = tls(|m| m.keys.get(&(memo_raw(t), storage)).copied()).filter(|e| e.1 == GPU_IMAGES_GEN.load(Acquire) && e.2 == base_gen(t.base).load(Acquire)).map(|e| e.0);
    memo_note(if r.is_some() { 5 } else { 6 });
    r
}

/// Whether a stage makes the import windows of the new large textures it binds before it takes
/// the image cache's lock (`preimport`; `DS_TEX_PREIMPORT=0`: inside it, at their upload).
fn preimport_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TEX_PREIMPORT").map_or(true, |v| v.trim() != "0"))
}

/// Before a stage's lock for its images (`Exec::bind_stage`): a texture this thread has not
/// bound since its memo was last cleared (`key_hit`), large enough to be detiled on the GPU
/// (`choose_2d`: `tune gpu_detile` MiB, a host layout the same and a swizzle pattern), has the
/// import windows over its bytes made now (`exec::import_window`, cached for every thread), so
/// that its first upload under the lock finds them. At the office (cw2, 2026-12-20) 4096x4096
/// BC1 first uploads held the lock 9-27 ms each, 7-24 ms of it in those imports, 13 ms a flip,
/// while the other recorders, the remap uploaders and the texture scrubber waited for it
/// (30 ms a flip). The upload itself is unchanged: it asks for the same windows.
pub fn preimport(t: &Tsharp) {
    let wb = super::exec::window_bytes();
    let threshold = super::tune::gpu_detile();
    if threshold == 0 || !preimport_on() || t.base == 0 {
        return;
    }
    if tls(|m| m.keys.get(&(memo_raw(t), false)).is_some_and(|e| e.1 == GPU_IMAGES_GEN.load(std::sync::atomic::Ordering::Acquire) && e.2 == base_gen(t.base).load(std::sync::atomic::Ordering::Acquire))) {
        return;
    }
    let Some(key) = Images::key_of(t) else { return };
    if key.ty3d || !host_bits_same(t.format) {
        return;
    }
    let Some(el) = elem_log2(t.format) else { return };
    let Some(lay) = tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)) else { return };
    let size = lay.size(key.layers);
    if size < threshold << 20 || tiling::pattern(lay.sw, lay.elem_log2).is_none() || !super::cp::guest_readable(t.base, 1) {
        return;
    }
    let (mut x, end) = (t.base, t.base.saturating_add(size));
    while x < end {
        let e = ((x & !(wb - 1)) + wb).min(end);
        match super::exec::import_window(x, e - x) {
            Some((_, ws, we)) if ws <= x && e <= we => x = we.min(end),
            _ => break,
        }
    }
}

/// `Images::target`, from this thread's memo when it holds.
pub fn target(s: &Surface) -> Result<Target, String> {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::ImageLookup);
    let k = surface_key(s);
    if let Some(t) = tls(|m| m.targets.get(&k).copied()) {
        t.used.stamp(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
        return Ok(t);
    }
    let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let t = with(|im| im.target(s))?;
    tls(|m| {
        if m.lookup_gen == g {
            m.targets.insert(k, t);
        }
    });
    Ok(t)
}

/// `Images::color_to_grow`, from this thread's memo when it holds (a draw asks for each array it
/// renders into). Colour formats are no depth format, so the two kinds' entries never meet.
pub fn color_to_grow(s: &Surface) -> Option<ImageKey> {
    if s.ty3d || s.layers <= 1 {
        return None;
    }
    let key = ImageKey { base: s.base, format: s.format, width: s.width, height: s.height, layers: s.layers, levels: s.levels.max(1), ty3d: false, cube: false };
    let k = (s.base, s.width, s.height, s.format.as_raw(), s.layers | key.levels << 16);
    if let Some(r) = tls(|m| m.grows.get(&k).copied()) {
        return r;
    }
    let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let r = with(|im| im.color_to_grow(&key));
    tls(|m| {
        if m.lookup_gen == g {
            m.grows.insert(k, r);
        }
    });
    r
}

/// The array to grow for a colour surface `want`, of the images at its address (each with
/// whether the GPU wrote it): the one with the most layers among those of the surface's size,
/// mips and texel size, when none has enough layers for it.
fn array_to_grow(at: impl Iterator<Item = (ImageKey, bool)> + Clone, want: &ImageKey) -> Option<ImageKey> {
    let same = |k: &ImageKey| k.width == want.width && k.height == want.height && k.levels == want.levels && !k.ty3d && view_compatible(k.format, want.format);
    if want.ty3d || at.clone().any(|(k, _)| same(&k) && k.layers >= want.layers) {
        return None;
    }
    at.filter(|(k, written)| *written && same(k)).map(|(k, _)| k).max_by_key(|k| (k.format == want.format, k.layers))
}

/// `Images::depth_to_grow`, from this thread's memo when it holds.
pub fn depth_to_grow(base: u64, width: u32, height: u32, format: hal::Format, layers: u32) -> Option<ImageKey> {
    let k = (base, width, height, format.as_raw(), layers);
    if let Some(r) = tls(|m| m.grows.get(&k).copied()) {
        return r;
    }
    let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let r = with(|im| im.depth_to_grow(base, width, height, Images::depth_family(format), layers));
    tls(|m| {
        if m.lookup_gen == g {
            m.grows.insert(k, r);
        }
    });
    r
}

/// `Images::color_to_merge`, from this thread's memo when it holds (a draw asks for every array
/// it samples).
pub fn color_to_merge(key: &ImageKey) -> Option<ImageKey> {
    if let Some(r) = tls(|m| m.merges.get(key).copied()) {
        return r;
    }
    let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let r = with(|im| im.color_to_merge(key));
    tls(|m| {
        if m.lookup_gen == g {
            m.merges.insert(*key, r);
        }
    });
    r
}

/// `Images::depth_view`, from this thread's memo when it holds.
pub fn depth_view(t: &Tsharp) -> bool {
    match key_hit(t, false) {
        Some(k) => k.is_some_and(|k| is_depth(k.format)),
        None => with(|im| im.depth_view(t)),
    }
}

/// The addresses with a GPU-written image (`Images::gpu_bases`), published for lookups without the
/// image cache's lock: they change only when such an image is made or dropped, while every textured
/// draw of every recording thread asks (v180 shI: 126,518 waits, 5.1 s, on the lock for this
/// alone, as the threads' memos were cleared by every image made anywhere: review R2 14:35Z).
static GPU_BASES_PUB: std::sync::LazyLock<parking_lot::RwLock<super::fx::Set<u64>>> = std::sync::LazyLock::new(Default::default);
/// Changes of `GPU_BASES_PUB` (starts at 1: a thread's memo starts at 0, empty either way).
static GPU_BASES_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// `Images::gpu_bases`: a set whose changes are published (`GPU_BASES_PUB`).
#[derive(Default)]
struct GpuBases(super::fx::Set<u64>);

impl GpuBases {
    fn insert(&mut self, b: u64) -> bool {
        let new = self.0.insert(b);
        if new {
            GPU_BASES_PUB.write().insert(b);
            GPU_BASES_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        new
    }

    fn remove(&mut self, b: &u64) -> bool {
        let had = self.0.remove(b);
        if had {
            GPU_BASES_PUB.write().remove(b);
            GPU_BASES_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        had
    }

    fn contains(&self, b: &u64) -> bool {
        self.0.contains(b)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
#[test]
fn gpu_bases_are_published_on_change_only() {
    use std::sync::atomic::Ordering;
    let b = 0x7e57_6b00_0000u64;
    let mut g = GpuBases::default();
    let g0 = GPU_BASES_GEN.load(Ordering::Acquire);
    assert!(g.insert(b));
    assert!(GPU_BASES_PUB.read().contains(&b));
    let g1 = GPU_BASES_GEN.load(Ordering::Acquire);
    assert!(g1 > g0);
    assert!(!g.insert(b), "already there: no change");
    assert!(g.remove(&b));
    assert!(!GPU_BASES_PUB.read().contains(&b));
    assert!(GPU_BASES_GEN.load(Ordering::Acquire) > g1);
}

/// Whether block copies may be pending for `keys` (`block_copies_possible`, from this thread's
/// memo of GPU-written bases, or the published set: never under the image cache's lock).
pub fn block_copies_possible(keys: &[ImageKey]) -> bool {
    // (No list while the memo answers: nearly every textured draw asks.)
    let asked = || keys.iter().filter(|k: &&ImageKey| is_compressed(k.format) && !k.ty3d).map(|k| k.base);
    if asked().next().is_none() {
        return false;
    }
    let g = GPU_BASES_GEN.load(std::sync::atomic::Ordering::Acquire);
    let known: Option<bool> = tls(|m| {
        if m.gpu_base_gen != g {
            m.gpu_base_gen = g;
            m.gpu_base.clear();
        }
        let mut any = false;
        for b in asked() {
            match m.gpu_base.get(&b) {
                Some(&x) => any |= x,
                None => return None,
            }
        }
        Some(any)
    });
    if let Some(x) = known {
        return x;
    }
    let cands: Vec<u64> = asked().collect();
    let flags: Vec<bool> = {
        let s = GPU_BASES_PUB.read();
        cands.iter().map(|b| s.contains(b)).collect()
    };
    tls(|m| {
        // (A change since `g` was read: the flags may be of the newer set; not kept.)
        if m.gpu_base_gen == g && GPU_BASES_GEN.load(std::sync::atomic::Ordering::Acquire) == g {
            for (b, f) in cands.iter().zip(&flags) {
                m.gpu_base.insert(*b, *f);
            }
        }
    });
    flags.iter().any(|&f| f)
}

/// Depth surfaces of 16 bits with stencil, by address: they are held as D32_SFLOAT_S8_UINT (AMD
/// has no D16_UNORM_S8_UINT), and their color views are still R16 unorm. GTA VI writes each
/// pixel's material number through such a view and draws each material's tiles with depth equal
/// to it: the depth image never got the numbers, and only material 0 was drawn.
static DEPTH16: parking_lot::RwLock<Vec<u64>> = parking_lot::RwLock::new(Vec::new());
static DEPTH16_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn is_depth16(base: u64) -> bool {
    DEPTH16_ANY.load(std::sync::atomic::Ordering::Acquire) && DEPTH16.read().contains(&base)
}

/// The depth surface with stencil bound at `base` has 16-bit depth, or not.
pub fn note_depth16(base: u64, yes: bool) {
    if is_depth16(base) == yes {
        return;
    }
    {
        let mut g = DEPTH16.write();
        g.retain(|&b| b != base);
        if yes {
            g.push(base);
        }
    }
    DEPTH16_ANY.store(true, std::sync::atomic::Ordering::Release);
    gpu_images_changed(9);
    depth_side_changed(base);
}

/// The color format GPU work writes a depth surface's depth plane through
/// (the title's compute shaders store depth as R32 float texels under D32,
/// R16 unorm under D16).
fn depth_feed_format(depth: &ImageKey) -> Option<hal::Format> {
    use hal::Format as F;
    match depth.format {
        F::D32_SFLOAT_S8_UINT if is_depth16(depth.base) => Some(F::R16_UNORM),
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => Some(F::R32_SFLOAT),
        F::D16_UNORM | F::D16_UNORM_S8_UINT => Some(F::R16_UNORM),
        _ => None,
    }
}

/// Whether depth copies may be pending for `keys` (`depth_feed_possible`
/// from this thread's memo of depth-feed bases).
pub fn depth_copies_possible(keys: &[ImageKey]) -> bool {
    // (No list while the memo answers: nearly every textured draw asks.)
    let asked = || keys.iter().filter(|k: &&ImageKey| depth_feed_format(k).is_some()).map(|k| k.base);
    if asked().next().is_none() {
        return false;
    }
    let known: Option<bool> = tls(|m| {
        let mut any = false;
        for b in asked() {
            match m.depth_feed.get(&b) {
                Some(&x) => any |= x,
                None => return None,
            }
        }
        Some(any)
    });
    if let Some(x) = known {
        return x;
    }
    let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let cands: Vec<u64> = asked().collect();
    let flags: Vec<bool> = with(|im| cands.iter().map(|b| im.depth_feeds.contains(b)).collect());
    tls(|m| {
        if m.lookup_gen == g {
            for (b, f) in cands.iter().zip(&flags) {
                m.depth_feed.insert(*b, *f);
            }
        }
    });
    flags.iter().any(|&f| f)
}

/// A depth image's depth plane to refresh from the color image GPU work
/// stored it through (`Images::take_depth_copies`).
pub struct DepthCopy {
    pub key: ImageKey,
    pub dst: hal::Image,
    pub src: hal::Image,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// Bytes per texel of the color view (and of the buffer the copy passes through).
    pub texel: u32,
    /// The depth image holds 16-bit depth as 32-bit floats (`is_depth16`): converted on the way.
    pub convert: bool,
    pub seq: u64,
}

/// How a guest colour layout is held in a host format. The gfx10 names list components from
/// the most significant bits (X is in the low bits): where a host format holds the same fields in
/// another order, `channel` says which host channel (0 R .. 3 A) holds each memory component X..W
/// (sampled views compose it into their swizzle, colour targets into their exports'); where no
/// host format holds the fields at the guest's bit positions but a rotation of the texel word
/// lines them up with one, the host texel is the guest's rotated right by `rotate` bits (uploads
/// convert; 10_10_10_2 and 11_11_10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLayout {
    pub format: hal::Format,
    pub channel: [u8; 4],
    pub rotate: u8,
}

impl HostLayout {
    const fn same(format: hal::Format) -> Self {
        HostLayout { format, channel: [0, 1, 2, 3], rotate: 0 }
    }

    const fn moved(format: hal::Format, channel: [u8; 4]) -> Self {
        HostLayout { format, channel, rotate: 0 }
    }

    const fn rotated(format: hal::Format, channel: [u8; 4], rotate: u8) -> Self {
        HostLayout { format, channel, rotate }
    }

    /// Host texels hold the guest's bits in the guest's channel order.
    pub fn identity(&self) -> bool {
        self.channel == [0, 1, 2, 3] && self.rotate == 0
    }

    /// A sampled view's swizzle (DST_SEL values: 0 zero, 1 one, 4..7 X..W) in host channels.
    pub fn view_swizzle(&self, sel: [u8; 4]) -> [u8; 4] {
        sel.map(|s| if (4..8).contains(&s) { 4 + self.channel[(s - 4) as usize] } else { s })
    }

    /// Guest texels (little-endian 32-bit words) as the host holds them.
    pub fn to_host(&self, texels: &mut [u8]) {
        if self.rotate == 0 {
            return;
        }
        for w in texels.chunks_exact_mut(4) {
            let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]).rotate_right(self.rotate as u32);
            w.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// The host layout of a gfx10 image FORMAT.
pub fn img_layout(fmt: u16) -> Option<HostLayout> {
    use hal::Format as F;
    use HostLayout as L;
    Some(match fmt {
        1 => L::same(F::R8_UNORM),
        2 => L::same(F::R8_SNORM),
        5 => L::same(F::R8_UINT),
        6 => L::same(F::R8_SINT),
        7 => L::same(F::R16_UNORM),
        8 => L::same(F::R16_SNORM),
        11 => L::same(F::R16_UINT),
        12 => L::same(F::R16_SINT),
        13 => L::same(F::R16_SFLOAT),
        14 => L::same(F::R8G8_UNORM),
        15 => L::same(F::R8G8_SNORM),
        18 => L::same(F::R8G8_UINT),
        19 => L::same(F::R8G8_SINT),
        20 => L::same(F::R32_UINT),
        21 => L::same(F::R32_SINT),
        22 => L::same(F::R32_SFLOAT),
        23 => L::same(F::R16G16_UNORM),
        24 => L::same(F::R16G16_SNORM),
        27 => L::same(F::R16G16_UINT),
        28 => L::same(F::R16G16_SINT),
        29 => L::same(F::R16G16_SFLOAT),
        36 => L::same(F::B10G11R11_UFLOAT_PACK32),
        50 => L::same(F::A2B10G10R10_UNORM_PACK32),
        54 => L::same(F::A2B10G10R10_UINT_PACK32),
        56 => L::same(F::R8G8B8A8_UNORM),
        57 => L::same(F::R8G8B8A8_SNORM),
        60 => L::same(F::R8G8B8A8_UINT),
        61 => L::same(F::R8G8B8A8_SINT),
        62 => L::same(F::R32G32_UINT),
        63 => L::same(F::R32G32_SINT),
        64 => L::same(F::R32G32_SFLOAT),
        65 => L::same(F::R16G16B16A16_UNORM),
        66 => L::same(F::R16G16B16A16_SNORM),
        69 => L::same(F::R16G16B16A16_UINT),
        70 => L::same(F::R16G16B16A16_SINT),
        71 => L::same(F::R16G16B16A16_SFLOAT),
        75 => L::same(F::R32G32B32A32_UINT),
        76 => L::same(F::R32G32B32A32_SINT),
        77 => L::same(F::R32G32B32A32_SFLOAT),
        128 => L::same(F::R8_SRGB),
        129 => L::same(F::R8G8_SRGB),
        130 => L::same(F::R8G8B8A8_SRGB),
        132 => L::same(F::E5B9G9R9_UFLOAT_PACK32),
        169 => L::same(F::BC1_RGBA_UNORM_BLOCK),
        170 => L::same(F::BC1_RGBA_SRGB_BLOCK),
        171 => L::same(F::BC2_UNORM_BLOCK),
        172 => L::same(F::BC2_SRGB_BLOCK),
        173 => L::same(F::BC3_UNORM_BLOCK),
        174 => L::same(F::BC3_SRGB_BLOCK),
        175 => L::same(F::BC4_UNORM_BLOCK),
        176 => L::same(F::BC4_SNORM_BLOCK),
        177 => L::same(F::BC5_UNORM_BLOCK),
        178 => L::same(F::BC5_SNORM_BLOCK),
        179 => L::same(F::BC6H_UFLOAT_BLOCK),
        180 => L::same(F::BC6H_SFLOAT_BLOCK),
        181 => L::same(F::BC7_UNORM_BLOCK),
        182 => L::same(F::BC7_SRGB_BLOCK),
        // 11_11_10_FLOAT: Y (bits 10-20) and Z (21-31) are B10G11R11's R and G ten bits down,
        // X (0-9) its B rotated to the top.
        43 => L::rotated(F::B10G11R11_UFLOAT_PACK32, [2, 0, 1, 3], 10),
        // 10_10_10_2 UNORM/UINT: Y, Z, W (bits 2-31) are A2B10G10R10's R, G, B two bits down,
        // X (0-1) its A rotated to the top.
        44 => L::rotated(F::A2B10G10R10_UNORM_PACK32, [3, 0, 1, 2], 2),
        48 => L::rotated(F::A2B10G10R10_UINT_PACK32, [3, 0, 1, 2], 2),
        // 5_6_5: X in bits 0-4, Z in 11-15: R5G6B5 (R at the top) with X and Z in B and R.
        133 => L::moved(F::R5G6B5_UNORM_PACK16, [2, 1, 0, 3]),
        // 1_5_5_5: X 0-4, Y 5-9, Z 10-14, W 15: A1R5G5B5.
        134 => L::moved(F::A1R5G5B5_UNORM_PACK16, [2, 1, 0, 3]),
        // 5_5_5_1: X bit 0, Y 1-5, Z 6-10, W 11-15: R5G5B5A1 reversed.
        135 => L::moved(F::R5G5B5A1_UNORM_PACK16, [3, 2, 1, 0]),
        // 4_4_4_4: X 0-3 .. W 12-15: R4G4B4A4 reversed.
        136 => L::moved(F::R4G4B4A4_UNORM_PACK16, [3, 2, 1, 0]),
        // 32_32_32: no 96-bit host format; RGBA32 with W 1, expanded on upload (`upload_rgb32`).
        72 => L::same(F::R32G32B32A32_UINT),
        73 => L::same(F::R32G32B32A32_SINT),
        74 => L::same(F::R32G32B32A32_SFLOAT),
        _ => return None,
    })
}

/// Whether the host holds texels of image FORMAT `fmt` with the guest's bits (a GPU copy of
/// guest bytes serves): not when [`HostLayout::rotate`] converts them.
fn host_bits_same(fmt: u16) -> bool {
    img_layout(fmt).is_none_or(|l| l.rotate == 0)
}

/// Detiled guest texels of image FORMAT `fmt` as the host holds them ([`HostLayout::to_host`]).
fn to_host_bits(fmt: u16, texels: &mut [u8]) {
    if let Some(l) = img_layout(fmt) {
        l.to_host(texels);
    }
}

/// Host format of a gfx10 image FORMAT (see [`img_layout`] for the channel order).
pub fn vk_format(fmt: u16) -> Option<hal::Format> {
    img_layout(fmt).map(|l| l.format)
}

/// Bytes per element: texel, or 4x4 block of compressed formats (log2).
/// Bytes of guest memory a T#'s resource spans (all mips and layers), if
/// its format and swizzle mode are known.
pub fn guest_size(t: &Tsharp) -> Option<u64> {
    let key = Images::key_of(t)?;
    if is_rgb32(t.format) {
        return (!key.ty3d && t.sw_mode == 0).then(|| tiling::linear_96(key.width, key.height, key.levels).1 * key.layers.max(1) as u64);
    }
    let el = elem_log2(t.format)?;
    if key.ty3d {
        return tiling::layout_3d_of(t.sw_mode, el, key.width, key.height, key.layers, key.levels, is_block(t.format)).map(|l| l[0].size());
    }
    tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)).map(|l| l.size(key.layers))
}

/// Diagnosis (`DS_NAN_UPLOAD_SCAN_MIB=<n>`): a float image's first upload whose guest bytes hold NaN or
/// infinity encodings. Such an image is often a render target or volume the GPU writes later
/// (`becomes a storage image`): its first contents are whatever guest memory held, and a
/// history buffer (temporal filters, volumetric fog) read before its first write carries a NaN
/// forever: a channel of the picture then goes to zero from that frame on. Tiling moves whole
/// texels, so the guest bytes classify per channel as the image's. At most 64 reports a session.
/// The bytes a scan reads (0, the default: no scan): at least 32 MiB, and a larger
/// image is scanned in 64 KiB pieces spread evenly over it, its report saying so.
fn upload_scan_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("DS_NAN_UPLOAD_SCAN_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) << 20)
}

/// Diagnosis (`DS_POISON_FIRST=<value>`, `nan` or a number; `DS_POISON_FROM=<flip>`, default 0;
/// `DS_POISON_ONLY=<width>x<height>`): float images made for the GPU to write start out full of
/// `value` instead of what guest memory held, so a title that reads one before writing it shows it
/// in every run and not by what happened to lie there.
fn poison_first(key: &ImageKey) -> Option<f32> {
    static SET: std::sync::OnceLock<Option<(f32, u64, Option<(u32, u32)>)>> = std::sync::OnceLock::new();
    let (value, from, only) = (*SET.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok();
        let value = var("DS_POISON_FIRST")?.trim().to_ascii_lowercase().parse::<f32>().ok()?;
        let only = var("DS_POISON_ONLY").and_then(|v| v.split_once('x').and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?))));
        Some((value, var("DS_POISON_FROM").and_then(|v| v.trim().parse().ok()).unwrap_or(0), only))
    }))?;
    let float = format!("{:?}", key.format).contains("FLOAT") && !is_compressed(key.format) && !is_depth(key.format);
    let asked = float && super::FRAMES.load(std::sync::atomic::Ordering::Relaxed) >= from && only.is_none_or(|o| o == (key.width, key.height));
    asked.then_some(value)
}

fn first_upload_float_check(key: &ImageKey, t: &Tsharp) -> Option<(String, u64)> {
    static REPORTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    // (Only when asked: every texel read on the thread that draws was 7% of it in Wolverine.)
    if upload_scan_cap() == 0 || REPORTS.load(std::sync::atomic::Ordering::Relaxed) >= 64 || is_compressed(key.format) {
        return None;
    }
    let vkf = ash::vk::Format::from_raw(key.format.as_raw());
    if super::nan_probe::count(vkf, &[]).is_none() {
        return None;
    }
    let el = elem_log2(t.format)?;
    let size = if key.ty3d {
        tiling::layout_3d_mips(t.sw_mode, el, key.width, key.height, key.layers, key.levels).map(|l| l[0].size())
    } else {
        tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, false).map(|l| l.size(key.layers))
    };
    // (Past 32 MiB only when asked for more: `DS_NAN_UPLOAD_SCAN_MIB`.)
    let size = size.filter(|&n| n > 0 && (n <= 32 << 20 || upload_scan_cap() > 32 << 20))?;
    if !super::cp::guest_readable(t.base, size) {
        return None;
    }
    // SAFETY: readable guest range (checked above); a racing CPU write only changes what is counted.
    let whole = unsafe { std::slice::from_raw_parts(t.base as *const u8, size as usize) };
    let cap = upload_scan_cap().max(32 << 20);
    let strided: Option<Vec<u8>>;
    let bytes: &[u8] = if size <= cap {
        strided = None;
        whole
    } else {
        const PIECE: usize = 64 << 10;
        let pieces = (cap as usize / PIECE).max(1);
        let step = (size as usize / pieces).max(PIECE) & !(PIECE - 1);
        let mut v = Vec::with_capacity(pieces * PIECE);
        let mut at = 0;
        while at + PIECE <= whole.len() && v.len() < pieces * PIECE {
            v.extend_from_slice(&whole[at..at + PIECE]);
            at += step;
        }
        strided = Some(v);
        strided.as_deref().unwrap_or(whole)
    };
    let c = super::nan_probe::count(vkf, bytes)?;
    // Large scans (past the default cap) say where the guest bytes came from, NaN or not.
    if size > 32 << 20 {
        let (gpu, pages) = super::exec::gpu_written_pages(t.base, size);
        crate::info!(
            "images: first upload of {:#x} {}x{}x{}{} {:?} ({} MiB): {} the bytes{}; {} NaN, {} infinite, {} zero components; {}{}",
            t.base,
            key.width,
            key.height,
            key.layers,
            if key.ty3d { " 3D" } else { "" },
            key.format,
            size >> 20,
            if strided.is_some() { "scanned a stride of" } else { "scanned all" },
            if strided.is_some() { format!(" ({} of {} MiB, 64 KiB pieces spread evenly)", bytes.len() >> 20, size >> 20) } else { String::new() },
            c.nan,
            c.inf,
            c.zero,
            if pages == 0 { "outside the GPU-written page map (no GPU write record)".to_string() } else { format!("GPU-written pages {gpu} of {pages}") },
            if pages > 0 && gpu == 0 && bytes.iter().all(|&b| b == 0) { " (all zero and no GPU write: never written?)" } else { "" }
        );
    }
    if c.nan == 0 && c.inf == 0 {
        return None;
    }
    if REPORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
        let channels = channel_nan_counts(vkf, bytes);
        Some((format!(
            "images: first upload of {:#x} {}x{}x{}{} {:?} from guest memory holds {} NaN and {} infinite components of {} (NaN per channel {:?}; first NaN texel/channel/bits {:?}; zero components {})",
            t.base,
            key.width,
            key.height,
            key.layers,
            if key.ty3d { " 3D" } else { "" },
            key.format,
            c.nan,
            c.inf,
            size,
            channels,
            c.first,
            c.zero
        ), size))
    } else {
        None
    }
}

/// The buffer images are read back through (screenshots, the NaN census), kept from one to the
/// next and as large as the largest yet: buffer, memory, its address, bytes.
static READBACK: Mutex<Option<(hal::Buffer, hal::Memory, usize, u64)>> = Mutex::new(None);

/// `READBACK` with at least `size` bytes, to hold while it is in use. A buffer made for each
/// stalled the whole game for up to 2.1 s once system memory was fragmented (GTA VI after 4
/// minutes, 2026-12-19): the kernel gathers large pages while every submission waits for it.
fn readback(size: u64) -> Result<(parking_lot::MutexGuard<'static, Option<(hal::Buffer, hal::Memory, usize, u64)>>, hal::Buffer, *mut u8), String> {
    let mut g = READBACK.lock();
    let (buf, ptr) = readback_locked(&mut g, size)?;
    Ok((g, buf, ptr))
}

fn readback_locked(g: &mut Option<(hal::Buffer, hal::Memory, usize, u64)>, size: u64) -> Result<(hal::Buffer, *mut u8), String> {
    if g.as_ref().is_none_or(|r| r.3 < size) {
        let (buf, mem, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST)?;
        if let Some((b, m, ..)) = g.replace((buf, mem, ptr as usize, size)) {
            hal::free_buffer(b, m);
        }
    }
    let r = g.as_ref().ok_or("no read-back buffer")?;
    Ok((r.0, r.2 as *mut u8))
}

/// A NaN census asked for by `picture_channel_check` (taken by the flip thread).
static NAN_CENSUS_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Diagnosis (default on, interval shots only): a picture with one colour channel collapsed
/// against the others in a third of the screen in three interval shots in a row, the way a NaN carried by a history buffer
/// (temporal filters, volumetric fog) shows once tonemapped: that channel goes to zero where the
/// NaN reaches and stays there. Reported once a run, with a NaN census of the GPU-written float
/// images at the next flip (`nan_census`), so the resource that holds it is named.
/// `DS_CHANNEL_CHECK=0`: not, for a title whose scenes look so (GTA VI's prison window at dusk has
/// no blue to speak of; its census took 8 s of the run).
pub fn picture_channel_check(name: &str, rgba: &[u8], w: u32, h: u32) {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_CHANNEL_CHECK").ok().as_deref() != Some("0")) {
        return;
    }
    if w < 3 || h == 0 || rgba.len() < (w * h * 4) as usize || REPORTED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut thirds = [[0u64; 3]; 3];
    let mut counts = [0u64; 3];
    // (Every 4th row and column: a 4K shot reads ~0.5 M texels.)
    for y in (0..h).step_by(4) {
        for x in (0..w).step_by(4) {
            let i = ((y * w + x) * 4) as usize;
            let t = (x * 3 / w) as usize;
            for c in 0..3 {
                thirds[t][c] += rgba[i + c] as u64;
            }
            counts[t] += 1;
        }
    }
    let means: Vec<[f64; 3]> = thirds.iter().zip(counts).map(|(s, n)| s.map(|v| v as f64 / n.max(1) as f64)).collect();
    let collapsed = means.iter().any(|m| {
        let (lo, hi) = (m.iter().cloned().fold(f64::MAX, f64::min), m.iter().cloned().fold(0.0, f64::max));
        hi > 15.0 && lo < 0.2 * hi
    });
    // (Three interval shots in a row: title logos and the opening movie have single frames
    // with a channel near zero; the NaN's tint stays to the end of the run.)
    static STREAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !collapsed {
        STREAK.store(0, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    if STREAK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 < 3 || REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    crate::warn!(
        "picture: a colour channel near zero in three interval shots to {name} (mean RGB of the left, middle and right thirds {:.1?} {:.1?} {:.1?}): a NaN in the scene's history buffers is likely; a NaN census of the GPU-written float images follows",
        means[0], means[1], means[2]
    );
    NAN_CENSUS_WANTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Asks for a NaN census at the next flip (`DS_NAN_CENSUS_SECONDS=<n>`: at second n of the
/// run, to check the census itself or to look at a run by hand).
pub fn request_nan_census() {
    NAN_CENSUS_WANTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether a NaN census is wanted now (once; `picture_channel_check`).
pub fn take_nan_census_request() -> bool {
    // (A plain load first: this runs every flip.)
    NAN_CENSUS_WANTED.load(std::sync::atomic::Ordering::Relaxed) && NAN_CENSUS_WANTED.swap(false, std::sync::atomic::Ordering::AcqRel)
}

/// NaN components per channel of a float format's texels (`first_upload_float_check`).
fn channel_nan_counts(f: ash::vk::Format, bytes: &[u8]) -> Vec<u64> {
    channel_nan_inf_counts(f, bytes).0
}

/// NaN and infinite components per channel of a float image's texels (empty
/// for other formats).
fn channel_nan_inf_counts(f: ash::vk::Format, bytes: &[u8]) -> (Vec<u64>, Vec<u64>) {
    let (bytes_per, channels) = match f {
        ash::vk::Format::R16_SFLOAT => (2, 1),
        ash::vk::Format::R16G16_SFLOAT => (2, 2),
        ash::vk::Format::R16G16B16A16_SFLOAT => (2, 4),
        ash::vk::Format::R32_SFLOAT => (4, 1),
        ash::vk::Format::R32G32_SFLOAT => (4, 2),
        ash::vk::Format::R32G32B32A32_SFLOAT => (4, 4),
        _ => return (Vec::new(), Vec::new()),
    };
    let mut nans = vec![0u64; channels];
    let mut infs = vec![0u64; channels];
    for texel in bytes.chunks_exact(bytes_per * channels) {
        for c in 0..channels {
            let v = &texel[c * bytes_per..(c + 1) * bytes_per];
            let (nan, inf) = if bytes_per == 2 {
                let b = u16::from_le_bytes([v[0], v[1]]);
                (b & 0x7c00 == 0x7c00 && b & 0x3ff != 0, b & 0x7fff == 0x7c00)
            } else {
                let x = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                (x.is_nan(), x.is_infinite())
            };
            nans[c] += nan as u64;
            infs[c] += inf as u64;
        }
    }
    (nans, infs)
}

pub fn elem_log2(fmt: u16) -> Option<u32> {
    let f = rdna::format::gfx10(fmt)?;
    Some(f.bytes().trailing_zeros())
}

/// 32_32_32 formats (96-bit texels: linear only, RGBA32 on the host).
fn is_rgb32(fmt: u16) -> bool {
    (72..=74).contains(&fmt)
}

fn is_block(fmt: u16) -> bool {
    (169..=182).contains(&fmt)
}

/// A store to a linear (SW_LINEAR) 2D image: where its level lies in guest memory.
#[derive(Clone, Copy, Debug)]
pub struct LinearStore {
    pub image: hal::Image,
    /// The image's guest base, and its level's byte offset and bytes from there.
    pub base: u64,
    pub offset: u64,
    pub bytes: u64,
    pub level: u32,
    pub width: u32,
    pub height: u32,
    /// Row pitch in texels.
    pub pitch: u32,
}

/// The level a storage binding of T# `t` (image `image`) writes, when the image is linear,
/// 2D, of one layer and of a format with power-of-two texels: GPU-written images live in
/// device images, never in guest memory, but the console's GPU writes such an image's bytes
/// where the CPU reads them (Ratchet & Clank: Rift Apart polls a 384x216 R32F one, its
/// occlusion depth, for a -1.0 sentinel to change), so the executor copies it back to guest
/// memory after the batch (`Exec::linear_write_back`). Tiled images are left as they are: the
/// GPU's own layouts, read by GPU work.
pub fn linear_store(t: &Tsharp, image: hal::Image) -> Option<LinearStore> {
    if t.sw_mode != 0 {
        return None;
    }
    // (2D, type 9: one layer; the T#'s depth field is not a layer count there.)
    let refuse = |why: &str| {
        static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
        if SEEN.lock().get_or_insert_with(Default::default).insert(t.base) {
            crate::info!("images: linear storage image {:#x} {}x{} (type {}, format {}) not written back: {why}", t.base, t.width, t.height, t.ty, t.format);
        }
        None
    };
    if t.ty != 9 {
        return refuse("not 2D");
    }
    if is_block(t.format) || is_rgb32(t.format) {
        return refuse("block or 96-bit format");
    }
    let Some(el) = elem_log2(t.format) else { return refuse("unknown format") };
    let Some(lay) = tiling::layout(0, el, t.width, t.height, t.last_level + 1, false) else { return refuse("no layout") };
    let Some(mip) = lay.mips.get(t.base_level as usize) else { return refuse("level past the layout") };
    if mip.width == 0 || mip.height == 0 {
        return refuse("empty level");
    }
    let bytes = ((mip.pitch as u64) * (mip.height as u64 - 1) + mip.width as u64) << el;
    Some(LinearStore { image, base: t.base, offset: mip.offset, bytes, level: t.base_level, width: mip.width, height: mip.height, pitch: mip.pitch })
}

/// Bytes per texel (per 4x4 block for compressed formats); 0 if unknown.
pub fn texel_bytes(f: hal::Format) -> u32 {
    f.texel_bytes()
}

/// GPU-owned images cleared right after a zero fill of their memory
/// (`Images::zero_filled`).
pub static ZERO_FILL_CLEARS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `Images::keyed_views`.
static KEYED_VIEWS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub fn is_depth(f: hal::Format) -> bool {
    f.is_depth()
}

pub fn has_stencil(f: hal::Format) -> bool {
    f.has_stencil()
}

/// All aspects of a format.
/// What an HTILE word says was fast-cleared: (depth, stencil). ZMASK ([3:0]) 0 is a depth tile
/// at DB_DEPTH_CLEAR in both layouts; a Z-only HTILE (`z_only`: STENCIL_INFO.TILE_STENCIL_DISABLE,
/// [17:4] min and [31:18] max Z) holds no stencil state, so its clears leave stencil as it is
/// (Astro Bot fills 0xfffffff0: depth cleared, the range at its top); with stencil, a word of 0
/// is both cleared. Any other ZMASK is data in the depth itself (all ones: expanded).
pub fn htile_clears(v: u32, z_only: bool) -> (bool, bool) {
    let depth = v & 0xF == 0;
    (depth, !z_only && v == 0)
}

pub fn aspects(f: hal::Format) -> hal::Aspects {
    f.aspects()
}

fn is_compressed(f: hal::Format) -> bool {
    f.is_compressed()
}

/// Two formats can view the same image (MUTABLE_FORMAT): same texel size,
/// both color, both compressed or both not.
pub(super) fn view_compatible(a: hal::Format, b: hal::Format) -> bool {
    a == b || (texel_bytes(a) != 0 && texel_bytes(a) == texel_bytes(b) && !is_depth(a) && !is_depth(b) && is_compressed(a) == is_compressed(b))
}

/// The memory component (0 X .. 3 W) of each export component a colour target's COMP_SWAP
/// stores, by its format's component count: memory component i takes export component `[i]`.
/// STD keeps the order, ALT moves the last component to alpha (RG -> RA, RGB -> RGA, RGBA ->
/// BGRA), STD_REV reverses and ALT_REV puts alpha first (A, AR, AGR, ARGB).
pub fn comp_swap(components: u32, swap: u32) -> Option<[u8; 4]> {
    Some(match (components, swap & 3) {
        (_, 0) => [0, 1, 2, 3],
        (1, s) => [s as u8, 1, 2, 3],
        (2, 1) => [0, 3, 2, 3],
        (2, 2) => [1, 0, 2, 3],
        (2, 3) => [3, 0, 2, 3],
        (3, 1) => [0, 1, 3, 3],
        (3, 2) => [2, 1, 0, 3],
        (3, 3) => [3, 1, 0, 3],
        (4, 1) => [2, 1, 0, 3],
        (4, 2) => [3, 2, 1, 0],
        (4, 3) => [3, 0, 1, 2],
        _ => return None,
    })
}

/// A colour target's host layout and its components (CB_COLORn_INFO FORMAT and NUMBER_TYPE;
/// the layouts are the image formats' of the same names, [`img_layout`]).
fn cb_host(fmt: u32, ntype: u32) -> Option<(HostLayout, u32)> {
    use hal::Format as F;
    use HostLayout as L;
    // NUMBER_TYPE: 0 unorm, 1 snorm, 4 uint, 5 sint, 6 srgb, 7 float.
    let l = match (fmt, ntype) {
        (1, 0) => L::same(F::R8_UNORM),
        (1, 1) => L::same(F::R8_SNORM),
        (1, 4) => L::same(F::R8_UINT),
        (1, 5) => L::same(F::R8_SINT),
        (1, 6) => L::same(F::R8_SRGB),
        (2, 0) => L::same(F::R16_UNORM),
        (2, 1) => L::same(F::R16_SNORM),
        (2, 4) => L::same(F::R16_UINT),
        (2, 5) => L::same(F::R16_SINT),
        (2, 7) => L::same(F::R16_SFLOAT),
        (3, 0) => L::same(F::R8G8_UNORM),
        (3, 1) => L::same(F::R8G8_SNORM),
        (3, 4) => L::same(F::R8G8_UINT),
        (3, 5) => L::same(F::R8G8_SINT),
        (3, 6) => L::same(F::R8G8_SRGB),
        (4, 4) => L::same(F::R32_UINT),
        (4, 5) => L::same(F::R32_SINT),
        (4, 7) => L::same(F::R32_SFLOAT),
        (5, 0) => L::same(F::R16G16_UNORM),
        (5, 1) => L::same(F::R16G16_SNORM),
        (5, 4) => L::same(F::R16G16_UINT),
        (5, 5) => L::same(F::R16G16_SINT),
        (5, 7) => L::same(F::R16G16_SFLOAT),
        (6, 7) => L::same(F::B10G11R11_UFLOAT_PACK32),
        (9, 0) => L::same(F::A2B10G10R10_UNORM_PACK32),
        (9, 4) => L::same(F::A2B10G10R10_UINT_PACK32),
        (10, 0) => L::same(F::R8G8B8A8_UNORM),
        (10, 1) => L::same(F::R8G8B8A8_SNORM),
        (10, 4) => L::same(F::R8G8B8A8_UINT),
        (10, 5) => L::same(F::R8G8B8A8_SINT),
        (10, 6) => L::same(F::R8G8B8A8_SRGB),
        (11, 4) => L::same(F::R32G32_UINT),
        (11, 5) => L::same(F::R32G32_SINT),
        (11, 7) => L::same(F::R32G32_SFLOAT),
        (12, 0) => L::same(F::R16G16B16A16_UNORM),
        (12, 1) => L::same(F::R16G16B16A16_SNORM),
        (12, 4) => L::same(F::R16G16B16A16_UINT),
        (12, 5) => L::same(F::R16G16B16A16_SINT),
        (12, 7) => L::same(F::R16G16B16A16_SFLOAT),
        (14, 4) => L::same(F::R32G32B32A32_UINT),
        (14, 5) => L::same(F::R32G32B32A32_SINT),
        (14, 7) => L::same(F::R32G32B32A32_SFLOAT),
        (7, 7) => img_layout(43)?,
        (8, 0) => img_layout(44)?,
        (8, 4) => img_layout(48)?,
        (16, 0) => img_layout(133)?,
        (17, 0) => img_layout(134)?,
        (18, 0) => img_layout(135)?,
        (19, 0) => img_layout(136)?,
        _ => return None,
    };
    let n = match fmt {
        1 | 2 | 4 => 1,
        3 | 5 | 11 => 2,
        6 | 7 | 16 => 3,
        _ => 4,
    };
    Some((l, n))
}

/// A colour target's host format and the export component each host channel takes (`perm[c]`
/// for host channel c: [`rdna::translate::MrtSpec::perm`]), from CB_COLORn_INFO FORMAT,
/// NUMBER_TYPE and COMP_SWAP. Host formats that store the swapped order themselves are used where
/// they exist (8_8_8_8 and 2_10_10_10 with ALT: BGRA); otherwise the exports are reordered.
pub fn cb_layout(fmt: u32, ntype: u32, swap: u32) -> Option<(hal::Format, [u8; 4])> {
    use hal::Format as F;
    let (l, n) = cb_host(fmt, ntype)?;
    let native = match (l.format, swap) {
        (F::R8G8B8A8_UNORM, 1) => Some(F::B8G8R8A8_UNORM),
        (F::R8G8B8A8_SRGB, 1) => Some(F::B8G8R8A8_SRGB),
        (F::A2B10G10R10_UNORM_PACK32, 1) if l.identity() => Some(F::A2R10G10B10_UNORM_PACK32),
        _ => None,
    };
    if let Some(f) = native {
        return Some((f, [0, 1, 2, 3]));
    }
    let src = comp_swap(n, swap)?;
    let mut perm = [0, 1, 2, 3];
    for i in 0..n as usize {
        perm[l.channel[i] as usize] = src[i];
    }
    // (Channels the guest layout lacks, e.g. alpha of 5_6_5: the export's own.)
    Some((l.format, perm))
}

/// CB color format (CB_COLORn_INFO FORMAT, NUMBER_TYPE, COMP_SWAP) -> host format.
pub fn cb_format(fmt: u32, ntype: u32, swap: u32) -> Option<hal::Format> {
    cb_layout(fmt, ntype, swap).map(|l| l.0)
}

/// A colour target's write mask (CB_TARGET_MASK's four bits, export components R..A) in its
/// host channels: host channel c is written when the export component it takes is.
pub fn cb_write_mask(mask: u8, perm: [u8; 4]) -> u8 {
    (0..4).fold(0, |a, c| a | ((mask >> perm[c]) & 1) << c)
}

/// The export component each host channel of the colour target with CB_COLORn_INFO `info` takes
/// ([`cb_layout`]; the identity for formats it does not take).
pub fn cb_perm(info: u32) -> [u8; 4] {
    cb_layout((info >> 2) & 0x1F, (info >> 8) & 7, (info >> 11) & 3).map_or([0, 1, 2, 3], |l| l.1)
}

/// The write mask of the colour target with CB_COLORn_INFO `info` and CB_BLENDn_CONTROL `blend`
/// in its host channels ([`cb_write_mask`]). Blending of a target whose exports are reordered is
/// exact while alpha stays alpha and no constant colour is used (the channels blend with their
/// own values, and alpha factors read alpha); otherwise it blends other channels than the
/// hardware's, noted once per (info, blend).
pub fn cb_host_mask(info: u32, mask: u8, blend: u32) -> u8 {
    let perm = cb_perm(info);
    if perm == [0, 1, 2, 3] {
        return mask;
    }
    if blend & (1 << 30) != 0 {
        let factors = [blend & 0x1F, (blend >> 8) & 0x1F, (blend >> 16) & 0x1F, (blend >> 24) & 0x1F];
        if perm[3] != 3 || factors.iter().any(|f| matches!(f, 13 | 14)) {
            static SEEN: Mutex<Option<std::collections::HashSet<(u32, u32)>>> = Mutex::new(None);
            if SEEN.lock().get_or_insert_with(Default::default).insert((info, blend)) {
                crate::warn!("images: colour target format {} swap {} blends with its exports reordered {perm:?} (CB_BLEND {blend:#x}): alpha or constant-colour factors apply to other channels than on the console", (info >> 2) & 0x1F, (info >> 11) & 3);
            }
        }
    }
    cb_write_mask(mask, perm)
}

/// (bit offset, width) of a host format's R, G, B, A fields, from the Vulkan names (packed
/// formats list components from the most significant bits; array formats from byte 0).
fn host_fields(f: hal::Format) -> Option<[(u32, u32); 4]> {
    use hal::Format as F;
    Some(match f {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SNORM | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::R8G8B8A8_SRGB => [(0, 8), (8, 8), (16, 8), (24, 8)],
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => [(16, 8), (8, 8), (0, 8), (24, 8)],
        F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 => [(0, 10), (10, 10), (20, 10), (30, 2)],
        F::A2R10G10B10_UNORM_PACK32 => [(20, 10), (10, 10), (0, 10), (30, 2)],
        F::B10G11R11_UFLOAT_PACK32 => [(0, 11), (11, 11), (22, 10), (0, 0)],
        F::R5G6B5_UNORM_PACK16 => [(11, 5), (5, 6), (0, 5), (0, 0)],
        F::R4G4B4A4_UNORM_PACK16 => [(12, 4), (8, 4), (4, 4), (0, 4)],
        F::R5G5B5A1_UNORM_PACK16 => [(11, 5), (6, 5), (1, 5), (0, 1)],
        F::A1R5G5B5_UNORM_PACK16 => [(10, 5), (5, 5), (0, 5), (15, 1)],
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT | F::R8G8_SRGB => [(0, 8), (8, 8), (0, 0), (0, 0)],
        F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT | F::R16G16_SINT | F::R16G16_SFLOAT => [(0, 16), (16, 16), (0, 0), (0, 0)],
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT => [(0, 16), (16, 16), (32, 16), (48, 16)],
        F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => [(0, 32), (32, 32), (0, 0), (0, 0)],
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => [(0, 32), (32, 32), (64, 32), (96, 32)],
        _ if f.texel_bytes() > 0 && f.texel_bytes() <= 4 && !f.is_depth() && !is_compressed(f) => [(0, 8 * f.texel_bytes()), (0, 0), (0, 0), (0, 0)],
        _ => return None,
    })
}

/// The colour a fast clear to the registers gives a target of `format`: CB_COLORn_CLEAR_WORD0/1
/// hold one texel as it lies in memory (components in the target's COMP_SWAP order, sRGB ones
/// encoded), which is the host texel (`cb_layout`). Clears take linear values, so sRGB
/// components are decoded. None: a texel wider than the two words, or an unknown layout.
pub fn clear_word_color(format: hal::Format, words: [u32; 2]) -> Option<hal::ClearColor> {
    use hal::{ClearColor as C, Format as F};
    if texel_bytes(format) == 0 || texel_bytes(format) > 8 {
        return None;
    }
    let fields = host_fields(format)?;
    let texel = words[0] as u64 | (words[1] as u64) << 32;
    let bits = |c: usize| if fields[c].1 == 0 { 0 } else { ((texel >> fields[c].0) & (u64::MAX >> (64 - fields[c].1))) as u32 };
    let signed = |c: usize| if fields[c].1 == 0 { 0 } else { ((bits(c) << (32 - fields[c].1)) as i32) >> (32 - fields[c].1) };
    // (A component the format lacks: 0, alpha 1.)
    let float = |f: &dyn Fn(usize) -> f32| C::Float(std::array::from_fn(|c| if fields[c].1 == 0 { if c == 3 { 1.0 } else { 0.0 } } else { f(c) }));
    let unorm = |c: usize| bits(c) as f32 / (u32::MAX >> (32 - fields[c].1)) as f32;
    Some(match format {
        F::R8_UINT | F::R16_UINT | F::R32_UINT | F::R8G8_UINT | F::R16G16_UINT | F::R32G32_UINT | F::R8G8B8A8_UINT | F::R16G16B16A16_UINT | F::A2B10G10R10_UINT_PACK32 => C::Uint(std::array::from_fn(bits)),
        F::R8_SINT | F::R16_SINT | F::R32_SINT | F::R8G8_SINT | F::R16G16_SINT | F::R32G32_SINT | F::R8G8B8A8_SINT | F::R16G16B16A16_SINT => C::Sint(std::array::from_fn(signed)),
        F::R8_SNORM | F::R16_SNORM | F::R8G8_SNORM | F::R16G16_SNORM | F::R8G8B8A8_SNORM | F::R16G16B16A16_SNORM => float(&|c| (signed(c) as f32 / (u32::MAX >> (33 - fields[c].1)) as f32).max(-1.0)),
        F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT => float(&|c| half_to_f32(bits(c) as u16)),
        F::R32_SFLOAT | F::R32G32_SFLOAT => float(&|c| f32::from_bits(bits(c))),
        F::B10G11R11_UFLOAT_PACK32 => {
            let [r, g, b] = r11g11b10(words[0]);
            C::Float([r, g, b, 1.0])
        }
        F::R8_SRGB | F::R8G8_SRGB | F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB => float(&|c| match unorm(c) {
            v if c == 3 => v,
            v if v <= 0.04045 => v / 12.92,
            v => ((v + 0.055) / 1.055).powf(2.4),
        }),
        F::R8_UNORM | F::R16_UNORM | F::R8G8_UNORM | F::R16G16_UNORM | F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::R16G16B16A16_UNORM | F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 | F::R5G6B5_UNORM_PACK16 | F::R4G4B4A4_UNORM_PACK16 | F::R5G5B5A1_UNORM_PACK16 | F::A1R5G5B5_UNORM_PACK16 => float(&unorm),
        _ => return None,
    })
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use hal::Format as F;

    #[test]
    fn clear_words_are_a_texel() {
        let of = |f, w| match clear_word_color(f, w) {
            Some(hal::ClearColor::Float(c)) => c,
            c => panic!("{f:?}: {c:?}"),
        };
        // Unreal's decal targets: nothing painted is alpha 1.
        assert_eq!(of(F::B8G8R8A8_SRGB, [0xFF00_0000, 0]), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(of(F::B8G8R8A8_UNORM, [0xFF80_8080, 0]), [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0]);
        assert_eq!(of(F::B8G8R8A8_UNORM, [0x00FF_0000, 0]), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(of(F::R8G8B8A8_UNORM, [0x00FF_0000, 0]), [0.0, 0.0, 1.0, 0.0]);
        assert!((of(F::B8G8R8A8_SRGB, [0x8080_8080, 0])[0] - 0.2158).abs() < 1e-3);
        assert_eq!(of(F::A2B10G10R10_UNORM_PACK32, [0xC000_03FF, 0]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(of(F::R16G16B16A16_SFLOAT, [0x3C00_0000, 0x3C00_4000]), [0.0, 1.0, 2.0, 1.0]);
        assert_eq!(of(F::B10G11R11_UFLOAT_PACK32, [0x3C0 | 0x3C0 << 11 | 0x1E0 << 22, 0]), [1.0; 4]);
        assert_eq!(of(F::R32_SFLOAT, [0x3F80_0000, 0]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(of(F::R16_UNORM, [0xFFFF, 0]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(of(F::R8_SNORM, [0x81, 0])[0], -1.0);
        assert!(matches!(clear_word_color(F::R16G16_UINT, [0x0002_0001, 0]), Some(hal::ClearColor::Uint([1, 2, 0, 0]))));
        assert!(matches!(clear_word_color(F::R16_SINT, [0xFFFF, 0]), Some(hal::ClearColor::Sint([-1, 0, 0, 0]))));
        assert!(clear_word_color(F::R32G32B32A32_SFLOAT, [0, 0]).is_none());
    }

    fn host_fields(f: hal::Format) -> [(u32, u32); 4] {
        super::host_fields(f).unwrap_or_else(|| panic!("no field table for {f:?}"))
    }

    fn ones(width: u32) -> u128 {
        if width == 0 { 0 } else { u128::MAX >> (128 - width) }
    }

    /// The host channel holding guest memory component `i` of image FORMAT `fmt` held as `l`:
    /// the guest texel with that component's field all ones, converted to the host's bits.
    fn host_channel_of(fmt: u16, l: HostLayout, host: hal::Format, i: usize) -> usize {
        let g = rdna::format::gfx10(fmt).unwrap();
        let off: u32 = g.bits[..i].iter().map(|&b| b as u32).sum();
        let bytes = g.bytes() as usize;
        let texel = ones(g.bits[i] as u32) << off;
        let mut b = texel.to_le_bytes()[..bytes].to_vec();
        l.to_host(&mut b);
        let mut v = [0u8; 16];
        v[..bytes].copy_from_slice(&b);
        let host_bits = u128::from_le_bytes(v);
        let fields = host_fields(host);
        let hits: Vec<usize> = (0..4).filter(|&c| fields[c].1 != 0 && host_bits == ones(fields[c].1) << fields[c].0).collect();
        assert_eq!(hits.len(), 1, "format {fmt} component {i}: host bits {host_bits:#x} are no single {host:?} field");
        assert_eq!(fields[hits[0]].1, g.bits[i] as u32, "format {fmt} component {i}: field width");
        hits[0]
    }

    /// Every colour image FORMAT the table takes: each memory component lands, with its width,
    /// in the host channel its layout names (the gfx10 layouts from `rdna::format`'s names, the
    /// host formats' from Vulkan's), including the rotated 10_10_10_2 and 11_11_10.
    #[test]
    fn image_layouts_hold_each_component() {
        let mut checked = 0;
        for fmt in 0..169u16 {
            let Some(l) = img_layout(fmt) else { continue };
            // (32_32_32 is expanded to RGBA32 on upload: `upload_rgb32`.)
            if l.format.is_depth() || matches!(l.format, F::E5B9G9R9_UFLOAT_PACK32) || is_rgb32(fmt) {
                continue;
            }
            let g = rdna::format::gfx10(fmt).unwrap();
            assert_eq!(g.bytes(), l.format.texel_bytes(), "format {fmt} {:?}", l.format);
            for i in 0..g.components() as usize {
                if host_fields(l.format)[1].1 == 0 && g.components() == 1 {
                    break; // one-component formats: the whole texel
                }
                assert_eq!(host_channel_of(fmt, l, l.format, i), l.channel[i] as usize, "format {fmt} component {i}");
            }
            checked += 1;
        }
        assert_eq!(checked, 49);
        for fmt in [43, 44, 48, 72, 73, 74, 133, 134, 135, 136] {
            assert!(img_layout(fmt).is_some(), "format {fmt}");
        }
        // The rotation: a 10_10_10_2 texel of X=1, Y=0x3FF, Z=0, W=0x155 as A2B10G10R10.
        let mut b = (1u32 | 0x3FF << 2 | 0x155 << 22).to_le_bytes();
        img_layout(44).unwrap().to_host(&mut b);
        assert_eq!(u32::from_le_bytes(b), 0x3FF | 0x155 << 20 | 1 << 30);
    }

    /// A sampled view's DST_SEL in host channels: 4_4_4_4 (held reversed) read as XYZW reads
    /// A, B, G, R of R4G4B4A4; constants stay.
    #[test]
    fn view_swizzles_follow_the_layout() {
        let l = img_layout(136).unwrap();
        assert_eq!(l.view_swizzle([4, 5, 6, 7]), [7, 6, 5, 4]);
        assert_eq!(l.view_swizzle([6, 5, 4, 1]), [5, 6, 7, 1]);
        assert_eq!(img_layout(56).unwrap().view_swizzle([6, 5, 4, 7]), [6, 5, 4, 7]);
        assert_eq!(img_layout(133).unwrap().view_swizzle([4, 5, 6, 1]), [6, 5, 4, 1]);
    }

    /// Stores keep memory's order for a T# in it, for constants and for one repeated component; an
    /// order no host format holds is reported. (BGRA asks the device: the conformance runs.)
    #[test]
    fn storage_orders() {
        use hal::Format as F;
        for (f, sel) in [(F::R8G8B8A8_UNORM, 0xFAC), (F::R8G8B8A8_UNORM, 0x3AC), (F::R16G16_SFLOAT, 0x22C), (F::R16G16_SFLOAT, 0x02C), (F::R8_UNORM, 0x924), (F::B10G11R11_UFLOAT_PACK32, 0x3AC), (F::R32_UINT, 0x204)] {
            assert_eq!(super::storage_order(f, sel), Ok(f), "{f:?} {sel:#x}");
        }
        assert_eq!(super::storage_order(F::R16G16_SFLOAT, 0x225), Err(()));
        assert_eq!(super::storage_order(F::R16G16B16A16_SFLOAT, 0xF2E), Err(()));
        // Alpha only (000X), and luminance with alpha (XXXY): the shader's part.
        assert_eq!(super::storage_order(F::R8_UNORM, 0x800), Err(()));
        assert_eq!(super::storage_order(F::R8G8_UNORM, 0xB24), Err(()));
        assert_eq!(super::shader_order(1, 0x800), 0x800);
        assert_eq!(super::shader_order(1, 0x924), 0);
        assert_eq!(super::shader_order(56, 0xFAC), 0);
    }

    /// Every colour target format, number type and COMP_SWAP `cb_layout` takes: each memory
    /// component of the guest layout receives the export component COMP_SWAP names for it,
    /// through the host channel that holds it and the export that channel takes.
    #[test]
    fn target_swaps_reach_memory() {
        // (CB FORMAT -> the image FORMAT of the same layout, UNORM or FLOAT.)
        let img = |fmt: u32| -> u16 {
            match fmt {
                1 => 1, 2 => 7, 3 => 14, 4 => 20, 5 => 23, 6 => 36, 7 => 43, 8 => 44, 9 => 50, 10 => 56, 11 => 62, 12 => 65, 14 => 75, 16 => 133, 17 => 134, 18 => 135, 19 => 136,
                _ => unreachable!(),
            }
        };
        let mut checked = 0;
        for fmt in 1..32u32 {
            for ntype in 0..8u32 {
                let Some((gl, n)) = cb_host(fmt, ntype) else { continue };
                for swap in 0..4 {
                    let (host, perm) = cb_layout(fmt, ntype, swap).unwrap_or_else(|| panic!("format {fmt} type {ntype} swap {swap}"));
                    let want = comp_swap(n, swap).unwrap();
                    for i in 0..n as usize {
                        if n == 1 {
                            // (The one field: host channel R.)
                            assert_eq!(perm[0], want[0], "format {fmt} swap {swap}");
                            continue;
                        }
                        // The guest layout held in the host format actually used (a native
                        // swapped format holds the guest bits at other channels).
                        let l = HostLayout { format: host, ..gl };
                        let c = host_channel_of(img(fmt), l, host, i);
                        assert_eq!(perm[c], want[i], "format {fmt} type {ntype} swap {swap}: memory component {i} (host channel {c})");
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 4 * 49);
        // The swaps: 8_8_8_8 ALT is BGRA in memory, held natively; ALT_REV ARGB.
        assert_eq!(cb_layout(10, 0, 1), Some((F::B8G8R8A8_UNORM, [0, 1, 2, 3])));
        assert_eq!(cb_layout(10, 0, 3), Some((F::R8G8B8A8_UNORM, [3, 0, 1, 2])));
        assert_eq!(cb_layout(10, 4, 1), Some((F::R8G8B8A8_UINT, [2, 1, 0, 3])));
        // One component: ALT_REV stores alpha (an A8 target).
        assert_eq!(cb_layout(1, 0, 3).unwrap().1[0], 3);
        // 4_4_4_4 STD: X (low nibble) is R4G4B4A4's A, so A takes R.
        assert_eq!(cb_layout(19, 0, 0), Some((F::R4G4B4A4_UNORM_PACK16, [3, 2, 1, 0])));
    }

    /// Write masks move with the exports: a 4_4_4_4 target writing only R writes host A.
    #[test]
    fn write_masks_follow_the_exports() {
        assert_eq!(cb_write_mask(0b0001, [3, 2, 1, 0]), 0b1000);
        assert_eq!(cb_write_mask(0b0111, [2, 1, 0, 3]), 0b0111);
        assert_eq!(cb_write_mask(0b1000, [3, 0, 1, 2]), 0b0001);
        assert_eq!(cb_write_mask(0b1111, [0, 1, 2, 3]), 0b1111);
    }
}

pub fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f32;
    s * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// A B10G11R11_UFLOAT texel's three channels (red in bits 0-10, green 11-21, blue 22-31: 6- and
/// 5-bit mantissas, 5-bit exponents biased by 15, no sign).
fn r11g11b10(v: u32) -> [f32; 3] {
    let f = |m: u32, e: u32, mb: u32| match e {
        0 => m as f32 / (1u32 << mb) as f32 * 2f32.powi(-14),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m as f32 / (1u32 << mb) as f32) * 2f32.powi(e as i32 - 15),
    };
    [f(v & 0x3F, (v >> 6) & 0x1F, 6), f((v >> 11) & 0x3F, (v >> 17) & 0x1F, 6), f((v >> 22) & 0x1F, (v >> 27) & 0x1F, 5)]
}

/// A display buffer's 10:10:10:2 texels holding HDR10 (PQ-encoded BT.2020) as opaque sRGB RGBA8 for
/// screenshots: PQ decoded to nits, 203 nits (BT.2408 reference white) as 1.0, BT.2020 to BT.709
/// primaries, highlights rolled off by the brightest channel (all three scaled alike: clipped one
/// by one, a bright orange became yellow). Shown as raw values the picture is a washed-out
/// grey, and the buffer's 2-bit alpha (0 where the title leaves it) made it transparent: white in
/// a viewer.
pub fn hdr10_to_srgb8(format: hal::Format, raw: &[u8]) -> Option<Vec<u8>> {
    use hal::Format as F;
    let bgr = match format {
        F::A2B10G10R10_UNORM_PACK32 => false,
        F::A2R10G10B10_UNORM_PACK32 => true,
        _ => return None,
    };
    // 10-bit code -> linear relative to reference white (ST 2084 EOTF).
    let lut: Vec<f32> = (0..1024)
        .map(|c| {
            let (m1, m2, c1, c2, c3) = (0.159_301_76f64, 78.843_75, 0.835_937_5, 18.851_562_5, 18.687_5);
            let e = (c as f64 / 1023.0).powf(1.0 / m2);
            let nits = 10000.0 * ((e - c1).max(0.0) / (c2 - c3 * e)).powf(1.0 / m1);
            (nits / 203.0) as f32
        })
        .collect();
    let srgb = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let e = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (e * 255.0 + 0.5) as u8
    };
    Some(
        raw.chunks_exact(4)
            .flat_map(|p| {
                let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let (lo, g, hi) = (lut[(v & 0x3FF) as usize], lut[((v >> 10) & 0x3FF) as usize], lut[((v >> 20) & 0x3FF) as usize]);
                let (r, b) = if bgr { (hi, lo) } else { (lo, hi) };
                // BT.2020 -> BT.709 (linear).
                let r7 = 1.660_5 * r - 0.587_6 * g - 0.072_8 * b;
                let g7 = -0.124_6 * r + 1.132_9 * g - 0.008_3 * b;
                let b7 = -0.018_2 * r - 0.100_6 * g + 1.118_7 * b;
                // (As is to KNEE, then towards 1.0.)
                const KNEE: f32 = 0.7;
                let m = r7.max(g7).max(b7);
                let k = if m > KNEE { (KNEE + (1.0 - KNEE) * (1.0 - (-(m - KNEE) / (2.0 * (1.0 - KNEE))).exp())) / m } else { 1.0 };
                [srgb(r7 * k), srgb(g7 * k), srgb(b7 * k), 255]
            })
            .collect(),
    )
}

/// Converts tightly packed texels to RGBA8 (screenshots, dumps).
pub fn to_rgba8(format: hal::Format, raw: &[u8]) -> Option<Vec<u8>> {
    use hal::Format as F;
    let unit = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    Some(match format {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => raw.to_vec(),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => raw.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], p[3]]).collect(),
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => raw
            .chunks_exact(4)
            .flat_map(|p| {
                let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let lo = ((v & 0x3FF) >> 2) as u8;
                let g = (((v >> 10) & 0x3FF) >> 2) as u8;
                let hi = (((v >> 20) & 0x3FF) >> 2) as u8;
                let a = ((v >> 30) * 85) as u8;
                if format == F::A2B10G10R10_UNORM_PACK32 { [lo, g, hi, a] } else { [hi, g, lo, a] }
            })
            .collect(),
        F::R16G16B16A16_SFLOAT => raw
            .chunks_exact(8)
            .flat_map(|p| {
                let h = |i: usize| half_to_f32(u16::from_le_bytes([p[2 * i], p[2 * i + 1]]));
                [unit(h(0)), unit(h(1)), unit(h(2)), unit(h(3))]
            })
            .collect(),
        F::B10G11R11_UFLOAT_PACK32 => raw
            .chunks_exact(4)
            .flat_map(|p| {
                let [r, g, b] = r11g11b10(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
                [unit(r), unit(g), unit(b), 255]
            })
            .collect(),
        F::R8_UNORM => raw.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        F::R32_SFLOAT => raw
            .chunks_exact(4)
            .flat_map(|p| {
                let v = unit(f32::from_le_bytes([p[0], p[1], p[2], p[3]]));
                [v, v, v, 255]
            })
            .collect(),
        F::R16G16_SFLOAT => raw
            .chunks_exact(4)
            .flat_map(|p| [unit(half_to_f32(u16::from_le_bytes([p[0], p[1]]))), unit(half_to_f32(u16::from_le_bytes([p[2], p[3]]))), 0, 255])
            .collect(),
        F::R32_UINT => raw.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        F::R8_UINT => raw.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        F::R8G8_UINT | F::R8G8_UNORM => raw.chunks_exact(2).flat_map(|p| [p[0], p[1], 0, 255]).collect(),
        F::R16_SFLOAT => raw
            .chunks_exact(2)
            .flat_map(|p| {
                let v = unit(half_to_f32(u16::from_le_bytes([p[0], p[1]])));
                [v, v, v, 255]
            })
            .collect(),
        _ => return None,
    })
}

/// Per-channel statistics of a float image (finite min / max / mean, NaN
/// and infinity counts): HDR targets clamp to white or black as PNG.
pub fn float_stats(format: hal::Format, raw: &[u8]) -> Option<String> {
    use hal::Format as F;
    let (channels, half) = match format {
        F::R16G16B16A16_SFLOAT => (4, true),
        F::R16G16_SFLOAT => (2, true),
        F::R16_SFLOAT => (1, true),
        F::B10G11R11_UFLOAT_PACK32 => (3, false),
        F::R32G32B32A32_SFLOAT => (4, false),
        F::R32G32_SFLOAT => (2, false),
        // Integer targets also as f32 bits (probed values, packed data).
        F::R32_SFLOAT | F::R32_UINT | F::R32_SINT => (1, false),
        _ => return None,
    };
    let packed = format == F::B10G11R11_UFLOAT_PACK32;
    let size = if half { 2 } else { 4 };
    let mut st = vec![(f32::INFINITY, f32::NEG_INFINITY, 0f64, 0u64, 0u64, 0u64); channels];
    for texel in raw.chunks_exact(if packed { 4 } else { size * channels }) {
        let rgb = packed.then(|| r11g11b10(u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]])));
        for (c, s) in st.iter_mut().enumerate() {
            let p = &texel[if packed { 0 } else { c * size }..];
            let v = if let Some(rgb) = rgb { rgb[c] } else if half { half_to_f32(u16::from_le_bytes([p[0], p[1]])) } else { f32::from_le_bytes([p[0], p[1], p[2], p[3]]) };
            if v.is_nan() {
                s.4 += 1;
            } else if v.is_infinite() {
                s.5 += 1;
            } else {
                s.0 = s.0.min(v);
                s.1 = s.1.max(v);
                s.2 += v as f64;
                s.3 += 1;
            }
        }
    }
    let parts: Vec<String> = st
        .iter()
        .zip("rgba".chars())
        .map(|(s, n)| {
            let mean = if s.3 > 0 { s.2 / s.3 as f64 } else { 0.0 };
            format!("{n} [{:.4}, {:.4}] mean {mean:.4} nan {} inf {}", s.0, s.1, s.4, s.5)
        })
        .collect();
    let prefix = if matches!(format, F::R32_UINT | F::R32_SINT) { "integer target interpreted as f32 bits: " } else { "" };
    Some(format!("{prefix}{}", parts.join("; ")))
}

/// A render target or depth/stencil attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub key: ImageKey,
    pub image: hal::Image,
    pub view: hal::ImageView,
    /// The image's use stamp (memoized targets stamp it too).
    pub used: UseStamp,
    /// Attachment (view) format.
    pub format: hal::Format,
    /// Size of the attached mip level.
    pub width: u32,
    pub height: u32,
}

/// Color or depth surface described by CB/DB registers.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub base: u64,
    pub format: hal::Format,
    pub width: u32,
    pub height: u32,
    /// Array layers of the resource (3D: depth).
    pub layers: u32,
    pub levels: u32,
    pub ty3d: bool,
    pub mip: u32,
    pub slice: u32,
    /// Address of the stencil plane (depth/stencil surfaces with stencil).
    pub stencil_base: u64,
    /// The depth and the stencil plane's layouts (None: no such plane).
    pub planes: [Option<PlaneTiling>; 2],
    /// Metadata a fast clear writes (DCC of color, HTILE of depth; 0: none).
    pub meta: u64,
    /// `meta` is the colour target's CMASK (FAST_CLEAR without DCC): 4 bits a 8x8 tile, one
    /// a 4x4 quad, set where the quad was drawn; 0 a tile still holding the clear colour.
    pub cmask: bool,
    /// Clear values: CB_COLOR_CLEAR_WORD0/1, or DB_DEPTH_CLEAR and DB_STENCIL_CLEAR.
    pub clear: [u32; 2],
}

/// A fast clear found pending for an image: its metadata and clear values.
#[derive(Clone, Copy)]
pub struct FastClear {
    pub key: ImageKey,
    pub image: hal::Image,
    pub meta: u64,
    pub clear: [u32; 2],
    /// The metadata's first word, known from the fill that wrote it (no read
    /// back after the GPU work).
    pub known: Option<u32>,
    /// A fill's value a later write of unknown data replaced (`PendingClear`).
    pub kept: Option<u32>,
    /// The layers to clear, a bit a layer (`PendingClear`'s fourth field); 0: the whole image.
    pub layers: u128,
}

/// Uses with such clears left to the CPU: by a parallel recorder, on the compute queue, off;
/// layers or levels, writes that mark no stores.
pub static CLEARS_LEFT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// The most attachment clears a gated clear records for one image (`gated_parts`).
const GATED_VIEWS_MAX: u32 = 64;

/// The parts of image `k` a gated clear decides one by one, for the layers its metadata writes
/// reached (`PendingClear`'s mask; 0: the whole image): where a part's code lies after the start
/// of the metadata, its first layer and its layers, as `record_fast_clears` splits them. None: left
/// to the CPU (a volume, or too many levels and layers).
fn gated_parts(k: &ImageKey, layers: u128) -> Option<Vec<(u64, u32, u32)>> {
    if k.ty3d {
        return None;
    }
    let parts = match (layers, meta_layer_bytes(k)) {
        (0, _) | (_, None) => vec![(0, 0, k.layers)],
        (mask, Some(per)) => layer_runs(mask, k.layers).into_iter().map(|(first, n)| (first as u64 * per, first, n)).collect(),
    };
    (k.levels * parts.iter().map(|p| p.2).sum::<u32>() <= GATED_VIEWS_MAX).then_some(parts)
}

/// The runs of consecutive layers in `mask`, of `layers` layers: (first, count).
pub fn layer_runs(mask: u128, layers: u32) -> Vec<(u32, u32)> {
    let top = layers.min(128);
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for j in (0..top).filter(|j| mask >> j & 1 == 1) {
        match runs.last_mut() {
            Some(r) if r.0 + r.1 == j => r.1 += 1,
            _ => runs.push((j, 1)),
        }
    }
    runs
}

/// A fast clear pending by marked writes alone, for the GPU to decide (`Images::gated_clears`).
pub struct GatedClear {
    pub key: ImageKey,
    /// Every level and layer it clears, with the level's width and height.
    pub views: Vec<(hal::ImageView, u32, u32)>,
    /// Where its code is read (for a run of a layered surface's layers: the first one's metadata).
    pub meta: u64,
    pub clear: [u32; 2],
    /// `meta` is its CMASK.
    pub cmask: bool,
    /// The value of the fill the writes may have replaced.
    pub kept: Option<u32>,
    /// The counter of its metadata's page in the write-back's record (buffer, byte offset) and
    /// what it was before the writes.
    pub counter: (hal::Buffer, u64),
    pub before: u32,
}

/// Blocks of a block-compressed texture that GPU work stored through an
/// uncompressed view of its memory (one texel per block), to be copied in.
pub struct BlockCopy {
    pub key: ImageKey,
    /// The view of the whole chain (null when only the tail was written):
    /// its mips `mips`.
    pub src: hal::Image,
    pub dst: hal::Image,
    /// Block grid of mip 0.
    pub width: u32,
    pub height: u32,
    /// The mips copied from `src` (each the same level of both).
    pub mips: Vec<u32>,
    pub layers: u32,
    /// The mip tail stored through a view of the tail block alone (one
    /// swizzle block at the surface's base, a single level the size of the
    /// block in elements: the title's transcoders write the small mips
    /// there): the view and, per tail mip, (mip, x, y, width, height) in
    /// blocks (where the mip sits inside the tail block).
    pub tail: Option<(hal::Image, Vec<(u32, u32, u32, u32, u32)>)>,
    /// The blocks were stored in the texture itself (`Images::placed`): nothing to copy, the stores
    /// are waited for as the copy would have waited.
    pub placed: bool,
    /// Texels of `src` per block and side (4: it is block-compressed itself).
    pub scale: u32,
    from: Option<ImageKey>,
    seq: u64,
}

/// A block view whose blocks were copied into a texture of the same size (`Images::copied`): from
/// its next store on it can be a view of that texture, once the copy is behind that store.
struct Copied {
    into: ImageKey,
    image: hal::Image,
    /// The view's write generation copied.
    seq: u64,
    /// The thread that records the copy: what it records later follows it.
    thread: std::thread::ThreadId,
    ticket: super::exec::QuietTicket,
}

/// New images that started as zeros without an upload (`Images::only_gpu_zeros`): [images, bytes].
pub static NEW_ZEROS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// The least guest bytes looked at for that.
const NEW_ZEROS_MIN: u64 = 4 << 20;

/// Whether the ranges `spans` ([start, end)) together cover all of [lo, hi).
fn covers(spans: &mut [(u64, u64)], lo: u64, hi: u64) -> bool {
    spans.sort_unstable();
    let mut at = lo;
    for &(b, e) in spans.iter() {
        if b > at {
            break;
        }
        at = at.max(e);
    }
    at >= hi
}

#[test]
fn ranges_cover_only_without_a_gap() {
    assert!(covers(&mut [(50, 120), (0, 60)], 10, 100), "in any order, past both ends");
    assert!(covers(&mut [(0, 90), (10, 20), (90, 100)], 10, 100), "one inside another");
    assert!(!covers(&mut [(0, 50), (51, 120)], 10, 100), "a byte between them");
    assert!(!covers(&mut [(11, 120)], 10, 100) && !covers(&mut [(0, 99)], 10, 100) && !covers(&mut [], 10, 100));
}

/// Block views made views of their textures, split from them again ([0], [1]), and texture uses
/// that needed no copy ([2]).
pub static PLACED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `DS_BLOCK_VIEWS=0`: block views keep an image of their own, copied into the texture (before
/// 2026-12-17).
fn block_views_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_BLOCK_VIEWS").map_or(true, |v| v != "0"))
}

/// Whether a texture's image is made to take block stores itself: a block-compressed 2D pool of one
/// level (streamed pages are stored into such; textures with levels keep the copies, whose levels
/// and tails have views of their own).
fn block_viewable(k: &ImageKey) -> bool {
    block_views_on() && is_compressed(k.format) && !k.ty3d && !k.cube && k.levels == 1 && k.layers == 1 && k.width % 4 == 0 && k.height % 4 == 0 && k.width as u64 * k.height as u64 >= 1 << 22
}

#[test]
fn only_single_level_pools_take_block_stores() {
    let pool = ImageKey { width: 11440, height: 11440, layers: 1, levels: 1, format: hal::Format::BC3_UNORM_BLOCK, base: 0x1000, ty3d: false, cube: false };
    if !block_views_on() {
        return;
    }
    assert!(block_viewable(&pool));
    assert!(!block_viewable(&ImageKey { levels: 5, ..pool }), "levels and tails have views of their own");
    assert!(!block_viewable(&ImageKey { layers: 2, ..pool }));
    assert!(!block_viewable(&ImageKey { width: 11442, ..pool }), "a partial block");
    assert!(!block_viewable(&ImageKey { format: hal::Format::R32G32B32A32_UINT, ..pool }));
    assert!(!block_viewable(&ImageKey { width: 512, height: 512, ..pool }));
}

/// UNORM equivalent of sRGB formats (storage views cannot be sRGB).
fn storage_format(f: hal::Format) -> hal::Format {
    match f {
        hal::Format::R8G8B8A8_SRGB => hal::Format::R8G8B8A8_UNORM,
        hal::Format::R8G8_SRGB => hal::Format::R8G8_UNORM,
        hal::Format::R8_SRGB => hal::Format::R8_UNORM,
        x => x,
    }
}

/// The format of a storage view for a T#'s channel order (DST_SEL). The console applies the order
/// to image stores as it does to loads, the other way round: component k goes to the memory
/// component DST_SEL names for it, so that a load through the same T# returns what was stored.
/// Host storage views take no swizzle; the one order titles store colours in besides memory's own,
/// BGRA, is a host format of its own (a UE5 title's G-buffer is written so from compute). `Err`:
/// another order, or a device that cannot store to the host format: the view keeps memory's order
/// and the shader reorders (`shader_order`).
fn storage_order(f: hal::Format, dst_sel: u16) -> Result<hal::Format, ()> {
    use hal::Format as F;
    let order = [dst_sel & 7, dst_sel >> 3 & 7, dst_sel >> 6 & 7, dst_sel >> 9 & 7];
    // (Constants, 0 and 1, take nothing from a store; one component repeated stores its first.)
    let n = match f {
        F::R8G8B8A8_UNORM | F::A2B10G10R10_UNORM_PACK32 | F::R16G16B16A16_UNORM | F::R16G16B16A16_SFLOAT | F::R32G32B32A32_SFLOAT | F::R8G8B8A8_UINT | F::R8G8B8A8_SNORM => 4,
        F::R8G8_UNORM | F::R16G16_UNORM | F::R16G16_SFLOAT | F::R32G32_SFLOAT | F::R32G32_UINT => 2,
        F::B10G11R11_UFLOAT_PACK32 => 3,
        // (One channel, read from any component: an alpha-only texture, DST_SEL 000X, stores the
        // alpha. Bink's movie planes in Insomniac's games are copied through such T#s.)
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::R16_UNORM | F::R16_SNORM | F::R16_SFLOAT | F::R16_UINT | F::R16_SINT | F::R32_SFLOAT | F::R32_UINT | F::R32_SINT => 1,
        _ => return Ok(f),
    };
    // (Each memory component from the first component that names it, or from none.)
    if (0..n).all(|m| order.iter().position(|&o| o as usize == 4 + m).is_none_or(|k| k == m)) || order.iter().all(|&o| o == order[0]) {
        return Ok(f);
    }
    if order[..3] == [6, 5, 4] && matches!(order[3], 0 | 1 | 7) {
        let swapped = match f {
            F::R8G8B8A8_UNORM => F::B8G8R8A8_UNORM,
            F::A2B10G10R10_UNORM_PACK32 => F::A2R10G10B10_UNORM_PACK32,
            _ => return Err(()),
        };
        static CAN: [std::sync::OnceLock<bool>; 2] = [const { std::sync::OnceLock::new() }; 2];
        if *CAN[(f != F::R8G8B8A8_UNORM) as usize].get_or_init(|| <hal::B as hal::Backend>::format_caps(swapped).contains(hal::FormatCaps::STORAGE)) {
            return Ok(swapped);
        }
    }
    Err(())
}

/// The T#'s DST_SEL when a storage view of it cannot give its channel order, so the program's own
/// stores and loads must (`ResSpec::Image::order`); else 0.
pub fn shader_order(format: u16, dst_sel: u16) -> u16 {
    match img_layout(format) {
        Some(l) if !is_depth(l.format) && storage_order(storage_format(l.format), dst_sel).is_err() => dst_sel,
        _ => 0,
    }
}

/// Things with a span of memory, by address and size (a map per power of two): those a write covers
/// are found without looking at the others near it. (One map by address, searched from the largest
/// span below each write, cost Galactic Racer's graphics command processor 11 us a dispatch.)
pub(super) struct SpanIndex<K> {
    by_size: Vec<std::collections::BTreeMap<u64, Vec<(u64, K)>>>,
}

impl<K> Default for SpanIndex<K> {
    fn default() -> Self {
        Self { by_size: (0..64).map(|_| Default::default()).collect() }
    }
}

impl<K: Copy + PartialEq> SpanIndex<K> {
    pub fn is_empty(&self) -> bool {
        self.by_size.iter().all(|m| m.is_empty())
    }

    /// Whether `k` was not there with this span.
    pub fn insert(&mut self, base: u64, span: u64, k: K) -> bool {
        let at = &mut self.by_size[span.max(1).ilog2() as usize];
        if at.get(&base).is_some_and(|v| v.contains(&(span, k))) {
            return false;
        }
        self.remove(base, &k);
        self.by_size[span.max(1).ilog2() as usize].entry(base).or_default().push((span, k));
        true
    }

    pub fn contains(&self, base: u64, k: &K) -> bool {
        self.by_size.iter().any(|m| m.get(&base).is_some_and(|v| v.iter().any(|x| x.1 == *k)))
    }

    pub fn remove(&mut self, base: u64, k: &K) {
        for m in &mut self.by_size {
            if let Some(v) = m.get_mut(&base) {
                v.retain(|x| x.1 != *k);
                if v.is_empty() {
                    m.remove(&base);
                }
            }
        }
    }

    /// Those [b, b+n) covers whole, unless it is much larger (over twice the span and 64 KiB).
    pub fn covered(&self, b: u64, n: u64, mut f: impl FnMut(K)) {
        let end = b.saturating_add(n);
        for (c, m) in self.by_size.iter().enumerate() {
            // (Spans here are under 2 << c.)
            if m.is_empty() || 1u64 << c > n || n > (4u64 << c.min(60)).saturating_add(64 << 10) {
                continue;
            }
            for (&base, v) in m.range(b..end) {
                for &(span, k) in v {
                    if base.saturating_add(span) <= end && n <= (2 * span).saturating_add(64 << 10) {
                        f(k);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod meta_now_tests {
    use super::*;

    fn key(base: u64) -> ImageKey {
        ImageKey { base, width: 64, height: 64, layers: 1, levels: 1, format: hal::Format::R8G8B8A8_UNORM, ty3d: false, cube: false }
    }

    #[test]
    fn images_are_found_by_the_metadata_they_have_now() {
        let mut m = MetaNow::default();
        m.insert(key(1), (0x1000, 1));
        m.insert(key(2), (0x1000, 1));
        m.insert(key(3), (0, 1));
        assert_eq!(m.at(0x1000), [key(1), key(2)]);
        assert!(m.at(0).is_empty() && m.contains_key(&key(3)));
        // Bound again: the frame alone, then another address.
        m.insert(key(1), (0x1000, 2));
        assert_eq!((m.at(0x1000).len(), m.get(&key(1))), (2, Some(&(0x1000, 2))));
        m.insert(key(1), (0x2000, 3));
        assert_eq!((m.at(0x1000), m.at(0x2000)), (&[key(2)][..], &[key(1)][..]));
        assert_eq!(m.remove(&key(2)), Some((0x1000, 1)));
        assert_eq!(m.remove(&key(2)), None);
        assert!(m.at(0x1000).is_empty());
    }
}

#[cfg(test)]
mod evict_age_tests {
    #[test]
    fn an_evicted_texture_made_again_counts_once() {
        assert_eq!([0, 9, 10, 29, 30, 119, 120].map(super::again_class), [Some(0), Some(0), Some(1), Some(1), Some(2), Some(2), None]);
    }

    /// Rounds that help no refused image come further and further apart (`make_room`).
    #[test]
    fn room_rounds_back_off() {
        assert_eq!(super::room_wait(0, false, 1 << 40), 250, "the first");
        assert_eq!([250, 500, 1000, 2000, 4000].map(|l| super::room_wait(l, false, l)), [500, 1000, 2000, 4000, 4000]);
        assert_eq!(super::room_wait(4000, true, 4000), 250, "one was made since");
        assert_eq!(super::room_wait(4000, false, 60_000), 250, "long ago");
    }

    /// The eviction ages follow the flip rate below 30 a second, and are the constants above it.
    #[test]
    fn evict_age_follows_a_low_rate() {
        assert_eq!([None, Some(400), Some(120), Some(12), Some(0)].map(|f| super::age_at(false, f)), [120, 120, 120, 12, 8]);
        assert_eq!([None, Some(60), Some(3), Some(0)].map(|f| super::age_at(true, f)), [30, 30, 4, 4]);
    }
}

#[cfg(test)]
mod retire_tests {
    use super::{MOVED_AGE, MOVED_FROM, RETIRE_AGE, retire_age};

    #[test]
    fn replaced_images_go_sooner_after_a_move() {
        // (Targets written over in turn while driving: 450 MB, used again every 16 flips.)
        assert_eq!(retire_age(450 << 20), RETIRE_AGE);
        assert_eq!(retire_age(MOVED_FROM), MOVED_AGE);
    }
}

#[cfg(test)]
mod span_index_tests {
    use super::SpanIndex;

    #[test]
    fn covered_as_by_a_look_at_each() {
        let mut x = 7u64;
        let mut rnd = |n: u64| {
            x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (x >> 33) % n
        };
        let mut index = SpanIndex::default();
        let mut all: Vec<(u64, u64, u32)> = Vec::new();
        for k in 0..400u32 {
            let (base, span) = (rnd(4096) << 16, (rnd(1 << 10) + 1) << (8 + rnd(12)));
            assert!(index.insert(base, span, k) && !index.insert(base, span, k));
            all.push((base, span, k));
        }
        // One takes another span, some go.
        let (base, _, k) = all[5];
        assert!(index.insert(base, 12345, k));
        all[5].1 = 12345;
        for (base, _, k) in all.drain(..50).skip(10).collect::<Vec<_>>() {
            assert!(index.contains(base, &k));
            index.remove(base, &k);
            assert!(!index.contains(base, &k));
        }
        for k in 0..10u32 {
            for base in 0..4096u64 {
                index.remove(base << 16, &k);
            }
        }
        for _ in 0..2000 {
            let bits = 9 + rnd(20);
            let (b, n) = (rnd(4096) << 16, rnd(1 << bits));
            let end = b + n;
            let mut want: Vec<u32> = all.iter().filter(|&&(a, s, _)| b <= a && a < end && a + s <= end && n <= 2 * s + (64 << 10)).map(|x| x.2).collect();
            let mut got = Vec::new();
            index.covered(b, n, |k| got.push(k));
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "{b:#x}+{n:#x}");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageKey {
    pub base: u64,
    pub format: hal::Format,
    pub width: u32,
    pub height: u32,
    /// Array layers (cube faces), or depth of 3D images.
    pub layers: u32,
    pub levels: u32,
    pub ty3d: bool,
    pub cube: bool,
}

pub struct Image {
    pub image: hal::Image,
    pub key: ImageKey,
    /// Views by (format, type, base mip, mips, base layer, layers, swizzle,
    /// usage: 0 sampled, 1 storage, 2 attachment). Usage is part of the key:
    /// a view created for one usage is not valid for another.
    views: HashMap<(hal::Format, hal::ViewDim, u32, u32, u32, u32, [u8; 4], u32), hal::ImageView>,
    /// Written by the GPU: guest memory is no longer its source.
    pub gpu_written: bool,
    /// Write-tracking region of the guest bytes the upload came from.
    source: Option<u32>,
    /// Sampled hashes of those bytes, one per page slice. None after a hashless remap.
    hashes: Option<[u64; SLICES]>,
    /// Frame of the last slice check.
    checked_frame: u64,
    /// Generation of its last binding as a storage image (see `Images::write_seq`).
    write_gen: u64,
    /// This allocation has also been written through an attachment, copy or guest overwrite.
    /// Storage binding generations alone cannot order those writes.
    unsequenced_write: bool,
    /// Block-compressed textures: generation of the block view last copied
    /// in (see `take_block_copies`).
    block_gen: u64,
    /// The (mip, layer)s whose blocks GPU work wrote through block views
    /// (block copies), with the hash of their own guest bytes then
    /// (`own_part_hash`): guest memory never holds those blocks, so a
    /// re-upload leaves such a part as it is while its guest bytes stay
    /// the same (`choose_2d`).
    gpu_parts: Vec<(u32, u32, u64)>,
    /// `track::settled_gen` of `source` just before a part's hash in `gpu_parts` was taken, by
    /// (mip, layer): while it stands nothing is known to have written those bytes.
    part_gens: Vec<(u32, u32, u32)>,
    /// GPU-written images: the write generation of each mip level a
    /// storage view last had as its base (a storage view writes its base
    /// level only), 0 for levels never bound so (`block_copies`).
    mip_gens: Vec<u64>,
    /// Guest bytes of its layout and the T# that described it exactly (0 /
    /// None: not seen through a T#): GPU buffer writes over GPU-owned images.
    span: u64,
    layout: Option<Tsharp>,
    /// GPU buffer writes or CP DMA covered all of its guest bytes since its
    /// last use: guest memory holds its contents (`reload_overwritten`).
    overwritten: bool,
    /// The shader that last bound it as a storage image (diagnosis:
    /// `fillimg cs=`).
    writer: u64,
    /// Its tracked region's generation (`track::gen_of`; with `source`).
    source_gen: Option<&'static std::sync::atomic::AtomicU32>,
    /// Tracked generation verified by a complete successful upload for native sampling.
    native_source_gen: Option<(u32, u32)>,
    /// Its device memory and bytes, and the frame of its last use.
    mem: hal::ImageMemory,
    bytes: u64,
    used: UseStamp,
}

impl Image {
    /// GPU work stores the (mip, layer)s `want`, laid out in guest memory as `t` says: they are its
    /// own (`gpu_parts`) while the guest bytes under them stay as they are now.
    fn note_stored_parts(&mut self, t: &Tsharp, want: Vec<(u32, u32)>) {
        // (Taken before the bytes are read: a write meanwhile moves it.)
        let now = self.source.and_then(super::track::settled_gen);
        let due = parts_to_hash(&self.part_gens, now, want);
        if due.is_empty() {
            return;
        }
        let parts = own_parts(&self.key, t, due);
        self.part_gens.retain(|g| !parts.iter().any(|p| (p.0, p.1) == (g.0, g.1)));
        if let Some(g) = now {
            self.part_gens.extend(parts.iter().map(|p| (p.0, p.1, g)));
        }
        note_gpu_parts(&mut self.gpu_parts, parts);
    }
}

/// An image's use stamp: the frame of its last lookup, memoized lookups
/// included, so that the least recently used images can go when video
/// memory runs short (`Images::evict`). Leaked (8 bytes per image ever
/// made): the memos read it without the cache's lock.
#[derive(Clone, Copy)]
pub struct UseStamp(&'static Stamps);

/// An image's use stamp and the frames draws wrote it (`UseStamp::drawn`:
/// the last such frame shifted left by 16, a bit per frame before it).
pub struct Stamps {
    used: std::sync::atomic::AtomicU64,
    drawn: std::sync::atomic::AtomicU64,
}

impl UseStamp {
    fn new(frame: u64) -> Self {
        UseStamp(Box::leak(Box::new(Stamps { used: std::sync::atomic::AtomicU64::new(frame), drawn: std::sync::atomic::AtomicU64::new(0) })))
    }

    /// Notes a use in `frame` (one store per image and frame).
    #[inline]
    pub fn stamp(&self, frame: u64) {
        if self.0.used.load(std::sync::atomic::Ordering::Relaxed) < frame {
            self.0.used.store(frame, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn get(&self) -> u64 {
        self.0.used.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Notes that a draw writes the image as an attachment in `frame` (one
    /// store per image and frame; racing threads may lose a frame's bit).
    #[inline]
    pub fn stamp_drawn(&self, frame: u64) {
        let v = self.0.drawn.load(std::sync::atomic::Ordering::Relaxed);
        let last = v >> 16;
        if last == frame && v & 1 != 0 {
            return;
        }
        let mask = match frame.checked_sub(last) {
            Some(d) if d < 16 => ((v & 0xFFFF) << d) | 1,
            _ => 1,
        };
        self.0.drawn.store(frame << 16 | (mask & 0xFFFF), std::sync::atomic::Ordering::Relaxed);
    }

    /// The last frame GPU work wrote the image (draws to it as an attachment, a binding as a
    /// storage image), if any.
    pub fn last_drawn(&self) -> Option<u64> {
        let v = self.0.drawn.load(std::sync::atomic::Ordering::Relaxed);
        (v != 0).then_some(v >> 16)
    }

    /// In how many of the 4 frames before `frame` draws wrote the image.
    pub fn drawn_before(&self, frame: u64) -> u32 {
        let v = self.0.drawn.load(std::sync::atomic::Ordering::Relaxed);
        let last = v >> 16;
        let Some(d) = frame.checked_sub(last) else { return 0 };
        if d >= 5 {
            return 0;
        }
        // Bit j of `rel`: drawn in frame `frame - j`.
        let rel = (v & 0xFFFF) << d;
        (rel & 0b11110).count_ones()
    }
}

impl PartialEq for UseStamp {
    fn eq(&self, o: &Self) -> bool {
        std::ptr::eq(self.0, o.0)
    }
}

impl Eq for UseStamp {}

impl std::fmt::Debug for UseStamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "used at {}", self.get())
    }
}

/// An image the cache dropped (`Images::evict`, `grow_layers`), destroyed
/// once no batch can use it any more (`exec::bury_images`).
pub struct Evicted {
    pub image: hal::Image,
    pub mem: hal::ImageMemory,
    pub views: Vec<hal::ImageView>,
    /// Its memory's size (`create_image`'s), bytes.
    pub bytes: u64,
}

/// Video memory of the cached images, bytes.
static IMAGE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// GPU-written images evicted for another's writes over their memory (`Images::superseded`):
/// [count, bytes].
static SUPERSEDED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Images evicted: [count, bytes, eviction rounds].
static EVICTED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Textures `Images::evict` let go that were made again within each of `AGAIN_SECS` (counted at
/// the first that holds): [count, bytes]. Many at once: the eviction drops what the title still
/// uses, and the age, not the mark, is wrong (MB-28).
static EVICTED_AGAIN: [[std::sync::atomic::AtomicU64; 2]; AGAIN_SECS.len()] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; AGAIN_SECS.len()];
const AGAIN_SECS: [u64; 3] = [10, 30, 120];

/// Which of `AGAIN_SECS` a texture made again `secs` after its eviction counts in.
fn again_class(secs: u64) -> Option<usize> {
    AGAIN_SECS.iter().position(|&s| secs < s)
}

/// `EVICTED_AGAIN` for the status line.
fn evicted_again_part() -> String {
    let v: Vec<String> = AGAIN_SECS
        .iter()
        .zip(&EVICTED_AGAIN)
        .map(|(s, c)| format!("{s} s: {} ({} MiB)", c[0].load(std::sync::atomic::Ordering::Relaxed), c[1].load(std::sync::atomic::Ordering::Relaxed) >> 20))
        .collect();
    format!(", of them made again within {}", v.join(", "))
}
/// An uploaded image is evicted under pressure only when unused for this
/// many frames. GPU-written ones, whose contents guest memory does not
/// hold, are never evicted: evicting those unused for 600 frames (data a
/// level load wrote and drew much later) lost 4-2's architecture in a
/// stress tour, and taking images over memory the title unmapped for dead
/// broke every level (the title maps its direct memory again with its
/// contents; 2026-10-19).
const EVICT_AGE: u64 = 120;

/// `EVICT_AGE` (under pressure `EVICT_AGE_PRESSURE`) at the rate of the last seconds: the flips
/// of 4 s (1 s), at least 8 (4), never more than the constant. At 30 flips a second and above the
/// constants themselves. GTA VI at 2-3 flips a second, 2026-12-19: 120 flips were 40-60 s, every
/// texture of a drive through the city counted as in use, and video memory filled to its budget
/// with the eviction's mark 2 GB below. (`tune evict_by_time`; off: the constants.)
fn evict_age(pressure: bool) -> u64 {
    age_at(pressure, if super::tune::evict_by_time() { super::exec::flips_in(if pressure { 1 } else { 4 }) } else { None })
}

fn age_at(pressure: bool, flips: Option<u64>) -> u64 {
    let (least, most) = if pressure { (4, EVICT_AGE_PRESSURE) } else { (8, EVICT_AGE) };
    flips.map_or(most, |f| f.clamp(least, most))
}

/// Cold uploaded textures parked with purgeable memory (`Images::park_cold`), which the OS may
/// take under memory pressure. On by default where the backend has purgeable memory (Metal);
/// `DS_PURGEABLE=0` opts out, `=1` parks without it too.
pub(crate) fn purgeable() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PURGEABLE").map_or(<hal::B as hal::Backend>::PURGEABLE, |v| v.trim() != "0"))
}

/// A texture `park_cold` took out of the cache.
struct Parked {
    img: Image,
    ticket: super::exec::QuietTicket,
    /// Its memory purgeable now.
    volatile: bool,
    /// The flip it was parked.
    at: u64,
}

/// Parked textures: [parked, made purgeable, taken back as they were, taken back purged (made
/// anew), replaced by a new image of their key, destroyed past the cap].
pub(crate) static PARK_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// The parked textures' counts, for the log.
pub(crate) fn park_line(now: Option<usize>) -> String {
    let s: Vec<u64> = PARK_STATS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
    format!(
        "parked textures (DS_PURGEABLE): {} now, {} MiB purgeable ({} MiB of it taken by the OS); {} parked, {} made purgeable, {} taken back as they were, {} taken back purged (made anew), {} replaced, {} destroyed past the cap",
        now.map_or("?".to_string(), |n| n.to_string()),
        PARKED_BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20,
        PURGED_NOW.load(std::sync::atomic::Ordering::Relaxed) >> 20,
        s[0], s[1], s[2], s[3], s[4], s[5]
    )
}

/// Bytes of parked textures whose memory the OS has taken (at the last `park_settle`).
pub(crate) static PURGED_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes of parked textures whose memory is purgeable.
pub(crate) static PARKED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The age for a texture in video memory while video memory is under pressure (`under_pressure`,
/// with the system-memory fallback on): it comes back in system memory (`create_texture`), so
/// the video memory it held goes to the mirror. Tried without the fallback on 2026-11-22 small
/// hours, when evicted textures came back in video memory: no effect above the tour's spread
/// (TRIED.md).
const EVICT_AGE_PRESSURE: u64 = 30;
/// Flips a superseded GPU-written image (`Images::superseded`) stays unused before it may be
/// evicted while video memory is under pressure: its contents are gone on the console already,
/// and one drawn every frame is never superseded. (STAR WARS Galactic Racer's race, 2026-12-15:
/// GPU-written images held 10.8 GB, allocations failed from 13.4 of 16.3 GB on RADV, and the
/// tonemapping and composition draws, skipped, left a white screen.)
const SUPERSEDED_AGE_PRESSURE: u64 = 4;
/// Video-memory budget checks at most this often.
const EVICT_CHECK_MS: u64 = 500;
/// `Images::retire`: flips unused, the least bytes of an image, the most bytes a check.
const RETIRE_AGE: u64 = 30;
/// `RETIRE_AGE` once replaced images of at least `MOVED_FROM` bytes wait: the title moved its
/// transient targets (a cut, a crash), and the next move needs the room.
const MOVED_AGE: u64 = 4;
const MOVED_FROM: u64 = 1 << 30;
/// `Images::retire` at most this often.
const RETIRE_CHECK_MS: u64 = 50;
/// Percent of the video-memory budget past which freed images' memory goes back to the driver,
/// as much as is over it.
const KEEP_UNDER_PCT: u64 = 95;
const RETIRE_FROM: u64 = 8 << 20;
const RETIRE_MAX: u64 = 4 << 30;
/// [images retired, their bytes].
pub static RETIRED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Render sizes the title left (`note_left_size`, from `dispmode`'s mode pulses): (width, height,
/// the frame the change began). The title makes its render targets anew at the new size, and the
/// old size's stay: GPU-written images are never evicted, so each Render Scale change, window
/// resize or switch to fullscreen at another size left one more set in video memory for the rest
/// of the session (issue #1's 0.1.6 log: 7.3 GB of GPU-written images after nine Render Scale
/// changes against 1.9 GB at one size; the textures evicted in 810 rounds against 7; FINDINGS.md
/// 2026-11-26). Once a change settled (`LEFT_SETTLE` frames), the GPU-written images of the old
/// size and of the sizes the title derives from it (`left_sizes`: half, its targets at half
/// resolution, and a twelfth rounded up, its fog volumes; seen idle after each change, 2026-11-26
/// -011841) that were in use up to the change (within `LEFT_RECENT` frames before it) and no frame
/// used after its pulse (`LEFT_PULSE` frames from its start) are freed (`free_left_targets`;
/// `DS_LEFT_TARGETS=0`: kept, as before). The display buffers are never among them; other images of
/// the output size are, when the idle test says so (since 2026-11-26 morning: Cinematic's own
/// render size is the output's, and that size's set, ~1.1 GB at 4K, had stayed when a Visual Mode
/// change left it; until then a review of 2026-11-26 night had the output's half excluded too,
/// which kept a 1080p window's 100% set), and an image idle before the change stays whatever its size
/// (data a level load wrote and draws much later: evicting idle GPU-written images lost 4-2's
/// architecture, TRIED.md 2026-10-19). A later use makes the image anew: the title draws a target
/// before it reads it.
static LEFT_SIZES: Mutex<Vec<(u32, u32, u64)>> = Mutex::new(Vec::new());
/// Frames within which an image sharing a reached metadata address must have been used to take
/// the write too (`Images::meta_reach`; issue #6's pair is used every frame).
const META_SHARE_RECENT: u64 = 4;
const LEFT_SETTLE: u64 = 300;
const LEFT_PULSE: u64 = 30;
const LEFT_RECENT: u64 = 60;
/// Freed by `free_left_targets`: [images, bytes, sizes handled].
static LEFT_FREED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn left_targets_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEFT_TARGETS").ok().as_deref() != Some("0"))
}

/// Diagnosis (`DS_LEFT_CENSUS=1`): each pass also logs the GPU-written images no frame used since
/// the change, by size (a scan of the whole cache under its lock, so not by default: the review of
/// 2026-11-26 night).
fn left_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LEFT_CENSUS").ok().as_deref() == Some("1"))
}

/// The sizes of a render size's targets: its own, half (rounded down: 2560x1440's 1280x720) and a
/// twelfth rounded up (2560x1440's 214x120, the fog volumes).
fn left_sizes(w: u32, h: u32) -> [(u32, u32); 3] {
    [(w, h), (w / 2, h / 2), (w.div_ceil(12), h.div_ceil(12))]
}

/// A render size the title left (`dispmode::tick`, at the pulse that changes it).
pub fn note_left_size(w: u32, h: u32) {
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    LEFT_SIZES.lock().push((w, h, frame));
}

/// Frees the render targets of the sizes the title left, once each change settled (see
/// `LEFT_SIZES`; the completion thread, from `maybe_evict`).
fn free_left_targets(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let due: Vec<(u32, u32, u64)> = {
        let mut g = LEFT_SIZES.lock();
        if !g.iter().any(|e| frame >= e.2 + LEFT_SETTLE) {
            return;
        }
        let (due, keep): (Vec<_>, Vec<_>) = g.iter().copied().partition(|e| frame >= e.2 + LEFT_SETTLE);
        *g = keep;
        due
    };
    if !left_targets_on() {
        return;
    }
    // (The display buffers are the output's own and stay whatever their use; read before the
    // images' lock, which the display's code never takes after its own.)
    let displays: Vec<u64> = (0..16).filter_map(|i| crate::hle::libs::videoout::display_buffer(i).map(|(d, _)| d.addr)).collect();
    let Some(mut g) = IMAGES.try_lock() else {
        LEFT_SIZES.lock().extend(due);
        return;
    };
    let Some(im) = g.as_mut() else { return };
    let (cw, ch) = crate::dispmode::render_size();
    let mut out = Vec::new();
    for &(w, h, at) in &due {
        // (Back at that size meanwhile: its targets are the title's again.)
        if (cw, ch) == (w, h) {
            continue;
        }
        // (No size is kept for being the current set's or the output's: Cinematic's own render
        // size is the output's, and the idle test below tells the left targets from those in use,
        // a new size's being used after the change. The review of 2026-11-26 found the output
        // size's set (~1.1 GB) kept when left, and a 1080p set left for 2160 kept for being
        // 2160's half.)
        let sizes: Vec<(u32, u32)> = left_sizes(w, h).to_vec();
        let of_size = |k: &ImageKey, i: &Image| i.gpu_written && sizes.contains(&(k.width, k.height)) && !displays.contains(&k.base);
        let left = |i: &Image| i.used.get() + LEFT_RECENT >= at && i.used.get() <= at + LEFT_PULSE;
        let (mut keys, mut kept) = (Vec::new(), 0usize);
        for (k, i) in im.map.iter() {
            if of_size(k, i) {
                if left(i) {
                    keys.push(*k);
                } else {
                    kept += 1;
                }
            }
        }
        let (mut n, mut bytes) = (0u64, 0u64);
        for k in keys {
            if let Some((e, b, _)) = im.drop_image(&k) {
                out.push(e);
                n += 1;
                bytes += b;
            }
        }
        // (Diagnosis, `DS_LEFT_CENSUS=1`: what else no frame used since the change, by size.)
        let rest: Vec<String> = if left_census_on() {
            let mut idle: HashMap<(u32, u32), (u64, u64)> = HashMap::default();
            for (k, i) in im.map.iter() {
                if i.gpu_written && i.used.get() <= at + LEFT_PULSE {
                    let e = idle.entry((k.width, k.height)).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += i.bytes;
                }
            }
            let mut idle: Vec<((u32, u32), (u64, u64))> = idle.into_iter().collect();
            idle.sort_unstable_by(|a, b| b.1 .1.cmp(&a.1 .1));
            idle.iter().take(8).map(|((iw, ih), (c, b))| format!("{iw}x{ih} {c} ({} MiB)", b >> 20)).collect()
        } else {
            Vec::new()
        };
        LEFT_FREED[0].fetch_add(n, Relaxed);
        LEFT_FREED[1].fetch_add(bytes, Relaxed);
        LEFT_FREED[2].fetch_add(1, Relaxed);
        crate::info!(
            "images: the render size {w}x{h} the title left at frame {at}: {n} GPU-written images of its sizes ({}) freed ({} MiB), {kept} kept (used since, or idle before){}",
            sizes.iter().map(|(a, b)| format!("{a}x{b}")).collect::<Vec<_>>().join(", "),
            bytes >> 20,
            if !left_census_on() { String::new() } else { format!("; GPU-written images no frame used since, by size: {}", if rest.is_empty() { "none".to_string() } else { rest.join(", ") }) }
        );
    }
    drop(g);
    if !out.is_empty() {
        super::exec::bury_images(out);
    }
}
/// Flips within which a GPU-written image was used for `promote_written` to take it.
const PROMOTE_USED: u64 = 4;
/// When `written_to_promote` looks next (`pressure_clock_ms`): later after a move that got no video
/// memory.
static PROMOTE_NEXT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The GPU-written image to move back from system memory now, if any (`DS_PROMOTE_WRITTEN=1`;
/// off by default). Images made while video memory was short (a level's load) stay in system memory
/// for as long as they live: a texture comes back by an eviction and an upload (`promote`), but an
/// image the GPU wrote has its contents nowhere else. Off: in the race it was made for, the images
/// left there were ones the title had stopped using, and the frame rate was the same (2026-12-17).
/// Asked once a flip by the graphics command processor; looks every `PROMOTE_EVERY_MS`, and
/// only while no pressure is on and the image fits under the eviction mark (`tune vram_high`).
pub fn written_to_promote() -> Option<ImageKey> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    const PROMOTE_EVERY_MS: u64 = 250;
    let on = *ON.get_or_init(|| std::env::var("DS_PROMOTE_WRITTEN").is_ok_and(|v| v == "1"));
    if hal::memory_stats().system_bytes == 0 {
        return None;
    }
    let ms = pressure_clock_ms();
    // (What is there and why it stays, every 10 s while profiling.)
    static SAY_NEXT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if super::exec::profiling() && ms >= SAY_NEXT_MS.load(Relaxed) {
        SAY_NEXT_MS.store(ms + 10_000, Relaxed);
        let census = IMAGES.try_lock().and_then(|g| g.as_ref().map(|im| im.system_census(super::FRAMES.load(Relaxed), 14)));
        let (used, budget) = hal::device_budget().unwrap_or_default();
        crate::info!("images: in system memory at flip {}: {}; video memory {} of {} MiB ({} MiB idle in slabs), mark {} MiB, under pressure {}", super::FRAMES.load(Relaxed), census.unwrap_or_default(), used >> 20, budget >> 20, hal::idle_image_bytes() >> 20, (budget / 100 * super::tune::vram_high()) >> 20, under_pressure());
    }
    if !on || under_pressure() {
        return None;
    }
    if ms < PROMOTE_NEXT_MS.load(Relaxed) {
        return None;
    }
    PROMOTE_NEXT_MS.store(ms + PROMOTE_EVERY_MS, Relaxed);
    let (used, budget) = hal::device_budget()?;
    let room = (budget / 100 * super::tune::vram_high()).saturating_sub(used);
    let g = IMAGES.try_lock()?;
    g.as_ref()?.written_to_promote(super::FRAMES.load(Relaxed), room)
}

/// Textures moved back from system memory a check at most (`promote`), bytes: each comes back at
/// its next use as an upload.
const PROMOTE_MAX: u64 = 128 << 20;

/// On a card with less than `SMALL_CARD` of room for the game (`vk::card_room`), an image of
/// `BIG_IMAGE` bytes or more is made in system memory from the start (render targets, grown depth
/// images, storage images and textures; `create_in`): the shadow atlas's depth (320 MiB), the
/// lighting volumes (~280 MiB), texture arrays (342 and 86 MiB) and the title's 3840x2160 RGBA16F
/// targets (63 MiB each) among them. The mirror then has the room it needs to draw right
/// (NVIDIA's sparse buffers take video memory only). In a 4 GB room the mirror got ~1.8 of its
/// ~2.5 GB: 82-116 million placements went without it over a tour and one of three tours drew
/// 8-2 with most of its geometry missing (2026-11-22); at 64 MiB the census still found 1.11 GB
/// of GPU-written images and 0.51 GB of textures in video memory. The cost: the GPU reads and
/// writes those images across the bus on such a card.
/// Under `TINY_CARD` (a 4 GB card leaves a game ~3.5 GB) the line is `BIG_IMAGE_TINY`: at 3.5 GB
/// the 32 MiB line left 0.82 GB of render targets in video memory, the mirror got 1.73 GB and 8-2
/// drew wrong (19.2), 85 million placements without the mirror (-115433); nearly every render
/// target then goes to system memory, read and written across the bus on such a card.
const SMALL_CARD: u64 = 5632 << 20;
const BIG_IMAGE: u64 = 32 << 20;
const TINY_CARD: u64 = 4608 << 20;
const BIG_IMAGE_TINY: u64 = 8 << 20;

/// Whether `key` is such an image on such a card (`SMALL_CARD`, with the fallback on).
fn big_on_small_card(key: &ImageKey) -> bool {
    if !hal::system_fallback() {
        return false;
    }
    // (The room the process has, not the heap's size alone: a 6 GB card's heap is past the line,
    // its room is not; issue #27.)
    let card = hal::card_room();
    let line = if card < TINY_CARD { BIG_IMAGE_TINY } else if card < SMALL_CARD { BIG_IMAGE } else { return false };
    // (Block-compressed formats: `texel_bytes` is a 4x4 block's; until the pre-release review of
    // 2026-11-22 afternoon a texel was counted as a block, every BC texture 16 times its size.)
    let (w, h) = if is_compressed(key.format) { (key.width.div_ceil(4), key.height.div_ceil(4)) } else { (key.width, key.height) };
    w as u64 * h as u64 * key.layers.max(1) as u64 * texel_bytes(key.format).max(1) as u64 >= line
}
/// Textures made without their top level's memory (issue #27: a 6 GB laptop card in a 16 GB PC
/// could hold the 1-1 walk's textures in neither heap at 1080p, and floors and stairs went
/// black). On a small card (`SMALL_CARD`) whose device makes sparse images (`vk::sparse_images`)
/// a block-compressed 2D texture of `TOP_OUT_MIN` texels or more a side is a sparse image with
/// no memory under its top level: its sampled views start at the second level (a least level of
/// detail of 1), its uploads leave the top level out (`choose_2d`), and its size, levels and
/// coordinates stay the title's (size queries, texel fetches and every level's place). It takes
/// about a quarter of its memory; it is drawn at half its resolution where its top level would
/// show. One the GPU is to write is made again whole (`image_for`, `take_block_copies`).
/// `DS_TOP_OUT=0` never, `1` on any card (a test).
/// The same sparse images serve `TextureMemory` (`mip_drop`): there a texture leaves out its first
/// one or two levels on any card, by the player's choice. By key: the levels left out.
static TOP_OUT: Mutex<Option<HashMap<ImageKey, u32>>> = Mutex::new(None);
/// Keys made again whole after the GPU wrote them: never made without their top level again.
static KEEP_WHOLE: Mutex<Option<std::collections::HashSet<ImageKey>>> = Mutex::new(None);
/// [made so, bytes of memory they took, bytes they left out, made again whole, made whole for a
/// format or bind that would not do].
pub static TOP_OUT_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const TOP_OUT_MIN: u32 = 512;

thread_local! {
    /// This thread makes a texture's memory (`create_texture`), not a render target's.
    static TEXTURE_ALLOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `TEXTURE_ALLOC` set while it lives.
struct TextureAlloc(bool);

impl TextureAlloc {
    fn new() -> Self {
        TextureAlloc(TEXTURE_ALLOC.with(|t| t.replace(true)))
    }
}

impl Drop for TextureAlloc {
    fn drop(&mut self) {
        TEXTURE_ALLOC.with(|t| t.set(self.0));
    }
}

/// Whether memory past this process's budget goes to system memory for the image being made
/// (`slab::own`): a texture's always, a render target's only on a small card (`SMALL_CARD`). On a
/// larger card a render target, drawn and read every frame, keeps video memory past the budget as
/// in 0.1.9 rather than slowing every frame from system memory for its lifetime (the review of
/// 2026-12-02); textures there have their own fallbacks and the mirror its imports. Not while the
/// GPU's memory as a whole is short (Linux, `vk::combined_room_short`): past that a render target
/// in video memory is had by evicting the desktop's.
pub fn past_budget_to_system() -> bool {
    TEXTURE_ALLOC.with(|t| t.get()) || hal::card_room() < SMALL_CARD || combined_room_short()
}

fn combined_room_short() -> bool {
    super::vk::combined_room_short()
}


/// Whether the cached image of `key` was made without its top level (`TOP_OUT`).
pub fn top_out(key: &ImageKey) -> bool {
    dropped(key) > 0
}

/// The levels the cached image of `key` was made without (`TOP_OUT`; 0: whole).
pub fn dropped(key: &ImageKey) -> u32 {
    if !DROPPING.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    TOP_OUT.lock().as_ref().and_then(|s| s.get(key).copied()).unwrap_or(0)
}

/// Some texture was made without its top levels this session (`TOP_OUT`): until then no binding
/// looks for them.
static DROPPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether any texture was made without its top levels (`dropped`).
pub fn dropping() -> bool {
    DROPPING.load(std::sync::atomic::Ordering::Relaxed)
}

fn set_top_out(key: ImageKey, levels: u32) {
    let mut g = TOP_OUT.lock();
    if levels > 0 {
        DROPPING.store(true, std::sync::atomic::Ordering::Relaxed);
        g.get_or_insert_with(Default::default).insert(key, levels);
    } else if let Some(s) = g.as_mut() {
        s.remove(&key);
    }
}

/// `TextureMemory` (pcsettings, `apply`): 0 Full, 1 Reduced, 2 Low; the levels a large texture
/// leaves out (`mip_drop`).
pub static MIP_DROP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The least side of a texture `TextureMemory` makes without its top levels.
const MIP_DROP_MIN: u32 = 2048;

/// The levels textures of `TOP_OUT`'s kind leave out by the player's choice: Texture Memory
/// (`MIP_DROP`), or `DS_TEX_MIP_DROP=0/1/2` over it. Read at each texture's creation: a change
/// reaches the textures made after it.
fn mip_drop() -> u32 {
    static ENV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("DS_TEX_MIP_DROP").ok().and_then(|v| v.trim().parse::<u32>().ok()).map(|v| v.min(2)))
        .unwrap_or_else(|| MIP_DROP.load(std::sync::atomic::Ordering::Relaxed).min(2))
}

/// How many levels a texture of `key` is to be made without (`TOP_OUT`; 0: whole). By the
/// player's choice (`mip_drop`): a 2D texture (one layer or an array) the title uploads, of
/// `MIP_DROP_MIN` texels or more a side with its whole mip chain, where sampling can keep off the
/// levels left out (a view's least level of detail, or Metal's samplers: `sampler_floor`). On a
/// small card (issue #27): its first level, for a block-compressed one of `TOP_OUT_MIN` or more.
/// Never one made again whole (`KEEP_WHOLE`).
fn top_out_wanted(key: &ImageKey) -> u32 {
    if !hal::sparse_images() || key.ty3d || key.cube || is_depth(key.format) || KEEP_WHOLE.lock().as_ref().is_some_and(|s| s.contains(key)) {
        return 0;
    }
    let k = mip_drop();
    let side = key.width.max(key.height);
    if k > 0 && side >= MIP_DROP_MIN && key.levels == 32 - side.leading_zeros() && key.levels > k {
        return k;
    }
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("DS_TOP_OUT").ok().as_deref().map(str::trim) {
        Some("0") => Some(false),
        Some("1") => Some(true),
        _ => None,
    });
    if mode == Some(false) || !hal::system_fallback() {
        return 0;
    }
    if mode != Some(true) && hal::card_room() >= SMALL_CARD {
        return 0;
    }
    (is_compressed(key.format) && key.levels >= 2 && side >= TOP_OUT_MIN) as u32
}

/// The status line's part (`pressure_line`): textures made without their top level.
pub fn top_out_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let s = |i: usize| TOP_OUT_STATS[i].load(Relaxed);
    (s(0) > 0 || s(4) > 0).then(|| format!("textures without their top level {} ({} MiB, {} MiB left out), made again whole {}, made whole instead {}", s(0), s(1) >> 20, s(2) >> 20, s(3), s(4)))
}

/// A texture used within this many flips stays where it is (`promote`).
const PROMOTE_AGE: u64 = 2;
/// This process over its eviction mark (`tune vram_high` percent of its budget) at the last
/// check (`maybe_evict`): textures then go to system memory first (`create_texture`), the mark's
/// last 15% left to the mirror. With pressure alone (an allocation failed in the last 10 s) the
/// 7 GB tour of 2026-11-22 morning still bound 1.2 million mirror placements as zeros: each spell
/// ended, new textures filled video memory again and the mirror's next block failed.
static OVER_HIGH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The share of the budget other processes' memory never pushes eviction
/// below (percent). With others at ~24.5 GB the 1-1 walk's Castlewall and
/// Front ran level without that eviction (44.5 / 54.1 against 44.2 / 55.3
/// flips/s), its p99 frames lower (34-42 against 50-63 ms at Castlewall)
/// and its detiling about halved (FINDINGS.md 2026-11-15 late night).
const OTHERS_FLOOR_PCT: u64 = 50;

/// Images not made for want of memory (or another failure of their creation) and the last such key;
/// front end 2's placements whose mirror pages were bound as zeros (`exec`). Counted for the census
/// beside the over-budget warning, whose own messages stop at their cap early in a session (the 7 GB
/// tours of 2026-11-22: a session went wrong for good at World 8 with no line saying why).
pub static IMAGE_FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ZERO_PLACEMENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_IMAGE_FAIL: parking_lot::Mutex<Option<ImageKey>> = parking_lot::Mutex::new(None);

/// Video memory under pressure until this time (`pressure_clock_ms`): set when evicting textures
/// left this process over the high mark (`maybe_evict`), read by the mirror's cold-page thread
/// (`resident::maybe_unback`), which then gives cold pages back sooner. And how often it was set.
static PRESSURE_UNTIL_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PRESSURE_SPELLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// How long a pressure reading holds (the eviction checks come every `EVICT_CHECK_MS`).
const PRESSURE_HOLD_MS: u64 = 10_000;

fn pressure_clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// A device-memory allocation failed (the mirror, shadows, batches): video memory under pressure
/// from now on for `PRESSURE_HOLD_MS`. A spell begun is counted in `PRESSURE_SPELLS` (until
/// 2026-11-21 night every call was: 5 million in one session, each a failure that the refusal
/// window, `vk::refuse_alloc`, now spares the driver; the failures are `vk::GATE_STATS`).
pub fn note_pressure() {
    use std::sync::atomic::Ordering::Relaxed;
    let now = pressure_clock_ms();
    if PRESSURE_UNTIL_MS.swap(now + PRESSURE_HOLD_MS, Relaxed) <= now {
        PRESSURE_SPELLS.fetch_add(1, Relaxed);
    }
}
/// The highest share of its video-memory budget this process used, per mille, and that budget in
/// MiB (`maybe_evict`'s readings, every `EVICT_CHECK_MS`; the preparation's health line).
pub static VRAM_PEAK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Buffer bindings: [served by the guest memory's import under front end 2 (the mirror missed or
/// was not asked), read as zeros after every fallback] (`exec`; issue #27).
pub static BINDINGS_FALLBACK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The status line of video-memory pressure (`PRESSURE_SPELLS`).
pub fn pressure_line() -> String {
    let split = video_memory_line() + "    " + &hal::memory_status_lines()[3] + "\n";
    #[cfg(target_os = "linux")]
    let split = split + &super::vk::image_export::status_line();
    let n = PRESSURE_SPELLS.load(std::sync::atomic::Ordering::Relaxed);
    // (Textures without their top level, `TOP_OUT`: on a small card whatever the pressure.)
    let top = top_out_line().map(|l| format!("    {l}
")).unwrap_or_default();
    if n == 0 {
        return split + &top;
    }
    split + &top + &format!(
        "    video memory under pressure {n} times (spells of 10 s or more: textures alone could not bring this process under its mark, or an allocation failed; the mirror's cold pages given back sooner); in all {} mirror placements without the mirror (then a fallback: {} bindings through the guest memory's import, {} read as zeros after every fallback), {} images not made; room made for such at once {} times, {} textures, {} MiB ({} times the cache was busy), {} refused images made after all\n",
        ZERO_PLACEMENTS.load(std::sync::atomic::Ordering::Relaxed),
        BINDINGS_FALLBACK[0].load(std::sync::atomic::Ordering::Relaxed),
        BINDINGS_FALLBACK[1].load(std::sync::atomic::Ordering::Relaxed),
        IMAGE_FAILS.load(std::sync::atomic::Ordering::Relaxed),
        ROOM_STATS[0].load(std::sync::atomic::Ordering::Relaxed),
        ROOM_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        ROOM_STATS[2].load(std::sync::atomic::Ordering::Relaxed) >> 20,
        ROOM_STATS[3].load(std::sync::atomic::Ordering::Relaxed),
        ROOM_STATS[4].load(std::sync::atomic::Ordering::Relaxed)
    )
}

/// Whether video memory is under pressure now (`PRESSURE_UNTIL_MS`).
pub fn under_pressure() -> bool {
    PRESSURE_UNTIL_MS.load(std::sync::atomic::Ordering::Relaxed) > pressure_clock_ms()
}

/// The status line of what holds video memory: images (with what is kept of freed ones), the
/// mirror's blocks, the batch slots, in MiB.
pub fn video_memory_line() -> String {
    let mib = |b: Option<u64>| b.map_or("? (busy)".to_string(), |b| format!("{}", b >> 20));
    let (used, budget) = hal::device_budget().unwrap_or((0, 0));
    format!(
        "    video memory: {} of {} MiB: images {} ({} of it idle), the mirror {}, batch slots {}\n",
        used >> 20,
        budget >> 20,
        mib(hal::image_bytes()),
        hal::idle_image_bytes() >> 20,
        mib(super::resident::mirror_bytes()),
        super::exec::slot_device_bytes() >> 20
    )
}

/// What holds this process's video memory when it is over its budget: images (slabs and their
/// own), the mirror's blocks, the batch slots, and the rest (the driver's own memory for
/// pipelines, descriptors and the like, and anything not counted here). Added 2026-11-21 night: a
/// test with 7 GB of room ended a session at 12.6 GB used, every counted allocation refused past
/// the room, and nothing said what had grown.
pub fn over_budget_line(used: u64, budget: u64) -> String {
    let (img, mirror, slots) = (hal::image_bytes(), super::resident::mirror_bytes(), super::exec::slot_device_bytes());
    let mib = |b: Option<u64>| b.map_or("? (busy)".to_string(), |b| format!("{}", b >> 20));
    let rest = match (img, mirror) {
        (Some(i), Some(m)) => Some(used.saturating_sub(i + m + slots)),
        _ => None,
    };
    format!(
        "video memory over this process's budget: {} of {} MiB at flip {}: images {} MiB, the mirror {} MiB, batch slots {} MiB, the rest {} MiB; device allocations failed {}, refused with no driver call {}; {}",
        used >> 20,
        budget >> 20,
        super::FRAMES.load(std::sync::atomic::Ordering::Relaxed),
        mib(img),
        mib(mirror),
        slots >> 20,
        mib(rest),
        hal::memory_stats().failed,
        hal::memory_stats().refused,
        hal::memory_status_lines()[3],
    )
}

/// The heap's room beside other processes' dedicated video memory, as the image cache's limit
/// takes it (`maybe_evict`), or None when Windows' count of it does not fit on the card beside
/// ours: then it cannot all be resident (WDDM counts allocations it has paged out to system
/// memory too), and yielding to it only evicts the scene's own textures. A player's 12 GB card
/// counted others at 11.7 GB and, in a later session, 38 GB (issue #5, 2026-11-24): the cache
/// stayed at its floor, half the budget, evicting and uploading all session, and the pressure
/// it signalled split the shader preparation 10 times. Counts that fit (this RTX 4090: others
/// ~6 GB beside ours ~11 of 24) give the room as before.
fn others_room(others: u64, ours: u64, heap: u64) -> Option<u64> {
    (others.saturating_add(ours) <= heap).then(|| heap - others)
}

/// `others_room` as `maybe_evict` asks it: ours counted at most at the limit the count itself
/// sets (the heap less others and `margin`, never under `floor`), so that our own use passing
/// that limit (a load's overshoot within a check, idle slabs) cannot switch the limit off; a
/// count that leaves less than `floor` beside it is not taken (the review of 2026-11-24: with
/// ours counted whole, others really resident at 7.8 GB on the RTX 4090 would have lost their
/// room for good once ours passed 15.8 GB).
fn others_taken(others: u64, used: u64, heap: u64, margin: u64, floor: u64) -> Option<u64> {
    let mark = heap.saturating_sub(others).saturating_sub(margin).max(floor);
    others_room(others, used.min(mark), heap)
}

/// How many flips replaced images stay (`Images::retire`) while `held` bytes of them wait.
fn retire_age(held: u64) -> u64 {
    if held >= MOVED_FROM { MOVED_AGE } else { RETIRE_AGE }
}

/// The largest image refused memory since the last `make_room`, bytes (about; 0: none): [one that
/// fits in an image slab, one that needs memory of its own].
static ROOM_WANTED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Images refused and not made since (begun anew at `REFUSED_MAX`), and how many those are.
static REFUSED: Mutex<Option<std::collections::HashSet<ImageKey>>> = Mutex::new(None);
static REFUSED_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const REFUSED_MAX: usize = 4096;
/// `make_room`: [rounds, textures dropped, their bytes, rounds the cache stayed busy, refused
/// images made after all].
static ROOM_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// The time between its rounds (doubled up to the most while no refused image is made between
/// two), the wait after a busy cache, the flips a texture must have gone unused, the least and
/// most bytes a round, and how long it waits for the cache.
const ROOM_EVERY_MS: (u64, u64) = (250, 4000);
const ROOM_BUSY_MS: u64 = 30;
const ROOM_AGE: u64 = 3;
const ROOM_BYTES: (u64, u64) = (128 << 20, 512 << 20);
const ROOM_WAIT: std::time::Duration = std::time::Duration::from_millis(10);

/// The largest image that goes into an image slab (None: each has memory of its own).
fn slab_share() -> Option<u64> {
    return super::slab::largest();
}

/// Whether an image's memory is a range of a slab.
fn in_slab(m: &hal::ImageMemory) -> bool {
    m.slab().is_some()
}

/// `key`'s image was not made (`create_in`).
fn note_refused(key: ImageKey) {
    use std::sync::atomic::Ordering::Relaxed;
    let block = if is_compressed(key.format) { 16 } else { 1 };
    let bytes = (key.width as u64 * key.height as u64 * key.layers.max(1) as u64 * texel_bytes(key.format) as u64 / block).max(1);
    // (The smaller levels: a third more.)
    let bytes = if key.levels > 1 { bytes + bytes / 3 } else { bytes };
    let own = slab_share().is_some_and(|n| bytes > n);
    ROOM_WANTED[own as usize].fetch_max(bytes, Relaxed);
    let mut g = REFUSED.lock();
    let set = g.get_or_insert_with(Default::default);
    // (Full of images nobody asks for any more: begun anew, so that those asked for now count.)
    if set.len() >= REFUSED_MAX {
        set.clear();
    }
    set.insert(key);
    REFUSED_LEN.store(set.len() as u64, Relaxed);
}

fn note_made(key: &ImageKey) {
    use std::sync::atomic::Ordering::Relaxed;
    if REFUSED_LEN.load(Relaxed) == 0 {
        return;
    }
    if let Some(set) = REFUSED.lock().as_mut() {
        if set.remove(key) {
            ROOM_STATS[4].fetch_add(1, Relaxed);
        }
        REFUSED_LEN.store(set.len() as u64, Relaxed);
    }
}

/// The time to the next round: from the start again once a refused image was made since the last
/// one or that one was long ago, else twice as long.
fn room_wait(last: u64, helped: bool, since: u64) -> u64 {
    if last == 0 || helped || since > 2 * ROOM_EVERY_MS.1 { ROOM_EVERY_MS.0 } else { (2 * last).min(ROOM_EVERY_MS.1) }
}

struct Room {
    /// The last round (ms), the time to the next from it, and the earliest try.
    at: u64,
    every: u64,
    next: u64,
    /// Refused images made by then (`ROOM_STATS`).
    made: u64,
    /// Its textures' memory not free yet.
    going: Option<super::exec::QuietTicket>,
}

/// An image was refused memory, its draws are left out: the longest unused textures go now,
/// whatever their age, so that a later try finds room (`DS_EVICT_ON_REFUSAL=0`: not). The checks
/// below come every `EVICT_CHECK_MS`, are lost when the cache is busy, as it is in play, and spare
/// what was used within `EVICT_AGE`: GTA VI's world turned black on a 16 GB card after 47 minutes
/// and came back when the game was paused (2026-12-19). A round begins only on a refusal after the
/// last one's memory came free. For an image too large for a slab only textures with memory of
/// their own go: a slab goes back to the driver only once empty, which in GTA VI none ever was.
fn make_room(frame: u64, ms: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static ROOM: Mutex<Room> = Mutex::new(Room { at: 0, every: 0, next: 0, made: 0, going: None });
    if !*ON.get_or_init(|| std::env::var("DS_EVICT_ON_REFUSAL").map_or(true, |v| v.trim() != "0")) {
        return;
    }
    let Some(mut room) = ROOM.try_lock() else { return };
    if let Some(t) = room.going.as_mut() {
        if super::exec::quiet_done(t) {
            room.going = None;
            ROOM_WANTED.iter().for_each(|w| w.store(0, Relaxed));
        }
        return;
    }
    if ms < room.next || ROOM_WANTED.iter().all(|w| w.load(Relaxed) == 0) {
        return;
    }
    let Some(mut g) = IMAGES.try_lock_for(ROOM_WAIT) else {
        ROOM_STATS[3].fetch_add(1, Relaxed);
        room.next = ms + ROOM_BUSY_MS;
        return;
    };
    let Some(im) = g.as_mut() else { return };
    let (mut out, mut freed) = (Vec::new(), 0);
    for (own, w) in ROOM_WANTED.iter().enumerate() {
        let n = w.swap(0, Relaxed);
        if n > 0 {
            let (o, b) = im.evict_longest_unused(frame, n.saturating_mul(2).clamp(ROOM_BYTES.0, ROOM_BYTES.1), own == 1);
            out.extend(o);
            freed += b;
        }
    }
    drop(g);
    let made = ROOM_STATS[4].load(Relaxed);
    room.every = room_wait(room.every, made > room.made, ms.saturating_sub(room.at));
    (room.at, room.next, room.made) = (ms, ms + room.every, made);
    if out.is_empty() {
        return;
    }
    for (c, v) in ROOM_STATS.iter().zip([1, out.len() as u64, freed]) {
        c.fetch_add(v, Relaxed);
    }
    super::exec::bury_images(out);
    room.going = Some(super::exec::quiet_ticket());
}

/// When this process uses more video memory than `tune vram_high` percent of
/// the device-local budget, evicts the least recently used images until
/// about `vram_low` percent (completion thread, at most every
/// EVICT_CHECK_MS; skipped while the cache is busy). Other processes'
/// dedicated video memory counts too (`tune vram_others`): the budget the
/// driver reports here leaves it out (23.4 of the RTX 4090's 24.1 GB while
/// others held 7.8 GB: textures of four levels, 11.8 GB, were kept and the
/// GPU's time per frame rose as ours passed 16 GB, FINDINGS.md 2026-11-02).
pub fn maybe_evict() {
    use std::sync::atomic::Ordering::Relaxed;
    if !super::tune::image_evict() {
        return;
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let ms = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + EVICT_CHECK_MS;
    let frame = super::FRAMES.load(Relaxed);
    make_room(frame, ms);
    static LAST_RETIRE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ms >= LAST_RETIRE.load(Relaxed) + RETIRE_CHECK_MS && hal::keeps_image_memory() {
        LAST_RETIRE.store(ms, Relaxed);
        if let Some(mut g) = IMAGES.try_lock() {
            // (Nearly full: what the large images are, at most every 2 s.)
            static LARGE_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if ms >= LARGE_LOG.load(Relaxed) + 2000 && hal::device_budget().is_some_and(|(u, b)| b > 0 && u > b / 100 * 90) {
                LARGE_LOG.store(ms, Relaxed);
                if let Some(im) = g.as_ref() {
                    crate::info!("images: flip {frame}: {}; {}", im.large_line(frame), video_memory_line().trim());
                }
            }
            let out = g.as_mut().map_or(Vec::new(), |im| im.retire(frame));
            drop(g);
            super::exec::bury_images(out);
        }
    }
    if ms < LAST.load(Relaxed) + EVICT_CHECK_MS {
        return;
    }
    LAST.store(ms, Relaxed);
    free_left_targets(frame);
    let Some((raw_used, budget)) = hal::device_budget() else { return };
    // (The memory kept of freed images: what is over the mark given back when the card is nearly
    // full, for what else asks for some, the mirror's blocks above all; all of it under pressure.
    // Until 2026-12-17 all of it went past the mark, just before the next move asked for it.)
    if hal::keeps_image_memory() {
        let over = if budget > 0 { raw_used.saturating_sub(budget / 100 * KEEP_UNDER_PCT) } else { 0 };
        hal::trim_image_memory(if under_pressure() { u64::MAX } else { over });
    }
    // (Cold textures parked, their memory purgeable: at most the budget of them kept.)
    if purgeable() {
        if let Some(mut g) = IMAGES.try_lock() {
            if let Some(im) = g.as_mut() {
                im.park_cold(frame);
                im.park_settle(budget);
                static LAST_PARK_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if ms >= LAST_PARK_LOG.load(Relaxed) + 30_000 {
                    LAST_PARK_LOG.store(ms, Relaxed);
                    crate::info!("images: {}", park_line(Some(im.parked.len())));
                }
            }
        }
    }
    // (Slab memory no image uses is free for new images; purgeable memory the OS takes back.)
    let used = raw_used.saturating_sub(hal::idle_image_bytes()).saturating_sub(PARKED_BYTES.load(Relaxed));
    if budget > 0 {
        let pm = used.saturating_mul(1000) / budget;
        if pm > VRAM_PEAK[0].load(Relaxed) {
            VRAM_PEAK[0].store(pm, Relaxed);
            VRAM_PEAK[1].store(budget >> 20, Relaxed);
        }
        // (Over the budget: what holds the memory, at most every 10 s.)
        static LAST_OVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if pm > 1000 && ms >= LAST_OVER.load(Relaxed) + 10_000 {
            LAST_OVER.store(ms, Relaxed);
            crate::warn!("{}", over_budget_line(raw_used, budget));
        }
    }
    let (mut high, mut low) = (budget / 100 * super::tune::vram_high(), budget / 100 * super::tune::vram_low());
    // What the heap leaves beside other processes' dedicated memory, less
    // `vram_others` MiB (high) and a GiB more (low), but never under
    // OTHERS_FLOOR_PCT of the budget: others' memory that grows over a day
    // (dwm.exe and the NVIDIA overlay held 22 GB on 2026-11-15) otherwise
    // evicts the scene's own textures every half second.
    let margin = super::tune::vram_others() << 20;
    if margin != 0 {
        if let Some(others) = crate::hostload::others_vram() {
            // (The card as the choices made by its size see it: `DS_SIM_VRAM_MIB`'s smaller one.)
            let heap = hal::card_size();
            let floor = budget / 100 * OTHERS_FLOOR_PCT;
            let taken = others_taken(others, used, heap, margin, floor);
            // (Each change of whether the count is taken, at most every 10 s.)
            static LAST: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(2), std::sync::atomic::AtomicU64::new(0)];
            let state = taken.is_some() as u64;
            if LAST[0].load(Relaxed) != state && ms >= LAST[1].load(Relaxed) + 10_000 {
                LAST[0].store(state, Relaxed);
                LAST[1].store(ms, Relaxed);
                crate::info!(
                    "images: other processes' video memory as Windows counts it, {} MiB, {} (the card {} MiB, ours {} MiB, {} with idle slabs; issue #5)",
                    others >> 20,
                    if taken.is_some() { "taken: the image cache leaves it room" } else { "not taken: it does not fit on the card beside ours, so not all of it is resident; the image cache keeps to its budget" },
                    heap >> 20,
                    used >> 20,
                    raw_used >> 20
                );
            }
            if let Some(room) = taken {
                high = high.min(room.saturating_sub(margin).max(floor));
                low = low.min(room.saturating_sub(margin + (1 << 30)).max(floor.saturating_sub(1 << 30)));
            }
        }
    }
    OVER_HIGH.store(budget > 0 && used > high, Relaxed);
    age_out(frame, ms, used > budget / 2);
    // (Room again under the low mark, no pressure: textures in system memory move back, as many
    // as fit under it, `PROMOTE_MAX` a check at most: evicted, they come back to video memory at
    // their next use.)
    if budget > 0 && used < low && !under_pressure() && hal::memory_stats().system_bytes > 0 {
        let requested = super::timeline::mark();
        if let Some(mut g) = IMAGES.try_lock() {
            let timing = CacheTiming::acquired(requested);
            if let Some(im) = g.as_mut() {
                let out = im.promote(frame, (low - used).min(PROMOTE_MAX));
                let publish = timing.map(|t| t.releasing(im.map.len()));
                drop(g);
                if let Some(publish) = publish { publish(); }
                if !out.is_empty() {
                    hal::note_promoted(out.len() as u64);
                    super::exec::bury_images(out);
                }
            }
        }
    }
    // (Under its mark but an allocation failed, `under_pressure`: memory the budget leaves out,
    // other processes' on RADV, which reports the whole heap. A GiB at a check.)
    let pressed = budget > 0 && used <= high && under_pressure();
    if (budget == 0 || used <= high) && !pressed {
        return;
    }
    let want = if pressed { 1 << 30 } else { used.saturating_sub(low) };
    let requested = super::timeline::mark();
    let Some(mut g) = IMAGES.try_lock() else { return };
    let timing = CacheTiming::acquired(requested);
    let Some(im) = g.as_mut() else { return };
    let out = im.evict(frame, want);
    // (Over budget: the GPU-written images' census beside the warning, at most every 10 s.)
    static LAST_CENSUS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if raw_used > budget && ms >= LAST_CENSUS.load(Relaxed) + 10_000 {
        LAST_CENSUS.store(ms, Relaxed);
        let (all, cold) = im.gpu_written_census(frame, 600);
        let (vgw, vtex, vtop) = im.video_census(4);
        let (gn, gunion, gover, gover_bytes) = im.gpu_written_overlap();
        let (tex, top) = im.texture_census();
        // (Since the last census: placements drawn from zeros, images not made, the last of them.)
        static SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
        let (z, f) = (ZERO_PLACEMENTS.load(Relaxed), IMAGE_FAILS.load(Relaxed));
        let (dz, df) = (z - SEEN[0].swap(z, Relaxed), f - SEEN[1].swap(f, Relaxed));
        let last = if df > 0 { LAST_IMAGE_FAIL.lock().map(|k| format!(" (the last {}x{}x{} {:?} at {:#x})", k.width, k.height, k.layers, k.format, k.base)).unwrap_or_default() } else { String::new() };
        crate::info!(
            "images: GPU-written {} MiB, {} MiB of it unused for 600 flips or more; textures {} MiB, ~{} MiB of it the top mips of large ones; since the last: {dz} placements bound as zeros, {df} images not made{last}; images in system memory now {} MiB; in video memory GPU-written {} MiB, textures {} MiB, the largest {vtop}; the {gn} GPU-written images cover {} MiB of guest memory, {gover} of them ({} MiB) over memory another holds; evicted after another's writes there {} ({} MiB) (at flip {frame})",
            all >> 20,
            cold >> 20,
            tex >> 20,
            top >> 20,
            hal::memory_stats().system_bytes >> 20,
            vgw >> 20,
            vtex >> 20,
            gunion >> 20,
            gover_bytes >> 20,
            SUPERSEDED[0].load(Relaxed),
            SUPERSEDED[1].load(Relaxed) >> 20
        );
    }
    // (Textures alone could not bring it under the high mark: the rest is memory images the GPU
    // wrote, the mirror and the like. The mirror then gives its cold pages back sooner for a while,
    // `under_pressure`: the other PC's 12 GB card ran 2 GB over its budget with 45 MiB of textures
    // left to evict, and its allocations failed, 2026-11-21.)
    if used.saturating_sub(out.1) > high {
        note_pressure();
    }
    // What holds the memory (the first reports).
    let largest = if EVICTED[2].load(Relaxed) < 5 { format!("; largest: {}", im.largest(6)) } else { String::new() };
    let publish = timing.map(|t| t.releasing(im.map.len()));
    drop(g);
    if let Some(publish) = publish { publish(); }
    if out.0.is_empty() {
        return;
    }
    let rounds = EVICTED[2].fetch_add(1, Relaxed) + 1;
    if rounds <= 20 || rounds % 100 == 0 {
        crate::info!(
            "images: video memory {} of budget {} MiB (evicting above {} MiB, others' {} MiB) at flip {frame}: evicted {} textures ({} MiB), {} images cached ({} MiB){largest}",
            used >> 20,
            budget >> 20,
            high >> 20,
            crate::hostload::others_vram().map_or(0, |o| o >> 20),
            out.0.len(),
            out.1 >> 20,
            out.2,
            IMAGE_BYTES.load(Relaxed) >> 20
        );
    }
    super::exec::bury_images(out.0);
}

/// Textures long unused leave the cache whatever the room (`DS_IMAGE_AGE_S`: their age in seconds,
/// at most 590, 0: never; by default `AGE_SECS`, with under half the budget used `AGE_SECS_ROOMY` on Linux and never elsewhere): they are
/// copies of guest memory, uploaded again at their next use. And textures in system memory while
/// the GTT alone is short (`vk::gtt_short`), the longest unused first. Every `AGE_EVERY_MS`, at
/// most `AGE_PASS` bytes.
fn age_out(frame: u64, ms: u64, filling: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static SECS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if ms < LAST.load(Relaxed) + AGE_EVERY_MS || purgeable() {
        return;
    }
    LAST.store(ms, Relaxed);
    let set = *SECS.get_or_init(|| std::env::var("DS_IMAGE_AGE_S").ok().and_then(|v| v.trim().parse().ok()));
    let secs = set.unwrap_or(if filling { AGE_SECS } else if cfg!(target_os = "linux") { AGE_SECS_ROOMY } else { 0 });
    let age = if secs == 0 { None } else { super::exec::flips_in(secs).map(|f| f.max(EVICT_AGE)) };
    let gtt = super::vk::gtt_short().filter(|_| hal::memory_stats().system_bytes > 0);
    if age.is_none() && gtt.is_none() {
        return;
    }
    let Some(mut g) = IMAGES.try_lock() else { return };
    let Some(im) = g.as_mut() else { return };
    let mut out = age.map_or(Vec::new(), |a| im.drop_textures(frame, a, AGE_PASS, false));
    im.aged.retain(|_, at| frame.saturating_sub(*at) < 1 << 16);
    let aged = out.len() as u64;
    if let Some(want) = gtt {
        out.extend(im.drop_textures(frame, EVICT_AGE_PRESSURE, want, true));
    }
    drop(g);
    if out.is_empty() {
        return;
    }
    let bytes = |v: &[Evicted]| v.iter().map(|e| e.bytes).sum::<u64>();
    let (a, b) = out.split_at(aged as usize);
    for (k, v) in [(0, aged), (1, bytes(a)), (2, b.len() as u64), (3, bytes(b))] {
        AGED[k].fetch_add(v, Relaxed);
    }
    super::exec::bury_images(out);
}

const AGE_EVERY_MS: u64 = 1000;
const AGE_SECS: u64 = 60;
const AGE_SECS_ROOMY: u64 = 240;
const AGE_PASS: u64 = 256 << 20;
/// [textures dropped for their age, their bytes, dropped from system memory for want of GTT,
/// their bytes; made again later, their bytes] (`age_out`).
pub static AGED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Two GPU timestamps for an upload's command buffer: when the GPU reached
/// it and when it finished (`exec::batch_stamps`; null without them).
fn upload_stamps() -> hal::QueryPool {
    if !super::exec::batch_stamps() {
        return hal::QueryPool::default();
    }
    hal::create_query_pool(2).unwrap_or(hal::QueryPool::default())
}

/// Records an upload command buffer's start (k = 0, after a reset) or end
/// (k = 1) timestamp.
unsafe fn stamp(cmd: hal::CmdBuffer, qp: hal::QueryPool, k: u32) {
    if qp == hal::QueryPool::default() {
        return;
    }
    {
        if k == 0 {
            hal::Cmd::raw(cmd).reset_queries(qp, 0, 2);
        }
        hal::Cmd::raw(cmd).write_timestamp(qp, k);
    }
}

/// Uploads whose GPU span went to the hitch reports.
static UPLOAD_SPANS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A completed upload's span on the GPU, for the hitch reports' GPU busy
/// time (`hitch::gpu_batch`, queue "uploads").
fn note_upload_span(qp: hal::QueryPool, what: impl FnOnce() -> String) {
    if qp == hal::QueryPool::default() {
        return;
    }
    let mut t = [0u64; 2];
    if hal::query_ticks(qp, 0, &mut t, false) == Ok(true) {
        let n = UPLOAD_SPANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        super::hitch::gpu_batch("uploads", n, t[0], t[1], 1, 0, what);
    }
}

/// A host-visible buffer texture data is uploaded from (`staging_take`):
/// its bytes, which the batched uploads' in-flight limit counts.
struct Staging {
    buf: hal::Buffer,
    mem: hal::Memory,
    ptr: *mut u8,
    cap: u64,
}

/// What a GPU-detiled upload in flight holds until the GPU is done with it:
/// the video-memory buffers it used and the copy queue's command buffer
/// that filled them.
struct Held {
    dev: Vec<(hal::Buffer, hal::Memory, u64)>,
    copy_cmd: Option<hal::CmdBuffer>,
}

impl Held {
    fn bytes(&self) -> u64 {
        self.dev.iter().map(|b| b.2).sum::<u64>()
    }
}

/// GPU-detiled uploads in flight before the next one waits for the oldest
/// (their bytes are bounded by DETILE_INFLIGHT; an arrival's hundreds of
/// small textures waited for the oldest at 32).
const MAX_INFLIGHT: usize = 256;
/// Uploads that waited for an earlier one (`MAX_INFLIGHT`).
static UPLOAD_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `tune upload_batch`: uploads detiled on the CPU that would wait for their
/// transfer on the main queue are recorded into one command buffer they all
/// share, submitted ahead of the next batch (`flush_uploads`, from
/// `exec::submit_batch`) or of the cache's own next submission, and not
/// waited for; their staging buffers are freed once it completes. A batch
/// that binds such a texture runs after its upload: on the main queue in
/// its order (the upload's last barrier holds all later work), on the
/// compute family's queue after all the main queue's work submitted before
/// it (ordered async compute); so does any batch an image buried after it
/// waits for.
struct Batched {
    pool: hal::CmdPool,
    /// The open command buffer, its fence, the staging it reads, its bytes.
    open: Option<(hal::CmdBuffer, hal::Fence, Vec<(hal::Buffer, hal::Memory)>, u64)>,
    /// In flight: as `open`, and the main queue's batch it went first in (`uploads_for`; None: a
    /// submission of its own, done when its fence is).
    inflight: std::collections::VecDeque<(hal::CmdBuffer, hal::Fence, Vec<(hal::Buffer, hal::Memory)>, u64, Option<u64>)>,
    spare: Vec<(hal::CmdBuffer, hal::Fence)>,
}

static BATCHED: Mutex<Option<Batched>> = Mutex::new(None);
/// The open command buffer and those in flight (`flush_uploads` returns at
/// once at 0).
static BATCHED_LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Uploads recorded batched, command buffers submitted, waits for one in
/// flight (`BATCHED_MAX_BYTES`).
static BATCHED_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Staging bytes recorded or in flight at most before an upload waits for
/// the oldest command buffer.
const BATCHED_MAX_BYTES: u64 = 256 << 20;
/// Staging bytes the open command buffer reads at most before it is
/// submitted at once (no batch submitted meanwhile: level loads).
const BATCHED_OPEN_BYTES: u64 = 64 << 20;

fn free_batched(held: Vec<(hal::Buffer, hal::Memory)>) {
    for (buf, mem) in held {
        staging_free(buf, mem);
    }
}

/// Staging buffers of CPU-detiled uploads kept mapped for reuse, by size
/// class (64 KiB << class, up to 64 MiB): each upload had made a buffer,
/// allocated, bound and mapped its memory, written fresh pages and freed it
/// all again once the GPU was done (in play 0.24 ms a MiB uploaded against
/// 0.05 from the pool, FINDINGS.md 2026-11-02 night).
struct StagingPool {
    /// Free buffers per class: buffer, memory, mapped pointer.
    free: [Vec<(hal::Buffer, hal::Memory, usize)>; STAGING_CLASSES],
    /// Bytes on the free lists (at most `STAGING_POOL_MAX`).
    bytes: u64,
    /// The pool's allocations, free or in use, by buffer: class, pointer. (By buffer: a
    /// backend's memory token need not tell buffers apart; Metal's is empty.)
    owned: HashMap<hal::Buffer, (usize, usize)>,
}

const STAGING_CLASSES: usize = 11;
const STAGING_POOL_MAX: u64 = 128 << 20;
static STAGING_POOL: Mutex<Option<StagingPool>> = Mutex::new(None);
/// Staging buffers taken from the pool, made for it, made outside it
/// (diagnostics).
static STAGING_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn staging_class(size: u64) -> Option<usize> {
    let k = size.max(64 << 10).next_power_of_two().trailing_zeros().checked_sub(16)? as usize;
    (k < STAGING_CLASSES).then_some(k)
}

/// The class a buffer for class `k` comes from: its own, else one or two above, rather than one
/// made in the middle of play (2 and 4 MiB took the kernel 0.9 and 2.0 s in GTA VI's boat drive,
/// with system memory fragmented). None: none free there.
fn staging_from(k: usize, free: impl Fn(usize) -> bool) -> Option<usize> {
    (k..(k + 3).min(STAGING_CLASSES)).find(|&c| free(c))
}

#[cfg(test)]
#[test]
fn a_larger_staging_buffer_serves_when_none_of_its_class_is_free() {
    assert_eq!(staging_from(5, |_| true), Some(5));
    assert_eq!(staging_from(5, |c| c == 7), Some(7));
    assert_eq!(staging_from(5, |c| c == 8 || c < 5), None);
    assert_eq!(staging_from(STAGING_CLASSES - 1, |c| c < STAGING_CLASSES - 1), None);
}

/// A mapped staging buffer of at least `size` bytes for an upload's copy
/// source: a free one of its class from the pool, or made (`staging_free`
/// gives it back).
fn staging_take(size: u64) -> Result<Staging, String> {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(k) = staging_class(size) else {
        STAGING_STATS[2].fetch_add(1, Relaxed);
        let (buf, mem, ptr) = hal::host_buffer(size.max(4), hal::BufUsage::TRANSFER_SRC)?;
        return Ok(Staging { buf, mem, ptr, cap: size.max(4) });
    };
    let hit = {
        let mut g = STAGING_POOL.lock();
        let p = g.get_or_insert_with(|| StagingPool { free: Default::default(), bytes: 0, owned: HashMap::default() });
        let from = staging_from(k, |c| !p.free[c].is_empty());
        let e = from.and_then(|c| p.free[c].pop().map(|b| (c, b)));
        if let Some((c, _)) = e {
            p.bytes -= 64 << 10 << c;
        }
        e
    };
    if let Some((c, (buf, mem, ptr))) = hit {
        STAGING_STATS[0].fetch_add(1, Relaxed);
        return Ok(Staging { buf, mem, ptr: ptr as *mut u8, cap: 64 << 10 << c });
    }
    STAGING_STATS[1].fetch_add(1, Relaxed);
    let (buf, mem, ptr) = hal::host_buffer(64 << 10 << k, hal::BufUsage::TRANSFER_SRC)?;
    if let Some(p) = STAGING_POOL.lock().as_mut() {
        p.owned.insert(buf, (k, ptr as usize));
    }
    Ok(Staging { buf, mem, ptr, cap: 64 << 10 << k })
}

/// A free staging buffer of class `k` made for the pool ahead of its use (`segreserve`).
pub(super) fn staging_reserve(k: usize) -> bool {
    let Ok((buf, mem, ptr)) = hal::host_buffer(64 << 10 << k, hal::BufUsage::TRANSFER_SRC) else { return false };
    let mut g = STAGING_POOL.lock();
    let p = g.get_or_insert_with(|| StagingPool { free: Default::default(), bytes: 0, owned: HashMap::default() });
    p.owned.insert(buf, (k, ptr as usize));
    p.free[k].push((buf, mem, ptr as usize));
    p.bytes += 64 << 10 << k;
    true
}

/// Gives a staging buffer back once the GPU is done with it: to the pool's
/// free list if it is the pool's and the list has room, else frees it.
fn staging_free(buf: hal::Buffer, mem: hal::Memory) {
    {
        let mut g = STAGING_POOL.lock();
        if let Some(p) = g.as_mut() {
            if let Some(&(k, ptr)) = p.owned.get(&buf) {
                let n = 64u64 << 10 << k;
                // (With memory set aside, what the pool made stays: it would be allocated again.)
                if p.bytes + n <= if super::tune::seg_reserve() != 0 { 4 * STAGING_POOL_MAX } else { STAGING_POOL_MAX } {
                    p.free[k].push((buf, mem, ptr));
                    p.bytes += n;
                    return;
                }
                p.owned.remove(&buf);
            }
        }
    }
    hal::free_buffer(buf, mem);
}

impl Batched {
    /// Submits the open command buffer, if any, to the main queue.
    fn submit_open(&mut self) {
        let Some((cmd, fence, held, bytes)) = self.open.take() else { return };
        hal::end(cmd).ok();
        super::exec::sent_unstamped();
        match hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)) {
            Ok(()) => {
                self.inflight.push_back((cmd, fence, held, bytes, None));
                BATCHED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Err(e) => {
                if super::exec::lose_device() {
                    crate::error!("images: batched uploads' submit failed: {e}; GPU execution stops; checkpoints: {}", hal::checkpoint_report());
                }
                free_batched(held);
                hal::reset(cmd).ok();
                self.spare.push((cmd, fence));
                BATCHED_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Frees what completed command buffers held, waiting for the oldest
    /// while more than `max_bytes` are recorded or in flight.
    fn reap(&mut self, max_bytes: u64) {
        while let Some(&(_, fence, _, _, batch)) = self.inflight.front() {
            // (A lost device: nothing more runs, and a batch whose submission failed never signals.
            // Its buffers are done: review GH-41. Every failed batch submission sets it: the
            // submit paths' `fail` calls `exec::lose_device`.)
            let lost = super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed);
            let done = lost
                || match batch {
                    Some(seq) => super::exec::batch_value() >= seq,
                    None => hal::fence_status(fence).unwrap_or(true),
                };
            if !done {
                let bytes: u64 = self.inflight.iter().map(|x| x.3).sum::<u64>() + self.open.as_ref().map_or(0, |o| o.3);
                if bytes <= max_bytes {
                    break;
                }
                BATCHED_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                match batch {
                    Some(seq) => {
                        hal::wait_timeline(hal::timelines().batches, seq, 10_000_000_000).ok();
                    }
                    None => {
                        hal::wait_fence_done(fence, 10_000_000_000).ok();
                    }
                }
                super::hitch::note_since(super::hitch::Kind::GpuWait, t0, || format!("batched texture uploads in flight ({} MiB)", bytes >> 20));
            }
            let Some((cmd, fence, held, _, _)) = self.inflight.pop_front() else { break };
            free_batched(held);
            {
                hal::reset_fence(fence).ok();
                hal::reset(cmd).ok();
            }
            self.spare.push((cmd, fence));
            BATCHED_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Records an upload (`f`) into the shared open command buffer; its staging
/// (buffer, memory), if it has one, is freed once that completes.
fn record_batched(staging: Option<(hal::Buffer, hal::Memory)>, bytes: u64, f: &dyn Fn(hal::CmdBuffer)) -> Result<(), String> {
    let mut g = BATCHED.lock();
    if g.is_none() {
        let pool = hal::create_cmd_pool(hal::Queue::Main, true).map_err(|e| format!("batched uploads' pool: {e}"))?;
        *g = Some(Batched { pool, open: None, inflight: Default::default(), spare: Vec::new() });
    }
    let Some(b) = g.as_mut() else { return Err("no batched uploads".into()) };
    b.reap(BATCHED_MAX_BYTES.saturating_sub(bytes));
    if b.open.is_none() {
        let (cmd, fence) = match b.spare.pop() {
            Some(x) => x,
            None => {
                let cmd = hal::allocate_cmds(b.pool, 1).map_err(|e| format!("batched uploads' command buffer: {e}"))?[0];
                (cmd, hal::create_fence(false).map_err(|e| format!("batched uploads' fence: {e}"))?)
            },
        };
        hal::begin(cmd, true).ok();
        b.open = Some((cmd, fence, Vec::new(), 0));
        BATCHED_LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let Some(o) = b.open.as_mut() else { return Err("no open command buffer".into()) };
    f(o.0);
    o.2.extend(staging);
    o.3 += bytes;
    BATCHED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if o.3 >= BATCHED_OPEN_BYTES {
        b.submit_open();
    }
    Ok(())
}

/// Whether texture uploads recorded batched go first in the next main-queue batch's submission
/// (`uploads_for`) instead of a submission of their own (`DS_UPLOAD_RIDE=0`). On their own, the
/// card ended its batch, ran the upload and started the next one later: in GTA 6 (v182 hp) that was
/// the largest share of the GPU's idle time, 10.96 s in 27,154 gaps of ~0.4 ms (rt, 18:02Z).
fn upload_ride() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_UPLOAD_RIDE").ok().as_deref() != Some("0"))
}

/// The open batched uploads as a command buffer to go first in the main queue's submission of batch
/// `seq` (the one that signals it), as page table updates do (`pagetable::pending_for`); None: none
/// open, or they were submitted by themselves (`flush_uploads`: switch off, or a compute queue).
/// (The copy queue's part of a batch never waited for the main queue's uploads, then or now: it
/// copies into the batch's own buffers. A parallel run's batches are submitted by the same paths,
/// `exec::submit_specs`: review GH-42.)
pub fn uploads_for(seq: u64) -> Option<hal::CmdBuffer> {
    if !upload_ride() || hal::timelines().compute.is_some() {
        flush_uploads();
        return None;
    }
    let _trace = super::timeline::section("submit uploads");
    if BATCHED_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return None;
    }
    let mut g = BATCHED.lock();
    let b = g.as_mut()?;
    let ride = b.open.take().map(|(cmd, fence, held, bytes)| {
        hal::end(cmd).ok();
        super::exec::sent_unstamped();
        b.inflight.push_back((cmd, fence, held, bytes, Some(seq)));
        BATCHED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS_RODE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        cmd
    });
    b.reap(u64::MAX);
    ride
}

/// Command buffers of batched uploads that went first in a batch's submission (`uploads_for`).
pub static UPLOADS_RODE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Submits the shared upload command buffer to the main queue if one is
/// open (`tune upload_batch`: ahead of every batch, `exec::submit_batch`,
/// and of the cache's own submissions), and frees what completed ones held.
pub fn flush_uploads() {
    let _trace = super::timeline::section("submit uploads");
    if BATCHED_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let mut g = BATCHED.lock();
    flush_uploads_locked(&mut g);
}

fn flush_uploads_locked(g: &mut Option<Batched>) {
    let Some(b) = g.as_mut() else { return };
    b.submit_open();
    b.reap(u64::MAX);
}

#[cfg(target_os = "linux")]
fn try_upload_batch_lock() -> Result<parking_lot::MutexGuard<'static, Option<Batched>>, &'static str> {
    BATCHED.try_lock().ok_or("image upload batch busy")
}

/// Flush only if the upload lock can be acquired without waiting under the
/// verifier's other guards. A transaction retries before it mutates an image.
#[cfg(target_os = "linux")]
fn try_flush_uploads() -> Result<(), &'static str> {
    if BATCHED_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 { return Ok(()); }
    let mut g = try_upload_batch_lock()?;
    // Submit pending upload commands. Reaping unrelated staging allocations
    // can take the staging pool lock and is left to ordinary cleanup.
    if let Some(b) = g.as_mut() { b.submit_open(); }
    Ok(())
}

#[cfg(target_os = "linux")]
fn native_colour_prepare_uploads(deadline: std::time::Instant) -> Result<(), &'static str> {
    if BATCHED_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 { return Ok(()); }
    let mut g = BATCHED.try_lock_for(deadline.saturating_duration_since(std::time::Instant::now()))
        .ok_or("image upload batch busy")?;
    if let Some(b) = g.as_mut() { b.submit_open(); }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn verifier_io_lock_contention_refuses_without_gpu_work() {
    let read = READBACK.lock();
    assert!(READBACK.try_lock().is_none());
    drop(read);
    let batch = BATCHED.lock();
    // The same preflight used by a live upload refuses without touching GPU
    // state, or mutating the global live-upload counter in a CPU test.
    assert_eq!(try_upload_batch_lock().err(), Some("image upload batch busy"));
    drop(batch);
}

/// Pages of a texture are checked for CPU writes in SLICES interleaved
/// slices, one slice per frame (a change is seen within SLICES frames).
const SLICES: usize = 8;

/// Sampled hashes of each 4 KiB page of uploaded textures, by (base, size), on platforms without
/// write tracking (`no_write_tracking`).
static PAGE_HASHES: parking_lot::Mutex<std::collections::BTreeMap<(u64, u64), Vec<u64>>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

/// A page's sampled hash: its first 256 bytes (as `slice_hash` samples each page).
fn page_hash(base: u64, size: u64, page: usize) -> u64 {
    let a = base + 4096 * page as u64;
    let n = 256.min(base + size - a) as usize;
    if super::cp::guest_readable(a, n as u64) { hash_bytes(a, n) } else { 0x5555_5555_5555_5555 }
}

/// The platform tracks no CPU writes to guest memory (macOS: no userfaultfd, and Rosetta 2
/// cannot recover from the faults mprotect-based tracking raises in AVX stores).
pub(super) fn no_write_tracking() -> bool {
    (cfg!(target_os = "macos") || forced_hash_tracking()) && std::env::var("DS_TEX_SLICE_CHECK").ok().as_deref() != Some("1")
}

/// `DS_HASH_TRACKING=1` (diagnosis): elsewhere too, CPU writes found as macOS finds them, by
/// sampled page hashes with no write faults (`mem::write_faults_usable`), so the Mac's path can be
/// compared with exact tracking on the same machine.
pub fn forced_hash_tracking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HASH_TRACKING").ok().as_deref() == Some("1"))
}

/// Re-uploads after mapping changes (diagnostics), by kind of change
/// (`track::REMAP_*`): [count, with the sampled hashes unchanged, covering
/// part of the texture only, upload ns].
static REMAP_UPLOADS: [[std::sync::atomic::AtomicU64; 4]; 3] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 3];
/// Partial re-uploads (`tune upload_parts`): [uploads, (mip, layer)s
/// uploaded, (mip, layer)s left out, bytes detiled].
static PART_UPLOADS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Bytes detiled by 2D uploads (all of them).
static DETILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// DS_UPLOAD_CHECK=1: every upload hashes all guest bytes of each mapped
/// (mip, layer); a partial re-upload checks that the ones it leaves out are
/// unchanged since the last upload ([checked, changed]): what the written
/// ranges and write-watch marks miss.
fn upload_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_UPLOAD_CHECK").ok().as_deref() == Some("1"))
}
static SUB_HASHES: Mutex<Option<HashMap<ImageKey, (std::time::Instant, Vec<u64>)>>> = Mutex::new(None);
/// Hashes of each (mip, layer)'s guest bytes at its last upload, by texture
/// (`tune upload_parts`; SUB_UNMAPPED: not mapped then, SUB_NONE: unknown).
static SUB_SUMS: Mutex<Option<HashMap<ImageKey, Vec<u64>>>> = Mutex::new(None);
const SUB_NONE: u64 = 0xAAAA_AAAA_AAAA_AAAA;
/// Partial re-uploads' candidates left out as unchanged (their hash).
static SUB_SAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUB_CHECKS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
const SUB_UNMAPPED: u64 = 0x5555_5555_5555_5555;

/// 2D uploads' time (diagnostics), ns: detiling, the staging buffer (made,
/// filled, freed), the transfer (submitted and waited for: the GPU's queue
/// drains first).
static UPLOAD_SPLIT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// The detiling phase of CPU-detiled 2D uploads (diagnostics), ns: the
/// staging buffer's allocation (made and mapped), the detiling into it, a
/// first upload's hashes.
static UPLOAD_PHASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Uploads whose pages were checked in the mapping table and held (no
/// mapping change over them before the reader lock), and those checked again
/// with the operating system (`mem::table_view_held`); of the first, those
/// held only for their own range while other mappings changed
/// (`mem::table_view_held_for`, since 2026-11-21).
static UPLOAD_TABLE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// 2D uploads detiled on the GPU (`tune gpu_detile`): [uploads, (mip,
/// layer)s, bytes copied from guest memory, bytes detiled, uploads left to
/// the CPU (no import window), ns recording and waiting, (mip, layer)s
/// compared with the CPU's detiling (`DS_GPU_DETILE_CHECK=1`), of them
/// differing, of them whose guest bytes changed during the upload, video-
/// memory buffers made, uploads whose transfer ran on the copy queue, 3D volumes (their chunks
/// counted as uploads)].
static GPU_DETILE: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Re-uploads after the lock by cause (`ZERO_CENSUS`'s numbers): [all, that copied nothing, ns].
static REFRESH_CAUSE: [[std::sync::atomic::AtomicU64; 3]; 7] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 7];

/// Their part of the status line.
fn refresh_causes() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let names = ["?", "commit", "other mapping change", "file read", "CPU write", "GPU write", "other"];
    let v: Vec<String> = names
        .iter()
        .zip(&REFRESH_CAUSE)
        .filter(|(_, c)| c[0].load(Relaxed) > 0)
        .map(|(n, c)| format!("{n} {} ({} for nothing, {} ms)", c[0].load(Relaxed), c[1].load(Relaxed), c[2].load(Relaxed) / 1_000_000))
        .collect();
    format!("; re-uploads after the lock by cause: {}", v.join(", "))
}

/// `DS_ZERO_CENSUS=1` (diagnosis): re-uploaded (mip, layer)s by cause (0 none,
/// 1 a commit, 2 another mapping change, 3 a file read, 4 a CPU write, 5 a GPU
/// write, 6 other): [parts, parts all zero in guest memory, bytes, zero
/// bytes, upload ns].
static ZERO_CENSUS: [[std::sync::atomic::AtomicU64; 5]; 7] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 7];

fn zero_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_ZERO_CENSUS").ok().as_deref() == Some("1"))
}

/// `DS_UPLOAD_LOG=<KiB>` (diagnosis): every upload of at least that much is logged with its reason.
fn upload_log() -> Option<u64> {
    static MIN: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| std::env::var("DS_UPLOAD_LOG").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|k| k << 10))
}

thread_local! {
    /// Whether the first upload in progress is of an image made to be written (`upload_log`).
    static UPLOAD_STORAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The cause of the re-upload in progress (`ZERO_CENSUS`).
    static REUPLOAD_CAUSE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Where an upload's time went: the longest of its steps, for the line of a long flip
/// (`hitch::note_since`). Uploads of 256 KiB and less stood for 2.2 of 3.4 s of the uploads named
/// there, some with nothing to copy and 77 ms long: what they waited for was not said (v165h1,
/// 2026-12-19).
#[derive(Clone, Copy)]
struct Steps {
    last: std::time::Instant,
    longest: (std::time::Duration, &'static str),
}

impl Steps {
    fn new(now: std::time::Instant) -> Steps {
        Steps { last: now, longest: (std::time::Duration::ZERO, "") }
    }

    /// The step `name` ended now; the next begins.
    fn end(&mut self, now: std::time::Instant, name: &'static str) {
        let d = now.saturating_duration_since(self.last);
        if d > self.longest.0 {
            self.longest = (d, name);
        }
        self.last = now;
    }

    /// ", 44 ms of it in ..." for one of a millisecond or more.
    fn text(&self) -> String {
        match self.longest.0.as_millis() {
            0 => String::new(),
            ms => format!(", {ms} ms of it in {}", self.longest.1),
        }
    }
}

thread_local! {
    static UPLOAD_STEPS: std::cell::Cell<Option<Steps>> = const { std::cell::Cell::new(None) };
}

fn steps_begin(now: std::time::Instant) {
    UPLOAD_STEPS.with(|s| s.set(Some(Steps::new(now))));
}

fn step_ends(now: std::time::Instant, name: &'static str) {
    UPLOAD_STEPS.with(|c| {
        if let Some(mut s) = c.get() {
            s.end(now, name);
            c.set(Some(s));
        }
    });
}

fn steps_text() -> String {
    UPLOAD_STEPS.with(|c| c.get()).map_or(String::new(), |s| s.text())
}

#[cfg(test)]
#[test]
fn an_uploads_longest_step_is_named() {
    let t = std::time::Instant::now();
    let at = |ms: u64| t + std::time::Duration::from_millis(ms);
    let mut s = Steps::new(t);
    assert_eq!(s.text(), "");
    s.end(at(2), "a");
    s.end(at(46), "b");
    s.end(at(50), "c");
    assert_eq!(s.text(), ", 44 ms of it in b");
}

/// Status part: `ZERO_CENSUS` ("" when off).
pub fn zero_census_line() -> String {
    if !zero_census() {
        return String::new();
    }
    use std::sync::atomic::Ordering::Relaxed;
    const NAMES: [&str; 7] = ["first", "commit", "other mapping change", "file read", "CPU write", "GPU write", "other"];
    let parts: Vec<String> = (1..7)
        .filter(|&k| ZERO_CENSUS[k][0].load(Relaxed) > 0)
        .map(|k| {
            let v: Vec<u64> = ZERO_CENSUS[k].iter().map(|c| c.load(Relaxed)).collect();
            format!("{} {} parts ({} all zero; {} MiB, {} MiB zero; {} ms)", NAMES[k], v[0], v[1], v[2] >> 20, v[3] >> 20, v[4] / 1_000_000)
        })
        .collect();
    format!("    re-uploaded parts by cause (`DS_ZERO_CENSUS`): {}\n", parts.join("; "))
}

/// `DS_GPU_DETILE_CHECK=1`: every upload detiled on the GPU reads back the
/// tiled bytes it copied and the rows it made; the CPU's detiling of that
/// copy must give the same rows, (mip, layer) by (mip, layer), and guest
/// bytes that differ from the copy changed during the upload.
fn gpu_detile_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_DETILE_CHECK").ok().as_deref() == Some("1"))
}

/// Video-memory buffers kept for GPU detiling (tiled bytes, packed rows) up
/// to this size each and DETILE_POOL in all; larger uploads make and free
/// their own. Uploads detiled on the GPU are in flight (not waited for) with
/// up to DETILE_INFLIGHT bytes of such buffers.
const DETILE_KEEP: u64 = 128 << 20;
const DETILE_POOL: u64 = 256 << 20;
const DETILE_INFLIGHT: u64 = 512 << 20;

pub struct DetilePipe {
    pub pipeline: hal::Pipeline,
    pub layout: hal::PipelineLayout,
}

/// The detiling kernel's pipeline (`rdna::kernels::detile`; push
/// descriptors: binding 0 the tiled bytes, 1 the packed rows).
fn detile_pipe() -> Result<&'static DetilePipe, String> {
    static PIPE: std::sync::OnceLock<Result<DetilePipe, String>> = std::sync::OnceLock::new();
    PIPE.get_or_init(|| {
        let set_layout = hal::create_bind_layout(&hal::kernel_storage_bindings(2), true).map_err(|e| format!("detile {e}"))?;
        let layout = hal::create_pipeline_layout(Some(set_layout), &[hal::PushRange { stages: hal::ShaderStages::COMPUTE, offset: 0, size: 4 * rdna::kernels::DETILE_PC_WORDS as u32 }]).map_err(|e| format!("detile {e}"))?;
        let code = rdna::kernels::detile();
        let pipeline = hal::create_compute_pipeline(&hal::ComputeDesc { spirv: &code, layout, subgroup32: false, dispatch_base: false, store: None }).map_err(|e| format!("detile {e}"))?;
        Ok(DetilePipe { pipeline, layout })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// The pipeline of `rdna::kernels::clear_gate` (push descriptors: binding 0 its regions).
pub fn clear_gate_pipe() -> Result<&'static DetilePipe, String> {
    static PIPE: std::sync::OnceLock<Result<DetilePipe, String>> = std::sync::OnceLock::new();
    PIPE.get_or_init(|| {
        let set_layout = hal::create_bind_layout(&hal::kernel_storage_bindings(1), true).map_err(|e| format!("clear gate {e}"))?;
        let layout = hal::create_pipeline_layout(Some(set_layout), &[hal::PushRange { stages: hal::ShaderStages::COMPUTE, offset: 0, size: 4 * rdna::kernels::CLEAR_PC_WORDS as u32 }]).map_err(|e| format!("clear gate {e}"))?;
        let code = rdna::kernels::clear_gate();
        let pipeline = hal::create_compute_pipeline(&hal::ComputeDesc { spirv: &code, layout, subgroup32: false, dispatch_base: false, store: None }).map_err(|e| format!("clear gate {e}"))?;
        Ok(DetilePipe { pipeline, layout })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// The pipeline of `rdna::kernels::changed_gate` (push descriptors: binding 0 its buffer).
fn gate_pipe() -> Result<&'static DetilePipe, String> {
    static PIPE: std::sync::OnceLock<Result<DetilePipe, String>> = std::sync::OnceLock::new();
    PIPE.get_or_init(|| {
        let set_layout = hal::create_bind_layout(&hal::kernel_storage_bindings(1), true).map_err(|e| format!("gate {e}"))?;
        let layout = hal::create_pipeline_layout(Some(set_layout), &[hal::PushRange { stages: hal::ShaderStages::COMPUTE, offset: 0, size: 4 * rdna::kernels::GATE_PC_WORDS as u32 }]).map_err(|e| format!("gate {e}"))?;
        let code = rdna::kernels::changed_gate();
        let pipeline = hal::create_compute_pipeline(&hal::ComputeDesc { spirv: &code, layout, subgroup32: false, dispatch_base: false, store: None }).map_err(|e| format!("gate {e}"))?;
        Ok(DetilePipe { pipeline, layout })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Hashes of (index, guest address, bytes) parts, `threads` groups at a
/// time on the helper pool (`pool`).
fn hash_parts(todo: &[(usize, u64, u64)], threads: usize) -> Vec<(usize, u64)> {
    let per = todo.len().div_ceil(threads.max(1)).max(1);
    let out: Vec<std::sync::atomic::AtomicU64> = todo.iter().map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    super::pool::for_each(todo.len().div_ceil(per), &|c| {
        for k in c * per..((c + 1) * per).min(todo.len()) {
            let (_, a, n) = todo[k];
            out[k].store(hash_bytes(a, n as usize), std::sync::atomic::Ordering::Relaxed);
        }
    });
    todo.iter().zip(out).map(|(t, h)| (t.0, h.into_inner())).collect()
}

/// Hash of `n` bytes at `a` (four independent lanes over 64-bit words).
pub(super) fn hash_bytes(a: u64, n: usize) -> u64 {
    let mut h = [0x9E37_79B9_7F4A_7C15u64, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0x27D4_EB2F_1656_67C5];
    let words = n / 8;
    let p = a as *const u64;
    let mut i = 0;
    while i + 4 <= words {
        for (l, hl) in h.iter_mut().enumerate() {
            let x = unsafe { p.add(i + l).read_unaligned() };
            *hl = (*hl ^ x).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        }
        i += 4;
    }
    let mut tail = 0u64;
    for k in i * 8..n {
        tail = tail.rotate_left(8) ^ unsafe { *((a + k as u64) as *const u8) } as u64;
    }
    h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47) ^ tail.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Sampled hash of one slice of a guest range: the first 256 bytes of every
/// SLICES-th 4 KiB page starting at page `slice`. Unmapped pages count as
/// a marker (partially resident textures map only some of their mips).
/// Whether a texture's hash reads the piece [a, a + n) (else marks it unreadable): the
/// readability map page by page, without the table's lock (`mem::rg_page_readable`), else the
/// table (`cp::guest_readable`). Every texture hash asks this way, so stored and later hashes
/// agree.
#[inline]
fn piece_readable(a: u64, n: u64) -> bool {
    match crate::mem::rg_page_readable(a, n) {
        Some(r) => r && super::cp::valid(a, n),
        None => super::cp::guest_readable(a, n),
    }
}

fn slice_hash(base: u64, size: u64, slice: usize) -> u64 {
    let mut h = 0u64;
    let mut a = base + 4096 * slice as u64;
    while a < base + size {
        let n = 256.min(base + size - a) as usize;
        let v = if piece_readable(a, n as u64) { hash_bytes(a, n) } else { 0x5555_5555_5555_5555 };
        h = h.rotate_left(5) ^ v;
        a += 4096 * SLICES as u64;
    }
    h
}

/// Sampled hash of a guest range (diagnostics): all of it up to 4 KiB, else
/// 256 bytes at 16 evenly spaced points and its last 256 bytes.
pub(crate) fn sampled_hash(base: u64, size: u64) -> u64 {
    let piece = |a: u64, n: u64| if super::cp::guest_readable(a, n) { hash_bytes(a, n as usize) } else { 0x5555_5555_5555_5555 };
    if size <= 4096 {
        return piece(base, size);
    }
    let mut h = 0u64;
    for k in 0..16 {
        h = h.rotate_left(5) ^ piece(base + (size - 256) * k / 16, 256);
    }
    h.rotate_left(5) ^ piece(base + size - 256, 256)
}

/// `all_hashes` (each piece checked and read at once, as `slice_hash` does) with the time its
/// readability checks and its reads took added to `HASH_NS`: which of the two the hash's 1-4 ms
/// per texture at the office went to (cw2/cw3, 2026-12-20). (Not the checks first and the reads
/// after: a partially resident texture's pages are unmapped meanwhile, f3923079's SIGSEGV.)
fn all_hashes_stepped(base: u64, size: u64) -> [u64; SLICES] {
    use std::sync::atomic::Ordering::Relaxed;
    let (mut check_ns, mut read_ns) = (0u64, 0u64);
    let r = std::array::from_fn(|s| {
        let mut h = 0u64;
        let mut a = base + 4096 * s as u64;
        while a < base + size {
            let n = 256.min(base + size - a) as usize;
            let t0 = std::time::Instant::now();
            let ok = piece_readable(a, n as u64);
            let t1 = std::time::Instant::now();
            let v = if ok { hash_bytes(a, n) } else { 0x5555_5555_5555_5555 };
            read_ns += t1.elapsed().as_nanos() as u64;
            check_ns += (t1 - t0).as_nanos() as u64;
            h = h.rotate_left(5) ^ v;
            a += 4096 * SLICES as u64;
        }
        h
    });
    HASH_NS[0].fetch_add(1, Relaxed);
    HASH_NS[1].fetch_add(check_ns, Relaxed);
    HASH_NS[2].fetch_add(read_ns, Relaxed);
    r
}

/// Textures' hashes after their uploads (`all_hashes_stepped`): [count, ns in readability
/// checks, ns in reads].
static HASH_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(test)]
#[test]
fn the_stepped_hashes_are_the_hashes() {
    // (Outside guest memory every piece is unreadable: the pieces' order and count per slice.)
    for size in [0u64, 100, 4096, 4097, 4096 * SLICES as u64 * 3 + 300, 1 << 20] {
        assert_eq!(all_hashes_stepped(0x1000, size), all_hashes(0x1000, size), "size {size}");
    }
}

/// Uploads whose parts the readability map alone called readable (`choose_2d`).
static MAP_ONLY_PARTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn all_hashes(base: u64, size: u64) -> [u64; SLICES] {
    std::array::from_fn(|s| slice_hash(base, size, s))
}

pub struct Images {
    map: HashMap<ImageKey, Image>,
    /// Textures `drop_textures` let go, by the frame they went (`AGED`'s made again).
    aged: HashMap<ImageKey, u64>,
    /// Textures `evict` let go in the last `AGAIN_SECS`, and when (`EVICTED_AGAIN`).
    evicted_at: HashMap<ImageKey, std::time::Instant>,
    /// Block views (uncompressed images over a block-compressed texture's memory, a texel a block)
    /// that are views of that texture (`block_viewable`): its key and image (`place_of`).
    placed: HashMap<ImageKey, (ImageKey, hal::Image)>,
    /// Block views that may become so at their next store.
    copied: HashMap<ImageKey, Copied>,
    /// Block views something draws to: they keep images of their own.
    never_placed: std::collections::HashSet<ImageKey>,
    /// The keys of `map` by base address (`alias` lookups).
    by_base: HashMap<u64, Vec<ImageKey>>,
    /// Addresses with a GPU-written image (render targets, storage images,
    /// stencil planes).
    gpu_bases: GpuBases,
    /// Depth/stencil image of each rendered stencil plane address.
    stencil_of: HashMap<u64, ImageKey>,
    /// The depth and stencil planes of rendered surfaces (`plane_fills`).
    planes: Planes,
    /// Surface of each metadata address (DCC, HTILE) and its clear values.
    /// Fast-clear metadata address -> (image, clear value); ordered for the
    /// range lookups of `note_meta_writes`.
    meta_of: std::collections::BTreeMap<u64, (ImageKey, [u32; 2])>,
    /// Each surface's metadata address at its last bind as a target (0: none) and that
    /// frame (`metamap`).
    meta_now: MetaNow,
    /// DCC blocks whose last draw used an uncompressed native backing. Guest metadata
    /// is no longer a known clear until a later guest write or fill is noted.
    native_dcc_unknown: std::collections::BTreeSet<u64>,
    /// The writes `note_writes` last applied, with LOOKUP_GEN and note_gen
    /// then: the per-item culls report the same two ranges thousands of
    /// times per frame, and noting them again changes nothing until a
    /// pending clear or overwrite is taken or the images change.
    last_note: Option<(Vec<(u64, u64)>, Vec<(u64, u64)>, u64, u64)>,
    note_gen: u64,
    /// Sampled views by T#: (frame, LOOKUP_GEN, track::GEN, view, image).
    /// Within a frame, while no image was created, removed or re-aliased and
    /// no tracked texture source was written, `view` would do nothing but
    /// return the same view (draws bind the same textures thousands of times
    /// per frame; each full lookup took the tracker's lock three times).
    view_memo: HashMap<[u32; 8], ViewMemo>,
    /// `resolved_key` by (T#, storage): (LOOKUP_GEN, key).
    key_memo: HashMap<([u32; 8], bool), (Option<ImageKey>, u64, u32)>,
    /// Images whose metadata a GPU or CP write covered since (fast clears).
    /// Images whose fast-clear metadata was written: (metadata address, its
    /// first word when the writer's value is known: `note_meta_fill`).
    pending_clears: HashMap<ImageKey, PendingClear>,
    samplers: HashMap<([u32; 4], bool, u32), hal::Sampler>,
    pool: hal::CmdPool,
    cmd: hal::CmdBuffer,
    fence: hal::Fence,
    /// The one-shot's GPU timestamps (`upload_stamps`).
    qp: hal::QueryPool,
    /// Staging buffers not in use (`staging`), uploads submitted without
    /// waiting (command buffer, fence, its timestamps, the staging buffer it
    /// reads; oldest first) and the command buffers, fences and timestamps
    /// of completed ones.
    inflight: std::collections::VecDeque<(hal::CmdBuffer, hal::Fence, hal::QueryPool, Held)>,
    spare_cmds: Vec<(hal::CmdBuffer, hal::Fence, hal::QueryPool)>,
    /// GPU detiling's video-memory buffers not in use: (buffer, memory,
    /// capacity).
    detile_free: Vec<(hal::Buffer, hal::Memory, u64)>,
    /// GPU detiling's transfers on the copy queue: its command pool (made
    /// on first use), spare command buffers, and the timeline its copies
    /// signal with `copy_value` (the main queue's part waits on it).
    copy_pool: hal::CmdPool,
    copy_spare: Vec<hal::CmdBuffer>,
    copy_timeline: hal::Timeline,
    copy_value: u64,
    reported: HashMap<String, u64>,
    pub uploads: u64,
    pub reuploads: u64,
    pub upload_bytes: u64,
    pub upload_ns: u64,
    /// Counts storage-image bindings (write generations).
    write_seq: u64,
    /// GPU-owned images with a known guest span, by address (see
    /// `note_overwrites`), and how many are marked.
    owned: SpanIndex<ImageKey>,
    pending_overwrites: usize,
    /// Images marked overwritten (with `pending_clears`' keys: the set
    /// `pending_hit` reads), and a count of changes to both (published at
    /// the end of `with` when it moved).
    overwritten_keys: super::fx::Set<ImageKey>,
    /// Textures only read, the GPU's while GPU work writes their memory (`borrow_written`).
    borrowed: HashMap<ImageKey, Borrowed>,
    /// Overwritten images whose reload a whole-surface fast clear made unneeded.
    overwrite_superseded: u64,
    /// Overwritten images that only writes through front end 2's mirror by marking shaders
    /// covered (`note_overwrites_marked`), with the write-back's record of their pages from
    /// before those writes (`fe2::written_watch`): reloaded only if the write-back stored to
    /// one of their pages since (or cannot tell). Any other covering write removes the entry.
    marked_only: HashMap<ImageKey, super::fe2::WrittenWatch>,
    /// For a fast clear pending by writes of unknown data that all mark their stores: the
    /// write-back's record of the page its metadata starts in, taken before the first of them
    /// (`note_meta_writes`). A shader's write range is what its descriptor spans, often a whole
    /// transient heap: when none of it was stored there, the metadata still holds what it held
    /// (`take_clears`).
    meta_watch: HashMap<ImageKey, super::fe2::WrittenWatch>,
    /// Pending clears such writes made: [dropped, nothing was stored there; a fill's, which stood;
    /// stored there; not told].
    meta_told: [u64; 4],
    /// Those the GPU decided in its command stream (`gated_clears`).
    clears_gated: u64,
    /// Reloads `marked_only` found unneeded: the write-back stored to none of the image's
    /// pages; and those it could not tell for (reloaded).
    pub overwrite_unwritten: u64,
    pub overwrite_untold: u64,
    pending_change: u64,
    pending_published: u64,
    /// Textures the scrubber visits in turn (`scrub_batch`), rebuilt when
    /// LOOKUP_GEN moves, and its position.
    scrub_keys: Vec<ImageKey>,
    scrub_gen: u64,
    scrub_at: usize,
    /// GPU-owned images reloaded from guest memory after buffer writes
    /// covered them: cleared (all zero) / uploaded.
    pub overwrite_clears: u64,
    pub overwrite_uploads: u64,
    /// Zero images for unused image table entries, by view type.
    dummies: HashMap<(hal::ViewDim, rdna::translate::NumClass), hal::ImageView>,
    /// Depth images grown (status line).
    pub depth_grows: u64,
    /// Bases of R32 float / R16 unorm images bound as storage: compute
    /// views of a depth plane (`depth_copies`).
    depth_feeds: super::fx::Set<u64>,
    /// CMASK metadata addresses (`Surface::cmask`) and those set to "every quad drawn" since
    /// their last fast clear (`Exec::expand_cmasks`).
    cmask_meta: super::fx::Set<u64>,
    cmask_expanded: super::fx::Set<u64>,
    /// The colour each metadata block's last fast clear of code 0 was applied with, until its
    /// CMASK target is drawn to (`clear_owed`).
    zero_clears: super::fx::Map<u64, ZeroClear>,
    /// Fills of blocks that no target known had as metadata, by address
    /// (`Images::unclaimed_fill`).
    loose_fills: super::fx::Map<u64, LooseFill>,
    /// Images whose re-upload a thread left for after the lock
    /// (`RefreshJob`).
    refreshing: HashMap<ImageKey, std::sync::Arc<RefreshWait>>,
    /// Textures the CPU wrote anew (`Rewrites`).
    rewritten: HashMap<ImageKey, Rewrites>,
    /// Cold uploaded textures out of the cache, their memory purgeable (`DS_PURGEABLE`).
    parked: HashMap<ImageKey, Parked>,
}

unsafe impl Send for Images {}

pub static IMAGES: Mutex<Option<Images>> = Mutex::new(None);

/// Prepared through the same sampled-view lookup used by translated shaders. The token
/// does not pin the image until the complete draw's image lease is acquired.
#[cfg(target_os = "linux")]
pub struct PreparedNativeSample {
    key: ImageKey,
    view: hal::ImageView,
    view_key: (hal::Format, hal::ViewDim, u32, u32, u32, u32, [u8; 4], u32),
    id: u64,
    span: u64,
    repage: u64,
    source: Option<(u32, u32)>,
    depth: Option<NativeDepthRequest>,
}

#[cfg(target_os = "linux")]
impl PreparedNativeSample {
    /// Full depth and stencil guest ranges required for the mapping exclusion.
    pub fn depth_planes(&self) -> Option<NativeDepthRequest> { self.depth }
}

/// Resolve the exact guest sampled view before sealing the translated batch. Callers must
/// preserve the T#'s view dimension; nonzero LOD floors and unsupported aliases fail closed.
#[cfg(target_os = "linux")]
pub fn prepare_native_sample(t: &Tsharp, want: Option<hal::ViewDim>) -> Option<PreparedNativeSample> {
    prepare_native_sample_why(t, want).ok()
}

/// Report the first failed sampled view admission check.
#[cfg(target_os = "linux")]
pub fn prepare_native_sample_why(t: &Tsharp, want: Option<hal::ViewDim>) -> Result<PreparedNativeSample, &'static str> {
    use std::sync::atomic::Ordering;
    let c = super::vk::try_ctx().ok_or("no Vulkan context")?;
    if c.sampled_export_size == 0 || c.compute.is_some() || super::vk::image_export::active() || matches!(t.ty, 14 | 15) { return Err("sample export disabled, busy or unsupported type"); }
    let key = Images::key_of(t).ok_or("sample key")?;
    let span = guest_size(t).ok_or("sample guest span")?;
    if key.format.is_depth() || span == 0 { return Err("sample depth format or empty span"); }
    let repage = crate::mem::repage_seq();
    with(|im| {
        if let Some((depth_key, "depth of")) = im.lookup(&key, false) {
            return prepare_native_depth_sample(im, c, t, key, depth_key, want, span, repage).ok_or("depth alias admission");
        }
        let requested = key;
        let key = match im.lookup(&requested, false) {
            Some((alias, "alias")) if c.gfx11_image_export && title_uint_unorm_alias(requested, alias)
                && t.base_level == 0 && t.last_level == 0 && t.min_lod == 0
                && want.is_none_or(|dim| dim == hal::ViewDim::D2) => alias,
            _ => requested,
        };
        if key != requested && !im.map.get(&key).is_some_and(|img| img.gpu_written && img.source.is_none()) { return Err("sample alias ownership"); }
        // A CPU-sourced texture must already have a settled version before lookup. A first
        // upload or dirty refresh can proceed on the translated draw; retry on a later draw.
        let before = im.map.get(&key).and_then(|img| img.source).and_then(|region| super::track::settled_gen(region).map(|g| (region, g)));
        let (view, image, _) = im.view_full(t, false, super::FRAMES.load(Ordering::Relaxed), want, None).ok().ok_or("sample view lookup")?;
        let img = im.map.get(&key).ok_or("sample exact key missing")?;
        if key != requested && im.lookup(&requested, false) != Some((key, "alias")) { return Err("sample alias changed"); }
        if img.image != image { return Err("sample aliased image"); }
        native_sample_current_why(img, title_uint_unorm_alias(requested, key))?;
        if dropped(&key) != 0 { return Err("sample dropped"); }
        if view_floor(view) != 0 { return Err("sample nonzero LOD floor"); }
        let view_key = img.views.iter().find(|(k, v)| **v == view && k.0 == requested.format).map(|(k, _)| *k).ok_or("sample exact view missing")?;
        let id = img.mem.export_id().ok_or("sample export id")?;
        let source = match img.source {
            Some(region) if !img.gpu_written && super::track::protected() && before.is_some_and(|(r, g)| r == region && super::track::settled_gen(region) == Some(g)) => before,
            None if img.gpu_written => None,
            _ => return Err("sample source generation or ownership"),
        };
        let span = span.max(img.span);
        if let Some((region, generation)) = source {
            if im.refreshing.contains_key(&key) { return Err("sample refreshing"); }
            if img.native_source_gen != source {
                // The ordinary synchronous first upload arms tracking after reading bytes.
                // A failed refresh can also consume dirty marks. Prove this generation with a
                // complete upload while tracking is armed, once per changed source version.
                super::track::rearm(region);
                if super::track::armed_gen(region) != Some(generation) { return Err("sample source not armed"); }
                let (base, size) = im.upload(image, key, t).ok().ok_or("sample upload")?;
                if base != key.base || size < span || super::track::settled_gen(region) != Some(generation) { return Err("sample upload span or generation"); }
                let img = im.map.get_mut(&key).ok_or("sample lost after upload")?;
                img.native_source_gen = source;
            }
        }
        Ok(PreparedNativeSample { key, view, view_key, id, span, repage, source, depth: None })
    })
}

/// G4c (NATIVEC): whether a native compute dispatch's raw buffer ranges alias an image the
/// translated path holds. A write must not touch any cached image (its copy would not see the
/// bytes); a read must not touch a GPU-written one (guest memory may be stale under it).
#[cfg(target_os = "linux")]
pub fn native_buffers_alias_images(writes: &[(u64, u64)], reads: &[(u64, u64)]) -> Option<&'static str> {
    let hit = |r: &[(u64, u64)], b: u64, n: u64| r.iter().any(|&(a, m)| a < b.saturating_add(n) && b < a.saturating_add(m));
    with(|im| {
        for i in im.map.values() {
            let (b, n) = (i.key.base, i.span.max(i.bytes));
            if hit(writes, b, n) {
                return Some(if i.gpu_written { "write over a GPU-written image" } else { "write over a cached image" });
            }
            if i.gpu_written && hit(reads, b, n) {
                return Some("read of a GPU-written image");
            }
        }
        None
    })
}

#[cfg(target_os = "linux")]
fn title_uint_unorm_alias(requested: ImageKey, actual: ImageKey) -> bool {
    matches!((requested.format, actual.format, actual.width, actual.height),
        (hal::Format::R8_UNORM, hal::Format::R8_UINT, 3840, 2160) | (hal::Format::R8G8_UNORM, hal::Format::R8G8_UINT, 1920, 1080))
        && requested == (ImageKey { format: requested.format, ..actual })
        && actual.layers == 1 && actual.levels == 1 && !actual.ty3d && !actual.cube
}

/// Exact whole mip-0 storage view for a GPU-owned R32_UINT array, gfx11 half-float image,
/// or the calibrated gfx1201 RG32_UINT clear target. Only the gfx11 half-float classes
/// can also start from a fully write-tracked and freshly uploaded CPU source.
/// Preparing it does not announce a GPU write; only successful handback does.
#[cfg(target_os = "linux")]
pub struct PreparedNativeStorage(PreparedNativeSample, Option<NativeStorageMeta>);

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NativeStorageMeta {
    base: u64,
    span: u64,
}

#[cfg(target_os = "linux")]
impl PreparedNativeStorage {
    /// All guest data and metadata ranges must remain mapped through handback.
    pub fn guest_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        std::iter::once((self.0.key.base, self.0.span)).chain(self.1.map(|meta| (meta.base, meta.span)))
    }
}

#[cfg(target_os = "linux")]
pub fn prepare_native_storage(t: &Tsharp) -> Option<PreparedNativeStorage> {
    prepare_native_storage_inner(t, None)
}

/// Prepare a calibrated DCC storage image with its complete guest metadata span.
/// The caller must obtain mapping exclusion and verify pending metadata writes are idle before
/// using an explicit DCC storage export. No guest metadata is read or modified here.
#[cfg(target_os = "linux")]
pub fn prepare_native_storage_with_dcc(t: &Tsharp, metadata_span: u64) -> Option<PreparedNativeStorage> {
    let base = t.metadata()?;
    // The captured metadata fill V# covers 7680 * 16 bytes; rounding to the guest
    // page gives 128 KiB, up to the next distinct captured resource.
    if base % crate::mem::PAGE != 0 || metadata_span != 0x20000 || base.checked_add(metadata_span).is_none() { return None; }
    prepare_native_storage_inner(t, Some(NativeStorageMeta { base, span: metadata_span }))
}

#[cfg(target_os = "linux")]
fn prepare_native_storage_inner(t: &Tsharp, dcc: Option<NativeStorageMeta>) -> Option<PreparedNativeStorage> {
    use std::sync::atomic::Ordering;
    let c = super::vk::try_ctx()?;
    if c.storage_export_size == 0 || c.compute.is_some() || super::vk::image_export::active()
        || t.base_level != 0 || t.last_level != 0 || t.max_mip != 0 || t.base_array != 0 {
        return None;
    }
    let key = Images::key_of(t)?;
    let dim = match (t.ty, key.format, key.layers) {
        (13, hal::Format::R32_UINT, 4) if c.gfx11_image_export => hal::ViewDim::D2Array,
        (9, hal::Format::R16_SFLOAT | hal::Format::R16G16_SFLOAT, 1) if c.gfx11_image_export => hal::ViewDim::D2,
        (9, hal::Format::R16G16B16A16_SFLOAT, 1) if c.gfx11_image_export && dcc.is_some() && key.width == 2560 && key.height == 1440 => hal::ViewDim::D2,
        (9, hal::Format::R32G32_UINT, 1) if c.sampled_export_gfx12 && dcc.is_some() && key.width == 2560 && key.height == 1440 => hal::ViewDim::D2,
        _ => return None,
    };
    if storage_order(key.format, t.dst_sel) != Ok(key.format) { return None; }
    let span = guest_size(t)?;
    if let Some(meta) = dcc {
        // Both captured T# classes use tiled data and the explicit full metadata
        // envelope. Gfx12 RG32 metadata follows the allocation; the captured gfx11
        // half-float metadata is a distinct allocation elsewhere in guest memory.
        if t.sw_mode != 27 || t.min_lod != 0 || span != 30_146_560 || key.base.checked_add(span).is_none()
            || native_overlap(key.base, span, meta.base, meta.span) { return None; }
        if c.sampled_export_gfx12 {
            if key.base.checked_add(span) != Some(meta.base) { return None; }
        } else if !(c.gfx11_image_export && key.format == hal::Format::R16G16B16A16_SFLOAT) { return None; }
    } else if c.sampled_export_gfx12 { return None; }
    let repage = crate::mem::repage_seq();
    with(|im| {
        let original = im.map.get(&key);
        if let Some(meta) = dcc {
            if !original.is_some_and(|img| img.gpu_written && img.source.is_none())
                || !native_storage_metadata_current(im, key, meta, repage) { return None; }
        }
        if original.is_some_and(|img| !native_storage_current(c, img)) || im.refreshing.contains_key(&key) || im.pending_clears.contains_key(&key) { return None; }
        // Only the half-float CPU source class is admitted after a settled full upload.
        // DCC and array classes must already be GPU-owned.
        if original.is_none() && (!native_storage_initial_source(c, key) || !super::track::protected() || poison_first(&key).is_some()) { return None; }
        let original_image = original.map(|img| img.image);
        let (view, image, _) = im.view_full_mode(t, true, super::FRAMES.load(Ordering::Relaxed), Some(dim), None, false).ok()?;
        let img = im.map.get(&key)?;
        if original_image.is_some_and(|original| image != original) || image != img.image || !native_storage_current(c, img) || dropped(&key) != 0 { return None; }
        let view_key = img.views.iter().find(|(k, v)| **v == view && **k == (key.format, dim, 0, 1, 0, key.layers, [4, 5, 6, 7], 1)).map(|(k, _)| *k)?;
        let id = img.mem.export_id()?;
        let span = span.max(img.span);
        let source = match img.source {
            None if img.gpu_written => None,
            Some(region) if !img.gpu_written && native_storage_initial_source(c, key) && super::track::protected() => {
                if im.refreshing.contains_key(&key) { return None; }
                let generation = super::track::settled_gen(region)?;
                let source = Some((region, generation));
                if img.native_source_gen != source {
                    super::track::rearm(region);
                    if super::track::armed_gen(region) != Some(generation) { return None; }
                    let (base, size) = im.upload(image, key, t).ok()?;
                    if base != key.base || size < span || super::track::settled_gen(region) != Some(generation) { return None; }
                    im.map.get_mut(&key)?.native_source_gen = source;
                }
                source
            }
            _ => return None,
        };
        Some(PreparedNativeStorage(PreparedNativeSample { key, view, view_key, id, span, repage, source, depth: None }, dcc))
    })
}

#[cfg(target_os = "linux")]
fn native_storage_initial_source(c: &super::vk::Ctx, key: ImageKey) -> bool {
    c.gfx11_image_export && matches!(key.format, hal::Format::R16_SFLOAT | hal::Format::R16G16_SFLOAT)
}

#[cfg(target_os = "linux")]
fn native_storage_current(c: &super::vk::Ctx, img: &Image) -> bool {
    let k = img.key;
    (c.gfx11_image_export && (matches!((k.format, k.layers), (hal::Format::R32_UINT, 4) | (hal::Format::R16_SFLOAT | hal::Format::R16G16_SFLOAT, 1))
        || k.format == hal::Format::R16G16B16A16_SFLOAT && (k.width, k.height, k.layers) == (2560, 1440, 1)
            && img.write_gen != 0 && img.mip_gens == [img.write_gen])
        || c.sampled_export_gfx12 && k.format == hal::Format::R32G32_UINT && k.width == 2560 && k.height == 1440 && k.layers == 1)
        && !k.ty3d && !k.cube && k.levels == 1
        && ((img.gpu_written && img.source.is_none()) || (!img.gpu_written && native_storage_initial_source(c, k) && img.source.is_some()))
        && !img.overwritten && img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
        && img.gpu_parts.is_empty() && img.part_gens.is_empty() && img.block_gen == 0 && img.mip_gens.len() <= 1
}

#[cfg(target_os = "linux")]
fn native_storage_metadata_current(im: &Images, key: ImageKey, meta: NativeStorageMeta, repage: u64) -> bool {
    let Some(&(owner, clear)) = im.meta_of.get(&meta.base) else { return false };
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    owner == key && im.meta_now.get(&key).map(|v| v.0) == Some(meta.base)
        && !im.cmask_meta.contains(&meta.base)
        && !im.meta_of.range(meta.base..meta.base + meta.span).any(|(&base, _)| base != meta.base)
        && !im.pending_clears.iter().any(|(k, v)| *k == key || v.0 == meta.base)
        && !im.loose_fills.contains_key(&meta.base)
        && !im.zero_clears.get(&meta.base).is_some_and(|c| clear_owed(c, key.base, false, clear, frame))
        && !crate::mem::repaged_since(meta.base, meta.base + meta.span, repage)
}

/// Actual calibrated gfx1201 storage T# for the 2560x1440 RG32_UINT clear.
#[cfg(target_os = "linux")]
fn gfx12_rg32_storage_address(bytes: &[u8]) -> Option<u64> {
    if !matches!(bytes.len(), 32 | 64) || bytes[32..].iter().any(|&b| b != 0) { return None; }
    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
    if words[1] & !0xff != 0xc0600000 || words[2..] != [0x0167c27f, 0x9030022c, 0, 0x00400000, 0x00348000, 0] {
        return None;
    }
    let address = ((u64::from(words[1] & 0xff) << 32) | u64::from(words[0])) << 8;
    (address != 0).then_some(address)
}

/// Only the captured single-layer R32_FLOAT view of a D32S8 depth plane is admitted.
#[cfg(target_os = "linux")]
fn prepare_native_depth_sample(im: &mut Images, c: &super::vk::Ctx, t: &Tsharp, alias: ImageKey, key: ImageKey, want: Option<hal::ViewDim>, span: u64, repage: u64) -> Option<PreparedNativeSample> {
    use std::sync::atomic::Ordering;
    if !(c.gfx11_image_export || c.sampled_export_gfx12 && key.width == 2560 && key.height == 1440) || alias.format != hal::Format::R32_SFLOAT || t.ty != 9 || t.sw_mode != 24
        || t.base_level != 0 || t.last_level != 0 || t.max_mip != 0 || t.base_array != 0 || t.min_lod != 0
        || want.is_some_and(|dim| dim != hal::ViewDim::D2) || alias.layers != 1 || alias.levels != 1 { return None; }
    let original = im.map.get(&key)?;
    let original_image = original.image;
    let depth = native_sample_depth_planes(im, original, span)?;
    let (view, image, _) = im.view_full(t, false, super::FRAMES.load(Ordering::Relaxed), want, None).ok()?;
    let img = im.map.get(&key)?;
    if img.image != image || image != original_image || native_sample_depth_planes(im, img, span)? != depth || view_floor(view) != 0 { return None; }
    let swizzle = [0, 3, 6, 9].map(|shift| ((t.dst_sel >> shift) & 7) as u8);
    let view_key = img.views.iter().find(|(k, v)| **v == view && **k == (key.format, hal::ViewDim::D2, 0, 1, 0, 1, swizzle, 0)).map(|(k, _)| *k)?;
    Some(PreparedNativeSample { key, view, view_key, id: img.mem.export_id()?, span: depth.depth_span, repage, source: None, depth: Some(depth) })
}

#[cfg(target_os = "linux")]
fn native_sample_depth_planes(im: &Images, img: &Image, span: u64) -> Option<NativeDepthRequest> {
    let key = img.key;
    if key.format != hal::Format::D32_SFLOAT_S8_UINT || key.layers != 1 || key.levels != 1 || key.ty3d || key.cube
        || !img.gpu_written || img.source.is_some() || !native_sample_current(img)
        || img.mem.offset != 0 || img.mem.slab().is_some() || im.refreshing.contains_key(&key) || im.pending_clears.contains_key(&key) { return None; }
    let alias = ImageKey { format: hal::Format::R32_SFLOAT, ..key };
    if im.lookup(&alias, false) != Some((key, "depth of")) { return None; }
    let depth_span = span.max(img.span).max(im.planes.span(key.base, key, false)?);
    let mut stencils = im.stencil_of.iter().filter_map(|(&base, &k)| (k == key).then(|| im.planes.span(base, key, true).map(|span| (base, span))).flatten());
    let (stencil_base, stencil_span) = stencils.next()?;
    if stencils.next().is_some() || stencil_base == 0 || stencil_span == 0 || native_overlap(key.base, depth_span, stencil_base, stencil_span) { return None; }
    Some(NativeDepthRequest { depth_base: key.base, depth_span, stencil_base, stencil_span })
}

#[cfg(target_os = "linux")]
fn depth_sample_descriptor_address(c: &super::vk::Ctx, bytes: &[u8]) -> Option<u64> {
    if !c.sampled_export_gfx12 { return super::vk::image_export::descriptor_address(bytes); }
    if !matches!(bytes.len(), 32 | 64) || bytes[32..].iter().any(|&b| b != 0) { return None; }
    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
    // Calibrated gfx1201 D32S8 depth aspect: 2560x1440, mip0, SW3,
    // actual read-only compression and no separate metadata pointer.
    if words[1] & !0xff != 0xc02c0000 || words[2] != 0x0167c27f
        || words[3] & !0xfff != 0x92300000 || !matches!(words[3] & 0xfff, 0x204 | 0x924)
        || words[4] != 0 || words[5] != 0x00400000 || words[6] != 0x00208000 || words[7] != 0 { return None; }
    let address = ((u64::from(words[1] & 0xff) << 32) | u64::from(words[0])) << 8;
    (address != 0).then_some(address)
}

#[cfg(target_os = "linux")]
fn gfx12_title_sample_address(bytes: &[u8], format: u32, linear: bool) -> Option<u64> {
    if !matches!(bytes.len(), 32 | 64) || bytes[32..].iter().any(|&b| b != 0) { return None; }
    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
    if linear {
        if words[1] & !0xff != 0xc0720000 || words[2] != 0x0086c1df || words[3] != 0x90000fac
            || words[4] != 0x77f || words[5] != 0x00400000 || words[6] != 0x00208000 || words[7] != 0 { return None; }
    } else {
        let class = ((words[1] >> 17) & 255, words[3] >> 28, (words[3] >> 20) & 31);
        if class.0 != format || !matches!(class, (1 | 14, 9, 1) | (14, 9, 2)) || words[6] != 0x00248000 || words[7] != 0 { return None; }
    }
    let address = ((u64::from(words[1] & 0xff) << 32) | u64::from(words[0])) << 8;
    (address != 0).then_some(address)
}

#[cfg(target_os = "linux")]
fn title_rgba8_mip_words(words: &[u32; 8]) -> bool {
    (words[1] & !0xff) == 0xc2aa0000 && words[2..] == [0x00ffc0ff, 0x91ba0fac, 0, 0x00400000, 0, 0]
}

#[cfg(target_os = "linux")]
fn native_sample_current(img: &Image) -> bool {
    native_sample_current_for_view(img, false)
}

#[cfg(target_os = "linux")]
fn native_sample_current_for_view(img: &Image, uint_unorm_alias: bool) -> bool {
    // These storage backings are calibrated only for their normalized aliases.
    if matches!((img.key.format, img.key.width, img.key.height),
        (hal::Format::R8_UINT, 3840, 2160) | (hal::Format::R8G8_UINT, 1920, 1080))
        && img.key.layers == 1 && img.key.levels == 1 && !img.key.ty3d && !img.key.cube && !uint_unorm_alias { return false; }
    !img.overwritten && (img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD || native_sample_colour_current(img))
        && img.gpu_parts.is_empty() && img.part_gens.is_empty() && img.block_gen == 0
        && (img.mip_gens.is_empty() || (img.gpu_written && img.source.is_none() && img.write_gen != 0
            && img.key.format == hal::Format::R16G16B16A16_SFLOAT
            && (img.key.width, img.key.height, img.key.layers, img.key.levels, img.key.ty3d, img.key.cube) == (1280, 720, 1, 4, false, false)
            && img.mip_gens == [img.write_gen] && img.layout.is_some() && img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
            && super::vk::try_ctx().is_some_and(|c| c.gfx11_image_export)) || (img.gpu_written && img.source.is_none()
            && img.key.levels == 1 && img.key.layers == 1 && !img.key.ty3d && !img.key.cube && img.mip_gens.len() == 1 && img.mip_gens[0] != 0
            && super::vk::try_ctx().is_some_and(|c| {
                c.gfx11_image_export && (img.key.format == hal::Format::R8G8_UNORM
                    || img.key.format == hal::Format::R16G16B16A16_SFLOAT
                        && matches!((img.key.width, img.key.height), (1280, 720) | (1280, 1440) | (2560, 1440))
                        && img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
                    || uint_unorm_alias && matches!((img.key.format, img.key.width, img.key.height),
                        (hal::Format::R8_UINT, 3840, 2160) | (hal::Format::R8G8_UINT, 1920, 1080))
                    || img.key.format == hal::Format::R32_UINT && img.key.width == 160 && img.key.height == 90
                    || matches!((img.key.format, img.key.width, img.key.height), (hal::Format::R32_UINT | hal::Format::B10G11R11_UFLOAT_PACK32, 1280, 720))
                        && img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
                    || c.sampled_export_gfx12 && (img.key.format == hal::Format::R8G8_UNORM && img.key.width == 160 && img.key.height == 90
                        || img.key.format == hal::Format::R16G16B16A16_SFLOAT
                            && matches!((img.key.width, img.key.height), (1280, 720) | (2560, 1440))
                            && img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
            })))
}

#[cfg(target_os = "linux")]
fn native_sample_current_why(img: &Image, uint_unorm_alias: bool) -> Result<(), &'static str> {
    if img.overwritten { return Err("sample overwritten"); }
    if !(img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD || native_sample_colour_current(img)) { return Err("sample backing not exportable"); }
    if !img.gpu_parts.is_empty() || !img.part_gens.is_empty() || img.block_gen != 0 { return Err("sample partial GPU ownership"); }
    if !native_sample_current_for_view(img, uint_unorm_alias) { return Err("sample mip generations or uncalibrated alias"); }
    Ok(())
}

#[cfg(target_os = "linux")]
fn native_sample_colour_current(img: &Image) -> bool {
    let k = img.key;
    k.format == hal::Format::R16G16B16A16_SFLOAT && k.layers == 1 && k.levels == 1 && !k.ty3d && !k.cube
        && img.gpu_written && img.source.is_none() && img.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
        && img.mem.offset == 0 && img.mem.slab().is_none()
        && super::vk::try_ctx().is_some_and(|c| c.gfx11_image_export || c.sampled_export_gfx12 && k.width == 1920 && k.height == 540)
}

/// Storage binding generations cannot order a backing that was also written
/// by an attachment, copy, clear or guest overwrite.
#[cfg(target_os = "linux")]
fn native_storage_generation(img: &Image) -> bool {
    img.gpu_written && !img.overwritten && img.source.is_none() && img.write_gen != 0
        && img.mip_gens.iter().max() == Some(&img.write_gen)
        && img.gpu_parts.is_empty() && img.part_gens.is_empty() && img.block_gen == 0
        && !is_depth(img.key.format) && !img.unsequenced_write
}

#[cfg(target_os = "linux")]
fn native_overlap_ordered(sample: &Image, other: &Image) -> bool {
    native_storage_generation(sample) && native_storage_generation(other)
        && sample.image != other.image && sample.write_gen > other.write_gen
        // A mixed initialized/stored mip chain is safe to sample directly, but
        // its latest binding does not prove every sampled mip newer than an alias.
        && sample.mip_gens.len() == sample.key.levels as usize
        && sample.mip_gens.iter().all(|&generation| generation == sample.write_gen)
}

#[cfg(target_os = "linux")]
fn native_overlap(a: u64, n: u64, b: u64, m: u64) -> bool {
    a < b.saturating_add(m) && b < a.saturating_add(n)
}

#[cfg(target_os = "linux")]
pub struct NativeSampledView {
    /// Index into Export::sampled_backings; the array is in request order.
    pub backing: usize,
    pub descriptor: Vec<u8>,
    pub allocation_descriptor: Vec<u8>,
}

#[cfg(target_os = "linux")]
struct SampledLease {
    key: ImageKey,
    span: u64,
    repage: u64,
    depth: Option<NativeDepthRequest>,
    storage_meta: Option<NativeStorageMeta>,
}

/// The title's depth and optional stencil guest ranges for this draw. Supply their full
/// tiled byte spans; stencil_base is zero only for an image with no stencil plane.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NativeDepthRequest {
    pub depth_base: u64,
    pub depth_span: u64,
    pub stencil_base: u64,
    pub stencil_span: u64,
}

/// Actual OPAQUE_FD depth backing. The depth plane starts at the allocation base. A stencil
/// offset, when present, comes from two actual same-image RADV view descriptor addresses.
/// The native importer must also verify the BO's Z_X/plain depth metadata before submission.
#[cfg(target_os = "linux")]
pub struct NativeDepthExport {
    /// Complete guest plane ranges, including any cache-known padding. The caller
    /// must cover these ranges with its pre-held mapping exclusion before native submit.
    pub guest: NativeDepthRequest,
    pub backing: super::vk::image_export::SampledBacking,
    pub vk_format: ash::vk::Format,
    pub extent: [u32; 2],
    pub depth_descriptor: Vec<u8>,
    pub stencil_descriptor: Option<Vec<u8>>,
    pub stencil_offset: Option<u64>,
}

#[cfg(target_os = "linux")]
struct DepthLease {
    key: ImageKey,
    request: NativeDepthRequest,
}

/// The exact color attachment selected by ordinary target lookup before sealing
/// translated work. The external allocation identity and full guest range must
/// still match under the later export guard.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
pub struct PreparedNativeColourTarget {
    key: ImageKey,
    image: hal::Image,
    id: u64,
    span: u64,
    repage: u64,
}

#[cfg(target_os = "linux")]
impl PreparedNativeColourTarget {
    pub fn guest_range(&self) -> (u64, u64) { (self.key.base, self.span) }
    pub fn backing_id(&self) -> u64 { self.id }
}

/// Use the translated renderer's exact attachment selection and bookkeeping,
/// before sealing the batch. Mapping exclusion at external release remains the
/// caller's responsibility. This preparation performs no native write.
#[cfg(target_os = "linux")]
pub fn prepare_native_colour_target(s: &Surface, guest_span: u64) -> Result<PreparedNativeColourTarget, &'static str> {
    let c = super::vk::try_ctx().ok_or("no Vulkan context")?;
    if !c.image_export || c.compute.is_some() || super::vk::image_export::active() { return Err("target export disabled or busy"); }
    if guest_span == 0 || s.base.checked_add(guest_span).is_none() || s.mip != 0 || s.slice != 0
        || s.ty3d || s.layers.max(1) != 1 || s.levels.max(1) != 1 || is_depth(s.format) { return Err("target subresource or span"); }
    let repage = crate::mem::repage_seq();
    with(|im| {
        let target = im.target(s).map_err(|_| "target lookup")?;
        let img = im.map.get(&target.key).ok_or("target key missing")?;
        if target.image != img.image || s.format != img.key.format || target.format != img.key.format || img.key.layers != 1 || img.key.levels != 1 || img.key.ty3d || img.key.cube { return Err("target selected uncalibrated alias"); }
        let id = img.mem.export_id().ok_or("target export id")?;
        let span = guest_span.max(img.span).max(crate::mem::PAGE);
        if crate::mem::repaged_since(target.key.base, target.key.base.checked_add(span).ok_or("target span overflow")?, repage) { return Err("target remapped during preparation"); }
        Ok(PreparedNativeColourTarget { key: target.key, image: img.image, id, span, repage })
    })
}

/// Acquire the same cache identity as the prepared attachment, after the caller
/// has completed translated recording and while no external image lease is live.
/// The caller holds the route and guest mapping exclusion while this access
/// runs. The exact prepared token is rechecked after every reacquisition.
#[cfg(target_os = "linux")]
fn native_colour_verify_guard(target: PreparedNativeColourTarget) -> Result<parking_lot::MutexGuard<'static, Option<Images>>, String> {
    let guard = IMAGES.try_lock().ok_or("image cache busy")?;
    native_colour_validate_locked(target, &guard)?;
    Ok(guard)
}

#[cfg(target_os = "linux")]
fn native_colour_validate_locked(target: PreparedNativeColourTarget, guard: &Option<Images>) -> Result<(), String> {
    use hal::Backend;
    use std::sync::atomic::Ordering;
    let c = super::vk::try_ctx().ok_or("no Vulkan context")?;
    if !c.image_export || c.compute.is_some() || super::exec::DEVICE_LOST.load(Ordering::Acquire) || super::vk::image_export::active() {
        return Err("native colour verification disabled, busy or device lost".into());
    }
    let point = super::exec::next_seq().saturating_sub(1);
    if super::exec::completed_seq() < point { return Err("translated batch not complete".into()); }
    let im = guard.as_ref().ok_or("cache uninitialized")?;
    if super::vk::image_export::active() || super::exec::next_seq().saturating_sub(1) != point
        || im.inflight.iter().any(|&(_, fence, _, _)| !hal::fence_status(fence).unwrap_or(false)) {
        return Err("native colour verification has pending work".into());
    }
    let img = im.map.get(&target.key).ok_or("prepared colour target missing")?;
    let key = img.key;
    if img.image != target.image || img.mem.export_id() != Some(target.id) || !img.gpu_written || img.overwritten || img.source.is_some()
        || key.format != hal::Format::R16G16B16A16_SFLOAT || key.levels != 1 || key.layers != 1 || key.ty3d || key.cube
        || im.meta_now.get(&key).map(|&(meta, _)| meta) != Some(0)
        || im.refreshing.contains_key(&key) || im.pending_clears.contains_key(&key) {
        return Err("prepared colour target ownership, layout or backing changed".into());
    }
    native_colour_verify_complete(target, img.span)
}

#[cfg(target_os = "linux")]
fn native_colour_verify_complete(target: PreparedNativeColourTarget, span: u64) -> Result<(), String> {
    if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) { return Err("device lost during native colour verification".into()); }
    let end = target.key.base.checked_add(target.span.max(span)).ok_or("target span overflow")?;
    if crate::mem::repaged_since(target.key.base, end, target.repage) { return Err("prepared colour target remapped".into()); }
    Ok(())
}

/// One typed access to the exact prepared image, under both guest mapping
/// exclusion and the image-cache lock. No native external lease is live.
#[cfg(target_os = "linux")]
pub struct NativeColourAccess<'a> {
    target: PreparedNativeColourTarget,
    images: &'a mut Images,
    // The shared readback lock was acquired and pending uploads were
    // flushed before the verifier callback.
    readback: &'a mut Option<(hal::Buffer, hal::Memory, usize, u64)>,
}

#[cfg(target_os = "linux")]
impl NativeColourAccess<'_> {
    pub fn snapshot(&mut self) -> Result<Vec<u8>, String> {
        let target = self.target;
        let im = &mut *self.images;
        native_colour_verify_complete(target, im.map[&target.key].span)?;
        let span = im.map[&target.key].span;
        let key = target.key;
        let bytes = im.read_back_slice_locked(target.image, key.format, hal::Aspects::COLOR, key.width, key.height, 0, 0, 1, 1, self.readback, false)?;
        native_colour_verify_complete(target, span)?;
        Ok(bytes)
    }

    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
        let target = self.target;
        let im = &mut *self.images;
        native_colour_verify_complete(target, im.map[&target.key].span)?;
        let span = im.map[&target.key].span;
        let key = target.key;
        let size = u64::from(key.width).checked_mul(u64::from(key.height)).and_then(|pixels| pixels.checked_mul(8)).ok_or("target snapshot size overflow")?;
        if bytes.len() as u64 != size { return Err("target snapshot size mismatch".into()); }
        let (buffer, memory, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_SRC)?;
        unsafe { std::slice::from_raw_parts_mut(ptr, bytes.len()).copy_from_slice(bytes); }
        im.one_shot_after_flush(None, |cmd| {
            let before = hal::MemoryBarrier::new(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE | hal::Access::HOST_WRITE, hal::Access::TRANSFER_READ | hal::Access::TRANSFER_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL | hal::Stages::HOST, hal::Stages::TRANSFER, &[before], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(hal::Extent3D { width: key.width, height: key.height, depth: 1 });
            hal::Cmd::raw(cmd).copy_buffer_to_image(buffer, target.image, hal::Layout::General, &[region]);
            let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
        });
        hal::free_buffer(buffer, memory);
        native_colour_verify_complete(target, span)
    }

    pub fn fill(&mut self, colour: [f32; 4]) -> Result<(), String> {
        let target = self.target;
        let im = &mut *self.images;
        native_colour_verify_complete(target, im.map[&target.key].span)?;
        let span = im.map[&target.key].span;
        let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
        im.one_shot_after_flush(None, |cmd| {
            let before = hal::MemoryBarrier::new(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
            hal::Cmd::raw(cmd).clear_color_image(target.image, hal::Layout::General, hal::ClearColor::Float(colour), &[range]);
            let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
        });
        native_colour_verify_complete(target, span)
    }
}

/// Wait for both locks without waiting for the cache while holding the mapping
/// table (ordinary image upload may query that table under the cache lock).
/// Every acquired pair revalidates the exact image and repage sequence.
#[cfg(target_os = "linux")]
pub fn native_colour_transaction<T>(target: PreparedNativeColourTarget, deadline: std::time::Instant, operation: impl FnOnce(&mut NativeColourAccess<'_>) -> Result<T, String>) -> Result<T, String> {
    use std::time::Instant;
    loop {
        if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
            return Err("device lost during native colour verification".into());
        }
        native_colour_prepare_uploads(deadline)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        let mapping = crate::mem::mapping_read_for(remaining).ok_or("guest mappings busy")?;
        if let Some(mut cache) = IMAGES.try_lock() {
            match native_colour_validate_locked(target, &cache) {
                Ok(()) => {
                    let busy = if let Some(mut readback) = READBACK.try_lock() {
                        match try_flush_uploads() {
                            Ok(()) => {
                                // A deferred upload of some other image may
                                // start later, but the exact target cannot be
                                // replaced or acquire a new cache upload under
                                // the held IMAGES and mapping guards.
                                match native_colour_validate_locked(target, &cache) {
                                    Ok(()) => {
                                        // Allocate or grow the typed readback buffer before any
                                        // callback mutation. Subsequent snapshots reuse it.
                                        let key = target.key;
                                        let size = u64::from(key.width).checked_mul(u64::from(key.height))
                                            .and_then(|pixels| pixels.checked_mul(8)).ok_or("target snapshot size overflow")?;
                                        readback_locked(&mut readback, size)?;
                                        return operation(&mut NativeColourAccess { target, images: cache.as_mut().unwrap(), readback: &mut readback });
                                    }
                                    Err(e) if matches!(e.as_str(), "translated batch not complete" | "native colour verification has pending work") => e,
                                    Err(e) => return Err(e),
                                }
                            }
                            Err(reason) => reason.into(),
                        }
                    } else { "image readback busy".into() };
                    drop(cache);
                    drop(mapping);
                    if Instant::now() >= deadline { return Err(busy); }
                    std::thread::sleep(std::time::Duration::from_micros(100));
                    continue;
                }
                Err(e) if matches!(e.as_str(), "translated batch not complete" | "native colour verification has pending work") && Instant::now() < deadline => {
                    drop(cache);
                    drop(mapping);
                    std::thread::sleep(std::time::Duration::from_micros(100));
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        drop(mapping);
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() { return Err("image cache busy".into()); }
        // Wait for the contending holder without holding any mapping lock.
        drop(IMAGES.try_lock_for(remaining).ok_or("image cache busy")?);
    }
}

/// Read the full prepared RGBA16F target as tightly packed Vulkan texel bytes.
/// Call with route and mapping exclusion and no outstanding translated work.
#[cfg(target_os = "linux")]
pub fn native_colour_snapshot(target: PreparedNativeColourTarget) -> Result<Vec<u8>, String> {
    let mut guard = native_colour_verify_guard(target)?;
    let mut readback = READBACK.try_lock().ok_or("image readback busy")?;
    try_flush_uploads()?;
    native_colour_validate_locked(target, &guard)?;
    NativeColourAccess { target, images: guard.as_mut().unwrap(), readback: &mut readback }.snapshot()
}

/// Restore a full tightly packed snapshot of the same prepared RGBA16F target.
#[cfg(target_os = "linux")]
pub fn native_colour_restore(target: PreparedNativeColourTarget, bytes: &[u8]) -> Result<(), String> {
    let mut guard = native_colour_verify_guard(target)?;
    let mut readback = READBACK.try_lock().ok_or("image readback busy")?;
    try_flush_uploads()?;
    native_colour_validate_locked(target, &guard)?;
    NativeColourAccess { target, images: guard.as_mut().unwrap(), readback: &mut readback }.restore(bytes)
}

/// Fill the full prepared RGBA16F attachment under caller mapping exclusion.
#[cfg(target_os = "linux")]
pub fn native_colour_fill(target: PreparedNativeColourTarget, colour: [f32; 4]) -> Result<(), String> {
    let mut guard = native_colour_verify_guard(target)?;
    let mut readback = READBACK.try_lock().ok_or("image readback busy")?;
    try_flush_uploads()?;
    native_colour_validate_locked(target, &guard)?;
    NativeColourAccess { target, images: guard.as_mut().unwrap(), readback: &mut readback }.fill(colour)
}

/// The exact current colour layout before any verifier mutation or certificate lookup.
/// This intentionally uses the same backing validation as the actual native export.
#[cfg(target_os = "linux")]
pub fn native_colour_layout(target: PreparedNativeColourTarget) -> Result<super::vk::image_export::ColourLayout, String> {
    let guard = native_colour_verify_guard(target)?;
    let im = guard.as_ref().unwrap();
    let img = &im.map[&target.key];
    let backing = native_colour_backing(super::vk::ctx(), im, img)?;
    native_colour_verify_complete(target, img.span)?;
    Ok(backing.colour_layout)
}

#[cfg(target_os = "linux")]
fn native_colour_backing(c: &super::vk::Ctx, im: &Images, img: &Image) -> Result<super::vk::image_export::Backing, &'static str> {
    use hal::Backend;
    let key = img.key;
    if img.mem.export_handle() != ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD {
        return super::vk::image_export::backing(c, img.image, img.mem).ok_or("target backing export");
    }
    let gfx11 = c.gfx11_image_export && (key.width, key.height) == (1280, 720) && img.write_gen != 0 && img.mip_gens == [img.write_gen];
    let gfx12 = c.sampled_export_gfx12 && super::vk::image_export::gfx12_optimal_colour_enabled() && (key.width, key.height) == (1920, 540);
    if !(gfx11 || gfx12) || key.format != hal::Format::R16G16B16A16_SFLOAT || key.layers != 1 || key.levels != 1
        || key.ty3d || key.cube || img.source.is_some() || !img.gpu_written || img.overwritten
        || !img.gpu_parts.is_empty() || !img.part_gens.is_empty() || img.block_gen != 0
        || im.meta_now.get(&key).map(|&(meta, _)| meta) != Some(0) { return Err("target optimal ownership or class"); }
    let view_desc = hal::ViewDesc {
        format: key.format, dim: hal::ViewDim::D2, swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
        range: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 },
        usage: hal::ViewUsage::Sampled, min_lod: 0.0,
    };
    let view = hal::B::create_view(img.image, &view_desc).map_err(|_| "target optimal sampled view")?;
    let descriptor = super::vk::image_export::sampled_descriptor(c, view);
    hal::B::destroy_view(view);
    super::vk::image_export::optimal_colour_backing(c, img.mem, &descriptor.ok_or("target optimal descriptor")?).ok_or("target optimal backing export")
}

#[cfg(target_os = "linux")]
enum NativeColourTargets<'a> {
    Base(&'a [(u64, u64)]),
    Exact(&'a [PreparedNativeColourTarget]),
    /// Compute has no colour or depth attachment.
    Compute,
}

#[cfg(target_os = "linux")]
impl NativeColourTargets<'_> {
    fn len(&self) -> usize {
        match self { Self::Base(targets) => targets.len(), Self::Exact(targets) => targets.len(), Self::Compute => 0 }
    }
    fn is_empty(&self) -> bool { self.len() == 0 }
    fn get(&self, index: usize) -> (u64, u64, Option<PreparedNativeColourTarget>) {
        match self {
            Self::Base(targets) => (targets[index].0, targets[index].1, None),
            Self::Exact(targets) => (targets[index].key.base, targets[index].span, Some(targets[index])),
            Self::Compute => unreachable!("compute has no attachments"),
        }
    }
}

/// A color attachment in a guarded native draw with zero or more color targets.
#[cfg(target_os = "linux")]
pub struct NativeColourExport {
    pub backing: super::vk::image_export::Backing,
    pub vk_format: ash::vk::Format,
    pub extent: [u32; 3],
    pub mips: u32,
    pub layers: u32,
    pub generation: u64,
    key: ImageKey,
    span: u64,
}

#[cfg(target_os = "linux")]
pub struct DrawTargetsData {
    pub colors: Vec<NativeColourExport>,
    pub ready: (std::os::fd::OwnedFd, u64),
    pub sampled_backings: Vec<super::vk::image_export::SampledBacking>,
    pub sampled_views: Vec<NativeSampledView>,
    pub storage_backings: Vec<super::vk::image_export::SampledBacking>,
    pub storage_views: Vec<NativeSampledView>,
    pub depth: Option<NativeDepthExport>,
    storage: Vec<SampledLease>,
    sampled: Vec<SampledLease>,
    depth_lease: Option<DepthLease>,
    pending_release: Option<super::vk::image_export::PendingRelease>,
    ranges: Vec<super::vk::image_export::ExternalRange>,
    cache: parking_lot::MutexGuard<'static, Option<Images>>,
    repage: u64,
    finished: bool,
}

/// All attachments and shader image views are released in one transaction.
/// The image-cache guard is retained through the whole handback.
#[cfg(target_os = "linux")]
pub struct DrawTargetsExport {
    data: Option<DrawTargetsData>,
}

#[cfg(target_os = "linux")]
impl std::ops::Deref for DrawTargetsExport {
    type Target = DrawTargetsData;
    fn deref(&self) -> &Self::Target { self.data.as_ref().unwrap() }
}

#[cfg(target_os = "linux")]
impl Drop for DrawTargetsExport {
    fn drop(&mut self) {
        if let Some(data) = &self.data {
            if !data.finished {
                crate::error!("image export: abandoned or failed native attachment group handoff");
                super::exec::lose_device();
            }
            super::vk::image_export::set_active(false);
        }
    }
}

/// A native draw image handoff (one colour target and any read-only sampled views). The image cache remains locked until it is returned,
/// so pressure, refresh and replacement cannot orphan the backing during native work.
#[cfg(target_os = "linux")]
pub struct Export {
    pub backing: super::vk::image_export::Backing,
    pub vk_format: ash::vk::Format,
    pub extent: [u32; 3],
    pub mips: u32,
    pub layers: u32,
    pub generation: u64,
    pub ready: (std::os::fd::OwnedFd, u64),
    pub sampled_backings: Vec<super::vk::image_export::SampledBacking>,
    pub sampled_views: Vec<NativeSampledView>,
    pub storage_backings: Vec<super::vk::image_export::SampledBacking>,
    pub storage_views: Vec<NativeSampledView>,
    storage: Vec<SampledLease>,
    pub depth: Option<NativeDepthExport>,
    depth_lease: Option<DepthLease>,
    sampled: Vec<SampledLease>,
    dcc_meta: Option<u64>,
    pending_release: Option<super::vk::image_export::PendingRelease>,
    ranges: Vec<super::vk::image_export::ExternalRange>,
    cache: parking_lot::MutexGuard<'static, Option<Images>>,
    key: ImageKey,
    span: u64,
    repage: u64,
    finished: bool,
}

#[cfg(target_os = "linux")]
impl Drop for Export {
    fn drop(&mut self) {
        if !self.finished {
            // Ownership was released to the native driver. An abandoned or failed handoff
            // cannot make the image available to translated draws again.
            crate::error!("image export: abandoned or failed native handoff at {:#x}", self.key.base);
            super::exec::lose_device();
        }
        super::vk::image_export::set_active(false);
    }
}

/// Perform the ordinary target bookkeeping before the caller seals translated work.
/// Bypass the target TLS memo: the previous draw may have rebound this metadata to
/// another surface. The post-submit lease checks the exact binding again.
#[cfg(target_os = "linux")]
pub fn prepare_native_dcc_target(s: &Surface) -> Result<Target, String> {
    with(|im| im.target(s))
}

/// Find and lease an unambiguous, GPU-owned, single-layer colour image at the guest address.
///
/// # Safety
/// The routing owner must seal/submit all earlier Vulkan work and exclude new translated
/// recording, submission and presentation reads until the lease is returned on this same thread. Cache changes
/// are excluded here by the guard. The caller must also exclude remapping the target's guest
/// range, especially when its complete byte span has not been learned from a T#. Do not call
/// the image cache recursively while holding this lease. No async compute queue is supported
/// yet. Do not acquire the guest mapping lock or wait for a thread which may hold it during
/// the lease (mapping observers can take the image cache). Guest cache images rest in GENERAL
/// after uploads and attachment work. The returned syncobj is signalled by the release barrier.
#[cfg(target_os = "linux")]
pub unsafe fn export(guest_va: u64) -> Option<Export> {
    unsafe { export_with_span(guest_va, 0) }
}

/// As `export`, with the complete guest surface span from the routing owner's descriptor.
/// Supplying the span allows detection of partial remaps when the cache has not seen a T#.
///
/// # Safety
/// The same routing exclusion as `export` is required. `guest_span` must describe the guest
/// surface's actual byte range, including its tiling padding, not the host allocation size.
#[cfg(target_os = "linux")]
pub unsafe fn export_with_span(guest_va: u64, guest_span: u64) -> Option<Export> {
    unsafe { export_draw(guest_va, guest_span, &[]) }
}

/// Lease the colour target and every previously prepared sampled view atomically. Nothing is
/// released externally until all requested views and backing identities have been checked.
/// Duplicate sampled allocations transfer ownership once. Target feedback is refused.
///
/// # Safety
/// The same routing exclusion as `export` is required for *all* image ranges. The caller
/// must seal and drain earlier work after preparing the sampled views, and retain all native
/// imports until the handback completes. Keep the lease on this thread.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample]) -> Option<Export> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], None, None).ok() }
}

/// Report the first failed lease admission check.
/// # Safety
/// The same routing and lifetime requirements as `export_draw` apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_why(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample]) -> Result<Export, &'static str> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], None, None) }
}

/// As export_draw, with an optional single-layer depth/stencil target sharing the transaction.
///
/// # Safety
/// The same routing exclusion as export_draw also covers the depth/stencil guest ranges.
/// The native side must validate the exported BO's plain depth layout and both plane offsets.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_depth(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], depth_request: Option<NativeDepthRequest>) -> Option<Export> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], depth_request, None).ok() }
}

/// Report the first failed lease admission check.
/// # Safety
/// The same routing and lifetime requirements as `export_draw_with_depth` apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_depth_why(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], depth_request: Option<NativeDepthRequest>) -> Result<Export, &'static str> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], depth_request, None) }
}

/// Like export_draw, but the caller has sealed all earlier work and proven its final
/// batch point was submitted to the main Vulkan queue. The returned ready point may
/// still be unsignalled. The native submission must wait on it before accessing images.
///
/// # Safety
/// The same routing exclusion as export_draw is required, including presentation. No
/// new Vulkan recording or submission may start until cancel/native_wrote completes.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_queued(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], submitted_point: u64) -> Option<Export> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], None, Some(submitted_point)).ok() }
}

/// Report the first failed lease admission check.
/// # Safety
/// The same routing and lifetime requirements as `export_draw_queued` apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_queued_why(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], submitted_point: u64) -> Result<Export, &'static str> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], None, Some(submitted_point)) }
}

/// Queued release with optional depth/stencil sharing the same ownership transaction.
///
/// # Safety
/// Satisfy the routing and native layout contracts of both export_draw_queued and
/// export_draw_with_depth, including the full guest depth and stencil ranges.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_depth_queued(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], depth_request: Option<NativeDepthRequest>, submitted_point: u64) -> Option<Export> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], depth_request, Some(submitted_point)).ok() }
}

/// Report the first failed lease admission check.
/// # Safety
/// The same routing and lifetime requirements as `export_draw_with_depth_queued` apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_depth_queued_why(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], depth_request: Option<NativeDepthRequest>, submitted_point: u64) -> Result<Export, &'static str> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, &[], depth_request, Some(submitted_point)) }
}

/// As export_draw_with_depth, with the exact previously prepared writable arrays.
/// Their backing ownership is transferred with the other images, and the native
/// writer's mip generation is updated only after the acquire completes.
///
/// # Safety
/// Exclude translated access and remaps over all leased guest ranges. The native
/// program must use the actual storage descriptors with only proved address relocation.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_storage(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>) -> Option<Export> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, storage_requests, depth_request, None).ok() }
}

/// Report the first failed lease admission check.
/// # Safety
/// The same routing and lifetime requirements as `export_draw_with_storage` apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_storage_why(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>) -> Result<Export, &'static str> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, storage_requests, depth_request, None) }
}

/// The storage handoff using an already submitted main-queue batch point.
///
/// # Safety
/// Both export_draw_with_storage and export_draw_queued contracts apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_storage_queued(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, submitted_point: u64) -> Option<Export> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, storage_requests, depth_request, Some(submitted_point)).ok() }
}

/// Report the first failed lease admission check.
/// # Safety
/// The same routing and lifetime requirements as `export_draw_with_storage_queued` apply.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_with_storage_queued_why(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, submitted_point: u64) -> Result<Export, &'static str> {
    unsafe { export_draw_inner(guest_va, guest_span, samples, storage_requests, depth_request, Some(submitted_point)) }
}

#[cfg(target_os = "linux")]
unsafe fn export_draw_inner(guest_va: u64, guest_span: u64, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, queued: Option<u64>) -> Result<Export, &'static str> {
    let group = unsafe { export_draw_targets_inner(NativeColourTargets::Base(&[(guest_va, guest_span)]), samples, storage_requests, depth_request, queued, true, false)? };
    Ok(single_colour_export(group))
}

/// Exact-key counterpart of the existing guarded single-color handoff. The
/// returned legacy lease still supports explicit DCC admission.
/// # Safety
/// Same requirements as `export_draw`, for the prepared target and other ranges.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_exact_why(target: PreparedNativeColourTarget, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, queued: Option<u64>) -> Result<Export, &'static str> {
    let group = unsafe { export_draw_targets_inner(NativeColourTargets::Exact(&[target]), samples, storage_requests, depth_request, queued, true, false)? };
    Ok(single_colour_export(group))
}

#[cfg(target_os = "linux")]
fn single_colour_export(mut group: DrawTargetsExport) -> Export {
    let DrawTargetsData { mut colors, ready, sampled_backings, sampled_views, storage_backings, storage_views, depth, storage, sampled, depth_lease, pending_release, ranges, cache, repage, finished } = group.data.take().unwrap();
    let NativeColourExport { backing, vk_format, extent, mips, layers, generation, key, span } = colors.pop().unwrap();
    Export { backing, vk_format, extent, mips, layers, generation, ready, sampled_backings, sampled_views, storage_backings, storage_views, storage, depth, depth_lease, sampled, dcc_meta: None, pending_release, ranges, cache, key, span, repage, finished }
}

/// Lease all color and optional depth/stencil attachments plus the prepared images.
/// An empty color slice is valid only for a depth-only draw. Color order is the
/// caller's target-slot order; each target must have a complete guest span.
/// # Safety
/// The same routing, mapping exclusion and import lifetime requirements as
/// `export_draw_with_depth_queued` apply, for every attachment. This group path
/// initially supports only non-DCC color targets.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_targets_why(targets: &[(u64, u64)], samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, queued: Option<u64>) -> Result<DrawTargetsExport, &'static str> {
    unsafe { export_draw_targets_inner(NativeColourTargets::Base(targets), samples, storage_requests, depth_request, queued, false, false) }
}

/// Exact-key counterpart of `export_draw_targets_why`.
/// # Safety
/// Same routing and mapping requirements, including all prepared target ranges.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_targets_exact_why(targets: &[PreparedNativeColourTarget], samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, queued: Option<u64>) -> Result<DrawTargetsExport, &'static str> {
    unsafe { export_draw_targets_inner(NativeColourTargets::Exact(targets), samples, storage_requests, depth_request, queued, false, false) }
}

/// Grouped gfx11 draw including explicitly prepared DCC storage metadata.
/// # Safety
/// In addition to the normal attachment lease requirements, the caller must
/// hold mapping exclusion for every storage request's full data and metadata
/// ranges and ensure earlier metadata writes are idle.
#[cfg(target_os = "linux")]
pub unsafe fn export_draw_targets_dcc_storage_why(targets: &[(u64, u64)], samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, queued: Option<u64>) -> Result<DrawTargetsExport, &'static str> {
    if !super::vk::try_ctx().is_some_and(|c| c.gfx11_image_export && !c.sampled_export_gfx12) { return Err("DCC graphics storage class"); }
    unsafe { export_draw_targets_inner(NativeColourTargets::Base(targets), samples, storage_requests, depth_request, queued, false, true) }
}

/// Lease the exact read-only sampled and writable storage images of one
/// compute dispatch. Uses the same view, ownership, overlap and handback
/// checks as a graphics draw, but has no render attachment.
/// # Safety
/// The caller has drained translated work and holds the recording, guest
/// mapping and presentation exclusions for all resources until native completion
/// or cancellation. Raw buffer accesses must pass native_buffers_alias_images
/// in addition to the image ranges validated here. No DCC storage is admitted.
#[cfg(target_os = "linux")]
pub unsafe fn export_compute_images_why(samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage]) -> Result<DrawTargetsExport, &'static str> {
    unsafe { export_draw_targets_inner(NativeColourTargets::Compute, samples, storage_requests, None, None, false) }
}

#[cfg(target_os = "linux")]
unsafe fn export_draw_targets_inner(targets: NativeColourTargets<'_>, samples: &[PreparedNativeSample], storage_requests: &[PreparedNativeStorage], depth_request: Option<NativeDepthRequest>, queued: Option<u64>, legacy: bool, allow_dcc_storage: bool) -> Result<DrawTargetsExport, &'static str> {
    use std::sync::atomic::Ordering;
    use hal::Backend;
    let c = super::vk::try_ctx().ok_or("no Vulkan context")?;
    if !c.image_export || c.compute.is_some() || super::exec::DEVICE_LOST.load(Ordering::Relaxed) || super::vk::image_export::active() {
        return Err("target export disabled, busy or device lost");
    }
    let point = super::exec::next_seq().saturating_sub(1);
    match queued {
        Some(submitted) if submitted == point && super::exec::queued_image_handoff_ready(point) => {},
        None if super::exec::completed_seq() >= point => {},
        _ => return Err("translated batch not sealed or complete"),
    }
    let repage = crate::mem::repage_seq();
    let cache = IMAGES.try_lock().ok_or("image cache busy")?;
    let im = cache.as_ref().ok_or("cache uninitialized")?;
    if matches!(&targets, NativeColourTargets::Compute) {
        if depth_request.is_some() || queued.is_some() || (samples.is_empty() && storage_requests.is_empty())
            || (!samples.is_empty() && c.sampled_export_size == 0) || (!storage_requests.is_empty() && c.storage_export_size == 0) {
            return Err("invalid compute image request");
        }
    } else if targets.len() > 8 || (targets.is_empty() && depth_request.is_none()) { return Err("invalid attachment count"); }
    // Image-cache uploads outside batch completion must also be finished.
    if im.inflight.iter().any(|&(_, fence, _, _)| !hal::fence_status(fence).unwrap_or(false)) || super::exec::next_seq().saturating_sub(1) != point || super::exec::DEVICE_LOST.load(Ordering::Relaxed) {
        return Err("image uploads pending or batch changed");
    }
    let mut colors: Vec<NativeColourExport> = Vec::with_capacity(targets.len());
    let mut ranges = Vec::new();
    for index in 0..targets.len() {
        let (guest_va, guest_span, exact) = targets.get(index);
        let key = if let Some(target) = exact {
            target.key
        } else {
            let keys = im.by_base.get(&guest_va).ok_or("target base missing")?;
            if keys.len() != 1 { return Err("target base ambiguous"); }
            keys[0]
        };
        if key.layers != 1 || key.levels != 1 || is_depth(key.format) || im.refreshing.contains_key(&key) || im.pending_clears.contains_key(&key) {
            return Err("target layer/mip or pending refresh/clear");
        }
        let img = im.map.get(&key).ok_or("target key missing")?;
        if !img.gpu_written || img.overwritten || img.mem.export_id().is_none() { return Err("target ownership or export id"); }
        if let Some(target) = exact {
            if im.by_base.get(&key.base).is_some_and(|keys| keys.iter().any(|sibling| *sibling != key && (im.refreshing.contains_key(sibling) || im.pending_clears.contains_key(sibling)))) { return Err("target sibling pending refresh/clear"); }
            if img.image != target.image || img.mem.export_id() != Some(target.id)
                || crate::mem::repaged_since(key.base, key.base.checked_add(target.span.max(img.span)).ok_or("target span overflow")?, target.repage) { return Err("prepared target backing or mapping changed"); }
        }
        if !legacy && (guest_span == 0 || im.meta_now.get(&key).is_some_and(|&(meta, _)| meta != 0)) { return Err("target span missing or DCC group target"); }
        let backing = native_colour_backing(c, im, img)?;
        // The legacy export may know only the first page. Group callers supply
        // every complete guest span before releasing any attachment.
        let span = img.span.max(guest_span).max(crate::mem::PAGE);
        if crate::mem::repaged_since(key.base, key.base.checked_add(span).ok_or("target span overflow")?, repage) { return Err("target remapped"); }
        if colors.iter().any(|other| native_overlap(key.base, span, other.key.base, other.span) || other.backing.id == backing.id)
            || ranges.iter().any(|r: &super::vk::image_export::ExternalRange| r.image == img.image) { return Err("color attachments overlap"); }
        img.used.stamp(super::FRAMES.load(Ordering::Relaxed));
        ranges.push(super::vk::image_export::ExternalRange::colour(img.image, key.levels, key.layers));
        colors.push(NativeColourExport { generation: backing.id, backing, vk_format: hal::vulkan::format(key.format), extent: [key.width, key.height, 1], mips: key.levels, layers: key.layers, key, span });
    }
    let mut older_overlap_count = 0;
    let mut older_overlap = None;
    let mut sampled_backings = Vec::new();
    let mut sampled_views = Vec::new();
    let mut sampled = Vec::new();
    let mut ids = HashMap::default();
    for sample in samples {
        let tex = im.map.get(&sample.key).ok_or("sample missing after prepare")?;
        let sample_span = tex.span.max(sample.span);
        let stencil = sample.depth.map(|d| (d.stencil_base, d.stencil_span));
        let overlaps = |base, span| native_overlap(sample.key.base, sample_span, base, span)
            || stencil.is_some_and(|(b, n)| native_overlap(b, n, base, span));
        if let Some(depth) = sample.depth {
            if !(c.gfx11_image_export || c.sampled_export_gfx12 && tex.key.width == 2560 && tex.key.height == 1440) || native_sample_depth_planes(im, tex, sample.span).ok_or("sample depth planes")? != depth
                || crate::mem::repaged_since(depth.stencil_base, depth.stencil_base.checked_add(depth.stencil_span).ok_or("sample stencil overflow")?, sample.repage) { return Err("sample depth plane mismatch or remap"); }
        }
        if tex.mem.export_id() != Some(sample.id) { return Err("sample changed backing"); }
        if colors.iter().any(|target| sample.id == target.backing.id) { return Err("sample target backing feedback"); }
        let requested = ImageKey { format: sample.view_key.0, ..sample.key };
        let uint_unorm_alias = c.gfx11_image_export && title_uint_unorm_alias(requested, sample.key);
        native_sample_current_why(tex, uint_unorm_alias)?;
        if im.refreshing.contains_key(&sample.key) { return Err("sample refreshing"); }
        if im.pending_clears.contains_key(&sample.key) { return Err("sample pending clear"); }
        if tex.views.get(&sample.view_key) != Some(&sample.view) { return Err("sample view changed"); }
        if dropped(&sample.key) != 0 { return Err("sample dropped"); }
        if colors.iter().any(|target| overlaps(target.key.base, target.span)) { return Err("sample target guest overlap"); }
        if let Some(other) = im.map.values().find(|i| i.key != sample.key && i.gpu_written && overlaps(i.key.base, i.span.max(i.bytes))) {
            // Storage generations do not order attachment writes. Refuse if either
            // allocation has ever been bound as an attachment, or if the preceding
            // batch has unfinished work. The held cache guard excludes live leases.
            if super::exec::completed_seq() < point { return Err("sample overlap has uncompleted batch"); }
            if sample.depth.is_some() || sample.source.is_some() || !native_storage_generation(tex)
                || im.lookup(&requested, false).map(|(key, _)| key) != Some(sample.key)
                || im.map.values().any(|i| i.key != sample.key && overlaps(i.key.base, i.span.max(i.bytes))
                    && (im.refreshing.contains_key(&i.key) || im.pending_clears.contains_key(&i.key)
                        || i.gpu_written && !native_overlap_ordered(tex, i))) {
                static REFUSALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if REFUSALS.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::info!("image export: sample overlap refused: sample {:?} span {:#x} generation {} unsequenced {}; other {:?} span {:#x} generation {} unsequenced {}", sample.key, sample_span, tex.write_gen, tex.unsequenced_write, other.key, other.span.max(other.bytes), other.write_gen, other.unsequenced_write);
                }
                return Err("sample overlaps another GPU owned image");
            }
            older_overlap_count += 1;
            if older_overlap.is_none() {
                older_overlap = Some((sample.key, tex.write_gen, other.key, other.write_gen));
            }
        }
        if crate::mem::repaged_since(sample.key.base, sample.key.base.saturating_add(sample_span), sample.repage) { return Err("sample remapped"); }
        match sample.source {
            Some((region, generation)) if super::track::protected() && tex.source == Some(region) && tex.native_source_gen == sample.source && super::track::settled_gen(region) == Some(generation) => {},
            None if tex.gpu_written && tex.source.is_none() => {},
            _ => return Err("sample source changed"),
        }
        let desc = super::vk::image_export::sampled_descriptor(c, sample.view).ok_or("sample descriptor")?;
        let (index, allocation_descriptor) = match ids.get(&sample.id) {
            Some((i, desc)) => (*i, Vec::<u8>::clone(desc)),
            None => {
                let backed = if native_sample_colour_current(tex) {
                    super::vk::image_export::sampled_colour_backing(c, tex.image, tex.mem, tex.key.width, tex.key.height).ok_or("sample colour backing")?
                } else { super::vk::image_export::sampled_backing(c, tex.mem).ok_or("sample opaque backing")? };
                let key = sample.key;
                let dim = if key.ty3d { hal::ViewDim::D3 } else if key.layers > 1 { hal::ViewDim::D2Array } else { hal::ViewDim::D2 };
                let layers = if key.ty3d { 1 } else { key.layers };
                let base = hal::ViewDesc {
                    format: key.format, dim, swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
                    range: hal::Subresources { aspects: if sample.depth.is_some() { hal::Aspects::DEPTH } else { hal::Aspects::COLOR }, base_level: 0, levels: key.levels, base_layer: 0, layers },
                    usage: hal::ViewUsage::Sampled, min_lod: 0.0,
                };
                let view = hal::B::create_view(tex.image, &base).ok().ok_or("sample allocation view")?;
                let base_desc = super::vk::image_export::sampled_descriptor(c, view);
                hal::B::destroy_view(view);
                let base_desc = base_desc.ok_or("sample allocation descriptor")?;
                if sample.depth.is_some() {
                    let depth_bytes = u64::from(key.width.div_ceil(128)) * u64::from(key.height.div_ceil(128)) * (64 << 10);
                    let stencil_bytes = u64::from(key.width.div_ceil(256)) * u64::from(key.height.div_ceil(256)) * (64 << 10);
                    let address = depth_sample_descriptor_address(c, &base_desc).ok_or("sample allocation address")?;
                    let mode = if c.sampled_export_gfx12 { 3 } else { 24 };
                    if backed.size != depth_bytes.checked_add(stencil_bytes).ok_or("depth size overflow")? || address % backed.alignment != 0
                        || (c.sampled_export_gfx12 && (backed.alignment < 65536 || u32::from_le_bytes(base_desc[12..16].try_into().ok().ok_or("sample allocation mode")?) & 0xfff != 0x204))
                        || ((u32::from_le_bytes(base_desc[12..16].try_into().ok().ok_or("sample allocation mode")?) >> 20) & 31) != mode { return Err("sample depth layout"); }
                }
                let i = sampled_backings.len();
                ids.insert(sample.id, (i, base_desc.clone()));
                sampled_backings.push(backed);
                sampled.push(SampledLease { key, span: sample_span, repage: sample.repage, depth: sample.depth, storage_meta: None });
                ranges.push(if sample.depth.is_some() {
                    super::vk::image_export::ExternalRange { image: tex.image, levels: 1, layers: 1, aspects: ash::vk::ImageAspectFlags::DEPTH | ash::vk::ImageAspectFlags::STENCIL }
                } else { super::vk::image_export::ExternalRange::colour(tex.image, key.levels, layers) });
                (i, base_desc)
            }
        };
        if sample.depth.is_some() {
            let mode = |bytes: &[u8]| Some((u32::from_le_bytes(bytes.get(12..16)?.try_into().ok()?) >> 20) & 31);
            let expected_mode = if c.sampled_export_gfx12 { 3 } else { 24 };
            if depth_sample_descriptor_address(c, &desc).ok_or("sample descriptor address")? != depth_sample_descriptor_address(c, &allocation_descriptor).ok_or("sample allocation address")?
                || mode(&desc).ok_or("sample descriptor mode")? != expected_mode { return Err("sample depth mode or address mismatch"); }
        }
        if c.gfx11_image_export && (matches!(sample.key.format, hal::Format::R8_UNORM | hal::Format::R8G8_UNORM | hal::Format::BC5_UNORM_BLOCK)
            || matches!(sample.key.format, hal::Format::R16G16B16A16_SFLOAT | hal::Format::R8G8B8A8_SRGB | hal::Format::R32_UINT) && sampled_backings[index].modifier.is_none()) {
            let backing = &sampled_backings[index];
            let mode = |bytes: &[u8]| Some((u32::from_le_bytes(bytes.get(12..16)?.try_into().ok()?) >> 20) & 31);
            let address = super::vk::image_export::descriptor_address(&desc).ok_or("sample descriptor address")?;
            if address != super::vk::image_export::descriptor_address(&allocation_descriptor).ok_or("sample allocation address")? || address % backing.alignment != 0
                || mode(&desc).ok_or("sample descriptor mode")? != mode(&allocation_descriptor).ok_or("sample allocation mode")? { return Err("sample backing address or mode mismatch"); }
        }
        (|| -> Option<()> {
            if c.sampled_export_gfx12 && matches!(sample.key.format, hal::Format::R8_UNORM | hal::Format::R8G8_UNORM) {
                let backing = &sampled_backings[index];
                let format = if sample.key.format == hal::Format::R8_UNORM { 1 } else { 14 };
                let address = gfx12_title_sample_address(&desc, format, false)?;
                if address != gfx12_title_sample_address(&allocation_descriptor, format, false)? || address % backing.alignment != 0 { return None; }
            }
            if uint_unorm_alias {
                let backing = &sampled_backings[index];
                let (sample_format, allocation_format, extent, layout, size) = match sample.key.format {
                    hal::Format::R8_UINT => (0xc0100000, 0xc0500000, 0x021bc3bf, 0x93b00204, 8_847_360),
                    hal::Format::R8G8_UINT => (0xc0e00000, 0xc1200000, 0x010dc1df, 0x91b0022c, 4_718_592),
                    _ => return None,
                };
                if im.lookup(&requested, false) != Some((sample.key, "alias"))
                    || backing.modifier.is_some() || backing.size != size || backing.alignment < 65536 { return None; }
                let words = |bytes: &[u8]| -> Option<[u32; 8]> {
                    super::vk::image_export::descriptor_address(bytes)?;
                    Some(std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap())))
                };
                let view = words(&desc)?;
                let allocation = words(&allocation_descriptor)?;
                if view[1] & !0xff != sample_format || allocation[1] & !0xff != allocation_format
                    || view[2..] != [extent, layout, 0, 0x00400000, 0, 0]
                    || view[2..] != allocation[2..]
                    || super::vk::image_export::descriptor_address(&desc)? != super::vk::image_export::descriptor_address(&allocation_descriptor)?
                    || super::vk::image_export::descriptor_address(&desc)? % backing.alignment != 0 { return None; }
            }
            if c.gfx11_image_export && sampled_backings[index].modifier.is_none() && !sample.key.ty3d
                && !tex.gpu_written && sample.source.is_some()
                && matches!((sample.key.format, sample.key.width, sample.key.height, sample.key.layers, sample.key.levels, sample.key.cube),
                    (hal::Format::R8G8B8A8_UNORM, 4, 4, 1, 1, false)
                        | (hal::Format::R8G8B8A8_SRGB, 128, 128, 1, 1, false)
                        | (hal::Format::R8G8B8A8_SRGB, 3840, 2160, 1, 1, false)) {
                let (format, extent_word, mode, size, alignment) = match (sample.key.format, sample.key.width, sample.key.height, sample.key.layers, sample.key.levels, sample.key.cube) {
                    (hal::Format::R8G8B8A8_UNORM, 4, 4, 1, 1, false) => (42, 0x0000c000, 22, 4096, 4096),
                    (hal::Format::R8G8B8A8_SRGB, 128, 128, 1, 1, false) => (66, 0x001fc01f, 27, 65536, 65536),
                    (hal::Format::R8G8B8A8_SRGB, 3840, 2160, 1, 1, false) => (66, 0x021bc3bf, 27, 33_423_360, 65536),
                    _ => return None,
                };
                let backing = &sampled_backings[index];
                let check = |bytes: &[u8]| {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let w1 = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
                    let w2 = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
                    let w3 = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
                    ((w1 >> 20) & 0x1ff == format && w1 >> 30 == 3 && w2 == extent_word && (w3 >> 20) & 31 == mode && w3 >> 28 == 9).then_some(address)
                };
                let address = check(&desc)?;
                if backing.size != size || backing.alignment < alignment || address % backing.alignment != 0 || address != check(&allocation_descriptor)? { return None; }
            }
            if c.gfx11_image_export && sample.key.format == hal::Format::R8G8B8A8_UNORM
                && (sample.key.width, sample.key.height, sample.key.layers, sample.key.levels, sample.key.ty3d, sample.key.cube) == (1024, 1024, 1, 11, false, false) {
                let backing = &sampled_backings[index];
                if tex.gpu_written || sample.source.is_none() || backing.modifier.is_some()
                    || sample.view_key.1 != hal::ViewDim::D2 || sample.view_key.2 != 0 || sample.view_key.3 != 11
                    || sample.view_key.4 != 0 || sample.view_key.5 != 1 { return None; }
                let class = |bytes: &[u8]| -> Option<u64> {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    title_rgba8_mip_words(&words).then_some(address)
                };
                let address = class(&desc)?;
                if backing.size != 5_636_096 || backing.alignment < 65536 || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            if c.gfx11_image_export && sample.key.format == hal::Format::R32_UINT && sampled_backings[index].modifier.is_none()
                && (sample.key.width, sample.key.height) != (1280, 720) {
                let backing = &sampled_backings[index];
                let class = |bytes: &[u8]| -> Option<u64> {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    (words[1] & !0xff == 0xc1400000 && words[2..] == [0x00164027, 0x93600204, 0, 0x00400000, 0, 0]).then_some(address)
                };
                let address = class(&desc)?;
                if backing.size != 61440 || backing.alignment < 4096 || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            if c.gfx11_image_export && matches!(sample.key.format, hal::Format::R32_UINT | hal::Format::B10G11R11_UFLOAT_PACK32)
                && (sample.key.width, sample.key.height) == (1280, 720) && sampled_backings[index].modifier.is_none() {
                let backing = &sampled_backings[index];
                let class = |bytes: &[u8]| -> Option<u64> {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    let (format, layout) = if sample.key.format == hal::Format::R32_UINT { (20, 0x93b00000) } else { (30, 0x91b00000) };
                    (words[1] & !0xff == 0xc0000000 | (format << 20)
                        && words[2] == 0x00b3c13f && words[3] & !0xfff == layout
                        && words[4..] == [0, 0x00400000, 0, 0]).then_some(address)
                };
                let address = class(&desc)?;
                let swizzle = if sample.key.format == hal::Format::R32_UINT { 0x204 } else { 0x3ac };
                if u32::from_le_bytes(desc[12..16].try_into().ok()?) & 0xfff != swizzle
                    || backing.size != 3_932_160 || backing.alignment < 65536 || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            if c.gfx11_image_export && sample.key.format == hal::Format::R16G16B16A16_SFLOAT
                && sample.key.width == 1280 && sample.key.height == 1440 && sampled_backings[index].modifier.is_none()
                && tex.gpu_written && tex.source.is_none() && tex.mip_gens.len() == 1 && tex.mip_gens[0] != 0 {
                let backing = &sampled_backings[index];
                let class = |bytes: &[u8]| -> Option<u64> {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    (words[1] & !0xff == 0xc3900000 && words[2..] == [0x0167c13f, 0x91b00fac, 0, 0x00400000, 0, 0]).then_some(address)
                };
                let address = class(&desc)?;
                if backing.size != 15_073_280 || backing.alignment < 65536 || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            // The captured five-layer sRGB allocation was proven only with the
            // full array view (the native shader selects layer 2 itself).
            if c.gfx11_image_export && sample.key.format == hal::Format::R16G16B16A16_SFLOAT
                && (sample.key.width, sample.key.height, sample.key.layers, sample.key.levels, sample.key.ty3d, sample.key.cube) == (1280, 720, 1, 4, false, false) {
                let backing = &sampled_backings[index];
                if !tex.gpu_written || sample.source.is_some() || backing.modifier.is_some()
                    || sample.view_key.1 != hal::ViewDim::D2 || sample.view_key.2 != 0 || sample.view_key.3 != 4
                    || sample.view_key.4 != 0 || sample.view_key.5 != 1 { return None; }
                let class = |bytes: &[u8]| -> Option<u64> {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    ((words[1] & !0xff) == 0xc3930000 && words[2..] == [0x00b3c13f, 0x91b30fac, 0, 0x00400000, 0, 0]).then_some(address)
                };
                let address = class(&desc)?;
                if backing.size != 10_682_368 || backing.alignment < 65536 || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            if c.gfx11_image_export && sample.key.format == hal::Format::R8G8B8A8_SRGB
                && sample.key.width == 4096 && sample.key.height == 4096 && sample.key.layers == 5 && sample.key.levels == 1 {
                if sample.view_key.1 != hal::ViewDim::D2Array || sample.view_key.2 != 0 || sample.view_key.3 != 1
                    || sample.view_key.4 != 0 || sample.view_key.5 != 5 { return None; }
                let backing = &sampled_backings[index];
                let class = |bytes: &[u8]| -> Option<u64> {
                    let address = super::vk::image_export::descriptor_address(bytes)?;
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    (words[1] & !0xff == 0xc4200000 && words[2..] == [0x03ffc3ff, 0xd1b00fac, 4, 0x00400000, 0, 0]).then_some(address)
                };
                let address = class(&desc)?;
                if backing.modifier.is_some() || backing.size != 335_544_320 || backing.alignment < 65536
                    || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            if c.sampled_export_gfx12 && sample.key.format == hal::Format::R16G16B16A16_SFLOAT && sampled_backings[index].modifier.is_none()
                && tex.mem.export_handle() == ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD && tex.gpu_written && tex.source.is_none()
                && tex.mip_gens.len() == 1 && tex.mip_gens[0] != 0
                && matches!((sample.key.width, sample.key.height), (1280, 720) | (2560, 1440)) {
                let backing = &sampled_backings[index];
                let (extent, size) = if sample.key.width == 1280 { (0x00b3c13f, 7_864_320) } else { (0x0167c27f, 30_146_560) };
                let class = |bytes: &[u8]| -> Option<u64> {
                    if !matches!(bytes.len(), 32 | 64) || bytes[32..].iter().any(|&b| b != 0) { return None; }
                    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
                    if words[1] & !0xff != 0xc0720000 || words[2..] != [extent, 0x90300fac, 0, 0x00400000, 0x00248000, 0] { return None; }
                    let address = ((u64::from(words[1] & 0xff) << 32) | u64::from(words[0])) << 8;
                    (address != 0).then_some(address)
                };
                let address = class(&desc)?;
                if backing.size != size || backing.alignment < 65536 || address % backing.alignment != 0 || address != class(&allocation_descriptor)? { return None; }
            }
            Some(())
        })().ok_or("sample calibrated descriptor or backing layout")?;
        if let Some(modifier) = sampled_backings[index].modifier {
            let expected_mode = ((modifier >> 8) & 31) as u32;
            let mode = |bytes: &[u8]| Some((u32::from_le_bytes(bytes.get(12..16)?.try_into().ok()?) >> 20) & 31);
            let address_of = |bytes: &[u8]| if c.sampled_export_gfx12 {
                if modifier != 0 { return None; }
                gfx12_title_sample_address(bytes, 57, true)
            } else { super::vk::image_export::descriptor_address(bytes) };
            let address = address_of(&desc).ok_or("sample descriptor address")?;
            if address != address_of(&allocation_descriptor).ok_or("sample allocation address")?
                || address % sampled_backings[index].alignment != 0 || mode(&desc).ok_or("sample descriptor mode")? != expected_mode || mode(&allocation_descriptor).ok_or("sample allocation mode")? != expected_mode { return Err("sample modifier descriptor mismatch"); }
        }
        tex.used.stamp(super::FRAMES.load(Ordering::Relaxed));
        sampled_views.push(NativeSampledView { backing: index, descriptor: desc, allocation_descriptor });
    }
    let occupied = colors.iter().map(|target| (target.key.base, target.span))
        .chain(sampled.iter().map(|s| (s.key.base, s.span)))
        .chain(sampled.iter().filter_map(|s| s.depth.map(|d| (d.stencil_base, d.stencil_span))))
        .collect::<Vec<_>>();
    let StorageExports { backings: storage_backings, views: storage_views, leases: storage } = collect_native_storage(c, im, storage_requests, &occupied, &mut ranges, allow_dcc_storage).ok_or("storage admission")?;
    let (depth, depth_lease) = if let Some(mut request) = depth_request {
        if !c.gfx11_image_export { return Err("depth export disabled"); }
        let depth_key = im.by_base.get(&request.depth_base).ok_or("depth base missing")?.iter().copied().filter(|k| is_depth(k.format)).collect::<Vec<_>>();
        if depth_key.len() != 1 || request.depth_span == 0 { return Err("depth ambiguous or empty"); }
        let dk = depth_key[0];
        let img = im.map.get(&dk).ok_or("depth missing")?;
        if !img.gpu_written || img.overwritten || dk.layers != 1 || dk.levels != 1 || dk.ty3d
            || !matches!(dk.format, hal::Format::D16_UNORM | hal::Format::D32_SFLOAT | hal::Format::D32_SFLOAT_S8_UINT)
            || img.mem.export_handle() != ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
            || img.mem.offset != 0 || img.mem.slab().is_some()
            || im.refreshing.contains_key(&dk) || im.pending_clears.contains_key(&dk) { return Err("depth ownership or layout"); }
        request.depth_span = request.depth_span.max(img.span).max(im.planes.span(request.depth_base, dk, false).ok_or("depth plane missing")?);
        let stencil = has_stencil(dk.format);
        if stencil != (request.stencil_base != 0) || (stencil && (request.stencil_span == 0 || im.stencil_of.get(&request.stencil_base) != Some(&dk))) { return Err("stencil plane mismatch"); }
        if stencil { request.stencil_span = request.stencil_span.max(im.planes.span(request.stencil_base, dk, true).ok_or("stencil plane missing")?); }
        if crate::mem::repaged_since(request.depth_base, request.depth_base.checked_add(request.depth_span).ok_or("depth span overflow")?, repage)
            || (stencil && crate::mem::repaged_since(request.stencil_base, request.stencil_base.checked_add(request.stencil_span).ok_or("stencil span overflow")?, repage)) { return Err("depth or stencil remapped"); }
        let overlaps = |base, bytes| native_overlap(base, bytes, request.depth_base, request.depth_span)
            || (stencil && native_overlap(base, bytes, request.stencil_base, request.stencil_span));
        if (stencil && native_overlap(request.depth_base, request.depth_span, request.stencil_base, request.stencil_span))
            || colors.iter().any(|target| overlaps(target.key.base, target.span))
            || sampled.iter().chain(storage.iter()).any(|s| overlaps(s.key.base, s.span) || s.depth.is_some_and(|d| overlaps(d.stencil_base, d.stencil_span)))
            || ranges.iter().any(|r| r.image == img.image) { return Err("depth attachment overlap"); }
        let backed = super::vk::image_export::sampled_backing(c, img.mem).ok_or("depth backing export")?;
        let descriptor = |aspect| {
            let desc = hal::ViewDesc { format: dk.format, dim: hal::ViewDim::D2, swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A], range: hal::Subresources { aspects: aspect, base_level: 0, levels: 1, base_layer: 0, layers: 1 }, usage: hal::ViewUsage::Sampled, min_lod: 0.0 };
            let view = hal::B::create_view(img.image, &desc).ok()?;
            let bytes = super::vk::image_export::sampled_descriptor(c, view);
            hal::B::destroy_view(view);
            bytes
        };
        let depth_desc = descriptor(hal::Aspects::DEPTH).ok_or("depth descriptor")?;
        // create_opaque binds the dedicated image allocation at zero; the consumer
        // independently admits only the proven plain Z_X BO layout.
        let depth_addr = super::vk::image_export::descriptor_address(&depth_desc).ok_or("depth descriptor address")?;
        let z_x = |bytes: &[u8]| ((u32::from_le_bytes(bytes[12..16].try_into().unwrap()) >> 20) & 0x1f) == 24;
        if depth_addr % backed.alignment != 0 || !z_x(&depth_desc) { return Err("depth descriptor layout"); }
        // Gfx11 64 KiB Z_X block geometry. A plain exported depth image has precisely
        // these tiles and no room for HTILE. The imported BO metadata is checked again
        // by the consumer, which owns the native DB state.
        let tile_bytes = |width, height| u64::from(dk.width.div_ceil(width)) * u64::from(dk.height.div_ceil(height)) * (64 << 10);
        let depth_bytes = if dk.format == hal::Format::D16_UNORM { tile_bytes(256, 128) } else { tile_bytes(128, 128) };
        let stencil_bytes = if stencil { tile_bytes(256, 256) } else { 0 };
        if backed.size != depth_bytes.checked_add(stencil_bytes).ok_or("depth size overflow")? { return Err("depth backing size"); }
        let (stencil_desc, stencil_offset) = if stencil {
            let bytes = descriptor(hal::Aspects::STENCIL).ok_or("stencil descriptor")?;
            let offset = super::vk::image_export::descriptor_address(&bytes).ok_or("stencil descriptor address")?.checked_sub(depth_addr).ok_or("stencil offset underflow")?;
            if offset != depth_bytes || !z_x(&bytes) { return Err("stencil descriptor layout"); }
            (Some(bytes), Some(offset))
        } else { (None, None) };
        let aspects = ash::vk::ImageAspectFlags::DEPTH | if stencil { ash::vk::ImageAspectFlags::STENCIL } else { ash::vk::ImageAspectFlags::empty() };
        ranges.push(super::vk::image_export::ExternalRange { image: img.image, levels: 1, layers: 1, aspects });
        img.used.stamp(super::FRAMES.load(Ordering::Relaxed));
        (Some(NativeDepthExport { guest: request, backing: backed, vk_format: hal::vulkan::format(dk.format), extent: [dk.width, dk.height], depth_descriptor: depth_desc, stencil_descriptor: stencil_desc, stencil_offset }), Some(DepthLease { key: dk, request }))
    } else { (None, None) };
    // A newly created target or sampled image may have its initialization/upload
    // in the shared open cache command buffer, outside im.inflight. Submit it
    // ahead of the main-queue release while the routing/cache exclusion is held.
    if c.sampled_export_gfx12 && matches!(&targets, NativeColourTargets::Exact(_)) { try_flush_uploads()?; }
    else { flush_uploads(); }
    if super::exec::DEVICE_LOST.load(Ordering::Relaxed) { return Err("device lost or queued handoff no longer ready"); }
    if queued.is_some() && !super::exec::queued_image_handoff_ready(point) { return Err("device lost or queued handoff no longer ready"); }
    super::vk::image_export::set_active(true);
    let release = if queued.is_some() {
        let wait = if super::exec::completed_seq() < point { point } else { 0 };
        super::vk::image_export::release_many_queued(c, &ranges, wait).map(|(fd, pending)| (fd, Some(pending)))
    } else {
        super::vk::image_export::release_many(c, &ranges).map(|fd| (fd, None))
    };
    let (ready, pending_release) = match release {
        Ok((fd, pending)) => ((fd, 1), pending),
        Err(e) => {
            super::vk::image_export::set_active(false);
            crate::warn!("image export: release failed: {e}");
            return Err("image release failed");
        }
    };
    super::vk::image_export::note_export();
    if let Some((key, generation, other, other_generation)) = older_overlap {
        static ADMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let previous = ADMISSIONS.fetch_add(older_overlap_count, Ordering::Relaxed);
        let total = previous + older_overlap_count;
        if previous == 0 || total.ilog2() != previous.ilog2() {
            crate::info!("image export: sample beside an older overlap: total {total}, sample {key:?} generation {generation}, other {other:?} generation {other_generation}");
        }
    }
    Ok(DrawTargetsExport { data: Some(DrawTargetsData { colors, ready, sampled_backings, sampled_views, storage_backings, storage_views, storage, depth, depth_lease, sampled, pending_release, ranges, cache, repage, finished: false }) })
}

#[cfg(target_os = "linux")]
struct StorageExports {
    backings: Vec<super::vk::image_export::SampledBacking>,
    views: Vec<NativeSampledView>,
    leases: Vec<SampledLease>,
}

#[cfg(target_os = "linux")]
fn collect_native_storage(c: &super::vk::Ctx, im: &Images, storage_requests: &[PreparedNativeStorage], occupied: &[(u64, u64)], ranges: &mut Vec<super::vk::image_export::ExternalRange>, allow_dcc: bool) -> Option<StorageExports> {
    use std::sync::atomic::Ordering;
    let mut storage_backings = Vec::new();
    let mut storage_views = Vec::new();
    let mut storage: Vec<SampledLease> = Vec::new();
    let mut storage_ids: HashMap<u64, usize> = HashMap::default();
    for PreparedNativeStorage(request, dcc) in storage_requests {
        let tex = im.map.get(&request.key)?;
        let sample_span = tex.span.max(request.span);
        // Metadata has a separate guest range and must not alias any writable data plane.
        if let Some(meta) = dcc {
            if !allow_dcc || !native_storage_metadata_current(im, request.key, *meta, request.repage)
                || native_overlap(request.key.base, sample_span, meta.base, meta.span)
                || occupied.iter().any(|&(base, span)| native_overlap(base, span, meta.base, meta.span))
                || im.map.values().any(|i| i.gpu_written && native_overlap(i.key.base, i.span.max(i.bytes), meta.base, meta.span))
                || storage.iter().any(|s| s.key != request.key && (native_overlap(s.key.base, s.span, meta.base, meta.span)
                    || s.storage_meta.is_some_and(|m| native_overlap(m.base, m.span, meta.base, meta.span)))) { return None; }
        }
        if storage.iter().any(|s| s.key != request.key && s.storage_meta.is_some_and(|m| native_overlap(m.base, m.span, request.key.base, sample_span))) { return None; }
        if tex.mem.export_id() != Some(request.id) || !native_storage_current(c, tex)
            || im.refreshing.contains_key(&request.key) || im.pending_clears.contains_key(&request.key)
            || tex.views.get(&request.view_key) != Some(&request.view)
            || occupied.iter().any(|&(base, span)| native_overlap(request.key.base, sample_span, base, span))
            || storage.iter().any(|s| s.key != request.key && native_overlap(request.key.base, sample_span, s.key.base, s.span))
            || im.map.values().any(|i| i.key != request.key && i.gpu_written && native_overlap(i.key.base, i.span.max(i.bytes), request.key.base, sample_span))
            || crate::mem::repaged_since(request.key.base, request.key.base.saturating_add(sample_span), request.repage) {
            return None;
        }
        match request.source {
            Some((region, generation)) if !tex.gpu_written && super::track::protected() && tex.source == Some(region) && tex.native_source_gen == request.source && super::track::settled_gen(region) == Some(generation) => {},
            None if tex.gpu_written && tex.source.is_none() => {},
            _ => return None,
        }
        let descriptor = super::vk::image_export::storage_descriptor(c, request.view)?;
        // Whole, mip-zero storage view: the exact plain descriptor is also its allocation view.
        if c.sampled_export_gfx12 {
            let address = gfx12_rg32_storage_address(&descriptor)?;
            if tex.mem.export_alignment() < 65536 || address % tex.mem.export_alignment() != 0 || tex.mem.bytes() != 30_146_560 { return None; }
        } else if request.key.format == hal::Format::R16G16B16A16_SFLOAT {
            let address = super::vk::image_export::descriptor_address(&descriptor)?;
            let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(descriptor[i*4..i*4+4].try_into().unwrap()));
            if dcc.is_none() || (words[1] & !0xff) != 0xc3900000
                || words[2..] != [0x0167c27f, 0x91b00fac, 0, 0x00400000, 0, 0]
                || tex.mem.bytes() != 30_146_560 || tex.mem.export_alignment() < 65536 || address % tex.mem.export_alignment() != 0 { return None; }
        } else {
            super::vk::image_export::descriptor_address(&descriptor)?;
        }
        let index = if let Some(&i) = storage_ids.get(&request.id) {
            if storage[i].storage_meta != *dcc { return None; }
            i
        } else {
            if ranges.iter().any(|r| r.image == tex.image) { return None; }
            let i = storage_backings.len();
            storage_backings.push(super::vk::image_export::sampled_backing(c, tex.mem)?);
            storage_ids.insert(request.id, i);
            storage.push(SampledLease { key: request.key, span: sample_span, repage: request.repage, depth: None, storage_meta: *dcc });
            ranges.push(super::vk::image_export::ExternalRange::colour(tex.image, 1, request.key.layers));
            i
        };
        tex.used.stamp(super::FRAMES.load(Ordering::Relaxed));
        storage_views.push(NativeSampledView { backing: index, allocation_descriptor: descriptor.clone(), descriptor });
    }
    Some(StorageExports { backings: storage_backings, views: storage_views, leases: storage })
}

/// A compute-only handoff of writable storage images. No render attachment is needed.
#[cfg(target_os = "linux")]
pub struct ComputeExport {
    pub storage_backings: Vec<super::vk::image_export::SampledBacking>,
    pub storage_views: Vec<NativeSampledView>,
    pub ready: (std::os::fd::OwnedFd, u64),
    storage: Vec<SampledLease>,
    ranges: Vec<super::vk::image_export::ExternalRange>,
    cache: parking_lot::MutexGuard<'static, Option<Images>>,
    finished: bool,
}

#[cfg(target_os = "linux")]
impl Drop for ComputeExport {
    fn drop(&mut self) {
        if !self.finished {
            crate::error!("image export: abandoned or failed native compute handoff");
            super::exec::lose_device();
        }
        super::vk::image_export::set_active(false);
    }
}

/// Lease an entire storage-only compute dispatch, after translated work has drained.
/// # Safety
/// All export_draw routing exclusions apply, including guest mapping, recording and
/// presentation. Only storage resources prepared here may be accessed by native image
/// instructions. The caller retains the native imports through completion or cancellation.
#[cfg(target_os = "linux")]
pub unsafe fn export_compute_storage(requests: &[PreparedNativeStorage]) -> Option<ComputeExport> {
    unsafe { export_compute_storage_inner(requests, false) }
}

/// Lease a DCC storage dispatch. The native side writes the actual compressed host allocation.
/// # Safety
/// All export_compute_storage exclusions apply to every data and metadata range in guest_ranges,
/// including metadata writes/fast clears. Call only after the prior translated batch is drained
/// and the routing owner has proved all metadata writes idle. No detached route is permitted.
#[cfg(target_os = "linux")]
pub unsafe fn export_compute_storage_with_dcc(requests: &[PreparedNativeStorage]) -> Option<ComputeExport> {
    unsafe { export_compute_storage_inner(requests, true) }
}

#[cfg(target_os = "linux")]
unsafe fn export_compute_storage_inner(requests: &[PreparedNativeStorage], allow_dcc: bool) -> Option<ComputeExport> {
    use std::sync::atomic::Ordering;
    let c = super::vk::try_ctx()?;
    if requests.is_empty() || c.storage_export_size == 0 || c.compute.is_some()
        || super::exec::DEVICE_LOST.load(Ordering::Relaxed) || super::vk::image_export::active() { return None; }
    let point = super::exec::next_seq().saturating_sub(1);
    if super::exec::completed_seq() < point { return None; }
    let cache = IMAGES.try_lock_for(std::time::Duration::from_millis(5))?;
    let im = cache.as_ref()?;
    if im.inflight.iter().any(|&(_, fence, _, _)| !hal::fence_status(fence).unwrap_or(false))
        || super::exec::next_seq().saturating_sub(1) != point || super::exec::DEVICE_LOST.load(Ordering::Relaxed) { return None; }
    let mut ranges = Vec::new();
    let StorageExports { backings, views, leases } = collect_native_storage(c, im, requests, &[], &mut ranges, allow_dcc)?;
    // Storage initialization can also have been batched outside im.inflight.
    flush_uploads();
    if super::exec::DEVICE_LOST.load(Ordering::Relaxed) { return None; }
    super::vk::image_export::set_active(true);
    let ready = match super::vk::image_export::release_many(c, &ranges) {
        Ok(fd) => (fd, 1),
        Err(e) => {
            super::vk::image_export::set_active(false);
            crate::warn!("image export: compute release failed: {e}");
            return None;
        }
    };
    super::vk::image_export::note_export();
    Some(ComputeExport { storage_backings: backings, storage_views: views, ready, storage: leases, ranges, cache, finished: false })
}

#[cfg(target_os = "linux")]
impl ComputeExport {
    fn acquire(&self, syncobj: std::os::fd::OwnedFd, point: u64) -> Result<(), String> {
        if super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) { return Err("device lost during compute image handoff".into()); }
        super::vk::image_export::acquire_many(super::vk::ctx(), &self.ranges, syncobj, point)
    }

    /// Cancel before submitting native work.
    pub unsafe fn cancel(mut self) -> Result<(), String> {
        self.acquire(self.ready.0.try_clone().map_err(|e| e.to_string())?, self.ready.1)?;
        let im = self.cache.as_mut().ok_or("image cache absent")?;
        for storage in &self.storage {
            if storage_mapping_changed(storage) {
                if let Some((img, _, _)) = im.drop_image(&storage.key) { super::exec::bury_images(vec![img]); }
            }
        }
        self.finished = true;
        Ok(())
    }

    /// Return ownership once the submitted native compute dispatch completes.
    pub fn native_wrote(mut self, syncobj: std::os::fd::OwnedFd, point: u64) -> Result<(), String> {
        self.acquire(syncobj, point)?;
        let im = self.cache.as_mut().ok_or("image cache absent")?;
        if complete_native_storage(im, &self.storage, &self.storage_backings)? {
            // A submitted dispatch may have other side effects. Never replay it after a remap.
            return Err("native compute write lost a guest mapping".into());
        }
        super::vk::image_export::note_native_write();
        self.finished = true;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl DrawTargetsExport {
    /// Return ownership after native submission. A remapped output makes the
    /// whole submitted draw unusable; translated replay could double its writes.
    pub fn native_wrote(self, syncobj: std::os::fd::OwnedFd, point: u64) -> Result<(), String> {
        self.finish(syncobj, point, true)
    }

    /// Cancel before native submission, keeping unchanged cached image contents.
    pub unsafe fn cancel(self) -> Result<(), String> {
        let ready = self.ready.0.try_clone().map_err(|e| e.to_string())?;
        let point = self.ready.1;
        self.finish(ready, point, false)
    }

    fn finish(mut self, syncobj: std::os::fd::OwnedFd, point: u64, written: bool) -> Result<(), String> {
        let data = self.data.as_mut().ok_or("image group absent")?;
        acquire_draw_images(&data.ranges, &mut data.pending_release, syncobj, point)?;
        let im = data.cache.as_mut().ok_or("image cache absent")?;
        discard_remapped_native_samples(im, &data.sampled);
        let mut changed = false;
        for color in &data.colors {
            if crate::mem::repaged_since(color.key.base, color.key.base.saturating_add(color.span), data.repage) {
                changed = true;
                if let Some((img, _, _)) = im.drop_image(&color.key) { super::exec::bury_images(vec![img]); }
            } else if written {
                mark_native_written(im, color.key, color.backing.id, false)?;
            }
        }
        if let Some(depth) = &data.depth_lease {
            if native_depth_mapping_changed(&depth.request, data.repage) {
                changed = true;
                if let Some((img, _, _)) = im.drop_image(&depth.key) { super::exec::bury_images(vec![img]); }
            } else if written {
                mark_native_written(im, depth.key, data.depth.as_ref().ok_or("depth backing absent")?.backing.id, false)?;
            }
        }
        if written {
            changed |= complete_native_storage(im, &data.storage, &data.storage_backings)?;
            super::vk::image_export::note_native_write();
            if changed { return Err("native attachment group lost a guest mapping".into()); }
        } else {
            for storage in &data.storage {
                if storage_mapping_changed(storage) {
                    if let Some((img, _, _)) = im.drop_image(&storage.key) { super::exec::bury_images(vec![img]); }
                }
            }
        }
        data.finished = true;
        Ok(())
    }
}

/// Outcome of a completed native write. In either case the external acquire is finished.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeWriteOutcome {
    Current,
    Discarded,
}

/// Return a leased image after native GPU work signals its queue timeline. The caller can
/// release its import after this returns, and may resume translated recording only on success.
/// `Discarded` means the guest mapping changed and the old cached backing was retired.
#[cfg(target_os = "linux")]
pub fn native_wrote(mut lease: Export, syncobj: std::os::fd::OwnedFd, point: u64) -> Result<NativeWriteOutcome, String> {
    lease.acquire(syncobj, point)?;
    lease.discard_remapped_samples();
    if let Some(meta) = lease.dcc_meta.filter(|&m| crate::mem::repaged_since(m, m.saturating_add(4), lease.repage)) {
        if let Some(im) = lease.cache.as_mut() { im.mark_native_dcc_unknown(lease.key, meta); }
        // The colour write already landed; do not permit a translated replay into it.
        return Err("native DCC metadata mapping changed during handoff".into());
    }
    let color_changed = lease.mapping_changed();
    if lease.depth_lease.is_none() && lease.storage.is_empty() && color_changed {
        lease.discard();
        return Ok(NativeWriteOutcome::Discarded);
    }
    let depth_changed = lease.depth_mapping_changed();
    let im = lease.cache.as_mut().ok_or("image cache absent")?;
    if let Some(depth) = lease.depth_lease.as_ref() {
        if depth_changed {
            if let Some((img, _, _)) = im.drop_image(&depth.key) { super::exec::bury_images(vec![img]); }
        } else {
            mark_native_written(im, depth.key, lease.depth.as_ref().unwrap().backing.id, false)?;
        }
    }
    let storage_changed = complete_native_storage(im, &lease.storage, &lease.storage_backings)?;
    if color_changed {
        if let Some((img, _, _)) = im.drop_image(&lease.key) { super::exec::bury_images(vec![img]); }
    } else {
        mark_native_written(im, lease.key, lease.backing.id, false)?;
        if let Some(meta) = lease.dcc_meta { im.mark_native_dcc_unknown(lease.key, meta); }
    }
    super::vk::image_export::note_native_write();
    // Replaying the whole draw after just one attachment was discarded could blend or
    // update depth twice. The caller holds the mapping exclusion; a violation is fatal.
    if (lease.depth_lease.is_some() || !lease.storage.is_empty()) && (color_changed || depth_changed || storage_changed) {
        return Err("native multi-attachment write lost a guest mapping".into());
    }
    lease.finished = true;
    Ok(if color_changed { NativeWriteOutcome::Discarded } else { NativeWriteOutcome::Current })
}

#[cfg(target_os = "linux")]
fn storage_mapping_changed(storage: &SampledLease) -> bool {
    crate::mem::repaged_since(storage.key.base, storage.key.base.saturating_add(storage.span), storage.repage)
        || storage.storage_meta.is_some_and(|m| crate::mem::repaged_since(m.base, m.base.saturating_add(m.span), storage.repage))
}

#[cfg(target_os = "linux")]
fn complete_native_storage(im: &mut Images, storage: &[SampledLease], backings: &[super::vk::image_export::SampledBacking]) -> Result<bool, String> {
    let mut storage_changed = false;
    for (storage, backing) in storage.iter().zip(backings) {
        if storage_mapping_changed(storage) {
            storage_changed = true;
            if let Some((img, _, _)) = im.drop_image(&storage.key) { super::exec::bury_images(vec![img]); }
        } else {
            let img = im.map.get_mut(&storage.key).filter(|img| img.mem.export_id() == Some(backing.id) && !img.overwritten).ok_or("native storage allocation no longer current")?;
            if !img.gpu_written {
                // The same whole-mip ownership transition as a translated storage binding.
                img.gpu_written = true;
                img.source = None;
                img.source_gen = None;
                img.native_source_gen = None;
                im.keep_borrowed(&storage.key);
            }
            mark_native_written(im, storage.key, backing.id, true)?;
            im.write_seq += 1;
            let generation = im.write_seq;
            let img = im.map.get_mut(&storage.key).unwrap();
            img.write_gen = generation;
            img.mip_gens.resize(1, 0);
            img.mip_gens[0] = generation;
            if let Some(meta) = storage.storage_meta { im.mark_native_dcc_unknown(storage.key, meta.base); }
        }
    }
    Ok(storage_changed)
}

#[cfg(target_os = "linux")]
fn mark_native_written(im: &mut Images, key: ImageKey, id: u64, ordered_storage_write: bool) -> Result<(), String> {
    let image = im.map.get_mut(&key).filter(|img| img.mem.export_id() == Some(id)).ok_or("native image allocation no longer current")?;
    if !image.gpu_written || image.overwritten { return Err("native image ownership changed during handoff".into()); }
    // Attachment writes do not advance the storage sequence, even if an
    // uncommon caller did not prepare the target through surface_image.
    if !ordered_storage_write { image.unsequenced_write = true; }
    image.used.stamp_drawn(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
    im.gpu_bases.insert(key.base);
    im.index_owned(key);
    LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    gpu_images_changed(6);
    Ok(())
}

#[cfg(target_os = "linux")]
fn acquire_draw_images(ranges: &[super::vk::image_export::ExternalRange], pending_release: &mut Option<super::vk::image_export::PendingRelease>, syncobj: std::os::fd::OwnedFd, point: u64) -> Result<(), String> {
    use std::sync::atomic::Ordering;
    if super::exec::DEVICE_LOST.load(Ordering::Relaxed) { return Err("device lost during image handoff".into()); }
    let c = super::vk::ctx();
    super::vk::image_export::acquire_many(c, ranges, syncobj, point)?;
    if let Some(release) = pending_release.take() { release.finish(c)?; }
    Ok(())
}

#[cfg(target_os = "linux")]
fn native_depth_mapping_changed(r: &NativeDepthRequest, repage: u64) -> bool {
    crate::mem::repaged_since(r.depth_base, r.depth_base.saturating_add(r.depth_span), repage)
        || (r.stencil_base != 0 && crate::mem::repaged_since(r.stencil_base, r.stencil_base.saturating_add(r.stencil_span), repage))
}

#[cfg(target_os = "linux")]
fn discard_remapped_native_samples(im: &mut Images, sampled: &[SampledLease]) {
    let mut retired = Vec::new();
    for sample in sampled {
        if crate::mem::repaged_since(sample.key.base, sample.key.base.saturating_add(sample.span), sample.repage)
            || sample.depth.is_some_and(|d| crate::mem::repaged_since(d.stencil_base, d.stencil_base.saturating_add(d.stencil_span), sample.repage)) {
            if let Some((img, _, _)) = im.drop_image(&sample.key) { retired.push(img); }
        }
    }
    super::exec::bury_images(retired);
}

#[cfg(target_os = "linux")]
impl Export {
    /// Validate guest DCC bookkeeping under the same guard as the exported image.
    /// The caller has already run prepare_native_dcc_target, sealed the batch and
    /// checked Exec::meta_idle. On refusal, cancel before any native submission.
    /// The hardware draw must disable DCC and its base on the uncompressed backing.
    /// The caller's pre-held mapping exclusion must cover the entire guest metadata
    /// allocation, since this cache knows its first metadata word, not the full DCC span.
    pub fn admit_dcc_surface(&mut self, s: &Surface) -> bool {
        self.dcc_meta = None;
        let Some(im) = self.cache.as_ref() else { return false };
        let key = self.key;
        let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if s.meta == 0 || s.cmask || s.base != key.base || s.format != key.format
            || s.width != key.width || s.height != key.height || s.layers != 1 || s.levels != 1
            || s.ty3d || s.mip != 0 || s.slice != 0 || is_depth(s.format)
            || im.meta_now.get(&key).map(|v| v.0) != Some(s.meta)
            || im.meta_of.get(&s.meta) != Some(&(key, s.clear))
            || im.cmask_meta.contains(&s.meta)
            || im.pending_clears.iter().any(|(k, v)| *k == key || v.0 == s.meta)
            || im.loose_fills.contains_key(&s.meta)
            || im.zero_clears.get(&s.meta).is_some_and(|c| clear_owed(c, s.base, false, s.clear, frame))
            || crate::mem::repaged_since(s.meta, s.meta.saturating_add(4), self.repage) {
            return false;
        }
        self.dcc_meta = Some(s.meta);
        true
    }

    fn acquire(&mut self, syncobj: std::os::fd::OwnedFd, point: u64) -> Result<(), String> {
        acquire_draw_images(&self.ranges, &mut self.pending_release, syncobj, point)
    }

    fn mapping_changed(&self) -> bool {
        crate::mem::repaged_since(self.key.base, self.key.base.saturating_add(self.span), self.repage)
    }

    fn depth_mapping_changed(&self) -> bool {
        self.depth_lease.as_ref().is_some_and(|d| native_depth_mapping_changed(&d.request, self.repage))
    }

    /// A read-only native use never makes the sampled images GPU-written. Retire a sampled
    /// copy if its guest pages changed during the handoff, independently of the colour target.
    fn discard_remapped_samples(&mut self) {
        if let Some(im) = self.cache.as_mut() { discard_remapped_native_samples(im, &self.sampled); }
    }

    /// Native completion and the Vulkan acquire's own fence have already passed. The old
    /// host copy can be discarded using the cache's normal accounting and retirement path.
    /// `drop_image` and `bury_images` already run under IMAGES in the eviction path.
    fn discard(&mut self) {
        if let Some(im) = self.cache.as_mut() {
            if let Some((img, _, _)) = im.drop_image(&self.key) {
                super::exec::bury_images(vec![img]);
            }
        }
        self.finished = true;
    }

    /// Return ownership if native admission fails before any native GPU work was submitted.
    /// When native commands were submitted, use native_wrote with their completion instead.
    pub unsafe fn cancel(mut self) -> Result<(), String> {
        self.acquire(self.ready.0.try_clone().map_err(|e| e.to_string())?, self.ready.1)?;
        self.discard_remapped_samples();
        if let Some(im) = self.cache.as_mut() {
            for storage in &self.storage {
                if crate::mem::repaged_since(storage.key.base, storage.key.base.saturating_add(storage.span), storage.repage) {
                    if let Some((img, _, _)) = im.drop_image(&storage.key) { super::exec::bury_images(vec![img]); }
                }
            }
        }
        if self.depth_mapping_changed() {
            if let (Some(im), Some(depth)) = (self.cache.as_mut(), self.depth_lease.as_ref()) {
                if let Some((img, _, _)) = im.drop_image(&depth.key) { super::exec::bury_images(vec![img]); }
            }
        }
        if self.mapping_changed() { self.discard(); }
        self.finished = true;
        Ok(())
    }
}

thread_local! {
    /// The shader whose bindings are being resolved on this thread
    /// (diagnostics: which pass first writes an uploaded image).
    pub static BINDING_SHADER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with the image cache.
/// Texture scrubbing (`tune tex_scrub`): a background thread samples the
/// guest bytes of uploaded textures for CPU writes (`scrub_batch`) instead
/// of the first draw that binds each in a frame (`refresh`); texture views
/// then stay valid across frames (`view_hit`).
pub fn scrubbing() -> bool {
    super::tune::tex_scrub()
}

static SCRUB_CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Write-watch scrubbing (`tex_scrub` 2): takes and the pages they covered.
static SCRUB_TAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRUB_TAKE_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRUB_EDGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRUB_DIRTY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn scrubber() {
    super::profile_this_thread("scrub");
    loop {
        let marks = super::tune::tex_scrub_mode() == 2;
        std::thread::sleep(std::time::Duration::from_millis(if marks { super::tune::scrub_ms() } else { 2 }));
        if !scrubbing() || super::shutting_down() {
            continue;
        }
        if marks {
            // Write-watch marks of the next textures' pages: taking them
            // tells the write tracker which pages the CPU wrote (the
            // texture's own region included: re-uploaded at its next use).
            // In pieces of at most 16 MiB (the copy cache's lock is held
            // during a take).
            let work = with(|im| im.scrub_regions(64));
            let mut pages = Vec::new();
            for (b, n) in work {
                let mut a = b;
                while a < b + n {
                    let len = (b + n - a).min(16 << 20);
                    pages.clear();
                    SCRUB_TAKES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    SCRUB_TAKE_PAGES.fetch_add(len / 4096, std::sync::atomic::Ordering::Relaxed);
                    let _ = super::precache::take_written_for(a, len, &mut pages, None, 3);
                    SCRUB_DIRTY.fetch_add((!pages.is_empty()) as u64, std::sync::atomic::Ordering::Relaxed);
                    // Written pages only where the texture shares a page with
                    // other data (its first and last page).
                    let (first, last) = (b & !4095, (b + n - 1) & !4095);
                    if !pages.is_empty() && pages.iter().all(|&p| p == first || p == last) {
                        SCRUB_EDGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    a += len;
                }
            }
            continue;
        }
        let work = with(|im| im.scrub_batch(32));
        for (region, b, n, s, stored) in work {
            SCRUB_CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if slice_hash(b, n, s) != stored {
                SCRUB_DIRTY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                super::track::sampled_dirty(region);
            }
        }
    }
}

/// One status line ("" before the scrubber checked anything).
pub fn scrub_status() -> String {
    let takes = SCRUB_TAKES.load(std::sync::atomic::Ordering::Relaxed);
    if takes > 0 {
        return format!(
            "    texture scrubbing by write-watch marks: {takes} takes over {} pages, {} found CPU writes ({} only on a first or last page)\n",
            SCRUB_TAKE_PAGES.load(std::sync::atomic::Ordering::Relaxed),
            SCRUB_DIRTY.load(std::sync::atomic::Ordering::Relaxed),
            SCRUB_EDGE.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    let n = SCRUB_CHECKS.load(std::sync::atomic::Ordering::Relaxed);
    if n == 0 {
        return String::new();
    }
    format!("    texture scrubbing: {n} slices checked, {} changed (re-uploaded at their next use)\n", SCRUB_DIRTY.load(std::sync::atomic::Ordering::Relaxed))
}

/// Follows `Images::note_gen` (read without the lock: `Exec`'s write-note
/// memo).
pub static NOTE_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pages (64 KiB, hashed) holding a GPU-owned image's bytes or a fast-clear
/// metadata address (`Images::owned`, `meta_of`), marked when indexed and
/// never cleared (both only grow): buffer writes on no marked page have
/// nothing for `note_writes` and skip the image cache's lock (`may_note`;
/// every writing dispatch took it, the most waited-for lock after the copy
/// cache's, 2026-10-15).
const NOTE_BUCKETS: usize = 1 << 16;
static NOTE_PAGES: [std::sync::atomic::AtomicBool; NOTE_BUCKETS] = [const { std::sync::atomic::AtomicBool::new(false) }; NOTE_BUCKETS];

fn note_bucket(page: u64) -> usize {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize
}

/// The same marks inside the guest span, one bit a page (exact; the buckets
/// above serve pages outside it): once ~1.7 GiB of GPU-owned images were
/// indexed the buckets marked about a third of their pages, so most writes
/// passed `may_note` and took the lock (exact: +1.35% at the vista,
/// FINDINGS.md 2026-11-01 morning).
const SPAN_PAGES: usize = ((super::resident::MIRROR_END - super::resident::MIRROR_BASE) >> 16) as usize;
static NOTE_SPAN: [std::sync::atomic::AtomicU64; SPAN_PAGES / 64] = [const { std::sync::atomic::AtomicU64::new(0) }; SPAN_PAGES / 64];

fn span_page(page: u64) -> Option<usize> {
    let i = page.wrapping_sub(super::resident::MIRROR_BASE >> 16);
    (i < SPAN_PAGES as u64).then_some(i as usize)
}

fn mark_note_pages(base: u64, len: u64) {
    if len == 0 {
        return;
    }
    let (first, last) = (base >> 16, (base + len - 1) >> 16);
    for page in first..=last.min(first + SPAN_PAGES as u64) {
        if let Some(i) = span_page(page) {
            NOTE_SPAN[i / 64].fetch_or(1 << (i % 64), std::sync::atomic::Ordering::Release);
        }
    }
    if last - first >= NOTE_BUCKETS as u64 {
        for b in NOTE_PAGES.iter() {
            b.store(true, std::sync::atomic::Ordering::Release);
        }
        return;
    }
    for page in first..=last {
        NOTE_PAGES[note_bucket(page)].store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Whether `note_writes` may have something to do for these writes (false:
/// certainly not; when a mark races a write, that write was not ordered
/// after the image's indexing under the lock either).
pub fn may_note(writes: &[(u64, u64)]) -> bool {
    if !super::tune::note_filter() {
        return true;
    }
    writes.iter().any(|&(b, n)| {
        if n == 0 {
            return false;
        }
        let (first, last) = (b >> 16, (b + n - 1) >> 16);
        last - first >= 1024
            || (first..=last).any(|p| match span_page(p) {
                Some(i) => NOTE_SPAN[i / 64].load(std::sync::atomic::Ordering::Acquire) & (1 << (i % 64)) != 0,
                None => NOTE_PAGES[note_bucket(p)].load(std::sync::atomic::Ordering::Acquire),
            })
    })
}

/// `DS_IMAGE_HOLDS=1` (diagnosis): the image cache's holds of 200 us or more
/// (`with`): count, total and longest ns, by the holder's thread class
/// (graphics CP, its workers, compute queues' CPs and workers, others); and
/// its waits of 1 us or more by the waiter's class: count, ns.
static HOLDS: [[std::sync::atomic::AtomicU64; 3]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 4];
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

/// `image_for`'s steps under the lock (`DS_IMAGE_HOLDS`): refresh of an
/// image held, create, upload (prepared), upload (the cache's own), write
/// watch, hashes; each [count, ns, count of 200 us or more].
static STEPS: [[std::sync::atomic::AtomicU64; 3]; 6] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 6];

fn note_step(k: usize, t: Option<std::time::Instant>) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(t) = t {
        let ns = t.elapsed().as_nanos() as u64;
        STEPS[k][0].fetch_add(1, Relaxed);
        STEPS[k][1].fetch_add(ns, Relaxed);
        if ns >= 200_000 {
            STEPS[k][2].fetch_add(1, Relaxed);
        }
    }
}

/// The long holds (HOLDS) by the call site of `with`: count, ns.
static HOLD_SITES: Mutex<Option<HashMap<(&'static str, u32), (u64, u64)>>> = Mutex::new(None);
/// The waits (WAITS) by the call site of `with`: count, ns.
static WAIT_SITES: Mutex<Option<HashMap<(&'static str, u32), (u64, u64)>>> = Mutex::new(None);

thread_local! {
    /// This thread's class for HOLDS and WAITS (255: not looked up yet).
    static HOLD_CLASS: std::cell::Cell<u8> = const { std::cell::Cell::new(255) };
}

/// The shortest hold the census counts (`DS_HOLDS_US`, default 200): 0 counts all of them, whose sum
/// is what the recording workers wait for.
fn holds_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| std::env::var("DS_HOLDS_US").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(200) * 1000)
}

fn holds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS_IMAGE_HOLDS").ok().as_deref(), Some("1" | "2")))
}

/// `DS_IMAGE_HOLDS=2` (diagnosis): as 1, and a thread that waited 1 ms for
/// the image cache's lock samples the holder's stack, logged with the
/// holder's thread and call site of `with` (the first 200, from flip
/// `DS_HOLDS_FROM` on).
fn holder_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IMAGE_HOLDS").ok().as_deref() == Some("2"))
}

/// The image cache's holder (`holder_trace`): its host thread id, and its
/// thread name and call site.
static HOLDER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static HOLDER_AT: Mutex<(String, &'static str, u32)> = Mutex::new((String::new(), "", 0));

/// Logs the image cache's holder's stack (`holder_trace`).
fn sample_holder(waiter: &std::panic::Location<'static>) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    // (`DS_HOLDS_FROM=<flip>`: from that flip on.)
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| std::env::var("DS_HOLDS_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let tid = HOLDER.load(std::sync::atomic::Ordering::Acquire);
    if tid == 0 || super::FRAMES.load(std::sync::atomic::Ordering::Relaxed) < from || N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 200 {
        return;
    }
    let (name, file, line) = HOLDER_AT.lock().clone();
    let Some((frames, _)) = crate::exception::sample_frames(tid, 0) else { return };
    let labels: Vec<String> = frames
        .iter()
        .enumerate()
        .take(18)
        .map(|(i, &a)| {
            let f = crate::exception::frame_label(a);
            match crate::exception::host_line(a.saturating_sub((i > 0) as u64)) {
                Some(l) if f.starts_with("prism5::") => format!("{} ({l})", f.rsplit("::").next().unwrap_or(&f)),
                _ => f,
            }
        })
        .collect();
    crate::info!(
        "images: the cache's lock held over 1 ms at flip {} by {name} (from {file}:{line}; {} waiting at {}:{}): {}",
        super::FRAMES.load(std::sync::atomic::Ordering::Relaxed),
        crate::log::thread_name(),
        waiter.file(),
        waiter.line(),
        labels.join(" <- ")
    );
}

fn hold_class() -> usize {
    HOLD_CLASS.with(|c| {
        if c.get() == 255 {
            let n = crate::log::thread_name();
            c.set(match n.as_str() {
                "gpu-gfx" => 0,
                n if n.starts_with("gpu-gfx-par") => 1,
                n if n.starts_with("gpu-acb") => 2,
                _ => 3,
            });
        }
        c.get() as usize
    })
}

/// Clears the hold census (`profile reset`, through `lockstat`).
pub fn reset_holds() {
    for c in HOLDS.iter().flatten().chain(WAITS.iter().flatten()).chain(STEPS.iter().flatten()) {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    *HOLD_SITES.lock() = None;
    *WAIT_SITES.lock() = None;
}

/// The hold census for the contended-locks status line ("" when off).
pub fn holds_part() -> String {
    if !holds_on() {
        return String::new();
    }
    use std::sync::atomic::Ordering::Relaxed;
    let names = ["graphics CP", "its workers", "compute queues", "others"];
    let parts: Vec<String> = names
        .iter()
        .zip(HOLDS.iter())
        .map(|(n, h)| format!("{n} {} ({} ms, longest {:.1} ms)", h[0].load(Relaxed), h[1].load(Relaxed) / 1_000_000, h[2].load(Relaxed) as f64 / 1e6))
        .collect();
    let waits: Vec<String> = names.iter().zip(WAITS.iter()).map(|(n, w)| format!("{n} {} ({} ms)", w[0].load(Relaxed), w[1].load(Relaxed) / 1_000_000)).collect();
    let mut sites: Vec<((&'static str, u32), (u64, u64))> = HOLD_SITES.lock().as_ref().map(|m| m.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default();
    sites.sort_by_key(|s| std::cmp::Reverse(s.1 .1));
    let sites: Vec<String> = sites.iter().take(8).map(|((f, l), (n, ns))| format!("{f}:{l} {n} ({} ms)", ns / 1_000_000)).collect();
    let mut wsites: Vec<((&'static str, u32), (u64, u64))> = WAIT_SITES.lock().as_ref().map(|m| m.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default();
    wsites.sort_by_key(|s| std::cmp::Reverse(s.1 .1));
    let wsites: Vec<String> = wsites.iter().take(10).map(|((f, l), (n, ns))| format!("{f}:{l} {n} ({} ms)", ns / 1_000_000)).collect();
    let step_names = ["refresh", "create", "prepared upload", "own upload", "write watch", "hashes"];
    let steps: Vec<String> = step_names.iter().zip(STEPS.iter()).map(|(n, s)| format!("{n} {} ({} ms, {} of 200 us or more)", s[0].load(Relaxed), s[1].load(Relaxed) / 1_000_000, s[2].load(Relaxed))).collect();
    format!("; image cache held 200 us or more (`DS_IMAGE_HOLDS`): {}; waited for by: {}; waits by site: {}; long holds by site: {}; image_for's steps: {}", parts.join(", "), waits.join(", "), wsites.join(", "), sites.join(", "), steps.join(", "))
}

/// A 2D texture upload's (mip, layer)s to upload, read from guest memory
/// under the guest-reader lock (`readers`, held until they are detiled), and
/// where each goes in the staging buffer (`choose_2d`).
struct Chosen {
    lay: tiling::Layout,
    layers: u32,
    elem: u64,
    block: bool,
    size: u64,
    precise: bool,
    held: bool,
    gpu: bool,
    windows: Vec<(u64, u64, hal::Buffer)>,
    readers: parking_lot::RwLockReadGuard<'static, ()>,
    sums_on: bool,
    sums: Vec<u64>,
    end: u64,
    regions: Vec<hal::BufferImageCopy>,
    zeroed: Vec<(usize, u32, usize)>,
    parts: Vec<(usize, u32, usize, usize)>,
    total: usize,
    zero_len: usize,
    zero_off: usize,
    detiled: usize,
    skipped: usize,
    parts_done: u64,
    parts_left: u64,
    t_detile: std::time::Instant,
    t_table: std::time::Instant,
    t_locked: std::time::Instant,
    t_chosen: std::time::Instant,
    take_ms: f64,
    /// When the choice began, and its wait for front end 4's held pages (`c4_release_sync`).
    t_start: std::time::Instant,
    c4_ms: f64,
}

enum Chose {
    /// Nothing to upload: (base, size).
    Done((u64, u64)),
    Parts(Chosen),
}

/// The guest range of a (mip, layer) of a 2D texture's layout, relative to
/// its base (the mip tail: its first block).
fn part_range(lay: &tiling::Layout, elem: u64, mip: usize, layer: u32) -> (u64, u64) {
    let m = &lay.mips[mip];
    let start = layer as u64 * lay.slice_size + if m.tail.is_some() { 0 } else { m.offset };
    (start, if m.tail.is_some() { 1u64 << lay.block_log2 } else { m.pitch as u64 * m.padded_height as u64 * elem })
}

/// Hash of one (mip, layer)'s own elements in guest memory: its range, or
/// for a mip in the mip tail only its elements inside the tail block (the
/// tail's mips share that block: a write to one leaves the others' hashes).
/// The caller holds the guest-reader lock with the part mapped.
fn own_part_hash(lay: &tiling::Layout, elem: u64, base: u64, mip: usize, layer: u32) -> u64 {
    let m = &lay.mips[mip];
    if m.tail.is_none() {
        let (s, n) = part_range(lay, elem, mip, layer);
        return hash_bytes(base + s, n as usize);
    }
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for y in 0..m.height {
        for x in 0..m.width {
            let v = hash_bytes(base + lay.offset(mip, layer, x, y), elem as usize);
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        }
    }
    h
}

/// The (mip, layer)s `want` of a 2D image GPU work writes, with their own guest bytes' hashes now
/// (`Image::gpu_parts`; parts not mapped now are left out).
fn own_parts(key: &ImageKey, t: &Tsharp, want: impl IntoIterator<Item = (u32, u32)>) -> Vec<(u32, u32, u64)> {
    let Some(el) = elem_log2(t.format) else { return Vec::new() };
    let Some(lay) = tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)) else { return Vec::new() };
    let elem = 1u64 << el;
    let _readers = crate::mem::guest_readers();
    let t0 = std::time::Instant::now();
    let out = want
        .into_iter()
        .filter(|&(m, _)| (m as usize) < lay.mips.len())
        .filter_map(|(m, l)| {
            let (s, n) = part_range(&lay, elem, m as usize, l);
            (super::cp::valid(t.base + s, n) && crate::mem::os_readable(t.base + s, n)).then(|| (m, l, own_part_hash(&lay, elem, t.base, m as usize, l)))
        })
        .collect();
    PART_HASHES[2].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

/// The parts among `want` whose own guest bytes must be hashed for `Image::gpu_parts`: those whose
/// hash was not taken at the generation the memory's write tracking is at (`track::settled_gen`;
/// None: a write is pending, or no tracking). A texture the GPU encodes a piece of each frame (a
/// virtual texture's pages) had all its bytes read again for each, 9 ms under the cache's lock.
fn parts_to_hash(gens: &[(u32, u32, u32)], now: Option<u32>, want: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    let now = now.filter(|_| super::tune::keep_part_hashes());
    let n = want.len();
    let left: Vec<(u32, u32)> = want.into_iter().filter(|w| !now.is_some_and(|g| gens.contains(&(w.0, w.1, g)))).collect();
    use std::sync::atomic::Ordering::Relaxed;
    PART_HASHES[0].fetch_add(left.len() as u64, Relaxed);
    PART_HASHES[1].fetch_add((n - left.len()) as u64, Relaxed);
    left
}

/// Parts the GPU wrote: [their guest bytes hashed, an earlier hash held, ns hashing].
pub static PART_HASHES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Adds `parts` to an image's `gpu_parts`, a part written again taking its new hash.
fn note_gpu_parts(have: &mut Vec<(u32, u32, u64)>, parts: Vec<(u32, u32, u64)>) {
    for (m, l, h) in parts {
        match have.iter_mut().find(|p| p.0 == m && p.1 == l) {
            Some(p) => p.2 = h,
            None => have.push((m, l, h)),
        }
    }
}

/// Storage views of lower levels of textures that stayed sourced from guest memory
/// (`follows_memory`).
pub static LOWER_LEVELS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a texture uploaded from guest memory keeps it as its source when GPU work stores to its
/// level `level`: its top level is the CPU's, only that lower level is the GPU's (`gpu_parts`).
/// A streamed texture is filled so: the levels it had are copied by the GPU into the larger
/// allocation, and the new top level is written to memory, possibly after that copy. Owned by the
/// GPU as a whole it never got its top level (Unreal's landscape height maps: normals of zero,
/// dark patches on the ground). A store to the top level makes it the GPU's.
/// `DS_LOWER_LEVELS_OWN=1`: any store does (comparison).
fn follows_memory(key: &ImageKey, level: u32) -> bool {
    static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    level > 0 && level < key.levels && !key.ty3d && !is_depth(key.format) && !is_compressed(key.format) && !*OWN.get_or_init(|| std::env::var("DS_LOWER_LEVELS_OWN").is_ok_and(|v| v == "1"))
}

/// Textures taken over for the GPU while their memory was still being written
/// (`Images::adopt_written`), and those left to the upload: of another kind, not mapped, in the
/// cache in another way, stored into by a parallel recorder or a held stretch.
pub static ADOPTED: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// A texture `Images::borrow_written` took: the write tracking of its guest bytes, and the frame
/// the CPU's writes to them were last looked for.
struct Borrowed {
    region: u32,
    checked: u64,
}

/// How many `Images::borrowed` holds (read without the cache's lock).
static BORROWED_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Textures borrowed, given back after a CPU write, and kept as targets or storage images.
static BORROWS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether any texture is borrowed (`Images::borrow_written`).
pub fn any_borrowed() -> bool {
    BORROWED_NOW.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// Borrowed textures by their address's bucket (`borrow_bucket`): a command none of whose
/// textures falls in a counted bucket borrows nothing, and need not take the cache's lock to
/// look (`check_borrowed` ran for every command while any texture was borrowed: 4.5 s of
/// waits for the lock in a 4-minute GTA VI run, shA).
static BORROW_BUCKETS: [std::sync::atomic::AtomicU32; 4096] = [const { std::sync::atomic::AtomicU32::new(0) }; 4096];

fn borrow_bucket(base: u64) -> &'static std::sync::atomic::AtomicU32 {
    &BORROW_BUCKETS[((base >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize]
}

/// Whether one of the textures `ts` may be borrowed (false: none is; true: look under the lock).
pub fn maybe_borrowed<'a>(mut ts: impl Iterator<Item = &'a Tsharp>) -> bool {
    any_borrowed() && ts.any(|t| borrow_bucket(t.base).load(std::sync::atomic::Ordering::Acquire) != 0)
}

/// `DS_BORROW_WRITTEN=0`: a texture GPU work writes through buffers is uploaded by the CPU once
/// that work is done, as before 2026-12-17.
pub fn borrow_written_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_BORROW_WRITTEN").map_or(true, |v| v != "0"))
}

/// Whether `Images::adopt_written` takes images like `k` of T# `t`: stored into at the top level,
/// and of a kind whose guest bytes the command stream can load (`Images::gpu_reloads`).
fn adoptable(k: &ImageKey, t: &Tsharp) -> bool {
    t.base_level == 0 && !k.ty3d && !is_depth(k.format) && !is_block(t.format) && !is_rgb32(t.format) && host_bits_same(t.format) && t.base == k.base
}

/// Images read after a fast clear and no draw (`Images::claim_cleared`): taken with the clear;
/// left: no fill of their metadata known, another code in it, held by the cache in another way;
/// and, of those taken, the ones whose metadata a later write's range covers.
pub static CLEARED_READS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Whether `Images::claim_cleared` takes images like `k` of T# `t`: plain colour ones read whole.
fn clearable(k: &ImageKey, t: &Tsharp) -> bool {
    t.base_level == 0 && t.base_array == 0 && k.layers == 1 && k.levels == 1 && !k.ty3d && !is_depth(k.format) && !is_block(t.format) && !is_rgb32(t.format) && t.base == k.base
}

/// The metadata blocks last filled with a plain colour's code, by a hash of their address: a read
/// of an image with one of them looks for its clear (`claim_cleared`) without the cache's lock for
/// every other. A block another displaced is a clear not looked for: the image is read as before.
static FILLED: [std::sync::atomic::AtomicU64; 256] = [const { std::sync::atomic::AtomicU64::new(0) }; 256];

fn filled_slot(meta: u64) -> &'static std::sync::atomic::AtomicU64 {
    &FILLED[((meta >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize]
}

fn mark_filled(meta: u64) {
    filled_slot(meta).store(meta, std::sync::atomic::Ordering::Release);
}

/// Whether T# `t`'s metadata was filled and no reader has taken that yet (`take_filled`).
pub(super) fn is_filled(t: &Tsharp) -> bool {
    t.metadata().is_some_and(|m| filled_slot(m).load(std::sync::atomic::Ordering::Acquire) == m)
}

/// Whether T# `t`'s metadata was filled since the last call for it that said so.
pub(super) fn take_filled(t: &Tsharp) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
    let Some(m) = t.metadata() else { return false };
    let s = filled_slot(m);
    s.load(Acquire) == m && s.compare_exchange(m, 0, AcqRel, Relaxed).is_ok()
}

#[test]
fn a_fill_is_taken_once_by_its_own_image() {
    let t = Tsharp::decode(&[0x11de2600, 0xc4700000, 0x021bc3bf, 0x91b00fac, 0, 0x00700000, 0x006b0000, 0x0011e222]);
    let m = t.metadata().expect("a compressed target");
    mark_filled(m + 0x1000);
    assert!(!take_filled(&t), "another block's fill");
    assert!(!is_filled(&t));
    mark_filled(m);
    assert!(is_filled(&t) && is_filled(&t), "a parallel recorder's look leaves it to the command processor");
    assert!(take_filled(&t) && !take_filled(&t));
    assert!(!is_filled(&t));
}

/// Whether every byte of metadata word `w` is the DCC code of a colour that needs no registers
/// (`exec::dcc_clear_color`): a read does not tell what they held.
fn plain_clear_code(w: u32) -> bool {
    matches!(w, 0 | 0x4040_4040 | 0x8080_8080 | 0xC0C0_C0C0)
}

#[test]
fn only_plain_clears_reach_an_image_read() {
    assert!([0, 0x4040_4040, 0x8080_8080, 0xC0C0_C0C0].into_iter().all(plain_clear_code));
    assert!(![0x2020_2020, 0x1010_1010, u32::MAX, 0x0000_0040].into_iter().any(plain_clear_code));
    let t = Tsharp::decode(&[0x11de2600, 0xc4700000, 0x021bc3bf, 0x91b00fac, 0, 0x00700000, 0x006b0000, 0x0011e222]);
    let key = Images::key_of(&t).expect("a plain RGBA16F target has a key");
    assert!(clearable(&key, &t));
    assert!(!clearable(&ImageKey { layers: 2, ..key }, &t) && !clearable(&ImageKey { levels: 3, ..key }, &t), "a part of a larger image");
    assert!(!clearable(&ImageKey { format: hal::Format::D32_SFLOAT, ..key }, &t), "a depth image");
}

/// Whether the guest memory of T# `t`'s whole image is mapped and readable.
fn guest_mapped(k: &ImageKey, t: &Tsharp) -> bool {
    guest_size(t).is_some_and(|n| n > 0 && super::cp::valid(k.base, n) && crate::mem::host_readable(k.base, n))
}

#[test]
fn only_textures_the_command_stream_can_load_are_taken_over() {
    let t = Tsharp { base: 0x1000_0000, format: 56, width: 256, height: 256, depth: 1, sw_mode: 27, ty: 9, base_level: 0, last_level: 0, ..Tsharp::decode(&[0; 8]) };
    let key = Images::key_of(&t).expect("a plain RGBA8 target has a key");
    assert!(adoptable(&key, &t));
    assert!(!adoptable(&key, &Tsharp { base_level: 1, ..t }), "a lower level: its top one stays memory's");
    assert!(!adoptable(&ImageKey { ty3d: true, ..key }, &t), "a volume");
    assert!(!adoptable(&ImageKey { format: hal::Format::D32_SFLOAT, ..key }, &t), "a depth image");
    assert!(!adoptable(&key, &Tsharp { format: 169, ..t }), "a block-compressed format");
}

#[test]
fn gated_clears_reach_every_level_and_layer() {
    let key = ImageKey { base: 0x1000_0000, format: hal::Format::R8G8B8A8_UNORM, width: 256, height: 256, layers: 6, levels: 4, ty3d: false, cube: false };
    assert_eq!(gated_parts(&key, 0), Some(vec![(0, 0, 6)]));
    assert_eq!(gated_parts(&ImageKey { ty3d: true, ..key }, 0), None, "a volume: the CPU's");
    assert_eq!(gated_parts(&ImageKey { layers: 128, ..key }, 0), None, "too many clears");
    assert_eq!(layer_runs(0b1011_0110, 8), [(1, 2), (4, 2), (7, 1)]);
    assert_eq!(layer_runs(0b1011_0110, 5), [(1, 2), (4, 1)], "layers it has not are left out");
    assert_eq!(layer_runs(u128::MAX, 200), [(0, 128)]);
    // A layered depth surface: each run's code at its first layer's metadata.
    let depth = ImageKey { format: hal::Format::D32_SFLOAT, width: 1024, height: 1024, layers: 4, levels: 1, ..key };
    let per = meta_layer_bytes(&depth).expect("laid out layer by layer");
    assert_eq!(gated_parts(&depth, 0b1101), Some(vec![(0, 0, 1), (2 * per, 2, 2)]));
}

#[test]
fn lower_level_stores_leave_the_top_level_to_memory() {
    let key = ImageKey { base: 0x1000_0000, format: hal::Format::R8G8B8A8_UNORM, width: 128, height: 128, layers: 1, levels: 8, ty3d: false, cube: false };
    assert!((1..8).all(|l| follows_memory(&key, l)));
    assert!(!follows_memory(&key, 0), "the top level stored: the GPU's");
    assert!(!follows_memory(&key, 8), "no such level");
    assert!(!follows_memory(&ImageKey { levels: 1, ..key }, 0));
    assert!(!follows_memory(&ImageKey { ty3d: true, ..key }, 1));
    assert!(!follows_memory(&ImageKey { format: hal::Format::D32_SFLOAT, ..key }, 1));
    // A level written again keeps one entry, with its bytes' hash at the last write.
    let mut have = vec![(1, 0, 10)];
    note_gpu_parts(&mut have, vec![(2, 0, 20), (1, 0, 11)]);
    assert_eq!(have, [(1, 0, 11), (2, 0, 20)]);
}

#[test]
fn stored_parts_are_hashed_again_only_after_a_write() {
    let gens = [(0, 0, 3), (1, 0, 2)];
    let want = || vec![(0, 0), (1, 0), (2, 0)];
    assert_eq!(parts_to_hash(&gens, Some(3), want()), [(1, 0), (2, 0)], "one hashed before the last write, one never");
    assert_eq!(parts_to_hash(&gens, Some(4), want()), want(), "written since");
    assert_eq!(parts_to_hash(&gens, None, want()), want(), "a write is pending, or no tracking");
}

/// Re-uploads' parts that GPU work wrote through block views (`Image::gpu_parts`):
/// [checked, left as the GPU wrote them (guest bytes unchanged), uploaded (changed)].
pub static GPU_PARTS_KEPT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Write-watch runs are sorted and disjoint. Tracker ranges may arrive in any order.
fn dirty_part(base: u64, len: u64, written: &[(u64, u64)], tracked: &[(u64, u64)]) -> bool {
    let end = base.saturating_add(len);
    let i = written.partition_point(|&(p, n)| p.saturating_add(n) <= base);
    written.get(i).is_some_and(|&(p, _)| p < end)
        || tracked.iter().any(|&(p, n)| p < end && base < p.saturating_add(n))
}

#[test]
fn remap_residency_includes_all_dirty_sources() {
    // Two mips in the tail share the same storage. The last tracker mark
    // is only one of the inputs; a separate CPU-written page also counts.
    let parts = [(0, 8), (0, 8), (8, 16), (24, 8), (32, 8), (40, 8)];
    let selected = parts.map(|(p, n)| dirty_part(p, n, &[(32, 8)], &[(24, 8), (1, 1)]));
    assert_eq!(selected, [true, true, false, true, true, false]);
}

fn remap_candidate_queries() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REMAP_CANDIDATE_QUERIES").ok().as_deref() == Some("1"))
}

static REMAP_PART_QUERIES_SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Chooses what an upload of a 2D texture reads (`Images::upload_parts`'
/// first half, without the cache: under its lock for its own uploads, after
/// it for re-uploads left by `refresh`): `first` (no image yet), `region`
/// (its write tracking), GPU detiling allowed (`allow_gpu`); the cache's
/// messages go to `notes`.
#[allow(clippy::too_many_arguments)]
fn choose_2d(key: ImageKey, t: &Tsharp, only: Option<&[(u64, u64)]>, all: bool, first: bool, region: Option<u32>, allow_gpu: bool, keep: &[(u32, u32, u64)], notes: &mut Vec<String>) -> Result<Chose, String> {
    let t_start = std::time::Instant::now();
    let precise = super::tune::upload_parts() && !first && !all && only.is_some();
    let el = elem_log2(t.format).ok_or("unknown element size")?;
    let block = is_block(t.format);
    let layers = if key.ty3d { 1 } else { key.layers };
    let lay = tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, block).ok_or_else(|| format!("swizzle mode {} not supported", t.sw_mode))?;
    if tiling::is_xor(t.sw_mode) {
        notes.push(format!("texture with XOR swizzle mode {} uploaded with an assumed pipe count (2^{})", t.sw_mode, tiling::pipes_log2()));
    }
    let size = lay.size(layers);
    // (Front end 4's held pages: their newest words put back in guest
    // memory before the texture reads it.)
    let t_c4 = std::time::Instant::now();
    super::fe2::c4_release_sync(t.base, size, false);
    let c4_ms = t_c4.elapsed().as_secs_f64() * 1e3;
    // GPU detiling for textures of at least `tune gpu_detile` MiB.
    // (Not for layouts the host holds rotated: `HostLayout::rotate`, converted on the CPU.)
    // (Not for layouts without a swizzle pattern: linear rows, copied on the CPU.)
    let gpu = allow_gpu
        && host_bits_same(t.format)
        && tiling::pattern(lay.sw, lay.elem_log2).is_some()
        && match super::tune::gpu_detile() {
            0 => false,
            n => size >= n << 20,
        };
    // Guest memory where a video-memory home holds newer GPU-written data
    // (`homes`): this upload reads the older bytes (diagnostics).
    if super::homes::any() && super::homes::any_stale(&[(t.base, size)]) {
        let n = super::homes::IMAGE_STALE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 20 {
            crate::warn!(
                "images: {} {:#x} {}x{}x{} {:?} uploaded from guest memory where home {} holds GPU-written data not written back",
                if first { "new image" } else { "image" },
                t.base,
                key.width,
                key.height,
                layers,
                t.format,
                super::homes::describe(t.base, size)
            );
        }
    }
    // Streamed textures are partially resident: the title maps single
    // layers of texture arrays (light cookies), and within a layer the
    // mip tail and the smaller mips (at the start of the chain). Every
    // mapped (mip, layer) is uploaded; on the first upload the others
    // are zero-filled, never left as undefined image memory (which holds
    // whatever the device memory held before). Later mappings or writes
    // re-upload (write tracking).
    let elem = 1u64 << el;
    let range = |mip: usize, layer: u32| part_range(&lay, elem, mip, layer);
    // A partial re-upload (`precise`): the (mip, layer)s the written
    // ranges (mappings, file reads) or the CPU's writes since the last
    // take overlap. The title maps a layer of a streamed array at a time
    // and fills mapped layers and small mips with CPU writes later. The
    // marks are taken before the bytes are read (later writes are seen
    // next time); taking resets them, so the copy cache and other
    // textures on those pages are told (`precache::take_written_for`).
    let mut written: Vec<(u64, u64)> = Vec::new();
    let t_take = std::time::Instant::now();
    step_ends(t_take, "what comes before the choice");
    let precise = precise && {
        let mut pages = Vec::new();
        let ok = super::precache::take_written_for(t.base, size, &mut pages, region, 4).is_some();
        for p in pages {
            match written.last_mut() {
                Some(r) if r.0 + r.1 == p => r.1 += 4096,
                _ => written.push((p, 4096)),
            }
        }
        // Without write marks (macOS: no write faults, `mem::write_faults_usable`) the pages the
        // sampled hashes found changed (`only`) still name the parts: uploading every part of
        // the texture instead re-sent whole streamed arrays, ~98% of them zero, on each change.
        ok || only.is_some_and(|o| !o.is_empty())
    };
    let take_ms = t_take.elapsed().as_secs_f64() * 1e3;
    // Pages checked and read under the guest-reader lock: the title may
    // unmap layers of a streamed array meanwhile (`mem::GUEST_READERS`).
    // Checked in the mapping table first, before the lock (which must
    // not take the table's), and again with the operating system only
    // when a mapping changed in between (`mem::table_view_held`).
    let t_detile = std::time::Instant::now();
    step_ends(t_detile, "taking the write marks");
    let g0 = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
    let n_parts = key.levels as usize * layers as usize;
    // (A texture without its top level (`TOP_OUT`): that level is never uploaded.)
    let no_top = dropped(&key) as usize;
    let candidate = |mip: usize, layer: u32| -> bool {
        if mip < no_top {
            return false;
        }
        if !precise {
            return true;
        }
        let (s, n) = range(mip, layer);
        dirty_part(t.base + s, n, &written, only.unwrap_or_default())
    };
    // Only the precise CPU path consumes residency solely for candidates.
    // GPU windows and the full-image upload checker need the complete table.
    let narrow = precise && !gpu && !upload_check()
        && REUPLOAD_CAUSE.with(|c| matches!(c.get(), 1 | 2)) && remap_candidate_queries();
    let mut saved = 0;
    let (table_whole, table_parts) = if super::cp::valid(t.base, size) && crate::mem::map_readable(t.base, size) {
        (true, Vec::new())
    } else {
        // (The parts asked about, and which they are.)
        let (mut ask, mut which) = (Vec::with_capacity(n_parts), Vec::with_capacity(n_parts));
        for i in 0..n_parts {
            let (mip, layer) = (i / layers as usize, (i % layers as usize) as u32);
            if narrow && !candidate(mip, layer) {
                saved += 1;
                continue;
            }
            let (s, n) = range(mip, layer);
            if super::cp::valid(t.base + s, n) {
                ask.push((t.base + s, n));
                which.push(i);
            }
        }
        // (Every part asked decided by the readability map alone: no need of the memory
        // manager's lock, which GTA VI's streaming holds through its kernel calls 213 times a
        // flip at the office. Not on the narrow path, which leaves parts out of `ask`.)
        // (Page by page: a partly resident texture's parts lie in mixed granules,
        // `mem::rg_page_readable`; a part being changed leaves it to the table.)
        let decided: Option<Vec<bool>> = if narrow || ask.is_empty() { None } else { ask.iter().map(|&(a, n)| crate::mem::rg_page_readable(a, n)).collect() };
        if let Some(known) = decided {
            let mut parts = vec![false; n_parts];
            for (&i, k) in which.iter().zip(known) {
                parts[i] = k;
            }
            MAP_ONLY_PARTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (false, parts)
        } else if super::cp::valid(t.base, size) {
            let (whole, known) = crate::mem::host_readable_parts(t.base, size, &ask);
            let mut parts = Vec::new();
            if whole {
                saved = 0;
            } else {
                parts = vec![false; n_parts];
                for (i, k) in which.into_iter().zip(known) {
                    parts[i] = k;
                }
            }
            (whole, parts)
        } else {
            let mut parts = vec![false; n_parts];
            for (i, (a, n)) in which.into_iter().zip(ask) {
                parts[i] = crate::mem::host_readable(a, n);
            }
            (false, parts)
        }
    };
    if saved != 0 {
        REMAP_PART_QUERIES_SAVED.fetch_add(saved, std::sync::atomic::Ordering::Relaxed);
    }
    // (The mapping table's answers, a step of their own: the import windows' is the next.)
    step_ends(std::time::Instant::now(), "asking what is mapped");
    // GPU detiling: the import windows over the mapped parts, made now
    // (making one takes the mapping table's lock, which the guest-reader
    // lock's holders must not: decommits hold it while they wait for
    // them).
    let mut windows: Vec<(u64, u64, hal::Buffer)> = Vec::new();
    if gpu {
        for i in 0..n_parts {
            if !(table_whole || table_parts[i]) {
                continue;
            }
            let (s, n) = range(i / layers as usize, (i % layers as usize) as u32);
            let (mut x, end) = (t.base + s, t.base + s + n);
            while x < end {
                if let Some(&(_, we, _)) = windows.iter().find(|&&(ws, we, _)| ws <= x && x < we) {
                    x = we.min(end);
                    continue;
                }
                let e = ((x & !(super::exec::window_bytes() - 1)) + super::exec::window_bytes()).min(end);
                match super::exec::import_window(x, e - x) {
                    Some((b, ws, we)) if ws <= x && e <= we => {
                        windows.push((ws, we, b));
                        x = we.min(end);
                    }
                    _ => break,
                }
            }
        }
    }
    let t_table = std::time::Instant::now();
    step_ends(t_table, "the import windows");
    let readers = crate::mem::guest_readers();
    let t_locked = std::time::Instant::now();
    step_ends(t_locked, "waiting for a mapping change");
    let held_all = crate::mem::table_view_held(g0);
    let held = held_all || crate::mem::table_view_held_for(g0, t.base, t.base + size);
    UPLOAD_TABLE[usize::from(!held)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if held && !held_all {
        UPLOAD_TABLE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let whole = if held { table_whole } else { super::cp::valid(t.base, size) && crate::mem::os_readable(t.base, size) };
    let mapped = |mip: usize, layer: u32| -> bool {
        if whole {
            return true;
        }
        if held {
            return table_parts[mip * layers as usize + layer as usize];
        }
        let (s, n) = range(mip, layer);
        super::cp::valid(t.base + s, n) && crate::mem::os_readable(t.base + s, n)
    };
    // Of the candidates, those whose bytes changed since their last
    // upload (hashes kept per (mip, layer)): the title rewrites texture
    // memory with the same data (16,143 of 16,146 parts re-uploaded after
    // CPU writes were unchanged, run 20261013-082344). Mapping is checked
    // for candidates only (one memory query each; a streamed array has
    // thousands of (mip, layer)s, most of them not candidates).
    let sums_on = super::tune::upload_parts();
    let n_sub = key.levels as usize * layers as usize;
    let mut sums: Vec<u64> = if sums_on {
        SUB_SUMS.lock().as_ref().and_then(|m| m.get(&key).cloned()).filter(|v| v.len() == n_sub).unwrap_or_else(|| vec![SUB_NONE; n_sub])
    } else {
        Vec::new()
    };
    let t_query = std::time::Instant::now();
    // A re-upload's candidates are hashed first, on several threads when
    // they are large (one by one, a 1,200-part array's re-upload spent
    // 50 ms here).
    let mut pre_hash: Vec<u64> = Vec::new();
    if sums_on && !first {
        let todo: Vec<(usize, u64, u64)> = (0..n_sub)
            .filter_map(|i| {
                let (mip, layer) = (i / layers as usize, (i % layers as usize) as u32);
                if !candidate(mip, layer) || !mapped(mip, layer) {
                    return None;
                }
                let (s, n) = range(mip, layer);
                Some((i, t.base + s, n))
            })
            .collect();
        let bytes: u64 = todo.iter().map(|x| x.2).sum();
        pre_hash = vec![SUB_NONE; n_sub];
        let threads = if bytes >= 1 << 20 { super::pool::threads() } else { 1 };
        for (i, h) in hash_parts(&todo, threads) {
            pre_hash[i] = h;
        }
    }
    let mut want = vec![false; n_sub];
    let mut use_mapped = vec![false; n_sub];
    let mut end = 0u64;
    for mip in 0..key.levels as usize {
        for layer in 0..layers {
            let i = mip * layers as usize + layer as usize;
            if !candidate(mip, layer) {
                continue;
            }
            if !mapped(mip, layer) {
                want[i] = true;
                if sums_on {
                    sums[i] = SUB_UNMAPPED;
                }
                continue;
            }
            let (s, n) = range(mip, layer);
            // Blocks GPU work wrote through a block view (`gpu_parts`): left
            // as they are while their own guest bytes stay as they were then
            // (guest memory never held them; a write elsewhere in the shared
            // mip-tail block re-uploaded the tail with stale bytes and the
            // title's encoded character textures showed noise, 2026-11-11).
            if let Some(&(_, _, h0)) = keep.iter().find(|k| k.0 as usize == mip && k.1 == layer) {
                use std::sync::atomic::Ordering::Relaxed;
                GPU_PARTS_KEPT[0].fetch_add(1, Relaxed);
                if own_part_hash(&lay, elem, t.base, mip, layer) == h0 {
                    GPU_PARTS_KEPT[1].fetch_add(1, Relaxed);
                    if sums_on && !first && pre_hash.get(i).is_some_and(|&h| h != SUB_NONE) {
                        sums[i] = pre_hash[i];
                    }
                    continue;
                }
                GPU_PARTS_KEPT[2].fetch_add(1, Relaxed);
            }
            // (A first upload hashes its parts after the detiling, on
            // several threads: one by one here it cost as long as
            // detiling a large array.)
            if sums_on && !first {
                let h = pre_hash[i];
                if precise && sums[i] == h {
                    SUB_SAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                sums[i] = h;
            }
            want[i] = true;
            use_mapped[i] = true;
            end = end.max(s + n);
        }
    }
    UPLOAD_SPLIT[3].fetch_add(t_query.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let t_chosen = std::time::Instant::now();
    step_ends(t_chosen, "comparing the parts");
    let wanted = |mip: usize, layer: u32| want[mip * layers as usize + layer as usize];
    if upload_check() {
        let now: Vec<u64> = (0..key.levels as usize)
            .flat_map(|mip| (0..layers).map(move |layer| (mip, layer)))
            .map(|(mip, layer)| {
                let (s, n) = range(mip, layer);
                if mapped(mip, layer) { hash_bytes(t.base + s, n as usize) } else { SUB_UNMAPPED }
            })
            .collect();
        let mut g = SUB_HASHES.lock();
        let map = g.get_or_insert_with(HashMap::default);
        if let (true, Some((at, prev))) = (precise, map.get(&key)) {
            for (i, (&a, &b)) in prev.iter().zip(&now).enumerate() {
                let (mip, layer) = (i / layers as usize, (i % layers as usize) as u32);
                if wanted(mip, layer) && a != SUB_UNMAPPED && b != SUB_UNMAPPED {
                    // Uploaded again: did its bytes change?
                    SUB_CHECKS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if a == b {
                        SUB_CHECKS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if wanted(mip, layer) || b == SUB_UNMAPPED {
                    continue;
                }
                // Written since this upload's take: uploaded next time.
                let (s, n) = range(mip, layer);
                if region.is_some_and(|r| super::track::pending_overlaps(r, t.base + s, n)) {
                    continue;
                }
                SUB_CHECKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if a != b && SUB_CHECKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    let ev = super::track::events_since(t.base + s, n, *at);
                    let takes = region.map(|r| super::track::takes_since(r, *at)).unwrap_or_default();
                    crate::warn!(
                        "upload check: texture {:#x} {}x{}x{} mip {mip} layer {layer} ({:#x}+{n:#x}): changed although no written range overlaps it (ranges {only:x?}); last upload {} ms ago; writes noted on it since: {}; region {region:?} taken since: {}",
                        t.base, key.width, key.height, layers, t.base + s, at.elapsed().as_millis(), if ev.is_empty() { "none".to_string() } else { ev.join("; ") }, takes.join(" | ")
                    );
                }
            }
        }
        map.insert(key, (std::time::Instant::now(), now));
    }
    if end == 0 && precise {
        // Nothing mapped changed.
        if sums_on {
            SUB_SUMS.lock().get_or_insert_with(HashMap::default).insert(key, sums);
        }
        PART_UPLOADS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PART_UPLOADS[2].fetch_add(key.levels as u64 * layers as u64, std::sync::atomic::Ordering::Relaxed);
        return Ok(Chose::Done((t.base, size)));
    }
    if end == 0 && !first {
        return Err(format!("texture {:#x}+{size:#x} not mapped", t.base));
    }
    // Detiling reads only mapped regions (holes between them are not read).
    let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, end as usize) };
    let mut skipped = 0;
    // Every wanted, mapped (mip, layer) is detiled straight into the
    // staging buffer at its offset (sizes first: no intermediate copies,
    // which took as long as the detiling, FINDINGS.md 2026-10-23);
    // unmapped ones of a first upload copy from one shared zero area at
    // the end.
    let mut regions = Vec::new();
    let mut zeroed: Vec<(usize, u32, usize)> = Vec::new();
    let mut parts: Vec<(usize, u32, usize, usize)> = Vec::new();
    let mut total = 0usize;
    let (mut parts_done, mut parts_left) = (0u64, 0u64);
    for mip in 0..key.levels as usize {
        for layer in 0..layers {
            if !wanted(mip, layer) {
                parts_left += 1;
                continue;
            }
            parts_done += 1;
            if !use_mapped[mip * layers as usize + layer as usize] {
                skipped += 1;
                if first {
                    let m = &lay.mips[mip];
                    let bytes = m.width as usize * m.height as usize * elem as usize;
                    zeroed.push((mip, layer, bytes));
                }
                continue;
            }
            let m = &lay.mips[mip];
            let len = m.width as usize * m.height as usize * elem as usize;
            let off = total as u64;
            parts.push((mip, layer, total, len));
            total += len;
            regions.push(part_region(&lay, block, mip, layer, off));
        }
    }
    if regions.is_empty() && zeroed.is_empty() {
        return Err(format!("texture {:#x}+{size:#x}: no mip mapped", t.base));
    }
    if zero_census() && !first {
        use std::sync::atomic::Ordering::Relaxed;
        let cause = (REUPLOAD_CAUSE.with(|c| c.get()) as usize).min(6);
        for &(mip, layer, _, len) in &parts {
            let (s, n) = range(mip, layer);
            let zero = ((s + n) as usize) <= src.len() && src[s as usize..(s + n) as usize].chunks(8).all(|c| c.iter().all(|&b| b == 0));
            ZERO_CENSUS[cause][0].fetch_add(1, Relaxed);
            ZERO_CENSUS[cause][2].fetch_add(len as u64, Relaxed);
            if zero {
                ZERO_CENSUS[cause][1].fetch_add(1, Relaxed);
                ZERO_CENSUS[cause][3].fetch_add(len as u64, Relaxed);
            }
        }
    }
    let zero_len = zeroed.iter().map(|z| z.2).max().unwrap_or(0);
    let (detiled, zero_off) = (total, total);
    total += zero_len;
    Ok(Chose::Parts(Chosen { lay, layers, elem, block, size, precise, held, gpu, windows, readers, sums_on, sums, end, regions, zeroed, parts, total, zero_len, zero_off, detiled, skipped, parts_done, parts_left, t_detile, t_table, t_locked, t_chosen, take_ms, t_start, c4_ms }))
}

/// What detiling (mip, layer)s of a 2D (array) texture on the GPU takes, wherever their tiled
/// bytes come from (`detile_plan`): they are copied packed into one buffer, detiled into rows in
/// another and copied from there into the image.
pub(super) struct DetilePlan {
    /// The tiled bytes: (guest address, bytes, offset in the tiled buffer).
    tiled: Vec<(u64, u64, u64)>,
    /// Bytes of the tiled buffer and of the rows' buffer.
    t_total: u64,
    l_total: u64,
    /// Each part's rows (offset in the rows' buffer).
    l_at: Vec<u64>,
    /// The zero area in the rows' buffer (offset, bytes).
    zero: (u64, u64),
    /// The rows' copies into the image.
    regions: Vec<hal::BufferImageCopy>,
    /// Each part's dispatch: push constants and groups.
    dispatches: Vec<(Vec<u8>, u32, u32)>,
    /// Bytes detiled.
    detiled: u64,
}

impl DetilePlan {
    /// The bytes from `base` on that the detiling reads, when its packed tiled bytes lie just as
    /// they do from `base` on in guest memory (whole textures' do): it can read them in place.
    fn in_place(&self, base: u64) -> Option<u64> {
        self.tiled.iter().all(|&(g, _, o)| g.checked_sub(base) == Some(o)).then(|| self.tiled.iter().map(|&(_, n, o)| o + n).max()).flatten()
    }

    /// Records the detiling and the copy into `image`, the tiled bytes being in `tb`
    /// (written by transfers), the rows going to `lb`.
    /// With `args`, each dispatch takes its groups from there (12 bytes each, in order): the rows
    /// of one with none stay what they were.
    fn record(&self, cmd: hal::CmdBuffer, pipe: &DetilePipe, tb: hal::BufferRange, lb: hal::Buffer, image: hal::Image, args: Option<(hal::Buffer, u64)>, checked: impl FnOnce(hal::CmdBuffer)) {
        if self.zero.1 > 0 {
            hal::Cmd::raw(cmd).fill_buffer(lb, self.zero.0, self.zero.1, 0);
        }
        let m = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::SHADER_READ | hal::Access::SHADER_WRITE);
        hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::COMPUTE, &[m], &[]);
        hal::Cmd::raw(cmd).bind_pipeline(hal::BindPoint::Compute, pipe.pipeline);
        let bufs = [(0, hal::DescKind::StorageBuffer, tb), (1, hal::DescKind::StorageBuffer, hal::buffer_range(lb, 0, hal::WHOLE_SIZE))];
        hal::Cmd::raw(cmd).push_bindings(hal::BindPoint::Compute, pipe.layout, &bufs, &[]);
        for (i, (pc, gx, gy)) in self.dispatches.iter().enumerate() {
            hal::Cmd::raw(cmd).push_constants(pipe.layout, hal::ShaderStages::COMPUTE, 0, pc);
            match args {
                Some((buf, at)) => hal::Cmd::raw(cmd).dispatch_indirect(buf, at + 12 * i as u64),
                None => hal::Cmd::raw(cmd).dispatch(*gx, *gy, 1),
            }
        }
        let m = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE | hal::Access::TRANSFER_WRITE, hal::Access::TRANSFER_READ);
        hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE | hal::Stages::TRANSFER, hal::Stages::TRANSFER, &[m], &[]);
        checked(cmd);
        hal::Cmd::raw(cmd).copy_buffer_to_image(lb, image, hal::Layout::General, &self.regions);
        let a = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
        hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[a], &[]);
    }
}

/// The copy of a part's rows at `offset` of a buffer into its (mip, layer).
fn part_region(lay: &tiling::Layout, block: bool, mip: usize, layer: u32, offset: u64) -> hal::BufferImageCopy {
    let m = &lay.mips[mip];
    hal::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(if block { m.width * 4 } else { m.width })
        .buffer_image_height(if block { m.height * 4 } else { m.height })
        .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: mip as u32, base_array_layer: layer, layer_count: 1 })
        .image_extent(hal::Extent3D { width: m.texel_w, height: m.texel_h, depth: 1 })
}

/// The plan for `parts` ((mip, layer, _, bytes of rows)) of the texture at `base`, and for its
/// `zeroed` ones, filled with zeros. Err: no swizzle pattern, or too large.
fn detile_plan(lay: &tiling::Layout, base: u64, block: bool, parts: &[(usize, u32, usize, usize)], zeroed: &[(usize, u32, usize)], range: &dyn Fn(usize, u32) -> (u64, u64)) -> Result<DetilePlan, String> {
    use rdna::kernels::{DETILE_LOCAL_SIZE, DETILE_PC_WORDS};
    let pat = tiling::pattern(lay.sw, lay.elem_log2).ok_or("no swizzle pattern")?;
    let mut masks = [0u32; 16];
    for (i, m) in masks.iter_mut().enumerate().take(lay.block_log2 as usize) {
        *m = (pat[i] & 0xFFFF) as u32 | (((pat[i] >> 16) & 0xFFFF) as u32) << 16;
    }
    // The parts' tiled bytes, packed (a layer's mip-tail mips share its
    // tail block).
    let mut tiled: Vec<(u64, u64, u64)> = Vec::new();
    let mut t_of: HashMap<u64, u64> = HashMap::default();
    let mut t_total = 0u64;
    let mut src_at = Vec::with_capacity(parts.len());
    for &(mip, layer, _, _) in parts {
        let (s, n) = range(mip, layer);
        let at = match t_of.get(&s) {
            Some(&at) => at,
            None => {
                let at = t_total;
                tiled.push((base + s, n, at));
                t_of.insert(s, at);
                t_total = (t_total + n).next_multiple_of(256);
                at
            }
        };
        src_at.push(at);
    }
    if t_total > u32::MAX as u64 {
        return Err(format!("{t_total} tiled bytes"));
    }
    // Packed rows at 16-byte offsets (whole dwords per part whatever the
    // element size), then the zero area.
    let mut l_at = Vec::with_capacity(parts.len());
    let mut l_total = 0u64;
    for &(_, _, _, len) in parts {
        l_at.push(l_total);
        l_total = (l_total + len as u64).next_multiple_of(16);
    }
    let zero_len = zeroed.iter().map(|z| z.2 as u64).max().unwrap_or(0).next_multiple_of(16);
    let zero_at = l_total;
    l_total += zero_len;
    let mut regions: Vec<hal::BufferImageCopy> = parts.iter().zip(&l_at).map(|(&(mip, layer, _, _), &o)| part_region(lay, block, mip, layer, o)).collect();
    regions.extend(zeroed.iter().map(|&(mip, layer, _)| part_region(lay, block, mip, layer, zero_at)));
    // Each part's dispatch: its push constants and grid.
    let (lw, lh) = (lay.block_w.trailing_zeros(), lay.block_h.trailing_zeros());
    let mut dispatches: Vec<(Vec<u8>, u32, u32)> = Vec::with_capacity(parts.len());
    let mut detiled = 0u64;
    for (i, &(mip, _, _, len)) in parts.iter().enumerate() {
        let m = &lay.mips[mip];
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        let count = (len as u64).div_ceil(4);
        let groups = count.div_ceil(DETILE_LOCAL_SIZE as u64).max(1);
        let gx = groups.min(65535);
        let gy = groups.div_ceil(gx);
        let mut pc = [0u32; DETILE_PC_WORDS];
        pc[0] = src_at[i] as u32;
        pc[1] = (l_at[i] / 4) as u32;
        pc[2] = m.width;
        pc[3] = m.height;
        pc[4] = tx;
        pc[5] = ty;
        pc[6] = (m.pitch / lay.block_w).max(1);
        pc[7] = lay.block_log2 | lw << 8 | lh << 16 | lay.elem_log2 << 24;
        pc[8] = count as u32;
        pc[9] = (gx * DETILE_LOCAL_SIZE as u64) as u32;
        pc[10] = t_total as u32;
        pc[12..28].copy_from_slice(&masks);
        dispatches.push((pc.iter().flat_map(|w| w.to_le_bytes()).collect(), gx as u32, gy as u32));
        detiled += len as u64;
    }
    Ok(DetilePlan { tiled, t_total, l_total, l_at, zero: (zero_at, zero_len), regions, dispatches, detiled })
}

/// `DS_RELOAD_IN_PLACE=0`: a reload in the command stream copies the tiled bytes before it detiles
/// them, as before 2026-12-17.
fn reload_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RELOAD_IN_PLACE").ok().as_deref() != Some("0"))
}

/// Reloads in the command stream, by image (base, size, format), what asked for it, and whether
/// marked writes alone covered it: [count, bytes each].
type ReloadsBy = std::collections::BTreeMap<(u64, u32, u32, String, &'static str, bool), [u64; 2]>;
static RELOADS_BY: parking_lot::Mutex<ReloadsBy> = parking_lot::Mutex::new(ReloadsBy::new());

/// Reloads by dispatches alone (`GpuReload::record_stored`).
static RELOADS_STORED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The images reloaded most in the command stream, by bytes.
fn reloads_line() -> String {
    let g = RELOADS_BY.lock();
    let mut v: Vec<_> = g.iter().collect();
    v.sort_by_key(|(_, c)| std::cmp::Reverse(c[0] * c[1]));
    let by = OVERWRITE_BY.lock();
    let list: Vec<String> = v
        .iter()
        .take(12)
        .map(|((b, w, h, f, site, marked), c)| {
            let (wb, wn) = by.get(b).copied().unwrap_or_default();
            format!("{b:#x} {w}x{h} {f} for a {site}{} {}x {} KiB (last write {wb:#x}+{wn:#x})", if *marked { ", marked writes" } else { "" }, c[0], c[1] >> 10)
        })
        .collect();
    format!("    reloads in the command stream ({} by dispatches alone), most bytes first: {}\n", RELOADS_STORED.load(std::sync::atomic::Ordering::Relaxed), list.join("; "))
}

/// An image whose guest bytes the GPU overwrote, to be given them in the command stream
/// (`Images::gpu_reloads`, `Exec::reload_on_gpu`).
pub(super) struct GpuReload {
    image: hal::Image,
    /// Its guest range.
    pub base: u64,
    pub size: u64,
    plan: DetilePlan,
    /// Only marked writes covered it: the counters of its pages written back with their sum
    /// before those writes (`WrittenWatch::counters`). It stands unless one changed.
    unless_unwritten: Option<(hal::Buffer, u64, u32, u32)>,
    /// With that: how its rows are stored into it by a shader (`rdna::kernels::rows_to_image`).
    store: Option<RowsStore>,
}

/// A whole image of one level and layer as `rows_to_image` writes it.
#[derive(Clone, Copy)]
struct RowsStore {
    view: hal::ImageView,
    width: u32,
    height: u32,
    /// Texels of a row in the buffer.
    stride: u32,
    elem_log2: u32,
}

impl RowsStore {
    fn groups(&self) -> [u32; 2] {
        [self.width, self.height].map(|n| n.div_ceil(rdna::kernels::ROWS_LOCAL_SIZE))
    }
}

/// `DS_RELOAD_STORE=0`: a reload left out by its gate still copies the image out and back, as
/// before 2026-12-17.
fn reload_store() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RELOAD_STORE").ok().as_deref() != Some("0"))
}

/// The storage format that takes a texel of 1 << `elem_log2` bytes as it is.
fn bits_format(elem_log2: u32) -> Option<hal::Format> {
    Some(match elem_log2 {
        0 => hal::Format::R8_UINT,
        1 => hal::Format::R16_UINT,
        2 => hal::Format::R32_UINT,
        3 => hal::Format::R32G32_UINT,
        4 => hal::Format::R32G32B32A32_UINT,
        _ => return None,
    })
}

/// The pipeline of `rdna::kernels::rows_to_image` (push descriptors: the rows, the image).
fn rows_pipe() -> Result<&'static DetilePipe, String> {
    static PIPE: std::sync::OnceLock<Result<DetilePipe, String>> = std::sync::OnceLock::new();
    PIPE.get_or_init(|| {
        let mut bindings = hal::kernel_storage_bindings(2);
        bindings[1].kind = hal::DescKind::StorageImage;
        let set_layout = hal::create_bind_layout(&bindings, true).map_err(|e| format!("rows {e}"))?;
        let layout = hal::create_pipeline_layout(Some(set_layout), &[hal::PushRange { stages: hal::ShaderStages::COMPUTE, offset: 0, size: 4 * rdna::kernels::ROWS_PC_WORDS as u32 }]).map_err(|e| format!("rows {e}"))?;
        let code = rdna::kernels::rows_to_image();
        let pipeline = hal::create_compute_pipeline(&hal::ComputeDesc { spirv: &code, layout, subgroup32: false, dispatch_base: false, store: None }).map_err(|e| format!("rows {e}"))?;
        Ok(DetilePipe { pipeline, layout })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

impl GpuReload {
    /// Whether the batch's write-back must run first (its counters are looked at).
    pub fn wants_write_back(&self) -> bool {
        self.unless_unwritten.is_some()
    }

    /// Bytes of the gate's buffer (`rdna::kernels::changed_gate`).
    pub fn gate_size(&self) -> u64 {
        self.unless_unwritten.map_or(0, |g| 4 * (rdna::kernels::GATE_COUNTERS_AT + g.2) as u64)
    }

    /// Records the gate into `gb`: the detiling's dispatches get their groups when a counter
    /// changed, else none, and the rows begin as the image's own. With `store` the storing of the
    /// rows is one more of those dispatches, and nothing is copied. Returns where the groups are.
    fn record_gate(&self, cmd: hal::CmdBuffer, store: Option<RowsStore>, (counters, at, n, sum): (hal::Buffer, u64, u32, u32), gb: hal::Buffer, lb: hal::Buffer) -> Result<(hal::Buffer, u64), String> {
        use rdna::kernels::{GATE_COUNTERS_AT, GATE_LOCAL_SIZE, GATE_OPEN_AT, GATE_WANTED_AT};
        let pipe = gate_pipe()?;
        let store = store.map(|s| s.groups()).map(|[x, y]| [x, y, 1]);
        let wanted: Vec<u8> = self.plan.dispatches.iter().map(|d| [d.1, d.2, 1]).chain(store).flatten().flat_map(|w| w.to_le_bytes()).collect();
        let c = hal::Cmd::raw(cmd);
        if store.is_none() {
            c.copy_image_to_buffer(self.image, hal::Layout::General, lb, &self.plan.regions);
        }
        c.fill_buffer(gb, 0, 4 * GATE_WANTED_AT as u64, 0);
        c.update_buffer(gb, 4 * GATE_WANTED_AT as u64, &wanted);
        c.fill_buffer(gb, 4 * GATE_OPEN_AT as u64, wanted.len() as u64, 0);
        c.copy_buffer(counters, gb, &[hal::BufferCopy { src_offset: at, dst_offset: 4 * GATE_COUNTERS_AT as u64, size: 4 * n as u64 }]);
        let m = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::SHADER_READ | hal::Access::SHADER_WRITE);
        c.barrier(hal::Stages::TRANSFER, hal::Stages::COMPUTE, &[m], &[]);
        c.bind_pipeline(hal::BindPoint::Compute, pipe.pipeline);
        c.push_bindings(hal::BindPoint::Compute, pipe.layout, &[(0, hal::DescKind::StorageBuffer, hal::buffer_range(gb, 0, hal::WHOLE_SIZE))], &[]);
        for pc in [[0, n, sum], [1, wanted.len() as u32 / 4, sum]] {
            let bytes: Vec<u8> = pc.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
            c.push_constants(pipe.layout, hal::ShaderStages::COMPUTE, 0, &bytes);
            c.dispatch(pc[1].div_ceil(GATE_LOCAL_SIZE), 1, 1);
            let m = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE, hal::Access::SHADER_READ | hal::Access::SHADER_WRITE | hal::Access::MEMORY_READ);
            c.barrier(hal::Stages::COMPUTE, hal::Stages::COMPUTE | hal::Stages::DRAW_INDIRECT, &[m], &[]);
        }
        Ok((gb, 4 * GATE_OPEN_AT as u64))
    }

    /// Bytes its tiled data and its rows take.
    pub fn buffer_sizes(&self) -> (u64, u64) {
        (self.plan.t_total.max(256), self.plan.l_total.max(16))
    }

    /// Records the reload: the image's tiled bytes from `src` (`at`: where `base` lies in it),
    /// detiled through `tb` and `lb`, `gb` being the gate's (`gate_size`). The caller ordered it
    /// after the writers (and their write-back, `wants_write_back`); all later work follows it.
    /// Returns the pipeline it leaves bound.
    pub fn record(&self, cmd: hal::CmdBuffer, src: hal::Buffer, at: u64, [tb, lb, gb]: [hal::Buffer; 3]) -> Result<hal::Pipeline, String> {
        let pipe = detile_pipe()?;
        hal::checkpoint(cmd, hal::mark::UPLOAD, self.base);
        // (Read where they are: a gate left closed then reads nothing either.)
        let there = self.plan.in_place(self.base).filter(|&n| reload_in_place() && at % hal::caps().min_storage_align.max(4) == 0 && n % 4 == 0 && n <= self.size).map(|n| hal::buffer_range(src, at, n));
        if let (Some(g), Some(store), Some(tiled)) = (self.unless_unwritten, self.store, there) {
            return self.record_stored(cmd, pipe, tiled, g, store, gb, lb);
        }
        upload_barrier(cmd, self.image, false);
        let args = match self.unless_unwritten {
            Some(g) => Some(self.record_gate(cmd, None, g, gb, lb)?),
            None => None,
        };
        let tiled = match there {
            Some(r) => r,
            None => {
                let copies: Vec<hal::BufferCopy> = self.plan.tiled.iter().map(|&(g, n, o)| hal::BufferCopy { src_offset: at + (g - self.base), dst_offset: o, size: n }).collect();
                hal::Cmd::raw(cmd).copy_buffer(src, tb, &copies);
                hal::buffer_range(tb, 0, hal::WHOLE_SIZE)
            }
        };
        self.plan.record(cmd, pipe, tiled, lb, self.image, args, |_| {});
        Ok(pipe.pipeline)
    }

    /// `record` behind a gate, by dispatches alone: closed, it moves no texel.
    #[allow(clippy::too_many_arguments)]
    fn record_stored(&self, cmd: hal::CmdBuffer, pipe: &DetilePipe, tiled: hal::BufferRange, gate: (hal::Buffer, u64, u32, u32), store: RowsStore, gb: hal::Buffer, lb: hal::Buffer) -> Result<hal::Pipeline, String> {
        let rows = rows_pipe()?;
        let (args, args_at) = self.record_gate(cmd, Some(store), gate, gb, lb)?;
        let c = hal::Cmd::raw(cmd);
        let lb = hal::buffer_range(lb, 0, hal::WHOLE_SIZE);
        c.bind_pipeline(hal::BindPoint::Compute, pipe.pipeline);
        c.push_bindings(hal::BindPoint::Compute, pipe.layout, &[(0, hal::DescKind::StorageBuffer, tiled), (1, hal::DescKind::StorageBuffer, lb)], &[]);
        for (i, (pc, _, _)) in self.plan.dispatches.iter().enumerate() {
            c.push_constants(pipe.layout, hal::ShaderStages::COMPUTE, 0, pc);
            c.dispatch_indirect(args, args_at + 12 * i as u64);
        }
        let m = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE, hal::Access::SHADER_READ);
        let b = hal::ImageBarrier::new(self.image, hal::Subresources::COLOR, hal::Layout::General, hal::Layout::General).access(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::SHADER_WRITE);
        c.barrier(hal::Stages::ALL, hal::Stages::COMPUTE, &[m], &[b]);
        c.bind_pipeline(hal::BindPoint::Compute, rows.pipeline);
        c.push_bindings(hal::BindPoint::Compute, rows.layout, &[(0, hal::DescKind::StorageBuffer, lb)], &[(1, hal::DescKind::StorageImage, &[hal::image_binding(store.view)])]);
        let pc: Vec<u8> = [store.width, store.height, store.stride, store.elem_log2].iter().flat_map(|w| w.to_le_bytes()).collect();
        c.push_constants(rows.layout, hal::ShaderStages::COMPUTE, 0, &pc);
        c.dispatch_indirect(args, args_at + 12 * self.plan.dispatches.len() as u64);
        let m = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
        c.barrier(hal::Stages::COMPUTE, hal::Stages::ALL, &[m], &[]);
        RELOADS_STORED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(rows.pipeline)
    }
}

/// Detiles the chosen (mip, layer)s of `src` straight into `dst` at their
/// offsets (`Chosen::parts`).
fn detile_parts(lay: &tiling::Layout, src: &[u8], parts: &[(usize, u32, usize, usize)], dst: &mut [u8]) {
    // Parts of under 1 MiB (array layers, small mips) are detiled on
    // several threads at once (`detile_into` splits larger ones itself):
    // a 360-layer array of 288 KiB layers took 91 ms one part at a time.
    let small: Vec<(usize, u32, usize, usize)> = parts.iter().copied().filter(|p| p.3 < 1 << 20).collect();
    let small_bytes: usize = small.iter().map(|p| p.3).sum();
    for &(mip, layer, off, len) in parts {
        if len >= 1 << 20 || small_bytes < 1 << 20 {
            lay.detile_into(src, mip, layer, &mut dst[off..off + len]);
        }
    }
    if small_bytes >= 1 << 20 {
        let threads = super::pool::threads();
        // Disjoint destination slices, handed out in order of offset.
        let mut rest: &mut [u8] = &mut dst[..];
        let mut base = 0usize;
        let mut jobs: Vec<Vec<(usize, u32, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
        let mut sorted = small;
        sorted.sort_by_key(|p| p.2);
        for (k, &(mip, layer, off, len)) in sorted.iter().enumerate() {
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(off - base);
            let (mine, after) = tail.split_at_mut(len);
            rest = after;
            base = off + len;
            jobs[k % threads].push((mip, layer, mine));
        }
        let jobs: Vec<parking_lot::Mutex<Vec<(usize, u32, &mut [u8])>>> = jobs.into_iter().map(parking_lot::Mutex::new).collect();
        super::pool::for_each(jobs.len(), &|k| {
            for (mip, layer, out) in jobs[k].lock().iter_mut() {
                lay.detile_into(src, *mip, *layer, out);
            }
        });
    }
}

/// The barrier before an upload into `image`'s colour levels: a first upload starts from
/// UNDEFINED; a re-upload keeps the layout and waits for earlier work using the image.
fn upload_barrier(cmd: hal::CmdBuffer, image: hal::Image, first: bool) {
    let old = if first { hal::Layout::Undefined } else { hal::Layout::General };
    let b = hal::ImageBarrier::new(image, hal::Subresources::COLOR, old, hal::Layout::General)
        .access(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[], &[b]);
}

/// Records an upload's copy of `buf` into `image` (`regions`), with the
/// barriers around it.
fn record_upload(cmd: hal::CmdBuffer, image: hal::Image, first: bool, buf: hal::Buffer, regions: &[hal::BufferImageCopy], base: u64) {
    {
        hal::checkpoint(cmd, hal::mark::UPLOAD, base);
        upload_barrier(cmd, image, first);
        hal::Cmd::raw(cmd).copy_buffer_to_image(buf, image, hal::Layout::General, regions);
        let a = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
        hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[a], &[]);
    }
}

fn partial_residency_note(key: ImageKey, skipped: usize, first: bool) -> String {
    PARTIAL_NOTES[usize::from(!first)].fetch_add(skipped as u64, std::sync::atomic::Ordering::Relaxed);
    format!("partially resident texture: {skipped} (mip, layer) not mapped, {}; image {:#x} {}x{} layers {} levels {} {:?}",
        if first { "zero-filled" } else { "left as they were" }, key.base, key.width, key.height, key.layers, key.levels, key.format)
}
// Counts unavailable subresources reported by upload jobs, not distinct resident textures.
static PARTIAL_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
#[cfg(unix)]
pub fn play_counters() -> [u64; 5] {
    use std::sync::atomic::Ordering::Relaxed;
    [PARTIAL_NOTES[0].load(Relaxed), PARTIAL_NOTES[1].load(Relaxed), GPU_DETILE[2].load(Relaxed),
        GPU_DETILE[5].load(Relaxed), REMAP_UPLOADS.iter().map(|v| v[0].load(Relaxed)).sum()]
}

/// A texture's re-upload left by `refresh` for after the image cache's lock
/// (since 2026-11-01): its write marks taken and re-armed under the lock,
/// its parts chosen and detiled outside it by the thread that took them, its
/// copy recorded and its hashes stored under the lock again
/// (`finish_refreshes`); since 2026-11-02 also a new texture's first upload
/// (`image_for`).
struct RefreshJob {
    key: ImageKey,
    image: hal::Image,
    t: Tsharp,
    region: u32,
    /// The tracked guest range (the hashes').
    range: (u64, u64),
    parts: Option<Vec<(u64, u64)>>,
    all: bool,
    cause: u8,
    remap: Option<(u64, u64, u8)>,
    wait: std::sync::Arc<RefreshWait>,
    /// A new texture's first upload (`image_for`): unmapped (mip, layer)s
    /// zero-filled, the image's first layout, its parts' sums.
    first: bool,
    /// The image's `gpu_parts` when the job was made.
    keep: Vec<(u32, u32, u64)>,
}

/// Set once a deferred re-upload is recorded or dropped: threads that bound
/// its texture meanwhile wait for it after their lock, before their work
/// can be submitted.
#[derive(Default)]
struct RefreshWait {
    done: Mutex<bool>,
    cv: parking_lot::Condvar,
    /// Run by a background worker (`remap_async`): bindings meanwhile use
    /// the image as it is, without waiting.
    background: bool,
}

/// Re-uploads after mapping changes (the title's texture streaming
/// committing or decommitting pages under a texture) prepared and recorded
/// by background workers, bindings meanwhile sampling the image as it was
/// (`DS_REMAP_ASYNC=0`: by the binding thread after its lock, as other
/// re-uploads, the bindings waiting for them). Their number grows with the
/// title's mapping fragmentation over a session.
fn remap_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REMAP_ASYNC").ok().as_deref() != Some("0"))
}

fn remap_supersede() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REMAP_SUPERSEDE").ok().as_deref() == Some("1"))
}

// [obsolete image skipped, newer remap folded into its worker, whole hash omitted].
static REMAP_SUPERSEDE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// None is whole-image coverage. Disjoint ranges, including marks preceding
/// either remap, must all reach choose_2d. Only two bounded takes are merged.
fn merge_remap_parts(older: &mut Option<Vec<(u64, u64)>>, newer: Option<Vec<(u64, u64)>>) {
    match (older.as_mut(), newer) {
        (Some(old), Some(new)) => old.extend(new),
        _ => *older = None,
    }
}

#[test]
fn coalesced_remap_keeps_both_takes() {
    let mut older = Some(vec![(32, 8), (0, 4)]);
    merge_remap_parts(&mut older, Some(vec![(96, 8), (2, 4)]));
    assert_eq!(older.unwrap(), [(32, 8), (0, 4), (96, 8), (2, 4)]);
}

#[test]
fn coalesced_remap_keeps_whole_coverage_in_either_order() {
    for (mut older, newer) in [(None, Some(vec![])), (Some(vec![(4, 4)]), None), (None, None)] {
        merge_remap_parts(&mut older, newer);
        assert_eq!(older, None);
    }
}

/// [handed to the workers, finished, failed, ns run].
static REMAP_BG: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn remap_sender() -> &'static std::sync::mpsc::Sender<RefreshJob> {
    use std::sync::atomic::Ordering::Relaxed;
    static TX: std::sync::OnceLock<std::sync::mpsc::Sender<RefreshJob>> = std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<RefreshJob>();
        let rx = std::sync::Arc::new(Mutex::new(rx));
        for i in 0..2 {
            let rx = rx.clone();
            // (A guest signal stack, as every thread reading guest memory.)
            let _ = crate::thread::spawn_host(&format!("gpu-remap-up{i}"), 8 << 20, Box::new(move || loop {
                let job = match rx.lock().recv() {
                    Ok(j) => j,
                    Err(_) => return,
                };
                let t0 = std::time::Instant::now();
                let r = run_refresh(job);
                REMAP_BG[if r.is_ok() { 1 } else { 2 }].fetch_add(1, Relaxed);
                REMAP_BG[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                if let Err(e) = r {
                    crate::warn!("images: background re-upload after a mapping change: {e}");
                }
            }));
        }
        tx
    })
}

/// Each image's fast-clear metadata as last bound (its address, 0 for none, and the frame), and
/// the images by that address: a write reaching one block asks for the few that share it, hundreds
/// of times a frame.
#[derive(Default)]
struct MetaNow {
    of: HashMap<ImageKey, (u64, u64)>,
    by: HashMap<u64, Vec<ImageKey>>,
}

impl MetaNow {
    fn get(&self, k: &ImageKey) -> Option<&(u64, u64)> {
        self.of.get(k)
    }

    fn contains_key(&self, k: &ImageKey) -> bool {
        self.of.contains_key(k)
    }

    fn insert(&mut self, k: ImageKey, (meta, frame): (u64, u64)) {
        let old = self.of.insert(k, (meta, frame));
        if old.map(|o| o.0) != Some(meta) {
            if let Some((m, _)) = old {
                self.drop_at(m, &k);
            }
            // (Images without any are asked for by no write.)
            if meta != 0 {
                self.by.entry(meta).or_default().push(k);
            }
        }
    }

    fn remove(&mut self, k: &ImageKey) -> Option<(u64, u64)> {
        let old = self.of.remove(k)?;
        self.drop_at(old.0, k);
        Some(old)
    }

    fn drop_at(&mut self, meta: u64, k: &ImageKey) {
        if let Some(v) = self.by.get_mut(&meta) {
            v.retain(|x| x != k);
            if v.is_empty() {
                self.by.remove(&meta);
            }
        }
    }

    /// The images whose metadata is at `meta`.
    fn at(&self, meta: u64) -> &[ImageKey] {
        self.by.get(&meta).map_or(&[], |v| v)
    }
}

impl Images {
    fn queue_background(&mut self, job: RefreshJob, tx: &std::sync::mpsc::Sender<RefreshJob>) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        REMAP_BG[0].fetch_add(1, Relaxed);
        if let Err(std::sync::mpsc::SendError(job)) = tx.send(job) {
            // refresh installed this wait under the image lock, which we still hold.
            // Restore the consumed dirty mark so the next bind retries the upload.
            self.refreshing.remove(&job.key);
            super::track::force_dirty(job.region);
            *job.wait.done.lock() = true;
            job.wait.cv.notify_all();
            REMAP_BG[2].fetch_add(1, Relaxed);
            return Err("background refresh queue disconnected".into());
        }
        Ok(())
    }
}

/// A deferred re-upload detiled into a staging buffer of its own: the copy
/// its commit records (None: nothing mapped changed), the texture's size,
/// the cache's messages.
struct Prepared {
    copy: Option<(Staging, Vec<hal::BufferImageCopy>, usize)>,
    size: u64,
    notes: Vec<String>,
}

thread_local! {
    /// This thread's refreshes may leave their re-uploads to
    /// `finish_refreshes` (`Exec::bind_stage`).
    static REFRESH_DEFER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Re-uploads this thread left for after the lock.
    static REFRESH_JOBS: std::cell::RefCell<Vec<RefreshJob>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Deferred re-uploads (another thread's, or its own) of textures this
    /// thread bound meanwhile.
    static REFRESH_WAITS: std::cell::RefCell<Vec<std::sync::Arc<RefreshWait>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Deferred re-uploads (`RefreshJob`): [left for after the lock,
/// recorded, dropped (the image gone or GPU-written meanwhile), bindings
/// that waited for one, ns outside the lock, ns of those waits].
static REFRESH_OUT: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// First uploads left for after the lock (`image_for`):
/// [deferred, recorded, dropped (the image replaced or evicted meanwhile),
/// failed, ns outside the lock].
static FIRST_OUT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Whether a re-upload of `key` detiles on the CPU into the upload command
/// buffer the uploads share, as one left for after the lock does: 2D,
/// smaller than `tune gpu_detile` MiB, `tune upload_batch`.
fn reupload_on_cpu(key: &ImageKey, t: &Tsharp) -> bool {
    if key.ty3d || is_rgb32(t.format) || !super::tune::upload_batch() {
        return false;
    }
    let Some(el) = elem_log2(t.format) else { return false };
    let Some(lay) = tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)) else { return false };
    match super::tune::gpu_detile() {
        0 => true,
        n => lay.size(key.layers) < n << 20 || tiling::pattern(lay.sw, lay.elem_log2).is_none(),
    }
}

/// Lets this thread's texture refreshes leave their re-uploads to
/// `finish_refreshes` (`Exec::bind_stage`, around its lock for a stage's
/// images).
pub fn defer_refreshes() {
    REFRESH_DEFER.with(|d| d.set(true));
}

/// After the lock: this thread's deferred re-uploads (chosen and detiled
/// outside it, recorded under it), then its waits for those of other
/// threads whose textures it bound meanwhile; its own come first, so no two
/// threads wait for each other. The first error, as `refresh` returned it.
pub fn finish_refreshes() -> Result<(), String> {
    use std::sync::atomic::Ordering::Relaxed;
    REFRESH_DEFER.with(|d| d.set(false));
    let jobs = REFRESH_JOBS.with(|j| std::mem::take(&mut *j.borrow_mut()));
    let mut err = None;
    for job in jobs {
        if let Err(e) = run_refresh(job) {
            err.get_or_insert(e);
        }
    }
    let waits = REFRESH_WAITS.with(|w| std::mem::take(&mut *w.borrow_mut()));
    for w in waits {
        let t0 = std::time::Instant::now();
        let mut g = w.done.lock();
        while !*g {
            if w.cv.wait_for(&mut g, std::time::Duration::from_secs(5)).timed_out() && !*g {
                crate::warn!("images: waited 5 s for another thread's re-upload of a texture this one bound; going on");
                break;
            }
        }
        REFRESH_OUT[5].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// One deferred re-upload: prepared outside the lock, committed under it.
/// The title's streamed texture chunks completed (`engine::tex_chunk_hook`,
/// `DS_TEX_STREAM=1`): their guest ranges and when, the last STREAM_KEEP.
static STREAMED: Mutex<std::collections::VecDeque<(u64, u64, std::time::Instant)>> = Mutex::new(std::collections::VecDeque::new());
const STREAM_KEEP: usize = 8192;
/// [chunks, bytes]; the uploads made where a binding needs them by how long
/// before them a chunk over their range completed: [first uploads, re-uploads]
/// x [< 1 ms, 1-5, 5-20, 20-100, 100-1000, 1 s or more, none], with their
/// ns of upload time.
static STREAM_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static STREAM_UPLOADS: [[[std::sync::atomic::AtomicU64; 2]; 7]; 2] = [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 7] }; 2];

/// A streamed texture chunk's guest range holds its final data now.
pub fn stream_chunk_done(a: u64, n: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    STREAM_STATS[0].fetch_add(1, Relaxed);
    STREAM_STATS[1].fetch_add(n, Relaxed);
    let mut g = STREAMED.lock();
    if g.len() >= STREAM_KEEP {
        g.pop_front();
    }
    g.push_back((a, a + n, std::time::Instant::now()));
}

/// The census of an upload of guest [a, a+n) taking `ns` (`run_refresh`).
fn stream_census(first: bool, a: u64, n: u64, ns: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if STREAM_STATS[0].load(Relaxed) == 0 {
        return;
    }
    let age = {
        let g = STREAMED.lock();
        g.iter().rev().find(|e| e.0 < a + n && a < e.1).map(|e| e.2.elapsed())
    };
    let k = match age.map(|d| d.as_micros()) {
        Some(us) if us < 1_000 => 0,
        Some(us) if us < 5_000 => 1,
        Some(us) if us < 20_000 => 2,
        Some(us) if us < 100_000 => 3,
        Some(us) if us < 1_000_000 => 4,
        Some(_) => 5,
        None => 6,
    };
    let s = &STREAM_UPLOADS[!first as usize][k];
    s[0].fetch_add(1, Relaxed);
    s[1].fetch_add(ns, Relaxed);
}

/// The texture streaming census's line ("" before a chunk).
pub fn stream_status() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let chunks = STREAM_STATS[0].load(Relaxed);
    if chunks == 0 {
        return String::new();
    }
    let names = ["< 1 ms", "1-5 ms", "5-20 ms", "20-100 ms", "0.1-1 s", "1 s or more", "none"];
    let part = |w: usize| -> String {
        names.iter().enumerate().map(|(k, n)| {
            let s = &STREAM_UPLOADS[w][k];
            format!("{n} {} ({:.0} ms)", s[0].load(Relaxed), s[1].load(Relaxed) as f64 / 1e6)
        }).collect::<Vec<_>>().join(", ")
    };
    format!(
        "    texture streaming (`DS_TEX_STREAM`): {chunks} chunks completed ({} MiB); uploads where a binding needed them by how long before a chunk over their range completed: first uploads {}; re-uploads {}
",
        STREAM_STATS[1].load(Relaxed) >> 20,
        part(0),
        part(1)
    )
}

fn run_refresh(mut job: RefreshJob) -> Result<(), String> {
    use std::sync::atomic::Ordering::Relaxed;
    let t0 = std::time::Instant::now();
    steps_begin(t0);
    let supersede = job.wait.background && remap_supersede();
    let mut coalesced = false;
    if supersede {
        let obsolete = with(|im| {
            if let Some(img) = im.map.get(&job.key).filter(|i| i.image == job.image && i.source == Some(job.region) && !i.gpu_written) {
                if let Some((super::track::Why::Remap(b, n, op), newer)) = super::track::take_pending_remap(job.region) {
                    merge_remap_parts(&mut job.parts, newer);
                    job.keep.clone_from(&img.gpu_parts);
                    job.remap = Some((b, n, op));
                    job.cause = if op == 0 { 1 } else { 2 };
                    super::track::rearm(job.region);
                    REMAP_SUPERSEDE[1].fetch_add(1, Relaxed);
                    coalesced = true;
                }
                return false;
            }
            if im.refreshing.get(&job.key).is_some_and(|w| std::sync::Arc::ptr_eq(w, &job.wait)) {
                im.refreshing.remove(&job.key);
            }
            true
        });
        if obsolete {
            REMAP_SUPERSEDE[0].fetch_add(1, Relaxed);
            REFRESH_OUT[2].fetch_add(1, Relaxed);
            *job.wait.done.lock() = true;
            job.wait.cv.notify_all();
            return Ok(());
        }
    }
    step_ends(std::time::Instant::now(), "waiting for the image cache");
    REUPLOAD_CAUSE.with(|c| c.set(job.cause));
    let prepared = prepare_reupload(&job);
    step_ends(std::time::Instant::now(), "the end of the preparation");
    REUPLOAD_CAUSE.with(|c| c.set(0));
    // Hashed once the bytes were read, outside the guest-reader lock (their
    // page checks take the mapping table's).
    // Write-watch scrubbing does not sample image hashes. Invalidate the
    // baseline on commit so later GPU writes or a scrub-mode change recheck.
    // (Not the old hashes kept, nor for every re-upload that copied nothing: parts are also passed
    // over where the GPU wrote or nothing is mapped, so the old ones no longer told what guest
    // memory holds, and the next GPU write nearby uploaded it over the image. GTA VI, 2026-12-19:
    // tiles of garbage over the whole screen, more with time.)
    let no_hash = supersede && super::tune::tex_scrub_mode() == 2 && prepared.as_ref().is_ok_and(|p| p.copy.is_none());
    if no_hash {
        REMAP_SUPERSEDE[2].fetch_add(1, Relaxed);
    }
    let hashes = (prepared.is_ok() && !no_hash).then(|| all_hashes_stepped(job.range.0, job.range.1));
    step_ends(std::time::Instant::now(), "the texture's hash");
    if let Ok(p) = &prepared {
        let (key, n) = (job.key, p.copy.as_ref().map_or(0, |c| c.2));
        super::hitch::note_since(super::hitch::Kind::Upload, t0, || format!("{}x{}x{}{} {:?} {} KiB{}", key.width, key.height, key.layers, if key.ty3d { " 3D" } else { "" }, key.format, n >> 10, steps_text()));
    }
    if zero_census() {
        ZERO_CENSUS[(job.cause as usize).min(6)][4].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
    if job.first {
        FIRST_OUT[4].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    } else {
        let ns = t0.elapsed().as_nanos() as u64;
        REFRESH_OUT[4].fetch_add(ns, Relaxed);
        let c = &REFRESH_CAUSE[(job.cause as usize).min(6)];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(prepared.as_ref().is_ok_and(|p| p.copy.is_none()) as u64, Relaxed);
        c[2].fetch_add(ns, Relaxed);
    }
    stream_census(job.first, job.range.0, job.range.1, t0.elapsed().as_nanos() as u64);
    let r = with(|im| {
        let r = im.commit_refresh(&job, prepared, hashes, t0);
        if coalesced && r.is_err() {
            super::track::force_dirty(job.region);
        }
        r
    });
    *job.wait.done.lock() = true;
    job.wait.cv.notify_all();
    r
}

/// A deferred upload's parts chosen and detiled, without the cache (a
/// re-upload's, or a first upload's with its parts' sums).
fn prepare_reupload(job: &RefreshJob) -> Result<Prepared, String> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut notes = Vec::new();
    let Chosen { lay, layers, elem, size, precise, sums_on, mut sums, end, mut regions, zeroed, parts, total, zero_off, detiled, skipped, parts_done, parts_left, t_detile, readers, block, .. } = match choose_2d(job.key, &job.t, job.parts.as_deref(), job.all, job.first, Some(job.region), false, &job.keep, &mut notes)? {
        Chose::Done((_, size)) => return Ok(Prepared { copy: None, size, notes }),
        Chose::Parts(c) => c,
    };
    let t_alloc0 = std::time::Instant::now();
    let st = staging_take(total as u64)?;
    let src = unsafe { std::slice::from_raw_parts(job.t.base as *const u8, end as usize) };
    let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, total) };
    let t_alloc = std::time::Instant::now();
    step_ends(t_alloc, "getting staging memory");
    detile_parts(&lay, src, &parts, dst);
    to_host_bits(job.t.format, &mut dst[..zero_off]);
    dst[zero_off..].fill(0);
    let t_detiled = std::time::Instant::now();
    step_ends(t_detiled, "detiling");
    // A first upload's sums (for later partial re-uploads), as `upload_inner`
    // makes them.
    if sums_on && job.first {
        let todo: Vec<(usize, u64, u64)> = parts
            .iter()
            .map(|&(mip, layer, _, _)| {
                let (s, n) = part_range(&lay, elem, mip, layer);
                (mip * layers as usize + layer as usize, job.t.base + s, n)
            })
            .collect();
        let threads = if detiled >= 1 << 20 { super::pool::threads() } else { 1 };
        for (i, h) in hash_parts(&todo, threads) {
            sums[i] = h;
        }
    }
    UPLOAD_PHASES[0].fetch_add((t_alloc - t_alloc0).as_nanos() as u64, Relaxed);
    UPLOAD_PHASES[1].fetch_add((t_detiled - t_alloc).as_nanos() as u64, Relaxed);
    UPLOAD_PHASES[2].fetch_add(t_detiled.elapsed().as_nanos() as u64, Relaxed);
    // Guest memory is no longer read.
    drop(readers);
    UPLOAD_SPLIT[0].fetch_add(t_detile.elapsed().as_nanos() as u64, Relaxed);
    DETILED.fetch_add(detiled as u64, Relaxed);
    if sums_on {
        SUB_SUMS.lock().get_or_insert_with(HashMap::default).insert(job.key, sums);
    }
    if precise {
        PART_UPLOADS[0].fetch_add(1, Relaxed);
        PART_UPLOADS[1].fetch_add(parts_done, Relaxed);
        PART_UPLOADS[2].fetch_add(parts_left, Relaxed);
        PART_UPLOADS[3].fetch_add(detiled as u64, Relaxed);
    }
    push_zero_regions(&lay, block, zero_off as u64, &zeroed, &mut regions);
    if skipped > 0 {
        notes.push(partial_residency_note(job.key, skipped, job.first));
    }
    Ok(Prepared { copy: Some((st, regions, total)), size, notes })
}

/// The copies of a first upload's unmapped (mip, layer)s from the zero area
/// at `off` in its staging buffer.
fn push_zero_regions(lay: &tiling::Layout, block: bool, off: u64, zeroed: &[(usize, u32, usize)], regions: &mut Vec<hal::BufferImageCopy>) {
    for &(mip, layer, _) in zeroed {
        let m = &lay.mips[mip];
        regions.push(
            hal::BufferImageCopy::default()
                .buffer_offset(off)
                .buffer_row_length(if block { m.width * 4 } else { m.width })
                .buffer_image_height(if block { m.height * 4 } else { m.height })
                .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: mip as u32, base_array_layer: layer, layer_count: 1 })
                .image_extent(hal::Extent3D { width: m.texel_w, height: m.texel_h, depth: 1 }),
        );
    }
}

struct CacheTiming {
    requested: i64,
    acquired: i64,
    site: &'static std::panic::Location<'static>,
}

impl CacheTiming {
    #[track_caller]
    fn acquired(requested: Option<i64>) -> Option<Self> {
        let requested = requested?;
        Some(Self { requested, acquired: super::timeline::now(), site: std::panic::Location::caller() })
    }

    // Sample while the guard is live, then publish after unlocking.
    fn releasing(self, images: usize) -> impl FnOnce() {
        let released = super::timeline::now();
        move || {
            let site = self.site;
            super::timeline::interval_min(self.requested, self.acquired, 200, || format!("wait: image cache ({}:{})", site.file(), site.line()));
            super::timeline::interval_min(self.acquired, released, 1000, || format!("image cache held ({}:{}) ({images} images)", site.file(), site.line()));
        }
    }
}

#[track_caller]
pub fn with<R>(f: impl FnOnce(&mut Images) -> R) -> R {
    static SCRUBBER: std::sync::Once = std::sync::Once::new();
    SCRUBBER.call_once(|| {
        if let Err(e) = crate::thread::spawn_host("gpu-texscrub", 1 << 20, Box::new(scrubber)) {
            crate::warn!("images: no texture scrubber thread ({e})");
        }
    });
    let asked = holds_on().then(std::time::Instant::now);
    let requested = super::timeline::mark();
    let mut g = if holder_trace() {
        match IMAGES.try_lock_for(std::time::Duration::from_millis(1)) {
            Some(g) => g,
            None => {
                sample_holder(std::panic::Location::caller());
                super::lockstat::IMAGE_CACHE.lock(&IMAGES)
            }
        }
    } else {
        super::lockstat::IMAGE_CACHE.lock(&IMAGES)
    };
    let timing = CacheTiming::acquired(requested);
    if holder_trace() {
        let l = std::panic::Location::caller();
        *HOLDER_AT.lock() = (crate::log::thread_name(), l.file(), l.line());
        HOLDER.store(unsafe { crate::platform::os::Win32::System::Threading::GetCurrentThreadId() }, std::sync::atomic::Ordering::Release);
    }
    let held_from = holds_on().then(std::time::Instant::now);
    if let (Some(a), Some(b)) = (asked, held_from) {
        let ns = (b - a).as_nanos() as u64;
        if ns >= 1000 {
            let w = &WAITS[hold_class()];
            w[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            w[1].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
            let l = std::panic::Location::caller();
            let mut s = WAIT_SITES.lock();
            let e = s.get_or_insert_with(HashMap::default).entry((l.file(), l.line())).or_insert((0, 0));
            e.0 += 1;
            e.1 += ns;
        }
    }
    if g.is_none() {
        {
            let pool = hal::create_cmd_pool(hal::Queue::Main, true).expect("image pool");
            let cmd = hal::allocate_cmds(pool, 1).expect("image cmd")[0];
            let fence = hal::create_fence(false).expect("image fence");
            let qp = upload_stamps();
            *g = Some(Images::empty(pool, cmd, fence, qp));
        }
    }
    let im = g.as_mut().unwrap();
    let r = f(&mut *im);
    // (Every draw of every recorder reads it: written only when it changed.)
    let pending = (im.pending_clears.len() + im.pending_overwrites) as u64;
    if PENDING.load(std::sync::atomic::Ordering::Relaxed) != pending {
        PENDING.store(pending, std::sync::atomic::Ordering::Release);
    }
    if im.pending_change != im.pending_published {
        im.pending_published = im.pending_change;
        let set: super::fx::Set<ImageKey> = im.pending_clears.keys().copied().chain(im.overwritten_keys.iter().copied()).collect();
        *PENDING_SET.lock() = Some(std::sync::Arc::new(set));
        let metas: super::fx::Set<u64> = im.pending_clears.values().map(|v| v.0).collect();
        *PENDING_META_SET.lock() = Some(std::sync::Arc::new(metas));
        PENDING_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    if let Some(t) = held_from {
        let ns = t.elapsed().as_nanos() as u64;
        if ns >= holds_floor() {
            use std::sync::atomic::Ordering::Relaxed;
            let h = &HOLDS[hold_class()];
            h[0].fetch_add(1, Relaxed);
            h[1].fetch_add(ns, Relaxed);
            h[2].fetch_max(ns, Relaxed);
            let l = std::panic::Location::caller();
            let mut s = HOLD_SITES.lock();
            let e = s.get_or_insert_with(HashMap::default).entry((l.file(), l.line())).or_insert((0, 0));
            e.0 += 1;
            e.1 += ns;
        }
    }
    if holder_trace() {
        HOLDER.store(0, std::sync::atomic::Ordering::Release);
    }
    let publish = timing.map(|t| t.releasing(im.map.len()));
    drop(g);
    if let Some(publish) = publish { publish(); }
    r
}

impl Images {
    fn empty(pool: hal::CmdPool, cmd: hal::CmdBuffer, fence: hal::Fence, qp: hal::QueryPool) -> Self {
        Images { qp, map: HashMap::default(), aged: HashMap::default(), evicted_at: HashMap::default(), placed: HashMap::default(), copied: HashMap::default(), never_placed: Default::default(), by_base: HashMap::default(), gpu_bases: Default::default(), stencil_of: HashMap::default(), planes: Default::default(), meta_of: Default::default(), meta_now: MetaNow::default(), native_dcc_unknown: Default::default(), last_note: None, note_gen: 0, view_memo: memo_map(), key_memo: memo_map(), pending_clears: HashMap::default(), samplers: HashMap::default(), pool, cmd, fence, inflight: Default::default(), spare_cmds: Vec::new(), detile_free: Vec::new(), copy_pool: hal::CmdPool::default(), copy_spare: Vec::new(), copy_timeline: hal::Timeline::default(), copy_value: 0, reported: HashMap::default(), uploads: 0, reuploads: 0, upload_bytes: 0, upload_ns: 0, write_seq: 0, owned: SpanIndex::default(), pending_overwrites: 0, overwritten_keys: Default::default(), borrowed: HashMap::default(), pending_change: 0, pending_published: 0, scrub_keys: Vec::new(), scrub_gen: 0, scrub_at: 0, overwrite_clears: 0, overwrite_uploads: 0, overwrite_superseded: 0, marked_only: HashMap::default(), meta_watch: HashMap::default(), meta_told: [0; 4], clears_gated: 0, overwrite_unwritten: 0, overwrite_untold: 0, dummies: HashMap::default(), depth_grows: 0, depth_feeds: Default::default(), cmask_meta: Default::default(), cmask_expanded: Default::default(), zero_clears: Default::default(), loose_fills: Default::default(), refreshing: HashMap::default(), rewritten: HashMap::default(), parked: HashMap::default() }
    }

    fn report(&mut self, msg: String) {
        let n = self.reported.entry(msg.clone()).or_insert(0);
        *n += 1;
        if *n == 1 {
            crate::warn!("images: {msg}");
        }
    }

    /// Creates the VkImage for `key` (GENERAL layout, contents undefined); a failure counted with
    /// its key (`IMAGE_FAILS`, `LAST_IMAGE_FAIL`: the census beside the over-budget warning).
    fn create(&mut self, key: ImageKey) -> Result<(hal::Image, hal::ImageMemory, u64), String> {
        self.create_in(key, false)
    }

    /// `create` for a texture: while video memory is under pressure (`under_pressure`) or this
    /// process is over its eviction mark (`OVER_HIGH`) its memory is system memory first
    /// (`slab::alloc`), video memory left to what cannot go there (the mirror: NVIDIA's sparse
    /// buffers take video memory only) or costs more there (the images the GPU writes). It comes
    /// back once video memory has room (`maybe_evict`). Not for a storage binding (`storage`):
    /// the GPU writes such an image, which then never leaves its memory (the review of
    /// 2026-11-22 morning).
    fn create_texture(&mut self, key: ImageKey, storage: bool) -> Result<(hal::Image, hal::ImageMemory, u64), String> {
        let r = self.create_texture_new(key, storage);
        if let (Ok((_, _, bytes)), Some(_)) = (&r, self.aged.remove(&key)) {
            AGED[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            AGED[5].fetch_add(*bytes, std::sync::atomic::Ordering::Relaxed);
        }
        if let (Ok((_, _, bytes)), Some(at)) = (&r, self.evicted_at.remove(&key)) {
            if let Some(c) = again_class(at.elapsed().as_secs()) {
                EVICTED_AGAIN[c][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                EVICTED_AGAIN[c][1].fetch_add(*bytes, std::sync::atomic::Ordering::Relaxed);
            }
        }
        r
    }

    fn create_texture_new(&mut self, key: ImageKey, storage: bool) -> Result<(hal::Image, hal::ImageMemory, u64), String> {
        let _texture = TextureAlloc::new();
        let pressure = !storage && (under_pressure() || OVER_HIGH.load(std::sync::atomic::Ordering::Relaxed));
        // Without its top level on a small card (`TOP_OUT`); whole when that cannot be made.
        let drop = if storage { 0 } else { top_out_wanted(&key) };
        if drop > 0 {
            match self.create_top_out(key, pressure, drop) {
                Ok(Some(r)) => {
                    set_top_out(key, drop);
                    return Ok(r);
                }
                Ok(None) => {}
                Err(e) => {
                    TOP_OUT_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.report(format!("a texture without its top level not made ({e}): made whole"));
                }
            }
        }
        set_top_out(key, 0);
        self.create_in_mode(key, big_on_small_card(&key) || pressure, if storage { hal::GuestImageUse::Storage } else { hal::GuestImageUse::Texture })
    }

    /// A texture of `key` made without its top level's memory (`TOP_OUT`): a sparse image whose
    /// levels from the second on (whole regions per layer, then the mip tail) are bound to one
    /// allocation of their own, video memory or system memory as a texture's would be (`pressure`,
    /// the line of big images on what they take); bound on the main queue and waited for. None
    /// when the format takes no sparse images or every level sits in the mip tail (nothing to
    /// leave out).
    fn create_top_out(&mut self, key: ImageKey, pressure: bool, drop: u32) -> Result<Option<(hal::Image, hal::ImageMemory, u64)>, String> {
        let c = ctx();
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED;
        unsafe {
            let sp = c.instance.get_physical_device_sparse_image_format_properties(c.pdev, hal::vulkan::format(key.format), vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, usage, vk::ImageTiling::OPTIMAL);
            if !sp.iter().any(|p| p.aspect_mask.contains(vk::ImageAspectFlags::COLOR)) {
                return Ok(None);
            }
            let mut flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::MUTABLE_FORMAT;
            if key.cube && key.layers % 6 == 0 {
                flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
            }
            let layers = key.layers.max(1);
            let fams = [c.queue_family, c.compute.as_ref().map_or(c.queue_family, |q| q.family)];
            let ci = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(vk::ImageType::TYPE_2D)
                .format(hal::vulkan::format(key.format))
                .extent(vk::Extent3D { width: key.width, height: key.height, depth: 1 })
                .mip_levels(key.levels)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let ci = if c.compute.is_some() { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&fams) } else { ci };
            let image = c.device.create_image(&ci, None).map_err(|e| format!("vkCreateImage (sparse) {key:?}: {e}"))?;
            let req = c.device.get_image_memory_requirements(image);
            let sreq = c.device.get_image_sparse_memory_requirements(image);
            let Some(r) = sreq.iter().find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR)) else {
                c.device.destroy_image(image, None);
                return Ok(None);
            };
            let tail_first = r.image_mip_tail_first_lod.min(key.levels);
            if tail_first <= drop || req.alignment == 0 {
                c.device.destroy_image(image, None);
                return Ok(None);
            }
            let (g, block) = (r.format_properties.image_granularity, req.alignment);
            // The second level up to the mip tail, whole per layer, then the tail(s).
            let mut binds: Vec<vk::SparseImageMemoryBind> = Vec::new();
            let mut at = 0u64;
            for layer in 0..layers {
                for level in drop..tail_first {
                    let (w, h) = ((key.width >> level).max(1), (key.height >> level).max(1));
                    let blocks = w.div_ceil(g.width.max(1)) as u64 * h.div_ceil(g.height.max(1)) as u64;
                    binds.push(vk::SparseImageMemoryBind {
                        subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: level, array_layer: layer },
                        offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        extent: vk::Extent3D { width: w, height: h, depth: 1 },
                        memory: hal::Memory::default(),
                        memory_offset: at,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                    at += blocks * block;
                }
            }
            let mut tails: Vec<vk::SparseMemoryBind> = Vec::new();
            if tail_first < key.levels && r.image_mip_tail_size > 0 {
                let n = if r.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL) { 1 } else { layers };
                for l in 0..n {
                    tails.push(vk::SparseMemoryBind { resource_offset: r.image_mip_tail_offset + l as u64 * r.image_mip_tail_stride, size: r.image_mip_tail_size, memory: hal::Memory::default(), memory_offset: at, flags: vk::SparseMemoryBindFlags::empty() });
                    at += r.image_mip_tail_size.next_multiple_of(block);
                }
            }
            if at == 0 || at >= req.size {
                c.device.destroy_image(image, None);
                return Ok(None);
            }
            let big = at >= if hal::card_room() < TINY_CARD { BIG_IMAGE_TINY } else { BIG_IMAGE };
            let mreq = vk::MemoryRequirements { size: at, alignment: block, memory_type_bits: req.memory_type_bits };
            let mem = match super::slab::alloc(mreq, true, true, pressure || big) {
                Ok(m) => m,
                Err(e) => {
                    c.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            for b in binds.iter_mut() {
                b.memory = mem.memory;
                b.memory_offset += mem.offset;
            }
            for t in tails.iter_mut() {
                t.memory = mem.memory;
                t.memory_offset += mem.offset;
            }
            let ib = [vk::SparseImageMemoryBindInfo::default().image(image).binds(&binds)];
            let ob = [vk::SparseImageOpaqueMemoryBindInfo::default().image(image).binds(&tails)];
            let mut info = vk::BindSparseInfo::default();
            if !binds.is_empty() {
                info = info.image_binds(&ib);
            }
            if !tails.is_empty() {
                info = info.image_opaque_binds(&ob);
            }
            let fence = match hal::create_fence(false) {
                Ok(f) => f,
                Err(e) => {
                    c.device.destroy_image(image, None);
                    super::slab::free(mem);
                    return Err(format!("vkCreateFence: {e}"));
                }
            };
            let t_bind = std::time::Instant::now();
            // (Its own fence waited for without a limit, as the mirror's binds are: a bind that went
            // through is done before the image or its memory could be freed; a refused one did
            // nothing. No device-wide idle wait while other threads submit, the review of
            // 2026-12-02.)
            let bound = {
                let q = c.queue.lock();
                c.device.queue_bind_sparse(*q, &[info], fence)
            }
            .map_err(|e| format!("vkQueueBindSparse: {e}"))
            .and_then(|_| hal::wait_fence_done(fence, u64::MAX).map_err(|e| format!("its fence: {e}")));
            hal::destroy_fence(fence);
            if let Err(e) = bound {
                c.device.destroy_image(image, None);
                super::slab::free(mem);
                return Err(e);
            }
            use std::sync::atomic::Ordering::Relaxed;
            if TOP_OUT_STATS[0].fetch_add(1, Relaxed) == 0 {
                crate::info!(
                    "images: textures made without their first levels (Texture Memory, or a small card's room: {} MiB; the first: {}x{}x{} {:?} without {drop}, {} of {} KiB)",
                    hal::card_room() >> 20,
                    key.width,
                    key.height,
                    layers,
                    key.format,
                    at >> 10,
                    req.size >> 10
                );
            }
            TOP_OUT_STATS[1].fetch_add(at, Relaxed);
            TOP_OUT_STATS[2].fetch_add(req.size - at, Relaxed);
            // (The bind waits behind the queue's earlier work: its time in the hitch lines.)
            super::hitch::note_since(super::hitch::Kind::Upload, t_bind, || format!("sparse bind of a texture without its top level {}x{} ({} KiB)", key.width, key.height, at >> 10));
            Ok(Some((image, mem, at)))
        }
    }


    fn create_in(&mut self, key: ImageKey, system_first: bool) -> Result<(hal::Image, hal::ImageMemory, u64), String> {
        self.create_in_mode(key, system_first, hal::GuestImageUse::Target)
    }

    fn create_in_mode(&mut self, key: ImageKey, system_first: bool, purpose: hal::GuestImageUse) -> Result<(hal::Image, hal::ImageMemory, u64), String> {
        let r = self.create_inner(key, system_first, purpose);
        if let Err(e) = &r {
            if IMAGE_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                crate::warn!("images: creating an image failed: {e}");
            }
            *LAST_IMAGE_FAIL.lock() = Some(key);
            note_refused(key);
        } else {
            #[cfg(gpu_vulkan)]
            if let Ok((image, _, _)) = &r {
                super::vk::defer::digest::register_guest_image(*image, key);
            }
            note_made(&key);
        }
        r
    }

    fn create_inner(&mut self, key: ImageKey, system_first: bool, purpose: hal::GuestImageUse) -> Result<(hal::Image, hal::ImageMemory, u64), String> {
        use hal::Backend;
        // Every use the format supports, for whatever binds the image later.
        let caps = hal::B::format_caps(key.format);
        let mut usage = hal::ImageUsage::TRANSFER_DST | hal::ImageUsage::TRANSFER_SRC;
        if caps.contains(hal::FormatCaps::SAMPLED) {
            usage |= hal::ImageUsage::SAMPLED;
        }
        if !is_depth(key.format) && hal::B::format_caps(storage_format(key.format)).contains(hal::FormatCaps::STORAGE) {
            usage |= hal::ImageUsage::STORAGE;
        }
        if caps.contains(hal::FormatCaps::COLOR_TARGET) {
            usage |= hal::ImageUsage::COLOR_TARGET;
        }
        if caps.contains(hal::FormatCaps::DEPTH_TARGET) {
            usage |= hal::ImageUsage::DEPTH_TARGET;
        }
        if block_viewable(&key) {
            usage |= hal::ImageUsage::STORAGE;
        }
        let d = hal::ImageDesc {
            format: key.format,
            dim: if key.ty3d { hal::ImageDim::D3 } else { hal::ImageDim::D2 },
            width: key.width,
            height: key.height,
            depth_or_layers: key.layers,
            levels: key.levels,
            usage,
            cube: key.cube && key.layers % 6 == 0,
            mutable_format: !is_depth(key.format),
            block_views: block_viewable(&key),
        };
        hal::B::create_guest_image(&d, system_first, purpose).map_err(|e| format!("{e} ({key:?})"))
    }

    /// Recycles the uploads the GPU completed (in submission order); with
    /// more than `max` in flight or more than `max_bytes` of their staging
    /// buffers, waits for the oldest.
    fn reap(&mut self, max: usize, max_bytes: u64) {
        while let Some(&(_, fence, _, _)) = self.inflight.front() {
            let done = hal::fence_status(fence).unwrap_or(true);
            if !done {
                let bytes: u64 = self.inflight.iter().map(|x| x.3.bytes()).sum();
                if self.inflight.len() <= max && bytes <= max_bytes {
                    break;
                }
                UPLOAD_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                let r = hal::wait_fence_done(fence, 10_000_000_000);
                super::hitch::note_since(super::hitch::Kind::GpuWait, t0, || format!("earlier texture uploads ({} in flight, {} MiB)", self.inflight.len(), bytes >> 20));
                if let Err(e) = r {
                    if super::exec::lose_device() {
                        crate::error!("images: upload failed: {e}; GPU execution stops; checkpoints: {}", hal::checkpoint_report());
                    }
                }
            }
            let (cmd, fence, qp, held) = self.inflight.pop_front().unwrap();
            note_upload_span(qp, || format!(": texture upload detiled on the GPU ({} KiB of buffers)", held.dev.iter().map(|b| b.2).sum::<u64>() >> 10));
            {
                hal::reset_fence(fence).ok();
                hal::reset(cmd).ok();
            }
            self.spare_cmds.push((cmd, fence, qp));
            self.release_held(held);
        }
    }

    /// What an upload the GPU is done with (or that was not submitted) held.
    fn release_held(&mut self, held: Held) {
        self.release_detile(held.dev);
        if let Some(x) = held.copy_cmd {
            hal::reset(x).ok();
            self.copy_spare.push(x);
        }
    }

    /// The copy queue's part of an upload: `record` on one of its command
    /// buffers, submitted to signal the timeline's next value. Returns the
    /// command buffer and that value (None: nothing was submitted).
    fn submit_copy_part(&mut self, pool: hal::CmdPool, sem: hal::Timeline, record: impl FnOnce(hal::CmdBuffer)) -> Option<(hal::CmdBuffer, u64)> {
        let x = match self.copy_spare.pop() {
            Some(x) => x,
            None => hal::allocate_cmds(pool, 1).ok()?[0],
        };
        let ok = {
            hal::begin(x, true).ok();
            record(x);
            hal::end(x).ok();
            hal::submit(hal::Queue::Copy, &[x], &[], &[(sem, self.copy_value + 1)], None).is_ok()
        };
        if !ok {
            hal::reset(x).ok();
            self.copy_spare.push(x);
            return None;
        }
        self.copy_value += 1;
        Some((x, self.copy_value))
    }

    /// The copy queue's part of GPU detiling: its command pool and timeline,
    /// made on first use (None: no copy queue, or `tune copy_queue` 0).
    fn copy_parts(&mut self) -> Option<(hal::CmdPool, hal::Timeline)> {
        hal::timelines().copied.filter(|_| super::tune::copy_queue())?;
        if self.copy_pool == hal::CmdPool::default() {
            let pool = hal::create_cmd_pool(hal::Queue::Copy, true).ok()?;
            let Ok(sem) = hal::create_timeline(0) else {
                hal::destroy_cmd_pool(pool);
                return None;
            };
            self.copy_pool = pool;
            self.copy_timeline = sem;
        }
        Some((self.copy_pool, self.copy_timeline))
    }

    /// Records and submits a transfer reading what `s` holds without waiting
    /// for it (on the one queue it runs after the work submitted before it
    /// and before batches submitted later, and its barriers order it against
    /// the image's other uses; `reap` recycles it), with up to `max_bytes` of
    /// such buffers in flight, after the copy queue's timeline reaches `wait`
    /// (semaphore, value) when given.
    fn submit_held(&mut self, s: Held, max_bytes: u64, wait: Option<(hal::Timeline, u64)>, f: impl FnOnce(hal::CmdBuffer)) {
        // (After the batched uploads recorded before it, `tune upload_batch`.)
        flush_uploads();
        self.reap(MAX_INFLIGHT - 1, max_bytes.saturating_sub(s.bytes()));
        let (cmd, fence, qp) = match self.spare_cmds.pop() {
            Some(x) => x,
            None => {
                let cmd = hal::allocate_cmds(self.pool, 1).expect("upload cmd")[0];
                (cmd, hal::create_fence(false).expect("upload fence"), upload_stamps())
            },
        };
        unsafe {
            hal::begin(cmd, true).ok();
            stamp(cmd, qp, 0);
            f(cmd);
            stamp(cmd, qp, 1);
            hal::end(cmd).ok();
            super::exec::sent_unstamped();
            let r = match wait {
                Some((sem, v)) => hal::submit(hal::Queue::Main, &[cmd], &[(sem, v, hal::Wait::All)], &[], Some(fence)),
                None => hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)),
            };
            match r {
                Ok(()) => self.inflight.push_back((cmd, fence, qp, s)),
                Err(e) => {
                    if super::exec::lose_device() {
                        crate::error!("images: submit failed: {e}; GPU execution stops; checkpoints: {}", hal::checkpoint_report());
                    }
                    hal::reset(cmd).ok();
                    self.spare_cmds.push((cmd, fence, qp));
                    self.release_held(s);
                }
            }
        }
    }

    #[track_caller]
    fn one_shot(&mut self, f: impl FnOnce(hal::CmdBuffer)) {
        self.one_shot_after(None, f)
    }

    /// An empty `one_shot` (diagnosis, `DS_SYNC_AFTER_WAIT=2`).
    pub fn one_shot_empty(&mut self) {
        self.one_shot(|_| {})
    }

    /// `one_shot` after the copy queue's timeline reaches `wait` (semaphore,
    /// value) when given.
    #[track_caller]
    fn one_shot_after(&mut self, wait: Option<(hal::Timeline, u64)>, f: impl FnOnce(hal::CmdBuffer)) {
        // (Its timestamps: `stamp`, `note_upload_span`. After the batched
        // uploads recorded before it, `tune upload_batch`.)
        flush_uploads();
        self.one_shot_after_flush(wait, f);
    }

    #[track_caller]
    fn one_shot_after_flush(&mut self, wait: Option<(hal::Timeline, u64)>, f: impl FnOnce(hal::CmdBuffer)) {
        let at = std::panic::Location::caller();
        unsafe {
            hal::begin(self.cmd, true).ok();
            stamp(self.cmd, self.qp, 0);
            f(self.cmd);
            stamp(self.cmd, self.qp, 1);
            hal::end(self.cmd).ok();
            super::exec::sent_unstamped();
            let r = match wait {
                Some((sem, v)) => hal::submit(hal::Queue::Main, &[self.cmd], &[(sem, v, hal::Wait::All)], &[], Some(self.fence)),
                None => hal::submit(hal::Queue::Main, &[self.cmd], &[], &[], Some(self.fence)),
            };
            match r {
                Ok(()) => {
                    let t0 = std::time::Instant::now();
                    let r = hal::wait_fence_done(self.fence, 10_000_000_000);
                    super::hitch::note_since(super::hitch::Kind::GpuWait, t0, || format!("a texture cache one-shot (upload or transition; images.rs:{})", at.line()));
                    if r.is_ok() {
                        note_upload_span(self.qp, || ": texture cache one-shot (upload or transition)".to_string());
                    }
                    if let Err(e) = r {
                        if super::exec::lose_device() {
                            crate::error!("images: upload/transition failed: {e}; GPU execution stops; checkpoints: {}", hal::checkpoint_report());
                        }
                    }
                }
                Err(e) => {
                    if super::exec::lose_device() {
                        crate::error!("images: submit failed: {e}; GPU execution stops; checkpoints: {}", hal::checkpoint_report());
                    }
                }
            }
            hal::reset_fence(self.fence).ok();
            hal::reset(self.cmd).ok();
        }
    }

    /// The GPU-written half and full float images holding NaN now (mip 0, every layer or slice;
    /// images up to 32 MiB, 1 GiB in all), NaN components per channel, largest counts first;
    /// with the number looked at (`picture_channel_check`).
    pub fn nan_census(&mut self) -> Vec<String> {
        let mut imgs: Vec<(hal::Image, ImageKey, u64)> = self
            .map
            .values()
            .filter(|i| i.gpu_written && !is_depth(i.key.format))
            .filter(|i| {
                matches!(
                    i.key.format,
                    hal::Format::R16G16B16A16_SFLOAT | hal::Format::R16G16_SFLOAT | hal::Format::R16_SFLOAT | hal::Format::R32G32B32A32_SFLOAT | hal::Format::R32G32_SFLOAT | hal::Format::R32_SFLOAT
                )
            })
            .map(|i| (i.image, i.key, i.writer))
            .collect();
        imgs.sort_by_key(|(_, k, _)| (k.base, k.width, k.height));
        let mut found: Vec<(u64, String)> = Vec::new();
        let (mut looked, mut skipped, mut total) = (0usize, 0usize, 0u64);
        for (image, k, writer) in imgs {
            let bpp = texel_bytes(k.format) as u64;
            let (layers, depth) = if k.ty3d { (1, k.layers) } else { (k.layers, 1) };
            let size = bpp * k.width as u64 * k.height as u64 * (layers * depth) as u64;
            if size == 0 || size > 32 << 20 || total + size > 1 << 30 {
                skipped += 1;
                continue;
            }
            let Ok((_held, buf, ptr)) = readback(size) else {
                skipped += 1;
                continue;
            };
            total += size;
            looked += 1;
            self.one_shot(|cmd| {
                let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                let region = hal::BufferImageCopy::default()
                    .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: layers })
                    .image_extent(hal::Extent3D { width: k.width, height: k.height, depth });
                hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
                let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
            });
            // SAFETY: the host-visible staging buffer of `size` bytes the copy above filled.
            let raw = unsafe { std::slice::from_raw_parts(ptr, size as usize) };
            let (per, inf) = channel_nan_inf_counts(ash::vk::Format::from_raw(k.format.as_raw()), raw);
            let n: u64 = per.iter().sum::<u64>() + inf.iter().sum::<u64>();
            if n > 0 {
                found.push((
                    n,
                    format!(
                        "{:#x} {}x{}x{}{} {:?}: NaN per channel {per:?}, infinite per channel {inf:?} of {} texels (last writer shader {writer:#x})",
                        k.base,
                        k.width,
                        k.height,
                        k.layers,
                        if k.ty3d { " 3D" } else { "" },
                        k.format,
                        size / bpp
                    ),
                ));
            }
        }
        found.sort_by(|a, b| b.0.cmp(&a.0));
        let mut out = vec![format!("NaN census: {} of {looked} GPU-written float images hold NaN or infinities ({skipped} not looked at: over 32 MiB or the 1 GiB total)", found.len())];
        out.extend(found.into_iter().take(40).map(|f| f.1));
        out
    }

    /// Value statistics of every cached image at guest address `base` (mip
    /// 0, all layers or slices; float formats), with the largest magnitude
    /// of the first channel per layer/slice; BC1 textures: each layer's mean
    /// endpoint color and share of all-zero blocks (diagnosis: `imgstat`).
    pub fn stats_at(&mut self, base: u64) -> Vec<String> {
        let imgs: Vec<(hal::Image, ImageKey)> = self.map.values().filter(|i| i.key.base == base).map(|i| (i.image, i.key)).collect();
        let mut out = Vec::new();
        for (image, k) in imgs {
            let bpp = texel_bytes(k.format) as u64;
            let half = matches!(k.format, hal::Format::R16G16B16A16_SFLOAT | hal::Format::R16G16_SFLOAT | hal::Format::R16_SFLOAT);
            let full = matches!(k.format, hal::Format::R32G32B32A32_SFLOAT | hal::Format::R32G32_SFLOAT | hal::Format::R32_SFLOAT);
            let bc1 = matches!(k.format, hal::Format::BC1_RGBA_SRGB_BLOCK | hal::Format::BC1_RGBA_UNORM_BLOCK);
            let unorm8 = matches!(k.format, hal::Format::R8_UNORM | hal::Format::R8G8_UNORM | hal::Format::R8G8B8A8_UNORM | hal::Format::B8G8R8A8_UNORM);
            let unorm16 = matches!(k.format, hal::Format::R16_UNORM | hal::Format::R16G16_UNORM | hal::Format::R16G16B16A16_UNORM);
            let r11 = k.format == hal::Format::B10G11R11_UFLOAT_PACK32;
            if bpp == 0 || !(half || full || bc1 || unorm8 || unorm16 || r11) {
                out.push(format!("{base:#x} {}x{}x{} {:?}: not a float format", k.width, k.height, k.layers, k.format));
                continue;
            }
            let (layers, depth) = if k.ty3d { (1, k.layers) } else { (k.layers, 1) };
            let slice = if bc1 { bpp * k.width.div_ceil(4) as u64 * k.height.div_ceil(4) as u64 } else { bpp * k.width as u64 * k.height as u64 };
            let size = slice * (layers * depth) as u64;
            let Ok((buf, mem, ptr)) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST) else {
                out.push(format!("{base:#x}: no staging buffer"));
                continue;
            };
            self.one_shot(|cmd| {
                let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                let region = hal::BufferImageCopy::default()
                    .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: layers })
                    .image_extent(hal::Extent3D { width: k.width, height: k.height, depth });
                hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
                let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
            });
            let raw = unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() };
            hal::free_buffer(buf, mem);
            if bc1 {
                let rgb = |c: u16| [((c >> 11) & 31) as f32 / 31.0, ((c >> 5) & 63) as f32 / 63.0, (c & 31) as f32 / 31.0];
                let per: Vec<String> = raw
                    .chunks(slice as usize)
                    .enumerate()
                    .map(|(l, s)| {
                        let (mut sum, mut zero, mut n) = ([0f64; 3], 0usize, 0usize);
                        for b in s.chunks_exact(8) {
                            n += 1;
                            if b.iter().all(|&x| x == 0) {
                                zero += 1;
                            }
                            let (c0, c1) = (rgb(u16::from_le_bytes([b[0], b[1]])), rgb(u16::from_le_bytes([b[2], b[3]])));
                            for i in 0..3 {
                                sum[i] += (c0[i] + c1[i]) as f64 / 2.0;
                            }
                        }
                        let n = n.max(1) as f64;
                        format!("{l}:{:.2}/{:.2}/{:.2}{}", sum[0] / n, sum[1] / n, sum[2] / n, if zero > 0 { format!(" z{:.0}%", 100.0 * zero as f64 / n) } else { String::new() })
                    })
                    .collect();
                out.push(format!("{base:#x} {}x{}x{} {:?}: mean endpoint rgb per layer: {}", k.width, k.height, k.layers, k.format, per.join(" ")));
                continue;
            }
            if unorm8 || unorm16 {
                // Per channel mean and share of zero texels, per layer.
                let w = if unorm16 { 2 } else { 1 };
                let max = if unorm16 { 65535.0 } else { 255.0 };
                let per: Vec<String> = raw
                    .chunks(slice as usize)
                    .enumerate()
                    .map(|(l, s)| {
                        let n = s.len() / bpp as usize;
                        let ch = bpp as usize / w;
                        let mut sum = [0u64; 4];
                        let mut zero = 0usize;
                        for t in s.chunks_exact(bpp as usize) {
                            if t.iter().all(|&x| x == 0) {
                                zero += 1;
                            }
                            for (i, c) in t.chunks_exact(w).enumerate() {
                                sum[i] += if w == 2 { u16::from_le_bytes([c[0], c[1]]) as u64 } else { c[0] as u64 };
                            }
                        }
                        let means: Vec<String> = (0..ch).map(|i| format!("{:.3}", sum[i] as f64 / max / n.max(1) as f64)).collect();
                        format!("{l}:{}{}", means.join("/"), if zero > 0 { format!(" z{:.0}%", 100.0 * zero as f64 / n.max(1) as f64) } else { String::new() })
                    })
                    .collect();
                out.push(format!("{base:#x} {}x{}x{} {:?}: channel means per layer: {}", k.width, k.height, k.layers, k.format, per.join(" ")));
                continue;
            }
            if r11 {
                // Unsigned small floats: r and g 6-bit mantissas, b 5-bit, 5-bit exponents
                // (bias 15; exponent 31: infinity or NaN).
                let uf = |v: u32, mbits: u32| -> f32 {
                    let (e, m) = ((v >> mbits) & 31, v & ((1 << mbits) - 1));
                    let mf = m as f32 / (1u32 << mbits) as f32;
                    match e {
                        0 => mf * 2f32.powi(-14),
                        31 => if m == 0 { f32::INFINITY } else { f32::NAN },
                        _ => (1.0 + mf) * 2f32.powi(e as i32 - 15),
                    }
                };
                let (mut lo, mut hi, mut sum) = ([f32::MAX; 3], [0f32; 3], [0f64; 3]);
                let (mut bad, mut over1, mut over64, mut n) = (0usize, 0usize, 0usize, 0usize);
                for t in raw.chunks_exact(4) {
                    let w = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    let c = [uf(w & 0x7FF, 6), uf((w >> 11) & 0x7FF, 6), uf(w >> 22, 5)];
                    n += 1;
                    if c.iter().any(|x| !x.is_finite()) {
                        bad += 1;
                        continue;
                    }
                    let l = c[0].max(c[1]).max(c[2]);
                    over1 += (l > 1.0) as usize;
                    over64 += (l > 64.0) as usize;
                    for i in 0..3 {
                        lo[i] = lo[i].min(c[i]);
                        hi[i] = hi[i].max(c[i]);
                        sum[i] += c[i] as f64;
                    }
                }
                let n = n.max(1);
                let ch: Vec<String> = (0..3).map(|i| format!("{} [{:.4}, {:.4}] mean {:.4}", ["r", "g", "b"][i], lo[i], hi[i], sum[i] / n as f64)).collect();
                out.push(format!(
                    "{base:#x} {}x{}x{} {:?}: {}; inf/nan {bad}; over 1.0 {:.1}%, over 64 {:.1}%",
                    k.width, k.height, k.layers, k.format, ch.join("; "), 100.0 * over1 as f64 / n as f64, 100.0 * over64 as f64 / n as f64
                ));
                continue;
            }
            let st = float_stats(k.format, &raw).unwrap_or_default();
            let maxima: Vec<String> = raw
                .chunks(slice as usize)
                .map(|s| {
                    let m = s
                        .chunks_exact(bpp as usize)
                        .map(|t| if half { half_to_f32(u16::from_le_bytes([t[0], t[1]])) } else { f32::from_le_bytes([t[0], t[1], t[2], t[3]]) })
                        .fold(0f32, |m, v| if v.is_nan() { f32::NAN } else { m.max(v.abs()) });
                    format!("{m:.3}")
                })
                .collect();
            out.push(format!("{base:#x} {}x{}x{} {:?}: {st}; first-channel max per {}: {}", k.width, k.height, k.layers, k.format, if k.ty3d { "slice" } else { "layer" }, maxima.join(" ")));
        }
        out
    }

    /// Fills every cached image at guest address `base` (all layers and
    /// mips) with one color value (diagnosis: `fillimg`; experiments with
    /// GPU-written inputs). Returns how many images.
    pub fn fill_at(&mut self, base: u64, value: f32) -> usize {
        let imgs: Vec<(hal::Image, ImageKey)> = self.map.values_mut().filter(|i| i.key.base == base).map(|i| {
            if !is_depth(i.key.format) { i.unsequenced_write = true; }
            (i.image, i.key)
        }).collect();
        for (image, k) in &imgs {
            if is_depth(k.format) {
                continue;
            }
            let layers = if k.ty3d { 1 } else { k.layers };
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: k.levels.max(1), base_layer: 0, layers: layers };
            let color = hal::ClearColor::Float([value; 4]);
            self.one_shot(|cmd| {
                let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                hal::Cmd::raw(cmd).clear_color_image(*image, hal::Layout::General, color, &[range]);
                let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
            });
        }
        imgs.len()
    }

    /// Guest addresses of the images a shader last bound as storage
    /// (diagnosis: `fillimg cs=<shader>`).
    pub fn written_by(&self, shader: u64) -> Vec<u64> {
        let mut v: Vec<u64> = self.map.values().filter(|i| i.writer == shader).map(|i| i.key.base).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Uploads the CPU-sourced textures at guest address `base` (all of
    /// them without one) again at their next use (diagnosis: `reupload`);
    /// returns how many.
    pub fn force_reupload(&mut self, base: Option<u64>) -> usize {
        let mut n = 0;
        for img in self.map.values() {
            if img.gpu_written || base.is_some_and(|b| b != img.key.base) {
                continue;
            }
            if let Some(region) = img.source {
                super::track::force_dirty(region);
                n += 1;
            }
        }
        n
    }

    /// Diagnosis (`texcheck`): the 2D textures uploaded from guest memory
    /// whose guest bytes no longer match their last upload, (mip, layer) by
    /// (mip, layer) against the sums `tune upload_parts` keeps, while no
    /// write is marked over the changed parts: writes the tracking missed
    /// (they stay stale until something else re-uploads them). Write-watch
    /// marks over a changed part are taken first, so CPU writes the
    /// scrubber has not reached yet count as marked. Returns report lines.
    pub fn check_sources() -> Vec<String> {
        let items: Vec<(ImageKey, Tsharp, u32, usize)> = with(|im| {
            im.map
                .values()
                .filter(|i| !i.gpu_written && !i.key.ty3d && !im.refreshing.contains_key(&i.key))
                .filter_map(|i| Some((i.key, i.layout?, i.source?, im.by_base.get(&i.key.base).map_or(0, |v| v.len()))))
                .collect()
        });
        let sums = SUB_SUMS.lock().clone().unwrap_or_default();
        let (mut checked, mut parts_checked, mut no_sums, mut pending_tex, mut missed_tex, mut missed_parts, mut reuploaded) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut lines = Vec::new();
        for (key, t, region, at_base) in items {
            let Some(prev) = sums.get(&key) else {
                no_sums += 1;
                continue;
            };
            let (Some(el), layers) = (elem_log2(t.format), key.layers) else { continue };
            let Some(lay) = tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)) else { continue };
            if prev.len() != key.levels as usize * layers as usize {
                continue;
            }
            let elem = 1u64 << el;
            checked += 1;
            // Parts with a sum from a mapped upload, mapped now (the table
            // first, then held under the guest-reader lock, as uploads do).
            let g0 = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
            let todo: Vec<(usize, u64, u64)> = (0..prev.len())
                .filter(|&i| prev[i] != SUB_NONE && prev[i] != SUB_UNMAPPED)
                .map(|i| {
                    let (s, n) = part_range(&lay, elem, i / layers as usize, (i % layers as usize) as u32);
                    (i, t.base + s, n)
                })
                .filter(|&(_, a, n)| super::cp::valid(a, n) && crate::mem::host_readable(a, n))
                .collect();
            let readers = crate::mem::guest_readers();
            let held = crate::mem::table_view_held(g0);
            let now: Vec<(usize, u64, u64, u64)> = todo.iter().filter(|&&(_, a, n)| held || crate::mem::os_readable(a, n)).map(|&(i, a, n)| (i, a, n, hash_bytes(a, n as usize))).collect();
            drop(readers);
            parts_checked += now.len() as u64;
            let differ: Vec<(usize, u64, u64)> = now.iter().filter(|x| x.3 != prev[x.0]).map(|x| (x.0, x.1, x.2)).collect();
            if differ.is_empty() {
                continue;
            }
            // CPU writes not taken yet: marked on their regions by the take.
            let mut pages = Vec::new();
            for &(_, a, n) in &differ {
                pages.clear();
                let _ = super::precache::take_written_for(a, n, &mut pages, None, 3);
            }
            let missed: Vec<(usize, u64, u64)> = differ.iter().copied().filter(|&(_, a, n)| !super::track::pending_overlaps(region, a, n)).collect();
            if missed.is_empty() {
                pending_tex += 1;
                continue;
            }
            // Uploaded meanwhile (the sums moved): not counted.
            if SUB_SUMS.lock().as_ref().and_then(|m| m.get(&key)).is_none_or(|v| missed.iter().any(|&(i, _, _)| v.get(i) != prev.get(i))) {
                reuploaded += 1;
                continue;
            }
            missed_tex += 1;
            missed_parts += missed.len() as u64;
            if lines.len() < 40 {
                let parts: Vec<String> = missed.iter().take(6).map(|&(i, a, n)| format!("m{} l{} {a:#x}+{n:#x}", i / layers as usize, i % layers as usize)).collect();
                let since = SUB_HASHES.lock().as_ref().and_then(|m| m.get(&key)).map(|x| x.0);
                let events = since.map(|s| missed.iter().take(2).flat_map(|&(_, a, n)| super::track::events_since(a, n, s)).take(6).collect::<Vec<_>>().join("; "));
                lines.push(format!(
                    "texcheck: {:#x} {}x{}x{} {:?} sw {} levels {} (T# levels {}..{}, {} images at base): {} of {} checked parts changed with no write marked ({}{}); region {region} dirty {}{}{}",
                    t.base,
                    key.width,
                    key.height,
                    layers,
                    key.format,
                    t.sw_mode,
                    key.levels,
                    t.base_level,
                    t.last_level,
                    at_base,
                    missed.len(),
                    now.len(),
                    parts.join(", "),
                    if missed.len() > 6 { ", ..." } else { "" },
                    super::track::is_dirty(region),
                    match (since, events) {
                        (Some(s), Some(e)) => format!("; last upload {} ms ago, writes noted since: {}", s.elapsed().as_millis(), if e.is_empty() { "none" } else { &e }),
                        _ => String::new(),
                    },
                    // (`DS_WRITE_JOURNAL=1`: the GPU's last writes over its
                    // first changed part.)
                    missed.first().map(|&(_, a, n)| super::exec::journal_for(a, n)).unwrap_or_default()
                ));
            }
        }
        lines.push(format!(
            "texcheck: {checked} textures checked ({parts_checked} (mip, layer)s, {no_sums} without sums), {missed_tex} stale with no write marked ({missed_parts} parts), {pending_tex} changed with writes marked (uploaded at their next use), {reuploaded} uploaded during the check"
        ));
        lines
    }

    /// Zero-fills every cached image at guest address `base` (diagnosis:
    /// `clearimg` control command); returns how many.
    pub fn clear_at(&mut self, base: u64) -> usize {
        let images: Vec<(hal::Image, hal::Format)> = self.map.values_mut().filter(|i| i.key.base == base).map(|i| {
            i.unsequenced_write = true;
            (i.image, i.key.format)
        }).collect();
        for &(image, format) in &images {
            self.one_shot(|cmd| {
                let range = hal::Subresources { aspects: aspects(format), base_level: 0, levels: hal::Subresources::REMAINING, base_layer: 0, layers: hal::Subresources::REMAINING };
                let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                if is_depth(format) {
                    hal::Cmd::raw(cmd).clear_depth_stencil_image(image, hal::Layout::General, 0.0, 0, &[range]);
                } else if !is_compressed(format) {
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([0.0; 4]), &[range]);
                }
                let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
            });
        }
        images.len()
    }

    /// Moves a new image to GENERAL and zero-fills it (depth: 0, stencil: 0).
    fn to_general(&mut self, image: hal::Image, format: hal::Format) {
        self.to_general_as(image, format, (0.0, 0));
    }

    /// `to_general`, a depth image's contents `depth` and `stencil`. Submitted ahead of the next
    /// batch with the batched uploads (`tune upload_batch`): the image is new, so only what is
    /// recorded from here on uses it. (Waiting for it was waiting for all the card had queued,
    /// 5 to 56 ms in each frame whose transient targets moved.)
    fn to_general_as(&mut self, image: hal::Image, format: hal::Format, (depth, stencil): (f32, u32)) {
        let record = |cmd: hal::CmdBuffer| {
            let range = hal::Subresources { aspects: aspects(format), base_level: 0, levels: hal::Subresources::REMAINING, base_layer: 0, layers: hal::Subresources::REMAINING };
            let b = hal::ImageBarrier::new(image, range, hal::Layout::Undefined, hal::Layout::General)
                .access(hal::Access::empty(), hal::Access::TRANSFER_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TOP, hal::Stages::TRANSFER, &[], &[b]);
            if is_depth(format) {
                hal::Cmd::raw(cmd).clear_depth_stencil_image(image, hal::Layout::General, depth, stencil, &[range]);
            } else if !is_compressed(format) {
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([0.0; 4]), &[range]);
            }
            let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
        };
        if super::tune::upload_batch() {
            match record_batched(None, 0, &record) {
                Ok(()) => return,
                Err(e) => self.report(format!("a new image's clear: {e}; waited for")),
            }
        }
        self.one_shot(record);
    }

    /// Uploads all mips/layers of a guest texture (detiled) into `image`.
    /// A video-memory buffer of at least `size` bytes for GPU detiling: the
    /// smallest free one large enough, else a new one (sizes rounded up to
    /// powers of two up to DETILE_KEEP; larger ones exact and not kept).
    fn detile_take(&mut self, size: u64) -> Result<(hal::Buffer, hal::Memory, u64), String> {
        if let Some(i) = self.detile_free.iter().enumerate().filter(|(_, b)| b.2 >= size).min_by_key(|(_, b)| b.2).map(|(i, _)| i) {
            return Ok(self.detile_free.swap_remove(i));
        }
        let usage = hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST;
        let cap = if size > DETILE_KEEP { size } else { size.next_power_of_two().clamp(1 << 20, DETILE_KEEP) };
        let t0 = std::time::Instant::now();
        let (b, m) = hal::device_buffer(cap, usage)?;
        super::hitch::note_since(super::hitch::Kind::Upload, t0, || format!("a new GPU detiling buffer of {} MiB", cap >> 20));
        GPU_DETILE[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok((b, m, cap))
    }

    /// GPU detiling buffers the GPU is done with: kept for reuse (up to
    /// DETILE_POOL in all) or freed.
    fn release_detile(&mut self, v: Vec<(hal::Buffer, hal::Memory, u64)>) {
        for b in v {
            let kept: u64 = self.detile_free.iter().map(|b| b.2).sum();
            if b.2 <= DETILE_KEEP && kept + b.2 <= DETILE_POOL {
                self.detile_free.push(b);
                continue;
            }
            hal::free_buffer(b.0, b.1);
        }
    }

    /// The wanted, mapped (mip, layer)s `parts` of a 2D (array) texture
    /// detiled on the GPU (`tune gpu_detile`): their tiled bytes copied from
    /// the guest-memory import windows into video memory, detiled there into
    /// packed rows (`rdna::kernels::detile`, the CPU detiler's addresses)
    /// and copied into `image` (`detile_plan`), the unmapped parts of a first
    /// upload (`zeroed`) from a zero-filled area, the bytes read through the
    /// import `windows` (start, end, buffer) made before the guest-reader
    /// lock, which the caller holds (nothing here may take the mapping
    /// table's lock). Submitted without waiting (`submit_held`; the GPU
    /// reads guest memory later, through imports that outlive a remap until
    /// settled, as front end 2's uploads do), or waited for with
    /// `DS_GPU_DETILE_CHECK=1`. Err: nothing was recorded (the caller
    /// detiles on the CPU). Returns the bytes detiled.
    #[allow(clippy::too_many_arguments)]
    fn upload_gpu(&mut self, image: hal::Image, first: bool, lay: &tiling::Layout, t: &Tsharp, block: bool, parts: &[(usize, u32, usize, usize)], zeroed: &[(usize, u32, usize)], range: &dyn Fn(usize, u32) -> (u64, u64), windows: &[(u64, u64, hal::Buffer)]) -> Result<u64, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = std::time::Instant::now();
        let pipe = detile_pipe()?;
        let plan = detile_plan(lay, t.base, block, parts, zeroed, range)?;
        let (tiled, l_at, t_total, l_total, detiled) = (&plan.tiled, &plan.l_at, plan.t_total, plan.l_total, plan.detiled);
        // Their copies from the import windows, split at window boundaries.
        let mut copies: Vec<(hal::Buffer, hal::BufferCopy)> = Vec::new();
        for &(g, n, at) in tiled {
            let end = g + n;
            let mut x = g;
            while x < end {
                let &(start, wend, buf) = windows.iter().find(|&&(ws, we, _)| ws <= x && x < we).ok_or_else(|| format!("no import window over {x:#x}"))?;
                let e = end.min(wend);
                copies.push((buf, hal::BufferCopy { src_offset: x - start, dst_offset: at + (x - g), size: e - x }));
                x = e;
            }
        }
        let tbuf = self.detile_take(t_total.max(256))?;
        let lbuf = match self.detile_take(l_total.max(16)) {
            Ok(b) => b,
            Err(e) => {
                self.release_detile(vec![tbuf]);
                return Err(e);
            }
        };
        let (tb, lb) = (tbuf.0, lbuf.0);
        // (Rows, then the tiled bytes.)
        let readback = if gpu_detile_check() {
            match hal::host_buffer(l_total.max(16) + t_total.max(256), hal::BufUsage::TRANSFER_DST) {
                Ok(r) => Some(r),
                Err(e) => {
                    self.release_detile(vec![tbuf, lbuf]);
                    return Err(e);
                }
            }
        } else {
            None
        };
        let rb = readback.as_ref().map(|r| r.0);
        let rows_bytes = l_total.max(16);
        let base = t.base;
        // The transfer from guest memory on the copy queue (beside the
        // frames' work on the main queue), the rest on the main queue once
        // it is done (checked runs wait for that part); all on the main queue
        // without a copy queue.
        let on_copy = self.copy_parts();
        let record_copies = |cmd: hal::CmdBuffer| {
            let mut k = 0;
            while k < copies.len() {
                let src = copies[k].0;
                let mut regs = Vec::new();
                while k < copies.len() && copies[k].0 == src {
                    regs.push(copies[k].1);
                    k += 1;
                }
                hal::Cmd::raw(cmd).copy_buffer(src, tb, &regs);
            }
        };
        let record = |cmd: hal::CmdBuffer| {
            hal::checkpoint(cmd, hal::mark::UPLOAD, base);
            upload_barrier(cmd, image, first);
            if on_copy.is_none() {
                record_copies(cmd);
            }
            plan.record(cmd, pipe, hal::buffer_range(tb, 0, hal::WHOLE_SIZE), lb, image, None, |cmd| {
                if let Some(rb) = rb {
                    hal::Cmd::raw(cmd).copy_buffer(lb, rb, &[hal::BufferCopy { src_offset: 0, dst_offset: 0, size: l_total.max(16) }]);
                    hal::Cmd::raw(cmd).copy_buffer(tb, rb, &[hal::BufferCopy { src_offset: 0, dst_offset: rows_bytes, size: t_total.max(256) }]);
                    let h = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[h], &[]);
                }
            });
        };
        // Submitted without waiting (the one queue runs it after the work
        // submitted before and before batches submitted later; its barriers
        // order it against the image's other uses), unless checked.
        if readback.is_some() && on_copy.is_none() {
            self.one_shot(record);
            self.release_detile(vec![tbuf, lbuf]);
        } else if let Some((pool, sem)) = on_copy {
            match self.submit_copy_part(pool, sem, record_copies) {
                Some((x, v)) => {
                    GPU_DETILE[10].fetch_add(1, Relaxed);
                    let held = Held { dev: vec![tbuf, lbuf], copy_cmd: Some(x) };
                    if readback.is_some() {
                        self.one_shot_after(Some((sem, v)), record);
                        self.release_held(held);
                    } else {
                        self.submit_held(held, DETILE_INFLIGHT, Some((sem, v)), record);
                    }
                }
                None => {
                    self.release_detile(vec![tbuf, lbuf]);
                    return Err("the copy queue refused the transfer".into());
                }
            }
        } else {
            self.submit_held(Held { dev: vec![tbuf, lbuf], copy_cmd: None }, DETILE_INFLIGHT, None, record);
        }
        // DS_GPU_DETILE_CHECK=1: each part against the CPU's detiling of the
        // tiled bytes the GPU copied (laid out at their texture offsets).
        if let Some((rbuf, rmem, rptr)) = readback {
            let got = unsafe { std::slice::from_raw_parts(rptr, l_total as usize) };
            let copied = unsafe { std::slice::from_raw_parts(rptr.add(rows_bytes as usize), t_total as usize) };
            let end = tiled.iter().map(|&(g, n, _)| g + n - t.base).max().unwrap_or(0);
            let mut src = vec![0u8; end as usize];
            let mut changed = 0u64;
            for &(g, n, at) in tiled {
                let (s, n) = ((g - t.base) as usize, n as usize);
                let mine = &copied[at as usize..at as usize + n];
                src[s..s + n].copy_from_slice(mine);
                if unsafe { std::slice::from_raw_parts(g as *const u8, n) } != mine {
                    changed += 1;
                }
            }
            GPU_DETILE[8].fetch_add(changed, Relaxed);
            let mut differ = 0u64;
            for (i, &(mip, layer, _, len)) in parts.iter().enumerate() {
                let mut want = vec![0u8; len];
                lay.detile_into(&src, mip, layer, &mut want);
                let have = &got[l_at[i] as usize..l_at[i] as usize + len];
                if want != have {
                    differ += 1;
                    if GPU_DETILE[7].load(Relaxed) + differ <= 8 {
                        let at = want.iter().zip(have).position(|(a, b)| a != b).unwrap_or(0);
                        let m = &lay.mips[mip];
                        crate::warn!(
                            "images: GPU detiling of {:#x} {:?} mip {mip} layer {layer} ({}x{} elements of {} bytes, swizzle {}, tail {:?}) differs from the CPU's at byte {at} of {len}",
                            t.base,
                            t.format,
                            m.width,
                            m.height,
                            1u32 << lay.elem_log2,
                            lay.sw,
                            m.tail
                        );
                    }
                }
            }
            GPU_DETILE[6].fetch_add(parts.len() as u64, Relaxed);
            GPU_DETILE[7].fetch_add(differ, Relaxed);
            hal::free_buffer(rbuf, rmem);
        }
        GPU_DETILE[0].fetch_add(1, Relaxed);
        GPU_DETILE[1].fetch_add(parts.len() as u64, Relaxed);
        GPU_DETILE[2].fetch_add(tiled.iter().map(|x| x.1).sum::<u64>(), Relaxed);
        GPU_DETILE[3].fetch_add(detiled, Relaxed);
        GPU_DETILE[5].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(detiled)
    }

    fn upload(&mut self, image: hal::Image, key: ImageKey, t: &Tsharp) -> Result<(u64, u64), String> {
        self.upload_parts(image, key, t, None, true)
    }

    /// Uploads the mapped (mip, layer)s of a guest texture: all of them with
    /// `all` or without written ranges `only` (and on a first upload, and
    /// for 3D textures); otherwise, with `tune upload_parts`, those that
    /// `only` or the CPU's writes since the last upload (write-watch marks)
    /// overlap.
    fn upload_parts(&mut self, image: hal::Image, key: ImageKey, t: &Tsharp, only: Option<&[(u64, u64)]>, all: bool) -> Result<(u64, u64), String> {
        let t0 = std::time::Instant::now();
        steps_begin(t0);
        let r = self.upload_inner(image, key, t, only, all);
        step_ends(std::time::Instant::now(), "what follows the choice");
        if zero_census() {
            let cause = REUPLOAD_CAUSE.with(|c| c.get()) as usize;
            ZERO_CENSUS[cause.min(6)][4].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        if let Ok((_, n)) = &r {
            self.upload_bytes += n;
            if upload_log().is_some_and(|min| *n >= min) {
                let now = self.map.get(&key);
                let end = t.base + n;
                let mut over: Vec<&Image> = self.map.values().filter(|i| i.gpu_written && i.key != key && i.key.base < end && t.base < i.key.base + i.span.max(1)).collect();
                over.sort_by_key(|i| i.key.base);
                // (How much of it GPU-written images cover that no buffer write was noted over,
                // and how much of it is zeros.)
                let (mut at, mut covered, mut dirty) = (t.base, 0u64, 0);
                for i in &over {
                    if i.overwritten {
                        dirty += 1;
                        continue;
                    }
                    let (x, y) = (i.key.base.max(at), (i.key.base + i.span).min(end));
                    if y > x {
                        covered += y - x;
                        at = y;
                    }
                }
                let held = unsafe { std::slice::from_raw_parts(t.base as *const u8, *n as usize) };
                let zeros = held.chunks(4096).filter(|c| c.iter().fold(0u8, |a, &x| a | x) == 0).count() as u64 * 409600 / (*n).max(1);
                let over: Vec<String> = over.iter().take(3).map(|i| format!("{:#x} {}x{}x{} {:?}", i.key.base, i.key.width, i.key.height, i.key.layers, i.key.format)).collect();
                // (What its metadata was last filled with, where that is known: a clear the upload
                // puts old bytes over, `claim_cleared`.)
                let flip = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
                let clear = t.metadata().map_or("no metadata".to_string(), |m| {
                    let loose = self.loose_fills.get(&m).map(|f| format!("{:#x} {} flips ago{}", f.word, flip.saturating_sub(f.frame), if f.doubted { ", doubted" } else { "" }));
                    let noted: Vec<String> = self.pending_clears.iter().filter(|(_, v)| v.0 == m).map(|(k, v)| format!("{:?} of {:?} {}x{}", v.1.or(v.2), k.format, k.width, k.height)).collect();
                    let first = if super::cp::guest_readable(m, 4) { unsafe { std::ptr::read_unaligned(m as *const u32) } } else { 0xdead_beef };
                    format!("metadata {m:#x} reads {first:#x}, loose fill {loose:?}, pending {noted:?}")
                });
                crate::info!(
                    "images: uploaded {:#x} {}x{}x{} {:?} ({} KiB, {} us) at flip {} for shader {:#x}: {}, cause {}, storage {}; {zeros}% zeros, {}% under GPU-written images ({dirty} of them overwritten): {over:?}; {clear}",
                    key.base, key.width, key.height, key.layers, key.format, n >> 10, t0.elapsed().as_micros(), super::FRAMES.load(std::sync::atomic::Ordering::Relaxed), BINDING_SHADER.with(|s| s.get()),
                    now.map_or("new", |i| if i.overwritten { "overwritten" } else if i.gpu_written { "GPU-written" } else { "known" }),
                    REUPLOAD_CAUSE.with(|c| c.get()), UPLOAD_STORAGE.with(|c| c.get()), covered * 100 / (*n).max(1)
                );
            }
            super::hitch::note_since(super::hitch::Kind::Upload, t0, || format!("{}x{}x{}{} {:?} {} KiB{}", key.width, key.height, key.layers, if key.ty3d { " 3D" } else { "" }, key.format, n >> 10, steps_text()));
        }
        self.upload_ns += t0.elapsed().as_nanos() as u64;
        r
    }

    fn upload_inner(&mut self, image: hal::Image, key: ImageKey, t: &Tsharp, only: Option<&[(u64, u64)]>, all: bool) -> Result<(u64, u64), String> {
        let first = !self.map.contains_key(&key);
        let region = self.map.get(&key).and_then(|i| i.source);
        if key.ty3d {
            return self.upload_3d(image, key, t, first);
        }
        if is_rgb32(t.format) {
            return self.upload_rgb32(image, key, t, first);
        }
        let mut notes = Vec::new();
        let keep = self.map.get(&key).map(|i| i.gpu_parts.clone()).unwrap_or_default();
        let chose = choose_2d(key, t, only, all, first, region, true, &keep, &mut notes);
        for n in notes {
            self.report(n);
        }
        let Chosen { lay, layers, elem, block, size, precise, held, gpu, windows, readers, sums_on, mut sums, end, mut regions, zeroed, parts, total, zero_len, zero_off, detiled, skipped, parts_done, parts_left, t_detile, t_table, t_locked, t_chosen, take_ms, t_start, c4_ms } = match chose? {
            Chose::Done(r) => return Ok(r),
            Chose::Parts(c) => c,
        };
        let range = |mip: usize, layer: u32| part_range(&lay, elem, mip, layer);
        let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, end as usize) };
        // (Only while no mapping changed since the windows were made.)
        if gpu && held {
            let t_gpu = std::time::Instant::now();
            match self.upload_gpu(image, first, &lay, t, block, &parts, &zeroed, &range, &windows) {
                Ok(bytes) => {
                    let t_recorded = std::time::Instant::now();
                    // A first upload's sums, as the CPU path makes them (a
                    // part rewritten with the same bytes is left out later).
                    if sums_on && first {
                        let todo: Vec<(usize, u64, u64)> = parts
                            .iter()
                            .map(|&(mip, layer, _, _)| {
                                let (s, n) = range(mip, layer);
                                (mip * layers as usize + layer as usize, t.base + s, n)
                            })
                            .collect();
                        let threads = if bytes >= 1 << 20 { super::pool::threads() } else { 1 };
                        for (i, h) in hash_parts(&todo, threads) {
                            sums[i] = h;
                        }
                    }
                    drop(readers);
                    // GPU-detiled uploads of 50 ms or more: where their time
                    // went (diagnosis, as for the CPU path's).
                    let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
                    let now = std::time::Instant::now();
                    if ms(t_start, now) >= 30.0 {
                        crate::info!(
                            "images: GPU-detiled upload of {:#x} {}x{}x{} {:?} ({} parts, {} KiB{}) took {:.0} ms: held pages' release {c4_ms:.0}, write marks {take_ms:.0}, the rest before the choice {:.0}, choosing {:.0} (table and import windows {:.0}, reader lock {:.0}, the rest: queries, hashes), recording and submitting {:.0}, the first upload's hashes {:.0}",
                            t.base,
                            key.width,
                            key.height,
                            layers,
                            t.format,
                            parts.len(),
                            bytes >> 10,
                            if first { ", first" } else { "" },
                            ms(t_start, now),
                            (ms(t_start, t_detile) - c4_ms - take_ms).max(0.0),
                            ms(t_detile, t_chosen),
                            ms(t_detile, t_table),
                            ms(t_table, t_locked),
                            ms(t_gpu, t_recorded),
                            ms(t_recorded, now)
                        );
                    }
                    if sums_on {
                        SUB_SUMS.lock().get_or_insert_with(HashMap::default).insert(key, sums);
                    }
                    UPLOAD_SPLIT[0].fetch_add(t_detile.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    DETILED.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                    if precise {
                        use std::sync::atomic::Ordering::Relaxed;
                        PART_UPLOADS[0].fetch_add(1, Relaxed);
                        PART_UPLOADS[1].fetch_add(parts_done, Relaxed);
                        PART_UPLOADS[2].fetch_add(parts_left, Relaxed);
                        PART_UPLOADS[3].fetch_add(bytes, Relaxed);
                    }
                    if skipped > 0 {
                        self.report(partial_residency_note(key, skipped, first));
                    }
                    self.uploads += 1;
                    return Ok((t.base, size));
                }
                Err(e) => {
                    if GPU_DETILE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        crate::warn!("images: texture {:#x} {}x{}x{} {:?} detiled on the CPU: {e}", t.base, key.width, key.height, layers, t.format);
                    }
                }
            }
        }
        // A staging buffer of its own, freed after the upload: one kept
        // across uploads made the driver refuse to import guest memory
        // windows thousands of times a session (2026-10-24: 3,000-75,000
        // failed imports against 48, then unmapped textures and device losses
        // at cold boots; the pooled buffers of the removed `tune
        // upload_async` likewise).
        let st = staging_take(total as u64)?;
        let t_alloc = std::time::Instant::now();
        let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, total) };
        detile_parts(&lay, src, &parts, dst);
        to_host_bits(t.format, &mut dst[..zero_off]);
        let t_detiled = std::time::Instant::now();
        dst[zero_off..].fill(0);
        UPLOAD_PHASES[0].fetch_add((t_alloc - t_chosen).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        UPLOAD_PHASES[1].fetch_add(t_alloc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // A first upload's sums (for later partial re-uploads), hashed here
        // on several threads rather than one by one before the detiling.
        if sums_on && first {
            let todo: Vec<(usize, u64, u64)> = parts
                .iter()
                .map(|&(mip, layer, _, _)| {
                    let (s, n) = range(mip, layer);
                    (mip * layers as usize + layer as usize, t.base + s, n)
                })
                .collect();
            let threads = if detiled >= 1 << 20 { super::pool::threads() } else { 1 };
            let t_hash = std::time::Instant::now();
            for (i, h) in hash_parts(&todo, threads) {
                sums[i] = h;
            }
            UPLOAD_PHASES[2].fetch_add(t_hash.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        // Guest memory is no longer read.
        drop(readers);
        UPLOAD_SPLIT[0].fetch_add(t_detile.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        DETILED.fetch_add(detiled as u64, std::sync::atomic::Ordering::Relaxed);
        if sums_on {
            SUB_SUMS.lock().get_or_insert_with(HashMap::default).insert(key, sums);
        }
        if precise {
            use std::sync::atomic::Ordering::Relaxed;
            PART_UPLOADS[0].fetch_add(1, Relaxed);
            PART_UPLOADS[1].fetch_add(parts_done, Relaxed);
            PART_UPLOADS[2].fetch_add(parts_left, Relaxed);
            PART_UPLOADS[3].fetch_add(detiled as u64, Relaxed);
        }
        if zero_len > 0 {
            push_zero_regions(&lay, block, zero_off as u64, &zeroed, &mut regions);
        }
        if skipped > 0 {
            self.report(partial_residency_note(key, skipped, first));
        }
        let t_stage = std::time::Instant::now();
        let (buf, mem) = (st.buf, st.mem);
        let base = t.base;
        let t_copy = std::time::Instant::now();
        UPLOAD_SPLIT[1].fetch_add((t_copy - t_stage).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let record = |cmd: hal::CmdBuffer| record_upload(cmd, image, first, buf, &regions, base);
        // (`tune upload_batch`: into the command buffer the uploads share,
        // not waited for; its own staging freed once that completes.)
        if super::tune::upload_batch() {
            match record_batched(Some((st.buf, st.mem)), st.cap, &record) {
                Ok(()) => {
                    UPLOAD_SPLIT[2].fetch_add(t_copy.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    // Batched uploads of 50 ms or more: where their time went (diagnosis).
                    let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
                    let now = std::time::Instant::now();
                    if ms(t_start, now) >= 50.0 {
                        crate::info!(
                            "images: batched upload of {:#x} {}x{}x{} {:?} ({} parts, {} KiB{}, the GPU path {}) took {:.0} ms: held pages' release {c4_ms:.0}, write marks {take_ms:.0}, choosing {:.0} (table {:.0}, reader lock {:.0}, the rest: queries, hashes), staging buffer {:.0}, detiling {:.0}, the rest {:.0}",
                            t.base,
                            key.width,
                            key.height,
                            layers,
                            t.format,
                            parts.len(),
                            detiled >> 10,
                            if first { ", first" } else { "" },
                            if !gpu { "not wanted" } else if !held { "left: a mapping over it changed" } else { "failed" },
                            ms(t_start, now),
                            ms(t_detile, t_chosen),
                            ms(t_detile, t_table),
                            ms(t_table, t_locked),
                            ms(t_chosen, t_alloc),
                            ms(t_alloc, t_detiled),
                            ms(t_detiled, now)
                        );
                    }
                    self.uploads += 1;
                    return Ok((t.base, size));
                }
                Err(e) => {
                    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::warn!("images: upload not batched: {e}");
                    }
                }
            }
        }
        self.one_shot(record);
        let t_free = std::time::Instant::now();
        UPLOAD_SPLIT[2].fetch_add((t_free - t_copy).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The GPU is done with it (one_shot waited).
        staging_free(buf, mem);
        UPLOAD_SPLIT[1].fetch_add(t_free.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // Uploads of 50 ms or more: where their time went (diagnosis).
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
        let now = std::time::Instant::now();
        if ms(t_start, now) >= 50.0 {
            crate::info!(
                "images: upload of {:#x} {}x{}x{} {:?} ({} parts, {} KiB) took {:.0} ms: held pages' release {c4_ms:.0}, write marks {take_ms:.0}, choosing {:.0} (table {:.0}, reader lock {:.0}, the rest: queries, hashes), staging buffer {:.0}, detiling {:.0}, transfer {:.0}, freeing {:.0}",
                t.base,
                key.width,
                key.height,
                layers,
                t.format,
                parts.len(),
                detiled >> 10,
                ms(t_start, now),
                ms(t_detile, t_chosen),
                ms(t_detile, t_table),
                ms(t_table, t_locked),
                ms(t_chosen, t_alloc),
                ms(t_alloc, t_detiled),
                ms(t_copy, t_free),
                ms(t_free, now)
            );
        }
        self.uploads += 1;
        Ok((t.base, size))
    }

    /// Uploads a 32_32_32 texture (`tiling::linear_96`, every mip and layer): each texel's three
    /// dwords and a W of 1 (1.0 for the float format) into the RGBA32 image.
    fn upload_rgb32(&mut self, image: hal::Image, key: ImageKey, t: &Tsharp, first: bool) -> Result<(u64, u64), String> {
        if t.sw_mode != 0 {
            return Err(format!("32_32_32 texture with swizzle mode {} (96-bit textures are linear)", t.sw_mode));
        }
        let (mips, slice) = tiling::linear_96(key.width, key.height, key.levels);
        let layers = key.layers.max(1);
        let size = slice * layers as u64;
        let readers = crate::mem::guest_readers();
        if !(super::cp::valid(t.base, size) && crate::mem::os_readable(t.base, size)) {
            return Err(format!("32_32_32 texture {:#x}+{size:#x} not mapped", t.base));
        }
        let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, size as usize) };
        let one = if t.format == 74 { 1f32.to_bits() } else { 1 };
        let mut regions = Vec::new();
        let mut len = 0usize;
        for layer in 0..layers {
            for (i, m) in mips.iter().enumerate() {
                regions.push(
                    hal::BufferImageCopy::default()
                        .buffer_offset(len as u64)
                        .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: i as u32, base_array_layer: layer, layer_count: 1 })
                        .image_extent(hal::Extent3D { width: m.width, height: m.height, depth: 1 }),
                );
                len += m.width as usize * m.height as usize * 16;
            }
        }
        let (buf, mem, ptr) = hal::host_buffer(len.max(16) as u64, hal::BufUsage::TRANSFER_SRC)?;
        let out = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        let mut o = 0usize;
        for layer in 0..layers as u64 {
            for m in &mips {
                for y in 0..m.height as u64 {
                    let row = (layer * slice + m.offset + y * m.row_bytes as u64) as usize;
                    for x in 0..m.width as usize {
                        let a = row + 12 * x;
                        out[o..o + 12].copy_from_slice(&src[a..a + 12]);
                        out[o + 12..o + 16].copy_from_slice(&one.to_le_bytes());
                        o += 16;
                    }
                }
            }
        }
        drop(readers);
        let base = t.base;
        self.one_shot(|cmd| {
            hal::checkpoint(cmd, hal::mark::UPLOAD, base);
            upload_barrier(cmd, image, first);
            hal::Cmd::raw(cmd).copy_buffer_to_image(buf, image, hal::Layout::General, &regions);
            let a = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[a], &[]);
        });
        hal::free_buffer(buf, mem);
        self.uploads += 1;
        Ok((t.base, size))
    }

    /// Uploads a 3D texture (thick standard swizzle or linear, every mip).
    fn upload_3d(&mut self, image: hal::Image, key: ImageKey, t: &Tsharp, first: bool) -> Result<(u64, u64), String> {
        let block = is_block(t.format);
        let el = elem_log2(t.format).ok_or("unknown element size")?;
        let mips = tiling::layout_3d_of(t.sw_mode, el, key.width, key.height, key.layers, key.levels, block).ok_or_else(|| format!("3D swizzle mode {} not supported", t.sw_mode))?;
        let lay = &mips[0];
        let size = lay.size();
        // As for 2D textures: the mapping table before the lock, the
        // operating system after it only when a mapping changed meanwhile.
        let g0 = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        // GPU detiling for volumes of at least `tune gpu_detile` MiB whose swizzle it can do: the
        // import windows over the volume made now (before the guest-reader lock, as for 2D).
        let want_gpu = match super::tune::gpu_detile() {
            0 => false,
            n => size >= n << 20,
        } && !block
            && host_bits_same(t.format);
        // (One mip only: a chain's slabs interleave its mips.)
        let masks = if want_gpu && mips.len() == 1 { lay.gpu_masks() } else { None };
        if want_gpu && masks.is_none() && GPU_DETILE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            crate::warn!("images: 3D texture {:#x} {}x{}x{} {:?} detiled on the CPU: its swizzle mode {} takes coordinate bits above its blocks", t.base, key.width, key.height, key.layers, t.format, t.sw_mode);
        }
        let mut windows: Vec<(u64, u64, hal::Buffer)> = Vec::new();
        if masks.is_some() {
            let (mut x, end) = (t.base, t.base + size);
            while x < end {
                let e = ((x & !(super::exec::window_bytes() - 1)) + super::exec::window_bytes()).min(end);
                match super::exec::import_window(x, e - x) {
                    Some((b, ws, we)) if ws <= x && e <= we => {
                        windows.push((ws, we, b));
                        x = we.min(end);
                    }
                    _ => {
                        windows.clear();
                        break;
                    }
                }
            }
        }
        let table = super::cp::valid(t.base, size) && crate::mem::host_readable(t.base, size);
        let readers = crate::mem::guest_readers();
        let held_all = crate::mem::table_view_held(g0);
        let held = held_all || crate::mem::table_view_held_for(g0, t.base, t.base + size);
        UPLOAD_TABLE[usize::from(!held)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if held && !held_all {
            UPLOAD_TABLE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let ok = if held { table } else { super::cp::valid(t.base, size) && crate::mem::os_readable(t.base, size) };
        if !ok {
            return Err(format!("3D texture {:#x}+{size:#x} not mapped", t.base));
        }
        // (Only while no mapping changed since the windows were made.)
        if let (Some(masks), true, false) = (masks, held, windows.is_empty()) {
            match self.upload_gpu_3d(image, first, lay, t, &masks, &windows) {
                Ok(_) => {
                    drop(readers);
                    self.uploads += 1;
                    return Ok((t.base, size));
                }
                Err(e) => {
                    if GPU_DETILE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        crate::warn!("images: 3D texture {:#x} detiled on the CPU: {e}", t.base);
                    }
                }
            }
        } else if masks.is_some() {
            GPU_DETILE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, size as usize) };
        // Detiled straight into the staging buffer (no intermediate copy): the
        // mips one after another, each 16-byte aligned, a copy region each.
        let mut regions = Vec::with_capacity(mips.len());
        let mut len = 0usize;
        for (i, m) in mips.iter().enumerate() {
            regions.push(
                hal::BufferImageCopy::default()
                    .buffer_offset(len as u64)
                    .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: i as u32, base_array_layer: 0, layer_count: 1 })
                    .image_extent(if block {
                        hal::Extent3D { width: (key.width >> i).max(1), height: (key.height >> i).max(1), depth: m.depth }
                    } else {
                        hal::Extent3D { width: m.width, height: m.height, depth: m.depth }
                    }),
            );
            len += (m.width as usize * m.height as usize * m.depth as usize) << el;
            len = len.next_multiple_of(16);
        }
        let (buf, mem, ptr) = hal::host_buffer(len.max(4) as u64, hal::BufUsage::TRANSFER_SRC)?;
        for (m, r) in mips.iter().zip(&regions) {
            let n = (m.width as usize * m.height as usize * m.depth as usize) << el;
            let out = unsafe { std::slice::from_raw_parts_mut(ptr.add(r.buffer_offset as usize), n) };
            m.detile_into(src, out);
            to_host_bits(t.format, out);
        }
        drop(readers);
        let base = t.base;
        self.one_shot(|cmd| {
            hal::checkpoint(cmd, hal::mark::UPLOAD, base);
            upload_barrier(cmd, image, first);
            hal::Cmd::raw(cmd).copy_buffer_to_image(buf, image, hal::Layout::General, &regions);
            let a = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[a], &[]);
        });
        hal::free_buffer(buf, mem);
        self.uploads += 1;
        Ok((t.base, size))
    }

    /// A thick 3D texture detiled on the GPU (`upload_3d`, a volume of at least `tune gpu_detile`
    /// MiB whose swizzle `Layout3d::gpu_masks` gives), in chunks of whole slabs of at most
    /// `CHUNK_3D` tiled bytes (the detiling buffers' pool keeps them): each chunk's tiled bytes
    /// copied from the import windows into video memory, a `detile` dispatch a slice (the slab's
    /// offset in its source offset, the slice's depth term XORed into its elements' in-block
    /// offsets), the packed slices copied into the image; submitted without waiting (`Held`).
    /// Until 2026-11-21 every volume was detiled on the CPU on the recording thread into a host
    /// buffer made for it, then copied and waited for: 2-19 ms each where hitch notes named them
    /// (the 1-1 walk's 4-38 MiB volumes, 128x128x128 RGBA8 the most often). Err: the CPU path
    /// uploads the volume whole (after any chunks submitted before the error).
    fn upload_gpu_3d(&mut self, image: hal::Image, first: bool, lay: &tiling::Layout3d, t: &Tsharp, masks: &[u32; 16], windows: &[(u64, u64, hal::Buffer)]) -> Result<u64, String> {
        use rdna::kernels::{DETILE_LOCAL_SIZE, DETILE_PC_WORDS};
        use std::sync::atomic::Ordering::Relaxed;
        const CHUNK_3D: u64 = 64 << 20;
        let t0 = std::time::Instant::now();
        let pipe = detile_pipe()?;
        let size = lay.size();
        let slab = lay.slab_size();
        if slab == 0 || size > u32::MAX as u64 {
            return Err(format!("{size} tiled bytes"));
        }
        let per = (CHUNK_3D / slab).max(1) as u32;
        let slabs = lay.padded_depth / lay.block_d;
        let e = 1u64 << lay.elem_log2;
        let slice = lay.width as u64 * lay.height as u64 * e;
        let slice_at = slice.next_multiple_of(16);
        let (lw, lh) = (lay.block_w.trailing_zeros(), lay.block_h.trailing_zeros());
        let count = slice.div_ceil(4);
        let groups = count.div_ceil(DETILE_LOCAL_SIZE as u64).max(1);
        let gx = groups.min(65535);
        let gy = groups.div_ceil(gx);
        let check = gpu_detile_check();
        let mut k0 = 0u32;
        let mut first = first;
        while k0 < slabs {
            let k1 = (k0 + per).min(slabs);
            let (z0, z1) = (k0 * lay.block_d, (k1 * lay.block_d).min(lay.depth));
            if z0 >= z1 {
                break;
            }
            // The chunk's tiled bytes and their copies from the windows.
            let (lo, hi) = (k0 as u64 * slab, (k1 as u64 * slab).min(size));
            let t_total = (hi - lo).next_multiple_of(4);
            let mut copies: Vec<(hal::Buffer, hal::BufferCopy)> = Vec::new();
            let (mut x, end) = (t.base + lo, t.base + hi);
            while x < end {
                let &(start, wend, buf) = windows.iter().find(|&&(ws, we, _)| ws <= x && x < we).ok_or_else(|| format!("no import window over {x:#x}"))?;
                let e = end.min(wend);
                copies.push((buf, hal::BufferCopy { src_offset: x - start, dst_offset: x - t.base - lo, size: e - x }));
                x = e;
            }
            let n = (z1 - z0) as u64;
            let l_total = slice_at * n;
            let mut dispatches: Vec<Vec<u8>> = Vec::with_capacity(n as usize);
            for z in z0..z1 {
                let mut pc = [0u32; DETILE_PC_WORDS];
                pc[0] = (lay.slab_offset(z) - lo) as u32;
                pc[1] = ((z - z0) as u64 * slice_at / 4) as u32;
                pc[2] = lay.width;
                pc[3] = lay.height;
                pc[6] = lay.pitch_blocks();
                pc[7] = lay.block_log2 | lw << 8 | lh << 16 | lay.elem_log2 << 24;
                pc[8] = count as u32;
                pc[9] = (gx * DETILE_LOCAL_SIZE as u64) as u32;
                pc[10] = t_total as u32;
                pc[11] = lay.slice_xor(z);
                pc[12..28].copy_from_slice(masks);
                dispatches.push(pc.iter().flat_map(|w| w.to_le_bytes()).collect());
            }
            let sub = hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            let regions: Vec<hal::BufferImageCopy> = if slice_at == slice {
                vec![hal::BufferImageCopy::default().image_subresource(sub).image_offset(hal::Offset3D { x: 0, y: 0, z: z0 as i32 }).image_extent(hal::Extent3D { width: lay.width, height: lay.height, depth: z1 - z0 })]
            } else {
                (z0..z1)
                    .map(|z| hal::BufferImageCopy::default().buffer_offset((z - z0) as u64 * slice_at).image_subresource(sub).image_offset(hal::Offset3D { x: 0, y: 0, z: z as i32 }).image_extent(hal::Extent3D { width: lay.width, height: lay.height, depth: 1 }))
                    .collect()
            };
            let tbuf = self.detile_take(t_total.max(256))?;
            let lbuf = match self.detile_take(l_total.max(16)) {
                Ok(b) => b,
                Err(e) => {
                    self.release_detile(vec![tbuf]);
                    return Err(e);
                }
            };
            let (tb, lb) = (tbuf.0, lbuf.0);
            // (`DS_GPU_DETILE_CHECK=1`: the rows, then the tiled bytes, read back.)
            let readback = if check {
                match hal::host_buffer(l_total.max(16) + t_total.max(256), hal::BufUsage::TRANSFER_DST) {
                    Ok(r) => Some(r),
                    Err(e) => {
                        self.release_detile(vec![tbuf, lbuf]);
                        return Err(e);
                    }
                }
            } else {
                None
            };
            let rb = readback.as_ref().map(|r| r.0);
            let rows_bytes = l_total.max(16);
            let on_copy = self.copy_parts();
            let record_copies = |cmd: hal::CmdBuffer| {
                let mut k = 0;
                while k < copies.len() {
                    let src = copies[k].0;
                    let mut regs = Vec::new();
                    while k < copies.len() && copies[k].0 == src {
                        regs.push(copies[k].1);
                        k += 1;
                    }
                    hal::Cmd::raw(cmd).copy_buffer(src, tb, &regs);
                }
            };
            let base = t.base;
            let was_first = first;
            let record = |cmd: hal::CmdBuffer| {
                hal::checkpoint(cmd, hal::mark::UPLOAD, base);
                upload_barrier(cmd, image, was_first);
                if on_copy.is_none() {
                    record_copies(cmd);
                }
                let m = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::SHADER_READ | hal::Access::SHADER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::COMPUTE, &[m], &[]);
                hal::Cmd::raw(cmd).bind_pipeline(hal::BindPoint::Compute, pipe.pipeline);
                let bufs = [(0, hal::DescKind::StorageBuffer, hal::buffer_range(tb, 0, hal::WHOLE_SIZE)), (1, hal::DescKind::StorageBuffer, hal::buffer_range(lb, 0, hal::WHOLE_SIZE))];
                hal::Cmd::raw(cmd).push_bindings(hal::BindPoint::Compute, pipe.layout, &bufs, &[]);
                for pc in &dispatches {
                    hal::Cmd::raw(cmd).push_constants(pipe.layout, hal::ShaderStages::COMPUTE, 0, pc);
                    hal::Cmd::raw(cmd).dispatch(gx as u32, gy as u32, 1);
                }
                let m = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE | hal::Access::TRANSFER_WRITE, hal::Access::TRANSFER_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE | hal::Stages::TRANSFER, hal::Stages::TRANSFER, &[m], &[]);
                if let Some(rb) = rb {
                    hal::Cmd::raw(cmd).copy_buffer(lb, rb, &[hal::BufferCopy { src_offset: 0, dst_offset: 0, size: l_total.max(16) }]);
                    hal::Cmd::raw(cmd).copy_buffer(tb, rb, &[hal::BufferCopy { src_offset: 0, dst_offset: rows_bytes, size: t_total.max(256) }]);
                    let h = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[h], &[]);
                }
                hal::Cmd::raw(cmd).copy_buffer_to_image(lb, image, hal::Layout::General, &regions);
                let a = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[a], &[]);
            };
            // Submitted without waiting, as for 2D, unless checked.
            if readback.is_some() && on_copy.is_none() {
                self.one_shot(record);
                self.release_detile(vec![tbuf, lbuf]);
            } else if let Some((pool, sem)) = on_copy {
                match self.submit_copy_part(pool, sem, record_copies) {
                    Some((x, v)) => {
                        GPU_DETILE[10].fetch_add(1, Relaxed);
                        let held = Held { dev: vec![tbuf, lbuf], copy_cmd: Some(x) };
                        if readback.is_some() {
                            self.one_shot_after(Some((sem, v)), record);
                            self.release_held(held);
                        } else {
                            self.submit_held(held, DETILE_INFLIGHT, Some((sem, v)), record);
                        }
                    }
                    None => {
                        self.release_detile(vec![tbuf, lbuf]);
                        return Err("the copy queue refused the transfer".into());
                    }
                }
            } else {
                self.submit_held(Held { dev: vec![tbuf, lbuf], copy_cmd: None }, DETILE_INFLIGHT, None, record);
            }
            first = false;
            // DS_GPU_DETILE_CHECK=1: the chunk's slices against the CPU's detiling of the bytes copied.
            if let Some((rbuf, rmem, rptr)) = readback {
                let got = unsafe { std::slice::from_raw_parts(rptr, l_total as usize) };
                let copied = unsafe { std::slice::from_raw_parts(rptr.add(rows_bytes as usize), (hi - lo) as usize) };
                let mut src = vec![0u8; size as usize];
                src[lo as usize..hi as usize].copy_from_slice(copied);
                let mut want = vec![0u8; (slice * n) as usize];
                lay.detile_slices(&src, z0, z1, &mut want);
                let mut differ = 0u64;
                for (i, z) in (z0..z1).enumerate() {
                    let w = &want[i * slice as usize..(i + 1) * slice as usize];
                    let h = &got[i * slice_at as usize..i * slice_at as usize + slice as usize];
                    if w != h {
                        differ += 1;
                        if GPU_DETILE[7].load(Relaxed) + differ <= 8 {
                            let at = w.iter().zip(h).position(|(a, b)| a != b).unwrap_or(0);
                            crate::warn!("images: GPU detiling of 3D {:#x} {:?} slice {z} ({}x{} elements of {} bytes, swizzle {}) differs from the CPU's at byte {at} of {slice}", t.base, t.format, lay.width, lay.height, e, t.sw_mode);
                        }
                    }
                }
                GPU_DETILE[6].fetch_add(n, Relaxed);
                GPU_DETILE[7].fetch_add(differ, Relaxed);
                hal::free_buffer(rbuf, rmem);
            }
            GPU_DETILE[0].fetch_add(1, Relaxed);
            GPU_DETILE[1].fetch_add(n, Relaxed);
            GPU_DETILE[2].fetch_add(hi - lo, Relaxed);
            GPU_DETILE[3].fetch_add(slice * n, Relaxed);
            k0 = k1;
        }
        GPU_DETILE[11].fetch_add(1, Relaxed);
        GPU_DETILE[5].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(slice * lay.depth as u64)
    }

    /// A 1x1 zero image view of a dimension (unused image table entries).
    pub fn dummy_view(&mut self, (dim, class): (rdna::translate::ImageDim, rdna::translate::NumClass)) -> Result<hal::ImageView, String> {
        let vt = dummy_dim(dim);
        let layers = if matches!(vt, hal::ViewDim::Cube | hal::ViewDim::CubeArray) { 6 } else { 1 };
        let ty3d = vt == hal::ViewDim::D3;
        if let Some(&v) = self.dummies.get(&(vt, class)) {
            DUMMY_VIEWS.with(|c| c.borrow_mut()[class as usize][vt as usize] = Some(v));
            return Ok(v);
        }
        let format = match class {
            rdna::translate::NumClass::Float => hal::Format::R8G8B8A8_UNORM,
            rdna::translate::NumClass::Sint => hal::Format::R8G8B8A8_SINT,
            rdna::translate::NumClass::Uint => hal::Format::R8G8B8A8_UINT,
        };
        let key = ImageKey { base: 0, format, width: 1, height: 1, layers, levels: 1, ty3d, cube: layers == 6 };
        let (image, _, _) = self.create(key)?;
        self.to_general(image, key.format);
        use hal::Backend;
        let d = hal::ViewDesc {
            format: key.format,
            dim: vt,
            swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
            range: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: if ty3d { 1 } else { layers } },
            usage: hal::ViewUsage::Any,
            min_lod: 0.0,
        };
        let v = hal::B::create_view(image, &d).map_err(|e| format!("dummy view {vt:?}: {e}"))?;
        self.dummies.insert((vt, class), v);
        Ok(v)
    }

    /// Key of the image a T# describes.
    pub fn key_of(t: &Tsharp) -> Option<ImageKey> {
        let format = vk_format(t.format)?;
        // The resource's mip count (T# MAX_MIP), not the view's range: a
        // view may name levels past it, which the hardware clamps (the
        // particle lighting atlas's writers of levels 1-3 bind levels
        // m..m+3 of its 4-level resource). Keyed by their range, each such
        // writer got an image of its own that the atlas's readers never
        // saw: smoke lit from those levels came out black (4-2's fog).
        // A zero MAX_MIP with a longer view keeps the view's count (no such
        // descriptor seen: possibly a MAX_MIP not filled in).
        let levels = if t.max_mip > 0 { t.max_mip + 1 } else { (t.last_level + 1).max(1) };
        let (ty3d, cube) = (t.ty == 10, t.ty == 11);
        let layers = match t.ty {
            10 | 11 | 12 | 13 | 15 => t.depth.max(1),
            _ => 1,
        };
        Some(ImageKey { base: t.base, format, width: t.width, height: t.height, layers, levels, ty3d, cube })
    }

    /// The depth image at `base` (size, format family, mips) with the most
    /// layers, when it has fewer than `layers` and none has enough. Depth
    /// views name only their slice range (DB_DEPTH_VIEW), so a shadow array
    /// rendered slice by slice, or sampled whole, makes its image grow
    /// (`grow_layers`) instead of splitting into one image per view.
    pub fn depth_to_grow(&self, base: u64, width: u32, height: u32, depths: &[hal::Format], layers: u32) -> Option<ImageKey> {
        let same = |k: &ImageKey| k.width == width && k.height == height && !k.ty3d && depths.contains(&k.format);
        let at = self.by_base.get(&base)?;
        if at.iter().any(|k| same(k) && k.layers >= layers) {
            return None;
        }
        at.iter().filter(|k| same(k) && k.layers < layers && self.map.get(k).is_some_and(|i| i.gpu_written)).copied().max_by_key(|k| k.layers)
    }

    /// The colour image at `want`'s address to grow for a view of a later layer (`grow_layers`).
    /// CB_COLOR_VIEW names only the view's slices, as DB_DEPTH_VIEW does, so an array rendered a
    /// layer at a time (a batch of virtual texture pages, a layer a page, compressed together
    /// by one dispatch) showed itself one layer larger with each view, and each made an image of
    /// its own: the dispatch read the last one, which held the last page only.
    pub fn color_to_grow(&self, want: &ImageKey) -> Option<ImageKey> {
        let at = self.by_base.get(&want.base)?;
        array_to_grow(at.iter().map(|k| (*k, self.map.get(k).is_some_and(|i| i.gpu_written))), want)
    }

    /// A GPU-written color image at `key`'s address (size, format, levels) with fewer layers than
    /// `key`, while an image of `key` itself exists (uploaded from guest memory, or written): two
    /// images for one array. The title writes an array through a one-layer view and reads it
    /// whole (Astro Bot's procedural sky table, 10240x320, layer 0 written each frame, layer 1
    /// written by the CPU): the whole one never saw the GPU's layer 0, and the sky was black.
    /// `merge_layers` copies the smaller one's layers into it and drops the smaller one, whose
    /// views then alias the whole image (`lookup`). None while no image of `key` exists: its
    /// upload (the CPU's layers) comes first, at its first use.
    pub fn color_to_merge(&self, key: &ImageKey) -> Option<ImageKey> {
        if key.ty3d || key.layers <= 1 || !Self::depth_family(key.format).is_empty() || !self.map.contains_key(key) {
            return None;
        }
        let same = |k: &ImageKey| k.width == key.width && k.height == key.height && !k.ty3d && k.format == key.format && k.levels == key.levels;
        let at = self.by_base.get(&key.base)?;
        at.iter().filter(|k| same(k) && k.layers < key.layers && self.map.get(k).is_some_and(|i| i.gpu_written)).copied().max_by_key(|k| k.layers)
    }

    /// Copies image `old`'s layers into image `into` (same address, size, format, levels; more
    /// layers), which becomes GPU-written, and drops `old` (`color_to_merge`). The caller has
    /// completed the work that used them.
    pub fn merge_layers(&mut self, old: ImageKey, into: ImageKey) -> Result<(), String> {
        let Some(dst) = self.map.get(&into).map(|i| i.image) else { return Err("merge_layers: no image to merge into".into()) };
        let Some(prev) = self.map_remove(&old) else { return Err("merge_layers: image gone".into()) };
        let aspect = aspects(old.format);
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ | hal::Access::TRANSFER_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let regions: Vec<hal::ImageCopy> = (0..old.levels)
                .map(|m| {
                    let sub = hal::ImageLayers { aspect_mask: aspect, mip_level: m, base_array_layer: 0, layer_count: old.layers };
                    hal::ImageCopy { src_subresource: sub, src_offset: hal::Offset3D::default(), dst_subresource: sub, dst_offset: hal::Offset3D::default(), extent: hal::Extent3D { width: (old.width >> m).max(1), height: (old.height >> m).max(1), depth: 1 } }
                })
                .collect();
            hal::Cmd::raw(cmd).copy_image(prev.image, hal::Layout::General, dst, hal::Layout::General, &regions);
            let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
        });
        if let Some(i) = self.map.get_mut(&into) {
            i.gpu_written = true;
            i.unsequenced_write = true;
            i.write_gen = i.write_gen.max(prev.write_gen);
        }
        self.gpu_bases.insert(into.base);
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        gpu_images_changed(10);
        super::exec::bury_images(vec![Evicted { image: prev.image, mem: prev.mem, views: prev.views.values().copied().collect(), bytes: prev.bytes }]);
        crate::info!("images: {:#x} {}x{} {:?}: its {}-layer image merged into the {}-layer one", old.base, old.width, old.height, old.format, old.layers, into.layers);
        Ok(())
    }

    /// Depth formats a sampled texture of `format` can read (R32 float over
    /// D32, R16 unorm over D16), or a depth surface's own format.
    pub fn depth_family(format: hal::Format) -> &'static [hal::Format] {
        use hal::Format as F;
        match format {
            F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => &[F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT],
            F::R16_UNORM | F::D16_UNORM | F::D16_UNORM_S8_UINT => &[F::D16_UNORM, F::D16_UNORM_S8_UINT],
            _ => &[],
        }
    }

    /// Replaces image `old` (depth or colour) by one with `layers` layers that holds its
    /// contents (layers above stay cleared). The caller has completed the
    /// work that used `old`.
    pub fn grow_layers(&mut self, old: ImageKey, layers: u32) -> Result<ImageKey, String> {
        let new_key = ImageKey { layers, ..old };
        let (image, mem, bytes) = self.create_in(new_key, big_on_small_card(&new_key))?;
        self.to_general(image, new_key.format);
        let Some(prev) = self.map_remove(&old) else { return Err("grow_layers: image gone".into()) };
        let aspect = aspects(old.format);
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ | hal::Access::TRANSFER_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let regions: Vec<hal::ImageCopy> = (0..old.levels)
                .map(|m| {
                    let sub = hal::ImageLayers { aspect_mask: aspect, mip_level: m, base_array_layer: 0, layer_count: old.layers };
                    hal::ImageCopy { src_subresource: sub, src_offset: hal::Offset3D::default(), dst_subresource: sub, dst_offset: hal::Offset3D::default(), extent: hal::Extent3D { width: (old.width >> m).max(1), height: (old.height >> m).max(1), depth: 1 } }
                })
                .collect();
            hal::Cmd::raw(cmd).copy_image(prev.image, hal::Layout::General, image, hal::Layout::General, &regions);
            let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
        });
        self.map_insert(new_key, Image { image, key: new_key, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: Some([0; SLICES]), checked_frame: 0, write_gen: prev.write_gen, unsequenced_write: true, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed)) });
        // (Its planes are noted again at its next bind as a target.)
        self.planes.drop_image(&old);
        for v in self.stencil_of.values_mut() {
            if *v == old {
                *v = new_key;
            }
        }
        for v in self.meta_of.values_mut() {
            if v.0 == old {
                v.0 = new_key;
            }
        }
        if let Some(m) = self.meta_now.remove(&old) {
            self.meta_now.insert(new_key, m);
        }
        if let Some(n) = self.pending_clears.remove(&old) {
            self.pending_clears.insert(new_key, n);
            match self.meta_watch.remove(&old) {
                Some(w) => self.meta_watch.insert(new_key, w),
                None => self.meta_watch.remove(&new_key),
            };
            self.pending_change += 1;
        }
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        // Destroyed once the batches that may name it are done.
        super::exec::bury_images(vec![Evicted { image: prev.image, mem: prev.mem, views: prev.views.values().copied().collect(), bytes: prev.bytes }]);
        self.depth_grows += 1;
        if self.depth_grows <= 16 {
            crate::info!("images: array {:#x} {}x{} {:?} grown from {} to {} layers", old.base, old.width, old.height, old.format, old.layers, layers);
        }
        Ok(new_key)
    }

    /// A rendered depth surface a texture of `key` reads (sampling only):
    /// same address and size, R32 float over D32, R16 unorm over D16, R8 uint
    /// over the stencil plane. Render targets are not written back, so guest
    /// memory under them is stale (a reversed-Z depth of 0 is the far plane,
    /// stencil 0 no material: the lighting saw only sky).
    fn depth_alias(&self, key: &ImageKey) -> Option<ImageKey> {
        use hal::Format as F;
        if key.format == F::R8_UINT {
            return self.stencil_of.get(&key.base).filter(|k| k.width == key.width && k.height == key.height && k.layers >= key.layers && self.map.contains_key(k)).copied();
        }
        let depths: &[hal::Format] = match key.format {
            F::R32_SFLOAT => &[F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT],
            F::R16_UNORM if is_depth16(key.base) => &[F::D16_UNORM, F::D16_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT],
            F::R16_UNORM => &[F::D16_UNORM, F::D16_UNORM_S8_UINT],
            _ => return None,
        };
        // The images at this address (it scanned the whole cache per lookup).
        self.by_base
            .get(&key.base)?
            .iter()
            .filter(|k| {
                self.map.get(k).is_some_and(|i| i.gpu_written) && k.width == key.width && k.height == key.height && k.layers >= key.layers && !k.ty3d && !key.ty3d && depths.contains(&k.format)
            })
            .copied()
            .max_by_key(|k| k.layers)
    }

    /// The cached image a texture of `key` uses, and how it was found. A
    /// GPU-written image of the same address and size (other format,
    /// rendered depth or stencil) holds newer data than guest memory: render
    /// targets are not written back, so an upload made before the surface
    /// was first rendered (e.g. the depth buffer read at boot) is stale.
    /// Whether binding `t` may read its guest memory now: a texture not cached
    /// yet or one uploaded from guest memory (refreshed when written there).
    /// Images the GPU owns are read from their Vulkan image; buffer writes
    /// over them are reloaded separately (`reload_overwritten`, which waits
    /// for the writers itself).
    pub fn reads_guest(&self, t: &Tsharp) -> bool {
        let Some(key) = Self::key_of(t) else { return true };
        match self.lookup(&key, false) {
            Some((k, _)) => !self.map.get(&k).is_some_and(|i| i.gpu_written),
            None => true,
        }
    }

    /// A colour texture a dispatch stores into while earlier GPU work still writes its guest
    /// memory (a transient heap's turn from buffers to a target): the GPU's from here on, as its
    /// view for the store would make it, and marked overwritten, so that those bytes reach it in
    /// the command stream (`gpu_reloads`) and not through the CPU after a drain. False: left to the
    /// usual upload (the cache has it as the GPU's already, or it is not one `gpu_reloads` takes).
    pub(super) fn adopt_written(&mut self, t: &Tsharp) -> bool {
        let left = |why: usize| {
            ADOPTED[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        };
        let Some(key) = Self::key_of(t).filter(|k| adoptable(k, t)) else { return left(1) };
        if !guest_mapped(&key, t) {
            return left(2);
        }
        match self.take_for_gpu(key, t) {
            Some(true) => {}
            Some(false) => return false,
            None => return left(3),
        }
        let Some(img) = self.map.get_mut(&key).filter(|i| i.span > 0) else { return false };
        img.overwritten = true;
        img.unsequenced_write = true;
        self.overwritten_keys.insert(key);
        self.marked_only.remove(&key);
        self.pending_change += 1;
        self.pending_overwrites += 1;
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        ADOPTED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// A texture about to be read whose guest memory GPU work under way still writes (a clear or a
    /// copy through a buffer, then a pass that samples it): taken over as `adopt_written` takes
    /// one that is stored into, so that the bytes reach it in the command stream. Guest memory
    /// stays what it shows: any later GPU write over it has it loaded again
    /// (`note_overwrites_marked`), and a CPU write gives it back (`check_borrowed`).
    pub(super) fn borrow_written(&mut self, t: &Tsharp) -> bool {
        let Some(key) = Self::key_of(t).filter(|k| adoptable(k, t)) else { return false };
        if self.borrowed.contains_key(&key) {
            return false;
        }
        // (The region that watched it as an uploaded texture, else one of its own.)
        let had = self.map.get(&key).and_then(|i| i.source);
        if !self.adopt_written(t) {
            return false;
        }
        let span = self.map.get(&key).map_or(0, |i| i.span);
        let Some(region) = had.or_else(|| super::track::watch(key.base, span)) else { return true };
        // (The reload reads memory as the CPU left it: writes before it are no news.)
        super::track::take_dirty(region);
        let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if self.borrowed.insert(key, Borrowed { region, checked: frame }).is_none() {
            borrow_bucket(key.base).fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        BORROWED_NOW.store(self.borrowed.len(), std::sync::atomic::Ordering::Relaxed);
        BORROWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Before the textures `ts` are read: a borrowed one the CPU wrote since (looked for once a
    /// frame, as for uploaded textures) is uploaded from guest memory again.
    pub(super) fn check_borrowed<'a>(&mut self, ts: impl Iterator<Item = &'a Tsharp>) {
        let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        for t in ts {
            let Some(key) = Self::key_of(t) else { continue };
            let Some(b) = self.borrowed.get_mut(&key) else { continue };
            let region = b.region;
            let Some(img) = self.map.get(&key).filter(|i| i.gpu_written) else {
                // (The image is gone, or made anew.)
                super::track::unwatch(region);
                self.end_borrow(&key);
                continue;
            };
            let span = img.span;
            if std::mem::replace(&mut b.checked, frame) != frame {
                let _ = super::precache::take_written_for(key.base, span, &mut Vec::new(), None, 3);
            }
            // (One to be loaded again anyway takes the CPU's bytes with the rest.)
            if !super::track::is_dirty(region) || img.overwritten {
                continue;
            }
            let img = self.map.get_mut(&key).unwrap();
            img.gpu_written = false;
            img.source = Some(region);
            img.source_gen = super::track::gen_of(region);
            img.native_source_gen = None;
            img.hashes = Some([0; SLICES]);
            LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            gpu_images_changed(0);
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            self.end_borrow(&key);
            BORROWS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `key` is no longer borrowed: given back, gone, or drawn or stored into (then the GPU's).
    fn end_borrow(&mut self, key: &ImageKey) -> Option<u32> {
        let b = self.borrowed.remove(key)?;
        borrow_bucket(key.base).fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        BORROWED_NOW.store(self.borrowed.len(), std::sync::atomic::Ordering::Relaxed);
        Some(b.region)
    }

    /// `key` is drawn or stored into: the GPU's from here on.
    fn keep_borrowed(&mut self, key: &ImageKey) {
        if self.borrowed.is_empty() {
            return;
        }
        if let Some(region) = self.end_borrow(key) {
            super::track::unwatch(region);
            BORROWS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes the image of `key` (T# `t`) the GPU's, as a view to store into it would, its bytes
    /// not loaded: the caller says what it holds. None: the cache holds it in another way (the
    /// GPU's already, an alias, a reload under way); Some(false): no image could be made.
    fn take_for_gpu(&mut self, key: ImageKey, t: &Tsharp) -> Option<bool> {
        let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        match self.lookup(&key, true) {
            None => {
                let Ok((image, mem, bytes)) = self.create_texture(key, true) else { return Some(false) };
                self.to_general(image, key.format);
                self.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: Some([0; SLICES]), checked_frame: 0, write_gen: 0, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(frame) });
            }
            Some((k, "exact")) if k == key && dropped(&key) == 0 && !self.refreshing.contains_key(&key) => {
                let Some(img) = self.map.get_mut(&key).filter(|i| !i.gpu_written && i.gpu_parts.is_empty()) else { return None };
                img.gpu_written = true;
                img.source = None;
                img.source_gen = None;
                img.native_source_gen = None;
                LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                gpu_images_changed(1);
            }
            _ => return None,
        }
        self.gpu_bases.insert(key.base);
        self.note_layout(key, t);
        self.index_owned(key);
        Some(true)
    }

    /// The word metadata block `meta` was last filled with, and whether a later write's range covers
    /// it. The fill: noted under no image, or under another that had this metadata before (it keeps
    /// its clear: either may be the one the title means).
    fn clear_known(&self, meta: u64, now: u64) -> Option<(u32, bool)> {
        if self.native_dcc_unknown.contains(&meta) { return None; }
        match self.loose_fills.get(&meta).filter(|f| f.recent(now)) {
            Some(f) => Some((f.word, f.doubted)),
            None => self.pending_clears.values().find(|v| v.0 == meta && v.3 == 0).and_then(|v| v.1.map(|w| (w, false)).or(v.2.map(|w| (w, true)))),
        }
    }

    /// Whether T# `t`'s image is the GPU's but not known to have metadata `meta`, as no target was
    /// bound with it: one first bound to be stored into, its clear not taken then. A fill of the
    /// metadata finds no image, so it would go without every later clear too (GTA VI's four, for
    /// the 15 minutes of that run).
    fn misses_clears(&self, t: &Tsharp, meta: u64) -> bool {
        !self.meta_of.contains_key(&meta) && Self::key_of(t).is_some_and(|k| clearable(&k, t) && self.map.get(&k).is_some_and(|i| i.gpu_written))
    }

    /// For a parallel recorder, which cannot take a clear (`claim_cleared`: it would be recorded
    /// before the work ahead of the recorder's): whether T# `t`, whose metadata was filled
    /// (`is_filled`), has one to be taken, so that the command is left to the command processor.
    ///
    /// GTA VI's cutscene, 2026-12-19: a worker was first at a draw storing into four screen-sized
    /// images just cleared by their metadata. They were made from what guest memory held there, and
    /// tiles of garbage stayed over the picture from then on. Where the command processor came
    /// first, in the runs before and after, it took the clears.
    pub(super) fn clear_waits(&self, t: &Tsharp) -> bool {
        let Some(meta) = t.metadata() else { return false };
        if !self.reads_guest(t) && !self.misses_clears(t, meta) {
            // (The GPU's already: its fills are noted as its clears. Not asked for again.)
            take_filled(t);
            return false;
        }
        let known = self.clear_known(meta, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
        known.is_some_and(|(w, _)| plain_clear_code(w)) && Self::key_of(t).is_some_and(|k| clearable(&k, t))
    }

    /// An image about to be read whose metadata was last filled with the code of a plain colour,
    /// and which nothing was drawn into since: a fast clear of a target no draw then reached (a
    /// translucency layer with nothing in view). It is made the GPU's with that clear pending, as
    /// its bind as a target would have; from its memory it would be whatever lay there, after a
    /// wait for the work that wrote it. Whether it was.
    pub(super) fn claim_cleared(&mut self, t: &Tsharp) -> bool {
        let Some(meta) = t.metadata() else { return false };
        let Some(key) = Self::key_of(t).filter(|k| clearable(k, t)) else { return false };
        let owned = self.misses_clears(t, meta);
        if !owned && !self.reads_guest(t) {
            return false;
        }
        let count = |k: usize| {
            CLEARED_READS[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            k == 0
        };
        let now = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let Some((word, doubted)) = self.clear_known(meta, now) else { return count(1) };
        if !plain_clear_code(word) {
            return count(2);
        }
        if !owned && self.take_for_gpu(key, t) != Some(true) {
            return count(3);
        }
        merge_clear(&mut self.pending_clears, key, meta, Some(word), 0);
        if doubted {
            merge_clear(&mut self.pending_clears, key, meta, None, 0);
            CLEARED_READS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.pending_change += 1;
        self.loose_fills.remove(&meta);
        if bind_clear_metadata(&mut self.meta_of, meta, (key, [0; 2])) {
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        self.meta_now.insert(key, (meta, now));
        count(0)
    }

    fn lookup(&self, key: &ImageKey, storage: bool) -> Option<(ImageKey, &'static str)> {
        let exact = self.map.get(key).map(|i| i.gpu_written);
        if exact == Some(true) {
            if !storage {
                if let Some(k) = self.newer_depth(key) {
                    return Some((k, "depth of"));
                }
            }
            return Some((*key, "exact"));
        }
        if self.gpu_bases.contains(&key.base) {
            if let Some(k) = self.alias(key, true) {
                return Some((k, "alias"));
            }
            if !storage {
                if let Some(k) = self.depth_alias(key) {
                    return Some((k, if key.format == hal::Format::R8_UINT { "stencil of" } else { "depth of" }));
                }
            }
        }
        exact.map(|_| (*key, "exact"))
    }

    /// The depth image reads of color view `key` of a depth plane take: the one that has the
    /// view's last writes copied in (`block_gen`), since its clears and draws after them are only
    /// there. The view itself kept what was stored last: Star Wars Galactic Racer's depth pyramid
    /// of a frame's first half read the last frame's finished depth from it, where the surface
    /// had just been cleared. (Its choice changes with `write_gen` and `block_gen`:
    /// `depth_side_changed`.)
    fn newer_depth(&self, key: &ImageKey) -> Option<ImageKey> {
        if key.ty3d || !matches!(key.format, hal::Format::R32_SFLOAT | hal::Format::R16_UNORM) || !self.depth_feeds.contains(&key.base) || !super::tune::depth_views() {
            return None;
        }
        let f = self.map.get(key).filter(|i| i.write_gen != 0)?;
        self.by_base
            .get(&key.base)?
            .iter()
            .filter_map(|k| self.map.get(k))
            .filter(|i| i.gpu_written && !i.key.ty3d && depth_feed_format(&i.key) == Some(key.format) && i.key.width == key.width && i.key.height == key.height && i.key.layers >= key.layers && i.block_gen >= f.write_gen)
            .max_by_key(|i| i.block_gen)
            .map(|i| i.key)
    }

    /// Block copies pending for the block-compressed textures among `keys`:
    /// the title transcodes streamed textures with compute shaders that store
    /// each 16- or 8-byte block as one R32G32B32A32 / R32G32 texel of a view
    /// whose size is the block grid. Images here do not share memory, so the
    /// blocks are copied into the texture (size-compatible formats) once per
    /// write generation. Mips with partial blocks are left out.
    /// Whether `take_block_copies` may find something for `keys`
    /// (block-compressed images whose guest base GPU work wrote).
    pub fn block_copies_possible(&self, keys: &[ImageKey]) -> bool {
        !self.gpu_bases.is_empty() && keys.iter().any(|k| is_compressed(k.format) && !k.ty3d && self.gpu_bases.contains(&k.base))
    }

    pub fn take_block_copies(&mut self, keys: &[ImageKey]) -> Vec<BlockCopy> {
        let out = self.block_copies(keys);
        // (GPU work writes a texture without its top level (`TOP_OUT`) there: these copies go to
        // the image as it is, the levels it holds; it is made again whole at its next use, whose
        // block copies then write that level too.)
        let whole: Vec<ImageKey> = out.iter().filter(|c| { let d = dropped(&c.key); d > 0 && c.mips.iter().any(|&m| (m as u32) < d) }).map(|c| c.key).collect();
        for c in &out {
            if let Some(f) = c.from.filter(|f| !self.meta_now.contains_key(f) && !c.placed && c.scale == 1 && c.tail.is_none() && c.mips == [0] && block_viewable(&c.key) && f.levels == 1 && f.layers == 1 && !self.never_placed.contains(f)) {
                self.copied.insert(f, Copied { into: c.key, image: c.dst, seq: c.seq, thread: std::thread::current().id(), ticket: super::exec::quiet_ticket() });
            }
            if traced_image(c.key.base) {
                trace_image_event(&c.key, format_args!("block copy into it, mips {:?} layers {}", c.mips, c.layers));
            }
            if let Some(i) = self.map.get_mut(&c.key) {
                i.block_gen = c.seq;
                if let Some(t) = i.layout {
                    i.note_stored_parts(&t, Self::block_copy_parts(c));
                }
            }
        }
        for k in &whole {
            self.make_whole(k, "a block copy reaches its dropped levels");
        }
        out
    }

    /// The texture block view `k` is a view of (`placed`), if any. At a store (`storage`, its write
    /// not counted yet) a view whose blocks are all in its texture becomes one: the title's memory
    /// is the same for both, so its stores need no copy from then on. (A pool of 130 MB was copied
    /// whole for each page streamed into it: ~1 ms of GPU time a frame.)
    fn place_of(&mut self, k: &ImageKey, storage: bool) -> Option<(ImageKey, hal::Image)> {
        if let Some(&p) = self.placed.get(k) {
            if self.map.get(&p.0).is_some_and(|d| d.image == p.1) {
                return Some(p);
            }
            crate::warn!("images: {:#x} {}x{}: the texture its blocks were stored in is gone", k.base, k.width, k.height);
            self.unplace(k, false, "its texture is gone");
            return None;
        }
        if !storage {
            return None;
        }
        let c = self.copied.get_mut(k)?;
        let (now, there) = (self.map.get(k).map(|i| i.write_gen), self.map.get(&c.into).is_some_and(|d| d.image == c.image && !d.gpu_written));
        if now != Some(c.seq) || !there {
            return None;
        }
        // The copy must be behind this store: recorded earlier by this thread, or done.
        if c.thread != std::thread::current().id() && !super::exec::quiet_done(&mut c.ticket) {
            return None;
        }
        let p = (c.into, c.image);
        self.copied.remove(k);
        self.placed.insert(*k, p);
        self.place_changed(k);
        if PLACED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            crate::info!("images: {:#x} {}x{} {:?}: its blocks are stored in the {}x{} {:?} texture itself from now on", k.base, k.width, k.height, k.format, p.0.width, p.0.height, p.0.format);
        }
        Some(p)
    }

    /// Lookups of `k` remembered before name another image.
    fn place_changed(&mut self, k: &ImageKey) {
        base_gen(k.base).fetch_add(1, std::sync::atomic::Ordering::Release);
        LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        gpu_images_changed(2);
    }

    /// Block view `k` has an image of its own again; `keep`: with the blocks stored so far (else the
    /// caller replaces all of it).
    fn unplace(&mut self, k: &ImageKey, keep: bool, why: &str) {
        self.copied.remove(k);
        let Some((into, src)) = self.placed.remove(k) else { return };
        self.place_changed(k);
        if PLACED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            crate::info!("images: {:#x} {}x{} {:?}: an image of its own again ({why})", k.base, k.width, k.height, k.format);
        }
        let Some(img) = self.map.get_mut(k).filter(|_| keep) else { return };
        img.unsequenced_write = true;
        let dst = img.image;
        self.one_shot(|cmd| {
            let cmd = hal::Cmd::raw(cmd);
            let sub = hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            let region = hal::ImageCopy { src_subresource: sub, src_offset: hal::Offset3D::default(), dst_subresource: sub, dst_offset: hal::Offset3D::default(), extent: hal::Extent3D { width: into.width, height: into.height, depth: 1 } };
            let any = hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE;
            cmd.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[hal::MemoryBarrier::new(any, hal::Access::TRANSFER_READ | hal::Access::TRANSFER_WRITE)], &[]);
            cmd.copy_image(src, hal::Layout::General, dst, hal::Layout::General, &[region]);
            cmd.barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, any)], &[]);
        });
    }

    /// The block views placed in texture `into` get images of their own before its guest bytes are
    /// uploaded over it.
    fn unplace_into(&mut self, into: &ImageKey) {
        if self.placed.is_empty() {
            return;
        }
        let views: Vec<ImageKey> = self.placed.iter().filter(|(_, p)| p.0 == *into).map(|(k, _)| *k).collect();
        for k in views {
            self.unplace(&k, true, "its texture is uploaded again");
        }
    }

    /// The (mip, layer)s a block copy writes (`Image::gpu_parts`).
    fn block_copy_parts(c: &BlockCopy) -> Vec<(u32, u32)> {
        let mut want: Vec<(u32, u32)> = Vec::new();
        if c.src != hal::Image::default() {
            for &m in &c.mips {
                for l in 0..c.layers {
                    want.push((m, l));
                }
            }
        }
        if let Some((_, regs)) = &c.tail {
            want.extend(regs.iter().map(|r| (r.0, 0)));
        }
        want
    }

    /// Whether `depth_copies` may find something for `keys` (depth
    /// attachments over memory GPU work wrote through a color view).
    pub fn depth_feed_possible(&self, keys: &[ImageKey]) -> bool {
        !self.depth_feeds.is_empty() && keys.iter().any(|k| depth_feed_format(k).is_some() && self.depth_feeds.contains(&k.base))
    }

    /// Depth images among `keys` whose depth plane GPU work stored through a
    /// color view of the same address and size since it was last copied in:
    /// the title builds its half-resolution depth with a compute shader
    /// (R32 float storage), then depth-tests particles against that memory
    /// as a D32 surface (after a full-screen HTILE resummarize, which has no
    /// counterpart here). Images here do not share memory, so the D32 image
    /// kept its clear (0, the far plane of a reversed-Z depth) and every
    /// particle passed the test: fire and embers showed through walls.
    /// Once per write generation of the source (its storage bindings), so
    /// depth the attachment's own draws write afterwards is kept.
    pub fn depth_copies(&self, keys: &[ImageKey]) -> Vec<DepthCopy> {
        let mut out: Vec<DepthCopy> = Vec::new();
        for k in keys {
            let Some(feed) = depth_feed_format(k) else { continue };
            if k.ty3d || !self.depth_feeds.contains(&k.base) || out.iter().any(|c| c.key == *k) {
                continue;
            }
            let Some(dst) = self.map.get(k) else { continue };
            let src = self
                .by_base
                .get(&k.base)
                .into_iter()
                .flatten()
                .filter_map(|kk| self.map.get(kk))
                .filter(|i| i.gpu_written && i.key.format == feed && !i.key.ty3d && i.key.width == k.width && i.key.height == k.height && i.write_gen > dst.block_gen)
                .max_by_key(|i| i.write_gen);
            let Some(src) = src else { continue };
            out.push(DepthCopy {
                key: *k,
                dst: dst.image,
                src: src.image,
                width: k.width,
                height: k.height,
                layers: k.layers.min(src.key.layers).max(1),
                texel: if feed == hal::Format::R32_SFLOAT { 4 } else { 2 },
                convert: feed == hal::Format::R16_UNORM && k.format == hal::Format::D32_SFLOAT_S8_UINT,
                seq: src.write_gen,
            });
        }
        out
    }

    /// The depth image whose plane color view `feed` (R32 float, R16 unorm) must take before GPU
    /// work uses it as a storage image: one at its address and size that is newer. On the
    /// hardware both are the same memory, so a shader that writes part of the plane leaves the
    /// rest as the depth surface's clear and draws made it; here the view kept what earlier
    /// frames stored (Star Wars Galactic Racer's visibility resolve stores only covered pixels:
    /// old scenery came back as depth where the sky is).
    /// The depth image is the newer one when it took the view's last writes (`block_gen`: every
    /// draw that uses it does first), or when a clear of known value waits for it. A pending
    /// clear of unknown value after the view's writes is those shaders' own update of the HTILE.
    /// The copy, and whether a clear is to be made first.
    pub fn depth_copy_back(&self, feed: &ImageKey) -> Option<(DepthCopy, bool)> {
        if feed.ty3d || !matches!(feed.format, hal::Format::R32_SFLOAT | hal::Format::R16_UNORM) {
            return None;
        }
        let f = self.map.get(feed).filter(|i| i.gpu_written)?;
        let d = self
            .by_base
            .get(&feed.base)
            .into_iter()
            .flatten()
            .filter_map(|k| self.map.get(k))
            .filter(|i| i.gpu_written && !i.key.ty3d && depth_feed_format(&i.key) == Some(feed.format) && i.key.width == feed.width && i.key.height == feed.height)
            .max_by_key(|i| i.block_gen)?;
        let pending = self.pending_clears.get(&d.key);
        let known = pending.is_some_and(|p| p.1.is_some());
        if f.write_gen > d.block_gen && !known {
            return None;
        }
        let copy = DepthCopy { key: d.key, dst: f.image, src: d.image, width: feed.width, height: feed.height, layers: d.key.layers.min(feed.layers).max(1), texel: if feed.format == hal::Format::R32_SFLOAT { 4 } else { 2 }, convert: feed.format == hal::Format::R16_UNORM && d.key.format == hal::Format::D32_SFLOAT_S8_UINT, seq: f.write_gen };
        Some((copy, pending.is_some()))
    }

    /// `depth_copy_back` of `feed` is being made: the depth image holds nothing older than it.
    pub fn depth_copied_back(&mut self, c: &DepthCopy, feed: &ImageKey) {
        if let Some(i) = self.map.get_mut(&c.key) {
            i.block_gen = i.block_gen.max(c.seq);
        }
        // The copied color feed is written outside its storage-bind generation.
        if let Some(i) = self.map.get_mut(feed).filter(|i| i.image == c.dst) {
            i.unsequenced_write = true;
        }
        depth_side_changed(c.key.base);
    }

    pub fn take_depth_copies(&mut self, keys: &[ImageKey]) -> Vec<DepthCopy> {
        let out = self.depth_copies(keys);
        for c in &out {
            if traced_image(c.key.base) {
                trace_image_event(&c.key, format_args!("depth copy into it"));
            }
            if let Some(i) = self.map.get_mut(&c.key) {
                i.block_gen = c.seq;
            }
            depth_side_changed(c.key.base);
        }
        out
    }

    /// The mip tail of block-compressed texture `k` stored through a view
    /// of the tail block (`BlockCopy::tail`), newer than its last copy: the
    /// view, its write generation and the tail mips with whole blocks.
    fn tail_blocks(&self, k: &ImageKey, dst: &Image, bytes: u32) -> Option<(hal::Image, u64, Vec<(u32, u32, u32, u32, u32)>)> {
        let t = dst.layout.as_ref()?;
        let el = elem_log2(t.format)?;
        let lay = tiling::layout(t.sw_mode, el, k.width, k.height, k.levels, true)?;
        let regions: Vec<(u32, u32, u32, u32, u32)> = lay
            .mips
            .iter()
            .enumerate()
            .filter(|(_, m)| m.texel_w % 4 == 0 && m.texel_h % 4 == 0)
            .filter_map(|(i, m)| m.tail.map(|(x, y)| (i as u32, x, y, m.width, m.height)))
            .collect();
        if regions.is_empty() {
            return None;
        }
        let src = self
            .by_base
            .get(&k.base)
            .into_iter()
            .flatten()
            .filter_map(|kk| self.map.get(kk))
            .filter(|i| i.gpu_written && !is_compressed(i.key.format) && !i.key.ty3d && i.key.levels == 1)
            .filter(|i| texel_bytes(i.key.format) == bytes && i.key.width == lay.block_w && i.key.height == lay.block_h && i.write_gen > dst.block_gen)
            .max_by_key(|i| i.write_gen)?;
        Some((src.image, src.write_gen, regions))
    }

    /// The block copies `take_block_copies` would take (nothing marked).
    pub fn block_copies(&self, keys: &[ImageKey]) -> Vec<BlockCopy> {
        let mut out: Vec<BlockCopy> = Vec::new();
        for k in keys {
            if !is_compressed(k.format) || k.ty3d || out.iter().any(|c| c.key == *k) {
                continue;
            }
            if !self.gpu_bases.contains(&k.base) {
                continue;
            }
            let Some(dst) = self.map.get(k) else { continue };
            let (bw, bh) = (k.width.div_ceil(4), k.height.div_ceil(4));
            let bytes = texel_bytes(k.format);
            let src = self
                .by_base
                .get(&k.base)
                .into_iter()
                .flatten()
                .filter_map(|kk| self.map.get(kk))
                .filter(|i| i.gpu_written && !is_compressed(i.key.format) && !i.key.ty3d)
                .filter(|i| texel_bytes(i.key.format) == bytes && i.key.width == bw && i.key.height == bh && i.write_gen > dst.block_gen)
                .max_by_key(|i| i.write_gen);
            let tail = if super::tune::block_tails() { self.tail_blocks(k, dst, bytes) } else { None };
            if src.is_none() && tail.is_none() {
                continue;
            }
            // Each mip from the view that wrote it since the last copy: the
            // whole chain's view where it wrote that level (each storage
            // binding writes its base level), else the tail block's view for
            // a tail mip. (Until 2026-11-11 the chain's view gave only the
            // mips before the tail and the tail view the rest: the title's
            // character texture encoders write mips 4-8 through the chain's
            // view and only the one-block mips through the tail view, so a
            // soldier's face had stale bytes from mip 4 on.)
            let whole = |m: u32| (k.width >> m) > 0 && (k.height >> m) > 0 && (k.width >> m) % 4 == 0 && (k.height >> m) % 4 == 0;
            let main_gen = |m: u32| src.filter(|s| m < s.key.levels).map_or(0, |s| s.mip_gens.get(m as usize).copied().unwrap_or(0));
            let tail_gen = tail.as_ref().map_or(0, |t| t.1);
            let mut mips: Vec<u32> = Vec::new();
            let mut tail_mips: Vec<u32> = Vec::new();
            let mut seq = 0;
            for m in 0..k.levels {
                let g = if whole(m) { main_gen(m) } else { 0 };
                if g > dst.block_gen {
                    mips.push(m);
                    seq = seq.max(g);
                } else if tail_gen > dst.block_gen && tail.as_ref().is_some_and(|t| t.2.iter().any(|r| r.0 == m)) {
                    tail_mips.push(m);
                    seq = seq.max(tail_gen);
                }
            }
            if mips.is_empty() && tail_mips.is_empty() {
                continue;
            }
            let place = src.and_then(|s| self.placed.get(&s.key)).filter(|p| self.map.get(&p.0).is_some_and(|d| d.image == p.1));
            let tail = tail.filter(|_| !tail_mips.is_empty()).map(|(img, _, r)| (img, r.into_iter().filter(|x| tail_mips.contains(&x.0)).collect::<Vec<_>>()));
            out.push(BlockCopy {
                key: *k,
                // (A view placed in another texture: its blocks are there.)
                src: if mips.is_empty() { hal::Image::default() } else { place.map_or(src.map_or(hal::Image::default(), |s| s.image), |p| p.1) },
                dst: dst.image,
                width: bw,
                height: bh,
                placed: place.is_some_and(|p| p.1 == dst.image),
                scale: if place.is_some() { 4 } else { 1 },
                from: src.map(|s| s.key),
                mips,
                layers: src.map_or(1, |s| s.key.layers.min(k.layers).max(1)),
                tail,
                seq,
            });
        }
        out
    }

    /// Notes writes (GPU buffer writes, CP DMA) that cover the metadata of a
    /// rendered surface: fast clears, resolved at the surface's next use.
    /// GPU buffer writes: fast-clear metadata (`note_meta_writes`) and
    /// GPU-owned images overwritten (`note_overwrites`, the sized writes).
    pub fn note_writes(&mut self, writes: &[(u64, u64)], sized: &[(u64, u64)], marked: &[(u64, u64)]) {
        let lookup = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
        if let Some((w, s, g, n)) = &self.last_note {
            if *g == lookup && *n == self.note_gen && w == writes && s == sized {
                return;
            }
        }
        self.note_meta_writes_marked(writes, marked);
        self.note_overwrites_marked(sized, marked);
        self.last_note = Some((writes.to_vec(), sized.to_vec(), lookup, self.note_gen));
    }

    /// The fast-clear metadata a write (`fill`: a fill, which must cover a block's first dword)
    /// over [b, e) reaches: (the surface's metadata address, its image, the layers reached; 0 the
    /// whole image). A layered depth surface's later layers' metadata lies past its address
    /// (`meta_layer_bytes`), so the entries just below `b` are looked at too.
    fn meta_reach(&self, b: u64, e: u64, fill: bool) -> Vec<(u64, ImageKey, u128)> {
        let mut out = Vec::new();
        for (&m, &(k, _)) in self.meta_of.range(..b).rev().take(8) {
            if let Some(per) = meta_layer_bytes(&k) {
                let mask = layers_reached(m, per, k.layers, b, e, fill);
                if mask != 0 {
                    out.push((m, k, mask));
                }
            }
        }
        for (&m, &(k, _)) in self.meta_of.range(b..e) {
            match meta_layer_bytes(&k) {
                Some(per) => {
                    let mask = layers_reached(m, per, k.layers, b, e, fill);
                    if mask != 0 {
                        out.push((m, k, mask));
                    }
                }
                None if !fill || m + 4 <= e => out.push((m, k, 0)),
                None => {}
            }
        }
        // Every other image whose metadata starts at an address reached sees the write too
        // (`meta_now`: each image's metadata as last bound). Above 2048 render lines the title
        // gives its render-size lighting target and a 3840x2160 target one block (0x10ea7f8000,
        // issue #6), and `meta_of` holds one image an address, the last bound, so a fill's clear
        // went to one of them by the binds' timing (824 of 1,446 frames wrong at 3664x2056,
        // -002116). At 2048 lines and below their blocks start apart, each is found by its own
        // address and both see each fill: the same now when they share one.
        // Only images in use now (`META_SHARE_RECENT`) and of the reached image's own format: an
        // image whose `meta_now` is stale (a block the title has since given to another target, or
        // the targets a size change left) or of another kind (a colour image beside a depth
        // surface: a fill's words mean other things) must not take the clear; and a whole-image
        // clear only when the write covers its metadata's start, as above (the review of
        // 2026-11-26).
        if !out.is_empty() {
            let now = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
            let mut more = Vec::new();
            // (`out` holds each address once.)
            for (m2, holder, k2) in out.iter().filter(|o| o.0 != 0).flat_map(|o| self.meta_now.at(o.0).iter().map(|&k2| (o.0, o.1, k2))) {
                if holder.format != k2.format || out.iter().any(|o| o.1 == k2) {
                    continue;
                }
                let Some(img) = self.map.get(&k2) else { continue };
                if img.used.get() + META_SHARE_RECENT < now {
                    continue;
                }
                match meta_layer_bytes(&k2) {
                    Some(per) => {
                        let mask = layers_reached(m2, per, k2.layers, b, e, fill);
                        if mask != 0 {
                            more.push((m2, k2, mask));
                        }
                    }
                    None if m2 >= b && m2 < e && (!fill || m2 + 4 <= e) => more.push((m2, k2, 0)),
                    None => {}
                }
            }
            out.extend(more);
        }
        out
    }

    pub fn note_meta_writes(&mut self, writes: &[(u64, u64)]) {
        self.note_meta_writes_marked(writes, &[]);
    }

    /// `note_meta_writes`, `marked` those of `writes` whose shaders mark their stores (as for
    /// `note_overwrites_marked`): metadata only those reach keeps a watch of its page.
    fn note_meta_writes_marked(&mut self, writes: &[(u64, u64)], marked: &[(u64, u64)]) {
        if !self.loose_fills.is_empty() {
            // (A write's range is what its descriptor spans, often a whole transient heap: the
            // fill stands unless its memory says otherwise when used, as `merge_clear`'s kept.)
            for (&m, f) in self.loose_fills.iter_mut() {
                f.doubted |= writes.iter().any(|&(b, n)| m >= b && m < b.saturating_add(n));
            }
        }
        if self.meta_of.is_empty() {
            return;
        }
        for &(b, n) in writes {
            for (meta, key, layers) in self.meta_reach(b, b.saturating_add(n), false) {
                // A later guest write is handled by the ordinary unknown-clear path.
                self.native_dcc_unknown.remove(&meta);
                // (Every binding of this range a marked one.)
                let is_marked = layers == 0 && !marked.is_empty() && marked.iter().filter(|&&x| x == (b, n)).count() == writes.iter().filter(|&&x| x == (b, n)).count();
                // The first unknown write since a fill or a use: what it finds there is known.
                let first = self.pending_clears.get(&key).is_none_or(|e| e.1.is_some() || e.0 != meta);
                let watch = if is_marked && first { super::fe2::written_watch(meta, CLEAR_SAMPLE) } else { None };
                if let Some(w) = watch {
                    self.meta_watch.insert(key, w);
                } else if first || !is_marked {
                    self.meta_watch.remove(&key);
                }
                // (A fill's value it replaces is kept for the use: `merge_clear`.)
                merge_clear(&mut self.pending_clears, key, meta, None, layers);
                self.pending_change += 1;
                if trace_clears() {
                    crate::info!("trace clears: {:#x} ({:?} {}x{}) pending: write {b:#x}+{n:#x} covers its metadata {meta:#x} (layers {layers:#x}) (for flip {}, {})", key.base, key.format, key.width, key.height, crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1, std::thread::current().name().unwrap_or("?"));
                }
            }
        }
    }

    /// `note_meta_writes` for the writes of a fill of [base, base+len) whose `note_meta_fill`
    /// follows (`fill_note_mode`): the metadata the fill answers for (the same surface, metadata and layers) is
    /// left to the fill, its stored value known. Noted first as a write of unknown data, each
    /// layer's fill of a layered depth surface made the value its earlier layers' fills had
    /// given unknown (one value an image: `merge_clear`), so the surface's uses drained the GPU
    /// to read its metadata back: the shadow atlas three times a flip at 1-2's Gatehouse Hall,
    /// ~1.6 ms each (2026-11-21).
    pub fn note_meta_writes_but_fill(&mut self, writes: &[(u64, u64)], base: u64, len: u64) {
        if self.meta_of.is_empty() {
            return;
        }
        let mode = fill_note_mode();
        if mode == 0 {
            self.note_meta_writes(writes);
            return;
        }
        let filled: Vec<_> = self.meta_reach(base, base.saturating_add(len), true).into_iter().filter(|(_, k, _)| left_to_fill(mode, k)).collect();
        for &(b, n) in writes {
            for (meta, key, layers) in self.meta_reach(b, b.saturating_add(n), false) {
                if filled.iter().any(|&(m, k, l)| m == meta && k == key && l == layers) {
                    continue;
                }
                merge_clear(&mut self.pending_clears, key, meta, None, layers);
                self.pending_change += 1;
                if trace_clears() {
                    crate::info!("trace clears: {:#x} ({:?} {}x{}) pending: write {b:#x}+{n:#x} beside a fill covers its metadata {meta:#x} (layers {layers:#x}) (for flip {}, {})", key.base, key.format, key.width, key.height, crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1, std::thread::current().name().unwrap_or("?"));
                }
            }
        }
    }

    /// What `note_writes` (then `note_meta_fill` for a fill of `fill`)
    /// would note, without noting it (held executors keep their
    /// own: `Exec::held_note`): the fast clears made pending (image,
    /// metadata address, the value when the fill gives it; later entries
    /// win; the writes' metadata the fill answers for left to the fill, as
    /// `note_meta_writes_but_fill`) and the GPU-owned images overwritten.
    pub fn notes_for(&self, writes: &[(u64, u64)], sized: &[(u64, u64)], fill: Option<((u64, u64), u32)>) -> (Vec<(ImageKey, u64, Option<u32>, u128)>, Vec<ImageKey>) {
        let mut clears = Vec::new();
        if !self.meta_of.is_empty() {
            let mode = fill_note_mode();
            // Every entry the fill reaches takes its value after the writes' unknown ones; the
            // writes leave out only those `left_to_fill` (e97f75a's mode 0 had pushed no fill
            // values here, so a held stretch's clears all went unknown: drains at their uses).
            let filled: Vec<_> = fill.map(|((base, len), _)| self.meta_reach(base, base.saturating_add(len), true)).unwrap_or_default();
            for &(b, n) in writes {
                for (meta, key, layers) in self.meta_reach(b, b.saturating_add(n), false) {
                    if left_to_fill(mode, &key) && filled.iter().any(|&(m, k, l)| m == meta && k == key && l == layers) {
                        continue;
                    }
                    clears.push((key, meta, None, layers));
                }
            }
            if let Some(((_, _), v)) = fill {
                for (meta, key, layers) in filled {
                    clears.push((key, meta, Some(v), layers));
                }
            }
        }
        let mut over = Vec::new();
        if !self.owned.is_empty() {
            for &(b, n) in sized {
                self.owned.covered(b, n, |k| {
                    if self.map.get(&k).is_some_and(|i| i.gpu_written) && !over.contains(&k) {
                        over.push(k);
                    }
                });
            }
        }
        (clears, over)
    }

    /// The GPU-owned images a zero fill of [base, base+len) clears as
    /// `zero_filled` chooses them, nothing noted (held executors).
    pub fn zero_fill_targets(&mut self, base: u64, len: u64) -> Vec<(ImageKey, hal::Image, hal::Format)> {
        let mut out = Vec::new();
        if len == 0 || self.owned.is_empty() {
            return out;
        }
        self.owned.covered(base, len, |k| {
            let Some(img) = self.map.get(&k) else { return };
            if img.gpu_written && !is_compressed(k.format) && !self.planes.has_depth(&k) && !out.iter().any(|x: &(ImageKey, hal::Image, hal::Format)| x.0 == k) {
                out.push((k, img.image, k.format));
            }
        });
        for (k, _, _) in &out {
            self.unplace(k, true, "cleared by a fill");
        }
        out
    }

    /// Notes a held executor's own fast clears and overwritten images once
    /// its batches go to the GPU (`Exec::past_commit`): after the notes of
    /// the work before them.
    pub fn apply_held(&mut self, clears: &std::collections::HashMap<ImageKey, PendingClear>, over: &std::collections::HashSet<ImageKey>) {
        for (k, &e) in clears {
            self.native_dcc_unknown.remove(&e.0);
            merge_pending(&mut self.pending_clears, *k, e);
            self.meta_watch.remove(k);
            self.pending_change += 1;
        }
        for k in over {
            self.marked_only.remove(k);
            let Some(img) = self.map.get_mut(k) else { continue };
            if !img.overwritten {
                img.overwritten = true;
                img.unsequenced_write = true;
                self.overwritten_keys.insert(*k);
                self.pending_change += 1;
                self.pending_overwrites += 1;
            }
        }
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// A target bound now with metadata `meta` takes over a fast clear pending on that metadata
    /// under another image (whole images only), and becomes the metadata's image for later
    /// fills. The title reuses one metadata block for two targets in a frame (at a 3840x2160
    /// render, the lighting's output and the HDR HUD layer, 2026-11-24): each is fast-cleared just
    /// before its use, but a fill finds the block's image by its last binding (`meta_of`, which
    /// memoized targets do not refresh), so the HUD layer's clear went to the lighting target:
    /// the layer kept its old contents (anything that moved on the HUD left copies behind, a
    /// closed menu stayed on screen) and the lighting target was cleared before the HUD pass read
    /// it. Whether a clear changed hands.
    pub fn claim_meta(&mut self, key: ImageKey, meta: u64, clear: [u32; 2]) -> bool {
        if meta == 0 {
            return false;
        }
        let others: Vec<ImageKey> = self.pending_clears.iter().filter(|(k, v)| **k != key && v.0 == meta && v.3 == 0).map(|(k, _)| *k).collect();
        for &o in &others {
            if let Some(e) = self.pending_clears.remove(&o) {
                if trace_clears() {
                    crate::info!("trace clears: claim transfer {o:?} -> {key:?}, metadata {meta:#x}, pending {e:?}, previous binding {:?}, destination words {clear:08x?}", self.meta_of.get(&meta));
                }
                merge_pending(&mut self.pending_clears, key, e);
                self.meta_watch.remove(&o);
                self.meta_watch.remove(&key);
                META_CLAIMS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if trace_clears() {
                    crate::info!(
                        "trace clears: {:#x} ({:?} {}x{}) takes the clear pending on {:#x} ({}x{}): bound now with its metadata {meta:#x} (for flip {}, {})",
                        key.base,
                        key.format,
                        key.width,
                        key.height,
                        o.base,
                        o.width,
                        o.height,
                        crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1,
                        std::thread::current().name().unwrap_or("?")
                    );
                }
            }
        }
        if bind_claim_metadata(&mut self.meta_of, meta, (key, clear), meta_claim_rebind()) {
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        self.meta_now.insert(key, (meta, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed)));
        if !others.is_empty() {
            self.pending_change += 1;
        }
        !others.is_empty()
    }

    /// Whether a fast clear is pending on metadata `meta` under another image than `key`.
    pub fn meta_pending_elsewhere(&self, key: ImageKey, meta: u64) -> bool {
        self.pending_clears.iter().any(|(k, v)| *k != key && v.0 == meta)
    }

    /// The metadata image `k` was last bound with (`meta_now`).
    pub fn meta_bound(&self, k: ImageKey) -> Option<u64> {
        self.meta_now.get(&k).map(|v| v.0)
    }

    /// The fast clear of image `k` with metadata at `meta` (`take_clears`'s
    /// entry for a clear a held executor noted itself).
    pub fn fast_clear_of(&self, k: ImageKey, meta: u64, known: Option<u32>, kept: Option<u32>, layers: u128) -> Option<FastClear> {
        let (Some(img), Some(&(_, clear))) = (self.map.get(&k), self.meta_of.get(&meta)) else { return None };
        Some(FastClear { key: k, image: img.image, meta, clear, known, kept, layers })
    }

    /// The fill kernel stored `v` in every word of [base, base+len): the fast
    /// clears pending on metadata inside it read `v` (after `note_writes`
    /// for the same dispatch, which marked them unknown).
    pub fn note_meta_fill(&mut self, base: u64, len: u64, v: u32) {
        self.note_meta_fill_but(base, len, v, None);
    }

    /// `note_meta_fill`, leaving out the images in `skip`.
    fn note_meta_fill_but(&mut self, base: u64, len: u64, v: u32, skip: Option<&std::collections::HashSet<ImageKey>>) {
        if plain_clear_code(v) {
            mark_filled(base);
        }
        self.note_loose_fill(base, len, v);
        if self.meta_of.is_empty() {
            return;
        }
        for (meta, key, layers) in self.meta_reach(base, base.saturating_add(len), true) {
            if skip.is_some_and(|s| s.contains(&key)) {
                continue;
            }
            if trace_clears() {
                crate::info!("trace clears: {:#x} ({:?} {}x{}) pending: fill {base:#x}+{len:#x} of {v:#x} covers its metadata {meta:#x} (layers {layers:#x}) (for flip {}, {})", key.base, key.format, key.width, key.height, crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1, std::thread::current().name().unwrap_or("?"));
            }
            self.native_dcc_unknown.remove(&meta);
            merge_clear(&mut self.pending_clears, key, meta, Some(v), layers);
            // Published for the draws' check without the lock (`pending_hit`). A fill's entry
            // with no write noted before it in the same `with` (`fill_note_mode` 1 and 2) was
            // missing from the published set: draws passed the image by, and the next parallel
            // run's start (`Cp`, every pending clear) applied the clear over what they had drawn
            // (1-1's Start lost the world's geometry in alternate flips, 2026-11-21).
            self.pending_change += 1;
            // A write noted again over it makes it unknown again: not a
            // repeat for the memos of `note_writes` and `Exec::last_notes`.
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether a fill of [base, base+len) may be of metadata no image is known to have.
    /// (Metadata blocks and depth or stencil planes: page-aligned, a few KiB to tens of MiB.)
    pub fn fill_is_loose(&self, base: u64, len: u64) -> bool {
        base & 0xFFF == 0 && (0x1000..=128 << 20).contains(&len) && !self.meta_of.contains_key(&base)
    }

    /// Whether one of `metas` is of no image known (the pending clears by image say nothing of it).
    pub fn metas_unknown(&self, metas: &[u64]) -> bool {
        metas.iter().any(|m| !self.meta_of.contains_key(m) || self.native_dcc_unknown.contains(m))
    }

    #[cfg(target_os = "linux")]
    fn mark_native_dcc_unknown(&mut self, key: ImageKey, meta: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed};
        // The Vulkan image contains the native result; do not resurrect a previous
        // fast clear from the guest's unchanged compression keys or cached clear hints.
        self.native_dcc_unknown.insert(meta);
        self.zero_clears.remove(&meta);
        self.loose_fills.remove(&meta);
        self.meta_watch.remove(&key);
        let _ = filled_slot(meta).compare_exchange(meta, 0, AcqRel, Relaxed);
        self.last_note = None;
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// Notes the fills a held executor kept (`HeldFill`) once its batches go to the GPU, with
    /// `apply_held`: until 2026-12-19 they were noted by no one, and the clear was lost. `used`:
    /// the images its commands used. One of them bound with the metadata since was drawn into
    /// after the fill, if it was the metadata's then: no clear is made pending over that (but
    /// where the stretch stopped at that use, `waited`).
    pub fn apply_held_fills(&mut self, fills: &[HeldFill], used: &std::collections::HashSet<ImageKey>) {
        for f in fills {
            // (An image the held work drew to without this fill's clear keeps what it drew; the
            // other images the fill reaches get their clear: one fill of an allocation may cover
            // several targets' metadata, Codex C9.)
            let skip = (!f.waited).then_some(used);
            let first_used = skip.is_some_and(|u| self.meta_reach(f.base, f.base.saturating_add(4), true).iter().any(|(_, k, _)| u.contains(k)));
            self.note_meta_fill_but(f.base, f.len, f.word, skip);
            if f.doubted && !first_used {
                self.note_meta_writes(&[(f.base, 4)]);
            }
        }
    }

    /// A fill of a block no target known has as metadata, kept for the frame: the target it is
    /// for may be one never bound yet (`unclaimed_fill`).
    fn note_loose_fill(&mut self, base: u64, len: u64, v: u32) {
        if !self.fill_is_loose(base, len) {
            return;
        }
        let now = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if self.loose_fills.len() >= 256 {
            self.loose_fills.retain(|_, f| f.recent(now));
        }
        self.loose_fills.insert(base, LooseFill { word: v, len, frame: now, doubted: false });
        mark_note_pages(base, 4);
    }

    /// The fill that gave the metadata at `meta` its value before any target was bound with it.
    /// An engine fast-clears a target by filling its metadata, then binds it: when its transient
    /// heap moves, every target of the frame is one never seen, and their clears were
    /// lost (the new images start as zeros, which is another colour than the clear's for STAR
    /// WARS Galactic Racer's decal buffers: the whole picture black for a frame, 2026-12-16).
    fn unclaimed_fill(&mut self, meta: u64) -> Option<LooseFill> {
        let f = self.loose_fills.remove(&meta)?;
        f.recent(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed)).then_some(f)
    }

    /// Whether `meta` is a colour target's CMASK (`Surface::cmask`).
    pub fn is_cmask(&self, meta: u64) -> bool {
        self.cmask_meta.contains(&meta)
    }

    /// A fast clear of a CMASK target was applied to its image: its CMASK holds the title's
    /// clear codes again.
    pub fn cmask_cleared(&mut self, meta: u64) {
        self.cmask_expanded.remove(&meta);
    }

    /// The colour target at `base` was fast-cleared to `words` by code 0 of its metadata `meta`;
    /// None: by another code, or not at all.
    pub fn note_zero_clear(&mut self, meta: u64, base: u64, words: Option<[u32; 2]>) {
        match words {
            Some(words) => {
                self.zero_clears.insert(meta, ZeroClear { base, words, frame: super::FRAMES.load(std::sync::atomic::Ordering::Relaxed) });
            }
            None => {
                self.zero_clears.remove(&meta);
            }
        }
    }

    /// Whether CMASK `meta` is to be set to "every quad drawn" now (once after each clear).
    pub fn cmask_to_expand(&mut self, meta: u64) -> bool {
        let first = self.cmask_meta.contains(&meta) && self.cmask_expanded.insert(meta);
        if first {
            self.zero_clears.remove(&meta);
        }
        first
    }

    /// Whether every pending fast clear among `keys` has a known value.
    pub fn clears_known(&self, keys: &[ImageKey]) -> bool {
        keys.iter().all(|k| self.pending_clears.get(k).is_none_or(|&(_, v, _, _)| v.is_some()))
    }

    /// The images with a fast clear pending.
    pub fn pending_clear_keys(&self) -> Vec<ImageKey> {
        self.pending_clears.keys().copied().collect()
    }

    /// Whether any of `keys` has a fast clear pending.
    pub fn clears_pending(&self, keys: &[ImageKey]) -> bool {
        !self.pending_clears.is_empty() && keys.iter().any(|k| self.pending_clears.contains_key(k))
    }

    /// The fast clears pending for `keys` whose value is not known, as the GPU can decide them in
    /// its command stream; None: not all of them can be (layers or levels of their own, writes
    /// that mark no stores). They stay pending (`gated_done`).
    pub fn gated_clears(&mut self, keys: &[ImageKey]) -> Option<Vec<GatedClear>> {
        let mut out: Vec<GatedClear> = Vec::new();
        for (i, k) in keys.iter().enumerate() {
            let Some(&(meta, None, kept, layers)) = self.pending_clears.get(k) else { continue };
            if keys[..i].contains(k) {
                continue;
            }
            let left = |why: usize| {
                CLEARS_LEFT[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            };
            let Some(parts) = gated_parts(k, layers) else { return left(3) };
            let &(_, clear) = self.meta_of.get(&meta)?;
            let Some((buf, at, n, before)) = self.meta_watch.get(k).and_then(|w| w.counters()) else { return left(4) };
            if n != 1 {
                return None;
            }
            let cmask = self.is_cmask(meta);
            for (skip, first, count) in parts {
                let mut views = Vec::with_capacity((k.levels * count) as usize);
                for level in 0..k.levels {
                    for layer in first..first + count {
                        views.push((self.attachment_view(*k, k.format, level, layer).ok()?, (k.width >> level).max(1), (k.height >> level).max(1)));
                    }
                }
                out.push(GatedClear { key: *k, views, meta: meta + skip, clear, cmask, kept, counter: (buf, at), before });
            }
        }
        Some(out)
    }

    /// The clears `gated_clears` gave are recorded: no longer pending.
    pub fn gated_done(&mut self, done: &[GatedClear]) {
        for g in done {
            self.pending_clears.remove(&g.key);
            self.meta_watch.remove(&g.key);
            // (It may hold clear codes again: marked drawn at the next draw, as after a clear.)
            if g.cmask {
                self.cmask_cleared(g.meta);
            }
            self.clears_gated += 1;
            self.pending_change += 1;
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Takes the pending fast clears of `keys`.
    pub fn take_clears(&mut self, keys: &[ImageKey]) -> Vec<FastClear> {
        let mut out = Vec::new();
        for k in keys {
            let Some((meta, mut known, kept, layers)) = self.pending_clears.remove(k) else { continue };
            let watch = self.meta_watch.remove(k);
            self.pending_change += 1;
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            let (Some(img), Some(&(_, clear))) = (self.map.get(k), self.meta_of.get(&meta)) else {
                if trace_clears() {
                    crate::info!("trace clears: {:#x} take: image {} metadata {meta:#x} bound {}: dropped", k.base, self.map.contains_key(k), self.meta_of.contains_key(&meta));
                }
                continue;
            };
            if out.iter().any(|c: &FastClear| c.key == *k) {
                continue;
            }
            if known.is_none() {
                // (The caller waited for the writes: `clears_known`.)
                match watch.as_ref().map(super::fe2::written_since) {
                    Some(Some(false)) => {
                        self.meta_told[kept.is_some() as usize] += 1;
                        // Nothing was stored there: a fill's clear stands; with none pending, the
                        // codes there were taken before, and the image was drawn to since.
                        if kept.is_none() {
                            if trace_clears() {
                                crate::info!("trace clears: {:#x} take: nothing stored in its metadata {meta:#x}: dropped", k.base);
                            }
                            continue;
                        }
                        known = kept;
                    }
                    Some(Some(true)) => self.meta_told[2] += 1,
                    _ => self.meta_told[3] += 1,
                }
            }
            if traced_image(k.base) {
                trace_image_event(k, format_args!("fast clear from metadata {meta:#x} to {clear:08x?}"));
            }
            out.push(FastClear { key: *k, image: img.image, meta, clear, known, kept, layers });
        }
        out
    }

    /// The cached image a T# would use now (fast-clear checks; no side effects).
    /// Whether a T# binds as a depth/stencil view (a rendered depth surface):
    /// the translation compares in hardware there and emulates comparisons
    /// on color views.
    pub fn depth_view(&mut self, t: &Tsharp) -> bool {
        self.resolved_key(t, false).is_some_and(|k| is_depth(k.format))
    }

    pub fn resolved_key(&mut self, t: &Tsharp, storage: bool) -> Option<ImageKey> {
        // (Generations read before the lookup; it holds while they do.)
        use std::sync::atomic::Ordering::Acquire;
        let (gpu_gen, bgen) = (GPU_IMAGES_GEN.load(Acquire), base_gen(t.base).load(Acquire));
        let mk = memo_raw(t);
        if let Some(&(k, g, b)) = self.key_memo.get(&(mk, storage)) {
            if g == gpu_gen && b == bgen {
                tls(|m| {
                    if m.keys.len() >= m.cap {
                        m.keys.clear();
                    }
                    m.keys.insert((mk, storage), (k, g, b));
                });
                return k;
            }
        }
        let k = self.lookup(&Self::key_of(t)?, storage).map(|(k, _)| k);
        if self.key_memo.len() >= MEMO_CAP {
            self.key_memo.clear();
        }
        self.key_memo.insert((mk, storage), (k, gpu_gen, bgen));
        tls(|m| {
            if m.keys.len() >= m.cap {
                m.keys.clear();
            }
            m.keys.insert((mk, storage), (k, gpu_gen, bgen));
        });
        k
    }

    /// Image for a T#: an existing GPU image at that address with a
    /// compatible size, or a texture uploaded from guest memory.
    fn image_for(&mut self, t: &Tsharp, frame: u64, storage: bool) -> Result<ImageKey, String> {
        let key = Self::key_of(t).ok_or_else(|| format!("image format {} unsupported", t.format))?;
        // A texture without its top level (`TOP_OUT`) that the GPU is to write: made again whole
        // below (its top level then uploaded too).
        if storage && top_out(&key) {
            self.make_whole(&key, "the GPU writes it");
        }
        let timed = || holds_on().then(std::time::Instant::now);
        if let Some((k, how)) = self.lookup(&key, storage) {
            if how == "exact" && !self.map[&k].gpu_written {
                let ts = timed();
                self.refresh(key, t, frame)?;
                note_step(0, ts);
            } else if let Some(w) = self.refreshing.get(&k).filter(|w| !w.background && REFRESH_DEFER.with(|d| d.get())) {
                // (Another view of an image whose upload a thread left for
                // after the lock: waited for as `refresh` does.)
                REFRESH_OUT[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let w = w.clone();
                REFRESH_WAITS.with(|v| v.borrow_mut().push(w));
            }
            if how == "exact" {
                self.note_layout(k, t);
            }
            return Ok(k);
        }
        // (Parked when cold, `DS_PURGEABLE`: back as it was if the OS kept its memory, then
        // checked against guest memory as any cached texture is at its lookup.)
        if self.unpark(&key) {
            let ts = timed();
            self.refresh(key, t, frame)?;
            note_step(0, ts);
            self.note_layout(key, t);
            return Ok(key);
        }
        let ts = timed();
        let t_first = std::time::Instant::now();
        let (image, mem, bytes) = self.create_texture(key, storage)?;
        let t_created = std::time::Instant::now();
        if storage && self.only_gpu_zeros(&key, t) {
            self.to_general(image, key.format);
            NEW_ZEROS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            NEW_ZEROS[1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            self.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: false, source: None, source_gen: None, native_source_gen: None, hashes: Some([0; SLICES]), checked_frame: frame, write_gen: 0, unsequenced_write: false, block_gen: 0, gpu_parts: vec![], part_gens: Vec::new(), mip_gens: vec![], span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(frame) });
            self.note_layout(key, t);
            return Ok(key);
        }
        if let Some(m) = first_upload_float_check(&key, t) {
            // (The GPU-written images over the same guest bytes: memory the title reuses for a new
            // target. Their contents never reach guest memory, so the new image starts from
            // whatever the CPU last left there.)
            let end = t.base + m.1;
            let over: Vec<String> = self.map.values().filter(|i| i.gpu_written && i.key.base < end && t.base < i.key.base + i.span.max(1)).take(4).map(|i| format!("{:#x} {}x{}x{} {:?}", i.key.base, i.key.width, i.key.height, i.key.layers, i.key.format)).collect();
            crate::warn!("{}; GPU-written images over its guest bytes: {}", m.0, if over.is_empty() { "none known".to_string() } else { over.join(", ") });
        }
        note_step(1, ts);
        // A texture detiled on the CPU: its first upload after the lock, as
        // its re-uploads are (`RefreshJob`; since 2026-11-02, Castlewall's
        // cold arrival +6% flips/s and p99 -26%). The image is in the cache
        // from now on, its write tracking armed before its bytes are read;
        // threads binding it meanwhile wait for its copy before their work
        // can be submitted, and its hashes are stored with the copy.
        let poison = if storage { poison_first(&key) } else { None };
        let deferred = poison.is_none() && REFRESH_DEFER.with(|d| d.get()) && reupload_on_cpu(&key, t);
        let size = deferred.then(|| elem_log2(t.format).and_then(|el| tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)))).flatten().map(|lay| lay.size(key.layers));
        if let Some(region) = size.and_then(|n| super::track::watch(t.base, n)) {
            let n = size.unwrap_or(0);
            let wait = std::sync::Arc::new(RefreshWait::default());
            self.refreshing.insert(key, wait.clone());
            FIRST_OUT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            REFRESH_JOBS.with(|j| j.borrow_mut().push(RefreshJob { key, image, t: *t, region, range: (t.base, n), parts: None, all: true, cause: 0, remap: None, wait, first: true, keep: Vec::new() }));
            self.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: false, source: Some(region), source_gen: super::track::gen_of(region), native_source_gen: None, hashes: Some([0; SLICES]), checked_frame: frame, write_gen: 0, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(frame) });
            self.note_layout(key, t);
            return Ok(key);
        }
        let ts = timed();
        let t_up = std::time::Instant::now();
        let uploaded = {
            UPLOAD_STORAGE.with(|c| c.set(storage));
            let r = self.upload(image, key, t);
            UPLOAD_STORAGE.with(|c| c.set(false));
            note_step(3, ts);
            r
        };
        let t_uploaded = std::time::Instant::now();
        let source = match uploaded {
            Ok(s) => Some(s),
            Err(e) => {
                self.report(format!("texture {:#x} ({}x{} format {} sw_mode {}): {e}; contents undefined", t.base, t.width, t.height, t.format, t.sw_mode));
                self.to_general(image, key.format);
                None
            }
        };
        if let Some(v) = poison {
            crate::info!("images: {:#x} {}x{}x{}{} {:?} starts full of {v} at flip {frame} (DS_POISON_FIRST)", key.base, key.width, key.height, key.layers, if key.ty3d { " 3D" } else { "" }, key.format);
            self.one_shot(|cmd| {
                let range = hal::Subresources { aspects: aspects(key.format), base_level: 0, levels: hal::Subresources::REMAINING, base_layer: 0, layers: hal::Subresources::REMAINING };
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([v; 4]), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
        }
        let _ = frame;
        // CPU writes to the source re-upload it (write tracking).
        let ts = timed();
        let region = source.and_then(|(b, n)| super::track::watch(b, n));
        note_step(4, ts);
        if source.is_some() && region.is_none() {
            self.report(format!("texture {:#x} is not write-tracked (read-only or unmapped pages): later CPU updates are not seen", t.base));
        }
        let ts = timed();
        let t_watched = std::time::Instant::now();
        let hashes = source.map(|(b, n)| all_hashes(b, n)).unwrap_or([0; SLICES]);
        note_step(5, ts);
        // First uploads of 30 ms or more: where their time went (diagnosis; the upload's own
        // line, `images: GPU-detiled upload of` or `images: upload of`, splits its part).
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
        let now = std::time::Instant::now();
        if ms(t_first, now) >= 30.0 {
            crate::info!(
                "images: first upload of {:#x} {}x{}x{} {:?} ({} KiB) took {:.0} ms: the image {:.0}, the upload {:.0}, its write tracking {:.0}, its sampled hashes {:.0}",
                t.base,
                key.width,
                key.height,
                key.layers,
                key.format,
                source.map(|s| s.1 >> 10).unwrap_or(0),
                ms(t_first, now),
                ms(t_first, t_created),
                ms(t_up, t_uploaded),
                ms(t_uploaded, t_watched),
                ms(t_watched, now)
            );
        }
        self.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: false, source: region, source_gen: region.and_then(super::track::gen_of), native_source_gen: None, hashes: Some(hashes), checked_frame: frame, write_gen: 0, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(frame) });
        self.note_layout(key, t);
        Ok(key)
    }

    /// Whether a new image the GPU is to store into starts as zeros without its guest bytes being
    /// uploaded: every byte lies under images the GPU wrote, none of them written through a buffer
    /// since (a transient target placed at another address of its heap), and they are zeros
    /// wherever looked at. (Such targets came back every few frames, each sending up to 130 MB of
    /// zeros over the bus: 5 ms of the card's time apiece, the hitches while driving.)
    fn only_gpu_zeros(&self, key: &ImageKey, t: &Tsharp) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS_NEW_ZEROS").map_or(true, |v| v != "0")) || key.ty3d || is_compressed(key.format) || t.base_level != 0 || poison_first(key).is_some() {
            return false;
        }
        let Some(size) = elem_log2(t.format).and_then(|el| tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, false)).map(|l| l.size(key.layers)) else { return false };
        if size < NEW_ZEROS_MIN || !super::cp::guest_readable(t.base, size) {
            return false;
        }
        let end = t.base + size;
        let mut spans = Vec::new();
        for i in self.map.values() {
            if i.gpu_written && i.key.base < end && t.base < i.key.base + i.span {
                if i.overwritten {
                    return false;
                }
                spans.push((i.key.base, i.key.base + i.span));
            }
        }
        covers(&mut spans, t.base, end) && (t.base..end - 256).step_by(64 << 10).all(|a| unsafe { std::slice::from_raw_parts(a as *const u64, 32) }.iter().all(|&w| w == 0))
    }

    /// Remembers the guest layout of an image from a T# that describes it
    /// exactly (its span and a T# to upload it with again).
    fn note_layout(&mut self, k: ImageKey, t: &Tsharp) {
        let Some(img) = self.map.get_mut(&k) else { return };
        if img.layout.is_some() || k.ty3d {
            return;
        }
        let Some(el) = elem_log2(t.format) else { return };
        if let Some(lay) = tiling::layout(t.sw_mode, el, k.width, k.height, k.levels, is_block(t.format)) {
            img.span = lay.size(k.layers);
            img.layout = Some(*t);
            self.index_owned(k);
        }
    }

    /// Indexes a GPU-owned image with a known span (`note_overwrites`).
    fn index_owned(&mut self, k: ImageKey) {
        let Some(img) = self.map.get(&k) else { return };
        if !img.gpu_written || img.span == 0 {
            return;
        }
        let span = img.span;
        if self.owned.insert(k.base, span, k) {
            mark_note_pages(k.base, span);
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Notes GPU buffer writes and CP DMA writes (sized ranges, not unbounded
    /// pointers) over GPU-owned images. The title clears some of its render
    /// targets and volumes through a buffer view of their memory (the
    /// volumetric fog's density volume is filled with zeros by a compute
    /// shader every frame, then fog volumes are drawn into its slices);
    /// images here do not share memory with buffers, so an image whose guest
    /// bytes a write covers entirely takes its contents from guest memory at
    /// its next use (`reload_overwritten`). Writes over part of an image are
    /// reported, not applied: the rest of its guest bytes are stale.
    /// Diagnosis: GPU-owned images uploaded again after a buffer write covered them, by image
    /// (base, width, height, format): [count, last covering write's base, its bytes].
    pub fn overwrite_census() -> String {
        let g = OVERWRITE_CENSUS.lock();
        let mut v: Vec<(&(u64, u32, u32, String), &[u64; 3])> = g.iter().collect();
        v.sort_by(|a, b| b.1[0].cmp(&a.1[0]));
        v.iter().take(8).map(|((b, w, h, f), c)| format!("{b:#x} {w}x{h} {f} {}x (last by write {:#x}+{:#x})", c[0], c[1], c[2])).collect::<Vec<_>>().join(", ")
    }

    pub fn note_overwrites(&mut self, writes: &[(u64, u64)]) {
        self.note_overwrites_marked(writes, &[]);
    }

    /// `note_overwrites` for shader buffer writes, `marked` those of `writes` bound from front
    /// end 2's mirror by shaders that mark their stores (`Bound::marked_writes`). An image those
    /// alone cover keeps a watch of the write-back's record of its pages taken now, before the
    /// work recorded after this note runs (`fe2::written_watch`): its reload looks there first.
    pub fn note_overwrites_marked(&mut self, writes: &[(u64, u64)], marked: &[(u64, u64)]) {
        if writes.is_empty() || self.owned.is_empty() {
            return;
        }
        // (Covering an image, and not a much larger range that happens to contain it, a pool or
        // heap binding: `SpanIndex::covered`.)
        let mut keys = Vec::new();
        for &(b, n) in writes {
            keys.clear();
            self.owned.covered(b, n, |k| keys.push(k));
            // (A borrowed texture shows its memory: a write over part of it counts too.)
            for (k, _) in self.borrowed.iter() {
                let span = self.map.get(k).map_or(0, |i| i.span);
                if k.base < b.saturating_add(n) && b < k.base + span && !keys.contains(k) {
                    keys.push(*k);
                }
            }
            for &k in &keys {
                let Some(img) = self.map.get_mut(&k).filter(|i| i.gpu_written) else { continue };
                let span = img.span;
                if traced_image(k.base) {
                    trace_image_event(&k, format_args!("GPU buffer write {b:#x}+{n:#x} covers it (overwritten {})", img.overwritten));
                }
                // (Every binding of this range a marked one.)
                let is_marked = !marked.is_empty() && marked.iter().filter(|&&x| x == (b, n)).count() == writes.iter().filter(|&&x| x == (b, n)).count();
                if !img.overwritten {
                    img.overwritten = true;
                    img.unsequenced_write = true;
                    self.overwritten_keys.insert(k);
                    self.pending_change += 1;
                    self.pending_overwrites += 1;
                    let ww = is_marked.then(|| super::fe2::written_watch(k.base, span)).flatten();
                    match ww {
                        Some(w) => {
                            self.marked_only.insert(k, w);
                        }
                        None => {
                            self.marked_only.remove(&k);
                        }
                    }
                } else if !is_marked {
                    self.marked_only.remove(&k);
                }
                OVERWRITE_BY.lock().insert(k.base, (b, n));
            }
        }
    }

    /// The fill kernel stores zeros over [base, base+len) (`tune
    /// zero_fill_clears`): the GPU-owned images it covers as
    /// `note_overwrites` counts covering are cleared by the caller right after
    /// the fill, in its batch (returned), instead of being marked overwritten
    /// (which made their next user wait for the GPU, scan their guest bytes
    /// for zeros and clear them: ~6,300 per gate run, ~0.4 ms each on the
    /// graphics command processor). Compressed formats keep that path.
    /// The parts of guest [base, base+len) under GPU-written uncompressed
    /// images used in the last FILL_FRESH frames and under no image uploaded
    /// from guest memory (merged, clipped to the range): bytes nothing reads
    /// from guest memory (such images are never written back there), which a
    /// zero fill need not store (`tune fill_partial`; an image not used
    /// lately may be memory the title uses otherwise now, so its bytes are
    /// stored). Empty when an image over the range has no known span. Every
    /// image is looked at, as `fill_covered` does.
    pub fn gpu_written_spans(&self, base: u64, len: u64) -> Vec<(u64, u64)> {
        const FILL_FRESH: u64 = 8;
        let mut plus: Vec<(u64, u64)> = Vec::new();
        let mut minus: Vec<(u64, u64)> = Vec::new();
        if len == 0 || self.owned.is_empty() {
            return plus;
        }
        let end = base.saturating_add(len);
        let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        for (k, img) in self.map.iter() {
            if k.base >= end || k.base.saturating_add(img.span.max(1)) <= base {
                continue;
            }
            if img.span == 0 {
                return Vec::new();
            }
            let part = (k.base.max(base), k.base.saturating_add(img.span).min(end));
            if !img.gpu_written || is_compressed(k.format) {
                minus.push(part);
            } else if frame.saturating_sub(img.used.get()) <= FILL_FRESH {
                plus.push(part);
            }
        }
        let merge = |mut v: Vec<(u64, u64)>| -> Vec<(u64, u64)> {
            v.sort_unstable();
            let mut m: Vec<(u64, u64)> = Vec::with_capacity(v.len());
            for (a, b) in v {
                match m.last_mut() {
                    Some(x) if a <= x.1 => x.1 = x.1.max(b),
                    _ => m.push((a, b)),
                }
            }
            m
        };
        let (plus, minus) = (merge(plus), merge(minus));
        // plus minus minus: the parts no other image shares.
        let mut out = Vec::with_capacity(plus.len());
        for (a, b) in plus {
            let mut at = a;
            for &(x, y) in &minus {
                if y <= at || x >= b {
                    continue;
                }
                if x > at {
                    out.push((at, x));
                }
                at = at.max(y);
                if at >= b {
                    break;
                }
            }
            if at < b {
                out.push((at, b));
            }
        }
        out
    }

    /// (Depth surfaces are cleared by the plane: `plane_fills`.)
    pub fn zero_filled(&mut self, base: u64, len: u64) -> Vec<(hal::Image, hal::Format)> {
        let mut out = Vec::new();
        if len == 0 || self.owned.is_empty() {
            return out;
        }
        let mut keys = Vec::new();
        self.owned.covered(base, len, |k| keys.push(k));
        for k in keys {
            if !self.map.get(&k).is_some_and(|i| i.gpu_written) || is_compressed(k.format) || self.planes.has_depth(&k) {
                continue;
            }
            self.unplace(&k, false, "cleared by a fill");
            let Some(img) = self.map.get_mut(&k) else { continue };
            img.unsequenced_write = true;
            if img.overwritten {
                img.overwritten = false;
                self.overwritten_keys.remove(&k);
                self.pending_overwrites = self.pending_overwrites.saturating_sub(1);
            }
            self.marked_only.remove(&k);
            self.pending_change += 1;
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            self.overwrite_clears += 1;
            ZERO_FILL_CLEARS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if trace_clears() {
                crate::info!("trace clears: {:#x} ({:?} {}x{}) zero-filled by a fill {base:#x}+{len:#x} (for flip {}, {})", k.base, k.format, k.width, k.height, crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1, std::thread::current().name().unwrap_or("?"));
            }
            out.push((img.image, k.format));
        }
        out
    }

    /// The depth and stencil planes a fill of [base, base+len) with `v` covers, to clear to the
    /// value it stores in the batch that records the fill (`Planes::fills`); with each, the
    /// image if all its depth is replaced (an overwrite noted before needs no reload).
    pub fn plane_fills(&self, base: u64, len: u64, v: u32) -> Vec<(Option<ImageKey>, ImageClear)> {
        let fills = self.planes.fills(base, len, v);
        fills.iter().filter_map(|f| Some((f.whole_depth().then_some(f.key), ImageClear::of_plane(self.map.get(&f.key)?.image, f)))).collect()
    }

    /// What a new depth surface's planes hold: the values of the fills of them just before (an
    /// engine clears a transient depth buffer, then binds it for the first time), else zeros.
    /// (A fill a later write's range covers counts too: such a range is often a whole heap.)
    fn first_depth(&self, s: &Surface) -> (f32, u32) {
        let now = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let value = |base: u64, i: usize| {
            let t = s.planes[i]?;
            let f = self.loose_fills.get(&base).filter(|f| f.recent(now))?;
            let size = tiling::layout(t.sw, t.elem_log2, s.width, s.height, s.levels, false)?.size(s.layers);
            if f.len < size { None } else { super::planes::plane_value(i == 1, t.elem_log2, f.word) }
        };
        (value(s.base, 0).map_or(0.0, |v| v.0), value(s.stencil_base, 1).map_or(0, |v| v.1))
    }

    /// Evicts uploaded images not used for EVICT_AGE frames, least recently
    /// used first, until `want` bytes are freed: (the images to destroy,
    /// bytes, images left). A texture evicted is uploaded again from guest
    /// memory at its next use.
    /// The `n` largest cached images, one clause each (eviction reports).
    /// Images the GPU wrote (kept for the session): [their bytes, those unused for `age` flips
    /// or more] (the over-budget warning: what moving cold ones to system memory could free).
    fn gpu_written_census(&self, frame: u64, age: u64) -> (u64, u64) {
        self.map.values().filter(|i| i.gpu_written).fold((0, 0), |(all, cold), i| (all + i.bytes, cold + if frame.saturating_sub(i.used.get()) >= age { i.bytes } else { 0 }))
    }

    /// Images the GPU wrote: (their count, the guest memory their spans cover together (an image
    /// never seen through a T# counted by its own size), the images whose span overlaps another's,
    /// those images' bytes). Many over little guest memory
    /// is a pool of render targets the title places differently shaped targets in (Unreal's
    /// transient targets): each shape kept for the session though the title holds one at a time.
    fn gpu_written_overlap(&self) -> (usize, u64, usize, u64) {
        let mut v: Vec<(u64, u64, u64)> = self.map.iter().filter(|(_, i)| i.gpu_written).map(|(k, i)| (k.base, k.base + if i.span > 0 { i.span } else { i.bytes.max(1) }, i.bytes)).collect();
        v.sort_unstable();
        let (mut union, mut cur) = (0u64, (0u64, 0u64));
        let mut overlapping = vec![false; v.len()];
        let mut reach = (0u64, usize::MAX);
        for (j, &(lo, hi, _)) in v.iter().enumerate() {
            if lo < reach.0 {
                overlapping[j] = true;
                if reach.1 != usize::MAX { overlapping[reach.1] = true; }
            }
            if hi > reach.0 { reach = (hi, j); }
            if lo >= cur.1 {
                union += cur.1 - cur.0;
                cur = (lo, hi);
            } else {
                cur.1 = cur.1.max(hi);
            }
        }
        union += cur.1 - cur.0;
        let (n, b) = v.iter().zip(&overlapping).filter(|p| *p.1).fold((0, 0), |(n, b), (x, _)| (n + 1, b + x.2));
        (v.len(), union, n, b)
    }

    /// Bytes in video memory of [images the GPU wrote, textures], and the `n` largest images there
    /// (the over-budget census: what holds video memory on a small card).
    fn video_census(&self, n: usize) -> (u64, u64, String) {
        let (mut gw, mut tex) = (0u64, 0u64);
        let mut v: Vec<(&ImageKey, &Image)> = Vec::new();
        for (k, i) in self.map.iter() {
            if <hal::B as hal::Backend>::in_system(&i.mem) {
                continue;
            }
            if i.gpu_written { gw += i.bytes } else { tex += i.bytes }
            v.push((k, i));
        }
        v.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
        let top = v.iter().take(n).map(|(k, i)| format!("{}x{}x{} {:?} {} MiB{}", k.width, k.height, k.layers, k.format, i.bytes >> 20, if i.gpu_written { " GPU-written" } else { "" })).collect::<Vec<_>>().join(", ");
        (gw, tex, top)
    }

    /// Textures (not GPU-written): [their bytes, about those of the top mip of the large ones (1024
    /// texels or more on a side, two levels or more: 3/4 of a full chain's bytes)] (the over-budget
    /// census: what fewer mips on small cards could free).
    fn texture_census(&self) -> (u64, u64) {
        self.map.values().filter(|i| !i.gpu_written).fold((0, 0), |(all, top), i| {
            let k = &i.key;
            let large = (k.width >= 1024 || k.height >= 1024) && k.levels >= 2 && !k.ty3d;
            (all + i.bytes, top + if large { i.bytes / 4 * 3 } else { 0 })
        })
    }

    fn largest(&self, n: usize) -> String {
        let mut v: Vec<(&ImageKey, &Image)> = self.map.iter().collect();
        v.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
        let parts: Vec<String> = v
            .iter()
            .take(n)
            .map(|(k, i)| format!("{} MiB at {:#x} {}x{}x{} {:?} {} mips{}{}", i.bytes >> 20, k.base, k.width, k.height, k.layers, k.format, k.levels, if k.ty3d { " 3D" } else { "" }, if i.gpu_written { " GPU-written" } else { "" }))
            .collect();
        parts.join(", ")
    }

    /// Textures in system memory (`slab::Mem::in_system`), none written by the GPU or holding
    /// GPU-written blocks, none with an upload pending (`refreshing`: its commit would find the
    /// image gone and release its waiters, a batch that bound it sampling what was there) or used
    /// in the last `PROMOTE_AGE` flips, evicted up to `room` bytes, most recently used first: they
    /// come back to video memory at their next use (`create_texture`, no pressure then).
    fn promote(&mut self, frame: u64, room: u64) -> Vec<Evicted> {
        let mut cands: Vec<(u64, ImageKey, u64)> = self
            .map
            .iter()
            .filter(|(k, i)| <hal::B as hal::Backend>::in_system(&i.mem) && !i.gpu_written && i.gpu_parts.is_empty() && !self.refreshing.contains_key(*k) && frame.saturating_sub(i.used.get()) >= PROMOTE_AGE && !big_on_small_card(k))
            .map(|(k, i)| (i.used.get(), *k, i.bytes))
            .collect();
        cands.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
        let (mut out, mut moved) = (Vec::new(), 0u64);
        for (_, k, bytes) in cands {
            if moved + bytes > room {
                continue;
            }
            if let Some((e, b, _)) = self.drop_image(&k) {
                moved += b;
                out.push(e);
            }
        }
        out
    }

    /// The GPU-written image in system memory to move back to video memory next: the largest of at
    /// most `room` bytes that work used in the last `PROMOTE_USED` flips (`promote_written`).
    fn written_to_promote(&self, frame: u64, room: u64) -> Option<ImageKey> {
        self.map
            .iter()
            .filter(|(k, i)| {
                <hal::B as hal::Backend>::in_system(&i.mem) && i.gpu_written && i.bytes <= room && frame.saturating_sub(i.used.get()) <= PROMOTE_USED && !self.refreshing.contains_key(*k) && !big_on_small_card(k)
            })
            .max_by_key(|(_, i)| i.bytes)
            .map(|(k, _)| *k)
    }

    /// The images in system memory, largest first, with what decides whether they move back.
    fn system_census(&self, frame: u64, n: usize) -> String {
        let mut v: Vec<(&ImageKey, &Image)> = self.map.iter().filter(|(_, i)| <hal::B as hal::Backend>::in_system(&i.mem)).collect();
        v.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
        let one = |(k, i): &(&ImageKey, &Image)| {
            format!("{:#x} {}x{}x{} {:?} {} MiB {}used {} flips ago{}", k.base, k.width, k.height, k.layers, k.format, i.bytes >> 20, if i.gpu_written { "GPU-written " } else if !i.gpu_parts.is_empty() { "GPU-written in part " } else { "" }, frame.saturating_sub(i.used.get()), if self.refreshing.contains_key(*k) { " refreshing" } else { "" })
        };
        format!("{} images, {} MiB: {}", v.len(), v.iter().map(|x| x.1.bytes).sum::<u64>() >> 20, v.iter().take(n).map(one).collect::<Vec<_>>().join("; "))
    }

    /// Makes GPU-written image `key` again in video memory, with its contents: what is known of it
    /// stays. The caller has completed the work that used it. False: no video memory was had.
    pub fn promote_image(&mut self, key: ImageKey) -> Result<bool, String> {
        let Some(i) = self.map.get(&key) else { return Ok(false) };
        let (bytes, span, layout, mip_gens, block_gen, overwritten, writer) = (i.bytes, i.span, i.layout, i.mip_gens.clone(), i.block_gen, i.overwritten, i.writer);
        self.grow_layers(key, key.layers)?;
        let Some(i) = self.map.get_mut(&key) else { return Ok(false) };
        (i.span, i.layout, i.mip_gens, i.block_gen, i.overwritten, i.writer) = (span, layout, mip_gens, block_gen, overwritten, writer);
        let moved = !<hal::B as hal::Backend>::in_system(&i.mem);
        if moved {
            hal::note_promoted(1);
        } else {
            PROMOTE_NEXT_MS.store(pressure_clock_ms() + 10_000, std::sync::atomic::Ordering::Relaxed);
        }
        LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        gpu_images_changed(3);
        crate::info!("images: GPU-written {:#x} {}x{}x{} {:?} ({} MiB) {}", key.base, key.width, key.height, key.layers, key.format, bytes >> 20, if moved { "moved back to video memory" } else { "stays in system memory: no video memory was had" });
        Ok(moved)
    }

    /// `DS_PURGEABLE`: uploaded textures unused for `EVICT_AGE` flips leave the cache as eviction
    /// takes them (the same ones: not GPU-written, no GPU-written blocks, write-tracked), but are
    /// kept aside, their write tracking on. Once no batch can name them (`exec::quiet_done`)
    /// their memory turns purgeable: the OS takes it back under memory pressure and it leaves
    /// the footprint. A lookup of the same key takes one back (`unpark`): as it was when the OS
    /// kept its memory, then refreshed from guest memory as every cached texture is at its
    /// lookup; made anew and uploaded, as after an eviction, when the OS took it. Returns the
    /// textures parked and their bytes.
    fn park_cold(&mut self, frame: u64) -> (usize, u64) {
        let keys: Vec<ImageKey> = self
            .map
            .iter()
            .filter(|(k, i)| {
                !i.gpu_written
                    && i.gpu_parts.is_empty()
                    && i.source.is_some()
                    && !i.overwritten
                    && frame.saturating_sub(i.used.get()) >= EVICT_AGE
                    && !<hal::B as hal::Backend>::in_system(&i.mem)
                    && !self.refreshing.contains_key(*k)
                    && !self.pending_clears.contains_key(*k)
                    && !self.meta_now.contains_key(*k)
                    && !self.owned.contains(k.base, k)
            })
            .map(|(k, _)| *k)
            .filter(|k| !self.stencil_of.values().any(|v| v == k) && !self.meta_of.values().any(|v| v.0 == *k))
            .collect();
        let (mut n, mut bytes) = (0, 0);
        for k in keys {
            if self.upload_pending(self.map[&k].image) {
                continue;
            }
            let Some(img) = self.map_remove(&k) else { continue };
            self.pending_change += 1;
            self.last_note = None;
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            n += 1;
            bytes += img.bytes;
            PARK_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.parked.insert(k, Parked { img, ticket: super::exec::quiet_ticket(), volatile: false, at: frame });
        }
        (n, bytes)
    }

    /// Parked textures no batch can name any more made purgeable; those past `cap` bytes, the
    /// longest parked first, destroyed. Returns the purgeable bytes.
    fn park_settle(&mut self, cap: u64) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        for p in self.parked.values_mut() {
            if !p.volatile && super::exec::quiet_done(&mut p.ticket) {
                if <hal::B as hal::Backend>::set_purgeable(p.img.image, true).is_some() {
                    p.volatile = true;
                    PARK_STATS[1].fetch_add(1, Relaxed);
                }
            }
        }
        let mut total: u64 = self.parked.values().map(|p| p.img.bytes).sum();
        if total > cap {
            let mut by_age: Vec<(u64, ImageKey)> = self.parked.iter().map(|(k, p)| (p.at, *k)).collect();
            by_age.sort_unstable_by_key(|e| e.0);
            for (_, k) in by_age {
                if total <= cap {
                    break;
                }
                if let Some(p) = self.parked.remove(&k) {
                    total -= p.img.bytes;
                    self.unpark_drop(p, 5);
                }
            }
        }
        let v = self.parked.values().filter(|p| p.volatile).map(|p| p.img.bytes).sum();
        PARKED_BYTES.store(v, Relaxed);
        // (Those whose memory the OS took meanwhile, for the log.)
        let gone: u64 = self.parked.values().filter(|p| p.volatile && <hal::B as hal::Backend>::purged(p.img.image) == Some(true)).map(|p| p.img.bytes).sum();
        PURGED_NOW.store(gone, Relaxed);
        v
    }

    /// Takes `key`'s parked texture back into the cache: false when there is none, or the OS
    /// took its memory (then destroyed: the caller makes it anew).
    fn unpark(&mut self, key: &ImageKey) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(p) = self.parked.remove(key) else { return false };
        if p.volatile {
            PARKED_BYTES.fetch_sub(p.img.bytes.min(PARKED_BYTES.load(Relaxed)), Relaxed);
            if <hal::B as hal::Backend>::set_purgeable(p.img.image, false) == Some(false) {
                self.unpark_drop(p, 3);
                return false;
            }
        }
        PARK_STATS[2].fetch_add(1, Relaxed);
        let img = p.img;
        img.used.stamp(super::FRAMES.load(Relaxed));
        self.map_insert(*key, img);
        true
    }

    /// Destroys a parked texture once no batch can name it (`why`: the `PARK_STATS` slot).
    fn unpark_drop(&mut self, p: Parked, why: usize) {
        PARK_STATS[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(id) = p.img.source {
            super::track::unwatch(id);
        }
        let img = p.img;
        let views = img.views.values().copied().collect();
        super::exec::bury_images(vec![Evicted { image: img.image, mem: img.mem, views, bytes: img.bytes }]);
    }

    /// Images the GPU wrote whose guest memory a different GPU-written image has been written
    /// over since their last use, unused for `EVICT_AGE` flips: (last use, key), eviction
    /// candidates. On the console that memory now holds the other image's bytes, so such an
    /// image's contents are gone there too; made again at a later use as any image not cached.
    /// Unreal's transient render targets place differently shaped targets in one pool's memory
    /// (STAR WARS Galactic Racer, 2026-12-14: 1,928 GPU-written images over 3,593 MiB of guest
    /// memory, 1,059 of them, 14,246 MiB, over memory another held): each shape was kept for
    /// the session, and video memory ran out at a track load. Not an image unused for long
    /// alone (a level load's data drawn much later, `EVICT_AGE`), not one with GPU-written
    /// blocks (`gpu_parts`), not one whose overlapping images only read it.
    fn superseded(&self, frame: u64) -> Vec<(u64, ImageKey)> {
        self.superseded_for(frame, if under_pressure() { SUPERSEDED_AGE_PRESSURE } else { EVICT_AGE })
    }

    /// Drops the large images `superseded_for` `RETIRE_AGE` flips: their memory goes to the
    /// targets the title makes next (`slab::keeping`). At most `RETIRE_MAX` bytes.
    fn retire(&mut self, frame: u64) -> Vec<Evicted> {
        let (mut out, mut bytes) = (Vec::new(), 0u64);
        let waiting = self.superseded_for(frame, MOVED_AGE);
        let held: u64 = waiting.iter().filter_map(|(_, k)| self.map.get(k)).map(|i| i.bytes).filter(|&b| b >= RETIRE_FROM).sum();
        let age = retire_age(held);
        for (_, k) in waiting.into_iter().filter(|&(used, _)| frame.saturating_sub(used) >= age) {
            if bytes >= RETIRE_MAX || self.map.get(&k).is_none_or(|i| i.bytes < RETIRE_FROM) {
                continue;
            }
            if let Some((e, n, _)) = self.drop_image(&k) {
                bytes += n;
                out.push(e);
            }
        }
        RETIRED[0].fetch_add(out.len() as u64, std::sync::atomic::Ordering::Relaxed);
        RETIRED[1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        out
    }

    /// The large images (`RETIRE_FROM`) by how many flips ago they were last used: how much of the
    /// video memory they hold the title still needs (a status line and, with the card nearly
    /// full, the log).
    fn large_line(&self, frame: u64) -> String {
        const AGES: [u64; 5] = [2, 10, 30, 120, u64::MAX];
        let over: std::collections::HashSet<ImageKey> = self.superseded_for(frame, 0).into_iter().map(|(_, k)| k).collect();
        // [images, MiB, of them written over since, MiB] per age.
        let mut t = [[0u64; 4]; AGES.len()];
        let mut rest = [0u64; 2];
        // Those unused the longest: what they are, and whether the title still has their memory
        // mapped (one whose memory is gone cannot be read again as it is).
        let mut old: Vec<(u64, u64, &ImageKey, bool)> = Vec::new();
        for (k, i) in self.map.iter().filter(|(_, i)| i.bytes >= RETIRE_FROM) {
            if !i.gpu_written {
                rest[0] += 1;
                rest[1] += i.bytes;
                continue;
            }
            let b = &mut t[AGES.iter().position(|&a| frame.saturating_sub(i.used.get()) <= a).unwrap_or(AGES.len() - 1)];
            b[0] += 1;
            b[1] += i.bytes;
            let unused = frame.saturating_sub(i.used.get());
            if unused > AGES[3] {
                old.push((i.bytes, unused, k, crate::mem::mapped(k.base, if i.span > 0 { i.span } else { i.bytes })));
            }
            if over.contains(k) {
                b[2] += 1;
                b[3] += i.bytes;
            }
        }
        let names = ["2 flips", "10", "30", "120", "longer"];
        let parts: Vec<String> =
            names.iter().zip(t).map(|(n, b)| format!("{n}: {} ({} MiB; written over since {}, {} MiB)", b[0], b[1] >> 20, b[2], b[3] >> 20)).collect();
        old.sort_unstable_by_key(|o| std::cmp::Reverse(o.0));
        let gone = old.iter().filter(|o| !o.3).fold((0u64, 0u64), |a, o| (a.0 + 1, a.1 + o.0));
        let most: Vec<String> = old
            .iter()
            .take(8)
            .map(|(b, f, k, m)| format!("{:#x} {}x{}x{} {:?} {} MiB {f} flips{}", k.base, k.width, k.height, k.layers, k.format, b >> 20, if *m { "" } else { " unmapped" }))
            .collect();
        let most = if most.is_empty() { String::new() } else { format!("; of the longest unused {} ({} MiB) no longer mapped, the largest: {}", gone.0, gone.1 >> 20, most.join(", ")) };
        format!("large GPU-written images by last use within {}{most}; other large images {} ({} MiB)", parts.join(", "), rest[0], rest[1] >> 20)
    }

    /// `superseded` by images written since, and unused for `age` flips.
    fn superseded_for(&self, frame: u64, age: u64) -> Vec<(u64, ImageKey)> {
        let mut v: Vec<(u64, u64, &ImageKey, &Image)> = self
            .map
            .iter()
            .filter(|(_, i)| i.gpu_written)
            .map(|(k, i)| (k.base, k.base + if i.span > 0 { i.span } else { i.bytes.max(1) }, k, i))
            .collect();
        if v.len() < 2 {
            return Vec::new();
        }
        v.sort_unstable_by_key(|x| (x.0, x.1));
        // The latest write by another image over each one's memory.
        let mut later = vec![0u64; v.len()];
        for a in 0..v.len() {
            let mut b = a + 1;
            while b < v.len() && v[b].0 < v[a].1 {
                let (da, db) = (v[a].3.used.last_drawn().unwrap_or(0), v[b].3.used.last_drawn().unwrap_or(0));
                later[a] = later[a].max(db);
                later[b] = later[b].max(da);
                b += 1;
            }
        }
        v.iter()
            .zip(later)
            .filter(|((_, _, _, i), w)| {
                let used = i.used.get();
                i.gpu_parts.is_empty() && *w > used && frame.saturating_sub(used) >= age
            })
            .map(|((_, _, k, i), _)| (i.used.get(), **k))
            .collect()
    }

    /// Drops textures unused for `age` flips or more, the longest first, until `want` bytes of them
    /// are gone; only those in system memory with `system`. (Never what guest memory does not hold:
    /// `evict`.)
    fn drop_textures(&mut self, frame: u64, age: u64, want: u64, system: bool) -> Vec<Evicted> {
        let mut cands: Vec<(u64, ImageKey)> = self
            .map
            .iter()
            .filter(|(k, i)| !i.gpu_written && i.gpu_parts.is_empty() && !self.refreshing.contains_key(*k) && frame.saturating_sub(i.used.get()) >= age && (!system || <hal::B as hal::Backend>::in_system(&i.mem)))
            .map(|(k, i)| (i.used.get(), *k))
            .collect();
        cands.sort_unstable_by_key(|c| c.0);
        let (mut out, mut freed) = (Vec::new(), 0u64);
        for (_, k) in cands {
            if freed >= want {
                break;
            }
            if let Some((e, bytes, _)) = self.drop_image(&k) {
                freed += bytes;
                self.aged.insert(k, frame);
                out.push(e);
            }
        }
        out
    }

    /// Drops the longest unused textures in video memory, `ROOM_AGE` flips or more, until `want`
    /// bytes are gone, only those with memory of their own with `own`: (the images, their bytes).
    /// (Never what guest memory does not hold: `evict`.)
    fn evict_longest_unused(&mut self, frame: u64, want: u64, own: bool) -> (Vec<Evicted>, u64) {
        let mut cands: Vec<(u64, ImageKey)> = self
            .map
            .iter()
            .filter(|(k, i)| !i.gpu_written && i.gpu_parts.is_empty() && !self.refreshing.contains_key(*k) && !<hal::B as hal::Backend>::in_system(&i.mem) && frame.saturating_sub(i.used.get()) >= ROOM_AGE && !(own && in_slab(&i.mem)))
            .map(|(k, i)| (i.used.get(), *k))
            .collect();
        cands.sort_unstable_by_key(|c| c.0);
        let (mut out, mut freed, now) = (Vec::new(), 0u64, std::time::Instant::now());
        for (_, k) in cands {
            if freed >= want {
                break;
            }
            if let Some((e, bytes, _)) = self.drop_image(&k) {
                freed += bytes;
                self.evicted_at.insert(k, now);
                out.push(e);
            }
        }
        (out, freed)
    }

    pub fn evict(&mut self, frame: u64, want: u64) -> (Vec<Evicted>, u64, usize) {
        // (Not a texture holding blocks GPU work wrote through block views (`gpu_parts`): guest
        // memory never holds those, so a re-upload after eviction would lose them, as evicting the
        // images the GPU wrote lost 4-2's architecture, 2026-10-19. Added 2026-11-22 small hours;
        // the 7 GB tours could not measure it either way: TRIED.md.)
        // (`tune evict_short`: the short age under pressure also when system memory has no room for
        // what comes back. Without it the long one then, 120 flips: 20 s of GTA VI on the water.)
        let demote = under_pressure() && (super::tune::evict_short() || hal::system_can_take(1 << 20));
        let (age, short) = (evict_age(false), evict_age(true));
        let mut cands: Vec<(u64, ImageKey)> = self
            .map
            .iter()
            .filter(|(_, i)| !i.gpu_written && i.gpu_parts.is_empty() && frame.saturating_sub(i.used.get()) >= if !<hal::B as hal::Backend>::in_system(&i.mem) && demote { short } else { age })
            .map(|(k, i)| (i.used.get(), *k))
            .collect();
        let superseded = self.superseded(frame);
        cands.extend(superseded);
        cands.sort_unstable_by_key(|c| c.0);
        let now = std::time::Instant::now();
        self.evicted_at.retain(|_, at| again_class(now.duration_since(*at).as_secs()).is_some());
        let (mut out, mut freed) = (Vec::new(), 0u64);
        for (_, k) in cands {
            if freed >= want {
                break;
            }
            if let Some((e, bytes, gpu_written)) = self.drop_image(&k) {
                // (An image in system memory frees none of the video memory wanted.)
                if !<hal::B as hal::Backend>::in_system(&e.mem) {
                    freed += bytes;
                }
                if gpu_written {
                    SUPERSEDED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    SUPERSEDED[1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.evicted_at.insert(k, now);
                }
                out.push(e);
            }
        }
        EVICTED[0].fetch_add(out.len() as u64, std::sync::atomic::Ordering::Relaxed);
        EVICTED[1].fetch_add(freed, std::sync::atomic::Ordering::Relaxed);
        (out, freed, self.map.len())
    }

    /// A texture without its top level (`TOP_OUT`) dropped from the cache, to be made again whole
    /// at its next lookup (`KEEP_WHOLE`): the GPU is to write it.
    /// A texture without its top levels (`dropped`) that `t` names, read outside a sampler's
    /// level-of-detail clamp (texel loads, gathers: `Output::lod_free`): made again whole, its
    /// levels all uploaded at its next lookup.
    pub fn whole_for_texels(&mut self, t: &Tsharp) {
        let Some(key) = Self::key_of(t) else { return };
        if let Some((k, _)) = self.lookup(&key, false) {
            if dropped(&k) > 0 {
                self.make_whole(&k, "texel loads or gathers read it");
            }
        }
    }

    fn make_whole(&mut self, k: &ImageKey, why: &str) {
        set_top_out(*k, 0);
        KEEP_WHOLE.lock().get_or_insert_with(Default::default).insert(*k);
        if let Some((e, _, _)) = self.drop_image(k) {
            super::exec::bury_images(vec![e]);
            TOP_OUT_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::info!("images: {:#x} {}x{} {:?} made again whole: {why} (textures without their top levels)", k.base, k.width, k.height, k.format);
        }
    }

    /// Removes an image from the cache and every index naming it: (the
    /// image to destroy, its bytes, whether GPU-written).
    fn drop_image(&mut self, k: &ImageKey) -> Option<(Evicted, u64, bool)> {
        if traced_image(k.base) && self.map.contains_key(k) {
            trace_image_event(k, format_args!("dropped"));
        }
        let img = self.map_remove(k)?;
        self.owned.remove(k.base, k);
        self.overwritten_keys.remove(k);
        if img.overwritten {
            self.pending_overwrites = self.pending_overwrites.saturating_sub(1);
        }
        self.marked_only.remove(k);
        self.pending_clears.remove(k);
        self.pending_change += 1;
        self.stencil_of.retain(|_, v| *v != *k);
        self.planes.drop_image(k);
        self.meta_of.retain(|_, v| v.0 != *k);
        self.native_dcc_unknown.retain(|m| self.meta_of.contains_key(m));
        self.meta_now.remove(k);
        if img.gpu_written && !self.by_base.get(&k.base).is_some_and(|ks| ks.iter().any(|x| self.map.get(x).is_some_and(|i| i.gpu_written))) {
            self.gpu_bases.remove(&k.base);
        }
        if let Some(id) = img.source {
            super::track::unwatch(id);
        }
        self.last_note = None;
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        let views = img.views.values().copied().collect();
        Some((Evicted { image: img.image, mem: img.mem, views, bytes: img.bytes }, img.bytes, img.gpu_written))
    }

    /// Whether [base, base+len) is wholly the memory of GPU-written images
    /// that `zero_filled` clears, with no other image over any of it: a
    /// zero fill of the range then need not store into guest memory (`tune
    /// fill_skip`), whose bytes such images do not keep current anyway.
    pub fn fill_covered(&self, base: u64, len: u64) -> bool {
        if len == 0 || self.owned.is_empty() {
            return false;
        }
        let end = base.saturating_add(len);
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (k, img) in self.map.iter() {
            let (a, b) = (k.base, k.base.saturating_add(img.span.max(1)));
            if b <= base || a >= end {
                continue;
            }
            if !img.gpu_written || img.span == 0 || is_compressed(k.format) || !(base <= a && b <= end && len <= 2 * img.span + (64 << 10)) {
                return false;
            }
            spans.push((a, b));
        }
        spans.sort_unstable();
        let mut at = base;
        for (a, b) in spans {
            if a > at {
                return false;
            }
            at = at.max(b);
        }
        at >= end
    }

    /// Diagnosis: the images over [base, base+len) with what `fill_covered`
    /// checks (written by the GPU, span, compressed, 3D, layers).
    pub fn fill_cover_report(&self, base: u64, len: u64) -> String {
        let end = base.saturating_add(len);
        let parts: Vec<String> = self
            .map
            .iter()
            .filter(|(k, img)| {
                let b = k.base.saturating_add(img.span.max(1));
                k.base < end && b > base
            })
            .take(8)
            .map(|(k, img)| format!("{:#x} {}x{}x{} {:?}{} gpu_written {} span {:#x}", k.base, k.width, k.height, k.layers, k.format, if k.ty3d { " 3D" } else { "" }, img.gpu_written, img.span))
            .collect();
        if parts.is_empty() { "no image".into() } else { parts.join(", ") }
    }

    /// The guest bytes of the images among `keys` overwritten through a
    /// buffer (`reload_overwritten` reads them).
    pub fn overwritten_spans(&self, keys: &[ImageKey]) -> Vec<(u64, u64)> {
        keys.iter().filter_map(|k| self.map.get(k).filter(|i| i.overwritten && i.span > 0).map(|i| (k.base, i.span))).collect()
    }

    /// Whether any of `keys` was overwritten through a buffer.
    pub fn overwrites_pending(&self, keys: &[ImageKey]) -> bool {
        self.pending_overwrites > 0 && keys.iter().any(|k| self.map.get(k).is_some_and(|i| i.overwritten))
    }

    /// A whole-surface fast clear recorded for `k` (`Exec::record_fast_clears`): buffer writes
    /// that covered it before need no reload.
    pub fn clear_supersedes_overwrite(&mut self, k: &ImageKey) {
        let Some(img) = self.map.get_mut(k) else { return };
        if !img.overwritten {
            return;
        }
        if traced_image(k.base) {
            trace_image_event(k, format_args!("overwrite superseded by a whole-surface fast clear"));
        }
        img.overwritten = false;
        self.overwritten_keys.remove(k);
        self.pending_change += 1;
        self.pending_overwrites = self.pending_overwrites.saturating_sub(1);
        self.overwrite_superseded += 1;
        self.marked_only.remove(k);
    }

    /// The reloads of the overwritten images among `keys`, for the GPU to do in its command stream
    /// without the CPU looking at the bytes. None: one of them needs that look (`reload_overwritten`):
    /// depth images, whose bytes are only known as zeros; partly mapped ones or ones with parts of
    /// their own.
    pub(super) fn gpu_reloads(&mut self, keys: &[ImageKey]) -> Option<Vec<GpuReload>> {
        let mut out = Vec::new();
        for k in keys {
            let Some(img) = self.map.get(k).filter(|i| i.overwritten) else { continue };
            if self.placed.contains_key(k) {
                return None;
            }
            if out.iter().any(|r: &GpuReload| r.image == img.image) {
                continue;
            }
            let refused = |why: usize| {
                RELOAD_REFUSED[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            };
            let unless_unwritten = match self.marked_only.get(k) {
                Some(w) => match w.counters() {
                    Some(c) if k.levels * k.layers <= rdna::kernels::GATE_ARGS => Some(c),
                    _ => {
                        refused(0);
                        return None;
                    }
                },
                None => None,
            };
            let image = img.image;
            let Some(t) = img.layout.filter(|_| !is_depth(k.format)) else {
                refused(1);
                return None;
            };
            if k.ty3d || is_rgb32(t.format) || !host_bits_same(t.format) || !img.gpu_parts.is_empty() || dropped(k) != 0 {
                refused(2);
                return None;
            }
            let (el, block) = (elem_log2(t.format)?, is_block(t.format));
            let lay = tiling::layout(t.sw_mode, el, k.width, k.height, k.levels, block)?;
            let size = lay.size(k.layers);
            if t.base != k.base || !super::cp::valid(k.base, size) || !crate::mem::host_readable(k.base, size) {
                refused(3);
                return None;
            }
            let parts: Vec<(usize, u32, usize, usize)> = (0..k.levels as usize)
                .flat_map(|mip| (0..k.layers).map(move |layer| (mip, layer)))
                .map(|(mip, layer)| (mip, layer, 0, (lay.mips[mip].width as usize * lay.mips[mip].height as usize) << el))
                .collect();
            let plan = detile_plan(&lay, k.base, block, &parts, &[], &|mip, layer| part_range(&lay, 1 << el, mip, layer)).ok()?;
            let whole = unless_unwritten.is_some() && reload_store() && !block && k.levels == 1 && k.layers == 1 && plan.zero.1 == 0;
            let m = &lay.mips[0];
            let store = whole.then(|| self.bits_view(k, el)).flatten().map(|view| RowsStore { view, width: m.texel_w, height: m.texel_h, stride: m.width, elem_log2: el });
            out.push(GpuReload { image, base: k.base, size, plan, unless_unwritten, store });
        }
        Some(out)
    }

    /// The overwritten images among `keys` were reloaded in the command stream (`gpu_reloads`).
    pub(super) fn reloaded_on_gpu(&mut self, keys: &[ImageKey]) {
        for k in keys {
            let Some(img) = self.map.get_mut(k).filter(|i| i.overwritten) else { continue };
            img.overwritten = false;
            if super::exec::profiling() {
                let site = super::exec::RESOLVE_SITE.with(|s| s.get());
                let mut by = RELOADS_BY.lock();
                let c = by.entry((k.base, k.width, k.height, format!("{:?}", k.format), site, self.marked_only.contains_key(k))).or_default();
                *c = [c[0] + 1, img.span];
            }
            if traced_image(k.base) {
                trace_image_event(k, format_args!("reloaded in the command stream (overwritten)"));
            }
            self.overwritten_keys.remove(k);
            self.marked_only.remove(k);
            self.pending_change += 1;
            self.pending_overwrites = self.pending_overwrites.saturating_sub(1);
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            // (What its parts' bytes are now is not known here.)
            if let Some(m) = SUB_SUMS.lock().as_mut() {
                m.remove(k);
            }
            OVERWRITE_IN_STREAM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Gives the images among `keys` that `note_overwrites` marked their
    /// guest contents (the writers have completed): all-zero bytes clear the
    /// image, other contents are uploaded with the layout of its T#.
    pub fn reload_overwritten(&mut self, keys: &[ImageKey]) {
        if trace_clears() {
            for k in keys.iter().filter(|k| self.map.get(k).is_some_and(|i| i.overwritten)) {
                crate::info!("trace clears: {:#x} ({:?} {}x{}) reloaded from guest memory (overwritten; for flip {}, {})", k.base, k.format, k.width, k.height, crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1, std::thread::current().name().unwrap_or("?"));
            }
        }
        for k in keys {
            let Some(img) = self.map.get_mut(k) else { continue };
            if !img.overwritten {
                continue;
            }
            // (Only marked writes covered it, all of them complete now (the caller flushed):
            // none stored to its pages, its contents stand.)
            let unwritten = match self.marked_only.remove(k) {
                Some(w) => {
                    let wrote = super::fe2::written_since(&w);
                    if wrote.is_none() {
                        self.overwrite_untold += 1;
                    }
                    wrote == Some(false)
                }
                None => false,
            };
            if traced_image(k.base) {
                trace_image_event(k, format_args!("{} (overwritten)", if unwritten { "kept: the write-back stored none of its pages" } else { "reloaded from guest memory" }));
            }
            img.overwritten = false;
            self.overwritten_keys.remove(k);
            self.pending_change += 1;
            self.pending_overwrites = self.pending_overwrites.saturating_sub(1);
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            if unwritten {
                self.overwrite_unwritten += 1;
                continue;
            }
            let (image, span, layout) = (img.image, img.span, img.layout);
            self.unplace(k, false, "overwritten");
            if !super::cp::guest_readable(k.base, span) {
                self.report(format!("image {:#x} overwritten through a buffer: guest memory not readable", k.base));
                continue;
            }
            let bytes = unsafe { std::slice::from_raw_parts(k.base as *const u8, span as usize) };
            let zero = bytes.chunks(4096).all(|c| c.iter().fold(0u8, |a, &x| a | x) == 0);
            let how = if zero {
                let format = k.format;
                self.one_shot(|cmd| {
                    let range = hal::Subresources { aspects: aspects(format), base_level: 0, levels: hal::Subresources::REMAINING, base_layer: 0, layers: hal::Subresources::REMAINING };
                    let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                    if is_depth(format) {
                        hal::Cmd::raw(cmd).clear_depth_stencil_image(image, hal::Layout::General, 0.0, 0, &[range]);
                    } else {
                        hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([0.0; 4]), &[range]);
                    }
                    let a = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[a], &[]);
                });
                self.overwrite_clears += 1;
                "cleared (zeros)"
            } else if let (Some(t), false) = (layout, is_depth(k.format)) {
                if let Err(e) = self.upload(image, *k, &t) {
                    self.report(format!("image {:#x} overwritten through a buffer: upload failed: {e}", k.base));
                    continue;
                }
                self.overwrite_uploads += 1;
                if self.overwrite_uploads > 100 && std::env::var("DS_TRACE_IMAGE").ok().as_deref() == Some("overwritten") {
                    let _ = TRACE_FIRST_OVERWRITTEN.compare_exchange(0, k.base, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed);
                }
                let by = OVERWRITE_BY.lock().get(&k.base).copied().unwrap_or_default();
                let e = OVERWRITE_CENSUS.lock().entry((k.base, k.width, k.height, format!("{:?}", k.format))).or_insert([0; 3]).as_mut_ptr();
                unsafe {
                    *e += 1;
                    *e.add(1) = by.0;
                    *e.add(2) = by.1;
                }
                "uploaded"
            } else {
                self.report(format!("image {:#x} ({:?}) overwritten through a buffer with non-zero data: not applied", k.base, k.format));
                continue;
            };
            static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
            if SEEN.lock().get_or_insert_with(Default::default).insert(k.base) {
                crate::info!("images: {:#x} {}x{}x{} {:?} overwritten through a buffer view of its memory: {how}", k.base, k.width, k.height, k.layers, k.format);
            }
        }
    }

    /// Re-uploads a CPU-sourced texture whose guest bytes were written
    /// since its upload (write tracking: CPU faults, file reads, GPU writes).
    fn refresh(&mut self, key: ImageKey, t: &Tsharp, frame: u64) -> Result<(), String> {
        // Staging buffers of completed uploads go back at once (not only at
        // the next upload).
        if !self.inflight.is_empty() {
            self.reap(usize::MAX, u64::MAX);
        }
        let img = &self.map[&key];
        if img.gpu_written {
            return Ok(());
        }
        let (image, Some(region)) = (img.image, img.source) else { return Ok(()) };
        let (b, n) = super::track::range(region).unwrap_or((0, 0));
        // A re-upload of it left for after the lock (`RefreshJob`): waited
        // for there; its marks are not taken again meanwhile.
        if let Some(w) = self.refreshing.get(&key) {
            if !w.background && REFRESH_DEFER.with(|d| d.get()) {
                REFRESH_OUT[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let w = w.clone();
                REFRESH_WAITS.with(|v| v.borrow_mut().push(w));
            }
            return Ok(());
        }
        if super::track::take_gpu_written(region) {
            // GPU buffer writes (e.g. per-frame clears): re-upload only if
            // the contents changed.
            let h = all_hashes(b, n);
            if Some(h) != self.map[&key].hashes {
                self.reuploads += 1;
                self.report(format!("texture {:#x} {}x{} re-uploaded (GPU write)", t.base, t.width, t.height));
                REUPLOAD_CAUSE.with(|c| c.set(5));
                // (`DS_SKIP_REUPLOADS`: timing only, the image keeps its contents.)
                let r = self.upload_parts(image, key, t, None, false);
                REUPLOAD_CAUSE.with(|c| c.set(0));
                r?;
                self.map.get_mut(&key).unwrap().hashes = Some(h);
            }
        }
        if !super::track::protected() && !scrubbing() && self.map[&key].checked_frame != frame {
            // CPU writes: one slice of the sampled hash per frame. Without any write tracking
            // (macOS) the written pages are not known: each page keeps a sampled hash of its
            // own (`PAGE_HASHES`), this frame's slice of pages is compared, and the parts the
            // changed pages fall in are uploaded (a movie frame, one part, whole; a streamed
            // array its changed layers). Without it the change uploaded nothing (no marks)
            // and the movies showed stale tiles; uploading everything on a change was 2 fps.
            let pages_mode = no_write_tracking();
            let img = self.map.get_mut(&key).unwrap();
            img.checked_frame = frame;
            let s = (frame as usize) % SLICES;
            let baseline = img.hashes.as_ref().map(|h| h[s]);
            let mut changed_pages: Vec<(u64, u64)> = Vec::new();
            let changed = if pages_mode {
                let npages = n.div_ceil(4096) as usize;
                let mut map = PAGE_HASHES.lock();
                let fresh = !map.contains_key(&(b, n));
                let ph = map.entry((b, n)).or_insert_with(|| (0..npages).map(|p| page_hash(b, n, p)).collect());
                if !fresh {
                    // This frame's slice tells whether the texture changed; once it did, every page
                    // is compared, so the upload covers all of the change (a movie frame rewrites
                    // most pages: the slice alone left the rest of the frame stale, blocks of the
                    // last frame over the new one).
                    let sampled = (s..npages).step_by(SLICES).any(|p| page_hash(b, n, p) != ph[p]);
                    if sampled {
                        for p in 0..npages {
                            let h = page_hash(b, n, p);
                            if h != ph[p] {
                                ph[p] = h;
                                changed_pages.push((b + 4096 * p as u64, 4096.min(b + n - (b + 4096 * p as u64))));
                            }
                        }
                    }
                }
                !changed_pages.is_empty()
            } else {
                baseline.is_none_or(|h| slice_hash(b, n, s) != h)
            };
            if changed {
                self.unplace_into(&key);
                self.reuploads += 1;
                self.report(format!("texture {:#x} {}x{} re-uploaded (CPU write)", t.base, t.width, t.height));
                trace_reupload(t, "CPU write (hash)", frame, changed_pages.len(), !self.map[&key].gpu_parts.is_empty());
                REUPLOAD_CAUSE.with(|c| c.set(4));
                // (`DS_SKIP_REUPLOADS`: timing only, the image keeps its contents.)
                let r = if pages_mode {
                    self.upload_parts(image, key, t, Some(&changed_pages), false)
                } else {
                    self.upload_parts(image, key, t, if baseline.is_some() { Some(&[]) } else { None }, false)
                };
                REUPLOAD_CAUSE.with(|c| c.set(0));
                r?;
                self.map.get_mut(&key).unwrap().hashes = Some(all_hashes(b, n));
            }
        }
        if let Some(w) = self.rewritten.get_mut(&key).filter(|w| w.checked != frame && w.live(frame)) {
            w.checked = frame;
            if !super::track::is_dirty(region) {
                let _ = super::precache::take_written_for(b, n, &mut Vec::new(), None, 3);
            }
        }
        if let Some((why, parts)) = super::track::take_dirty(region) {
            if matches!(why, super::track::Why::Fault(_) | super::track::Why::Written(_) | super::track::Why::Sampled) {
                self.rewritten.entry(key).or_default().note(frame);
            }
            // Re-armed first: writes during the upload mark it dirty again.
            super::track::rearm(region);
            self.unplace_into(&key);
            self.reuploads += 1;
            trace_reupload(t, &format!("dirty {why:?}"), frame, parts.as_ref().map_or(0, |p| p.len()), !self.map[&key].gpu_parts.is_empty());
            if self.reuploads <= 12 {
                crate::info!(
                    "images: re-upload of {:#x} ({}x{}x{} format {} type {} sw_mode {} levels {} key {:?}): {why:?}",
                    t.base, t.width, t.height, t.depth, t.format, t.ty, t.sw_mode, t.max_mip + 1, key
                );
            }
            let msg = format!("texture {:#x} {}x{} re-uploaded ({})", t.base, t.width, t.height, match why {
                super::track::Why::Fault(_) => "CPU write",
                super::track::Why::HostWrite(_) => "file read or import",
                super::track::Why::GpuWrite(..) => "GPU write",
                super::track::Why::Remap(..) => "mapping change",
                super::track::Why::Unmapped => "unmapped",
                super::track::Why::Forced => "requested",
                super::track::Why::Sampled => "CPU write, sampled",
                super::track::Why::Written(_) => "CPU write",
                super::track::Why::None => "?",
            });
            self.report(msg);
            let t0 = std::time::Instant::now();
            REUPLOAD_CAUSE.with(|c| {
                c.set(match why {
                    super::track::Why::Remap(_, _, 0) => 1,
                    super::track::Why::Remap(..) => 2,
                    super::track::Why::HostWrite(_) => 3,
                    super::track::Why::Fault(_) | super::track::Why::Written(_) | super::track::Why::Sampled => 4,
                    super::track::Why::GpuWrite(..) => 5,
                    _ => 6,
                })
            });
            // Detiled after the lock (CPU-detiled re-uploads), the copy
            // recorded under it again.
            if REFRESH_DEFER.with(|d| d.get()) && reupload_on_cpu(&key, t) {
                let cause = REUPLOAD_CAUSE.with(|c| c.replace(0));
                let remap = match why {
                    super::track::Why::Remap(rb, rl, op) => Some((rb, rl, op)),
                    _ => None,
                };
                let background = remap.is_some() && remap_async();
                let wait = std::sync::Arc::new(RefreshWait { background, ..Default::default() });
                self.refreshing.insert(key, wait.clone());
                REFRESH_OUT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let all = matches!(why, super::track::Why::Forced);
                let keep = self.map[&key].gpu_parts.clone();
                let job = RefreshJob { key, image, t: *t, region, range: (b, n), parts, all, cause, remap, wait, first: false, keep };
                if background {
                    self.queue_background(job, remap_sender())?;
                } else {
                    REFRESH_JOBS.with(|j| j.borrow_mut().push(job));
                }
                return Ok(());
            }
            // (`DS_SKIP_REUPLOADS`: timing only, the image keeps its contents.)
            let r = self.upload_parts(image, key, t, parts.as_deref(), matches!(why, super::track::Why::Forced));
            REUPLOAD_CAUSE.with(|c| c.set(0));
            r?;
            let h = all_hashes(b, n);
            if let super::track::Why::Remap(rb, rl, op) = why {
                use std::sync::atomic::Ordering::Relaxed;
                let s = &REMAP_UPLOADS[(op as usize).min(2)];
                s[0].fetch_add(1, Relaxed);
                if Some(h) == self.map[&key].hashes {
                    s[1].fetch_add(1, Relaxed);
                }
                if rb > b || rb.saturating_add(rl) < b + n {
                    s[2].fetch_add(1, Relaxed);
                }
                s[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            }
            self.map.get_mut(&key).unwrap().hashes = Some(h);
        }
        Ok(())
    }

    /// A deferred re-upload's commit (`run_refresh`): its copy recorded into
    /// the uploads' shared command buffer and its hashes stored, unless its
    /// image was replaced, dropped or written by the GPU meanwhile.
    fn commit_refresh(&mut self, job: &RefreshJob, prepared: Result<Prepared, String>, hashes: Option<[u64; SLICES]>, t0: std::time::Instant) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.refreshing.get(&job.key).is_some_and(|w| std::sync::Arc::ptr_eq(w, &job.wait)) {
            self.refreshing.remove(&job.key);
        }
        let out = if job.first { &FIRST_OUT[1..4] } else { &REFRESH_OUT[1..3] };
        let p = match prepared {
            Ok(p) => p,
            // A first upload that failed leaves its image as the upload
            // under the lock would (reported, cleared, in its general layout).
            Err(e) if job.first => {
                FIRST_OUT[3].fetch_add(1, Relaxed);
                if self.map.get(&job.key).is_some_and(|i| i.image == job.image) {
                    self.report(format!("texture {:#x} ({}x{} format {} sw_mode {}): {e}; contents undefined", job.t.base, job.t.width, job.t.height, job.t.format, job.t.sw_mode));
                    self.to_general(job.image, job.key.format);
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        for n in p.notes {
            self.report(n);
        }
        // (A first upload lands even when GPU work bound the image for
        // writing meanwhile, e.g. as a storage image in the same stage: that
        // work was recorded after it and waits for its copy.)
        let live = self.map.get(&job.key).is_some_and(|i| i.image == job.image && (job.first || !i.gpu_written));
        let unchanged = p.copy.is_none() && hashes.is_none();
        if let Some((st, regions, _)) = p.copy {
            if !live {
                out[1].fetch_add(1, Relaxed);
                free_batched(vec![(st.buf, st.mem)]);
                return Ok(());
            }
            let (image, buf, base, first) = (job.image, st.buf, job.t.base, job.first);
            let record = |cmd: hal::CmdBuffer| record_upload(cmd, image, first, buf, &regions, base);
            if let Err(e) = record_batched(Some((st.buf, st.mem)), st.cap, &record) {
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, Relaxed) {
                    crate::warn!("images: upload not batched: {e}");
                }
                self.one_shot(record);
                free_batched(vec![(st.buf, st.mem)]);
            }
            out[0].fetch_add(1, Relaxed);
            self.uploads += 1;
        } else if !live {
            out[1].fetch_add(1, Relaxed);
            return Ok(());
        }
        self.upload_bytes += p.size;
        self.upload_ns += t0.elapsed().as_nanos() as u64;
        if let Some((rb, rl, op)) = job.remap {
            let s = &REMAP_UPLOADS[(op as usize).min(2)];
            s[0].fetch_add(1, Relaxed);
            if unchanged || hashes.is_some() && hashes == self.map[&job.key].hashes {
                s[1].fetch_add(1, Relaxed);
            }
            let (b, n) = job.range;
            if rb > b || rb.saturating_add(rl) < b + n {
                s[2].fetch_add(1, Relaxed);
            }
            s[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        }
        self.map.get_mut(&job.key).unwrap().hashes = hashes;
        Ok(())
    }

    /// The guest ranges of the next `max` uploaded textures not marked
    /// written yet (write-watch scrubbing).
    fn scrub_regions(&mut self, max: usize) -> Vec<(u64, u64)> {
        let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
        if self.scrub_gen != g || self.scrub_keys.is_empty() {
            self.scrub_keys = self.map.iter().filter(|(_, i)| !i.gpu_written && i.source.is_some()).map(|(k, _)| *k).collect();
            self.scrub_gen = g;
        }
        let n = self.scrub_keys.len();
        let mut out = Vec::new();
        for _ in 0..max.min(n) {
            self.scrub_at = (self.scrub_at + 1) % n;
            let Some(img) = self.map.get(&self.scrub_keys[self.scrub_at]) else { continue };
            let (false, Some(region)) = (img.gpu_written, img.source) else { continue };
            if super::track::is_dirty(region) {
                continue;
            }
            if let Some(r) = super::track::range(region) {
                out.push(r);
            }
        }
        out
    }

    /// The next `max` uploaded textures to sample: (tracking region, guest
    /// range, slice, the slice's hash at upload); each visit samples the
    /// texture's next slice (`checked_frame` counts them while scrubbing).
    fn scrub_batch(&mut self, max: usize) -> Vec<(u32, u64, u64, usize, u64)> {
        let g = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
        if self.scrub_gen != g || self.scrub_keys.is_empty() {
            self.scrub_keys = self.map.iter().filter(|(_, i)| !i.gpu_written && i.source.is_some()).map(|(k, _)| *k).collect();
            self.scrub_gen = g;
        }
        let n = self.scrub_keys.len();
        let mut out = Vec::new();
        for _ in 0..max.min(n) {
            self.scrub_at = (self.scrub_at + 1) % n;
            let k = self.scrub_keys[self.scrub_at];
            // (An upload left for after the lock stores its hashes later.)
            if self.refreshing.contains_key(&k) {
                continue;
            }
            let Some(img) = self.map.get_mut(&k) else { continue };
            let (false, Some(region)) = (img.gpu_written, img.source) else { continue };
            let s = (img.checked_frame % SLICES as u64) as usize;
            img.checked_frame += 1;
            let Some(stored) = img.hashes.as_ref().map(|h| h[s]) else {
                // Switched from write-watch to sampled scrubbing.
                if !super::track::is_dirty(region) {
                    super::track::force_dirty(region);
                }
                continue;
            };
            // Already marked: re-uploaded at its next use (textures whose
            // memory streaming reused are often never used again).
            if super::track::is_dirty(region) {
                continue;
            }
            if let Some((b, len)) = super::track::range(region) {
                out.push((region, b, len, s, stored));
            }
        }
        out
    }

    /// Adds an image (keeps the by-address index).
    fn map_insert(&mut self, key: ImageKey, img: Image) {
        // DS_TRACE_IMAGE=<hex base> (diagnosis): each host image made at that base, how
        // (GPU-written target or texture from guest memory) and by which program's binding.
        {
            if traced_image(key.base) {
                crate::info!(
                    "images: trace {:#x}: made {}x{}x{} {:?} levels {} ({}, from guest memory {}) at frame {} binding program {:#x} [{}]",
                    key.base, key.width, key.height, key.layers, key.format, key.levels,
                    if img.gpu_written { "GPU-written" } else { "texture" }, img.source.is_some(),
                    super::FRAMES.load(std::sync::atomic::Ordering::Relaxed), BINDING_SHADER.with(|s| s.get()),
                    std::thread::current().name().unwrap_or("?")
                );
            }
        }
        if let Some(p) = self.parked.remove(&key) {
            self.unpark_drop(p, 4);
        }
        if img.gpu_written || self.gpu_bases.contains(&key.base) {
            gpu_images_changed(4);
        }
        IMAGE_BYTES.fetch_add(img.bytes, std::sync::atomic::Ordering::Relaxed);
        base_gen(key.base).fetch_add(1, std::sync::atomic::Ordering::Release);
        match self.map.insert(key, img) {
            None => self.by_base.entry(key.base).or_default().push(key),
            Some(old) => {
                self.placed.remove(&key);
                self.copied.remove(&key);
                if traced_image(key.base) {
                    trace_image_event(&key, format_args!("replaced (the previous image is buried)"));
                }
                // Replaced: destroyed once no batch can name it.
                IMAGE_BYTES.fetch_sub(old.bytes, std::sync::atomic::Ordering::Relaxed);
                super::exec::bury_images(vec![Evicted { image: old.image, mem: old.mem, views: old.views.values().copied().collect(), bytes: old.bytes }]);
            }
        }
        LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    fn map_remove(&mut self, key: &ImageKey) -> Option<Image> {
        let img = self.map.remove(key)?;
        self.placed.remove(key);
        self.copied.remove(key);
        self.rewritten.remove(key);
        base_gen(key.base).fetch_add(1, std::sync::atomic::Ordering::Release);
        IMAGE_BYTES.fetch_sub(img.bytes, std::sync::atomic::Ordering::Relaxed);
        LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        if img.gpu_written || self.gpu_bases.contains(&key.base) {
            gpu_images_changed(5);
        }
        if let Some(v) = self.by_base.get_mut(&key.base) {
            v.retain(|k| k != key);
            if v.is_empty() {
                self.by_base.remove(&key.base);
            }
        }
        Some(img)
    }

    /// An existing image at `key`'s address with the same size that can be
    /// viewed in `key`'s format (optionally only GPU-written ones).
    fn alias(&self, key: &ImageKey, gpu_written_only: bool) -> Option<ImageKey> {
        self.by_base
            .get(&key.base)?
            .iter()
            .filter(|k| {
                self.map.get(k).is_some_and(|i| !gpu_written_only || i.gpu_written)
                    && k.width == key.width
                    && k.height == key.height
                    && k.layers >= key.layers
                    && k.levels >= key.levels
                    && k.ty3d == key.ty3d
                    && view_compatible(k.format, key.format)
            })
            .copied()
            .max_by_key(|k| (k.format == key.format, k.levels, k.layers))
    }

    /// Image for a render target or depth surface: the image of that exact
    /// surface, an alias of it (same address and size, compatible format), or
    /// a new zero-filled image. Marked GPU-written.
    fn surface_image(&mut self, s: &Surface) -> Result<ImageKey, String> {
        let key = ImageKey { base: s.base, format: s.format, width: s.width, height: s.height, layers: s.layers.max(1), levels: s.levels.max(1), ty3d: s.ty3d, cube: false };
        let k = if self.map.contains_key(&key) {
            key
        } else if let Some(k) = self.alias(&key, false) {
            k
        } else {
            let (image, mem, bytes) = self.create_in(key, big_on_small_card(&key))?;
            let first = self.first_depth(s);
            self.to_general_as(image, key.format, first);
            self.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: Some([0; SLICES]), checked_frame: 0, write_gen: 0, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed)) });
            self.gpu_bases.insert(key.base);
            crate::info!("images: new render target {:#x} {}x{} {:?} at flip {}", key.base, key.width, key.height, key.format, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
            super::capture::note_new_target(key.width);
            // DS_CAPTURE_NEW_RT=<hex base>: capture the frame after a render
            // target at or above that address is created.
            static TRIGGER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
            if let Some(t) = *TRIGGER.get_or_init(|| std::env::var("DS_CAPTURE_NEW_RT").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) {
                if key.base >= t {
                    super::capture::arm_next();
                }
            }
            key
        };
        if traced_image(k.base) {
            // (Once a frame: the frames it is drawn into.)
            static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
            let f = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
            if LAST.swap(f, std::sync::atomic::Ordering::Relaxed) != f {
                trace_image_event(&k, format_args!("bound as a render target (surface {}x{} {:?})", s.width, s.height, s.format));
            }
        }
        let img = self.map.get_mut(&k).unwrap();
        if !img.gpu_written {
            crate::info!("images: {:#x} {}x{} {:?} becomes a render target", k.base, k.width, k.height, k.format);
        }
        // GPU-owned from now on: guest memory is no longer its source.
        if !img.gpu_written {
            LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            gpu_images_changed(6);
        }
        img.gpu_written = true;
        img.unsequenced_write = true;
        self.gpu_bases.insert(k.base);
        // Generations move only on a change (every draw with a depth/stencil
        // target came here: lookups cached by generation never hit).
        if s.stencil_base != 0 && has_stencil(k.format) {
            let old = self.stencil_of.insert(s.stencil_base, k);
            if old != Some(k) {
                LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                gpu_images_changed(7);
                self.gpu_bases.insert(s.stencil_base);
                // (Diagnosis: a stencil plane's owner changing; the first 400 logged.)
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 400 {
                    crate::info!("images: stencil plane {:#x} now of {:#x} {}x{} {:?} (was {}) at flip {} on {}", s.stencil_base, k.base, k.width, k.height, k.format, old.map_or("none".to_string(), |o| format!("{:#x} {}x{}", o.base, o.width, o.height)), super::FRAMES.load(std::sync::atomic::Ordering::Relaxed), crate::log::thread_name());
                }
            }
        }
        for (i, base) in [s.base, s.stencil_base].into_iter().enumerate() {
            if let Some(t) = s.planes[i].filter(|_| is_depth(k.format))
                && self.planes.bind(base, k, i == 1, t)
            {
                // (Memos of fills noted before are stale.)
                self.note_gen += 1;
                NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        if s.meta != 0 {
            mark_note_pages(s.meta, 4);
        }
        self.meta_now.insert(k, (s.meta, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed)));
        // `DS_TRACE_LAYER_BINDS=1` (diagnosis): binds of layered depth surfaces, each distinct
        // (base, slice, layers, metadata) once, with the flip.
        static TRACE_LAYER_BINDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if k.layers > 1 && is_depth(k.format) && *TRACE_LAYER_BINDS.get_or_init(|| std::env::var("DS_TRACE_LAYER_BINDS").ok().as_deref() == Some("1")) {
            static SEEN: Mutex<Option<std::collections::HashSet<(u64, u32, u32, u64)>>> = Mutex::new(None);
            if SEEN.lock().get_or_insert_with(Default::default).insert((s.base, s.slice, s.layers, s.meta)) {
                crate::info!("layer bind: {:#x} {}x{} {:?} slice {} of {} (image {} layers), metadata {:#x}, flip {}", s.base, s.width, s.height, s.format, s.slice, s.layers, k.layers, s.meta, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
            }
        }
        if s.cmask && s.meta != 0 {
            self.cmask_meta.insert(s.meta);
        } else if s.meta != 0 && self.cmask_meta.remove(&s.meta) {
            // (The block holds another kind of metadata now: transient memory.)
            self.cmask_expanded.remove(&s.meta);
        }
        if s.meta != 0
            && !self.loose_fills.is_empty()
            && let Some(f) = self.unclaimed_fill(s.meta)
            && meta_layer_bytes(&k).is_none()
        {
            merge_clear(&mut self.pending_clears, k, s.meta, Some(f.word), 0);
            if f.doubted {
                merge_clear(&mut self.pending_clears, k, s.meta, None, 0);
            }
            self.pending_change += 1;
            if trace_clears() {
                crate::info!("trace clears: {:#x} ({:?} {}x{}) first bound with metadata {:#x}: takes the fill of {:#x} before it (doubted {})", k.base, k.format, k.width, k.height, s.meta, f.word, f.doubted);
            }
        }
        if s.meta != 0
            && !is_depth(s.format)
            && let Some(c) = self.zero_clears.get(&s.meta)
            && clear_owed(c, s.base, s.cmask, s.clear, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed))
        {
            self.zero_clears.remove(&s.meta);
            merge_clear(&mut self.pending_clears, k, s.meta, Some(0), 0);
            self.pending_change += 1;
            if trace_clears() {
                crate::info!("trace clears: {:#x} ({:?} {}x{}) bound with clear words {:08x?} after its clear was applied with others: cleared again", k.base, k.format, k.width, k.height, s.clear);
            }
        }
        if s.meta != 0 && bind_clear_metadata(&mut self.meta_of, s.meta, (k, s.clear)) {
            self.note_gen += 1;
            NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        let img = self.map.get_mut(&k).unwrap();
        img.source = None;
        img.source_gen = None;
        img.native_source_gen = None;
        self.index_owned(k);
        self.keep_borrowed(&k);
        Ok(k)
    }

    /// Attachment for a color or depth/stencil surface (one mip level, one layer).
    pub fn target(&mut self, s: &Surface) -> Result<Target, String> {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::ImageLookup);
        let k = self.surface_image(s)?;
        if self.placed.contains_key(&k) || self.copied.contains_key(&k) {
            self.unplace(&k, true, "drawn to");
            self.never_placed.insert(k);
        }
        let img = self.map.get_mut(&k).unwrap();
        img.used.stamp(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
        let mip = s.mip.min(img.key.levels - 1);
        let layer = if img.key.ty3d { 0 } else { s.slice.min(img.key.layers - 1) };
        let view = self.attachment_view(k, s.format, mip, layer)?;
        let img = &self.map[&k];
        Ok(Target { key: k, image: img.image, view, used: img.used, format: s.format, width: (img.key.width >> mip).max(1), height: (img.key.height >> mip).max(1) })
    }

    /// A storage view of image `k`'s first level and layer that stores its texels' bits
    /// (`RowsStore`). None: the image cannot be stored to, or not so.
    fn bits_view(&mut self, k: &ImageKey, elem_log2: u32) -> Option<hal::ImageView> {
        use hal::Backend;
        let format = bits_format(elem_log2)?;
        let stores = |f| hal::B::format_caps(f).contains(hal::FormatCaps::STORAGE);
        if k.ty3d || !stores(storage_format(k.format)) || !stores(format) {
            return None;
        }
        let img = self.map.get_mut(k)?;
        let vkey = (format, hal::ViewDim::D2, 0, 1, 0, 1, [4u8, 5, 6, 7], 1u32);
        if let Some(&v) = img.views.get(&vkey) {
            return Some(v);
        }
        let d = hal::ViewDesc {
            format,
            dim: hal::ViewDim::D2,
            swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
            range: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 },
            usage: hal::ViewUsage::Storage,
            min_lod: 0.0,
        };
        let v = hal::B::create_view(img.image, &d).ok()?;
        img.views.insert(vkey, v);
        Some(v)
    }

    /// The attachment view of one mip level and layer of image `k` as `format`.
    fn attachment_view(&mut self, k: ImageKey, format: hal::Format, mip: u32, layer: u32) -> Result<hal::ImageView, String> {
        use hal::Backend;
        let img = self.map.get_mut(&k).ok_or("attachment view: no image")?;
        img.unsequenced_write = true;
        let vkey = (format, hal::ViewDim::D2, mip, 1, layer, 1, [4u8, 5, 6, 7], 2u32);
        if let Some(&v) = img.views.get(&vkey) {
            return Ok(v);
        }
        let d = hal::ViewDesc {
            format,
            dim: if img.key.ty3d { hal::ViewDim::D2Array } else { hal::ViewDim::D2 },
            swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
            range: hal::Subresources { aspects: format.aspects(), base_level: mip, levels: 1, base_layer: layer, layers: 1 },
            usage: if is_depth(format) { hal::ViewUsage::Any } else { hal::ViewUsage::ColorTarget },
            min_lod: 0.0,
        };
        let v = hal::B::create_view(img.image, &d).map_err(|e| format!("attachment view {vkey:?}: {e}"))?;
        img.views.insert(vkey, v);
        Ok(v)
    }

    /// Every image whose guest range covers [a, a + len) (diagnosis): base, size, format,
    /// GPU-written, frame of last use and of last draw.
    pub fn covering_report(&self, a: u64, len: u64) -> String {
        let mut v: Vec<String> = self
            .map
            .iter()
            .filter(|(k, i)| k.base < a + len && a < k.base + if i.span > 0 { i.span } else { i.bytes.max(1) })
            .map(|(k, i)| format!("{:#x} {}x{}x{} {:?} gpu {} used {} drawn {:?}", k.base, k.width, k.height, k.layers, k.format, i.gpu_written, i.used.get(), i.used.last_drawn()))
            .collect();
        v.sort();
        v.join("; ")
    }

    /// Every image at `base` (diagnosis of the image a display buffer
    /// presents): format, size, layers, GPU-written, frame of last use.
    pub fn at_base_report(&self, base: u64) -> String {
        let mut v: Vec<String> = self
            .map
            .values()
            .filter(|i| i.key.base == base)
            .map(|i| format!("{:?} {}x{}x{} gpu {} used {}", i.key.format, i.key.width, i.key.height, i.key.layers, i.gpu_written, i.used.get()))
            .collect();
        v.sort();
        v.join("; ")
    }

    /// Every fast-clear metadata address and its surface (`metamap`, diagnosis): the image's
    /// key, whether GPU-written, its last use, the metadata it was last bound with and when.
    pub fn meta_report(&self) -> Vec<String> {
        self.meta_of
            .iter()
            .map(|(&meta, &(k, clear))| {
                let (used, gpu) = self.map.get(&k).map(|i| (i.used.get(), i.gpu_written)).unwrap_or((0, false));
                let (now, at) = self.meta_now.get(&k).copied().unwrap_or((0, 0));
                format!(
                    "{meta:#x} -> {:#x} {}x{}x{} {:?} gpu {gpu} used {used}; bound last with {now:#x} at flip {at}{}; clear {:#x}/{:#x}",
                    k.base, k.width, k.height, k.layers, k.format, if now != meta { " (another)" } else { "" }, clear[0], clear[1]
                )
            })
            .collect()
    }

    /// Removes the surface of a metadata address and its pending clear (`metadrop`, diagnosis).
    pub fn meta_drop(&mut self, meta: u64) -> Option<String> {
        let (k, _) = self.meta_of.remove(&meta)?;
        self.native_dcc_unknown.remove(&meta);
        if self.pending_clears.get(&k).is_some_and(|c| c.0 == meta) {
            self.pending_clears.remove(&k);
        }
        self.pending_change += 1;
        self.note_gen += 1;
        NOTE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        Some(format!("{meta:#x}: {:#x} {}x{} {:?}", k.base, k.width, k.height, k.format))
    }

    /// `imgprobe` (diagnosis): the mean of each channel of a 4x4 block at (u, v) (0-1 of the
    /// image's size) in every GPU-written 2D image used in the last two frames, read in one copy
    /// (depth images: their depth plane). One line per image: base, size, format, the means.
    /// `atlasprobe` (diagnosis): each layer of the largest GPU-written image with 4-byte texels at
    /// `base`, every 16th row read in one copy: per layer its texels not zero and an FNV hash of
    /// the words read (`L<k> <covered> <hash>`; layers with none covered counted, not listed).
    pub fn probe_layers(&mut self, base: u64) -> String {
        let pick = self
            .map
            .values()
            .filter(|i| i.key.base == base && i.gpu_written && !i.key.ty3d && matches!(i.key.format, hal::Format::D32_SFLOAT | hal::Format::D32_SFLOAT_S8_UINT | hal::Format::R32_SFLOAT | hal::Format::R32_UINT))
            .max_by_key(|i| (i.key.layers, i.key.width))
            .map(|i| (i.key, i.image));
        let Some((k, image)) = pick else { return "no such image".into() };
        let layers = k.layers.clamp(1, 128);
        let rows: Vec<u32> = (0..k.height).step_by(16).collect();
        let row_bytes = 4 * k.width as u64;
        let per_layer = row_bytes * rows.len() as u64;
        let size = per_layer * layers as u64;
        let Ok((buf, mem, ptr)) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST) else { return "no staging buffer".into() };
        let aspect = if is_depth(k.format) { hal::Aspects::DEPTH } else { hal::Aspects::COLOR };
        let mut regions = Vec::with_capacity(rows.len() * layers as usize);
        for l in 0..layers {
            for (r, &y) in rows.iter().enumerate() {
                regions.push(
                    hal::BufferImageCopy::default()
                        .buffer_offset(l as u64 * per_layer + r as u64 * row_bytes)
                        .image_subresource(hal::ImageLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: l, layer_count: 1 })
                        .image_offset(hal::Offset3D { x: 0, y: y as i32, z: 0 })
                        .image_extent(hal::Extent3D { width: k.width, height: 1, depth: 1 }),
                );
            }
        }
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &regions);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let raw = unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() };
        hal::free_buffer(buf, mem);
        let mut items = Vec::new();
        let mut empty = 0u32;
        for l in 0..layers as u64 {
            let s = &raw[(l * per_layer) as usize..((l + 1) * per_layer) as usize];
            let mut covered = 0u32;
            let mut h: u32 = 0x811c_9dc5;
            for w in s.chunks_exact(4) {
                let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                covered += (v != 0) as u32;
                h = (h ^ v).wrapping_mul(0x0100_0193);
            }
            if covered == 0 {
                empty += 1;
                continue;
            }
            items.push(format!("L{l} {covered} {h:08x}"));
        }
        format!("{:#x} {}x{}x{} {:?}: {} ({empty} layers empty)", k.base, k.width, k.height, k.layers, k.format, items.join(", "))
    }

    /// Diagnosis (`DS_ATPROBE_MEM`): `len` bytes of `buf` from `off` as the GPU reads them, copied
    /// after the work submitted before.
    pub fn read_buffer(&mut self, buf: hal::Buffer, off: u64, len: u64) -> Option<Vec<u8>> {
        let (hb, mem, ptr) = hal::host_buffer(len, hal::BufUsage::TRANSFER_DST).ok()?;
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            hal::Cmd::raw(cmd).copy_buffer(buf, hb, &[hal::BufferCopy { src_offset: off, dst_offset: 0, size: len }]);
            let hm = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hm], &[]);
        });
        let raw = unsafe { std::slice::from_raw_parts(ptr, len as usize).to_vec() };
        hal::free_buffer(hb, mem);
        Some(raw)
    }

    /// `DS_ATPROBE_DUMP=<layer>:<w>:<h>` (diagnosis, 2026-11-20): a w x h region of one layer of
    /// the GPU-written 4-byte-texel image at `base`, centred at (u, v), as the GPU holds it now
    /// (texels row by row), for `atprobe`'s per-frame dumps.
    pub fn dump_region(&mut self, base: u64, layer: u32, u: f32, v: f32, w: u32, h: u32) -> Option<Vec<u8>> {
        use hal::Format as F;
        let i = self.map.values().filter(|i| i.key.base == base && i.gpu_written && !i.key.ty3d && layer < i.key.layers.max(1)).max_by_key(|i| i.used.get())?;
        let k = i.key;
        if !matches!(k.format, F::R32_UINT | F::R32_SFLOAT | F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::A2B10G10R10_UNORM_PACK32 | F::B10G11R11_UFLOAT_PACK32) {
            return None;
        }
        let img = i.image;
        let (w, h) = (w.clamp(1, k.width), h.clamp(1, k.height));
        let x = ((u.clamp(0.0, 1.0) * k.width as f32) as u32).saturating_sub(w / 2).min(k.width - w);
        let y = ((v.clamp(0.0, 1.0) * k.height as f32) as u32).saturating_sub(h / 2).min(k.height - h);
        let size = 4 * w as u64 * h as u64;
        let (buf, mem, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST).ok()?;
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: layer, layer_count: 1 })
                .image_offset(hal::Offset3D { x: x as i32, y: y as i32, z: 0 })
                .image_extent(hal::Extent3D { width: w, height: h, depth: 1 });
            hal::Cmd::raw(cmd).copy_image_to_buffer(img, hal::Layout::General, buf, &[region]);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let raw = unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() };
        hal::free_buffer(buf, mem);
        Some(raw)
    }

    pub fn probe_used(&mut self, u: f32, v: f32) -> Vec<String> {
        use hal::Format as F;
        let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        // (Bytes a texel takes in the copy, channels, decoder kind.)
        let shape = |f: hal::Format| -> Option<(u64, usize, u8)> {
            Some(match f {
                F::R16G16B16A16_SFLOAT => (8, 4, 1),
                F::R16G16_SFLOAT => (4, 2, 1),
                F::R16_SFLOAT => (2, 1, 1),
                F::R32G32B32A32_SFLOAT => (16, 4, 2),
                F::R32G32_SFLOAT => (8, 2, 2),
                F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => (4, 1, 2),
                F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB => (4, 4, 3),
                F::R8G8_UNORM => (2, 2, 3),
                F::R8_UNORM | F::R8_UINT => (1, 1, 3),
                F::R16_UNORM => (2, 1, 4),
                F::R16G16_UNORM => (4, 2, 4),
                F::B10G11R11_UFLOAT_PACK32 => (4, 3, 5),
                F::A2B10G10R10_UNORM_PACK32 => (4, 4, 6),
                F::R32_UINT => (4, 1, 7),
                F::R32G32_UINT => (8, 2, 7),
                _ => return None,
            })
        };
        // (Each of the first 16 layers of a layered image: `layer` the eighth field.)
        let mut picks: Vec<(ImageKey, hal::Image, u32, u32, u32, u32, u64, (u64, usize, u8), u32)> = Vec::new();
        let mut size = 0u64;
        let mut keys: Vec<&Image> = self.map.values().filter(|i| i.gpu_written && !i.key.ty3d && frame.saturating_sub(i.used.get()) <= 1).collect();
        keys.sort_by_key(|i| (i.key.base, i.key.format.as_raw(), i.key.width));
        for i in keys {
            let k = i.key;
            let Some(sh) = shape(k.format) else { continue };
            let (bw, bh) = (4u32.min(k.width), 4u32.min(k.height));
            let x = ((u.clamp(0.0, 1.0) * k.width as f32) as u32).min(k.width - bw);
            let y = ((v.clamp(0.0, 1.0) * k.height as f32) as u32).min(k.height - bh);
            for layer in 0..k.layers.clamp(1, 16) {
                picks.push((k, i.image, x, y, bw, bh, size, sh, layer));
                size += (sh.0 * (bw * bh) as u64 + 15) & !15;
            }
        }
        if picks.is_empty() {
            return Vec::new();
        }
        let Ok((buf, mem, ptr)) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST) else { return vec!["no staging buffer".into()] };
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            for p in &picks {
                let aspect = if is_depth(p.0.format) { hal::Aspects::DEPTH } else { hal::Aspects::COLOR };
                let region = hal::BufferImageCopy::default()
                    .buffer_offset(p.6)
                    .image_subresource(hal::ImageLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: p.8, layer_count: 1 })
                    .image_offset(hal::Offset3D { x: p.2 as i32, y: p.3 as i32, z: 0 })
                    .image_extent(hal::Extent3D { width: p.4, height: p.5, depth: 1 });
                hal::Cmd::raw(cmd).copy_image_to_buffer(p.1, hal::Layout::General, buf, &[region]);
            }
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let raw = unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() };
        hal::free_buffer(buf, mem);
        let mut out = Vec::with_capacity(picks.len());
        for (k, _, _, _, bw, bh, off, (tb, ch, kind), layer) in picks {
            let n = (bw * bh) as usize;
            let mut sum = [0f64; 4];
            for t in 0..n {
                let p = &raw[off as usize + t * tb as usize..off as usize + (t + 1) * tb as usize];
                let word = |o: usize| u32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]);
                for (c, s) in sum.iter_mut().enumerate().take(ch) {
                    *s += match kind {
                        1 => half_to_f32(u16::from_le_bytes([p[2 * c], p[2 * c + 1]])) as f64,
                        2 => f32::from_le_bytes([p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3]]) as f64,
                        3 => p[c] as f64 / 255.0,
                        4 => u16::from_le_bytes([p[2 * c], p[2 * c + 1]]) as f64 / 65535.0,
                        5 => {
                            // B10G11R11: R 11 bits, G 11, B 10 (5-bit exponents, no sign).
                            let w = word(0);
                            let (bits, shift, mant) = [(11u32, 0u32, 6u32), (11, 11, 6), (10, 22, 5)][c];
                            let x = (w >> shift) & ((1 << bits) - 1);
                            let (e, m) = (x >> mant, x & ((1 << mant) - 1));
                            if e == 0 { (m as f64 / (1u64 << mant) as f64) * 2f64.powi(-14) } else { (1.0 + m as f64 / (1u64 << mant) as f64) * 2f64.powi(e as i32 - 15) }
                        }
                        6 => {
                            let w = word(0);
                            if c < 3 { ((w >> (10 * c)) & 1023) as f64 / 1023.0 } else { (w >> 30) as f64 / 3.0 }
                        }
                        _ => word(4 * c) as f64,
                    };
                }
            }
            let means: Vec<String> = sum.iter().take(ch).map(|s| format!("{:.4}", s / n as f64)).collect();
            let at = if k.layers > 1 { format!(" layer {layer}") } else { String::new() };
            out.push(format!("{:#x} {}x{}x{}{at} {:?}: {}", k.base, k.width, k.height, k.layers, k.format, means.join(" ")));
        }
        out
    }

    /// The GPU image last rendered at `base` (display buffers).
    /// `size`: the size the buffer is registered with: an image of that
    /// size first (the title draws a display buffer at another size after
    /// it changes its display mode, and the larger image of the old size
    /// stays at the address, no longer drawn), else the largest.
    pub fn rendered_at(&self, base: u64, size: Option<(u32, u32)>) -> Option<(hal::Image, hal::Format, u32, u32)> {
        let at = || self.map.values().filter(|i| i.key.base == base && i.gpu_written && !is_depth(i.key.format));
        let area = |i: &&Image| i.key.width as u64 * i.key.height as u64;
        size.and_then(|(w, h)| at().filter(|i| (i.key.width, i.key.height) == (w, h)).max_by_key(area))
            .or_else(|| at().max_by_key(area))
            .map(|i| {
                // Presented: in use even when not rendered again (a static
                // screen flipped as it is), so never evicted meanwhile.
                i.used.stamp(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
                (i.image, i.key.format, i.key.width, i.key.height)
            })
    }

    /// Reads mip 0 / layer 0 of a color image back (tightly packed texels).
    pub fn read_back(&mut self, image: hal::Image, format: hal::Format, width: u32, height: u32) -> Result<Vec<u8>, String> {
        if texel_bytes(format) == 0 || is_compressed(format) || is_depth(format) {
            return Err(format!("read back of {format:?} unsupported"));
        }
        self.read_back_aspect(image, format, hal::Aspects::COLOR, width, height)
    }

    /// One texel at (x, y) of mip 0 / layer 0 of one aspect, in the layout
    /// of `read_back_aspect` (pixel watches of frame captures).
    pub fn read_back_texel(&mut self, image: hal::Image, format: hal::Format, aspect: hal::Aspects, x: u32, y: u32) -> Result<Vec<u8>, String> {
        let bpp = if aspect == hal::Aspects::STENCIL {
            1
        } else if aspect == hal::Aspects::DEPTH {
            if matches!(format, hal::Format::D16_UNORM | hal::Format::D16_UNORM_S8_UINT) { 2 } else { 4 }
        } else {
            texel_bytes(format) as u64
        };
        if bpp == 0 || is_compressed(format) {
            return Err(format!("texel read back of {format:?} unsupported"));
        }
        let (buf, mem, ptr) = hal::host_buffer(bpp.max(4), hal::BufUsage::TRANSFER_DST)?;
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_offset(hal::Offset3D { x: x as i32, y: y as i32, z: 0 })
                .image_extent(hal::Extent3D { width: 1, height: 1, depth: 1 });
            hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let out = unsafe { std::slice::from_raw_parts(ptr, bpp as usize).to_vec() };
        hal::free_buffer(buf, mem);
        Ok(out)
    }

    /// Reads mip 0 / layer 0 of one aspect back: color texels, depth as 32-bit
    /// float (D32 formats) or 16-bit unorm (D16), stencil as bytes.
    pub fn read_back_aspect(&mut self, image: hal::Image, format: hal::Format, aspect: hal::Aspects, width: u32, height: u32) -> Result<Vec<u8>, String> {
        self.read_back_level(image, format, aspect, width, height, 0)
    }

    /// `read_back_aspect` of one mip level (`width`, `height`: that level's size).
    pub fn read_back_level(&mut self, image: hal::Image, format: hal::Format, aspect: hal::Aspects, width: u32, height: u32, level: u32) -> Result<Vec<u8>, String> {
        self.read_back_slice(image, format, aspect, width, height, level, 0, 1, 1)
    }

    /// Readback of consecutive array layers, or a whole 3D mip (depth > 1).
    #[allow(clippy::too_many_arguments)]
    fn read_back_slice(&mut self, image: hal::Image, format: hal::Format, aspect: hal::Aspects, width: u32, height: u32, level: u32, layer: u32, depth: u32, layers: u32) -> Result<Vec<u8>, String> {
        let mut readback = READBACK.lock();
        self.read_back_slice_locked(image, format, aspect, width, height, level, layer, depth, layers, &mut readback, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_back_slice_locked(&mut self, image: hal::Image, format: hal::Format, aspect: hal::Aspects, width: u32, height: u32, level: u32, layer: u32, depth: u32, layers: u32, readback: &mut Option<(hal::Buffer, hal::Memory, usize, u64)>, flush: bool) -> Result<Vec<u8>, String> {
        let bpp = if aspect == hal::Aspects::STENCIL {
            1
        } else if aspect == hal::Aspects::DEPTH {
            if matches!(format, hal::Format::D16_UNORM | hal::Format::D16_UNORM_S8_UINT) { 2 } else { 4 }
        } else {
            texel_bytes(format) as u64
        };
        let size = bpp * width as u64 * height as u64 * depth as u64 * layers as u64;
        let (buf, ptr) = readback_locked(readback, size)?;
        if flush { flush_uploads(); }
        self.one_shot_after_flush(None, |cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: aspect, mip_level: level, base_array_layer: layer, layer_count: layers })
                .image_extent(hal::Extent3D { width, height, depth });
            hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let out = unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() };
        Ok(out)
    }

    /// The cached 2D color images at `base`, each read back as it is (mip 0, layer 0; blocks of
    /// a compressed one): a name of its size and format, its raw data (frame captures: an atlas written through one view and sampled through another).
    pub fn raw_incarnations(&mut self, base: u64) -> Vec<(String, Vec<u8>)> {
        let found: Vec<(ImageKey, hal::Image)> = self.map.iter().filter(|(k, _)| k.base == base && !k.ty3d && !is_depth(k.format)).map(|(k, i)| (*k, i.image)).collect();
        let mut out = Vec::new();
        for (k, image) in found {
            let bytes = texel_bytes(k.format) as u64;
            let (w, h) = if is_compressed(k.format) { (k.width.div_ceil(4), k.height.div_ceil(4)) } else { (k.width, k.height) };
            let size = w as u64 * h as u64 * bytes;
            if size == 0 || size > 256 << 20 {
                continue;
            }
            let Ok((buf, mem, ptr)) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST) else { continue };
            self.one_shot(|cmd| {
                let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                let region = hal::BufferImageCopy::default()
                    .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(hal::Extent3D { width: k.width, height: k.height, depth: 1 });
                hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
                let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
            });
            let data = unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() };
            hal::free_buffer(buf, mem);
            out.push((format!("{w}x{h}x{bytes}_{:?}", k.format), data));
        }
        out
    }

    /// Read an existing cache incarnation only: observing a draw must not create a new
    /// target, upload guest bytes or change alias ownership. Return the actual selected key.
    pub fn diagnostic_read(&mut self, wanted: ImageKey, level: u32, slice: u32, attachment: bool, storage: bool) -> Result<(ImageKey, Vec<u8>), String> {
        let key = if attachment {
            if self.map.contains_key(&wanted) { Some(wanted) } else { self.alias(&wanted, false) }
        } else { self.lookup(&wanted, storage).map(|(k, _)| k) }.ok_or("no cached image (not created/uploaded yet)")?;
        if level >= key.levels || (!key.ty3d && slice >= key.layers) { return Err("subresource outside cached image".into()); }
        let (w, h) = ((key.width >> level).max(1), (key.height >> level).max(1));
        let depth = if key.ty3d { (key.layers >> level).max(1) } else { 1 };
        // Sampled/storage array views can read/write every layer, not only layer zero.
        let layers = if !attachment && !key.ty3d { key.layers - slice } else { 1 };
        let aspect = if is_depth(key.format) { hal::Aspects::DEPTH } else { hal::Aspects::COLOR };
        if is_compressed(key.format) || texel_bytes(key.format) == 0 { return Err("compressed/unknown-format diagnostic read skipped".into()); }
        if w as u64 * h as u64 * depth as u64 * layers as u64 * texel_bytes(key.format) as u64 > 64 << 20 { return Err("diagnostic image exceeds 64 MiB limit".into()); }
        let raw = self.read_back_slice(self.map[&key].image, key.format, aspect, w, h, level, if key.ty3d { 0 } else { slice }, depth, layers)?;
        Ok((key, raw))
    }

    /// Share of zero bytes in the cached image a T# resolves to, at the T#'s
    /// base mip (layer 0), as the GPU holds it (frame captures; compare with
    /// the guest data).
    pub fn gpu_zero_stats(&mut self, t: &Tsharp) -> Option<String> {
        let (k, _) = self.lookup(&Self::key_of(t)?, false)?;
        if k.ty3d || is_depth(k.format) {
            return None;
        }
        let image = self.map.get(&k)?.image;
        let mip = t.base_level.min(k.levels.saturating_sub(1));
        let (w, h) = ((k.width >> mip).max(1), (k.height >> mip).max(1));
        let bytes = texel_bytes(k.format) as u64;
        let size = if is_compressed(k.format) { w.div_ceil(4) as u64 * h.div_ceil(4) as u64 * bytes } else { w as u64 * h as u64 * bytes };
        if size == 0 || size > 64 << 20 {
            return None;
        }
        let (buf, mem, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST).ok()?;
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 })
                .image_extent(hal::Extent3D { width: w, height: h, depth: 1 });
            hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let data = unsafe { std::slice::from_raw_parts(ptr, size as usize) };
        let z = data.iter().filter(|&&b| b == 0).count() * 100 / data.len();
        // The same mip of the guest data, detiled now: elements (blocks of
        // block-compressed formats) that differ from the GPU's copy.
        let mut cmp = String::new();
        let mut per_mip = false;
        let gpu_written = self.map.get(&k).is_some_and(|i| i.gpu_written);
        if let (Some(el), false) = (elem_log2(t.format), gpu_written) {
            if let Some(lay) = tiling::layout(t.sw_mode, el, k.width, k.height, k.levels, is_block(t.format)) {
                let e = 1u64 << el;
                let (s, n) = part_range(&lay, e, mip as usize, 0);
                let m = &lay.mips[mip as usize];
                if m.width as u64 * m.height as u64 * e != size {
                    cmp = format!("; not compared with the guest data (its mip is {}x{} elements of {e} bytes)", m.width, m.height);
                } else if !super::cp::guest_readable(t.base + s, n) {
                    cmp = "; guest mip not readable now".into();
                } else {
                    let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, (s + n) as usize) };
                    let mut lin = Vec::new();
                    lay.detile(src, mip as usize, 0, &mut lin);
                    let mut differ = 0usize;
                    let mut first = None;
                    for (i, (a, b)) in lin.chunks_exact(e as usize).zip(data.chunks_exact(e as usize)).enumerate() {
                        if a != b {
                            differ += 1;
                            first.get_or_insert(i);
                        }
                    }
                    let total = (lin.len() / e as usize).max(1);
                    // Both copies' raw elements, for offline decoding (the
                    // first 16 differing textures of a session).
                    static RAW_DUMPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if first.is_some() && RAW_DUMPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                        if let Some(dir) = crate::run_dir() {
                            let tdir = dir.join("textures");
                            let _ = std::fs::create_dir_all(&tdir);
                            let name = format!("{:010x}_f{}_{}x{}_m{mip}", t.base, t.format, m.width, m.height);
                            let _ = std::fs::write(tdir.join(format!("{name}_gpu.raw")), data);
                            let _ = std::fs::write(tdir.join(format!("{name}_guest.raw")), &lin);
                        }
                    }
                    per_mip = first.is_some();
                    // One-row float4 tables (gradient ramps): eight of the GPU copy's texels.
                    if m.height == 1 && e == 16 && m.width >= 8 {
                        let px: Vec<String> = (0..8u32)
                            .map(|j| {
                                let i = (j * (m.width - 1) / 7) as usize * 16;
                                let f = |o: usize| f32::from_le_bytes(data[i + o..i + o + 4].try_into().unwrap());
                                format!("({:.2} {:.2} {:.2} {:.2})", f(0), f(4), f(8), f(12))
                            })
                            .collect();
                        cmp.push_str(&format!("; texels {}", px.join(" ")));
                    }
                    cmp = cmp + &match first {
                        None => format!("; equal to the guest data ({total} elements)"),
                        Some(i) => format!(
                            "; {differ} of {total} elements ({}%) differ from the guest data detiled now, first at element {},{}",
                            differ * 100 / total,
                            i % m.width as usize,
                            i / m.width as usize
                        ),
                    };
                }
            }
        }
        hal::free_buffer(buf, mem);
        // Its base mip differs from the guest data: every mip's share.
        if per_mip {
            let shares: Vec<String> = (0..k.levels).filter_map(|m| self.mip_vs_guest(image, &k, t, m).map(|(d, n)| format!("m{m} {}%", d * 100 / n.max(1)))).collect();
            cmp.push_str(&format!("; per mip, elements differing from the guest data: {}", shares.join(" ")));
            cmp.push_str(&self.tail_view_report(&k, t));
        }
        Some(format!("gpu image mip {mip}: {z}% zero{cmp}"))
    }

    /// Captures: where GPU work wrote a compressed texture's mip-tail block
    /// through its tail view (the GPU-written single-level view of the
    /// block at the base: elements that differ from the guest block), next
    /// to where the layout puts each tail mip ("" without such a view).
    fn tail_view_report(&mut self, k: &ImageKey, t: &Tsharp) -> String {
        let Some(el) = elem_log2(t.format) else { return String::new() };
        let Some(lay) = tiling::layout(t.sw_mode, el, k.width, k.height, k.levels, true) else { return String::new() };
        let bytes = texel_bytes(k.format);
        let Some(view) = self
            .by_base
            .get(&k.base)
            .into_iter()
            .flatten()
            .filter_map(|kk| self.map.get(kk))
            .find(|i| i.gpu_written && !is_compressed(i.key.format) && !i.key.ty3d && i.key.levels == 1 && texel_bytes(i.key.format) == bytes && i.key.width == lay.block_w && i.key.height == lay.block_h)
            .map(|i| (i.image, i.key))
        else {
            return String::new();
        };
        let (vw, vh) = (view.1.width, view.1.height);
        let Some(vlay) = tiling::layout(t.sw_mode, el, vw, vh, 1, false) else { return String::new() };
        let e = 1u64 << el;
        let size = vw as u64 * vh as u64 * e;
        if !super::cp::guest_readable(t.base, vlay.size(1)) {
            return "; tail view: guest block not readable".into();
        }
        let Ok((buf, mem, ptr)) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST) else { return String::new() };
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(hal::Extent3D { width: vw, height: vh, depth: 1 });
            hal::Cmd::raw(cmd).copy_image_to_buffer(view.0, hal::Layout::General, buf, &[region]);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let data = unsafe { std::slice::from_raw_parts(ptr, size as usize) }.to_vec();
        hal::free_buffer(buf, mem);
        let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, vlay.size(1) as usize) };
        let mut lin = Vec::new();
        vlay.detile(src, 0, 0, &mut lin);
        // Rows of written elements as x ranges (a written element differs
        // from the guest block).
        let mut rows: Vec<String> = Vec::new();
        let mut written = 0usize;
        for y in 0..vh as usize {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for x in 0..vw as usize {
                let i = (y * vw as usize + x) * e as usize;
                if lin[i..i + e as usize] != data[i..i + e as usize] {
                    written += 1;
                    match runs.last_mut() {
                        Some(r) if r.1 == x => r.1 = x + 1,
                        _ => runs.push((x, x + 1)),
                    }
                }
            }
            if !runs.is_empty() && rows.len() < 24 {
                rows.push(format!("y{y}: {}", runs.iter().map(|r| format!("{}..{}", r.0, r.1)).collect::<Vec<_>>().join(",")));
            }
        }
        let tails: Vec<String> = lay.mips.iter().enumerate().filter_map(|(i, m)| m.tail.map(|(x, y)| format!("m{i} at {x},{y} {}x{}", m.width, m.height))).collect();
        format!("; tail view {vw}x{vh}: {written} elements written by GPU work (rows {}); the layout's tail mips: {}", rows.join(" | "), tails.join(", "))
    }

    /// One mip (layer 0) of a cached image read back and compared with the
    /// guest data detiled now (frame captures): (differing elements, all).
    fn mip_vs_guest(&mut self, image: hal::Image, k: &ImageKey, t: &Tsharp, mip: u32) -> Option<(usize, usize)> {
        let el = elem_log2(t.format)?;
        let lay = tiling::layout(t.sw_mode, el, k.width, k.height, k.levels, is_block(t.format))?;
        let m = lay.mips.get(mip as usize)?;
        let e = 1u64 << el;
        let (w, h) = ((k.width >> mip).max(1), (k.height >> mip).max(1));
        let bytes = texel_bytes(k.format) as u64;
        let size = if is_compressed(k.format) { w.div_ceil(4) as u64 * h.div_ceil(4) as u64 * bytes } else { w as u64 * h as u64 * bytes };
        if size == 0 || size > 64 << 20 || m.width as u64 * m.height as u64 * e != size {
            return None;
        }
        let (s, n) = part_range(&lay, e, mip as usize, 0);
        if !super::cp::guest_readable(t.base + s, n) {
            return None;
        }
        let (buf, mem, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST).ok()?;
        self.one_shot(|cmd| {
            let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            let region = hal::BufferImageCopy::default()
                .image_subresource(hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 })
                .image_extent(hal::Extent3D { width: w, height: h, depth: 1 });
            hal::Cmd::raw(cmd).copy_image_to_buffer(image, hal::Layout::General, buf, &[region]);
            let hb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[hb], &[]);
        });
        let data = unsafe { std::slice::from_raw_parts(ptr, size as usize) };
        let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, (s + n) as usize) };
        let mut lin = Vec::new();
        lay.detile(src, mip as usize, 0, &mut lin);
        let differ = lin.chunks_exact(e as usize).zip(data.chunks_exact(e as usize)).filter(|(a, b)| a != b).count();
        let total = lin.len() / e as usize;
        hal::free_buffer(buf, mem);
        Some((differ, total))
    }

    /// An upscaler's view of a resource (`gpu::upscale`): the image behind `t` as a binding
    /// finds it (GENERAL layout), with its format, size, usage and the aspect its view shows.
    pub fn upscale_tex(&mut self, t: &Tsharp, storage: bool, frame: u64) -> Result<super::upscale::Tex, String> {
        let (view, image) = self.view(t, storage, frame)?;
        let key = self.map.values().find(|i| i.image == image).map(|i| i.key).ok_or("its image is not in the cache")?;
        let c = ctx();
        let f = unsafe { c.instance.get_physical_device_format_properties(c.pdev, hal::vulkan::format(key.format)) }.optimal_tiling_features;
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        if f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if !is_depth(key.format) {
            let sprops = unsafe { c.instance.get_physical_device_format_properties(c.pdev, hal::vulkan::format(storage_format(key.format))) };
            if sprops.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                usage |= vk::ImageUsageFlags::STORAGE;
            }
        }
        if f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if f.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        let aspect = if is_depth(key.format) { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        Ok(super::upscale::Tex {
            image,
            view,
            range: vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
            format: vk::Format::from_raw(key.format.as_raw()),
            size: (key.width, key.height),
            usage,
            layout: vk::ImageLayout::GENERAL,
        })
    }


    /// Diagnosis (`imgpng <address> <name>`): the largest GPU-written color image at `base`
    /// (mip 0, layer 0) to `<dir>/<name>.png`; its description.
    pub fn dump_one(&mut self, base: u64, dir: &std::path::Path, name: &str) -> Result<String, String> {
        // A depth surface: its depth as R32 floats (`<name>.raw`).
        if let Some(k) = self.map.values().filter(|i| i.key.base == base && is_depth(i.key.format)).max_by_key(|i| i.gpu_written).map(|i| i.key) {
            // (Also when the color images there were never written by the GPU: a depth
            // surface's R32F alias the cache keeps apart.)
            let only_depth = self.map.values().all(|i| i.key.base != base || is_depth(i.key.format));
            if only_depth || self.map[&k].gpu_written && self.map.values().all(|i| i.key.base != base || is_depth(i.key.format) || !i.gpu_written) {
                let image = self.map[&k].image;
                let raw = self.read_back_aspect(image, k.format, hal::Aspects::DEPTH, k.width, k.height)?;
                let mut out = Vec::with_capacity(raw.len() + 8);
                out.extend_from_slice(&k.width.to_le_bytes());
                out.extend_from_slice(&k.height.to_le_bytes());
                out.extend_from_slice(&raw);
                std::fs::write(dir.join(format!("{name}.raw")), out).map_err(|e| e.to_string())?;
                return Ok(format!("{}x{} {:?} depth", k.width, k.height, k.format));
            }
        }
        let k = self.map.values().filter(|i| i.key.base == base && !is_depth(i.key.format)).max_by_key(|i| (i.key.width as u64 * i.key.height as u64, i.gpu_written, i.key.levels)).map(|i| i.key).ok_or("no color image there")?;
        // Every image cached at that address (writers and readers keyed apart would show here).
        let all: Vec<String> = self.map.values().filter(|i| i.key.base == base).map(|i| format!("{}x{}x{} {:?} {} levels{}", i.key.width, i.key.height, i.key.layers, i.key.format, i.key.levels, if i.gpu_written { " gpu-written" } else { "" })).collect();
        let image = self.map[&k].image;
        let raw = self.read_back(image, k.format, k.width, k.height)?;
        // Float images as their raw texels too (`<name>.raw`: width, height as u32, then the
        // texels): a PNG clamps their range. R32F images with mips: each further level as
        // `<name>_m<level>.raw` (depth pyramids).
        if matches!(k.format, hal::Format::R16G16B16A16_SFLOAT | hal::Format::R32G32B32A32_SFLOAT | hal::Format::R16G16_SFLOAT | hal::Format::B10G11R11_UFLOAT_PACK32 | hal::Format::R32_SFLOAT) {
            let mut out = Vec::with_capacity(raw.len() + 8);
            out.extend_from_slice(&k.width.to_le_bytes());
            out.extend_from_slice(&k.height.to_le_bytes());
            out.extend_from_slice(&raw);
            std::fs::write(dir.join(format!("{name}.raw")), out).map_err(|e| e.to_string())?;
            if k.format == hal::Format::R32_SFLOAT && !k.ty3d && k.layers == 1 {
                for level in 1..k.levels {
                    let (w, h) = ((k.width >> level).max(1), (k.height >> level).max(1));
                    let raw = self.read_back_level(image, k.format, hal::Aspects::COLOR, w, h, level)?;
                    let mut out = Vec::with_capacity(raw.len() + 8);
                    out.extend_from_slice(&w.to_le_bytes());
                    out.extend_from_slice(&h.to_le_bytes());
                    out.extend_from_slice(&raw);
                    std::fs::write(dir.join(format!("{name}_m{level}.raw")), out).map_err(|e| e.to_string())?;
                }
            }
        }
        if let Some(rgba) = to_rgba8(k.format, &raw) {
            std::fs::write(dir.join(format!("{name}.png")), super::png::encode(k.width, k.height, &rgba)).map_err(|e| e.to_string())?;
        }
        Ok(format!("{}x{} {:?} {} levels (cached there: {})", k.width, k.height, k.format, k.levels, all.join("; ")))
    }

    /// Writes the GPU-written color images (mip 0, layer 0) to `dir` as PNG
    /// files named <address>_<width>x<height>_<format>.png (frame captures).
    pub fn dump_targets(&mut self, dir: &std::path::Path) -> usize {
        self.dump_targets_inner(dir, None)
    }

    /// Targets bound for writing in one captured frame, including raw texels and a manifest.
    /// No address-sorted cap: it could exclude the scene while retaining old menu targets.
    pub fn dump_frame_targets(&mut self, dir: &std::path::Path, bases: &std::collections::BTreeSet<u64>) -> usize {
        self.dump_targets_inner(dir, Some(bases))
    }

    fn dump_targets_inner(&mut self, dir: &std::path::Path, bases: Option<&std::collections::BTreeSet<u64>>) -> usize {
        let selected = |i: &&Image| i.gpu_written && bases.is_none_or(|b| b.contains(&i.key.base));
        let mut keys: Vec<ImageKey> = self.map.values().filter(selected).filter(|i| !is_depth(i.key.format)).map(|i| i.key).collect();
        keys.sort_by_key(|k| (k.base, k.format.as_raw()));
        let _ = std::fs::create_dir_all(dir);
        let mut n = 0;
        let mut stats = String::from("Snapshots at frame end, mip 0 / layer 0. Raw files: little-endian u32 width,height then native-format texels. Match addresses to cb/depth/written image bindings in capture-<flip>.txt; targets may be reused within a frame.
");
        for k in keys.into_iter().take(if bases.is_some() { usize::MAX } else { 256 }) {
            let image = self.map[&k].image;
            let name = if bases.is_some() {
                format!("{:010x}_{}x{}_{:?}_levels{}_layers{}_3d{}_cube{}", k.base, k.width, k.height, k.format, k.levels, k.layers, k.ty3d, k.cube)
            } else { format!("{:010x}_{}x{}_{:?}", k.base, k.width, k.height, k.format) };
            let raw = match self.read_back(image, k.format, k.width, k.height) {
                Ok(raw) => raw,
                Err(e) => { stats.push_str(&format!("{name}: readback failed: {e}\n")); continue; }
            };
            if bases.is_some() {
                let mut bytes = Vec::with_capacity(8 + raw.len());
                bytes.extend_from_slice(&k.width.to_le_bytes());
                bytes.extend_from_slice(&k.height.to_le_bytes());
                bytes.extend_from_slice(&raw);
                if let Err(e) = std::fs::write(dir.join(format!("{name}.raw")), bytes) { stats.push_str(&format!("{name}: write failed: {e}\n")); }
                stats.push_str(&format!("{name}: {} bytes, {} nonzero bytes, {} levels, {} layers\n", raw.len(), raw.iter().filter(|&&b| b != 0).count(), k.levels, k.layers));
            }
            if let Some(s) = float_stats(k.format, &raw) {
                stats.push_str(&format!("{name}: {s}\n"));
            }
            let Some(rgba) = to_rgba8(k.format, &raw) else {
                // (A format without a picture, such as a G-buffer packed in integers: its texels.)
                if bases.is_none() {
                    let _ = std::fs::write(dir.join(format!("{name}.raw")), &raw);
                }
                continue;
            };
            if std::fs::write(dir.join(format!("{name}.png")), super::png::encode(k.width, k.height, &rgba)).is_ok() {
                n += 1;
            }
        }
        // Depth surfaces: depth statistics and the stencil values present.
        let mut dkeys: Vec<ImageKey> = self.map.values().filter(selected).filter(|i| is_depth(i.key.format)).map(|i| i.key).collect();
        dkeys.sort_by_key(|k| k.base);
        for k in dkeys.into_iter().take(if bases.is_some() { usize::MAX } else { 64 }) {
            let image = self.map[&k].image;
            let name = if bases.is_some() {
                format!("{:010x}_{}x{}_{:?}_levels{}_layers{}_3d{}_cube{}", k.base, k.width, k.height, k.format, k.levels, k.layers, k.ty3d, k.cube)
            } else { format!("{:010x}_{}x{}_{:?}", k.base, k.width, k.height, k.format) };
            if aspects(k.format).contains(hal::Aspects::DEPTH) {
                if let Ok(raw) = self.read_back_aspect(image, k.format, hal::Aspects::DEPTH, k.width, k.height) {
                    if bases.is_some() {
                        let mut bytes = Vec::with_capacity(8 + raw.len());
                        bytes.extend_from_slice(&k.width.to_le_bytes());
                        bytes.extend_from_slice(&k.height.to_le_bytes());
                        bytes.extend_from_slice(&raw);
                        if let Err(e) = std::fs::write(dir.join(format!("{name}_depth.raw")), bytes) { stats.push_str(&format!("{name}: depth write failed: {e}\n")); }
                    }
                    if raw.len() as u64 == 4 * k.width as u64 * k.height as u64 {
                        if let Some(s) = float_stats(hal::Format::R32_SFLOAT, &raw) {
                            stats.push_str(&format!("{name} depth: {s}\n"));
                        }
                        // Depth as gray, scaled to the largest value.
                        let d: Vec<f32> = raw.chunks_exact(4).map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]])).collect();
                        let max = d.iter().copied().filter(|v| v.is_finite()).fold(0f32, f32::max).max(f32::MIN_POSITIVE);
                        let gray: Vec<u8> = d.iter().flat_map(|&v| {
                            let g = ((v / max).clamp(0.0, 1.0) * 255.0) as u8;
                            [g, g, g, 255]
                        }).collect();
                        let _ = std::fs::write(dir.join(format!("{name}_depth.png")), super::png::encode(k.width, k.height, &gray));
                    }
                }
            }
            if has_stencil(k.format) {
                if let Ok(raw) = self.read_back_aspect(image, k.format, hal::Aspects::STENCIL, k.width, k.height) {
                    let mut hist = [0u64; 256];
                    for &v in &raw {
                        hist[v as usize] += 1;
                    }
                    let mut top: Vec<(u64, usize)> = hist.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(v, &c)| (c, v)).collect();
                    top.sort_unstable_by(|a, b| b.cmp(a));
                    let list: Vec<String> = top.iter().take(12).map(|(c, v)| format!("{v:#04x}: {c}")).collect();
                    stats.push_str(&format!("{name} stencil: {}\n", list.join(", ")));
                    let gray: Vec<u8> = raw.iter().flat_map(|&v| [v, v, v, 255]).collect();
                    let _ = std::fs::write(dir.join(format!("{name}_stencil.png")), super::png::encode(k.width, k.height, &gray));
                }
            }
        }
        let _ = std::fs::write(dir.join("stats.txt"), stats);
        n
    }

    /// Whether a T# resolves to an image the GPU owns (written by GPU work;
    /// never re-uploaded from guest memory).
    pub fn gpu_owned(&self, t: &Tsharp) -> bool {
        let Some(key) = Self::key_of(t) else { return false };
        match self.map.get(&key) {
            Some(i) => i.gpu_written,
            None => self.alias(&key, true).is_some(),
        }
    }

    /// The cached image a T# resolves to (mip 0, layer 0): raw texels in its
    /// Vulkan format, width, height and bytes per texel (diagnostics).
    pub fn snapshot_raw(&mut self, t: &Tsharp) -> Result<(Vec<u8>, u32, u32, u32), String> {
        self.snapshot_raw_level(t, 0)
    }

    /// `snapshot_raw` of one mip level (absolute; color images only past level 0).
    pub fn snapshot_raw_level(&mut self, t: &Tsharp, level: u32) -> Result<(Vec<u8>, u32, u32, u32), String> {
        let want = Self::key_of(t).ok_or("unsupported format")?;
        let key = match self.lookup(&want, false) {
            Some((k, _)) => k,
            None => self.alias(&want, false).ok_or("not cached")?,
        };
        let image = self.map[&key].image;
        if level > 0 {
            if is_depth(key.format) || is_compressed(key.format) || texel_bytes(key.format) == 0 || level >= key.levels {
                return Err(format!("level {level} of {:?} ({} levels) not read", key.format, key.levels));
            }
            let (w, h) = ((key.width >> level).max(1), (key.height >> level).max(1));
            let raw = self.read_back_level(image, key.format, hal::Aspects::COLOR, w, h, level)?;
            return Ok((raw, w, h, texel_bytes(key.format)));
        }
        if is_depth(key.format) {
            // Rendered depth or stencil read as a texture (R32F / R16 / R8 uint).
            let aspect = if want.format == hal::Format::R8_UINT { hal::Aspects::STENCIL } else { hal::Aspects::DEPTH };
            let raw = self.read_back_aspect(image, key.format, aspect, key.width, key.height)?;
            let texel = (raw.len() as u64 / (key.width as u64 * key.height as u64).max(1)) as u32;
            return Ok((raw, key.width, key.height, texel));
        }
        let raw = self.read_back(image, key.format, key.width, key.height)?;
        Ok((raw, key.width, key.height, texel_bytes(key.format)))
    }

    /// Mip 0 of one array layer (absolute) of the cached color image a T# resolves to, and that
    /// image's key (frame captures).
    pub fn snapshot_layer(&mut self, t: &Tsharp, layer: u32) -> Result<(ImageKey, Vec<u8>), String> {
        let want = Self::key_of(t).ok_or("unsupported format")?;
        let (key, _) = self.lookup(&want, false).ok_or("not cached")?;
        if key.ty3d || layer >= key.layers || is_depth(key.format) || is_compressed(key.format) || texel_bytes(key.format) == 0 {
            return Err(format!("layer {layer} of {:?} ({} layers) not read", key.format, key.layers));
        }
        let raw = self.read_back_slice(self.map[&key].image, key.format, hal::Aspects::COLOR, key.width, key.height, 0, layer, 1, 1)?;
        Ok((key, raw))
    }

    /// Mip 0 of the cached 3D color image a T# resolves to, every slice in order, and that
    /// image's key (frame captures).
    pub fn snapshot_volume(&mut self, t: &Tsharp) -> Result<(ImageKey, Vec<u8>), String> {
        let want = Self::key_of(t).ok_or("unsupported format")?;
        let (key, _) = self.lookup(&want, false).ok_or("not cached")?;
        if !key.ty3d || is_compressed(key.format) || texel_bytes(key.format) == 0 {
            return Err(format!("{:?} (3D {}) not read as a volume", key.format, key.ty3d));
        }
        let raw = self.read_back_slice(self.map[&key].image, key.format, hal::Aspects::COLOR, key.width, key.height, 0, 0, key.layers, 1)?;
        Ok((key, raw))
    }

    /// One texel of the cached image a T# resolves to (mip 0, layer 0; depth
    /// images: the aspect the T# reads), with the image's size and format
    /// (pixel watches of captures).
    pub fn texel_of(&mut self, t: &Tsharp, x: u32, y: u32) -> Result<(Vec<u8>, u32, u32, hal::Format), String> {
        let want = Self::key_of(t).ok_or("unsupported format")?;
        let key = match self.lookup(&want, false) {
            Some((k, _)) => k,
            None => self.alias(&want, false).ok_or("not cached")?,
        };
        let image = self.map[&key].image;
        let (x, y) = (x.min(key.width.saturating_sub(1)), y.min(key.height.saturating_sub(1)));
        let aspect = if !is_depth(key.format) {
            hal::Aspects::COLOR
        } else if want.format == hal::Format::R8_UINT {
            hal::Aspects::STENCIL
        } else {
            hal::Aspects::DEPTH
        };
        Ok((self.read_back_texel(image, key.format, aspect, x, y)?, key.width, key.height, key.format))
    }

    /// The cached image a T# resolves to (mip 0, layer 0) as RGBA8, and the
    /// statistics of float formats (captures).
    pub fn snapshot(&mut self, t: &Tsharp) -> Result<(Vec<u8>, u32, u32, Option<String>), String> {
        let key = Self::key_of(t).ok_or("unsupported format")?;
        let key = if self.map.contains_key(&key) { key } else { self.alias(&key, false).ok_or("not cached")? };
        let image = self.map[&key].image;
        let raw = self.read_back(image, key.format, key.width, key.height)?;
        Ok((to_rgba8(key.format, &raw).ok_or("format")?, key.width, key.height, float_stats(key.format, &raw)))
    }

    /// Which cached image a T# resolves to now (frame captures).
    pub fn describe(&self, t: &Tsharp) -> String {
        let Some(key) = Self::key_of(t) else { return "unsupported format".into() };
        let all: Vec<String> = self
            .map
            .values()
            .filter(|i| i.key.base == t.base)
            .map(|i| format!("{}x{}x{} {:?} l{} m{}{}{}", i.key.width, i.key.height, i.key.layers, i.key.format, i.key.layers, i.key.levels, if i.gpu_written { " gpu" } else { "" }, if i.key == key { " =key" } else { "" }))
            .collect();
        let pick = match self.lookup(&key, false) {
            Some((k, "exact")) => format!("exact{}", if self.map[&k].gpu_written { "" } else { " (uploaded)" }),
            Some((k, how)) => format!("{how} {:#x} {:?} l{} m{}", k.base, k.format, k.layers, k.levels),
            None => "new upload".into(),
        };
        // Share of zero bytes in the first 64 KiB of the guest data (texture
        // data not loaded yet reads as zeros).
        let n = 64u64 << 10;
        let zeros = if super::cp::guest_readable(t.base, n) {
            let s = unsafe { std::slice::from_raw_parts(t.base as *const u8, n as usize) };
            format!("; guest data {}% zero", s.iter().filter(|&&b| b == 0).count() * 100 / s.len())
        } else {
            "; guest data unreadable".into()
        };
        // Per mip in the sampled range (upload layout): share of zero bytes
        // where each mip's elements are read from.
        let mut per_mip = String::new();
        if let (Some(el), false) = (elem_log2(t.format), key.ty3d) {
            if let Some(lay) = tiling::layout(t.sw_mode, el, key.width, key.height, key.levels, is_block(t.format)) {
                let e = 1u64 << el;
                for m in (t.base_level as usize)..lay.mips.len().min(t.base_level as usize + 4) {
                    let ml = &lay.mips[m];
                    let (mut z, mut n) = (0u64, 0u64);
                    for y in (0..ml.height).step_by((ml.height as usize / 16).max(1)) {
                        for x in (0..ml.width).step_by((ml.width as usize / 16).max(1)) {
                            let a = t.base + lay.offset(m, 0, x, y);
                            if super::cp::guest_readable(a, e) {
                                let s = unsafe { std::slice::from_raw_parts(a as *const u8, e as usize) };
                                z += s.iter().filter(|&&b| b == 0).count() as u64;
                                n += e;
                            }
                        }
                    }
                    if n > 0 {
                        per_mip.push_str(&format!(" m{m}:{}%", z * 100 / n));
                    }
                }
            }
        }
        if !per_mip.is_empty() {
            per_mip = format!("; zero bytes per mip{per_mip}");
        }
        // Uploaded textures: whether the sampled hashes of the source bytes
        // changed since the last upload (what the CPU-write check compares).
        if let Some(img) = self.map.get(&key).filter(|i| !i.gpu_written) {
            if let (Some((b, n)), Some(hashes)) = (img.source.and_then(super::track::range), img.hashes) {
                let now = all_hashes(b, n);
                let changed = (0..SLICES).filter(|&s| now[s] != hashes[s]).count();
                per_mip.push_str(&format!("; hashed slices changed since upload {changed}/{SLICES} (checked frame {})", img.checked_frame));
            }
        }
        format!("{pick}; images at base: [{}]{zeros}{per_mip}", all.join(", "))
    }

    /// View of a T# (format, type, levels/layers, swizzle) for sampling or storage.
    /// Bindings of a view in its translation's dimension, not the T#'s (`view_as`): [2D textures
    /// as 1-layer arrays, arrays' base slices as 2D] (status).
    pub fn keyed_views() -> [u64; 2] {
        [KEYED_VIEWS[0].load(std::sync::atomic::Ordering::Relaxed), KEYED_VIEWS[1].load(std::sync::atomic::Ordering::Relaxed)]
    }

    pub fn view(&mut self, t: &Tsharp, storage: bool, frame: u64) -> Result<(hal::ImageView, hal::Image), String> {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::ImageLookup);
        self.view_as(t, storage, frame, None)
    }

    /// `view` as `want` where the binding's translation keys the image by its instructions'
    /// dimension (`shaders::d2_resources`): a 2D texture as a 1-layer 2D-array view, a 2D
    /// array's base slice as a 2D view (what the hardware reads for such addresses).
    pub fn view_as(&mut self, t: &Tsharp, storage: bool, frame: u64, want: Option<hal::ViewDim>) -> Result<(hal::ImageView, hal::Image), String> {
        self.view_as_format(t, storage, frame, want, None)
    }

    /// `view_as` whose view takes `format` (a storage view of the same texel size: the R64
    /// view 64-bit image atomics use on an R32G32 image) instead of the T#'s.
    pub fn view_as_format(&mut self, t: &Tsharp, storage: bool, frame: u64, want: Option<hal::ViewDim>, format: Option<hal::Format>) -> Result<(hal::ImageView, hal::Image), String> {
        if format.is_some() {
            return self.view_full(t, storage, frame, want, format).map(|r| (r.0, r.1));
        }
        if want.is_some() {
            KEYED_VIEWS[(want == Some(hal::ViewDim::D2)) as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if storage {
            return self.view_full(t, storage, frame, want, None).map(|r| (r.0, r.1));
        }
        // Generations read first, the image's region's too when the image
        // exists: a change during the full lookup (its refresh) makes the
        // entry stale at its next use.
        use std::sync::atomic::Ordering::Acquire;
        let (gpu_gen, bgen) = (GPU_IMAGES_GEN.load(Acquire), base_gen(t.base).load(Acquire));
        let key = Self::key_of(t);
        let region_before = key.and_then(|k| self.map.get(&k)).and_then(|i| i.source_gen);
        let rgen = region_before.map_or(0, |g| g.load(Acquire));
        let mk = view_key(t, want);
        if let Some(m) = self.view_memo.get(&mk).copied() {
            // (An image whose upload a thread left for after the lock goes
            // the full way, whose `refresh` waits for it: a memo another
            // waiting thread made would hand it out unrecorded.)
            if m.miss(t, frame, scrubbing()) == 0 && !self.upload_pending(m.image) {
                m.used.stamp(frame);
                // This thread's memo too: without it every thread but the one
                // that made the entry took this lock for each lookup (64% of
                // view lookups missed their memo, run 20261012-073715).
                tls(|tm| {
                    if tm.views.len() >= tm.cap {
                        tm.views.clear();
                    }
                    tm.views.insert(mk, ViewMemo { frame, ..m });
                });
                return Ok((m.view, m.image));
            }
        }
        let r = self.view_full(t, storage, frame, want, None)?;
        // The region of the image found (an alias of another format, or a
        // GPU-written image, has none): known before the lookup, or the
        // entry is good for this call only.
        let looked = key.map(|k| self.lookup(&k, false));
        let found = looked.flatten().and_then(|(k, _)| self.map.get(&k)).filter(|i| i.image == r.1);
        let region = found.and_then(|i| i.source_gen);
        let live = found.is_some_and(|i| self.rewritten.get(&i.key).is_some_and(|w| w.live(frame)));
        // A view onto a GPU-written image at the T#'s own address under another key (a format
        // alias of a render target): no region to watch, and none needed, as for the GPU-written
        // image's own key; the memo keeps to GPU_IMAGES_GEN and the address's `base_gen`, which
        // every change of such an image moves. (Made for one call before: ~215 full lookups a
        // flip under the lock in GTA VI, bud1.)
        let gpu_alias = found.is_none() && memo_gpu_alias() && self.by_base.get(&t.base).is_some_and(|ks| ks.iter().any(|k| self.map.get(k).is_some_and(|i| i.image == r.1 && i.gpu_written)));
        if found.is_none() && !gpu_alias && super::exec::profiling_on() {
            // (Why: no key, no image under it, or another image than the view's. Profiled runs
            // only, in the memo stats' window: Codex C40.)
            let why = match looked {
                None => 0,
                Some(None) => 1,
                Some(Some((k, how))) => match self.map.get(&k) {
                    None => 2,
                    Some(i) if i.gpu_written => 3 + (how != "exact") as usize,
                    Some(_) => 5,
                },
            };
            ONE_CALL[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let region_moved = region.is_some() && !region.zip(region_before).is_some_and(|(a, b)| std::ptr::eq(a, b));
        if found.is_some() && super::exec::profiling_on() {
            if live {
                ONE_CALL[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if region_moved {
                ONE_CALL[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let stale = live || (found.is_none() && !gpu_alias) || region_moved;
        let m = ViewMemo { frame, gpu_gen, base_gen: bgen, region, region_gen: rgen, stale, view: r.0, image: r.1, used: r.2 };
        if self.view_memo.len() >= MEMO_CAP {
            self.view_memo.clear();
        }
        self.view_memo.insert(mk, m);
        tls(|tm| {
            if tm.views.len() >= tm.cap {
                tm.views.clear();
            }
            tm.views.insert(mk, m);
        });
        Ok((r.0, r.1))
    }

    /// Whether `image`'s upload was left for after the lock and is not
    /// recorded yet (`refreshing`).
    fn upload_pending(&self, image: hal::Image) -> bool {
        !self.refreshing.is_empty() && self.refreshing.keys().any(|k| self.map.get(k).is_some_and(|m| m.image == image))
    }

    fn view_full(&mut self, t: &Tsharp, storage: bool, frame: u64, want: Option<hal::ViewDim>, format: Option<hal::Format>) -> Result<(hal::ImageView, hal::Image, UseStamp), String> {
        self.view_full_mode(t, storage, frame, want, format, storage)
    }

    fn view_full_mode(&mut self, t: &Tsharp, storage: bool, frame: u64, want: Option<hal::ViewDim>, format: Option<hal::Format>, mark_storage: bool) -> Result<(hal::ImageView, hal::Image, UseStamp), String> {
        if mark_storage {
            // DS_TRACE_IMAGE_WRITERS=<hex base> or <w>x<h>x<depth>: each
            // shader that binds such an image for writing, once.
            static WATCH: std::sync::OnceLock<Option<(u64, [u32; 3])>> = std::sync::OnceLock::new();
            let w = *WATCH.get_or_init(|| {
                let v = std::env::var("DS_TRACE_IMAGE_WRITERS").ok()?;
                let d: Vec<u32> = v.split('x').filter_map(|x| x.parse().ok()).collect();
                if d.len() == 3 {
                    Some((0, [d[0], d[1], d[2]]))
                } else {
                    u64::from_str_radix(v.trim_start_matches("0x"), 16).ok().map(|b| (b, [0; 3]))
                }
            });
            if let Some((base, dims)) = w {
                static SEEN: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
                let sh = BINDING_SHADER.with(|s| s.get());
                let hit = if base != 0 { t.base == base } else { [t.width, t.height, t.depth] == dims };
                if hit && SEEN.lock().get_or_insert_with(Default::default).insert((sh, t.base)) {
                    crate::info!("images: shader {sh:#x} writes {:#x} ({}x{}x{} format {}, frame {frame})", t.base, t.width, t.height, t.depth, t.format);
                }
            }
        }
        let mut key = self.image_for(t, frame, storage)?;
        // (A view of the top level alone of a texture made without it (`TOP_OUT`): made whole and
        // looked up again, as that level holds no memory and a least level of detail past a
        // view's last level is not allowed; the review of 2026-12-02.)
        if !storage && t.last_level < dropped(&key) {
            self.make_whole(&key, "a view of its dropped levels alone");
            key = self.image_for(t, frame, storage)?;
        }
        let layout = img_layout(t.format).unwrap();
        let req = layout.format;
        let depth = is_depth(key.format);
        let stencil = depth && req == hal::Format::R8_UINT;
        if depth && storage {
            return Err(format!("texture {:#x} aliases a depth surface (storage access not supported)", t.base));
        }
        // (Storage views take no swizzle and image stores no conversion.)
        if storage && !layout.identity() {
            return Err(format!("texture {:#x} format {} is held in another channel order or bit layout (storage access not supported)", t.base, t.format));
        }
        // Rendered depth is sampled through a view of its depth aspect (the
        // value arrives in R, like the 32-bit float texture the title reads).
        let fmt = if depth {
            key.format
        } else if storage {
            let f = storage_format(req);
            // (An order no host format holds: the program reorders, `shader_order`.)
            storage_order(f, t.dst_sel).unwrap_or(f)
        } else {
            req
        };
        // (An override of the same texel size: else the T#'s.)
        let fmt = match format {
            Some(f) if !depth && f.texel_bytes() == fmt.texel_bytes() => f,
            _ => fmt,
        };
        let levels = (t.last_level + 1).max(1);
        let _ = levels;
        let (vt, base_layer, layer_count) = if key.ty3d {
            (hal::ViewDim::D3, 0, 1)
        } else if t.ty == 11 && want == Some(hal::ViewDim::D2Array) {
            // Exact cube texel loads: the same image, format, mip range and swizzle, with
            // one array layer per face. Integer coordinates are relative to BASE_ARRAY.
            (hal::ViewDim::D2Array, t.base_array, t.depth.saturating_sub(t.base_array).max(1))
        } else if t.ty == 9 && want == Some(hal::ViewDim::D2Array) {
            (hal::ViewDim::D2Array, 0, 1)
        } else if t.ty == 13 && want == Some(hal::ViewDim::D2) {
            (hal::ViewDim::D2, t.base_array, 1)
        } else {
            match t.ty {
                11 if t.depth > 6 && !storage => (hal::ViewDim::CubeArray, 0, t.depth / 6 * 6),
                11 if !storage => (hal::ViewDim::Cube, 0, 6),
                11 => (hal::ViewDim::D2Array, 0, t.depth),
                12 | 13 | 15 => (hal::ViewDim::D2Array, t.base_array, t.depth.saturating_sub(t.base_array).max(1)),
                _ => (hal::ViewDim::D2, 0, 1),
            }
        };
        let sel = |s: u16| -> u8 { (s & 7) as u8 };
        // (The swizzle in host channels: `HostLayout::channel`. Depth views read the depth
        // surface's own format.)
        let swz = if storage {
            [4, 5, 6, 7]
        } else {
            let swz = [sel(t.dst_sel), sel(t.dst_sel >> 3), sel(t.dst_sel >> 6), sel(t.dst_sel >> 9)];
            if depth { swz } else { layout.view_swizzle(swz) }
        };
        // (The T#'s MIN_LOD, 4.8 fixed point in the resource's mips: where its streaming stops
        // the sampling, `vk::Ctx::view_min_lod`; without it, the view's samplers', `VIEW_FLOOR`.
        // Part of the view key: the same image is bound with other clamps as its mips stream in.)
        let min_lod = if storage { 0 } else { t.min_lod };
        let vkey = (fmt, vt, t.base_level, levels.saturating_sub(t.base_level).max(1), base_layer, layer_count, swz, (storage as u32) | (stencil as u32) << 1 | (min_lod << 8));
        if mark_storage {
            self.write_seq += 1;
        }
        let seq = self.write_seq;
        let place = if self.placed.is_empty() && self.copied.is_empty() { None } else { self.place_of(&key, storage) };
        if mark_storage && self.newer_depth(&key).is_some() {
            // (Reads are of this view again, until the depth image takes these writes.)
            depth_side_changed(key.base);
        }
        if mark_storage && matches!(key.format, hal::Format::R32_SFLOAT | hal::Format::R16_UNORM) && self.depth_feeds.insert(key.base) {
            // A possible compute view of a depth plane: memos of
            // `depth_copies_possible` see it from now on.
            LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        let img = self.map.get_mut(&key).unwrap();
        if mark_storage {
            img.write_gen = seq;
            img.used.stamp_drawn(super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
            let m = t.base_level as usize;
            if img.mip_gens.len() <= m {
                img.mip_gens.resize(m + 1, 0);
            }
            img.mip_gens[m] = seq;
            img.writer = BINDING_SHADER.with(|s| s.get());
            let follows = !img.gpu_written && img.source.is_some() && img.layout.is_some() && !self.refreshing.get(&key).is_some_and(|w| w.background) && follows_memory(&key, t.base_level);
            if follows {
                // Guest memory stays the source of its other levels; this one is the GPU's.
                img.note_stored_parts(t, (base_layer..base_layer + layer_count).map(|l| (t.base_level, l)).collect());
                LOWER_LEVELS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                if !img.gpu_written {
                    crate::info!("images: {:#x} {}x{} {:?} becomes a storage image (was uploaded: {}; shader {:#x}; swizzle mode {})", key.base, key.width, key.height, key.format, img.source.is_some(), BINDING_SHADER.with(|s| s.get()), t.sw_mode);
                    LOOKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                    gpu_images_changed(8);
                }
                img.gpu_written = true;
                img.source = None;
                img.source_gen = None;
                img.native_source_gen = None;
                img.gpu_parts.clear();
                img.part_gens.clear();
                self.gpu_bases.insert(key.base);
                self.index_owned(key);
                self.keep_borrowed(&key);
            }
        }
        let img = self.map.get_mut(&key).unwrap();
        img.used.stamp(frame);
        // (A view of the texture that holds its blocks, kept with that texture's views: another
        // format, so no key of its own.)
        let img = match place {
            Some((into, _)) => {
                let d = self.map.get_mut(&into).unwrap();
                d.used.stamp(frame);
                d
            }
            None => self.map.get_mut(&key).unwrap(),
        };
        if let Some(&v) = img.views.get(&vkey) {
            return Ok((v, img.image, img.used));
        }
        let comp = |s: u8| match s {
            0 => hal::Swizzle::Zero,
            1 => hal::Swizzle::One,
            4 => hal::Swizzle::R,
            5 => hal::Swizzle::G,
            6 => hal::Swizzle::B,
            _ => hal::Swizzle::A,
        };
        let levels_avail = img.key.levels;
        let base_level = t.base_level.min(levels_avail - 1);
        // (Clamped within the view's levels: a MIN_LOD past its last level would leave nothing.)
        // (A texture without its top level, `TOP_OUT`: sampled from the second level on, its
        // sizes and coordinates the title's: at least 1.0.)
        let gone = if storage { 0 } else { dropped(&img.key) };
        let no_top = gone > base_level && levels > gone;
        let lod = (min_lod as f32 / 256.0).min((levels_avail - 1) as f32);
        // (A least level of detail is the image's level, not the view's: Vulkan's views.)
        let lod = if no_top { lod.max(gone as f32) } else { lod };
        if min_lod != 0 {
            VIEW_MIN_LOD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let d = hal::ViewDesc {
            format: fmt,
            dim: vt,
            swizzle: swz.map(comp),
            range: hal::Subresources {
                aspects: if stencil { hal::Aspects::STENCIL } else if depth { hal::Aspects::DEPTH } else { hal::Aspects::COLOR },
                base_level,
                levels: if storage { 1 } else { (levels.saturating_sub(base_level)).clamp(1, levels_avail - base_level) },
                base_layer,
                layers: layer_count,
            },
            usage: if storage { hal::ViewUsage::Storage } else { hal::ViewUsage::Sampled },
            min_lod: if hal::caps().view_min_lod && (min_lod != 0 || no_top) { lod } else { 0.0 },
        };
        let v = {
            use hal::Backend;
            hal::B::create_view(img.image, &d).map_err(|e| format!("{e} ({vkey:?})"))?
        };
        img.views.insert(vkey, v);
        if (no_top || min_lod != 0) && !hal::caps().view_min_lod {
            // (From the view's first level, in sixteenths rounded up: never below the clamp.)
            let floor = ((lod - base_level as f32) * 16.0).ceil().clamp(0.0, 255.0) as u8;
            if floor > 0 {
                VIEW_FLOOR.write().get_or_insert_with(Default::default).insert(v, floor);
                FLOORS.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok((v, img.image, img.used))
    }

    /// Sampler of an S#; `compare`: used by depth-compare instructions (the
    /// S# compare function applies only to those).
    pub fn sampler(&mut self, s: [u32; 4], compare_use: bool) -> Result<hal::Sampler, String> {
        self.sampler_floored(s, compare_use, 0)
    }

    /// `sampler` whose least level of detail is at least `floor` sixteenths: for views whose first
    /// levels hold no memory or whose T# clamps them (`view_floor`). Its key's top byte.
    pub fn sampler_floored(&mut self, s: [u32; 4], compare_use: bool, floor: u8) -> Result<hal::Sampler, String> {
        // The PC filtering and the surfaces' extra level-of-detail bias below the title's own
        // render size (`sampler_key_extra`), read once: the key and the sampler agree.
        let extra = sampler_key_extra() | (floor as u32) << 24;
        let aniso_pc = (extra & 0xff) as u8;
        let bias16 = ((extra >> 8) & 0xff) as u8 as i8 as i32;
        let key = (s, compare_use, extra);
        if let Some(&v) = self.samplers.get(&key) {
            tls(|m| {
                m.samplers.insert(key, v);
            });
            return Ok(v);
        }
        let b = |v: u32, lo: u32, n: u32| (v >> lo) & ((1 << n) - 1);
        // (Mirror once without the device feature: mirrored repeat, `vk::mirror_clamp`.)
        let mirror_once = if hal::caps().mirror_clamp { hal::AddressMode::MirrorClampToEdge } else { hal::AddressMode::MirroredRepeat };
        let addr = |m: u32| match m {
            0 => hal::AddressMode::Repeat,
            1 => hal::AddressMode::MirroredRepeat,
            2 => hal::AddressMode::ClampToEdge,
            3 => mirror_once,
            4 | 6 => hal::AddressMode::ClampToBorder,
            _ => mirror_once,
        };
        let filt = |m: u32| if m & 1 != 0 { hal::Filter::Linear } else { hal::Filter::Nearest };
        let aniso = b(s[0], 9, 3);
        let compare = b(s[0], 12, 3);
        let mip = b(s[2], 26, 2);
        let border = match b(s[3], 30, 2) {
            1 => hal::BorderColor::OpaqueBlack,
            2 => hal::BorderColor::OpaqueWhite,
            _ => hal::BorderColor::TransparentBlack,
        };
        let lod_bias = ((b(s[2], 0, 14) << 18) as i32 >> 18) as f32 / 256.0;
        let min_lod = b(s[1], 0, 12) as f32 / 256.0;
        let max_lod = b(s[1], 12, 12) as f32 / 256.0;
        // The PC texture filtering (`ANISO`): anisotropic at that level for the title's
        // mipmapped, linearly filtered samplers that do not compare (its surface textures).
        let surface = !compare_use && mip == 2 && b(s[2], 22, 2) >= 1 && b(s[2], 20, 2) >= 1;
        let raise = aniso_pc > 1 && surface;
        // (While an upscaler fills in from below its output the same surface textures keep the
        // output's detail: the upscalers' guidance, a negative bias of log2 of the ratio.)
        if surface {
            note_title_bias(lod_bias);
        }
        let lod_bias = lod_bias + if surface { bias16 as f32 / 16.0 } else { 0.0 };
        let desc = hal::SamplerDesc {
            mag: filt(b(s[2], 20, 2)),
            min: filt(b(s[2], 22, 2)),
            mip: if mip == 2 { hal::Filter::Linear } else { hal::Filter::Nearest },
            address: [addr(b(s[0], 0, 3)), addr(b(s[0], 3, 3)), addr(b(s[0], 6, 3))],
            lod_bias: lod_bias.clamp(-15.0, 15.0),
            anisotropy: ((aniso > 0 && b(s[2], 22, 2) >= 2) || raise).then(|| ((1u32 << aniso.min(4)) as f32).max(if raise { aniso_pc as f32 } else { 1.0 })),
            // (`DS_CMP_ALWAYS=1`, diagnosis: every comparison passes, so depth-compare samples
            // of depth views read 1: no shadow from any shadow map.)
            compare: compare_use.then(|| match if cmp_always() { 7 } else { compare } {
                1 => hal::CompareOp::Less,
                2 => hal::CompareOp::Equal,
                3 => hal::CompareOp::LessOrEqual,
                4 => hal::CompareOp::Greater,
                5 => hal::CompareOp::NotEqual,
                6 => hal::CompareOp::GreaterOrEqual,
                7 => hal::CompareOp::Always,
                _ => hal::CompareOp::Never,
            }),
            min_lod: min_lod.max(floor as f32 / 16.0),
            max_lod: if mip == 0 || mip0_only() { min_lod.max(floor as f32 / 16.0) + 0.25 } else { max_lod.max(min_lod).max(floor as f32 / 16.0) },
            border,
        };
        let v = <hal::B as hal::Backend>::create_sampler(&desc)?;
        self.samplers.insert(key, v);
        tls(|m| {
            m.samplers.insert(key, v);
        });
        Ok(v)
    }

    pub fn count(&self) -> usize {
        self.map.len()
    }

    /// One status line (hang reports).
    pub fn status(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let remaps: Vec<String> = ["commit", "decommit", "protection"]
            .iter()
            .zip(&REMAP_UPLOADS)
            .map(|(what, s)| format!("{what} {} ({} unchanged, {} partial, {} ms)", s[0].load(Relaxed), s[1].load(Relaxed), s[2].load(Relaxed), s[3].load(Relaxed) / 1_000_000))
            .collect();
        let query_savings = if remap_candidate_queries() {
            format!("; remap part residency checks skipped {}", REMAP_PART_QUERIES_SAVED.load(Relaxed))
        } else {
            String::new()
        };
        let supersede = if remap_supersede() {
            let [skipped, coalesced, no_copy] = REMAP_SUPERSEDE.each_ref().map(|v| v.load(Relaxed));
            format!("; remap supersede: {skipped} skipped, {coalesced} coalesced, {no_copy} no-copy fast exits")
        } else {
            String::new()
        };
        let p = &PART_UPLOADS;
        let ww = &crate::mem::WRITE_WATCH_STATS;
        let check = if upload_check() {
            format!(
                " (checked: {} left out, {} changed; {} uploaded again, {} of them unchanged)",
                SUB_CHECKS[0].load(Relaxed),
                SUB_CHECKS[1].load(Relaxed),
                SUB_CHECKS[2].load(Relaxed),
                SUB_CHECKS[3].load(Relaxed)
            )
        } else {
            String::new()
        };
        let g: Vec<u64> = GPU_DETILE.iter().map(|c| c.load(Relaxed)).collect();
        let gpu = if g[0] + g[4] > 0 {
            let checked = if gpu_detile_check() { format!(", {} (mip, layer)s compared with the CPU's detiling of the bytes copied, {} differing, {} tiled ranges changed in guest memory during their upload", g[6], g[7], g[8]) } else { String::new() };
            format!("; detiled on the GPU: {} uploads ({} (mip, layer)s, {} MiB copied, {} MiB detiled, {} ms recording and submitting them; video-memory buffers made {}; transfers on the copy queue {}; 3D volumes {}), {} left to the CPU{checked}", g[0], g[1], g[2] >> 20, g[3] >> 20, g[5] / 1_000_000, g[9], g[10], g[11], g[4])
        } else {
            String::new()
        };
        let o: Vec<u64> = REFRESH_OUT.iter().map(|c| c.load(Relaxed)).collect();
        let f: Vec<u64> = FIRST_OUT.iter().map(|c| c.load(Relaxed)).collect();
        let gpu = if o[0] + o[3] + f[0] > 0 {
            format!("{gpu}; re-uploads detiled after the lock: {} ({} recorded, {} dropped: their image gone or GPU-written meanwhile; {} ms outside the lock), first uploads detiled after the lock: {} ({} recorded, {} dropped, {} failed; {} ms outside the lock), bindings that waited for one {} ({} ms); after mapping changes in the background (`DS_REMAP_ASYNC`): {} handed over, {} done, {} failed, {} ms; textures hashed after their uploads {} ({} ms in readability checks, {} ms reading); uploads whose parts the readability map alone answered {}", o[0], o[1], o[2], o[4] / 1_000_000, f[0], f[1], f[2], f[3], f[4] / 1_000_000, o[3], o[5] / 1_000_000, REMAP_BG[0].load(std::sync::atomic::Ordering::Relaxed), REMAP_BG[1].load(std::sync::atomic::Ordering::Relaxed), REMAP_BG[2].load(std::sync::atomic::Ordering::Relaxed), REMAP_BG[3].load(std::sync::atomic::Ordering::Relaxed) / 1_000_000, HASH_NS[0].load(std::sync::atomic::Ordering::Relaxed), HASH_NS[1].load(std::sync::atomic::Ordering::Relaxed) / 1_000_000, HASH_NS[2].load(std::sync::atomic::Ordering::Relaxed) / 1_000_000, MAP_ONLY_PARTS.load(std::sync::atomic::Ordering::Relaxed)) + &refresh_causes()
        } else {
            gpu
        };
        format!(
            "    images: {} cached ({} MiB; GPU-written {} ({} MiB), kept for the session; {} textures evicted, {} MiB, in {} rounds{}; [dropped unused, bytes, dropped from system memory for the GTT, bytes, of both made again, bytes] {:?}), {} uploads ({} re-uploads; {} MiB, {} ms detiling and copying: 2D {} MiB, {} ms detiling ({} ms choosing (mapping queries, hashes); CPU-detiled: staging buffers taken {} ms ({} from the pool, {} made for it, {} outside it: over 64 MiB), detiling into them {} ms, first uploads' hashes {} ms), {} ms staging, {} ms transfers; waits for uploads in flight {}; batched (`tune upload_batch`) {} in {} command buffers ({} first in a batch's submission, `DS_UPLOAD_RIDE`), {} waits; pages checked in the mapping table {} ({} of them while other mappings changed), again with the operating system {}); partial re-uploads {} ({} (mip, layer)s uploaded, {} left out, {} of them unchanged written ones, {} MiB){check}; write-watch takes (all) {} ({:.1} us each, {} pages, {} found clean by a probe); GPU-owned images overwritten through buffers: {} cleared ({} right after a zero fill, no wait), {} uploaded, {} kept (marked writes stored none of their pages; {} reloaded untold); re-uploads after mapping changes: {}{query_savings}{supersede}{gpu}; {}\n",
            self.map.len(),
            IMAGE_BYTES.load(Relaxed) >> 20,
            self.map.values().filter(|i| i.gpu_written).count(),
            self.map.values().filter(|i| i.gpu_written).map(|i| i.bytes).sum::<u64>() >> 20,
            EVICTED[0].load(Relaxed),
            EVICTED[1].load(Relaxed) >> 20,
            EVICTED[2].load(Relaxed),
            evicted_again_part(),
            AGED.each_ref().map(|c| c.load(Relaxed)),
            self.uploads,
            self.reuploads,
            self.upload_bytes >> 20,
            self.upload_ns / 1_000_000,
            DETILED.load(Relaxed) >> 20,
            UPLOAD_SPLIT[0].load(Relaxed) / 1_000_000,
            UPLOAD_SPLIT[3].load(Relaxed) / 1_000_000,
            UPLOAD_PHASES[0].load(Relaxed) / 1_000_000,
            STAGING_STATS[0].load(Relaxed),
            STAGING_STATS[1].load(Relaxed),
            STAGING_STATS[2].load(Relaxed),
            UPLOAD_PHASES[1].load(Relaxed) / 1_000_000,
            UPLOAD_PHASES[2].load(Relaxed) / 1_000_000,
            UPLOAD_SPLIT[1].load(Relaxed) / 1_000_000,
            UPLOAD_SPLIT[2].load(Relaxed) / 1_000_000,
            UPLOAD_WAITS.load(Relaxed),
            BATCHED_STATS[0].load(Relaxed),
            BATCHED_STATS[1].load(Relaxed),
            UPLOADS_RODE.load(Relaxed),
            BATCHED_STATS[2].load(Relaxed),
            UPLOAD_TABLE[0].load(Relaxed),
            UPLOAD_TABLE[2].load(Relaxed),
            UPLOAD_TABLE[1].load(Relaxed),
            p[0].load(Relaxed),
            p[1].load(Relaxed),
            p[2].load(Relaxed),
            SUB_SAME.load(Relaxed),
            p[3].load(Relaxed) >> 20,
            ww[0].load(Relaxed),
            ww[1].load(Relaxed) as f64 / ww[0].load(Relaxed).max(1) as f64 / 1000.0,
            ww[2].load(Relaxed),
            crate::mem::PROBE_CLEAN.load(Relaxed),
            self.overwrite_clears,
            ZERO_FILL_CLEARS.load(std::sync::atomic::Ordering::Relaxed),
            self.overwrite_uploads,
            self.overwrite_unwritten,
            self.overwrite_untold,
            remaps.join(", "),
            hal::image_memory_status()
        ) + &zero_census_line() + &reloads_line() + &format!("    textures read while GPU work wrote their memory: {} borrowed for the GPU, {} given back after CPU writes, {} kept as targets or storage images, {} now\n", BORROWS[0].load(std::sync::atomic::Ordering::Relaxed), BORROWS[1].load(std::sync::atomic::Ordering::Relaxed), BORROWS[2].load(std::sync::atomic::Ordering::Relaxed), BORROWED_NOW.load(std::sync::atomic::Ordering::Relaxed)) + &format!("    textures taken over for the GPU while their memory was being written (`tune adopt_written`): {:?} (and left: their kind, not mapped, cached otherwise, a parallel recorder)\n    images read after a fast clear and no draw (`tune cleared_reads`): {:?} (and left: no fill of their metadata known, another code, cached otherwise; taken with the metadata's value in doubt)\n    overwritten GPU-owned images: {} reloads left out for a whole-surface fast clear; {} reloaded in the command stream (`tune image_reload_gpu`; left to the CPU: {:?} for marked writes, depth, layout, mapping); uploaded again, by image: {}; {}\n    fast clears pending by marked writes alone, at their use: {:?} (nothing stored in the metadata: dropped, a fill's clear stood; stored there; not told); decided in the command stream (`tune clear_gpu`) {}, uses left to the CPU {:?} (parallel recorder, compute queue, off, layers or levels, unmarked writes)\n", ADOPTED.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)), CLEARED_READS.each_ref().map(|c| c.load(Relaxed)), self.overwrite_superseded, OVERWRITE_IN_STREAM.load(std::sync::atomic::Ordering::Relaxed), RELOAD_REFUSED.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)), Images::overwrite_census(), super::fe2::written_line(), self.meta_told, self.clears_gated, CLEARS_LEFT.each_ref().map(|c| c.load(Relaxed)))
    }
}

/// How a fill dispatch's writes are noted against the fast clears' metadata
/// (`note_meta_writes_but_fill`, `notes_for`; `DS_FILL_NOTE`): 2 the fill's own range left to the
/// fill for every image, so per-layer fills of one value keep it known (619c3a5's form, the
/// default again since 2026-11-21 night: 1-2's Gatehouse Hall 54.4 against 51.6 flips/s at
/// 240 Hz); 1 the same for layered (array) images only; 0 every write noted, the fill's own
/// range too. Its evening's flicker at 1-1's Start was a fill's clear left out of the draws'
/// published set (`note_meta_fill`), not this noting (FINDINGS.md 2026-11-21 night).
pub fn fill_note_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("DS_FILL_NOTE").ok().and_then(|v| v.trim().parse::<u8>().ok()).filter(|&m| m <= 2).unwrap_or(2))
}

/// Whether a fill's own write over `key`'s metadata is left to the fill in `mode`.
fn left_to_fill(mode: u8, key: &ImageKey) -> bool {
    match mode {
        2 => true,
        1 => key.layers > 1 && !key.ty3d,
        _ => false,
    }
}

#[cfg(test)]
mod refresh_completion_tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    // CPU-only fixture. No operation in these error paths needs a Vulkan device.
    fn test_memory() -> hal::ImageMemory {
        super::super::slab::Mem::test_empty()
    }

    fn pending(base: u64) -> (Images, RefreshJob) {
        let mut im = Images::empty(Default::default(), Default::default(), Default::default(), Default::default());
        let key = ImageKey { base, format: hal::Format::R8_UNORM, width: 32, height: 32, layers: 1, levels: 1, ty3d: false, cube: false };
        let region = super::super::track::watch(base, 4096).unwrap();
        let image = hal::Image::default();
        let mut t = Tsharp::decode(&[0; 8]);
        t.base = base;
        let wait = Arc::new(RefreshWait { background: true, ..Default::default() });
        im.refreshing.insert(key, wait.clone());
        im.map.insert(key, Image {
            key, image, views: Default::default(), gpu_written: false, source: Some(region),
            hashes: Some([42; SLICES]), checked_frame: 0, write_gen: 0, unsequenced_write: false, block_gen: 0,
            gpu_parts: vec![], part_gens: Vec::new(), mip_gens: vec![], span: 4096, layout: Some(t), overwritten: false,
            writer: 0, source_gen: None, native_source_gen: None, mem: test_memory(), bytes: 0, used: UseStamp::new(0),
        });
        let job = RefreshJob { key, image, t, region, range: (base, 4096), parts: Some(vec![(base, 1)]),
            all: false, cause: 3, remap: None, wait, first: false, keep: vec![] };
        (im, job)
    }

    #[test]
    fn disconnected_background_queue_returns_under_image_lock() {
        let (done, returned) = mpsc::channel();
        std::thread::spawn(move || {
            let (mut im, job) = pending(0x7651_0000);
            let (key, region, wait) = (job.key, job.region, job.wait.clone());
            let (tx, rx) = mpsc::channel();
            drop(rx);
            let _held = IMAGES.lock();
            assert!(im.queue_background(job, &tx).is_err());
            assert!(!im.refreshing.contains_key(&key));
            assert!(*wait.done.lock());
            assert!(matches!(super::super::track::take_dirty(region), Some((super::super::track::Why::Forced, None))));
            super::super::track::unwatch(region);
            done.send(()).unwrap();
        });
        returned.recv_timeout(Duration::from_secs(3)).expect("sender re-entered the image mutex or lost the retry");
    }

    #[test]
    fn old_completion_preserves_replacement_first_wait() {
        let (mut im, job) = pending(0x7653_0000);
        im.drop_image(&job.key).unwrap();
        let (mut other, new_job) = pending(job.key.base);
        let mut new_image = other.map.remove(&job.key).unwrap();
        new_image.image = <hal::Image as hal::AsRaw>::from_raw(2);
        im.map.insert(job.key, new_image);
        let replacement = Arc::new(RefreshWait::default());
        im.refreshing.insert(job.key, replacement.clone());
        let prepared = Prepared { copy: None, size: 4096, notes: vec![] };
        im.commit_refresh(&job, Ok(prepared), None, Instant::now()).unwrap();
        assert!(im.refreshing.get(&job.key).is_some_and(|w| Arc::ptr_eq(w, &replacement)));
        // A third recording thread still collects the replacement's wait.
        REFRESH_DEFER.with(|d| {
            let previous = d.replace(true);
            im.refresh(job.key, &new_job.t, 0).unwrap();
            d.set(previous);
        });
        REFRESH_WAITS.with(|v| assert!(Arc::ptr_eq(&v.borrow_mut().pop().unwrap(), &replacement)));
        assert!(!*replacement.done.lock());
        assert!(!super::super::track::is_dirty(new_job.region));
        super::super::track::unwatch(new_job.region);
    }
}


/// `DS_TRACE_REUPLOADS=1` (diagnosis): every re-upload of a texture of at least 1920x1080, logged
/// (the `report` warnings name each texture once).
fn trace_reupload(t: &Tsharp, why: &str, frame: u64, parts: usize, gpu_parts: bool) {
    // The narrowest texture traced: 1 stands for 1920, any larger value is the width itself.
    static FROM: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| match std::env::var("DS_TRACE_REUPLOADS").ok()?.parse().ok()? {
        0 => None,
        1 => Some(1920),
        n => Some(n),
    });
    if from.is_none_or(|w| t.width < w) {
        return;
    }
    crate::info!("reupload trace: {:#x} {}x{}x{} format {} frame {frame}: {why}, {parts} part(s), gpu parts {gpu_parts}", t.base, t.width, t.height, t.depth, t.format);
}

#[cfg(test)]
mod htile_tests {
    use super::htile_clears;
    #[test]
    fn htile_clear_words_by_layout() {
        // Z-only: ZMASK 0 with the range at its top (a clear to 1.0), stencil untouched.
        assert_eq!(htile_clears(0xffff_fff0, true), (true, false));
        assert_eq!(htile_clears(0, true), (true, false));
        // Expanded or compressed depth: no clear.
        assert_eq!(htile_clears(u32::MAX, true), (false, false));
        assert_eq!(htile_clears(0xffff_fff3, true), (false, false));
        // Depth and stencil: 0 clears both; ZMASK 0 with stencil state clears depth only.
        assert_eq!(htile_clears(0, false), (true, true));
        assert_eq!(htile_clears(0x0000_0030, false), (true, false));
        assert_eq!(htile_clears(u32::MAX, false), (false, false));
        // Read back: one word throughout, not one byte.
        assert_eq!(super::uniform_htile(&[0xffff_fff0; 16]), Some(0xffff_fff0));
        assert_eq!(super::uniform_word(&[0xffff_fff0; 16]), None);
        let mut w = [0xffff_fff0u32; 16];
        w[9] = 0xffff_ffff;
        assert_eq!(super::uniform_htile(&w), None);
    }
}

/// `DS_MIP0_ONLY=1` (diagnosis): every sampler reads mip 0 only (separates a wrong mip chain or
/// mip tail from a wrong top level).
fn mip0_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MIP0_ONLY").ok().as_deref() == Some("1"))
}

/// `Images::overwrite_census`: uploads of overwritten GPU-owned images by image.
static OVERWRITE_CENSUS: parking_lot::Mutex<std::collections::BTreeMap<(u64, u32, u32, String), [u64; 3]>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());
/// The last buffer write that covered each GPU-owned image (base -> (write base, bytes)).
static OVERWRITE_BY: parking_lot::Mutex<std::collections::BTreeMap<u64, (u64, u64)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

#[cfg(all(test, target_os = "linux"))]
mod export_lease_tests {
    use super::*;

    #[test]
    fn unordered_native_writes_prevent_overlap_admission() {
        use ash::vk::Handle;
        let image = |handle, generation| Image {
            image: hal::Image::from_raw(handle), key: ImageKey { base: 0, format: hal::Format::R8G8_UNORM, width: 160, height: 90, layers: 1, levels: 1, ty3d: false, cube: false },
            views: Default::default(), gpu_written: true, source: None, hashes: None, checked_frame: 0,
            write_gen: generation, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: vec![generation], span: 65536, layout: None, overwritten: false, writer: 0,
            source_gen: None, native_source_gen: None, mem: super::super::slab::Mem::test_empty(), bytes: 36864, used: UseStamp::new(0),
        };
        let mut sampled = image(1, 10);
        let mut older = image(2, 9);
        assert!(native_overlap_ordered(&sampled, &older));
        assert!(!native_overlap_ordered(&older, &sampled));
        sampled.unsequenced_write = true;
        assert!(!native_overlap_ordered(&sampled, &older));
        sampled.unsequenced_write = false;
        older.unsequenced_write = true;
        assert!(!native_overlap_ordered(&sampled, &older));
        older.unsequenced_write = false;
        sampled.key.levels = 4;
        assert!(!native_overlap_ordered(&sampled, &older));
        sampled.key.levels = 1;
        sampled.image = older.image;
        assert!(!native_overlap_ordered(&sampled, &older));
    }

    fn prepare() -> u64 {
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let base = 0x7a10_0000;
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 256, height: 144, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0, 0] };
        with(|im| im.surface_image(&surface)).unwrap();
        base
    }

    #[test]
    #[ignore = "requires RADV GPU, DS_IMAGE_EXPORT=1 and DS_UPLOAD_BATCH=1; run under GPU lock"]
    fn image_release_submits_pending_target_initialization() {
        let target = prepare();
        assert!(BATCHED.lock().as_ref().is_some_and(|b| b.open.is_some()), "fresh target initialization was recorded as a batched upload");
        let lease = unsafe { export(target) }.expect("fresh colour handoff");
        assert!(BATCHED.lock().as_ref().is_none_or(|b| b.open.is_none()), "release must submit the open upload batch");
        unsafe { lease.cancel() }.unwrap();
        let base = 0x7a20_0000;
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 256, height: 144, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0, 0] };
        with(|im| im.surface_image(&surface)).unwrap();
        assert!(BATCHED.lock().as_ref().is_some_and(|b| b.open.is_some()));
        let point = super::super::exec::next_seq().saturating_sub(1);
        let lease = unsafe { export_draw_queued(base, crate::mem::PAGE, &[], point) }.expect("fresh queued colour handoff");
        assert!(BATCHED.lock().as_ref().is_none_or(|b| b.open.is_none()));
        unsafe { lease.cancel() }.unwrap();
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run individually under the GPU lock"]
    fn lease_pins_cache_and_returns_ownership() {
        let base = prepare();
        let lease = unsafe { export(base) }.expect("colour surface export");
        let id = lease.backing.id;
        assert!(IMAGES.try_lock().is_none(), "eviction cannot acquire the image cache during handoff");
        assert!(unsafe { export(base) }.is_none(), "second lease cannot enter the locked cache");
        // A different guest range can change without invalidating this target.
        ::platform::guestmem::repaged(base + 4 * crate::mem::PAGE, crate::mem::PAGE);
        unsafe { lease.cancel() }.unwrap();
        assert!(IMAGES.try_lock().is_some());
        let lease = unsafe { export(base) }.unwrap();
        assert_eq!(lease.backing.id, id);
        // The ready timeline stands in for a completed native submission; no native draw here.
        let completion = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert_eq!(native_wrote(lease, completion, point).unwrap(), NativeWriteOutcome::Current);
        assert!(IMAGES.try_lock().is_some());
        assert!(!super::super::vk::image_export::active());
        // A remap of the leased address retires the old copy after native completion,
        // without stopping the device or leaving the old image in the cache.
        let lease = unsafe { export_with_span(base, 4 * crate::mem::PAGE) }.unwrap();
        let completion = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        ::platform::guestmem::repaged(base + crate::mem::PAGE, crate::mem::PAGE);
        assert_eq!(native_wrote(lease, completion, point).unwrap(), NativeWriteOutcome::Discarded);
        assert!(!super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!super::super::vk::image_export::active());
        assert!(IMAGES.try_lock().is_some());
        assert!(unsafe { export(base) }.is_none());
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; deliberate failed handoff, run alone under the GPU lock"]
    fn failed_handoff_stops_translated_gpu_use() {
        let base = prepare();
        let lease = unsafe { export(base) }.unwrap();
        let invalid_syncobj: std::os::fd::OwnedFd = std::fs::File::open("/dev/null").unwrap().into();
        assert!(native_wrote(lease, invalid_syncobj, 1).is_err());
        assert!(super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
        assert!(unsafe { export(base) }.is_none());
    }

    fn make_native_sample_fixture(base: u64, format: u16, ty: u32, dim: u32, depth: u32, mode: u32) -> Tsharp {
        let mut t = Tsharp::decode(&[0; 8]);
        t.base = base;
        t.format = format;
        t.ty = ty;
        t.width = dim;
        t.height = dim;
        t.depth = depth;
        t.sw_mode = mode;
        t.max_mip = 2;
        t.last_level = 2;
        t.dst_sel = 0xfac;
        let k = Images::key_of(&t).unwrap();
        with(|im| {
            let (image, mem, bytes) = im.create_in(k, false).unwrap();
            assert_eq!(mem.export_handle(), ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: k.levels, base_layer: 0, layers: if k.ty3d { 1 } else { k.layers } };
            im.one_shot(|cmd| {
                let b = hal::ImageBarrier::new(image, range, hal::Layout::Undefined, hal::Layout::General).access(hal::Access::empty(), hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::ALL, &[], &[b]);
            });
            im.map_insert(k, Image { image, key: k, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: None, checked_frame: 0, write_gen: 17, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: guest_size(&t).unwrap(), layout: Some(t), overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(0) });
            im.gpu_bases.insert(k.base);
            im.index_owned(k);
        });
        t
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run individually under GPU lock"]
    fn multi_image_sampled_handoff() {
        let target = prepare();
        let bc = make_native_sample_fixture(0x7a20_0000, 169, 9, 8, 1, 9);
        let mut mip = bc;
        mip.base_level = 1;
        mip.last_level = 1;
        let volume = make_native_sample_fixture(0x7a30_0000, 56, 10, 4, 4, 0);
        let samples = [prepare_native_sample(&bc, None).unwrap(), prepare_native_sample(&mip, None).unwrap(), prepare_native_sample(&volume, None).unwrap()];
        assert!(unsafe { export_draw(target, 0x20_0000, &samples) }.is_none());
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &samples) }.unwrap();
        assert_eq!(lease.sampled_backings.len(), 2);
        assert_eq!(lease.sampled_views.len(), 3);
        assert_eq!(lease.sampled_views[0].backing, lease.sampled_views[1].backing);
        assert_ne!(lease.sampled_views[0].descriptor, lease.sampled_views[1].descriptor);
        let address = |bytes: &[u8]| {
            let lo = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let hi = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            ((u64::from(hi & 0xff) << 32) | u64::from(lo)) << 8
        };
        for view in &lease.sampled_views {
            assert!(matches!(view.descriptor.len(), 32 | 64));
            assert_eq!(address(&view.descriptor), address(&view.allocation_descriptor));
            assert_ne!(address(&view.descriptor), 0);
        }
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
        // Handback did not give the sampled views storage write generations.
        let cache = IMAGES.lock();
        let im = cache.as_ref().unwrap();
        assert_eq!(im.map[&Images::key_of(&bc).unwrap()].write_gen, 17);
        assert_eq!(im.map[&Images::key_of(&volume).unwrap()].write_gen, 17);
        drop(cache);
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &samples) }.unwrap();
        ::platform::guestmem::repaged(volume.base, crate::mem::PAGE);
        unsafe { lease.cancel() }.unwrap();
        assert!(IMAGES.lock().as_ref().unwrap().map.get(&Images::key_of(&volume).unwrap()).is_none());
        assert!(!super::super::vk::image_export::active());
    }

    #[test]
    #[ignore = "requires RADV GPU, DS_IMAGE_EXPORT=1 and DS_TRACK=1; run under GPU lock"]
    fn tracked_cpu_sample_refuses_stale_token() {
        assert!(super::super::track::protected());
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.format = 169;
        tex.ty = 9;
        tex.width = 8;
        tex.height = 8;
        tex.depth = 1;
        tex.sw_mode = 9;
        tex.max_mip = 2;
        tex.last_level = 2;
        tex.dst_sel = 0xfac;
        tex.base = crate::mem::GUEST_BASE + 0x0040_0000;
        let size = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "native sample test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x5a, size as usize) };
        assert!(prepare_native_sample(&tex, None).is_none(), "first upload defers native admission");
        let sample = prepare_native_sample(&tex, None).expect("settled CPU texture");
        let region = sample.source.expect("tracked source").0;
        let lease = unsafe { export_draw(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.unwrap();
        unsafe { lease.cancel() }.unwrap();
        super::super::track::force_dirty(region);
        assert!(unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.is_none(), "stale generation must refuse before release");
        assert!(!super::super::vk::image_export::active());
    }

    #[test]
    #[ignore = "requires RADV GPU, DS_IMAGE_EXPORT=1 and DS_TRACK=1; run under GPU lock"]
    fn captured_bc_format_mip_views_share_allocations() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut textures = Vec::new();
        let mut mappings = Vec::new();
        // Captured DeS material textures: 2048x2048, 12 mips, including a BC7 base-mip-3 view.
        let formats = [(170, hal::Format::BC1_RGBA_SRGB_BLOCK, 110), (175, hal::Format::BC4_UNORM_BLOCK, 115), (181, hal::Format::BC7_UNORM_BLOCK, 121), (182, hal::Format::BC7_SRGB_BLOCK, 122)];
        for (i, (format, expected, _)) in formats.into_iter().enumerate() {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = crate::mem::GUEST_BASE + 0x0200_0000 + i as u64 * 0x0100_0000;
            tex.format = format;
            tex.ty = 9;
            tex.width = 2048;
            tex.height = 2048;
            tex.depth = 1;
            tex.sw_mode = 9;
            tex.max_mip = 11;
            tex.last_level = 11;
            tex.dst_sel = 0xfac;
            let size = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(tex.base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "native BC format fixture").unwrap();
            mappings.push((tex.base, size));
            unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x40, size as usize) };
            textures.push((tex, expected));
        }
        // Complete the fixture's CPU writes before preparing a whole draw. Linux write-watch
        // can report a delayed mark while another texture is uploaded; the lease must refuse
        // that entire attempt. Simulate subsequent draws rather than retaining stale tokens.
        for (tex, _) in &textures { assert!(prepare_native_sample(tex, None).is_none()); }
        let lease = (0..6).find_map(|attempt| {
            let mut samples = Vec::new();
            for &(tex, expected) in &textures {
                let first = prepare_native_sample(&tex, None);
                let mip = prepare_native_sample(&Tsharp { base_level: 3, ..tex }, None);
                if let (Some(first), Some(mip)) = (first, mip) {
                    assert_eq!(first.id, mip.id);
                    assert_eq!(first.key.format, expected);
                    assert_eq!(mip.key.format, expected);
                    samples.extend([first, mip]);
                }
            }
            // The material route seals and drains translated texture uploads before leasing.
            with(|im| im.one_shot(|_| {}));
            if samples.len() != 8 {
                eprintln!("material draw attempt {attempt}: {} settled views", samples.len());
                return None;
            }
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &samples) };
            if lease.is_none() {
                with(|im| {
                    for sample in &samples {
                        let img = &im.map[&sample.key];
                        eprintln!("material draw {attempt} {:?}: generation proof {:?}, token {:?}, settled {:?}", sample.key.format, img.native_source_gen, sample.source, img.source.and_then(super::super::track::settled_gen));
                    }
                });
            }
            lease
        }).expect("all captured material formats settled in the same draw");
        let allocations = lease.sampled_backings.len();
        let views: Vec<_> = lease.sampled_views.iter().map(|v| (v.backing, v.descriptor.clone(), v.allocation_descriptor.clone())).collect();
        unsafe { lease.cancel() }.unwrap();
        for (base, size) in mappings {
            crate::mem::MEM.lock().unmap_range(base, base + size);
        }
        assert!(!super::super::vk::image_export::active());
        assert_eq!(allocations, 4);
        assert_eq!(views.len(), 8);
        let words = |bytes: &[u8]| -> [u32; 8] { std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap())) };
        // SQ_IMG_RSRC_WORD1/2/3 fields in Mesa's gfx11-rsrc.json.
        for (pair, (_, _, hardware_format)) in views.chunks_exact(2).zip(formats) {
            assert_eq!(pair[0].0, pair[1].0);
            let a = words(&pair[0].1);
            let b = words(&pair[1].1);
            for (d, first_mip) in [(a, 0), (b, 3)] {
                assert_eq!((d[1] >> 20) & 0xff, hardware_format);
                assert_eq!(((d[1] >> 30) | ((d[2] & 0xfff) << 2)) + 1, 2048);
                assert_eq!(((d[2] >> 14) & 0x3fff) + 1, 2048);
                assert_eq!((d[3] >> 12) & 0xf, first_mip);
                assert_eq!((d[3] >> 16) & 0xf, 11);
            }
            assert_eq!(a[0], b[0]);
            assert_eq!(a[1] & 0xff, b[1] & 0xff);
            assert_eq!(pair[0].2, pair[1].2);
            eprintln!("BC sampled allocation {}: {:08x?}, mip3 {:08x?}", pair[0].0, a, b);
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn exact_colour_target_survives_ambiguous_base() {
        let base = prepare();
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 256, height: 144, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let other = Surface { format: hal::Format::R32_SFLOAT, width: 64, height: 64, ..surface };
        let other_key = with(|im| im.surface_image(&other)).unwrap();
        let request = prepare_native_colour_target(&surface, 0x100000).unwrap();
        assert_ne!(request.key, other_key);
        assert_eq!(with(|im| im.by_base[&base].len()), 2);
        assert!(unsafe { export_with_span(base, 0x100000) }.is_none());
        let lease = unsafe { export_draw_exact_why(request, &[], &[], None, None) }.unwrap();
        assert_eq!(lease.generation, request.id);
        unsafe { lease.cancel() }.unwrap();
        assert!(unsafe { export_draw_targets_exact_why(&[request, request], &[], &[], None, None) }.is_err());
        with(|im| { merge_clear(&mut im.pending_clears, other_key, 0x1234, Some(0), 0); });
        assert!(unsafe { export_draw_exact_why(request, &[], &[], None, None) }.is_err());
        with(|im| { im.pending_clears.remove(&other_key); });
        let group = unsafe { export_draw_targets_exact_why(&[request], &[], &[], None, None) }.unwrap();
        assert_eq!(group.colors[0].generation, request.id);
        unsafe { group.cancel() }.unwrap();
        with(|im| {
            let (retired, _, _) = im.drop_image(&request.key).unwrap();
            super::super::exec::bury_images(vec![retired]);
        });
        let fresh = prepare_native_colour_target(&surface, 0x100000).unwrap();
        assert_ne!(request.id, fresh.id);
        assert!(unsafe { export_draw_exact_why(request, &[], &[], None, None) }.is_err());
        let lease = unsafe { export_draw_exact_why(fresh, &[], &[], None, None) }.unwrap();
        unsafe { lease.cancel() }.unwrap();
        assert!(!super::super::vk::image_export::active());
        assert!(!super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn typed_colour_verification_preserves_optimal_image() {
        crate::mem::reserve_guest_range().unwrap();
        let other = prepare();
        let base = crate::mem::GUEST_BASE + 0x0100_0000;
        let mut t = Tsharp::decode(&[0x038b3b00, 0xc4700000, 0x00b3c13f, 0x91b00fac, 0, 0x00700000, 0, 0]);
        t.base = base;
        let span = guest_size(&t).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "typed optimal colour verifier test").unwrap();
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize); }
        let key = Images::key_of(&t).unwrap();
        with(|im| {
            im.view_full(&t, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            assert_eq!(im.map[&key].mem.export_handle(), ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        });
        let surface = Surface { base, format: key.format, width: key.width, height: key.height, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let target = prepare_native_colour_target(&surface, span).unwrap();
        native_colour_fill(target, [1.0, 0.5, 0.25, 0.0]).unwrap();
        let original = native_colour_snapshot(target).unwrap();
        assert_eq!(original.len(), 1280 * 720 * 8);
        assert!(original.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 56, 0, 52, 0, 0]));
        native_colour_fill(target, [0.0, 1.0, 0.0, 1.0]).unwrap();
        let sentinel = native_colour_snapshot(target).unwrap();
        assert!(sentinel.chunks_exact(8).all(|pixel| pixel == [0, 0, 0, 60, 0, 0, 0, 60]));
        assert!(native_colour_restore(target, &original[..original.len() - 1]).is_err());
        assert_eq!(native_colour_snapshot(target).unwrap(), sentinel);
        native_colour_restore(target, &original).unwrap();
        assert_eq!(native_colour_snapshot(target).unwrap(), original);
        let lease = unsafe { export(other) }.unwrap();
        assert!(native_colour_snapshot(target).is_err());
        assert!(native_colour_fill(target, [0.0; 4]).is_err());
        assert!(native_colour_restore(target, &original).is_err());
        unsafe { lease.cancel() }.unwrap();
        with(|im| { merge_clear(&mut im.pending_clears, key, 0x1234, Some(0), 0); });
        assert!(native_colour_snapshot(target).is_err());
        assert!(native_colour_fill(target, [0.0; 4]).is_err());
        with(|im| { im.pending_clears.remove(&key); });
        assert_eq!(native_colour_snapshot(target).unwrap(), original);
        with(|im| {
            let (retired, _, _) = im.drop_image(&key).unwrap();
            super::super::exec::bury_images(vec![retired]);
        });
        let fresh = prepare_native_colour_target(&surface, span).unwrap();
        assert_ne!(fresh.id, target.id);
        assert!(native_colour_snapshot(target).is_err());
        assert!(native_colour_restore(target, &original).is_err());
        ::platform::guestmem::repaged(base, crate::mem::PAGE);
        assert!(native_colour_snapshot(fresh).is_err());
        assert!(!super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU, DS_IMAGE_EXPORT=1 DS_NATIVE_GFX_GFX12_OPTIMAL=1; run under GPU lock"]
    fn gfx1201_optimal_colour_layout_query() {
        prepare();
        let base = 0x7a20_0000;
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 1920, height: 540, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let target = prepare_native_colour_target(&surface, 8_847_360).unwrap();
        let layout = super::super::vk::image_export::ColourLayout::Optimal { attrib3: 0x01018000 };
        assert_eq!(native_colour_layout(target).unwrap(), layout);
        native_colour_fill(target, [1.0, 0.5, 0.25, 0.0]).unwrap();
        let original = native_colour_snapshot(target).unwrap();
        assert_eq!(original.len(), 1920 * 540 * 8);
        assert!(original.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 56, 0, 52, 0, 0]));
        let lease = unsafe { export_draw_exact_why(target, &[], &[], None, None) }.unwrap();
        assert_eq!(lease.backing.colour_layout, layout);
        assert_eq!(lease.backing.id, target.backing_id());
        assert_eq!(lease.backing.modifier(), None);
        assert_eq!(lease.backing.size, 8_847_360);
        assert!(native_colour_layout(target).is_err());
        unsafe { lease.cancel() }.unwrap();
        native_colour_fill(target, [0.0; 4]).unwrap();
        native_colour_restore(target, &original).unwrap();
        assert_eq!(native_colour_snapshot(target).unwrap(), original);
        assert_eq!(native_colour_layout(target).unwrap(), layout);
    }

    /// Stock Vulkan rendering between two actual native draws on one exact
    /// cache token, including full typed restores and independent stock bytes.
    #[test]
    #[ignore = "GPU: GFX1201 same exact RGBA16F target token; reviewed stock/native inputs; rig lock required"]
    fn gfx1201_same_token_native_translated_native() {
        use ash::vk;
        use backend_amd::device::Device;
        use backend_amd::pm4::{gfx::{attr_ring_descriptor, preamble_gfx12, flush_cb_gfx12, GFX12_RING_BYTES},
            gfx12_state::{preallocated_state, ColorLayout, ColorTarget}, reemit::{self, Program}, Ib};
        use backend_amd::queue::{Engine, GpuBuf, ImportedBuf, ImportedSyncobj, Queue};
        use backend_amd::sync::{QueueId, TicketSet};
        use backend_amd::vm::{VmManager, kernel::SectionFiles, table::Section};
        use std::{os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd}, sync::Arc, time::Duration};

        struct Inputs(OwnedFd);
        impl SectionFiles for Inputs {
            fn fd(&self, sec: Section) -> Option<RawFd> { (sec == Section(0)).then_some(self.0.as_raw_fd()) }
            fn size(&self, _: Section) -> u64 { 2 << 20 }
        }
        let load = |name| std::fs::read(std::env::var(name).expect("pinned fixture file")).unwrap();
        let es = load("DES8917_ES");
        let ps = load("DES8917_PS");
        let reference = load("DES8917_REF");
        assert_eq!((es.len(), ps.len(), reference.len()), (280, 412, 1920 * 540 * 8));
        prepare();
        let surface = Surface { base: 0x7a20_0000, format: hal::Format::R16G16B16A16_SFLOAT, width: 1920, height: 540,
            layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let target = prepare_native_colour_target(&surface, 8_847_360).unwrap();
        let _mapping = crate::mem::try_mapping_read().expect("fixture mapping exclusion");
        assert_eq!(native_colour_layout(target).unwrap(), super::super::vk::image_export::ColourLayout::DrmModifier(0));
        native_colour_fill(target, [1.0, 2.0, 3.0, 4.0]).unwrap();
        let original = native_colour_snapshot(target).unwrap();
        assert!(original.chunks_exact(8).all(|p| p == [0, 60, 0, 64, 0, 66, 0, 68]));
        assert!(reference != original, "stock draw must change the sentinel");

        // The exact previously validated lifted shaders and captured V# inputs.
        let c = super::super::vk::ctx();
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drm)) };
        let dev = Arc::new(Device::open(drm.render_minor).unwrap());
        assert_eq!(dev.info.device_id, 0x7550);
        let fd = unsafe { libc::memfd_create(c"gfx12-token-fixture".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        assert!(fd >= 0);
        let inputs = Arc::new(Inputs(unsafe { OwnedFd::from_raw_fd(fd) }));
        assert_eq!(unsafe { libc::ftruncate(fd, 2 << 20) }, 0);
        assert_eq!(unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) }, 0);
        let vm = VmManager::new(dev.clone(), inputs, (0x3_0000_0000, 0x800_0000_0000)).unwrap();
        let data = [
            (0x4c7f642a0u64, 0, "000080bf610b363f00000000000080bf0000803f00000000333337bf610b363f00000000333337bf0000803f00000000333337bf610b363f00000000000080bf0000803f00000000"),
            (0x4c7f642f0, 0, "000000000000000000000000000000000000000000000000"),
            (0x30ec7ff90, 0x10000, "0000803f000000000000000000000000"),
        ];
        vm.mapped(0x4c7f60000, 0x10000, Some((Section(0), 0)), || TicketSet::EMPTY);
        vm.mapped(0x30ec70000, 0x10000, Some((Section(0), 0x10000)), || TicketSet::EMPTY);
        for (va, off, hex) in data {
            let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i+2], 16).unwrap()).collect();
            assert_eq!(unsafe { libc::pwrite(fd, bytes.as_ptr().cast(), bytes.len(), (off + (va & 0xffff)) as i64) }, bytes.len() as isize);
        }
        let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
        code.write(0, &es);
        code.write(es.len() as u64, &[0, 0, 0x9f, 0xbf].repeat(64));
        code.write(0x2000, &ps);
        code.write(0x2000 + ps.len() as u64, &[0, 0, 0x9f, 0xbf].repeat(64));
        let ring = GpuBuf::new(&dev, GFX12_RING_BYTES, false, false).unwrap();
        let mut ring_desc = attr_ring_descriptor(ring.va, 0xa80000);
        code.write(0x80a0, &ring_desc.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        ring_desc[1] |= 16 << 16;
        let es_program = Program { va: code.va, rsrc1: 0x622c0083, rsrc2: 0x30018, user: vec![3354804896, 786436, 3072, 304044, 3354804976, 262148, 3072, 233388, ring_desc[0], ring_desc[1], ring_desc[2], ring_desc[3]] };
        let ps_program = Program { va: code.va + 0x2000, rsrc1: 0x022c0001, rsrc2: 8, user: vec![247988112, 1048579, 1, 319404] };
        let mut guest = reemit::parse_regset(include_str!("../../../backend-amd/tests/data/des-2809-regset15.txt"), 15).unwrap();
        guest.iter_mut().find(|(addr, _)| *addr == 0x30908).unwrap().1 = 6;
        let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).unwrap();
        let label = GpuBuf::new(&dev, 64 << 10, false, false).unwrap();
        let mut draw_native = |number: u64| -> Vec<u8> {
            let lease = unsafe { export_draw_exact_why(target, &[], &[], None, None) }.unwrap();
            let prepared = (|| -> Result<_, String> {
                if lease.backing.id != target.backing_id() || lease.backing.modifier() != Some(0) || lease.backing.size != reference.len() as u64 || lease.backing.offset != 0 {
                    return Err("fixture linear colour backing changed".into());
                }
                let buffer = ImportedBuf::import(&dev, lease.backing.fd.as_raw_fd())?;
                let sync = ImportedSyncobj::import(&dev, lease.ready.0.as_raw_fd())?;
                let state = preallocated_state(&guest, ColorTarget { va: buffer.va, width: 1920, height: 540, layout: ColorLayout::Linear },
                    &es_program, &ps_program, es.len() as u32, ps.len() as u32, 4)?;
                Ok((buffer, sync, state))
            })();
            let (buffer, sync, state) = match prepared {
                Ok(value) => value,
                Err(error) => { unsafe { lease.cancel() }.unwrap(); panic!("{error}") }
            };
            let mut ib = Ib::new(true);
            preamble_gfx12(&mut ib, code.va, code.va + 0x8000, ring.va);
            ib.acquire_inv();
            state.emit(&mut ib);
            ib.draw_auto(4, 1);
            flush_cb_gfx12(&mut ib);
            ib.release(label.va, Some(number), false, true);
            let ticket = vm.with_bo_list_plus(&[buffer.kms], || {}, |list| q.submit(&mut ib, &[(sync.handle, lease.ready.1)], list)).unwrap().unwrap();
            assert!(q.wait(ticket.seq, Duration::from_secs(5)).unwrap());
            assert_eq!(label.read_u64(0), number);
            assert!(dev.new_fault().is_none());
            let completion = unsafe { OwnedFd::from_raw_fd(q.handle().export_fd().unwrap()) };
            assert_eq!(native_wrote(lease, completion, ticket.seq).unwrap(), NativeWriteOutcome::Current);
            native_colour_snapshot(target).unwrap()
        };
        let first = draw_native(1);
        assert_eq!(first, reference);
        native_colour_restore(target, &original).unwrap();

        // Actual stock Vulkan graphics draw using the reference SPIR-V in
        // the very same cached image, not a byte upload or a different image.
        let vkd = &c.device;
        let shader = |file| unsafe {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(load(file))).unwrap();
            vkd.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap()
        };
        let vs = shader("DES8917_STOCK_VERT");
        let fs = shader("DES8917_STOCK_FRAG");
        let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main")];
        let layout = unsafe { vkd.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }.unwrap();
        let formats = [vk::Format::R16G16B16A16_SFLOAT];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let viewport = [vk::Viewport { x: 0.0, y: 540.0, width: 1920.0, height: -540.0, min_depth: 0.0, max_depth: 1.0 }];
        let full = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 1920, height: 540 } };
        let scissors = [full];
        let blend = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let pipe = unsafe { vkd.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages).layout(layout).push_next(&mut rendering)
            .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
            .input_assembly_state(&vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_STRIP))
            .viewport_state(&vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissors))
            .rasterization_state(&vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0))
            .multisample_state(&vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1))
            .color_blend_state(&vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend))], None) }.unwrap()[0];
        let mut guard = native_colour_verify_guard(target).unwrap();
        let im = guard.as_mut().unwrap();
        // The normal translated attachment lookup must select this very image.
        // Native verification keeps its original token across that lookup.
        let translated_target = im.target(&surface).unwrap();
        assert_eq!(translated_target.key, target.key);
        assert_eq!(translated_target.image, target.image);
        assert_eq!(im.map[&target.key].mem.export_id(), Some(target.backing_id()));
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let view = unsafe { vkd.create_image_view(&vk::ImageViewCreateInfo::default().image(target.image).view_type(vk::ImageViewType::TYPE_2D)
            .format(formats[0]).subresource_range(range), None) }.unwrap();
        im.one_shot(|cmd| unsafe {
            let before = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
            vkd.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[before], &[], &[]);
            let attachments = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
            vkd.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&attachments));
            vkd.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            vkd.cmd_draw(cmd, 4, 1, 0, 0);
            vkd.cmd_end_rendering(cmd);
            let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ);
            vkd.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[after], &[], &[]);
        });
        native_colour_verify_complete(target, im.map[&target.key].span).unwrap();
        assert_eq!(im.map[&target.key].mem.export_id(), Some(target.backing_id()));
        assert!(dev.new_fault().is_none());
        unsafe { vkd.destroy_image_view(view, None); vkd.destroy_pipeline(pipe, None); vkd.destroy_pipeline_layout(layout, None); vkd.destroy_shader_module(vs, None); vkd.destroy_shader_module(fs, None); }
        drop(guard);
        assert_eq!(native_colour_snapshot(target).unwrap(), reference);
        // Exercise the exact export at the previous failure point, before a
        // restore can update any target bookkeeping. This lease sends no work.
        let probe = unsafe { export_draw_exact_why(target, &[], &[], None, None) }.unwrap();
        assert_eq!(probe.backing.id, target.backing_id());
        unsafe { probe.cancel() }.unwrap();
        native_colour_restore(target, &original).unwrap();
        let second = draw_native(2);
        assert_eq!(second, first);
        native_colour_restore(target, &original).unwrap();
        assert_eq!(native_colour_snapshot(target).unwrap(), original);
        assert_eq!(native_colour_layout(target).unwrap(), super::super::vk::image_export::ColourLayout::DrmModifier(0));
        eprintln!("same exact backing {}: two native draws and intervening stock Vulkan draw all {} bytes identical, original restored", target.backing_id(), reference.len());
    }

    #[test]
    #[ignore = "requires released native DMA test on gfx1151, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn exact_colour_native_write_preserves_sampled_sibling() {
        exact_colour_sibling_fixture(true);
    }

    #[test]
    #[ignore = "stock-only gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn exact_colour_sibling_preflight() {
        exact_colour_sibling_fixture(false);
    }

    fn exact_colour_sibling_fixture(submit_native: bool) {
        use backend_amd::device::Device;
        use backend_amd::pm4::Ib;
        use backend_amd::queue::{Engine, GpuBuf, ImportedBuf, ImportedSyncobj, Queue};
        use backend_amd::sync::QueueId;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::sync::Arc;

        crate::mem::reserve_guest_range().unwrap();
        prepare();
        let base = crate::mem::GUEST_BASE + 0x0100_0000;
        let mut sibling = Tsharp::decode(&[0x038b3b00, 0xc1600000, 0x00ffc0ff, 0xd1800924, 3, 0x00700000, 0, 0]);
        sibling.base = base;
        let span = guest_size(&sibling).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "exact target sibling native write test").unwrap();
        unsafe { std::slice::from_raw_parts_mut(base as *mut u32, span as usize / 4).fill(0x40000000); }
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 1280, height: 720, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let target_key = with(|im| im.surface_image(&surface)).unwrap();
        with(|im| assert_eq!(im.fill_at(base, 0.0), 1));
        let sibling_key = Images::key_of(&sibling).unwrap();
        let sibling_image = with(|im| {
            let (_, image, _) = im.view_full(&sibling, false, 0, Some(hal::ViewDim::D2Array), None).unwrap();
            im.reap(0, 0);
            image
        });
        let (selected, before) = with(|im| im.diagnostic_read(sibling_key, 0, 0, false, false)).unwrap();
        assert_eq!(selected, sibling_key);
        assert_eq!(before.len(), 1024 * 1024 * 4 * 4);
        assert!(before.chunks_exact(4).all(|word| word == 0x40000000u32.to_le_bytes()));
        let (_, target_before) = with(|im| im.diagnostic_read(target_key, 0, 0, true, false)).unwrap();
        assert!(target_before.iter().all(|&byte| byte == 0));
        let c = super::super::vk::ctx();
        assert!(c.gfx11_image_export);
        let mut drm = ash::vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut properties = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
        unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut properties) };
        assert!(drm.has_render != ash::vk::FALSE);
        let dev = Arc::new(Device::open(drm.render_minor).unwrap());
        let mut queue = Queue::new(&dev, QueueId(0), Engine::Gfx).unwrap();
        let label = GpuBuf::new(&dev, 4096, false, false).unwrap();
        label.write(0, &[0; 8]);
        let request = prepare_native_colour_target(&surface, 7_864_320).unwrap();
        assert_ne!(request.image, sibling_image);
        let sibling_state = || with(|im| {
            let image = &im.map[&sibling_key];
            assert!(!image.gpu_written && !image.overwritten);
            assert!(!im.refreshing.contains_key(&sibling_key) && !im.pending_clears.contains_key(&sibling_key));
            let region = image.source.expect("tracked sibling source");
            (region, super::super::track::settled_gen(region).expect("settled sibling generation"), im.uploads, im.reuploads)
        });
        // Complete all ordinary target bookkeeping and native device preparation
        // before settling the CPU sibling. Those steps can mark tracking dirty.
        // Take the baseline under the same guard as the final ordinary refresh.
        let (settled, before_state) = (1..=8).find_map(|frame| with(|im| {
            im.reap(usize::MAX, u64::MAX);
            im.refresh(sibling_key, &sibling, frame).unwrap();
            im.one_shot(|_| {});
            let image = &im.map[&sibling_key];
            let region = image.source?;
            let generation = super::super::track::settled_gen(region)?;
            Some((frame, (region, generation, im.uploads, im.reuploads)))
        })).expect("initial sibling upload did not settle after all target preparation");
        eprintln!("sibling tracking settled at fixture frame {settled}");
        assert_eq!(sibling_state(), before_state);
        let lease = unsafe { export_draw_exact_why(request, &[], &[], None, None) }.unwrap();
        // Only the exact calibrated single-plane non-DCC attachment can be filled with a
        // uniform 32-bit word regardless of its tiling. No guest-memory BO is imported.
        if lease.backing.modifier() != Some(0x0200000018601b04) || lease.backing.offset != 0 || lease.backing.size != 7_864_320 {
            unsafe { lease.cancel() }.unwrap();
            panic!("unexpected native target backing");
        }
        let imports = ImportedBuf::import(&dev, lease.backing.fd.as_raw_fd()).and_then(|buffer| {
            if buffer.size < lease.backing.size { return Err("native target import too small".into()); }
            let sync = ImportedSyncobj::import(&dev, lease.ready.0.as_raw_fd())?;
            Ok((buffer, sync))
        });
        let (buffer, sync) = match imports {
            Ok(imports) => imports,
            Err(error) => { unsafe { lease.cancel() }.unwrap(); panic!("{error}"); }
        };
        if submit_native {
            let mut ib = Ib::new(false);
            ib.acquire_inv();
            ib.dma_fill(buffer.va, lease.backing.size, 0x3c003c00);
            ib.release(label.va, Some(1), true, true);
            let fd = match queue.handle().export_fd() {
                Ok(fd) => unsafe { OwnedFd::from_raw_fd(fd) },
                Err(error) => { unsafe { lease.cancel() }.unwrap(); panic!("native completion export {error}"); }
            };
            let ticket = match queue.submit(&mut ib, &[(sync.handle, lease.ready.1)], buffer.bo_list()) {
                Ok(ticket) => ticket,
                Err(error) => { unsafe { lease.cancel() }.unwrap(); panic!("native submission {error:?}"); }
            };
            assert_eq!(native_wrote(lease, fd, ticket.seq).unwrap(), NativeWriteOutcome::Current);
            assert_eq!(label.read_u64(0), 1);
        } else {
            unsafe { lease.cancel() }.unwrap();
        }
        assert_eq!(sibling_state(), before_state, "native write changed sibling ownership or generation");
        assert!(dev.new_fault().is_none());
        let (selected, target_after) = with(|im| im.diagnostic_read(target_key, 0, 0, true, false)).unwrap();
        assert_eq!(selected, target_key);
        assert_eq!(target_after.len(), 1280 * 720 * 8);
        if submit_native {
            assert!(target_after.chunks_exact(2).all(|word| word == [0, 0x3c]));
        } else {
            assert_eq!(target_after, target_before);
        }
        let (selected, after) = with(|im| {
            let (_, image, _) = im.view_full(&sibling, false, settled + 1, Some(hal::ViewDim::D2Array), None).unwrap();
            assert_eq!(image, sibling_image);
            im.diagnostic_read(sibling_key, 0, 0, false, false).unwrap()
        });
        assert_eq!(selected, sibling_key);
        assert_eq!(after, before);
        assert_eq!(sibling_state(), before_state, "translated lookup uploaded the unchanged sibling again");
        assert!(!super::super::vk::image_export::active());
        assert!(!super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_UPLOAD_BATCH=1; run under GPU lock"]
    fn guarded_mrt_and_depth_only_handoffs() {
        prepare();
        let mut targets = Vec::new();
        let mut keys = Vec::new();
        for base in [0x8000_0000, 0x8100_0000] {
            let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 1280, height: 720, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
            let key = with(|im| im.surface_image(&surface)).unwrap();
            keys.push(key);
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = 71;
            tex.ty = 9;
            tex.width = 1280;
            tex.height = 720;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = 0xfac;
            targets.push((base, guest_size(&tex).unwrap()));
        }
        assert!(unsafe { export_draw_targets_why(&[], &[], &[], None, None) }.is_err());
        assert!(unsafe { export_draw_targets_why(&[targets[0], targets[0]], &[], &[], None, None) }.is_err());
        assert!(unsafe { export_draw_targets_why(&[(targets[0].0, 0)], &[], &[], None, None) }.is_err());
        let lease = unsafe { export_draw_targets_why(&targets, &[], &[], None, None) }.unwrap();
        assert_eq!(lease.colors.len(), 2);
        assert_ne!(lease.colors[0].generation, lease.colors[1].generation);
        assert_eq!(lease.colors[0].extent, [1280, 720, 1]);
        assert!(lease.depth.is_none());
        assert!(BATCHED.lock().as_ref().is_none_or(|b| b.open.is_none()));
        assert!(IMAGES.try_lock().is_none());
        unsafe { lease.cancel() }.unwrap();
        assert!(IMAGES.try_lock().is_some());
        let lease = unsafe { export_draw_targets_why(&targets, &[], &[], None, None) }.unwrap();
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        lease.native_wrote(ready, point).unwrap();
        assert!(with(|im| keys.iter().all(|key| im.map[key].gpu_written)));
        for key in &keys {
            let (_, bytes) = with(|im| im.diagnostic_read(*key, 0, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), 1280 * 720 * 8);
            assert!(bytes.iter().all(|&byte| byte == 0));
        }
        let surface = Surface { base: 0x8200_0000, format: hal::Format::D32_SFLOAT, width: 1920, height: 1080, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [Some(PlaneTiling { sw: 24, elem_log2: 2 }), None], meta: 0, cmask: false, clear: [0; 2] };
        let depth_key = with(|im| im.surface_image(&surface)).unwrap();
        let request = NativeDepthRequest { depth_base: surface.base, depth_span: 0x0100_0000, stencil_base: 0, stencil_span: 0 };
        let lease = unsafe { export_draw_targets_why(&[], &[], &[], Some(request), None) }.unwrap();
        assert!(lease.colors.is_empty());
        let depth = lease.depth.as_ref().unwrap();
        assert_eq!(depth.vk_format, ash::vk::Format::D32_SFLOAT);
        assert_eq!(depth.extent, [1920, 1080]);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        lease.native_wrote(ready, point).unwrap();
        assert!(with(|im| im.map[&depth_key].gpu_written));
        assert!(!super::super::vk::image_export::active());
        assert!(!super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run individually under GPU lock"]
    fn opaque_depth_planes_share_draw_handoff() {
        let color = prepare();
        for (i, format) in [hal::Format::D16_UNORM, hal::Format::D32_SFLOAT, hal::Format::D32_SFLOAT_S8_UINT].into_iter().enumerate() {
            let base = 0x7b00_0000 + i as u64 * 0x0200_0000;
            let stencil_base = if has_stencil(format) { base + 0x0100_0000 } else { 0 };
            let surface = Surface { base, format, width: 1920, height: 1080, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base, planes: [Some(PlaneTiling { sw: 0, elem_log2: if format == hal::Format::D16_UNORM { 1 } else { 2 } }), (stencil_base != 0).then_some(PlaneTiling { sw: 0, elem_log2: 0 })], meta: 0, cmask: false, clear: [0; 2] };
            with(|im| im.surface_image(&surface)).unwrap();
            let request = NativeDepthRequest { depth_base: base, depth_span: 0x0100_0000, stencil_base, stencil_span: if stencil_base != 0 { 0x0040_0000 } else { 0 } };
            if stencil_base != 0 {
                let alias = make_native_sample_fixture(stencil_base + crate::mem::PAGE, 169, 9, 8, 1, 9);
                let sample = prepare_native_sample(&alias, None).unwrap();
                assert!(unsafe { export_draw_with_depth(color, crate::mem::PAGE, &[sample], Some(request)) }.is_none(), "sample aliases stencil guest plane");
            }
            assert!(unsafe { export_draw_with_depth(color, 0x0800_0000, &[], Some(request)) }.is_none(), "attachment overlap");
            let lease = unsafe { export_draw_with_depth(color, crate::mem::PAGE, &[], Some(request)) }.unwrap();
            let depth = lease.depth.as_ref().unwrap();
            assert_eq!(depth.vk_format, hal::vulkan::format(format));
            assert_eq!(depth.extent, [1920, 1080]);
            assert_eq!(depth.stencil_offset.is_some(), has_stencil(format));
            if let Some(offset) = depth.stencil_offset {
                assert_eq!(offset, 15 * 9 * (64 << 10));
            }
            eprintln!("depth export {:?}: {} bytes, alignment {}, stencil offset {:?}", format, depth.backing.size, depth.backing.alignment, depth.stencil_offset);
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            if stencil_base != 0 {
                let short = NativeDepthRequest { stencil_span: 1, ..request };
                let lease = unsafe { export_draw_with_depth(color, crate::mem::PAGE, &[], Some(short)) }.unwrap();
                assert!(lease.depth.as_ref().unwrap().guest.stencil_span > 2 * crate::mem::PAGE);
                ::platform::guestmem::repaged(stencil_base + 2 * crate::mem::PAGE, crate::mem::PAGE);
                unsafe { lease.cancel() }.unwrap();
                assert!(IMAGES.lock().as_ref().unwrap().by_base.get(&base).is_none_or(|keys| keys.is_empty()));
            }
        }
    }
    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn sampled_rgba16f_colour_target_handoff() {
        let target = prepare();
        let surface = Surface { base: 0x9000_0000, format: hal::Format::R16G16B16A16_SFLOAT, width: 3840, height: 2160, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let key = with(|im| im.surface_image(&surface)).unwrap();
        with(|im| {
            let image = im.map[&key].image;
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            im.one_shot(|cmd| {
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([0.5, 0.25, 1.0, 0.0]), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
        });
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = surface.base;
        tex.format = 71;
        tex.ty = 9;
        tex.width = surface.width;
        tex.height = surface.height;
        tex.depth = 1;
        tex.sw_mode = 27;
        tex.dst_sel = 0xfac;
        let samples = [prepare_native_sample(&tex, None).unwrap(), prepare_native_sample(&tex, None).unwrap()];
        let before = with(|im| im.map[&key].write_gen);
        assert!(unsafe { export_draw(surface.base, guest_size(&tex).unwrap(), &samples) }.is_none(), "feedback must refuse");
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &samples) }.unwrap();
        assert_eq!(lease.sampled_backings.len(), 1);
        let backing = &lease.sampled_backings[0];
        assert_eq!(backing.modifier, Some(0x0200000018601b04));
        let words = &lease.sampled_views[0].descriptor;
        assert_eq!(words, &lease.sampled_views[1].descriptor);
        eprintln!("RGBA16F sampled colour modifier {:?}, size {}, alignment {}, descriptor {:02x?}", backing.modifier, backing.size, backing.alignment, words);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
        assert_eq!(with(|im| im.map[&key].write_gen), before);
        let (read_key, data) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
        assert_eq!(read_key, key);
        assert_eq!(data.len(), 3840 * 2160 * 8);
        assert!(data.chunks_exact(8).all(|pixel| pixel == [0, 0x38, 0, 0x34, 0, 0x3c, 0, 0]));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn sampled_linear_rgba16f_colour_handoff() {
        sampled_linear_colour_handoff();
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn gfx1201_sampled_linear_rgba16f_colour_handoff() {
        sampled_linear_colour_handoff();
    }

    fn sampled_linear_colour_handoff() {
        let target = prepare();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = 0x9000_0000;
        tex.format = 71;
        tex.ty = 9;
        tex.width = 1920;
        tex.height = 540;
        tex.depth = 1;
        tex.sw_mode = 0;
        tex.dst_sel = 0xfac;
        let key = Images::key_of(&tex).unwrap();
        with(|im| {
            let (image, mem, bytes) = super::super::vk::image_export::linear_rgba16f_test_image(super::super::vk::ctx()).unwrap();
            im.to_general(image, key.format);
            im.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: None, checked_frame: 0, write_gen: 3, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), mip_gens: Vec::new(), span: guest_size(&tex).unwrap(), layout: Some(tex), overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(0) });
            im.gpu_bases.insert(key.base);
            im.index_owned(key);
        });
        let view = prepare_native_sample(&tex, None).unwrap();
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &[view]) }.unwrap();
        let backing = &lease.sampled_backings[0];
        assert_eq!(backing.modifier, Some(0));
        assert_eq!(backing.size, 8_294_400);
        assert_eq!(backing.alignment, 256);
        eprintln!("linear RGBA16F sampled descriptor {:02x?}, size {}, alignment {}", lease.sampled_views[0].descriptor, backing.size, backing.alignment);
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].write_gen), 3);
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1 DS_TRACK=1; run under GPU lock"]
    fn sampled_r8_rg8_bc5_cpu_textures() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut textures = Vec::new();
        for (i, format, dim, last, mode) in [(0, 1, 16, 0, 0), (1, 14, 16, 0, 0), (2, 177, 2048, 11, 9), (3, 1, 64, 2, 9), (4, 14, 64, 2, 9), (5, 177, 32, 0, 9)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = crate::mem::GUEST_BASE + 0x0100_0000 + i * 0x0200_0000;
            tex.format = format;
            tex.ty = 9;
            tex.width = dim;
            tex.height = dim;
            tex.depth = 1;
            tex.sw_mode = mode;
            tex.max_mip = last;
            tex.last_level = last;
            tex.dst_sel = if format == 177 { 0x22c } else { 0xfac };
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native sample coverage test").unwrap();
            unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x5a, span as usize) };
            textures.push(tex);
        }
        let mut views = textures.clone();
        for tex in textures.iter().filter(|tex| tex.last_level > 0) {
            views.push(Tsharp { base_level: 1, ..*tex });
        }
        let lease = (0..6).find_map(|attempt| {
            let samples = views.iter().filter_map(|tex| prepare_native_sample(tex, None)).collect::<Vec<_>>();
            with(|im| im.one_shot(|_| {}));
            if samples.len() != views.len() {
                eprintln!("CPU sample attempt {attempt}: {} settled textures", samples.len());
                return None;
            }
            unsafe { export_draw(target, crate::mem::PAGE, &samples) }
        }).expect("all CPU texture leases");
        assert_eq!(lease.sampled_backings.len(), textures.len());
        for (tex, view) in views.iter().zip(&lease.sampled_views) {
            let backing = &lease.sampled_backings[view.backing];
            assert_eq!(backing.modifier, None);
            let addr = super::super::vk::image_export::descriptor_address(&view.descriptor).unwrap();
            assert_eq!(addr, super::super::vk::image_export::descriptor_address(&view.allocation_descriptor).unwrap());
            assert_eq!(addr % backing.alignment, 0);
            let mode = |bytes: &[u8]| (u32::from_le_bytes(bytes[12..16].try_into().unwrap()) >> 20) & 31;
            assert_eq!(mode(&view.descriptor), mode(&view.allocation_descriptor));
            eprintln!("sample format {} {}x{} last {} descriptor {:02x?}, size {}", tex.format, tex.width, tex.height, tex.last_level, view.descriptor, lease.sampled_backings[view.backing].size);
        }
        unsafe { lease.cancel() }.unwrap();
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn sampled_rg8_gpu_storage_outputs() {
        sampled_rg8_storage_outputs_for(&[(160, 90), (2560, 1440)]);
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn gfx1201_sampled_rg8_gpu_storage_output() {
        sampled_rg8_storage_outputs_for(&[(160, 90)]);
    }

    fn sampled_rg8_storage_outputs_for(sizes: &[(u32, u32)]) {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        for (i, &(width, height)) in sizes.iter().enumerate() {
            let base = crate::mem::GUEST_BASE + 0x0040_0000 + i as u64 * 0x0200_0000;
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = 14;
            tex.ty = 9;
            tex.width = width;
            tex.height = height;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = 0xfac;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native RG8 storage output test").unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
            let key = Images::key_of(&tex).unwrap();
            let generation = with(|im| {
                let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([1.0, 0.0, 0.0, 0.0]), &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
                im.map[&key].write_gen
            });
            let sample = prepare_native_sample(&tex, None).unwrap();
            assert!(sample.source.is_none());
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
            assert_eq!(lease.sampled_backings[0].modifier, None);
            eprintln!("sample RG8 storage output {width}x{height} descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, lease.sampled_backings[0].size);
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            assert_eq!(with(|im| im.map[&key].write_gen), generation);
            let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), width as usize * height as usize * 2);
            assert!(bytes.chunks_exact(2).all(|pixel| pixel == [255, 0]));
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn overlapping_storage_sample_ownership() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let base = crate::mem::GUEST_BASE + 0x0100_0000;
        let mut array = Tsharp::decode(&[0x038c4f00, 0x44700000, 0x001dc035, 0xd1b00fac, 0x47, 0x00700000, 0, 0]);
        array.base = base;
        let mut sample_tex = Tsharp::decode(&[0x038d0d00, 0xc0e00000, 0x00164027, 0x91b0022c, 0, 0x00700000, 0, 0]);
        sample_tex.base = base + 0xbe0000;
        let span = guest_size(&array).unwrap().next_multiple_of(crate::mem::PAGE);
        assert_eq!(span, 0x1200000);
        assert_eq!(guest_size(&sample_tex).unwrap().next_multiple_of(crate::mem::PAGE), 0x10000);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "overlapping storage sample test").unwrap();
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
        let array_key = Images::key_of(&array).unwrap();
        let sample_key = Images::key_of(&sample_tex).unwrap();
        let write_storage = |tex: &Tsharp, dim: hal::ViewDim, layers: u32, color: [f32; 4]| {
            with(|im| {
                let (_, image, _) = im.view_full(tex, true, 0, Some(dim), None).unwrap();
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float(color), &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                let img = &im.map[&Images::key_of(tex).unwrap()];
                assert!(img.gpu_written && img.source.is_none());
                assert_eq!(img.mip_gens, [img.write_gen]);
                img.write_gen
            })
        };
        let first = write_storage(&array, hal::ViewDim::D2Array, 72, [0.0, 1.0, 0.0, 0.0]);
        let second = write_storage(&sample_tex, hal::ViewDim::D2, 1, [1.0, 0.0, 0.0, 0.0]);
        assert!(second > first);
        with(|im| {
            assert_ne!(im.map[&array_key].image, im.map[&sample_key].image);
            assert!(im.map[&array_key].gpu_written && !im.map[&array_key].overwritten);
            assert_eq!(im.map[&array_key].span, span);
        });
        let sample = prepare_native_sample(&sample_tex, None).unwrap();
        let lease = unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.unwrap();
        assert_eq!(lease.sampled_backings.len(), 1);
        assert_eq!(lease.sampled_backings[0].id, sample.id);
        unsafe { lease.cancel() }.unwrap();
        with(|im| { merge_clear(&mut im.pending_clears, array_key, 0x1234, Some(0), 0); });
        assert_eq!(unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.err(), Some("sample overlaps another GPU owned image"));
        with(|im| { im.pending_clears.remove(&array_key); });
        let third = write_storage(&array, hal::ViewDim::D2Array, 72, [0.0, 0.0, 1.0, 0.0]);
        assert!(third > second);
        let sample = prepare_native_sample(&sample_tex, None).unwrap();
        assert_eq!(unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.err(), Some("sample overlaps another GPU owned image"));
        let (_, bytes) = with(|im| im.diagnostic_read(sample_key, 0, 0, true, false)).unwrap();
        assert_eq!(bytes.len(), 160 * 90 * 2);
        assert!(bytes.chunks_exact(2).all(|pixel| pixel == [255, 0]));
        let fourth = write_storage(&sample_tex, hal::ViewDim::D2, 1, [1.0, 0.0, 0.0, 0.0]);
        assert!(fourth > third);
        let sample = prepare_native_sample(&sample_tex, None).unwrap();
        let lease = unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.unwrap();
        unsafe { lease.cancel() }.unwrap();
        // The adjacent captured RG8 producer also overlaps the array, but not the first RG8 image.
        let second_tex = Tsharp { base: sample_tex.base + 0x10000, ..sample_tex };
        assert!(write_storage(&second_tex, hal::ViewDim::D2, 1, [1.0, 0.0, 0.0, 0.0]) > fourth);
        let adjacent = prepare_native_sample(&second_tex, None).unwrap();
        let lease = unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&adjacent)) }.unwrap();
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.fill_at(second_tex.base, 0.25)), 1);
        assert_eq!(unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&adjacent)) }.err(), Some("sample overlaps another GPU owned image"));
        let lease = unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.unwrap();
        unsafe { lease.cancel() }.unwrap();
        // A prior attachment bind is a sticky exclusion even without a cached attachment view.
        with(|im| {
            let surface = Surface { base, format: array_key.format, width: array_key.width, height: array_key.height, layers: array_key.layers, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
            assert_eq!(im.surface_image(&surface).unwrap(), array_key);
            assert!(im.map[&array_key].unsequenced_write);
        });
        let sample = prepare_native_sample(&sample_tex, None).unwrap();
        assert_eq!(unsafe { export_draw_why(target, crate::mem::PAGE, std::slice::from_ref(&sample)) }.err(), Some("sample overlaps another GPU owned image"));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn sampled_title_720_storage_outputs() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        for (i, (format, texture_first)) in [(36, true), (36, false), (20, true), (20, false)].into_iter().enumerate() {
            let base = crate::mem::GUEST_BASE + 0x0040_0000 + i as u64 * 0x0100_0000;
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = format;
            tex.ty = 9;
            tex.width = 1280;
            tex.height = 720;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = if format == 20 { 0x204 } else { 0x3ac };
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native title 720p storage output test").unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
            let key = Images::key_of(&tex).unwrap();
            let generation = with(|im| {
                let first = texture_first.then(|| im.view_full(&tex, false, 0, Some(hal::ViewDim::D2), None).unwrap().1);
                let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
                if let Some(first) = first { assert_eq!(image, first, "storage lookup must keep the texture backing"); }
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    let clear = if format == 20 { hal::ClearColor::Uint([0x9876_5432, 0, 0, 0]) } else { hal::ClearColor::Float([1.0, 1.0, 1.0, 1.0]) };
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, clear, &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
                im.map[&key].write_gen
            });
            let sample = prepare_native_sample(&tex, None).unwrap();
            with(|im| {
                let raw = super::super::vk::image_export::sampled_descriptor(super::super::vk::ctx(), sample.view).unwrap();
                eprintln!("720p storage format {format} preview descriptor {:02x?}, allocation bytes {}", raw, im.map[&key].mem.bytes());
            });
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
            assert_eq!(lease.sampled_backings[0].modifier, None);
            eprintln!("720p storage format {format} view {:02x?} allocation {:02x?} size {}", lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor, lease.sampled_backings[0].size);
            unsafe { lease.cancel() }.unwrap();
            assert_eq!(with(|im| im.map[&key].write_gen), generation);
            let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
            let expected = if format == 20 { 0x9876_5432u32 } else { 0x3c0 | (0x3c0 << 11) | (0x1e0 << 22) };
            assert_eq!(bytes.len(), 1280 * 720 * 4);
            assert!(bytes.chunks_exact(4).all(|pixel| pixel == expected.to_le_bytes()));
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn sampled_r32uint_gpu_storage_outputs() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        for (base, width, height) in [(crate::mem::GUEST_BASE + 0x0040_0000, 160, 90), (crate::mem::GUEST_BASE + 0x0200_0000, 160, 90)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = 20;
            tex.ty = 9;
            tex.width = width;
            tex.height = height;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = 0x204;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native R32_UINT storage output test").unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
            let key = Images::key_of(&tex).unwrap();
            let generation = with(|im| {
                if base == crate::mem::GUEST_BASE + 0x0040_0000 {
                    im.view_full(&tex, false, 0, Some(hal::ViewDim::D2), None).unwrap();
                    im.reap(0, 0);
                }
                let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Uint([0x9876_5432, 0, 0, 0]), &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
                im.map[&key].write_gen
            });
            let sample = prepare_native_sample(&tex, None).unwrap();
            assert!(sample.source.is_none());
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
            assert_eq!(lease.sampled_backings[0].modifier, None);
            eprintln!("sample R32_UINT storage output {width}x{height} descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, lease.sampled_backings[0].size);
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            assert_eq!(with(|im| im.map[&key].write_gen), generation);
            let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), width as usize * height as usize * 4);
            assert!(bytes.chunks_exact(4).all(|pixel| pixel == 0x9876_5432u32.to_le_bytes()));
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1, DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn sampled_title_rg8_uint_unorm_alias() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = crate::mem::GUEST_BASE + 0x0040_0000;
        tex.format = 18;
        tex.ty = 9;
        tex.width = 1920;
        tex.height = 1080;
        tex.depth = 1;
        tex.sw_mode = 5;
        tex.dst_sel = 0x22c;
        let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native RG8 alias test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0, span as usize) };
        let key = Images::key_of(&tex).unwrap();
        let generation = with(|im| {
            let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            im.one_shot(|cmd| {
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Uint([128, 64, 0, 0]), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
            im.map[&key].write_gen
        });
        assert!(prepare_native_sample(&tex, None).is_none(), "direct uint sample is not the normalized alias");
        tex.format = 14;
        let sample = prepare_native_sample(&tex, None).unwrap();
        assert_eq!(sample.key, key);
        assert_eq!(sample.view_key.0, hal::Format::R8G8_UNORM);
        with(|im| {
            let raw = super::super::vk::image_export::sampled_descriptor(super::super::vk::ctx(), sample.view).unwrap();
            eprintln!("RG8 alias preview {:02x?}, allocation bytes {}", raw, im.map[&key].mem.bytes());
        });
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
        assert_eq!(lease.sampled_backings[0].size, 4_718_592);
        eprintln!("title RG8 alias view {:02x?}, allocation {:02x?}", lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor);
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].write_gen), generation);
        let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
        assert_eq!(bytes.len(), 1920 * 1080 * 2);
        assert!(bytes.chunks_exact(2).all(|p| p == [128, 64]));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1, DS_GPU_DETILE=0; run under GPU lock"]
    fn sampled_title_r8_uint_unorm_alias() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = crate::mem::GUEST_BASE + 0x0040_0000;
        tex.format = 5;
        tex.ty = 9;
        tex.width = 3840;
        tex.height = 2160;
        tex.depth = 1;
        tex.sw_mode = 5;
        tex.dst_sel = 0x204;
        let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native R8 alias test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0, span as usize) };
        let key = Images::key_of(&tex).unwrap();
        let generation = with(|im| {
            let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            im.one_shot(|cmd| {
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Uint([128, 0, 0, 0]), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
            im.map[&key].write_gen
        });
        assert!(prepare_native_sample(&tex, None).is_none(), "direct uint sample is not the normalized alias");
        tex.format = 1;
        let sample = prepare_native_sample(&tex, None).unwrap();
        assert_eq!(sample.key, key);
        assert_eq!(sample.view_key.0, hal::Format::R8_UNORM);
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
        assert_eq!(lease.sampled_backings[0].size, 8_847_360);
        eprintln!("title R8 alias view {:02x?}, allocation {:02x?}", lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor);
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].write_gen), generation);
        let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
        assert_eq!(bytes.len(), 3840 * 2160);
        assert!(bytes.iter().all(|&b| b == 128));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1, DS_TRACK=1; run under GPU lock"]
    fn sampled_title_rgba8_cpu_views() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut textures = Vec::new();
        for (i, format, width, height) in [(0, 56, 4, 4), (1, 130, 128, 128), (2, 130, 3840, 2160)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = crate::mem::GUEST_BASE + 0x0100_0000 + i * 0x0400_0000;
            tex.format = format;
            tex.ty = 9;
            tex.width = width;
            tex.height = height;
            tex.depth = 1;
            tex.sw_mode = 0;
            tex.dst_sel = 0xfac;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native title RGBA8 sampled test").unwrap();
            unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x80, span as usize) };
            textures.push(tex);
        }
        let lease = (0..8).find_map(|_| {
            // Resolve every texture on each attempt so their initial tracked uploads
            // settle together, even while an earlier texture is still unavailable.
            let samples: Vec<_> = textures.iter().filter_map(|tex| prepare_native_sample(tex, None)).collect();
            with(|im| im.one_shot(|_| {}));
            if samples.len() != textures.len() { return None; }
            unsafe { export_draw(target, crate::mem::PAGE, &samples) }
        }).expect("three title RGBA8 views");
        assert_eq!(lease.sampled_backings.len(), 3);
        for (i, view) in lease.sampled_views.iter().enumerate() {
            let backing = &lease.sampled_backings[view.backing];
            assert_eq!(backing.size, [4096, 65536, 33_423_360][i]);
            eprintln!("title RGBA8 sample {i} descriptor {:02x?} size {}", view.descriptor, backing.size);
        }
        unsafe { lease.cancel() }.unwrap();
    }

    #[test]
    fn title_rgba8_mip_host_descriptor() {
        let mut words = [0x01002000, 0xc2aa0080, 0x00ffc0ff, 0x91ba0fac, 0, 0x00400000, 0, 0];
        assert!(title_rgba8_mip_words(&words));
        words[1] = 0xc2aa0001;
        assert!(title_rgba8_mip_words(&words));
        words[3] = 0x91b90fac;
        assert!(!title_rgba8_mip_words(&words));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1, DS_TRACK=1; run under GPU lock"]
    fn sampled_title_rgba8_mip_chain() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0x030f1000, 0xc3800000, 0x80ffc0ff, 0x909a0fac, 0, 0x000000a0, 0, 0]);
        tex.base = crate::mem::GUEST_BASE + 0x0100_0000;
        assert_eq!((tex.width, tex.height, tex.last_level, tex.max_mip), (1024, 1024, 10, 10));
        let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native title RGBA8 mip test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x80, span as usize) };
        let lease = (0..8).find_map(|_| {
            let sample = prepare_native_sample(&tex, None);
            with(|im| im.one_shot(|_| {}));
            unsafe { export_draw(target, crate::mem::PAGE, &[sample?]) }
        }).expect("RGBA8 full mip chain");
        let backing = &lease.sampled_backings[0];
        assert!(backing.modifier.is_none());
        eprintln!("title RGBA8 mip chain descriptor {:02x?}, allocation {:02x?}, size {} align {}", lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor, backing.size, backing.alignment);
        unsafe { lease.cancel() }.unwrap();
        let key = Images::key_of(&tex).unwrap();
        for mip in 0..=10 {
            let (_, bytes) = with(|im| im.diagnostic_read(key, mip, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), (1024usize >> mip).pow(2) * 4);
            assert!(bytes.iter().all(|&byte| byte == 0x80), "mip {mip}");
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn sampled_rgba16f_gpu_storage_outputs() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        for (base, width, height) in [(crate::mem::GUEST_BASE + 0x0040_0000, 1280, 720), (crate::mem::GUEST_BASE + 0x0200_0000, 2560, 1440)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = 71;
            tex.ty = 9;
            tex.width = width;
            tex.height = height;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = 0xfac;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native RGBA16F storage output test").unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
            let key = Images::key_of(&tex).unwrap();
            let generation = with(|im| {
                if width == 1280 {
                    im.view_full(&tex, false, 0, Some(hal::ViewDim::D2), None).unwrap();
                    im.reap(0, 0);
                }
                let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([1.0, 0.0, 0.0, 0.0]), &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
                im.map[&key].write_gen
            });
            let sample = prepare_native_sample(&tex, None).unwrap();
            assert!(sample.source.is_none());
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
            assert_eq!(lease.sampled_backings[0].modifier, None);
            eprintln!("sample RGBA16F storage output {width}x{height} descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, lease.sampled_backings[0].size);
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            assert_eq!(with(|im| im.map[&key].write_gen), generation);
            let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), width as usize * height as usize * 8);
            assert!(bytes.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 0, 0, 0, 0, 0]));
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn storage_origin_rgba16f_colour_backing() {
        crate::mem::reserve_guest_range().unwrap();
        prepare();
        let base = crate::mem::GUEST_BASE + 0x0100_0000;
        let mut t = Tsharp::decode(&[0x038b3b00, 0xc4700000, 0x00b3c13f, 0x91b00fac, 0, 0x00700000, 0, 0]);
        t.base = base;
        let span = guest_size(&t).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "storage origin colour test").unwrap();
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
        let key = Images::key_of(&t).unwrap();
        let image = with(|im| {
            im.view_full(&t, false, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            let (_, image, _) = im.view_full(&t, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            assert_eq!(im.map[&key].mem.export_handle(), ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            im.one_shot(|cmd| {
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([1.0, 0.0, 0.0, 0.0]), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
            image
        });
        let surface = Surface { base, format: key.format, width: key.width, height: key.height, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        assert_eq!(with(|im| im.target(&surface)).unwrap().image, image);
        let lease = unsafe { export_draw_why(base, span, &[]) }.unwrap();
        assert_eq!(lease.backing.colour_layout, super::super::vk::image_export::ColourLayout::Optimal { attrib3: 0x0106c000 });
        assert_eq!(lease.backing.modifier(), None);
        assert_eq!(lease.backing.colour_attrib3(), Some(0x0106c000));
        assert_eq!(lease.backing.size, 7_864_320);
        assert_eq!((lease.backing.offset, lease.backing.row_pitch, lease.backing.array_pitch), (0, 0, 0));
        unsafe { lease.cancel() }.unwrap();
        let (selected, raw) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
        assert_eq!(selected, key);
        assert_eq!(raw.len(), 1280 * 720 * 8);
        assert!(raw.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 0, 0, 0, 0, 0]));
        let dcc = Surface { meta: base + span, ..surface };
        with(|im| im.target(&dcc)).unwrap();
        assert_eq!(unsafe { export_draw_why(base, span, &[]) }.err(), Some("target optimal ownership or class"));
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn sampled_title_rgba16f_four_mip_storage() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut t = Tsharp::decode(&[0x0394dc00, 0xc4700000, 0x00b3c13f, 0x91b30fac, 0, 0x00700030, 0xb07b0000, 0x0003ac3c]);
        t.base = crate::mem::GUEST_BASE + 0x0100_0000;
        let span = guest_size(&t).unwrap().next_multiple_of(crate::mem::PAGE);
        let meta = t.base + 0x0400_0000;
        t.raw[6] = (t.raw[6] & 0x00ff_ffff) | (((meta >> 8) as u32 & 255) << 24);
        t.raw[7] = (meta >> 16) as u32;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(t.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "RGBA16F four-mip data").unwrap();
        crate::mem::MEM.lock().map(meta, 0x20000, crate::mem::VmaKind::Internal, prot, 0, 0, "RGBA16F four-mip metadata").unwrap();
        unsafe { std::ptr::write_bytes(t.base as *mut u8, 0x34, span as usize); }
        let key = Images::key_of(&t).unwrap();
        with(|im| {
            let (_, first, _) = im.view_full(&t, false, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            let (_, image, _) = im.view_full(&t, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            assert_eq!(first, image);
            im.reap(0, 0);
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            im.one_shot(|cmd| {
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([1.0, 0.0, 0.0, 0.0]), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
            assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
            assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
        });
        let sample = prepare_native_sample(&t, None).unwrap();
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
        let backing = &lease.sampled_backings[0];
        assert!(backing.modifier.is_none());
        eprintln!("RGBA16F four-mip descriptor {:02x?}, allocation {:02x?}, size {} align {}", lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor, backing.size, backing.alignment);
        unsafe { lease.cancel() }.unwrap();
        if let Some(partial) = prepare_native_sample(&Tsharp { base_level: 1, ..t }, None) {
            assert!(unsafe { export_draw(target, crate::mem::PAGE, &[partial]) }.is_none());
        }
        for mip in 0..4 {
            let (_, raw) = with(|im| im.diagnostic_read(key, mip, 0, false, false)).unwrap();
            assert_eq!(raw.len(), (1280usize >> mip) * (720usize >> mip) * 8);
            if mip == 0 {
                assert!(raw.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 0, 0, 0, 0, 0]));
            } else {
                assert!(raw.iter().all(|&byte| byte == 0x34), "untouched mip {mip}");
            }
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn sampled_rgba16f_halfwidth_gpu_storage_outputs() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        for (base, width, height) in [(crate::mem::GUEST_BASE + 0x0040_0000, 1280, 1440), (crate::mem::GUEST_BASE + 0x0200_0000, 1280, 1440)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = 71;
            tex.ty = 9;
            tex.width = width;
            tex.height = height;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = 0xfac;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native RGBA16F storage output test").unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
            let key = Images::key_of(&tex).unwrap();
            let generation = with(|im| {
                if base == crate::mem::GUEST_BASE + 0x0040_0000 {
                    im.view_full(&tex, false, 0, Some(hal::ViewDim::D2), None).unwrap();
                    im.reap(0, 0);
                }
                let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([1.0, 0.0, 0.0, 0.0]), &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
                im.map[&key].write_gen
            });
            let sample = prepare_native_sample(&tex, None).unwrap();
            assert!(sample.source.is_none());
            with(|im| {
                let raw = super::super::vk::image_export::sampled_descriptor(super::super::vk::ctx(), sample.view).unwrap();
                eprintln!("RGBA16F halfwidth preview {:02x?} allocation bytes {}", raw, im.map[&key].mem.bytes());
            });
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
            assert_eq!(lease.sampled_backings[0].modifier, None);
            eprintln!("sample RGBA16F storage output {width}x{height} descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, lease.sampled_backings[0].size);
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            assert_eq!(with(|im| im.map[&key].write_gen), generation);
            let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), width as usize * height as usize * 8);
            assert!(bytes.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 0, 0, 0, 0, 0]));
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn title_sample_preference_preserves_attachment_first() {
        let _ = prepare();
        for (base, format, width, height) in [
            (0x9000_0000, hal::Format::R16G16B16A16_SFLOAT, 1280, 720),
            (0x9400_0000, hal::Format::R16G16B16A16_SFLOAT, 2560, 1440),
            (0x9800_0000, hal::Format::R8G8B8A8_SRGB, 2048, 2048),
        ] {
            let surface = Surface { base, format, width, height, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
            let key = with(|im| im.surface_image(&surface)).unwrap();
            assert_eq!(with(|im| im.map[&key].mem.export_handle()), ash::vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let lease = unsafe { export(base) }.expect("attachment-first colour backing");
            eprintln!("attachment-first {format:?} {width}x{height} layout {:?}", lease.backing.colour_layout);
            unsafe { lease.cancel() }.unwrap();
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1 DS_TRACK=1; run under GPU lock"]
    fn sampled_title_srgb_array_views() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = crate::mem::GUEST_BASE + 0x0100_0000;
        tex.format = 130;
        tex.ty = 13;
        tex.width = 2048;
        tex.height = 2048;
        tex.depth = 1;
        tex.sw_mode = 9;
        tex.max_mip = 11;
        tex.last_level = 11;
        tex.dst_sel = 0xfac;
        let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native title sRGB array test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x80, span as usize) };
        let lease = (0..6).find_map(|_| {
            let samples = [0, 3, 11].into_iter().map(|base_level| prepare_native_sample(&Tsharp { base_level, ..tex }, Some(hal::ViewDim::D2Array))).collect::<Option<Vec<_>>>();
            with(|im| im.one_shot(|_| {}));
            unsafe { export_draw(target, crate::mem::PAGE, &samples?) }
        }).expect("sRGB array native sampled views");
        assert_eq!(lease.sampled_backings.len(), 1);
        for (i, view) in lease.sampled_views.iter().enumerate() {
            eprintln!("title sRGB array mip {} descriptor {:02x?}, allocation descriptor {:02x?}, size {}", [0, 3, 11][i], view.descriptor, view.allocation_descriptor, lease.sampled_backings[0].size);
        }
        unsafe { lease.cancel() }.unwrap();
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_SECTIONS=1 DS_IMAGE_EXPORT=1 DS_TRACK=1; run under GPU lock"]
    fn sampled_title_srgb_five_layer_array() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = crate::mem::GUEST_BASE + 0x0100_0000;
        tex.format = 130;
        tex.ty = 13;
        tex.width = 4096;
        tex.height = 4096;
        tex.depth = 5;
        tex.sw_mode = 27;
        tex.dst_sel = 0xfac;
        let span = guest_size(&tex).unwrap();
        assert_eq!(span, 335_544_320);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native title five-layer sRGB array").unwrap();
        for layer in 0..5 {
            unsafe { std::ptr::write_bytes((tex.base + layer * (span / 5)) as *mut u8, 0x20 + layer as u8, (span / 5) as usize) };
        }
        let lease = (0..8).find_map(|_| {
            let sample = prepare_native_sample(&tex, Some(hal::ViewDim::D2Array));
            with(|im| im.one_shot(|_| {}));
            unsafe { export_draw(target, crate::mem::PAGE, &[sample?]) }
        }).expect("five-layer sRGB array lease");
        assert_eq!(lease.sampled_backings[0].size, span);
        assert_eq!(lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor);
        eprintln!("title five-layer sRGB descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, span);
        unsafe { lease.cancel() }.unwrap();
        let subset = Tsharp { base_array: 2, ..tex };
        let sample = prepare_native_sample(&subset, Some(hal::ViewDim::D2Array)).expect("valid three-layer subset view");
        assert_eq!((sample.view_key.4, sample.view_key.5), (2, 3));
        assert!(unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.is_none());
        let sample = prepare_native_sample(&tex, Some(hal::ViewDim::D2Array)).expect("complete view still valid");
        let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.expect("complete lease after subset refusal");
        unsafe { lease.cancel() }.unwrap();
        let key = Images::key_of(&tex).unwrap();
        let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 2, true, false)).unwrap();
        assert_eq!(bytes.len(), (span / 5) as usize);
        assert!(bytes.iter().all(|&b| b == 0x22));
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU, DS_SECTIONS=1 DS_IMAGE_EXPORT=1 DS_TRACK=1; run under GPU lock"]
    fn gfx1201_sampled_rgba16f_gpu_storage_outputs() {
        let cases = [(1280, 720, true), (1280, 720, false), (2560, 1440, true), (2560, 1440, false)];
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        for (i, (width, height, texture_first)) in cases.into_iter().enumerate() {
            let base = crate::mem::GUEST_BASE + 0x0040_0000 + i as u64 * 0x0400_0000;
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = base;
            tex.format = 71;
            tex.ty = 9;
            tex.width = width;
            tex.height = height;
            tex.depth = 1;
            tex.sw_mode = 27;
            tex.dst_sel = 0xfac;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native gfx1201 RGBA16F storage output test").unwrap();
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, span as usize) };
            let key = Images::key_of(&tex).unwrap();
            let generation = with(|im| {
                let first = texture_first.then(|| im.view_full(&tex, false, 0, Some(hal::ViewDim::D2), None).unwrap().1);
                let (_, image, _) = im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
                if let Some(first) = first { assert_eq!(image, first, "storage lookup must retain the texture backing"); }
                im.reap(0, 0);
                let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
                im.one_shot(|cmd| {
                    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                    hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float([1.0, 0.0, 0.0, 0.0]), &[range]);
                    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
                });
                assert!(im.map[&key].gpu_written && im.map[&key].source.is_none());
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
                im.map[&key].write_gen
            });
            let sample = prepare_native_sample(&tex, None).unwrap();
            assert!(sample.source.is_none());
            let lease = unsafe { export_draw(target, crate::mem::PAGE, &[sample]) }.unwrap();
            let backing = &lease.sampled_backings[0];
            assert_eq!(backing.modifier, None);
            assert!(backing.alignment >= 65536);
            let (extent, size) = if width == 1280 { (0x00b3c13f, 7_864_320) } else { (0x0167c27f, 30_146_560) };
            assert_eq!(backing.size, size);
            let raw = &lease.sampled_views[0].descriptor;
            let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(raw[i*4..i*4+4].try_into().unwrap()));
            assert_eq!(words[1] & !0xff, 0xc0720000);
            assert_eq!(words[2..], [extent, 0x90300fac, 0, 0x00400000, 0x00248000, 0]);
            eprintln!("sample gfx1201 RGBA16F storage output {width}x{height} descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, lease.sampled_backings[0].size);
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            assert_eq!(with(|im| im.map[&key].write_gen), generation);
            let (_, bytes) = with(|im| im.diagnostic_read(key, 0, 0, true, false)).unwrap();
            assert_eq!(bytes.len(), width as usize * height as usize * 8);
            assert!(bytes.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 0, 0, 0, 0, 0]));
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn captured_d32s8_depth_sample_handoff() {
        captured_depth_sample_handoff(24);
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU and DS_IMAGE_EXPORT=1 DS_TRACK=1; run under GPU lock"]
    fn gfx1201_r8_rg8_cpu_sampled_views() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut textures = Vec::new();
        for (i, format) in [(0, 1), (1, 14)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = crate::mem::GUEST_BASE + 0x0100_0000 + i * 0x0200_0000;
            tex.format = format;
            tex.ty = 9;
            tex.width = 8;
            tex.height = 8;
            tex.depth = 1;
            tex.sw_mode = 9;
            tex.max_mip = 2;
            tex.last_level = 2;
            tex.dst_sel = 0xfac;
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "gfx1201 R8 RG8 sample test").unwrap();
            unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x80, span as usize) };
            textures.push(tex);
        }
        let lease = (0..6).find_map(|_| {
            let mut samples = Vec::new();
            for tex in &textures {
                for base_level in 0..3 {
                    if let Some(view) = prepare_native_sample(&Tsharp { base_level, ..*tex }, None) { samples.push(view); }
                }
            }
            with(|im| im.one_shot(|_| {}));
            if samples.len() != 6 { return None; }
            unsafe { export_draw(target, crate::mem::PAGE, &samples) }
        }).expect("gfx1201 R8/RG8 sample views");
        assert_eq!(lease.sampled_backings.len(), 2);
        for (i, view) in lease.sampled_views.iter().enumerate() {
            let words: [u32; 8] = std::array::from_fn(|j| u32::from_le_bytes(view.descriptor[j*4..j*4+4].try_into().unwrap()));
            assert_eq!((words[1] >> 17) & 255, [1, 14][i / 3]);
            assert_eq!((words[3] >> 20) & 31, 1);
            assert_eq!(words[6], 0x00248000);
            eprintln!("gfx1201 title texture format {} mip {} descriptor {:08x?}, size {}", [1, 14][i / 3], i % 3, words, lease.sampled_backings[view.backing].size);
        }
        unsafe { lease.cancel() }.unwrap();
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU and DS_IMAGE_EXPORT=1 DS_TRACK=1; run under GPU lock"]
    fn gfx1201_bc3_bc5_sampled_mip_views() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut textures = Vec::new();
        for (i, format, dim, last) in [(0, 173, 8, 2), (1, 174, 8, 2), (2, 177, 8, 2), (3, 177, 2048, 11)] {
            let mut tex = Tsharp::decode(&[0; 8]);
            tex.base = crate::mem::GUEST_BASE + 0x0100_0000 + i * 0x0200_0000;
            tex.format = format;
            tex.ty = 9;
            tex.width = dim;
            tex.height = dim;
            tex.depth = 1;
            tex.sw_mode = 9;
            tex.max_mip = last;
            tex.last_level = last;
            tex.dst_sel = if format == 177 { 0x22c } else { 0xfac };
            let span = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
            let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
            crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "gfx1201 BC3 BC5 sample test").unwrap();
            unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x40, span as usize) };
            textures.push(tex);
        }
        let lease = (0..6).find_map(|_| {
            let mut samples = Vec::new();
            for tex in &textures {
                if let Some(view) = prepare_native_sample(tex, None) { samples.push(view); }
                if let Some(view) = prepare_native_sample(&Tsharp { base_level: 1, ..*tex }, None) { samples.push(view); }
            }
            with(|im| im.one_shot(|_| {}));
            if samples.len() != 8 { return None; }
            unsafe { export_draw(target, crate::mem::PAGE, &samples) }
        }).expect("gfx1201 BC3/BC5 sample views");
        assert_eq!(lease.sampled_backings.len(), 4);
        for (i, view) in lease.sampled_views.iter().enumerate() {
            let backing = &lease.sampled_backings[view.backing];
            let words: [u32; 8] = std::array::from_fn(|j| u32::from_le_bytes(view.descriptor[j*4..j*4+4].try_into().unwrap()));
            let base: [u32; 8] = std::array::from_fn(|j| u32::from_le_bytes(view.allocation_descriptor[j*4..j*4+4].try_into().unwrap()));
            let addr = |w: [u32; 8]| ((u64::from(w[1] & 255) << 32) | u64::from(w[0])) << 8;
            assert_eq!(addr(words), addr(base));
            assert_eq!(addr(words) % backing.alignment, 0);
            assert_eq!((words[1] >> 17) & 255, [113, 114, 117, 117][i / 2]);
            let mode = (words[3] >> 20) & 31;
            assert_eq!(mode, (base[3] >> 20) & 31);
            // Native stock proof for the small BC35 mip fixtures is SW1.
            // The large captured producer may select a different optimal mode.
            if i < 6 { assert_eq!(mode, 1); }
            assert_eq!(words[3] >> 28, 9);
            assert_ne!(words[6] & (1 << 21), 0);
            assert_eq!(words[6] & ((1 << 20) | (3 << 22) | (255 << 24)), 0);
            assert_eq!(words[7], 0);
            eprintln!("gfx1201 BC format {} view {} descriptor {:08x?}, size {}", [113, 114, 117, 117][i / 2], i % 2, words, backing.size);
        }
        unsafe { lease.cancel() }.unwrap();
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn gfx1201_captured_d32s8_depth_sample_handoff() {
        captured_depth_sample_handoff(3);
    }

    fn captured_depth_sample_handoff(expected_mode: u32) {
        let color = prepare();
        let base = 0x8000_0000;
        let stencil_base = 0x8400_0000;
        let surface = Surface { base, format: hal::Format::D32_SFLOAT_S8_UINT, width: 2560, height: 1440, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base, planes: [Some(PlaneTiling { sw: 24, elem_log2: 2 }), Some(PlaneTiling { sw: 24, elem_log2: 0 })], meta: 0, cmask: false, clear: [0; 2] };
        let key = with(|im| im.surface_image(&surface)).unwrap();
        let mut tex = Tsharp::decode(&[0x0384e800, 0xc1600000, 0x0167c27f, 0x91800924, 0, 0x00700000, 0, 0]);
        tex.base = base;
        assert_eq!(tex.format, 22);
        assert_eq!([tex.width, tex.height], [surface.width, surface.height]);
        let views = [prepare_native_sample(&tex, None).unwrap(), prepare_native_sample(&tex, Some(hal::ViewDim::D2)).unwrap()];
        let depth = views[0].depth_planes().unwrap();
        assert_eq!(depth.depth_base, base);
        assert_eq!(depth.stencil_base, stencil_base);
        assert!(depth.depth_span > crate::mem::PAGE && depth.stencil_span > crate::mem::PAGE);
        assert!(unsafe { export_draw_with_depth(color, crate::mem::PAGE, &views, Some(depth)) }.is_none());
        let write_gen = with(|im| im.map[&key].write_gen);
        let lease = unsafe { export_draw(color, crate::mem::PAGE, &views) }.unwrap();
        assert_eq!(lease.sampled_backings.len(), 1);
        assert_eq!(lease.sampled_views.len(), 2);
        assert_eq!(lease.sampled_views[0].descriptor, lease.sampled_views[1].descriptor);
        assert_eq!(lease.sampled_backings[0].size, 19_660_800);
        for sample in &lease.sampled_views {
            assert_eq!(depth_sample_descriptor_address(super::super::vk::ctx(), &sample.descriptor), depth_sample_descriptor_address(super::super::vk::ctx(), &sample.allocation_descriptor));
            let word = u32::from_le_bytes(sample.descriptor[12..16].try_into().unwrap());
            assert_eq!((word >> 20) & 31, expected_mode);
            assert_eq!(word & 0xfff, 0x924, "captured guest red-replicate view");
        }
        eprintln!("D32S8 depth sample descriptor {:02x?}, allocation descriptor {:02x?}, size {}", lease.sampled_views[0].descriptor, lease.sampled_views[0].allocation_descriptor, lease.sampled_backings[0].size);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
        assert_eq!(with(|im| im.map[&key].write_gen), write_gen);
        let lease = unsafe { export_draw(color, crate::mem::PAGE, &views) }.unwrap();
        ::platform::guestmem::repaged(stencil_base + depth.stencil_span - crate::mem::PAGE, crate::mem::PAGE);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
        assert!(IMAGES.lock().as_ref().unwrap().map.get(&key).is_none());
    }


    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn dcc_lease_checks_binding_and_invalidates_old_clear_hints() {
        let base = prepare();
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 256, height: 144, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0x7a50_0000, cmask: false, clear: [0; 2] };
        let mut unbound = unsafe { export(base) }.unwrap();
        assert!(!unbound.admit_dcc_surface(&surface));
        unsafe { unbound.cancel() }.unwrap();
        with(|im| im.note_loose_fill(surface.meta, 4096, 0));
        let target = prepare_native_dcc_target(&surface).unwrap();
        assert!(unsafe { export(base) }.is_none(), "ordinary target bind publishes an owed loose fill");
        with(|im| { assert_eq!(im.take_clears(&[target.key]).len(), 1); });
        let frame = super::super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        with(|im| { im.zero_clears.insert(surface.meta, ZeroClear { base, words: [1, 0], frame }); });
        prepare_native_dcc_target(&surface).unwrap();
        assert!(unsafe { export(base) }.is_none(), "ordinary target bind publishes an owed zero clear");
        with(|im| { assert_eq!(im.take_clears(&[target.key]).len(), 1); });
        let mut lease = unsafe { export(base) }.unwrap();
        let mut wrong = surface;
        wrong.clear = [1, 0];
        assert!(!lease.admit_dcc_surface(&wrong));
        assert!(lease.admit_dcc_surface(&surface));
        // A consumed history hint can still exist with no clear pending. Handback
        // must forget it without importing stale guest compression bytes as a clear.
        mark_filled(surface.meta);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
        with(|im| {
            assert!(im.metas_unknown(&[surface.meta]));
            assert_ne!(filled_slot(surface.meta).load(std::sync::atomic::Ordering::Acquire), surface.meta);
            assert!(im.clear_known(surface.meta, 0).is_none());
            im.note_meta_fill(surface.meta, 4, 0);
            assert!(!im.metas_unknown(&[surface.meta]));
            assert!(im.clear_known(surface.meta, 0).is_some());
        });
        assert!(unsafe { export(base) }.is_none(), "new pending clear must fall back");
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; deliberate device-stop, run alone under GPU lock"]
    fn dcc_remap_invalidates_hints_and_stops_replay() {
        let base = prepare();
        let surface = Surface { base, format: hal::Format::R16G16B16A16_SFLOAT, width: 256, height: 144, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0x7a50_0000, cmask: false, clear: [0; 2] };
        prepare_native_dcc_target(&surface).unwrap();
        let mut lease = unsafe { export(base) }.unwrap();
        assert!(lease.admit_dcc_surface(&surface));
        mark_filled(surface.meta);
        ::platform::guestmem::repaged(surface.meta, crate::mem::PAGE);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert!(native_wrote(lease, ready, point).is_err());
        assert!(super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!super::super::vk::image_export::active());
        assert_ne!(filled_slot(surface.meta).load(std::sync::atomic::Ordering::Acquire), surface.meta);
        assert!(IMAGES.lock().as_ref().unwrap().metas_unknown(&[surface.meta]));
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn queued_release_does_not_wait_for_gpu_completion() {
        use ash::vk;
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let c = super::super::vk::ctx();
        let (image, format) = with(|im| {
            let key = im.by_base[&target][0];
            (im.map[&key].image, key.format)
        });
        let mut exec = super::super::exec::Exec::new("native-release-test").unwrap();
        exec.record_queued_handoff_test_clear(image, format);
        let before = super::super::exec::next_seq().saturating_sub(1);
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let blocker = unsafe { c.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.unwrap();
        c.submit_timeline(false, &[], &[(blocker, 1, vk::PipelineStageFlags2::ALL_COMMANDS)], &[], vk::Fence::null()).unwrap();
        exec.submit_for("native-release-test");
        let point = super::super::exec::next_seq().saturating_sub(1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while super::super::exec::submitted_seq() < point && std::time::Instant::now() < deadline { std::thread::yield_now(); }
        let submitted_outstanding = point > before && super::super::exec::submitted_seq() >= point && super::super::exec::completed_seq() < point;
        // The real translated batch cannot finish until this thread signals blocker.
        let lease = if submitted_outstanding {
            unsafe { export_draw_queued(target, crate::mem::PAGE, &[], point) }
        } else { None };
        unsafe { c.device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(blocker).value(1)) }.unwrap();
        assert!(submitted_outstanding, "actual submitted, incomplete batch");
        let lease = lease.expect("queued release before prior queue work completes");
        assert!(lease.pending_release.is_some());
        unsafe { lease.cancel() }.unwrap();
        unsafe { c.device.destroy_semaphore(blocker, None) };
        super::super::exec::wait_done(point);
        assert!(!super::super::vk::image_export::active());
        assert!(IMAGES.try_lock().is_some());

        // A real batch with a deferred CPU effect must not take the queued path, even
        // when its GPU commands have already been handed to Vulkan.
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let blocker = unsafe { c.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.unwrap();
        c.submit_timeline(false, &[], &[(blocker, 1, vk::PipelineStageFlags2::ALL_COMMANDS)], &[], vk::Fence::null()).unwrap();
        exec.record_queued_handoff_test_clear(image, format);
        let effect = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let completed = effect.clone();
        let point = exec.after_gpu(Box::new(move || completed.store(true, std::sync::atomic::Ordering::Release)), None, false).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while super::super::exec::submitted_seq() < point && std::time::Instant::now() < deadline { std::thread::yield_now(); }
        let submitted_outstanding = super::super::exec::submitted_seq() >= point && super::super::exec::completed_seq() < point;
        let unexpected = unsafe { export_draw_queued(target, crate::mem::PAGE, &[], point) };
        let refused = unexpected.is_none();
        unsafe { c.device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(blocker).value(1)) }.unwrap();
        if let Some(lease) = unexpected { unsafe { lease.cancel() }.unwrap(); }
        super::super::exec::wait_done(point);
        unsafe { c.device.destroy_semaphore(blocker, None) };
        assert!(submitted_outstanding && refused);
        assert!(effect.load(std::sync::atomic::Ordering::Acquire));
    }

    fn storage_fixture(base: u64, width: u32, height: u32) -> (ImageKey, Tsharp) {
        let surface = Surface { base, format: hal::Format::R32_UINT, width, height, layers: 4, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
        let key = with(|im| im.surface_image(&surface)).unwrap();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = base;
        tex.format = 20;
        tex.ty = 13;
        tex.width = width;
        tex.height = height;
        tex.depth = 4;
        tex.sw_mode = 27;
        tex.dst_sel = 0xfac;
        assert_eq!(Images::key_of(&tex), Some(key));
        (key, tex)
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn storage_array_handoff_marks_writes_only_after_completion() {
        let color = prepare();
        for (base, width, height) in [(0x7d00_0000, 64, 64), (0x8d00_0000, 2560, 1440)] {
            let (key, tex) = storage_fixture(base, width, height);
            let before = with(|im| im.map[&key].write_gen);
            let requests = [prepare_native_storage(&tex).unwrap(), prepare_native_storage(&tex).unwrap()];
            assert_eq!(with(|im| im.map[&key].write_gen), before);
            assert!(unsafe { export_draw_with_storage(color, base - color + crate::mem::PAGE, &[], &requests, None) }.is_none(), "attachment feedback");
            let lease = unsafe { export_draw_with_storage(color, crate::mem::PAGE, &[], &requests, None) }.unwrap();
            assert_eq!(lease.storage_backings.len(), 1);
            assert_eq!(lease.storage_views.len(), 2);
            assert_eq!(lease.storage_views[0].descriptor, lease.storage_views[1].descriptor);
            eprintln!("native storage array {width}x{height} descriptor {:02x?}, size {}", lease.storage_views[0].descriptor, lease.storage_backings[0].size);
            unsafe { lease.cancel() }.unwrap();
            assert_eq!(with(|im| im.map[&key].write_gen), before);
            let lease = unsafe { export_draw_with_storage(color, crate::mem::PAGE, &[], &requests, None) }.unwrap();
            let ready = lease.ready.0.try_clone().unwrap();
            let point = lease.ready.1;
            assert_eq!(native_wrote(lease, ready, point).unwrap(), NativeWriteOutcome::Current);
            with(|im| {
                assert!(im.map[&key].write_gen > before);
                assert_eq!(im.map[&key].mip_gens, [im.map[&key].write_gen]);
            });
            let lease = unsafe { export_draw_with_storage(color, crate::mem::PAGE, &[], &requests, None) }.unwrap();
            ::platform::guestmem::repaged(base + crate::mem::PAGE, crate::mem::PAGE);
            unsafe { lease.cancel() }.unwrap();
            assert!(IMAGES.lock().as_ref().unwrap().map.get(&key).is_none());
        }
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn compute_mixed_sample_storage_handoff() {
        crate::mem::reserve_guest_range().unwrap();
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let base = crate::mem::GUEST_BASE + 0x0100_0000;
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = base;
        tex.format = 14;
        tex.ty = 9;
        tex.width = 160;
        tex.height = 90;
        tex.depth = 1;
        tex.sw_mode = 27;
        tex.dst_sel = 0xfac;
        let output = Tsharp { base: base + 0x100000, format: 29, width: 256, height: 256, ..tex };
        let input_key = Images::key_of(&tex).unwrap();
        let output_key = Images::key_of(&output).unwrap();
        let size = 0x200000;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "mixed compute image test").unwrap();
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, size as usize); }
        let fill = |t: &Tsharp, color: [f32; 4]| with(|im| {
            let (_, image, _) = im.view_full(t, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            im.one_shot(|cmd| {
                let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
                hal::Cmd::raw(cmd).clear_color_image(image, hal::Layout::General, hal::ClearColor::Float(color), &[range]);
                let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            });
        });
        fill(&tex, [1.0, 0.0, 0.0, 0.0]);
        fill(&output, [1.0, 2.0, 0.0, 0.0]);
        let sample = prepare_native_sample(&tex, None).unwrap();
        let storage = prepare_native_storage(&output).unwrap();
        let before = with(|im| (im.map[&input_key].write_gen, im.map[&output_key].write_gen));
        assert_eq!(unsafe { export_compute_images_why(&[], &[]) }.err(), Some("invalid compute image request"));
        assert_eq!(unsafe { export_draw_targets_why(&[], std::slice::from_ref(&sample), std::slice::from_ref(&storage), None, None) }.err(), Some("invalid attachment count"));
        let export = || unsafe { export_compute_images_why(std::slice::from_ref(&sample), std::slice::from_ref(&storage)) }.unwrap();
        let read = |key| with(|im| im.diagnostic_read(key, 0, 0, false, false)).unwrap().1;
        let input_before = read(input_key);
        let output_before = read(output_key);
        assert_eq!(input_before.len(), 160 * 90 * 2);
        assert!(input_before.chunks_exact(2).all(|p| p == [255, 0]));
        assert_eq!(output_before.len(), 256 * 256 * 4);
        assert!(output_before.chunks_exact(4).all(|p| p == [0, 60, 0, 64]));
        let lease = export();
        assert!(lease.colors.is_empty() && lease.depth.is_none());
        assert_eq!(lease.sampled_backings.len(), 1);
        assert_eq!(lease.storage_backings.len(), 1);
        assert_ne!(lease.sampled_backings[0].id, lease.storage_backings[0].id);
        assert!(IMAGES.try_lock().is_none());
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| (im.map[&input_key].write_gen, im.map[&output_key].write_gen)), before);
        let lease = export();
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        // Simulate completion with the ready point; no native dispatch here.
        lease.native_wrote(ready, point).unwrap();
        let after = with(|im| (im.map[&input_key].write_gen, im.map[&output_key].write_gen));
        assert_eq!(after.0, before.0);
        assert!(after.1 > before.1);
        assert_eq!(read(input_key), input_before);
        assert_eq!(read(output_key), output_before);
        // A real distinct cache image at the sampled guest base is never a
        // writable resource of the same native compute lease.
        let alias = Tsharp { base, ..output };
        fill(&alias, [0.0; 4]);
        let alias = prepare_native_storage(&alias).unwrap();
        assert!(unsafe { export_compute_images_why(std::slice::from_ref(&sample), std::slice::from_ref(&alias)) }.is_err());
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; run under GPU lock"]
    fn compute_rg16_storage_handoff() {
        crate::mem::reserve_guest_range().unwrap();
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = crate::mem::GUEST_BASE + 0x0040_0000;
        tex.format = 29;
        tex.ty = 9;
        tex.width = 256;
        tex.height = 256;
        tex.depth = 1;
        tex.sw_mode = 27;
        tex.dst_sel = 0xfac;
        let size = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "native compute storage test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0, size as usize) };
        let key = Images::key_of(&tex).unwrap();
        with(|im| {
            im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            assert_eq!(im.map[&key].mem.export_handle(), ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        });
        let before = with(|im| im.map[&key].write_gen);
        let requests = [prepare_native_storage(&tex).unwrap(), prepare_native_storage(&tex).unwrap()];
        assert!(unsafe { export_compute_storage(&[]) }.is_none());
        let lease = unsafe { export_compute_storage(&requests) }.unwrap();
        assert_eq!(lease.storage_backings.len(), 1);
        assert_eq!(lease.storage_views.len(), 2);
        assert_eq!(lease.storage_views[0].descriptor, lease.storage_views[1].descriptor);
        eprintln!("native compute Rg16Float descriptor {:02x?}, size {}", lease.storage_views[0].descriptor, lease.storage_backings[0].size);
        assert!(IMAGES.try_lock().is_none());
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].write_gen), before);
        let lease = unsafe { export_compute_storage(&requests) }.unwrap();
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        lease.native_wrote(ready, point).unwrap();
        assert!(with(|im| im.map[&key].write_gen) > before);
        let lease = unsafe { export_compute_storage(&requests) }.unwrap();
        ::platform::guestmem::repaged(tex.base + size - crate::mem::PAGE, crate::mem::PAGE);
        unsafe { lease.cancel() }.unwrap();
        assert!(IMAGES.lock().as_ref().unwrap().map.get(&key).is_none());
        assert!(!super::super::vk::image_export::active());
    }

    #[test]
    fn gfx1201_rg32_captured_guest_and_host_storage_layout() {
        let tex = Tsharp::decode(&[0xfb989500, 0xc3e00000, 0x0167c27f, 0x91b0022c, 0, 0x00700000, 0x007b0000, 0x00fb9a61]);
        assert_eq!(guest_size(&tex), Some(30_146_560));
        assert_eq!(tex.metadata(), Some(tex.base + 30_146_560));
        let raw = [0x01002000u32, 0xc0600080, 0x0167c27f, 0x9030022c, 0, 0x00400000, 0x00348000, 0];
        let bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(gfx12_rg32_storage_address(&bytes).is_some());
        let mut wrong = bytes;
        wrong[26] ^= 0x10;
        assert!(gfx12_rg32_storage_address(&wrong).is_none());
    }

    #[test]
    #[ignore = "requires gfx1201 RADV GPU, DS_IMAGE_EXPORT=1, DS_GPU_DETILE=0; run under GPU lock"]
    fn gfx1201_compute_rg32uint_dcc_storage_handoff() {
        crate::mem::reserve_guest_range().unwrap();
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let mut tex = Tsharp::decode(&[0xfb989500, 0xc3e00000, 0x0167c27f, 0x91b0022c, 0, 0x00700000, 0x007b0000, 0x00fb9a61]);
        tex.base = crate::mem::GUEST_BASE + 0x0040_0000;
        let meta = tex.base + 30_146_560;
        tex.raw[6] = (tex.raw[6] & 0x00ff_ffff) | (((meta >> 8) as u32 & 255) << 24);
        tex.raw[7] = (meta >> 16) as u32;
        assert_eq!((tex.format, tex.ty, tex.sw_mode, tex.width, tex.height), (62, 9, 27, 2560, 1440));
        assert_eq!(tex.metadata(), Some(meta));
        assert_eq!(guest_size(&tex), Some(30_146_560));
        let size = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "native compute storage test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0, size as usize) };
        let meta_span = 128 << 10; // captured metadata mapping envelope
        crate::mem::MEM.lock().map(meta, meta_span, crate::mem::VmaKind::Internal, prot, 0, 0, "native DCC storage metadata test").unwrap();
        let key = Images::key_of(&tex).unwrap();
        with(|im| {
            im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            assert_eq!(im.map[&key].mem.export_handle(), ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let surface = Surface { base: tex.base, format: key.format, width: tex.width, height: tex.height, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta, cmask: false, clear: [0; 2] };
            assert_eq!(im.surface_image(&surface).unwrap(), key);
        });
        let before = with(|im| im.map[&key].write_gen);
        assert!(prepare_native_storage(&tex).is_none());
        let requests = [prepare_native_storage_with_dcc(&tex, meta_span).unwrap(), prepare_native_storage_with_dcc(&tex, meta_span).unwrap()];
        assert_eq!(requests[0].guest_ranges().collect::<Vec<_>>(), vec![(tex.base, size), (meta, meta_span)]);
        assert!(unsafe { export_compute_storage(&requests) }.is_none());
        assert!(unsafe { export_compute_storage(&[]) }.is_none());
        let lease = unsafe { export_compute_storage_with_dcc(&requests) }.unwrap();
        assert_eq!(lease.storage_backings.len(), 1);
        assert_eq!(lease.storage_views.len(), 2);
        assert_eq!(lease.storage_views[0].descriptor, lease.storage_views[1].descriptor);
        assert_eq!(lease.storage_backings[0].size, 30_146_560);
        assert!(lease.storage_backings[0].alignment >= 65536);
        assert!(gfx12_rg32_storage_address(&lease.storage_views[0].descriptor).is_some());
        eprintln!("native gfx1201 compute RG32_UINT descriptor {:02x?}, size {}", lease.storage_views[0].descriptor, lease.storage_backings[0].size);
        assert!(IMAGES.try_lock().is_none());
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].write_gen), before);
        assert!(!with(|im| im.native_dcc_unknown.contains(&meta)));
        let lease = unsafe { export_compute_storage_with_dcc(&requests) }.unwrap();
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        lease.native_wrote(ready, point).unwrap();
        assert!(with(|im| im.map[&key].write_gen) > before);
        assert!(with(|im| im.native_dcc_unknown.contains(&meta)));
        let lease = unsafe { export_compute_storage_with_dcc(&requests) }.unwrap();
        ::platform::guestmem::repaged(meta + meta_span - crate::mem::PAGE, crate::mem::PAGE);
        unsafe { lease.cancel() }.unwrap();
        assert!(IMAGES.lock().as_ref().unwrap().map.get(&key).is_none());
        assert!(!super::super::vk::image_export::active());
    }

    #[test]
    #[ignore = "requires gfx1151 RADV GPU, DS_IMAGE_EXPORT=1 DS_SECTIONS=1 DS_TRACK=1; run under GPU lock"]
    fn gfx1151_rgba16f_separate_dcc_storage_handoff() {
        crate::mem::reserve_guest_range().unwrap();
        let target = prepare();
        let mut tex = Tsharp::decode(&[0x03815000, 0xc4700000, 0x0167c27f, 0x91b00fac, 0, 0x00700000, 0x207b0000, 0x0003ac42]);
        tex.base = crate::mem::GUEST_BASE + 0x0100_0000;
        let meta = tex.base + 0x0400_0000;
        tex.raw[6] = (tex.raw[6] & 0x00ff_ffff) | (((meta >> 8) as u32 & 255) << 24);
        tex.raw[7] = (meta >> 16) as u32;
        assert_eq!(tex.metadata(), Some(meta));
        assert_eq!(guest_size(&tex), Some(30_146_560));
        let span = guest_size(&tex).unwrap();
        let meta_span = 0x20000;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, span, crate::mem::VmaKind::Internal, prot, 0, 0, "native half storage data").unwrap();
        crate::mem::MEM.lock().map(meta, meta_span, crate::mem::VmaKind::Internal, prot, 0, 0, "native half storage metadata").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0, span as usize); std::ptr::write_bytes(meta as *mut u8, 0x55, meta_span as usize); }
        let key = Images::key_of(&tex).unwrap();
        with(|im| {
            im.view_full(&tex, true, 0, Some(hal::ViewDim::D2), None).unwrap();
            im.reap(0, 0);
            let surface = Surface { base: tex.base, format: key.format, width: key.width, height: key.height, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta, cmask: false, clear: [0; 2] };
            assert_eq!(im.surface_image(&surface).unwrap(), key);
        });
        assert!(prepare_native_storage(&tex).is_none());
        assert!(prepare_native_storage_with_dcc(&tex, meta_span / 2).is_none());
        let request = prepare_native_storage_with_dcc(&tex, meta_span).unwrap();
        assert_eq!(request.guest_ranges().collect::<Vec<_>>(), [(tex.base, span), (meta, meta_span)]);
        let requests = [request];
        let targets = [(target, 393_216)];
        assert!(unsafe { export_draw_targets_why(&targets, &[], &requests, None, None) }.is_err());
        let before = with(|im| im.map[&key].write_gen);
        let lease = unsafe { export_draw_targets_dcc_storage_why(&targets, &[], &requests, None, None) }.unwrap();
        assert_eq!(lease.storage_backings[0].size, 30_146_560);
        assert_eq!(lease.storage_views[0].descriptor, lease.storage_views[0].allocation_descriptor);
        eprintln!("native half storage descriptor {:02x?}, size {}", lease.storage_views[0].descriptor, lease.storage_backings[0].size);
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].write_gen), before);
        assert!(!with(|im| im.native_dcc_unknown.contains(&meta)));
        let lease = unsafe { export_draw_targets_dcc_storage_why(&targets, &[], &requests, None, None) }.unwrap();
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        // The ready point stands in for an already completed native write; the
        // independent native storage shader fixture proves the typed GPU store.
        lease.native_wrote(ready, point).unwrap();
        assert!(with(|im| im.map[&key].write_gen) > before);
        assert!(with(|im| im.native_dcc_unknown.contains(&meta)));
        assert!(unsafe { std::slice::from_raw_parts(meta as *const u8, meta_span as usize) }.iter().all(|&byte| byte == 0x55));
        with(|im| {
            let sibling = Surface { base: tex.base, format: key.format, width: 64, height: 64, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0, planes: [None, None], meta: 0, cmask: false, clear: [0; 2] };
            let sibling_key = im.surface_image(&sibling).unwrap();
            assert_ne!(sibling_key, key);
            let sibling = &im.map[&sibling_key];
            assert!(sibling.gpu_written && native_overlap(tex.base, span, sibling_key.base, sibling.span.max(sibling.bytes)));
            assert!(native_storage_metadata_current(im, key, NativeStorageMeta { base: meta, span: meta_span }, requests[0].0.repage));
            assert!(native_storage_current(super::super::vk::ctx(), &im.map[&key]));
        });
        assert_eq!(unsafe { export_draw_targets_dcc_storage_why(&targets, &[], &requests, None, None) }.err(), Some("storage admission"));
    }

    #[test]
    #[ignore = "requires RADV GPU, DS_IMAGE_EXPORT=1 and DS_TRACK=1; run under GPU lock"]
    fn compute_rg16_initial_cpu_storage_handoff() {
        compute_half_float_initial_cpu_storage_handoff(29, 262144);
    }

    #[test]
    #[ignore = "requires RADV GPU, DS_IMAGE_EXPORT=1 and DS_TRACK=1; run under GPU lock"]
    fn compute_r16_initial_cpu_storage_handoff() {
        compute_half_float_initial_cpu_storage_handoff(13, 131072);
    }

    fn compute_half_float_initial_cpu_storage_handoff(format: u16, expected_size: u64) {
        assert!(super::super::track::protected());
        crate::mem::reserve_guest_range().unwrap();
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let mut tex = Tsharp::decode(&[0; 8]);
        tex.base = crate::mem::GUEST_BASE + 0x0040_0000;
        tex.format = format;
        tex.ty = 9;
        tex.width = 256;
        tex.height = 256;
        tex.depth = 1;
        tex.sw_mode = 27;
        tex.dst_sel = 0xfac;
        let size = guest_size(&tex).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(tex.base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "native initial compute storage test").unwrap();
        unsafe { std::ptr::write_bytes(tex.base as *mut u8, 0x38, size as usize) };
        let key = Images::key_of(&tex).unwrap();
        let prepare = || {
            let request = (0..4).find_map(|_| prepare_native_storage(&tex)).expect("settled tracked initial storage");
            with(|im| im.reap(0, 0));
            request
        };
        let (request, lease) = (0..4).find_map(|attempt| {
            let request = prepare();
            let (region, generation) = request.0.source.unwrap();
            assert_eq!(with(|im| im.map[&key].native_source_gen), Some((region, generation)));
            assert!(!with(|im| im.map[&key].gpu_written));
            let lease = unsafe { export_compute_storage(std::slice::from_ref(&request)) };
            if lease.is_none() {
                eprintln!("initial storage attempt {attempt}: token {generation}, settled {:?}", super::super::track::settled_gen(region));
            }
            lease.map(|lease| (request, lease))
        }).expect("settled storage token after queue drain");
        let (region, _) = request.0.source.unwrap();
        assert_eq!(lease.storage_backings[0].size, expected_size);
        eprintln!("native initial storage format {format}: descriptor {:02x?}, size {}", lease.storage_views[0].descriptor, lease.storage_backings[0].size);
        unsafe { lease.cancel() }.unwrap();
        assert_eq!(with(|im| im.map[&key].source), Some(region));
        assert_eq!(with(|im| im.map[&key].write_gen), 0);
        super::super::track::force_dirty(region);
        assert!(unsafe { export_compute_storage(&[request]) }.is_none());
        let request = prepare();
        let lease = unsafe { export_compute_storage(&[request]) }.unwrap();
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        lease.native_wrote(ready, point).unwrap();
        with(|im| {
            let img = &im.map[&key];
            assert!(img.gpu_written);
            assert!(img.source.is_none() && img.native_source_gen.is_none());
            assert!(img.write_gen > 0 && img.mip_gens == [img.write_gen]);
        });
        let request = prepare_native_storage(&tex).unwrap();
        assert!(request.0.source.is_none());
        let lease = unsafe { export_compute_storage(&[request]) }.unwrap();
        ::platform::guestmem::repaged(tex.base + size - crate::mem::PAGE, crate::mem::PAGE);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert!(lease.native_wrote(ready, point).is_err());
        assert!(super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!super::super::vk::image_export::active());
        assert!(IMAGES.lock().as_ref().unwrap().map.get(&key).is_none());
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1; deliberate fatal remap, run individually under GPU lock"]
    fn storage_array_remap_stops_partial_draw_replay() {
        let color = prepare();
        let (key, tex) = storage_fixture(0x7d00_0000, 64, 64);
        let requests = [prepare_native_storage(&tex).unwrap()];
        let lease = unsafe { export_draw_with_storage(color, crate::mem::PAGE, &[], &requests, None) }.unwrap();
        ::platform::guestmem::repaged(tex.base + crate::mem::PAGE, crate::mem::PAGE);
        let ready = lease.ready.0.try_clone().unwrap();
        let point = lease.ready.1;
        assert!(native_wrote(lease, ready, point).is_err());
        assert!(super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!super::super::vk::image_export::active());
        assert!(IMAGES.lock().as_ref().unwrap().map.get(&key).is_none());
    }

}
