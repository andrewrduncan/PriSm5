//! System memory for images and upload staging, ready before a frame asks for it (`tune
//! system_stock`). Each image that leaves video memory had an allocation of its own, made by the
//! thread that records the frame: with system memory full or fragmented the kernel took 0.1-2.7 s
//! for 2-8 MiB. Here a thread of its own allocates pieces of `PIECE` bytes ahead, an image takes a
//! range of one, and a piece nobody uses any more serves again. The same thread takes the upload
//! staging (`stagesupply`) whole at the start and keeps rings ready for new batch slots.
//!
//! The driver holds other allocations and submissions back while one of them takes long, whichever
//! thread asked (`segreserve`), so a thread alone cures nothing. The stock is filled at the
//! process's first image, when the kernel has large pages, and filled up again only while it has
//! some (`large_free`), or once nothing was ready for `BARE`. A texture on its way out of video
//! memory stays where it is while nothing is ready (`put_off`), instead of asking the driver inside
//! the frame. An image that needs memory now allocates as before, and that is counted. From the
//! first block of the mirror's pages that video memory refused, the next one is kept ready too.

use super::slab::Slab;
use super::vk::{self as gvk, ctx, FreeTracked as _};
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::resident::block_bytes;

/// A piece's size where the whole process waits for its making.
const PIECE: u64 = 32 << 20;
/// And where nobody does (`apart`). Marked memory costs 0.2 us of each submission for each piece,
/// whatever its size: 54 of 32 MiB, the most seen in use, 11.6 us (RX 9070 XT, 2027-01-01).
const PIECE_APART: u64 = 128 << 20;
/// Larger images keep an allocation of their own.
const LARGEST: u64 = 16 << 20;

/// The size of this process's pieces (one for all its life, whatever the switch does meanwhile).
fn piece() -> u64 {
    if APART.load(Relaxed) { PIECE_APART } else { PIECE }
}
/// What is kept ready of the mirror's blocks: one of 64 MiB, eight of 8.
const BLOCK_STOCK: u64 = 64 << 20;
/// Batch rings made at once (64 MiB in one allocation), and with how many left the next are.
const RINGS: u64 = 32;
const RINGS_LOW: usize = 8;
/// Free memory in blocks of 2 MiB and more the kernel must have for the stock to be filled up.
const LARGE_FREE: u64 = 4 * PIECE;
/// With nothing ready for this long the stock is filled up whatever the kernel has.
const BARE: std::time::Duration = std::time::Duration::from_secs(5);
/// The thread looks again after this long while it holds back.
const LOOK: std::time::Duration = std::time::Duration::from_millis(500);
/// No new attempt for this long after one found no room.
const COOL: std::time::Duration = std::time::Duration::from_secs(2);

struct State {
    pieces: Vec<Option<Slab>>,
    /// Pieces not in use: (memory type, memory).
    ready: Vec<(u32, vk::DeviceMemory)>,
    /// The memory type pieces are wanted of.
    ty: Option<u32>,
    /// Pieces for the driver to have back, by the thread (freeing takes time too).
    back: Vec<vk::DeviceMemory>,
    /// Rings ready for new batch slots, and since when there was none for one.
    rings: Vec<(vk::Buffer, vk::DeviceMemory, usize)>,
    no_ring: Option<std::time::Instant>,
    helper: bool,
    begun: bool,
    denied: Option<std::time::Instant>,
    /// Since when no piece was ready for an image that asked.
    bare: Option<std::time::Instant>,
    /// The memory type the mirror's blocks are wanted of, once one was, and those ready
    /// (`BLOCK_STOCK` bytes of them).
    block_ty: Option<u32>,
    blocks: Vec<(u32, vk::DeviceMemory)>,
}

static STATE: Mutex<State> =
    Mutex::new(State { pieces: Vec::new(), ready: Vec::new(), ty: None, back: Vec::new(), rings: Vec::new(), no_ring: None, helper: false, begun: false, denied: None, bare: None, block_ty: None, blocks: Vec::new() });
static WAKE: Condvar = Condvar::new();
/// [images placed in pieces, images for which none was ready, pieces allocated, given back, rings
/// made ahead, refused, the thread's longest allocation ns, moves put off, looks at which the
/// thread held back, blocks of the mirror taken ready, such blocks with none ready, rings taken
/// ready, rings with none ready].
static COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
/// Allocations of system memory by any other thread: [how many, ns in all, the longest ns, of 5 ms
/// or more].
static ASKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `ns` the driver took for system memory asked for by this thread (`timed_alloc`).
pub(super) fn note_asked(ns: u64) {
    if std::thread::current().name() == Some(THREAD) {
        return;
    }
    ASKED[0].fetch_add(1, Relaxed);
    ASKED[1].fetch_add(ns, Relaxed);
    ASKED[2].fetch_max(ns, Relaxed);
    ASKED[3].fetch_add((ns >= 5_000_000) as u64, Relaxed);
}

/// Bytes free in blocks of 2 MiB and more (4 KiB pages: order 9 up) by the kernel's
/// `/proc/buddyinfo`, `text`; with `normal` only those of the ordinary memory, where it has any: of
/// the zones below 4 GiB the kernel holds a part back from requests like ours (`lowmem_reserve`,
/// some 170 MiB with 32 GB), which is free for good and would answer for memory that isn't there.
#[cfg(any(target_os = "linux", test))]
fn large_blocks(text: &str, normal: bool) -> u64 {
    let zone = |l: &str| l.split_whitespace().nth(3).unwrap_or("").to_owned();
    let normal = normal && text.lines().any(|l| zone(l) == "Normal");
    text.lines()
        .filter(|l| !normal || !zone(l).starts_with("DMA"))
        .flat_map(|l| l.split_whitespace().skip(4).enumerate())
        .filter(|(order, _)| *order >= 9)
        .map(|(order, n)| n.parse::<u64>().unwrap_or(0) << (12 + order))
        .sum()
}

/// Whether the kernel can fill the stock up without making room first. Where it doesn't say: yes.
fn large_free() -> bool {
    #[cfg(target_os = "linux")]
    if let Ok(t) = std::fs::read_to_string("/proc/buddyinfo") {
        return large_blocks(&t, super::tune::stock_holds()) >= LARGE_FREE;
    }
    true
}

const THREAD: &str = "image-sysmem";

fn wanted() -> usize {
    // (As many bytes ready as in small pieces, one piece at least; 0: no stock.)
    (super::tune::system_stock() * PIECE).div_ceil(piece()) as usize
}

/// Whether the thread's requests keep nobody waiting (`tune stock_apart`, where the device has it).
///
/// amdgpu makes ordinary memory under one lock of the whole process (its pages share the page
/// table's reservation), and holds it while the kernel looks for pages: on an RX 9070 XT, 512 MiB
/// asked for by one thread kept another's 2 MiB waiting for all of its 33 to 73 ms, video memory
/// too. Memory marked exportable has a lock of its own: 0.5 ms at most (2027-01-01). It costs an
/// entry in each submission's list, so only pieces and blocks of the stock are marked. (Vulkan
/// wants images bound to such memory made for export as well. Ours are not: an image is made before
/// it is known where its memory comes from, so all would have to be, those in video memory too.
/// RADV takes them as they are; other drivers get no mark.)
pub(super) fn apart() -> bool {
    APART.load(Relaxed) && super::tune::stock_apart()
}

/// Whether this thread's next allocation is to be marked so.
pub(super) fn marks() -> bool {
    apart() && std::thread::current().name() == Some(THREAD)
}

/// Set as the device is made with VK_KHR_external_memory_fd, on amdgpu.
pub(super) static APART: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Pieces of the first filling with `available` bytes free in the system: a part in 32, from `least`
/// up to 1 GiB. (A change of scene in GTA VI moved up to 2 GiB of images to system memory, half the
/// starts had 945 MiB there at most: 152 starts.)
fn first_pieces(available: u64, least: usize) -> usize {
    ((available / 32).min(1 << 30) / PIECE_APART).max(least as u64) as usize
}

/// How many pieces are to be ready with `used` in use: the rest of the first filling, never fewer
/// than `least`.
fn ready_wanted(first: usize, used: usize, least: usize) -> usize {
    first.saturating_sub(used).max(least)
}

/// `ready_wanted` of this process, by the memory free when it was first asked.
fn target(g: &State) -> usize {
    static FIRST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if !apart() || wanted() == 0 {
        return wanted();
    }
    let first = *FIRST.get_or_init(|| {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kib = text.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.split_whitespace().next()?.parse::<u64>().ok());
        first_pieces(kib.unwrap_or(0) << 10, wanted())
    });
    ready_wanted(first, g.pieces.iter().flatten().count(), wanted())
}

/// Room for `size` bytes in the pieces of memory type `ty`, else in a ready one, which is in use
/// then: (its number, its memory, where).
fn place(g: &mut State, ty: u32, size: u64, align: u64) -> Option<(usize, vk::DeviceMemory, u64)> {
    let found = g.pieces.iter_mut().enumerate().find_map(|(i, s)| {
        let s = s.as_mut().filter(|s| s.ty == ty)?;
        s.carve(size, align).map(|at| (i, s.memory, at))
    });
    if found.is_some() {
        return found;
    }
    let memory = g.ready.swap_remove(g.ready.iter().position(|r| r.0 == ty)?).1;
    let mut s = Slab::new(memory, ty, piece(), true);
    let at = s.carve(size, align)?;
    let i = g.pieces.iter().position(Option::is_none).unwrap_or_else(|| {
        g.pieces.push(None);
        g.pieces.len() - 1
    });
    g.pieces[i] = Some(s);
    Some((i, memory, at))
}

/// The range at `at` of piece `i` is free; a piece left empty is ready again, or goes back to the
/// driver with `keep` ready already.
fn release(g: &mut State, i: usize, at: u64, size: u64, keep: usize) {
    let Some(s) = g.pieces.get_mut(i).and_then(Option::as_mut) else { return };
    s.release(at, size);
    if s.used > 0 {
        return;
    }
    let Some(s) = g.pieces[i].take() else { return };
    if g.ready.len() < keep {
        g.ready.push((s.ty, s.memory));
    } else {
        g.back.push(s.memory);
    }
}

/// System memory for an image with requirements `req` out of a piece: (the piece's number, its
/// memory, where). None: off, the image is too large, or none is ready.
pub(super) fn take(req: &vk::MemoryRequirements) -> Option<(u32, vk::DeviceMemory, u64)> {
    if wanted() == 0 || req.size > LARGEST {
        return None;
    }
    let ty = ctx().system_type(req.memory_type_bits)?;
    let mut g = STATE.lock();
    let got = place(&mut g, ty, req.size, req.alignment.max(1));
    COUNTS[got.is_none() as usize].fetch_add(1, Relaxed);
    note_bare(&mut g, got.is_none());
    g.ty = Some(ty);
    ask(&mut g);
    got.map(|(i, m, at)| (i as u32, m, at))
}

fn note_bare(g: &mut State, none: bool) {
    g.bare = if none { g.bare.or_else(|| Some(std::time::Instant::now())) } else { None };
}

/// Whether an image of requirements `req` that could leave video memory stays there for now: the
/// stock would serve it, and has nothing ready. (Larger ones ask the driver as before.)
pub(super) fn put_off(req: &vk::MemoryRequirements) -> bool {
    if wanted() == 0 || req.size > LARGEST {
        return false;
    }
    let Some(ty) = ctx().system_type(req.memory_type_bits) else { return false };
    let mut g = STATE.lock();
    let align = req.alignment.max(1);
    let none = !g.ready.iter().any(|r| r.0 == ty) && !g.pieces.iter().flatten().any(|s| s.ty == ty && s.has_room(req.size, align));
    if none {
        COUNTS[7].fetch_add(1, Relaxed);
        note_bare(&mut g, true);
        g.ty = Some(ty);
        ask(&mut g);
    }
    none
}

/// An image's range of piece `i` is free (its batches are done).
pub(super) fn give(i: u32, at: u64, size: u64) {
    let mut g = STATE.lock();
    let keep = target(&g);
    release(&mut g, i as usize, at, size, keep);
    ask(&mut g);
}

/// Whether `n` blocks of `each` bytes are less than the stock wanted of them.
fn stock_short(n: usize, each: u64) -> bool {
    (n as u64) * each < BLOCK_STOCK
}

/// One of `ready` of memory type `ty`, out of it.
fn take_of<T: Copy>(ready: &mut Vec<(u32, T)>, ty: u32) -> Option<T> {
    let i = ready.iter().rposition(|b| b.0 == ty)?;
    Some(ready.swap_remove(i).1)
}

#[test]
fn the_mirrors_stock_goes_by_bytes_and_type() {
    assert_eq!([0, 1].map(|n| stock_short(n, 64 << 20)), [true, false]);
    assert_eq!([0, 7, 8].map(|n| stock_short(n, 8 << 20)), [true, true, false]);
    let mut ready = vec![(1, 'a'), (2, 'b'), (1, 'c')];
    assert_eq!([1, 1, 1, 2].map(|ty| take_of(&mut ready, ty)), [Some('c'), Some('a'), None, Some('b')]);
}

/// A block of the mirror's pages (`block_bytes` bytes, with device addresses) for memory type
/// bits `bits`, if one is ready.
pub(super) fn take_block(bits: u32) -> Option<vk::DeviceMemory> {
    if wanted() == 0 {
        return None;
    }
    let ty = ctx().system_type(bits)?;
    let mut g = STATE.lock();
    g.block_ty = Some(ty);
    let got = take_of(&mut g.blocks, ty);
    COUNTS[if got.is_some() { 9 } else { 10 }].fetch_add(1, Relaxed);
    if got.is_some() {
        // (The mirror counts its own.)
        gvk::SYSTEM_STATS[0].fetch_sub(block_bytes(), Relaxed);
        gvk::SYSTEM_COUNT.fetch_sub(1, Relaxed);
    } else {
        note_bare(&mut g, true);
    }
    ask(&mut g);
    got
}

/// Whether a move of `size` bytes out of video memory would find nothing ready (`put_off`).
pub(super) fn nothing_for(size: u64) -> bool {
    wanted() != 0 && size <= LARGEST && {
        let mut g = STATE.lock();
        let none = g.ty.is_some() && g.ready.is_empty() && !g.pieces.iter().flatten().any(|s| s.has_room(size, 1 << 16));
        if none {
            COUNTS[7].fetch_add(1, Relaxed);
            note_bare(&mut g, true);
            ask(&mut g);
        }
        none
    }
}

/// The stock is filled, once: at the process's first image, with type bits `bits`.
pub(super) fn prepare(bits: u32) {
    if wanted() == 0 || bits == 0 {
        return;
    }
    let mut g = STATE.lock();
    if !g.begun {
        g.begun = true;
        g.ty = ctx().system_type(bits);
        ask(&mut g);
    }
}

/// A ring for a new batch slot (`segreserve::RINGS`), if one is ready.
pub(super) fn take_ring() -> Option<(vk::Buffer, vk::DeviceMemory, usize)> {
    if wanted() == 0 {
        return None;
    }
    let mut g = STATE.lock();
    let got = g.rings.pop();
    COUNTS[if got.is_some() { 11 } else { 12 }].fetch_add(1, Relaxed);
    if got.is_none() {
        g.no_ring = g.no_ring.or_else(|| Some(std::time::Instant::now()));
    }
    ask(&mut g);
    got
}

/// Whether the stock is being filled for the first time, which does not wait for large free blocks:
/// fewer pieces than `wanted` allocated so far, the upload `staging` short, or none of this thread's
/// rings made yet. Where it makes none (`tune ring_stock`: they come from a stock of their own),
/// their number stays 0 and says nothing: counted, every later filling was a first one, and none
/// ever held back.
fn first_fill(pieces: u64, wanted: u64, staging: bool, makes_rings: bool, rings: u64) -> bool {
    pieces < wanted || staging || makes_rings && rings == 0
}

fn few_rings(g: &State) -> bool {
    g.begun && super::tune::ring_stock() == 0 && g.rings.len() < RINGS_LOW && g.denied.is_none_or(|t| t.elapsed() >= COOL)
}

fn short_staging(g: &State) -> bool {
    g.begun && super::stagesupply::short() && g.denied.is_none_or(|t| t.elapsed() >= COOL)
}

fn short(g: &State) -> bool {
    g.ty.is_some_and(|ty| g.ready.iter().filter(|r| r.0 == ty).count() < target(g)) && g.denied.is_none_or(|t| t.elapsed() >= COOL)
}

fn block_short(g: &State) -> bool {
    g.block_ty.is_some() && stock_short(g.blocks.len(), block_bytes()) && g.denied.is_none_or(|t| t.elapsed() >= COOL)
}

/// Wakes the thread if there is something for it, starting it the first time.
fn ask(g: &mut State) {
    if g.back.is_empty() && !few_rings(g) && !short_staging(g) && !short(g) && !block_short(g) {
        return;
    }
    if !g.helper {
        g.helper = std::thread::Builder::new().name(THREAD.into()).spawn(helper).is_ok();
    }
    WAKE.notify_one();
}

fn helper() {
    let mut g = STATE.lock();
    loop {
        if super::shutting_down() {
            return;
        }
        let back = std::mem::take(&mut g.back);
        let (rings, staging) = (few_rings(&g), short_staging(&g));
        let ty = g.ty.filter(|_| short(&g));
        let block_ty = g.block_ty.filter(|_| block_short(&g));
        if back.is_empty() && !rings && !staging && ty.is_none() && block_ty.is_none() {
            WAKE.wait(&mut g);
            continue;
        }
        let bare = [g.bare, g.no_ring].iter().flatten().any(|t| t.elapsed() >= BARE);
        let first = first_fill(COUNTS[2].load(Relaxed), wanted() as u64, staging, super::tune::ring_stock() == 0 || !super::tune::stock_holds(), COUNTS[4].load(Relaxed));
        drop(g);
        if back.is_empty() && !first && !bare && !apart() && !large_free() {
            COUNTS[8].fetch_add(1, Relaxed);
            std::thread::sleep(LOOK);
            g = STATE.lock();
            continue;
        }
        for m in back {
            unsafe { ctx().device.free_tracked(m, None) };
            gvk::SYSTEM_STATS[0].fetch_sub(piece(), Relaxed);
            gvk::SYSTEM_COUNT.fetch_sub(1, Relaxed);
            COUNTS[3].fetch_add(1, Relaxed);
        }
        if staging {
            let t0 = std::time::Instant::now();
            if !super::stagesupply::add() {
                STATE.lock().denied = Some(std::time::Instant::now());
            }
            COUNTS[6].fetch_max(t0.elapsed().as_nanos() as u64, Relaxed);
        }
        if rings {
            let t0 = std::time::Instant::now();
            let made = super::segreserve::rings(RINGS);
            COUNTS[6].fetch_max(t0.elapsed().as_nanos() as u64, Relaxed);
            let mut g = STATE.lock();
            if made.is_empty() {
                COUNTS[5].fetch_add(1, Relaxed);
                g.denied = Some(std::time::Instant::now());
            } else {
                COUNTS[4].fetch_add(made.len() as u64, Relaxed);
                g.no_ring = None;
                g.rings.extend(made);
            }
        }
        let made = ty.map(|ty| {
            let t0 = std::time::Instant::now();
            let m = ctx().system_alloc(1 << ty, piece(), false);
            COUNTS[6].fetch_max(t0.elapsed().as_nanos() as u64, Relaxed);
            m
        });
        let block = block_ty.map(|ty| {
            let t0 = std::time::Instant::now();
            let m = ctx().system_alloc_for(gvk::limit::Class::Mirror, 1 << ty, block_bytes(), true);
            COUNTS[6].fetch_max(t0.elapsed().as_nanos() as u64, Relaxed);
            m
        });
        g = STATE.lock();
        match block {
            Some(Some((memory, ty))) => {
                let now = gvk::SYSTEM_STATS[0].fetch_add(block_bytes(), Relaxed) + block_bytes();
                gvk::SYSTEM_PEAK.fetch_max(now, Relaxed);
                gvk::SYSTEM_COUNT.fetch_add(1, Relaxed);
                g.blocks.push((ty, memory));
                (g.denied, g.bare) = (None, None);
            }
            Some(None) => {
                COUNTS[5].fetch_add(1, Relaxed);
                g.denied = Some(std::time::Instant::now());
            }
            None => {}
        }
        match made {
            Some(Some((memory, ty))) => {
                let now = gvk::SYSTEM_STATS[0].fetch_add(piece(), Relaxed) + piece();
                gvk::SYSTEM_PEAK.fetch_max(now, Relaxed);
                gvk::SYSTEM_COUNT.fetch_add(1, Relaxed);
                COUNTS[2].fetch_add(1, Relaxed);
                (g.denied, g.bare) = (None, None);
                g.ready.push((ty, memory));
            }
            Some(None) => {
                COUNTS[5].fetch_add(1, Relaxed);
                g.denied = Some(std::time::Instant::now());
            }
            None => {}
        }
    }
}

/// Status line part.
pub(super) fn status() -> String {
    let g = STATE.lock();
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if wanted() == 0 && c(2) == 0 {
        return String::new();
    }
    let used: u64 = g.pieces.iter().flatten().map(|s| s.used).sum();
    format!(
        "\n      system memory in stock (`tune system_stock` {}): images took {} ranges, none ready for {}; {} pieces of {} MiB in use ({} MiB of them), {} ready, {} allocated, {} given back; rings made ahead {}, taken ready {}, none ready for {}; refused {}; the stock's thread waited {:.1} ms at most for one, held back at {} looks for want of large free blocks; moves out put off {}; the mirror's blocks taken ready {}, none ready for {}; system memory asked for by other threads {} times, {:.1} ms in all, the longest {:.1} ms, {} of 5 ms or more{}",
        wanted(), c(0), c(1), g.pieces.iter().flatten().count(), piece() >> 20, used >> 20, g.ready.len(), c(2), c(3), c(4), c(11), c(12), c(5), c(6) as f64 / 1e6, c(8), c(7), c(9), c(10), ASKED[0].load(Relaxed), ASKED[1].load(Relaxed) as f64 / 1e6, ASKED[2].load(Relaxed) as f64 / 1e6, ASKED[3].load(Relaxed), super::stagesupply::status()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn with(ready: &[(u32, u64)]) -> State {
        let ready = ready.iter().map(|&(ty, m)| (ty, vk::DeviceMemory::from_raw(m))).collect();
        State { pieces: Vec::new(), ready, ty: None, back: Vec::new(), rings: Vec::new(), no_ring: None, helper: false, begun: false, denied: None, bare: None, block_ty: None, blocks: Vec::new() }
    }

    #[test]
    fn only_blocks_of_2_mib_and_more_count_as_large() {
        let t = "Node 0, zone      DMA      1 1 1 1 1 1 1 1 1 1 2\nNode 0, zone   Normal   5000 900 80 7 6 5 4 3 2 3 0\n";
        assert_eq!(large_blocks(t, false), (2 << 20) + 2 * (4 << 20) + 3 * (2 << 20));
        assert_eq!(large_blocks(t, true), 3 * (2 << 20));
        // (A machine without an ordinary zone: what there is counts.)
        assert_eq!(large_blocks(t.lines().next().unwrap(), true), (2 << 20) + 2 * (4 << 20));
        assert_eq!(large_blocks("", true), 0);
    }

    #[test]
    fn only_the_first_filling_asks_whatever_the_kernel_has() {
        assert!(first_fill(3, 4, false, false, 0) && first_fill(9, 4, true, false, 0));
        assert!(first_fill(9, 4, false, true, 0) && !first_fill(9, 4, false, true, 1));
        // Rings from a stock of their own: none made here is no sign of a first filling.
        assert!(!first_fill(4, 4, false, false, 0));
    }

    #[test]
    fn the_first_filling_goes_by_free_memory_and_what_is_used_counts() {
        let gib = 1u64 << 30;
        assert_eq!([27, 64, 8, 2, 0].map(|a| first_pieces(a * gib, 1)), [6, 8, 2, 1, 1]);
        assert_eq!([0, 4, 6, 14].map(|used| ready_wanted(6, used, 1)), [6, 2, 1, 1]);
    }

    /// Only the stock's own thread marks its memory: an image that asks the driver itself does not.
    #[test]
    fn no_other_thread_marks_its_memory() {
        assert!(!marks());
        let on = |name: &str| std::thread::Builder::new().name(name.into()).spawn(|| (apart(), marks())).unwrap().join().unwrap();
        let (any, own) = (on("gpu-gfx"), on(THREAD));
        assert!(!any.1 && own.1 == own.0);
    }

    #[test]
    fn images_share_a_piece_and_only_of_their_type() {
        let mut g = with(&[(1, 10), (2, 20)]);
        assert_eq!(place(&mut g, 2, 5 << 20, 1 << 16), Some((0, vk::DeviceMemory::from_raw(20), 0)));
        assert_eq!(place(&mut g, 2, 100, 256), Some((0, vk::DeviceMemory::from_raw(20), 5 << 20)));
        assert_eq!(place(&mut g, 2, 1 << 20, 1 << 16), Some((0, vk::DeviceMemory::from_raw(20), (5 << 20) + (1 << 16))));
        // (No room left for this one, no other piece of the type ready.)
        assert_eq!(place(&mut g, 2, 16 << 20, 1 << 16).map(|p| p.2), Some((6 << 20) + (2 << 16) - (1 << 16)));
        assert_eq!(place(&mut g, 2, 16 << 20, 1 << 16), None);
        assert_eq!(place(&mut g, 1, 16 << 20, 1 << 16), Some((1, vk::DeviceMemory::from_raw(10), 0)));
        assert!(g.ready.is_empty());
    }

    #[test]
    fn an_empty_piece_is_ready_again_or_goes_back() {
        let mut g = with(&[(1, 10), (1, 11)]);
        let a = place(&mut g, 1, PIECE / 2, 1).unwrap();
        let b = place(&mut g, 1, PIECE / 2, 1).unwrap();
        let c = place(&mut g, 1, PIECE / 2, 1).unwrap();
        assert_eq!((a.0, b.0, c.0), (0, 0, 1));
        release(&mut g, 0, a.2, PIECE / 2, 1);
        assert!(g.ready.is_empty() && g.back.is_empty());
        release(&mut g, 0, b.2, PIECE / 2, 1);
        assert_eq!((g.ready.len(), g.back.len()), (1, 0));
        release(&mut g, 1, c.2, PIECE / 2, 1);
        assert_eq!((g.ready.len(), g.back.len()), (1, 1));
        // (Its number serves the next piece.)
        assert_eq!(place(&mut g, 1, 1, 1).map(|p| p.0), Some(0));
    }
}
