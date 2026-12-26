//! Run-time images: a T# that only the program knows when it runs (`ResKind::RuntimeImage`),
//! looked up by the program in a heap of image views instead of the program being refused.
//!
//! One descriptor set (`rdna::translate::RUNTIME_SET`) for every program that has one:
//! binding 0 the directory (a host-visible buffer: open-addressed entries {key, slot, class},
//! then the miss counters, the noted keys and the miss ring), bindings `1 + class` an array of
//! `RUNTIME_HEAP_LEN` sampled views per heap class (update after bind, partially bound; entry 0
//! of each reads zeros).
//!
//! The program looks the T# up; a miss reads zeros and puts the T# in the ring. When a batch
//! completes the ring is read (`completed`); the next command of such a program learns its
//! T#s (`learn`): the image cache's own view of each (the same lookup a bound T# takes, so a
//! target or GPU-written image is that image), a heap slot, and its directory entry, the key
//! written last. A learned image is kept with every later command of such programs
//! (`Bound::images`: ordered after its GPU writers as a bound one is), and resolved again at
//! the first such command of each frame, as bound ones are each frame (O(learned) a frame).
//!
//! S#s the program reads from memory (`Plan::runtime_samplers`) go the same way, heap class
//! `RUNTIME_SAMPLER_CLASS` and their own array (`RUNTIME_SAMPLER_BINDING`, entry 0 the default
//! S#'s sampler): the image cache's sampler of the words, which lives as long as the cache.
//!
//! `DS_RUNTIME_IMAGES=1` turns it on (off by default until its first cases are checked); the
//! device needs descriptor indexing's partially bound, update-after-bind sampled images.
#![cfg_attr(windows, allow(dead_code))]

use super::hal;
use ash::vk;
use parking_lot::Mutex;
use rdna::translate::{
    runtime_heap_class, runtime_image_key, runtime_image_start, ImageDim, NumClass, RUNTIME_DIR_DWORDS, RUNTIME_SAMPLER_BINDING, RUNTIME_SAMPLER_CLASS, RUNTIME_GEN_BINDING, RUNTIME_GEN_SET, RUNTIME_SET, RUNTIME_DIR_ENTRIES, RUNTIME_DIR_HEADER, RUNTIME_DIR_NOTED, RUNTIME_DIR_PROBES, RUNTIME_DIR_RING, RUNTIME_HEAP_LEN, RUNTIME_NOTED, RUNTIME_RING,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Heap classes (`runtime_heap_class`): five dimensions by three number classes.
pub const CLASSES: u32 = 15;

/// Generations kept in the generation buffer (a batch's offset there names its generation): one
/// is used again only after this many more, long after any batch of it completed.
const GENS: u32 = 4096;
/// Bytes between two generations' words (the largest offset alignment a device may ask for).
const GEN_STRIDE: u64 = 256;
/// The class word of an entry no probe takes (a learned T# whose image is gone).
const DEAD: u32 = 0xFF;

/// Asked for (`DS_RUNTIME_IMAGES=1`), read once.
pub fn wanted() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_RUNTIME_IMAGES").ok().as_deref() == Some("1"))
}

/// Asked for and the device has what it needs (`set_supported`, at device creation).
static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// At device creation: whether the features are there and enabled. The analysis then keeps
/// programs with such T#s instead of refusing them.
pub fn set_supported(yes: bool) {
    let on = yes && wanted();
    ON.store(on, Ordering::Relaxed);
    rdna::analysis::set_runtime_images(on);
    if wanted() {
        crate::info!("run-time images: {}", if on { "on" } else { "asked for, but the device lacks partially bound update-after-bind sampled images: off" });
    }
}

/// The dimension and number class of heap class `c` (inverse of `runtime_heap_class`).
pub fn class_shape(c: u32) -> (ImageDim, NumClass) {
    let dim = [ImageDim::D2, ImageDim::D2Array, ImageDim::D3, ImageDim::Cube, ImageDim::CubeArray][(c / 3).min(4) as usize];
    let class = [NumClass::Float, NumClass::Uint, NumClass::Sint][(c % 3) as usize];
    (dim, class)
}

/// The view dimension a heap class's array holds.
fn view_dim(dim: ImageDim) -> hal::ViewDim {
    match dim {
        ImageDim::D2Array => hal::ViewDim::D2Array,
        ImageDim::D3 => hal::ViewDim::D3,
        ImageDim::Cube => hal::ViewDim::Cube,
        ImageDim::CubeArray => hal::ViewDim::CubeArray,
        _ => hal::ViewDim::D2,
    }
}

/// A learned T#: its words and class, the view in its slot and that view's image, its directory entry.
#[derive(Clone, Copy)]
struct Learned {
    words: [u32; 8],
    class: u32,
    view: hal::ImageView,
    image: hal::Image,
    entry: u32,
}

struct Heap {
    /// The layouts of the views' set (`RUNTIME_SET`) and of the generation's (`RUNTIME_GEN_SET`).
    layouts: [vk::DescriptorSetLayout; 2],
    sets: [vk::DescriptorSet; 2],
    dir: *mut u32,
    /// The generation buffer's words (`GEN_STRIDE` apart).
    gens: *mut u32,
    /// The generation of the entries learned last (`learn` gives a command the one its images are of).
    generation: u32,
    /// (key low, key high, class) to its heap slot.
    slots: HashMap<(u32, u32, u32), u32>,
    /// Next free slot of each class (slot 0 is the zero view), and of the samplers last.
    next: [u32; CLASSES as usize + 1],
    /// Whether entry 0 of every class holds its zero view.
    zeros: bool,
    /// The learned T#s ([`Learned`]).
    /// A slot is never used again: a view made again goes to a new one, so no batch that may
    /// still read a slot sees its descriptor change.
    learned: Vec<Learned>,
    /// The learned S#s (each with its slot and entry: a sampler of the same words is the same
    /// for the cache's life, so they are learned once).
    samplers: usize,
    /// Their images as of `frame`, kept with every command of such programs.
    images: Vec<hal::Image>,
    /// The frame whose first such command resolved the learned T#s again.
    frame: u64,
}

// (The mapping is the device's, used under the lock only.)
unsafe impl Send for Heap {}

static HEAP: Mutex<Option<Heap>> = Mutex::new(None);
/// Pipeline layouts made with the heap's set (`note_layout`).
static LAYOUTS: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// T#s read from the ring, not learned yet: (words, class).
static PENDING: Mutex<Vec<([u32; 8], u32)>> = Mutex::new(Vec::new());

/// The images of learned T#s, and those of them the image cache let go of since `learn` last looked.
#[derive(Default)]
struct Kept {
    images: HashSet<u64>,
    gone: HashSet<u64>,
}
static KEPT: Mutex<Option<Kept>> = Mutex::new(None);

/// The image cache lets go of `images` (`exec::bury_images`, before their memory can go back): the
/// next command resolves the T#s that named them anew, in the same frame too.
pub fn gone(images: impl Iterator<Item = hal::Image>) {
    if !on() {
        return;
    }
    if let Some(k) = KEPT.lock().as_mut() {
        k.gone.extend(images.map(hal::AsRaw::as_raw).filter(|i| k.images.contains(i)));
    }
}

/// Counts for the status line: misses the programs noted, ring records read, learned, not
/// learned (no image for the T#, the class full, or a record of a batch still running).
pub static MISSES: AtomicU64 = AtomicU64::new(0);
pub static READ: AtomicU64 = AtomicU64::new(0);
pub static LEARNED: AtomicU64 = AtomicU64::new(0);
pub static FAILED: AtomicU64 = AtomicU64::new(0);
pub static TORN: AtomicU64 = AtomicU64::new(0);
/// Learned views found changed by a frame's resolving (the image made again) and rewritten.
pub static REWRITTEN: AtomicU64 = AtomicU64::new(0);
/// Directory entries made dead (never reused yet: when these and full classes grow, reclaiming
/// them once the completed generation passes theirs is due).
pub static DEAD_ENTRIES: AtomicU64 = AtomicU64::new(0);
/// T#s not learned because their class's slots were all used, or no directory place was free.
pub static FULL: AtomicU64 = AtomicU64::new(0);
/// Commands of such programs, the learned images added to them in all, and the time `learn`
/// took (what keeping every learned image with every command costs).
pub static COMMANDS: AtomicU64 = AtomicU64::new(0);
pub static ADDED: AtomicU64 = AtomicU64::new(0);
pub static LEARN_NS: AtomicU64 = AtomicU64::new(0);

/// The heap's set layouts (sets 1 and 2 of a pipeline layout), made with the heap at first use; None when off or it failed.
pub fn layout() -> Option<[vk::DescriptorSetLayout; 2]> {
    if !on() {
        return None;
    }
    let mut g = HEAP.lock();
    if g.is_none() {
        match make() {
            Ok(h) => *g = Some(h),
            Err(e) => {
                crate::error!("run-time images: the heap could not be made ({e}); programs with them are refused");
                ON.store(false, Ordering::Relaxed);
                rdna::analysis::set_runtime_images(false);
                return None;
            }
        }
    }
    g.as_ref().map(|h| h.layouts)
}

fn make() -> Result<Heap, String> {
    let c = super::vk::ctx();
    unsafe {
        let mut bindings = vec![vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::ALL)];
        let mut flags = vec![vk::DescriptorBindingFlags::empty()];
        // (A new slot is written while batches that bound the set are pending: none of them
        // can take it, by the generations, so the slot is unused while they are.)
        for k in 0..CLASSES {
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(1 + k).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(RUNTIME_HEAP_LEN).stage_flags(vk::ShaderStageFlags::ALL));
            flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING);
        }
        bindings.push(vk::DescriptorSetLayoutBinding::default().binding(RUNTIME_SAMPLER_BINDING).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(RUNTIME_HEAP_LEN).stage_flags(vk::ShaderStageFlags::ALL));
        flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING);
        let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let layout = c
            .device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).bindings(&bindings).push_next(&mut bf), None)
            .map_err(|e| format!("set layout: {e}"))?;
        // (The generation's set: a dynamic buffer may not stand in a layout whose bindings are
        // updated after they are bound.)
        let gen_binding = [vk::DescriptorSetLayoutBinding::default().binding(RUNTIME_GEN_BINDING).descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).descriptor_count(1).stage_flags(vk::ShaderStageFlags::ALL)];
        let gen_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&gen_binding), None).map_err(|e| format!("generation's set layout: {e}"))?;
        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: CLASSES * RUNTIME_HEAP_LEN },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: RUNTIME_HEAP_LEN },
        ];
        let pool = c
            .device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes), None)
            .map_err(|e| format!("pool: {e}"))?;
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[layout])).map_err(|e| format!("set: {e}"))?[0];
        let gen_sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, descriptor_count: 1 }];
        let gen_pool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&gen_sizes), None).map_err(|e| format!("generation's pool: {e}"))?;
        let gen_set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(gen_pool).set_layouts(&[gen_layout])).map_err(|e| format!("generation's set: {e}"))?[0];
        let bytes = 4 * RUNTIME_DIR_DWORDS as u64;
        let (buf, _mem, ptr) = c.host_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        std::ptr::write_bytes(ptr, 0, bytes as usize);
        let info = [vk::DescriptorBufferInfo { buffer: buf, offset: 0, range: bytes }];
        c.device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)], &[]);
        let gbytes = GEN_STRIDE * GENS as u64;
        let (gbuf, _gmem, gptr) = c.host_buffer(gbytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        std::ptr::write_bytes(gptr, 0, gbytes as usize);
        let ginfo = [vk::DescriptorBufferInfo { buffer: gbuf, offset: 0, range: 16 }];
        c.device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(gen_set).dst_binding(RUNTIME_GEN_BINDING).descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).buffer_info(&ginfo)], &[]);
        crate::info!("run-time images: heap of {CLASSES} classes x {RUNTIME_HEAP_LEN} views, directory of {RUNTIME_DIR_ENTRIES} entries ({} KiB)", bytes / 1024);
        Ok(Heap { layouts: [layout, gen_layout], sets: [set, gen_set], dir: ptr as *mut u32, gens: gptr as *mut u32, generation: 0, slots: HashMap::new(), next: [1; CLASSES as usize + 1], zeros: false, learned: Vec::new(), samplers: 0, images: Vec::new(), frame: u64::MAX })
    }
}

/// A pipeline layout made with the heap's sets (`layout`) as sets 1 and 2.
pub fn note_layout(l: vk::PipelineLayout) {
    use ash::vk::Handle;
    LAYOUTS.lock().get_or_insert_with(HashSet::new).insert(l.as_raw());
}

/// The generation a command of these stages binds: the oldest of those `learn` gave them. Every
/// stage keeps the images of its own, so what the oldest one's entries name is kept with the
/// command. 0, whose entries are none, where no stage has one.
pub fn oldest(stages: impl Iterator<Item = Option<u32>>) -> u32 {
    stages.flatten().min().unwrap_or(0)
}

/// Binds the heap's sets where `layout` has them (after the command's own set 0). `generation`:
/// the one `learn` gave with the images kept with the command (`oldest`), never the heap's own at
/// this time: another recorder may have learned since, and what it learned is not kept with, nor
/// ordered before, this command.
pub fn bind(cmd: hal::CmdBuffer, at: hal::BindPoint, layout: hal::PipelineLayout, generation: u32) {
    use ash::vk::Handle;
    if !on() || !LAYOUTS.lock().as_ref().is_some_and(|s| s.contains(&layout.as_raw())) {
        return;
    }
    let Some(sets) = HEAP.lock().as_ref().map(|h| h.sets) else { return };
    let offset = [(GEN_STRIDE * (generation % GENS) as u64) as u32];
    const { assert!(RUNTIME_GEN_SET == RUNTIME_SET + 1) };
    unsafe { super::vk::ctx().device.cmd_bind_descriptor_sets(cmd, match at {
        hal::BindPoint::Graphics => vk::PipelineBindPoint::GRAPHICS,
        hal::BindPoint::Compute => vk::PipelineBindPoint::COMPUTE,
    }, layout, RUNTIME_SET, &sets, &offset) };
}

/// After a batch completed: the ring's records into the pending list (those whose key is the
/// one noted for them: a record of a batch still running may be half written), the ring and
/// the noted keys cleared (a miss lost to the clearing is noted again).
pub fn completed() {
    if !on() {
        return;
    }
    let g = HEAP.lock();
    let Some(h) = g.as_ref() else { return };
    let d = h.dir;
    let at = |i: u32| unsafe { std::ptr::read_volatile(d.add(i as usize)) };
    let put = |i: u32, v: u32| unsafe { std::ptr::write_volatile(d.add(i as usize), v) };
    let n = at(RUNTIME_DIR_HEADER);
    if n == 0 {
        return;
    }
    MISSES.fetch_add(at(RUNTIME_DIR_HEADER + 1) as u64, Ordering::Relaxed);
    let mut got = Vec::new();
    for r in 0..n.min(RUNTIME_RING) {
        let base = RUNTIME_DIR_RING + 12 * r;
        let mut t = [0u32; 8];
        for (k, w) in t.iter_mut().enumerate() {
            *w = at(base + k as u32);
        }
        let class = at(base + 8);
        let key = runtime_image_key(&t);
        let m = runtime_image_start(key) >> (RUNTIME_DIR_ENTRIES.trailing_zeros() - RUNTIME_NOTED.trailing_zeros());
        let noted = (at(RUNTIME_DIR_NOTED + 2 * m), at(RUNTIME_DIR_NOTED + 2 * m + 1));
        if noted != key || (class >= CLASSES && class != RUNTIME_SAMPLER_CLASS) {
            TORN.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        got.push((t, class));
    }
    for i in RUNTIME_DIR_NOTED..RUNTIME_DIR_RING {
        put(i, 0);
    }
    put(RUNTIME_DIR_HEADER + 1, 0);
    std::sync::atomic::fence(Ordering::Release);
    put(RUNTIME_DIR_HEADER, 0);
    drop(g);
    READ.fetch_add(got.len() as u64, Ordering::Relaxed);
    let mut p = PENDING.lock();
    for x in got {
        if !p.contains(&x) {
            p.push(x);
        }
    }
}

/// Learns the pending T#s (the image cache's views of them, a slot and a directory entry each)
/// and adds every learned image to `images` (the command's, prepared as bound ones are). Returns
/// the generation those images are of: what the command binds (`bind`).
pub fn learn(im: &mut super::images::Images, frame: u64, images: &mut Vec<hal::Image>) -> Result<u32, String> {
    if !on() {
        return Ok(0);
    }
    let t0 = std::time::Instant::now();
    let r = learn_timed(im, frame, images);
    LEARN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    COMMANDS.fetch_add(1, Ordering::Relaxed);
    r
}

fn learn_timed(im: &mut super::images::Images, frame: u64, images: &mut Vec<hal::Image>) -> Result<u32, String> {
    let pending = std::mem::take(&mut *PENDING.lock());
    let mut g = HEAP.lock();
    let Some(h) = g.as_mut() else { return Ok(0) };
    let dev = &super::vk::ctx().device;
    let write = |h: &Heap, class: u32, slot: u32, view: hal::ImageView| {
        let info = [hal::image_binding(view)];
        unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.sets[0]).dst_binding(1 + class).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
    };
    let write_sampler = |h: &Heap, slot: u32, s: hal::Sampler| {
        let info = [hal::sampler_binding(s)];
        unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.sets[0]).dst_binding(RUNTIME_SAMPLER_BINDING).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&info)], &[]) };
    };
    if !h.zeros {
        for c in 0..CLASSES {
            let view = im.dummy_view(class_shape(c))?;
            write(h, c, 0, view);
        }
        write_sampler(h, 0, im.sampler(rdna::analysis::DEFAULT_SAMPLER, false)?);
        h.zeros = true;
    }
    // Entries made now get the next generation: batches already recorded don't take them.
    let generation = h.generation + 1;
    let mut made = false;
    // Once a frame, every learned T# resolved again as a bound one is each frame: CPU writes
    // uploaded, the image kept from eviction; within a frame those whose image the cache let go of
    // (`gone`): its memory goes back once the work submitted by then is done, and this command is
    // not among it. One whose view changed (the image made again) or that has none now: its entry
    // dead at once, and a new view goes to a new slot and entry. (Told by the image too: a view
    // made after another went may have its handle. Resolving may itself let an image go: again
    // then, a few times at most.)
    for _ in 0..4 {
        let gone = KEPT.lock().as_mut().map(|k| std::mem::take(&mut k.gone)).unwrap_or_default();
        if h.frame == frame && gone.is_empty() {
            break;
        }
        let all = h.frame != frame;
        h.frame = frame;
        for l in std::mem::take(&mut h.learned) {
            let lost = gone.contains(&hal::AsRaw::as_raw(l.image));
            if !all && !lost {
                h.learned.push(l);
                continue;
            }
            let (dim, _) = class_shape(l.class);
            let got = im.view_as(&super::desc::Tsharp::decode(&l.words), false, frame, Some(view_dim(dim)));
            if !lost && got.as_ref().is_ok_and(|&(view, image)| (view, image) == (l.view, l.image)) {
                h.learned.push(l);
                continue;
            }
            kill_entry(h.dir, l.entry);
            let key = runtime_image_key(&l.words);
            h.slots.remove(&(key.0, key.1, l.class));
            match got {
                Ok((view, image)) => match place(h, &l.words, l.class) {
                    Some((slot, entry)) => {
                        write(h, l.class, slot, view);
                        put_entry(h.dir, entry, key, slot, l.class, generation);
                        // (Known to `gone` at once: a T# resolved later in this pass may let it go.)
                        if let Some(k) = KEPT.lock().as_mut() {
                            k.images.insert(hal::AsRaw::as_raw(image));
                        }
                        h.learned.push(Learned { view, image, entry, ..l });
                        h.slots.insert((key.0, key.1, l.class), slot);
                        made = true;
                        REWRITTEN.fetch_add(1, Ordering::Relaxed);
                    }
                    None => {
                        FAILED.fetch_add(1, Ordering::Relaxed);
                    }
                },
                // (No image for it now: it misses, reads zeros, and is learned again when there is one.)
                Err(e) => note_failure(&l.words, l.class, &e),
            }
        }
        h.images = h.learned.iter().map(|l| l.image).collect();
        note_kept(h);
    }
    for (t, class) in pending {
        let key = runtime_image_key(&t);
        if h.slots.contains_key(&(key.0, key.1, class)) {
            continue;
        }
        if class == RUNTIME_SAMPLER_CLASS {
            let s = match im.sampler([t[0], t[1], t[2], t[3]], false) {
                Ok(s) => s,
                Err(e) => {
                    FAILED.fetch_add(1, Ordering::Relaxed);
                    note_failure(&t, class, &e);
                    continue;
                }
            };
            let Some((slot, e)) = place(h, &t, class) else {
                FAILED.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            write_sampler(h, slot, s);
            put_entry(h.dir, e, key, slot, class, generation);
            h.slots.insert((key.0, key.1, class), slot);
            h.samplers += 1;
            made = true;
            LEARNED.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let ts = super::desc::Tsharp::decode(&t);
        let (dim, _) = class_shape(class);
        let (view, image) = match im.view_as(&ts, false, frame, Some(view_dim(dim))) {
            Ok(v) => v,
            Err(e) => {
                FAILED.fetch_add(1, Ordering::Relaxed);
                note_failure(&t, class, &e);
                continue;
            }
        };
        let Some((slot, e)) = place(h, &t, class) else {
            FAILED.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        write(h, class, slot, view);
        put_entry(h.dir, e, key, slot, class, generation);
        h.slots.insert((key.0, key.1, class), slot);
        h.learned.push(Learned { words: t, class, view, image, entry: e });
        h.images.push(image);
        note_kept(h);
        made = true;
        LEARNED.fetch_add(1, Ordering::Relaxed);
    }
    // The new generation, for the batches recorded from now on (this command's included).
    if made {
        unsafe { std::ptr::write_volatile(h.gens.add(((generation % GENS) as u64 * GEN_STRIDE / 4) as usize), generation) };
        std::sync::atomic::fence(Ordering::Release);
        h.generation = generation;
    }
    images.extend_from_slice(&h.images);
    ADDED.fetch_add(h.images.len() as u64, Ordering::Relaxed);
    Ok(h.generation)
}

/// The learned images as `gone` is to know them.
fn note_kept(h: &Heap) {
    KEPT.lock().get_or_insert_with(Kept::default).images = h.images.iter().map(|&i| hal::AsRaw::as_raw(i)).collect();
}

/// A new slot of `class` and a free directory entry within the probes the programs make for the
/// T#'s key; None when the class is full or no entry is free.
fn place(h: &mut Heap, t: &[u32; 8], class: u32) -> Option<(u32, u32)> {
    let i = if class == RUNTIME_SAMPLER_CLASS { CLASSES as usize } else { class as usize };
    let slot = h.next[i];
    if slot >= RUNTIME_HEAP_LEN {
        FULL.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let start = runtime_image_start(runtime_image_key(t));
    let Some(e) = (0..RUNTIME_DIR_PROBES).map(|p| (start + p) & (RUNTIME_DIR_ENTRIES - 1)).find(|&e| free_entry(h.dir, e)) else {
        FULL.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    h.next[i] = slot + 1;
    Some((slot, e))
}

/// Whether directory entry `e` is free: never written (dead ones keep their key and stay taken,
/// so a probe of a batch that saw them alive still finds what it found).
fn free_entry(dir: *mut u32, e: u32) -> bool {
    let at = 4 * e as usize;
    unsafe { std::ptr::read_volatile(dir.add(at)) == 0 && std::ptr::read_volatile(dir.add(at + 1)) == 0 }
}

/// Writes directory entry `e`: slot and class with its generation first, the key last (a
/// program that sees the key sees its slot and class).
fn put_entry(dir: *mut u32, e: u32, key: (u32, u32), slot: u32, class: u32, generation: u32) {
    let at = 4 * e as usize;
    unsafe {
        std::ptr::write_volatile(dir.add(at + 2), slot);
        std::ptr::write_volatile(dir.add(at + 3), class | generation << 8);
        std::sync::atomic::fence(Ordering::Release);
        std::ptr::write_volatile(dir.add(at + 1), key.1);
        std::ptr::write_volatile(dir.add(at), key.0);
    }
}

/// Makes entry `e` one no probe takes (its slot keeps its view: a batch recorded before may
/// still read it, and the image it holds keeps it alive). It takes effect at once, also for
/// batches still running: their later reads of that image find no entry and give zeros, black
/// for up to a frame where an image was made again.
fn kill_entry(dir: *mut u32, e: u32) {
    DEAD_ENTRIES.fetch_add(1, Ordering::Relaxed);
    unsafe { std::ptr::write_volatile(dir.add(4 * e as usize + 3), DEAD) };
}

/// The first few T#s not learned, with why.
fn note_failure(t: &[u32; 8], class: u32, e: &str) {
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if SHOWN.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::warn!("run-time images: T# {t:08x?} (class {class}) not learned: {e}");
    }
}

/// The status line ("" before any miss).
pub fn line() -> String {
    let m = MISSES.load(Ordering::Relaxed);
    if !on() || m == 0 {
        return String::new();
    }
    let (used, samplers) = HEAP.lock().as_ref().map_or((0, 0), |h| (h.next.iter().map(|n| n - 1).sum::<u32>() - h.samplers as u32, h.samplers));
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    format!(
        "    run-time images: {m} misses noted, {} read, {} learned, {} not learned ({} for a full class or directory), {} records torn or noted over by another T#, {} views made again, {} dead entries; {used} views and {samplers} samplers in the heap; {} commands, {:.1} learned images and {:.1} us of learning a command\n",
        n(&READ),
        n(&LEARNED),
        n(&FAILED),
        n(&FULL),
        n(&TORN),
        n(&REWRITTEN),
        n(&DEAD_ENTRIES),
        n(&COMMANDS),
        n(&ADDED) as f64 / n(&COMMANDS).max(1) as f64,
        n(&LEARN_NS) as f64 / 1000.0 / n(&COMMANDS).max(1) as f64
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_round_trip() {
        for c in 0..CLASSES {
            let (d, n) = class_shape(c);
            assert_eq!(runtime_heap_class(d, n), c);
        }
    }

    #[test]
    fn an_entry_is_found_by_the_programs_probe_once_its_key_is_written() {
        let mut dir = vec![0u32; RUNTIME_DIR_DWORDS as usize];
        let t = [0x1234_5600, 0x0010_0011, 0x00ff_c0ff, 0x9000_0fac, 0, 0x0070_0000, 0, 0];
        let key = runtime_image_key(&t);
        let e = runtime_image_start(key);
        put_entry(dir.as_mut_ptr(), e, key, 7, 3, 5);
        // (The program's probe: entries from the start, matching key and class, not newer than
        // the batch's generation.)
        let probe = |dir: &[u32], batch: u32| {
            (0..RUNTIME_DIR_PROBES).map(|p| (e + p) & (RUNTIME_DIR_ENTRIES - 1)).find(|&x| {
                let a = 4 * x as usize;
                (dir[a], dir[a + 1], dir[a + 3] & 0xFF) == (key.0, key.1, 3) && dir[a + 3] >> 8 <= batch
            })
        };
        assert_eq!(probe(&dir, 5).map(|x| dir[4 * x as usize + 2]), Some(7));
        // A batch recorded before the entry's generation doesn't take it.
        assert_eq!(probe(&dir, 4), None);
        // Two recorders: the first learned up to generation 4, then the second learned this entry
        // as 5, then the first binds. It binds what it was given, and does not see the entry.
        assert_eq!(probe(&dir, oldest([Some(4)].into_iter())), None);
        // Two stages, one prepared before and one after it: the older one's.
        assert_eq!(probe(&dir, oldest([Some(5), None, Some(4)].into_iter())), None);
        assert_eq!(oldest([None, None].into_iter()), 0);
        // A dead entry is taken by none, and its place stays taken.
        kill_entry(dir.as_mut_ptr(), e);
        assert_eq!(probe(&dir, 9), None);
        assert!(!free_entry(dir.as_mut_ptr(), e));
    }
}
