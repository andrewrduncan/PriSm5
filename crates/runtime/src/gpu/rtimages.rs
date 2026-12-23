//! Run-time images: a T# that only the program knows when it runs (`ResKind::RuntimeImage`),
//! looked up by the program in a heap of image views instead of the program being refused.
//! Design and R2's review: overhaul/refs/RUNTIME-IMAGES-DESIGN.md.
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
//! `DS_RUNTIME_IMAGES=1` turns it on (off by default until its first cases are checked); the
//! device needs descriptor indexing's partially bound, update-after-bind sampled images.
#![cfg_attr(windows, allow(dead_code))]

use super::hal;
use ash::vk;
use parking_lot::Mutex;
use rdna::translate::{
    runtime_heap_class, runtime_image_key, runtime_image_start, ImageDim, NumClass, RUNTIME_DIR_DWORDS, RUNTIME_DIR_ENTRIES, RUNTIME_DIR_HEADER, RUNTIME_DIR_NOTED, RUNTIME_DIR_PROBES, RUNTIME_DIR_RING, RUNTIME_HEAP_LEN, RUNTIME_NOTED, RUNTIME_RING,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Heap classes (`runtime_heap_class`): five dimensions by three number classes.
pub const CLASSES: u32 = 15;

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

struct Heap {
    layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    dir: *mut u32,
    /// (key low, key high, class) to its heap slot.
    slots: HashMap<(u32, u32, u32), u32>,
    /// Next free slot of each class (slot 0 is the zero view).
    next: [u32; CLASSES as usize],
    /// Whether entry 0 of every class holds its zero view.
    zeros: bool,
    /// The learned T#s: words, class, slot and the view in the slot.
    learned: Vec<([u32; 8], u32, u32, hal::ImageView)>,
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

/// Counts for the status line: misses the programs noted, ring records read, learned, not
/// learned (no image for the T#, the class full, or a record of a batch still running).
pub static MISSES: AtomicU64 = AtomicU64::new(0);
pub static READ: AtomicU64 = AtomicU64::new(0);
pub static LEARNED: AtomicU64 = AtomicU64::new(0);
pub static FAILED: AtomicU64 = AtomicU64::new(0);
pub static TORN: AtomicU64 = AtomicU64::new(0);
/// Learned views found changed by a frame's resolving (the image made again) and rewritten.
pub static REWRITTEN: AtomicU64 = AtomicU64::new(0);

/// The heap's set layout, made with the heap at first use; None when off or it failed.
pub fn layout() -> Option<vk::DescriptorSetLayout> {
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
    g.as_ref().map(|h| h.layout)
}

fn make() -> Result<Heap, String> {
    let c = super::vk::ctx();
    unsafe {
        let mut bindings = vec![vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::ALL)];
        let mut flags = vec![vk::DescriptorBindingFlags::empty()];
        for k in 0..CLASSES {
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(1 + k).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(RUNTIME_HEAP_LEN).stage_flags(vk::ShaderStageFlags::ALL));
            flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND);
        }
        let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let layout = c
            .device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).bindings(&bindings).push_next(&mut bf), None)
            .map_err(|e| format!("set layout: {e}"))?;
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: CLASSES * RUNTIME_HEAP_LEN }];
        let pool = c
            .device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes), None)
            .map_err(|e| format!("pool: {e}"))?;
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[layout])).map_err(|e| format!("set: {e}"))?[0];
        let bytes = 4 * RUNTIME_DIR_DWORDS as u64;
        let (buf, _mem, ptr) = c.host_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        std::ptr::write_bytes(ptr, 0, bytes as usize);
        let info = [vk::DescriptorBufferInfo { buffer: buf, offset: 0, range: bytes }];
        c.device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)], &[]);
        crate::info!("run-time images: heap of {CLASSES} classes x {RUNTIME_HEAP_LEN} views, directory of {RUNTIME_DIR_ENTRIES} entries ({} KiB)", bytes / 1024);
        Ok(Heap { layout, set, dir: ptr as *mut u32, slots: HashMap::new(), next: [1; CLASSES as usize], zeros: false, learned: Vec::new(), images: Vec::new(), frame: u64::MAX })
    }
}

/// A pipeline layout made with the heap's set (`layout`) as set 1.
pub fn note_layout(l: vk::PipelineLayout) {
    use ash::vk::Handle;
    LAYOUTS.lock().get_or_insert_with(HashSet::new).insert(l.as_raw());
}

/// Binds the heap's set where `layout` has it (after the command's own set 0).
pub fn bind(cmd: hal::CmdBuffer, at: hal::BindPoint, layout: hal::PipelineLayout) {
    use ash::vk::Handle;
    if !on() || !LAYOUTS.lock().as_ref().is_some_and(|s| s.contains(&layout.as_raw())) {
        return;
    }
    let Some(set) = HEAP.lock().as_ref().map(|h| h.set) else { return };
    unsafe { super::vk::ctx().device.cmd_bind_descriptor_sets(cmd, match at {
        hal::BindPoint::Graphics => vk::PipelineBindPoint::GRAPHICS,
        hal::BindPoint::Compute => vk::PipelineBindPoint::COMPUTE,
    }, layout, rdna::translate::RUNTIME_SET, &[set], &[]) };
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
        if noted != key || class >= CLASSES {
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
/// and adds every learned image to `images` (the command's, prepared as bound ones are).
pub fn learn(im: &mut super::images::Images, frame: u64, images: &mut Vec<hal::Image>) -> Result<(), String> {
    if !on() {
        return Ok(());
    }
    let pending = std::mem::take(&mut *PENDING.lock());
    let mut g = HEAP.lock();
    let Some(h) = g.as_mut() else { return Ok(()) };
    let dev = &super::vk::ctx().device;
    if !h.zeros {
        for c in 0..CLASSES {
            let view = im.dummy_view(class_shape(c))?;
            let info = [hal::image_binding(view)];
            unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.set).dst_binding(1 + c).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
        }
        h.zeros = true;
    }
    // Once a frame, every learned T# resolved again as a bound one is each frame: CPU writes
    // uploaded, the image kept from eviction, and a slot whose image was made again rewritten.
    if h.frame != frame {
        h.frame = frame;
        h.images.clear();
        for k in 0..h.learned.len() {
            let (t, class, slot, old) = h.learned[k];
            let (dim, _) = class_shape(class);
            match im.view_as(&super::desc::Tsharp::decode(&t), false, frame, Some(view_dim(dim))) {
                Ok((view, image)) => {
                    if view != old {
                        let info = [hal::image_binding(view)];
                        unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.set).dst_binding(1 + class).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
                        h.learned[k].3 = view;
                        REWRITTEN.fetch_add(1, Ordering::Relaxed);
                    }
                    h.images.push(image);
                }
                // (No image for it now: its slot reads zeros.)
                Err(e) => {
                    let zero = im.dummy_view(class_shape(class))?;
                    if zero != old {
                        let info = [hal::image_binding(zero)];
                        unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.set).dst_binding(1 + class).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
                        h.learned[k].3 = zero;
                        note_failure(&t, class, &e);
                    }
                }
            }
        }
    }
    for (t, class) in pending {
        let key = runtime_image_key(&t);
        if h.slots.contains_key(&(key.0, key.1, class)) {
            continue;
        }
        let slot = h.next[class as usize];
        if slot >= RUNTIME_HEAP_LEN {
            FAILED.fetch_add(1, Ordering::Relaxed);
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
        // A directory entry within the probes the programs make; none free: not learned.
        let start = runtime_image_start(key);
        let Some(e) = (0..RUNTIME_DIR_PROBES).map(|p| (start + p) & (RUNTIME_DIR_ENTRIES - 1)).find(|&e| unsafe { std::ptr::read_volatile(h.dir.add(4 * e as usize)) } == 0 && unsafe { std::ptr::read_volatile(h.dir.add(4 * e as usize + 1)) } == 0) else {
            FAILED.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let info = [hal::image_binding(view)];
        unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.set).dst_binding(1 + class).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
        write_entry(h.dir, e, key, slot, class);
        h.next[class as usize] = slot + 1;
        h.slots.insert((key.0, key.1, class), slot);
        h.learned.push((t, class, slot, view));
        h.images.push(image);
        LEARNED.fetch_add(1, Ordering::Relaxed);
    }
    images.extend_from_slice(&h.images);
    Ok(())
}

/// Writes directory entry `e`: slot and class first, the key last (a program that sees the
/// key sees its slot and class).
fn write_entry(dir: *mut u32, e: u32, key: (u32, u32), slot: u32, class: u32) {
    let at = 4 * e as usize;
    unsafe {
        std::ptr::write_volatile(dir.add(at + 2), slot);
        std::ptr::write_volatile(dir.add(at + 3), class);
        std::sync::atomic::fence(Ordering::Release);
        std::ptr::write_volatile(dir.add(at + 1), key.1);
        std::ptr::write_volatile(dir.add(at), key.0);
    }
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
    let used: u32 = HEAP.lock().as_ref().map_or(0, |h| h.next.iter().map(|n| n - 1).sum());
    format!(
        "    run-time images: {m} misses noted, {} read, {} learned, {} not learned, {} records torn, {} views made again; {used} views in the heap\n",
        READ.load(Ordering::Relaxed),
        LEARNED.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
        TORN.load(Ordering::Relaxed),
        REWRITTEN.load(Ordering::Relaxed)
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
        write_entry(dir.as_mut_ptr(), e, key, 7, 3);
        // (The program's probe: entries from the start, matching key and class.)
        let found = (0..RUNTIME_DIR_PROBES).map(|p| (e + p) & (RUNTIME_DIR_ENTRIES - 1)).find(|&x| {
            let a = 4 * x as usize;
            (dir[a], dir[a + 1], dir[a + 3]) == (key.0, key.1, 3)
        });
        assert_eq!(found.map(|x| dir[4 * x as usize + 2]), Some(7));
    }
}
