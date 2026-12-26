//! `DS_NAMES_CHECK=1` (diagnosis, default off: then nothing here is installed): whether everything a
//! command buffer names is still there when it is submitted. Noted at the device's own functions,
//! above deferred recording, whatever the batches' bookkeeping says: the buffers, views and samplers
//! pushed or in the sets it binds, its attachments, vertex and index buffers. At vkQueueSubmit2 each
//! must be the object it was when it was named (not destroyed, nor another made under the same
//! handle), its sets' pools not reset since, and the command buffer itself not reset since its end.
//! It says so before the card reads anything. An object destroyed while a command buffer not
//! submitted yet names it, or named once it is gone, is reported there, with the thread and its
//! calls: the driver itself keeps such views at hand while it records. Null descriptors are allowed (`nullDescriptor`): only
//! counted.
//!
//! Counted by binding, no fault by themselves (a program may not read them): null descriptors, and
//! bindings of a bound set nobody wrote since the set was given out.
//!
//! `DS_NAMES_CHECK=2`: the first submission that names something gone is not made; the program ends
//! there, before the card reads anything of it.
//!
//! What it does not see: memory freed under a live object, and addresses handed to programs as
//! numbers.

use ash::vk;
use ash::vk::Handle;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Kind {
    Buffer,
    Image,
    View,
    Sampler,
}

/// An object as it was named: its handle and which of those made under that handle.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Name {
    kind: Kind,
    raw: u64,
    made: u64,
}

#[derive(Default)]
struct Recorded {
    names: HashMap<Name, &'static str>,
    /// Bound sets, with their writes' count then (a set written after it was bound names others).
    sets: HashMap<u64, u64>,
    ended: bool,
    submitted: bool,
}

#[derive(Default)]
struct Set {
    pool: u64,
    names: HashMap<(u32, u32), Name>,
    writes: u64,
    /// Its layout's bindings with their counts, and which elements were written, whatever with.
    bindings: Vec<(u32, u32)>,
    written: std::collections::HashSet<(u32, u32)>,
}

#[derive(Default)]
struct State {
    made: u64,
    /// Live objects: which one under the handle, and a view's image.
    live: HashMap<(Kind, u64), (u64, Option<Name>)>,
    sets: HashMap<u64, Set>,
    cbs: HashMap<u64, Recorded>,
    /// Each pool's command buffers.
    pools: HashMap<u64, Vec<u64>>,
    /// Command buffers freed since from a pool, and given out again by another (`SPARED`).
    former: HashMap<u64, Vec<u64>>,
    /// Each set layout's bindings: (binding, count), without those whose samplers it holds itself.
    layouts: HashMap<u64, Vec<(u32, u32)>>,
    /// Null descriptors by (pushed, binding), and bindings never written in a submitted set.
    nulls: HashMap<(bool, u32), u64>,
    unwritten: HashMap<u32, u64>,
    /// Named though not there (reported by `with`, outside the lock).
    late: Vec<(Name, &'static str)>,
}

impl State {
    fn create(&mut self, kind: Kind, raw: u64, image: Option<u64>) {
        self.made += 1;
        let of = image.map(|i| self.name(Kind::Image, i));
        self.live.insert((kind, raw), (self.made, of));
    }

    /// The command buffer not submitted yet that names it, and as what (None: nobody does).
    fn destroy(&mut self, kind: Kind, raw: u64) -> Option<(u64, &'static str)> {
        let n = self.name(kind, raw);
        self.live.remove(&(kind, raw));
        let in_set = |r: &Recorded| r.sets.keys().any(|s| self.sets.get(s).is_some_and(|s| s.names.values().any(|m| *m == n)));
        self.cbs.iter().filter(|(_, r)| n.made != 0 && !r.submitted).find_map(|(cb, r)| {
            r.names.get(&n).copied().or_else(|| in_set(r).then_some("in a bound set")).map(|what| (*cb, what))
        })
    }

    /// (`made` 0: unknown here, e.g. a swapchain's image; never complained about.)
    fn name(&self, kind: Kind, raw: u64) -> Name {
        Name { kind, raw, made: self.live.get(&(kind, raw)).map_or(0, |l| l.0) }
    }

    fn note(&mut self, cb: u64, kind: Kind, raw: u64, what: &'static str) {
        if raw == 0 {
            NULLS.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let n = self.name(kind, raw);
        if n.made == 0 {
            self.late.push((n, what));
        }
        self.cbs.entry(cb).or_default().names.entry(n).or_insert(what);
    }

    fn begin(&mut self, cb: u64) {
        self.cbs.insert(cb, Recorded::default());
    }

    fn reset(&mut self, cb: u64) {
        self.cbs.remove(&cb);
    }

    fn write_set(&mut self, set: u64, at: (u32, u32), kind: Kind, raw: u64) {
        let n = (raw != 0).then(|| self.name(kind, raw));
        let s = self.sets.entry(set).or_default();
        s.writes += 1;
        match n {
            Some(n) => s.names.insert(at, n),
            None => s.names.remove(&at),
        };
        if raw == 0 {
            NULLS.fetch_add(1, Ordering::Relaxed);
            *self.nulls.entry((false, at.0)).or_default() += 1;
        }
    }

    /// Element `at` of a set is written, of whatever type.
    fn wrote(&mut self, set: u64, at: (u32, u32)) {
        self.sets.entry(set).or_default().written.insert(at);
    }

    /// The bindings of `cb`'s sets with an element nobody wrote.
    fn never_written(&self, cb: u64) -> Vec<u32> {
        let sets = self.cbs.get(&cb).into_iter().flat_map(|r| r.sets.keys()).filter_map(|s| self.sets.get(s));
        sets.flat_map(|s| s.bindings.iter().filter(|(b, n)| (0..*n).any(|i| !s.written.contains(&(*b, i)))).map(|(b, _)| *b)).collect()
    }

    fn bind_set(&mut self, cb: u64, set: u64) {
        let w = self.sets.get(&set).map_or(u64::MAX, |s| s.writes);
        self.cbs.entry(cb).or_default().sets.insert(set, w);
    }

    /// Command buffers made in `pool`: one given out again was freed since, with its pool or
    /// alone, and is no longer the old pool's (a reset of that one leaves it alone).
    fn allocated(&mut self, pool: u64, cbs: &[u64]) {
        for (p, of) in self.pools.iter_mut().filter(|(p, _)| **p != pool) {
            let (gone, kept): (Vec<u64>, Vec<u64>) = of.iter().partition(|c| cbs.contains(c));
            *of = kept;
            self.former.entry(*p).or_default().extend(gone);
        }
        self.pools.entry(pool).or_default().retain(|c| !cbs.contains(c));
        if let Some(of) = self.former.get_mut(&pool) {
            of.retain(|c| !cbs.contains(c));
        }
        cbs.iter().for_each(|c| self.reset(*c));
        self.pools.entry(pool).or_default().extend(cbs);
    }

    /// `pool` is destroyed, its command buffers with it. Its handle may be given out again, and
    /// theirs to other pools: what it had is kept apart (`former`), not the next one's.
    fn pool_gone(&mut self, pool: u64) {
        self.reset_commands(pool);
        let had = self.pools.remove(&pool).unwrap_or_default();
        self.former.entry(pool).or_default().extend(had);
    }

    fn reset_commands(&mut self, pool: u64) {
        let others = self.former.get(&pool).into_iter().flatten();
        let spared = others.filter(|c| self.cbs.get(c).is_some_and(|r| !r.submitted)).count();
        SPARED.fetch_add(spared as u64, Ordering::Relaxed);
        for cb in self.pools.get(&pool).cloned().unwrap_or_default() {
            self.reset(cb);
        }
    }

    fn reset_pool(&mut self, pool: u64) {
        self.sets.retain(|_, s| s.pool != pool);
    }

    /// Why `n` is not what it was when it was named (None: it is).
    fn gone(&self, n: &Name) -> Option<String> {
        let what = |how: &str| Some(format!("{:?} {:#x} {how}", n.kind, n.raw));
        match self.live.get(&(n.kind, n.raw)) {
            _ if n.made == 0 => what("was not there already when it was named").filter(|_| n.kind != Kind::Image),
            None => what("destroyed since"),
            Some(l) if l.0 != n.made => what("destroyed since, another made under its handle"),
            Some((_, Some(i))) => self.gone(i).map(|w| format!("View {:#x}: its {w}", n.raw)),
            Some(_) => None,
        }
    }

    /// What is wrong with `cb` as it is submitted.
    fn check(&self, cb: u64) -> Vec<String> {
        let Some(r) = self.cbs.get(&cb) else { return vec!["the command buffer was reset, or never recorded".into()] };
        let mut out: Vec<String> = Vec::new();
        if !r.ended {
            out.push("the command buffer has no end".into());
        }
        out.extend(r.names.iter().filter_map(|(n, what)| self.gone(n).map(|w| format!("{what}: {w}"))));
        for (set, writes) in &r.sets {
            match self.sets.get(set) {
                None => out.push(format!("a bound set {set:#x}: its pool was reset since")),
                Some(s) if s.writes != *writes => out.push(format!("a bound set {set:#x}: written again since")),
                Some(s) => out.extend(s.names.iter().filter_map(|(at, n)| self.gone(n).map(|w| format!("set {set:#x} binding {}: {w}", at.0)))),
            }
        }
        out
    }
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static NEXT: OnceLock<ash::Device> = OnceLock::new();
/// `DS_NAMES_CHECK=2`.
static ENDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NULLS: AtomicU64 = AtomicU64::new(0);
/// Recorded command buffers, not submitted yet, that a reset of the pool they once came from left
/// alone: each would have been reported as reset had they still counted as that pool's.
static SPARED: AtomicU64 = AtomicU64::new(0);
/// [command buffers checked at their submission, those with something gone].
static CHECKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Objects destroyed while a command buffer not submitted yet named them, or named once gone.
static EARLY: AtomicU64 = AtomicU64::new(0);

/// Faults found so far (tests).
pub fn found() -> u64 {
    CHECKED[1].load(Ordering::Relaxed) + EARLY.load(Ordering::Relaxed)
}

/// The status line ("": off).
pub fn status() -> String {
    let Some(s) = STATE.get() else { return String::new() };
    let c = CHECKED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let by_binding = {
        let s = s.lock();
        let most = |mut v: Vec<(u64, String)>| {
            v.sort_unstable_by(|a, b| b.cmp(a));
            v.iter().take(8).map(|(n, b)| format!("{b}: {n}")).collect::<Vec<_>>().join(", ")
        };
        let nulls = most(s.nulls.iter().map(|((pushed, b), n)| (*n, format!("{}{b}", if *pushed { "pushed " } else { "" }))).collect());
        let unwritten = most(s.unwritten.iter().map(|(b, n)| (*n, b.to_string())).collect());
        format!("    names check, by binding: null descriptors [{nulls}]; never written in a submitted set [{unwritten}]\n")
    };
    by_binding + &format!("    names check (`DS_NAMES_CHECK`): {} command buffers checked at their submission, {} named something gone; {} objects destroyed while named by one not submitted yet, or named once gone; {} null descriptors named; {} waiting command buffers left alone by the reset of a pool they were freed from\n", c[0], c[1], EARLY.load(Ordering::Relaxed), NULLS.load(Ordering::Relaxed), SPARED.load(Ordering::Relaxed))
}

fn with(f: impl FnOnce(&mut State)) {
    let Some(s) = STATE.get() else { return };
    let late = {
        let mut s = s.lock();
        f(&mut s);
        std::mem::take(&mut s.late)
    };
    for (n, what) in late {
        early(format!("{:?} {:#x} is named ({what}) and is not there", n.kind, n.raw));
    }
}

/// Reports a fault where it happens: the thread and its calls (the first ones).
fn early(what: String) {
    if EARLY.fetch_add(1, Ordering::Relaxed) < 12 {
        let t = std::thread::current();
        crate::error!("names check: {what}; on {}:\n{}", t.name().unwrap_or("?"), std::backtrace::Backtrace::force_capture());
    }
}

fn next() -> &'static ash::Device {
    NEXT.get().expect("installed")
}

/// Notes descriptors pushed into `cb` (`Ctx::push_descriptors`: an extension's function).
pub fn pushed(cb: vk::CommandBuffer, writes: &[vk::WriteDescriptorSet<'_>]) {
    if STATE.get().is_some() {
        with(|s| {
            each_named(writes, |w, _, kind, raw| {
                if raw == 0 {
                    *s.nulls.entry((true, w.dst_binding)).or_default() += 1;
                }
                s.note(cb.as_raw(), kind, raw, "a pushed descriptor")
            })
        });
    }
}

/// The objects `writes` name: (write, element, kind, handle).
fn each_named(writes: &[vk::WriteDescriptorSet<'_>], mut f: impl FnMut(&vk::WriteDescriptorSet<'_>, u32, Kind, u64)) {
    use vk::DescriptorType as T;
    for w in writes {
        for i in 0..w.descriptor_count {
            match w.descriptor_type {
                T::UNIFORM_BUFFER | T::STORAGE_BUFFER | T::UNIFORM_BUFFER_DYNAMIC | T::STORAGE_BUFFER_DYNAMIC if !w.p_buffer_info.is_null() => {
                    f(w, i, Kind::Buffer, unsafe { (*w.p_buffer_info.add(i as usize)).buffer }.as_raw());
                }
                T::SAMPLED_IMAGE | T::STORAGE_IMAGE if !w.p_image_info.is_null() => {
                    f(w, i, Kind::View, unsafe { (*w.p_image_info.add(i as usize)).image_view }.as_raw());
                }
                T::SAMPLER if !w.p_image_info.is_null() => f(w, i, Kind::Sampler, unsafe { (*w.p_image_info.add(i as usize)).sampler }.as_raw()),
                _ => {}
            }
        }
    }
}

/// `device` with the functions noted here, everything else as it is (off: `device`).
pub fn install(device: ash::Device) -> ash::Device {
    if !std::env::var("DS_NAMES_CHECK").is_ok_and(|v| matches!(v.trim(), "1" | "2")) {
        return device;
    }
    let _ = NEXT.set(device.clone());
    ENDS.store(std::env::var("DS_NAMES_CHECK").is_ok_and(|v| v.trim() == "2"), Ordering::Relaxed);
    let _ = STATE.set(Mutex::new(State::default()));
    let (mut f0, mut f3) = (device.fp_v1_0().clone(), device.fp_v1_3().clone());
    f0.create_buffer = create_buffer;
    f0.destroy_buffer = destroy_buffer;
    f0.create_image = create_image;
    f0.destroy_image = destroy_image;
    f0.create_image_view = create_image_view;
    f0.destroy_image_view = destroy_image_view;
    f0.create_sampler = create_sampler;
    f0.destroy_sampler = destroy_sampler;
    f0.create_descriptor_set_layout = create_descriptor_set_layout;
    f0.allocate_descriptor_sets = allocate_descriptor_sets;
    f0.reset_descriptor_pool = reset_descriptor_pool;
    f0.update_descriptor_sets = update_descriptor_sets;
    f0.allocate_command_buffers = allocate_command_buffers;
    f0.destroy_command_pool = destroy_command_pool;
    f0.begin_command_buffer = begin_command_buffer;
    f0.end_command_buffer = end_command_buffer;
    f0.reset_command_buffer = reset_command_buffer;
    f0.reset_command_pool = reset_command_pool;
    f0.cmd_bind_descriptor_sets = cmd_bind_descriptor_sets;
    f0.cmd_bind_index_buffer = cmd_bind_index_buffer;
    f0.cmd_bind_vertex_buffers = cmd_bind_vertex_buffers;
    f3.cmd_begin_rendering = cmd_begin_rendering;
    f3.queue_submit2 = queue_submit2;
    crate::info!("Vulkan: what command buffers name is checked at their submission (DS_NAMES_CHECK=1)");
    ash::Device::from_parts_1_3(device.handle(), f0, device.fp_v1_1().clone(), device.fp_v1_2().clone(), f3)
}

type Alloc<'a> = *const vk::AllocationCallbacks<'a>;

macro_rules! object {
    ($create:ident, $destroy:ident, $info:ident, $ty:ident, $kind:expr, $image:expr) => {
        unsafe extern "system" fn $create(d: vk::Device, i: *const vk::$info<'_>, a: Alloc<'_>, out: *mut vk::$ty) -> vk::Result {
            let r = unsafe { (next().fp_v1_0().$create)(d, i, a, out) };
            if r == vk::Result::SUCCESS {
                let image: fn(&vk::$info<'_>) -> Option<u64> = $image;
                with(|s| unsafe { s.create($kind, (*out).as_raw(), image(&*i)) });
            }
            r
        }
        // (Noted before the driver may give the handle to another.)
        unsafe extern "system" fn $destroy(d: vk::Device, o: vk::$ty, a: Alloc<'_>) {
            let mut named = None;
            with(|s| named = s.destroy($kind, o.as_raw()));
            if let Some((cb, what)) = named {
                early(format!("{:?} {:#x} is destroyed while command buffer {cb:#x}, not submitted yet, names it ({what})", $kind, o.as_raw()));
            }
            unsafe { (next().fp_v1_0().$destroy)(d, o, a) }
        }
    };
}
object!(create_buffer, destroy_buffer, BufferCreateInfo, Buffer, Kind::Buffer, |_| None);
object!(create_image, destroy_image, ImageCreateInfo, Image, Kind::Image, |_| None);
object!(create_image_view, destroy_image_view, ImageViewCreateInfo, ImageView, Kind::View, |i| Some(i.image.as_raw()));
object!(create_sampler, destroy_sampler, SamplerCreateInfo, Sampler, Kind::Sampler, |_| None);

// (A layout's handle given out again replaces what was known of the old one.)
unsafe extern "system" fn create_descriptor_set_layout(d: vk::Device, i: *const vk::DescriptorSetLayoutCreateInfo<'_>, a: Alloc<'_>, out: *mut vk::DescriptorSetLayout) -> vk::Result {
    let r = unsafe { (next().fp_v1_0().create_descriptor_set_layout)(d, i, a, out) };
    if r == vk::Result::SUCCESS {
        with(|s| unsafe {
            let all = (0..(*i).binding_count as usize).map(|k| &*(*i).p_bindings.add(k));
            let bindings = all.filter(|b| b.p_immutable_samplers.is_null()).map(|b| (b.binding, b.descriptor_count)).collect();
            s.layouts.insert((*out).as_raw(), bindings);
        });
    }
    r
}

unsafe extern "system" fn allocate_descriptor_sets(d: vk::Device, i: *const vk::DescriptorSetAllocateInfo<'_>, out: *mut vk::DescriptorSet) -> vk::Result {
    let r = unsafe { (next().fp_v1_0().allocate_descriptor_sets)(d, i, out) };
    if r == vk::Result::SUCCESS {
        with(|s| unsafe {
            for k in 0..(*i).descriptor_set_count as usize {
                let bindings = s.layouts.get(&(*(*i).p_set_layouts.add(k)).as_raw()).cloned().unwrap_or_default();
                s.sets.insert((*out.add(k)).as_raw(), Set { pool: (*i).descriptor_pool.as_raw(), bindings, ..Default::default() });
            }
        });
    }
    r
}

unsafe extern "system" fn reset_descriptor_pool(d: vk::Device, p: vk::DescriptorPool, f: vk::DescriptorPoolResetFlags) -> vk::Result {
    with(|s| s.reset_pool(p.as_raw()));
    unsafe { (next().fp_v1_0().reset_descriptor_pool)(d, p, f) }
}

unsafe extern "system" fn update_descriptor_sets(d: vk::Device, n: u32, w: *const vk::WriteDescriptorSet<'_>, cn: u32, c: *const vk::CopyDescriptorSet<'_>) {
    if n > 0 {
        let list = unsafe { std::slice::from_raw_parts(w, n as usize) };
        with(|s| {
            for w in list {
                (0..w.descriptor_count).for_each(|i| s.wrote(w.dst_set.as_raw(), (w.dst_binding, w.dst_array_element + i)));
            }
            each_named(list, |w, i, kind, raw| s.write_set(w.dst_set.as_raw(), (w.dst_binding, w.dst_array_element + i), kind, raw))
        });
    }
    if cn > 0 {
        let list = unsafe { std::slice::from_raw_parts(c, cn as usize) };
        with(|s| {
            for c in list {
                (0..c.descriptor_count).for_each(|i| s.wrote(c.dst_set.as_raw(), (c.dst_binding, c.dst_array_element + i)));
            }
        });
    }
    unsafe { (next().fp_v1_0().update_descriptor_sets)(d, n, w, cn, c) }
}

unsafe extern "system" fn allocate_command_buffers(d: vk::Device, i: *const vk::CommandBufferAllocateInfo<'_>, out: *mut vk::CommandBuffer) -> vk::Result {
    let r = unsafe { (next().fp_v1_0().allocate_command_buffers)(d, i, out) };
    if r == vk::Result::SUCCESS {
        with(|s| unsafe {
            let cbs: Vec<u64> = (0..(*i).command_buffer_count as usize).map(|k| (*out.add(k)).as_raw()).collect();
            s.allocated((*i).command_pool.as_raw(), &cbs);
        });
    }
    r
}

// (Noted before the driver may give its handle, or its command buffers', to another.)
unsafe extern "system" fn destroy_command_pool(d: vk::Device, p: vk::CommandPool, a: Alloc<'_>) {
    with(|s| {
        s.pool_gone(p.as_raw());
    });
    unsafe { (next().fp_v1_0().destroy_command_pool)(d, p, a) }
}

unsafe extern "system" fn begin_command_buffer(cb: vk::CommandBuffer, i: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    with(|s| s.begin(cb.as_raw()));
    unsafe { (next().fp_v1_0().begin_command_buffer)(cb, i) }
}

unsafe extern "system" fn end_command_buffer(cb: vk::CommandBuffer) -> vk::Result {
    with(|s| s.cbs.entry(cb.as_raw()).or_default().ended = true);
    unsafe { (next().fp_v1_0().end_command_buffer)(cb) }
}

unsafe extern "system" fn reset_command_buffer(cb: vk::CommandBuffer, f: vk::CommandBufferResetFlags) -> vk::Result {
    with(|s| s.reset(cb.as_raw()));
    unsafe { (next().fp_v1_0().reset_command_buffer)(cb, f) }
}

unsafe extern "system" fn reset_command_pool(d: vk::Device, p: vk::CommandPool, f: vk::CommandPoolResetFlags) -> vk::Result {
    with(|s| s.reset_commands(p.as_raw()));
    unsafe { (next().fp_v1_0().reset_command_pool)(d, p, f) }
}

unsafe extern "system" fn cmd_bind_descriptor_sets(cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, l: vk::PipelineLayout, first: u32, n: u32, sets: *const vk::DescriptorSet, dn: u32, dyns: *const u32) {
    with(|s| (0..n as usize).for_each(|k| s.bind_set(cb.as_raw(), unsafe { *sets.add(k) }.as_raw())));
    unsafe { (next().fp_v1_0().cmd_bind_descriptor_sets)(cb, bp, l, first, n, sets, dn, dyns) }
}

unsafe extern "system" fn cmd_bind_index_buffer(cb: vk::CommandBuffer, b: vk::Buffer, o: vk::DeviceSize, t: vk::IndexType) {
    with(|s| s.note(cb.as_raw(), Kind::Buffer, b.as_raw(), "the index buffer"));
    unsafe { (next().fp_v1_0().cmd_bind_index_buffer)(cb, b, o, t) }
}

unsafe extern "system" fn cmd_bind_vertex_buffers(cb: vk::CommandBuffer, first: u32, n: u32, b: *const vk::Buffer, o: *const vk::DeviceSize) {
    with(|s| (0..n as usize).for_each(|k| s.note(cb.as_raw(), Kind::Buffer, unsafe { *b.add(k) }.as_raw(), "a vertex buffer")));
    unsafe { (next().fp_v1_0().cmd_bind_vertex_buffers)(cb, first, n, b, o) }
}

unsafe extern "system" fn cmd_begin_rendering(cb: vk::CommandBuffer, i: *const vk::RenderingInfo<'_>) {
    with(|s| unsafe {
        let i = &*i;
        let colors = (0..i.color_attachment_count as usize).map(|k| i.p_color_attachments.add(k));
        for a in colors.chain([i.p_depth_attachment, i.p_stencil_attachment]).filter(|a| !a.is_null()) {
            for v in [(*a).image_view, (*a).resolve_image_view].into_iter().filter(|v| *v != vk::ImageView::null()) {
                s.note(cb.as_raw(), Kind::View, v.as_raw(), "an attachment");
            }
        }
    });
    unsafe { (next().fp_v1_3().cmd_begin_rendering)(cb, i) }
}

unsafe extern "system" fn queue_submit2(q: vk::Queue, n: u32, infos: *const vk::SubmitInfo2<'_>, fence: vk::Fence) -> vk::Result {
    let mut wrong = Vec::new();
    with(|s| unsafe {
        for k in 0..n as usize {
            let i = &*infos.add(k);
            for c in 0..i.command_buffer_info_count as usize {
                let cb = (*i.p_command_buffer_infos.add(c)).command_buffer.as_raw();
                let w = s.check(cb);
                for b in s.never_written(cb) {
                    *s.unwritten.entry(b).or_default() += 1;
                }
                if let Some(r) = s.cbs.get_mut(&cb) {
                    r.submitted = true;
                }
                CHECKED[0].fetch_add(1, Ordering::Relaxed);
                if !w.is_empty() {
                    wrong.push((cb, w));
                }
            }
        }
    });
    // (Each fault in words once: one that comes again and again does not take the others' lines.)
    static SAID: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    for (cb, w) in wrong {
        CHECKED[1].fetch_add(1, Ordering::Relaxed);
        let new = {
            let mut said = SAID.lock();
            let said = said.get_or_insert_default();
            said.len() < 200 && w.iter().filter(|w| said.insert((*w).clone())).count() > 0
        };
        if new {
            crate::error!("names check: command buffer {cb:#x} is submitted and names what is gone ({} in all): {}", w.len(), w.iter().take(6).cloned().collect::<Vec<_>>().join("; "));
        }
        if ENDS.load(Ordering::Relaxed) {
            crate::error!("names check: that submission is not made, the program ends here (DS_NAMES_CHECK=2)");
            crate::fatal_exit(1, "names check: a command buffer names something gone (DS_NAMES_CHECK=2)");
        }
    }
    unsafe { (next().fp_v1_3().queue_submit2)(q, n, infos, fence) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bound set's binding nobody wrote is counted, no fault; a null one was written.
    #[test]
    fn a_binding_never_written_is_told_from_a_null_one() {
        let mut s = State::default();
        s.sets.insert(5, Set { pool: 1, bindings: vec![(0, 1), (1, 2), (2, 1)], ..Default::default() });
        s.wrote(5, (0, 0));
        s.write_set(5, (0, 0), Kind::View, 0);
        s.wrote(5, (1, 1));
        s.begin(9);
        s.bind_set(9, 5);
        s.cbs.get_mut(&9).unwrap().ended = true;
        assert_eq!(s.never_written(9), vec![1, 2]);
        assert_eq!(s.nulls.get(&(false, 0)), Some(&1));
        assert!(s.check(9).is_empty());
    }

    /// What a waiting command buffer names, gone in each way before it is submitted, is found; what is
    /// still there, or gone after a new recording, is not.
    #[test]
    fn what_a_waiting_command_buffer_names_is_found_gone() {
        let mut s = State::default();
        let (cb, image, view, buffer, set, pool) = (1, 10, 11, 12, 13, 14);
        s.create(Kind::Image, image, None);
        s.create(Kind::View, view, Some(image));
        s.create(Kind::Buffer, buffer, None);
        let record = |s: &mut State| {
            s.sets.insert(set, Set { pool, ..Default::default() });
            s.write_set(set, (0, 0), Kind::Buffer, buffer);
            s.begin(cb);
            s.note(cb, Kind::View, view, "a pushed descriptor");
            s.bind_set(cb, set);
            s.cbs.get_mut(&cb).unwrap().ended = true;
        };
        record(&mut s);
        assert!(s.check(cb).is_empty(), "{:?}", s.check(cb));
        // The buffer destroyed, then another under its handle: both found, by the set's binding.
        assert_eq!(s.destroy(Kind::Buffer, buffer), Some((cb, "in a bound set")));
        assert_eq!(s.check(cb).len(), 1);
        s.create(Kind::Buffer, buffer, None);
        assert!(s.check(cb)[0].contains("another made under its handle"));
        record(&mut s);
        assert!(s.check(cb).is_empty(), "recorded anew it names the new one");
        // A view whose image went first.
        s.destroy(Kind::Image, image);
        assert!(s.check(cb)[0].contains("its Image"));
        s.create(Kind::Image, image, None);
        s.create(Kind::View, view, Some(image));
        record(&mut s);
        // Its set written again, its pool reset, itself reset.
        s.write_set(set, (0, 0), Kind::Buffer, buffer);
        assert!(s.check(cb)[0].contains("written again"));
        s.reset_pool(pool);
        assert!(s.check(cb)[0].contains("pool was reset"));
        s.reset(cb);
        assert!(s.check(cb)[0].contains("was reset"));
        // Null descriptors are no fault; nor is a view destroyed once its command buffer was
        // submitted (its batch's end is the bookkeeping's to know), but before that it is.
        record(&mut s);
        s.note(cb, Kind::View, 0, "a pushed descriptor");
        assert!(s.check(cb).is_empty());
        assert_eq!(s.destroy(Kind::View, view), Some((cb, "a pushed descriptor")));
        s.create(Kind::View, view, Some(image));
        record(&mut s);
        s.cbs.get_mut(&cb).unwrap().submitted = true;
        assert_eq!(s.destroy(Kind::View, view), None);
        // Named once it is gone.
        s.late.clear();
        s.note(cb, Kind::View, view, "an attachment");
        assert_eq!(s.late.len(), 1);
    }
    /// A command buffer given out again from another pool is not the freed one's: the old pool's
    /// reset leaves it recorded; its own pool's does not.
    #[test]
    fn a_command_buffer_given_out_again_belongs_to_its_new_pool() {
        let mut s = State::default();
        let (old, new, cb) = (1, 2, 3);
        s.allocated(old, &[cb]);
        s.allocated(new, &[cb]);
        s.begin(cb);
        s.cbs.get_mut(&cb).unwrap().ended = true;
        s.reset_commands(old);
        assert!(s.check(cb).is_empty(), "{:?}", s.check(cb));
        assert!(SPARED.load(Ordering::Relaxed) > 0, "counted: the old rule had reported it");
        s.reset_commands(new);
        assert!(s.check(cb)[0].contains("was reset"));
    }
    /// A destroyed pool's handle given out again, and its command buffer's to another pool: a reset
    /// of the new pool under the old handle leaves that one recorded, and is counted. (With the
    /// pool's list kept under its handle, each such reset read as one of the other's buffer.)
    #[test]
    fn a_reset_of_a_pool_under_a_destroyed_ones_handle_is_not_its_buffers() {
        let mut s = State::default();
        let (handle, other, cb, own) = (11, 12, 13, 14);
        s.allocated(handle, &[cb]);
        s.pool_gone(handle);
        s.allocated(handle, &[own]);
        s.allocated(other, &[cb]);
        s.begin(cb);
        s.cbs.get_mut(&cb).unwrap().ended = true;
        let spared = SPARED.load(Ordering::Relaxed);
        s.reset_commands(handle);
        assert!(s.check(cb).is_empty(), "{:?}", s.check(cb));
        assert!(SPARED.load(Ordering::Relaxed) > spared, "counted");
    }
}
