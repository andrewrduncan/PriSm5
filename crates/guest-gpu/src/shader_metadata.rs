//! Registry of guest shader-object program metadata, shared by HLE and the GPU front end.

use parking_lot::Mutex;
use std::collections::BTreeMap;

/// The user-data slots (counted from the stage's first user SGPR) in which a program takes a draw's
/// base vertex and start instance, where it has them. It adds them to its vertex and instance ids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawSlots {
    pub base_vertex: Option<u8>,
    pub start_instance: Option<u8>,
    /// Its shader object says which of the two it takes (false: not known).
    pub known: bool,
}

struct ShaderRegistry {
    /// Program address -> (stage, code bytes, draw slots, registration number).
    programs: BTreeMap<u64, (u8, usize, DrawSlots, u64)>,
    /// A monotonic upper bound allows overlap searches to skip earlier entries.
    largest_extent: u64,
}

static SHADERS: Mutex<ShaderRegistry> = Mutex::new(ShaderRegistry {
    programs: BTreeMap::new(),
    largest_extent: 0,
});

pub const MAX_SCANNED_SHADER_CODE_BYTES: usize = 0x40000;

fn known_size(size: usize) -> bool {
    size > 0 && size < (1 << 20)
}

/// Protect the reported range, including the scanner's upper bound when the
/// registration did not provide a size that the translator can use.
pub fn registered_shader_code_extent(size: usize) -> u64 {
    if known_size(size) { size as u64 } else { size.max(MAX_SCANNED_SHADER_CODE_BYTES) as u64 }
}

/// Shader objects created so far (`sceAgcCreateShader`): caches of decoded
/// programs stay valid while it is unchanged.
static REGISTRATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bumped after each insert into SHADERS: the recording threads' copies of
/// draw slots (`draw_slots`) hold while it is unchanged.
static SHADERS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Code size of the program at `addr` (from its shader object), if known.
#[inline]
pub fn shader_code_size(addr: u64) -> Option<usize> {
    SHADERS.lock().programs.get(&addr).map(|&(_, n, _, _)| n).filter(|&n| known_size(n))
}

/// Whether any nonempty guest write overlaps a registered code range.
pub fn writes_registered_shader_code(writes: &[(u64, u64)]) -> bool {
    if writes.is_empty() { return false; }
    let shaders = SHADERS.lock();
    writes.iter().any(|&(start, size)| {
        if size == 0 { return false; }
        let Some(end) = start.checked_add(size) else { return true; };
        let first = start.saturating_sub(shaders.largest_extent.saturating_sub(1));
        shaders.programs.range(first..end).any(|(&base, &(_, code_size, _, _))| {
            base.saturating_add(registered_shader_code_extent(code_size)) > start
        })
    })
}

/// User-data slot (counted from the stage's first user SGPR) in which the
/// program at `addr` expects a draw's start instance, if it has one.
#[inline]
pub fn instance_offset_slot(addr: u64, plan_fast: impl FnOnce() -> bool) -> Option<u32> {
    draw_slots(addr, plan_fast).start_instance.map(u32::from)
}

/// The same for a draw's base vertex.
#[inline]
pub fn base_vertex_slot(addr: u64, plan_fast: impl FnOnce() -> bool) -> Option<u32> {
    draw_slots(addr, plan_fast).base_vertex.map(u32::from)
}

/// The draw slots of the program at `addr` (none: not registered).
#[inline]
pub fn draw_slots(addr: u64, plan_fast: impl FnOnce() -> bool) -> DrawSlots {
    // From this thread's copy: indirect draws ask for every draw, and the
    // registry's lock is shared by all recording threads. Consecutive draws
    // mostly keep their shader: the last answer is checked first (the map
    // lookup was ~10% of the graphics CP's busy time at a vista).
    thread_local! {
        static LAST: std::cell::Cell<(u64, u64, DrawSlots)> = const { std::cell::Cell::new((u64::MAX, u64::MAX, DrawSlots { base_vertex: None, start_instance: None, known: false })) };
        static MEMO: std::cell::RefCell<(u64, prism_util::fx::Map<u64, DrawSlots>)> = std::cell::RefCell::new((u64::MAX, Default::default()));
    }
    let g = SHADERS_GEN.load(std::sync::atomic::Ordering::Acquire);
    let (lg, la, lv) = LAST.get();
    if lg == g && la == addr && plan_fast() {
        return lv;
    }
    let v = MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != g {
            m.0 = g;
            m.1.clear();
        }
        if let Some(&v) = m.1.get(&addr) {
            return v;
        }
        let v = SHADERS.lock().programs.get(&addr).map(|&(_, _, s, _)| s).unwrap_or_default();
        m.1.insert(addr, v);
        v
    });
    LAST.set((g, addr, v));
    v
}

/// How many shader objects have been created (changes with every creation).
#[inline]
pub fn shader_registrations() -> u64 {
    REGISTRATIONS.load(std::sync::atomic::Ordering::Acquire)
}

/// How many shader objects have finished publishing their metadata.
pub fn published_shader_registrations() -> u64 {
    SHADERS_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// The registration number of the shader object whose program is at `addr`.
#[inline]
pub fn shader_registration(addr: u64) -> Option<u64> {
    SHADERS.lock().programs.get(&addr).map(|&(_, _, _, r)| r)
}

/// Publish a shader object and invalidate the recording threads’ memoized slots.
pub fn register_shader(addr: u64, stage: u8, size: usize, slots: impl FnOnce() -> DrawSlots) {
    let slot = slots();
    #[cfg(test)]
    tests::before_registry_lock();
    let mut shaders = SHADERS.lock();
    // Assign and publish in registry order. A raw-generation reader must never
    // accept an old address entry under the generation of a waiting writer.
    let r = REGISTRATIONS.load(std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
    shaders.largest_extent = shaders.largest_extent.max(registered_shader_code_extent(size));
    shaders.programs.insert(addr, (stage, size, slot, r));
    // Keep the separate completion counter used by draw-slot/paired-counter readers.
    SHADERS_GEN.store(r, std::sync::atomic::Ordering::Release);
    REGISTRATIONS.store(r, std::sync::atomic::Ordering::Release);
}
#[cfg(test)]
mod tests {
    use super::*;

    // Pause this writer alone at the lock boundary; other tests keep their normal registration.
    thread_local! {
        static BEFORE_LOCK: std::cell::RefCell<Option<(std::sync::Arc<std::sync::Barrier>, std::sync::Arc<std::sync::Barrier>)>> = const { std::cell::RefCell::new(None) };
    }
    pub(super) fn before_registry_lock() {
        BEFORE_LOCK.with(|p| {
            if let Some((ready, resume)) = p.borrow().as_ref() {
                ready.wait();
                resume.wait();
            }
        });
    }

    #[test]
    fn raw_generation_does_not_publish_a_waiting_registration() {
        use std::sync::{Arc, Barrier};
        let addr = 0x1234_7800;
        register_shader(addr, 2, 32, DrawSlots::default);
        let locked = SHADERS.lock();
        let before = shader_registrations();
        let completed = published_shader_registrations();
        let ready = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let (r, go) = (ready.clone(), resume.clone());
        let writer = std::thread::spawn(move || {
            BEFORE_LOCK.with(|p| *p.borrow_mut() = Some((r, go)));
            register_shader(addr, 2, 64, || DrawSlots { base_vertex: Some(4), start_instance: Some(7), known: true });
        });
        ready.wait();
        let while_waiting = shader_registrations();
        let still_completed = published_shader_registrations();
        let still_registered = locked.programs[&addr].3;
        // Release and join before asserting, including on the old code's failure.
        resume.wait();
        drop(locked);
        writer.join().unwrap();
        assert_eq!(while_waiting, before, "a new raw generation cannot validate the old registry entry");
        assert_eq!(still_completed, completed);
        assert!(still_registered <= completed);
        assert_eq!(shader_code_size(addr), Some(64));
        assert_eq!(draw_slots(addr, || true).start_instance, Some(7));
        let locked = SHADERS.lock();
        let newest = locked.programs.values().map(|entry| entry.3).max().unwrap_or(0);
        assert_eq!(shader_registrations(), newest);
        assert_eq!(published_shader_registrations(), newest);
    }

    #[test]
    fn native_write_overlap_checks_half_open_ranges_and_enclosing_code() {
        let base = 0x2300_0000;
        register_shader(base, 0, 256, DrawSlots::default);
        register_shader(base + 32, 0, 16, DrawSlots::default);
        assert!(!writes_registered_shader_code(&[(base - 8, 8), (base + 256, 1), (base, 0)]));
        assert!(writes_registered_shader_code(&[(base - 8, 9)]));
        assert!(writes_registered_shader_code(&[(base + 64, 1)]));
        assert!(writes_registered_shader_code(&[(base + 255, 2)]));
        register_shader(base, 0, 48, DrawSlots::default);
        assert!(!writes_registered_shader_code(&[(base + 48, 1)]));

        let unknown_size = base + 0x100000;
        register_shader(unknown_size, 0, 0, DrawSlots::default);
        assert!(writes_registered_shader_code(&[(unknown_size + MAX_SCANNED_SHADER_CODE_BYTES as u64 - 1, 1)]));
        assert!(!writes_registered_shader_code(&[(unknown_size + MAX_SCANNED_SHADER_CODE_BYTES as u64, 1)]));
    }

    #[test]
    fn replacement_invalidates_cached_instance_offset() {
        let addr = 0x1234_5600;
        let fast = || true;
        assert_eq!(instance_offset_slot(addr, fast), None);
        register_shader(addr, 2, 32, || DrawSlots { base_vertex: Some(4), start_instance: Some(5), known: true });
        let registration = shader_registration(addr).unwrap();
        assert_eq!(shader_code_size(addr), Some(32));
        assert_eq!(base_vertex_slot(addr, fast), Some(4));
        assert_eq!(instance_offset_slot(addr, fast), Some(5));
        assert_eq!(instance_offset_slot(addr, fast), Some(5));
        std::thread::spawn(move || register_shader(addr, 2, 64, || DrawSlots { base_vertex: None, start_instance: Some(7), known: true }))
            .join().unwrap();
        assert!(shader_registration(addr).unwrap() > registration);
        assert_eq!(shader_code_size(addr), Some(64));
        assert_eq!(instance_offset_slot(addr, fast), Some(7));
        assert_eq!(instance_offset_slot(addr, || false), Some(7));
        assert_eq!(base_vertex_slot(addr, fast), None);
        register_shader(addr, 1, 0, DrawSlots::default);
        assert_eq!(shader_code_size(addr), None);
        assert_eq!(instance_offset_slot(addr, fast), None);
    }
}
