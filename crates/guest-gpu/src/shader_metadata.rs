//! Registry of guest shader-object program metadata, shared by HLE and the GPU front end.

use parking_lot::Mutex;
use std::collections::BTreeMap;

struct ShaderRegistry {
    /// Program address -> (stage, code bytes, instance-offset slot, registration number).
    programs: BTreeMap<u64, (u8, usize, Option<u8>, u64)>,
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
    // From this thread's copy: indirect draws ask for every draw, and the
    // registry's lock is shared by all recording threads. Consecutive draws
    // mostly keep their shader: the last answer is checked first (the map
    // lookup was ~10% of the graphics CP's busy time at a vista).
    thread_local! {
        static LAST: std::cell::Cell<(u64, u64, Option<u32>)> = const { std::cell::Cell::new((u64::MAX, u64::MAX, None)) };
        static MEMO: std::cell::RefCell<(u64, prism_util::fx::Map<u64, Option<u32>>)> = std::cell::RefCell::new((u64::MAX, Default::default()));
    }
    let g = shader_registrations();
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
        let v = SHADERS.lock().programs.get(&addr).and_then(|&(_, _, s, _)| s).map(u32::from);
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

/// How many shader objects have finished publishing their metadata. The same count as
/// `shader_registrations`: `register_shader` raises it only once the entry is stored.
/// (Metal's draw cache asks for it by this name.)
pub fn published_shader_registrations() -> u64 {
    shader_registrations()
}

/// The registration number of the shader object whose program is at `addr`.
#[inline]
pub fn shader_registration(addr: u64) -> Option<u64> {
    SHADERS.lock().programs.get(&addr).map(|&(_, _, _, r)| r)
}

/// Publish a shader object and invalidate the recording threads’ memoized slots.
pub fn register_shader(addr: u64, stage: u8, size: usize, instance_offset: impl FnOnce() -> Option<u8>) {
    let slot = instance_offset();
    let mut shaders = SHADERS.lock();
    // Writers serialize here. Publishing before the insert would let a
    // reader validate the previous program against the new generation
    // and reuse it until the next registration.
    let r = REGISTRATIONS.load(std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
    shaders.largest_extent = shaders.largest_extent.max(registered_shader_code_extent(size));
    shaders.programs.insert(addr, (stage, size, slot, r));
    REGISTRATIONS.store(r, std::sync::atomic::Ordering::Release);
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_write_overlap_checks_half_open_ranges_and_enclosing_code() {
        let base = 0x2300_0000;
        register_shader(base, 0, 256, || None);
        register_shader(base + 32, 0, 16, || None);
        assert!(!writes_registered_shader_code(&[(base - 8, 8), (base + 256, 1), (base, 0)]));
        assert!(writes_registered_shader_code(&[(base - 8, 9)]));
        assert!(writes_registered_shader_code(&[(base + 64, 1)]));
        assert!(writes_registered_shader_code(&[(base + 255, 2)]));
        register_shader(base, 0, 48, || None);
        assert!(!writes_registered_shader_code(&[(base + 48, 1)]));

        let unknown_size = base + 0x100000;
        register_shader(unknown_size, 0, 0, || None);
        assert!(writes_registered_shader_code(&[(unknown_size + MAX_SCANNED_SHADER_CODE_BYTES as u64 - 1, 1)]));
        assert!(!writes_registered_shader_code(&[(unknown_size + MAX_SCANNED_SHADER_CODE_BYTES as u64, 1)]));
    }

    #[test]
    fn published_generation_matches_the_latest_registered_shader() {
        // Readers can memoize an address until the generation changes. Even
        // while another thread replaces it, the generation observed inside
        // the registry lock must already have a corresponding entry.
        let addr = 0x1234_7800;
        let start = std::sync::Arc::new(std::sync::Barrier::new(2));
        let ready = start.clone();
        let writer = std::thread::spawn(move || {
            ready.wait();
            for _ in 0..4096 {
                register_shader(addr, 2, 32, || Some(5));
            }
        });
        start.wait();
        for _ in 0..4096 {
            let shaders = SHADERS.lock();
            let newest = shaders.programs.values().map(|entry| entry.3).max().unwrap_or(0);
            assert_eq!(shader_registrations(), newest);
        }
        writer.join().unwrap();
    }

    #[test]
    fn replacement_invalidates_cached_instance_offset() {
        let addr = 0x1234_5600;
        let fast = || true;
        assert_eq!(instance_offset_slot(addr, fast), None);
        register_shader(addr, 2, 32, || Some(5));
        let registration = shader_registration(addr).unwrap();
        assert_eq!(shader_code_size(addr), Some(32));
        assert_eq!(instance_offset_slot(addr, fast), Some(5));
        assert_eq!(instance_offset_slot(addr, fast), Some(5));
        std::thread::spawn(move || register_shader(addr, 2, 64, || Some(7)))
            .join().unwrap();
        assert!(shader_registration(addr).unwrap() > registration);
        assert_eq!(shader_code_size(addr), Some(64));
        assert_eq!(instance_offset_slot(addr, fast), Some(7));
        assert_eq!(instance_offset_slot(addr, || false), Some(7));
        register_shader(addr, 1, 0, || None);
        assert_eq!(shader_code_size(addr), None);
        assert_eq!(instance_offset_slot(addr, fast), None);
    }
}
