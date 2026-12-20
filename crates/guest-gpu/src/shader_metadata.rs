//! Registry of guest shader-object program metadata, shared by HLE and the GPU front end.

use parking_lot::Mutex;

/// Shader programs created by the title: program address -> (stage, code
/// bytes, instance-offset user-data slot, registration number).
static SHADERS: Mutex<std::collections::BTreeMap<u64, (u8, usize, Option<u8>, u64)>> = Mutex::new(std::collections::BTreeMap::new());

/// Shader objects created so far (`sceAgcCreateShader`): caches of decoded
/// programs stay valid while it is unchanged.
static REGISTRATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bumped after each insert into SHADERS: the recording threads' copies of
/// instance-offset slots (`instance_offset_slot`) hold while it is unchanged.
static SHADERS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Code size of the program at `addr` (from its shader object), if known.
#[inline]
pub fn shader_code_size(addr: u64) -> Option<usize> {
    SHADERS.lock().get(&addr).map(|&(_, n, _, _)| n).filter(|&n| n > 0 && n < 1 << 20)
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
        let v = SHADERS.lock().get(&addr).and_then(|&(_, _, s, _)| s).map(u32::from);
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

/// The registration number of the shader object whose program is at `addr`.
#[inline]
pub fn shader_registration(addr: u64) -> Option<u64> {
    SHADERS.lock().get(&addr).map(|&(_, _, _, r)| r)
}

/// Publish a shader object and invalidate the recording threads’ memoized slots.
pub fn register_shader(addr: u64, stage: u8, size: usize, instance_offset: impl FnOnce() -> Option<u8>) {
    let r = REGISTRATIONS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
    SHADERS.lock().insert(addr, (stage, size, instance_offset(), r));
    SHADERS_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}
#[cfg(test)]
mod tests {
    use super::*;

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
