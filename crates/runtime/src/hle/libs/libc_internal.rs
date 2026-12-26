//! libSceLibcInternalExt: services the title's libc.prx imports from the
//! system libc (heap tracing hooks).

use crate::hle::Registry;
use crate::{reg, sysv};

/// The two system variables the trace info points at (each a zeroed 64-byte cell in
/// the HLE arena, made once): libc stores into the first unconditionally at
/// start-up, and links its heap state through the second when tracing is on.
fn trace_cells() -> (u64, u64) {
    static CELLS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *CELLS.get_or_init(|| {
        let p = crate::mem::arena_alloc(128, 16);
        unsafe { std::ptr::write_bytes(::platform::guestspace::host(p as u64) as *mut u8, 0, 128) };
        (p, p + 64)
    })
}

sysv! {
    /// libc passes a template {u64 size = 0x20, u32 1, u32 enabled = 0, u64 a, u64 b}
    /// and keeps `a` and `b` as pointers to system variables: it writes through `a`
    /// even when tracing is off, so they must point at memory (null crashed Ratchet &
    /// Clank's libc start-up). `enabled` stays 0: no tracing tool is attached, which
    /// is the console's normal state.
    fn sceLibcHeapGetTraceInfo(info: *mut u8) -> i32 {
        crate::hle::stub_log("sceLibcHeapGetTraceInfo (heap tracing disabled)", 0);
        if !info.is_null() {
            let (a, b) = trace_cells();
            unsafe {
                if (::platform::guestspace::host(info as u64) as *const u64).read_unaligned() >= 0x20 {
                    (info.add(0x10) as *mut u64).write_unaligned(a);
                    (info.add(0x18) as *mut u64).write_unaligned(b);
                }
            }
        }
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceLibcInternalExt", [sceLibcHeapGetTraceInfo]);
    r.func_nid("libSceLibcInternalExt", "qBS714-Jr3g", "__cxa_thread_atexit (qBS714-Jr3g)", ::platform::guestspace::host(cxa_thread_atexit as u64) as *const () as u64);
}

sysv! {
    /// qBS714-Jr3g: `__cxa_thread_atexit(destructor, object, module)`, the C++ runtime's
    /// registration of a thread_local's destructor; run at the thread's exit.
    fn cxa_thread_atexit(dtor: u64, object: u64, module: u64) -> i32 {
        crate::thread::register_thread_atexit(dtor, object);
        0
    }
}
