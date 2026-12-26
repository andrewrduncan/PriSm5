//! Runtime guest VM facade, retaining the fault-service and protection overlay hooks until M3(b).
pub use ::platform::vm::*;

#[cfg(unix)]
pub fn reserve_watched(at: u64, size: u64) -> Result<u64, u32> {
    ::platform::vm::reserve_watched(at, size, || super::signals::ensure_installed().is_ok())
}

#[cfg(unix)]
pub fn allocate_watched(size: u64, prot: u32) -> Result<u64, u32> {
    ::platform::vm::allocate_watched(size, prot, || super::signals::ensure_installed().is_ok())
}

#[cfg(unix)]
pub fn replace_placeholder_watched(at: u64, size: u64) -> Result<(), u32> {
    ::platform::vm::replace_placeholder_watched(at, size, || super::signals::ensure_installed().is_ok())
}

#[cfg(unix)]
#[inline]
pub fn query(a: u64) -> Option<Region> {
    ::platform::vm::query(a, crate::gpu::resident::linux_protection_span)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::os::Win32::System::Memory::{VirtualAlloc2, VirtualFree, MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, MEM_MAPPED, PAGE_READONLY, PAGE_READWRITE};

    #[test]
    fn a_section_is_mapped_into_a_placeholder_and_given_back() {
        const K: u64 = 0x10000;
        // (Somewhere free: reserve, note where, release, reserve there as a placeholder. Another
        // thread's memory can land there in between: then somewhere else.)
        let base = (0..64)
            .find_map(|_| {
                let probe = unsafe { VirtualAlloc2(std::ptr::null_mut(), std::ptr::null_mut(), (3 * K) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) };
                assert!(!probe.is_null());
                unsafe { VirtualFree(probe, 0, MEM_RELEASE) };
                reserve_placeholder(probe as u64, 3 * K).ok().map(|_| probe as u64)
            })
            .expect("reserving");
        split_placeholder(base + K, K).expect("splitting the middle off");
        split_placeholder(base + 2 * K, K).expect("splitting the end off");
        let sec = create_section(K).expect("a section");
        map_view(sec, base + K, 0, K, PAGE_READWRITE).expect("mapping");
        commit(base + K, K, PAGE_READWRITE).ok();
        unsafe { *(::platform::guestspace::host(((base + K + 8)) as u64) as *mut u32) = 0x5EED };
        let r = query(base + K).expect("the view");
        assert_eq!((r.allocation, r.kind), (base + K, MEM_MAPPED));
        assert_eq!(protect(base + K, K, PAGE_READONLY), Ok(PAGE_READWRITE));
        assert_eq!(unsafe { *(::platform::guestspace::host(((base + K + 8)) as u64) as *const u32) }, 0x5EED);
        unmap_view(base + K).expect("unmapping");
        let r = query(base + K).expect("the placeholder");
        assert_eq!(r.state, MEM_RESERVE);
        coalesce_placeholders(base, 3 * K).expect("coalescing");
        assert!(unmap_view(base + K).is_err(), "no view there any more");
        // (Watched private memory in place of the placeholder: written pages are reported.)
        split_placeholder(base + K, K).expect("splitting the middle off again");
        split_placeholder(base + 2 * K, K).expect("splitting the end off again");
        replace_placeholder_watched(base + K, K).expect("watched memory");
        commit(base + K, K, PAGE_READWRITE).expect("committing");
        unsafe { *(::platform::guestspace::host(((base + K + 0x3008)) as u64) as *mut u8) = 1 };
        let mut out = [0u64; 4];
        assert_eq!(written(base + K, K, true, &mut out), Ok(1));
        // (Reported by the host's page: 16 KiB on Apple silicon.)
        let page = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { 0x4000 } else { 0x1000 };
        assert_eq!(out[0], base + K + (0x3000 & !(page - 1)));
        assert_eq!(written(base + K, K, false, &mut out), Ok(0), "reset by the first query");
        decommit(base + K, K).expect("decommitting");
        assert_eq!(query(base + K).map(|r| r.state), Some(MEM_RESERVE));
        release(base).expect("releasing the first placeholder");
        release(base + K).expect("releasing the watched memory");
        release(base + 2 * K).expect("releasing the last placeholder");
        unsafe { crate::platform::os::Win32::Foundation::CloseHandle(sec) };
    }
}
