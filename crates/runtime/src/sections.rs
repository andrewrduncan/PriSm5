//! Runtime integration of the platform section manager's temporary guest-memory hooks.
pub use ::platform::sections::*;

pub(crate) fn hooks() -> SectionHooks {
    SectionHooks {
        query: crate::platform::guestvm::query,
        warn: |message| crate::warn!("{message}"),
    }
}

pub fn reserve(base: u64, size: u64, dmem_size: u64, anon_size: u64) -> Result<(), u32> {
    ::platform::sections::reserve(base, size, dmem_size, anon_size, || crate::mem::reserve_guest_around_refused(true))
}

pub fn split_begin(lo: u64, hi: u64, why: usize) {
    ::platform::sections::split_begin(lo, hi, why, crate::log::elapsed_ms, crate::hosted::splitting);
}

pub fn split_end() {
    ::platform::sections::split_end(crate::hosted::splitting);
}

pub fn isolate(a: u64, n: u64) -> Result<(), String> {
    ::platform::sections::isolate(a, n, crate::platform::guestvm::query)
}

pub fn map_view(va: u64, n: u64, sec: Sec, off: u64, prot: u32) -> Result<(), String> {
    ::platform::sections::map_view(va, n, sec, off, prot, hooks())
}

pub fn map_new_view(va: u64, n: u64, sec: Sec, off: u64, prot: u32) -> Result<(), String> {
    ::platform::sections::map_new_view(va, n, sec, off, prot, hooks())
}

pub fn map_alias(va: u64, n: u64, sec: Sec, off: u64) -> Result<u8, String> {
    ::platform::sections::map_alias(va, n, sec, off, hooks())
}

pub fn map_alias_in(va: u64, n: u64, sec: Sec, off: u64, slot: u8) -> Result<(), String> {
    ::platform::sections::map_alias_in(va, n, sec, off, slot, hooks())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::os::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE};
    // (These tests are of the host's calls themselves, Win32's semantics as Windows and the
    // Linux emulation give them.)
    use crate::platform::os::Win32::Foundation::{GetLastError, INVALID_HANDLE_VALUE};
    use crate::platform::os::Win32::System::Memory::{
        CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
    };
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    /// VirtualFree's MEM_COALESCE_PLACEHOLDERS (not named by windows-sys).
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

    /// Exercise the facade with the actual runtime query and split callbacks in an isolated
    /// process, since reserving sections changes process-wide state.
    #[test]
    fn platform_facade_maps_sections() {
        const CHILD: &str = "PRISM5_SECTION_FACADE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "sections::tests::platform_facade_maps_sections", "--nocapture"])
                .env(CHILD, "1")
                .output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
            assert!(stdout.contains("1 passed"), "section facade child did not run: {stdout}");
            return;
        }
        let base = if cfg!(target_os = "linux") { 0x3000_0000_0000u64 } else { 0x6000_0000_0000u64 };
        let k = 0x10000u64;
        reserve(base, 1 << 30, 64 << 20, 64 << 20).unwrap();
        map_view(base, 2 * k, Sec::Dmem, 0, PAGE_READWRITE).unwrap();
        unsafe { *(::platform::guestspace::host(((base + k)) as u64) as *mut u32) = 0x5EED };
        let slot = map_alias(base, 2 * k, Sec::Dmem, 0).unwrap();
        assert_eq!(unsafe { *(::platform::guestspace::host(((alias_of(base, slot) + k)) as u64) as *const u32) }, 0x5EED);
        #[cfg(unix)]
        let generation = split_generation();
        split_begin(base, base + 2 * k, SPLIT_UNMAP);
        split_end();
        #[cfg(unix)]
        assert_eq!(split_generation(), generation + 2);
        unmap_view(base).unwrap();
        alias_unref(base, 2 * k, slot, |_, _, _| false);
    }

    /// A mixed guest range (FINDINGS.md 2026-10-29): placeholders replaced
    /// by private memory that keeps write watching beside a section view and
    /// its alias, so that mappings GPU work writes and the CPU leaves alone
    /// could be views (their guest pages armed behind never-protected alias
    /// imports) while the rest keeps write watching. Raw calls in a private
    /// range of their own (no `reserve`).
    #[test]
    fn write_watch_beside_views() {
        use crate::platform::os::Win32::System::Memory::GetWriteWatch;
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        let base = 0x6100_0000_0000u64;
        let m = 4u64 << 20;
        unsafe {
            // Three placeholders: [private][private][view].
            let p = VirtualAlloc2(std::ptr::null_mut(), base as _, (3 * m) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "placeholder: error {}", GetLastError());
            assert!(VirtualFree(base as _, m as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "split 1: error {}", GetLastError());
            assert!(VirtualFree((base + m) as _, m as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "split 2: error {}", GetLastError());
            for k in 0..2 {
                let q = VirtualAlloc2(std::ptr::null_mut(), (base + k * m) as _, m as usize, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!q.is_null(), "private write-watched memory in placeholder {k}: error {}", GetLastError());
            }
            let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, m as u32, std::ptr::null());
            assert!(!sec.is_null());
            let v = MapViewOfFile3(sec, GetCurrentProcess(), (base + 2 * m) as _, 0, m as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!v.Value.is_null(), "view: error {}", GetLastError());
            // Writes in the first private part are reported there alone.
            std::ptr::write_volatile(::platform::guestspace::host(((base + 0x1000)) as u64) as *mut u32, 1);
            std::ptr::write_volatile(::platform::guestspace::host(((base + 0x5000)) as u64) as *mut u32, 2);
            std::ptr::write_volatile(::platform::guestspace::host(((base + m + 0x3000)) as u64) as *mut u32, 3);
            std::ptr::write_volatile(::platform::guestspace::host(((base + 2 * m + 0x2000)) as u64) as *mut u32, 4);
            let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 16];
            let (mut count, mut gran) = (addrs.len(), 0u32);
            let r = GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as _, m as usize, addrs.as_mut_ptr(), &mut count, &mut gran);
            assert_eq!(r, 0, "query of the first part: error {}", GetLastError());
            let got: Vec<u64> = addrs[..count].iter().map(|&a| a as u64 - base).collect();
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
            {
                assert_eq!(gran, 0x4000);
                assert_eq!(got, vec![0, 0x4000], "host pages written in the first part");
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native")))]
            assert_eq!(got, vec![0x1000, 0x5000], "pages written in the first part");
            // The second part on its own.
            let (mut count, mut gran) = (addrs.len(), 0u32);
            let r = GetWriteWatch(WRITE_WATCH_FLAG_RESET, (base + m) as _, m as usize, addrs.as_mut_ptr(), &mut count, &mut gran);
            assert_eq!(r, 0, "query of the second part: error {}", GetLastError());
            assert_eq!(count, 1);
            // A query across both private parts (two allocations): whether
            // one query may span them (takes would otherwise split).
            std::ptr::write_volatile(::platform::guestspace::host(((base + 0x2000)) as u64) as *mut u32, 5);
            let (mut count, mut gran) = (addrs.len(), 0u32);
            let r = GetWriteWatch(0, base as _, (2 * m) as usize, addrs.as_mut_ptr(), &mut count, &mut gran);
            eprintln!("write_watch_beside_views: a query across two write-watched allocations returned {r} (error {}), {count} pages", if r != 0 { GetLastError() } else { 0 });
            // The view is protectable while its alias is not (the scheme's
            // premise), and its pages report nothing to write watching.
            let mut old = 0u32;
            assert!(VirtualProtect((base + 2 * m) as _, 0x1000, crate::platform::os::Win32::System::Memory::PAGE_READONLY, &mut old) != 0);
            assert!(VirtualProtect((base + 2 * m) as _, 0x1000, PAGE_READWRITE, &mut old) != 0);
            UnmapViewOfFile2(GetCurrentProcess(), v, 0);
            crate::platform::os::Win32::Foundation::CloseHandle(sec);
            VirtualFree(base as _, 0, MEM_RELEASE);
            VirtualFree((base + m) as _, 0, MEM_RELEASE);
        }
    }

    /// The same at the guest's 16 KiB granularity: a placeholder split at
    /// 16 KiB, a 16 KiB private write-watched allocation in it beside a 16
    /// KiB view, and an allocation released back to a placeholder and
    /// coalesced (a mapping unmapped).
    #[test]
    fn write_watch_at_16k() {
        use crate::platform::os::Win32::System::Memory::GetWriteWatch;
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let base = 0x6200_0000_0000u64;
        let k = 16u64 << 10;
        unsafe {
            let p = VirtualAlloc2(std::ptr::null_mut(), base as _, (4 * k) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "placeholder: error {}", GetLastError());
            for i in 0..3 {
                assert!(VirtualFree((base + i * k) as _, k as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "split at {i}: error {}", GetLastError());
            }
            let q = VirtualAlloc2(std::ptr::null_mut(), (base + k) as _, k as usize, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!q.is_null(), "a 16 KiB private write-watched allocation: error {}", GetLastError());
            let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, k as u32, std::ptr::null());
            let v = MapViewOfFile3(sec, GetCurrentProcess(), (base + 2 * k) as _, 0, k as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!v.Value.is_null(), "a 16 KiB view: error {}", GetLastError());
            std::ptr::write_volatile(::platform::guestspace::host(((base + k + 0x2000)) as u64) as *mut u32, 1);
            let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 8];
            let (mut count, mut gran) = (addrs.len(), 0u32);
            assert_eq!(GetWriteWatch(1, (base + k) as _, k as usize, addrs.as_mut_ptr(), &mut count, &mut gran), 0, "query: error {}", GetLastError());
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
            {
                assert_eq!(u64::from(gran), k);
                assert_eq!((count, addrs[0] as u64), (1, base + k));
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native")))]
            assert_eq!((count, addrs[0] as u64), (1, base + k + 0x2000));
            // Unmapped: back to a placeholder, coalesced with its neighbour.
            assert!(VirtualFree((base + k) as _, k as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "release to a placeholder: error {}", GetLastError());
            assert!(VirtualFree(base as _, (2 * k) as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0, "coalesce: error {}", GetLastError());
            UnmapViewOfFile2(GetCurrentProcess(), v, 0);
            crate::platform::os::Win32::Foundation::CloseHandle(sec);
            VirtualFree(base as _, 0, MEM_RELEASE);
            VirtualFree((base + 3 * k) as _, 0, MEM_RELEASE);
        }
    }

    /// The mixed range's private part (`mem`, `DS_MIXED=1`): a placeholder
    /// whose windows are replaced at first use by reserve-only private
    /// write-watched allocations, pages committed, written, decommitted and
    /// protected inside them; which calls may span two such allocations; a
    /// partly committed allocation released back to a placeholder (a window
    /// given to a view later).
    #[test]
    fn windowed_private_allocations() {
        use crate::platform::os::Win32::System::Memory::{GetWriteWatch, MEM_DECOMMIT, PAGE_READONLY};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let base = 0x6300_0000_0000u64;
        let w = 1u64 << 20;
        unsafe {
            let p = VirtualAlloc2(std::ptr::null_mut(), base as _, (3 * w) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "placeholder: error {}", GetLastError());
            for k in 0..2 {
                isolate(base + k * w, w).expect("isolating a window");
                let q = VirtualAlloc2(std::ptr::null_mut(), (base + k * w) as _, w as usize, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_NOACCESS, std::ptr::null_mut(), 0);
                assert!(!q.is_null(), "a reserve-only write-watched allocation in window {k}: error {}", GetLastError());
            }
            let (a, n) = (base + w - 0x4000, 0x8000usize);
            // Calls across the two allocations.
            let commit = !VirtualAlloc(a as _, n, MEM_COMMIT, PAGE_READWRITE).is_null();
            let commit_err = if commit { 0 } else { GetLastError() };
            for k in 0..2 {
                let (s, e) = (a.max(base + k * w), (a + n as u64).min(base + (k + 1) * w));
                assert!(!VirtualAlloc(s as _, (e - s) as usize, MEM_COMMIT, PAGE_READWRITE).is_null(), "commit inside window {k}: error {}", GetLastError());
            }
            let mut old = 0u32;
            let protect = VirtualProtect(a as _, n, PAGE_READONLY, &mut old) != 0;
            let protect_err = if protect { 0 } else { GetLastError() };
            for k in 0..2 {
                let (s, e) = (a.max(base + k * w), (a + n as u64).min(base + (k + 1) * w));
                assert!(VirtualProtect(s as _, (e - s) as usize, PAGE_READWRITE, &mut old) != 0, "protect inside window {k}: error {}", GetLastError());
            }
            // Committing reads as no write; writes are reported per window.
            let take = |at: u64| -> Vec<u64> {
                let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 64];
                let (mut count, mut gran) = (addrs.len(), 0u32);
                assert_eq!(GetWriteWatch(1, at as _, w as usize, addrs.as_mut_ptr(), &mut count, &mut gran), 0, "query at {at:#x}: error {}", GetLastError());
                addrs[..count].iter().map(|&x| x as u64 - at).collect()
            };
            assert_eq!((take(base), take(base + w)), (vec![], vec![]), "marks after committing");
            std::ptr::write_volatile(::platform::guestspace::host(((a + 0x1000)) as u64) as *mut u32, 1);
            std::ptr::write_volatile(::platform::guestspace::host(((a + 0x5000)) as u64) as *mut u32, 2);
            assert_eq!((take(base), take(base + w)), (vec![w - 0x3000], vec![0x1000]), "pages written");
            let decommit = VirtualFree(a as _, n, MEM_DECOMMIT) != 0;
            let decommit_err = if decommit { 0 } else { GetLastError() };
            eprintln!("windowed_private_allocations: across two allocations commit {commit} (error {commit_err}), protect {protect} (error {protect_err}), decommit {decommit} (error {decommit_err})");
            for k in 0..2 {
                let (s, e) = (a.max(base + k * w), (a + n as u64).min(base + (k + 1) * w));
                assert!(VirtualFree(s as _, (e - s) as usize, MEM_DECOMMIT) != 0, "decommit inside window {k}: error {}", GetLastError());
            }
            // Committed again: zeros, and no marks.
            assert!(!VirtualAlloc((a + 0x4000) as _, 0x4000, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert_eq!(std::ptr::read_volatile(::platform::guestspace::host(((a + 0x5000)) as u64) as *const u32), 0, "a decommitted page committed again");
            let again = take(base + w);
            eprintln!("windowed_private_allocations: marks after decommitting and committing again {again:x?}");
            // A partly committed allocation back to a placeholder, coalesced
            // with the untouched third window; a view could go there.
            assert!(VirtualFree((base + w) as _, w as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "releasing a partly committed allocation to a placeholder: error {}", GetLastError());
            assert!(VirtualFree((base + w) as _, (2 * w) as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0, "coalescing: error {}", GetLastError());
            let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, (2 * w) as u32, std::ptr::null());
            let v = MapViewOfFile3(sec, GetCurrentProcess(), (base + w) as _, 0, (2 * w) as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!v.Value.is_null(), "a view where the allocation was: error {}", GetLastError());
            UnmapViewOfFile2(GetCurrentProcess(), v, 0);
            crate::platform::os::Win32::Foundation::CloseHandle(sec);
            VirtualFree(base as _, 0, MEM_RELEASE);
            VirtualFree((base + w) as _, 0, MEM_RELEASE);
        }
    }

}
