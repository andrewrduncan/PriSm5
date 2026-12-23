/// This program's own code: [start, end) of its file's mappings (the load base by `dladdr` of a
/// function of it, the end from `/proc/self/maps` on Linux). (0, 0) where it can't be told. Until
/// 2026-12-23 always (0, 0): every fault of our own code counted as 'other code' (front end 4's
/// releases, the arming census) and was named by a bare address no one could resolve.
pub fn host_image() -> (u64, u64) {
    *IMAGE.get_or_init(|| {
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        if unsafe { libc::dladdr(host_image as *const libc::c_void, &mut info) } == 0 || info.dli_fname.is_null() {
            return (0, 0);
        }
        let base = info.dli_fbase as u64;
        let file = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy().into_owned();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        image_end(&maps, base, &file).map_or((0, 0), |end| (base, end))
    })
}

static IMAGE: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();

/// `host_image` if it was found already, else (0, 0): for signal handlers, which may not look.
pub fn host_image_known() -> (u64, u64) {
    IMAGE.get().copied().unwrap_or((0, 0))
}

/// The end of the mappings of `file` from `base` on, in a `/proc/self/maps` text (the program's
/// path there may be the full one where `dladdr` gave the one it was started by).
fn image_end(maps: &str, base: u64, file: &str) -> Option<u64> {
    let name = file.rsplit('/').next().unwrap_or(file);
    maps.lines()
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let range = f.next()?;
            let path = f.nth(4)?;
            let (a, b) = range.split_once('-')?;
            let (a, b) = (u64::from_str_radix(a, 16).ok()?, u64::from_str_radix(b, 16).ok()?);
            (a >= base && path.rsplit('/').next() == Some(name)).then_some(b)
        })
        .max()
}

#[cfg(test)]
#[test]
fn the_programs_own_code_is_its_image() {
    let maps = "55d0aa000000-55d0aa100000 r--p 00000000 08:02 1234 /data/bins/prism5-vk-x\n55d0aa100000-55d0ab000000 r-xp 00100000 08:02 1234 /data/bins/prism5-vk-x\n55d0ab000000-55d0ab100000 rw-p 00000000 00:00 0 \n7f0000000000-7f0000100000 r-xp 00000000 08:02 99 /usr/lib/libc.so.6\n";
    assert_eq!(image_end(maps, 0x55d0_aa00_0000, "./prism5-vk-x"), Some(0x55d0_ab00_0000));
    assert_eq!(image_end(maps, 0x55d0_aa00_0000, "other"), None);
    let (b, e) = host_image();
    let here = the_programs_own_code_is_its_image as usize as u64;
    assert!(b != 0 || !cfg!(target_os = "linux"), "found on Linux");
    if b != 0 {
        assert!((b..e).contains(&here), "{b:#x}..{e:#x} holds {here:#x}");
        assert_eq!(host_symbol(here), format!("prism5+{:#x}", here - b));
    }
}

pub fn describe_guest(addr: u64) -> String {
    crate::loader::describe_addr(addr)
}
pub fn frame_label(addr: u64) -> String {
    describe_guest(addr)
}
/// A host address: in this program, its offset (`addr2line -e <the binary> <offset>` names it:
/// its own functions are not exported, so `dladdr` would name a wrong neighbour); elsewhere the
/// library's symbol, or the library and the offset.
pub fn host_symbol(addr: u64) -> String {
    let (b, e) = host_image();
    if (b..e).contains(&addr) {
        return format!("prism5+{:#x}", addr - b);
    }
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(addr as _, &mut info) } == 0 {
        return format!("host {addr:#x}");
    }
    let lib = if info.dli_fname.is_null() { "?".into() } else { unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy().rsplit('/').next().unwrap_or("?").to_string() };
    if !info.dli_sname.is_null() {
        format!("{lib}:{}+{:#x}", unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }.to_string_lossy(), addr.saturating_sub(info.dli_saddr as u64))
    } else {
        format!("{lib}+{:#x}", addr.saturating_sub(info.dli_fbase as u64))
    }
}
pub fn host_line(_addr: u64) -> Option<String> {
    None
}
/// A thread of this process blocked in a system call (a guest thread waiting in an HLE call): its
/// stack pointer from `/proc/self/task/<tid>/syscall`, then the first `depth` words above it that
/// are addresses in guest modules (likely return addresses: a scan, not an unwind, so a stale
/// value can appear). Linux only; None for a running thread or elsewhere.
pub fn sample_thread(tid: u32, depth: usize) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string(format!("/proc/self/task/{tid}/syscall")).ok()?;
        // "<nr> <6 args> <sp> <pc>", or "running" / "-1 <sp> <pc>".
        let f: Vec<&str> = text.split_whitespace().collect();
        if f.len() < 3 || f[0] == "running" {
            return None;
        }
        let sp = u64::from_str_radix(f[f.len() - 2].trim_start_matches("0x"), 16).ok()?;
        const WORDS: usize = 8192;
        let mut buf = vec![0u64; WORDS];
        let local = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: WORDS * 8 };
        let remote = libc::iovec { iov_base: sp as *mut libc::c_void, iov_len: WORDS * 8 };
        let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        if n <= 0 {
            return None;
        }
        let hits: Vec<String> = buf[..n as usize / 8]
            .iter()
            .filter(|&&v| crate::loader::module_at(v).is_some())
            .take(depth)
            .map(|&v| crate::loader::describe_addr(v))
            .collect();
        return Some(format!("guest (stack scan from {sp:#x}): {}", if hits.is_empty() { "(none)".into() } else { hits.join(" <- ") }));
    }
    #[allow(unreachable_code)]
    {
        let _ = (tid, depth);
        None
    }
}
pub fn sample_frames(_tid: u32, _depth: usize) -> Option<(Vec<u64>, Vec<u64>)> {
    None
}
pub fn arm_watch_current_thread(_guest: bool) {}
pub fn arm_watch_here(_guest: bool) {}
pub fn set_watch(_slot: usize, _addr: u64, _rw: u32, _len: u32, _guest_only: bool) -> usize {
    crate::warn!("hardware watchpoints unavailable on Linux");
    0
}
pub fn race_watch(_addr: u64, _len: u64) {
    crate::warn!("race watchpoints unavailable on Linux");
}
pub fn race_unwatch() -> Vec<String> {
    Vec::new()
}
pub fn current_guest_returns(depth: usize, readable: &dyn Fn(u64) -> bool) -> Vec<u64> {
    let mut rbp = crate::hostarch::frame_pointer();
    let mut out = Vec::new();
    for _ in 0..depth.min(128) {
        let mut frame = [0u64; 2];
        let mut n = 0;
        if !readable(rbp)
            || unsafe {
                crate::platform::os::ReadProcessMemory(
                    crate::platform::os::INVALID_HANDLE_VALUE,
                    rbp as _,
                    frame.as_mut_ptr().cast(),
                    16,
                    &mut n,
                )
            } == 0
        {
            break;
        }
        if frame[1] >= crate::mem::GUEST_BASE && frame[1] < crate::mem::GUEST_END {
            out.push(frame[1]);
        }
        if frame[0] <= rbp || frame[0] - rbp > 16 << 20 {
            break;
        }
        rbp = frame[0];
    }
    out
}
pub fn current_guest_frames(depth: usize) -> Vec<String> {
    current_guest_returns(depth, &|a| a >= 0x10000)
        .into_iter()
        .map(describe_guest)
        .collect()
}

/// Read through the kernel so a diagnostic text hook cannot fault on an invalid string.
pub(crate) unsafe fn peek_string(a: u64, wide: bool) -> String {
    let mut bytes = [0u8; 240];
    let mut n = 0;
    unsafe { crate::platform::os::ReadProcessMemory(-1isize as _, a as _, bytes.as_mut_ptr().cast(), bytes.len(), &mut n); }
    if wide {
        String::from_utf16_lossy(&bytes[..n].chunks_exact(2).map(|b| u16::from_le_bytes([b[0],b[1]])).take_while(|&v| v != 0).collect::<Vec<_>>())
    } else {
        String::from_utf8_lossy(&bytes[..n].split(|&b| b == 0).next().unwrap_or_default()).into_owned()
    }
}
