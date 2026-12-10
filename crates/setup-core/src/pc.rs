//! What this computer brings for the game: memory, processor threads and name, and on a Mac
//! Apple silicon and Rosetta 2 (the game's x86-64 code runs translated). The graphics card is read
//! where the backend is known: Vulkan on Windows and Linux (the launcher's `sys::gpu` today), the
//! Mac's chip by name.
//!
//! `DS_SIM_MEMORY_GB=<n>` and `DS_SIM_THREADS=<n>` stand in for a smaller computer in tests, as
//! the game reads them.

/// What was read.
#[derive(Clone, Debug, Default)]
pub struct Pc {
    /// Installed memory in bytes.
    pub memory: u64,
    /// Logical processors.
    pub threads: usize,
    /// The processor's (on a Mac the chip's) name, when the system says.
    pub cpu: Option<String>,
    /// macOS: an Apple silicon Mac (else an Intel one).
    pub apple_silicon: bool,
    /// macOS on Apple silicon: whether Rosetta 2 is installed (the game needs it).
    pub rosetta: Option<bool>,
    /// Linux: the open-files limit a program started from here may raise itself to (hard).
    pub open_files_max: Option<u64>,
}

/// Reads this computer.
pub fn read() -> Pc {
    Pc {
        memory: memory(),
        threads: threads(),
        cpu: cpu_name(),
        apple_silicon: apple_silicon(),
        rosetta: rosetta(),
        open_files_max: open_files_max(),
    }
}

/// The installed memory in bytes.
pub fn memory() -> u64 {
    if let Some(gb) = std::env::var("DS_SIM_MEMORY_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return (gb * (1u64 << 30) as f64) as u64;
    }
    os_memory()
}

#[cfg(windows)]
fn os_memory() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { 0 } else { m.ullTotalPhys }
}

#[cfg(target_os = "macos")]
fn os_memory() -> u64 {
    sysctl_u64("hw.memsize").unwrap_or(0)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn os_memory() -> u64 {
    // (MemTotal in kB.)
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| t.lines().find_map(|l| l.strip_prefix("MemTotal:").and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())))
        .map_or(0, |kb| kb * 1024)
}

/// The logical processors.
pub fn threads() -> usize {
    if let Some(n) = std::env::var("DS_SIM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
        return n;
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// The processor's name.
pub fn cpu_name() -> Option<String> {
    #[cfg(target_os = "macos")]
    return sysctl_string("machdep.cpu.brand_string");
    #[cfg(all(unix, not(target_os = "macos")))]
    return std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| t.lines().find_map(|l| l.strip_prefix("model name").and_then(|v| v.split_once(':')).map(|(_, v)| v.trim().to_string())));
    #[cfg(windows)]
    return std::env::var("PROCESSOR_IDENTIFIER").ok();
}

fn apple_silicon() -> bool {
    #[cfg(target_os = "macos")]
    return sysctl_u64("hw.optional.arm64").is_some_and(|v| v != 0);
    #[cfg(not(target_os = "macos"))]
    return false;
}

/// Rosetta 2 on an Apple silicon Mac (None elsewhere). Its runtime's place since macOS 11.
fn rosetta() -> Option<bool> {
    #[cfg(target_os = "macos")]
    return apple_silicon().then(|| std::path::Path::new("/Library/Apple/usr/share/rosetta/rosetta").exists());
    #[cfg(not(target_os = "macos"))]
    return None;
}

fn open_files_max() -> Option<u64> {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let mut r = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) } == 0 {
            return Some(r.rlim_max as u64);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut buf = [0u8; 8];
    let mut len: libc::size_t = buf.len();
    let r = unsafe { libc::sysctlbyname(c.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    (r == 0).then(|| match len {
        4 => u32::from_ne_bytes(buf[..4].try_into().unwrap()) as u64,
        _ => u64::from_ne_bytes(buf),
    })
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut len: libc::size_t = 0;
    if unsafe { libc::sysctlbyname(c.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) } != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    if unsafe { libc::sysctlbyname(c.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    let s = String::from_utf8_lossy(&buf[..len]).trim_end_matches('\0').trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// The open-files limit the game wants on Linux (docs/linux.md: it died at 1024 opening the
/// `.cani` files).
pub const OPEN_FILES_WANTED: u64 = 524_288;

/// What to tell the player about memory and processors on this system, in short lines. (The
/// thresholds and their reasons are the launcher's measurements, kept in its `game.rs` notes.)
pub fn advice(pc: &Pc) -> Vec<String> {
    let mut lines = Vec::new();
    let mem = pc.memory;
    if cfg!(target_os = "macos") {
        if !pc.apple_silicon {
            lines.push("This Mac has an Intel processor. The Mac version is made for Apple silicon and has not been tried on Intel Macs.".into());
        }
        if pc.rosetta == Some(false) {
            lines.push("Rosetta 2 is not installed. The game needs it: install it with \"softwareupdate --install-rosetta\" in Terminal, or start any Intel app once and accept macOS's offer.".into());
        }
        // (The game uses about 22 GB on the tested 36 GB M4 Max, 2026-12.)
        if mem < 24 << 30 {
            lines.push("The game uses about 22 GB of memory on a Mac. With less than 24 GB it may stop when memory runs out.".into());
        } else if mem < 32 << 30 {
            lines.push("The game uses about 22 GB of memory on a Mac. Close other large programs while playing.".into());
        }
    } else {
        if mem < 15 << 30 {
            lines.push("The game needs 16 GB of memory. It may stop when memory runs out.".into());
        } else if mem < 24 << 30 {
            lines.push("16 GB of memory has not been tested on a real PC. 32 GB is recommended.".into());
            if cfg!(windows) {
                lines.push("Keep Windows' page file on automatic and about 30 GB free on the system drive.".into());
            }
        } else if mem < 30 << 30 && cfg!(windows) {
            lines.push("Keep Windows' page file on automatic and about 30 GB free on the system drive.".into());
        }
        if pc.threads < 8 {
            lines.push("The game was tested with at least 6 processor cores. It may run slowly here.".into());
        }
    }
    if let Some(max) = pc.open_files_max.filter(|&m| m < OPEN_FILES_WANTED) {
        lines.push(format!("This system allows a program at most {max} open files. The game opens many more at once: raise the limit (\"nofile\") to {OPEN_FILES_WANTED} (docs/linux.md)."));
    }
    lines
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_something() {
        let pc = super::read();
        assert!(pc.memory > 0 && pc.threads > 0);
    }
}
