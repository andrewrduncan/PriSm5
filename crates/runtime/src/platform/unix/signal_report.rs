//! Fatal-only diagnostics. Read current mappings at the fault, including dlopen'd drivers.
//! No loader lock, allocation, logger, TLS or file formatting in the signal path.
use super::Line;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};

static CRASH_FD: AtomicI32 = AtomicI32::new(-1);
struct Slot {
    tid: AtomicI32,
    text: [AtomicU8; 1024],
}
static COMPILES: [Slot; 64] = [const { Slot {
    tid: AtomicI32::new(0), text: [const { AtomicU8::new(0) }; 1024],
} }; 64];

/// Open before compiling, never from the handler. Same driver-scoped quarantine as Windows.
pub fn compiler_crash_file(path: &std::path::Path) {
    use std::os::fd::IntoRawFd;
    if let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let fd = f.into_raw_fd();
        if CRASH_FD.compare_exchange(-1, fd, Ordering::AcqRel, Ordering::Acquire).is_err() {
            unsafe { libc::close(fd); }
        }
    }
}

/// Preformat the driver id and compile key outside the handler. Fixed atomic slots also let
/// a driver's own crashing worker report the caller(s), without attributing their pipeline.
pub struct CompileNote(Option<usize>);
impl CompileNote {
    pub fn new(text: &str) -> Self {
        let tid = unsafe { (crate::platform::sys::gettid() as i64) as i32 };
        for (i, s) in COMPILES.iter().enumerate() {
            if s.tid.compare_exchange(0, -1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                for (j, b) in s.text.iter().enumerate() {
                    b.store(if j < 1023 { text.as_bytes().get(j).copied().unwrap_or(0) } else { 0 }, Ordering::Relaxed);
                }
                s.tid.store(tid, Ordering::Release);
                return Self(Some(i));
            }
        }
        Self(None)
    }
}
impl Drop for CompileNote {
    fn drop(&mut self) {
        if let Some(i) = self.0 { COMPILES[i].tid.store(0, Ordering::Release); }
    }
}

/// The markers on disk of the compiles under way (`compile_journal`): the compiling thread and
/// its marker, open for appending. Whoever takes a descriptor out of its slot owns it, so none
/// is written to after its file was closed (the number could by then be another file's).
struct Marker {
    tid: AtomicI32,
    fd: AtomicI32,
}
static MARKERS: [Marker; 256] = [const { Marker { tid: AtomicI32::new(0), fd: AtomicI32::new(-1) } }; 256];
/// The compiles in flight a next start reads (`pcache::Inflight`): the file, where its slots
/// begin, how long each is, and the thread compiling in each (0: none).
static INFLIGHT: [AtomicI32; 3] = [const { AtomicI32::new(-1) }; 3];
static INFLIGHT_TIDS: [AtomicI32; 256] = [const { AtomicI32::new(0) }; 256];
/// The process ends in a way that says nothing of its compiles (`end_compiles`).
static ENDED: AtomicBool = AtomicBool::new(false);

fn this_thread() -> i32 {
    unsafe { (crate::platform::sys::gettid() as i64) as i32 }
}

/// One compile's marker, for as long as the compile runs.
#[derive(Debug)]
pub struct CompileMarker {
    slot: Option<usize>,
    file: Option<std::fs::File>,
}
impl CompileMarker {
    /// `file`: the marker, its try written. (With every slot taken it is only kept open: such a
    /// compile counts as interrupted however the process ends.)
    pub fn new(file: std::fs::File) -> Self {
        use std::os::fd::IntoRawFd;
        for (i, s) in MARKERS.iter().enumerate() {
            if s.tid.compare_exchange(0, this_thread(), Ordering::SeqCst, Ordering::Relaxed).is_ok() {
                s.fd.store(file.into_raw_fd(), Ordering::SeqCst);
                // (A process ending meanwhile: `end_compiles` met the slot, or is seen here.)
                if ENDED.load(Ordering::SeqCst) {
                    unsafe { end_marker(s) };
                }
                return Self { slot: Some(i), file: None };
            }
        }
        Self { slot: None, file: Some(file) }
    }

    /// The marker back; None once the ending process has written to it.
    pub fn take(&mut self) -> Option<std::fs::File> {
        use std::os::fd::FromRawFd;
        if let Some(i) = self.slot.take() {
            let fd = MARKERS[i].fd.swap(-1, Ordering::SeqCst);
            MARKERS[i].tid.store(0, Ordering::SeqCst);
            return (fd >= 0).then(|| unsafe { std::fs::File::from_raw_fd(fd) });
        }
        self.file.take()
    }
}
impl Drop for CompileMarker {
    fn drop(&mut self) {
        drop(self.take());
    }
}

/// Signal safe. The marker's last line says that this process ended without the compile's doing.
unsafe fn end_marker(m: &Marker) {
    let fd = m.fd.swap(-1, Ordering::SeqCst);
    if fd < 0 {
        return;
    }
    let mut text = [0u8; 24];
    let mut at = text.len() - 1;
    text[at] = b'\n';
    let mut n = std::process::id();
    loop {
        at -= 1;
        text[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    at -= 6;
    text[at..at + 6].copy_from_slice(b"ended ");
    unsafe { libc::write(fd, text[at..].as_ptr().cast(), text.len() - at) };
}

/// The file of the compiles in flight, kept open by its owner for the process's life.
pub fn inflight_table(fd: i32, first: i32, each: i32) {
    INFLIGHT[1].store(first, Ordering::SeqCst);
    INFLIGHT[2].store(each, Ordering::SeqCst);
    INFLIGHT[0].store(fd, Ordering::SeqCst);
}

/// This thread's slot in it was just written: a compile began (`true`) or ended.
pub fn inflight_slot(slot: u32, compiling: bool) {
    let Some(t) = INFLIGHT_TIDS.get(slot as usize) else { return };
    t.store(if compiling { this_thread() } else { 0 }, Ordering::SeqCst);
    if compiling && ENDED.load(Ordering::SeqCst) {
        unsafe { clear_inflight(slot as usize) };
    }
}

/// Signal safe.
unsafe fn clear_inflight(slot: usize) {
    let [fd, first, each] = [0, 1, 2].map(|i| INFLIGHT[i].load(Ordering::SeqCst));
    if fd >= 0 {
        let zero = [0u8; 16];
        unsafe { libc::pwrite(fd, zero.as_ptr().cast(), zero.len().min(each as usize), first as libc::off_t + slot as libc::off_t * each as libc::off_t) };
    }
}

/// The process ends and its compiles did not end it: none of them counts as interrupted at the
/// next start, except thread `except`'s (0: none). Signal safe; the compiles may still run.
pub fn end_compiles(except: i32) {
    end_markers(except);
    // (And the preparation's entries, whose work is more than the driver's compile.)
    crate::gpu::before_play::end_entries(except);
}

/// `end_compiles` for an end asked for from outside, whose signal any thread may get.
pub fn end_compiles_asked() {
    end_markers(0);
    crate::gpu::before_play::asked_to_end_entries();
}

fn end_markers(except: i32) {
    ENDED.store(true, Ordering::SeqCst);
    for m in &MARKERS {
        let tid = m.tid.load(Ordering::SeqCst);
        if tid != 0 && tid != except {
            unsafe { end_marker(m) };
        }
    }
    for (i, t) in INFLIGHT_TIDS.iter().enumerate() {
        let tid = t.load(Ordering::SeqCst);
        if tid != 0 && tid != except {
            unsafe { clear_inflight(i) };
        }
    }
}

/// A fatal fault on thread `tid` at `rip`: which compiles it speaks against. On a compiling thread
/// that thread's alone; in the game's own code none (Unreal's watchdog faults on purpose once the
/// frames stop); anywhere else all of them, as a driver's own worker may be compiling for any.
fn judge_compiles(tid: i32, rip: u64) {
    let compiling = MARKERS.iter().any(|m| m.tid.load(Ordering::SeqCst) == tid)
        || INFLIGHT_TIDS.iter().any(|t| t.load(Ordering::SeqCst) == tid)
        || COMPILES.iter().any(|s| s.tid.load(Ordering::SeqCst) == tid);
    let game = (crate::mem::module_base()..crate::mem::module_end()).contains(&rip);
    crate::gpu::before_play::failed_entries(tid, !compiling && !game);
    if compiling {
        end_compiles(tid);
    } else if game {
        end_compiles(0);
    }
}

fn mapping(line: &[u8]) -> Option<(u64, u64, u64)> {
    fn hex(v: &[u8]) -> Option<u64> {
        if v.is_empty() { return None; }
        v.iter().try_fold(0u64, |a, b| {
            let n = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, _ => return None };
            a.checked_mul(16)?.checked_add(n as u64)
        })
    }
    let mut w = line.split(|b| *b == b' ').filter(|w| !w.is_empty());
    let mut range = w.next()?.split(|b| *b == b'-');
    let start = hex(range.next()?)?;
    let end = hex(range.next()?)?;
    w.next()?; // permissions
    Some((start, end, hex(w.next()?)?))
}

unsafe fn emit(line: &Line, fd: i32) {
    unsafe { line.write(libc::STDERR_FILENO); if fd >= 0 { line.write(fd); } }
}
unsafe fn read_memory(addr: u64, bytes: &mut [u8]) -> usize {
    unsafe { crate::platform::sys::read_memory(addr, bytes.as_mut_ptr().cast(), bytes.len()).max(0) as usize }
}

pub(super) unsafe fn fatal(rip: u64, rsi: u64, words: &[u64], fd: i32) {
    let tid = this_thread();
    judge_compiles(tid, rip);
    let mut name = [0u8; 16];
    crate::platform::sys::thread_name(&mut name);
    let mut l = Line { bytes: [0; 2048], used: 0 };
    l.text(b"fault tid="); l.hex(tid as u64); l.text(b" name=");
    l.text(&name[..name.iter().position(|b| *b == 0).unwrap_or(name.len())]);
    l.text(b"\nrip bytes:");
    let mut bytes = [0u8; 32];
    let n = unsafe { read_memory(rip, &mut bytes) };
    for b in &bytes[..n] {
        l.text(&[b' ', b"0123456789abcdef"[(b >> 4) as usize], b"0123456789abcdef"[(b & 15) as usize]]);
    }
    if n == 0 { l.text(b" unreadable"); }
    l.text(b"\n"); unsafe { emit(&l, fd); }
    // NVIDIA's compiler fatal callback takes a message pointer in RSI. Read it safely even
    // for other faults; never dereference a register directly or assume it is a C string.
    let mut message = [0u8; 512];
    let n = unsafe { read_memory(rsi, &mut message) };
    if n != 0 {
        l.used = 0; l.text(b"rsi pointee (printable; may be compiler diagnostic): ");
        for &b in &message[..n] {
            if b == 0 { break; }
            l.text(&[if b.is_ascii_graphic() || b == b' ' { b } else { b'.' }]);
        }
        l.text(b"\n"); unsafe { emit(&l, fd); }
    }
    // Stream /proc, rather than a fixed full snapshot that truncates late mappings or one
    // captured at startup before the driver loads its compiler. Bounded memory, raw syscalls.
    let maps = unsafe { crate::platform::sys::raw_open(c"/proc/self/maps".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    let mut compiler = false;
    let mut found = [false; 25];
    if maps >= 0 {
        let mut buf = [0u8; 4096];
        let mut row = [0u8; 1536];
        let mut used = 0;
        loop {
            let n = unsafe { crate::platform::sys::raw_read(maps, buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 { break; }
            for &b in &buf[..n as usize] {
                if b != b'\n' { if used < row.len() { row[used] = b; used += 1; } continue; }
                if let Some((base, end, offset)) = mapping(&row[..used]) {
                    for (i, addr) in std::iter::once(rip).chain(words.iter().copied()).enumerate() {
                        if addr < base || addr >= end { continue; }
                        found[i] = true;
                        if i == 0 { compiler = row[..used].windows(b"libnvidia-gpucomp.so".len()).any(|w| w == b"libnvidia-gpucomp.so"); }
                        l.used = 0;
                        if i == 0 { l.text(b"rip mapping "); } else { l.text(b"stack["); l.hex((i - 1) as u64); l.text(b"] mapping "); }
                        l.hex(addr); l.text(b" file_offset="); l.hex(offset + addr - base);
                        l.text(b" "); l.text(&row[..used]); l.text(b"\n"); unsafe { emit(&l, fd); }
                    }
                }
                used = 0;
            }
        }
        unsafe { crate::platform::sys::raw_close(maps); }
    }
    for (i, addr) in std::iter::once(rip).chain(words.iter().copied()).enumerate() {
        if !found[i] {
            l.used = 0; l.text(b"unmapped address index (rip=0): "); l.hex(i as u64);
            l.text(b" address="); l.hex(addr); l.text(b"\n"); unsafe { emit(&l, fd); }
        }
    }
    for s in &COMPILES {
        let owner = s.tid.load(Ordering::Acquire);
        if owner <= 0 { continue; }
        let mut note = Line { bytes: [0; 2048], used: 0 };
        for b in &s.text {
            let b = b.load(Ordering::Relaxed);
            if b == 0 { break; }
            note.text(&[b]);
        }
        if s.tid.load(Ordering::Acquire) != owner { continue; }
        l.used = 0; l.text(b"active pipeline tid="); l.hex(owner as u64);
        l.text(if owner == tid { b" (faulting thread): " } else { b" (other thread; not attributed): " });
        l.text(&note.bytes[..note.used]); l.text(b"\n"); unsafe { emit(&l, fd); }
        // Only a confirmed compiler mapping on the caller's own thread. Never blacklist all
        // in-flight compiles because an internal driver worker died without attribution.
        if compiler && owner == tid && CRASH_FD.load(Ordering::Relaxed) >= 0 {
            note.text(b"\n");
            unsafe { note.write(CRASH_FD.load(Ordering::Relaxed)); }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn map_offsets_and_malformed_rows() {
        assert_eq!(super::mapping(b"7fc044d98000-7fc049599000 r-xp 00398000 00:01 123 /lib/driver.so"), Some((0x7fc044d98000, 0x7fc049599000, 0x398000)));
        assert_eq!(0x398000 + 0x7fc044d9b07eu64 - 0x7fc044d98000, 0x39b07e);
        for s in [b"".as_slice(), b"bad", b"ffffffffff0ffffff-ff r-xp 0"] { assert!(super::mapping(s).is_none()); }
    }
    #[test]
    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), ignore = "about NVIDIA's Linux driver: its library is recognized in /proc/self/maps, and the stub is x86 code")]
    fn attributed_compiler_fault_persists_only_its_note() {
        const CHILD: &str = "PRISM5_COMPILER_FAULT_TEST";
        if let Some(path) = std::env::var_os(CHILD) {
            use std::os::fd::AsRawFd;
            let root = std::path::PathBuf::from(path);
            super::super::ensure_installed().unwrap();
            let _stack = super::super::SignalStack::new().unwrap();
            super::compiler_crash_file(&root.join("crashed.txt"));
            let _note = super::CompileNote::new("c0000000000000123 test-driver compute pipeline");
            // A file-backed executable stub, named for the mapping classifier. Exercises the
            // same native signal path without loading Vulkan or deliberately crashing a driver.
            let path = root.join("libnvidia-gpucomp.so.test");
            std::fs::write(&path, [0x0f, 0x0b]).unwrap();
            let file = std::fs::File::open(path).unwrap();
            unsafe {
                let code = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ | libc::PROT_EXEC, libc::MAP_PRIVATE, file.as_raw_fd(), 0);
                assert_ne!(code, libc::MAP_FAILED);
                std::mem::transmute::<*mut libc::c_void, extern "C" fn()>(code)();
            }
        } else {
            let root = std::env::temp_dir().join(format!("prism5-compiler-fault-{}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "platform::signals::report::tests::attributed_compiler_fault_persists_only_its_note", "--nocapture"])
                .env(CHILD, &root).output().unwrap();
            let note = std::fs::read_to_string(root.join("crashed.txt")).unwrap();
            std::fs::remove_dir_all(root).unwrap();
            assert_eq!(out.status.code(), Some(132), "{}", String::from_utf8_lossy(&out.stderr));
            assert_eq!(note, "c0000000000000123 test-driver compute pipeline\n");
        }
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn fatal_ud2_reports_mapping_bytes_and_current_compile() {
        const CHILD: &str = "PRISM5_SIGILL_TEST";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "platform::signals::report::tests::fatal_ud2_reports_mapping_bytes_and_current_compile", "--nocapture"])
                .env(CHILD, "1").output().unwrap();
            assert_eq!(out.status.code(), Some(132));
            let text = String::from_utf8_lossy(&out.stderr);
            for needle in ["rip bytes: 0f 0b", "rip mapping", "file_offset=", "stack[", "active pipeline tid=", "(faulting thread): c0000000000000123 test-driver test compile"] { assert!(text.contains(needle), "missing {needle}: {text}"); }
        } else {
            super::super::ensure_installed().unwrap();
            let _stack = super::super::SignalStack::new().unwrap();
            let _note = super::CompileNote::new("c0000000000000123 test-driver test compile");
            unsafe { std::arch::asm!("ud2", options(noreturn)); }
        }
    }
}
