//! Guest threads: each guest thread is a host thread running guest code natively
//! on its own stack, with its TLS slot pointing at the guest thread pointer.

use parking_lot::{Condvar, Mutex};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    // u64 ds_guest_thread_call(entry, a0, a1, *mut saved_rsp)  [sysv64]
    ".globl ds_guest_thread_call",
    "ds_guest_thread_call:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov [rcx], rsp",
    "mov rax, rdi",
    "mov rdi, rsi",
    "mov rsi, rdx",
    // (A thread's first frame has no caller, as on the console: a title that follows its saved frame
    // pointers for a backtrace stops at the zero. Ours comes back from the stack below.)
    "xor ebp, ebp",
    "call rax",
    "ds_guest_thread_resume:",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    // ! ds_guest_thread_exit(saved_rsp, value)  [sysv64]
    ".globl ds_guest_thread_exit",
    "ds_guest_thread_exit:",
    "mov rsp, rdi",
    "mov rax, rsi",
    "jmp ds_guest_thread_resume",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    #[cfg_attr(target_os = "macos", link_name = "\x01ds_guest_thread_call")]
    fn ds_guest_thread_call(entry: u64, a0: u64, a1: u64, saved_rsp: *mut u64) -> u64;
    #[cfg_attr(target_os = "macos", link_name = "\x01ds_guest_thread_exit")]
    fn ds_guest_thread_exit(saved_rsp: u64, value: u64) -> !;
}

// Native arm64 macOS: the same, the entry called translated (`native::call`). The saved stack
// pointer is the host's: `pthread_exit` unwinds to it past any title and host frames.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
std::arch::global_asm!(
    ".globl _ds_guest_thread_call",
    "_ds_guest_thread_call:",
    "stp x29, x30, [sp, #-16]!",
    "mov x29, sp",
    "stp x19, x20, [sp, #-16]!",
    "stp x21, x22, [sp, #-16]!",
    "stp x23, x24, [sp, #-16]!",
    "stp x25, x26, [sp, #-16]!",
    "stp x27, x28, [sp, #-16]!",
    "stp d8, d9, [sp, #-16]!",
    "stp d10, d11, [sp, #-16]!",
    "stp d12, d13, [sp, #-16]!",
    "stp d14, d15, [sp, #-16]!",
    "mov x9, sp",
    "str x9, [x3]",
    "bl {enter}",
    "Lds_guest_thread_resume:",
    "ldp d14, d15, [sp], #16",
    "ldp d12, d13, [sp], #16",
    "ldp d10, d11, [sp], #16",
    "ldp d8, d9, [sp], #16",
    "ldp x27, x28, [sp], #16",
    "ldp x25, x26, [sp], #16",
    "ldp x23, x24, [sp], #16",
    "ldp x21, x22, [sp], #16",
    "ldp x19, x20, [sp], #16",
    "ldp x29, x30, [sp], #16",
    "ret",
    ".globl _ds_guest_thread_exit",
    "_ds_guest_thread_exit:",
    "mov sp, x0",
    "mov x0, x1",
    "b Lds_guest_thread_resume",
    enter = sym native_thread_entry,
);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
extern "C" fn native_thread_entry(entry: u64, a0: u64, a1: u64) -> u64 {
    crate::native::call(entry, &[a0, a1])
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn ds_guest_thread_call(entry: u64, a0: u64, a1: u64, saved_rsp: *mut u64) -> u64;
    fn ds_guest_thread_exit(saved_rsp: u64, value: u64) -> !;
}

// (No title threads without title code or a translation.)
#[cfg(not(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))))]
unsafe fn ds_guest_thread_call(_entry: u64, _a0: u64, _a1: u64, _saved_rsp: *mut u64) -> u64 {
    crate::hostarch::no_title_code("a title thread")
}
#[cfg(not(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))))]
unsafe fn ds_guest_thread_exit(_saved_rsp: u64, _value: u64) -> ! {
    crate::hostarch::no_title_code("a title thread")
}

pub const THREAD_MAGIC: u64 = 0x4453_5448_5245_4144; // "DSTHREAD"
pub const PTHREAD_KEYS_MAX: usize = 256;

/// (The handle a title gets is this object's address, and titles read the thread id from its
/// first 32 bits, as from the console's pthread: Ratchet & Clank's thread wrapper returns it as
/// the thread, 0 meaning creation failed. So the layout is fixed, the id first.)
#[repr(C)]
pub struct GuestThread {
    pub id: u64,
    pub magic: u64,
    pub name: Mutex<String>,
    pub tp: AtomicU64,
    pub entry: u64,
    pub arg: u64,
    pub stack_size: u64,
    pub detached: AtomicBool,
    pub exited: Mutex<Option<u64>>,
    pub exit_cv: Condvar,
    pub saved_rsp: AtomicU64,
    pub errno: AtomicI32,
    pub priority: AtomicI32,
    pub affinity: AtomicU64,
    pub specific: Mutex<Vec<u64>>,
    pub host_tid: AtomicU64,
    /// Set while the thread is blocked inside an HLE wait (stall diagnostics).
    pub wait: Mutex<Option<WaitInfo>>,
    /// Milliseconds since process start when the thread exited (0 = running).
    pub exit_ms: AtomicU64,
    /// Guest exceptions raised on this thread and not yet handled, a bit per signal
    /// (`hle::kernel::guest_exception`).
    pub exc_pending: AtomicU64,
    /// The condition variable of the kernel sync object this thread waits on (0: none), so a
    /// raised exception can wake it.
    pub wait_cv: Mutex<usize>,
}

/// What a guest thread is blocked on inside an HLE wait.
pub struct WaitInfo {
    pub what: &'static str,
    pub obj: u64,
    pub since: std::time::Instant,
    /// Object-specific details (owner, count, ...); must not block.
    pub detail: Option<fn(u64) -> String>,
}

/// Clears the current thread's wait record when dropped.
pub struct WaitGuard(Option<&'static GuestThread>);

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            let w = t.wait.lock().take();
            if let (Some(w), Some(min)) = (w, long_wait_ms()) {
                long_wait(t, &w, min);
            }
        }
    }
}

/// `DS_WAIT_LONG_MS=N` (diagnosis, unset or 0: off): a guest thread's HLE wait of N ms or more is
/// logged when it ends (thread, kind, object, its details then, who last signalled the object and
/// what) and, while a timeline records, drawn on the thread's own track (`gpu::timeline`).
pub fn long_wait_ms() -> Option<u64> {
    static N: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_WAIT_LONG_MS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0))
}

/// The latest signal of each waited-on object (`DS_WAIT_LONG_MS`): by object, the signalling thread's
/// name, when, and what it signalled.
static SIGNALS: Mutex<Option<std::collections::HashMap<u64, (String, std::time::Instant, String)>>> = Mutex::new(None);

/// Object `obj` (as its waits name it, `waiting`) is signalled now by the calling thread, guest or
/// host (nothing unless `DS_WAIT_LONG_MS`).
pub fn note_signal(obj: u64, what: impl FnOnce() -> String) {
    if long_wait_ms().is_none() {
        return;
    }
    let e = (crate::log::thread_name(), std::time::Instant::now(), what());
    SIGNALS.lock().get_or_insert_with(Default::default).insert(obj, e);
}

/// Lines logged for long waits; past `LONG_WAIT_LINES` only counted (job workers idle in long
/// waits all the time), the timeline still gets them.
static LONG_WAITS: AtomicU64 = AtomicU64::new(0);
const LONG_WAIT_LINES: u64 = 4000;

/// Who last signalled a waited-on object, against a wait from `since` to `end`.
fn describe_signal(rec: Option<(String, std::time::Instant, String)>, since: std::time::Instant, end: std::time::Instant) -> String {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    match rec {
        None => "never signalled (since DS_WAIT_LONG_MS)".to_string(),
        Some((who, at, what)) => match at.checked_duration_since(since) {
            Some(d) => format!("last signalled by '{who}' {:.2} ms into the wait ({:.2} ms before its end): {what}", ms(d), ms(end.saturating_duration_since(at))),
            None => format!("last signalled by '{who}' {:.2} ms before the wait began: {what}", ms(since.duration_since(at))),
        },
    }
}

#[test]
fn a_long_wait_says_who_signalled_its_object_and_when() {
    let t0 = std::time::Instant::now();
    let (at, end) = (t0 + std::time::Duration::from_millis(40), t0 + std::time::Duration::from_millis(42));
    assert_eq!(describe_signal(Some(("vblank".into(), at, "equeue 'flip' event (1,-13)".into())), t0, end), "last signalled by 'vblank' 40.00 ms into the wait (2.00 ms before its end): equeue 'flip' event (1,-13)");
    assert_eq!(describe_signal(Some(("w".into(), t0, "sema 's' +1".into())), at, end), "last signalled by 'w' 40.00 ms before the wait began: sema 's' +1");
    assert!(describe_signal(None, t0, end).starts_with("never signalled"));
}

fn long_wait(t: &GuestThread, w: &WaitInfo, min_ms: u64) {
    let took = w.since.elapsed();
    if took.as_millis() < min_ms as u128 {
        return;
    }
    let detail = w.detail.map(|d| d(w.obj)).unwrap_or_default();
    let by = describe_signal(SIGNALS.lock().as_ref().and_then(|m| m.get(&w.obj).cloned()), w.since, std::time::Instant::now());
    let flip = crate::gpu::FRAMES.load(Ordering::Relaxed);
    let name = t.name();
    if LONG_WAITS.fetch_add(1, Ordering::Relaxed) < LONG_WAIT_LINES {
        crate::info!("long wait: thread {} '{name}' {:.1} ms in {} {:#x} (ended at flip {flip}) {detail}; {by}", t.id, took.as_secs_f64() * 1e3, w.what, w.obj);
    }
    crate::gpu::timeline::span_ago(took.as_micros() as u64, || format!("wait {:.1} ms: {} {:#x} {detail}; {by}", took.as_secs_f64() * 1e3, w.what, w.obj));
}

/// Records that the current guest thread is about to block on `obj`.
pub fn waiting(what: &'static str, obj: u64, detail: Option<fn(u64) -> String>) -> WaitGuard {
    let t = current();
    if let Some(t) = t {
        *t.wait.lock() = Some(WaitInfo { what, obj, since: std::time::Instant::now(), detail });
    }
    WaitGuard(t)
}

/// "blocked 1.2s in mutex 0x... <detail>" for a thread inside an HLE wait.
pub fn describe_wait(t: &GuestThread) -> Option<String> {
    let w = t.wait.try_lock()?;
    let w = w.as_ref()?;
    let mut s = format!("blocked {:.2}s in {} {:#x}", w.since.elapsed().as_secs_f64(), w.what, w.obj);
    if let Some(d) = w.detail {
        s.push(' ');
        s.push_str(&d(w.obj));
    }
    Some(s)
}

/// Guest thread id -> name, without blocking (diagnostics).
pub fn name_of(id: u64) -> String {
    match THREADS.try_lock() {
        Some(list) => list.iter().find(|t| t.id == id).map(|t| format!("{id} '{}'", t.name())).unwrap_or_else(|| id.to_string()),
        None => id.to_string(),
    }
}

impl GuestThread {
    pub fn handle(&'static self) -> u64 {
        self as *const _ as u64
    }
    pub fn name(&self) -> String {
        self.name.lock().clone()
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub static THREADS: Mutex<Vec<&'static GuestThread>> = Mutex::new(Vec::new());

thread_local! {
    static CURRENT: Cell<Option<&'static GuestThread>> = const { Cell::new(None) };
}

pub fn current() -> Option<&'static GuestThread> {
    CURRENT.with(|c| c.get())
}

/// Validates a guest-supplied thread handle.
pub fn from_handle(h: u64) -> Option<&'static GuestThread> {
    if h == 0 {
        return None;
    }
    let threads = THREADS.lock();
    threads.iter().copied().find(|t| t.handle() == h && t.magic == THREAD_MAGIC)
}

/// Puts a new thread's object, whose address is the handle the title gets, where it stays for good
/// (nothing frees one: a stale handle names a thread that ended, not other memory). In the
/// runtime's guest-visible memory, not the host heap: a title may take the handle for a number in
/// text. A middleware library prints it with `%p`, which the console's libc writes as bare hex
/// digits, and reads that back with `strtoull(.., 0)`: an address whose first digit is a letter
/// reads as no number, the library throws, and the title ends in its start. The host heap gave
/// such addresses now and then; here every address starts with 7 (`INTERNAL_BASE`).
fn place(t: GuestThread) -> &'static GuestThread {
    // (Unit tests may have no guest range: host memory stands in.)
    if cfg!(test) && !crate::mem::guest_range_reserved() {
        return Box::leak(Box::new(t));
    }
    let l = std::alloc::Layout::new::<GuestThread>();
    let p = crate::mem::arena_alloc(l.size() as u64, l.align().max(16) as u64) as *mut GuestThread;
    unsafe {
        p.write(t);
        &*p
    }
}

pub fn new_thread(name: &str, entry: u64, arg: u64, stack_size: u64, priority: i32) -> &'static GuestThread {
    let t = place(GuestThread {
        magic: THREAD_MAGIC,
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        name: Mutex::new(name.to_string()),
        tp: AtomicU64::new(0),
        entry,
        arg,
        stack_size,
        detached: AtomicBool::new(false),
        exited: Mutex::new(None),
        exit_cv: Condvar::new(),
        saved_rsp: AtomicU64::new(0),
        errno: AtomicI32::new(0),
        priority: AtomicI32::new(priority),
        affinity: AtomicU64::new(0x7F),
        specific: Mutex::new(vec![0; PTHREAD_KEYS_MAX]),
        host_tid: AtomicU64::new(0),
        wait: Mutex::new(None),
        exit_ms: AtomicU64::new(0),
        exc_pending: AtomicU64::new(0),
        wait_cv: Mutex::new(0),
    });
    let tp = crate::tls::alloc_thread_area(t.handle());
    t.tp.store(tp, Ordering::SeqCst);
    THREADS.lock().push(t);
    t
}

/// Runs guest code `entry(a0, a1)` on the current (already entered) thread.
/// Returns when the function returns or the thread calls pthread_exit.
pub fn run_entry(t: &'static GuestThread, entry: u64, a0: u64, a1: u64) -> u64 {
    unsafe { ds_guest_thread_call(entry, a0, a1, t.saved_rsp.as_ptr()) }
}

/// Terminates the current guest thread with `value` (pthread_exit semantics).
pub fn exit_current(value: u64) -> ! {
    let t = current().expect("pthread_exit on a non-guest thread");
    run_key_destructors(t);
    crate::hle::libs::fiber::leave_fibers();
    let rsp = t.saved_rsp.load(Ordering::SeqCst);
    unsafe { ds_guest_thread_exit(rsp, value) }
}

fn finish(t: &'static GuestThread, value: u64) {
    t.exit_ms.store(crate::log::elapsed_ms() as u64, Ordering::SeqCst);
    *t.exited.lock() = Some(value);
    t.exit_cv.notify_all();
    crate::debug!("thread '{}' exited with {:#x}", t.name(), value);
}

thread_local! {
    /// The title's thread-exit destructors of this thread (`register_thread_atexit`), in order.
    static THREAD_ATEXIT: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Registers a destructor the thread's exit calls with `object` (`__cxa_thread_atexit`: the C++
/// runtime's thread_local destructors), the last registered first.
pub fn register_thread_atexit(dtor: u64, object: u64) {
    THREAD_ATEXIT.with(|v| v.borrow_mut().push((dtor, object)));
}

pub fn run_key_destructors(t: &'static GuestThread) {
    // thread_local destructors first, as the C++ runtime runs them before the keys'; one may
    // register another.
    while let Some((dtor, object)) = THREAD_ATEXIT.with(|v| v.borrow_mut().pop()) {
        if dtor != 0 {
            unsafe { crate::hle::call_guest(dtor, &[object]) };
        }
    }
    // POSIX: up to PTHREAD_DESTRUCTOR_ITERATIONS rounds.
    for _ in 0..4 {
        let mut any = false;
        for key in 0..PTHREAD_KEYS_MAX {
            let val = {
                let mut s = t.specific.lock();
                std::mem::replace(&mut s[key], 0)
            };
            if val == 0 {
                continue;
            }
            if let Some(dtor) = crate::hle::kernel::pthread::key_destructor(key) {
                any = true;
                unsafe {
                    crate::hle::call_guest(dtor, &[val]);
                }
            }
        }
        if !any {
            break;
        }
    }
}

#[cfg(windows)]
#[path = "platform/windows/thread.rs"]
mod host;
#[cfg(unix)]
#[path = "platform/unix/thread.rs"]
mod host;
pub use host::*;

/// Live Bink I/O threads: the title's movie player makes one per movie and it exits with it.
static MOVIE_THREADS: AtomicU64 = AtomicU64::new(0);

/// A Bink movie is playing (the PlayStation Studios logo, the attract movie, ...): presentation
/// then follows the display's refresh whatever the frame rate limit (`videoout`), and frame
/// generation stays off.
pub fn movie_playing() -> bool {
    MOVIE_THREADS.load(Ordering::Relaxed) != 0
}

/// The calling thread's stack as (lowest address, size): guest threads run on their host
/// thread's stack, so this is the stack a title asks its own thread's attributes for.
pub fn current_stack() -> Option<(u64, u64)> {
    // (Native arm64: title code runs on a stack of its own, `native::enter_thread`.)
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(s) = crate::native::guest_stack() {
        return Some(s);
    }
    #[cfg(target_os = "linux")]
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return None;
        }
        let (mut addr, mut size) = (std::ptr::null_mut(), 0usize);
        let r = libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        if r == 0 { Some((addr as u64, size as u64)) } else { None }
    }
    #[cfg(target_os = "macos")]
    unsafe {
        let me = libc::pthread_self();
        let top = libc::pthread_get_stackaddr_np(me) as u64;
        let size = libc::pthread_get_stacksize_np(me) as u64;
        Some((top - size, size))
    }
    // (Without it a title's scePthreadAttrGet read address 0: Unity's garbage collector, which
    // takes a thread's stack base as address + size, then scanned no thread's stack for roots and
    // swept objects still in use: God of War on Windows, a finalizer on a cleared object.)
    // (The low end is the reservation's, which fibers leave alone; the top is the TEB's
    // StackBase, which a running fiber replaces with its own: the thread's is kept then.)
    #[cfg(windows)]
    unsafe {
        let (mut lo, mut hi) = (0usize, 0usize);
        windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi);
        let hi = crate::hle::libs::fiber::thread_stack_top().unwrap_or(hi as u64);
        // (The console's stacks are readable to their low end, and a title may read its own whole
        // one for the addresses of its callers. Windows rounds a reservation up to whole MiB and
        // keeps a guard page below the pages in use: the range starts above the last page that
        // can't be read. `spawn_host` puts all it was asked for in use at once.)
        let lo = readable_from(lo as u64, hi, |p| {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
            let r = crate::platform::guestvm::query(p)?;
            Some((r.base + r.size, r.state == MEM_COMMIT && r.protect & (PAGE_GUARD | PAGE_NOACCESS) == 0))
        });
        if hi > lo { Some((lo, hi - lo)) } else { None }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    None
}

/// The lowest address from which [lo, hi) can be read whole; `lo` when nothing up to `hi` can or a
/// question goes unanswered. `region(p)`: where the pages alike from `p` on end, and whether they
/// can be read. (Asked from the low end up: the system describes pages from the one asked about
/// upward, so asked about the top page it names that page as the start.)
#[cfg(any(windows, test))]
fn readable_from(lo: u64, hi: u64, region: impl Fn(u64) -> Option<(u64, bool)>) -> u64 {
    let (mut at, mut from) = (lo, lo);
    while at < hi {
        let Some((end, readable)) = region(at) else { return lo };
        if end <= at {
            return lo;
        }
        if !readable {
            from = end;
        }
        at = end;
    }
    if from < hi { from } else { lo }
}

/// [`current_stack`] for a title, with one warning where it is unknown: a collector that takes
/// its roots' range from it would then scan no stack (a silent None hid that on Windows).
pub fn title_stack() -> Option<(u64, u64)> {
    let s = current_stack();
    if s.is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("a title asking its thread's stack gets none: a garbage collector would scan no stacks"));
    }
    s
}

#[cfg(all(test, target_arch = "x86_64", not(target_os = "macos")))]
mod entry_tests {
    // u64 ds_test_frame_pointer()  [sysv64]: the frame pointer it was entered with.
    std::arch::global_asm!(".globl ds_test_frame_pointer", "ds_test_frame_pointer:", "mov rax, rbp", "ret");
    unsafe extern "sysv64" {
        fn ds_test_frame_pointer() -> u64;
    }

    /// A thread's entry finds no caller's frame: a title's walk over saved frame pointers ends there.
    #[test]
    fn a_threads_entry_starts_the_chain_of_frames() {
        let mut saved = 0u64;
        let got = unsafe { super::ds_guest_thread_call(ds_test_frame_pointer as *const () as u64, 0, 0, &mut saved) };
        assert_eq!(got, 0);
        assert_ne!(saved, 0);
    }
}

#[cfg(test)]
mod stack_tests {
    /// The calling thread's stack is known on every system and holds the caller's locals: a
    /// collector that takes it as its roots' range sees them.
    #[test]
    fn the_calling_threads_stack_holds_its_locals() {
        let local = 0u64;
        let at = std::hint::black_box(&local) as *const u64 as u64;
        let (lo, size) = super::current_stack().expect("the calling thread's stack");
        assert!(size > 0 && lo <= at && at < lo + size, "{at:#x} outside {lo:#x}+{size:#x}");
        // (And a guest thread's, made by `spawn_guest` as `spawn` makes it.)
        let host_stack = (64usize << 10).max(256 << 10) + (1 << 20);
        let (tx, rx) = std::sync::mpsc::channel();
        super::spawn_guest(
            "stack test",
            host_stack,
            Box::new(move || {
                let local = 0u64;
                let at = std::hint::black_box(&local) as *const u64 as u64;
                let _ = tx.send((at, super::current_stack()));
            }),
        )
        .unwrap();
        let (at, stack) = rx.recv().unwrap();
        let (lo, size) = stack.expect("a guest thread's stack");
        assert!(lo <= at && at < lo + size, "{at:#x} outside {lo:#x}+{size:#x}");
        assert!(size as usize >= host_stack, "{size:#x} < {host_stack:#x}");
    }

    /// A stack's range starts above its reserved and guard pages, wherever they end, and keeps
    /// every page in use; the pages are described from the one asked about upward.
    #[test]
    fn a_stack_range_starts_above_the_pages_that_cannot_be_read() {
        let walk = |regions: &[(u64, bool)]| {
            let hi = regions.last().unwrap().0;
            super::readable_from(0x10000, hi, |p| regions.iter().find(|r| p < r.0).copied())
        };
        // Reserved up to the MiB, the guard pages, the pages in use (two protections).
        assert_eq!(walk(&[(0xe0000, false), (0xe3000, false), (0x180000, true), (0x200000, true)]), 0xe3000);
        assert_eq!(walk(&[(0x13000, false), (0x200000, true)]), 0x13000);
        // Readable from the low end; nothing readable; no answer.
        assert_eq!(walk(&[(0x200000, true)]), 0x10000);
        assert_eq!(walk(&[(0x200000, false)]), 0x10000);
        assert_eq!(super::readable_from(0x10000, 0x20000, |_| None), 0x10000);
    }

    /// A guest thread reads its whole stack as it is told of it, from the top to the low end, as a
    /// title does that collects its callers' addresses: no page of it faults.
    #[test]
    fn a_guest_thread_can_read_its_whole_stack() {
        let (tx, rx) = std::sync::mpsc::channel();
        super::spawn_guest(
            "stack read test",
            (256 << 10) + (1 << 20),
            Box::new(move || {
                let (lo, size) = super::current_stack().expect("a guest thread's stack");
                let mut sum = 0u64;
                for at in (0..size / 8).rev().map(|k| lo + k * 8) {
                    sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(at as *const u64) });
                }
                std::hint::black_box(sum);
                let _ = tx.send(size);
            }),
        )
        .unwrap();
        assert!(rx.recv().expect("the thread read its stack to the end") >= (256 << 10) + (1 << 20), "all it was asked for");
    }
}

/// Starts a host thread that runs a guest thread function.
pub fn spawn(t: &'static GuestThread) -> std::io::Result<()> {
    let host_stack = (t.stack_size as usize).max(256 << 10) + (1 << 20);
    spawn_guest(
        &t.name(),
        host_stack,
        Box::new(move || {
            enter(t);
            crate::debug!("thread '{}' start entry={:#x} arg={:#x}", t.name(), t.entry, t.arg);
            // (A movie plays while its Bink I/O thread lives: `movie_playing`.)
            let movie = t.name() == "Bink IO";
            if movie {
                let n = MOVIE_THREADS.fetch_add(1, Ordering::SeqCst) + 1;
                crate::info!("movie playing (Bink I/O thread {} began; {n} live)", t.id);
                crate::input::rec::mark("movie");
                crate::moviesync::began();
            } else if t.name() == "Bink Snd" {
                crate::moviesync::ended();
            }
            let v = run_entry(t, t.entry, t.arg, 0);
            run_key_destructors(t);
            if movie {
                let n = MOVIE_THREADS.fetch_sub(1, Ordering::SeqCst) - 1;
                crate::info!("movie ended (Bink I/O thread {} exited; {n} live)", t.id);
                if n == 0 {
                    crate::moviesync::ended();
                }
            }
            finish(t, v);
        }),
    )
    .map(|_| ())
}

pub fn join(t: &'static GuestThread) -> u64 {
    let mut g = t.exited.lock();
    let _w = if g.is_none() { Some(waiting("join", t.handle(), Some(|h| format!("thread {}", unsafe { &*(h as *const GuestThread) }.name())))) } else { None };
    while g.is_none() {
        crate::hle::kernel::guest_exception::wait(&t.exit_cv, &mut g);
    }
    g.unwrap()
}

#[cfg(test)]
mod handle_tests {
    /// The number a title's libc reads back from a thread handle it printed with `%p`: hex digits
    /// without a prefix, read by `strtoull(text, &end, 0)`; None where nothing was read.
    fn read_back(handle: u64) -> Option<u64> {
        let text = format!("{handle:x}");
        let base = if text.starts_with('0') { 8 } else { 10 };
        let n = text.find(|c: char| !c.is_digit(base)).unwrap_or(text.len());
        if n == 0 { None } else { u64::from_str_radix(&text[..n], base).ok() }
    }

    /// Every thread handle, printed and read back as a number, gives one. In a process of its own,
    /// for the guest range.
    #[test]
    fn a_thread_handle_printed_as_text_reads_back_as_a_number() {
        // (What the host heap could give, and what a title then read.)
        assert_eq!(read_back(0xfc87a10), None);
        assert_eq!(read_back(0x7c9a1e0), Some(7));
        // (The whole range the handles come from starts with a digit.)
        assert!(read_back(crate::mem::INTERNAL_BASE).is_some() && read_back(crate::mem::GUEST_END - 1).is_some());
        // (Between the two ends the first hex digit, bits 40 to 43, only grows: a digit at both ends is
        // one everywhere.)
        let (lo, hi) = (crate::mem::INTERNAL_BASE >> 40, (crate::mem::GUEST_END - 1) >> 40);
        assert!(1 <= lo && lo <= hi && hi <= 9, "{lo:x}..{hi:x}");

        const CHILD: &str = "PRISM5_THREAD_HANDLE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "thread::handle_tests::a_thread_handle_printed_as_text_reads_back_as_a_number", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        crate::mem::reserve_guest_range().unwrap();
        let mut last = 0;
        for i in 0..300 {
            let t = super::new_thread("handle test", 0x1000 + i, i, 1 << 20, 700);
            let h = t.handle();
            assert!((crate::mem::INTERNAL_BASE..crate::mem::GUEST_END).contains(&h), "{h:#x}");
            assert!(read_back(h).is_some(), "{h:#x}");
            assert!(h != last && std::ptr::eq(super::from_handle(h).unwrap(), t) && t.entry == 0x1000 + i && t.name() == "handle test");
            last = h;
        }
    }
}
