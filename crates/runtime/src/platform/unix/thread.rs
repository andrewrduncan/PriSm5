use super::*;

pub fn enter(t: &'static GuestThread) {
    CURRENT.with(|c| c.set(Some(t)));
    crate::tls::set_current_tp(t.tp.load(Ordering::SeqCst));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    crate::native::enter_thread(t.tp.load(Ordering::SeqCst), t.stack_size);
    crate::log::set_thread_name(&t.name());
    crate::platform::fpu::enter();
    t.host_tid.store(unsafe { (crate::platform::sys::gettid() as i64) } as u64, Ordering::SeqCst);
}

pub fn apply_guest_cpus(mask: u64) {
    // The mask uses host logical CPU numbers, matching the development control on Windows.
    let tids: Vec<_> = THREADS.lock().iter().filter(|t| t.exited.try_lock().is_some_and(|e| e.is_none()))
        .map(|t| t.host_tid.load(Ordering::Relaxed) as libc::pid_t).filter(|&t| t != 0).collect();
    // The launch affinity is a ceiling, including for live guest_cpus overrides.
    let process = crate::platform::sys::process_cpu_mask();
    if process == 0 {
        crate::warn!("read process CPU affinity: {}", std::io::Error::last_os_error()); return;
    }
    let set = if mask != 0 { process & mask as usize } else { process };
    for tid in tids {
        if crate::platform::sys::set_thread_cpus(tid as i32, set) != 0 {
            crate::warn!("thread {tid} affinity {mask:#x}: {}", std::io::Error::last_os_error());
        }
    }
}

pub fn apply_power_optout(_on: bool) {
    crate::warn!("Windows power-throttling control is unavailable on Linux");
}
pub fn sampler_priority() {
    crate::warn!("Linux sampler priority elevation is not implemented");
}
pub fn short_sleep(d: std::time::Duration) {
    if d.is_zero() { std::thread::yield_now(); } else { std::thread::sleep(d); }
}

pub struct Waker { signaled: Mutex<bool>, cv: Condvar }
impl Waker {
    pub fn new() -> Self { Self { signaled: Mutex::new(false), cv: Condvar::new() } }
    pub fn wake(&self) { *self.signaled.lock() = true; self.cv.notify_one(); }
}
pub fn sleep_or_wake(d: std::time::Duration, waker: &Waker) -> bool {
    let deadline = std::time::Instant::now() + d;
    let mut signaled = waker.signaled.lock();
    while !*signaled {
        if waker.cv.wait_until(&mut signaled, deadline).timed_out() && !*signaled { return false; }
    }
    *signaled = false;
    true
}

/// Starts a thread that runs guest code on a stack below 1 TiB, as on the console, where titles
/// see their threads' stacks in their address space (ChakraCore indexes a bitmap covering the
/// title's 1 TiB with stack addresses; a host stack at 0x7f.. lands far outside it). Linux: at the
/// top of the title's area, [`STACK_BASE`, `STACK_END`), above the GPU's mirror of guest memory
/// (`gpu::resident`, which maps its own views across [MIRROR_BASE, MIRROR_END)): a reservation
/// named for the thread in the guest memory map (titles' mappings go elsewhere) over private host
/// pages outside the guest memory's machinery (sections, write tracking), as the thread's TLS
/// block lives at the stack's top and must never be remapped under it; a no-access page below
/// each. Its stack is unmapped once the thread has ended. macOS: a host stack. Returns the
/// thread's end flag.
pub fn spawn_guest(name: &str, stack_size: usize, f: Box<dyn FnOnce() + Send>) -> std::io::Result<std::sync::Arc<std::sync::atomic::AtomicBool>> {
    use std::sync::{Arc, atomic::AtomicBool};
    reap_guest_stacks();
    let done = Arc::new(AtomicBool::new(false));
    let size = crate::mem::align_up(stack_size as u64, 64 << 10);
    let Some(base) = guest_stack_map(name, size) else {
        if cfg!(target_os = "linux") {
            crate::warn!("thread '{name}': no room for a {size:#x}-byte stack in the guest stack range; a host stack used");
        }
        let d = done.clone();
        spawn_host(name, stack_size, Box::new(move || { f(); d.store(true, std::sync::atomic::Ordering::Release); }))?;
        return Ok(done);
    };
    struct Start { name: String, f: Box<dyn FnOnce() + Send>, done: Arc<AtomicBool> }
    extern "C" fn start(p: *mut libc::c_void) -> *mut libc::c_void {
        let s = unsafe { Box::from_raw(p as *mut Start) };
        let mut n = [0u8; 16];
        let len = s.name.len().min(15);
        n[..len].copy_from_slice(&s.name.as_bytes()[..len]);
        #[cfg(target_os = "linux")]
        unsafe { libc::pthread_setname_np(libc::pthread_self(), n.as_ptr() as *const libc::c_char) };
        #[cfg(target_os = "macos")]
        unsafe { libc::pthread_setname_np(n.as_ptr() as *const libc::c_char) };
        crate::log::set_thread_name(&s.name);
        // (A panic must not unwind out of this function: it ends the thread, reported, as a
        // panic ends a Rust-made thread.)
        let f = s.f;
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _signals = crate::platform::signals::SignalStack::new().expect("guest signal stack");
            f();
        }))
        .is_ok();
        if !ok {
            PANICKED.lock().push(std::sync::Arc::as_ptr(&s.done) as usize);
        }
        s.done.store(true, std::sync::atomic::Ordering::Release);
        std::ptr::null_mut()
    }
    let arg = Box::into_raw(Box::new(Start { name: name.to_string(), f, done: done.clone() }));
    let mut tid: libc::pthread_t = unsafe { std::mem::zeroed() };
    let r = unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        libc::pthread_attr_init(&mut attr);
        pthread_attr_setstack(&mut attr, (base + GUARD) as *mut libc::c_void, size as usize);
        let r = libc::pthread_create(&mut tid, &attr, start, arg as *mut libc::c_void);
        libc::pthread_attr_destroy(&mut attr);
        r
    };
    if r != 0 {
        drop(unsafe { Box::from_raw(arg) });
        guest_stack_unmap(base, GUARD + size);
        return Err(std::io::Error::from_raw_os_error(r));
    }
    GUEST_STACKS.lock().push(GuestStack { tid, base, len: GUARD + size, done: done.clone() });
    Ok(done)
}

unsafe extern "C" {
    // (Not bound by `libc` for every target; POSIX, in glibc and libSystem.)
    fn pthread_attr_setstack(attr: *mut libc::pthread_attr_t, addr: *mut libc::c_void, size: libc::size_t) -> libc::c_int;
}

/// The end flags of guest threads that ended in a panic.
static PANICKED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Whether the guest thread with end flag `done` ended in a panic.
pub fn guest_thread_panicked(done: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> bool {
    PANICKED.lock().contains(&(std::sync::Arc::as_ptr(done) as usize))
}

/// The no-access page below each guest stack.
const GUARD: u64 = crate::mem::PAGE;
/// The guest stacks' range: the top 4 GiB of the title's area (below 0xFC_0000_0000, the end of
/// the console's user area). (Below the guest range, from 4 GiB, Astro Bot's shadow pass
/// overflowed its command buffer at ~114 s of the regression run, 2 of 2 runs, cause not known;
/// [8, 12) GiB is the CUDA window, `mem::CUDA_LO`; from GUEST_BASE the GPU mirror remapped them.)
const STACK_BASE: u64 = 0xFB_0000_0000;
const STACK_END: u64 = 0xFC_0000_0000;

struct GuestStack { tid: libc::pthread_t, base: u64, len: u64, done: std::sync::Arc<std::sync::atomic::AtomicBool> }
unsafe impl Send for GuestStack {}
static GUEST_STACKS: Mutex<Vec<GuestStack>> = Mutex::new(Vec::new());
/// Maps a guest stack (guard page first); its base.
#[cfg(target_os = "linux")]
fn guest_stack_map(name: &str, size: u64) -> Option<u64> {
    use crate::mem::{self, VmaKind};
    let total = GUARD + size;
    let mut m = mem::MEM.lock();
    let at = m.find_free(STACK_BASE, total, 64 << 10, STACK_END)?;
    m.map(at, total, VmaKind::Reserved, 0, 0, 0, &format!("stack {name}")).ok()?;
    let p = unsafe {
        libc::mmap((at + GUARD) as *mut libc::c_void, size as usize, libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_FIXED | libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE, -1, 0)
    };
    if p == libc::MAP_FAILED {
        m.unmap_range(at, at + total);
        return None;
    }
    Some(at)
}

#[cfg(not(target_os = "linux"))]
fn guest_stack_map(_name: &str, _size: u64) -> Option<u64> {
    None
}

/// Frees an ended thread's stack: its range back to no-access (as the guest range's unmapped
/// memory is) and out of the guest memory map.
fn guest_stack_unmap(base: u64, len: u64) {
    unsafe {
        libc::mmap(base as *mut libc::c_void, len as usize, libc::PROT_NONE, libc::MAP_FIXED | libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE, -1, 0);
    }
    crate::mem::MEM.lock().unmap_range(base, base + len);
}

/// Joins the guest threads that have ended and unmaps their stacks.
fn reap_guest_stacks() {
    let ended: Vec<GuestStack> = {
        let mut g = GUEST_STACKS.lock();
        let (ended, live) = std::mem::take(&mut *g).into_iter().partition(|s| s.done.load(std::sync::atomic::Ordering::Acquire));
        *g = live;
        ended
    };
    for s in ended {
        unsafe { libc::pthread_join(s.tid, std::ptr::null_mut()) };
        guest_stack_unmap(s.base, s.len);
    }
}

pub fn spawn_host(name: &str, stack_size: usize, f: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
    std::thread::Builder::new().name(name.into()).stack_size(stack_size).spawn(move || {
        let _signals = crate::platform::signals::SignalStack::new().expect("guest signal stack");
        f();
    }).map(|_| ())
}

#[cfg(test)]
mod tests {
    #[test]
    fn wake_before_sleep_is_retained_and_auto_reset() {
        let w = super::Waker::new();
        w.wake();
        assert!(super::sleep_or_wake(std::time::Duration::ZERO, &w));
        assert!(!super::sleep_or_wake(std::time::Duration::from_millis(1), &w));
    }

    #[test]
    fn native_guest_thread_tls_join_and_exit() {
        use crate::thread;
        use std::sync::atomic::Ordering;
        guest! {
        unsafe extern "sysv64" fn entry(value: u64, _unused: u64) -> u64 {
            let tp: u64;
            unsafe { std::arch::asm!("mov {}, gs:[0x1480]", out(reg) tp, options(nostack, readonly, preserves_flags)); }
            let me = thread::current().unwrap();
            if tp != me.tp.load(Ordering::Relaxed) || unsafe { *(tp as *const u64) } != tp { return 0; }
            // This host allocation must still use libc's FS while guest GS is installed.
            let host = vec![value; 64];
            if value & 1 != 0 { thread::exit_current(host[31] + 1); }
            host[31] + 1
        }
        }
        crate::tls::init_slot().unwrap();
        let threads: Vec<_> = (40..48).map(|value| {
            let t = thread::new_thread("linux-guest-test", entry as *const () as u64, value, 1 << 20, 700);
            thread::spawn(t).unwrap();
            (t, value)
        }).collect();
        for (t, value) in threads { assert_eq!(thread::join(t), value + 1); }
    }

}
