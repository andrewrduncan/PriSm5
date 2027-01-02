//! Looking at a title's thread on Linux (`searchers`): a signal, whose handler notes where the
//! thread stands and rests there itself.

use crate::searchers::{AT, REST_NS, RESTING, SIZE, SLOT};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// How long the watching thread sleeps between its rounds while threads rest.
pub const NAP: Option<Duration> = Some(Duration::from_micros(3));

pub fn pause(d: Duration) {
    std::thread::sleep(d);
}

/// The thread ends its rest itself.
pub fn go_on(_now: Instant) {}
pub fn let_go() {}
pub fn next_end(_now: Instant) -> Option<Duration> {
    None
}

#[cfg(test)]
pub fn own_tid() -> i32 {
    unsafe { libc::gettid() }
}

pub fn alive(tid: i32) -> bool {
    std::path::Path::new(&format!("/proc/self/task/{tid}")).exists()
}

/// The share of the time, in tenths, a searching thread wants a processor at the least.
pub fn share() -> u128 {
    8
}

fn signal() -> i32 {
    crate::platform::sys::rt_signal(9)
}

/// The looked-at thread: notes where it stands, and rests there if it is to.
extern "C" fn on_look(_signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
    let errno = unsafe { libc::__errno_location() };
    let saved = unsafe { *errno };
    let k = unsafe { (*info).si_value().sival_ptr } as usize;
    let Some(s) = SLOT.get(k) else { return };
    // (Given up with this look under way: nothing to note. No other thread gets the slot before
    // `busy` ends below, so it is ended here in every case.)
    if s.tid.load(Ordering::Acquire) == unsafe { libc::gettid() } {
        let uc = unsafe { &*(context as *const libc::ucontext_t) };
        let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
        s.at.store(rip, Ordering::Relaxed);
        let place = AT.load(Ordering::Acquire);
        if place != 0 && RESTING.load(Ordering::Acquire) && rip.wrapping_sub(place) < SIZE.load(Ordering::Relaxed) && s.rests.load(Ordering::Acquire) {
            s.rested.fetch_add(1, Ordering::Relaxed);
            let mut t = libc::timespec { tv_sec: 0, tv_nsec: REST_NS.load(Ordering::Relaxed).min(5_000_000) as i64 };
            while t.tv_nsec > 0 && unsafe { libc::nanosleep(&t, &mut t) } != 0 && unsafe { *errno } == libc::EINTR {}
        }
    }
    s.busy.store(false, Ordering::Release);
    unsafe { *errno = saved };
}

/// Once, on the watching thread, before the first look.
pub fn arm() -> bool {
    unsafe {
        // (Its short sleeps end when they should, not 50 us later.)
        libc::prctl(libc::PR_SET_TIMERSLACK, 1usize, 0, 0, 0);
        let mut a: libc::sigaction = std::mem::zeroed();
        a.sa_sigaction = on_look as *const () as usize;
        // (On the thread's signal stack, so the title's own stack stays untouched.)
        a.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART | libc::SA_ONSTACK;
        libc::sigemptyset(&mut a.sa_mask);
        // (A guest exception that comes during a rest waits for its end: its handler needs the
        // title's own registers, `hle::kernel::guest_exception`.)
        libc::sigaddset(&mut a.sa_mask, crate::platform::sys::rt_signal(8));
        libc::sigaction(signal(), &a, std::ptr::null_mut()) == 0
    }
}

/// Looks at slot `k`'s thread; false when it is gone.
pub fn look(k: usize) -> bool {
    let s = &SLOT[k];
    let tid = s.tid.load(Ordering::Relaxed);
    s.sent.store(tid, Ordering::Relaxed);
    s.busy.store(true, Ordering::Release);
    unsafe {
        let mut i: libc::siginfo_t = std::mem::zeroed();
        i.si_signo = signal();
        i.si_code = libc::SI_QUEUE;
        // (The kernel's layout: three ints and their padding, pid and uid, then the value.)
        *(&raw mut i).cast::<u64>().add(3) = k as u64;
        let sent = libc::syscall(libc::SYS_rt_tgsigqueueinfo, libc::getpid(), tid, signal(), &i) == 0;
        if !sent {
            s.busy.store(false, Ordering::Release);
        }
        sent
    }
}

/// Nanoseconds of processor time the whole process has used so far.
pub fn process_ran() -> Option<u64> {
    let mut t: libc::timespec = unsafe { std::mem::zeroed() };
    (unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) } == 0).then(|| t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64)
}

/// Nanoseconds a thread ran or stood ready to run so far. (The second too: where the searchers are
/// more than the processors none of them gets 80 % of one.)
pub fn wanted_to_run(tid: i32) -> Option<u64> {
    wanted_of(&std::fs::read_to_string(format!("/proc/self/task/{tid}/schedstat")).ok()?)
}

/// Of a `schedstat` line: time run, time waited for a processor, turns.
pub fn wanted_of(line: &str) -> Option<u64> {
    let mut f = line.split_whitespace().map(|v| v.parse::<u64>().ok());
    Some(f.next()?? + f.next()??)
}
