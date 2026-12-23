//! Thread creation/lifetime, attributes, keys and once-control.

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::thread::{self, GuestThread, PTHREAD_KEYS_MAX};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicI32, Ordering};

pub const PRIO_DEFAULT: i32 = 700;
pub const DEFAULT_STACK: u64 = 2 << 20;
const ATTR_MAGIC: u64 = 0x4242_4154_5452_0001;

#[repr(C)]
pub struct Attr {
    magic: u64,
    pub stack_size: u64,
    pub stack_addr: u64,
    pub guard_size: u64,
    pub detach: i32,
    pub policy: i32,
    pub priority: i32,
    pub inherit: i32,
    pub affinity: u64,
    pub scope: i32,
}

impl Default for Attr {
    fn default() -> Self {
        Attr {
            magic: ATTR_MAGIC,
            stack_size: DEFAULT_STACK,
            stack_addr: 0,
            guard_size: 0x1000,
            detach: 0,
            policy: 1,
            priority: PRIO_DEFAULT,
            inherit: 4, // PTHREAD_EXPLICIT_SCHED
            affinity: 0x7F,
            scope: 0,
        }
    }
}

unsafe fn attr_ref<'a>(slot: *mut u64) -> Option<&'a mut Attr> {
    if slot.is_null() {
        return None;
    }
    let p = unsafe { *slot } as *mut Attr;
    if p.is_null() || unsafe { (*p).magic } != ATTR_MAGIC {
        return None;
    }
    Some(unsafe { &mut *p })
}

fn attr_init(slot: *mut u64) -> i32 {
    if slot.is_null() {
        return EINVAL;
    }
    let a = Box::into_raw(Box::new(Attr::default()));
    unsafe { *slot = a as u64 };
    0
}

fn attr_destroy(slot: *mut u64) -> i32 {
    unsafe {
        match attr_ref(slot) {
            Some(a) => {
                a.magic = 0;
                drop(Box::from_raw(a as *mut Attr));
                *slot = 0;
                0
            }
            None => EINVAL,
        }
    }
}

fn create(out: *mut u64, attr: *mut u64, entry: u64, arg: u64, name: &str) -> i32 {
    if out.is_null() || entry == 0 {
        return EINVAL;
    }
    let def = Attr::default();
    let a = unsafe { attr_ref(attr) }.map(|a| a as &Attr).unwrap_or(&def);
    let stack = if a.stack_size == 0 { DEFAULT_STACK } else { a.stack_size };
    let t = thread::new_thread(name, entry, arg, stack, a.priority);
    t.affinity.store(a.affinity, Ordering::Relaxed);
    if a.detach != 0 {
        t.detached.store(true, Ordering::Relaxed);
    }
    if a.stack_addr != 0 {
        crate::debug!("thread '{name}': guest-supplied stack {:#x} ignored (host stack used)", a.stack_addr);
    }
    unsafe { *out = t.handle() };
    crate::info!(
        "create thread '{}' id={} entry={} arg={:#x} stack={:#x} prio={}",
        name,
        t.id,
        crate::loader::describe_addr(entry),
        arg,
        stack,
        a.priority
    );
    match thread::spawn(t) {
        Ok(()) => 0,
        Err(e) => {
            crate::error!("host thread creation failed: {e}");
            EAGAIN
        }
    }
}

fn cur() -> &'static GuestThread {
    thread::current().expect("HLE thread call from a non-guest thread")
}

fn target(h: u64) -> Option<&'static GuestThread> {
    if h == 0 { thread::current() } else { thread::from_handle(h) }
}

/// [`target`] (`zero_is_self`) or [`thread::from_handle`], for the call `what`: a handle no thread
/// has is told, the first few times, with what is known about it (the call then answers ESRCH, which
/// titles may not expect of a thread they just made: Galactic Racer's PlayFab aborted on one).
fn found(h: u64, zero_is_self: bool, what: &str) -> Option<&'static GuestThread> {
    let t = if zero_is_self { target(h) } else { thread::from_handle(h) };
    if t.is_none() {
        static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if TOLD.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::error!("{}", unknown_handle_line(what, h, &thread::THREADS.lock().iter().map(|t| (t.handle(), t.id, t.magic == thread::THREAD_MAGIC, t.exited.lock().is_some())).collect::<Vec<_>>(), thread::current().map_or(0, |c| c.id)));
        }
    }
    t
}

/// The line [`found`] tells: the call, the handle as passed, the table's size and the known handle
/// nearest to it (`threads`: handle, id, magic right, exited).
fn unknown_handle_line(what: &str, h: u64, threads: &[(u64, u64, bool, bool)], caller: u64) -> String {
    let near = threads.iter().min_by_key(|t| t.0.abs_diff(h));
    let near = near.map_or("none".to_string(), |&(a, id, ok, gone)| format!("{a:#x} (thread {id}{}{}, {} bytes away)", if ok { "" } else { ", bad magic" }, if gone { ", exited" } else { "" }, a.abs_diff(h)));
    format!("{what}: no thread has handle {h:#x} (called by thread {caller}): ESRCH; {} threads known, the nearest handle {near}", threads.len())
}

// ---------------------------------------------------------------------------
// Keys

static KEYS: Mutex<[Option<u64>; PTHREAD_KEYS_MAX]> = Mutex::new([None; PTHREAD_KEYS_MAX]);
static KEY_USED: Mutex<[bool; PTHREAD_KEYS_MAX]> = Mutex::new([false; PTHREAD_KEYS_MAX]);

pub fn key_destructor(k: usize) -> Option<u64> {
    KEYS.lock()[k].filter(|d| *d != 0)
}

fn key_create(out: *mut i32, dtor: u64) -> i32 {
    let mut used = KEY_USED.lock();
    for (i, u) in used.iter_mut().enumerate() {
        if !*u {
            *u = true;
            KEYS.lock()[i] = Some(dtor);
            unsafe { *out = i as i32 };
            return 0;
        }
    }
    EAGAIN
}

fn key_delete(k: i32) -> i32 {
    if k < 0 || k as usize >= PTHREAD_KEYS_MAX {
        return EINVAL;
    }
    KEY_USED.lock()[k as usize] = false;
    KEYS.lock()[k as usize] = None;
    0
}

fn getspecific(k: i32) -> u64 {
    if k < 0 || k as usize >= PTHREAD_KEYS_MAX {
        return 0;
    }
    cur().specific.lock()[k as usize]
}

fn setspecific(k: i32, v: u64) -> i32 {
    if k < 0 || k as usize >= PTHREAD_KEYS_MAX || !KEY_USED.lock()[k as usize] {
        return EINVAL;
    }
    cur().specific.lock()[k as usize] = v;
    0
}

// ---------------------------------------------------------------------------
// Once

static ONCE_LOCK: Mutex<()> = Mutex::new(());
static ONCE_CV: Condvar = Condvar::new();
const ONCE_NEVER: i32 = 0;
const ONCE_DONE: i32 = 1;
const ONCE_IN_PROGRESS: i32 = 2;

fn once(ctl: *mut i32, init: u64) -> i32 {
    if ctl.is_null() {
        return EINVAL;
    }
    let state = unsafe { AtomicI32::from_ptr(ctl) };
    if state.load(Ordering::Acquire) == ONCE_DONE {
        return 0;
    }
    let mut g = ONCE_LOCK.lock();
    loop {
        match state.load(Ordering::Acquire) {
            ONCE_DONE => return 0,
            ONCE_NEVER => {
                state.store(ONCE_IN_PROGRESS, Ordering::Release);
                drop(g);
                unsafe { crate::hle::call_guest(init, &[]) };
                let _g2 = ONCE_LOCK.lock();
                state.store(ONCE_DONE, Ordering::Release);
                ONCE_CV.notify_all();
                return 0;
            }
            _ => {
                let _w = crate::thread::waiting("pthread_once", state as *const _ as u64, None);
                crate::hle::kernel::guest_exception::wait(&ONCE_CV, &mut g)
            }
        }
    }
}

fn sce_ret(e: i32) -> i32 {
    if e == 0 { 0 } else { sce(e) }
}

sysv! {
    fn scePthreadAttrInit(attr: *mut u64) -> i32 { sce_ret(attr_init(attr)) }
    fn scePthreadAttrDestroy(attr: *mut u64) -> i32 { sce_ret(attr_destroy(attr)) }
    fn scePthreadAttrSetstacksize(attr: *mut u64, size: u64) -> i32 {
        match attr_ref(attr) { Some(a) => { a.stack_size = size; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrGetstacksize(attr: *mut u64, size: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) => { *size = a.stack_size; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrSetstackaddr(attr: *mut u64, addr: u64) -> i32 {
        match attr_ref(attr) { Some(a) => { a.stack_addr = addr; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrSetstack(attr: *mut u64, addr: u64, size: u64) -> i32 {
        match attr_ref(attr) { Some(a) if addr != 0 && size != 0 => { a.stack_addr = addr; a.stack_size = size; 0 } _ => sce(EINVAL) }
    }
    fn scePthreadAttrGetstackaddr(attr: *mut u64, addr: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) if !addr.is_null() => { *addr = a.stack_addr; 0 } _ => sce(EINVAL) }
    }
    fn scePthreadAttrGetstack(attr: *mut u64, addr: *mut u64, size: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) if !addr.is_null() && !size.is_null() => { *addr = a.stack_addr; *size = a.stack_size; 0 } _ => sce(EINVAL) }
    }
    fn scePthreadAttrSetdetachstate(attr: *mut u64, state: i32) -> i32 {
        match attr_ref(attr) { Some(a) => { a.detach = state; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrGetdetachstate(attr: *mut u64, state: *mut i32) -> i32 {
        match attr_ref(attr) { Some(a) => { *state = a.detach; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrSetschedpolicy(attr: *mut u64, policy: i32) -> i32 {
        match attr_ref(attr) { Some(a) => { a.policy = policy; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrGetschedpolicy(attr: *mut u64, policy: *mut i32) -> i32 {
        match attr_ref(attr) { Some(a) => { *policy = a.policy; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrSetschedparam(attr: *mut u64, param: *const i32) -> i32 {
        match attr_ref(attr) { Some(a) if !param.is_null() => { a.priority = *param; 0 } _ => sce(EINVAL) }
    }
    fn scePthreadAttrGetschedparam(attr: *mut u64, param: *mut i32) -> i32 {
        match attr_ref(attr) { Some(a) if !param.is_null() => { *param = a.priority; 0 } _ => sce(EINVAL) }
    }
    fn scePthreadAttrSetinheritsched(attr: *mut u64, inherit: i32) -> i32 {
        match attr_ref(attr) { Some(a) => { a.inherit = inherit; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrSetaffinity(attr: *mut u64, mask: u64) -> i32 {
        match attr_ref(attr) { Some(a) => { a.affinity = mask; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrGetaffinity(attr: *mut u64, mask: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) => { *mask = a.affinity; 0 } None => sce(EINVAL) }
    }
    /// "Solo" scheduling for threads made from `attr` (SAROS passes 16 between
    /// scePthreadAttrSetschedparam and scePthreadCreate). The host scheduler has no such
    /// class, so the setting is accepted and not modelled.
    fn scePthreadAttrSetsolosched(attr: *mut u64, solo: u64) -> i32 {
        match attr_ref(attr) { Some(_) => { let _ = solo; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrSetguardsize(attr: *mut u64, size: u64) -> i32 {
        match attr_ref(attr) { Some(a) => { a.guard_size = size; 0 } None => sce(EINVAL) }
    }
    fn scePthreadAttrGet(thread: u64, attr: *mut u64) -> i32 {
        let Some(t) = target(thread) else { return sce(ESRCH) };
        match attr_ref(attr) {
            Some(a) => {
                a.stack_size = t.stack_size;
                // The thread's own stack, as the console reports it (ChakraCore bounds its stack
                // probes with it); known for the calling thread, whose host stack it runs on.
                if thread::current().is_some_and(|c| std::ptr::eq(c, t))
                    && let Some((lo, size)) = thread::title_stack()
                {
                    a.stack_addr = lo;
                    a.stack_size = size;
                    // (Once a thread: the log then shows every thread a collector registers got a
                    // real range.)
                    thread_local!(static SAID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
                    if !SAID.with(|s| s.replace(true)) {
                        crate::info!("scePthreadAttrGet: thread {} asks its own stack: {lo:#x}+{size:#x} (a collector's roots)", t.id);
                    }
                }
                a.priority = t.priority.load(Ordering::Relaxed);
                a.affinity = t.affinity.load(Ordering::Relaxed);
                a.detach = t.detached.load(Ordering::Relaxed) as i32;
                0
            }
            None => sce(EINVAL),
        }
    }
    fn scePthreadCreate(out: *mut u64, attr: *mut u64, entry: u64, arg: u64, name: *const u8) -> i32 {
        let n = if name.is_null() { "pthread".to_string() } else { cstr(name).to_string() };
        sce_ret(create(out, attr, entry, arg, &n))
    }
    fn scePthreadSelf() -> u64 { cur().handle() }
    fn scePthreadEqual(a: u64, b: u64) -> i32 { (a == b) as i32 }
    fn scePthreadYield() { std::thread::yield_now(); }
    fn scePthreadExit(value: u64) { thread::exit_current(value) }
    fn scePthreadJoin(t: u64, value: *mut u64) -> i32 {
        let Some(t) = found(t, false, "scePthreadJoin") else { return sce(ESRCH) };
        let v = thread::join(t);
        if !value.is_null() { *value = v; }
        0
    }
    fn scePthreadDetach(t: u64) -> i32 {
        let Some(t) = found(t, false, "scePthreadDetach") else { return sce(ESRCH) };
        t.detached.store(true, Ordering::Relaxed);
        0
    }
    fn scePthreadRename(t: u64, name: *const u8) -> i32 {
        let Some(t) = found(t, true, "scePthreadRename") else { return sce(ESRCH) };
        *t.name.lock() = cstr(name).to_string();
        0
    }
    fn scePthreadGetname(t: u64, name: *mut u8) -> i32 {
        let Some(t) = found(t, true, "scePthreadGetname") else { return sce(ESRCH) };
        crate::hle::write_cstr(name, 32, &t.name());
        0
    }
    fn scePthreadGetprio(t: u64, prio: *mut i32) -> i32 {
        let Some(t) = found(t, true, "scePthreadGetprio") else { return sce(ESRCH) };
        *prio = t.priority.load(Ordering::Relaxed);
        0
    }
    fn scePthreadSetprio(t: u64, prio: i32) -> i32 {
        let Some(t) = found(t, true, "scePthreadSetprio") else { return sce(ESRCH) };
        t.priority.store(prio, Ordering::Relaxed);
        0
    }
    fn scePthreadGetaffinity(t: u64, mask: *mut u64) -> i32 {
        let Some(t) = found(t, true, "scePthreadGetaffinity") else { return sce(ESRCH) };
        *mask = t.affinity.load(Ordering::Relaxed);
        0
    }
    fn scePthreadSetaffinity(t: u64, mask: u64) -> i32 {
        let Some(t) = found(t, true, "scePthreadSetaffinity") else { return sce(ESRCH) };
        t.affinity.store(mask, Ordering::Relaxed);
        0
    }
    fn scePthreadGetthreadid() -> i32 { cur().id as i32 }
    fn scePthreadOnce(ctl: *mut i32, init: u64) -> i32 { sce_ret(once(ctl, init)) }
    fn scePthreadKeyCreate(key: *mut i32, dtor: u64) -> i32 { sce_ret(key_create(key, dtor)) }
    fn scePthreadKeyDelete(key: i32) -> i32 { sce_ret(key_delete(key)) }
    fn scePthreadGetspecific(key: i32) -> u64 { getspecific(key) }
    fn scePthreadSetspecific(key: i32, v: u64) -> i32 { sce_ret(setspecific(key, v)) }

    // POSIX variants (return errno values directly).
    fn pthread_attr_init(attr: *mut u64) -> i32 { attr_init(attr) }
    fn pthread_attr_destroy(attr: *mut u64) -> i32 { attr_destroy(attr) }
    fn pthread_attr_setstacksize(attr: *mut u64, size: u64) -> i32 {
        match attr_ref(attr) { Some(a) => { a.stack_size = size; 0 } None => EINVAL }
    }
    fn pthread_attr_getstacksize(attr: *mut u64, size: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) => { *size = a.stack_size; 0 } None => EINVAL }
    }
    fn pthread_attr_setdetachstate(attr: *mut u64, state: i32) -> i32 {
        match attr_ref(attr) { Some(a) => { a.detach = state; 0 } None => EINVAL }
    }
    fn pthread_attr_setschedparam(attr: *mut u64, param: *const i32) -> i32 {
        match attr_ref(attr) { Some(a) if !param.is_null() => { a.priority = *param; 0 } _ => EINVAL }
    }
    fn pthread_attr_getschedparam(attr: *mut u64, param: *mut i32) -> i32 {
        match attr_ref(attr) { Some(a) if !param.is_null() => { *param = a.priority; 0 } _ => EINVAL }
    }
    fn pthread_attr_setschedpolicy(attr: *mut u64, policy: i32) -> i32 {
        match attr_ref(attr) { Some(a) => { a.policy = policy; 0 } None => EINVAL }
    }
    fn pthread_create(out: *mut u64, attr: *mut u64, entry: u64, arg: u64) -> i32 {
        create(out, attr, entry, arg, "pthread")
    }
    fn pthread_create_name_np(out: *mut u64, attr: *mut u64, entry: u64, arg: u64, name: *const u8) -> i32 {
        let n = if name.is_null() { "pthread".to_string() } else { cstr(name).to_string() };
        create(out, attr, entry, arg, &n)
    }
    fn pthread_self() -> u64 { cur().handle() }
    /// POSIX scheduling parameters: the priority is recorded (as scePthreadSetprio);
    /// host scheduling is not changed.
    fn pthread_setschedparam(t: u64, policy: i32, param: *const i32) -> i32 {
        let Some(t) = found(t, true, "pthread_setschedparam") else { return ESRCH };
        if param.is_null() { return EINVAL; }
        t.priority.store(*param, Ordering::Relaxed);
        0
    }
    fn scePthreadSetschedparam(t: u64, policy: i32, param: *const i32) -> i32 {
        let Some(t) = found(t, true, "scePthreadSetschedparam") else { return sce(ESRCH) };
        if param.is_null() { return sce(EINVAL); }
        t.priority.store(*param, Ordering::Relaxed);
        0
    }
    fn scePthreadGetschedparam(t: u64, policy: *mut i32, param: *mut i32) -> i32 {
        let Some(t) = found(t, true, "scePthreadGetschedparam") else { return sce(ESRCH) };
        if !policy.is_null() { *policy = 2; } // as pthread_getschedparam
        if !param.is_null() { *param = t.priority.load(Ordering::Relaxed); }
        0
    }
    fn pthread_setprio(t: u64, prio: i32) -> i32 {
        let Some(t) = found(t, true, "pthread_setprio") else { return ESRCH };
        t.priority.store(prio, Ordering::Relaxed);
        0
    }
    fn pthread_rename_np(t: u64, name: *const u8) -> i32 {
        let Some(t) = found(t, true, "pthread_rename_np") else { return ESRCH };
        if name.is_null() { return EINVAL; }
        *t.name.lock() = cstr(name).to_string();
        0
    }
    fn pthread_attr_setinheritsched(attr: *mut u64, inherit: i32) -> i32 {
        match attr_ref(attr) { Some(a) => { a.inherit = inherit; 0 } None => EINVAL }
    }
    fn pthread_attr_setguardsize(attr: *mut u64, size: u64) -> i32 {
        match attr_ref(attr) { Some(a) => { a.guard_size = size; 0 } None => EINVAL }
    }
    fn pthread_attr_getstack(attr: *mut u64, addr: *mut u64, size: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) if !addr.is_null() && !size.is_null() => { *addr = a.stack_addr; *size = a.stack_size; 0 } _ => EINVAL }
    }
    fn pthread_attr_getguardsize(attr: *mut u64, size: *mut u64) -> i32 {
        match attr_ref(attr) { Some(a) if !size.is_null() => { *size = a.guard_size; 0 } _ => EINVAL }
    }
    fn pthread_getschedparam(t: u64, policy: *mut i32, param: *mut i32) -> i32 {
        let Some(t) = found(t, true, "pthread_getschedparam") else { return ESRCH };
        if !policy.is_null() { *policy = 2; } // SCHED_OTHER-like default (FIFO=1, OTHER=2, RR=3 on FreeBSD)
        if !param.is_null() { *param = t.priority.load(Ordering::Relaxed); }
        0
    }
    fn pthread_equal(a: u64, b: u64) -> i32 { (a == b) as i32 }
    fn pthread_exit(value: u64) { thread::exit_current(value) }
    fn pthread_join(t: u64, value: *mut u64) -> i32 {
        let Some(t) = found(t, true, "pthread_join") else { return ESRCH };
        let v = thread::join(t);
        if !value.is_null() { *value = v; }
        0
    }
    fn pthread_detach(t: u64) -> i32 {
        let Some(t) = found(t, true, "pthread_detach") else { return ESRCH };
        t.detached.store(true, Ordering::Relaxed);
        0
    }
    fn pthread_once(ctl: *mut i32, init: u64) -> i32 { once(ctl, init) }
    fn pthread_key_create(key: *mut i32, dtor: u64) -> i32 { key_create(key, dtor) }
    fn pthread_key_delete(key: i32) -> i32 { key_delete(key) }
    fn pthread_getspecific(key: i32) -> u64 { getspecific(key) }
    fn pthread_setspecific(key: i32, v: u64) -> i32 { setspecific(key, v) }
    fn pthread_yield() { std::thread::yield_now(); }
    fn sched_yield() -> i32 { std::thread::yield_now(); 0 }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        scePthreadAttrInit, scePthreadAttrDestroy, scePthreadAttrSetsolosched, scePthreadAttrSetstacksize, scePthreadAttrGetstacksize,
        scePthreadAttrSetstackaddr, scePthreadAttrSetstack, scePthreadAttrGetstack, scePthreadAttrGetstackaddr, scePthreadAttrSetdetachstate, scePthreadAttrGetdetachstate,
        scePthreadAttrSetschedpolicy, scePthreadAttrGetschedpolicy, scePthreadAttrSetschedparam,
        scePthreadAttrGetschedparam, scePthreadAttrSetinheritsched, scePthreadAttrSetaffinity,
        scePthreadAttrGetaffinity, scePthreadAttrSetguardsize, scePthreadAttrGet, scePthreadCreate,
        scePthreadSelf, scePthreadEqual, scePthreadYield, scePthreadExit, scePthreadJoin, scePthreadDetach,
        scePthreadRename, scePthreadGetname, scePthreadGetprio, scePthreadSetprio, scePthreadGetaffinity,
        scePthreadSetaffinity, scePthreadGetthreadid, scePthreadOnce, scePthreadKeyCreate, scePthreadKeyDelete,
        scePthreadGetspecific, scePthreadSetspecific, scePthreadSetschedparam, scePthreadGetschedparam,
    ]);
    reg!(r, "libScePosix", [
        pthread_setschedparam, pthread_getschedparam, pthread_setprio, pthread_rename_np,
        pthread_attr_setinheritsched, pthread_attr_setguardsize, pthread_attr_getguardsize, pthread_attr_getstack,
        pthread_attr_init, pthread_attr_destroy, pthread_attr_setstacksize, pthread_attr_getstacksize,
        pthread_attr_setdetachstate, pthread_attr_setschedparam, pthread_attr_getschedparam,
        pthread_attr_setschedpolicy, pthread_create, pthread_self, pthread_equal, pthread_exit, pthread_join,
        pthread_detach, pthread_once, pthread_key_create, pthread_key_delete, pthread_getspecific,
        pthread_setspecific, pthread_yield, sched_yield, pthread_create_name_np,
    ]);
}

#[test]
fn a_handle_no_thread_has_is_told_with_its_nearest() {
    let l = unknown_handle_line("scePthreadSetaffinity", 0x1010, &[(0x1000, 49, true, false), (0x5000, 50, true, true)], 1);
    assert!(l.contains("scePthreadSetaffinity: no thread has handle 0x1010 (called by thread 1)") && l.contains("2 threads known") && l.contains("0x1000 (thread 49, 16 bytes away)"), "{l}");
    let l = unknown_handle_line("scePthreadJoin", 0x4ff0, &[(0x1000, 49, true, false), (0x5000, 50, false, true)], 1);
    assert!(l.contains("0x5000 (thread 50, bad magic, exited, 16 bytes away)"), "{l}");
    assert!(unknown_handle_line("x", 1, &[], 2).contains("0 threads known, the nearest handle none"));
}
