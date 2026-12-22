//! Event queues (kqueue-like `SceKernelEqueue`).

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::time::{Duration, Instant};

const EQ_MAGIC: u64 = 0x4242_4551_5545_0001;

pub const EVFILT_TIMER: i16 = -7;
pub const EVFILT_USER: i16 = -11;
pub const EVFILT_DISPLAY: i16 = -13;
pub const EVFILT_GRAPHICS: i16 = -14;
pub const EVFILT_HRTIMER: i16 = -15;
/// Events APR/AMM command buffers raise on completion (sceKernelAddAmprEvent).
pub const EVFILT_AMPR: i16 = -25;

pub const EV_CLEAR: u16 = 0x20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Kevent {
    pub ident: u64,
    pub filter: i16,
    pub flags: u16,
    pub fflags: u32,
    pub data: u64,
    pub udata: u64,
}

#[derive(Clone, Debug)]
struct Entry {
    ev: Kevent,
    /// When it was triggered, in the queue's own count; None: not since it was last taken.
    triggered: Option<u64>,
}

#[derive(Default)]
struct Events {
    list: Vec<Entry>,
    /// Triggers so far.
    count: u64,
}

impl Events {
    /// Takes up to `out.len()` triggered events, in the order they were triggered (as a kqueue
    /// lists its active events; one triggered again before it is taken keeps its place).
    /// Titles with an event per request (NBA 2K27's loader) then see them in completion order.
    fn take(&mut self, out: &mut [Kevent]) -> usize {
        for n in 0..out.len() {
            let Some(x) = self.list.iter_mut().filter(|x| x.triggered.is_some()).min_by_key(|x| x.triggered) else { return n };
            out[n] = x.ev;
            x.triggered = None;
        }
        out.len()
    }
}

pub struct Equeue {
    magic: u64,
    pub name: String,
    events: Mutex<Events>,
    cv: Condvar,
}

impl Equeue {
    pub fn add(&self, ident: u64, filter: i16, flags: u16, udata: u64) {
        let mut e = self.events.lock();
        e.list.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        e.list.push(Entry { ev: Kevent { ident, filter, flags, fflags: 0, data: 0, udata }, triggered: None });
    }
    pub fn remove(&self, ident: u64, filter: i16) -> bool {
        let mut e = self.events.lock();
        let n = e.list.len();
        e.list.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        n != e.list.len()
    }
    /// Triggers matching events; returns whether any matched.
    pub fn trigger(&self, ident: u64, filter: i16, data: Option<u64>, udata: Option<u64>) -> bool {
        let mut e = self.events.lock();
        let mut any = false;
        e.count += 1;
        let now = e.count;
        for x in e.list.iter_mut().filter(|x| x.ev.ident == ident && x.ev.filter == filter) {
            x.triggered.get_or_insert(now);
            if let Some(d) = data {
                x.ev.data = d;
            }
            if let Some(u) = udata {
                x.ev.udata = u;
            }
            any = true;
        }
        drop(e);
        if any {
            self.cv.notify_all();
        }
        any
    }
    pub fn has(&self, ident: u64, filter: i16) -> bool {
        self.events.lock().list.iter().any(|x| x.ev.ident == ident && x.ev.filter == filter)
    }
    fn wait(&self, out: &mut [Kevent], deadline: Option<Instant>) -> usize {
        let _c = crate::hle::waitcensus::scope(|| format!("equeue '{}'", self.name), deadline.map_or(0, |d| d.saturating_duration_since(Instant::now()).as_micros() as u64));
        let mut e = self.events.lock();
        let mut _w = None;
        loop {
            let n = e.take(out);
            if n > 0 {
                return n;
            }
            if _w.is_none() {
                _w = Some(crate::thread::waiting(if deadline.is_some() { "equeue (timed)" } else { "equeue" }, self as *const _ as u64, Some(equeue_detail)));
            }
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&self.cv, &mut e, Some(d)) {
                        // One last check after the timeout.
                        return e.take(out);
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&self.cv, &mut e),
            }
        }
    }
}

fn equeue_detail(p: u64) -> String {
    let q = unsafe { &*(p as *const Equeue) };
    match q.events.try_lock() {
        Some(e) => {
            let evs: Vec<String> = e.list.iter().take(8).map(|x| format!("({},{})", x.ev.ident, x.ev.filter)).collect();
            format!("'{}' {} event(s) {}", q.name, e.list.len(), evs.join(" "))
        }
        None => format!("'{}'", q.name),
    }
}

pub unsafe fn from_handle<'a>(h: u64) -> Option<&'a Equeue> {
    if h == 0 {
        return None;
    }
    let q = unsafe { &*(h as *const Equeue) };
    if q.magic == EQ_MAGIC { Some(q) } else { None }
}

sysv! {
    fn sceKernelCreateEqueue(out: *mut u64, name: *const u8) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let q: &'static Equeue = Box::leak(Box::new(Equeue { magic: EQ_MAGIC, name: cstr(name).to_string(), events: Mutex::new(Events::default()), cv: Condvar::new() }));
        *out = q as *const _ as u64;
        crate::debug!("equeue '{}' created {:#x}", q.name, *out);
        0
    }
    fn sceKernelDeleteEqueue(h: u64) -> i32 { if from_handle(h).is_some() { 0 } else { sce(EBADF) } }
    fn sceKernelWaitEqueue(h: u64, ev: *mut Kevent, num: i32, out: *mut i32, timeout: *const u32) -> i32 {
        crate::gpu::labelhold::cpu_sync("equeue", Some(h));
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ev.is_null() || num < 1 { return sce(EINVAL); }
        let deadline = if timeout.is_null() { None } else { Some(Instant::now() + Duration::from_micros(*timeout as u64)) };
        let buf = std::slice::from_raw_parts_mut(ev, num as usize);
        let n = q.wait(buf, deadline);
        if !out.is_null() { *out = n as i32; }
        if n == 0 {
            super::note_timeout("equeue", h, &q.name, if timeout.is_null() { 0 } else { *timeout as u64 });
            sce(ETIMEDOUT)
        } else {
            0
        }
    }
    fn sceKernelAddUserEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        q.add(id as u64, EVFILT_USER, 0, 0);
        0
    }
    fn sceKernelAddUserEventEdge(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        q.add(id as u64, EVFILT_USER, EV_CLEAR, 0);
        0
    }
    /// An event an APR/AMM command buffer's WriteKernelEventQueue record triggers (data = the
    /// record's value); cleared when taken.
    fn sceKernelAddAmprEvent(h: u64, id: i32, udata: u64) -> i32 {
        if h == 0 { return 0; }
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        q.add(id as u64, EVFILT_AMPR, EV_CLEAR, udata);
        0
    }
    fn sceKernelAddAmprSystemEvent(h: u64, id: i32, udata: u64) -> i32 {
        sceKernelAddAmprEvent(h, id, udata)
    }
    fn sceKernelDeleteAmprEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.remove(id as u64, EVFILT_AMPR) { 0 } else { sce(ENOENT) }
    }
    /// A one-shot high-resolution timer: the event (data 1) fires once `ts` has passed.
    fn sceKernelAddHRTimerEvent(h: u64, id: i32, ts: *const [i64; 2], udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ts.is_null() { return sce(EINVAL); }
        let [sec, nsec] = *ts;
        let after = Duration::from_secs(sec.max(0) as u64) + Duration::from_nanos(nsec.max(0) as u64);
        q.add(id as u64, EVFILT_HRTIMER, EV_CLEAR, udata);
        let _ = std::thread::Builder::new().name("hrtimer".into()).spawn(move || {
            std::thread::sleep(after);
            if let Some(q) = unsafe { from_handle(h) } {
                q.trigger(id as u64, EVFILT_HRTIMER, Some(1), None);
            }
        });
        0
    }
    fn sceKernelDeleteHRTimerEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.remove(id as u64, EVFILT_HRTIMER) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelTriggerUserEvent(h: u64, id: i32, udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.trigger(id as u64, EVFILT_USER, None, Some(udata)) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelDeleteUserEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.remove(id as u64, EVFILT_USER) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelGetEventId(ev: *const Kevent) -> u64 { (*ev).ident }
    fn sceKernelGetEventFilter(ev: *const Kevent) -> i32 { (*ev).filter as i32 }
    fn sceKernelGetEventData(ev: *const Kevent) -> u64 { (*ev).data }
    fn sceKernelGetEventUserData(ev: *const Kevent) -> u64 { (*ev).udata }
    fn sceKernelGetEventFflags(ev: *const Kevent) -> u32 { (*ev).fflags }
    fn sceKernelGetEventError(ev: *const Kevent) -> i32 { 0 }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelCreateEqueue, sceKernelDeleteEqueue, sceKernelWaitEqueue, sceKernelAddUserEvent,
        sceKernelAddUserEventEdge, sceKernelTriggerUserEvent, sceKernelDeleteUserEvent, sceKernelGetEventId,
        sceKernelGetEventFilter, sceKernelGetEventData, sceKernelGetEventUserData, sceKernelGetEventFflags,
        sceKernelGetEventError, sceKernelAddAmprEvent, sceKernelAddAmprSystemEvent, sceKernelDeleteAmprEvent,
        sceKernelAddHRTimerEvent, sceKernelDeleteHRTimerEvent,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_come_in_the_order_they_were_triggered() {
        let q = Equeue { magic: EQ_MAGIC, name: String::new(), events: Mutex::new(Events::default()), cv: Condvar::new() };
        for id in 1..=4 {
            q.add(id, EVFILT_AMPR, EV_CLEAR, 0);
        }
        let mut out = [Kevent::default(); 2];
        let mut taken = |q: &Equeue| {
            let n = q.wait(&mut out, Some(Instant::now()));
            out[..n].iter().map(|e| (e.ident, e.data)).collect::<Vec<_>>()
        };
        for (id, data) in [(4, 40), (2, 20), (3, 30), (4, 41)] {
            assert!(q.trigger(id, EVFILT_AMPR, Some(data), None));
        }
        assert_eq!(taken(&q), [(4, 41), (2, 20)]);
        q.trigger(1, EVFILT_AMPR, Some(10), None);
        q.trigger(4, EVFILT_AMPR, Some(42), None);
        assert_eq!(taken(&q), [(3, 30), (1, 10)]);
        assert_eq!(taken(&q), [(4, 42)]);
        assert_eq!(taken(&q), []);
    }
}
