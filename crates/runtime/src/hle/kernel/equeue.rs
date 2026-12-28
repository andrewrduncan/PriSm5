//! Event queues (kqueue-like `SceKernelEqueue`).

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::LazyLock;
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
    /// A one-shot timer's event: gone from the queue once taken, as a kqueue drops a one-shot
    /// event when it is retrieved. A title's timer queue that gives every timer a new id and
    /// deletes none (Madden 27's EAThread queues: 220,000 events in one by a match's 5th
    /// minute) otherwise grew its list, which every add and wait walks: the frame rate fell
    /// from 45 to 33 over the match.
    once: bool,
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
            let Some(i) = self.list.iter().enumerate().filter(|(_, x)| x.triggered.is_some()).min_by_key(|(_, x)| x.triggered).map(|(i, _)| i) else { return n };
            let x = &mut self.list[i];
            out[n] = x.ev;
            x.triggered = None;
            if x.once {
                self.list.swap_remove(i);
            }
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
        self.add_entry(ident, filter, flags, udata, false);
    }
    /// `add` for a one-shot timer's event (`Entry::once`).
    fn add_once(&self, ident: u64, filter: i16, flags: u16, udata: u64) {
        self.add_entry(ident, filter, flags, udata, true);
    }
    fn add_entry(&self, ident: u64, filter: i16, flags: u16, udata: u64, once: bool) {
        let mut e = self.events.lock();
        e.list.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        e.list.push(Entry { ev: Kevent { ident, filter, flags, fflags: 0, data: 0, udata }, triggered: None, once });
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
    let q = unsafe { &*(::platform::guestspace::host(p as u64) as *const Equeue) };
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
    let q = unsafe { &*(::platform::guestspace::host(h as u64) as *const Equeue) };
    if q.magic == EQ_MAGIC { Some(q) } else { None }
}

/// The timers waiting to fire, and each event's current one: an event deleted or added again
/// leaves its old timer without effect.
#[derive(Default)]
struct HrTimers {
    /// When, which one (`current`), its queue, id, filter, and the period of a repeating one.
    due: BinaryHeap<Reverse<(Instant, u64, u64, i32, i16, Option<Duration>)>>,
    current: HashMap<(u64, i32, i16), u64>,
    count: u64,
}

static HR_TIMERS: LazyLock<(Mutex<HrTimers>, Condvar)> = LazyLock::new(|| {
    let _ = std::thread::Builder::new().name("hrtimers".into()).spawn(hr_timer_thread);
    Default::default()
});

fn hr_timer_thread() {
    let (lock, cv) = &*HR_TIMERS;
    let mut t = lock.lock();
    loop {
        let Some(&Reverse((at, n, h, id, filter, period))) = t.due.peek() else {
            cv.wait(&mut t);
            continue;
        };
        if at > Instant::now() {
            cv.wait_until(&mut t, at);
            continue;
        }
        t.due.pop();
        if t.current.get(&(h, id, filter)) == Some(&n) {
            match period {
                // (Late by a period or more: the missed ones are this one event.)
                Some(p) => {
                    let now = Instant::now();
                    let next = if at + p > now { at + p } else { now + p };
                    t.due.push(Reverse((next, n, h, id, filter, period)));
                }
                None => {
                    t.current.remove(&(h, id, filter));
                }
            }
            // (Under the lock: a delete that has returned is not followed by the event.)
            if let Some(q) = unsafe { from_handle(h) } {
                q.trigger(id as u64, filter, Some(1), None);
            }
        }
    }
}

sysv! {
    /// A one-shot timer: the event comes once `ts` (seconds, nanoseconds) has passed.
    fn sceKernelAddHRTimerEvent(h: u64, id: i32, ts: *const [i64; 2], udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ts.is_null() { return sce(EINVAL); }
        let [s, ns] = *ts;
        if s < 0 || !(0..1_000_000_000).contains(&ns) { return sce(EINVAL); }
        // (Its time is the title's: `time::clock_div`.)
        let Some(at) = Instant::now().checked_add(super::time::real_span(Duration::new(s as u64, ns as u32))) else { return sce(EINVAL) };
        let (lock, cv) = &*HR_TIMERS;
        let mut t = lock.lock();
        q.add_once(id as u64, EVFILT_HRTIMER, EV_CLEAR, udata);
        t.count += 1;
        let n = t.count;
        t.current.insert((h, id, EVFILT_HRTIMER), n);
        t.due.push(Reverse((at, n, h, id, EVFILT_HRTIMER, None)));
        cv.notify_one();
        0
    }
    fn sceKernelDeleteHRTimerEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        let mut t = HR_TIMERS.0.lock();
        t.current.remove(&(h, id, EVFILT_HRTIMER));
        if q.remove(id as u64, EVFILT_HRTIMER) { 0 } else { sce(ENOENT) }
    }
    /// A repeating timer: an event every `usec` microseconds until it is deleted.
    fn sceKernelAddTimerEvent(h: u64, id: i32, usec: u32, udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if usec == 0 { return sce(EINVAL); }
        // (A floor: a period of a few microseconds would keep the timer thread busy, and a wait
        // takes all expirations as one event anyway.)
        let p = super::time::real_span(Duration::from_micros(usec.max(100) as u64));
        let (lock, cv) = &*HR_TIMERS;
        let mut t = lock.lock();
        q.add(id as u64, EVFILT_TIMER, EV_CLEAR, udata);
        t.count += 1;
        let n = t.count;
        t.current.insert((h, id, EVFILT_TIMER), n);
        t.due.push(Reverse((Instant::now() + p, n, h, id, EVFILT_TIMER, Some(p))));
        cv.notify_one();
        0
    }
    fn sceKernelDeleteTimerEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        let mut t = HR_TIMERS.0.lock();
        t.current.remove(&(h, id, EVFILT_TIMER));
        if q.remove(id as u64, EVFILT_TIMER) { 0 } else { sce(ENOENT) }
    }
}

sysv! {
    fn sceKernelCreateEqueue(out: *mut u64, name: *const u8) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let q: &'static Equeue = Box::leak(Box::new(Equeue { magic: EQ_MAGIC, name: cstr(name).to_string(), events: Mutex::new(Events::default()), cv: Condvar::new() }));
        *out = q as *const _ as u64;
        crate::debug!("equeue '{}' created {:#x}", q.name, *out);
        0
    }
    fn sceKernelDeleteEqueue(h: u64) -> i32 {
        if from_handle(h).is_none() { return sce(EBADF); }
        // (Its timers end with it: a repeating one would fire for the rest of the run.)
        HR_TIMERS.0.lock().current.retain(|k, _| k.0 != h);
        0
    }
    fn sceKernelWaitEqueue(h: u64, ev: *mut Kevent, num: i32, out: *mut i32, timeout: *const u32) -> i32 {
        crate::gpu::labelhold::cpu_sync("equeue", Some(h));
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ev.is_null() || num < 1 { return sce(EINVAL); }
        let deadline = if timeout.is_null() { None } else { Some(Instant::now() + Duration::from_micros(*timeout as u64)) };
        let buf = std::slice::from_raw_parts_mut(ev, num as usize);
        let n = q.wait(buf, deadline);
        crate::write_history::note(crate::write_history::Kind::Kernel, crate::write_history::Phase::Completed, ::platform::guestspace::guest_of(ev as u64).unwrap_or(ev as u64), (n * std::mem::size_of::<Kevent>()) as u64, "equeue-events", h, 0, 0);
        if !out.is_null() {
            *out = n as i32;
            crate::write_history::note(crate::write_history::Kind::Kernel, crate::write_history::Phase::Completed, ::platform::guestspace::guest_of(out as u64).unwrap_or(out as u64), 4, "equeue-count", h, 0, n as u64);
        }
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
    reg!(r, "libkernel", [sceKernelAddHRTimerEvent, sceKernelDeleteHRTimerEvent, sceKernelAddTimerEvent, sceKernelDeleteTimerEvent]);
    reg!(r, "libkernel", [
        sceKernelCreateEqueue, sceKernelDeleteEqueue, sceKernelWaitEqueue, sceKernelAddUserEvent,
        sceKernelAddUserEventEdge, sceKernelTriggerUserEvent, sceKernelDeleteUserEvent, sceKernelGetEventId,
        sceKernelGetEventFilter, sceKernelGetEventData, sceKernelGetEventUserData, sceKernelGetEventFflags,
        sceKernelGetEventError, sceKernelAddAmprEvent, sceKernelAddAmprSystemEvent, sceKernelDeleteAmprEvent,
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

    #[test]
    fn a_one_shot_timers_event_leaves_the_queue_once_taken_and_others_stay() {
        let q = Equeue { magic: EQ_MAGIC, name: String::new(), events: Mutex::new(Events::default()), cv: Condvar::new() };
        q.add(7, EVFILT_TIMER, EV_CLEAR, 0);
        for id in 0..1000 {
            q.add_once(id, EVFILT_HRTIMER, EV_CLEAR, id);
            q.trigger(id, EVFILT_HRTIMER, Some(1), None);
        }
        q.add_once(5000, EVFILT_HRTIMER, EV_CLEAR, 0);
        let mut out = [Kevent::default(); 64];
        let mut seen = Vec::new();
        loop {
            let n = q.wait(&mut out, Some(Instant::now()));
            if n == 0 {
                break;
            }
            seen.extend(out[..n].iter().map(|e| e.udata));
        }
        // Each once, in order; then only the repeating timer and the one not yet fired remain.
        assert_eq!(seen, (0..1000).collect::<Vec<_>>());
        assert!(q.has(7, EVFILT_TIMER) && q.has(5000, EVFILT_HRTIMER) && !q.has(3, EVFILT_HRTIMER));
        assert_eq!(q.events.lock().list.len(), 2);
        q.trigger(7, EVFILT_TIMER, Some(1), None);
        assert_eq!(q.wait(&mut out, Some(Instant::now())), 1);
        assert!(q.has(7, EVFILT_TIMER), "a repeating timer's event stays");
    }
}

#[cfg(test)]
mod hr_timer_tests {
    use super::*;

    #[test]
    fn hr_timer_fires_once_and_a_replaced_one_not_at_all() {
        unsafe {
            let mut h = 0u64;
            assert_eq!(sceKernelCreateEqueue(&mut h, c"t".as_ptr() as _), 0);
            let q = from_handle(h).unwrap();
            let mut ev = [Kevent::default(); 4];
            let mut wait = |ms: u64| q.wait(&mut ev, Some(Instant::now() + Duration::from_millis(ms))) as u64 * 100 + ev[0].udata;
            // Added again: only the second timer counts.
            assert_eq!(sceKernelAddHRTimerEvent(h, 7, &[0, 5_000_000], 1), 0);
            assert_eq!(sceKernelAddHRTimerEvent(h, 7, &[0, 60_000_000], 2), 0);
            assert_eq!(wait(25), 0, "the replaced timer fired");
            assert_eq!(wait(5000), 102);
            assert_eq!(wait(10), 2, "fired twice");
            // Deleted, and refused.
            assert_eq!(sceKernelAddHRTimerEvent(h, 8, &[0, 5_000_000], 3), 0);
            assert_eq!(sceKernelDeleteHRTimerEvent(h, 8), 0);
            assert_eq!(sceKernelDeleteHRTimerEvent(h, 8), sce(ENOENT));
            assert_eq!(wait(20), 2);
            assert_eq!(sceKernelAddHRTimerEvent(h, 8, &[0, 1_000_000_000], 0), sce(EINVAL));
        }
    }

    #[test]
    fn a_timer_event_repeats_until_it_is_deleted() {
        unsafe {
            let mut h = 0u64;
            assert_eq!(sceKernelCreateEqueue(&mut h, c"t".as_ptr() as _), 0);
            let q = from_handle(h).unwrap();
            let mut ev = [Kevent::default(); 4];
            assert_eq!(sceKernelAddTimerEvent(h, 7, 0, 0), sce(EINVAL));
            assert_eq!(sceKernelAddTimerEvent(h, 7, 2000, 5), 0);
            for _ in 0..3 {
                assert_eq!(q.wait(&mut ev, Some(Instant::now() + Duration::from_secs(5))), 1);
                assert_eq!((ev[0].ident, ev[0].filter, ev[0].udata), (7, EVFILT_TIMER, 5));
            }
            // A one-shot timer of the same id is another event.
            assert_eq!(sceKernelDeleteHRTimerEvent(h, 7), sce(ENOENT));
            assert_eq!(sceKernelDeleteTimerEvent(h, 7), 0);
            assert_eq!(sceKernelDeleteTimerEvent(h, 7), sce(ENOENT));
            assert_eq!(q.wait(&mut ev, Some(Instant::now() + Duration::from_millis(20))), 0);
            // Deleted while an event it triggered waits untaken: that event goes with it.
            assert_eq!(sceKernelAddTimerEvent(h, 9, 1000, 6), 0);
            std::thread::sleep(Duration::from_millis(30));
            assert_eq!(sceKernelDeleteTimerEvent(h, 9), 0);
            assert_eq!(q.wait(&mut ev, Some(Instant::now() + Duration::from_millis(20))), 0, "an event of a deleted timer");
        }
    }

    #[test]
    fn timers_fire_in_the_order_they_fall_due_and_one_deleted_before_due_never() {
        unsafe {
            let mut h = 0u64;
            assert_eq!(sceKernelCreateEqueue(&mut h, c"t".as_ptr() as _), 0);
            let q = from_handle(h).unwrap();
            let mut ev = [Kevent::default(); 4];
            // Added latest first: they come by when they fall due, not by when they were added.
            assert_eq!(sceKernelAddHRTimerEvent(h, 3, &[0, 90_000_000], 30), 0);
            assert_eq!(sceKernelAddHRTimerEvent(h, 2, &[0, 60_000_000], 20), 0);
            assert_eq!(sceKernelAddHRTimerEvent(h, 1, &[0, 30_000_000], 10), 0);
            // A repeating timer deleted before its first period: no event ever.
            assert_eq!(sceKernelAddTimerEvent(h, 4, 45_000, 40), 0);
            assert_eq!(sceKernelDeleteTimerEvent(h, 4), 0);
            let mut got = Vec::new();
            while got.len() < 3 {
                assert_eq!(q.wait(&mut ev[..1], Some(Instant::now() + Duration::from_secs(5))), 1, "a timer never fired");
                got.push(ev[0].udata);
            }
            assert_eq!(got, [10, 20, 30]);
            assert_eq!(q.wait(&mut ev, Some(Instant::now() + Duration::from_millis(80))), 0, "the deleted timer fired");
        }
    }

    #[test]
    fn a_deleted_queue_ends_its_timers() {
        unsafe {
            let mut h = 0u64;
            assert_eq!(sceKernelCreateEqueue(&mut h, c"t".as_ptr() as _), 0);
            assert_eq!(sceKernelAddTimerEvent(h, 9, 1, 0), 0);
            assert_eq!(sceKernelDeleteEqueue(h), 0);
            assert!(HR_TIMERS.0.lock().current.keys().all(|k| k.0 != h));
        }
    }
}
