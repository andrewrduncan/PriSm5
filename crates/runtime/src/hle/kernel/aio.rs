//! Asynchronous file I/O (sceKernelAio*): read and write commands carried out when they are
//! submitted, each request's result and state written then; the ids handed back report
//! completed (and reported once polled) until deleted.

use super::errno::*;
use super::fs::{pread_fd, pwrite_fd};
use super::sce;
use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::collections::BTreeMap;

const COMPLETED: i32 = 3;
const REPORTED: i32 = 0x10000;
/// The most requests a submission or ids a query may have.
const MAX_REQUESTS: i32 = 128;
const PRIORITY_LOW: i32 = 1;
const PRIORITY_HIGH: i32 = 3;
const WAIT_AND: u32 = 1;
const WAIT_OR: u32 = 2;

#[repr(C)]
struct AioResult {
    value: i64,
    state: u32,
}

#[repr(C)]
struct RwRequest {
    offset: i64,
    nbytes: u64,
    buf: u64,
    result: *mut AioResult,
    fd: i32,
}

#[repr(C)]
struct SchedulingParam {
    window: i32,
    delayed_count_limit: i32,
    enable_split: u32,
    split_size: u32,
    split_chunk_size: u32,
}

struct Ids {
    next: i32,
    state: BTreeMap<i32, i32>,
}

static IDS: Mutex<Ids> = Mutex::new(Ids { next: 1, state: BTreeMap::new() });

/// Carries out one request; its result gets the bytes moved or the error.
unsafe fn run(r: &RwRequest, write: bool) {
    let n = r.nbytes as usize;
    let done = if r.offset < 0 {
        Err(EINVAL)
    } else if write {
        pwrite_fd(r.fd, unsafe { std::slice::from_raw_parts(::platform::guestspace::host(r.buf as u64) as *const u8, n) }, Some(r.offset as u64))
    } else {
        pread_fd(r.fd, unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(r.buf as u64) as *mut u8, n) }, r.offset as u64)
    };
    let value = match done { Ok(n) => n as i64, Err(e) => sce(e) as i64 };
    unsafe { r.result.write(AioResult { value, state: COMPLETED as u32 }) };
}

/// Submits `n` requests: one id for all (`each` false) or one per request.
unsafe fn submit(req: *const RwRequest, n: i32, prio: i32, ids: *mut i32, write: bool, each: bool) -> i32 {
    if req.is_null() || ids.is_null() { return sce(EFAULT); }
    if n <= 0 || n > MAX_REQUESTS || !(PRIORITY_LOW..=PRIORITY_HIGH).contains(&prio) { return sce(EINVAL); }
    let reqs = unsafe { std::slice::from_raw_parts(req, n as usize) };
    if reqs.iter().any(|r| r.result.is_null()) { return sce(EFAULT); }
    let _arrival_requested = crate::arrival::enabled().then(|| crate::arrival::Requested::new(std::time::Instant::now()));
    for r in reqs {
        unsafe { run(r, write) };
    }
    let mut st = IDS.lock();
    for i in 0..if each { n as usize } else { 1 } {
        let id = st.next;
        st.next = if st.next == i32::MAX { 1 } else { st.next + 1 };
        st.state.insert(id, COMPLETED);
        unsafe { *ids.add(i) = id };
    }
    0
}

/// An id's state for a poll or wait (reported from then on); ESRCH for an unknown id.
fn report(st: &mut Ids, id: i32) -> i32 {
    match st.state.get_mut(&id) {
        Some(s) => {
            let v = *s;
            *s |= REPORTED;
            v
        }
        None => sce(ESRCH),
    }
}

unsafe fn ids_ok(ids: *const i32, n: i32, out: *const i32) -> Result<(), i32> {
    if ids.is_null() || out.is_null() { return Err(sce(EFAULT)); }
    if n <= 0 || n > MAX_REQUESTS { return Err(sce(EINVAL)); }
    Ok(())
}

sysv! {
    /// The defaults for the three priority classes (the two upper ones split large requests).
    fn sceKernelAioInitializeParam(param: *mut SchedulingParam) {
        if param.is_null() { return; }
        for i in 0..3 {
            let split = i < 2;
            param.add(i).write(SchedulingParam {
                window: 32,
                delayed_count_limit: 32,
                enable_split: split as u32,
                split_size: if split { 0x10_0000 } else { 0 },
                split_chunk_size: if split { 0x10_0000 } else { 0 },
            });
        }
    }
    fn sceKernelAioInitializeImpl(param: u64, size: i32) -> i32 { 0 }
    fn sceKernelAioSetParam(param: *mut SchedulingParam, window: i32, delayed: i32, split: u32, size: u32, chunk: u32) -> i32 {
        if param.is_null() { return sce(EFAULT); }
        if !(0..=128).contains(&window) || !(0..=128).contains(&delayed) || split > 1 { return sce(EINVAL); }
        if split == 1 && (size == 0 || size > 0x100_0000 || chunk == 0 || chunk > 0x100_0000) { return sce(EINVAL); }
        param.write(SchedulingParam { window, delayed_count_limit: delayed, enable_split: split, split_size: size, split_chunk_size: chunk });
        0
    }
    fn sceKernelAioSubmitReadCommands(req: *const RwRequest, n: i32, prio: i32, id: *mut i32) -> i32 { submit(req, n, prio, id, false, false) }
    fn sceKernelAioSubmitWriteCommands(req: *const RwRequest, n: i32, prio: i32, id: *mut i32) -> i32 { submit(req, n, prio, id, true, false) }
    fn sceKernelAioSubmitReadCommandsMultiple(req: *const RwRequest, n: i32, prio: i32, id: *mut i32) -> i32 { submit(req, n, prio, id, false, true) }
    fn sceKernelAioSubmitWriteCommandsMultiple(req: *const RwRequest, n: i32, prio: i32, id: *mut i32) -> i32 { submit(req, n, prio, id, true, true) }
    fn sceKernelAioPollRequest(id: i32, state: *mut i32) -> i32 {
        if state.is_null() { return sce(EFAULT); }
        *state = report(&mut IDS.lock(), id);
        0
    }
    fn sceKernelAioPollRequests(ids: *const i32, n: i32, state: *mut i32) -> i32 {
        if let Err(e) = ids_ok(ids, n, state) { return e; }
        let mut st = IDS.lock();
        for i in 0..n as usize { *state.add(i) = report(&mut st, *ids.add(i)); }
        0
    }
    /// (Requests complete when submitted: nothing is ever waited for.)
    fn sceKernelAioWaitRequest(id: i32, state: *mut i32, usec: *mut u32) -> i32 {
        if state.is_null() { return sce(EFAULT); }
        *state = report(&mut IDS.lock(), id);
        0
    }
    fn sceKernelAioWaitRequests(ids: *const i32, n: i32, state: *mut i32, mode: u32, usec: *mut u32) -> i32 {
        if let Err(e) = ids_ok(ids, n, state) { return e; }
        if mode != WAIT_AND && mode != WAIT_OR { return sce(EINVAL); }
        let mut st = IDS.lock();
        for i in 0..n as usize { *state.add(i) = report(&mut st, *ids.add(i)); }
        0
    }
    fn sceKernelAioDeleteRequest(id: i32, ret: *mut i32) -> i32 {
        if ret.is_null() { return sce(EFAULT); }
        *ret = if IDS.lock().state.remove(&id).is_some() { 0 } else { sce(ESRCH) };
        0
    }
    fn sceKernelAioDeleteRequests(ids: *const i32, n: i32, ret: *mut i32) -> i32 {
        if let Err(e) = ids_ok(ids, n, ret) { return e; }
        let mut st = IDS.lock();
        for i in 0..n as usize { *ret.add(i) = if st.state.remove(&*ids.add(i)).is_some() { 0 } else { sce(ESRCH) }; }
        0
    }
    /// Too late to cancel: the state as it is.
    fn sceKernelAioCancelRequest(id: i32, state: *mut i32) -> i32 {
        if state.is_null() { return sce(EFAULT); }
        *state = IDS.lock().state.get(&id).map_or(sce(ESRCH), |s| s & !REPORTED);
        0
    }
    fn sceKernelAioCancelRequests(ids: *const i32, n: i32, state: *mut i32) -> i32 {
        if let Err(e) = ids_ok(ids, n, state) { return e; }
        let st = IDS.lock();
        for i in 0..n as usize { *state.add(i) = st.state.get(&*ids.add(i)).map_or(sce(ESRCH), |s| s & !REPORTED); }
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelAioInitializeParam, sceKernelAioInitializeImpl, sceKernelAioSetParam,
        sceKernelAioSubmitReadCommands, sceKernelAioSubmitWriteCommands,
        sceKernelAioSubmitReadCommandsMultiple, sceKernelAioSubmitWriteCommandsMultiple,
        sceKernelAioPollRequest, sceKernelAioPollRequests, sceKernelAioWaitRequest, sceKernelAioWaitRequests,
        sceKernelAioDeleteRequest, sceKernelAioDeleteRequests, sceKernelAioCancelRequest, sceKernelAioCancelRequests,
    ]);
}
