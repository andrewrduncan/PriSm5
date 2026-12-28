//! The title's GPU timestamps (RELEASE_MEM and COPY_DATA of the GPU clock), given the time the
//! GPU reached them.
//!
//! The command processor writes such a timestamp when it meets the packet, which is when the
//! work before it was *recorded*. A title that sets its render size by its GPU time then measures
//! our recording, not the GPU: the faster we record, the more pixels it asks for. So each is
//! written a second time when its batch completed: the batch's own span on the GPU (`Slot::bq`),
//! at the share of its commands recorded before the timestamp. No query of its own, no batch
//! ended, no barrier. The second write happens only while the memory still holds the first value
//! (the title may have reused it), and before the batch's CP effects, so a title that waits on
//! the fence after its timestamps reads the GPU's times.
//!
//! `DS_TITLE_STAMPS=0`: the recording's times only.

use super::hal;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// A timestamp as the command processor wrote it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stamp {
    pub addr: u64,
    /// The value written when the packet was met.
    pub first: u64,
    /// 64 bits (else the low 32).
    pub wide: bool,
    /// Commands of its batch recorded before it.
    pub after: u32,
}

/// Stamps of batches being recorded or run, by the batch's query pool (a slot's: reset only
/// after `batch_done` took them).
static OPEN: Mutex<Vec<(hal::QueryPool, Vec<Stamp>)>> = Mutex::new(Vec::new());
/// Stamps met with no batch open: they follow batch `seq`, queued and not yet completed.
static AFTER: Mutex<Vec<(u64, Stamp)>> = Mutex::new(Vec::new());
/// Corrected, left alone (the memory no longer held the first value), and the corrections' sum in
/// clock ticks (10 ns).
static DONE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::exec::batch_stamps() && rdna::translate::shader_clock_div() != 0 && std::env::var("DS_TITLE_STAMPS").ok().as_deref() != Some("0"))
}

/// A stamp inside the batch whose query pool is `bq`.
pub fn in_batch(bq: hal::QueryPool, s: Stamp) {
    let mut g = OPEN.lock();
    match g.iter_mut().find(|e| e.0 == bq) {
        Some(e) => e.1.push(s),
        None => g.push((bq, vec![s])),
    }
}

/// A stamp met after batch `seq` was queued, none open.
pub fn after_batch(seq: u64, s: Stamp) {
    AFTER.lock().push((seq, s));
}

/// The clock at a stamp `after` of `commands` into a batch that ran over `span` (device ticks,
/// `div` of them a clock tick).
fn time_at(span: [u64; 2], after: u32, commands: u32, div: u64) -> u64 {
    let len = span[1].saturating_sub(span[0]);
    let part = if commands == 0 { len } else { (len as u128 * after.min(commands) as u128 / commands as u128) as u64 };
    (span[0] + part) / div.max(1)
}

/// Batch `seq` completed, having run over `span` with `commands` commands: its stamps written.
pub fn batch_done(bq: hal::QueryPool, seq: u64, span: Option<[u64; 2]>, commands: u32) {
    if !on() {
        return;
    }
    let mut list = {
        let mut g = OPEN.lock();
        match g.iter_mut().find(|e| e.0 == bq) {
            Some(e) => std::mem::take(&mut e.1),
            None => Vec::new(),
        }
    };
    {
        // (The two device queues complete apart: entries well behind either were never taken.)
        let mut g = AFTER.lock();
        g.retain(|&(s, st)| {
            if s == seq {
                list.push(Stamp { after: u32::MAX, ..st });
            }
            s != seq && s + 1024 > seq
        });
    }
    let Some(span) = span else { return };
    let div = rdna::translate::shader_clock_div() as u64;
    for s in list {
        let t = time_at(span, s.after, commands, div);
        if replace(s, t) {
            super::fe2::invalidate(s.addr, if s.wide { 8 } else { 4 });
            DONE[0].fetch_add(1, Ordering::Relaxed);
            DONE[2].fetch_add(t.saturating_sub(s.first), Ordering::Relaxed);
        } else {
            DONE[1].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Writes `t` over the stamp's first value; false when the memory holds something else.
fn replace(s: Stamp, t: u64) -> bool {
    let n = if s.wide { 8 } else { 4 };
    if s.addr % n != 0 || !crate::mem::readable(s.addr, n) {
        return false;
    }
    // SAFETY: aligned and mapped guest memory; the title's own accesses are atomic at this size.
    let (changed, observed) = unsafe {
        if s.wide {
            let r=AtomicU64::from_ptr(::platform::guestspace::host(s.addr as u64) as *mut u64).compare_exchange(s.first, t, Ordering::AcqRel, Ordering::Relaxed);
            (r.is_ok(),r.unwrap_or_else(|v|v))
        } else {
            let r=AtomicU32::from_ptr(::platform::guestspace::host(s.addr as u64) as *mut u32).compare_exchange(s.first as u32, t as u32, Ordering::AcqRel, Ordering::Relaxed);
            (r.is_ok(),r.unwrap_or_else(|v|v) as u64)
        }
    };
    super::inputtrace::result("timestamp_gpu_correction",s.addr,n,t,Some(observed),Some(changed));
    changed
}

/// The profile's line.
pub fn report() -> String {
    let [n, left, sum] = [0, 1, 2].map(|k| DONE[k].load(Ordering::Relaxed));
    format!("    title timestamps given the GPU's time: {n} ({left} left alone), {:.2} ms later than recorded on average\n", sum as f64 / n.max(1) as f64 / 1e5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stamp_takes_its_share_of_the_batchs_span() {
        // 1000..2000 ticks at 10 a clock tick.
        assert_eq!(time_at([1000, 2000], 0, 4, 10), 100);
        assert_eq!(time_at([1000, 2000], 1, 4, 10), 125);
        assert_eq!(time_at([1000, 2000], 4, 4, 10), 200);
        // After the batch, and in one without commands: its end.
        assert_eq!(time_at([1000, 2000], u32::MAX, 4, 10), 200);
        assert_eq!(time_at([1000, 2000], 0, 0, 10), 200);
    }

    #[test]
    fn memory_the_title_reused_is_left_alone() {
        let mut m = [7u64, 9];
        let s = Stamp { addr: &raw mut m[0] as u64, first: 7, wide: true, after: 0 };
        if crate::mem::readable(s.addr, 8) {
            assert!(replace(s, 50));
            assert!(!replace(s, 60));
        }
        assert_eq!(m[1], 9);
        assert!(!replace(Stamp { addr: s.addr + 4, ..s }, 1), "not aligned");
    }
}
