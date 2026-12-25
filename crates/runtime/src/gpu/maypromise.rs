//! May promise (`tune may_promise`, native-session/MAY-PROMISE.md): a command processor whose label
//! wait another queue's batch satisfies, recorded but not yet submitted, goes on recording instead
//! of blocking and having that batch sent at once (a label-forced submit: 83,098 in an NBA start of
//! 672d2a50, of which 199 were followed by a packet reading on the CPU what the awaited work writes).
//!
//! The promise is settled, the waiter brought to where a blocking wait would have left it (the
//! writer's batch submitted, `Exec::depend_on` its number), before anything of the waiter's could
//! see the order differ:
//! - its own next submission (`Exec::submit_for`: its batch must follow the writer's on the device),
//!   so the writer's batch goes no later than the waiter's would have, and `gpu_hungry` stays the
//!   judge of both;
//! - a CP effect the CPU performs (`Exec::act_after_gpu`: it must follow the awaited work);
//! - a read on the CPU of memory the writer's batches recorded and not yet submitted write: the
//!   command processor's reads (`Cp::sync_reads`: indirect and multi-draw arguments and their
//!   count buffers, indirect dispatches, COND_EXEC, CP branches on memory, register pairs, DMA and
//!   COPY_DATA sources; `Cp::pred_value`: predicates, occlusion and primitive counts), and every
//!   executor check of unfinished writes before a CPU read (`INFLIGHT`: uploads, batch-start
//!   copies, descriptor and table reads, write-backs).
//!
//! No cycle (`Graph`): a waiter promises only toward a batch whose recorder itself awaits no
//! unsubmitted batch, and only while no other queue awaits its own unsubmitted batch; a refused
//! waiter blocks as before, and that path submits its own batch first. So every waiter's writer has
//! nothing to wait for but its own recording, and every promise is one step deep.
//!
//! Not promised (refusals, counted): the switch off; a command processor held, past a run or a
//! wait, in a parallel run or settling one, or capturing; a label without such a write, or whose
//! last value there does not satisfy the wait (written held, in a parallel run, or late: written
//! by the CPU after its batch); the waiter's own batch; and the two graph refusals.

use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use super::exec::OpenWrites;

/// A label write in a batch recorded and not yet submitted.
struct Writer {
    /// Its executor's submit request (`Exec::submit_request`): set, it submits at its next packet.
    flag: Arc<AtomicBool>,
    /// The batch's number once submitted (0 before), shared by all its label writes.
    seq: Arc<AtomicU64>,
    value: u64,
    bytes: u8,
    open: Arc<OpenWrites>,
}

/// Label writes of unsubmitted batches by their 8-byte word, and each recording executor's cell
/// for its open batch's number (by its submit request's address).
#[derive(Default)]
struct Writers {
    labels: HashMap<u64, Writer>,
    cells: HashMap<usize, Arc<AtomicU64>>,
}

static WRITERS: Mutex<Option<Writers>> = Mutex::new(None);
static GRAPH: Mutex<Graph> = Mutex::new(Graph { edges: Vec::new() });

fn id(flag: &Arc<AtomicBool>) -> usize {
    Arc::as_ptr(flag) as usize
}

/// Edges (waiter, writer) of promises not yet settled, by executor (`id`). A promise is one step
/// deep: its writer awaits nothing unsubmitted, and no one awaits its waiter's open batch.
#[derive(Default, Debug)]
pub(super) struct Graph {
    edges: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Refusal {
    Off,
    Held,
    NoWriter,
    Value,
    Own,
    WriterAwaits,
    WaiterAwaited,
}

const REFUSALS: [&str; 7] = [
    "switch off",
    "held, past a run or wait, parallel, settling or capturing",
    "no unsubmitted GPU write of the label (held, parallel, late or none)",
    "its last value there does not satisfy the wait",
    "the waiter's own batch",
    "the writer awaits an unsubmitted batch itself",
    "another queue awaits the waiter's unsubmitted batch",
];

impl Graph {
    pub(super) fn try_add(&mut self, waiter: usize, writer: usize) -> Result<(), Refusal> {
        if waiter == writer {
            return Err(Refusal::Own);
        }
        if self.edges.iter().any(|e| e.0 == writer) {
            return Err(Refusal::WriterAwaits);
        }
        if self.edges.iter().any(|e| e.1 == waiter) {
            return Err(Refusal::WaiterAwaited);
        }
        self.edges.push((waiter, writer));
        Ok(())
    }

    /// The writer's batch was submitted: nothing awaits it unsubmitted any more.
    pub(super) fn writer_submitted(&mut self, writer: usize) {
        self.edges.retain(|e| e.1 != writer);
    }

    /// The waiter settled its promises.
    pub(super) fn settled(&mut self, waiter: usize) {
        self.edges.retain(|e| e.0 != waiter);
    }

    /// The longest chain of edges (0: none); a cycle gives `usize::MAX`.
    pub(super) fn longest(&self) -> usize {
        fn from(g: &Graph, n: usize, seen: &mut Vec<usize>) -> usize {
            if seen.contains(&n) {
                return usize::MAX;
            }
            seen.push(n);
            let mut best = 0usize;
            for e in g.edges.iter().filter(|e| e.0 == n) {
                let d = from(g, e.1, seen);
                if d == usize::MAX {
                    return d;
                }
                best = best.max(d + 1);
            }
            seen.pop();
            best
        }
        self.edges.iter().map(|e| from(self, e.0, &mut Vec::new())).max().unwrap_or(0)
    }
}

/// A promise of this thread's command processor not yet settled.
struct Pending {
    a: u64,
    writer: usize,
    seq: Arc<AtomicU64>,
    flag: Arc<AtomicBool>,
    open: Arc<OpenWrites>,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static PENDING: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
    static WAITER: Cell<usize> = const { Cell::new(0) };
    /// Batch numbers settled promises wait for, for the executor's next `depend_on`.
    static DEPS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// [promised, settled before the waiter's submission, before a CP effect, before a CPU read of
/// the writer's open writes, settled with the writer's batch already submitted (of all settled),
/// ns spent settling, settles that waited over 1 ms].
pub(super) static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(super) static REFUSED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[derive(Clone, Copy)]
pub(super) enum Why {
    Submit = 1,
    Effect = 2,
    Read = 3,
}

fn refuse(r: Refusal) -> Result<(), Refusal> {
    REFUSED[r as usize].fetch_add(1, Ordering::Relaxed);
    Err(r)
}

/// A GPU-side label write recorded in an open batch (`Exec::gpu_cp_write`), while the switch is on.
pub(super) fn note_writer(a: u64, value: u64, bytes: u8, flag: &Arc<AtomicBool>, open: &Arc<OpenWrites>) {
    let mut g = WRITERS.lock();
    let w = g.get_or_insert_with(Writers::default);
    let seq = w.cells.entry(id(flag)).or_default().clone();
    w.labels.insert(a & !7, Writer { flag: flag.clone(), seq, value, bytes, open: open.clone() });
}

/// The executor's open batch was submitted as batch `seq` (after its label writes' promises were
/// made): its label writes leave, and promises toward it settle at once.
pub(super) fn writer_submitted(flag: &Arc<AtomicBool>, seq: u64) {
    let me = id(flag);
    {
        let mut g = WRITERS.lock();
        let Some(w) = g.as_mut() else { return };
        let Some(cell) = w.cells.remove(&me) else { return };
        cell.store(seq, Ordering::Release);
        w.labels.retain(|_, l| id(&l.flag) != me);
    }
    GRAPH.lock().writer_submitted(me);
}

/// Whether the waiter may go on past its wait on `a` (`own`: its executor's submit request): Ok
/// when promised (the caller records on), else the reason, counted.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_promise(own: &Arc<AtomicBool>, cp_free: bool, a: u64, wide: bool, func: u32, mask: u64, reference: u64) -> Result<(), Refusal> {
    if !super::tune::may_promise() {
        return refuse(Refusal::Off);
    }
    if !cp_free {
        return refuse(Refusal::Held);
    }
    let (writer, seq, flag, open) = {
        let g = WRITERS.lock();
        let Some(w) = g.as_ref().and_then(|w| w.labels.get(&(a & !7))) else { return refuse(Refusal::NoWriter) };
        let v = if wide { w.value } else { w.value & 0xFFFF_FFFF };
        if (wide && w.bytes < 8) || !guest_gpu::pm4::compare(func, v & mask, reference & mask) {
            return refuse(Refusal::Value);
        }
        (id(&w.flag), w.seq.clone(), w.flag.clone(), w.open.clone())
    };
    let waiter = id(own);
    if let Err(r) = GRAPH.lock().try_add(waiter, writer) {
        return refuse(r);
    }
    WAITER.with(|c| c.set(waiter));
    PENDING.with(|p| p.borrow_mut().push(Pending { a, writer, seq, flag, open }));
    ACTIVE.with(|c| c.set(true));
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Whether this thread holds an unsettled promise (one thread-local read).
#[inline]
pub(super) fn active() -> bool {
    ACTIVE.with(|c| c.get())
}

/// Settles this thread's promises before a CPU read of `reads` when one's writer recorded writes
/// there not yet submitted (or has submitted meanwhile: settling is then a look).
#[inline]
pub(super) fn before_read(reads: &[(u64, u64)]) {
    if active() {
        before_read_slow(reads);
    }
}

/// Whether a CPU read of `reads` settles a promise: its writer's batch was submitted meanwhile
/// (settling is a look), or that writer recorded writes there not yet submitted.
fn must_settle(seq: u64, open: &OpenWrites, reads: &[(u64, u64)]) -> bool {
    seq != 0 || open.overlaps_any(reads)
}

#[cold]
fn before_read_slow(reads: &[(u64, u64)]) {
    let hit = PENDING.with(|p| p.borrow().iter().any(|p| must_settle(p.seq.load(Ordering::Acquire), &p.open, reads)));
    if hit {
        settle(Why::Read);
    }
}

/// Brings this thread's promises to where a blocking wait would have left them: each writer's
/// batch submitted (asked for, as a blocked wait asks), its number kept for `take_deps`.
pub(super) fn settle(why: Why) {
    let pending = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    ACTIVE.with(|c| c.set(false));
    if pending.is_empty() {
        return;
    }
    let t0 = std::time::Instant::now();
    let mut deps = Vec::with_capacity(pending.len());
    let mut went_first = true;
    for p in &pending {
        let mut s = p.seq.load(Ordering::Acquire);
        if s == 0 {
            went_first = false;
            p.flag.store(true, Ordering::SeqCst);
            let mut warned = false;
            while s == 0 {
                if super::shutting_down() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(20));
                // (Asked again: a submission between the write's note and the first ask clears it.)
                p.flag.store(true, Ordering::SeqCst);
                s = p.seq.load(Ordering::Acquire);
                if !warned && t0.elapsed() >= std::time::Duration::from_secs(1) {
                    warned = true;
                    crate::warn!("gpu: may_promise: waiting over 1 s for the batch writing label {:#x} to be submitted (writer {:#x})", p.a, p.writer);
                }
            }
        }
        if s != 0 {
            deps.push(s);
        }
    }
    GRAPH.lock().settled(WAITER.with(|c| c.get()));
    DEPS.with(|d| d.borrow_mut().extend(deps));
    COUNTS[why as usize].fetch_add(1, Ordering::Relaxed);
    COUNTS[4].fetch_add(went_first as u64, Ordering::Relaxed);
    let ns = t0.elapsed().as_nanos() as u64;
    COUNTS[5].fetch_add(ns, Ordering::Relaxed);
    COUNTS[6].fetch_add((ns > 1_000_000) as u64, Ordering::Relaxed);
}

/// The batch numbers settled promises wait for (`Exec::depend_on`, before its next submission or
/// CP effect).
pub(super) fn take_deps() -> Vec<u64> {
    DEPS.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

/// The status line: promised and refused by reason, settled by reason.
pub(super) fn status() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    let refused: Vec<String> = REFUSALS.iter().zip(&REFUSED).filter(|(_, n)| n.load(Ordering::Relaxed) > 0).map(|(k, n)| format!("{k} {}", n.load(Ordering::Relaxed))).collect();
    let settled = c[1] + c[2] + c[3];
    format!(
        "may promise: promised {}, refused {} ({}); settled before the waiter's submission {}, a CP effect {}, a CPU read of the writer's open writes {}; of them with the writer's batch already sent {}; settling {:.1} ms in all, {} over 1 ms",
        c[0],
        REFUSED.iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>(),
        if refused.is_empty() { "none".to_string() } else { refused.join(", ") },
        c[1],
        c[2],
        c[3],
        c[4].min(settled),
        c[5] as f64 / 1e6,
        c[6]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The count is not blind: a multi-draw whose count word and records the awaited batch writes,
    /// recorded and not yet submitted, settles the promise before the CPU reads them (`sync_reads`
    /// gets those ranges, cp.rs `draw_indirect_multi`); one reading elsewhere goes on.
    #[test]
    fn a_read_of_the_awaited_batchs_writes_settles_the_promise() {
        let open = OpenWrites::default();
        // (The culling dispatch writes the records at 0x1000 and the count at 0x2000.)
        open.add(0x1000, 0x500);
        open.add(0x2000, 4);
        let (count, records) = ((0x2000u64, 4u64), (0x1000u64, 20 * 5u64));
        assert!(must_settle(0, &open, &[count]));
        assert!(must_settle(0, &open, &[records]));
        assert!(must_settle(0, &open, &[(0x14f0, 0x40)]), "partly over the records");
        assert!(!must_settle(0, &open, &[(0x3000, 0x100)]), "elsewhere: the promise holds");
        assert!(must_settle(77, &open, &[(0x3000, 0x100)]), "the writer's batch went: settled by a look");
    }

    /// Two rings promising each other: the second is refused (it takes the blocking road, which
    /// submits its own batch first); after the writer's submission it may.
    #[test]
    fn two_rings_never_promise_each_other() {
        let mut g = Graph::default();
        let (w, a) = (1, 2);
        assert_eq!(g.try_add(w, a), Ok(()));
        assert_eq!(g.try_add(a, w), Err(Refusal::WriterAwaits));
        assert_eq!(g.longest(), 1);
        g.writer_submitted(a);
        assert_eq!(g.try_add(a, w), Ok(()));
        assert_eq!(g.longest(), 1);
    }

    /// A chain through a waiter is refused at either end, and no sequence of promises,
    /// submissions and settles over four rings makes a chain longer than one step, or a cycle.
    #[test]
    fn promises_stay_one_step_deep_under_any_order() {
        let mut g = Graph::default();
        assert_eq!(g.try_add(1, 2), Ok(()));
        assert_eq!(g.try_add(3, 1), Err(Refusal::WriterAwaits), "toward a waiter whose promise is open");
        assert_eq!(g.try_add(2, 3), Err(Refusal::WaiterAwaited), "a writer that others await");
        assert_eq!(g.try_add(4, 4), Err(Refusal::Own));
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let (p, q) = ((x % 4) as usize + 1, ((x >> 8) % 4) as usize + 1);
            match (x >> 16) % 3 {
                0 => {
                    let _ = g.try_add(p, q);
                }
                1 => g.writer_submitted(q),
                _ => g.settled(p),
            }
            assert!(g.longest() <= 1, "{g:?}");
        }
    }

}
