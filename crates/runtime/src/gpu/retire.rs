//! What the guest is told once GPU work is done: end-of-pipe interrupts and flips (ARCH-SPEC §10
//! B4). The command processor registers each as an item in queue order; the executor reports it
//! reached (`CompletionSink`) after the work before it and the values it writes, and it happens
//! here. An item whose work is dropped (a stretch recorded again, a lost batch) is forgotten.
//!
//! Label values are not items: later batches are ordered after the CPU's label writes
//! (`Exec::depend_on`), so the executor performs those itself before it reports anything.
//!
//! Items happen on the thread that reports them. `DS_RETIRE_THREAD=1`: on a thread of their own,
//! in the order reported.

use gpu_backend::{CompletionSink, QueueId};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// RELEASE_MEM's interrupt with its context id.
    Interrupt { context: u32 },
    /// A flip reserved when its packet was met (`videoout::reserve_flip`).
    Flip { ticket: u64 },
}

/// The end-of-pipe interrupts raised.
pub static INTERRUPTS: AtomicU64 = AtomicU64::new(0);

/// Census of end-of-pipe interrupts (`eop_line`), [graphics queue, other queues]: how long after
/// the command processor met the packet each was raised, in `AGE_BOUNDS_MS` buckets (the last for
/// longer), the longest in µs, and how many were dropped with their work and never raised. Astro
/// Bot's Draw Shadow thread polls its end-of-pipe queue with timeout 0 and takes another 24 KiB
/// block of its command buffer when nothing came (2026-12-22): late or lost interrupts fill it.
static AGES: [[AtomicU64; AGE_BOUNDS_MS.len() + 1]; 2] = [const { [const { AtomicU64::new(0) }; AGE_BOUNDS_MS.len() + 1] }; 2];
static AGE_MAX_US: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static DROPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Dropped interrupts whose packet the same queue registered again ([within 1 ms, 5 ms, 34 ms,
/// later]): a stretch recorded again meets its packets again, so such a drop is a duplicate and
/// nothing is lost; a title reusing its command memory brings the address back a frame or more
/// later. `DROPPED` less these sums are never met again (VULKAN, 2026-12-23).
static AGAIN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Dropped interrupts by (queue, packet address): when (`AGAIN`).
static RECENT_DROPS: Mutex<Option<HashMap<(QueueId, u64), std::time::Instant>>> = Mutex::new(None);

fn note_registered(queue: QueueId, packet: u64) {
    let dropped = {
        let mut g = RECENT_DROPS.lock();
        match g.as_mut() {
            Some(m) if !m.is_empty() => m.remove(&(queue, packet)),
            _ => None,
        }
    };
    if let Some(t) = dropped {
        let us = t.elapsed().as_micros() as u64;
        let k = [1_000, 5_000, 34_000].iter().position(|&b| us < b).unwrap_or(3);
        AGAIN[k].fetch_add(1, Ordering::Relaxed);
    }
}

fn note_dropped(queue: QueueId, packet: u64) {
    let mut g = RECENT_DROPS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() >= 1 << 14 {
        m.clear();
    }
    m.insert((queue, packet), std::time::Instant::now());
}

/// Of `DROPPED`, those raised after all (`raise_dropped`).
static RAISED_LATE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `DS_EOP_RAISE_DROPPED=1`: an end-of-pipe interrupt is never lost with its work (a stretch
/// recorded again, a held or lost batch). It is kept, and raised just before the next item its
/// queue reaches, the first fence after it: late, but raised, as a console raises every
/// RELEASE_MEM interrupt the GPU passes (R2, 2026-12-22: a title that polls for it with timeout 0
/// otherwise waits for another queue's or the next frame's). Off until the census shows drops.
fn raise_dropped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_EOP_RAISE_DROPPED").ok().as_deref() == Some("1"))
}
const AGE_BOUNDS_MS: [u64; 5] = [1, 4, 16, 34, 100];

fn note_age(queue: QueueId, us: u64) {
    let q = (queue.0 != 0) as usize;
    let b = AGE_BOUNDS_MS.iter().position(|&ms| us < ms * 1000).unwrap_or(AGE_BOUNDS_MS.len());
    AGES[q][b].fetch_add(1, Ordering::Relaxed);
    AGE_MAX_US[q].fetch_max(us, Ordering::Relaxed);
}

/// The end-of-pipe census (status line).
pub fn eop_line() -> String {
    let mut s = String::from("    end-of-pipe interrupts, age from the packet met to raised");
    for (q, name) in ["graphics", "other queues"].iter().enumerate() {
        let n: Vec<u64> = AGES[q].iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let mut parts: Vec<String> = AGE_BOUNDS_MS.iter().zip(&n).map(|(ms, k)| format!("<{ms} ms {k}")).collect();
        parts.push(format!("longer {}", n[AGE_BOUNDS_MS.len()]));
        s += &format!("; {name}: {}, longest {} us, dropped with their work {} (raised after all at the next fence {})", parts.join(", "), AGE_MAX_US[q].load(Ordering::Relaxed), DROPPED[q].load(Ordering::Relaxed), RAISED_LATE[q].load(Ordering::Relaxed));
    }
    let a = AGAIN.each_ref().map(|c| c.load(Ordering::Relaxed));
    s += &format!("; dropped ones whose packet the queue registered again: within 1 ms {}, 5 ms {}, 34 ms {}, later {}", a[0], a[1], a[2], a[3]);
    s += "\n";
    s
}

pub struct Retire {
    next: AtomicU64,
    /// (With when it was registered: the census's age.)
    waiting: Mutex<HashMap<(QueueId, u64), (Effect, std::time::Instant, u64)>>,
    /// Interrupts dropped with their work, in order, to raise at their queue's next item
    /// (`raise_dropped`).
    orphans: Mutex<Vec<(QueueId, Effect)>>,
    raise_dropped: bool,
    perform: fn(QueueId, Effect),
    thread: Option<Mutex<Sender<(QueueId, Effect)>>>,
}

impl Retire {
    fn new(perform: fn(QueueId, Effect), own_thread: bool) -> Self {
        let thread = own_thread.then(|| {
            let (send, receive) = std::sync::mpsc::channel();
            let run = move || {
                crate::log::set_thread_name("gpu-retire");
                for (queue, effect) in receive {
                    perform(queue, effect);
                }
            };
            crate::thread::spawn_host("gpu-retire", 1 << 20, Box::new(run)).expect("gpu retire thread");
            Mutex::new(send)
        });
        Self { next: AtomicU64::new(1), waiting: Mutex::new(HashMap::new()), orphans: Mutex::new(Vec::new()), raise_dropped: raise_dropped(), perform, thread }
    }

    /// Registers the effect of the packet `queue`'s command processor is at.
    pub fn item(&'static self, queue: QueueId, effect: Effect) -> Item {
        self.item_at(queue, effect, 0)
    }

    /// `item`, naming the packet's guest address (the census of dropped interrupts, `AGAIN`).
    pub fn item_at(&'static self, queue: QueueId, effect: Effect, packet: u64) -> Item {
        if packet != 0 {
            note_registered(queue, packet);
        }
        let seq = self.next.fetch_add(1, Ordering::Relaxed);
        self.waiting.lock().insert((queue, seq), (effect, std::time::Instant::now(), packet));
        Item { retire: self, queue, seq }
    }
}

impl CompletionSink for Retire {
    fn reached(&self, queue: QueueId, item: u64) {
        // (The sender's lock is held from before the item is taken: items go to the retire thread in
        // the order they are reported, whichever threads report them.)
        let thread = self.thread.as_ref().map(|t| t.lock());
        let Some((effect, met, _)) = self.waiting.lock().remove(&(queue, item)) else { return };
        if matches!(effect, Effect::Interrupt { .. }) {
            note_age(queue, met.elapsed().as_micros() as u64);
        }
        // (Not for a replayed frame, `gpu::replay`: the title is held. Judged now: the replay may be
        // over when the retire thread gets to it.)
        let replaying = super::replay::replaying();
        // (Interrupts dropped before this item, first: they come from the queue's earlier work.)
        let mut effects = Vec::new();
        if self.raise_dropped {
            let mut o = self.orphans.lock();
            if o.iter().any(|(q, _)| *q == queue) {
                o.retain(|&(q, e)| {
                    if q != queue {
                        return true;
                    }
                    if !replaying {
                        RAISED_LATE[(queue.0 != 0) as usize].fetch_add(1, Ordering::Relaxed);
                        effects.push(e);
                    }
                    false
                });
            }
        }
        if !(matches!(effect, Effect::Interrupt { .. }) && replaying) {
            effects.push(effect);
        }
        for effect in effects {
            match &thread {
                Some(t) => t.send((queue, effect)).expect("the gpu retire thread is gone: guest interrupts and flips would be lost"),
                None => (self.perform)(queue, effect),
            }
        }
    }
}

/// A registered item, owned by the work it follows. Dropped with that work: it never happens.
pub struct Item {
    retire: &'static Retire,
    queue: QueueId,
    seq: u64,
}

impl Item {
    pub fn reached(self) {
        self.retire.reached(self.queue, self.seq);
    }

    /// Transfer the registration to a numbered work-list item. The backend adopts a cancellation
    /// guard for it and calls the completion sink only when the work reaches it.
    pub fn into_sequence(self) -> u64 {
        std::mem::ManuallyDrop::new(self).seq
    }
}

impl Drop for Item {
    fn drop(&mut self) {
        // (Reached: nothing is left to remove.)
        let gone = self.retire.waiting.lock().remove(&(self.queue, self.seq));
        if let Some((effect @ Effect::Interrupt { .. }, _, packet)) = gone {
            DROPPED[(self.queue.0 != 0) as usize].fetch_add(1, Ordering::Relaxed);
            if packet != 0 {
                note_dropped(self.queue, packet);
            }
            if self.retire.raise_dropped {
                self.retire.orphans.lock().push((self.queue, effect));
            }
        }
    }
}

fn perform(queue: QueueId, effect: Effect) {
    match effect {
        Effect::Interrupt { context } => {
            INTERRUPTS.fetch_add(1, Ordering::Relaxed);
            crate::hle::libs::agcdriver::raise_eop(context, queue.0);
        }
        Effect::Flip { ticket } => crate::hle::libs::videoout::commit_flip(ticket),
    }
}

static SINK: OnceLock<Arc<Retire>> = OnceLock::new();

/// Adopt the cancellation guard of a work-list item from the runtime's front end. A separate
/// sink installed by a backend test has no registration here.
pub(super) fn adopt(queue: QueueId, item: u64) -> Option<Item> {
    SINK.get().map(|retire| Item { retire: retire.as_ref(), queue, seq: item })
}

/// The front end's sink.
pub fn sink() -> &'static Retire {
    SINK.get_or_init(|| {
        let sink = Arc::new(Retire::new(perform, std::env::var("DS_RETIRE_THREAD").ok().as_deref() == Some("1")));
        super::backend::active().set_sink(sink.clone());
        sink
    }).as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    static SEEN: Mutex<Vec<(u32, Effect)>> = Mutex::new(Vec::new());

    fn seen(queue: QueueId, effect: Effect) {
        SEEN.lock().push((queue.0, effect));
    }

    fn of(queue: u32) -> Vec<Effect> {
        SEEN.lock().iter().filter(|s| s.0 == queue).map(|s| s.1).collect()
    }

    fn retire(own_thread: bool) -> &'static Retire {
        Box::leak(Box::new(Retire::new(seen, own_thread)))
    }

    #[test]
    fn items_happen_when_reached_and_never_when_dropped() {
        let (r, q) = (retire(false), QueueId(0x901));
        let [a, b, c] = [1, 2, 3].map(|context| r.item(q, Effect::Interrupt { context }));
        assert!(of(q.0).is_empty(), "registered, not reached");
        a.reached();
        drop(b);
        c.reached();
        assert_eq!(of(q.0), [1, 3].map(|context| Effect::Interrupt { context }));
        assert!(r.waiting.lock().is_empty());
        r.reached(q, 1);
        assert_eq!(of(q.0).len(), 2, "an item happens once");
        let n = r.item(q, Effect::Interrupt { context: 4 }).into_sequence();
        r.reached(q, n);
        assert_eq!(of(q.0).last(), Some(&Effect::Interrupt { context: 4 }));
    }

    /// With `raise_dropped`, an interrupt dropped with its work is raised just before the next
    /// item its queue reaches, in order, once; another queue's items don't raise it. A dropped
    /// flip stays dropped.
    #[test]
    fn dropped_interrupts_are_raised_at_their_queue_s_next_item() {
        let mut r = Retire::new(seen, false);
        r.raise_dropped = true;
        let r: &'static Retire = Box::leak(Box::new(r));
        let (q, other) = (QueueId(0x931), QueueId(0x932));
        let [a, b, c] = [1, 2, 3].map(|context| r.item(q, Effect::Interrupt { context }));
        let flip = r.item(q, Effect::Flip { ticket: 9 });
        drop(a);
        drop(b);
        drop(flip);
        assert!(of(q.0).is_empty(), "not raised when dropped");
        r.item(other, Effect::Interrupt { context: 7 }).reached();
        assert!(of(q.0).is_empty(), "not by another queue's item");
        c.reached();
        assert_eq!(of(q.0), [1, 2, 3].map(|context| Effect::Interrupt { context }));
        r.item(q, Effect::Interrupt { context: 4 }).reached();
        assert_eq!(of(q.0).len(), 4, "raised once");
        assert!(r.orphans.lock().is_empty());
    }

    /// A dropped interrupt whose packet its queue registers again is counted once, by how soon;
    /// another queue's or another packet's registration doesn't count.
    #[test]
    fn a_dropped_interrupt_registered_again_is_counted() {
        let r = retire(false);
        let (q, other) = (QueueId(0x941), QueueId(0x942));
        let before = AGAIN.each_ref().map(|c| c.load(Ordering::Relaxed)).iter().sum::<u64>();
        drop(r.item_at(q, Effect::Interrupt { context: 1 }, 0x5000));
        r.item_at(other, Effect::Interrupt { context: 2 }, 0x5000).reached();
        r.item_at(q, Effect::Interrupt { context: 3 }, 0x5008).reached();
        r.item_at(q, Effect::Interrupt { context: 4 }, 0x5000).reached();
        r.item_at(q, Effect::Interrupt { context: 5 }, 0x5000).reached();
        let after = AGAIN.each_ref().map(|c| c.load(Ordering::Relaxed)).iter().sum::<u64>();
        assert_eq!(after - before, 1);
    }

    #[test]
    fn the_retire_thread_keeps_the_order() {
        let (r, q) = (retire(true), QueueId(0x902));
        for ticket in 0..100 {
            r.item(q, Effect::Flip { ticket }).reached();
        }
        let t = std::time::Instant::now();
        while of(q.0).len() < 100 && t.elapsed().as_secs() < 10 {
            std::thread::yield_now();
        }
        assert_eq!(of(q.0), (0..100).map(|ticket| Effect::Flip { ticket }).collect::<Vec<_>>());
    }

    /// Four threads take turns on one queue's items while each also reports a queue of its own:
    /// every queue's items happen in the order reported. Every shared item is reported twice at
    /// once and happens once.
    #[test]
    fn reporters_on_several_threads_keep_each_queue_s_order() {
        const THREADS: u64 = 4;
        const ITEMS: u64 = 400;
        for (own_thread, base) in [(false, 0x910), (true, 0x920)] {
            let (r, shared) = (retire(own_thread), QueueId(base));
            let items: Vec<Item> = (0..ITEMS).map(|ticket| r.item(shared, Effect::Flip { ticket })).collect();
            let turn = AtomicU64::new(0);
            std::thread::scope(|s| {
                for t in 0..THREADS {
                    let (items, turn) = (&items, &turn);
                    s.spawn(move || {
                        let own = QueueId(base + 1 + t as u32);
                        for k in 0..ITEMS {
                            if k % THREADS == t {
                                while turn.load(Ordering::Acquire) != k {
                                    std::thread::yield_now();
                                }
                                std::thread::scope(|s| {
                                    s.spawn(|| r.reached(shared, items[k as usize].seq));
                                    r.reached(shared, items[k as usize].seq);
                                });
                                turn.store(k + 1, Ordering::Release);
                            }
                            r.item(own, Effect::Interrupt { context: k as u32 }).reached();
                        }
                    });
                }
            });
            let t = std::time::Instant::now();
            while (0..=THREADS as u32).any(|q| of(base + q).len() < ITEMS as usize) && t.elapsed().as_secs() < 10 {
                std::thread::yield_now();
            }
            assert_eq!(of(base), (0..ITEMS).map(|ticket| Effect::Flip { ticket }).collect::<Vec<_>>());
            for q in 1..=THREADS as u32 {
                assert_eq!(of(base + q), (0..ITEMS).map(|k| Effect::Interrupt { context: k as u32 }).collect::<Vec<_>>());
            }
            drop(items);
            assert!(r.waiting.lock().is_empty());
        }
    }
}
