//! Offload only cache packets. They have no guest operands, effects, prepared
//! residency, prologue, or externally visible ticket until the stream drains.
//! Everything with a writer still publishes inside the VM guard on the CP.
use super::*;
use std::sync::mpsc::{self, Receiver, SyncSender};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| selected(std::env::var("DS_NATIVE_SUBMIT_BATCH").ok().as_deref()))
}

fn selected(value: Option<&str>) -> bool {
    value == Some("1")
}

fn hungry(depth: u64, age: Duration) -> bool {
    match depth {
        0 => age >= Duration::from_micros(50),
        1 => age >= Duration::from_micros(300),
        _ => false,
    }
}

pub(super) fn acquire(list: &WorkList, index: usize) -> Option<&[u32]> {
    let work = &list.work()[index];
    (matches!(work.node.op, Op::Sync(GuestSync::Acquire { .. })) && !work.node.predicated())
        .then(|| list.body(work))
}

enum Message {
    Plain(Instant, Vec<bool>),
    Drain,
}

struct Stream {
    tx: SyncSender<Message>,
    ack: Receiver<Ticket>,
    pending: bool,
    engine: &'static NativeBackend,
    lane: sync::QueueId,
}

fn depth(engine: &NativeBackend, lane: sync::QueueId) -> u64 {
    engine.queues.submitted().seq(lane).saturating_sub(engine.queues.completed().seq(lane))
}

pub(super) fn open(engine: &'static NativeBackend, queue: QueueId) -> Option<Box<dyn SubmitStream>> {
    if !enabled() { return None; }
    let lane = engine.lane(queue);
    let (tx, rx) = mpsc::sync_channel(16);
    let (done, ack) = mpsc::channel();
    std::thread::Builder::new().name(format!("amd-submit-{}", lane.0)).spawn(move || {
        worker(rx, || depth(engine, lane), |entries| {
            let start = Instant::now();
            let t = engine.submit_with_label_dependencies(queue, lane, entries, &[],
                crate::pm4::CacheInvalidate::CONSERVATIVE, &[], None)
                .unwrap_or_else(|e| engine.refuse(&format!("native cache submit failed: {e:?}")));
            let elapsed = start.elapsed();
            time("queue submit", elapsed);
            time("submit: cache worker", elapsed);
            engine.lists.fetch_add(1, Ordering::Relaxed);
            Ticket { queue, seq: t.seq }
        }, |t| { let _ = done.send(t); });
    }).ok()?;
    Some(Box::new(Stream { tx, ack, pending: false, engine, lane }))
}

impl SubmitStream for Stream {
    fn defer(&mut self, list: &WorkList) -> bool {
        if list.is_empty() || !list.items().is_empty() || !list.submitted_waits().is_empty() {
            return false;
        }
        let mut scopes = Vec::new();
        let mut previous = None;
        for i in 0..list.work().len() {
            let Some(body) = acquire(list, i) else { return false };
            if previous != Some(body) {
                scopes.push(body.get(6).is_none_or(|gcr| gcr & 3 != 0));
                previous = Some(body);
            }
        }
        self.tx.send(Message::Plain(Instant::now(), scopes)).expect("native submit worker stopped");
        self.pending = true;
        true
    }

    fn drain(&mut self) -> Option<Ticket> {
        if !self.pending { return None; }
        self.tx.send(Message::Drain).expect("native submit worker stopped");
        self.pending = false;
        Some(self.ack.recv().expect("native submit worker stopped"))
    }

    fn feed(&self, age: Duration) -> bool {
        !self.pending && age >= Duration::from_micros(50) && hungry(depth(self.engine, self.lane), age)
    }
}

impl Drop for Stream {
    fn drop(&mut self) { self.drain(); }
}

fn worker(rx: Receiver<Message>, depth: impl Fn() -> u64, mut submit: impl FnMut(&[Entry]) -> Ticket, mut ack: impl FnMut(Ticket)) {
    let mut last = None;
    while let Ok(message) = rx.recv() {
        let Message::Plain(start, mut scopes) = message else {
            ack(last.take().expect("drain after a job"));
            continue;
        };
        let mut count = 1;
        let mut drain = false;
        while count < 16 && depth() >= 2 {
            let Some(left) = Duration::from_millis(3).checked_sub(start.elapsed()) else { break };
            match rx.recv_timeout(left.min(Duration::from_micros(50))) {
                Ok(Message::Plain(_, next)) => { scopes.extend(next); count += 1; }
                Ok(Message::Drain) => { drain = true; break; }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let entries: Vec<_> = scopes.into_iter().map(|instruction| Entry {
            item_seq: 0, item: Item::CpBarrier { instruction },
        }).collect();
        last = Some(submit(&entries));
        if drain { ack(last.take().unwrap()); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_worker_requires_explicit_opt_in() {
        assert!(!selected(None));
        assert!(!selected(Some("0")));
        assert!(!selected(Some("true")));
        assert!(selected(Some("1")));
    }

    #[test]
    fn acquire_scope_excludes_events_and_predicates() {
        use guest_gpu::{ir, opcodes::op, worklist::Builder};
        let mut b = Builder::new(0x2000, 0x400, 0x4000, &[]);
        for (opcode, pred, flags) in [(op::ACQUIRE_MEM, 0, 1), (op::ACQUIRE_MEM, 0, 1),
            (op::ACQUIRE_MEM, 0, 2), (op::EVENT_WRITE, 0, 0), (op::ACQUIRE_MEM, 1, 1)] {
            let read = |i| if i == 6 { flags } else { 0 };
            let node = ir::decode(0x2000, 3 << 30 | 6 << 16 | opcode << 8 | pred, 7, &read);
            b.push(node, &read).unwrap();
        }
        let scope = |i| acquire(b.list(), i);
        assert!(scope(0).is_some());
        assert_eq!(scope(0), scope(1));
        assert_ne!(scope(1), scope(2));
        assert_eq!(scope(3), None);
        assert_eq!(scope(4), None);
    }

    #[test]
    fn feed_limits_and_waiter_break() {
        for (depth, us, expected) in [(0,49,false), (0,50,true), (1,299,false), (1,300,true), (2,3000,false)] {
            assert_eq!(hungry(depth, Duration::from_micros(us)), expected);
        }
        for (depth, jobs, expected) in [(2,2,vec![2]), (1,2,vec![1,1]), (2,17,vec![16,1])] {
            let (tx, rx) = mpsc::sync_channel(20);
            let start = Instant::now() + Duration::from_secs(1);
            for _ in 0..jobs { tx.send(Message::Plain(start, vec![false])).unwrap(); }
            tx.send(Message::Drain).unwrap();
            drop(tx);
            let mut sizes = Vec::new();
            let mut result = Vec::new();
            worker(rx, || depth, |entries| {
                sizes.push(entries.len());
                Ticket { queue: QueueId(0), seq: sizes.len() as u64 }
            }, |t| result.push(t.seq));
            assert_eq!(sizes, expected);
            assert_eq!(result, [sizes.len() as u64]);
        }
    }
}
