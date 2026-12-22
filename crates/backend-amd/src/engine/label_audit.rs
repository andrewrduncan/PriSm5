//! Opt-in observation only. Keep this separate from SubmittedLabels proofs:
//! a refused packet is evidence about a stall, never a usable receipt.
use super::*;
use std::collections::VecDeque;

const HISTORY: usize = 65536;
struct Event {
    at: Instant,
    lane: u8,
    ticket: Option<u64>,
    packet: Option<u64>,
    kind: &'static str,
    start: u64,
    bytes: u64,
    literal: Option<u64>,
}

impl Event {
    fn overlaps(&self, address: u64, width: u64) -> bool {
        self.bytes != 0 && self.start < address.saturating_add(width)
            && address < self.start.saturating_add(self.bytes)
    }

    fn matches(&self, wait: &WaitCond) -> Option<bool> {
        let offset = wait.at.address.checked_sub(self.start)?;
        let width = if wait.at.wide { 8 } else { 4 };
        if offset.checked_add(width)? > self.bytes.min(8) { return None; }
        let value = self.literal? >> (offset * 8);
        Some(wait.test.satisfied(if wait.at.wide { value } else { value & 0xffff_ffff }))
    }
}

fn log() -> Option<&'static Mutex<VecDeque<Event>>> {
    static LOG: OnceLock<Option<Mutex<VecDeque<Event>>>> = OnceLock::new();
    LOG.get_or_init(|| (std::env::var("DS_NATIVE_LABEL_AUDIT").as_deref() == Ok("1"))
        .then(|| Mutex::new(VecDeque::with_capacity(HISTORY)))).as_ref()
}

fn record(events: &mut VecDeque<Event>, event: Event) {
    if events.len() == HISTORY { events.pop_front(); }
    events.push_back(event);
}

pub(super) fn submitted(ticket: sync::Ticket, entries: &[Entry]) {
    let Some(log) = log() else { return };
    let mut events = log.lock().unwrap();
    let at = Instant::now();
    for entry in entries {
        let Some((start, bytes)) = entry.item.cp_access().1 else { continue };
        let (kind, literal) = match &entry.item {
            Item::LabelWrite { value, .. } => ("label", Some(*value)),
            Item::WriteData { data, .. } => ("write", data.first().map(|&v| u64::from(v)
                | (u64::from(data.get(1).copied().unwrap_or_default()) << 32))),
            _ => ("other CP", None),
        };
        record(&mut events, Event { at, lane: ticket.queue.0, ticket: Some(ticket.seq),
            packet: None, kind, start, bytes, literal });
    }
}

fn refused(op: &Op) -> Option<(u64, u64, Option<u64>)> {
    Some(match *op {
        Op::Release(r) => match r.data_kind() {
            0 => return None,
            1 => (r.address, 4, Some(r.data)),
            2 => (r.address, 8, Some(r.data)),
            _ => (r.address, 8, None),
        },
        Op::Memory(Memory::Write { address, data, fixed_address, .. }) =>
            (address, if fixed_address { 4 } else { u64::from(data.count) * 4 }, None),
        Op::Memory(Memory::Copy { to, wide, .. }) => (to, if wide { 8 } else { 4 }, None),
        Op::Memory(Memory::Dma(d)) => (d.to, d.bytes(), None),
        Op::Memory(Memory::LodStats { buffer, size, .. }) => (buffer, u64::from(size), None),
        _ => return None,
    })
}

pub(super) fn skipped(lane: sync::QueueId, packet: u64, op: &Op) {
    let Some(log) = log() else { return };
    let Some((start, bytes, literal)) = refused(op) else { return };
    record(&mut log.lock().unwrap(), Event { at: Instant::now(), lane: lane.0,
        ticket: None, packet: Some(packet), kind: "skipped CP candidate", start, bytes, literal });
}

struct Poll {
    key: (QueueId, WaitCond),
    start: Instant,
    reported: bool,
}

thread_local! {
    static POLL: std::cell::RefCell<Option<Poll>> = const { std::cell::RefCell::new(None) };
}

// Each front end polls its current condition on one thread. Report once on a
// long wait and once at recovery (either host comparison or a GPU receipt).
pub(super) fn poll(q: QueueId, wait: &WaitCond, state: &'static str, queues: &Queues) {
    let Some(log) = log() else { return };
    let elapsed = POLL.with_borrow_mut(|slot| {
        let key = (q, *wait);
        if state != "waiting" {
            return slot.take().filter(|p| p.key == key && p.reported).map(|p| p.start.elapsed());
        }
        if slot.as_ref().is_none_or(|p| p.key != key) {
            *slot = Some(Poll { key, start: Instant::now(), reported: false });
        }
        let p = slot.as_mut().unwrap();
        if p.reported || p.start.elapsed() < Duration::from_millis(500) { return None; }
        p.reported = true;
        Some(p.start.elapsed())
    });
    let Some(elapsed) = elapsed else { return };
    let completed = queues.completed();
    let events = log.lock().unwrap();
    let mut rows = Vec::new();
    for e in events.iter().rev().filter(|e| e.overlaps(wait.at.address, if wait.at.wide { 8 } else { 4 })).take(8) {
        let done = e.ticket.map(|seq| completed.seq(sync::QueueId(e.lane)) >= seq);
        rows.push(format!("{} q{} ticket {:?} packet {:x?} done {done:?} matches {:?} age {}ms",
            e.kind, e.lane, e.ticket, e.packet, e.matches(wait), e.at.elapsed().as_millis()));
    }
    let history = events.front().map(|e| e.at.elapsed().as_millis());
    drop(events);
    eprintln!("native label audit {state} q{} {wait:x?} {}ms history {history:?}ms newest first {rows:?}", q.0, elapsed.as_millis());
}

#[test]
fn label_audit_checks_word_offsets_and_refused_destinations() {
    use guest_gpu::pm4::{WaitAddress, WaitComparison};
    let wait = WaitCond { at: WaitAddress { control: 0x13, address: 0x1004, wide: false },
        test: WaitComparison { function: 3, reference: 7, mask: u32::MAX as u64 } };
    let e = Event { at: Instant::now(), lane: 1, ticket: Some(42), packet: None,
        kind: "label", start: 0x1000, bytes: 8, literal: Some(7 << 32) };
    assert!(e.overlaps(0x1004, 4));
    assert!(!e.overlaps(0x1008, 4));
    assert_eq!(e.matches(&wait), Some(true));
    assert_eq!(Event { bytes: 4, ..e }.matches(&wait), None);
    assert_eq!(refused(&Op::Memory(Memory::Copy { source: 1, destination: 5, wide: false,
        from: 0x2000, to: 0x1004 })), Some((0x1004, 4, None)));
    let release = Release { event: 0x28, select: 1 << 29, address: 0x1004, data: 7, context: 0 };
    assert_eq!(refused(&Op::Release(release)), Some((0x1004, 4, Some(7))));
    assert_eq!(refused(&Op::Release(Release { select: 0, ..release })), None);
    assert_eq!(refused(&Op::Nop), None);
}
