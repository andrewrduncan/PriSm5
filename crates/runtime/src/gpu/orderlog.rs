//! Order log (diagnosis, off by default): in which order the work of a writer program, a counter
//! the writer's queue sets after it, and reader programs reaches the card. Everything goes to one
//! main queue in batch order (`tune async_gfx` 0), so the batch sequence a piece of work is
//! submitted in is the card's order.
//!
//! `DS_ORDER_LOG=<writer hex>:<resource>,<reader hex>:<resource>[,...],<counter hex>`: the first
//! program is the writer, the others readers; each named resource is a buffer whose base is
//! logged; the entry without a resource is the address of the counter (a WRITE_DATA). Per counter
//! write one line: the counter's value and the writer's last dispatch before it (base, batch,
//! flip, time). Per reader binding (once a batch and base): its base, batch, flip and time, the
//! counter value of the writer work that last wrote that base, and the highest counter value
//! submitted before it. `DS_ORDER_LOG_MAX` lines (default 4000).
//!
//! Events are kept per recording thread and stamped when that thread pushes a batch: parallel
//! workers' chunks are pushed by another thread, so record serially with it (`DS_PAR=0
//! DS_PAR_COMPUTE=0 DS_HELD_RUNS=0`); the writer count per counter line is the sanity check.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

struct Config {
    /// (program, resource): the first the writer.
    progs: Vec<(u64, usize)>,
    counter: Option<u64>,
    max: u64,
}

fn parse(v: &str) -> Config {
    let hex = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
    let mut progs = Vec::new();
    let mut counter = None;
    for item in v.split([',', ';']).map(str::trim).filter(|x| !x.is_empty()) {
        match item.split_once(':') {
            Some((a, r)) => {
                if let (Some(a), Ok(r)) = (hex(a), r.trim().parse()) {
                    progs.push((a, r));
                }
            }
            None => counter = hex(item).or(counter),
        }
    }
    Config { progs, counter, max: 4000 }
}

fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| {
        let mut c = parse(&std::env::var("DS_ORDER_LOG").unwrap_or_default());
        if let Some(m) = std::env::var("DS_ORDER_LOG_MAX").ok().and_then(|v| v.parse().ok()) {
            c.max = m;
        }
        c
    })
}

pub fn on() -> bool {
    !config().progs.is_empty()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ev {
    /// A listed program's binding: (program, resource, base, flip, ms).
    Bind(u64, usize, u64, u64, u64),
    /// The counter's write: (value, flip, ms).
    Counter(u64, u64, u64),
}

thread_local! {
    /// This recording thread's events since its last batch (`stamp`).
    static PENDING: RefCell<Vec<Ev>> = const { RefCell::new(Vec::new()) };
}

fn now() -> (u64, u64) {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let ms = T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    (crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, ms)
}

/// A program is recorded (a dispatch, or a draw's stage): its listed resource's buffer base,
/// `base(i)` for resource i.
pub fn program(addr: u64, base: impl Fn(usize) -> Option<u64>) {
    if !on() {
        return;
    }
    let Some(&(_, res)) = config().progs.iter().find(|(a, _)| *a == addr) else { return };
    let Some(b) = base(res) else { return };
    let (flip, ms) = now();
    PENDING.with(|p| p.borrow_mut().push(Ev::Bind(addr, res, b, flip, ms)));
}

/// A CP write of `value` to `addr` is recorded.
pub fn counter(addr: u64, value: u64) {
    if !on() || config().counter != Some(addr) {
        return;
    }
    let (flip, ms) = now();
    PENDING.with(|p| p.borrow_mut().push(Ev::Counter(value, flip, ms)));
}

#[derive(Default)]
struct State {
    /// The writer's last dispatch since the last counter write: (base, batch, flip, ms).
    last_write: Option<(u64, u64, u64, u64)>,
    /// The writer's dispatches since the last counter write (a sanity count: a fixed number a
    /// frame, else events landed in the wrong batch).
    writes: u64,
    /// Base -> the counter value that closed the writer work that last wrote it.
    written_by: HashMap<u64, u64>,
    highest: Option<u64>,
    /// (batch, base) of the last reader line (one a batch and base).
    last_read: Option<(u64, u64)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static LINES: AtomicU64 = AtomicU64::new(0);

/// The lines `events` make, in order, given the writer `writer` (pure: `stamp`, tests).
fn lines_for(st: &mut State, writer: u64, queue: &str, seq: u64, events: &[Ev]) -> Vec<String> {
    let mut out = Vec::new();
    for &e in events {
        match e {
            Ev::Bind(a, _, base, flip, ms) if a == writer => {
                st.last_write = Some((base, seq, flip, ms));
                st.writes += 1;
            }
            Ev::Bind(a, res, base, flip, ms) => {
                if st.last_read == Some((seq, base)) {
                    continue;
                }
                st.last_read = Some((seq, base));
                let by = st.written_by.get(&base).copied();
                let fmt = |v: Option<u64>| v.map_or("none".to_string(), |v| format!("{v:#x}"));
                let behind = match (st.highest, by) {
                    (Some(h), Some(b)) => format!("{}", h.wrapping_sub(b)),
                    _ => "?".into(),
                };
                out.push(format!(
                    "order log: {a:#x} reads resource {res} at {base:#x}: batch {seq} ({queue}), recorded at flip {flip}, {ms} ms; written last by the work closed by counter {}; highest counter before it {}; behind by {behind}",
                    fmt(by),
                    fmt(st.highest)
                ));
            }
            Ev::Counter(v, flip, ms) => {
                let w = st.last_write.take();
                let n = std::mem::take(&mut st.writes);
                if let Some((base, _, _, _)) = w {
                    st.written_by.insert(base, v);
                }
                st.highest = Some(st.highest.map_or(v, |h| h.max(v)));
                out.push(match w {
                    Some((base, wseq, wflip, wms)) => format!(
                        "order log: counter {v:#x} written: batch {seq} ({queue}), recorded at flip {flip}, {ms} ms; {n} writer dispatches since the last; the last wrote {base:#x}: batch {wseq}, recorded at flip {wflip}, {wms} ms"
                    ),
                    None => format!("order log: counter {v:#x} written: batch {seq} ({queue}), recorded at flip {flip}, {ms} ms; no writer dispatch since the counter's last write"),
                });
            }
        }
    }
    out
}

/// A batch of this thread's recording got sequence number `seq` (`exec::push_batch`, under the
/// batch queue's lock, so in sequence order): its events are logged with it.
pub fn stamp(queue: &str, seq: u64) {
    if !on() {
        return;
    }
    let events = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    if events.is_empty() {
        return;
    }
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    for l in lines_for(st, config().progs[0].0, queue, seq, &events) {
        if LINES.fetch_add(1, Ordering::Relaxed) < config().max {
            crate::info!("{l}");
        }
    }
}

/// The status line (empty while off).
pub fn line() -> String {
    if !on() {
        return String::new();
    }
    format!("    order log (`DS_ORDER_LOG`): {} lines (at most {})\n", LINES.load(Ordering::Relaxed), config().max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_config_names_the_writer_the_readers_and_the_counter() {
        let c = parse("8000147600:3,803585b300:6,20000000a0");
        assert_eq!(c.progs, vec![(0x8000147600, 3), (0x803585b300, 6)]);
        assert_eq!(c.counter, Some(0x20000000a0));
    }

    #[test]
    fn a_reader_learns_which_counter_closed_the_work_that_wrote_its_base() {
        let (w, r) = (0x10, 0x20);
        let mut st = State::default();
        // Physics 5 writes A, physics 6 writes B; then a draw reads A.
        let a = lines_for(&mut st, w, "c", 1, &[Ev::Bind(w, 3, 0xA, 1, 0), Ev::Counter(5, 1, 0)]);
        assert!(a[0].contains("counter 0x5 written") && a[0].contains("1 writer dispatches") && a[0].contains("wrote 0xa"), "{a:?}");
        lines_for(&mut st, w, "c", 2, &[Ev::Bind(w, 3, 0xB, 2, 0), Ev::Counter(6, 2, 0)]);
        let d = lines_for(&mut st, w, "g", 3, &[Ev::Bind(r, 6, 0xA, 2, 0), Ev::Bind(r, 6, 0xA, 2, 0)]);
        assert_eq!(d.len(), 1, "one line a batch and base: {d:?}");
        assert!(d[0].contains("closed by counter 0x5") && d[0].contains("highest counter before it 0x6") && d[0].contains("behind by 1"), "{d:?}");
    }
}
