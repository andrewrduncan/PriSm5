//! Diagnosis (control command `depthlist`): for two frames, which draws use which depth surface,
//! which images written by the GPU each draw reads (`Images::drawlist_read`) and which depth-sized
//! images each dispatch reads and writes, printed two flips later. Off
//! until asked for: one load per draw and dispatch.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// First flip listed (0: none).
static FROM: AtomicU64 = AtomicU64::new(0);
static LINES: parking_lot::Mutex<Vec<Line>> = parking_lot::Mutex::new(Vec::new());

struct Line {
    flip: u64,
    queue: String,
    seq: u64,
    what: String,
    first: u64,
    last: u64,
    n: u32,
}

fn flip_now() -> u64 {
    crate::hle::libs::videoout::QUEUED_FLIP.load(Relaxed) + 1
}

pub fn ask() {
    LINES.lock().clear();
    FROM.store(flip_now() + 1, Relaxed);
}

pub fn on() -> bool {
    let f = FROM.load(Relaxed);
    f != 0 && (f..f + 2).contains(&flip_now())
}

/// One draw or dispatch of `shader`; equal ones in a row on a queue are counted.
pub fn note(queue: &str, seq: u64, shader: u64, what: String) {
    let flip = flip_now();
    let mut g = LINES.lock();
    if let Some(l) = g.iter_mut().rev().find(|l| l.queue == queue).filter(|l| l.flip == flip && l.seq == seq && l.what == what) {
        l.last = shader;
        l.n += 1;
        return;
    }
    if g.len() < 20_000 {
        g.push(Line { flip, queue: queue.into(), seq, what, first: shader, last: shader, n: 1 });
    }
}

/// Prints the list once its frames are over (called at each flip).
pub fn flush() {
    let f = FROM.load(Relaxed);
    if f == 0 || flip_now() < f + 4 {
        return;
    }
    FROM.store(0, Relaxed);
    let lines = std::mem::take(&mut *LINES.lock());
    let text: Vec<String> = lines.iter().map(|l| format!("{} {} batch {} x{} {:#x}..{:#x}: {}", l.flip, l.queue, l.seq, l.n, l.first, l.last, l.what)).collect();
    crate::info!("depth list from flip {f}: {} line(s)\n    {}", text.len(), text.join("\n    "));
}
