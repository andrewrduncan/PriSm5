//! Diagnosis (`DS_HISTORY=<hex image base>:<limit>`): the last frames kept in memory, each with the
//! values of the GPU-written images at its flip (`Images::probe_used`), the images' write order and
//! the first use of every pixel and compute program with the small buffers it reads, written to
//! `history-<flip>.txt` in the run directory once that image's first value passes the limit. For a
//! fault that shows a frame or more after the pass that made it. Off: one load per draw and dispatch.

use super::shaders::Resolved;
use std::collections::{HashSet, VecDeque};

/// Frames kept, files written at most, bytes kept of each buffer.
const KEEP: usize = 12;
const FILES: u32 = 6;
const BYTES: u64 = 512;

#[derive(Default)]
struct Frame {
    seen: HashSet<(char, u64)>,
    uses: Vec<Use>,
}

struct Use {
    stage: char,
    shader: u64,
    seq: u64,
    images: Vec<(usize, u64, u32, u32, u32)>,
    buffers: Vec<(usize, u64, u64, Vec<u8>)>,
}

#[derive(Default)]
struct State {
    now: Frame,
    past: VecDeque<String>,
    files: u32,
    /// Flips until the next file may be written.
    rest: u32,
}

static STATE: std::sync::LazyLock<parking_lot::Mutex<State>> = std::sync::LazyLock::new(Default::default);

fn setting() -> Option<(u64, f64)> {
    static S: std::sync::OnceLock<Option<(u64, f64)>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let v = std::env::var("DS_HISTORY").ok()?;
        let (base, limit) = v.split_once(':')?;
        Some((u64::from_str_radix(base.trim_start_matches("0x"), 16).ok()?, limit.parse().ok()?))
    })
}

pub fn on() -> bool {
    setting().is_some()
}

/// A draw's pixel program ('p') or a dispatch ('c') as it is recorded: its first use in this frame.
pub fn note(stage: char, shader: u64, seq: u64, resources: &[Resolved]) {
    if !STATE.lock().now.seen.insert((stage, shader)) {
        return;
    }
    let mut u = Use { stage, shader, seq, images: Vec::new(), buffers: Vec::new() };
    for (i, r) in resources.iter().enumerate() {
        let (base, len) = match r {
            Resolved::Image(t) => {
                u.images.push((i, t.base, t.width, t.height, t.format));
                continue;
            }
            Resolved::Buffer(v) => (v.base, v.stride.max(1) as u64 * v.num_records as u64),
            Resolved::Global(a, n) => (*a, n.unwrap_or(BYTES)),
            _ => continue,
        };
        let n = len.min(BYTES) & !3;
        if n != 0 && super::cp::guest_readable(base, n) {
            u.buffers.push((i, base, len, unsafe { std::slice::from_raw_parts(base as *const u8, n as usize) }.to_vec()));
        }
    }
    STATE.lock().now.uses.push(u);
}

/// At each flip: the frame closed with the images' values, and the file when it is time.
pub fn flip(flip: u64) {
    let Some((base, limit)) = setting() else { return };
    if !super::present::ready() || !super::exec::enabled() {
        return;
    }
    let (images, order) = super::images::with(|im| (im.probe_used(0.5, 0.4), im.write_order(base)));
    let head = format!("{base:#x} ");
    let value = images.iter().filter(|l| l.trim_start().starts_with(&head)).filter_map(|l| l.rsplit_once(": ")?.1.split_whitespace().next()?.parse::<f64>().ok()).fold(0.0, f64::max);
    let mut g = STATE.lock();
    let f = std::mem::take(&mut g.now);
    let mut text = format!("== flip {flip}: {base:#x} reads {value}\norder: {order}\nimages:\n");
    for l in &images {
        text += &format!("  {l}\n");
    }
    text += "programs:\n";
    for u in &f.uses {
        text += &format!("  {} {:#x} batch {}", u.stage, u.shader, u.seq);
        for (i, b, w, h, f) in &u.images {
            text += &format!(" r{i}={b:#x}/{w}x{h}/{f}");
        }
        text.push('\n');
        for (i, b, len, bytes) in &u.buffers {
            let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            text += &format!("    b{i} {b:#x} {len}: {v:?}\n");
        }
    }
    g.past.push_back(text);
    if g.past.len() > KEEP {
        g.past.pop_front();
    }
    g.rest = g.rest.saturating_sub(1);
    if value > limit && g.rest == 0 && g.files < FILES {
        g.files += 1;
        g.rest = 120;
        let all: String = g.past.iter().map(String::as_str).collect();
        drop(g);
        if let Some(dir) = crate::run_dir() {
            let r = std::fs::write(dir.join(format!("history-{flip}.txt")), all);
            crate::warn!("history: {base:#x} reads {value} at flip {flip}, over {limit}: the last frames written ({r:?})");
        }
    }
}
