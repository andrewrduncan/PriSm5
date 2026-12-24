//! Diagnosis (`DS_HISTORY=<hex image base>:<limit>`): the last frames kept in memory, each with the
//! values of the GPU-written images at its flip (`Images::probe_used`), the images' write order and
//! the first use of every pixel and compute program with the small buffers it reads, written to
//! `history-<flip>.txt` in the run directory once that image's first value passes the limit. For a
//! Beside that whole copies of the float colour images of the last frames, in video memory
//! (`Images::keep_floats`): with the file, each one's largest value per channel and where, its
//! texels over 1,000, infinite and NaN, and the raw images that have any. The control command
//! `history` writes them at the next flip. For a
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

/// Frames of whole images kept and the video memory of each.
const COPIES: usize = 8;
const COPY_BYTES: u64 = 300 << 20;
const RAW_FILES: usize = 24;

type Kept = (super::images::ImageKey, u64, u64, u64);

static WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `history` (control): written at the next flip, whatever the value.
pub fn ask() {
    WANTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Default)]
struct State {
    /// The buffers of whole images, made at the first flip, and what each holds: the flip, the images.
    copies: Vec<(super::hal::Buffer, u64, Vec<Kept>, usize)>,
    no_copies: bool,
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
                u.images.push((i, t.base, t.width, t.height, t.format as u32));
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
    keep(flip);
    let wanted = WANTED.swap(false, std::sync::atomic::Ordering::Relaxed);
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
    if (wanted || value > limit && g.rest == 0) && g.files < FILES {
        g.files += 1;
        g.rest = 120;
        let all: String = g.past.iter().map(String::as_str).collect();
        drop(g);
        if let Some(dir) = crate::run_dir() {
            let floats = scan(&dir);
            let r = std::fs::write(dir.join(format!("history-{flip}.txt")), format!("{floats}\n{all}"));
            crate::warn!("history: {base:#x} reads {value} at flip {flip}, over {limit}: the last frames written ({r:?})");
        }
    }
}

/// Copies this flip's float images into the oldest buffer.
fn keep(flip: u64) {
    let mut g = STATE.lock();
    if g.no_copies {
        return;
    }
    if g.copies.len() < COPIES {
        match super::hal::device_buffer(COPY_BYTES, super::hal::BufUsage::TRANSFER_DST | super::hal::BufUsage::TRANSFER_SRC) {
            Ok((b, _)) => g.copies.push((b, 0, Vec::new(), 0)),
            Err(e) => {
                crate::warn!("history: {} frames of images kept, no memory for more: {e}", g.copies.len());
                g.no_copies = g.copies.is_empty();
            }
        }
    }
    let Some(i) = (0..g.copies.len()).min_by_key(|&i| g.copies[i].1) else { return };
    let buf = g.copies[i].0;
    drop(g);
    let (kept, left) = super::images::with(|im| im.keep_floats(buf, COPY_BYTES));
    let mut g = STATE.lock();
    let c = &mut g.copies[i];
    (c.1, c.2, c.3) = (flip, kept, left);
}

fn float11(v: u32, mantissa: u32) -> f32 {
    let (e, m) = ((v >> mantissa) & 31, (v & ((1 << mantissa) - 1)) as f32 / (1u32 << mantissa) as f32);
    match e {
        0 => m * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m) * 2f32.powi(e as i32 - 15),
    }
}

/// The kept images' extremes, oldest frame first, each frame in the order the images were written;
/// those with texels over 1,000 written raw beside it (as in memory, no header).
fn scan(dir: &std::path::Path) -> String {
    let mut frames: Vec<(super::hal::Buffer, u64, Vec<Kept>, usize)> = STATE.lock().copies.clone();
    frames.sort_by_key(|f| f.1);
    let mut text = String::from("== whole float images: largest per channel (x, y), texels over 1000 / infinite / NaN\n");
    let mut raw = 0;
    for (buf, flip, mut kept, left) in frames {
        kept.sort_by_key(|k| k.2);
        text += &format!("flip {flip}: {} images, {left} without room\n", kept.len());
        for (k, writer, write, at) in kept {
            let r11 = k.format == super::hal::Format::B10G11R11_UFLOAT_PACK32;
            let bytes = if r11 { 4 } else { 8 };
            let size = bytes as u64 * k.width as u64 * k.height as u64;
            let Some(data) = super::images::with(|im| im.read_kept(buf, at, size)) else { continue };
            let mut top = [(0f32, 0usize); 3];
            let (mut over, mut inf, mut nan) = ([0u64; 3], [0u64; 3], [0u64; 3]);
            for (i, t) in data.chunks_exact(bytes).enumerate() {
                let c = if r11 {
                    let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    [float11(v & 0x7FF, 6), float11(v >> 11 & 0x7FF, 6), float11(v >> 22, 5)]
                } else {
                    [0, 2, 4].map(|o| super::images::half_to_f32(u16::from_le_bytes([t[o], t[o + 1]])))
                };
                for (n, v) in c.into_iter().enumerate() {
                    if v.is_nan() {
                        nan[n] += 1;
                        continue;
                    }
                    inf[n] += v.is_infinite() as u64;
                    over[n] += (v > 1000.0) as u64;
                    if v > top[n].0 {
                        top[n] = (v, i);
                    }
                }
            }
            let w = k.width as usize;
            let top = top.map(|(v, i)| format!("{v:.4} ({}, {})", i % w, i / w)).join("  ");
            text += &format!("  {:#x} {}x{} {:?} writer {writer:#x} write {write}: {top} | over {over:?} inf {inf:?} nan {nan:?}", k.base, k.width, k.height, k.format);
            if over.iter().chain(&nan).any(|&n| n > 0) && raw < RAW_FILES {
                raw += 1;
                let name = format!("history-{flip}-{:x}-{}x{}-{}.raw", k.base, k.width, k.height, if r11 { "r11g11b10" } else { "rgba16f" });
                if std::fs::write(dir.join(&name), &data).is_ok() {
                    text += &format!(" {name}");
                }
            }
            text.push('\n');
        }
    }
    text
}
