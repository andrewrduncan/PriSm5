//! Diagnosis (`DS_TABLE_CENSUS=1`): what the big texture tables of `tablelearn` hold. Once a flip
//! each table is read through: how many of its places name a texture, how many changed since the
//! flip before, how much guest memory they span and how much of it has an image already; and, for
//! each entry learned from a miss, how many flips before its place had been written.

use super::desc::Tsharp;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TABLE_CENSUS").is_ok_and(|v| v == "1"))
}

/// What names one texture: base, width, height, layers, format.
type Name = (u64, u32, u32, u32, u16);

#[derive(Default)]
struct Seen {
    /// The table's first place known, its places' words as read last, and the flip each changed at.
    base: u64,
    words: Vec<[u32; 8]>,
    since: Vec<u64>,
    full_at: u64,
}

#[derive(Default)]
struct Census {
    /// Tables by end, stride and where in a stride their places begin.
    tables: HashMap<(u64, u32, u64), Seen>,
    made: HashSet<(u64, u32, u32)>,
    /// Misses by the flips since their place was written: none, 1, up to 5, 30, 300, more; place unknown.
    lead: [u64; 7],
}

static CENSUS: parking_lot::Mutex<Option<Census>> = parking_lot::Mutex::new(None);
static FLIP: AtomicU64 = AtomicU64::new(0);

/// A table a program reads: its first place, the bytes from there to its end, and its stride.
pub fn table(base: u64, room: u64, stride: u32) {
    if stride < 32 {
        return;
    }
    let mut g = CENSUS.lock();
    let e = g.get_or_insert_with(Census::default).tables.entry((base + room, stride, base % stride as u64)).or_default();
    if e.base == 0 || base < e.base {
        *e = Seen { base, ..Default::default() };
    }
}

/// An image was made.
pub fn made(k: &super::images::ImageKey) {
    CENSUS.lock().get_or_insert_with(Census::default).made.insert((k.base, k.width, k.height));
}

/// A miss at guest address `at` was noted.
pub fn miss(at: u64) {
    let now = super::FRAMES.load(Ordering::Relaxed);
    let mut g = CENSUS.lock();
    let Some(c) = g.as_mut() else { return };
    let since = c.tables.iter().find_map(|(&(end, stride, _), t)| {
        let d = at.checked_sub(t.base).filter(|d| at < end && d % stride as u64 == 0)?;
        t.since.get((d / stride as u64) as usize).copied()
    });
    let k = match since.map(|s| now.saturating_sub(s)) {
        Some(0) => 0,
        Some(1) => 1,
        Some(2..=5) => 2,
        Some(6..=30) => 3,
        Some(31..=300) => 4,
        Some(_) => 5,
        None => 6,
    };
    c.lead[k] += 1;
}

fn names(w: &[u32; 8]) -> Option<(Name, u64)> {
    if w[3] >> 28 < 8 {
        return None;
    }
    let t = Tsharp::decode(w);
    if t.base == 0 || super::images::vk_format(t.format).is_none() {
        return None;
    }
    let size = super::images::guest_size(&t)?;
    super::cp::guest_readable(t.base, size).then_some(((t.base, t.width, t.height, t.depth as u32, t.format), size))
}

/// Reads the tables through, once a flip.
pub fn flip() {
    let now = super::FRAMES.load(Ordering::Relaxed);
    if FLIP.swap(now, Ordering::Relaxed) == now {
        return;
    }
    let mut g = CENSUS.lock();
    let Some(c) = g.as_mut() else { return };
    let (made, lead) = (&c.made, c.lead);
    for (&(end, stride, _), t) in &mut c.tables {
        let n = (end.saturating_sub(t.base + 32) / stride as u64 + 1).min(1 << 19) as usize;
        let first = t.words.is_empty();
        if first {
            t.words = vec![[0; 8]; n];
            t.since = vec![0; n];
        }
        let t0 = std::time::Instant::now();
        let (mut changed, mut news, mut page, mut ok) = (0u32, HashMap::new(), u64::MAX, false);
        for k in 0..n {
            let at = t.base + k as u64 * stride as u64;
            if at >> 12 != page || (at + 31) >> 12 != page {
                ok = super::cp::guest_readable(at, 32);
                page = at >> 12;
            }
            if !ok {
                continue;
            }
            let w: [u32; 8] = std::array::from_fn(|j| unsafe { std::ptr::read_volatile(::platform::guestspace::host(at + 4 * j as u64) as *const u32) });
            if w != t.words[k] {
                t.words[k] = w;
                t.since[k] = if first { 0 } else { now };
                changed += 1;
                if let Some((name, size)) = names(&w) {
                    news.insert(name, size);
                }
            }
        }
        let sum = |m: &HashMap<Name, u64>| {
            let has = |k: &Name| made.contains(&(k.0, k.1, k.2));
            let (all, had) = m.iter().fold((0, (0, 0)), |(a, h), (k, s)| (a + s, if has(k) { (h.0 + 1, h.1 + s) } else { h }));
            format!("{} textures ({:.1} MiB), of them with an image {} ({:.1} MiB)", m.len(), all as f64 / 1048576.0, had.0, had.1 as f64 / 1048576.0)
        };
        if changed > 0 && !first {
            crate::info!("table census: flip {now} table {:#x}+{n}x{stride}: {changed} places changed, they name {}", t.base, sum(&news));
        }
        if first || now >= t.full_at + 120 {
            t.full_at = now;
            let (mut all, mut valid) = (HashMap::new(), 0);
            for (name, size) in t.words.iter().filter_map(names) {
                valid += 1;
                all.insert(name, size);
            }
            crate::info!("table census: flip {now} table {:#x}+{n}x{stride} WHOLE: {valid} places name {}; misses by flips since their place was written [0, 1, 2-5, 6-30, 31-300, more, unknown] {lead:?}; {:.1} ms", t.base, sum(&all), t0.elapsed().as_secs_f64() * 1e3);
        }
    }
}
