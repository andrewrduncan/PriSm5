//! `DS_RUN_CENSUS=1` (diagnosis, off by default): how much of a frame's graphics command stream
//! repeats the frame before, in runs of consecutive draws. It is a count to take before building
//! anything that would reuse recorded groups of draws across frames.
//!
//! Every top-level command buffer the main graphics command processor finishes is read again once
//! it has run, by then with any patches the title made before the CP reached them. Calls into
//! further buffers are followed; NOPs and markers are left out. The packets between one draw or
//! dispatch and the next, that command included, make one item. An item is hashed four ways:
//! - its **structure**: opcodes, register banks and offsets, and the lengths;
//! - the **shader register values** (user data: pointers and per-object constants);
//! - the **other register values** (context and uconfig);
//! - the **addresses** in its packets (index buffers, indirect arguments, register loads, called
//!   buffers, memory commands).
//!
//! At each flip the frame's items are compared with the frame before's:
//! - **runs**: aligned windows of 1, 8, 32 and 128 items, and whole top-level buffers, found
//!   anywhere in the frame before, by everything; by everything except the addresses; and by
//!   structure alone;
//! - **what differs**: for each item whose structure appears in the frame before (paired in
//!   order of appearance), whether its shader values, its other register values or its
//!   addresses differ.
//!
//! The census does not look at the memory a draw reads. `DS_ITEM_CENSUS=1` in the same launch
//! gives that per draw: whether the words its preparation read, and its resources, are the
//! frame before's.
//!
//! Every 300 flips a line of totals since the last one is logged, so a run's segments (standing,
//! in flight) read apart by their times.

use guest_gpu::ir::{self, Control, Op, State};
use guest_gpu::registers::Bank;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RUN_CENSUS").ok().as_deref() == Some("1"))
}

/// One item: the packets up to and including a draw or dispatch, hashed by part.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Item {
    structure: u64,
    shader: u64,
    other: u64,
    address: u64,
    /// The top-level buffer it came from, by its order in the frame.
    buffer: u32,
}

/// The comparison levels: everything, everything but the addresses, the structure.
const LEVELS: usize = 3;
/// The window lengths compared.
const RUNS: [usize; 4] = [1, 8, 32, 128];

impl Item {
    fn key(&self, level: usize) -> u64 {
        let mix = |a: u64, b: u64| (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).rotate_left(23).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        match level {
            0 => mix(mix(mix(self.structure, self.shader), self.other), self.address),
            1 => mix(mix(self.structure, self.shader), self.other),
            _ => self.structure,
        }
    }
}

/// A 64-bit FNV-1a hash, fed word by word.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
}

/// The item being built while a buffer is read.
struct Builder {
    structure: Fnv,
    shader: Fnv,
    other: Fnv,
    address: Fnv,
    /// Whether anything was added since the last item.
    open: bool,
}

impl Builder {
    fn new() -> Self {
        Builder { structure: Fnv::new(), shader: Fnv::new(), other: Fnv::new(), address: Fnv::new(), open: false }
    }
    fn take(&mut self, buffer: u32) -> Item {
        let item = Item { structure: self.structure.0, shader: self.shader.0, other: self.other.0, address: self.address.0, buffer };
        *self = Builder::new();
        item
    }
}

/// Totals since the last report.
#[derive(Default)]
struct Totals {
    frames: u64,
    items: u64,
    /// [run length][level]: items in aligned windows found in the frame before.
    runs: [[u64; LEVELS]; RUNS.len()],
    /// Items in whole top-level buffers found in the frame before, by level.
    buffers: [u64; LEVELS],
    /// Items whose structure was paired with one of the frame before's: of them, those whose
    /// shader values, other register values and addresses differ, and those equal in all.
    paired: u64,
    differ: [u64; 3],
    same: u64,
    /// Top-level buffers read, and those that could not be (outside guest memory).
    read: u64,
    unreadable: u64,
}

#[derive(Default)]
struct Census {
    cur: Vec<Item>,
    prev: Vec<Item>,
    buffers: u32,
    flips: u64,
    totals: Totals,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// The main graphics command processor finished the top-level buffer of `words` dwords at
/// `address` (`Cp::run`, depth 1).
pub fn buffer(address: u64, words: u32) {
    let read = |a: u64| -> Option<u32> { crate::mem::guest_readable(a, 4).then(|| unsafe { std::ptr::read_volatile(a as *const u32) }) };
    let mut g = CENSUS.lock();
    let c = g.get_or_insert_with(Census::default);
    let index = c.buffers;
    c.buffers += 1;
    let mut items = Vec::new();
    if walk(address, words, &read, index, &mut items) {
        c.totals.read += 1;
    } else {
        c.totals.unreadable += 1;
    }
    c.cur.extend(items);
}

/// Reads the buffer's packets into items (calls followed, 8 deep); false if a part of it could
/// not be read.
fn walk(address: u64, words: u32, read: &dyn Fn(u64) -> Option<u32>, buffer: u32, items: &mut Vec<Item>) -> bool {
    let mut b = Builder::new();
    let ok = walk_into(address, words, read, buffer, items, &mut b, 0);
    // (Packets after the last draw: an item of their own.)
    if b.open {
        items.push(b.take(buffer));
    }
    ok
}

fn walk_into(address: u64, words: u32, read: &dyn Fn(u64) -> Option<u32>, buffer: u32, items: &mut Vec<Item>, b: &mut Builder, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    let (mut cur, mut end) = (address, address + 4 * words as u64);
    while cur < end {
        let Some(h) = read(cur) else { return false };
        // (Type-2 filler and type-0 packets: one word.)
        if h >> 30 != 3 {
            cur += 4;
            continue;
        }
        let n = ((h >> 16) & 0x3FFF) as u64 + 1;
        if (0..n).any(|i| read(cur + 4 * (1 + i)).is_none()) {
            return false;
        }
        let p = |i: u64| read(cur + 4 * (1 + i)).unwrap_or(0);
        let node = ir::decode(cur, h, n, &p);
        let next = cur + 4 * (1 + n);
        match node.op {
            Op::Nop | Op::Marker(_) => {}
            Op::Control(Control::Buffer { address: a, words: w, chain }) => {
                b.address.add(a);
                if chain {
                    // (A chain replaces the rest of this buffer.)
                    cur = a;
                    end = a + 4 * w as u64;
                    continue;
                }
                if !walk_into(a, w, read, buffer, items, b, depth + 1) {
                    return false;
                }
            }
            op => {
                b.open = true;
                b.structure.add(h as u64 & !1);
                add_op(&node, op, &p, b);
                if matches!(op, Op::Draw(_) | Op::Dispatch(_)) {
                    items.push(b.take(buffer));
                }
            }
        }
        cur = next;
    }
    true
}

/// Adds a packet's words to the item: register values by bank, addresses apart, the rest to the
/// structure.
fn add_op(node: &ir::Node, op: Op, p: &dyn Fn(u64) -> u32, b: &mut Builder) {
    let payload = node.payload();
    match op {
        Op::State(State::Set { bank, first, values }) => {
            b.structure.add((bank as u64) << 32 | first as u64);
            let into = if bank == Bank::Shader { &mut b.shader } else { &mut b.other };
            for i in 0..values.count {
                into.add(p(values.word(i)) as u64);
            }
        }
        Op::State(State::Load { address, pairs, .. }) => {
            b.structure.add(pairs as u64);
            b.address.add(address);
        }
        Op::State(State::IndexBase(a) | State::DrawIndirectBase(a) | State::DispatchIndirectBase(a)) => b.address.add(a),
        // (Memory commands, releases, waits and the rest: the addresses are a packet's
        // 64-bit fields, which this census does not tell from data; all their words go to the
        // addresses, so a rotating label changes only them.)
        Op::Memory(_) | Op::Release(_) | Op::Wait(_) => {
            for i in 0..payload {
                b.address.add(p(i) as u64);
            }
        }
        _ => {
            for i in 0..payload {
                b.structure.add(p(i) as u64);
            }
        }
    }
}

/// The graphics queue's flip: this frame's items against the frame before's.
pub fn flip() {
    let mut g = CENSUS.lock();
    let c = g.get_or_insert_with(Census::default);
    let cur = std::mem::take(&mut c.cur);
    let prev = std::mem::replace(&mut c.prev, Vec::new());
    c.buffers = 0;
    c.flips += 1;
    if !prev.is_empty() && !cur.is_empty() {
        compare(&prev, &cur, &mut c.totals);
    }
    c.prev = cur;
    if c.flips % 300 == 0 {
        let line = report(&c.totals);
        c.totals = Totals::default();
        drop(g);
        crate::info!("{line}");
    }
}

/// Polynomial hash of each window of `len` consecutive keys (all start positions).
fn windows(keys: &[u64], len: usize) -> Vec<u64> {
    if keys.len() < len {
        return Vec::new();
    }
    const B: u64 = 0x100_0000_01b3;
    let top = (1..len).fold(1u64, |a, _| a.wrapping_mul(B));
    let mut h = keys[..len].iter().fold(0u64, |a, &k| a.wrapping_mul(B).wrapping_add(k));
    let mut out = Vec::with_capacity(keys.len() - len + 1);
    out.push(h);
    for i in len..keys.len() {
        h = h.wrapping_sub(keys[i - len].wrapping_mul(top)).wrapping_mul(B).wrapping_add(keys[i]);
        out.push(h);
    }
    out
}

fn compare(prev: &[Item], cur: &[Item], t: &mut Totals) {
    t.frames += 1;
    t.items += cur.len() as u64;
    for level in 0..LEVELS {
        let (pk, ck): (Vec<u64>, Vec<u64>) = (prev.iter().map(|i| i.key(level)).collect(), cur.iter().map(|i| i.key(level)).collect());
        for (r, &len) in RUNS.iter().enumerate() {
            let seen: HashSet<u64> = windows(&pk, len).into_iter().collect();
            let mine = windows(&ck, len);
            // (Aligned windows: each item counted once.)
            t.runs[r][level] += (0..cur.len() / len).filter(|&w| seen.contains(&mine[w * len])).count() as u64 * len as u64;
        }
        // Whole top-level buffers: the keys of their items in order.
        let by_buffer = |items: &[Item], keys: &[u64]| -> HashMap<u32, (u64, u64)> {
            let mut m: HashMap<u32, (u64, u64)> = HashMap::new();
            for (it, &k) in items.iter().zip(keys) {
                let e = m.entry(it.buffer).or_insert((0, 0));
                e.0 = e.0.wrapping_mul(0x100_0000_01b3).wrapping_add(k);
                e.1 += 1;
            }
            m
        };
        let seen: HashSet<u64> = by_buffer(prev, &pk).into_values().map(|v| v.0).collect();
        t.buffers[level] += by_buffer(cur, &ck).into_values().filter(|v| seen.contains(&v.0)).map(|v| v.1).sum::<u64>();
    }
    // What differs: items paired by structure, the k-th of a structure with the frame before's k-th.
    let mut before: HashMap<u64, Vec<&Item>> = HashMap::new();
    for i in prev {
        before.entry(i.structure).or_default().push(i);
    }
    let mut taken: HashMap<u64, usize> = HashMap::new();
    for i in cur {
        let k = taken.entry(i.structure).or_insert(0);
        let Some(p) = before.get(&i.structure).and_then(|v| v.get(*k)) else { continue };
        *k += 1;
        t.paired += 1;
        let d = [p.shader != i.shader, p.other != i.other, p.address != i.address];
        for (n, &x) in d.iter().enumerate() {
            t.differ[n] += x as u64;
        }
        t.same += (!d.iter().any(|&x| x)) as u64;
    }
}

fn report(t: &Totals) -> String {
    let pct = |a: u64| if t.items == 0 { 0.0 } else { 100.0 * a as f64 / t.items as f64 };
    let level = |l: usize| {
        let runs: Vec<String> = RUNS.iter().enumerate().map(|(r, len)| format!("{len}: {:.1}%", pct(t.runs[r][l]))).collect();
        format!("{}, whole buffers {:.1}%", runs.join(", "), pct(t.buffers[l]))
    };
    let of = |a: u64| if t.paired == 0 { 0.0 } else { 100.0 * a as f64 / t.paired as f64 };
    format!(
        "run census: {} frames, {:.0} items (draws and dispatches) a frame; found in the frame before in aligned runs of items: by everything {}; without the addresses {}; by structure {}. Paired by structure {:.1}% of items: of them shader values differ {:.1}%, other register values {:.1}%, addresses {:.1}%, all equal {:.1}%; buffers read {}, unreadable {}",
        t.frames,
        if t.frames == 0 { 0.0 } else { t.items as f64 / t.frames as f64 },
        level(0),
        level(1),
        level(2),
        pct(t.paired),
        of(t.differ[0]),
        of(t.differ[1]),
        of(t.differ[2]),
        of(t.same),
        t.read,
        t.unreadable
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(structure: u64, shader: u64, address: u64, buffer: u32) -> Item {
        Item { structure, shader, other: 0, address, buffer }
    }

    #[test]
    fn windows_roll_to_the_same_hash_as_computed_afresh() {
        let keys: Vec<u64> = (0..40u64).map(|i| i.wrapping_mul(0x1234_5678_9abc)).collect();
        let w = windows(&keys, 8);
        assert_eq!(w.len(), 33);
        for s in [0, 7, 32] {
            assert_eq!(w[s], windows(&keys[s..s + 8], 8)[0]);
        }
        assert!(windows(&keys[..3], 8).is_empty());
    }

    #[test]
    fn a_frame_that_repeats_but_for_rotated_addresses_and_one_constant() {
        let prev: Vec<Item> = (0..16).map(|i| item(i, 100 + i, 1000 + i, (i / 8) as u32)).collect();
        // Addresses all moved; item 3's shader value changed.
        let cur: Vec<Item> = (0..16).map(|i| item(i, if i == 3 { 7 } else { 100 + i }, 2000 + i, (i / 8) as u32)).collect();
        let mut t = Totals::default();
        compare(&prev, &cur, &mut t);
        assert_eq!(t.items, 16);
        assert_eq!(t.runs[0], [0, 15, 16], "single items: none by everything, 15 without addresses, 16 by structure");
        assert_eq!(t.runs[1], [0, 8, 16], "runs of 8: the second half repeats without addresses");
        assert_eq!(t.buffers, [0, 8, 16]);
        assert_eq!((t.paired, t.differ, t.same), (16, [1, 0, 16], 0));
    }

    #[test]
    fn a_buffer_reads_into_items_ended_by_draws_and_follows_calls() {
        // SET_SH_REG (opcode 0x76) of one value, DRAW_INDEX_AUTO (0x2D), INDIRECT_BUFFER (0x3F)
        // to a buffer with one more draw, then a NOP (0x10) that is left out.
        let hdr = |op: u32, n: u32| 3 << 30 | (n - 1) << 16 | op << 8;
        let mut called = vec![hdr(0x2D, 2), 3, 2];
        let a_called = called.as_mut_ptr() as u64;
        let mut main = vec![hdr(0x76, 2), 0x4C, 0xAB, hdr(0x2D, 2), 3, 2, hdr(0x3F, 3), a_called as u32, (a_called >> 32) as u32, 3, hdr(0x10, 1), 0];
        let a_main = main.as_mut_ptr() as u64;
        let read = |a: u64| -> Option<u32> {
            for (base, v) in [(a_main, &main), (a_called, &called)] {
                if a >= base && a < base + 4 * v.len() as u64 {
                    return Some(v[((a - base) / 4) as usize]);
                }
            }
            None
        };
        let mut items = Vec::new();
        assert!(walk(a_main, main.len() as u32, &read, 0, &mut items));
        assert_eq!(items.len(), 2, "a draw with its register, then the called buffer's draw");
        assert_ne!(items[0].shader, Builder::new().shader.0);
        assert_eq!(items[1].shader, Builder::new().shader.0);
        // An address outside both: not readable.
        let mut more = Vec::new();
        assert!(!walk(8, 4, &read, 0, &mut more));
    }
}
