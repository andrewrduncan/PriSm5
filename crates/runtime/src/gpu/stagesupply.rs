//! One supply of upload staging, taken whole at the start (`tune staging_mib`): mapped pieces of
//! `PIECE` bytes of which each upload takes a range, given back once the GPU is done with it. An
//! upload that finds no room waits for the oldest uploads to end (`images::staging_take`) instead of
//! asking the driver for memory in the middle of a frame, which took up to 169 ms for 8 MiB with
//! system memory fragmented.

use super::hal;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) const PIECE: u64 = 64 << 20;
/// Ranges begin at multiples of this: of every texel block's bytes (12 and 16 among them).
const STEP: u64 = 48 << 10;

/// A piece's free ranges, by start: none touches the next; ranges begin at multiples of the step.
/// (Also the batch-start copies' supply's, `copysupply`.)
pub(super) struct Room(Vec<(u64, u64)>, u64);

impl Room {
    pub(super) fn new(size: u64) -> Room {
        Room::stepped(size, STEP)
    }

    pub(super) fn stepped(size: u64, step: u64) -> Room {
        Room(vec![(0, size / step * step)], step)
    }

    /// The first free range that holds `size` bytes: where, and the bytes taken.
    pub(super) fn take(&mut self, size: u64) -> Option<(u64, u64)> {
        let size = size.max(1).next_multiple_of(self.1);
        let i = self.0.iter().position(|r| r.1 >= size)?;
        let (at, left) = self.0[i];
        if left == size {
            self.0.remove(i);
        } else {
            self.0[i] = (at + size, left - size);
        }
        Some((at, size))
    }

    pub(super) fn give(&mut self, at: u64, size: u64) {
        let i = self.0.partition_point(|r| r.0 < at);
        self.0.insert(i, (at, size));
        if self.0.get(i + 1).is_some_and(|n| n.0 == at + size) {
            self.0[i].1 += self.0.remove(i + 1).1;
        }
        if i > 0 && self.0[i - 1].0 + self.0[i - 1].1 == at {
            self.0[i - 1].1 += self.0.remove(i).1;
        }
    }

    /// Free bytes.
    pub(super) fn free(&self) -> u64 {
        self.0.iter().map(|r| r.1).sum()
    }
}

struct Piece {
    buf: hal::Buffer,
    mem: hal::Memory,
    ptr: usize,
    room: Room,
}

static PIECES: Mutex<Vec<Piece>> = Mutex::new(Vec::new());
/// [pieces, bytes in use, the most in use, ranges taken, uploads that waited for room, ns waited in
/// all, the longest wait, waits given up, the most in use since the last status, waits under the
/// image cache's lock, the longest of them].
static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// Ranges taken by size (up to 64 KiB, 256 KiB, 1, 2, 4, 8 MiB, more): how many, bytes.
static BY_SIZE: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];

/// A range of a piece in use.
#[derive(Clone, Copy)]
pub(super) struct Range {
    pub piece: usize,
    pub at: u64,
    pub size: u64,
}

pub(super) fn wanted() -> u64 {
    super::tune::staging_mib().div_ceil(PIECE >> 20)
}

pub(super) fn short() -> bool {
    COUNTS[0].load(Relaxed) < wanted()
}

pub(super) fn any() -> bool {
    COUNTS[0].load(Relaxed) != 0
}

/// One piece more; false: the driver gave none.
#[cfg_attr(not(gpu_vulkan), allow(dead_code))]
pub(super) fn add() -> bool {
    let Ok((buf, mem, ptr)) = hal::host_buffer(PIECE, hal::BufUsage::TRANSFER_SRC) else { return false };
    let mut g = PIECES.lock();
    g.push(Piece { buf, mem, ptr: ptr as usize, room: Room::new(PIECE) });
    COUNTS[0].store(g.len() as u64, Relaxed);
    true
}

/// Room for `size` bytes: the piece's buffer and memory, where they are mapped, the range.
pub(super) fn take(size: u64) -> Option<(hal::Buffer, hal::Memory, *mut u8, Range)> {
    let mut g = PIECES.lock();
    let (i, (at, got)) = g.iter_mut().enumerate().find_map(|(i, p)| p.room.take(size).map(|r| (i, r)))?;
    let p = &g[i];
    let used = COUNTS[1].fetch_add(got, Relaxed) + got;
    COUNTS[2].fetch_max(used, Relaxed);
    COUNTS[8].fetch_max(used, Relaxed);
    COUNTS[3].fetch_add(1, Relaxed);
    let class = [64, 256, 1024, 2048, 4096, 8192].iter().position(|&k| size <= k << 10).unwrap_or(6);
    BY_SIZE[class][0].fetch_add(1, Relaxed);
    BY_SIZE[class][1].fetch_add(size, Relaxed);
    Some((p.buf, p.mem, ::platform::guestspace::host(((p.ptr + at as usize)) as u64) as *mut u8, Range { piece: i, at, size: got }))
}

/// The GPU is done with `r`.
pub(super) fn give(r: Range) {
    let mut g = PIECES.lock();
    g[r.piece].room.give(r.at, r.size);
    COUNTS[1].fetch_sub(r.size, Relaxed);
}

/// An upload waited `ns` for room, in vain or not; `locked`: under the image cache's lock.
pub(super) fn note_wait(ns: u64, got: bool, locked: bool) {
    if locked {
        COUNTS[9].fetch_add(1, Relaxed);
        COUNTS[10].fetch_max(ns, Relaxed);
    }
    COUNTS[4].fetch_add(1, Relaxed);
    COUNTS[5].fetch_add(ns, Relaxed);
    COUNTS[6].fetch_max(ns, Relaxed);
    COUNTS[7].fetch_add(!got as u64, Relaxed);
}

/// Status line part.
pub(super) fn status() -> String {
    if !any() {
        return String::new();
    }
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let by: Vec<String> = BY_SIZE.iter().map(|b| format!("{} ({} MiB)", b[0].load(Relaxed), b[1].load(Relaxed) >> 20)).collect();
    format!(
        "\n      upload staging (`tune staging_mib` {}): {} pieces of {} MiB, {} MiB in use, {} at most, {} since the last status; {} ranges taken, by size up to 64 KiB, 256 KiB, 1, 2, 4, 8 MiB, more: {}; {} waited for room, {:.1} ms in all, the longest {:.1} ms, {} in vain, {} under the images' lock, the longest {:.1} ms",
        super::tune::staging_mib(), c(0), PIECE >> 20, c(1) >> 20, c(2) >> 20, COUNTS[8].swap(c(1), Relaxed) >> 20, c(3), by.join(", "), c(4), c(5) as f64 / 1e6, c(6) as f64 / 1e6, c(7), c(9), c(10) as f64 / 1e6
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_come_back_in_any_order_as_one() {
        let mut r = Room::new(10 * STEP);
        let a = r.take(1).unwrap();
        let b = r.take(STEP + 1).unwrap();
        let c = r.take(3 * STEP).unwrap();
        assert_eq!((a, b, c), ((0, STEP), (STEP, 2 * STEP), (3 * STEP, 3 * STEP)));
        assert_eq!(r.take(5 * STEP), None);
        r.give(b.0, b.1);
        assert_eq!(r.0, vec![(STEP, 2 * STEP), (6 * STEP, 4 * STEP)]);
        // (The first that fits, not the largest.)
        assert_eq!(r.take(2 * STEP), Some((STEP, 2 * STEP)));
        r.give(STEP, 2 * STEP);
        r.give(a.0, a.1);
        r.give(c.0, c.1);
        assert_eq!(r.0, vec![(0, 10 * STEP)]);
        assert_eq!(r.take(10 * STEP), Some((0, 10 * STEP)));
        assert!(r.0.is_empty());
    }
}
