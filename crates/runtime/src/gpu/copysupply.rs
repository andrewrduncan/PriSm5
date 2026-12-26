//! One supply of video memory for batch-start copies (`tune copy_blocks`): pieces of `PIECE` bytes of
//! which a batch takes blocks as its copies need them (`Exec::pre_block`), given back once its batch
//! is done on the GPU (`retire`, its timeline value; or at once when it is discarded unsubmitted).
//! (Until the evo pair of 2026-12-25 they went back only when the slot was used again: ~95 slots
//! kept finished batches' blocks, the supply was full at its cap and 622,599 copies were refused.) In place of a segment per batch slot, each grown to
//! the largest batch it held: NBA's 91 slots held 1,312 MiB so on the PC (2026-12-25), the batches
//! using under 128 KiB nearly all. A copy finds room or is not made (the batch reads in place, as
//! with a full segment): never a wait or an allocation while recording. Pieces are made at a batch's
//! submission when the room runs low (`top_up`), up to `tune copy_blocks_mib`.

use super::hal;
use super::stagesupply::Room;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const PIECE: u64 = 32 << 20;
/// A piece more is made ahead once less than this is left (half a piece: NBA's boot took the
/// last quarter faster than one submission could add a piece, 1,825 copies refused in 15 s).
const AHEAD: u64 = PIECE / 2;

/// Whether `left` free bytes in all pieces want a piece more made ahead.
fn wants_piece(left: u64) -> bool {
    left < AHEAD
}
/// Ranges begin at multiples of this (more than any copy's alignment).
const STEP: u64 = 64 << 10;
/// What a batch takes at the least: most batches' copies fit (`Exec::pre_block`).
pub(super) const BLOCK: u64 = 256 << 10;

struct Piece {
    buf: hal::Buffer,
    mem: hal::Memory,
    room: Room,
}

static PIECES: Mutex<Vec<Piece>> = Mutex::new(Vec::new());
/// Blocks of submitted batches: (on the compute timeline, the batch's value there, the block); given
/// back once the timeline has reached it (`reclaim`). Lock order: `PIECES`, then this.
static RETIRED: Mutex<Vec<(bool, u64, Range)>> = Mutex::new(Vec::new());
/// More room is wanted (set by a take, cleared by `top_up`).
static LOW: AtomicBool = AtomicBool::new(true);
/// [pieces, bytes in use, the most in use, blocks taken, copies refused for want of room, pieces
/// the driver refused, the most in use since the last status].
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// A range of a piece a batch holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Range {
    pub piece: usize,
    pub at: u64,
    pub size: u64,
}

/// On (`tune copy_blocks`).
pub(super) fn on() -> bool {
    super::tune::copy_blocks()
}

fn most_pieces() -> u64 {
    super::tune::copy_blocks_mib().div_ceil(PIECE >> 20).max(1)
}

/// At a batch's submission (no recording waits on it): a piece more when the room ran low.
pub(super) fn top_up() {
    if !on() || !LOW.swap(false, Relaxed) {
        return;
    }
    // (Room back from batches done first: a piece only if that leaves it low.)
    {
        let mut g = PIECES.lock();
        reclaim(&mut g, timeline_done);
        if !wants_piece(g.iter().map(|p| p.room.free()).sum::<u64>()) || COUNTS[0].load(Relaxed) >= most_pieces() {
            return;
        }
    }
    match hal::device_buffer(PIECE, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST | hal::BufUsage::INDEX | super::replay_hash::src_usage()) {
        Ok((buf, mem)) => {
            let mut g = PIECES.lock();
            g.push(Piece { buf, mem, room: Room::stepped(PIECE, STEP) });
            COUNTS[0].store(g.len() as u64, Relaxed);
            super::exec::slot_mem_note(PIECE as i64);
        }
        Err(_) => {
            COUNTS[5].fetch_add(1, Relaxed);
        }
    }
}

/// A submitted batch's blocks (`ranges`, emptied): given back once its timeline value `seq` (on the
/// compute timeline: `compute`) is reached.
pub(super) fn retire(compute: bool, seq: u64, ranges: &mut Vec<Range>) {
    if ranges.is_empty() {
        return;
    }
    RETIRED.lock().extend(ranges.drain(..).map(|r| (compute, seq, r)));
}

/// Gives back the retired blocks whose batches are done (`done`: whether a timeline has reached a
/// value); how many.
fn reclaim(g: &mut [Piece], done: impl Fn(bool, u64) -> bool) -> usize {
    let mut r = RETIRED.lock();
    let before = r.len();
    r.retain(|&(c, seq, x)| {
        if done(c, seq) {
            g[x.piece].room.give(x.at, x.size);
            COUNTS[1].fetch_sub(x.size, Relaxed);
            false
        } else {
            true
        }
    });
    before - r.len()
}

/// Whether the batches' (`compute`: the compute queue's) timeline has reached `seq`.
fn timeline_done(compute: bool, seq: u64) -> bool {
    let tl = hal::timelines();
    let line = if compute { tl.compute.unwrap_or(tl.batches) } else { tl.batches };
    hal::timeline_value(line) >= seq
}

/// `size` bytes for a batch's copies: the piece's buffer and the range; None: no room now (the copy
/// is not made; a piece more is wanted).
pub(super) fn take(size: u64) -> Option<(hal::Buffer, Range)> {
    let mut g = PIECES.lock();
    let mut got = g.iter_mut().enumerate().find_map(|(i, p)| p.room.take(size).map(|r| (i, r)));
    // (No room: the blocks of batches done since go back first; the timelines are read only then.)
    if got.is_none() && reclaim(&mut g, timeline_done) > 0 {
        got = g.iter_mut().enumerate().find_map(|(i, p)| p.room.take(size).map(|r| (i, r)));
    }
    // (Under half a piece left after it: the next submission makes one.)
    let left: u64 = g.iter().map(|p| p.room.free()).sum();
    if wants_piece(left) {
        LOW.store(true, Relaxed);
    }
    let Some((i, (at, n))) = got else {
        COUNTS[4].fetch_add(1, Relaxed);
        LOW.store(true, Relaxed);
        return None;
    };
    let used = COUNTS[1].fetch_add(n, Relaxed) + n;
    COUNTS[2].fetch_max(used, Relaxed);
    COUNTS[6].fetch_max(used, Relaxed);
    COUNTS[3].fetch_add(1, Relaxed);
    Some((g[i].buf, Range { piece: i, at, size: n }))
}

/// The GPU is done with `r` (its batch's fence passed, or the batch was never submitted).
pub(super) fn give(r: Range) {
    let mut g = PIECES.lock();
    g[r.piece].room.give(r.at, r.size);
    COUNTS[1].fetch_sub(r.size, Relaxed);
}

/// Status line part (on).
pub(super) fn status() -> String {
    if !on() && COUNTS[0].load(Relaxed) == 0 {
        return String::new();
    }
    let c = |i: usize| COUNTS[i].load(Relaxed);
    format!(
        "\n      batch-start copies from one supply (`tune copy_blocks` {}, at most {} MiB): {} pieces of {} MiB, {} KiB in use, {} KiB at most, {} KiB since the last status; {} blocks taken, {} copies not made for want of room, {} pieces refused by the driver",
        super::tune::copy_blocks() as u8, super::tune::copy_blocks_mib(), c(0), PIECE >> 20, c(1) >> 10, c(2) >> 10, COUNTS[6].swap(c(1), Relaxed) >> 10, c(3), c(4), c(5)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_stepped_and_come_back_whole() {
        let mut r = Room::stepped(PIECE, STEP);
        let a = r.take(BLOCK).unwrap();
        let b = r.take(1).unwrap();
        let c = r.take(BLOCK + 1).unwrap();
        // (A small copy takes one step; a block more than its size takes the next step up.)
        assert_eq!((a, b, c), ((0, BLOCK), (BLOCK, STEP), (BLOCK + STEP, BLOCK + STEP)));
        assert!([a.0, b.0, c.0].iter().all(|x| x % STEP == 0));
        r.give(b.0, b.1);
        r.give(a.0, a.1);
        r.give(c.0, c.1);
        assert_eq!(r.free(), PIECE);
        assert_eq!(r.take(PIECE), Some((0, PIECE)));
        assert_eq!(r.take(1), None);
    }
    #[test]
    fn a_retired_block_comes_back_once_its_batch_is_done_not_before() {
        let mut g = vec![Piece { buf: hal::Buffer::default(), mem: hal::Memory::default(), room: Room::stepped(PIECE, STEP) }];
        let (at, n) = g[0].room.take(BLOCK).unwrap();
        COUNTS[1].fetch_add(n, Relaxed);
        let mut v = vec![Range { piece: 0, at, size: n }];
        // (A test timeline value no real batch reaches, so the other tests' blocks stay out of it.)
        const SEQ: u64 = u64::MAX - 7;
        retire(true, SEQ, &mut v);
        assert!(v.is_empty());
        let mine = |c: bool, s: u64| c && s == SEQ;
        assert_eq!(reclaim(&mut g, |c, s| mine(c, s) && false), 0);
        assert_eq!(g[0].room.free(), PIECE - n);
        assert_eq!(reclaim(&mut g, |c, s| mine(c, s)), 1);
        assert_eq!(g[0].room.free(), PIECE);
    }

    #[test]
    fn a_piece_is_made_ahead_at_half_a_piece_left() {
        assert!(wants_piece(0) && wants_piece(PIECE / 2 - STEP));
        assert!(!wants_piece(PIECE / 2) && !wants_piece(PIECE));
    }

    #[test]
    fn a_copy_without_room_is_refused_at_once_and_asks_for_a_piece() {
        // (No piece made: the supply is empty in tests unless a batch made one.)
        if PIECES.lock().is_empty() {
            LOW.store(false, Relaxed);
            let refused = COUNTS[4].load(Relaxed);
            assert!(take(BLOCK).is_none());
            assert_eq!(COUNTS[4].load(Relaxed), refused + 1);
            assert!(LOW.load(Relaxed));
        }
    }
}
