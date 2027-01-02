//! The REWINDs ahead in a command buffer that the title has already marked valid (`tune
//! rewind_marks`).
//!
//! A title streams its commands behind the command processor and sets a REWIND's valid bit once what
//! follows is there. What its CPU wrote before that must be seen by the work behind the REWIND: a
//! synchronization epoch ends there (`precache::end_scope`), and every page not armed is asked for
//! CPU writes again. But a bit seen set before an epoch began was set after writes that epoch's
//! checks see already. So where an epoch ends at a REWIND, the marks standing ahead are read first,
//! and those REWINDs end none when they are reached. (GTA VI passes 169 of them a frame, its lists
//! some 70 ms ahead: 96 % of all epochs.)

use guest_gpu::opcodes::op;
use guest_gpu::pm4::{Framing, Header};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Packets looked at in one look at most: by the queue's own recorder, and by a worker, whose part
/// of a run is short.
const QUEUE: usize = 1 << 14;
const WORKER: usize = 1 << 10;
/// REWINDs kept.
const KEPT: usize = 4096;
/// Buffers inside buffers followed (the command processor's own limit is 8).
const DEPTH: usize = 8;

/// REWINDs that ended no epoch, those that did, and the packets looked at ahead.
pub static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Packets by which a queue reads what the title's CPU may set after writing data.
#[derive(Clone, Copy)]
pub enum Read {
    Rewind,
    Conditional,
    Branch,
}

/// Whether a REWIND's mark was ever seen ahead.
static SEEN: AtomicBool = AtomicBool::new(false);

/// Whether a REWIND may pass without ending an epoch: from the first mark seen ahead on. Until then
/// each ends its own, as ever, and no other packet has to stand in for one. (Galactic Racer passes
/// two branches a frame and not one REWIND.)
pub fn in_use() -> bool {
    SEEN.load(Ordering::Relaxed)
}

/// Those passed, by kind, on the graphics queue and on compute queues. (The last two end an epoch
/// each while `in_use`, once their word is read: `Cp::end_scope_after_read`.)
static READS: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];

pub fn note_read(what: Read, compute: bool) {
    READS[what as usize][compute as usize].fetch_add(1, Ordering::Relaxed);
}

/// The marks seen ahead, in the order of the walk.
pub struct Marks {
    ahead: VecDeque<u64>,
    /// Packets one look goes over at most.
    most: usize,
}

impl Default for Marks {
    fn default() -> Self {
        Self { ahead: VecDeque::new(), most: QUEUE }
    }
}

impl Marks {
    pub fn of_a_worker() -> Self {
        Self { most: WORKER, ..Self::default() }
    }

    /// The REWIND at `at` is passed: whether its mark was seen before the epoch now began. Those
    /// before it were not come by (skipped words). One answers once: the title may write its place
    /// again after that.
    pub fn pass(&mut self, at: u64) -> bool {
        let known = self.ahead.iter().position(|&a| a == at);
        match known {
            Some(k) => drop(self.ahead.drain(..=k)),
            None => self.ahead.clear(),
        }
        COUNTS[known.is_none() as usize].fetch_add(1, Ordering::Relaxed);
        known.is_some()
    }

    pub fn clear(&mut self) {
        self.ahead.clear();
    }

    /// Reads the marks from `at` on in a buffer that ends at `end`. The caller begins an epoch after
    /// this: every mark read is older. `word`: guest memory, None where it cannot be read.
    pub fn look(&mut self, at: u64, end: u64, word: impl Fn(u64) -> Option<u32>) {
        self.ahead.clear();
        let mut back: Vec<(u64, u64)> = Vec::new();
        let (mut at, mut end) = (at, end);
        let mut packets = 0;
        while packets < self.most && self.ahead.len() < KEPT {
            if at >= end {
                let Some(b) = back.pop() else { break };
                (at, end) = b;
                continue;
            }
            packets += 1;
            let Some(header) = word(at).map(Header::new) else { break };
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    at += 4;
                    continue;
                }
                Framing::Registers { payload } => {
                    at += 4 * (payload + 1);
                    continue;
                }
                Framing::Bad => break,
            };
            let next = at + 4 * (n + 1);
            match header.opcode() {
                // (What follows one not marked is not there yet.)
                op::REWIND => match word(at + 4) {
                    Some(w) if w & 1 << 31 != 0 => self.ahead.push_back(at),
                    _ => break,
                },
                // (A branch on memory: which way is not known here.)
                op::INDIRECT_BUFFER if n >= 13 => break,
                op::INDIRECT_BUFFER => {
                    let (Some(lo), Some(hi), Some(control)) = (word(at + 4), word(at + 8), word(at + 12)) else { break };
                    if control & 1 << 20 == 0 {
                        if back.len() >= DEPTH {
                            break;
                        }
                        back.push((next, end));
                    }
                    at = (lo as u64 | (hi as u64) << 32) & !3;
                    end = at + 4 * (control as u64 & 0xf_ffff);
                    continue;
                }
                _ => {}
            }
            at = next;
        }
        COUNTS[2].fetch_add(packets as u64, Ordering::Relaxed);
        if !self.ahead.is_empty() && !in_use() {
            SEEN.store(true, Ordering::Relaxed);
        }
        // (The marks are read before the epoch's number moves and any page is asked for writes.)
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

/// One status line (empty before any such packet).
pub fn line() -> String {
    let c: [u64; 3] = std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed));
    let [rewind, conditional, branch] = std::array::from_fn(|k| READS[k].each_ref().map(|n| n.load(Ordering::Relaxed)));
    if [rewind, conditional, branch] == [[0; 2]; 3] {
        return String::new();
    }
    format!(
        "\n    REWINDs marked valid before the epoch they are passed in began (`tune rewind_marks`): {}, others, each ending one: {}; packets looked at ahead {}; passed on the graphics queue and on compute queues: REWIND {} {}, COND_EXEC {} {}, branches {} {}",
        c[0], c[1], c[2], rewind[0], rewind[1], conditional[0], conditional[1], branch[0], branch[1]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u64 = 0x1000;
    const B: u64 = 0x8000;

    fn packet(op: u32, words: &[u32]) -> Vec<u32> {
        [&[0xc000_0000 | (words.len() as u32 - 1) << 16 | op << 8][..], words].concat()
    }
    fn rewind(valid: bool) -> Vec<u32> {
        packet(op::REWIND, &[(valid as u32) << 31])
    }
    /// The marks seen from the start of the first of `buffers`.
    fn seen(buffers: &[(u64, Vec<u32>)]) -> Marks {
        let mut m = Marks::default();
        let word = |at: u64| buffers.iter().find_map(|(b, w)| w.get(at.checked_sub(*b)? as usize / 4).copied());
        m.look(buffers[0].0, buffers[0].0 + 4 * buffers[0].1.len() as u64, word);
        m
    }

    #[test]
    fn marks_are_seen_up_to_the_first_not_set() {
        let nop = packet(op::NOP, &[1 << 31, 0]);
        // (A filler word between two.)
        let b = [rewind(true), nop.clone(), vec![0x8000_0000], rewind(true), nop, rewind(false), rewind(true)].concat();
        assert_eq!(seen(&[(A, b)]).ahead, [A, A + 24]);
    }

    #[test]
    fn a_chained_buffer_replaces_the_rest_and_a_called_one_returns() {
        let to = |chain: u32| packet(op::INDIRECT_BUFFER, &[B as u32, 0, chain << 20 | 2]);
        let buffers = |chain| [(A, [to(chain), rewind(true)].concat()), (B, rewind(true))];
        assert_eq!(seen(&buffers(0)).ahead, [B, A + 16]);
        assert_eq!(seen(&buffers(1)).ahead, [B]);
        // A branch ends the look, and so does a buffer that cannot be read.
        assert!(seen(&[(A, [packet(op::INDIRECT_BUFFER, &[0; 13]), rewind(true)].concat())]).ahead.is_empty());
        assert!(seen(&buffers(0)[..1]).ahead.is_empty());
        // From the first mark seen on, other packets that read end epochs too.
        assert!(in_use());
    }

    fn known<const N: usize>(at: [u64; N]) -> Marks {
        Marks { ahead: VecDeque::from(at), ..Marks::default() }
    }

    #[test]
    fn the_packets_that_read_are_told_by_kind_and_queue() {
        note_read(Read::Branch, true);
        note_read(Read::Conditional, false);
        assert!(READS[2][1].load(Ordering::Relaxed) >= 1 && READS[1][0].load(Ordering::Relaxed) >= 1);
        assert!(line().contains("on compute queues"));
    }

    #[test]
    fn a_mark_answers_once_and_in_order() {
        let mut m = known([1, 2, 3, 4]);
        assert!(m.pass(2), "the first was skipped");
        assert!(!m.pass(1), "gone by: its place may have been written again");
        assert!(!m.pass(3), "nothing is kept over one not known");
        let mut m = known([1, 2]);
        assert!(m.pass(1) && !m.pass(1));
    }
}
