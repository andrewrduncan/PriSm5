//! Work of the title that is left out: a draw or dispatch whose pipeline, resources or memory
//! failed. Nothing makes it up later. A pass that runs once at a level's load, and is lost, leaves
//! its output empty for the whole session, so each is an error line that says
//! which program, queue and packet, once per program and queue. `status_line` counts them all.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

/// Dispatches and draws lost, all of them.
static LOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What was lost.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Work {
    Dispatch,
    Draw,
}

/// The programs a queue has lost work of.
#[derive(Default)]
pub struct Lost(HashSet<(Work, [u64; 2])>);

impl Lost {
    /// The error line for work lost at `packet`, the first time for these programs (a compute
    /// program and 0, or a draw's geometry and pixel programs).
    pub fn note(&mut self, work: Work, programs: [u64; 2], packet: u64, why: &str) -> Option<String> {
        LOST[work as usize].fetch_add(1, Ordering::Relaxed);
        if !self.0.insert((work, programs)) {
            return None;
        }
        let what = match work {
            Work::Dispatch => format!("a dispatch of cs {:#x}", programs[0]),
            Work::Draw => format!("a draw of gs {:#x} ps {:#x}", programs[0], programs[1]),
        };
        Some(format!("{what} (packet {packet:#x}) is lost, its output stays as it was: {why}"))
    }
}

/// Status line: work lost since the start. (Dispatches of per-frame effects left out on purpose
/// while their program compiles are counted by `exec::async_line`, not here.)
pub fn status_line() -> String {
    let [d, w] = [0, 1].map(|k| LOST[k].load(Ordering::Relaxed));
    let [again, in_vain] = super::unread::again();
    format!("    work of the title lost (each program's first is an error line): {d} dispatches, {w} draws; {again} preparations run again after a wait for a pointer still to be written ({in_vain} commands lost all the same)\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lost_work_names_program_and_packet_once() {
        let before = LOST[0].load(Ordering::Relaxed);
        let mut l = Lost::default();
        let m = l.note(Work::Dispatch, [0x308959800, 0], 0x4000, "it is being compiled now").unwrap();
        for part in ["0x308959800", "0x4000", "it is being compiled now", "dispatch"] {
            assert!(m.contains(part), "{part} missing in: {m}");
        }
        assert!(l.note(Work::Dispatch, [0x308959800, 0], 0x5000, "again").is_none());
        // Told once, counted each time (other tests may count too).
        assert!(LOST[0].load(Ordering::Relaxed) >= before + 2);
        // Another program, and a draw, are told too.
        assert!(l.note(Work::Dispatch, [0x308959900, 0], 0x5000, "x").is_some());
        let d = l.note(Work::Draw, [0x308959800, 0], 0x6000, "x").unwrap();
        assert!(d.contains("draw") && d.contains("0x6000"), "{d}");
    }
}
