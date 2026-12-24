//! Every program that issued a command, for comparing two starts (`DS_PROG_CENSUS=1`; control
//! `progs`, `progs reset`): by code hash, which is the same in every start where addresses are
//! not, with its commands, the flips of its first and last, and in the order of first use. The
//! census by time (`exec::prog_note`) prints only the dearest; what never ran in one start and
//! did in another shows only in whole lists. Commands are counted as the title issues them,
//! whatever becomes of them; an indirect one counts once, whatever its arguments.

use std::collections::HashMap;

/// What a command is: a compute program (direct or indirect), or a vertex and a pixel program.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Key {
    Dispatch(u64),
    Indirect(u64),
    Draw(u64, u64),
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Seen {
    order: usize,
    count: u64,
    first: u64,
    last: u64,
}

#[derive(Default)]
struct List(HashMap<Key, Seen>);

impl List {
    fn note(&mut self, key: Key, flip: u64) {
        let order = self.0.len();
        let s = self.0.entry(key).or_insert(Seen { order, count: 0, first: flip, last: flip });
        s.count += 1;
        s.last = s.last.max(flip);
    }

    /// One line a program, in the order of first use.
    fn lines(&self) -> String {
        let mut v: Vec<(&Key, &Seen)> = self.0.iter().collect();
        v.sort_by_key(|x| x.1.order);
        v.iter()
            .map(|(k, s)| {
                let what = match k {
                    Key::Dispatch(a) => format!("cs {a:016x}"),
                    Key::Indirect(a) => format!("cs {a:016x} indirect"),
                    Key::Draw(a, b) => format!("vs {a:016x} ps {b:016x}"),
                };
                format!("  prog {what} n {} flips {}..{}\n", s.count, s.first, s.last)
            })
            .collect()
    }
}

static LIST: parking_lot::Mutex<Option<List>> = parking_lot::Mutex::new(None);

/// A command of the census's program key (`exec::prog_note`: addresses `a` and `b`, for a dispatch
/// `b` 1 when indirect, else 0).
pub(super) fn note(a: u64, b: u64) {
    // (A program that cannot be read is listed by its address.)
    let hash = |x: u64| if x <= 2 { 0 } else { super::shaders::program_hash(x).unwrap_or(x) };
    let key = match b {
        0 => Key::Dispatch(hash(a)),
        1 => Key::Indirect(hash(a)),
        _ => Key::Draw(hash(a), hash(b)),
    };
    let flip = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    LIST.lock().get_or_insert_with(List::default).note(key, flip);
}

pub(crate) fn reset() {
    *LIST.lock() = None;
}

/// The whole list ("" with nothing counted).
pub(crate) fn report() -> String {
    LIST.lock().as_ref().map_or(String::new(), |l| format!("{} programs\n{}", l.0.len(), l.lines()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_program_is_listed_in_the_order_of_first_use() {
        let mut l = List::default();
        l.note(Key::Draw(7, 8), 10);
        l.note(Key::Dispatch(5), 11);
        l.note(Key::Indirect(5), 11);
        for f in 12..100 {
            l.note(Key::Dispatch(5), f);
        }
        let s = l.lines();
        let got: Vec<&str> = s.lines().map(str::trim).collect();
        assert_eq!(got, [
            "prog vs 0000000000000007 ps 0000000000000008 n 1 flips 10..10",
            "prog cs 0000000000000005 n 89 flips 11..99",
            "prog cs 0000000000000005 indirect n 1 flips 11..11",
        ]);
    }
}
