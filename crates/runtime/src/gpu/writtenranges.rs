//! Which guest ranges the card writes, who writes and reads them, and where they lie
//! (diagnosis, with the card profile only: `DS_PROFILE_GPU=1`). A range the card writes and
//! reads every frame belongs in video memory; bound from system memory each use crosses the
//! bus. The profile names a program's buffers by place and size but no address, so a list one
//! program writes and three others read did not show as one.
//!
//! A row is a union of written bindings that overlap; its readers are the bindings, index
//! buffers and CP reads that overlap it. The times are the programs' own (all of a dispatch or
//! draw, not the part its range costs), so a program with two written ranges counts in both. Within
//! one range a program counts no more often than it was timed, however many bindings it has there.
//!
//! Not in it: images loaded from such a range, and fills and copies done without the program.

use parking_lot::Mutex;
use std::collections::HashMap;

/// How a range was used.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Use {
    /// A buffer binding the program stores to.
    Write,
    /// A buffer binding it only loads from.
    Read,
    /// A draw's index buffer.
    Index,
    /// Indirect arguments the card takes itself.
    Args,
    /// A read by the command processor on the CPU (arguments, counts, labels).
    Cp,
}

/// Different (range, use, program) kept; more are only counted.
const KEPT: usize = 1 << 14;
/// Larger bindings (whole heaps behind a pointer) would join every range into one.
const LARGEST: u64 = 256 << 20;

/// (base, bytes, use, the program's key in the profile; 0: the command processor).
type Key = (u64, u64, Use, u64);

/// A program's timed dispatches or draws and their mean ns (by its key in the profile).
type Time<'a> = &'a dyn Fn(u64) -> Option<(u64, u64)>;

#[derive(Default)]
struct Table {
    /// [uses, of them bound in system memory].
    uses: HashMap<Key, [u64; 2]>,
    /// Uses left out: [a binding over `LARGEST`, a new key past `KEPT`].
    left_out: [u64; 2],
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

impl Table {
    fn note(&mut self, base: u64, bytes: u64, what: Use, program: u64, system: bool) {
        if base == 0 || bytes == 0 {
            return;
        }
        if bytes > LARGEST {
            self.left_out[0] += 1;
            return;
        }
        let key = (base, bytes, what, program);
        if self.uses.len() >= KEPT && !self.uses.contains_key(&key) {
            self.left_out[1] += 1;
            return;
        }
        let c = self.uses.entry(key).or_default();
        c[0] += 1;
        c[1] += system as u64;
    }

    /// The unions of overlapping written bindings, by address. (Neighbours that only touch stay
    /// apart: two lists laid out one behind the other are two.)
    fn written(&self) -> Vec<(u64, u64)> {
        let mut w: Vec<(u64, u64)> = self.uses.keys().filter(|k| k.2 == Use::Write).map(|k| (k.0, k.0 + k.1)).collect();
        w.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (a, e) in w {
            match out.last_mut() {
                Some(l) if a < l.1 => l.1 = l.1.max(e),
                _ => out.push((a, e)),
            }
        }
        out
    }

    /// Per written range its users, by use and program.
    fn rows(&self, time: Time) -> Vec<Row> {
        let ranges = self.written();
        let mut rows: Vec<Row> = ranges.iter().map(|&(a, e)| Row { base: a, bytes: e - a, users: HashMap::new(), ns: 0, system_ns: 0 }).collect();
        for (&(base, bytes, what, program), c) in &self.uses {
            let end = base + bytes;
            // (The ranges are disjoint and sorted: those that end past `base`, up to `end`.)
            let from = ranges.partition_point(|r| r.1 <= base);
            for (row, &(a, e)) in rows[from..].iter_mut().zip(&ranges[from..]).take_while(|(_, r)| r.0 < end) {
                let u = row.users.entry((what, program)).or_default();
                u.uses += c[0];
                u.system += c[1];
                u.bytes += c[0] * (end.min(e) - base.max(a));
            }
        }
        for row in &mut rows {
            // Per program: [uses, of them in system memory] over all its bindings in the range.
            let mut by: HashMap<u64, [u64; 2]> = HashMap::new();
            for (&(_, program), u) in &mut row.users {
                let (n, ns) = time(program).unwrap_or((0, 0));
                u.ns = u.uses.min(n) * ns;
                let c = by.entry(program).or_default();
                c[0] += u.uses;
                c[1] += u.system;
            }
            for (program, c) in by {
                let (n, ns) = time(program).unwrap_or((0, 0));
                row.ns += c[0].min(n) * ns;
                row.system_ns += c[1].min(n) * ns;
            }
        }
        // (Dearest first by the time of uses in system memory; equal ones by address.)
        rows.sort_by(|x, y| y.system_ns.cmp(&x.system_ns).then(y.ns.cmp(&x.ns)).then(x.base.cmp(&y.base)));
        rows
    }
}

#[derive(Default, Debug, PartialEq)]
struct User {
    uses: u64,
    system: u64,
    bytes: u64,
    ns: u64,
}

struct Row {
    base: u64,
    bytes: u64,
    users: HashMap<(Use, u64), User>,
    ns: u64,
    system_ns: u64,
}

/// Notes one use of [base, base+bytes) by `program` (its key in the profile, 0: the command
/// processor); `system`: bound where guest memory lies, not a copy in video memory.
pub(crate) fn note(base: u64, bytes: u64, what: Use, program: u64, system: bool) {
    TABLE.lock().get_or_insert_with(Table::default).note(base, bytes, what, program, system);
}

/// Forgets everything (`profile reset`).
pub(crate) fn reset() {
    *TABLE.lock() = None;
}

/// The profile's lines: the `top` dearest written ranges over `flips` frames. `name`: how the
/// profile writes a program's key.
pub(crate) fn report(flips: u64, top: usize, time: Time, name: &dyn Fn(u64) -> String) -> String {
    let g = TABLE.lock();
    let Some(t) = g.as_ref() else { return String::new() };
    let rows = t.rows(time);
    let f = flips.max(1) as f64;
    let mb = |b: f64| b / (1 << 20) as f64;
    let mut s = format!(
        "    ranges the card writes (per flip; ms are whole dispatches and draws that use them, so one program can count in several): {} ranges, {:.1} MiB; left out: {} uses over 256 MiB, {} past the table\n",
        rows.len(),
        mb(rows.iter().map(|r| r.bytes).sum::<u64>() as f64),
        t.left_out[0],
        t.left_out[1]
    );
    for r in rows.iter().take(top) {
        s.push_str(&format!("      {:#x}+{:#x} ({:.1} MiB): {:.2} ms, {:.2} of it in system memory\n", r.base, r.bytes, mb(r.bytes as f64), r.ns as f64 / 1e6 / f, r.system_ns as f64 / 1e6 / f));
        for (what, word) in [(Use::Write, "written by"), (Use::Read, "read by"), (Use::Index, "indices of"), (Use::Args, "arguments of"), (Use::Cp, "read on the CPU by")] {
            let mut u: Vec<(&(Use, u64), &User)> = r.users.iter().filter(|(k, _)| k.0 == what).collect();
            if u.is_empty() {
                continue;
            }
            u.sort_by(|a, b| b.1.ns.cmp(&a.1.ns).then(b.1.bytes.cmp(&a.1.bytes)).then(a.0 .1.cmp(&b.0 .1)));
            let list: Vec<String> = u
                .iter()
                .take(6)
                .map(|((_, p), x)| {
                    let who = if *p == 0 { "the command processor".into() } else { name(*p) };
                    // (Where indices and arguments are taken from isn't known here; the CP reads guest memory.)
                    let place = if matches!(what, Use::Write | Use::Read) { format!(", {}% system", x.system * 100 / x.uses.max(1)) } else { String::new() };
                    format!("{who} {:.1}x, {:.2} MiB bound, {:.2} ms{place}", x.uses as f64 / f, mb(x.bytes as f64) / f, x.ns as f64 / 1e6 / f)
                })
                .collect();
            s.push_str(&format!("        {word} {}{}\n", list.join("; "), if u.len() > 6 { format!("; and {} more", u.len() - 6) } else { String::new() }));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list one program writes in two overlapping pieces and others read is one row with all
    /// its users; a range nobody writes is none, and neither is a neighbour that only touches.
    #[test]
    fn a_written_range_names_its_writers_and_readers() {
        let mut t = Table::default();
        t.note(0x1000, 0x1000, Use::Write, 7, true);
        t.note(0x1800, 0x1000, Use::Write, 7, true);
        t.note(0x2800, 0x100, Use::Write, 9, false);
        t.note(0x2000, 0x1000, Use::Read, 8, true);
        t.note(0x2000, 0x1000, Use::Read, 8, false);
        t.note(0x1000, 0x40, Use::Index, 9, true);
        t.note(0x1004, 4, Use::Cp, 0, true);
        t.note(0x9000, 0x1000, Use::Read, 8, true);
        assert_eq!(t.written(), [(0x1000, 0x2800), (0x2800, 0x2900)]);
        let rows = t.rows(&|p| [(7, 5, 100), (8, 5, 10), (9, 5, 1)].iter().find(|x| x.0 == p).map(|x| (x.1, x.2)));
        assert_eq!((rows[0].base, rows[0].bytes, rows[0].ns, rows[0].system_ns), (0x1000, 0x1800, 221, 211));
        assert_eq!(rows[0].users[&(Use::Write, 7)], User { uses: 2, system: 2, bytes: 0x2000, ns: 200 });
        // (Only the part inside the range: 0x2000..0x2800 of 0x2000..0x3000, twice.)
        assert_eq!(rows[0].users[&(Use::Read, 8)], User { uses: 2, system: 1, bytes: 0x1000, ns: 20 });
        assert_eq!(rows[0].users[&(Use::Cp, 0)], User { uses: 1, system: 1, bytes: 4, ns: 0 });
        assert_eq!((rows[1].base, rows[1].users[&(Use::Read, 8)].bytes), (0x2800, 0x200));
        assert_eq!(rows.len(), 2);
        // Two bindings of one dispatch are not two dispatches' time.
        let rows = t.rows(&|p| (p == 7).then_some((1, 100)));
        assert_eq!((rows[0].ns, rows[0].system_ns), (100, 100));
    }

    /// Whole heaps and what no longer fits are counted, not joined in or dropped silently.
    #[test]
    fn what_is_left_out_is_counted() {
        let mut t = Table::default();
        t.note(0x1000, LARGEST + 1, Use::Write, 1, true);
        t.note(0, 16, Use::Write, 1, true);
        t.note(0x1000, 0, Use::Write, 1, true);
        for i in 0..KEPT as u64 + 3 {
            t.note(0x1000 + i, 1, Use::Read, 1, true);
        }
        t.note(0x1000, 1, Use::Read, 1, true);
        assert_eq!((t.left_out, t.uses.len()), ([1, 3], KEPT));
        assert_eq!(t.uses[&(0x1000, 1, Use::Read, 1)], [2, 2]);
        assert!(t.written().is_empty());
    }
}
