//! Runs of draws that share one cache acquire and one drain (REUSE-MAP: Vulkan's draw-run rule,
//! exec.rs / draw.rs; R2 09:13). Every native GFX12 draw ends in a colour/depth flush, an
//! end-of-pipe label and a wait on it: a full drain, ~5,600 a level flip. Inside a run the drain
//! and the next draw's acquire are left out: the hardware keeps raster order for the same
//! targets, and nothing between the draws reads what an earlier one wrote.
//!
//! A run ends (the drain stays) at:
//! - anything between two draws in the list: a barrier, a dispatch, a CP write, a label, a wait
//!   (Vulkan: a title sync or a dispatch before);
//! - other targets or another area (Vulkan: targets or area change);
//! - a draw whose reads or writes are unknown (R2: unknown is never 'no hazard');
//! - a draw that reads, or whose indirect arguments lie in, what the run wrote, its targets
//!   included (Vulkan: write then read, feedback, indirect arguments written since the barrier);
//! - a draw that writes what the run read or wrote through memory (no order between two draws'
//!   stores).
//!
//! `DS_NATIVE_DRAW_RUNS=1` turns runs on; off, every draw keeps its drain as before.

/// What the planner needs of a draw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawRunFacts {
    /// The registers naming the bound targets (bases, views, formats) and the area (scissors).
    pub key: Vec<u32>,
    /// Guest ranges the attachments write: planes and their metadata.
    pub targets: Vec<(u64, u64)>,
    /// The draw's reads and memory writes (`Access`), None when not known.
    pub reads: Option<Vec<(u64, u64)>>,
    pub writes: Option<Vec<(u64, u64)>>,
}

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_DRAW_RUNS").as_deref() == Ok("1"))
}

fn overlaps(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(x, n)| b.iter().any(|&(y, m)| x < y.saturating_add(m) && y < x.saturating_add(n)))
}

/// Whether `next` may join the run whose first draw is `first`, which has written `written`
/// (targets and memory) and read `read` so far.
pub fn run_continues(first: &DrawRunFacts, written: &[(u64, u64)], read: &[(u64, u64)], next: &DrawRunFacts) -> bool {
    let (Some(reads), Some(writes)) = (&next.reads, &next.writes) else { return false };
    next.key == first.key
        && !overlaps(reads, written)
        && !overlaps(writes, written)
        && !overlaps(writes, read)
}

/// For each entry, whether it keeps its acquire and its drain: `facts[i]` is Some for a draw
/// that may be in a run, None for anything else (which ends a run).
pub fn plan(facts: &[Option<&DrawRunFacts>]) -> Vec<(bool, bool)> {
    let mut keep = vec![(true, true); facts.len()];
    let mut run: Option<(&DrawRunFacts, Vec<(u64, u64)>, Vec<(u64, u64)>)> = None;
    for (i, f) in facts.iter().enumerate() {
        let Some(f) = f.filter(|f| f.reads.is_some() && f.writes.is_some()) else {
            run = None;
            continue;
        };
        match &mut run {
            Some((first, written, read)) if run_continues(first, written, read, f) => {
                keep[i - 1].1 = false;
                keep[i].0 = false;
            }
            _ => run = Some((f, Vec::new(), Vec::new())),
        }
        let (_, written, read) = run.as_mut().expect("a run is open");
        written.extend(f.targets.iter().copied().chain(f.writes.iter().flatten().copied()));
        read.extend(f.reads.iter().flatten().copied());
    }
    keep
}

/// A draw's words as a run member: without its acquire when not the run's first, without its
/// drain when not its last.
pub fn emit(words: &[u32], acquire: (usize, usize), tail: usize, (keep_acquire, keep_tail): (bool, bool), out: &mut Vec<u32>) {
    let end = if keep_tail { words.len() } else { tail };
    if keep_acquire {
        out.extend_from_slice(&words[..end]);
    } else {
        out.extend_from_slice(&words[..acquire.0]);
        out.extend_from_slice(&words[acquire.1..end]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(key: u32, targets: &[(u64, u64)], reads: Option<&[(u64, u64)]>, writes: Option<&[(u64, u64)]>) -> DrawRunFacts {
        DrawRunFacts { key: vec![key], targets: targets.to_vec(), reads: reads.map(<[_]>::to_vec), writes: writes.map(<[_]>::to_vec) }
    }

    const T: (u64, u64) = (0x1000_0000, 0x10_0000);

    /// R2 09:13: two independent draws are one run; a second draw sampling the target the first
    /// wrote is two.
    #[test]
    fn independent_draws_share_a_drain_and_a_sampled_target_ends_the_run() {
        let a = draw(1, &[T], Some(&[(0x2000_0000, 0x1000)]), Some(&[]));
        let b = draw(1, &[T], Some(&[(0x3000_0000, 0x1000)]), Some(&[]));
        assert_eq!(plan(&[Some(&a), Some(&b)]), [(true, false), (false, true)]);
        let samples = draw(1, &[T], Some(&[(T.0 + 0x100, 4)]), Some(&[]));
        assert_eq!(plan(&[Some(&a), Some(&samples)]), [(true, true), (true, true)]);
    }

    #[test]
    fn unknown_access_other_targets_or_anything_between_end_the_run() {
        let a = draw(1, &[T], Some(&[]), Some(&[]));
        let unknown = draw(1, &[T], None, Some(&[]));
        assert_eq!(plan(&[Some(&a), Some(&unknown), Some(&a)]), [(true, true); 3]);
        let other = draw(2, &[T], Some(&[]), Some(&[]));
        assert_eq!(plan(&[Some(&a), Some(&other)]), [(true, true); 2]);
        assert_eq!(plan(&[Some(&a), None, Some(&a)]), [(true, true); 3]);
        // Three in a row: the middle one drops both.
        assert_eq!(plan(&[Some(&a), Some(&a), Some(&a)]), [(true, false), (false, false), (false, true)]);
    }

    #[test]
    fn stores_between_draws_end_the_run() {
        let store = draw(1, &[T], Some(&[]), Some(&[(0x4000_0000, 64)]));
        let reads_it = draw(1, &[T], Some(&[(0x4000_0000, 4)]), Some(&[]));
        let writes_read = draw(1, &[T], Some(&[(0x5000_0000, 4)]), Some(&[]));
        let overwrites = draw(1, &[T], Some(&[]), Some(&[(0x5000_0000, 4)]));
        assert_eq!(plan(&[Some(&store), Some(&reads_it)]), [(true, true); 2]);
        assert_eq!(plan(&[Some(&store), Some(&store)]), [(true, true); 2]);
        assert_eq!(plan(&[Some(&writes_read), Some(&overwrites)]), [(true, true); 2]);
    }

    #[test]
    fn a_member_loses_exactly_its_acquire_and_drain() {
        let words: Vec<u32> = (0..10).collect();
        let mut out = Vec::new();
        emit(&words, (2, 4), 7, (true, true), &mut out);
        assert_eq!(out, words);
        out.clear();
        emit(&words, (2, 4), 7, (false, false), &mut out);
        assert_eq!(out, [0, 1, 4, 5, 6]);
        out.clear();
        emit(&words, (2, 4), 7, (true, false), &mut out);
        assert_eq!(out, [0, 1, 2, 3, 4, 5, 6]);
    }
}
