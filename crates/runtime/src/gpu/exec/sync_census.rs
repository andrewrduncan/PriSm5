//! Counter only: original synchronization always executes and supplies its real answer.
//! A repeated read list alone is NOT a negative proof. Only an existing quick-path proof
//! seeds one. Global stamps are deliberately conservative; unrelated writes may invalidate it.
use std::sync::atomic::{AtomicU64, Ordering};

const SLOTS: usize = 64;
const BYTES: usize = 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Snapshot {
    // own writes, global GPU and CP publications, stale homes, map, view, batch, blind work.
    pub stamp: [u64; 8],
    pub guards: u8,
    pub settled: bool,
}
impl Snapshot {
    fn eligible(self) -> bool { self.guards == 0 && self.settled }
    fn stable_with(self, after: Self) -> bool { self.eligible() && after.eligible() && self.stamp == after.stamp }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Path { Quick, CheckedQuick, Full }
struct Entry { reads: Vec<(u64, u64)>, why: usize, stamp: [u64; 8], proof: bool }
pub(super) struct Memo { entries: Vec<Entry>, bytes: usize }
#[derive(Default, Debug)]
struct Note { repeat: bool, rank: usize, invalidated: bool, candidate: bool, stable: bool, seeded: bool, oversized: bool, evicted: usize }
impl Memo {
    pub(super) const fn new() -> Self { Self { entries: Vec::new(), bytes: 0 } }
    fn compare(&mut self, reads: &[(u64, u64)], why: usize, before: Snapshot, after: Snapshot, path: Path, waited: bool) -> Note {
        let mut note = Note::default();
        if reads.is_empty() { return note; }
        note.stable = before.stable_with(after);
        if let Some(i) = self.entries.iter().position(|e| e.why == why && e.reads == reads) {
            note.repeat = true;
            note.rank = self.entries.len() - i;
            let old = self.entries.remove(i);
            self.bytes -= old.reads.len() * std::mem::size_of::<(u64, u64)>();
            note.invalidated = old.stamp != before.stamp;
            note.candidate = old.proof && !note.invalidated && before.eligible();
        }
        let Some(bytes) = reads.len().checked_mul(std::mem::size_of::<(u64, u64)>()).filter(|&n| n <= BYTES) else { note.oversized = true; return note; };
        while self.entries.len() >= SLOTS || self.bytes + bytes > BYTES {
            let old = self.entries.remove(0);
            self.bytes -= old.reads.len() * std::mem::size_of::<(u64, u64)>();
            note.evicted += 1;
        }
        note.seeded = note.stable && path == Path::Quick && !waited;
        // A full false alone could mean forwarded cover, rather than clean original reads.
        // Retain a previous quick proof only across an eligible, stable, agreeing observation.
        let proof = note.seeded || (note.candidate && note.stable && !waited);
        self.entries.push(Entry { reads: reads.to_vec(), why, stamp: after.stamp, proof });
        self.bytes += bytes;
        note
    }

    pub(super) fn observe(&mut self, reads: &[(u64, u64)], why: usize, before: Snapshot, after: Snapshot, path: Path, waited: bool) {
        use Metric::*;
        add(Calls, 1); add(Empty, reads.is_empty() as u64);
        add(Eligible, before.eligible() as u64); add(Unsettled, (!before.settled) as u64);
        for (i, metric) in [HeldDeferred, StoppedBlind, RunWrites, Hooks, LaneOff, C4Unknown].into_iter().enumerate() {
            add(metric, (before.guards & (1 << i) != 0) as u64);
        }
        add(match path { Path::Quick => Quick, Path::CheckedQuick => CheckedQuick, Path::Full => Full }, 1);
        add(Waited, waited as u64);
        let n = self.compare(reads, why, before, after, path, waited);
        add(Repeated, n.repeat as u64); add(Invalidated, n.invalidated as u64);
        add(ChangedDuring, (!reads.is_empty() && !n.stable) as u64);
        add(Candidates, n.candidate as u64); add(StableCandidates, (n.candidate && n.stable) as u64);
        add(Seeds, n.seeded as u64); add(Oversized, n.oversized as u64); add(Evicted, n.evicted as u64);
        if n.repeat {
            add(ComparedRanges, reads.len() as u64);
            for (metric, rank) in [(Repeat4, 4), (Repeat16, 16), (Repeat64, 64)] { add(metric, (n.rank <= rank) as u64); }
        }
        if n.candidate && n.stable {
            add(match path { Path::Quick => CandidateQuick, Path::CheckedQuick => CandidateChecked, Path::Full => CandidateFull }, 1);
            for (metric, rank) in [(Candidate4, 4), (Candidate16, 16), (Candidate64, 64)] { add(metric, (n.rank <= rank) as u64); }
            if waited && add(Differences, 1) < 8 { crate::warn!("sync_census: stable negative candidate disagreed with the actual sync; actual wait/stop retained"); }
        }
    }
}
#[derive(Clone, Copy)]
#[repr(usize)]
enum Metric { Calls, Empty, Eligible, Unsettled, HeldDeferred, StoppedBlind, RunWrites, Hooks, LaneOff, C4Unknown,
    Quick, CheckedQuick, Full, Waited, Repeated, Invalidated, ChangedDuring, Candidates, StableCandidates,
    Seeds, Oversized, Evicted, ComparedRanges, Repeat4, Repeat16, Repeat64, CandidateQuick, CandidateChecked,
    CandidateFull, Candidate4, Candidate16, Candidate64, Differences }
static COUNTS: [AtomicU64; Metric::Differences as usize + 1] = [const { AtomicU64::new(0) }; Metric::Differences as usize + 1];
fn add(m: Metric, n: u64) -> u64 { COUNTS[m as usize].fetch_add(n, Ordering::Relaxed) }
pub(super) fn line() -> String {
    use Metric::*;
    let c = COUNTS.each_ref().map(|v| v.load(Ordering::Relaxed));
    let v = |m: Metric| c[m as usize];
    if v(Calls) == 0 { return String::new(); }
    let nonempty = v(Calls).saturating_sub(v(Empty));
    format!("    sync CENSUS ONLY (tune sync_census): {} calls, {} empty, {} nonempty; paths quick/checked/full {:?}, actual waits/stops {}; {} exact ordered read-set repeats (why included), rank <=4/16/64 {:?}, {} repeat stamp changes; {} eligible before, {} unsettled, guards held-deferred/stopped-blind/run-writes/hooks/lane-off/C4-unknown {:?} (overlap); {} calls not stable-eligible throughout; {} quick seeds; {} negative candidates, {} stable ({:.2}% of nonempty), paths quick/checked/full {:?}, rank <=4/16/64 {:?}, {} stable differences; {} oversized, {} evictions, {} repeated ranges; {SLOTS} entries and {BYTES} range bytes per Exec; ORIGINAL sync ALWAYS executed/returned, no side effects omitted\n",
        v(Calls), v(Empty), nonempty, [v(Quick),v(CheckedQuick),v(Full)], v(Waited), v(Repeated), [v(Repeat4),v(Repeat16),v(Repeat64)], v(Invalidated), v(Eligible), v(Unsettled),
        [v(HeldDeferred),v(StoppedBlind),v(RunWrites),v(Hooks),v(LaneOff),v(C4Unknown)], v(ChangedDuring), v(Seeds), v(Candidates), v(StableCandidates),
        if nonempty == 0 { 0.0 } else { v(StableCandidates) as f64 * 100.0 / nonempty as f64 }, [v(CandidateQuick),v(CandidateChecked),v(CandidateFull)],
        [v(Candidate4),v(Candidate16),v(Candidate64)], v(Differences),v(Oversized),v(Evicted),v(ComparedRanges))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ready() -> Snapshot { Snapshot { stamp: [0;8], guards: 0, settled: true } }
    fn observe(m: &mut Memo, r: &[(u64,u64)], s: Snapshot, path: Path, waited: bool) -> Note { m.compare(r, 1, s, s, path, waited) }
    #[test]
    fn sync_census_requires_a_quick_proof_not_just_full_false() {
        let mut m=Memo::new();let r=[(0x1000,16)];let s=ready();
        assert!(!observe(&mut m,&r,s,Path::Full,false).candidate);
        assert!(!observe(&mut m,&r,s,Path::Full,false).candidate,"forwarded full false is not a clean proof");
        assert!(observe(&mut m,&r,s,Path::Quick,false).seeded);
        let n=observe(&mut m,&r,s,Path::Full,false);assert!(n.candidate&&n.stable);
        assert!(observe(&mut m,&r,s,Path::Full,false).candidate,"stable agreeing check retains earlier quick proof");
        let n=observe(&mut m,&r,s,Path::Full,true);assert!(n.candidate&&n.stable,"actual wait is the disagreement, not hidden");
        assert!(!observe(&mut m,&r,s,Path::Full,false).candidate,"disagreement retires proof");
    }
    #[test]
    fn sync_census_checks_each_stamp_guard_and_publication_boundary() {
        let r=[(4,8)];let s=ready();
        for field in 0..8 {
            let mut m=Memo::new();observe(&mut m,&r,s,Path::Quick,false);
            let mut changed=s;changed.stamp[field]+=2;
            let n=observe(&mut m,&r,changed,Path::Full,false);assert!(n.repeat&&n.invalidated&&!n.candidate);
        }
        for guard in 0..6 {
            let mut m=Memo::new();observe(&mut m,&r,s,Path::Quick,false);
            let mut blocked=s;blocked.guards=1<<guard;
            let n=observe(&mut m,&r,blocked,Path::Quick,false);assert!(!n.candidate&&!n.seeded&&!n.stable);
            assert!(!observe(&mut m,&r,s,Path::Full,false).candidate);
        }
        let mut m=Memo::new();observe(&mut m,&r,s,Path::Quick,false);
        let mut odd=s;odd.settled=false;
        assert!(!observe(&mut m,&r,odd,Path::Quick,false).seeded);
        let mut changed=s;changed.stamp[1]=2;
        let n=m.compare(&r,1,s,changed,Path::Quick,false);assert!(!n.stable&&!n.seeded);
        let n=m.compare(&r,1,odd,s,Path::Quick,false);assert!(!n.seeded,"settled only after is insufficient");
    }
    #[test]
    fn sync_census_does_not_seed_checked_quick_or_reuse_order_prefix_duplicates_and_reason() {
        let mut m=Memo::new();let s=ready();let a=(4,8);let b=(16,4);
        assert!(!observe(&mut m,&[a,b,a],s,Path::CheckedQuick,false).seeded);
        observe(&mut m,&[a,b,a],s,Path::Quick,false);
        for r in [vec![b,a,a],vec![a,b],vec![a,b,a,(0,0)],vec![(4,9),b,a]] {assert!(!observe(&mut m,&r,s,Path::Full,false).repeat);}
        assert!(!m.compare(&[a,b,a],2,s,s,Path::Full,false).repeat);
        assert!(observe(&mut m,&[a,b,a],s,Path::Full,false).candidate);
    }
    #[test]
    fn sync_census_bounds_memory_and_reports_retained_rank() {
        for rank in [1,4,16,64] {
            let mut m=Memo::new();let s=ready();
            for i in 0..64 {observe(&mut m,&[(i,1)],s,Path::Quick,false);}
            let n=observe(&mut m,&[((64-rank) as u64,1)],s,Path::Quick,false);
            assert!(n.candidate);assert_eq!(n.rank,rank);
            assert_eq!(observe(&mut m,&[((64-rank) as u64,1)],s,Path::Quick,false).rank,1);
        }
        let mut m=Memo::new();let s=ready();let n=BYTES/16;
        assert!(observe(&mut m,&vec![(1,1);n+1],s,Path::Quick,false).oversized);
        assert!(m.entries.is_empty());
        assert!(!observe(&mut m,&[],s,Path::Quick,false).seeded);
        for i in 0..4 {observe(&mut m,&vec![(i,1);n/2+1],s,Path::Quick,false);assert!(m.bytes<=BYTES);assert_eq!(m.entries.len(),1);}
        for i in 0..100 {observe(&mut m,&[(i,1)],s,Path::Quick,false);assert!(m.entries.len()<=64);assert!(m.bytes<=BYTES);}
        assert!(!observe(&mut Memo::new(),&[(99,1)],s,Path::Full,false).candidate,"another Exec has no inherited proof");
    }
}
