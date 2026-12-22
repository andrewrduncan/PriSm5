//! Which consecutive draws may share one pass: one preamble and cache acquire before them, one
//! colour and depth flush and one end-of-pipe label after them, nothing in between.
//!
//! The Vulkan backend's rule (REUSE-MAP S27, S30, S32; `exec/draw.rs`, where a rendering instance
//! is kept over draws of the same targets): inside a pass the hardware keeps blending, depth and
//! stencil in draw order, so only memory one draw makes and a later one uses needs the pass to end.
//! Two things differ here. Ranges come from `Access`, and an unknown one ends the run: unknown is
//! never "no hazard". And a storage write ends the run against any earlier use of its bytes, not
//! only against reads, as nothing orders two draws' shader writes.
//!
//! Pure: the caller emits. It must keep the flushes at a run's end, which also makes the targets
//! readable by the first draw of the next run.

use std::collections::BTreeMap;

use super::Access;

/// Memory ranges [start, end), touching ones merged, so a run of thousands of draws stays cheap.
#[derive(Default, Debug, Clone)]
struct Spans(BTreeMap<u64, u64>);

impl Spans {
    fn add(&mut self, (start, bytes): (u64, u64)) {
        if bytes == 0 {
            return;
        }
        let (mut a, mut b) = (start, start.saturating_add(bytes));
        while let Some((&s, &e)) = self.0.range(..=b).next_back() {
            if e < a {
                break;
            }
            (a, b) = (a.min(s), b.max(e));
            self.0.remove(&s);
        }
        self.0.insert(a, b);
    }

    fn hit(&self, &(start, bytes): &(u64, u64)) -> bool {
        bytes != 0 && self.0.range(..start.saturating_add(bytes)).next_back().is_some_and(|(_, &end)| end > start)
    }

    fn hits(&self, ranges: &[(u64, u64)]) -> bool {
        ranges.iter().any(|r| self.hit(r))
    }
}

/// One bound colour, depth or stencil surface.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Attachment {
    /// The guest range it stands for, also when it is rendered into a shadow or a private
    /// backing: readers name it by its guest address.
    pub guest: (u64, u64),
    /// Where the hardware writes.
    pub va: u64,
    /// Whatever else makes two bindings differ: size, format, layout, mip, slices.
    pub shape: u64,
    /// The draw can write it (a colour mask, depth or stencil write enabled).
    pub written: bool,
}

impl Attachment {
    fn same_binding(&self, other: &Attachment) -> bool {
        (self.guest, self.va, self.shape) == (other.guest, other.va, other.shape)
    }
}

/// A draw as the rule sees it.
pub(super) struct RunDraw<'a> {
    /// By slot, depth last. An empty slot is part of the binding.
    pub targets: &'a [Option<Attachment>],
    /// What its shaders, index fetch and vertex fetch read, and what its shaders write. Not the
    /// attachments, and not the indirect records.
    pub access: &'a Access,
    /// Records and count the CP reads for an indirect draw.
    pub indirect: &'a [(u64, u64)],
    /// The title asked for a sync since the draw before, another kind of work lies between them, or
    /// commands of its own must run first (a clear, an occlusion sample).
    pub barrier_before: bool,
}

/// Why a draw does not join the run before it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum End {
    /// Other targets.
    Targets,
    /// A sync, other work or commands between them.
    Barrier,
    /// It reads a target the pass writes, or writes one the pass has read.
    Feedback,
    /// Its shaders and the run's use the same bytes, and one of them writes.
    Memory,
    /// The run writes its indirect records.
    Indirect,
    /// What it or the run reads or writes is not known.
    Unknown,
}

impl End {
    /// For a counter line.
    pub(super) fn name(self) -> &'static str {
        match self {
            End::Targets => "other targets",
            End::Barrier => "barrier or other work before",
            End::Feedback => "target sampled",
            End::Memory => "shader write used",
            End::Indirect => "indirect records written",
            End::Unknown => "access unknown",
        }
    }
}

/// The draws of one pass so far.
#[derive(Debug, Clone)]
pub(super) struct DrawRun {
    targets: Vec<Option<Attachment>>,
    reads: Spans,
    writes: Spans,
    /// Guest ranges of the attachments a draw of the run wrote.
    drawn: Spans,
    unknown: bool,
    draws: usize,
}

impl DrawRun {
    pub(super) fn start(draw: &RunDraw) -> DrawRun {
        let mut run = DrawRun { targets: draw.targets.to_vec(), reads: Spans::default(), writes: Spans::default(), drawn: Spans::default(), unknown: false, draws: 0 };
        run.add(draw);
        run
    }

    pub(super) fn draws(&self) -> usize {
        self.draws
    }

    /// Adds `draw` when it may go on in this pass. Else why not: the run is then flushed and
    /// labelled, and a new one starts with `draw`.
    pub(super) fn join(&mut self, draw: &RunDraw) -> Result<(), End> {
        self.may_join(draw)?;
        self.add(draw);
        Ok(())
    }

    fn may_join(&self, draw: &RunDraw) -> Result<(), End> {
        if draw.barrier_before {
            return Err(End::Barrier);
        }
        let same = self.targets.len() == draw.targets.len()
            && self.targets.iter().zip(draw.targets).all(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => a.same_binding(b),
                (None, None) => true,
                _ => false,
            });
        if !same {
            return Err(End::Targets);
        }
        let (Some(reads), Some(writes), false) = (&draw.access.reads, &draw.access.writes, self.unknown) else { return Err(End::Unknown) };
        if self.writes.hits(draw.indirect) || self.drawn.hits(draw.indirect) {
            return Err(End::Indirect);
        }
        let mut own = Spans::default();
        for t in draw.targets.iter().flatten().filter(|t| t.written) {
            own.add(t.guest);
            if self.reads.hit(&t.guest) {
                return Err(End::Feedback);
            }
            if self.writes.hit(&t.guest) {
                return Err(End::Memory);
            }
        }
        // (A draw that reads what it writes itself starts a run of its own, as in Vulkan: the
        // draws before it have to be visible to it.)
        if self.drawn.hits(reads) || own.hits(reads) {
            return Err(End::Feedback);
        }
        if self.writes.hits(reads) || self.writes.hits(writes) || self.reads.hits(writes) || self.drawn.hits(writes) {
            return Err(End::Memory);
        }
        Ok(())
    }

    fn add(&mut self, draw: &RunDraw) {
        for t in draw.targets.iter().flatten().filter(|t| t.written) {
            self.drawn.add(t.guest);
        }
        match (&draw.access.reads, &draw.access.writes) {
            (Some(reads), Some(writes)) => {
                reads.iter().chain(draw.indirect).for_each(|&r| self.reads.add(r));
                writes.iter().for_each(|&w| self.writes.add(w));
            }
            _ => self.unknown = true,
        }
        self.draws += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLOUR: (u64, u64) = (0x38d7_0000, 0x1000);
    const DEPTH: (u64, u64) = (0x384e_0000, 0x1000);

    fn colour() -> Attachment {
        Attachment { guest: COLOUR, va: 0x8000_0000, shape: 1, written: true }
    }

    fn depth(written: bool) -> Attachment {
        Attachment { guest: DEPTH, va: 0x9000_0000, shape: 2, written }
    }

    fn access(reads: &[(u64, u64)], writes: &[(u64, u64)]) -> Access {
        Access { reads: Some(reads.to_vec()), writes: Some(writes.to_vec()) }
    }

    fn draw<'a>(targets: &'a [Option<Attachment>], access: &'a Access) -> RunDraw<'a> {
        RunDraw { targets, access, indirect: &[], barrier_before: false }
    }

    #[test]
    fn independent_draws_of_the_same_targets_are_one_run() {
        let t = [Some(colour()), None, Some(depth(true))];
        let (a, b) = (access(&[(0x100, 64)], &[]), access(&[(0x100, 64), (0x200, 64)], &[]));
        let mut run = DrawRun::start(&draw(&t, &a));
        for _ in 0..1000 {
            assert_eq!(run.join(&draw(&t, &b)), Ok(()));
        }
        assert_eq!(run.draws(), 1001);
        assert_eq!(run.reads.0.len(), 2, "the same ranges are kept once");
    }

    #[test]
    fn other_targets_or_a_barrier_end_the_run() {
        let a = access(&[], &[]);
        let t = [Some(colour()), Some(depth(true))];
        let run = DrawRun::start(&draw(&t, &a));
        let moved = [Some(Attachment { va: 0x8100_0000, ..colour() }), Some(depth(true))];
        let resized = [Some(Attachment { shape: 9, ..colour() }), Some(depth(true))];
        for other in [&moved[..], &resized[..], &[Some(colour()), None], &[None, Some(depth(true))], &[Some(colour())]] {
            assert_eq!(run.may_join(&draw(other, &a)), Err(End::Targets));
        }
        assert_eq!(run.may_join(&RunDraw { barrier_before: true, ..draw(&t, &a) }), Err(End::Barrier));
        // The write enables alone are state, not another binding.
        assert_eq!(run.may_join(&draw(&[Some(colour()), Some(depth(false))], &a)), Ok(()));
    }

    #[test]
    fn a_target_the_pass_wrote_is_not_sampled_in_it() {
        let t = [Some(colour())];
        let (plain, sampling) = (access(&[], &[]), access(&[(COLOUR.0 + 0x800, 16)], &[]));
        let run = DrawRun::start(&draw(&t, &plain));
        assert_eq!(run.may_join(&draw(&t, &sampling)), Err(End::Feedback));
        // Next to it is not in it.
        assert_eq!(run.may_join(&draw(&t, &access(&[(COLOUR.0 + COLOUR.1, 16), (COLOUR.0 - 16, 16)], &[]))), Ok(()));
        // The draw's own write counts, whatever the run did before.
        let masked = [Some(Attachment { written: false, ..colour() })];
        let run = DrawRun::start(&draw(&masked, &plain));
        assert_eq!(run.may_join(&draw(&t, &sampling)), Err(End::Feedback));
    }

    #[test]
    fn depth_that_is_only_tested_may_be_sampled_until_a_draw_writes_it() {
        let (tested, written) = ([Some(colour()), Some(depth(false))], [Some(colour()), Some(depth(true))]);
        let (plain, sampling) = (access(&[], &[]), access(&[DEPTH], &[]));
        let mut run = DrawRun::start(&draw(&tested, &plain));
        assert_eq!(run.join(&draw(&tested, &sampling)), Ok(()));
        assert_eq!(run.join(&draw(&tested, &sampling)), Ok(()));
        assert_eq!(run.may_join(&draw(&written, &plain)), Err(End::Feedback), "written after it was sampled");
    }

    #[test]
    fn shader_writes_end_it_against_every_later_use() {
        let t = [Some(colour())];
        let buffer = (0x5000, 0x100);
        let (reads, writes) = (access(&[buffer], &[]), access(&[], &[buffer]));
        let writer = DrawRun::start(&draw(&t, &writes));
        assert_eq!(writer.may_join(&draw(&t, &reads)), Err(End::Memory));
        assert_eq!(writer.may_join(&draw(&t, &writes)), Err(End::Memory));
        assert_eq!(DrawRun::start(&draw(&t, &reads)).may_join(&draw(&t, &writes)), Err(End::Memory));
        assert_eq!(DrawRun::start(&draw(&t, &reads)).may_join(&draw(&t, &reads)), Ok(()));
        // Into the pass's own target, and a target over bytes a shader wrote.
        assert_eq!(DrawRun::start(&draw(&t, &reads)).may_join(&draw(&t, &access(&[], &[COLOUR]))), Err(End::Memory));
        let masked = [Some(Attachment { written: false, ..colour() })];
        let run = DrawRun::start(&draw(&masked, &access(&[], &[COLOUR])));
        assert_eq!(run.may_join(&draw(&t, &access(&[], &[]))), Err(End::Memory));
    }

    #[test]
    fn indirect_records_the_run_wrote_end_it() {
        let t = [Some(colour())];
        let records = [(0x7000, 20)];
        let plain = access(&[], &[]);
        let next = RunDraw { indirect: &records, ..draw(&t, &plain) };
        assert_eq!(DrawRun::start(&draw(&t, &plain)).may_join(&next), Ok(()));
        assert_eq!(DrawRun::start(&draw(&t, &access(&[], &[(0x7010, 4)]))).may_join(&next), Err(End::Indirect));
        // And written after the CP was told to read them.
        assert_eq!(DrawRun::start(&next).may_join(&draw(&t, &access(&[], &[(0x7010, 4)]))), Err(End::Memory));
    }

    #[test]
    fn an_unknown_access_stands_alone() {
        let t = [Some(colour())];
        let known = access(&[], &[]);
        for unknown in [Access { reads: None, writes: Some(vec![]) }, Access { reads: Some(vec![]), writes: None }, Access::default()] {
            assert_eq!(DrawRun::start(&draw(&t, &known)).may_join(&draw(&t, &unknown)), Err(End::Unknown));
            assert_eq!(DrawRun::start(&draw(&t, &unknown)).may_join(&draw(&t, &known)), Err(End::Unknown));
        }
    }

    #[test]
    fn spans_merge_and_find_overlaps_only() {
        let mut s = Spans::default();
        for r in [(10, 10), (40, 10), (20, 5), (0, 0), (24, 17)] {
            s.add(r);
        }
        assert_eq!(s.0.into_iter().collect::<Vec<_>>(), [(10, 50)]);
        let mut s = Spans::default();
        s.add((u64::MAX - 4, 100));
        assert!(s.hit(&(u64::MAX - 2, 1)) && !s.hit(&(0, 100)) && !s.hit(&(u64::MAX - 2, 0)));
        s.add((0, 1000));
        s.add((10, 5));
        assert!(s.hit(&(900, 1)) && !s.hit(&(1000, 1)), "a range inside another does not shorten it");
    }
}
