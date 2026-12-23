//! Real answers to the title's visibility queries (`DS_REAL_QUERIES=1`; without it every query
//! reads visible).
//!
//! A title brackets the draws of a query with two dumps of the render backends' sample counters
//! (`Cp::zpass_dump`), the second 8 bytes after the first, and subtracts them. Between two such
//! dumps held back in one batch (`Exec::gpu_cp_counters`) the draws are recorded inside a query of
//! ours, and the pair is written as 0 and its count. Whatever makes that count doubtful leaves the
//! pair as it was, visible: a wrong 'not visible' makes the title leave an object out, and nothing
//! shows it. Begin and end are decided together, where the pair is written.
use super::*;
use parking_lot::Mutex;

/// `DS_REAL_QUERIES=1`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(gpu_vulkan) && std::env::var("DS_REAL_QUERIES").as_deref() == Ok("1"))
}

/// Why a pair of dumps keeps its 'visible' answer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Doubt {
    /// The rendering instance ended between the dumps.
    PassEnded,
    /// The dumps lie in different batches, or something had the first written before the second.
    Split,
    /// A second query began while this one was open (Vulkan has one at a time).
    Overlapped,
    /// A draw between the dumps was not recorded.
    LeftOut,
    /// No draw between the dumps.
    NoDraw,
    /// No depth target, or the title's has more samples than ours.
    Depth,
    /// No query was free, or the card cannot reset them from the CPU.
    NoRoom,
    /// A draw left out before should have written the depth target, not wholly cleared since
    /// (`LeftOutDepths`).
    DepthLeftOut,
    /// The batch ended before a second dump came.
    Alone,
}
const DOUBTS: usize = 9;
const NAMES: [&str; DOUBTS] = ["the pass ended between", "dumps apart", "overlapped", "a draw left out", "no draw", "depth target (none, not whole, multisampled, work waiting)", "no query free", "a depth write left out before", "no second dump"];

/// Pairs given their count, and those left visible by reason.
static REAL: AtomicU64 = AtomicU64::new(0);
/// Queries found open in another command buffer than the one they began in (must stay 0).
static STRAY: AtomicU64 = AtomicU64::new(0);
static KEPT: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];

/// The queries of one batch are taken in blocks of this many from the pool's `BLOCKS`.
const BLOCK: u32 = 256;
const BLOCKS: u32 = 64;

/// The pool, and its blocks not in use or used by the batch of a sequence number.
struct Pool {
    pool: hal::QueryPool,
    free: Vec<(u32, u64)>,
}
static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Depth targets a draw of the title that writes them was left out of (its pipeline still
/// compiling, refused): what a query is tested against may be another picture's, nearer or farther.
/// Which way it is wrong cannot be told (a full-screen draw may have been the reset), so queries
/// against such a target stay visible until it is cleared whole.
#[derive(Default)]
struct LeftOutDepths(HashMap<u64, LeftOutDepth>);

#[derive(Default)]
struct LeftOutDepth {
    size: (u32, u32),
    /// The aspects in doubt (`DEPTH`, `STENCIL`), and those cleared once since.
    aspects: u8,
    cleared: u8,
}
pub(super) const DEPTH: u8 = 1;
pub(super) const STENCIL: u8 = 2;
static LEFT_OUT: Mutex<Option<LeftOutDepths>> = Mutex::new(None);

impl LeftOutDepths {
    /// A draw that writes `aspects` of the target at `base` was left out.
    fn note(&mut self, base: u64, size: (u32, u32), aspects: u8) {
        let e = self.0.entry(base).or_default();
        e.size = (e.size.0.max(size.0), e.size.1.max(size.1));
        e.aspects |= aspects;
        e.cleared = 0;
    }

    /// `aspects` of the whole target were cleared. The second such clear lifts the doubt: the first
    /// recorded may be one the title asked for before the draw (a fast clear waits for its
    /// target's next use; a target has one waiting at most).
    fn cleared(&mut self, base: u64, size: (u32, u32), aspects: u8) {
        let Some(e) = self.0.get_mut(&base) else { return };
        if size.0 < e.size.0 || size.1 < e.size.1 {
            return;
        }
        e.aspects &= !(aspects & e.cleared);
        e.cleared |= aspects;
        if e.aspects == 0 {
            self.0.remove(&base);
        }
    }
}

/// A query being recorded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Open {
    /// Where its first dump goes.
    a: u64,
    /// Its query, begun in the current rendering instance, and the command buffer it began in.
    query: Option<u32>,
    cmd: hal::CmdBuffer,
    /// Draws of the title since that dump, and those of them recorded.
    asked: u32,
    drawn: u32,
    doubt: Option<Doubt>,
}

impl Open {
    /// The first reason found stands.
    fn doubt(&mut self, why: Doubt) {
        self.doubt.get_or_insert(why);
    }

    /// The query whose count is the pair's answer, once the second dump is met (`first_held`: the
    /// first is still held back, so that both are written together).
    fn answer(&self, first_held: bool) -> Result<u32, Doubt> {
        if let Some(why) = self.doubt {
            return Err(why);
        }
        if !first_held {
            return Err(Doubt::Split);
        }
        if self.asked == 0 {
            return Err(Doubt::NoDraw);
        }
        if self.asked != self.drawn {
            return Err(Doubt::LeftOut);
        }
        self.query.ok_or(Doubt::PassEnded)
    }
}

/// An executor's queries.
#[derive(Default)]
pub(super) struct Queries {
    open: Option<Open>,
    /// The batch's blocks, and the queries used of the last.
    blocks: Vec<u32>,
    used: u32,
    /// Held pairs with a count of their own: (first dump's address, query).
    counted: Vec<(u64, u32)>,
    /// The first dump of a query the batch's end closed: its second begins none.
    cut: Option<u64>,
    /// The draw being recorded draws nothing on the console either (`draws_nothing`).
    nothing: bool,
}

impl Queries {
    /// Whether a query is open: a draw without any output is drawn then.
    pub(super) fn open(&self) -> bool {
        self.open.is_some()
    }

    /// The title draws.
    pub(super) fn asked(&mut self) {
        self.nothing = false;
        if let Some(o) = self.open.as_mut() {
            o.asked += 1;
        }
    }

    /// That draw covers nothing by the title's own state (no vertices, an empty scissor,
    /// rasterization off): not recorded, and nothing is missing.
    pub(super) fn draws_nothing(&mut self) {
        self.nothing = true;
    }

    /// That draw is not recorded now but asked for again at once, another way.
    pub(super) fn comes_again(&mut self) {
        if let Some(o) = self.open.as_mut() {
            o.asked -= 1;
        }
    }

    /// That draw was done as a clear, whose samples no query counts.
    pub(super) fn uncounted(&mut self) {
        if let Some(o) = self.open.as_mut() {
            o.doubt(Doubt::LeftOut);
        }
    }

    /// How that draw ended (`recorded`). True: it is missing from the picture.
    pub(super) fn drawn(&mut self, recorded: bool) -> bool {
        let recorded = recorded || self.nothing;
        if let Some(o) = self.open.as_mut() {
            if recorded {
                o.drawn += 1;
            } else {
                o.doubt(Doubt::LeftOut);
            }
        }
        !recorded
    }

    /// The count of the held pair at `a`, taken: its query.
    pub(super) fn take(&mut self, a: u64) -> Option<u32> {
        let i = self.counted.iter().position(|&(b, _)| b == a)?;
        Some(self.counted.swap_remove(i).1)
    }

    /// A free query, reset.
    fn next(&mut self) -> Option<u32> {
        if self.blocks.is_empty() || self.used == BLOCK {
            let mut g = POOL.lock();
            if g.is_none() {
                *g = Some(Pool { pool: create()?, free: (0..BLOCKS).map(|b| (b, 0)).collect() });
            }
            let p = g.as_mut()?;
            let done = done_seq();
            let i = p.free.iter().position(|&(_, seq)| seq <= done)?;
            let b = p.free.swap_remove(i).0;
            hal::host_reset_queries(p.pool, b * BLOCK, BLOCK);
            self.blocks.push(b);
            self.used = 0;
        }
        self.used += 1;
        Some(self.blocks.last()? * BLOCK + self.used - 1)
    }

    /// The batch goes to the GPU as `seq`: its blocks are free again once that is done.
    pub(super) fn submitted(&mut self, seq: u64) {
        self.counted.clear();
        self.used = 0;
        if !self.blocks.is_empty() {
            if let Some(p) = POOL.lock().as_mut() {
                p.free.extend(self.blocks.drain(..).map(|b| (b, seq)));
            }
        }
    }
}

/// The pool; None: not on this card.
fn create() -> Option<hal::QueryPool> {
    #[cfg(gpu_vulkan)]
    {
        if !hal::caps().host_query_reset {
            return None;
        }
        return crate::gpu::vk::occlusion_pool(BLOCKS * BLOCK);
    }
    #[cfg(not(gpu_vulkan))]
    None
}

fn pool() -> Option<hal::QueryPool> {
    POOL.lock().as_ref().map(|p| p.pool)
}

/// Records the pair of query `q` at `at` in `to`: both dumps valid in every backend's place, all
/// 0 but the low half of the first backend's second counter, which the query's count goes into
/// (so nothing is written twice, and no barrier is needed between).
pub(super) fn write_pair(cmd: hal::CmdBuffer, to: hal::Buffer, at: u64, q: u32) {
    let bytes: Vec<u8> = pair_words().iter().flat_map(|w| w.to_le_bytes()).collect();
    hal::Cmd::raw(cmd).update_buffer(to, at, &bytes[..COUNT_AT as usize]);
    hal::Cmd::raw(cmd).update_buffer(to, at + COUNT_AT + 4, &bytes[COUNT_AT as usize + 4..]);
    #[cfg(gpu_vulkan)]
    if let Some(p) = pool() {
        crate::gpu::vk::occlusion_copy(cmd, p, q, to, at + COUNT_AT);
    }
    #[cfg(not(gpu_vulkan))]
    let _ = q;
}

/// Where the count goes in a pair.
const COUNT_AT: u64 = 8;

/// A pair's words for the count 0.
fn pair_words() -> [u32; 4 * ZPASS_BACKENDS as usize] {
    std::array::from_fn(|k| if k & 1 == 1 { 1 << 31 } else { 0 })
}

impl Exec {
    /// A dump at `a` is about to be held back: it ends the open query, or begins one.
    pub(super) fn occlusion_dump(&mut self, a: u64) {
        if !on() {
            return;
        }
        let first_held = |s: &Self, a: u64| s.late_counters.iter().any(|&(b, _)| b == a);
        match self.occ.open {
            Some(mut o) if o.a + 8 == a => {
                self.occ.open = None;
                self.occlusion_stop(&o);
                if self.occlusion_unsure() || (o.query.is_some() && o.cmd != self.cmd()) {
                    o.doubt(Doubt::Split);
                }
                match o.answer(first_held(self, o.a)) {
                    Ok(q) => {
                        REAL.fetch_add(1, Ordering::Relaxed);
                        self.occ.counted.push((o.a, q));
                    }
                    Err(why) => {
                        KEPT[why as usize].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            // (The end of a query that another one's begin closed; or an end dumped again, after
            // more draws than were counted: that pair stays visible.)
            _ if first_held(self, a.wrapping_sub(8)) => {
                if self.occ.take(a.wrapping_sub(8)).is_some() {
                    REAL.fetch_sub(1, Ordering::Relaxed);
                    KEPT[Doubt::Split as usize].fetch_add(1, Ordering::Relaxed);
                }
            }
            // (The end of a query that the batch's end closed.)
            None if self.occ.cut.take() == Some(a.wrapping_sub(8)) => {}
            before => {
                self.occ.take(a);
                let mut o = Open { a, ..Default::default() };
                if let Some(b) = before {
                    // (Vulkan has one query open at a time: neither is counted.)
                    self.occlusion_stop(&b);
                    KEPT[Doubt::Overlapped as usize].fetch_add(1, Ordering::Relaxed);
                    o.doubt(Doubt::Overlapped);
                }
                if self.occlusion_unsure() {
                    o.doubt(Doubt::Split);
                }
                self.occ.open = Some(o);
            }
        }
    }

    /// Whether what is recorded now may be dropped and recorded again (a parallel chunk, a held
    /// stretch): no query begins there, and one open before it stays visible.
    fn occlusion_unsure(&self) -> bool {
        self.deferred || self.held
    }

    /// Ends `o`'s query where it is active. That is in the command buffer it began in: a query lies
    /// inside one rendering instance, both ways an instance ends come here first, and the buffer
    /// changes only where a batch was closed (its instance ended) or none is being recorded; a held
    /// stretch begins with a batch of its own. `STRAY` counts any found otherwise.
    fn occlusion_stop(&mut self, o: &Open) {
        if o.query.is_some() && o.cmd != self.cmd() {
            debug_assert!(false, "a visibility query open across command buffers");
            if STRAY.fetch_add(1, Ordering::Relaxed) == 0 {
                crate::error!("gpu[{}]: a visibility query was open across command buffers", self.name);
            }
            return;
        }
        #[cfg(gpu_vulkan)]
        if let (Some(q), Some(p)) = (o.query, pool()) {
            crate::gpu::vk::occlusion_end(self.cmd(), p, q);
        }
        #[cfg(not(gpu_vulkan))]
        let _ = o;
    }

    /// The rendering instance is about to end.
    pub(super) fn occlusion_pass_ends(&mut self) {
        if self.occ.open.is_some_and(|o| o.query.is_some()) {
            self.occlusion_doubt(Doubt::PassEnded);
        }
    }

    /// The open query stays visible: its query ends here, where it is active, and none begins for it
    /// any more.
    pub(super) fn occlusion_doubt(&mut self, why: Doubt) {
        let Some(mut o) = self.occ.open else { return };
        self.occlusion_stop(&o);
        o.query = None;
        o.doubt(why);
        self.occ.open = Some(o);
    }

    /// A draw of the title that never comes to `draw`: the command processor refused it.
    pub fn draw_refused(&mut self, cp: &crate::gpu::cp::Cp) {
        if on() {
            self.occ.asked();
            self.occ.drawn(false);
            self.occlusion_left_out(cp);
        }
    }

    /// A draw of the title that writes depth or stencil by its registers was left out.
    pub(super) fn occlusion_left_out(&self, cp: &crate::gpu::cp::Cp) {
        // (Stopped: the command processor draws it again after the chunks before.)
        if !on() || self.stopped {
            return;
        }
        // DB_DEPTH_CONTROL: stencil on, depth test on, depth write; DB_RENDER_CONTROL: clears.
        let (dctl, render) = (draw::ctx_reg(cp, 0x28800), draw::ctx_reg(cp, 0x28000));
        let depth = dctl & 6 == 6 || render & 1 != 0;
        // (The stencil test writes with a write mask in DB_STENCILREFMASK of either face and an
        // operation other than keep in DB_STENCIL_CONTROL, as in `draw`.)
        let masks = draw::ctx_reg(cp, 0x28430) | draw::ctx_reg(cp, 0x28434);
        let stencil = dctl & 1 != 0 && masks & 0x00FF_0000 != 0 && draw::ctx_reg(cp, 0x2842C) & 0xFF_FFFF != 0 || render & 2 != 0;
        let aspects = if depth { DEPTH } else { 0 } | if stencil { STENCIL } else { 0 };
        if let Some(s) = draw::depth_surface(cp).filter(|_| aspects != 0) {
            let aspects = if s.format == hal::Format::D32_SFLOAT_S8_UINT { aspects } else { aspects & DEPTH };
            if aspects != 0 {
                LEFT_OUT.lock().get_or_insert_with(Default::default).note(s.base, (s.width, s.height), aspects);
            }
        }
    }

    /// `aspects` of the whole depth target at `base` are cleared here. (Not told by what may be
    /// dropped and recorded again, or by a chunk recorded before the ones it follows.)
    pub(super) fn occlusion_cleared(&self, base: u64, size: (u32, u32), aspects: u8) {
        if on() && !self.occlusion_unsure() {
            if let Some(l) = LEFT_OUT.lock().as_mut() {
                l.cleared(base, size, aspects);
            }
        }
    }

    /// A draw of the title is about to be recorded in the current rendering instance (`depth`:
    /// why its depth test may not count what the title's would): the open query begins with the first.
    pub(super) fn occlusion_draw(&mut self, depth: Option<Doubt>) {
        let Some(mut o) = self.occ.open else { return };
        if let Some(why) = depth {
            o.doubt(why);
        }
        if self.occlusion_unsure() || (o.query.is_some() && o.cmd != self.cmd()) {
            self.occlusion_stop(&o);
            o.query = None;
            o.doubt(Doubt::Split);
        }
        if o.query.is_none() && o.doubt.is_none() {
            match self.occ.next() {
                Some(q) => {
                    #[cfg(gpu_vulkan)]
                    if let Some(p) = pool() {
                        crate::gpu::vk::occlusion_begin(self.cmd(), p, q);
                    }
                    (o.query, o.cmd) = (Some(q), self.cmd());
                }
                None => o.doubt(Doubt::NoRoom),
            }
        }
        self.occ.open = Some(o);
    }

    /// Why the depth test of a draw in the current rendering instance may not pass the samples the
    /// title's would. None: it is the whole of its depth target, with its sample count, nothing (a
    /// clear, a reload, a copy from a view) is still to be done to it, and no draw is missing in it.
    pub(super) fn occlusion_depth_doubt(&self, cp: &crate::gpu::cp::Cp) -> Option<Doubt> {
        let Some(t) = self.rendering.as_ref().and_then(|r| r.depth.as_ref()) else { return Some(Doubt::Depth) };
        let surface = draw::depth_surface(cp);
        if surface.as_ref().is_some_and(|s| LEFT_OUT.lock().as_ref().is_some_and(|l| l.0.contains_key(&s.base))) {
            return Some(Doubt::DepthLeftOut);
        }
        let same = surface.is_some_and(|s| (s.width, s.height) == (t.width, t.height));
        // (PA_SC_AA_CONFIG: more than one sample is rendered as one.)
        let whole = same && draw::ctx_reg(cp, 0x28BE0) & 7 == 0 && !pending_for(&[t.key]) && !crate::gpu::images::with(|im| im.clears_pending(&[t.key]) || im.overwrites_pending(&[t.key]) || im.depth_feed_possible(&[t.key]));
        (!whole).then_some(Doubt::Depth)
    }

    /// The batch is closed, its rendering instance ended before: a query open across its end stays
    /// visible and is closed (one whose second dump never comes would have every later draw
    /// recorded the long way).
    pub(super) fn occlusion_batch_ends(&mut self) {
        if let Some(o) = self.occ.open.take() {
            debug_assert!(o.query.is_none(), "a visibility query active at its batch's end");
            KEPT[Doubt::Alone as usize].fetch_add(1, Ordering::Relaxed);
            self.occ.cut = Some(o.a);
        }
    }
}

/// For the status line.
pub(super) fn line() -> String {
    if !on() {
        return String::new();
    }
    let kept: Vec<String> = NAMES.iter().zip(&KEPT).map(|(n, c)| format!("{n} {}", c.load(Ordering::Relaxed))).collect();
    format!("; pairs with their real count {}, left visible: {}; open across command buffers {}", REAL.load(Ordering::Relaxed), kept.join(", "), STRAY.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_doubtful_query_stays_visible() {
        let sound = Open { a: 0x1000, query: Some(7), asked: 2, drawn: 2, ..Default::default() };
        assert_eq!(sound.answer(true), Ok(7));
        assert_eq!(sound.answer(false), Err(Doubt::Split));
        assert_eq!(Open { drawn: 1, ..sound }.answer(true), Err(Doubt::LeftOut));
        assert_eq!(Open { asked: 0, drawn: 0, ..sound }.answer(true), Err(Doubt::NoDraw));
        assert_eq!(Open { query: None, ..sound }.answer(true), Err(Doubt::PassEnded));
        let mut o = sound;
        o.doubt(Doubt::Depth);
        o.doubt(Doubt::Split);
        assert_eq!(o.answer(true), Err(Doubt::Depth));
    }

    #[test]
    fn a_pair_is_valid_in_every_backend() {
        let w = pair_words();
        // Each counter's highest bit says that it is valid; what the title subtracts is 0.
        assert!(w.chunks(2).all(|c| c == [0, 1 << 31]));
        assert_eq!(4 * w.len() as u64, ZPASS_BYTES + 8);
        assert_eq!(COUNT_AT % 16, 8);
    }

    #[test]
    fn the_draws_between_are_counted() {
        let mut q = Queries { open: Some(Open { a: 0x1000, query: Some(1), ..Default::default() }), ..Default::default() };
        q.asked();
        q.drawn(true);
        assert_eq!(q.open.unwrap().answer(true), Ok(1));
        q.asked();
        q.drawn(false);
        assert_eq!(q.open.unwrap().answer(true), Err(Doubt::LeftOut));
        q.counted.push((0x1000, 1));
        assert_eq!((q.take(0x1000), q.take(0x1000)), (Some(1), None));
        // One that covers nothing on the console either is not missing.
        q.asked();
        q.draws_nothing();
        assert!(!q.drawn(false));
        q.asked();
        assert!(q.drawn(false));
        // One asked for again another way is one draw.
        q.open = Some(Open { a: 0x1000, query: Some(1), ..Default::default() });
        q.asked();
        q.comes_again();
        q.asked();
        assert!(!q.drawn(true));
        assert_eq!(q.open.unwrap().answer(true), Ok(1));
    }

    #[test]
    fn a_first_dump_written_early_begins_no_query() {
        let mut o = Open { a: 0x1000, ..Default::default() };
        o.doubt(Doubt::Split);
        // (`occlusion_draw` begins one only without a doubt.)
        assert!(o.query.is_none() && o.doubt.is_some());
        (o.asked, o.drawn) = (1, 1);
        assert_eq!(o.answer(false), Err(Doubt::Split));
    }

    #[test]
    fn a_left_out_depth_write_is_doubtful_until_cleared_whole() {
        let mut l = LeftOutDepths::default();
        let size = (1920, 1080);
        l.note(0x1000, size, DEPTH | STENCIL);
        // The first clear recorded may have been asked for before the draw.
        l.cleared(0x1000, size, DEPTH);
        assert!(l.0.contains_key(&0x1000));
        // One of a part, or of another target, says nothing.
        l.cleared(0x1000, (960, 540), DEPTH | STENCIL);
        l.cleared(0x2000, size, DEPTH | STENCIL);
        l.cleared(0x1000, size, DEPTH);
        assert!(l.0.contains_key(&0x1000), "the stencil is still in doubt");
        l.cleared(0x1000, size, STENCIL);
        l.cleared(0x1000, size, STENCIL);
        assert!(l.0.is_empty());
        // Left out again in between: it starts over.
        l.note(0x1000, size, DEPTH);
        l.cleared(0x1000, size, DEPTH);
        l.note(0x1000, size, DEPTH);
        l.cleared(0x1000, size, DEPTH);
        assert!(l.0.contains_key(&0x1000));
    }
}
