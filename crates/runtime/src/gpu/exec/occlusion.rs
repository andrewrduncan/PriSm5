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

/// The widest target there is.
const MAX_SIDE: u32 = 16384;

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
    /// Which left-out draw was its last, of all there were (`NOTES`).
    noted: u64,
    /// Draws left out by recorders whose place in the stream is not reached yet (`Unjoined`): the
    /// clears recorded meanwhile may come before them.
    unjoined: u32,
}
/// Left-out draws noted so far, of any target: a number never comes twice.
static NOTES: AtomicU64 = AtomicU64::new(0);
pub(super) const DEPTH: u8 = 1;
pub(super) const STENCIL: u8 = 2;
static LEFT_OUT: Mutex<Option<LeftOutDepths>> = Mutex::new(None);

/// Clears recorded of depth targets in doubt, by kind: only the first kind lifts the doubt.
#[derive(Clone, Copy)]
pub(super) enum ClearSeen {
    /// A fast clear of the whole target, recorded in order.
    Told,
    /// One recorded by a parallel chunk or in a held stretch.
    Unsure,
    /// One of some layers.
    Layers,
    /// The title's own draw (DB_RENDER_CONTROL), its scissor the whole target.
    DrawWhole,
    /// The same over a part of it.
    DrawPart,
    /// A fast clear decided on the GPU.
    Gated,
}
static CLEARS_SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const CLEAR_NAMES: [&str; 6] = ["whole, in order", "in a chunk or held", "some layers", "by a draw, whole", "by a draw, a part", "decided on the GPU"];

/// Draws of an open pair that test neither depth nor stencil (`tests_nothing`): counted as they are.
static UNTESTED: AtomicU64 = AtomicU64::new(0);

/// `Doubt::Depth` by what it was.
static DEPTH_WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const DEPTH_NAMES: [&str; 12] = ["tested by the title, none bound here", "no surface", "another size", "multisampled", "resolve pending", "clear or overwrite pending", "feed possible", "the title does not count it", "a sample mask", "alpha to mask", "conservative rasterization", "a scissor past the area"];

/// A clear of the depth target at `base` was recorded.
pub(super) fn clear_seen(kind: ClearSeen, base: u64) {
    if on() && LEFT_OUT.lock().as_ref().is_some_and(|l| l.0.contains_key(&base)) {
        CLEARS_SEEN[kind as usize].fetch_add(1, Ordering::Relaxed);
    }
}

impl LeftOutDepths {
    /// A draw that writes `aspects` of the target at `base` was left out.
    fn note(&mut self, base: u64, size: (u32, u32), aspects: u8) {
        let e = self.0.entry(base).or_default();
        e.size = (e.size.0.max(size.0), e.size.1.max(size.1));
        e.aspects |= aspects;
        e.cleared = 0;
        e.noted = NOTES.fetch_add(1, Ordering::Relaxed) + 1;
    }

    /// A recorder ahead of its place left out a draw of the noted target at `base`.
    fn ahead(&mut self, base: u64) {
        if let Some(e) = self.0.get_mut(&base) {
            e.unjoined += 1;
        }
    }

    /// Its batch has its place now, or was dropped: only clears recorded from here on count.
    fn joined(&mut self, base: u64) {
        if let Some(e) = self.0.get_mut(&base) {
            e.unjoined = e.unjoined.saturating_sub(1);
            e.cleared = 0;
            e.noted = NOTES.fetch_add(1, Ordering::Relaxed) + 1;
        }
    }

    /// The card's answer to a clear it decided itself is known. It counts as one recorded in order,
    /// unless a draw was left out since it was recorded.
    fn cleared_late(&mut self, c: &LateClear, open: [bool; 2]) {
        if self.0.get(&c.base).is_some_and(|e| e.noted == c.noted) {
            let aspects = if open[0] { DEPTH } else { 0 } | if open[1] { STENCIL } else { 0 };
            self.cleared(c.base, c.size, aspects);
        }
    }

    /// `aspects` of the whole target were cleared. The second such clear lifts the doubt: the first
    /// recorded may be one the title asked for before the draw (a fast clear waits for its
    /// target's next use; a target has one waiting at most).
    fn cleared(&mut self, base: u64, size: (u32, u32), aspects: u8) {
        let Some(e) = self.0.get_mut(&base).filter(|e| e.unjoined == 0) else { return };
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

/// The targets of the draws a parallel chunk or a held stretch left out. It goes with the batch
/// being recorded then, and lets go of them when that is submitted or dropped, whichever way.
#[derive(Default)]
pub(super) struct Unjoined(Vec<u64>);

impl Drop for Unjoined {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        if let Some(l) = LEFT_OUT.lock().as_mut() {
            self.0.iter().for_each(|&base| l.joined(base));
        }
    }
}

/// A fast clear of a whole depth target in doubt that the card decides (`Exec::clear_on_gpu`).
/// Whether it cleared is copied to host memory and read once its batch is done, so it lifts the
/// doubt for what is recorded after that, a frame or two late.
#[derive(Clone, Copy, Debug)]
struct LateClear {
    /// Its two words in `LATE`'s buffer: depth cleared, stencil cleared.
    slot: u32,
    base: u64,
    size: (u32, u32),
    /// The target's `noted` when it was recorded.
    noted: u64,
}
const LATE_SLOTS: u32 = 256;

/// The host buffer (and its address), its free slots, and the clears of batches handed over.
struct Late {
    buf: hal::Buffer,
    ptr: usize,
    free: Vec<u32>,
    waiting: Vec<(u64, LateClear)>,
}
static LATE: Mutex<Option<Late>> = Mutex::new(None);

/// Counts the answers of the clears whose batch is done.
fn settle_late() {
    let mut g = LATE.lock();
    let Some(l) = g.as_mut().filter(|l| !l.waiting.is_empty()) else { return };
    let done = done_seq();
    let mut targets = LEFT_OUT.lock();
    let Late { ptr, free, waiting, .. } = l;
    waiting.retain(|(seq, c)| {
        if *seq > done {
            return true;
        }
        // SAFETY: the slot lies in the buffer, mapped for good; the batch that wrote it is done.
        let words = unsafe { std::ptr::read_volatile((*ptr as *const [u32; 2]).add(c.slot as usize)) };
        if let Some(t) = targets.as_mut() {
            t.cleared_late(c, words.map(|w| w == 1));
        }
        free.push(c.slot);
        false
    });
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
    /// The batch's clears the card decides, of targets in doubt.
    late: Vec<LateClear>,
    /// The batch's left-out draws, recorded ahead of their place.
    pub(super) unjoined: Unjoined,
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
        self.unjoined = Unjoined::default();
        if !self.late.is_empty() {
            if let Some(l) = LATE.lock().as_mut() {
                match seq {
                    // (Dropped: never cleared.)
                    0 => l.free.extend(self.late.drain(..).map(|c| c.slot)),
                    _ => l.waiting.extend(self.late.drain(..).map(|c| (seq, c))),
                }
            }
        }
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
    pub(super) fn occlusion_left_out(&mut self, cp: &crate::gpu::cp::Cp) {
        // (Stopped: the command processor draws it again after the chunks before.)
        if !on() || self.stopped {
            return;
        }
        // DB_DEPTH_CONTROL: stencil on, depth test on, depth write; DB_RENDER_CONTROL: clears.
        let (dctl, render) = (draw::ctx_reg(cp, 0x28800), draw::ctx_reg(cp, 0x28000));
        let depth = dctl & 6 == 6 || render & 1 != 0;
        let masks = [draw::ctx_reg(cp, 0x28430), draw::ctx_reg(cp, 0x28434)];
        let stencil = stencil_writes(dctl, masks, draw::ctx_reg(cp, 0x2842C)) || render & 2 != 0;
        let aspects = if depth { DEPTH } else { 0 } | if stencil { STENCIL } else { 0 };
        if let Some(s) = draw::depth_surface(cp).filter(|_| aspects != 0) {
            let aspects = if s.format == hal::Format::D32_SFLOAT_S8_UINT { aspects } else { aspects & DEPTH };
            if aspects != 0 {
                let mut g = LEFT_OUT.lock();
                let l = g.get_or_insert_with(Default::default);
                l.note(s.base, (s.width, s.height), aspects);
                if self.occlusion_unsure() {
                    l.ahead(s.base);
                    self.occ.unjoined.0.push(s.base);
                }
            }
        }
    }

    /// `aspects` of the whole depth target at `base` are cleared here. (Not told by what may be
    /// dropped and recorded again, or by a chunk recorded before the ones it follows.)
    pub(super) fn occlusion_cleared(&self, base: u64, size: (u32, u32), aspects: u8) {
        clear_seen(if self.occlusion_unsure() { ClearSeen::Unsure } else { ClearSeen::Told }, base);
        if on() && !self.occlusion_unsure() {
            if let Some(l) = LEFT_OUT.lock().as_mut() {
                l.cleared(base, size, aspects);
            }
        }
    }

    /// The card decides here whether the depth target at `base` is cleared (`whole`: all its layers
    /// and levels): 1 in `from` at `at` when its depth is, in the dword after when its stencil is.
    pub(super) fn occlusion_cleared_by_gpu(&mut self, base: u64, size: (u32, u32), whole: bool, from: hal::Buffer, at: u64) {
        clear_seen(ClearSeen::Gated, base);
        if !on() || !whole || self.occlusion_unsure() {
            return;
        }
        let Some(noted) = LEFT_OUT.lock().as_ref().and_then(|l| l.0.get(&base).map(|e| e.noted)) else { return };
        let (to, slot) = {
            let mut g = LATE.lock();
            if g.is_none() {
                let Ok((buf, _, ptr)) = hal::host_buffer(8 * LATE_SLOTS as u64, hal::BufUsage::TRANSFER_DST) else { return };
                *g = Some(Late { buf, ptr: ptr as usize, free: (0..LATE_SLOTS).collect(), waiting: Vec::new() });
            }
            let Some(l) = g.as_mut() else { return };
            let Some(slot) = l.free.pop() else { return };
            // SAFETY: the slot lies in the buffer, mapped for good, and no batch uses it. (Not
            // cleared, should its batch count as done without having run.)
            unsafe { std::ptr::write_volatile((l.ptr as *mut [u32; 2]).add(slot as usize), [0; 2]) };
            (l.buf, slot)
        };
        let cmd = hal::Cmd::raw(self.cmd());
        cmd.copy_buffer(from, to, &[hal::BufferCopy { src_offset: at, dst_offset: 8 * slot as u64, size: 8 }]);
        let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
        cmd.barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[mb], &[]);
        self.occ.late.push(LateClear { slot, base, size, noted });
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
    /// title's would. None: the draw tests nothing, or it is the whole of its depth target, with its sample count, nothing (a
    /// clear, a reload, a copy from a view) is still to be done to it, and no draw is missing in it.
    pub(super) fn occlusion_depth_doubt(&self, cp: &crate::gpu::cp::Cp) -> Option<Doubt> {
        let depth = |why: usize| {
            DEPTH_WHY[why].fetch_add(1, Ordering::Relaxed);
            Some(Doubt::Depth)
        };
        // (PA_SC_AA_CONFIG: more than one sample is rendered as one.)
        if draw::ctx_reg(cp, 0x28BE0) & 7 != 0 {
            return depth(3);
        }
        // DB_COUNT_CONTROL, PA_SC_AA_MASK_*, DB_ALPHA_TO_MASK (the last two are not applied here).
        if !counts(draw::ctx_reg(cp, 0x28004)) {
            return depth(7);
        }
        if !first_sample_on([draw::ctx_reg(cp, 0x28C38), draw::ctx_reg(cp, 0x28C3C)]) {
            return depth(8);
        }
        if draw::ctx_reg(cp, 0x28B70) & 1 != 0 {
            return depth(9);
        }
        // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL: OVER_RAST_ENABLE, not applied here.
        if draw::ctx_reg(cp, 0x28C4C) & 1 != 0 {
            return depth(10);
        }
        // DB_DEPTH_CONTROL, DB_RENDER_CONTROL, DB_Z_INFO, DB_STENCIL_INFO.
        if tests_nothing(draw::ctx_reg(cp, 0x28800), draw::ctx_reg(cp, 0x28000), draw::ctx_reg(cp, 0x28040), draw::ctx_reg(cp, 0x28044)) {
            // (With no target of the title's to go by, only its scissors say how far it draws.)
            let area = self.rendering.as_ref().map_or((0, 0), |r| r.area);
            let (x0, y0, x1, y1) = draw::scissor(cp, (MAX_SIDE, MAX_SIDE));
            if x1 > x0 && y1 > y0 && (x1 > area.0 as i32 || y1 > area.1 as i32) {
                return depth(11);
            }
            UNTESTED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let Some(t) = self.rendering.as_ref().and_then(|r| r.depth.as_ref()) else { return depth(0) };
        let surface = draw::depth_surface(cp);
        settle_late();
        if surface.as_ref().is_some_and(|s| LEFT_OUT.lock().as_ref().is_some_and(|l| l.0.contains_key(&s.base))) {
            return Some(Doubt::DepthLeftOut);
        }
        let Some(s) = surface else { return depth(1) };
        if (s.width, s.height) != (t.width, t.height) {
            return depth(2);
        }
        if pending_for(&[t.key]) {
            return depth(4);
        }
        let (work, feed) = crate::gpu::images::with(|im| (im.clears_pending(&[t.key]) || im.overwrites_pending(&[t.key]), im.depth_feed_possible(&[t.key])));
        if work {
            return depth(5);
        }
        if feed {
            return depth(6);
        }
        None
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
    let named = |names: &[&str], counts: &[AtomicU64]| names.iter().zip(counts).map(|(n, c)| format!("{n} {}", c.load(Ordering::Relaxed))).collect::<Vec<_>>().join(", ");
    let targets = LEFT_OUT.lock().as_ref().map_or(0, |l| l.0.len());
    format!(
        "; pairs with their real count {}, left visible: {}; open across command buffers {}; draws that test nothing {}, others by why their depth target is in doubt: {}; {targets} targets in doubt for a draw left out, clears of such: {}",
        REAL.load(Ordering::Relaxed),
        kept.join(", "),
        STRAY.load(Ordering::Relaxed),
        UNTESTED.load(Ordering::Relaxed),
        named(&DEPTH_NAMES, &DEPTH_WHY),
        named(&CLEAR_NAMES, &CLEARS_SEEN)
    )
}

/// Whether the title's counters count a draw's samples: DB_COUNT_CONTROL has ZPASS_ENABLE (bits
/// 8-11) and not ZPASS_INCREMENT_DISABLE (bit 0).
fn counts(count_control: u32) -> bool {
    count_control & 1 == 0 && count_control & 0xF00 != 0
}

/// Whether PA_SC_AA_MASK_X0Y0_X1Y0 and _X0Y1_X1Y1 keep the first sample of all four pixels of a quad.
fn first_sample_on(masks: [u32; 2]) -> bool {
    masks.iter().all(|m| m & 0x0001_0001 == 0x0001_0001)
}

/// Whether no sample of a draw can fail a depth, depth bounds or stencil test: each is off in
/// DB_DEPTH_CONTROL or has no surface (DB_Z_INFO, DB_STENCIL_INFO with format 0; the bounds test
/// needs either, as ours is on over a stencil surface alone, whose image has a depth plane too). Every sample its
/// program keeps then passes, on the console as here, whatever target is bound and whatever it holds.
/// Not a draw that clears its target (DB_RENDER_CONTROL).
fn tests_nothing(depth_control: u32, render_control: u32, z_info: u32, stencil_info: u32) -> bool {
    let (z, s) = (z_info & 3 != 0, stencil_info & 1 != 0);
    let (stencil, depth, bounds) = (depth_control & 1 != 0, depth_control & 2 != 0, depth_control & 8 != 0);
    render_control & 3 == 0 && !(depth && z) && !(stencil && s) && !(bounds && (z || s))
}

/// Whether a draw's stencil test can write: DB_DEPTH_CONTROL has it on, DB_STENCILREFMASK of
/// either face has a write mask (bits 16-23), and DB_STENCIL_CONTROL an operation other than keep
/// (0) in either face, as in `draw`.
fn stencil_writes(depth_control: u32, ref_masks: [u32; 2], stencil_control: u32) -> bool {
    depth_control & 1 != 0 && (ref_masks[0] | ref_masks[1]) & 0x00FF_0000 != 0 && stencil_control & 0xFF_FFFF != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stencil_test_writes_with_a_mask_and_an_operation() {
        // DB_STENCILREFMASK: value 1, test mask 0xFF, write mask 0xFF; DB_STENCIL_CONTROL: replace on pass.
        assert!(stencil_writes(1, [0x00FF_FF01, 0], 0x30));
        assert!(stencil_writes(1, [0, 0x00FF_FF01], 0x3000), "the back face alone");
        assert!(!stencil_writes(0, [0x00FF_FF01; 2], 0x30), "the test is off");
        assert!(!stencil_writes(1, [0xFF00_FF01; 2], 0x30), "no write mask");
        assert!(!stencil_writes(1, [0x00FF_FF01; 2], 0), "keep everywhere");
    }

    #[test]
    fn a_draw_left_out_ahead_of_its_place_keeps_the_doubt_until_it_is_reached() {
        let mut l = LeftOutDepths::default();
        l.note(0x1000, (64, 64), DEPTH);
        l.ahead(0x1000);
        let early = LateClear { slot: 0, base: 0x1000, size: (64, 64), noted: l.0[&0x1000].noted };
        for _ in 0..3 {
            l.cleared(0x1000, (64, 64), DEPTH);
            l.cleared_late(&early, [true, false]);
        }
        l.joined(0x1000);
        l.cleared_late(&early, [true, false]);
        l.cleared(0x1000, (64, 64), DEPTH);
        assert!(l.0.contains_key(&0x1000), "only what is recorded after it counts");
        l.cleared(0x1000, (64, 64), DEPTH);
        assert!(l.0.is_empty());
    }

    #[test]
    fn a_clear_the_card_decided_counts_once_it_is_known() {
        let mut l = LeftOutDepths::default();
        let clear = |l: &LeftOutDepths| LateClear { slot: 0, base: 0x1000, size: (64, 64), noted: l.0[&0x1000].noted };
        l.note(0x1000, (64, 64), DEPTH);
        let early = clear(&l);
        l.cleared_late(&early, [false, true]);
        l.cleared_late(&early, [true, false]);
        assert!(l.0.contains_key(&0x1000), "the first may be from before the draw, and one that did not clear is none");
        l.cleared_late(&early, [true, false]);
        assert!(l.0.is_empty(), "the second lifts it");
        // Left out again: what was recorded before does not count.
        l.note(0x1000, (64, 64), DEPTH);
        l.cleared_late(&early, [true, false]);
        l.cleared_late(&early, [true, false]);
        assert!(l.0.contains_key(&0x1000), "recorded before the last left-out draw");
        let now = clear(&l);
        l.cleared_late(&LateClear { size: (32, 64), ..now }, [true, true]);
        l.cleared_late(&now, [true, true]);
        assert!(l.0.contains_key(&0x1000), "a smaller one is none");
        l.cleared_late(&now, [true, true]);
        assert!(l.0.is_empty());
    }

    #[test]
    fn a_draw_counts_when_the_title_counts_it() {
        assert!(counts(0x1100_0102));
        assert!(!counts(0), "no counter enabled");
        assert!(!counts(0x1100_0103), "increments off");
        assert!(first_sample_on([u32::MAX; 2]) && first_sample_on([0x0001_0001; 2]));
        assert!(!first_sample_on([u32::MAX, 0xFFFF_FFFE]) && !first_sample_on([0x0000_FFFF, u32::MAX]));
    }

    #[test]
    fn a_draw_without_a_test_passes_every_sample() {
        // DB_DEPTH_CONTROL: 1 stencil, 2 depth test, 4 depth write, 8 depth bounds.
        assert!(tests_nothing(0, 0, 3, 1), "both off, both bound");
        assert!(tests_nothing(0xF, 0, 0, 0), "both on, nothing bound");
        assert!(tests_nothing(1, 0, 3, 0), "stencil on, only depth bound");
        assert!(tests_nothing(2, 0, 0, 1), "depth on, only stencil bound");
        assert!(!tests_nothing(2, 0, 3, 0), "a depth test");
        assert!(!tests_nothing(8, 0, 3, 0), "a depth bounds test alone");
        assert!(!tests_nothing(8, 0, 0, 1), "a depth bounds test over a stencil surface alone");
        assert!(tests_nothing(8, 0, 0, 0), "a depth bounds test over nothing");
        assert!(!tests_nothing(1, 0, 0, 1), "a stencil test");
        assert!(!tests_nothing(2, 0, 2, 0), "a depth format we do not draw to is a surface still");
        assert!(!tests_nothing(0, 1, 0, 0) && !tests_nothing(0, 2, 0, 0), "a clear");
    }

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

    /// A vertex program: a triangle over the whole viewport at the depth in the push constant.
    #[cfg(gpu_vulkan)]
    fn triangle() -> Vec<u32> {
        use rspirv::binary::Assemble;
        use rspirv::dr::{Builder, Operand};
        use rspirv::spirv::{AddressingModel, BuiltIn, Capability, Decoration, ExecutionModel, FunctionControl, MemoryModel, StorageClass};
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let (void, int, float) = (b.type_void(), b.type_int(32, 1), b.type_float(32, None));
        let (vec4, block) = (b.type_vector(float, 4), b.type_struct([float]));
        b.decorate(block, Decoration::Block, []);
        b.member_decorate(block, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let (p_in, p_out) = (b.type_pointer(None, StorageClass::Input, int), b.type_pointer(None, StorageClass::Output, vec4));
        let (p_block, p_float) = (b.type_pointer(None, StorageClass::PushConstant, block), b.type_pointer(None, StorageClass::PushConstant, float));
        let index = b.variable(p_in, None, StorageClass::Input, None);
        let position = b.variable(p_out, None, StorageClass::Output, None);
        let push = b.variable(p_block, None, StorageClass::PushConstant, None);
        b.decorate(index, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::VertexIndex)]);
        b.decorate(position, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        let [zero, one, two] = [0, 1, 2].map(|v| b.constant_bit32(int, v));
        let [f_one, f_two] = [1f32, 2.0].map(|v| b.constant_bit32(float, v.to_bits()));
        let main_type = b.type_function(void, []);
        let main = b.begin_function(void, None, FunctionControl::NONE, main_type).unwrap();
        b.begin_block(None).unwrap();
        // x = (index << 1 & 2) * 2 - 1, y = (index & 2) * 2 - 1.
        let i = b.load(int, None, index, None, []).unwrap();
        let shifted = b.shift_left_logical(int, None, i, one).unwrap();
        let [x, y] = [shifted, i].map(|v| {
            let v = b.bitwise_and(int, None, v, two).unwrap();
            let v = b.convert_s_to_f(float, None, v).unwrap();
            let v = b.f_mul(float, None, v, f_two).unwrap();
            b.f_sub(float, None, v, f_one).unwrap()
        });
        let at = b.access_chain(p_float, None, push, [zero]).unwrap();
        let z = b.load(float, None, at, None, []).unwrap();
        let v = b.composite_construct(vec4, None, [x, y, z, f_one]).unwrap();
        b.store(position, v, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::Vertex, main, "main", [index, position]);
        b.module().assemble()
    }

    /// The card's own counts, through the calls the executor uses: a draw in front of what is
    /// there is counted, one behind it is 0, half of the target is half, and no draw is 0.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a Vulkan GPU; run under the GPU lock"]
    fn the_card_counts_what_passes_the_depth_test() {
        use crate::gpu::vk;
        use ash::vk as avk;
        const SIDE: u32 = 64;
        const PAIR: u64 = 16 * ZPASS_BACKENDS as u64;
        crate::hle::kernel::time::init();
        vk::init().unwrap();
        let c = vk::ctx();
        let d = &c.device;
        let usage = hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST;
        let (out, out_mem, host) = hal::host_buffer(4 * PAIR, usage).unwrap();
        unsafe { std::ptr::write_bytes(host, 0xEE, 4 * PAIR as usize) };
        let mut queries = Queries::default();
        let q: [u32; 4] = std::array::from_fn(|_| queries.next().expect("precise queries, reset by the host"));
        let pool = pool().unwrap();
        let cmds = hal::create_cmd_pool(hal::Queue::Main, false).unwrap();
        let cmd = hal::allocate_cmds(cmds, 1).unwrap()[0];
        let fence = hal::create_fence(false).unwrap();
        unsafe {
            let format = avk::Format::D32_SFLOAT;
            let image = d
                .create_image(
                    &avk::ImageCreateInfo::default()
                        .image_type(avk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(avk::Extent3D { width: SIDE, height: SIDE, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(avk::SampleCountFlags::TYPE_1)
                        .usage(avk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
                    None,
                )
                .unwrap();
            let need = d.get_image_memory_requirements(image);
            let kind = c.memory_type(need.memory_type_bits, avk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
            let memory = d.allocate_memory(&avk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind), None).unwrap();
            d.bind_image_memory(image, memory, 0).unwrap();
            let range = avk::ImageSubresourceRange::default().aspect_mask(avk::ImageAspectFlags::DEPTH).level_count(1).layer_count(1);
            let view = d
                .create_image_view(&avk::ImageViewCreateInfo::default().image(image).view_type(avk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None)
                .unwrap();
            let push = [avk::PushConstantRange::default().stage_flags(avk::ShaderStageFlags::VERTEX).size(4)];
            let layout = d.create_pipeline_layout(&avk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None).unwrap();
            let code = triangle();
            let module = d.create_shader_module(&avk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let stages = [avk::PipelineShaderStageCreateInfo::default().stage(avk::ShaderStageFlags::VERTEX).module(module).name(c"main")];
            let area = avk::Rect2D { offset: avk::Offset2D::default(), extent: avk::Extent2D { width: SIDE, height: SIDE } };
            let viewports = [avk::Viewport { width: SIDE as f32, height: SIDE as f32, max_depth: 1.0, ..Default::default() }];
            let vertex = avk::PipelineVertexInputStateCreateInfo::default();
            let assembly = avk::PipelineInputAssemblyStateCreateInfo::default().topology(avk::PrimitiveTopology::TRIANGLE_LIST);
            let view_state = avk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissor_count(1);
            let raster = avk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = avk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(avk::SampleCountFlags::TYPE_1);
            let depth = avk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_compare_op(avk::CompareOp::LESS);
            let dynamic = [avk::DynamicState::SCISSOR, avk::DynamicState::DEPTH_WRITE_ENABLE];
            let dynamic = avk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
            let mut rendering = avk::PipelineRenderingCreateInfo::default().depth_attachment_format(format);
            let info = avk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly)
                .viewport_state(&view_state)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .depth_stencil_state(&depth)
                .dynamic_state(&dynamic)
                .layout(layout)
                .push_next(&mut rendering);
            let pipeline = d.create_graphics_pipelines(avk::PipelineCache::null(), &[info], None).unwrap()[0];

            hal::begin(cmd, true).unwrap();
            let attachment_layout = avk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            let tests = avk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | avk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
            let access = avk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | avk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
            let to_depth = [avk::ImageMemoryBarrier::default()
                .dst_access_mask(access)
                .new_layout(attachment_layout)
                .src_queue_family_index(avk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(avk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)];
            d.cmd_pipeline_barrier(cmd, avk::PipelineStageFlags::TOP_OF_PIPE, tests, avk::DependencyFlags::empty(), &[], &[], &to_depth);
            let target = avk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(attachment_layout)
                .load_op(avk::AttachmentLoadOp::CLEAR)
                .store_op(avk::AttachmentStoreOp::STORE)
                .clear_value(avk::ClearValue { depth_stencil: avk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            d.cmd_begin_rendering(cmd, &avk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&target));
            d.cmd_bind_pipeline(cmd, avk::PipelineBindPoint::GRAPHICS, pipeline);
            let draw = |z: f32, width: u32, write: bool| {
                d.cmd_set_scissor(cmd, 0, &[avk::Rect2D { extent: avk::Extent2D { width, height: SIDE }, ..area }]);
                d.cmd_set_depth_write_enable(cmd, write);
                d.cmd_push_constants(cmd, layout, avk::ShaderStageFlags::VERTEX, 0, &z.to_le_bytes());
                d.cmd_draw(cmd, 3, 1, 0, 0);
            };
            draw(0.5, SIDE, true);
            for (q, what) in q.iter().zip([Some((0.25, SIDE)), Some((0.75, SIDE)), Some((0.25, SIDE / 2)), None]) {
                vk::occlusion_begin(cmd, pool, *q);
                if let Some((z, width)) = what {
                    draw(z, width, false);
                }
                vk::occlusion_end(cmd, pool, *q);
            }
            d.cmd_end_rendering(cmd);
            for (k, q) in q.iter().enumerate() {
                write_pair(cmd, out, k as u64 * PAIR, *q);
            }
            let to_host = [avk::MemoryBarrier::default().src_access_mask(avk::AccessFlags::TRANSFER_WRITE).dst_access_mask(avk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cmd, avk::PipelineStageFlags::TRANSFER, avk::PipelineStageFlags::HOST, avk::DependencyFlags::empty(), &to_host, &[], &[]);
            hal::end(cmd).unwrap();
            hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)).unwrap();
            hal::wait_fence_done(fence, 2_000_000_000).unwrap();

            // As a title reads a pair: the differences of the backends, each valid by bit 63.
            let count = |k: u64| -> u64 {
                (0..ZPASS_BACKENDS as u64)
                    .map(|b| {
                        let [first, second] = [0, 8].map(|o| (host.add((k * PAIR + b * 16 + o) as usize) as *const u64).read_volatile());
                        assert!(first >> 63 == 1 && second >> 63 == 1, "pair {k}, backend {b}: {first:#x} {second:#x}");
                        (second & !(1 << 63)) - (first & !(1 << 63))
                    })
                    .sum()
            };
            let all = (SIDE * SIDE) as u64;
            assert_eq!([0, 1, 2, 3].map(count), [all, 0, all / 2, 0], "in front, behind, half of it in front, no draw");

            d.destroy_pipeline(pipeline, None);
            d.destroy_shader_module(module, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(memory, None);
        }
        hal::destroy_fence(fence);
        hal::destroy_cmd_pool(cmds);
        hal::free_buffer(out, out_mem);
    }
}
