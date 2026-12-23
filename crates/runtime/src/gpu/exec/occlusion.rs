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
}
const DOUBTS: usize = 7;
const NAMES: [&str; DOUBTS] = ["the pass ended between", "dumps apart", "overlapped", "a draw left out", "no draw", "depth target (none, not whole, multisampled, work waiting)", "no query free"];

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
}

impl Queries {
    /// Whether a query is open: a draw without any output is drawn then.
    pub(super) fn open(&self) -> bool {
        self.open.is_some()
    }

    /// The title draws.
    pub(super) fn asked(&mut self) {
        if let Some(o) = self.open.as_mut() {
            o.asked += 1;
        }
    }

    /// How that draw ended (`recorded`).
    pub(super) fn drawn(&mut self, recorded: bool) {
        if let Some(o) = self.open.as_mut() {
            if recorded {
                o.drawn += 1;
            } else {
                o.doubt(Doubt::LeftOut);
            }
        }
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
            // (The end of a query that another one's begin closed.)
            _ if first_held(self, a.wrapping_sub(8)) => {}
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
        let Some(mut o) = self.occ.open else { return };
        if o.query.is_some() {
            self.occlusion_stop(&o);
            o.query = None;
            o.doubt(Doubt::PassEnded);
            self.occ.open = Some(o);
        }
    }

    /// A draw of the title is about to be recorded in the current rendering instance (`trusted`:
    /// its depth test counts what the title's would): the open query begins with the first.
    pub(super) fn occlusion_draw(&mut self, trusted: bool) {
        let Some(mut o) = self.occ.open else { return };
        if !trusted {
            o.doubt(Doubt::Depth);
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

    /// Whether the depth test of a draw in the current rendering instance passes the samples the
    /// title's would: the whole of its depth target, with its sample count, and nothing (a clear,
    /// a reload, a copy from a view) still to be done to it.
    pub(super) fn occlusion_depth_trusted(&self, cp: &crate::gpu::cp::Cp) -> bool {
        let Some(t) = self.rendering.as_ref().and_then(|r| r.depth.as_ref()) else { return false };
        let same = draw::depth_surface(cp).is_some_and(|s| (s.width, s.height) == (t.width, t.height));
        // (PA_SC_AA_CONFIG: more than one sample is rendered as one.)
        same && draw::ctx_reg(cp, 0x28BE0) & 7 == 0 && !pending_for(&[t.key]) && !crate::gpu::images::with(|im| im.clears_pending(&[t.key]) || im.overwrites_pending(&[t.key]) || im.depth_feed_possible(&[t.key]))
    }

    /// The batch is closed: a query open across its end stays visible.
    pub(super) fn occlusion_batch_ends(&mut self) {
        if let Some(o) = self.occ.open.as_mut() {
            o.query = None;
            o.doubt(Doubt::Split);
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
    }
}
