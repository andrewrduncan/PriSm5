//! The VM manager's table: which guest ranges are mapped in the GPU VM, through which chunk BO,
//! and which are kept mapped only until earlier work completes. Pure logic: every kernel call goes
//! through [`Kernel`], so the rules are tested without a GPU (DESIGN.md §3.3).
//!
//! Rules (ARCH-SPEC §10 B3, §11 F2/F3, §12 F4):
//! - Events arrive in guestmem's sequence order, exactly once; each is applied at once and never
//!   waits for GPU work.
//! - `unmapping` makes no kernel call: the range stays mapped, as a tombstone, until the TicketSet
//!   of the work submitted before it completes (`retire`). The guest cannot observe the difference,
//!   and work that runs later than the console's would have does not fault.
//! - `mapped` over a tombstone replaces the GPU mapping at once (REPLACE): later work sees the new
//!   backing. The old chunk stays referenced until the tombstone's TicketSet, but its retirement no
//!   longer touches that VA.
//! - Backing is imported per section chunk (keyed by section and offset, never by VA) and shared
//!   by every mapping of it, so guest aliases cost nothing. A chunk is released when no live or
//!   retiring mapping references it.

use crate::sync::TicketSet;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The GPU VM's granule for va operations.
pub const PAGE: u64 = 4096;

/// A guest memory section (platform::sections::Sec, as a small number).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Section(pub u8);

/// One chunk of a section's offset space: `[index * chunk, (index + 1) * chunk)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkId {
    pub sec: Section,
    pub index: u64,
}

/// The kernel object behind an imported chunk.
pub type BoId = u64;

/// What the table asks of the kernel (real: libdrm on the shared device; tests: a page model).
pub trait Kernel {
    /// Imports section bytes `[off, off + len)` as one BO.
    fn import(&mut self, chunk: ChunkId, off: u64, len: u64) -> Result<BoId, String>;
    /// Frees a BO no mapping uses any longer.
    fn release(&mut self, bo: BoId);
    /// Maps `bo[bo_off..bo_off + len)` at `va`. `replace`: whatever is mapped there now is
    /// replaced in one operation (AMDGPU_VA_OP_REPLACE); otherwise the range must be unmapped.
    fn map(&mut self, bo: BoId, bo_off: u64, va: u64, len: u64, replace: bool) -> Result<(), String>;
    /// Unmaps whatever is mapped in `[va, va + len)` (AMDGPU_VA_OP_CLEAR: splits mappings).
    fn clear(&mut self, va: u64, len: u64) -> Result<(), String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// The guest maps it; the GPU VM maps it.
    Live,
    /// The guest unmapped it; the GPU VM keeps it until the TicketSet completes.
    Retiring(TicketSet),
    /// The guest maps it but the GPU VM does not (private memory, or an import or map failed).
    Unbacked,
}

#[derive(Clone, Copy, Debug)]
struct Iv {
    end: u64,
    state: State,
    /// Backing at the interval's start (section, offset); None for Unbacked.
    src: Option<(Section, u64)>,
}

struct Chunk {
    bo: BoId,
    /// Bytes of live and retiring mappings (and replaced tombstones) that use it.
    refs: u64,
}

/// Replaced tombstones: chunk bytes kept referenced until a TicketSet and
/// until the old VA is cleared or replaced. Retirement never clears the
/// orphan's VA itself (it may already have a different live mapping).
struct Orphan {
    va: u64,
    until: TicketSet,
    src: (Section, u64),
    len: u64,
}

/// Counters for `status()` and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub maps: u64,
    pub replaces: u64,
    pub clears: u64,
    pub imports: u64,
    pub releases: u64,
    pub failures: u64,
    /// A map arrived over a live range without its unmapping first (a protocol slip upstream;
    /// handled as a replace guarded by the current TicketSet).
    pub map_over_live: u64,
}

pub struct Table {
    chunk: u64,
    ivs: BTreeMap<u64, Iv>,
    /// Starts of Retiring intervals (kept in step with `ivs`).
    retiring: BTreeSet<u64>,
    chunks: HashMap<ChunkId, Chunk>,
    orphans: Vec<Orphan>,
    /// Ranges the kernel would not CLEAR after a remap to private memory or a failed map: they
    /// may still show their old pages. `retire` tries again on the parts no mapping covers.
    reclear: Vec<(u64, u64)>,
    // Register pairs cluster on a few pages. Keep positive proofs only.
    unique_pages: [Option<u64>; 16],
    // Last mapping of each MiB of section backing. A temporary alias may
    // write bytes without touching the watched VA and disappear between scans.
    map_serial: u64,
    backing_maps: HashMap<(Section, u64), u64>,
    stats: Stats,
}

impl Table {
    /// `chunk`: bytes of section offset space per imported BO (a multiple of PAGE).
    pub fn new(chunk: u64) -> Table {
        assert!(chunk >= PAGE && chunk % PAGE == 0, "chunk must be a multiple of {PAGE}");
        Table { chunk, map_serial: 0, backing_maps: HashMap::new(), unique_pages: [None; 16], ivs: BTreeMap::new(), retiring: BTreeSet::new(), chunks: HashMap::new(), orphans: Vec::new(), reclear: Vec::new(), stats: Stats::default() }
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Bytes of guest VA mapped (live or retiring), and distinct section bytes behind them: what
    /// the imported chunks pin beyond the latter is the cost of whole-chunk imports (DESIGN Q1).
    pub fn backing_bytes(&self) -> (u64, u64) {
        let mut va = 0;
        let mut ranges: Vec<(u32, u64, u64)> = Vec::new();
        for (&s, iv) in &self.ivs {
            if let Some((sec, off)) = iv.src {
                va += iv.end - s;
                ranges.push((sec.0 as u32, off, off + (iv.end - s)));
            }
        }
        ranges.sort_unstable();
        let (mut used, mut cur): (u64, Option<(u32, u64, u64)>) = (0, None);
        for (sec, a, e) in ranges {
            match cur {
                Some((cs, ca, ce)) if cs == sec && a <= ce => cur = Some((cs, ca, ce.max(e))),
                _ => {
                    if let Some((_, ca, ce)) = cur {
                        used += ce - ca;
                    }
                    cur = Some((sec, a, e));
                }
            }
        }
        if let Some((_, ca, ce)) = cur {
            used += ce - ca;
        }
        (va, used)
    }

    /// True when the whole range is mapped live on the GPU.
    pub fn gpu_live(&self, va: u64, len: u64) -> bool {
        let Some(end) = va.checked_add(len).filter(|&end| end > va) else {
            return false;
        };
        let mut at = va;
        let first = self.ivs.range(..=va).next_back().filter(|(_, iv)| iv.end > va).map(|(&s, _)| s).unwrap_or(va);
        for (&s, iv) in self.ivs.range(first..end) {
            if s > at || iv.state != State::Live {
                return false;
            }
            at = iv.end;
            if at >= end {
                return true;
            }
        }
        false
    }

    /// A whole-page proof also covers later subranges until a map or unmap.
    /// Retirement only removes possible aliases. Failed clears remain a veto.
    pub(crate) fn unique_load_source(&mut self, va: u64, len: u64) -> bool {
        let page = va / PAGE;
        if len == 0 || len > PAGE - va % PAGE || !self.reclear.is_empty() {
            return self.unaliased(va, len);
        }
        let slot = page as usize % self.unique_pages.len();
        if self.unique_pages[slot] == Some(page) { return true; }
        if !self.unaliased(page * PAGE, PAGE) { return false; }
        self.unique_pages[slot] = Some(page);
        true
    }

    /// Whether a live range has one backing interval and no other GPU view of its bytes.
    /// A retiring mapping can still be used by an already submitted writer.
    pub(crate) fn unaliased(&self, va: u64, len: u64) -> bool {
        let Some(end) = va.checked_add(len).filter(|&end| end > va) else { return false };
        let Some((&base, iv)) = self.ivs.range(..=va).next_back() else { return false };
        if end > iv.end || iv.state != State::Live || !self.reclear.is_empty() {
            return false;
        }
        let Some((section, offset)) = iv.src else { return false };
        let start = offset + (va - base);
        let overlaps = |(other, at), size| other == section && at < start + len && start < at + size;
        !self.ivs.iter().any(|(&a, iv)| {
            a != base && iv.src.is_some_and(|src| overlaps(src, iv.end - a))
        }) && !self.orphans.iter().any(|old| overlaps(old.src, old.len))
    }

    /// A serial from the same locked snapshot as the uniqueness proof. Any
    /// map of these bytes advances it, including a remap at the original VA.
    pub(crate) fn shadow_generation(&self, va: u64, len: u64) -> Option<u64> {
        let end = va.checked_add(len)?;
        if len == 0 || !self.reclear.is_empty() { return None; }
        let (&base, iv) = self.ivs.range(..=va).next_back()?;
        let (section, offset) = iv.src?;
        let start = offset.checked_add(va - base)?;
        let last = start.checked_add(len - 1)?;
        // The VM splits even a single mapping at every imported BO boundary.
        // Require continuous guest and section offsets across those splits.
        let mut next = base;
        for (&a, part) in self.ivs.range(base..end) {
            if a != next || part.state != State::Live
                || part.src != Some((section, offset.checked_add(a - base)?))
            {
                return None;
            }
            next = part.end;
        }
        if next < end { return None; }
        let overlaps = |(other, at): (Section, u64), size: u64| other == section && at <= last && start < at.saturating_add(size);
        if self.ivs.iter().any(|(&a, part)| {
            (a < base || a >= end) && part.src.is_some_and(|src| overlaps(src, part.end - a))
        }) || self.orphans.iter().any(|old| overlaps(old.src, old.len)) {
            return None;
        }
        let mut serial = 0;
        for mb in (start >> 20)..=(last >> 20) {
            serial = serial.max(*self.backing_maps.get(&(section, mb))?);
        }
        Some(serial)
    }

    /// Resolves each byte of each span to the live imported BOs that back it.
    /// Adjacent guest intervals can refer to different sections or alias the same BO.
    pub(super) fn live_bos(&self, spans: &[(u64, u64)]) -> Result<BTreeSet<BoId>, String> {
        let mut bos = BTreeSet::new();
        for &(va, len) in spans {
            let end = va.checked_add(len).ok_or("native BO span overflows")?;
            if len == 0 {
                continue;
            }
            let first = self.ivs.range(..=va).next_back()
                .filter(|(_, iv)| iv.end > va).map_or(va, |(&start, _)| start);
            let mut at = va;
            for (&start, iv) in self.ivs.range(first..end) {
                if start > at || iv.state != State::Live {
                    break;
                }
                let (sec, base) = iv.src.ok_or("live native BO interval has no backing")?;
                let stop = end.min(iv.end);
                let offset = base + (at - start);
                for index in offset / self.chunk..=(offset + (stop - at) - 1) / self.chunk {
                    let chunk = self.chunks.get(&ChunkId { sec, index })
                        .ok_or("live native BO interval has no imported chunk")?;
                    bos.insert(chunk.bo);
                }
                at = stop;
            }
            if at != end {
                return Err(format!("native BO span {va:#x}+{len:#x} is not live at {at:#x}"));
            }
        }
        Ok(bos)
    }

    /// Guest-mapped ranges the GPU cannot reach, within `[va, va + len)`.
    pub fn unbacked_in(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        let end = va + len;
        let first = self.ivs.range(..=va).next_back().filter(|(_, iv)| iv.end > va).map(|(&s, _)| s).unwrap_or(va);
        self.ivs.range(first..end).filter(|(_, iv)| iv.state == State::Unbacked).map(|(&s, iv)| (s.max(va), iv.end.min(end))).collect()
    }

    /// Whether no byte of `[va, va + len)` is mapped by the guest, in the GPU VM or not.
    pub fn empty(&self, va: u64, len: u64) -> bool {
        let Some(end) = va.checked_add(len).filter(|&end| end > va) else { return false };
        self.ivs.range(..end).next_back().is_none_or(|(_, iv)| iv.end <= va)
    }

    /// The chunks section bytes `[off, off + len)` need that are not imported yet.
    pub fn missing(&self, sec: Section, off: u64, len: u64) -> Vec<ChunkId> {
        let mut out = Vec::new();
        if len == 0 {
            return out;
        }
        let (first, last) = (off / self.chunk, (off + len - 1) / self.chunk);
        for index in first..=last {
            let id = ChunkId { sec, index };
            if !self.chunks.contains_key(&id) {
                out.push(id);
            }
        }
        out
    }

    pub fn chunk_size(&self) -> u64 {
        self.chunk
    }

    fn chunk_of(&self, sec: Section, off: u64) -> ChunkId {
        ChunkId { sec, index: off / self.chunk }
    }

    /// Adds (`add`) or drops the chunk references of section bytes `[off, off + len)`; drops
    /// release a chunk whose count reaches zero.
    fn refs(&mut self, k: &mut impl Kernel, sec: Section, mut off: u64, len: u64, add: bool) {
        let end = off + len;
        while off < end {
            let id = self.chunk_of(sec, off);
            let piece = ((id.index + 1) * self.chunk).min(end) - off;
            let c = self.chunks.get_mut(&id).expect("reference to a chunk not imported");
            if add {
                c.refs += piece;
            } else {
                c.refs -= piece;
                if c.refs == 0 {
                    let bo = c.bo;
                    self.chunks.remove(&id);
                    k.release(bo);
                    self.stats.releases += 1;
                }
            }
            off += piece;
        }
    }

    fn insert(&mut self, start: u64, iv: Iv) {
        debug_assert!(start < iv.end);
        if matches!(iv.state, State::Retiring(_)) {
            self.retiring.insert(start);
        }
        self.ivs.insert(start, iv);
    }

    fn remove(&mut self, start: u64) -> Iv {
        let iv = self.ivs.remove(&start).expect("interval");
        self.retiring.remove(&start);
        iv
    }

    /// Splits the interval holding `at` (if any starts before it) so that `at` is a boundary.
    fn split_at(&mut self, at: u64) {
        let Some((&s, &iv)) = self.ivs.range(..at).next_back() else { return };
        if iv.end <= at {
            return;
        }
        let left = Iv { end: at, ..iv };
        let right = Iv { src: iv.src.map(|(sec, off)| (sec, off + (at - s))), ..iv };
        self.remove(s);
        self.insert(s, left);
        self.insert(at, right);
    }

    /// Removes and returns the intervals inside `[va, end)`, splitting at both edges.
    fn carve(&mut self, va: u64, end: u64) -> Vec<(u64, Iv)> {
        self.split_at(va);
        self.split_at(end);
        let starts: Vec<u64> = self.ivs.range(va..end).map(|(&s, _)| s).collect();
        starts.into_iter().map(|s| (s, self.remove(s))).collect()
    }

    /// The guest mapped `[va, va + len)`, backed by section bytes at `src` (None: host-private
    /// memory the GPU VM cannot map through a section). `now` is the TicketSet of the work
    /// submitted so far, which guards a live range this map lands on (`map_over_live`).
    /// Returns the bytes left unbacked by a failed import or map (the guest call still succeeds;
    /// the range is recorded as unreachable by the GPU).
    pub fn mapped(&mut self, k: &mut impl Kernel, va: u64, len: u64, src: Option<(Section, u64)>, now: &TicketSet) -> u64 {
        self.unique_pages.fill(None);
        assert!(va % PAGE == 0 && len % PAGE == 0 && len > 0, "unaligned mapping {va:#x}+{len:#x}");
        if let Some((section, off)) = src {
            assert!(off % PAGE == 0, "unaligned backing offset {off:#x}");
            self.map_serial += 1;
            for mb in (off >> 20)..=((off + len - 1) >> 20) {
                self.backing_maps.insert((section, mb), self.map_serial);
            }
        }
        let end = va + len;
        // 1. What is there now: tombstones (and live ranges, which should not be) become orphans.
        let mut occupied: Vec<(u64, u64)> = Vec::new();
        for (s, iv) in self.carve(va, end) {
            let until = match iv.state {
                State::Unbacked => continue,
                State::Live => {
                    self.stats.map_over_live += 1;
                    *now
                }
                State::Retiring(u) => u,
            };
            occupied.push((s, iv.end));
            self.orphans.push(Orphan { va: s, until, src: iv.src.expect("mapped interval has backing"), len: iv.end - s });
        }
        // (A range a failed CLEAR left may still map old pages: mapping there must replace them.)
        occupied.extend(self.reclear.iter().filter(|&&(s, e)| s < end && va < e).map(|&(s, e)| (s.max(va), e.min(end))));
        let overlaps = |a: u64, b: u64| occupied.iter().any(|&(s, e)| s < b && a < e);
        let mut unbacked = 0;
        let Some((sec, off0)) = src else {
            for &(s, e) in &occupied {
                if !self.clear(k, s, e - s) {
                    self.reclear.push((s, e));
                }
            }
            self.insert(va, Iv { end, state: State::Unbacked, src: None });
            return len;
        };
        // 2. Map chunk by chunk: one BO piece per chunk the backing crosses.
        let mut at = va;
        while at < end {
            let off = off0 + (at - va);
            let id = self.chunk_of(sec, off);
            let base = id.index * self.chunk;
            let piece = (base + self.chunk - off).min(end - at);
            let replace = overlaps(at, at + piece);
            let mapped = self.ensure_chunk(k, id).and_then(|bo| k.map(bo, off - base, at, piece, replace));
            match mapped {
                Ok(()) => {
                    if replace {
                        self.stats.replaces += 1;
                    } else {
                        self.stats.maps += 1;
                    }
                    self.insert(at, Iv { end: at + piece, state: State::Live, src: Some((sec, off)) });
                    self.refs(k, sec, off, piece, true);
                }
                Err(_) => {
                    self.stats.failures += 1;
                    if replace {
                        // The old backing must not stay visible at a range the guest remapped.
                        if !self.clear(k, at, piece) {
                            self.reclear.push((at, at + piece));
                        }
                    }
                    self.insert(at, Iv { end: at + piece, state: State::Unbacked, src: None });
                    // A chunk imported for this piece alone has no references: release it.
                    if let Some(c) = self.chunks.get(&id).filter(|c| c.refs == 0) {
                        let bo = c.bo;
                        self.chunks.remove(&id);
                        k.release(bo);
                        self.stats.releases += 1;
                    }
                    unbacked += piece;
                }
            }
            at += piece;
        }
        unbacked
    }

    fn ensure_chunk(&mut self, k: &mut impl Kernel, id: ChunkId) -> Result<BoId, String> {
        if let Some(c) = self.chunks.get(&id) {
            return Ok(c.bo);
        }
        let bo = k.import(id, id.index * self.chunk, self.chunk)?;
        self.stats.imports += 1;
        self.chunks.insert(id, Chunk { bo, refs: 0 });
        Ok(bo)
    }

    /// False if the kernel refused: the range may still map its old pages.
    fn clear(&mut self, k: &mut impl Kernel, va: u64, len: u64) -> bool {
        self.stats.clears += 1;
        let ok = k.clear(va, len).is_ok();
        if !ok {
            self.stats.failures += 1;
        }
        ok
    }

    /// The guest is unmapping `[va, va + len)`: live parts become tombstones guarded by `now`
    /// (the work submitted so far). No kernel call.
    pub fn unmapping(&mut self, va: u64, len: u64, now: &TicketSet) {
        self.unique_pages.fill(None);
        let end = va + len;
        for (s, iv) in self.carve(va, end) {
            match iv.state {
                State::Live => self.insert(s, Iv { state: State::Retiring(*now), ..iv }),
                State::Retiring(u) => self.insert(s, Iv { state: State::Retiring(u.join(now)), ..iv }),
                State::Unbacked => {}
            }
        }
    }

    /// Retires what `completed` (the completed point of every queue) allows: tombstones are
    /// unmapped from the GPU VM, orphaned chunk references dropped, unused chunks released.
    /// Returns the number of tombstones retired.
    pub fn retire(&mut self, k: &mut impl Kernel, completed: &TicketSet) -> usize {
        let due: Vec<u64> = self
            .retiring
            .iter()
            .copied()
            .filter(|s| matches!(self.ivs[s].state, State::Retiring(u) if u.done_by(completed)))
            .collect();
        self.retry_clears(k);
        let mut retired = 0;
        for &s in &due {
            // A tombstone the kernel would not unmap may still be read through: it keeps its chunk
            // references and is tried again at the next retire.
            if !self.clear(k, s, self.ivs[&s].end - s) {
                continue;
            }
            let iv = self.remove(s);
            let (sec, off) = iv.src.expect("retiring interval has backing");
            self.refs(k, sec, off, iv.end - s, false);
            retired += 1;
        }
        let mut i = 0;
        while i < self.orphans.len() {
            let o = &self.orphans[i];
            let stale = self.reclear.iter().any(|&(a, e)| a < o.va + o.len && o.va < e);
            if o.until.done_by(completed) && !stale {
                let o = self.orphans.swap_remove(i);
                self.refs(k, o.src.0, o.src.1, o.len, false);
            } else {
                i += 1;
            }
        }
        retired
    }

    /// CLEARs again what is left of the ranges a CLEAR failed on: only parts no live or retiring
    /// interval covers now (a later map there replaced the old pages anyway).
    fn retry_clears(&mut self, k: &mut impl Kernel) {
        for (a, e) in std::mem::take(&mut self.reclear) {
            let mut gaps = Vec::new();
            let mut at = a;
            let first = self.ivs.range(..a).next_back().filter(|(_, iv)| iv.end > a).map(|(&s, _)| s).unwrap_or(a);
            for (&s, iv) in self.ivs.range(first..e) {
                if iv.state == State::Unbacked {
                    continue;
                }
                if s > at {
                    gaps.push((at, s.min(e)));
                }
                at = at.max(iv.end);
            }
            if at < e {
                gaps.push((at, e));
            }
            for (x, y) in gaps {
                if !self.clear(k, x, y - x) {
                    self.reclear.push((x, y));
                }
            }
        }
    }

    /// Ranges a failed CLEAR left possibly showing old pages (bytes), for `status()`.
    pub fn stale_bytes(&self) -> u64 {
        self.reclear.iter().map(|(a, e)| e - a).sum()
    }

    /// The earliest point at which `retire` has something to do (the join of every pending
    /// TicketSet), or None when nothing is pending.
    pub fn pending(&self) -> Option<TicketSet> {
        let mut any = false;
        let mut all = TicketSet::EMPTY;
        for s in &self.retiring {
            if let State::Retiring(u) = self.ivs[s].state {
                all = all.join(&u);
                any = true;
            }
        }
        for o in &self.orphans {
            all = all.join(&o.until);
            any = true;
        }
        any.then_some(all)
    }

    /// Checks the table's own invariants (tests and DS_NATIVE_CHECK): intervals disjoint and
    /// ordered, the retiring index in step, chunk counts equal to the bytes that reference them.
    pub fn check(&self) -> Result<(), String> {
        let mut prev = 0;
        let mut want: HashMap<ChunkId, u64> = HashMap::new();
        let mut count = |sec: Section, mut off: u64, len: u64| {
            let end = off + len;
            while off < end {
                let id = self.chunk_of(sec, off);
                let piece = ((id.index + 1) * self.chunk).min(end) - off;
                *want.entry(id).or_default() += piece;
                off += piece;
            }
        };
        for (&s, iv) in &self.ivs {
            if s < prev || iv.end <= s {
                return Err(format!("interval {s:#x}..{:#x} overlaps or is empty (previous end {prev:#x})", iv.end));
            }
            prev = iv.end;
            let r = matches!(iv.state, State::Retiring(_));
            if r != self.retiring.contains(&s) {
                return Err(format!("retiring index out of step at {s:#x}"));
            }
            match (iv.state, iv.src) {
                (State::Unbacked, None) => {}
                (State::Unbacked, Some(_)) => return Err(format!("unbacked interval {s:#x} has backing")),
                (_, None) => return Err(format!("mapped interval {s:#x} has no backing")),
                (_, Some((sec, off))) => count(sec, off, iv.end - s),
            }
        }
        for o in &self.orphans {
            count(o.src.0, o.src.1, o.len);
        }
        if want.len() != self.chunks.len() {
            return Err(format!("{} chunks imported, {} referenced", self.chunks.len(), want.len()));
        }
        for (id, c) in &self.chunks {
            if want.get(id) != Some(&c.refs) {
                return Err(format!("chunk {id:?} counts {} bytes, {:?} referenced", c.refs, want.get(id)));
            }
        }
        Ok(())
    }

    /// What the GPU VM should hold at a page: (chunk, offset in it), for tests against a model.
    #[cfg(test)]
    fn expect_page(&self, va: u64) -> Option<(BoId, u64)> {
        let (&s, iv) = self.ivs.range(..=va).next_back()?;
        if iv.end <= va || iv.state == State::Unbacked {
            return None;
        }
        let (sec, off) = iv.src?;
        let off = off + (va - s);
        let id = self.chunk_of(sec, off);
        Some((self.chunks[&id].bo, off - id.index * self.chunk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::{QueueId, Ticket};

    /// The GPU VM as pages, enforcing the kernel's rules: MAP needs an empty range, REPLACE and
    /// CLEAR take anything; a BO may be released only when no page uses it.
    #[derive(Default)]
    struct FakeVm {
        pages: BTreeMap<u64, (BoId, u64)>,
        bos: HashMap<BoId, (ChunkId, u64)>,
        next: BoId,
        fail_import: bool,
        fail_map_at: Option<u64>,
        fail_clear: bool,
    }

    impl Kernel for FakeVm {
        fn import(&mut self, chunk: ChunkId, _off: u64, len: u64) -> Result<BoId, String> {
            if self.fail_import {
                return Err("import refused".into());
            }
            self.next += 1;
            self.bos.insert(self.next, (chunk, len));
            Ok(self.next)
        }
        fn release(&mut self, bo: BoId) {
            assert!(self.bos.remove(&bo).is_some(), "release of unknown bo {bo}");
            assert!(!self.pages.values().any(|p| p.0 == bo), "bo {bo} released while mapped");
        }
        fn map(&mut self, bo: BoId, bo_off: u64, va: u64, len: u64, replace: bool) -> Result<(), String> {
            if self.fail_map_at.is_some_and(|f| f >= va && f < va + len) {
                return Err("map refused".into());
            }
            let (_, size) = self.bos[&bo];
            assert!(bo_off + len <= size, "map past the bo");
            if !replace && self.pages.range(va..va + len).next().is_some() {
                return Err(format!("MAP over a mapped range at {va:#x}"));
            }
            for p in (0..len).step_by(PAGE as usize) {
                self.pages.insert(va + p, (bo, bo_off + p));
            }
            Ok(())
        }
        fn clear(&mut self, va: u64, len: u64) -> Result<(), String> {
            if self.fail_clear {
                return Err("injected".into());
            }
            let keys: Vec<u64> = self.pages.range(va..va + len).map(|(&k, _)| k).collect();
            for k in keys {
                self.pages.remove(&k);
            }
            Ok(())
        }
    }

    fn agree(t: &Table, k: &FakeVm) {
        t.check().unwrap();
        for (&va, &p) in &k.pages {
            assert_eq!(t.expect_page(va), Some(p), "GPU page {va:#x} not what the table says");
        }
        for (&s, iv) in &t.ivs {
            if iv.state != State::Unbacked {
                for va in (s..iv.end).step_by(PAGE as usize) {
                    assert!(k.pages.contains_key(&va), "table maps {va:#x}, GPU does not");
                }
            }
        }
    }

    const MB: u64 = 1 << 20;
    const D: Section = Section(0);

    fn ts(q: u8, seq: u64) -> TicketSet {
        let mut t = TicketSet::EMPTY;
        t.add(Ticket { queue: QueueId(q), seq });
        t
    }

    #[test]
    fn map_crossing_chunks_and_alias() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let now = TicketSet::EMPTY;
        // 6 MiB from section offset 3 MiB: crosses chunks 0, 1 and 2.
        assert_eq!(t.mapped(&mut k, 0x10_0000_0000, 6 * MB, Some((D, 3 * MB)), &now), 0);
        assert_eq!(t.stats().imports, 3);
        assert_eq!(t.stats().maps, 3);
        // An alias of the same bytes at another VA: no new import.
        assert_eq!(t.mapped(&mut k, 0x20_0000_0000, MB, Some((D, 4 * MB)), &now), 0);
        assert_eq!(t.stats().imports, 3);
        assert!(t.gpu_live(0x10_0000_0000, 6 * MB) && t.gpu_live(0x20_0000_0000, MB));
        assert!(!t.gpu_live(0x10_0000_0000, 7 * MB));
        assert!(!t.gpu_live(u64::MAX - 3, 8));
        assert!(!t.gpu_live(0x10_0000_0000, 0));
        agree(&t, &k);
    }

    #[test]
    fn larger_imports_coalesce_bos_without_changing_alias_or_retire_order() {
        let base = 0x10_0000_0000;
        let alias = 0x20_0000_0000;
        let offsets = [0, 32 * MB, 64 * MB, 256 * MB - PAGE, 256 * MB];
        for (chunk, expected_bos) in [(32 * MB, 5), (256 * MB, 2)] {
            let (mut table, mut kernel) = (Table::new(chunk), FakeVm::default());
            for (page, offset) in offsets.into_iter().enumerate() {
                assert_eq!(table.mapped(&mut kernel, base + page as u64 * PAGE, PAGE,
                    Some((D, offset)), &TicketSet::EMPTY), 0);
            }
            assert_eq!(table.mapped(&mut kernel, alias, PAGE, Some((D, offsets[2])), &TicketSet::EMPTY), 0);
            assert_eq!(table.live_bos(&[(base, 5 * PAGE), (alias, PAGE)]).unwrap().len(), expected_bos);
            assert_eq!(table.expect_page(base + 2 * PAGE), table.expect_page(alias));
            let use_through = ts(1, 7);
            table.unmapping(base, 5 * PAGE, &use_through);
            assert_eq!(table.retire(&mut kernel, &ts(1, 6)), 0);
            assert_eq!(kernel.bos.len(), expected_bos);
            assert!(table.retire(&mut kernel, &use_through) > 0);
            assert_eq!(kernel.bos.len(), 1);
            assert!(table.gpu_live(alias, PAGE));
            agree(&table, &kernel);
        }
    }

    #[test]
    fn descriptor_page_matches_exact_word_checks_through_alias_and_remap() {
        let (mut t, mut k) = (Table::new(4 * PAGE), FakeVm::default());
        let (base, alias, now) = (0x10_0000_0000, 0x20_0000_0000, TicketSet::EMPTY);
        let check = |t: &mut Table| {
            // Last V# on the page and one crossing the boundary, plus a
            // misaligned word which takes the exact interval fallback.
            for offset in [0, 4, 8, 12, 14, 16, 20, 24, 28] {
                let va = base + PAGE - 16 + offset;
                let exact = t.unaliased(va, 4);
                assert_eq!(t.unique_load_source(va, 4), exact);
            }
        };
        t.mapped(&mut k, base, 2 * PAGE, Some((D, 0)), &now);
        check(&mut t);
        t.mapped(&mut k, alias, PAGE, Some((D, PAGE)), &now);
        check(&mut t);
        t.unmapping(alias, PAGE, &now);
        check(&mut t);
        t.retire(&mut k, &now);
        check(&mut t);
        t.mapped(&mut k, base, PAGE, Some((D, PAGE)), &now);
        check(&mut t);
    }

    #[test]
    fn load_source_cache_respects_page_boundaries_remaps_and_retirement() {
        let (mut t, mut k) = (Table::new(4 * PAGE), FakeVm::default());
        let (base, alias, now) = (0x10_0000_0000, 0x20_0000_0000, TicketSet::EMPTY);
        t.mapped(&mut k, base, PAGE, Some((D, 0)), &now);
        assert!(t.unique_load_source(base, 8));
        assert!(t.unique_load_source(base + 8, 8));
        assert!(!t.unique_load_source(base + PAGE - 4, 8));
        t.mapped(&mut k, alias, PAGE, Some((D, 0)), &now);
        assert!(!t.unique_load_source(base, 8));
        t.unmapping(alias, PAGE, &now);
        assert!(!t.unique_load_source(base, 8));
        t.retire(&mut k, &now);
        assert!(t.unique_load_source(base, 8));
        t.unmapping(base, PAGE, &now);
        assert!(!t.unique_load_source(base, 8));
    }

    #[test]
    fn shadow_stamp_survives_unrelated_maps_but_not_a_short_lived_alias() {
        let (mut t, mut k) = (Table::new(4 * PAGE), FakeVm::default());
        let base = 0x10_0000_0000;
        let other = 0x20_0000_0000;
        let now = TicketSet::EMPTY;
        t.mapped(&mut k, base, 2 * PAGE, Some((D, (1 << 20) - PAGE)), &now);
        let old = t.shadow_generation(base, 2 * PAGE).unwrap();
        t.mapped(&mut k, other, PAGE, Some((D, 3 << 20)), &now);
        assert_eq!(t.shadow_generation(base, 2 * PAGE), Some(old));
        t.mapped(&mut k, other + PAGE, PAGE, Some((D, 1 << 20)), &now);
        assert_eq!(t.shadow_generation(base, 2 * PAGE), None);
        t.unmapping(other + PAGE, PAGE, &now);
        assert_eq!(t.shadow_generation(base, 2 * PAGE), None);
        t.retire(&mut k, &now);
        assert!(t.shadow_generation(base, 2 * PAGE).unwrap() > old);
        assert_eq!(t.shadow_generation(base, 3 * PAGE), None);
        t.mapped(&mut k, base + 2 * PAGE, PAGE, Some((D, 5 * MB)), &now);
        assert_eq!(t.shadow_generation(base, 3 * PAGE), None);
        t.unmapping(base + PAGE, PAGE, &now);
        assert_eq!(t.shadow_generation(base, 2 * PAGE), None);
    }

    #[test]
    fn label_alias_guard_includes_retiring_mappings() {
        let (mut t, mut k) = (Table::new(4 * PAGE), FakeVm::default());
        let base = 0x10_0000_0000;
        let alias = 0x20_0000_0000;
        let now = TicketSet::EMPTY;
        assert_eq!(t.mapped(&mut k, base, PAGE, Some((D, 0)), &now), 0);
        assert!(t.unaliased(base + 4, 4));
        assert_eq!(t.mapped(&mut k, alias, PAGE, Some((D, 0)), &now), 0);
        assert!(!t.unaliased(base + 4, 4));
        t.unmapping(alias, PAGE, &now);
        assert!(!t.unaliased(base + 4, 4));
        t.retire(&mut k, &now);
        assert!(t.unaliased(base + 4, 4));
    }

    #[test]
    fn live_bos_selects_physical_chunks_and_rejects_non_live_bytes() {
        let (mut t, mut k) = (Table::new(4 * PAGE), FakeVm::default());
        let now = TicketSet::EMPTY;
        let base = 0x10_0000_0000;
        let alias = 0x20_0000_0000;
        assert_eq!(t.mapped(&mut k, base, 7 * PAGE, Some((D, 3 * PAGE)), &now), 0);
        assert_eq!(t.mapped(&mut k, alias, PAGE, Some((D, 4 * PAGE)), &now), 0);
        assert_eq!(t.mapped(&mut k, alias + PAGE, PAGE, None, &now), PAGE);

        // Cross a chunk at a non-aligned byte, deduplicate the aliased second chunk,
        // and omit the third imported chunk touched by neither span.
        assert_eq!(t.live_bos(&[(base + PAGE - 1, 2), (alias + 1, 1)]).unwrap(),
            BTreeSet::from([1, 2]));
        assert!(t.live_bos(&[(base - 1, 2)]).is_err());
        assert!(t.live_bos(&[(base + 7 * PAGE - 1, 2)]).is_err());
        assert!(t.live_bos(&[(alias + PAGE - 1, 2)]).is_err());
        assert!(t.live_bos(&[(u64::MAX, 2)]).is_err());
        assert!(t.live_bos(&[(u64::MAX, 0)]).unwrap().is_empty());

        t.unmapping(base + PAGE, PAGE, &ts(1, 7));
        assert!(t.live_bos(&[(base + PAGE - 1, 2)]).is_err());
        assert_eq!(t.live_bos(&[(alias, PAGE)]).unwrap(), BTreeSet::from([2]));
    }

    #[test]
    fn unmap_keeps_mapping_until_ticket() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        t.mapped(&mut k, 0x10_0000_0000, 8 * MB, Some((D, 0)), &TicketSet::EMPTY);
        // GTA-style partial unmap of the middle of a larger map, with work in flight.
        t.unmapping(0x10_0020_0000, 2 * MB, &ts(1, 7));
        agree(&t, &k);
        assert!(k.pages.contains_key(&0x10_0020_0000), "unmapped too early");
        assert_eq!(t.retire(&mut k, &ts(1, 6)), 0);
        assert!(k.pages.contains_key(&0x10_0020_0000));
        assert_eq!(t.retire(&mut k, &ts(1, 7)), 1);
        assert!(!k.pages.contains_key(&0x10_0020_0000));
        assert!(k.pages.contains_key(&0x10_001f_f000) && k.pages.contains_key(&0x10_0040_0000));
        assert_eq!(t.stats().releases, 0, "chunks still used by the rest");
        agree(&t, &k);
        t.unmapping(0x10_0000_0000, 8 * MB, &ts(1, 9));
        t.retire(&mut k, &ts(1, 9));
        assert!(k.pages.is_empty() && k.bos.is_empty());
        assert!(t.pending().is_none());
        agree(&t, &k);
    }

    #[test]
    fn failed_clear_keeps_the_tombstone_and_its_chunk() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        t.mapped(&mut k, 0x10_0000_0000, MB, Some((D, 0)), &TicketSet::EMPTY);
        t.unmapping(0x10_0000_0000, MB, &ts(1, 3));
        k.fail_clear = true;
        assert_eq!(t.retire(&mut k, &ts(1, 3)), 0);
        assert!(k.pages.contains_key(&0x10_0000_0000) && !k.bos.is_empty(), "chunk released under a live GPU mapping");
        assert!(t.pending().is_some(), "tombstone dropped");
        agree(&t, &k);
        k.fail_clear = false;
        assert_eq!(t.retire(&mut k, &ts(1, 3)), 1);
        assert!(k.pages.is_empty() && k.bos.is_empty());
        agree(&t, &k);
    }

    #[test]
    fn failed_clear_on_remap_is_retried_where_nothing_maps() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let a = 0x10_0000_0000;
        t.mapped(&mut k, a, 2 * MB, Some((D, 0)), &TicketSet::EMPTY);
        t.unmapping(a, 2 * MB, &ts(1, 1));
        // Remapped as private memory while the kernel refuses CLEARs: the old pages stay.
        k.fail_clear = true;
        assert_eq!(t.mapped(&mut k, a, 2 * MB, None, &TicketSet::EMPTY), 2 * MB);
        assert_eq!(t.stale_bytes(), 2 * MB);
        // Even after every old GPU ticket completes, persistent CLEAR failure
        // leaves the old BO mapped. Its reference must survive another retire.
        t.retire(&mut k, &ts(1, 1));
        assert_eq!(t.stale_bytes(), 2 * MB);
        assert_eq!(k.bos.len(), 1);
        assert!(k.pages.contains_key(&a));
        // The second MiB gets a real mapping meanwhile; the retry must leave it alone.
        // Keep refusing CLEAR: only the still stale first MiB keeps the old chunk.
        t.mapped(&mut k, a + MB, MB, Some((D, 8 * MB)), &TicketSet::EMPTY);
        t.retire(&mut k, &ts(1, 1));
        assert_eq!(t.stale_bytes(), MB);
        assert_eq!(k.bos.len(), 2);
        k.fail_clear = false;
        t.retire(&mut k, &ts(1, 1));
        assert_eq!(t.stale_bytes(), 0);
        assert!(!k.pages.contains_key(&a), "stale page still mapped");
        assert!(k.pages.contains_key(&(a + MB)), "retry cleared a live mapping");
        assert_eq!(k.bos.len(), 1);
        agree(&t, &k);
    }

    #[test]
    fn remap_replaces_at_once_and_old_retirement_keeps_new_mapping() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let va = 0x10_0000_0000;
        t.mapped(&mut k, va, 4 * MB, Some((D, 0)), &TicketSet::EMPTY);
        t.unmapping(va, 4 * MB, &ts(0, 3));
        // Remap the first MiB elsewhere in the section before ticket 3 completes.
        t.mapped(&mut k, va, MB, Some((D, 16 * MB)), &ts(0, 3));
        assert_eq!(t.stats().replaces, 1);
        let new_bo = t.expect_page(va).unwrap().0;
        assert_eq!(k.pages[&va].0, new_bo, "later work must see the new mapping");
        agree(&t, &k);
        t.retire(&mut k, &ts(0, 3));
        assert_eq!(k.pages[&va].0, new_bo, "retiring the old mapping removed the new one");
        assert!(!k.pages.contains_key(&(va + MB)));
        assert_eq!(k.bos.len(), 1, "old chunk released once its ticket passed");
        agree(&t, &k);
    }

    #[test]
    fn orphan_keeps_chunk_alive() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let va = 0x10_0000_0000;
        t.mapped(&mut k, va, MB, Some((D, 0)), &TicketSet::EMPTY);
        t.unmapping(va, MB, &ts(2, 5));
        t.mapped(&mut k, va, MB, Some((D, 8 * MB)), &ts(2, 5));
        // The old chunk (index 0) is now referenced only by the orphan.
        assert_eq!(k.bos.len(), 2);
        t.retire(&mut k, &ts(2, 4));
        assert_eq!(k.bos.len(), 2);
        t.retire(&mut k, &ts(2, 5));
        assert_eq!(k.bos.len(), 1);
        agree(&t, &k);
    }

    #[test]
    fn map_over_live_is_a_guarded_replace() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let va = 0x10_0000_0000;
        t.mapped(&mut k, va, 2 * MB, Some((D, 0)), &TicketSet::EMPTY);
        t.mapped(&mut k, va + MB, 2 * MB, Some((D, 8 * MB)), &ts(0, 1));
        assert_eq!(t.stats().map_over_live, 1);
        agree(&t, &k);
        t.retire(&mut k, &ts(0, 1));
        agree(&t, &k);
    }

    #[test]
    fn private_memory_and_failures_are_unbacked() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let va = 0x10_0000_0000;
        assert_eq!(t.mapped(&mut k, va, MB, None, &TicketSet::EMPTY), MB);
        assert_eq!(t.unbacked_in(va - PAGE, 2 * MB), vec![(va, va + MB)]);
        // (Mapped by the guest is not empty, backed or not; a range that touches it is not either.)
        assert!(!t.empty(va, PAGE) && !t.empty(va - PAGE, 2 * PAGE) && !t.empty(va + MB - PAGE, 2 * PAGE));
        assert!(t.empty(va - PAGE, PAGE) && !t.empty(va, 0));
        k.fail_import = true;
        assert_eq!(t.mapped(&mut k, va + MB, MB, Some((D, 0)), &TicketSet::EMPTY), MB);
        k.fail_import = false;
        k.fail_map_at = Some(va + 3 * MB);
        // Two chunks: the first piece maps, the second fails and its fresh chunk is released.
        assert_eq!(t.mapped(&mut k, va + 2 * MB, 4 * MB, Some((D, 2 * MB)), &TicketSet::EMPTY), 2 * MB);
        assert_eq!(k.bos.len(), 1);
        agree(&t, &k);
        // Unmapping unbacked ranges leaves nothing behind.
        t.unmapping(va, 8 * MB, &ts(0, 1));
        t.retire(&mut k, &ts(0, 1));
        assert!(t.ivs.is_empty() && k.pages.is_empty() && k.bos.is_empty());
    }

    #[test]
    fn private_map_over_tombstone_clears_old_backing() {
        let (mut t, mut k) = (Table::new(4 * MB), FakeVm::default());
        let va = 0x10_0000_0000;
        t.mapped(&mut k, va, MB, Some((D, 0)), &TicketSet::EMPTY);
        t.unmapping(va, MB, &ts(0, 2));
        t.mapped(&mut k, va, MB, None, &ts(0, 2));
        assert!(k.pages.is_empty(), "old backing still visible under a private remap");
        assert_eq!(k.bos.len(), 1, "chunk kept until the ticket");
        t.retire(&mut k, &ts(0, 2));
        assert!(k.bos.is_empty());
        agree(&t, &k);
    }

    /// Random event streams against the page model: every step the GPU VM equals the table, no
    /// BO is released while mapped, and nothing a tombstone guards disappears early.
    #[test]
    fn random_streams() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut total = Stats::default();
        for _round in 0..40 {
            let (mut t, mut k) = (Table::new(MB), FakeVm::default());
            let mut submitted = [0u64; 3];
            let mut completed = TicketSet::EMPTY;
            let base = 0x10_0000_0000;
            for _ in 0..400 {
                match rnd(10) {
                    0..=3 => {
                        let va = base + rnd(64) * 64 * 1024;
                        let len = (1 + rnd(48)) * 64 * 1024;
                        let src = if rnd(8) == 0 { None } else { Some((Section(rnd(2) as u8), rnd(96) * 64 * 1024)) };
                        let now = TicketSet::from_seqs({
                            let mut s = [0; crate::sync::MAX_QUEUES];
                            s[..3].copy_from_slice(&submitted);
                            s
                        });
                        // Guestmem delivers the unmapping of whatever is there first (F4).
                        t.unmapping(va, len, &now);
                        t.mapped(&mut k, va, len, src, &now);
                    }
                    4..=5 => {
                        let va = base + rnd(64) * 64 * 1024;
                        let len = (1 + rnd(48)) * 64 * 1024;
                        let now = TicketSet::from_seqs({
                            let mut s = [0; crate::sync::MAX_QUEUES];
                            s[..3].copy_from_slice(&submitted);
                            s
                        });
                        t.unmapping(va, len, &now);
                    }
                    6..=7 => submitted[rnd(3) as usize] += 1,
                    _ => {
                        let q = rnd(3) as usize;
                        let c = completed.seq(QueueId(q as u8));
                        if c < submitted[q] {
                            completed.add(Ticket { queue: QueueId(q as u8), seq: c + 1 + rnd(submitted[q] - c) });
                        }
                        // Tombstones whose tickets are not done must still be on the GPU.
                        let guarded: Vec<(u64, u64)> = t
                            .ivs
                            .iter()
                            .filter(|(_, iv)| matches!(iv.state, State::Retiring(u) if !u.done_by(&completed)))
                            .map(|(&s, iv)| (s, iv.end))
                            .collect();
                        t.retire(&mut k, &completed);
                        for (s, e) in guarded {
                            assert!(k.pages.contains_key(&s) && k.pages.contains_key(&(e - PAGE)), "guarded tombstone unmapped early");
                        }
                    }
                }
                agree(&t, &k);
            }
            // Drain: everything completes, everything unmapped by the guest goes.
            t.unmapping(base, 8 << 30, &TicketSet::from_seqs({
                let mut s = [0; crate::sync::MAX_QUEUES];
                s[..3].copy_from_slice(&submitted);
                s
            }));
            let all = TicketSet::from_seqs([u64::MAX; crate::sync::MAX_QUEUES]);
            t.retire(&mut k, &all);
            assert!(k.pages.is_empty() && k.bos.is_empty() && t.pending().is_none());
            agree(&t, &k);
            let st = t.stats();
            total.replaces += st.replaces;
            total.releases += st.releases;
            total.map_over_live += st.map_over_live;
        }
        // The streams must exercise remaps over tombstones and chunk releases, and with the
        // unmapping delivered first a map never lands on a live range.
        assert!(total.replaces > 100 && total.releases > 100, "{total:?}");
        assert_eq!(total.map_over_live, 0);
    }
}
