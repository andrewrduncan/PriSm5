//! A stretch of one queue's work (ARCH-SPEC.md §9 A1 as §10 amends it): its work nodes in packet
//! order, each with the guest state before it. Sealed at a front-end barrier, immutable after.
//!
//! State is kept as versions in the list's own arena: blocks of 32 registers, groups of 16 blocks,
//! one root of groups per bank. A version shares every block and group that did not change, so two
//! states of a list have the same registers in a group when the group's id is the same. A block or
//! group gets a new id only when something in it was changed since the version before. (A value
//! that changes and changes back does too: different ids do not prove different contents.)
//!
//! Lists are short where a queue waits often, and their states much the same: a list holds only
//! the blocks changed since a base that it shares with the lists around it.

use std::ops::Range;
use std::sync::Arc;

use crate::ir::{Control, Marker, Memory, Node, Op, Sync};
use crate::registers::{Bank, ControlState, Registers};
use crate::state::GuestState;

const BLOCK: usize = 32;
const GROUP: usize = 16;
/// Registers a group covers.
pub const GROUP_WORDS: usize = BLOCK * GROUP;

/// A state version of one list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateId(u32);

#[derive(Clone, Copy)]
struct Version {
    roots: [u32; 3],
    control: ControlState,
    /// Registers the CP writes when it runs earlier draws of the list: a span of `deferred`.
    deferred: (u32, u32),
}

/// A shader-bank register whose value is not known until work node `by` is executed (an indirect
/// draw's base vertex, start instance or number).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deferred {
    pub register: u32,
    pub by: u32,
}

impl Deferred {
    /// `by` a draw of an earlier list of the queue: the register is as whoever runs the lists in
    /// order finds it when this one begins.
    pub const EARLIER: u32 = u32::MAX;
}

#[derive(Clone, Copy, Debug)]
pub struct Work {
    pub node: Node,
    pub state: StateId,
    words: u32,
}

/// A backend receipt for a submitted write that satisfies a memory wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmittedWait {
    pub queue: u32,
    pub seq: u64,
}

/// Blocks changed since the base beyond which the next list gets a new one: every list copies
/// them again, a new base copies every block in use once.
const DRIFT: u32 = 16;

/// A state many lists start from; id 0 of blocks and of groups is all zeros.
struct Base {
    blocks: Vec<[u32; BLOCK]>,
    groups: Vec<[u32; GROUP]>,
    /// Each bank's groups.
    banks: [Vec<u32>; 3],
}

impl Base {
    fn zero(groups_of: [usize; 3]) -> Self {
        Self { blocks: vec![[0; BLOCK]], groups: vec![[0; GROUP]], banks: groups_of.map(|n| vec![0; n]) }
    }

    fn of(banks: &[Tracked; 3]) -> Self {
        let mut base = Self::zero([0, 1, 2].map(|k| banks[k].words.len() / GROUP_WORDS));
        for (bank, groups) in banks.iter().zip(&mut base.banks) {
            for (g, id) in groups.iter_mut().enumerate() {
                let mut group = [0; GROUP];
                for (b, block) in group.iter_mut().enumerate() {
                    let at = g * GROUP + b;
                    if bank.used[at / 64] & (1 << (at % 64)) != 0 {
                        *block = base.blocks.len() as u32;
                        base.blocks.push(bank.words[at * BLOCK..][..BLOCK].try_into().unwrap());
                    }
                }
                if group != [0; GROUP] {
                    *id = base.groups.len() as u32;
                    base.groups.push(group);
                }
            }
        }
        base
    }

    fn bytes(&self) -> usize {
        size_of_val(&self.blocks[..]) + size_of_val(&self.groups[..])
    }
}

/// Register contents in versions. Ids of blocks and groups go on from the base's.
struct Arena {
    base: Arc<Base>,
    /// The first list on its base (whose bytes it counts).
    first_on_base: bool,
    blocks: Vec<[u32; BLOCK]>,
    groups: Vec<[u32; GROUP]>,
    roots: Vec<u32>,
    versions: Vec<Version>,
    deferred: Vec<Deferred>,
    groups_of: [usize; 3],
}

impl Arena {
    #[inline]
    fn block(&self, id: u32) -> &[u32; BLOCK] {
        let id = id as usize;
        self.base.blocks.get(id).unwrap_or_else(|| &self.blocks[id - self.base.blocks.len()])
    }

    #[inline]
    fn group(&self, id: u32) -> &[u32; GROUP] {
        let id = id as usize;
        self.base.groups.get(id).unwrap_or_else(|| &self.groups[id - self.base.groups.len()])
    }

    #[inline]
    fn add_block(&mut self, words: &[u32]) -> u32 {
        self.blocks.push(words.try_into().unwrap());
        (self.base.blocks.len() + self.blocks.len()) as u32 - 1
    }

    #[inline]
    fn add_group(&mut self, group: [u32; GROUP]) -> u32 {
        self.groups.push(group);
        (self.base.groups.len() + self.groups.len()) as u32 - 1
    }
}

pub struct WorkList {
    arena: Arena,
    work: Vec<Work>,
    words: Vec<u32>,
    runs: Vec<Range<u32>>,
    items: Vec<(u32, u64)>,
    submitted_waits: Vec<(u32, SubmittedWait)>,
}

impl WorkList {
    fn new(groups_of: [usize; 3], base: Arc<Base>) -> Self {
        let arena = Arena { base, first_on_base: false, blocks: Vec::new(), groups: Vec::new(), roots: Vec::new(), versions: Vec::new(), deferred: Vec::new(), groups_of };
        Self { arena, work: Vec::new(), words: Vec::new(), runs: Vec::new(), items: Vec::new(), submitted_waits: Vec::new() }
    }

    /// Emptied, its allocations kept, to be handed back to a builder.
    pub fn recycle(mut self) -> Self {
        self.arena.blocks.clear();
        self.arena.groups.clear();
        self.arena.roots.clear();
        self.arena.versions.clear();
        self.arena.deferred.clear();
        self.work.clear();
        self.words.clear();
        self.runs.clear();
        self.items.clear();
        self.submitted_waits.clear();
        self
    }

    pub fn work(&self) -> &[Work] {
        &self.work
    }

    /// Work `range` of the list as a list of its own (a backend's share of a list split between
    /// backends, ARCH-SPEC §15): each node with the same state, its body, the runs and completion
    /// items inside the range. A register a node before the range writes when it runs is deferred
    /// to an earlier list (`Deferred::EARLIER`) in the slice.
    pub fn slice(&self, range: Range<u32>) -> WorkList {
        assert!(range.start <= range.end && range.end as usize <= self.work.len(), "a slice past the list");
        let a = &self.arena;
        let deferred = a
            .deferred
            .iter()
            .map(|d| match d.by {
                Deferred::EARLIER => *d,
                by if by < range.start => Deferred { by: Deferred::EARLIER, ..*d },
                by => Deferred { by: by - range.start, ..*d },
            })
            .collect();
        let arena = Arena {
            base: a.base.clone(),
            first_on_base: false,
            blocks: a.blocks.clone(),
            groups: a.groups.clone(),
            roots: a.roots.clone(),
            versions: a.versions.clone(),
            deferred,
            groups_of: a.groups_of,
        };
        let work = self.work[range.start as usize..range.end as usize].to_vec();
        let runs = self
            .runs
            .iter()
            .filter_map(|r| {
                let (s, e) = (r.start.max(range.start), r.end.min(range.end));
                (s < e).then(|| s - range.start..e - range.start)
            })
            .collect();
        let items = self.items.iter().filter(|i| range.contains(&i.0)).map(|&(at, n)| (at - range.start, n)).collect();
        let submitted_waits = self.submitted_waits.iter()
            .filter(|(at, _)| range.contains(at))
            .map(|&(at, writer)| (at - range.start, writer))
            .collect();
        WorkList { arena, work, words: self.words.clone(), runs, items, submitted_waits }
    }

    /// The stretches of `work` the guest put nothing between that orders it: from a draw or dispatch
    /// to the last one before any other work (an event, a release, a wait, a memory write), markers
    /// within. What a backend can also take along (a wait already met, say) is its own matter.
    pub fn runs(&self) -> &[Range<u32>] {
        &self.runs
    }

    /// The completion items: a work node the CPU is to hear of (an interrupt, a flip) and the number
    /// the front end gave it, in work order. Whoever runs the list reports the number once that node
    /// is reached (`CompletionSink::reached`).
    pub fn items(&self) -> &[(u32, u64)] {
        &self.items
    }

    /// Memory waits paired with their submitted writer, in work order.
    pub fn submitted_waits(&self) -> &[(u32, SubmittedWait)] {
        &self.submitted_waits
    }

    /// A work-list slice begins with a wait the front end just tested on the CPU.
    pub fn first_wait_passed(&mut self) {
        if self.submitted_waits.first().is_some_and(|(at, _)| *at == 0) {
            self.submitted_waits.remove(0);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.work.is_empty()
    }

    /// The words of `work`'s body (WRITE_DATA's data, ACQUIRE_MEM's actions, a branch's arguments, a
    /// marker's text).
    pub fn body(&self, work: &Work) -> &[u32] {
        let n = body(&work.node.op).map_or(0, |b| b.count);
        &self.words[work.words as usize..][..n as usize]
    }

    /// A register's value; 0 past the bank's end. Not for one `deferred` names.
    #[inline]
    pub fn register(&self, state: StateId, bank: Bank, index: usize) -> u32 {
        let Some(group) = self.group(state, bank, index / GROUP_WORDS) else { return 0 };
        let block = self.arena.group(group)[index / BLOCK % GROUP];
        self.arena.block(block)[index % BLOCK]
    }

    /// Copy a whole register group using the arena's contiguous blocks. A backend can restore a
    /// version with one group lookup and compare it against its live registers.
    #[inline]
    pub fn copy_register_group(&self, state: StateId, bank: Bank, group: usize, out: &mut [u32; GROUP_WORDS]) {
        if let Some(id) = self.group(state, bank, group) {
            for (dst, &block) in out.chunks_exact_mut(BLOCK).zip(self.arena.group(id)) {
                dst.copy_from_slice(self.arena.block(block));
            }
        } else {
            out.fill(0);
        }
    }

    /// The id of a group's contents; None past the bank's end.
    #[inline]
    pub fn group(&self, state: StateId, bank: Bank, group: usize) -> Option<u32> {
        let k = bank.index();
        (group < self.arena.groups_of[k]).then(|| self.arena.roots[self.arena.versions[state.0 as usize].roots[k] as usize + group])
    }

    /// Whether `registers` are known to be the same in both states: nothing that was set from them
    /// need be set again. Compares ids, 32 registers each, so false does not prove a difference;
    /// false too when a draw of the list writes one of them (`deferred`).
    pub fn unchanged(&self, a: StateId, b: StateId, bank: Bank, registers: Range<usize>) -> bool {
        if a == b || registers.is_empty() {
            return true;
        }
        let written = |s| bank == Bank::Shader && self.deferred(s).iter().any(|d| registers.contains(&(d.register as usize)));
        if written(a) || written(b) {
            return false;
        }
        let (first, last) = (registers.start / BLOCK, (registers.end - 1) / BLOCK);
        (first / GROUP..=last / GROUP).all(|g| {
            let (Some(x), Some(y)) = (self.group(a, bank, g), self.group(b, bank, g)) else { return true };
            let blocks = first.max(g * GROUP) - g * GROUP..=last.min(g * GROUP + GROUP - 1) - g * GROUP;
            x == y || self.arena.group(x)[blocks.clone()] == self.arena.group(y)[blocks]
        })
    }

    /// The first register of the bank that is not `words`' (0 past their end): its index, its
    /// value here and there.
    pub fn first_mismatch(&self, state: StateId, bank: Bank, words: &[u32]) -> Option<(usize, u32, u32)> {
        for g in 0.. {
            let blocks = self.arena.group(self.group(state, bank, g)?);
            for (b, &block) in blocks.iter().enumerate() {
                let at = g * GROUP_WORDS + b * BLOCK;
                let ours = self.arena.block(block);
                if words.get(at..at + BLOCK) == Some(&ours[..]) {
                    continue;
                }
                for (i, &v) in ours.iter().enumerate() {
                    let theirs = words.get(at + i).copied().unwrap_or(0);
                    if v != theirs {
                        return Some((at + i, v, theirs));
                    }
                }
            }
        }
        None
    }

    pub fn control(&self, state: StateId) -> &ControlState {
        &self.arena.versions[state.0 as usize].control
    }

    pub fn deferred(&self, state: StateId) -> &[Deferred] {
        let (at, n) = self.arena.versions[state.0 as usize].deferred;
        &self.arena.deferred[at as usize..][..n as usize]
    }

    /// State versions, and how many of them changed each bank (each copies the bank's root).
    pub fn versions(&self) -> (usize, [usize; 3]) {
        let v = &self.arena.versions;
        (v.len(), [0, 1, 2].map(|k| v.windows(2).filter(|w| w[0].roots[k] != w[1].roots[k]).count()))
    }

    /// Bytes the list holds (its size, not its capacity); a base's count for the first list on it.
    pub fn bytes(&self) -> usize {
        let a = &self.arena;
        let base = if a.first_on_base { a.base.bytes() } else { 0 };
        base + size_of_val(&a.blocks[..]) + size_of_val(&a.groups[..]) + size_of_val(&a.roots[..]) + size_of_val(&a.versions[..]) + size_of_val(&a.deferred[..]) + size_of_val(&self.work[..]) + size_of_val(&self.words[..]) + size_of_val(&self.runs[..]) + size_of_val(&self.submitted_waits[..])
    }
}

fn body(op: &Op) -> Option<crate::ir::Body> {
    match *op {
        Op::Memory(Memory::Write { data, .. }) => Some(data),
        Op::Sync(Sync::Acquire { words }) => Some(words),
        Op::Control(Control::Branch { arguments, .. }) => Some(arguments),
        Op::Marker(Marker::Push { text } | Marker::Set { text }) => Some(text),
        _ => None,
    }
}

/// A bank as it is now, with which blocks changed since the last version and which were ever
/// written (the others are still 0).
#[derive(Clone)]
struct Tracked {
    words: Vec<u32>,
    len: usize,
    changed: Vec<u64>,
    /// Any bit of `changed`.
    dirty: bool,
    /// Whole contents were put in since the last version: blocks marked changed may be as they were.
    replaced: bool,
    used: Vec<u64>,
    /// Blocks changed since the base.
    drifted: Vec<u64>,
}

impl Tracked {
    fn new(len: usize) -> Self {
        let blocks = len.div_ceil(GROUP_WORDS) * GROUP;
        let mask = vec![0; blocks.div_ceil(64)];
        Self { words: vec![0; blocks * BLOCK], len, changed: mask.clone(), dirty: false, replaced: false, used: mask.clone(), drifted: mask }
    }

    #[inline]
    fn write(&mut self, index: usize, value: u32) {
        if index >= self.len || self.words[index] == value {
            return;
        }
        self.words[index] = value;
        let (word, bit) = (index / BLOCK / 64, 1 << (index / BLOCK % 64));
        self.changed[word] |= bit;
        self.used[word] |= bit;
        self.dirty = true;
    }

    fn replace(&mut self, words: &[u32]) {
        let words = &words[..words.len().min(self.len)];
        let n = words.len().div_ceil(BLOCK);
        for b in 0..self.words.len() / BLOCK {
            // (Blocks never written are 0 already.)
            if b >= n && self.used[b / 64] & (1 << (b % 64)) == 0 {
                continue;
            }
            let mut next = [0; BLOCK];
            if let Some(w) = words.get(b * BLOCK..) {
                let n = w.len().min(BLOCK);
                next[..n].copy_from_slice(&w[..n]);
            }
            let now = &mut self.words[b * BLOCK..][..BLOCK];
            if *now != next {
                now.copy_from_slice(&next);
                self.changed[b / 64] |= 1 << (b % 64);
                self.used[b / 64] |= 1 << (b % 64);
                self.dirty = true;
                self.replaced = true;
            }
        }
    }

    /// The bank up to its last block ever written.
    fn trimmed(&self) -> &[u32] {
        let n = self.used.iter().rposition(|&w| w != 0).map_or(0, |i| i * 64 + 64 - self.used[i].leading_zeros() as usize);
        &self.words[..(n * BLOCK).min(self.len)]
    }
}

/// The register banks a builder writes to.
#[derive(Clone)]
pub struct TrackedRegisters {
    banks: [Tracked; 3],
    control: ControlState,
}

impl Registers for TrackedRegisters {
    type Saved = Box<[u32]>;
    #[inline]
    fn read(&self, bank: Bank, index: usize) -> u32 {
        let b = &self.banks[bank.index()];
        if index < b.len { b.words[index] } else { 0 }
    }
    #[inline]
    fn write(&mut self, bank: Bank, index: usize, value: u32) {
        self.banks[bank.index()].write(index, value);
    }
    fn replace(&mut self, bank: Bank, words: &[u32]) {
        self.banks[bank.index()].replace(words);
    }
    fn save_context(&self) -> Self::Saved {
        self.banks[Bank::Context.index()].trimmed().into()
    }
    fn restore_context(&mut self, words: Self::Saved) {
        self.banks[Bank::Context.index()].replace(&words);
    }
    #[inline]
    fn control(&self) -> &ControlState {
        &self.control
    }
    #[inline]
    fn control_mut(&mut self) -> &mut ControlState {
        &mut self.control
    }
}

/// A state packet that changed nothing: a context pop without a push, or an operation the decoder
/// does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotApplied;

/// Builds one queue's lists, one after another; the state carries over.
///
/// Packets change the state here in three ways, two of which are the caller's to hand in:
/// - state packets, by `push`;
/// - values read from memory (register loads, the registers an indirect draw writes), by `load`;
/// - registers the CP writes while executing a work node (WRITE_DATA, COPY_DATA and DMA to a
///   register), by `write`, before the next packet is pushed.
///
/// Only packets that execute are pushed: not one its predicate skips.
pub struct Builder {
    state: GuestState<TrackedRegisters>,
    list: WorkList,
    /// The last version's roots, and each bank's groups in them.
    groups: [Vec<u32>; 3],
    pending: Vec<Deferred>,
    pending_changed: bool,
    /// The list's last run goes on.
    in_run: bool,
}

impl Builder {
    /// Bank sizes in registers, and the context bank's clear state where it is not 0.
    pub fn new(context: usize, shader: usize, uconfig: usize, defaults: &'static [(u32, u32)]) -> Self {
        let banks = [context, shader, uconfig].map(Tracked::new);
        let groups = [0, 1, 2].map(|k| vec![0; banks[k].words.len() / GROUP_WORDS]);
        let groups_of = [0, 1, 2].map(|k| groups[k].len());
        let registers = TrackedRegisters { banks, control: ControlState::default() };
        Self { state: GuestState::over(registers, defaults), list: WorkList::new(groups_of, Arc::new(Base::zero(groups_of))), groups, pending: Vec::new(), pending_changed: false, in_run: false }
    }

    /// The state before the next packet. A register an earlier indirect draw is to write reads as
    /// it was before that draw.
    pub fn state(&self) -> &GuestState<TrackedRegisters> {
        &self.state
    }

    /// For state that does not come from packets: a walk gone back to an earlier point. Registers
    /// the CP writes go through `write`.
    pub fn state_mut(&mut self) -> &mut GuestState<TrackedRegisters> {
        &mut self.state
    }

    /// The list being built.
    pub fn list(&self) -> &WorkList {
        &self.list
    }

    /// Takes the next packet: state is applied, work is kept with the state before it. `read`
    /// gives the packet's payload words. Returns the work's index.
    /// A `State::Load` changes nothing by itself: the caller reads its pairs and hands them to
    /// `load`.
    pub fn push(&mut self, node: Node, read: &impl Fn(u64) -> u32) -> Result<Option<u32>, NotApplied> {
        match node.op {
            Op::Nop => Ok(None),
            Op::State(s) => {
                if !self.state.apply(&s, read) {
                    return Err(NotApplied);
                }
                if !self.pending.is_empty() {
                    match s {
                        crate::ir::State::Set { bank: Bank::Shader, first, values } => self.known(first..first.saturating_add(values.count)),
                        crate::ir::State::ResetShader => self.known(0..u32::MAX),
                        _ => {}
                    }
                }
                Ok(None)
            }
            op => {
                let state = self.version();
                let words = self.list.words.len() as u32;
                if let Some(b) = body(&op) {
                    self.list.words.extend((0..b.count).map(|i| read(b.word(i))));
                }
                let index = self.list.work.len() as u32;
                self.list.work.push(Work { node, state, words });
                match op {
                    Op::Draw(_) | Op::Dispatch(_) => match self.list.runs.last_mut().filter(|_| self.in_run) {
                        Some(run) => run.end = index + 1,
                        None => {
                            self.list.runs.push(index..index + 1);
                            self.in_run = true;
                        }
                    },
                    Op::Marker(_) => {}
                    _ => self.in_run = false,
                }
                Ok(Some(index))
            }
        }
    }

    /// One pair of a `State::Load`, read from memory by the caller.
    pub fn load(&mut self, bank: Bank, pair: (u32, u32)) {
        self.write(bank, pair.0 & 0xffff, pair.1);
    }

    /// A register the CP wrote.
    pub fn write(&mut self, bank: Bank, index: u32, value: u32) {
        self.state.registers.write(bank, index as usize, value);
        if bank == Bank::Shader && !self.pending.is_empty() {
            self.known(index..index + 1);
        }
    }

    /// Work node `by` (an indirect draw) writes these shader registers when it is executed. 0s
    /// name none: a start instance the packet leaves at 0 goes to the bound shader's own slot,
    /// which the caller finds.
    pub fn defer(&mut self, by: u32, registers: &[u32]) {
        for &register in registers.iter().filter(|&&r| r != 0) {
            self.pending.retain(|d| d.register != register);
            self.pending.push(Deferred { register, by });
            self.pending_changed = true;
        }
    }

    pub(crate) fn submitted_wait(&mut self, by: u32, writer: SubmittedWait) {
        debug_assert!(matches!(self.list.work[by as usize].node.op, Op::Wait(_)));
        self.list.submitted_waits.push((by, writer));
    }

    /// Work node `by` of the list being built is completion item `item`. In work order, one item a
    /// node.
    pub fn item(&mut self, by: u32, item: u64) {
        assert!((by as usize) < self.list.work.len(), "an item for a work node not in the list");
        assert!(self.list.items.last().is_none_or(|last| last.0 < by), "completion items out of work order");
        self.list.items.push((by, item));
    }

    fn known(&mut self, registers: std::ops::Range<u32>) {
        let n = self.pending.len();
        self.pending.retain(|d| !registers.contains(&d.register));
        self.pending_changed |= self.pending.len() != n;
    }

    /// The version of the state as it is now: the last one if nothing changed.
    fn version(&mut self) -> StateId {
        let a = &mut self.list.arena;
        let last = a.versions.last().copied();
        let registers = &mut self.state.registers;
        // (Most work follows its predecessor with no state between them.)
        if last.is_some_and(|v| v.control == registers.control) && !self.pending_changed && registers.banks.iter().all(|b| !b.dirty) {
            return StateId(a.versions.len() as u32 - 1);
        }
        let mut roots = last.map_or([0; 3], |v| v.roots);
        for (k, (bank, groups)) in registers.banks.iter_mut().zip(&mut self.groups).enumerate() {
            let mut moved = last.is_none();
            if !moved && !std::mem::take(&mut bank.dirty) {
                continue;
            }
            bank.dirty = false;
            let replaced = std::mem::take(&mut bank.replaced);
            for w in 0..bank.changed.len() {
                let mut bits = std::mem::take(&mut bank.changed[w]);
                bank.drifted[w] |= bits;
                while bits != 0 {
                    // The changed blocks of one group at a time.
                    let g = (w * 64 + bits.trailing_zeros() as usize) / GROUP;
                    let first = g * GROUP - w * 64;
                    let mut in_group = (bits >> first) as u16;
                    bits &= !(0xffff << first);
                    let mut group = *a.group(groups[g]);
                    let before = group;
                    while in_group != 0 {
                        let b = in_group.trailing_zeros() as usize;
                        in_group &= in_group - 1;
                        let words = &bank.words[(g * GROUP + b) * BLOCK..][..BLOCK];
                        // (A bank cleared and set again is mostly as it was: those blocks stay
                        // shared. After single writes the comparison costs more than it saves.)
                        if !replaced || a.block(group[b]) != words {
                            group[b] = a.add_block(words);
                        }
                    }
                    if group != before {
                        groups[g] = a.add_group(group);
                        moved = true;
                    }
                }
            }
            if moved {
                roots[k] = a.roots.len() as u32;
                a.roots.extend_from_slice(groups);
            }
        }
        let control = registers.control;
        let deferred = match last {
            Some(v) if !self.pending_changed => {
                if v.roots == roots && v.control == control {
                    return StateId(a.versions.len() as u32 - 1);
                }
                v.deferred
            }
            _ => {
                let at = a.deferred.len() as u32;
                a.deferred.extend_from_slice(&self.pending);
                (at, self.pending.len() as u32)
            }
        };
        self.pending_changed = false;
        a.versions.push(Version { roots, control, deferred });
        StateId(a.versions.len() as u32 - 1)
    }

    /// Seals the list and starts the next one in `into` (a recycled list, or None). Also returns
    /// the registers its draws are still to write: the next list does not know them, so whoever
    /// seals the list hands in their values (`load`) or says so (`defer` by [`Deferred::EARLIER`])
    /// before pushing more work.
    pub fn take(&mut self, into: Option<WorkList>) -> (WorkList, Vec<Deferred>) {
        let banks = &mut self.state.registers.banks;
        let mut base = self.list.arena.base.clone();
        // (What changed after the last work too: no version took it yet.)
        let drift: u32 = banks.iter().flat_map(|b| b.drifted.iter().zip(&b.changed)).map(|(d, c)| (d | c).count_ones()).sum();
        let renew = drift > DRIFT;
        if renew {
            base = Arc::new(Base::of(banks));
        }
        for (k, bank) in banks.iter_mut().enumerate() {
            if renew {
                bank.drifted.fill(0);
                bank.changed.fill(0);
            } else {
                // (The next list's first version takes these again.)
                for (c, d) in bank.changed.iter_mut().zip(&bank.drifted) {
                    *c |= d;
                }
            }
            bank.dirty = true;
            bank.replaced = true;
            self.groups[k].copy_from_slice(&base.banks[k]);
        }
        let groups_of = self.list.arena.groups_of;
        let mut next = match into.filter(|l| l.arena.groups_of == groups_of) {
            Some(l) => {
                let mut l = l.recycle();
                l.arena.base = base;
                l
            }
            None => WorkList::new(groups_of, base),
        };
        next.arena.first_on_base = renew;
        self.pending_changed = false;
        self.in_run = false;
        (std::mem::replace(&mut self.list, next), std::mem::take(&mut self.pending))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Body, ContextStack, Draw, Source, State};
    use crate::registers::RegisterState;

    static DEFAULTS: [(u32, u32); 2] = [(2, 0xcc), (0x1fff, 5)];
    const BANKS: [Bank; 3] = [Bank::Context, Bank::Shader, Bank::Uconfig];
    const SIZES: [usize; 3] = [0x2000, 0x400, 0x4000];

    fn node(op: Op) -> Node {
        Node { source: Source { address: 0x1000, words: 1 }, header: 0, op }
    }

    fn draw() -> Node {
        node(Op::Draw(Draw::Auto { count: 3 }))
    }

    fn set(bank: Bank, first: u32, count: u32) -> Node {
        node(Op::State(State::Set { bank, first, values: Body { first: 1, count } }))
    }

    fn builder() -> Builder {
        Builder::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS)
    }

    /// Random packets: every version of every list reads as the checked state model did there.
    #[test]
    fn versions_hold_the_state_before_their_work() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) % n
        };
        let mut b = builder();
        let mut model = GuestState::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS);
        let mut spare = None;
        let mut versions = 0;
        for _ in 0..12 {
            let mut want: Vec<RegisterState> = Vec::new();
            for _ in 0..200 {
                let bank = BANKS[next(3) as usize];
                // Near the start, over a group's edge, or over the bank's end.
                let at = [next(8), GROUP_WORDS as u64 - 3, SIZES[bank.index()] as u64 - 2, next(0x4100)][next(4) as usize];
                let n = match next(12) {
                    0..=5 => set(bank, at as u32, 1 + next(5) as u32),
                    6 => node(Op::State(State::Instances(next(3) as u32))),
                    7 => node(Op::State(State::Context([ContextStack::Push, ContextStack::Pop, ContextStack::PushClear, ContextStack::Clear][next(4) as usize]))),
                    8 if next(8) == 0 => node(Op::State(State::ResetShader)),
                    _ => draw(),
                };
                let salt = next(3) as u32;
                let read = |i: u64| (i as u32 + salt) & 3;
                let mut refused = false;
                if let Op::State(s) = n.op {
                    refused = !model.apply(&s, &read);
                } else {
                    want.push(model.registers.clone());
                }
                let pushed = b.push(n, &read);
                assert_eq!(pushed.is_err(), refused);
            }
            let (list, deferred) = b.take(spare.take());
            assert!(deferred.is_empty());
            assert_eq!(list.work().len(), want.len());
            for (w, m) in list.work().iter().zip(&want) {
                assert_eq!(list.control(w.state), &m.control);
                for bank in BANKS {
                    let mut words: Vec<u32> = (0..SIZES[bank.index()]).map(|i| list.register(w.state, bank, i)).collect();
                    assert_eq!(m.first_mismatch(bank, &words), None);
                    assert_eq!(list.first_mismatch(w.state, bank, &words), None);
                    let (last, v) = (words.len() - 1, words[words.len() - 1]);
                    words[last] = !v;
                    assert_eq!(list.first_mismatch(w.state, bank, &words), Some((last, v, !v)));
                }
            }
            versions += list.arena.versions.len();
            spare = Some(list);
        }
        assert!(versions > 300, "{versions}");
    }

    #[test]
    fn unchanged_state_is_shared() {
        let mut b = builder();
        b.push(set(Bank::Shader, 4, 1), &|_| 7).unwrap();
        for _ in 0..2 {
            b.push(draw(), &|_| 0).unwrap();
        }
        // Rewritten with the same value, and the context cleared and set as it was.
        b.push(set(Bank::Shader, 4, 1), &|_| 7).unwrap();
        b.push(set(Bank::Context, 9, 1), &|_| 1).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        let state = |op| Node { source: Source { address: 0, words: 1 }, header: 0, op: Op::State(op) };
        b.push(state(State::Context(ContextStack::Clear)), &|_| 0).unwrap();
        b.push(set(Bank::Context, 9, 1), &|_| 1).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        let before = b.list.bytes();
        b.push(set(Bank::Shader, 5, 1), &|_| 8).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        let added = b.list.bytes() - before;
        let (l, _) = b.take(None);
        let s: Vec<StateId> = l.work().iter().map(|w| w.state).collect();
        assert!(s[0] == s[1] && s[1] != s[2] && s[2] == s[3] && s[3] != s[4]);
        assert_ne!(l.group(s[3], Bank::Shader, 0), l.group(s[4], Bank::Shader, 0));
        assert_eq!(l.group(s[3], Bank::Shader, 1), l.group(s[4], Bank::Shader, 1));
        assert_eq!(l.group(s[3], Bank::Context, 0), l.group(s[4], Bank::Context, 0));
        assert_eq!(l.group(s[4], Bank::Shader, 2), None);
        assert!(added < 400, "{added} bytes for one register and one draw");
    }

    #[test]
    fn a_value_changed_back_reads_as_it_was() {
        let mut b = builder();
        b.push(set(Bank::Shader, 4, 1), &|_| 7).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.push(set(Bank::Shader, 4, 1), &|_| 8).unwrap();
        b.push(set(Bank::Shader, 4, 1), &|_| 7).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        let (l, _) = b.take(None);
        for w in l.work() {
            assert_eq!(l.register(w.state, Bank::Shader, 4), 7);
        }
    }

    #[test]
    fn slices_keep_state_body_runs_and_items() {
        let mut b = Builder::new(64, 1024, 64, &[]);
        let read = |_| 7;
        let set = |v: u32| Node { source: Source { address: 0, words: 3 }, header: 0, op: Op::State(State::Set { bank: Bank::Shader, first: 5, values: Body { first: 1, count: 1 } }) };
        let dispatch = Node { source: Source { address: 0, words: 5 }, header: 0, op: Op::Dispatch(crate::ir::Dispatch::Direct { groups: [1, 1, 1], initiator: 0 }) };
        let write = Node { source: Source { address: 0, words: 5 }, header: 0, op: Op::Memory(Memory::Write { destination: 5, fixed_address: false, address: 0x1000, data: Body { first: 3, count: 2 } }) };
        b.push(set(0), &read).unwrap();
        b.push(dispatch, &read).unwrap();
        b.push(dispatch, &read).unwrap();
        let w = b.push(write, &read).unwrap().unwrap();
        b.item(w, 9);
        b.push(dispatch, &read).unwrap();
        let (l, _) = b.take(None);
        assert_eq!(l.runs(), &[0..2, 3..4]);
        let s = l.slice(1..4);
        assert_eq!(s.work().len(), 3);
        assert_eq!(s.runs(), &[0..1, 2..3]);
        assert_eq!(s.items(), &[(1, 9)]);
        assert_eq!(s.body(&s.work()[1]), l.body(&l.work()[w as usize]));
        for (i, x) in s.work().iter().enumerate() {
            assert_eq!(s.register(x.state, Bank::Shader, 5), l.register(l.work()[i + 1].state, Bank::Shader, 5));
        }
        assert_eq!(s.register(s.work()[0].state, Bank::Shader, 5), 7);
        assert!(l.slice(4..4).is_empty());
    }

    #[test]
    fn items_stay_with_their_list() {
        let mut b = builder();
        b.push(draw(), &|_| 0).unwrap();
        let second = b.push(draw(), &|_| 0).unwrap().unwrap();
        b.item(second, 7);
        let (first, _) = b.take(None);
        assert_eq!(first.items(), [(1, 7)]);
        let n = b.push(draw(), &|_| 0).unwrap().unwrap();
        b.item(n, 8);
        // (Into a list that had items.)
        let (second, _) = b.take(Some(first));
        assert_eq!(second.items(), [(0, 8)]);
        b.push(draw(), &|_| 0).unwrap();
        assert!(b.take(None).0.items().is_empty());
    }

    #[test]
    #[should_panic(expected = "out of work order")]
    fn items_come_in_work_order() {
        let mut b = builder();
        b.push(draw(), &|_| 0).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.item(1, 1);
        b.item(0, 2);
    }

    #[test]
    fn runs_end_at_work_that_orders() {
        let mut b = builder();
        let (event, pop) = (node(Op::Sync(Sync::PfpSyncMe)), node(Op::Marker(Marker::Pop)));
        let mut push = |nodes: &[Node]| {
            for &n in nodes {
                b.push(n, &|_| 1).unwrap();
            }
            b.take(None).0.runs().to_vec()
        };
        // State and markers do not end one; a marker at either end is not in it.
        assert_eq!(push(&[pop, draw(), set(Bank::Shader, 4, 1), pop, draw(), pop, event, event, draw()]), [1..4, 7..8]);
        // A list's end does, and a list without draws has none.
        assert_eq!(push(&[draw(), event]), [0..1]);
        assert_eq!(push(&[event, pop]), []);
    }

    /// Many short lists, over their shared bases and the renewals of them: each state as a plain
    /// register file followed beside them has it, read after all were built.
    #[test]
    fn short_lists_hold_their_states_over_shared_bases() {
        let mut b = builder();
        let mut plain = GuestState::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as u32 % n
        };
        let (mut lists, mut bases, mut spare) = (Vec::new(), 0, None);
        for round in 0..400 {
            let mut states = Vec::new();
            for _ in 0..next(6) {
                for _ in 0..next(4) {
                    let k = next(3) as usize;
                    // (A few registers changed over and over, others once in a while.)
                    let first = if next(4) == 0 { next(SIZES[k] as u32) } else { next(40) };
                    let (value, n) = (next(3), 1 + next(5));
                    let node = match next(40) {
                        0 => node(Op::State(State::Context(ContextStack::Clear))),
                        1 => node(Op::State(State::ResetShader)),
                        _ => set(BANKS[k], first, n),
                    };
                    b.push(node, &|_| value).unwrap();
                    let Op::State(state) = node.op else { unreachable!() };
                    assert!(plain.apply(&state, &|_| value));
                }
                b.push(draw(), &|_| 0).unwrap();
                states.push(BANKS.map(|bank| (0..SIZES[bank.index()]).map(|i| plain.registers.read(bank, i)).collect::<Vec<_>>()));
            }
            let (l, _) = b.take(spare.take());
            bases += usize::from(l.arena.first_on_base);
            assert_eq!(l.work().len(), states.len());
            // (Half are kept until the end, half checked at once and their allocations used again.)
            if round % 2 == 0 {
                lists.push((l, states));
            } else {
                check(&l, &states);
                spare = Some(l);
            }
        }
        for (l, states) in &lists {
            check(l, states);
        }
        assert!(bases > 5 && bases < 200, "{bases} bases");

        fn check(l: &WorkList, states: &[[Vec<u32>; 3]]) {
            for (w, banks) in l.work().iter().zip(states) {
                for (bank, words) in BANKS.iter().zip(banks) {
                    assert_eq!(l.first_mismatch(w.state, *bank, words), None);
                }
            }
        }
    }

    #[test]
    fn a_list_can_be_handed_to_another_thread() {
        fn send<T: Send>() {}
        send::<WorkList>();
    }

    #[test]
    fn compute_registers_are_unchanged_across_graphics_ones() {
        let compute = 0x200..0x280;
        let mut b = builder();
        b.push(set(Bank::Shader, 0x240, 2), &|_| 7).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.push(set(Bank::Shader, 0xcc, 2), &|_| 1).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.push(set(Bank::Shader, 0x280, 1), &|_| 1).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.push(set(Bank::Shader, 0x27f, 1), &|_| 1).unwrap();
        let by = b.push(draw(), &|_| 0).unwrap().unwrap();
        b.defer(by, &[0xcc]);
        b.push(draw(), &|_| 0).unwrap();
        let (l, _) = b.take(None);
        let s: Vec<StateId> = l.work().iter().map(|w| w.state).collect();
        let same = |i: usize, r: Range<usize>| l.unchanged(s[i], s[i + 1], Bank::Shader, r);
        // Another group; another block of the same group; its last register.
        assert_eq!([0, 1, 2].map(|i| same(i, compute.clone())), [true, true, false]);
        // Across both groups, past the bank, and none.
        assert!(!same(0, 0xc0..0x280) && same(0, 0x400..0x800) && same(0, 5..5));
        // A register the draw between them writes; the compute ones stay.
        assert!(s[3] != s[4] && !same(3, 0xc0..0xd0) && same(3, compute.clone()));
    }

    #[test]
    fn registers_a_draw_writes_are_deferred_until_set() {
        let mut b = builder();
        let d = b.push(draw(), &|_| 0).unwrap().unwrap();
        b.defer(d, &[0x8c, 0, 0x8d]);
        b.push(draw(), &|_| 0).unwrap();
        b.push(set(Bank::Shader, 0x8c, 1), &|_| 3).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.load(Bank::Shader, (0x8d, 4));
        b.push(draw(), &|_| 0).unwrap();
        b.defer(3, &[0x90]);
        let (l, left) = b.take(None);
        let of = |i: usize| l.deferred(l.work()[i].state).iter().map(|d| d.register).collect::<Vec<_>>();
        assert_eq!([of(0), of(1), of(2), of(3)], [vec![], vec![0x8c, 0x8d], vec![0x8d], vec![]]);
        assert_eq!(l.register(l.work()[2].state, Bank::Shader, 0x8c), 3);
        assert_eq!(left, [Deferred { register: 0x90, by: 3 }]);
    }

    #[test]
    fn registers_the_cp_writes_reach_the_next_work() {
        let mut b = builder();
        let write = node(Op::Memory(Memory::Write { destination: 0, fixed_address: false, address: 0xB000, data: Body { first: 3, count: 1 } }));
        b.push(write, &|_| 7).unwrap();
        b.defer(0, &[5]);
        b.write(Bank::Shader, 0, 7);
        b.write(Bank::Shader, 5, 8);
        b.push(draw(), &|_| 0).unwrap();
        let (l, _) = b.take(None);
        let [before, after] = [0, 1].map(|i| l.work()[i].state);
        assert_eq!([before, after].map(|s| l.register(s, Bank::Shader, 0)), [0, 7]);
        assert_eq!((l.register(after, Bank::Shader, 5), l.deferred(after)), (8, &[][..]));
    }

    #[test]
    fn a_pop_without_a_push_is_reported() {
        let mut b = builder();
        assert_eq!(b.push(node(Op::State(State::Context(ContextStack::Pop))), &|_| 0), Err(NotApplied));
        assert_eq!(b.push(node(Op::State(State::Context(ContextStack::Push))), &|_| 0), Ok(None));
        assert_eq!(b.push(node(Op::State(State::Context(ContextStack::Pop))), &|_| 0), Ok(None));
    }

    #[test]
    fn bodies_are_kept_with_the_list() {
        let mut b = builder();
        let data = Body { first: 3, count: 2 };
        b.push(node(Op::Memory(Memory::Write { destination: 5, fixed_address: false, address: 0x40, data })), &|i| 100 + i as u32).unwrap();
        b.push(draw(), &|_| 0).unwrap();
        b.push(node(Op::Sync(Sync::Acquire { words: Body { first: 0, count: 1 } })), &|_| 9).unwrap();
        let branch = |i: u64| i as u32 + 1;
        b.push(crate::ir::decode(0x1000, 3 << 30 | 13 << 16 | crate::opcodes::op::INDIRECT_BUFFER << 8, 14, &branch), &branch).unwrap();
        let (l, _) = b.take(None);
        let bodies: Vec<&[u32]> = l.work().iter().map(|w| l.body(w)).collect();
        let Op::Control(Control::Branch { arguments }) = l.work()[3].node.op else { panic!("{:?}", l.work()[3]) };
        assert!(arguments.count >= 13);
        let want: Vec<u32> = (0..arguments.count).map(|i| branch(arguments.word(i))).collect();
        assert_eq!(bodies, [&[103, 104][..], &[], &[9], &want]);
        assert!(b.take(Some(l)).0.is_empty());
    }

    /// The cost of work as Demon's Souls has it (the best round's): a version every 2.5 nodes, nearly all of them of
    /// user data; a context change every sixth of those, a uconfig one every fiftieth.
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn mixed_cost() {
        let mut b = builder();
        let (n, mut spare, mut bytes) = (4096u32, None, 0);
        let mut best = u128::MAX;
        for r in 0..500 {
            let t = std::time::Instant::now();
            for i in 0..n {
                let v = i + r;
                if i % 5 == 0 || i % 5 == 2 {
                    b.push(set(Bank::Shader, 0xcc + (v % 3) * 0x40, 6), &|k| v + k as u32).unwrap();
                    if i % 15 == 0 {
                        b.push(set(Bank::Context, 0x200 + v % 256, 4), &|k| v + k as u32).unwrap();
                    }
                    if i % 125 == 0 {
                        b.push(set(Bank::Uconfig, 0x242, 1), &|_| v).unwrap();
                    }
                }
                b.push(draw(), &|_| 0).unwrap();
            }
            let (l, _) = b.take(spare.take());
            best = best.min(t.elapsed().as_nanos());
            bytes = l.bytes();
            spare = Some(l);
        }
        println!("mixed: {:.1} ns and {} bytes a node; a node {} bytes, a version {}", best as f64 / f64::from(n), bytes / n as usize, size_of::<Work>(), size_of::<Version>());
    }

    /// The cost where a list ends every 19 nodes (Demon's Souls', sealed at its waits), with 70
    /// blocks in use.
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn short_list_cost() {
        let mut b = builder();
        for k in 0..70 {
            b.write(if k < 20 { Bank::Shader } else { Bank::Context }, (k * 32) % 0x780, k + 1);
        }
        let (mut spare, mut bytes, mut best) = (None, 0, u128::MAX);
        for r in 0..500u32 {
            let t = std::time::Instant::now();
            for list in 0..200u32 {
                for i in 0..19 {
                    let v = i + r + list;
                    if i % 5 == 0 || i % 5 == 2 {
                        b.push(set(Bank::Shader, 0xcc + (v % 3) * 0x40, 6), &|k| v + k as u32).unwrap();
                    }
                    if i % 15 == 0 {
                        b.push(set(Bank::Context, 0x200 + v % 256, 4), &|k| v + k as u32).unwrap();
                    }
                    b.push(draw(), &|_| 0).unwrap();
                }
                let (l, _) = b.take(spare.take());
                bytes = l.bytes();
                spare = Some(l);
            }
            best = best.min(t.elapsed().as_nanos());
        }
        println!("short: {:.1} ns and {} bytes a node", best as f64 / 3800.0, bytes / 19);
    }

    /// The cost of a version: one user-data block changed a draw, the context every eighth.
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn version_cost() {
        let mut b = builder();
        let (n, mut spare, mut bytes) = (20_000u32, None, 0);
        let mut best = u128::MAX;
        for _ in 0..50 {
            let t = std::time::Instant::now();
            for i in 0..n {
                b.push(set(Bank::Shader, 0xcc, 8), &|k| i + k as u32).unwrap();
                if i % 8 == 0 {
                    b.push(set(Bank::Context, 0x200, 4), &|k| i + k as u32).unwrap();
                }
                b.push(draw(), &|_| 0).unwrap();
            }
            let (l, _) = b.take(spare.take());
            best = best.min(t.elapsed().as_nanos());
            bytes = l.bytes();
            spare = Some(l);
        }
        println!("version: {} ns and {} bytes a draw", best / u128::from(n), bytes / n as usize);
    }
}
