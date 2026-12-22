//! The front end's walk over a queue's command buffers (ARCH-SPEC §10 B1, §13.2): decodes each
//! packet once and builds work lists, sealing one where what follows depends on memory.
//!
//! The walk never waits. Where the queue cannot go on it returns [`Stop`], with everything before
//! that point handed to the host, and goes on from there when it is run again: how to wait, and for
//! how long, is the caller's matter. A packet's words are read once, when the walk reaches it, and
//! kept over a stop: the title may reuse the buffer meanwhile.

use crate::ir::{self, Branch, Control, Draw, Frame, Memory, Node, Op, State, Wait};
use crate::pm4::{Framing, Header, compare};
use crate::registers::Bank;
use crate::state::GuestState;
use crate::worklist::{Builder, Deferred, SubmittedWait, TrackedRegisters, WorkList};

/// Indirect buffers of at most this many words are copied when the walk enters them, as the
/// hardware's prefetch would have; larger ones are read as the walk reaches each packet (titles
/// patch submitted buffers until then).
const PREFETCH: u32 = 512;
const DEPTH: usize = 8;
/// What an occlusion counter dump writes at most: 16 render backends' 16 bytes.
const COUNTERS: u64 = 256;

/// Guest memory from `start`, `bytes` long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: u64,
    pub bytes: u64,
}

impl Range {
    pub fn overlaps(self, other: Range) -> bool {
        self.start < other.start.saturating_add(other.bytes) && other.start < self.start.saturating_add(self.bytes)
    }
}

/// Why a list ends where it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Seal {
    /// A wait not met yet, or on a label this list writes.
    Wait,
    /// A register load from memory this list may write.
    Load,
    Branch,
    Conditional,
    Rewind,
    /// The display: a buffer still shown, or no room for another flip.
    Display,
    /// An indirect buffer this list may write.
    Buffer,
    BufferEnd,
    Length,
}

/// Why a wait or a command read went to the CPU (B0, overhaul/GPU-SIDE-CP.md): the first test
/// that kept it off the GPU, when it ended a non-empty list, and whether the walk then stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The host has no in-list waits.
    WaitNotNative,
    /// The open list carries completion items.
    WaitItems,
    /// The open list's CP writes the label.
    WaitOpenWrite,
    /// The open list's shaders may write the label.
    WaitShaders,
    /// No proved writer in the list or submitted, and not already met.
    WaitNoProducer,
    /// The walk stopped for the wait (not met on the CPU either).
    WaitStopped,
    /// A read (LOAD pairs, COPY_DATA to a register, an IB) after a wait that may fall back to
    /// the CPU at submission.
    ReadReceipts,
    /// The open list's CP writes the bytes read.
    ReadOpenWrite,
    /// The open list's shaders may write the bytes read.
    ReadShaders,
    /// The walk stopped for submitted work that may still write them.
    ReadStopped,
}

impl Refusal {
    pub const ALL: [Refusal; 10] = [Refusal::WaitNotNative, Refusal::WaitItems, Refusal::WaitOpenWrite, Refusal::WaitShaders,
        Refusal::WaitNoProducer, Refusal::WaitStopped, Refusal::ReadReceipts, Refusal::ReadOpenWrite, Refusal::ReadShaders, Refusal::ReadStopped];
}

/// What the queue waits for. The work before it has been submitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// [`Host::passes`] says no.
    Wait(Wait),
    /// Submitted work has still to write this, and the walk must read it.
    Memory(Range),
    /// The valid bit of the REWIND at this address.
    Rewind(u64),
    /// A display buffer free to render to.
    Buffer { handle: i32, buffer: i32 },
    /// Room in the flip queue.
    Flip { handle: i32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Walked {
    Stopped(Stop),
    /// The command buffer's end.
    Done,
}

/// What the walk passed over, for the log. None stops it but the unreadable ones, which end the
/// buffer they are in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Problem {
    Unreadable { at: u64 },
    BadHeader { at: u64, header: u32 },
    Overrun { at: u64, header: u32 },
    RegisterPacket { at: u64 },
    TooDeep { at: u64, target: u64 },
    UnreadablePairs { at: u64, address: u64, pairs: u32 },
    ContextState { at: u64 },
    /// COPY_DATA to a register outside the shader bank from GDS, a clock or another register: the
    /// list does not have its value.
    UnknownRegister { at: u64, register: u32 },
}

pub enum Item {
    /// The CPU is not to hear of this node.
    None,
    Number(u64),
    /// Cannot be numbered now (no room for another flip).
    Later,
}

/// The walk's view of the process: guest memory, the backend's answers, and where lists go.
pub trait Host {
    fn stream_batches(&self) -> bool { false }
    fn feed(&self, _age: std::time::Duration) -> bool { false }
    /// The walk reads command words from `r` next: a backend that keeps newer contents elsewhere
    /// (video memory) puts them back first (`Backend::make_current`).
    fn entering(&self, r: Range);
    fn readable(&self, r: Range) -> bool;
    /// A word of readable guest memory.
    fn word(&self, at: u64) -> u32;
    /// `n` words of readable guest memory, added to `to`.
    fn words(&self, at: u64, n: u64, to: &mut Vec<u32>) {
        to.extend((0..n).map(|i| self.word(at + 4 * i)));
    }
    /// Submitted work may still write `r` (`Backend::pending_writer`).
    fn pending(&self, r: Range) -> bool;
    /// The shaders of `open`, not submitted yet, may write `r`. (What the CP itself writes in it the
    /// walk knows.) Yes costs a shorter list, a wrong no a read of old memory.
    fn shaders_write(&self, open: &WorkList, r: Range) -> bool;
    /// Allow narrow label proofs and already satisfied comparisons on capable hosts.
    fn batch_proved_waits(&self) -> bool { true }
    /// A wait or read went to the CPU, and why (counters only).
    fn refused(&mut self, _why: Refusal) {}
    /// Register loads can use a more precise proof than waits or indirect command fetches.
    fn load_may_change(&self, open: &WorkList, r: Range) -> bool { self.shaders_write(open, r) }
    /// The queue may go on past `w` (`Backend::satisfied`). A wait on an unreadable address passes.
    fn passes(&self, w: &Wait) -> bool;
    /// The backend runs a memory wait that the open list's own CP write satisfies in queue order
    /// (the write comes first on the same ring, so the GPU's poll ends): such a wait stays in
    /// the list instead of sealing it and waiting on the CPU. Native only.
    fn in_list_waits(&self) -> bool {
        false
    }
    /// A submitted writer whose value satisfies this wait. The backend must order the list
    /// after the returned receipt and may return None to leave the wait on the CPU.
    fn submitted_wait(&self, _w: &Wait) -> Option<SubmittedWait> {
        None
    }
    /// Whether `submitted_wait` knows what a list writes as soon as it is submitted, so that it may
    /// be asked again right after this queue's open list was.
    fn wait_after_seal(&self) -> bool {
        false
    }
    fn shown(&self, handle: i32, buffer: i32) -> bool;
    /// The completion item of `node`, an interrupt or a flip about to enter the list.
    fn item(&mut self, node: &Node) -> Item;
    /// The shader register where the bound vertex program wants the start instance, for draws that
    /// name none.
    fn start_instance_register(&self, state: &GuestState<TrackedRegisters>) -> Option<u32>;
    /// Takes a list; may give an old one back for its allocations.
    fn submit(&mut self, list: WorkList, why: Seal) -> Option<WorkList>;
    fn problem(&mut self, p: Problem);
}

/// A command buffer being walked.
struct Buffer {
    cur: u64,
    end: u64,
    base: u64,
    /// Its words if they were copied on entering it.
    copy: Vec<u32>,
}

impl Buffer {
    fn new<H: Host>(host: &H, address: u64, words: u32) -> Self {
        let bytes = 4 * u64::from(words);
        host.entering(Range { start: address, bytes });
        let small = words <= PREFETCH && host.readable(Range { start: address, bytes });
        let mut copy = Vec::new();
        if small {
            host.words(address, u64::from(words), &mut copy);
        }
        Self { cur: address, end: address + bytes, base: address, copy }
    }

    fn word<H: Host>(&self, host: &H, at: u64) -> u32 {
        let copied = at.checked_sub(self.base).and_then(|d| self.copy.get((d / 4) as usize));
        copied.copied().unwrap_or_else(|| host.word(at))
    }

    fn words<H: Host>(&self, host: &H, at: u64, n: u64, to: &mut Vec<u32>) {
        let first = at.wrapping_sub(self.base) as usize / 4;
        match self.copy.get(first..first.saturating_add(n as usize)) {
            Some(copied) => to.extend_from_slice(copied),
            None if self.copy.is_empty() => host.words(at, n, to),
            None => to.extend((0..n).map(|i| self.word(host, at + 4 * i))),
        }
    }
}

enum Go {
    Next,
    Skip(u32),
    Call(u64, u32),
    Jump(u64, u32),
    Stop(Stop),
}

pub struct Walk {
    builder: Builder,
    spare: Option<WorkList>,
    buffers: Vec<Buffer>,
    /// The payload of the packet the walk is at.
    words: Vec<u32>,
    /// That packet, if the walk stopped at it.
    held: Option<Node>,
    /// Memory the CP writes in the open list.
    writes: Vec<Range>,
    /// Values the CP writes last in the open list, with no shader work after them (address,
    /// value, 8 bytes): what a wait on them will find there ([`Host::in_list_waits`]).
    labels: Vec<(u64, u64, bool)>,
    /// The open list holds a draw or dispatch.
    shaders: bool,
    opened: Option<std::time::Instant>,
    longest: usize,
}

impl Walk {
    /// `longest`: the work nodes of a list at most.
    pub fn new(builder: Builder, longest: usize) -> Self {
        Self { opened: None, builder, spare: None, buffers: Vec::new(), words: Vec::new(), held: None, writes: Vec::new(), labels: Vec::new(), shaders: false, longest: longest.max(1) }
    }

    pub fn state(&self) -> &GuestState<TrackedRegisters> {
        self.builder.state()
    }

    /// Enters a command buffer the title submitted. The one before must be done.
    pub fn enter<H: Host>(&mut self, host: &H, address: u64, words: u32) {
        assert!(self.buffers.is_empty(), "a command buffer entered inside another");
        self.buffers.push(Buffer::new(host, address, words));
    }

    /// Walks on until the buffer is done or the queue has to wait.
    pub fn run<H: Host>(&mut self, host: &mut H) -> Walked {
        self.run_buffer(host, false)
    }

    /// Only carry cache commands across root buffers of one title submission.
    /// Even a disjoint VA may alias the next buffer, so exclude all writers.
    pub fn run_buffer<H: Host>(&mut self, host: &mut H, more: bool) -> Walked {
        loop {
            let Some(node) = self.held.take().or_else(|| self.fetch(host)) else {
                if self.buffers.pop().is_some() && !self.buffers.is_empty() {
                    continue;
                }
                let list = self.builder.list();
                if !(more && self.opened.is_some() && list.items().is_empty()
                    && list.submitted_waits().is_empty()
                    && list.work().iter().all(|w| matches!(w.node.op, Op::Sync(ir::Sync::Acquire { .. }))))
                {
                    self.seal(host, Seal::BufferEnd);
                }
                return Walked::Done;
            };
            // Before proving a wait, never between the proof and its consumer.
            if let Some(start) = self.opened
                && host.feed(start.elapsed())
            {
                self.seal(host, Seal::Length);
            }
            // (Taken out for the packet: its words are read while the builder changes.)
            let words = std::mem::take(&mut self.words);
            let go = self.packet(host, &node, &|i| words.get(i as usize).copied().unwrap_or(0));
            self.words = words;
            let buffer = self.buffers.last_mut().expect("a packet is in a buffer");
            buffer.cur = node.source.address + 4 * u64::from(node.source.words);
            match go {
                Go::Next => {}
                Go::Skip(words) => buffer.cur += 4 * u64::from(words),
                Go::Jump(address, words) => *buffer = Buffer::new(host, address, words),
                Go::Call(address, words) => {
                    if self.buffers.len() > DEPTH {
                        host.problem(Problem::TooDeep { at: node.source.address, target: address });
                    } else {
                        self.buffers.push(Buffer::new(host, address, words));
                    }
                }
                Go::Stop(stop) => {
                    self.held = self.held.or(Some(node));
                    return Walked::Stopped(stop);
                }
            }
        }
    }

    /// The next packet of the innermost buffer, its payload in `words`; None at its end.
    fn fetch<H: Host>(&mut self, host: &mut H) -> Option<Node> {
        let b = self.buffers.last_mut()?;
        while b.cur < b.end {
            let at = b.cur;
            if !host.readable(Range { start: at, bytes: 4 }) {
                host.problem(Problem::Unreadable { at });
                return None;
            }
            let header = b.word(host, at);
            let n = match Header::new(header).framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    b.cur += 4;
                    continue;
                }
                Framing::Registers { payload } => {
                    host.problem(Problem::RegisterPacket { at });
                    b.cur += 4 * (payload + 1);
                    continue;
                }
                Framing::Bad => {
                    host.problem(Problem::BadHeader { at, header });
                    return None;
                }
            };
            // (A packet may reach a little past its buffer: the next one's words follow it.)
            if at + 4 * (n + 1) > b.end + 4 * 0x4000 || !host.readable(Range { start: at, bytes: 4 * (n + 1) }) {
                host.problem(Problem::Overrun { at, header });
                return None;
            }
            self.words.clear();
            b.words(host, at + 4, n, &mut self.words);
            // (A packet shorter than its form: the CP reads on past its end.)
            let past = |i: u64| {
                let a = at + 4 * (1 + i);
                if host.readable(Range { start: a, bytes: 4 }) { b.word(host, a) } else { 0 }
            };
            return Some(ir::decode(at, header, n, &|i| self.words.get(i as usize).copied().unwrap_or_else(|| past(i))));
        }
        None
    }

    fn packet<H: Host>(&mut self, host: &mut H, node: &Node, read: &impl Fn(u64) -> u32) -> Go {
        let at = node.source.address;
        let mut writer = None;
        match node.op {
            Op::Nop => return Go::Next,
            Op::State(State::Load { bank, address, pairs }) => return self.load(host, at, bank, address, pairs),
            Op::State(_) => {
                if self.builder.push(*node, read).is_err() {
                    host.problem(Problem::ContextState { at });
                }
                return Go::Next;
            }
            Op::Wait(w) if w.at.compares_memory() => {
                let native_waits = host.in_list_waits();
                if native_waits && self.builder.list().work().len() >= self.longest {
                    self.seal(host, Seal::Length);
                }
                let mut in_list = native_waits && self.proved_in_list(host, &w);
                // (Asked once: the host counts each question, B0 reports the answer.)
                let mut shaders_block = false;
                if native_waits && !in_list {
                    let range = Range { start: w.at.address, bytes: if w.at.wide { 8 } else { 4 } };
                    let open_clear = self.builder.list().items().is_empty() && !self.writes.iter().any(|r| r.overlaps(range));
                    shaders_block = open_clear && self.shaders && host.shaders_write(self.builder.list(), range);
                    if open_clear && !shaders_block {
                        writer = host.submitted_wait(&w);
                        // With no possible writer, an already satisfied wait needs only
                        // the backend barrier. Never speculate past an earlier receipt
                        // that can still fall back to a CPU wait at submission.
                        if writer.is_none() && host.batch_proved_waits() && !self.builder.list().is_empty()
                            && self.builder.list().submitted_waits().is_empty() && !host.pending(range)
                        {
                            in_list = host.passes(&w);
                        }
                    }
                }
                if !in_list && writer.is_none() {
                    if !self.builder.list().is_empty() {
                        let range = Range { start: w.at.address, bytes: if w.at.wide { 8 } else { 4 } };
                        host.refused(if !native_waits {
                            Refusal::WaitNotNative
                        } else if !self.builder.list().items().is_empty() {
                            Refusal::WaitItems
                        } else if self.writes_open(range) {
                            Refusal::WaitOpenWrite
                        } else if shaders_block {
                            Refusal::WaitShaders
                        } else {
                            Refusal::WaitNoProducer
                        });
                    }
                    // Satisfaction can come from another queue's submitted promise. Submit earlier
                    // work first so the promise orders only work after this wait, never its writers.
                    self.seal(host, Seal::Wait);
                    // (That work's writes are on record now, where an open list's are not: another
                    // queue's submitted release may be proved after all, and the GPU waits for it.)
                    if native_waits && host.wait_after_seal() {
                        writer = host.submitted_wait(&w);
                    }
                    if writer.is_none() && !host.passes(&w) {
                        host.refused(Refusal::WaitStopped);
                        return Go::Stop(Stop::Wait(w));
                    }
                }
            }
            Op::Control(Control::Buffer { address, words, chain }) => {
                let target = Range { start: address, bytes: 4 * u64::from(words) };
                if let Some(stop) = self.current(host, target, Seal::Buffer) {
                    return Go::Stop(stop);
                }
                return if chain { Go::Jump(address, words) } else { Go::Call(address, words) };
            }
            Op::Control(Control::Branch { arguments }) => {
                let b = Branch::decode(arguments, read);
                let tested = Range { start: b.compare, bytes: 8 };
                self.seal(host, Seal::Branch);
                if host.pending(tested) {
                    return Go::Stop(Stop::Memory(tested));
                }
                let value = || u64::from(host.word(b.compare)) | u64::from(host.word(b.compare + 4)) << 32;
                let pass = host.readable(tested) && compare(b.function, value() & b.mask, b.reference & b.mask);
                let (target, words) = if pass { b.then } else { b.otherwise };
                if target == 0 || words == 0 {
                    return Go::Next;
                }
                let range = Range { start: target, bytes: 4 * u64::from(words) };
                if host.pending(range) {
                    // (Decided: what it compared may change while the target is waited for.)
                    self.held = Some(Node { op: Op::Control(Control::Buffer { address: target, words, chain: true }), ..*node });
                    return Go::Stop(Stop::Memory(range));
                }
                return Go::Jump(target, words);
            }
            Op::Control(Control::Conditional { address, words }) => {
                let tested = Range { start: address, bytes: 4 };
                self.seal(host, Seal::Conditional);
                if host.pending(tested) {
                    return Go::Stop(Stop::Memory(tested));
                }
                return if host.readable(tested) && host.word(address) == 0 { Go::Skip(words) } else { Go::Next };
            }
            Op::Control(Control::Rewind { valid }) => {
                // What follows was not there when the buffer was entered.
                self.buffers.last_mut().expect("a packet is in a buffer").copy.clear();
                if !valid && host.word(at + 4) >> 31 == 0 {
                    self.seal(host, Seal::Rewind);
                    return Go::Stop(Stop::Rewind(at));
                }
            }
            // (A shader register's value may stay open, `Deferred`; another's the list must hold.)
            Op::Memory(Memory::Copy { source: 1 | 2, destination: 0, from, to, .. }) if matches!(register_at(to as u32), Some((Bank::Context | Bank::Uconfig, _))) => {
                if let Some(stop) = self.current(host, Range { start: from, bytes: 4 }, Seal::Load) {
                    return Go::Stop(stop);
                }
            }
            Op::Frame(Frame::WaitSafe { handle, buffer }) if host.shown(handle, buffer) => {
                self.seal(host, Seal::Display);
                return Go::Stop(Stop::Buffer { handle, buffer });
            }
            _ => {}
        }
        self.work(host, node, read, writer)
    }

    /// Adds a work node, with its completion item and what it writes.
    fn work<H: Host>(&mut self, host: &mut H, node: &Node, read: &impl Fn(u64) -> u32, writer: Option<SubmittedWait>) -> Go {
        let item = match node.op {
            Op::Release(r) if r.raises() => host.item(node),
            Op::Frame(Frame::Flip { .. }) => host.item(node),
            _ => Item::None,
        };
        if let (Item::Later, Op::Frame(Frame::Flip { handle, .. })) = (&item, node.op) {
            self.seal(host, Seal::Display);
            return Go::Stop(Stop::Flip { handle });
        }
        if self.builder.list().work().len() >= self.longest {
            self.seal(host, Seal::Length);
        }
        if self.builder.list().is_empty() && host.stream_batches() {
            self.opened = Some(std::time::Instant::now());
        }
        let by = self.builder.push(*node, read).ok().flatten().expect("not state");
        if let Some(writer) = writer {
            self.builder.submitted_wait(by, writer);
        }
        match item {
            Item::None => {}
            Item::Number(n) => self.builder.item(by, n),
            Item::Later => panic!("an interrupt always has a number"),
        }
        self.effects(host, node, by, read);
        // The next work belongs to the next frame. The host advances its frame accounting
        // after submitting the list that actually contains the flip, never during decode.
        if matches!(node.op, Op::Frame(Frame::Flip { .. })) {
            self.seal(host, Seal::Display);
        }
        Go::Next
    }

    /// What the CP changes when it runs work node `by`: registers, and memory the walk may read.
    fn effects<H: Host>(&mut self, host: &mut H, node: &Node, by: u32, read: &impl Fn(u64) -> u32) {
        let before = self.writes.len();
        self.effects_of(host, node, by, read);
        // Known label values: any other write over one forgets it; shader work forgets them all
        // (a shader may write a label, unseen).
        if matches!(node.op, Op::Draw(_) | Op::Dispatch(_)) {
            self.labels.clear();
        }
        for i in before..self.writes.len() {
            let w = self.writes[i];
            self.labels.retain(|&(a, _, wide)| !w.overlaps(Range { start: a, bytes: if wide { 8 } else { 4 } }));
        }
        match node.op {
            Op::Release(r) if matches!(r.data_kind(), 1 | 2) => {
                let wide = r.data_kind() == 2;
                self.labels.push((r.address, if wide { r.data } else { r.data & 0xffff_ffff }, wide));
            }
            Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address: false, address, data }) => {
                for i in 0..data.count {
                    self.labels.push((address + 4 * u64::from(i), u64::from(read(data.word(i))), false));
                }
            }
            _ => {}
        }
    }

    /// The open list's last CP write to `w`'s word satisfies it, no shader work came after, and
    /// no submitted work may still write it: the GPU passes `w` in queue order.
    fn proved_in_list<H: Host>(&self, host: &H, w: &Wait) -> bool {
        let address = w.at.address;
        let Some(value) = self.label_value(w, host.batch_proved_waits()) else {
            return false;
        };
        w.test.satisfied(value) && !host.pending(Range { start: address, bytes: if w.at.wide { 8 } else { 4 } })
    }

    /// What the open list's last CP writes leave in `w`'s word: an exact label, or a 32-bit wait
    /// on either half of a 64-bit one.
    fn label_value(&self, w: &Wait, halves: bool) -> Option<u64> {
        let a = w.at.address;
        self.labels.iter().rev().find_map(|&(l, v, wide)| match (wide, w.at.wide) {
            (x, y) if x == y && l == a => Some(v),
            (true, false) if halves && l == a => Some(v & 0xffff_ffff),
            (true, false) if halves && l.checked_add(4) == Some(a) => Some(v >> 32),
            _ => None,
        })
    }

    fn effects_of<H: Host>(&mut self, host: &mut H, node: &Node, by: u32, read: &impl Fn(u64) -> u32) {
        let mut writes = |start: u64, bytes: u64| self.writes.push(Range { start, bytes });
        match node.op {
            Op::Draw(d) => {
                self.shaders = true;
                let (locations, number) = match d {
                    Draw::Indirect { locations, .. } => (locations, None),
                    Draw::IndirectMulti { locations, draw_index, .. } => (locations, draw_index.register(0)),
                    _ => return,
                };
                let start = match locations.start_instance {
                    0 => host.start_instance_register(self.builder.state()).unwrap_or(0),
                    named => named,
                };
                self.builder.defer(by, &[locations.base_vertex, start, number.map_or(0, |n| n.0)]);
            }
            Op::Dispatch(_) => self.shaders = true,
            Op::Release(r) if r.data_kind() != 0 => writes(r.address, 8),
            Op::Sync(ir::Sync::Event { counters: Some(a), .. }) => writes(a, COUNTERS),
            Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address, address, data }) => writes(address, if fixed_address { 4 } else { 4 * u64::from(data.count) }),
            Op::Memory(Memory::Write { destination: 0, fixed_address, address, data }) => {
                for i in 0..data.count {
                    // (Steps of 4 from a dword index too: what today's command processor does.)
                    let register = (address as u32).wrapping_add(if fixed_address { 0 } else { 4 * i });
                    if let Some((bank, index)) = register_at(register) {
                        self.builder.write(bank, index, read(data.word(i)));
                    }
                }
            }
            Op::Memory(Memory::Copy { destination: 1 | 2 | 5, wide, to, .. }) => writes(to, if wide { 8 } else { 4 }),
            Op::Memory(Memory::Copy { destination: 0, source, from, to, .. }) => match (register_at(to as u32), source) {
                (None, _) => {}
                (Some((bank, index)), 5) => self.builder.write(bank, index, from as u32),
                (Some((Bank::Shader, index)), _) => self.builder.defer(by, &[index]),
                (Some((bank, index)), 1 | 2) if host.readable(Range { start: from, bytes: 4 }) => self.builder.write(bank, index, host.word(from)),
                (Some(_), _) => host.problem(Problem::UnknownRegister { at: node.source.address, register: to as u32 }),
            },
            Op::Memory(Memory::Dma(d)) if d.destination() != 1 && !d.to_register() => writes(d.to, if d.to_fixed() { 4 } else { d.bytes() }),
            Op::Memory(Memory::LodStats { buffer, size, .. }) => writes(buffer, u64::from(size)),
            _ => {}
        }
    }

    fn load<H: Host>(&mut self, host: &mut H, at: u64, bank: Bank, address: u64, pairs: u32) -> Go {
        if pairs == 0 {
            return Go::Next;
        }
        let range = Range { start: address, bytes: 8 * u64::from(pairs) };
        if !host.readable(range) {
            host.problem(Problem::UnreadablePairs { at, address, pairs });
            return Go::Next;
        }
        if let Some(stop) = self.current(host, range, Seal::Load) {
            return Go::Stop(stop);
        }
        for a in (0..u64::from(pairs)).map(|i| address + 8 * i) {
            self.builder.load(bank, (host.word(a), host.word(a + 4)));
        }
        Go::Next
    }

    /// Whether the CP writes part of `r` in the open list.
    fn writes_open(&self, r: Range) -> bool {
        self.writes.iter().any(|w| w.overlaps(r))
    }

    /// Nothing before this point has still to write `r`; else what to wait for, all of it
    /// submitted.
    fn current<H: Host>(&mut self, host: &mut H, r: Range, why: Seal) -> Option<Stop> {
        let refusal = if !self.builder.list().submitted_waits().is_empty() {
            Some(Refusal::ReadReceipts)
        } else if self.writes_open(r) {
            Some(Refusal::ReadOpenWrite)
        } else if self.shaders && match why {
            Seal::Load => host.load_may_change(self.builder.list(), r),
            _ => host.shaders_write(self.builder.list(), r),
        } {
            Some(Refusal::ReadShaders)
        } else {
            None
        };
        if let Some(refusal) = refusal {
            if !self.builder.list().is_empty() {
                host.refused(refusal);
            }
            // A deferred wait may fall back to a CPU comparison when this list
            // submits. Resolve that boundary before fetching more guest memory.
            self.seal(host, why);
        }
        if !host.pending(r) {
            return None;
        }
        // (Nothing held back while the queue waits.)
        self.seal(host, why);
        host.refused(Refusal::ReadStopped);
        Some(Stop::Memory(r))
    }

    fn seal<H: Host>(&mut self, host: &mut H, why: Seal) {
        if self.builder.list().is_empty() {
            return;
        }
        let (list, left) = self.builder.take(self.spare.take());
        // Registers the sealed list's draws write: known to whoever runs it, not here.
        for d in left {
            self.builder.defer(Deferred::EARLIER, &[d.register]);
        }
        self.opened = None;
        self.writes.clear();
        self.labels.clear();
        self.shaders = false;
        self.spare = host.submit(list, why);
    }
}

/// The register at an address as WRITE_DATA and COPY_DATA name it, in bytes or as an MMIO dword
/// index.
fn register_at(a: u32) -> Option<(Bank, u32)> {
    let a = if a < 0x10000 && !(0xb000..0xc000).contains(&a) { a * 4 } else { a };
    match a {
        0x28000..=0x2ffff => Some((Bank::Context, (a - 0x28000) / 4)),
        0xb000..=0xbfff => Some((Bank::Shader, (a - 0xb000) / 4)),
        0x30000..=0x3ffff => Some((Bank::Uconfig, (a - 0x30000) / 4)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opcodes::op;
    use crate::registers::RegisterState;
    use crate::worklist::Work;
    use std::collections::{HashMap, HashSet};

    const SIZES: [usize; 3] = [0x2000, 0x400, 0x4000];
    static DEFAULTS: [(u32, u32); 1] = [(0x100, 7)];
    const A: u64 = 0x10_0000;
    const B: u64 = 0x20_0000;
    const DATA: u64 = 0x30_0000;

    #[derive(Default)]
    struct Fake {
        memory: HashMap<u64, u32>,
        pending: Vec<Range>,
        shader_writes: Vec<Range>,
        submitted_label: Option<(u64, u32, SubmittedWait)>,
        shown: bool,
        full: bool,
        in_list: bool,
        after_seal: bool,
        stream: bool,
        hungry: bool,
        items: u64,
        lists: Vec<(WorkList, Seal)>,
        refusals: Vec<Refusal>,
        shader_questions: std::cell::Cell<usize>,
        problems: Vec<Problem>,
        entered: std::cell::RefCell<Vec<Range>>,
        /// Strict: a word read outside every range announced first (entering, pending,
        /// passes: where the front end calls Backend::make_current) panics.
        strict: bool,
        current: std::cell::RefCell<Vec<Range>>,
    }

    impl Fake {
        fn put(&mut self, at: u64, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                self.memory.insert(at + 4 * i as u64, w);
            }
        }
        fn seals(&self) -> Vec<(usize, Seal)> {
            self.lists.iter().map(|(l, why)| (l.work().len(), *why)).collect()
        }
    }

    impl Host for Fake {
        fn stream_batches(&self) -> bool { self.stream }
        fn feed(&self, _: std::time::Duration) -> bool { self.hungry }
        fn entering(&self, r: Range) {
            self.entered.borrow_mut().push(r);
            self.current.borrow_mut().push(r);
        }
        fn readable(&self, r: Range) -> bool {
            r.start >= 0x1000 && r.start + r.bytes < 1 << 32
        }
        fn word(&self, at: u64) -> u32 {
            if self.strict {
                let w = Range { start: at, bytes: 4 };
                assert!(self.current.borrow().iter().any(|c| c.start <= w.start && w.start + 4 <= c.start + c.bytes),
                    "{at:#x} read before it was made current");
            }
            self.memory.get(&at).copied().unwrap_or(0)
        }
        fn pending(&self, r: Range) -> bool {
            self.current.borrow_mut().push(r);
            self.pending.iter().any(|p| p.overlaps(r))
        }
        fn shaders_write(&self, _: &WorkList, r: Range) -> bool {
            self.shader_questions.set(self.shader_questions.get() + 1);
            self.shader_writes.iter().any(|p| p.overlaps(r))
        }
        fn passes(&self, w: &Wait) -> bool {
            self.current.borrow_mut().push(Range { start: w.at.address, bytes: if w.at.wide { 8 } else { 4 } });
            w.test.satisfied(u64::from(self.word(w.at.address)))
        }
        fn submitted_wait(&self, w: &Wait) -> Option<SubmittedWait> {
            let (address, value, writer) = self.submitted_label?;
            (address == w.at.address && !w.at.wide && w.test.satisfied(u64::from(value)))
                .then_some(writer)
        }
        fn shown(&self, _: i32, _: i32) -> bool {
            self.shown
        }
        fn in_list_waits(&self) -> bool {
            self.in_list
        }
        fn wait_after_seal(&self) -> bool {
            self.after_seal
        }
        fn item(&mut self, node: &Node) -> Item {
            if self.full && matches!(node.op, Op::Frame(_)) {
                return Item::Later;
            }
            self.items += 1;
            Item::Number(self.items)
        }
        fn start_instance_register(&self, _: &GuestState<TrackedRegisters>) -> Option<u32> {
            Some(0x9f)
        }
        fn submit(&mut self, list: WorkList, why: Seal) -> Option<WorkList> {
            self.lists.push((list, why));
            None
        }
        fn problem(&mut self, p: Problem) {
            self.problems.push(p);
        }
        fn refused(&mut self, why: Refusal) {
            self.refusals.push(why);
        }
    }

    #[test]
    fn stream_only_carries_plain_acquires_and_feeds_before_proofs() {
        let acquire = packet(op::ACQUIRE_MEM, &[0; 7]);
        for (first, hungry, merged) in [
            (acquire.clone(), false, true), (acquire.clone(), true, false),
            (draw(), false, false), (packet(op::WRITE_DATA, &[5 << 8, DATA as u32, 0, 7]), false, false),
        ] {
            let mut w = walk();
            let mut h = Fake { stream: true, hungry, ..Default::default() };
            h.put(A, &first);
            h.put(B, &acquire);
            w.enter(&h, A, first.len() as u32);
            assert!(matches!(w.run_buffer(&mut h, true), Walked::Done));
            w.enter(&h, B, acquire.len() as u32);
            assert!(matches!(w.run(&mut h), Walked::Done));
            assert_eq!(h.lists.len(), if merged { 1 } else { 2 });
            assert_eq!(h.lists.last().unwrap().1, Seal::BufferEnd);
        }
    }

    fn walk() -> Walk {
        Walk::new(Builder::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS), 1 << 14)
    }
    fn packet(opcode: u32, words: &[u32]) -> Vec<u32> {
        let mut p = vec![3 << 30 | (words.len() as u32 - 1) << 16 | opcode << 8];
        p.extend_from_slice(words);
        p
    }
    fn draw() -> Vec<u32> {
        packet(op::DRAW_INDEX_AUTO, &[3, 0])
    }
    fn wait(address: u64, value: u32) -> Vec<u32> {
        packet(op::WAIT_REG_MEM, &[3 | 1 << 4, address as u32, 0, value, u32::MAX, 4])
    }
    fn release(address: u64, value: u32, interrupt: u32) -> Vec<u32> {
        packet(op::RELEASE_MEM, &[0x528, interrupt << 24 | 1 << 29, address as u32, 0, value, 0, 9])
    }
    /// Enters `packets` at A.
    fn start(w: &mut Walk, h: &mut Fake, packets: &[Vec<u32>]) {
        let words = packets.concat();
        h.put(A, &words);
        w.enter(h, A, words.len() as u32);
    }

    #[test]
    fn each_wait_seals_prior_work_before_testing() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.put(DATA, &[1]);
        start(&mut w, &mut h, &[draw(), wait(DATA, 1), draw(), wait(DATA + 4, 5), draw()]);
        assert!(matches!(w.run(&mut h), Walked::Stopped(Stop::Wait(_))));
        assert_eq!(h.seals(), [(1, Seal::Wait), (2, Seal::Wait)]);
        // (Still unmet: nothing more is submitted.)
        assert!(matches!(w.run(&mut h), Walked::Stopped(Stop::Wait(_))));
        h.put(DATA + 4, &[5]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(1, Seal::Wait), (2, Seal::Wait), (2, Seal::BufferEnd)]);
        assert!(matches!(h.lists[2].0.work()[0].node.op, Op::Wait(_)));
    }

    #[test]
    fn only_a_submitted_satisfying_writer_can_keep_the_wait_in_the_list() {
        let writer = SubmittedWait { queue: 2, seq: 17 };
        for submitted in [None, Some(6), Some(7)] {
            let (mut w, mut h) = (walk(), Fake::default());
            h.in_list = true;
            h.submitted_label = submitted.map(|value| (DATA, value, writer));
            start(&mut w, &mut h, &[draw(), wait(DATA, 7), draw()]);
            if submitted == Some(7) {
                assert_eq!(w.run(&mut h), Walked::Done);
                assert_eq!(h.seals(), [(3, Seal::BufferEnd)]);
                let list = &h.lists[0].0;
                assert_eq!(list.submitted_waits(), &[(1, writer)]);
                assert_eq!(list.slice(1..3).submitted_waits(), &[(0, writer)]);
                assert!(list.slice(0..1).submitted_waits().is_empty());
            } else {
                assert!(matches!(w.run(&mut h), Walked::Stopped(Stop::Wait(_))));
                assert_eq!(h.seals(), [(1, Seal::Wait)]);
                assert!(h.lists[0].0.submitted_waits().is_empty());
            }
        }
    }

    #[test]
    fn met_wait_does_not_bypass_an_earlier_submitted_receipt() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.in_list = true;
        h.submitted_label = Some((DATA, 7, SubmittedWait { queue: 2, seq: 17 }));
        h.put(DATA + 8, &[9]);
        start(&mut w, &mut h, &[wait(DATA, 7), wait(DATA + 8, 9), draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(1, Seal::Wait), (2, Seal::BufferEnd)]);
        assert_eq!(h.lists[0].0.submitted_waits().len(), 1);
    }

    #[test]
    fn a_cpu_register_load_submits_an_open_wait_receipt_first() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.in_list = true;
        h.submitted_label = Some((DATA, 7, SubmittedWait { queue: 2, seq: 17 }));
        let pairs = DATA + 8;
        h.put(pairs, &[0x8c, 1]);
        let load = packet(op::LOAD_SH_REG_INDEX, &[pairs as u32, 0, 1]);
        start(&mut w, &mut h, &[wait(DATA, 7), load, draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(1, Seal::Load), (1, Seal::BufferEnd)]);
        assert_eq!(h.lists[0].0.submitted_waits().len(), 1);
    }

    #[test]
    fn an_open_writer_prevents_using_a_submitted_wait_receipt() {
        let writer = SubmittedWait { queue: 2, seq: 17 };
        for prefix in [draw(), release(DATA, 8, 0)] {
            let (mut w, mut h) = (walk(), Fake::default());
            h.in_list = true;
            h.submitted_label = Some((DATA, 7, writer));
            h.shader_writes.push(Range { start: DATA, bytes: 4 });
            start(&mut w, &mut h, &[prefix, wait(DATA, 7), draw()]);
            assert!(matches!(w.run(&mut h), Walked::Stopped(Stop::Wait(_))));
            assert_eq!(h.seals(), [(1, Seal::Wait)]);
            assert!(h.lists[0].0.submitted_waits().is_empty());
        }
    }

    /// The movie's graphics queue (rig timeline, 04:14Z) stopped 8 ms a flip for a label that a
    /// compute queue's submitted list was about to write: its own open list had a shader.
    #[test]
    fn a_wait_after_a_shader_can_use_a_receipt_once_the_list_is_submitted() {
        let writer = SubmittedWait { queue: 2, seq: 17 };
        let (mut w, mut h) = (walk(), Fake::default());
        h.in_list = true;
        h.after_seal = true;
        h.submitted_label = Some((DATA, 7, writer));
        h.shader_writes.push(Range { start: DATA, bytes: 4 });
        start(&mut w, &mut h, &[draw(), wait(DATA, 7), draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(1, Seal::Wait), (2, Seal::BufferEnd)]);
        assert!(h.lists[0].0.submitted_waits().is_empty());
        assert_eq!(h.lists[1].0.submitted_waits(), &[(0, writer)]);
    }

    /// The label holds the value waited for already, but the list before the wait writes it again:
    /// the wait is for that write.
    #[test]
    fn a_wait_on_a_label_the_list_writes_ends_the_list() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.put(DATA, &[1]);
        // (The second wait is not: that write is in a list before.)
        start(&mut w, &mut h, &[draw(), release(DATA, 1, 0), wait(DATA, 1), draw(), wait(DATA, 1)]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(2, Seal::Wait), (2, Seal::Wait), (1, Seal::BufferEnd)]);
    }

    /// Native (in-list waits): a wait the list's own release satisfies stays in the list, with
    /// no seal and no CPU test; the GPU meets it in queue order.
    #[test]
    fn a_wait_the_list_itself_satisfies_stays_in_the_list_on_native() {
        let in_list = |packets: &[Vec<u32>], pending: bool| {
            let (mut w, mut h) = (walk(), Fake { in_list: true, ..Fake::default() });
            if pending {
                h.pending.push(Range { start: DATA, bytes: 4 });
            }
            start(&mut w, &mut h, packets);
            let _ = w.run(&mut h);
            h.seals()
        };
        // Label 0 in memory (unmet on the CPU), release 1, wait 1: one list.
        assert_eq!(in_list(&[draw(), release(DATA, 1, 0), wait(DATA, 1), draw()], false), [(4, Seal::BufferEnd)]);
        // The wait is still in the list, after its release.
        // A different value: not proved, today's seal (and the CPU wait).
        assert_eq!(in_list(&[draw(), release(DATA, 1, 0), wait(DATA, 2), draw()], false), [(2, Seal::Wait)]);
        // Shader work after the release (it may write the label): sealed.
        assert_eq!(in_list(&[release(DATA, 1, 0), draw(), wait(DATA, 1), draw()], false)[0], (2, Seal::Wait));
        // Submitted work may still write it: sealed.
        assert_eq!(in_list(&[draw(), release(DATA, 1, 0), wait(DATA, 1), draw()], true)[0], (2, Seal::Wait));
        // A later CP write over it forgets the value.
        let over = packet(op::WRITE_DATA, &[5 << 8, DATA as u32, 0, 7]);
        assert_eq!(in_list(&[release(DATA, 1, 0), over.clone(), wait(DATA, 1)], false)[0], (2, Seal::Wait));
        // WRITE_DATA's own value proves it too.
        assert_eq!(in_list(&[draw(), over, wait(DATA, 7)], false), [(3, Seal::BufferEnd)]);
        // Met in memory already, no CP, shader or submitted writer: no seal either.
        let (mut w, mut h) = (walk(), Fake { in_list: true, ..Fake::default() });
        h.put(DATA, &[1]);
        start(&mut w, &mut h, &[release(DATA + 8, 1, 0), wait(DATA, 1), draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(3, Seal::BufferEnd)]);
        // ... but shader work the front end can't rule out writing it: sealed.
        let (mut w, mut h) = (walk(), Fake { in_list: true, ..Fake::default() });
        h.put(DATA, &[1]);
        h.shader_writes.push(Range { start: DATA, bytes: 4 });
        start(&mut w, &mut h, &[draw(), wait(DATA, 1), draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals()[0], (1, Seal::Wait));
        // A 32-bit wait on either half of a 64-bit release.
        let wide = |value: u64| packet(op::RELEASE_MEM, &[0x528, 2 << 29, DATA as u32, 0, value as u32, (value >> 32) as u32, 9]);
        assert_eq!(in_list(&[draw(), wide(5 << 32 | 1), wait(DATA, 1), draw()], false), [(4, Seal::BufferEnd)]);
        assert_eq!(in_list(&[draw(), wide(5 << 32 | 1), wait(DATA + 4, 5), draw()], false), [(4, Seal::BufferEnd)]);
        assert_eq!(in_list(&[draw(), wide(5 << 32 | 1), wait(DATA + 4, 1), draw()], false)[0], (2, Seal::Wait));
        // Without the capability (Vulkan): unchanged.
        let (mut w, mut h) = (walk(), Fake::default());
        start(&mut w, &mut h, &[draw(), release(DATA, 1, 0), wait(DATA, 1), draw()]);
        assert!(matches!(w.run(&mut h), Walked::Stopped(Stop::Wait(_))));
        assert_eq!(h.seals(), [(2, Seal::Wait)]);
    }

    /// Lazy write-back (R2 00:06 (b)): every guest word the walk reads (command words, a called
    /// buffer, LOAD pairs, a wait label, a COND_EXEC word, a branch compare) is in a range it gave
    /// the host first (entering / pending / passes: the front end's Backend::make_current), so a
    /// backend that writes back dirty shadows there is never read stale. Both capabilities.
    #[test]
    fn every_guest_word_the_walk_reads_was_made_current_first() {
        for in_list in [false, true] {
            let (mut w, mut h) = (walk(), Fake { strict: true, in_list, ..Fake::default() });
            h.put(DATA, &[0x8c, 1, 1, 0]);
            h.put(DATA + 0x40, &[1, 0]);
            h.put(B, &draw());
            let load = packet(op::LOAD_SH_REG_INDEX, &[DATA as u32, 0, 1]);
            let cond = packet(op::COND_EXEC, &[DATA as u32 + 8, 0, 0, draw().len() as u32]).into_iter().chain(draw()).collect::<Vec<_>>();
            let call = packet(op::INDIRECT_BUFFER, &[B as u32, 0, draw().len() as u32]);
            let branch = packet(op::INDIRECT_BUFFER, &[3 << 8, DATA as u32 + 0x40, 0, u32::MAX, 0, 1, 0, B as u32, 0, draw().len() as u32, 0, 0, 0]);
            start(&mut w, &mut h, &[draw(), load, wait(DATA + 8, 1), cond, call, draw(), branch]);
            assert_eq!(w.run(&mut h), Walked::Done);
            assert!(h.problems.is_empty(), "{:?}", h.problems);
        }
    }

    /// B0 (overhaul/GPU-SIDE-CP.md): each wait or read that ends a list says the first test that
    /// kept it off the GPU, and a stop says so too.
    #[test]
    fn a_wait_or_read_sent_to_the_cpu_says_why() {
        let refusals = |native: bool, packets: &[Vec<u32>], shader_label: bool, pending: bool| {
            let (mut w, mut h) = (walk(), Fake { in_list: native, ..Fake::default() });
            if shader_label {
                h.shader_writes.push(Range { start: DATA, bytes: 8 });
            }
            if pending {
                h.pending.push(Range { start: DATA, bytes: 8 });
            }
            h.put(DATA, &[0x8c, 1]);
            start(&mut w, &mut h, packets);
            let _ = w.run(&mut h);
            // (One question per wait: CODEX 04:22, the front end counts each one.)
            assert!(h.shader_questions.get() <= 1, "shaders asked {} times", h.shader_questions.get());
            h.refusals
        };
        use Refusal::*;
        // Waits: a host without in-list waits; a met label with no producer still ends the list.
        assert_eq!(refusals(false, &[draw(), wait(DATA, 0x8c), draw()], false, false), [WaitNotNative]);
        // A release that raises an item, then an unproved value: items come first.
        assert_eq!(refusals(true, &[release(DATA, 1, 2), wait(DATA, 7)], false, false), [WaitItems, WaitStopped]);
        // The list's CP writes the label with another value.
        let write = packet(op::WRITE_DATA, &[5 << 8, DATA as u32, 0, 5]);
        assert_eq!(refusals(true, &[write, wait(DATA, 7)], false, false), [WaitOpenWrite, WaitStopped]);
        // A shader may write it; nobody does.
        assert_eq!(refusals(true, &[draw(), wait(DATA, 7)], true, false), [WaitShaders, WaitStopped]);
        assert_eq!(refusals(true, &[draw(), wait(DATA, 7)], false, false), [WaitNoProducer, WaitStopped]);
        // An empty list costs no submit: only the stop is told.
        assert_eq!(refusals(true, &[wait(DATA, 7)], false, false), [WaitStopped]);
        // Reads: LOAD pairs a shader may write, then submitted work that still may.
        let load = packet(op::LOAD_SH_REG_INDEX, &[DATA as u32, 0, 1]);
        assert_eq!(refusals(true, &[draw(), load.clone()], true, false), [ReadShaders]);
        assert_eq!(refusals(true, &[draw(), load.clone()], true, true), [ReadShaders, ReadStopped]);
        assert_eq!(refusals(true, &[draw(), load], false, false), []);
    }

    #[test]
    fn a_load_waits_for_whoever_writes_its_pairs() {
        let load = packet(op::LOAD_SH_REG_INDEX, &[DATA as u32, 0, 1]);
        // Nobody: the list goes on.
        let (mut w, mut h) = (walk(), Fake::default());
        h.put(DATA, &[0x8c, 1]);
        start(&mut w, &mut h, &[draw(), load.clone(), draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(2, Seal::BufferEnd)]);
        // The list itself, by a shader or by the CP; then the submitted work.
        for by_cp in [false, true] {
            let (mut w, mut h) = (walk(), Fake::default());
            let pairs = Range { start: DATA, bytes: 8 };
            let before = if by_cp { packet(op::WRITE_DATA, &[5 << 8, DATA as u32, 0, 0x8c, 2]) } else { draw() };
            h.shader_writes = if by_cp { vec![] } else { vec![pairs] };
            h.pending = vec![pairs];
            start(&mut w, &mut h, &[before, load.clone(), draw()]);
            assert_eq!(w.run(&mut h), Walked::Stopped(Stop::Memory(pairs)));
            assert_eq!(h.seals(), [(1, Seal::Load)]);
            h.put(DATA, &[0x8c, 2]);
            h.pending.clear();
            assert_eq!(w.run(&mut h), Walked::Done);
            let list = &h.lists[1].0;
            assert_eq!(list.register(list.work()[0].state, Bank::Shader, 0x8c), 2);
        }
    }

    #[test]
    fn registers_the_cp_copies_are_read_or_left_open() {
        let copy = |source: u32, register: u32| packet(op::COPY_DATA, &[source, DATA as u32, 0, register, 0]);
        let (mut w, mut h) = (walk(), Fake::default());
        let source = Range { start: DATA, bytes: 4 };
        h.pending = vec![source];
        start(&mut w, &mut h, &[draw(), copy(1, 0xb000 + 4 * 0x90), draw(), copy(1, 0x28000 + 4 * 0x200), draw(), copy(3, 0x28000), draw()]);
        // (The shader register does not stop the walk.)
        assert_eq!(w.run(&mut h), Walked::Stopped(Stop::Memory(source)));
        let first = &h.lists[0].0;
        assert_eq!(first.deferred(first.work()[2].state), [Deferred { register: 0x90, by: 1 }]);
        h.pending.clear();
        h.put(DATA, &[42]);
        assert_eq!(w.run(&mut h), Walked::Done);
        let next = &h.lists[1].0;
        assert_eq!(next.register(next.work()[1].state, Bank::Context, 0x200), 42);
        assert!(matches!(h.problems[..], [Problem::UnknownRegister { register: 0x28000, .. }]));
    }

    #[test]
    fn a_stopped_packet_keeps_the_words_it_was_fetched_with() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.full = true;
        let flip = |buffer: u32| packet(op::NOP, &[crate::opcodes::DS_MAGIC, crate::opcodes::pop::FLIP, 1, buffer, 0, 77, 0]);
        // (Too long to be copied on entering.)
        let mut packets = vec![draw(), flip(3), draw()];
        packets.extend(std::iter::repeat_n(packet(op::NOP, &[0; 100]), 6));
        start(&mut w, &mut h, &packets);
        assert_eq!(w.run(&mut h), Walked::Stopped(Stop::Flip { handle: 1 }));
        assert_eq!(h.seals(), [(1, Seal::Display)]);
        h.put(A + 4 * draw().len() as u64, &flip(9));
        h.full = false;
        assert_eq!(w.run(&mut h), Walked::Done);
        let list = &h.lists[1].0;
        assert!(matches!(list.work()[0].node.op, Op::Frame(Frame::Flip { buffer: 3, argument: 77, .. })));
        assert_eq!(list.items(), [(0, 1)]);
        assert_eq!(list.work().len(), 1, "the flip ends its own list");
        assert_eq!(h.seals(), [(1, Seal::Display), (1, Seal::Display), (1, Seal::BufferEnd)]);
    }

    #[test]
    fn interrupts_are_items_and_plain_labels_are_not() {
        let (mut w, mut h) = (walk(), Fake::default());
        start(&mut w, &mut h, &[release(DATA, 1, 0), draw(), release(DATA, 2, 2)]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.lists[0].0.items(), [(2, 1)]);
    }

    #[test]
    fn a_rewind_reads_what_the_title_appended() {
        let (mut w, mut h) = (walk(), Fake::default());
        let rewind = packet(op::REWIND, &[0]);
        start(&mut w, &mut h, &[draw(), rewind.clone(), packet(op::NOP, &[0, 0])]);
        let at = A + 4 * draw().len() as u64;
        assert_eq!(w.run(&mut h), Walked::Stopped(Stop::Rewind(at)));
        h.put(at + 4 * rewind.len() as u64, &draw());
        h.put(at + 4, &[1 << 31]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(1, Seal::Rewind), (2, Seal::BufferEnd)]);
    }

    /// A branch decides once: its target is waited for, not what it compared.
    #[test]
    fn a_taken_branch_replaces_its_buffer() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.put(B, &[draw(), draw()].concat());
        h.put(DATA, &[1]);
        let target = Range { start: B, bytes: 24 };
        h.pending = vec![target];
        let branch = packet(op::INDIRECT_BUFFER, &[3 << 8, DATA as u32, 0, u32::MAX, 0, 1, 0, B as u32, 0, 6, 0, 0, 0]);
        start(&mut w, &mut h, &[draw(), branch, draw(), draw(), draw()]);
        assert_eq!(w.run(&mut h), Walked::Stopped(Stop::Memory(target)));
        h.put(DATA, &[2]);
        h.pending.clear();
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(1, Seal::Branch), (2, Seal::BufferEnd)]);
        // (Announced before its words are read: the submitted buffer, then the target.)
        assert_eq!(h.entered.borrow().len(), 2);
        assert_eq!(h.entered.borrow()[1], target);
    }

    /// A register an indirect draw writes is unknown in the next list as well, until it is set.
    #[test]
    fn a_register_a_draw_writes_stays_unknown_over_a_seal() {
        let (mut w, mut h) = (walk(), Fake::default());
        let indirect = packet(op::DRAW_INDEX_INDIRECT, &[0, 0x8c, 0, 0]);
        let set = packet(op::SET_SH_REG, &[0x8c, 5]);
        start(&mut w, &mut h, &[indirect, draw(), wait(DATA, 1), draw(), set, draw()]);
        assert!(matches!(w.run(&mut h), Walked::Stopped(_)));
        h.put(DATA, &[1]);
        assert_eq!(w.run(&mut h), Walked::Done);
        let deferred = |l: &WorkList, k: usize| l.deferred(l.work()[k].state).iter().map(|d| (d.register, d.by)).collect::<Vec<_>>();
        assert_eq!(deferred(&h.lists[0].0, 1), [(0x8c, 0), (0x9f, 0)]);
        let next = &h.lists[1].0;
        assert_eq!(deferred(next, 1), [(0x8c, Deferred::EARLIER), (0x9f, Deferred::EARLIER)]);
        assert_eq!(deferred(next, 2), [(0x9f, Deferred::EARLIER)]);
        assert_eq!(next.register(next.work()[2].state, Bank::Shader, 0x8c), 5);
    }

    /// A packet cut short reads the words after it, copied buffer or not.
    #[test]
    fn a_short_packet_reads_on() {
        for pad in [0, 600] {
            let (mut w, mut h) = (walk(), Fake::default());
            let mut short = vec![3 << 30 | 1 << 16 | op::DRAW_INDEX_OFFSET_2 << 8, 9, 5];
            short.extend(packet(op::NOP, &[0]));
            let mut packets = vec![short];
            packets.extend((0..pad / 2).map(|_| packet(op::NOP, &[0])));
            start(&mut w, &mut h, &packets);
            assert_eq!(w.run(&mut h), Walked::Done);
            let nop = 3 << 30 | op::NOP << 8;
            assert_eq!(h.lists[0].0.work()[0].node.op, Op::Draw(Draw::IndexOffset { count: nop, first: 5 }));
        }
    }

    #[test]
    fn bad_words_end_their_buffer_only() {
        let (mut w, mut h) = (walk(), Fake::default());
        h.put(B, &[draw(), vec![1 << 30]].concat());
        start(&mut w, &mut h, &[packet(op::INDIRECT_BUFFER, &[B as u32, 0, 4]), draw()]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(2, Seal::BufferEnd)]);
        assert!(matches!(h.problems[..], [Problem::BadHeader { .. }]));
        // A buffer that calls itself.
        let (mut w, mut h) = (walk(), Fake::default());
        start(&mut w, &mut h, &[draw(), packet(op::INDIRECT_BUFFER, &[A as u32, 0, 7])]);
        assert_eq!(w.run(&mut h), Walked::Done);
        assert_eq!(h.seals(), [(DEPTH + 1, Seal::BufferEnd)]);
        assert!(matches!(h.problems[..], [Problem::TooDeep { .. }]));
    }

    /// The packets a recursive walk with a plain register file runs, with the registers at each.
    fn plain(h: &Fake, state: &mut GuestState<RegisterState>, at: u64, words: u32, out: &mut Vec<(u64, RegisterState)>) {
        let (mut cur, mut end) = (at, at + 4 * u64::from(words));
        while cur < end {
            let header = Header::new(h.word(cur));
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    cur += 4;
                    continue;
                }
                _ => panic!(),
            };
            let read = |i: u64| h.word(cur + 4 * (1 + i));
            let node = ir::decode(cur, h.word(cur), n, &read);
            cur += 4 * (n + 1);
            match node.op {
                Op::Nop => {}
                Op::State(State::Load { bank, address, pairs }) => (0..u64::from(pairs)).for_each(|i| state.load(bank, (h.word(address + 8 * i), h.word(address + 8 * i + 4)))),
                Op::State(s) => assert!(state.apply(&s, &|i| h.word(node.source.address + 4 * (1 + i)))),
                Op::Control(Control::Conditional { address, words }) => cur += if h.word(address) == 0 { 4 * u64::from(words) } else { 0 },
                Op::Control(Control::Buffer { address, words, chain: false }) => plain(h, state, address, words, out),
                Op::Control(Control::Buffer { address, words, chain: true }) => (cur, end) = (address, address + 4 * u64::from(words)),
                _ => out.push((node.source.address, state.registers.clone())),
            }
        }
    }

    #[test]
    fn random_streams_give_a_plain_walks_states() {
        let mut seed = 12345u64;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % u64::from(n)) as u32
        };
        let (mut stops, mut seals) = (0, HashSet::new());
        for round in 0..300 {
            let mut h = Fake::default();
            for k in 0..64 {
                h.put(DATA + 8 * k, &[random(0x300), random(1000)]);
            }
            let labels = DATA + 0x1000;
            for k in 0..8 {
                h.put(labels + 4 * k, &[random(2)]);
            }
            let mut stream = |calls: bool, count: u32| {
                let mut v: Vec<u32> = Vec::new();
                for _ in 0..count {
                    let k = random(100);
                    let p = match k {
                        0..25 => draw(),
                        25..45 => packet(op::SET_SH_REG, &[random(0x300), random(99), random(99)]),
                        45..60 => packet(op::SET_CONTEXT_REG, &[random(0x1000), random(99), random(99), random(99)]),
                        60..65 => packet(op::SET_UCONFIG_REG, &[random(0x1000), random(99)]),
                        65..75 => packet(op::LOAD_SH_REG_INDEX, &[DATA as u32 + 8 * random(60), 0, 1 + random(4)]),
                        75..80 => packet(op::CLEAR_STATE, &[0]),
                        80..85 => packet(op::COND_EXEC, &[labels as u32 + 4 * random(8), 0, 0, draw().len() as u32]).into_iter().chain(draw()).collect(),
                        85..92 => release(DATA + 0x2000, 1, 0),
                        92..94 => vec![0xffff_1000],
                        94..97 if calls => packet(op::INDIRECT_BUFFER, &[B as u32 + 0x8000 * random(4), 0, 0]),
                        _ => packet(op::DISPATCH_DIRECT, &[1, 1, 1, 0]),
                    };
                    v.extend(p);
                }
                v
            };
            let inner: Vec<Vec<u32>> = (0..4).map(|k| stream(false, 4 + 40 * k)).collect();
            let mut outer = stream(true, 200);
            // (The calls' lengths.)
            for i in 0..outer.len() - 3 {
                if outer[i] == 3 << 30 | 2 << 16 | op::INDIRECT_BUFFER << 8 {
                    let k = (outer[i + 1] - B as u32) / 0x8000;
                    outer[i + 3] = inner[k as usize].len() as u32;
                }
            }
            for (k, v) in inner.iter().enumerate() {
                h.put(B + 0x8000 * k as u64, v);
            }
            h.put(A, &outer);
            let mut state = GuestState::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS);
            let mut want = Vec::new();
            plain(&h, &mut state, A, outer.len() as u32, &mut want);

            let mut w = Walk::new(Builder::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS), [5, 40, 1 << 14][round % 3]);
            w.enter(&h, A, outer.len() as u32);
            // Some memory is written by earlier work, and for a while not yet.
            h.pending = (0..round as u64 % 4).map(|k| Range { start: DATA + 64 * k, bytes: 16 }).collect();
            h.shader_writes = if round % 2 == 0 { vec![Range { start: DATA + 100, bytes: 40 }] } else { vec![] };
            while let Walked::Stopped(stop) = w.run(&mut h) {
                let Stop::Memory(r) = stop else { panic!("{stop:?}") };
                h.pending.retain(|p| !p.overlaps(r));
                stops += 1;
            }
            let got: Vec<(&WorkList, &Work)> = h.lists.iter().flat_map(|(l, _)| l.work().iter().map(move |x| (l, x))).collect();
            assert_eq!(got.len(), want.len());
            for ((list, work), (at, registers)) in got.iter().zip(&want) {
                assert_eq!(work.node.source.address, *at);
                for (bank, n) in [(Bank::Context, SIZES[0]), (Bank::Shader, SIZES[1]), (Bank::Uconfig, SIZES[2])] {
                    let words: Vec<u32> = (0..n).map(|i| registers.read(bank, i)).collect();
                    assert_eq!(list.first_mismatch(work.state, bank, &words), None, "round {round} at {at:#x} {bank:?}");
                }
            }
            assert!(h.problems.is_empty(), "{:?}", h.problems);
            seals.extend(h.lists.iter().map(|l| l.1));
        }
        assert!(stops > 100, "{stops}");
        for why in [Seal::Load, Seal::Conditional, Seal::Length, Seal::BufferEnd] {
            assert!(seals.contains(&why), "{why:?}");
        }
    }

    /// The whole front end's cost a packet: the walk, the decoding, the list.
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn walk_cost() {
        struct Flat(Vec<u32>, Option<WorkList>, usize, usize);
        impl Host for Flat {
            fn entering(&self, _: Range) {}
            fn readable(&self, r: Range) -> bool {
                r.start >= A && r.start + r.bytes <= A + 4 * self.0.len() as u64
            }
            fn word(&self, at: u64) -> u32 {
                self.0[((at - A) / 4) as usize]
            }
            fn words(&self, at: u64, n: u64, to: &mut Vec<u32>) {
                let first = ((at - A) / 4) as usize;
                to.extend_from_slice(&self.0[first..first + n as usize]);
            }
            fn pending(&self, _: Range) -> bool {
                false
            }
            fn shaders_write(&self, _: &WorkList, _: Range) -> bool {
                false
            }
            fn passes(&self, _: &Wait) -> bool {
                true
            }
            fn shown(&self, _: i32, _: i32) -> bool {
                false
            }
            fn item(&mut self, _: &Node) -> Item {
                Item::None
            }
            fn start_instance_register(&self, _: &GuestState<TrackedRegisters>) -> Option<u32> {
                None
            }
            fn submit(&mut self, list: WorkList, _: Seal) -> Option<WorkList> {
                self.2 += list.work().len();
                self.3 += 1;
                self.1.replace(list)
            }
            fn problem(&mut self, p: Problem) {
                panic!("{p:?}");
            }
        }
        // (Demon's Souls': 19 nodes a list, 1.6 state packets a node.)
        let mut words = Vec::new();
        let mut packets = 0;
        for k in 0..12_600u32 {
            words.extend(packet(op::SET_SH_REG, &[0x8c + k % 3 * 0x40, k, k + 1, k + 2, k + 3]));
            if k % 5 < 3 {
                words.extend(packet(op::SET_CONTEXT_REG, &[0x200 + k % 256, k, k]));
                packets += 1;
            }
            words.extend(if k % 19 == 18 { release(DATA, k, 0) } else { draw() });
            packets += 2;
        }
        let mut h = Flat(words, None, 0, 0);
        let mut w = Walk::new(Builder::new(SIZES[0], SIZES[1], SIZES[2], &DEFAULTS), 19);
        let mut best = u128::MAX;
        for _ in 0..200 {
            (h.2, h.3) = (0, 0);
            let t = std::time::Instant::now();
            let words = h.0.len() as u32;
            w.enter(&h, A, words);
            assert_eq!(w.run(&mut h), Walked::Done);
            best = best.min(t.elapsed().as_nanos());
        }
        println!("walk: {:.1} ns a work node, {:.1} a packet ({} nodes, {} lists, {packets} packets)", best as f64 / h.2 as f64, best as f64 / f64::from(packets), h.2, h.3);
    }
}
