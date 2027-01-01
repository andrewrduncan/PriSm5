//! The guest work IR (ARCH-SPEC.md §3): one typed node per guest packet, in guest terms.
//!
//! A node holds what the packet says, never what a host does with it: guest addresses, register
//! numbers of gfx10.1, raw event types and cache-action words. Values that come from guest memory
//! (indirect arguments, register pairs, conditions) are named by address, not read here: when they
//! may be read is the consumer's question (§10 B1, §11 F1).
//!
//! Nodes are small and `Copy`. Bulk payload (register values, WRITE_DATA's data, marker text)
//! stays in the packet's words, named by a [`Body`]; whoever holds the node holds the words.

use crate::opcodes::{DS_MAGIC, op, pop};
use crate::pm4::{DispatchIndirectAddress, WaitAddress, WaitComparison};
use crate::registers::Bank;

/// Payload words `[first, first + count)` of the node's own packet (word 0 follows the header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Body {
    pub first: u32,
    pub count: u32,
}

impl Body {
    /// The payload of a packet of `n` words from word `first` on.
    #[inline]
    fn rest(first: u32, n: u64) -> Self {
        Self { first, count: (n as u32).saturating_sub(first) }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.count == 0
    }

    /// The payload word index of the body's word `i`.
    #[inline]
    pub fn word(self, i: u32) -> u64 {
        u64::from(self.first) + u64::from(i)
    }
}

/// Where a node's packet lies in guest memory: its header's address and its length in words,
/// the header included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub address: u64,
    pub words: u32,
}

/// Register, index and base state. None of these does work by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// SET_*_REG[_INDEX]: consecutive registers from `first`.
    Set { bank: Bank, first: u32, values: Body },
    /// LOAD_*_REG[_INDEX] in the pair form: `pairs` {offset, value} pairs at `address`.
    Load { bank: Bank, address: u64, pairs: u32 },
    IndexType(u32),
    IndexBase(u64),
    IndexCount(u32),
    /// NUM_INSTANCES; 0 counts as 1, as the CP takes it.
    Instances(u32),
    DrawIndirectBase(u64),
    DispatchIndirectBase(u64),
    /// CLEAR_STATE: the context bank to its defaults.
    ClearContext,
    /// Saves and restores the whole context bank.
    Context(ContextStack),
    /// The compute queue's shader bank to zero.
    ResetShader,
    /// CONTEXT_CONTROL: changes nothing our state model holds.
    ContextControl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextStack {
    Clear,
    Push,
    Pop,
    PushClear,
    Unknown(u32),
}

/// Draws. Direct draws' index ranges and instance counts resolve against the state before them
/// (`pm4::DirectDraw`); indirect ones' arguments are in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    Auto { count: u32 },
    Indexed { count: u32, address: u64 },
    IndexOffset { count: u32, first: u32 },
    Indirect { indexed: bool, offset: u32, locations: Locations },
    IndirectMulti { indexed: bool, offset: u32, locations: Locations, draw_index: DrawIndex, max_count: u32, count_address: Option<u64>, stride: u32 },
    /// DRAW_INDEX_MULTI_AUTO, and the private multi-instanced form: no backend draws them yet.
    MultiAuto,
    MultiInstanced,
}

/// SH registers the CP writes an indirect draw's base vertex and start instance to. 0: none named
/// (for the start instance, the bound shader's own slot is used then).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Locations {
    pub base_vertex: u32,
    pub start_instance: u32,
}

/// A multi-draw's word 3: the SH register each draw's number goes to, if enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawIndex(pub u32);

impl DrawIndex {
    /// The register draw `i` of the packet finds its number in, and the number.
    #[inline]
    pub fn register(self, i: u32) -> Option<(u32, u32)> {
        let loc = self.0 & 0xffff;
        (self.0 & (1 << 31) != 0 && loc != 0).then_some((loc, i))
    }
}

impl Draw {
    /// The bytes of one argument record in memory.
    #[inline]
    pub const fn record_bytes(indexed: bool) -> u64 {
        if indexed { 20 } else { 16 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    Direct { groups: [u32; 3], initiator: u32 },
    Indirect { arguments: DispatchIndirectAddress, initiator: u32 },
}

/// Memory, register and GDS operations the CP performs itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// WRITE_DATA. `destination` is DST_SEL (0 register, 1/2/5 memory, 3 GDS).
    Write { destination: u32, fixed_address: bool, address: u64, data: Body },
    /// COPY_DATA, with its raw source and destination selections.
    Copy { source: u32, destination: u32, wide: bool, from: u64, to: u64 },
    /// DMA_DATA / CP DMA.
    Dma(Dma),
    /// Texture streaming feedback (our Agc writer's private packet).
    LodStats { buffer: u64, size: u32, flags: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dma {
    /// Words 0 and 5: selections, address spaces and increments, length.
    pub control: u32,
    pub command: u32,
    pub from: u64,
    pub to: u64,
}

impl Dma {
    #[inline]
    pub const fn source(self) -> u32 {
        (self.control >> 29) & 3
    }
    #[inline]
    pub const fn destination(self) -> u32 {
        (self.control >> 20) & 3
    }
    #[inline]
    pub const fn bytes(self) -> u64 {
        (self.command & 0x03ff_ffff) as u64
    }
    #[inline]
    pub const fn from_register(self) -> bool {
        (self.command >> 26) & 1 != 0
    }
    #[inline]
    pub const fn to_register(self) -> bool {
        (self.command >> 27) & 1 != 0
    }
    #[inline]
    pub const fn from_fixed(self) -> bool {
        (self.command >> 28) & 1 != 0
    }
    #[inline]
    pub const fn to_fixed(self) -> bool {
        (self.command >> 29) & 1 != 0
    }
}

/// Ordering of GPU work, in the guest's own words. A backend derives its barriers from them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sync {
    /// EVENT_WRITE: the event word; occlusion counter dumps name where they go.
    Event { event: u32, counters: Option<u64> },
    /// ACQUIRE_MEM: its cache actions (GCR_CNTL, the packet's last word) are in the packet's words.
    Acquire { words: Body },
    /// PFP_SYNC_ME.
    PfpSyncMe,
}

impl Sync {
    pub const ZPASS_DONE: u32 = 0x15;
    pub const PIXEL_PIPE_STAT_DUMP: u32 = 0x39;
    /// The place of ACQUIRE_MEM's GCR_CNTL in its words, and that word's GL2_WB: the L2 is written back.
    pub const GCR_WORD: u32 = 6;
    pub const GCR_GL2_WB: u32 = 1 << 15;
}

/// RELEASE_MEM: a label or timestamp after the work before it, cache actions, an interrupt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    /// Word 0: event type and cache actions.
    pub event: u32,
    /// Word 1: destination, interrupt and data selections.
    pub select: u32,
    pub address: u64,
    pub data: u64,
    /// The interrupt's context id.
    pub context: u32,
}

impl Release {
    #[inline]
    pub const fn interrupt(self) -> u32 {
        (self.select >> 24) & 7
    }
    #[inline]
    pub const fn data_kind(self) -> u32 {
        (self.select >> 29) & 7
    }
    /// The CPU sees it happen: an interrupt is raised once the value is written.
    #[inline]
    pub const fn raises(self) -> bool {
        !matches!(self.interrupt(), 0 | 3)
    }
    /// Whether it writes the L2 back (GCR_CNTL's GL2_WB) before its label: the title's CPU may
    /// read what the work before it wrote once it sees the label.
    #[inline]
    pub const fn writes_l2_back(self) -> bool {
        self.event >> 21 & 1 != 0
    }

    /// A label at the bottom of the pipe with no cache action and no interrupt (address, value,
    /// bytes): nothing but a wait on it orders anything after it.
    #[inline]
    pub fn plain_label(self) -> Option<(u64, u64, u8)> {
        if self.event & 0x3f != 0x28 || (self.event >> 12) & 0x1fff != 0 || self.raises() {
            return None;
        }
        match self.data_kind() {
            1 => Some((self.address, self.data & 0xffff_ffff, 4)),
            2 => Some((self.address, self.data, 8)),
            _ => None,
        }
    }
}

/// WAIT_REG_MEM[64].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    pub at: WaitAddress,
    pub test: WaitComparison,
}

/// Where the walk goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// INDIRECT_BUFFER; `chain`: it replaces the rest of the buffer it is in.
    Buffer { address: u64, words: u32, chain: bool },
    /// A branch on memory, COND_INDIRECT_BUFFER's form or the private one ([`Branch`]).
    Branch { arguments: Body },
    /// COND_EXEC: `words` are skipped if the word at `address` is 0.
    Conditional { address: u64, words: u32 },
    /// REWIND: the parser stops until the packet's valid bit is set.
    Rewind { valid: bool },
    /// SET_PREDICATION.
    Predication { control: u32, address: u64, count: u32 },
}

/// The words of [`Control::Branch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Branch {
    pub function: u32,
    pub compare: u64,
    pub mask: u64,
    pub reference: u64,
    pub then: (u64, u32),
    pub otherwise: (u64, u32),
}

impl Branch {
    pub fn decode(arguments: Body, read: &impl Fn(u64) -> u32) -> Self {
        let w = |i: u32| read(arguments.word(i));
        let pair = |i: u32| u64::from(w(i)) | (u64::from(w(i + 1)) << 32);
        Self {
            function: (w(0) >> 8) & 7,
            compare: pair(1),
            mask: pair(3),
            reference: pair(5),
            then: (pair(7), w(9) & 0xf_ffff),
            otherwise: (pair(10), w(12) & 0xf_ffff),
        }
    }
}

/// Display and frame bookkeeping (our Agc writer's private packets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    Flip { handle: i32, buffer: i32, mode: u32, argument: i64 },
    WaitSafe { handle: i32, buffer: i32 },
    Workload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    Push { text: Body },
    Set { text: Body },
    Pop,
}

/// One guest operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    State(State),
    Draw(Draw),
    Dispatch(Dispatch),
    Memory(Memory),
    Sync(Sync),
    Release(Release),
    Wait(Wait),
    Control(Control),
    Frame(Frame),
    Marker(Marker),
    Nop,
    /// Known to the decoder, modelled by nothing yet: never dropped silently.
    Unmodelled,
    /// An unknown opcode, or an unknown private operation.
    Unknown { private: Option<u32> },
}

/// A packet, decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    pub source: Source,
    pub header: u32,
    pub op: Op,
}

impl Node {
    #[inline]
    pub const fn opcode(&self) -> u32 {
        crate::pm4::Header::new(self.header).opcode()
    }

    /// Payload words: the packet without its header.
    #[inline]
    pub const fn payload(&self) -> u64 {
        self.source.words as u64 - 1
    }

    /// The header's predicate bit: the packet runs only if SET_PREDICATION's test says so.
    #[inline]
    pub const fn predicated(self) -> bool {
        self.header & 1 != 0
    }

    /// What follows may be decoded only once this node has been executed, because the words after
    /// it, or which words come after it, depend on memory (§10 B1). A `Wait` is a barrier only
    /// while it is not known to be satisfied, a register `Load` only while its pairs may still be
    /// written; both are the walker's to judge.
    #[inline]
    pub const fn ends_decoding(self) -> bool {
        matches!(
            self.op,
            Op::Control(Control::Branch { .. } | Control::Conditional { .. } | Control::Rewind { .. })
        )
    }
}

/// Decodes the packet of header `header` and `n` payload words at `address`.
///
/// `read(i)` gives payload word `i`. Only words the node keeps are read, each once, so a caller
/// may read live guest memory. A packet shorter than its form reads past its end, as the CP's
/// own fetch does; `read` decides what that finds.
#[inline]
pub fn decode(address: u64, header: u32, n: u64, read: &impl Fn(u64) -> u32) -> Node {
    let opcode = crate::pm4::Header::new(header).opcode();
    Node { source: Source { address, words: n as u32 + 1 }, header, op: decode_op(opcode, header, n, read) }
}

#[inline]
fn pair(read: &impl Fn(u64) -> u32, i: u64) -> u64 {
    u64::from(read(i)) | (u64::from(read(i + 1)) << 32)
}

#[inline]
fn decode_op(opcode: u32, header: u32, n: u64, read: &impl Fn(u64) -> u32) -> Op {
    let set = |bank| Op::State(State::Set { bank, first: read(0) & 0xffff, values: Body::rest(1, n) });
    let load = |bank| Op::State(State::Load { bank, address: pair(read, 0), pairs: read(2) });
    match opcode {
        op::NOP if n >= 2 && read(0) == DS_MAGIC => private(read(1), n, read),
        op::NOP => Op::Nop,
        op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => set(Bank::Context),
        op::SET_SH_REG | op::SET_SH_REG_INDEX => set(Bank::Shader),
        op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => set(Bank::Uconfig),
        op::LOAD_CONTEXT_REG_INDEX => load(Bank::Context),
        op::LOAD_SH_REG_INDEX => load(Bank::Shader),
        op::LOAD_UCONFIG_REG => load(Bank::Uconfig),
        op::SET_CONFIG_REG | op::SET_SH_REG_OFFSET => Op::Unmodelled,
        // (A translation prefetch hint; global data share atomics, which no title we run has been
        // seen to depend on and we have no data share for: `sceAgcAcbAtomicGds_0900`.)
        op::PRIME_UTCL2 | op::ATOMIC_GDS => Op::Unmodelled,
        op::CLEAR_STATE => Op::State(State::ClearContext),
        op::CONTEXT_CONTROL => Op::State(State::ContextControl),
        op::PFP_SYNC_ME => Op::Sync(Sync::PfpSyncMe),
        op::EVENT_WRITE => {
            let event = read(0);
            let dump = matches!(event & 0x3f, Sync::ZPASS_DONE | Sync::PIXEL_PIPE_STAT_DUMP) && n >= 3;
            Op::Sync(Sync::Event { event, counters: dump.then(|| pair(read, 1) & !7) })
        }
        op::ACQUIRE_MEM => Op::Sync(Sync::Acquire { words: Body::rest(0, n) }),
        op::INDEX_TYPE => Op::State(State::IndexType(read(0))),
        op::INDEX_BASE => Op::State(State::IndexBase(pair(read, 0))),
        op::INDEX_BUFFER_SIZE => Op::State(State::IndexCount(read(0))),
        op::NUM_INSTANCES => Op::State(State::Instances(read(0).max(1))),
        op::SET_BASE => {
            // Index 1 is the indirect arguments' base, of dispatches when the header's shader
            // type is compute; our Agc writer names the dispatches' base index 2.
            let index = read(0) & 0xf;
            let base = pair(read, 1);
            Op::State(if index == 2 || (index == 1 && header & 2 != 0) {
                State::DispatchIndirectBase(base)
            } else {
                State::DrawIndirectBase(base)
            })
        }
        op::SET_PREDICATION => Op::Control(Control::Predication {
            control: read(0),
            address: pair(read, 1),
            count: if n >= 4 { read(3) } else { 0 },
        }),
        op::DRAW_INDEX_AUTO => Op::Draw(Draw::Auto { count: read(0) }),
        op::DRAW_INDEX_2 => Op::Draw(Draw::Indexed { count: read(3), address: pair(read, 1) }),
        op::DRAW_INDEX_OFFSET_2 => Op::Draw(Draw::IndexOffset { count: read(2), first: read(1) }),
        op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => {
            let locations = read(1);
            Op::Draw(Draw::Indirect {
                indexed: opcode == op::DRAW_INDEX_INDIRECT,
                offset: read(0),
                locations: Locations { base_vertex: locations & 0xffff, start_instance: locations >> 16 },
            })
        }
        op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => {
            let draw_index = read(3);
            Op::Draw(Draw::IndirectMulti {
                indexed: opcode == op::DRAW_INDEX_INDIRECT_MULTI,
                offset: read(0),
                locations: Locations { base_vertex: read(1) & 0xffff, start_instance: read(2) & 0xffff },
                draw_index: DrawIndex(draw_index),
                max_count: read(4),
                count_address: (draw_index & (1 << 30) != 0).then(|| pair(read, 5)),
                stride: read(7),
            })
        }
        op::DRAW_INDEX_MULTI_AUTO => Op::Draw(Draw::MultiAuto),
        op::DISPATCH_DIRECT => Op::Dispatch(Dispatch::Direct { groups: [read(0), read(1), read(2)], initiator: read(3) }),
        op::DISPATCH_INDIRECT => {
            let arguments = DispatchIndirectAddress::decode(n, read);
            Op::Dispatch(Dispatch::Indirect { arguments, initiator: read(arguments.initiator_index()) })
        }
        op::WRITE_DATA => {
            let control = read(0);
            Op::Memory(Memory::Write {
                destination: (control >> 8) & 0xf,
                fixed_address: (control >> 16) & 1 != 0,
                address: pair(read, 1),
                data: Body::rest(3, n),
            })
        }
        op::COPY_DATA => {
            let control = read(0);
            Op::Memory(Memory::Copy {
                source: control & 0xf,
                destination: (control >> 8) & 0xf,
                wide: (control >> 16) & 1 != 0,
                from: pair(read, 1),
                to: pair(read, 3),
            })
        }
        op::DMA_DATA => Op::Memory(Memory::Dma(Dma { control: read(0), command: read(5), from: pair(read, 1), to: pair(read, 3) })),
        op::RELEASE_MEM => Op::Release(Release {
            event: read(0),
            select: read(1),
            address: pair(read, 2) & !3,
            data: pair(read, 4),
            context: read(6),
        }),
        op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
            let at = WaitAddress::decode(opcode == op::WAIT_REG_MEM64, read);
            Op::Wait(Wait { at, test: at.comparison(read) })
        }
        op::COND_EXEC => Op::Control(Control::Conditional { address: pair(read, 0), words: read(3) & 0x3fff }),
        // COND_INDIRECT_BUFFER shares the opcode, with 13 payload words.
        op::INDIRECT_BUFFER if n >= 13 => Op::Control(Control::Branch { arguments: Body { first: 0, count: 13 } }),
        op::INDIRECT_BUFFER => {
            let control = read(2);
            Op::Control(Control::Buffer { address: pair(read, 0) & !3, words: control & 0xf_ffff, chain: control & (1 << 20) != 0 })
        }
        op::REWIND => Op::Control(Control::Rewind { valid: read(0) & (1 << 31) != 0 }),
        _ => Op::Unknown { private: None },
    }
}

/// A private packet: its arguments follow the magic word and the operation.
fn private(operation: u32, n: u64, read: &impl Fn(u64) -> u32) -> Op {
    let a = |i: u64| read(2 + i);
    let args = Body::rest(2, n);
    match operation {
        pop::FLIP => Op::Frame(Frame::Flip { handle: a(0) as i32, buffer: a(1) as i32, mode: a(2), argument: pair(read, 5) as i64 }),
        pop::WAIT_SAFE_FOR_RENDERING => Op::Frame(Frame::WaitSafe { handle: a(0) as i32, buffer: a(1) as i32 }),
        pop::WORKLOADS_ACTIVE | pop::WORKLOAD_COMPLETE | pop::WORKLOAD_INACTIVE => Op::Frame(Frame::Workload),
        pop::PUSH_MARKER => Op::Marker(Marker::Push { text: Body::rest(3, n) }),
        pop::SET_MARKER => Op::Marker(Marker::Set { text: Body::rest(3, n) }),
        pop::POP_MARKER => Op::Marker(Marker::Pop),
        pop::BRANCH => Op::Control(Control::Branch { arguments: args }),
        pop::DRAW_INDEX_MULTI_INSTANCED => Op::Draw(Draw::MultiInstanced),
        pop::LOD_STATS => Op::Memory(Memory::LodStats { buffer: pair(read, 2), size: a(2), flags: a(3) }),
        pop::ACB_RESET => Op::State(State::ResetShader),
        pop::CONTEXT_STATE => Op::State(State::Context(match a(0) {
            0 => ContextStack::Clear,
            1 => ContextStack::Push,
            2 => ContextStack::Pop,
            3 => ContextStack::PushClear,
            other => ContextStack::Unknown(other),
        })),
        other => Op::Unknown { private: Some(other) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_release_says_whether_it_writes_the_l2_back() {
        let r = |event| Release { event, select: 1 << 29, address: 0x1000, data: 1, context: 0 };
        assert!(!r(0x528).writes_l2_back() && r(0x528).plain_label().is_some());
        assert!(r(0x528 | 1 << 21).writes_l2_back() && r(0x528 | 1 << 21).plain_label().is_none());
        // An invalidate of the L2 alone (GL2_INV) writes nothing back.
        assert!(!r(0x528 | 1 << 20).writes_l2_back());
    }

    fn header(opcode: u32, n: usize) -> u32 {
        3 << 30 | (n as u32 - 1) << 16 | opcode << 8
    }

    /// Decodes a packet, panicking on a read past its payload or on a word read twice: a live
    /// command buffer may change between two reads.
    fn node(opcode: u32, words: &[u32]) -> Node {
        let seen = std::cell::RefCell::new(vec![false; words.len()]);
        decode(0x1000, header(opcode, words.len()), words.len() as u64, &|i| {
            assert!(!std::mem::replace(&mut seen.borrow_mut()[i as usize], true), "word {i} read twice");
            words[i as usize]
        })
    }

    #[test]
    fn nodes_stay_small() {
        assert!(std::mem::size_of::<Op>() <= 56, "{}", std::mem::size_of::<Op>());
        assert!(std::mem::size_of::<Node>() <= 80, "{}", std::mem::size_of::<Node>());
    }

    #[test]
    fn register_writes_name_their_words() {
        let n = node(op::SET_SH_REG, &[0x2000_008c, 5, 6]);
        assert_eq!(n.op, Op::State(State::Set { bank: Bank::Shader, first: 0x8c, values: Body { first: 1, count: 2 } }));
        assert_eq!(n.source, Source { address: 0x1000, words: 4 });
        let n = node(op::LOAD_CONTEXT_REG_INDEX, &[0x10, 2, 7]);
        assert_eq!(n.op, Op::State(State::Load { bank: Bank::Context, address: 0x2_0000_0010, pairs: 7 }));
    }

    #[test]
    fn set_base_takes_its_kind_from_the_shader_type_or_our_index() {
        let words = [1u32, 0x40, 1];
        let at = |h: u32, w: [u32; 3]| decode(0, h, 3, &|i| w[i as usize]).op;
        assert_eq!(at(header(op::SET_BASE, 3), words), Op::State(State::DrawIndirectBase(0x1_0000_0040)));
        assert_eq!(at(header(op::SET_BASE, 3) | 2, words), Op::State(State::DispatchIndirectBase(0x1_0000_0040)));
        assert_eq!(at(header(op::SET_BASE, 3), [2, 0x40, 1]), Op::State(State::DispatchIndirectBase(0x1_0000_0040)));
    }

    #[test]
    fn draws_keep_guest_units() {
        assert_eq!(node(op::DRAW_INDEX_2, &[99, 0x10, 1, 36, 0]).op, Op::Draw(Draw::Indexed { count: 36, address: 0x1_0000_0010 }));
        assert_eq!(node(op::DRAW_INDEX_OFFSET_2, &[99, 12, 36, 0]).op, Op::Draw(Draw::IndexOffset { count: 36, first: 12 }));
        assert_eq!(
            node(op::DRAW_INDEX_INDIRECT, &[0x40, 0x9d_009c, 0, 0]).op,
            Op::Draw(Draw::Indirect { indexed: true, offset: 0x40, locations: Locations { base_vertex: 0x9c, start_instance: 0x9d } })
        );
        let w = [0x40, 0x9c, 0x9d, 1 << 31 | 1 << 30 | 0x9e, 8, 0x100, 2, 0, 0];
        let Op::Draw(Draw::IndirectMulti { indexed, draw_index, max_count, count_address, stride, .. }) = node(op::DRAW_INDIRECT_MULTI, &w).op else { panic!() };
        assert_eq!((indexed, max_count, count_address, stride), (false, 8, Some(0x2_0000_0100), 0));
        assert_eq!(draw_index.register(3), Some((0x9e, 3)));
        assert_eq!(DrawIndex(0x9e).register(3), None);
        let w = [0x40, 0, 0, 0, 8, 0x100, 2, 24, 0];
        assert!(matches!(node(op::DRAW_INDEX_INDIRECT_MULTI, &w).op, Op::Draw(Draw::IndirectMulti { count_address: None, stride: 24, .. })));
    }

    #[test]
    fn dispatches_read_the_form_of_their_queue() {
        assert_eq!(node(op::DISPATCH_DIRECT, &[1, 2, 3, 0x8001]).op, Op::Dispatch(Dispatch::Direct { groups: [1, 2, 3], initiator: 0x8001 }));
        assert_eq!(
            node(op::DISPATCH_INDIRECT, &[0x20, 0x8001]).op,
            Op::Dispatch(Dispatch::Indirect { arguments: DispatchIndirectAddress::Offset(0x20), initiator: 0x8001 })
        );
        assert_eq!(
            node(op::DISPATCH_INDIRECT, &[0x20, 1, 0x41]).op,
            Op::Dispatch(Dispatch::Indirect { arguments: DispatchIndirectAddress::Absolute(0x1_0000_0020), initiator: 0x41 })
        );
    }

    #[test]
    fn releases_tell_plain_labels_from_the_rest() {
        let label = |w: [u32; 7]| match node(op::RELEASE_MEM, &w).op {
            Op::Release(r) => r.plain_label(),
            _ => panic!(),
        };
        assert_eq!(label([0x600_0528, 0x4001_0000, 0x6de0, 0x12, 0x747_44ea, 8, 0]), Some((0x12_0000_6de0, 0x8_0747_44ea, 8)));
        assert_eq!(label([0x528, 0x2000_0000, 0x6de0, 0x12, 7, 1, 0]), Some((0x12_0000_6de0, 7, 4)));
        assert_eq!(label([0x528, 0x6001_0000, 0x4b_6a80, 0x12, 0, 0, 0]), None, "a timestamp");
        assert_eq!(label([0x528, 0x4201_0000, 0x6de0, 0x12, 7, 0, 0]), None, "an interrupt");
        assert_eq!(label([0x528 | 1 << 14, 0x4001_0000, 0x6de0, 0x12, 7, 0, 0]), None, "a cache action");
        assert_eq!(label([0x514, 0x4001_0000, 0x6de0, 0x12, 7, 0, 0]), None, "a cache flush event");
    }

    #[test]
    fn indirect_buffers_chain_call_or_branch() {
        assert_eq!(node(op::INDIRECT_BUFFER, &[0x1003, 2, 1 << 20 | 64]).op, Op::Control(Control::Buffer { address: 0x2_0000_1000, words: 64, chain: true }));
        let w = [3 << 8, 0x10, 0, 0xff, 0, 7, 0, 0x100, 0, 8 | 1 << 28, 0x200, 0, 9];
        let hardware = node(op::INDIRECT_BUFFER, &w);
        assert!(hardware.ends_decoding());
        let private: Vec<u32> = [DS_MAGIC, pop::BRANCH].into_iter().chain(w).collect();
        let ours = node(op::NOP, &private);
        let args = |n: Node, words: &[u32]| match n.op {
            Op::Control(Control::Branch { arguments }) => Branch::decode(arguments, &|i| words[i as usize]),
            _ => panic!(),
        };
        let want = Branch { function: 3, compare: 0x10, mask: 0xff, reference: 7, then: (0x100, 8), otherwise: (0x200, 9) };
        assert_eq!(args(hardware, &w), want);
        assert_eq!(args(ours, &private), want);
    }

    #[test]
    fn private_packets_and_plain_nops() {
        assert_eq!(node(op::NOP, &[1, 2]).op, Op::Nop);
        assert_eq!(node(op::NOP, &[DS_MAGIC]).op, Op::Nop, "too short to be ours");
        assert_eq!(node(op::NOP, &[DS_MAGIC, pop::FLIP, 3, 1, 0, 9, 1]).op, Op::Frame(Frame::Flip { handle: 3, buffer: 1, mode: 0, argument: 0x1_0000_0009 }));
        assert_eq!(node(op::NOP, &[DS_MAGIC, pop::PUSH_MARKER, 0, 0x41]).op, Op::Marker(Marker::Push { text: Body { first: 3, count: 1 } }));
        assert_eq!(node(op::NOP, &[DS_MAGIC, 77]).op, Op::Unknown { private: Some(77) });
        assert_eq!(node(0xee, &[0]).op, Op::Unknown { private: None });
    }

    #[test]
    fn waits_and_conditions() {
        let Op::Wait(w) = node(op::WAIT_REG_MEM, &[0x13, 0x40, 1, 5, 0xff, 4]).op else { panic!() };
        assert!(w.at.compares_memory() && w.test.satisfied(0x105) && !w.test.satisfied(6));
        assert_eq!(node(op::COND_EXEC, &[0x40, 1, 0, 0xffff_0010]).op, Op::Control(Control::Conditional { address: 0x1_0000_0040, words: 0x10 }));
        assert!(node(op::REWIND, &[0]).ends_decoding());
        assert_eq!(node(op::EVENT_WRITE, &[0x15, 0x47, 1]).op, Op::Sync(Sync::Event { event: 0x15, counters: Some(0x1_0000_0040) }));
        assert_eq!(node(op::EVENT_WRITE, &[0x407]).op, Op::Sync(Sync::Event { event: 0x407, counters: None }));
    }

    /// The cost of decoding, over a frame's usual mix: register writes mostly, draws, labels.
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn decode_cost() {
        let kinds = [(op::SET_SH_REG, 5), (op::SET_SH_REG, 3), (op::DRAW_INDEX_INDIRECT, 4), (op::SET_CONTEXT_REG, 3), (op::SET_SH_REG, 9), (op::DRAW_INDEX_OFFSET_2, 4), (op::RELEASE_MEM, 7), (op::DISPATCH_DIRECT, 4)];
        let mut words = Vec::new();
        let mut at = Vec::new();
        for k in 0..8192usize {
            let (opcode, n) = kinds[(k * 7 + k / 13) % kinds.len()];
            at.push((words.len(), 3 << 30 | (n - 1) << 16 | opcode << 8, u64::from(n)));
            words.extend((0..=n).map(|w| w * 64 + k as u32 % 32));
        }
        let mut best = u128::MAX;
        for _ in 0..500 {
            let t = std::time::Instant::now();
            for &(a, h, n) in &at {
                let read = |i: u64| words[a + 1 + i as usize];
                // (As the command processor's walk reads: through a closure it was handed.)
                let read: &dyn Fn(u64) -> u32 = std::hint::black_box(&read);
                std::hint::black_box(decode(a as u64 * 4, h, n, &read));
            }
            best = best.min(t.elapsed().as_nanos());
        }
        println!("decode: {:.1} ns a packet", best as f64 / at.len() as f64);
    }
}
