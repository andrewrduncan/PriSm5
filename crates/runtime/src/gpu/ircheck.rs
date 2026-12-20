//! `DS_IR_CHECK=1`: the work IR against the command processor, packet by packet (ARCH-SPEC §12,
//! M4's first gate). Each packet is decoded into a node (`guest_gpu::ir`) and the node alone
//! advances a second copy of the guest state; at every draw and dispatch the two states must be
//! the same, and wherever the command processor has worked out what a packet asks for, the node
//! must say the same. Both read one copy of the packet's words, and values from memory are those
//! the command processor read, so nothing but the decoding can differ. A difference panics.

use super::cp::{ChunkState, Space};
use super::exec::DrawArgs;
use guest_gpu::ir::{self, Control, Dispatch, Draw, Memory, Node, Op, State};
use guest_gpu::registers::{Bank, ControlState};
use guest_gpu::state::GuestState;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IR_CHECK").ok().as_deref() == Some("1"))
}

pub fn bank(space: Space) -> Bank {
    match space {
        Space::Ctx => Bank::Context,
        Space::Sh => Bank::Shader,
        Space::Uc => Bank::Uconfig,
    }
}

/// What was compared, for the log: a run that never met a kind has not checked it.
const KINDS: [&str; 12] = ["states at commands", "direct draws", "draws left to the GPU", "indirect records", "indirect draws", "dispatches", "indirect dispatches", "CP memory", "releases", "waits", "control", "register loads"];
static CHECKED: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];

fn count(kind: usize) {
    let n = CHECKED[kind].fetch_add(1, Ordering::Relaxed) + 1;
    if kind == 0 && n.is_power_of_two() {
        crate::info!("IR check: {}", line());
    }
}

pub fn line() -> String {
    let v: Vec<String> = KINDS.iter().zip(&CHECKED).map(|(k, c)| format!("{k} {}", c.load(Ordering::Relaxed))).collect();
    format!("{}; all matched", v.join(", "))
}

/// The record the command processor read for the indirect draw being run.
#[derive(Clone, Copy)]
struct Record {
    words: [u32; 5],
    /// The SH register the start instance goes to: the packet's, else the bound shader's.
    start_instance: u32,
    /// The draw's number in its packet.
    number: u32,
}

pub struct IrCheck {
    state: GuestState,
    node: Option<Node>,
    record: Option<Record>,
}

impl IrCheck {
    pub fn new(context: usize, shader: usize, uconfig: usize, defaults: &'static [(u32, u32)]) -> Self {
        Self { state: GuestState::new(context, shader, uconfig, defaults), node: None, record: None }
    }

    /// The state replaced by a whole one (a chunk's start, a walk gone back).
    pub fn set_state(&mut self, s: &ChunkState) {
        let r = &mut self.state.registers;
        r.replace(Bank::Context, &s.regs.ctx);
        r.replace(Bank::Shader, &s.regs.sh);
        r.replace(Bank::Uconfig, &s.regs.uc);
        r.control = s.control();
    }

    pub fn set_contexts(&mut self, banks: &[Vec<u32>]) {
        self.state.set_contexts(banks);
    }

    /// A packet starts: the node of the packet it is in, to hand to `end` (an indirect buffer's
    /// packets run inside it).
    pub fn begin(&mut self, node: Node) -> Option<Node> {
        self.record = None;
        self.node.replace(node)
    }

    pub fn end(&mut self, read: &impl Fn(u64) -> u32, outer: Option<Node>) {
        if let Some(Node { op: Op::State(s), .. }) = self.node {
            self.state.apply(&s, read);
        }
        self.node = outer;
        self.record = None;
    }

    /// The states before a command: registers, index, instance and base state.
    pub fn compare_state(&self, queue: &str, regs: &super::cp::Regs, control: ControlState) {
        for (bank, legacy) in [(Bank::Context, &regs.ctx), (Bank::Shader, &regs.sh), (Bank::Uconfig, &regs.uc)] {
            if let Some((index, ours, theirs)) = self.state.registers.first_mismatch(bank, legacy) {
                panic!("IR check [{queue}] {:x?}: {bank:?} register {index:#x} is {ours:#x} in the IR's state, {theirs:#x} in the command processor's", self.node);
            }
        }
        assert_eq!(self.state.registers.control, control, "IR check [{queue}] {:x?}: index and base state", self.node);
        count(0);
    }

    /// The operation as the command processor read it from the packet's words.
    pub fn same(&self, legacy: Op) {
        let Some(node) = &self.node else { panic!("IR check: {legacy:x?} outside a packet") };
        assert_eq!(node.op, legacy, "IR check: the packet at {:#x}", node.source.address);
        count(match legacy {
            Op::Dispatch(Dispatch::Direct { .. }) => 5,
            Op::Dispatch(_) => 6,
            Op::Memory(_) => 7,
            Op::Release(_) => 8,
            Op::Wait(_) => 9,
            _ => 10,
        });
    }

    /// A branch's words, from its own decoder.
    pub fn same_branch(&self, legacy: ir::Branch, read: &impl Fn(u64) -> u32) {
        // (The command processor's reader starts at the branch's first word.)
        let Some(Node { op: Op::Control(Control::Branch { arguments }), .. }) = self.node else { panic!("IR check: a branch that {:x?} is not", self.node) };
        let ours = ir::Branch::decode(arguments, &|i| read(i - u64::from(arguments.first)));
        assert_eq!(ours, legacy, "IR check: a branch");
        count(10);
    }

    /// LOAD_*_REG's range, and the pairs read there.
    pub fn load(&mut self, space: Space, address: u64, pairs: u32) {
        let want = Op::State(State::Load { bank: bank(space), address, pairs });
        assert_eq!(self.node.map(|n| n.op), Some(want), "IR check: register pairs");
        count(11);
    }

    /// The command processor wrote a register. State packets apply themselves (`end`); a load's
    /// pairs and a draw's user data take the values it read from memory, the registers are the
    /// node's to name.
    pub fn register_written(&mut self, space: Space, index: u32, value: u32) {
        let b = bank(space);
        match self.node.map(|n| n.op) {
            Some(Op::State(State::Load { bank, .. })) => {
                assert_eq!(bank, b, "IR check: a load's register bank");
                self.state.load(bank, (index, value));
            }
            Some(Op::State(_)) => {}
            Some(Op::Draw(d)) => {
                let r = self.record.unwrap_or_else(|| panic!("IR check: {d:x?} wrote SH register {index:#x} with no record read"));
                let (Draw::Indirect { indexed, locations, .. } | Draw::IndirectMulti { indexed, locations, .. }) = d else { panic!("IR check: {d:x?} wrote a register") };
                let (bv, si) = if indexed { (r.words[3], r.words[4]) } else { (r.words[2], r.words[3]) };
                let number = match d {
                    Draw::IndirectMulti { draw_index, .. } => draw_index.register(r.number),
                    _ => None,
                };
                let named = (locations.base_vertex != 0 && (index, value) == (locations.base_vertex, bv))
                    || (r.start_instance != 0 && (index, value) == (r.start_instance, si))
                    || number == Some((index, value));
                assert!(space == Space::Sh && named, "IR check: {d:x?} of {:x?} wrote {space:?} register {index:#x} = {value:#x}", r.words);
                self.state.registers.write(b, index as usize, value);
            }
            Some(Op::Memory(Memory::Write { destination: 0, .. } | Memory::Copy { destination: 0, .. })) | None => self.state.registers.write(b, index as usize, value),
            Some(other) => panic!("IR check: {other:x?} wrote {space:?} register {index:#x}"),
        }
    }

    /// The argument record the command processor read at `address` for the draw it makes next.
    pub fn indirect_record(&mut self, address: u64, words: [u32; 5], shader_location: u32) {
        let base = self.state.registers.control.draw_indirect_base;
        let (first, number, locations) = match self.node.map(|n| n.op) {
            Some(Op::Draw(Draw::Indirect { offset, locations, .. })) => (base + u64::from(offset), 0, locations),
            Some(Op::Draw(Draw::IndirectMulti { indexed, offset, locations, max_count, stride, .. })) => {
                let first = base + u64::from(offset);
                let stride = if stride != 0 { u64::from(stride) } else { Draw::record_bytes(indexed) };
                let number = address.wrapping_sub(first) / stride;
                assert!(number < u64::from(max_count), "IR check: record {number} of at most {max_count}");
                (first + number * stride, number as u32, locations)
            }
            other => panic!("IR check: an indirect record for {other:x?}"),
        };
        assert_eq!(first, address, "IR check: an indirect record's address");
        let start_instance = if locations.start_instance != 0 { locations.start_instance } else { shader_location };
        self.record = Some(Record { words, start_instance, number });
        count(3);
    }

    /// A draw as handed to the executor.
    pub fn draw(&self, a: &DrawArgs) {
        let Some(Op::Draw(d)) = self.node.map(|n| n.op) else { panic!("IR check: {a:x?} drawn by {:x?}", self.node) };
        let c = &self.state.registers.control;
        let (indexed, offset) = match d {
            Draw::Auto { .. } | Draw::Indexed { .. } | Draw::IndexOffset { .. } => {
                let ours = self.state.direct(&d).map(|r| DrawArgs { count: r.count, instances: r.instances, index: r.index, base_vertex: None, first_instance: 0, base_inst: None, gpu: None });
                assert_eq!(ours.as_ref(), Some(a), "IR check: {d:x?}");
                return count(1);
            }
            Draw::Indirect { indexed, offset, .. } | Draw::IndirectMulti { indexed, offset, .. } => (indexed, offset),
            Draw::MultiAuto | Draw::MultiInstanced => panic!("IR check: {d:x?} drawn"),
        };
        let size = if indexed { self.state.index_size().expect("IR check: an indexed draw of no index size") } else { 0 };
        if let Some(address) = a.gpu {
            let ours = DrawArgs { count: if indexed { c.index_count } else { 3 }, instances: 1, index: indexed.then_some((c.index_base, size)), base_vertex: Some(0), first_instance: 0, base_inst: None, gpu: Some(c.draw_indirect_base + u64::from(offset)) };
            assert_eq!(&ours, a, "IR check: {d:x?} at {address:#x}");
            return count(2);
        }
        let r = self.record.unwrap_or_else(|| panic!("IR check: {d:x?} drawn with no record read"));
        let w = r.words;
        let (index, bv, si) = if indexed { (Some((c.index_base + u64::from(w[2]) * u64::from(size), size)), w[3], w[4]) } else { (None, w[2], w[3]) };
        // (The start instance is Vulkan's first instance or in the register it goes to.)
        let in_register = r.start_instance != 0 && a.base_inst.is_none();
        let ours = DrawArgs { count: w[0], instances: w[1], index, base_vertex: Some(bv as i32), first_instance: if in_register { 0 } else { si }, base_inst: a.base_inst, gpu: None };
        assert_eq!(&ours, a, "IR check: {d:x?}");
        if let Some(slot) = a.base_inst {
            assert_eq!(u32::from(slot) + 0x8C, r.start_instance, "IR check: {d:x?}: the start instance's user-data word");
        }
        count(4);
    }
}
