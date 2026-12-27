//! `DS_IR_CHECK=1`: the work IR against the command processor, packet by packet (ARCH-SPEC §12,
//! M4's first gate). The command processor executes nodes (`guest_gpu::ir`); here each node alone
//! advances a second copy of the guest state in a work list (`guest_gpu::worklist`), and at every
//! draw and dispatch the version the list holds for it must be the command processor's state, as
//! must the draws the node and that state ask for and those handed to the executor. Both read one copy of the packet's words, and values from memory are
//! those the command processor read. A difference panics. (That a node says what its packet's
//! words say was checked against the command processor's own decoding while it had one: the
//! commit that introduced this file.)
//!
//! `DS_IR_CHECK=2` builds the lists alike but leaves out the comparison of states, which reads every
//! register bank at every command: for what building costs without it in the caches.

use super::cp::{ChunkState, Space};
use super::exec::DrawArgs;
use guest_gpu::ir::{Control, Draw, Memory, Node, Op, State};
use guest_gpu::registers::{Bank, ControlState, Registers};
use guest_gpu::worklist::{Builder, NotApplied, WorkList};
use std::sync::atomic::{AtomicU64, Ordering};

fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS_IR_CHECK").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

pub fn on() -> bool {
    mode() != 0
}

/// Whether the states are compared (the tests do, with the check off elsewhere).
fn comparing() -> bool {
    mode() != 2
}

pub fn bank(space: Space) -> Bank {
    match space {
        Space::Ctx => Bank::Context,
        Space::Sh => Bank::Shader,
        Space::Uc => Bank::Uconfig,
    }
}

/// What was compared, for the log: a run that never met a kind has not checked it.
/// (With `DS_IR_CHECK=2` the states are only counted, and the line says so.)
const KINDS: [&str; 6] = ["states at commands", "direct draws", "draws left to the GPU", "indirect records", "indirect draws", "register loads"];
static CHECKED: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];

fn count(kind: usize) {
    let n = CHECKED[kind].fetch_add(1, Ordering::Relaxed) + 1;
    if kind == 0 && n.is_power_of_two() {
        crate::info!("IR check: {}; {}", line(), super::cp::early_passes());
    }
}

pub fn line() -> String {
    let v: Vec<String> = KINDS.iter().zip(&CHECKED).map(|(k, c)| format!("{k} {}", c.load(Ordering::Relaxed))).collect();
    let [lists, work, bytes] = [0, 1, 2].map(|k| LISTS[k].load(Ordering::Relaxed));
    let [runs, commands, long] = [0, 1, 2].map(|k| RUNS[k].load(Ordering::Relaxed));
    let [versions, ctx, sh, uc] = [0, 1, 2, 3].map(|k| VERSIONS[k].load(Ordering::Relaxed));
    let [work_ns, work_n, state_ns, state_n] = [0, 1, 2, 3].map(|k| PUSHES[k].load(Ordering::Relaxed) as f64);
    let mean = |ns: f64, n: f64| if n > 0.0 { ns / n - clock_ns() } else { 0.0 };
    let (work_ns, state_ns, each) = (mean(work_ns, work_n), mean(state_ns, state_n), state_n / work_n.max(1.0));
    format!(
        "{}; {}; {lists} work lists sealed ({}; of up to 1, 16, 256, 4096 and more nodes: {}), {work} nodes, {} bytes a node, {runs} runs of {commands} draws and dispatches ({long} in runs of 64 or more), {versions} versions (context changed in {ctx}, shader {sh}, uconfig {uc}); building them {:.0} ns a work node (1 push in {SAMPLE} timed: its own push {work_ns:.0} ns, {each:.1} state packets at {state_ns:.0} ns; medians {:.0} and {:.0}), sealing one {:.0} ns (median {:.0})",
        v.join(", "),
        if comparing() { "all matched" } else { "states NOT COMPARED (DS_IR_CHECK=2), the rest matched" },
        SEALS.iter().zip(&SEALED).map(|(k, c)| format!("{k} {}", c.load(Ordering::Relaxed))).collect::<Vec<_>>().join(", "),
        LENGTHS.iter().map(|c| c.load(Ordering::Relaxed).to_string()).collect::<Vec<_>>().join(", "),
        bytes / work.max(1),
        work_ns + each * state_ns,
        median(0),
        median(1),
        mean(SEAL_NS.load(Ordering::Relaxed) as f64, lists as f64),
        median(2)
    )
}

/// The sealed lists' runs, the draws and dispatches in them, and those in runs of 64 or more.
static RUNS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// State versions of the sealed lists, and how many of them changed the context, shader and
/// uconfig banks.
static VERSIONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// One push to the builder in this many is timed (a prime: packets come in patterns).
const SAMPLE: u32 = 61;
/// The timed pushes: work nodes' ns and count, state packets' ns and count.
static PUSHES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Taking sealed lists from the builder, each timed.
static SEAL_NS: AtomicU64 = AtomicU64::new(0);

/// The timed pushes of work nodes and of state packets, and the seals, by their time, in steps of 4 ns (the last:
/// more): a thread preempted in one moves the mean, not the median.
static TIMES: [[AtomicU64; 256]; 3] = [const { [const { AtomicU64::new(0) }; 256] }; 3];

fn median(kind: usize) -> f64 {
    let n: Vec<u64> = TIMES[kind].iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let half = n.iter().sum::<u64>() / 2;
    let mut seen = 0;
    let at = n.iter().position(|&c| {
        seen += c;
        seen > half
    });
    at.map_or(0.0, |k| k as f64 * 4.0 + 2.0 - clock_ns())
}

/// What timing nothing reads.
fn clock_ns() -> f64 {
    static NS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| (0..1000).map(|_| std::time::Instant::now().elapsed().as_nanos() as f64).sum::<f64>() / 1000.0)
}

/// The record the command processor read for the indirect draw being run.
#[derive(Clone, Copy)]
struct Record {
    words: [u32; 5],
    /// The SH register the start instance goes to: the packet's, else the bound shader's.
    start_instance: u32,
    /// The draw's number in its packet.
    number: u32,
    /// Whether the draw is made with its base vertex and its first instance (`cp::firsts_taken`).
    kept: [bool; 2],
    /// The register its base vertex goes to though the packet names none (`tune base_word`; 0: none).
    base_register: u32,
}

/// Why a list was sealed: ARCH-SPEC §10's front-end barriers, the end of a command buffer the title
/// submitted, or its length. (A parallel run's commands are in its workers' lists, and a stretch
/// recorded past a wait meets no barrier: the lengths are the front end's only without both.)
#[derive(Clone, Copy)]
pub enum Seal {
    /// A label wait memory did not satisfy at once.
    Wait,
    Branch,
    Conditional,
    /// Not yet valid when met.
    Rewind,
    BufferEnd,
    Length,
}

const SEALS: [&str; 6] = ["waits", "branches", "COND_EXECs", "REWINDs", "buffer ends", "length"];
static SEALED: [AtomicU64; SEALS.len()] = [const { AtomicU64::new(0) }; SEALS.len()];
/// Sealed lists by their work nodes: up to 1, 16, 256, 4096, more.
static LENGTHS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Work nodes of a list at most.
const LIST: usize = 1 << 14;
/// Lists sealed, their work nodes and their bytes.
static LISTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub struct IrCheck {
    builder: Builder,
    spare: Option<WorkList>,
    /// The work node of the packet being run.
    work: Option<u32>,
    node: Option<Node>,
    record: Option<Record>,
    pushes: u32,
}

// (Cold and out of line: the command processor's hot functions hold only the test that it is on.)
impl IrCheck {
    pub fn new(context: usize, shader: usize, uconfig: usize, defaults: &'static [(u32, u32)]) -> Self {
        Self { builder: Builder::new(context, shader, uconfig, defaults), spare: None, work: None, node: None, record: None, pushes: 0 }
    }

    fn push(&mut self, node: Node, read: &impl Fn(u64) -> u32) -> Result<Option<u32>, NotApplied> {
        self.pushes = self.pushes.wrapping_add(1);
        if self.pushes % SAMPLE != 0 {
            return self.builder.push(node, read);
        }
        let t = std::time::Instant::now();
        let r = self.builder.push(node, read);
        let ns = t.elapsed().as_nanos() as u64;
        // (NOPs are neither.)
        if let Some(k) = if matches!(node.op, Op::State(_)) { Some(2) } else { r.as_ref().is_ok_and(Option::is_some).then_some(0) } {
            PUSHES[k].fetch_add(ns, Ordering::Relaxed);
            TIMES[k / 2][(ns as usize / 4).min(255)].fetch_add(1, Ordering::Relaxed);
            PUSHES[k + 1].fetch_add(1, Ordering::Relaxed);
        }
        r
    }

    /// The state replaced by a whole one (a chunk's start, a walk gone back).
    pub fn set_state(&mut self, s: &ChunkState) {
        let r = &mut self.builder.state_mut().registers;
        r.replace(Bank::Context, &s.regs.ctx);
        r.replace(Bank::Shader, &s.regs.sh);
        r.replace(Bank::Uconfig, &s.regs.uc);
        *r.control_mut() = s.control;
    }

    pub fn set_contexts(&mut self, banks: &[Vec<u32>]) {
        self.builder.state_mut().set_contexts(banks);
    }

    /// A packet starts: the node of the packet it is in, to hand to `end` (an indirect buffer's
    /// packets run inside it).
    #[cold]
    #[inline(never)]
    pub fn begin(&mut self, node: Node, read: &impl Fn(u64) -> u32) -> Option<Node> {
        self.record = None;
        if !matches!(node.op, Op::State(_)) {
            if self.builder.list().work().len() >= LIST {
                self.seal(Seal::Length);
            }
            self.work = self.push(node, read).ok().expect("only state can be refused");
        }
        self.node.replace(node)
    }

    /// Work nodes in the list being built.
    #[cfg(test)]
    pub fn open(&self) -> usize {
        self.builder.list().work().len()
    }

    /// The list ends here; nothing if it is empty.
    #[cold]
    #[inline(never)]
    pub fn seal(&mut self, why: Seal) {
        if self.builder.list().is_empty() {
            return;
        }
        let spare = self.spare.take();
        let t = std::time::Instant::now();
        let (list, _) = self.builder.take(spare);
        let ns = t.elapsed().as_nanos() as u64;
        SEAL_NS.fetch_add(ns, Ordering::Relaxed);
        TIMES[2][(ns as usize / 4).min(255)].fetch_add(1, Ordering::Relaxed);
        let n = list.work().len();
        for (c, n) in LISTS.iter().zip([1, n, list.bytes()]) {
            c.fetch_add(n as u64, Ordering::Relaxed);
        }
        SEALED[why as usize].fetch_add(1, Ordering::Relaxed);
        LENGTHS[[1, 16, 256, 4096].iter().filter(|&&most| n > most).count()].fetch_add(1, Ordering::Relaxed);
        let (n, banks) = list.versions();
        for (c, n) in VERSIONS.iter().zip([n, banks[0], banks[1], banks[2]]) {
            c.fetch_add(n as u64, Ordering::Relaxed);
        }
        for run in list.runs() {
            let work = &list.work()[run.start as usize..run.end as usize];
            let commands = work.iter().filter(|w| !matches!(w.node.op, Op::Marker(_))).count() as u64;
            for (c, n) in RUNS.iter().zip([1, commands, if commands >= 64 { commands } else { 0 }]) {
                c.fetch_add(n, Ordering::Relaxed);
            }
        }
        self.work = None;
        self.spare = Some(list);
    }

    #[cold]
    #[inline(never)]
    pub fn end(&mut self, read: &impl Fn(u64) -> u32, outer: Option<Node>) {
        match self.node.map(|n| n.op) {
            Some(Op::Control(Control::Branch { .. })) => self.seal(Seal::Branch),
            Some(Op::Control(Control::Conditional { .. })) => self.seal(Seal::Conditional),
            Some(Op::Control(Control::Rewind { valid: false })) => self.seal(Seal::Rewind),
            _ => {}
        }
        if let Some(node @ Node { op: Op::State(_), .. }) = self.node {
            // (A pop without a push: the command processor leaves its state too.)
            let _ = self.push(node, read);
        }
        self.node = outer;
        self.record = None;
    }

    /// The states before a command, as its work list holds it and as the command processor does:
    /// registers, index, instance and base state.
    #[cold]
    #[inline(never)]
    pub fn compare_state(&self, queue: &str, regs: &super::cp::Regs, control: ControlState) {
        if !comparing() {
            return count(0);
        }
        let list = self.builder.list();
        let state = list.work()[self.work.expect("a command is work") as usize].state;
        for (bank, legacy) in [(Bank::Context, &regs.ctx), (Bank::Shader, &regs.sh), (Bank::Uconfig, &regs.uc)] {
            if let Some((index, ours, theirs)) = list.first_mismatch(state, bank, legacy) {
                panic!("IR check [{queue}] {:x?}: {bank:?} register {index:#x} is {ours:#x} in the IR's state, {theirs:#x} in the command processor's", self.node);
            }
        }
        assert_eq!(*list.control(state), control, "IR check [{queue}] {:x?}: index and base state", self.node);
        count(0);
    }

    /// LOAD_*_REG's range, and the pairs read there.
    #[cold]
    #[inline(never)]
    pub fn load(&mut self, space: Space, address: u64, pairs: u32) {
        let want = Op::State(State::Load { bank: bank(space), address, pairs });
        assert_eq!(self.node.map(|n| n.op), Some(want), "IR check: register pairs");
        count(5);
    }

    /// The command processor wrote a register. State packets apply themselves (`end`); a load's
    /// pairs and a draw's user data take the values it read from memory, the registers are the
    /// node's to name.
    #[cold]
    #[inline(never)]
    pub fn register_written(&mut self, space: Space, index: u32, value: u32) {
        let b = bank(space);
        match self.node.map(|n| n.op) {
            Some(Op::State(State::Load { bank, .. })) => {
                assert_eq!(bank, b, "IR check: a load's register bank");
                self.builder.load(bank, (index, value));
            }
            Some(Op::State(_)) => {}
            // (Before the record is read: `cp::base_vertex_write`.)
            Some(Op::Draw(Draw::Indirect { locations, .. } | Draw::IndirectMulti { locations, .. })) if locations.base_vertex == 0 && self.record.is_none() => {
                assert!(space == Space::Sh && value == 0, "IR check: a draw wrote {space:?} register {index:#x} = {value:#x} with no record read");
                self.builder.write(b, index, value);
            }
            Some(Op::Draw(d)) => {
                let r = self.record.unwrap_or_else(|| panic!("IR check: {d:x?} wrote SH register {index:#x} with no record read"));
                let (Draw::Indirect { indexed, locations, .. } | Draw::IndirectMulti { indexed, locations, .. }) = d else { panic!("IR check: {d:x?} wrote a register") };
                let (bv, si) = if indexed { (r.words[3], r.words[4]) } else { (r.words[2], r.words[3]) };
                let number = match d {
                    Draw::IndirectMulti { draw_index, .. } => draw_index.register(r.number),
                    _ => None,
                };
                let named = (locations.base_vertex != 0 && (index, value) == (locations.base_vertex, bv))
                    || (r.base_register != 0 && (index, value) == (r.base_register, bv))
                    || (r.start_instance != 0 && (index, value) == (r.start_instance, si))
                    || number == Some((index, value));
                assert!(space == Space::Sh && named, "IR check: {d:x?} of {:x?} wrote {space:?} register {index:#x} = {value:#x}", r.words);
                self.builder.write(b, index, value);
            }
            Some(Op::Memory(Memory::Write { destination: 0, .. } | Memory::Copy { destination: 0, .. })) | None => self.builder.write(b, index, value),
            Some(other) => panic!("IR check: {other:x?} wrote {space:?} register {index:#x}"),
        }
    }

    /// The registers the indirect draw being run names (None: no indirect draw).
    pub fn locations(&self) -> Option<guest_gpu::ir::Locations> {
        match self.node.map(|n| n.op) {
            Some(Op::Draw(Draw::Indirect { locations, .. } | Draw::IndirectMulti { locations, .. })) => Some(locations),
            _ => None,
        }
    }

    /// The argument record the command processor read at `address` for the draw it makes next.
    #[cold]
    #[inline(never)]
    pub fn indirect_record(&mut self, address: u64, words: [u32; 5], shader_location: u32, kept: [bool; 2], base_register: u32) {
        let base = self.builder.state().registers.control().draw_indirect_base;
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
        let base_register = if locations.base_vertex == 0 { base_register } else { 0 };
        self.record = Some(Record { words, start_instance, number, kept: [kept[0] && base_register == 0, kept[1]], base_register });
        count(3);
    }

    /// A draw as handed to the executor.
    #[cold]
    #[inline(never)]
    pub fn draw(&self, a: &DrawArgs) {
        let Some(Op::Draw(d)) = self.node.map(|n| n.op) else { panic!("IR check: {a:x?} drawn by {:x?}", self.node) };
        let c = self.builder.state().registers.control();
        let (indexed, offset) = match d {
            Draw::Auto { .. } | Draw::Indexed { .. } | Draw::IndexOffset { .. } => {
                let ours = self.builder.state().direct(&d).map(|r| DrawArgs { count: r.count, instances: r.instances, index: r.index, base_vertex: None, first_instance: 0, base_inst: None, gpu: None });
                assert_eq!(ours.as_ref(), Some(a), "IR check: {d:x?}");
                return count(1);
            }
            Draw::Indirect { indexed, offset, .. } | Draw::IndirectMulti { indexed, offset, .. } => (indexed, offset),
            Draw::MultiAuto | Draw::MultiInstanced => panic!("IR check: {d:x?} drawn"),
        };
        let size = if indexed { self.builder.state().index_size().expect("IR check: an indexed draw of no index size") } else { 0 };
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
        let ours = DrawArgs { count: w[0], instances: w[1], index, base_vertex: Some(if r.kept[0] { bv as i32 } else { 0 }), first_instance: if in_register || !r.kept[1] { 0 } else { si }, base_inst: a.base_inst, gpu: None };
        assert_eq!(&ours, a, "IR check: {d:x?}");
        if let Some(slot) = a.base_inst {
            assert_eq!(u32::from(slot) + 0x8C, r.start_instance, "IR check: {d:x?}: the start instance's user-data word");
        }
        count(4);
    }
}
