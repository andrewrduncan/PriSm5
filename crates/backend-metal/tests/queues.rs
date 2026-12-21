//! The backend end to end without drawing: work lists built as the front end builds them, run
//! through the queues, against guest memory that is a plain buffer.

use backend_metal::{MetalBackend, MetalHost};
use backend_metal::queue::Gpu;
use gpu_backend::*;
use guest_gpu::ir::{Body, Dispatch, Node, Op, Release, Source, Wait};
use guest_gpu::pm4::{WaitAddress, WaitComparison};
use guest_gpu::worklist::Builder;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SIZES: [usize; 3] = [0x2000, 0x400, 0x4000];

struct Host(Range<u64>);
impl backend_metal::cp::Guest for Host {
    fn valid(&self, a: u64, n: u64) -> bool {
        a >= self.0.start && a + n <= self.0.end
    }
    fn gpu_clock(&self) -> u64 {
        42
    }
}
impl MetalHost for Host {
    fn present(&self, _: &FlipItem) -> PresentResult {
        PresentResult::Presented
    }
    fn refuse(&self, reason: &str) -> ! {
        panic!("{reason}")
    }
}

#[derive(Default)]
struct CountingGpu(AtomicU64);
impl Gpu for CountingGpu {
    fn execute(&self, _: QueueId, _: &WorkList, nodes: Range<usize>) {
        self.0.fetch_add(nodes.len() as u64, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct Sink(Mutex<Vec<(u32, u64)>>);
impl CompletionSink for Sink {
    fn reached(&self, q: QueueId, item: u64) {
        self.0.lock().unwrap().push((q.0, item));
    }
}

fn node(op: Op) -> Node {
    Node { source: Source { address: 0x1000, words: 1 }, header: 0, op }
}
fn label(address: u64, value: u32) -> Node {
    node(Op::Release(Release { event: 0x28, select: 1 << 29, address, data: value as u64, context: 0 }))
}
fn dispatch() -> Node {
    node(Op::Dispatch(Dispatch::Direct { groups: [1, 1, 1], initiator: 1 }))
}
fn wait_eq(address: u64, value: u32) -> Node {
    // WAIT_REG_MEM: function 3 (equal), memory.
    node(Op::Wait(Wait { at: WaitAddress { control: 3 | 1 << 4, address, wide: false }, test: WaitComparison { function: 3, reference: value as u64, mask: 0xffff_ffff } }))
}

fn list(nodes: &[Node], items: &[(u32, u64)]) -> WorkList {
    let mut b = Builder::new(SIZES[0], SIZES[1], SIZES[2], &[]);
    for n in nodes {
        b.push(*n, &|_| 0).unwrap();
    }
    for &(by, item) in items {
        b.item(by, item);
    }
    b.take(None).0
}

fn setup() -> (MetalBackend, Arc<CountingGpu>, Arc<Sink>, Box<[u32]>, u64) {
    let mut mem = vec![0u32; 256].into_boxed_slice();
    let base = mem.as_mut_ptr() as u64;
    let gpu = Arc::new(CountingGpu::default());
    let b = MetalBackend::with_gpu(Arc::new(Host(base..base + 1024)), gpu.clone(), "test".into(), Box::new(|| (1, 0)));
    let sink = Arc::new(Sink::default());
    b.set_sink(sink.clone());
    (b, gpu, sink, mem, base)
}

#[test]
fn labels_items_and_tickets() {
    let (b, gpu, sink, mem, base) = setup();
    let gfx = QueueId(0);
    let t1 = b.submit(gfx, list(&[dispatch(), dispatch(), label(base, 1)], &[(2, 100)]));
    let t2 = b.submit(gfx, list(&[dispatch(), label(base + 4, 2)], &[(1, 101)]));
    assert_eq!(b.wait(t2, Duration::from_secs(5)), WaitResult::Complete);
    assert!(b.done(t1) && b.done(t2));
    assert_eq!(&mem[..2], &[1, 2]);
    assert_eq!(*sink.0.lock().unwrap(), vec![(0, 100), (0, 101)]);
    assert_eq!(gpu.0.load(Ordering::SeqCst), 3);
    assert!(b.pending_writer(GuestRange { start: base, size: 4 }).is_none());
    b.shut_down();
}

#[test]
fn a_queue_waits_for_another_queues_label() {
    let (b, _, _, mem, base) = setup();
    let (gfx, compute) = (QueueId(0), QueueId(1));
    // Graphics waits on a label the compute queue writes later.
    let tg = b.submit(gfx, list(&[wait_eq(base + 8, 7), label(base + 12, 9)], &[]));
    std::thread::sleep(Duration::from_millis(20));
    assert!(!b.done(tg));
    assert!(!b.satisfied(gfx, &match wait_eq(base + 8, 7).op { Op::Wait(w) => w, _ => unreachable!() }));
    let tc = b.submit(compute, list(&[dispatch(), label(base + 8, 7)], &[]));
    assert_eq!(b.wait(tc, Duration::from_secs(5)), WaitResult::Complete);
    assert_eq!(b.wait(tg, Duration::from_secs(5)), WaitResult::Complete);
    assert_eq!(mem[3], 9);
    b.shut_down();
}

#[test]
fn write_data_bodies_reach_memory() {
    let (b, _, _, mem, base) = setup();
    let write = node(Op::Memory(guest_gpu::ir::Memory::Write { destination: 5, fixed_address: false, address: base + 32, data: Body { first: 0, count: 3 } }));
    let mut bl = Builder::new(SIZES[0], SIZES[1], SIZES[2], &[]);
    bl.push(write, &|i| 0x10 + i as u32).unwrap();
    let t = b.submit(QueueId(0), bl.take(None).0);
    assert_eq!(b.wait(t, Duration::from_secs(5)), WaitResult::Complete);
    assert_eq!(&mem[8..11], &[0x10, 0x11, 0x12]);
    b.shut_down();
}

/// The real device: a list with GPU work goes through a Metal command queue.
#[cfg(target_os = "macos")]
#[test]
fn on_the_metal_device() {
    let mut mem = vec![0u32; 16].into_boxed_slice();
    let base = mem.as_mut_ptr() as u64;
    let b = MetalBackend::open(Arc::new(Host(base..base + 64))).expect("a Metal device");
    assert_eq!(b.caps().backend, BackendKind::Metal);
    let t = b.submit(QueueId(0), list(&[dispatch(), label(base, 5)], &[]));
    assert_eq!(b.wait(t, Duration::from_secs(5)), WaitResult::Complete);
    assert_eq!(mem[0], 5);
    let mut s = String::new();
    b.describe(&mut s);
    b.status(&mut s);
    assert!(s.contains("1 GPU spans"), "{s}");
    assert!(b.budget().heaps[0].budget > 0);
    eprintln!("{s}");
    b.shut_down();
}

/// The shared RDNA cases through the actual work-list recorder and no-copy mappings.
#[cfg(target_os = "macos")]
#[test]
fn compute_conformance() {
    use guest_gpu::{ir::State, registers::Bank};
    use rdna::conformance::{self, UNWRITTEN};

    struct Arena { ptr: *mut u8, size: usize }
    impl Drop for Arena {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.ptr.cast(), self.size); }
        }
    }
    let size = 16 * 1024 * 1024;
    let ptr = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_ne!(ptr, libc::MAP_FAILED);
    let arena = Arena { ptr: ptr.cast(), size };
    let base = arena.ptr as u64;
    assert_eq!(base % 16384, 0);
    let backend = MetalBackend::open(Arc::new(Host(base..base + size as u64))).expect("Metal GPU");
    let mapping = MapEvent {
        range: GuestRange { start: base, size: size as u64 }, generation: 1, seq: 1,
        kind: MappingKind::Flexible, protection: 3, memory_type: 0, physical: 0,
        section_offset: 0, backing: None, name: "conformance",
    };
    backend.mapped(&mapping);
    let cases = conformance::cases();
    let mut passed = 0;
    let scratch = cases.iter().find(|c| c.name == "scratch memory per lane").unwrap();
    for (case, indirect) in cases.iter().map(|c| (c, false)).chain([(scratch, true)]) {
        let input_offset = (case.code.len() * 4).next_multiple_of(256);
        let output_offset = (input_offset + case.input.len() * 4).next_multiple_of(256);
        let label_offset = output_offset + case.expect.len() * 4;
        assert!(label_offset + 16 <= size);
        let input = base + input_offset as u64;
        let output = base + output_offset as u64;
        let done = base + label_offset as u64;
        unsafe {
            std::ptr::copy_nonoverlapping(case.code.as_ptr(), arena.ptr.cast(), case.code.len());
            std::ptr::copy_nonoverlapping(case.input.as_ptr(), input as *mut u32, case.input.len());
            std::slice::from_raw_parts_mut(output as *mut u32, case.expect.len()).fill(UNWRITTEN);
            (done as *mut u32).write(0);
            std::slice::from_raw_parts_mut((done + 4) as *mut u32, 3).fill(1);
        }
        let mut b = Builder::new(SIZES[0], SIZES[1], SIZES[2], &[]);
        let mut set = |addr: u32, words: &[u32]| {
            b.push(node(Op::State(State::Set { bank: Bank::Shader, first: (addr - 0xB000) / 4,
                values: Body { first: 0, count: words.len() as u32 } })), &|i| words[i as usize]).unwrap();
        };
        set(0xB81C, &[case.threads(), 1, 1]);
        set(0xB830, &[(base >> 8) as u32, (base >> 40) as u32]);
        set(0xB848, &[0, case.rsrc2()]);
        set(0xB900, &case.user_data(input, output));
        let initiator = if case.wave64 { 1 } else { 0x8001 };
        let dispatch = if indirect {
            Dispatch::Indirect { arguments: guest_gpu::pm4::DispatchIndirectAddress::Absolute(done + 4), initiator }
        } else {
            Dispatch::Direct { groups: [1, 1, 1], initiator }
        };
        b.push(node(Op::Dispatch(dispatch)), &|_| 0).unwrap();
        b.push(label(done, 1), &|_| 0).unwrap();
        let t = backend.submit(QueueId(0), b.take(None).0);
        assert_eq!(backend.wait(t, Duration::from_secs(60)), WaitResult::Complete, "{}", case.name);
        assert_eq!(unsafe { (done as *const u32).read() }, 1);
        let got = unsafe { std::slice::from_raw_parts(output as *const u32, case.expect.len()) };
        let diffs = conformance::check(case, got, 5);
        if indirect {
            assert!(diffs.is_empty(), "indirect scratch: {}", diffs.join("\n"));
        } else if diffs.is_empty() {
            passed += 1;
        } else {
            eprintln!("fail {}: {}", case.name, diffs.join("\n"));
        }
    }
    // A partial, three-dimensional workgroup and a three-dimensional grid.
    // Encode the six coordinates into a unique output slot.
    let mut asm = rdna::asm::Asm::new();
    use rdna::asm::Src::*;
    asm.vop2("v_lshlrev_b32", 1, I(2), 1);
    asm.vop2("v_lshlrev_b32", 2, I(3), 2);
    asm.vop2("v_or_b32", 3, V(0), 1);
    asm.vop2("v_or_b32", 3, V(2), 3);
    for (sgpr, shift) in [(8, 4), (9, 5), (10, 6)] {
        asm.vop1("v_mov_b32", 4, S(sgpr));
        asm.vop2("v_lshlrev_b32", 4, I(shift), 4);
        asm.vop2("v_or_b32", 3, V(4), 3);
    }
    asm.vop2("v_lshlrev_b32", 4, I(2), 3);
    asm.mubuf("buffer_store_dword", 3, 4, 4, I(0), 0, true, false);
    asm.end();
    let code = asm.words();
    backend.unmapping(&UnmapEvent { mapping });
    let first = MapEvent { range: GuestRange { start: base, size: size as u64 / 2 },
        generation: 2, ..mapping };
    let second = MapEvent { range: GuestRange { start: base + size as u64 / 2, size: size as u64 / 2 },
        generation: 3, ..mapping };
    backend.mapped(&first);
    backend.mapped(&second);
    let output = second.range.start;
    let done = output + 128 * 4;
    let gate = done + 4;
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), arena.ptr.cast(), code.len());
        std::slice::from_raw_parts_mut(output as *mut u32, 128).fill(UNWRITTEN);
        (done as *mut u32).write(0);
        (gate as *mut u32).write(0);
    }
    let mut b = Builder::new(SIZES[0], SIZES[1], SIZES[2], &[]);
    let mut set = |addr: u32, words: &[u32]| {
        b.push(node(Op::State(State::Set { bank: Bank::Shader, first: (addr - 0xB000) / 4,
            values: Body { first: 0, count: words.len() as u32 } })), &|i| words[i as usize]).unwrap();
    };
    set(0xB81C, &[3, 2, 2]);
    set(0xB830, &[(base >> 8) as u32, (base >> 40) as u32]);
    set(0xB848, &[0, (8 << 1) | (7 << 7) | (2 << 11)]);
    let mut user = vec![0; 4];
    user.extend(conformance::raw_buffer(output, 128 * 4));
    set(0xB900, &user);
    b.push(wait_eq(gate, 1), &|_| 0).unwrap();
    b.push(node(Op::Dispatch(Dispatch::Direct { groups: [2, 2, 2], initiator: 0x8001 })), &|_| 0).unwrap();
    b.push(label(done, 1), &|_| 0).unwrap();
    let ticket = backend.submit(QueueId(0), b.take(None).0);
    backend.unmapping(&UnmapEvent { mapping: first });
    backend.unmapping(&UnmapEvent { mapping: second });
    assert!(!backend.done(ticket));
    unsafe { (gate as *mut u32).write_volatile(1); }
    assert_eq!(backend.wait(ticket, Duration::from_secs(60)), WaitResult::Complete);
    let got = unsafe { std::slice::from_raw_parts(output as *const u32, 128) };
    for (slot, &value) in got.iter().enumerate() {
        assert_eq!(value, if slot % 4 == 3 { UNWRITTEN } else { slot as u32 }, "3D slot {slot}");
    }
    assert_eq!(unsafe { (done as *const u32).read() }, 1);
    backend.shut_down();
    let mut status = String::new();
    backend.status(&mut status);
    println!("{status}");
    println!("Metal backend conformance: {passed} passed of {}", cases.len());
    assert_eq!(passed, cases.len());
}
