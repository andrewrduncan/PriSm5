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

#[cfg(target_os = "macos")]
struct CacheHost(Host, std::path::PathBuf);
#[cfg(target_os = "macos")]
impl backend_metal::cp::Guest for CacheHost {
    fn valid(&self, a: u64, n: u64) -> bool { self.0.valid(a, n) }
    fn gpu_clock(&self) -> u64 { self.0.gpu_clock() }
}
#[cfg(target_os = "macos")]
impl MetalHost for CacheHost {
    fn present(&self, flip: &FlipItem) -> PresentResult { self.0.present(flip) }
    fn refuse(&self, reason: &str) -> ! { self.0.refuse(reason) }
    fn metal_cache_dir(&self) -> Option<std::path::PathBuf> { Some(self.1.clone()) }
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
    assert!(b.pending_writer(GuestRange { start: base + 8, size: 4 }).is_none());
    let writers = b.pending_writer(GuestRange { start: base + 12, size: 4 }).unwrap();
    assert_eq!(writers.tickets(), &[tg]);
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

/// Both WAIT_REG_MEM and the interrupt release retire after their GPU dependencies.
#[cfg(target_os = "macos")]
#[test]
fn gpu_wait_and_completion_label() {
    use std::time::Instant;

    #[repr(C, align(16384))]
    struct Mapping([std::sync::atomic::AtomicU32; 4096]);

    let mem = Box::new(Mapping(std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0))));
    let base = mem.0.as_ptr() as u64;
    let backend = MetalBackend::open(Arc::new(Host(base..base + 16384))).unwrap();
    backend.mapped(&MapEvent {
        range: GuestRange { start: base, size: 16384 }, generation: 1, seq: 1,
        kind: MappingKind::Flexible, protection: 3, memory_type: 0, physical: 0,
        section_offset: 0, backing: None, name: "GPU labels",
    });
    let sink = Arc::new(Sink::default());
    backend.set_sink(sink.clone());
    let interrupt = node(Op::Release(Release {
        event: 0x28, select: (1 << 29) | (2 << 24), address: base + 8, data: 13, context: 5,
    }));
    let timestamp = node(Op::Release(Release {
        event: 0x28, select: 3 << 29, address: base + 16, data: 0, context: 0,
    }));
    let consumer = backend.submit(QueueId(0), list(
        &[wait_eq(base, 7), label(base + 4, 9), interrupt, timestamp, label(base + 12, 21)],
        &[(2, 5)],
    ));
    let status = || {
        let mut out = String::new();
        backend.status(&mut out);
        out
    };
    let end = Instant::now() + Duration::from_secs(5);
    while !status().contains("1 GPU label waits") && Instant::now() < end {
        std::thread::yield_now();
    }
    let entered_wait = status().contains("1 GPU label waits");
    let held = !backend.done(consumer) && mem.0[1].load(Ordering::Acquire) == 0;
    let producer = backend.submit(QueueId(1), list(&[label(base, 7)], &[]));
    // Observe the interrupt label by polling shared memory, independently of tickets.
    let end = Instant::now() + Duration::from_secs(5);
    while mem.0[2].load(Ordering::Acquire) == 0 && Instant::now() < end {
        std::thread::yield_now();
    }
    let observed = mem.0[2].load(Ordering::Acquire);
    let producer_done = backend.wait(producer, Duration::from_secs(5));
    let consumer_done = backend.wait(consumer, Duration::from_secs(5));
    backend.shut_down();

    assert!(entered_wait && held);
    assert_eq!(observed, 13);
    assert_eq!(producer_done, WaitResult::Complete);
    assert_eq!(consumer_done, WaitResult::Complete);
    assert_eq!(mem.0[1].load(Ordering::Acquire), 9);
    assert_eq!(mem.0[3].load(Ordering::Acquire), 21);
    assert_eq!(mem.0[4].load(Ordering::Acquire), 42);
    assert_eq!(mem.0[5].load(Ordering::Acquire), 0);
    assert_eq!(*sink.0.lock().unwrap(), vec![(0, 5)]);
    let counts = status();
    assert!(counts.contains("0 command buffers waited") &&
        counts.contains("4 GPU CP writes, 1 completion labels, 1 GPU label waits"), "{counts}");
}

#[cfg(target_os = "macos")]
#[test]
fn embedded_command_label_is_published_before_wait() {
    use guest_gpu::ir::Memory;

    #[repr(C, align(16384))]
    struct Mapping([std::sync::atomic::AtomicU32; 4096]);
    let mem = Box::new(Mapping(std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0))));
    let base = mem.0.as_ptr() as u64;
    let backend = MetalBackend::open(Arc::new(Host(base..base + 16384))).unwrap();
    backend.mapped(&MapEvent {
        range: GuestRange { start: base, size: 16384 }, generation: 1, seq: 1,
        kind: MappingKind::Flexible, protection: 3, memory_type: 0, physical: 0,
        section_offset: 0, backing: None, name: "embedded label",
    });
    let mut reset = node(Op::Memory(Memory::Write {
        destination: 2, fixed_address: false, address: base,
        data: Body { first: 0, count: 1 },
    }));
    reset.source.address = base + 32;
    let mut release = label(base, 1);
    release.source.address = base + 64;
    mem.0[0].store(99, Ordering::Release);
    let ticket = backend.submit(QueueId(0), list(&[reset, release, wait_eq(base, 1)], &[]));
    let done = backend.wait(ticket, Duration::from_secs(5));
    backend.shut_down();
    assert_eq!(done, WaitResult::Complete);
    assert_eq!(mem.0[0].load(Ordering::Acquire), 1);
    let mut status = String::new();
    backend.status(&mut status);
    assert!(status.contains("0 GPU CP writes, 2 completion labels"), "{status}");
}

#[cfg(target_os = "macos")]
#[test]
fn front_end_passes_pending_literal_in_queue_order() {
    struct BlockedGpu {
        entered: std::sync::mpsc::Sender<()>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl Gpu for BlockedGpu {
        fn execute(&self, _: QueueId, _: &WorkList, _: std::ops::Range<usize>) {
            self.entered.send(()).unwrap();
            self.release.lock().unwrap().recv().unwrap();
        }
    }
    let (entered, running) = std::sync::mpsc::channel();
    let (release, proceed) = std::sync::mpsc::channel();
    let mut word = 0u32;
    let base = &mut word as *mut u32 as u64;
    let backend = MetalBackend::with_gpu(
        Arc::new(Host(base..base + 4)), Arc::new(BlockedGpu { entered, release: Mutex::new(proceed) }),
        "test".into(), Box::new(|| (1, 0)),
    );
    let queue = QueueId(0);
    backend.submit(queue, list(&[dispatch(), label(base, 17)], &[]));
    running.recv_timeout(Duration::from_secs(1)).unwrap();
    let Op::Wait(wait) = wait_eq(base, 17).op else { unreachable!() };
    let range = GuestRange { start: base, size: 4 };
    let passes_literal = backend.front_end_wait_passes(queue, range, &wait);
    let pass_on_another_queue = backend.front_end_wait_passes(QueueId(1), range, &wait);
    let after_shader = backend.submit(queue, list(&[label(base, 17), dispatch()], &[]));
    let passes_later_shader = backend.front_end_wait_passes(queue, range, &wait);
    release.send(()).unwrap();
    release.send(()).unwrap();
    let done = backend.wait(after_shader, Duration::from_secs(1));
    backend.shut_down();
    assert_eq!(done, WaitResult::Complete);
    assert!(passes_literal);
    assert!(!pass_on_another_queue);
    assert!(!passes_later_shader);
}

#[cfg(target_os = "macos")]
#[test]
fn recorder_does_not_poll_a_wait_the_front_end_already_passed() {
    #[repr(C, align(16384))]
    struct Mapping([std::sync::atomic::AtomicU32; 4096]);
    let mem = Box::new(Mapping(std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0))));
    let base = mem.0.as_ptr() as u64;
    let gpu = Arc::new(backend_metal::metal::MetalGpu::open(None).unwrap());
    gpu.use_front_end_waits();
    let backend = MetalBackend::with_gpu(
        Arc::new(Host(base..base + 16384)), gpu, "test Metal".into(), Box::new(|| (0, 0)),
    );
    backend.mapped(&MapEvent {
        range: GuestRange { start: base, size: 16384 }, generation: 1, seq: 1,
        kind: MappingKind::Flexible, protection: 3, memory_type: 0, physical: 0,
        section_offset: 0, backing: None, name: "latched label",
    });

    let queue = QueueId(0);
    let wait = wait_eq(base, 1);
    let Op::Wait(condition) = wait.op else { unreachable!() };
    mem.0[0].store(1, Ordering::Release);
    assert!(backend.satisfied(queue, &condition));
    mem.0[0].store(0, Ordering::Release);

    let ticket = backend.submit(queue, list(&[wait, label(base + 4, 3)], &[]));
    let done = backend.wait(ticket, Duration::from_secs(5));
    backend.shut_down();
    assert_eq!(done, WaitResult::Complete);
    assert_eq!(mem.0[1].load(Ordering::Acquire), 3);
}

/// The shared RDNA cases through the actual work-list recorder and no-copy mappings.
#[cfg(target_os = "macos")]
#[test]
fn compute_conformance() {
    compute_conformance_cached(None);
}

#[cfg(target_os = "macos")]
fn compute_conformance_cached(cache: Option<(&std::path::Path, bool)>) {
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
    let host = Host(base..base + size as u64);
    let host: Arc<dyn MetalHost> = match cache {
        Some((dir, _)) => Arc::new(CacheHost(host, dir.to_owned())),
        None => Arc::new(host),
    };
    let backend = MetalBackend::open(host).expect("Metal GPU");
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
        if let Some((_, hit)) = cache {
            backend.shut_down();
            let mut status = String::new();
            backend.status(&mut status);
            assert_eq!(passed, 1, "{status}");
            let expected = if hit { "archive hits 1, misses 0, indexed hits 1" } else { "archive hits 0, misses 1" };
            assert!(status.contains(expected), "{status}");
            return;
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

#[cfg(target_os = "macos")]
#[path = "../src/swizzle_tables.rs"]
#[allow(dead_code)]
mod swizzle_tables;
#[cfg(target_os = "macos")]
#[path = "../src/tiling.rs"]
#[allow(dead_code)]
mod tiling;

#[cfg(target_os = "macos")]
#[test]
fn image_oracle() {
    use guest_gpu::{ir::State, registers::Bank};
    use rdna::{
        asm::{Asm, Src::*},
        emu::{Env, Group, Launch},
    };
    struct Memory {
        base: u64,
        data: Vec<u8>,
        image: u64,
        bytes: usize,
        layout: tiling::Layout,
        slices: u32,
    }
    impl Env for Memory {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
            let Some(start) = addr.checked_sub(self.base) else {
                return false;
            };
            let Some(src) = self.data.get(start as usize..start as usize + out.len()) else {
                return false;
            };
            out.copy_from_slice(src);
            true
        }
        fn write(&mut self, addr: u64, data: &[u8]) {
            let start = (addr - self.base) as usize;
            self.data[start..start + data.len()].copy_from_slice(data);
        }
        fn texel(&mut self, _: &[u32; 8], x: u32, y: u32, z: u32, level: u32) -> Option<[u32; 4]> {
            let mip = self.layout.mips.get(level as usize)?;
            if x >= mip.width || y >= mip.height || z >= self.slices {
                return None;
            }
            let mut raw = [0u8; 16];
            self.read(
                self.image + self.layout.offset(level as usize, z, x, y),
                &mut raw[..self.bytes],
            );
            Some(std::array::from_fn(|k| {
                u32::from_le_bytes(raw[k * 4..k * 4 + 4].try_into().unwrap())
            }))
        }
        fn store_texel(&mut self, _: &[u32; 8], x: u32, y: u32, z: u32, level: u32, raw: [u32; 4]) {
            if z < self.slices
                && self
                    .layout
                    .mips
                    .get(level as usize)
                    .is_some_and(|m| x < m.width && y < m.height)
            {
                let raw: Vec<_> = raw.into_iter().flat_map(u32::to_le_bytes).collect();
                self.write(
                    self.image + self.layout.offset(level as usize, z, x, y),
                    &raw[..self.bytes],
                );
            }
        }
    }
    let size = 1024 * 1024usize;
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED);
    let base = ptr as u64;
    let backend = MetalBackend::open(Arc::new(Host(base..base + size as u64))).expect("Metal GPU");
    let mapping = MapEvent {
        range: GuestRange {
            start: base,
            size: size as u64,
        },
        generation: 1,
        seq: 1,
        kind: MappingKind::Flexible,
        protection: 3,
        memory_type: 0,
        physical: 0,
        section_offset: 0,
        backing: None,
        name: "images",
    };
    backend.mapped(&mapping);
    // (format, descriptor table, opcode, swizzle, filter, address mode, mip count)
    let mut cases = Vec::new();
    for format in [
        20, 21, 22, 62, 63, 64, 72, 73, 74, 75, 76, 77, 1, 5, 6, 14, 18, 19, 56, 7, 23, 65, 13, 29, 71,
    ] {
        cases.push((format, false, 0, 0, 0, 2, 1));
        cases.push((format, true, 8, 0, 0, 2, 1));
    }
    for swizzle in [1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27] {
        cases.push((20, false, 0, swizzle, 0, 2, 1));
        cases.push((20, true, 8, swizzle, 0, 2, 1));
    }
    for filter in [0, 1] {
        for address in [0, 1, 2, 3] {
            for op in [0x20, 0x27, 0x24] {
                cases.push((22, false, op, 0, filter, address, 2));
            }
        }
    }
    cases.extend([(20, true, 1, 0, 0, 2, 2), (20, false, 9, 5, 0, 2, 2)]);
    // A large tiled read exercises the GPU detile and buffer-to-texture blit.
    cases.push((77, true, 0, 9, 0, 2, 1));
    for format in [22, 1, 14, 56, 7, 23, 65, 13, 29, 71, 64, 74, 77] {
        cases.push((format, true, 0x27, 0, 0, 2, 1));
        cases.push((format, true, 0x27, 0, 1, 0, 1));
    }
    for format in [75, 76, 77, 56, 71] {
        cases.push((format, false, 0x100, 0, 0, 2, 1));
        cases.push((format, true, 0x108, 5, 0, 2, 1));
    }
    for format in [5, 6, 18, 19] {
        cases.push((format, false, 8, 0, 0, 2, 1));
        cases.push((format, true, 0x108, 5, 0, 2, 1));
        cases.push((format, true, 0x27, 0, 0, 2, 1));
        cases.push((format, true, 0x47, 0, 0, 2, 1));
        cases.push((format, true, 0x57, 0, 0, 2, 1));
    }
    // Encode additional sampler configurations in the filter test parameter.
    // Bit 0 selects bilinear XY filtering, 2 selects mip interpolation,
    // 3 forces unnormalized coordinates, 4 swaps the min filter, and
    // 5/6 exercise sampler min/max LOD clamps.
    cases.extend([
        (22, true, 0x24, 0, 4, 2, 2),
        (22, true, 0x24, 0, 5, 0, 2),
        (22, true, 0x24, 0, 8, 0, 2),
        (22, false, 0x24, 0, 9, 2, 2),
        (22, false, 0x24, 0, 16, 2, 2),
        (22, true, 0x24, 0, 17, 2, 2),
    ]);
    cases.extend([(20, true, 0x200, 0, 0, 2, 1), (22, true, 0x227, 0, 1, 2, 1)]);
    cases.extend([
        (22, true, 0x27, 0, 32, 2, 2),  // minimum LOD = 1
        (22, false, 0x24, 0, 64, 2, 2), // maximum LOD = 0
        (20, true, 0x401, 1, 0, 2, 3),  // mip load relative to BASE_LEVEL
        (74, false, 0x408, 0, 0, 2, 3), // RGB32 store to nonzero base level
        (22, true, 0x827, 5, 1, 2, 3),  // view of base level 1, max mip 2
    ]);
    cases.extend([
        (22, false, 0x1027, 0, 0, 2, 1),
        (22, true, 0x1027, 0, 1, 2, 1),
        (20, false, 0x1000, 0, 0, 2, 1),
        (20, false, 0x1000, 9, 0, 2, 1),
        (71, true, 0x1027, 9, 1, 2, 1),
        (20, true, 0x2000, 5, 0, 2, 1),
        (22, false, 0x2027, 0, 0, 2, 1),
        (20, false, 0x3000, 0, 0, 2, 1),
    ]);
    cases.extend([(22, false, 0xe, 0, 0, 2, 2), (22, true, 0xe, 0, 0, 2, 1)]);
    cases.push((20, true, 0x4200, 0, 0, 2, 1));
    cases.push((20, true, 0x8000, 0, 0, 2, 1));
    cases.push((22, false, 0x5027, 0, 0, 2, 1));
    cases.push((20, false, 0x6000, 0, 0, 2, 1));
    cases.push((22, false, 0x7022, 0, 0, 2, 2));
    cases.extend([
        (22, false, 0x2f, 0, 0, 2, 1),
        (22, false, 0x2f, 0, 1, 2, 1),
        (22, true, 0x202f, 0, 1, 2, 1),
    ]);
    cases.extend([
        (22, false, 0x47, 0, 0, 2, 1),
        (22, true, 0x47, 0, 1, 0, 1),
        (22, false, 0x57, 0, 0, 2, 1),
        (22, false, 0x5f, 0, 0, 2, 1),
        (22, false, 0x205f, 0, 0, 2, 1),
        (22, false, 0x37, 0, 0, 2, 1),
    ]);
    let count = cases.len();
    for (format, table, op, swizzle, filter, address, levels) in cases {
        let (dim, ty, slices) = match op >> 12 {
            1 => (2, 10, 2),
            2 => (5, 13, 2),
            3 => (3, 11, 6),
            5 => (3, 11, 12),
            6 => (0, 8, 1),
            7 => (5, 13, 2),
            _ => (1, 9, 1),
        };
        let pointer_table = op >> 12 == 8;
        let dynamic_table = op >> 12 == 4 || pointer_table;
        let d16 = op & 0x100 != 0;
        let buffer_table = op & 0x200 != 0;
        let base_level = u32::from(op & 0xc00 != 0);
        let last_level = if op & 0x800 != 0 {
            base_level
        } else {
            levels - 1
        };
        let op = op & 255;
        let sample = op >= 0x20;
        let store = op == 8 || op == 9;
        let mip = op == 1 || op == 9 || op == 0x24;
        let image = base + 65536;
        let output = base + 524288;
        let descriptor = base + 786432;
        let bytes = rdna::format::gfx10(format).unwrap().bytes() as usize;
        let (width, height) = if dim == 0 {
            (2, 1)
        } else if dim == 2 && swizzle == 9 {
            (35, 19)
        } else if swizzle != 0 && levels == 1 {
            (129u32, 65u32)
        } else if levels == 3 {
            (4, 4)
        } else {
            (2, 2)
        };
        let (x, y) = if sample || levels > 1 {
            (0, 0)
        } else {
            (width - 1, height - 1)
        };
        let layout = if dim == 2 && swizzle == 9 {
            tiling::standard_volume(bytes.trailing_zeros(), width, height).unwrap()
        } else if bytes == 12 {
            tiling::linear_96(width, height, levels)
        } else {
            tiling::layout(swizzle, bytes.trailing_zeros(), width, height, levels).unwrap()
        };
        let mut mem = Memory {
            base,
            data: vec![0; size],
            image,
            bytes,
            layout,
            slices,
        };
        let t = [
            (image >> 8) as u32,
            ((image >> 40) as u32) | (u32::from(format) << 20) | (((width - 1) & 3) << 30),
            ((width - 1) >> 2) | ((height - 1) << 14),
            (ty << 28) | (if format == 18 && matches!(op, 0x47 | 0x57) { 0xfad } else { 0xfac })
                | (swizzle << 20) | (last_level << 16) | (base_level << 12),
            slices - 1,
            (levels - 1) << 4,
            0,
            0,
        ];
        let sampler = [
            address
                | (address << 3)
                | (address << 6)
                | ((filter & 8) << 12)
                | if matches!(op, 0x2f | 0x5f) { 1 << 12 } else { 0 },
            if filter & 32 != 0 {
                0xfff100
            } else if filter & 64 != 0 {
                0
            } else {
                0xfff000
            },
            ((filter & 1) << 20)
                | (((filter & 1) ^ ((filter >> 4) & 1)) << 22)
                | ((if filter & 4 != 0 { 2 } else { 1 }) << 26),
            0,
        ];
        let mut user = vec![0u32; 16];
        let r = if table { 16 } else { 0 };
        if table {
            if buffer_table {
                user[..4].copy_from_slice(&rdna::conformance::raw_buffer(
                    descriptor,
                    if dynamic_table { 64 } else { 96 },
                ));
            } else {
                user[0] = descriptor as u32;
                user[1] = (descriptor >> 32) as u32;
            }
            if dynamic_table {
                let mut other = t;
                other[3] &= !7;
                mem.write(
                    descriptor,
                    &other
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>(),
                );
            }
            mem.write(
                descriptor + 32,
                &t.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>(),
            );
            mem.write(
                descriptor + 64,
                &sampler
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
        } else {
            user[..8].copy_from_slice(&t);
        }
        user[8..12].copy_from_slice(&sampler);
        user[12..16].copy_from_slice(&rdna::conformance::raw_buffer(output, 32));
        let mut a = Asm::new();
        if dynamic_table {
            user[8] = 32;
        }
        if table {
            if pointer_table {
                a.raw(&[0xf40c0400, 0xfa000000, 0xf40c0400, 0xfa000020, 0xf40c0400, 8 << 25]);
            } else if dynamic_table {
                a.raw(&[0xf42c0400, 8 << 25]);
            } else if buffer_table {
                a.raw(&[0xf42c0400, 0xfa000020, 0xf4280600, 0xfa000040]);
            } else {
                a.raw(&[0xf40c0400, 0xfa000020, 0xf4080600, 0xfa000040]);
            }
        }
        a.vop1(
            "v_mov_b32",
            1,
            if dim == 3 && sample {
                L(1.25f32.to_bits())
            } else if sample {
                L((-0.125f32).to_bits())
            } else {
                L(x)
            },
        );
        a.vop1(
            "v_mov_b32",
            2,
            if dim == 3 && sample {
                L(1.25f32.to_bits())
            } else if sample {
                L(0.5f32.to_bits())
            } else {
                L(y)
            },
        );
        a.vop1(
            "v_mov_b32",
            3,
            if dim == 3 && sample {
                L(0.0f32.to_bits())
            } else if dim == 2 && sample {
                L(0.75f32.to_bits())
            } else if dim == 5 && sample {
                L(1.0f32.to_bits())
            } else if mip && sample {
                L((if filter & 4 != 0 { 0.5f32 } else { 1f32 }).to_bits())
            } else {
                I(1)
            },
        );
        if store {
            for v in 5..9 {
                a.vop1(
                    "v_mov_b32",
                    v,
                    L(match (format, d16) {
                        (5 | 18, true) => 0x012c_0040,
                        (5 | 18, false) => if v == 5 { 64 } else { 300 },
                        (6 | 19, true) => 0x0100_0020,
                        (6 | 19, false) => if v == 5 { -32i32 as u32 } else { -256i32 as u32 },
                        (_, true) => 0x38003800,
                        (_, false) => 0.5003f32.to_bits(),
                    }),
                );
            }
        }
        if op == 0x22 {
            // Four derivatives followed by XY and array slice.
            a.vop1("v_mov_b32", 20, L(1.0f32.to_bits()));
            for r in 21..24 {
                a.vop1("v_mov_b32", r, I(0));
            }
            for r in 24..26 {
                a.vop1("v_mov_b32", r, L(0.25f32.to_bits()));
            }
            a.vop1("v_mov_b32", 26, L(1.0f32.to_bits()));
        }
        if op == 0x2f {
            a.vop1(
                "v_mov_b32",
                1,
                L((if dim == 5 { 0.25f32 } else { 0.125f32 }).to_bits()),
            );
            a.vop1("v_mov_b32", 2, L(0.5f32.to_bits()));
            a.vop1("v_mov_b32", 3, L(0.5f32.to_bits()));
            a.vop1("v_mov_b32", 4, L(1.0f32.to_bits()));
        }
        if op == 0x37 {
            a.vop1("v_mov_b32", 1, I(1));
            a.vop1("v_mov_b32", 2, L(0.25f32.to_bits()));
            a.vop1("v_mov_b32", 3, L(0.25f32.to_bits()));
        }
        let set_gather = |a: &mut Asm, offset: i32| {
            if matches!(op, 0x57 | 0x5f) {
                a.vop1("v_mov_b32", 1, I(offset));
                let coords = if op == 0x5f {
                    a.vop1("v_mov_b32", 2, L((if dim == 5 { 0.3125f32 } else { 0.1875f32 }).to_bits()));
                    3
                } else {
                    2
                };
                a.vop1("v_mov_b32", coords, L(0.25f32.to_bits()));
                a.vop1("v_mov_b32", coords + 1, L(0.25f32.to_bits()));
                if dim == 5 {
                    a.vop1("v_mov_b32", coords + 2, L(1f32.to_bits()));
                }
            }
        };
        set_gather(&mut a, 1);
        let dmask = if matches!(op, 0x47 | 0x57 | 0x5f) { 0x100 } else { 0xf00 };
        let sr = if table { 6 } else { 2 };
        a.raw(&[
            0xf0000000 | dmask | (dim << 3) | (op << 18),
            ((r / 4) << 16)
                | (sr << 21)
                | (if op == 0x22 { 0x0514 } else { 0x0501 })
                | ((d16 as u32) << 31),
        ]);
        a.vop1("v_mov_b32", 4, I(0));
        a.mubuf("buffer_store_dwordx4", 5, 4, 12, I(0), 0, true, false);
        if !store {
            // A second MIMG has its own resource IDs. Integer loads also
            // exercise the out-of-bounds behavior including DST_SEL constants.
            a.vop1(
                "v_mov_b32",
                1,
                if dim == 3 && sample {
                    L(1.25f32.to_bits())
                } else if sample {
                    L(0.75f32.to_bits())
                } else {
                    L(width)
                },
            );
            if op == 0x2f {
                a.vop1(
                    "v_mov_b32",
                    1,
                    L((if dim == 5 { 0.25f32 } else { 0.125f32 }).to_bits()),
                );
                a.vop1("v_mov_b32", 2, L(0.25f32.to_bits()));
                a.vop1("v_mov_b32", 3, L(0.25f32.to_bits()));
                a.vop1("v_mov_b32", 4, L(1.0f32.to_bits()));
            }
            if op == 0x37 {
                a.vop1("v_mov_b32", 1, I(63));
                a.vop1("v_mov_b32", 2, L(0.75f32.to_bits()));
                a.vop1("v_mov_b32", 3, L(0.25f32.to_bits()));
            }
            if dim == 3 && sample {
                a.vop1("v_mov_b32", 3, L(8.0f32.to_bits()));
            }
            set_gather(&mut a, 0);
            a.raw(&[
                0xf0000000 | dmask | (dim << 3) | (op << 18),
                ((r / 4) << 16)
                    | (sr << 21)
                    | (if op == 0x22 { 0x0914 } else { 0x0901 })
                    | ((d16 as u32) << 31),
            ]);
            a.vop1("v_mov_b32", 4, I(0));
            a.mubuf("buffer_store_dwordx4", 9, 4, 12, I(0), 16, true, false);
        }
        a.end();
        let code = a.words();
        mem.write(
            base,
            &code
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        for level in 0..levels {
            for slice in 0..slices {
                let m = mem.layout.mips[level as usize].clone();
                for y in 0..m.height {
                    for x in 0..m.width {
                        let at = image + mem.layout.offset(level as usize, slice, x, y);
                        let fm = rdna::format::gfx10(format).unwrap();
                        let mut raw = Vec::new();
                        for c in 0..fm.components() {
                            let value = if sample {
                                match fm.bits[c] {
                                    8 => (x + y + level + slice + c as u32) * 32,
                                    16 if fm.num == rdna::format::Num::Float => {
                                        u32::from(rdna::emu::f32_to_half(
                                            (x + y + level + slice + c as u32) as f32 * 0.125,
                                        ))
                                    }
                                    16 => (x + y + level + slice + c as u32) * 8192,
                                    _ => ((x + y + level + slice + c as u32) as f32 * 0.125)
                                        .to_bits(),
                                }
                            } else {
                                0x3f803880u32.wrapping_add(c as u32 + x + y * width + slice * 16)
                            };
                            raw.extend_from_slice(&value.to_le_bytes()[..fm.bits[c] as usize / 8]);
                        }
                        mem.write(at, &raw);
                    }
                }
            }
        }
        unsafe {
            std::ptr::copy_nonoverlapping(mem.data.as_ptr(), ptr.cast::<u8>(), size);
        }
        backend.host_wrote(GuestRange {
            start: image,
            size: mem.layout.slice_size * u64::from(slices),
        });
        if matches!(op, 0x47 | 0x57) && matches!(format, 5 | 6 | 18 | 19) {
            let add = if format == 18 { 32 } else { 0 };
            let taps = if op == 0x47 {
                [32u32, 32, 0, 0, 64, 64, 32, 32]
            } else {
                [64u32, 64, 32, 32, 32, 64, 32, 0]
            };
            mem.write(output, &taps.into_iter().flat_map(|v| (v + add).to_le_bytes()).collect::<Vec<_>>());
        } else if op == 0x27 && matches!(format, 5 | 6 | 18 | 19) {
            let dual = matches!(format, 18 | 19);
            let expected: [u32; 8] = [32, if dual { 64 } else { 0 }, 0, 1, 64, if dual { 96 } else { 0 }, 0, 1];
            mem.write(output, &expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        } else if op == 0x5f {
            // Gather taps in (BL, BR, TR, TL) order; the first gather's
            // +1 X offset clamps both columns to the right edge.
            let expected = [1.0f32, 1., 0., 0., 0., 1., 0., 0.];
            mem.write(output, &expected.into_iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<_>>());
        } else if op == 0x37 {
            let expected = [0.125f32, 0., 0., 1., 0., 0., 0., 1.];
            mem.write(output, &expected.into_iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<_>>());
        } else if op == 0x2f {
            let expected = [
                if filter == 1 { 0.25f32 } else { 1.0 },
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ];
            mem.write(
                output,
                &expected
                    .into_iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect::<Vec<_>>(),
            );
        } else if op == 0x22 {
            let expected = [0.25f32, 0.0, 0.0, 1.0, 0.25, 0.0, 0.0, 1.0];
            mem.write(
                output,
                &expected
                    .into_iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect::<Vec<_>>(),
            );
        } else if dim == 3 && sample {
            // Face +X at normalized (0.25,0.25), first cube then second cube.
            let expected = [0.0f32, 0.0, 0.0, 1.0, 0.75, 0.0, 0.0, 1.0];
            mem.write(
                output,
                &expected
                    .into_iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect::<Vec<_>>(),
            );
        } else {
            let inst = rdna::decode_program(&code).unwrap();
            Group::new(
                &inst,
                &mut mem,
                Launch {
                    wave64: false,
                    local_size: [1, 1, 1],
                    rsrc2: 32,
                    user: user.clone(),
                    group: [0; 3],
                    threads: [0; 3],
                    lds_bytes: 0,
                    code_base: base,
                    float_mode: 0xc0,
                    probe: None,
                },
            )
            .run(1000)
            .unwrap();
        }
        let mut b = Builder::new(SIZES[0], SIZES[1], SIZES[2], &[]);
        let mut set = |addr: u32, words: &[u32]| {
            b.push(
                node(Op::State(State::Set {
                    bank: Bank::Shader,
                    first: (addr - 0xB000) / 4,
                    values: Body {
                        first: 0,
                        count: words.len() as u32,
                    },
                })),
                &|i| words[i as usize],
            )
            .unwrap();
        };
        set(0xB81C, &[1, 1, 1]);
        set(0xB830, &[(base >> 8) as u32, (base >> 40) as u32]);
        set(0xB848, &[0, 32]);
        set(0xB900, &user);
        b.push(
            node(Op::Dispatch(Dispatch::Direct {
                groups: [1, 1, 1],
                initiator: 0x8001,
            })),
            &|_| 0,
        )
        .unwrap();
        if store {
            // A following buffer-only dispatch in the same GPU span must see
            // image writes, including private texture writeback.
            let texel = image
                + mem
                    .layout
                    .offset(base_level as usize + usize::from(mip), 0, x, y);
            let mut reader = Asm::new();
            reader.vop1("v_mov_b32", 0, I(0));
            reader.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false);
            reader.sopp("s_waitcnt", 0);
            reader.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, true, false);
            reader.end();
            let reader = reader.words();
            let mut data = rdna::conformance::raw_buffer(texel, 4).to_vec();
            data.extend(rdna::conformance::raw_buffer(output + 16, 4));
            let reader_base = base + 256;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    reader.as_ptr(),
                    reader_base as *mut u32,
                    reader.len(),
                );
            }
            Group::new(
                &rdna::decode_program(&reader).unwrap(),
                &mut mem,
                Launch {
                    wave64: false,
                    local_size: [1, 1, 1],
                    rsrc2: 16,
                    user: data.clone(),
                    group: [0; 3],
                    threads: [0; 3],
                    lds_bytes: 0,
                    code_base: reader_base,
                    float_mode: 0xc0,
                    probe: None,
                },
            )
            .run(1000)
            .unwrap();
            let mut set = |addr: u32, words: &[u32]| {
                b.push(
                    node(Op::State(State::Set {
                        bank: Bank::Shader,
                        first: (addr - 0xB000) / 4,
                        values: Body {
                            first: 0,
                            count: words.len() as u32,
                        },
                    })),
                    &|i| words[i as usize],
                )
                .unwrap();
            };
            set(
                0xB830,
                &[(reader_base >> 8) as u32, (reader_base >> 40) as u32],
            );
            set(0xB848, &[0, 16]);
            set(0xB900, &data);
            b.push(
                node(Op::Dispatch(Dispatch::Direct {
                    groups: [1, 1, 1],
                    initiator: 0x8001,
                })),
                &|_| 0,
            )
            .unwrap();
        }
        let count_uploads = |status: &str| {
            status.split_once(" GPU detile uploads").unwrap().0
                .split_whitespace().last().unwrap().parse::<u64>().unwrap()
        };
        let uploads_before = ((format, op, swizzle) == (77, 0, 9)).then(|| {
            let mut status = String::new();
            backend.status(&mut status);
            count_uploads(&status)
        });
        let ticket = backend.submit(QueueId(0), b.take(None).0);
        assert_eq!(
            backend.wait(ticket, Duration::from_secs(60)),
            WaitResult::Complete
        );
        backend.make_current(
            QueueId(0),
            GuestRange {
                start: image,
                size: mem.layout.slice_size * u64::from(mem.layout.padded_slices(slices)),
            },
            false,
        );
        let actual = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size) };
        let mut status = String::new();
        backend.status(&mut status);
        assert!(status.contains("dispatch skip reasons {}; draw skip reasons {}; other errors {}"), "{status}");
        if let Some(before) = uploads_before {
            assert!(count_uploads(&status) > before, "{status}");
        }
        let o = (output - base) as usize;
        for c in 0..if store { 5 } else { 8 } {
            let got = u32::from_le_bytes(actual[o + c * 4..o + c * 4 + 4].try_into().unwrap());
            let expected =
                u32::from_le_bytes(mem.data[o + c * 4..o + c * 4 + 4].try_into().unwrap());
            let minification =
                last_level > base_level && (filter & 32 != 0 || (op == 0x24 && filter & 64 == 0));
            let bilinear = if minification {
                (filter & 1) ^ ((filter >> 4) & 1) != 0
            } else {
                filter & 1 != 0
            };
            if sample && bilinear {
                // Hardware filtering can round fractional weights; these are values in [0,1].
                assert!(
                    (f32::from_bits(got) - f32::from_bits(expected)).abs() <= 1.0 / 256.0,
                    "{format} {op} {filter} {address} got {got:x} expected {expected:x}"
                );
            } else {
                assert_eq!(
                    got, expected,
                    "format {format} op {op} swizzle {swizzle} component {c} {status}"
                );
            }
        }
        let at = (image - base) as usize;
        assert!(
            actual[at..at + mem.layout.slice_size as usize * slices as usize]
                == mem.data[at..at + mem.layout.slice_size as usize * slices as usize],
            "image writeback format {format} op {op} swizzle {swizzle} {status}"
        );
    }
    println!("Metal image oracle: {count} cases");
    backend.shut_down();
    drop(backend);
    unsafe {
        libc::munmap(ptr, size);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn gfx10_layout_addresses() {
    // Independent offsets from the runtime's addrlib/KytyPS5 layout checks.
    if tiling::pipes_log2() == 4 {
        for (sw, el, x, y, expected) in [
            (27, 3, 0, 64, 264192),
            (27, 3, 474, 77, 507440),
            (27, 3, 207, 97, 371064),
            (27, 4, 240, 77, 513824),
            (27, 4, 207, 194, 994768),
            (24, 3, 207, 97, 371128),
            (24, 3, 452, 116, 514688),
        ] {
            let block = tiling::layout(sw, el, 1, 1, 1).unwrap();
            let layout = tiling::layout(sw, el, block.block_w * 4, block.block_h * 4, 1).unwrap();
            assert_eq!(layout.offset(0, 0, x, y), expected);
        }
    }
    let layout = tiling::layout(1, 1, 64, 64, 7).unwrap();
    assert_eq!(layout.slice_size, 11776);
    assert_eq!(
        layout.mips.iter().map(|m| m.offset).collect::<Vec<_>>(),
        [3584, 1536, 1024, 768, 512, 256, 0]
    );
    let rgb = tiling::linear_96(23, 3, 2);
    assert_eq!(rgb.offset(0, 0, 22, 2), 512 + 2 * 512 + 22 * 12);
    assert_eq!(rgb.offset(1, 0, 10, 0), 10 * 12);
}

#[cfg(target_os = "macos")]
#[test]
fn mesh_triangle() {
    for scenario in [
        "solid",
        "parallel",
        "single_slice_position_export",
        "wave64",
        "ps_wave64",
        "ps_wave64_masks",
        "ps_wave64_wqm",
        "ps_wave64_kill",
        "subgroup",
        "lds",
        "screen",
        "explicit",
        "linear",
        "perspective",
        "mixed",
        "mixed_same",
        "bary",
        "flat",
        "per_vertex",
        "per_vertex_flat",
        "strip16",
        "strip32",
        "offset16",
        "instances",
        "scissor",
        "cull",
        "cull_flip",
        "mrt",
        "mrt_extent",
        "mrt8",
        "uint_target",
        "rgb10a2_target",
        "tiled_rgb10a2",
        "slice_target",
        "blend",
        "depth",
        "depth16",
        "depth_only",
        "mrtz",
        "stencil_export",
        "stencil_test",
        "attachmentless",
        "tiled",
        "image",
        "sample",
        "sample_cube_2d",
        "feedback",
        "kill",
        "position",
        "derivative",
        "derivative_wave64",
        "quad_swizzle_wave64",
        "compressed",
        "mask",
        "boundary",
        "rectangle",
        "unsupported_msaa",
        "unsupported_tess",
        "unsupported_streamout",
        "unsupported_legacy",
    ] {
        draw_scenario(scenario, None);
    }
}

#[cfg(target_os = "macos")]
fn draw_scenario(scenario: &str, cache: Option<(&std::path::Path, bool)>) {
    use backend_metal::metal::{DisplayFormat, DisplaySurface, MetalGpu};
    use guest_gpu::{
        ir::{Draw, State},
        registers::Bank,
    };
    use rdna::asm::{Asm, Src::*};
    let size = 256 * 1024;
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED);
    let base = ptr as u64;
    let host = Host(base..base + size as u64);
    let host: Arc<dyn MetalHost> = match cache {
        Some((dir, _)) => Arc::new(CacheHost(host, dir.to_owned())),
        None => Arc::new(host),
    };
    let gpu = Arc::new(MetalGpu::open(host.metal_cache_dir()).expect("Metal GPU"));
    let memory = gpu.clone();
    let backend = MetalBackend::with_gpu(host, gpu.clone(), gpu.name(), Box::new(move || memory.memory()));
    let mapping = MapEvent {
        range: GuestRange {
            start: base,
            size: size as u64,
        },
        generation: 1,
        seq: 1,
        kind: MappingKind::Flexible,
        protection: 3,
        memory_type: 0,
        physical: 0,
        section_offset: 0,
        backing: None,
        name: "mesh triangle",
    };
    backend.mapped(&mapping);
    let interpolation = matches!(
        scenario,
        "linear"
            | "perspective"
            | "mixed"
            | "mixed_same"
            | "flat"
            | "per_vertex"
            | "per_vertex_flat"
    );
    let strip = matches!(scenario, "strip16" | "strip32" | "offset16");
    let mut gs = Asm::new();
    // Vertex ID selects a float4 from a guest buffer.
    gs.mubuf("buffer_load_dwordx4", 10, 5, 8, I(0), 0, false, true);
    gs.sopp("s_waitcnt", 0);
    if scenario == "attachmentless" {
        gs.vop1("v_mov_b32", 20, L(0x12345678));
        gs.mubuf("buffer_store_dword", 20, 5, 8, I(0), 0, false, true);
    }
    if scenario == "lds" {
        gs.vop2("v_lshlrev_b32", 16, I(2), 5);
        gs.ds("ds_write_b32", 0, 16, 10, 0, 0);
        gs.sopp("s_waitcnt", 0);
        gs.sopp("s_barrier", 0);
        gs.vop2("v_xor_b32", 17, I(1), 5);
        gs.vop2("v_min_u32", 17, I(2), 17);
        gs.vop2("v_lshlrev_b32", 17, I(2), 17);
        gs.ds("ds_read_b32", 10, 17, 0, 0, 0);
        gs.sopp("s_waitcnt", 0);
    }
    if scenario == "instances" {
        gs.vop1("v_cvt_f32_u32", 15, V(8));
        gs.vop2("v_add_f32", 10, V(15), 10);
    }
    if scenario == "explicit" {
        gs.sop1("s_mov_b32", 124, L(0x1003));
        gs.sopp("s_sendmsg", 9);
        gs.raw(&[0xf8000941, 0]);
    }
    if interpolation {
        gs.vop1("v_cvt_f32_u32", 14, V(5));
        gs.vop2("v_mul_f32", 14, L(0.5f32.to_bits()), 14);
        gs.raw(&[0xf800020f, 0x0e0e0e0e]);
    }
    if scenario == "single_slice_position_export" {
        gs.raw(&[0xf80000df, 0x0d0c0b0a]); // POS1 layer export on a single-slice color target.
    }
    gs.raw(&[0xf80008cf, 0x0d0c0b0a]);
    gs.end();
    let gs = gs.words();
    let mut ps = Asm::new();
    if matches!(
        scenario,
        "position" | "derivative" | "derivative_wave64" | "quad_swizzle_wave64"
    ) {
        ps.vop1("v_mov_b32", 16, V(0));
        if scenario == "position" {
            for k in 1..4 {
                ps.vop1("v_mov_b32", 16 + k, V(k));
            }
        } else {
            // Quad permutation (1,0,3,2) exchanges the horizontal neighbors.
            if scenario == "quad_swizzle_wave64" {
                ps.ds("ds_swizzle_b32", 17, 0, 0, 0, 0x80b1);
            } else {
                ps.vop1("v_mov_b32", 17, Code(250));
                ps.raw(&[0xff04b100]);
            }
            ps.vop2("v_sub_f32", 16, V(16), 17);
            ps.vop2("v_and_b32", 16, L(0x7fffffff), 16);
        }
    }
    if scenario == "bary" {
        ps.vop1("v_mov_b32", 16, V(0));
        ps.vop1("v_mov_b32", 17, V(2));
    }
    if interpolation {
        ps.raw(&[0xc8100000, 0xc8110001]);
        ps.vop1("v_mov_b32", 0, V(4));
        if scenario == "mixed" {
            ps.raw(&[0xc8140402, 0xc8150403]);
        } else if scenario == "mixed_same" {
            ps.raw(&[0xc8140002, 0xc8150003]);
        }
    } else if scenario == "ps_wave64" {
        ps.sop1("s_mov_b32", 124, S(0));
        ps.vop1("v_mov_b32", 0, S(124));
    } else {
        ps.vop1("v_mov_b32", 0, S(0));
    }
    ps.vop1(
        "v_mov_b32",
        1,
        if matches!(scenario, "mixed" | "mixed_same") {
            V(5)
        } else {
            S(1)
        },
    );
    ps.vop1("v_mov_b32", 2, S(2));
    ps.vop1("v_mov_b32", 3, S(3));
    if scenario == "ps_wave64" {
        // Load ordinary uniform data into the VCC register pair, then
        // copy it into normal scalar registers before the color export.
        ps.raw(&[0xf4000000 | (1 << 18) | (106 << 6) | 2, 0xfa000000]);
        ps.sopp("s_waitcnt", 0);
        ps.sop1("s_mov_b64", 8, S(106));
        ps.raw(&[0xf4000000 | (1 << 18) | (10 << 6) | 53, 0xfa000000]);
        ps.sopp("s_waitcnt", 0);
        ps.vop1("v_mov_b32", 0, S(10));
        ps.vop1("v_mov_b32", 1, S(11));
    }
    if matches!(scenario, "image" | "sample" | "sample_cube_2d" | "feedback") {
        ps.vop1("v_mov_b32", 1, I(0));
        ps.vop1("v_mov_b32", 2, I(0));
        let op = if matches!(scenario, "sample" | "sample_cube_2d") { 0x20 } else { 0 };
        let dim = if scenario == "sample_cube_2d" { 3 } else { 1 };
        ps.raw(&[0xf0000f00 | (op << 18) | (dim << 3), (2 << 21) | 0x0501]);
        ps.sopp("s_waitcnt", 0);
        for k in 0..4 {
            ps.vop1("v_mov_b32", k, V(5 + k));
        }
    }
    if matches!(scenario, "per_vertex" | "per_vertex_flat") {
        ps.raw(&[0xc8020000, 0xc8060001, 0xc80a0002]);
    }
    if scenario == "position" {
        ps.vop2("v_mul_f32", 0, L((1.0f32 / 64.).to_bits()), 16);
        ps.vop1("v_mov_b32", 1, V(17));
        ps.vop1("v_mov_b32", 2, V(18));
        ps.vop1("v_cvt_f32_u32", 3, V(19));
    }
    if matches!(
        scenario,
        "derivative" | "derivative_wave64" | "quad_swizzle_wave64"
    ) {
        ps.vop1("v_mov_b32", 0, V(16));
    }
    if matches!(scenario, "ps_wave64_masks" | "ps_wave64_kill") {
        // Compare, save EXEC, conditionally write, restore EXEC, and select by VCC.
        ps.sop1("s_mov_b32", 107, L(1.0f32.to_bits()));
        ps.vopc("v_cmp_eq_f32", S(0), 0);
        ps.vop1("v_mov_b32", 1, S(107));
        ps.sop1("s_and_saveexec_b64", 8, S(106));
        ps.sopp("s_cbranch_execz", 1);
        ps.vop1("v_mov_b32", 0, I(0));
        ps.sop1("s_mov_b64", 126, S(8));
        ps.vop2("v_cndmask_b32", 0, I(0), 3);
        if scenario == "ps_wave64_kill" {
            ps.sop1("s_mov_b64", 126, I(0));
        }
    }
    if scenario == "ps_wave64_wqm" {
        ps.sop1("s_mov_b32", 126, L(0x11111111));
        ps.sop1("s_wqm_b64", 126, S(126));
        ps.vop1("v_mov_b32", 0, S(0));
    }
    if scenario == "kill" {
        ps.sop1("s_mov_b32", 126, I(0));
    }
    if scenario == "bary" {
        ps.vop1("v_mov_b32", 0, V(16));
        ps.vop1("v_mov_b32", 1, V(17));
    }
    if scenario == "stencil_export" {
        ps.vop1("v_mov_b32", 5, I(37));
        ps.raw(&[0xf8000082, 5 << 8]);
    }
    if scenario == "mrtz" {
        ps.vop1("v_mov_b32", 5, L(0.25f32.to_bits()));
        ps.raw(&[0xf8000081, 5]);
    }
    if matches!(scenario, "mrt" | "mrt_extent") {
        ps.raw(&[0xf800001f, 0x03020001]);
    }
    if scenario == "mrt8" {
        for target in 1..8 {
            ps.raw(&[0xf800000f | (target << 4), 0x03020100]);
        }
    }
    if scenario == "compressed" {
        ps.vop1("v_mov_b32", 0, L(0x00003c00));
        ps.vop1("v_mov_b32", 1, L(0x3c000000));
        ps.raw(&[0xf8001c0f, 0x00000100]);
    } else {
        ps.raw(&[0xf800180f, 0x03020100]);
    }
    ps.end();
    let ps = ps.words();
    let mut verts = [
        [-0.5f32, 0.5, 0.5, 1.],
        [0.5, 0.5, 0.5, 1.],
        [-0.5, -0.5, 0.5, 1.],
        [0.5, -0.5, 0.5, 1.],
    ];
    if matches!(scenario, "perspective" | "mixed" | "mixed_same" | "bary") {
        for v in &mut verts[1] {
            *v *= 2.;
        }
    }
    if scenario == "instances" {
        for v in &mut verts {
            v[0] -= 0.5;
        }
    }
    if scenario == "lds" {
        verts[0][0] = 0.5;
        verts[1][0] = -0.5;
    }
    if scenario == "screen" {
        for v in &mut verts {
            v[0] = 32. + 32. * v[0];
            v[1] = 32. - 32. * v[1];
        }
    }
    if strip {
        verts.swap(0, 3);
        verts.swap(1, 2);
    }
    let vertex_count = if scenario == "subgroup" {
        96
    } else if scenario == "wave64" {
        63
    } else if strip {
        4
    } else {
        3
    };
    let vertex_address = base + 8192;
    let mut vertex_data = vec![[0.0f32, 0., 0.5, 1.]; vertex_count as usize];
    if matches!(scenario, "subgroup" | "wave64") {
        vertex_data[vertex_count as usize - 3..].copy_from_slice(&verts[..3]);
    } else {
        vertex_data.copy_from_slice(&verts[..vertex_count as usize]);
    }
    let target = base + 16384;
    let target2 = base + 32768;
    let depth = base + 65536;
    let index = base + 1024;
    let image = if scenario == "feedback" { target } else { base + 81920 };
    unsafe {
        std::ptr::copy_nonoverlapping(gs.as_ptr(), base as *mut u32, gs.len());
        std::ptr::copy_nonoverlapping(ps.as_ptr(), (base + 256) as *mut u32, ps.len());
        std::ptr::copy_nonoverlapping(
            vertex_data.as_ptr().cast::<f32>(),
            vertex_address as *mut f32,
            vertex_data.len() * 4,
        );
        if scenario == "strip16" {
            std::ptr::copy_nonoverlapping([3u16, 2, 1, 0].as_ptr(), index as *mut u16, 4);
        } else if scenario == "offset16" {
            std::ptr::copy_nonoverlapping([65535u16, 3, 2, 1, 0].as_ptr(), index as *mut u16, 5);
        } else {
            std::ptr::copy_nonoverlapping([3u32, 2, 1, 0].as_ptr(), index as *mut u32, 4);
        }
        if matches!(scenario, "depth" | "depth_only" | "mrtz") {
            std::slice::from_raw_parts_mut(depth as *mut f32, 64 * 64).fill(1.0);
        }
        if scenario == "depth16" {
            std::slice::from_raw_parts_mut(depth as *mut u16, 128 * 64).fill(u16::MAX);
        }
        if matches!(scenario, "image" | "sample" | "sample_cube_2d" | "feedback") {
            (image as *mut u32).write(0xff0000ff);
        }
        if scenario == "ps_wave64" {
            let data = image + 8;
            std::ptr::copy_nonoverlapping(
                [data as u32, (data >> 32) as u32, 1.0f32.to_bits(), 0].as_ptr(),
                image as *mut u32,
                4,
            );
        }
        if scenario == "slice_target" {
            std::slice::from_raw_parts_mut(target as *mut u32, 64 * 64).fill(0x11223344);
        }
        if scenario == "mask" {
            std::slice::from_raw_parts_mut(target as *mut u32, 64 * 64).fill(0x11223344);
        }
    }
    let mut b = Builder::new(SIZES[0], SIZES[1], SIZES[2], &[]);
    fn set(b: &mut Builder, bank: Bank, first: u32, words: &[u32]) {
        b.push(
            node(Op::State(State::Set {
                bank,
                first,
                values: Body {
                    first: 0,
                    count: words.len() as u32,
                },
            })),
            &|i| words[i as usize],
        )
        .unwrap();
    }
    fn c(b: &mut Builder, addr: u32, val: u32) {
        set(b, Bank::Context, (addr - 0x28000) / 4, &[val]);
    }
    set(
        &mut b,
        Bank::Shader,
        0xc8,
        &[(base >> 8) as u32, (base >> 40) as u32],
    );
    set(
        &mut b,
        Bank::Shader,
        8,
        &[((base + 256) >> 8) as u32, (base >> 40) as u32],
    );
    set(
        &mut b,
        Bank::Shader,
        0x8b,
        &[8 | if scenario == "lds" { 1 << 19 } else { 0 }],
    );
    set(
        &mut b,
        Bank::Shader,
        0x8c,
        &[
            vertex_address as u32,
            ((vertex_address >> 32) as u32) & 65535 | (16 << 16),
            vertex_count,
            rdna::conformance::raw_buffer(vertex_address, vertex_count * 16)[3] & !(3 << 28),
        ],
    );
    set(&mut b, Bank::Shader, 0xb, &[8]);
    let color = if scenario == "blend" {
        [1.0f32, 0., 0., 0.5]
    } else {
        [1.0f32, 0., 0., 1.]
    };
    set(&mut b, Bank::Shader, 0xc, &color.map(f32::to_bits));
    if scenario == "ps_wave64" {
        set(&mut b, Bank::Shader, 0xb, &[12]);
        set(
            &mut b,
            Bank::Shader,
            0x10,
            &[image as u32, (image >> 32) as u32],
        );
    }
    if matches!(scenario, "image" | "sample" | "sample_cube_2d" | "feedback") {
        set(&mut b, Bank::Shader, 0xb, &[24]);
        set(
            &mut b,
            Bank::Shader,
            0xc,
            &[
                (image >> 8) as u32,
                ((image >> 40) as u32) | (56 << 20),
                0,
                (9 << 28) | 0xfac | if scenario == "feedback" { 9 << 20 } else { 0 },
                0,
                0,
                0,
                0,
                2 | (2 << 3),
                0xfff000,
                0,
                0,
            ],
        );
    }
    c(
        &mut b,
        0x28b54,
        (if scenario == "wave64" { 0 } else { 1 << 22 })
            | (if scenario == "unsupported_legacy" {
                0
            } else {
                1 << 13
            })
            | if scenario == "unsupported_tess" { 1 } else { 0 },
    );
    if scenario == "unsupported_msaa" {
        c(&mut b, 0x28be0, 1);
    }
    if scenario == "unsupported_streamout" {
        c(&mut b, 0x28b94, 1);
    }
    c(
        &mut b,
        0x286d8,
        (if matches!(
            scenario,
            "ps_wave64"
                | "ps_wave64_masks"
                | "ps_wave64_kill"
                | "ps_wave64_wqm"
                | "derivative_wave64"
                | "quad_swizzle_wave64"
        ) {
            0
        } else {
            1 << 15
        }) | if scenario == "mixed" {
            2
        } else {
            u32::from(interpolation)
        },
    );
    if interpolation || scenario == "bary" {
        c(
            &mut b,
            0x286d0,
            if scenario == "linear" {
                1 << 5
            } else if matches!(scenario, "mixed" | "mixed_same" | "bary") {
                (1 << 5) | (1 << 1)
            } else {
                1 << 1
            },
        );
        c(
            &mut b,
            0x286cc,
            if scenario == "linear" {
                1 << 5
            } else if matches!(scenario, "mixed" | "mixed_same" | "bary") {
                (1 << 5) | (1 << 1)
            } else {
                1 << 1
            },
        );
        c(
            &mut b,
            0x28644,
            if matches!(scenario, "flat" | "per_vertex_flat") {
                1 << 10
            } else {
                0
            },
        );
        if scenario == "mixed" {
            c(&mut b, 0x28648, 0);
        }
    }
    if matches!(
        scenario,
        "position" | "derivative" | "derivative_wave64" | "quad_swizzle_wave64"
    ) {
        let mask = if scenario == "position" {
            (1 << 8) | (1 << 12) | (1 << 13) | (1 << 14)
        } else {
            1 << 8
        };
        c(&mut b, 0x286d0, mask);
        c(&mut b, 0x286cc, mask);
        c(&mut b, 0x28814, 4);
    }
    c(
        &mut b,
        0x28714,
        if matches!(scenario, "mrt" | "mrt_extent") {
            0x99
        } else if scenario == "mrt8" {
            0x99999999
        } else if scenario == "compressed" {
            4
        } else {
            9
        },
    );
    c(
        &mut b,
        0x28238,
        if matches!(scenario, "mrt" | "mrt_extent") {
            255
        } else if scenario == "mrt8" {
            u32::MAX
        } else if matches!(scenario, "depth_only" | "attachmentless") {
            0
        } else if scenario == "mask" {
            1
        } else {
            15
        },
    );
    c(
        &mut b,
        0x2823c,
        if matches!(scenario, "mrt" | "mrt_extent") {
            255
        } else if scenario == "mrt8" {
            u32::MAX
        } else if matches!(scenario, "depth_only" | "attachmentless") {
            0
        } else {
            15
        },
    );
    let target_count = if scenario == "mrt8" {
        8
    } else if matches!(scenario, "mrt" | "mrt_extent") {
        2
    } else {
        1
    };
    for i in 0..target_count {
        let t = target + u64::from(i) * 16384;
        c(&mut b, 0x28c60 + 0x3c * i, (t >> 8) as u32);
        c(&mut b, 0x28e40 + 4 * i, (t >> 40) as u32);
        if scenario == "slice_target" {
            c(&mut b, 0x28c6c + 0x3c * i, 1 | 1 << 13);
        }
        c(
            &mut b,
            0x28c70 + 0x3c * i,
            if scenario == "uint_target" {
                (4 << 2) | (4 << 8)
            } else if matches!(scenario, "rgb10a2_target" | "tiled_rgb10a2") {
                9 << 2
            } else {
                10 << 2
            },
        );
        c(
            &mut b,
            0x28ec0 + 4 * i,
            63 << 14
                | if i == 1 && scenario == "mrt_extent" {
                    31
                } else {
                    63
                },
        );
        c(
            &mut b,
            0x28ee0 + 4 * i,
            (1 << 24)
                | u32::from(scenario == "slice_target")
                | (match scenario {
                    "tiled" | "tiled_rgb10a2" => 27,
                    "boundary" | "feedback" => 9,
                    _ => 0,
                } << 14),
        );
    }
    c(
        &mut b,
        0x28818,
        if scenario == "screen" { 0x130 } else { 0x3f },
    );
    c(&mut b, 0x28810, 1 << 19);
    if scenario == "single_slice_position_export" {
        c(&mut b, 0x2881c, (1 << 18) | (1 << 21) | (1 << 24));
    }
    for (r, v) in [
        (0x2843c, 32.0f32),
        (0x28440, 32.),
        (0x28444, -32.),
        (0x28448, 32.),
        (0x2844c, 1.),
        (0x28450, 0.),
    ] {
        c(&mut b, r, v.to_bits());
    }
    if scenario == "scissor" {
        c(&mut b, 0x28030, 24 | 20 << 16);
        c(&mut b, 0x28034, 40 | 40 << 16);
    }
    if scenario == "cull" {
        c(&mut b, 0x28814, 2);
    }
    if scenario == "cull_flip" {
        c(&mut b, 0x28814, 6);
    }
    if scenario == "blend" {
        c(&mut b, 0x28780, (1 << 30) | 4 | (5 << 8));
    }
    if matches!(scenario, "depth" | "depth16" | "depth_only" | "mrtz") {
        c(&mut b, 0x28040, if scenario == "depth16" { 1 } else { 3 });
        if scenario == "mrtz" {
            c(&mut b, 0x28710, 1);
            c(&mut b, 0x2880c, 1);
        }
        c(&mut b, 0x28048, (depth >> 8) as u32);
        c(&mut b, 0x28068, (depth >> 40) as u32);
        c(&mut b, 0x28050, (depth >> 8) as u32);
        c(&mut b, 0x28070, (depth >> 40) as u32);
        c(&mut b, 0x2801c, 63 | 63 << 16);
        c(&mut b, 0x28800, 6 | (1 << 4));
    }
    if scenario == "stencil_test" {
        c(&mut b, 0x28044, 1);
        c(&mut b, 0x2804c, (depth >> 8) as u32);
        c(&mut b, 0x2806c, (depth >> 40) as u32);
        c(&mut b, 0x28054, (depth >> 8) as u32);
        c(&mut b, 0x28074, (depth >> 40) as u32);
        c(&mut b, 0x2801c, 63 | 63 << 16);
        c(&mut b, 0x28800, 1 | (7 << 8));
        c(&mut b, 0x2842c, 3 << 4);
        c(&mut b, 0x28430, 7 | (255 << 8) | (255 << 16));
    }
    set(
        &mut b,
        Bank::Uconfig,
        0x242,
        &[if strip {
            6
        } else if scenario == "rectangle" {
            17
        } else {
            4
        }],
    );
    if scenario == "subgroup" {
        set(&mut b, Bank::Uconfig, 0x25b, &[96]);
    }
    if scenario == "instances" {
        b.push(node(Op::State(State::Instances(2))), &|_| 0)
            .unwrap();
    }
    let draw = if strip {
        b.push(
            node(Op::State(State::IndexType(u32::from(
                scenario == "strip32",
            )))),
            &|_| 0,
        )
        .unwrap();
        if scenario == "offset16" {
            b.push(node(Op::State(State::IndexBase(index))), &|_| 0)
                .unwrap();
            b.push(node(Op::State(State::IndexCount(5))), &|_| 0)
                .unwrap();
            Draw::IndexOffset { count: 4, first: 1 }
        } else {
            Draw::Indexed {
                count: 4,
                address: index,
            }
        }
    } else {
        Draw::Auto {
            count: vertex_count,
        }
    };
    b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
    if scenario == "parallel" {
        for i in 0..32 {
            let draw_color = if i != 31 { [0, 1.0f32.to_bits(), 0, color[3].to_bits()] } else { color.map(f32::to_bits) };
            set(&mut b, Bank::Shader, 0xc, &draw_color);
            b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
        }
    }
    if matches!(scenario, "blend" | "depth" | "depth16" | "mrtz") {
        set(
            &mut b,
            Bank::Shader,
            0xc,
            &[0, 1.0f32.to_bits(), 0, color[3].to_bits()],
        );
        b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
    }
    if matches!(scenario, "image" | "sample" | "sample_cube_2d") {
        b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
    }
    if scenario == "boundary" {
        let mut cs = Asm::new();
        cs.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false);
        cs.sopp("s_waitcnt", 0);
        cs.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, true, false);
        cs.end();
        let code = cs.words();
        let read = target
            + tiling::layout(9, 2, 64, 64, 1)
                .unwrap()
                .offset(0, 0, 20, 20);
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), (base + 2048) as *mut u32, code.len());
        }
        set(&mut b, Bank::Shader, (0xb81c - 0xb000) / 4, &[1, 1, 1]);
        set(
            &mut b,
            Bank::Shader,
            (0xb830 - 0xb000) / 4,
            &[((base + 2048) >> 8) as u32, (base >> 40) as u32],
        );
        set(&mut b, Bank::Shader, (0xb84c - 0xb000) / 4, &[16]);
        let mut user = rdna::conformance::raw_buffer(read, 4).to_vec();
        user.extend(rdna::conformance::raw_buffer(base + 4096, 4));
        set(&mut b, Bank::Shader, (0xb900 - 0xb000) / 4, &user);
        b.push(
            node(Op::Dispatch(Dispatch::Direct {
                groups: [1, 1, 1],
                initiator: 0x8001,
            })),
            &|_| 0,
        )
        .unwrap();
        c(&mut b, 0x28c60, (target2 >> 8) as u32);
        c(&mut b, 0x28ee0, 1 << 24);
        set(
            &mut b,
            Bank::Shader,
            0xc,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
        // A change of attachments ends the pass even without intervening dispatch or CP work.
        c(&mut b, 0x28c60, (target >> 8) as u32);
        c(&mut b, 0x28ee0, (1 << 24) | (9 << 14));
        set(
            &mut b,
            Bank::Shader,
            0xc,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
        b.push(label(base + 4100, 1), &|_| 0).unwrap();
        b.push(node(Op::Draw(draw)), &|_| 0).unwrap();
    }
    let ticket = backend.submit(QueueId(0), b.take(None).0);
    assert_eq!(
        backend.wait(ticket, Duration::from_secs(60)),
        WaitResult::Complete
    );
    let mut status = String::new();
    backend.status(&mut status);
    eprintln!("{scenario}: {status}");
    if scenario.starts_with("unsupported_") {
        let reason = match scenario {
            "unsupported_msaa" => "MSAA",
            "unsupported_tess" => "tessellation",
            "unsupported_streamout" => "streamout",
            "unsupported_legacy" => "legacy non-NGG",
            _ => unreachable!(),
        };
        assert!(
            status.contains("1 skipped draws") && status.contains(reason),
            "{status}"
        );
        backend.shut_down();
        unsafe {
            libc::munmap(ptr, size);
        }
        return;
    }
    assert!(status.contains("dispatch skip reasons {}; draw skip reasons {}; other errors {}"), "{scenario}: {status}");
    if scenario == "solid" {
        assert!(status.contains("1 vertex-route draws"), "{status}");
    } else if scenario == "explicit" {
        assert!(status.contains("0 vertex-route draws"), "{status}");
    }
    if let Some((_, hit)) = cache {
        let expected = if hit { "archive hits 1, misses 0, indexed hits 1" } else { "archive hits 0, misses 1" };
        assert!(status.contains(expected), "{status}");
    }
    if scenario == "boundary" {
        assert!(status.contains("4 render passes"), "{scenario}: {status}");
        assert_eq!(unsafe { *((base + 4096) as *const u32) }, 0xff0000ff);
        assert_eq!(unsafe { *((base + 4100) as *const u32) }, 1);
    } else {
        assert!(status.contains("1 render passes"), "{scenario}: {status}");
    }
    if scenario == "attachmentless" {
        for i in 0..vertex_count as usize {
            assert_eq!(unsafe { *((vertex_address as *const u32).add(i * 4)) }, 0x12345678);
        }
    }
    let target = if scenario == "slice_target" {
        let untouched = unsafe { std::slice::from_raw_parts(target as *const u32, 64 * 64) };
        assert!(untouched.iter().all(|&word| word == 0x11223344));
        target + 16384
    } else {
        target
    };
    let layout = tiling::layout(
        match scenario {
            "tiled" | "tiled_rgb10a2" => 27,
            "boundary" | "feedback" => 9,
            _ => 0,
        },
        2,
        64,
        64,
        1,
    )
    .unwrap();
    let presented = matches!(scenario, "tiled" | "tiled_rgb10a2").then(|| {
        // Both draws advertise a tiled 8-bit display. CB_COLOR supplies
        // the actual mode 27 layout and the packing of the source bytes.
        gpu.screenshot(target, DisplaySurface {
            width: 64,
            height: 64,
            swizzle: 10,
            pitch: 64,
            format: DisplayFormat::Bgra8Srgb,
        }).unwrap()
    });
    // Reading GPU-owned attachments through their guest addresses requests a
    // writeback explicitly. Presentation above consumes the Metal texture.
    backend.make_current(QueueId(0), GuestRange { start: base, size: size as u64 }, false);
    let pixels = unsafe { std::slice::from_raw_parts(target as *const u32, layout.slice_size as usize / 4) };
    // Pixel centers and D3D top-left rule: top/left inclusive, diagonal exclusive.
    // Interpolated unorm channel values allow one LSB for rasterizer precision.
    for y in 0..64 {
        for x in 0..64 {
            let inside = if strip || scenario == "rectangle" {
                x >= 16 && x < 48 && y >= 16 && y < 48
            } else if scenario == "instances" {
                y >= 16 && ((x < 32 && x + y < 47) || (x >= 32 && x + y < 79))
            } else {
                x >= 16 && y >= 16 && x + y < 63
            };
            let inside = inside
                && scenario != "cull"
                && !matches!(scenario, "kill" | "ps_wave64_kill")
                && (scenario != "mrt_extent" || y < 32)
                && (scenario != "scissor" || (x >= 24 && x < 40 && y >= 20 && y < 40));
            let expected = if scenario == "feedback" && x == 0 && y == 0 {
                0xff0000ff
            } else if scenario == "mask" {
                if inside { 0x112233ff } else { 0x11223344 }
            } else if !inside || matches!(scenario, "depth_only" | "attachmentless") {
                0
            } else if scenario == "blend" {
                0x60008040
            } else if matches!(scenario, "rgb10a2_target" | "tiled_rgb10a2") {
                0xc00003ff
            } else if scenario == "uint_target" {
                1.0f32.to_bits()
            } else if scenario == "position" {
                0xff00ff00 | (((x as f32 + 0.5) / 64. * 255.).round() as u32)
            } else if scenario == "bary" {
                let i = (x as f32 + 0.5 - 16.) / 32.;
                0xff000000
                    | ((i * 0.5 / (1. - i * 0.5) * 255.).round() as u32)
                    | ((i * 255.).round() as u32) << 8
            } else if matches!(scenario, "per_vertex" | "per_vertex_flat") {
                0xff00ff80
            } else if interpolation {
                let i = (x as f32 + 0.5 - 16.) / 32.;
                let j = (y as f32 + 0.5 - 16.) / 32.;
                let value = match scenario {
                    "flat" => 0.,
                    "linear" => i * 0.5 + j,
                    "perspective" | "mixed" | "mixed_same" => (i * 0.25 + j) / (1. - i * 0.5),
                    _ => unreachable!(),
                };
                0xff000000
                    | (value * 255.).round() as u32
                    | if matches!(scenario, "mixed" | "mixed_same") {
                        (((i * 0.5 + j) * 255.).round() as u32) << 8
                    } else {
                        0
                    }
            } else {
                0xff0000ff
            };
            let got = pixels[(layout.offset(0, 0, x as u32, y as u32) / 4) as usize];
            if let Some(bytes) = &presented {
                let offset = (y * 64 + x) * 4;
                let rgba = if inside { [255, 0, 0, 255] } else { [0; 4] };
                assert_eq!(bytes[offset..offset + 4], rgba, "presented pixel ({x},{y})");
            }
            if interpolation || matches!(scenario, "blend" | "bary" | "position") {
                for shift in [0, 8, 16, 24] {
                    assert!(
                        ((got >> shift & 255) as i32 - (expected >> shift & 255) as i32).abs() <= 1,
                        "{scenario} ({x},{y}): {got:#x} != {expected:#x}"
                    );
                }
            } else {
                assert_eq!(got, expected, "{scenario} pixel ({x},{y})");
            }
            if matches!(scenario, "depth" | "depth_only" | "mrtz") {
                let z = unsafe { *((depth as *const f32).add(y * 64 + x)) };
                assert_eq!(
                    z,
                    if inside {
                        if scenario == "mrtz" { 0.25 } else { 0.5 }
                    } else {
                        1.
                    },
                    "depth ({x},{y})"
                );
            }
            if scenario == "stencil_test" {
                let value = unsafe { *((depth as *const u8).add(y * 256 + x)) };
                assert_eq!(value, if inside { 7 } else { 0 }, "stencil ({x},{y})");
            }
            if scenario == "depth16" {
                let z = unsafe { *((depth as *const u16).add(y * 128 + x)) };
                assert_eq!(
                    z,
                    if inside { 32768 } else { u16::MAX },
                    "depth16 ({x},{y})"
                );
            }
            if scenario == "mrt8" {
                for i in 1..8 {
                    let got = unsafe { *((target + i * 16384) as *const u32).add(y * 64 + x) };
                    assert_eq!(got, expected, "MRT slot {i} ({x},{y})");
                }
            }
            if matches!(scenario, "mrt" | "mrt_extent" | "boundary") {
                let second = unsafe { *((target2 as *const u32).add(y * 64 + x)) };
                assert_eq!(second, if inside { 0xff00ff00 } else { 0 }, "MRT ({x},{y})");
            }
        }
    }
    backend.shut_down();
    drop(backend);
    drop(gpu);
    unsafe {
        libc::munmap(ptr, size);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn graphics_archive_work_list() {
    let dir = std::env::temp_dir().join(format!("prism5-raster-archive-{}", std::process::id()));
    draw_scenario("solid", Some((&dir, false)));
    draw_scenario("solid", Some((&dir, true)));
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "macos")]
#[test]
fn compute_archive_work_list() {
    let dir = std::env::temp_dir().join(format!("prism5-compute-archive-{}", std::process::id()));
    compute_conformance_cached(Some((&dir, false)));
    compute_conformance_cached(Some((&dir, true)));
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "macos")]
#[test]
fn cross_queue_label_promise_orders_consumer_after_producer() {
    #[repr(C, align(16384))]
    struct Mapping([std::sync::atomic::AtomicU32; 4096]);

    let mem = Box::new(Mapping(std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0))));
    let base = mem.0.as_ptr() as u64;
    let backend = MetalBackend::open(Arc::new(Host(base..base + 16384))).unwrap();
    backend.mapped(&MapEvent {
        range: GuestRange { start: base, size: 16384 }, generation: 1, seq: 1,
        kind: MappingKind::Flexible, protection: 3, memory_type: 0, physical: 0,
        section_offset: 0, backing: None, name: "promise labels",
    });
    let producer = backend.submit(QueueId(1), list(&[
        wait_eq(base, 1), label(base + 4, 17), wait_eq(base + 12, 1),
    ], &[]));
    let Op::Wait(wait) = wait_eq(base + 4, 17).op else { unreachable!() };
    let range = GuestRange { start: base + 4, size: 4 };
    let promise = backend.cross_queue_promise(QueueId(0), range, &wait).expect("known literal producer");
    assert_eq!(promise.ticket, producer);
    let consumer = backend.submit_after(QueueId(0), list(&[label(base + 8, 3)], &[]), vec![promise]);
    let held = backend.wait(consumer, Duration::from_millis(30));
    mem.0[0].store(1, Ordering::Release);
    let result = backend.wait(consumer, Duration::from_secs(5));
    let producer_still_waiting = backend.wait(producer, Duration::ZERO);
    mem.0[3].store(1, Ordering::Release);
    let finished = backend.wait(producer, Duration::from_secs(5));
    backend.shut_down();

    assert_eq!(producer_still_waiting, WaitResult::Timeout);
    assert_eq!(finished, WaitResult::Complete);
    assert_eq!(held, WaitResult::Timeout);
    assert_eq!(result, WaitResult::Complete);
    assert_eq!(mem.0[1].load(Ordering::Acquire), 17);
    assert_eq!(mem.0[2].load(Ordering::Acquire), 3);
}
