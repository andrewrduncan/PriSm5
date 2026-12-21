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
