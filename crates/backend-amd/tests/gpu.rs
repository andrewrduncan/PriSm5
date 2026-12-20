//! On-GPU checks of the native backend's core (DESIGN.md §7), on the EVO under
//! `flock /data/games/gpu.lock`. Ignored by default: build with `cargo test --no-run`, then run
//! the test binary on the host with `--ignored --test-threads 1`.
//!
//! No guest programs run here: CP packets (WRITE_DATA, WAIT_REG_MEM, RELEASE_MEM) read and write
//! guest memory at guest addresses, which exercises the shared VM, the VM manager's imports,
//! tombstones and REPLACE, submission, tickets and cross-queue syncobj waits.
#![cfg(target_os = "linux")]

use ash::vk;
use backend_amd::device::Device;
use backend_amd::pm4::Ib;
use backend_amd::queue::{completed, submitted, Engine, GpuBuf, Queue};
use backend_amd::sync::{QueueId, TicketSet};
use backend_amd::vm::kernel::SectionFiles;
use backend_amd::vm::table::Section;
use backend_amd::vm::VmManager;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::time::Duration;

/// RADV's instance and device, kept alive for the test (RADV owns the libdrm device we share).
struct Radv {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    minor: i64,
    name: String,
}

impl Drop for Radv {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn radv() -> Radv {
    let entry = unsafe { ash::Entry::load() }.expect("libvulkan");
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.expect("instance");
    let pds = unsafe { instance.enumerate_physical_devices() }.unwrap();
    for pd in pds {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.vendor_id != 0x1002 {
            continue;
        }
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        if drm.has_render == 0 {
            continue;
        }
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let device = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None) }.expect("device");
        let name = props.device_name_as_c_str().unwrap().to_string_lossy().into_owned();
        return Radv { _entry: entry, instance, device, minor: drm.render_minor, name };
    }
    panic!("no AMD Vulkan device with a render node");
}

/// One sealed memfd standing in for a platform section.
struct Memfd {
    fd: RawFd,
    size: u64,
    cpu: *mut u8,
}
unsafe impl Send for Memfd {}
unsafe impl Sync for Memfd {}

impl Memfd {
    fn new(size: u64) -> Memfd {
        unsafe {
            let fd = libc::memfd_create(c"native-test".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, size as i64), 0);
            assert_eq!(libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK), 0);
            let p = libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            assert_ne!(p, libc::MAP_FAILED);
            Memfd { fd, size, cpu: p as *mut u8 }
        }
    }
    fn u32_at(&self, off: u64) -> u32 {
        unsafe { std::ptr::read_volatile(self.cpu.add(off as usize) as *const u32) }
    }
    fn set_u32(&self, off: u64, v: u32) {
        unsafe { std::ptr::write_volatile(self.cpu.add(off as usize) as *mut u32, v) }
    }
}

impl SectionFiles for Memfd {
    fn fd(&self, sec: Section) -> Option<RawFd> {
        (sec == Section(0)).then_some(self.fd)
    }
    fn size(&self, _: Section) -> u64 {
        self.size
    }
}

const GUEST: (u64, u64) = (0x3_0000_0000, 0x800_0000_0000);
const MB: u64 = 1 << 20;

fn ib(dev: &Device) -> Ib {
    Ib::new(dev.info.gfx.is_some_and(|g| g.is_gfx12()))
}

#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn shared_vm_and_vm_manager() {
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    eprintln!("device: {} renderD{} gfx {:?} client {:?} compute rings {}", radv.name, radv.minor, dev.info.gfx, dev.info.client, dev.info.compute_rings);
    assert!(dev.info.gfx.is_some_and(|g| g.admitted()), "host gfx level not admitted");
    let mem = Arc::new(Memfd::new(64 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager");
    let mut qa = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).expect("queue a");
    // Queue b is on the gfx engine: amdgpu balances compute contexts over the HW compute queues,
    // so a second compute context can land behind queue a's gated poll (15:02Z: queue b's job
    // stalled there until the 2 s compute lockup reset).
    let mut qb = Queue::new(&dev, QueueId(1), Engine::Gfx).expect("queue b");
    // Gated work polls a word the CPU writes (WAIT_REG_MEM) on an uncached page the GPU never
    // writes. (14:54Z: a gate on a write-combined page the GPU had written kept a stale GL2 line,
    // the poll never saw the CPU's write, one compute ring reset.) GPU-written results go to
    // `notes`. Whatever happens, the gate is opened before the queues go.
    let notes = GpuBuf::new(&dev, 4096, false, false).unwrap();
    struct Gate {
        buf: GpuBuf,
        point: std::cell::Cell<u32>,
    }
    impl Gate {
        /// Makes `b` wait for the next opening.
        fn arm(&self, b: &mut Ib) {
            b.wait_mem(self.buf.va, self.point.get() + 1, !0, backend_amd::pm4::Cmp::GreaterEqual);
        }
        fn open(&self) {
            let p = self.point.get() + 1;
            self.buf.write(0, &p.to_le_bytes());
            self.point.set(p);
        }
    }
    impl Drop for Gate {
        fn drop(&mut self) {
            self.buf.write(0, &u32::MAX.to_le_bytes());
        }
    }
    let gate = Gate { buf: GpuBuf::with(&dev, 4096, false, false, true).unwrap(), point: std::cell::Cell::new(0) };
    let wait = Duration::from_secs(5);
    let no_fault = |what: &str| assert!(dev.new_fault().is_none(), "VM fault after {what}: {:?}", dev.new_fault());
    let sub = |qs: [&Queue; 2]| {
        let mut t = TicketSet::EMPTY;
        for q in qs {
            t = t.join(&submitted(std::slice::from_ref(q)));
        }
        t
    };
    let done = |qs: [&Queue; 2]| {
        let mut t = TicketSet::EMPTY;
        for q in qs {
            t = t.join(&completed(std::slice::from_ref(q)));
        }
        t
    };

    // 1. A guest mapping across two chunks (chunk 32 MiB by default: offset 30 MiB, 4 MiB).
    let va = 0x10_0000_0000u64;
    mem.set_u32(30 * MB, 0x5eed);
    assert_eq!(vm.mapped(va, 4 * MB, Some((Section(0), 30 * MB)), || sub([&qa, &qb])), 0);
    assert!(vm.gpu_live(va, 4 * MB));
    let mut b = ib(&dev);
    b.acquire_inv();
    b.copy_data(va, notes.va + 0x900, false); // reads the CPU's value at the guest VA
    b.write_data(va + 0x100, &[0xC0FFEE]);
    b.write_data(va + 3 * MB, &[0xBEEF]); // second chunk
    b.release(va + 0x200, Some(0x1234_5678_9abc), true, true);
    let t = vm.with_bo_list(|| {}, |l| qa.submit(&mut b, &[], l)).unwrap().expect("submit");
    assert!(qa.wait(t.seq, wait).unwrap(), "first submit did not complete");
    no_fault("first submit");
    assert_eq!(u32::from_le_bytes((notes.read_u64(0x900) as u32).to_le_bytes()), 0x5eed, "GPU read of the guest VA");
    assert_eq!(mem.u32_at(30 * MB + 0x100), 0xC0FFEE);
    assert_eq!(mem.u32_at(33 * MB), 0xBEEF);
    assert_eq!((mem.u32_at(30 * MB + 0x200), mem.u32_at(30 * MB + 0x204)), (0x5678_9abc, 0x1234));
    eprintln!("1. same-VA map across chunks: PASS");

    // 2. An alias: the same section bytes at a second guest VA.
    let alias = 0x20_0000_0000u64;
    assert_eq!(vm.mapped(alias, MB, Some((Section(0), 30 * MB)), || sub([&qa, &qb])), 0);
    let mut b = ib(&dev);
    b.write_data(alias + 0x300, &[0xA11A5]);
    b.release(notes.va + 0x800, Some(1), false, true);
    let t = vm.with_bo_list(|| {}, |l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    assert!(qa.wait(t.seq, wait).unwrap());
    no_fault("alias");
    assert_eq!(mem.u32_at(30 * MB + 0x300), 0xA11A5);
    eprintln!("2. alias: PASS");

    // 3. Unmapping while gated work is queued: the mapping stays until the ticket completes.
    let mut b = ib(&dev);
    gate.arm(&mut b);
    b.write_data(va + 0x400, &[0x7AB]);
    let t = vm.with_bo_list(|| {}, |l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    vm.unmapping(va, 4 * MB, || sub([&qa, &qb]));
    vm.retire(&done([&qa, &qb]));
    assert!(vm.pending().is_some(), "retired while the gated ticket is pending");
    gate.open();
    assert!(qa.wait(t.seq, wait).unwrap());
    no_fault("write into a tombstone");
    assert_eq!(mem.u32_at(30 * MB + 0x400), 0x7AB);
    vm.retire(&done([&qa, &qb]));
    assert!(vm.pending().is_none(), "tombstone not retired after its ticket");
    assert!(!vm.gpu_live(va, 4 * MB));
    eprintln!("3. tombstone kept until its ticket: PASS");

    // 4. Remap over a tombstone: REPLACE at once; later work sees the new backing.
    let va2 = 0x30_0000_0000u64;
    vm.mapped(va2, MB, Some((Section(0), 0)), || sub([&qa, &qb]));
    let mut b = ib(&dev);
    gate.arm(&mut b);
    b.write_data(va2 + 0x10, &[1]);
    let t_old = vm.with_bo_list(|| {}, |l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    vm.unmapping(va2, MB, || sub([&qa, &qb]));
    vm.mapped(va2, MB, Some((Section(0), 8 * MB)), || sub([&qa, &qb]));
    let mut b = ib(&dev);
    b.write_data(va2 + 0x20, &[2]);
    let t_new = vm.with_bo_list(|| {}, |l| qb.submit(&mut b, &[], l)).unwrap().unwrap();
    // The kernel applies the REPLACE once work already running on the VM finished, and later
    // submissions wait for that update (15:10Z: queue b held behind the gated job until the
    // lockup reset). So open the gate before waiting for queue b; va_ops_vs_inflight_work
    // measures which VA operations do this.
    std::thread::sleep(Duration::from_millis(50));
    let held = qb.completed() < t_new.seq;
    gate.open();
    assert!(qa.wait(t_old.seq, wait).unwrap());
    assert!(qb.wait(t_new.seq, wait).unwrap());
    assert_eq!(mem.u32_at(8 * MB + 0x20), 2, "new backing not seen after the remap");
    assert_eq!(mem.u32_at(0x20), 0);
    // Queued before the remap: which backing it wrote depends on when the kernel applied the update.
    let old_saw = match (mem.u32_at(0x10), mem.u32_at(8 * MB + 0x10)) {
        (1, 0) => "old",
        (0, 1) => "new",
        other => panic!("queued-before-remap write landed nowhere or twice: {other:?}"),
    };
    eprintln!("   remap: later job held behind the running one: {held}; the running job wrote the {old_saw} backing");
    vm.retire(&done([&qa, &qb]));
    assert!(vm.gpu_live(va2, MB), "retiring the old mapping removed the new one");
    no_fault("remap");
    eprintln!("4. remap REPLACE: PASS");

    // 5. Cross-queue: queue b waits in the kernel for queue a's gated ticket.
    let mut b = ib(&dev);
    gate.arm(&mut b);
    b.write_data(va2 + 0x30, &[0xA]);
    let ta = vm.with_bo_list(|| {}, |l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    let mut b = ib(&dev);
    b.write_data(va2 + 0x34, &[0xB]);
    let tb = vm.with_bo_list(|| {}, |l| qb.submit(&mut b, &[(qa.syncobj(), ta.seq)], l)).unwrap().unwrap();
    std::thread::sleep(Duration::from_millis(50));
    assert!(qb.completed() < tb.seq, "queue b ran before the ticket it waits for");
    assert_eq!(mem.u32_at(8 * MB + 0x34), 0);
    gate.open();
    assert!(qb.wait(tb.seq, wait).unwrap());
    assert!(qa.completed() >= ta.seq);
    assert_eq!((mem.u32_at(8 * MB + 0x30), mem.u32_at(8 * MB + 0x34)), (0xA, 0xB));
    no_fault("cross-queue wait");
    eprintln!("5. cross-queue syncobj wait: PASS");

    // 6. Everything unmapped and retired: no chunk left.
    vm.unmapping(GUEST.0, GUEST.1 - GUEST.0, || sub([&qa, &qb]));
    vm.retire(&done([&qa, &qb]));
    let mut s = String::new();
    vm.settle();
    vm.status(&mut s);
    eprintln!("{s}");
    assert!(s.starts_with("vm: 0 chunks"), "{s}");
    assert!(vm.pending().is_none());
    no_fault("teardown");
    drop(gate);
    drop((qa, qb, vm, notes));
    drop(dev);
    drop(radv);
}

/// A guest program through the whole native path: the ACO bridge lifts it for the host, the code
/// goes to an executable buffer, the dispatch writes guest memory at its guest address through
/// the VM manager. Needs DS_NATIVE_ACO (drivers/aco-bridge/build.sh).
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock, with DS_NATIVE_ACO"]
fn bridge_dispatch() {
    use backend_amd::pm4::Dispatch;
    use backend_amd::program::aco::Bridge;
    let bridge = Bridge::load(&std::env::var("DS_NATIVE_ACO").expect("DS_NATIVE_ACO")).expect("bridge");
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let gfx = dev.info.gfx.expect("gfx level");
    // Guest gfx10 wave64: s[0:1] = output pointer (user data), v0 = local id x. Each lane stores
    // its id + 0x100 * group at out[group * 64 + id].
    let rsrc2 = (2 << 1) | (1 << 7); // USER_SGPR 2, TGID_X_EN (s2 = group id), TIDIG_COMP_CNT 0
    let listing = "\
        s_lshl_b32 s3, s2, 8\n\
        v_add_nc_u32 v1, s3, v0\n\
        s_lshl_b32 s4, s2, 6\n\
        v_add_nc_u32 v2, s4, v0\n\
        v_lshlrev_b32 v2, 2, v2\n\
        global_store_dword v2, v1, s[0:1]\n\
        s_endpgm\n";
    let lifted = bridge.lift(gfx, listing, Some(rsrc2), 0).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("bridge {}: {} host dwords, {} VGPRs", bridge.build_id, lifted.code.len(), lifted.vgprs);
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    let bytes: Vec<u8> = lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.write(0, &bytes);

    let mem = Arc::new(Memfd::new(64 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager");
    let mut q = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).unwrap();
    let out = 0x10_0000_0000u64;
    vm.mapped(out, MB, Some((Section(0), 0)), || TicketSet::EMPTY);
    let groups = 4u32;
    let vgpr_granule = (lifted.vgprs.max(1) - 1) / 4; // RSRC1.VGPRS, wave64 granule (as E2 ran on gfx1151/gfx1201)
    let d = Dispatch {
        code_va: code.va,
        rsrc1: vgpr_granule | (0xC0 << 12) | (1 << 25), // FLOAT_MODE denormals on, MEM_ORDERED
        rsrc2,
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [groups, 1, 1],
        tmpring: 0,
        user: vec![out as u32, (out >> 32) as u32],
        initiator: 1,
    };
    let mut b = ib(&dev);
    b.acquire_inv();
    b.dispatch(&d);
    b.release(out + 0x8_0000, Some(1), false, true);
    let t = vm.with_bo_list(|| {}, |l| q.submit(&mut b, &[], l)).unwrap().expect("submit");
    assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "dispatch did not complete");
    assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
    assert_eq!(mem.u32_at(0x8_0000), 1, "end label missing");
    let mut wrong = 0;
    for g in 0..groups {
        for i in 0..64u32 {
            let at = ((g * 64 + i) * 4) as u64;
            if mem.u32_at(at) != g * 0x100 + i {
                wrong += 1;
            }
        }
    }
    assert_eq!(wrong, 0, "{wrong} of {} words wrong (first: {:#x})", groups * 64, mem.u32_at(0));
    eprintln!("bridge dispatch: {} words exact, no fault: PASS", groups * 64);
    drop((q, vm, code));
}

/// The submission layer: items cut at CPU-visible effects, the retire thread's sink calls in queue
/// order after guest memory holds each label (§10's label rule), a GPU-side LabelWait across
/// queues, and VM tombstones retired by the retire thread with no caller involvement.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn queues_sink_and_retire() {
    use backend_amd::pm4::Cmp;
    use backend_amd::submit::{CompletionSink, Entry, Item, Queues, When};
    use std::sync::Mutex;
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let mem = Arc::new(Memfd::new(64 * MB));
    let vm = Arc::new(VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager"));
    // The free-running queue 0 on gfx, the waiting queue 1 on compute: see the note on queue b in
    // shared_vm_and_vm_manager (a GPU poll can block another compute context's HW queue).
    let qs = Queues::new(&dev, vm.clone(), &[Engine::Gfx, Engine::Compute { ring: 0 }]).expect("queues");
    let va = 0x40_0000_0000u64;
    assert_eq!(vm.mapped(va, 8 * MB, Some((Section(0), 0)), || qs.submitted()), 0);

    // What the sink saw: (queue, item seq, the label word in guest memory at that moment).
    struct Seen {
        mem: Arc<Memfd>,
        log: Mutex<Vec<(u8, u64, u32)>>,
    }
    impl CompletionSink for Seen {
        fn reached(&self, q: QueueId, item_seq: u64) {
            let label = self.mem.u32_at(0x100 + 4 * item_seq);
            self.log.lock().unwrap().push((q.0, item_seq, label));
        }
    }
    let seen = Arc::new(Seen { mem: mem.clone(), log: Mutex::new(Vec::new()) });
    qs.set_sink(seen.clone());

    // The guest reader for CPU-resolved waits: the test's section at `va`.
    let m2 = mem.clone();
    qs.set_guest_reader(Arc::new(move |a: u64| (a >= va && a + 4 <= va + 8 * MB).then(|| m2.u32_at(a - va))));

    // Queue 1 waits, with no known writer, for a word queue 0 writes last: resolved on the CPU
    // (the submitting thread blocks), then writes its own label.
    let qs = Arc::new(qs);
    let (tx, rx) = std::sync::mpsc::channel();
    let qs1 = qs.clone();
    let waiter = std::thread::spawn(move || {
        let wait = vec![
            Entry { item_seq: 1, item: Item::LabelWait { va: va + 0x80, reference: 0xF00D, mask: !0, cmp: Cmp::Equal, writer: None } },
            Entry { item_seq: 9, item: Item::LabelWrite { va: va + 0x100 + 36, value: 0xB2, wide: false, when: When::EndOfPipe, cpu_visible: true } },
        ];
        tx.send(qs1.submit(QueueId(1), &wait).expect("submit q1")).unwrap();
    });
    let mut list = Vec::new();
    for s in 1..=6u64 {
        list.push(Entry { item_seq: 10 + s, item: Item::WriteData { va: va + 0x1000 + 4 * s, data: vec![s as u32] } });
        list.push(Entry { item_seq: s, item: Item::LabelWrite { va: va + 0x100 + 4 * s, value: 0xA0 + s, wide: false, when: When::EndOfPipe, cpu_visible: s % 2 == 0 } });
        if s == 3 {
            list.push(Entry { item_seq: 20, item: Item::Barrier });
        }
    }
    list.push(Entry { item_seq: 7, item: Item::Notify });
    let t0 = qs.submit(QueueId(0), &list).expect("submit q0");
    assert!(qs.wait(t0, Duration::from_secs(5)).unwrap(), "q0 list");
    std::thread::sleep(Duration::from_millis(20));
    assert!(rx.try_recv().is_err(), "q1 submitted past its LabelWait");
    let t0b = qs.submit(QueueId(0), &[Entry { item_seq: 8, item: Item::WriteData { va: va + 0x80, data: vec![0xF00D] } }]).unwrap();
    let t1 = rx.recv_timeout(Duration::from_secs(5)).expect("q1 released by the label");
    waiter.join().unwrap();
    assert!(qs.wait(t0b, Duration::from_secs(5)).unwrap() && qs.wait(t1, Duration::from_secs(5)).unwrap(), "q1 after the label");
    // A hinted cross-queue wait: a kernel syncobj edge on queue 0's ticket, then the value check.
    let tw = qs.submit(QueueId(0), &[Entry { item_seq: 40, item: Item::WriteData { va: va + 0x84, data: vec![0xBEEF] } }]).unwrap();
    let th = qs
        .submit(QueueId(1), &[
            Entry { item_seq: 41, item: Item::LabelWait { va: va + 0x84, reference: 0xBEEF, mask: !0, cmp: Cmp::Equal, writer: Some(tw) } },
            Entry { item_seq: 42, item: Item::WriteData { va: va + 0x88, data: vec![0xCAFE] } },
        ])
        .unwrap();
    assert!(qs.wait(th, Duration::from_secs(5)).unwrap());
    assert_eq!(mem.u32_at(0x88), 0xCAFE, "hinted wait");
    for s in 1..=6u64 {
        assert_eq!(mem.u32_at(0x1000 + 4 * s), s as u32);
        assert_eq!(mem.u32_at(0x100 + 4 * s), 0xA0 + s as u32);
    }
    // The retire thread delivers shortly after the points signal.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while seen.log.lock().unwrap().len() < 5 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let log = seen.log.lock().unwrap().clone();
    eprintln!("sink: {log:x?}");
    let q0: Vec<(u64, u32)> = log.iter().filter(|e| e.0 == 0).map(|e| (e.1, e.2)).collect();
    assert_eq!(q0, vec![(2, 0xA2), (4, 0xA4), (6, 0xA6), (7, mem.u32_at(0x100 + 28))], "queue 0 effects, in order, labels in memory");
    let q1: Vec<(u64, u32)> = log.iter().filter(|e| e.0 == 1).map(|e| (e.1, e.2)).collect();
    assert_eq!(q1, vec![(9, 0xB2)], "queue 1 effect after its label");
    eprintln!("1. items, effects, cross-queue LabelWait: PASS ({})", { let mut s = String::new(); qs.status(&mut s); s });

    // Unmap: the tombstone is retired by the retire thread once later work completes.
    vm.unmapping(va, 8 * MB, || qs.submitted());
    let t = qs.submit(QueueId(0), &[Entry { item_seq: 30, item: Item::Notify }]).unwrap();
    assert!(qs.wait(t, Duration::from_secs(5)).unwrap());
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while vm.pending().is_some() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(vm.pending().is_none(), "retire thread retired the tombstone");
    assert!(qs.device_lost().is_none());
    eprintln!("2. retire thread retires VM tombstones: PASS");
    drop(qs);
}

#[test]
fn wait_compare() {
    use backend_amd::pm4::Cmp;
    use backend_amd::submit::holds;
    assert!(holds(0x1F, 0xF, 0xF, Cmp::Equal));
    assert!(!holds(3, 4, !0, Cmp::GreaterEqual) && holds(4, 4, !0, Cmp::GreaterEqual));
    assert!(holds(0, 1, !0, Cmp::Less) && holds(5, 0, 0, Cmp::Equal) && holds(1, 0, !0, Cmp::NotEqual));
}

/// A WAIT_REG_MEM gate on an uncached page the CPU writes and the GPU only reads.
struct UcGate {
    buf: GpuBuf,
    point: std::cell::Cell<u32>,
}
impl UcGate {
    fn arm(&self, b: &mut Ib) {
        b.wait_mem(self.buf.va, self.point.get() + 1, !0, backend_amd::pm4::Cmp::GreaterEqual);
    }
    fn open(&self) {
        let p = self.point.get() + 1;
        self.buf.write(0, &p.to_le_bytes());
        self.point.set(p);
    }
}
impl Drop for UcGate {
    fn drop(&mut self) {
        self.buf.write(0, &u32::MAX.to_le_bytes());
    }
}

/// Which VA operations make later, independent submissions wait for work already running on the
/// VM. One compute job is held on a gate (opened after 200 ms, far inside the 2 s lockup); a VA
/// operation runs; then an independent gfx job is submitted with the VM's BO list. Reports, per
/// operation, whether that job was held until the gated one finished.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn va_ops_vs_inflight_work() {
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let mem = Arc::new(Memfd::new(256 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager");
    let mut qa = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).unwrap();
    let mut qb = Queue::new(&dev, QueueId(1), Engine::Gfx).unwrap();
    let notes = GpuBuf::new(&dev, 4096, false, false).unwrap();
    let gate = UcGate { buf: GpuBuf::with(&dev, 4096, false, false, true).unwrap(), point: std::cell::Cell::new(0) };
    let base = 0x50_0000_0000u64;
    // The gated job's own range (chunk 0).
    assert_eq!(vm.mapped(base, MB, Some((Section(0), 0)), || TicketSet::EMPTY), 0);
    let all = |qa: &Queue, qb: &Queue| {
        let mut t = submitted(std::slice::from_ref(qa));
        t = t.join(&submitted(std::slice::from_ref(qb)));
        t
    };
    let case = |name: &str, qa: &mut Queue, qb: &mut Queue, op: &mut dyn FnMut(&TicketSet)| {
        let mut b = ib(&dev);
        gate.arm(&mut b);
        b.write_data(base + 0x40, &[gate.point.get() + 1]);
        let ta = vm.with_bo_list(|| {}, |l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
        std::thread::sleep(Duration::from_millis(5));
        let t0 = std::time::Instant::now();
        op(&all(qa, qb));
        let op_us = t0.elapsed().as_micros();
        let mut b = ib(&dev);
        b.write_data(notes.va, &[ta.seq as u32]);
        let tb = vm.with_bo_list(|| {}, |l| qb.submit(&mut b, &[], l)).unwrap().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let held = qb.completed() < tb.seq;
        gate.open();
        assert!(qa.wait(ta.seq, Duration::from_secs(5)).unwrap(), "{name}: gated job");
        assert!(qb.wait(tb.seq, Duration::from_secs(5)).unwrap(), "{name}: independent job");
        assert!(dev.new_fault().is_none(), "{name}: VM fault");
        eprintln!("{name:44} op {op_us:>6} us; independent gfx job {}", if held { "HELD until the gated job finished" } else { "ran at once" });
        held
    };
    let control = case("control (no VA operation)", &mut qa, &mut qb, &mut |_| {});
    // Ranges prepared outside the timed window.
    let unrelated = base + 0x1_0000_0000;
    assert_eq!(vm.mapped(unrelated, MB, Some((Section(0), 64 * MB)), || TicketSet::EMPTY), 0);
    vm.unmapping(unrelated, MB, || TicketSet::EMPTY);
    let clear = case("CLEAR of an unrelated idle tombstone", &mut qa, &mut qb, &mut |_| {
        vm.retire(&TicketSet::from_seqs([u64::MAX; 16]));
    });
    let map_new = case("MAP of an unrelated range, existing chunk", &mut qa, &mut qb, &mut |_| {
        assert_eq!(vm.mapped(unrelated + 0x1000_0000, MB, Some((Section(0), 2 * MB)), || TicketSet::EMPTY), 0);
    });
    let map_import = case("MAP of an unrelated range, new chunk import", &mut qa, &mut qb, &mut |_| {
        assert_eq!(vm.mapped(unrelated + 0x2000_0000, MB, Some((Section(0), 128 * MB)), || TicketSet::EMPTY), 0);
    });
    let replace = case("REPLACE of the gated job's own range", &mut qa, &mut qb, &mut |now| {
        vm.unmapping(base, MB, || *now);
        assert_eq!(vm.mapped(base, MB, Some((Section(0), 8 * MB)), || *now), 0);
    });
    let buf = case("new ALWAYS_VALID buffer (alloc + MAP)", &mut qa, &mut qb, &mut |_| {
        std::mem::forget(GpuBuf::new(&dev, 1 << 20, false, false).unwrap());
    });
    eprintln!("summary: control {control} clear {clear} map {map_new} map+import {map_import} replace {replace} buffer {buf}");
    assert!(!control, "the control job was held: the probe itself is broken");
    vm.unmapping(GUEST.0, GUEST.1 - GUEST.0, || all(&qa, &qb));
    assert!(qa.wait(qa.submitted(), Duration::from_secs(5)).unwrap());
    vm.retire(&all(&qa, &qb));
    drop((qa, qb, notes));
}

/// G1 (DESIGN.md §9.1): native draws on our own GFX queue. RADV's gfx1151 programs for a fullscreen
/// triangle (NGG passthrough from gl_VertexIndex; a constant-colour or an interpolated-colour PS) and its
/// register state for the draw (native-engine-session/g1: tri.c under RADV_DEBUG=dumpibs, genmain.py),
/// placed and pointed at our own buffers. The 64x64 linear R8G8B8A8 target must equal RADV's output byte
/// for byte (G1_REF: RADV's tri output; without it the const test checks every pixel is 0x336699cc).
#[derive(Clone, Copy)]
struct TriAddrs {
    es_lo: u32,
    ps_lo: u32,
    ps_hi: u32,
    cb_lo: u32,
    cb_hi: u32,
}

/// Runs one triangle; returns the target's bytes.
fn run_triangle(ngg: &[u32], ps: &[u32], state: fn(&mut Ib, &TriAddrs)) -> Vec<u8> {
    use backend_amd::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES};
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    let w = |off: u64, ws: &[u32]| code.write(off, &ws.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    w(0, ngg);
    w(0x400, ps);
    // Instruction prefetch past s_endpgm: s_code_end padding, like ACO's tail.
    w(0x400 + ps.len() as u64 * 4, &[0xbf9f0000; 64]);
    let ring = GpuBuf::new(&dev, ATTR_RING_BYTES.next_multiple_of(2 << 20), false, false).unwrap();
    // The ring-offsets table NGG programs read through s[0:1] (SPI_SHADER_PGM_LO/HI_GS on gfx11):
    // RADV's layout, the attribute ring descriptor at 0xa0 (RING_PS_ATTR).
    let table = code.va + 0x8000;
    let desc = attr_ring_descriptor(ring.va, ATTR_RING_BYTES as u32);
    w(0x8000 + 0xa0, &desc);
    let rt = GpuBuf::new(&dev, 64 << 10, false, false).unwrap();
    rt.write(0, &[0u8; 64 * 64 * 4]);
    let (es_va, ps_va, cb) = (code.va, code.va + 0x400, rt.va);
    assert_eq!(es_va >> 40, ps_va >> 40);
    let a = TriAddrs {
        es_lo: (es_va >> 8) as u32,
        ps_lo: (ps_va >> 8) as u32,
        ps_hi: (ps_va >> 40) as u32 & 0xff,
        cb_lo: (cb >> 8) as u32,
        cb_hi: (cb >> 40) as u32 & 0xff,
    };
    let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).expect("gfx queue");
    let mut ib = ib(&dev);
    preamble_gfx11(&mut ib, code.va, ring.va);
    ib.sh_gfx(0xB220, &[table as u32, (table >> 32) as u32]); // SPI_SHADER_PGM_LO/HI_GS: ring-offsets table
    state(&mut ib, &a);
    let label = rt.va + 0x8000;
    ib.release(label, Some(1), false, true);
    let t = q.submit(&mut ib, &[], 0).expect("submit");
    assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "draw did not complete");
    assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
    assert_eq!(rt.read_u64(0x8000) as u32, 1, "end label missing");
    let got = unsafe { std::slice::from_raw_parts(rt.cpu, 64 * 64 * 4) }.to_vec();
    drop((q, code, ring, rt));
    got
}

fn check_triangle(name: &str, got: &[u8], default: Option<Vec<u8>>) {
    let want = match std::env::var("G1_REF") {
        Ok(p) => std::fs::read(p).expect("G1_REF"),
        Err(_) => default.expect("G1_REF (RADV's tri output) needed for this test"),
    };
    let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    eprintln!("gfx triangle {name}: pixel(0,0) {:02x?} pixel(63,63) {:02x?}, {diff} bytes differ from RADV", &got[..4], &got[got.len() - 4..]);
    assert_eq!(diff, 0, "native triangle differs from RADV's");
    eprintln!("gfx triangle ({name}) byte-exact vs RADV: PASS");
}

#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_triangle_const() {
    // RADV ISA (g1/const.txt disasm).
    const NGG: [u32; 37] = [
        0xbfb50003, 0x99000380, 0xbf870009, 0x947e00c1, 0xbfa50015, 0x4a0a0a08, 0x7e040280, 0x7e0602f2, 0xbf870123,
        0x30020a81, 0x360a0a82, 0x36020282, 0xd5850005, 0x0a010105, 0xbf870122, 0xd5850001, 0x0a010101, 0x060a0af3,
        0x060202f3, 0xf80008cf, 0x03020501, 0xbfb50000, 0xbd7c0000, 0xbf800000, 0xbf800000, 0xbfb50002, 0x84038803,
        0xbf89fff0, 0xbf870009, 0x947e03c1, 0xbfa50005, 0xf8000941, 0x80808000, 0xbfb50000, 0xbf800000, 0xbf800000,
        0xbfb00000,
    ];
    const PS: [u32; 11] =
        [0xbfb50002, 0x7e0002ff, 0x36663266, 0x7e0202ff, 0x3a6638cc, 0xf8000803, 0x80800100, 0xbfb50000, 0xbf800000, 0xbf800000, 0xbfb00000];
    let got = run_triangle(&NGG, &PS, tri_state_const);
    check_triangle("const colour", &got, Some([0x33u8, 0x66, 0x99, 0xcc].repeat(64 * 64)));
}

/// Interpolated colour: the NGG program writes the attribute through the gfx11 attribute ring
/// (buffer_store via the ring-offsets table), the PS reads it with lds_param_load + v_interp.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_triangle_interp() {
    // RADV ISA (g1/interp.txt disasm).
    const NGG: [u32; 67] = [
        0xbfb50003, 0x99020380, 0xbf870499, 0x947e02c1, 0xbe86017e, 0x4a0a0a08, 0xbf870121, 0x36020a82, 0x300a0a81,
        0x7e020b01, 0x360a0a82, 0xbf8700b2, 0x101202f0, 0xd6130001, 0x03ce02f4, 0x7e0a0b05, 0xd6130002, 0x03ce0af4,
        0x10100af0, 0x84028803, 0xbf870009, 0x947e02c1, 0xbfa50007, 0xf8000941, 0x80808000, 0xbfb50000, 0xbd7c0000,
        0xbf800000, 0xbf800000, 0xbfb50002, 0xbe81108e, 0xf4080200, 0xf80000a0, 0x80008703, 0xbf870499, 0x8b00c800,
        0x99000080, 0xbf89fff0, 0xbf870009, 0x947e00c1, 0xbfa5000f, 0x9303ff03, 0x00040018, 0xbf8700c9, 0x84038603,
        0x8b05ff05, 0x00007fff, 0xd71f0000, 0x020006c1, 0x84058905, 0xd7200000, 0x020200c1, 0xbf89fc07, 0xbe891294,
        0xe0740000, 0x05820800, 0xbefe0106, 0xbfa50008, 0x7e000280, 0x7e0602f2, 0xbc7c0000, 0xf80008cf, 0x03000102,
        0xbfb50000, 0xbf800000, 0xbf800000, 0xbfb00000,
    ];
    const PS: [u32; 24] = [
        0xbfb50002, 0xbefe1d7e, 0xbefd0002, 0xce0f0102, 0xce0f0003, 0x7e0802ff, 0x3c003400, 0xcd000105, 0x040a0102,
        0xcd000000, 0x040e0103, 0xbf870002, 0xcc220006, 0x041602fa, 0xff04aa02, 0xcc210006, 0x040202fa, 0xff04aa03,
        0xf8000803, 0x80800406, 0xbfb50000, 0xbf800000, 0xbf800000, 0xbfb00000,
    ];
    let got = run_triangle(&NGG, &PS, tri_state_interp);
    check_triangle("interpolated colour", &got, None);
}

/// RADV's draw registers for the const-colour triangle (g1/genmain.py const.ib.txt.regs.json).
fn tri_state_const(ib: &mut Ib, a: &TriAddrs) {
    use backend_amd::pm4::pkt3;
    let TriAddrs { es_lo, ps_lo, ps_hi, cb_lo, cb_hi } = *a;
    ib.ctx(0x28204, &[0x00000000, 0x00400040]); // PA_SC_WINDOW_SCISSOR_TL PA_SC_WINDOW_SCISSOR_BR
    ib.ctx(0x28034, &[0x00400040]); // PA_SC_SCREEN_SCISSOR_BR
    ib.ctx(0x28c6c, &[0x00000000, 0x0002800a, 0x00000000, 0x00000448]); // CB_COLOR0_VIEW..
    ib.ctx(0x28c60, &[cb_lo]); // CB_COLOR0_BASE
    ib.ctx(0x28e40, &[cb_hi]); // CB_COLOR0_BASE_EXT
    ib.ctx(0x28c94, &[0x00000000]); // CB_COLOR0_DCC_BASE
    ib.ctx(0x28ea0, &[0x00000000]); // CB_COLOR0_DCC_BASE_EXT
    ib.ctx(0x28ec0, &[0x000fc03f]); // CB_COLOR0_ATTRIB2
    ib.ctx(0x28ee0, &[0x01000000]); // CB_COLOR0_ATTRIB3
    ib.ctx(0x28cac, &[0x00000000]); // CB_COLOR1_INFO
    ib.ctx(0x28ce8, &[0x00000000]); // CB_COLOR2_INFO
    ib.ctx(0x28d24, &[0x00000000]); // CB_COLOR3_INFO
    ib.ctx(0x28d60, &[0x00000000]); // CB_COLOR4_INFO
    ib.ctx(0x28d9c, &[0x00000000]); // CB_COLOR5_INFO
    ib.ctx(0x28dd8, &[0x00000000]); // CB_COLOR6_INFO
    ib.ctx(0x28e14, &[0x00000000]); // CB_COLOR7_INFO
    ib.ctx(0x28044, &[0x00000000]); // DB_STENCIL_INFO
    ib.ctx(0x28000, &[0x00000000]); // DB_RENDER_CONTROL
    ib.ctx(0x28010, &[0x08000000]); // DB_RENDER_OVERRIDE2
    ib.ctx(0x28754, &[0x00000005, 0x00000006, 0x00000000]); // SX_PS_DOWNCONVERT SX_BLEND_OPT_EPSILON SX_BLEND_OPT_CONTROL
    ib.ctx(0x28004, &[0x00000000]); // DB_COUNT_CONTROL
    ib.ctx(0x28c44, &[0x19fc0130]); // PA_SC_BINNER_CNTL_0
    ib.sh_gfx(0x0b320, &[es_lo]); // SPI_SHADER_PGM_LO_ES
    ib.sh_gfx(0x0b228, &[0x022c0002, 0x00000004]); // SPI_SHADER_PGM_RSRC1_GS SPI_SHADER_PGM_RSRC2_GS
    ib.sh_gfx(0x0b204, &[0x01bf0001]); // SPI_SHADER_PGM_RSRC4_GS
    ib.ctx(0x2881c, &[0x00000000]); // PA_CL_VS_OUT_CNTL
    ib.ctx(0x28b90, &[0x00000004]); // VGT_GS_INSTANCE_CNT
    ib.ctx(0x28a84, &[0x00000000]); // VGT_PRIMITIVEID_EN
    ib.ctx(0x28708, &[0x00000001, 0x00000004]); // SPI_SHADER_IDX_FORMAT SPI_SHADER_POS_FORMAT
    ib.ctx(0x286c4, &[0x00000080]); // SPI_VS_OUT_CONFIG
    ib.ctx(0x287fc, &[0x00000080]); // GE_MAX_OUTPUT_PER_SUBGROUP
    ib.ctx(0x28b4c, &[0x00000001]); // GE_NGG_SUBGRP_CNTL
    ib.uconfig(0x3096c, &[0x1f810080]); // GE_CNTL
    ib.sh_gfx(0x0b21c, &[0x003ffffd]); // SPI_SHADER_PGM_RSRC3_GS
    ib.uconfig(0x30980, &[0x000001ff]); // GE_PC_ALLOC
    ib.sh_gfx(0x0b234, &[0x00000000]); // SPI_SHADER_USER_DATA_GS_1
    ib.sh_gfx(0x0b020, &[ps_lo, ps_hi, 0x022c0002, 0x00000004]); // SPI_SHADER_PGM_LO_PS..
    ib.sh_gfx(0x0b004, &[0x00020000]); // SPI_SHADER_PGM_RSRC4_PS
    ib.ctx(0x286d0, &[0x00000080]); // SPI_PS_INPUT_ADDR
    ib.ctx(0x286d8, &[0x00000000]); // SPI_PS_IN_CONTROL
    ib.ctx(0x28b54, &[0x06012010]); // VGT_SHADER_STAGES_EN
    ib.ctx(0x28a98, &[0x00000040]); // VGT_DRAW_PAYLOAD_CNTL
    ib.ctx(0x2823c, &[0x0000000f]); // CB_SHADER_MASK
    ib.ctx(0x28710, &[0x00000000, 0x00000004]); // SPI_SHADER_Z_FORMAT SPI_SHADER_COL_FORMAT
    ib.ctx(0x28be8, &[0x44800000, 0x3f800000, 0x44800000, 0x3f800000]); // PA_CL_GB_VERT_CLIP_ADJ..
    ib.ctx(0x28234, &[0x00020002]); // PA_SU_HARDWARE_SCREEN_OFFSET
    ib.ctx(0x2880c, &[0x00000010]); // DB_SHADER_CONTROL
    ib.ctx(0x2820c, &[0x0000ffff]); // PA_SC_CLIPRECT_RULE
    ib.ctx(0x2843c, &[0x42000000, 0x42000000, 0x42000000, 0x42000000, 0x3f800000, 0x00000000]); // PA_CL_VPORT_XSCALE..
    ib.ctx(0x282d0, &[0x00000000, 0x3f800000]); // PA_SC_VPORT_ZMIN_0 PA_SC_VPORT_ZMAX_0
    ib.ctx(0x2800c, &[0x00000000]); // DB_RENDER_OVERRIDE
    ib.ctx(0x28250, &[0x80000000, 0x00400040]); // PA_SC_VPORT_SCISSOR_0_TL PA_SC_VPORT_SCISSOR_0_BR
    ib.uconfig_index(0x30908, 1, 0x00000004); // VGT_PRIMITIVE_TYPE
    ib.uconfig(0x30998, &[0x00000002]); // VGT_GS_OUT_PRIM_TYPE
    ib.ctx(0x28a08, &[0x00000008]); // PA_SU_LINE_CNTL
    ib.ctx(0x28a0c, &[0x40ff0000]); // PA_SC_LINE_STIPPLE
    ib.ctx(0x28bdc, &[0x00000000]); // PA_SC_LINE_CNTL
    ib.ctx(0x28810, &[0x01080000]); // PA_CL_CLIP_CNTL
    ib.ctx(0x28814, &[0x00000240]); // PA_SU_SC_MODE_CNTL
    ib.ctx(0x28b7c, &[0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // PA_SU_POLY_OFFSET_CLAMP..
    ib.ctx(0x28b78, &[0x00000000]); // PA_SU_POLY_OFFSET_DB_FMT_CNTL
    ib.ctx(0x28800, &[0x00700770]); // DB_DEPTH_CONTROL
    ib.ctx(0x28780, &[0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // CB_BLEND0_CONTROL..
    ib.ctx(0x28760, &[0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600]); // SX_MRT0_BLEND_OPT..
    ib.ctx(0x28238, &[0x0000000f]); // CB_TARGET_MASK
    ib.ctx(0x28808, &[0x00cc0010]); // CB_COLOR_CONTROL
    ib.ctx(0x28c38, &[0xffffffff, 0xffffffff]); // PA_SC_AA_MASK_X0Y0_X1Y0 PA_SC_AA_MASK_X0Y1_X1Y1
    ib.ctx(0x28be0, &[0x00000000]); // PA_SC_AA_CONFIG
    ib.ctx(0x28a48, &[0x00000022]); // PA_SC_MODE_CNTL_0
    ib.ctx(0x28b70, &[0x00018700]); // DB_ALPHA_TO_MASK
    ib.ctx(0x28804, &[0x00130000]); // DB_EQAA
    ib.ctx(0x28c4c, &[0x00100000]); // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL
    ib.ctx(0x28040, &[0x00000000]); // DB_Z_INFO
    ib.uconfig(0x3098c, &[0x00000000]); // GE_VRS_RATE
    ib.ctx(0x28848, &[0x00000000]); // PA_CL_VRS_CNTL
    ib.ctx(0x28bf8, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0
    ib.ctx(0x28c08, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0
    ib.ctx(0x28c18, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0
    ib.ctx(0x28c28, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0
    ib.ctx(0x2882c, &[0xc0000000]); // PA_SU_PRIM_FILTER_CNTL
    ib.ctx(0x28bd4, &[0x00000000, 0x00000000]); // PA_SC_CENTROID_PRIORITY_0 PA_SC_CENTROID_PRIORITY_1
    ib.ctx(0x286e0, &[0x00000000]); // SPI_BARYC_CNTL
    ib.ctx(0x28a4c, &[0x760201bc]); // PA_SC_MODE_CNTL_1
    ib.ctx(0x283d0, &[0x00000051]); // PA_SC_VRS_OVERRIDE_CNTL
    ib.ctx(0x286cc, &[0x00000080]); // SPI_PS_INPUT_ENA
    ib.sh_gfx(0x0b230, &[0x00000000]); // SPI_SHADER_USER_DATA_GS_0
    ib.draw_auto(3, 1);
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x0000002e]); // EVENT_WRITE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x8040052d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022000, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00010000]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x42, 0), 0x00000000]); // PFP_SYNC_ME
}

/// RADV's draw registers for the interpolated-colour triangle (g1/genmain.py interp.ib.txt.regs.json).
fn tri_state_interp(ib: &mut Ib, a: &TriAddrs) {
    use backend_amd::pm4::pkt3;
    let TriAddrs { es_lo, ps_lo, ps_hi, cb_lo, cb_hi } = *a;
    ib.ctx(0x28204, &[0x00000000, 0x00400040]); // PA_SC_WINDOW_SCISSOR_TL PA_SC_WINDOW_SCISSOR_BR
    ib.ctx(0x28034, &[0x00400040]); // PA_SC_SCREEN_SCISSOR_BR
    ib.ctx(0x28c6c, &[0x00000000, 0x0002800a, 0x00000000, 0x00000448]); // CB_COLOR0_VIEW..
    ib.ctx(0x28c60, &[cb_lo]); // CB_COLOR0_BASE
    ib.ctx(0x28e40, &[cb_hi]); // CB_COLOR0_BASE_EXT
    ib.ctx(0x28c94, &[0x00000000]); // CB_COLOR0_DCC_BASE
    ib.ctx(0x28ea0, &[0x00000000]); // CB_COLOR0_DCC_BASE_EXT
    ib.ctx(0x28ec0, &[0x000fc03f]); // CB_COLOR0_ATTRIB2
    ib.ctx(0x28ee0, &[0x01000000]); // CB_COLOR0_ATTRIB3
    ib.ctx(0x28cac, &[0x00000000]); // CB_COLOR1_INFO
    ib.ctx(0x28ce8, &[0x00000000]); // CB_COLOR2_INFO
    ib.ctx(0x28d24, &[0x00000000]); // CB_COLOR3_INFO
    ib.ctx(0x28d60, &[0x00000000]); // CB_COLOR4_INFO
    ib.ctx(0x28d9c, &[0x00000000]); // CB_COLOR5_INFO
    ib.ctx(0x28dd8, &[0x00000000]); // CB_COLOR6_INFO
    ib.ctx(0x28e14, &[0x00000000]); // CB_COLOR7_INFO
    ib.ctx(0x28044, &[0x00000000]); // DB_STENCIL_INFO
    ib.ctx(0x28000, &[0x00000000]); // DB_RENDER_CONTROL
    ib.ctx(0x28010, &[0x08000000]); // DB_RENDER_OVERRIDE2
    ib.ctx(0x28754, &[0x00000005, 0x00000006, 0x00000000]); // SX_PS_DOWNCONVERT SX_BLEND_OPT_EPSILON SX_BLEND_OPT_CONTROL
    ib.ctx(0x28004, &[0x00000000]); // DB_COUNT_CONTROL
    ib.ctx(0x28c44, &[0x19fc0130]); // PA_SC_BINNER_CNTL_0
    ib.sh_gfx(0x0b320, &[es_lo]); // SPI_SHADER_PGM_LO_ES
    ib.sh_gfx(0x0b228, &[0x022c0002, 0x00000004]); // SPI_SHADER_PGM_RSRC1_GS SPI_SHADER_PGM_RSRC2_GS
    ib.sh_gfx(0x0b204, &[0x023f0001]); // SPI_SHADER_PGM_RSRC4_GS
    ib.ctx(0x2881c, &[0x00000000]); // PA_CL_VS_OUT_CNTL
    ib.ctx(0x28b90, &[0x00000004]); // VGT_GS_INSTANCE_CNT
    ib.ctx(0x28a84, &[0x00000000]); // VGT_PRIMITIVEID_EN
    ib.ctx(0x28708, &[0x00000001, 0x00000004]); // SPI_SHADER_IDX_FORMAT SPI_SHADER_POS_FORMAT
    ib.ctx(0x286c4, &[0x00000000]); // SPI_VS_OUT_CONFIG
    ib.ctx(0x287fc, &[0x00000080]); // GE_MAX_OUTPUT_PER_SUBGROUP
    ib.ctx(0x28b4c, &[0x00000001]); // GE_NGG_SUBGRP_CNTL
    ib.uconfig(0x3096c, &[0x1f810080]); // GE_CNTL
    ib.sh_gfx(0x0b21c, &[0x003ffffd]); // SPI_SHADER_PGM_RSRC3_GS
    ib.uconfig(0x30980, &[0x000001ff]); // GE_PC_ALLOC
    ib.sh_gfx(0x0b234, &[0x00000000]); // SPI_SHADER_USER_DATA_GS_1
    ib.sh_gfx(0x0b020, &[ps_lo, ps_hi, 0x022cc002, 0x00000004]); // SPI_SHADER_PGM_LO_PS..
    ib.sh_gfx(0x0b004, &[0x00030000]); // SPI_SHADER_PGM_RSRC4_PS
    ib.ctx(0x286d0, &[0x00000002]); // SPI_PS_INPUT_ADDR
    ib.ctx(0x286d8, &[0x00000001]); // SPI_PS_IN_CONTROL
    ib.ctx(0x28644, &[0x00000000]); // SPI_PS_INPUT_CNTL_0
    ib.ctx(0x28b54, &[0x06012010]); // VGT_SHADER_STAGES_EN
    ib.ctx(0x28a98, &[0x00000040]); // VGT_DRAW_PAYLOAD_CNTL
    ib.ctx(0x2823c, &[0x0000000f]); // CB_SHADER_MASK
    ib.ctx(0x28710, &[0x00000000, 0x00000004]); // SPI_SHADER_Z_FORMAT SPI_SHADER_COL_FORMAT
    ib.ctx(0x28be8, &[0x44800000, 0x3f800000, 0x44800000, 0x3f800000]); // PA_CL_GB_VERT_CLIP_ADJ..
    ib.ctx(0x28234, &[0x00020002]); // PA_SU_HARDWARE_SCREEN_OFFSET
    ib.ctx(0x2880c, &[0x00000010]); // DB_SHADER_CONTROL
    ib.ctx(0x2820c, &[0x0000ffff]); // PA_SC_CLIPRECT_RULE
    ib.ctx(0x2843c, &[0x42000000, 0x42000000, 0x42000000, 0x42000000, 0x3f800000, 0x00000000]); // PA_CL_VPORT_XSCALE..
    ib.ctx(0x282d0, &[0x00000000, 0x3f800000]); // PA_SC_VPORT_ZMIN_0 PA_SC_VPORT_ZMAX_0
    ib.ctx(0x2800c, &[0x00000000]); // DB_RENDER_OVERRIDE
    ib.ctx(0x28250, &[0x80000000, 0x00400040]); // PA_SC_VPORT_SCISSOR_0_TL PA_SC_VPORT_SCISSOR_0_BR
    ib.uconfig_index(0x30908, 1, 0x00000004); // VGT_PRIMITIVE_TYPE
    ib.uconfig(0x30998, &[0x00000002]); // VGT_GS_OUT_PRIM_TYPE
    ib.ctx(0x28a08, &[0x00000008]); // PA_SU_LINE_CNTL
    ib.ctx(0x28a0c, &[0x40ff0000]); // PA_SC_LINE_STIPPLE
    ib.ctx(0x28bdc, &[0x00000000]); // PA_SC_LINE_CNTL
    ib.ctx(0x28810, &[0x01080000]); // PA_CL_CLIP_CNTL
    ib.ctx(0x28814, &[0x00000240]); // PA_SU_SC_MODE_CNTL
    ib.ctx(0x28b7c, &[0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // PA_SU_POLY_OFFSET_CLAMP..
    ib.ctx(0x28b78, &[0x00000000]); // PA_SU_POLY_OFFSET_DB_FMT_CNTL
    ib.ctx(0x28800, &[0x00700770]); // DB_DEPTH_CONTROL
    ib.ctx(0x28780, &[0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // CB_BLEND0_CONTROL..
    ib.ctx(0x28760, &[0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600, 0x06000600]); // SX_MRT0_BLEND_OPT..
    ib.ctx(0x28238, &[0x0000000f]); // CB_TARGET_MASK
    ib.ctx(0x28808, &[0x00cc0010]); // CB_COLOR_CONTROL
    ib.ctx(0x28c38, &[0xffffffff, 0xffffffff]); // PA_SC_AA_MASK_X0Y0_X1Y0 PA_SC_AA_MASK_X0Y1_X1Y1
    ib.ctx(0x28be0, &[0x00000000]); // PA_SC_AA_CONFIG
    ib.ctx(0x28a48, &[0x00000022]); // PA_SC_MODE_CNTL_0
    ib.ctx(0x28b70, &[0x00018700]); // DB_ALPHA_TO_MASK
    ib.ctx(0x28804, &[0x00130000]); // DB_EQAA
    ib.ctx(0x28c4c, &[0x00100000]); // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL
    ib.ctx(0x28040, &[0x00000000]); // DB_Z_INFO
    ib.uconfig(0x3098c, &[0x00000000]); // GE_VRS_RATE
    ib.ctx(0x28848, &[0x00000000]); // PA_CL_VRS_CNTL
    ib.ctx(0x28bf8, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0
    ib.ctx(0x28c08, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0
    ib.ctx(0x28c18, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0
    ib.ctx(0x28c28, &[0x00000000]); // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0
    ib.ctx(0x2882c, &[0xc0000000]); // PA_SU_PRIM_FILTER_CNTL
    ib.ctx(0x28bd4, &[0x00000000, 0x00000000]); // PA_SC_CENTROID_PRIORITY_0 PA_SC_CENTROID_PRIORITY_1
    ib.ctx(0x286e0, &[0x00000000]); // SPI_BARYC_CNTL
    ib.ctx(0x28a4c, &[0x760201bc]); // PA_SC_MODE_CNTL_1
    ib.ctx(0x283d0, &[0x00000000]); // PA_SC_VRS_OVERRIDE_CNTL
    ib.ctx(0x286cc, &[0x00000002]); // SPI_PS_INPUT_ENA
    ib.sh_gfx(0x0b230, &[0x00000000]); // SPI_SHADER_USER_DATA_GS_0
    ib.draw_auto(3, 1);
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x0000002e]); // EVENT_WRITE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x8040052d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022000, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00010000]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x42, 0), 0x00000000]); // PFP_SYNC_ME
}
