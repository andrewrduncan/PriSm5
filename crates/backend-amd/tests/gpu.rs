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
    let mut qb = Queue::new(&dev, QueueId(1), Engine::Compute { ring: 1 % dev.info.compute_rings.max(1) }).expect("queue b");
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
    assert_eq!(vm.mapped(va, 4 * MB, Some((Section(0), 30 * MB)), &sub([&qa, &qb])), 0);
    assert!(vm.gpu_live(va, 4 * MB));
    let mut b = ib(&dev);
    b.acquire_inv();
    b.copy_data(va, notes.va + 0x900, false); // reads the CPU's value at the guest VA
    b.write_data(va + 0x100, &[0xC0FFEE]);
    b.write_data(va + 3 * MB, &[0xBEEF]); // second chunk
    b.release(va + 0x200, Some(0x1234_5678_9abc), true, true);
    let t = vm.with_bo_list(|l| qa.submit(&mut b, &[], l)).unwrap().expect("submit");
    assert!(qa.wait(t.seq, wait).unwrap(), "first submit did not complete");
    no_fault("first submit");
    assert_eq!(u32::from_le_bytes((notes.read_u64(0x900) as u32).to_le_bytes()), 0x5eed, "GPU read of the guest VA");
    assert_eq!(mem.u32_at(30 * MB + 0x100), 0xC0FFEE);
    assert_eq!(mem.u32_at(33 * MB), 0xBEEF);
    assert_eq!((mem.u32_at(30 * MB + 0x200), mem.u32_at(30 * MB + 0x204)), (0x5678_9abc, 0x1234));
    eprintln!("1. same-VA map across chunks: PASS");

    // 2. An alias: the same section bytes at a second guest VA.
    let alias = 0x20_0000_0000u64;
    assert_eq!(vm.mapped(alias, MB, Some((Section(0), 30 * MB)), &sub([&qa, &qb])), 0);
    let mut b = ib(&dev);
    b.write_data(alias + 0x300, &[0xA11A5]);
    b.release(notes.va + 0x800, Some(1), false, true);
    let t = vm.with_bo_list(|l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    assert!(qa.wait(t.seq, wait).unwrap());
    no_fault("alias");
    assert_eq!(mem.u32_at(30 * MB + 0x300), 0xA11A5);
    eprintln!("2. alias: PASS");

    // 3. Unmapping while gated work is queued: the mapping stays until the ticket completes.
    let mut b = ib(&dev);
    gate.arm(&mut b);
    b.write_data(va + 0x400, &[0x7AB]);
    let t = vm.with_bo_list(|l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    vm.unmapping(va, 4 * MB, &sub([&qa, &qb]));
    assert_eq!(vm.retire(&done([&qa, &qb])), 0, "retired while the gated ticket is pending");
    gate.open();
    assert!(qa.wait(t.seq, wait).unwrap());
    no_fault("write into a tombstone");
    assert_eq!(mem.u32_at(30 * MB + 0x400), 0x7AB);
    assert!(vm.retire(&done([&qa, &qb])) > 0);
    assert!(!vm.gpu_live(va, 4 * MB));
    eprintln!("3. tombstone kept until its ticket: PASS");

    // 4. Remap over a tombstone: REPLACE at once; later work sees the new backing.
    let va2 = 0x30_0000_0000u64;
    vm.mapped(va2, MB, Some((Section(0), 0)), &sub([&qa, &qb]));
    let mut b = ib(&dev);
    gate.arm(&mut b);
    b.write_data(va2 + 0x10, &[1]);
    let t_old = vm.with_bo_list(|l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    vm.unmapping(va2, MB, &sub([&qa, &qb]));
    vm.mapped(va2, MB, Some((Section(0), 8 * MB)), &sub([&qa, &qb]));
    let mut b = ib(&dev);
    b.write_data(va2 + 0x20, &[2]);
    let t_new = vm.with_bo_list(|l| qb.submit(&mut b, &[], l)).unwrap().unwrap();
    assert!(qb.wait(t_new.seq, wait).unwrap());
    assert_eq!(mem.u32_at(8 * MB + 0x20), 2, "new backing not seen after the remap");
    assert_eq!(mem.u32_at(0x20), 0);
    gate.open();
    assert!(qa.wait(t_old.seq, wait).unwrap());
    // Queued before the remap but run after it: it sees the new mapping (console semantics).
    assert_eq!(mem.u32_at(8 * MB + 0x10), 1);
    vm.retire(&done([&qa, &qb]));
    assert!(vm.gpu_live(va2, MB), "retiring the old mapping removed the new one");
    no_fault("remap");
    eprintln!("4. remap REPLACE: PASS");

    // 5. Cross-queue: queue b waits in the kernel for queue a's gated ticket.
    let mut b = ib(&dev);
    gate.arm(&mut b);
    b.write_data(va2 + 0x30, &[0xA]);
    let ta = vm.with_bo_list(|l| qa.submit(&mut b, &[], l)).unwrap().unwrap();
    let mut b = ib(&dev);
    b.write_data(va2 + 0x34, &[0xB]);
    let tb = vm.with_bo_list(|l| qb.submit(&mut b, &[(qa.syncobj(), ta.seq)], l)).unwrap().unwrap();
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
    vm.unmapping(GUEST.0, GUEST.1 - GUEST.0, &sub([&qa, &qb]));
    vm.retire(&done([&qa, &qb]));
    let mut s = String::new();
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
    vm.mapped(out, MB, Some((Section(0), 0)), &TicketSet::EMPTY);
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
    let t = vm.with_bo_list(|l| q.submit(&mut b, &[], l)).unwrap().expect("submit");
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
    let qs = Queues::new(&dev, vm.clone(), &[Engine::Compute { ring: 0 }, Engine::Compute { ring: 1 }]).expect("queues");
    let va = 0x40_0000_0000u64;
    assert_eq!(vm.mapped(va, 8 * MB, Some((Section(0), 0)), &qs.submitted()), 0);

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

    // Queue 1 waits on the GPU for a word queue 0 writes last; then writes its own label.
    let wait = vec![
        Entry { item_seq: 1, item: Item::LabelWait { va: va + 0x80, reference: 0xF00D, mask: !0, cmp: Cmp::Equal } },
        Entry { item_seq: 9, item: Item::LabelWrite { va: va + 0x100 + 36, value: 0xB2, wide: false, when: When::EndOfPipe, cpu_visible: true } },
    ];
    let t1 = qs.submit(QueueId(1), &wait).expect("submit q1");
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
    assert!(!qs.done(t1), "q1 ran past its LabelWait");
    // Gated on the GPU: open it from a third list on queue 0.
    let t0b = qs.submit(QueueId(0), &[Entry { item_seq: 8, item: Item::WriteData { va: va + 0x80, data: vec![0xF00D] } }]).unwrap();
    assert!(qs.wait(t0b, Duration::from_secs(5)).unwrap() && qs.wait(t1, Duration::from_secs(5)).unwrap(), "q1 after the label");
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
    vm.unmapping(va, 8 * MB, &qs.submitted());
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
