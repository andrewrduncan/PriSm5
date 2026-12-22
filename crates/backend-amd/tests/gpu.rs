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
    pd: vk::PhysicalDevice,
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
    radv_with(&[])
}

/// RADV with device extensions `exts`.
fn radv_with(exts: &[&std::ffi::CStr]) -> Radv {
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
        let names: Vec<*const std::ffi::c_char> = exts.iter().map(|e| e.as_ptr()).collect();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut descriptor_features = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&names).push_next(&mut v12);
        if exts.contains(&ash::ext::descriptor_buffer::NAME) {
            ci = ci.push_next(&mut descriptor_features);
        }
        let device = unsafe { instance.create_device(pd, &ci, None) }.expect("device");
        let name = props.device_name_as_c_str().unwrap().to_string_lossy().into_owned();
        return Radv { _entry: entry, instance, pd, device, minor: drm.render_minor, name };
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

/// A chain of dispatches in one IB, each adding 1 to what the one before stored, with barriers that
/// drop only V$ and K$ (`submit::barrier_cache`): every word must count every dispatch. Prints the
/// time beside the same chain with GL2 written back and invalidated at each barrier.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock, with DS_NATIVE_ACO"]
fn barriers_without_gl2_order_dependent_dispatches() {
    use backend_amd::pm4::{CacheInvalidate, Dispatch};
    use backend_amd::program::aco::Bridge;
    let bridge = Bridge::load(&std::env::var("DS_NATIVE_ACO").expect("DS_NATIVE_ACO")).expect("bridge");
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let rsrc2 = (2 << 1) | (1 << 7);
    let listing = "\
        s_lshl_b32 s4, s2, 6\n\
        v_add_nc_u32 v2, s4, v0\n\
        v_lshlrev_b32 v2, 2, v2\n\
        global_load_dword v1, v2, s[0:1]\n\
        s_waitcnt 0\n\
        v_add_nc_u32 v1, 1, v1\n\
        global_store_dword v2, v1, s[0:1]\n\
        s_endpgm\n";
    let lifted = bridge.lift(dev.info.gfx.expect("gfx level"), listing, Some(rsrc2), 0).unwrap_or_else(|e| panic!("{e}"));
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    code.write(0, &lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let mem = Arc::new(Memfd::new(64 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager");
    let mut q = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).unwrap();
    let out = 0x10_0000_0000u64;
    vm.mapped(out, 2 * MB, Some((Section(0), 0)), || TicketSet::EMPTY);
    let (groups, chain) = (4096u32, 100u32);
    let d = Dispatch {
        code_va: code.va,
        rsrc1: ((lifted.vgprs.max(1) - 1) / 4) | (0xC0 << 12) | (1 << 25),
        rsrc2,
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [groups, 1, 1],
        tmpring: 0,
        user: vec![out as u32, (out >> 32) as u32],
        initiator: 1,
    };
    let mut done = 0;
    for l2 in [true, false, true, false] {
        let mut b = ib(&dev);
        b.acquire_inv();
        for i in 0..chain {
            if i > 0 {
                b.cs_partial_flush();
                b.acquire_cache(CacheInvalidate { l2, ..CacheInvalidate::CONSERVATIVE });
            }
            b.dispatch(&d);
        }
        let start = std::time::Instant::now();
        let t = vm.with_bo_list(|| {}, |l| q.submit(&mut b, &[], l)).unwrap().expect("submit");
        assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "chain did not complete");
        eprintln!("{chain} dependent dispatches, GL2 at each barrier {l2}: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
        done += chain;
        let wrong = (0..u64::from(groups) * 64).filter(|i| mem.u32_at(i * 4) != done).count();
        assert_eq!(wrong, 0, "words not {done} (first: {})", mem.u32_at(0));
    }
    drop((q, vm, code));
}

/// DISPATCH_INDIRECT in both forms (compute ring: address in the packet; graphics ring:
/// SET_BASE then an offset), the group counts read from guest memory when it runs.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock, with DS_NATIVE_ACO"]
fn bridge_dispatch_indirect() {
    use backend_amd::pm4::Dispatch;
    use backend_amd::program::aco::Bridge;
    let bridge = Bridge::load(&std::env::var("DS_NATIVE_ACO").expect("DS_NATIVE_ACO")).expect("bridge");
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let gfx = dev.info.gfx.expect("gfx level");
    let rsrc2 = (2 << 1) | (1 << 7);
    let listing = "\
        s_lshl_b32 s3, s2, 8\n\
        v_add_nc_u32 v1, s3, v0\n\
        s_lshl_b32 s4, s2, 6\n\
        v_add_nc_u32 v2, s4, v0\n\
        v_lshlrev_b32 v2, 2, v2\n\
        global_store_dword v2, v1, s[0:1]\n\
        s_endpgm\n";
    let lifted = bridge.lift(gfx, listing, Some(rsrc2), 0).unwrap_or_else(|e| panic!("{e}"));
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    let bytes: Vec<u8> = lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.write(0, &bytes);
    let mem = Arc::new(Memfd::new(64 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager");
    let base = 0x10_0000_0000u64;
    vm.mapped(base, 4 * MB, Some((Section(0), 0)), || TicketSet::EMPTY);
    for (n, engine) in [Engine::Compute { ring: 0 }, Engine::Gfx].into_iter().enumerate() {
        let mut q = Queue::new(&dev, QueueId(n as u8), engine).unwrap();
        let out = base + n as u64 * MB;
        let args = out + 0x8_0100;
        // Three groups by the arguments; the packet's own group counts say nothing.
        for (i, v) in [3u32, 1, 1].into_iter().enumerate() {
            mem.set_u32(args - base + 4 * i as u64, v);
        }
        let d = Dispatch {
            code_va: code.va,
            rsrc1: ((lifted.vgprs.max(1) - 1) / 4) | (0xC0 << 12) | (1 << 25),
            rsrc2,
            rsrc3: 0,
            threads: [64, 1, 1],
            groups: [0; 3],
            tmpring: 0,
            user: vec![out as u32, (out >> 32) as u32],
            initiator: 1,
        };
        let mut b = ib(&dev);
        b.acquire_inv();
        b.dispatch_indirect(&d, args, matches!(engine, Engine::Compute { .. }));
        b.release(out + 0x8_0000, Some(1), false, true);
        let t = vm.with_bo_list(|| {}, |l| q.submit(&mut b, &[], l)).unwrap().expect("submit");
        assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "{engine:?}: indirect dispatch did not complete");
        assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
        assert_eq!(mem.u32_at(out - base + 0x8_0000), 1, "{engine:?}: end label missing");
        let o = out - base;
        let wrong = (0..3u32).flat_map(|g| (0..64u32).map(move |i| (g, i))).filter(|&(g, i)| mem.u32_at(o + ((g * 64 + i) * 4) as u64) != g * 0x100 + i).count();
        assert_eq!(wrong, 0, "{engine:?}: {wrong} of 192 words wrong");
        assert_eq!(mem.u32_at(o + 192 * 4), 0, "{engine:?}: a fourth group ran");
        eprintln!("indirect dispatch on {engine:?}: 3 groups from guest memory, exact: PASS");
    }
    drop((vm, code));
}

/// A direct shader writes all three counts. The CP must consume those new
/// values through the production barrier path, in the same IB on either ring.
#[test]
#[ignore = "GPU: requires DS_NATIVE_ACO and the GPU lock"]
fn shader_writes_dispatch_indirect_arguments() {
    use backend_amd::pm4::Dispatch;
    use backend_amd::program::aco::Bridge;
    use backend_amd::submit::{Entry, Item, Queues};
    let bridge = Bridge::load(&std::env::var("DS_NATIVE_ACO").expect("DS_NATIVE_ACO")).unwrap();
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).unwrap());
    let rsrc2 = (2 << 1) | (1 << 7);
    let place = |listing: &str| {
        let lifted = bridge.lift(dev.info.gfx.unwrap(), listing, Some(rsrc2), 0).unwrap_or_else(|e| panic!("{e}"));
        let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
        code.write(0, &lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        let rsrc1 = ((lifted.vgprs.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25);
        (code, rsrc1)
    };
    let writer = place("v_mov_b32 v1, 3
        v_mov_b32 v2, 0
        global_store_dword v2, v1, s[0:1]
        v_mov_b32 v1, 1
        v_mov_b32 v2, 4
        global_store_dword v2, v1, s[0:1]
        v_mov_b32 v2, 8
        global_store_dword v2, v1, s[0:1]
        s_endpgm\n");
    let reader = place("s_lshl_b32 s3, s2, 6
        v_add_nc_u32 v1, s3, v0
        v_lshlrev_b32 v2, 2, v1
        v_add_nc_u32 v1, 1, v1
        global_store_dword v2, v1, s[0:1]
        s_endpgm\n");
    let mem = Arc::new(Memfd::new(8 * MB));
    let vm = Arc::new(VmManager::new(dev.clone(), mem.clone(), GUEST).unwrap());
    let qs = Queues::new(&dev, vm.clone(), &[Engine::Gfx, Engine::Compute { ring: 0 }]).unwrap();
    let base = 0x10_0000_0000u64;
    assert_eq!(vm.mapped(base, 4 * MB, Some((Section(0), 0)), || qs.submitted()), 0);
    let launch = |program: &(GpuBuf, u32), address: u64, threads| Dispatch {
        code_va: program.0.va, rsrc1: program.1, rsrc2, rsrc3: 0, threads: [threads, 1, 1],
        groups: [1; 3], tmpring: 0, user: vec![address as u32, (address >> 32) as u32], initiator: 1,
    };
    let entry = |item| Entry { item_seq: 0, item };
    for ring in [0u8, 1] {
        for pass in 0..2 {
            let offset = u64::from(ring) * MB + pass * 4096;
            let args = base + offset + 1024;
            // A stale X would launch one group, stale Y or Z would launch none.
            mem.set_u32(offset + 1024, 1);
            let ticket = qs.submit(QueueId(ring), &[
                entry(Item::Dispatch(launch(&writer, args, 1))),
                entry(if pass == 0 { Item::Barrier } else { Item::CpBarrier { instruction: false } }),
                entry(Item::DispatchIndirect { d: launch(&reader, base + offset, 64), args }),
            ]).unwrap();
            assert!(qs.wait(ticket, Duration::from_secs(5)).unwrap());
            assert!(qs.device_lost().is_none() && dev.new_fault().is_none());
            for (i, expected) in [3, 1, 1].into_iter().enumerate() {
                assert_eq!(mem.u32_at(offset + 1024 + 4 * i as u64), expected, "argument {i}");
            }
            for i in 0..192 {
                assert_eq!(mem.u32_at(offset + i * 4), i as u32 + 1, "q{ring} pass {pass} word {i}");
            }
            assert_eq!(mem.u32_at(offset + 192 * 4), 0, "fourth group ran");
        }
    }
}

/// GFX produces the label and the compute ring consumes it through a kernel
/// dependency. The consumer contains no PM4 memory poll.
#[test]
#[ignore = "GPU: run on evo under /data/games/gpu.lock"]
fn submitted_label_fence_between_native_queues() {
    use backend_amd::pm4::CacheInvalidate;
    use backend_amd::submit::{Entry, Item, Queues, When};
    use backend_amd::sync::Ticket;

    let dev = Arc::new(Device::open_owned(128).expect("native device"));
    let mem = Arc::new(Memfd::new(8 * MB));
    let vm = Arc::new(VmManager::new_standalone(dev.clone(), mem.clone(), GUEST).unwrap());
    let qs = Queues::new(&dev, vm.clone(), &[Engine::Gfx, Engine::Compute { ring: 0 }]).unwrap();
    let va = 0x40_0000_0000;
    assert_eq!(vm.mapped(va, 8 * MB, Some((Section(0), 0)), || qs.submitted()), 0);
    let gfx = QueueId(0);
    let compute = QueueId(1);
    assert!(qs.submitted_dependency(Ticket { queue: gfx, seq: 1 }).is_err());

    for value in 1..=16 {
        mem.set_u32(4, 0);
        let writer = qs.submit(gfx, &[Entry {
            item_seq: 0,
            item: Item::LabelWrite { va, value, wide: false, when: When::EndOfPipe, cpu_visible: false },
        }]).unwrap();
        assert!(qs.submitted_dependency(Ticket { seq: writer.seq + 1, ..writer }).is_err());
        let after = qs.submitted_dependency(writer).unwrap();
        let reader = qs.submit_after(compute, &[
            Entry { item_seq: 0, item: Item::CpBarrier { instruction: false } },
            Entry { item_seq: 0, item: Item::CopyData { src: va, dst: va + 4, wide: false } },
        ], CacheInvalidate::CONSERVATIVE, &[after]).unwrap();
        assert!(qs.wait(reader, Duration::from_secs(2)).unwrap(), "reader after writer {writer:?}");
        assert_eq!(mem.u32_at(4), value as u32);
    }
    assert!(qs.device_lost().is_none());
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
    run_triangle_at(ngg, ps, state, 64, 64, 4)
}

/// `run_triangle` with a `w` x `h` target of `bpp` bytes per pixel.
fn run_triangle_at(ngg: &[u32], ps: &[u32], state: fn(&mut Ib, &TriAddrs), width: u64, height: u64, bpp: u64) -> Vec<u8> {
    use backend_amd::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES};
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    let w = |off: u64, ws: &[u32]| code.write(off, &ws.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let ps_at = (ngg.len() as u64 * 4 + 0x400).next_multiple_of(0x400);
    w(0, ngg);
    w(ngg.len() as u64 * 4, &[0xbf9f0000; 64]);
    w(ps_at, ps);
    // Instruction prefetch past s_endpgm: s_code_end padding, like ACO's tail.
    w(ps_at + ps.len() as u64 * 4, &[0xbf9f0000; 64]);
    let ring = GpuBuf::new(&dev, ATTR_RING_BYTES.next_multiple_of(2 << 20), false, false).unwrap();
    // The ring-offsets table NGG programs read through s[0:1] (SPI_SHADER_PGM_LO/HI_GS on gfx11):
    // RADV's layout, the attribute ring descriptor at 0xa0 (RING_PS_ATTR).
    let table = code.va + 0x8000;
    let desc = attr_ring_descriptor(ring.va, ATTR_RING_BYTES as u32);
    w(0x8000 + 0xa0, &desc);
    let bytes = width * height * bpp;
    let rt = GpuBuf::new(&dev, bytes + (64 << 10), false, false).unwrap();
    rt.write(0, &vec![0u8; bytes as usize]);
    let (es_va, ps_va, cb) = (code.va, code.va + ps_at, rt.va);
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
    let label = rt.va + bytes;
    ib.release(label, Some(1), false, true);
    let t = q.submit(&mut ib, &[], 0).expect("submit");
    assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "draw did not complete");
    assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
    assert_eq!(rt.read_u64(bytes) as u32, 1, "end label missing");
    let got = unsafe { std::slice::from_raw_parts(rt.cpu, bytes as usize) }.to_vec();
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

/// The per-draw values `des8917_state` takes.
struct Draw8917 {
    es_rsrc1: u32,
    es_rsrc2: u32,
    ps_rsrc1: u32,
    ps_rsrc2: u32,
    es_user: [u32; 12],
    ps_user: [u32; 4],
    viewport: [u32; 6],
    cb_info: u32,
    cb_attrib2: u32,
    count: u32,
}

/// G3a (DESIGN.md §9.1): DeS capture draw #8917 (capture-2809, a 273x78 rectangle in a 1920x540 RGBA16F
/// target) run natively. NATIVE's lifted ES (NGG, GS_ALLOC_REQ, attribute ring through user SGPRs
/// 8..11) and PS from the guest programs; the guest's input buffers at their guest addresses through
/// the VM manager (GTASPEED's draw-8917-input.json payloads); RADV's gfx1151 NGG state for a 1920x540
/// R16G16B16A16_SFLOAT target (g1/big.ib.txt) in the guest's NGG mode (VGT_SHADER_STAGES_EN 0x2002000:
/// passthrough that still sends GS_ALLOC_REQ; GE_CNTL 64/64) with the guest's viewport, user data and
/// program resources. (17:58Z: non-passthrough with 2-wave subgroups hung the ring: v0 then holds raw
/// vertex indices and every wave sends its own GS_ALLOC_REQ.) The target starts as a sentinel; the guest draw writes
/// zeros, so exactly the 273x78 rectangle must become zero and nothing else may change (the CPU
/// geometry from the captured vertices; a translated-path reference replaces this with G2).
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_des_draw_8917() {
    des_draw_8917("000000000000000000000000000000000000000000000000", [0; 8], des8917_state);
}

/// G3b: draw 8917 with the host state from the re-emitter (pm4::reemit), not RADV: the captured
/// guest register set of the draw (tests/data/des-2809-regset15.txt, DS_CAPTURE_REGS) converted
/// through the register map, over CLEAR_STATE and the preamble. The backend overlays only what it
/// owns: the lifted programs and their resources, user data (host V#s, attribute ring), the
/// colour target redirected to a linear 1920x540 shadow, depth and the other colour targets off.
/// The guest blends ONE/ZERO, so the expected pixels are the same as G3a's.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_des_draw_8917_reemit() {
    des_draw_8917("000000000000000000000000000000000000000000000000", [0; 8], des8917_reemitted);
}

/// G3b with the colour attribute (as gfx_des_draw_8917_colour).
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_des_draw_8917_reemit_colour() {
    let half = |v: f32| f16_rtz(v).to_le_bytes();
    let c = [16f32, 32.0, 64.0, 128.0].map(|x| x / 255.0);
    let want: Vec<u8> = c.iter().flat_map(|&v| half(v)).collect();
    des_draw_8917(&"10204080".repeat(6), want.try_into().unwrap(), des8917_reemitted);
}

fn des8917_reemitted(ib: &mut Ib, a: &TriAddrs, d: &Draw8917) {
    des8917_reemitted_at(ib, a, d, 0x0100_0000); // linear, RESOURCE_TYPE 2D
}

/// The re-emitted draw with the colour target's CB_COLOR0_ATTRIB3 (its swizzle mode).
fn des8917_reemitted_at(ib: &mut Ib, a: &TriAddrs, d: &Draw8917, attrib3: u32) {
    use backend_amd::pm4::{pkt3, reemit};
    let guest = reemit::parse_regset(include_str!("data/des-2809-regset15.txt"), 15).expect("regset 15");
    let (mut s, r) = reemit::State::from_guest(guest);
    eprintln!("reemit: {} host writes, {} dropped, {} compute, unknown {:x?}, lost {:x?}", r.written, r.dropped, r.compute, r.unknown, r.lost);
    // The backend-owned part: lifted programs and user data, colour target 0 as the shadow (the
    // guest's INFO and size stay), the other targets and depth off.
    let es = reemit::Program { va: (a.es_lo as u64) << 8, rsrc1: d.es_rsrc1, rsrc2: d.es_rsrc2, user: d.es_user.to_vec() };
    let ps = reemit::Program { va: (a.ps_lo as u64) << 8 | (a.ps_hi as u64) << 40, rsrc1: d.ps_rsrc1, rsrc2: d.ps_rsrc2, user: d.ps_user.to_vec() };
    let mut targets = [None; 8];
    targets[0] = Some(reemit::ColorTarget { va: (a.cb_lo as u64) << 8 | (a.cb_hi as u64) << 40, attrib3 });
    s.overlay(&es, &ps, &targets);
    assert_eq!(s.regs[&0x28ec0], d.cb_attrib2, "guest target size");
    for (a, want) in [(0x2843c, d.viewport[0]), (0x28444, d.viewport[2]), (0x3096c, 0x1f80_8040), (0x28b54, 0x0201_2010)] {
        assert_eq!(s.regs.get(&a), Some(&want), "{a:#x}");
    }
    s.emit(ib);
    ib.draw_auto(d.count, 1);
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x0000002e]); // EVENT_WRITE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x8040052d, 0, 0, 0, 0, 0, 0]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022000, 0xffffffff, 0x01ffffff, 0, 0, 0x80000000, 0x00010000]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x42, 0), 0]); // PFP_SYNC_ME
}

/// Draw 8917 with every vertex's colour attribute 0x80402010 (8_8_8_8_UNORM: 16, 32, 64, 128 / 255),
/// the same for all six vertices, so interpolation gives it exactly: the PS multiplies RGB by the
/// constant 1.0 and exports RGBA as f16 with round-toward-zero (v_cvt_pk_rtz_f16_f32). Exercises the
/// lifted attribute-ring store and the PS interpolation, which the captured zero colour does not.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_des_draw_8917_colour() {
    let half = |v: f32| f16_rtz(v).to_le_bytes();
    let c = [16f32, 32.0, 64.0, 128.0].map(|x| x / 255.0);
    let want: Vec<u8> = c.iter().flat_map(|&v| half(v)).collect();
    des_draw_8917(&"10204080".repeat(6), want.try_into().unwrap(), des8917_state);
}

/// G3c (DESIGN.md §9.4 proposal A): draw 8917 rendered natively into a **Vulkan image**, as native
/// draws would render into the translated path's host images. RADV creates a 1920x540 RGBA16F image
/// with an explicit DRM format modifier (64KB_R_X, gfx11, no DCC: a layout the modifier fixes, no
/// bank swizzle), clears it to the sentinel and exports its memory as a dma-buf; backend-amd imports
/// it (ImportedBuf) and renders the draw with the re-emitted guest state, the colour target
/// described as the host image (swizzle mode 27). Vulkan then copies the image to a linear buffer,
/// and the exact rectangle must appear (zero, or the colour variant), nothing else. The inputs sit
/// in a plain buffer with the V# bases relocated (the v6 programs take every V# from user data).
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_des_draw_8917_vkimage() {
    des_draw_8917_vkimage("10204080".repeat(6).as_str(), true, false);
}

/// G3c with GPU-side sync instead of CPU waits between the APIs: the Vulkan clear signals a timeline
/// semaphore (exported as a drm syncobj, imported by backend-amd), the native submit waits on it and
/// signals its queue's timeline syncobj (exported, imported by Vulkan as a timeline semaphore), and
/// the Vulkan copy waits on that point. The CPU waits only for the copy at the end.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_des_draw_8917_vkimage_sync() {
    des_draw_8917_vkimage("10204080".repeat(6).as_str(), true, true);
}

fn des_draw_8917_vkimage(attr_hex: &str, colour: bool, gpu_sync: bool) {
    use ash::{ext, khr};
    use backend_amd::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES};
    use backend_amd::queue::ImportedBuf;
    let radv = radv_with(&[khr::external_memory_fd::NAME, ext::external_memory_dma_buf::NAME, ext::image_drm_format_modifier::NAME, khr::external_semaphore_fd::NAME]);
    let (vkd, inst) = (&radv.device, &radv.instance);
    let fmt = vk::Format::R16G16B16A16_SFLOAT;
    let (w, h, bpp) = (1920u32, 540u32, 8u64);
    // The modifier: AMD vendor (2 << 56), TILE_VERSION gfx11 (4), TILE 64KB_R_X (27), no DCC (bit 13).
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    unsafe { inst.get_physical_device_format_properties2(radv.pd, fmt, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let mut props = vec![vk::DrmFormatModifierPropertiesEXT::default(); list.drm_format_modifier_count as usize];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut props);
    unsafe { inst.get_physical_device_format_properties2(radv.pd, fmt, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let mods: Vec<u64> = props.iter().map(|p| p.drm_format_modifier).collect();
    let m = *mods.iter().find(|&&m| m >> 56 == 2 && m & 0xff == 4 && (m >> 8) & 0x1f == 27 && (m >> 13) & 1 == 0).unwrap_or_else(|| panic!("no 64KB_R_X non-DCC modifier in {mods:x?}"));
    eprintln!("modifier {m:#x} (of {} for RGBA16F)", mods.len());
    let mods1 = [m];
    let mut ext_img = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut mod_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&mods1);
    let image = unsafe {
        vkd.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .push_next(&mut ext_img)
                .push_next(&mut mod_list),
            None,
        )
    }
    .expect("modifier image");
    let req = unsafe { vkd.get_image_memory_requirements(image) };
    let mem_type = req.memory_type_bits.trailing_zeros();
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let memory = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type).push_next(&mut export).push_next(&mut dedicated), None) }.unwrap();
    unsafe { vkd.bind_image_memory(image, memory, 0) }.unwrap();
    let layout = unsafe { vkd.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, mip_level: 0, array_layer: 0 }) };
    eprintln!("image: {} bytes, plane 0 offset {} row pitch {} size {}", req.size, layout.offset, layout.row_pitch, layout.size);

    // Vulkan: clear to the sentinel (half 1, 2, 3, 4), then hand the image to the native draw.
    let pool = unsafe { vkd.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0), None) }.unwrap();
    let vq = unsafe { vkd.get_device_queue(0, 0) };
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    // Vulkan submit, optionally waiting on and signalling timeline semaphores; waits idle after
    // unless `gpu_sync` (then only the last submit is waited for, by the caller).
    let run_sync = |record: &dyn Fn(vk::CommandBuffer), wait: Option<(vk::Semaphore, u64)>, signal: Option<(vk::Semaphore, u64)>| unsafe {
        let cb = vkd.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        vkd.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        record(cb);
        vkd.end_command_buffer(cb).unwrap();
        let (ws, wv): (Vec<_>, Vec<_>) = wait.into_iter().unzip();
        let (ss, sv): (Vec<_>, Vec<_>) = signal.into_iter().unzip();
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let cbs = [cb];
        let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&stages).signal_semaphores(&ss).push_next(&mut tl);
        vkd.queue_submit(vq, &[si], vk::Fence::null()).unwrap();
        if !gpu_sync {
            vkd.queue_wait_idle(vq).unwrap();
        }
    };
    let sem_fd = khr::external_semaphore_fd::Device::new(inst, vkd);
    let timeline = |export: bool| unsafe {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let mut ex = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        let mut ci = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        if export {
            ci = ci.push_next(&mut ex);
        }
        vkd.create_semaphore(&ci, None).unwrap()
    };
    let cleared = timeline(true);
    let barrier = |cb: vk::CommandBuffer, old: vk::ImageLayout, new: vk::ImageLayout| unsafe {
        let b = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(range)
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        vkd.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
    };
    run_sync(
        &|cb| unsafe {
            barrier(cb, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            vkd.cmd_clear_color_image(cb, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [1.0, 2.0, 3.0, 4.0] }, &[range]);
            barrier(cb, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        },
        None,
        Some((cleared, 1)),
    );
    let fd = unsafe { khr::external_memory_fd::Device::new(inst, vkd).get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)) }.expect("dma-buf");

    // Native: import, then the draw with the re-emitted state and the target as the host image.
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let img = ImportedBuf::import(&dev, fd).expect("import");
    unsafe { libc::close(fd) };
    let census = "/data/games/wt/native-session/graphics/census/des";
    let es = std::fs::read(format!("{census}/es/3fbf65ee5974eae50e8a275c99c2b25f46d2a746019f405cb2a6b1bb14f83608/gfx1151-v6.bin")).expect("ES");
    let ps = std::fs::read(format!("{census}/ps/ede58826b70e8a26935b26aabf05b447d1f8ea149b94a716c1403bbdff7e907d/gfx1151-v6.bin")).expect("PS");
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    code.write(0, &es);
    code.write(es.len() as u64, &[0x00, 0x00, 0x9f, 0xbf].repeat(64));
    code.write(0x1000, &ps);
    code.write(0x1000 + ps.len() as u64, &[0x00, 0x00, 0x9f, 0xbf].repeat(64));
    let ring = GpuBuf::new(&dev, ATTR_RING_BYTES.next_multiple_of(2 << 20), false, false).unwrap();
    // Inputs: positions at +0, attributes at +0x100, the PS constant at +0x200 of a plain buffer.
    let inputs = GpuBuf::new(&dev, 64 << 10, false, false).unwrap();
    let hex = |s: &str| (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect::<Vec<u8>>();
    inputs.write(0, &hex("000080bf610b363f00000000000080bf0000803f00000000333337bf610b363f00000000333337bf0000803f00000000333337bf610b363f00000000000080bf0000803f00000000"));
    inputs.write(0x100, &hex(attr_hex));
    inputs.write(0x200, &hex("0000803f000000000000000000000000"));
    let label = GpuBuf::new(&dev, 64 << 10, false, false).unwrap();
    let vsharp = |va: u64, w1: u32| [va as u32, (w1 & !0xffff) | (va >> 32) as u32 & 0xffff];
    let (p0, p1, k) = (vsharp(inputs.va, 786436), vsharp(inputs.va + 0x100, 262148), vsharp(inputs.va + 0x200, 1048579));
    let mut ring_desc = attr_ring_descriptor(ring.va, ATTR_RING_BYTES as u32);
    ring_desc[1] |= 16 << 16;
    let granule = |v: u32| (v.max(1) - 1) / 4;
    let d = Draw8917 {
        es_rsrc1: (0x622c0082 & !0x3f) | granule(14),
        es_rsrc2: (0x00030010 & !0x3e) | (12 << 1),
        ps_rsrc1: (0x022c0001 & !0x3f) | granule(7),
        ps_rsrc2: 0x8,
        es_user: [p0[0], p0[1], 3072, 246700, p1[0], p1[1], 3072, 176044, ring_desc[0], ring_desc[1], ring_desc[2], ring_desc[3]],
        ps_user: [k[0], k[1], 1, 319404],
        viewport: [960f32, 960.0, -270.0, 270.0, 1.0, 0.0].map(f32::to_bits),
        cb_info: 0,
        cb_attrib2: 0x01dfc21b,
        count: 6,
    };
    let (es_va, ps_va, cb) = (code.va, code.va + 0x1000, img.va + layout.offset);
    let a = TriAddrs { es_lo: (es_va >> 8) as u32, ps_lo: (ps_va >> 8) as u32, ps_hi: (ps_va >> 40) as u32 & 0xff, cb_lo: (cb >> 8) as u32, cb_hi: (cb >> 40) as u32 & 0xff };
    let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).expect("gfx queue");
    let mut ib = ib(&dev);
    backend_amd::pm4::reemit::clear_state(&mut ib);
    preamble_gfx11(&mut ib, code.va, ring.va);
    ib.acquire_inv();
    des8917_reemitted_at(&mut ib, &a, &d, 27 << 14 | 1 << 24); // COLOR_SW_MODE 64KB_R_X, RESOURCE_TYPE 2D
    ib.release(label.va, Some(1), false, true);
    let cleared_fd = unsafe { sem_fd.get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(cleared).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)) }.expect("semaphore fd");
    let cleared_obj = backend_amd::queue::ImportedSyncobj::import(&dev, cleared_fd).expect("import semaphore");
    unsafe { libc::close(cleared_fd) };
    let t = q.submit(&mut ib, &[(cleared_obj.handle, 1)], img.bo_list()).unwrap();
    // Vulkan waits on the native queue's timeline at the draw's point.
    let drawn = timeline(false);
    let q_fd = q.handle().export_fd().expect("export queue syncobj");
    unsafe { sem_fd.import_semaphore_fd(&vk::ImportSemaphoreFdInfoKHR::default().semaphore(drawn).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD).fd(q_fd)) }.expect("import queue syncobj");
    if !gpu_sync {
        assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "draw did not complete");
        assert_eq!(label.read_u64(0) as u32, 1, "end label missing");
    }

    // Vulkan reads the image back through its own linear copy.
    let n = (w as u64 * h as u64 * bpp) as usize;
    let buf = unsafe { vkd.create_buffer(&vk::BufferCreateInfo::default().size(n as u64).usage(vk::BufferUsageFlags::TRANSFER_DST), None) }.unwrap();
    let breq = unsafe { vkd.get_buffer_memory_requirements(buf) };
    let mp = unsafe { inst.get_physical_device_memory_properties(radv.pd) };
    let host = (0..mp.memory_type_count)
        .find(|&i| breq.memory_type_bits >> i & 1 == 1 && mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT))
        .unwrap();
    let bmem = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(breq.size).memory_type_index(host), None) }.unwrap();
    unsafe { vkd.bind_buffer_memory(buf, bmem, 0) }.unwrap();
    let copied = timeline(false);
    run_sync(
        &|cb| unsafe {
            barrier(cb, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            vkd.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
        },
        Some((drawn, t.seq)),
        Some((copied, 1)),
    );
    if gpu_sync {
        let sems = [copied];
        let vals = [1u64];
        unsafe { vkd.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.expect("copy did not complete");
        assert_eq!(label.read_u64(0) as u32, 1, "end label missing");
    }
    assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
    let p = unsafe { vkd.map_memory(bmem, 0, n as u64, vk::MemoryMapFlags::empty()) }.unwrap() as *const u8;
    let got = unsafe { std::slice::from_raw_parts(p, n) };
    let sentinel = [0x00u8, 0x3c, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44];
    let inside: [u8; 8] = if colour {
        let c = [16f32, 32.0, 64.0, 128.0].map(|x| x / 255.0);
        c.iter().flat_map(|&v| f16_rtz(v).to_le_bytes()).collect::<Vec<u8>>().try_into().unwrap()
    } else {
        [0; 8]
    };
    let (mut ok_in, mut wrong_in, mut changed_out, mut first_bad) = (0u64, 0u64, 0u64, None);
    for y in 0..h as u64 {
        for x in 0..w as u64 {
            let px = &got[((y * w as u64 + x) * bpp) as usize..][..bpp as usize];
            if x < 273 && y < 78 {
                if px == inside { ok_in += 1 } else { wrong_in += 1; first_bad.get_or_insert((x, y, px.to_vec())); }
            } else if px != sentinel {
                changed_out += 1;
                first_bad.get_or_insert((x, y, px.to_vec()));
            }
        }
    }
    eprintln!("DeS draw 8917 into a Vulkan image: {ok_in} of 21294 rectangle pixels {inside:02x?}, {wrong_in} not, {changed_out} changed outside (first odd: {first_bad:02x?})");
    unsafe {
        vkd.unmap_memory(bmem);
        vkd.destroy_buffer(buf, None);
        vkd.free_memory(bmem, None);
    }
    drop((q, img, code, ring, inputs, label, cleared_obj));
    unsafe {
        vkd.queue_wait_idle(vq).unwrap();
        for sem in [cleared, drawn, copied] {
            vkd.destroy_semaphore(sem, None);
        }
        vkd.destroy_command_pool(pool, None);
        vkd.destroy_image(image, None);
        vkd.free_memory(memory, None);
    }
    assert!(wrong_in == 0 && changed_out == 0 && ok_in == 21294, "draw 8917 in the Vulkan image differs from the captured geometry");
    eprintln!("DeS draw 8917 native into a Vulkan host image, exact: PASS");
}

/// f32 -> f16 rounding toward zero (normal range; what v_cvt_pk_rtz_f16_f32 gives there).
fn f16_rtz(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "f16_rtz: {v} outside the normal range");
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

/// Optional in-process preparation of the exact captured shader programs.
/// Uses the original descriptor snapshots and the same guest state as G3b.
fn prepare_des8917() -> (backend_amd::program::aco::Lifted, backend_amd::program::aco::Lifted) {
    use backend_amd::device::GfxLevel;
    use backend_amd::program::{aco, graphics, store};
    use rdna::reenc::{Descriptors, DescriptorSnapshots, GraphicsLaunch, GraphicsStage, NativeGfx};
    let input = std::env::var("DES8917_INPUT").unwrap_or_else(|_| "/data/games/wt/gta-speed-session/work/graphics-corpus-01/DeS/draw-8917-input.json".into());
    let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(input).expect("capture input")).unwrap();
    let regs: std::collections::HashMap<_, _> = backend_amd::pm4::reemit::parse_regset(include_str!("data/des-2809-regset15.txt"), 15).unwrap().into_iter().collect();
    let bridge = aco::bridge().expect("graphics ACO bridge");
    let store = store::Store::open(store::Store::default_dir());
    let prepare = |name: &str, stage: GraphicsStage, buffers: &[Option<[u32; 4]>]| {
        let src = &fixture["draw"]["programs"][name];
        let n = |key: &str| src[key].as_u64().unwrap();
        let mut bytes = std::fs::read(src["shader"].as_str().unwrap()).unwrap();
        if let Some(i) = bytes.windows(4).position(|w| w == b"sl00") { bytes.truncate(i); }
        let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let launch = GraphicsLaunch { code_base: n("va"), rsrc1: n("rsrc1") as u32, rsrc2: n("rsrc2") as u32,
            wave: n("wave") as u8, host: NativeGfx::Gfx11, stage };
        let proof = DescriptorSnapshots { buffers, ..Default::default() };
        let p = graphics::prepare_cached(&store, bridge, GfxLevel::Gfx11_5, &words, launch, Descriptors::Guest(proof), |r| regs.get(&r).copied().unwrap_or(0)).unwrap();
        eprintln!("DeS8917 {name}: {:?} key {}, prepare {}us, lookup/lift {}us, {} bytes", p.source, p.key.id(), p.prepare_us, p.lookup_or_lift_us, p.program.code.len() * 4);
        p.program
    };
    let es = prepare("es", GraphicsStage::Primitive, &[Some([3354804896, 786436, 3072, 304044]), Some([3354804976, 262148, 3072, 233388])]);
    let ps = prepare("ps", GraphicsStage::Pixel, &[Some([247988112, 1048579, 1, 319404])]);
    assert_eq!(es.attribute_ring, Some(aco::AttributeRing { user_sgpr: 8, host_user_sgprs: 12, param_exports: 1 }));
    assert_eq!(ps.attribute_ring, None);
    (es, ps)
}

fn des_draw_8917(attr_hex: &str, inside: [u8; 8], state: fn(&mut Ib, &TriAddrs, &Draw8917)) {
    use backend_amd::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES};
    let census = "/data/games/wt/native-session/graphics/census/des";
    let es_bin = std::env::var("DES8917_ES").unwrap_or(format!("{census}/es/3fbf65ee5974eae50e8a275c99c2b25f46d2a746019f405cb2a6b1bb14f83608/gfx1151-v6.bin"));
    let ps_bin = std::env::var("DES8917_PS").unwrap_or(format!("{census}/ps/ede58826b70e8a26935b26aabf05b447d1f8ea149b94a716c1403bbdff7e907d/gfx1151-v6.bin"));
    let guest_prepare = std::env::var("DS_NATIVE_GFX_PREPARE").as_deref() == Ok("1");
    let (es, ps, es_vgprs, ps_vgprs) = if guest_prepare {
        let (es, ps) = prepare_des8917();
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        (bytes(&es.code), bytes(&ps.code), es.vgprs, ps.vgprs)
    } else {
        (std::fs::read(&es_bin).expect("ES binary"), std::fs::read(&ps_bin).expect("PS binary"), 14u32, 7u32)
    };
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    code.write(0, &es);
    code.write(0x1000, &ps);
    code.write(0x1000 + ps.len() as u64, &[0x00, 0x00, 0x9f, 0xbf].repeat(64)); // s_code_end tail
    code.write(es.len() as u64, &[0x00, 0x00, 0x9f, 0xbf].repeat(64));
    let ring = GpuBuf::new(&dev, ATTR_RING_BYTES.next_multiple_of(2 << 20), false, false).unwrap();
    let (w, h, bpp) = (1920u64, 540u64, 8u64);
    let rt = GpuBuf::new(&dev, w * h * bpp + (64 << 10), false, false).unwrap();
    let sentinel = [0x00u8, 0x3c, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44]; // half 1, 2, 3, 4
    rt.write(0, &sentinel.repeat((w * h) as usize));

    // Guest memory: the three input payloads at their guest addresses (one 64 KiB mapping each).
    let mem = Arc::new(Memfd::new(4 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("VM manager");
    let inputs: [(u64, &str); 3] = [
        (0x4c7f642a0, "000080bf610b363f00000000000080bf0000803f00000000333337bf610b363f00000000333337bf0000803f00000000333337bf610b363f00000000000080bf0000803f00000000"),
        (0x4c7f642f0, attr_hex),
        (0x30ec7ff90, "0000803f000000000000000000000000"),
    ];
    let mut off = 0u64;
    let mut mapped: Vec<u64> = Vec::new();
    for (va, hex) in inputs {
        let page = va & !0xffff;
        let base = if let Some(i) = mapped.iter().position(|&p| p == page) {
            i as u64 * 0x10000
        } else {
            vm.mapped(page, 0x10000, Some((Section(0), off)), || TicketSet::EMPTY);
            mapped.push(page);
            off += 0x10000;
            off - 0x10000
        };
        let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mem.cpu.add((base + (va - page)) as usize), bytes.len()) };
    }

    // ES user data: GTASPEED/NATIVE host V# words (gfx11 formats) in 0..7, the attribute ring V#
    // (stride 16 x 1 parameter) in 8..11.
    let mut ring_desc = attr_ring_descriptor(ring.va, ATTR_RING_BYTES as u32);
    ring_desc[1] |= 16 << 16;
    let es_user = [3354804896, 786436, 3072, if guest_prepare { 304044 } else { 246700 },
        3354804976, 262148, 3072, if guest_prepare { 233388 } else { 176044 }, ring_desc[0], ring_desc[1], ring_desc[2], ring_desc[3]];
    let granule = |v: u32| (v.max(1) - 1) / 4; // wave64 VGPR granule
    let d = Draw8917 {
        es_rsrc1: (0x622c0082 & !0x3f) | granule(es_vgprs),
        es_rsrc2: (0x00030010 & !0x3e) | (12 << 1), // the guest's, USER_SGPR 12
        ps_rsrc1: (0x022c0001 & !0x3f) | granule(ps_vgprs),
        ps_rsrc2: 0x8,
        es_user,
        ps_user: [247988112, 1048579, 1, 319404],
        viewport: [960f32, 960.0, -270.0, 270.0, 1.0, 0.0].map(f32::to_bits),
        cb_info: 0x0006070c,     // RADV: R16G16B16A16_SFLOAT, linear
        cb_attrib2: 0x01dfc21b,  // 1920x540
        count: 6,
    };
    let (es_va, ps_va, cb) = (code.va, code.va + 0x1000, rt.va);
    let a = TriAddrs { es_lo: (es_va >> 8) as u32, ps_lo: (ps_va >> 8) as u32, ps_hi: (ps_va >> 40) as u32 & 0xff, cb_lo: (cb >> 8) as u32, cb_hi: (cb >> 40) as u32 & 0xff };
    let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).expect("gfx queue");
    let mut ib = ib(&dev);
    backend_amd::pm4::reemit::clear_state(&mut ib);
    preamble_gfx11(&mut ib, code.va, ring.va);
    ib.acquire_inv();
    state(&mut ib, &a, &d);
    let label = rt.va + w * h * bpp;
    ib.release(label, Some(1), false, true);
    let t = vm.with_bo_list(|| {}, |l| q.submit(&mut ib, &[], l)).unwrap().expect("submit");
    assert!(q.wait(t.seq, Duration::from_secs(5)).unwrap(), "draw did not complete");
    assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
    assert_eq!(rt.read_u64(w * h * bpp) as u32, 1, "end label missing");
    let got = unsafe { std::slice::from_raw_parts(rt.cpu, (w * h * bpp) as usize) };
    if let Ok(path) = std::env::var("DES8917_REF") {
        let reference = std::fs::read(path).expect("Vulkan reference");
        assert_eq!(got.len(), reference.len());
        let diff = got.iter().zip(&reference).filter(|(a,b)| a != b).count();
        eprintln!("DeS8917 native vs Vulkan: {} bytes compared, {diff} differ", got.len());
        assert_eq!(diff, 0);
    }
    let (mut zero_in, mut wrong_in, mut changed_out) = (0u64, 0u64, 0u64);
    let mut first_bad = None;
    for y in 0..h {
        for x in 0..w {
            let p = &got[((y * w + x) * bpp) as usize..][..bpp as usize];
            if x < 273 && y < 78 {
                if p == inside { zero_in += 1 } else { wrong_in += 1; first_bad.get_or_insert((x, y, p.to_vec())); }
            } else if p != sentinel {
                changed_out += 1;
                first_bad.get_or_insert((x, y, p.to_vec()));
            }
        }
    }
    eprintln!("DeS draw 8917 native: {zero_in} of 21294 rectangle pixels {inside:02x?}, {wrong_in} not, {changed_out} changed outside (first odd: {first_bad:02x?})");
    assert!(wrong_in == 0 && changed_out == 0 && zero_in == 21294, "draw 8917 coverage differs from the captured geometry");
    eprintln!("DeS draw 8917 native, exact against the captured geometry: PASS");
    drop((q, vm, code, ring, rt));
}

/// RADV's NGG draw state for a 1920x540 RGBA16F target (g1/big.ib.txt), with the guest's NGG mode
/// (passthrough with GS_ALLOC_REQ, one wave64 per subgroup) and the draw's programs, user data,
/// viewport and target.
fn des8917_state(ib: &mut Ib, a: &TriAddrs, d: &Draw8917) {
    use backend_amd::pm4::pkt3;
    let TriAddrs { es_lo, ps_lo, ps_hi, cb_lo, cb_hi } = *a;
    ib.ctx(0x28204, &[0x00000000, 0x021c0780]); // PA_SC_WINDOW_SCISSOR_TL PA_SC_WINDOW_SCISSOR_BR
    ib.ctx(0x28034, &[0x021c0780]); // PA_SC_SCREEN_SCISSOR_BR
    ib.ctx(0x28c6c, &[0x00000000, d.cb_info, 0x00000000, 0x00000448]); // CB_COLOR0_VIEW..
    ib.ctx(0x28c60, &[cb_lo]); // CB_COLOR0_BASE
    ib.ctx(0x28e40, &[cb_hi]); // CB_COLOR0_BASE_EXT
    ib.ctx(0x28c94, &[0x00000000]); // CB_COLOR0_DCC_BASE
    ib.ctx(0x28ea0, &[0x00000000]); // CB_COLOR0_DCC_BASE_EXT
    ib.ctx(0x28ec0, &[d.cb_attrib2]); // CB_COLOR0_ATTRIB2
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
    ib.ctx(0x28754, &[0x00000001, 0x00000000, 0x00000000]); // SX_PS_DOWNCONVERT SX_BLEND_OPT_EPSILON SX_BLEND_OPT_CONTROL
    ib.ctx(0x28004, &[0x00000000]); // DB_COUNT_CONTROL
    ib.ctx(0x28c44, &[0x19fc0120]); // PA_SC_BINNER_CNTL_0
    ib.sh_gfx(0x0b320, &[es_lo]); // SPI_SHADER_PGM_LO_ES
    ib.sh_gfx(0x0b228, &[d.es_rsrc1, d.es_rsrc2]); // SPI_SHADER_PGM_RSRC1_GS SPI_SHADER_PGM_RSRC2_GS
    ib.sh_gfx(0x0b204, &[0x06e40001]); // SPI_SHADER_PGM_RSRC4_GS
    ib.ctx(0x2881c, &[0x00000000]); // PA_CL_VS_OUT_CNTL
    ib.ctx(0x28b90, &[0x00000004]); // VGT_GS_INSTANCE_CNT
    ib.ctx(0x28a84, &[0x00000000]); // VGT_PRIMITIVEID_EN
    ib.ctx(0x28708, &[0x00000001, 0x00000004]); // SPI_SHADER_IDX_FORMAT SPI_SHADER_POS_FORMAT
    ib.ctx(0x286c4, &[0x00000000]); // SPI_VS_OUT_CONFIG
    ib.ctx(0x287fc, &[0x00000040]); // GE_MAX_OUTPUT_PER_SUBGROUP
    ib.ctx(0x28b4c, &[0x00000001]); // GE_NGG_SUBGRP_CNTL
    ib.uconfig(0x3096c, &[0x1f808040 /* the guest's 64 prims, 64 verts per subgroup */]); // GE_CNTL
    ib.sh_gfx(0x0b21c, &[0x003ffffd]); // SPI_SHADER_PGM_RSRC3_GS
    ib.uconfig(0x30980, &[0x000003ff]); // GE_PC_ALLOC
    ib.sh_gfx(0x0b020, &[ps_lo, ps_hi, d.ps_rsrc1, d.ps_rsrc2]); // SPI_SHADER_PGM_LO_PS..
    ib.sh_gfx(0x0b004, &[0x00030000]); // SPI_SHADER_PGM_RSRC4_PS
    ib.ctx(0x286d0, &[0x00000002]); // SPI_PS_INPUT_ADDR
    ib.ctx(0x286d8, &[0x00000001]); // SPI_PS_IN_CONTROL
    ib.ctx(0x28644, &[0x00000000]); // SPI_PS_INPUT_CNTL_0
    ib.ctx(0x28b54, &[0x02012010 /* the guest's mode: PRIMGEN_PASSTHRU_EN, GS_ALLOC_REQ sent */]); // VGT_SHADER_STAGES_EN
    ib.ctx(0x28a98, &[0x00000040]); // VGT_DRAW_PAYLOAD_CNTL
    ib.ctx(0x2823c, &[0x0000000f]); // CB_SHADER_MASK
    ib.ctx(0x28710, &[0x00000000, 0x00000004]); // SPI_SHADER_Z_FORMAT SPI_SHADER_COL_FORMAT
    ib.ctx(0x28be8, &[0x42f29f4a, 0x3f800000, 0x42088889, 0x3f800000]); // PA_CL_GB_VERT_CLIP_ADJ..
    ib.ctx(0x28234, &[0x0010003c]); // PA_SU_HARDWARE_SCREEN_OFFSET
    ib.ctx(0x2880c, &[0x00000010]); // DB_SHADER_CONTROL
    ib.ctx(0x2820c, &[0x0000ffff]); // PA_SC_CLIPRECT_RULE
    ib.ctx(0x2843c, &d.viewport); // PA_CL_VPORT_XSCALE..
    ib.ctx(0x282d0, &[0x00000000, 0x3f800000]); // PA_SC_VPORT_ZMIN_0 PA_SC_VPORT_ZMAX_0
    ib.ctx(0x2800c, &[0x00000000]); // DB_RENDER_OVERRIDE
    ib.ctx(0x28250, &[0x80000000, 0x021c0780]); // PA_SC_VPORT_SCISSOR_0_TL PA_SC_VPORT_SCISSOR_0_BR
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
    ib.sh_gfx(0xB230, &d.es_user); // SPI_SHADER_USER_DATA_GS_0..
    ib.sh_gfx(0xB030, &d.ps_user); // SPI_SHADER_USER_DATA_PS_0..
    ib.draw_auto(d.count, 1);
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x0000002e]); // EVENT_WRITE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x8040052d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022000, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00010000]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x42, 0), 0x00000000]); // PFP_SYNC_ME
}

/// Non-passthrough NGG (RADV_PERFTEST=nggc: the culling shader, GS_ALLOC_REQ and LDS) at 1920x540 with
/// an RGBA16F target: RADV's programs and state (g1/big.ib.txt), the register set later draws build on.
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_triangle_nggc_1920() {
    const NGG: [u32; 362] = [
        0xbfb50003, 0xbefe01c1, 0x8b04ff02, 0x7c000000, 0x99070380, 0x4a040a08, 0x7e06d700, 0x32000090, 0x9806808b,
        0x941007c1, 0x8b06060a, 0x30080481, 0x36040482, 0xbf870122, 0x36080882, 0xd5850002, 0x0a010102, 0xd5850004,
        0x0a010104, 0x060e04f3, 0xbf870002, 0x060c08f3, 0xbfa10108, 0x9304ff03, 0x00040018, 0xbf870499, 0x84068604,
        0xd71f0002, 0x02000cc1, 0xbf870091, 0xd7200002, 0x020204c1, 0x1608049c, 0xbefe0110, 0x7e1002f2, 0x7e120280,
        0xd8340010, 0x00000804, 0xd8380201, 0x00070604, 0xd8780014, 0x00000904, 0xbf88ffe3, 0xbfbd0000, 0x84068803,
        0xbf870499, 0x947e06c1, 0xbe86017e, 0xbfa50081, 0x1606069c, 0x1600009c, 0xd6590001, 0x0202029c, 0xd8d80010,
        0x08000003, 0xd8d80010, 0x09000000, 0xd8d80010, 0x0a000001, 0xd8dc0201, 0x0c000003, 0xd8dc0201, 0x0e000000,
        0xd8dc0201, 0x10000001, 0xbf0d800a, 0xbf8704a9, 0x989280c1, 0xbf0d810a, 0x989480c1, 0xbf0d820a, 0xbf870009,
        0x989680c1, 0xbf89fc57, 0x7c281080, 0xbf89fc47, 0xd4140018, 0x02021280, 0xbf89fc37, 0xd61c0009, 0x04221509,
        0xbf89fc17, 0x08161b0f, 0x08241d0c, 0xbf89fc07, 0x08261910, 0x0828230d, 0x8d9a6a18, 0x8c986a18, 0x7c281480,
        0x10261713, 0x8d9a1a6a, 0x8c98186a, 0x7c2c1280, 0xd6130012, 0x244e2912, 0xbf870091, 0xd5010012, 0x406a2512,
        0xd411001a, 0x02022480, 0x9096161a, 0xbf8704a9, 0x8b921216, 0x91941614, 0x8c921412, 0xd4120014, 0x02022480,
        0x8c921412, 0xd4140214, 0x020224ff, 0x7f800000, 0x8b921412, 0xbf870499, 0x8f92126a, 0xbe922112, 0xbfa50037,
        0xd6190008, 0x0432210e, 0xd61c000e, 0x0432210e, 0xd6190009, 0x0436230f, 0xd61c000f, 0x0436230f, 0xbf870122,
        0x20161308, 0x1e141f0e, 0xd4110014, 0x020216f2, 0x7c2814f3, 0x8c946a14, 0xbf0d830a, 0xbfa1001b, 0xd6130008,
        0x0036100b, 0xd613000e, 0x00361c0b, 0x860a980a, 0xd6130009, 0x003a120c, 0xd613000f, 0x003a1e0c, 0xd71c000a,
        0x020014f2, 0xbf870241, 0x08101508, 0x061c150e, 0x08121509, 0x061e150f, 0x7e104708, 0x7e1c470e, 0x7e124709,
        0x7e1e470f, 0xbf870113, 0x7c241d08, 0xd412000a, 0x02021f09, 0x8c8a0a6a, 0xbf870009, 0x8c940a14, 0xbf870499,
        0x928a1418, 0xbe8c210a, 0x7e100281, 0xd8780014, 0x00000803, 0xd8780014, 0x00000800, 0xd8780014, 0x00000801,
        0xbefe010c, 0xbf870009, 0x8b8a7e0a, 0xbefe0112, 0x4a020284, 0x4a060684, 0x4a000084, 0x8b8a7e0a, 0xbf88ffe3,
        0xbfbd0000, 0xbefe0110, 0xd8e80014, 0x08000004, 0xbf89fc07, 0x7c8a1080, 0x8b8c7e6a, 0xbefe0181, 0xbe89190c,
        0x7e120204, 0x7e100209, 0xd8780000, 0x00000809, 0xbf88ffe3, 0xbfbd0000, 0x7e140280, 0xd8d80000, 0x0a00000a,
        0xbefe01c1, 0xd71f0008, 0x020100c1, 0xbf870091, 0xd7200008, 0x020210c1, 0xd60a0008, 0x02619108, 0xbf89fc07,
        0xd65b000a, 0x0201010a, 0xbf870092, 0xd5190008, 0x0201ff08, 0x01010101, 0xcc17400a, 0x1a02110a, 0xbf870001,
        0xd760000e, 0x0200090a, 0x818e090e, 0x850f9c03, 0xd71f0009, 0x02001c0c, 0x800fc10f, 0x9302ff02, 0x00090016,
        0xd760000f, 0x02001f0a, 0xd7200009, 0x0202120d, 0xbf00800f, 0xbf870009, 0x989080c1, 0x98020280, 0x91861006,
        0xbf008004, 0xbfa10004, 0x84028c02, 0xbf870499, 0x8c7d0f02, 0xbfb60009, 0xbefe010c, 0xbfa5000f, 0xd6440008,
        0x03fe1308, 0x07060500, 0xd72c0009, 0x0202129c, 0x7e1402f2, 0x7e160280, 0xd8780015, 0x00000804, 0xd8380201,
        0x00070609, 0xd8380403, 0x000a0b09, 0xd8340018, 0x00000509, 0xbefe01c1, 0xbf88ffe3, 0xbfbd0000, 0x7d88040f,
        0xbe90017e, 0xbfa50004, 0xd8dc0201, 0x06000004, 0xd8d80018, 0x05000004, 0xbefe010a, 0xbfa5000d, 0xd8e80011,
        0x03000003, 0xd8e80011, 0x00000000, 0xd8e80011, 0x01000001, 0xbf89fc17, 0xd6560000, 0x040d1500, 0xbf89fc07,
        0xbf870001, 0xd6560001, 0x04012901, 0x91fe7ec1, 0x7e0202ff, 0x80000000, 0xbefe01c1, 0xbfa00013, 0x8b04ff03,
        0x0f000000, 0xbfa20009, 0x9304ff02, 0x00090016, 0xbf8704a9, 0x84048c04, 0x9302ff02, 0x0009000c, 0x8c7d0204,
        0xbf870009, 0xbfb60009, 0xd6560000, 0x040d1500, 0x84028803, 0xbf870099, 0x940602c1, 0xd6560001, 0x04012901,
        0xbe821910, 0xbf89fc07, 0x4a0a0a08, 0xbefe0106, 0xbfa50007, 0xf8000941, 0x80808001, 0xbfb50000, 0xbd7c0000,
        0xbf800000, 0xbf800000, 0xbfb50002, 0xbe81108e, 0xf4080200, 0xf80000a0, 0x80028702, 0xbf870499, 0x8b02c802,
        0x99020280, 0xbf89fff0, 0xbf870009, 0x947e02c1, 0xbfa50016, 0x9303ff03, 0x00040018, 0x30020a81, 0x360a0a82,
        0x84038603, 0x8b05ff05, 0x00007fff, 0xd71f0000, 0x020006c1, 0x36020282, 0x84058905, 0xd5850009, 0x1a010105,
        0xbf870003, 0xd7200000, 0x020200c1, 0xd5850008, 0x1a010101, 0xbf89fc07, 0xbe891294, 0xe0740000, 0x05820800,
        0xbefe0110, 0xbfa50008, 0x7e000280, 0x7e0202f2, 0xbc7c0000, 0xf80008cf, 0x01000706, 0xbfb50000, 0xbf800000,
        0xbf800000, 0xbfb00000,
    ];
    const PS: [u32; 24] = [
        0xbfb50002, 0xbefe1d7e, 0xbefd0002, 0xce0f0102, 0xce0f0003, 0x7e0802ff, 0x3c003400, 0xcd000105, 0x040a0102,
        0xcd000000, 0x040e0103, 0xbf870002, 0xcc220006, 0x041602fa, 0xff04aa02, 0xcc210006, 0x040202fa, 0xff04aa03,
        0xf8000803, 0x80800406, 0xbfb50000, 0xbf800000, 0xbf800000, 0xbfb00000,
    ];
    let got = run_triangle_at(&NGG, &PS, tri_state_nggc_1920, 1920, 540, 8);
    check_triangle("non-passthrough NGG, 1920x540 RGBA16F", &got, None);
}

/// RADV's draw registers for the nggc 1920x540 RGBA16F triangle (g1/genmain.py big.ib.txt.regs.json).
fn tri_state_nggc_1920(ib: &mut Ib, a: &TriAddrs) {
    use backend_amd::pm4::pkt3;
    let TriAddrs { es_lo, ps_lo, ps_hi, cb_lo, cb_hi } = *a;
    ib.ctx(0x28204, &[0x00000000, 0x021c0780]); // PA_SC_WINDOW_SCISSOR_TL PA_SC_WINDOW_SCISSOR_BR
    ib.ctx(0x28034, &[0x021c0780]); // PA_SC_SCREEN_SCISSOR_BR
    ib.ctx(0x28c6c, &[0x00000000, 0x0006070c, 0x00000000, 0x00000448]); // CB_COLOR0_VIEW..
    ib.ctx(0x28c60, &[cb_lo]); // CB_COLOR0_BASE
    ib.ctx(0x28e40, &[cb_hi]); // CB_COLOR0_BASE_EXT
    ib.ctx(0x28c94, &[0x00000000]); // CB_COLOR0_DCC_BASE
    ib.ctx(0x28ea0, &[0x00000000]); // CB_COLOR0_DCC_BASE_EXT
    ib.ctx(0x28ec0, &[0x01dfc21b]); // CB_COLOR0_ATTRIB2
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
    ib.ctx(0x28754, &[0x00000001, 0x00000000, 0x00000000]); // SX_PS_DOWNCONVERT SX_BLEND_OPT_EPSILON SX_BLEND_OPT_CONTROL
    ib.ctx(0x28004, &[0x00000000]); // DB_COUNT_CONTROL
    ib.ctx(0x28c44, &[0x19fc0120]); // PA_SC_BINNER_CNTL_0
    ib.sh_gfx(0x0b320, &[es_lo]); // SPI_SHADER_PGM_LO_ES
    ib.sh_gfx(0x0b228, &[0x222c0005, 0x0040000e]); // SPI_SHADER_PGM_RSRC1_GS SPI_SHADER_PGM_RSRC2_GS
    ib.sh_gfx(0x0b204, &[0x06e40001]); // SPI_SHADER_PGM_RSRC4_GS
    ib.ctx(0x2881c, &[0x00000000]); // PA_CL_VS_OUT_CNTL
    ib.ctx(0x28b90, &[0x00000004]); // VGT_GS_INSTANCE_CNT
    ib.ctx(0x28a84, &[0x00000000]); // VGT_PRIMITIVEID_EN
    ib.ctx(0x28708, &[0x00000001, 0x00000004]); // SPI_SHADER_IDX_FORMAT SPI_SHADER_POS_FORMAT
    ib.ctx(0x286c4, &[0x00000000]); // SPI_VS_OUT_CONFIG
    ib.ctx(0x287fc, &[0x00000080]); // GE_MAX_OUTPUT_PER_SUBGROUP
    ib.ctx(0x28b4c, &[0x00000001]); // GE_NGG_SUBGRP_CNTL
    ib.uconfig(0x3096c, &[0x1f810080]); // GE_CNTL
    ib.sh_gfx(0x0b21c, &[0x003ffffd]); // SPI_SHADER_PGM_RSRC3_GS
    ib.uconfig(0x30980, &[0x000003ff]); // GE_PC_ALLOC
    ib.sh_gfx(0x0b234, &[0x00000e04]); // SPI_SHADER_USER_DATA_GS_1
    ib.sh_gfx(0x0b020, &[ps_lo, ps_hi, 0x022cc002, 0x00000004]); // SPI_SHADER_PGM_LO_PS..
    ib.sh_gfx(0x0b004, &[0x00030000]); // SPI_SHADER_PGM_RSRC4_PS
    ib.ctx(0x286d0, &[0x00000002]); // SPI_PS_INPUT_ADDR
    ib.ctx(0x286d8, &[0x00000001]); // SPI_PS_IN_CONTROL
    ib.ctx(0x28644, &[0x00000000]); // SPI_PS_INPUT_CNTL_0
    ib.ctx(0x28b54, &[0x00012010]); // VGT_SHADER_STAGES_EN
    ib.ctx(0x28a98, &[0x00000040]); // VGT_DRAW_PAYLOAD_CNTL
    ib.ctx(0x2823c, &[0x0000000f]); // CB_SHADER_MASK
    ib.ctx(0x28710, &[0x00000000, 0x00000004]); // SPI_SHADER_Z_FORMAT SPI_SHADER_COL_FORMAT
    ib.ctx(0x28be8, &[0x42f29f4a, 0x3f800000, 0x42088889, 0x3f800000]); // PA_CL_GB_VERT_CLIP_ADJ..
    ib.ctx(0x28234, &[0x0010003c]); // PA_SU_HARDWARE_SCREEN_OFFSET
    ib.ctx(0x2880c, &[0x00000010]); // DB_SHADER_CONTROL
    ib.ctx(0x2820c, &[0x0000ffff]); // PA_SC_CLIPRECT_RULE
    ib.ctx(0x2843c, &[0x44700000, 0x44700000, 0x43870000, 0x43870000, 0x3f800000, 0x00000000]); // PA_CL_VPORT_XSCALE..
    ib.ctx(0x282d0, &[0x00000000, 0x3f800000]); // PA_SC_VPORT_ZMIN_0 PA_SC_VPORT_ZMAX_0
    ib.ctx(0x2800c, &[0x00000000]); // DB_RENDER_OVERRIDE
    ib.ctx(0x28250, &[0x80000000, 0x021c0780]); // PA_SC_VPORT_SCISSOR_0_TL PA_SC_VPORT_SCISSOR_0_BR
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
    ib.sh_gfx(0x0b238, &[0xf800000c]); // SPI_SHADER_USER_DATA_GS_2
    ib.sh_gfx(0x0b23c, &[0x44700000, 0x43870000, 0x44700000, 0x43870000]); // SPI_SHADER_USER_DATA_GS_3..
    ib.sh_gfx(0x0b230, &[0x00000000]); // SPI_SHADER_USER_DATA_GS_0
    ib.draw_auto(3, 1);
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x0000002e]); // EVENT_WRITE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x8040052d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022000, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00010000]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x42, 0), 0x00000000]); // PFP_SYNC_ME
}

/// Step B before guest NGG programs (DESIGN.md §9.1): the guest's NGG pattern, passthrough mode that still
/// sends GS_ALLOC_REQ (gfx10.3 VGT_SHADER_STAGES_EN.PRIMGEN_PASSTHRU_EN without NO_MSG), one wave64 per
/// subgroup (guest GE_CNTL 64/64): the vertex and primitive counts from s3, exp prim of v0 as the
/// hardware packs it, exp pos0 from the vertex id. With RADV's const-colour PS it must give RADV's const
/// triangle. (17:58Z: the same program pattern in non-passthrough mode with 2-wave subgroups hung the
/// GFX ring.)
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn gfx_ngg_passthrough_msg() {
    let (ngg, ps) = passthrough_programs_gfx11();
    let got = run_triangle(ngg, ps, tri_state_passthrough_msg);
    check_triangle("guest NGG pattern, passthrough with GS_ALLOC_REQ", &got, Some([0x33u8, 0x66, 0x99, 0xcc].repeat(64 * 64)));
}

fn passthrough_programs_gfx11() -> (&'static [u32], &'static [u32]) {
    // g1/stepb.s (llvm-mc gfx1151 wave64).
    const NGG: [u32; 29] = [
        0x936bff03, 0x00080008, 0x8b00ff03, 0x000000ff, 0x846a8c6b, 0x8c7d6a00, 0xbf800000, 0xbfb60009, 0x81ea6bc0,
        0x85fe6ac1, 0xf8000941, 0x00000000, 0x81ea00c0, 0xbf89fff0, 0x85fe6ac1, 0x30020a81, 0x36020282, 0x36040a82,
        0x7e020b01, 0x7e040b02, 0xd6130001, 0x03cde901, 0xd6130002, 0x03cde902, 0x7e060280, 0x7e0802f2, 0xf80008cf,
        0x04030201, 0xbfb00000,
    ];
    const PS: [u32; 11] =
        [0xbfb50002, 0x7e0002ff, 0x36663266, 0x7e0202ff, 0x3a6638cc, 0xf8000803, 0x80800100, 0xbfb50000, 0xbf800000, 0xbf800000, 0xbfb00000];
    (&NGG, &PS)
}

fn tri_state_passthrough_msg(ib: &mut Ib, a: &TriAddrs) {
    passthrough_draw(ib, a, |ib| ib.draw_auto(3, 1));
}

fn passthrough_draw(ib: &mut Ib, a: &TriAddrs, draw: impl FnOnce(&mut Ib)) {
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
    ib.ctx(0x287fc, &[0x00000040]); // GE_MAX_OUTPUT_PER_SUBGROUP
    ib.ctx(0x28b4c, &[0x00000001]); // GE_NGG_SUBGRP_CNTL
    ib.uconfig(0x3096c, &[0x1f808040 /* 64 prims, 64 verts per subgroup: one wave64 */]); // GE_CNTL
    ib.sh_gfx(0x0b21c, &[0x003ffffd]); // SPI_SHADER_PGM_RSRC3_GS
    ib.uconfig(0x30980, &[0x000001ff]); // GE_PC_ALLOC
    ib.sh_gfx(0x0b234, &[0x00000000]); // SPI_SHADER_USER_DATA_GS_1
    ib.sh_gfx(0x0b020, &[ps_lo, ps_hi, 0x022c0002, 0x00000004]); // SPI_SHADER_PGM_LO_PS..
    ib.sh_gfx(0x0b004, &[0x00020000]); // SPI_SHADER_PGM_RSRC4_PS
    ib.ctx(0x286d0, &[0x00000080]); // SPI_PS_INPUT_ADDR
    ib.ctx(0x286d8, &[0x00000000]); // SPI_PS_IN_CONTROL
    ib.ctx(0x28b54, &[0x02012010 /* PRIMGEN_PASSTHRU_EN, GS_ALLOC_REQ still sent */]); // VGT_SHADER_STAGES_EN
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
    draw(ib);
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x0000002e]); // EVENT_WRITE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x8040052d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022000, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00010000]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x42, 0), 0x00000000]); // PFP_SYNC_ME
}

/// 42 triangles with 126 distinct vertices. At 128/128 a second wave
/// can have vertices and zero primitives. The guest shift-based masks
/// require the requested 64/64 grouping. Check both colour and completion.
#[test]
#[ignore = "GPU: native graphics lock, GFX1151 or GFX1201 with ACO bridge"]
fn indexed_ngg_single_wave_subgroups() {
    use backend_amd::device::GfxLevel;
    use backend_amd::pm4::{gfx::*, gfx12_state::{prepare_bringup_draw, ColorLayout, ColorTarget}, reemit::{parse_regset, Program}};
    use backend_amd::program::aco::{self, GraphicsStage};
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).unwrap());
    let gfx = dev.info.gfx.unwrap();
    assert!(matches!(gfx, GfxLevel::Gfx11_5 | GfxLevel::Gfx12));
    let code = GpuBuf::shader_data(&dev, 64 << 10, true).unwrap();
    let write = |offset, words: &[u32]| {
        code.write(offset, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    };
    // Cover prefetch beyond both endpgm instructions with s_code_end.
    write(0, &[0xbf9f0000; 4096]);
    let indices: Vec<u8> = (0u16..42).flat_map(|n| [4 * n, 4 * n + 1, 4 * n + 2]).flat_map(u16::to_le_bytes).collect();
    code.write(0x4000, &indices);
    let draw = |ib: &mut Ib| ib.draw_indexed(code.va + 0x4000, 126, 126, 2, 1);
    let ring_bytes = if gfx.is_gfx12() { GFX12_RING_BYTES } else { ATTR_RING_BYTES };
    let ring = GpuBuf::new(&dev, ring_bytes.next_multiple_of(2 << 20), false, false).unwrap();
    let table = code.va + 0x8000;
    write(0x80a0, &attr_ring_descriptor(ring.va, ring_bytes as u32));
    let bytes = if gfx.is_gfx12() { 1920 * 540 * 8 } else { 64 * 64 * 4 };
    let rt = GpuBuf::new(&dev, bytes + 65536, false, false).unwrap();
    rt.write(0, &vec![0; bytes as usize + 8]);
    let mut packets = ib(&dev);
    let ps_va = code.va + 0x2000;
    if gfx.is_gfx12() {
        let bridge = aco::bridge().unwrap();
        // Same fullscreen triangle as the GFX11 fixture, preallocated,
        // vertex ID in v3 and no parameter exports.
        let es = bridge.lift_graphics(gfx, 64, GraphicsStage::Primitive { guest_user_sgprs: 2 }, "
s_bfe_u32 vcc_hi, s3, 0x80008
s_and_b32 s0, s3, 0xff
s_sub_i32 vcc_lo, 64, vcc_hi
s_lshr_b64 exec, -1, vcc_lo
exp prim v0, off, off, off done
s_sub_i32 vcc_lo, 64, s0
s_waitcnt expcnt(0)
s_lshr_b64 exec, -1, vcc_lo
v_mov_b32_e32 v5, v3
v_lshlrev_b32_e32 v1, 1, v5
v_and_b32_e32 v1, 2, v1
v_and_b32_e32 v2, 2, v5
v_cvt_f32_i32_e32 v1, v1
v_cvt_f32_i32_e32 v2, v2
v_fma_f32 v1, v1, 2.0, -1.0
v_fma_f32 v2, v2, 2.0, -1.0
v_mov_b32_e32 v3, 0
v_mov_b32_e32 v4, 1.0
exp pos0 v1, v2, v3, v4 done
s_endpgm
", 0).unwrap();
        let ps = bridge.lift_graphics(gfx, 64, GraphicsStage::Pixel, "
v_mov_b32_e32 v0, 0x3c003c00
exp mrt0 v0, v0, v0, v0 done compr vm
s_endpgm
", 0).unwrap();
        write(0, &es.code);
        write(0x2000, &ps.code);
        let mut guest = parse_regset(include_str!("data/des-2809-regset15.txt"), 15).unwrap();
        guest.retain(|&(a, _)| !matches!(a, 0x286d8 | 0x28780 | 0x28814));
        guest.push((0x28814, 0x240));
        let target = ColorTarget { va: rt.va, width: 1920, height: 540, layout: ColorLayout::Linear };
        let template = prepare_bringup_draw(&guest, target, 126).unwrap();
        let es_p = Program { va: code.va, rsrc1: 2, rsrc2: 4, user: vec![0; 2] };
        let ps_p = Program { va: ps_va, rsrc1: 1, rsrc2: 0, user: vec![] };
        let mut state = template.bind(target, &es_p, &ps_p, (es.code.len() * 4) as u32, (ps.code.len() * 4) as u32).unwrap();
        state.set(0xb0c4, &[1 << 10]); // NO_PC_EXPORT
        assert_eq!(state.regs[&0x3096c] & 0x3ffff, 0x8040);
        preamble_gfx12(&mut packets, code.va, table, ring.va);
        state.emit(&mut packets);
        draw(&mut packets);
        flush_cb_gfx12(&mut packets);
    } else {
        let (es, ps) = passthrough_programs_gfx11();
        write(0, es);
        write(0x2000, ps);
        let a = TriAddrs {
            es_lo: (code.va >> 8) as u32, ps_lo: (ps_va >> 8) as u32, ps_hi: (ps_va >> 40) as u32 & 255,
            cb_lo: (rt.va >> 8) as u32, cb_hi: (rt.va >> 40) as u32 & 255,
        };
        preamble_gfx11(&mut packets, code.va, ring.va);
        packets.sh_gfx(0xb220, &[table as u32, (table >> 32) as u32]);
        passthrough_draw(&mut packets, &a, draw);
    }
    packets.release(rt.va + bytes, Some(1), false, true);
    let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).unwrap();
    let ticket = q.submit(&mut packets, &[], 0).unwrap();
    assert!(q.wait(ticket.seq, Duration::from_secs(5)).unwrap(), "indexed NGG timeout");
    assert!(dev.new_fault().is_none());
    assert_eq!(rt.read_u64(bytes) as u32, 1);
    let expected: u64 = if gfx.is_gfx12() { 0x3c00_3c00_3c00_3c00 } else { 0xcc99_6633_cc99_6633 };
    assert_eq!(rt.read_u64(0), expected);
}

/// A GFX12 primitive stage whose vertex positions all come from a 4x4x4 volume, read through
/// the host image table in its user data. Each of 16 triangles takes its three corners from
/// row `n & 3` of slice `n >> 2`, so a wrong slice, row or column moves pixels. Every pixel
/// of the target is checked but the triangles' diagonals, which pass through pixel centres.
#[test]
#[ignore = "GPU: gfx1201 with ACO bridge, serialize under both rig locks"]
fn gfx12_primitive_stage_samples_a_volume_through_the_table() {
    volume_through_the_table(false);
}

/// The same, by a program that writes s20..s41: every pair the table's address could stay in.
/// It arrives in s[20:21] and must be read from the pair it is copied to.
#[test]
#[ignore = "GPU: gfx1201 with ACO bridge, serialize under both rig locks"]
fn gfx12_primitive_stage_samples_a_volume_with_the_table_pointer_copied_high() {
    volume_through_the_table(true);
}

fn volume_through_the_table(every_low_pair: bool) {
    use backend_amd::device::GfxLevel;
    use backend_amd::native_images::{GuestTexture, LinearImagePlan};
    use backend_amd::pm4::{gfx::*, gfx12_state::{prepare_bringup_draw, ColorLayout, ColorTarget}, reemit::{parse_regset, Program}};
    use backend_amd::program::aco::{self, GraphicsStage};
    use rdna::asm::{Asm, Src::{I, L, S, V}};
    use rdna::reenc::{self, DescriptorSnapshots, GraphicsLaunch, GraphicsPlan, NativeGfx};
    // The guest's program: the NGG prologue, coordinates from the vertex index, one sample.
    let mut a = Asm::new();
    a.sop2("s_bfe_u32", 107, S(3), L(0x80008));
    a.sop2("s_and_b32", 0, S(3), L(0xff));
    a.sop2("s_lshl_b32", 106, S(107), I(12));
    a.sop2("s_or_b32", 124, S(0), S(106));
    a.sopp("s_nop", 0);
    a.sopp("s_sendmsg", 9);
    a.sop2("s_sub_i32", 106, I(64), S(107));
    a.sop2("s_lshr_b64", 126, I(-1), S(106));
    a.raw(&[0xf800_0941, 0]); // exp prim v0 done
    a.sop2("s_sub_i32", 106, I(64), S(0));
    a.sopp("s_waitcnt", 0xff0f); // expcnt 0
    a.sop2("s_lshr_b64", 126, I(-1), S(106));
    if every_low_pair {
        (20..42).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
    }
    for (v, shift) in [(1, 0), (2, 2), (3, 4)] {
        a.vop2("v_lshrrev_b32", v, I(shift), 5);
        a.vop2("v_and_b32", v, I(3), v);
        a.vop1("v_cvt_f32_u32", v, V(v));
        a.vop2("v_add_f32", v, L(0.5f32.to_bits()), v);
        a.vop2("v_mul_f32", v, L(0.25f32.to_bits()), v);
    }
    a.raw(&[0xf09c_0f10, 2 << 16 | 4 << 21 | 1 << 8 | 1]); // image_sample_lz v[1:4], v[1:3], s[8:15], s[16:19] 3D
    a.sopp("s_waitcnt", 0x3f70); // vmcnt 0
    a.raw(&[0xf800_08cf, 0x0403_0201]); // exp pos0 v1, v2, v3, v4 done
    a.end();
    let words = a.words();
    let launch = GraphicsLaunch { code_base: 0x10_0000, rsrc1: 1, rsrc2: 12 << 1, wave: 64, host: NativeGfx::Gfx12, stage: reenc::GraphicsStage::Primitive };
    let program = GraphicsPlan::new(&words, launch).unwrap();
    let is_image: Vec<bool> = program.resources().resources.iter().map(|r| r.kind == rdna::analysis::ResKind::Image).collect();
    let slot = is_image.iter().position(|&i| i).unwrap();
    // Point sampling, repeat; RGBA32_FLOAT 4x4x4 in the guest's 64KB_S.
    let point = [0u32, 0x00ff_f000, 0x0500_0000, 0];
    let guest = [0x0100_0000u32, 77 << 20 | 3 << 30, 3 << 14, 10 << 28 | 9 << 20 | 0xfac, 3, 0, 0, 0];
    let samplers: Vec<_> = is_image.iter().map(|&i| (!i).then_some(point)).collect();
    let images: Vec<_> = is_image.iter().map(|&i| i.then_some(guest)).collect();
    let snapshots = DescriptorSnapshots { samplers: &samplers, images: &images, ..Default::default() };
    let prepared = reenc::prepare_gfx12_single_instance_host_images(&program, snapshots, &is_image).unwrap_or_else(|e| panic!("{}", e.0));
    assert_eq!((prepared.table_user_sgpr, prepared.host_user_sgprs), (12, 14));
    assert_eq!(prepared.prepared.listing.contains("s_mov_b64 s[42:43], s[20:21]"), every_low_pair, "{}", prepared.prepared.listing);

    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).unwrap());
    assert_eq!(dev.info.gfx, Some(GfxLevel::Gfx12));
    let bridge = aco::bridge().unwrap();
    let es = bridge.lift_graphics(GfxLevel::Gfx12, 64, GraphicsStage::Primitive { guest_user_sgprs: 14 }, &prepared.prepared.listing, 0).unwrap();
    let ps = bridge.lift_graphics(GfxLevel::Gfx12, 64, GraphicsStage::Pixel, "
v_mov_b32_e32 v0, 0x3c003c00
exp mrt0 v0, v0, v0, v0 done compr vm
s_endpgm
", 0).unwrap();
    let code = GpuBuf::shader_data(&dev, 64 << 10, true).unwrap();
    let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    code.write(0, &bytes(&[0xbf9f_0000; 4096]));
    assert!(es.code.len() < 0x700);
    code.write(0, &bytes(&es.code));
    code.write(0x2000, &bytes(&ps.code));
    let indices: Vec<u8> = (0u16..16).flat_map(|n| [4 * n, 4 * n + 1, 4 * n + 2]).flat_map(u16::to_le_bytes).collect();
    code.write(0x4000, &indices);

    let plan = LinearImagePlan::new(GfxLevel::Gfx12, GuestTexture::decode(guest), Some(4)).unwrap();
    let volume = GpuBuf::shader_data(&dev, plan.size().next_multiple_of(64 << 10), false).unwrap();
    volume.write(0, &vec![0; volume.size as usize]);
    let (width, height) = (1920u32, 540u32);
    let corner = |n: u32| (30 + (n & 3) * 480, 2 + (n >> 2) * 135);
    let slice = plan.size() / 4;
    for n in 0..16u32 {
        let (x, y) = corner(n);
        for (k, (px, py)) in [(x, y), (x + 128, y), (x, y + 128), (x, y)].into_iter().enumerate() {
            let texel = [px as f32 / 960.0 - 1.0, 1.0 - py as f32 / 270.0, 0.0, 1.0f32].map(f32::to_bits);
            // (A linear row is 128 bytes for the default pitch; the captured viewport flips Y.)
            volume.write(u64::from(n >> 2) * slice + u64::from(n & 3) * 128 + k as u64 * 16, &bytes(&texel));
        }
    }
    let table = code.va + 0x8000;
    let mut slots = vec![[0u32; 8]; prepared.table_slots];
    slots[slot] = plan.descriptor(GfxLevel::Gfx12, volume.va, volume.size).unwrap();
    code.write(0x8000, &bytes(slots.as_flattened()));
    let ring = GpuBuf::new(&dev, GFX12_RING_BYTES.next_multiple_of(2 << 20), false, false).unwrap();
    let ring_table = code.va + 0x9000;
    code.write(0x90a0, &bytes(&attr_ring_descriptor(ring.va, GFX12_RING_BYTES as u32)));

    let size = u64::from(width) * u64::from(height) * 8;
    let rt = GpuBuf::new(&dev, size + 65536, false, false).unwrap();
    rt.write(0, &vec![0; size as usize + 8]);
    let mut regs = parse_regset(include_str!("data/des-2809-regset15.txt"), 15).unwrap();
    regs.retain(|&(a, _)| !matches!(a, 0x286d8 | 0x28780 | 0x28814));
    regs.push((0x28814, 0x240));
    let target = ColorTarget { va: rt.va, width, height, layout: ColorLayout::Linear };
    let template = prepare_bringup_draw(&regs, target, 48).unwrap();
    // (The guest's own T# names no mapping: only the table can supply the view.)
    let mut user = guest.to_vec();
    user.extend(point);
    user.extend([table as u32, (table >> 32) as u32]);
    let es_p = Program { va: code.va, rsrc1: (es.vgprs.max(1) - 1) / 4, rsrc2: 14 << 1, user };
    let ps_p = Program { va: code.va + 0x2000, rsrc1: 1, rsrc2: 0, user: vec![] };
    let mut state = template.bind(target, &es_p, &ps_p, (es.code.len() * 4) as u32, (ps.code.len() * 4) as u32).unwrap();
    state.set(0xb0c4, &[1 << 10]); // NO_PC_EXPORT
    let mut packets = ib(&dev);
    preamble_gfx12(&mut packets, code.va, ring_table, ring.va);
    state.emit(&mut packets);
    packets.draw_indexed(code.va + 0x4000, 48, 48, 2, 1);
    flush_cb_gfx12(&mut packets);
    packets.release(rt.va + size, Some(1), false, true);
    let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).unwrap();
    let ticket = q.submit(&mut packets, &[], 0).unwrap();
    assert!(q.wait(ticket.seq, Duration::from_secs(5)).unwrap(), "volume ES timeout");
    assert!(dev.new_fault().is_none());
    assert_eq!(rt.read_u64(size) as u32, 1);
    let (mut covered, mut wrong) = (0, Vec::new());
    for y in 0..height {
        for x in 0..width {
            let (cx, cy) = corner((x / 480).min(3) + (y / 135).min(3) * 4);
            let inside = x >= cx && y >= cy;
            let sum = inside.then(|| (x - cx) + (y - cy));
            if sum == Some(127) {
                continue; // the diagonal
            }
            let expected = if sum.is_some_and(|s| s < 127) { 0x3c00_3c00_3c00_3c00 } else { 0 };
            covered += u32::from(expected != 0);
            let got = rt.read_u64((u64::from(y) * u64::from(width) + u64::from(x)) * 8);
            if got != expected {
                wrong.push((x, y, got));
            }
        }
    }
    assert_eq!(covered, 16 * 127 * 128 / 2);
    assert!(wrong.is_empty(), "{} wrong pixels, first {:x?}", wrong.len(), &wrong[..wrong.len().min(8)]);
    eprintln!("volume ES: {covered} covered pixels in 16 triangles exact, the rest untouched");
}

/// Depth targets for native draws (DESIGN §9.4 'Next' 2): RADV puts no depth image on a DRM
/// modifier. Does an exported depth image's BO carry its layout? Creates D32 and D32S8 images
/// with external memory (each handle type RADV admits), exports and imports them, and prints the
/// BO's tiling flags and RADV's UMD metadata. No GPU work is submitted.
#[test]
#[ignore = "GPU: RADV device"]
fn depth_export_probe() {
    use ash::{ext, khr};
    use backend_amd::queue::ImportedBuf;
    use std::os::fd::AsRawFd;
    let radv = radv_with(&[khr::external_memory_fd::NAME, ext::external_memory_dma_buf::NAME]);
    let (vkd, inst) = (&radv.device, &radv.instance);
    let dev = Arc::new(Device::open(radv.minor).expect("device"));
    let fd_ext = khr::external_memory_fd::Device::new(inst, vkd);
    for fmt in [vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D16_UNORM] {
        for ht in [vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD] {
            let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
            let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(ht);
            let info = vk::PhysicalDeviceImageFormatInfo2::default().format(fmt).ty(vk::ImageType::TYPE_2D).tiling(vk::ImageTiling::OPTIMAL).usage(usage).push_next(&mut ext_info);
            let mut ext_props = vk::ExternalImageFormatProperties::default();
            let mut out = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
            if let Err(e) = unsafe { inst.get_physical_device_image_format_properties2(radv.pd, &info, &mut out) } {
                eprintln!("{fmt:?} {ht:?}: not supported ({e})");
                continue;
            }
            let feats = ext_props.external_memory_properties.external_memory_features;
            let mut ext_img = vk::ExternalMemoryImageCreateInfo::default().handle_types(ht);
            let image = unsafe {
                vkd.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(fmt)
                        .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage)
                        .push_next(&mut ext_img),
                    None,
                )
            }
            .expect("depth image");
            let req = unsafe { vkd.get_image_memory_requirements(image) };
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(ht);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let memory = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(req.memory_type_bits.trailing_zeros()).push_next(&mut export).push_next(&mut dedicated), None) }.unwrap();
            unsafe { vkd.bind_image_memory(image, memory, 0) }.unwrap();
            let fd = unsafe { fd_ext.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(ht)) }.expect("memory fd");
            let fd = unsafe { <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(fd) };
            match ImportedBuf::import(&dev, fd.as_raw_fd()) {
                Ok(b) => {
                    let (tiling, umd) = b.metadata().expect("metadata");
                    eprintln!(
                        "{fmt:?} {ht:?} (features {feats:?}): {} bytes; tiling {tiling:#x} (swizzle mode {}, dcc offset {:#x}); umd metadata {} dwords: {:08x?}",
                        req.size,
                        tiling & 0x1f,
                        ((tiling >> 5) & 0xff_ffff) << 8,
                        umd.len(),
                        umd
                    );
                }
                Err(e) => eprintln!("{fmt:?} {ht:?}: import failed: {e}"),
            }
            unsafe {
                vkd.destroy_image(image, None);
                vkd.free_memory(memory, None);
            }
        }
    }
}

/// The appended compute table must not displace guest workgroup IDs. Every
/// pixel contains its unique 2D index, with the unused allocation tail intact.
#[test]
#[ignore = "GPU: GFX11 host image table on the compute ring, serialize under GPU lock"]
fn compute_host_image_table_remaps_workgroup_inputs() {
    use backend_amd::device::GfxLevel;
    use backend_amd::pm4::Dispatch;
    use backend_amd::program::aco;
    use rdna::reenc::{self, ComputeHostImageTableProof, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx};
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    assert_eq!(dev.info.gfx, Some(GfxLevel::Gfx11_5));
    // Guest gfx1030: combine 8x8 local and workgroup X/Y, store y*64+x+1.
    let guest = [0xd7460000, 0x04010608, 0xd7460001, 0x04050609, 0xd7460002, 0x04010d01, 0x4a040481, 0xf0201108, 0x00000200, 0xbf810000];
    let launch = ComputeLaunch { code_base: 0x10_0000_0000, rsrc1: 0x402c0000, rsrc2: 0x990, wave: 64, host: NativeGfx::Gfx11 };
    let plan = ComputePlan::new(&guest, launch).unwrap();
    let prepared = reenc::prepare_compute_host_images(&plan, DescriptorSnapshots::default(), ComputeHostImageTableProof { resources: &[true], writable_resources: &[true] }).unwrap();
    assert_eq!((prepared.table_user_sgpr, prepared.host_rsrc2, prepared.table_slots), (8, 0x994, 1));
    let bridge = aco::bridge().unwrap();
    let lifted = bridge.lift_wave(GfxLevel::Gfx11_5, 64, &prepared.prepared.listing, Some(launch.rsrc2), 0).unwrap();
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    let bytes: Vec<u8> = lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.write(0, &bytes);
    let output = GpuBuf::new(&dev, 64 << 10, false, false).unwrap();
    output.write(0, &vec![0xab; output.size as usize]);
    // The same linear R32_UINT 64x64 layout as the byte-exact GFX11
    // storage calibration, with row pitch 256 and no compression.
    let descriptor = [(output.va >> 8) as u32, ((output.va >> 40) as u32 & 0xff) | (20 << 20) | (3 << 30), 15 | (63 << 14), 0x90000fac, 0, 0, 0, 0];
    let table = code.va + 0x8000;
    code.write(0x8000, &descriptor.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let mut user = vec![0; 8];
    user.extend([table as u32, (table >> 32) as u32]);
    let dispatch = Dispatch {
        code_va: code.va, rsrc1: ((lifted.vgprs.max(1) - 1) / 4) | (0xC0 << 12) | (1 << 25), rsrc2: prepared.host_rsrc2, rsrc3: 0,
        threads: [8, 8, 1], groups: [8, 8, 1], tmpring: 0, user, initiator: 1,
    };
    let mut queue = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).unwrap();
    let mut commands = ib(&dev);
    commands.acquire_inv();
    commands.dispatch(&dispatch);
    commands.release(code.va + 0xc000, Some(1), false, true);
    let ticket = queue.submit(&mut commands, &[], 0).unwrap();
    if !matches!(queue.wait(ticket.seq, Duration::from_secs(5)), Ok(true)) {
        eprintln!("compute host image table completion unknown");
        std::process::exit(1);
    }
    assert!(dev.new_fault().is_none());
    assert_eq!(code.read_u64(0xc000) as u32, 1);
    let expected: Vec<u8> = (1..=4096u32).flat_map(u32::to_le_bytes).chain(std::iter::repeat_n(0xab, output.size as usize - 4096 * 4)).collect();
    let actual = unsafe { std::slice::from_raw_parts(output.cpu, output.size as usize) };
    assert_eq!(actual, expected.as_slice());
    eprintln!("compute host image table: all {} bytes exact, 4096 unique pixels", expected.len());
}

/// CPU only: a guest compute program from a file lifts through the host image table.
/// `DS_LIFT_FILE` is the code, `DS_LIFT_RSRC` its RSRC1 and RSRC2 (hex), `DS_LIFT_DESCRIPTORS`
/// one resource a line: index, kind (t, s, b) and its words (hex).
#[test]
#[ignore = "a diagnosis: needs a program's code in DS_LIFT_FILE"]
fn a_program_from_a_file_lifts_with_a_host_image_table() {
    use backend_amd::device::GfxLevel;
    use backend_amd::program::aco;
    use rdna::reenc::{self, ComputeHostImageTableProof, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx};
    let read = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let hex = |w: &str| u32::from_str_radix(w.trim_start_matches("0x"), 16).unwrap();
    let words: Vec<u32> = std::fs::read(read("DS_LIFT_FILE")).unwrap().chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let rsrc: Vec<u32> = read("DS_LIFT_RSRC").split_whitespace().map(hex).collect();
    let launch = ComputeLaunch { code_base: 0x10_0000_0000, rsrc1: rsrc[0], rsrc2: rsrc[1], wave: 64, host: NativeGfx::Gfx12 };
    let plan = ComputePlan::new(&words, launch).unwrap();
    let resources = &plan.resources().resources;
    let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
    for line in std::fs::read_to_string(read("DS_LIFT_DESCRIPTORS")).unwrap().lines() {
        let mut fields = line.split_whitespace();
        let (index, kind) = (fields.next().unwrap().parse::<usize>().unwrap(), fields.next().unwrap());
        let w: Vec<u32> = fields.map(hex).collect();
        match kind {
            "t" => images[index] = Some(<[u32; 8]>::try_from(w).unwrap()),
            "s" => samplers[index] = Some(<[u32; 4]>::try_from(w).unwrap()),
            _ => buffers[index] = Some(<[u32; 4]>::try_from(w).unwrap()),
        }
    }
    let is_image: Vec<bool> = resources.iter().map(|r| r.kind == rdna::analysis::ResKind::Image).collect();
    let written: Vec<bool> = resources.iter().map(|r| r.written).collect();
    let snapshots = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, same_border_palette: true, dynamic_vsharp_formats: true, ..Default::default() };
    let prepared = reenc::prepare_compute_host_images(&plan, snapshots, ComputeHostImageTableProof { resources: &is_image, writable_resources: &written }).unwrap_or_else(|e| panic!("{}", e.0));
    eprintln!("prepared: {:?}", prepared.prepared.stats);
    let lifted = aco::bridge().unwrap().lift_wave(GfxLevel::Gfx12, 64, &prepared.prepared.listing, Some(launch.rsrc2), 0).unwrap();
    eprintln!("lifted {} words, {} vgprs", lifted.code.len(), lifted.vgprs);
}

/// R2 06:11Z: gfx12 samples BC blocks kept linear in a native shadow (`DS_NATIVE_BC_LINEAR`)
/// exactly as it samples the same blocks decoded to RGBA8 on the CPU (the shadow's existing
/// path). BC7 and BC1 at 64x64 (texel centres) and 40x40 (padded rows), point sampled by a
/// guest compute program through the host image table, both arms on this GPU.
/// (R2 07:28Z: BC7 is exact, and so are BC1's endpoint colours, alpha and transparent texels.
/// The hardware's rounding of BC1's interpolated colours may differ by 2/255.)
/// Rig: `DS_NATIVE_ACO=<bridge> gpu --ignored --exact gfx12_linear_bc_samples_as_decoded`.
#[test]
#[ignore = "GPU: GFX1201 only (the rig), compute ring, serialize under the GPU locks"]
fn gfx12_linear_bc_samples_as_decoded() {
    use backend_amd::device::GfxLevel;
    use backend_amd::native_images::{GuestTexture, LinearImagePlan};
    use backend_amd::pm4::Dispatch;
    use backend_amd::program::aco;
    use rdna::reenc::{self, ComputeHostImageTableProof, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx};
    // Guest gfx1030 (llvm-mc): x = tgid_x*8 + lx, y likewise; image_sample_lz at the texel centre
    // from T# s[0:7] / S# s[8:11]; global_store_dwordx4 at s[12:13] + (y*64+x)*16. Fourteen
    // user SGPRs, so the host image table's two fit in sixteen.
    let guest: [u32; 21] = [
        0xd7460002, 0x0401060e, 0xd7460003, 0x0405060f, 0x7e080d02, 0x7e0a0d03, 0x060808f0, 0x060a0af0,
        0x100808ff, 0x3c800000, 0x100a0aff, 0x3c800000, 0xf09c0f08, 0x00400604, 0xd746000a, 0x04090d03,
        0x34141484, 0xbf8c3f70, 0xdc788000, 0x000c060a, 0xbf810000,
    ];
    let launch = ComputeLaunch { code_base: 0x10_0000_0000, rsrc1: 0x402c0002, rsrc2: 0x99c, wave: 64, host: NativeGfx::Gfx12 };
    let plan = ComputePlan::new(&guest, launch).unwrap();
    let resources = &plan.resources().resources;
    let is_image: Vec<bool> = resources.iter().map(|r| r.kind == rdna::analysis::ResKind::Image).collect();
    // The re-encode and lift are CPU work, proved before any device is opened.
    let sampler = [0x92u32, 0x00ff_f000, 0, 0]; // clamp to edge, point filter, no mips
    let samplers: Vec<Option<[u32; 4]>> = resources.iter().map(|r| (r.kind == rdna::analysis::ResKind::Sampler).then_some(sampler)).collect();
    let snapshots = DescriptorSnapshots { samplers: &samplers, ..Default::default() };
    let prepared = reenc::prepare_compute_host_images(&plan, snapshots, ComputeHostImageTableProof { resources: &is_image, writable_resources: &vec![false; is_image.len()] }).unwrap();
    let lifted = aco::bridge().unwrap().lift_wave(GfxLevel::Gfx12, 64, &prepared.prepared.listing, Some(launch.rsrc2), 0).unwrap();
    eprintln!("lifted {} words, {} vgprs, table at user sgpr {}", lifted.code.len(), lifted.vgprs, prepared.table_user_sgpr);
    // 64 wide: rows of exactly 128 (BC1) and 256 (BC7) bytes. 40 wide: rows of 80 and 160 bytes
    // padded to 128 and 256 (gfx12 linear pitch); point sampling at x/64 reads it clamped.
    let words = |format: u32, size: u32| {
        let m = size - 1;
        [0x1000_0000, (format << 20) | ((m & 3) << 30), (m >> 2) | (m << 14), 0x9000_0fac, 0, 0, 0, 0]
    };
    let cases = [(181u32, "BC7", 64u32), (169, "BC1", 64), (181, "BC7", 40), (169, "BC1", 40)];
    for (format, _, size) in cases {
        let texture = GuestTexture::decode(words(format, size));
        let kept = LinearImagePlan::with_blocks(GfxLevel::Gfx12, texture, None, true).unwrap();
        let decoded = LinearImagePlan::with_blocks(GfxLevel::Gfx12, texture, None, false).unwrap();
        eprintln!("format {format} {size}x{size}: guest {:?}, kept {} bytes, decoded {} bytes", kept.guest_range(), kept.size(), decoded.size());
    }
    if std::env::var_os("DS_FIXTURE_LIFT_ONLY").is_some() {
        return;
    }
    let radv = radv();
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    if dev.info.gfx != Some(GfxLevel::Gfx12) {
        eprintln!("gfx12_linear_bc_samples_as_decoded: not a GFX12 device ({:?}), nothing submitted", dev.info.gfx);
        return;
    }
    let output = GpuBuf::new(&dev, 64 << 10, false, false).unwrap();
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    code.write(0, &lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let mut queue = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).unwrap();
    let mut sample = |descriptor: [u32; 8]| -> Vec<f32> {
        output.write(0, &vec![0xab; output.size as usize]);
        let table = code.va + 0x8000;
        code.write(0x8000, &descriptor.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        code.write(0xc000, &0u64.to_le_bytes());
        let mut user = vec![0u32; 8];
        user.extend(sampler);
        user.extend([output.va as u32, (output.va >> 32) as u32]);
        user.resize(prepared.table_user_sgpr as usize, 0);
        user.extend([table as u32, (table >> 32) as u32]);
        let dispatch = Dispatch {
            code_va: code.va, rsrc1: ((lifted.vgprs.max(1) - 1) / 4) | (0xC0 << 12) | (1 << 25), rsrc2: prepared.host_rsrc2, rsrc3: 0,
            threads: [8, 8, 1], groups: [8, 8, 1], tmpring: 0, user, initiator: 1,
        };
        let mut commands = ib(&dev);
        commands.acquire_inv();
        commands.dispatch(&dispatch);
        commands.release(code.va + 0xc000, Some(1), false, true);
        let ticket = queue.submit(&mut commands, &[], 0).unwrap();
        if !matches!(queue.wait(ticket.seq, Duration::from_secs(5)), Ok(true)) {
            eprintln!("linear BC sampling: completion unknown");
            std::process::exit(1);
        }
        assert!(dev.new_fault().is_none(), "VM fault");
        assert_eq!(code.read_u64(0xc000) as u32, 1, "end label");
        let bytes = unsafe { std::slice::from_raw_parts(output.cpu, 64 * 64 * 16) };
        bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let mut failed = Vec::new();
    for (format, name, size) in cases {
        // Guest T#: one mip, linear (sw 0), the format and size given.
        let texture = GuestTexture::decode(words(format, size));
        let kept = LinearImagePlan::with_blocks(GfxLevel::Gfx12, texture, None, true).unwrap();
        let decoded = LinearImagePlan::with_blocks(GfxLevel::Gfx12, texture, None, false).unwrap();
        let mut guest_bytes = vec![0u8; (kept.guest_range().end - kept.guest_range().start) as usize];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for b in guest_bytes.iter_mut() {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            *b = seed as u8;
        }
        if format == 181 {
            // No reserved BC7 mode (a zero first byte): every block decodes.
            for block in guest_bytes.chunks_mut(16) {
                if block[0] == 0 { block[0] = 0x40; }
            }
        }
        let kept_image = kept.upload(&dev, &guest_bytes).unwrap();
        let decoded_image = decoded.upload(&dev, &guest_bytes).unwrap();
        let (a, b) = (sample(kept_image.descriptor()), sample(decoded_image.descriptor()));
        // Whether a sampled texel is one of BC1's interpolated colours.
        let pitch = guest_bytes.len() / (size as usize / 4);
        let interpolated = |pixel: usize| {
            let texel = |k: usize| (2 * k + 1) * size as usize / 128;
            let (x, y) = (texel(pixel % 64), texel(pixel / 64));
            let block = &guest_bytes[y / 4 * pitch + x / 4 * 8..][..8];
            let four = u16::from_le_bytes([block[0], block[1]]) > u16::from_le_bytes([block[2], block[3]]);
            let index = block[4 + y % 4] >> (2 * (x % 4)) & 3;
            format == 169 && (index == 2 || index == 3 && four)
        };
        let (mut exact, mut near, mut wrong, mut worst) = (0, 0, 0, 0.0f32);
        for (channel, (x, y)) in a.iter().zip(&b).enumerate() {
            let off = (x - y).abs();
            worst = worst.max(off);
            let allowed = if channel % 4 < 3 && interpolated(channel / 4) { 2.0 / 255.0 } else { 0.0 };
            if off <= 1e-6 { exact += 1 } else if off <= allowed + 1e-6 { near += 1 } else {
                wrong += 1;
                if wrong <= 4 {
                    eprintln!("  pixel {},{} channel {}: kept {} decoded {} interpolated {}", channel / 4 % 64, channel / 256, channel % 4, x * 255.0, y * 255.0, interpolated(channel / 4));
                }
            }
        }
        let lit = b.iter().filter(|v| **v != 0.0).count();
        eprintln!("{name} {size}x{size} linear blocks vs decoded RGBA8: {exact} exact, {near} interpolated within 2/255, {wrong} wrong, worst {}/255, {lit} channels nonzero", worst * 255.0);
        assert!(lit > 4096, "{name}: the decoded arm sampled nothing");
        if wrong != 0 {
            failed.push(format!("{name} {size}x{size}: {wrong}"));
        }
        drop((kept_image, decoded_image));
    }
    assert!(failed.is_empty(), "kept blocks sample differently: {failed:?}");
    eprintln!("gfx12 linear BC sampling: PASS");
}

#[test]
#[ignore = "GPU: gfx1201 RG8 UINT/UNORM component order, serialize under both rig locks"]
fn gfx12_rg8_view_component_order() {
    use backend_amd::device::GfxLevel;
    use backend_amd::pm4::Dispatch;
    use backend_amd::program::{
        aco,
        graphics::{host_image_2d_descriptor, HostImage2d, HostImageFormat},
    };

    let dev = Arc::new(Device::open_owned(128).expect("standalone AMD render device"));
    let gfx = GfxLevel::Gfx12;
    assert_eq!(dev.info.gfx, Some(gfx));
    let bridge = aco::bridge().unwrap();
    let image = GpuBuf::shader_data(&dev, 4096, false).unwrap();
    let output = GpuBuf::shader_data(&dev, 4096, false).unwrap();
    let code = GpuBuf::shader_data(&dev, 4096, true).unwrap();
    let descriptor = |memory: &GpuBuf, format, selectors, pitch| {
        host_image_2d_descriptor(gfx, HostImage2d {
            va: memory.va, size: memory.size, width: 64, height: 1,
            row_pitch: pitch, modifier: 0, format, dst_sel: selectors,
        }).unwrap()
    };
    let writer = [
        "v_mov_b32_e32 v1, 0",
        "v_mov_b32_e32 v2, 37",
        "v_mov_b32_e32 v3, 201",
        "image_store v[2:3], [v0, v1], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
        "s_endpgm",
    ].join("\n");
    let reader = [
        "v_mov_b32_e32 v1, 0",
        "image_load v[2:3], [v0, v1], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
        "s_waitcnt vmcnt(0)",
        "image_store v[2:3], [v0, v1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
        "s_endpgm",
    ].join("\n");
    let mut queue = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 }).unwrap();
    let mut launch = |offset, listing: &str, user: Vec<u32>| {
        let rsrc2 = (user.len() as u32) << 1;
        let shader = bridge.lift_wave(gfx, 64, listing, Some(rsrc2), 0).unwrap();
        let bytes: Vec<u8> = shader.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        code.write(offset, &bytes);
        let mut commands = ib(&dev);
        commands.acquire_inv();
        commands.dispatch(&Dispatch {
            code_va: code.va + offset, rsrc1: ((shader.vgprs.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25),
            rsrc2, rsrc3: 0, threads: [64, 1, 1], groups: [1, 1, 1], tmpring: 0, user, initiator: 1,
        });
        commands.release(code.va + 0xc00, Some(1), false, true);
        let ticket = queue.submit(&mut commands, &[], 0).unwrap();
        assert!(matches!(queue.wait(ticket.seq, Duration::from_secs(2)), Ok(true)));
        assert!(dev.new_fault().is_none());
    };
    launch(0, &writer, descriptor(&image, HostImageFormat::Rg8Uint, 0x22c, 128).to_vec());
    let raw = unsafe { std::slice::from_raw_parts(image.cpu, 128) };
    assert!(raw.chunks_exact(2).all(|texel| texel == [37, 201]), "{:?}", &raw[..8]);

    for (selectors, expected) in [(0x22c, [37, 201]), (0x225, [201, 37])] {
        let source = descriptor(&image, HostImageFormat::Rg8Unorm, selectors, 128);
        let destination = descriptor(&output, HostImageFormat::Rg32Float, 0x22c, 512);
        output.write(0, &[0; 512]);
        launch(0x400, &reader, [source, destination].concat());
        let raw = unsafe { std::slice::from_raw_parts(output.cpu, 512) };
        for (i, texel) in raw.chunks_exact(8).enumerate() {
            for (component, want) in texel.chunks_exact(4).zip(expected) {
                let value = f32::from_le_bytes(component.try_into().unwrap());
                assert!((value - want as f32 / 255.0).abs() < 0.00001, "texel {i}: {value}, expected {want}/255");
            }
        }
    }
}

#[test]
#[ignore = "GPU: GFX1201 converted state; run only after stock captured draw and reviewed state preflight"]
fn gfx12_des_draw_8917_reemit() {
    gfx12_des_draw_8917_primitive(false, false);
}

#[test]
#[ignore = "GPU: GFX1201 four-vertex strip; run only after stock captured draw and reviewed state preflight"]
fn gfx12_des_draw_8917_strip4_reemit() {
    gfx12_des_draw_8917_primitive(true, false);
}

/// Use the stock-calibrated SW_64KB optimal RGBA16F allocation and read back
/// through Vulkan, including pixels outside the native draw's write footprint.
#[test]
#[ignore = "GPU: GFX1201 optimal colour write; requires reviewed stock PM4 and descriptor preflight"]
fn gfx12_des_draw_8917_optimal() {
    gfx12_des_draw_8917_primitive(false, true);
}

fn gfx12_des_draw_8917_primitive(strip: bool, optimal: bool) {
    use backend_amd::pm4::{gfx::{attr_ring_descriptor, preamble_gfx12, flush_cb_gfx12, GFX12_RING_BYTES},
        gfx12_state::{preallocated_state, ColorLayout, ColorTarget}, reemit::{self, Program}};
    let es = std::fs::read(std::env::var("DES8917_ES").expect("exact ES file")).unwrap();
    let ps = std::fs::read(std::env::var("DES8917_PS").expect("exact PS file")).unwrap();
    assert_eq!(es.len(), 280);
    assert_eq!(ps.len(), 412);
    let reference = std::fs::read(std::env::var("DES8917_REF").expect("rig Vulkan reference")).unwrap();
    let radv = if optimal {
        radv_with(&[ash::khr::external_memory_fd::NAME, ash::ext::descriptor_buffer::NAME])
    } else {
        radv()
    };
    let dev = Arc::new(Device::open(radv.minor).expect("shared device"));
    assert!(dev.info.gfx.is_some_and(|g| g.is_gfx12()));
    let code = GpuBuf::new(&dev, 64 << 10, true, false).unwrap();
    code.write(0, &es);
    code.write(es.len() as u64, &[0x00, 0x00, 0x9f, 0xbf].repeat(64));
    code.write(0x2000, &ps);
    code.write(0x2000 + ps.len() as u64, &[0x00, 0x00, 0x9f, 0xbf].repeat(64));
    let ring = GpuBuf::new(&dev, GFX12_RING_BYTES, false, false).unwrap();
    let table = code.va + 0x8000;
    let mut ring_desc = attr_ring_descriptor(ring.va, 0xa80000);
    code.write(0x80a0, &ring_desc.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    ring_desc[1] |= 16 << 16;
    let pixels = 1920 * 540;
    let rt_bytes = pixels * 8;
    assert_eq!(reference.len(), rt_bytes);
    let rt = GpuBuf::new(&dev, rt_bytes as u64 + (64 << 10), false, false).unwrap();
    let sentinel = [0x00u8, 0x3c, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44];
    rt.write(0, &sentinel.repeat(pixels));
    let optimal_colour = optimal.then(|| Optimal8917Colour::new(&radv, &dev));
    let mem = Arc::new(Memfd::new(4 * MB));
    let vm = VmManager::new(dev.clone(), mem.clone(), GUEST).expect("guest VM");
    let inputs: [(u64, &str); 3] = [
        (0x4c7f642a0, "000080bf610b363f00000000000080bf0000803f00000000333337bf610b363f00000000333337bf0000803f00000000333337bf610b363f00000000000080bf0000803f00000000"),
        (0x4c7f642f0, "000000000000000000000000000000000000000000000000"),
        (0x30ec7ff90, "0000803f000000000000000000000000"),
    ];
    let mut mapped = Vec::new();
    for (va, hex) in inputs {
        let page = va & !0xffff;
        let base = if let Some(i) = mapped.iter().position(|&p| p == page) {
            i as u64 * 0x10000
        } else {
            let off = mapped.len() as u64 * 0x10000;
            vm.mapped(page, 0x10000, Some((Section(0), off)), || TicketSet::EMPTY);
            mapped.push(page);
            off
        };
        let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i+2], 16).unwrap()).collect();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mem.cpu.add((base + va - page) as usize), bytes.len()) };
    }
    let es_user = [3354804896, 786436, 3072, 304044, 3354804976, 262148, 3072, 233388,
        ring_desc[0], ring_desc[1], ring_desc[2], ring_desc[3]];
    let ps_user = [247988112, 1048579, 1, 319404];
    let mut q = Queue::new(&dev, QueueId(0), Engine::Gfx).expect("gfx queue");
    let mut packets = ib(&dev);
    let mut guest = reemit::parse_regset(include_str!("data/des-2809-regset15.txt"), 15).unwrap();
    let count = if strip {
        guest.iter_mut().find(|(addr, _)| *addr == 0x30908).unwrap().1 = 6;
        4
    } else {
        6
    };
    let target = ColorTarget { va: optimal_colour.as_ref().map_or(rt.va, |c| c.import.va), width: 1920, height: 540,
        layout: if optimal { ColorLayout::Optimal64Kb } else { ColorLayout::Linear } };
    let es_program = Program { va: code.va, rsrc1: 0x622c_0083, rsrc2: 0x30018, user: es_user.to_vec() };
    let ps_program = Program { va: code.va + 0x2000, rsrc1: 0x022c_0001, rsrc2: 8, user: ps_user.to_vec() };
    let state = preallocated_state(&guest, target, &es_program, &ps_program, es.len() as u32, ps.len() as u32, count).unwrap();
    preamble_gfx12(&mut packets, code.va, table, ring.va);
    state.emit(&mut packets);
    packets.draw_auto(count, 1);
    flush_cb_gfx12(&mut packets);
    let label = rt.va + rt_bytes as u64;
    packets.release(label, Some(1), false, true);
    let extra = optimal_colour.as_ref().map(|c| c.import.kms).into_iter().collect::<Vec<_>>();
    let ticket = vm.with_bo_list_plus(&extra, || {}, |l| q.submit(&mut packets, &[], l)).unwrap().expect("submit");
    assert!(q.wait(ticket.seq, Duration::from_secs(5)).unwrap(), "draw did not complete");
    assert!(dev.new_fault().is_none(), "VM fault: {:?}", dev.new_fault());
    assert_eq!(rt.read_u64(rt_bytes as u64) as u32, 1);
    let optimal_readback = optimal_colour.as_ref().map(|c| c.readback());
    let got = optimal_readback.as_deref().unwrap_or_else(|| unsafe { std::slice::from_raw_parts(rt.cpu, rt_bytes) });
    if let Ok(path) = std::env::var("DES8917_ACTUAL") {
        std::fs::write(path, got).expect("raw result");
    }
    let differs = got.iter().zip(&reference).filter(|(a,b)| a != b).count();
    eprintln!("GFX1201 captured DeS8917: {differs}/{} bytes differ from stock Vulkan", got.len());
    assert_eq!(differs, 0);
}

/// The exact dedicated OPAQUE_FD allocation from the stock 1920x540 RGBA16F
/// capture. Vulkan releases and acquires the external queue family around the
/// isolated native submit; the CPU waits for both queues between APIs.
struct Optimal8917Colour<'a> {
    radv: &'a Radv,
    image: vk::Image,
    memory: vk::DeviceMemory,
    import: backend_amd::queue::ImportedBuf,
    pool: vk::CommandPool,
}

impl<'a> Optimal8917Colour<'a> {
    const EXTENT: vk::Extent3D = vk::Extent3D { width: 1920, height: 540, depth: 1 };
    const BYTES: u64 = 1920 * 540 * 8;

    fn new(radv: &'a Radv, dev: &Arc<Device>) -> Self {
        use ash::{ext, khr};
        let (vkd, inst) = (&radv.device, &radv.instance);
        let handle = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
        let format = vk::Format::R16G16B16A16_SFLOAT;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED |
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
        let image = unsafe { vkd.create_image(&vk::ImageCreateInfo::default().flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D).format(format).extent(Self::EXTENT).mip_levels(1).array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).push_next(&mut external), None) }.unwrap();
        let req = unsafe { vkd.get_image_memory_requirements(image) };
        assert_eq!((req.size, req.alignment), (8847360, 65536));
        let mp = unsafe { inst.get_physical_device_memory_properties(radv.pd) };
        let mt = (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 &&
            mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).unwrap();
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let memory = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size)
            .memory_type_index(mt).push_next(&mut export).push_next(&mut dedicated), None) }.unwrap();
        unsafe { vkd.bind_image_memory(image, memory, 0) }.unwrap();
        let view = unsafe { vkd.create_image_view(&vk::ImageViewCreateInfo::default().image(image)
            .view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(Self::range()), None) }.unwrap();
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        unsafe { inst.get_physical_device_properties2(radv.pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props)) };
        let descriptor = ext::descriptor_buffer::Device::new(inst, vkd);
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
        for (ty, data, len, word6) in [
            (vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorDataEXT { p_sampled_image: &info }, props.sampled_image_descriptor_size, 0x00248000),
            (vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorDataEXT { p_storage_image: &info }, props.storage_image_descriptor_size, 0x00348000),
        ] {
            assert!(matches!(len, 32 | 64));
            let mut bytes = vec![0; len];
            unsafe { descriptor.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(data), &mut bytes) };
            let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
            assert_eq!(words[1] & !0xff, 0xc0720000);
            assert_eq!(&words[2..], &[0x0086c1df, 0x90300fac, 0, 0x00400000, word6, 0]);
            assert_eq!(words[0] & 0xff, 0, "unexpected subresource offset or tile XOR");
            assert!(bytes[32..].iter().all(|&b| b == 0));
        }
        unsafe { vkd.destroy_image_view(view, None) };
        let fd = unsafe { khr::external_memory_fd::Device::new(inst, vkd).get_memory_fd(
            &vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(handle)) }.unwrap();
        let import = backend_amd::queue::ImportedBuf::import(dev, fd).unwrap();
        unsafe { libc::close(fd) };
        assert_eq!(import.size, req.size);
        let pool = unsafe { vkd.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0), None) }.unwrap();
        let target = Self { radv, image, memory, import, pool };
        target.submit(|cb| unsafe {
            target.barrier(cb, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, 0, 0);
            vkd.cmd_clear_color_image(cb, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [1.0, 2.0, 3.0, 4.0] }, &[Self::range()]);
            target.barrier(cb, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL, 0, vk::QUEUE_FAMILY_EXTERNAL);
        });
        target
    }

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
    }

    fn barrier(&self, cb: vk::CommandBuffer, old: vk::ImageLayout, new: vk::ImageLayout, src: u32, dst: u32) {
        let barrier = vk::ImageMemoryBarrier::default().image(self.image).subresource_range(Self::range())
            .old_layout(old).new_layout(new).src_queue_family_index(src).dst_queue_family_index(dst)
            .src_access_mask(if old == vk::ImageLayout::UNDEFINED || src == vk::QUEUE_FAMILY_EXTERNAL { vk::AccessFlags::empty() } else { vk::AccessFlags::MEMORY_WRITE })
            .dst_access_mask(if dst == vk::QUEUE_FAMILY_EXTERNAL { vk::AccessFlags::empty() } else { vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE });
        unsafe { self.radv.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(), &[], &[], &[barrier]) };
    }

    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) {
        let vkd = &self.radv.device;
        unsafe {
            let cb = vkd.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0];
            vkd.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            record(cb);
            vkd.end_command_buffer(cb).unwrap();
            let queue = vkd.get_device_queue(0, 0);
            let cbs = [cb];
            vkd.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
            vkd.queue_wait_idle(queue).unwrap();
            vkd.free_command_buffers(self.pool, &cbs);
        }
    }

    fn readback(&self) -> Vec<u8> {
        let vkd = &self.radv.device;
        let buf = unsafe { vkd.create_buffer(&vk::BufferCreateInfo::default().size(Self::BYTES).usage(vk::BufferUsageFlags::TRANSFER_DST), None) }.unwrap();
        let req = unsafe { vkd.get_buffer_memory_requirements(buf) };
        let mp = unsafe { self.radv.instance.get_physical_device_memory_properties(self.radv.pd) };
        let mt = (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)).unwrap();
        let memory = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) }.unwrap();
        unsafe { vkd.bind_buffer_memory(buf, memory, 0) }.unwrap();
        self.submit(|cb| unsafe {
            self.barrier(cb, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, vk::QUEUE_FAMILY_EXTERNAL, 0);
            self.barrier(cb, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, 0, 0);
            let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)).image_extent(Self::EXTENT);
            vkd.cmd_copy_image_to_buffer(cb, self.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
        });
        unsafe {
            let ptr = vkd.map_memory(memory, 0, Self::BYTES, vk::MemoryMapFlags::empty()).unwrap();
            let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), Self::BYTES as usize).to_vec();
            vkd.unmap_memory(memory);
            vkd.destroy_buffer(buf, None);
            vkd.free_memory(memory, None);
            bytes
        }
    }
}

impl Drop for Optimal8917Colour<'_> {
    fn drop(&mut self) {
        unsafe {
            self.radv.device.destroy_command_pool(self.pool, None);
            self.radv.device.destroy_image(self.image, None);
            self.radv.device.free_memory(self.memory, None);
        }
    }
}

/// The host's own 64KB_R_X equation (gfx1151 shadows of host-rendered targets): RADV fills a
/// 512x256 RGBA8 image with an explicit gfx11 64KB_R_X modifier from a linear pattern (each texel
/// its own x, y); its raw memory, mapped, is detiled with the guest's (gfx10) tables at every pipe
/// count (none matches: reported) and with the host's own GFX11 equation from the device's
/// GB_ADDR_CONFIG, which must give every texel back: how a shadow of a host-rendered surface is
/// read (native_table `shadow`, `reenc::host_tiled`).
#[test]
#[ignore = "GPU: run on the EVO under the GPU lock"]
fn host_64kb_r_x_equation() {
    // (The composite targets are RGBA16F; 2-byte planes too.)
    host_64kb_r_x_case(vk::Format::R8G8B8A8_UINT, 60, 4, 512, 256);
    host_64kb_r_x_case(vk::Format::R16G16B16A16_UINT, 69, 8, 512, 256);
    host_64kb_r_x_case(vk::Format::R8G8_UINT, 18, 2, 256, 256);
}

/// One element size of `host_64kb_r_x_equation`: `guest_format` is the T# format of `fmt`.
fn host_64kb_r_x_case(fmt: vk::Format, guest_format: u32, bpe: usize, w: u32, h: u32) {
    eprintln!("{fmt:?} ({bpe} bytes) {w}x{h}");
    use ash::{ext, khr};
    use backend_amd::native_images::{GuestSurface, GuestTexture};
    let radv = radv_with(&[khr::external_memory_fd::NAME, ext::external_memory_dma_buf::NAME, ext::image_drm_format_modifier::NAME]);
    let (vkd, inst) = (&radv.device, &radv.instance);
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    unsafe { inst.get_physical_device_format_properties2(radv.pd, fmt, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let mut props = vec![vk::DrmFormatModifierPropertiesEXT::default(); list.drm_format_modifier_count as usize];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut props);
    unsafe { inst.get_physical_device_format_properties2(radv.pd, fmt, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let m = props.iter().map(|p| p.drm_format_modifier)
        .find(|&m| m >> 56 == 2 && m & 0xff == 4 && (m >> 8) & 0x1f == 27 && (m >> 13) & 1 == 0)
        .expect("no 64KB_R_X non-DCC gfx11 modifier");
    // (GFX10+ modifiers: PIPE_XOR_BITS at bits 21..23, PACKERS at 27..29.)
    eprintln!("modifier {m:#x}: pipe xor bits {}, packers {}", (m >> 21) & 7, (m >> 27) & 7);
    let mods1 = [m];
    let mut mod_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&mods1);
    let image = unsafe {
        vkd.create_image(&vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 }).mip_levels(1).array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::TRANSFER_DST).push_next(&mut mod_list), None)
    }.expect("modifier image");
    let req = unsafe { vkd.get_image_memory_requirements(image) };
    let mp = unsafe { inst.get_physical_device_memory_properties(radv.pd) };
    let host_visible = |i: u32| mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
    let mem_type = (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && host_visible(i)).expect("host-visible memory for the image");
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let memory = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type).push_next(&mut dedicated), None) }.unwrap();
    unsafe { vkd.bind_image_memory(image, memory, 0) }.unwrap();
    let layout = unsafe { vkd.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, mip_level: 0, array_layer: 0 }) };
    // The linear pattern: each texel its own (x, y): 16-bit lanes x, y (8 bytes), bytes
    // x lo, x hi, y lo, y hi (4), bytes x, y (2: 256 wide).
    let linear: Vec<u8> = (0..h).flat_map(|y| (0..w).flat_map(move |x| {
        let t = [x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8, 0, 0, 0, 0];
        if bpe == 2 { vec![x as u8, y as u8] } else { t[..bpe].to_vec() }
    })).collect();
    let size = linear.len() as u64;
    let buffer = unsafe { vkd.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC), None) }.unwrap();
    let breq = unsafe { vkd.get_buffer_memory_requirements(buffer) };
    let btype = (0..mp.memory_type_count).find(|&i| breq.memory_type_bits & (1 << i) != 0 && host_visible(i)).unwrap();
    let bmem = unsafe { vkd.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(breq.size).memory_type_index(btype), None) }.unwrap();
    unsafe {
        vkd.bind_buffer_memory(buffer, bmem, 0).unwrap();
        let p = vkd.map_memory(bmem, 0, size, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
        std::ptr::copy_nonoverlapping(linear.as_ptr(), p, linear.len());
        vkd.unmap_memory(bmem);
    }
    let pool = unsafe { vkd.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0), None) }.unwrap();
    let vq = unsafe { vkd.get_device_queue(0, 0) };
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    unsafe {
        let cb = vkd.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        vkd.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        let to_dst = vk::ImageMemoryBarrier::default().image(image).subresource_range(range)
            .old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        vkd.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
        let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        vkd.cmd_copy_buffer_to_image(cb, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        // (GENERAL: the copy's writes reach memory for the host read below.)
        let to_general = vk::ImageMemoryBarrier::default().image(image).subresource_range(range)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        vkd.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &[], &[to_general]);
        vkd.end_command_buffer(cb).unwrap();
        let cbs = [cb];
        vkd.queue_submit(vq, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
        vkd.queue_wait_idle(vq).unwrap();
    }
    let raw: Vec<u8> = unsafe {
        let p = vkd.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
        let v = std::slice::from_raw_parts(p.add(layout.offset as usize), (req.size - layout.offset) as usize).to_vec();
        vkd.unmap_memory(memory);
        v
    };
    if let Ok(path) = std::env::var("DS_TEST_RAW_OUT") {
        std::fs::write(path, &raw).unwrap();
    }
    // Guest-encoded T#: RGBA8_UINT (60), 2D, SW 27.
    let words = [0x0400_0000, (guest_format << 20) | ((w - 1) << 30), ((w - 1) >> 2) | ((h - 1) << 14), (9 << 28) | (27 << 20) | 0xfac, 0, 0, 0, 0];
    let mut results = Vec::new();
    for pipes_log2 in 0..=5 {
        let surface = match GuestSurface::plan(GuestTexture::decode(words), Some(pipes_log2)) {
            Ok(s) => s,
            Err(e) => { eprintln!("pipes 2^{pipes_log2}: plan: {e}"); continue }
        };
        let span = (surface.range().end - surface.range().start) as usize;
        if raw.len() < span {
            eprintln!("pipes 2^{pipes_log2}: span {span} > raw {}", raw.len());
            continue;
        }
        let mut out = vec![0u8; linear.len()];
        if let Err(e) = surface.detile_plane(&raw[..span], 0, 0, &mut out, w as usize * bpe) {
            eprintln!("pipes 2^{pipes_log2}: detile: {e}");
            continue;
        }
        let wrong = out.chunks(bpe).zip(linear.chunks(bpe)).filter(|(a, b)| a != b).count();
        eprintln!("pipes 2^{pipes_log2}: {wrong} of {} texels differ", w * h);
        results.push((pipes_log2, wrong));
    }
    unsafe {
        vkd.destroy_buffer(buffer, None);
        vkd.free_memory(bmem, None);
        vkd.destroy_image(image, None);
        vkd.free_memory(memory, None);
        vkd.destroy_command_pool(pool, None);
    }
    // The guest (gfx10) tables match at no pipe count; the host's own GFX11 equation, from the
    // device's GB_ADDR_CONFIG, matches every texel.
    let exact: Vec<u32> = results.iter().filter(|r| r.1 == 0).map(|r| r.0).collect();
    eprintln!("guest tables exact at pipes_log2 {exact:?}");
    let dev = Device::open(radv.minor).expect("shared device");
    let gb = dev.info.gb_addr_config.expect("GB_ADDR_CONFIG readable");
    let host = backend_amd::native_images::Gfx11Swizzle::from_gb_addr_config(gb).expect("tabulated host topology");
    eprintln!("GB_ADDR_CONFIG {gb:#x}: {host:?}");
    let surface = GuestSurface::plan_with(GuestTexture::decode(words), None, Some(host)).unwrap();
    let span = (surface.range().end - surface.range().start) as usize;
    let mut out = vec![0u8; linear.len()];
    surface.detile_plane(&raw[..span], 0, 0, &mut out, w as usize * bpe).unwrap();
    let wrong = out.chunks(bpe).zip(linear.chunks(bpe)).filter(|(a, b)| a != b).count();
    assert_eq!(wrong, 0, "host equation: {wrong} of {} texels differ", w * h);
}
