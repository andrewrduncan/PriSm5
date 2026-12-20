//! spec_run <spec.json> <reference.bin> [reps]: one E2 dispatch spec (native-probe's format:
//! seeded regions, guest/host descriptor patches, host code from the ACO lift) through
//! backend-amd's own path: the regions live in a memfd section mapped at their guest addresses
//! by the VM manager (udmabuf chunk imports, va maps, BO list), the dispatch is emitted by the
//! PM4 module and submitted on a backend queue. Every byte outside the patched descriptor and
//! code ranges is compared with a validated reference dump (native-probe E2_DUMP of a passing
//! run, or the Vulkan path's .vk.bin with its .meta identity). GPU time from CP timestamps.
//! Run on the host under `flock /data/games/gpu.lock`. Env: E2_SMALL / E2_SMALL_MAX as the probe.
#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(e) = linux::run() {
        println!("spec_run FAIL: {e}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use ash::vk;
    use backend_amd::device::Device;
    use backend_amd::pm4::{Dispatch, Ib};
    use backend_amd::queue::{Engine, GpuBuf, Queue};
    use backend_amd::sync::{QueueId, TicketSet};
    use backend_amd::vm::kernel::SectionFiles;
    use backend_amd::vm::table::Section;
    use backend_amd::vm::VmManager;
    use serde::Deserialize;
    use std::os::fd::RawFd;
    use std::sync::Arc;
    use std::time::Duration;

    #[derive(Deserialize)]
    struct Region {
        va: u64,
        size: u64,
        kind: String,
    }
    #[derive(Deserialize)]
    struct Patch {
        va: u64,
        host: Vec<u32>,
        guest: Vec<u32>,
    }
    #[derive(Deserialize)]
    struct Spec {
        code_va: u64,
        host_code: String,
        guest_code: String,
        rsrc1: u32,
        rsrc2: u32,
        host_vgprs: u32,
        user: Vec<u32>,
        groups: [u32; 3],
        threads: [u32; 3],
        initiator: u32,
        regions: Vec<Region>,
        patches: Vec<Patch>,
    }

    fn unhex(s: &str) -> Result<Vec<u8>, String> {
        if s.len() % 2 != 0 {
            return Err("odd hex".into());
        }
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string())).collect()
    }

    // Same seeding as native-probe's e2.rs (fill_region / small_regions), so inputs are identical.
    fn small_regions() -> (Vec<u64>, u32) {
        let v = std::env::var("E2_SMALL").unwrap_or_default();
        let m = std::env::var("E2_SMALL_MAX").ok().and_then(|x| x.parse().ok()).unwrap_or(16);
        (v.split(',').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect(), m)
    }
    fn fill_region(buf: &mut [u8], seed: u64, va: u64) {
        let mut x = seed | 1;
        for c in buf.chunks_mut(4) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let w = (x as u32).to_le_bytes();
            c.copy_from_slice(&w[..c.len()]);
        }
        let (small, max) = small_regions();
        if small.contains(&va) {
            for b in buf.iter_mut() {
                *b = 1 + (*b as u32 % max) as u8;
            }
        }
    }

    fn seed_region(buf: &mut [u8], region: &Region, index: usize) {
        match region.kind.as_str() {
            "code" | "zero" => buf.fill(0),
            "constant" => {
                for word in buf.chunks_exact_mut(4) {
                    word.copy_from_slice(&1u32.to_le_bytes());
                }
            }
            _ => fill_region(buf, 0x9E37_79B9_7F4A_7C15 ^ (index as u64 + 1).wrapping_mul(0x1000_0001), region.va),
        }
    }

    struct Memfd {
        fd: RawFd,
        size: u64,
        cpu: *mut u8,
    }
    unsafe impl Send for Memfd {}
    unsafe impl Sync for Memfd {}
    impl SectionFiles for Memfd {
        fn fd(&self, sec: Section) -> Option<RawFd> {
            (sec == Section(0)).then_some(self.fd)
        }
        fn size(&self, _: Section) -> u64 {
            self.size
        }
    }
    impl Memfd {
        fn new(size: u64) -> Result<Memfd, String> {
            unsafe {
                let fd = libc::memfd_create(c"spec-run".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING);
                if fd < 0 || libc::ftruncate(fd, size as i64) != 0 || libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) != 0 {
                    return Err("memfd".into());
                }
                let p = libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
                if p == libc::MAP_FAILED {
                    return Err("memfd mmap".into());
                }
                Ok(Memfd { fd, size, cpu: p as *mut u8 })
            }
        }
        // Shared memory the GPU writes too: a view, not an exclusive borrow (single-threaded tool).
        #[allow(clippy::mut_from_ref)]
        fn slice(&self, off: u64, len: u64) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.cpu.add(off as usize), len as usize) }
        }
    }

    struct Radv {
        instance: ash::Instance,
        device: ash::Device,
        minor: i64,
        ts_period: f32,
        _entry: ash::Entry,
    }
    impl Drop for Radv {
        fn drop(&mut self) {
            unsafe {
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
    fn radv() -> Result<Radv, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| e.to_string())?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.map_err(|e| e.to_string())?;
        for pd in unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())? {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
            if props.vendor_id != 0x1002 || drm.has_render == 0 {
                continue;
            }
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
            let device = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None) }.map_err(|e| e.to_string())?;
            println!("device: {}", props.device_name_as_c_str().unwrap().to_string_lossy());
            return Ok(Radv { instance, device, minor: drm.render_minor, ts_period: props.limits.timestamp_period, _entry: entry });
        }
        Err("no AMD Vulkan device".into())
    }

    const GUEST: (u64, u64) = (0x3_0000_0000, 0x800_0000_0000);

    pub fn run() -> Result<(), String> {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 3 {
            return Err("usage: spec_run <spec.json> <reference.bin> [reps]".into());
        }
        let spec: Spec = serde_json::from_str(&std::fs::read_to_string(&args[1]).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let reps: usize = args.get(3).and_then(|r| r.parse().ok()).unwrap_or(21);
        let host_code = unhex(&spec.host_code)?;
        let guest_code = unhex(&spec.guest_code)?;
        if spec.regions.iter().any(|r| r.kind == "prt") {
            return Err("PRT regions are not handled by spec_run yet".into());
        }
        let reference = std::fs::read(&args[2]).map_err(|e| format!("{}: {e}", args[2]))?;

        let radv = radv()?;
        let dev = Arc::new(Device::open(radv.minor)?);
        let gfx = dev.info.gfx.ok_or("unknown gfx level")?;
        println!("gfx {gfx:?}, DRM client {:?} (shared with RADV)", dev.info.client);

        // 1. Guest memory: every region at a section offset, mapped at its guest VA by the VM
        //    manager. The code region is executable and backend-owned (the code window's role).
        let mut offs = Vec::new();
        let mut total = 0u64;
        for r in &spec.regions {
            offs.push(total);
            total += r.size.next_multiple_of(1 << 16);
        }
        let mem = Arc::new(Memfd::new(total.max(1 << 16))?);
        let vm = VmManager::new(dev.clone(), mem.clone(), GUEST)?;
        let mut code_buf = None;
        for (i, r) in spec.regions.iter().enumerate() {
            if r.kind == "code" {
                let b = GpuBuf::at(&dev, r.va, r.size, true)?;
                code_buf = Some((r.va, b));
                continue;
            }
            let s = mem.slice(offs[i], r.size);
            seed_region(s, r, i);
            let unbacked = vm.mapped(r.va, r.size, Some((Section(0), offs[i])), || TicketSet::EMPTY);
            if unbacked != 0 {
                return Err(format!("region {:#x}: {unbacked} bytes could not be mapped", r.va));
            }
        }
        let (code_base, code) = code_buf.ok_or("no code region")?;
        // Initial bytes (guest descriptors, as the reference's identity has them), then host patches.
        let mut skip: Vec<(u64, u64)> = Vec::new();
        let locate = |va: u64, len: u64| -> Option<(usize, u64)> {
            spec.regions.iter().enumerate().find(|(_, r)| r.kind != "code" && va >= r.va && va + len <= r.va + r.size).map(|(i, r)| (i, offs[i] + (va - r.va)))
        };
        for p in &spec.patches {
            let hb: Vec<u8> = p.host.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (_, off) = locate(p.va, hb.len() as u64).ok_or(format!("patch {:#x} outside data regions", p.va))?;
            debug_assert_eq!(p.guest.len(), p.host.len());
            mem.slice(off, hb.len() as u64).copy_from_slice(&hb);
            skip.push((p.va, hb.len() as u64));
        }
        code.write(spec.code_va - code_base, &host_code);
        skip.push((spec.code_va, host_code.len().max(guest_code.len()) as u64));
        // The "before" image of every compared byte (the seeded fill).
        let before: Vec<Vec<u8>> = spec
            .regions
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let mut b = vec![0u8; r.size as usize];
                seed_region(&mut b, r, i);
                b
            })
            .collect();

        // 2. The dispatch, between two bottom-of-pipe timestamps.
        let notes = GpuBuf::new(&dev, 4096, false, false)?;
        let mut q = Queue::new(&dev, QueueId(0), Engine::Compute { ring: 0 })?;
        let vgprs = spec.host_vgprs.max(1);
        let granule = if spec.initiator & 0x8000 != 0 { 8 } else { 4 };
        let rsrc1 = (spec.rsrc1 & !0x3f) | ((spec.rsrc1 & 0x3f).max((vgprs - 1) / granule));
        let d = Dispatch {
            code_va: spec.code_va,
            rsrc1,
            rsrc2: spec.rsrc2,
            rsrc3: 0,
            threads: spec.threads,
            groups: spec.groups,
            tmpring: 0,
            user: spec.user.clone(),
            initiator: spec.initiator,
        };
        let gfx12 = gfx.is_gfx12();
        let submit = |q: &mut Queue| -> Result<f64, String> {
            notes.write(0, &[0u8; 24]);
            let mut b = Ib::new(gfx12);
            b.acquire_inv();
            b.release(notes.va, None, false, false);
            b.dispatch(&d);
            b.release(notes.va + 8, None, false, false);
            b.release(notes.va + 16, Some(1), false, true);
            let t = vm.with_bo_list(|| {}, |l| q.submit(&mut b, &[], l))?.map_err(|e| format!("{e:?}"))?;
            if !q.wait(t.seq, Duration::from_secs(10)).map_err(|e| format!("{e:?}"))? {
                return Err("dispatch did not complete in 10 s".into());
            }
            if let Some(f) = dev.new_fault() {
                return Err(format!("VM fault {f:?}"));
            }
            let (t0, t1, done) = (notes.read_u64(0), notes.read_u64(8), notes.read_u64(16));
            if done == 0 || t0 == 0 || t1 < t0 {
                return Err("timestamps missing or unordered".into());
            }
            Ok((t1 - t0) as f64 * radv.ts_period as f64 / 1000.0)
        };
        let first = submit(&mut q)?;

        // 3. Compare with the reference (region headers in spec order, then bytes).
        let mut rest = &reference[..];
        let (mut changed, mut differ, mut first_diff) = (0u64, 0u64, String::new());
        for (i, r) in spec.regions.iter().enumerate() {
            let head = rest.get(..16).ok_or("reference truncated")?;
            let (va, size) = (u64::from_le_bytes(head[..8].try_into().unwrap()), u64::from_le_bytes(head[8..].try_into().unwrap()));
            if va != r.va || size != r.size {
                return Err(format!("reference region {va:#x}+{size:#x}, spec {:#x}+{:#x}", r.va, r.size));
            }
            let want = &rest[16..16 + size as usize];
            rest = &rest[16 + size as usize..];
            if r.kind == "code" {
                continue;
            }
            let got = mem.slice(offs[i], r.size);
            for k in 0..size as usize {
                let a = r.va + k as u64;
                if skip.iter().any(|&(s, l)| a >= s && a < s + l) {
                    continue;
                }
                changed += u64::from(want[k] != before[i][k]);
                if got[k] != want[k] {
                    if differ == 0 {
                        first_diff = format!(" (first at {a:#x}: native {:#04x} reference {:#04x} initial {:#04x})", got[k], want[k], before[i][k]);
                    }
                    differ += 1;
                }
            }
        }
        if !rest.is_empty() {
            return Err("reference has trailing bytes".into());
        }
        println!("backend-amd: first run {first:.1} us; reference changed {changed} bytes; {differ} bytes differ{first_diff}; no VM fault");
        if differ != 0 || changed == 0 {
            return Err(if changed == 0 { "the reference changed nothing: unchecked".into() } else { format!("{differ} bytes differ") });
        }
        let mut t: Vec<f64> = (0..reps).map(|_| submit(&mut q)).collect::<Result<_, _>>()?;
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if let (Some(lo), Some(hi)) = (t.first(), t.last()) {
            println!("backend-amd GPU time over {reps} submissions: median {:.1} us, min {lo:.1} us, max {hi:.1} us", t[t.len() / 2]);
        }
        let mut s = String::new();
        vm.status(&mut s);
        println!("{s}");
        println!("spec_run PASS");
        drop((q, vm, code, notes));
        Ok(())
    }
}
