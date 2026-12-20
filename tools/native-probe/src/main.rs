//! Native AMD engine experiments. `native-probe e1`: same-address guest memory with stock RADV.
mod drm;
mod e2;
mod vk;

use drm::{Bo, Dev, Drm};
use std::ffi::c_void;

const E1_SPV: &[u8] = include_bytes!("../shaders/e1.spv");

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(|s| s.as_str()) {
        Some("e1") => e1(),
        Some("e1-prt") => e1_prt(),
        Some("mixed") if args.len() == 3 => e2::mixed(&args[2]),
        Some("selftest") => selftest(),
        Some("e2") if args.len() >= 3 => e2::run(&args[2], args.get(3).and_then(|x| x.parse().ok()).unwrap_or(21)),
        _ => Err("usage: native-probe e1 | e1-prt | e2 <spec.json> [reps] | mixed <host.bin>".into()),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

pub struct Amd {
    pub drm: Drm,
    pub dev: Dev,
}

/// Linux exposes a DRM-file (client) identifier in fdinfo. Match it to a render
/// fd already opened by Vulkan before creating our own libdrm handle.
fn drm_client(fd: i32) -> Option<u64> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{fd}")).ok()?;
    info.lines().find_map(|line| line.strip_prefix("drm-client-id:").and_then(|v| v.trim().parse().ok()))
}

fn existing_render_clients(node: &str) -> Vec<u64> {
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else { return Vec::new() };
    fds.flatten().filter_map(|entry| {
        if std::fs::read_link(entry.path()).ok()?.as_os_str() != std::ffi::OsStr::new(node) {
            return None;
        }
        drm_client(entry.file_name().to_str()?.parse().ok()?)
    }).collect()
}

impl Amd {
    /// Opens the render node and initialises libdrm_amdgpu. Call after the Vulkan device exists, so
    /// libdrm hands back RADV's device (same drm_file, same GPU VM).
    pub fn open(render_minor: i64) -> Result<(Amd, i32, i32), String> {
        let drm = Drm::load()?;
        let node_path = format!("/dev/dri/renderD{render_minor}");
        let previous = existing_render_clients(&node_path);
        let node = std::ffi::CString::new(node_path).unwrap();
        let fd = unsafe { libc::open(node.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(format!("open renderD{render_minor}: {}", std::io::Error::last_os_error()));
        }
        let (mut maj, mut min, mut dev) = (0u32, 0u32, std::ptr::null_mut());
        let r = unsafe { (drm.amdgpu_device_initialize)(fd, &mut maj, &mut min, &mut dev) };
        if r != 0 {
            return Err(format!("amdgpu_device_initialize {r}"));
        }
        let devfd = unsafe { (drm.amdgpu_device_get_fd)(dev) };
        if let Some(client) = drm_client(devfd).filter(|_| !previous.is_empty()) {
            if !previous.contains(&client) {
                return Err("libdrm's DRM client id differs from RADV's; shared GPU VM unverified".into());
            }
            println!("shared DRM client verified: {client}");
        } else if devfd == fd {
            return Err("libdrm did not deduplicate to RADV's device; shared GPU VM unverified".into());
        } else {
            println!("DRM client id unavailable; shared VM must be confirmed with E1 BDA probe");
        }
        Ok((Amd { drm, dev }, fd, devfd))
    }

    pub fn alloc(&self, size: u64, domain: u32, flags: u64) -> Result<(Bo, *mut u8), String> {
        let mut req = drm::BoAllocRequest { alloc_size: size, phys_alignment: 65536, preferred_heap: domain, flags };
        let mut bo = std::ptr::null_mut();
        let r = unsafe { (self.drm.amdgpu_bo_alloc)(self.dev, &mut req, &mut bo) };
        if r != 0 {
            return Err(format!("amdgpu_bo_alloc {r}"));
        }
        let mut cpu: *mut c_void = std::ptr::null_mut();
        if flags & drm::CREATE_NO_CPU_ACCESS == 0 {
            let r = unsafe { (self.drm.amdgpu_bo_cpu_map)(bo, &mut cpu) };
            if r != 0 {
                return Err(format!("amdgpu_bo_cpu_map {r}"));
            }
        }
        Ok((bo, cpu as *mut u8))
    }

    pub fn map(&self, bo: Bo, offset: u64, size: u64, va: u64, flags: u64) -> Result<(), String> {
        let r = unsafe { (self.drm.amdgpu_bo_va_op_raw)(self.dev, bo, offset, size, va, flags, drm::VA_OP_MAP) };
        if r != 0 { Err(format!("va map {va:#x} size {size:#x}: {r}")) } else { Ok(()) }
    }

    pub fn unmap(&self, bo: Bo, offset: u64, size: u64, va: u64) -> Result<(), String> {
        let r = unsafe { (self.drm.amdgpu_bo_va_op_raw)(self.dev, bo, offset, size, va, 0, drm::VA_OP_UNMAP) };
        if r != 0 { Err(format!("va unmap {va:#x}: {r}")) } else { Ok(()) }
    }

    pub fn fault(&self) -> Option<drm::GpuvmFault> {
        drm::last_fault(&self.drm, self.dev)
    }
}

const RW: u64 = drm::PAGE_READABLE | drm::PAGE_WRITEABLE;
const SZ: u64 = 2 << 20;
const HALF: u64 = 1 << 20;
const N: u32 = (HALF / 4) as u32;

struct E1 {
    gpu: vk::Gpu,
    k: vk::Kernel,
    amd: Amd,
    results: Vec<(String, bool, String)>,
    seed: u32,
}

impl E1 {
    /// One dispatch: reads src (through `src_va`), writes dst (through `dst_va`) and writes back src.
    /// The CPU fills and checks through its own pointers.
    fn case(&mut self, name: &str, src_va: u64, dst_va: u64, src_cpu: *mut u32, dst_cpu: *mut u32, n: u32) -> Result<(), String> {
        self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let seed = self.seed;
        let (src, dst) = unsafe { (std::slice::from_raw_parts_mut(src_cpu, n as usize), std::slice::from_raw_parts_mut(dst_cpu, n as usize)) };
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(2654435761) ^ seed;
        }
        dst.fill(0);
        let before = self.amd.fault();
        let mut push = Vec::new();
        push.extend_from_slice(&src_va.to_le_bytes());
        push.extend_from_slice(&dst_va.to_le_bytes());
        push.extend_from_slice(&n.to_le_bytes());
        push.extend_from_slice(&3u32.to_le_bytes());
        let res = self.gpu.dispatch(&self.k, &push, n.div_ceil(64), 1);
        let after = self.amd.fault();
        let (ok, detail) = match res {
            Err(e) => (false, format!("vulkan: {e}")),
            Ok(ns) => {
                let mut bad = 0usize;
                let mut first = String::new();
                for i in 0..n as usize {
                    let x = (i as u32).wrapping_mul(2654435761) ^ seed;
                    let (wd, ws) = (x.wrapping_mul(3).wrapping_add(i as u32), x ^ 0xA5A5_A5A5);
                    if dst[i] != wd || src[i] != ws {
                        if bad == 0 {
                            first = format!(" first bad [{i}] dst {:#x} want {wd:#x} src {:#x} want {ws:#x}", dst[i], src[i]);
                        }
                        bad += 1;
                    }
                }
                let fault_new = after.is_some() && after != before;
                let fstr = match after {
                    Some(a) if fault_new => format!(" NEW VM FAULT addr {:#x} status {:#x} hub {}", a.addr, a.status, a.vmhub),
                    Some(_) => " no new VM fault".into(),
                    None => " (fault query unsupported)".into(),
                };
                (bad == 0 && !fault_new, format!("{n} words, {bad} wrong, {:.1} us{fstr}{first}", ns / 1000.0))
            }
        };
        println!("{} {name}: {detail}", if ok { "PASS" } else { "FAIL" });
        self.results.push((name.into(), ok, detail.clone()));
        if ok { Ok(()) } else { Err(format!("{name}: {detail}")) }
    }

    /// Allocates a BO, maps all of it at `va`, runs the case src = first half, dst = second half.
    fn bo_case(&mut self, name: &str, domain: u32, flags: u64, va: u64) -> Result<(), String> {
        let (bo, cpu) = self.amd.alloc(SZ, domain, flags)?;
        self.amd.map(bo, 0, SZ, va, RW)?;
        self.case(name, va, va + HALF, cpu as *mut u32, unsafe { cpu.add(HALF as usize) } as *mut u32, N)?;
        self.amd.unmap(bo, 0, SZ, va)?;
        unsafe { (self.amd.drm.amdgpu_bo_free)(bo) };
        Ok(())
    }
}

fn udmabuf(size: u64) -> Result<(i32, i32, *mut u8), String> {
    unsafe {
        let memfd = libc::memfd_create(c"guest".as_ptr(), libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC);
        if memfd < 0 || libc::ftruncate(memfd, size as i64) != 0 {
            return Err("memfd".into());
        }
        libc::fcntl(memfd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK);
        let cpu = libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, memfd, 0);
        if cpu == libc::MAP_FAILED {
            return Err("mmap memfd".into());
        }
        let u = libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
        if u < 0 {
            return Err("open /dev/udmabuf".into());
        }
        #[repr(C)]
        struct Create {
            memfd: u32,
            flags: u32,
            offset: u64,
            size: u64,
        }
        let c = Create { memfd: memfd as u32, flags: 1, offset: 0, size };
        let dbuf = libc::ioctl(u, 0x4018_7542, &c);
        libc::close(u);
        if dbuf < 0 {
            return Err(format!("UDMABUF_CREATE: {}", std::io::Error::last_os_error()));
        }
        Ok((memfd, dbuf, cpu as *mut u8))
    }
}

fn e1() -> Result<(), String> {
    let gpu = vk::Gpu::new()?;
    println!("device: {} / {}", gpu.name, gpu.driver);
    let radv_va = gpu.radv_buffer_va(1 << 20)?;
    let k = gpu.kernel(E1_SPV, 24)?;
    let (amd, myfd, devfd) = Amd::open(gpu.render_minor)?;
    println!("RADV buffer device address: {radv_va:#x} (high half: {})", radv_va >= 0xffff_8000_0000_0000);
    println!("libdrm device fd {devfd} (ours was {myfd}: {})", if devfd != myfd { "deduplicated to RADV's drm_file, same VM" } else { "NOT deduplicated" });
    println!("initial VM fault record: {:?}", amd.fault());
    let mut t = E1 { gpu, k, amd, results: Vec::new(), seed: 1 };

    let only_udma = std::env::var("E1_ONLY").ok().as_deref() == Some("udmabuf");
    if !only_udma {
    // 1. Plain BOs at the PS5's mmap base, not in any RADV BO list.
    t.bo_case("gtt plain @0x10_0000_0000", drm::DOMAIN_GTT, 0, 0x10_0000_0000)?;
    t.bo_case("gtt ALWAYS_VALID @0x10_0040_0000", drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID, 0x10_0040_0000)?;
    t.bo_case("gtt USWC ALWAYS_VALID @0x10_0080_0000", drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID | drm::CREATE_CPU_GTT_USWC, 0x10_0080_0000)?;
    t.bo_case("vram plain @0x10_0100_0000", drm::DOMAIN_VRAM, drm::CREATE_CPU_ACCESS_REQUIRED, 0x10_0100_0000)?;
    t.bo_case(
        "vram ALWAYS_VALID @0x10_0140_0000",
        drm::DOMAIN_VRAM,
        drm::CREATE_CPU_ACCESS_REQUIRED | drm::CREATE_VM_ALWAYS_VALID,
        0x10_0140_0000,
    )?;

    // 2. Alignment: 64 KiB-aligned (not 2 MiB) and only 4 KiB-aligned VAs.
    t.bo_case("vram ALWAYS_VALID 64KiB-aligned @0x10_0201_0000", drm::DOMAIN_VRAM, drm::CREATE_CPU_ACCESS_REQUIRED | drm::CREATE_VM_ALWAYS_VALID, 0x10_0201_0000)?;
    t.bo_case("gtt ALWAYS_VALID 4KiB-aligned @0x10_0300_3000", drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID, 0x10_0300_3000)?;
    {
        // A partial map: BO offset 64 KiB, 1 MiB long, at a 4 KiB-aligned VA.
        let (bo, cpu) = t.amd.alloc(SZ, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
        let va = 0x10_0400_1000;
        t.amd.map(bo, 0x1_0000, HALF, va, RW)?;
        let n = (HALF / 8) as u32;
        let base = unsafe { cpu.add(0x1_0000) };
        t.case("partial map (bo offset 64KiB) @0x10_0400_1000", va, va + HALF / 2, base as *mut u32, unsafe { base.add((HALF / 2) as usize) } as *mut u32, n)?;
        t.amd.unmap(bo, 0x1_0000, HALF, va)?;
        unsafe { (t.amd.drm.amdgpu_bo_free)(bo) };
    }

    // 3. Guest-range extremes: GUEST_BASE, INTERNAL_BASE, an alias-view slot, just below the hole.
    for va in [0x3_0000_0000u64, 0x7f0_0000_0000, 0x1800_0000_0000, 0x7fff_f000_0000] {
        t.bo_case(&format!("gtt ALWAYS_VALID @{va:#x}"), drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID, va)?;
    }

    // 4. Double map: one BO at two VAs (guest aliasing); write through one, read through the other.
    {
        let (bo, cpu) = t.amd.alloc(SZ, drm::DOMAIN_VRAM, drm::CREATE_CPU_ACCESS_REQUIRED | drm::CREATE_VM_ALWAYS_VALID)?;
        let (a, b) = (0x10_0500_0000u64, 0x810_0500_0000u64);
        t.amd.map(bo, 0, SZ, a, RW)?;
        t.amd.map(bo, 0, SZ, b, RW)?;
        let (s, d) = (cpu as *mut u32, unsafe { cpu.add(HALF as usize) } as *mut u32);
        t.case("double map: src via A, dst via B", a, b + HALF, s, d, N)?;
        t.case("double map: src via B, dst via A", b, a + HALF, s, d, N)?;
        // Same dispatch, reading through A what it wrote through B is racy across lanes; instead
        // write via B then check a second dispatch's read via A sees it (the previous case's src
        // write-back went through B, its result is in `s`, which this case re-fills). Covered above.
        t.amd.unmap(bo, 0, SZ, a)?;
        t.amd.unmap(bo, 0, SZ, b)?;
        unsafe { (t.amd.drm.amdgpu_bo_free)(bo) };
    }

    // 5. A VA range reserved through libdrm's allocator at a required base.
    {
        let want = 0x10_2000_0000u64;
        let (mut got, mut h) = (0u64, std::ptr::null_mut());
        let r = unsafe { (t.amd.drm.amdgpu_va_range_alloc)(t.amd.dev, 0, 16 << 20, 1 << 16, want, &mut got, &mut h, 0) };
        let (mut got2, mut h2) = (0u64, std::ptr::null_mut());
        let r2 = unsafe { (t.amd.drm.amdgpu_va_range_alloc)(t.amd.dev, 0, 1 << 20, 1 << 16, want, &mut got2, &mut h2, 0) };
        println!("va_range_alloc(base_required {want:#x}) = {r}, got {got:#x}; again at the same base = {r2}, got {got2:#x}");
        let ok = r == 0 && got == want && (r2 != 0 || got2 != want);
        t.results.push(("va_range_alloc base_required".into(), ok, format!("r={r} got={got:#x}, second r={r2} got={got2:#x}")));
        if r == 0 {
            t.bo_case(&format!("gtt ALWAYS_VALID in reserved range @{got:#x}"), drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID, got)?;
            unsafe { (t.amd.drm.amdgpu_va_range_free)(h) };
        }
        if r2 == 0 {
            unsafe { (t.amd.drm.amdgpu_va_range_free)(h2) };
        }
    }

    }
    // 6. Guest memory as a memfd (today's runtime backing) through udmabuf, imported by libdrm only.
    {
        // Measured 2026-12-20: a libdrm-only import is not resident for RADV's submissions (it is in
        // no BO list and imports cannot be ALWAYS_VALID): the dispatch page-faults at the mapping and
        // the kernel resets the ring. Off by default (E1_UDMA_LIBDRM_ONLY=1 runs it).
        if std::env::var("E1_UDMA_LIBDRM_ONLY").ok().as_deref() == Some("1") {
        eprintln!("step: udmabuf create");
            let (memfd, dbuf, cpu) = udmabuf(SZ)?;
            eprintln!("step: amdgpu_bo_import");
            let mut res = drm::BoImportResult { buf_handle: std::ptr::null_mut(), alloc_size: 0 };
            let r = unsafe { (t.amd.drm.amdgpu_bo_import)(t.amd.dev, drm::HANDLE_DMA_BUF_FD, dbuf as u32, &mut res) };
            if r != 0 {
                return Err(format!("amdgpu_bo_import udmabuf {r}"));
            }
            let va = 0x10_0600_0000u64;
            t.amd.map(res.buf_handle, 0, SZ, va, RW)?;
            eprintln!("step: dispatch");
            t.case("udmabuf(memfd) libdrm import @0x10_0600_0000", va, va + HALF, cpu as *mut u32, unsafe { cpu.add(HALF as usize) } as *mut u32, N)?;
            t.amd.unmap(res.buf_handle, 0, SZ, va)?;
            unsafe {
                (t.amd.drm.amdgpu_bo_free)(res.buf_handle);
                libc::close(dbuf);
            }
        } else {
            println!("FAIL (known, skipped) udmabuf(memfd) libdrm-only import: not resident for RADV's submits (page fault, ring reset)");
        }
        // 7. The same, with the dma-buf also imported into Vulkan first (RADV's BO list holds it);
        //    libdrm's import then returns RADV's amdgpu_bo.
        let (memfd2, dbuf2, cpu2) = udmabuf(SZ)?;
        let vkfd = unsafe { libc::dup(dbuf2) };
        let _mem = t.gpu.import_dmabuf(vkfd, SZ)?;
        let mut res2 = drm::BoImportResult { buf_handle: std::ptr::null_mut(), alloc_size: 0 };
        let r = unsafe { (t.amd.drm.amdgpu_bo_import)(t.amd.dev, drm::HANDLE_DMA_BUF_FD, dbuf2 as u32, &mut res2) };
        if r != 0 {
            return Err(format!("amdgpu_bo_import udmabuf (vk) {r}"));
        }
        let mut gem = 0u32;
        unsafe { (t.amd.drm.amdgpu_bo_export)(res2.buf_handle, drm::HANDLE_KMS, &mut gem) };
        let va = 0x10_0700_0000u64;
        t.amd.map(res2.buf_handle, 0, SZ, va, RW)?;
        t.case(&format!("udmabuf(memfd) Vulkan+libdrm import (gem {gem}) @0x10_0700_0000"), va, va + HALF, cpu2 as *mut u32, unsafe { cpu2.add(HALF as usize) } as *mut u32, N)?;
        t.amd.unmap(res2.buf_handle, 0, SZ, va)?;
        unsafe {
            // (the libdrm-only case closes its own memfd)
            libc::close(memfd2);
        }
    }

    // 8. Guest code page: a BO mapped readable+executable at a guest code address (for E2).
    {
        let (bo, _cpu) = t.amd.alloc(SZ, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
        let r = t.amd.map(bo, 0, SZ, 0x8_0000_0000, drm::PAGE_READABLE | drm::PAGE_EXECUTABLE);
        println!("exec map @0x8_0000_0000 (MODULE_BASE): {r:?}");
        t.results.push(("exec map at MODULE_BASE".into(), r.is_ok(), format!("{r:?}")));
        let _ = t.amd.unmap(bo, 0, SZ, 0x8_0000_0000);
    }

    let fails = t.results.iter().filter(|r| !r.1).count();
    println!("final VM fault record: {:?}", t.amd.fault());
    println!("E1 {}: {} cases, {} failed", if fails == 0 { "PASS" } else { "FAIL" }, t.results.len(), fails);
    if fails == 0 { Ok(()) } else { Err(format!("{fails} E1 cases failed")) }
}

/// Sparse/null GPU VA followed by two REPLACE operations. A PRT read supplies zero,
/// its store is discarded, and a later physical map at that VA must be visible to RADV.
fn e1_prt() -> Result<(), String> {
    let gpu = vk::Gpu::new()?;
    println!("device: {} / {}", gpu.name, gpu.driver);
    let k = gpu.kernel(E1_SPV, 24)?;
    let (amd, _, _) = Amd::open(gpu.render_minor)?;
    let mut t = E1 { gpu, k, amd, results: Vec::new(), seed: 1 };
    let (source, dest) = (0x10_0900_0000u64, 0x10_0901_0000u64);
    let size = 0x10000;
    let words = (size / 4) as u32;
    let (dst_bo, dst_cpu) = t.amd.alloc(size, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
    t.amd.map(dst_bo, 0, size, dest, RW)?;
    let (src_bo, src_cpu) = t.amd.alloc(size, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
    let (null, va_op) = (std::ptr::null_mut(), t.amd.drm.amdgpu_bo_va_op_raw);
    let dev = t.amd.dev;
    let map = |bo: Bo, flags, op| {
        let r = unsafe { va_op(dev, bo, 0, size, source, flags, op) };
        if r == 0 { Ok(()) } else { Err(format!("PRT VA op {op} failed: {r}")) }
    };
    let prt_case = |name: &str, t: &E1| -> Result<(), String> {
        let output = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u32, words as usize) };
        output.fill(u32::MAX);
        let fault = t.amd.fault();
        let mut push = Vec::new();
        push.extend_from_slice(&source.to_le_bytes());
        push.extend_from_slice(&dest.to_le_bytes());
        push.extend_from_slice(&words.to_le_bytes());
        push.extend_from_slice(&3u32.to_le_bytes());
        t.gpu.dispatch(&t.k, &push, words.div_ceil(64), 1)?;
        let after = t.amd.fault();
        if after.is_some() && after != fault {
            return Err(format!("{name}: new VM fault {after:?}"));
        }
        if let Some((i, value)) = output.iter().enumerate().find(|(i, x)| **x != *i as u32) {
            return Err(format!("{name}: expected zero read at word {i}, output {value:#x}"));
        }
        println!("PASS {name}: {words} PRT reads returned zero, no new VM fault");
        Ok(())
    };
    map(null, drm::PAGE_PRT, drm::VA_OP_MAP)?;
    prt_case("null page", &t)?;
    // The preceding shader wrote to every PRT word. A second read must still get zero.
    prt_case("null page after discarded writes", &t)?;
    map(src_bo, RW, drm::VA_OP_REPLACE)?;
    t.case("PRT replaced by physical BO", source, dest, src_cpu as *mut u32, dst_cpu as *mut u32, words)?;
    map(null, drm::PAGE_PRT, drm::VA_OP_REPLACE)?;
    prt_case("physical BO replaced by PRT", &t)?;
    map(null, 0, drm::VA_OP_CLEAR)?;
    t.amd.unmap(dst_bo, 0, size, dest)?;
    unsafe {
        (t.amd.drm.amdgpu_bo_free)(src_bo);
        (t.amd.drm.amdgpu_bo_free)(dst_bo);
    }
    println!("E1 PRT PASS");
    Ok(())
}

/// CPU-only checks of helpers the E2 reference (rdna::emu) gained here.
fn selftest() -> Result<(), String> {
    use rdna::emu::{f32_to_half, f64_to_half, half_to_f32};
    for h in 0u16..0x7C00 {
        for s in [0u16, 0x8000] {
            let x = half_to_f32(h | s) as f64;
            if f64_to_half(x) != h | s {
                return Err(format!("f64_to_half({x}) {:#x} != {:#x}", f64_to_half(x), h | s));
            }
            let mid = (x + half_to_f32((h + 1) | s) as f64) / 2.0;
            if f64_to_half(mid) != f32_to_half(mid as f32) {
                return Err(format!("mid {h:#x}: {:#x} vs f32 path {:#x}", f64_to_half(mid), f32_to_half(mid as f32)));
            }
        }
    }
    if f64_to_half(65520.0) != 0x7C00 || f64_to_half(65519.0) != 0x7BFF {
        return Err("overflow edge".into());
    }
    println!("selftest PASS: f64_to_half on all f16 values and midpoints");
    Ok(())
}
