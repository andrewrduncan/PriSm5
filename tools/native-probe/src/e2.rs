//! E2: one captured guest compute program, re-encoded for the host, dispatched directly with
//! `amdgpu_cs_submit_raw2` on our own context in RADV's VM, its guest memory at the guest's own
//! GPU addresses; the bytes it writes compared with `rdna::emu` on the same inputs; GPU time from
//! CP timestamps.
use crate::drm::{self, Bo};
use crate::Amd;
use serde::Deserialize;
use std::ffi::c_void;

#[derive(Deserialize)]
pub struct Region {
    pub va: u64,
    pub size: u64,
    pub kind: String,
}

#[derive(Deserialize)]
pub struct Patch {
    pub va: u64,
    pub guest: Vec<u32>,
    pub host: Vec<u32>,
}

#[derive(Deserialize)]
pub struct Spec {
    pub code_va: u64,
    pub host_code: String,
    pub guest_code: String,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub host_vgprs: u32,
    pub user: Vec<u32>,
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub regions: Vec<Region>,
    pub patches: Vec<Patch>,
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Seeded fill: xorshift words, so emu and GPU start from identical bytes.
fn fill(buf: &mut [u8], seed: u64) {
    let mut x = seed | 1;
    for c in buf.chunks_mut(4) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let w = (x as u32).to_le_bytes();
        c.copy_from_slice(&w[..c.len()]);
    }
}

/// rdna::emu memory: copies of the regions (guest-format descriptors).
struct EmuMem {
    regions: Vec<(u64, Vec<u8>)>,
    unmapped_reads: u64,
}

impl EmuMem {
    fn find(&mut self, addr: u64, len: usize) -> Option<(&mut Vec<u8>, usize)> {
        for (va, b) in self.regions.iter_mut() {
            if addr >= *va && addr + len as u64 <= *va + b.len() as u64 {
                return Some((b, (addr - *va) as usize));
            }
        }
        None
    }
}

impl rdna::emu::Env for EmuMem {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        match self.find(addr, out.len()) {
            Some((b, o)) => {
                out.copy_from_slice(&b[o..o + out.len()]);
                true
            }
            None => {
                self.unmapped_reads += 1;
                out.fill(0);
                false
            }
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        if let Some((b, o)) = self.find(addr, data.len()) {
            b[o..o + data.len()].copy_from_slice(data);
        }
    }
    fn texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _l: u32) -> Option<[u32; 4]> {
        None
    }
    fn store_texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _l: u32, _raw: [u32; 4]) {}
}

// PM4
const fn pkt3(op: u32, count: u32) -> u32 {
    (3 << 30) | ((count & 0x3fff) << 16) | (op << 8)
}
const SET_SH_REG: u32 = 0x76;
const DISPATCH_DIRECT: u32 = 0x15;
const ACQUIRE_MEM: u32 = 0x58;
const RELEASE_MEM: u32 = 0x49;
const SHADER_TYPE_CS: u32 = 1 << 1;

struct Ib(Vec<u32>);
impl Ib {
    fn sh(&mut self, reg: u32, vals: &[u32]) {
        self.0.push(pkt3(SET_SH_REG, vals.len() as u32) | SHADER_TYPE_CS);
        self.0.push((reg - 0xB000) / 4);
        self.0.extend_from_slice(vals);
    }
    /// Invalidates the shader caches (K$, V$, GL1, GL2) before the dispatch: the CPU wrote its inputs.
    fn acquire_inv(&mut self) {
        let gcr = (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 14); // GLM_INV GLK_INV GLV_INV GL1_INV GL2_INV
        self.0.extend_from_slice(&[pkt3(ACQUIRE_MEM, 6), 0, 0xffff_ffff, 0x00ff_ffff, 0, 0, 0xA, gcr]);
    }
    /// Bottom-of-pipe timestamp (64 bit) to `va`, optionally writing back GL2 first.
    fn timestamp(&mut self, va: u64, writeback: bool) {
        let gcr = if writeback { (1 << 12) | (1 << 21) } else { 0 }; // GLM_WB GL2_WB (RELEASE_MEM layout)
        let ev = 0x28 | (5 << 8) | gcr; // BOTTOM_OF_PIPE_TS, event index 5
        self.0.extend_from_slice(&[pkt3(RELEASE_MEM, 6), ev, 3 << 29, va as u32, (va >> 32) as u32, 0, 0, 0]);
    }
}

#[repr(C)]
struct CsChunk {
    chunk_id: u32,
    length_dw: u32,
    chunk_data: u64,
}
#[repr(C)]
struct ChunkIb {
    _pad: u32,
    flags: u32,
    va_start: u64,
    ib_bytes: u32,
    ip_type: u32,
    ip_instance: u32,
    ring: u32,
}
#[repr(C)]
struct CsFence {
    context: *mut c_void,
    ip_type: u32,
    ip_instance: u32,
    ring: u32,
    fence: u64,
}
const CHUNK_ID_IB: u32 = 1;
const HW_IP_COMPUTE: u32 = 1;

struct Mapped {
    va: u64,
    size: u64,
    bo: Bo,
    cpu: *mut u8,
}

pub fn run(spec_path: &str, reps: u32) -> Result<(), String> {
    let spec: Spec = serde_json::from_str(&std::fs::read_to_string(spec_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let gpu = crate::vk::Gpu::new()?;
    println!("device: {} / {}", gpu.name, gpu.driver);
    let (amd, _myfd, _devfd) = Amd::open()?;
    let fault0 = amd.fault();

    // 1. Guest memory: one BO per region at the guest's own GPU address; code executable.
    let mut maps: Vec<Mapped> = Vec::new();
    for (i, r) in spec.regions.iter().enumerate() {
        let size = (r.size + 0xffff) & !0xffff;
        let (bo, cpu) = amd.alloc(size, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
        let flags = drm::PAGE_READABLE | drm::PAGE_WRITEABLE | if r.kind == "code" { drm::PAGE_EXECUTABLE } else { 0 };
        amd.map(bo, 0, r.size, r.va, flags)?;
        let s = unsafe { std::slice::from_raw_parts_mut(cpu, r.size as usize) };
        if r.kind == "code" {
            s.fill(0);
        } else {
            fill(s, 0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1).wrapping_mul(0x1000_0001));
        }
        maps.push(Mapped { va: r.va, size: r.size, bo, cpu });
    }
    let at = |va: u64, len: usize| -> *mut u8 {
        for m in &maps {
            if va >= m.va && va + len as u64 <= m.va + m.size {
                return unsafe { m.cpu.add((va - m.va) as usize) };
            }
        }
        panic!("{va:#x} not in a region");
    };
    // Emulator copy (guest descriptors), taken before the host descriptors go in.
    let mut emu = EmuMem { regions: Vec::new(), unmapped_reads: 0 };
    for m in &maps {
        emu.regions.push((m.va, unsafe { std::slice::from_raw_parts(m.cpu, m.size as usize) }.to_vec()));
    }
    let mut skip: Vec<(u64, u64)> = Vec::new();
    for p in &spec.patches {
        let gb: Vec<u8> = p.guest.iter().flat_map(|w| w.to_le_bytes()).collect();
        let hb: Vec<u8> = p.host.iter().flat_map(|w| w.to_le_bytes()).collect();
        if let Some((b, o)) = emu.find(p.va, gb.len()) {
            b[o..o + gb.len()].copy_from_slice(&gb);
        }
        unsafe { std::ptr::copy_nonoverlapping(hb.as_ptr(), at(p.va, hb.len()), hb.len()) };
        skip.push((p.va, hb.len() as u64));
    }
    let host_code = unhex(&spec.host_code);
    unsafe { std::ptr::copy_nonoverlapping(host_code.as_ptr(), at(spec.code_va, host_code.len()), host_code.len()) };
    let guest_code = unhex(&spec.guest_code);
    if let Some((b, o)) = emu.find(spec.code_va, guest_code.len()) {
        b[o..o + guest_code.len()].copy_from_slice(&guest_code);
    }
    skip.push((spec.code_va, host_code.len().max(guest_code.len()) as u64));

    // 2. Reference: rdna::emu over every workgroup.
    let words: Vec<u32> = guest_code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let insts = rdna::decode_program(&words).map_err(|e| format!("decode: {e:?}"))?;
    let t0 = std::time::Instant::now();
    let lds_bytes = ((spec.rsrc2 >> 15) & 0x1ff) * 512;
    let float_mode = (spec.rsrc1 >> 12) & 0xff;
    for gz in 0..spec.groups[2] {
        for gy in 0..spec.groups[1] {
            for gx in 0..spec.groups[0] {
                let launch = rdna::emu::Launch {
                    wave64: spec.initiator & (1 << 15) == 0,
                    local_size: spec.threads,
                    rsrc2: spec.rsrc2,
                    user: spec.user.clone(),
                    group: [gx, gy, gz],
                    threads: [0; 3],
                    lds_bytes,
                    code_base: spec.code_va,
                    float_mode,
                    probe: None,
                };
                let mut g = rdna::emu::Group::new(&insts, &mut emu, launch);
                g.run(1 << 24).map_err(|e| format!("emu group {gx},{gy},{gz}: {e}"))?;
            }
        }
    }
    println!("emu: {} groups in {:.2} s ({} unmapped reads)", spec.groups.iter().product::<u32>(), t0.elapsed().as_secs_f64(), emu.unmapped_reads);

    // 3. Native: our own compute context, an IB in an ALWAYS_VALID BO.
    let ib_va = 0x7f0_1000_0000u64;
    let (ib_bo, ib_cpu) = amd.alloc(1 << 16, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
    amd.map(ib_bo, 0, 1 << 16, ib_va, drm::PAGE_READABLE | drm::PAGE_WRITEABLE | drm::PAGE_EXECUTABLE)?; // CP fetch needs X
    let ts_va = ib_va + 0x8000;
    let host_vgprs = ((spec.rsrc1 & 0x3f)).max((spec.host_vgprs.max(1) - 1) / 4);
    // gfx11: VGPRS (wave64 granule 4) recomputed; FLOAT_MODE, DX10_CLAMP, MEM_ORDERED kept; IEEE off.
    let rsrc1 = (spec.rsrc1 & !0x3f) | host_vgprs;
    let mut ib = Ib(Vec::new());
    ib.acquire_inv();
    ib.timestamp(ts_va, false);
    ib.sh(0xB830, &[(spec.code_va >> 8) as u32, (spec.code_va >> 40) as u32]); // COMPUTE_PGM_LO/HI
    ib.sh(0xB848, &[rsrc1, spec.rsrc2]); // RSRC1/2
    ib.sh(0xB8A0, &[0]); // RSRC3
    ib.sh(0xB810, &[0, 0, 0, spec.threads[0], spec.threads[1], spec.threads[2]]); // START_XYZ, NUM_THREAD_XYZ
    ib.sh(0xB854, &[0, 0xffff_ffff, 0xffff_ffff, 0]); // RESOURCE_LIMITS, STATIC_THREAD_MGMT_SE0/1, TMPRING_SIZE
    ib.sh(0xB864, &[0xffff_ffff, 0xffff_ffff]); // STATIC_THREAD_MGMT_SE2/3
    ib.sh(0xB8AC, &[0, 0, 0, 0]); // STATIC_THREAD_MGMT_SE4..7
    ib.sh(0xB8BC, &[64]); // DISPATCH_INTERLEAVE (RADV's value)
    ib.sh(0xB900, &spec.user);
    // initiator: the guest's (COMPUTE_SHADER_EN, ORDER_MODE, ...) + FORCE_START_AT_000; wave64.
    ib.0.extend_from_slice(&[pkt3(DISPATCH_DIRECT, 3) | SHADER_TYPE_CS, spec.groups[0], spec.groups[1], spec.groups[2], (spec.initiator | 4) & !(1 << 15)]);
    ib.timestamp(ts_va + 8, false);
    ib.timestamp(ts_va + 16, true); // GL2 written back for the CPU, outside the timed span
    let ib_bytes = (ib.0.len() * 4) as u32;
    unsafe { std::ptr::copy_nonoverlapping(ib.0.as_ptr() as *const u8, ib_cpu, ib_bytes as usize) };

    let mut ctx = std::ptr::null_mut();
    let r = unsafe { (amd.drm.amdgpu_cs_ctx_create2)(amd.dev, 0, &mut ctx) };
    if r != 0 {
        return Err(format!("ctx create {r}"));
    }
    let submit = |amd: &Amd| -> Result<f64, String> {
        let mut cib = ChunkIb { _pad: 0, flags: 0, va_start: ib_va, ib_bytes, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0 };
        let mut chunk = CsChunk { chunk_id: CHUNK_ID_IB, length_dw: (std::mem::size_of::<ChunkIb>() / 4) as u32, chunk_data: &mut cib as *mut _ as u64 };
        let mut seq = 0u64;
        let r = unsafe { (amd.drm.amdgpu_cs_submit_raw2)(amd.dev, ctx, 0, 1, &mut chunk as *mut _ as *mut c_void, &mut seq) };
        if r != 0 {
            return Err(format!("submit {r}"));
        }
        let mut f = CsFence { context: ctx, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0, fence: seq };
        let mut expired = 0u32;
        let r = unsafe { (amd.drm.amdgpu_cs_query_fence_status)(&mut f as *mut _ as *mut c_void, 10_000_000_000, 0, &mut expired) };
        if r != 0 || expired == 0 {
            return Err(format!("fence wait r={r} expired={expired}"));
        }
        let ts = unsafe { std::slice::from_raw_parts(ib_cpu.add(0x8000) as *const u64, 2) };
        Ok((ts[1].wrapping_sub(ts[0])) as f64 * gpu.ts_period_ns as f64)
    };
    // Pre-flight: the submission path alone (two timestamps, no dispatch).
    {
        let mut nb = Ib(Vec::new());
        nb.timestamp(ts_va + 0x40, false);
        nb.timestamp(ts_va + 0x48, true);
        unsafe { std::ptr::copy_nonoverlapping(nb.0.as_ptr() as *const u8, ib_cpu.add(0x4000), nb.0.len() * 4) };
        let mut cib = ChunkIb { _pad: 0, flags: 0, va_start: ib_va + 0x4000, ib_bytes: (nb.0.len() * 4) as u32, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0 };
        let mut chunk = CsChunk { chunk_id: CHUNK_ID_IB, length_dw: (std::mem::size_of::<ChunkIb>() / 4) as u32, chunk_data: &mut cib as *mut _ as u64 };
        let mut seq = 0u64;
        let r = unsafe { (amd.drm.amdgpu_cs_submit_raw2)(amd.dev, ctx, 0, 1, &mut chunk as *mut _ as *mut c_void, &mut seq) };
        let mut f = CsFence { context: ctx, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0, fence: seq };
        let mut expired = 0u32;
        let w = unsafe { (amd.drm.amdgpu_cs_query_fence_status)(&mut f as *mut _ as *mut c_void, 3_000_000_000, 0, &mut expired) };
        let ts = unsafe { std::slice::from_raw_parts(ib_cpu.add(0x8040) as *const u64, 2) };
        println!("pre-flight (timestamps only): submit {r} wait {w} done {expired} ts {:#x} {:#x} fault {:?}", ts[0], ts[1], amd.fault());
        if r != 0 || w != 0 || expired == 0 || ts[0] == 0 {
            return Err("pre-flight failed: not dispatching".into());
        }
    }
    if std::env::var("E2_PREFLIGHT_ONLY").is_ok() {
        return Ok(());
    }
    let first = submit(&amd)?;
    let fault1 = amd.fault();

    // 4. Compare every region byte (descriptors and code excepted: host and guest forms differ).
    let mut diff_bytes = 0u64;
    let mut changed_bytes = 0u64;
    let mut first_diff = String::new();
    for (m, (_, e)) in maps.iter().zip(emu.regions.iter()) {
        let g = unsafe { std::slice::from_raw_parts(m.cpu, m.size as usize) };
        let mut orig = vec![0u8; m.size as usize];
        let ri = spec.regions.iter().position(|r| r.va == m.va).unwrap();
        if spec.regions[ri].kind != "code" {
            fill(&mut orig, 0x9E37_79B9_7F4A_7C15 ^ (ri as u64 + 1).wrapping_mul(0x1000_0001));
        }
        for i in 0..m.size as usize {
            let a = m.va + i as u64;
            if skip.iter().any(|&(s, l)| a >= s && a < s + l) {
                continue;
            }
            if e[i] != orig[i] {
                changed_bytes += 1;
            }
            if g[i] != e[i] {
                if diff_bytes == 0 {
                    first_diff = format!("first at {a:#x}: gpu {:#04x} emu {:#04x} (initial {:#04x})", g[i], e[i], orig[i]);
                }
                diff_bytes += 1;
            }
        }
    }
    let fault_new = matches!((fault0, fault1), (Some(a), Some(b)) if a.addr != b.addr || a.status != b.status);
    println!(
        "native: first run {:.1} us; emu wrote {changed_bytes} bytes; {diff_bytes} bytes differ{}{}",
        first / 1000.0,
        if diff_bytes > 0 { format!(" ({first_diff})") } else { String::new() },
        if fault_new { format!("; NEW VM FAULT {:?}", fault1) } else { "; no VM fault".into() }
    );
    // 5. Timing: repeated submissions (the program is re-run on its own output; time only).
    let mut t: Vec<f64> = (0..reps).map(|_| submit(&amd)).collect::<Result<_, _>>()?;
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !t.is_empty() {
        println!("native GPU time over {reps} submissions: median {:.1} us, min {:.1} us, max {:.1} us", t[t.len() / 2] / 1000.0, t[0] / 1000.0, t[t.len() - 1] / 1000.0);
    }
    println!("E2 {}", if diff_bytes == 0 && !fault_new && changed_bytes > 0 { "PASS" } else { "FAIL" });
    unsafe { (amd.drm.amdgpu_cs_ctx_free)(ctx) };
    Ok(())
}
