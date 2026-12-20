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

fn unhex(s: &str) -> Result<Vec<u8>, String> {
    if !s.is_ascii() || s.len() % 2 != 0 {
        return Err("code must consist of hex byte pairs".into());
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16)
        .map_err(|_| "invalid hex code byte".to_owned())).collect()
}

/// Reject malformed fixtures before creating a GPU VM mapping or submitting an IB.
fn validate_spec(spec: &Spec, guest: &[u8], host: &[u8]) -> Result<(), String> {
    if spec.initiator != 0x41 || spec.groups.contains(&0) || spec.threads.contains(&0)
        || spec.user.len() > 16 || ((spec.rsrc2 >> 1) & 31) as usize > spec.user.len()
        || !(1..=256).contains(&spec.host_vgprs) {
        return Err("invalid E2 launch (ordinary wave64 dispatch with nonzero dimensions and valid user/VGPR counts required)".into());
    }
    if guest.is_empty() || host.is_empty() || guest.len() % 4 != 0 || host.len() % 4 != 0 || spec.code_va % 256 != 0 {
        return Err("invalid guest or host code address/length".into());
    }
    for (i, r) in spec.regions.iter().enumerate() {
        let end = r.va.checked_add(r.size).ok_or("region end overflow")?;
        if r.va % 4096 != 0 || r.size % 4096 != 0 || r.size == 0 || end > (1u64 << 47)
            || !matches!(r.kind.as_str(), "data" | "table" | "zero" | "prt" | "code")
            || spec.regions[..i].iter().any(|p| r.va < p.va + p.size && p.va < end) {
            return Err(format!("invalid or overlapping E2 region {:#x}+{:#x}", r.va, r.size));
        }
    }
    let contains = |r: &Region, va: u64, len: u64| va >= r.va && va.checked_add(len).is_some_and(|end| end <= r.va + r.size);
    let padded_len = (guest.len().max(host.len()) as u64).checked_add(0x2000).ok_or("code size overflow")?;
    if !spec.regions.iter().any(|r| r.kind == "code" && contains(r, spec.code_va, padded_len)) {
        return Err("code must reside in an executable region with 8 KiB prefetch padding".into());
    }
    for p in &spec.patches {
        if p.guest.len() != p.host.len() || p.va % 4 != 0
            || !spec.regions.iter().any(|r| r.kind != "prt" && contains(r, p.va, p.host.len() as u64 * 4)) {
            return Err(format!("invalid E2 patch at {:#x}", p.va));
        }
    }
    Ok(())
}

/// Regions filled with small values (E2_SMALL=<va hex>[,<va hex>...]: each dword below E2_SMALL_MAX, default
/// 16): constant buffers whose fields are counts, divisors and offsets, so the program does its work.
fn small_regions() -> (Vec<u64>, u32) {
    let v = std::env::var("E2_SMALL").unwrap_or_default();
    let m = std::env::var("E2_SMALL_MAX").ok().and_then(|x| x.parse().ok()).unwrap_or(16);
    (v.split(',').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect(), m)
}

fn fill_region(buf: &mut [u8], seed: u64, va: u64) {
    fill(buf, seed);
    let (small, max) = small_regions();
    if small.contains(&va) {
        // every byte in 1..=max: fields packed in bytes (counts, divisors) and whole dwords stay
        // non-zero and bounded
        for b in buf.iter_mut() {
            *b = 1 + (*b as u32 % max) as u8;
        }
    }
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
    unmapped_writes: u64,
    unsupported_texels: u64,
    writes_to_patched_data: u64,
    skip: Vec<(u64, u64)>,
    prt_reads: u64,
    prt: Vec<(u64, u64)>,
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
        if self.prt.iter().any(|&(va, size)| addr < va + size && va < addr.saturating_add(out.len() as u64)) {
            // PRT raw loads read zero, but BVH sees a nonresident node (miss),
            // distinguish it from a real zero-filled box in the interpreter.
            out.fill(0);
            self.prt_reads += 1;
            return false;
        }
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
        if self.skip.iter().any(|&(va, size)| addr < va + size && va < addr.saturating_add(data.len() as u64)) {
            self.writes_to_patched_data += 1;
        }
        if self.prt.iter().any(|&(va, size)| addr < va + size && va < addr.saturating_add(data.len() as u64)) {
            return;
        }
        if let Some((b, o)) = self.find(addr, data.len()) {
            b[o..o + data.len()].copy_from_slice(data);
        } else {
            self.unmapped_writes += 1;
        }
    }
    fn texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _l: u32) -> Option<[u32; 4]> {
        self.unsupported_texels += 1;
        None
    }
    fn store_texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _l: u32, _raw: [u32; 4]) {
        self.unsupported_texels += 1;
    }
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

/// The indirect buffer: packets, and whether the device is gfx12 (GCR_CNTL without GL1/GLM; no GCR
/// actions in RELEASE_MEM here: the kernel's end-of-IB fence writes GL2 back).
struct Ib(Vec<u32>, bool);
impl Ib {
    fn sh(&mut self, reg: u32, vals: &[u32]) {
        self.0.push(pkt3(SET_SH_REG, vals.len() as u32) | SHADER_TYPE_CS);
        self.0.push((reg - 0xB000) / 4);
        self.0.extend_from_slice(vals);
    }
    /// Invalidates the shader caches (K$, V$, GL1, GL2) before the dispatch: the CPU wrote its inputs.
    fn acquire_inv(&mut self) {
        if self.1 {
            let gcr = (1 << 7) | (1 << 8) | (1 << 14); // GLK_INV GLV_INV GL2_INV (gfx12: no GL1, no GLM)
            self.0.extend_from_slice(&[pkt3(ACQUIRE_MEM, 6), 0, 0xffff_ffff, 0xff, 0, 0, 0xA, gcr]);
            return;
        }
        let gcr = (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 14); // GLM_INV GLK_INV GLV_INV GL1_INV GL2_INV
        self.0.extend_from_slice(&[pkt3(ACQUIRE_MEM, 6), 0, 0xffff_ffff, 0x00ff_ffff, 0, 0, 0xA, gcr]);
    }
    /// Bottom-of-pipe timestamp (64 bit) to `va`, optionally writing back GL2 first.
    fn timestamp(&mut self, va: u64, writeback: bool) {
        let gcr = if writeback && !self.1 { (1 << 12) | (1 << 21) } else { 0 }; // GLM_WB GL2_WB (RELEASE_MEM layout)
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

#[repr(C)]
struct BoListEntry {
    bo_handle: u32,
    bo_priority: u32,
}

struct Mapped {
    va: u64,
    size: u64,
    bo: Bo,
    cpu: *mut u8,
}

// Must match the fixed-address replay's e2_ref_hash in runtime/gpu/rundispatch.rs.
fn ref_hash(hash: &mut u64, data: &[u8]) {
    for &byte in data {
        *hash = (*hash ^ byte as u64).wrapping_mul(0x100000001b3);
    }
}

fn initial_hash(spec: &Spec, mem: &EmuMem) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    ref_hash(&mut hash, &spec.code_va.to_le_bytes());
    for word in [spec.rsrc1, spec.rsrc2, spec.initiator].into_iter().chain(spec.groups).chain(spec.threads)
        .chain([spec.user.len() as u32]).chain(spec.user.iter().copied()) {
        ref_hash(&mut hash, &word.to_le_bytes());
    }
    for (va, bytes) in &mem.regions {
        ref_hash(&mut hash, &va.to_le_bytes());
        ref_hash(&mut hash, &(bytes.len() as u64).to_le_bytes());
        ref_hash(&mut hash, bytes);
    }
    hash
}

/// A reference must have exactly the expected set of regions (in spec order)
/// and be tied to the initial guest memory and launch, plus its own dump bytes.
fn read_reference(path: &str, spec: &Spec, input_hash: u64) -> Result<Vec<Vec<u8>>, String> {
    let d = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let meta_path = std::path::Path::new(path).with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let mut output_hash = 0xcbf29ce484222325u64;
    ref_hash(&mut output_hash, &d);
    if meta.trim() != format!("E2REF1 {input_hash:016x} {output_hash:016x}") {
        return Err(format!("{path}: reference identity or dump checksum mismatch"));
    }
    decode_reference(spec, &d)
}

fn decode_reference(spec: &Spec, mut rest: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let mut result = Vec::new();
    for r in &spec.regions {
        let head = rest.get(..16).ok_or("reference: missing region header")?;
        let va = u64::from_le_bytes(head[..8].try_into().unwrap());
        let size = u64::from_le_bytes(head[8..].try_into().unwrap());
        if va != r.va || size != r.size {
            return Err(format!("reference: unexpected region {va:#x}+{size:#x}, expected {:#x}+{:#x}", r.va, r.size));
        }
        let size = usize::try_from(size).map_err(|_| "reference size overflow")?;
        let bytes = rest[16..].get(..size).ok_or("reference: truncated region")?;
        result.push(bytes.to_vec());
        rest = &rest[16 + size..];
    }
    if !rest.is_empty() {
        return Err("reference: trailing bytes or duplicate regions".into());
    }
    Ok(result)
}

pub fn run(spec_path: &str, reps: u32) -> Result<(), String> {
    let spec: Spec = serde_json::from_str(&std::fs::read_to_string(spec_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let guest_code = unhex(&spec.guest_code)?;
    let host_code = unhex(&spec.host_code)?;
    validate_spec(&spec, &guest_code, &host_code)?;
    if !(1..=255).contains(&small_regions().1) {
        return Err("E2_SMALL_MAX must be in 1..=255".into());
    }
    let gpu = crate::vk::Gpu::new()?;
    println!("device: {} / {}", gpu.name, gpu.driver);
    let (amd, _myfd, _devfd) = Amd::open(gpu.render_minor)?;
    let fault0 = amd.fault();

    // 1. Guest memory: one BO per region at the guest's own GPU address; code executable.
    let mut maps: Vec<Mapped> = Vec::new();
    let imported_backing = std::env::var("E2_IMPORT").is_ok();
    let mut bo_list_entries = Vec::<BoListEntry>::new();
    let mut vk_imports = Vec::new();
    for (i, r) in spec.regions.iter().enumerate() {
        let size = (r.size + 0xffff) & !0xffff;
        let (bo, cpu) = if imported_backing && matches!(r.kind.as_str(), "data" | "table") {
            let (memfd, dbuf, cpu) = crate::udmabuf(size)?;
            let vkfd = unsafe { libc::dup(dbuf) };
            if vkfd < 0 {
                return Err("dup dma-buf fd".into());
            }
            vk_imports.push(gpu.import_dmabuf(vkfd, size)?);
            let mut import = drm::BoImportResult { buf_handle: std::ptr::null_mut(), alloc_size: 0 };
            let r = unsafe { (amd.drm.amdgpu_bo_import)(amd.dev, drm::HANDLE_DMA_BUF_FD, dbuf as u32, &mut import) };
            unsafe { libc::close(dbuf); libc::close(memfd); }
            if r != 0 {
                return Err(format!("import E2 dma-buf: {r}"));
            }
            let mut handle = 0;
            let r = unsafe { (amd.drm.amdgpu_bo_export)(import.buf_handle, drm::HANDLE_KMS, &mut handle) };
            if r != 0 {
                return Err(format!("export E2 KMS handle: {r}"));
            }
            bo_list_entries.push(BoListEntry { bo_handle: handle, bo_priority: 0 });
            (import.buf_handle, cpu)
        } else {
            amd.alloc(size, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?
        };
        let flags = drm::PAGE_READABLE | drm::PAGE_WRITEABLE | if r.kind == "code" { drm::PAGE_EXECUTABLE } else { 0 };
        if r.kind == "prt" {
            // Keep a zero-filled CPU-side copy for the oracle while the GPU VA is a null PRT map.
            amd.map(std::ptr::null_mut(), 0, r.size, r.va, drm::PAGE_PRT)?;
        } else {
            amd.map(bo, 0, r.size, r.va, flags)?;
        }
        let s = unsafe { std::slice::from_raw_parts_mut(cpu, r.size as usize) };
        if matches!(r.kind.as_str(), "code" | "zero" | "prt") {
            s.fill(0);
        } else {
            fill_region(s, 0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1).wrapping_mul(0x1000_0001), r.va);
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
    let mut emu = EmuMem {
        regions: Vec::new(), unmapped_reads: 0, unmapped_writes: 0,
        unsupported_texels: 0, writes_to_patched_data: 0, skip: Vec::new(), prt_reads: 0,
        prt: spec.regions.iter().filter(|r| r.kind == "prt").map(|r| (r.va, r.size)).collect(),
    };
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
    unsafe { std::ptr::copy_nonoverlapping(host_code.as_ptr(), at(spec.code_va, host_code.len()), host_code.len()) };
    if let Some((b, o)) = emu.find(spec.code_va, guest_code.len()) {
        b[o..o + guest_code.len()].copy_from_slice(&guest_code);
    }
    skip.push((spec.code_va, host_code.len().max(guest_code.len()) as u64));
    emu.skip = skip.clone();
    // Host descriptors and executable bytes differ from the guest encoding, but must
    // remain unchanged during the checked dispatch. Save final host patch bytes.
    let host_patched: Vec<Vec<u8>> = skip.iter().map(|&(va, len)| unsafe {
        std::slice::from_raw_parts(at(va, len as usize), len as usize).to_vec()
    }).collect();

    let translated = std::env::var("E2_VK").ok().map(|path| read_reference(&path, &spec, initial_hash(&spec, &emu))).transpose()?;
    // 2. Reference: rdna::emu over every workgroup (E2_NO_EMU=1: none; image programs, whose
    // texels the emulator's memory does not model: the translated path's memory is the reference)
    let no_emu = std::env::var("E2_NO_EMU").is_ok();
    if let (true, Some(reference)) = (no_emu, &translated) {
        for ((va, initial), output) in emu.regions.iter().zip(reference) {
            for &(start, len) in &skip {
                let lo = start.max(*va);
                let hi = (start + len).min(*va + initial.len() as u64);
                if lo < hi {
                    let range = (lo - *va) as usize..(hi - *va) as usize;
                    if initial[range.clone()] != output[range] {
                        return Err(format!("Vulkan reference writes patched descriptor or code range {lo:#x}..{hi:#x}; equivalence unproven"));
                    }
                }
            }
        }
    }
    let words: Vec<u32> = guest_code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let insts = rdna::decode_program(&words).map_err(|e| format!("decode: {e:?}"))?;
    let t0 = std::time::Instant::now();
    let lds_bytes = ((spec.rsrc2 >> 15) & 0x1ff) * 512;
    let float_mode = (spec.rsrc1 >> 12) & 0xff;
    for gz in 0..if no_emu { 0 } else { spec.groups[2] } {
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
                // E2_TRACE=1: group 0's first wave, per instruction: pc, exec and s[0:23]
                if gx == 0 && gy == 0 && gz == 0 && std::env::var("E2_TRACE").is_ok() {
                    g.trace = Some(Box::new(|wave: u32, ins: &rdna::Inst, s: &[u32; 128], _v: &[[u32; 64]]| {
                        if wave == 0 {
                            eprintln!("{:#06x} exec {:08x}{:08x} s0-23 {:x?} v1 {:x?} v3 {:x?}", ins.pc, s[127], s[126], &s[..24], &_v[1][..4], &_v[3][..4]);
                        }
                    }));
                }
                g.run(1 << 24).map_err(|e| format!("emu group {gx},{gy},{gz}: {e}"))?;
            }
        }
    }
    if std::env::var("E2_EMU_ONLY").is_ok() {
        for (ri, (va, e)) in emu.regions.iter().enumerate() {
            let mut orig = vec![0u8; e.len()];
            if !matches!(spec.regions[ri].kind.as_str(), "code" | "zero" | "prt") {
                fill_region(&mut orig, 0x9E37_79B9_7F4A_7C15 ^ (ri as u64 + 1).wrapping_mul(0x1000_0001), *va);
            }
            let n = e.iter().zip(orig.iter()).filter(|(a, b)| a != b).count();
            println!("emu region {va:#x} ({}): {n} bytes differ from the initial fill", spec.regions[ri].kind);
        }
    }
    println!("emu: {} groups in {:.2} s ({} unmapped reads, {} expected PRT reads)", spec.groups.iter().product::<u32>(), t0.elapsed().as_secs_f64(), emu.unmapped_reads, emu.prt_reads);
    if emu.unmapped_reads != 0 || emu.unmapped_writes != 0 || emu.unsupported_texels != 0 || emu.writes_to_patched_data != 0 {
        return Err(format!("incomplete emulator oracle: {} unmapped reads, {} unmapped writes, {} unsupported texel accesses, {} writes to patched data/code; refusing native dispatch", emu.unmapped_reads, emu.unmapped_writes, emu.unsupported_texels, emu.writes_to_patched_data));
    }

    // E2_VK=<spec>.vk.bin (prism5 --e2-spec): the translated path's memory after its first run,
    // compared with rdna::emu's (both hold the guest descriptors and the guest program)
    let mut translated_mismatch = false;
    if let (false, Some(reference)) = (no_emu, &translated) {
        let (mut differ, mut total, mut first) = (0usize, 0usize, None);
        for ((va, expected), vk) in emu.regions.iter().zip(reference) {
            for (k, (x, y)) in vk.iter().zip(expected).enumerate() {
                total += 1;
                if x != y {
                    differ += 1;
                    first.get_or_insert((*va + k as u64, *x, *y));
                }
            }
        }
        translated_mismatch = differ != 0;
        match first {
            None => println!("translated (Vulkan) path: {total} bytes, 0 differ from rdna::emu: TRANSLATED PASS"),
            Some((a, x, y)) => println!("translated (Vulkan) path: {differ} of {total} bytes differ from rdna::emu (first at {a:#x}: vulkan {x:#04x} emu {y:#04x}): TRANSLATED FAIL"),
        }
    }
    if std::env::var("E2_EMU_ONLY").is_ok() {
        return if translated_mismatch { Err("translated reference differs from emulator".into()) } else { Ok(()) };
    }
    // 3. Native: our own compute context, an IB in an ALWAYS_VALID BO.
    let ib_va = 0x7f0_1000_0000u64;
    let (ib_bo, ib_cpu) = amd.alloc(1 << 16, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
    amd.map(ib_bo, 0, 1 << 16, ib_va, drm::PAGE_READABLE | drm::PAGE_WRITEABLE | drm::PAGE_EXECUTABLE)?; // CP fetch needs X
    let ts_va = ib_va + 0x8000;
    let host_vgprs = ((spec.rsrc1 & 0x3f)).max((spec.host_vgprs.max(1) - 1) / 4);
    // gfx11: VGPRS (wave64 granule 4) recomputed; FLOAT_MODE, DX10_CLAMP, MEM_ORDERED kept; IEEE off.
    let rsrc1 = (spec.rsrc1 & !0x3f) | host_vgprs;
    let gfx12 = gpu.name.contains("GFX12");
    let mut ib = Ib(Vec::new(), gfx12);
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
    ib.sh(0xB9F4, &[0]); // COMPUTE_DISPATCH_TUNNEL (Mesa's gfx11/12 preamble value)
    ib.sh(0xB900, &spec.user);
    // initiator: the guest's (COMPUTE_SHADER_EN, ORDER_MODE, ...) + FORCE_START_AT_000; wave64.
    ib.0.extend_from_slice(&[pkt3(DISPATCH_DIRECT, 3) | SHADER_TYPE_CS, spec.groups[0], spec.groups[1], spec.groups[2], (spec.initiator | 4) & !(1 << 15)]);
    ib.timestamp(ts_va + 8, false);
    ib.timestamp(ts_va + 16, true); // GL2 written back for the CPU, outside the timed span
    let ib_bytes = (ib.0.len() * 4) as u32;
    unsafe { std::ptr::copy_nonoverlapping(ib.0.as_ptr() as *const u8, ib_cpu, ib_bytes as usize) };

    let mut bo_list = 0;
    if !bo_list_entries.is_empty() {
        let r = unsafe { (amd.drm.amdgpu_bo_list_create_raw)(amd.dev, bo_list_entries.len() as u32,
            bo_list_entries.as_mut_ptr().cast(), &mut bo_list) };
        if r != 0 {
            return Err(format!("E2 BO list create: {r}"));
        }
        println!("E2 dma-buf backing: {} Vulkan imports and native CS BO list", vk_imports.len());
    }
    let mut ctx = std::ptr::null_mut();
    let r = unsafe { (amd.drm.amdgpu_cs_ctx_create2)(amd.dev, 0, &mut ctx) };
    if r != 0 {
        return Err(format!("ctx create {r}"));
    }
    let submit = |amd: &Amd| -> Result<f64, String> {
        // Clear the EOP timestamps so a reset cannot look like a completed repeat.
        unsafe { std::ptr::write_bytes(ib_cpu.add(0x8000), 0, 24) };
        let mut cib = ChunkIb { _pad: 0, flags: 0, va_start: ib_va, ib_bytes, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0 };
        let mut chunk = CsChunk { chunk_id: CHUNK_ID_IB, length_dw: (std::mem::size_of::<ChunkIb>() / 4) as u32, chunk_data: &mut cib as *mut _ as u64 };
        let mut seq = 0u64;
        let r = unsafe { (amd.drm.amdgpu_cs_submit_raw2)(amd.dev, ctx, bo_list, 1, &mut chunk as *mut _ as *mut c_void, &mut seq) };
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
        let fault = amd.fault();
        if fault.is_some() && fault != fault0 {
            return Err(format!("new VM fault: {fault:?}"));
        }
        if ts[0] == 0 || ts[1] < ts[0] || unsafe { std::ptr::read_volatile(ib_cpu.add(0x8010) as *const u64) } == 0 {
            return Err("dispatch timestamps missing or unordered".into());
        }
        Ok((ts[1] - ts[0]) as f64 * gpu.ts_period_ns as f64)
    };
    // Pre-flight: the submission path alone (two timestamps, no dispatch).
    {
        let mut nb = Ib(Vec::new(), gfx12);
        nb.timestamp(ts_va + 0x40, false);
        nb.timestamp(ts_va + 0x48, true);
        unsafe { std::ptr::copy_nonoverlapping(nb.0.as_ptr() as *const u8, ib_cpu.add(0x4000), nb.0.len() * 4) };
        let mut cib = ChunkIb { _pad: 0, flags: 0, va_start: ib_va + 0x4000, ib_bytes: (nb.0.len() * 4) as u32, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0 };
        let mut chunk = CsChunk { chunk_id: CHUNK_ID_IB, length_dw: (std::mem::size_of::<ChunkIb>() / 4) as u32, chunk_data: &mut cib as *mut _ as u64 };
        let mut seq = 0u64;
        let r = unsafe { (amd.drm.amdgpu_cs_submit_raw2)(amd.dev, ctx, bo_list, 1, &mut chunk as *mut _ as *mut c_void, &mut seq) };
        let mut f = CsFence { context: ctx, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0, fence: seq };
        let mut expired = 0u32;
        let w = unsafe { (amd.drm.amdgpu_cs_query_fence_status)(&mut f as *mut _ as *mut c_void, 3_000_000_000, 0, &mut expired) };
        let ts = unsafe { std::slice::from_raw_parts(ib_cpu.add(0x8040) as *const u64, 2) };
        println!("pre-flight (timestamps only): submit {r} wait {w} done {expired} ts {:#x} {:#x} fault {:?}", ts[0], ts[1], amd.fault());
        let fault = amd.fault();
        if r != 0 || w != 0 || expired == 0 || ts[0] == 0 || ts[1] < ts[0] || (fault.is_some() && fault != fault0) {
            return Err("pre-flight failed: not dispatching".into());
        }
    }
    if std::env::var("E2_PREFLIGHT_ONLY").is_ok() {
        return Ok(());
    }
    let first = submit(&amd)?;
    let fault1 = amd.fault();
    for (&(va, len), initial) in skip.iter().zip(&host_patched) {
        let now = unsafe { std::slice::from_raw_parts(at(va, len as usize), len as usize) };
        if now != initial {
            return Err(format!("native dispatch changed patched descriptor or code bytes at {va:#x}; stopping before repeats"));
        }
    }
    // Without the emulator the reference is the translated path's memory after its first run
    // (E2_VK, `prism5 --e2-spec`): same inputs, its own execution of the guest program.
    let checked = !no_emu || translated.is_some();
    if no_emu {
        if let Some(reference) = translated {
            for ((_, bytes), vk) in emu.regions.iter_mut().zip(reference) {
                *bytes = vk;
            }
            println!("reference: validated translated (Vulkan) memory");
        } else {
            println!("reference: none (E2_NO_EMU without E2_VK): timing only");
        }
    }

    // 4. Compare every region byte (descriptors and code excepted: host and guest forms differ).
    // Optional first-dispatch dump, before timings mutate the outputs further.
    if let Ok(path) = std::env::var("E2_DUMP") {
        use std::io::Write;
        let mut file = std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))?;
        for m in &maps {
            file.write_all(&m.va.to_le_bytes()).and_then(|_| file.write_all(&m.size.to_le_bytes()))
                .and_then(|_| file.write_all(unsafe { std::slice::from_raw_parts(m.cpu, m.size as usize) }))
                .map_err(|e| format!("{path}: {e}"))?;
        }
    }
    let mut diff_bytes = 0u64;
    let mut changed_bytes = 0u64;
    let mut first_diff = String::new();
    for (m, (_, e)) in maps.iter().zip(emu.regions.iter()) {
        let g = unsafe { std::slice::from_raw_parts(m.cpu, m.size as usize) };
        let mut orig = vec![0u8; m.size as usize];
        let ri = spec.regions.iter().position(|r| r.va == m.va).unwrap();
        if !matches!(spec.regions[ri].kind.as_str(), "code" | "zero" | "prt") {
            fill_region(&mut orig, 0x9E37_79B9_7F4A_7C15 ^ (ri as u64 + 1).wrapping_mul(0x1000_0001), m.va);
        }
        let (mut reference_changed, mut native_changed, mut mismatch) = (0u64, 0u64, 0u64);
        for i in 0..m.size as usize {
            let a = m.va + i as u64;
            if skip.iter().any(|&(s, l)| a >= s && a < s + l) {
                continue;
            }
            if e[i] != orig[i] {
                changed_bytes += 1;
                reference_changed += 1;
            }
            native_changed += u64::from(g[i] != orig[i]);
            if g[i] != e[i] {
                mismatch += 1;
                if diff_bytes == 0 {
                    first_diff = format!("first at {a:#x}: gpu {:#04x} emu {:#04x} (initial {:#04x})", g[i], e[i], orig[i]);
                }
                diff_bytes += 1;
            }
        }
        if mismatch != 0 {
            println!("region {:#x}: reference changed {reference_changed}, native changed {native_changed}, differ {mismatch}", m.va);
        }
    }
    let fault_new = fault1.is_some() && fault1 != fault0;
    println!(
        "native: first run {:.1} us; emu wrote {changed_bytes} bytes; {diff_bytes} bytes differ{}{}",
        first / 1000.0,
        if diff_bytes > 0 { format!(" ({first_diff})") } else { String::new() },
        if fault_new { format!("; NEW VM FAULT {:?}", fault1) } else { "; no VM fault".into() }
    );
    if fault_new || (checked && (diff_bytes != 0 || changed_bytes == 0)) {
        println!("E2 FAIL");
        return Err("reference comparison or VM fault; stopping before timing repeats".into());
    }
    // 5. Timing: repeated submissions (the program is re-run on its own output; time only).
    let mut t: Vec<f64> = (0..reps).map(|_| submit(&amd)).collect::<Result<_, _>>()?;
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !t.is_empty() {
        println!("native GPU time over {reps} submissions: median {:.1} us, min {:.1} us, max {:.1} us", t[t.len() / 2] / 1000.0, t[0] / 1000.0, t[t.len() - 1] / 1000.0);
    }
    println!("E2 {}", if !checked { if fault_new { "FAIL (fault)" } else { "UNCHECKED (ran, no reference)" } } else if diff_bytes == 0 && !fault_new && changed_bytes > 0 { "PASS" } else { "FAIL" });
    unsafe {
        (amd.drm.amdgpu_cs_ctx_free)(ctx);
        if bo_list != 0 {
            (amd.drm.amdgpu_bo_list_destroy_raw)(amd.dev, bo_list);
        }
    }
    if checked && (diff_bytes != 0 || changed_bytes == 0) {
        Err("E2 reference comparison failed".into())
    } else {
        Ok(())
    }
}

/// A native compute leg between two Vulkan BDA dispatches. The two inter-API edges
/// are timeline syncobj waits/signals, with a CPU wait only after all three legs.
pub fn mixed(host_path: &str) -> Result<(), String> {
    let gpu = crate::vk::Gpu::new_with_timeline(true)?;
    println!("device: {} / {}", gpu.name, gpu.driver);
    let (amd, _, devfd) = Amd::open(gpu.render_minor)?;
    let fault0 = amd.fault();
    let k = gpu.kernel(crate::E1_SPV, 24)?;
    let (timeline, timeline_fd) = gpu.timeline()?;
    let lib = unsafe { libc::dlopen(c"libdrm.so.2".as_ptr(), libc::RTLD_NOW) };
    if lib.is_null() {
        return Err("dlopen libdrm.so.2".into());
    }
    let import = unsafe { libc::dlsym(lib, c"drmSyncobjFDToHandle".as_ptr()) };
    let destroy = unsafe { libc::dlsym(lib, c"drmSyncobjDestroy".as_ptr()) };
    if import.is_null() || destroy.is_null() {
        return Err("libdrm syncobj functions unavailable".into());
    }
    let import: unsafe extern "C" fn(i32, i32, *mut u32) -> i32 = unsafe { std::mem::transmute(import) };
    let destroy: unsafe extern "C" fn(i32, u32) -> i32 = unsafe { std::mem::transmute(destroy) };
    let mut syncobj = 0;
    let r = unsafe { import(devfd, timeline_fd, &mut syncobj) };
    unsafe { libc::close(timeline_fd) };
    if r != 0 {
        return Err(format!("drmSyncobjFDToHandle: {r}"));
    }

    const WORDS: u32 = 16384;
    const SPAN: u64 = WORDS as u64 * 4;
    const BASE: u64 = 0x1100000000;
    let (memfd, dbuf, cpu) = crate::udmabuf(SPAN * 4)?;
    let vkfd = unsafe { libc::dup(dbuf) };
    if vkfd < 0 { return Err("dup dma-buf fd".into()); }
    let _vk_mem = gpu.import_dmabuf(vkfd, SPAN * 4)?;
    let mut buf = drm::BoImportResult { buf_handle: std::ptr::null_mut(), alloc_size: 0 };
    let r = unsafe { (amd.drm.amdgpu_bo_import)(amd.dev, drm::HANDLE_DMA_BUF_FD, dbuf as u32, &mut buf) };
    unsafe { libc::close(dbuf); libc::close(memfd); }
    if r != 0 { return Err(format!("mixed dma-buf import: {r}")); }
    amd.map(buf.buf_handle, 0, SPAN * 4, BASE, drm::PAGE_READABLE | drm::PAGE_WRITEABLE)?;
    {
        let words = unsafe { std::slice::from_raw_parts_mut(cpu.cast::<u32>(), WORDS as usize * 4) };
        for (i, v) in words[..WORDS as usize].iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(2654435761) ^ 0x92c5b31d;
        }
        words[WORDS as usize..].fill(0xdeadbeef);
    }
    let mut gem = 0;
    let r = unsafe { (amd.drm.amdgpu_bo_export)(buf.buf_handle, drm::HANDLE_KMS, &mut gem) };
    if r != 0 { return Err(format!("mixed BO KMS handle: {r}")); }
    let mut entry = BoListEntry { bo_handle: gem, bo_priority: 0 };
    let mut list = 0;
    let r = unsafe { (amd.drm.amdgpu_bo_list_create_raw)(amd.dev, 1, (&mut entry as *mut BoListEntry).cast(), &mut list) };
    if r != 0 { return Err(format!("mixed BO list: {r}")); }

    let code = std::fs::read(host_path).map_err(|e| format!("{host_path}: {e}"))?;
    if code.is_empty() || code.len() % 4 != 0 || code.len() > 0x10000 - 0x2000 {
        return Err("mixed host code size invalid".into());
    }
    let code_va = BASE + 5 * SPAN;
    let ib_va = BASE + 6 * SPAN;
    let (code_bo, code_cpu) = amd.alloc(SPAN, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
    amd.map(code_bo, 0, SPAN, code_va, drm::PAGE_READABLE | drm::PAGE_EXECUTABLE)?;
    unsafe {
        std::ptr::write_bytes(code_cpu, 0, SPAN as usize);
        std::ptr::copy_nonoverlapping(code.as_ptr(), code_cpu, code.len());
    }
    let (ib_bo, ib_cpu) = amd.alloc(SPAN, drm::DOMAIN_GTT, drm::CREATE_VM_ALWAYS_VALID)?;
    amd.map(ib_bo, 0, SPAN, ib_va, drm::PAGE_READABLE | drm::PAGE_WRITEABLE | drm::PAGE_EXECUTABLE)?;
    let gfx12 = gpu.name.contains("GFX12");
    let mut ib = Ib(Vec::new(), gfx12);
    ib.acquire_inv();
    ib.sh(0xB830, &[(code_va >> 8) as u32, (code_va >> 40) as u32]);
    ib.sh(0xB848, &[0x402c0000, 0x90]); // 4 VGPRs, 8 user SGPRs + TGID_X
    ib.sh(0xB8A0, &[0]);
    ib.sh(0xB810, &[0, 0, 0, 64, 1, 1]);
    ib.sh(0xB854, &[0, u32::MAX, u32::MAX, 0]);
    ib.sh(0xB864, &[u32::MAX, u32::MAX]);
    ib.sh(0xB8AC, &[0, 0, 0, 0]);
    ib.sh(0xB8BC, &[64]);
    ib.sh(0xB9F4, &[0]);
    let sharp = |va: u64| [va as u32, ((va >> 32) as u32) | (4 << 16), WORDS, 0x5204];
    let user = [sharp(BASE + SPAN), sharp(BASE + 2 * SPAN)].concat();
    ib.sh(0xB900, &user);
    ib.0.extend_from_slice(&[pkt3(DISPATCH_DIRECT, 3) | SHADER_TYPE_CS, WORDS / 64, 1, 1, 0x45]);
    ib.timestamp(ib_va + 0x8000, true);
    let ib_bytes = (ib.0.len() * 4) as u32;
    unsafe {
        std::ptr::write_bytes(ib_cpu, 0, SPAN as usize);
        std::ptr::copy_nonoverlapping(ib.0.as_ptr().cast::<u8>(), ib_cpu, ib_bytes as usize);
    }
    let mut ctx = std::ptr::null_mut();
    let r = unsafe { (amd.drm.amdgpu_cs_ctx_create2)(amd.dev, 0, &mut ctx) };
    if r != 0 { return Err(format!("mixed ctx create: {r}")); }

    let push = |src: u64, dst: u64| [src.to_le_bytes().as_slice(), dst.to_le_bytes().as_slice(),
        WORDS.to_le_bytes().as_slice(), 3u32.to_le_bytes().as_slice()].concat();
    // Vulkan A -> B, signal timeline 1. Native B -> C waits 1 and signals 2.
    let cb1 = gpu.enqueue_timeline(&k, &push(BASE, BASE + SPAN), WORDS / 64, timeline, None, 1)?;
    #[repr(C)]
    struct TimelinePoint { handle: u32, flags: u32, point: u64 }
    let mut wait = TimelinePoint { handle: syncobj, flags: 1 << 1, point: 1 };
    let mut signal = TimelinePoint { handle: syncobj, flags: 1 << 1, point: 2 };
    let mut cib = ChunkIb { _pad: 0, flags: 0, va_start: ib_va, ib_bytes, ip_type: HW_IP_COMPUTE, ip_instance: 0, ring: 0 };
    let mut chunks = [
        CsChunk { chunk_id: CHUNK_ID_IB, length_dw: (std::mem::size_of::<ChunkIb>() / 4) as u32, chunk_data: &mut cib as *mut _ as u64 },
        CsChunk { chunk_id: 8, length_dw: 4, chunk_data: &mut wait as *mut _ as u64 },
        CsChunk { chunk_id: 9, length_dw: 4, chunk_data: &mut signal as *mut _ as u64 },
    ];
    let mut seq = 0;
    let r = unsafe { (amd.drm.amdgpu_cs_submit_raw2)(amd.dev, ctx, list, chunks.len() as i32, chunks.as_mut_ptr().cast(), &mut seq) };
    if r != 0 { return Err(format!("mixed native submit: {r}")); }
    // Vulkan C -> D waits native signal 2, then signals 3. CPU waits only here.
    let cb2 = gpu.enqueue_timeline(&k, &push(BASE + 2 * SPAN, BASE + 3 * SPAN), WORDS / 64, timeline, Some(2), 3)?;
    gpu.wait_timeline(timeline, 3)?;
    let fault = amd.fault();
    if fault.is_some() && fault != fault0 { return Err(format!("mixed new VM fault: {fault:?}")); }
    if unsafe { std::ptr::read_volatile(ib_cpu.add(0x8000).cast::<u64>()) } == 0 {
        return Err("mixed native completion timestamp missing".into());
    }
    let words = unsafe { std::slice::from_raw_parts(cpu.cast::<u32>(), WORDS as usize * 4) };
    for i in 0..WORDS as usize {
        let a = (i as u32).wrapping_mul(2654435761) ^ 0x92c5b31d;
        let b = a.wrapping_mul(3).wrapping_add(i as u32);
        let c = b.wrapping_mul(7);
        let d = c.wrapping_mul(3).wrapping_add(i as u32);
        let actual = [words[i], words[WORDS as usize + i], words[2 * WORDS as usize + i], words[3 * WORDS as usize + i]];
        let expect = [a ^ 0xa5a5a5a5, b, c ^ 0xa5a5a5a5, d];
        if actual != expect { return Err(format!("mixed word {i}: {actual:x?} != {expect:x?}")); }
    }
    unsafe {
        gpu.device.free_command_buffers(gpu.pool, &[cb1, cb2]);
        gpu.device.destroy_semaphore(timeline, None);
        destroy(devfd, syncobj);
        (amd.drm.amdgpu_cs_ctx_free)(ctx);
        (amd.drm.amdgpu_bo_list_destroy_raw)(amd.dev, list);
    }
    println!("MIXED PASS: Vulkan -> native -> Vulkan, {} checked words, no intermediate CPU wait or new VM fault", WORDS * 4);
    Ok(())
}

#[cfg(test)]
mod reference_tests {
    use super::*;

    #[test]
    fn reference_requires_each_region_exactly_once() {
        let spec = Spec {
            code_va: 0x1000, host_code: String::new(), guest_code: String::new(),
            rsrc1: 0, rsrc2: 0, host_vgprs: 1, user: Vec::new(),
            groups: [1; 3], threads: [1; 3], initiator: 0x41,
            regions: vec![Region { va: 0x1000, size: 4, kind: "code".into() },
                          Region { va: 0x2000, size: 4, kind: "data".into() }],
            patches: Vec::new(),
        };
        let record = |va: u64, byte: u8| [va.to_le_bytes().as_slice(), 4u64.to_le_bytes().as_slice(), &[byte; 4]].concat();
        let first = record(0x1000, 1);
        let second = record(0x2000, 2);
        let complete = [first.as_slice(), second.as_slice()].concat();
        assert_eq!(decode_reference(&spec, &complete).unwrap(), vec![vec![1; 4], vec![2; 4]]);
        assert!(decode_reference(&spec, &[]).is_err());
        assert!(decode_reference(&spec, &first).is_err());
        assert!(decode_reference(&spec, &complete[..complete.len() - 1]).is_err());
        assert!(decode_reference(&spec, &[first.as_slice(), first.as_slice()].concat()).is_err());
        assert!(decode_reference(&spec, &[complete.as_slice(), second.as_slice()].concat()).is_err());
        assert!(decode_reference(&spec, &[second.as_slice(), first.as_slice()].concat()).is_err());
    }
}
