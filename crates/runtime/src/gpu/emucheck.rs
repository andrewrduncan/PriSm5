//! Translation check against the reference interpreter (`rdna::emu`).
//!
//! `DS_EMU_CHECK=<shader>[,<shader>...][:<groups>[:<min bytes>[:<min groups>]]]` (hex shader addresses):
//! before the first few direct dispatches of those compute shaders run on the GPU, a sample of
//! their workgroups (default 32, spread over the grid) is interpreted on the
//! CPU from the same inputs; after the GPU dispatch, the texels and bytes the
//! interpreter wrote are compared with what the GPU wrote. The result goes
//! to the log. Diagnostic only (slow). The `emucheck` control command sets
//! the list at run time (shaders that load at different addresses per run).
//! With `<min bytes>`, dispatches whose sample writes fewer buffer bytes (and
//! no texel) are not compared and do not count: programs that run every frame
//! with little to do are checked where they do their work. With `<min groups>`, dispatches
//! of fewer workgroups are passed over the same way (one mesh's dispatch among smaller ones).

use super::cp::{Cp, Space};
use super::desc::Tsharp;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone)]
struct Cfg {
    addrs: Vec<u64>,
    groups: u32,
    min_bytes: usize,
    min_groups: u64,
    /// `ordered` among the shaders: every program using ds_ordered_count.
    ordered: bool,
    /// `=<hex>` among the shaders: programs whose code starts with the bytes of that hash
    /// (`code_hash`); a program's address changes from run to run.
    codes: Vec<u64>,
}

/// The bytes of a program's start that `=<hex>` names it by, and their FNV-1a hash.
const CODE_HEAD: usize = 256;
fn code_hash(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// Whether the program at `addr` is one `=<hex>` names (one of `codes`).
pub(super) fn starts_with_code(addr: u64, codes: &[u64]) -> bool {
    !codes.is_empty()
        && super::cp::valid(addr, CODE_HEAD as u64)
        && crate::mem::os_readable(addr, CODE_HEAD as u64)
        && codes.contains(&code_hash(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u8, CODE_HEAD) }))
}

/// `<shader>[,<shader>...][:<groups>[:<min bytes>[:<min groups>]]]`.
fn parse(v: &str) -> Option<Cfg> {
    let mut it = v.split(':');
    // (';' too: the run scripts split variables at commas.)
    let addrs: Vec<u64> = it.next()?.split([',', ';']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect();
    let groups = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(32);
    let min_bytes = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0);
    let min_groups = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0);
    let ordered = v.split(':').next().is_some_and(|a| a.contains("ordered"));
    let codes: Vec<u64> = v.split(':').next()?.split([',', ';']).filter_map(|a| u64::from_str_radix(a.trim().strip_prefix('=')?, 16).ok()).collect();
    (!addrs.is_empty() || ordered || !codes.is_empty()).then_some(Cfg { addrs, groups, min_bytes, min_groups, ordered, codes })
}

/// Sequence of `DS_EMU_RES_DUMP` dumps.
static RES_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Sequence of `DS_DUMP_MEM` snapshots.
static MEM_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The active list: `DS_EMU_CHECK` until `arm` replaces it.
static CFG: parking_lot::RwLock<Option<Cfg>> = parking_lot::RwLock::new(None);
static CFG_INIT: std::sync::Once = std::sync::Once::new();
/// Whether any list is active (fast path of `wanted`).
static ARMED: AtomicBool = AtomicBool::new(false);

fn cfg() -> Option<Cfg> {
    CFG_INIT.call_once(|| {
        if let Some(c) = std::env::var("DS_EMU_CHECK").ok().and_then(|v| parse(&v)) {
            *CFG.write() = Some(c);
            ARMED.store(true, Ordering::Relaxed);
        }
    });
    if !ARMED.load(Ordering::Relaxed) {
        return None;
    }
    CFG.read().clone()
}

/// `emucheck <shader>[,<shader>...][:<groups>[:<min bytes>[:<min groups>]]]` / `emucheck off` (control
/// command): replaces the list; the next 3 dispatches of each listed shader
/// are checked.
pub fn arm(v: &str) -> Result<(), String> {
    cfg();
    let c = if v.trim() == "off" { None } else { Some(parse(v).ok_or("usage: emucheck <hex shader>[,<hex shader>...][:<groups>[:<min bytes>[:<min groups>]]] | off")?) };
    if let Some(c) = &c {
        let mut done = DONE.lock().unwrap();
        let d = done.get_or_insert_with(HashMap::new);
        for a in &c.addrs {
            d.remove(a);
        }
        crate::info!("emu check: armed for {} shader(s), {} group(s) each", c.addrs.len(), c.groups);
    }
    ARMED.store(c.is_some(), Ordering::Relaxed);
    *CFG.write() = c;
    Ok(())
}

/// Checks done so far per shader (the first 3 dispatches are checked).
static DONE: std::sync::Mutex<Option<HashMap<u64, u32>>> = std::sync::Mutex::new(None);

pub(super) fn cs_addr(cp: &Cp) -> u64 {
    ((cp.reg(Space::Sh, 0x20C) as u64) | ((cp.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8
}

/// Dispatches checked per shader: `DS_EMU_CHECK_N` (default 3).
fn checks_per_shader() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_EMU_CHECK_N").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3))
}

/// Whether this dispatch is to be checked.
pub fn wanted(cp: &Cp) -> bool {
    let Some(c) = cfg() else { return false };
    let a = cs_addr(cp);
    (c.addrs.contains(&a) || (c.ordered && super::shaders::uses_ordered_count(a)) || starts_with_code(a, &c.codes)) && DONE.lock().unwrap().get_or_insert_with(HashMap::new).get(&a).copied().unwrap_or(0) < checks_per_shader()
}

/// A CPU copy of an image (mip 0, layer 0) in its Vulkan format.
struct Img {
    data: Vec<u8>,
    width: u32,
    height: u32,
    texel: u32,
}

struct Env {
    /// Bytes written by the interpreter (guest memory is not modified).
    writes: BTreeMap<u64, u8>,
    /// Images read, by (base, mip level).
    images: HashMap<(u64, u32), Option<Img>>,
    /// Every slice or layer of an image read past slice 0, by (base, mip level): (image, slices).
    slices: HashMap<(u64, u32), Option<(Img, u32)>>,
    /// Texels written: (image base, x, y) -> raw value.
    texels: HashMap<(u64, u32, u32), [u32; 4]>,
    /// T# of each written image.
    written_images: HashMap<u64, [u32; 8]>,
    unmapped: u32,
    missing_images: u32,
    /// Reads the interpreter cannot answer as the GPU would (a 3D image's slice, an image with
    /// no GPU copy, unmapped memory): what was read, counted. A dispatch with any is not
    /// compared: its interpreted values are then not the program's.
    undefined: BTreeMap<String, u32>,
}

impl Env {
    fn image(&mut self, t: &[u32; 8], level: u32) -> Option<&Img> {
        let ts = Tsharp::decode(t);
        self.images
            .entry((ts.base, level))
            .or_insert_with(|| super::images::with(|im| im.snapshot_raw_level(&ts, level)).ok().map(|(data, width, height, texel)| Img { data, width, height, texel }))
            .as_ref()
    }
}

impl rdna::emu::Env for Env {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        if !super::cp::guest_readable(addr, out.len() as u64) {
            // (Read as zeros, counted: programs probe fixed system addresses, a debug hook
            // table say, whose zero skips the hook.)
            self.unmapped += 1;
            *self.undefined.entry("unmapped guest memory".into()).or_insert(0) += 1;
            out.fill(0);
            return true;
        }
        unsafe { std::ptr::copy_nonoverlapping(::platform::guestspace::host(addr as u64) as *const u8, out.as_mut_ptr(), out.len()) };
        for (k, b) in out.iter_mut().enumerate() {
            if let Some(&x) = self.writes.get(&(addr + k as u64)) {
                *b = x;
            }
        }
        true
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        for (k, &b) in data.iter().enumerate() {
            self.writes.insert(addr + k as u64, b);
        }
    }

    fn texel(&mut self, t: &[u32; 8], x: u32, y: u32, z: u32, level: u32) -> Option<[u32; 4]> {
        let base = Tsharp::decode(t).base;
        if level == 0 {
            if let Some(v) = self.texels.get(&(base, x, y)) {
                return Some(*v);
            }
        }
        // (Mip levels past 0 as the GPU holds them: depth pyramids the culls sample.)
        if z != 0 {
            // (A 3D image's slice or an array's layer past 0, as the GPU holds it; layer z of
            // an array view counts from its base layer.)
            let ts = Tsharp::decode(t);
            let zz = if ts.ty == 10 { z } else { z + ts.base_array };
            let got = self
                .slices
                .entry((ts.base, level))
                .or_insert_with(|| {
                    super::images::with(|im| im.snapshot_slices(&ts, level, slice_budget()))
                        .ok()
                        .map(|(data, width, height, n, texel)| (Img { data, width, height, texel }, n))
                })
                .as_ref()
                .map(|(img, n)| slice_texel(img, *n, x, y, zz));
            return match got {
                Some(v) => v,
                None => {
                    *self.undefined.entry(format!("{:#x} format {} slice/layer {z} (3D or array: not read)", ts.base, ts.format)).or_insert(0) += 1;
                    None
                }
            };
        }
        let Some(img) = self.image(t, level) else {
            self.missing_images += 1;
            let ts = Tsharp::decode(t);
            *self.undefined.entry(format!("{:#x} format {} level {level} (no GPU copy)", ts.base, ts.format)).or_insert(0) += 1;
            return None;
        };
        if x >= img.width || y >= img.height {
            return None;
        }
        let o = ((y * img.width + x) * img.texel) as usize;
        let mut raw = [0u32; 4];
        for k in 0..img.texel as usize {
            raw[k / 4] |= (img.data[o + k] as u32) << (8 * (k % 4));
        }
        Some(raw)
    }

    fn store_texel(&mut self, t: &[u32; 8], x: u32, y: u32, z: u32, level: u32, raw: [u32; 4]) {
        if z != 0 || level != 0 {
            return;
        }
        let base = Tsharp::decode(t).base;
        self.written_images.insert(base, *t);
        self.texels.insert((base, x, y), raw);
    }
}

/// Interpreter registers after the dump instruction (`DS_DUMP`), per wave:
/// (VGPRs, SGPRs, executions).
type Dump = HashMap<u32, (Vec<[u32; 64]>, [u32; 128], u32)>;

pub struct Pending {
    env: Env,
    groups: usize,
    errors: Vec<String>,
    steps: u64,
    addr: u64,
    dump: Option<(u32, [u32; 3], Dump, usize)>,
    /// The workgroup's size in threads (texel differences are listed by group).
    local: [u32; 3],
    /// The dispatch's resources as the translation binds them (reported
    /// with differences).
    resources: Vec<String>,
}

/// Interprets a sample of the dispatch's workgroups (call before the GPU
/// dispatch, with earlier GPU work completed).
pub fn prepare(cp: &Cp, groups: [u32; 3], initiator: u32) -> Option<Pending> {
    // (The calling thread may flush denormals, as the title's do; the interpreter's arithmetic
    // is Rust's, with the program's own modes on top.)
    #[cfg(all(unix, target_arch = "x86_64"))]
    let (before, _back) = {
        use crate::platform::fpu;
        struct Back(fpu::Controls);
        impl Drop for Back {
            fn drop(&mut self) {
                // SAFETY: the controls this thread had.
                unsafe { fpu::set(self.0) }
            }
        }
        let c = fpu::controls();
        // SAFETY: the defaults: exceptions masked, rounding to nearest, denormals kept.
        unsafe { fpu::set(fpu::GUEST) };
        (c.mxcsr, Back(c))
    };
    let p = interpret(cp, groups, initiator);
    #[cfg(all(unix, target_arch = "x86_64"))]
    if p.is_some() && before & 0x8040 != 0 {
        crate::info!("emu check: this thread flushes denormals (MXCSR {before:#x}); the interpreter did not");
    }
    p
}

fn interpret(cp: &Cp, groups: [u32; 3], initiator: u32) -> Option<Pending> {
    let c = cfg()?;
    if groups.contains(&0) {
        // An empty (indirect) dispatch: nothing to compare.
        return None;
    }
    // Sizes in threads (USE_THREAD_DIMENSIONS): the workgroups they make, the last one partial.
    let sized = initiator & (1 << 5) != 0;
    let threads = if sized { groups } else { [0; 3] };
    let groups: [u32; 3] = std::array::from_fn(|k| if sized { groups[k].div_ceil((cp.reg(Space::Sh, 0x207 + k as u32) & 0xFFFF).max(1)) } else { groups[k] });
    let total = groups[0] as u64 * groups[1].max(1) as u64 * groups[2].max(1) as u64;
    if total < c.min_groups {
        return None;
    }
    let addr = cs_addr(cp);
    *DONE.lock().unwrap().get_or_insert_with(HashMap::new).entry(addr).or_insert(0) += 1;
    // `DS_EMU_STOP=sync|prep|snap` (diagnosis): the check ends after that stage (the sync
    // before it; `prepare_compute`; reading back every image the dispatch binds).
    let stop = std::env::var("DS_EMU_STOP").unwrap_or_default();
    if stop == "sync" {
        return None;
    }
    let (insts, _) = match super::shaders::program(addr) {
        Ok(p) => p,
        Err(e) => {
            crate::warn!("emu check: {e}");
            return None;
        }
    };
    // The program, for offline disassembly.
    if let (Some(dir), Some(last)) = (crate::run_dir(), insts.last()) {
        let size = (last.pc + 4 * last.len as u32) as u64;
        if super::cp::guest_readable(addr, size) {
            let sdir = dir.join("shaders");
            let _ = std::fs::create_dir_all(&sdir);
            let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u8, size as usize) };
            let _ = std::fs::write(sdir.join(format!("{addr:012x}.bin")), bytes);
        }
    }
    let prepared = super::shaders::prepare_compute(cp, initiator & (1 << 15) == 0);
    // `DS_EMU_RES_DUMP=1`: each buffer the dispatch binds, as it reads before the GPU runs, to
    // emucheck_<shader>_<n>_res<slot>_<address>.bin (up to 64 MiB each).
    if let (Ok(p), Some(dir)) = (prepared.as_ref(), crate::run_dir()) {
        if std::env::var("DS_EMU_RES_DUMP").ok().as_deref() == Some("1") {
            let k = RES_SEQ.fetch_add(1, Ordering::Relaxed);
            for (slot, r) in p.resources.iter().enumerate() {
                if let super::shaders::Resolved::Buffer(v) = r {
                    let n = v.extent().min(64 << 20);
                    if n > 0 && super::cp::guest_readable(v.base, n) {
                        let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(v.base as u64) as *const u8, n as usize) }.to_vec();
                        let _ = std::fs::write(dir.join(format!("emucheck_{addr:x}_{k}_res{slot}_{:x}.bin", v.base)), bytes);
                    }
                }
            }
        }
    }
    // `DS_EMU_IMG_HASH=1`: each image the dispatch binds, as the GPU holds it before the dispatch
    // runs: a hash of mip 0 and its share of zero bytes.
    if let Ok(p) = prepared.as_ref() {
        if std::env::var("DS_EMU_IMG_HASH").ok().as_deref() == Some("1") {
            for (slot, r) in p.resources.iter().enumerate() {
                if let super::shaders::Resolved::Image(ts) = r {
                    match super::images::with(|im| im.snapshot_raw_level(ts, 0)) {
                        Ok((data, w, h, _)) => {
                            let hash = data.chunks(8).fold(0xcbf2_9ce4_8422_2325u64, |h, c| {
                                let mut x = [0u8; 8];
                                x[..c.len()].copy_from_slice(c);
                                (h ^ u64::from_le_bytes(x)).wrapping_mul(0x100_0000_01b3)
                            });
                            let zero = data.iter().filter(|&&b| b == 0).count() as f64 / data.len().max(1) as f64;
                            crate::info!("emu image: cs {addr:#x} slot {slot} {:#x} {w}x{h} hash {:08x} zero {:.1}%", ts.base, hash as u32, 100.0 * zero);
                        }
                        Err(e) => crate::info!("emu image: cs {addr:#x} slot {slot} {:#x}: {e}", ts.base),
                    }
                }
            }
        }
    }
    if stop == "prep" {
        return None;
    }
    if stop == "snap" {
        if let Ok(p) = prepared.as_ref() {
            for r in p.resources.iter() {
                if let super::shaders::Resolved::Image(ts) = r {
                    let _ = super::images::with(|im| im.snapshot_raw_level(ts, 0));
                }
            }
        }
        return None;
    }
    let resources = prepared.map(|p| super::shaders::describe_resources(&p)).unwrap_or_default();
    let sh = |i: u32| cp.reg(Space::Sh, i);
    let rsrc2 = sh(0x213);
    let local = [sh(0x207) & 0xFFFF, sh(0x208) & 0xFFFF, sh(0x209) & 0xFFFF];
    let user: Vec<u32> = (0..16).map(|i| sh(0x240 + i)).collect();
    let launch = rdna::emu::Launch {
        wave64: initiator & (1 << 15) == 0,
        local_size: local,
        rsrc2,
        user,
        group: [0; 3],
        threads,
        lds_bytes: ((rsrc2 >> 15) & 0x1FF) * 512,
        code_base: addr,
        float_mode: (sh(0x212) >> 12) & 0xFF,
        probe: super::shaders::probe_for(addr),
    };
    let n = (c.groups as u64).min(total).max(1);
    let mut env = Env { writes: BTreeMap::new(), images: HashMap::new(), slices: HashMap::new(), texels: HashMap::new(), written_images: HashMap::new(), unmapped: 0, missing_images: 0, undefined: BTreeMap::new() };
    let mut errors = Vec::new();
    let mut steps = 0;
    let mut per_group: Vec<(u64, [u32; 3])> = Vec::new();
    let t0 = std::time::Instant::now();
    // Register dump of one group (DS_DUMP): interpreted with a trace hook;
    // the GPU writes its dump into the cleared debug buffer.
    let dump = super::shaders::dump_for(addr).map(|(pc, g)| {
        let _ = super::exec::debug_dump(true);
        let mut l = launch.clone();
        l.group = g;
        let lanes = if l.wave64 { 64 } else { 32 };
        let mut regs: Dump = HashMap::new();
        // `DS_DUMP_CONTROL=<hex pc>` (diagnosis): the waves of the dumped group that pass that pc
        // and their active lanes (EXEC): '0 invocations dumped' at DS_DUMP's pc means 'not taken'
        // only where an earlier pc shows the group running.
        let control = std::env::var("DS_DUMP_CONTROL").ok().and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok());
        let mut passed = (0u32, 0u32);
        let mut odd_results: Vec<(u32, usize, usize, u32, &'static str)> = Vec::new();
        {
            let mut grp = rdna::emu::Group::new(&insts, &mut env, l);
            let r = &mut regs;
            let c = &mut passed;
            let odd = &mut odd_results;
            let odd_on = std::env::var("DS_DUMP_ODD").is_ok_and(|v| v == "1");
            grp.trace = Some(Box::new(move |w, ins: &rdna::Inst, s: &[u32; 128], v: &[[u32; 64]]| {
                if ins.pc == pc {
                    let e = r.entry(w).or_insert_with(|| (Vec::new(), [0; 128], 0));
                    e.0 = v.to_vec();
                    e.1 = *s;
                    e.2 += 1;
                }
                if odd.len() < 12 && ins.name().is_some_and(|n| n.starts_with("v_") && !n.starts_with("v_cmp") && !n.contains("readlane") && !n.contains("readfirstlane")) {
                    // (DS_DUMP_ODD=1: the first results of the dumped group that are no float
                    // light could be: not finite, or past the largest half float.)
                    let d = ins.vdst() as usize;
                    if odd_on && d < v.len() {
                        let exec = s[126] as u64 | (s[127] as u64) << 32;
                        if let Some(l) = (0..lanes).find(|&l| exec >> l & 1 != 0 && { let f = f32::from_bits(v[d][l]); !f.is_finite() || f.abs() > 65504.0 }) {
                            if !odd.iter().any(|(pc, ..)| *pc == ins.pc) {
                                odd.push((ins.pc, w as usize, l, v[d][l], ins.name().unwrap_or("?")));
                            }
                        }
                    }
                }
                if Some(ins.pc) == control {
                    c.0 += 1;
                    c.1 += s[126].count_ones() + if lanes == 64 { s[127].count_ones() } else { 0 };
                }
            }));
            if let Err(e) = grp.run(50_000_000) {
                errors.push(format!("dump group {g:?}: {e}"));
            }
            steps += grp.steps;
        }
        // `DS_DUMP_MEM=<sgpr>:<hex bytes>`: the guest memory the 64-bit address in that SGPR
        // pair of the first wave points at, as the dispatch will read it (a program's constant
        // table), to emucheck_<shader>_<n>_mem.bin.
        if let (Some((_, s, _)), Ok(v)) = (regs.get(&0), std::env::var("DS_DUMP_MEM")) {
            let mut it = v.split(':');
            let r = it.next().and_then(|x| x.trim().parse::<usize>().ok());
            let n = it.next().and_then(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok());
            if let (Some(r), Some(n), Some(dir)) = (r.filter(|&r| r < 127), n.filter(|&n| n > 0 && n <= 1 << 20), crate::run_dir()) {
                let a = s[r] as u64 | (s[r + 1] as u64) << 32;
                if super::cp::guest_readable(a, n) {
                    let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, n as usize) };
                    let k = MEM_SEQ.fetch_add(1, Ordering::Relaxed);
                    let _ = std::fs::write(dir.join(format!("emucheck_{addr:x}_{k}_mem.bin")), bytes);
                    crate::info!("emu check: cs {addr:#x}: {n:#x} bytes at s[{r}:{}] = {a:#x} written (dump {k})", r + 1);
                }
            }
        }
        for (pc, w, l, x, name) in &odd_results {
            crate::info!("emu check: cs {addr:#x}: group {g:?} odd result at {pc:#x} {name}: wave {w} lane {l} = {x:#010x} ({}) (interpreter)", f32::from_bits(*x));
        }
        if let Some(cp) = control {
            crate::info!("emu check: cs {addr:#x}: group {g:?} passes control pc {cp:#x} in {} wave step(s), {} active lane(s) in all (interpreter)", passed.0, passed.1);
        }
        (pc, g, regs, lanes)
    });
    // `DS_DUMP_ALL=1` with `DS_DUMP` and `DS_DUMP_V`: every interpreted group's waves log those
    // VGPRs at the dump's address (the interpreter's values only; it matches the GPU where
    // the dump's own group was compared).
    let dump_all = std::env::var("DS_DUMP_ALL").ok().as_deref() == Some("1");
    let dump_v: Vec<usize> = std::env::var("DS_DUMP_V").map(|l| l.split([';', ' ', '.']).filter_map(|x| x.trim().trim_start_matches('v').parse::<usize>().ok()).collect()).unwrap_or_default();
    // (`ordered`: one data share through the groups, in launch order when all are interpreted,
    // from the GPU's as the dispatch starts: ordered appends then pack as on the hardware.)
    let mut shared_gds = c.ordered.then(|| unsafe { std::slice::from_raw_parts(super::exec::gds_ptr(), rdna::translate::GDS_BYTES as usize) }.to_vec());
    for k in 0..n {
        let lin = k * total / n + (total / n) / 2;
        let g = [(lin % groups[0] as u64) as u32, ((lin / groups[0] as u64) % groups[1].max(1) as u64) as u32, (lin / (groups[0] as u64 * groups[1].max(1) as u64)) as u32];
        let mut l = launch.clone();
        l.group = g;
        let lanes = if l.wave64 { 64 } else { 32 };
        let seen: std::sync::Arc<std::sync::Mutex<Vec<(usize, Vec<Vec<u32>>)>>> = Default::default();
        let mut grp = rdna::emu::Group::new(&insts, &mut env, l);
        if let (true, Some((pc, _)), false) = (dump_all, super::shaders::dump_for(addr), dump_v.is_empty()) {
            let (seen, dump_v) = (seen.clone(), dump_v.clone());
            grp.trace = Some(Box::new(move |w, ins: &rdna::Inst, _s: &[u32; 128], v: &[[u32; 64]]| {
                if ins.pc == pc {
                    seen.lock().unwrap().push((w as usize, dump_v.iter().map(|&r| v.get(r).map(|x| x[..lanes].to_vec()).unwrap_or_default()).collect()));
                }
            }));
        }
        if let Some(gds) = shared_gds.as_mut() {
            std::mem::swap(&mut grp.gds, gds);
        }
        if let Err(e) = grp.run(50_000_000) {
            errors.push(format!("group {g:?}: {e}"));
        }
        if let Some(gds) = shared_gds.as_mut() {
            std::mem::swap(&mut grp.gds, gds);
        }
        steps += grp.steps;
        per_group.push((grp.steps, g));
        for (w, regs) in seen.lock().unwrap().iter() {
            for (r, vals) in dump_v.iter().zip(regs) {
                let words: Vec<String> = vals.iter().map(|x| format!("{x:08x}")).collect();
                crate::info!("emu check: cs {addr:#x}: group {g:?} wave {w} v{r} at dump: {}", words.join(" "));
            }
        }
    }
    if env.writes.len() < c.min_bytes && env.texels.is_empty() {
        // (Too little written: not compared, not counted.)
        if let Some(d) = DONE.lock().unwrap().as_mut().and_then(|d| d.get_mut(&addr)) {
            *d = d.saturating_sub(1);
        }
        return None;
    }
    // (How uneven the groups are: one that walks on for long holds the whole dispatch.)
    per_group.sort_unstable_by(|a, b| b.cmp(a));
    let median = per_group.get(per_group.len() / 2).map_or(0, |x| x.0);
    crate::info!("emu check: cs {addr:#x}: interpreted {n} of {total} groups ({steps} instructions, {} ms; a group's median {median}, most {:?})", t0.elapsed().as_millis(), &per_group[..per_group.len().min(3)]);
    if stop == "interp" {
        return None;
    }
    Some(Pending { env, groups: n as usize, errors, steps, addr, dump, local, resources })
}

/// Texel (x, y) of slice `z` in slices stored one after another; None outside them.
fn slice_texel(img: &Img, n: u32, x: u32, y: u32, z: u32) -> Option<[u32; 4]> {
    if x >= img.width || y >= img.height || z >= n {
        return None;
    }
    let o = (((z * img.height + y) * img.width + x) * img.texel) as usize;
    let mut raw = [0u32; 4];
    for k in 0..img.texel as usize {
        raw[k / 4] |= (*img.data.get(o + k)? as u32) << (8 * (k % 4));
    }
    Some(raw)
}

/// Groups as "[x,y]" items, at most 96 of them.
fn group_list(g: &std::collections::BTreeSet<(u32, u32)>) -> String {
    let mut v: Vec<String> = g.iter().take(96).map(|(y, x)| format!("[{x},{y}]")).collect();
    if g.len() > 96 {
        v.push(format!("... {} more", g.len() - 96));
    }
    v.join(" ")
}

/// The most bytes of slices one image's level may take when the interpreter reads past slice 0
/// (`DS_EMU_SLICE_BYTES`, default 256 MiB).
fn slice_budget() -> u64 {
    std::env::var("DS_EMU_SLICE_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(256 << 20)
}

/// The reads a dispatch's interpretation could not answer, most first, or None.
fn undefined_line(u: &BTreeMap<String, u32>) -> Option<String> {
    if u.is_empty() {
        return None;
    }
    let mut v: Vec<_> = u.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    Some(v.iter().take(6).map(|(k, n)| format!("{k} x{n}")).collect::<Vec<_>>().join(", "))
}

/// Compares the interpreter's writes with the GPU's (after the dispatch completed).
pub fn compare(p: Pending) {
    let addr = p.addr;
    // (A DS_DUMP pc list: this check's pc is in `p.dump`; the next check takes the next pc.)
    if p.dump.is_some() {
        super::shaders::dump_step();
    }
    for e in p.errors.iter().take(5) {
        crate::warn!("emu check: cs {addr:#x}: {e}");
    }
    // (A difference there would be none: the interpreter went on with zeros. The register dump
    // below still runs: its own group may not reach those reads.)
    let undefined = undefined_line(&p.env.undefined);
    if let Some(line) = &undefined {
        crate::warn!("emu check: cs {addr:#x}: writes not compared: reads the interpreter cannot answer: {line}");
    }
    let (no_images, no_writes): (HashMap<u64, [u32; 8]>, BTreeMap<u64, u8>) = (HashMap::new(), BTreeMap::new());
    let written_images = if undefined.is_some() { &no_images } else { &p.env.written_images };
    let writes = if undefined.is_some() { &no_writes } else { &p.env.writes };
    // Texels.
    for (&base, t) in written_images {
        let ts = Tsharp::decode(t);
        let gpu = super::images::with(|im| im.snapshot_raw(&ts));
        let (data, width, _height, texel) = match gpu {
            Ok(x) => x,
            Err(e) => {
                crate::warn!("emu check: cs {addr:#x}: image {base:#x} unreadable: {e}");
                continue;
            }
        };
        let mask = |k: usize| -> u32 {
            let bytes = (texel as usize).saturating_sub(4 * k).min(4);
            if bytes >= 4 { u32::MAX } else { (1u32 << (8 * bytes)) - 1 }
        };
        let (mut n, mut bad) = (0u64, 0u64);
        let mut first = Vec::new();
        // (Groups by (y, x) of the texels, for a 2D dispatch over the image.)
        let mut bad_groups = std::collections::BTreeSet::new();
        let mut keys: Vec<_> = p.env.texels.keys().filter(|k| k.0 == base).copied().collect();
        keys.sort_by_key(|k| (k.2, k.1));
        for key in keys {
            let want = p.env.texels[&key];
            let (x, y) = (key.1, key.2);
            let o = ((y * width + x) * texel) as usize;
            let mut got = [0u32; 4];
            for k in 0..texel as usize {
                got[k / 4] |= (data.get(o + k).copied().unwrap_or(0) as u32) << (8 * (k % 4));
            }
            n += 1;
            let differs = (0..4).any(|k| (want[k] ^ got[k]) & mask(k) != 0);
            if differs {
                bad += 1;
                bad_groups.insert((y / p.local[1].max(1), x / p.local[0].max(1)));
                if first.len() < 12 {
                    first.push(format!("({x},{y}) cpu {:x} gpu {:x}", want[0] & mask(0), got[0] & mask(0)));
                }
            }
        }
        let level = if bad == 0 { "I" } else { "W" };
        let msg = format!("emu check: cs {addr:#x}: image {base:#x}: {n} texels from {} groups, {bad} differ{}", p.groups, if first.is_empty() { String::new() } else { format!(": {}", first.join(" ")) });
        if !bad_groups.is_empty() {
            crate::info!("emu check: cs {addr:#x}: image {base:#x}: texels differ in {} group(s) [x, y]: {}", bad_groups.len(), group_list(&bad_groups));
        }
        if level == "I" {
            crate::info!("{msg}");
        } else {
            crate::warn!("{msg}");
        }
    }
    // Buffer bytes.
    let (mut n, mut bad) = (0u64, 0u64);
    let mut first = Vec::new();
    for (&a, &b) in writes {
        if !super::cp::guest_readable(a, 1) {
            continue;
        }
        let g = unsafe { *(::platform::guestspace::host(a as u64) as *const u8) };
        n += 1;
        if g != b {
            bad += 1;
            if first.len() < 12 {
                first.push(format!("{a:#x}: cpu {b:02x} gpu {g:02x}"));
            }
        }
    }
    if n > 0 {
        let msg = format!("emu check: cs {addr:#x}: {n} buffer bytes from {} groups, {bad} differ{}", p.groups, if first.is_empty() { String::new() } else { format!(": {}", first.join(" ")) });
        if bad == 0 {
            crate::info!("{msg}");
        } else {
            // Both versions of the written ranges, for offline comparison
            // (e.g. appended records in another order): segments of
            // [u64 address, u64 length, bytes], interpreter then GPU.
            if let Some(dir) = crate::run_dir() {
                static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let k = SEQ.fetch_add(1, Ordering::Relaxed);
                let (mut cpu, mut gpu) = (Vec::new(), Vec::new());
                let mut it = p.env.writes.iter().peekable();
                while let Some((&a0, _)) = it.peek().map(|(a, b)| (*a, *b)) {
                    let mut seg = Vec::new();
                    let mut a = a0;
                    while let Some((&x, &b)) = it.peek().map(|(x, b)| (*x, *b)) {
                        if x != a {
                            break;
                        }
                        seg.push(b);
                        a += 1;
                        it.next();
                    }
                    if !super::cp::guest_readable(a0, seg.len() as u64) {
                        continue;
                    }
                    let g = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a0 as u64) as *const u8, seg.len()) };
                    for (out, bytes) in [(&mut cpu, &seg[..]), (&mut gpu, g)] {
                        out.extend_from_slice(&a0.to_le_bytes());
                        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                        out.extend_from_slice(bytes);
                    }
                }
                let _ = std::fs::write(dir.join(format!("emucheck_{addr:x}_{k}_cpu.bin")), &cpu);
                let _ = std::fs::write(dir.join(format!("emucheck_{addr:x}_{k}_gpu.bin")), &gpu);
            }
            crate::warn!("{msg}; resources:
      {}", p.resources.join("
      "));
        }
    }
    if let Some((pc, g, regs, lanes)) = &p.dump {
        compare_dump(addr, *pc, *g, regs, *lanes);
    }
    if p.env.unmapped > 0 || p.env.missing_images > 0 {
        crate::warn!("emu check: cs {addr:#x}: {} unmapped reads, {} reads of images without a GPU copy ({} instructions)", p.env.unmapped, p.env.missing_images, p.steps);
    }
}

/// Compares the GPU's register dump (debug buffer) with the interpreter's.
fn compare_dump(addr: u64, pc: u32, g: [u32; 3], regs: &Dump, lanes: usize) {
    let gpu = super::exec::debug_dump(false);
    let stride = rdna::translate::DUMP_STRIDE as usize;
    let mut lines = Vec::new();
    let mut executed = 0;
    let mut waves: Vec<_> = regs.keys().copied().collect();
    waves.sort();
    for w in waves {
        let (v, s, count) = &regs[&w];
        let at = |l: usize, k: usize| gpu[(w as usize * lanes + l) * stride + k];
        let gpu_count: Vec<u32> = (0..lanes).map(|l| at(l, 385)).collect();
        executed += gpu_count.iter().filter(|&&c| c > 0).count();
        if gpu_count.iter().any(|&c| c != *count) {
            lines.push(format!("wave {w}: executed {count} times, GPU lanes {:?}", &gpu_count[..lanes.min(8)]));
        }
        for k in 0..256 {
            // (Lanes outside EXEC at the dump write none: compared are the lanes that did.)
            let bad: Vec<usize> = (0..lanes).filter(|&l| gpu_count[l] > 0 && at(l, k) != v[k][l]).collect();
            if !bad.is_empty() {
                let ex: Vec<String> = bad.iter().take(4).map(|&l| format!("lane {l} cpu {:#x} gpu {:#x}", v[k][l], at(l, k))).collect();
                lines.push(format!("wave {w} v{k}: {} lanes differ ({})", bad.len(), ex.join(", ")));
            }
        }
        for k in 0..128 {
            let want = s[k];
            let got: Vec<u32> = (0..lanes).map(|l| at(l, 256 + k)).collect();
            if got.iter().zip(&gpu_count).all(|(&x, &c)| c == 0 || x == want) {
                continue;
            }
            // Lane masks keep this lane's bit in bit 0 on the GPU.
            let pair = if k % 2 == 0 { (want as u64) | ((s[(k + 1).min(127)] as u64) << 32) } else { ((want as u64) << 32) | s[k - 1] as u64 };
            let mask_ok = got.iter().enumerate().all(|(l, &x)| gpu_count[l] == 0 || x <= 1 && (x as u64) == (pair >> l & 1)) || (k % 2 == 1 && got.iter().all(|&x| x == 0));
            if mask_ok {
                continue;
            }
            let ex: Vec<String> = got.iter().enumerate().filter(|&(l, &x)| gpu_count[l] > 0 && x != want).take(3).map(|(l, x)| format!("lane {l} gpu {x:#x}")).collect();
            lines.push(format!("wave {w} s{k}: cpu {want:#x}, {}", ex.join(", ")));
        }
    }
    // The interpreter's scalar registers of the first wave, whatever they compare as: the
    // dispatch's constants as the program loaded them (reading a program's inputs).
    let at = |w: usize, l: usize, k: usize| gpu[(w * lanes + l) * stride + k];
    if let Some((v, s, _)) = regs.get(&0) {
        let words: Vec<String> = s.iter().map(|x| format!("{x:08x}")).collect();
        crate::info!("emu check: cs {addr:#x}: interpreter SGPRs of wave 0 after {pc:#x}: {}", words.join(" "));
        // `DS_DUMP_V=<vgpr>[;<vgpr>...]`: those VGPRs of the wave's lanes as well.
        if let Ok(list) = std::env::var("DS_DUMP_V") {
            for r in list.split([';', ' ', '.']).filter_map(|x| x.trim().trim_start_matches('v').parse::<usize>().ok()) {
                if let Some(vals) = v.get(r) {
                    let words: Vec<String> = vals.iter().take(lanes).map(|x| format!("{x:08x}")).collect();
                    crate::info!("emu check: cs {addr:#x}: interpreter v{r} of wave 0 lanes 0-{} after {pc:#x}: {}", lanes - 1, words.join(" "));
                }
                // (The GPU's too, "-" where the lane did not run the instruction.)
                if r < 256 {
                    let words: Vec<String> = (0..lanes).map(|l| if at(0, l, 385) > 0 { format!("{:08x}", at(0, l, r)) } else { "-".into() }).collect();
                    crate::info!("emu check: cs {addr:#x}: GPU v{r} of wave 0 after {pc:#x}: {}", words.join(" "));
                }
            }
        }
    }
    if lines.is_empty() {
        crate::info!("emu check: cs {addr:#x}: registers of group {g:?} after {pc:#x} match ({executed} invocations dumped)");
    } else {
        crate::warn!("emu check: cs {addr:#x}: registers of group {g:?} after {pc:#x}: {} difference(s):", lines.len());
        for l in lines.iter().take(40) {
            crate::warn!("    {l}");
        }
    }
}

/// `DS_RACE_WATCH=<shader>`: when that compute shader is dispatched, the
/// first 8 KiB of each buffer it reads are write-protected; the first CPU
/// write to each page is logged with the writer's guest stack (at the next
/// such dispatch). Diagnostic only.
pub fn race_watch(cp: &Cp, initiator: u32) {
    static CFG: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(want) = *CFG.get_or_init(|| std::env::var("DS_RACE_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) else { return };
    let addr = cs_addr(cp);
    if addr != want {
        return;
    }
    for h in crate::exception::race_unwatch() {
        crate::warn!("race watch: cs {addr:#x}: {h}");
    }
    let Ok(p) = super::shaders::prepare_compute(cp, initiator & (1 << 15) == 0) else { return };
    for (i, r) in p.resources.iter().enumerate() {
        if let super::shaders::Resolved::Buffer(v) = r {
            if p.tr.plan.resources[i].read && v.byte_size().is_some_and(|n| n >= 8192) && super::cp::guest_readable(v.base, 8192) {
                crate::exception::race_watch(v.base, 8192);
            }
        }
    }
}

/// `DS_SYNC_BEFORE=<shader>[,...]`: whether this dispatch is of one of those shaders.
pub fn sync_before(cp: &Cp) -> bool {
    static CFG: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let want = CFG.get_or_init(|| {
        std::env::var("DS_SYNC_BEFORE").ok().map(|v| v.split([',', ';']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default()
    });
    !want.is_empty() && want.contains(&cs_addr(cp))
}

/// `DS_SYNC_AFTER=<shader>[,...]`: whether this dispatch is of one of those shaders (the
/// queue's GPU work completes after it, before the command processor goes on).
pub fn sync_after(cp: &Cp) -> bool {
    static CFG: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let want = CFG.get_or_init(|| {
        std::env::var("DS_SYNC_AFTER").ok().map(|v| v.split([',', ';']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default()
    });
    !want.is_empty() && want.contains(&cs_addr(cp))
}

/// `DS_RES_HASH=<shader>[,<shader>...]`: every dispatch of those compute shaders logs a hash of
/// each buffer it reads, as recorded (no wait, no sync: timing is kept). Runs compared frame by
/// frame show where their inputs first differ. Diagnostic only.
pub fn res_hash(cp: &Cp, initiator: u32) {
    static CFG: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let want = CFG.get_or_init(|| {
        std::env::var("DS_RES_HASH").ok().map(|v| v.split([',', ';']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default()
    });
    if want.is_empty() {
        return;
    }
    let addr = cs_addr(cp);
    if !want.contains(&addr) {
        return;
    }
    static SEQ: std::sync::Mutex<Option<HashMap<u64, u64>>> = std::sync::Mutex::new(None);
    let n = {
        let mut g = SEQ.lock().unwrap();
        let c = g.get_or_insert_with(HashMap::new).entry(addr).or_insert(0);
        *c += 1;
        *c
    };
    let Ok(p) = super::shaders::prepare_compute(cp, initiator & (1 << 15) == 0) else { return };
    let mut parts = Vec::new();
    for (i, r) in p.resources.iter().enumerate() {
        if let super::shaders::Resolved::Buffer(v) = r {
            if !p.tr.plan.resources[i].read {
                continue;
            }
            let size = v.byte_size().unwrap_or(0).min(64 << 20);
            if size > 0 && super::cp::guest_readable(v.base, size) {
                let s = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(v.base as u64) as *const u8, size as usize) };
                let h = s.chunks(8).fold(0xcbf2_9ce4_8422_2325u64, |h, c| {
                    let mut w = [0u8; 8];
                    w[..c.len()].copy_from_slice(c);
                    (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100_0000_01b3)
                });
                parts.push(format!("r{i}:{:08x}", h as u32));
            }
        }
    }
    crate::info!("res hash: cs {addr:#x} #{n} {}", parts.join(" "));
}

/// `DS_RACE_CHECK=<shader>`: when that compute shader is dispatched, hashes
/// the buffers it reads (per 64 KiB chunk), waits 30 ms and hashes them
/// again: changes mean another agent (CPU threads) was still writing the
/// inputs when the dispatch consumed them. Diagnostic only.
pub fn race_check(cp: &Cp, initiator: u32) {
    static CFG: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(want) = *CFG.get_or_init(|| std::env::var("DS_RACE_CHECK").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) else { return };
    let addr = cs_addr(cp);
    if addr != want {
        return;
    }
    let Ok(p) = super::shaders::prepare_compute(cp, initiator & (1 << 15) == 0) else { return };
    const CHUNK: u64 = 64 << 10;
    let mut ranges = Vec::new();
    for (i, r) in p.resources.iter().enumerate() {
        if let super::shaders::Resolved::Buffer(v) = r {
            if !p.tr.plan.resources[i].read {
                continue;
            }
            let size = v.byte_size().unwrap_or(0).min(64 << 20);
            if size > 0 && super::cp::guest_readable(v.base, size) {
                ranges.push((i, v.base, size));
            }
        }
    }
    let hash = |a: u64, n: u64| -> u64 {
        let s = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, n as usize) };
        s.chunks(8).fold(0xcbf2_9ce4_8422_2325u64, |h, c| {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100_0000_01b3)
        })
    };
    let snap: Vec<Vec<u64>> = ranges.iter().map(|&(_, b, n)| (0..n.div_ceil(CHUNK)).map(|k| hash(b + k * CHUNK, CHUNK.min(n - k * CHUNK))).collect()).collect();
    std::thread::sleep(std::time::Duration::from_millis(30));
    // Scalar data (user data and s_load results resolved at record time).
    if let Ok(p2) = super::shaders::prepare_compute(cp, initiator & (1 << 15) == 0) {
        let diff: Vec<usize> = (0..p.sgpr_data.len().min(p2.sgpr_data.len())).filter(|&k| p.sgpr_data[k] != p2.sgpr_data[k]).collect();
        if !diff.is_empty() {
            let ex: Vec<String> = diff.iter().take(8).map(|&k| format!("[{k}] {:#x} -> {:#x}", p.sgpr_data[k], p2.sgpr_data[k])).collect();
            crate::warn!("race check: cs {addr:#x}: {} scalar data dword(s) changed within 30 ms of recording: {}", diff.len(), ex.join(", "));
        }
    }
    for (&(i, b, n), before) in ranges.iter().zip(&snap) {
        let changed: Vec<u64> = (0..n.div_ceil(CHUNK)).filter(|&k| hash(b + k * CHUNK, CHUNK.min(n - k * CHUNK)) != before[k as usize]).collect();
        if !changed.is_empty() {
            crate::warn!("race check: cs {addr:#x} resource {i} ({b:#x}, {n} bytes): {} of {} chunks changed within 30 ms of the dispatch (first at +{:#x})", changed.len(), n.div_ceil(CHUNK), changed[0] * CHUNK);
        }
    }
}

#[cfg(test)]
mod undefined_tests {
    #[test]
    fn reads_without_an_answer_are_named_most_first_and_stop_the_comparison() {
        let mut u = std::collections::BTreeMap::new();
        assert_eq!(super::undefined_line(&u), None);
        u.insert("0x1b59b2a000 format 175 slice/layer 3 (3D or array: not read)".to_string(), 7);
        u.insert("unmapped guest memory".to_string(), 40);
        let line = super::undefined_line(&u).unwrap();
        assert!(line.starts_with("unmapped guest memory x40, 0x1b59b2a000"), "{line}");
    }

    #[test]
    fn differing_groups_are_listed_by_x_and_y_and_cut_after_96() {
        let mut g = std::collections::BTreeSet::new();
        g.insert((39u32, 83u32));
        g.insert((32, 70));
        assert_eq!(super::group_list(&g), "[70,32] [83,39]");
        let many: std::collections::BTreeSet<(u32, u32)> = (0..100).map(|i| (0, i)).collect();
        assert!(super::group_list(&many).ends_with("... 4 more"));
    }

    #[test]
    fn a_slice_past_the_first_is_read_where_it_lies_and_none_outside() {
        // 3x2 texels of R16, 4 slices: texel value = slice*100 + y*10 + x.
        let mut data = Vec::new();
        for z in 0..4u16 {
            for y in 0..2u16 {
                for x in 0..3u16 {
                    data.extend_from_slice(&(z * 100 + y * 10 + x).to_le_bytes());
                }
            }
        }
        let img = super::Img { data, width: 3, height: 2, texel: 2 };
        assert_eq!(super::slice_texel(&img, 4, 2, 1, 3), Some([312, 0, 0, 0]));
        assert_eq!(super::slice_texel(&img, 4, 0, 0, 1), Some([100, 0, 0, 0]));
        assert_eq!(super::slice_texel(&img, 4, 0, 0, 4), None);
        assert_eq!(super::slice_texel(&img, 4, 3, 0, 0), None);
    }
}
