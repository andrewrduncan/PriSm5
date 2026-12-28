//! Module loading, relocation, import resolution and code patching.

use crate::mem::{self, MEM, PAGE, VmaKind};
use crate::patch::{PatchStats, Patcher};
use crate::tls::{self, TlsModule};
use parking_lot::{Mutex, RwLock};
use sce_elf::{DynamicInfo, Module, PF_R, PF_W, PF_X, Phdr, reloc};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const TRAMPOLINE_SPACE: u64 = 0x10000;
const PT_GNU_RELRO: u32 = 0x6474_E552;
const PT_NOTE: u32 = 4;

/// NT_GNU_BUILD_ID descriptor of a PT_NOTE segment (PS5 module fingerprint).
fn build_id(m: &Module) -> Option<Vec<u8>> {
    for (i, ph) in m.phdrs.iter().enumerate() {
        if ph.p_type != PT_NOTE {
            continue;
        }
        let d = m.segment_data(i)?;
        let mut o = 0usize;
        while o + 12 <= d.len() {
            let namesz = u32::from_le_bytes(d[o..o + 4].try_into().ok()?) as usize;
            let descsz = u32::from_le_bytes(d[o + 4..o + 8].try_into().ok()?) as usize;
            let ty = u32::from_le_bytes(d[o + 8..o + 12].try_into().ok()?);
            let name_end = o + 12 + namesz;
            let desc = (name_end + 3) & !3;
            if namesz == 0 || desc + descsz > d.len() {
                break;
            }
            if ty == 3 && &d[o + 12..name_end] == b"GNU\0" {
                return Some(d[desc..desc + descsz].to_vec());
            }
            o = (desc + descsz + 3) & !3;
        }
    }
    None
}

pub struct LoadedModule {
    pub name: String,
    pub file_name: String,
    pub handle: i32,
    pub base: u64,
    pub image_size: u64,
    pub size: u64,
    pub entry: u64,
    pub init: Option<u64>,
    pub fini: Option<u64>,
    pub is_main: bool,
    pub dynamic: DynamicInfo,
    pub phdrs: Vec<Phdr>,
    pub tls: Option<TlsModule>,
    pub eh_frame_hdr: Option<(u64, u64)>,
    pub eh_frame: Option<(u64, u64)>,
    pub proc_param: Option<u64>,
    pub exports: HashMap<(String, String), u64>,
    pub code: (u64, u64),
    pub fingerprint: [u8; 20],
}

impl LoadedModule {
    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.base + self.size
    }
}

pub static MODULES: RwLock<Vec<Arc<LoadedModule>>> = RwLock::new(Vec::new());

pub fn module_at(addr: u64) -> Option<Arc<LoadedModule>> {
    MODULES.read().iter().find(|m| m.contains(addr)).cloned()
}

pub fn main_module() -> Option<Arc<LoadedModule>> {
    MODULES.read().iter().find(|m| m.is_main).cloned()
}

/// Human-readable location of an address (guest module offset, stub, or host).
pub fn describe_addr(addr: u64) -> String {
    if let Some(m) = module_at(addr) {
        let name = if m.is_main { "eboot" } else { m.name.as_str() };
        return format!("{}+{:#x}", name, addr - m.base);
    }
    if let Some(s) = STUBS.lock().describe(addr) {
        return s;
    }
    let host = crate::exception::host_image();
    if addr >= host.0 && addr < host.1 {
        return format!("prism5+{:#x}", addr - host.0);
    }
    format!("{addr:#x}")
}

fn prot_from_flags(flags: u32) -> u32 {
    let mut p = 0;
    if flags & PF_R != 0 {
        p |= mem::PROT_CPU_READ;
    }
    if flags & PF_W != 0 {
        p |= mem::PROT_CPU_WRITE;
    }
    if flags & PF_X != 0 {
        p |= mem::PROT_CPU_EXEC | mem::PROT_CPU_READ;
    }
    p
}

/// The order to run the libraries' init functions in, as the console's dynamic linker starts
/// them: each after the libraries it links to (whose exported libraries it imports, as
/// `resolve_import` links them: the title's libc.prx serves `libSceLibcInternal` too) or names
/// as needed modules (`DT_NEEDED_MODULE`); otherwise in the order the executable lists them as
/// needed modules, then in the given order. (A title's own libc.prx must start before a library
/// whose static constructors call its `__cxa_atexit`: started after one, libc found its static
/// exit-handler table full of that library's entries and its heap's own first registration went
/// to `malloc`, which needed the heap being set up: a wait for itself. Neither a list sorted by
/// file name nor the executable's own list put `libc.prx` first.) A dependency cycle keeps the
/// order it was met in.
pub fn init_order(main: &LoadedModule, libs: &[Arc<LoadedModule>]) -> Vec<usize> {
    let name = |m: &LoadedModule| m.dynamic.module_info.as_ref().map(|r| r.name.clone()).unwrap_or_else(|| m.name.clone());
    let names: Vec<String> = libs.iter().map(|m| name(m)).collect();
    let find = |r: &sce_elf::ModuleRef| names.iter().position(|n| *n == r.name);
    let exporter = |lib: &str| libs.iter().position(|m| m.dynamic.export_libs.iter().any(|e| e.name == lib));
    let deps: Vec<Vec<usize>> = libs
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let linked = m.dynamic.import_libs.iter().filter_map(|l| exporter(&l.name).or_else(|| (l.name == "libSceLibcInternal").then(|| exporter("libc")).flatten()));
            let mut d: Vec<usize> = m.dynamic.needed_modules.iter().filter_map(find).chain(linked).filter(|&j| j != i).collect();
            d.sort_unstable();
            d.dedup();
            d
        })
        .collect();
    let mut order = Vec::with_capacity(libs.len());
    let mut seen = vec![false; libs.len()];
    fn visit(i: usize, deps: &[Vec<usize>], seen: &mut [bool], order: &mut Vec<usize>) {
        if seen[i] {
            return;
        }
        seen[i] = true;
        for &d in &deps[i] {
            visit(d, deps, seen, order);
        }
        order.push(i);
    }
    for i in main.dynamic.needed_modules.iter().filter_map(find).chain(0..libs.len()) {
        visit(i, &deps, &mut seen, &mut order);
    }
    crate::info!(
        "module init order: {}",
        order.iter().map(|&i| format!("{} (after {:?})", names[i], deps[i].iter().map(|&j| names[j].as_str()).collect::<Vec<_>>())).collect::<Vec<_>>().join(", ")
    );
    order
}

/// Loads (maps and copies) a module without relocating it.
#[cfg(windows)]
pub fn load(path: &Path, is_main: bool) -> Result<Arc<LoadedModule>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    load_bytes(bytes, path, is_main)
}

/// `load` of a module's bytes read already (from the game's archive); `path` names it.
pub fn load_bytes(bytes: Vec<u8>, path: &Path, is_main: bool) -> Result<Arc<LoadedModule>, String> {
    // (A decrypted SELF container: the ELF it holds, rebuilt as `dsconfig::self_file` does;
    // issue #8.)
    let bytes = if dsconfig::self_file::is_self(&bytes) {
        let elf = dsconfig::self_file::decrypted_elf(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        crate::info!("{}: a SELF container with decrypted segments: its ELF rebuilt ({} bytes)", path.display(), elf.len());
        elf
    } else {
        bytes
    };
    // (Native arm64: the module's code translated, placed after its image.)
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let translated = crate::native::translate(&bytes, &path.display().to_string())?;
    let m = Module::parse(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let dynamic = m.dynamic().map_err(|e| format!("{}: {e}", path.display()))?;
    let image_size = m.image_span(PAGE);
    let size = image_size + TRAMPOLINE_SPACE;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let size = size.max(translated.span());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if is_main {
        let mut named: Vec<u64> = Vec::new();
        for (i, ph) in m.phdrs.iter().enumerate().filter(|(_, ph)| ph.p_type == sce_elf::PT_LOAD && ph.p_flags & PF_X != 0) {
            named.extend(m.segment_data(i).map(|d| crate::moduleplace::named(&d[..d.len().min(ph.p_filesz as usize)])).unwrap_or_default());
        }
        named.sort_unstable();
        let st = mem::MEM.lock();
        let base = crate::moduleplace::base(&named, |b| st.vmas_over(b, b + crate::moduleplace::ROOM).next().is_none());
        drop(st);
        mem::set_module_base(base);
        if base != mem::MODULE_BASE {
            crate::info!("modules at {base:#x}: the title's code names addresses at or near the usual {:#x} ({named:x?})", mem::MODULE_BASE);
        }
    }
    let base = {
        let (mut st, base) = mem::lock_image_mapping_plan(
            |st| if is_main { Some(mem::module_base()) } else { st.find_free(mem::module_base(), size, 0x10_0000, mem::module_end()) },
            |_, base| base.map_or_else(gpu_backend::TicketSet::default, |base| mem::image_mapping_tickets_for(&[(base, size)])),
        );
        let base = base.ok_or("no module space")?;
        st.map(base, size, VmaKind::Module, mem::PROT_CPU_READ | mem::PROT_CPU_WRITE, 0, 0, &path.display().to_string())
            .map_err(|e| format!("mapping module: {e:?}"))?;
        base
    };
    let mut code = (0, 0);
    let mut tls_mod = None;
    let mut eh_frame_hdr = None;
    let mut proc_param = None;
    for (i, ph) in m.phdrs.iter().enumerate() {
        match ph.p_type {
            sce_elf::PT_LOAD | sce_elf::PT_SCE_RELRO => {
                if let Some(data) = m.segment_data(i) {
                    // (A damaged file: never past the image.)
                    if ph.p_vaddr + data.len() as u64 > image_size {
                        return Err(format!("{}: segment {i} is larger than its memory", path.display()));
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), ::platform::guestspace::host(((base + ph.p_vaddr)) as u64) as *mut u8, data.len());
                    }
                }
                if ph.p_flags & PF_X != 0 {
                    code = (base + ph.p_vaddr, base + ph.p_vaddr + ph.p_memsz);
                }
            }
            sce_elf::PT_TLS if ph.p_memsz > 0 => {
                tls_mod = Some(tls::register_module(base + ph.p_vaddr, ph.p_filesz, ph.p_memsz, ph.p_align, ph.p_vaddr));
            }
            sce_elf::PT_GNU_EH_FRAME => eh_frame_hdr = Some((base + ph.p_vaddr, ph.p_memsz)),
            sce_elf::PT_SCE_PROCPARAM => proc_param = Some(base + ph.p_vaddr),
            _ => {}
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    crate::native::place(base, &translated).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = dynamic
        .module_info
        .as_ref()
        .map(|mi| mi.name.clone())
        .unwrap_or_else(|| path.file_stem().unwrap().to_string_lossy().into_owned());
    let mut exports = HashMap::new();
    for s in &dynamic.symbols {
        if !s.is_defined() || s.bind() == sce_elf::STB_LOCAL {
            continue;
        }
        if let Some((nid, lib, _)) = sce_elf::nid::split_symbol(&s.name) {
            if let Some(l) = dynamic.export_lib_by_id(lib) {
                exports.insert((l.name.clone(), nid.to_string()), base + s.value);
            }
        }
    }
    let eh_frame = eh_frame_hdr.and_then(|(hdr, _)| eh_frame_extent(hdr));
    let mut fingerprint = [0u8; 20];
    if let Some(fp) = dynamic.fingerprint.clone().or_else(|| build_id(&m)) {
        let n = fp.len().min(20);
        fingerprint[..n].copy_from_slice(&fp[..n]);
    }
    let lm = Arc::new(LoadedModule {
        handle: MODULES.read().len() as i32 + 1,
        file_name: path.file_name().unwrap().to_string_lossy().into_owned(),
        name,
        base,
        image_size,
        size,
        entry: base + m.ehdr.e_entry,
        init: dynamic.init.map(|v| base + v),
        fini: dynamic.fini.map(|v| base + v),
        is_main,
        phdrs: m.phdrs.clone(),
        tls: tls_mod,
        eh_frame_hdr,
        eh_frame,
        proc_param,
        exports,
        code,
        fingerprint,
        dynamic,
    });
    crate::info!(
        "loaded {} ({}) at {:#x} size {:#x} entry {:#x} exports {} tls {:?}",
        lm.name,
        lm.file_name,
        base,
        size,
        lm.entry,
        lm.exports.len(),
        lm.tls.map(|t| (t.index, t.offset, t.mem_size))
    );
    MODULES.write().push(lm.clone());
    Ok(lm)
}

/// Finds the address and size of `.eh_frame` from the header's pointer.
fn eh_frame_extent(hdr: u64) -> Option<(u64, u64)> {
    unsafe {
        let enc = *(::platform::guestspace::host(((hdr + 1)) as u64) as *const u8);
        let ptr = match enc {
            0x1B => (hdr + 4).wrapping_add(*(::platform::guestspace::host(((hdr + 4)) as u64) as *const i32) as i64 as u64),
            0x03 => *(::platform::guestspace::host(((hdr + 4)) as u64) as *const u32) as u64,
            _ => return None,
        };
        // Walk records until the zero terminator.
        let mut p = ptr;
        for _ in 0..10_000_000u32 {
            let len = *(::platform::guestspace::host(p as u64) as *const u32) as u64;
            if len == 0 {
                return Some((ptr, p + 4 - ptr));
            }
            if len == 0xFFFF_FFFF {
                return Some((ptr, 0));
            }
            p += 4 + len;
        }
        Some((ptr, 0))
    }
}

// ---------------------------------------------------------------------------
// Unresolved import stubs

pub struct Stubs {
    code_base: u64,
    code_cap: u64,
    code_used: u64,
    data_base: u64,
    data_used: u64,
    by_key: HashMap<(String, String, bool), u64>,
    labels: Vec<(u64, u64, String)>,
}

pub static STUBS: std::sync::LazyLock<Mutex<Stubs>> = std::sync::LazyLock::new(|| {
    Mutex::new(Stubs { code_base: 0, code_cap: 0, code_used: 0, data_base: 0, data_used: 0, by_key: HashMap::new(), labels: Vec::new() })
});

const STUB_CODE_SPACE: u64 = 0x10_0000;
const STUB_DATA_SPACE: u64 = 0x10_0000;

impl Stubs {
    fn ensure(&mut self) {
        if self.code_base == 0 {
            let mut st = MEM.lock();
            self.code_base = st
                .alloc_internal(STUB_CODE_SPACE, mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_CPU_EXEC, "import-stubs")
                .expect("stub space");
            self.code_cap = STUB_CODE_SPACE;
            // Data stubs: inaccessible so any use faults and is reported.
            self.data_base = st.alloc_internal(STUB_DATA_SPACE, 0, "unresolved-data").expect("stub data space");
        }
    }

    fn get(&mut self, nid: &str, lib: &str, importer: &str, is_data: bool) -> u64 {
        self.ensure();
        let key = (lib.to_string(), nid.to_string(), is_data);
        if let Some(&a) = self.by_key.get(&key) {
            return a;
        }
        let label = format!("unresolved {} [{}]", crate::hle::describe_nid(nid), lib);
        let addr = if is_data {
            let a = self.data_base + self.data_used;
            self.data_used += 0x40;
            assert!(self.data_used <= STUB_DATA_SPACE);
            self.labels.push((a, 0x40, label));
            a
        } else {
            let mut list = crate::hle::UNRESOLVED.write();
            let index = list.len() as u64;
            list.push(crate::hle::Unresolved {
                nid: nid.to_string(),
                lib: lib.to_string(),
                importer: importer.to_string(),
                is_data,
            });
            let a = self.code_base + self.code_used;
            self.code_used += 32;
            assert!(self.code_used <= self.code_cap);
            crate::hle::UNRESOLVED_STUBS.write().push(self.code_base + self.code_used - 32);
            let code = crate::hle::unresolved_stub_code(index);
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), ::platform::guestspace::host(a as u64) as *mut u8, code.len()) };
            self.labels.push((a, 32, label));
            a
        };
        self.by_key.insert(key, addr);
        addr
    }

    pub fn describe(&self, addr: u64) -> Option<String> {
        self.labels.iter().find(|(a, n, _)| addr >= *a && addr < *a + *n).map(|(_, _, l)| l.clone())
    }
}

// ---------------------------------------------------------------------------
// Linking

#[derive(Default, Debug, Clone)]
pub struct LinkStats {
    pub lle: usize,
    pub hle: usize,
    pub unresolved: usize,
    pub weak_null: usize,
}

fn resolve_import(m: &LoadedModule, sym: &sce_elf::Symbol, stats: &mut LinkStats) -> u64 {
    let Some((nid, lib_id, _mod_id)) = sce_elf::nid::split_symbol(&sym.name) else {
        crate::warn!("{}: non-NID import symbol '{}'", m.name, sym.name);
        stats.unresolved += 1;
        return STUBS.lock().get(&sym.name, "?", &m.name, sym.sym_type() == sce_elf::STT_OBJECT);
    };
    let lib = m.dynamic.import_lib_by_id(lib_id).map(|l| l.name.as_str()).unwrap_or("?");
    // 1. LLE exports
    {
        let mods = MODULES.read();
        for other in mods.iter() {
            if let Some(&a) = other.exports.get(&(lib.to_string(), nid.to_string())) {
                stats.lle += 1;
                return a;
            }
        }
    }
    // 2. HLE
    if let Some(e) = crate::hle::registry().lookup(lib, nid) {
        stats.hle += 1;
        return e.addr;
    }
    // 3. libSceLibcInternal is served by the title's libc.prx (same NIDs).
    if lib == "libSceLibcInternal" {
        let mods = MODULES.read();
        for other in mods.iter() {
            if let Some(&a) = other.exports.get(&("libc".to_string(), nid.to_string())) {
                stats.lle += 1;
                return a;
            }
        }
    }
    if sym.bind() == sce_elf::STB_WEAK {
        stats.weak_null += 1;
        crate::debug!("{}: weak import {} [{}] unresolved -> 0", m.name, crate::hle::describe_nid(nid), lib);
        return 0;
    }
    stats.unresolved += 1;
    let is_data = sym.sym_type() == sce_elf::STT_OBJECT;
    crate::debug!("{}: unresolved {} [{}] data={}", m.name, crate::hle::describe_nid(nid), lib, is_data);
    STUBS.lock().get(nid, lib, &m.name, is_data)
}

/// Applies all relocations of a loaded module.
pub fn relocate(m: &LoadedModule) -> Result<LinkStats, String> {
    let mut stats = LinkStats::default();
    let mut cache: HashMap<usize, u64> = HashMap::new();
    let own_tls = m.tls.map(|t| t.index).unwrap_or(0);
    // `DS_DUMP_IMPORTS=<file>`: each import slot as "<module> <slot offset> <NID> <library>"
    // (diagnosis: finding a library's call sites in a disassembly through its PLT slots).
    let mut dump = std::env::var_os("DS_DUMP_IMPORTS")
        .and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
    for r in m.dynamic.relas.iter().chain(m.dynamic.plt_relas.iter()) {
        if let Some(f) = dump.as_mut()
            && matches!(r.r_type(), reloc::GLOB_DAT | reloc::JUMP_SLOT)
            && let Some(sym) = m.dynamic.symbols.get(r.sym())
            && !sym.is_defined()
            && let Some((nid, lib_id, _)) = sce_elf::nid::split_symbol(&sym.name)
        {
            use std::io::Write;
            let lib = m.dynamic.import_lib_by_id(lib_id).map(|l| l.name.as_str()).unwrap_or("?");
            let _ = writeln!(f, "{} {:#x} {nid} {lib}", m.name, r.offset);
        }
        if r.offset.checked_add(8).is_none_or(|end| end > m.image_size) {
            return Err(format!("{}: relocation offset {:#x} outside image", m.name, r.offset));
        }
        let target = m.base + r.offset;
        // (Thread-local relocations name their symbol directly; 0: none.)
        let tls_sym = || m.dynamic.symbols.get(r.sym()).ok_or_else(|| format!("{}: bad TLS symbol index {}", m.name, r.sym()));
        let symval = |cache: &mut HashMap<usize, u64>, stats: &mut LinkStats| -> Result<u64, String> {
            let idx = r.sym();
            if let Some(v) = cache.get(&idx) {
                return Ok(*v);
            }
            let sym = m.dynamic.symbols.get(idx).ok_or_else(|| format!("{}: bad symbol index {idx}", m.name))?;
            let v = if sym.is_defined() { m.base + sym.value } else { resolve_import(m, sym, stats) };
            cache.insert(idx, v);
            Ok(v)
        };
        let value: u64 = match r.r_type() {
            reloc::NONE => continue,
            reloc::RELATIVE => m.base.wrapping_add(r.addend as u64),
            reloc::R64 => symval(&mut cache, &mut stats)?.wrapping_add(r.addend as u64),
            reloc::GLOB_DAT | reloc::JUMP_SLOT => symval(&mut cache, &mut stats)?,
            reloc::DTPMOD64 => {
                if r.sym() != 0 {
                    let sym = tls_sym()?;
                    let local = sym.bind() == sce_elf::STB_LOCAL || sym.name.is_empty();
                    if !sym.is_defined() && !local {
                        return Err(format!("{}: imported TLS module symbol {} unsupported", m.name, sym.name));
                    }
                }
                own_tls
            }
            reloc::DTPOFF64 => {
                let sv = if r.sym() != 0 { tls_sym()?.value } else { 0 };
                sv.wrapping_add(r.addend as u64)
            }
            reloc::TPOFF64 => {
                let t = m.tls.ok_or_else(|| format!("{}: TPOFF64 without TLS", m.name))?;
                if t.offset == 0 {
                    return Err(format!("{}: TPOFF64 for dynamically allocated TLS", m.name));
                }
                let sv = if r.sym() != 0 { tls_sym()?.value } else { 0 };
                sv.wrapping_add(r.addend as u64).wrapping_sub(t.offset)
            }
            t => return Err(format!("{}: unsupported relocation type {t}", m.name)),
        };
        unsafe { std::ptr::write_unaligned(::platform::guestspace::host(target as u64) as *mut u64, value) };
    }
    Ok(stats)
}

/// Points the imports of the modules loaded before `new` that `new` exports at it (a module
/// loaded while the game runs: its users were linked to unresolved stubs). Returns the slots
/// changed. Slots on pages made read-only after linking are written with write access lent
/// for the store.
pub fn rebind(new: &LoadedModule) -> usize {
    if new.exports.is_empty() {
        return 0;
    }
    let mods: Vec<Arc<LoadedModule>> = MODULES.read().iter().filter(|m| m.base != new.base).cloned().collect();
    let mut changed = 0;
    for m in &mods {
        for r in m.dynamic.relas.iter().chain(m.dynamic.plt_relas.iter()) {
            if !matches!(r.r_type(), reloc::GLOB_DAT | reloc::JUMP_SLOT | reloc::R64) || r.offset >= m.image_size {
                continue;
            }
            let Some(sym) = m.dynamic.symbols.get(r.sym()) else { continue };
            if sym.is_defined() {
                continue;
            }
            let Some((nid, lib_id, _)) = sce_elf::nid::split_symbol(&sym.name) else { continue };
            let Some(lib) = m.dynamic.import_lib_by_id(lib_id) else { continue };
            let Some(&a) = new.exports.get(&(lib.name.clone(), nid.to_string())) else { continue };
            let value = if r.r_type() == reloc::R64 { a.wrapping_add(r.addend as u64) } else { a };
            let slot = m.base + r.offset;
            if unsafe { std::ptr::read_unaligned(::platform::guestspace::host(slot as u64) as *const u64) } == value {
                continue;
            }
            write_slot(slot, value);
            changed += 1;
        }
    }
    changed
}

/// Stores a u64 at `slot`, lending write access to its page(s) when they lack it.
fn write_slot(slot: u64, value: u64) {
    let (lo, hi) = (mem::align_down(slot, PAGE), mem::align_up(slot + 8, PAGE));
    let mut st = mem::lock_image_mapping_write(&[(lo, hi - lo)]);
    let prot = st.find(slot).filter(|v| v.kind != VmaKind::Reserved).map(|v| v.prot).unwrap_or(mem::PROT_CPU_READ | mem::PROT_CPU_WRITE);
    let lend = prot & mem::PROT_CPU_WRITE == 0;
    if lend {
        let _ = st.protect(lo, hi, prot | mem::PROT_CPU_WRITE);
    }
    unsafe { std::ptr::write_unaligned(::platform::guestspace::host(slot as u64) as *mut u64, value) };
    if lend {
        let _ = st.protect(lo, hi, prot);
    }
}

/// Patches TLS/syscall sites, then applies final protections.
pub fn finalize(m: &LoadedModule) -> Result<PatchStats, String> {
    let mut stats = PatchStats::default();
    let image = unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(m.base as u64) as *mut u8, m.size as usize) };
    let (img, tramp) = image.split_at_mut(m.image_size as usize);
    let ranges = match m.eh_frame_hdr {
        Some((hdr, _)) => {
            let view = crate::ehframe::Image { base: m.base, bytes: unsafe { std::slice::from_raw_parts(::platform::guestspace::host(m.base as u64) as *const u8, m.image_size as usize) } };
            crate::ehframe::function_ranges(&view, hdr - m.base).map_err(|e| format!("{}: eh_frame: {e}", m.name))?
        }
        None => Vec::new(),
    };
    let mut p = Patcher {
        image: img,
        base: m.base,
        tls_slot_disp: crate::patch::teb_tls_slot_offset(tls::slot()),
        tramp_base: m.base + m.image_size,
        tramp,
        tramp_used: 0,
    };
    // (Native arm64: the title's code runs translated, which reads `fs` from the thread's
    // state, so nothing is patched.)
    if cfg!(not(all(target_os = "macos", target_arch = "aarch64"))) {
        p.patch_functions(&ranges, &mut stats);
        // A processor without SSE4A: the title's insertq instructions rewritten (`cpucheck`).
        crate::cpucheck::sse4a_rewrite(&mut p, &ranges, &m.name);
        if m.code.1 > m.code.0 {
            p.patch_raw_fs_zero(m.code.1 - m.base, &mut stats);
        }
        if m.is_main {
            crate::platform::loader_hooks::patch_main(&mut p, &ranges);
        }
    }
    // (Native arm64: what the title's translation patches use, readied.)
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if m.is_main {
        crate::native::title_init(m.base, p.image);
    }
    let tramp_used = p.tramp_used;
    // Protections. Segments can share a page (PS5: the end of .bss and the
    // no-access dynamic-link data), so each page gets the union of the
    // protections of all segments touching it; RELRO then drops write access
    // only on pages that no writable PT_LOAD data shares.
    let mut st = mem::lock_image_mapping_write(&[(m.base, m.size)]);
    let pages = (m.image_size / PAGE) as usize;
    let mut prot = vec![0u32; pages];
    let page_range = |ph: &Phdr| -> (usize, usize) {
        let s = (mem::align_down(ph.p_vaddr, PAGE) / PAGE) as usize;
        let e = (mem::align_up(ph.p_vaddr + ph.p_memsz, PAGE) / PAGE) as usize;
        (s.min(pages), e.min(pages))
    };
    for ph in m.phdrs.iter().filter(|p| p.p_type == sce_elf::PT_LOAD && p.p_memsz > 0) {
        let (s, e) = page_range(ph);
        for p in &mut prot[s..e] {
            *p |= prot_from_flags(ph.p_flags);
        }
    }
    let mut writable_data = vec![false; pages];
    for ph in m.phdrs.iter().filter(|p| p.p_type == sce_elf::PT_LOAD && p.p_flags & PF_W != 0) {
        // Pages holding writable bytes outside any RELRO range must stay writable.
        let relro: Vec<(u64, u64)> = m.phdrs.iter().filter(|r| r.p_type == sce_elf::PT_SCE_RELRO || r.p_type == PT_GNU_RELRO).map(|r| (r.p_vaddr, r.p_vaddr + r.p_memsz)).collect();
        let (s, e) = page_range(ph);
        for i in s..e {
            let (a, b) = ((i as u64) * PAGE, (i as u64 + 1) * PAGE);
            let (a, b) = (a.max(ph.p_vaddr), b.min(ph.p_vaddr + ph.p_memsz));
            if a < b && !relro.iter().any(|&(rs, re)| rs <= a && b <= re) {
                writable_data[i] = true;
            }
        }
    }
    for ph in m.phdrs.iter().filter(|p| (p.p_type == sce_elf::PT_SCE_RELRO || p.p_type == PT_GNU_RELRO) && p.p_memsz > 0) {
        let (s, e) = page_range(ph);
        for i in s..e {
            if !writable_data[i] {
                prot[i] &= !mem::PROT_CPU_WRITE;
            }
        }
    }
    let mut i = 0;
    while i < pages {
        let mut j = i + 1;
        while j < pages && prot[j] == prot[i] {
            j += 1;
        }
        let (start, end) = (m.base + i as u64 * PAGE, m.base + j as u64 * PAGE);
        st.protect(start, end, prot[i]).map_err(|e| format!("{}: protect: {e:?}", m.name))?;
        i = j;
    }
    if tramp_used > 0 {
        st.protect(m.base + m.image_size, m.base + m.size, mem::PROT_CPU_READ | mem::PROT_CPU_EXEC)
            .map_err(|e| format!("{}: protect trampolines: {e:?}", m.name))?;
    }
    drop(st);
    unsafe {
        crate::platform::flush_instruction_cache(m.base, m.size as usize);
    }
    Ok(stats)
}

pub fn report_patch(m: &LoadedModule, s: &PatchStats) {
    crate::info!(
        "{}: patched {} functions: fs:[0] {} (+{} raw), fs:[disp] {}, fs trampolines {}, unpatched fs {}, syscall {}",
        m.name,
        s.functions,
        s.fs_zero,
        s.fs_raw_extra,
        s.fs_disp,
        s.fs_tramp,
        s.fs_unknown.len(),
        s.syscalls.len()
    );
    for (rel, text, range) in s.fs_unknown.iter().take(8) {
        crate::info!("{}+{:#x}: unhandled FS-prefixed decode '{}' in function {:#x}..{:#x} (left unpatched)", m.name, rel, text, range.0, range.1);
    }
    if std::env::var_os("DS_DUMP_FS").is_some() {
        for (rel, _, range) in s.fs_unknown.iter().take(4) {
            crate::patch::dump_around(m.base, *range, *rel);
        }
    }
    for rel in s.syscalls.iter().take(20) {
        crate::info!("{}+{:#x}: syscall replaced by ud2", m.name, rel);
    }
}
