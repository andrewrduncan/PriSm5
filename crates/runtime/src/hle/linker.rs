//! Shared native import registry and unresolved-import diagnostics.
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug)]
pub struct Export {
    pub addr: u64,
    pub name: String,
    pub is_data: bool,
}

#[derive(Default)]
pub struct Registry {
    pub by_lib: HashMap<String, HashMap<String, Export>>,
}

impl Registry {
    pub fn func(&mut self, lib: &str, name: &str, addr: u64) {
        let nid = sce_elf::nid::nid_for_name(name);
        self.by_lib
            .entry(lib.to_string())
            .or_default()
            .insert(nid, Export { addr, name: name.to_string(), is_data: false });
    }
    pub fn func_nid(&mut self, lib: &str, nid: &str, label: &str, addr: u64) {
        self.by_lib
            .entry(lib.to_string())
            .or_default()
            .insert(nid.to_string(), Export { addr, name: label.to_string(), is_data: false });
    }
    pub fn data(&mut self, lib: &str, name: &str, addr: u64) {
        let nid = sce_elf::nid::nid_for_name(name);
        self.by_lib
            .entry(lib.to_string())
            .or_default()
            .insert(nid, Export { addr, name: name.to_string(), is_data: true });
    }

    /// Libraries exported by the same system module share one HLE table; PS5
    /// "*.native"/"*_native" library names alias their plain names.
    fn canonical(lib: &str) -> &str {
        match lib {
            "libScePosix" | "libkernel_unity" | "libkernel_cpumode_platform" | "libkernel_pre250mmap"
            | "libkernel_ps2emu" | "libkernel_exception" | "libSceCoredump" | "libkernel_sysc_se" | "libkernel_module_info"
            // (Spider-Man 2 asks for sceKernelGetOperationMode from it.)
            | "libkernel_low_energy_mode" => "libkernel",
            "libSceSaveData_native" => "libSceSaveData",
            "libSceSaveDataDialog.native" => "libSceSaveDataDialog",
            "libSceMsgDialog.native" => "libSceMsgDialog",
            other => other,
        }
    }

    pub fn lookup(&self, lib: &str, nid: &str) -> Option<&Export> {
        if let Some(e) = self.by_lib.get(lib).and_then(|m| m.get(nid)) {
            return Some(e);
        }
        let c = Self::canonical(lib);
        if c != lib {
            if let Some(e) = self.by_lib.get(c).and_then(|m| m.get(nid)) {
                return Some(e);
            }
        }
        // Functions present in both the kernel and POSIX tables.
        if c == "libkernel" {
            return self.by_lib.get("libScePosix").and_then(|m| m.get(nid));
        }
        None
    }
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

pub fn registry() -> &'static Registry {
    REGISTRY.get_or_init(|| {
        let mut r = Registry::default();
        super::register_platform(&mut r);
        r
    })
}

/// NID -> name table for diagnostics (data/ps4-names.txt + data/ps5-names.txt).
pub fn nid_names() -> &'static HashMap<String, String> {
    static NAMES: OnceLock<HashMap<String, String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut m = HashMap::new();
        let lists = [include_str!("../../../../data/ps4-names.txt"), include_str!("../../../../data/ps5-names.txt")];
        for line in lists.iter().flat_map(|l| l.lines()) {
            let n = line.trim();
            if n.is_empty() || n.starts_with('#') || n.contains(' ') || n.ends_with('?') {
                continue;
            }
            m.insert(sce_elf::nid::nid_for_name(n), n.to_string());
        }
        m
    })
}

pub fn describe_nid(nid: &str) -> String {
    match nid_names().get(nid) {
        Some(n) => format!("{n} ({nid})"),
        None => nid.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Unresolved imports

#[derive(Clone, Debug)]
pub struct Unresolved {
    pub nid: String,
    pub lib: String,
    pub importer: String,
    pub is_data: bool,
}

pub static UNRESOLVED: RwLock<Vec<Unresolved>> = RwLock::new(Vec::new());
pub static LENIENT_IMPORTS: AtomicBool = AtomicBool::new(false);
/// Each unresolved function import's stub address (native ARM: bound to `lenient_native` when
/// lenient, as the x86 stub's handler returns 0).
pub static UNRESOLVED_STUBS: RwLock<Vec<u64>> = RwLock::new(Vec::new());

/// Calls of unresolved imports made lenient on native ARM.
static LENIENT_NATIVE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
guest! {
/// An unresolved import's call on native ARM with `DS_LENIENT_IMPORTS=1`: returns 0 (which one
/// is not known here: the list is the run's `unresolved.txt`).
pub extern "sysv64" fn lenient_native(a: u64, b: u64, c: u64) -> u64 {
    let n = LENIENT_NATIVE_CALLS.fetch_add(1, Ordering::Relaxed);
    if n < 4 || n.is_power_of_two() {
        crate::warn!("UNIMPLEMENTED import called (call {}), args {a:#x} {b:#x} {c:#x} -> returning 0 (lenient)", n + 1);
    }
    0
}
}

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".globl ds_unresolved_entry",
    "ds_unresolved_entry:",
    "push rbp",
    "mov rbp, rsp",
    "sub rsp, 64",
    "and rsp, -16",
    "mov [rsp], rdi",
    "mov [rsp+8], rsi",
    "mov [rsp+16], rdx",
    "mov [rsp+24], rcx",
    "mov [rsp+32], r8",
    "mov [rsp+40], r9",
    "mov rdi, rax",
    "mov rsi, rsp",
    "mov rdx, [rbp+8]",
    "call {handler}",
    "mov rsp, rbp",
    "pop rbp",
    "ret",
    handler = sym unresolved_handler,
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    #[cfg_attr(target_os = "macos", link_name = "\x01ds_unresolved_entry")]
    fn ds_unresolved_entry();
}
// (No title imports without title code: x86-64 only.)
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn ds_unresolved_entry() {
    crate::hostarch::no_title_code("an unresolved title import")
}

/// Calls of each unresolved import so far (`unresolved_handler`), by its index; past the end: the last.
static UNRESOLVED_CALLS: [std::sync::atomic::AtomicU32; 4096] = [const { std::sync::atomic::AtomicU32::new(0) }; 4096];

guest! {
extern "sysv64" fn unresolved_handler(index: u64, args: *const u64, ret: u64) -> u64 {
    // (Lenient: the first calls of each are told, then every power of two; GTA VI makes thousands a
    // second of one, 190,000 lines of a 5-minute log.)
    if LENIENT_IMPORTS.load(Ordering::Relaxed) {
        let n = UNRESOLVED_CALLS[(index as usize).min(UNRESOLVED_CALLS.len() - 1)].fetch_add(1, Ordering::Relaxed);
        if n >= 4 && !n.is_power_of_two() {
            return 0;
        }
    }
    let info = UNRESOLVED.read().get(index as usize).cloned();
    let a = unsafe { std::slice::from_raw_parts(args, 6) };
    let (desc, lib, importer) = match &info {
        Some(u) => (describe_nid(&u.nid), u.lib.clone(), u.importer.clone()),
        None => (format!("#{index}"), "?".into(), "?".into()),
    };
    let caller = crate::loader::describe_addr(ret);
    if LENIENT_IMPORTS.load(Ordering::Relaxed) {
        crate::warn!(
            "UNIMPLEMENTED {desc} [{lib}] imported by {importer}, called from {caller}, args {:#x} {:#x} {:#x} {:#x} -> returning 0 (lenient)",
            a[0],
            a[1],
            a[2],
            a[3]
        );
        return 0;
    }
    crate::error!(
        "UNIMPLEMENTED {desc} [{lib}] imported by {importer}, called from {caller}, args {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
        a[0],
        a[1],
        a[2],
        a[3],
        a[4],
        a[5]
    );
    crate::fatal_exit(0xD530, "unimplemented import called");
}
}

/// Builds a 24-byte trap stub: `mov rax, index; jmp [rip+0]; dq ds_unresolved_entry`.
pub fn unresolved_stub_code(index: u64) -> [u8; 24] {
    let mut c = [0u8; 24];
    c[0] = 0x48;
    c[1] = 0xB8;
    c[2..10].copy_from_slice(&index.to_le_bytes());
    c[10] = 0xFF;
    c[11] = 0x25;
    c[12..16].copy_from_slice(&0u32.to_le_bytes());
    c[16..24].copy_from_slice(&(ds_unresolved_entry as usize as u64).to_le_bytes());
    c
}


/// Missing imports already implemented under another library's name: `IMPORTS_TSV=<lib \t nid \t
/// games> cargo test --release -p prism5 imports_elsewhere -- --ignored --nocapture` prints, for
/// each (library, NID) the registry does not resolve, the libraries that do export that NID.
#[cfg(test)]
mod elsewhere {
    #[test]
    #[ignore]
    fn imports_elsewhere() {
        crate::hle::kernel::time::init();
        let r = super::registry();
        let tsv = std::fs::read_to_string(std::env::var("IMPORTS_TSV").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../imports-missing.tsv").into())).unwrap();
        let (mut total, mut found) = (0, 0);
        for line in tsv.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 3 || r.lookup(f[0], f[1]).is_some() {
                continue;
            }
            total += 1;
            let mut libs: Vec<(&str, &str)> = r.by_lib.iter().filter_map(|(l, m)| m.get(f[1]).map(|e| (l.as_str(), e.name.as_str()))).collect();
            libs.sort();
            if !libs.is_empty() {
                found += 1;
                println!("ELSEWHERE {}\t{}\t{:?}\t{}", f[0], f[1], libs, f[2]);
            }
        }
        println!("ELSEWHERE missing {total}, of which {found} exported by another library");
    }

    /// libkernel_low_energy_mode is libkernel's (Spider-Man 2's first stop, 2026-12-22).
    #[test]
    fn the_low_energy_mode_library_is_the_kernel_s() {
        crate::hle::kernel::time::init();
        let nid = sce_elf::nid::nid_for_name("sceKernelGetOperationMode");
        assert!(super::registry().lookup("libkernel_low_energy_mode", &nid).is_some());
    }
}
