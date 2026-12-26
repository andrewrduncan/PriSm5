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
            // (Titles ask it for sceKernelGetOperationMode.)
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

/// Per unresolved import (by its index in `UNRESOLVED`, the first `LENIENT_NAMED`): how many
/// times it was called, so the log names the import (native ARM).
pub const LENIENT_NAMED: usize = 256;
static LENIENT_CALLS: [std::sync::atomic::AtomicU64; LENIENT_NAMED] = [const { std::sync::atomic::AtomicU64::new(0) }; LENIENT_NAMED];

fn lenient_named(i: usize, a: u64, b: u64, c: u64) -> u64 {
    let n = LENIENT_CALLS[i].fetch_add(1, Ordering::Relaxed);
    if n < 2 || n.is_power_of_two() {
        let what = UNRESOLVED.read().get(i).map(|u| format!("{} [{}]", describe_nid(&u.nid), u.lib)).unwrap_or_default();
        crate::warn!("UNIMPLEMENTED {what} called (call {}), args {a:#x} {b:#x} {c:#x} -> returning 0 (lenient)", n + 1);
    }
    0
}

guest! {
    extern "sysv64" fn lenient_at<const I: usize>(a: u64, b: u64, c: u64) -> u64 {
        lenient_named(I, a, b, c)
    }
}

/// The host function an unresolved import with index `i` is bound to when lenient.
pub fn lenient_for(i: usize) -> u64 {
    macro_rules! table {
        ($($n:literal)*) => { [$(lenient_at::<$n> as usize as u64),*] };
    }
    static T: std::sync::LazyLock<Vec<u64>> = std::sync::LazyLock::new(|| {
        let mut v = Vec::with_capacity(LENIENT_NAMED);
        v.extend_from_slice(&table!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
            64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
            96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127
            128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159
            160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191
            192 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223
            224 225 226 227 228 229 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245 246 247 248 249 250 251 252 253 254 255));
        v
    });
    T.get(i).copied().unwrap_or(lenient_native as usize as u64)
}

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


#[cfg(test)]
mod kernel_aliases {
    /// libkernel_low_energy_mode is libkernel's: a title that asks it for a function gets the kernel's.
    #[test]
    fn the_low_energy_mode_library_is_the_kernel_s() {
        crate::hle::kernel::time::init();
        let nid = sce_elf::nid::nid_for_name("sceKernelGetOperationMode");
        assert!(super::registry().lookup("libkernel_low_energy_mode", &nid).is_some());
    }
}
