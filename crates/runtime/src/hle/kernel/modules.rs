//! Modules the game loads while it runs (sceKernelLoadStartModule and kin): PRX files of its
//! own (Ratchet & Clank: Rift Apart's UI middleware libcohtml.Prospero.prx and its scripting
//! engine) loaded, linked, patched and started as the boot modules are, and the imports of
//! the modules already running pointed at their exports (`loader::rebind`).

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::loader::{self, LoadedModule};
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::sync::Arc;

/// One load at a time (a module's start may load others: re-entrant on its own thread).
static LOADING: parking_lot::ReentrantMutex<()> = parking_lot::ReentrantMutex::new(());

/// The bytes of the file at guest path `path` (names are case-insensitive, as on the console).
fn read_guest(path: &str) -> Result<Vec<u8>, i32> {
    match super::fs::guest_meta(path) {
        Some((super::fs::Found::Host(p), m)) if !m.is_dir => std::fs::read(p).map_err(|_| ENOENT),
        Some((super::fs::Found::Zar(a, n), m)) if !m.is_dir => a.read_all(n).map_err(|_| ENOENT),
        _ => Err(ENOENT),
    }
}

/// The file a module name names: a path as given; a bare name (Unreal titles pass one) is
/// looked for in the application folder, its sce_module folder, then its other folders.
fn find_module(path: &str) -> Result<(String, Vec<u8>), i32> {
    if path.contains('/') {
        return read_guest(path).map(|b| (path.to_string(), b));
    }
    let mut dirs = vec!["/app0".to_string(), "/app0/sce_module".to_string()];
    dirs.extend(super::fs::guest_subdirs("/app0").into_iter().filter(|d| !d.eq_ignore_ascii_case("sce_module")).map(|d| format!("/app0/{d}")));
    for d in dirs {
        let p = format!("{d}/{path}");
        if let Ok(b) = read_guest(&p) {
            crate::info!("module {path}: found at {p}");
            return Ok((p, b));
        }
    }
    Err(ENOENT)
}

/// Loads, links and patches the module at `path` (once: a module already loaded is returned,
/// and one that failed to link fails again).
fn load(path: &str) -> Result<Arc<LoadedModule>, i32> {
    let file = path.rsplit('/').next().unwrap_or(path);
    if let Some(m) = loader::MODULES.read().iter().find(|m| m.file_name.eq_ignore_ascii_case(file)) {
        return Ok(m.clone());
    }
    if FAILED.lock().iter().any(|f| f.eq_ignore_ascii_case(file)) {
        return Err(ENOEXEC);
    }
    let (path, bytes) = find_module(path)?;
    let path = path.as_str();
    let m = loader::load_bytes(bytes, std::path::Path::new(path), false).map_err(|e| {
        crate::error!("loading module {path}: {e}");
        ENOEXEC
    })?;
    #[cfg(unix)]
    crate::platform::signals::modules(loader::MODULES.read().iter().map(|m| (m.base, m.base + m.size, m.name.clone())).collect());
    if let Err(e) = link(&m) {
        // Not left in the list, where the next load would take it for a loaded one. (Its memory
        // stays mapped: the failure is remembered, so it is spent once.)
        crate::error!("loading module {path}: {e}");
        loader::MODULES.write().retain(|l| l.handle != m.handle);
        FAILED.lock().push(file.to_string());
        #[cfg(unix)]
        crate::platform::signals::modules(loader::MODULES.read().iter().map(|m| (m.base, m.base + m.size, m.name.clone())).collect());
        return Err(ENOEXEC);
    }
    let n = loader::rebind(&m);
    crate::info!("{}: {n} import slots of the running modules now point at it", m.name);
    Ok(m)
}

/// Links and patches a loaded module.
fn link(m: &LoadedModule) -> Result<(), String> {
    let known = crate::hle::UNRESOLVED.read().len();
    let stats = loader::relocate(m).map_err(|e| format!("linking: {e}"))?;
    crate::info!("{}: linked {stats:?}", m.name);
    // (`unresolved.txt` is written before the title runs.)
    let new: Vec<String> = crate::hle::UNRESOLVED.read().iter().skip(known).map(|u| format!("{} [{}]", crate::hle::describe_nid(&u.nid), u.lib)).collect();
    if !new.is_empty() {
        crate::warn!("{}: unresolved imports: {}", m.name, new.join(", "));
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    crate::native::bind_unresolved();
    let patched = loader::finalize(m).map_err(|e| format!("patching: {e}"))?;
    loader::report_patch(m, &patched);
    if !patched.fs_unknown.is_empty() {
        return Err(format!("{} has {} unpatched FS instructions", m.name, patched.fs_unknown.len()));
    }
    Ok(())
}

const ENOEXEC: i32 = 8;

sysv! {
    /// {path, args size, args, flags, options, result of its start}: the module's handle.
    fn sceKernelLoadStartModule(path: *const u8, argc: u64, argv: u64, flags: u32, opt: u64, res: *mut i32) -> i32 {
        if path.is_null() { return sce(EFAULT); }
        let p = cstr(path).to_string();
        let _g = LOADING.lock();
        let m = match load(&p) { Ok(v) => v, Err(e) => {
            crate::warn!("sceKernelLoadStartModule({p}): errno {e}");
            return sce(e);
        } };
        let mut r = 0i32;
        // (Also a module loaded earlier without a start, by sceKernelLoadModule.)
        if mark_started(m.handle) && let Some(init) = m.init {
            crate::info!("starting module {} at {}", m.name, loader::describe_addr(init));
            r = crate::hle::call_guest(init, &[argc, argv]) as i32;
            crate::info!("{} start returned {r:#x}", m.name);
        }
        if !res.is_null() { *res = r; }
        m.handle
    }
    /// Loads without starting (the start runs at the first sceKernelStartModule).
    fn sceKernelLoadModule(path: *const u8, flags: u32, opt: u64) -> i32 {
        if path.is_null() { return sce(EFAULT); }
        let p = cstr(path).to_string();
        let _g = LOADING.lock();
        match load(&p) { Ok(m) => m.handle, Err(e) => sce(e) }
    }
    fn sceKernelStartModule(handle: i32, argc: u64, argv: u64, flags: u32, opt: u64, res: *mut i32) -> i32 {
        let Some(m) = loader::MODULES.read().iter().find(|m| m.handle == handle).cloned() else { return sce(ESRCH) };
        let mut r = 0i32;
        if mark_started(handle) && let Some(init) = m.init {
            r = crate::hle::call_guest(init, &[argc, argv]) as i32;
        }
        if !res.is_null() { *res = r; }
        0
    }
    /// Modules stay loaded (their code may still be referenced); the stop is not run.
    fn sceKernelStopUnloadModule(handle: i32, argc: u64, argv: u64, flags: u32, opt: u64, res: *mut i32) -> i32 {
        if !res.is_null() { *res = 0; }
        if loader::MODULES.read().iter().any(|m| m.handle == handle) { 0 } else { sce(ESRCH) }
    }
    /// The address of `name`'s export in the module (any of its libraries).
    fn sceKernelDlsym(handle: i32, name: *const u8, out: *mut u64) -> i32 {
        if name.is_null() || out.is_null() { return sce(EFAULT); }
        let n = cstr(name);
        let nid = sce_elf::nid::nid_for_name(n);
        let mods = loader::MODULES.read();
        let Some(m) = mods.iter().find(|m| m.handle == handle) else { return sce(ESRCH) };
        match m.exports.iter().find(|((_, k), _)| *k == nid) {
            Some((_, &a)) => { *out = a; 0 }
            None => {
                crate::warn!("sceKernelDlsym({}, {n}): not exported", m.name);
                sce(EINVAL)
            }
        }
    }
}

/// The modules whose start has run or is running, by handle; the boot's too.
static STARTED: Mutex<std::collections::BTreeSet<i32>> = Mutex::new(std::collections::BTreeSet::new());

/// File names of modules that loaded but did not link.
static FAILED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Notes the start of module `handle`; true the first time: the caller runs it.
pub fn mark_started(handle: i32) -> bool {
    STARTED.lock().insert(handle)
}

#[test]
fn a_module_is_started_once() {
    assert!(mark_started(i32::MAX));
    assert!(!mark_started(i32::MAX));
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [sceKernelLoadStartModule, sceKernelLoadModule, sceKernelStartModule, sceKernelStopUnloadModule, sceKernelDlsym]);
}
