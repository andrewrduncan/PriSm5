//! Native arm64 macOS: the title's code runs translated ahead of time (`recomp`).
//!
//! - Each module is translated when it is loaded ([`translate`]), and its translation (the
//!   module's *blob*) placed at a fixed distance after its image ([`place`]); the loader
//!   reserves the room ([`Translated::span`]).
//! - The host functions the title can call (the HLE's, and the few the runtime hands it, such
//!   as the exit callback) are bound to bridges ([`bind_host`]): the title calls them as it
//!   calls its own functions.
//! - Each thread that runs title code has a `Cpu` of its own (the guest's registers while host
//!   code runs, its thread pointer as `fs_base`) and a stack for the title ([`call`]).

use recomp::state::Cpu;
use std::cell::RefCell;

/// A module's translation, before it is placed.
pub struct Translated {
    tr: recomp::translate::Translation,
    /// The image, for code translated at run time (given to the loaded module).
    more: std::sync::Mutex<Option<Box<recomp::translate::More>>>,
}

impl Translated {
    /// The room the module and its translation take from the image's base.
    pub fn span(&self) -> u64 {
        self.tr.blob_offset + self.code_len()
    }
    /// The blob's pages and the room after it for code translated at run time.
    fn code_len(&self) -> u64 {
        (4 * self.tr.code.len() as u64 + ROOM).next_multiple_of(crate::mem::PAGE)
    }
}

/// Room after each translation for the code it lacks, translated when first reached.
const ROOM: u64 = 16 << 20;

/// Where translations are kept (per title; none: translated at every start).
static CACHE_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

pub fn set_cache_dir(dir: std::path::PathBuf) {
    // (The translator's key read now, at start-up, before a rebuild could replace the
    // executable under a run that translates later.)
    translator_key();
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = CACHE_DIR.set(dir);
    }
}

/// What every translation depends on besides its module: this executable (the translator).
fn translator_key() -> u64 {
    static KEY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KEY.get_or_init(|| {
        std::env::current_exe().and_then(std::fs::read).map(|b| recomp::cache::hash(&b, 0x7472)).unwrap_or_else(|e| {
            crate::warn!("translation cache: reading this executable: {e}");
            0
        })
    })
}

#[cfg(feature = "metal-native")]
static METAL_CPU_PATCHES: std::sync::OnceLock<recomp::patches::Title> = std::sync::OnceLock::new();

/// Reuse the title pack's verified worker poll sites on the translated CPU path.
#[cfg(feature = "metal-native")]
pub fn set_metal_cpu_patches(id: &str) {
    if std::env::var_os("DS_TITLEFIX").is_some_and(|value| value == "0") {
        return;
    }
    if let Some(mut title) = recomp::patches::for_title(id) {
        use recomp::patches::Kind;
        title.patches.retain(|patch| matches!(patch.kind, Kind::SpinIdle | Kind::SpinWork));
        if !title.patches.is_empty() {
            let _ = METAL_CPU_PATCHES.set(title);
        }
    }
}

#[cfg(feature = "metal-native")]
extern "C" fn metal_cpu_patch(_cpu: *mut Cpu, event: u64) {
    use recomp::patches::event;
    match event & 255 {
        event::IDLE => crate::jobidle::wait_hook(std::ptr::null(), 0),
        event::WORK => crate::jobidle::run_hook(std::ptr::null(), 0),
        _ => {}
    }
}

/// Translates a module (its ELF file), or loads its translation kept from an earlier start.
pub fn translate(elf: &[u8], name: &str) -> Result<Translated, String> {
    let t = std::time::Instant::now();
    let img = recomp::image::Image::from_file(elf.to_vec()).map_err(|e| format!("{name}: {e}"))?;
    let tk = translator_key();
    let module = std::path::Path::new(name).file_name().and_then(|module| module.to_str()).unwrap_or("module");
    #[cfg(feature = "metal-native")]
    let (patches, patch_key) = (|| {
        let title = METAL_CPU_PATCHES.get()?;
        let expected = title.patches.iter().filter(|patch| patch.module == module).count();
        if expected == 0 {
            return None;
        }
        let (applied, report) = recomp::patches::Applied::for_module(title, module, &img);
        for line in report {
            crate::info!("{module}: {line}");
        }
        if applied.call_sites().count() == expected {
            crate::jobidle::enable();
            Some((applied, recomp::cache::hash(title.file.as_bytes(), 0x6d6574616c)))
        } else {
            None
        }
    })().unwrap_or_default();
    #[cfg(not(feature = "metal-native"))]
    let (patches, patch_key) = (recomp::patches::Applied::default(), 0);
    let key = recomp::cache::hash(elf, tk ^ patch_key);
    let file = CACHE_DIR.get().filter(|_| tk != 0).map(|d| d.join(format!("{module}-{key:016x}.bin")));
    if let Some(tr) = file.as_deref().and_then(|f| recomp::cache::load(f, key, recomp::translate::blob_offset(&img))) {
        crate::info!("{name}: translation loaded ({} KiB) in {:.2?}", 4 * tr.code.len() / 1024, t.elapsed());
        let more = recomp::translate::More::patched(img, patches).map_err(|e| format!("{name}: {e}"))?;
        return Ok(Translated { tr, more: std::sync::Mutex::new(Some(Box::new(more))) });
    }
    let tr = recomp::translate::translate_patched(&img, &patches).map_err(|e| format!("{name}: translating: {e}"))?;
    if let Some(f) = &file {
        // (Translations of this module by an earlier translator: gone.)
        let prefix = format!("{}-", f.file_name().unwrap().to_string_lossy().rsplit_once('-').unwrap().0);
        if let Ok(rd) = std::fs::read_dir(f.parent().unwrap()) {
            for e in rd.flatten() {
                if e.file_name().to_string_lossy().starts_with(&prefix) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        if let Err(e) = recomp::cache::save(f, key, &tr) {
            crate::warn!("{name}: keeping the translation: {e}");
        }
    }
    crate::info!(
        "{name}: translated {} functions, {} instructions ({} left to trap) into {} KiB in {:.2?}",
        tr.stats.functions,
        tr.stats.instructions,
        tr.stats.untranslated_count(),
        4 * tr.code.len() / 1024,
        t.elapsed()
    );
    let more = recomp::translate::More::patched(img, patches).map_err(|e| format!("{name}: {e}"))?;
    Ok(Translated { tr, more: std::sync::Mutex::new(Some(Box::new(more))) })
}

/// Places a module's translation after its image at `base` (the loader has reserved
/// [`Translated::span`] there) and makes it the code of `[base, base + blob offset)`.
pub fn place(base: u64, t: &Translated) -> Result<(), String> {
    let at = base + t.tr.blob_offset;
    let len = t.code_len();
    unsafe {
        // (The reservation's pages there give way to a mapping that can be written while it
        // runs: MAP_JIT, which can't be MAP_FIXED, so placed by hint.)
        libc::munmap(at as *mut _, len as usize);
        let p = libc::mmap(at as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0);
        if p as u64 != at {
            return Err(format!("the translation's place {at:#x} is taken ({p:?})"));
        }
        recomp::rt::write_code(at, &t.tr.code);
    }
    let code_len = 4 * t.tr.code.len() as u64;
    let more = t.more.lock().unwrap().take();
    recomp::rt::register(recomp::rt::Loaded { base, span: t.tr.blob_offset, code: at, entries: t.tr.entries.clone(), code_len, stubs: t.tr.stubs, pcmap: t.tr.pcmap.clone(), more, room: len - code_len });
    Ok(())
}

/// Lets the title call host function `f` (at its own address).
pub fn bind_host(f: u64) {
    recomp::native::bind_host(f, f);
}

/// Binds every host function the HLE registry exports.
pub fn bind_hle() {
    let mut n = 0;
    for lib in crate::hle::registry().by_lib.values() {
        for e in lib.values().filter(|e| !e.is_data) {
            bind_host(e.addr);
            n += 1;
        }
    }
    crate::info!("{n} host functions bound for translated code");
}

/// A thread's state for running title code.
struct Guest {
    cpu: Box<Cpu>,
    _lookup: Box<[[u64; 2]]>,
    stack: Stack,
}

/// A title thread's stack: its mapping (guard page first), unmapped when the thread ends (it
/// ends on its host stack, `thread::ds_guest_thread_exit`).
struct Stack {
    base: u64,
    len: u64,
}

impl Drop for Stack {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len as usize) };
    }
}

/// The calling title thread's stack as (lowest address, size), guard page excluded: what the
/// title asks its thread's attributes for (`thread::current_stack`).
pub fn guest_stack() -> Option<(u64, u64)> {
    GUEST.try_with(|g| g.borrow().as_ref().map(|g| (g.stack.base + crate::mem::PAGE, g.stack.len - crate::mem::PAGE))).ok().flatten()
}

thread_local! {
    static GUEST: RefCell<Option<Guest>> = const { RefCell::new(None) };
}

/// Makes this thread able to run title code: its `Cpu` with thread pointer `tp` and a stack
/// for the title of `stack` bytes (its own mapping, a guard page below).
pub fn enter_thread(tp: u64, stack: u64) {
    let stack = stack.next_multiple_of(crate::mem::PAGE).max(256 << 10);
    let guard = crate::mem::PAGE;
    let base = unsafe { libc::mmap(std::ptr::null_mut(), (stack + guard) as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert!(base != libc::MAP_FAILED, "a stack for the title");
    unsafe { libc::mprotect(base, guard as usize, libc::PROT_NONE) };
    let top = base as u64 + guard + stack;
    let mut lookup = recomp::rt::new_lookup();
    let mut cpu = Box::new(Cpu { fs_base: tp, ..Default::default() });
    cpu.gpr[4] = top - 64;
    cpu.interp = recomp::interp::entry as *const () as u64;
    cpu.resolve = recomp::rt::resolve as *const () as u64;
    cpu.lookup = lookup.as_mut_ptr() as u64;
    #[cfg(feature = "metal-native")]
    if METAL_CPU_PATCHES.get().is_some() {
        cpu.patch = metal_cpu_patch as *const () as u64;
    }
    recomp::native::set_current(&mut *cpu);
    GUEST.with(|g| *g.borrow_mut() = Some(Guest { cpu, _lookup: lookup, stack: Stack { base: base as u64, len: stack + guard } }));
}

/// Calls title function `entry` on this thread with integer arguments `args`; its rax. The
/// thread must have [`enter_thread`]ed (a host thread that hasn't gets a `Cpu` without a thread
/// pointer).
pub fn call(entry: u64, args: &[u64]) -> u64 {
    call_on(entry, args, None)
}

/// [`call`] with the title's stack pointer at `top` (a fiber's first run on its context).
pub fn call_on_stack(entry: u64, args: &[u64], top: u64) -> u64 {
    call_on(entry, args, Some(top))
}

fn call_on(entry: u64, args: &[u64], top: Option<u64>) -> u64 {
    // A host function given where the title's would be (a guest thread of the runtime's own,
    // AvPlayer's event thread; a callback of ours): called as itself (`guest!` functions are
    // plain C here), on this host stack.
    if !recomp::rt::is_guest(entry) {
        assert!(args.len() <= 6, "a host function called as guest code with {} arguments", args.len());
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        let f: extern "C" fn(u64, u64, u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(entry as usize) };
        return f(a(0), a(1), a(2), a(3), a(4), a(5));
    }
    let cpu: *mut Cpu = GUEST.with(|g| {
        let mut g = g.borrow_mut();
        if g.is_none() {
            drop(g);
            crate::warn!("title code called on a thread without a guest state: {entry:#x}");
            enter_thread(0, 1 << 20);
            return GUEST.with(|g| &mut *g.borrow_mut().as_mut().unwrap().cpu as *mut Cpu);
        }
        &mut *g.as_mut().unwrap().cpu as *mut Cpu
    });
    // (The `Cpu` stays where it is while title code runs, which may call back in here.)
    let cpu = unsafe { &mut *cpu };
    let Some(top) = top else { return recomp::native::call(cpu, entry, args) };
    let rsp = std::mem::replace(&mut cpu.gpr[4], top);
    let r = recomp::native::call(cpu, entry, args);
    // (The thread's `Cpu`, which a fiber's code may have moved to.)
    unsafe { (*recomp::native::current()).gpr[4] = rsp };
    r
}

/// For the signal handler: an unaligned ordered access in translated code, done and fixed so
/// it doesn't fault again.
pub unsafe fn fix_fault(sig: i32, ctx: *mut libc::c_void) -> bool {
    if sig == libc::SIGTRAP
        && let Some(m) = recomp::rt::take_miss()
    {
        // (Before the fatal report: what dispatch found no translation for.)
        let s = format!("translated code reached {m:#x}, which has no translation\n");
        unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
    }
    sig == libc::SIGBUS && unsafe { recomp::rt::fix_unaligned(ctx) }
}
