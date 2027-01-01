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

/// The running title's patches for its translation (`recomp::patches`).
static TITLE: std::sync::OnceLock<Option<recomp::patches::Title>> = std::sync::OnceLock::new();

/// The running title (its ID): its patches apply to the modules translated from now on.
/// `PRISM5_PATCHES=0` leaves them all out, `PRISM5_PATCHES_OFF=<name part>,...` those whose
/// names hold one (to compare, or to look for a patch's harm).
pub fn set_title(id: &str) {
    let mut t = recomp::patches::for_title(id);
    if std::env::var("PRISM5_PATCHES").is_ok_and(|v| v == "0") {
        t = None;
    }
    if let (Some(t), Ok(off)) = (&mut t, std::env::var("PRISM5_PATCHES_OFF")) {
        t.patches.retain(|p| !off.split(',').any(|x| !x.is_empty() && p.name.contains(x)));
    }
    // (Each `hook`'s handler found by name; a patch whose handler isn't one is left out.)
    let mut hooks = Vec::new();
    if let Some(t) = &mut t {
        t.patches.retain(|p| match &p.handler {
            Some(h) if hook_named(h).is_none() => {
                crate::warn!("{id}: patch [{}] ({}:{}): no runtime function {h}: left out", p.name, t.file, p.line);
                false
            }
            _ => true,
        });
        hooks = t.patches.iter().map(|p| p.handler.as_deref().and_then(hook_named)).collect();
    }
    match &t {
        Some(t) => crate::info!("{id}: {} translation patches ({})", t.patches.len(), t.file),
        None => crate::info!("{id}: no translation patches"),
    }
    let _ = HOOKS.set(hooks);
    let _ = TITLE.set(t);
}

/// A runtime function a title's `hook` patch calls: the title's 16 general registers in
/// encoding order (rax, rcx, ..., r15), which it may change, and the patch's index.
type Hook = guest_ty!(fn(*const u64, u32));

/// Each patch's hook (by its index in the title's file), and the part of the runtime it
/// belongs to.
static HOOKS: std::sync::OnceLock<Vec<Option<(Hook, &'static str)>>> = std::sync::OnceLock::new();

/// The runtime functions title patches may name (`handler`), with the part of the runtime
/// each belongs to (`title_init` readies the parts a title's patches use).
fn hook_named(name: &str) -> Option<(Hook, &'static str)> {
    use crate::dispmode as d;
    let f: Hook = match name {
        "dispmode::hook_display" => d::hook_display,
        "dispmode::hook_rax" => d::hook_rax,
        "dispmode::hook_r15" => d::hook_r15,
        "dispmode::hook_snapshot" => d::hook_snapshot,
        "dispmode::hook_render_size" => d::hook_render_size,
        "dispmode::hook_ctor_sizes" => d::hook_ctor_sizes,
        "dispmode::hook_targets" => d::hook_targets,
        "dispmode::hook_size_getter" => d::hook_size_getter,
        "dispmode::hook_ui_canvas" => d::hook_ui_canvas,
        // (The x86 build's title fixes, `titlefix`, as hooks.)
        "gamestep::after_step" => return Some((crate::gamestep::after_step, "gamestep")),
        "cullread::wait_hook" => return Some((crate::cullread::wait_hook, "cullread")),
        "cullread::mask_wait_cull" => return Some((crate::cullread::mask_wait_cull, "cullread")),
        "cullread::mask_wait_read" => return Some((crate::cullread::mask_wait_read, "cullread")),
        "cullread::mask_wait_draw" => return Some((crate::cullread::mask_wait_draw, "cullread")),
        "cullread::decal_mask_wait" => return Some((crate::cullread::decal_mask_wait, "cullread")),
        "vgdiag::list_hook" => return Some((crate::vgdiag::list_hook, "vgdiag")),
        "vgdiag::reset_hook" => return Some((crate::vgdiag::reset_hook, "vgdiag")),
        "vgdiag::enable_hook" => return Some((crate::vgdiag::enable_hook, "vgdiag")),
        "vgdiag::pool_hook" => return Some((crate::vgdiag::pool_hook, "vgdiag")),
        "devices::rad_speaker_hook" => return Some((crate::hle::libs::devices::rad_speaker_hook, "devices")),
        "titlefix::cmesh_unload_hook" => return Some((crate::titlefix::cmesh_unload_hook, "titlefix")),
        "gtaslots::missing_item" => return Some((crate::gtaslots::missing_item, "gtaslots")),
        "nbasize::settings_made" => return Some((crate::nbasize::settings_made, "nbasize")),
        "gtasize::scales_set" => return Some((crate::gtasize::scales_set, "gtasize")),
        _ => return None,
    };
    Some((f, "dispmode"))
}

/// Readies the parts of the runtime the title's `hook` patches use, once its main module is
/// loaded at `base` (`image` its bytes as loaded).
pub fn title_init(base: u64, image: &[u8]) {
    let parts: std::collections::BTreeSet<&str> = HOOKS.get().into_iter().flatten().flatten().map(|h| h.1).collect();
    for part in parts {
        match part {
            "dispmode" => {
                crate::pcsettings::convar::init(base, image);
                crate::dispmode::init();
            }
            "gamestep" => crate::gamestep::init(base),
            _ => {}
        }
    }
}

/// What a title's patch calls (`Cpu::patch`): `arg`'s low byte is a `recomp::patches::event`,
/// the patch's index above it.
extern "C" fn patch_event(cpu: *mut Cpu, arg: u64) {
    match arg & 0xff {
        recomp::patches::event::IDLE => crate::jobidle::idle(),
        recomp::patches::event::WORK => crate::jobidle::work(),
        recomp::patches::event::UNREAL_RANGE => crate::uerange::start_loaded(unsafe { &mut (*cpu).gpr[(arg >> 8) as usize & 15] }),
        recomp::patches::event::HOOK => {
            let Some(Some((f, _))) = HOOKS.get().and_then(|h| h.get((arg >> 8) as usize)) else { return };
            let cpu = unsafe { &mut *cpu };
            // (As the x86 build's hooks have them, `patch::Patcher::hook`: rsp as its trampoline
            // saw it, 0xD8 below the title's.)
            let mut regs = cpu.gpr;
            regs[4] = cpu.gpr[4].wrapping_sub(0xd8);
            f(regs.as_ptr(), (arg >> 8) as u32);
            regs[4] = cpu.gpr[4];
            cpu.gpr = regs;
        }
        _ => {}
    }
}

/// Translates a module (its ELF file), or loads its translation kept from an earlier start.
pub fn translate(elf: &[u8], name: &str) -> Result<Translated, String> {
    let t = std::time::Instant::now();
    let img = recomp::image::Image::from_file(elf.to_vec()).map_err(|e| format!("{name}: {e}"))?;
    let file_name = std::path::Path::new(name).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let (mut patches, mut report) = match TITLE.get().and_then(Option::as_ref) {
        Some(title) => recomp::patches::Applied::for_module(title, &file_name, &img),
        None => Default::default(),
    };
    if patches.call_sites().next().is_some() {
        crate::jobidle::enable();
    }
    report.extend(patches.find_unreal_ranges(&file_name, &img));
    for l in &report {
        crate::info!("{name}: {l}");
    }
    let tk = translator_key();
    // (The patches applied are part of what the translation depends on.)
    let key = recomp::cache::hash(elf, tk ^ recomp::cache::hash(report.join("\n").as_bytes(), 0x7061));
    let file = CACHE_DIR.get().filter(|_| tk != 0).map(|d| d.join(format!("{}-{key:016x}.bin", std::path::Path::new(name).file_name().map_or("module".into(), |n| n.to_string_lossy()))));
    crate::startprogress::set(if file.as_deref().is_some_and(|f| f.is_file()) { crate::startprogress::LOADING_CODE } else { crate::startprogress::TRANSLATING });
    let tr = file.as_deref().and_then(|f| recomp::cache::load(f, key, recomp::translate::blob_offset(&img)));
    crate::startprogress::set(if tr.is_some() { crate::startprogress::STARTING } else { crate::startprogress::TRANSLATING });
    if let Some(tr) = tr {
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
    crate::startprogress::set(crate::startprogress::STARTING);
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
    bind_unresolved();
}

/// Binds the stubs of the unresolved imports linked since the last call, when lenient: after the
/// first link, and after that of each module loaded while the title runs (without it, translated
/// code that calls such a stub has nowhere to go and the run ends).
pub fn bind_unresolved() {
    static BOUND: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    if !crate::hle::LENIENT_IMPORTS.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut bound = BOUND.lock().unwrap();
    let stubs = crate::hle::UNRESOLVED_STUBS.read().clone();
    // (Stubs and `UNRESOLVED` are pushed together: a stub's index is its import's.)
    for (i, &a) in stubs.iter().enumerate().skip(*bound) {
        recomp::native::bind_host(a, crate::hle::lenient_for(i));
    }
    if stubs.len() > *bound {
        crate::info!("{} unresolved imports return 0 (`DS_LENIENT_IMPORTS`)", stubs.len() - *bound);
    }
    *bound = stubs.len();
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

/// What a title's stack has above its first use. A call into the host reads ten stack arguments,
/// whatever the function takes (`recomp::native`): 96 bytes from the stack pointer, read past the
/// stack's end when the thread's first function jumps to one (AvPlayer's at the end of a movie in
/// Street Fighter 6, with 64 here).
const ABOVE: u64 = 256;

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
    cpu.gpr[4] = top - ABOVE;
    // The frame the thread's first function saves: the last one, without a caller. A title that
    // walks its frames ends where a return address is 0 (Street Fighter 6 records the callers of
    // its allocations so; with rbp 0 it read the frame at address 0).
    let last = ::platform::guestspace::host(top - 32) as *mut [u64; 2];
    // SAFETY: inside the stack, above its first use.
    unsafe { last.write([0, 0]) };
    cpu.gpr[5] = top - 32;
    cpu.interp = recomp::interp::entry as *const () as u64;
    cpu.patch = patch_event as *const () as u64;
    cpu.resolve = recomp::rt::resolve as *const () as u64;
    cpu.lookup = lookup.as_mut_ptr() as u64;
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
        // (An import stub's: which import, when the loader made it.)
        let what = crate::loader::STUBS.try_lock().and_then(|st| st.describe(m)).map(|d| format!(" ({d})")).unwrap_or_default();
        let s = format!("translated code reached {m:#x}{what}, which has no translation\n");
        unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
        // (What is there: a table's address says its entry was read as zero, or its memory was.)
        let mut words = [0u32; 24];
        let len = std::mem::size_of_val(&words);
        let read = unsafe { crate::platform::sys::read_memory(::platform::guestspace::host(m), words.as_mut_ptr().cast(), len) };
        let s = format!("the memory there ({read} bytes read): {words:x?}\n");
        unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
    }
    // (An access to relocated guest memory (`platform::guestspace`): patched to reach it.)
    if (sig == libc::SIGSEGV || sig == libc::SIGBUS) && ::platform::guestspace::table() != 0 {
        let uc = ctx.cast::<libc::ucontext_t>();
        let far = unsafe { (*(*uc).uc_mcontext).__es.__far };
        if unsafe { recomp::rt::relocate_fault(far, ctx) } {
            return true;
        }
    }
    sig == libc::SIGBUS && unsafe { recomp::rt::fix_unaligned(ctx) }
}

#[test]
fn a_threads_stack_ends_above_what_a_call_to_the_host_reads() {
    std::thread::spawn(|| {
        enter_thread(0, 1 << 20);
        let (rsp, rbp) = unsafe { ((*recomp::native::current()).gpr[4], (*recomp::native::current()).gpr[5]) };
        let end = GUEST.with(|g| g.borrow().as_ref().map(|g| g.stack.base + g.stack.len as u64)).unwrap();
        assert_eq!(rsp % 16, 0);
        // (The return address pushed, then ten arguments.)
        assert!(rsp - 8 + 96 <= end);
        // Its last frame: no caller, inside the stack, above its first use.
        assert!(rbp > rsp && rbp + 16 <= end);
        assert_eq!(unsafe { *(rbp as *const [u64; 2]) }, [0, 0]);
    })
    .join()
    .unwrap();
}
