//! What translated code needs from the host while it runs: the loaded translations and the
//! resolver behind `dispatch` (guest address to translation), and a thread's lookup cache.

use crate::state::{Cpu, LOOKUP_ENTRIES};
use crate::translate::Stubs;
use std::sync::RwLock;

/// A module's translation, loaded: the image at `base` (`span` bytes), its blob at `code`.
pub struct Loaded {
    pub base: u64,
    pub span: u64,
    pub code: u64,
    /// (offset in the image, word offset in the blob), sorted.
    pub entries: Vec<(u64, u32)>,
    /// The blob's length in bytes.
    pub code_len: u64,
    pub stubs: Stubs,
    /// Where each guest instruction's translation starts: (word offset, offset in the image),
    /// in code order (`Translation::pcmap`).
    pub pcmap: Vec<(u32, u32)>,
    /// For code the translation lacks, translated when it's first reached: the module's
    /// image, and the bytes reserved after the blob (mapped like it) where that code goes.
    pub more: Option<Box<crate::translate::More>>,
    pub room: u64,
}

impl Loaded {
    pub fn stub(&self, word: u32) -> u64 {
        self.code + 4 * word as u64
    }
}

static MODULES: RwLock<Vec<Loaded>> = RwLock::new(Vec::new());
/// Guest addresses with a host address of their own (where guest code returns to the host).
static SPECIAL: RwLock<Option<std::collections::HashMap<u64, u64>>> = RwLock::new(None);

thread_local! {
    /// The last guest address `resolve` found no translation for (0: none).
    static MISS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Writes `words` at `at` in translated code (mapped `MAP_JIT`): writable for this thread
/// only, so other threads go on running it.
///
/// # Safety
/// `at` is in a translation's blob, and nothing runs the words while they change except as
/// the caller arranges (one aligned word at a time is atomic).
pub unsafe fn write_code(at: u64, words: &[u32]) {
    unsafe extern "C" {
        fn pthread_jit_write_protect_np(enabled: i32);
        fn sys_icache_invalidate(start: *mut u8, len: usize);
    }
    unsafe {
        pthread_jit_write_protect_np(0);
        for (k, w) in words.iter().enumerate() {
            std::ptr::write_volatile((at as *mut u32).add(k), *w);
        }
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(at as *mut u8, 4 * words.len());
    }
}

/// The ordered load or store at `pc` (`ldapr`/`ldapur`, `stlr`/`stlur`; `w` its word) made
/// one that is right at any alignment, in place: a plain access with a barrier in the `nop`
/// the translation left beside it. A load gets `dmb ishld` after it, which keeps later
/// accesses after it, as its acquire did. A store gets `dmb ishst` before it, which keeps
/// earlier stores before it; earlier loads are kept before it by what follows each of them
/// (acquire, or this `dmb ishld`). The barrier goes in first: each step leaves code that
/// keeps x86's order, for threads running it meanwhile.
#[cfg(target_arch = "aarch64")]
fn backpatch(pc: u64, w: u32, load: bool, off: i32) {
    const NOP: u32 = 0xd503_201f;
    let in_blob = far_thunk(pc) || MODULES.try_read().is_ok_and(|mods| mods.iter().any(|m| pc >= m.code + 4 && pc + 8 <= m.code + m.code_len));
    if !in_blob {
        return;
    }
    let (size, n, t) = (w >> 30, (w >> 5) & 31, w & 31);
    let imm9 = (off as u32 & 0x1ff) << 12;
    unsafe {
        if load && std::ptr::read((pc + 4) as *const u32) == NOP {
            write_code(pc + 4, &[0xd503_39bf]);
            write_code(pc, &[0x3840_0000 | size << 30 | imm9 | n << 5 | t]);
        } else if !load && std::ptr::read((pc - 4) as *const u32) == NOP {
            write_code(pc - 4, &[0xd503_3abf]);
            write_code(pc, &[0x3800_0000 | size << 30 | imm9 | n << 5 | t]);
        }
    }
}

pub fn register(m: Loaded) {
    MODULES.write().unwrap().push(m);
}

/// Forgets every module loaded at `base`.
pub fn unregister(base: u64) {
    MODULES.write().unwrap().retain(|m| m.base != base);
}

pub fn special(guest: u64, host: u64) {
    SPECIAL.write().unwrap().get_or_insert_default().insert(guest, host);
}

/// The stubs of a loaded module (any: they are the same code in each).
pub fn any_stubs() -> Option<(u64, Stubs)> {
    MODULES.read().unwrap().first().map(|m| (m.code, m.stubs))
}

/// The address `resolve` last failed on, cleared.
pub fn take_miss() -> Option<u64> {
    MISS.with(|m| m.replace(None))
}

/// A thread's lookup cache, empty (every entry's guest address is one no code has).
pub fn new_lookup() -> Box<[[u64; 2]]> {
    vec![[!0u64, 0]; LOOKUP_ENTRIES].into_boxed_slice()
}

/// The cache slot of guest address `g` (as `dispatch` computes it).
pub fn slot(g: u64) -> usize {
    ((g ^ (g >> 15)) as usize) & (LOOKUP_ENTRIES - 1)
}

/// The guest instruction host address `pc` (in a translation) belongs to. (Safe in a signal
/// handler unless the thread is loading a module.)
pub fn guest_pc(pc: u64) -> Option<u64> {
    let mods = MODULES.try_read().ok()?;
    let m = mods.iter().find(|m| pc >= m.code && pc < m.code + m.code_len)?;
    let w = ((pc - m.code) / 4) as u32;
    let p = m.pcmap.partition_point(|e| e.0 <= w);
    (p > 0).then(|| m.base + m.pcmap[p - 1].1 as u64)
}

/// Whether `g` is the title's: in a loaded module, or bound to a host function for guest code
/// ([`special`]). Anything else a host is asked to run as guest code is a host function.
pub fn is_guest(g: u64) -> bool {
    SPECIAL.read().unwrap().as_ref().is_some_and(|s| s.contains_key(&g)) || MODULES.read().unwrap().iter().any(|m| g >= m.base && g < m.base + m.span)
}

/// The translation of guest address `g`, if one is loaded.
pub fn find(g: u64) -> Option<u64> {
    if let Some(&h) = SPECIAL.read().unwrap().as_ref().and_then(|s| s.get(&g)) {
        return Some(h);
    }
    let mods = MODULES.read().unwrap();
    let m = mods.iter().find(|m| g >= m.base && g < m.base + m.span)?;
    let o = g - m.base;
    let p = m.entries.binary_search_by_key(&o, |e| e.0).ok()?;
    Some(m.code + 4 * m.entries[p].1 as u64)
}

/// `Cpu::resolve`: the guest address in `target` to its translation (cached in the thread's
/// lookup), or to a trap when there is none (and the address kept for [`take_miss`]).
///
/// # Safety
/// `cpu` is the running thread's `Cpu`, its `lookup` a cache from [`new_lookup`].
pub unsafe extern "C" fn resolve(cpu: *mut Cpu, _: u64) {
    let cpu = unsafe { &mut *cpu };
    let g = cpu.target;
    match find(g) {
        Some(h) => {
            if cpu.lookup != 0 {
                let t = unsafe { std::slice::from_raw_parts_mut(cpu.lookup as *mut [u64; 2], LOOKUP_ENTRIES) };
                t[slot(g)] = [g, h];
            }
            cpu.target = h;
        }
        None => match more(g) {
            Some(h) => {
                if cpu.lookup != 0 {
                    let t = unsafe { std::slice::from_raw_parts_mut(cpu.lookup as *mut [u64; 2], LOOKUP_ENTRIES) };
                    t[slot(g)] = [g, h];
                }
                cpu.target = h;
            }
            None => {
                MISS.with(|m| m.set(Some(g)));
                let mods = MODULES.read().unwrap();
                cpu.target = mods.first().map_or(0, |m| m.stub(m.stubs.fail));
            }
        },
    }
}

/// How many pieces of code were translated at run time, and their words.
pub static MORE_CHUNKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MORE_WORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Translates the code at guest address `g` that its module's translation lacks (in the
/// room after the blob), and returns its translation; None if `g` is in no module's code
/// or the room is full.
fn more(g: u64) -> Option<u64> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap();
    // (Another thread may have translated it meanwhile.)
    if let Some(h) = find(g) {
        return Some(h);
    }
    let (base, chunk, at) = {
        let mods = MODULES.read().unwrap();
        let k = mods.iter().position(|m| g >= m.base && g < m.base + m.span && m.more.is_some())?;
        let m = &mods[k];
        let blob = m.code - m.base;
        let at = blob + m.code_len.next_multiple_of(16);
        let known = |o: u64| m.entries.binary_search_by_key(&o, |e| e.0).is_ok();
        let chunk = match m.more.as_ref().unwrap().translate(g - m.base, at, blob + 4 * m.stubs.dispatch as u64, blob + 4 * m.stubs.ret_miss as u64, &known) {
            Ok(c) => c,
            Err(e) => {
                let s = format!("recomp: translating {g:#x} at run time: {e}\n");
                unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
                return None;
            }
        };
        if at + 4 * chunk.code.len() as u64 > blob + m.code_len + m.room {
            let s = format!("recomp: no room left to translate {g:#x} at run time\n");
            unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
            return None;
        }
        (m.base, chunk, at)
    };
    // (By its base again: modules may have been unregistered meanwhile. Run-time translations
    // themselves are one at a time, `ONE`: its room is as it was.)
    let mut mods = MODULES.write().unwrap();
    let m = mods.iter_mut().find(|m| m.base == base)?;
    let blob = m.code - m.base;
    unsafe { write_code(m.base + at, &chunk.code) };
    let w0 = ((at - blob) / 4) as u32;
    m.entries.extend(chunk.entries.iter().map(|&(o, w)| (o, w0 + w)));
    // (Stable: where an address was an entry already, that one stays.)
    m.entries.sort_by_key(|e| e.0);
    m.entries.dedup_by_key(|e| e.0);
    m.pcmap.extend(chunk.pcmap.iter().map(|&(w, o)| (w0 + w, o)));
    let used = at - blob + 4 * chunk.code.len() as u64;
    m.room -= used - m.code_len;
    m.code_len = used;
    MORE_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    MORE_WORDS.fetch_add(chunk.code.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let o = g - m.base;
    let s = format!("recomp: translated {g:#x} (module +{o:#x}) at run time: {} words\n", chunk.code.len());
    unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
    let p = m.entries.binary_search_by_key(&o, |e| e.0).ok()?;
    Some(m.code + 4 * m.entries[p].1 as u64)
}

/// An alignment fault in translated code (SIGBUS): the ordered loads and stores that keep x86's
/// memory order (`ldapr`, `ldapur`, `stlr`, `stlur`, `ldar`) and the atomics (`ld<op>al`,
/// `swpal`, `casal`) fault on an address that crosses a 16-byte boundary, where x86 just does
/// the access (a "split lock" for the atomics). Done here instead, between full barriers (the
/// atomics under one lock: atomic against each other, not against plain accesses, as on x86
/// split locks are best avoided anyway), and the code continued after the instruction. False if
/// the instruction at the fault isn't one of those, or its memory isn't there.
///
/// # Safety
/// `ctx` is the `ucontext_t` a signal handler was given.
/// How many alignment faults [`fix_unaligned`] has handled, and how many of them atomics'
/// (those fault each time).
pub static UNALIGNED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(target_arch = "aarch64")]
pub unsafe fn fix_unaligned(ctx: *mut libc::c_void) -> bool {
    thread_local! {
        /// The access last run again (a second fault there is not the race).
        static RETRIED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    UNALIGNED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    use std::sync::atomic::{AtomicBool, Ordering, fence};
    static SPLIT: AtomicBool = AtomicBool::new(false);
    // ucontext_t.uc_mcontext (offset 48) -> mcontext64.__ss: x0-x28 at 16, sp at 264, pc at 272.
    let mc = unsafe { *((ctx as *const u8).add(48) as *const *mut u8) };
    let x = |r: u32| -> *mut u64 { unsafe { mc.add(if r == 31 { 264 } else { 16 + 8 * r as usize }) as *mut u64 } };
    let reg = |r: u32| -> u64 { if r == 31 { 0 } else { unsafe { *x(r) } } };
    let pc = unsafe { &mut *(mc.add(272) as *mut u64) };
    let w = unsafe { std::ptr::read(*pc as *const u32) };
    let (size, s, n, t) = (1usize << (w >> 30), (w >> 16) & 31, (w >> 5) & 31, w & 31);
    let mask = if size == 8 { !0u64 } else { (1u64 << (8 * size)) - 1 };
    let imm9 = (((w >> 12) & 0x1ff) as i32) << 23 >> 23;
    enum Op {
        Load,
        Store,
        /// ld<op>al (0 add, 1 clear, 2 eor, 3 set), 4: swpal.
        Rmw(u32),
        Cas,
    }
    let (op, off) = match w & 0x3fff_fc00 {
        0x38bf_c000 | 0x08df_fc00 => (Op::Load, 0i64),
        0x089f_fc00 => (Op::Store, 0),
        _ => match w & 0x3fe0_0c00 {
            0x1940_0000 => (Op::Load, imm9 as i64),
            0x1900_0000 => (Op::Store, imm9 as i64),
            _ => match w & 0x3fe0_fc00 {
                0x08e0_fc00 => (Op::Cas, 0),
                0x38e0_8000 => (Op::Rmw(4), 0),
                v if v & !0x7000 == 0x38e0_0000 && (v >> 12) & 7 <= 3 => (Op::Rmw((v >> 12) & 7), 0),
                // (Another thread's fault at this access backpatched it after this one faulted
                // (`backpatch`: a plain `ldur`/`stur` now): run it again, once.)
                _ if matches!(w & 0x3fe0_0c00, 0x3840_0000 | 0x3800_0000) && RETRIED.replace(*pc) != *pc => return true,
                _ => return false,
            },
        },
    };
    let addr = reg(n).wrapping_add(off as u64);
    let addr = if n == 31 { unsafe { *x(31) }.wrapping_add(off as u64) } else { addr };
    // Through the kernel, which fails rather than faults on memory that isn't there.
    unsafe extern "C" {
        fn mach_vm_read_overwrite(task: u32, addr: u64, size: u64, data: u64, out: *mut u64) -> i32;
        fn mach_vm_write(task: u32, addr: u64, data: usize, count: u32) -> i32;
    }
    #[allow(deprecated)]
    let task = unsafe { libc::mach_task_self() };
    let read = || -> Option<u64> {
        let mut b = [0u8; 8];
        let mut got = 0u64;
        (unsafe { mach_vm_read_overwrite(task, addr, size as u64, b.as_mut_ptr() as u64, &mut got) } == 0).then(|| u64::from_le_bytes(b))
    };
    let write = |v: u64| -> bool {
        crate::dirty::before_write(addr, size as u64);
        let b = v.to_le_bytes();
        unsafe { mach_vm_write(task, addr, b.as_ptr() as usize, size as u32) == 0 }
    };
    let set = |r: u32, v: u64| {
        if r != 31 {
            unsafe { *x(r) = v };
        }
    };
    fence(Ordering::SeqCst);
    let atomic = matches!(op, Op::Rmw(_) | Op::Cas);
    if atomic {
        UNALIGNED[1].fetch_add(1, Ordering::Relaxed);
        while SPLIT.swap(true, Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
    let ok = (|| {
        match op {
            Op::Load => set(t, read()?),
            Op::Store => {
                if !write(reg(t)) {
                    return None;
                }
            }
            Op::Rmw(k) => {
                let old = read()?;
                let v = reg(s);
                let new = match k {
                    0 => old.wrapping_add(v),
                    1 => old & !v,
                    2 => old ^ v,
                    3 => old | v,
                    _ => v,
                };
                if !write(new & mask) {
                    return None;
                }
                set(t, old);
            }
            Op::Cas => {
                let old = read()?;
                if old == reg(s) & mask && !write(reg(t) & mask) {
                    return None;
                }
                set(s, old);
            }
        }
        Some(())
    })()
    .is_some();
    if atomic {
        SPLIT.store(false, Ordering::Release);
    }
    fence(Ordering::SeqCst);
    if ok {
        // Once is a sign of more: the next time, no fault.
        if let Op::Load | Op::Store = op {
            backpatch(*pc, w, matches!(op, Op::Load), off as i32);
        }
        *pc += 4;
    }
    ok
}

/// Words enough for any thunk: the longest is about 24.
const MOST: u64 = 4 * 32;

/// One room for thunks in a module's blob (`translate::thunk_words` after an island's stubs).
struct Room {
    /// The next free word's address.
    next: u64,
    end: u64,
    /// From here on only jumps are placed, to thunks in [`FAR`] memory: 16 bytes for an access
    /// instead of some 70. (The first quarter holds whole thunks, which need no second jump.)
    jumps: u64,
}

/// Where thunks go: each blob's rooms (by the blob's address), and what is left of the memory
/// last taken for those outside them (next free word's address, its end).
struct Rooms {
    blobs: Vec<(u64, Vec<Room>)>,
    far: (u64, u64),
}
static ROOMS: std::sync::Mutex<Rooms> = std::sync::Mutex::new(Rooms { blobs: Vec::new(), far: (0, 0) });

/// Each piece of memory taken for far thunks, for [`far_thunk`] (0: none yet).
static FAR: [std::sync::atomic::AtomicU64; 256] = [const { std::sync::atomic::AtomicU64::new(0) }; 256];
const FAR_BYTES: u64 = 4 << 20;

/// Whether `pc` is in a thunk outside every blob. (Takes no lock: called in signal handlers.)
fn far_thunk(pc: u64) -> bool {
    FAR.iter().map(|f| f.load(std::sync::atomic::Ordering::Acquire)).take_while(|&f| f != 0).any(|f| pc >= f && pc < f + FAR_BYTES)
}

/// Room for one thunk outside the blobs. None: the host gives no more memory.
fn far_place(far: &mut (u64, u64)) -> Option<u64> {
    if far.1 - far.0 < MOST {
        let slot = FAR.iter().find(|f| f.load(std::sync::atomic::Ordering::Relaxed) == 0)?;
        #[cfg(target_os = "macos")]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT;
        #[cfg(not(target_os = "macos"))]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
        let p = unsafe { libc::mmap(std::ptr::null_mut(), FAR_BYTES as usize, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, flags, -1, 0) };
        if p == libc::MAP_FAILED {
            return None;
        }
        slot.store(p as u64, std::sync::atomic::Ordering::Release);
        *far = (p as u64, p as u64 + FAR_BYTES);
    }
    Some(far.0)
}

/// Makes `acc`'s thunk, returning to `back`, where a branch at `pc` reaches: in the nearest of
/// `list`, or in `far` memory behind a jump there. Its entry's address; None if no room is left.
///
/// # Safety
/// The rooms are unused translated code ([`write_code`]).
unsafe fn place_thunk(list: &mut [Room], far: &mut (u64, u64), acc: &crate::reloc::Access, pc: u64, back: u64) -> Option<u64> {
    let (table, shift) = (platform::guestspace::table(), platform::guestspace::base_shift());
    let reach = |a: u64| crate::reloc::branch(pc, a).is_some() && crate::reloc::branch(a + MOST, back).is_some();
    if let Some(r) = list.iter_mut().filter(|r| r.next + MOST <= r.jumps && reach(r.next)).min_by_key(|r| r.next.abs_diff(pc)) {
        let at = r.next;
        let words = crate::reloc::thunk(acc, at, back, table, shift);
        r.next += (4 * words.len() as u64).next_multiple_of(16);
        unsafe { write_code(at, &words) };
        return Some(at);
    }
    let r = list.iter_mut().filter(|r| r.next + 16 <= r.end && reach(r.next)).min_by_key(|r| r.next.abs_diff(pc))?;
    let to = far_place(far)?;
    let words = crate::reloc::thunk(acc, to, back, table, shift);
    far.0 += (4 * words.len() as u64).next_multiple_of(16);
    let at = r.next;
    r.next += 16;
    unsafe {
        write_code(to, &words);
        write_code(at, &crate::reloc::jump(to));
    }
    Some(at)
}

/// Accesses patched to reach relocated memory, and those that could not be.
pub static RELOCATED_ACCESSES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thunk rooms of the blob at `code` (`code_len` bytes): each island's, found by its marks.
fn thunk_rooms(code: u64, code_len: u64) -> Vec<Room> {
    use crate::translate::THUNK_MARK;
    let word = |a: u64| unsafe { std::ptr::read((a) as *const u32) };
    let end = code + code_len;
    let mut out = Vec::new();
    let mut at = code;
    while at < end {
        // (The next run of marks: a room, whole while none of it is used.)
        while at < end && word(at) != THUNK_MARK {
            at += 4;
        }
        let from = at;
        while at < end && word(at) == THUNK_MARK {
            at += 4;
        }
        if at > from {
            out.push(Room { next: from, end: at, jumps: from + (at - from) / 4 });
            // (Islands are `ISLAND_WORDS` apart at least: the next one's stubs come after that.)
            at = at.max(from + 4 * ((1u64 << 24) - 4096));
        }
    }
    out
}

/// The host symbol holding `a` and the offset into it (diagnostics).
fn host_symbol(a: u64) -> String {
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(a as *const libc::c_void, &mut info) } == 0 || info.dli_sname.is_null() {
        return String::new();
    }
    let name = unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }.to_string_lossy();
    format!("{name}+{:#x}", a - info.dli_saddr as u64)
}

fn unrelocatable(pc: u64, addr: u64, what: &str) {
    let n = RELOCATED_ACCESSES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 16 {
        let s = format!("recomp: the access at {pc:#x} to relocated memory at {addr:#x} can't be patched: {what}\n");
        unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
    }
}

/// A fault at guest address `addr`, in relocated memory (`platform::guestspace`), by translated
/// code: the access at the fault's pc patched to reach the memory where it lives (`reloc`), and
/// the code continued at the patched instruction. False if the address isn't relocated, the
/// pc isn't a translation's access, or there is no room for its thunk near it.
///
/// # Safety
/// `ctx` is the `ucontext_t` a signal handler was given.
pub unsafe fn relocate_fault(addr: u64, ctx: *mut libc::c_void) -> bool {
    if !platform::guestspace::relocated(addr) {
        return false;
    }
    // ucontext_t.uc_mcontext (offset 48) -> mcontext64.__ss: pc at 272.
    let mc = unsafe { *((ctx as *const u8).add(48) as *const *mut u8) };
    let pc = unsafe { *(mc.add(272) as *const u64) };
    // (Contended: modules are being registered; the access runs again and faults again.)
    let Ok(mods) = MODULES.try_read() else { return true };
    let Some(m) = mods.iter().find(|m| pc >= m.code && pc < m.code + m.code_len) else {
        // Host code given a guest pointer that was not converted (`guestspace::host`): it
        // can't be patched; the fault is fatal, and its report names the caller.
        let lr = unsafe { *(mc.add(256) as *const u64) };
        unrelocatable(pc, addr, &format!("host code (lr {lr:#x} {})", host_symbol(lr)));
        return false;
    };
    let w = unsafe { std::ptr::read(pc as *const u32) };
    // (Another thread patched it meanwhile: run it again.)
    if crate::reloc::is_branch(w) {
        return true;
    }
    let Some(acc) = crate::reloc::decode(w) else {
        drop(mods);
        unrelocatable(pc, addr, &format!("translated code, instruction {w:#010x} not decoded (guest {:#x})", guest_pc(pc).unwrap_or(0)));
        return false;
    };
    let (code, code_len) = (m.code, m.code_len);
    drop(mods);
    let mut rooms = ROOMS.lock().unwrap();
    let Rooms { blobs, far } = &mut *rooms;
    if !blobs.iter().any(|r| r.0 == code) {
        blobs.push((code, thunk_rooms(code, code_len)));
    }
    let list = &mut blobs.iter_mut().find(|r| r.0 == code).unwrap().1;
    // (The thunk first: a thread that sees the branch finds it whole.)
    let Some(at) = (unsafe { place_thunk(list, far, &acc, pc, pc + 4) }) else {
        RELOCATED_ACCESSES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let s = format!("recomp: no thunk room within reach of {pc:#x} for an access to relocated memory\n");
        unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
        return false;
    };
    unsafe { write_code(pc, &[crate::reloc::branch(pc, at).unwrap()]) };
    let n = RELOCATED_ACCESSES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 16 || n.is_power_of_two() {
        let g = guest_pc(pc).unwrap_or(0);
        let s = format!("recomp: the access at {pc:#x} (guest {g:#x}) reached relocated memory at {addr:#x}: patched ({} so far)\n", n + 1);
        unsafe { libc::write(2, s.as_ptr().cast(), s.len()) };
    }
    true
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod room_tests {
    use super::*;

    /// A room of a few hundred bytes serves its share of whole thunks, then jumps to thunks
    /// elsewhere, which do the access and come back as those do.
    #[test]
    fn a_full_room_goes_on_with_thunks_elsewhere() {
        let len = 1 << 16;
        let code = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0) } as u64;
        // `fn(x0: address) -> value`: x23 kept, the access `ldr x1, [x0, #24]`, x1 returned.
        let f = [0xf81f_0ff7u32, 0xf940_0c01, 0xf841_07f7, 0xaa01_03e0, 0xd65f_03c0];
        let mut list = vec![Room { next: code + 0x8000, end: code + 0x8000 + 512, jumps: code + 0x8000 + 256 }];
        let mut far = (0, 0);
        // (No relocation here: a table of its own, no window relocated.)
        let table = platform::guestspace::init(0x500_0000_0000, 0x500_4000_0000).map(|l| l.table);
        assert!(table.is_ok());
        let value = [0u64, 1, 2, 0x1122_3344_5566_7788];
        let (mut whole, mut jumped) = (0, 0);
        for k in 0.. {
            let at = code + 32 * k;
            let pc = at + 4;
            unsafe { write_code(at, &f) };
            let acc = crate::reloc::decode(f[1]).unwrap();
            let Some(to) = (unsafe { place_thunk(&mut list, &mut far, &acc, pc, pc + 4) }) else { break };
            if to < code + 0x8000 + 256 && unsafe { *(to as *const u32) } != crate::reloc::jump(0)[0] {
                whole += 1;
            } else {
                jumped += 1;
                let thunk = unsafe { std::ptr::read_unaligned((to + 8) as *const u64) };
                assert!(far_thunk(thunk) && !far_thunk(to));
            }
            unsafe { write_code(pc, &[crate::reloc::branch(pc, to).unwrap()]) };
            let run: extern "C" fn(*const u64) -> u64 = unsafe { std::mem::transmute(at as usize) };
            assert_eq!(run(value.as_ptr()), value[3], "access {k}");
        }
        assert!(whole >= 2 && jumped >= 16, "{whole} whole, {jumped} jumped");
    }
}
