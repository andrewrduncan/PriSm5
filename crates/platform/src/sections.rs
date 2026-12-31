//! Section-backed guest memory (`DS_SECTIONS=1`, boot; `mem` uses it).
//!
//! Direct memory is one pagefile section (offset = physical address) and the
//! other guest memory (flexible, modules, runtime-owned) a second one with an
//! offset allocator; every guest mapping is a view of its section, mapped into
//! a placeholder of the reserved guest range. So, as on the console, physical
//! pages keep their contents while unmapped and show them wherever they are
//! mapped next, and two mappings of the same pages share them. Each guest
//! mapping also gets an alias view at `va + alias_delta(slot)`: GPU imports
//! are made of the alias (never protected), so the guest view may be
//! protected for CPU-write tracking (protecting imported pages lost the
//! device on the RTX 4090). Alias slots: an alias view still referenced or
//! still imported keeps its range; a later mapping at the same guest address
//! takes the next free slot. Views and placeholders work at 16 KiB
//! granularity, and one import may span adjacent views (boot test,
//! `gpu::resident::section_test`).

use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::os::Win32::Foundation::HANDLE;
use crate::os::Win32::System::Memory::{MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
// (The host's address-space calls: `platform::vm`, ARCH-SPEC M3.)
use crate::vm;

/// Alias slots and their distance from the guest addresses they mirror. A slot is address space
/// only. An engine's transient heap is unmapped and mapped again at the same addresses several
/// times while the GPU still works on its first contents (Unreal's at a camera cut): each of those
/// mappings needs a slot of its own, and one without cannot be imported, so GPU writes to it are
/// lost. (At most 8: `Vma::slots` is a byte of them. Fewer where the host's layout of so much
/// address space was not tried.)
pub const ALIAS_SLOTS_MAX: usize = 8;

/// The alias slots in use: 8 on Linux and macOS, 3 elsewhere (`ALIAS_SLOTS_MAX` at most);
/// `DS_ALIAS_SLOTS` (1-8) sets another count, for trying more where they were not tried. (macOS,
/// 3 until 2026-12-28: a race in STAR WARS: Galactic Racer left 14 to 23 mappings without a slot,
/// none or one with 8. Madden 27 maps its transient heap more often than 3 hold too.)
pub fn alias_slots() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let default = if cfg!(any(target_os = "linux", target_os = "macos")) { 8 } else { 3 };
        env_digit("DS_ALIAS_SLOTS").filter(|n| (1..=ALIAS_SLOTS_MAX).contains(n)).unwrap_or(default)
    })
}

/// Environment variable `name` (ASCII) when it is one digit, read without allocating:
/// `alias_slots` is first asked while the first heap allocation reserves the guest range on
/// Windows, and an allocation there waited for itself without end (`DS_SECTIONS=1`, 2026-12-31).
fn env_digit(name: &str) -> Option<usize> {
    use crate::os::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut v = [0u16; 4];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), v.as_mut_ptr(), v.len() as u32) };
    (len == 1).then(|| char::from_u32(v[0] as u32)?.to_digit(10).map(|d| d as usize)).flatten()
}

const ALIAS_BASE_DELTA: u64 = 0x900_0000_0000;
/// Where macOS keeps a gap between the slots: the guest range's view for relocated windows
/// (`guestspace::init`) lies at a power of two, and 64 TiB is the only one the slots leave.
pub const RELOCATED_VIEW: u64 = 1 << 46;

/// How far `slot`'s aliases lie above the guest addresses they mirror.
const fn alias_delta(slot: u8) -> u64 {
    let d = ALIAS_BASE_DELTA * (slot as u64 + 1);
    if cfg!(target_os = "macos") && d + crate::guestmem::GUEST_END > RELOCATED_VIEW { d + 0x980_0000_0000 } else { d }
}

// (No slot's aliases reach into the guest range, another slot's or, on macOS, the relocated view,
// and the last ends below the 47-bit user address space's end.)
const _: () = {
    let (lo, hi) = (crate::guestmem::GUEST_BASE, crate::guestmem::GUEST_END);
    let mut end = hi;
    let mut slot = 0;
    while slot < ALIAS_SLOTS_MAX {
        let d = alias_delta(slot as u8);
        assert!(d + lo >= end);
        assert!(!cfg!(target_os = "macos") || d + hi <= RELOCATED_VIEW || d + lo >= RELOCATED_VIEW + hi);
        end = d + hi;
        slot += 1;
    }
    assert!(end < 0x7000_0000_0000);
};

/// The address an alias of guest address `va` has in `slot`.
pub fn alias_of(va: u64, slot: u8) -> u64 {
    va + alias_delta(slot)
}

/// Which section a view maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sec {
    /// Direct memory (offset = physical address).
    Dmem,
    /// Everything else (offsets from `anon_alloc`).
    Anon,
}

struct State {
    dmem: HANDLE,
    #[cfg(unix)]
    dmem_size: u64,
    anon: HANDLE,
    anon_size: u64,
    /// Free anon offsets: start -> size (made on first use: `reserve` may
    /// not allocate).
    anon_free: BTreeMap<u64, u64>,
    anon_init: bool,
    /// Alias views by (slot, guest start): (size, section, offset, guest
    /// bytes still mapped through it, imported or deferred: kept).
    aliases: BTreeMap<(u8, u64), Alias>,
    /// Section ranges that may hold data, start -> end: direct memory mapped
    /// since it was last zeroed, anonymous offsets freed after use.
    dirty: [BTreeMap<u64, u64>; 2],
    /// Direct memory allocated again over dirty ranges: zeroed when it is
    /// next mapped (`map_new_view`).
    zero_next: BTreeMap<u64, u64>,
    /// Free section ranges whose pages go back to the system (`give_back`): released since its
    /// last turn, and before it.
    #[cfg(target_os = "linux")]
    released: [BTreeMap<u64, u64>; 2],
    #[cfg(target_os = "linux")]
    ripe: [BTreeMap<u64, u64>; 2],
    /// Starts of the ranges `untouched_to_ripe` last found (counting only).
    #[cfg(target_os = "linux")]
    untouched: BTreeMap<u64, u64>,
}

/// Adds [a, e) to the range set `m` (start -> end), coalescing.
fn rs_add(m: &mut BTreeMap<u64, u64>, mut a: u64, mut e: u64) {
    if a >= e {
        return;
    }
    if let Some((&s, &t)) = m.range(..=a).next_back() {
        if t >= a {
            m.remove(&s);
            a = s;
            e = e.max(t);
        }
    }
    while let Some((&s, &t)) = m.range(a..=e).next() {
        m.remove(&s);
        e = e.max(t);
    }
    m.insert(a, e);
}

/// Removes [a, e) from the range set `m`; returns the pieces removed.
fn rs_take(m: &mut BTreeMap<u64, u64>, a: u64, e: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let first = m.range(..a).next_back().filter(|(_, t)| **t > a).map(|(&s, _)| s).unwrap_or(a);
    let keys: Vec<u64> = m.range(first..e).map(|(&s, _)| s).collect();
    for s in keys {
        let t = m.remove(&s).unwrap();
        if s < a {
            m.insert(s, a);
        }
        if t > e {
            m.insert(e, t);
        }
        let (x, y) = (s.max(a), t.min(e));
        if x < y {
            out.push((x, y));
        }
    }
    out
}

/// Bytes zeroed by `map_new_view` (reused anonymous offsets, direct memory
/// allocated again).
static ZEROED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes zeroed through fresh views so far (both sections).
pub fn zeroed_bytes() -> u64 {
    ZEROED[0].load(Ordering::Relaxed) + ZEROED[1].load(Ordering::Relaxed)
}

thread_local! {
    /// This thread's last `map_view_with`: us isolating, mapping, zeroing, protecting.
    pub static VIEW_PHASES: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}

/// Direct memory [start, start+len) was allocated: what of it was mapped
/// before is zeroed at its next mapping, as private pages were before
/// sections (a mapping over the same pages without a new allocation keeps
/// their contents, as on the console).
pub fn dmem_allocated(start: u64, len: u64) {
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    for (a, e) in rs_take(&mut st.dirty[0], start, start + len) {
        rs_add(&mut st.zero_next, a, e);
    }
    #[cfg(target_os = "linux")]
    st.in_use(Sec::Dmem, start, start + len);
    // (Given back since it was made ahead: made ahead again, `ahead::Again`.)
    #[cfg(target_os = "linux")]
    ahead::allocated(start, start + len);
}

/// Direct memory [start, start+len) was released by the title and nothing maps it any more: its
/// pages go back to the system unless it is allocated again soon (`give_back`).
pub fn dmem_released(start: u64, len: u64) {
    #[cfg(target_os = "linux")]
    if let Some(st) = STATE.lock().as_mut() {
        rs_add(&mut st.released[0], start, start + len);
    }
    // (Queued to be made again: not any more, `ahead::Again`.)
    #[cfg(target_os = "linux")]
    ahead::released(start, start + len);
    let _ = (start, len);
}

#[cfg(target_os = "linux")]
impl State {
    /// [a, e) of `sec` is handed out again: not given back.
    fn in_use(&mut self, sec: Sec, a: u64, e: u64) {
        let i = (sec == Sec::Anon) as usize;
        rs_take(&mut self.released[i], a, e);
        rs_take(&mut self.ripe[i], a, e);
    }
}

/// Whether released pages are to leave RAM now (`give_back`): on small machines (under
/// `ahead::SMALL_MACHINE`, or a memory cgroup limit under it), or when the room left (the
/// machine's `MemAvailable`, or the cgroup's limit less its use) is under `ahead::SPARE`.
/// `DS_GIVE_BACK=0|1` forces it. Read at most once a second.
#[cfg(target_os = "linux")]
pub fn want_back() -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    if let Some(f) = *FORCED.get_or_init(|| std::env::var("DS_GIVE_BACK").ok().map(|v| v.trim() != "0")) {
        return f;
    }
    static LAST: Mutex<Option<(std::time::Instant, bool)>> = Mutex::new(None);
    let mut l = LAST.lock();
    if let Some((t, w)) = *l {
        if t.elapsed().as_millis() < 1000 {
            return w;
        }
    }
    let (limit, room) = memory_room();
    let w = limit < ahead::SMALL_MACHINE || room < ahead::SPARE;
    *l = Some((std::time::Instant::now(), w));
    w
}

/// The memory this process may have and what is left of it now, bytes: the machine's, or its
/// cgroup's when that is less.
#[cfg(target_os = "linux")]
pub fn memory_room() -> (u64, u64) {
    let (total, avail) = (ahead::meminfo("MemTotal:"), ahead::meminfo("MemAvailable:"));
    match cgroup_memory() {
        Some((max, cur)) => (total.min(max), avail.min(max.saturating_sub(cur))),
        None => (total, avail),
    }
}

/// This process's cgroup v2 memory limit and use, bytes, when it has a limit.
#[cfg(target_os = "linux")]
fn cgroup_memory() -> Option<(u64, u64)> {
    let cg = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = cg.lines().find_map(|l| l.strip_prefix("0::"))?.trim().to_string();
    let dir = format!("/sys/fs/cgroup{path}");
    let max = std::fs::read_to_string(format!("{dir}/memory.max")).ok()?.trim().parse::<u64>().ok()?;
    let cur = std::fs::read_to_string(format!("{dir}/memory.current")).ok()?.trim().parse::<u64>().ok()?;
    // (Its use counts the file cache, which the kernel drops when memory is wanted.)
    let stat = std::fs::read_to_string(format!("{dir}/memory.stat")).unwrap_or_default();
    let cache = stat.lines().find_map(|l| l.strip_prefix("inactive_file ")?.trim().parse::<u64>().ok()).unwrap_or(0);
    Some((max, cur.saturating_sub(cache)))
}

/// Bytes of sections given back (`give_back`): direct memory, anonymous.
#[cfg(target_os = "linux")]
pub static GIVEN_BACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The free ranges now on their way back to the system, bytes: released lately, waiting for GPU
/// imports to go.
#[cfg(target_os = "linux")]
pub fn giving_back() -> [u64; 2] {
    let bytes = |m: &[BTreeMap<u64, u64>; 2]| m.iter().flatten().map(|(a, e)| e - a).sum::<u64>();
    STATE.lock().as_ref().map_or([0; 2], |st| [bytes(&st.released), bytes(&st.ripe)])
}

/// What `give_back` may take next, looked at anew every `AGE`: what the title released by the last
/// time, and the pages imports left behind (`untouched_to_ripe`). To be called with imports let in:
/// that walk of the section's file grows with it (0.13 s at 5.5 GiB), and an import made meanwhile
/// is in `pinned` when its pages' turn comes.
#[cfg(target_os = "linux")]
pub fn give_back_turn() {
    const AGE: std::time::Duration = std::time::Duration::from_secs(10);
    static TURNED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    let mut t = TURNED.lock();
    if !cfg!(test) && t.is_some_and(|t| t.elapsed() < AGE) {
        return;
    }
    *t = Some(std::time::Instant::now());
    for i in 0..2 {
        for (a, e) in std::mem::take(&mut st.released[i]) {
            rs_add(&mut st.ripe[i], a, e);
        }
    }
    let dmem = st.dmem as usize as i32 - 1;
    drop((t, g));
    untouched_to_ripe(dmem);
}

/// Gives the pages of free section ranges back to the system: what the title released or unmapped
/// and did not take again by the next `give_back_turn` (its memory stayed resident for the session:
/// nothing but a hole in the section's file lets go of its pages). At most `most` bytes a call, in steps of
/// `STEP`, each under the state's lock, which every new mapping takes first. `pinned(device,
/// inode, a, e)`: the parts of [a, e) of that file GPU memory holds pages of. Those stay: the GPU
/// would keep the old pages while the file gets new ones. Returns the bytes given back.
#[cfg(target_os = "linux")]
pub fn give_back(most: u64, pinned: impl Fn(u64, u64, u64, u64) -> Vec<(u64, u64)>) -> u64 {
    const STEP: u64 = 16 << 20;
    if cfg!(test) {
        give_back_turn();
    }
    let g = STATE.lock();
    let Some(st) = g.as_ref() else { return 0 };
    let files = [st.dmem, st.anon].map(|h| h as usize as i32 - 1);
    drop(g);
    let mut done = 0;
    for (i, fd) in files.into_iter().enumerate() {
        let mut s: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut s) } != 0 {
            continue;
        }
        let mut at = 0u64;
        while done < most {
            let mut g = STATE.lock();
            let Some(st) = g.as_mut() else { return done };
            let Some((a, e)) = st.ripe[i].range(..at).next_back().filter(|(_, e)| **e > at).map(|(_, &e)| (at, e)).or_else(|| st.ripe[i].range(at..).next().map(|(&a, &e)| (a, e))) else { break };
            let e = e.min(a + STEP);
            at = e;
            let mut free = BTreeMap::from([(a, e)]);
            for (x, y) in pinned(s.st_dev as u64, s.st_ino as u64, a, e) {
                rs_take(&mut free, x, y);
            }
            for (a, e) in free {
                // (Whole pages.)
                let (a, e) = (a.next_multiple_of(4096), e & !4095);
                if a >= e || unsafe { libc::fallocate(fd, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, a as libc::off_t, (e - a) as libc::off_t) } != 0 {
                    continue;
                }
                // (Its pages read zeros now: not to be zeroed at the next mapping.)
                rs_take(&mut st.ripe[i], a, e);
                rs_take(&mut st.dirty[i], a, e);
                if i == 0 {
                    rs_take(&mut st.zero_next, a, e);
                }
                if i == 0 {
                    let first = st.untouched.range(..a).next_back().map_or(a, |(&s, _)| s);
                    let n: u64 = st.untouched.range(first..e).map(|(&s, &t)| t.min(e).saturating_sub(s.max(a))).sum();
                    UNTOUCHED_BACK.fetch_add(n, Ordering::Relaxed);
                }
                done += e - a;
                GIVEN_BACK[i].fetch_add(e - a, Ordering::Relaxed);
                if i == 0 {
                    ahead::given_back(a, e);
                }
            }
        }
    }
    done
}

/// Pages of direct memory the title never mapped that exist anyway, made by GPU imports (a
/// chunk pins all its pages, `dmabuf::chunk_make`): they read zeros, and nothing but a hole
/// lets go of them. Added to the ripe list at each turn of `give_back` (the walk of the file
/// outside the state's lock; what was mapped meanwhile is in `dirty` by then, and a mapping after
/// takes its range off the list, `in_use`). Demon's Souls: ~1 GB of them (census 2026-12-18). Not
/// those made ahead of use: the title is about to map them (`ahead::MADE`).
#[cfg(target_os = "linux")]
fn untouched_to_ripe(fd: i32) {
    if fd < 0 {
        return;
    }
    let mut data = Vec::new();
    let mut at = 0u64;
    loop {
        let d = unsafe { libc::lseek(fd, at as libc::off_t, libc::SEEK_DATA) };
        if d < 0 {
            break;
        }
        let h = unsafe { libc::lseek(fd, d, libc::SEEK_HOLE) };
        if h <= d {
            break;
        }
        data.push((d as u64, h as u64));
        at = h as u64;
    }
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    let mut m: BTreeMap<u64, u64> = data.into_iter().collect();
    for (&a, &e) in st.dirty[0].iter().chain(st.zero_next.iter()) {
        rs_take(&mut m, a, e);
    }
    for (&a, &e) in ahead::MADE.lock().iter() {
        rs_take(&mut m, a, e);
    }
    st.untouched.clear();
    for (a, e) in m {
        // (Whole pages only.)
        let (a, e) = (a.next_multiple_of(4096), e & !4095);
        if a < e {
            rs_add(&mut st.ripe[0], a, e);
            st.untouched.insert(a, e);
        }
    }
}

/// Bytes of direct memory never mapped given back (`untouched_to_ripe`).
#[cfg(target_os = "linux")]
pub static UNTOUCHED_BACK: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
struct Alias {
    size: u64,
    refs: u64,
    /// The section and offset it maps (its first byte): an alias stays
    /// mapped after its guest view went while an import may use it
    /// (`alias_unref`), and the title may map other section pages at the
    /// same guest addresses meanwhile (`alias_maps`).
    sec: Sec,
    off: u64,
}

unsafe impl Send for State {}

static ON: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Alias views no longer referenced but possibly imported: (slot, guest start).
static DEFERRED: Mutex<Vec<(u8, u64)>> = Mutex::new(Vec::new());

/// Section-backed guest memory is on (set by `reserve`).
pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

/// Creates the sections and reserves the guest range [base, base+size) and
/// its alias ranges as placeholders. Allocates nothing (it may run inside
/// the first heap allocation, `mem::reserve_guest_range_early`); the error is
/// the Win32 error.
pub fn reserve(base: u64, size: u64, dmem_size: u64, anon_size: u64, reserve_around: impl Fn() -> bool) -> Result<(), u32> {
    reserve_with(base, size, dmem_size, anon_size, true, reserve_around)
}

/// `reserve` without the guest range (a placeholder of the mixed range's
/// already: its views, `mem::view_rules`) and without turning section-backed
/// memory on.
pub fn reserve_aliases(base: u64, size: u64, dmem_size: u64, anon_size: u64) -> Result<(), u32> {
    reserve_with(base, size, dmem_size, anon_size, false, || false)
}

/// The sections are made (`reserve`, `reserve_aliases`).
pub fn ready() -> bool {
    STATE.lock().is_some()
}

fn reserve_with(base: u64, size: u64, dmem_size: u64, anon_size: u64, guest: bool, reserve_around: impl Fn() -> bool) -> Result<(), u32> {
    {
        let dmem = vm::create_section(dmem_size)?;
        let anon = vm::create_section(anon_size)?;
        for slot in (if guest { 0 } else { 1 })..=alias_slots() as u64 {
            let at = if slot == 0 { base } else { alias_of(base, (slot - 1) as u8) };
            let p = vm::reserve_placeholder(at, size);
            // (The guest range itself may cross spans the host refuses, macOS's 63-448 GiB on
            // Apple silicon: reserved around them, `mem::reserve_guest_around_refused`. The
            // aliases lie above them.)
            if let Err(e) = p {
                if !(slot == 0 && base == crate::guestmem::GUEST_BASE && size == crate::guestmem::GUEST_END - crate::guestmem::GUEST_BASE && reserve_around()) {
                    return Err(e);
                }
            }
        }
        let mut state = STATE.lock();
        // Early reservation may run in the allocator itself. Invalidate the lazy
        // view descriptor before replacing State, without allocating. Readers which
        // already loaded the old descriptor still have valid process-lifetime views.
        #[cfg(unix)]
        PHYSICAL_SECTIONS.store(std::ptr::null_mut(), Ordering::Release);
        *state = Some(State {
            dmem,
            #[cfg(unix)]
            dmem_size,
            anon,
            anon_size,
            anon_free: BTreeMap::new(),
            anon_init: false,
            aliases: BTreeMap::new(),
            dirty: [BTreeMap::new(), BTreeMap::new()],
            zero_next: BTreeMap::new(),
            #[cfg(target_os = "linux")]
            released: [BTreeMap::new(), BTreeMap::new()],
            #[cfg(target_os = "linux")]
            ripe: [BTreeMap::new(), BTreeMap::new()],
            #[cfg(target_os = "linux")]
            untouched: BTreeMap::new(),
        });
    }
    if guest {
        ON.store(true, Ordering::Release);
    }
    Ok(())
}

/// Guest range being split right now (`split_begin`): faults inside it wait
/// for the split (`wait_split`) instead of being taken for crashes.
static SPLIT_LO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SPLIT_HI: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Splits made, and the last one's range and time (`log::elapsed_ms`):
/// diagnostics of kernel-mode accesses that failed (`mem::kernel_io`).
static SPLITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(unix)]
static SPLIT_GENERATION: AtomicU64 = AtomicU64::new(0);
/// A fault service's permission check is valid only if no split changed around it.
#[cfg(unix)]
pub fn split_generation() -> u64 { SPLIT_GENERATION.load(Ordering::SeqCst) }
static LAST_SPLIT: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 0.0));
/// Causes of splits (`split_begin`): a mapping made over part of a view, a
/// part unmapped, a part's protection changed.
pub const SPLIT_MAP_OVER: usize = 0;
pub const SPLIT_UNMAP: usize = 1;
pub const SPLIT_PROTECT: usize = 2;

/// A view over [lo, hi) is about to be unmapped and mapped again in parts
/// (`why`: SPLIT_*).
pub fn split_begin(lo: u64, hi: u64, why: usize, elapsed_ms: impl FnOnce() -> f64, splitting: impl FnOnce(u64, u64)) {
    SPLITS[why.min(2)].fetch_add(1, Ordering::Relaxed);
    *LAST_SPLIT.lock() = (lo, hi, elapsed_ms());
    SPLIT_LO.store(lo, Ordering::SeqCst);
    SPLIT_HI.store(hi, Ordering::SeqCst);
    #[cfg(unix)]
    SPLIT_GENERATION.fetch_add(1, Ordering::SeqCst);
    // (The host retries faults inside it: handled here they would
    // overwrite the guest's red zone.)
    splitting(lo, hi);
}

/// Waits while a split overlapping [lo, hi) is in progress (kernel-mode
/// accesses cannot fault into `wait_split`); whether one was.
pub fn wait_split_range(lo: u64, hi: u64) -> bool {
    if !on() {
        return false;
    }
    let mut waited = false;
    loop {
        let (a, b) = (SPLIT_LO.load(Ordering::SeqCst), SPLIT_HI.load(Ordering::SeqCst));
        if b == 0 || hi <= a || b <= lo {
            return waited;
        }
        waited = true;
        std::thread::yield_now();
    }
}

/// Bytes zeroed for new mappings (diagnostics): direct, anonymous.
pub fn zeroed() -> (u64, u64) {
    (ZEROED[0].load(Ordering::Relaxed), ZEROED[1].load(Ordering::Relaxed))
}

#[cfg(unix)]
static IN_PLACE_SPLITS: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
pub fn try_split_in_place(base: u64, at: u64, end: u64) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DS_SECTION_SPLIT_IN_PLACE").as_deref() == Ok("1"))
        && vm::split_view(base, at, end)
    {
        IN_PLACE_SPLITS.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

/// Splits so far and the last one (diagnostics).
pub fn split_line() -> String {
    let (lo, hi, at) = *LAST_SPLIT.lock();
    let n: Vec<u64> = SPLITS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let line = format!("{} view splits (mappings over a part {}, parts unmapped {}, parts protected {}; last {lo:#x}..{hi:#x} at {at:.0} ms)", n.iter().sum::<u64>(), n[0], n[1], n[2]);
    #[cfg(unix)]
    if let count @ 1.. = IN_PLACE_SPLITS.load(Ordering::Relaxed) {
        return format!("{line}, {count} additional view splits in place");
    }
    line
}

/// The split is done.
pub fn split_end(splitting: impl FnOnce(u64, u64)) {
    SPLIT_HI.store(0, Ordering::SeqCst);
    SPLIT_LO.store(0, Ordering::SeqCst);
    #[cfg(unix)]
    SPLIT_GENERATION.fetch_add(1, Ordering::SeqCst);
    splitting(0, 0);
}

/// A fault at `addr` inside a range being split: waits for the split to end
/// (the access is then retried). Asked by the exception handler.
pub fn wait_split(addr: u64) -> bool {
    if !on() {
        return false;
    }
    let (lo, hi) = (SPLIT_LO.load(Ordering::SeqCst), SPLIT_HI.load(Ordering::SeqCst));
    if hi == 0 || addr < lo || addr >= hi {
        return false;
    }
    while SPLIT_HI.load(Ordering::SeqCst) != 0 {
        std::hint::spin_loop();
    }
    true
}

/// Allocates `size` bytes of the anonymous section (16 KiB units).
pub fn anon_alloc(size: u64) -> Option<u64> {
    let mut g = STATE.lock();
    let st = g.as_mut()?;
    if !st.anon_init {
        st.anon_init = true;
        st.anon_free.insert(0, st.anon_size);
    }
    let (&off, &n) = st.anon_free.iter().find(|(_, n)| **n >= size)?;
    st.anon_free.remove(&off);
    if n > size {
        st.anon_free.insert(off + size, n - size);
    }
    #[cfg(target_os = "linux")]
    st.in_use(Sec::Anon, off, off + size);
    Some(off)
}

/// Returns [off, off+size) of the anonymous section (coalescing); its pages
/// are zeroed when the offsets are mapped again (`map_new_view`).
pub fn anon_free(off: u64, size: u64) {
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    rs_add(&mut st.dirty[1], off, off + size);
    #[cfg(target_os = "linux")]
    rs_add(&mut st.released[1], off, off + size);
    let (mut s, mut e) = (off, off + size);
    if let Some((&p, &n)) = st.anon_free.range(..s).next_back() {
        if p + n == s {
            st.anon_free.remove(&p);
            s = p;
        }
    }
    if let Some(&n) = st.anon_free.get(&e) {
        st.anon_free.remove(&e);
        e += n;
    }
    st.anon_free.insert(s, e - s);
}

/// The placeholder or view containing `a`: (allocation start, end, is a
/// placeholder: reserved and not a mapped view).
fn region(a: u64, query: fn(u64) -> Option<vm::Region>) -> Option<(u64, u64, bool)> {
    use crate::os::Win32::System::Memory::MEM_MAPPED;
    let m = query(a)?;
    // (The region runs from its base while the attributes stay the same: for a placeholder, to
    // its end.)
    Some((m.allocation, m.base + m.size, m.state == MEM_RESERVE && m.kind != MEM_MAPPED))
}

/// Makes [a, a+n) exactly one placeholder, splitting the placeholders at its
/// ends and coalescing the ones inside. Fails when part of it is mapped.
pub fn isolate(a: u64, n: u64, query: fn(u64) -> Option<vm::Region>) -> Result<(), String> {
    let end = a + n;
    {
        // Every region inside must be a placeholder.
        let mut p = a;
        while p < end {
            let Some((_, e, ph)) = region(p, query) else { return Err(format!("{p:#x}: no region")) };
            if !ph {
                return Err(format!("{p:#x} is mapped"));
            }
            p = e;
        }
        let (s0, e0, _) = region(a, query).ok_or("no region at the start")?;
        if s0 < a {
            vm::split_placeholder(a, e0.min(end) - a).map_err(|e| format!("splitting at {a:#x}: error {e}"))?;
        }
        let (s1, e1, _) = region(end - 1, query).ok_or("no region at the end")?;
        if e1 > end {
            let from = s1.max(a);
            vm::split_placeholder(from, end - from).map_err(|e| format!("splitting at {end:#x}: error {e}"))?;
        }
        let (_, e2, _) = region(a, query).ok_or("no region after splitting")?;
        if e2 < end {
            vm::coalesce_placeholders(a, n).map_err(|e| format!("coalescing {a:#x}+{n:#x}: error {e}"))?;
        }
    }
    Ok(())
}

fn handle(sec: Sec) -> Option<HANDLE> {
    STATE.lock().as_ref().map(|s| match sec {
        Sec::Dmem => s.dmem,
        Sec::Anon => s.anon,
    })
}

#[cfg(unix)]
struct PhysicalSection {
    handle: usize,
    len: u64,
    base: std::sync::OnceLock<u64>,
    map_lock: Mutex<()>,
    import_fd: std::sync::OnceLock<std::sync::Arc<std::os::fd::OwnedFd>>,
}

#[cfg(unix)]
impl PhysicalSection {
    fn new(handle: usize, len: u64) -> Self {
        Self { handle, len, base: std::sync::OnceLock::new(), map_lock: Mutex::new(()), import_fd: std::sync::OnceLock::new() }
    }

    fn fd(&self) -> std::io::Result<std::os::fd::OwnedFd> {
        use std::os::fd::BorrowedFd;
        // SAFETY: successful section handles encode fd + 1 and stay open for the process.
        let fd = unsafe { BorrowedFd::borrow_raw(self.handle as i32 - 1) };
        fd.try_clone_to_owned()
    }

    fn view(&self, sec: Sec) -> Result<(u64, u64), String> {
        if let Some(&base) = self.base.get() {
            return Ok((base, self.len));
        }
        let _map = self.map_lock.lock();
        if let Some(&base) = self.base.get() {
            return Ok((base, self.len));
        }
        let p = unsafe { libc::mmap(std::ptr::null_mut(), self.len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_NORESERVE, self.handle as i32 - 1, 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("mapping {sec:?} memory: {}", std::io::Error::last_os_error()));
        }
        let base = p as u64;
        self.base.set(base).expect("physical view is initialized under map_lock");
        Ok((base, self.len))
    }
}

#[cfg(unix)]
static PHYSICAL_SECTIONS: std::sync::atomic::AtomicPtr<[PhysicalSection; 2]> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[cfg(unix)]
fn published_physical_sections() -> Option<&'static [PhysicalSection; 2]> {
    let pair = PHYSICAL_SECTIONS.load(Ordering::Acquire);
    // SAFETY: physical_section publishes a fully initialized pair and never reclaims it,
    // just as reserve_with never closes the corresponding process-lifetime section handles.
    unsafe { pair.as_ref() }
}

/// First-use initialization may allocate. Call after guest reservation, outside the allocator
/// and outside the section-state lock.
#[cfg(unix)]
fn physical_section(sec: Sec) -> Option<&'static PhysicalSection> {
    let pair = if let Some(pair) = published_physical_sections() {
        pair
    } else {
        let state = STATE.lock();
        let s = state.as_ref()?;
        if let Some(pair) = published_physical_sections() {
            pair
        } else {
            let pair = Box::leak(Box::new([
                PhysicalSection::new(s.dmem as usize, s.dmem_size),
                PhysicalSection::new(s.anon as usize, s.anon_size),
            ]));
            PHYSICAL_SECTIONS.store(pair, Ordering::Release);
            pair
        }
    };
    Some(&pair[(sec == Sec::Anon) as usize])
}

/// Independent descriptor for a backing section, suitable for a backend import.
#[cfg(unix)]
pub fn section_fd(sec: Sec) -> std::io::Result<std::os::fd::OwnedFd> {
    physical_section(sec).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "sections not set up"))?.fd()
}

/// The file and offset behind [a, a+n) of `dmem_view`, if all of it is in the view (which no
/// section mapping records: without this its import as a dma-buf was refused, and every chunk
/// of `gpu::dmempool` failed, 2026-12-18).
#[cfg(unix)]
pub fn dmem_view_piece(a: u64, n: u64) -> Option<(std::sync::Arc<std::os::fd::OwnedFd>, u64)> {
    let section = &published_physical_sections()?[0];
    let base = *section.base.get()?;
    let off = a.checked_sub(base).filter(|o| o.checked_add(n).is_some_and(|e| e <= section.len))?;
    if section.import_fd.get().is_none() {
        let fd = std::sync::Arc::new(section.fd().ok()?);
        let _ = section.import_fd.set(fd);
    }
    Some((section.import_fd.get()?.clone(), off))
}

/// A view of all of direct memory of the port's own (offset = physical address), made once:
/// never unmapped or protected, what `gpu::dmempool` imports.
#[cfg(unix)]
pub fn dmem_view() -> Result<u64, String> {
    section_view(Sec::Dmem).map(|(base, _)| base)
}

#[cfg(not(unix))]
pub fn dmem_view() -> Result<u64, String> {
    Err("Linux only".into())
}

/// Permanent read/write view of a section and its byte length. On Linux these views are
/// independent of the guest's virtual mappings and protections. The section manager owns them
/// for the process lifetime. Missing setup or a failed mmap is retryable.
#[cfg(unix)]
pub fn section_view(sec: Sec) -> Result<(u64, u64), String> {
    physical_section(sec).ok_or("sections not set up")?.view(sec)
}

#[cfg(not(unix))]
pub fn section_view(_sec: Sec) -> Result<(u64, u64), String> {
    Err("permanent physical views unavailable on this host".into())
}

/// Resolve a byte interval in a permanent section view. The raw pointer alone does not pin
/// the physical allocation, protect against concurrent writes, or perform write tracking.
pub fn phys_view(sec: Sec, off: u64, len: u64) -> Result<*mut u8, String> {
    let (base, section_len) = section_view(sec)?;
    if off.checked_add(len).is_none_or(|end| end > section_len) {
        return Err(format!("physical {sec:?} range {off:#x}+{len:#x} exceeds section {section_len:#x}"));
    }
    Ok(crate::guestspace::host(((base + off)) as u64) as *mut u8)
}

/// Copies bytes from a physical backing interval, independent of guest VA mappings.
///
/// # Safety
/// The caller must keep the backing allocated and synchronize all conflicting accesses.
/// The source must not overlap the output, including through another view of the same pages.
pub unsafe fn phys_read(sec: Sec, off: u64, out: &mut [u8]) -> Result<(), String> {
    let source = phys_view(sec, off, out.len() as u64)?;
    unsafe { std::ptr::copy_nonoverlapping(source, out.as_mut_ptr(), out.len()) };
    Ok(())
}

/// Copies bytes into a physical backing interval. Callers handle observer/write-journal
/// notifications where the write's semantics require them.
///
/// # Safety
/// The caller must keep the backing allocated and synchronize all conflicting accesses.
/// The destination must not overlap the input, including through another view of the same pages.
pub unsafe fn phys_write(sec: Sec, off: u64, data: &[u8]) -> Result<(), String> {
    let destination = phys_view(sec, off, data.len() as u64)?;
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len()) };
    Ok(())
}

/// How [0, n) is split to be zeroed by at most `threads` threads: parts of whole 2 MiB, none under
/// `ZERO_PART`.
#[cfg(unix)]
fn zero_parts(n: u64, threads: u64) -> Vec<(u64, u64)> {
    const ZERO_PART: u64 = 16 << 20;
    let k = (n / ZERO_PART).clamp(1, threads.max(1));
    let part = n.div_ceil(k).next_multiple_of(2 << 20);
    (0..k).map(|i| ((i * part).min(n), ((i + 1) * part).min(n))).filter(|p| p.0 < p.1).collect()
}

/// Zeroes mapped memory [at, at+n), large ranges on several threads: the caller holds the mapping
/// guard, and every recording thread waits behind it (STAR WARS Galactic Racer maps 816 MiB used
/// before at a race load: 68 ms on one thread, 2026-12-17).
///
/// # Safety
/// The range is mapped writable and nothing else uses it.
#[cfg(unix)]
unsafe fn zero(at: u64, n: u64) {
    static THREADS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let threads = *THREADS.get_or_init(|| {
        let most = std::env::var("DS_ZERO_THREADS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(8);
        most.min(std::thread::available_parallelism().map_or(1, |p| p.get() as u64 / 2)).max(1)
    });
    if n == 0 {
        return;
    }
    let parts = zero_parts(n, threads);
    let part = |(a, e): (u64, u64)| unsafe { std::ptr::write_bytes(crate::guestspace::host(((at + a)) as u64) as *mut u8, 0, (e - a) as usize) };
    std::thread::scope(|s| {
        for &p in &parts[1..] {
            // (No thread to be had: here.)
            if std::thread::Builder::new().name("zero".into()).spawn_scoped(s, move || part(p)).is_err() {
                part(p);
            }
        }
        part(parts[0]);
    });
}

/// Direct memory's pages made before the title maps them. The kernel makes and clears a page of
/// the section at its first use, and the first GPU import over a 256 MiB stretch uses all of it at
/// once: ~21 ms on the thread that records the frame, three in a row where STAR WARS Galactic
/// Racer maps its new 928 MiB heap at the start of a race (2 ms each once the pages exist). Titles
/// take direct memory from the bottom up, so a helper keeps the pages up to `AHEAD` past the
/// highest mapping made, while the machine has memory to spare (`DS_DMEM_AHEAD_MIB`; 0: off, as
/// on a 16 GB machine, where the pages a title never touches are missed elsewhere).
#[cfg(target_os = "linux")]
pub mod ahead {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const AHEAD: u64 = 1 << 30;
    const STEP: u64 = 32 << 20;
    /// Memory left to the rest of the machine.
    pub(super) const SPARE: u64 = 6 << 30;
    /// The end of the highest mapping so far.
    static TOP: AtomicU64 = AtomicU64::new(0);
    static WAKE: (parking_lot::Mutex<()>, parking_lot::Condvar) = (parking_lot::Mutex::new(()), parking_lot::Condvar::new());

    /// Direct memory given back to the system (`give_back`) after the helper made it, made ahead
    /// again once the title allocates it again (f00ecca7d's point on main's design: before, the
    /// helper never went back below what it had made, and every page of a range released and
    /// allocated again, at a level load, was made at its first use).
    #[derive(Default)]
    pub(super) struct Again {
        /// Given back and not allocated since.
        punched: std::collections::BTreeMap<u64, u64>,
        /// Allocated again, to be made, the first allocated first.
        queue: std::collections::VecDeque<(u64, u64)>,
    }

    impl Again {
        pub(super) fn given_back(&mut self, a: u64, e: u64) {
            super::rs_add(&mut self.punched, a, e);
        }

        /// [a, e) is allocated again: whether any of it was given back (and is queued now).
        pub(super) fn allocated(&mut self, a: u64, e: u64) -> bool {
            let parts = super::rs_take(&mut self.punched, a, e);
            let any = !parts.is_empty();
            self.queue.extend(parts);
            any
        }

        /// The title released [a, e) again before it was made: it leaves the queue, and is given
        /// back still (made again once allocated again).
        pub(super) fn released(&mut self, a: u64, e: u64) {
            let mut left = std::collections::VecDeque::new();
            for (s, t) in std::mem::take(&mut self.queue) {
                for r in [(s, t.min(a)), (s.max(e), t)] {
                    if r.0 < r.1 {
                        left.push_back(r);
                    }
                }
                let (x, y) = (s.max(a), t.min(e));
                if x < y {
                    super::rs_add(&mut self.punched, x, y);
                }
            }
            self.queue = left;
        }

        /// The next piece to make, at most `STEP` bytes.
        pub(super) fn next(&mut self) -> Option<(u64, u64)> {
            let (a, e) = self.queue.pop_front()?;
            if e - a > STEP {
                self.queue.push_front((a + STEP, e));
            }
            Some((a, e.min(a + STEP)))
        }
    }

    static AGAIN: parking_lot::Mutex<Again> = parking_lot::Mutex::new(Again { punched: std::collections::BTreeMap::new(), queue: std::collections::VecDeque::new() });
    /// Whether the helper runs (nothing is kept for it otherwise).
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// [bytes made again after being given back, pieces left to their first use for want of memory].
    static AGAIN_MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    /// Direct memory the helper made: `untouched_to_ripe` doesn't take its pages for ones an import
    /// left behind.
    pub(super) static MADE: parking_lot::Mutex<std::collections::BTreeMap<u64, u64>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

    /// The pages of direct memory [a, e), made ahead (listed before they exist).
    fn make(fd: i32, a: u64, e: u64) -> std::io::Result<()> {
        super::rs_add(&mut MADE.lock(), a, e);
        make_pages(fd, a, e - a).inspect_err(|_| _ = super::rs_take(&mut MADE.lock(), a, e))
    }

    /// `give_back` let go of direct memory [a, e).
    pub(super) fn given_back(a: u64, e: u64) {
        super::rs_take(&mut MADE.lock(), a, e);
        if ON.load(Relaxed) {
            AGAIN.lock().given_back(a, e);
        }
    }

    /// The title released direct memory [a, e).
    pub(super) fn released(a: u64, e: u64) {
        if ON.load(Relaxed) {
            AGAIN.lock().released(a, e);
        }
    }

    /// The title allocated direct memory [a, e).
    pub(super) fn allocated(a: u64, e: u64) {
        if ON.load(Relaxed) && AGAIN.lock().allocated(a, e) {
            let _g = WAKE.0.lock();
            WAKE.1.notify_one();
        }
    }

    /// Status: direct memory made ahead again after it was given back (empty when none).
    pub fn again_status() -> String {
        let [n, short] = AGAIN_MADE.each_ref().map(|x| x.load(Relaxed));
        if n + short == 0 {
            return String::new();
        }
        format!("; direct memory given back and allocated again, made ahead again: {} MiB, {short} pieces left to their first use for want of memory", n >> 20)
    }

    /// Up to where pages are to exist with the highest mapping ending at `top`.
    pub(super) fn target(top: u64, ahead: u64, size: u64) -> u64 {
        if top == 0 || ahead == 0 { 0 } else { (top + ahead).next_multiple_of(STEP).min(size) }
    }

    /// Direct memory up to `end` is being mapped.
    pub(super) fn mapped(end: u64, warn: fn(&str)) {
        if TOP.fetch_max(end, Relaxed) >= end {
            return;
        }
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let ahead = std::env::var("DS_DMEM_AHEAD_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or_else(|| if cfg!(test) || meminfo("MemTotal:") < SMALL_MACHINE { 0 } else { AHEAD }, |m| m << 20);
            if ahead > 0 && std::thread::Builder::new().name("dmem-ahead".into()).spawn(move || helper(ahead, warn)).is_ok() {
                ON.store(true, Relaxed);
            }
        });
        let _g = WAKE.0.lock();
        WAKE.1.notify_one();
    }

    /// RAM under which no pages are made ahead: between a 16 GB machine's and a 24 GB one's, whose
    /// `MemTotal` is a little less than what is installed.
    pub(super) const SMALL_MACHINE: u64 = 20 << 30;

    /// Memory the kernel can give without swapping, bytes.
    fn available() -> u64 {
        meminfo("MemAvailable:")
    }

    /// A `/proc/meminfo` entry, bytes.
    pub fn meminfo(name: &str) -> u64 {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        m.lines().find_map(|l| l.strip_prefix(name)?.trim().strip_suffix(" kB")?.trim().parse::<u64>().ok()).unwrap_or(0) << 10
    }

    /// Makes the pages of [off, off+len) of the section file `fd` that it doesn't have, cleared;
    /// those that exist keep their bytes. Not by `fallocate`: its pages are cleared only when a
    /// processor first touches them. A GPU import pins them as they are, and on some kernels (7.0;
    /// not 7.3) that later clearing wipes what the GPU has written there since.
    pub(super) fn make_pages(fd: i32, off: u64, len: u64) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind};
        // (Before Linux 5.14 the call fails: nothing is made ahead there.)
        let at = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, off as libc::off_t) };
        if at == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        let done = loop {
            if unsafe { libc::madvise(at, len as usize, libc::MADV_POPULATE_WRITE) } == 0 {
                break Ok(());
            }
            let e = Error::last_os_error();
            if e.kind() == ErrorKind::Interrupted {
                continue;
            }
            break Err(e);
        };
        unsafe { libc::munmap(at, len as usize) };
        done
    }

    fn helper(ahead: u64, warn: fn(&str)) {
        let Some(h) = super::handle(super::Sec::Dmem) else { return };
        let fd = h as usize as i32 - 1;
        let size = crate::guestmem::DMEM_SIZE;
        let mut done = 0u64;
        loop {
            // (Given back and allocated again first: the title is about to use it.)
            let again = AGAIN.lock().next();
            if let Some((a, e)) = again {
                if available() < SPARE + STEP {
                    AGAIN_MADE[1].fetch_add(1, Relaxed);
                    continue;
                }
                match make(fd, a, e) {
                    Ok(()) => _ = AGAIN_MADE[0].fetch_add(e - a, Relaxed),
                    Err(err) => warn(&format!("mem: direct memory not made ahead again: {err}")),
                }
                continue;
            }
            let want = target(TOP.load(Relaxed), ahead, size);
            if done >= want {
                let mut g = WAKE.0.lock();
                if done >= target(TOP.load(Relaxed), ahead, size) && AGAIN.lock().queue.is_empty() {
                    WAKE.1.wait(&mut g);
                }
                continue;
            }
            if available() < SPARE + STEP {
                std::thread::sleep(std::time::Duration::from_millis(500));
                continue;
            }
            let n = STEP.min(size - done);
            if let Err(e) = make(fd, done, done + n) {
                warn(&format!("mem: direct memory not made ahead of use: {e}"));
                return;
            }
            done += n;
        }
    }

    #[cfg(test)]
    mod tests {
        /// Pages made ahead are cleared when they are made: the kernel counts them as data. Those of
        /// `fallocate` it counts as a hole until a processor touches them, and clears them then.
        #[test]
        fn pages_made_ahead_are_cleared_at_once_and_existing_ones_kept() {
            let fd = unsafe { libc::memfd_create(c"ahead-test".as_ptr(), libc::MFD_CLOEXEC) };
            assert!(fd >= 0);
            let n = 8 * 4096u64;
            assert_eq!(unsafe { libc::ftruncate(fd, n as libc::off_t) }, 0);
            assert_eq!(unsafe { libc::pwrite(fd, [7u8; 4].as_ptr().cast(), 4, 3 * 4096) }, 4);
            super::make_pages(fd, 4096, n - 4096).unwrap();
            assert_eq!(unsafe { libc::lseek(fd, 0, libc::SEEK_DATA) }, 4096, "page 0 was not asked for");
            assert_eq!(unsafe { libc::lseek(fd, 4096, libc::SEEK_HOLE) }, n as libc::off_t, "every page asked for is there");
            let mut b = [1u8; 4];
            for (page, want) in [(1, [0u8; 4]), (3, [7; 4]), (7, [0; 4])] {
                assert_eq!(unsafe { libc::pread(fd, b.as_mut_ptr().cast(), 4, page * 4096) }, 4);
                assert_eq!(b, want, "page {page}");
            }
            unsafe { libc::close(fd) };
        }

        /// What a device writes into pages made ahead stays when the processor reads them first
        /// afterwards. (The dma-buf's own mapping stands for the device: it reaches the pages past
        /// the section file, as an import does.)
        #[test]
        #[ignore = "requires /dev/udmabuf"]
        fn a_devices_writes_to_pages_made_ahead_survive_the_first_read() {
            #[repr(C)]
            struct Create {
                memfd: u32,
                flags: u32,
                offset: u64,
                size: u64,
            }
            const UDMABUF_CREATE: u64 = 0x4018_7542;
            let n = 2u64 << 20;
            unsafe {
                let fd = libc::memfd_create(c"ahead-test".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING);
                assert!(fd >= 0 && libc::ftruncate(fd, n as libc::off_t) == 0);
                assert_eq!(libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK), 0);
                super::make_pages(fd, 0, n).unwrap();
                let dev = libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
                assert!(dev >= 0, "no /dev/udmabuf: {}", std::io::Error::last_os_error());
                let buf = libc::ioctl(dev, UDMABUF_CREATE as _, &Create { memfd: fd as u32, flags: 1, offset: 0, size: n });
                assert!(buf >= 0, "{}", std::io::Error::last_os_error());
                let map = |f: i32| {
                    let a = libc::mmap(std::ptr::null_mut(), n as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, f, 0);
                    assert_ne!(a, libc::MAP_FAILED);
                    a as *mut u32
                };
                let device = map(buf);
                (0..n as usize / 4096).for_each(|k| device.add(k * 1024).write_volatile(0x5555 + k as u32));
                let cpu = map(fd);
                let lost = (0..n as usize / 4096).filter(|&k| cpu.add(k * 1024).read_volatile() != 0x5555 + k as u32).count();
                assert_eq!(lost, 0, "pages cleared at the processor's first read");
                libc::munmap(device.cast(), n as usize);
                libc::munmap(cpu.cast(), n as usize);
                [buf, dev, fd].into_iter().for_each(|f| _ = libc::close(f));
            }
        }

        /// What was given back is made again once allocated again, only that part, in steps;
        /// what was never given back, or was allocated again already, is not.
        #[test]
        fn given_back_memory_is_made_again_once_allocated_again() {
            use super::{Again, STEP};
            let mut r = Again::default();
            r.given_back(0, 3 * STEP);
            assert!(!r.allocated(4 * STEP, 5 * STEP), "never given back");
            assert!(r.allocated(STEP, 3 * STEP));
            assert_eq!(r.next(), Some((STEP, 2 * STEP)));
            assert_eq!(r.next(), Some((2 * STEP, 3 * STEP)));
            assert_eq!(r.next(), None);
            assert!(!r.allocated(STEP, 2 * STEP), "allocated again already");
            assert!(r.allocated(0, 3 * STEP), "the part still given back");
            assert_eq!(r.next(), Some((0, STEP)));
            assert_eq!(r.next(), None);
            // Released again before it was made: out of the queue, made once allocated again.
            r.given_back(4 * STEP, 7 * STEP);
            assert!(r.allocated(4 * STEP, 7 * STEP));
            r.released(5 * STEP, 6 * STEP);
            assert_eq!(r.next(), Some((4 * STEP, 5 * STEP)));
            assert_eq!(r.next(), Some((6 * STEP, 7 * STEP)));
            assert_eq!(r.next(), None);
            assert!(r.allocated(5 * STEP, 6 * STEP), "still given back");
            assert_eq!(r.next(), Some((5 * STEP, 6 * STEP)));
        }

        #[test]
        fn pages_are_made_a_stretch_past_the_highest_mapping() {
            use super::{STEP, target};
            assert_eq!(target(0, 1 << 30, 12 << 30), 0, "nothing mapped yet");
            assert_eq!(target(STEP, 1 << 30, 12 << 30), STEP + (1 << 30));
            assert_eq!(target(STEP + 1, 1 << 30, 12 << 30), 2 * STEP + (1 << 30));
            assert_eq!(target(12 << 30, 1 << 30, 12 << 30), 12 << 30, "never past the section");
            assert_eq!(target(STEP, 0, 12 << 30), 0, "off");
        }
    }
}

#[cfg(all(test, unix))]
mod zero_tests {
    use super::{zero, zero_parts};

    #[test]
    fn parts_cover_the_range_once() {
        for n in [1, 4096, 16 << 20, (33 << 20) + 4096, (128 << 20) + 4096, 816 << 20] {
            let p = zero_parts(n, 8);
            assert!(p.len() <= 8 && p[0].0 == 0 && p.last().unwrap().1 == n, "{n}: {p:?}");
            assert!(p.windows(2).all(|w| w[0].1 == w[1].0), "{n}: {p:?}");
        }
        assert_eq!(zero_parts(20 << 20, 8).len(), 1, "small ranges on the caller's thread");
        assert_eq!(zero_parts(816 << 20, 8).len(), 8);
    }

    #[test]
    fn zeroes_the_range_and_nothing_beside_it() {
        let n = (40 << 20) + 4096;
        let mut v = vec![0xa5u8; n + 2 * 4096];
        unsafe { zero(v.as_mut_ptr() as u64 + 4096, n as u64) };
        assert!(v[..4096].iter().chain(&v[4096 + n..]).all(|&b| b == 0xa5));
        assert!(v[4096..4096 + n].iter().all(|&b| b == 0));
    }
}

/// The runtime's protection overlay and diagnostic sink; temporary until guestmem owns them.
#[derive(Clone, Copy)]
pub struct SectionHooks {
    pub query: fn(u64) -> Option<vm::Region>,
    pub warn: fn(&str),
}

/// Maps a view of `sec` at [va, va+n) (offset `off`) into placeholders,
/// commits its pages and gives it protection `prot`.
pub fn map_view(va: u64, n: u64, sec: Sec, off: u64, prot: u32, hooks: SectionHooks) -> Result<(), String> {
    map_view_with(va, n, sec, off, prot, false, hooks)
}

/// `map_view` for a new guest mapping: its pages read as zeros where the
/// section's pages are stale (anonymous offsets used before, direct memory
/// allocated again: fresh flexible memory is zero-filled on the console).
pub fn map_new_view(va: u64, n: u64, sec: Sec, off: u64, prot: u32, hooks: SectionHooks) -> Result<(), String> {
    map_view_with(va, n, sec, off, prot, true, hooks)
}

/// The section ranges a fresh view of [off, off+n) must zero (`map_view_with`), taken
/// from the state (and the direct memory's marked dirty).
fn stale_for(sec: Sec, off: u64, n: u64) -> Vec<(u64, u64)> {
    match STATE.lock().as_mut() {
        Some(st) if sec == Sec::Dmem => {
            // (Mapped again, allocated or not: its pages stay.)
            #[cfg(target_os = "linux")]
            st.in_use(sec, off, off + n);
            let z = rs_take(&mut st.zero_next, off, off + n);
            rs_add(&mut st.dirty[0], off, off + n);
            z
        }
        Some(st) => rs_take(&mut st.dirty[1], off, off + n),
        None => Vec::new(),
    }
}

fn map_view_with(va: u64, n: u64, sec: Sec, off: u64, prot: u32, fresh: bool, hooks: SectionHooks) -> Result<(), String> {
    let h = handle(sec).ok_or("sections not set up")?;
    #[cfg(target_os = "linux")]
    if sec == Sec::Dmem {
        ahead::mapped(off + n, hooks.warn);
    }
    #[cfg(unix)]
    let t = std::time::Instant::now();
    isolate(va, n, hooks.query)?;
    #[cfg(unix)]
    let t_iso = t.elapsed().as_micros() as u64;
    // Linux: one mmap at the view's own protection. Each mmap or mprotect waits for the
    // process's mm lock, which the write watch's scans (some 370,000 a second) keep
    // read-held: a writer gets it only once the kernel hands it over, ~4 ms. The
    // commit and protection after the map (Windows' steps; mprotects here) were two more
    // of those under the mapping guard, every take waiting (2026-11-26: section
    // commits held it 8-38 ms, four gfx workers stalled 107-108 ms at once in play).
    #[cfg(unix)]
    unsafe {
        let stale = if fresh {
            stale_for(sec, off, n)
        } else {
            // (Mapped again: not given back under the mapping, `give_back`, and its direct
            // memory may hold data from now on, as through a fresh view.)
            #[cfg(target_os = "linux")]
            if let Some(st) = STATE.lock().as_mut() {
                st.in_use(sec, off, off + n);
                if sec == Sec::Dmem {
                    rs_add(&mut st.dirty[0], off, off + n);
                }
            }
            Vec::new()
        };
        // (Writable while stale bytes are zeroed through it.)
        let first = if stale.is_empty() { prot } else { PAGE_EXECUTE_READWRITE };
        let t = std::time::Instant::now();
        let v = vm::map_view(h, va, off, n, first);
        let t_map = t.elapsed().as_micros() as u64;
        if let Err(e) = v {
            // (Still to be zeroed at the next map.)
            if let Some(st) = STATE.lock().as_mut() {
                for &(a, e) in &stale {
                    rs_add(if sec == Sec::Dmem { &mut st.zero_next } else { &mut st.dirty[1] }, a, e);
                }
            }
            return Err(format!("mapping a view at {va:#x}+{n:#x} (offset {off:#x}): error {e}"));
        }
        let t = std::time::Instant::now();
        for (a, e) in stale {
            zero(va + (a - off), e - a);
            ZEROED[(sec == Sec::Anon) as usize].fetch_add(e - a, Ordering::Relaxed);
        }
        let t_zero = t.elapsed().as_micros() as u64;
        let t = std::time::Instant::now();
        if first != prot {
            vm::protect(va, n, prot).map_err(|e| format!("protecting the view at {va:#x}: error {e}"))?;
        }
        VIEW_PHASES.with(|p| p.set([t_iso, t_map, t_zero, t.elapsed().as_micros() as u64]));
        return Ok(());
    }
    #[cfg(windows)]
    unsafe {
        vm::map_view(h, va, off, n, PAGE_EXECUTE_READWRITE).map_err(|e| format!("mapping a view at {va:#x}+{n:#x} (offset {off:#x}): error {e}"))?;
        if let Err(e) = vm::commit(va, n, PAGE_EXECUTE_READWRITE) {
            let _ = vm::unmap_view(va);
            return Err(format!("committing {va:#x}+{n:#x}: error {e}"));
        }
        if fresh {
            for (a, e) in stale_for(sec, off, n) {
                std::ptr::write_bytes(crate::guestspace::host(((va + (a - off))) as u64) as *mut u8, 0, (e - a) as usize);
                ZEROED[(sec == Sec::Anon) as usize].fetch_add(e - a, Ordering::Relaxed);
            }
        }
        if prot != PAGE_EXECUTE_READWRITE {
            vm::protect(va, n, prot).map_err(|e| format!("protecting the view at {va:#x}: error {e}"))?;
        }
    }
    #[cfg(windows)]
    Ok(())
}

/// Unmaps the view starting at `va` (its range becomes a placeholder).
pub fn unmap_view(va: u64) -> Result<(), String> {
    vm::unmap_view(va).map_err(|e| format!("unmapping the view at {va:#x}: error {e}"))
}

/// Maps the alias of the guest mapping [va, va+n) (`sec` at `off`) in the
/// first slot whose range is free, preferring a slot whose alias views
/// adjoin it (one import may then span both: a binding over two mappings
/// whose aliases lie in different slots cannot be imported). An alias left
/// there for an import (`alias_unref`) that maps the very same pages serves
/// the new mapping too: a title that unmaps and maps one heap again and again
/// then needs no further slot. Returns the slot.
pub fn map_alias(va: u64, n: u64, sec: Sec, off: u64, hooks: SectionHooks) -> Result<u8, String> {
    if let Some(slot) = take_back_alias(va, n, sec, off) {
        return Ok(slot);
    }
    let adjoins = |slot: u8| {
        STATE.lock().as_ref().is_some_and(|s| {
            s.aliases.range(..(slot, va)).next_back().is_some_and(|(&(sl, st), a)| sl == slot && st + a.size == va) || s.aliases.contains_key(&(slot, va + n))
        })
    };
    let (mut order, rest): (Vec<u8>, Vec<u8>) = (0..alias_slots() as u8).partition(|&sl| adjoins(sl));
    order.extend(rest);
    for slot in order {
        if map_alias_in(va, n, sec, off, slot, hooks).is_ok() {
            return Ok(slot);
        }
    }
    Err(format!("no free alias slot for {va:#x}+{n:#x}"))
}

/// References again an alias view of exactly guest [va, va+n) without a reference, still mapped
/// for an import, that maps `sec` at `off`. (Under the list's lock: one that `retry_deferred`
/// has taken to look at is not in it, and is left alone.)
fn take_back_alias(va: u64, n: u64, sec: Sec, off: u64) -> Option<u8> {
    let mut deferred = DEFERRED.lock();
    let mut g = STATE.lock();
    let s = g.as_mut()?;
    let i = deferred.iter().position(|&key| {
        key.1 == va && s.aliases.get(&key).is_some_and(|a| a.refs == 0 && a.size == n && a.sec == sec && a.off == off)
    })?;
    let key = deferred.swap_remove(i);
    s.aliases.get_mut(&key)?.refs = n;
    Some(key.0)
}

/// Maps the alias of guest [va, va+n) (`sec` at `off`) in `slot`, when no
/// alias view there overlaps it.
pub fn map_alias_in(va: u64, n: u64, sec: Sec, off: u64, slot: u8, hooks: SectionHooks) -> Result<(), String> {
    if !alias_free(va, n, slot) {
        return Err(format!("alias slot {slot} is taken at {va:#x}+{n:#x}"));
    }
    map_view(alias_of(va, slot), n, sec, off, PAGE_READWRITE, hooks)?;
    if let Some(s) = STATE.lock().as_mut() {
        s.aliases.insert((slot, va), Alias { size: n, refs: n, sec, off });
    }
    Ok(())
}

/// Whether no alias view in `slot` overlaps guest [a, a+n).
pub fn alias_free(a: u64, n: u64, slot: u8) -> bool {
    STATE.lock().as_ref().is_none_or(|s| !s.aliases.range(..(slot, a + n)).next_back().is_some_and(|(&(sl, st), al)| sl == slot && st + al.size > a))
}

/// Whether alias views in `slot` cover guest [a, a+n) without a gap.
pub fn alias_covers(a: u64, n: u64, slot: u8) -> bool {
    STATE.lock().as_ref().is_some_and(|s| covers(s, slot, a, n))
}

fn covers(s: &State, slot: u8, a: u64, n: u64) -> bool {
    let mut p = a;
    while p < a + n {
        match s.aliases.range(..=(slot, p)).next_back() {
            Some((&(sl, st), al)) if sl == slot && st <= p && p < st + al.size => p = st + al.size,
            _ => return false,
        }
    }
    true
}

/// Whether alias views in `slot` cover guest [a, a+n) without a gap and map
/// it to `sec` at `off` (its first byte), as the guest's view there does now.
/// An alias left mapped for an import after the guest view it served went
/// (`alias_unref`) still covers those addresses, but maps the pages the
/// title had there before: an import made through it read them, and the
/// GPU drew and stored stale data there (front end 2's audit, 2026-11-30:
/// level reloads' meshes over textures that pools held before).
pub fn alias_maps(a: u64, n: u64, slot: u8, sec: Sec, off: u64) -> bool {
    let g = STATE.lock();
    let Some(s) = g.as_ref() else { return false };
    let mut p = a;
    while p < a + n {
        match s.aliases.range(..=(slot, p)).next_back() {
            Some((&(sl, st), al)) if sl == slot && st <= p && p < st + al.size && al.sec == sec && al.off + (p - st) == off + (p - a) => p = st + al.size,
            _ => return false,
        }
    }
    true
}

/// The guest bytes [va, va+n) no longer map through their alias in `slot`:
/// once an alias view has none left it is unmapped, unless `imported(alias
/// guest range)` says a GPU import may still use it (`retry_deferred` later).
pub fn alias_unref(va: u64, n: u64, slot: u8, imported: impl Fn(u64, u64, u8) -> bool) {
    let done = {
        let mut g = STATE.lock();
        let Some(s) = g.as_mut() else { return };
        let Some((&key, a)) = s.aliases.range_mut(..=(slot, va)).next_back().filter(|((sl, st), a)| *sl == slot && *st + a.size > va) else { return };
        a.refs = a.refs.saturating_sub(n);
        (a.refs == 0).then_some((key, a.size))
    };
    if let Some(((sl, st), size)) = done {
        if imported(st, size, sl) {
            DEFERRED.lock().push((sl, st));
        } else {
            drop_alias(sl, st);
        }
    }
}

fn drop_alias(slot: u8, va: u64) {
    let _ = unmap_view(alias_of(va, slot));
    if let Some(s) = STATE.lock().as_mut() {
        s.aliases.remove(&(slot, va));
    }
}

/// Unmaps deferred alias views no import covers any more.
pub fn retry_deferred(imported: impl Fn(u64, u64, u8) -> bool) {
    let list = std::mem::take(&mut *DEFERRED.lock());
    let mut keep = Vec::new();
    for (slot, va) in list {
        let size = STATE.lock().as_ref().and_then(|s| s.aliases.get(&(slot, va)).map(|a| a.size)).unwrap_or(0);
        if size > 0 && imported(va, size, slot) {
            keep.push((slot, va));
        } else {
            drop_alias(slot, va);
        }
    }
    DEFERRED.lock().extend(keep);
}

/// The alias slot whose adjacent alias views cover guest [a, a+n) without
/// a gap (one import may span them), if any.
pub fn alias_slot_for(a: u64, n: u64) -> Option<u8> {
    let g = STATE.lock();
    let s = g.as_ref()?;
    (0..alias_slots() as u8).find(|&slot| covers(s, slot, a, n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::Win32::System::Memory::PAGE_READWRITE;

    fn test_hooks() -> SectionHooks {
        SectionHooks {
            query: |a| vm::query(a, #[cfg(unix)] |_, end| (end, false)),
            warn: |message| eprintln!("{message}"),
        }
    }

    /// The alias slots' variable, read as the environment has it.
    #[test]
    fn a_digit_is_read_from_the_environment() {
        assert_eq!(env_digit("PRISM5_NO_SUCH_VARIABLE"), None);
        for (text, want) in [("5", Some(5)), ("12", None), ("x", None), ("", None)] {
            unsafe { std::env::set_var("PRISM5_TEST_DIGIT", text) };
            assert_eq!(env_digit("PRISM5_TEST_DIGIT"), want, "{text:?}");
        }
    }

    /// Views, splits, aliases and contents that follow the section pages,
    /// in a private test range.
    #[test]
    fn views_follow_section_pages() {
        // (Its alias slots end below the 47-bit limit, and clear of the program at 0x55...)
        // (macOS: the last alias slot lies 81.5 TiB above, below the 128 TiB there are.)
        let base = if cfg!(target_os = "macos") { 0x2000_0000_0000u64 } else if cfg!(target_os = "linux") { 0x3000_0000_0000 } else { 0x6000_0000_0000 };
        #[cfg(unix)]
        assert!(section_view(Sec::Anon).is_err(), "not set up yet");
        reserve(base, 1 << 30, 64 << 20, 64 << 20, || false).expect("reserving the test range");
        let k = 16u64 << 10;
        // A view at offset 0, written; unmapped; mapped elsewhere: same data.
        map_view(base, 4 * k, Sec::Dmem, 0, PAGE_READWRITE, test_hooks()).unwrap();
        unsafe { std::ptr::write_volatile(crate::guestspace::host(((base + k)) as u64) as *mut u32, 0xDEAD_BEEF) };
        #[cfg(unix)]
        unsafe {
            let (physical, len) = section_view(Sec::Dmem).unwrap();
            assert_eq!(len, 64 << 20);
            let mut bytes = [0; 4];
            phys_read(Sec::Dmem, k, &mut bytes).unwrap();
            assert_eq!(u32::from_ne_bytes(bytes), 0xDEAD_BEEF);
            assert_eq!(dmem_view_piece(physical + k, 4).unwrap().1, k);
            assert!(dmem_view_piece(physical + len - 1, 2).is_none());
            assert!(phys_view(Sec::Dmem, u64::MAX, 2).is_err());
            assert!(phys_read(Sec::Dmem, len, &mut []).is_ok());
        }
        unmap_view(base).unwrap();
        map_view(base + (1 << 20), 4 * k, Sec::Dmem, 0, PAGE_READWRITE, test_hooks()).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host(((base + (1 << 20) + k)) as u64) as *const u32) }, 0xDEAD_BEEF);
        // Its alias shows the same pages; writes through either show in both.
        let slot = map_alias(base + (1 << 20), 4 * k, Sec::Dmem, 0, test_hooks()).unwrap();
        let al = alias_of(base + (1 << 20), slot);
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host(((al + k)) as u64) as *const u32) }, 0xDEAD_BEEF);
        unsafe { std::ptr::write_volatile(crate::guestspace::host(((al + 2 * k)) as u64) as *mut u32, 7) };
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host(((base + (1 << 20) + 2 * k)) as u64) as *const u32) }, 7);
        // Splitting a view: unmap it, map two views over the same offsets.
        unmap_view(base + (1 << 20)).unwrap();
        map_view(base + (1 << 20), k, Sec::Dmem, 0, PAGE_READWRITE, test_hooks()).unwrap();
        map_view(base + (1 << 20) + k, 3 * k, Sec::Dmem, k, PAGE_READWRITE, test_hooks()).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host(((base + (1 << 20) + k)) as u64) as *const u32) }, 0xDEAD_BEEF);
        // A new mapping where an alias is still referenced takes another slot.
        let slot2 = map_alias(base + (1 << 20), k, Sec::Dmem, 0, test_hooks()).unwrap();
        assert_ne!(slot, slot2);
        assert_eq!(alias_slot_for(base + (1 << 20), 4 * k), Some(slot));
        assert_eq!(alias_slot_for(base + (1 << 20), k), Some(slot.min(slot2)));
        assert_eq!(alias_slot_for(base + (1 << 20), 5 * k), None);
        // Bridging: an alias of the next view in the first one's slot makes
        // that slot cover both.
        assert!(!alias_free(base + (1 << 20), k, slot));
        assert!(alias_free(base + (1 << 20) + 4 * k, k, slot));
        map_alias_in(base + (1 << 20) + 4 * k, k, Sec::Dmem, 4 * k, slot, test_hooks()).unwrap();
        assert!(alias_covers(base + (1 << 20) + 4 * k, k, slot));
        assert!(map_alias_in(base + (1 << 20) + 4 * k, k, Sec::Dmem, 4 * k, slot, test_hooks()).is_err(), "taken");
        assert_eq!(alias_slot_for(base + (1 << 20), 5 * k), Some(slot));
        // Unmapped placeholders coalesce for a larger view.
        unmap_view(base + (1 << 20)).unwrap();
        unmap_view(base + (1 << 20) + k).unwrap();
        map_view(base + (1 << 20), 4 * k, Sec::Anon, 0, PAGE_READWRITE, test_hooks()).unwrap();
        unmap_view(base + (1 << 20)).unwrap();
        // The anonymous allocator coalesces.
        let a = anon_alloc(k).unwrap();
        let b = anon_alloc(2 * k).unwrap();
        anon_free(a, k);
        anon_free(b, 2 * k);
        assert_eq!(anon_alloc(64 << 20), Some(0));
        // An alias an import still holds serves the same pages mapped there again; other pages,
        // or a second mapping of them, need a slot of their own, and it goes once no import is left.
        let at = base + (5 << 20);
        let held = |_, _, _| true;
        let first = map_alias(at, k, Sec::Dmem, 0, test_hooks()).unwrap();
        for _ in 0..2 * ALIAS_SLOTS_MAX {
            alias_unref(at, k, first, held);
            assert_eq!(map_alias(at, k, Sec::Dmem, 0, test_hooks()), Ok(first));
        }
        assert_ne!(map_alias(at, k, Sec::Dmem, 0, test_hooks()), Ok(first), "referenced");
        alias_unref(at, k, first, held);
        assert_ne!(map_alias(at, k, Sec::Dmem, k, test_hooks()), Ok(first), "other pages");
        retry_deferred(held);
        assert!(!alias_free(at, k, first));
        assert_eq!(map_alias(at, k, Sec::Dmem, 0, test_hooks()), Ok(first));
        retry_deferred(|_, _, _| false);
        assert!(!alias_free(at, k, first), "referenced again, so not let go");
        alias_unref(at, k, first, |_, _, _| false);
        assert!(alias_free(at, k, first));
        // A new view of anonymous offsets freed after use reads zeros.
        let at = base + (2 << 20);
        map_new_view(at, 4 * k, Sec::Anon, 0, PAGE_READWRITE, test_hooks()).unwrap();
        unsafe { std::ptr::write_volatile(crate::guestspace::host(((at + k)) as u64) as *mut u32, 5) };
        unmap_view(at).unwrap();
        anon_free(0, 64 << 20);
        assert_eq!(anon_alloc(4 * k), Some(0));
        map_new_view(at, 4 * k, Sec::Anon, 0, PAGE_READWRITE, test_hooks()).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host(((at + k)) as u64) as *const u32) }, 0);
        #[cfg(unix)]
        unsafe {
            let (physical, len) = section_view(Sec::Anon).unwrap();
            assert_eq!(len, 64 << 20);
            phys_write(Sec::Anon, k, &0x1234_5678u32.to_ne_bytes()).unwrap();
            assert_eq!(std::ptr::read_volatile(crate::guestspace::host(((at + k)) as u64) as *const u32), 0x1234_5678);
            unmap_view(at).unwrap();
            let mut bytes = [0; 4];
            phys_read(Sec::Anon, k, &mut bytes).unwrap();
            assert_eq!(u32::from_ne_bytes(bytes), 0x1234_5678);
            assert_eq!(phys_view(Sec::Anon, k, 4).unwrap() as u64, physical + k);
            assert!(phys_view(Sec::Anon, len - 1, 2).is_err());
            map_view(at, 4 * k, Sec::Anon, 0, PAGE_READWRITE, test_hooks()).unwrap();
        }
        unmap_view(at).unwrap();
        // Direct memory keeps its contents across mappings until it is
        // allocated again; then its next mapping reads zeros.
        let at = base + (3 << 20);
        map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE, test_hooks()).unwrap();
        unsafe { std::ptr::write_volatile(crate::guestspace::host((at) as u64) as *mut u32, 9) };
        unmap_view(at).unwrap();
        map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE, test_hooks()).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host((at) as u64) as *const u32) }, 9);
        unmap_view(at).unwrap();
        dmem_allocated(8 * k, 4 * k);
        map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE, test_hooks()).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host((at) as u64) as *const u32) }, 0);
        // Released, its pages go back to the system, but not those GPU memory holds.
        #[cfg(target_os = "linux")]
        {
            for p in 0..4 {
                unsafe { std::ptr::write_volatile(crate::guestspace::host(((at + p * k)) as u64) as *mut u32, 9) };
            }
            unmap_view(at).unwrap();
            dmem_released(8 * k, 4 * k);
            dmem_allocated(11 * k, k);
            assert!(give_back(u64::MAX, |_, _, _, _| vec![(9 * k, 10 * k)]) >= 2 * k);
            map_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE, test_hooks()).unwrap();
            let read: Vec<u32> = (0..4).map(|p| unsafe { std::ptr::read_volatile(crate::guestspace::host(((at + p * k)) as u64) as *const u32) }).collect();
            assert_eq!(read, [0, 9, 0, 9], "given back, held by the GPU, given back, allocated again");
            // Released, then mapped again without an allocation: its pages are not given back
            // under the mapping.
            unsafe { std::ptr::write_volatile(crate::guestspace::host((at) as u64) as *mut u32, 7) };
            unmap_view(at).unwrap();
            dmem_released(8 * k, 4 * k);
            map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE, test_hooks()).unwrap();
            give_back(u64::MAX, |_, _, _, _| Vec::new());
            assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host((at) as u64) as *const u32) }, 7, "mapped again before its turn");
            // Pages the title never mapped that an import made: given back; those it mapped stay.
            let fd = handle(Sec::Dmem).unwrap() as usize as i32 - 1;
            let far = 64 * k;
            ahead::make_pages(fd, far, k).unwrap();
            // (And pages made ahead of use: kept.)
            let made = 72 * k;
            ahead::MADE.lock().insert(made, made + k);
            ahead::make_pages(fd, made, k).unwrap();
            give_back(u64::MAX, |_, _, _, _| Vec::new());
            let d = unsafe { libc::lseek(fd, far as libc::off_t, libc::SEEK_DATA) };
            assert!(d < 0 || d as u64 >= far + k, "never mapped, made by an import: a hole again");
            assert_eq!(unsafe { libc::lseek(fd, made as libc::off_t, libc::SEEK_DATA) }, made as libc::off_t, "made ahead: kept");
            ahead::MADE.lock().clear();
            assert_eq!(unsafe { std::ptr::read_volatile(crate::guestspace::host(at) as *const u32) }, 7, "mapped: kept");
        }
        unmap_view(at).unwrap();
        #[cfg(unix)]
        {
            let old = section_view(Sec::Anon).unwrap().0;
            reserve(base + (2 << 30), 1 << 30, 32 << 20, 16 << 20, || false).unwrap();
            let (new, len) = section_view(Sec::Anon).unwrap();
            assert_ne!(new, old);
            assert_eq!(len, 16 << 20);
            assert_eq!(section_view(Sec::Dmem).unwrap().1, 32 << 20);
            assert!(phys_view(Sec::Anon, 16 << 20, 1).is_err());
            let mut bytes = [0xff; 4];
            unsafe { phys_read(Sec::Anon, k, &mut bytes).unwrap(); }
            assert_eq!(bytes, [0; 4], "new backing must not see old contents");
        }
    }

    #[test]
    fn range_sets() {
        let mut m = BTreeMap::new();
        rs_add(&mut m, 10, 20);
        rs_add(&mut m, 30, 40);
        rs_add(&mut m, 20, 25);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(10, 25), (30, 40)]);
        rs_add(&mut m, 5, 35);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(5, 40)]);
        assert_eq!(rs_take(&mut m, 10, 20), vec![(10, 20)]);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(5, 10), (20, 40)]);
        assert_eq!(rs_take(&mut m, 0, 30), vec![(5, 10), (20, 30)]);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(30, 40)]);
        assert_eq!(rs_take(&mut m, 50, 60), vec![]);
        assert_eq!(rs_take(&mut m, 35, 45), vec![(35, 40)]);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(30, 35)]);
    }
}
