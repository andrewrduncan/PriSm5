//! Guest memory imported as a dma-buf (Linux).
//!
//! The guest's memory is shared section memory: a `memfd` mapped into the guest's
//! address space (`platform::os::MapViewOfFile3`). VK_EXT_external_memory_host
//! hands such a pointer to the kernel driver as a user pointer, and amdgpu refuses
//! every one of them: libdrm's `amdgpu_create_bo_from_user_mem` always asks for
//! `AMDGPU_GEM_USERPTR_ANONONLY`, and the kernel answers `-EPERM` for any VMA backed
//! by a file (`amdgpu_ttm_tt_get_user_pages`). RADV reports that as
//! VK_ERROR_UNKNOWN / INVALID_EXTERNAL_HANDLE, every import of guest memory fails,
//! and the renderer falls back to copies on every use (about 2 fps on RDNA4).
//!
//! The same pages can reach the GPU another way: `/dev/udmabuf` wraps ranges of a
//! sealed memfd in a dma-buf, which the driver imports through
//! VK_EXT_external_memory_dma_buf. The GPU then reads and writes the section's own
//! pages, exactly as with a host-pointer import (the import pins them; the
//! renderer's invalidation of imports after remapping is unchanged).
//!
//! Policy (`DS_LINUX_IMPORT`): `auto` (default) tries the host pointer first and
//! turns to dma-bufs for the rest of the run once a host import failed where a
//! dma-buf import worked; `dmabuf` uses dma-bufs first; `host` never uses them.
use super::super::{Ctx, FreeTracked, track_mem};
use ash::vk;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    Auto,
    DmaBuf,
    Host,
}

fn policy() -> Policy {
    static P: OnceLock<Policy> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("DS_LINUX_IMPORT").ok().as_deref().map(str::trim) {
        Some("dmabuf") | Some("dma-buf") | Some("udmabuf") => Policy::DmaBuf,
        Some("host") | Some("0") => Policy::Host,
        _ => Policy::Auto,
    })
}

/// Whether to enable the dma-buf extensions at all.
pub fn wanted() -> bool {
    policy() != Policy::Host
}

/// Set once dma-bufs took over from failing host-pointer imports (`Auto`).
static PREFER: AtomicBool = AtomicBool::new(false);
/// Whether guest memory goes to the GPU as dma-bufs (then every live import is in every
/// submission's buffer list: `exec::import_cap`).
pub fn active() -> bool {
    policy() == Policy::DmaBuf || PREFER.load(Ordering::Relaxed)
}
pub static IMPORTS: AtomicU64 = AtomicU64::new(0);
pub static FAILS: AtomicU64 = AtomicU64::new(0);

const UDMABUF_FLAGS_CLOEXEC: u32 = 1;
/// `_IOW('u', 0x43, struct udmabuf_create_list)` (the header: flags, count).
const UDMABUF_CREATE_LIST: libc::c_ulong = 0x4008_7543;

fn device() -> Result<i32, String> {
    static DEV: OnceLock<Result<OwnedFd, String>> = OnceLock::new();
    DEV.get_or_init(|| {
        let fd = unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            crate::warn!("gpu: /dev/udmabuf unavailable ({e}): guest memory cannot be imported as dma-bufs; load the udmabuf module and give this user read-write access");
            Err(format!("/dev/udmabuf: {e}"))
        } else {
            crate::info!("gpu: guest memory can be imported as dma-bufs through /dev/udmabuf");
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    })
    .as_ref()
    .map(|f| f.as_raw_fd())
    .map_err(Clone::clone)
}

/// The kernel's limit on one udmabuf (module parameter `size_limit_mb`, 64 by default: less than
/// titles' larger ranges), in bytes; None when it cannot be read.
fn size_limit() -> Option<u64> {
    let mb = std::fs::read_to_string("/sys/module/udmabuf/parameters/size_limit_mb").ok()?;
    Some(mb.trim().parse::<u64>().ok()? << 20)
}

/// Why the kernel refused a udmabuf of `size` bytes, when its size limit is the reason; said once
/// as a warning: every use of such a range copies it, many times a frame.
fn over_limit(size: u64) -> String {
    let Some(limit) = size_limit().filter(|&l| size > l) else { return String::new() };
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        crate::warn!(
            "gpu: the kernel allows dma-bufs of {} MiB over guest memory and one of {} MiB was needed: such ranges are copied at every use, which is very slow; raise /sys/module/udmabuf/parameters/size_limit_mb (1024 is plenty; docs/linux.md)",
            limit >> 20,
            size.div_ceil(1 << 20)
        );
    }
    format!(" (over the kernel's udmabuf size_limit_mb, {})", limit >> 20)
}

/// A dma-buf over the section pages behind `ptr..ptr+size`.
fn create(ptr: u64, size: u64) -> Result<OwnedFd, String> {
    let dev = device()?;
    let pieces = crate::platform::os::section_pieces(ptr as usize, size as usize).ok_or_else(|| format!("{ptr:#x}+{size:#x} is not all section memory"))?;
    if pieces.iter().any(|p| p.off % 4096 != 0 || p.len % 4096 != 0) {
        return Err(format!("{ptr:#x}+{size:#x}: section pieces not page aligned"));
    }
    // struct udmabuf_create_list { u32 flags, count; struct { u32 memfd, pad; u64 offset, size; } list[]; }
    let mut words: Vec<u64> = Vec::with_capacity(1 + pieces.len() * 3);
    words.push(UDMABUF_FLAGS_CLOEXEC as u64 | (pieces.len() as u64) << 32);
    for p in &pieces {
        words.push(p.fd.as_raw_fd() as u32 as u64);
        words.push(p.off);
        words.push(p.len);
    }
    let r = unsafe { libc::ioctl(dev, UDMABUF_CREATE_LIST, words.as_mut_ptr()) };
    if r < 0 {
        let e = std::io::Error::last_os_error();
        return Err(format!("udmabuf over {} piece(s) of {ptr:#x}+{size:#x}: {e}{}", pieces.len(), over_limit(size)));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(r) })
}


// --- Shared chunks ---------------------------------------------------------------------------
//
// RADV puts every imported memory object in every submission's buffer list (an imported buffer
// is never local: `radv_amdgpu_winsys_bo_make_resident` adds it to the winsys' global list), and
// the kernel locks, validates and fences each of them at each submission. One dma-buf per import
// window made that thousands of buffers in a busy session (3,961 in the shader-preparation tour,
// the submission thread 97% in the kernel at ~10 fps). The list holds memory objects, not
// buffers, so the windows of one section now share memory: one dma-buf per `chunk_bytes()`
// stretch of a section's file, imported once, each window a VkBuffer bound into it at its
// offset. The windows keep their own buffers, addresses and lifetimes; the chunk's memory is
// freed with its last window (`release_shared`). A window across a chunk boundary, or over more
// than one section piece, is imported alone as before.

/// Chunk size (`DS_DMABUF_CHUNK_MIB`, a power of two of 4-1024 MiB; 0: one dma-buf per window).
/// Every page of a chunk with a window in it is pinned, so larger chunks mean fewer buffers in
/// each submission and more pinned memory. 256 since 2026-12-10: against 64 the list went from
/// 260 to 188 buffers, the kernel's time a submission from 57 to 41 us and the driver's submit
/// thread from 49% to 35% of a core, at the same fps and RSS (RX 9070 XT, 4K uncapped).
/// On machines under 40 GB of RAM (the GTT is half of it by default) 32 since 2026-12-18: a chunk is given back whole, so 256 MiB ones stayed for the one window in
/// use in each: Demon's Souls pinned 9.2 GB for 2.3 GB of windows used in the last ten seconds.
/// With 32 and unused ones aged out (`exec::import_trim_flips`) 3.9 GB in ~120 chunks, the GTT
/// 11.1 -> 5.2 GB, fps within the noise of one run each (Radeon 8060S); one imported again costs at most 2.6 ms.
/// Never over the kernel's limit on one dma-buf (`size_limit`): every chunk would be refused.
pub fn chunk_bytes() -> u64 {
    static C: OnceLock<u64> = OnceLock::new();
    *C.get_or_init(|| {
        let mib = std::env::var("DS_DMABUF_CHUNK_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or_else(|| if crate::sections::ahead::meminfo("MemTotal:") < crate::sections::ahead::SMALL_IMPORTS { 32 } else { 256 });
        if mib == 0 || !mib.is_power_of_two() || !(4..=1024).contains(&mib) {
            if mib != 0 {
                crate::warn!("gpu: DS_DMABUF_CHUNK_MIB={mib} is not a power of two of 4-1024: one dma-buf per import window");
            }
            0
        } else {
            chunk_within(mib << 20, size_limit())
        }
    })
}

/// The largest power of two of at most `want` (itself one) within `limit`; 0 under 4 MiB.
fn chunk_within(want: u64, limit: Option<u64>) -> u64 {
    let Some(limit) = limit.filter(|&l| l < want) else { return want };
    if limit < 4 << 20 { 0 } else { 1 << limit.ilog2() }
}

struct Chunk {
    mem: vk::DeviceMemory,
    ty: u32,
    refs: u64,
    len: u64,
}

/// (section file's device, inode, chunk index)
type ChunkKey = (u64, u64, u64);

#[derive(Default)]
struct Chunks {
    by_key: std::collections::HashMap<ChunkKey, Chunk>,
    by_mem: std::collections::HashMap<u64, ChunkKey>,
    /// Chunks kept without a window, and since when: the longest unused first.
    idle: std::collections::VecDeque<(ChunkKey, std::time::Instant)>,
}

/// How long a chunk stays after its last window went, and how many bytes of such chunks at most. A title that remaps its memory drops a chunk's last
/// window and imports the same pages again soon after: a Galactic Racer session made 351 chunks of 243
/// stretches, a quarter to a half of them within 22 s of the last time, 7 ms each on the thread that
/// draws and up to 40 in a row; kept, 0 or 1 a race were made again instead of 17 (2026-12-22). A kept chunk's pages stay the section's own: `give_back`
/// passes every listed chunk over, and what memory pressure wants back it takes first (`unused_chunks`).
const KEEP_FOR: std::time::Duration = std::time::Duration::from_secs(30);
const KEEP_BYTES: u64 = 1 << 30;
fn keep_bytes() -> u64 {
    if MEMORY_SHORT.iter().any(|s| s.load(Ordering::Acquire)) { 0 } else { KEEP_BYTES }
}

/// Memory is short, each said and taken back by its own pass: the heap near its budget
/// (`exec::evict_cold_imports`), released memory wanted back (`exec::give_back_guest`). Meanwhile no
/// chunk is kept: what those passes drop leaves the heap at once.
#[derive(Clone, Copy)]
pub enum Short {
    Heap,
    WantedBack,
}
static MEMORY_SHORT: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
pub fn set_memory_short(which: Short, short: bool) {
    MEMORY_SHORT[which as usize].store(short, Ordering::Release);
}

impl Chunks {
    /// One window more in chunk `key`, which is listed.
    fn hold(&mut self, key: ChunkKey) {
        let ch = self.by_key.get_mut(&key).expect("a listed chunk");
        ch.refs += 1;
        if ch.refs == 1 {
            if let Some(i) = self.idle.iter().position(|e| e.0 == key) {
                self.idle.remove(i);
                CHUNK_STATS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// One window less in the chunk of memory `raw`: see `release_shared`.
    fn release(&mut self, raw: u64, keep: u64, now: std::time::Instant) -> Option<Vec<u64>> {
        let key = *self.by_mem.get(&raw)?;
        let ch = self.by_key.get_mut(&key).expect("chunk of a listed memory");
        ch.refs -= 1;
        if ch.refs > 0 {
            return Some(Vec::new());
        }
        if ch.len > keep {
            self.unlist(key);
            return None;
        }
        self.idle.push_back((key, now));
        Some(self.unused(keep, std::time::Duration::MAX, now).0)
    }

    /// Unlists the kept chunks unused for `age`, and the longest unused until at most `most` bytes stay.
    fn unused(&mut self, most: u64, age: std::time::Duration, now: std::time::Instant) -> (Vec<u64>, u64) {
        let mut left: u64 = self.idle.iter().map(|e| self.by_key[&e.0].len).sum();
        let (mut out, mut bytes) = (Vec::new(), 0);
        while let Some(&(key, since)) = self.idle.front() {
            if left <= most && now.saturating_duration_since(since) < age {
                break;
            }
            self.idle.pop_front();
            let ch = self.unlist(key);
            left -= ch.len;
            bytes += ch.len;
            out.push(vk::Handle::as_raw(ch.mem));
        }
        (out, bytes)
    }

    fn unlist(&mut self, key: ChunkKey) -> Chunk {
        let ch = self.by_key.remove(&key).expect("a listed chunk");
        self.by_mem.remove(&vk::Handle::as_raw(ch.mem));
        CHUNK_STATS[1].fetch_add(1, Ordering::Relaxed);
        ch
    }
}

/// Held shared while an import pins pages and is listed, alone while free ranges are given back.
static PINNING: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

/// Runs `f` with `give_back` shut out: another backend's chunk imports pin section pages in it.
pub fn with_pinning(f: &mut dyn FnMut()) {
    let _pinning = PINNING.read();
    f();
}

/// Dma-bufs outside the chunks: memory -> the section ranges it pins (device, inode, from, to).
static ALONE: parking_lot::Mutex<std::collections::BTreeMap<u64, Vec<(u64, u64, u64, u64)>>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());
static ALONE_LIVE: AtomicU64 = AtomicU64::new(0);

/// The section ranges the process's backend pins itself (`Backend::pinned_backing`), as `ALONE`
/// lists them.
fn backend_pins() -> Vec<(u64, u64, u64, u64)> {
    use crate::sections::Sec;
    let pins = crate::gpu::backend::active().pinned_backing();
    if pins.is_empty() {
        return Vec::new();
    }
    let id = |sec| {
        let fd = crate::sections::section_fd(sec).expect("the section file of pinned pages");
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: a valid descriptor and out pointer.
        assert_eq!(unsafe { libc::fstat(fd.as_raw_fd(), &mut st) }, 0, "fstat of a section file");
        (st.st_dev as u64, st.st_ino as u64)
    };
    let (direct, anonymous) = (id(Sec::Dmem), id(Sec::Anon));
    pins.into_iter()
        .map(|(b, from, to)| {
            let (d, i) = if b == gpu_backend::Backing::Direct { direct } else { anonymous };
            (d, i, from, to)
        })
        .collect()
}

/// `sections::give_back`, with the pages dma-bufs pin kept, in steps of `STEP`: imports wait only
/// for one step (MB-14). Nothing while host-pointer imports are in use (what those pin is not
/// listed here), or while a page is being pinned: at its next turn.
pub fn give_back(most: u64) -> u64 {
    const STEP: u64 = 16 << 20;
    if HOST_USED.load(Ordering::Acquire) {
        return 0;
    }
    let mut done = 0;
    while done < most {
        let Some(_alone) = PINNING.try_write() else { break };
        // A fallback host import may have completed since the first check.
        if HOST_USED.load(Ordering::Acquire) {
            break;
        }
        let t = std::time::Instant::now();
        let mut held: Vec<(u64, u64, u64, u64)> = ALONE.lock().values().flatten().copied().collect();
        let cb = chunk_bytes();
        if let Some(c) = CHUNKS.lock().as_ref() {
            held.extend(c.by_key.iter().map(|(&(d, i, k), ch)| (d, i, k * cb, k * cb + ch.len)));
        }
        held.extend(backend_pins());
        let n = crate::sections::give_back(STEP.min(most - done), |d, i, a, e| held.iter().filter(|h| h.0 == d && h.1 == i && h.2 < e && a < h.3).map(|h| (h.2, h.3)).collect());
        GIVE_BACK_LONGEST_US.fetch_max(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        if n == 0 {
            break;
        }
        done += n;
    }
    done
}

/// The longest step of `give_back` with imports shut out, us.
pub static GIVE_BACK_LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// A host-pointer import was made.
static HOST_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static CHUNKS: parking_lot::Mutex<Option<Chunks>> = parking_lot::Mutex::new(None);
/// [chunks made, chunks freed, windows bound into chunks, windows imported alone, kept chunks used
/// again]
pub static CHUNK_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [bytes never touched before their chunk was made, which its import made pages of; those of them
/// in the window the chunk was made for]
pub static HOLE_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of `from..to` of a section file that have no pages yet.
fn holes(fd: i32, from: u64, to: u64) -> u64 {
    let (mut at, mut n) = (from, 0);
    while at < to {
        let data = match unsafe { libc::lseek(fd, at as libc::off_t, libc::SEEK_DATA) } {
            d if d < 0 => to,
            d => (d as u64).min(to),
        };
        n += data - at;
        if data >= to {
            break;
        }
        at = match unsafe { libc::lseek(fd, data as libc::off_t, libc::SEEK_HOLE) } {
            h if h < 0 => to,
            h => h as u64,
        };
    }
    n
}

/// The grain of `Asked`: a section file's parts, bytes.
const PART: u64 = 64 << 10;

/// `DS_IMPORT_PARTS=1` (diagnosis): the parts of each section file that some window asked for since
/// the start, a bit each, and the file to read them by (device and inode name it).
#[derive(Default)]
struct Asked {
    files: std::collections::HashMap<(u64, u64), (OwnedFd, Vec<u64>)>,
}
static ASKED: parking_lot::Mutex<Option<Asked>> = parking_lot::Mutex::new(None);

fn parts_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IMPORT_PARTS").is_ok_and(|v| v == "1"))
}

/// Marks the parts `from..to` touches.
fn mark_parts(bits: &mut Vec<u64>, from: u64, to: u64) {
    if from >= to {
        return;
    }
    let (a, e) = (from / PART, to.div_ceil(PART));
    if bits.len() < e.div_ceil(64) as usize {
        bits.resize(e.div_ceil(64) as usize, 0);
    }
    for p in a..e {
        bits[(p / 64) as usize] |= 1 << (p % 64);
    }
}

/// Notes a window's bytes `from..to` of the section file `fd` (`Asked`); the first starts the
/// thread that counts every 20 s.
fn note_asked(file: (u64, u64), fd: i32, from: u64, to: u64) {
    let mut g = ASKED.lock();
    if g.is_none() {
        let _ = crate::thread::spawn_host("import-parts", 1 << 20, Box::new(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(20));
            say_parts();
        }));
    }
    let files = &mut g.get_or_insert_with(Asked::default).files;
    if !files.contains_key(&file) {
        // SAFETY: a valid descriptor, of which this makes one of its own.
        let own = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if own < 0 {
            return;
        }
        files.insert(file, (unsafe { OwnedFd::from_raw_fd(own) }, Vec::new()));
    }
    mark_parts(&mut files.get_mut(&file).expect("listed").1, from, to);
}

/// What a section file's pages hold, bytes: [filled, of those in whole parts of zeros, of those in
/// parts no window asked for, of those in a live chunk]. The last is the most that chunks made of
/// the asked parts alone would save. Then [filled, zeros] in parts wholly under images only the GPU
/// writes (`under`, bits as `asked`). Reads filled parts only and fills nothing.
/// (One pass over the filled ranges: asked for each part anew, the kernel looked for the next hole
/// through all the filled memory behind it, and no count of a game's ended.)
fn count_parts(fd: i32, asked: &[u64], under: &[u64], in_chunk: impl Fn(u64) -> bool) -> [u64; 6] {
    let mut n = [0u64; 6];
    let has = |bits: &[u64], p: u64| bits.get((p / 64) as usize).is_some_and(|w| w & (1 << (p % 64)) != 0);
    // (part, its filled bytes, whether they are zeros)
    let mut part = (0u64, 0u64, true);
    let mut close = |(p, bytes, zero): (u64, u64, bool)| {
        n[0] += bytes;
        if has(under, p) {
            n[4] += bytes;
            n[5] += if zero { bytes } else { 0 };
        }
        if zero {
            n[1] += bytes;
            if !has(asked, p) {
                n[2] += bytes;
                if in_chunk(p * PART) {
                    n[3] += bytes;
                }
            }
        }
    };
    let mut buf = vec![0u8; PART as usize];
    let mut at = 0u64;
    loop {
        // SAFETY: a valid descriptor; reads stay within the buffer.
        let data = unsafe { libc::lseek(fd, at as libc::off_t, libc::SEEK_DATA) };
        if data < 0 {
            break;
        }
        let end = match unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) } {
            h if h <= data => break,
            h => h as u64,
        };
        at = data as u64;
        while at < end {
            let p = at / PART;
            let want = ((p + 1) * PART).min(end) - at;
            let got = unsafe { libc::pread(fd, buf.as_mut_ptr().cast(), want as usize, at as libc::off_t) };
            if got != want as isize {
                close(part);
                return n;
            }
            if p != part.0 {
                close(part);
                part = (p, 0, true);
            }
            part.1 += want;
            part.2 &= buf[..want as usize].iter().all(|&b| b == 0);
            at += want;
        }
    }
    close(part);
    n
}

/// The parts of each section file that lie wholly under GPU-written images' guest bytes.
fn parts_under_images() -> std::collections::HashMap<(u64, u64), Vec<u64>> {
    let mut out: std::collections::HashMap<(u64, u64), Vec<u64>> = Default::default();
    for (a, e) in crate::gpu::images::with(|im| im.written_spans()) {
        for p in crate::platform::os::section_pieces(a as usize, (e - a) as usize).unwrap_or_default() {
            // SAFETY: a zeroed stat, filled by the call on a valid descriptor.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(p.fd.as_raw_fd(), &mut st) } == 0 {
                let (from, to) = (p.off.next_multiple_of(PART), (p.off + p.len) / PART * PART);
                mark_parts(out.entry((st.st_dev as u64, st.st_ino as u64)).or_default(), from, to);
            }
        }
    }
    out
}

fn say_parts() {
    let t = std::time::Instant::now();
    let images = parts_under_images();
    let files: Vec<((u64, u64), Option<OwnedFd>, Vec<u64>)> = ASKED.lock().as_ref().map_or(Vec::new(), |a| a.files.iter().map(|(&k, (fd, bits))| (k, fd.try_clone().ok(), bits.clone())).collect());
    for ((dev, ino), fd, asked) in files {
        let Some(fd) = fd else { continue };
        let cb = chunk_bytes().max(1);
        let live: std::collections::HashSet<u64> = CHUNKS.lock().as_ref().map_or(Default::default(), |c| c.by_key.keys().filter(|k| (k.0, k.1) == (dev, ino)).map(|k| k.2).collect());
        let n = count_parts(fd.as_raw_fd(), &asked, images.get(&(dev, ino)).map_or(&[], |v| &v[..]), |off| live.contains(&(off / cb))).map(|b| b >> 20);
        let ever = asked.iter().map(|w| w.count_ones() as u64).sum::<u64>() * PART >> 20;
        crate::info!("gpu: import parts of section inode {ino}: {} MiB filled, {} of them zeros in whole parts of {} KiB, {} of those in parts no window asked for, {} of those in the {} live chunks; asked for so far {ever} MiB; under GPU-written images {} MiB filled, {} of them zeros; counted in {} ms", n[0], n[1], PART >> 10, n[2], n[3], live.len(), n[4], n[5], t.elapsed().as_millis());
    }
}

#[test]
fn only_zero_parts_nobody_asked_for_count_as_waste() {
    use std::os::unix::fs::FileExt;
    // SAFETY: a new descriptor, owned here.
    let f = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(libc::memfd_create(c"parts".as_ptr(), 0)) });
    f.set_len(64 * PART).unwrap();
    // Parts 1..5 zeros, 5 data, 9 one page of zeros in it; the others never touched.
    f.write_all_at(&vec![0; 4 * PART as usize], PART).unwrap();
    f.write_all_at(&[7], 5 * PART + 100).unwrap();
    f.write_all_at(&[0; 4096], 9 * PART + 4096).unwrap();
    let mut asked = Vec::new();
    // (Part 2 by its last byte, part 3 whole.)
    mark_parts(&mut asked, 3 * PART - 1, 4 * PART);
    mark_parts(&mut asked, 0, 0);
    assert_eq!(asked, [0b1100]);
    let page = PART - holes(f.as_raw_fd(), 5 * PART, 6 * PART);
    let before = holes(f.as_raw_fd(), 0, 64 * PART);
    // (Parts 4 and 5 under an image: one of zeros, one of data.)
    let n = count_parts(f.as_raw_fd(), &asked, &[0b11_0000], |off| off < 4 * PART);
    assert_eq!(n, [4 * PART + page + 4096, 4 * PART + 4096, 2 * PART + 4096, PART, PART + page, PART]);
    assert_eq!(holes(f.as_raw_fd(), 0, 64 * PART), before, "nothing filled by counting");
    // A part filled in two pieces, one of them not zeros, is not one of zeros.
    f.write_all_at(&[0; 4096], 20 * PART).unwrap();
    f.write_all_at(&[1], 20 * PART + 8 * 4096).unwrap();
    let two = count_parts(f.as_raw_fd(), &asked, &[], |_| true);
    assert_eq!((two[0], two[1]), (n[0] + 2 * 4096, n[1]));
    // Much memory filled in one piece: one look for its end, not one a part.
    let f = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(libc::memfd_create(c"parts".as_ptr(), 0)) });
    let block = vec![0u8; 1 << 20];
    for k in 0..256 {
        f.write_all_at(&block, k << 20).unwrap();
    }
    let t = std::time::Instant::now();
    assert_eq!(count_parts(f.as_raw_fd(), &[], &[], |_| false), [256 << 20, 256 << 20, 256 << 20, 0, 0, 0]);
    assert!(t.elapsed().as_secs() < 5, "{} ms", t.elapsed().as_millis());
}

/// The live chunks, the windows bound into them and their bytes (diagnostics).
pub fn chunk_census() -> (usize, u64, u64) {
    let g = CHUNKS.lock();
    g.as_ref().map_or((0, 0, 0), |c| (c.by_key.len(), c.by_key.values().map(|k| k.refs).sum(), c.by_key.values().map(|k| k.len).sum()))
}

/// `FreeTracked::free_tracked` of `mem`: None when the caller frees it (not a chunk, or the last
/// window of one that is not kept: its entry is gone now); else `mem` stays (other windows use it, or
/// it is kept for the next one) and the caller frees the returned ones, unlisted now, instead.
pub fn release_shared(mem: vk::DeviceMemory) -> Option<Vec<vk::DeviceMemory>> {
    let raw = vk::Handle::as_raw(mem);
    if ALONE_LIVE.load(Ordering::Acquire) != 0 {
        let mut g = ALONE.lock();
        if g.remove(&raw).is_some() {
            ALONE_LIVE.store(g.len() as u64, Ordering::Release);
        }
    }
    let out = CHUNKS.lock().as_mut()?.release(raw, keep_bytes(), std::time::Instant::now())?;
    Some(out.into_iter().map(vk::Handle::from_raw).collect())
}

/// Kept chunks no window uses, unlisted for the caller to free (`free_memory`) and their bytes: all
/// of them (`all`: memory is wanted), else those unused for `KEEP_FOR`.
pub fn unused_chunks(all: bool) -> (Vec<vk::DeviceMemory>, u64) {
    let mut g = CHUNKS.lock();
    let Some(c) = g.as_mut() else { return (Vec::new(), 0) };
    let (out, bytes) = c.unused(if all { 0 } else { u64::MAX }, if all { std::time::Duration::ZERO } else { KEEP_FOR }, std::time::Instant::now());
    (out.into_iter().map(vk::Handle::from_raw).collect(), bytes)
}

/// The shared chunk `mem` is, as (an identity, its bytes); None when `mem` is not one. Its
/// memory is freed only with its last window (`release_shared`).
pub fn shared_chunk(mem: vk::DeviceMemory) -> Option<(u64, u64)> {
    let raw = vk::Handle::as_raw(mem);
    let g = CHUNKS.lock();
    let c = g.as_ref()?;
    let key = c.by_mem.get(&raw)?;
    Some((raw, c.by_key.get(key)?.len))
}

fn udmabuf_list(items: &[(i32, u64, u64)]) -> Result<OwnedFd, String> {
    let dev = device()?;
    let mut words: Vec<u64> = Vec::with_capacity(1 + items.len() * 3);
    words.push(UDMABUF_FLAGS_CLOEXEC as u64 | (items.len() as u64) << 32);
    for &(fd, off, len) in items {
        words.push(fd as u32 as u64);
        words.push(off);
        words.push(len);
    }
    let r = unsafe { libc::ioctl(dev, UDMABUF_CREATE_LIST, words.as_mut_ptr()) };
    if r < 0 {
        let e = std::io::Error::last_os_error();
        return Err(format!("udmabuf over {} piece(s): {e}{}", items.len(), over_limit(items.iter().map(|i| i.2).sum())));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(r) })
}

/// `ptr..ptr+size` as a buffer bound into its section chunk's shared memory; None when it
/// cannot be (not one section piece, across a chunk boundary, alignment or memory type).
fn import_chunked(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<Option<(vk::Buffer, vk::DeviceMemory, u64)>, String> {
    let cb = chunk_bytes();
    if cb == 0 {
        return Ok(None);
    }
    let Some(pieces) = crate::platform::os::section_pieces(ptr as usize, size as usize) else { return Ok(None) };
    let [p] = &pieces[..] else { return Ok(None) };
    let k = p.off / cb;
    let chunk_off = k * cb;
    if p.off + p.len > chunk_off + cb {
        return Ok(None);
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(p.fd.as_raw_fd(), &mut st) } != 0 {
        return Ok(None);
    }
    let file_len = (st.st_size as u64) & !4095;
    let chunk_len = cb.min(file_len.saturating_sub(chunk_off));
    if chunk_len == 0 || p.off + p.len > chunk_off + chunk_len {
        return Ok(None);
    }
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    unsafe {
        let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let bi = c.shared(vk::BufferCreateInfo::default().size(size).usage(usage)).push_next(&mut ebi);
        let buf = c.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
        let req = c.device.get_buffer_memory_requirements(buf);
        let offset = p.off - chunk_off;
        if req.alignment > 1 && offset % req.alignment != 0 || req.size > chunk_len - offset {
            c.device.destroy_buffer(buf, None);
            return Ok(None);
        }
        let key: ChunkKey = (st.st_dev as u64, st.st_ino as u64, k);
        let asked = std::time::Instant::now();
        let mut g = CHUNKS.lock();
        let locked = std::time::Instant::now();
        let chunks = g.get_or_insert_with(Chunks::default);
        let made = match chunk_make(c, chunks, key, p.fd.as_raw_fd(), chunk_off, chunk_len, req.memory_type_bits, ((p.off, p.off + p.len), asked, locked)) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_buffer(buf, None);
                return Err(e);
            }
        };
        if !made {
            c.device.destroy_buffer(buf, None);
            return Ok(None);
        }
        let ch = chunks.by_key.get_mut(&key).expect("chunk");
        if req.memory_type_bits & (1 << ch.ty) == 0 {
            c.device.destroy_buffer(buf, None);
            return Ok(None);
        }
        if let Err(e) = c.device.bind_buffer_memory(buf, ch.mem, offset) {
            c.device.destroy_buffer(buf, None);
            return Err(format!("bind a window into its dma-buf chunk: {e}"));
        }
        let mem = ch.mem;
        chunks.hold(key);
        drop(g);
        CHUNK_STATS[2].fetch_add(1, Ordering::Relaxed);
        let va = if c.device_addresses { c.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
        Ok(Some((buf, mem, va)))
    }
}

/// Makes the chunk `key` (`chunk_len` bytes of the section file `fd` from `chunk_off`) unless it is
/// listed: false when no memory type of `bits` takes the dma-buf. Its refs are the caller's.
fn chunk_make(c: &Ctx, chunks: &mut Chunks, key: ChunkKey, fd: i32, chunk_off: u64, chunk_len: u64, bits: u32, (window, asked, locked): ((u64, u64), std::time::Instant, std::time::Instant)) -> Result<bool, String> {
    if parts_on() {
        note_asked((key.0, key.1), fd, window.0.max(chunk_off), window.1.min(chunk_off + chunk_len));
    }
    if chunks.by_key.contains_key(&key) {
        return Ok(true);
    }
    HOLE_STATS[0].fetch_add(holes(fd, chunk_off, chunk_off + chunk_len), Ordering::Relaxed);
    HOLE_STATS[1].fetch_add(holes(fd, window.0.max(chunk_off), window.1.min(chunk_off + chunk_len)), Ordering::Relaxed);
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let ext = c.ext_fd.as_ref().ok_or("VK_EXT_external_memory_dma_buf not enabled")?;
    let fd = udmabuf_list(&[(fd, chunk_off, chunk_len)])?;
    let pinned = std::time::Instant::now();
    unsafe {
        let mut props = vk::MemoryFdPropertiesKHR::default();
        let r = (ext.fp().get_memory_fd_properties_khr)(c.device.handle(), ht, fd.as_raw_fd(), &mut props);
        if r != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryFdPropertiesKHR: {r}"));
        }
        let bits = bits & props.memory_type_bits;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = c
            .memory_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|| c.memory_type(bits, hv))
            .or_else(|| c.memory_type(bits, vk::MemoryPropertyFlags::empty()));
        let Some(ty) = ty else { return Ok(false) };
        let raw = fd.into_raw_fd();
        let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(ht).fd(raw);
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(chunk_len).memory_type_index(ty).push_next(&mut imp);
        let ai = if c.device_addresses { ai.push_next(&mut fl) } else { ai };
        let mem = match c.device.allocate_memory(&ai, None) {
            Ok(m) => m,
            Err(e) => {
                libc::close(raw);
                return Err(format!("vkAllocateMemory(dma-buf chunk {chunk_len:#x}): {e}"));
            }
        };
        track_mem(mem, Some("guest memory imports"), std::panic::Location::caller(), chunk_len, c.is_local(ty));
        chunks.by_mem.insert(vk::Handle::as_raw(mem), key);
        chunks.by_key.insert(key, Chunk { mem, ty, refs: 0, len: chunk_len });
    }
    let made = CHUNK_STATS[0].fetch_add(1, Ordering::Relaxed);
    let ms = |a: std::time::Instant, b: std::time::Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
    crate::info!("gpu: dma-buf chunk {} made ({} MiB of section inode {} at {chunk_off:#x}); {} live; ms: lock {:.1}, pages {:.1}, import {:.1}", made + 1, chunk_len >> 20, key.1, chunks.by_key.len(),
        ms(asked, locked), ms(locked, pinned), ms(pinned, std::time::Instant::now()));
    Ok(true)
}

#[test]
fn a_chunk_without_windows_is_kept_for_the_next_one() {
    use std::time::Duration;
    const M: u64 = 1 << 20;
    let t0 = std::time::Instant::now();
    let at = |s| t0 + Duration::from_secs(s);
    let mut c = Chunks::default();
    let list = |c: &mut Chunks, k: u64| {
        let key = (1, 1, k);
        c.by_mem.insert(k + 1, key);
        c.by_key.insert(key, Chunk { mem: vk::Handle::from_raw(k + 1), ty: 0, refs: 0, len: 32 * M });
        c.hold(key);
    };
    for k in 0..4 {
        list(&mut c, k);
    }
    c.hold((1, 1, 0));
    assert_eq!(c.release(99, 64 * M, t0), None, "not a chunk: the caller's to free");
    assert_eq!(c.release(1, 64 * M, t0), Some(vec![]), "another window uses it");
    assert!(c.idle.is_empty());
    assert_eq!(c.release(1, 64 * M, at(1)), Some(vec![]), "its last window: kept");
    assert_eq!(c.release(2, 64 * M, at(2)), Some(vec![]));
    assert!(c.by_key.contains_key(&(1, 1, 0)), "kept chunks stay listed: `give_back` passes them over");
    // A window again: no longer to be freed, however old or many the kept ones are.
    c.hold((1, 1, 0));
    assert_eq!(c.release(3, 64 * M, at(3)), Some(vec![]));
    assert_eq!(c.release(4, 64 * M, at(4)), Some(vec![2]), "over the most kept, the longest unused goes");
    assert_eq!(c.unused(u64::MAX, KEEP_FOR, at(32)), (vec![], 0));
    assert_eq!(c.unused(u64::MAX, KEEP_FOR, at(33)), (vec![3], 32 * M), "unused for as long as they are kept");
    assert_eq!(c.unused(0, Duration::ZERO, at(33)), (vec![4], 32 * M), "memory wanted: all");
    assert_eq!(c.by_key.len(), 1);
    assert_eq!(c.by_mem.len(), 1);
    assert_eq!(c.release(1, 0, at(34)), None, "nothing kept: the caller frees it");
    assert!(c.by_key.is_empty() && c.by_mem.is_empty() && c.idle.is_empty());
    // While memory is short nothing is kept.
    set_memory_short(Short::WantedBack, true);
    set_memory_short(Short::Heap, false);
    assert_eq!(keep_bytes(), 0, "one pass does not take back what the other said");
    set_memory_short(Short::WantedBack, false);
    assert_eq!(keep_bytes(), KEEP_BYTES);
}

// --- Sparse windows ---------------------------------------------------------------------------
//
// A window over several section pieces (a title mapping its pool's 64 KiB pages from scattered
// offsets), or one piece across a chunk boundary, was a dma-buf of its own: its pages pinned and
// counted in the GTT a second time, over the chunks that hold them already. GTA 6's title held
// 238 such windows (~8.6 GB) over 8 GB of chunks: the GTT over its budget at 17.9 of 15.8 GB,
// "Not enough memory for command submission" and the device lost at 47 s (2026-12-18). Such a
// window is now a sparse buffer whose pages are bound into the chunks (`import_sparse`): no page
// pinned twice. The buffer's memory is one of its chunks; the others' references are kept here
// by buffer and given back when it is freed (`release_sparse`).

/// Sparse windows' chunk references besides the one their memory names: buffer -> memories.
static SPARSE_EXTRA: parking_lot::Mutex<Option<std::collections::HashMap<u64, Vec<vk::DeviceMemory>>>> = parking_lot::Mutex::new(None);
/// [sparse windows made, their binds, refused (alignment, memory type, binding), live]
pub static SPARSE_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `DS_DMABUF_SPARSE=0` turns sparse windows off (each such window a dma-buf of its own again).
fn sparse_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DMABUF_SPARSE").ok().as_deref() != Some("0"))
}

/// The chunk memories besides its own that `buffer` (a sparse window) holds; the caller frees each
/// (`FreeTracked::free_tracked`) after destroying the buffer. Empty for any other buffer.
pub fn release_sparse(buffer: vk::Buffer) -> Vec<vk::DeviceMemory> {
    let mut g = SPARSE_EXTRA.lock();
    let Some(m) = g.as_mut() else { return Vec::new() };
    match m.remove(&vk::Handle::as_raw(buffer)) {
        Some(v) => {
            SPARSE_STATS[3].fetch_sub(1, Ordering::Relaxed);
            v
        }
        None => Vec::new(),
    }
}

/// The chunk memories besides its own that `buffer` (a sparse window) holds, kept
/// (`release_sparse` takes them).
pub fn sparse_chunks(buffer: vk::Buffer) -> Vec<vk::DeviceMemory> {
    SPARSE_EXTRA.lock().as_ref().and_then(|m| m.get(&vk::Handle::as_raw(buffer)).cloned()).unwrap_or_default()
}

/// `ptr..ptr+size` as a sparse buffer bound page by page into its pieces' chunks; None when it
/// cannot be (one piece within a chunk: `import_chunked`; pieces not on the sparse page size; no
/// sparse buffers; a memory type).
fn import_sparse(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<Option<(vk::Buffer, vk::DeviceMemory, u64)>, String> {
    let cb = chunk_bytes();
    if cb == 0 || !c.sparse_buffers || !sparse_on() {
        return Ok(None);
    }
    let Some(pieces) = crate::platform::os::section_pieces(ptr as usize, size as usize) else { return Ok(None) };
    if let [p] = &pieces[..] {
        if p.off / cb == (p.off + p.len - 1) / cb {
            return Ok(None);
        }
    }
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let refuse = || {
        SPARSE_STATS[2].fetch_add(1, Ordering::Relaxed);
        Ok(None)
    };
    unsafe {
        let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let bi = c.shared(vk::BufferCreateInfo::default().size(size).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING)).push_next(&mut ebi);
        let buf = c.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer(sparse window): {e}"))?;
        let req = c.device.get_buffer_memory_requirements(buf);
        let al = req.alignment.max(1);
        if size % al != 0 || req.size != size || pieces.iter().any(|p| p.off % al != 0 || p.len % al != 0) {
            c.device.destroy_buffer(buf, None);
            return refuse();
        }
        // The binds, each within one chunk, and the chunks they use (one reference each).
        let mut binds: Vec<vk::SparseMemoryBind> = Vec::new();
        let mut used: Vec<vk::DeviceMemory> = Vec::new();
        let give_back = |used: &[vk::DeviceMemory]| {
            use super::super::FreeTracked;
            for &m in used {
                c.device.free_tracked(m, None);
            }
        };
        let asked = std::time::Instant::now();
        let mut g = CHUNKS.lock();
        let locked = std::time::Instant::now();
        let chunks = g.get_or_insert_with(Chunks::default);
        let mut at = 0u64;
        for p in &pieces {
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(p.fd.as_raw_fd(), &mut st) != 0 {
                drop(g);
                give_back(&used);
                c.device.destroy_buffer(buf, None);
                return refuse();
            }
            let file_len = (st.st_size as u64) & !4095;
            let (mut off, end) = (p.off, p.off + p.len);
            while off < end {
                let k = off / cb;
                let chunk_off = k * cb;
                let chunk_len = cb.min(file_len.saturating_sub(chunk_off));
                let n = (chunk_off + chunk_len).min(end).saturating_sub(off);
                let key: ChunkKey = (st.st_dev as u64, st.st_ino as u64, k);
                let made = if n == 0 { Ok(false) } else { chunk_make(c, chunks, key, p.fd.as_raw_fd(), chunk_off, chunk_len, req.memory_type_bits, ((p.off, p.off + p.len), asked, locked)) };
                let ch = match made {
                    Ok(true) => chunks.by_key.get_mut(&key).expect("chunk"),
                    other => {
                        drop(g);
                        give_back(&used);
                        c.device.destroy_buffer(buf, None);
                        return match other {
                            Err(e) => Err(e),
                            _ => refuse(),
                        };
                    }
                };
                if req.memory_type_bits & (1 << ch.ty) == 0 {
                    drop(g);
                    give_back(&used);
                    c.device.destroy_buffer(buf, None);
                    return refuse();
                }
                match binds.last_mut() {
                    Some(l) if l.memory == ch.mem && l.memory_offset + l.size == off - chunk_off && l.resource_offset + l.size == at => l.size += n,
                    _ => binds.push(vk::SparseMemoryBind { resource_offset: at, size: n, memory: ch.mem, memory_offset: off - chunk_off, flags: vk::SparseMemoryBindFlags::empty() }),
                }
                let mem = ch.mem;
                if !used.contains(&mem) {
                    chunks.hold(key);
                    used.push(mem);
                }
                at += n;
                off += n;
            }
        }
        drop(g);
        let driver_binds = crate::platform::graphics::sparse_buffer_binds(&binds);
        let bufs = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&driver_binds)];
        let info = vk::BindSparseInfo::default().buffer_binds(&bufs);
        let bound = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("vkCreateFence: {e}")).and_then(|fence| {
            let r = {
                let q = c.queue.lock();
                c.device.queue_bind_sparse(*q, &[info], fence)
            };
            let r = r.map_err(|e| format!("vkQueueBindSparse(sparse window): {e}")).and_then(|_| c.device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| format!("sparse window's bind fence: {e}")));
            c.device.destroy_fence(fence, None);
            r
        });
        if let Err(e) = bound {
            c.device.destroy_buffer(buf, None);
            give_back(&used);
            return Err(e);
        }
        SPARSE_STATS[0].fetch_add(1, Ordering::Relaxed);
        SPARSE_STATS[1].fetch_add(binds.len() as u64, Ordering::Relaxed);
        SPARSE_STATS[3].fetch_add(1, Ordering::Relaxed);
        let mem = used[0];
        SPARSE_EXTRA.lock().get_or_insert_with(Default::default).insert(vk::Handle::as_raw(buf), used[1..].to_vec());
        let va = if c.device_addresses { c.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
        Ok(Some((buf, mem, va)))
    }
}

/// Imports `ptr..ptr+size` as a dma-buf buffer (`usage` complete): bound into its section
/// chunk where it can be (`import_chunked`), else a dma-buf of its own.
fn import_dmabuf(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
    // (Pages are pinned and listed as one step for `give_back`.)
    let _pinning = PINNING.read();
    match import_chunked(c, ptr, size, usage) {
        Ok(Some(r)) => return Ok(r),
        Ok(None) => {}
        Err(e) => {
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("gpu: dma-buf chunk import of {ptr:#x}+{size:#x} failed ({e}); a dma-buf of its own instead");
            }
        }
    }
    match import_sparse(c, ptr, size, usage) {
        Ok(Some(r)) => return Ok(r),
        Ok(None) => {}
        Err(e) => {
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("gpu: sparse window over dma-buf chunks of {ptr:#x}+{size:#x} failed ({e}); a dma-buf of its own instead");
            }
        }
    }
    CHUNK_STATS[3].fetch_add(1, Ordering::Relaxed);
    let ext = c.ext_fd.as_ref().ok_or("VK_EXT_external_memory_dma_buf not enabled")?;
    let fd = create(ptr, size)?;
    let mut held = Vec::new();
    for p in crate::platform::os::section_pieces(ptr as usize, size as usize).unwrap_or_default() {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(p.fd.as_raw_fd(), &mut st) } == 0 {
            held.push((st.st_dev as u64, st.st_ino as u64, p.off, p.off + p.len));
        }
    }
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    unsafe {
        let mut props = vk::MemoryFdPropertiesKHR::default();
        let r = (ext.fp().get_memory_fd_properties_khr)(c.device.handle(), ht, fd.as_raw_fd(), &mut props);
        if r != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryFdPropertiesKHR: {r}"));
        }
        let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let bi = c.shared(vk::BufferCreateInfo::default().size(size).usage(usage)).push_next(&mut ebi);
        let buf = c.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
        let req = c.device.get_buffer_memory_requirements(buf);
        let bits = req.memory_type_bits & props.memory_type_bits;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = c
            .memory_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|| c.memory_type(bits, hv))
            .or_else(|| c.memory_type(bits, vk::MemoryPropertyFlags::empty()));
        let Some(ty) = ty else {
            c.device.destroy_buffer(buf, None);
            return Err(format!("no memory type for an imported dma-buf (bits {bits:#x}, buffer {:#x}, fd {:#x})", req.memory_type_bits, props.memory_type_bits));
        };
        if req.size > size {
            c.device.destroy_buffer(buf, None);
            return Err(format!("buffer needs {:#x} bytes, the dma-buf has {size:#x}", req.size));
        }
        // The driver takes the descriptor over only when the allocation succeeds.
        let raw = fd.into_raw_fd();
        let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(ht).fd(raw);
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp);
        let ai = if c.device_addresses { ai.push_next(&mut fl) } else { ai };
        let mem = match c.device.allocate_memory(&ai, None) {
            Ok(m) => m,
            Err(e) => {
                libc::close(raw);
                c.device.destroy_buffer(buf, None);
                return Err(format!("vkAllocateMemory(dma-buf import {size:#x}): {e}"));
            }
        };
        track_mem(mem, Some("guest memory imports"), std::panic::Location::caller(), size, c.is_local(ty));
        {
            let mut g = ALONE.lock();
            g.insert(vk::Handle::as_raw(mem), held);
            ALONE_LIVE.store(g.len() as u64, Ordering::Release);
        }
        if let Err(e) = c.device.bind_buffer_memory(buf, mem, 0) {
            c.device.destroy_buffer(buf, None);
            c.device.free_tracked(mem, None);
            return Err(format!("bind imported dma-buf: {e}"));
        }
        let va = if c.device_addresses { c.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
        Ok((buf, mem, va))
    }
}

type Imported = Result<(vk::Buffer, vk::DeviceMemory, u64), String>;

/// `Ctx::import_host` with the dma-buf route (`host` is the host-pointer import).
pub fn import(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags, host: impl Fn(vk::BufferUsageFlags) -> Imported) -> Imported {
    let host = |usage| {
        let _pinning = PINNING.read();
        let r = host(usage);
        if r.is_ok() {
            HOST_USED.store(true, Ordering::Release);
        }
        r
    };
    let first_dmabuf = match policy() {
        Policy::Host => return host(usage),
        Policy::DmaBuf => true,
        Policy::Auto => PREFER.load(Ordering::Relaxed),
    };
    if first_dmabuf {
        match import_dmabuf(c, ptr, size, usage) {
            Ok(r) => {
                IMPORTS.fetch_add(1, Ordering::Relaxed);
                return Ok(r);
            }
            Err(de) => {
                FAILS.fetch_add(1, Ordering::Relaxed);
                return host(usage).map_err(|he| format!("{he}; as a dma-buf: {de}"));
            }
        }
    }
    let he = match host(usage) {
        Ok(r) => return Ok(r),
        Err(e) => e,
    };
    match import_dmabuf(c, ptr, size, usage) {
        Ok(r) => {
            IMPORTS.fetch_add(1, Ordering::Relaxed);
            if !PREFER.swap(true, Ordering::Relaxed) {
                crate::info!("gpu: host-pointer import of {ptr:#x}+{size:#x} failed ({he}) where a dma-buf import worked: guest memory is imported as dma-bufs from now on");
            }
            Ok(r)
        }
        Err(de) => {
            FAILS.fetch_add(1, Ordering::Relaxed);
            Err(format!("{he}; as a dma-buf: {de}"))
        }
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::chunk_within;

    #[test]
    fn chunks_stay_within_the_kernels_limit() {
        const M: u64 = 1 << 20;
        assert_eq!(chunk_within(256 * M, Some(64 * M)), 64 * M);
        assert_eq!(chunk_within(256 * M, Some(100 * M)), 64 * M);
        assert_eq!(chunk_within(256 * M, Some(1024 * M)), 256 * M);
        assert_eq!(chunk_within(256 * M, None), 256 * M);
        assert_eq!(chunk_within(256 * M, Some(2 * M)), 0);
        assert_eq!(chunk_within(256 * M, Some(0)), 0);
    }
}
