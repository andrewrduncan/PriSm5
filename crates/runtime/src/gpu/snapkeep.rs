//! Kept snapshots (`DS_SNAP_KEEP=1`, Metal only, off by default).
//!
//! A buffer snapshot (`Exec::snapshot_as`) copies a guest range as memory holds it when the
//! command processor reaches the work that reads it. In Demon's Souls gameplay about 80% of the
//! ~33 MiB copied a frame repeated the last snapshot of the same range byte for byte
//! (`DS_SNAP_CENSUS`, 2026-12-21): material constants and index data the title leaves alone,
//! copied again by every batch. Here a copy outlives its batch: the next snapshot of the range
//! compares guest memory with it and binds it again when they are equal, writing nothing.
//!
//! - A kept copy is never written after it is made: a range whose bytes changed gets a new copy,
//!   which replaces the old one for later lookups.
//! - Batches hold the copies they bind (`Slot::kept`) until they complete, as they hold shared
//!   copy chunks; the space of a copy no batch and no lookup holds goes back to the arena.
//! - The comparison is exact (no hashes, no write watching), so a hit binds what a fresh
//!   snapshot would have copied.
//! - Lookups age by frame, in two generations per shard: a range not snapshotted in the frame
//!   before is forgotten (ring memory the title rotates through is snapshotted once at each
//!   address; kept for good, those copies filled the arena within seconds).
//! - When the arena is still full, the snapshot is an ordinary one (`Exec::snapshot_as`).

use super::hal;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Arena chunk size and the most chunks kept (256 MiB in all).
const CHUNK: u64 = 32 << 20;
const MAX_CHUNKS: usize = 8;
/// Size classes: powers of two from 256 bytes (above every binding alignment) to 64 KiB, the
/// largest CPU snapshot (`CPU_SNAP_BYTES`).
const MIN_SHIFT: u32 = 8;
const MAX_SHIFT: u32 = 16;
const CLASSES: usize = (MAX_SHIFT - MIN_SHIFT + 1) as usize;
const SHARDS: usize = 16;

/// Whether snapshots are kept across batches.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(gpu_metal) && std::env::var("DS_SNAP_KEEP").is_ok_and(|v| v == "1"))
}

struct Chunk {
    buf: hal::Buffer,
    mem: hal::Memory,
    ptr: usize,
}

struct Arena {
    chunks: Vec<Chunk>,
    /// Next free byte in the last chunk.
    bump: u64,
    /// Freed blocks by size class: (chunk, offset).
    free: [Vec<(u32, u64)>; CLASSES],
}

static ARENA: Mutex<Arena> = Mutex::new(Arena { chunks: Vec::new(), bump: CHUNK, free: [const { Vec::new() }; CLASSES] });

/// A guest range's bytes as copied once, in the arena.
pub struct Kept {
    pub buf: hal::Buffer,
    pub off: u64,
    ptr: usize,
    chunk: u32,
    class: u8,
}

impl Drop for Kept {
    fn drop(&mut self) {
        ARENA.lock().free[self.class as usize].push((self.chunk, self.off));
    }
}

fn alloc(n: u64) -> Option<Kept> {
    let shift = n.max(1).next_power_of_two().trailing_zeros().max(MIN_SHIFT);
    if shift > MAX_SHIFT {
        return None;
    }
    let class = (shift - MIN_SHIFT) as usize;
    let size = 1u64 << shift;
    let mut a = ARENA.lock();
    let (chunk, off) = match a.free[class].pop() {
        Some(b) => b,
        None => {
            let mut off = a.bump.next_multiple_of(size);
            if off + size > CHUNK {
                if a.chunks.len() >= MAX_CHUNKS {
                    return None;
                }
                let (buf, mem, ptr) = hal::upload_buffer(CHUNK, hal::BufUsage::STORAGE | hal::BufUsage::INDEX | super::replay_hash::src_usage()).ok()?;
                a.chunks.push(Chunk { buf, mem, ptr: ptr as usize });
                STATS[4].fetch_add(1, Ordering::Relaxed);
                off = 0;
            }
            a.bump = off + size;
            ((a.chunks.len() - 1) as u32, off)
        }
    };
    let c = &a.chunks[chunk as usize];
    Some(Kept { buf: c.buf, off, ptr: c.ptr + off as usize, chunk, class: class as u8 })
}

type Lookups = super::fx::Map<(u64, u64), Arc<Kept>>;

/// A shard of the lookups: (aligned base, bytes) -> the range's current copy, for the frame
/// `frame` (`now`) and the frame before (`before`).
#[derive(Default)]
struct Shard {
    frame: u64,
    now: Lookups,
    before: Lookups,
}

impl Shard {
    /// Ages the lookups to `frame`.
    fn at(&mut self, frame: u64) -> &mut Self {
        if self.frame != frame {
            let now = std::mem::take(&mut self.now);
            let old = std::mem::replace(&mut self.before, if frame == self.frame + 1 { now } else { Lookups::default() });
            STATS[3].fetch_add(old.len() as u64, Ordering::Relaxed);
            drop(old);
            self.frame = frame;
        }
        self
    }
}

static MAP: [Mutex<Option<Shard>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];

fn shard(key: (u64, u64)) -> &'static Mutex<Option<Shard>> {
    &MAP[((key.0 >> 6) ^ (key.0 >> 14) ^ key.1) as usize % SHARDS]
}

/// [hits, copies made, bytes not copied, lookups aged out, chunks made, snapshots left ordinary
/// (arena full)].
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The copy of guest [al, al + n) (readable: the caller checked) to bind now: the kept one when
/// memory still holds its bytes, else a new one. None: too large, or no room.
pub fn take(al: u64, n: u64) -> Option<Arc<Kept>> {
    let key = (al, n);
    let frame = super::FRAMES.load(Ordering::Relaxed);
    let kept = {
        let mut g = shard(key).lock();
        let sh = g.get_or_insert_with(Shard::default).at(frame);
        match sh.now.get(&key) {
            Some(k) => Some(k.clone()),
            // (Seen this frame: kept for the next. A copy whose bytes differ is replaced below.)
            None => sh.before.remove(&key).inspect(|k| {
                sh.now.insert(key, k.clone());
            }),
        }
    };
    // SAFETY: the guest range is readable (the caller checked) and the copy's block is the
    // arena's, n bytes, never written after its copy was made.
    let src = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(al as u64) as *const u8, n as usize) };
    if let Some(k) = kept {
        if unsafe { std::slice::from_raw_parts(::platform::guestspace::host(k.ptr as u64) as *const u8, n as usize) } == src {
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[2].fetch_add(n, Ordering::Relaxed);
            return Some(k);
        }
    }
    let Some(k) = alloc(n) else {
        STATS[5].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ::platform::guestspace::host(k.ptr as u64) as *mut u8, n as usize) };
    STATS[1].fetch_add(1, Ordering::Relaxed);
    let k = Arc::new(k);
    let old = shard(key).lock().get_or_insert_with(Shard::default).at(frame).now.insert(key, k.clone());
    drop(old);
    Some(k)
}

/// The status line ("" when off).
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    kept snapshots (`DS_SNAP_KEEP`): {} bound again ({} MiB not copied), {} copies made, {} lookups aged out, {} left ordinary (arena full), {} chunks of {} MiB\n",
        s[0],
        s[2] >> 20,
        s[1],
        s[3],
        s[5],
        s[4],
        CHUNK >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_cover_snapshots() {
        assert_eq!(256u64.next_power_of_two().trailing_zeros().max(MIN_SHIFT), MIN_SHIFT);
        assert_eq!(65536u64.next_power_of_two().trailing_zeros(), MAX_SHIFT);
        assert_eq!(CLASSES, 9);
    }
}
