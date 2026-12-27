//! Video-memory buffers an executor keeps for work of its own, one reload or clear after the
//! other: each as large as the largest asked for so far, in powers of two.
//!
//! With the video memory limit on, a buffer asked for while the card is full comes from system
//! memory (`vk::Ctx::system_buffer`). One made once and kept stayed there: a scene change that
//! filled the card for a second made two of 128 MiB, and every reload of that queue went over the
//! bus from then on (5.4 ms a frame against 0.6). So one in system memory is made again in video
//! memory once that has room, looked at every `LOOK_MS` at most. The buffer replaced, for its size
//! or its place, is freed when no batch can name it any more (`exec::quiet_ticket`); until
//! 2026-12-27 outgrown ones stayed as long as the program.
//!
//! `DS_WORK_BUFFERS=0`: as before, for comparisons.

use super::hal;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How long a buffer in system memory waits between two looks for room, ms.
const LOOK_MS: u64 = 3000;

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(gpu_vulkan) && std::env::var("DS_WORK_BUFFERS").map_or(true, |v| v != "0"))
}

/// `DS_WORK_BUFFERS_SYSTEM=1` (tests): what is made for a request, at first or grown, comes from
/// system memory, as on a full card; only a move asks for video memory.
fn made_in_system() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WORK_BUFFERS_SYSTEM").is_ok_and(|v| v == "1"))
}

/// A buffer made: itself, its memory, whether that is system memory.
type Made<B, M> = (B, M, bool);

/// Where the buffers come from and go to (the device; a test's own).
trait Source<B, M> {
    /// `moving`: for one in system memory.
    fn make(&mut self, bytes: u64, moving: bool) -> Option<Made<B, M>>;
    /// Whether video memory has room for `bytes` more that nobody else is short of.
    fn room(&self, bytes: u64) -> bool;
    /// Batches may still name it. Returns whether it will be freed.
    fn retire(&mut self, buf: B, mem: M, bytes: u64) -> bool;
    /// No batch named it.
    fn free(&mut self, buf: B, mem: M);
}

struct Held<B, M> {
    buf: B,
    mem: M,
    bytes: u64,
    system: bool,
    /// When it is looked at next, in system memory.
    look: u64,
}

/// One such buffer.
struct Slot<B, M>(Option<Held<B, M>>);

impl<B: Copy, M> Slot<B, M> {
    /// The buffer for `need` bytes at `ms`.
    fn get(&mut self, need: u64, ms: u64, s: &mut impl Source<B, M>) -> Option<B> {
        let fits = self.0.as_ref().is_some_and(|h| h.bytes >= need);
        if let Some(h) = self.0.as_mut().filter(|_| fits) {
            if !h.system || ms < h.look {
                return Some(h.buf);
            }
            h.look = ms + LOOK_MS;
            if !s.room(h.bytes) {
                STATS[PUT_OFF].fetch_add(1, Relaxed);
                return Some(h.buf);
            }
        }
        let bytes = self.0.as_ref().map_or(0, |h| h.bytes).max(need.next_power_of_two());
        let made = s.make(bytes, fits);
        match made {
            Some((buf, mem, true)) if fits => {
                // (Refused video memory after all: the one there is as good.)
                s.free(buf, mem);
                STATS[PUT_OFF].fetch_add(1, Relaxed);
                self.0.as_ref().map(|h| h.buf)
            }
            Some((buf, mem, system)) => {
                STATS[if fits { MOVED } else { GROWN }].fetch_add(1, Relaxed);
                HELD[system as usize].fetch_add(bytes, Relaxed);
                if let Some(old) = self.0.replace(Held { buf, mem, bytes, system, look: ms + LOOK_MS }) {
                    if s.retire(old.buf, old.mem, old.bytes) {
                        HELD[old.system as usize].fetch_sub(old.bytes, Relaxed);
                    }
                }
                Some(buf)
            }
            None if fits => self.0.as_ref().map(|h| h.buf),
            None => None,
        }
    }
}

/// Bytes held now, by place: [video memory, system memory].
static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const GROWN: usize = 0;
const MOVED: usize = 1;
const PUT_OFF: usize = 2;
const FREED: usize = 3;
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The buffers replaced, until no batch can name them.
static GRAVE: Mutex<Vec<(hal::Buffer, hal::Memory, u64, super::exec::QuietTicket)>> = Mutex::new(Vec::new());

struct Device(hal::BufUsage);

impl Source<hal::Buffer, hal::Memory> for Device {
    fn make(&mut self, bytes: u64, moving: bool) -> Option<Made<hal::Buffer, hal::Memory>> {
        let (buf, mem) = if made_in_system() && !moving { hal::device_buffer_in_system(bytes, self.0) } else { hal::device_buffer(bytes, self.0) }.ok()?;
        let system = hal::buffer_in_system(&mem);
        Some((buf, mem, system))
    }

    fn room(&self, bytes: u64) -> bool {
        super::images::room_unasked(bytes)
    }

    fn retire(&mut self, buf: hal::Buffer, mem: hal::Memory, bytes: u64) -> bool {
        // (Compared with 0: kept, as before.)
        if on() {
            GRAVE.lock().push((buf, mem, bytes, super::exec::quiet_ticket()));
        }
        on()
    }

    fn free(&mut self, buf: hal::Buffer, mem: hal::Memory) {
        hal::free_buffer(buf, mem);
    }
}

/// A work buffer of an executor's.
pub(super) struct WorkBuffer(Slot<hal::Buffer, hal::Memory>);

impl Default for WorkBuffer {
    fn default() -> Self {
        Self(Slot(None))
    }
}

impl WorkBuffer {
    /// The buffer, of `need` bytes at least, for commands recorded now. It is `usage` every time.
    pub(super) fn get(&mut self, need: u64, usage: hal::BufUsage) -> Option<hal::Buffer> {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        // (Off: never looked at again.)
        let ms = if on() { T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 } else { 0 };
        self.0.get(need, ms, &mut Device(usage))
    }
}

/// Frees the replaced buffers no batch can name any more (the reaper's pass).
pub(super) fn reap() {
    let ready: Vec<_> = {
        let mut g = GRAVE.lock();
        if g.is_empty() {
            return;
        }
        g.extract_done(|t| super::exec::quiet_done(t))
    };
    for (buf, mem, ..) in ready {
        hal::free_buffer(buf, mem);
        STATS[FREED].fetch_add(1, Relaxed);
    }
}

trait ExtractDone<T, K> {
    /// Takes out the entries whose ticket is `done`.
    fn extract_done(&mut self, done: impl Fn(&mut K) -> bool) -> Vec<T>;
}

impl<B, M, K> ExtractDone<(B, M, u64, K), K> for Vec<(B, M, u64, K)> {
    fn extract_done(&mut self, done: impl Fn(&mut K) -> bool) -> Vec<(B, M, u64, K)> {
        let (mut out, mut i) = (Vec::new(), 0);
        while i < self.len() {
            if done(&mut self[i].3) {
                out.push(self.swap_remove(i));
            } else {
                i += 1;
            }
        }
        out
    }
}

/// The status line ("" while none was made).
pub(super) fn status() -> String {
    let s = |i: usize| STATS[i].load(Relaxed);
    if s(GROWN) == 0 {
        return String::new();
    }
    let g = GRAVE.lock();
    format!(
        "    work buffers of reloads and clears (`DS_WORK_BUFFERS` {}): {} MiB in video memory, {} MiB in system memory; made or grown {}, moved to video memory {}, put off for want of room {}, replaced ones freed {}, waiting {} ({} MiB)\n",
        on() as u8,
        HELD[0].load(Relaxed) >> 20,
        HELD[1].load(Relaxed) >> 20,
        s(GROWN),
        s(MOVED),
        s(PUT_OFF),
        s(FREED),
        g.len(),
        g.iter().map(|b| b.2).sum::<u64>() >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buffers are numbers; `full`: the card has no room, and what is made lands in system memory.
    #[derive(Default)]
    struct Card {
        full: bool,
        /// It says there is room and refuses then.
        lies: bool,
        made: Vec<u64>,
        retired: Vec<(u32, u64)>,
        freed: Vec<u32>,
    }

    impl Source<u32, ()> for Card {
        fn make(&mut self, bytes: u64, _: bool) -> Option<Made<u32, ()>> {
            self.made.push(bytes);
            Some((self.made.len() as u32, (), self.full || self.lies))
        }
        fn room(&self, _: u64) -> bool {
            !self.full
        }
        fn retire(&mut self, buf: u32, _: (), bytes: u64) -> bool {
            self.retired.push((buf, bytes));
            true
        }
        fn free(&mut self, buf: u32, _: ()) {
            self.freed.push(buf);
        }
    }

    #[test]
    fn a_buffer_made_on_a_full_card_moves_to_video_memory_once_there_is_room() {
        let (mut c, mut s) = (Card { full: true, ..Default::default() }, Slot(None));
        assert_eq!(s.get(100 << 20, 0, &mut c), Some(1));
        // Still full: the same one, and no allocation tried.
        assert_eq!(s.get(1 << 20, LOOK_MS, &mut c), Some(1));
        assert_eq!(c.made, [128 << 20]);
        c.full = false;
        // Not looked at before its time.
        assert_eq!(s.get(1 << 20, LOOK_MS + 1, &mut c), Some(1));
        // Moved in its full size; the old one is retired, not freed: batches may name it.
        assert_eq!(s.get(1 << 20, 2 * LOOK_MS, &mut c), Some(2));
        assert_eq!((&c.made[..], &c.retired[..], c.freed.len()), (&[128 << 20, 128 << 20][..], &[(1, 128 << 20)][..], 0));
        // In video memory: never looked at again.
        assert_eq!(s.get(1 << 20, 100 * LOOK_MS, &mut c), Some(2));
        assert_eq!(c.made.len(), 2);
    }

    #[test]
    fn a_move_refused_after_all_keeps_the_buffer() {
        let (mut c, mut s) = (Card { full: true, ..Default::default() }, Slot(None));
        s.get(4096, 0, &mut c);
        (c.full, c.lies) = (false, true);
        assert_eq!(s.get(4096, LOOK_MS, &mut c), Some(1));
        assert_eq!((&c.freed[..], c.retired.len()), (&[2][..], 0));
    }

    #[test]
    fn an_outgrown_buffer_is_retired_and_a_failed_growth_keeps_it() {
        let (mut c, mut s) = (Card::default(), Slot(None));
        assert_eq!(s.get(60 << 20, 0, &mut c), Some(1));
        assert_eq!(s.get(100 << 20, 0, &mut c), Some(2));
        assert_eq!(c.retired, [(1, 64 << 20)]);
        struct Broken;
        impl Source<u32, ()> for Broken {
            fn make(&mut self, _: u64, _: bool) -> Option<Made<u32, ()>> { None }
            fn room(&self, _: u64) -> bool { true }
            fn retire(&mut self, _: u32, _: (), _: u64) -> bool { panic!("nothing replaced it") }
            fn free(&mut self, _: u32, _: ()) {}
        }
        assert_eq!(s.get(300 << 20, 0, &mut Broken), None);
        assert_eq!(s.get(100 << 20, 0, &mut Broken), Some(2));
    }

    #[test]
    fn only_done_ones_leave_the_grave() {
        let mut g = vec![(1u32, (), 0u64, true), (2, (), 0, false), (3, (), 0, true)];
        let mut out: Vec<u32> = g.extract_done(|t| *t).into_iter().map(|b| b.0).collect();
        out.sort();
        assert_eq!((out, g.len(), g[0].0), (vec![1, 3], 1, 2));
    }
}
