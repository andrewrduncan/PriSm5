//! What the command processor does itself, between the GPU's work: labels and timestamps
//! (RELEASE_MEM), data writes (WRITE_DATA), copies (COPY_DATA, DMA_DATA), GDS, and waits on
//! memory (WAIT_REG_MEM). The same rules as the Vulkan engine's command processor
//! (`runtime/src/gpu/cp.rs`: `release_mem`, `write_data`, `copy_data`, `dma_data`), on the CPU,
//! in queue order, once the GPU work before them is done.
//!
//! Plain Rust over a [`Guest`] (guest memory and the GPU clock), so it is tested on any host.
//! Destinations that are registers are the front end's (it keeps the queue's registers); they
//! are counted here and left alone.

use guest_gpu::ir::{Dma, Memory, Op, Release, Sync as IrSync};
use guest_gpu::worklist::{Work, WorkList};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Guest memory and time, as the command processor sees them.
pub trait Guest: Send + Sync {
    /// `[address, address + bytes)` is mapped and writable.
    fn valid(&self, address: u64, bytes: u64) -> bool;
    /// The GPU clock (timestamps, clock copies), in its own ticks.
    fn gpu_clock(&self) -> u64;
    /// A literal CP write became visible, for wait history.
    #[cfg(target_os = "macos")]
    fn label_written(&self, _address: u64, _value: u64, _words: usize) {}
    #[cfg(target_os = "macos")]
    fn would_hold_label(&self, _queue: gpu_backend::QueueId, _address: u64, _value: u64, _words: usize) -> bool {
        false
    }
    #[cfg(target_os = "macos")]
    fn publish_label(
        &self, _queue: gpu_backend::QueueId, _address: u64, _value: u64, _words: usize, _eop: bool,
        publish: crate::queue::Completion,
    ) {
        publish();
    }
}

/// Global data share: 64 KiB the queues and shaders share.
pub struct Gds(Mutex<Vec<u32>>);

impl Default for Gds {
    fn default() -> Self {
        Self(Mutex::new(vec![0; GDS_BYTES / 4]))
    }
}

pub const GDS_BYTES: usize = 64 << 10;

impl Gds {
    pub fn read(&self, byte: u64) -> u32 {
        self.0.lock().unwrap().get((byte / 4) as usize).copied().unwrap_or(0)
    }
    pub fn write(&self, byte: u64, value: u32) {
        if let Some(w) = self.0.lock().unwrap().get_mut((byte / 4) as usize) {
            *w = value;
        }
    }
}

/// What the command processor left undone, by kind (for the status line).
#[derive(Default)]
pub struct Counts {
    pub outside: AtomicU64,
    pub to_register: AtomicU64,
    pub unknown: AtomicU64,
}

impl Counts {
    pub fn line(&self) -> String {
        format!(
            "cp: {} writes outside guest memory, {} to registers (front end's), {} unknown selections",
            self.outside.load(Ordering::Relaxed),
            self.to_register.load(Ordering::Relaxed),
            self.unknown.load(Ordering::Relaxed)
        )
    }
}

/// The command processor of one queue.
pub struct Cp<'a, G: Guest + ?Sized> {
    pub guest: &'a G,
    pub gds: &'a Gds,
    pub counts: &'a Counts,
}

unsafe fn wr32(a: u64, v: u32) {
    unsafe { (a as *mut u32).write_volatile(v) }
}
unsafe fn rd32(a: u64) -> u32 {
    unsafe { (a as *const u32).read_volatile() }
}

impl<G: Guest + ?Sized> Cp<'_, G> {
    fn write(&self, a: u64, words: &[u32]) {
        if !self.guest.valid(a, 4 * words.len() as u64) {
            self.counts.outside.fetch_add(1, Ordering::Relaxed);
            return;
        }
        for (i, &w) in words.iter().enumerate() {
            unsafe { wr32(a + 4 * i as u64, w) };
        }
        #[cfg(target_os = "macos")]
        if let [low] | [low, _] = words {
            let value = u64::from(*low) | (u64::from(words.get(1).copied().unwrap_or(0)) << 32);
            self.guest.label_written(a, value, words.len());
        }
    }

    fn read(&self, a: u64, wide: bool) -> Option<u64> {
        if !self.guest.valid(a, if wide { 8 } else { 4 }) {
            return None;
        }
        let lo = unsafe { rd32(a) } as u64;
        Some(if wide { lo | (unsafe { rd32(a + 4) } as u64) << 32 } else { lo })
    }

    /// One work node that is the command processor's: done now. Others (draws, dispatches,
    /// state) are the GPU's or the front end's, and pass.
    pub fn run(&self, list: &WorkList, work: &Work) {
        match work.node.op {
            Op::Release(r) => self.release(&r),
            Op::Memory(Memory::Write { destination, fixed_address, address, .. }) => self.write_data(destination, fixed_address, address, list.body(work)),
            Op::Memory(Memory::Copy { source, destination, wide, from, to }) => self.copy_data(source, destination, wide, from, to),
            Op::Memory(Memory::Dma(d)) => self.dma(d),
            Op::Sync(IrSync::Event { counters: Some(_), .. }) => {} // (Occlusion counts: with draws.)
            _ => {}
        }
    }

    /// RELEASE_MEM. DATA_SEL: 0 none, 1 32-bit value, 2 64-bit value, 3 GPU clock, 4 CP clock
    /// (here the GPU clock too), 5 GDS words to memory.
    pub fn release(&self, r: &Release) {
        let (a, data) = (r.address, r.data);
        match r.data_kind() {
            0 => {}
            1 => self.write(a, &[data as u32]),
            2 => self.write(a, &[data as u32, (data >> 32) as u32]),
            3 | 4 => {
                let t = self.guest.gpu_clock();
                self.write(a, &[t as u32, (t >> 32) as u32]);
            }
            5 => {
                let (index, n) = (data & 0xffff, ((data >> 16) & 0xffff).max(1));
                let words: Vec<u32> = (0..n).map(|i| self.gds.read(4 * (index + i))).collect();
                self.write(a, &words);
            }
            _ => _ = self.counts.unknown.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// WRITE_DATA. DST_SEL 0 register (front end's), 1/2/5 memory, 3 GDS (a byte offset).
    pub fn write_data(&self, destination: u32, fixed: bool, a: u64, words: &[u32]) {
        match destination {
            1 | 2 | 5 if words.is_empty() => {}
            // Without address increment only the last value stays.
            1 | 2 | 5 if fixed => self.write(a, &words[words.len() - 1..]),
            1 | 2 | 5 => self.write(a, words),
            3 => {
                for (i, &w) in words.iter().enumerate() {
                    self.gds.write(if fixed { a } else { a + 4 * i as u64 }, w);
                }
            }
            0 => _ = self.counts.to_register.fetch_add(1, Ordering::Relaxed),
            _ => _ = self.counts.unknown.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// COPY_DATA. SRC_SEL 0 register, 1/2 memory, 3 GDS, 4 performance counter (the GPU clock:
    /// a value that moves), 5 immediate, 9 GPU clock. DST_SEL 0 register, 1/2/5 memory, 3 GDS.
    pub fn copy_data(&self, source: u32, destination: u32, wide: bool, from: u64, to: u64) {
        let value = match source {
            1 | 2 => match self.read(from, wide) {
                Some(v) => v,
                None => { self.counts.outside.fetch_add(1, Ordering::Relaxed); return },
            },
            3 => self.gds.read(from) as u64 | if wide { (self.gds.read(from + 4) as u64) << 32 } else { 0 },
            4 | 9 => self.guest.gpu_clock(),
            5 => from,
            0 => { self.counts.to_register.fetch_add(1, Ordering::Relaxed); return },
            _ => { self.counts.unknown.fetch_add(1, Ordering::Relaxed); return },
        };
        let words = [value as u32, (value >> 32) as u32];
        let words = if wide { &words[..] } else { &words[..1] };
        match destination {
            1 | 2 | 5 => self.write(to, words),
            3 => {
                for (i, &w) in words.iter().enumerate() {
                    self.gds.write(to + 4 * i as u64, w);
                }
            }
            0 => _ = self.counts.to_register.fetch_add(1, Ordering::Relaxed),
            _ => _ = self.counts.unknown.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// DMA_DATA. SRC_SEL 0/3 memory, 1 GDS, 2 data (the source address word is the value);
    /// DST_SEL 0/3 memory, 1 GDS. Register-addressed ends are the front end's.
    pub fn dma(&self, d: Dma) {
        let bytes = d.bytes();
        if bytes == 0 {
            return;
        }
        if d.from_register() || d.to_register() {
            { self.counts.to_register.fetch_add(1, Ordering::Relaxed); return };
        }
        let n = (bytes / 4).max(1);
        let source = |i: u64| -> Option<u32> {
            let at = if d.from_fixed() { 0 } else { 4 * i };
            match d.source() {
                2 => Some(d.from as u32),
                1 => Some(self.gds.read(d.from + at)),
                _ => self.guest.valid(d.from + at, 4).then(|| unsafe { rd32(d.from + at) }),
            }
        };
        let to_gds = d.destination() == 1;
        if !to_gds && !self.guest.valid(d.to, if d.to_fixed() { 4 } else { 4 * n }) {
            { self.counts.outside.fetch_add(1, Ordering::Relaxed); return };
        }
        for i in 0..n {
            let Some(w) = source(i) else { self.counts.outside.fetch_add(1, Ordering::Relaxed); return };
            let at = d.to + if d.to_fixed() { 0 } else { 4 * i };
            if to_gds { self.gds.write(at, w) } else { unsafe { wr32(at, w) } }
        }
    }

    pub(crate) fn wait_until_met(&self, wait: &guest_gpu::ir::Wait, stop: &AtomicBool) {
        poll_wait(self.guest, wait, stop);
    }

    /// A WAIT_REG_MEM on memory: the value now meets it. (Register waits pass: none of the
    /// registers the titles wait on is one the GPU changes under the command processor.)
    pub fn wait_met(&self, w: &guest_gpu::ir::Wait) -> bool {
        memory_wait_met(self.guest, w)
    }
}

pub(crate) fn memory_wait_met<G: Guest + ?Sized>(guest: &G, wait: &guest_gpu::ir::Wait) -> bool {
    let at = wait.at;
    if !at.compares_memory() || !guest.valid(at.address, if at.wide { 8 } else { 4 }) {
        return true;
    }
    let value = unsafe {
        u64::from(rd32(at.address)) | if at.wide { u64::from(rd32(at.address + 4)) << 32 } else { 0 }
    };
    wait.test.satisfied(value)
}

pub(crate) fn poll_wait<G: Guest + ?Sized>(guest: &G, wait: &guest_gpu::ir::Wait, stop: &AtomicBool) {
    let mut spins = 0;
    while !memory_wait_met(guest, wait) && !stop.load(Ordering::Relaxed) {
        if spins < 64 {
            spins += 1;
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem(std::ops::Range<u64>);
    impl Guest for Mem {
        fn valid(&self, a: u64, n: u64) -> bool {
            a >= self.0.start && a + n <= self.0.end
        }
        fn gpu_clock(&self) -> u64 {
            0x1234_5678_9abc_def0
        }
    }

    fn with<R>(f: impl FnOnce(&Cp<Mem>, &mut [u32], u64) -> R) -> R {
        let mut buf = vec![0u32; 64];
        let base = buf.as_mut_ptr() as u64;
        let (mem, gds, counts) = (Mem(base..base + 256), Gds::default(), Counts::default());
        f(&Cp { guest: &mem, gds: &gds, counts: &counts }, &mut buf, base)
    }

    fn release(kind: u32, address: u64, data: u64) -> Release {
        Release { event: 0x28, select: kind << 29, address, data, context: 0 }
    }

    #[test]
    fn labels_and_timestamps() {
        with(|cp, buf, base| {
            cp.release(&release(1, base, 0xffff_0000_0000_0007));
            cp.release(&release(2, base + 8, 0x1_0000_0002));
            cp.release(&release(3, base + 16, 0));
            assert_eq!(buf[..6], [7, 0, 2, 1, 0x9abc_def0, 0x1234_5678]);
        });
    }

    #[test]
    fn writes_copies_and_fills() {
        with(|cp, buf, base| {
            cp.write_data(5, false, base, &[1, 2, 3]);
            cp.write_data(5, true, base + 16, &[4, 5, 6]);
            cp.copy_data(1, 5, true, base, base + 32);
            cp.copy_data(5, 5, false, 0x99, base + 44);
            cp.dma(Dma { control: 2 << 29, command: 16, from: 0xabcd, to: base + 64 });
            assert_eq!(buf[..6], [1, 2, 3, 0, 6, 0]);
            assert_eq!(buf[8..12], [1, 2, 0, 0x99]);
            assert_eq!(buf[16..21], [0xabcd; 4].iter().copied().chain([0]).collect::<Vec<_>>()[..]);
        });
    }

    #[test]
    fn outside_writes_are_counted_not_done() {
        with(|cp, _, base| {
            cp.write_data(5, false, base + 1024, &[1]);
            cp.copy_data(1, 5, false, base + 4096, base);
            assert_eq!(cp.counts.outside.load(Ordering::Relaxed), 2);
        });
    }

    #[test]
    fn gds_round_trip() {
        with(|cp, buf, base| {
            cp.write_data(3, false, 8, &[10, 11]);
            cp.release(&release(5, base, 2 | 2 << 16));
            assert_eq!(buf[..2], [10, 11]);
        });
    }
}
