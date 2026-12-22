//! Opt-in evidence that survives a context reset signalling all timeline points.
//! The CP records the packet and shader addresses before a dispatch. A matching
//! bottom-of-pipe write records retirement. Adding releases can change timing.
use super::{Device, Entry, GpuBuf, Item, MAX_QUEUES};
use crate::pm4::Ib;
use std::fmt::Write;
use std::sync::{Arc, Mutex, Weak, atomic::{AtomicU64, Ordering}};

const SLOTS: u64 = 512;
const STRIDE: u64 = 48;
static ACTIVE: Mutex<Weak<GpuBuf>> = Mutex::new(Weak::new());

pub(super) struct Progress {
    buf: Arc<GpuBuf>,
    next: [AtomicU64; MAX_QUEUES],
}

fn offset(lane: usize, id: u64) -> u64 {
    (lane as u64 * SLOTS + id % SLOTS) * STRIDE
}

impl Progress {
    pub(super) fn open(dev: &Arc<Device>) -> Result<Self, String> {
        let bytes = MAX_QUEUES as u64 * SLOTS * STRIDE;
        let buf = Arc::new(GpuBuf::with(dev, bytes, false, false, true)?);
        buf.write(0, &vec![0; bytes as usize]);
        // One standalone backend per process. Do not extend its lifetime.
        *ACTIVE.lock().unwrap() = Arc::downgrade(&buf);
        Ok(Self { buf, next: Default::default() })
    }

    pub(super) fn mark(&self, out: &mut Vec<Entry>, mark: usize, lane: usize, packet: u64, guest: u64, gfx12: bool) {
        let Some((index, host)) = out.iter().enumerate().skip(mark).find_map(|(i, e)| match &e.item {
            Item::Dispatch(d) | Item::DispatchIndirect { d, .. } => Some((i, d.code_va)),
            _ => None,
        }) else { return };
        let id = self.next[lane].fetch_add(1, Ordering::Relaxed) + 1;
        let va = self.buf.va + offset(lane, id);
        let (before, after) = markers(va, id, packet, guest, host, gfx12);
        out.insert(index, before);
        out.insert(index + 2, after);
    }
}

fn markers(va: u64, id: u64, packet: u64, guest: u64, host: u64, gfx12: bool) -> (Entry, Entry) {
    let mut before = Ib::new(gfx12);
    let mut after = Ib::new(gfx12);
    // Tag both ends to detect a partial overwrite of an older record on reset.
    let data = [id, packet, guest, host, id].map(|v| [v as u32, (v >> 32) as u32]);
    before.write_data(va, data.as_flattened());
    after.release(va + 40, Some(id), true, false);
    let raw = |ib: Ib| Entry { item_seq: 0, item: Item::Raw(ib.w) };
    (raw(before), raw(after))
}

pub(crate) fn snapshot() -> Option<String> {
    let buf = ACTIVE.lock().unwrap().upgrade()?;
    let mut text = String::from("Dispatch markers in translation order per lane. Missing EOP is a candidate, not proof of a stuck shader.\n");
    for lane in 0..MAX_QUEUES {
        describe(&mut text, lane, |off| buf.read_u64(off));
    }
    Some(text)
}

fn describe(text: &mut String, lane: usize, read: impl Fn(u64) -> u64) {
    let mut rows = Vec::new();
    for slot in 0..SLOTS {
        let base = offset(lane, slot);
        let id = read(base + 32);
        if id == 0 || id % SLOTS != slot { continue }
        let row = (id, read(base + 8), read(base + 16), read(base + 24), read(base + 40));
        if read(base) == id { rows.push(row); }
    }
    rows.sort_unstable();
    for (id, packet, guest, host, done) in rows {
        let state = if done == id { "EOP" } else { "ENTERED without EOP" };
        let _ = writeln!(text, "queue {lane} dispatch {id} packet {packet:#x} guest {guest:#x} host {host:#x} {state}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_markers_keep_full_addresses_and_reject_stale_retirement() {
        let mut mem = vec![0; (SLOTS * STRIDE * 2 / 8) as usize];
        let addr = 0xffff_8001_0290_3e00;
        let id = (1 << 32) + SLOTS;
        for n in [id - 1, id] {
            let off = offset(1, n);
            let (before, after) = markers(addr + off, n, 0x123456789, 0x987654321, addr, false);
            let (Item::Raw(b), Item::Raw(a)) = (before.item, after.item) else { panic!() };
            let pair = |w: &[u32]| w[0] as u64 | (w[1] as u64) << 32;
            assert_eq!(pair(&b[2..]), addr + off);
            assert_eq!(pair(&a[3..]), addr + off + 40);
            assert_eq!(pair(&a[5..]), n);
            let i = off as usize / 8;
            for (j, w) in b[4..].chunks_exact(2).enumerate() { mem[i + j] = pair(w); }
            mem[i + 5] = if n == id { n - SLOTS } else { n };
        }
        // A torn slot has a new leading tag but the previous trailing tag.
        let torn = offset(1, 1) as usize / 8;
        mem[torn] = SLOTS + 1;
        mem[torn + 4] = 1;
        let mut text = String::new();
        for lane in 0..2 { describe(&mut text, lane, |off| mem[off as usize / 8]); }
        assert_eq!(text.lines().count(), 2);
        assert!(text.lines().next().unwrap().ends_with(" EOP"));
        assert!(text.ends_with(&format!("queue 1 dispatch {id} packet 0x123456789 guest 0x987654321 host {addr:#x} ENTERED without EOP\n")));
    }

    #[test]
    #[ignore = "native AMD GPU under gpu.lock"]
    fn compute_progress_gpu_markers() {
        use crate::queue::{Engine, Queue};
        use crate::sync::QueueId;
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let progress = Progress::open(&dev).unwrap();
        let gfx12 = dev.info.gfx.unwrap().is_gfx12();
        for (lane, engine) in [Engine::Gfx, Engine::Compute { ring: 0 }].into_iter().enumerate() {
            let mut q = Queue::new(&dev, QueueId(lane as u8), engine).unwrap();
            let mut ib = Ib::new(gfx12);
            // Omit the second release deliberately, without stalling the queue.
            for id in [1, 2] {
                let va = progress.buf.va + offset(lane, id);
                let (before, after) = markers(va, id, 0x123456789, 0x987654321, 0xffff800102903e00, gfx12);
                let (Item::Raw(b), Item::Raw(a)) = (before.item, after.item) else { panic!() };
                ib.w.extend(b);
                if id == 1 { ib.w.extend(a); }
            }
            let t = q.submit(&mut ib, &[], 0).unwrap();
            assert!(q.wait(t.seq, std::time::Duration::from_secs(2)).unwrap());
            let text = snapshot().unwrap();
            for (id, state) in [(1, "EOP"), (2, "ENTERED without EOP")] {
                assert!(text.contains(&format!("queue {lane} dispatch {id} packet 0x123456789 guest 0x987654321 host 0xffff800102903e00 {state}")), "{text}");
            }
        }
    }
}
