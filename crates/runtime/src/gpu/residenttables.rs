//! Shared texture-table snapshots. Programs identify a table by its guest range, never by
//! their shader address. The first preparation reads every descriptor; later preparations
//! read only descriptors intersecting written ranges (including descriptors crossing pages).
//! A snapshot is committed only after its descriptor updates have been published. Failed
//! uploads can therefore be retried without waiting for another guest write.
//!
//! This is the update planner; it does not enable a rendering path or own guest mappings.

use std::collections::{BTreeSet, HashMap};

const WORDS: usize = 8;
const BYTES: u64 = WORDS as u64 * 4;
const MAX_ENTRIES: u32 = 1 << 20;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Table {
    base: u64,
    count: u32,
    stride: u32,
}

impl Table {
    pub fn new(base: u64, count: u32, stride: u32) -> Result<Self, &'static str> {
        if count == 0 || count > MAX_ENTRIES || stride < BYTES as u32 || base % 4 != 0 || stride % 4 != 0 {
            return Err("invalid texture-table range");
        }
        base.checked_add((count as u64 - 1) * stride as u64).and_then(|a| a.checked_add(BYTES)).ok_or("texture-table range overflow")?;
        Ok(Self { base, count, stride })
    }

    pub fn base(self) -> u64 { self.base }

    pub fn count(self) -> u32 { self.count }

    pub fn stride(self) -> u32 { self.stride }

    pub fn end(self) -> u64 {
        self.base + (self.count as u64 - 1) * self.stride as u64 + BYTES
    }

    /// Places whose descriptor bytes overlap the write. Padding alone names no place.
    fn intersect(self, base: u64, len: u64, out: &mut BTreeSet<u32>) {
        if len == 0 || base >= self.end() || base.saturating_add(len) <= self.base {
            return;
        }
        let lo = base.saturating_sub(self.base);
        let hi = base.saturating_add(len).min(self.end()) - self.base;
        let first = lo.saturating_sub(BYTES - 1).div_ceil(self.stride as u64);
        let end = hi.div_ceil(self.stride as u64).min(self.count as u64);
        out.extend((first..end).map(|i| i as u32));
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub place: u32,
    pub words: [u32; WORDS],
}

#[derive(Default)]
struct Snapshot {
    words: Vec<[u32; WORDS]>,
    /// Places read since the last successful publication. They stay pending on an error.
    pending: BTreeSet<u32>,
}

#[derive(Default)]
pub struct Tables {
    tables: HashMap<Table, Snapshot>,
}

impl Tables {
    /// Accumulate writes before reading. This also remembers them if preparation fails.
    /// `None` means changes cannot be tracked: correctness requires a full comparison.
    pub fn written(&mut self, table: Table, ranges: Option<&[(u64, u64)]>) {
        let s = self.tables.entry(table).or_default();
        if s.words.is_empty() || ranges.is_none() {
            s.pending.extend(0..table.count);
        } else if let Some(ranges) = ranges {
            for &(a, n) in ranges {
                table.intersect(a, n, &mut s.pending);
            }
        }
    }

    /// Read pending descriptors. No snapshot changes until `publish` succeeds. The caller
    /// must serialize this with writes/publication for the same table.
    pub fn changes(&self, table: Table, mut read: impl FnMut(u64) -> Result<[u32; WORDS], String>) -> Result<Vec<Change>, String> {
        let s = self.tables.get(&table).ok_or("texture table was not registered")?;
        let mut out = Vec::new();
        for &place in &s.pending {
            let words = read(table.base + place as u64 * table.stride as u64)?;
            if s.words.get(place as usize) != Some(&words) {
                out.push(Change { place, words });
            }
        }
        Ok(out)
    }

    /// Publish all changes as one preparation. On failure every pending place remains dirty.
    /// Zero/invalid descriptors are changes too: the sink must remove their old bindings.
    pub fn publish(&mut self, table: Table, read: impl FnMut(u64) -> Result<[u32; WORDS], String>, mut sink: impl FnMut(&[Change]) -> Result<(), String>) -> Result<usize, String> {
        let changes = self.changes(table, read)?;
        sink(&changes)?;
        let s = self.tables.get_mut(&table).unwrap();
        s.words.resize(table.count as usize, [0; WORDS]);
        for c in &changes {
            s.words[c.place as usize] = c.words;
        }
        s.pending.clear();
        Ok(changes.len())
    }
}

/// Guest-memory adapter. Every consumer's write-watch take announces its pages to `track`,
/// so a table does not lose an update when a buffer or texture queried those pages first.
#[derive(Default)]
pub struct GuestTables {
    snapshots: Tables,
    watches: HashMap<Table, u32>,
}

impl Drop for GuestTables {
    fn drop(&mut self) {
        for &id in self.watches.values() {
            super::track::unwatch(id);
        }
    }
}

impl GuestTables {
    pub fn forget(&mut self, table: Table) {
        self.snapshots.tables.remove(&table);
        if let Some(id) = self.watches.remove(&table) { super::track::unwatch(id); }
    }

    /// The caller must order preparation after writers of the table. Tracker GPU-write
    /// notes describe completed writes, so they invalidate the full CPU snapshot below.
    pub fn prepare(&mut self, table: Table, sink: impl FnMut(&[Change]) -> Result<(), String>) -> Result<usize, String> {
        let size = table.end() - table.base;
        let id = match self.watches.get(&table) {
            Some(&id) => id,
            None => {
                let id = super::track::watch(table.base, size).ok_or("texture table could not be watched")?;
                self.watches.insert(table, id);
                id
            }
        };
        let mut pages = Vec::new();
        let watched = super::precache::take_written_for(table.base, size, &mut pages, None, 6).is_some();
        let dirty = super::track::take_dirty(id);
        super::track::rearm(id);
        let mut ranges: Vec<_> = pages.into_iter().map(|a| (a, 4096)).collect();
        let whole = match dirty {
            Some((_, Some(parts))) => { ranges.extend(parts); false }
            Some((_, None)) => true,
            None => false,
        };
        self.snapshots.written(table, if whole || !watched { None } else { Some(&ranges) });
        if super::track::take_gpu_written(id) {
            self.snapshots.written(table, None);
        }
        self.snapshots.publish(table, |at| {
            if !super::cp::guest_readable(at, BYTES) {
                return Err(format!("texture-table descriptor at {at:#x} is unreadable"));
            }
            Ok(std::array::from_fn(|j| unsafe {
                std::ptr::read_volatile(::platform::guestspace::host(at + 4 * j as u64) as *const u32)
            }))
        }, sink)
    }
}

// A resident descriptor may outlive its image-cache entry. Keep its image and views in
// the existing graveyard until every descriptor generation naming them has retired.
static OBSERVING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CHANGED: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
static CHANGE_OVERFLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn observe_sources() { OBSERVING.store(true, std::sync::atomic::Ordering::Release); }
pub fn changed(base: u64, len: u64) {
    if len == 0 || !OBSERVING.load(std::sync::atomic::Ordering::Acquire) { return; }
    let mut q = CHANGED.lock();
    if q.len() < 4096 { q.push((base, len)); }
    else { CHANGE_OVERFLOW.store(true, std::sync::atomic::Ordering::Release); }
}
pub fn take_changes() -> (Vec<(u64, u64)>, bool) {
    (std::mem::take(&mut *CHANGED.lock()), CHANGE_OVERFLOW.swap(false, std::sync::atomic::Ordering::AcqRel))
}

static PINS: parking_lot::Mutex<Option<HashMap<super::hal::Image, usize>>> = parking_lot::Mutex::new(None);
static EVER_PINNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REMOVED: parking_lot::Mutex<Vec<super::hal::Image>> = parking_lot::Mutex::new(Vec::new());

pub struct Pin(super::hal::Image);
impl Pin {
    pub fn new(image: super::hal::Image) -> Self {
        EVER_PINNED.store(true, std::sync::atomic::Ordering::Release);
        *PINS.lock().get_or_insert_with(HashMap::new).entry(image).or_default() += 1;
        Self(image)
    }
}
impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(p) = PINS.lock().as_mut() {
            if let Some(n) = p.get_mut(&self.0) {
                *n -= 1;
                if *n == 0 { p.remove(&self.0); }
            }
        }
    }
}
pub fn held(image: super::hal::Image) -> bool { EVER_PINNED.load(std::sync::atomic::Ordering::Acquire) && PINS.lock().as_ref().is_some_and(|p| p.contains_key(&image)) }
pub fn removed(image: super::hal::Image) { if held(image) { REMOVED.lock().push(image); } }
pub fn take_removed() -> Vec<super::hal::Image> { std::mem::take(&mut *REMOVED.lock()) }

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercises actual guest write watching and publication into GPU-visible memory. It
    /// deliberately lets another consumer reset the page marks before the table prepares.
    #[test]
    #[ignore = "requires a Vulkan GPU; run under the GPU lock"]
    fn guest_table_snapshot_survives_another_consumers_write_take() {
        use super::super::hal;
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::mem::write_watched(), "write watching is required for this test");
        let base = crate::mem::MMAP_BASE + 0x9d00_0000;
        crate::mem::MEM.lock().map(base, 0x3000, crate::mem::VmaKind::Flexible, crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE, 0, 0, "shared table test").unwrap();
        #[cfg(unix)]
        crate::platform::signals::ensure_installed().unwrap();
        let table = Table::new(base + 4096 - 16, 3, 48).unwrap();
        let (buf, mem, ptr) = hal::host_buffer(96, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_SRC).unwrap();
        let mut guest = GuestTables::default();
        let set = |place: u32, value: u32| {
            for j in 0..8 {
                unsafe { std::ptr::write_volatile(::platform::guestspace::host(table.base + place as u64 * 48 + j * 4) as *mut u32, value); }
            }
        };
        let publish = |changes: &[Change]| -> Result<(), String> {
            for c in changes {
                unsafe { std::ptr::copy_nonoverlapping(c.words.as_ptr(), (ptr as *mut u32).add(c.place as usize * 8), 8); }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            Ok(())
        };
        let read = || super::super::images::with(|im| im.read_buffer(buf, 0, 96).unwrap());
        for i in 0..3 { set(i, i + 1); }
        assert_eq!(guest.prepare(table, publish).unwrap(), 3);
        let bytes = read();
        for i in 0..3 { assert_eq!(&bytes[i * 32..i * 32 + 4], &(i as u32 + 1).to_le_bytes()); }
        set(0, 17); // This descriptor crosses a page boundary.
        let mut other = Vec::new();
        super::super::precache::take_written_for(base, 0x3000, &mut other, None, 6).unwrap();
        assert!(!other.is_empty(), "the competing consumer must actually reset write marks");
        assert_eq!(guest.prepare(table, publish).unwrap(), 1);
        let bytes = read();
        assert_eq!(&bytes[..4], &17u32.to_le_bytes());
        assert_eq!(&bytes[32..36], &2u32.to_le_bytes());
        assert_eq!(guest.prepare(table, publish).unwrap(), 0);
        set(1, 23);
        super::super::track::gpu_written(table.base + 48, 32); // completed GPU-write notification
        assert_eq!(guest.prepare(table, publish).unwrap(), 1);
        assert_eq!(&read()[32..36], &23u32.to_le_bytes());
        let id = guest.watches[&table];
        drop(guest);
        assert_eq!(super::super::track::range(id), None);
        hal::free_buffer(buf, mem);
    }

    #[test]
    fn overlapping_writes_cover_cross_page_descriptors_but_not_padding() {
        let t = Table::new(4096 - 16, 4, 48).unwrap();
        let mut p = BTreeSet::new();
        t.intersect(4096, 4096, &mut p);
        assert_eq!(p, BTreeSet::from([0, 1, 2, 3]));
        p.clear();
        t.intersect(t.base + 32, 16, &mut p);
        assert!(p.is_empty());
        t.intersect(t.base + 31, 18, &mut p);
        assert_eq!(p, BTreeSet::from([0, 1]));
    }

    #[test]
    fn first_use_is_whole_and_two_programs_share_the_same_snapshot() {
        let t = Table::new(0x1000, 32768, 48).unwrap();
        let mut tables = Tables::default();
        tables.written(t, Some(&[]));
        let mut reads = 0;
        assert_eq!(tables.publish(t, |_| { reads += 1; Ok([7; 8]) }, |c| { assert_eq!(c.len(), 32768); Ok(()) }).unwrap(), 32768);
        assert_eq!(reads, 32768);
        tables.written(t, Some(&[]));
        tables.publish(t, |_| panic!("unchanged table must not be read for another program"), |c| { assert!(c.is_empty()); Ok(()) }).unwrap();
        assert_eq!(tables.tables.len(), 1);
    }

    #[test]
    fn failed_publication_and_failed_reads_retry_without_a_new_write() {
        let t = Table::new(0x1000, 2, 48).unwrap();
        let mut tables = Tables::default();
        tables.written(t, Some(&[]));
        assert!(tables.publish(t, |_| Ok([1; 8]), |_| Err("upload failed".into())).is_err());
        assert!(tables.publish(t, |_| Err("mapping changed".into()), |_| panic!()).is_err());
        assert_eq!(tables.publish(t, |_| Ok([1; 8]), |_| Ok(())).unwrap(), 2);
        tables.written(t, Some(&[(t.base + 48, 32)]));
        assert_eq!(tables.publish(t, |a| { assert_eq!(a, t.base + 48); Ok([0; 8]) }, |c| { assert_eq!(c, &[Change { place: 1, words: [0; 8] }]); Ok(()) }).unwrap(), 1);
    }

    #[test]
    fn range_validation_and_overlap_match_bytewise_reference() {
        assert!(Table::new(u64::MAX - 15, 1, 32).is_err());
        assert!(Table::new(0, 0, 48).is_err());
        assert!(Table::new(0, 2, 31).is_err());
        for stride in [32, 48, 64] {
            let t = Table::new(128, 5, stride).unwrap();
            for a in 100..500 {
                for n in [0, 1, 16, 32, 64, u64::MAX] {
                    let mut p = BTreeSet::new();
                    t.intersect(a, n, &mut p);
                    let want = (0..5).filter(|&i| { let b = t.base + i as u64 * stride as u64; n != 0 && b < a.saturating_add(n) && a < b + 32 }).collect();
                    assert_eq!(p, want, "a={a} n={n} stride={stride}");
                }
            }
        }
    }
}
