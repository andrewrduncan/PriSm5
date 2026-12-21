//! Guest image reservations for mixed native/Vulkan routing. The reservation
//! is independent of the image cache mutex and never takes that mutex.
use super::{ImageKey, native_overlap};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
pub(super) struct Footprint {
    pub keys: Vec<ImageKey>,
    pub images: Vec<super::hal::Image>,
    pub planes: Vec<(u64, u64)>,
    // A metadata start may be known before its complete extent is available.
    pub metadata: Vec<(u64, Option<u64>)>,
}

impl Footprint {
    fn planes_overlap(&self, ranges: &[(u64, u64)]) -> bool {
        self.planes.iter().any(|&(base, size)| ranges.iter().any(|&(other, len)| len != 0 && native_overlap(base, size, other, len)))
    }

    fn writes_overlap(&self, ranges: &[(u64, u64)]) -> bool {
        self.planes_overlap(ranges) || self.metadata.iter().any(|&(base, span)| {
            ranges.iter().any(|&(other, len)| len != 0 && span.is_none_or(|size| native_overlap(base, size, other, len)))
        })
    }
}

struct Record {
    id: u64,
    footprint: Footprint,
}

struct Recording {
    id: u64,
    // None means the list has an undeclared image or raw-memory access.
    ranges: Option<Vec<(u64, u64)>>,
}

struct Registry {
    next_id: u64,
    records: Vec<Record>,
    recordings: Vec<Recording>,
}

impl Registry {
    const fn new() -> Self { Self { next_id: 1, records: Vec::new(), recordings: Vec::new() } }

    fn insert(&mut self, footprint: Footprint) -> Option<u64> {
        if footprint.keys.is_empty() || footprint.planes.is_empty()
            || footprint.planes.iter().any(|&(base, size)| size == 0 || base.checked_add(size).is_none())
            || self.recordings.iter().any(|r| r.ranges.as_ref().is_none_or(|ranges| footprint.writes_overlap(ranges)))
            || self.records.iter().any(|r| r.footprint.writes_overlap(&footprint.planes)
                || footprint.writes_overlap(&r.footprint.planes)
                || r.footprint.keys.iter().any(|k| footprint.keys.contains(k))
                || r.footprint.images.iter().any(|image| footprint.images.contains(image))
                || r.footprint.metadata.iter().any(|&(base, size)| footprint.metadata.iter().any(|&(other, len)| {
                    size.zip(len).is_none_or(|(size, len)| native_overlap(base, size, other, len))
                }))) {
            return None;
        }
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1)?;
        self.records.push(Record { id, footprint });
        Some(id)
    }

    fn begin_recording(&mut self, ranges: Option<&[(u64, u64)]>) -> Option<u64> {
        if ranges.is_some_and(|ranges| ranges.iter().any(|&(base, len)| len == 0 || base.checked_add(len).is_none())) {
            return None;
        }
        if self.records.iter().any(|r| ranges.is_none_or(|ranges| r.footprint.writes_overlap(ranges))) {
            return None;
        }
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1)?;
        self.recordings.push(Recording { id, ranges: ranges.map(|ranges| ranges.to_vec()) });
        Some(id)
    }

    fn end_recording(&mut self, id: u64) -> bool {
        let Some(at) = self.recordings.iter().position(|r| r.id == id) else { return false; };
        self.recordings.swap_remove(at);
        true
    }

    fn remove(&mut self, id: u64) -> bool {
        let Some(at) = self.records.iter().position(|r| r.id == id) else { return false };
        self.records.swap_remove(at);
        true
    }
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// Register a recorder before it consults any cache memo. Native reservation
/// insertion and recorder admission use this same leaf lock, closing the gap
/// between checking a range and recording a handle. The caller releases this
/// only once the Vulkan batch is sealed and submitted, or recording abandoned.
/// Unknown declared ranges defer against any live or newly requested lease.
#[must_use]
pub(super) struct RecordingPermit(u64);

impl RecordingPermit {
    pub(super) fn new(ranges: Option<&[(u64, u64)]>) -> Option<Self> {
        Some(Self(REGISTRY.lock().begin_recording(ranges)?))
    }
}

impl Drop for RecordingPermit {
    fn drop(&mut self) {
        if !REGISTRY.lock().end_recording(self.0) {
            crate::error!("native image recording permit missing at drop");
            super::super::exec::lose_device();
        }
    }
}

/// A reservation outlives external ownership, including release and acquire.
pub(super) struct Reservation(u64);

impl Reservation {
    pub(super) fn new(footprint: Footprint) -> Option<Self> {
        let mut registry = REGISTRY.lock();
        let id = registry.insert(footprint)?;
        COUNT.fetch_add(1, Ordering::Release);
        Some(Self(id))
    }

    pub(super) fn set_metadata_span(&self, base: u64, size: u64) -> Option<u64> {
        if size < 4 || base.checked_add(size).is_none() { return None; }
        let mut registry = REGISTRY.lock();
        let at = registry.records.iter().position(|r| r.id == self.0)?;
        let entry = registry.records[at].footprint.metadata.iter().position(|(start, _)| *start == base)?;
        let size = registry.records[at].footprint.metadata[entry].1.unwrap_or(0).max(size);
        if registry.records.iter().enumerate().any(|(i, r)| i != at && r.footprint.writes_overlap(&[(base, size)])) { return None; }
        if registry.recordings.iter().any(|r| r.ranges.as_ref().is_none_or(|ranges| ranges.iter().any(|&(other, len)| native_overlap(base, size, other, len)))) { return None; }
        registry.records[at].footprint.metadata[entry].1 = Some(size);
        Some(size)
    }

    pub(super) fn guest_ranges(&self) -> Option<super::NativeImageLeaseRanges> {
        let registry = REGISTRY.lock();
        let footprint = &registry.records.iter().find(|r| r.id == self.0)?.footprint;
        Some(super::NativeImageLeaseRanges { planes: footprint.planes.clone(), metadata: footprint.metadata.clone() })
    }

    pub(super) fn metadata_span(&self, base: u64) -> Option<u64> {
        let registry = REGISTRY.lock();
        registry.records.iter().find(|r| r.id == self.0)?.footprint.metadata.iter().find(|(start, _)| *start == base)?.1
    }

}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut registry = REGISTRY.lock();
        if registry.remove(self.0) {
            COUNT.fetch_sub(1, Ordering::Release);
        } else {
            crate::error!("native image reservation missing at drop");
        }
    }
}

pub(super) fn any() -> bool { COUNT.load(Ordering::Acquire) != 0 }

pub(super) fn key_reserved(key: &ImageKey) -> bool {
    any() && REGISTRY.lock().records.iter().any(|r| r.footprint.keys.contains(key))
}

pub(super) fn image_reserved(image: super::hal::Image) -> bool {
    any() && REGISTRY.lock().records.iter().any(|r| r.footprint.images.contains(&image))
}

pub(super) fn base_reserved(base: u64) -> bool {
    planes_conflict(&[(base, 1)])
}

/// A declared image access intersects an external ownership reservation.
pub(super) fn planes_conflict(ranges: &[(u64, u64)]) -> bool {
    any() && REGISTRY.lock().records.iter().any(|r| r.footprint.planes_overlap(ranges))
}

/// Raw buffer writes must also avoid guest image metadata. Unknown metadata
/// extents make any nonempty raw write set refuse until they are supplied.
pub(super) fn buffer_writes_conflict(ranges: &[(u64, u64)]) -> bool {
    any() && REGISTRY.lock().records.iter().any(|r| r.footprint.writes_overlap(ranges))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::hal::Format;

    fn footprint(base: u64, stencil: u64) -> Footprint {
        let key = ImageKey { base, format: Format::D32_SFLOAT_S8_UINT, width: 64, height: 64, layers: 1, levels: 1, ty3d: false, cube: false };
        Footprint { keys: vec![key], images: Vec::new(), planes: vec![(base, 0x4000), (stencil, 0x2000)], metadata: vec![(base + 0x10000, None)] }
    }

    #[test]
    fn recorder_and_native_reservation_are_admitted_under_one_lock() {
        let mut registry = Registry::new();
        let mut native = footprint(0x20000, 0x40000);
        native.metadata[0].1 = Some(0x1000);
        let first = registry.begin_recording(Some(&[(0x30000, 4)])).unwrap();
        assert!(registry.insert(native).is_none(), "recorder owns metadata access");
        assert!(registry.end_recording(first));
        let mut native = footprint(0x20000, 0x40000);
        native.metadata[0].1 = Some(0x1000);
        let lease = registry.insert(native).unwrap();
        assert!(registry.begin_recording(Some(&[(0x41fff, 1)])).is_none());
        assert!(registry.begin_recording(Some(&[(0x30000, 4)])).is_none());
        assert!(registry.begin_recording(None).is_none());
        let disjoint = registry.begin_recording(Some(&[(0x80000, 0x2000)])).unwrap();
        assert!(registry.remove(lease));
        let unknown = registry.begin_recording(None).unwrap();
        assert!(registry.insert(footprint(0x20000, 0x40000)).is_none());
        assert!(registry.end_recording(unknown));
        let mut native = footprint(0x20000, 0x40000);
        native.metadata[0].1 = Some(0x1000);
        assert!(registry.insert(native).is_some());
        assert!(registry.end_recording(disjoint));
    }

    #[test]
    fn disjoint_reservations_and_metadata_conflicts() {
        let mut registry = Registry::new();
        let first = registry.insert(footprint(0x20000, 0x40000)).unwrap();
        assert!(registry.insert(footprint(0x60000, 0x41000)).is_none());
        assert!(registry.insert(footprint(0x60000, 0x80000)).is_none(), "unknown metadata extent");
        let record = &mut registry.records[0];
        assert!(record.footprint.planes_overlap(&[(0x41fff, 1)]));
        assert!(!record.footprint.planes_overlap(&[(0x42000, 1), (0x60000, 1)]));
        assert!(record.footprint.writes_overlap(&[(0xa0000, 1)]));
        assert!(!record.footprint.writes_overlap(&[(0xa0000, 0)]));
        record.footprint.metadata[0].1 = Some(0x1000);
        assert!(record.footprint.writes_overlap(&[(0x30fff, 1)]));
        assert!(!record.footprint.writes_overlap(&[(0x31000, 1)]));
        let mut other = footprint(0x60000, 0x80000);
        other.metadata[0].1 = Some(0x1000);
        let second = registry.insert(other).unwrap();
        let mut same_key = footprint(0x100000, 0x120000);
        same_key.keys[0] = registry.records[0].footprint.keys[0];
        same_key.metadata[0].1 = Some(0x1000);
        assert!(registry.insert(same_key).is_none());
        let mut invalid = footprint(0x100000, 0x120000);
        invalid.planes[0].1 = 0;
        assert!(registry.insert(invalid).is_none());
        assert!(registry.remove(first));
        assert!(registry.remove(second));
        assert!(registry.records.is_empty());
    }
}
