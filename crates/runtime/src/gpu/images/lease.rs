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

struct MappingRecord {
    reservation: u64,
    ranges: Vec<(u64, u64)>,
    // Actual admitted raw guest accesses block remapping through the same
    // retirement, but are not image planes or metadata ownership.
    raw_ranges: Vec<(u64, u64)>,
    ticket: gpu_backend::Ticket,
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
    mappings: Vec<MappingRecord>,
}

impl Registry {
    const fn new() -> Self { Self { next_id: 1, records: Vec::new(), recordings: Vec::new(), mappings: Vec::new() } }

    fn insert(&mut self, footprint: Footprint) -> Option<u64> {
        if footprint.keys.is_empty() || footprint.planes.is_empty()
            || footprint.planes.iter().any(|&(base, size)| size == 0 || base.checked_add(size).is_none())
            || self.recordings.iter().any(|r| r.ranges.as_ref().is_none_or(|ranges| footprint.writes_overlap(ranges)))
            || self.mappings.iter().any(|r| footprint.writes_overlap(&r.ranges))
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

    fn set_metadata_span(&mut self, id: u64, base: u64, size: u64) -> Option<u64> {
        if size < 4 || base.checked_add(size).is_none() { return None; }
        let at = self.records.iter().position(|r| r.id == id)?;
        let entry = self.records[at].footprint.metadata.iter().position(|(start, _)| *start == base)?;
        let previous = self.records[at].footprint.metadata[entry].1;
        let size = previous.unwrap_or(0).max(size);
        if self.mappings.iter().any(|record| record.reservation == id) && previous != Some(size) { return None; }
        if self.records.iter().enumerate().any(|(i, r)| i != at && r.footprint.writes_overlap(&[(base, size)])) { return None; }
        if self.recordings.iter().any(|r| r.ranges.as_ref().is_none_or(|ranges| ranges.iter().any(|&(other, len)| native_overlap(base, size, other, len)))) { return None; }
        if self.mappings.iter().any(|record| record.reservation != id && overlap_ranges(&record.ranges, &[(base, size)])) { return None; }
        self.records[at].footprint.metadata[entry].1 = Some(size);
        Some(size)
    }

    fn register_mapping(&mut self, id: u64, ticket: gpu_backend::Ticket, raw_ranges: &[(u64, u64)]) -> Option<()> {
        if self.mappings.iter().any(|record| record.reservation == id)
            || raw_ranges.iter().any(|&(base, size)| size == 0 || base.checked_add(size).is_none()) { return None; }
        let footprint = &self.records.iter().find(|record| record.id == id)?.footprint;
        let mut ranges = footprint.planes.clone();
        for &(base, size) in &footprint.metadata {
            let size = size?;
            if size == 0 || base.checked_add(size).is_none() { return None; }
            ranges.push((base, size));
        }
        self.mappings.push(MappingRecord { reservation: id, ranges, raw_ranges: raw_ranges.to_vec(), ticket });
        Some(())
    }

    fn pending_mappings_for(&self, scope: Option<&[(u64, u64)]>) -> gpu_backend::TicketSet {
        let mut tickets = gpu_backend::TicketSet::default();
        let scope = scope.filter(|ranges| ranges.iter().all(|&(base, size)| base.checked_add(size).is_some()));
        for record in &self.mappings {
            if scope.is_none_or(|scope| overlap_ranges(&record.ranges, scope) || overlap_ranges(&record.raw_ranges, scope)) {
                tickets.insert(record.ticket);
            }
        }
        tickets
    }

    #[cfg(test)]
    fn pending_mappings(&self, range: (u64, u64)) -> gpu_backend::TicketSet {
        self.pending_mappings_for(Some(&[range]))
    }

    fn finish_mapping(&mut self, id: u64) -> bool {
        let Some(at) = self.mappings.iter().position(|record| record.reservation == id) else { return false; };
        self.mappings.swap_remove(at);
        true
    }

    fn begin_recording(&mut self, ranges: Option<&[(u64, u64)]>) -> Option<u64> {
        if ranges.is_some_and(|ranges| ranges.iter().any(|&(base, len)| len == 0 || base.checked_add(len).is_none())) {
            return None;
        }
        if self.records.iter().any(|r| ranges.is_none_or(|ranges| r.footprint.writes_overlap(ranges)))
            || self.mappings.iter().any(|r| ranges.is_none_or(|ranges| overlap_ranges(&r.ranges, ranges))) {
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
        REGISTRY.lock().set_metadata_span(self.0, base, size)
    }

    pub(super) fn register_mapping(&self, ticket: gpu_backend::Ticket) -> Option<MappingRegistration> {
        self.register_mapping_with_raw(ticket, &[])
    }

    /// All raw ranges were checked under the caller's live MappingRead.
    /// They remain mapping exclusions until image cache handback finishes.
    pub(super) fn register_mapping_with_raw(&self, ticket: gpu_backend::Ticket, raw_ranges: &[(u64, u64)]) -> Option<MappingRegistration> {
        let mut registry = REGISTRY.lock();
        registry.register_mapping(self.0, ticket, raw_ranges)?;
        COUNT.fetch_add(1, Ordering::Release);
        Some(MappingRegistration { reservation: self.0, finished: false })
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

/// Mapping retirement outlives the image reservation's removal: completion
/// releases the reservation under IMAGES before it updates cache state.
/// Keep the ticket visible to remaps until those updates have finished.
#[must_use]
pub(super) struct MappingRegistration {
    reservation: u64,
    finished: bool,
}

impl MappingRegistration {
    pub(super) fn finish(mut self) {
        let mut registry = REGISTRY.lock();
        let removed = registry.finish_mapping(self.reservation);
        if removed { COUNT.fetch_sub(1, Ordering::Release); }
        drop(registry);
        if !removed {
            crate::error!("native image mapping ticket missing at completion");
            super::super::exec::lose_device();
        }
        self.finished = true;
    }
}

impl Drop for MappingRegistration {
    fn drop(&mut self) {
        // A failed/abandoned handback may still access the allocation. Keep
        // its ticket recorded until device teardown and stop the device.
        if !self.finished { super::super::exec::lose_device(); }
    }
}

pub(super) fn pending_mapping_tickets(base: u64, size: u64) -> gpu_backend::TicketSet {
    pending_mapping_scope(Some(&[(base, size)]))
}

pub(super) fn pending_mapping_scope(scope: Option<&[(u64, u64)]>) -> gpu_backend::TicketSet {
    if !any() { return gpu_backend::TicketSet::default(); }
    REGISTRY.lock().pending_mappings_for(scope)
}

/// Diagnostic footprint for a stalled mapping writer. The registry is a leaf.
pub(super) fn mapping_ticket_ranges(ticket: gpu_backend::Ticket) -> Vec<(u64, u64)> {
    REGISTRY.lock().mappings.iter().filter(|r| r.ticket == ticket).flat_map(|r| r.ranges.iter().chain(&r.raw_ranges).copied()).collect()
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

fn overlap_ranges(left: &[(u64, u64)], right: &[(u64, u64)]) -> bool {
    left.iter().any(|&(base, size)| right.iter().any(|&(other, len)| len != 0 && native_overlap(base, size, other, len)))
}

/// A declared image access intersects an external ownership reservation.
pub(super) fn planes_conflict(ranges: &[(u64, u64)]) -> bool {
    if !any() { return false; }
    let registry = REGISTRY.lock();
    registry.records.iter().any(|r| r.footprint.planes_overlap(ranges))
        || registry.mappings.iter().any(|r| overlap_ranges(&r.ranges, ranges))
}

/// Raw buffer writes must also avoid guest image metadata. Unknown metadata
/// extents make any nonempty raw write set refuse until they are supplied.
pub(super) fn buffer_writes_conflict(ranges: &[(u64, u64)]) -> bool {
    if !any() { return false; }
    let registry = REGISTRY.lock();
    registry.records.iter().any(|r| r.footprint.writes_overlap(ranges))
        || registry.mappings.iter().any(|r| overlap_ranges(&r.ranges, ranges))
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
    fn mapping_ticket_survives_reservation_removal_through_cache_completion() {
        use gpu_backend::{QueueId, Ticket};
        let mut registry = Registry::new();
        let first = registry.insert(footprint(0x20000, 0x40000)).unwrap();
        let ticket = Ticket { queue: QueueId(10), seq: 1 };
        assert!(registry.register_mapping(first, ticket, &[]).is_none());
        registry.records[0].footprint.metadata[0].1 = Some(0x1000);
        assert!(registry.register_mapping(first, ticket, &[(u64::MAX, 2)]).is_none());
        registry.register_mapping(first, ticket, &[(0x70000, 0x2000), (0x80000, 0x1000)]).unwrap();
        assert!(registry.register_mapping(first, ticket, &[]).is_none());
        assert_eq!(registry.pending_mappings((0x30000, 4)).tickets(), &[ticket]);
        assert_eq!(registry.pending_mappings((0x41fff, 1)).tickets(), &[ticket]);
        assert_eq!(registry.pending_mappings((0x71fff, 1)).tickets(), &[ticket]);
        assert_eq!(registry.pending_mappings((0x80000, 4)).tickets(), &[ticket]);
        assert!(registry.pending_mappings((0x72000, 1)).tickets().is_empty());
        assert!(registry.pending_mappings((0x90000, 0x1000)).tickets().is_empty());
        assert!(registry.pending_mappings((0x70000, 0)).tickets().is_empty());
        assert!(registry.pending_mappings_for(Some(&[])).tickets().is_empty());
        assert_eq!(registry.pending_mappings_for(Some(&[(0x90000, 4), (0x70001, 4)])).tickets(), &[ticket]);
        assert_eq!(registry.pending_mappings_for(None).tickets(), &[ticket]);
        assert_eq!(registry.pending_mappings_for(Some(&[(u64::MAX, 2)])).tickets(), &[ticket]);
        assert!(registry.remove(first));
        assert_eq!(registry.pending_mappings((0x70000, 4)).tickets(), &[ticket]);
        assert_eq!(registry.pending_mappings((0x20000, 1)).tickets(), &[ticket]);
        assert!(registry.begin_recording(Some(&[(0x20000, 1)])).is_none());
        assert!(registry.begin_recording(None).is_none());
        assert!(registry.finish_mapping(first));
        assert!(registry.pending_mappings((0x20000, 1)).tickets().is_empty());
        assert!(registry.pending_mappings((0x70000, 4)).tickets().is_empty());
        assert!(registry.pending_mappings_for(None).tickets().is_empty());
        assert!(registry.begin_recording(Some(&[(0x20000, 1)])).is_some());
    }

    #[test]
    fn metadata_growth_and_mapping_ticket_union_check_pending_retirements() {
        use gpu_backend::{QueueId, Ticket};
        let mut registry = Registry::new();
        let mut original = footprint(0x20000, 0x40000);
        original.metadata[0].1 = Some(0x1000);
        let first = registry.insert(original).unwrap();
        let first_ticket = Ticket { queue: QueueId(10), seq: 1 };
        registry.register_mapping(first, first_ticket, &[]).unwrap();
        assert!(registry.remove(first));
        let mut other = footprint(0x1000, 0x8000);
        other.metadata[0].1 = Some(0x1000);
        let second = registry.insert(other).unwrap();
        assert_eq!(registry.set_metadata_span(second, 0x11000, 0xf000), Some(0xf000));
        assert!(registry.set_metadata_span(second, 0x11000, 0xf001).is_none());
        let second_ticket = Ticket { queue: QueueId(10), seq: 2 };
        registry.register_mapping(second, second_ticket, &[]).unwrap();
        let mut third = footprint(0x60000, 0x80000);
        third.metadata[0].1 = Some(0x1000);
        let third = registry.insert(third).unwrap();
        let third_ticket = Ticket { queue: QueueId(11), seq: 1 };
        registry.register_mapping(third, third_ticket, &[]).unwrap();
        assert_eq!(registry.pending_mappings((0x1000, 0x90000)).tickets(), &[second_ticket, third_ticket]);
        assert!(registry.finish_mapping(first));
        assert!(registry.set_metadata_span(second, 0x11000, 0xf001).is_none(), "registered mapping cannot grow");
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
