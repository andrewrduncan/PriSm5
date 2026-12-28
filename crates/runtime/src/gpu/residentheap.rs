//! Eager publication into the shared runtime-image set. No miss ring is consulted here.
//! Slots and directory versions remain immutable until the existing quiet-ticket protocol
//! proves that no recording or submitted batch can name them.
use super::*;
use crate::gpu::{residenttables::{GuestTables, Table, Pin}, track};
use std::collections::BTreeSet;
type Key = ([u32; 8], u32);
#[path = "residentmisses.rs"]
mod misses;

struct Watch(u32);
impl Drop for Watch { fn drop(&mut self) { track::unwatch(self.0); } }
struct Entry { image: hal::Image, view: hal::ImageView, slot: u32, directory: u32, watch: Option<Watch>, id: u64, _pin: Pin }
struct Retired { entry: Entry, class: u32, ticket: crate::gpu::exec::QuietTicket }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Publication { pub generation: u32, pub directory_offset: u32 }
struct RetiredBlock { block: u32, ticket: crate::gpu::exec::QuietTicket }
#[derive(Default)]
struct State {
    snapshots: HashMap<u32, GuestTables>,
    tables: HashMap<(Table, u32), Vec<[u32; 8]>>,
    refs: HashMap<Key, usize>,
    entries: HashMap<Key, Entry>,
    dirty: BTreeSet<Key>,
    notifications: track::Notifications,
    ids: HashMap<u64, Key>,
    next_id: u64,
    retired: Vec<Retired>,
    free: HashMap<u32, Vec<u32>>,
    ranges: Vec<(u64, u64)>,
    sources: std::collections::BTreeMap<u64, Vec<Key>>,
    largest_source: u64,
    frame: u64,
    admitted: bool,
    directory: Vec<u32>,
    directory_dirty: bool,
    publication: Option<Publication>,
    free_blocks: Vec<u32>,
    retired_blocks: Vec<RetiredBlock>,
    census: std::collections::BTreeMap<u32, misses::Snapshot>,
    census_bytes: usize,
    census_dropped: u64,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

pub fn resident_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RESIDENT_TABLES").ok().as_deref() == Some("1"))
}
pub fn resident_on() -> bool { on() && resident_wanted() }
// A refusal closes eager admission for this process. Existing recordings retain their
// immutable publications; subsequent command preparation uses the ordinary bindings.
static ADMISSION_CLOSED: AtomicBool = AtomicBool::new(false);
pub const PREPARE_LEGACY: &str = "resident publication refused before command issue";
pub fn accepting() -> bool { resident_on() && !ADMISSION_CLOSED.load(Ordering::Acquire) }
pub fn admission_closed() -> bool { ADMISSION_CLOSED.load(Ordering::Acquire) }
pub fn close_admission(reason: &str) {
    if ADMISSION_CLOSED.swap(true, Ordering::AcqRel) { return; }
    crate::warn!("resident texture tables: {reason}; preparing this and subsequent commands with ordinary texture bindings");
    let mut state = STATE.lock();
    if let Some(s) = state.as_mut() {
        for key in s.entries.keys().copied().collect::<Vec<_>>() { retire(s, key); }
        s.snapshots.clear(); s.tables.clear(); s.refs.clear(); s.dirty.clear();
        s.sources.clear(); s.ranges.clear(); s.ids.clear(); s.census.clear(); s.census_bytes = 0;
    }
}
pub(super) fn completed() {
    if !admission_closed() { return; }
    if let Some(s) = STATE.lock().as_mut() { reclaim(s); }
}

/// Named bytes are a conservative sum over all descriptor views, including aliases.
/// Keep half the effective device budget for ordinary targets/buffers and an additional
/// eighth (at least 512 MiB) free while preparing new resident views. No budget report
/// means ordinary bindings, rather than assuming an unlimited heap.
fn memory_admission(named: u64, pending: u64, budget: Option<(u64, u64)>) -> Result<(), String> {
    #[cfg(test)]
    if REFUSE_NEXT.swap(false, Ordering::Relaxed) { return Err("forced resident budget refusal".into()); }
    let Some((used, limit)) = budget else { return Err("no device-memory budget is available".into()); };
    let reserve = (limit / 8).max(512 << 20);
    if named > (limit / 2).min(12 << 30) || pending.saturating_add(reserve) > limit.saturating_sub(used) {
        return Err(format!("resident memory admission refused: {} MiB named, {} MiB pending, {} MiB used / {} MiB budget, {} MiB reserve", named >> 20, pending >> 20, used >> 20, limit >> 20, reserve >> 20));
    }
    Ok(())
}

pub fn census_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RESIDENT_MISS_CENSUS").ok().as_deref() == Some("1"))
}

fn valid(words: &[u32; 8]) -> Option<(super::super::desc::Tsharp, u64)> {
    if words[3] >> 28 < 8 { return None; }
    let t = super::super::desc::Tsharp::decode(words);
    if !t.has_address() || super::super::images::vk_format(t.format).is_none() { return None; }
    let size = super::super::images::guest_size(&t)?;
    (size > 0 && t.base.checked_add(size).is_some_and(|e| e <= crate::mem::GUEST_END)).then_some((t, size))
}

fn native_key(words: [u32; 8]) -> Option<Key> {
    let (t, _) = valid(&words)?;
    let class = match rdna::format::gfx10(t.format).map(|f| f.num) {
        Some(rdna::format::Num::Uint) => NumClass::Uint,
        Some(rdna::format::Num::Sint) => NumClass::Sint,
        _ => NumClass::Float,
    };
    Some((words, runtime_heap_class(t.dim()?, class)))
}

fn retire(s: &mut State, key: Key) {
    if let Some(mut entry) = s.entries.remove(&key) {
        entry.watch.take();
        s.ids.remove(&entry.id);
        s.directory[4 * entry.directory as usize..4 * entry.directory as usize + 4].fill(0);
        s.directory_dirty = true;
        s.retired.push(Retired { entry, class: key.1, ticket: super::super::exec::quiet_ticket() });
    }
}

fn reclaim(s: &mut State) {
    let mut i = 0;
    while i < s.retired.len() {
        if !super::super::exec::quiet_done(&mut s.retired[i].ticket) { i += 1; continue; }
        let r = s.retired.swap_remove(i);
        s.free.entry(r.class).or_default().push(r.entry.slot);
    }
    let mut i = 0;
    while i < s.retired_blocks.len() {
        if !super::super::exec::quiet_done(&mut s.retired_blocks[i].ticket) { i += 1; continue; }
        let r = s.retired_blocks.swap_remove(i);
        s.free_blocks.push(r.block);
    }
}

fn ranges(s: &mut State) {
    let mut v: Vec<_> = s.refs.iter().filter(|(_, n)| **n > 0).filter_map(|((w, _), _)| valid(w).filter(|(t, n)| super::super::cp::guest_readable(t.base, *n)).map(|(t, n)| (t.base, t.base.saturating_add(n)))).collect();
    v.sort_unstable();
    s.ranges.clear();
    for (a, e) in v {
        if let Some(last) = s.ranges.last_mut() {
            if a <= last.0 + last.1 { last.1 = (last.0 + last.1).max(e) - last.0; continue; }
        }
        s.ranges.push((a, e - a));
    }
}

fn source_changes(s: &mut State) {
    let (mut changes, overflow) = super::super::residenttables::take_changes();
    changes.sort_unstable(); changes.dedup();
    for (base, size) in changes {
        for keys in s.sources.range(base.saturating_sub(s.largest_source)..base.saturating_add(size)).map(|(_, keys)| keys) {
            for key in keys {
                if let Some((t, n)) = valid(&key.0) {
                    if t.base < base.saturating_add(size) && base < t.base.saturating_add(n) {
                        s.dirty.insert(*key); s.admitted = false;
                    }
                }
            }
        }
    }
    if overflow { s.dirty.extend(s.refs.keys().copied()); s.admitted = false; }
}

/// Publishes every valid descriptor of these tables before the command can be recorded.
/// Failure retains pending work and returns an error; it never substitutes a zero image for
/// a valid descriptor. Null/malformed descriptors deliberately have no heap entry.
pub fn prepare_resident(im: &mut super::super::images::Images, frame: u64, tables: &[(Table, u32)], images: &mut Vec<hal::Image>) -> Result<Publication, String> {
    if !accepting() { return Err("resident texture tables are unavailable or admission is closed".into()); }
    super::super::residenttables::observe_sources();
    let mut state = STATE.lock();
    let s = state.get_or_insert_with(State::default);
    let mut heap = HEAP.lock();
    let h = heap.as_mut().ok_or("resident texture heap has no layout")?;
    if s.directory.is_empty() {
        s.directory = vec![0; RESIDENT_DIRECTORY_WORDS as usize];
        s.free_blocks = (0..RESIDENT_BLOCKS).rev().collect();
    }
    reclaim(s);
    let mut membership_changed = false;
    let mut query = tables.to_vec();
    if s.frame != frame {
        for &(table, _) in s.tables.keys() {
            if !query.iter().any(|(t, _)| *t == table) { query.push((table, 0)); }
        }
    }
    for (table, class) in query {
        if !super::super::cp::guest_readable(table.base(), table.end() - table.base()) {
            if tables.iter().any(|(t, _)| *t == table) { return Err("resident descriptor table is not readable yet".into()); }
            if let Some(old) = s.tables.remove(&(table, 0)) {
                for key in old.into_iter().filter_map(native_key) {
                    if let Some(n) = s.refs.get_mut(&key) { *n = n.saturating_sub(1); }
                    s.dirty.insert(key);
                }
                if let Some(snapshots) = s.snapshots.get_mut(&0) { snapshots.forget(table); }
                membership_changed = true;
            }
            continue;
        }
        if class >= CLASSES { return Err("invalid resident image class".into()); }
        let first = !s.tables.contains_key(&(table, 0));
        let mut changed = Vec::new();
        s.snapshots.entry(0).or_default().prepare(table, |c| { changed.extend_from_slice(c); Ok(()) })?;
        let words = s.tables.entry((table, 0)).or_insert_with(|| vec![[0; 8]; table.count() as usize]);
        for c in changed {
            let old = words[c.place as usize];
            if let Some(key) = native_key(old) {
                if let Some(n) = s.refs.get_mut(&key) { *n = n.saturating_sub(1); }
                s.dirty.insert(key);
            }
            words[c.place as usize] = c.words;
            if let Some(key) = native_key(c.words) {
                *s.refs.entry(key).or_default() += 1;
                s.dirty.insert(key);
            }
            membership_changed = true;
        }
        if first { membership_changed = true; }
    }
    // The conservative admission bound includes views of the same memory separately. A
    // refusal leaves the publication pending; no command gets an incomplete directory.
    if membership_changed {
        s.refs.retain(|_, n| *n > 0); s.admitted = false;
        s.sources.clear(); s.largest_source = 0;
        for key in s.refs.keys() {
            if let Some((t, n)) = valid(&key.0) {
                s.sources.entry(t.base).or_default().push(*key);
                s.largest_source = s.largest_source.max(n);
            }
        }
    }
    source_changes(s);
    if !s.admitted {
        let bytes = s.refs.iter().filter(|(_, n)| **n > 0).filter_map(|((w, _), _)| valid(w).filter(|(t, n)| super::super::cp::guest_readable(t.base, *n) || !im.reads_guest(t)).map(|(_, n)| n)).try_fold(0u64, |a, b| a.checked_add(b)).ok_or("resident texture memory sum overflow")?;
        let mut hashes = HashMap::new();
        for (key, _) in s.refs.iter().filter(|(_, n)| **n > 0) {
            if hashes.insert((runtime_image_key(&key.0), key.1), key.0).is_some_and(|old| old != key.0) {
                return Err("resident texture directory key collision".into());
            }
        }
        // A changed view can need a replacement while its old publication is in flight.
        let pending = s.dirty.iter().filter(|k| s.refs.contains_key(k)).filter_map(|(w, _)| valid(w).filter(|(t, n)| super::super::cp::guest_readable(t.base, *n) || !im.reads_guest(t)).map(|(_, n)| n)).fold(0u64, u64::saturating_add);
        memory_admission(bytes, pending, hal::device_budget())?;
        ranges(s);
        s.admitted = true;
    }
    if s.frame != frame {
        s.frame = frame;
        // One write-watch query per merged texture range, not one descriptor/image lookup
        // per learned place. Every consumer's takes notify the registered regions as well.
        for &(a, n) in &s.ranges {
            let mut pages = Vec::new();
            if super::super::precache::take_written_for(a, n, &mut pages, None, 6).is_none() {
                // Tracking unavailable: correctness requires refreshing the active images.
                s.dirty.extend(s.refs.iter().filter(|(_, n)| **n > 0).map(|(k, _)| *k));
                break;
            }
        }
    }
    for image in super::super::residenttables::take_removed() {
        s.dirty.extend(s.entries.iter().filter(|(_, e)| e.image == image).map(|(k, _)| *k));
    }
    for id in s.notifications.take() { if let Some(key) = s.ids.get(&id) { s.dirty.insert(*key); } }
    let keys: Vec<_> = s.dirty.iter().copied().collect();
    let mut prepared = Vec::new();
    for key in keys {
        if s.refs.get(&key).copied().unwrap_or(0) == 0 { retire(s, key); s.dirty.remove(&key); continue; }
        let (t, size) = valid(&key.0).ok_or("invalid pending resident texture")?;
        if matches!(t.ty, 14 | 15) { return Err("resident multisample descriptors require a multisample heap".into()); }
        if !super::super::cp::guest_readable(t.base, size) && im.reads_guest(&t) {
            // An unused/stale place may name memory not mapped yet. Mapping and image-cache
            // ownership events revisit it without requiring its descriptor words to change.
            retire(s, key); s.dirty.remove(&key); continue;
        }
        if let Some(old) = s.entries.get(&key) {
            track::take_dirty(old.watch.as_ref().unwrap().0);
            track::take_gpu_written(old.watch.as_ref().unwrap().0);
            track::rearm(old.watch.as_ref().unwrap().0);
        }
        // Reuse a live observer across content refreshes and cache remakes. Creating one
        // per dirty refresh would grow the tracker's region catalogue on streaming textures.
        let (watch, id) = if let Some(old) = s.entries.get(&key) {
            (None, old.id)
        } else {
            s.next_id += 1;
            let id = s.next_id;
            let watch = Watch(track::watch_notified(t.base, size, &s.notifications, id).or_else(|| track::watch_announced(t.base, size, &s.notifications, id)).ok_or("resident texture cannot be watched")?);
            track::rearm(watch.0);
            (Some(watch), id)
        };
        let (dim, _) = class_shape(key.1);
        let (view, image) = im.view_as(&t, false, frame, Some(view_dim(dim)))?;
        if s.entries.get(&key).is_some_and(|e| e.view == view && e.image == image) { s.dirty.remove(&key); continue; }
        prepared.push((key, view, image, Pin::new(image), watch, id));
    }
    if !h.zeros {
        let dev = &super::super::vk::ctx().device;
        for c in 0..CLASSES {
            let v = im.dummy_view(class_shape(c))?;
            let info = [hal::image_binding(v)];
            unsafe { dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.sets[0]).dst_binding(1+c).descriptor_count(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
        }
        h.zeros = true;
    }
    if !prepared.is_empty() || s.directory_dirty || s.publication.is_none() {
        let generation = h.generation.checked_add(1).filter(|g| *g < (1 << 24)).ok_or("resident directory generation exhausted")?;
        let block = s.free_blocks.last().copied().ok_or("resident directory versions full; waiting for older recordings")?;
        let mut reserved = HashSet::new();
        let mut next = h.next;
        let mut free = s.free.clone();
        let mut allocations = Vec::new();
        for (key, _, _, _, _, _) in &prepared {
            let start = runtime_image_start(runtime_image_key(&key.0));
            let e = match s.entries.get(key) {
                Some(old) => old.directory,
                None => (0..RUNTIME_DIR_PROBES).map(|p| (start+p)&(RUNTIME_DIR_ENTRIES-1)).find(|e| {
                    let at = 4 * *e as usize;
                    !reserved.contains(e) && s.directory[at] == 0 && s.directory[at+1] == 0
                }).ok_or("resident directory full")?,
            };
            reserved.insert(e);
            let slot = match free.entry(key.1).or_default().pop() {
                Some(slot) => slot,
                None => { let n = next[key.1 as usize]; if n >= RUNTIME_HEAP_LEN { return Err("resident descriptor class full; waiting for older generations".into()); } next[key.1 as usize] += 1; n }
            };
            allocations.push((slot, e));
        }
        h.next = next;
        s.free = free;
        for ((key, view, image, pin, watch, id), (slot, directory)) in prepared.into_iter().zip(allocations) {
            let info = [hal::image_binding(view)];
            unsafe { super::super::vk::ctx().device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(h.sets[0]).dst_binding(1+key.1).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) };
            let watch = watch.or_else(|| s.entries.get_mut(&key).and_then(|old| old.watch.take())).unwrap();
            retire(s, key);
            let at = 4 * directory as usize;
            let hash = runtime_image_key(&key.0);
            s.directory[at..at+4].copy_from_slice(&[hash.0, hash.1, slot, key.1 | generation << 8]);
            s.ids.insert(id, key);
            s.entries.insert(key, Entry { image, view, slot, directory, watch: Some(watch), id, _pin: pin });
            s.dirty.remove(&key);
        }
        let directory_offset = resident_directory_base() + block * RESIDENT_DIRECTORY_WORDS;
        // This entire block is unused by recordings. Never write directory words a prior
        // publication can still probe, even when its expected key would not match.
        unsafe { std::ptr::copy_nonoverlapping(s.directory.as_ptr(), h.dir.add(directory_offset as usize), s.directory.len()); }
        std::sync::atomic::fence(Ordering::Release);
        s.free_blocks.pop();
        if let Some(old) = s.publication {
            s.retired_blocks.push(RetiredBlock { block: (old.directory_offset - resident_directory_base()) / RESIDENT_DIRECTORY_WORDS, ticket: super::super::exec::quiet_ticket() });
        }
        s.publication = Some(Publication { generation, directory_offset });
        if census_wanted() {
            let context = misses::Snapshot::capture(directory_offset, s.entries.keys().copied().collect());
            if s.census_bytes.saturating_add(context.bytes()) <= 128 << 20 {
                s.census_bytes += context.bytes();
                s.census.insert(generation, context);
            } else { s.census_dropped += 1; }
        }
        s.directory_dirty = false;
        h.generation = generation;
    }
    // Handles, not descriptor reads or re-uploads. The command's normal image barriers cover
    // every image it can reach, and its graveyard protocol covers its recorded uses.
    images.extend(s.entries.values().map(|e| e.image));
    Ok(s.publication.unwrap())
}

/// The title's submission path must be held and all relevant recording/GPU work joined.
/// Never resets a live ring; an inconsistent or incomplete census is explicitly unknown.
pub fn dump_census_quiet() -> Result<String, String> {
    if !resident_on() || !census_wanted() { return Err("resident miss census was not enabled at boot".into()); }
    let mut ticket = super::super::exec::quiet_ticket();
    if !super::super::exec::quiet_done(&mut ticket) { return Err("resident miss census: recordings or GPU work are not quiet".into()); }
    let state = STATE.lock();
    let s = state.as_ref().ok_or("resident miss census: no table publication")?;
    let heap = HEAP.lock();
    let h = heap.as_ref().ok_or("resident miss census: no heap")?;
    let at = |i: u32| unsafe { std::ptr::read_volatile(h.dir.add(i as usize)) };
    let count = at(RUNTIME_DIR_HEADER);
    let attempts = at(RUNTIME_DIR_HEADER + 1);
    let capacity = rdna::translate::RUNTIME_CENSUS_RING;
    let mut groups = std::collections::BTreeMap::<(misses::Kind, [u32; 8], u32), (u64, u32, u32)>::new();
    let mut totals = std::collections::BTreeMap::<misses::Kind, u64>::new();
    for index in 0..count.min(capacity) {
        let base = RUNTIME_DIR_RING + 12 * index;
        let words = std::array::from_fn(|k| at(base + k as u32));
        let (class, generation, directory, marker) = (at(base + 8), at(base + 9), at(base + 10), at(base + 11));
        let kind = misses::classify(words, class, generation, directory, marker, &s.census);
        *totals.entry(kind).or_default() += 1;
        let entry = groups.entry((kind, words, class)).or_insert((0, generation, generation));
        entry.0 += 1; entry.1 = entry.1.min(generation); entry.2 = entry.2.max(generation);
    }
    if count != at(RUNTIME_DIR_HEADER) || attempts != at(RUNTIME_DIR_HEADER + 1) { return Err("resident miss census: a writer advanced while supposedly quiet".into()); }
    let overflow = count.saturating_sub(capacity);
    let count_of = |k| totals.get(&k).copied().unwrap_or(0);
    let real = count_of(misses::Kind::RealNotPublished) + count_of(misses::Kind::RealDirectory) + count_of(misses::Kind::RealClass);
    let unknown = count_of(misses::Kind::UnknownContext) + count_of(misses::Kind::UnknownRecord) + u64::from(overflow) + u64::from(attempts.abs_diff(count));
    let by_kind: std::collections::BTreeMap<_, _> = totals.iter().map(|(k, n)| (k.name(), *n)).collect();
    let records: Vec<_> = groups.into_iter().map(|((kind, words, class), (count, first, last))| serde_json::json!({
        "kind":kind.name(),"words":words,"words_hex":words.map(|w|format!("{w:08x}")),"requested_class":class,"records":count,"first_generation":first,"last_generation":last
    })).collect();
    let data = serde_json::json!({"record_attempts":attempts,"ring_count":count,"recorded":count.min(capacity),"capacity":capacity,"overflow":overflow,
        "real_losses":real,"unknown":unknown,"history_bytes":s.census_bytes,"history_dropped_generations":s.census_dropped,"counts":by_kind,"descriptors":records,
        "note":"Counts are ring-record attempts after hash-slot repeat suppression, not pixels or every lookup. Native dimension mismatch is reported separately; it is not evidence that the affected read is correct."});
    if let Some(dir) = crate::run_dir() { std::fs::write(dir.join("resident-miss-census.json"), data.to_string()).map_err(|e|e.to_string())?; }
    let summary = format!("resident miss census: attempts {attempts}, records {}, overflow {overflow}, null {}, dimension {}, multisample {}, unmapped {}, REAL {real}, UNKNOWN {unknown}",
        count.min(capacity), count_of(misses::Kind::Null), count_of(misses::Kind::Dimension), count_of(misses::Kind::Multisample), count_of(misses::Kind::Unmapped));
    crate::info!("{summary}");
    Ok(summary)
}

pub fn resident_line() -> String {
    let state = STATE.lock();
    let Some(s) = state.as_ref() else { return String::new() };
    let heap = HEAP.lock();
    let Some(h) = heap.as_ref() else { return String::new() };
    let misses = unsafe { std::ptr::read_volatile(h.dir.add((RUNTIME_DIR_HEADER + 1) as usize)) };
    let bytes = s.refs.keys().filter_map(|(w, _)| valid(w).map(|(_, n)| n)).fold(0u64, u64::saturating_add);
    let closed = if admission_closed() { " (admission closed; ordinary bindings)" } else { "" };
    format!("    resident texture tables{closed}: {} tables, {} images, {} retired versions, {} pending updates, generation {}, {} MiB named, GPU lookup misses {}\n", s.tables.len(), s.entries.len(), s.retired.len(), s.dirty.len(), h.generation, bytes >> 20, misses)
}

#[cfg(test)]
#[path = "residentheap_test.rs"]
mod tests;

#[cfg(test)]
static REFUSE_NEXT: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod admission_tests {
    use super::*;
    #[test]
    fn effective_budget_reserves_room_on_small_cards() {
        let gib = 1u64 << 30;
        assert!(memory_admission(1318 << 20, 1318 << 20, Some((4*gib, 8*gib))).is_ok());
        assert!(memory_admission(1318 << 20, 1318 << 20, Some((7*gib, 8*gib))).is_err());
        assert!(memory_admission(5*gib, 0, Some((gib, 8*gib))).is_err());
        assert!(memory_admission(gib, 0, Some((7*gib+1, 8*gib))).is_err());
        assert!(memory_admission(gib, 0, None).is_err());
        assert!(memory_admission(1318 << 20, 1318 << 20, Some((8*gib, 16*gib))).is_ok());
    }
}
