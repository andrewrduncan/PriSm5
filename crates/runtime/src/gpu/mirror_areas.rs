//! Optional mirror windows chosen from committed GPU mappings, frozen with the block.
//! Late GPU uses teach the next session; they never move this session's tables.
use parking_lot::{Condvar, Mutex};
use rdna::translate::{AREA_UNIT, PT_BASE, PT_END, PT_SPACE};
use std::{collections::BTreeMap, path::{Path, PathBuf}, sync::{OnceLock, atomic::{AtomicBool, Ordering}}};

const WINDOW_UNITS: u64 = 16;
static FROZEN: AtomicBool = AtomicBool::new(false);
static SELECT: Mutex<()> = Mutex::new(());
#[derive(Default)]
struct State {
    loaded: Vec<(u64, u64)>,
    candidates: Vec<(u64, u64)>,
    late: BTreeMap<u64, (u64, bool)>,
    dirty: bool,
}
static STATE: Mutex<State> = Mutex::new(State { loaded: Vec::new(), candidates: Vec::new(), late: BTreeMap::new(), dirty: false });
static STORE: OnceLock<(PathBuf, Condvar)> = OnceLock::new();

/// Before the first title submission, area mode initializes only the GPU device.
pub fn waiting() -> bool {
    super::tune::mirror_areas() && super::SUBMITS.load(Ordering::Acquire) == 0
        && !FROZEN.load(Ordering::Acquire)
}

/// Rank windows by mapped bytes, limiting each to 16 GiB and the total to two windows.
/// Inputs are actual mappings (or previously used mappings), never fixed addresses.
fn choose(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut ranges = ranges.to_vec();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in ranges {
        let hi = hi.min(PT_SPACE);
        if lo >= hi { continue; }
        if let Some(last) = merged.last_mut() && lo <= last.1 { last.1 = last.1.max(hi); }
        else { merged.push((lo, hi)); }
    }
    let mut units = BTreeMap::<u64, u64>::new();
    for (lo, hi) in merged {
        for k in lo / AREA_UNIT..hi.div_ceil(AREA_UNIT) {
            let a = k * AREA_UNIT;
            if a >= PT_BASE && a < PT_END { continue; }
            *units.entry(k).or_default() += hi.min(a + AREA_UNIT) - lo.max(a);
        }
    }
    let mut result = Vec::new();
    for _ in 0..2 {
        let mut best = (0, 0, 0); // bytes, start, end units
        for &start in units.keys() {
            let mut bytes = 0;
            for (&k, &n) in units.range(start..start + WINDOW_UNITS) {
                // Never bridge the primary area or a window already selected.
                let lo = start * AREA_UNIT;
                let hi = (k + 1) * AREA_UNIT;
                if lo < PT_END && hi > PT_BASE || result.iter().any(|&(a,b)| lo < b && hi > a) { break; }
                bytes += n;
                if bytes > best.0 || bytes == best.0 && k + 1 - start < best.2 - best.1 {
                    best = (bytes, start, k + 1);
                }
            }
        }
        if best.0 == 0 { break; }
        result.push((best.1 * AREA_UNIT, best.2 * AREA_UNIT));
        units.retain(|k, _| *k < best.1 || *k >= best.2);
    }
    result.sort_unstable();
    result
}

fn valid(w: &[(u64, u64)]) -> bool {
    w.iter().all(|&(a,b)| b <= PT_SPACE && b.saturating_sub(a) <= WINDOW_UNITS * AREA_UNIT)
        && rdna::translate::areas_for(w).is_some()
}
fn encode(w: &[(u64, u64)]) -> String {
    let mut s = String::from("DSMIRROR1\n");
    for (a,b) in w { s.push_str(&format!("{a:x} {b:x}\n")); }
    s.push_str(&format!("end {}\n", w.len()));
    s
}
fn parse(s: &str) -> Option<Vec<(u64, u64)>> {
    let mut lines = s.lines();
    if lines.next()? != "DSMIRROR1" { return None; }
    let mut w = Vec::new();
    loop {
        let l = lines.next()?;
        if l == format!("end {}", w.len()) { return (lines.next().is_none() && valid(&w)).then_some(w); }
        if w.len() == 2 { return None; }
        let (a,b) = l.split_once(' ')?;
        w.push((u64::from_str_radix(a,16).ok()?, u64::from_str_radix(b,16).ok()?));
    }
}

pub fn open(dir: &Path) {
    if !super::tune::mirror_areas() { return; }
    let path = dir.join("mirror-areas.txt");
    let loaded = std::fs::read_to_string(&path).ok().and_then(|s| parse(&s)).unwrap_or_default();
    STATE.lock().loaded = loaded;
    if STORE.set((path, Condvar::new())).is_ok() {
        let _ = std::thread::Builder::new().name("mirror-areas".into()).spawn(writer);
    }
}
fn writer() {
    let Some((path, cv)) = STORE.get() else { return };
    loop {
        let text = {
            let mut s = STATE.lock();
            while !s.dirty { cv.wait(&mut s); }
            s.dirty = false;
            encode(&choose(&s.candidates))
        };
        let tmp = path.with_extension("tmp");
        if let Err(e) = std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, path)) {
            crate::warn!("mirror areas: cannot save next layout: {e}");
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
}

/// Called only at the first construction that needs the mirror's immutable geometry.
/// Snapshot MEM before taking STATE: mapping notifications hold MEM then STATE.
pub fn freeze() {
    if !super::tune::mirror_areas() || FROZEN.load(Ordering::Acquire) { return; }
    let _once = SELECT.lock();
    if FROZEN.load(Ordering::Acquire) { return; }
    let memory = crate::mem::MEM.lock();
    let maps: Vec<_> = memory.vmas.values()
        .filter(|v| matches!(v.kind, crate::mem::VmaKind::Direct | crate::mem::VmaKind::Flexible)
            && v.prot & (crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE) != 0)
        .map(|v| (v.start, v.end())).collect();
    let mut s = STATE.lock();
    let windows = if s.loaded.is_empty() { choose(&maps) } else { s.loaded.clone() };
    s.candidates = maps.iter().flat_map(|&(a,b)| windows.iter().filter_map(move |&(lo,hi)| { let (a,b) = (a.max(lo),b.min(hi)); (a<b).then_some((a,b)) })).collect();
    for &(a,b) in &maps {
        if !windows.iter().any(|&(lo,hi)| a >= lo && b <= hi) && !(a >= PT_BASE && b <= PT_END) {
            s.late.insert(a,(b,false));
        }
    }
    let ok = rdna::translate::set_extra_areas(&windows);
    crate::info!("mirror areas: frozen {} windows {:?}, learned {}, installed {ok}; late mappings use fallback", windows.len(), windows, !s.loaded.is_empty());
    FROZEN.store(true, Ordering::Release);
}

/// Mapping hook under MEM; no file I/O or MEM recursion.
pub fn mapped(addr: u64, size: u64, kind: crate::mem::VmaKind, prot: u32) {
    if !FROZEN.load(Ordering::Acquire) || !matches!(kind, crate::mem::VmaKind::Direct | crate::mem::VmaKind::Flexible)
        || prot & (crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE) == 0 { return; }
    let end = addr.saturating_add(size);
    if rdna::translate::rel_holds(addr, end) { return; }
    STATE.lock().late.insert(addr, (end, false));
    crate::info!("mirror areas: late GPU map {addr:#x}+{size:#x}, outside selected windows; fallback");
}

/// A GPU binding/import or a shader's reported missing page first uses a late mapping.
pub fn used(addr: u64, size: u64) {
    if !FROZEN.load(Ordering::Acquire) { return; }
    let end = addr.saturating_add(size);
    let mut s = STATE.lock();
    let uses: Vec<_> = s.late.range_mut(..end).filter_map(|(&a, (b, seen))| {
        if *seen || *b <= addr { return None; }
        *seen = true;
        Some((a,*b))
    }).collect();
    for (a,b) in uses {
        crate::info!("mirror areas: first GPU use of late map {a:#x}+{:#x} at {addr:#x}+{size:#x}; learning next layout", b-a);
        s.candidates.push((a,b));
        s.dirty = true;
    }
    if s.dirty && let Some((_,cv)) = STORE.get() { cv.notify_one(); }
}

#[test]
fn selection_uses_mapping_coverage_and_respects_all_caps() {
    let g = AREA_UNIT;
    let high = PT_END + 4*g;
    let ranges = [(PT_BASE,PT_END), (high+g/2,high+g), (high+g,high+2*g), (high+30*g,high+31*g)];
    assert_eq!(choose(&ranges), [(high,high+2*g),(high+30*g,high+31*g)]);
    let wide = choose(&[(high, high+80*g)]);
    assert!(valid(&wide));
    assert_eq!(wide.iter().map(|(a,b)| b-a).sum::<u64>(), 32*g);
    assert!(choose(&[(PT_BASE,PT_END)]).is_empty());
}
#[test]
fn learned_windows_reject_torn_or_invalid_layouts() {
    let w = vec![(PT_END + AREA_UNIT, PT_END + 3*AREA_UNIT)];
    assert_eq!(parse(&encode(&w)), Some(w));
    for s in ["", "DSMIRROR1\n", "DSMIRROR1\nend 1\n", "DSMIRROR1\n1 2\nend 1\n", "DSMIRROR1\n0 ffffffffffffffff\nend 1\n"] {
        assert!(parse(s).is_none());
    }
}

static ACTIVE: AtomicBool = AtomicBool::new(true);
static SUBMISSION_GATE: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

pub fn submission_guard() -> Option<parking_lot::RwLockReadGuard<'static, ()>> {
    (FROZEN.load(Ordering::Acquire) || super::tune::mirror_areas()).then(|| SUBMISSION_GATE.read())
}

/// Geometry remains addressable for retirement; placement uses the live state.
pub fn address_active(a: u64) -> bool {
    if !FROZEN.load(Ordering::Acquire) || ACTIVE.load(Ordering::Acquire) { return true; }
    !rdna::translate::extra_areas().iter().any(|w| (w.guest..w.guest+w.len).contains(&a))
}

/// Stop new submissions, retire both queues, release held/dirty pages, forget placement,
/// then publish the shader's active mask. On timeout the old mode stays in effect.
pub fn switch(value: u64, publish: impl FnOnce()) -> Result<(), String> {
    if value > 1 { return Err("mirror_areas accepts 0 or 1".into()); }
    let _select = SELECT.lock();
    let on = value != 0;
    if !FROZEN.load(Ordering::Acquire) {
        if on && super::block::settled() { return Err("mirror layout already settled; restart with DS_MIRROR_AREAS=1".into()); }
        publish();
        return Ok(());
    }
    if on && rdna::translate::extra_areas().is_empty() { return Err("no selected extra windows; restart after learning late GPU uses".into()); }
    if on == ACTIVE.load(Ordering::Acquire) { publish(); return Ok(()); }
    let limit = std::time::Duration::from_secs(5);
    let _gate = SUBMISSION_GATE.try_write_for(limit).ok_or("GPU submission path busy")?;
    for q in super::queue_ids() { super::enqueue(q, Vec::new(), Some(super::Ctl::Finish)); }
    let start = std::time::Instant::now();
    while !super::queues_idle() {
        if start.elapsed() >= limit || super::shutting_down() { return Err("GPU queues did not retire; area mode unchanged".into()); }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    for a in rdna::translate::extra_areas() {
        super::fe2::c4_release_sync(a.guest, a.len, false);
        if super::fe2::c4_any_held(a.guest, a.guest+a.len) { return Err("held extra pages did not release; area mode unchanged".into()); }
        super::resident::release_range(a.guest,a.len);
        if super::resident::gpu_protected_or_dirty(a.guest,a.len) { return Err("dirty extra pages did not release; area mode unchanged".into()); }
        super::resident::slots_written(a.guest,a.len);
        super::fe2::invalidate(a.guest,a.len);
    }
    super::pagetable::clear_extra_flags()?;
    super::shaders::prep_memo_clear();
    let mask = if on { (1u64 << rdna::translate::extra_areas().len()) - 1 } else { 0 };
    super::pagetable::set_area_mask(mask)?;
    ACTIVE.store(on, Ordering::Release);
    publish();
    crate::info!("mirror areas: live {} after queues retired, dirty pages released and placement flags cleared", if on { "on" } else { "off" });
    Ok(())
}
