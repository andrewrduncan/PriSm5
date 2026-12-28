//! Bounded fault-time observations on the recovery thread, never the signal stack.
//! Values may change on other threads; these snapshots are not an execution trace.
use std::collections::{HashSet, VecDeque};

const WORDS: usize = 64;
const RADIUS: u64 = (WORDS * 8 / 2) as u64;
const MAX_WINDOWS: usize = 512;
const MAX_QUEUE: usize = 4096;
const NAMES: [&str; 16] = ["rax", "rbx", "rcx", "rdx", "rdi", "rsi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

#[derive(Debug)]
struct Window {
    label: String,
    center: u64,
    from: u64,
    depth: u8,
    path: Vec<u64>,
    words: [u64; WORDS],
    valid: u64,
}

fn guest(a: u64) -> bool { (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&a) }
fn read(a: u64) -> Option<u64> {
    if !guest(a) || !a.checked_add(7).is_some_and(guest) { return None; }
    let mut word = 0;
    let n = unsafe { crate::platform::sys::read_memory(::platform::guestspace::host(a), (&mut word as *mut u64).cast(), 8) };
    (n == 8).then_some(word)
}

/// Register-indexed candidates also retain small index tables whose indexed word
/// is far from the base register. They are candidates, not decoded instructions.
fn roots(values: &[u64; 16]) -> Vec<(String, u64)> {
    let mut out: Vec<_> = NAMES.into_iter().zip(values).map(|(n, &v)| (n.to_owned(), v)).collect();
    for (base_name, &base) in NAMES.iter().zip(values) {
        for (index_name, &index) in NAMES.iter().zip(values).filter(|(_, v)| **v > 0 && **v <= 1 << 20) {
            for scale in [1u64, 2, 4, 8] {
                if let Some(at) = index.checked_mul(scale).and_then(|i| base.checked_add(i)) {
                    out.push((format!("indexed-candidate {base_name}+{index_name}*{scale}"), at));
                }
            }
        }
    }
    out
}

fn snapshot(roots: Vec<(String, u64)>, limit: usize, valid: &dyn Fn(u64) -> bool, read: &dyn Fn(u64) -> Option<u64>) -> (Vec<Window>, bool) {
    let mut queue: VecDeque<_> = roots.into_iter().map(|(label, at)| (label, at, 0u8, Vec::new())).collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut truncated = false;
    while let Some((label, center, depth, path)) = queue.pop_front() {
        let aligned = center & !7;
        if !valid(center) || !seen.insert(aligned) { continue; }
        if out.len() >= limit { truncated = true; break; }
        let from = aligned.saturating_sub(RADIUS);
        let mut w = Window { label, center, from, depth, path, words: [0; WORDS], valid: 0 };
        for k in 0..WORDS {
            let Some(at) = from.checked_add(k as u64 * 8).filter(|&a| valid(a)) else { continue };
            let Some(value) = read(at) else { continue };
            w.words[k] = value;
            w.valid |= 1u64 << k;
        }
        if depth < 2 {
            for k in 0..WORDS {
                if w.valid & (1u64 << k) == 0 { continue; }
                let value = w.words[k];
                let target = value & !7;
                if !valid(target) || seen.contains(&target) || read(target).is_none() { continue; }
                if queue.len() >= MAX_QUEUE { truncated = true; break; }
                let mut path = w.path.clone();
                path.push(w.from + k as u64 * 8);
                queue.push_back((format!("pointee of {:#x} raw={value:#x}", w.from + k as u64 * 8), target, depth + 1, path));
            }
        }
        out.push(w);
    }
    (out, truncated)
}

/// Optional numeric ranges are supplied by the diagnostic caller, not compiled
/// title-specific roots. Invalid/oversized ranges are reported and omitted.
fn extra_roots() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut bytes = 0u64;
    for item in std::env::var("DS_FAULT_MEMORY_RANGES").unwrap_or_default().split(',').filter(|x| !x.is_empty()) {
        let parse = || {
            let (a, n) = item.split_once(':')?;
            let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
            let (a, n) = (hex(a)?, hex(n)?);
            let end = a.checked_add(n)?;
            (n != 0 && n <= 65536 && bytes + n <= 65536 && guest(a) && guest(end - 1)).then_some((a, n))
        };
        let Some((a, n)) = parse() else { crate::error!("fault memory: ignored invalid/oversized configured range {item:?}"); continue };
        bytes += n;
        for off in (0..n).step_by(RADIUS as usize) {
            out.push((format!("configured range {item} +{off:#x}"), a + off));
        }
    }
    out
}

pub(super) fn report(rip: u64, pointers: [u64; 4], others: [u64; 12], cutoff: crate::write_history::Cutoff) {
    if std::env::var("DS_FAULT_POINTEES").ok().as_deref() != Some("1") { return; }
    let values = [others[0], pointers[0], others[1], others[2], pointers[2], pointers[1], others[3], pointers[3], others[4], others[5], others[6], others[7], others[8], others[9], others[10], others[11]];
    let mut all = extra_roots();
    let recipe_centers = recipe_roots(&values, rip);
    all.extend(recipe_centers.clone());
    all.extend(roots(&values));
    let (windows, truncated) = snapshot(all, MAX_WINDOWS, &guest, &read);
    crate::error!("fault memory BEGIN: {} windows; depth<=2 radius={RADIUS} bytes; truncated={truncated}; CPU observations after signal, other threads may still write; valid_mask marks readable words, other zeros are NOT data", windows.len());
    let mut matched = HashSet::new();
    let suspicious: HashSet<_> = values.into_iter().filter(|&v| v >= 1 << 32 && read(v).is_none()).collect();
    for w in windows {
        let mapping = crate::mem::MEM.try_lock().map(|m| format!("{:?}", m.find(w.center))).unwrap_or_else(|| "map lock busy".into());
        crate::error!("fault memory window {} center={:#x} from={:#x} depth={} path={:x?} valid_mask={:#018x} words={:x?}; mapping={mapping}; {}", w.label, w.center, w.from, w.depth, w.path, w.valid, w.words, crate::gpu::pagetable::fault_permission(w.center));
        for k in 0..WORDS {
            if w.valid & (1u64 << k) == 0 { continue; }
            let value = w.words[k];
            let at = w.from + k as u64 * 8;
            if !suspicious.contains(&value) || matched.len() >= 64 || !matched.insert(at) { continue; }
            let names: Vec<_> = NAMES.into_iter().zip(values).filter(|(_, v)| *v == value).map(|(n, _)| n).collect();
            crate::error!("fault memory register value {value:#x} ({names:?}) held at {at:#x}; observation match, NOT proven source; {}; writes before signal={:?}; file reads={:?}", crate::gpu::pagetable::fault_permission(at), crate::write_history::near_before(at, 8, cutoff), crate::platform::file_hooks::read_history(at));
        }
    }
    let centers: Vec<_> = matched.into_iter().chain(recipe_centers.into_iter().map(|(_, a)| a)).chain(values).collect();
    page_context(&centers);
    crate::error!("fault memory END: {truncated} truncation; CPU-recorded table flags are not a GPU readback or proof of object lifetime");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_levels_retain_a_bad_value_and_do_not_invent_unreadable_zeros() {
        let memory: std::collections::HashMap<u64, u64> = [(0x1100, 0x2200), (0x2200, 0), (0x229c & !7, 0x1234), (0x2210, 0x3300), (0x3300, 0), (0x3330, 0x3ff0000000000001)].into();
        let read = |a| memory.get(&a).copied();
        let (got, cut) = snapshot(vec![("root".into(), 0x1100)], 10, &|a| (0x1000..0x4000).contains(&a), &read);
        assert!(!cut);
        let leaf = got.iter().find(|w| w.center == 0x3300).unwrap();
        assert_eq!(leaf.depth, 2);
        let k = ((0x3330 - leaf.from) / 8) as usize;
        assert_ne!(leaf.valid & (1 << k), 0);
        assert_eq!(leaf.words[k], 0x3ff0000000000001);
        assert_eq!(leaf.valid.count_ones(), 2, "holes are explicitly unreadable, not zero data");
        let object = got.iter().find(|w| w.center == 0x2200).unwrap();
        assert_eq!(object.words[((0x2298 - object.from) / 8) as usize], 0x1234, "register+9c neighbourhood is retained");
    }
    #[test]
    fn indexed_candidates_include_an_unaligned_index_word() {
        let mut values = [0; 16]; values[5] = 0x10000; values[4] = 0x123;
        assert!(roots(&values).iter().any(|(_, a)| *a == 0x10246));
    }
    #[test]
    fn cycles_and_the_observation_budget_are_bounded() {
        let read = |a| match a { 0x1100 => Some(0x2200), 0x2200 => Some(0x1100), _ => None };
        let (got, cut) = snapshot(vec![("root".into(), 0x1100)], 1, &|a| a >= 0x1000 && a < 0x3000, &read);
        assert_eq!(got.len(), 1); assert!(cut);
    }
}


#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Expr {
    Reg(String), Constant(u64), Ref(String),
    Read { at: Box<Expr>, bytes: usize },
    Add([Box<Expr>; 2]), Mul([Box<Expr>; 2]), And([Box<Expr>; 2]), Shr([Box<Expr>; 2]),
    Eq([Box<Expr>; 2]), Ne([Box<Expr>; 2]),
    Guard { condition: Box<Expr>, value: Box<Expr> },
}
#[derive(serde::Deserialize)]
struct Recipe { name: String, value: Expr, #[serde(default)] root: bool, #[serde(default)] when: Option<Expr> }

/// A caller-supplied read-only expression can retain a structure that is reached
/// by indexing rather than by a pointer alone. No target layout is built in.
fn evaluate(expr: &Expr, regs: &[u64; 16], vars: &std::collections::HashMap<String, u64>, read: &mut dyn FnMut(u64, usize) -> Option<u64>, budget: &mut usize, depth: usize) -> Option<u64> {
    if *budget == 0 || depth > 32 { return None; }
    *budget -= 1;
    let mut child = |e: &Expr| evaluate(e, regs, vars, read, budget, depth + 1);
    match expr {
        Expr::Reg(n) => NAMES.iter().position(|x| *x == n.as_str()).map(|i| regs[i]),
        Expr::Constant(v) => Some(*v),
        Expr::Ref(n) => vars.get(n).copied(),
        Expr::Read { at, bytes } => {
            if !matches!(*bytes, 1 | 2 | 4 | 8) { return None; }
            let address = child(at)?;
            read(address, *bytes)
        }
        Expr::Guard { condition, value } => if child(condition)? != 0 { child(value) } else { None },
        Expr::Add(p) => child(&p[0])?.checked_add(child(&p[1])?),
        Expr::Mul(p) => child(&p[0])?.checked_mul(child(&p[1])?),
        Expr::And(p) => Some(child(&p[0])? & child(&p[1])?),
        Expr::Shr(p) => child(&p[0])?.checked_shr(u32::try_from(child(&p[1])?).ok()?),
        Expr::Eq(p) => Some((child(&p[0])? == child(&p[1])?) as u64),
        Expr::Ne(p) => Some((child(&p[0])? != child(&p[1])?) as u64),
    }
}

fn recipe_roots(regs: &[u64; 16], rip: u64) -> Vec<(String, u64)> {
    let Ok(path) = std::env::var("DS_FAULT_MEMORY_RECIPES") else { return Vec::new() };
    let recipes = (|| {
        use std::io::Read;
        let mut file = Vec::new();
        std::fs::File::open(&path).ok()?.take(65537).read_to_end(&mut file).ok()?;
        if file.len() > 65536 { return None; }
        let recipes: Vec<Recipe> = serde_json::from_slice(&file).ok()?;
        (recipes.len() <= 64).then_some(recipes)
    })();
    let Some(recipes) = recipes else { crate::error!("fault memory: invalid/oversized recipe file {path:?}"); return Vec::new() };
    let mut vars = std::collections::HashMap::from([("rip".to_owned(), rip)]);
    let mut roots = Vec::new();
    let mut budget = 2048;
    for r in recipes {
        let active = r.when.as_ref().is_none_or(|condition| evaluate(condition, regs, &vars, &mut |_,_| None, &mut budget, 0).is_some_and(|v| v != 0));
        if !active { crate::error!("fault memory recipe {:?}: condition false/unavailable", r.name); continue; }
        let value = evaluate(&r.value, regs, &vars, &mut |at, bytes| {
            if !guest(at) || !at.checked_add(bytes as u64 - 1).is_some_and(guest) { return None; }
            let mut raw = [0u8; 8];
            let n = unsafe { crate::platform::sys::read_memory(::platform::guestspace::host(at), raw.as_mut_ptr().cast(), bytes) };
            let result = (n == bytes as isize).then(|| u64::from_le_bytes(raw));
            crate::error!("fault memory recipe {:?} read {at:#x}+{bytes}: {result:#x?}", r.name);
            result
        }, &mut budget, 0);
        crate::error!("fault memory recipe {:?} value={value:#x?}; current CPU observation, not an execution trace", r.name);
        if let Some(value) = value {
            if r.root { roots.push((format!("recipe {}", r.name), value)); }
            vars.insert(r.name, value);
        }
    }
    roots
}

#[cfg(test)]
#[test]
fn indexed_recipes_propagate_missing_values_and_reject_the_absent_index() {
    let mut regs = [0; 16]; regs[5] = 0x10000; regs[4] = 3;
    let expr = r#"{"read":{"at":{"add":[{"reg":"rsi"},{"mul":[{"reg":"rdi"},{"constant":2}]}]},"bytes":2}}"#;
    let expr: Expr = serde_json::from_str(expr).unwrap();
    let vars = Default::default();
    assert_eq!(evaluate(&expr, &regs, &vars, &mut |a,n| (a==0x10006 && n==2).then_some(7), &mut 32, 0), Some(7));
    assert_eq!(evaluate(&expr, &regs, &vars, &mut |_,_| None, &mut 32, 0), None);
    let guarded: Expr = serde_json::from_str(r#"{"guard":{"condition":{"ne":[{"constant":65535},{"constant":65535}]},"value":{"constant":123}}}"#).unwrap();
    assert_eq!(evaluate(&guarded, &regs, &vars, &mut |_,_| panic!("absent index must not dereference anything"), &mut 32, 0), None);
    assert_eq!(evaluate(&expr, &regs, &vars, &mut |_,_| Some(7), &mut 0, 0), None);
}

/// Retain raw page surroundings for offline file/stride/boundary comparisons.
/// No guest copy, synchronization, or permission change is introduced.
fn page_starts(centers: &[u64], bytes: u64, limit: usize, valid: &dyn Fn(u64) -> bool) -> (Vec<u64>, bool) {
    let bytes = bytes.clamp(4096, 65536);
    let mut pages = Vec::new();
    let mut seen = HashSet::new();
    for &center in centers {
        if !valid(center) { continue; }
        let start = center.saturating_sub(bytes / 2) & !4095;
        let Some(end) = center.checked_add(bytes / 2) else { continue };
        for at in (start..end).step_by(4096) {
            if !valid(at) || !seen.insert(at) { continue; }
            if pages.len() == limit { return (pages, true); }
            pages.push(at);
        }
    }
    (pages, false)
}

fn page_context(centers: &[u64]) {
    let bytes = std::env::var("DS_FAULT_PAGE_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let (pages, truncated) = page_starts(centers, bytes, 512, &guest);
    crate::error!("fault pages BEGIN: {} pages, requested centered bytes={bytes}, cap=2MiB, truncated={truncated}; recovery-thread CPU observations, not allocation lifetime proof", pages.len());
    for at in pages {
        let mapping = crate::mem::MEM.try_lock().map(|m| format!("{:?}", m.find(at))).unwrap_or_else(|| "map lock busy".into());
        crate::error!("fault page {at:#x}: mapping={mapping}; {}; file reads={:?}; recent mapping notes={:?}", crate::gpu::pagetable::fault_permission(at), crate::platform::file_hooks::read_history(at), crate::mem::unmaps_covering(at));
        for offset in (0..4096).step_by(256) {
            let from = at + offset;
            let mut words = [0u64; 32];
            let mut valid = 0u32;
            for (i, word) in words.iter_mut().enumerate() {
                if let Some(v) = read(from + i as u64 * 8) { *word = v; valid |= 1 << i; }
            }
            crate::error!("fault page words from={from:#x} valid_mask={valid:#010x} words={words:x?}");
        }
    }
    crate::error!("fault pages END: unreadable words are holes, not zero bytes; truncated={truncated}");
}

#[cfg(test)]
#[test]
fn page_surroundings_cross_boundaries_and_respect_the_global_budget() {
    let (pages, cut) = page_starts(&[0x3010, 0x3018], 4096, 8, &|a| a >= 0x1000 && a < 0x10000);
    assert_eq!(pages, [0x2000, 0x3000]); assert!(!cut);
    let (pages, cut) = page_starts(&[0x8000, 0x9000], 65536, 3, &|a| a < 0x20000);
    assert_eq!(pages.len(), 3); assert!(cut);
}
