//! The shader versions draws and dispatches really ran, or asked for without the memory to build them (`shader-used.txt` beside the shader
//! lists). The lists' own lines name versions that were MADE: at a use, but also ahead of one or
//! as another form that never came to be needed. A list for other players must hold only these.
//!
//! One line a version, once for all sessions, `U <hash of the rest> <line>`: the line as
//! `shader-specs.txt` has it (`K` or `W` of a compute version, `G` of a graphics pipeline), so whole or
//! partial groups, one format or any, batched or not are all said. The first use of a pipeline in a
//! session only leaves references here (`pipeuse::note_with`); the text is made by the thread that
//! writes the uses, every 10 s, and at the session's end.
//!
//! A pipeline whose version the lists cannot say is named in the log with its key and the reason.
//!
//! `DS_USED_VERSIONS=0`: none recorded.

use super::*;
use std::collections::HashSet;
use std::io::Write;

type Tr = std::sync::Arc<super::super::shaders::Translated>;

enum Use {
    Compute(Tr),
    Graphics { vs: Tr, vs_addr: u64, ps: Option<Tr>, state: Box<crate::gpu::exec::GfxState> },
}

static USES: Mutex<Vec<(u64, Use)>> = Mutex::new(Vec::new());
/// Pipelines first used this session, and those of them without a line.
static COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// The hashes of the lines the file has. Held while uses are written.
static KNOWN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_USED_VERSIONS").ok().as_deref() != Some("0"))
}

/// A dispatch ran the pipeline `key` of `tr`, for the first time this session.
#[cold]
pub(crate) fn compute(key: u64, tr: &Tr) {
    if on() {
        USES.lock().push((key, Use::Compute(tr.clone())));
    }
}

/// A dispatch asked for the pipeline `key` of `tr`, and its build was put off for want of memory: the
/// next preparation, with more of it free, may make it (`compbench::note_proven`). Said once a session.
/// (Without a line it was put off there too, as a guess too large to make: Ghost of Yotei, 2026-12-30.)
#[cold]
pub(crate) fn wanted(key: u64, tr: &Tr) {
    static SAID: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    if SAID.lock().get_or_insert_default().insert(key) {
        compute(key, tr);
    }
}

/// A draw ran the pipeline `key` of these stages, for the first time this session.
#[cold]
pub(crate) fn graphics(key: u64, vs: (&Tr, u64), ps: Option<&Tr>, state: crate::gpu::exec::GfxState) {
    if on() {
        USES.lock().push((key, Use::Graphics { vs: vs.0.clone(), vs_addr: vs.1, ps: ps.cloned(), state: Box::new(state) }));
    }
}

/// The version's line in the shader lists, else why it has none.
fn text(u: &Use) -> Result<String, &'static str> {
    match u {
        Use::Compute(tr) => {
            let (h, sh, waits) = kept_compute(tr)?;
            Ok(exact_line(h, sh, waits, &tr.spec))
        }
        Use::Graphics { vs, vs_addr, ps, state } => gfx_recipe((vs, *vs_addr), ps.as_deref(), state).map(|(r, _)| format_gfx(&r)),
    }
}

fn row(line: &str) -> (u64, String) {
    let line = line.trim_end();
    let h = fnv64(line.as_bytes());
    (h, format!("U {h:016x} {line}\n"))
}

/// The hashes of `text`'s whole lines.
fn known(text: &str) -> HashSet<u64> {
    text.lines()
        .filter_map(|l| {
            let (h, line) = l.strip_prefix("U ")?.split_once(' ')?;
            let h = u64::from_str_radix(h, 16).ok()?;
            (fnv64(line.as_bytes()) == h).then_some(h)
        })
        .collect()
}

/// The compute versions `text`'s whole lines name, by code hash: of a program found waiting for
/// data (a `W` line) those of that form alone, as the store's loading takes them, and whether they are.
pub(super) fn told(text: &str) -> std::collections::HashMap<u64, (bool, Vec<Seen>)> {
    let mut out: std::collections::HashMap<u64, (bool, Vec<Seen>)> = Default::default();
    for l in text.lines() {
        let Some((h, line)) = l.strip_prefix("U ").and_then(|l| l.split_once(' ')) else { continue };
        if u64::from_str_radix(h, 16).ok() != Some(fnv64(line.as_bytes())) {
            continue;
        }
        let waits = line.starts_with("W ");
        let Some(rest) = line.strip_prefix("K ").or_else(|| line.strip_prefix("W ")) else { continue };
        let Some(Ok((h, _, spec))) = parse_exact(rest) else { continue };
        if !local_ok(spec.cs_local_size) || !crate::gpu::tablelearn::serves_here(spec.learn, spec.stage) || waits && !crate::gpu::shaders::known_waiters() {
            continue;
        }
        let e = out.entry(h).or_default();
        if waits != e.0 {
            if !waits {
                continue;
            }
            *e = (true, Vec::new());
        }
        let s = Seen::told(&spec);
        if !e.1.contains(&s) {
            e.1.push(s);
        }
    }
    out
}

/// Full used compute specs by program and data mode, including memory-deferred requests.
/// Reconstructing them from Seen loses native-key fields and admits unused siblings.
pub(super) fn told_specs(text:&str)->HashMap<u64,(bool,Vec<Spec>)> {
    let mut out:HashMap<u64,(bool,Vec<Spec>)>=HashMap::new();
    for line in text.lines() {
        let Some((sum,body))=line.strip_prefix("U ").and_then(|l|l.split_once(' ')) else {continue};
        if u64::from_str_radix(sum,16).ok()!=Some(fnv64(body.as_bytes())) {continue;}
        let waits=body.starts_with("W ");
        let Some(rest)=body.strip_prefix("K ").or_else(||body.strip_prefix("W ")) else {continue};
        let Some(Ok((h,_,spec)))=parse_exact(rest) else {continue};
        if spec.stage!=rdna::translate::Stage::Compute||!local_ok(spec.cs_local_size)||!crate::gpu::tablelearn::serves_here(spec.learn,spec.stage)||waits&&!crate::gpu::shaders::known_waiters(){continue;}
        let entry=out.entry(h).or_default();
        if waits!=entry.0 {
            if !waits {continue;}
            *entry=(true,Vec::new());
        }
        if !entry.1.contains(&spec) {entry.1.push(spec);}
    }
    out
}

/// The compute versions `text`'s whole lines name, each as it ran: (code hash, `spec_hash_of`).
pub(super) fn told_exact(text: &str) -> HashSet<(u64, u64)> {
    text.lines()
        .filter_map(|l| {
            let (h, line) = l.strip_prefix("U ")?.split_once(' ')?;
            let rest = line.strip_prefix("K ").or_else(|| line.strip_prefix("W "))?;
            if u64::from_str_radix(h, 16).ok()? != fnv64(line.as_bytes()) {
                return None;
            }
            let (h, _, spec) = parse_exact(rest)?.ok()?;
            Some((h, spec_hash_of(&spec)))
        })
        .collect()
}

/// The graphics pipelines `text`'s whole lines name, of this build's preparation rules.
pub(super) fn told_graphics(text: &str) -> HashSet<GfxRecipe> {
    text.lines()
        .filter_map(|l| {
            let (h, line) = l.strip_prefix("U ")?.split_once(' ')?;
            let rest = line.strip_prefix("G ")?;
            if u64::from_str_radix(h, 16).ok()? != fnv64(line.as_bytes()) || gfx_rules(line).is_some_and(|n| n != crate::gpu::compbench::PREPARATION_RULES) {
                return None;
            }
            parse_gfx(rest)
        })
        .collect()
}

/// Appends the versions first used since the last call.
pub(crate) fn flush() {
    if !on() {
        return;
    }
    let Some(path) = store_dir().map(|d| d.join("shader-used.txt")) else { return };
    let mut have = KNOWN.lock();
    let uses = std::mem::take(&mut *USES.lock());
    if uses.is_empty() {
        return;
    }
    let mut lines = Vec::new();
    for (key, u) in &uses {
        match text(u) {
            Ok(line) => lines.push(line),
            Err(why) => {
                COUNTS[1].fetch_add(1, Ordering::Relaxed);
                let kind = if matches!(u, Use::Compute(_)) { "compute" } else { "graphics" };
                crate::info!("gpu: used {kind} pipeline {key:016x} is not in the list of used versions: {why}");
            }
        }
    }
    COUNTS[0].fetch_add(uses.len() as u64, Ordering::Relaxed);
    write(&path, &mut have, lines.into_iter());
}

/// Status line part.
pub(crate) fn line() -> String {
    let [used, without] = [0, 1].map(|i| COUNTS[i].load(Ordering::Relaxed));
    let lines = KNOWN.try_lock().and_then(|k| k.as_ref().map(HashSet::len));
    format!("used shader versions: {used} pipelines first used this session, {without} of them without a line; {} lines in all", lines.map_or("?".into(), |n| n.to_string()))
}

fn write(path: &std::path::Path, have: &mut Option<HashSet<u64>>, lines: impl Iterator<Item = String>) {
    let mut out = String::new();
    let have = have.get_or_insert_with(|| {
        let old = std::fs::read_to_string(path).unwrap_or_default();
        if !old.is_empty() && !old.ends_with('\n') {
            out.push('\n'); // (A line a power loss cut short: the next begins anew.)
        }
        known(&old)
    });
    let mut added = Vec::new();
    for line in lines {
        let (h, r) = row(&line);
        if have.insert(h) {
            added.push(h);
            out.push_str(&r);
        }
    }
    if added.is_empty() {
        return;
    }
    if let Err(e) = std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(out.as_bytes())) {
        // (Not known then: another session records them.)
        added.iter().for_each(|h| { have.remove(h); });
        crate::warn!("gpu: used shader versions not stored in {} ({e})", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_used_specs_preserve_each_native_version_and_reject_cut_rows() {
        let plain=Spec {batched:true,partial:true,cs_rsrc2:16,..Spec::compute([8,8,1])};
        let measuring=Spec {lod_stats:true,..plain.clone()};
        let line=|s:&Spec|row(&exact_line(71,spec_hash_of(s),false,s)).1;
        let both=line(&plain)+&line(&measuring);
        let loaded=told_specs(&both);
        assert_eq!(loaded[&71],(false,vec![plain,measuring]));
        let cut=&both[..both.len()-9];
        assert_eq!(told_specs(cut)[&71].1.len(),1);
        let mut damaged=both.into_bytes();
        damaged[2]=if damaged[2]==b'0' {b'1'} else {b'0'};
        assert_eq!(told_specs(std::str::from_utf8(&damaged).unwrap())[&71].1.len(),1);
    }
    #[test]
    fn a_used_version_stands_for_itself_and_outlives_the_lists_waiting_form() {
        let spec = rdna::translate::Spec { batched: true, partial: true, cs_rsrc2: 16, ..rdna::translate::Spec::compute([8, 8, 1]) };
        let line = |h: u64, waits: bool| row(&exact_line(h, spec_hash_of(&spec), waits, &spec)).1;
        // The first of these programs ran in the waiting form, the second did not.
        let (w, k) = (0x5eed_0000_0000_0001, 0x5eed_0000_0000_0002);
        let used = told(&(line(w, false) + &line(w, true) + &line(k, false)));
        let one = vec![Seen::told(&spec)];
        assert!(used[&w] == (true, one.clone()) && used[&k] == (false, one.clone()));
        assert!(used_or(used.get(&k), false, Vec::new()) == (one, true), "not the unbatched and whole forms too");
        let made_too = |spec: &rdna::translate::Spec| Seen { rsrc2: 32, ..Seen::told(spec) };
        let made = vec![made_too(&spec)];
        assert!(used_or(used.get(&k), true, made.clone()) == (Vec::new(), false), "the other form's are not this one's");
        assert!(used_or(None, false, made.clone()) == (Vec::new(), false), "made is not used");
        load();
        USED.lock().get_or_insert_with(Default::default).extend(used);
        USED_SPECS.lock().get_or_insert_with(Default::default).extend(told_specs(&(line(w,false)+&line(w,true)+&line(k,false))));
        // Made-only siblings are not background work, including an unknown program.
        let both = [made_too(&spec), Seen::told(&spec)];
        assert!(used_first(k, both.to_vec()) == vec![(both[1].clone(), true)]);
        assert!(used_first(k + 1, both.to_vec()).is_empty());
        // The list says that both wait: what was used in that form stays, the other goes.
        let sh=spec_hash_of(&spec);
        EXACT.lock().get_or_insert_with(Default::default).extend([
            ((w,exact_id(sh,false)),spec.clone()),((w,exact_id(sh,true)),spec.clone()),((k,exact_id(sh,false)),spec.clone())]);
        forget_plain(w);
        forget_plain(k);
        let left = USED.lock().as_ref().map(|m| (m.contains_key(&w), m.contains_key(&k)));
        assert_eq!(left, Some((true, false)));
        assert_eq!(USED_SPECS.lock().as_ref().map(|m|(m.contains_key(&w),m.contains_key(&k))),Some((true,false)));
        USED.lock().as_mut().unwrap().remove(&w);
        USED_SPECS.lock().as_mut().unwrap().remove(&w);
        let mut exact=EXACT.lock();let exact=exact.as_mut().unwrap();
        assert!(exact.contains_key(&(w,exact_id(sh,true))));
        assert!(!exact.contains_key(&(w,exact_id(sh,false)))&&!exact.contains_key(&(k,exact_id(sh,false))));
        exact.remove(&(w,exact_id(sh,true)));
    }

    /// A version is known as used by exactly what it is; its neighbour of another form, or a cut line, is not.
    #[test]
    fn a_used_version_is_told_exactly() {
        let spec = rdna::translate::Spec { batched: true, partial: true, cs_rsrc2: 16, ..rdna::translate::Spec::compute([8, 8, 1]) };
        let other = rdna::translate::Spec { batched: false, ..spec.clone() };
        let line = row(&exact_line(0x5eed_0000_0000_0003, spec_hash_of(&spec), false, &spec)).1;
        let used = told_exact(&line);
        assert!(used.contains(&(0x5eed_0000_0000_0003, spec_hash_of(&spec))));
        assert!(!used.contains(&(0x5eed_0000_0000_0003, spec_hash_of(&other))));
        assert!(told_exact(&line[..line.len() - 3]).is_empty());
    }

    #[test]
    fn a_version_is_recorded_once_and_a_cut_line_does_not_count() {
        let dir = std::env::temp_dir().join(format!("prism5-used-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("shader-used.txt");
        let mut have = None;
        write(&p, &mut have, ["K a\n", "K b\n", "K a\n"].into_iter().map(String::from));
        write(&p, &mut have, ["K b\n"].into_iter().map(String::from));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), row("K a").1 + &row("K b").1);
        // The next session: the second line was cut, so it is recorded again, on a line of its own.
        let whole = std::fs::read_to_string(&p).unwrap();
        std::fs::write(&p, &whole[..whole.len() - 2]).unwrap();
        write(&p, &mut None, ["K a\n", "K b\n"].into_iter().map(String::from));
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.ends_with(&format!("\n{}", row("K b").1)));
        assert_eq!(known(&text).len(), 2);
        assert_eq!(text.matches(&row("K a").1).count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
