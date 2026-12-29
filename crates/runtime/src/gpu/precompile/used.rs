//! The shader versions draws and dispatches really ran (`shader-used.txt` beside the shader
//! lists). The lists' own lines name versions that were MADE: at a use, but also ahead of one or
//! as another form that never came to be needed. A list for other players must hold only these.
//!
//! One line a version, once for all sessions, `U <hash of the rest> <line>`: the line as
//! `shader-specs.txt` has it (`K` of a compute version, `G` of a graphics pipeline), so whole or
//! partial groups, one format or any, batched or not are all said. The first use of a pipeline in a
//! session only leaves references here (`pipeuse::note_with`); the text is made by the thread that
//! writes the uses, every 10 s, and at the session's end.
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

static USES: Mutex<Vec<Use>> = Mutex::new(Vec::new());
/// The hashes of the lines the file has. Held while uses are written.
static KNOWN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_USED_VERSIONS").ok().as_deref() != Some("0"))
}

/// A dispatch ran the pipeline of `tr`, for the first time this session.
#[cold]
pub(crate) fn compute(tr: &Tr) {
    if on() {
        USES.lock().push(Use::Compute(tr.clone()));
    }
}

/// A draw ran the pipeline of these stages, for the first time this session.
#[cold]
pub(crate) fn graphics(vs: (&Tr, u64), ps: Option<&Tr>, state: crate::gpu::exec::GfxState) {
    if on() {
        USES.lock().push(Use::Graphics { vs: vs.0.clone(), vs_addr: vs.1, ps: ps.cloned(), state: Box::new(state) });
    }
}

/// The version's line in the shader lists; None: a diagnosis's, or one the lists cannot say.
fn text(u: &Use) -> Option<String> {
    match u {
        Use::Compute(tr) => {
            let (h, sh) = kept_compute(tr)?;
            Some(exact_line(h, sh, &tr.spec))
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
    write(&path, &mut have, uses.iter().filter_map(text));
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
