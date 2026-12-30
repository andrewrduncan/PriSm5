//! Per-title patches of the translation: what a title's code needs that the translator can't
//! see for itself, where x86 and arm64 differ. The `cpu.patches` of each title's pack
//! (`crates/title-packs/packs/<first title ID>/`; built in, so the translator's key covers them), applied while
//! the title's modules are translated. They don't change what the title does, only how its
//! code runs here:
//!
//! - `relaxed`: code whose memory accesses need not keep x86's order (data only its own thread
//!   uses): plain loads and stores instead of ordered ones, no barriers. x86 orders every
//!   access for free; arm64 pays for it.
//! - `spin-idle`, `spin-work`: a wait loop that polls for work (on a console the title has its
//!   cores to itself; here it shares them): `spin-idle` where a look found nothing, `spin-work`
//!   where it found some. The runtime backs a thread off (sleeps it) after a streak of idle
//!   looks, and ends the streak at work.
//! - `hook`: a runtime function (`handler`, by name: the runtime's table of them) called with
//!   the title's 16 general registers, which it may change, before the instruction at `at`.
//!   Not its flags: the translator computes only the flags later code reads, so a handler would
//!   see stale ones (the call saves and restores them around it). For settings
//!   the player chooses that the title has no way to take (its render size: a port's Render
//!   Scale), never to change what the title does.
//!
//! The format, line by line (`#` starts a comment):
//!
//! ```text
//! title Demon's Souls
//! ids PPSA01341 PPSA01342
//!
//! [job workers: a failed take]          (a patch: its name)
//! module eboot.bin                      (the module's file name)
//! kind spin-idle
//! at 0x83bf2e                           (module offset; `relaxed` also takes `end`)
//! expect 5 0x0123456789abcdef           (the length and FNV-1a hash of the bytes at `at`)
//! why the take passed every queue without finding a job
//! ```
//!
//! Every patch checks the title's bytes (`expect`, `recomp patches` prints them): another
//! version of the title is left alone, the mismatch reported.

use crate::image::Image;
use std::collections::HashMap;


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Relaxed,
    SpinIdle,
    SpinWork,
    Hook,
}

impl Kind {
    fn parse(s: &str) -> Option<Kind> {
        Some(match s {
            "relaxed" => Kind::Relaxed,
            "spin-idle" => Kind::SpinIdle,
            "spin-work" => Kind::SpinWork,
            "hook" => Kind::Hook,
            _ => return None,
        })
    }
}

/// The events a patch's call gives the runtime (`Cpu::patch`'s second argument, its low byte;
/// the patch's index in its title above it).
pub mod event {
    pub const IDLE: u64 = 1;
    pub const WORK: u64 = 2;
    /// A `hook`: the runtime calls the patch's handler.
    pub const HOOK: u64 = 3;
    /// Unreal's memory range ([`super::UNREAL`]) was just loaded: its start is in the register
    /// whose number is above this byte.
    pub const UNREAL_RANGE: u64 = 4;
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub name: String,
    pub module: String,
    pub kind: Kind,
    pub at: u64,
    /// `relaxed`'s end (exclusive); `at + 1` for the others.
    pub end: u64,
    /// The length and FNV-1a hash of the module's bytes at `at`.
    pub expect: (u64, u64),
    pub why: String,
    /// A `hook`'s runtime function.
    pub handler: Option<String>,
    /// Its line in the file.
    pub line: usize,
}

#[derive(Clone, Debug)]
pub struct Title {
    pub file: String,
    pub name: String,
    pub ids: Vec<String>,
    pub patches: Vec<Patch>,
}

pub fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

fn number(s: &str) -> Option<u64> {
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(&h.replace('_', ""), 16).ok(),
        None => s.replace('_', "").parse().ok(),
    }
}

/// A title file.
pub fn parse(file: &str, text: &str) -> Result<Title, String> {
    let mut t = Title { file: file.into(), name: String::new(), ids: Vec::new(), patches: Vec::new() };
    // (The patch being read: its fields so far.)
    let mut cur: Option<(usize, String, HashMap<String, String>)> = None;
    let finish = |t: &mut Title, cur: Option<(usize, String, HashMap<String, String>)>| -> Result<(), String> {
        let Some((line, name, f)) = cur else { return Ok(()) };
        let err = |m: &str| format!("{file}:{line}: [{name}]: {m}");
        let get = |k: &str| f.get(k).ok_or_else(|| err(&format!("no `{k}`")));
        let kind = Kind::parse(get("kind")?).ok_or_else(|| err("unknown `kind`"))?;
        let at = number(get("at")?).ok_or_else(|| err("`at` is not a number"))?;
        let end = match (kind, f.get("end")) {
            (Kind::Relaxed, Some(e)) => number(e).filter(|&e| e > at).ok_or_else(|| err("`end` is not a number past `at`"))?,
            (Kind::Relaxed, None) => return Err(err("`relaxed` needs `end`")),
            (_, Some(_)) => return Err(err("only `relaxed` takes `end`")),
            (_, None) => at.checked_add(1).ok_or_else(|| err("`at` is past the address space"))?,
        };
        let e: Vec<&str> = get("expect")?.split_whitespace().collect();
        let expect = match e[..] {
            [n, h] => (number(n).filter(|&n| n > 0).ok_or_else(|| err("bad `expect` length"))?, number(h).ok_or_else(|| err("bad `expect` hash"))?),
            _ => return Err(err("`expect` is a length and a hash")),
        };
        if at.checked_add(expect.0).is_none() {
            return Err(err("`expect` runs past the address space"));
        }
        // (A relaxed range's bytes are all checked: a version that changed any of them keeps
        // its order.)
        if kind == Kind::Relaxed && expect.0 != end - at {
            return Err(err(&format!("a `relaxed` range's `expect` covers all of it: length {}", end - at)));
        }
        let (why, module) = (get("why")?.clone(), get("module")?.clone());
        let handler = match (kind, f.get("handler")) {
            (Kind::Hook, Some(h)) => Some(h.clone()),
            (Kind::Hook, None) => return Err(err("`hook` needs `handler`")),
            (_, Some(_)) => return Err(err("only `hook` takes `handler`")),
            (_, None) => None,
        };
        t.patches.push(Patch { name: name.clone(), module, kind, at, end, expect, why, handler, line });
        Ok(())
    };
    for (n, raw) in text.lines().enumerate() {
        let line = n + 1;
        let l = raw.split_once('#').map_or(raw, |(a, _)| a).trim();
        if l.is_empty() {
            continue;
        }
        if let Some(name) = l.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            finish(&mut t, cur.take())?;
            cur = Some((line, name.trim().into(), HashMap::new()));
            continue;
        }
        let (k, v) = l.split_once(char::is_whitespace).map(|(k, v)| (k, v.trim())).ok_or_else(|| format!("{file}:{line}: `{l}`: a key and a value"))?;
        match &mut cur {
            None => match k {
                "title" => t.name = v.into(),
                "ids" => t.ids = v.split_whitespace().map(String::from).collect(),
                _ => return Err(format!("{file}:{line}: `{k}` before the first patch")),
            },
            Some((_, _, f)) => {
                if !matches!(k, "module" | "kind" | "at" | "end" | "expect" | "why" | "handler") {
                    return Err(format!("{file}:{line}: unknown key `{k}`"));
                }
                if f.insert(k.into(), v.into()).is_some() {
                    return Err(format!("{file}:{line}: `{k}` twice"));
                }
            }
        }
    }
    finish(&mut t, cur)?;
    if t.ids.is_empty() {
        return Err(format!("{file}: no `ids`"));
    }
    let mut names = std::collections::HashSet::new();
    if let Some(p) = t.patches.iter().find(|p| !names.insert(&p.name)) {
        return Err(format!("{file}:{}: a second patch named [{}]", p.line, p.name));
    }
    Ok(t)
}

/// Every built-in title file.
pub fn titles() -> Vec<Result<Title, String>> {
    title_packs::named("cpu.patches").map(|f| parse(&format!("{}/{}", f.pack, f.name), f.text)).collect()
}

/// The patches of the title with this ID (none: the title has none, or its file doesn't read,
/// which the tests rule out).
pub fn for_title(id: &str) -> Option<Title> {
    titles().into_iter().flatten().find(|t| t.ids.iter().any(|i| i == id))
}

/// What the translator applies to one module: the patches of its title for it whose bytes are
/// there.
#[derive(Clone, Default, Debug)]
pub struct Applied {
    relaxed: Vec<(u64, u64)>,
    points: HashMap<u64, u64>,
}

/// The range of addresses Unreal places a title's memory in, built into its code: its first
/// address and its end.
pub const UNREAL: (u64, u64) = (0x10_0000_0000, 0x8F_C000_0000);

/// Where `code` loads both ends of [`UNREAL`], each as the 64-bit number itself (`mov r64, imm64`)
/// and within a few instructions of each other: (the offset after its start is loaded, the
/// register it is in).
fn unreal_ranges(code: &[u8]) -> Vec<(usize, u8)> {
    const NEAR: usize = 64;
    let load = |at: usize, value: u64| -> Option<u8> {
        let b = code.get(at..at + 10)?;
        (b[0] & 0xfe == 0x48 && b[1] & 0xf8 == 0xb8 && b[2..] == value.to_le_bytes()).then(|| (b[0] & 1) << 3 | (b[1] & 7))
    };
    // (By the end's bytes, which are rare: every byte of the code is looked at once.)
    let end = UNREAL.1.to_le_bytes();
    let mut out = Vec::new();
    for at in code.windows(8).enumerate().filter(|(k, w)| *k >= 2 && w[3] == end[3] && **w == end).map(|(k, _)| k - 2).filter(|&k| load(k, UNREAL.1).is_some()) {
        let from = at.saturating_sub(NEAR);
        if let Some(found) = (from..at + NEAR).filter_map(|k| Some((k + 10, load(k, UNREAL.0)?))).min_by_key(|f| (f.0 - 10).abs_diff(at)) {
            if !out.contains(&found) {
                out.push(found);
            }
        }
    }
    out
}

impl Applied {
    /// A call wherever the module loads Unreal's memory range, whichever title it is of: the
    /// host may hold part of it. A line for each, as [`Self::for_module`]'s.
    pub fn find_unreal_ranges(&mut self, file: &str, img: &Image) -> Vec<String> {
        let (s, e) = (img.code.0 as usize, (img.code.1 as usize).min(img.bytes.len()));
        let mut report = Vec::new();
        for (at, reg) in img.bytes.get(s..e).map(unreal_ranges).unwrap_or_default() {
            let at = (s + at) as u64;
            if let std::collections::hash_map::Entry::Vacant(v) = self.points.entry(at) {
                v.insert(event::UNREAL_RANGE | (reg as u64) << 8);
                report.push(format!("Unreal's memory range is loaded at {file}+{at:#x}"));
            }
        }
        report
    }

    /// `title`'s patches for the module `file` (its file name) whose bytes `img` has, and a
    /// line for each: applied, or why not.
    pub fn for_module(title: &Title, file: &str, img: &Image) -> (Applied, Vec<String>) {
        let mut a = Applied::default();
        let mut report = Vec::new();
        for (k, p) in title.patches.iter().enumerate().filter(|(_, p)| p.module == file) {
            let bytes = img.bytes.get(p.at as usize..p.at.saturating_add(p.expect.0) as usize);
            if bytes.map(fnv1a) != Some(p.expect.1) {
                report.push(format!("patch [{}] ({}:{}): other bytes at {file}+{:#x} (another version of the title?): not applied", p.name, title.file, p.line, p.at));
                continue;
            }
            if p.at < img.code.0 || p.end > img.code.1 {
                report.push(format!("patch [{}] ({}:{}): {file}+{:#x} is not in its code: not applied", p.name, title.file, p.line, p.at));
                continue;
            }
            if p.kind != Kind::Relaxed && a.points.contains_key(&p.at) {
                report.push(format!("patch [{}] ({}:{}): another patch's call is at {file}+{:#x}: not applied", p.name, title.file, p.line, p.at));
                continue;
            }
            if p.kind == Kind::Relaxed && a.relaxed.iter().any(|r| p.at < r.1 && r.0 < p.end) {
                report.push(format!("patch [{}] ({}:{}): overlaps another relaxed range in {file}: not applied", p.name, title.file, p.line));
                continue;
            }
            match p.kind {
                Kind::Relaxed => a.relaxed.push((p.at, p.end)),
                Kind::SpinIdle => _ = a.points.insert(p.at, event::IDLE | (k as u64) << 8),
                Kind::SpinWork => _ = a.points.insert(p.at, event::WORK | (k as u64) << 8),
                Kind::Hook => _ = a.points.insert(p.at, event::HOOK | (k as u64) << 8),
            }
            report.push(format!("patch [{}] at {file}+{:#x} ({:?}): {}", p.name, p.at, p.kind, p.why));
        }
        a.relaxed.sort_unstable();
        (a, report)
    }

    pub fn is_empty(&self) -> bool {
        self.relaxed.is_empty() && self.points.is_empty()
    }

    /// The instruction at `ip` is in `relaxed` code. (The ranges don't overlap: `for_module`.)
    pub fn relaxed(&self, ip: u64) -> bool {
        let k = self.relaxed.partition_point(|r| r.0 <= ip);
        k > 0 && ip < self.relaxed[k - 1].1
    }

    /// The call to make before the instruction at `ip` (`Cpu::patch`'s argument), if any.
    pub fn call(&self, ip: u64) -> Option<u64> {
        self.points.get(&ip).copied()
    }

    /// The addresses of the calls.
    pub fn call_sites(&self) -> impl Iterator<Item = u64> + '_ {
        self.points.keys().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreals_range_is_found_by_its_two_ends() {
        let mov = |rex: u8, op: u8, v: u64| [&[rex, op][..], &v.to_le_bytes()].concat();
        let (start, end) = UNREAL;
        // mov rsi, start; mov rdx, end (a page allocator's making)
        let a = [vec![0x90; 5], mov(0x48, 0xbe, start), mov(0x48, 0xba, end), vec![0x90; 200]].concat();
        assert_eq!(unreal_ranges(&a), [(15, 6)]);
        // mov rcx, end; shr rax, 30; mov r8, start (its constants, the end first)
        let b = [mov(0x48, 0xb9, end), vec![0x48, 0xc1, 0xe8, 0x1e], mov(0x49, 0xb8, start), vec![0x90; 200]].concat();
        assert_eq!(unreal_ranges(&b), [(24, 8)]);
        assert_eq!(unreal_ranges(&[a, b].concat()).len(), 2);
        // Either alone, or far apart: something else's.
        assert!(unreal_ranges(&mov(0x48, 0xbe, start)).is_empty());
        assert!(unreal_ranges(&mov(0x48, 0xba, end)).is_empty());
        assert!(unreal_ranges(&[mov(0x48, 0xbe, start), vec![0x90; 100], mov(0x48, 0xba, end)].concat()).is_empty());
    }

    #[test]
    fn every_title_file_reads() {
        let mut ids = std::collections::HashSet::new();
        for t in titles() {
            let t = t.unwrap();
            for i in &t.ids {
                assert!(ids.insert(i.clone()), "{}: title ID {i} in two files", t.file);
            }
            assert!(t.file.starts_with(&t.ids[0]), "{}: named by its first ID, {}", t.file, t.ids[0]);
        }
    }

    #[test]
    fn a_file_reads() {
        let t = parse(
            "T.patches",
            "title T\nids PPSA0 PPSA1\n\n[a] # c\nmodule eboot.bin\nkind relaxed\nat 0x10\nend 0x20\nexpect 16 0x5\nwhy w\n[b]\nmodule eboot.bin\nkind spin-idle\nat 16\nexpect 1 5\nwhy x\n",
        )
        .unwrap();
        assert_eq!(t.ids, ["PPSA0", "PPSA1"]);
        assert_eq!((t.patches[0].kind, t.patches[0].at, t.patches[0].end, t.patches[0].expect), (Kind::Relaxed, 0x10, 0x20, (16, 5)));
        assert_eq!((t.patches[1].kind, t.patches[1].end), (Kind::SpinIdle, 17));
        assert!(parse("T", "ids A\n[a]\nmodule m\nkind relaxed\nat 1\nexpect 1 1\nwhy w\n").is_err(), "relaxed without end");
        assert!(parse("T", "ids A\n[a]\nmodule m\nkind spin\nat 1\nexpect 1 1\nwhy w\n").is_err(), "unknown kind");
        assert!(parse("T", "ids A\n[a]\nmodule m\nkind spin-idle\nat 1\nwhy w\n").is_err(), "no expect");
    }

    #[test]
    fn bad_patches_are_refused() {
        let one = |body: &str| parse("T.patches", &format!("title T\nids PPSA0\n[a]\nmodule m\nwhy w\n{body}"));
        assert!(one("kind relaxed\nat 0x100\nend 0x200\nexpect 1 5").is_err(), "a relaxed range checked by one byte");
        assert!(one("kind spin-idle\nat 0xffffffffffffffff\nexpect 1 5").is_err(), "at + 1 overflows");
        assert!(one("kind spin-idle\nat 0x10\nexpect 0xffffffffffffffff 5").is_err(), "expect overflows");
        assert!(one("kind relaxed\nat 0x100\nend 0x200\nexpect 256 5").is_ok());
    }

    #[test]
    fn ranges_and_points() {
        let a = Applied { relaxed: vec![(0x10, 0x20), (0x30, 0x40)], points: HashMap::from([(0x50, 1)]) };
        assert!(!a.relaxed(0xf) && a.relaxed(0x10) && a.relaxed(0x1f) && !a.relaxed(0x20) && a.relaxed(0x35) && !a.relaxed(0x40));
        assert_eq!((a.call(0x50), a.call(0x51)), (Some(1), None));
    }
}
