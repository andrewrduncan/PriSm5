//! Per-title packs: one folder per title in `packs/`, named by its first title ID, holding what
//! the Mac side needs to run that title well that it can't see for itself
//! (docs/design/title-packs.md):
//!
//! - `cpu.patches`: the translator's patches (`recomp::patches` reads them);
//! - `gpu.patches`: the Metal backend's technique patches (format designed, nothing reads them
//!   yet);
//! - `env.defaults`: `KEY=VALUE` lines, settings the title needs, applied at boot where the
//!   environment doesn't set them (`defaults`): those under `[all]` on every system, those under
//!   `[mac]` on the Mac alone, those under `[linux]` on Linux alone;
//! - `README.md`: what the pack does, measured, and why each part can't be generic.
//!
//! Built in, so a translation's key covers them. Data only: each reader parses its own files.

/// One pack file.
#[derive(Clone, Copy, Debug)]
pub struct File {
    /// The pack's folder: the title's first ID.
    pub pack: &'static str,
    /// The file's name in it (`cpu.patches`, `gpu.patches`).
    pub name: &'static str,
    pub text: &'static str,
}

/// Every pack file, by pack then name.
pub static FILES: &[File] = include!(concat!(env!("OUT_DIR"), "/packs.rs"));

/// Every pack's file of this name.
pub fn named(name: &str) -> impl Iterator<Item = &'static File> + '_ {
    FILES.iter().filter(move |f| f.name == name)
}

/// The systems a setting can be for alone. (`Mac`: Apple silicon.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum System {
    Linux,
    Mac,
    Windows,
}

/// The settings title `id` needs on `system` (its `env.defaults`): those for every system, and
/// that one's own.
pub fn defaults(id: &str, system: System) -> Vec<(&'static str, &'static str)> {
    named("env.defaults").filter(|f| f.pack == id).flat_map(|f| parse(f.text).expect("the tests read every pack")).filter(|d| d.0.is_none_or(|s| s == system)).map(|d| (d.1, d.2)).collect()
}

/// An `env.defaults`' settings: (the one system it is for, key, value). `#` starts a comment.
fn parse(text: &str) -> Result<Vec<(Option<System>, &str, &str)>, String> {
    let (mut of, mut out) = (None, Vec::new());
    for (n, l) in text.lines().enumerate() {
        match l.split('#').next().unwrap_or("").trim() {
            "" => {}
            "[all]" => of = Some(None),
            "[mac]" => of = Some(Some(System::Mac)),
            "[linux]" => of = Some(Some(System::Linux)),
            l => match (of, l.split_once('=')) {
                (Some(m), Some((k, v))) if !k.trim().is_empty() => out.push((m, k.trim(), v.trim())),
                (None, _) => return Err(format!("line {}: before [all], [mac] or [linux]", n + 1)),
                _ => return Err(format!("line {}: not KEY=VALUE", n + 1)),
            },
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYSTEMS: [System; 3] = [System::Linux, System::Mac, System::Windows];

    #[test]
    fn every_packs_defaults_read() {
        for f in named("env.defaults") {
            assert!(!parse(f.text).unwrap_or_else(|e| panic!("{}: {e}", f.pack)).is_empty(), "{}: no setting", f.pack);
        }
    }

    /// A setting for the Mac's memory layout must not reach Linux or Windows.
    #[test]
    fn a_systems_own_defaults_stay_there() {
        let d = parse("# why\n[all]\nA = 1 # c\n[mac]\nB=2\n[linux]\nC=3\n").unwrap();
        assert_eq!(d, [(None, "A", "1"), (Some(System::Mac), "B", "2"), (Some(System::Linux), "C", "3")]);
        assert!(parse("A=1").is_err() && parse("[all]\nA").is_err() && parse("[windows]\nA=1").is_err());
        for f in named("env.defaults") {
            for system in SYSTEMS {
                let own = parse(f.text).unwrap().into_iter().filter(|d| d.0.is_some_and(|s| s != system)).count();
                assert_eq!(defaults(f.pack, system).len() + own, parse(f.text).unwrap().len(), "{}", f.pack);
            }
        }
    }

    /// Learned texture tables grow in the titles that need them, on every system.
    #[test]
    fn tables_grow_in_the_title_that_needs_them() {
        let grows = |id: &str, system| defaults(id, system).contains(&("DS_LEARN_GROW", "1"));
        let need = ["PPSA31246", "PPSA01649", "PPSA28183"];
        for f in named("env.defaults") {
            assert_eq!(SYSTEMS.map(|s| grows(f.pack, s)), [need.contains(&f.pack); 3], "{}", f.pack);
        }
        assert!(need.iter().all(|id| grows(id, System::Linux)) && !grows("PPSA35889", System::Linux));
    }

    /// Layers cleared by their metadata where another image lies only in the title whose loading page
    /// needs it, on every system.
    #[test]
    fn layers_are_cleared_by_their_metadata_in_the_title_that_needs_it() {
        for f in named("env.defaults") {
            let on = SYSTEMS.map(|s| defaults(f.pack, s).contains(&("DS_ALIAS_CLEARS", "1")));
            assert_eq!(on, [f.pack == "PPSA28183"; 3], "{}", f.pack);
        }
    }

    /// The local network (sockets inside the process alone) only in the title whose session needs
    /// its game port offline, on every system.
    #[test]
    fn the_local_network_is_on_in_the_title_that_needs_it() {
        let on = |id: &str, system| defaults(id, system).contains(&("DS_LOCAL_NET", "1"));
        for f in named("env.defaults") {
            assert_eq!(SYSTEMS.map(|s| on(f.pack, s)), [f.pack == "PPSA01649"; 3], "{}", f.pack);
        }
    }

    /// Zero fills stored whole and stencils fed from colour views only in the title that needs
    /// them (both against the defaults, which other titles keep), on every system.
    #[test]
    fn fills_and_stencil_feeds_in_the_title_that_needs_them() {
        for (key, value) in [("DS_FILL_PARTIAL", "0"), ("DS_STENCIL_FEED", "1")] {
            for f in named("env.defaults") {
                let set = SYSTEMS.map(|s| defaults(f.pack, s).contains(&(key, value)));
                assert_eq!(set, [f.pack == "PPSA01649"; 3], "{}: {key}", f.pack);
            }
        }
    }

    /// Direct memory imported once in the title that stands still without it, on Linux alone.
    #[test]
    fn memory_is_imported_once_in_the_title_that_needs_it() {
        for f in named("env.defaults") {
            let set = SYSTEMS.map(|s| defaults(f.pack, s).contains(&("DS_IMPORT_ONCE", "1")));
            assert_eq!(set, [f.pack == "PPSA38500", false, false], "{}", f.pack);
        }
    }

    #[test]
    fn packs_are_named_by_a_title_id() {
        assert!(!super::FILES.is_empty());
        for f in super::FILES {
            let id = f.pack.as_bytes();
            assert!(id.len() == 9 && id[..4].iter().all(u8::is_ascii_uppercase) && id[4..].iter().all(u8::is_ascii_digit), "{}: not a title ID", f.pack);
        }
    }
}
