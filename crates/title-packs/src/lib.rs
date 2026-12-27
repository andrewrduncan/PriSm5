//! Per-title packs: one folder per title in `packs/`, named by its first title ID, holding what
//! the Mac side needs to run that title well that it can't see for itself
//! (docs/design/title-packs.md):
//!
//! - `cpu.patches`: the translator's patches (`recomp::patches` reads them);
//! - `gpu.patches`: the Metal backend's technique patches (format designed, nothing reads them
//!   yet);
//! - `env.defaults`: `KEY=VALUE` lines, settings the title needs, applied at boot where the
//!   environment doesn't set them (`defaults`): those under `[all]` on every system, those under
//!   `[mac]` on the Mac alone;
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

/// The settings title `id` needs here (its `env.defaults`): those for every system, and with `mac`
/// the Mac's own.
pub fn defaults(id: &str, mac: bool) -> Vec<(&'static str, &'static str)> {
    named("env.defaults").filter(|f| f.pack == id).flat_map(|f| parse(f.text).expect("the tests read every pack")).filter(|d| mac || !d.0).map(|d| (d.1, d.2)).collect()
}

/// An `env.defaults`' settings: (the Mac's alone, key, value). `#` starts a comment.
fn parse(text: &str) -> Result<Vec<(bool, &str, &str)>, String> {
    let (mut mac, mut out) = (None, Vec::new());
    for (n, l) in text.lines().enumerate() {
        match l.split('#').next().unwrap_or("").trim() {
            "" => {}
            "[all]" => mac = Some(false),
            "[mac]" => mac = Some(true),
            l => match (mac, l.split_once('=')) {
                (Some(m), Some((k, v))) if !k.trim().is_empty() => out.push((m, k.trim(), v.trim())),
                (None, _) => return Err(format!("line {}: before [all] or [mac]", n + 1)),
                _ => return Err(format!("line {}: not KEY=VALUE", n + 1)),
            },
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_packs_defaults_read() {
        for f in named("env.defaults") {
            assert!(!parse(f.text).unwrap_or_else(|e| panic!("{}: {e}", f.pack)).is_empty(), "{}: no setting", f.pack);
        }
    }

    /// A setting for the Mac's memory layout must not reach Linux or Windows.
    #[test]
    fn a_systems_own_defaults_stay_there() {
        let d = parse("# why\n[all]\nA = 1 # c\n[mac]\nB=2\n").unwrap();
        assert_eq!(d, [(false, "A", "1"), (true, "B", "2")]);
        assert!(parse("A=1").is_err() && parse("[all]\nA").is_err() && parse("[linux]\nA=1").is_err());
        for f in named("env.defaults") {
            let (here, mac) = (defaults(f.pack, false), defaults(f.pack, true));
            assert!(here.len() <= mac.len() && here.iter().all(|d| mac.contains(d)), "{}", f.pack);
        }
    }

    /// Learned texture tables grow in the titles that need them, on every system.
    #[test]
    fn tables_grow_in_the_title_that_needs_them() {
        let grows = |id: &str, mac| defaults(id, mac).contains(&("DS_LEARN_GROW", "1"));
        let need = ["PPSA31246", "PPSA01649"];
        for f in named("env.defaults") {
            assert_eq!([false, true].map(|mac| grows(f.pack, mac)), [need.contains(&f.pack); 2], "{}", f.pack);
        }
        assert!(need.iter().all(|id| grows(id, false)) && !grows("PPSA35889", false));
    }

    /// The local network (sockets inside the process alone) only in the title whose session needs
    /// its game port offline, on every system.
    #[test]
    fn the_local_network_is_on_in_the_title_that_needs_it() {
        let on = |id: &str, mac| defaults(id, mac).contains(&("DS_LOCAL_NET", "1"));
        for f in named("env.defaults") {
            assert_eq!([false, true].map(|mac| on(f.pack, mac)), [f.pack == "PPSA01649"; 2], "{}", f.pack);
        }
    }

    /// Zero fills stored whole and stencils fed from colour views only in the title that needs
    /// them (both against the defaults, which other titles keep), on every system.
    #[test]
    fn fills_and_stencil_feeds_in_the_title_that_needs_them() {
        for (key, value) in [("DS_FILL_PARTIAL", "0"), ("DS_STENCIL_FEED", "1")] {
            for f in named("env.defaults") {
                let set = [false, true].map(|mac| defaults(f.pack, mac).contains(&(key, value)));
                assert_eq!(set, [f.pack == "PPSA01649"; 2], "{}: {key}", f.pack);
            }
        }
    }

    /// This pack only limits optional scratch buffers and turns off an automatic screenshot
    /// diagnostic. The rendering and executable workarounds stay explicit, and other titles
    /// retain their own defaults.
    #[test]
    fn scratch_limits_and_picture_diagnostics_are_scoped_to_the_pack() {
        let expected = [("DS_CHANNEL_CHECK", "0"), ("DS_SLOT_VRAM_MIB", "1536")];
        for mac in [false, true] {
            let mut settings = defaults("PPSA38500", mac);
            settings.sort_unstable();
            assert_eq!(settings, expected);
            for file in named("env.defaults").filter(|f| f.pack != "PPSA38500") {
                let settings = defaults(file.pack, mac);
                assert!(expected.iter().all(|(key, _)| !settings.iter().any(|(k, _)| k == key)), "{}", file.pack);
            }
            assert!(defaults("PPSA99999", mac).is_empty());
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
