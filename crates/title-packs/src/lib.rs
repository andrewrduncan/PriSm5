//! Per-title packs: one folder per title in `packs/`, named by its first title ID, holding what
//! the Mac side needs to run that title well that it can't see for itself
//! (docs/design/title-packs.md):
//!
//! - `cpu.patches`: the translator's patches (`recomp::patches` reads them);
//! - `gpu.patches`: the Metal backend's technique patches (format designed, nothing reads them
//!   yet);
//! - `env.defaults`: `KEY=VALUE` lines, settings the title needs, applied at boot where the
//!   environment doesn't set them: on the Mac every line (`recomp::patches::env_defaults`), on
//!   Linux only lines marked `# on: both` or `# on: linux` (the runtime's `pack_env`);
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

/// The Rendering Tricks catalogue (`tricks.catalogue`): every trick, its texts and the games it
/// was tested in. A pack's `tricks.defaults` turns tested tricks on for its game.
pub static TRICKS_CATALOGUE: &str = include_str!("../tricks.catalogue");

/// Every pack file, by pack then name.
pub static FILES: &[File] = include!(concat!(env!("OUT_DIR"), "/packs.rs"));

/// Every pack's file of this name.
pub fn named(name: &str) -> impl Iterator<Item = &'static File> + '_ {
    FILES.iter().filter(move |f| f.name == name)
}

#[cfg(test)]
mod tests {
    #[test]
    fn packs_are_named_by_a_title_id() {
        assert!(!super::FILES.is_empty());
        for f in super::FILES {
            let id = f.pack.as_bytes();
            assert!(id.len() == 9 && id[..4].iter().all(u8::is_ascii_uppercase) && id[4..].iter().all(u8::is_ascii_digit), "{}: not a title ID", f.pack);
        }
    }
}
