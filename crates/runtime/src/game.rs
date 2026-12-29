//! The game's files: its folder, or its archive read in place, a `.zar` (`dsconfig::zar`, since
//! 2026-11-23: issue #3) or a PS5 package (`.pkg`, since 2026-12-18). Set once at start; the
//! guest's `/app0` mount (`hle::kernel::fs`), the loader, the shader files' readers and the
//! trophies read the game through it.

use dsconfig::game::Profile;
use dsconfig::zar::Source;
use std::sync::OnceLock;

static SOURCE: OnceLock<Source> = OnceLock::new();
static PROFILE: OnceLock<Option<&'static Profile>> = OnceLock::new();

/// The game's profile from now on (`dsconfig::game::Profile`; None: a game PriSm5 has no fixes
/// of its own for). Set once at start, before the loader runs the title fixes.
pub fn set_profile(p: Option<&'static Profile>) {
    let _ = PROFILE.set(p);
    match p {
        Some(p) => crate::info!("game profile: {} ({})", p.name, p.key),
        None => crate::info!("game profile: none (the shared layer only; no game-specific fixes)"),
    }
}

/// The game's profile (None until `set_profile`, or for a game without one).
pub fn profile() -> Option<&'static Profile> {
    PROFILE.get().copied().flatten()
}

/// Whether the game is Demon's Souls (its profile): the gate of every hook made for its executable
/// alone (title fixes, the engine map, the UI-state reader, the Motion Blur Fix), so another game
/// meets none of them.
pub fn is_demons_souls() -> bool {
    profile().map(|p| p.key) == Some(dsconfig::game::DEMONS_SOULS.key)
}

/// This system, as the title packs name them.
const SYSTEM: title_packs::System = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    title_packs::System::Mac
} else if cfg!(windows) {
    title_packs::System::Windows
} else {
    title_packs::System::Linux
};

/// Sets what title `id`'s pack asks for on this system (`title_packs::defaults`) and returns it for
/// the log; what the environment already gives stays. Every system's start calls this one.
///
/// # Safety
/// Only at start, while no other thread may read or set the environment.
pub unsafe fn apply_pack_defaults(id: &str) -> Vec<(&'static str, &'static str)> {
    let mut set = title_packs::defaults(id, SYSTEM);
    set.retain(|(k, _)| std::env::var_os(k).is_none());
    for (k, v) in &set {
        unsafe { std::env::set_var(k, v) };
    }
    set
}

/// The game's files from now on (the first call's).
pub fn set(s: Source) {
    let _ = SOURCE.set(s);
}

/// The game's files (an empty folder until `set`).
pub fn source() -> &'static Source {
    static NONE: OnceLock<Source> = OnceLock::new();
    SOURCE.get().unwrap_or_else(|| NONE.get_or_init(|| Source::Dir(Default::default())))
}

/// `rel` under `dir` (`/` between; `dir` "" for the root).
pub fn join(dir: &str, rel: &str) -> String {
    if dir.is_empty() {
        rel.to_string()
    } else if rel.is_empty() {
        dir.to_string()
    } else {
        format!("{dir}/{rel}")
    }
}
