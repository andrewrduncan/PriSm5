//! The game folder's checks. Any PS5 game is taken whose executable and libraries are decrypted
//! (its `sce_module` libraries are the ones loaded). A game with a profile (`PROFILES`: its title
//! ids, the version its fixes were made for, the libraries and data folders a complete copy
//! holds) is held to it: Demon's Souls (PPSA01341 or PPSA01342) at version 01.007.000 is the
//! first. The runtime checks the same at start and the setup app and launcher when a folder is
//! chosen; all show `Problem`'s text. The game can also be a `.zar` archive of that folder
//! (`zar`, since 2026-11-23) or a PS5 package (`.pkg`, a debug or "fake" package, since
//! 2026-12-18), read in place.

use crate::zar::Source;
use std::path::{Path, PathBuf};

/// The release the port was made with (Europe).
pub const TITLE_ID: &str = "PPSA01341";

/// The releases the port supports, with their regions: Europe's and the Americas'. Their 1.07
/// update is the same game: Sony's two update packages are byte for byte the same in 51.6 of
/// their 53.8 GB and differ only in a 28 MB metadata area of the last 110 MB, smaller than the
/// executable (FINDINGS.md 2026-12-01 "The US release"); the US copy was run as Europe's.
pub const RELEASES: [(&str, &str); 2] = [("PPSA01341", "Europe"), ("PPSA01342", "the Americas")];

/// The region of a supported release (None: another id).
pub fn release_region(id: &str) -> Option<&'static str> {
    RELEASES.iter().find(|(r, _)| *r == id).map(|(_, region)| *region)
}

/// Demon's Souls' PS5 title ids (PPSA0134x: the regions' releases). PPSA01341 and PPSA01342 are
/// supported (`RELEASES`); another is taken when its version matches (the executable's
/// fingerprint says whether its code is the tested one).
pub fn is_demons_souls(id: &str) -> bool {
    id.len() == 9 && id.starts_with("PPSA0134") && id.as_bytes()[8].is_ascii_digit()
}
/// The one version the port supports.
pub const VERSION: &str = "01.007.000";
/// The application folder's usual name (Europe's release; `APP_DIRS` has both).
pub const APP_DIR: &str = "PPSA01341-app0";
/// The supported releases' usual application folder names.
pub const APP_DIRS: [&str; 2] = ["PPSA01341-app0", "PPSA01342-app0"];
/// The decrypted executable this port was made and tested with (SHA-256).
pub const TESTED_EBOOT: &str = "4a6ca8a2904d02a9ff11aebcb10379c89974cd9bff1a37e09c21a7e782447674";
/// The title's own libraries the port loads (decrypted, in `sce_module`).
pub const MODULES: [&str; 2] = ["libc.prx", "libSceNpCppWebApi.prx"];
/// Data folders every complete copy holds.
const DATA_DIRS: [&str; 8] = ["cp11demonssouls", "levels", "sound", "text", "textures", "ui", "movies", "characters"];

/// What PriSm5 knows of a game it was tested with: the game-specific fixes (`titlefix` in the
/// runtime) were made for this version's executable, and a complete copy holds these files.
#[derive(Debug, PartialEq, Eq)]
pub struct Profile {
    /// A short name for logs and settings ("demons-souls").
    pub key: &'static str,
    pub name: &'static str,
    /// The releases (title id, region).
    pub releases: &'static [(&'static str, &'static str)],
    /// The version the profile was made for.
    pub version: &'static str,
    /// The executable it was tested with (SHA-256 of the decrypted ELF).
    pub tested_eboot: &'static str,
    /// The libraries in `sce_module` a complete copy holds.
    pub modules: &'static [&'static str],
    pub data_dirs: &'static [&'static str],
    /// The runtime's self-play level tour (`prepplay`: a new game, then a walk through the
    /// game's levels, compiling what they draw) knows this game's menus and levels. Shader
    /// preparation offers the tour as an extra only then; everything else it does is generic.
    pub prepare_tour: bool,
}

pub const DEMONS_SOULS: Profile = Profile {
    key: "demons-souls",
    name: "Demon's Souls",
    releases: &RELEASES,
    version: VERSION,
    tested_eboot: TESTED_EBOOT,
    modules: &MODULES,
    data_dirs: &DATA_DIRS,
    prepare_tour: true,
};

/// The games with a profile.
pub const PROFILES: &[&Profile] = &[&DEMONS_SOULS];

/// The profile of a title id: a release of a profiled game, or another region's release of it
/// (Demon's Souls' PPSA0134x, `is_demons_souls`).
pub fn profile_for(id: &str) -> Option<&'static Profile> {
    if is_demons_souls(id) {
        return Some(&DEMONS_SOULS);
    }
    PROFILES.iter().copied().find(|p| p.releases.iter().any(|(r, _)| *r == id))
}

#[derive(Clone, Debug)]
pub struct Game {
    /// The title id (from `sce_sys/param.json`).
    pub id: String,
    /// The title's name from `param.json`, when it has one.
    pub name: Option<String>,
    /// The game's profile (None: a game PriSm5 has no fixes or checks of its own for).
    pub profile: Option<&'static Profile>,
    /// The libraries to load, in `sce_module` (a profile's, or every one the copy holds).
    pub modules: Vec<String>,
    /// The application folder (data and `sce_sys`), mounted read-only; an archive's own file.
    pub app: PathBuf,
    /// The folder holding the decrypted `eboot.bin` and `sce_module`; an archive's own file.
    pub code: PathBuf,
    /// The game's files: the application folder, or the archive.
    pub source: Source,
    /// The decrypted executable's folder in `source` ("" or "decrypted").
    pub code_dir: String,
    pub version: String,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Source({})", self.display())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    NotFound,
    /// An archive (`.zar` or `.pkg`) without the game's folder in its root or one folder down.
    NotFoundInArchive,
    /// An archive (`.zar` or `.pkg`) that could not be opened (its reason, which names the kind).
    Archive(String),
    /// A profiled game at another version: (this copy's, the profile's).
    Version(String, String),
    Param(String),
    NoExecutable,
    Encrypted,
    NoModule(String),
    EncryptedModule(String),
    /// A SELF container the port cannot rebuild an ELF from: (its file, why), such as one cut
    /// short by a copy or with compressed segments (`self_file`).
    Unusable(String, String),
    MissingData(String),
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::NotFound => write!(f, "No PS5 game files were found in this folder. Choose the folder that holds eboot.bin and sce_sys."),
            Problem::NotFoundInArchive => write!(f, "No PS5 game files were found in this archive. A .zar archive or .pkg package must hold the game's eboot.bin and sce_sys."),
            Problem::Archive(e) => write!(f, "This game file could not be read ({e})."),
            Problem::Version(v, want) => write!(f, "This is version {v} of the game. PriSm5's fixes for it were made for version {want}."),
            Problem::Param(e) => write!(f, "The game's sce_sys/param.json could not be read ({e})."),
            Problem::NoExecutable => write!(f, "The game's eboot.bin is missing."),
            Problem::Encrypted => write!(f, "The game's eboot.bin is encrypted. PriSm5 needs the decrypted eboot.bin (a plain ELF, or a SELF with decrypted segments), in the game folder or in its decrypted folder."),
            Problem::NoModule(m) => write!(f, "{m} is missing. PriSm5 needs the game's decrypted libraries in sce_module."),
            Problem::EncryptedModule(m) => write!(f, "{m} is encrypted. PriSm5 needs the game's decrypted libraries in sce_module (plain ELF files, or SELFs with decrypted segments)."),
            Problem::Unusable(file, why) => write!(f, "The game's {file} could not be read ({why}). Copy it from your dump again, or convert it to an ELF file."),
            Problem::MissingData(d) => write!(f, "The game's {d} folder is missing. The game files are incomplete."),
        }
    }
}

fn has_param(d: &Path) -> bool {
    Source::Dir(d.to_path_buf()).is_file("sce_sys/param.json")
}

/// The application folder at or under `dir`: `dir` itself, its `PPSA01341-app0` or
/// `PPSA01342-app0`, or one folder further down (a dump's folder holding the application folder).
/// Folders only: a game archive (`.zar` or `.pkg`, `zar::is_archive_path`) is the game itself and
/// is opened with `Source::open`, which finds the game's folder inside it.
pub fn locate(dir: &Path) -> Option<PathBuf> {
    if has_param(dir) {
        return Some(dir.to_path_buf());
    }
    if let Some(d) = APP_DIRS.iter().map(|a| dir.join(a)).find(|d| has_param(d)) {
        return Some(d);
    }
    let mut subs: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    subs.sort();
    subs.into_iter().find_map(|s| std::iter::once(s.clone()).chain(APP_DIRS.iter().map(|a| s.join(a))).find(|d| has_param(d)))
}

/// What one of the game's executables is (`exe_state`).
#[derive(Debug, PartialEq, Eq)]
enum Exe {
    /// Not there, unreadable or shorter than a signature.
    Missing,
    /// A plain ELF, or a SELF container with its segments decrypted.
    Usable,
    Encrypted,
    /// A SELF container that cannot be rebuilt into an ELF, and why.
    Unusable(String),
}

/// What `rel` in the game's files is: a decrypted executable or not, and why not.
fn exe_state(src: &Source, rel: &str) -> Exe {
    let Ok(f) = src.open_file(rel) else { return Exe::Missing };
    let mut b = [0u8; 4];
    if !matches!(f.read_at(0, &mut b), Ok(4)) {
        return Exe::Missing;
    }
    if b == *b"\x7fELF" {
        return Exe::Usable;
    }
    if !crate::self_file::is_self(&b) {
        return Exe::Encrypted;
    }
    // (A SELF container whose segments are decrypted holds a usable ELF: `self_file`.)
    match src.read(rel) {
        Err(e) => Exe::Unusable(e.to_string()),
        Ok(bytes) => match crate::self_file::decrypted_elf(&bytes) {
            Ok(_) => Exe::Usable,
            Err(e) if e == crate::self_file::ENCRYPTED => Exe::Encrypted,
            Err(e) => Exe::Unusable(e),
        },
    }
}

/// A module's ELF: the file itself, or the ELF its decrypted SELF container holds (issue #8).
pub fn executable_bytes(src: &Source, rel: &str) -> Result<Vec<u8>, String> {
    let bytes = src.read(rel).map_err(|e| format!("{rel}: {e}"))?;
    if crate::self_file::is_self(&bytes) {
        return crate::self_file::decrypted_elf(&bytes).map_err(|e| format!("{rel}: {e}"));
    }
    Ok(bytes)
}

/// The title's id and content version from `sce_sys/param.json`.
pub fn param(app: &Path) -> Result<(String, String), Problem> {
    param_from(&Source::Dir(app.to_path_buf()))
}

/// `param` from the game's files.
pub fn param_from(src: &Source) -> Result<(String, String), Problem> {
    let t = src.read("sce_sys/param.json").map_err(|e| Problem::Param(e.to_string()))?;
    let t = String::from_utf8(t).map_err(|e| Problem::Param(e.to_string()))?;
    let v: serde_json::Value = serde_json::from_str(&t).map_err(|e| Problem::Param(e.to_string()))?;
    let get = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|s| s.trim().to_string());
    let id = get("titleId").ok_or_else(|| Problem::Param("no titleId".into()))?;
    let ver = get("contentVersion").ok_or_else(|| Problem::Param("no contentVersion".into()))?;
    Ok((id, ver))
}

/// Whether a file of `sce_module` is a library of the game, by its name. (`._libc.prx` is not:
/// macOS keeps a file's extended attributes in such a companion on drives that have none, exFAT's
/// for one, and a game packed or copied there brings them along: Street Fighter 6.)
pub fn is_library(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    !n.starts_with("._") && (n.ends_with(".prx") || n.ends_with(".sprx"))
}

/// Checks the game folder at or under `dir`, or the archive `dir` (`.zar` or `.pkg`).
pub fn check(dir: &Path) -> Result<Game, Problem> {
    let source = if crate::zar::is_archive_path(dir) {
        let s = Source::open(dir).map_err(|e| Problem::Archive(e.to_string()))?;
        if !s.is_file("sce_sys/param.json") {
            return Err(Problem::NotFoundInArchive);
        }
        s
    } else {
        Source::Dir(locate(dir).ok_or(Problem::NotFound)?)
    };
    let (id, version) = param_from(&source)?;
    let profile = profile_for(&id);
    if let Some(p) = profile
        && version != p.version
    {
        return Err(Problem::Version(version, p.version.to_string()));
    }
    // The decrypted executable: in `decrypted\` (as dumps keep it beside the encrypted one) or
    // the application folder's own.
    let decrypted = exe_state(&source, "decrypted/eboot.bin");
    let code_dir = if decrypted == Exe::Usable {
        "decrypted"
    } else {
        match (decrypted, exe_state(&source, "eboot.bin")) {
            (_, Exe::Usable) => "",
            // (Neither usable: the decrypted copy's reason first, as the one the player meant.)
            (Exe::Unusable(why), _) => return Err(Problem::Unusable("decrypted\\eboot.bin".into(), why)),
            (_, Exe::Unusable(why)) => return Err(Problem::Unusable("eboot.bin".into(), why)),
            (Exe::Encrypted, _) | (_, Exe::Encrypted) => return Err(Problem::Encrypted),
            _ => return Err(Problem::NoExecutable),
        }
    };
    let under = |rel: &str| if code_dir.is_empty() { rel.to_string() } else { format!("{code_dir}/{rel}") };
    // The libraries: the profile's, or each `.prx`/`.sprx` the copy holds (none is fine).
    let modules: Vec<String> = match profile {
        Some(p) => p.modules.iter().map(|m| m.to_string()).collect(),
        None => {
            let mut v: Vec<String> = source
                .list(&under("sce_module"))
                .unwrap_or_default()
                .into_iter()
                .filter(|e| !e.dir && is_library(&e.name))
                .map(|e| e.name)
                .collect();
            v.sort();
            v
        }
    };
    for m in &modules {
        let rel = under(&format!("sce_module/{m}"));
        match exe_state(&source, &rel) {
            Exe::Usable => {}
            Exe::Encrypted => return Err(Problem::EncryptedModule(m.clone())),
            Exe::Unusable(why) => return Err(Problem::Unusable(rel.replace('/', "\\"), why)),
            Exe::Missing => return Err(Problem::NoModule(m.clone())),
        }
    }
    if let Some(d) = profile.and_then(|p| p.data_dirs.iter().find(|d| !source.is_dir(d))) {
        return Err(Problem::MissingData(d.to_string()));
    }
    let (app, code) = match &source {
        Source::Dir(a) => (a.clone(), if code_dir.is_empty() { a.clone() } else { a.join(code_dir) }),
        Source::Zar { archive, .. } => (archive.path().to_path_buf(), archive.path().to_path_buf()),
    };
    let name = title_name(&source);
    Ok(Game { id, name, profile, modules, app, code, source, code_dir: code_dir.to_string(), version })
}

/// SHA-256 of the executable the loader will run (including rebuilt decrypted SELF files).
pub fn executable_hash(g: &Game) -> std::io::Result<String> {
    let rel = if g.code_dir.is_empty() { "eboot.bin".to_string() } else { format!("{}/eboot.bin", g.code_dir) };
    let f = g.source.open_file(&rel)?;
    // Hash the rebuilt ELF, as the loader sees it, for both folders and archives.
    let mut head = [0u8; 4];
    if f.read_at(0, &mut head)? == 4 && crate::self_file::is_self(&head) {
        let elf = executable_bytes(&g.source, &rel).map_err(std::io::Error::other)?;
        let mut sha = crate::sha::Sha256::new()?;
        sha.update(&elf)?;
        return Ok(crate::sha::hex(&sha.finish()?));
    }
    let mut sha = crate::sha::Sha256::new()?;
    let mut buf = vec![0u8; 8 << 20];
    let mut off = 0u64;
    loop {
        let n = f.read_at(off, &mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n])?;
        off += n as u64;
    }
    Ok(crate::sha::hex(&sha.finish()?))
}

/// Whether the executable matches the one its profile was tested with (false without a profile).
pub fn tested_executable(g: &Game) -> std::io::Result<bool> {
    let Some(p) = g.profile else { return Ok(false) };
    Ok(executable_hash(g)? == p.tested_eboot)
}

/// The title's name in `param.json` (`localizedParameters`: the default language's, else the
/// first with one).
fn title_name(src: &Source) -> Option<String> {
    let t = src.read("sce_sys/param.json").ok()?;
    let v: serde_json::Value = serde_json::from_slice(&t).ok()?;
    let lp = v.get("localizedParameters")?;
    let name_in = |l: &serde_json::Value| l.get("titleName").and_then(|n| n.as_str()).map(|n| n.trim().to_string()).filter(|n| !n.is_empty());
    let default = lp.get("defaultLanguage").and_then(|d| d.as_str()).and_then(|d| lp.get(d)).and_then(name_in);
    default.or_else(|| lp.as_object()?.values().find_map(name_in))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake(root: &Path, version: &str, decrypted_dir: bool) -> PathBuf {
        let app = root.join(APP_DIR);
        std::fs::create_dir_all(app.join("sce_sys")).unwrap();
        std::fs::write(app.join("sce_sys").join("param.json"), format!("{{\"titleId\": \"PPSA01341\", \"contentVersion\": \"{version}\"}}")).unwrap();
        for d in DATA_DIRS {
            std::fs::create_dir_all(app.join(d)).unwrap();
        }
        let code = if decrypted_dir { app.join("decrypted") } else { app.clone() };
        std::fs::create_dir_all(code.join("sce_module")).unwrap();
        std::fs::write(code.join("eboot.bin"), b"\x7fELF....").unwrap();
        if decrypted_dir {
            // (The retail container beside it: a SELF whose segments are encrypted.)
            std::fs::write(app.join("eboot.bin"), crate::self_file::tests::encrypted_sample()).unwrap();
        }
        for m in MODULES {
            std::fs::write(code.join("sce_module").join(m), b"\x7fELF....").unwrap();
        }
        app
    }

    #[test]
    fn us_release() {
        assert_eq!(release_region("PPSA01341"), Some("Europe"));
        assert_eq!(release_region("PPSA01342"), Some("the Americas"));
        assert_eq!(release_region("PPSA01343"), None);
        assert!(is_demons_souls("PPSA01342"));
        // (A US dump: its PPSA01342-app0 folder under the dump's folder, found by its name and by
        // the folder search one level down; its title id taken as it is.)
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-us-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let eu = fake(&tmp.join("staging"), VERSION, true);
        let dump = tmp.join("Demon-Souls-US");
        std::fs::create_dir_all(&dump).unwrap();
        let app = dump.join("PPSA01342-app0");
        std::fs::rename(&eu, &app).unwrap();
        std::fs::write(app.join("sce_sys").join("param.json"), format!("{{\"titleId\": \"PPSA01342\", \"contentVersion\": \"{VERSION}\"}}")).unwrap();
        assert_eq!(locate(&dump).as_deref(), Some(app.as_path()));
        for d in [&dump, &app, &tmp] {
            let g = check(d).unwrap();
            assert_eq!(g.id, "PPSA01342");
            assert_eq!(g.app, app);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn checks() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dump = tmp.join("Demon-Souls-dump");
        let app = fake(&dump, VERSION, true);
        // (The dump's folder, the application folder, and the folder above the dump.)
        for d in [&dump, &app, &tmp] {
            let g = check(d).unwrap();
            assert_eq!(g.app, app);
            assert_eq!(g.code, app.join("decrypted"));
        }
        // (A library in the decrypted folder cut short: named with that folder.)
        let s = crate::self_file::tests::sample().1;
        let libc = app.join("decrypted").join("sce_module").join("libc.prx");
        std::fs::write(&libc, &s[..s.len() - 0x40]).unwrap();
        assert!(matches!(check(&dump).unwrap_err(), Problem::Unusable(f, why) if f == "decrypted\\sce_module\\libc.prx" && why.contains("past its end")));
        std::fs::remove_file(&libc).unwrap();
        assert_eq!(check(&dump).unwrap_err(), Problem::NoModule("libc.prx".into()));
        // (The decrypted copy cut short beside an encrypted one: the decrypted copy's reason.)
        std::fs::write(app.join("decrypted").join("eboot.bin"), &s[..s.len() - 0x40]).unwrap();
        let e = check(&dump).unwrap_err();
        assert!(matches!(&e, Problem::Unusable(f, why) if f == "decrypted\\eboot.bin" && why.contains("past its end")), "{e:?}");
        assert!(!e.to_string().contains(';'), "{e}");
        std::fs::remove_dir_all(app.join("decrypted")).unwrap();
        assert_eq!(check(&dump).unwrap_err(), Problem::Encrypted);
        // (A container cut short by a copy says why; an empty file is a missing one.)
        std::fs::write(app.join("eboot.bin"), &s[..s.len() - 0x40]).unwrap();
        assert!(matches!(check(&dump).unwrap_err(), Problem::Unusable(f, why) if f == "eboot.bin" && why.contains("past its end")));
        std::fs::write(app.join("eboot.bin"), b"").unwrap();
        assert_eq!(check(&dump).unwrap_err(), Problem::NoExecutable);
        // (The decrypted container itself is used as it is.)
        std::fs::write(app.join("eboot.bin"), &s).unwrap();
        std::fs::create_dir_all(app.join("sce_module")).unwrap();
        for m in MODULES {
            std::fs::write(app.join("sce_module").join(m), &s).unwrap();
        }
        assert_eq!(check(&dump).unwrap().code, app);
        assert!(!Problem::Unusable("eboot.bin".into(), "x".into()).to_string().contains(';'));
        std::fs::remove_dir_all(&tmp).unwrap();

        let app = fake(&tmp, "01.006.000", false);
        assert_eq!(check(&tmp).unwrap_err(), Problem::Version("01.006.000".into(), VERSION.into()));
        std::fs::remove_dir_all(&tmp).unwrap();
        let app2 = fake(&tmp, VERSION, false);
        assert_eq!(app, app2);
        assert_eq!(check(&tmp).unwrap().code, app2);
        std::fs::remove_dir_all(app2.join("ui")).unwrap();
        assert_eq!(check(&tmp).unwrap_err(), Problem::MissingData("ui".into()));
        std::fs::remove_dir_all(&tmp).unwrap();
        assert_eq!(check(&tmp).unwrap_err(), Problem::NotFound);
        assert!(!Problem::Encrypted.to_string().contains(';'));
    }

    #[test]
    fn any_game() {
        // (A game without a profile: taken with its executable and every library decrypted, at
        // any version, no data folders asked for; its name read from param.json.)
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-any-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let app = tmp.join("PPSA09999-app0");
        std::fs::create_dir_all(app.join("sce_sys")).unwrap();
        std::fs::write(
            app.join("sce_sys").join("param.json"),
            r#"{"titleId": "PPSA09999", "contentVersion": "01.002.000", "localizedParameters": {"defaultLanguage": "en-US", "en-US": {"titleName": "Another Game"}}}"#,
        )
        .unwrap();
        std::fs::create_dir_all(app.join("sce_module")).unwrap();
        std::fs::write(app.join("eboot.bin"), b"\x7fELF....").unwrap();
        std::fs::write(app.join("sce_module").join("libfoo.prx"), b"\x7fELF....").unwrap();
        std::fs::write(app.join("sce_module").join("notes.txt"), b"x").unwrap();
        // (macOS's companion of a file copied through a drive without extended attributes.)
        std::fs::write(app.join("sce_module").join("._libfoo.prx"), b"\x00\x05\x16\x07").unwrap();
        let g = check(&tmp).unwrap();
        assert_eq!((g.id.as_str(), g.profile, g.name.as_deref()), ("PPSA09999", None, Some("Another Game")));
        assert_eq!(g.modules, vec!["libfoo.prx".to_string()]);
        assert!(!tested_executable(&g).unwrap());
        // (An encrypted library is named.)
        std::fs::write(app.join("sce_module").join("libbar.sprx"), crate::self_file::tests::encrypted_sample()).unwrap();
        assert_eq!(check(&tmp).unwrap_err(), Problem::EncryptedModule("libbar.sprx".into()));
        // (Demon's Souls keeps its profile.)
        assert_eq!(profile_for("PPSA01342").map(|p| p.key), Some("demons-souls"));
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn folded_source_and_boundaries() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-folded-{}", std::process::id()));
        let app = fake(&tmp, VERSION, true);
        std::fs::rename(app.join("sce_sys"), app.join("SCE_SYS")).unwrap();
        std::fs::rename(app.join("decrypted"), app.join("Decrypted")).unwrap();
        let g = check(&app).unwrap();
        assert_eq!(g.source.read("decrypted/EBOOT.BIN").unwrap(), b"\x7fELF....");
        assert!(executable_hash(&g).is_ok());
        assert!(g.source.read("../anything").is_err());
        assert!(g.source.read("/etc/passwd").is_err());
        std::fs::write(tmp.join("outside"), b"outside").unwrap();
        std::os::unix::fs::symlink(tmp.join("outside"), app.join("link")).unwrap();
        assert!(g.source.read("link").is_err());
        // (Names that differ only by case are two files only where the file system tells case
        // apart: not on macOS's default APFS, where the second write replaced the first.)
        std::fs::write(app.join("ui/case-probe"), b"").unwrap();
        if !app.join("ui/CASE-PROBE").exists() {
            std::fs::write(app.join("ui/A"), b"a").unwrap();
            std::fs::write(app.join("ui/a"), b"b").unwrap();
            assert_eq!(g.source.read("UI/A").unwrap(), b"a");
            std::fs::write(app.join("ui/TEST"), b"a").unwrap();
            std::fs::write(app.join("ui/Test"), b"b").unwrap();
            assert!(g.source.read("ui/test").is_err());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn hashes_rebuilt_self_in_folders_and_archives() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-self-hash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let app = fake(&tmp.join("dump"), VERSION, false);
        let (elf, container) = crate::self_file::tests::sample();
        std::fs::write(app.join("eboot.bin"), &elf).unwrap();
        let expected = executable_hash(&check(&app).unwrap()).unwrap();
        std::fs::write(app.join("eboot.bin"), &container).unwrap();
        assert_eq!(executable_hash(&check(&app).unwrap()).unwrap(), expected);
        let zar = tmp.join("game.zar");
        crate::zar::write_folder(&app, &zar, 3, 2, &|_, _| true).unwrap();
        assert_eq!(executable_hash(&check(&zar).unwrap()).unwrap(), expected);
        #[cfg(unix)]
        {
            std::fs::rename(app.join("eboot.bin"), app.join("EBOOT.BIN")).unwrap();
            assert_eq!(executable_hash(&check(&app).unwrap()).unwrap(), expected);
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn archives() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-zar-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dump = tmp.join("dump");
        let app = fake(&dump, VERSION, true);
        #[cfg(unix)]
        assert!(crate::zar::write_folder(&dump, &app.join("bad.zar"), 3, 2, &|_, _| true).is_err());
        let zar = tmp.join("game.zar");
        crate::zar::write_folder(&dump, &zar, 3, 2, &|_, _| true).unwrap();
        let g = check(&zar).unwrap();
        assert_eq!(g.code_dir, "decrypted");
        assert!(g.source.is_archive() && g.app == zar);
        assert!(!tested_executable(&g).unwrap());
        assert_eq!(executable_hash(&g).unwrap(), executable_hash(&check(&dump).unwrap()).unwrap());
        // The folder's own check: as before, the source its folder.
        let f = check(&dump).unwrap();
        assert_eq!((f.app.clone(), f.code.clone(), f.code_dir.as_str()), (app.clone(), app.join("decrypted"), "decrypted"));
        // Without the game: not found in it; not an archive: refused.
        std::fs::remove_dir_all(app.join("sce_sys")).unwrap();
        let other = tmp.join("other.zar");
        crate::zar::write_folder(&dump, &other, 3, 2, &|_, _| true).unwrap();
        assert_eq!(check(&other).unwrap_err(), Problem::NotFoundInArchive);
        std::fs::write(tmp.join("junk.zar"), b"not an archive at all, just text, long enough for a footer........................................................................................................").unwrap();
        assert!(matches!(check(&tmp.join("junk.zar")), Err(Problem::Archive(_))));
        assert!(!Problem::NotFoundInArchive.to_string().contains(';'));
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn packages() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-pkg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        // The synthetic package's param.json has a title id and no version: opened, its game
        // found in it, then held to param.json as a folder is.
        let pkg = tmp.join("Game.PKG");
        ps5pkg::testpkg::write(&pkg).unwrap();
        assert_eq!(check(&pkg).unwrap_err(), Problem::Param("no contentVersion".into()));
        // Not a package: the reader's reason.
        std::fs::write(tmp.join("junk.pkg"), vec![0x55u8; 70_000]).unwrap();
        match check(&tmp.join("junk.pkg")) {
            Err(Problem::Archive(e)) => assert!(e.contains("not a PS5 package"), "{e}"),
            other => panic!("{other:?}"),
        }
        // A whole game in a package: the folder game's files, as a package would hold them, are
        // tested through the `.zar` path (`archives`); here the kind is told apart.
        let g = Source::open(&pkg).unwrap();
        assert!(g.is_pkg());
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
