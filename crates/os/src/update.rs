//! PriSm5 OS updates itself: the release pipeline publishes a manifest for each channel
//! (Developer: every build of main; Stable: the releases), and a packaged build compares its own
//! build with the manifest's package for this system. Nothing is installed unless the player
//! chooses Install; the window side is `update_ui`.
//!
//! - What this build is comes from the package build's environment (`PRISM5_VERSION`,
//!   `PRISM5_CHANNEL`, `PRISM5_BUILD`, `PRISM5_COMMIT`, read with `option_env!`, which rustc
//!   tracks: a change rebuilds this crate). A build from source has none of them and never checks
//!   by itself.
//! - The manifests: JSON over HTTPS (`ureq`, rustls), schema 1, unknown fields ignored. A 404 is
//!   "nothing published right now" (no stable release yet, or a publish under way).
//! - An install downloads the package into `<cache>/updates/`, checks its size and SHA-256,
//!   unpacks it beside the install (stage first), then swaps the files in by renames (swap last;
//!   rolled back on an error), so a failure anywhere leaves the current install working.
//!   Windows and Linux: each file of the package replaces its namesake, the old one kept as
//!   `<name>.old` until the next start; files that are not in the package (a player's
//!   nvngx_dlss.dll) are never touched. macOS: the new PriSm5.app is copied out of the disk image
//!   beside the running one, and the two bundles swap names.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

// ---- This build ----

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Channel {
    /// Every build of main.
    #[default]
    Dev,
    /// The releases.
    Stable,
}

impl Channel {
    pub fn key(self) -> &'static str {
        match self {
            Channel::Dev => "dev",
            Channel::Stable => "stable",
        }
    }

    pub fn from_key(k: &str) -> Option<Channel> {
        match k.trim() {
            "dev" => Some(Channel::Dev),
            "stable" => Some(Channel::Stable),
            _ => None,
        }
    }

    /// "Developer", "Stable".
    pub fn name(self) -> &'static str {
        match self {
            Channel::Dev => "Developer",
            Channel::Stable => "Stable",
        }
    }

    /// The channel's manifest (`PRISM5_UPDATE_URL_DEV` / `_STABLE` stand in for it in tests).
    pub fn manifest_url(self) -> String {
        let (var, url) = match self {
            Channel::Dev => ("PRISM5_UPDATE_URL_DEV", "https://github.com/andrewrduncan/PriSm5/releases/download/dev/dev.json"),
            Channel::Stable => ("PRISM5_UPDATE_URL_STABLE", "https://github.com/andrewrduncan/PriSm5/releases/latest/download/stable.json"),
        };
        std::env::var(var).ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| url.to_string())
    }
}

/// What the running program is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub version: String,
    /// The channel it was made for; None: built from source.
    pub channel: Option<Channel>,
    /// The release workflow's run number, rising across both channels; None: built from source.
    pub build: Option<u64>,
    pub commit: Option<String>,
}

fn set(v: Option<&'static str>) -> Option<&'static str> {
    v.map(str::trim).filter(|v| !v.is_empty())
}

impl Build {
    /// This program, as the package build made it.
    pub fn this() -> Build {
        Build {
            version: set(option_env!("PRISM5_VERSION")).unwrap_or(crate::VERSION).to_string(),
            channel: set(option_env!("PRISM5_CHANNEL")).and_then(Channel::from_key),
            build: set(option_env!("PRISM5_BUILD")).and_then(|b| b.parse().ok()),
            commit: set(option_env!("PRISM5_COMMIT")).map(|c| c.to_ascii_lowercase()),
        }
    }

    /// A packaged build, which can be updated (a build from source cannot).
    pub fn packaged(&self) -> bool {
        self.build.is_some() && self.commit.is_some()
    }

    /// "PriSm5 0.3.0-dev.812 (developer, a1b2c3d4)", or that it was built from source.
    pub fn text(&self) -> String {
        match (&self.commit, self.build) {
            (Some(c), Some(_)) => {
                let ch = self.channel.map_or("unknown channel".to_string(), |c| c.name().to_lowercase());
                format!("PriSm5 {} ({ch}, {})", self.version, &c[..c.len().min(8)])
            }
            _ => format!("PriSm5 {}, built from source: automatic updates are off", self.version),
        }
    }
}

/// This system's name among a manifest's packages; None where no package is made.
pub const PLATFORM: Option<&str> = if cfg!(all(windows, target_arch = "x86_64")) {
    Some("windows-x86_64")
} else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    Some("linux-x86_64")
} else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    Some("macos-arm64")
} else {
    None
};

// ---- The manifest ----

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
    pub version: String,
    pub build: u64,
    pub commit: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub channel: Option<Channel>,
    pub version: String,
    pub build: u64,
    pub date: String,
    pub notes: String,
    pub notes_url: String,
    pub packages: BTreeMap<String, Package>,
}

/// Reads a manifest (schema 1; fields it does not know are passed over).
pub fn parse(text: &str) -> Result<Manifest, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("the update information could not be read: {e}"))?;
    let s = |o: &serde_json::Value, k: &str| o.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    match v.get("schema").and_then(|x| x.as_u64()) {
        Some(1) => {}
        Some(n) => return Err(format!("the update information is in a newer format ({n}): download the new PriSm5 from its release page")),
        None => return Err("the update information has no format number".into()),
    }
    let mut packages = BTreeMap::new();
    if let Some(ps) = v.get("packages").and_then(|x| x.as_object()) {
        for (k, p) in ps {
            let pkg = Package {
                name: s(p, "name"),
                url: s(p, "url"),
                size: p.get("size").and_then(|x| x.as_u64()).unwrap_or(0),
                sha256: s(p, "sha256").to_ascii_lowercase(),
                version: s(p, "version"),
                build: p.get("build").and_then(|x| x.as_u64()).unwrap_or(0),
                commit: s(p, "commit").to_ascii_lowercase(),
            };
            // (An entry without what a download needs is left out, as if not published.)
            let whole = !pkg.url.is_empty() && pkg.size > 0 && pkg.sha256.len() == 64 && pkg.sha256.bytes().all(|b| b.is_ascii_hexdigit()) && pkg.build > 0 && !pkg.commit.is_empty();
            if whole {
                packages.insert(k.clone(), pkg);
            }
        }
    }
    Ok(Manifest {
        channel: Channel::from_key(&s(&v, "channel")),
        version: s(&v, "version"),
        build: v.get("build").and_then(|x| x.as_u64()).unwrap_or(0),
        date: s(&v, "date"),
        notes: s(&v, "notes"),
        notes_url: s(&v, "notes_url"),
        packages,
    })
}

/// A build the player may install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    pub channel: Channel,
    pub package: Package,
    pub date: String,
    pub notes: String,
    pub notes_url: String,
    /// From another channel than this build's.
    pub switch: bool,
    /// An older build than this one (a switch of channel can go back).
    pub older: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Offer(Offer),
    UpToDate,
    /// The manifest has no package for this system.
    NoPackage,
}

/// Whether `m`, the manifest of the `selected` channel, has a build for `own` to install: one of
/// another commit that is newer, or from the other channel than the one `own` was made for (which
/// may be older). A build from source is offered any other commit, which it cannot install.
pub fn decide(own: &Build, selected: Channel, m: &Manifest, platform: Option<&str>) -> Verdict {
    let Some(p) = platform.and_then(|k| m.packages.get(k)) else { return Verdict::NoPackage };
    if own.commit.as_deref() == Some(p.commit.as_str()) {
        return Verdict::UpToDate;
    }
    let offer = |older| {
        Verdict::Offer(Offer {
            channel: selected,
            package: p.clone(),
            date: m.date.clone(),
            notes: m.notes.clone(),
            notes_url: m.notes_url.clone(),
            switch: own.channel.is_some_and(|c| c != selected),
            older,
        })
    };
    match own.build {
        None => offer(false),
        Some(b) if p.build > b => offer(false),
        Some(b) if own.channel != Some(selected) => offer(p.build < b),
        Some(_) => Verdict::UpToDate,
    }
}

// ---- HTTP ----

fn agent() -> ureq::Agent {
    // (ring's provider has no post-quantum key exchange, hence rustls's deprecation; what is
    // fetched is public, and a package is installed only when its SHA-256 matches.)
    #[allow(deprecated)]
    let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(std::sync::Arc::new(rustls::crypto::ring::default_provider())).build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .user_agent(format!("PriSm5-OS/{}", Build::this().version))
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        // (A download that stalls for a minute ends with an error rather than waiting forever.)
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

/// The channel's manifest; None when there is none to read right now (404: no stable release
/// carries one yet, or a publish is replacing it).
pub fn fetch(channel: Channel) -> Result<Option<Manifest>, String> {
    let url = channel.manifest_url();
    let mut r = agent().get(&url).call().map_err(|e| format!("could not reach {}: {e}", host(&url)))?;
    match r.status().as_u16() {
        200 => {}
        404 => return Ok(None),
        s => return Err(format!("{} answered {s}", host(&url))),
    }
    let text = r.body_mut().with_config().limit(1 << 20).read_to_string().map_err(|e| format!("the update information did not arrive whole: {e}"))?;
    parse(&text).map(Some)
}

fn host(url: &str) -> &str {
    url.split("://").nth(1).and_then(|r| r.split('/').next()).unwrap_or(url)
}

/// The package's file name in the updates folder (a plain name; anything else is not trusted as
/// one).
fn file_name(p: &Package) -> String {
    let ok = !p.name.is_empty() && !p.name.starts_with('.') && !p.name.contains(['/', '\\', ':']) && p.name.len() < 200;
    if ok { p.name.clone() } else { format!("PriSm5-build-{}.package", p.build) }
}

/// Downloads the package into `dir` (`done`: bytes so far; `stop` ends it), checked for its size
/// and SHA-256. A copy downloaded and checked before is used again.
pub fn download(p: &Package, dir: &Path, done: &AtomicU64, stop: &AtomicBool) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let file = dir.join(file_name(p));
    if verify(&file, p).is_ok() {
        done.store(p.size, Ordering::Relaxed);
        return Ok(file);
    }
    let part = dir.join(format!("{}.part", file_name(p)));
    let r = agent().get(&p.url).call().map_err(|e| format!("the download could not start: {e}"))?;
    if r.status().as_u16() != 200 {
        return Err(format!("the download answered {}", r.status().as_u16()));
    }
    let mut body = r.into_body().into_reader();
    let mut out = fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let mut buf = vec![0u8; 1 << 16];
    let mut have = 0u64;
    let failed = |e: String| {
        let _ = fs::remove_file(&part);
        Err(e)
    };
    loop {
        if stop.load(Ordering::Relaxed) {
            drop(out);
            return failed("the download was stopped".into());
        }
        let n = match body.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                drop(out);
                return failed(format!("the download broke off: {e}"));
            }
        };
        have += n as u64;
        if have > p.size {
            drop(out);
            return failed("the download is larger than announced".into());
        }
        if let Err(e) = out.write_all(&buf[..n]) {
            drop(out);
            return failed(format!("{}: {e}", part.display()));
        }
        done.store(have, Ordering::Relaxed);
    }
    if let Err(e) = out.sync_all() {
        drop(out);
        return failed(format!("{}: {e}", part.display()));
    }
    drop(out);
    if let Err(e) = verify(&part, p) {
        return failed(e);
    }
    fs::rename(&part, &file).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(file)
}

/// The file's SHA-256 in hex.
pub fn sha256_of(path: &Path) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Whether `path` is the package: its size and SHA-256.
pub fn verify(path: &Path, p: &Package) -> Result<(), String> {
    let size = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    if size != p.size {
        return Err(format!("the download has {size} bytes, not the {} announced", p.size));
    }
    let sum = sha256_of(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !sum.eq_ignore_ascii_case(&p.sha256) {
        return Err("the download's SHA-256 checksum does not match: it was not installed".into());
    }
    Ok(())
}

// ---- Packages unpacked ----

/// An archive entry's name as a path inside the folder it is unpacked into: relative, with no
/// `..`, root or drive (or None: not unpacked).
fn safe_rel(name: &str) -> Option<PathBuf> {
    let name = name.replace('\\', "/");
    if name.starts_with('/') || name.contains(':') {
        return None;
    }
    let mut out = PathBuf::new();
    for part in name.split('/').filter(|p| !p.is_empty() && *p != ".") {
        out.push(part);
    }
    let plain = out.components().all(|c| matches!(c, Component::Normal(_)));
    (plain && out.components().next().is_some()).then_some(out)
}

fn write_file(to: &Path, rel: &Path, data: &mut dyn Read, mode: Option<u32>) -> Result<(), String> {
    let path = to.join(rel);
    if let Some(d) = path.parent() {
        fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let mut f = fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    io::copy(data, &mut f).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(unix)]
    if let Some(m) = mode {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(m & 0o777)).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    let _ = mode;
    Ok(())
}

fn le16(b: &[u8], at: usize) -> u64 {
    u16::from_le_bytes([b[at], b[at + 1]]) as u64
}

fn le32(b: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as u64
}

/// Unpacks a .zip (stored or deflated entries, no Zip64: packages are far below 4 GB) into
/// `to`; the files' paths inside it. Each entry's CRC-32 is checked.
pub fn unzip(zip: &Path, to: &Path) -> Result<Vec<PathBuf>, String> {
    let bad = |what: &str| format!("the package is not a usable .zip ({what})");
    let mut f = fs::File::open(zip).map_err(|e| format!("{}: {e}", zip.display()))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let tail_len = len.min(65_557);
    let mut tail = vec![0u8; tail_len as usize];
    f.seek(SeekFrom::Start(len - tail_len)).and_then(|_| f.read_exact(&mut tail)).map_err(|e| e.to_string())?;
    let end = (0..tail.len().saturating_sub(21)).rev().find(|&i| tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06]).ok_or_else(|| bad("no directory"))?;
    let (count, cd_size, cd_at) = (le16(&tail, end + 10), le32(&tail, end + 12), le32(&tail, end + 16));
    if count == 0xffff || cd_at == 0xffff_ffff || cd_at + cd_size > len {
        return Err(bad("Zip64 or a broken directory"));
    }
    let mut cd = vec![0u8; cd_size as usize];
    f.seek(SeekFrom::Start(cd_at)).and_then(|_| f.read_exact(&mut cd)).map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    let mut at = 0usize;
    for _ in 0..count {
        if at + 46 > cd.len() || cd[at..at + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err(bad("a broken directory entry"));
        }
        let (made_by, method, crc, csize, usize_) = (le16(&cd, at + 4) >> 8, le16(&cd, at + 10), le32(&cd, at + 16), le32(&cd, at + 20), le32(&cd, at + 24));
        let (nlen, xlen, clen) = (le16(&cd, at + 28) as usize, le16(&cd, at + 30) as usize, le16(&cd, at + 32) as usize);
        let (attrs, local) = (le32(&cd, at + 38), le32(&cd, at + 42));
        let name = String::from_utf8_lossy(cd.get(at + 46..at + 46 + nlen).ok_or_else(|| bad("a broken name"))?).into_owned();
        at += 46 + nlen + xlen + clen;
        if name.ends_with('/') || name.ends_with('\\') {
            continue;
        }
        let rel = safe_rel(&name).ok_or_else(|| bad(&format!("an unsafe name, {name}")))?;
        let mut lh = [0u8; 30];
        f.seek(SeekFrom::Start(local)).and_then(|_| f.read_exact(&mut lh)).map_err(|e| e.to_string())?;
        if lh[..4] != [0x50, 0x4b, 0x03, 0x04] {
            return Err(bad("a broken entry"));
        }
        let data_at = local + 30 + le16(&lh, 26) + le16(&lh, 28);
        f.seek(SeekFrom::Start(data_at)).map_err(|e| e.to_string())?;
        let raw = (&mut f).take(csize);
        let inner: Box<dyn Read + '_> = match method {
            0 => Box::new(raw),
            8 => Box::new(flate2::read::DeflateDecoder::new(raw)),
            m => return Err(bad(&format!("compression method {m}"))),
        };
        let mut crc_r = CrcRead { inner, crc: flate2::Crc::new() };
        // (Unix permissions when it was made on a Unix system.)
        let mode = (made_by == 3).then_some((attrs >> 16) as u32).filter(|m| *m != 0);
        write_file(to, &rel, &mut crc_r, mode)?;
        if crc_r.crc.sum() as u64 != crc || crc_r.crc.amount() as u64 != usize_ {
            return Err(bad(&format!("{name} does not match its checksum")));
        }
        files.push(rel);
    }
    Ok(files)
}

struct CrcRead<'a> {
    inner: Box<dyn Read + 'a>,
    crc: flate2::Crc,
}

impl Read for CrcRead<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.crc.update(&buf[..n]);
        Ok(n)
    }
}

fn octal(b: &[u8]) -> u64 {
    // (GNU tar's base-256 sizes, for files past 8 GB, are not met in a package.)
    let s = String::from_utf8_lossy(b);
    u64::from_str_radix(s.trim_matches(|c: char| c == '\0' || c == ' '), 8).unwrap_or(0)
}

/// Unpacks a .tar.gz into `to` (`strip_top`: without the first folder of each name, as the Linux
/// package's `PriSm5-<version>/`); the files' paths inside it, with their permissions. Links and
/// other special entries are passed over (a package has none).
pub fn untar_gz(tgz: &Path, to: &Path, strip_top: bool) -> Result<Vec<PathBuf>, String> {
    let bad = |what: &str| format!("the package is not a usable .tar.gz ({what})");
    let f = fs::File::open(tgz).map_err(|e| format!("{}: {e}", tgz.display()))?;
    let mut r = flate2::read::MultiGzDecoder::new(io::BufReader::new(f));
    let mut files = Vec::new();
    let mut long_name: Option<String> = None;
    let mut h = [0u8; 512];
    loop {
        r.read_exact(&mut h).map_err(|e| bad(&e.to_string()))?;
        if h.iter().all(|b| *b == 0) {
            break;
        }
        let size = octal(&h[124..136]);
        let kind = h[156];
        let field = |b: &[u8]| String::from_utf8_lossy(b.split(|c| *c == 0).next().unwrap_or(b)).into_owned();
        let mut name = field(&h[0..100]);
        if &h[257..262] == b"ustar" {
            let prefix = field(&h[345..500]);
            if !prefix.is_empty() {
                name = format!("{prefix}/{name}");
            }
        }
        let padded = size.div_ceil(512) * 512;
        let mut data = (&mut r).take(size);
        match kind {
            // (GNU's long name, pax's path: the next entry's name.)
            b'L' => {
                let mut v = Vec::new();
                data.read_to_end(&mut v).map_err(|e| bad(&e.to_string()))?;
                long_name = Some(String::from_utf8_lossy(v.split(|c| *c == 0).next().unwrap_or(&v)).into_owned());
            }
            b'x' => {
                let mut v = String::new();
                data.read_to_string(&mut v).map_err(|e| bad(&e.to_string()))?;
                for rec in v.lines() {
                    if let Some(p) = rec.split_once(' ').and_then(|(_, kv)| kv.strip_prefix("path=")) {
                        long_name = Some(p.to_string());
                    }
                }
            }
            b'0' | 0 | b'7' => {
                let name = long_name.take().unwrap_or(name);
                let rel = safe_rel(&name).ok_or_else(|| bad(&format!("an unsafe name, {name}")))?;
                let rel = if strip_top {
                    let mut c = rel.components();
                    c.next();
                    let rest = c.as_path().to_path_buf();
                    if rest.as_os_str().is_empty() {
                        return Err(bad(&format!("{name} is outside the package's folder")));
                    }
                    rest
                } else {
                    rel
                };
                write_file(to, &rel, &mut data, Some(octal(&h[100..108]) as u32))?;
                files.push(rel);
            }
            _ => {
                long_name = None;
                io::copy(&mut data, &mut io::sink()).map_err(|e| bad(&e.to_string()))?;
            }
        }
        // (The rest of the entry's last block.)
        io::copy(&mut data, &mut io::sink()).map_err(|e| bad(&e.to_string()))?;
        io::copy(&mut (&mut r).take(padded - size), &mut io::sink()).map_err(|e| bad(&e.to_string()))?;
    }
    Ok(files)
}

// ---- Where this install is, staged and swapped ----

/// The folder a package is unpacked into, inside the install (same drive, same rights).
pub const STAGING: &str = ".prism5-update";
/// The list of the files an update replaced (`<name>.old`), removed at the next start.
pub const OLD_LIST: &str = ".prism5-update-old";

/// What an update replaces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// Windows and Linux: the files in the program's folder (`strip_top`: the package has a top
    /// folder, Linux's).
    Files { install: PathBuf, exe: String, strip_top: bool },
    /// macOS: the app bundle.
    Bundle { bundle: PathBuf },
}

/// The app bundle the program `exe` is in (`<x>.app/Contents/MacOS/<exe>`).
pub fn bundle_of(exe: &Path) -> Option<PathBuf> {
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    let app = contents.parent()?;
    let ok = macos.file_name()? == "MacOS" && contents.file_name()? == "Contents" && app.extension()? == "app";
    ok.then(|| app.to_path_buf())
}

/// What this running program would update, or why it cannot be.
pub fn target() -> Result<Target, String> {
    let exe = std::env::current_exe().map_err(|e| format!("PriSm5 cannot tell where it is installed ({e})"))?;
    let exe = exe.canonicalize().unwrap_or(exe);
    if cfg!(target_os = "macos") {
        let Some(bundle) = bundle_of(&exe) else {
            return Err(format!("PriSm5 is not running from its app (PriSm5.app) but from {}: update it by hand.", exe.display()));
        };
        if bundle.to_string_lossy().contains("/AppTranslocation/") {
            return Err("macOS runs PriSm5 from a temporary copy: move PriSm5.app to Applications (or another folder of yours) first, then open it from there.".into());
        }
        return Ok(Target::Bundle { bundle });
    }
    let install = exe.parent().ok_or("PriSm5 cannot tell where it is installed")?.to_path_buf();
    let name = exe.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(Target::Files { install, exe: name, strip_top: cfg!(target_os = "linux") })
}

impl Target {
    /// The folder an update writes in.
    pub fn folder(&self) -> PathBuf {
        match self {
            Target::Files { install, .. } => install.clone(),
            Target::Bundle { bundle } => bundle.parent().map(Path::to_path_buf).unwrap_or_default(),
        }
    }
}

/// Whether this program can write in `dir` (a file made and removed).
pub fn writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".prism5-write-test-{}", std::process::id()));
    let ok = fs::File::create(&probe).is_ok();
    let _ = fs::remove_file(&probe);
    ok
}

/// A package unpacked beside the install, ready to be swapped in.
#[derive(Clone, Debug)]
pub enum Staged {
    Files { install: PathBuf, staging: PathBuf, files: Vec<PathBuf> },
    Bundle { bundle: PathBuf, staged: PathBuf },
}

/// Unpacks the downloaded package `pkg` beside the install.
pub fn stage(t: &Target, pkg: &Path) -> Result<Staged, String> {
    match t {
        Target::Files { install, exe, strip_top } => {
            let staging = install.join(STAGING);
            let _ = fs::remove_dir_all(&staging);
            fs::create_dir_all(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
            let name = pkg.to_string_lossy().to_lowercase();
            let r = if name.ends_with(".zip") {
                unzip(pkg, &staging)
            } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
                untar_gz(pkg, &staging, *strip_top)
            } else {
                Err(format!("{} is not a package for this system", pkg.display()))
            };
            let files = r.and_then(|files| {
                if files.iter().any(|f| f.as_os_str() == exe.as_str()) {
                    Ok(files)
                } else {
                    Err(format!("the package has no {exe}"))
                }
            });
            match files {
                Ok(files) => Ok(Staged::Files { install: install.clone(), staging, files }),
                Err(e) => {
                    let _ = fs::remove_dir_all(&staging);
                    Err(e)
                }
            }
        }
        Target::Bundle { bundle } => stage_bundle(pkg, bundle),
    }
}

/// `<name>.old` for `path`; an older one left there removed first (or the next free
/// `<name>.<n>.old` when it cannot be).
fn old_name(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let first = path.with_file_name(format!("{name}.old"));
    if fs::symlink_metadata(&first).is_err() || fs::remove_file(&first).is_ok() {
        return first;
    }
    (1..100).map(|n| path.with_file_name(format!("{name}.{n}.old"))).find(|p| fs::symlink_metadata(p).is_err()).unwrap_or(first)
}

enum Done {
    Dir(PathBuf),
    Old { cur: PathBuf, old: PathBuf },
    New { from: PathBuf, to: PathBuf },
}

/// Each of `files` (paths inside `staging` and `install`) moved into the install by renames, the
/// file it replaces renamed to `<name>.old` first (a running program can be). Nothing else in the
/// install is touched. On an error every rename made is undone, in reverse, and the error
/// returned. `rename` is `fs::rename` (a test's own makes one fail). The `.old` files' paths
/// inside the install.
pub fn swap_in(staging: &Path, install: &Path, files: &[PathBuf], rename: &mut dyn FnMut(&Path, &Path) -> io::Result<()>) -> io::Result<Vec<PathBuf>> {
    let mut done = Vec::new();
    let mut olds = Vec::new();
    let mut result = Ok(());
    'files: for f in files {
        let (from, to) = (staging.join(f), install.join(f));
        // (The folders it needs that are not there yet: lib/, upscalers/.)
        let mut missing = Vec::new();
        for a in to.ancestors().skip(1) {
            if a == install || a.exists() {
                break;
            }
            missing.push(a.to_path_buf());
        }
        for d in missing.into_iter().rev() {
            if let Err(e) = fs::create_dir(&d) {
                result = Err(e);
                break 'files;
            }
            done.push(Done::Dir(d));
        }
        if let Ok(m) = fs::symlink_metadata(&to) {
            if m.is_dir() {
                result = Err(io::Error::other(format!("{} is a folder", to.display())));
                break;
            }
            let old = old_name(&to);
            if let Err(e) = rename(&to, &old) {
                result = Err(io::Error::new(e.kind(), format!("{}: {e}", to.display())));
                break;
            }
            olds.push(old.strip_prefix(install).unwrap_or(&old).to_path_buf());
            done.push(Done::Old { cur: to.clone(), old });
        }
        if let Err(e) = rename(&from, &to) {
            result = Err(io::Error::new(e.kind(), format!("{}: {e}", to.display())));
            break;
        }
        done.push(Done::New { from, to });
    }
    if let Err(e) = result {
        for d in done.into_iter().rev() {
            let _ = match d {
                Done::New { from, to } => fs::rename(to, from),
                Done::Old { cur, old } => fs::rename(old, cur),
                Done::Dir(d) => fs::remove_dir(d),
            };
        }
        return Err(e);
    }
    Ok(olds)
}

/// The staged update swapped in; the staging folder removed, the replaced files listed for the
/// next start to remove.
pub fn apply(s: &Staged) -> Result<(), String> {
    match s {
        Staged::Files { install, staging, files } => {
            let olds = swap_in(staging, install, files, &mut |a, b| fs::rename(a, b)).map_err(|e| format!("the update could not be put in place ({e}); PriSm5 was left as it was"))?;
            let _ = fs::remove_dir_all(staging);
            let mut list = read_old_list(install);
            list.extend(olds);
            write_old_list(install, &list);
            Ok(())
        }
        Staged::Bundle { bundle, staged } => swap_bundle(bundle, staged, &mut |a, b| fs::rename(a, b)).map(|_| ()).map_err(|e| format!("the update could not be put in place ({e}); PriSm5 was left as it was")),
    }
}

fn read_old_list(install: &Path) -> Vec<PathBuf> {
    fs::read_to_string(install.join(OLD_LIST)).unwrap_or_default().lines().filter_map(safe_rel).collect()
}

fn write_old_list(install: &Path, list: &[PathBuf]) {
    let path = install.join(OLD_LIST);
    if list.is_empty() {
        let _ = fs::remove_file(path);
    } else {
        let text: String = list.iter().map(|p| format!("{}\n", p.to_string_lossy().replace('\\', "/"))).collect();
        let _ = fs::write(path, text);
    }
}

/// At the start: what an update left behind removed (the files it replaced, a staging folder or
/// bundle); what was removed, said.
pub fn clean_up(t: &Target) -> Vec<String> {
    let mut said = Vec::new();
    match t {
        Target::Files { install, .. } => {
            let mut kept = Vec::new();
            for rel in read_old_list(install) {
                let p = install.join(&rel);
                match fs::remove_file(&p) {
                    Ok(()) => said.push(format!("removed {}", p.display())),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => kept.push(rel),
                }
            }
            write_old_list(install, &kept);
            let staging = install.join(STAGING);
            if staging.exists() && fs::remove_dir_all(&staging).is_ok() {
                said.push(format!("removed {}", staging.display()));
            }
        }
        Target::Bundle { bundle } => {
            for which in ["old", "new"] {
                let p = beside(bundle, which);
                if p.exists() && fs::remove_dir_all(&p).is_ok() {
                    said.push(format!("removed {}", p.display()));
                }
            }
        }
    }
    said
}

/// `.<name>.app.<which>` beside the bundle.
fn beside(bundle: &Path, which: &str) -> PathBuf {
    let name = bundle.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    bundle.with_file_name(format!(".{name}.{which}"))
}

/// The new bundle `staged` given the running one's name, the running one renamed to
/// `.<name>.app.old` (removed at the next start); undone when the second rename fails.
pub fn swap_bundle(bundle: &Path, staged: &Path, rename: &mut dyn FnMut(&Path, &Path) -> io::Result<()>) -> io::Result<PathBuf> {
    let old = beside(bundle, "old");
    if old.exists() {
        fs::remove_dir_all(&old)?;
    }
    rename(bundle, &old)?;
    if let Err(e) = rename(staged, bundle) {
        fs::rename(&old, bundle)?;
        return Err(e);
    }
    Ok(old)
}

/// macOS: the disk image attached read-only (never shown in Finder), its app copied beside the
/// running one as `.<name>.app.new`, the image detached.
fn stage_bundle(dmg: &Path, bundle: &Path) -> Result<Staged, String> {
    use std::process::{Command, Stdio};
    let staged = beside(bundle, "new");
    let _ = fs::remove_dir_all(&staged);
    let mnt = dmg.with_file_name(format!("mount-{}", std::process::id()));
    let _ = fs::create_dir_all(&mnt);
    let run = |c: &mut Command| c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output().map_err(|e| e.to_string()).and_then(|o| if o.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&o.stderr).trim().to_string()) });
    run(Command::new("/usr/bin/hdiutil").args(["attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint"]).arg(&mnt).arg(dmg)).map_err(|e| format!("the disk image could not be opened: {e}"))?;
    let r = (|| {
        let apps: Vec<PathBuf> = fs::read_dir(&mnt).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "app") && !p.is_symlink() && p.is_dir()).collect();
        let app = apps.iter().find(|p| p.file_name().is_some_and(|n| n == "PriSm5.app")).or(apps.first()).ok_or("the disk image holds no app")?;
        run(Command::new("/usr/bin/ditto").arg(app).arg(&staged)).map_err(|e| format!("the app could not be copied out of the disk image: {e}"))?;
        if !staged.join("Contents/MacOS/prism5-os").is_file() {
            return Err("the disk image's app has no prism5-os".to_string());
        }
        Ok(())
    })();
    if run(Command::new("/usr/bin/hdiutil").arg("detach").arg(&mnt)).is_err() {
        let _ = run(Command::new("/usr/bin/hdiutil").args(["detach", "-force"]).arg(&mnt));
    }
    let _ = fs::remove_dir(&mnt);
    match r {
        Ok(()) => Ok(Staged::Bundle { bundle: bundle.to_path_buf(), staged }),
        Err(e) => {
            let _ = fs::remove_dir_all(&staged);
            Err(e)
        }
    }
}

/// The updated PriSm5 started on its own (`args`: this start's, without one-shot ones);
/// `--updated` tells it to wait for this one to end.
pub fn relaunch(t: &Target, args: &[String]) -> io::Result<()> {
    use std::process::{Command, Stdio};
    let mut c = match t {
        Target::Bundle { bundle } => {
            let mut c = Command::new("/usr/bin/open");
            c.arg("-n");
            // (`open` starts it with the session's environment: the settings layout and the test
            // manifests this one was given go with it.)
            for var in ["DSPORT_HOME", "PRISM5_UPDATE_URL_DEV", "PRISM5_UPDATE_URL_STABLE"] {
                if let Some(v) = std::env::var_os(var) {
                    let mut kv = std::ffi::OsString::from(format!("{var}="));
                    kv.push(v);
                    c.arg("--env").arg(kv);
                }
            }
            c.arg(bundle).arg("--args");
            c
        }
        Target::Files { install, exe, .. } => {
            let mut c = Command::new(install.join(exe));
            c.current_dir(install);
            c
        }
    };
    c.arg("--updated").args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: it outlives this one, with no console.
        c.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    c.spawn().map(|_| ())
}

// ---- Times and the log ----

/// "2026-12-22T15:00:00Z" as seconds since 1970.
pub fn parse_date(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() < 19 || b[4] != b'-' || b[7] != b'-' || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let n = |r: std::ops::Range<usize>| s.get(r).and_then(|x| x.parse::<i64>().ok());
    let (y, m, d, hh, mm, ss) = (n(0..4)?, n(5..7)?, n(8..10)?, n(11..13)?, n(14..16)?, n(17..19)?);
    // (Days from civil, Howard Hinnant's.)
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some((era * 146_097 + doe - 719_468) * 86_400 + hh * 3600 + mm * 60 + ss)
}

/// How long ago `date` was: "2 h ago".
pub fn ago(date: &str) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    match parse_date(date).map(|t| now - t) {
        None => String::new(),
        Some(s) if s < 120 => "just now".into(),
        Some(s) if s < 7200 => format!("{} min ago", s / 60),
        Some(s) if s < 2 * 86_400 => format!("{} h ago", s / 3600),
        Some(s) => format!("{} days ago", s / 86_400),
    }
}

/// A line in `<cache>/os-logs/updates.log`.
pub fn log(paths: &dsconfig::paths::Paths, line: &str) {
    let dir = paths.cache.join("os-logs");
    let _ = fs::create_dir_all(&dir);
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(dir.join("updates.log")) {
        let _ = writeln!(f, "{} {line}", dsconfig::utc_stamp());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("prism5-update-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn manifest(build: u64, commit: &str) -> String {
        format!(
            r#"{{"schema": 1, "channel": "dev", "version": "0.3.0-dev.{build}", "build": {build}, "commit": "{commit}",
               "date": "2026-12-22T15:00:00Z", "notes": "one\ntwo", "notes_url": "https://example.invalid/dev", "new_field": [1, 2],
               "packages": {{
                 "windows-x86_64": {{"name": "a.zip", "url": "https://x/a.zip", "size": 10, "sha256": "{SHA}", "version": "v", "build": {build}, "commit": "{commit}", "extra": true}},
                 "linux-x86_64": {{"name": "a.tar.gz", "url": "https://x/a.tgz", "size": 10, "sha256": "{SHA}", "version": "v", "build": {build}, "commit": "{commit}"}},
                 "macos-arm64": {{"name": "a.dmg", "url": "https://x/a.dmg", "size": 10, "sha256": "{SHA}", "version": "v", "build": {b2}, "commit": "older"}}
               }}}}"#,
            b2 = build - 3
        )
    }

    #[test]
    fn manifests_are_read_with_unknown_fields_and_a_missing_platform() {
        let m = parse(&manifest(812, "abc")).unwrap();
        assert_eq!((m.channel, m.build, m.notes.as_str()), (Some(Channel::Dev), 812, "one\ntwo"));
        assert_eq!(m.packages["macos-arm64"].build, 809);
        assert_eq!(m.packages["windows-x86_64"].sha256, SHA);
        let own = Build { version: "x".into(), channel: Some(Channel::Dev), build: Some(1), commit: Some("c".into()) };
        assert_eq!(decide(&own, Channel::Dev, &m, Some("freebsd-riscv")), Verdict::NoPackage);
        assert_eq!(decide(&own, Channel::Dev, &m, None), Verdict::NoPackage);
        assert!(parse(r#"{"schema": 2}"#).unwrap_err().contains("newer format"));
        assert!(parse("<html>").is_err());
        // (An entry without a checksum is not offered.)
        let m = parse(r#"{"schema": 1, "packages": {"linux-x86_64": {"name": "a", "url": "u", "size": 1, "build": 3, "commit": "c"}}}"#).unwrap();
        assert!(m.packages.is_empty());
    }

    #[test]
    fn the_decision_table() {
        let m = parse(&manifest(812, "new")).unwrap();
        let p = Some("linux-x86_64");
        let b = |ch, build, commit: &str| Build { version: "x".into(), channel: Some(ch), build: Some(build), commit: Some(commit.into()) };
        let offer = |v: Verdict| match v {
            Verdict::Offer(o) => Some((o.package.build, o.switch, o.older)),
            _ => None,
        };
        // The same commit: up to date (whatever the build numbers say).
        assert_eq!(decide(&b(Channel::Dev, 812, "new"), Channel::Dev, &m, p), Verdict::UpToDate);
        assert_eq!(decide(&b(Channel::Stable, 700, "new"), Channel::Dev, &m, p), Verdict::UpToDate);
        // A newer build.
        assert_eq!(offer(decide(&b(Channel::Dev, 800, "old"), Channel::Dev, &m, p)), Some((812, false, false)));
        // An older build on the same channel: never offered.
        assert_eq!(decide(&b(Channel::Dev, 900, "later"), Channel::Dev, &m, p), Verdict::UpToDate);
        // The channel switched: offered, older or newer.
        assert_eq!(offer(decide(&b(Channel::Stable, 900, "rel"), Channel::Dev, &m, p)), Some((812, true, true)));
        assert_eq!(offer(decide(&b(Channel::Stable, 700, "rel"), Channel::Dev, &m, p)), Some((812, true, false)));
        // Built from source: offered (it cannot install it), never "older".
        let src = Build { version: "x".into(), channel: None, build: None, commit: None };
        assert_eq!(offer(decide(&src, Channel::Dev, &m, p)), Some((812, false, false)));
        assert!(!src.packaged() && src.text().contains("built from source"));
        assert_eq!(b(Channel::Dev, 812, "a1b2c3d4e5f6").text(), "PriSm5 x (developer, a1b2c3d4)");
        // The macOS package may be an older build than the manifest's: its own numbers decide.
        assert_eq!(offer(decide(&b(Channel::Dev, 810, "x"), Channel::Dev, &m, Some("macos-arm64"))), None);
        assert_eq!(offer(decide(&b(Channel::Dev, 808, "x"), Channel::Dev, &m, Some("macos-arm64"))), Some((809, false, false)));
    }

    #[test]
    fn a_download_with_the_wrong_checksum_or_size_is_refused() {
        let d = tmp("sha");
        let f = d.join("pkg.zip");
        fs::write(&f, b"hello").unwrap();
        let good = sha256_of(&f).unwrap();
        assert_eq!(good, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");
        let p = Package { name: "pkg.zip".into(), url: String::new(), size: 5, sha256: good.clone(), version: String::new(), build: 2, commit: "c".into() };
        assert!(verify(&f, &p).is_ok());
        assert!(verify(&f, &Package { sha256: SHA.into(), ..p.clone() }).unwrap_err().contains("checksum"));
        assert!(verify(&f, &Package { size: 6, ..p.clone() }).unwrap_err().contains("bytes"));
        assert!(verify(&d.join("none"), &p).is_err());
        // (A name that is not a plain file name is not used as one.)
        assert_eq!(file_name(&Package { name: "../x".into(), ..p }), "PriSm5-build-2.package");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn entry_names_stay_inside() {
        assert_eq!(safe_rel("a\\b/c.exe"), Some(PathBuf::from("a/b/c.exe")));
        assert_eq!(safe_rel("./a"), Some(PathBuf::from("a")));
        for bad in ["../a", "a/../../b", "/etc/x", "C:\\x", "", "."] {
            assert_eq!(safe_rel(bad), None, "{bad}");
        }
    }

    /// A .zip as Windows' Compress-Archive makes them: no top folder, deflated and stored entries.
    fn make_zip(path: &Path, entries: &[(&str, &[u8], bool)]) {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data, deflate) in entries {
            let mut crc = flate2::Crc::new();
            crc.update(data);
            let body = if *deflate {
                let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                e.write_all(data).unwrap();
                e.finish().unwrap()
            } else {
                data.to_vec()
            };
            let at = out.len() as u32;
            let method: u16 = if *deflate { 8 } else { 0 };
            let common = |v: &mut Vec<u8>| {
                v.extend(20u16.to_le_bytes());
                v.extend(0u16.to_le_bytes());
                v.extend(method.to_le_bytes());
                v.extend([0u8; 4]);
                v.extend(crc.sum().to_le_bytes());
                v.extend((body.len() as u32).to_le_bytes());
                v.extend((data.len() as u32).to_le_bytes());
                v.extend((name.len() as u16).to_le_bytes());
                v.extend(0u16.to_le_bytes());
            };
            out.extend([0x50, 0x4b, 0x03, 0x04]);
            common(&mut out);
            out.extend(name.as_bytes());
            out.extend(&body);
            cd.extend([0x50, 0x4b, 0x01, 0x02]);
            cd.extend(20u16.to_le_bytes());
            common(&mut cd);
            // (Comment length, disk, internal and external attributes.)
            cd.extend([0u8; 10]);
            cd.extend(at.to_le_bytes());
            cd.extend(name.as_bytes());
        }
        let cd_at = out.len() as u32;
        out.extend(&cd);
        out.extend([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((cd.len() as u32).to_le_bytes());
        out.extend(cd_at.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        fs::write(path, out).unwrap();
    }

    /// A .tar.gz as GNU tar makes the Linux package (a top folder, its own permissions).
    fn make_tgz(path: &Path, entries: &[(&str, &[u8], u32)]) {
        let mut tar = Vec::new();
        for (name, data, mode) in entries {
            let mut h = [0u8; 512];
            h[..name.len()].copy_from_slice(name.as_bytes());
            let dir = name.ends_with('/');
            h[100..108].copy_from_slice(format!("{mode:07o}\0").as_bytes());
            h[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
            h[156] = if dir { b'5' } else { b'0' };
            h[257..263].copy_from_slice(b"ustar ");
            h[148..156].copy_from_slice(b"        ");
            let sum: u32 = h.iter().map(|b| *b as u32).sum();
            h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
            tar.extend(h);
            tar.extend(*data);
            tar.extend(vec![0u8; data.len().div_ceil(512) * 512 - data.len()]);
        }
        tar.extend([0u8; 1024]);
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(&tar).unwrap();
        fs::write(path, e.finish().unwrap()).unwrap();
    }

    #[test]
    fn packages_unpack() {
        let d = tmp("unpack");
        make_zip(&d.join("p.zip"), &[("prism5-os.exe", b"new os".as_slice(), true), ("upscalers\\libxess.dll", b"xess", false), ("README.txt", b"read me", true)]);
        let mut files = unzip(&d.join("p.zip"), &d.join("z")).unwrap();
        files.sort();
        assert_eq!(files, [PathBuf::from("README.txt"), "prism5-os.exe".into(), "upscalers/libxess.dll".into()]);
        assert_eq!(fs::read(d.join("z/upscalers/libxess.dll")).unwrap(), b"xess");
        assert_eq!(fs::read(d.join("z/prism5-os.exe")).unwrap(), b"new os");
        make_zip(&d.join("evil.zip"), &[("../evil", b"x".as_slice(), false)]);
        assert!(unzip(&d.join("evil.zip"), &d.join("e")).is_err());
        assert!(!d.join("evil").exists());

        make_tgz(&d.join("p.tar.gz"), &[("PriSm5-0.3.0/", b"", 0o755), ("PriSm5-0.3.0/prism5-os", b"elf", 0o755), ("PriSm5-0.3.0/lib/libSDL3.so.0", b"so", 0o644)]);
        let mut files = untar_gz(&d.join("p.tar.gz"), &d.join("t"), true).unwrap();
        files.sort();
        assert_eq!(files, [PathBuf::from("lib/libSDL3.so.0"), "prism5-os".into()]);
        assert_eq!(fs::read(d.join("t/prism5-os")).unwrap(), b"elf");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(d.join("t/prism5-os")).unwrap().permissions().mode() & 0o777, 0o755);
            assert_eq!(fs::metadata(d.join("t/lib/libSDL3.so.0")).unwrap().permissions().mode() & 0o777, 0o644);
        }
        // (Staged: the package must hold the program.)
        let t = Target::Files { install: d.join("inst"), exe: "prism5-os".into(), strip_top: true };
        fs::create_dir_all(d.join("inst")).unwrap();
        assert!(matches!(stage(&t, &d.join("p.tar.gz")), Ok(Staged::Files { .. })));
        let t2 = Target::Files { install: d.join("inst"), exe: "other".into(), strip_top: true };
        assert!(stage(&t2, &d.join("p.tar.gz")).unwrap_err().contains("no other"));
        assert!(!d.join("inst").join(STAGING).exists());
        let _ = fs::remove_dir_all(&d);
    }

    fn install(d: &Path) -> (PathBuf, PathBuf, Vec<PathBuf>) {
        let (inst, stg) = (d.join("PriSm5"), d.join("PriSm5").join(STAGING));
        fs::create_dir_all(inst.join("upscalers")).unwrap();
        fs::create_dir_all(stg.join("upscalers")).unwrap();
        fs::create_dir_all(stg.join("lib")).unwrap();
        for (f, t) in [("prism5-os.exe", "old os"), ("prism5.exe", "old game"), ("upscalers/libxess.dll", "old xess"), ("upscalers/nvngx_dlss.dll", "player's dlss"), ("notes.txt", "player's")] {
            fs::write(inst.join(f), t).unwrap();
        }
        let files: Vec<PathBuf> = ["prism5-os.exe", "prism5.exe", "upscalers/libxess.dll", "lib/libSDL3.so.0"].iter().map(PathBuf::from).collect();
        for f in &files {
            fs::write(stg.join(f), format!("new {}", f.display())).unwrap();
        }
        (inst, stg, files)
    }

    #[test]
    fn files_swap_in_and_the_players_own_stay() {
        let d = tmp("swap");
        let (inst, stg, files) = install(&d);
        let olds = swap_in(&stg, &inst, &files, &mut |a, b| fs::rename(a, b)).unwrap();
        assert_eq!(olds.len(), 3);
        for f in &files {
            assert_eq!(fs::read_to_string(inst.join(f)).unwrap(), format!("new {}", f.display()));
        }
        assert_eq!(fs::read_to_string(inst.join("prism5-os.exe.old")).unwrap(), "old os");
        assert_eq!(fs::read_to_string(inst.join("upscalers/nvngx_dlss.dll")).unwrap(), "player's dlss");
        assert_eq!(fs::read_to_string(inst.join("notes.txt")).unwrap(), "player's");
        // The next start removes what it replaced, and only that.
        write_old_list(&inst, &olds);
        fs::create_dir_all(inst.join(STAGING)).unwrap();
        let t = Target::Files { install: inst.clone(), exe: "prism5-os.exe".into(), strip_top: false };
        assert_eq!(clean_up(&t).len(), 4);
        assert!(!inst.join("prism5-os.exe.old").exists() && !inst.join("upscalers/libxess.dll.old").exists());
        assert!(!inst.join(OLD_LIST).exists() && !inst.join(STAGING).exists());
        assert!(inst.join("upscalers/nvngx_dlss.dll").exists() && inst.join("notes.txt").exists() && inst.join("prism5-os.exe").exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_failed_rename_rolls_everything_back() {
        for fail_at in 1..=6 {
            let d = tmp(&format!("rollback-{fail_at}"));
            let (inst, stg, files) = install(&d);
            let mut n = 0;
            let r = swap_in(&stg, &inst, &files, &mut |a, b| {
                n += 1;
                if n == fail_at { Err(io::Error::other("refused")) } else { fs::rename(a, b) }
            });
            assert!(r.is_err(), "rename {fail_at}");
            assert_eq!(fs::read_to_string(inst.join("prism5-os.exe")).unwrap(), "old os");
            assert_eq!(fs::read_to_string(inst.join("prism5.exe")).unwrap(), "old game");
            assert_eq!(fs::read_to_string(inst.join("upscalers/libxess.dll")).unwrap(), "old xess");
            assert_eq!(fs::read_to_string(inst.join("upscalers/nvngx_dlss.dll")).unwrap(), "player's dlss");
            assert!(!inst.join("lib").exists(), "a folder made for the update is removed again");
            assert!(!inst.join("prism5-os.exe.old").exists());
            // (What was staged is back in the staging folder.)
            for f in &files {
                assert!(stg.join(f).is_file());
            }
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn bundles_swap_and_roll_back() {
        let d = tmp("bundle");
        let (app, new) = (d.join("PriSm5.app"), d.join(".PriSm5.app.new"));
        fs::create_dir_all(app.join("Contents/MacOS")).unwrap();
        fs::create_dir_all(new.join("Contents/MacOS")).unwrap();
        fs::write(app.join("Contents/MacOS/prism5-os"), "old").unwrap();
        fs::write(new.join("Contents/MacOS/prism5-os"), "new").unwrap();
        assert_eq!(bundle_of(&app.join("Contents/MacOS/prism5-os")), Some(app.clone()));
        assert_eq!(bundle_of(&d.join("bin/prism5-os")), None);
        let mut n = 0;
        assert!(swap_bundle(&app, &new, &mut |a, b| {
            n += 1;
            if n == 2 { Err(io::Error::other("refused")) } else { fs::rename(a, b) }
        })
        .is_err());
        assert_eq!(fs::read_to_string(app.join("Contents/MacOS/prism5-os")).unwrap(), "old");
        let old = swap_bundle(&app, &new, &mut |a, b| fs::rename(a, b)).unwrap();
        assert_eq!(fs::read_to_string(app.join("Contents/MacOS/prism5-os")).unwrap(), "new");
        assert_eq!(fs::read_to_string(old.join("Contents/MacOS/prism5-os")).unwrap(), "old");
        assert_eq!(clean_up(&Target::Bundle { bundle: app.clone() }).len(), 1);
        assert!(!old.exists() && app.exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn dates() {
        assert_eq!(parse_date("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse_date("2026-12-22T15:00:00Z"), Some(1_797_951_600));
        assert_eq!(parse_date("yesterday"), None);
        assert_eq!(ago("nonsense"), "");
    }
}
