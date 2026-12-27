//! Steam: a game added to the player's Steam library as a non-Steam shortcut, with its artwork,
//! on Linux, macOS and Windows. No user interface; the OS app asks and shows.
//!
//! - Where Steam is: Linux `~/.steam/steam`, `~/.local/share/Steam` (or `$XDG_DATA_HOME/Steam`)
//!   and Flatpak's `~/.var/app/com.valvesoftware.Steam/.local/share/Steam`; macOS
//!   `~/Library/Application Support/Steam`; Windows the registry's `HKCU\Software\Valve\Steam`
//!   `SteamPath` (else `C:\Program Files (x86)\Steam`). Roots that are one folder through a link
//!   count once.
//! - Its users: the numbered folders of `userdata/` (the account id, the SteamID64 less
//!   76561197960265728), the one `config/loginusers.vdf` marks `MostRecent` first, else the
//!   latest login, else the folder changed last.
//! - The shortcuts: `userdata/<id>/config/shortcuts.vdf`, Steam's binary VDF. Everything in it we
//!   do not write is kept as it was, byte for byte (other shortcuts, fields and types we do not
//!   know); a file that cannot be read is never written over. Ours carry the tag `PriSm5`, so
//!   adding a game again replaces its shortcut. The first write keeps the file as it was beside
//!   it (`shortcuts.vdf.prism5.bak`); each write goes through a temporary file and a rename.
//! - The artwork: `userdata/<id>/config/grid/` (`<appid>p.png` the portrait cover 600x900,
//!   `<appid>.png` the wide capsule 920x430, `<appid>_hero.png` 1920x620, `<appid>_logo.png`,
//!   `<appid>_icon.png`), made from the game's own `sce_sys/icon0.png` and background
//!   (`pic0.png` or `pic1.png`).
//! - Steam keeps the shortcuts in memory while it runs and writes them back when it closes, so a
//!   shortcut written meanwhile is lost: `is_running`, `shutdown` and `start` let the app close
//!   Steam first and reopen it after, and `started_by_steam` tells it when closing Steam would
//!   close the app itself.

use crate::icon::Rgba;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The tag our shortcuts carry in Steam (and the mark that a shortcut is ours).
pub const TAG: &str = "PriSm5";
/// A SteamID64 less this is the account id, the name of the user's `userdata/` folder.
pub const STEAMID64_BASE: u64 = 76_561_197_960_265_728;
/// Flatpak's id of Steam.
pub const FLATPAK_ID: &str = "com.valvesoftware.Steam";

// ---------------------------------------------------------------------------------------------
// Where Steam is and its users

/// A Steam install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Install {
    /// Its folder (the one holding `userdata/`), links resolved.
    pub root: PathBuf,
    /// Linux: Steam from Flathub (started with `flatpak run`).
    pub flatpak: bool,
}

/// A Steam user of an install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct User {
    /// The account id (the `userdata/` folder's name).
    pub id: u32,
    /// The name Steam shows (loginusers.vdf's `PersonaName`), when known.
    pub name: Option<String>,
    /// `userdata/<id>/config`, where the shortcuts and the artwork go.
    pub config: PathBuf,
    /// loginusers.vdf marks the user as the one logged in last.
    pub most_recent: bool,
    /// The last login (loginusers.vdf's `Timestamp`), else the folder's last change, in seconds
    /// since 1970.
    pub last: u64,
}

/// The Steam installs of this computer (an empty list without Steam).
pub fn installs() -> Vec<Install> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let mut c: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        #[cfg(windows)]
        c.extend(registry_steam_paths());
        c.push(PathBuf::from(r"C:\Program Files (x86)\Steam"));
    } else if cfg!(target_os = "macos") {
        if let Some(h) = &home {
            c.push(h.join("Library").join("Application Support").join("Steam"));
        }
    } else if let Some(h) = &home {
        let xdg = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|p| p.is_absolute());
        c.extend(linux_candidates(h, xdg.as_deref()));
    }
    installs_among(&c)
}

/// Linux's places Steam may be under the home folder `home`, in order.
fn linux_candidates(home: &Path, xdg_data: Option<&Path>) -> Vec<PathBuf> {
    let mut c = vec![home.join(".steam").join("steam"), home.join(".steam").join("root")];
    if let Some(x) = xdg_data {
        c.push(x.join("Steam"));
    }
    c.push(home.join(".local").join("share").join("Steam"));
    c.push(home.join(".var").join("app").join(FLATPAK_ID).join(".local").join("share").join("Steam"));
    c.push(home.join(".var").join("app").join(FLATPAK_ID).join("data").join("Steam"));
    c
}

/// A path as `canonicalize` gives it on Windows (`\\?\C:\...`) written as other programs take it
/// (Steam's icons and arguments); every other path as it is.
fn plain(p: PathBuf) -> PathBuf {
    let t = p.to_string_lossy();
    match t.strip_prefix(r"\\?\") {
        Some(r) if r.as_bytes().get(1) == Some(&b':') => PathBuf::from(r),
        _ => p,
    }
}

/// The candidates that are Steam folders (holding `userdata`, `config` or `steamapps`), each
/// folder once.
fn installs_among(candidates: &[PathBuf]) -> Vec<Install> {
    let mut out: Vec<Install> = Vec::new();
    for p in candidates {
        let Ok(root) = std::fs::canonicalize(p).map(plain) else { continue };
        if !["userdata", "config", "steamapps"].iter().any(|d| root.join(d).is_dir()) {
            continue;
        }
        if out.iter().any(|i| i.root == root) {
            continue;
        }
        let flatpak = root.components().any(|c| c.as_os_str() == FLATPAK_ID);
        out.push(Install { root, flatpak });
    }
    out
}

#[cfg(windows)]
fn registry_steam_paths() -> Vec<PathBuf> {
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ};
    fn read(root: HKEY, key: &str, value: &str) -> Option<PathBuf> {
        let k: Vec<u16> = key.encode_utf16().chain(Some(0)).collect();
        let v: Vec<u16> = value.encode_utf16().chain(Some(0)).collect();
        let mut buf = vec![0u16; 2048];
        let mut len = (buf.len() * 2) as u32;
        let r = unsafe { RegGetValueW(root, k.as_ptr(), v.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr().cast(), &mut len) };
        if r != 0 {
            return None;
        }
        let n = (len as usize / 2).min(buf.len());
        let s = String::from_utf16_lossy(&buf[..n]);
        let s = s.trim_end_matches('\0').trim();
        (!s.is_empty()).then(|| PathBuf::from(s.replace('/', "\\")))
    }
    let mut v = Vec::new();
    v.extend(read(HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"));
    v.extend(read(HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"));
    v.extend(read(HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"));
    v
}

/// The users of the install at `root`, the one to use first (the most recent login).
pub fn users(root: &Path) -> Vec<User> {
    let logins = std::fs::read(root.join("config").join("loginusers.vdf")).map(|b| login_users(&String::from_utf8_lossy(&b))).unwrap_or_default();
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root.join("userdata")) else { return out };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(id) = name.parse::<u32>() else { continue };
        if id == 0 || !e.path().is_dir() {
            continue;
        }
        let login = logins.iter().find(|l| l.account_id() == Some(id));
        let mtime = std::fs::metadata(e.path()).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        out.push(User {
            id,
            name: login.and_then(|l| l.persona.clone()),
            config: e.path().join("config"),
            most_recent: login.is_some_and(|l| l.most_recent),
            last: login.map(|l| l.timestamp).filter(|&t| t > 0).unwrap_or(mtime),
        });
    }
    out.sort_by(|a, b| (b.most_recent, b.last).cmp(&(a.most_recent, a.last)).then(a.id.cmp(&b.id)));
    out
}

/// The install and user to add games for: of all installs' users, the most recent login.
pub fn default_user() -> Option<(Install, User)> {
    installs()
        .into_iter()
        .flat_map(|i| users(&i.root).into_iter().map(move |u| (i.clone(), u)))
        .max_by(|(_, a), (_, b)| (a.most_recent, a.last).cmp(&(b.most_recent, b.last)))
}

/// An account of loginusers.vdf.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoginUser {
    pub steam_id64: u64,
    pub account: Option<String>,
    pub persona: Option<String>,
    pub most_recent: bool,
    pub timestamp: u64,
}

impl LoginUser {
    /// The account id (the `userdata/` folder's name).
    pub fn account_id(&self) -> Option<u32> {
        self.steam_id64.checked_sub(STEAMID64_BASE).and_then(|v| u32::try_from(v).ok())
    }
}

/// The accounts of a loginusers.vdf (text VDF); what cannot be read is left out.
pub fn login_users(text: &str) -> Vec<LoginUser> {
    let Ok(root) = parse_text(text) else { return Vec::new() };
    let Some(Text::Map(users)) = root.iter().find(|(k, _)| k.eq_ignore_ascii_case("users")).map(|(_, v)| v) else { return Vec::new() };
    let mut out = Vec::new();
    for (k, v) in users {
        let (Ok(id), Text::Map(f)) = (k.parse::<u64>(), v) else { continue };
        let get = |name: &str| {
            f.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).and_then(|(_, v)| match v {
                Text::Str(s) => Some(s.clone()),
                Text::Map(_) => None,
            })
        };
        out.push(LoginUser {
            steam_id64: id,
            account: get("AccountName"),
            persona: get("PersonaName"),
            most_recent: get("MostRecent").as_deref() == Some("1"),
            timestamp: get("Timestamp").and_then(|t| t.trim().parse().ok()).unwrap_or(0),
        });
    }
    out
}

/// A value of a text VDF.
#[derive(Clone, Debug, PartialEq)]
enum Text {
    Str(String),
    Map(Vec<(String, Text)>),
}

/// Parses a text VDF (quoted or bare tokens, `{ }`, `//` comments; `[$...]` conditions ignored).
fn parse_text(s: &str) -> Result<Vec<(String, Text)>, String> {
    let mut tokens = Vec::new();
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            ch if ch.is_whitespace() => i += 1,
            '/' if c.get(i + 1) == Some(&'/') => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '{' | '}' => {
                tokens.push((true, c[i].to_string()));
                i += 1;
            }
            '"' => {
                i += 1;
                let mut t = String::new();
                loop {
                    let Some(&ch) = c.get(i) else { return Err("a quote is not closed".into()) };
                    i += 1;
                    match ch {
                        '"' => break,
                        '\\' => {
                            let e = c.get(i).copied().unwrap_or('\\');
                            i += 1;
                            t.push(match e {
                                'n' => '\n',
                                't' => '\t',
                                other => other,
                            });
                        }
                        other => t.push(other),
                    }
                }
                tokens.push((false, t));
            }
            _ => {
                let start = i;
                while i < c.len() && !c[i].is_whitespace() && !"{}\"".contains(c[i]) {
                    i += 1;
                }
                let t: String = c[start..i].iter().collect();
                if !t.starts_with('[') {
                    tokens.push((false, t));
                }
            }
        }
    }
    fn map(t: &[(bool, String)], p: &mut usize, depth: u32) -> Result<Vec<(String, Text)>, String> {
        let mut m = Vec::new();
        while *p < t.len() {
            let (brace, key) = &t[*p];
            if *brace {
                if key == "}" && depth > 0 {
                    *p += 1;
                    return Ok(m);
                }
                return Err("a brace where a key belongs".into());
            }
            *p += 1;
            match t.get(*p) {
                Some((true, b)) if b == "{" => {
                    if depth >= 64 {
                        return Err("nested too deep".into());
                    }
                    *p += 1;
                    let sub = map(t, p, depth + 1)?;
                    m.push((key.clone(), Text::Map(sub)));
                }
                Some((false, v)) => {
                    *p += 1;
                    m.push((key.clone(), Text::Str(v.clone())));
                }
                _ => return Err("a key without a value".into()),
            }
        }
        if depth > 0 { Err("a map is not closed".into()) } else { Ok(m) }
    }
    map(&tokens, &mut 0, 0)
}

// ---------------------------------------------------------------------------------------------
// Binary VDF (shortcuts.vdf)

const T_MAP: u8 = 0x00;
const T_STR: u8 = 0x01;
const T_INT: u8 = 0x02;
const T_END: u8 = 0x08;

/// A value of a binary VDF.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Map(Map),
    /// A string's bytes (UTF-8 as Steam writes them; its closing zero left out).
    Str(Vec<u8>),
    Int(i32),
    /// Another type, kept as it was: its type byte and its bytes (a float, a pointer, a colour,
    /// a 64-bit number, a wide string with its closing zero).
    Other(u8, Vec<u8>),
}

/// A map of a binary VDF: its entries in their order, keys as their bytes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Map(pub Vec<(Vec<u8>, Value)>);

impl Map {
    /// The value of `key` (letter case ignored: Steam writes `appid` and `AppName`).
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.iter().find(|(k, _)| k.eq_ignore_ascii_case(key.as_bytes())).map(|(_, v)| v)
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.0.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(key.as_bytes())).map(|(_, v)| v)
    }
    /// The string of `key`, when it is a UTF-8 string.
    pub fn str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            Value::Str(b) => std::str::from_utf8(b).ok(),
            _ => None,
        }
    }
    pub fn int(&self, key: &str) -> Option<i32> {
        match self.get(key)? {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }
    pub fn map(&self, key: &str) -> Option<&Map> {
        match self.get(key)? {
            Value::Map(m) => Some(m),
            _ => None,
        }
    }
    /// Sets `key` (in its place, under its own spelling, when there; else at the end).
    pub fn set(&mut self, key: &str, v: Value) {
        match self.get_mut(key) {
            Some(slot) => *slot = v,
            None => self.0.push((key.as_bytes().to_vec(), v)),
        }
    }
}

/// A string value (zero bytes, which the format cannot hold, left out).
fn st(v: &str) -> Value {
    Value::Str(v.bytes().filter(|&b| b != 0).collect())
}

/// A binary VDF file: its root map and what follows the root's end (kept as it is).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BinaryVdf {
    pub root: Map,
    tail: Vec<u8>,
}

impl BinaryVdf {
    /// Parses a file (an empty one is an empty root). Errors name what is wrong and where.
    pub fn parse(b: &[u8]) -> Result<BinaryVdf, String> {
        let mut p = 0;
        let (root, _ended) = parse_map(b, &mut p, 0)?;
        Ok(BinaryVdf { root, tail: b[p..].to_vec() })
    }

    /// The file's bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        write_map(&self.root, &mut out);
        out.push(T_END);
        out.extend_from_slice(&self.tail);
        out
    }
}

fn take<'a>(b: &'a [u8], p: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let r = b.get(*p..*p + n).ok_or_else(|| format!("the file ends inside a value (byte {})", *p))?;
    *p += n;
    Ok(r)
}

fn cstr(b: &[u8], p: &mut usize) -> Result<Vec<u8>, String> {
    let rest = &b[*p..];
    let n = rest.iter().position(|&c| c == 0).ok_or_else(|| format!("a string is not ended (byte {})", *p))?;
    *p += n + 1;
    Ok(rest[..n].to_vec())
}

/// A map's entries up to its end mark; `false` when the file ended first (allowed at the root).
fn parse_map(b: &[u8], p: &mut usize, depth: u32) -> Result<(Map, bool), String> {
    let mut m = Map::default();
    loop {
        let Some(&t) = b.get(*p) else { return if depth == 0 { Ok((m, false)) } else { Err("the file ends inside a map".into()) } };
        let at = *p;
        *p += 1;
        if t == T_END {
            return Ok((m, true));
        }
        let key = cstr(b, p)?;
        let v = match t {
            T_MAP => {
                if depth >= 64 {
                    return Err("maps nested too deep".into());
                }
                Value::Map(parse_map(b, p, depth + 1)?.0)
            }
            T_STR => Value::Str(cstr(b, p)?),
            T_INT => Value::Int(i32::from_le_bytes(take(b, p, 4)?.try_into().unwrap_or_default())),
            // (Float, pointer, colour.)
            0x03 | 0x04 | 0x06 => Value::Other(t, take(b, p, 4)?.to_vec()),
            // (Unsigned and signed 64-bit.)
            0x07 | 0x0A => Value::Other(t, take(b, p, 8)?.to_vec()),
            // (A wide string: UTF-16 units up to a zero unit.)
            0x05 => {
                let start = *p;
                loop {
                    let u = take(b, p, 2)?;
                    if u == [0, 0] {
                        break;
                    }
                }
                Value::Other(t, b[start..*p].to_vec())
            }
            _ => return Err(format!("an unknown value type 0x{t:02x} (byte {at})")),
        };
        m.0.push((key, v));
    }
}

fn write_map(m: &Map, out: &mut Vec<u8>) {
    for (k, v) in &m.0 {
        let kind = match v {
            Value::Map(_) => T_MAP,
            Value::Str(_) => T_STR,
            Value::Int(_) => T_INT,
            Value::Other(t, _) => *t,
        };
        out.push(kind);
        out.extend_from_slice(k);
        out.push(0);
        match v {
            Value::Map(sub) => {
                write_map(sub, out);
                out.push(T_END);
            }
            Value::Str(b) => {
                out.extend_from_slice(b);
                out.push(0);
            }
            Value::Int(i) => out.extend_from_slice(&i.to_le_bytes()),
            Value::Other(_, b) => out.extend_from_slice(b),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shortcuts

/// A game as a Steam shortcut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shortcut {
    /// The name in the library.
    pub name: String,
    /// The program Steam starts.
    pub exe: PathBuf,
    /// The folder it starts in.
    pub start_dir: PathBuf,
    /// The program's arguments, as one string (quoted where needed by the caller: `quote`).
    pub launch_options: String,
    /// The icon file; None for the icon written into `grid/` (when the artwork has one).
    pub icon_path: Option<PathBuf>,
}

impl Shortcut {
    /// `Exe` as Steam keeps it (quoted).
    pub fn exe_field(&self) -> String {
        quote(&self.exe)
    }
    /// Steam's id of the shortcut: the CRC-32 of the quoted program and the name, its top bit
    /// set. The artwork's file names use it; `shortcuts.vdf` keeps it as a signed 32-bit number.
    pub fn appid(&self) -> u32 {
        appid(&self.exe_field(), &self.name)
    }
}

/// A path as one argument of a shortcut's `LaunchOptions`. Windows splits them itself: a `\` before
/// the closing quote is doubled. Elsewhere Steam hands them to a shell: what it reads inside
/// double quotes is escaped.
pub fn arg(p: &Path) -> String {
    arg_for(&p.to_string_lossy(), cfg!(windows))
}

fn arg_for(t: &str, windows: bool) -> String {
    if windows {
        let end = t.len() - t.trim_end_matches('\\').len();
        return format!("\"{t}{}\"", "\\".repeat(end));
    }
    let mut out = String::from("\"");
    for c in t.chars() {
        if matches!(c, '"' | '$' | '`' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    out
}

/// A path in double quotes, as Steam keeps `Exe` and `StartDir` (one already quoted as it is).
pub fn quote(p: &Path) -> String {
    let t = p.to_string_lossy();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') { t.into_owned() } else { format!("\"{t}\"") }
}

/// Steam's id of a non-Steam shortcut from its `Exe` field (as kept, quoted) and its name.
pub fn appid(exe_field: &str, name: &str) -> u32 {
    let mut b = exe_field.as_bytes().to_vec();
    b.extend_from_slice(name.as_bytes());
    crc32(&b) | 0x8000_0000
}

/// The id of `steam://rungameid/<id>` for a shortcut's appid.
pub fn rungameid(appid: u32) -> u64 {
    ((appid as u64) << 32) | 0x0200_0000
}

/// CRC-32 (IEEE, as zlib's).
fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

/// A shortcuts.vdf read into memory.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shortcuts {
    vdf: BinaryVdf,
}

/// What `Shortcuts::upsert` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Upserted {
    pub appid: u32,
    /// Our shortcut was there already (it was updated in its place).
    pub replaced: bool,
    /// The ids of shortcuts of ours replaced or dropped that had another id (their artwork is
    /// stale).
    pub stale: Vec<u32>,
}

impl Shortcuts {
    /// The file at `path`; none there is an empty list. A file that cannot be read is an error.
    pub fn load(path: &Path) -> Result<Shortcuts, String> {
        match std::fs::read(path) {
            Ok(b) => Shortcuts::parse(&b).map_err(|e| format!("Steam's shortcut list ({}) could not be read: {e}. It was left as it is.", path.display())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Shortcuts::default()),
            Err(e) => Err(format!("Steam's shortcut list ({}) could not be read: {e}.", path.display())),
        }
    }

    pub fn parse(b: &[u8]) -> Result<Shortcuts, String> {
        let vdf = BinaryVdf::parse(b)?;
        if let Some(v) = vdf.root.get("shortcuts") {
            if !matches!(v, Value::Map(_)) {
                return Err("its \"shortcuts\" is not a list".into());
            }
        }
        Ok(Shortcuts { vdf })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.vdf.to_bytes()
    }

    /// The shortcuts (the entries of the root's `shortcuts`, Steam's numbered maps).
    pub fn list(&self) -> Vec<&Map> {
        match self.vdf.root.map("shortcuts") {
            Some(m) => m.0.iter().filter_map(|(_, v)| if let Value::Map(e) = v { Some(e) } else { None }).collect(),
            None => Vec::new(),
        }
    }

    fn list_mut(&mut self) -> &mut Map {
        if self.vdf.root.get("shortcuts").is_none() {
            self.vdf.root.0.push((b"shortcuts".to_vec(), Value::Map(Map::default())));
        }
        match self.vdf.root.get_mut("shortcuts") {
            Some(Value::Map(m)) => m,
            // (`parse` refuses a `shortcuts` that is not a map.)
            _ => unreachable!("shortcuts is a map"),
        }
    }

    /// Whether `sc` is in the list.
    pub fn contains(&self, sc: &Shortcut) -> bool {
        let id = sc.appid();
        self.list().into_iter().any(|e| is_ours(e, sc, id))
    }

    /// Adds `sc`, or updates our shortcut of it in its place (the player's own settings in it,
    /// such as hidden or the last play time, kept); other copies of it are dropped. `icon` is
    /// the `icon` field.
    pub fn upsert(&mut self, sc: &Shortcut, icon: &str) -> Upserted {
        let id = sc.appid();
        let list = self.list_mut();
        let hits: Vec<usize> = list.0.iter().enumerate().filter(|(_, (_, v))| matches!(v, Value::Map(e) if is_ours(e, sc, id))).map(|(i, _)| i).collect();
        let mut stale: Vec<u32> = hits.iter().filter_map(|&i| if let Value::Map(e) = &list.0[i].1 { entry_appid(e) } else { None }).filter(|&a| a != id).collect();
        stale.dedup();
        let replaced = !hits.is_empty();
        if let Some(&first) = hits.first() {
            if let Value::Map(e) = &mut list.0[first].1 {
                fill(e, sc, id, icon);
            }
            for &i in hits[1..].iter().rev() {
                list.0.remove(i);
            }
            if hits.len() > 1 {
                renumber(list);
            }
        } else {
            let next = list.0.iter().filter_map(|(k, _)| std::str::from_utf8(k).ok()?.parse::<u64>().ok()).max().map_or(0, |n| n + 1);
            let mut e = Map::default();
            e.set("appid", Value::Int(id as i32));
            e.set("AppName", st(&sc.name));
            e.set("Exe", st(&sc.exe_field()));
            e.set("StartDir", st(&quote(&sc.start_dir)));
            e.set("icon", st(icon));
            e.set("ShortcutPath", st(""));
            e.set("LaunchOptions", st(&sc.launch_options));
            e.set("IsHidden", Value::Int(0));
            e.set("AllowDesktopConfig", Value::Int(1));
            e.set("AllowOverlay", Value::Int(1));
            e.set("OpenVR", Value::Int(0));
            e.set("Devkit", Value::Int(0));
            e.set("DevkitGameID", st(""));
            e.set("DevkitOverrideAppID", Value::Int(0));
            e.set("LastPlayTime", Value::Int(0));
            e.set("FlatpakAppID", st(""));
            let mut tags = Map::default();
            tags.set("0", st(TAG));
            e.set("tags", Value::Map(tags));
            list.0.push((next.to_string().into_bytes(), Value::Map(e)));
        }
        Upserted { appid: id, replaced, stale }
    }

    /// Removes `sc` (every copy); the ids of the shortcuts removed.
    pub fn remove(&mut self, sc: &Shortcut) -> Vec<u32> {
        let id = sc.appid();
        let Some(Value::Map(list)) = self.vdf.root.get_mut("shortcuts") else { return Vec::new() };
        let mut ids = Vec::new();
        let before = list.0.len();
        list.0.retain(|(_, v)| match v {
            Value::Map(e) if is_ours(e, sc, id) => {
                ids.push(entry_appid(e).unwrap_or(id));
                false
            }
            _ => true,
        });
        if list.0.len() != before {
            renumber(list);
        }
        ids.dedup();
        ids
    }

    /// Removes our entries (tagged) whose program is in the folder `dir`: the ids removed.
    pub fn remove_under(&mut self, dir: &Path) -> Vec<u32> {
        let Some(Value::Map(list)) = self.vdf.root.get_mut("shortcuts") else { return Vec::new() };
        let spell = |p: &Path| {
            let t = p.to_string_lossy().into_owned();
            if cfg!(windows) { t.replace('/', "\\").to_lowercase() } else { t }
        };
        let dir = PathBuf::from(spell(dir));
        let mut ids = Vec::new();
        let before = list.0.len();
        list.0.retain(|(_, v)| match v {
            Value::Map(e) if tagged(e) && e.str("Exe").is_some_and(|x| Path::new(&spell(Path::new(x.trim_matches('"')))).parent() == Some(dir.as_path())) => {
                ids.extend(entry_appid(e));
                false
            }
            _ => true,
        });
        if list.0.len() != before {
            renumber(list);
        }
        ids
    }

    /// Writes the list to `path`: the file as it was kept once beside it
    /// (`shortcuts.vdf.prism5.bak`), then the new one through a temporary file and a rename.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let fail = |e: io::Error| format!("Steam's shortcut list ({}) could not be written: {e}.", path.display());
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(fail)?;
        }
        let bak = with_suffix(path, ".prism5.bak");
        if path.is_file() && !bak.exists() {
            std::fs::copy(path, &bak).map_err(fail)?;
        }
        let tmp = with_suffix(path, ".prism5.tmp");
        let r = (|| {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&self.to_bytes())?;
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tmp, path)
        })();
        if r.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        r.map_err(fail)
    }
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut o = p.as_os_str().to_owned();
    o.push(suffix);
    PathBuf::from(o)
}

fn entry_appid(e: &Map) -> Option<u32> {
    e.int("appid").map(|i| i as u32)
}

/// Whether the entry `e` carries our tag.
fn tagged(e: &Map) -> bool {
    e.map("tags").is_some_and(|t| t.0.iter().any(|(_, v)| matches!(v, Value::Str(b) if b.eq_ignore_ascii_case(TAG.as_bytes()))))
}

/// Whether the entry `e` is our shortcut `sc` (id `id`): tagged ours with its name, or the same
/// program and arguments, or the same id. (Two copies of one title played by PriSm5 OS have one
/// id, which Steam makes from the program and the name: they cannot both be in its library, so
/// the one added last takes the entry.)
fn is_ours(e: &Map, sc: &Shortcut, id: u32) -> bool {
    (tagged(e) && e.str("AppName") == Some(sc.name.as_str()))
        || (e.str("Exe") == Some(sc.exe_field().as_str()) && e.str("LaunchOptions").unwrap_or("") == sc.launch_options)
        || entry_appid(e) == Some(id)
}

/// Our fields set in the entry `e`, the rest kept.
fn fill(e: &mut Map, sc: &Shortcut, id: u32, icon: &str) {
    e.set("appid", Value::Int(id as i32));
    e.set("AppName", st(&sc.name));
    e.set("Exe", st(&sc.exe_field()));
    e.set("StartDir", st(&quote(&sc.start_dir)));
    e.set("icon", st(icon));
    e.set("LaunchOptions", st(&sc.launch_options));
    if !tagged(e) {
        match e.get_mut("tags") {
            Some(Value::Map(t)) => {
                let next = t.0.iter().filter_map(|(k, _)| std::str::from_utf8(k).ok()?.parse::<u64>().ok()).max().map_or(0, |n| n + 1);
                t.0.push((next.to_string().into_bytes(), st(TAG)));
            }
            _ => {
                let mut t = Map::default();
                t.set("0", st(TAG));
                e.set("tags", Value::Map(t));
            }
        }
    }
}

/// The list's entries numbered again from 0 (Steam numbers them in order).
fn renumber(list: &mut Map) {
    for (i, (k, _)) in list.0.iter_mut().enumerate() {
        *k = i.to_string().into_bytes();
    }
}

// ---------------------------------------------------------------------------------------------
// Artwork

/// The game's own pictures, as PNG files: `sce_sys/icon0.png` and the background
/// (`sce_sys/pic0.png` or `pic1.png`).
#[derive(Clone, Debug, Default)]
pub struct Art {
    pub icon_png: Option<Vec<u8>>,
    pub background_png: Option<Vec<u8>>,
    /// Finished pictures (PriSm5's own entry has them), used as they are; when there are any,
    /// none are made from the two above.
    pub ready: Vec<(ArtKind, &'static [u8])>,
}

/// The file types of Steam's library pictures.
const ART_TYPES: [&str; 3] = ["png", "jpg", "jpeg"];

/// A picture of Steam's library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtKind {
    /// The portrait cover of the library's grid.
    Portrait,
    /// The wide capsule (recent games).
    Wide,
    /// The banner at the top of the game's page.
    Hero,
    /// The logo over the hero.
    Logo,
    /// The icon in the list.
    Icon,
}

impl ArtKind {
    pub const ALL: [ArtKind; 5] = [ArtKind::Portrait, ArtKind::Wide, ArtKind::Hero, ArtKind::Logo, ArtKind::Icon];

    /// Its file's name in `grid/` for the shortcut `appid`.
    pub fn file_name(self, appid: u32) -> String {
        match self {
            ArtKind::Portrait => format!("{appid}p.png"),
            ArtKind::Wide => format!("{appid}.png"),
            ArtKind::Hero => format!("{appid}_hero.png"),
            ArtKind::Logo => format!("{appid}_logo.png"),
            ArtKind::Icon => format!("{appid}_icon.png"),
        }
    }

    /// The picture of this kind in `grid` for the shortcut `appid`, ours or one the player chose
    /// in Steam (Steam keeps a chosen JPEG as `.jpg`).
    pub fn existing(self, grid: &Path, appid: u32) -> Option<PathBuf> {
        ART_TYPES.iter().map(|t| grid.join(self.file_name(appid)).with_extension(t)).find(|p| p.is_file())
    }

    /// The size made (the logo and the icon keep their square, at most this).
    pub fn size(self) -> (u32, u32) {
        match self {
            ArtKind::Portrait => (600, 900),
            ArtKind::Wide => (920, 430),
            ArtKind::Hero => (1920, 620),
            ArtKind::Logo => (512, 512),
            ArtKind::Icon => (256, 256),
        }
    }
}

/// The library's pictures made from the game's: the portrait and the wide capsule the icon on
/// the background (blurred and darkened behind the portrait's), the hero the background, the
/// logo and the icon the icon. Without a background the icon, blurred, is the background. A
/// picture that cannot be decoded (only 8-bit RGB and RGBA without interlacing are) goes in as
/// it is where Steam fits it itself (an icon as logo and icon, a background as hero), with a
/// note. The notes say what could not be made.
pub fn compose(art: &Art) -> (Vec<(ArtKind, Vec<u8>)>, Vec<String>) {
    if !art.ready.is_empty() {
        return (art.ready.iter().map(|&(k, b)| (k, b.to_vec())).collect(), Vec::new());
    }
    let mut out = Vec::new();
    let mut notes = Vec::new();
    let icon = art.icon_png.as_deref().and_then(|b| {
        let d = crate::icon::decode(b);
        if d.is_none() {
            notes.push("The game's icon is a kind of PNG that could not be decoded; it was used as it is.".into());
        }
        d
    });
    let bg = art.background_png.as_deref().and_then(|b| {
        let d = crate::icon::decode(b);
        if d.is_none() {
            notes.push("The game's background is a kind of PNG that could not be decoded; it was used as it is.".into());
        }
        d
    });
    let icon = icon.map(|i| round_corners(&contain(&i, 512, 512), 0.08));

    // The background of a picture `w` by `h`: the game's, cropped to fill it; else the icon's.
    let backdrop = |w: u32, h: u32, soft: bool| -> Option<Rgba> {
        match (&bg, &icon) {
            (Some(b), _) => {
                let c = cover(b, w, h);
                Some(if soft { shade(&blur(&c, 12), 0.5) } else { c })
            }
            (None, Some(i)) => Some(shade(&blur(&cover(i, w, h), 16), 0.45)),
            (None, None) => None,
        }
    };
    let opaque = |img: &Rgba| {
        let rgb: Vec<u8> = img.px.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        crate::png::rgb(img.w, img.h, &rgb)
    };

    for (kind, soft, icon_share) in [(ArtKind::Portrait, true, 0.8f32), (ArtKind::Wide, false, 0.72)] {
        let (w, h) = kind.size();
        if let Some(mut canvas) = backdrop(w, h, soft) {
            if let Some(i) = &icon {
                let side = ((w.min(h) as f32) * icon_share) as u32;
                let im = contain(i, side, side);
                let (x, y) = ((w as i32 - im.w as i32) / 2, (h as i32 - im.h as i32) / 2);
                let pad = (side / 12).max(4);
                over(&mut canvas, &shadow(&im, pad), x - pad as i32, y - pad as i32 + (pad / 3) as i32);
                over(&mut canvas, &im, x, y);
            }
            out.push((kind, opaque(&canvas)));
        }
    }
    let (hw, hh) = ArtKind::Hero.size();
    match (&bg, &art.background_png) {
        (Some(b), _) => out.push((ArtKind::Hero, opaque(&cover(b, hw, hh)))),
        (None, Some(raw)) => out.push((ArtKind::Hero, raw.clone())),
        (None, None) => {
            if let Some(b) = backdrop(hw, hh, false) {
                out.push((ArtKind::Hero, opaque(&b)));
            }
        }
    }
    for kind in [ArtKind::Logo, ArtKind::Icon] {
        let (w, h) = kind.size();
        match (&icon, &art.icon_png) {
            (Some(i), _) => {
                let im = contain(i, w, h);
                out.push((kind, crate::png::rgba(im.w, im.h, &im.px)));
            }
            (None, Some(raw)) => out.push((kind, raw.clone())),
            (None, None) => {}
        }
    }
    if art.icon_png.is_none() && art.background_png.is_none() {
        notes.push("The game has no icon or background; Steam shows its name instead.".into());
    }
    (out, notes)
}

/// Resamples `img` to `w` by `h` (a tent filter as wide as the scale, so shrinking averages;
/// colours weighted by their alpha).
fn resample(img: &Rgba, w: u32, h: u32) -> Rgba {
    let (w, h) = (w.max(1), h.max(1));
    let (sw, sh) = (img.w as usize, img.h as usize);
    let src: Vec<[f32; 4]> = img
        .px
        .chunks(4)
        .map(|p| {
            let a = p[3] as f32 / 255.0;
            [p[0] as f32 * a, p[1] as f32 * a, p[2] as f32 * a, p[3] as f32]
        })
        .collect();
    let wx = weights(sw, w as usize);
    let wy = weights(sh, h as usize);
    let mut mid = vec![[0f32; 4]; w as usize * sh];
    for y in 0..sh {
        for (x, taps) in wx.iter().enumerate() {
            let mut acc = [0f32; 4];
            for &(j, wt) in taps {
                let p = src[y * sw + j];
                for c in 0..4 {
                    acc[c] += p[c] * wt;
                }
            }
            mid[y * w as usize + x] = acc;
        }
    }
    let mut px = Vec::with_capacity(w as usize * h as usize * 4);
    for taps in &wy {
        for x in 0..w as usize {
            let mut acc = [0f32; 4];
            for &(j, wt) in taps {
                let p = mid[j * w as usize + x];
                for c in 0..4 {
                    acc[c] += p[c] * wt;
                }
            }
            let a = acc[3];
            let k = if a > 0.0 { 255.0 / a } else { 0.0 };
            for v in &acc[..3] {
                px.push((v * k).round().clamp(0.0, 255.0) as u8);
            }
            px.push(a.round().clamp(0.0, 255.0) as u8);
        }
    }
    Rgba { w, h, px }
}

/// Each destination pixel's source pixels and weights (summing to 1).
fn weights(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src as f64 / dst as f64;
    let support = scale.max(1.0);
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale - 0.5;
            let lo = (center - support).ceil() as i64;
            let hi = (center + support).floor() as i64;
            let mut taps: Vec<(usize, f32)> = Vec::new();
            for j in lo..=hi {
                let wt = 1.0 - ((j as f64 - center).abs() / support);
                if wt <= 0.0 {
                    continue;
                }
                let j = j.clamp(0, src as i64 - 1) as usize;
                match taps.iter_mut().find(|(k, _)| *k == j) {
                    Some(t) => t.1 += wt as f32,
                    None => taps.push((j, wt as f32)),
                }
            }
            if taps.is_empty() {
                taps.push((center.round().clamp(0.0, src as f64 - 1.0) as usize, 1.0));
            }
            let sum: f32 = taps.iter().map(|t| t.1).sum();
            taps.iter_mut().for_each(|t| t.1 /= sum);
            taps
        })
        .collect()
}

fn crop(img: &Rgba, x: u32, y: u32, w: u32, h: u32) -> Rgba {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for row in y..y + h {
        let start = ((row * img.w + x) * 4) as usize;
        px.extend_from_slice(&img.px[start..start + (w * 4) as usize]);
    }
    Rgba { w, h, px }
}

/// `img` cropped about its centre to the shape `w` by `h` and scaled to it.
fn cover(img: &Rgba, w: u32, h: u32) -> Rgba {
    let (sw, sh) = (img.w as f64, img.h as f64);
    let target = w as f64 / h as f64;
    let c = if sw / sh > target {
        let cw = ((sh * target).round() as u32).clamp(1, img.w);
        crop(img, (img.w - cw) / 2, 0, cw, img.h)
    } else {
        let ch = ((sw / target).round() as u32).clamp(1, img.h);
        crop(img, 0, (img.h - ch) / 2, img.w, ch)
    };
    resample(&c, w, h)
}

/// `img` scaled to fit in `w` by `h`, its shape kept.
fn contain(img: &Rgba, w: u32, h: u32) -> Rgba {
    let k = (w as f64 / img.w as f64).min(h as f64 / img.h as f64);
    resample(img, ((img.w as f64 * k).round() as u32).max(1), ((img.h as f64 * k).round() as u32).max(1))
}

/// `img` blurred (shrunk `by` times and grown back).
fn blur(img: &Rgba, by: u32) -> Rgba {
    resample(&resample(img, (img.w / by).max(1), (img.h / by).max(1)), img.w, img.h)
}

/// `img` darkened to `k` of its brightness.
fn shade(img: &Rgba, k: f32) -> Rgba {
    let px = img.px.chunks(4).flat_map(|p| [(p[0] as f32 * k) as u8, (p[1] as f32 * k) as u8, (p[2] as f32 * k) as u8, p[3]]).collect();
    Rgba { w: img.w, h: img.h, px }
}

/// `img` with its corners rounded (a radius of `share` of its shorter side, edges smoothed).
fn round_corners(img: &Rgba, share: f32) -> Rgba {
    let r = img.w.min(img.h) as f32 * share;
    let mut out = Rgba { w: img.w, h: img.h, px: img.px.clone() };
    if r < 1.0 {
        return out;
    }
    for y in 0..img.h {
        for x in 0..img.w {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let cx = if fx < r { r } else if fx > img.w as f32 - r { img.w as f32 - r } else { continue };
            let cy = if fy < r { r } else if fy > img.h as f32 - r { img.h as f32 - r } else { continue };
            let d = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
            let cov = (r - d + 0.5).clamp(0.0, 1.0);
            let a = &mut out.px[((y * img.w + x) * 4 + 3) as usize];
            *a = (*a as f32 * cov) as u8;
        }
    }
    out
}

/// A soft shadow of `img`: its shape in black, blurred, on a canvas `pad` wider on each side.
fn shadow(img: &Rgba, pad: u32) -> Rgba {
    let (w, h) = (img.w + 2 * pad, img.h + 2 * pad);
    let mut px = vec![0u8; (w * h * 4) as usize];
    for y in 0..img.h {
        for x in 0..img.w {
            let a = img.px[((y * img.w + x) * 4 + 3) as usize];
            px[(((y + pad) * w + x + pad) * 4 + 3) as usize] = (a as f32 * 0.6) as u8;
        }
    }
    blur(&Rgba { w, h, px }, (pad / 2).max(2))
}

/// `src` drawn over `dst` with its top left corner at (`x`, `y`) (clipped).
fn over(dst: &mut Rgba, src: &Rgba, x: i32, y: i32) {
    for sy in 0..src.h as i32 {
        let dy = y + sy;
        if dy < 0 || dy >= dst.h as i32 {
            continue;
        }
        for sx in 0..src.w as i32 {
            let dx = x + sx;
            if dx < 0 || dx >= dst.w as i32 {
                continue;
            }
            let si = ((sy as u32 * src.w + sx as u32) * 4) as usize;
            let di = ((dy as u32 * dst.w + dx as u32) * 4) as usize;
            let a = src.px[si + 3] as f32 / 255.0;
            for c in 0..3 {
                dst.px[di + c] = (src.px[si + c] as f32 * a + dst.px[di + c] as f32 * (1.0 - a)).round() as u8;
            }
            dst.px[di + 3] = (src.px[si + 3] as f32 + dst.px[di + 3] as f32 * (1.0 - a)).round().min(255.0) as u8;
        }
    }
}

/// Removes the artwork of the shortcut `appid` from `grid` (what is not there is skipped).
fn remove_art(grid: &Path, appid: u32) {
    for k in ArtKind::ALL {
        while let Some(p) = k.existing(grid, appid) {
            if std::fs::remove_file(p).is_err() {
                break;
            }
        }
    }
}

/// The artwork of the shortcut `old` given to `new`, the same game's entry under another id;
/// pictures `new` has already stay, and nothing of `old` is left.
fn move_art(grid: &Path, old: u32, new: u32) {
    for k in ArtKind::ALL {
        if let (Some(p), None) = (k.existing(grid, old), k.existing(grid, new)) {
            let to = grid.join(k.file_name(new)).with_extension(p.extension().unwrap_or_default());
            let _ = std::fs::rename(p, to);
        }
    }
    remove_art(grid, old);
}

// ---------------------------------------------------------------------------------------------
// Adding and removing

/// What `add` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Added {
    /// The shortcut's id (its artwork's names; `rungameid` for a `steam://` link).
    pub appid: u32,
    /// The game was in the library already; its shortcut was updated.
    pub replaced: bool,
    /// The artwork written.
    pub art: Vec<PathBuf>,
    /// What could not be made or written (the shortcut was still added).
    pub notes: Vec<String>,
}

/// Adds the game `shortcut` to the library of the Steam user whose `config` folder is `config`
/// (`User::config`), with its artwork; a game added before is updated, not added twice, and
/// keeps the pictures it has (the player may have chosen others in Steam). Steam
/// should be closed (`is_running`): it writes its own list back when it closes.
pub fn add(config: &Path, shortcut: &Shortcut, art: &Art) -> Result<Added, String> {
    let path = config.join("shortcuts.vdf");
    let grid = config.join("grid");
    let mut list = Shortcuts::load(&path)?;
    let appid = shortcut.appid();
    let (pictures, mut notes) = compose(art);
    let icon_file = grid.join(ArtKind::Icon.file_name(appid));
    let present = list.contains(shortcut);
    let icon = match &shortcut.icon_path {
        Some(p) => p.to_string_lossy().into_owned(),
        None if pictures.iter().any(|(k, _)| *k == ArtKind::Icon) => icon_file.to_string_lossy().into_owned(),
        None => String::new(),
    };
    let up = list.upsert(shortcut, &icon);
    list.save(&path)?;
    for old in &up.stale {
        move_art(&grid, *old, appid);
    }
    let mut written = Vec::new();
    if !pictures.is_empty() {
        if let Err(e) = std::fs::create_dir_all(&grid) {
            notes.push(format!("The artwork could not be written ({}): {e}.", grid.display()));
        } else {
            for (kind, png) in pictures {
                if present && kind.existing(&grid, appid).is_some() {
                    continue;
                }
                let p = grid.join(kind.file_name(appid));
                match std::fs::write(&p, png) {
                    Ok(()) => written.push(p),
                    Err(e) => notes.push(format!("{} could not be written: {e}.", p.display())),
                }
            }
        }
    }
    Ok(Added { appid: up.appid, replaced: up.replaced, art: written, notes })
}

/// Removes the game `shortcut` from the library (`config` as for `add`) with its artwork;
/// whether it was there. Steam should be closed, as for `add`.
pub fn remove(config: &Path, shortcut: &Shortcut) -> Result<bool, String> {
    let path = config.join("shortcuts.vdf");
    if !path.exists() {
        return Ok(false);
    }
    let mut list = Shortcuts::load(&path)?;
    let ids = list.remove(shortcut);
    if ids.is_empty() {
        return Ok(false);
    }
    list.save(&path)?;
    let grid = config.join("grid");
    for id in ids {
        remove_art(&grid, id);
    }
    Ok(true)
}

/// Whether any of `configs`' libraries has an entry of ours whose program is in the folder `dir`.
pub fn any_under(configs: &[PathBuf], dir: &Path) -> bool {
    configs.iter().any(|c| Shortcuts::load(&c.join("shortcuts.vdf")).is_ok_and(|mut l| !l.remove_under(dir).is_empty()))
}

/// Removes every entry of ours whose program is in the folder `dir` (PriSm5 uninstalled), from
/// every Steam user's library, with its artwork: how many went. Steam should be closed, as for
/// `add`.
pub fn remove_under(configs: &[PathBuf], dir: &Path) -> Result<usize, String> {
    let mut n = 0;
    for config in configs {
        let path = config.join("shortcuts.vdf");
        if !path.exists() {
            continue;
        }
        let mut list = Shortcuts::load(&path)?;
        let before = list.list().len();
        let ids = list.remove_under(dir);
        let gone = before - list.list().len();
        if gone == 0 {
            continue;
        }
        list.save(&path)?;
        for id in ids {
            remove_art(&config.join("grid"), id);
        }
        n += gone;
    }
    Ok(n)
}

/// Whether the game `shortcut` is in the library (`config` as for `add`).
pub fn is_added(config: &Path, shortcut: &Shortcut) -> Result<bool, String> {
    Ok(Shortcuts::load(&config.join("shortcuts.vdf"))?.contains(shortcut))
}

/// Whether the entry of `shortcut` has every library picture (`config` as for `add`).
pub fn has_art(config: &Path, shortcut: &Shortcut) -> bool {
    let grid = config.join("grid");
    ArtKind::ALL.iter().all(|k| k.existing(&grid, shortcut.appid()).is_some())
}

// ---------------------------------------------------------------------------------------------
// Steam running, closed and opened

/// Whether Steam is running (Linux: a process `steam`; macOS: `steam_osx`; Windows:
/// `steam.exe`).
pub fn is_running() -> bool {
    #[cfg(target_os = "linux")]
    {
        // (This user's only: another user's Steam has its own library and cannot be closed.)
        let mine = |pid: u32| {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(format!("/proc/{pid}")).is_ok_and(|m| m.uid() == unsafe { libc::geteuid() })
        };
        if linux_processes().iter().any(|&(pid, _, ref n)| n == "steam" && mine(pid)) {
            return true;
        }
        // (Steam's own record of its process, when /proc's names are not readable.)
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        for f in [home.join(".steam").join("steam.pid"), home.join(".var").join("app").join(FLATPAK_ID).join(".steam").join("steam.pid")] {
            if let Some(pid) = std::fs::read_to_string(f).ok().and_then(|s| s.trim().parse::<i32>().ok()).filter(|&p| p > 0) {
                let alive = unsafe { libc::kill(pid, 0) } == 0;
                let named = std::fs::read_to_string(format!("/proc/{pid}/comm")).map(|c| c.trim() == "steam").unwrap_or(true);
                if alive && named {
                    return true;
                }
            }
        }
        false
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("/usr/bin/pgrep").args(["-x", "steam_osx"]).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
    }
    #[cfg(windows)]
    {
        windows_processes().iter().any(|(_, _, n)| n.eq_ignore_ascii_case("steam.exe"))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        false
    }
}

/// Asks Steam to close (`steam -shutdown`; on macOS it is asked to quit) and waits up to
/// `timeout` for it to be gone. Nothing to do when it is not running.
pub fn shutdown(install: &Install, timeout: Duration) -> Result<(), String> {
    if !is_running() {
        return Ok(());
    }
    let asked = ask_shutdown(install);
    if let Err(e) = asked {
        return Err(format!("Steam could not be asked to close: {e}."));
    }
    let end = Instant::now() + timeout;
    while Instant::now() < end {
        if !is_running() {
            // (Steam writes its files as it closes; a moment for its last processes.)
            std::thread::sleep(Duration::from_millis(500));
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err(format!("Steam did not close within {} seconds. Close it from its menu (Steam > Exit) and try again.", timeout.as_secs()))
}

fn ask_shutdown(install: &Install) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = install;
        let st = Command::new("/usr/bin/osascript").args(["-e", "tell application \"Steam\" to quit"]).stdout(Stdio::null()).stderr(Stdio::null()).status()?;
        if st.success() {
            return Ok(());
        }
        for app in mac_steam_apps() {
            let bin = app.join("Contents").join("MacOS").join("steam_osx");
            if bin.is_file() {
                return Command::new(bin).arg("-shutdown").stdout(Stdio::null()).stderr(Stdio::null()).spawn().map(reap);
            }
        }
        Err(io::Error::other("Steam's app was not found"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        steam_command(install, &["-shutdown"]).map(reap)
    }
}

/// Opens Steam (in the background; it is not waited for).
pub fn start(install: &Install) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let r = {
        let _ = install;
        Command::new("/usr/bin/open").args(["-g", "-a", "Steam"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().map(reap)
    };
    #[cfg(not(target_os = "macos"))]
    let r = steam_command(install, &[]).map(reap);
    r.map_err(|e| format!("Steam could not be opened: {e}."))
}

/// A started process waited for in the background (so none is left as a zombie).
fn reap(mut child: std::process::Child) {
    std::thread::spawn(move || {
        let _ = child.wait();
    });
}

/// Starts Steam's program of `install` with `args` (Linux: `steam`, else its `steam.sh`; Flatpak
/// `flatpak run`; Windows: its `steam.exe`).
#[cfg(not(target_os = "macos"))]
fn steam_command(install: &Install, args: &[&str]) -> io::Result<std::process::Child> {
    let spawn = |c: &mut Command| c.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    if cfg!(windows) {
        return spawn(&mut Command::new(install.root.join("steam.exe")));
    }
    if install.flatpak {
        return spawn(Command::new("flatpak").args(["run", FLATPAK_ID]));
    }
    match spawn(&mut Command::new("steam")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let sh = install.root.join("steam.sh");
            if sh.is_file() { spawn(&mut Command::new(sh)) } else { Err(e) }
        }
        r => r,
    }
}

#[cfg(target_os = "macos")]
fn mac_steam_apps() -> Vec<PathBuf> {
    let mut v = vec![PathBuf::from("/Applications/Steam.app")];
    if let Some(h) = std::env::var_os("HOME") {
        v.push(PathBuf::from(h).join("Applications").join("Steam.app"));
    }
    v
}

/// Whether this program was started by Steam (or runs in Steam's own session, as Steam Deck's
/// Game Mode), so that closing Steam would close it too: Steam's variables in the environment
/// (`SteamAppId`, `SteamGameId`, `SteamClientLaunch`, `STEAM_COMPAT_*`), a Steam process among
/// its parents, or gamescope's session with Steam running.
pub fn started_by_steam() -> bool {
    if steam_env(std::env::vars_os().map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))) {
        return true;
    }
    if steam_parent() {
        return true;
    }
    std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some() && is_running()
}

/// Whether the variables `vars` are those of a program Steam started.
fn steam_env(vars: impl IntoIterator<Item = (String, String)>) -> bool {
    vars.into_iter().any(|(k, v)| (["SteamAppId", "SteamGameId", "SteamClientLaunch"].contains(&k.as_str()) && !v.is_empty()) || k.starts_with("STEAM_COMPAT_"))
}

/// Whether a parent of this process (up to 32 up) is Steam's.
fn steam_parent() -> bool {
    let names = ["steam", "reaper", "steam_osx", "steam.exe", "steamwebhelper", "steamwebhelper.exe"];
    let mut pid = std::process::id();
    for _ in 0..32 {
        let Some((ppid, _)) = process_info(pid) else { return false };
        if ppid == 0 || ppid == pid {
            return false;
        }
        match process_info(ppid) {
            Some((_, name)) if names.iter().any(|n| n.eq_ignore_ascii_case(&name)) => return true,
            Some(_) => pid = ppid,
            None => return false,
        }
    }
    false
}

/// A process's parent and name.
fn process_info(pid: u32) -> Option<(u32, String)> {
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let ppid = parse_stat_ppid(&stat)?;
        let name = std::fs::read_to_string(format!("/proc/{pid}/comm")).ok()?.trim().to_string();
        Some((ppid, name))
    }
    #[cfg(target_os = "macos")]
    {
        let o = Command::new("/bin/ps").args(["-o", "ppid=,comm=", "-p", &pid.to_string()]).stderr(Stdio::null()).output().ok()?;
        let t = String::from_utf8_lossy(&o.stdout);
        let t = t.trim();
        let (ppid, comm) = t.split_once(char::is_whitespace)?;
        let name = Path::new(comm.trim()).file_name()?.to_string_lossy().into_owned();
        Some((ppid.trim().parse().ok()?, name))
    }
    #[cfg(windows)]
    {
        windows_processes().into_iter().find(|p| p.0 == pid).map(|(_, ppid, name)| (ppid, name))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = pid;
        None
    }
}

/// The parent's pid of a `/proc/<pid>/stat` line (after the name in parentheses, which may
/// hold spaces: the state, then the parent).
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_stat_ppid(stat: &str) -> Option<u32> {
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_whitespace().nth(1)?.parse().ok()
}

/// The processes (pid, parent, name) of /proc.
#[cfg(target_os = "linux")]
fn linux_processes() -> Vec<(u32, u32, String)> {
    let mut v = Vec::new();
    let Ok(rd) = std::fs::read_dir("/proc") else { return v };
    for e in rd.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        if let Ok(comm) = std::fs::read_to_string(e.path().join("comm")) {
            v.push((pid, 0, comm.trim().to_string()));
        }
    }
    v
}

/// The processes (pid, parent, program file name) of a ToolHelp snapshot.
#[cfg(windows)]
pub(crate) fn windows_processes() -> Vec<(u32, u32, String)> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS};
    let mut v = Vec::new();
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return v;
    }
    let mut e = PROCESSENTRY32W { dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32, ..Default::default() };
    let mut ok = unsafe { Process32FirstW(snap, &mut e) } != 0;
    while ok {
        let n = e.szExeFile.iter().position(|&c| c == 0).unwrap_or(e.szExeFile.len());
        v.push((e.th32ProcessID, e.th32ParentProcessID, String::from_utf16_lossy(&e.szExeFile[..n])));
        ok = unsafe { Process32NextW(snap, &mut e) } != 0;
    }
    unsafe { CloseHandle(snap) };
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("setup-core-steam-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn game(name: &str) -> Shortcut {
        Shortcut {
            name: name.into(),
            exe: PathBuf::from("/opt/prism5/prism5"),
            start_dir: PathBuf::from("/opt/prism5"),
            launch_options: format!("--app \"/games/{name}\""),
            icon_path: None,
        }
    }

    /// A shortcuts.vdf as Steam writes it: one shortcut of the player's with a float, a 64-bit
    /// number and a wide string Steam does not write today, then the file's ends.
    fn players_file() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"\x00shortcuts\x00");
        b.extend_from_slice(b"\x000\x00");
        b.extend_from_slice(b"\x02appid\x00");
        b.extend_from_slice(&(-123456789i32).to_le_bytes());
        b.extend_from_slice(b"\x01AppName\x00Some Emulator\x00");
        b.extend_from_slice(b"\x01Exe\x00\"/usr/bin/emu\"\x00");
        b.extend_from_slice(b"\x01LaunchOptions\x00-f\x00");
        b.extend_from_slice(b"\x02LastPlayTime\x00\x10\x20\x30\x40");
        b.extend_from_slice(b"\x03Ratio\x00\x00\x00\x80\x3f");
        b.extend_from_slice(b"\x07Big\x00\x01\x02\x03\x04\x05\x06\x07\x08");
        b.extend_from_slice(b"\x05Wide\x00h\x00i\x00\x00\x00");
        b.extend_from_slice(b"\x00tags\x00\x010\x00favorite\x00\x08");
        b.extend_from_slice(b"\x08");
        b.extend_from_slice(b"\x08");
        b.extend_from_slice(b"\x08");
        b
    }

    #[test]
    fn crc32_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn appid_of_a_known_shortcut() {
        // (zlib.crc32(b'"/usr/bin/foo"Foo') | 0x80000000.)
        let s = Shortcut { name: "Foo".into(), exe: "/usr/bin/foo".into(), start_dir: "/usr/bin".into(), launch_options: String::new(), icon_path: None };
        assert_eq!(s.exe_field(), "\"/usr/bin/foo\"");
        assert_eq!(s.appid(), 0xE322_A31D);
        assert_eq!(s.appid() as i32, -484_269_283);
        assert_eq!(rungameid(s.appid()), 0xE322_A31D_0200_0000);
        assert_eq!(quote(Path::new("\"/a b\"")), "\"/a b\"");
    }

    #[test]
    fn binary_vdf_round_trips_unknown_fields() {
        let b = players_file();
        let v = BinaryVdf::parse(&b).unwrap();
        assert_eq!(v.to_bytes(), b);
        let list = v.root.map("SHORTCUTS").unwrap();
        let e = list.map("0").unwrap();
        assert_eq!(e.int("AppID"), Some(-123456789));
        assert_eq!(e.str("appname"), Some("Some Emulator"));
        assert_eq!(e.get("Ratio"), Some(&Value::Other(3, vec![0, 0, 0x80, 0x3f])));
        // (Bytes after the root's end are kept too.)
        let mut t = b.clone();
        t.extend_from_slice(b"junk");
        assert_eq!(BinaryVdf::parse(&t).unwrap().to_bytes(), t);
        assert_eq!(BinaryVdf::parse(&[]).unwrap().root, Map::default());
    }

    #[test]
    fn malformed_files_are_refused() {
        let b = players_file();
        for cut in [5, 20, b.len() - 3] {
            assert!(BinaryVdf::parse(&b[..cut]).is_err(), "cut at {cut}");
        }
        assert!(BinaryVdf::parse(b"\x09what\x00\x08").is_err());
        assert!(Shortcuts::parse(b"\x01shortcuts\x00text\x00\x08").is_err());
        let deep: Vec<u8> = b"\x00a\x00".repeat(200);
        assert!(BinaryVdf::parse(&deep).is_err());

        // A file that cannot be read is left as it is.
        let d = tmp("malformed");
        let f = d.join("shortcuts.vdf");
        std::fs::write(&f, &b[..20]).unwrap();
        assert!(add(&d, &game("Demo"), &Art::default()).is_err());
        assert_eq!(std::fs::read(&f).unwrap(), &b[..20]);
        assert!(!d.join("shortcuts.vdf.prism5.bak").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn add_replace_remove() {
        let d = tmp("add");
        let f = d.join("shortcuts.vdf");
        let original = players_file();
        std::fs::write(&f, &original).unwrap();
        let g = game("Demo Game");

        let a = add(&d, &g, &Art::default()).unwrap();
        assert!(!a.replaced);
        assert_eq!(a.appid, g.appid());
        assert_eq!(std::fs::read(d.join("shortcuts.vdf.prism5.bak")).unwrap(), original);
        assert!(is_added(&d, &g).unwrap());
        let list = Shortcuts::load(&f).unwrap();
        assert_eq!(list.list().len(), 2);
        let ours = list.list()[1];
        assert_eq!(ours.int("appid"), Some(g.appid() as i32));
        assert_eq!(ours.str("Exe"), Some("\"/opt/prism5/prism5\""));
        assert_eq!(ours.str("StartDir"), Some("\"/opt/prism5\""));
        assert_eq!(ours.map("tags").unwrap().str("0"), Some(TAG));
        assert_eq!(ours.int("AllowOverlay"), Some(1));
        // (The player's shortcut is as it was, byte for byte.)
        let mut first = Vec::new();
        write_map(&Map(vec![(b"0".to_vec(), Value::Map(list.list()[0].clone()))]), &mut first);
        assert!(original.windows(first.len()).any(|w| w == first));

        // Adding again updates in place; the player's settings in it stay.
        let mut moved = g.clone();
        moved.exe = PathBuf::from("/new/prism5");
        let mut l = Shortcuts::load(&f).unwrap();
        if let Some(Value::Map(e)) = l.list_mut().get_mut("1") {
            e.set("IsHidden", Value::Int(1));
        }
        l.save(&f).unwrap();
        let b = add(&d, &moved, &Art::default()).unwrap();
        assert!(b.replaced);
        let list = Shortcuts::load(&f).unwrap();
        assert_eq!(list.list().len(), 2);
        assert_eq!(list.list()[1].str("Exe"), Some("\"/new/prism5\""));
        assert_eq!(list.list()[1].int("IsHidden"), Some(1));
        assert_eq!(list.list()[1].map("tags").unwrap().0.len(), 1);
        let again = list.to_bytes();
        add(&d, &moved, &Art::default()).unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), again);
        // (The backup is the file before our first write, kept.)
        assert_eq!(std::fs::read(d.join("shortcuts.vdf.prism5.bak")).unwrap(), original);

        // Removing leaves the player's list as it was.
        assert!(remove(&d, &moved).unwrap());
        assert!(!remove(&d, &moved).unwrap());
        assert!(!is_added(&d, &moved).unwrap());
        assert_eq!(std::fs::read(&f).unwrap(), original);
        assert!(!d.join("shortcuts.vdf.prism5.tmp").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn arguments_are_quoted_for_whom_reads_them() {
        assert_eq!(arg_for("/g/A Game.zar", false), "\"/g/A Game.zar\"");
        assert_eq!(arg_for("/g/a\"$b`c\\d", false), "\"/g/a\\\"\\$b\\`c\\\\d\"");
        assert_eq!(arg_for(r"C:\A Game\", true), "\"C:\\A Game\\\\\"");
        assert_eq!(plain(PathBuf::from(r"\\?\C:\Steam")), PathBuf::from(r"C:\Steam"));
        assert_eq!(plain(PathBuf::from(r"\\?\UNC\pc\x")), PathBuf::from(r"\\?\UNC\pc\x"));
    }

    /// PriSm5 uninstalled: its own entries go, with their pictures; an installed game's, another
    /// program's and one not tagged ours stay.
    #[test]
    fn entries_of_a_folder_go() {
        let d = tmp("under");
        let sc = |name: &str, exe: &str| Shortcut { name: name.into(), exe: PathBuf::from(exe), start_dir: PathBuf::from("/x"), launch_options: String::new(), icon_path: None };
        let mut l = Shortcuts::default();
        for s in [sc("A", "/opt/p/prism5-os"), sc("B", "/apps/B/prism5"), sc("C", "/opt/p/sub/prism5")] {
            l.upsert(&s, "");
        }
        let a = sc("A", "/opt/p/prism5-os").appid();
        std::fs::create_dir_all(d.join("grid")).unwrap();
        l.save(&d.join("shortcuts.vdf")).unwrap();
        std::fs::write(d.join("grid").join(ArtKind::Icon.file_name(a)), b"x").unwrap();
        let configs = [d.clone(), d.join("no-such-user")];
        assert_eq!(remove_under(&configs, Path::new("/opt/p")), Ok(1));
        let names: Vec<String> = Shortcuts::load(&d.join("shortcuts.vdf")).unwrap().list().iter().filter_map(|e| e.str("AppName").map(String::from)).collect();
        assert_eq!(names, ["B", "C"]);
        assert!(!d.join("grid").join(ArtKind::Icon.file_name(a)).exists());
        assert_eq!(remove_under(&configs, Path::new("/opt/p")), Ok(0));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn duplicates_collapse_and_renumber() {
        let mut l = Shortcuts::default();
        let a = game("A");
        let b = game("B");
        l.upsert(&a, "");
        l.upsert(&b, "");
        // (A copy of A that an older version left, by the same program and arguments.)
        let mut copy = l.list()[0].clone();
        copy.set("AppName", st("A (old)"));
        copy.set("appid", Value::Int(7));
        l.list_mut().0.push((b"2".to_vec(), Value::Map(copy)));
        let up = l.upsert(&a, "");
        assert!(up.replaced);
        assert_eq!(up.stale, vec![7]);
        let keys: Vec<_> = l.vdf.root.map("shortcuts").unwrap().0.iter().map(|(k, _)| String::from_utf8(k.clone()).unwrap()).collect();
        assert_eq!(keys, ["0", "1"]);
        assert_eq!(l.remove(&b), vec![b.appid()]);
        assert_eq!(l.list().len(), 1);
        assert_eq!(l.vdf.root.map("shortcuts").unwrap().0[0].0, b"0");
    }

    #[test]
    fn empty_file_gets_steams_layout() {
        let mut l = Shortcuts::default();
        l.upsert(&game("X"), "/i.png");
        let b = l.to_bytes();
        assert!(b.starts_with(b"\x00shortcuts\x00\x000\x00\x02appid\x00"));
        assert!(b.ends_with(b"\x00tags\x00\x010\x00PriSm5\x00\x08\x08\x08\x08"));
        assert_eq!(Shortcuts::parse(&b).unwrap(), l);
    }

    #[test]
    fn login_users_parse() {
        let text = r#"
"users"
{
	"76561197960287930"
	{
		"AccountName"		"first"
		"PersonaName"		"First \"One\""
		"MostRecent"		"0"
		"Timestamp"		"1700000000"
	}
	// a comment
	"76561198000000000"
	{
		"AccountName"		"second"
		"PersonaName"		"Second"
		"MostRecent"		"1"
		"Timestamp"		"1600000000"
	}
}
"#;
        let u = login_users(text);
        assert_eq!(u.len(), 2);
        assert_eq!(u[0].account_id(), Some(22202));
        assert_eq!(u[0].persona.as_deref(), Some("First \"One\""));
        assert!(!u[0].most_recent && u[1].most_recent);
        assert_eq!(u[1].timestamp, 1_600_000_000);
        assert!(login_users("\"users\" {").is_empty());

        // The users of an install: numbered folders, the most recent login first.
        let root = tmp("users");
        for id in ["0", "22202", "39734272", "anonymous"] {
            std::fs::create_dir_all(root.join("userdata").join(id)).unwrap();
        }
        std::fs::create_dir_all(root.join("config")).unwrap();
        std::fs::write(root.join("config").join("loginusers.vdf"), text).unwrap();
        let us = users(&root);
        assert_eq!(us.iter().map(|u| u.id).collect::<Vec<_>>(), [39734272, 22202]);
        assert_eq!(us[0].name.as_deref(), Some("Second"));
        assert_eq!(us[0].config, root.join("userdata").join("39734272").join("config"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn linked_roots_count_once() {
        let home = tmp("roots");
        let real = home.join(".local").join("share").join("Steam");
        std::fs::create_dir_all(real.join("userdata")).unwrap();
        std::fs::create_dir_all(home.join(".steam")).unwrap();
        std::os::unix::fs::symlink(&real, home.join(".steam").join("steam")).unwrap();
        let flat = home.join(".var").join("app").join(FLATPAK_ID).join(".local").join("share").join("Steam");
        std::fs::create_dir_all(flat.join("config")).unwrap();
        let found = installs_among(&linux_candidates(&home, None));
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].root, std::fs::canonicalize(&real).unwrap());
        assert!(!found[0].flatpak && found[1].flatpak);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn grid_file_names() {
        let id = game("Foo").appid();
        assert!(id >= 0x8000_0000);
        let names: Vec<String> = ArtKind::ALL.iter().map(|k| k.file_name(3810698013)).collect();
        assert_eq!(names, ["3810698013p.png", "3810698013.png", "3810698013_hero.png", "3810698013_logo.png", "3810698013_icon.png"]);
    }

    fn picture(w: u32, h: u32) -> Vec<u8> {
        let mut rgb = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgb.extend_from_slice(&[(x * 255 / w) as u8, (y * 255 / h) as u8, 128]);
            }
        }
        crate::png::rgb(w, h, &rgb)
    }

    #[test]
    fn artwork_sizes_and_files() {
        let art = Art { icon_png: Some(picture(64, 64)), background_png: Some(picture(192, 108)), ..Art::default() };
        let (pics, notes) = compose(&art);
        assert!(notes.is_empty(), "{notes:?}");
        let sizes: Vec<(ArtKind, (u32, u32))> = pics.iter().map(|(k, b)| (*k, crate::icon::png_size(b).unwrap())).collect();
        assert_eq!(
            sizes,
            [(ArtKind::Portrait, (600, 900)), (ArtKind::Wide, (920, 430)), (ArtKind::Hero, (1920, 620)), (ArtKind::Logo, (512, 512)), (ArtKind::Icon, (256, 256))]
        );
        // (The portrait's middle is the icon, its corner the darkened background.)
        let p = crate::icon::decode(&pics[0].1).unwrap();
        let mid = &p.px[((450 * 600 + 300) * 4) as usize..][..3];
        let corner = &p.px[..3];
        assert!(mid[2] > 100 && corner[2] < 80, "{mid:?} {corner:?}");

        // Only an icon: every picture still made. Nothing: none, a note.
        assert_eq!(compose(&Art { icon_png: Some(picture(32, 32)), ..Art::default() }).0.len(), 5);
        let (none, notes) = compose(&Art::default());
        assert!(none.is_empty() && notes.len() == 1);
        // An undecodable icon goes in as it is.
        let raw = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x10\0\0\0\x10\x08\x03\0\0\0".to_vec();
        let (pics, notes) = compose(&Art { icon_png: Some(raw.clone()), ..Art::default() });
        assert_eq!(pics.iter().map(|p| p.0).collect::<Vec<_>>(), [ArtKind::Logo, ArtKind::Icon]);
        assert_eq!(pics[0].1, raw);
        assert_eq!(notes.len(), 1);

        // Written by add and removed by remove; the icon field names the grid's icon.
        let d = tmp("art");
        let g = game("Art Game");
        let a = add(&d, &g, &art).unwrap();
        assert_eq!(a.art.len(), 5);
        for k in ArtKind::ALL {
            assert!(d.join("grid").join(k.file_name(a.appid)).is_file());
        }
        let list = Shortcuts::load(&d.join("shortcuts.vdf")).unwrap();
        assert_eq!(list.list()[0].str("icon").map(PathBuf::from), Some(d.join("grid").join(ArtKind::Icon.file_name(a.appid))));
        // (A new program is a new id: the old id's artwork goes.)
        let mut moved = g.clone();
        moved.exe = "/elsewhere/prism5".into();
        let b = add(&d, &moved, &art).unwrap();
        assert_ne!(a.appid, b.appid);
        assert!(!d.join("grid").join(ArtKind::Hero.file_name(a.appid)).exists());
        assert!(remove(&d, &moved).unwrap());
        assert!(!d.join("grid").join(ArtKind::Portrait.file_name(b.appid)).exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Pictures the player chose in Steam stay when the entry is updated, also under a new id;
    /// removed and added again it has ours.
    #[test]
    fn chosen_pictures_stay() {
        let d = tmp("chosen");
        let grid = d.join("grid");
        let ready: Vec<(ArtKind, &'static [u8])> = ArtKind::ALL.iter().map(|&k| (k, &b"ours"[..])).collect();
        let art = Art { ready, ..Art::default() };
        let g = game("Own Entry");
        let a = add(&d, &g, &art).unwrap();
        assert_eq!(a.art.len(), 5);
        assert!(has_art(&d, &g));

        std::fs::write(grid.join(ArtKind::Hero.file_name(a.appid)), b"chosen").unwrap();
        std::fs::remove_file(grid.join(ArtKind::Portrait.file_name(a.appid))).unwrap();
        std::fs::write(grid.join(format!("{}p.jpg", a.appid)), b"chosen too").unwrap();
        std::fs::remove_file(grid.join(ArtKind::Logo.file_name(a.appid))).unwrap();
        assert!(!has_art(&d, &g));
        let again = add(&d, &g, &art).unwrap();
        assert_eq!(again.art, [grid.join(ArtKind::Logo.file_name(a.appid))]);

        let mut moved = g.clone();
        moved.exe = "/elsewhere/prism5".into();
        let b = add(&d, &moved, &art).unwrap();
        assert!(has_art(&d, &moved));
        assert_eq!(std::fs::read(grid.join(ArtKind::Hero.file_name(b.appid))).unwrap(), b"chosen");
        assert_eq!(std::fs::read(grid.join(format!("{}p.jpg", b.appid))).unwrap(), b"chosen too");
        assert!(ArtKind::ALL.iter().all(|k| k.existing(&grid, a.appid).is_none()));

        assert!(remove(&d, &moved).unwrap());
        assert_eq!(std::fs::read_dir(&grid).unwrap().count(), 0);
        let c = add(&d, &moved, &art).unwrap();
        assert_eq!(std::fs::read(grid.join(ArtKind::Hero.file_name(c.appid))).unwrap(), b"ours");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn steam_environment() {
        let v = |k: &str, val: &str| vec![(k.to_string(), val.to_string())];
        assert!(steam_env(v("SteamAppId", "0")));
        assert!(steam_env(v("SteamGameId", "16357226473617702912")));
        assert!(steam_env(v("STEAM_COMPAT_DATA_PATH", "/x")));
        assert!(!steam_env(v("SteamAppId", "")));
        assert!(!steam_env(v("HOME", "/home/a")));
        assert_eq!(parse_stat_ppid("1234 (a (b) c) S 987 1234 0"), Some(987));
    }
}
