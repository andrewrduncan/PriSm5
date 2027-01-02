//! Application services: AppContent (+ param.sfo), UserService, SystemService, PlayGo.

use crate::hle::{Registry, cstr, write_cstr};
use crate::{fixed, reg, sysv};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone)]
pub enum SfoValue {
    Int(u32),
    Str(String),
}

/// Parses `/app0/sce_sys/param.sfo` once; failed file reads are not cached.
pub fn param_sfo() -> &'static HashMap<String, SfoValue> {
    static SFO: OnceLock<HashMap<String, SfoValue>> = OnceLock::new();
    param_sfo_with(&SFO, || crate::hle::kernel::fs::read_file("/app0/sce_sys/param.sfo").ok())
}

fn param_sfo_with(sfo: &OnceLock<HashMap<String, SfoValue>>, read: impl FnOnce() -> Option<Vec<u8>>) -> &HashMap<String, SfoValue> {
    static NONE: OnceLock<HashMap<String, SfoValue>> = OnceLock::new();
    if let Some(v) = sfo.get() {
        return v;
    }
    let Some(b) = read() else {
        crate::warn!("param.sfo not found");
        return NONE.get_or_init(HashMap::new);
    };
    sfo.get_or_init(|| {
        let mut m = HashMap::new();
        let rd32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let rd16 = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap());
        if b.len() < 20 || rd32(0) != 0x4653_5000 {
            crate::warn!("param.sfo has a bad header");
            return m;
        }
        let (keys, data, n) = (rd32(8) as usize, rd32(12) as usize, rd32(16) as usize);
        for i in 0..n {
            let e = 20 + i * 16;
            if e + 16 > b.len() {
                break;
            }
            let ko = keys + rd16(e) as usize;
            let fmt = rd16(e + 2);
            let len = rd32(e + 4) as usize;
            let off = data + rd32(e + 12) as usize;
            let kend = b[ko..].iter().position(|&c| c == 0).map(|p| ko + p).unwrap_or(b.len());
            let key = String::from_utf8_lossy(&b[ko..kend]).into_owned();
            let v = if fmt == 0x0404 {
                SfoValue::Int(rd32(off))
            } else {
                let s = &b[off..off + len];
                let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
                SfoValue::Str(String::from_utf8_lossy(&s[..end]).into_owned())
            };
            m.insert(key, v);
        }
        crate::info!("param.sfo: TITLE_ID={:?} APP_VER={:?} CATEGORY={:?}", m.get("TITLE_ID"), m.get("APP_VER"), m.get("CATEGORY"));
        m
    })
}

fn sfo_int(key: &str) -> Option<u32> {
    match param_sfo().get(key) {
        Some(SfoValue::Int(v)) => Some(*v),
        _ => None,
    }
}

/// `/app0/sce_sys/param.json` (PS5), parsed once. A file that cannot be read is not remembered:
/// asked before `/app0` is mounted, the answer would stand for the whole session, and with it the
/// wrong title id (0.2.11 on Windows looked for every game's saves in another title's folder).
pub fn param_json() -> &'static serde_json::Value {
    static J: OnceLock<serde_json::Value> = OnceLock::new();
    param_json_with(&J, || crate::hle::kernel::fs::read_file("/app0/sce_sys/param.json").ok())
}

fn param_json_with(j: &OnceLock<serde_json::Value>, read: impl FnOnce() -> Option<Vec<u8>>) -> &serde_json::Value {
    static NONE: serde_json::Value = serde_json::Value::Null;
    if let Some(v) = j.get() {
        return v;
    }
    let Some(b) = read() else {
        crate::warn!("param.json not found");
        return &NONE;
    };
    j.get_or_init(|| {
        serde_json::from_slice(&b).unwrap_or_else(|e| {
            crate::warn!("param.json unreadable: {e}");
            serde_json::Value::Null
        })
    })
}

fn json_int(key: &str) -> Option<i64> {
    param_json().get(key).and_then(|v| v.as_i64())
}

pub const USER_ID: i32 = 1;
static USER_EVENT_SENT: AtomicBool = AtomicBool::new(false);
static PLAYGO_CHUNKS: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();

const PLAYGO_HANDLE: i32 = 1;
const LOCUS_LOCAL_FAST: i8 = 3;
const PG_INVALID_ARGUMENT: i32 = 0x80B2_0004u32 as i32;
const PG_BAD_HANDLE: i32 = 0x80B2_0009u32 as i32;
const PG_BAD_POINTER: i32 = 0x80B2_000Au32 as i32;
const PG_BAD_SIZE: i32 = 0x80B2_000Bu32 as i32;
const PG_BAD_CHUNK_ID: i32 = 0x80B2_000Cu32 as i32;
const PG_BAD_SPEED: i32 = 0x80B2_000Du32 as i32;
const PG_BAD_LOCUS: i32 = 0x80B2_0010u32 as i32;

/// The chunks of the package: all installed (the whole tree is supplied), so all report as local.
/// Sorted ids, from `playgo-chunkdefs.xml` (a packaging file some trees keep), the package's own
/// `playgo-chunk.dat`, or the `playgo_stub.dat` a tree without that table may carry in its place, or the
/// numbers its archives are named by. Worked out from the game's files at each start.
/// A title told that a chunk of its is undefined takes it as not installed yet (STAR WARS Galactic
/// Racer, 15 chunks, 2026-12-17; Street Fighter 6, 2 chunks: its second archive was never opened
/// and its fights had no fighters or stage, 2026-12-29).
fn playgo_chunks() -> &'static [u16] {
    PLAYGO_CHUNKS.get_or_init(|| {
        let read = crate::hle::kernel::fs::read_file;
        let mut ids: Vec<u16> = read("/app0/playgo-chunkdefs.xml")
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .map(|x| {
                x.split("<chunk id=\"").skip(1).filter_map(|t| t.split('"').next()?.parse::<u16>().ok()).collect()
            })
            .unwrap_or_default();
        if ids.is_empty() {
            let n = read("/app0/sce_sys/playgo-chunk.dat")
                .ok()
                .and_then(|b| chunk_dat_count(&b))
                .or_else(|| read("/app0/playgo_stub.dat").ok().and_then(|b| chunk_stub_count(&b)));
            ids.extend(0..n.unwrap_or(0));
        }
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            ids = archive_chunks(crate::game::source().files_under("").iter().map(String::as_str));
            if !ids.is_empty() {
                crate::info!("PlayGo: no chunk table in the game's files: its chunks taken from its archives' numbers");
            }
        }
        if ids.is_empty() {
            crate::warn!("PlayGo: the game's files do not say how many chunks it has: taken as one. A game with more takes the others as not installed");
            ids.push(0);
        }
        crate::info!("PlayGo: {} chunk definition(s) (ids {}..={}), all reported installed (local)", ids.len(), ids[0], ids[ids.len() - 1]);
        ids
    })
}

/// The number of chunks a `playgo-chunk.dat` defines (their ids are their places in it): "plgx",
/// the count as u16 at 0xA, the chunk table's {offset, size} as u32 at 0xC0, 0x20 bytes a chunk.
/// None when the table does not hold that many.
fn chunk_dat_count(b: &[u8]) -> Option<u16> {
    let word = |at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize);
    if b.get(..4)? != b"plgx" {
        return None;
    }
    let n = u16::from_le_bytes(b.get(0xA..0xC)?.try_into().ok()?);
    let (at, size) = (word(0xC0)?, word(0xC4)?);
    (size == n as usize * 0x20 && at.checked_add(size)? <= b.len()).then_some(n)
}

/// The number of chunks a `playgo_stub.dat` gives: text, the chunk count on its first line and the
/// scenario count on its second.
fn chunk_stub_count(b: &[u8]) -> Option<u16> {
    let n = std::str::from_utf8(b).ok()?.lines().next()?.trim().parse::<u16>().ok()?;
    (1..=1000).contains(&n).then_some(n)
}

/// The chunks a tree's archives are numbered by (`re_chunk_001.pak`, `pakchunk12-ps5.pak`), and the
/// first, which every package has. Empty when none is numbered. Only `.pak` files: other files
/// with a chunk's number are parts of a level.
fn archive_chunks<'a>(files: impl Iterator<Item = &'a str>) -> Vec<u16> {
    let mut ids: Vec<u16> = files
        .filter_map(|f| {
            let name = f.rsplit('/').next()?.to_ascii_lowercase();
            if name.starts_with("._") || !name.ends_with(".pak") {
                return None;
            }
            let rest = name.split_once("chunk")?.1.trim_start_matches(['_', '-']);
            let digits = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
            rest[..digits].parse::<u16>().ok().filter(|n| *n < 1000)
        })
        .collect();
    if !ids.is_empty() {
        ids.push(0);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[test]
fn chunks_are_told_by_the_archives_numbers() {
    let of = |l: &[&str]| archive_chunks(l.iter().copied());
    assert_eq!(of(&["re_chunk_000.pak", "re_chunk_001.pak", "._re_chunk_002.pak", "eboot.bin"]), [0, 1]);
    assert_eq!(of(&["g/paks/pakchunk0-ps5.pak", "g/paks/pakchunk0-ps5.ucas", "g/paks/pakchunk12-ps5.pak"]), [0, 12]);
    assert_eq!(of(&["re_chunk_000.pak.patch_001.pak", "re_chunk_003.pak"]), [0, 3]);
    assert!(of(&["world/chunk_12.mesh", "data.pak", "chunk.pak"]).is_empty());
}

#[test]
fn the_stub_of_a_chunk_table_is_counted() {
    assert_eq!(chunk_stub_count(b"2\n1\n"), Some(2));
    assert_eq!(chunk_stub_count(b"15\r\n1\r\n"), Some(15));
    for other in [&b""[..], b"0\n1\n", b"plgx", b"65535\n", b"\xff\n"] {
        assert_eq!(chunk_stub_count(other), None);
    }
}

#[test]
fn the_package_chunk_table_is_counted() {
    let mut b = vec![0u8; 0x100 + 15 * 0x20];
    b[..4].copy_from_slice(b"plgx");
    b[0xA] = 15;
    b[0xC0..0xC4].copy_from_slice(&0x100u32.to_le_bytes());
    b[0xC4..0xC8].copy_from_slice(&0x1E0u32.to_le_bytes());
    assert_eq!(chunk_dat_count(&b), Some(15));
    assert_eq!(chunk_dat_count(&b[..b.len() - 1]), None, "a cut table");
    assert_eq!(chunk_dat_count(b"plgx"), None);
    b[0] = 0;
    assert_eq!(chunk_dat_count(&b), None, "another file");
}

fn chunk_defined(id: u16) -> bool {
    let defined = playgo_chunks().binary_search(&id).is_ok();
    // (Each id once, the first 32: a title may probe every id there could be.)
    static ASKED: parking_lot::Mutex<Vec<u16>> = parking_lot::Mutex::new(Vec::new());
    let mut asked = ASKED.lock();
    if asked.len() < 32 && !asked.contains(&id) {
        asked.push(id);
        crate::info!("PlayGo: the game asks for chunk {id}: {}", if defined { "installed" } else { "not one of its chunks" });
    }
    defined
}

static PLAYGO_SPEED: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1); // TRICKLE

sysv! {
    // ---- AppContent
    fn sceAppContentInitialize(init: *const u8, boot: *mut u8) -> i32 {
        if !boot.is_null() { std::ptr::write_bytes(boot, 0, 40); }
        let j = param_json();
        crate::info!("param.json: {} {} {}", j.get("titleId").and_then(|v| v.as_str()).unwrap_or("?"),
            j.get("contentId").and_then(|v| v.as_str()).unwrap_or("?"), j.get("contentVersion").and_then(|v| v.as_str()).unwrap_or("?"));
        0
    }
    fn sceAppContentAppParamGetInt(id: i32, value: *mut i32) -> i32 {
        if value.is_null() { return 0x80D9_0002u32 as i32; }
        *value = match id {
            0 => 3, // SKU_FLAG_FULL
            // (The region value: the PC tab's Language Region may answer another region's,
            // `pcsettings::region_param`.)
            1 => crate::pcsettings::region_param(json_int("userDefinedParam1").unwrap_or(0) as i32),
            2..=4 => json_int(&format!("userDefinedParam{id}")).unwrap_or(0) as i32,
            _ => return 0x80D9_0002u32 as i32,
        };
        // (Once: when the game asks, and what for the region value.)
        static ASKED: [AtomicBool; 5] = [const { AtomicBool::new(false) }; 5];
        if (0..5).contains(&id) && !ASKED[id as usize].swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::info!("app: the game asked its parameter {id}: {}", *value);
        }
        crate::debug!("sceAppContentAppParamGetInt({id}) = {}", *value);
        0
    }
    /// The temporary data area: mounted at /temp0 from the start (`boot::mount_filesystems`), its
    /// mount point written (char[16]).
    fn sceAppContentTemporaryDataMount2(option: u32, mount_point: *mut u8) -> i32 {
        if mount_point.is_null() { return 0x80D9_0002u32 as i32; }
        write_cstr(mount_point, 16, "/temp0");
        0
    }
    /// Empties the temporary data area.
    fn sceAppContentTemporaryDataFormat(mount_point: *const u8) -> i32 { format_area("/temp0") }
    fn sceAppContentTemporaryDataGetAvailableSpaceKb(mount_point: *const u8, kb: *mut u64) -> i32 {
        if kb.is_null() { return 0x80D9_0002u32 as i32; }
        *kb = area_dir("/temp0").and_then(|p| free_kib(&p)).unwrap_or(1 << 20);
        0
    }
    /// Formatting the downloadable data area: nothing is deleted. All titles share one /download0
    /// here, and what another title keeps in it must stay.
    fn sceAppContentDownloadDataFormat(mount_point: *const u8) -> i32 {
        crate::info!("app: the title formats /download0: left as it is");
        0
    }
    /// Free space for downloadable data, KiB: the free space of the host volume holding the
    /// runtime's directories.
    fn sceAppContentDownloadDataGetAvailableSpaceKb(mount_point: *const u8, kb: *mut u64) -> i32 {
        if kb.is_null() { return 0x80D9_0002u32 as i32; }
        *kb = crate::hle::kernel::fs::resolve("/download0")
            .and_then(|r| r.candidates.first().and_then(|p| free_kib(p)))
            .unwrap_or(16 << 20);
        0
    }
    fn sceAppContentGetAddcontInfoList(label: u32, list: *mut u8, num: u32, hit: *mut u32) -> i32 {
        if !hit.is_null() { *hit = 0; }
        crate::info!("sceAppContentGetAddcontInfoList: no additional content installed");
        0
    }

    // ---- UserService
    fn sceUserServiceInitialize(params: *const u8) -> i32 { 0 }
    fn sceUserServiceInitialize2(threadprio: i32, affinity: u64) -> i32 { 0 }
    fn sceUserServiceTerminate() -> i32 { 0 }
    fn sceUserServiceGetInitialUser(user: *mut i32) -> i32 {
        if user.is_null() { return 0x8096_0003u32 as i32; }
        *user = USER_ID;
        0
    }
    fn sceUserServiceGetLoginUserIdList(list: *mut i32) -> i32 {
        if list.is_null() { return 0x8096_0003u32 as i32; }
        *list = USER_ID;
        for i in 1..4 { *list.add(i) = -1; }
        0
    }
    fn sceUserServiceGetUserName(user: i32, name: *mut u8, size: u64) -> i32 {
        write_cstr(name, size as usize, "Hunter");
        0
    }
    /// The accessibility vibration setting. Its value's layout is not public; the output is left
    /// as the caller set it, so the title keeps its default (what the lenient import did).
    fn sceUserServiceGetAccessibilityVibration(user: i32, out: *mut u8) -> i32 { crate::hle::stub_log("sceUserServiceGetAccessibilityVibration (title default)", 0); 0 }
    /// The accessibility trigger-effect setting, the same way.
    fn sceUserServiceGetAccessibilityTriggerEffect(user: i32, out: *mut u8) -> i32 { crate::hle::stub_log("sceUserServiceGetAccessibilityTriggerEffect (title default)", 0); 0 }
    /// The user's age level (an int; God of War Sons of Sparta's Unity player copies it into
    /// its user record). The console's encoding is not public: an adult account (18) is reported.
    fn sceUserServiceGetAgeLevel(user: i32, level: *mut i32) -> i32 {
        if level.is_null() { return 0x8096_0003u32 as i32; }
        *level = 18;
        0
    }
    /// Accessibility settings the system menu holds per user, each an int: zoom off, zoom
    /// following focus off, chat transcription off, the default press-and-hold delay (0). A
    /// fresh console account has them all at these defaults.
    fn sceUserServiceGetAccessibilityZoomEnabled(user: i32, out: *mut i32) -> i32 { user_int(out, 0) }
    fn sceUserServiceGetAccessibilityZoomFollowFocus(user: i32, out: *mut i32) -> i32 { user_int(out, 0) }
    fn sceUserServiceGetAccessibilityChatTranscription(user: i32, out: *mut i32) -> i32 { user_int(out, 0) }
    fn sceUserServiceGetAccessibilityPressAndHoldDelay(user: i32, out: *mut i32) -> i32 { user_int(out, 0) }
    /// The player's game presets (the console's Settings, Saved Data and Game/App Settings):
    /// {u64 size, u32 fields...}, each field 0 = not set, so that the title keeps its own default.
    /// Only the performance or quality preset can be set here (`game_priority`).
    fn sceUserServiceGetGamePresets(user: i32, presets: *mut u64) -> i32 {
        if presets.is_null() { return 0x8096_0003u32 as i32; }
        let size = (*presets).clamp(8, 0x100) as usize;
        let block = std::slice::from_raw_parts_mut(::platform::guestspace::host(presets as u64) as *mut u8, size);
        write_game_presets(block, game_priority());
        0
    }
    fn sceUserServiceGetEvent(ev: *mut i32) -> i32 {
        if !USER_EVENT_SENT.swap(true, Ordering::SeqCst) {
            *ev = 0; // LOGIN
            *ev.add(1) = USER_ID;
            return 0;
        }
        0x8096_0007u32 as i32 // NO_EVENT
    }

    // ---- SystemService
    fn sceSystemServiceGetStatus(status: *mut u8) -> i32 {
        // SceSystemServiceStatus: int32 eventNum + 5 bools (+ reserved, left untouched).
        if !status.is_null() { std::ptr::write_bytes(status, 0, 9); }
        0
    }
    fn sceSystemServiceReceiveEvent(ev: *mut u8) -> i32 { 0x80A1_0003u32 as i32 }
    fn sceSystemServiceParamGetInt(id: i32, value: *mut i32) -> i32 {
        if value.is_null() { return 0x80A1_0002u32 as i32; }
        *value = match id {
            1 => 1,    // LANG: English (United States)
            2 => 0,    // DATE_FORMAT: YYYYMMDD
            3 => 1,    // TIME_FORMAT: 24 hour
            4 => 0,    // TIME_ZONE (minutes)
            5 => 0,    // SUMMERTIME
            7 => 0,    // GAME_PARENTAL_LEVEL: off
            1000 => 1, // ENTER_BUTTON_ASSIGN: cross
            _ => {
                crate::warn!("sceSystemServiceParamGetInt: unknown id {id}");
                return 0x80A1_0002u32 as i32;
            }
        };
        0
    }
    fn sceSystemServiceParamGetString(id: i32, buf: *mut u8, size: u64) -> i32 {
        write_cstr(buf, size as usize, "PS4");
        0
    }
    /// SceSystemServiceDisplaySafeAreaInfo {float ratio; reserved[128]}: the
    /// whole display is safe (the console default).
    fn sceSystemServiceGetDisplaySafeAreaInfo(info: *mut f32) -> i32 {
        if info.is_null() { return 0x80A1_0002u32 as i32; }
        std::ptr::write_bytes(::platform::guestspace::host(info as u64) as *mut u8, 0, 4 + 128);
        *info = safe_area_ratio();
        0
    }
    /// The HDR tone-map luminances of the system's HDR adjustment: {f32 max full-frame, f32 max,
    /// f32 min} in nits (`tone_map_luminance`). (The layout is the SDK's
    /// SceSystemServiceHdrToneMapLuminance as public research has it; unconfirmed.)
    fn sceSystemServiceGetHdrToneMapLuminance(out: *mut f32) -> i32 {
        if out.is_null() { return 0x80A1_0002u32 as i32; }
        let l = tone_map_luminance(crate::hle::libs::videoout::dynamic_range());
        // (Logged at the first call and whenever the values given change: the panel's.)
        static LOGGED: parking_lot::Mutex<Option<[f32; 3]>> = parking_lot::Mutex::new(None);
        if LOGGED.lock().replace(l) != Some(l) {
            crate::info!("sceSystemServiceGetHdrToneMapLuminance -> {l:?} nits");
        }
        for (i, v) in l.into_iter().enumerate() {
            *out.add(i) = v;
        }
        0
    }
    /// System setting to skip notice screens: off, so the title shows its
    /// notices as on a console with default settings.
    fn sceSystemServiceGetNoticeScreenSkipFlag(flag: *mut u8) -> i32 {
        if flag.is_null() { return 0x80A1_0002u32 as i32; }
        *flag = 0;
        0
    }
    /// Stops the system setting the "skip the notice screen" flag by itself; there is no
    /// notice screen here.
    fn sceSystemServiceDisableNoticeScreenSkipFlagAutoSet() -> i32 { 0 }
    fn sceSystemServiceHideSplashScreen() -> i32 {
        crate::info!("sceSystemServiceHideSplashScreen");
        0
    }

    // ---- PlayGo: argument checks and error codes follow the library's
    // documented behavior (codes per public sources, docs/PROVENANCE.md). Titles
    // probe chunk ids and rely on BAD_CHUNK_ID for undefined ones: this
    // title collects accepted ids (0..999 probed) into a 128-bit set.
    fn scePlayGoOpen(handle: *mut i32, param: *const u8) -> i32 {
        if handle.is_null() { return PG_BAD_POINTER; }
        if !param.is_null() { return PG_INVALID_ARGUMENT; }
        playgo_chunks();
        *handle = PLAYGO_HANDLE;
        0
    }
    fn scePlayGoGetLocus(handle: i32, ids: *const u16, n: u32, loci: *mut i8) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if ids.is_null() || loci.is_null() { return PG_BAD_POINTER; }
        if n == 0 { return PG_BAD_SIZE; }
        for i in 0..n as usize {
            if !chunk_defined(*ids.add(i)) { return PG_BAD_CHUNK_ID; }
            *loci.add(i) = LOCUS_LOCAL_FAST;
        }
        0
    }
    fn scePlayGoGetInstallSpeed(handle: i32, speed: *mut i32) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if speed.is_null() { return PG_BAD_POINTER; }
        *speed = PLAYGO_SPEED.load(Ordering::Relaxed);
        0
    }
    fn scePlayGoSetInstallSpeed(handle: i32, speed: i32) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if !(0..=2).contains(&speed) { return PG_BAD_SPEED; }
        PLAYGO_SPEED.store(speed, Ordering::Relaxed);
        0
    }
    fn scePlayGoGetEta(handle: i32, ids: *const u16, n: u32, eta: *mut i64) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if ids.is_null() || eta.is_null() { return PG_BAD_POINTER; }
        if n == 0 { return PG_BAD_SIZE; }
        for i in 0..n as usize {
            if !chunk_defined(*ids.add(i)) { return PG_BAD_CHUNK_ID; }
        }
        *eta = 0; // installed
        0
    }
    fn scePlayGoGetToDoList(handle: i32, todo: *mut u8, n: u32, entries: *mut u32) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if entries.is_null() || (n != 0 && todo.is_null()) { return PG_BAD_POINTER; }
        *entries = 0; // nothing left to install
        0
    }
    /// The chunks a title wants installed next: all of the package is already installed, so the
    /// list is accepted and there is nothing to reorder (GetToDoList stays empty).
    fn scePlayGoSetToDoList(handle: i32, todo: *const u8, n: u32) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if n != 0 && todo.is_null() { return PG_BAD_POINTER; }
        0
    }
    fn scePlayGoPrefetch(handle: i32, ids: *const u16, n: u32, min_locus: i32) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if ids.is_null() { return PG_BAD_POINTER; }
        if n == 0 { return PG_BAD_SIZE; }
        if !matches!(min_locus, 0 | 2 | 3) { return PG_BAD_LOCUS; }
        for i in 0..n as usize {
            if !chunk_defined(*ids.add(i)) { return PG_BAD_CHUNK_ID; }
        }
        0
    }
    /// With no list and no entries requested, reports the number of chunks.
    /// Download progress of chunks (SceProgress {u64 done, u64 total}): all installed.
    fn scePlayGoGetProgress(handle: i32, ids: *const u16, n: u32, progress: *mut u64) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if ids.is_null() || progress.is_null() { return PG_BAD_POINTER; }
        if n == 0 { return PG_BAD_SIZE; }
        for i in 0..n as usize {
            if !chunk_defined(*ids.add(i)) { return PG_BAD_CHUNK_ID; }
        }
        *progress = n as u64;
        *progress.add(1) = n as u64;
        0
    }
    /// The chunks installed: every defined one (all are local). (Star Wars Galactic Racer
    /// waits on its photosensitivity notice while this list is empty, 2026-12-15.)
    fn scePlayGoGetInstallChunkId(handle: i32, out: *mut u16, n: u32, entries: *mut u32) -> i32 {
        scePlayGoGetChunkId(handle, out, n, entries)
    }
    /// The optional chunks supported (type 0 languages, 1 scenarios): all of them.
    fn scePlayGoGetSupportedOptionalChunk(handle: i32, kind: i32, option: *mut u64) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if option.is_null() { return PG_BAD_POINTER; }
        *option = match kind {
            0 => u64::MAX,
            1 => 0x1f,
            _ => return 0x80B2_0024u32 as i32, // BAD_OPTIONAL_TYPE
        };
        0
    }
    /// The optional chunks wanted: all are, as all are installed.
    fn scePlayGoGetOptionalChunk(handle: i32, kind: i32, option: *mut u64) -> i32 {
        scePlayGoGetSupportedOptionalChunk(handle, kind, option)
    }
    fn scePlayGoGetChunkId(handle: i32, out: *mut u16, n: u32, entries: *mut u32) -> i32 {
        if handle != PLAYGO_HANDLE { return PG_BAD_HANDLE; }
        if entries.is_null() || (n != 0 && out.is_null()) { return PG_BAD_POINTER; }
        let chunks = playgo_chunks();
        if out.is_null() {
            *entries = chunks.len() as u32;
            return 0;
        }
        let k = chunks.len().min(n as usize);
        for (i, id) in chunks[..k].iter().enumerate() { *out.add(i) = *id; }
        *entries = k as u32;
        0
    }
}

fixed! {
    scePlayGoInitialize => 0,
    scePlayGoClose => 0,
    scePlayGoTerminate => 0,
    // A USB keyboard for text input: opened, and no key ever comes (none is attached).
    sceImeKeyboardOpen => 0,
    sceImeKeyboardClose => 0,
    // The keyboard opens (above) but never has input: no events, the handler is not called.
    sceImeUpdate => 0,
    sceSystemServiceLaunchWebBrowser => 0x80A1_0002u32,
    // No USB keyboard is connected, so there is no keyboard resource to name or describe: an IME
    // error (the console's exact code for this case is not known; Unity tests for non-zero and
    // then leaves the keyboard alone).
    sceImeKeyboardGetResourceId => 0x80BC_0003u32,
    sceImeKeyboardGetInfo => 0x80BC_0003u32,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAppContent", [
        sceAppContentInitialize, sceAppContentAppParamGetInt, sceAppContentGetAddcontInfoList, sceAppContentTemporaryDataMount2,
        sceAppContentDownloadDataGetAvailableSpaceKb, sceAppContentTemporaryDataFormat,
        sceAppContentTemporaryDataGetAvailableSpaceKb, sceAppContentDownloadDataFormat,
    ]);
    reg!(r, "libSceUserService", [
        sceUserServiceInitialize, sceUserServiceInitialize2, sceUserServiceTerminate, sceUserServiceGetInitialUser,
        sceUserServiceGetLoginUserIdList, sceUserServiceGetUserName, sceUserServiceGetEvent, sceUserServiceGetGamePresets,
        sceUserServiceGetAccessibilityVibration, sceUserServiceGetAccessibilityTriggerEffect, sceUserServiceGetAgeLevel,
        sceUserServiceGetAccessibilityZoomEnabled, sceUserServiceGetAccessibilityZoomFollowFocus,
        sceUserServiceGetAccessibilityChatTranscription, sceUserServiceGetAccessibilityPressAndHoldDelay,
    ]);
    reg!(r, "libSceSystemService", [
        sceSystemServiceGetStatus, sceSystemServiceReceiveEvent, sceSystemServiceParamGetInt,
        sceSystemServiceParamGetString, sceSystemServiceHideSplashScreen, sceSystemServiceDisableNoticeScreenSkipFlagAutoSet, sceSystemServiceGetDisplaySafeAreaInfo, sceSystemServiceLaunchWebBrowser,
        sceSystemServiceGetNoticeScreenSkipFlag, sceSystemServiceGetHdrToneMapLuminance,
    ]);
    reg!(r, "libScePlayGo", [
        scePlayGoInitialize, scePlayGoOpen, scePlayGoGetLocus, scePlayGoGetChunkId, scePlayGoSetInstallSpeed,
        scePlayGoGetInstallSpeed, scePlayGoGetEta, scePlayGoGetToDoList, scePlayGoSetToDoList, scePlayGoPrefetch, scePlayGoClose, scePlayGoTerminate,
        scePlayGoGetInstallChunkId, scePlayGoGetSupportedOptionalChunk, scePlayGoGetOptionalChunk, scePlayGoGetProgress,
    ]);
    reg!(r, "libSceIme", [sceImeKeyboardOpen, sceImeKeyboardClose, sceImeUpdate, sceImeKeyboardGetResourceId, sceImeKeyboardGetInfo]);
    let _ = cstr; // shared helper import
}

/// The performance or quality preset the title is told of: 0 not set (the default), 1
/// performance, 2 quality; `DS_GAME_PRIORITY=performance|quality`. Titles take it for the start
/// value of their own graphics option, so a choice already in their save may win over it.
fn game_priority() -> u32 {
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| {
        let p = game_priority_for(std::env::var("DS_GAME_PRIORITY").ok().as_deref());
        if p != 0 {
            crate::info!("app: the title is told the player prefers {} (DS_GAME_PRIORITY)", if p == 1 { "performance" } else { "quality" });
        }
        p
    })
}

/// `game_priority` for a value of `DS_GAME_PRIORITY`.
fn game_priority_for(v: Option<&str>) -> u32 {
    match v.map(str::trim) {
        Some("performance") => 1,
        Some("quality") => 2,
        None | Some("" | "none") => 0,
        Some(v) => {
            crate::warn!("DS_GAME_PRIORITY={v}: not none, performance or quality; none is reported");
            0
        }
    }
}

/// Fills the title's game presets block behind its size word: all not set but the priority at
/// +0xC (where the block is long enough to hold it).
fn write_game_presets(block: &mut [u8], priority: u32) {
    block[8..].fill(0);
    if let Some(field) = block.get_mut(0xC..0x10) {
        field.copy_from_slice(&priority.to_le_bytes());
    }
}

/// A user-service int setting written to `out` (null: the invalid-argument error).
unsafe fn user_int(out: *mut i32, v: i32) -> i32 {
    if out.is_null() { return 0x8096_0003u32 as i32; }
    unsafe { *out = v };
    0
}

/// The display safe area the title is told (1.0: the whole screen; the PC tab's HUD Size, or
/// `DS_SAFE_AREA=<ratio>` for tests).
fn safe_area_ratio() -> f32 {
    if let Some(v) = std::env::var("DS_SAFE_AREA").ok().and_then(|v| v.trim().parse::<f32>().ok()) {
        return v.clamp(0.5, 1.0);
    }
    crate::platform::loader_hooks::safe_area().unwrap_or(1.0)
}

/// The tone-map luminances the system reports for an output dynamic range (1 SDR, 2 HDR), as
/// [max full-screen, max peak, min] in nits: with an SDR output its 100-nit reference white for
/// both maxima and 0; with HDR the player's display values (`crate::hdr`: by default HGIG's for
/// a display not identified, 600 and 1000, and a black of 0; 1000, 1000 and 0 were reported
/// before them),
/// which the HDR output's metadata declares too
/// (`gpu::vk::present`).
pub fn tone_map_luminance(range: u32) -> [f32; 3] {
    // `DS_HDR_TONEMAP=<max full-frame>,<max>,<min>` (nits) in HDR: diagnosis of a title's HDR
    // black level and peak.
    if range == 2 {
        if let Ok(v) = std::env::var("DS_HDR_TONEMAP") {
            let n: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if let [a, b, c] = n[..] {
                return [a, b, c];
            }
        }
    }
    if range == 2 { crate::hdr::values().tone_map() } else { [100.0, 100.0, 0.0] }
}

#[cfg(test)]
mod game_preset_tests {
    #[test]
    fn only_the_priority_asked_for_is_set() {
        use super::{game_priority_for, write_game_presets};
        assert_eq!([None, Some(""), Some("none"), Some("fast")].map(game_priority_for), [0; 4]);
        assert_eq!([Some("performance"), Some(" quality ")].map(game_priority_for), [1, 2]);
        // (What the title left in the block goes; its size word stays.)
        for (size, priority) in [(0x28usize, 0u32), (0x30, 1), (0x30, 2)] {
            let mut block = vec![0xAAu8; size];
            block[..8].copy_from_slice(&(size as u64).to_le_bytes());
            write_game_presets(&mut block, priority);
            let mut want = vec![0u8; size];
            want[..8].copy_from_slice(&(size as u64).to_le_bytes());
            want[0xC] = priority as u8;
            assert_eq!(block, want);
        }
        let mut short = [7u8; 8];
        write_game_presets(&mut short, 1);
        assert_eq!(short, [7; 8]);
    }
}

#[cfg(test)]
mod tone_map_tests {
    #[test]
    fn sdr_reports_reference_white() {
        assert_eq!(super::tone_map_luminance(1), [100.0, 100.0, 0.0]);
        assert_eq!(super::tone_map_luminance(2), [600.0, 1000.0, 0.0]);
    }
}

/// The host directory of the title's own scratch area `/temp0` or `/download0`.
fn area_dir(area: &str) -> Option<std::path::PathBuf> {
    let r = crate::hle::kernel::fs::resolve(area)?;
    r.candidates.into_iter().next().filter(|_| r.writable)
}

/// Empties a scratch area (`empty_area`).
fn format_area(area: &str) -> i32 {
    let done = area_dir(area).is_some_and(|d| empty_area(&d, &area[1..]).is_ok());
    crate::info!("app: the title formats {area}: {}", if done { "emptied" } else { "failed" });
    if done { 0 } else { 0x80D9_0004u32 as i32 }
}

/// Deletes what is in `dir`, which must be the directory `name` itself (never a directory a
/// changed mount might lead to). Links are removed, not followed.
fn empty_area(dir: &std::path::Path, name: &str) -> std::io::Result<()> {
    let link = std::fs::symlink_metadata(dir)?.file_type().is_symlink();
    if link || dir.file_name().is_none_or(|n| n != name) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        if e.file_type()?.is_dir() { std::fs::remove_dir_all(e.path())? } else { std::fs::remove_file(e.path())? }
    }
    Ok(())
}

#[cfg(test)]
mod area_tests {
    #[test]
    fn formatting_empties_the_area_only() {
        let top = std::env::temp_dir().join(format!("prism5-area-{}", std::process::id()));
        let (area, other) = (top.join("temp0"), top.join("saves"));
        std::fs::create_dir_all(area.join("a/b")).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        for f in [area.join("x"), area.join("a/b/y"), other.join("keep")] {
            std::fs::write(f, b"1").unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(&other, area.join("link")).unwrap();
        super::empty_area(&area, "temp0").unwrap();
        assert!(area.is_dir() && std::fs::read_dir(&area).unwrap().next().is_none());
        assert!(super::empty_area(&other, "temp0").is_err() && other.join("keep").exists());
        std::fs::remove_dir_all(&top).unwrap();
    }
}

/// Free space of the volume holding `path`, KiB (None where it cannot be read).
fn free_kib(path: &std::path::Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
            return None;
        }
        // (At most 2 TiB: a title may keep the number in 32 signed bits.)
        Some((st.f_bavail as u64 * st.f_frsize as u64 / 1024).min(i32::MAX as u64))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

#[cfg(test)]
mod param_retry_tests {
    use super::*;

    fn sfo_bytes() -> Vec<u8> {
        let mut b = vec![0; 55];
        b[0..4].copy_from_slice(&0x4653_5000u32.to_le_bytes());
        b[8..12].copy_from_slice(&36u32.to_le_bytes());
        b[12..16].copy_from_slice(&45u32.to_le_bytes());
        b[16..20].copy_from_slice(&1u32.to_le_bytes());
        b[22..24].copy_from_slice(&0x0204u16.to_le_bytes());
        b[24..28].copy_from_slice(&10u32.to_le_bytes());
        b[28..32].copy_from_slice(&10u32.to_le_bytes());
        b[36..45].copy_from_slice(b"TITLE_ID\0");
        b[45..55].copy_from_slice(b"TEST00001\0");
        b
    }

    #[test]
    fn sfo_missing_before_mount_is_retried_then_cached() {
        let cache = OnceLock::new();
        assert!(param_sfo_with(&cache, || None).is_empty());
        assert!(cache.get().is_none(), "missing SFO must not initialize its cache");
        let loaded = param_sfo_with(&cache, || Some(sfo_bytes()));
        assert!(matches!(loaded.get("TITLE_ID"), Some(SfoValue::Str(id)) if id == "TEST00001"));
        let cached = param_sfo_with(&cache, || panic!("cached SFO must not be read again"));
        assert!(std::ptr::eq(loaded, cached));
    }

    #[test]
    fn json_missing_before_mount_is_retried_then_cached() {
        let cache = OnceLock::new();
        assert!(param_json_with(&cache, || None).is_null());
        assert!(cache.get().is_none(), "missing JSON must not initialize its cache");
        let loaded = param_json_with(&cache, || Some(br#"{"titleId":"TEST00001"}"#.to_vec()));
        assert_eq!(loaded.get("titleId").and_then(|s| s.as_str()), Some("TEST00001"));
        let cached = param_json_with(&cache, || panic!("cached JSON must not be read again"));
        assert!(std::ptr::eq(loaded, cached));
    }
}
