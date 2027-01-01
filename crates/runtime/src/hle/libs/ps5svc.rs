//! PS5 system services on the startup path: HTTP/2, NP Web
//! API 2, game-update check, game intents, system gestures, Share, NP state and
//! the Universal Data System (telemetry).
//!
//! This runtime behaves as an offline console: contexts are created so the
//! title's initialization proceeds, but no request ever reaches a network.
//! Each such answer is logged once as a fixed result.

use crate::hle::{Registry, stub_log};
use crate::{reg, sysv};
use std::sync::atomic::{AtomicI32, Ordering};

static NEXT: AtomicI32 = AtomicI32::new(1);
const WEBAPI2_ERROR_INVALID_ARGUMENT: i32 = 0x8055_3402u32 as i32;
/// NpWebApi2 "not signed in" (error codes per public sources, docs/PROVENANCE.md).
const WEBAPI2_ERROR_NOT_SIGNED_IN: i32 = 0x8055_3407u32 as i32;

const UDS_ERROR_INVALID_ARGUMENT: i32 = 0x8055_3102u32 as i32;
const GAME_UPDATE_ERROR_INVALID_ARG: i32 = 0x8041_2803u32 as i32;
const GAME_UPDATE_ERROR_INVALID_SIZE: i32 = 0x8041_2804u32 as i32;
const HTTP2_ERROR_BEFORE_SEND: i32 = 0x817B_1065u32 as i32;
const HTTP2_ERROR_TIMEOUT: i32 = 0x817B_1068u32 as i32;
const HTTP2_ERROR_NULL_POINTER: i32 = 0x817B_1225u32 as i32;
const NP_ERROR_SIGNED_OUT: i32 = 0x8055_0006u32 as i32;
const SIGNIN_INITIALIZED: i32 = 1;
const SIGNIN_RUNNING: i32 = 2;
const SIGNIN_FINISHED: i32 = 3;
/// (status, polled while running)
static SIGNIN: parking_lot::Mutex<(i32, bool)> = parking_lot::Mutex::new((0, false));

/// Opaque UDS handles: 64-byte host blocks.
fn uds_alloc() -> u64 {
    let p = Box::into_raw(Box::new([0u64; 8])) as u64;
    UDS_LIVE.lock().insert(p);
    p
}
fn uds_free(p: u64) {
    if p != 0 && UDS_LIVE.lock().remove(&p) {
        drop(unsafe { Box::from_raw(::platform::guestspace::host(p as u64) as *mut [u64; 8]) });
    }
    if p != 0 {
        let mut g = UDS_DATA.lock();
        g.0.remove(&p);
        g.1.remove(&p);
    }
}
/// What the port keeps of the events (`achievements`): event handle -> (name, its property
/// object), property object -> its top-level values.
type UdsData = (std::collections::BTreeMap<u64, (String, u64)>, std::collections::BTreeMap<u64, Vec<(String, crate::achievements::Value)>>);
static UDS_DATA: parking_lot::Mutex<UdsData> = parking_lot::Mutex::new((std::collections::BTreeMap::new(), std::collections::BTreeMap::new()));
fn uds_set(obj: u64, key: *const u8, v: crate::achievements::Value) -> i32 {
    if obj != 0 && !key.is_null() {
        let k = cstr_or(key);
        let mut g = UDS_DATA.lock();
        let props = g.1.entry(obj).or_default();
        props.retain(|(x, _)| *x != k);
        props.push((k, v));
    }
    uds_check(obj)
}
fn uds_check(p: u64) -> i32 {
    if p == 0 { UDS_ERROR_INVALID_ARGUMENT } else { 0 }
}
/// A nested object or array set into `parent`: the one given, or a new one when NULL, is
/// returned through `out` for the title to fill.
fn uds_child(parent: u64, v: u64, out: *mut u64) -> i32 {
    if !out.is_null() {
        unsafe { *out = if v != 0 { v } else { uds_alloc() } };
    }
    uds_check(parent)
}
/// Bytes of `sceNpUniversalDataSystemGetStorageStat`'s statistics: seven 64-bit counts.
const UDS_STORAGE_STAT: usize = 7 * 8;
/// Handles allocated here (only these are freed; titles may pass their own).
static UDS_LIVE: parking_lot::Mutex<std::collections::BTreeSet<u64>> = parking_lot::Mutex::new(std::collections::BTreeSet::new());

fn cstr_or(p: *const u8) -> String {
    if p.is_null() { String::new() } else { unsafe { crate::hle::cstr(p) }.to_string() }
}
/// One entry of the add-on entitlement list (`sceNpEntitlementAccessGetAddcontEntitlementInfoList`):
/// 28 bytes, the entitlement label a NUL-terminated string at its start. (From the title's own
/// caller, 2026-11-24: it asks for the count with no list, allocates count x 28 bytes, asks for the
/// list and compares each entry's label with its own, `DEMONSSOULSGIFT1` and `...2`, the
/// pre-order gifts; it reads nothing else of an entry.)
const ADDCONT_ENTRY: usize = 28;
/// An add-on the player does not have (`sceNpEntitlementAccessGetAddcontEntitlementInfo`). The
/// value is not confirmed (the library's other errors are 0x817D00xx); titles seen only test
/// for non-zero.
const NP_ENTITLEMENT_ACCESS_ERROR_NO_ENTITLEMENT: i32 = 0x817D_0007u32 as i32;

/// `sceNpEntitlementAccessGetSkuFlag`'s answer for a game that is no trial.
const SKU_FLAG_FULL: u32 = 3;

/// The end of the store's list of entitlements, offline, with none in it: the request's result,
/// the entries given, and the offsets of the next and the previous page, negative where there is
/// none. (From Marvel's Wolverine's caller, 2026-12-16: it asks for the next page until that
/// offset is negative.)
fn unified_list_end() -> [i32; 4] {
    [0, 0, -1, -1]
}

/// The add-on scan reads at most this many files' first `ADDON_READ_BYTES` (`labels_in`).
const ADDON_READS: usize = 32;
const ADDON_READ_BYTES: u64 = 1 << 20;

/// Where the player's add-on packages are looked for: a folder named "Add-ons" in the settings
/// folder (%APPDATA%\PriSm5, under AppData\Roaming), in the data folder (%LOCALAPPDATA%\
/// PriSm5, under AppData\Local) and beside the program. (A player put the packages under Local
/// as well as Roaming on 2026-11-24, unsure which the notes meant; a checkout's or a portable
/// install's one folder holds the first two.)
/// `DS_ADDONS_DIR` names one more folder for a run (add-ons kept on another drive).
fn addon_dirs() -> Vec<std::path::PathBuf> {
    let p = crate::paths();
    let mut v: Vec<std::path::PathBuf> = std::env::var_os("DS_ADDONS_DIR").map(Into::into).into_iter().collect();
    for d in [p.user.join("Add-ons"), p.cache.join("Add-ons"), p.exe_dir.join("Add-ons")] {
        if !v.contains(&d) {
            v.push(d);
        }
    }
    v
}

/// One folder's add-on scan (`scan_addons`).
#[derive(Default)]
struct AddonScan {
    /// Each label found, with where (a name, or inside a file).
    labels: Vec<(String, String)>,
    /// Each label's content: its folder (`content_root`) or its package file.
    places: Vec<(String, std::path::PathBuf)>,
    /// Files and folders seen.
    entries: usize,
    /// The first files that gave no label.
    others: Vec<String>,
}

/// The player's own add-on packages: the entitlement labels of the .pkg files, or of the folders
/// unpacked from them, under the folders `addon_dirs` names, at most three levels down: from the
/// content ID in a file's or folder's name (`addon_label`), else inside a file's first bytes
/// (`labels_in`: a package's header, an unpacked folder's param.json), whatever the names. Scanned
/// once, with one log line saying what was found where, or what each folder held. Without them
/// the title hears of no add-ons, as on a console that has none installed.
fn addon_labels() -> &'static Vec<String> {
    &installed_addons().0
}

/// The labels found, and each one's content for `sceAppContentAddcontMount`.
type Installed = (Vec<String>, std::collections::BTreeMap<String, std::path::PathBuf>);

fn installed_addons() -> &'static Installed {
    static L: std::sync::OnceLock<Installed> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let mut budget = ADDON_READS;
        let mut found: Vec<String> = Vec::new();
        let mut content = std::collections::BTreeMap::new();
        let mut places = Vec::new();
        for dir in addon_dirs() {
            if !dir.is_dir() {
                places.push(format!("{} (no such folder)", dir.display()));
                continue;
            }
            let mut s = AddonScan::default();
            scan_addons(&dir, &dir, 3, &mut s, &mut budget);
            places.push(if s.labels.is_empty() {
                let more = if s.others.len() < s.entries { ", ..." } else { "" };
                let some = if s.others.is_empty() { String::new() } else { format!(": {}{more}", s.others.join(", ")) };
                format!("{} ({} files and folders, no add-on among them{some})", dir.display(), s.entries)
            } else {
                format!("{} ({})", dir.display(), s.labels.iter().map(|(l, w)| format!("{l} from {w}")).collect::<Vec<_>>().join(", "))
            });
            found.extend(s.labels.into_iter().map(|(l, _)| l));
            for (l, at) in s.places {
                content.entry(l).or_insert(at);
            }
        }
        found.sort();
        found.dedup();
        crate::info!(
            "add-ons: {} (packages of {}x); looked in {}",
            if found.is_empty() { "none found".to_string() } else { format!("owned: {}", found.join(", ")) },
            title_family(),
            places.join("; ")
        );
        (found, content)
    })
}

/// Where an add-on's content starts, for the folder `dir` named after it: `dir`, or the folder
/// inside it when an unpacking program put everything in one (at most two deep).
fn content_root(dir: &std::path::Path) -> std::path::PathBuf {
    let mut at = dir.to_path_buf();
    for _ in 0..2 {
        let Ok(rd) = std::fs::read_dir(&at) else { break };
        let inside: Vec<std::path::PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| !hidden(p)).collect();
        match inside.as_slice() {
            [one] if !one.ends_with("sce_sys") && crate::platform::files::import_file_type(one).is_some_and(|t| t.is_dir()) => at = one.clone(),
            _ => break,
        }
    }
    at
}

/// A host system's own file (`.DS_Store`, `._name`), no part of an add-on.
fn hidden(p: &std::path::Path) -> bool {
    p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'))
}

/// `SceAppContentAddcontMount`'s limit on add-ons mounted at once, and the library's errors (per
/// public sources).
const ADDCONT_MOUNTS: usize = 64;
const APP_CONTENT_ERROR_PARAMETER: i32 = 0x80D9_0002u32 as i32;
const APP_CONTENT_ERROR_NOT_MOUNTED: i32 = 0x80D9_0004u32 as i32;
const APP_CONTENT_ERROR_NOT_FOUND: i32 = 0x80D9_0005u32 as i32;
const APP_CONTENT_ERROR_MOUNT_FULL: i32 = 0x80D9_0006u32 as i32;

/// The label mounted at each /addcontN.
static ADDCONT: parking_lot::Mutex<[Option<String>; ADDCONT_MOUNTS]> = parking_lot::Mutex::new([const { None }; ADDCONT_MOUNTS]);

/// Mounts the add-on `label`, whose content is at `at`, read-only at the first free /addcontN; one
/// already mounted keeps its place.
fn mount_addon(label: &str, at: &std::path::Path) -> Result<String, i32> {
    let mut m = ADDCONT.lock();
    if let Some(i) = m.iter().position(|x| x.as_deref() == Some(label)) {
        return Ok(format!("/addcont{i}"));
    }
    let Some(i) = m.iter().position(Option::is_none) else { return Err(APP_CONTENT_ERROR_MOUNT_FULL) };
    let src = dsconfig::zar::Source::open(at).map_err(|e| {
        crate::warn!("add-on {label}: {} cannot be opened: {e}", at.display());
        APP_CONTENT_ERROR_NOT_FOUND
    })?;
    let mp = format!("/addcont{i}");
    crate::hle::kernel::fs::mount_game(&mp, &src);
    m[i] = Some(label.to_string());
    Ok(mp)
}

fn unmount_addon(mp: &str) -> i32 {
    let mut m = ADDCONT.lock();
    let slot = mp.strip_prefix("/addcont").and_then(|n| n.parse::<usize>().ok()).and_then(|i| m.get_mut(i));
    match slot.and_then(Option::take) {
        Some(_) => {
            crate::hle::kernel::fs::unmount(mp);
            0
        }
        None => APP_CONTENT_ERROR_NOT_MOUNTED,
    }
}

/// What the player says they own beyond the add-on packages found (`dsconfig::owned`);
/// `DS_OWNED_ADDONS` ("all" or labels) replaces it for a run. There is no store to ask, so
/// nothing more is assumed.
fn declared_addons() -> &'static dsconfig::owned::Owned {
    static D: std::sync::OnceLock<dsconfig::owned::Owned> = std::sync::OnceLock::new();
    D.get_or_init(|| match std::env::var("DS_OWNED_ADDONS") {
        Ok(v) => dsconfig::owned::Owned::parse(&v),
        Err(_) => dsconfig::owned::Owned::load(&crate::paths(), &super::savedata::title_id()),
    })
}

/// The labels an add-on list holds: the packages found, then what the player named as owned
/// (`owned.txt`; its `all` names nothing, so it answers only questions about one label).
fn owned_list(installed: &[String], declared: &dsconfig::owned::Owned) -> Vec<String> {
    let mut l = installed.to_vec();
    for a in &declared.addons {
        if a.len() == 16 && !l.contains(a) {
            l.push(a.clone());
        }
    }
    l
}

fn scan_addons(top: &std::path::Path, dir: &std::path::Path, depth: u32, s: &mut AddonScan, budget: &mut usize) {
    if !crate::platform::files::import_file_type(dir).is_some_and(|t| t.is_dir()) { return; }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<std::fs::DirEntry> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        s.entries += 1;
        let path = e.path();
        let rel = path.strip_prefix(top).unwrap_or(&path).display().to_string();
        // (Not into junctions or links: `file_type` does not follow them.)
        let kind = crate::platform::files::import_file_type(&path);
        if !kind.is_some_and(|t| t.is_file() || t.is_dir()) || hidden(&path) { continue; }
        let is_dir = kind.is_some_and(|t| t.is_dir());
        if let Some(l) = addon_label(&e.file_name().to_string_lossy()) {
            s.places.push((l.clone(), if is_dir { content_root(&path) } else { path.clone() }));
            s.labels.push((l, format!("the name {rel}")));
            // (What the folder holds is that add-on's own.)
            continue;
        }
        // An unpacked add-on in a folder of any name: its param.json names it, whatever the number
        // of add-ons (`budget` is for files that may be anything).
        let param = path.join("sce_sys/param.json");
        if is_dir && param.is_file() {
            for l in labels_in(&param) {
                s.places.push((l.clone(), path.clone()));
                s.labels.push((l, format!("inside {rel}/sce_sys/param.json")));
            }
            continue;
        }
        if kind.is_some_and(|t| t.is_file()) {
            let inside = if *budget > 0 {
                *budget -= 1;
                labels_in(&path)
            } else {
                Vec::new()
            };
            if inside.is_empty() && s.others.len() < 8 {
                s.others.push(rel.clone());
            }
            s.places.extend(inside.iter().map(|l| (l.clone(), path.clone())));
            s.labels.extend(inside.into_iter().map(|l| (l, format!("inside {rel}"))));
        }
        if depth > 0 && is_dir {
            scan_addons(top, &path, depth - 1, s, budget);
        }
    }
}

/// The add-on labels in a file's first `ADDON_READ_BYTES`.
fn labels_in(path: &std::path::Path) -> Vec<String> {
    use std::io::Read;
    let mut b = Vec::new();
    let Ok(f) = std::fs::File::open(path) else { return Vec::new() };
    if f.take(ADDON_READ_BYTES).read_to_end(&mut b).is_err() {
        return Vec::new();
    }
    labels_in_bytes(&b)
}

/// Each content ID of the game's in `b` (`addon_label`), as a package's header or an unpacked
/// folder's param.json holds it.
fn labels_in_bytes(b: &[u8]) -> Vec<String> {
    let family = title_family();
    let pat = family.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(k) = b[i..].windows(pat.len()).position(|w| w == pat) {
        let at = i + k;
        // (The family + digit + "_00-" + the 16-character label.)
        let end = (at + pat.len() + 1 + 4 + 16).min(b.len());
        if let Some(l) = std::str::from_utf8(&b[at..end]).ok().and_then(addon_label)
            && !out.contains(&l)
        {
            out.push(l);
        }
        i = at + 1;
    }
    out
}

/// The running title's ID but for its last digit, which tells one region's edition from another's
/// (PPSA02632 and PPSA02633): an add-on of any of them is the game's.
fn title_family() -> String {
    super::savedata::title_id().chars().take(8).collect()
}

/// The entitlement label in a package's content ID as a file or folder name has it: the 16
/// capital letters and digits after `<title_family><digit>_00-` (for PPSA01341: `EP9000-PPSA01341_00-DEMONSSOULSGIFT1.pkg`
/// gives `DEMONSSOULSGIFT1`); or a name that is the label alone (`DEMONSSOULSGIFT1.pkg`, a
/// package renamed).
fn addon_label(name: &str) -> Option<String> {
    let label_at = |s: &str| -> Option<String> {
        let label: String = s.chars().take(16).collect();
        (label.len() == 16 && label.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())).then_some(label)
    };
    let family = title_family();
    if let Some(i) = name.find(&family) {
        let rest = &name[i + family.len()..];
        return label_at(rest.strip_prefix(|c: char| c.is_ascii_digit())?.strip_prefix("_00-")?);
    }
    let stem = name.split('.').next()?;
    (stem.len() == 16).then(|| label_at(stem)).flatten()
}

fn next_id() -> i32 {
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What the text-to-speech library returns while it is not available (its error facility; the
/// exact code is unconfirmed, any error makes a title leave speech out).
const TTS_ERROR_NOT_AVAILABLE: i32 = 0x80AE_0001_u32 as i32;

sysv! {
    fn sceHttp2Init(net_id: i32, ssl_id: i32, pool_size: u64, max_requests: i32) -> i32 {
        let id = next_id();
        crate::info!("sceHttp2Init(pool {pool_size:#x}, max {max_requests}) -> context {id} (offline: no request will reach a network)");
        id
    }
    fn sceHttp2Term(ctx: i32) -> i32 { 0 }
    fn sceNpWebApi2Initialize(http_ctx: i32, pool_size: u64) -> i32 {
        let id = next_id();
        crate::info!("sceNpWebApi2Initialize(http {http_ctx}, pool {pool_size:#x}) -> context {id} (offline)");
        id
    }
    fn sceNpWebApi2Terminate(ctx: i32) -> i32 { 0 }
    /// (library context, user id) -> user context. Contexts exist offline;
    /// requests made through them fail.
    fn sceNpWebApi2CreateUserContext(lib_ctx: i32, user: i32) -> i32 {
        let id = next_id();
        crate::info!("sceNpWebApi2CreateUserContext(lib {lib_ctx}, user {user}) -> {id} (offline: requests will fail)");
        id
    }
    fn sceNpWebApi2DeleteUserContext(user_ctx: i32) -> i32 { 0 }
    /// (user context, api group, path, method, content parameter, *request id)
    fn sceNpWebApi2CreateRequest(user_ctx: i32, group: *const u8, path: *const u8, method: *const u8, content: u64, out: *mut i64) -> i32 {
        if out.is_null() { return WEBAPI2_ERROR_INVALID_ARGUMENT; }
        *out = next_id() as i64;
        crate::debug!("sceNpWebApi2CreateRequest {} {} {}", cstr_or(method), cstr_or(group), cstr_or(path));
        0
    }
    fn sceNpWebApi2AddHttpRequestHeader(req: i64, name: *const u8, value: *const u8) -> i32 { 0 }
    /// Offline console: the user is not signed in to PSN.
    fn sceNpWebApi2SendRequest(req: i64, data: u64, size: u64, info: u64) -> i32 {
        stub_log("sceNpWebApi2SendRequest (offline: not signed in)", WEBAPI2_ERROR_NOT_SIGNED_IN as i64);
        WEBAPI2_ERROR_NOT_SIGNED_IN
    }
    fn sceNpWebApi2ReadData(req: i64, data: u64, size: u64) -> i32 { WEBAPI2_ERROR_NOT_SIGNED_IN }
    fn sceNpWebApi2DeleteRequest(req: i64) -> i32 { 0 }
    // Push events: handles, filters and callbacks exist; no event is delivered.
    fn sceNpWebApi2PushEventCreateHandle(lib_ctx: i32) -> i32 { next_id() }
    fn sceNpWebApi2PushEventDeleteHandle(lib_ctx: i32, handle: i32) -> i32 { 0 }
    fn sceNpWebApi2PushEventCreateFilter(lib_ctx: i32, handle: i32, service: u64, label: u32, params: u64, count: u64) -> i32 { next_id() }
    fn sceNpWebApi2PushEventRegisterCallback(user_ctx: i32, filter: i32, cb: u64, arg: u64) -> i32 {
        stub_log("sceNpWebApi2PushEventRegisterCallback (offline: no push events)", 1);
        next_id()
    }
    fn sceNpWebApi2PushEventDeletePushContext(user_ctx: i32, push_ctx: u64) -> i32 { 0 }

    fn sceGameUpdateInitialize(param: u64) -> i32 {
        stub_log("sceGameUpdateInitialize (offline: update checks report no update)", 0);
        0
    }
    fn sceNpGameIntentInitialize(param: u64) -> i32 {
        stub_log("sceNpGameIntentInitialize (no game intents are delivered)", 0);
        0
    }

    // ---- System gestures (DualSense touch pad): no touch input is mapped yet,
    // so recognizers never report events.
    fn sceSystemGestureInitializePrimitiveTouchRecognizer(param: u64) -> i32 { 0 }
    fn sceSystemGestureFinalizePrimitiveTouchRecognizer() -> i32 { 0 }
    fn sceSystemGestureOpen(input_type: i32, param: u64) -> i32 {
        stub_log("sceSystemGestureOpen (touch pad input not mapped: no gesture events)", 1);
        1
    }
    fn sceSystemGestureClose(h: i32) -> i32 { 0 }
    fn sceSystemGestureCreateTouchRecognizer(h: i32, rec: *mut u8, kind: u32, rect: u64, param: u64) -> i32 {
        if !rec.is_null() { *(::platform::guestspace::host(rec as u64) as *mut u32) = kind; }
        0
    }
    fn sceSystemGestureRemoveTouchRecognizer(h: i32, rec: u64) -> i32 { 0 }
    fn sceSystemGestureUpdatePrimitiveTouchRecognizer(data: u64) -> i32 { 0 }
    fn sceSystemGestureUpdateTouchRecognizer(h: i32, rec: u64) -> i32 { 0 }
    fn sceSystemGestureGetTouchEventsCount(h: i32, rec: u64) -> i32 { 0 }
    fn sceSystemGestureGetTouchEventByIndex(h: i32, rec: u64, index: u32, ev: u64) -> i32 { 0x8080_0001u32 as i32 }
    /// (RE Requiem, every frame.) A recognizer's events: none (no touch pad input here).
    fn sceSystemGestureGetTouchEvents(h: i32, rec: u64, events: u64, capacity: u32, count: *mut u32) -> i32 {
        if !count.is_null() { *count = 0; }
        0
    }
    /// The raw touch points since the last update: none.
    fn sceSystemGestureGetPrimitiveTouchEvents(data: u64, events: u64, capacity: u32, count: *mut u32) -> i32 {
        if !count.is_null() { *count = 0; }
        0
    }
    /// (RE Requiem.) The Razor CPU profiler's sync point: no profiler here.
    fn sceRazorCpuSync() -> i32 { 0 }
    // (Marks for Sony's profiler, which is never attached. Jak and Daxter: The Lost Frontier makes
    // them without a pause from a thread that only waits.)
    fn sceRazorCpuNamedSync(name: u64) -> i32 { 0 }
    fn sceRazorCpuPushMarkerStatic(name: u64, color: u32, flags: u32) -> i32 { 0 }
    fn sceRazorCpuPopMarker() -> i32 { 0 }
    fn sceRazorCpuPlotValue(name: u64, value: u64) -> i32 { 0 }

    // ---- Share (screenshots/video sharing): accepted, nothing is captured.
    fn sceShareInitialize() -> i32 { stub_log("sceShareInitialize (sharing features inactive)", 0); 0 }
    fn sceShareSetContentParam(param: u64) -> i32 { 0 }
    /// libSceShare Sygnk9dr5WQ (unnamed), as Astro Bot calls it: (callback, user data, ...) after
    /// sceShareInitialize. Recorded as registered; the share events it would report never come.
    fn ds_share_register_callback(callback: u64, user: u64) -> i32 {
        stub_log("libSceShare Sygnk9dr5WQ (a callback registration; sharing inactive, never called)", 0);
        0
    }
    /// libSceContentExport 0GnN4QCgIfs (unnamed), as Astro Bot calls it: one parameter block
    /// holding the title's allocate and free functions, and a nonzero result is fatal to it: the
    /// library's init. Succeeds; no export is ever started on this console.
    fn ds_content_export_init(param: u64) -> i32 {
        stub_log("libSceContentExport 0GnN4QCgIfs (init: content export inactive)", 0);
        0
    }

    // ---- NP (PSN): offline console.
    fn sceNpRegisterStateCallbackA(cb: u64, arg: u64) -> i32 { stub_log("sceNpRegisterStateCallbackA (offline: state stays signed out)", 1); 1 }
    fn sceNpUnregisterStateCallbackA(id: i32) -> i32 { 0 }
    fn sceNpSessionSignalingInitialize(param: u64) -> i32 { stub_log("sceNpSessionSignalingInitialize (offline)", 0); 0 }
    /// A request id for preparing signaling on a context: given, but with no peers the request
    /// never completes (no callback follows).
    fn sceNpSessionSignalingRequestPrepare(ctx: u32, req: *mut u32) -> i32 {
        if !req.is_null() { *req = next_id() as u32; }
        0
    }
    /// libSceUserServicePlatformPrivacyWs1 export D-CzAxQL0XI (unnamed): reported OK.
    fn ds_user_service_platform_privacy(a: u64, b: u64, c: u64) -> i32 {
        stub_log("libSceUserServicePlatformPrivacyWs1 D-CzAxQL0XI (unnamed; returns 0)", 0);
        0
    }

    // ---- NP entitlement access (add-on content): the player's own add-on packages under
    // "Add-ons" are reported as owned (`addon_labels`), none without them. Error code and the
    // initialization's structure size per public sources; the list's entries per the title's
    // own use (`ADDCONT_ENTRY`).
    fn sceNpEntitlementAccessInitialize(init: *const u8, boot: *mut u8) -> i32 {
        if init.is_null() || boot.is_null() { return 0x817D_0002u32 as i32; }
        std::ptr::write_bytes(boot, 0, 32);
        stub_log("sceNpEntitlementAccessInitialize (add-ons: the player's own packages under Add-ons)", 0);
        0
    }
    fn sceNpEntitlementAccessGetAddcontEntitlementInfoList(label: u32, list: *mut u8, num: u32, hit: *mut u32) -> i32 {
        if hit.is_null() || (list.is_null() && num != 0) { return 0x817D_0002u32 as i32; }
        let installed = addon_labels();
        let owned = owned_list(installed, declared_addons());
        // (A count with no list; else the entries that fit.)
        let n = if list.is_null() { owned.len() } else { owned.len().min(num as usize) };
        if !list.is_null() {
            for (i, l) in owned.iter().take(n).enumerate() {
                let e = list.add(i * ADDCONT_ENTRY);
                std::ptr::write_bytes(e, 0, ADDCONT_ENTRY);
                std::ptr::copy_nonoverlapping(l.as_ptr(), e, l.len().min(16));
                *(e.add(0x18) as *mut u32) = if installed.contains(l) { 4 } else { 0 };
            }
        }
        *hit = n as u32;
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 64 {
            let what = if owned.is_empty() { "none (the add-ons line says where they were looked for)".to_string() } else { owned.join(", ") };
            crate::info!("sceNpEntitlementAccessGetAddcontEntitlementInfoList ({}, service label {label}, {num} asked): {n} add-on(s) reported as owned: {what}", if list.is_null() { "the count" } else { "the list" });
        }
        0
    }

    /// One entitlement by its label: the entry of the list above (28 bytes, the label first, the
    /// download status at 0x18). An add-on package the player has is installed (4); one they
    /// say they own (`declared_addons`) is owned without extra data (0, a license alone); any
    /// other is an error. Ghost of Yotei asks this for its base entitlement too
    /// (GHOSTYOTEIDUPLEX, not its content id's label) and does not start without a zero return
    /// and status 0 or 4 ("missing base entitlement").
    fn sceNpEntitlementAccessGetAddcontEntitlementInfo(label: u32, entitlement: *const u8, info: *mut u8) -> i32 {
        if entitlement.is_null() || info.is_null() { return 0x817D_0002u32 as i32; }
        let want = crate::hle::cstr(entitlement).to_string();
        let installed = addon_labels().iter().any(|l| *l == want);
        let owned = installed || declared_addons().has_addon(&want);
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
            let what = if installed { "installed" } else if owned { "owned, as the player says" } else { "not owned: no package for it (if you own it, say so on the setup app's Game page)" };
            crate::info!("sceNpEntitlementAccessGetAddcontEntitlementInfo {want}: {what}");
        }
        if !owned {
            return NP_ENTITLEMENT_ACCESS_ERROR_NO_ENTITLEMENT;
        }
        std::ptr::write_bytes(info, 0, ADDCONT_ENTRY);
        std::ptr::copy_nonoverlapping(want.as_ptr(), info, want.len().min(16));
        *(info.add(0x18) as *mut u32) = if installed { 4 } else { 0 };
        0
    }

    /// Mounts an add-on's content: (service label, entitlement label, char[16] for the mount
    /// point). Street Fighter 6 mounts each add-on its list gives as installed and loads
    /// `re_dlc_000.pak` from it (2026-12-31).
    fn sceAppContentAddcontMount(label: u32, entitlement: *const u8, mount_point: *mut u8) -> i32 {
        if entitlement.is_null() || mount_point.is_null() { return APP_CONTENT_ERROR_PARAMETER; }
        let want = crate::hle::cstr(entitlement).to_string();
        let Some(at) = installed_addons().1.get(&want) else {
            crate::info!("sceAppContentAddcontMount {want}: no content for it under Add-ons");
            return APP_CONTENT_ERROR_NOT_FOUND;
        };
        match mount_addon(&want, at) {
            Ok(mp) => {
                crate::hle::write_cstr(mount_point, 16, &mp);
                0
            }
            Err(e) => {
                crate::warn!("sceAppContentAddcontMount {want}: {e:#x}");
                e
            }
        }
    }
    fn sceAppContentAddcontUnmount(mount_point: *const u8) -> i32 {
        if mount_point.is_null() { return APP_CONTENT_ERROR_PARAMETER; }
        unmount_addon(crate::hle::cstr(mount_point))
    }

    /// Which edition this is, the values of the older content library's (`app.rs`: 1 trial,
    /// 3 full): the player's own full game.
    /// Not a game trial: the full game is installed.
    fn sceNpEntitlementAccessGetGameTrialsFlag(flag: *mut u32) -> i32 {
        if flag.is_null() { return 0x817D_0002u32 as i32; }
        *flag = 0;
        0
    }
    fn sceNpEntitlementAccessGetSkuFlag(flag: *mut u32) -> i32 {
        if flag.is_null() { return 0x817D_0002u32 as i32; }
        *flag = SKU_FLAG_FULL;
        0
    }
    /// Asks the store for everything the player owns of the title (user, service label, then
    /// what the one caller seen leaves 0); the request's number goes to `request`. Answered at
    /// the first poll.
    fn sceNpEntitlementAccessRequestUnifiedEntitlementInfoList(user: i32, label: u32, a: u32, b: u32, params: *const u8, request: *mut i64) -> i32 {
        if request.is_null() { return 0x817D_0002u32 as i32; }
        *request = next_id() as i64;
        stub_log("sceNpEntitlementAccessRequestUnifiedEntitlementInfoList (offline: the store lists nothing)", 0);
        0
    }
    /// The answer (0; 1 would be "not yet"): `unified_list_end`.
    fn sceNpEntitlementAccessPollUnifiedEntitlementInfoList(request: i64, result: *mut i32, list: *mut u8, num: u32, hit: *mut i32, next: *mut i32, previous: *mut i32) -> i32 {
        for (p, v) in [result, hit, next, previous].into_iter().zip(unified_list_end()) {
            if !p.is_null() { *p = v; }
        }
        0
    }
    fn sceNpEntitlementAccessDeleteRequest(request: i64) -> i32 { 0 }

    // ---- Universal Data System (telemetry): contexts exist, events are dropped.
    fn sceNpUniversalDataSystemInitialize(param: u64) -> i32 { stub_log("sceNpUniversalDataSystemInitialize (offline: telemetry events are discarded)", 0); 0 }
    fn sceNpUniversalDataSystemCreateContext(out: *mut i32, user: i32, a: u32, b: u64) -> i32 {
        if !out.is_null() { *out = next_id(); }
        0
    }
    fn sceNpUniversalDataSystemCreateHandle(out: *mut i32) -> i32 {
        if !out.is_null() { *out = next_id(); }
        0
    }
    fn sceNpUniversalDataSystemRegisterContext(ctx: i32, h: i32, flags: u32) -> i32 { 0 }
    fn sceNpUniversalDataSystemDestroyHandle(h: i32) -> i32 { 0 }
    // ---- UDS events: property objects/arrays and events are opaque handles
    // (host allocations); posting discards the event.
    fn sceNpUniversalDataSystemCreateEvent(name: *const u8, props: u64, out: *mut u64, props_out: *mut u64) -> i32 {
        if name.is_null() || out.is_null() { return UDS_ERROR_INVALID_ARGUMENT; }
        *out = uds_alloc();
        let p = if props != 0 { props } else { uds_alloc() };
        if !props_out.is_null() { *props_out = p; }
        UDS_DATA.lock().0.insert(*out, (cstr_or(name), p));
        0
    }
    fn sceNpUniversalDataSystemDestroyEvent(ev: u64) -> i32 { uds_free(ev); 0 }
    fn sceNpUniversalDataSystemCreateEventPropertyObject(out: *mut u64) -> i32 {
        if out.is_null() { return UDS_ERROR_INVALID_ARGUMENT; }
        *out = uds_alloc();
        0
    }
    fn sceNpUniversalDataSystemDestroyEventPropertyObject(obj: u64) -> i32 { uds_free(obj); 0 }
    fn sceNpUniversalDataSystemCreateEventPropertyArray(out: *mut u64) -> i32 {
        if out.is_null() { return UDS_ERROR_INVALID_ARGUMENT; }
        *out = uds_alloc();
        0
    }
    fn sceNpUniversalDataSystemDestroyEventPropertyArray(arr: u64) -> i32 { uds_free(arr); 0 }
    fn sceNpUniversalDataSystemEventPropertyObjectSetString(obj: u64, key: *const u8, v: *const u8) -> i32 { uds_set(obj, key, crate::achievements::Value::Str(cstr_or(v))) }
    fn sceNpUniversalDataSystemEventPropertyObjectSetInt32(obj: u64, key: *const u8, v: i32) -> i32 { uds_set(obj, key, crate::achievements::Value::Int(v as i64)) }
    fn sceNpUniversalDataSystemEventPropertyObjectSetUInt32(obj: u64, key: *const u8, v: u32) -> i32 { uds_set(obj, key, crate::achievements::Value::Int(v as i64)) }
    fn sceNpUniversalDataSystemEventPropertyObjectSetUInt64(obj: u64, key: *const u8, v: u64) -> i32 { uds_set(obj, key, crate::achievements::Value::Int(v as i64)) }
    /// (object, key, array or NULL, *array used)
    fn sceNpUniversalDataSystemEventPropertyObjectSetArray(obj: u64, key: *const u8, v: u64, out: *mut u64) -> i32 {
        if !out.is_null() { *out = if v != 0 { v } else { uds_alloc() }; }
        uds_check(obj)
    }
    fn sceNpUniversalDataSystemEventPropertyArraySetString(arr: u64, v: *const u8) -> i32 { uds_check(arr) }
    fn sceNpUniversalDataSystemEventPropertyArraySetFloat32(arr: u64, v: f32) -> i32 { uds_check(arr) }
    /// (array, object or NULL, *object used)
    fn sceNpUniversalDataSystemEventPropertyArraySetObject(arr: u64, v: u64, out: *mut u64) -> i32 {
        if !out.is_null() { *out = if v != 0 { v } else { uds_alloc() }; }
        uds_check(arr)
    }
    // The rest of the property setters Ratchet & Clank, Spider-Man 2, Wolverine, Galactic Racer,
    // SAROS, Silent Hill f and GT7 import. Offline only the top-level whole numbers and strings
    // are kept (the achievements read those); floats, booleans, array elements and nested
    // objects are accepted and dropped.
    fn sceNpUniversalDataSystemEventPropertyObjectSetFloat64(obj: u64, key: *const u8, v: f64) -> i32 { uds_check(obj) }
    /// (object, key, object or NULL, *object used), as `ObjectSetArray`.
    fn sceNpUniversalDataSystemEventPropertyObjectSetObject(obj: u64, key: *const u8, v: u64, out: *mut u64) -> i32 {
        uds_child(obj, v, out)
    }
    fn sceNpUniversalDataSystemEventPropertyArraySetBool(arr: u64, v: bool) -> i32 { uds_check(arr) }
    fn sceNpUniversalDataSystemEventPropertyArraySetInt32(arr: u64, v: i32) -> i32 { uds_check(arr) }
    fn sceNpUniversalDataSystemEventPropertyArraySetUInt32(arr: u64, v: u32) -> i32 { uds_check(arr) }
    fn sceNpUniversalDataSystemEventPropertyArraySetInt64(arr: u64, v: i64) -> i32 { uds_check(arr) }
    fn sceNpUniversalDataSystemEventPropertyArraySetUInt64(arr: u64, v: u64) -> i32 { uds_check(arr) }
    fn sceNpUniversalDataSystemEventPropertyArraySetFloat64(arr: u64, v: f64) -> i32 { uds_check(arr) }
    /// (array, array or NULL, *array used), as `ArraySetObject`.
    fn sceNpUniversalDataSystemEventPropertyArraySetArray(arr: u64, v: u64, out: *mut u64) -> i32 {
        uds_child(arr, v, out)
    }
    /// (context, 56-byte statistics: events in, out, lost, the most memory in use, events now,
    /// memory in use and free): all zero, as no event is ever stored (Ratchet & Clank,
    /// Spider-Man 2, Wolverine).
    fn sceNpUniversalDataSystemGetStorageStat(ctx: i32, stat: *mut u64) -> i32 {
        if stat.is_null() { return UDS_ERROR_INVALID_ARGUMENT; }
        std::ptr::write_bytes(::platform::guestspace::host(stat as u64) as *mut u8, 0, UDS_STORAGE_STAT);
        0
    }
    fn sceNpUniversalDataSystemPostEvent(ctx: i32, h: i32, ev: u64, options: u64) -> i32 {
        // The trophies' events reach the port's achievements; nothing goes to a network.
        let e = {
            let g = UDS_DATA.lock();
            g.0.get(&ev).map(|(name, p)| (name.clone(), g.1.get(p).cloned().unwrap_or_default()))
        };
        if let Some((name, props)) = e {
            crate::achievements::event(&name, &props);
        }
        stub_log("sceNpUniversalDataSystemPostEvent (offline: events reach the port's achievements, nothing else)", 0);
        0
    }

    // ---- Game updates: no update is available (offline console).
    fn sceGameUpdateCreateRequest() -> i32 { next_id() }
    fn sceGameUpdateDeleteRequest(req: i32) -> i32 { 0 }
    fn sceGameUpdateAbortRequest(req: i32) -> i32 { 0 }
    /// (request, param {size_t size, ...}, result {size_t size, bool found,
    /// bool addcont_found, ..., char content_version[11], ...})
    fn sceGameUpdateCheck(req: i32, param: *const u64, result: *mut u64) -> i32 {
        if param.is_null() || result.is_null() { return GAME_UPDATE_ERROR_INVALID_ARG; }
        let size = *result;
        if size < 16 || size > 0x400 { return GAME_UPDATE_ERROR_INVALID_SIZE; }
        std::ptr::write_bytes(::platform::guestspace::host(result as u64) as *mut u8, 0, size as usize);
        *result = size;
        stub_log("sceGameUpdateCheck (offline: no update found)", 0);
        0
    }

    // ---- HTTP/2: templates and requests exist; nothing reaches a network,
    // so sends complete with a timeout.
    fn sceHttp2CreateTemplate(ctx: i32, user_agent: *const u8, version: i32, auto_proxy: i32) -> i32 { next_id() }
    fn sceHttp2DeleteTemplate(id: i32) -> i32 { 0 }
    fn sceHttp2CreateRequestWithURL(tmpl: i32, method: *const u8, url: *const u8, length: u64) -> i32 {
        if method.is_null() || url.is_null() { return HTTP2_ERROR_NULL_POINTER; }
        crate::debug!("sceHttp2CreateRequestWithURL {} {}", cstr_or(method), cstr_or(url));
        next_id()
    }
    fn sceHttp2DeleteRequest(id: i32) -> i32 { 0 }
    fn sceHttp2AddRequestHeader(id: i32, name: *const u8, value: *const u8, mode: u32) -> i32 { 0 }
    fn sceHttp2SendRequestAsync(id: i32, data: u64, size: u64, kq: u64, opt: u64) -> i32 {
        stub_log("sceHttp2SendRequestAsync (offline: completes with a timeout)", 0);
        0
    }
    /// Async result {i32 event_type, i32 req_id, i32 result, pad, void* reserved}.
    fn sceHttp2WaitAsync(id: i32, result: *mut i32, timeout: *mut u32, opt: u64) -> i32 {
        if result.is_null() { return HTTP2_ERROR_NULL_POINTER; }
        std::ptr::write_bytes(::platform::guestspace::host(result as u64) as *mut u8, 0, 24);
        *result.add(1) = id;
        *result.add(2) = HTTP2_ERROR_TIMEOUT;
        0
    }
    fn sceHttp2ReadDataAsync(id: i32, data: u64, size: u64, kq: u64, opt: u64) -> i32 { HTTP2_ERROR_BEFORE_SEND }
    fn sceHttp2GetStatusCode(id: i32, status: *mut i32) -> i32 { HTTP2_ERROR_BEFORE_SEND }
    fn sceHttp2GetResponseContentLength(id: i32, result: *mut i32, length: *mut u64) -> i32 { HTTP2_ERROR_BEFORE_SEND }
    fn sceHttp2GetAllResponseHeaders(id: i32, header: *mut u64, size: *mut u64) -> i32 { HTTP2_ERROR_BEFORE_SEND }

    // ---- NP account queries: signed out.
    fn sceNpGetAccountIdA(user: i32, id: *mut u64) -> i32 {
        if !id.is_null() { *id = 0; }
        NP_ERROR_SIGNED_OUT
    }
    fn sceNpGetAccountCountryA(user: i32, code: *mut u8) -> i32 {
        if !code.is_null() { std::ptr::write_bytes(code, 0, 4); }
        NP_ERROR_SIGNED_OUT
    }
    // The console's search over installed content and its deletion of add-on content (GTA 6
    // starts both at boot): ready, with nothing installed beyond the game to find or delete.
    fn sceContentSearchInit(param: *const u8, a1: u64, a2: u32) -> i32 { 0 }
    fn sceContentSearchTerm() -> i32 { 0 }
    fn sceContentDeleteInitialize(param: *const u8, a1: u64, a2: u32) -> i32 { 0 }
    fn sceContentDeleteTerminate() -> i32 { 0 }

    // Text to speech (the console's screen narration, used by accessibility options): not
    // available here. GTA 6 checks `sceTextToSpeech2Initialize` and leaves speech out when it
    // fails, so the library reports that and the other calls never come.
    fn sceTextToSpeech2Initialize(param: *const u8) -> i32 {
        crate::info!("sceTextToSpeech2Initialize: text to speech is not available");
        TTS_ERROR_NOT_AVAILABLE
    }

    // Asked with a request id, the user and an output (SAROS); signed out, nothing written.
    fn sceNpGetAccountAge(req: i32, user: i32, age: *mut u8) -> i32 { NP_ERROR_SIGNED_OUT }
    fn sceNpGetAccountLanguage2(req: i32, user: i32, lang: *mut u8) -> i32 { NP_ERROR_SIGNED_OUT }
    fn sceNpCreateRequest() -> i32 { next_id() }
    fn sceNpCheckPremium(req: i32, param: u64, result: *mut u8) -> i32 {
        if !result.is_null() { std::ptr::write_bytes(result, 0, 16); }
        NP_ERROR_SIGNED_OUT
    }

    // ---- Sign-in dialog: shown, and the user does not sign in.
    fn sceSigninDialogInitialize() -> i32 { *SIGNIN.lock() = (SIGNIN_INITIALIZED, false); 0 }
    fn sceSigninDialogOpen(param: u64) -> i32 {
        crate::info!("sign-in dialog opened (offline console: the user does not sign in)");
        *SIGNIN.lock() = (SIGNIN_RUNNING, false);
        0
    }
    fn sceSigninDialogUpdateStatus() -> i32 {
        let mut g = SIGNIN.lock();
        if g.0 == SIGNIN_RUNNING {
            if g.1 { g.0 = SIGNIN_FINISHED; }
            g.1 = true;
        }
        g.0
    }
    fn sceSigninDialogGetStatus() -> i32 { SIGNIN.lock().0 }
    /// {i32 result (1 = user canceled), i32 reserved[3]}
    fn sceSigninDialogGetResult(result: *mut i32) -> i32 {
        if result.is_null() { return 0x8135_0003u32 as i32; }
        std::ptr::write_bytes(::platform::guestspace::host(result as u64) as *mut u8, 0, 16);
        *result = 1;
        0
    }
    fn sceSigninDialogClose() -> i32 { let mut g = SIGNIN.lock(); if g.0 == SIGNIN_RUNNING { g.0 = SIGNIN_FINISHED; } 0 }
    fn sceSigninDialogTerminate() -> i32 { *SIGNIN.lock() = (0, false); 0 }

    /// Whether a system dialog is on screen (the save-data dialog).
    fn sceCommonDialogIsUsed() -> u32 { super::savedata::dialog_running() as u32 }

    /// 24-byte memory statistics (the title zeroes it first, eboot+0x650132):
    /// nothing is allocated because events are discarded.
    fn sceNpUniversalDataSystemGetMemoryStat(stat: *mut u64) -> i32 {
        if stat.is_null() { return 0x8155_1002u32 as i32; }
        std::ptr::write_bytes(::platform::guestspace::host(stat as u64) as *mut u8, 0, 24);
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceHttp2", [sceHttp2Init, sceHttp2Term]);
    reg!(r, "libSceTextToSpeech2", [sceTextToSpeech2Initialize]);
    reg!(r, "libSceContentSearch", [sceContentSearchInit, sceContentSearchTerm]);
    reg!(r, "libSceContentDelete", [sceContentDeleteInitialize, sceContentDeleteTerminate]);
    reg!(r, "libSceNpWebApi2", [
        sceNpWebApi2Initialize, sceNpWebApi2Terminate, sceNpWebApi2CreateUserContext, sceNpWebApi2DeleteUserContext,
        sceNpWebApi2CreateRequest, sceNpWebApi2AddHttpRequestHeader, sceNpWebApi2SendRequest, sceNpWebApi2ReadData,
        sceNpWebApi2DeleteRequest, sceNpWebApi2PushEventCreateHandle, sceNpWebApi2PushEventDeleteHandle,
        sceNpWebApi2PushEventCreateFilter, sceNpWebApi2PushEventRegisterCallback, sceNpWebApi2PushEventDeletePushContext,
    ]);
    reg!(r, "libSceGameUpdate", [sceGameUpdateInitialize]);
    reg!(r, "libSceNpGameIntent", [sceNpGameIntentInitialize]);
    reg!(r, "libSceSystemGesture", [
        sceSystemGestureInitializePrimitiveTouchRecognizer, sceSystemGestureFinalizePrimitiveTouchRecognizer,
        sceSystemGestureOpen, sceSystemGestureClose, sceSystemGestureCreateTouchRecognizer, sceSystemGestureRemoveTouchRecognizer,
        sceSystemGestureUpdatePrimitiveTouchRecognizer, sceSystemGestureUpdateTouchRecognizer,
        sceSystemGestureGetTouchEventsCount, sceSystemGestureGetTouchEventByIndex,
        sceSystemGestureGetTouchEvents, sceSystemGestureGetPrimitiveTouchEvents,
    ]);
    reg!(r, "libSceRazorCpu", [sceRazorCpuSync, sceRazorCpuNamedSync, sceRazorCpuPushMarkerStatic, sceRazorCpuPopMarker, sceRazorCpuPlotValue]);
    reg!(r, "libSceShare", [sceShareInitialize, sceShareSetContentParam]);
    r.func_nid("libSceShare", "Sygnk9dr5WQ", "Sygnk9dr5WQ (unnamed: registers a callback)", ds_share_register_callback as *const () as u64);
    r.func_nid("libSceContentExport", "0GnN4QCgIfs", "0GnN4QCgIfs (unnamed: init with allocator callbacks)", ds_content_export_init as *const () as u64);
    reg!(r, "libSceNpManager", [sceNpRegisterStateCallbackA, sceNpUnregisterStateCallbackA]);
    reg!(r, "libSceNpSessionSignaling", [sceNpSessionSignalingInitialize, sceNpSessionSignalingRequestPrepare]);
    r.func_nid("libSceUserServicePlatformPrivacyWs1", "D-CzAxQL0XI", "D-CzAxQL0XI (unnamed)", ds_user_service_platform_privacy as *const () as u64);
    reg!(r, "libSceAppContent", [sceAppContentAddcontMount, sceAppContentAddcontUnmount]);
    reg!(r, "libSceNpEntitlementAccess", [
        sceNpEntitlementAccessInitialize, sceNpEntitlementAccessGetAddcontEntitlementInfoList,
        sceNpEntitlementAccessGetAddcontEntitlementInfo, sceNpEntitlementAccessGetSkuFlag, sceNpEntitlementAccessGetGameTrialsFlag,
        sceNpEntitlementAccessRequestUnifiedEntitlementInfoList, sceNpEntitlementAccessPollUnifiedEntitlementInfoList,
        sceNpEntitlementAccessDeleteRequest,
    ]);
    reg!(r, "libSceNpUniversalDataSystem", [
        sceNpUniversalDataSystemInitialize, sceNpUniversalDataSystemCreateContext, sceNpUniversalDataSystemCreateHandle,
        sceNpUniversalDataSystemRegisterContext, sceNpUniversalDataSystemDestroyHandle, sceNpUniversalDataSystemGetMemoryStat,
        sceNpUniversalDataSystemCreateEvent, sceNpUniversalDataSystemDestroyEvent, sceNpUniversalDataSystemCreateEventPropertyObject,
        sceNpUniversalDataSystemDestroyEventPropertyObject, sceNpUniversalDataSystemCreateEventPropertyArray,
        sceNpUniversalDataSystemDestroyEventPropertyArray, sceNpUniversalDataSystemEventPropertyObjectSetString,
        sceNpUniversalDataSystemEventPropertyObjectSetInt32, sceNpUniversalDataSystemEventPropertyObjectSetUInt32,
        sceNpUniversalDataSystemEventPropertyObjectSetUInt64, sceNpUniversalDataSystemEventPropertyObjectSetArray,
        sceNpUniversalDataSystemEventPropertyArraySetString, sceNpUniversalDataSystemEventPropertyArraySetFloat32,
        sceNpUniversalDataSystemEventPropertyArraySetObject, sceNpUniversalDataSystemPostEvent,
        sceNpUniversalDataSystemEventPropertyObjectSetFloat64, sceNpUniversalDataSystemEventPropertyObjectSetObject,
        sceNpUniversalDataSystemEventPropertyArraySetBool, sceNpUniversalDataSystemEventPropertyArraySetInt32,
        sceNpUniversalDataSystemEventPropertyArraySetUInt32, sceNpUniversalDataSystemEventPropertyArraySetInt64,
        sceNpUniversalDataSystemEventPropertyArraySetUInt64, sceNpUniversalDataSystemEventPropertyArraySetFloat64,
        sceNpUniversalDataSystemEventPropertyArraySetArray, sceNpUniversalDataSystemGetStorageStat,
    ]);
    reg!(r, "libSceGameUpdate", [sceGameUpdateCreateRequest, sceGameUpdateDeleteRequest, sceGameUpdateAbortRequest, sceGameUpdateCheck]);
    reg!(r, "libSceHttp2", [
        sceHttp2CreateTemplate, sceHttp2DeleteTemplate, sceHttp2CreateRequestWithURL, sceHttp2DeleteRequest, sceHttp2AddRequestHeader,
        sceHttp2SendRequestAsync, sceHttp2WaitAsync, sceHttp2ReadDataAsync, sceHttp2GetStatusCode, sceHttp2GetResponseContentLength,
        sceHttp2GetAllResponseHeaders,
    ]);
    reg!(r, "libSceNpManager", [sceNpGetAccountIdA, sceNpGetAccountCountryA, sceNpGetAccountAge, sceNpGetAccountLanguage2, sceNpCreateRequest, sceNpCheckPremium]);
    reg!(r, "libSceSigninDialog", [
        sceSigninDialogInitialize, sceSigninDialogOpen, sceSigninDialogUpdateStatus, sceSigninDialogGetStatus, sceSigninDialogGetResult,
        sceSigninDialogClose, sceSigninDialogTerminate,
    ]);
    reg!(r, "libSceCommonDialog", [sceCommonDialogIsUsed]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A title reading the store's list page by page stops after the first.
    #[test]
    fn the_store_list_ends_at_once() {
        let [result, hit, next, previous] = unified_list_end();
        assert!(result == 0 && hit == 0 && next < 0 && previous < 0);
    }

    #[test]
    #[cfg(unix)]
    fn addon_scan_skips_symlinks() {
        let base = std::env::temp_dir().join(format!("dsport-addons-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("Add-ons");
        let outside = base.join("outside");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("DEMONSSOULSGIFT2.pkg"), b"fixture").unwrap();
        std::fs::write(dir.join("DEMONSSOULSGIFT1.pkg"), b"fixture").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("linked-folder")).unwrap();
        std::os::unix::fs::symlink(outside.join("DEMONSSOULSGIFT2.pkg"), dir.join("DEMONSSOULSGIFT2.pkg")).unwrap();
        let mut got = super::AddonScan::default();
        let mut budget = super::ADDON_READS;
        super::scan_addons(&dir, &dir, 3, &mut got, &mut budget);
        assert_eq!(got.labels.iter().map(|(label, _)| label.as_str()).collect::<Vec<_>>(), ["DEMONSSOULSGIFT1"]);
        got.labels.clear();
        super::scan_addons(&dir, &dir.join("linked-folder"), 3, &mut got, &mut budget);
        assert!(got.labels.is_empty());
        std::fs::remove_dir_all(base).unwrap();
    }

    /// Forty unpacked add-ons, named by their folder or by their param.json alone, each with its
    /// content's place; then one mounted, read, and unmounted.
    #[test]
    fn unpacked_addons_are_found_and_mounted() {
        let base = std::env::temp_dir().join(format!("dsport-addcont-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let fam = super::title_family();
        for i in 0..40 {
            let label = format!("GAMEADDON{i:07}");
            let dir = match i % 3 {
                0 => base.join(format!("EP0001-{fam}1_00-{label}")),
                1 => base.join(format!("EP0001-{fam}1_00-{label}/unpacked")),
                _ => base.join(format!("Costume {i}")),
            };
            std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
            std::fs::write(dir.join("sce_sys/param.json"), format!(r#"{{"contentId":"EP0001-{fam}1_00-{label}"}}"#)).unwrap();
            std::fs::write(dir.join("data.pak"), label.as_bytes()).unwrap();
            std::fs::write(dir.join("._data.pak"), b"").unwrap();
        }
        let mut got = super::AddonScan::default();
        super::scan_addons(&base, &base, 3, &mut got, &mut 0);
        got.places.sort();
        assert_eq!(got.places.len(), 40);
        for (i, (l, at)) in got.places.iter().enumerate() {
            assert_eq!(*l, format!("GAMEADDON{i:07}"));
            assert_eq!(std::fs::read(at.join("data.pak")).unwrap(), l.as_bytes());
        }
        let (l, at) = &got.places[1];
        let mp = super::mount_addon(l, at).unwrap();
        assert_eq!(super::mount_addon(l, at).unwrap(), mp, "mounted once");
        let file = format!("{mp}/data.pak");
        let r = crate::hle::kernel::fs::resolve(&file).unwrap();
        assert!(!r.writable);
        assert_eq!(std::fs::read(&r.candidates[0]).unwrap(), l.as_bytes());
        assert_eq!(super::unmount_addon(&mp), 0);
        assert!(crate::hle::kernel::fs::resolve(&file).is_none());
        assert_eq!(super::unmount_addon(&mp), super::APP_CONTENT_ERROR_NOT_MOUNTED);
        assert_eq!(super::unmount_addon("/savedata0"), super::APP_CONTENT_ERROR_NOT_MOUNTED);
        std::fs::remove_dir_all(base).unwrap();
    }

    /// The list holds the packages found and the labels the player names, each once.
    #[test]
    fn the_addon_list_holds_what_the_player_names() {
        let of = |v: &str| super::owned_list(&["GAMEADDON0000001".to_string()], &dsconfig::owned::Owned::parse(v));
        assert_eq!(of("game"), ["GAMEADDON0000001"]);
        assert_eq!(of("game, GAMEADDON0000002, GAMEADDON0000001, SHORT"), ["GAMEADDON0000001", "GAMEADDON0000002"]);
        assert_eq!(of("game, all"), ["GAMEADDON0000001"], "all names no label");
    }

    /// Add-on labels from package names as players have them (2026-11-24: the pre-order GIFT1
    /// and GIFT2 packages, as a .pkg file or the folders unpacked from it).
    #[test]
    fn addon_labels_from_package_names() {
        assert_eq!(addon_label("EP9000-PPSA01341_00-DEMONSSOULSGIFT1.pkg").as_deref(), Some("DEMONSSOULSGIFT1"));
        assert_eq!(addon_label("EP9000-PPSA01341_00-DEMONSSOULSGIFT2").as_deref(), Some("DEMONSSOULSGIFT2"));
        assert_eq!(addon_label("UP9000-PPSA01342_00-DEMONSSOULSGIFT1").as_deref(), Some("DEMONSSOULSGIFT1"));
        assert_eq!(addon_label("common"), None);
        assert_eq!(addon_label("playgo-chunk.dat"), None);
        assert_eq!(addon_label("EP9000-PPSA01341_00-SHORT"), None);
        assert_eq!(addon_label("EP9000-PPSA01341_00-demonssoulsgift1"), None);
        assert_eq!(addon_label("EP9000-PPSA01341-DEMONSSOULSGIFT1"), None);
        // A package renamed to its label alone.
        assert_eq!(addon_label("DEMONSSOULSGIFT2.pkg").as_deref(), Some("DEMONSSOULSGIFT2"));
        assert_eq!(addon_label("DEMONSSOULSGIFT1").as_deref(), Some("DEMONSSOULSGIFT1"));
        assert_eq!(addon_label("PS5 SAVES BACKUP.pkg"), None);
        assert_eq!(addon_label("DEMONSSOULSGIFT12.pkg"), None);
    }

    /// Add-on labels inside files of any name (2026-11-24: a package renamed, an unpacked
    /// folder's param.json).
    #[test]
    fn addon_labels_inside_files() {
        let json = br#"{"contentId":"EP9000-PPSA01341_00-DEMONSSOULSGIFT2","titleId":"PPSA01341"}"#;
        assert_eq!(labels_in_bytes(json), vec!["DEMONSSOULSGIFT2".to_string()]);
        let mut header = vec![0u8; 64];
        header.extend_from_slice(b"UP9000-PPSA01342_00-DEMONSSOULSGIFT1\0\0\0EP9000-PPSA01342_00-DEMONSSOULSGIFT1");
        assert_eq!(labels_in_bytes(&header), vec!["DEMONSSOULSGIFT1".to_string()]);
        assert!(labels_in_bytes(b"PPSA01341 PPSA0134").is_empty());
        assert!(labels_in_bytes(b"EP9000-PPSA01341_00-DEMONSSOULSGIF").is_empty());
        assert!(labels_in_bytes(b"").is_empty());
    }

    #[test]
    fn nested_properties_hand_back_a_handle_and_storage_stats_are_zero() {
        unsafe {
            let obj = uds_alloc();
            let mut child = 0u64;
            assert_eq!(sceNpUniversalDataSystemEventPropertyObjectSetObject(obj, c"k".as_ptr().cast(), 0, &mut child), 0);
            assert_ne!(child, 0, "a new object for a NULL one");
            let mut same = 0u64;
            assert_eq!(sceNpUniversalDataSystemEventPropertyArraySetArray(child, child, &mut same), 0);
            assert_eq!(same, child, "the one given");
            assert_eq!(sceNpUniversalDataSystemEventPropertyObjectSetObject(0, c"k".as_ptr().cast(), 0, std::ptr::null_mut()), UDS_ERROR_INVALID_ARGUMENT);
            assert_eq!(sceNpUniversalDataSystemEventPropertyArraySetInt64(0, 1), UDS_ERROR_INVALID_ARGUMENT);
            assert_eq!(sceNpUniversalDataSystemEventPropertyArraySetFloat64(child, 1.5), 0);
            let mut stat = [u64::MAX; 8];
            assert_eq!(sceNpUniversalDataSystemGetStorageStat(1, stat.as_mut_ptr()), 0);
            assert_eq!(stat[..7], [0; 7]);
            assert_eq!(stat[7], u64::MAX, "56 bytes, no more");
            assert_eq!(sceNpUniversalDataSystemGetStorageStat(1, std::ptr::null_mut()), UDS_ERROR_INVALID_ARGUMENT);
            uds_free(child);
            uds_free(obj);
        }
    }
}
