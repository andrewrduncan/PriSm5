//! A replayable benchmark: a camera path recorded once in play and replayed by the title's
//! own debug camera (`freecam-research/REPORT.md`, 2026-12-03).
//!
//! - `DS_BENCH_PLAN=<file>`: the title's automation runs `<devlog>/bench/<file>` from boot
//!   (`+automate_loadfile`, with the splash screens skipped), added to the title's command line
//!   (`fs::title_args`); nothing is written to the devlog's command line file.
//! - `DS_BENCH_RECORD=<name>`: each game frame the area loader's update (eboot+0xF0B483, the
//!   active camera in rax, the area loader in r13) records the active camera's transform, its
//!   eulers as `PrintCameraPos` prints them, the player's position and the loader's current and
//!   pending zones, from `bench record go` until `bench record stop` (or F8 again). The
//!   recording plan (`scripts/linux-bench.py record`) waits at a gate (`wait 3600.0`) that F8
//!   ends (`gate_hook` at the automation's wait step), saves the game's state there
//!   (`+cp11_gameSave #/bench/<name>.sav`) and prints `dsport-control: bench record go`.
//!   On stop: `<devlog>/bench/<name>.path` (JSON lines, one a frame) and `<name>.cam` (one
//!   `+SetCameraPos ...` automation line a frame) for the replay plan.
//! - `DS_BENCH_TRACE=1`: the same hook counts its calls and logs the zone changes (replays:
//!   the zone sequence is checked against the recording's).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// One recorded frame.
struct Rec {
    flip: u64,
    call: u64,
    pos: [f32; 3],
    euler: [f32; 3],
    xform: [f32; 12],
    player: Option<[f32; 3]>,
    zone: u32,
    pending: u32,
}

static RECORDING: AtomicBool = AtomicBool::new(false);
static GATE: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicU64 = AtomicU64::new(0);
static LAST_ZONE: AtomicU64 = AtomicU64::new(u64::MAX);
static RECS: parking_lot::Mutex<Vec<Rec>> = parking_lot::Mutex::new(Vec::new());

fn record_name() -> Option<&'static str> {
    static N: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    N.get_or_init(|| std::env::var("DS_BENCH_RECORD").ok().filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))).as_deref()
}

fn trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("DS_BENCH_TRACE").as_deref() == Ok("1"))
}

/// The title command line's addition for `DS_BENCH_PLAN` (`fs::title_args`).
pub fn title_args() -> Option<String> {
    let plan = std::env::var("DS_BENCH_PLAN").ok().filter(|s| !s.is_empty() && !s.contains("..") && !s.contains(char::is_whitespace))?;
    // (The title's command line turns '-' into ','. The idle attract movie never starts: its
    // audio is a separate stream that plays even when the movie is cut, `DS_SKIP_MOVIES`.)
    if plan.contains('-') {
        crate::warn!("bench: DS_BENCH_PLAN '{plan}': the title reads '-' as ','");
    }
    Some(format!("+cp11_debug_skipSplashScreens=1 +cp11_frontend_timeToAttractMovie=100000 +automate_loadfile=#/bench/{plan} +automate_go"))
}

/// Whether the area loader hook is wanted (`titlefix`'s `only_with` covers the variables; this
/// is for the status line).
pub fn status() -> String {
    if record_name().is_none() && !trace() {
        return String::new();
    }
    format!("; bench: area loader updates {}, recorded frames {}{}", CALLS.load(Relaxed), RECS.lock().len(), if RECORDING.load(Relaxed) { " (recording)" } else { "" })
}

/// The title's euler angles of a transform (eboot+0x8F1CE0, as `PrintCameraPos` calls it with
/// 1: degrees).
#[repr(C)]
#[derive(Clone, Copy)]
struct Euler {
    x: f32,
    y: f32,
    z: f32,
}

static ZONE: AtomicU64 = AtomicU64::new(u64::MAX);

guest! {
/// The area loader update's hook (eboot+0xF0B483, `mov rdi,rax; mov rbx,rax`): r13 the area
/// loader; its current and pending zones, kept for the frame's record and logged on change
/// (`DS_BENCH_TRACE`). (It runs only on some frames: the camera is read each frame, `frame`.)
pub extern "sysv64" fn area_hook(regs: *const u64, _arg: u32) {
    let call = CALLS.fetch_add(1, Relaxed) + 1;
    let mgr = unsafe { *regs.add(13) };
    if mgr < 0x10000 {
        return;
    }
    let (zone, pending) = unsafe { ((::platform::guestspace::host(((mgr + 0x298)) as u64) as *const u32).read_volatile(), (::platform::guestspace::host(((mgr + 0x29c)) as u64) as *const u32).read_volatile()) };
    let z = ((zone as u64) << 32) | pending as u64;
    ZONE.store(z, Relaxed);
    if trace() && LAST_ZONE.swap(z, Relaxed) != z {
        crate::info!("bench: zone {zone:#x} pending {pending:#x} at flip {} (area loader update {call})", crate::gpu::FRAMES.load(Relaxed));
    }
}
}

/// Each frame after the title's frame step (`gamestep::after_step`, `app` the application
/// object): while recording, the active camera as `PrintCameraPos` reads it (the game core at
/// [[app+0x28E8]+0x28], its camera system from eboot+0xB11620, the active camera from
/// eboot+0xB04520: the debug camera when it is on), its transform (eboot+0xD21380: a pointer to
/// 48 bytes, rotation rows then the position) and eulers (eboot+0x8F1CE0 with 1: degrees).
pub fn frame(app: u64) {
    if !RECORDING.load(Relaxed) || app < 0x10000 {
        return;
    }
    let Some(base) = crate::loader::main_module().map(|m| m.base) else { return };
    let rd = |a: u64| if a < 0x10000 { 0 } else { unsafe { (::platform::guestspace::host(a as u64) as *const u64).read_volatile() } };
    let gm = rd(rd(app + 0x28e8) + 0x28);
    if gm < 0x10000 {
        return;
    }
    let camsys_of: guest_ty!(fn(u64) -> u64) = unsafe { std::mem::transmute(base + 0xb11620) };
    let active: guest_ty!(fn(u64, u64, u32) -> u64) = unsafe { std::mem::transmute(base + 0xb04520) };
    let get: guest_ty!(fn(u64) -> u64) = unsafe { std::mem::transmute(base + 0xd21380) };
    let to_euler: guest_ty!(fn(*const [f32; 12], u32) -> Euler) = unsafe { std::mem::transmute(base + 0x8f1ce0) };
    let camsys = camsys_of(gm);
    if camsys < 0x10000 {
        return;
    }
    let cam = active(camsys, gm, 0);
    if cam < 0x10000 {
        return;
    }
    let p = get(cam);
    if p < 0x10000 {
        return;
    }
    let xform: [f32; 12] = unsafe { std::ptr::read_unaligned(::platform::guestspace::host(p as u64) as *const [f32; 12]) };
    let e = to_euler(&xform, 1);
    let z = ZONE.load(Relaxed);
    let rec = Rec {
        flip: crate::gpu::FRAMES.load(Relaxed),
        call: CALLS.load(Relaxed),
        pos: [xform[9], xform[10], xform[11]],
        euler: [e.x, e.y, e.z],
        xform,
        player: crate::camhook::player_pos(),
        zone: (z >> 32) as u32,
        pending: z as u32,
    };
    RECS.lock().push(rec);
}

/// The automation's wait step (`prepplay::automation_wait_hook`): with the gate opened (F8, or
/// `bench record start`), a wait with more than 60 s left ends at once.
pub fn gate(left_ptr: u64) {
    if !GATE.load(Relaxed) {
        return;
    }
    let left = f32::from_bits(unsafe { std::ptr::read_volatile(::platform::guestspace::host(left_ptr as u64) as *const u32) });
    if left > 60.0 && GATE.swap(false, Relaxed) {
        unsafe { std::ptr::write_volatile(::platform::guestspace::host(left_ptr as u64) as *mut u32, 0f32.to_bits()) };
        crate::info!("bench: the plan's gate opened ({left:.0} s left)");
    }
}

/// F8 (`DS_BENCH_RECORD`): the first press opens the plan's gate (it saves the game's state
/// and starts the recording), the next stops it.
pub fn hotkey() -> bool {
    if record_name().is_none() {
        return false;
    }
    if RECORDING.load(Relaxed) {
        stop();
    } else {
        GATE.store(true, Relaxed);
        crate::info!("bench: F8: the recording plan's gate opens");
    }
    true
}

/// Control lines (`bench record start|go|stop`, from the control file or the title's
/// automation); false for other lines.
pub fn control(line: &str) -> bool {
    let w: Vec<&str> = line.split_whitespace().collect();
    match w.as_slice() {
        ["bench", "record", "start"] => {
            GATE.store(true, Relaxed);
            crate::info!("bench: the recording plan's gate opens");
        }
        ["bench", "record", "go"] => {
            if record_name().is_none() {
                crate::warn!("bench: 'record go' without DS_BENCH_RECORD");
            } else {
                RECS.lock().clear();
                RECORDING.store(true, Relaxed);
                crate::info!("bench: recording from flip {}", crate::gpu::FRAMES.load(Relaxed));
            }
        }
        ["bench", "record", "stop"] => stop(),
        // (`DS_BENCH_FRAMES_SCALE`: the reduction, default 8: 480x270 of a 4K frame.)
        ["bench", "frames", "start"] => {
            let f = std::env::var("DS_BENCH_FRAMES_SCALE").ok().and_then(|v| v.parse().ok()).filter(|&f: &u32| (1..=16).contains(&f)).unwrap_or(8);
            let start = crate::gpu::FRAMES.load(Relaxed);
            *crate::hle::libs::videoout::BENCH_FRAMES.lock() = Some((start, f));
            crate::info!("bench: frames saved from flip {start}, reduced {f}x");
        }
        ["bench", "frames", "stop"] => {
            *crate::hle::libs::videoout::BENCH_FRAMES.lock() = None;
            crate::info!("bench: frames no longer saved");
        }
        _ => return false,
    }
    true
}

/// A recording still running when the process ends (quit, a fatal error, a lost GPU device)
/// is written out rather than dropped.
pub fn save_on_exit() {
    stop();
}

/// Ends the recording and writes its files.
fn stop() {
    if !RECORDING.swap(false, Relaxed) {
        return;
    }
    let Some(name) = record_name() else { return };
    let recs = std::mem::take(&mut *RECS.lock());
    let Some(dir) = crate::hle::kernel::fs::resolve("/devlog/app/bench").and_then(|r| r.candidates.into_iter().next()) else {
        crate::warn!("bench: no runtime folder: the recording ({} frames) is dropped", recs.len());
        return;
    };
    let _ = std::fs::create_dir_all(&dir);
    let mut path = String::new();
    let mut cam = String::new();
    for r in &recs {
        let pl = r.player.map_or("null".to_string(), |p| format!("[{:.4},{:.4},{:.4}]", p[0], p[1], p[2]));
        let xf: Vec<String> = r.xform.iter().map(|v| format!("{v:.6}")).collect();
        path += &format!(
            "{{\"flip\":{},\"call\":{},\"pos\":[{:.4},{:.4},{:.4}],\"euler\":[{:.4},{:.4},{:.4}],\"player\":{pl},\"zone\":{},\"pending\":{},\"xform\":[{}]}}\n",
            r.flip, r.call, r.pos[0], r.pos[1], r.pos[2], r.euler[0], r.euler[1], r.euler[2], r.zone as i64, r.pending as i64, xf.join(",")
        );
        cam += &format!("+SetCameraPos posX={:.4} posY={:.4} posZ={:.4} eulerX={:.4} eulerY={:.4} eulerZ={:.4}\n", r.pos[0], r.pos[1], r.pos[2], r.euler[0], r.euler[1], r.euler[2]);
    }
    let a = std::fs::write(dir.join(format!("{name}.path")), path);
    let b = std::fs::write(dir.join(format!("{name}.cam")), cam);
    let (first, last) = (recs.first().map_or(0, |r| r.flip), recs.last().map_or(0, |r| r.flip));
    crate::info!("bench: recording '{name}' stopped: {} frames (flips {first}..{last}) to {} ({:?} {:?})", recs.len(), dir.display(), a.err(), b.err());
}
