use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
pub use control::{INJECTED, thread_summary, thread_summary_ex};

pub struct Config {
    pub session_purpose: session::Purpose,
    /// Where the port keeps its files (`dsconfig::paths`: the checkout's local-data, a portable
    /// folder, or the player's AppData folders).
    pub paths: dsconfig::paths::Paths,
    /// Why the game folder cannot be used (told to the player at start), if so.
    pub game_problem: Option<String>,
    /// No game folder chosen yet (`game_problem` says so): a player's start opens the launcher.
    pub game_unset: bool,
    /// Application root (`PPSA01341-app0`): read-only assets mounted at /app0.
    pub app: PathBuf,
    /// Directory holding the decrypted executable and `sce_module/`.
    pub code: PathBuf,
    /// The game's files: the application folder, or its archive, `.zar` or `.pkg` (`game`).
    pub source: dsconfig::zar::Source,
    /// The decrypted executable's folder in `source` ("" or "decrypted").
    pub code_dir: String,
    /// The libraries to load from `sce_module` (`dsconfig::game::Game::modules`).
    pub modules: Vec<String>,
    /// The game's title id and version (`dsconfig::game::Game`; empty without a game).
    pub id: String,
    pub version: String,
    pub run_dir: PathBuf,
    pub seconds: Option<u64>,
    /// Development control channel (see `control::poll_file`).
    pub control: Option<PathBuf>,
    /// `--cache <dir>`: where compiled pipelines (`pipelines/`) and the
    /// learned shader specs (`shader-specs.txt`, `.code`) are kept, instead
    /// of local-data (play-test packages extracted side by side share one).
    pub cache: Option<PathBuf>,
    /// `--pipeline-test <capture.txt>`: create pipelines for a captured frame and exit.
    pub pipeline_test: Option<String>,
    /// `--record-bench <capture> [<cs address>]` (`gpu::exec::record_bench`).
    pub record_bench: Option<(String, Option<u64>)>,
    /// `--compile-bench [min instructions] [max programs]` (`gpu::compbench`).
    pub compile_bench: Option<Vec<String>>,
    /// `--precompile-all [threads]` (`gpu::compbench::precompile_all`).
    pub precompile_all: Option<usize>,
    /// `--pb-check write|read` (`gpu::pcache::pb_check`: the launcher's check that the store's
    /// pipelines reach from one process to the next on this PC).
    pub pb_check: Option<String>,
    /// `--translation-fingerprint`: prints `translation = <fingerprint>` (the launcher's check
    /// that the prepared shaders match this build: `gpu::compbench::translation_fingerprint`).
    pub translation_fingerprint: bool,
    /// `--progress <file>`: the precompile's progress for the launcher.
    pub progress: Option<PathBuf>,
    /// `--safe-mode` (the launcher's, for one start): the PC settings' defaults for this session
    /// only, in a window, without an upscaler, with the GPU front end's cautious fallbacks.
    pub safe_mode: bool,
    /// `--dispatch-bench` (`gpu::dispbench`).
    pub dispatch_bench: bool,
    /// `--prepare-play <newgame|tour>`: the shader preparation's self-play (`prepplay`).
    pub prepare_play: Option<prepplay::Stage>,
    /// `--prepare-threads <n>`: the self-play's background compute preparation's threads (0: half
    /// the logical CPUs).
    pub prepare_threads: usize,
    /// `--prepare-chunk <i>/<n>`: the self-play's levels stage plays the i-th of n parts of the
    /// levels (each its own session: the memory a session's level changes take is bounded).
    pub prepare_chunk: Option<(usize, usize)>,
    /// `--prepare-deadline <unix seconds>`: when the whole preparation's time is up (the levels
    /// stage ends at the next level after it).
    pub prepare_deadline: Option<u64>,
    pub trace: bool,
    pub lenient: bool,
    /// The settings the title's pack gave (`game::apply_pack_defaults`), for the log.
    pack: Vec<(&'static str, &'static str)>,
    pub debug: bool,
    pub headless: bool,
}

static RUN_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
static PATHS: std::sync::OnceLock<dsconfig::paths::Paths> = std::sync::OnceLock::new();

/// Where the port keeps its files (set at start).
pub fn paths() -> &'static dsconfig::paths::Paths {
    PATHS.get_or_init(dsconfig::paths::Paths::current)
}

/// This run's output directory (logs, captures).
pub fn run_dir() -> Option<&'static Path> {
    RUN_DIR.get().map(|p| p.as_path())
}

/// The host heap (`heap`: mimalloc or the Windows heap) reporting implausibly
/// large requests (almost always a guest value misread as a size) with the
/// requesting host frames, before the request fails and aborts the process.
struct GuardedAlloc;

const HUGE_ALLOC: usize = 4 << 30;

#[cold]
fn report_huge_alloc(size: usize) {
    use std::io::Write;
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 24];
    let n = unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, 24, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "huge host allocation of {size} bytes ({size:#x}) requested; frames:");
    for f in &frames[..n] {
        let _ = writeln!(err, "    {}", exception::host_symbol(*f as u64));
    }
}

unsafe impl std::alloc::GlobalAlloc for GuardedAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        if l.size() > HUGE_ALLOC {
            report_huge_alloc(l.size());
        }
        let p = unsafe { heap::HostAlloc.alloc(l) };
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_alloc(p, l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        if l.size() > HUGE_ALLOC {
            report_huge_alloc(l.size());
        }
        let p = unsafe { heap::HostAlloc.alloc_zeroed(l) };
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_alloc(p, l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_free(p, l.size());
        }
        unsafe { heap::HostAlloc.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, new_size: usize) -> *mut u8 {
        if new_size > HUGE_ALLOC {
            report_huge_alloc(new_size);
        }
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_free(p, l.size());
        }
        let q = unsafe { heap::HostAlloc.realloc(p, l, new_size) };
        if heapsites::tracked_at(q, new_size) {
            heapsites::note_alloc(q, new_size);
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: GuardedAlloc = GuardedAlloc;

/// A failure before the log exists, written to `early-failure.txt` in a dated folder of its own
/// in the logs folder, as a session's (so the launcher's Open logs selects it), personal paths
/// left out as in the log; the sentence naming that file for the player's message, or nothing
/// when it could not be written.
fn early_failure_note(what: &str) -> String {
    let dir = paths().logs().join(utc_stamp());
    let file = dir.join("early-failure.txt");
    let text = format!("{}\n", log::redact(what));
    if std::fs::create_dir_all(&dir).is_ok() && std::fs::write(&file, text).is_ok() {
        format!("\n\nThe details are in {} (the launcher's Open logs shows its folder).", log::redact(&file.display().to_string()))
    } else {
        String::new()
    }
}

pub(crate) fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", y, m, d, rem / 3600, (rem / 60) % 60, rem % 60)
}

fn parse_args() -> Config {
    let mut paths = dsconfig::paths::Paths::current();
    let mut seconds = None;
    let mut trace = false;
    let mut lenient = false;
    let mut debug = false;
    let mut headless = false;
    let mut control = None;
    let mut cache = None;
    let mut app = None;
    let mut pipeline_test = None;
    let mut compile_bench: Option<Vec<String>> = None;
    let mut precompile_all: Option<usize> = None;
    let mut pb_check: Option<String> = None;
    let mut translation_fingerprint = false;
    let mut progress = None;
    let mut safe_mode = false;
    let mut dispatch_bench = false;
    let mut record_bench = None;
    let mut session_purpose = None;
    let mut prepare_play = None;
    let mut prepare_threads = 0usize;
    let mut prepare_chunk = None;
    let mut prepare_deadline = None;
    let mut args = std::env::args().skip(1).peekable();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--session-purpose" => {
                let value = args.next().unwrap_or_default();
                session_purpose = Some(session::Purpose::parse(&value).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                }));
            }
            "--seconds" => seconds = args.next().and_then(|s| s.parse().ok()),
            "--trace" => trace = true,
            "--lenient" => lenient = true,
            "--debug" => debug = true,
            "--headless" => headless = true,
            // (Read by `hosted::wants_host`: front end 2 unhosted, its arming off.)
            "--no-host" => {}
            "--root" => {
                // A development checkout's root (its local-data holds everything).
                let root = PathBuf::from(args.next().expect("--root needs a path"));
                let data = root.join("local-data");
                paths = dsconfig::paths::Paths { layout: dsconfig::paths::Layout::Dev, exe_dir: paths.exe_dir.clone(), user: data.clone(), cache: data, root: Some(root) };
            }
            "--control" => control = Some(PathBuf::from(args.next().expect("--control needs a path"))),
            "--cache" => cache = Some(PathBuf::from(args.next().expect("--cache needs a directory"))),
            "--app" => app = Some(PathBuf::from(args.next().expect("--app needs a path"))),
            "--pipeline-test" => pipeline_test = Some(args.next().expect("--pipeline-test needs a capture file")),
            "--dispatch-bench" => dispatch_bench = true,
            "--progress" => progress = Some(PathBuf::from(args.next().expect("--progress needs a file"))),
            "--safe-mode" => safe_mode = true,
            "--prepare-play" => {
                let s = args.next().unwrap_or_default();
                prepare_play = Some(prepplay::Stage::parse(&s).unwrap_or_else(|| {
                    eprintln!("--prepare-play needs a stage (newgame or tour), not '{s}'");
                    std::process::exit(2);
                }));
            }
            "--prepare-threads" => prepare_threads = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--prepare-chunk" => {
                prepare_chunk = args.next().and_then(|v| {
                    let (i, n) = v.split_once('/')?;
                    let (i, n) = (i.trim().parse::<usize>().ok()?, n.trim().parse::<usize>().ok()?);
                    (n >= 1 && (1..=n).contains(&i)).then_some((i, n))
                })
            }
            "--prepare-deadline" => prepare_deadline = args.next().and_then(|v| v.parse().ok()),
            "--pb-test" => std::process::exit(gpu::pcache::pb_test()),
            "--pb-check" => pb_check = Some(args.next().unwrap_or_default()),
            "--compile-bench" => {
                let min = args.next().expect("--compile-bench needs <min instructions> <max programs>");
                let max = args.next().expect("--compile-bench needs <min instructions> <max programs>");
                compile_bench = Some(vec![min, max]);
            }
            "--precompile-all" => {
                // (An optional thread count.)
                let n = args.peek().and_then(|a| a.parse::<usize>().ok());
                if n.is_some() {
                    args.next();
                }
                precompile_all = Some(n.unwrap_or(8));
            }
            "--translation-fingerprint" => translation_fingerprint = true,
            "--record-bench" => {
                let file = args.next().expect("--record-bench needs a capture file");
                let cs = args.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok());
                record_bench = Some((file, cs));
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    if safe_mode {
        // The GPU front end's cautious fallbacks (no arming of GPU-written pages, no held
        // pages) and no upscaler library loaded: set before any thread starts or reads them.
        for (k, v) in [("DS_FE2_ARM_GPU", "0"), ("DS_C4", "0"), ("DS_UPSCALER", "off")] {
            // SAFETY: still the only thread (parse_args runs before any is started).
            unsafe { set_unless_given(k, v) };
        }
    }
    // The game: `--app`, else the folder chosen in the launcher (or the checkout's own copy),
    // checked as the launcher checks it (`dsconfig::game`).
    // (`DS_GAME=<folder, .zar or .pkg>`: another copy for a development run, the archive A/Bs' arm.)
    let chosen = app.or_else(|| std::env::var_os("DS_GAME").filter(|v| !v.is_empty()).map(PathBuf::from)).or_else(|| paths.chosen_game());
    let mut pack = Vec::new();
    let (mut id, mut version) = (String::new(), String::new());
    let (app, code, source, code_dir, modules, game_problem) = match chosen.as_deref().map(dsconfig::game::check) {
        Some(Ok(g)) => {
            crate::game::set_profile(g.profile);
            // SAFETY: still the only thread (parse_args runs before any is started).
            pack = unsafe { crate::game::apply_pack_defaults(&g.id) };
            (id, version) = (g.id, g.version);
            (g.app, g.code, g.source, g.code_dir, g.modules, None)
        }
        Some(Err(e)) => {
            let dir = chosen.clone().unwrap_or_default();
            let what = if dsconfig::zar::is_archive_path(&dir) { "The game archive" } else { "The game folder" };
            (dir.clone(), dir.join("decrypted"), dsconfig::zar::Source::Dir(dir.clone()), "decrypted".to_string(), Vec::new(), Some(format!("{e}\n\n{what}: {}\nStart {} to choose another.", dir.display(), dsconfig::paths::LAUNCHER_EXE)))
        }
        None => (PathBuf::new(), PathBuf::new(), dsconfig::zar::Source::Dir(PathBuf::new()), String::new(), Vec::new(), Some(format!("The game folder is not set. Start {} and choose it.", dsconfig::paths::LAUNCHER_EXE))),
    };
    let game_unset = chosen.is_none();
    // (The launcher's quick checks log apart from the game's sessions: `Paths::check_logs`.)
    let run_dir = if pb_check.is_some() || translation_fingerprint { paths.check_logs() } else { paths.logs() }.join(utc_stamp());
    Config {
        session_purpose: session::Purpose::for_run(session_purpose, prepare_play.is_some()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        }),
        code,
        app,
        source,
        code_dir,
        modules,
        id,
        version,
        run_dir,
        paths,
        game_problem,
        game_unset,
        seconds,
        trace,
        // (As on Linux: the environment's, which the title's pack may have set.)
        lenient: lenient || std::env::var("DS_LENIENT_IMPORTS").is_ok_and(|v| v == "1"),
        pack,
        debug,
        // The launcher's translation check and shader preparation (and the compile bench) run
        // no game: no window (each showed an empty one until 2026-11-14) and no message boxes.
        headless: headless || translation_fingerprint || precompile_all.is_some() || compile_bench.is_some() || prepare_play.is_some() || pb_check.is_some(),
        control,
        cache,
        pipeline_test,
        record_bench,
        compile_bench,
        precompile_all,
        pb_check,
        translation_fingerprint,
        progress,
        safe_mode,
        dispatch_bench,
        prepare_play,
        prepare_threads,
        prepare_chunk,
        prepare_deadline,
    }
}

/// Keeps this run's directory from pruning (`runs::prune`): a line naming
/// why, appended to its KEEP marker.
pub fn keep_run(reason: &str) {
    if let Some(dir) = RUN_DIR.get() {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("KEEP")) {
            let _ = writeln!(f, "{reason}");
        }
    }
}

/// The development control channel (`--control <file>`) is `control::poll_file`.

pub fn fatal_report(text: &str) {
    crate::log::write(crate::log::Level::Error, format_args!("{text}"));
    if let Some(dir) = RUN_DIR.get() {
        let _ = std::fs::write(dir.join("crash.txt"), crate::log::redact(text).as_bytes());
    }
    keep_run("crashed (crash.txt)");
}


/// Every thread's stacks (ours, then the title's and the queues'), taken on a thread of their
/// own and given up after 20 s (a thread stuck inside the driver may not answer a stack walk).
fn stacks_bounded() -> String {
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new().name("stacks".into()).spawn(move || {
        let _ = tx.send(format!("our threads:\n{}the title's threads and the queues:\n{}", host_thread_stacks(), thread_summary_ex(true)));
    });
    rx.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| "the threads' stacks were not taken within 20 s (a thread did not answer)".to_string())
}

/// Guest threads and their states; with `with_stacks`, each running thread is
/// sampled (rip, frame chain, guest return addresses) for hang diagnosis.
/// The stacks of this process's own threads by name (the GPU front end's, front end 2's, the
/// host's event loop's), for the stall watch (`DS_STALL_WATCH`): the queue threads' workers,
/// the completion and release threads are in no other dump.
fn host_thread_stacks() -> String {
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    let pid = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() };
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
        return String::new();
    }
    let mut tids: Vec<u32> = Vec::new();
    let mut te: THREADENTRY32 = unsafe { std::mem::zeroed() };
    te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
    let mut ok = unsafe { Thread32First(snap, &mut te) } != 0;
    while ok {
        if te.th32OwnerProcessID == pid {
            tids.push(te.th32ThreadID);
        }
        ok = unsafe { Thread32Next(snap, &mut te) } != 0;
    }
    unsafe { windows_sys::Win32::Foundation::CloseHandle(snap) };
    let mut named: Vec<(String, u32)> = tids
        .into_iter()
        .map(|t| (guestprof::thread_description(t), t))
        .filter(|(n, _)| (n.starts_with("gpu") || n.starts_with("fe2") || n.starts_with("host") || n.starts_with("forward") || n.starts_with("vblank") || n.starts_with("prepare")) && !n.starts_with("gpu-precompile"))
        .collect();
    named.sort();
    let mut s = String::new();
    for (name, tid) in named {
        if let Some(st) = exception::sample_thread(tid, 0) {
            s.push_str(&format!("    '{name}' ({tid}): {st}\n"));
        }
    }
    s
}

/// Ctrl+F10 in the window: what every thread waits on, then the stacks (the `stacks` report:
/// ours and the title's, the GPU queues, the audio), written to the log, for a player's report
/// of a hang the game still draws through (issue #14: a loading screen that never ends, its fog
/// moving at 60 fps). On a thread of its own, so the window's messages go on meanwhile. The waits
/// come first because they need no thread to answer; the stacks need each thread's context, and
/// a thread stuck inside the driver may never give it (`stacks_bounded` waits 20 s). One report
/// at a time; none after one whose stacks were not taken (its sampling thread may still wait).
pub(crate) fn stacks_hotkey() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static BUSY: AtomicBool = AtomicBool::new(false);
    if BUSY.swap(true, Ordering::SeqCst) {
        info!("Ctrl+F10: the previous report is not finished (or its stacks were not taken): none now");
        return;
    }
    let spawned = std::thread::Builder::new().name("stacks-hotkey".into()).spawn(|| {
        let flip = gpu::FRAMES.load(Ordering::Relaxed);
        info!("Ctrl+F10 at flip {flip}: every thread and what it waits on:\n{}", thread_summary_ex(false));
        let stacks = stacks_bounded();
        let taken = !stacks.starts_with("the threads' stacks were not taken");
        info!("Ctrl+F10 at flip {flip}: the stacks:\n{stacks}");
        if taken {
            BUSY.store(false, Ordering::SeqCst);
        }
    });
    if spawned.is_err() {
        BUSY.store(false, Ordering::SeqCst);
    }
}


/// Exit codes the launcher knows (`crates/launcher`): the game files cannot be used (told at
/// start), the processor lacks what the game's code needs, the GPU device was lost.
pub const EXIT_GAME_FILES: u32 = 3;
pub const EXIT_CPU: u32 = 8;
pub const EXIT_DEVICE_LOST: u32 = 5;
/// The game's modules could not be loaded, linked or patched (told by `fatal_exit`).
pub const EXIT_START: u32 = 0xD502;
/// Another session runs with the same data folder (told at start).
pub const EXIT_RUNNING: u32 = 9;
/// The process could not be set up before its log (told at start).
pub const EXIT_EARLY: u32 = 10;
/// Windows ran out of memory for the game (told by `fatal_exit`).
pub const EXIT_MEMORY: u32 = 7;
/// No usable Vulkan device at start (told by `fatal_exit`): a lost GPU that
/// needs Windows restarted, a missing or old driver.
pub const EXIT_NO_GPU: u32 = 11;

/// Whether this run has no window (`--headless`): no message boxes then.
pub static HEADLESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the player about a failure in a message box (the log alone reaches no one), unless
/// this is a development run (`DS_MESSAGES=1` shows them there too) or a headless one.
pub fn player_error(text: &str) {
    let dev = paths().layout == dsconfig::paths::Layout::Dev;
    let show = std::env::var("DS_MESSAGES").map(|v| v == "1").unwrap_or(!dev);
    if !show || HEADLESS.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MB_SETFOREGROUND, MB_TOPMOST, MessageBoxW};
    let w = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (t, m) = (w("PriSm5"), w(text));
    unsafe { MessageBoxW(std::ptr::null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST) };
}

/// What the player is told when the game has to end (`fatal_exit`), with its log folder.
fn fatal_text(code: u32, reason: &str) -> String {
    let log = RUN_DIR.get().map(|d| format!("\n\nThe log is in:\n{}", d.display())).unwrap_or_default();
    match code {
        EXIT_DEVICE_LOST => format!("The graphics card stopped responding, so the game has to close.\n\nUpdating the graphics driver may help. If it happens again, please report it and attach the log.{log}"),
        EXIT_MEMORY => format!("Windows ran out of memory for the game, so it has to close.\n\nClose other programs and start the game again. If it happens again, let Windows manage the page file size (Settings > System > About > Advanced system settings > Performance > Advanced > Virtual memory).{log}"),
        EXIT_START => format!("The game could not start ({reason}).\n\nPlease report it and attach the log.{log}"),
        EXIT_NO_GPU => format!("The game could not start the graphics card ({reason}).\n\nIf Windows reported a graphics driver problem, restart Windows. Otherwise update the graphics driver: the game needs a Vulkan 1.3 graphics card.{log}"),
        _ if mem::left_out_missed() => format!("Windows, a driver or another program had put memory where this game needs its own, so the game has to close.\n\nPlease start the game again. If it happens again, close programs that show something over games, and report it with the log.{log}"),
        _ => format!("The game met an error it cannot recover from and has to close.\n\nPlease report it and attach the log.{log}"),
    }
}

/// This program's build as symbol stores name it: its PDB's GUID and age, read from the debug
/// directory of its own image. A player's log names the exact build, and the release's symbols
/// folder (`scripts/package.ps1`: `dist/symbols/<package>-<build id>`) is named by it ("none":
/// no CodeView record, a build without debug information).
fn build_id() -> String {
    unsafe {
        let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as *const u8;
        if base.is_null() {
            return "none".into();
        }
        let rd32 = |p: *const u8| std::ptr::read_unaligned(p as *const u32);
        let nt = base.add(rd32(base.add(0x3c)) as usize);
        let opt = nt.add(24);
        if std::ptr::read_unaligned(opt as *const u16) != 0x20b {
            return "none".into();
        }
        let (dir, size) = (rd32(opt.add(112 + 6 * 8)) as usize, rd32(opt.add(112 + 6 * 8 + 4)) as usize);
        for i in 0..size / 28 {
            let e = base.add(dir + 28 * i);
            if rd32(e.add(12)) != 2 {
                continue;
            }
            let cv = base.add(rd32(e.add(20)) as usize);
            if std::slice::from_raw_parts(cv, 4) != b"RSDS" {
                continue;
            }
            let g = std::slice::from_raw_parts(cv.add(4), 16);
            let d4: String = g[8..16].iter().map(|b| format!("{b:02X}")).collect();
            return format!(
                "{:08X}{:04X}{:04X}{d4}{:X}",
                u32::from_le_bytes([g[0], g[1], g[2], g[3]]),
                u16::from_le_bytes([g[4], g[5]]),
                u16::from_le_bytes([g[6], g[7]]),
                rd32(cv.add(20))
            );
        }
        "none".into()
    }
}

/// The command line, the memory and Windows' build (the run's log, for a player's report).
fn system_line() -> String {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mem = {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let g = |b: u64| b as f64 / (1u64 << 30) as f64;
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            format!("memory {:.1} GiB ({:.1} free), commit limit {:.1} GiB ({:.1} free)", g(m.ullTotalPhys), g(m.ullAvailPhys), g(m.ullTotalPageFile), g(m.ullAvailPageFile))
        } else {
            "memory unknown".to_string()
        }
    };
    // (RtlGetVersion: the real build, not the manifest's.)
    let build = unsafe {
        #[repr(C)]
        struct Ver {
            size: u32,
            major: u32,
            minor: u32,
            build: u32,
            platform: u32,
            csd: [u16; 128],
        }
        let ntdll = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(c"ntdll.dll".as_ptr() as *const u8);
        match windows_sys::Win32::System::LibraryLoader::GetProcAddress(ntdll, c"RtlGetVersion".as_ptr() as *const u8) {
            Some(f) => {
                let f: unsafe extern "system" fn(*mut Ver) -> i32 = std::mem::transmute(f);
                let mut v: Ver = std::mem::zeroed();
                v.size = std::mem::size_of::<Ver>() as u32;
                if f(&mut v) == 0 { format!("Windows {}.{} build {}", v.major, v.minor, v.build) } else { "Windows build unknown".to_string() }
            }
            None => "Windows build unknown".to_string(),
        }
    };
    // (Mains or battery, and the battery saver: a laptop on battery runs the preparation slower.)
    let power = unsafe {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut s: SYSTEM_POWER_STATUS = std::mem::zeroed();
        if GetSystemPowerStatus(&mut s) != 0 {
            let source = match s.ACLineStatus {
                0 => "on battery",
                1 => "on mains power",
                _ => "power source unknown",
            };
            let battery = if s.BatteryFlag & 128 != 0 { String::new() } else if s.BatteryLifePercent <= 100 { format!(", battery {}%", s.BatteryLifePercent) } else { ", battery level unknown".to_string() };
            format!("{source}{battery}{}", if s.SystemStatusFlag == 1 { ", battery saver on" } else { "" })
        } else {
            "power unknown".to_string()
        }
    };
    format!("{build}; {mem}; {} logical processors; {power}; args {:?}", std::thread::available_parallelism().map_or(0, |n| n.get()), args)
}

/// One game session at a time for a data folder (two would share saves, settings and the
/// shader store): a second start is told and ends. Modes that run no game are not counted.
fn single_instance(cfg: &Config) {
    // (The launcher's compute step and store check take no lock (a game started meanwhile asks
    // them to stop, `ask_preparation_to_stop`), but do not begin beside a game session: a game
    // started on its own during the store check (which writes no progress file) found nothing to
    // stop, and the compute step after it ran on all CPUs beside the player's game; the release
    // review of 2026-11-20 night. They end with EXIT_RUNNING, which the launcher handles.)
    if (cfg.precompile_all.is_some() && cfg.progress.is_some()) || cfg.pb_check.is_some() {
        use windows_sys::Win32::System::Threading::OpenMutexW;
        const SYNCHRONIZE: u32 = 0x0010_0000;
        let h = unsafe { OpenMutexW(SYNCHRONIZE, 0, instance_name(cfg).as_ptr()) };
        if !h.is_null() {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
            info!("a game session runs with this data folder: this step does not begin");
            log::flush();
            std::process::exit(EXIT_RUNNING as i32);
        }
    }
    // (The launcher's translation check runs no game either and ends before any part of a
    // session's start-up: holding the lock, it turned away a Play pressed while it ran,
    // 2026-11-14.)
    if cfg.precompile_all.is_some() || cfg.compile_bench.is_some() || cfg.translation_fingerprint || cfg.pb_check.is_some() {
        return;
    }
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    let name = instance_name(cfg);
    // A game started while the shader preparation runs (hidden: from the launcher, or started
    // on its own beside it): the preparation is asked to stop, as the launcher's Stop asks (its
    // stop file; it goes on from there the next time), and its hold on the data folder waited
    // for, up to 30 s. (The review of 2026-11-20: such a start was told the game was already
    // running, with nothing to be seen.)
    let preparing = cfg.prepare_play.is_none() && ask_preparation_to_stop(cfg);
    // (Kept for the process's life: never closed.)
    let mut h = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    if !h.is_null() && unsafe { GetLastError() } == ERROR_ALREADY_EXISTS && preparing {
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(30) {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
            std::thread::sleep(Duration::from_millis(250));
            h = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
            if !h.is_null() && unsafe { GetLastError() } != ERROR_ALREADY_EXISTS {
                info!("the shader preparation stopped for this session after {:.1} s (it goes on the next time)", t.elapsed().as_secs_f64());
                return;
            }
        }
    }
    if !h.is_null() && unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        error!("another game session runs with the same data folder: this start ends");
        player_error("The game is already running.");
        log::flush();
        std::process::exit(EXIT_RUNNING as i32);
    }
}

/// The one-session lock's name (`single_instance`): named by the data folder, so a checkout and a
/// player's install do not exclude each other. The shader preparation's self-play takes the
/// player's: it shares their shader store.
fn instance_name(cfg: &Config) -> Vec<u16> {
    let user = prepplay::player_user().unwrap_or(&cfg.paths.user);
    let key: String = user.display().to_string().chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    format!("Local\\PriSm5_{key}").encode_utf16().chain(std::iter::once(0)).collect()
}

/// A shader preparation step seems to run (its progress file written in the last 2 minutes): its
/// stop file written (true), as the launcher's Stop writes it.
fn ask_preparation_to_stop(cfg: &Config) -> bool {
    let progress = cfg.paths.shaders().join("prepare-progress.txt");
    let recent = std::fs::metadata(&progress).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|d| d < Duration::from_secs(120));
    if recent && std::fs::write(progress.with_extension("stop"), "stop (a game session started)\n").is_ok() {
        info!("a shader preparation step runs: asked to stop for this session");
        return true;
    }
    false
}

/// Only the first thread that ends the game tells the player (others wait for the end).
static ENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// No usable Vulkan device at start (`gpu::exec::enabled`): the player is told and the game
/// ends with EXIT_NO_GPU. Not through `fatal_exit`: its thread summary reads the GPU front
/// end's status, which needs the Vulkan context that is missing (that exit panicked inside
/// itself and the process hung, 2026-11-11, with the GPU lost until a restart).
pub fn no_gpu_exit(reason: &str) -> ! {
    if ENDING.swap(true, std::sync::atomic::Ordering::SeqCst) {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    display::restore_on_exit();
    session_ended();
    crate::log::write(crate::log::Level::Error, format_args!("terminating: {reason}"));
    crate::log::try_flush();
    player_error(&fatal_text(EXIT_NO_GPU, reason));
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), EXIT_NO_GPU);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

pub fn fatal_exit(code: u32, reason: &str) -> ! {
    if ENDING.swap(true, std::sync::atomic::Ordering::SeqCst) {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    // Exclusive fullscreen's display mode back first (the desktop must not stay changed).
    display::restore_on_exit();
    session_ended();
    // (This session's crash suspects: a fatal compile crash was recorded by its report already,
    // and no other end here is one; left behind, the next session would have listed them.)
    gpu::pcache::clear_crash_suspects();
    if reason != "fatal exception" {
        gpu::before_play::end_entries(0);
    }
    // After a fault, every thread's frames (what the others were doing:
    // the title's teardown when a job read freed memory).
    let summary = if reason == "fatal exception" { thread_summary_ex(true) } else { thread_summary() };
    crate::log::write(crate::log::Level::Error, format_args!("terminating: {reason}\n{summary}"));
    crate::log::try_flush();
    // The player is told (the game's window out of the way of the message).
    if let Some(w) = gpu::window::get() {
        unsafe { windows_sys::Win32::UI::WindowsAndMessaging::ShowWindow(w.hwnd as _, windows_sys::Win32::UI::WindowsAndMessaging::SW_MINIMIZE) };
    }
    player_error(&fatal_text(code, reason));
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// A profile-instrumented build (`-Cprofile-generate` with `--cfg
/// prism5_pgo_gen`) writes its counters here: TerminateProcess skips the
/// profile runtime's exit hook.
fn pgo_write() {
    #[cfg(prism5_pgo_gen)]
    unsafe {
        unsafe extern "C" {
            fn __llvm_profile_write_file() -> i32;
        }
        let r = __llvm_profile_write_file();
        info!("profile counters written (status {r})");
        crate::log::flush();
    }
}

/// The session ended in an orderly way (`shutdown`, `fatal_exit`): its marker goes.
fn session_ended() {
    let m = paths().running_marker();
    if std::fs::read_to_string(&m).is_ok_and(|t| t.starts_with(&format!("pid {}\n", std::process::id()))) {
        let _ = std::fs::remove_file(m);
    }
}

/// A session found hung (`prepplay`'s and the compute step's watches): `why` and every thread's
/// stacks into the log, then the process ended at once with `code`, not through `shutdown`
/// (its GPU teardown would wait for the hung work).
pub fn hung(why: &str, code: i32) -> ! {
    error!("{why}; {}", stacks_bounded());
    // (A self-play stage's health line too, its counters as they stood.)
    prepplay::health_if_playing(code);
    session_ended();
    // (Its compiles in flight stay on record: a compile that does not return is a reason to end.)
    gpu::pcache::clear_crash_suspects_keep_inflight();
    crate::log::flush();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

pub fn shutdown(code: i32) -> ! {
    // (A PlayStation controller keeps its last vibration after the game ends otherwise.)
    pspad::motors_off();
    display::restore_on_exit();
    session_ended();
    // (The preparation's entries under way did not end it: the next start makes them.)
    gpu::before_play::end_entries(0);
    hle::libs::videoout::wait_shots();
    gpu::shutdown();
    // (A clean end: faults the driver took itself were not crashes, `pcache::note_crash_suspect`.)
    // (Nor did Streamline end the start, `upscale::streamline_settled`.)
    gpu::pcache::clear_crash_suspects();
    gpu::upscale::streamline_trial_end();
    // (The exact key specs still queued: written, the session's last ones.)
    gpu::precompile::exact_flush();
    gpu::aside::flush_at_end();
    info!("shutdown with status {code}\n{}", thread_summary());
    crate::log::flush();
    pgo_write();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}


fn main() {
    if let Some(code) = gpu::precompile::shared::cli() { std::process::exit(code); }
    // Until the native engine is installed, auto and Vulkan preserve the existing path.
    // An explicit native request must fail before any guest initialization.
    if let Err(e) = gpu_backend::select(std::env::var("DS_BACKEND").ok().as_deref(), None) {
        eprintln!("{e}");
        std::process::exit(1);
    }
    // `--probe-streamline <dir>`: a start's separate check that Streamline loads (`gpu::upscale::
    // probe_streamline`), before anything else: no log, no window, no error popups.
    {
        let mut args = std::env::args().skip(1);
        if args.next().as_deref() == Some("--probe-streamline") {
            unsafe {
                use windows_sys::Win32::System::Diagnostics::Debug::{SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX};
                SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
            }
            gpu::upscale::probe_streamline(std::path::Path::new(&args.next().unwrap_or_default()));
        }
    }
    // `--probe-mirror`: a start's separate check that front end 2's mirror can be made
    // (`gpu::mirror_probe`, issue #7), before anything else as above.
    if std::env::args().nth(1).as_deref() == Some("--probe-mirror") {
        gpu::mirror_probe::run_child();
    }
    // Per-monitor DPI awareness for the whole process, before any window, monitor or surface is
    // asked about (a player's report, 2026-11-23: at 175% Windows scaling the picture covered the
    // top-left 2194x1234 of a 3840x2160 fullscreen. Only the window's thread was aware; the
    // swapchain, made on the vblank thread, took the surface's size as Windows scales it for an
    // unaware thread).
    let aware = unsafe { windows_sys::Win32::UI::HiDpi::SetProcessDpiAwarenessContext(windows_sys::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) } != 0;
    gpu::window::PROCESS_DPI_AWARE.store(aware, std::sync::atomic::Ordering::Relaxed);
    // A run without a window (the launcher's preparation and checks, the drivers' runs) known
    // from the command line before anything can fail: no message box (`player_error`) and none
    // of Windows' own error popups, which a hidden run would leave waiting for a click (the
    // review of 2026-11-20: the memory range's error came before the arguments were read).
    // The preparation's runs keep the PC from sleeping while they last.
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.iter().any(|a| matches!(a.as_str(), "--headless" | "--prepare-play" | "--precompile-all" | "--pb-check" | "--translation-fingerprint" | "--compile-bench")) {
            HEADLESS.store(true, std::sync::atomic::Ordering::Relaxed);
            unsafe {
                use windows_sys::Win32::System::Diagnostics::Debug::{SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX};
                SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
            }
        }
        // (The helper processes load no Streamline: `upscale::HELPER`.)
        if args.iter().any(|a| matches!(a.as_str(), "--prepare-play" | "--precompile-all" | "--pb-check" | "--translation-fingerprint" | "--compile-bench")) {
            gpu::upscale::HELPER.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if args.iter().any(|a| matches!(a.as_str(), "--prepare-play" | "--precompile-all")) {
            unsafe {
                use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
                SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
            }
        }
    }
    // The player's diagnostic switches, before anything reads one (the host's choice included;
    // the hosted game inherits them).
    let diagnostics = apply_diagnostics();
    // Under front end 2 (the default) and with `--host` this process only
    // hosts prism5 (its debugger; `hosted::wants_host`).
    if hosted::wants_host() {
        hosted::run_host();
    }
    // The guest address range must be reserved before the process grows
    // (the first heap allocation reserved it already, see `heap`).
    // (Before the log exists: the player is told, and the launcher shows the code.)
    if let Err(e) = mem::reserve_guest_range() {
        eprintln!("{e}");
        // (Before the log exists, the reason also goes to a file in the logs folder, which the
        // launcher's Open logs shows: a hidden step's player saw only "status 10", issue #15.)
        let note = early_failure_note(&e);
        player_error(&format!("The game could not reserve the memory range its program needs ({e}).

This happens when other software takes that range. Restart the PC and try again.{note}"));
        std::process::exit(EXIT_EARLY as i32);
    }
    let slot = match tls::init_slot() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            let note = early_failure_note(&format!("setting up the threads' slot failed: {e}"));
            player_error(&format!("The game could not set up its threads ({e}).{note}"));
            std::process::exit(EXIT_EARLY as i32);
        }
    };
    let mut cfg = parse_args();
    session::init(cfg.session_purpose);
    // A folder for prepared shaders and logs that the player chose (the launcher's Move) and that
    // is not there now: said, rather than the default folder taking its place in silence, where
    // the shaders would be compiled again (issue #41). The launcher asks about it itself.
    if let Some(why) = cfg.paths.cache_problem() {
        eprintln!("{why}");
        player_error(&format!("{why}\n\nPlug that drive in, or start the launcher to choose the folder again."));
        std::process::exit(EXIT_EARLY as i32);
    }
    // The shader preparation's self-play: its own folders, the player's shader store, no window,
    // sound or system input (before any thread starts).
    if let Some(stage) = cfg.prepare_play {
        prepplay::setup(stage, &mut cfg);
    }
    PATHS.set(cfg.paths.clone()).ok();
    HEADLESS.store(cfg.headless, std::sync::atomic::Ordering::Relaxed);
    // (The run's own logs folder: the self-play's log is among the player's.)
    let runs = cfg.run_dir.parent().map_or_else(|| cfg.paths.logs(), |p| p.to_path_buf());
    crate::runs::prune(&runs, cfg.paths.logs_kept());
    crate::runs::prune_shots(&runs, crate::runs::shot_budget());
    if let Err(e) = std::fs::create_dir_all(&cfg.run_dir).and_then(|_| log::init(&cfg.run_dir.join("prism5.log"))) {
        player_error(&format!("The game could not write its log in {}.\n\n{e}", cfg.run_dir.display()));
        std::process::exit(1);
    }
    RUN_DIR.set(cfg.run_dir.clone()).ok();
    log::set_thread_name("host");
    if !diagnostics.is_empty() {
        crate::warn!("diagnostics.txt in the settings folder: {}", diagnostics.join(", "));
    }
    // Panics (host threads abort the process) are logged with the thread
    // that panicked: the run log is what post-mortems read.
    // A panic ends the game as a crash does (the player told, the display mode back).
    std::panic::set_hook(Box::new(move |info| {
        crate::error!("panic: {info}\n{}", std::backtrace::Backtrace::force_capture());
        crate::fatal_exit(0xD540, "panic");
    }));
    if cfg.debug || cfg.trace {
        log::LEVEL.store(log::Level::Debug as u8, std::sync::atomic::Ordering::Relaxed);
    }
    log::TRACE_HLE.store(cfg.trace, std::sync::atomic::Ordering::Relaxed);
    hle::LENIENT_IMPORTS.store(cfg.lenient, std::sync::atomic::Ordering::Relaxed);
    info!("PriSm5 {} (build {}) | run dir {} | TLS slot {} | host heap: {} | guest write watch: {}", env!("PRISM5_VERSION"), build_id(), cfg.run_dir.display(), slot, heap::name(), mem::write_watch_state());
    for note in dsconfig::paths::migrations() { info!("data folder: {note}"); }
    info!("start: {}", system_line());
    for (k, v) in &cfg.pack {
        info!("{k}={v} (title pack)");
    }
    // (Windows of the guest range other memory of the process held at its reservation, issue #15.)
    mem::note_host_holes();
    mem::note_address_space();
    mem::start_commit_census();
    info!("files: {:?} layout, settings and saves in {}, logs and caches in {}", cfg.paths.layout, cfg.paths.user.display(), cfg.paths.cache.display());
    if let Some(p) = &cfg.game_problem {
        error!("game files: {}", p.replace('\n', " "));
        // No game folder chosen yet: a new player who opened the game rather than its launcher.
        // The launcher opens, where choosing the folder is the first step, instead of an error
        // to click away (2026-11-19).
        if cfg.game_unset && !cfg.headless && cfg.paths.layout != dsconfig::paths::Layout::Dev {
            let launcher = cfg.paths.exe_dir.join(dsconfig::paths::LAUNCHER_EXE);
            if launcher.is_file() && std::process::Command::new(&launcher).current_dir(&cfg.paths.exe_dir).spawn().is_ok() {
                info!("game files: no game folder chosen; the launcher opens");
                log::flush();
                std::process::exit(EXIT_GAME_FILES as i32);
            }
        }
        player_error(p);
        log::flush();
        std::process::exit(EXIT_GAME_FILES as i32);
    }
    cpucheck::check();
    single_instance(&cfg);
    // A session in progress (the launcher's: one left behind did not end normally), written once
    // this start holds the data folder (written before the check, a second start replaced the
    // running game's marker and then deleted it: the release review of 2026-11-20 night). Runs
    // of no game write none (the launcher's check left its marker behind, then read as a session
    // that did not end normally, or replaced a running game's).
    if cfg.precompile_all.is_none() && cfg.compile_bench.is_none() && !cfg.translation_fingerprint && cfg.prepare_play.is_none() && cfg.pb_check.is_none() {
        let _ = std::fs::write(cfg.paths.running_marker(), format!("pid {}\nlog {}\n", std::process::id(), cfg.run_dir.display()));
    }
    // (Its driver reads the log from here on; the title reads the tour's automation at its boot.)
    // (`DS_ZAR_THREADS=<n>`: threads that decompress one large read of a `.zar` or `.pkg` game.)
    if let Some(n) = std::env::var("DS_ZAR_THREADS").ok().and_then(|v| v.parse().ok()) {
        dsconfig::zar::set_threads(n);
    }
    game::set(cfg.source.clone());
    // (From the checked game: `/app0` is mounted further down, nothing of it can be read yet.)
    gpu::precompile::shared::loading::configure(&cfg.id, &cfg.version);
    prepplay::start();
    searchers::start();
    exception::install();
    heapsites::start();
    hosted::init();
    hosted::self_test_maybe();
    if cfg.dispatch_bench {
        let code = gpu::dispbench::run();
        log::flush();
        std::process::exit(code);
    }
    if let Some(c) = &cfg.pipeline_test {
        let code = gpu::exec::pipeline_test(c);
        log::flush();
        std::process::exit(code);
    }
    if let Some((c, cs)) = &cfg.record_bench {
        let code = gpu::exec::record_bench(c, *cs);
        log::flush();
        std::process::exit(code);
    }
    // The launcher's translation check: the translator's answer for a sample of the game's
    // compute programs (it depends on the device and the translator only), before any part of a
    // session: no window, settings, saves or stores. It takes no one-session lock and may run
    // beside a game session (it ran their start-up until 2026-11-14: a pending Save Folder move
    // or PS5 import applied under a running game, the stores' unfinished files deleted).
    if cfg.translation_fingerprint {
        // (A check takes seconds, 2.3 s on the development PC, ~50 s on the other PC's first: one
        // not done in 150 s is a driver call that does not return (60 s until 2026-11-21 night,
        // which a first check on a slow drive could pass). The launcher waits a little longer.)
        let _ = std::thread::Builder::new().name("check-watch".into()).spawn(|| {
            std::thread::sleep(Duration::from_secs(150));
            hung("translation check: not done in 150 s", prepplay::EXIT_HUNG);
        });
        // (This program's version first: the launcher compares it with its own, a new version's
        // files unpacked over a game still running would leave the old game beside the new
        // launcher.)
        println!("version = {}", std::env::var("DS_SIM_VERSION").unwrap_or_else(|_| env!("PRISM5_VERSION").to_string()));
        // (`DS_SIM_CHECK_DELAY_S=<s>`, a test of a slow PC's check: the answer that many seconds
        // later, the process and its session lock held meanwhile, as the other PC's 50 s check
        // held them. Under the 60 s watch above.)
        if let Some(s) = std::env::var("DS_SIM_CHECK_DELAY_S").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            std::thread::sleep(Duration::from_secs(s.min(140)));
        }
        // (Translations made here are for the game's hosted sessions: their specs as those make
        // them, `fe2::specs_as_hosted`.)
        gpu::fe2::specs_as_hosted();
        // (Through its cache beside the store: the bundles read only after an install, an
        // update or another card or driver.)
        let fp_dir = cfg.cache.clone().unwrap_or_else(|| cfg.paths.shaders());
        let code = match gpu::compbench::translation_fingerprint_cached(game::source(), Some(&fp_dir), &build_id()) {
            Ok(fp) => {
                // (The card and driver this program uses, as the prepared marker names them: the
                // launcher's records follow the game's own device, the review of 2026-11-20.)
                if let Some(c) = gpu::vk::try_ctx() {
                    println!("device = {}", c.device_name);
                    println!("driver = {}", unsafe { c.instance.get_physical_device_properties(c.pdev) }.driver_version);
                }
                println!("translation = {fp}");
                info!("translation fingerprint: {fp}");
                0
            }
            Err(e) => {
                error!("translation fingerprint: {e}");
                2
            }
        };
        log::flush();
        std::process::exit(code);
    }
    gpu::particles::start(game::source().clone());
    gpu::capture::init_from_env();
    gpu::start_profiler();
    guestprof::start();
    hostload::start();
    if std::env::var_os("DS_TEST_FAULT").is_some() {
        info!("DS_TEST_FAULT: writing to an invalid address from host code");
        unsafe { std::ptr::write_volatile(0x32c3be8 as *mut u64, 1) };
    }
    thread::apply_power_optout(gpu::tune::power_optout());
    hle::kernel::time::init();
    // (Its samples are timed by the process clock.)
    guestprof::start_trace();
    // Compiled pipelines and learned shader specs: local-data, or the
    // `--cache` directory (Play.bat: one next to the package folder, so a
    // new package starts with what earlier ones learned on this machine).
    // Before the window: its Vulkan device reads the store's binaries mode
    // (`pcache::binaries_off_for`; a windowed session had made its device
    // before the store's folder was known and kept the binaries on where the
    // store check had turned them off, the release review of 2026-11-20).
    let cache_root = cfg.cache.clone().unwrap_or_else(|| cfg.paths.shaders());
    if cfg.cache.is_some() {
        hle::kernel::fs::ensure_dir(&cache_root);
        info!("pipeline and shader-spec cache: {}", cache_root.display());
    }
    // (The launcher's probe only reads the store: nothing written from its opening on.)
    if cfg.pb_check.as_deref() == Some("probe") {
        gpu::pcache::set_read_only();
    }
    // DS_PIPELINE_DIR=<directory name under the cache>: another pipeline
    // store (experiments that start without compiled pipelines).
    let pipe_dir = std::env::var("DS_PIPELINE_DIR").ok().filter(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
    // A translator switch makes other SPIR-V under the same pipeline keys:
    // no pipeline store then unless one is named for the experiment.
    match (pipe_dir, gpu::trcache::translator_switch()) {
        (Some(d), _) => gpu::pcache::set_dir(cache_root.join(d)),
        (None, Some(v)) => info!("pipeline store: off while {v} is set (DS_PIPELINE_DIR=<name> keeps one)"),
        (None, None) => gpu::pcache::set_dir(cache_root.join("pipelines")),
    }
    if !cfg.headless {
        if let Err(e) = gpu::vk::present::init("PriSm5 - Demon's Souls") {
            warn!("no presentation window: {e}");
        }
    }

    // Guest file system. The supplied game tree is mounted read-only; all
    // writable state lives in the port's own folders (`dsconfig::paths`).
    info!("application root {} (read-only), code {}", game::source().display(), cfg.code_dir);
    boot::mount_filesystems(game::source(), &cfg.paths.runtime());
    // Keyboard and mouse layout (written with the defaults when missing).
    input::init(&cfg.paths.controls_file());
    // `DS_ACHIEVEMENTS_FILE`: another file (test runs: theirs, apart from a player's).
    let achievements_file = std::env::var_os("DS_ACHIEVEMENTS_FILE").map(PathBuf::from).unwrap_or_else(|| cfg.paths.achievements_file());
    achievements::init(game::source(), achievements_file, "en-GB");
    // Monitors and the PC tab's display choices (before its menu lists are made).
    // Safe mode: the display choices and PC settings at their defaults for this session (a
    // scratch file for the display's, the player's files left as they are).
    if cfg.safe_mode {
        info!("safe mode (the launcher's, for this start): default settings, a window, no upscaler, HDR off, arming and held pages off");
        let scratch = cfg.paths.cache.join("safe-mode-display.txt");
        let _ = std::fs::remove_file(&scratch);
        display::init(scratch);
    } else {
        display::init(cfg.paths.display_file());
    }
    if !cfg.headless {
        display::apply_test_mode();
    }
    pcsettings::init(cfg.paths.settings_file(), cfg.safe_mode);
    // The saves: the PC tab's Save Folder (the port's own by default), a PS5 import asked for
    // (a game session's: the shader preparation leaves them as they are).
    // (Not the store check either: it runs without the one-session lock, and a pending Save
    // Folder move or PS5 import applied there would run beside a game started on its own; the
    // release review of 2026-11-20 night.)
    if cfg.precompile_all.is_none() && cfg.compile_bench.is_none() && cfg.pb_check.is_none() {
        hle::libs::savedata::init(pcsettings::saves::start(&cfg.paths, &hle::libs::savedata::title_id()));
    }
    // Translations kept across runs (`gpu::trcache`). (Not by the launcher's probe, which translates
    // nothing: the store's pruning would delete another process's translations in progress; the
    // review of 2026-11-21.)
    if cfg.pb_check.as_deref() != Some("probe") {
        gpu::trcache::set_dir(cache_root.join("translations"));
    }
    // DS_SPECS=<file name under the cache, or a path>: where the shader
    // programs' learned specs and code are kept (`gpu::precompile`).
    let specs = std::env::var("DS_SPECS").ok().filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    gpu::precompile::set_store(match specs {
        Some(p) if p.components().count() > 1 => p,
        Some(p) => cache_root.join(p),
        None => cache_root.join("shader-specs.txt"),
    });
    // (Translations made here are for the game's hosted sessions: their specs as those make
    // them, `fe2::specs_as_hosted`.)
    if cfg.compile_bench.is_some() || cfg.precompile_all.is_some() {
        gpu::fe2::specs_as_hosted();
    }
    if let Some(a) = &cfg.compile_bench {
        let code = gpu::compbench::run(a, game::source());
        gpu::pcache::clear_crash_suspects();
        log::flush();
        std::process::exit(code);
    }
    if let Some(n) = cfg.precompile_all {
        // (Every compile of the compute step is ahead of use: the crash list's background rule.)
        gpu::pcache::background_process();
        let code = gpu::compbench::precompile_all(game::source(), n, cfg.progress.as_deref(), Some(&cache_root.join("prepared.txt")));
        prepplay::write_health(cfg.progress.as_deref(), &prepplay::health_line("compute", code));
        gpu::pcache::clear_crash_suspects();
        log::flush();
        // (Its work done: a teardown that stalls (a driver thread) ends the process with its own
        // status 60 s later, not the launcher's no-progress limit 15 minutes later with none; the
        // review of 2026-11-21 night.)
        let _ = std::thread::Builder::new().name("exit-watch".into()).spawn(move || {
            std::thread::sleep(Duration::from_secs(60));
            unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32) };
        });
        std::process::exit(code);
    }
    if let Some(phase) = &cfg.pb_check {
        // (A check takes seconds: one not done in 2 minutes is a driver call that does not return;
        // 5 minutes until 2026-11-20, a long wait on a PC whose next steps would hang too.)
        let _ = std::thread::Builder::new().name("pb-check-watch".into()).spawn(|| {
            std::thread::sleep(Duration::from_secs(120));
            hung("pb-check: not done in 120 s", prepplay::EXIT_HUNG);
        });
        let code = gpu::pcache::pb_check(phase);
        log::flush();
        std::process::exit(code);
    }
    // A player's install executes the GPU work unless DS_GPU says otherwise (a development run
    // sets DS_GPU=1 itself; the launcher's preparation and fingerprint runs above are as before).
    if cfg.paths.layout != dsconfig::paths::Layout::Dev {
        gpu::exec::default_on();
    }

    // Modules: the decrypted executable and the title's own libraries.
    let t0 = Instant::now();
    // (From the folder as before, or read out of the game's archive.)
    let load_module = |rel: &str, is_main: bool| -> Result<Arc<loader::LoadedModule>, String> {
        match game::source() {
            dsconfig::zar::Source::Dir(_) => loader::load(&rel.split('/').fold(cfg.code.clone(), |p, c| p.join(c)), is_main),
            src => {
                let full = game::join(&cfg.code_dir, rel);
                let bytes = src.read(&full).map_err(|e| format!("{full} in {}: {e}", src.display()))?;
                loader::load_bytes(bytes, &src.path().join(full.replace('/', "\\")), is_main)
            }
        }
    };
    let eboot = load_module("eboot.bin", true).unwrap_or_else(|e| {
        error!("loading eboot failed: {e}");
        fatal_exit(EXIT_START, "load failure");
    });
    let mut libs: Vec<Arc<loader::LoadedModule>> = Vec::new();
    for name in &cfg.modules {
        if !game::source().is_file(&game::join(&cfg.code_dir, &format!("sce_module/{name}"))) {
            error!("{name} not found in {}", game::source().display());
            fatal_exit(EXIT_START, "missing title module");
        }
        match load_module(&format!("sce_module/{name}"), false) {
            Ok(m) => libs.push(m),
            Err(e) => {
                error!("loading {name} failed: {e}");
                fatal_exit(EXIT_START, "load failure");
            }
        }
    }
    let _ = hle::registry();
    let modules: Vec<Arc<loader::LoadedModule>> = loader::MODULES.read().clone();
    for m in &modules {
        match loader::relocate(m) {
            Ok(s) => info!("{}: linked (lle {}, hle {}, unresolved {}, weak-null {})", m.name, s.lle, s.hle, s.unresolved, s.weak_null),
            Err(e) => {
                error!("relocating {} failed: {e}", m.name);
                fatal_exit(EXIT_START, "link failure");
            }
        }
    }
    for m in &modules {
        match loader::finalize(m) {
            Ok(s) => loader::report_patch(m, &s),
            Err(e) => {
                error!("finalizing {} failed: {e}", m.name);
                fatal_exit(EXIT_START, "patch failure");
            }
        }
    }
    let unresolved = hle::UNRESOLVED.read().len();
    {
        // Planning aid: every unresolved function import, by library.
        let mut lines: Vec<String> = hle::UNRESOLVED.read().iter().map(|u| format!("{}\t{}\t{}", u.lib, u.nid, hle::describe_nid(&u.nid))).collect();
        lines.sort();
        let _ = std::fs::write(cfg.run_dir.join("unresolved.txt"), lines.join("\n") + "\n");
    }
    info!("load+link+patch took {:.1} ms; {} distinct unresolved function imports", t0.elapsed().as_secs_f64() * 1000.0, unresolved);

    // Guest main thread.
    let (stack, name, prio) = boot::read_proc_param(&eboot);
    let stack = stack.max(8 << 20);
    let main_t = thread::new_thread(&name, eboot.entry, 0, stack, prio);
    let eboot2 = eboot.clone();
    thread::spawn_host(
        &name,
        stack as usize + (1 << 20),
        Box::new(move || {
            thread::enter(main_t);
            hle::kernel::modules::mark_started(eboot2.handle);
            for m in loader::init_order(&eboot2, &libs).into_iter().map(|i| &libs[i]) {
                if hle::kernel::modules::mark_started(m.handle) && let Some(init) = m.init {
                    info!("starting module {} at {}", m.name, loader::describe_addr(init));
                    let r = thread::run_entry(main_t, init, 0, 0);
                    info!("module {} start returned {:#x}", m.name, r);
                }
            }
            let params = mem::arena_alloc(40, 8);
            unsafe {
                *(params as *mut u32) = 1;
                *((params + 8) as *mut u64) = mem::arena_cstr("eboot.bin");
            }
            if let Ok(list) = std::env::var("DS_BREAK") {
                for off in list.split(',').filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) {
                    match exception::install_breakpoint(eboot2.base + off) {
                        Ok(()) => info!("breakpoint at {}", loader::describe_addr(eboot2.base + off)),
                        Err(e) => warn!("breakpoint {off:#x}: {e}"),
                    }
                }
            }
            info!("entering {} at {}", eboot2.name, loader::describe_addr(eboot2.entry));
            let r = thread::run_entry(main_t, eboot2.entry, params, hle::kernel::misc::rtld_exit_fn());
            info!("eboot entry returned {r:#x}");
            shutdown(r as i32);
        }),
    )
    .expect("spawn main thread");

    let start = Instant::now();
    let mut control = cfg.control.clone().map(|p| (p, 0u64));
    let mut ticks = 0u64;
    // Boot watch (`DS_BOOT_WATCH=<s>`, default 15, 0 off): a boot that has
    // flipped no frame by then dumps the guest thread stacks once (some
    // boots stalled ~40 s early in the title's start-up, FINDINGS.md
    // 2026-10-18 night; a normal boot flips within ~5 s).
    let mut boot_watch = std::env::var("DS_BOOT_WATCH").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(15);
    // Stall watch (`DS_STALL_WATCH=<ms>`, diagnosis; 0, the default: off): once frames flip, a
    // gap of that long without a flip logs every thread's stack and wait record while it lasts
    // (at most `DS_STALL_WATCH_MAX` times a run, default 4; once a gap).
    let stall_watch = std::env::var("DS_STALL_WATCH").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    let mut stall_left = std::env::var("DS_STALL_WATCH_MAX").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(4);
    let mut stall_at = (0u64, Instant::now(), false);
    // (Time in which this loop did not run, the PC asleep or the process held: not counted
    // against the time limit; an overnight sleep had ended a preparation's step at its limit.)
    let (mut slept, mut last_tick) = (Duration::ZERO, Instant::now());
    loop {
        std::thread::sleep(Duration::from_millis(250));
        ticks += 1;
        let gap = last_tick.elapsed();
        last_tick = Instant::now();
        if gap > Duration::from_secs(10) {
            slept += gap;
            info!("the process did not run for {:.0} s (the PC asleep or the process held): time limits extended", gap.as_secs_f64());
        }
        if stall_watch > 0 && stall_left > 0 {
            let f = gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
            if f != stall_at.0 {
                stall_at = (f, Instant::now(), false);
            } else if f > 30 && gpu::vk::try_ctx().is_some() && !stall_at.2 && stall_at.1.elapsed() >= Duration::from_millis(stall_watch) {
                stall_at.2 = true;
                stall_left -= 1;
                warn!("stall watch: no flip for {} ms after flip {f} (DS_STALL_WATCH); our threads:\n{}the title's threads and the queues:\n{}", stall_at.1.elapsed().as_millis(), host_thread_stacks(), thread_summary_ex(true));
            }
        }
        if boot_watch > 0 && start.elapsed() >= Duration::from_secs(boot_watch) {
            if gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed) == 0 && gpu::exec::enabled() {
                warn!("boot watch: no frame flipped {boot_watch} s after start (DS_BOOT_WATCH); guest thread stacks:\n{}", thread_summary_ex(true));
            }
            boot_watch = 0;
        }
        if ticks % 8 == 0 && exception::break_stats_enabled() {
            exception::dump_break_stats();
        }
        if ticks % 4 == 0 {
            titlemem::tick(start.elapsed().as_secs());
        }
        crate::log::try_flush();
        if let Some((path, offset)) = control.as_mut() {
            control::poll_file(path, offset);
        }
        if gpu::window::CLOSED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("window closed by user");
            quit::wait_for_saves();
            shutdown(0);
        }
        if quit::REQUESTED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("quit: the session ends (the player's Exit Game)");
            quit::wait_for_saves();
            shutdown(0);
        }
        if let Some(s) = cfg.seconds {
            if start.elapsed().saturating_sub(slept) >= Duration::from_secs(s) {
                info!("time limit of {s}s reached; {}", stacks_bounded());
                // (A self-play stage that ran out of time did not play to its end.)
                if cfg.prepare_play.is_some() {
                    error!("prepare-play: the stage did not end within its time limit of {s} s");
                    shutdown(prepplay::EXIT_FAILED);
                }
                shutdown(0);
            }
        }
    }
}
