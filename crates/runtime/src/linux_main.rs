// Linux startup for the shared loader, HLE and renderer. SDL stays on the main thread.
static PATHS: std::sync::OnceLock<dsconfig::paths::Paths> = std::sync::OnceLock::new();
pub fn paths() -> &'static dsconfig::paths::Paths { PATHS.get().expect("paths initialized") }

static RUN_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
pub fn run_dir() -> Option<&'static std::path::Path> { RUN_DIR.get().map(|p| p.as_path()) }

fn utc_stamp() -> String { dsconfig::utc_stamp() }

const EXIT_CPU: u32 = 8;
fn player_error(message: &str) { eprintln!("{message}"); }
fn shutdown(code: i32) -> ! {
    // (The player's quit, or the game's own end: no compile under way counts as interrupted, also
    // if something below does not return.)
    platform::signals::end_compiles(0);
    crate::bench::save_on_exit();
    control::rpc::stop();
    gpu::framegen::stop_presenter();
    platform::present_timing::end("exit");
    hle::libs::videoout::wait_shots();
    platform::stalls::flush();
    info!("{}", platform::sparse::status());
    hle::libs::savedata::flush_on_exit();
    gpu::shutdown();
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    {
        gpu::backend::metal::log_status("exit");
        gpu::backend::metal::flush_archive();
    }
    #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
    {
        gpu::pcache::clear_crash_suspects();
        gpu::precompile::exact_flush();
        gpu::trcache::flush();
        #[cfg(gpu_vulkan)]
        gpu::hal::gfx_replay::flush();
        if let Some(dir) = run_dir() { let _ = std::fs::write(dir.join("pipeline-reuse.json"), gpu::pcache::reuse_report().to_string()); }
    }
    // (Every build's: the notes for later runs handed to the thread that writes them.)
    gpu::aside::flush_at_end();
    info!("Linux shutdown complete: status {code}; process-lifetime workers end together");
    log::flush();
    // Guest, Vulkan and SDL workers have process lifetime. libc exit runs DSO finalizers
    // concurrently with those workers (the relay faulted on a worker during that teardown).
    // Do not unload their code/data underneath them. Persist explicitly above, then exit_group.
    pgo_write();
    unsafe { libc::_exit(code) }
}

/// A profile-instrumented build (`-Cprofile-generate` with `--cfg prism5_pgo_gen`,
/// scripts/pgo-linux.sh) writes its counters here: `_exit` skips the profile runtime's exit hook.
fn pgo_write() {
    #[cfg(prism5_pgo_gen)]
    unsafe {
        unsafe extern "C" {
            fn __llvm_profile_write_file() -> i32;
        }
        let r = __llvm_profile_write_file();
        info!("profile counters written (status {r})");
        log::flush();
    }
}

fn fatal_exit(code: u32, why: &str) -> ! {
    // (Our own decision to end: the compiles under way did nothing wrong.)
    platform::signals::end_compiles(0);
    fatal_end(code, why)
}

/// `fatal_exit` with the compiles under way left as interrupted.
fn fatal_end(code: u32, why: &str) -> ! {
    error!("{why}; exit {code:#x}");
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    gpu::backend::metal::log_status("fatal exit");
    crate::bench::save_on_exit();
    gpu::aside::flush(std::time::Duration::from_millis(200));
    log::flush();
    unsafe { libc::_exit((code & 255) as i32) };
}

/// `DS_THP_DISABLE=1`: 1 when transparent huge pages were turned off for the process, 2 when
/// the kernel refused.
static THP_DISABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The kernel's page migration and compaction counters (`/proc/vmstat`) and free memory, for
/// the heartbeat: threads that wait on a page being migrated stall behind the mmap lock.
fn vmstat_line() -> Option<String> {
    let v = std::fs::read_to_string("/proc/vmstat").ok()?;
    let get = |k: &str| v.lines().find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix(' ')).and_then(|n| n.trim().parse::<u64>().ok())).unwrap_or(0);
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = |k: &str| m.lines().find_map(|l| l.strip_prefix(k).map(|r| r.trim().trim_end_matches(" kB").trim().parse::<u64>().unwrap_or(0))).unwrap_or(0);
    Some(format!("compact_stall={} compact_daemon_migrate_scanned={} pgmigrate_success={} pgmigrate_fail={} thp_fault_alloc={} thp_collapse_alloc={} mem_free_mib={} mem_available_mib={}",
        get("compact_stall"), get("compact_daemon_migrate_scanned"), get("pgmigrate_success"), get("pgmigrate_fail"), get("thp_fault_alloc"), get("thp_collapse_alloc"), kb("MemFree:") / 1024, kb("MemAvailable:") / 1024))
}

/// The host heap (`heap::linux`: glibc's, or mimalloc with `DS_ALLOC=mimalloc`), with the blocks
/// `DS_HEAP_SITES` tracks noted.
#[cfg(target_os = "linux")]
struct Counted;

#[cfg(target_os = "linux")]
unsafe impl std::alloc::GlobalAlloc for Counted {
    #[inline]
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { crate::heap::linux::alloc(l) };
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_alloc(p, l.size());
        }
        p
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { crate::heap::linux::alloc_zeroed(l) };
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_alloc(p, l.size());
        }
        p
    }
    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_free(p, l.size());
        }
        unsafe { crate::heap::linux::dealloc(p, l) }
    }
    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        if heapsites::tracked_at(p, l.size()) {
            heapsites::note_free(p, l.size());
        }
        let q = unsafe { crate::heap::linux::realloc(p, l, n) };
        if heapsites::tracked_at(q, n) {
            heapsites::note_alloc(q, n);
        }
        q
    }
}

#[cfg(target_os = "linux")]
#[global_allocator]
static ALLOCATOR: Counted = Counted;

fn main() {
    if let Some(code) = gpu::precompile::shared::cli() { std::process::exit(code); }
    // DS_BACKEND: checked here, before any guest initialization; the native backend is opened
    // once the Vulkan device exists (`gpu::backend::native::select`), before the title's GPU work.
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    if let Some(v) = std::env::var("DS_BACKEND").ok().filter(|v| !matches!(v.as_str(), "metal" | "auto")) {
        eprintln!("invalid DS_BACKEND={v}, expected metal or auto");
        std::process::exit(1);
    }
    #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
    if let Some(v) = std::env::var("DS_BACKEND").ok().filter(|v| !matches!(v.as_str(), "vulkan" | "native" | "auto")) {
        eprintln!("invalid DS_BACKEND={v}, expected vulkan, native or auto");
        std::process::exit(1);
    }
    // Before any thread is pinned: the process's CPUs (`os::launch_cpu_mask`).
    crate::platform::os::launch_cpu_mask();
    // `DS_THP_DISABLE=1`: no transparent huge pages for this process, so khugepaged does not
    // collapse (migrate) the title's pages under it while it runs (threads then wait on the
    // pages' migration entries behind the mmap lock).
    if std::env::var("DS_THP_DISABLE").as_deref() == Ok("1") {
        let r = crate::platform::sys::disable_transparent_huge_pages();
        THP_DISABLED.store(if r == 0 { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
    }
    // `DS_WATCH=<hex address>,...` (diagnosis): write watchpoints every thread inherits, so
    // armed before any is started; each hit's thread and frames go to the crash report file
    // and stderr (`DS_WATCH_RW=1`: reads too).
    if let Ok(v) = std::env::var("DS_WATCH") {
        let addrs: Vec<u64> = v.split(',').filter_map(|t| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok()).map(|a| a & !7).collect();
        match crate::platform::signals::arm_watch(&addrs, if std::env::var("DS_WATCH_RW").as_deref() == Ok("1") { crate::platform::signals::WatchOn::ReadWrite } else { crate::platform::signals::WatchOn::Write }) {
            Ok(n) => eprintln!("DS_WATCH: {n} watchpoints armed"),
            Err(e) => eprintln!("DS_WATCH: {e}"),
        }
    }
    if let Err(e) = run() {
        eprintln!("Linux bootstrap: {e}");
        log::flush();
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    use std::os::fd::AsRawFd;
    use std::path::PathBuf;
    let diagnostics = apply_diagnostics();
    let mut args = std::env::args_os().skip(1);
    let mut app = std::env::var_os("DS_GAME_DIR").map(PathBuf::from);
    let mut scatter_check = None;
    let mut load_only = false;
    let mut headless = false;
    let mut offscreen = false;
    let mut run_seconds = None;
    let mut platform_check = false;
    let mut audio_check = false;
    let mut write_watch_check = false;
    let mut relay = false;
    let mut relay_continue = false;
    let mut precompile = None;
    let mut compile_bench: Option<Vec<String>> = None;
    let mut run_dispatch: Option<PathBuf> = None;
    let mut conformance = false;
    let mut translation_corpus: Option<PathBuf> = None;
    let mut prebuild = None;
    let mut e2_spec: Option<(PathBuf, u32)> = None;
    let mut bvh_check = None;
    let mut dispatch_bench = false;
    let mut session_purpose = None;
    let mut prepare = None;
    let mut prepare_seconds = None;
    let mut prepare_stage = None;
    let mut prepare_root = None;
    let mut prepare_threads = 4usize;
    let mut prepare_chunk = None;
    let mut prepare_tour = false;
    let mut progress = None;
    let mut pb_check = None;
    let mut control_file: Option<PathBuf> = None;
    let mut rpc_path = std::env::var_os("DS_LINUX_RPC").filter(|v| !v.is_empty()).map(PathBuf::from);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--scatter-check") => scatter_check = Some((PathBuf::from(args.next().ok_or("--scatter-check needs a fixture directory")?), PathBuf::from(args.next().ok_or("--scatter-check needs an output directory")?))),
            Some("--session-purpose") => {
                let value = args.next().ok_or("--session-purpose needs player, diagnosis or benchmark")?;
                session_purpose = Some(session::Purpose::parse(value.to_str().ok_or("invalid session purpose")?)?);
            }
            Some("--app") => app = Some(PathBuf::from(args.next().ok_or("--app needs a game folder")?)),
            Some("--precompile-all") => precompile = Some(args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<u32>().ok())).filter(|&n| n > 0 && n <= 64).ok_or("--precompile-all needs 1..64 compiler threads")?),
            Some("--compile-bench") => {
                let mut v = Vec::new();
                for _ in 0..2 {
                    v.push(args.next().and_then(|s| s.to_str().map(str::to_string)).ok_or("--compile-bench needs <min instructions> <max programs>")?);
                }
                compile_bench = Some(v);
            }
            Some("--conformance") => conformance = true,
            Some("--translation-corpus") => translation_corpus = Some(PathBuf::from(args.next().ok_or("--translation-corpus needs an output file")?)),
            Some(mode @ ("--prebuild-translations" | "--prebuild-gfx-pipelines")) => {
                if prebuild.is_some() {
                    return Err("choose one prebuild mode".into());
                }
                let workers = args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<usize>().ok()))
                    .filter(|n| (1..=8).contains(n)).ok_or_else(|| format!("{mode} needs 1..8 workers"))?;
                prebuild = Some((mode.to_owned(), workers));
            }
            Some("--e2-spec") => {
                let p = PathBuf::from(args.next().ok_or("--e2-spec needs a spec file")?);
                let n = args.next().and_then(|x| x.to_str().and_then(|s| s.parse().ok())).ok_or("--e2-spec <spec> <reps>")?;
                e2_spec = Some((p, n));
            }
            Some("--dispatch-bench") => dispatch_bench = true,
            Some("--bvh-check") => bvh_check = Some(args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<u32>().ok())).filter(|&n| n > 0 && n <= 10_000).ok_or("--bvh-check needs 1..10000 rounds")?),
            Some("--run-dispatch") => run_dispatch = Some(PathBuf::from(args.next().ok_or("--run-dispatch needs a request directory")?)),
            Some("--prepare-shaders") => prepare = Some(args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<u32>().ok())).filter(|&n| n > 0 && n <= 64).ok_or("--prepare-shaders needs 1..64 compiler threads")?),
            Some("--prepare-seconds") => prepare_seconds = Some(args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<u64>().ok())).filter(|&n| n > 0 && n <= 86400).ok_or("--prepare-seconds needs 1..86400")?),
            Some("--prepare-play") => prepare_stage = Some(args.next().and_then(|s| s.to_str().and_then(prepplay::Stage::parse)).ok_or("--prepare-play needs newgame or tour")?),
            Some("--prepare-tour") => prepare_tour = true,
            Some("--prepare-root") => prepare_root = Some(PathBuf::from(args.next().ok_or("--prepare-root needs a directory")?)),
            Some("--prepare-threads") => prepare_threads = args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<usize>().ok())).filter(|&n| n > 0 && n <= 64).ok_or("--prepare-threads needs 1..64")?,
            Some("--prepare-chunk") => {
                let t = args.next().ok_or("--prepare-chunk needs i/n")?.to_string_lossy().into_owned();
                let (i, n) = t.split_once('/').ok_or("--prepare-chunk needs i/n")?;
                let (i, n) = (i.parse::<usize>().map_err(|e| e.to_string())?, n.parse::<usize>().map_err(|e| e.to_string())?);
                if i == 0 || i > n || n > 64 { return Err("invalid preparation chunk".into()); }
                prepare_chunk = Some((i, n));
            }
            Some("--progress") => progress = Some(PathBuf::from(args.next().ok_or("--progress needs a file")?)),
            Some("--pb-check") => {
                let p = args.next().ok_or("--pb-check needs write/read/probe")?.to_string_lossy().into_owned();
                if !["write", "read", "probe"].contains(&p.as_str()) { return Err("--pb-check needs write/read/probe".into()); }
                pb_check = Some(p);
            }
            Some("--control") => control_file = Some(PathBuf::from(args.next().ok_or("--control needs a file")?)),
            Some("--rpc") => rpc_path = Some(PathBuf::from(args.next().ok_or("--rpc needs a socket path")?)),
            Some("--relay-newgame") => relay = true,
            Some("--relay-continue") => { relay = true; relay_continue = true; },
            Some("--headless") => headless = true,
            Some("--offscreen") => offscreen = true,
            Some("--run-seconds") => {
                let value = args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<u64>().ok())).filter(|&n| n > 0 && n <= 3600).ok_or("--run-seconds needs 1..3600")?;
                run_seconds = Some(value);
            }
            Some("--platform-check") => platform_check = true,
            Some("--audio-check") => audio_check = true,
            Some("--write-watch-check") => write_watch_check = true,
            Some("--load-only") => load_only = true,
            Some("--help" | "-h") => {
                println!("prism5 --app <game-folder> [--offscreen | --headless] [--load-only]\n--session-purpose player|diagnosis|benchmark selects whether tool hooks may be installed (default player).\n--offscreen renders and captures game flips without a visible window, swapchain or audio.\n--headless disables GPU execution and audio. Set DSPORT_HOME outside the game tree.\n--run-seconds N bounds execution; --relay-newgame enables isolated self-play; --relay-continue loads its existing saves.\n--prepare-shaders N compiles every shader the translation store knows on N threads (resumable; status in <root>/status.txt).\n--prepare-tour adds the isolated new game and the full level tour (games whose profile has one).\n--prepare-seconds N bounds that invocation (default 14400); --prepare-root DIR keeps its state (default <cache>/prepare/linux-full); rerun to resume interrupted work.\n--pb-check write|read|probe checks cross-process pipeline store reuse.\n--precompile-all N compiles known shader specs without self-play.\n--prebuild-translations N initializes the GPU profile and fills the disk translation cache from recorded compute variants between runs.\n--prebuild-gfx-pipelines N fills only the captured graphics pipelines between runs.\n--compile-bench MIN MAX times the learned compute programs\' translations and pipeline compiles (DS_CB_* switches).\n--run-dispatch DIR runs single compute dispatches through the GPU path from request files in DIR (external conformance suites; gpu::rundispatch).\n--conformance runs PriSm5's conformance cases (rdna::conformance) on the GPU.\n--translation-corpus FILE translates every learned shader spec afresh and writes their SPIR-V hashes, sorted (the reorganisation's golden check).\n--bvh-check N compares ray tests by the card's instruction, in arithmetic and interpreted, N rounds of random rays (rdna::conformance::rays).\n--platform-check tests a hidden SDL/Vulkan surface; --audio-check queues silence.\n--write-watch-check exercises exact CPU dirty tracking without a GPU.\n--scatter-check <local-fixture> <output-dir> runs only the isolated fog shader diagnostic.\n--control <file> runs the control lines appended to the file; --rpc <socket> (or DS_LINUX_RPC) serves them and queries as JSON-RPC 2.0 (docs/linux-control.md).");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {}", arg.to_string_lossy())),
        }
    }
    // Hitch diagnostics can run during mapping/unmapping even in CPU-only modes.
    // Publish the clock before any mapping, signal service or GPU worker exists.
    hle::kernel::time::init();
    // Isolated piece kernels need only a device, with no game source or guest startup.
    #[cfg(gpu_vulkan)]
    if dispatch_bench && std::env::var("DS_PIECE_RACE").ok().as_deref() == Some("1") {
        let dir = std::env::current_dir().map_err(|e| e.to_string())?;
        RUN_DIR.set(dir.clone()).ok();
        log::init(&dir.join("piece-race.log")).map_err(|e| e.to_string())?;
        shutdown(gpu::dispbench::run());
    }
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    if prepare.is_some() || prepare_stage.is_some() || precompile.is_some() || platform_check
        || scatter_check.is_some() || pb_check.is_some() || run_dispatch.is_some() || conformance
        || e2_spec.is_some() || dispatch_bench || bvh_check.is_some() || compile_bench.is_some()
        || translation_corpus.is_some() || prebuild.is_some()
    {
        return Err("Metal startup refused 1 Vulkan-only diagnostic or preparation request".into());
    }
    if let Some((mode, _)) = &prebuild
        && (headless || load_only || relay || precompile.is_some() || pb_check.is_some()
        || compile_bench.is_some() || run_dispatch.is_some() || conformance || e2_spec.is_some() || bvh_check.is_some()
        || dispatch_bench || translation_corpus.is_some() || prepare.is_some() || prepare_stage.is_some()
        || scatter_check.is_some() || platform_check || audio_check || write_watch_check || run_seconds.is_some()
        || control_file.is_some())
    {
        return Err(format!("{mode} requires the GPU and runs alone with --app"));
    }
    if let Some(threads) = prepare {
        if headless || load_only || relay || precompile.is_some() || platform_check || audio_check || write_watch_check || scatter_check.is_some() || run_seconds.is_some() || prepare_stage.is_some() || pb_check.is_some() {
            return Err("--prepare-shaders accepts --app and optional --offscreen only; its children have built-in deadlines".into());
        }
        if progress.is_some() || prepare_chunk.is_some() { return Err("--prepare-shaders writes its own progress (<root>/status.txt)".into()); }
        let code = platform::prepare::run(&app.ok_or("--app <game-folder> is required")?, threads, prepare_seconds.unwrap_or(14400), prepare_root.as_deref(), prepare_tour)?;
        std::process::exit(code);
    }
    if prepare_seconds.is_some() || prepare_tour { return Err("--prepare-seconds and --prepare-tour require --prepare-shaders".into()); }
    // (`--progress` goes with the preparation's children: `--prepare-play` and `--precompile-all`.)
    if prepare_stage.is_none() && (prepare_root.is_some() || prepare_chunk.is_some() || (progress.is_some() && precompile.is_none())) { return Err("internal preparation arguments require --prepare-play".into()); }
    if prepare_stage.is_some() && (headless || load_only || relay || precompile.is_some() || pb_check.is_some() || !offscreen) { return Err("--prepare-play needs its isolated --offscreen child".into()); }
    session::init(session::Purpose::for_run(session_purpose, prepare_stage.is_some() || relay)?);
    if let Some((input, output)) = scatter_check {
        if let Some(app) = &app {
            let game = dsconfig::game::check(app).map_err(|e| e.to_string())?;
            platform::files::protect_game(&game.app).map_err(|e| e.to_string())?;
        }
        #[cfg(gpu_vulkan)]
        gpu::scatter_check::run(&input, &output)?;
        #[cfg(gpu_metal)]
        let _ = (input, output);
        #[cfg(gpu_metal)]
        return Err("--scatter-check is a Vulkan driver test".into());
        #[cfg(gpu_vulkan)]
        return Ok(());
    }
    if platform_check {
        let mut frontend = platform::frontend::Frontend::new(true)?;
        println!("SDL hidden window and Vulkan surface created");
        println!("SDL/Vulkan surface supports: {:?}", frontend.present_devices()?);
        frontend.poll();
        return Ok(());
    }
    if write_watch_check { platform::write_watch::check()?; return Ok(()); }
    if audio_check { audio::smoke_test()?; println!("SDL audio silence queue consumed"); return Ok(()); }
    if precompile.is_some() && (headless || load_only || relay) { return Err("--precompile-all requires the GPU and cannot be combined with --headless, --load-only or --relay-newgame".into()); }
    if compile_bench.is_some() && (headless || load_only || relay || precompile.is_some()) { return Err("--compile-bench requires the GPU and runs alone".into()); }
    if (run_dispatch.is_some() || conformance || bvh_check.is_some() || dispatch_bench) && (headless || load_only || relay || precompile.is_some() || compile_bench.is_some()) { return Err("--run-dispatch, --conformance, --bvh-check and --dispatch-bench require the GPU and run alone".into()); }
    if translation_corpus.is_some() && (headless || load_only || relay || precompile.is_some() || pb_check.is_some() || compile_bench.is_some() || run_dispatch.is_some() || conformance || e2_spec.is_some() || bvh_check.is_some() || dispatch_bench) { return Err("--translation-corpus requires the GPU and runs alone".into()); }
    if e2_spec.is_some() && (headless || load_only || relay || precompile.is_some() || pb_check.is_some() || compile_bench.is_some() || run_dispatch.is_some() || conformance || translation_corpus.is_some() || bvh_check.is_some() || dispatch_bench) {
        return Err("--e2-spec requires the GPU and runs alone".into());
    }
    if precompile.is_some() || pb_check.is_some() || compile_bench.is_some() || run_dispatch.is_some() || conformance || e2_spec.is_some() || bvh_check.is_some() || dispatch_bench || translation_corpus.is_some() || prebuild.is_some() { offscreen = true; }
    if offscreen && headless { return Err("--offscreen and --headless are mutually exclusive".into()); }
    if offscreen { unsafe { std::env::set_var("DS_LINUX_HIDDEN", "1"); } }
    if relay {
        if run_seconds.is_none() { return Err("--relay-newgame/--relay-continue requires --run-seconds".into()); }
        // Before any worker starts. Reuse the Windows self-play's title text and name hook.
        unsafe { std::env::set_var("DS_TEXT_HOOK", "86d2ee:r13+8*:r13+10*"); std::env::set_var("DS_IME_TEXT", "PriSm5"); }
        input::SYSTEM_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let app = app.ok_or("--app <game-folder> is required")?;
    let game = dsconfig::game::check(&app).map_err(|e| e.to_string())?;
    platform::files::protect_game(&game.app).map_err(|e| e.to_string())?;
    game::set(game.source.clone());
    info!("game: {} {} {}", game.id, game.version, game.name.as_deref().unwrap_or("(no name in param.json)"));
    // The title pack's settings (`env.defaults`), where the environment doesn't give them: before
    // anything reads them (guest memory's placement reads `DS_SHARED_TAIL` at its first map).
    // SAFETY: as the settings below, at start, before the threads that read them.
    for (k, v) in unsafe { game::apply_pack_defaults(&game.id) } {
        info!("{}: {k}={v} (title pack)", game.id);
    }
    game::set_profile(game.profile);
    crate::startprogress::start();
    // Threads that decompress one large read (2 MiB or more) of a `.zar` game. With one, Galactic
    // Racer loaded ~6 s slower from its archive than from its folder (2026-12-17); four read an
    // archive five times as fast. `DS_ZAR_THREADS=1`: as before. A `.pkg` game's Kraken blocks
    // take the same setting (`dsconfig::zar::set_threads` reaches packages already open).
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    dsconfig::zar::set_threads(std::env::var("DS_ZAR_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or((cores / 4).clamp(1, 4)));
    let paths = PATHS.get_or_init(dsconfig::paths::Paths::current);
    let cache = platform::files::output_path(&paths.cache, &[&game.app]).map_err(|e| e.to_string())?;
    let user = platform::files::output_path(&paths.user, &[&game.app]).map_err(|e| e.to_string())?;
    let shader_path = std::env::var_os("DS_LINUX_SHADER_CACHE").map(PathBuf::from).unwrap_or_else(|| paths.shaders());
    let shaders = platform::files::output_path(&shader_path, &[&game.app]).map_err(|e| e.to_string())?;
    for output in [&cache, &user, &shaders] { platform::files::validate_output_tree(output).map_err(|e| e.to_string())?; }
    platform::files::configure_driver_cache(&cache)?;
    for key in ["DS_SPV_DUMP", "DS_DUMP_DIR"] {
        if let Some(value) = std::env::var_os(key) {
            let path = std::path::absolute(value).map_err(|e| e.to_string())?;
            platform::files::validate_output_tree(&path).map_err(|e| format!("{key}: {e}"))?;
        }
    }
    if prepare_stage.is_some() {
        platform::prepare::validate_child(prepare_root.as_deref().ok_or("missing --prepare-root")?, paths)?;
    }
    // (Older runs pruned first: their count, and their interval screenshots' size.)
    crate::runs::prune(&cache.join("linux-runs"), paths.logs_kept());
    crate::runs::prune_shots(&cache.join("linux-runs"), crate::runs::shot_budget());
    let run_dir = cache.join("linux-runs").join(format!("{}-{}", dsconfig::utc_stamp(), std::process::id()));
    let run_dir = platform::files::output_path(&run_dir, &[&game.app]).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&run_dir).map_err(|e| e.to_string())?;
    // Environment-backed setup must precede log::init, which starts a flush thread.
    if std::env::var_os("DS_SECTIONS").is_none() { unsafe { std::env::set_var("DS_SECTIONS", "1"); } }
    if headless || load_only { unsafe { std::env::set_var("DS_GPU", "0"); } }
    else { gpu::exec::default_on(); }
    audio::SPATIAL.store(0, std::sync::atomic::Ordering::Relaxed);
    // (`DS_OFFSCREEN_SOUND=1`: a run without a window has sound too, to be recorded from the sound server.)
    let sound = !headless && !load_only && (!offscreen || std::env::var("DS_OFFSCREEN_SOUND").ok().as_deref() == Some("1"));
    audio::SILENT.store(!sound, std::sync::atomic::Ordering::Relaxed);
    if let Some(stage) = prepare_stage {
        let root = prepare_root.as_ref().unwrap();
        let name = if stage == prepplay::Stage::NewGame { "newgame".into() } else { format!("tour-{}", prepare_chunk.ok_or("tour needs --prepare-chunk")?.0) };
        let expected = root.join(format!("{name}.progress"));
        if progress.as_ref() != Some(&expected) { return Err("preparation progress must stay in its owned directory".into()); }
        prepplay::setup_linux(stage, paths, &shaders, expected, prepare_threads, prepare_chunk)?;
    }
    log::init(&run_dir.join("prism5.log")).map_err(|e| e.to_string())?;
    RUN_DIR.set(run_dir.clone()).ok();
    std::fs::write(cache.join("active-pid"), format!("{}\n", std::process::id())).map_err(|e| e.to_string())?;
    log::set_thread_name("linux-bootstrap");
    heapsites::start();
    // `DS_TRACE_HLE=1` (diagnosis): every HLE call logged with its arguments (and the log at the
    // debug level), as the Windows build's trace flag; `DS_LENIENT_IMPORTS=1`: an unimplemented
    // import returns 0 with a warning instead of ending the run (bring-up of a new title).
    // `DS_TRACE_HLE=<name>,<name>...`: only the calls whose names contain one of them (case
    // ignored), at the info level (a wait or a submission among the title's other calls).
    match std::env::var("DS_TRACE_HLE").ok().as_deref() {
        Some("1") => {
            log::LEVEL.store(log::Level::Debug as u8, std::sync::atomic::Ordering::Relaxed);
            log::TRACE_HLE.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Some(v) if !v.is_empty() && v != "0" => {
            hle::set_trace_filter(v);
            log::TRACE_HLE.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        _ => {}
    }
    if std::env::var("DS_LENIENT_IMPORTS").ok().as_deref() == Some("1") {
        hle::LENIENT_IMPORTS.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    info!("PriSm5 Linux native bootstrap; game {} {}; read-only {}", game.id, game.version, game.app.display());
    info!("output: {}; user data: {}", run_dir.display(), user.display());
    for note in dsconfig::paths::migrations() { info!("data folder: {note}"); }
    raise_open_file_limit();
    info!("Linux shared renderer: offscreen={offscreen} headless={headless} load_only={load_only}");
    std::panic::set_hook(Box::new(|p| {
        eprintln!("FATAL Linux runtime panic: {p}\n{}", std::backtrace::Backtrace::force_capture());
        platform::signals::end_compiles(0);
        // A panic in the fault service must not strand a faulting guest forever.
        unsafe { libc::_exit(101) };
    }));
    if !diagnostics.is_empty() { info!("diagnostics.txt: {}", diagnostics.join(", ")); }
    let hash = dsconfig::game::executable_hash(&game).map_err(|e| e.to_string())?;
    info!("decrypted eboot SHA-256 {hash}; tested fingerprint match {}", game.profile.is_some_and(|p| hash == p.tested_eboot));
    cpucheck::check();
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    gpu::backend::metal::install(&game.id)?;
    mem::reserve_guest_range()?;
    // (Linux's own host heap; macOS keeps the system's, GH-39.)
    #[cfg(target_os = "linux")]
    {
        crate::heap::linux::start_after_reserve();
        info!("host heap: {}", crate::heap::linux::name());
    }
    // (Spans of the guest range the host refused, macOS's own reservation: entered as taken.)
    mem::note_host_holes();
    gpu::resident::init_linux_faults();
    hosted::init();
    tls::init_slot()?;
    let crash = std::fs::OpenOptions::new().create(true).append(true).open(run_dir.join("crash.log")).map_err(|e| e.to_string())?;
    let _signal_stack = platform::signals::SignalStack::new().map_err(|e| e.to_string())?;
    platform::signals::install(crash.as_raw_fd()).map_err(|e| e.to_string())?;
    let runtime = paths.runtime();
    for name in ["temp0", "data", "download0", "devlog", "devlog/logs"] {
        platform::files::output_path(&runtime.join(name), &[&game.app]).map_err(|e| e.to_string())?;
    }
    boot::mount_filesystems(&game.source, &runtime);
    let trophies = platform::files::output_path(&user.join("achievements.json"), &[&game.app]).map_err(|e| e.to_string())?;
    achievements::init(&game.source, trophies, "en-GB");
    input::init(&paths.controls_file());
    display::init(paths.display_file());
    if sound {
        if let Err(e) = audio::initialize() { warn!("audio initialization: {e}; paced null output will be used"); }
    }

    gpu::precompile::shared::loading::configure(&game.id, &game.version);
    pcsettings::init(paths.settings_file(), false);
    crate::gpu::window::placement::set_file(paths.settings_file().with_file_name("window.txt"));
    if let Some((mode, workers)) = prebuild {
        gpu::precompile::set_store(shaders.join("shader-specs.txt"));
        let status = if mode == "--prebuild-translations" {
            gpu::precompile::prebuild_translations(shaders.join("translations"), workers)
        } else {
            #[cfg(gpu_vulkan)]
            { gpu::precompile::prebuild_graphics(&shaders, workers) }
            #[cfg(not(gpu_vulkan))]
            { Err(format!("{mode} needs the Vulkan backend")) }
        }?;
        shutdown(status);
    }
    hle::libs::savedata::init(pcsettings::saves::start(paths, &game.id));

    if pb_check.as_deref() == Some("probe") { gpu::pcache::set_read_only(); }
    gpu::pcache::set_dir(shaders.join("pipelines"));
    gpu::trcache::set_dir(shaders.join("translations"));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    crate::native::set_cache_dir(shaders.join("code").join(&game.id));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    crate::native::set_title(&game.id);
    gpu::precompile::set_store(shaders.join("shader-specs.txt"));
    // `--translation-corpus <file>` (ARCH-SPEC M0): every learned spec translated afresh, before
    // anything starts making pipelines ahead.
    #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
    {
    if let Some(out) = &translation_corpus {
        crate::gpu::hal::init()?;
        shutdown(gpu::precompile::translation_corpus(out));
    }
    gpu::precompile::translate_ahead();
    gpu::precompile::pipelines_ahead();
    gpu::capture::init_from_env();
    info!("Linux whole-run recording: {}", gpu::par::whole_run());
    info!("Linux recording quick wins: tsc={} static_bind={}", gpu::record_opts::tsc(), gpu::record_opts::static_bind());
    if offscreen { gpu::tune::set("headless_present", 0); }
    if (headless || load_only) && std::env::var("DS_BACKEND").ok().as_deref() == Some("native") {
        eprintln!("DS_BACKEND=native: needs the GPU (not --headless or a load-only run)");
        std::process::exit(3);
    }
    if !headless && !load_only {
        // SDL instance extensions and surfaces must be obtained on this thread, before HLE
        // workers can initialize Vulkan. Offscreen flips use the same GPU image readback as
        // Windows captures; they never acquire a hidden Wayland swapchain image.
        crate::gpu::hal::init()?;
        #[cfg(target_os = "linux")]
        crate::native_vm::init();
        let backend = std::env::var("DS_BACKEND").ok();
        let harness = run_dispatch.is_some() || conformance || e2_spec.is_some() || compile_bench.is_some() || pb_check.is_some();
        if harness && backend.as_deref() == Some("native") {
            // (These run through the Vulkan executor directly; the native harness is `--e2-spec`
            // with DS_E2_NATIVE=1.)
            eprintln!("DS_BACKEND=native: not for --run-dispatch, --conformance, --e2-spec, --compile-bench or the pipeline check");
            std::process::exit(3);
        }
        #[cfg(target_os = "linux")]
        if !harness {
            crate::gpu::backend::native::select(backend.as_deref());
        }
        start_freeze_watch();
        if !offscreen { gpu::present::init("PriSm5 - Demon's Souls")?; }
        else {
            #[cfg(gpu_vulkan)]
            {
            let c = gpu::vk::ctx();
            // Exercise the real SDL surface without creating/acquiring a swapchain. Hidden
            // Wayland windows may never receive the configure event required for acquisition.
            unsafe {
                let surface = gpu::window::surface(c, 0, 0)?;
                let supported = c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface);
                c.surface_i.destroy_surface(surface, None);
                info!("offscreen SDL surface: selected queue presentation support {supported:?}");
            }
            }
            info!("offscreen rendering: swapchain disabled; DS_SCREENSHOT captures guest flips");
        }
        gpu::particles::start(game.source.clone());
        gpu::start_profiler();
    }
    }
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    if !headless && !load_only {
        gpu::backend::metal::window()?;
        info!("Metal startup: skipped Vulkan initialization, precompile, capture, particles and profiler (5 subsystems)");
        start_freeze_watch();
    }
    if let Some(phase) = pb_check { shutdown(gpu::pcache::pb_check(&phase)); }
    // `--compile-bench <min instructions> <max programs>` (`gpu::compbench::run`, with its
    // `DS_CB_*` switches): the learned compute programs' translations and pipeline compiles, timed.
    if let Some(a) = &compile_bench {
        let code = gpu::compbench::run(a, &game.source);
        shutdown(code);
    }
    // `--run-dispatch <dir>` (`gpu::rundispatch`): single compute dispatches through the whole
    // GPU path, served from request files (conformance tests).
    if let Some(dir) = &run_dispatch {
        shutdown(gpu::rundispatch::run(dir));
    }
    if conformance {
        shutdown(gpu::rundispatch::conformance());
    }
    if let Some((p, n)) = &e2_spec {
        shutdown(gpu::rundispatch::e2_spec(p, *n));
    }
    #[cfg(gpu_vulkan)]
    if dispatch_bench {
        shutdown(gpu::dispbench::run());
    }
    #[cfg(not(gpu_vulkan))]
    if dispatch_bench {
        return Err("--dispatch-bench needs the Vulkan build".into());
    }
    if let Some(rounds) = bvh_check {
        shutdown(gpu::rundispatch::bvh_check(rounds));
    }
    if let Some(threads) = precompile {
        gpu::pcache::background_process();
        let code = gpu::compbench::precompile_all(&game.source, threads as usize, progress.as_deref(), Some(&shaders.join("prepared.txt")));
        shutdown(code);
    }
    #[cfg(gpu_vulkan)]
    #[cfg(gpu_vulkan)]
    if !headless && !load_only && !relay
        && let Err(e) = gpu::hal::gfx_replay::enable(&shaders)
    {
        warn!("graphics replay capture: {e}");
    }
    let load = |name: &str, main: bool| {
        let rel = game::join(&game.code_dir, name);
        let bytes = game.source.read(&rel).map_err(|e| e.to_string())?;
        loader::load_bytes(bytes, &game.app.join(&rel), main)
    };
    let eboot = load("eboot.bin", true)?;
    let mut libs = Vec::new();
    for name in &game.modules {
        libs.push(load(&format!("sce_module/{name}"), false)?);
    }
    platform::signals::modules(loader::MODULES.read().iter().map(|m| (m.base, m.base + m.size, m.name.clone())).collect());
    for m in std::iter::once(&eboot).chain(libs.iter()) {
        let stats = loader::relocate(m)?;
        info!("{}: linked {stats:?}", m.name);
        let patched = loader::finalize(m)?;
        loader::report_patch(m, &patched);
        if !patched.fs_unknown.is_empty() {
            return Err(format!("{} has {} unpatched FS instructions; refusing execution with host FS active", m.name, patched.fs_unknown.len()));
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        crate::native::bind_hle();
        crate::native::bind_host(hle::kernel::misc::rtld_exit_fn());
    }
    let unresolved = hle::UNRESOLVED.read();
    let mut imports: Vec<_> = unresolved.iter().map(|u| format!("{} [{}] imported by {}", hle::describe_nid(&u.nid), u.lib, u.importer)).collect();
    imports.sort();
    std::fs::write(run_dir.join("unresolved.txt"), imports.join("\n") + "\n").map_err(|e| e.to_string())?;
    info!("load/link/patch complete; {} distinct unresolved function imports", imports.len());
    // `DS_TRAP=<module>+<hex offset>,...` (bring-up diagnosis): a one-shot trap at each code
    // address ("eboot" for the executable), its registers and frames reported when hit.
    if let Ok(v) = std::env::var("DS_TRAP") {
        let mods = loader::MODULES.read();
        let at: Vec<u64> = v.split(',').filter_map(|t| {
            let (m, off) = t.trim().split_once('+')?;
            let off = u64::from_str_radix(off.trim_start_matches("0x"), 16).ok()?;
            let base = mods.iter().find(|x| (m == "eboot" && x.is_main) || x.name == m || x.file_name == m)?.base;
            Some(base + off)
        }).collect();
        drop(mods);
        info!("DS_TRAP: {} of {} traps armed", platform::signals::arm_traps(&at), at.len());
    }
    drop(unresolved);
    log::flush();
    if load_only { log::flush(); return Ok(()); }
    // `DS_MEM_POLL` (diagnosis): the range is watched from boot, not only from an `atprobe`.
    #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
    gpu::exec::start_mem_poll();
    if let Some(path) = &rpc_path {
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        let path = platform::files::output_path(&path, &[&game.app]).map_err(|e| format!("--rpc: {e}"))?;
        control::rpc::start(&path)?;
    }
    let mut control_file = control_file.map(|p| (p, 0u64));
    if let Some((p, _)) = &control_file { info!("control file: {}", p.display()); }
    if prepare_stage.is_some() { prepplay::start(); }
    #[cfg(target_os = "linux")]
    searchers::start();
    if relay { prepplay::start_relay(relay_continue)?; }
    if !headless {
        heapsites::start_trim();
        std::thread::Builder::new().name("linux-gpu-diagnostics".into()).spawn(|| {
            log::set_thread_name("linux-gpu-diagnostics");
            loop {
                std::thread::sleep(std::time::Duration::from_secs(15));
                if let Some(l) = session_stalled() { warn!("{l}"); }
                info!("Linux GPU snapshot:\n{}\n{}\n{}\n{}\n{}", gpu::status_ex(false), gpu::track::status(), gpu::resident::status(), gpu::fe2::status(), gpu::present::stats_line());
                info!("{}", gpu::resident::linux_fault_timing());
                #[cfg(gpu_vulkan)]
                if let Some(l) = gpu::vk::combined_line() { info!("{l}"); }
                if hosted::on() { info!("{}", hosted::status()); }
                info!("{}", platform::write_watch::status());
                info!("image views clamped to their T# MIN_LOD: {}", gpu::images::VIEW_MIN_LOD_VIEWS.load(std::sync::atomic::Ordering::Relaxed));
                info!("{}", gpu::shaders::atomic64_status());
                info!("{}", platform::sparse::status());
                info!("{}", audio::status());
                info!("{}", hle::libs::audio2::status());
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                {
                    let n = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
                    info!("translated code: {} accesses faulted on their alignment ({} of them atomics); {} accesses patched to reach relocated memory", n(&recomp::rt::UNALIGNED[0]), n(&recomp::rt::UNALIGNED[1]), n(&recomp::rt::RELOCATED_ACCESSES[0]));
                }
                info!("attachment metadata rebindings: {}", gpu::images::METADATA_REBINDS.load(std::sync::atomic::Ordering::Relaxed));
            }
        }).map_err(|e| e.to_string())?;
    }
    let (stack, name, priority) = boot::read_proc_param(&eboot);
    let stack = stack.max(16 << 20);
    let guest = thread::new_thread(&name, eboot.entry, 0, stack, priority);
    // A guarded stack below 1 TiB (`thread::spawn_guest`); guest fibers use their own guarded
    // alternate stacks.
    let finished = thread::spawn_guest(&name, stack as usize, Box::new(move || {
        thread::enter(guest);
        log::set_thread_name("guest-main");
        hle::kernel::modules::mark_started(eboot.handle);
        for m in loader::init_order(&eboot, &libs).into_iter().map(|i| &libs[i]) {
            if hle::kernel::modules::mark_started(m.handle) && let Some(init) = m.init {
                info!("entering module {} at {}", m.name, loader::describe_addr(init));
                let result = thread::run_entry(guest, init, 0, 0);
                info!("{} init returned {result:#x}", m.name);
            }
        }
        let params = mem::MEM.lock().alloc_internal(mem::PAGE, mem::PROT_CPU_READ | mem::PROT_CPU_WRITE, "entry parameters").expect("entry parameters");
        unsafe {
            *(::platform::guestspace::host(params as u64) as *mut u32) = 1;
            *(::platform::guestspace::host(((params + 8)) as u64) as *mut u64) = params + 64;
            std::ptr::copy_nonoverlapping(c"eboot.bin".as_ptr(), ::platform::guestspace::host(((params + 64)) as u64) as *mut _, 10);
        }
        // {argc, argv[0], argv[1] = NULL}: argv starts at params + 8.
        hle::kernel::misc::set_args(params + 8);
        info!("entering eboot at {}", loader::describe_addr(eboot.entry));
        let result = thread::run_entry(guest, eboot.entry, params, hle::kernel::misc::rtld_exit_fn());
        info!("eboot returned {result:#x}");
    })).map_err(|e| e.to_string())?;
    let started = std::time::Instant::now();
    let mut reported = 0;
    let mut watch_second = u64::MAX;
    let heartbeat_period = if platform::write_watch::play_telemetry() { 1 } else { 5 };
    let close_via_window = relay && std::env::var("DS_RELAY_CLOSE_WINDOW").ok().as_deref() == Some("1");
    let mut close_requested = false;
    let relay_stop = std::env::var_os("DS_RELAY_STOP_FILE").map(PathBuf::from);
    // A file `cpu-profile-now` in the run directory profiles gpu-gfx for the number of seconds
    // it holds (default 10): the self-time profile (`gpu::cpu_profile`) and, with
    // DS_PROFILE_GPU=1, the sampled profile report, written as `trigger-N-*`.
    let mut cpu_window: Option<(std::time::Instant, u64, u32)> = None;
    let mut cpu_draining: Option<(u64, u32)> = None;
    let mut cpu_windows = 0u32;
    // (From here a SIGTERM is the player's quit: `quit::REQUESTED`, looked at below.)
    platform::signals::main_loop_runs();
    while !finished.load(std::sync::atomic::Ordering::Acquire) {
        session_step(0);
        if let Some(dir) = crate::run_dir() {
            let trigger = dir.join("cpu-profile-now");
            if cpu_window.is_none() && cpu_draining.is_none() && trigger.exists() {
                let secs = std::fs::read_to_string(&trigger).ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(10).clamp(1, 120);
                let _ = std::fs::remove_file(&trigger);
                gpu::reset_profile();
                match gpu::cpu_profile::start() {
                    Ok(()) => {
                        cpu_windows += 1;
                        info!("cpu profile window {cpu_windows}: {secs}s from flip {}", gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
                        cpu_window = Some((std::time::Instant::now() + std::time::Duration::from_secs(secs), gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed), cpu_windows));
                    }
                    Err(e) => warn!("cpu profile window: {e}"),
                }
            }
            if let Some((end, first, n)) = cpu_window {
                if std::time::Instant::now() >= end {
                    gpu::cpu_profile::stop();
                    let flips = gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(first);
                    let _ = std::fs::write(dir.join(format!("trigger-{n}-profile-report.txt")), gpu::profile_report());
                    cpu_window = None;
                    cpu_draining = Some((flips, n));
                }
            }
            if let Some((flips, n)) = cpu_draining {
                if !gpu::cpu_profile::pending() {
                    let _ = std::fs::write(dir.join(format!("trigger-{n}-waits.txt")), gpu::cpu_profile::take_waits(flips));
                    match gpu::cpu_profile::write(&format!("trigger-{n}"), flips) {
                        Ok(()) => info!("cpu profile window {n}: {flips} flips written"),
                        Err(e) => warn!("cpu profile window {n}: {e}"),
                    }
                    cpu_draining = None;
                }
            }
        }
        let seconds = started.elapsed().as_secs();
        if seconds != watch_second {
            watch_second = seconds;
            crate::gtawatch::tick();
            #[cfg(all(target_os = "linux", gpu_vulkan))]
            gpu::vk::clocks::follow();
        }
        if seconds / heartbeat_period > reported {
            reported = seconds / heartbeat_period;
            use std::sync::atomic::Ordering::Relaxed;
            let [upload_bytes, writeback_bytes, upload_runs] = gpu::fe2::traffic_counters();
            let [uffd_takes, uffd_scans, uffd_pages, uffd_ns, _, uffd_errors, _] = platform::write_watch::counters();
            let [dirty_pages, unarmable_pages] = gpu::resident::dirty_counters();
            let [kernel_read_shorts, kernel_read_eof, kernel_read_errors] = mem::KERNEL_READ_STATUS.each_ref().map(|v| v.load(Relaxed));
            info!("Linux heartbeat: {seconds}s flips={} submits={} draws={} dispatches={} recovered_faults={} direct_faults={} kernel_io_retries={} kernel_read_shorts={kernel_read_shorts} kernel_read_eof={kernel_read_eof} kernel_read_errors={kernel_read_errors} upload_bytes={upload_bytes} writeback_bytes={writeback_bytes} upload_runs={upload_runs} dirty_pages={dirty_pages} unarmable_pages={unarmable_pages} uffd_takes={uffd_takes} uffd_scans={uffd_scans} uffd_pages={uffd_pages} uffd_ns={uffd_ns} uffd_errors={uffd_errors} mapping_waits={} mapping_wait_us={} reader_waits={} reader_wait_us={}",
                gpu::FRAMES.load(Relaxed), gpu::SUBMITS.load(Relaxed), gpu::cp::DRAWS.load(Relaxed), gpu::cp::DISPATCHES.load(Relaxed),
                platform::signals::RECOVERED.load(Relaxed), platform::signals::DIRECT.load(Relaxed), mem::KERNEL_IO[1].load(Relaxed), gpu::resident::ARM_WAITS_ALL[0].load(std::sync::atomic::Ordering::Relaxed), gpu::resident::ARM_WAITS_ALL[1].load(std::sync::atomic::Ordering::Relaxed), mem::GUEST_READER_WAITS[0].load(Relaxed), mem::GUEST_READER_WAITS[1].load(Relaxed));
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            gpu::backend::metal::log_status("work status");
            // The player's position (the gameplay camera's copy, while it takes stick input
            // freely), to place each stretch of the play on the map.
            if let Some(v) = crate::hle::iostat::heartbeat() { info!("Linux file reads: {seconds}s {v}"); }
            if let Some(v) = vmstat_line() { info!("Linux vmstat: {seconds}s {v} thp_disabled={}", THP_DISABLED.load(Relaxed)); }
            if let Some([x, y, z]) = crate::camhook::player_pos() { info!("Linux position: {seconds}s at {x:.1} {y:.1} {z:.1}"); }
            if platform::write_watch::play_telemetry() {
                let [fg_packets, fg_real_shown, fg_generated_shown, fg_repeats, fg_drops, fg_copy_ns, fg_age_ns] = gpu::framegen::adaptive_counters();
                info!("Linux adaptive: {seconds}s fg_packets={fg_packets} fg_real_shown={fg_real_shown} fg_generated_shown={fg_generated_shown} fg_repeats={fg_repeats} fg_drops={fg_drops} fg_copy_ns={fg_copy_ns} fg_age_ns={fg_age_ns}");
                info!("Linux play: {seconds}s {}", play_counters().iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" "));
            }
            // (Interval screenshots, only where asked for: `runs::interval_seconds`. ~18 MB each at 4K; the run directory's screenshots are diagnosis, cleaned up.)
            // (The vertex outlier census drains at presents; offscreen runs have none.)
            if offscreen && gpu::shaders::vs_outlier().is_some() {
                gpu::exec::outlier_note(crate::log::elapsed_ms(), gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
            }
            // `DS_NAN_CENSUS_SECONDS=65,75`: a NaN census at each of those seconds.
            static CENSUS_AT: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
            if CENSUS_AT.get_or_init(|| std::env::var("DS_NAN_CENSUS_SECONDS").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()).contains(&seconds) {
                gpu::images::request_nan_census();
            }
            static SHOT_SECONDS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
            let every = SHOT_SECONDS.get_or_init(|| {
                let var = |name| std::env::var(name).ok();
                crate::runs::interval_seconds(var("DS_LINUX_INTERVAL_SHOTS").as_deref(), var("DS_LINUX_SHOT_SECONDS").as_deref())
            });
            if let Some(every) = every.filter(|n| !headless && seconds % n == 0) {
                session_step(1);
                let mut shot = hle::libs::videoout::SHOT_REQUEST.lock();
                if shot.is_none() { *shot = Some(format!("elapsed-{seconds:04}s")); }
                // (This run's own shots: the newest `SHOTS_PER_RUN`.)
                if let (Some(dir), Some(old)) = (crate::run_dir(), seconds.checked_sub(every * crate::runs::SHOTS_PER_RUN)) {
                    let _ = std::fs::remove_file(dir.join(format!("elapsed-{old:04}s.png")));
                }
            }
        }
        if relay {
            let result = prepplay::RELAY_RESULT.load(std::sync::atomic::Ordering::Acquire);
            if result >= 0 {
                if result == 0 && close_via_window {
                    if !close_requested {
                        info!("relay requesting SDL window-close event after successful gameplay");
                        gpu::window::request_close()?;
                        close_requested = true;
                    }
                } else { shutdown(result); }
            }
        }
        if relay_stop.as_ref().is_some_and(|p| p.is_file()) {
            info!("relay thermal/cancellation stop requested; flushing completed saves");
            shutdown(75);
        }
        session_step(2);
        if let Some((path, offset)) = control_file.as_mut() { control::poll_file(path, offset); }
        control::rpc::poll();
        if run_seconds.is_some_and(|limit| seconds >= limit) {
            info!("bounded Linux run finished after {seconds}s; waiting for frame PNG writers");
            hle::libs::videoout::wait_shots();
            shutdown(0);
        }
        session_step(3);
        if !headless && !gpu::window::poll() { info!("SDL window-close received; flushing completed saves"); gpu::window::return_to_launcher(); quit::wait_for_saves(); shutdown(0); }
        if quit::REQUESTED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("quit: the session ends (the player's Exit Game)");
            if !headless { gpu::window::return_to_launcher(); }
            quit::wait_for_saves();
            shutdown(0);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    if thread::guest_thread_panicked(&finished) { return Err("guest thread panicked".into()); }
    shutdown(0)
}

/// Where the session's loop (heartbeats, pictures, control, window events) is, and since when
/// (milliseconds of the log's clock): the game plays on when it stalls, and nothing else tells.
static SESSION_STEP: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn session_step(step: u64) {
    SESSION_STEP[0].store(step, std::sync::atomic::Ordering::Relaxed);
    SESSION_STEP[1].store(log::elapsed_ms() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// The session's loop has been in one step for ten seconds or more: which.
fn session_stalled() -> Option<String> {
    let [step, since] = SESSION_STEP.each_ref().map(|v| v.load(std::sync::atomic::Ordering::Relaxed));
    let ms = (log::elapsed_ms() as u64).saturating_sub(since);
    let what = ["heartbeat and statistics", "a picture's request", "control commands", "window events"].get(step as usize)?;
    (since != 0 && ms >= 10_000).then(|| format!("the session's loop (heartbeats, pictures, control) has been in {what} for {} s", ms / 1000))
}

/// The "Linux play:" heartbeat's counters, cumulative (the RPC server's `status` too).
pub fn play_counters() -> Vec<(&'static str, u64)> {
    let [fg_generated, fg_dispatches, fg_ns, fg_pace_ns, fg_retired, fg_pool_deferred, fg_failed] = gpu::framegen::telemetry();
    let [pb_hits, pb_refused, pb_missing, pb_source_calls, pb_source_ns, pb_active] = gpu::pcache::play_counters();
    let [ww_samples, ww_mapping_ns, ww_lock_ns, ww_work_ns, ww_regions, ww_journal, ww_writers] = platform::write_watch::detail();
    let [texture_zero_parts, texture_missing_parts, texture_gpu_upload_bytes, texture_upload_ns, texture_remaps] = gpu::images::play_counters();
    let rs = gpu::resident::REMAP_STATS.each_ref().map(|v| v.load(std::sync::atomic::Ordering::Relaxed));
    let aw = gpu::resident::ARM_WAITS.each_ref().map(|v| v.load(std::sync::atomic::Ordering::Relaxed));
    vec![("fg_generated", fg_generated), ("fg_dispatches", fg_dispatches), ("fg_ns", fg_ns), ("fg_pace_ns", fg_pace_ns), ("fg_retired", fg_retired),
        ("fg_pool_deferred", fg_pool_deferred), ("fg_failed", fg_failed), ("pb_hits", pb_hits), ("pb_refused", pb_refused), ("pb_missing", pb_missing),
        ("pb_source_calls", pb_source_calls), ("pb_source_ns", pb_source_ns), ("pb_active", pb_active), ("ww_samples", ww_samples),
        ("ww_mapping_ns", ww_mapping_ns), ("ww_lock_ns", ww_lock_ns), ("ww_work_ns", ww_work_ns), ("ww_regions", ww_regions), ("ww_journal", ww_journal),
        ("ww_writers", ww_writers), ("texture_zero_parts", texture_zero_parts), ("texture_missing_parts", texture_missing_parts),
        ("texture_gpu_upload_bytes", texture_gpu_upload_bytes), ("texture_upload_ns", texture_upload_ns), ("texture_remaps", texture_remaps),
        ("remaps", rs[0]), ("remap_held_us", rs[1]), ("remap_wait_us", rs[2]), ("remap_max_us", rs[3]),
        ("arm_waits", aw[0]), ("arm_wait_us", aw[1]), ("arm_wait_max_us", aw[2]),
        ("arm_waits_all", gpu::resident::ARM_WAITS_ALL[0].load(std::sync::atomic::Ordering::Relaxed)),
        ("arm_wait_all_us", gpu::resident::ARM_WAITS_ALL[1].load(std::sync::atomic::Ordering::Relaxed))]
}

/// A few of the "Linux heartbeat:" counters (the RPC server's `status`).
pub fn heartbeat_counters() -> Vec<(&'static str, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    vec![("flips", gpu::FRAMES.load(Relaxed)), ("submits", gpu::SUBMITS.load(Relaxed)), ("draws", gpu::cp::DRAWS.load(Relaxed)),
        ("dispatches", gpu::cp::DISPATCHES.load(Relaxed)), ("recovered_faults", platform::signals::RECOVERED.load(Relaxed)),
        ("direct_faults", platform::signals::DIRECT.load(Relaxed))]
}

pub const EXIT_DEVICE_LOST:u32=5;
pub const EXIT_NO_GPU:u32=11;
pub const EXIT_MEMORY:u32=7;
pub fn keep_run(reason:&str){warn!("retaining Linux run diagnostics: {reason}");}
pub fn no_gpu_exit(reason:&str)->!{fatal_exit(EXIT_NO_GPU,reason)}
/// SDL Ctrl+F10: keep the window responsive while gathering thread evidence.
pub(crate) fn stacks_hotkey() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    static BUSY: AtomicBool = AtomicBool::new(false);
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    if BUSY.swap(true, Ordering::SeqCst) { return; }
    let spawned = std::thread::Builder::new().name("stacks-hotkey".into()).spawn(|| {
        let result = (|| -> std::io::Result<()> {
            let root = run_dir().ok_or_else(|| std::io::Error::other("no run directory"))?;
            let dir = root.join(format!("threads-{}", SERIAL.fetch_add(1, Ordering::Relaxed)));
            std::fs::create_dir_all(&dir)?;
            platform::hang::dump(&dir, "Ctrl+F10 thread report")?;
            info!("Ctrl+F10: thread waits, stack samples and mappings in {}", dir.display());
            Ok(())
        })();
        if let Err(e) = result { warn!("Ctrl+F10 thread report: {e}"); }
        BUSY.store(false, Ordering::SeqCst);
    });
    if spawned.is_err() { BUSY.store(false, Ordering::SeqCst); }
}

/// Freezes caught as they happen: no flip for FREEZE_SECS once flips have begun (a 92 s one in
/// play on 2026-12-01, the graphics CP inside one page check, with nothing to say where) writes
/// the Ctrl+F10 thread report, at most FREEZE_REPORTS a session, one a freeze
/// (`DS_FREEZE_REPORT=0`: never).
fn start_freeze_watch() {
    const FREEZE_SECS: u64 = 8;
    const FREEZE_REPORTS: u32 = 3;
    if std::env::var("DS_FREEZE_REPORT").ok().as_deref() == Some("0") { return; }
    let _ = std::thread::Builder::new().name("freeze-watch".into()).spawn(|| {
        use std::sync::atomic::Ordering;
        let (mut last, mut since, mut reported, mut made) = (0u64, std::time::Instant::now(), false, 0u32);
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let f = gpu::FRAMES.load(Ordering::Relaxed);
            if f != last { (last, since, reported) = (f, std::time::Instant::now(), false); continue; }
            if f < 100 || reported || made >= FREEZE_REPORTS || since.elapsed().as_secs() < FREEZE_SECS { continue; }
            reported = true;
            made += 1;
            let Some(root) = run_dir() else { continue };
            let dir = root.join(format!("freeze-{f}"));
            if std::fs::create_dir_all(&dir).is_err() { continue; }
            warn!("no flip for {} s after flip {f}: thread report in {}", since.elapsed().as_secs(), dir.display());
            // (On macOS there is no /proc: the thread report fails, and these lines are the report.)
            if let Err(e) = platform::hang::dump(&dir, "freeze: no flip") { warn!("freeze report: {e}"); }
            // macOS: every thread's host stack (guest code included) from the system's sampler,
            // into the freeze directory (`/proc` is not there for the thread report).
            #[cfg(target_os = "macos")]
            {
                let out = dir.join("sample.txt");
                match std::process::Command::new("/usr/bin/sample").arg(std::process::id().to_string()).arg("2").arg("-mayDie").arg("-file").arg(&out).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn() {
                    Ok(mut child) => {
                        info!("freeze report: sampling every thread's stack into {}", out.display());
                        let _ = std::thread::Builder::new().name("freeze-sample".into()).spawn(move || child.wait());
                    }
                    Err(e) => warn!("freeze report: no stack sample ({e})"),
                }
            }
            let vblank = hle::libs::videoout::vblank_state();
            let guests = control::thread_summary();
            let queues = gpu::status();
            info!("{vblank}");
            info!("guest threads at the freeze:\n{guests}");
            info!("gpu queues at the freeze:\n{queues}");
            // (The report's own file too: the log lines are the only copy otherwise.)
            let _ = std::fs::write(dir.join("freeze-report.txt"), format!("{vblank}\nguest threads at the freeze:\n{guests}\ngpu queues at the freeze:\n{queues}"));
        }
    });
}

pub fn hung(why:&str,code:i32)->!{
    if let Some(dir) = run_dir() {
        if let Err(e) = platform::hang::dump(dir, why) { eprintln!("hang evidence: {e}"); }
    }
    gpu::pcache::clear_crash_suspects_keep_inflight();
    // (A compile that does not return is one way to hang: those under way count.)
    fatal_end(code as u32,why)
}

#[cfg(test)]
mod linux_shutdown_tests {
    #[test]
    fn process_lifetime_workers_skip_dso_teardown() {
        if std::env::var_os("PRISM5_SHUTDOWN_TEST").is_some() {
            extern "C" fn unsafe_teardown() { unsafe { libc::_exit(99) } }
            assert_eq!(unsafe { libc::atexit(unsafe_teardown) }, 0);
            std::thread::spawn(|| loop { std::thread::park(); });
            super::shutdown(0);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "linux_shutdown_tests::process_lifetime_workers_skip_dso_teardown", "--nocapture"])
            .env("PRISM5_SHUTDOWN_TEST", "1").output().unwrap();
        assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    }
}

/// The open-file limit raised to 65,536 (or the hard limit) when it is lower: a safeguard beside
/// keeping the count low (APR's host files are capped, `hle::libs::ampr::OPEN_MAX`). The shell
/// default on macOS is 256. (macOS stdio cannot use descriptors past 32,767 whatever the limit.)
fn raise_open_file_limit() {
    const WANT: libc::rlim_t = 65_536;
    let mut r = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) } != 0 {
        return;
    }
    let want = WANT.min(r.rlim_max);
    if r.rlim_cur < want {
        let was = r.rlim_cur;
        r.rlim_cur = want;
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &r) } == 0 {
            info!("open-file limit raised from {was} to {want}");
        } else {
            warn!("open-file limit: {was}, not raised to {want} ({})", std::io::Error::last_os_error());
        }
    }
}

/// Host descriptors open in this process (`fds` control command).
pub(crate) fn host_fd_count() -> Option<usize> {
    std::fs::read_dir("/dev/fd").ok().map(|d| d.count())
}
