//! The development control channel (`--control <file>` on Windows and Linux, and the Linux RPC
//! server's commands, `control::rpc`): one text line a command, run on the supervising thread.

use crate::{audio, camhook, cullread, dispmode, displayclock, engine, exception, gamestep, gpu, hle, input, log, mem, pcsettings, thread, uistate};
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(unix)]
pub mod rpc;

/// Development control channel (`--control <file>`): executes complete lines
/// appended to the file since the last poll.
///   press <buttons> [hold]   e.g. `press down`, `press cross 10`, `press ls_up+r1 30`; the hold
///                            is in flips (default 6), or wall-clock with a suffix: `4s`, `300ms`
///   key <input> [ms]         hold a key of the keyboard layout (controls.txt names:
///                            `key W 1000`; default 200 ms)
///   stick l|r <x> <y> [ms]   hold a stick at a tilt (-128..127 from the centre; default 1000 ms)
///   swipe <x> <y> <x2> <y2> [<x3> <y3> …] [ms]   draw a finger along a path on the touch pad (1920x943; default 500 ms, then 100 ms on the last point)
///   find32 <hex u32>|<lo>-<hi>  guest addresses (4-byte aligned) holding a 32-bit value (first 64)
///   fscan start|changed|same|floats [+|-|=|*]  search the title's flexible memory for a value by
///                            how it changes (pages, then f32 values; see `fscan`)
///   fmat                     yaw-only rotation matrices in the title's flexible memory (see `fmat`)
///   cam                      the gameplay camera's controllers (`camhook`), with
///                            DS_CAMDEBUG=1 also its rigs
///   pcset <setting> <value>  a PC setting (`Setting_PC_...`) as if changed in the SETTINGS screen
///   convars                  the PC settings' title console variables and their values
///   convar <name> <value>    one of them set (`title`: the title's own again; tests)
///   shot <name>              screenshot of the next presented flip -> <name>.png (the run directory)
///   burst <name> <n> [x y w h] [half]  shots of the next n flips, each one (cropped, at half size) -> <name>_NNN.png
///   dump                     dump all GPU images at the next flip
///   aliases                  direct memory mapped at more than one guest address (`mem::alias_census`)
///   trace                    log every draw/dispatch of an upcoming flip (FRAME lines)
///   loglevel trace|debug|info  change logging at run time (trace = every HLE call)
///   textreset                log text-hook strings again (`DS_TEXT_HOOK`)
///   mem <addr> <len>         write guest memory (hex) to mem-<addr>.bin in the run directory
///   emucheck <cs,..>[:<n>]   interpreter check of the next dispatches of those shaders (`off`)
///   find <hex u64>|<lo>-<hi> guest addresses (8-byte aligned) holding that value (or a value
///                            in [lo, hi), listed) (first 64)
///   watch <slot> <addr>|off [w|rw] [len] [all|guest]  hardware watchpoint (DR0-3) at run time
///   findstr <text>           guest addresses holding that ASCII text (first 64)
///   poke <addr> <u64> [<mask>]  write guest memory (experiments; logged)
///   note <text>              log the text (a marker for scripted runs)
///   quit                     orderly shutdown
pub fn poll_file(path: &Path, offset: &mut u64) {
    use std::io::{Read, Seek, SeekFrom};
    // Lines the title's automation asked for first (`INJECTED`).
    let mut buf: String = std::mem::take(&mut *INJECTED.lock()).into_iter().map(|l| l + "\n").collect();
    if let Ok(mut f) = std::fs::File::open(path) {
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < *offset {
            *offset = 0; // truncated: start over
        }
        let mut file = String::new();
        if len > *offset && f.seek(SeekFrom::Start(*offset)).is_ok() && f.read_to_string(&mut file).is_ok() {
            if let Some(end) = file.rfind('\n') {
                *offset += end as u64 + 1;
                buf.push_str(&file[..=end]);
            }
        }
    }
    if buf.is_empty() {
        return;
    }
    for line in buf.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let _ = run_line(line);
    }
}

/// One control line run on this thread, its outcome logged (`control: '<line>' at flip <n>`, or a
/// warning with the error). Returns the lines the command logged on this thread meanwhile (its
/// report), with the error if it failed. (`quit` does not return.)
pub fn run_line(line: &str) -> Result<Vec<String>, (String, Vec<String>)> {
    let flip = gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let (result, logged) = crate::log::capture(|| dispatch(line, flip));
    match result {
        Ok(()) => {
            info!("control: '{line}' at flip {flip}");
            Ok(logged)
        }
        Err(e) => {
            warn!("control: '{line}': {e}");
            Err((e, logged))
        }
    }
}

/// The command names `dispatch` knows (the RPC server's methods, `docs/linux-control.md`).
#[cfg_attr(not(unix), allow(dead_code))]
pub const COMMANDS: &[&str] = &[
    "press", "gamestep", "walktest", "itemcensus", "turntest", "pcset", "rsize", "uielems", "uinodes", "uistack",
    "convars", "convar", "bench", "shot", "framewatch", "burst", "dump", "aliases", "breaklog", "loglevel", "ime", "overlay", "eqbias", "find", "fmat", "note", "camdump",
    "cam", "wshot", "window", "fscan", "find32", "scan32", "stick", "poke", "findstr", "key", "watch",
    "watchwrites", "emucheck", "probe", "treecheck", "csdump", "skipcs", "skipvs", "vsdump", "psdump", "vslist", "capture", "gpucapture", "textreset", "engine", "profile", "replay", "timeline", "labels",
    "stacks", "cpusample", "status", "waits", "iostat", "wbs", "ptaudit", "cardmem", "decalwait", "maskwait", "c4", "armbehind", "c4arm", "c5", "wbb", "audio",
    "findsize", "setsize", "frametimes", "gputimes", "peek", "mem", "fillimg", "upscaler", "upjitter", "mfxflags", "mfxsharpen", "tsrswap", "wsinfo", "wstrim", "pcstate", "devicelost", "taadump", "imgpng",
    "imgprobe", "skiprw", "memsave", "atprobe", "atlasprobe", "metamap", "metadrop", "imgstat", "tune", "tiny", "texcheck", "reupload", "clearimg",
    "vmas", "memscan", "panel", "fds", "peek", "quit",
];

/// `n` bytes of this process's own memory at `a` that is not the title's (a title thread's
/// stack, which is an allocation of ours); None: not all of it is there.
fn host_bytes(a: u64, n: usize) -> Option<Vec<u8>> {
    let mut b = vec![0u8; n];
    (unsafe { ::platform::sys::read_memory(a, b.as_mut_ptr().cast(), n) } == n as isize).then_some(b)
}

/// `memsave`: guest memory [a, a+n) to the run directory, 64 KiB at a time (holes in the file where
/// nothing is mapped).
fn save_memory(a: u64, n: u64) -> Result<(), String> {
    use std::io::{Seek, Write};
    // (The title maps in 16 KiB pages: a larger step would drop the mapped part of a step with a hole.)
    const STEP: u64 = 16 << 10;
    let dir = crate::run_dir().ok_or("no run directory")?;
    let path = dir.join(format!("mem-{a:x}.bin"));
    let mut out = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&path).map_err(|e| e.to_string())?);
    let (mut at, mut holes) = (a, 0);
    let end = a.checked_add(n).ok_or("the range wraps")?;
    while at < end {
        let k = STEP.min(end - at);
        if gpu::cp::guest_readable(at, k) {
            let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(at) as *const u8, k as usize) };
            out.write_all(bytes).map_err(|e| e.to_string())?;
        } else if let Some(bytes) = host_bytes(at, k as usize) {
            out.write_all(&bytes).map_err(|e| e.to_string())?;
        } else {
            holes += k;
            out.seek(std::io::SeekFrom::Current(k as i64)).map_err(|e| e.to_string())?;
        }
        at += k;
    }
    out.flush().map_err(|e| e.to_string())?;
    out.get_ref().set_len(n).map_err(|e| e.to_string())?;
    info!("memsave: {a:#x}+{n:#x} saved, {holes:#x} of it not mapped");
    Ok(())
}

fn dispatch(line: &str, flip: u64) -> Result<(), String> {
    let mut parts = line.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    {
        let result = match cmd {
            "press" => {
                let names = parts.next().unwrap_or("");
                match parts.next() {
                    Some(h) if h.ends_with("ms") => match h.trim_end_matches("ms").parse::<u64>() {
                        Ok(ms) => input::press_for(names, Duration::from_millis(ms)),
                        Err(_) => Err(format!("bad hold '{h}'")),
                    },
                    Some(h) if h.ends_with('s') => match h.trim_end_matches('s').parse::<f64>() {
                        Ok(s) if s > 0.0 && s < 3600.0 => input::press_for(names, Duration::from_secs_f64(s)),
                        _ => Err(format!("bad hold '{h}'")),
                    },
                    h => input::press_now(names, h.and_then(|h| h.parse().ok()).unwrap_or(6)),
                }
            }
            "gamestep" => {
                // `gamestep`: the title's frame steps since the last report (game time against
                // real time); `gamestep log <n>`: the last n, one a line.
                match (parts.next(), parts.next().and_then(|v| v.parse::<usize>().ok())) {
                    (Some("log"), n) => info!("gamestep log:\n{}", gamestep::log(n.unwrap_or(120))),
                    (Some("pair"), n) => gamestep::pair_log(n.unwrap_or(60) as u32),
                    (Some("dump"), n) => info!("{}", gamestep::dump(n.unwrap_or(2000))),
                    _ => info!("{}", gamestep::report()),
                }
                Ok(())
            }
            "walktest" => {
                // `walktest <x> <y> <ms> [name]`: the left stick held at a tilt, the player's
                // speed over the hold's steady part logged (`gamestep::walktest`).
                let x = parts.next().and_then(|v| v.parse::<i32>().ok());
                let y = parts.next().and_then(|v| v.parse::<i32>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok());
                match (x, y, ms) {
                    (Some(x), Some(y), Some(ms)) if (1000..=60_000).contains(&ms) => {
                        gamestep::walktest(x, y, ms, parts.next().unwrap_or("-").to_string());
                        Ok(())
                    }
                    _ => Err("usage: walktest <x> <y> <ms 1000..60000> [name]".into()),
                }
            }
            "itemcensus" => {
                // `itemcensus` (`DS_ITEM_CENSUS=1`): a frame's prepared draws against the frame
                // before by content, the totals since the last report.
                info!("{}", gpu::itemcensus::report());
                Ok(())
            }
            "turntest" => {
                // `turntest <x> <ms> [name]`: the right stick held sideways, the camera's turn
                // over the hold's steady part logged (`gamestep::turntest`).
                let x = parts.next().and_then(|v| v.parse::<i32>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok());
                match (x, ms) {
                    (Some(x), Some(ms)) if (2000..=60_000).contains(&ms) => {
                        gamestep::turntest(x, ms, parts.next().unwrap_or("-").to_string());
                        Ok(())
                    }
                    _ => Err("usage: turntest <x> <ms 2000..60000> [name]".into()),
                }
            }
            "pcset" => {
                // `pcset <Setting_PC_...> <value>`: a PC setting as if changed in the menu.
                let name = parts.next().unwrap_or("");
                let value = parts.next().unwrap_or("");
                pcsettings::store::set_by_name(name, value)
            }
            "rsize" => {
                // Diagnosis: `rsize <w>x<h>` (0x0: the title's own) in a run without a window.
                let v = parts.next().unwrap_or("");
                match v.split_once(['x', 'X']).and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))) {
                    Some((w, h)) => dispmode::set_headless_size(w, h),
                    None => Err(format!("rsize: '{v}' is not <w>x<h>")),
                }
            }
            "uielems" => {
                // Diagnosis: `uielems <tag>` writes every UIElement component's first bytes.
                let tag = parts.next().unwrap_or("x");
                match crate::run_dir() {
                    Some(dir) => uistate::dump_elements(dir, tag).map(|m| info!("{m}")),
                    None => Err("no run directory".into()),
                }
            }
            "uinodes" => {
                // Diagnosis: `uinodes <tag>` writes every runtime UI node's first bytes.
                let tag = parts.next().unwrap_or("x");
                match crate::run_dir() {
                    Some(dir) => uistate::dump_nodes(dir, tag).map(|m| info!("{m}")),
                    None => Err("no run directory".into()),
                }
            }
            "uistack" => {
                // Diagnosis: the title's UI manager: the active menu stack and HUD scenes.
                info!("{}", uistate::report());
                Ok(())
            }
            "convars" => {
                crate::pcsettings::convar::report();
                Ok(())
            }
            "convar" => {
                // `convar <name> <value|title>`: one of the PC settings' title console variables.
                let name = parts.next().unwrap_or("");
                let value = parts.next().unwrap_or("");
                crate::pcsettings::convar::set_for_test(name, value)
            }
            "shot" => {
                // `shot <name> [<hex guest address>]`: the display buffer, or the image rendered there.
                let mut name: String = parts.next().unwrap_or("x").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                if let Some(at) = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
                    name = format!("{name}@{at:x}");
                }
                *hle::libs::videoout::SHOT_REQUEST.lock() = Some(name);
                Ok(())
            }
            "aliases" => {
                info!("control: {}", crate::mem::alias_census(gpu::resident::MIRROR_BASE, gpu::resident::MIRROR_END));
                Ok(())
            }
            "framewatch" => {
                // `framewatch 1|0`: the presenter's one-frame flash watch (`gpu::vk::framewatch`).
                let on = parts.next() != Some("0");
                gpu::present::watch(on);
                info!("control: frame watch {}", if on { "on" } else { "off" });
                Ok(())
            }
            "burst" => {
                let name: String = parts.next().unwrap_or("burst").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                let count = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(30).clamp(1, 600);
                let rest: Vec<&str> = parts.collect();
                let half = rest.contains(&"half");
                let nums: Vec<u32> = rest.iter().filter_map(|v| v.parse().ok()).collect();
                let crop = (nums.len() == 4).then(|| (nums[0], nums[1], nums[2], nums[3]));
                *hle::libs::videoout::BURST.lock() = Some(hle::libs::videoout::Burst { name, left: count, index: 0, crop, half });
                Ok(())
            }
            "dump" => {
                gpu::DUMP_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            #[cfg(not(windows))]
            "breaklog" => Err("logging breakpoints are Windows-only".into()),
            #[cfg(windows)]
            "breaklog" => {
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1000);
                exception::BREAK_VERBOSE.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "loglevel" => {
                let (lvl, hle) = match parts.next().unwrap_or("") {
                    "trace" => (log::Level::Debug, true),
                    "debug" => (log::Level::Debug, false),
                    "info" => (log::Level::Info, false),
                    other => {
                        warn!("control: unknown log level '{other}'");
                        (log::Level::Info, false)
                    }
                };
                log::LEVEL.store(lvl as u8, std::sync::atomic::Ordering::Relaxed);
                log::TRACE_HLE.store(hle, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "ime" => {
                // Text for a pending system IME dialog (e.g. the character name).
                let text = line.trim_start().strip_prefix("ime").unwrap_or("").trim().to_string();
                *hle::libs::ime_dialog::CONTROL_TEXT.lock() = Some(text);
                Ok(())
            }
            "fds" => {
                // Open descriptors: the host's, the guest's (those holding a host file), APR's.
                let (guest, host_files) = hle::kernel::fs::open_counts();
                #[cfg(unix)]
                let host = crate::host_fd_count().map_or("?".to_string(), |n| n.to_string());
                #[cfg(not(unix))]
                let host = "?".to_string();
                info!("fds: host {host}; guest {guest} open ({host_files} host files); {}", hle::libs::ampr::handle_status());
                Ok(())
            }
            "panel" => {
                // Tests of the Advanced Settings panel without a controller: `panel open|close|
                // toggle|up|down|left|right|apply|back|state` (`crate::panel::control`).
                crate::panel::control(parts.next().unwrap_or("state"))
            }
            "hdrmeta" => {
                // The HDR10 metadata while the calibration shows: `hdrmeta <nits>` (max, MaxCLL
                // and MaxFALL), `hdrmeta keep` (the usual values), `hdrmeta auto` (10,000 nits,
                // or DS_HDR_CAL_METADATA) (`crate::hdr::set_cal_metadata`).
                crate::hdr::set_cal_metadata(parts.next().unwrap_or("auto"))
            }
            "overlay" => {
                // Tests: `overlay test on|off` shows a sample system-dialog box over the picture.
                let on = line.split_whitespace().nth(2) != Some("off");
                crate::overlay::TEST.store(on, std::sync::atomic::Ordering::Relaxed);
                info!("overlay test: the sample box {}", if on { "shown" } else { "hidden" });
                Ok(())
            }
            "eqbias" => {
                // Diagnosis of EQUAL depth tests: `eqbias <units>|=<units>|always|write|off`.
                let v = match parts.next().unwrap_or("off") {
                    "off" => None,
                    "always" => Some(f32::INFINITY),
                    "write" => Some(f32::NEG_INFINITY),
                    x => match x.strip_prefix('=') {
                        Some(n) => n.parse::<f32>().ok().map(|n| n + gpu::exec::EQUAL_SHIFT),
                        None => x.parse().ok(),
                    },
                };
                gpu::exec::set_equal_bias(v);
                Ok(())
            }
            "find" => {
                // Debug: `find <hex u64>` or `find <hex lo>-<hex hi>`: readable
                // guest memory holding the value (or a value in [lo, hi)) at an
                // 8-byte aligned address (first 64 hits; ranges list the values).
                let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
                let arg = parts.next().unwrap_or("");
                let range = match arg.split_once('-') {
                    Some((lo, hi)) => hex(lo).zip(hex(hi)),
                    None => hex(arg).map(|v| (v, v + 1)),
                };
                match range {
                    Some((vlo, vhi)) => {
                        let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.kind != mem::VmaKind::Reserved && m.prot & 1 != 0).map(|m| (m.start, m.end(), m.name.clone())).collect();
                        let mut hits = Vec::new();
                        let t0 = Instant::now();
                        for (lo, hi, name) in &spans {
                            let mut a = (*lo + 7) & !7;
                            while a + 8 <= *hi && hits.len() < 64 {
                                let v = unsafe { *(::platform::guestspace::host(a as u64) as *const u64) };
                                if (vlo..vhi).contains(&v) {
                                    hits.push(if vhi - vlo > 1 { format!("{a:#x} ({name}) = {v:#x}") } else { format!("{a:#x} ({name})") });
                                }
                                a += 8;
                            }
                        }
                        info!("find {arg}: {} hit(s) in {} mappings ({} ms): {}", hits.len(), spans.len(), t0.elapsed().as_millis(), hits.join(", "));
                        Ok(())
                    }
                    None => Err("usage: find <hex u64> | <hex lo>-<hex hi>".into()),
                }
            }
            "fmat" => fmat(),
            "bench" => {
                if crate::bench::control(line) { Ok(()) } else { Err("usage: bench record start|go|stop".into()) }
            }
            "note" => {
                // A marker in the log for scripted runs.
                info!("control: note {}", parts.by_ref().collect::<Vec<_>>().join(" "));
                Ok(())
            }
            "camdump" => {
                // Debug (`DS_CAMDEBUG=1`): the camera rigs' controllers' fields.
                info!("camdump:
{}", camhook::dump());
                Ok(())
            }
            "cam" => {
                // Debug: the gameplay camera's controllers (`camhook`) and,
                // with DS_CAMDEBUG=1, its rigs.
                info!("cam: {}", camhook::describe());
                Ok(())
            }
            "wshot" => {
                // The next presented frame as the window shows it
                // (`window-<n>.png` in the run directory).
                gpu::present::shot_next();
                Ok(())
            }
            "window" => {
                // `window fullscreen|windowed|toggle`: what Alt+Enter does;
                // `window size <w>x<h>`: the windowed window's client size.
                let size = |v: &str| v.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))).filter(|&(w, h)| (160..=16384).contains(&w) && (90..=16384).contains(&h));
                match (parts.next(), parts.next()) {
                    (Some("fullscreen"), _) => Ok(gpu::window::set_fullscreen(Some(true))),
                    (Some("windowed"), _) => Ok(gpu::window::set_fullscreen(Some(false))),
                    (Some("toggle"), _) => Ok(gpu::window::set_fullscreen(None)),
                    (Some("exclusive"), _) => Ok(gpu::window::set_window_mode(2)),
                    // `window background` / `window foreground`: what Alt+Tab away and back does
                    // (the window's own activation messages).
                    (Some("background"), _) => Ok(gpu::window::simulate_activation(false)),
                    (Some("foreground"), _) => Ok(gpu::window::simulate_activation(true)),
                    // `window displaychange`: what a monitor's mode change sends the window.
                    (Some("displaychange"), _) => Ok(gpu::window::simulate_display_change()),
                    (Some("size"), Some(v)) if size(v).is_some() => {
                        let (w, h) = size(v).unwrap();
                        gpu::window::set_client_size(w, h);
                        Ok(())
                    }
                    _ => Err("usage: window fullscreen|exclusive|windowed|toggle|background|foreground | window size <w>x<h>".into()),
                }
            }
            "fscan" => {
                // Debug (finding a value the title keeps, e.g. the camera's
                // angles): `fscan start` hashes the pages of the title's
                // flexible memory; `fscan changed` keeps the pages that changed
                // since (intersected with earlier ones), `fscan same` drops the
                // pages that changed and copies the rest once few remain;
                // `fscan floats [+|-|=|*]` lists the copied pages' f32 values
                // that rose, fell, stayed or changed since the copy (keeping
                // those as the candidates, first 48 listed) and copies again.
                fscan(parts.next().unwrap_or(""), parts.next().unwrap_or("*"))
            }
            "find32" => {
                // Debug: `find32 <hex u32>` or `find32 <hex lo>-<hex hi>`: readable
                // guest memory holding the 32-bit value (or one in [lo, hi)) at a
                // 4-byte aligned address (first 64 hits, with the value as f32).
                let hex = |s: &str| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
                let arg = parts.next().unwrap_or("");
                let range = match arg.split_once('-') {
                    Some((lo, hi)) => hex(lo).zip(hex(hi)),
                    None => hex(arg).map(|v| (v, v.saturating_add(1))),
                };
                match range {
                    Some((vlo, vhi)) => {
                        let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.kind != mem::VmaKind::Reserved && m.prot & 1 != 0).map(|m| (m.start, m.end(), m.name.clone())).collect();
                        let mut hits = Vec::new();
                        let t0 = Instant::now();
                        for (lo, hi, name) in &spans {
                            let mut a = (*lo + 3) & !3;
                            while a + 4 <= *hi && hits.len() < 64 {
                                let v = unsafe { *(::platform::guestspace::host(a as u64) as *const u32) };
                                if (vlo..vhi).contains(&v) {
                                    hits.push(format!("{a:#x} ({name}) = {v:#x} ({})", f32::from_bits(v)));
                                }
                                a += 4;
                            }
                        }
                        info!("find32 {arg}: {} hit(s) in {} mappings ({} ms): {}", hits.len(), spans.len(), t0.elapsed().as_millis(), hits.join(", "));
                        Ok(())
                    }
                    None => Err("usage: find32 <hex u32> | <hex lo>-<hex hi>".into()),
                }
            }
            "stick" => {
                // Diagnosis: `stick l|r <x> <y> [ms]`: holds a stick at a tilt
                // (-128..127 from the centre, y down; default 1000 ms).
                let side = parts.next();
                let x = parts.next().and_then(|v| v.parse::<i32>().ok());
                let y = parts.next().and_then(|v| v.parse::<i32>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1000);
                match (side, x, y) {
                    (Some(sd @ ("l" | "r")), Some(x), Some(y)) => {
                        input::hold_stick(sd == "r", x, y, Duration::from_millis(ms));
                        Ok(())
                    }
                    _ => Err("usage: stick l|r <x> <y> [ms]".into()),
                }
            }
            "swipe" => {
                // `swipe <x> <y> <x2> <y2> [<x3> <y3> …] [ms]`: a finger along a path of points,
                // no click (in `input::TOUCH_SIZE` units: 0..1919 across, 0..942 down); an odd
                // count of numbers: the last is the time.
                let v: Vec<u64> = parts.by_ref().map_while(|v| v.parse().ok()).collect();
                let (pts, ms) = if v.len() % 2 == 1 { (&v[..v.len() - 1], v.last().copied()) } else { (&v[..], None) };
                if pts.len() < 4 || pts.len() > 2 * input::SWIPE_POINTS {
                    Err(format!("usage: swipe <x> <y> <x2> <y2> [<x3> <y3> …] [ms] (2 to {} points)", input::SWIPE_POINTS))
                } else {
                    let at = |x: u64, y: u64| (x.min(u16::MAX as u64) as u16, y.min(u16::MAX as u64) as u16);
                    let path: Vec<(u16, u16)> = pts.chunks(2).map(|c| at(c[0], c[1])).collect();
                    input::swipe(&path, Duration::from_millis(ms.unwrap_or(500)));
                    Ok(())
                }
            }
            "poke" => {
                // Experiment: `poke <hex address> <hex u64> [<hex mask>]`: writes
                // (old & !mask) | (value & mask) to the 8-byte aligned guest
                // address (mask: all bits by default); logs old and new values.
                let hex = |s: Option<&str>| s.and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (hex(parts.next()), hex(parts.next())) {
                    (Some(a), Some(v)) if a % 8 == 0 && gpu::cp::guest_readable(a, 8) => {
                        let mask = hex(parts.next()).unwrap_or(u64::MAX);
                        let p = ::platform::guestspace::host(a as u64) as *mut u64;
                        let old = unsafe { p.read_volatile() };
                        let new = (old & !mask) | (v & mask);
                        unsafe { p.write_volatile(new) };
                        info!("control: poke {a:#x}: {old:#018x} -> {new:#018x}");
                        Ok(())
                    }
                    _ => Err("usage: poke <hex 8-byte aligned address> <hex u64> [<hex mask>]".into()),
                }
            }
            #[cfg(unix)]
            "scan32" => {
                // Debug: `scan32 <word> [<word>...]`: guest memory holding that run of 32-bit words
                // (hex, `?` any, `f<value>` a float) at a 4-byte aligned address (first 64 hits).
                // Reads resident pages only, unlike `find32`: none is brought in (what was paged out is counted).
                // (Protection 2 is the console's "read and write": a title's heap may have only that.)
                let want: Option<Vec<Option<u32>>> = parts
                    .by_ref()
                    .map(|t| match t.strip_prefix('f').filter(|_| t.contains('.')) {
                        Some(v) => v.parse::<f32>().ok().map(|v| Some(v.to_bits())),
                        None if t == "?" => Some(None),
                        None => u32::from_str_radix(t.trim_start_matches("0x"), 16).ok().map(Some),
                    })
                    .collect();
                match want.filter(|w| w.first().is_some_and(|f| f.is_some())) {
                    None => Err("usage: scan32 <hex | f<value with a point> | ?>... (the first not ?)".into()),
                    Some(want) => {
                        let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.kind != mem::VmaKind::Reserved && m.prot & 3 != 0).map(|m| (m.start, m.end(), m.name.clone())).collect();
                        let (t0, page, first) = (Instant::now(), 16384u64, want[0].unwrap());
                        let (mut hits, mut read, mut out) = (Vec::new(), 0u64, 0u64);
                        let mut held = [0u8; 4];
                        for (lo, hi, name) in &spans {
                            let mut a = *lo & !(page - 1);
                            while a < *hi && hits.len() < 64 {
                                let p = ::platform::guestspace::host(a) as *const u8;
                                let known = unsafe { libc::mincore(p as *mut libc::c_void, page as usize, held.as_mut_ptr() as *mut _) } == 0;
                                if known && held[0] & 1 != 0 {
                                    read += page;
                                    let (from, to) = (a.max(*lo), (a + page).min(*hi));
                                    // (A run that crosses into the next page is not looked for.)
                                    let w = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(from) as *const u32, ((to - from) / 4) as usize) };
                                    for (k, run) in w.windows(want.len()).enumerate() {
                                        if run[0] == first && run.iter().zip(&want).all(|(x, y)| y.is_none_or(|y| y == *x)) {
                                            hits.push(format!("{:#x} ({name})", from + 4 * k as u64));
                                        }
                                    }
                                }
                                // (macOS: MINCORE_PAGED_OUT.)
                                out += if cfg!(target_os = "macos") && known && held[0] & 0x21 == 0x20 { page } else { 0 };
                                a += page;
                            }
                        }
                        info!("scan32: {} hit(s), {} MiB read, {} MiB paged out ({} ms): {}", hits.len(), read >> 20, out >> 20, t0.elapsed().as_millis(), hits.join(", "));
                        Ok(())
                    }
                }
            }
            "findstr" => {
                // Debug: `findstr <text>`: readable guest memory holding the text, one or two
                // bytes a letter (first 64 hits; the rest of the line is the text), each with
                // what follows it.
                let text = line.trim_start().strip_prefix("findstr").unwrap_or("").trim();
                if text.is_empty() {
                    Err("usage: findstr <text>".into())
                } else {
                    let wide: Vec<u8> = text.bytes().flat_map(|c| [c, 0]).collect();
                    let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.kind != mem::VmaKind::Reserved && m.prot & 1 != 0).map(|m| (m.start, m.end(), m.name.clone())).collect();
                    let mut hits = Vec::new();
                    let t0 = Instant::now();
                    for (lo, hi, name) in &spans {
                        // (A window at a time: each may be relocated on its own.)
                        let mut at = *lo;
                        while at < *hi && hits.len() < 64 {
                            let end = (*hi).min(((at >> ::platform::guestspace::WINDOW_SHIFT) + 1) << ::platform::guestspace::WINDOW_SHIFT);
                            let hay = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(at) as *const u8, (end - at) as usize) };
                            for (needle, step) in [(text.as_bytes(), 1), (&wide[..], 2)] {
                                let first = needle[0];
                                let starts = hay.iter().enumerate().filter(|(_, c)| **c == first).map(|(k, _)| k);
                                for k in starts.filter(|&k| hay[k..].starts_with(needle)).take(64) {
                                    let rest: String = hay[k..].iter().step_by(step).take(48).map(|&c| if (0x20..0x7f).contains(&c) { c as char } else { '.' }).collect();
                                    hits.push(format!("{:#x} ({name}) {rest}", at + k as u64));
                                }
                            }
                            at = end;
                        }
                    }
                    info!("findstr {text}: {} hit(s) in {} mappings ({} ms): {}", hits.len(), spans.len(), t0.elapsed().as_millis(), hits.join(", "));
                    Ok(())
                }
            }
            "key" => {
                // Diagnosis: `key <input> [ms]` holds a key of the keyboard
                // layout (default 200 ms).
                let name = parts.next().unwrap_or("");
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(200);
                input::inject_hold(name, Duration::from_millis(ms))
            }
            #[cfg(target_os = "linux")]
            "watch" => {
                // Debug: `watch <hex address>[,<hex address>...] [rw|x] [stack=<n>]` (up to 4): perf breakpoints
                // on every thread, writes (rw: reads too; x: the instruction there, before it runs); hits go to stderr and the crash report
                // (`WATCH hit by`; stack=: with n words from rsp for each caller's first hits, read
                // by the hit thread itself; keep=[*]<register>:<bytes>, up to 4: with every hit
                // the memory the register points at, *: that the pointer there points at;
                // if=<register>:<hex value>: only hits with that value there count). `watch off [<hex address>]` takes them, or that one, off.
                let first = parts.next().unwrap_or("");
                let hex = |a: &str| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok();
                let addrs: Vec<u64> = first.split(',').filter_map(hex).collect();
                let (mut second, mut keep, mut only) = (None, Vec::new(), None);
                for arg in parts.by_ref() {
                    match arg.split_once('=') {
                        Some(("stack", n)) => crate::platform::signals::watch_stack(n.parse().unwrap_or(0)),
                        Some(("keep", k)) => keep.push(k),
                        Some(("if", v)) => only = Some(v),
                        _ => second = Some(arg),
                    }
                }
                if first != "off" {
                    crate::platform::signals::watch_keep(&keep)?;
                    crate::platform::signals::watch_if(only)?;
                }
                if first == "off" {
                    info!("control: watch: {} watchpoint(s) off", crate::platform::signals::watch_off(second.and_then(hex)));
                    Ok(())
                } else if addrs.is_empty() {
                    Err("usage: watch <hex address>[,...] [rw|x] [stack=<n>] [keep=[*]<reg>:<bytes>] [if=<reg>:<hex>] | watch off [<hex address>]".into())
                } else {
                    use crate::platform::signals::WatchOn;
                    let on = match second {
                        Some("x") => WatchOn::Run,
                        Some("rw") => WatchOn::ReadWrite,
                        _ => WatchOn::Write,
                    };
                    // (Data: the eight bytes the address lies in.)
                    let addrs: Vec<u64> = addrs.iter().map(|&a| if on == WatchOn::Run { a } else { a & !7 }).collect();
                    crate::platform::signals::arm_watch_all(&addrs, on).map(|n| info!("control: watch: {n} watchpoint(s) armed on every thread"))
                }
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            "watch" => {
                // Debug: `watch <hex address>[,<hex address>...] [=<hex value>]` (up to 4): the guest code that
                // stores to them (that 32-bit value only), sampled; `watch off` ends it and logs each writer.
                use crate::platform::signals::watch_macos;
                let hex = |a: &str| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok();
                match parts.next().unwrap_or("") {
                    "off" => {
                        let l = watch_macos::off();
                        info!("control: watch: {} writer(s)", l.len());
                        l.iter().for_each(|w| info!("control: watch: {w}"));
                        Ok(())
                    }
                    list => {
                        let addrs: Vec<u64> = list.split(',').filter_map(hex).collect();
                        let only = parts.next().and_then(|v| hex(v.trim_start_matches('='))).map(|v| v as u32);
                        watch_macos::arm(&addrs, only).map(|n| info!("control: watch: armed on {n} thread(s)"))
                    }
                }
            }
            #[cfg(not(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
            "watch" => Err("hardware watchpoints need Windows or Linux".into()),
            #[cfg(windows)]
            "watch" => {
                // Debug: `watch <slot 0-3> <hex address> [w|rw] [1|2|4|8] [all|guest]`
                // or `watch <slot> off`: hardware watchpoint on every
                // registered thread (writes: all threads by default; rw:
                // guest threads by default). Hits are logged (`watch N ...`).
                // (The address as `debug_addr` reads it: a pointer chain from the executable too.)
                let slot = parts.next().and_then(|v| v.parse::<usize>().ok()).filter(|&s| s < 4);
                let arg = parts.next().unwrap_or("");
                let addr = if arg == "off" { Some(0) } else { debug_addr(arg).ok() };
                let (mut rw, mut len, mut guest) = (1u32, 8u32, None::<bool>);
                for o in parts.by_ref() {
                    match o {
                        "w" => rw = 1,
                        "rw" => rw = 3,
                        "1" | "2" | "4" | "8" => len = o.parse().unwrap(),
                        "all" => guest = Some(false),
                        "guest" => guest = Some(true),
                        _ => {}
                    }
                }
                match (slot, addr) {
                    (Some(s), Some(a)) => {
                        let guest_only = guest.unwrap_or(rw == 3);
                        let n = exception::set_watch(s, a, rw, len, guest_only);
                        info!("control: watch {s} {a:#x} {} len {len}{}: {n} thread(s) armed", if rw == 3 { "rw" } else { "w" }, if guest_only { " (guest threads)" } else { "" });
                        Ok(())
                    }
                    _ => Err("usage: watch <slot 0-3> <hex address>|off [w|rw] [1|2|4|8] [all|guest]".into()),
                }
            }
            "watchwrites" => {
                // Diagnosis: `watchwrites <hex lo>:<hex hi>` / `watchwrites off`: the GPU-side
                // writers of that guest range logged from now on (`DS_WATCH_WRITES`'s notes).
                let arg = parts.next().unwrap_or("");
                let p = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
                let r = if arg == "off" { Some(None) } else { arg.split_once(':').and_then(|(a, b)| Some(Some((p(a)?, p(b)?)))) };
                match r {
                    Some(r) => {
                        gpu::exec::set_watch_range(r);
                        info!("control: watchwrites {}", r.map_or("off".to_string(), |(a, b)| format!("{a:#x}..{b:#x}")));
                        Ok(())
                    }
                    None => Err("usage: watchwrites <hex lo>:<hex hi>|off".into()),
                }
            }
            "emucheck" => {
                // Diagnosis: `emucheck <hex shader>[,...][:<groups>]` / `emucheck off`.
                let rest = line.trim_start().strip_prefix("emucheck").unwrap_or("").trim();
                gpu::emucheck::arm(rest)
            }
            "probe" => {
                // Diagnosis: `probe <shader>:<pc>:<v<k>|s<k>>[u|i][:<frames>]` / `probe off`.
                let rest = line.trim_start().strip_prefix("probe").unwrap_or("").trim();
                gpu::shaders::set_probe(rest)
            }
            "memsave" => {
                // Diagnosis: `memsave <hex address> <hex length>`: that guest range as
                // `mem-<address>.bin` in the run directory, zeros where nothing is mapped (counted).
                let mut hex = || parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok());
                match (hex(), hex()) {
                    (Some(a), Some(n)) if n > 0 && n <= 4 << 30 => save_memory(a, n),
                    _ => Err("usage: memsave <hex address> <hex length, at most 100000000>".into()),
                }
            }
            "treecheck" => {
                // Diagnosis: the ray tracing trees a program's next dispatch traces (`gpu::treecheck`).
                gpu::treecheck::ask(parts.next().unwrap_or(""))
            }
            "csdump" => {
                // Diagnosis: `csdump <hex compute shader address> [<n>]`: its next n dispatches write
                // their buffer resources' guest memory to the run directory.
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        gpu::exec::request_cs_dump(a, parts.next().and_then(|n| n.parse().ok()).unwrap_or(1));
                        Ok(())
                    }
                    None => Err("usage: csdump <hex address> [<dispatches>]".into()),
                }
            }
            "skipcs" => {
                // Diagnosis: `skipcs <hex compute shader address>` toggles
                // skipping its dispatches.
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        let on = gpu::exec::toggle_skip_cs(a);
                        info!("control: dispatches of compute shader {a:#x} {}", if on { "skipped" } else { "run again" });
                        Ok(())
                    }
                    None => Err("usage: skipcs <hex address>".into()),
                }
            }
            "gpucapture" => {
                // Diagnosis (Metal): `gpucapture [ms]`: the GPU work of the next ms (default
                // 150) to capture-<flip>.gputrace in the run directory, for Xcode's Metal
                // debugger. Needs the game started with MTL_CAPTURE_ENABLED=1.
                #[cfg(gpu_metal)]
                {
                    let ms = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(150).clamp(10, 5000);
                    match crate::run_dir() {
                        Some(d) => gpu::hal::metal::capture::capture_for(d.join(format!("capture-{flip}.gputrace")), ms),
                        None => Err("no run directory".into()),
                    }
                }
                #[cfg(not(gpu_metal))]
                {
                    Err("gpucapture is Metal-only".into())
                }
            }
            "vslist" => {
                // Diagnosis: `vslist [seconds]`: the vertex shaders drawn over the next seconds
                // (default 1), logged with their draws and vertices.
                let secs = parts.next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0).clamp(0.05, 60.0);
                gpu::exec::start_vs_list(secs);
                Ok(())
            }
            "vsdump" => {
                // Diagnosis: `vsdump <hex vs>[,<hex vs>...] [n]`: the next n (default 1) draws of
                // each of those vertex shaders log their buffers, user data and loads.
                let addrs: Vec<u64> = parts.next().unwrap_or("").split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect();
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1u32).clamp(1, 64);
                if addrs.is_empty() {
                    Err("usage: vsdump <hex vs>[,<hex vs>...] [n]".into())
                } else {
                    gpu::exec::request_vs_dump(&addrs, n);
                    info!("control: vsdump {} shader(s), {n} draw(s) each", addrs.len());
                    Ok(())
                }
            }
            "psdump" => {
                // Diagnosis: `psdump <hex ps> [n]`: the next n (default 1) draws of that pixel
                // program write their buffers, as the CPU holds them, to the run directory.
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        gpu::exec::request_ps_dump(a, parts.next().and_then(|v| v.parse().ok()).unwrap_or(1u32).clamp(1, 256));
                        Ok(())
                    }
                    None => Err("usage: psdump <hex ps> [n]".into()),
                }
            }
            "skipvs" => {
                // Diagnosis: `skipvs <hex vertex shader address>` toggles
                // skipping the draws that use it.
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        let on = gpu::exec::toggle_skip_vs(a);
                        info!("control: draws with vertex shader {a:#x} {}", if on { "skipped" } else { "drawn again" });
                        Ok(())
                    }
                    None => Err("usage: skipvs <hex address>".into()),
                }
            }
            "textreset" => {
                crate::text_hooks::text_reset();
                Ok(())
            }
            "engine" => {
                // `engine reset` restarts the engine census and front end 4's
                // counters; `engine report` logs them (`engine`).
                match parts.next() {
                    Some("reset") => {
                        engine::reset();
                        Ok(())
                    }
                    Some("report") => {
                        info!("engine report at flip {flip}:\n{}", engine::report());
                        Ok(())
                    }
                    _ => Err("usage: engine reset|report".into()),
                }
            }
            "profile" => {
                // `profile reset` restarts the DS_PROFILE_GPU sampling and
                // dispatch timings; `profile report` logs them.
                match parts.next() {
                    Some("reset") => {
                        gpu::reset_profile();
                        Ok(())
                    }
                    Some("report") => {
                        info!("profile at flip {flip}:\n{}", gpu::profile_report());
                        Ok(())
                    }
                    _ => Err("usage: profile reset|report".into()),
                }
            }
            "replay" => {
                // `replay <iterations> [<switch> <a> <b>] [timeline=<k>]`: one
                // frame of the title replayed through the GPU front end with
                // the title held, optionally alternating a `tune` switch, and
                // the timeline of the last k iterations (`gpu::replay`).
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).filter(|n| (1..=200).contains(n));
                let mut rest: Vec<&str> = parts.by_ref().collect();
                let mut timeline = 0u32;
                if let Some(k) = rest.last().and_then(|t| t.strip_prefix("timeline=")).and_then(|k| k.parse().ok()) {
                    timeline = k;
                    rest.pop();
                }
                let ab = match rest.as_slice() {
                    [] => Ok(None),
                    [name, a, b] => match (a.parse::<u64>(), b.parse::<u64>()) {
                        (Ok(a), Ok(b)) => Ok(Some((name.to_string(), a, b))),
                        _ => Err(()),
                    },
                    _ => Err(()),
                };
                match (n, ab) {
                    (Some(n), Ok(ab)) => gpu::replay::start(n, ab, timeline),
                    _ => Err("usage: replay <iterations 1-200> [<switch> <a> <b>] [timeline=<k>]".into()),
                }
            }
            "timeline" => {
                // `timeline <flips>`: spans of command processing and GPU
                // batches over the next flips (`gpu::timeline`).
                match parts.next().and_then(|n| n.parse::<u32>().ok()) {
                    Some(n) if n > 0 => gpu::timeline::start(n),
                    _ => Err("usage: timeline <flips>".into()),
                }
            }
            "labels" => {
                // `labels <n>`: the last n events of the queues' label log
                // (waits, CP writes, flips) to labels-<flip>.txt in the run
                // directory (`gpu::cp::label_dump`, `tools/labelflow.py`).
                match (parts.next().and_then(|n| n.parse::<usize>().ok()), crate::run_dir()) {
                    (Some(n), Some(dir)) if n > 0 => std::fs::write(dir.join(format!("labels-{flip}.txt")), gpu::cp::label_dump(n)).map_err(|e| e.to_string()),
                    _ => Err("usage: labels <events>".into()),
                }
            }
            "cpusample" => {
                // `cpusample <thread name prefix> [seconds] [cycles|misses|clock]`: the
                // instructions our own threads are at, to cpusample-<flip>.txt in the run
                // directory (`platform::cpusample`).
                let prefix = parts.next().unwrap_or("gpu-gfx").to_string();
                let seconds = parts.next().map_or(Ok(10), |n| n.parse::<u64>()).ok().filter(|n| (1..=120).contains(n));
                let event = parts.next().unwrap_or("cycles").to_string();
                match (seconds, crate::run_dir()) {
                    #[cfg(target_os = "linux")]
                    (Some(n), Some(dir)) => crate::platform::cpusample::start(&prefix, n, &event, dir.to_path_buf(), flip as u64).map(|k| info!("control: cpusample: {k} threads named {prefix}* for {n} s at flip {flip}")),
                    _ => Err(format!("usage: cpusample <thread name prefix> [seconds 1-120] [cycles|misses|clock] (Linux; {prefix} {event})")),
                }
            }
            "stacks" => {
                info!("guest thread stacks:\n{}", thread_summary_ex(true));
                // (Linux: also every thread's registers and stack sample, as Ctrl+F10 writes.)
                #[cfg(target_os = "linux")]
                crate::stacks_hotkey();
                Ok(())
            }
            "status" => {
                // The status report without stacks (GPU, image cache with its
                // upload breakdown, audio, file traffic).
                info!("status at flip {flip}:\n{}{}", thread_summary(), hle::libs::agc_cmd::emit_status());
                info!("{}", gpu::shaders::picked_line());
                Ok(())
            }
            "waits" => {
                // `DS_WAIT_CENSUS=1`: the title's waits since the last report.
                info!("waits at flip {flip}:\n{}", hle::waitcensus::report());
                Ok(())
            }
            "iostat" => {
                info!("file traffic at flip {flip}:\n{}", hle::iostat::status());
                Ok(())
            }
            "wbs" => {
                // `wbs on|off` (`DS_WB_SAME=2`): write-backs leave out the
                // pages they would store unchanged.
                match gpu::fe2::wbs_control(parts.next().unwrap_or("")) {
                    Ok(m) => {
                        info!("control: wbs: {m} at flip {flip}");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "ptaudit" => {
                // `ptaudit` (diagnosis): the guest page table read back,
                // each entry checked against the live import windows.
                info!("control: ptaudit at flip {flip}: {}; {}", gpu::exec::pt_audit(), gpu::pagetable::audit_outside());
                Ok(())
            }
            "cardmem" => {
                // Diagnosis: `cardmem <hex address> <hex length>`: the card's copy of guest memory
                // (the mirror) and guest memory itself, into card-<address>.bin and
                // mem-<address>.bin in the run directory, and how many of their 4-byte words
                // differ. (Memory the card wrote differs rightly where nothing brought it back.)
                let hex = |s: Option<&str>| s.and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (hex(parts.next()), hex(parts.next())) {
                    (Some(a), Some(n)) if a % 4 == 0 && n % 4 == 0 && n > 0 && n <= 16 << 20 => {
                        if !gpu::fe2::in_span(a, n) || !gpu::resident::backed_now(a, n) {
                            Err(format!("{a:#x}+{n:#x} has no copy on the card"))
                        } else if !gpu::cp::guest_readable(a, n) {
                            Err(format!("{a:#x}+{n:#x} is not readable memory"))
                        } else if let Some(dir) = crate::run_dir() {
                            // (The title may unmap the range meanwhile, GTA VI's streamed memory:
                            // guest memory is copied by a read that fails instead of faulting, once
                            // before the card's copy is taken and once after; only words guest
                            // memory held unchanged between the two are compared.)
                            let guest = || -> Result<Vec<u8>, String> {
                                let mut v = vec![0u8; n as usize];
                                #[cfg(unix)]
                                let ok = unsafe { crate::platform::sys::read_memory(a, v.as_mut_ptr() as _, v.len()) } == v.len() as isize;
                                #[cfg(not(unix))]
                                let ok = gpu::cp::guest_readable(a, n) && {
                                    unsafe { std::ptr::copy_nonoverlapping(::platform::guestspace::host(a as u64) as *const u8, v.as_mut_ptr(), v.len()) };
                                    true
                                };
                                if ok { Ok(v) } else { Err(format!("{a:#x}+{n:#x} was unmapped meanwhile")) }
                            };
                            let before = guest();
                            before.and_then(|before| Ok((before, gpu::resident::readback_now(a, n)?, guest()?))).and_then(|(before, card, own)| {
                                let still: Vec<bool> = before.chunks_exact(4).zip(own.chunks_exact(4)).map(|(x, y)| x == y).collect();
                                let moved = still.iter().filter(|s| !**s).count();
                                let odd: Vec<usize> = card.chunks_exact(4).zip(own.chunks_exact(4)).enumerate().filter(|(i, (c, o))| still[*i] && c != o).map(|(i, _)| i * 4).collect();
                                info!("control: cardmem {a:#x}+{n:#x} at flip {flip}: {} of {} words differ{} ({moved} more changed in guest memory meanwhile, not counted)", odd.len(), n / 4, odd.first().map_or(String::new(), |o| format!(", the first at {:#x}", a + *o as u64)));
                                std::fs::write(dir.join(format!("card-{a:x}.bin")), &card).map_err(|e| e.to_string())?;
                                std::fs::write(dir.join(format!("mem-{a:x}.bin")), &own).map_err(|e| e.to_string())
                            })
                        } else {
                            Err("no run directory".into())
                        }
                    }
                    _ => Err("usage: cardmem <hex address> <hex length up to 0x1000000>, both multiples of 4".into()),
                }
            }
            "decalwait" => {
                // `decalwait off|on|sub` (A/B, `cullread::DECAL_WAIT`): the title's walks of the
                // static sections' decal masks wait for the GPU's writes (`sub`: first for the
                // graphics CP to take up the title's earlier submissions too).
                let v = match parts.next().unwrap_or("") {
                    "off" | "0" => Some(0),
                    "on" | "1" => Some(1),
                    "sub" | "2" => Some(2),
                    _ => None,
                };
                match v {
                    Some(v) => {
                        cullread::DECAL_WAIT.store(v, std::sync::atomic::Ordering::Relaxed);
                        info!("control: decalwait {v} at flip {flip}");
                        Ok(())
                    }
                    None => Err("decalwait: off, on or sub".into()),
                }
            }
            "maskwait" => {
                // `maskwait off|on` (A/B, `cullread`): the title's walks of
                // its GPU frustum culling masks wait for the GPU's writes.
                match parts.next().unwrap_or("") {
                    v @ ("on" | "1" | "off" | "0" | "sub" | "subhard" | "suball" | "subload") => {
                        let on = v != "off" && v != "0";
                        cullread::MASK_WAIT_ON.store(on, std::sync::atomic::Ordering::Relaxed);
                        cullread::MASK_WAIT_SUB.store(v.starts_with("sub"), std::sync::atomic::Ordering::Relaxed);
                        cullread::MASK_KNOWN.store(v != "subhard", std::sync::atomic::Ordering::Relaxed);
                        cullread::MASK_ALL.store(v == "suball", std::sync::atomic::Ordering::Relaxed);
                        cullread::MASK_LOAD_ONLY.store(v == "subload", std::sync::atomic::Ordering::Relaxed);
                        info!("control: maskwait {v} at flip {flip}");
                        Ok(())
                    }
                    other => Err(format!("maskwait: on, off, sub, subhard, suball or subload, not {other:?}")),
                }
            }
            "c4" => {
                // `c4 off|on` (`DS_C4=1`): front end 4's held pages (off
                // releases them all).
                match gpu::fe2::c4_control(parts.next().unwrap_or("")) {
                    Ok(m) => {
                        info!("control: c4: {m} at flip {flip}");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "armbehind" => {
                // `armbehind off|on` (front end 2's arming behind the
                // graphics CP and queue 0x50): off disarms what it armed.
                match gpu::fe2::behind_control(parts.next().unwrap_or("")) {
                    Ok(m) => {
                        info!("control: armbehind: {m} at flip {flip}");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "c4arm" => {
                // `c4arm off|on` (front end 4's own arming): off releases
                // the held pages its rounds armed and holds none of them.
                match gpu::fe2::c4_arm_control(parts.next().unwrap_or("")) {
                    Ok(m) => {
                        info!("control: c4arm: {m} at flip {flip}");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "c5" => {
                // `c5 off|on` (front end 4's C5): stores into held pages
                // marked again, or not.
                match gpu::fe2::c5_control(parts.next().unwrap_or("")) {
                    Ok(m) => {
                        info!("control: c5: {m} at flip {flip}");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "wbb" => {
                // `wbb lazy|eager` (`DS_WB_BUCKETS=1`, diagnosis): the
                // write-back leaves out the last census's untouched buckets.
                match gpu::fe2::wbb_control(parts.next().unwrap_or("")) {
                    Ok(m) => {
                        info!("control: wbb: {m} at flip {flip}");
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "audio" => {
                // `audio capture <seconds>`: the mix as played, to
                // `<run dir>/audio-<n>.wav`.
                match (parts.next(), parts.next().and_then(|s| s.parse::<f64>().ok())) {
                    (Some("capture"), Some(s)) if s > 0.0 && s <= 600.0 => audio::start_capture(s),
                    // `audio split <seconds>`: each AudioOut2 port group's mix to its own file.
                    (Some("split"), Some(s)) if s > 0.0 && s <= 120.0 => hle::libs::audio2::start_split(s),
                    // `audio ports <seconds>`: each AudioOut port's buffers as the title wrote them.
                    (Some("ports"), Some(s)) if s > 0.0 && s <= 300.0 => hle::libs::devices::start_raw_capture(s),
                    _ => Err("usage: audio capture <seconds 0-600> | audio split <seconds 0-120> | audio ports <seconds 0-300>".into()),
                }
            }
            "frametimes" => {
                // Intervals between presented flips since the last
                // `frametimes` (`gpu::pacing`).
                if let Some(n) = parts.next() {
                    let n = n.parse::<usize>().map_err(|_| "usage: frametimes [presented interval count]".to_string())?;
                    gpu::pacing::capture(n)?;
                    info!("frame window: armed {n} presented intervals at flip {flip}");
                } else {
                    info!("frame times at flip {flip}: {}", gpu::pacing::report_and_reset());
                }
                Ok(())
            }
            "findsize" => {
                // `findsize <w> <h>`: every place in the title's memory holding that size (two u32,
                // two f32 or two u16 in a row), to `sizes.txt` in the run's directory, numbered.
                match (parts.next().and_then(|v| v.parse::<u32>().ok()), parts.next().and_then(|v| v.parse::<u32>().ok())) {
                    #[cfg(unix)]
                    (Some(w), Some(h)) => find_size(w, h),
                    _ => Err("usage: findsize <w> <h>".into()),
                }
            }
            "setsize" => {
                // `setsize <from> <to> <w> <h>`: places `from` up to `to` of the last `findsize`
                // given another size, where they still hold the one found.
                let v: Vec<u32> = parts.by_ref().map_while(|v| v.parse().ok()).collect();
                match v[..] {
                    [from, to, w, h] => set_size(from as usize, to as usize, w, h),
                    _ => Err("usage: setsize <from> <to> <w> <h>".into()),
                }
            }
            "gputimes" => {
                // `gputimes on`, `gputimes off`: the GPU's time by shader between the two, a table in
                // the run's directory (`gpu::exec::gpu_times`).
                // (The first line with the size the scene was drawn at meanwhile.)
                let on = parts.next() != Some("off");
                let sizes = gpu::present::scene_sizes(on);
                if let Some(t) = gpu::exec::gpu_times(on) {
                    let t = t.replacen('\n', &format!("; {sizes}\n"), 1);
                    info!("gpu times at flip {flip}: {}", t.lines().next().unwrap_or(""));
                    if let Some(d) = crate::run_dir() {
                        let _ = std::fs::write(d.join("gputimes.txt"), t);
                    }
                }
                Ok(())
            }
            "traceclears" => {
                // `traceclears on|off`: the fast-clear trace (`DS_TRACE_CLEARS`) from now on, or
                // no longer (diagnosis of one scene without tracing the way there).
                let on = parts.next() != Some("off");
                gpu::images::CLEAR_PROBE.store(on, std::sync::atomic::Ordering::Relaxed);
                info!("trace clears {} at flip {flip}", if on { "on" } else { "off" });
                Ok(())
            }
            "capture" => {
                // `capture [<from>-<to>] [dispatches] [images=<base>[,..]]
                // [buffers=<shader>[,..]] [inputs=<shader>[,..]] [pixel=<x>,<y>|off]`:
                // the next frame, optionally with per-draw reports for that
                // range of its events, dumps of the images its dispatches
                // write and of the buffers those compute shaders bind.
                let mut at = None;
                for arg in parts.by_ref() {
                    if let Some(n) = arg.strip_prefix("at=").and_then(|v| v.parse::<u64>().ok()) {
                        // ... the frame after flip `n` instead of the next.
                        at = Some(n);
                    } else if arg == "until-new-targets" {
                        gpu::capture::until_new_targets();
                    } else if arg == "dispatches" {
                        gpu::capture::set_dispatch_dumps(true);
                    } else if let Some(p) = arg.strip_prefix("pixel=") {
                        // ... reporting the cb0 value of that pixel per draw.
                        // `pixel=off` clears a previous global watch for an inputs-only capture.
                        let xy: Vec<u32> = p.split(',').filter_map(|v| v.parse().ok()).collect();
                        gpu::capture::set_watch_pixel((xy.len() == 2).then(|| (xy[0], xy[1])));
                    } else if let Some(list) = arg.strip_prefix("ps=") {
                        // ... reports of the targets of draws with these pixel shaders.
                        gpu::capture::set_draw_ps(list.split(',').filter_map(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()).collect());
                    } else if let Some(list) = arg.strip_prefix("vs=") {
                        // ... and of draws with these vertex programs (with
                        // DS_VS_DUMP, their vertices' registers or positions).
                        gpu::capture::set_draw_vs(list.split(',').filter_map(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()).collect());
                    } else if let Some(list) = arg.strip_prefix("images=") {
                        // ... only these images (PNG and raw texels) after
                        // each dispatch that writes them.
                        gpu::capture::set_dispatch_dumps(true);
                        gpu::capture::set_image_dumps(list.split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect());
                    } else if let Some(list) = arg.strip_prefix("inputs=") {
                        // ... the images these programs read, as they read them.
                        gpu::capture::set_input_dumps(list);
                    } else if let Some(cs) = arg.strip_prefix("buffers=") {
                        // ... and the buffers that compute shader binds.
                        gpu::capture::set_dispatch_dumps(true);
                        gpu::capture::set_buffer_dumps(cs.split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect());
                    } else if let Some((a, b)) = arg.split_once('-') {
                        match (a.parse(), b.parse()) {
                            (Ok(a), Ok(b)) => gpu::capture::set_draw_range((a, b)),
                            _ => warn!("control: bad draw range '{a}-{b}'"),
                        }
                    }
                }
                match at {
                    Some(n) => gpu::capture::arm_at(n),
                    None => gpu::capture::arm_next(),
                }
                Ok(())
            }
            "peek" => {
                // Debug: `peek <address> [<hex length up to 0x100>]`: logs the bytes at the
                // address (`debug_addr`: hex, `eboot+<hex>`, `,<hex>` pointer steps).
                let spec = parts.next().unwrap_or("");
                let n = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(8).clamp(1, 0x100);
                match debug_addr(spec) {
                    Ok(a) if gpu::cp::guest_readable(a, n) || mem::os_readable(a, n) => {
                        let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, n as usize) };
                        let hex: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
                        info!("control: peek {spec} = {a:#x}: {}", hex.join(" "));
                        Ok(())
                    }
                    Ok(a) => Err(format!("{a:#x}+{n:#x} is not readable memory")),
                    Err(e) => Err(format!("usage: peek <hex address | eboot+<hex>>[,<hex step>...] [<hex length>]: {e}")),
                }
            }
            "mem" => {
                // Debug: `mem <hex address> <hex length>` writes guest memory
                // to mem-<address>.bin in the run directory.
                let hex = |s: Option<&str>| s.and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (hex(parts.next()), hex(parts.next())) {
                    (Some(a), Some(n)) if n > 0 && n <= 256 << 20 => {
                        // Guest memory GPU work may read, or any readable process
                        // memory (the title's heap objects live outside those ranges).
                        if !gpu::cp::guest_readable(a, n) && !mem::os_readable(a, n) {
                            Err(format!("{a:#x}+{n:#x} is not readable memory"))
                        } else if let Some(dir) = crate::run_dir() {
                            let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, n as usize) };
                            std::fs::write(dir.join(format!("mem-{a:x}.bin")), bytes).map_err(|e| e.to_string())
                        } else {
                            Err("no run directory".into())
                        }
                    }
                    _ => Err("usage: mem <hex address> <hex length up to 0x10000000>".into()),
                }
            }
            "fillimg" => {
                // Experiment: `fillimg <hex address> <value>` fills the cached
                // images at that guest address with one value (all channels,
                // layers and mips); `fillimg cs=<hex shader> <value>` those
                // the compute shader last bound as storage images.
                let arg = parts.next().unwrap_or("");
                let v = parts.next().and_then(|v| v.parse::<f32>().ok());
                let hex = |a: &str| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok();
                match (arg.strip_prefix("cs="), v) {
                    (Some(cs), Some(v)) => match hex(cs) {
                        Some(cs) => {
                            let (bases, n) = gpu::images::with(|im| {
                                let b = im.written_by(cs);
                                let n: usize = b.iter().map(|&a| im.fill_at(a, v)).sum();
                                (b, n)
                            });
                            info!("control: fillimg cs={cs:#x} {v}: {n} image(s) filled at {bases:x?}");
                            Ok(())
                        }
                        None => Err("usage: fillimg cs=<hex shader> <value>".into()),
                    },
                    (None, Some(v)) => match hex(arg) {
                        Some(a) => {
                            let n = gpu::images::with(|im| im.fill_at(a, v));
                            info!("control: fillimg {a:#x} {v}: {n} image(s) filled");
                            Ok(())
                        }
                        None => Err("usage: fillimg <hex address>|cs=<hex shader> <value>".into()),
                    },
                    _ => Err("usage: fillimg <hex address>|cs=<hex shader> <value>".into()),
                }
            }
            "passmap" => {
                // Diagnosis: `passmap <flips>` (at most 4): the queues' passes in order (`gpu::passmap`).
                crate::gpu::passmap::arm(parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1))
            }
            "fgshot" => {
                // `fgshot <name>`: frame generation's inputs of the next present as PNGs (diagnosis).
                crate::gpu::upscale::framegen::shot(parts.next().unwrap_or("fg"));
                Ok(())
            }
            "framegen" => {
                // `framegen <n>`: frame generation's multiplier from now on (1 off; tests).
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2);
                crate::gpu::upscale::framegen::set_test_choice(n);
                Ok(())
            }
            "viewdump" => {
                // `viewdump <n>`: the main camera's view object for the next n title frames,
                // written to the run folder (diagnosis: frame generation's camera constants).
                let n = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4);
                crate::jitter::camdump(n);
                Ok(())
            }
            "upscaler" => {
                // `upscaler off|dlss|fsr|xess`: the Anti-Aliasing's upscaler, live (tests).
                let v = parts.next().unwrap_or("off");
                gpu::upscale::set_choice(v);
                Ok(())
            }
            "upjitter" => {
                // `upjitter <x> <y>`: the upscalers' jitter scale from now on (tests).
                let x = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5);
                let y = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(-0.5);
                gpu::upscale::set_jitter_scale(x, y);
                Ok(())
            }
            #[cfg(gpu_metal)]
            "mfxsharpen" => {
                // `mfxsharpen <amount>`: MetalFX's own sharpening (`upmerge::SHARPEN`).
                let v = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.35);
                gpu::upmerge::SHARPEN.store(v.to_bits() as u64, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            #[cfg(gpu_metal)]
            "tsrswap" => {
                // `tsrswap 0|1`: the title's own TSR, or MetalFX in its place (`gpu::tsr`).
                gpu::tsr::set(parts.next() != Some("0"));
                Ok(())
            }
            #[cfg(gpu_metal)]
            "mfxflags" => {
                // `mfxflags <n>`: MetalFX upscaler test switches (`upscale::FLAGS`).
                gpu::upscale::FLAGS.store(parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            #[cfg(unix)]
            "wsinfo" | "wstrim" => {
                // Linux: the resident set from /proc (`wstrim` trims nothing here).
                let status = std::fs::read_to_string("/proc/self/status").map_err(|e| e.to_string())?;
                let field = |k: &str| status.lines().find(|l| l.starts_with(k)).map(|l| l[k.len()..].trim().to_string()).unwrap_or_default();
                info!("wsinfo: resident {} (peak {}), virtual {}{}", field("VmRSS:"), field("VmHWM:"), field("VmSize:"), if cmd == "wstrim" { " (wstrim: no working-set trim on Linux)" } else { "" });
                Ok(())
            }
            #[cfg(windows)]
            "wsinfo" | "wstrim" => {
                // Diagnosis: `wsinfo` logs the process's working set, private bytes and page
                // faults; `wstrim` empties the working set first (what play touches again in a
                // while is its hot set: the RAM it needs to run without paging).
                use windows_sys::Win32::System::ProcessStatus::{EmptyWorkingSet, GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
                use windows_sys::Win32::System::Threading::GetCurrentProcess;
                let info = || {
                    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
                    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
                    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
                    format!("working set {} MiB (peak {}), private {} MiB, page faults {}", c.WorkingSetSize >> 20, c.PeakWorkingSetSize >> 20, c.PrivateUsage >> 20, c.PageFaultCount)
                };
                if cmd == "wstrim" {
                    info!("wstrim: before: {}", info());
                    let t = Instant::now();
                    unsafe { EmptyWorkingSet(GetCurrentProcess()) };
                    info!("wstrim: emptied in {:.0} ms: {}", t.elapsed().as_secs_f64() * 1000.0, info());
                } else {
                    info!("wsinfo: {}", info());
                }
                Ok(())
            }
            "pcstate" => {
                // Tests: every PC setting's stored value beside what is in effect, and the
                // title's console variables (settings tests: an effect, and the same after a
                // restart).
                pcsettings::state_report();
                Ok(())
            }
            "devicelost" => {
                // Tests: the GPU device taken as lost (the game ends as on a real loss).
                warn!("devicelost: the GPU device taken as lost (test)");
                gpu::exec::lose_device();
                Ok(())
            }
            "taadump" => {
                // `taadump <name>`: the TAA's input colour at its next dispatch (diagnosis).
                let name: String = parts.next().unwrap_or("taa").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-' || *c == ':').collect();
                *gpu::exec::TAA_DUMP.lock() = Some(name);
                Ok(())
            }
            "imgpng" => {
                // Diagnosis: `imgpng <hex address> <name>`: the GPU image at that guest address as
                // <run dir>/<name>.png.
                let a = parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok());
                let name: String = parts.next().unwrap_or("img").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                match (a, crate::run_dir()) {
                    (Some(a), Some(dir)) => {
                        let r = gpu::images::with(|im| im.dump_one(a, dir, &name));
                        info!("control: imgpng {a:#x} {name}: {}", r.as_deref().unwrap_or_else(|e| e));
                        r.map(|_| ())
                    }
                    _ => Err("usage: imgpng <hex address> <name>".into()),
                }
            }
            "imgprobe" => {
                // Diagnosis: `imgprobe <flips> <u> <v>`: at each of the next flips, a 4x4 block's
                // means at (u, v) of every GPU-written image used in the last two frames.
                // (`taa` last: at the TAA's dispatch, the frame's work before it completed.)
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(60).clamp(1, 600);
                let u = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5);
                let v = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5);
                if parts.next() == Some("taa") {
                    *gpu::exec::TAA_IMG_PROBE.lock() = Some((n, u, v));
                } else {
                    *hle::libs::videoout::PROBE.lock() = Some((n, u, v));
                }
                Ok(())
            }
            "skiprw" => {
                // Diagnosis: `skiprw <hex image base>|off`: draws whose pixel stage writes the image
                // at that base left out from now on (the G-buffer's in-place decals).
                let arg = parts.next().unwrap_or("");
                let v = if arg == "off" { Some(0) } else { u64::from_str_radix(arg.trim_start_matches("0x"), 16).ok() };
                let lo = parts.next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
                let hi = parts.next().and_then(|x| x.parse::<u64>().ok()).unwrap_or(u64::MAX);
                match v {
                    Some(v) => {
                        *gpu::exec::draw::SKIP_RW_RANGE.lock() = (lo, hi);
                        let was = gpu::exec::draw::SKIP_RW.swap(v, std::sync::atomic::Ordering::Relaxed);
                        info!("control: skiprw {v:#x} (was {was:#x}; {} draws left out so far)", gpu::exec::draw::SKIP_RW_N.load(std::sync::atomic::Ordering::Relaxed));
                        Ok(())
                    }
                    None => Err("usage: skiprw <hex image base>|off".into()),
                }
            }
            "atprobe" => {
                // Diagnosis: `atprobe <n> <hex cs> <hex image base> <u> <v>`: before each of the
                // next n dispatches of that program (its earlier work completed), a 4x4 block at
                // (u, v) of the GPU-written image at that base.
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(60).clamp(1, 20000);
                let h = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
                let cs: Vec<u64> = parts.next().unwrap_or("").split(',').filter_map(h).collect();
                let base = parts.next().and_then(|x| if x == "0" { Some(0) } else { h(x) });
                let u = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5);
                let v = parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5);
                match base {
                    Some(base) if !cs.is_empty() => {
                        *gpu::exec::AT_PROBE.lock() = Some((n, cs, base, u, v));
                        gpu::exec::AT_PROBE_ON.store(true, std::sync::atomic::Ordering::Relaxed);
                        gpu::exec::start_mem_poll();
                        Ok(())
                    }
                    _ => Err("usage: atprobe <n> <hex cs>[,<hex cs>...] <hex image base> <u> <v>".into()),
                }
            }
            "atlasprobe" => {
                // Diagnosis: `atlasprobe <flips> <hex base>`: at each of the next flips' TAA
                // dispatch, the frame's work before it completed, each layer of the GPU-written
                // image at that base sampled every 16th row: its covered texels and a hash.
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(60).clamp(1, 1200);
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(b) => {
                        *gpu::exec::TAA_ATLAS_PROBE.lock() = Some((n, b));
                        Ok(())
                    }
                    None => Err("usage: atlasprobe <flips> <hex base>".into()),
                }
            }
            "metamap" => {
                // Diagnosis: `metamap` logs every fast-clear metadata address and its surface.
                let lines = gpu::images::with(|im| im.meta_report());
                info!("control: metamap: {} metadata address(es)\n    {}", lines.len(), lines.join("\n    "));
                Ok(())
            }
            "metadrop" => {
                // Diagnosis: `metadrop <hex address>[,...]` forgets the surfaces of those metadata
                // addresses (their writes then clear nothing).
                let list: Vec<u64> = parts.next().unwrap_or("").split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect();
                if list.is_empty() {
                    Err("usage: metadrop <hex address>[,...]".into())
                } else {
                    for m in list {
                        let r = gpu::images::with(|im| im.meta_drop(m));
                        info!("control: metadrop {}", r.unwrap_or_else(|| format!("{m:#x}: no surface")));
                    }
                    Ok(())
                }
            }
            "imgstat" => {
                // Diagnosis: `imgstat <hex address>` logs value statistics of
                // the cached images at that guest address.
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        let lines = gpu::images::with(|im| im.stats_at(a));
                        info!("control: imgstat {a:#x}: {} image(s)\n    {}", lines.len(), lines.join("\n    "));
                        Ok(())
                    }
                    None => Err("usage: imgstat <hex address>".into()),
                }
            }
            "tune" => {
                // Measurements: `tune <switch> <value>` (`gpu::tune`)
                // changes a GPU switch for the rest of the run.
                match (parts.next(), parts.next().and_then(|v| v.parse::<u64>().ok())) {
                    // (The title's clock, not a GPU switch: `time::set_clock_div`, 1 to 16.)
                    (Some("guest_clock_div"), Some(v)) if (1..=16).contains(&v) => {
                        let n = crate::hle::kernel::time::set_clock_div(v as u32);
                        info!("control: tune guest_clock_div = {n} at flip {}", gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
                        Ok(())
                    }
                    (Some(name), Some(v)) if gpu::tune::set(name, v) => {
                        info!("control: tune {name} = {v} at flip {}", gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
                        if name == "guest_cpus" {
                            thread::apply_guest_cpus(gpu::tune::guest_cpus());
                        }
                        if name == "power_optout" {
                            thread::apply_power_optout(v != 0);
                        }
                        Ok(())
                    }
                    _ => Err("usage: tune <switch> <value> (see gpu::tune)".into()),
                }
            }
            "tiny" => {
                // Diagnosis: `tiny <hex ps>` toggles limiting that pixel
                // shader's draws to one pixel (vertex cost vs pixel cost).
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        let mut g = gpu::exec::draw::TINY_SCISSOR.lock();
                        let on = if let Some(i) = g.iter().position(|&x| x == a) { g.remove(i); false } else { g.push(a); true };
                        gpu::exec::draw::TINY_ANY.store(!g.is_empty(), std::sync::atomic::Ordering::Relaxed);
                        info!("control: draws with ps {a:#x} {}", if on { "limited to one pixel" } else { "full again" });
                        Ok(())
                    }
                    None => Err("usage: tiny <hex ps address>".into()),
                }
            }
            "texcheck" => {
                // Diagnosis: `texcheck` lists the textures whose guest bytes
                // changed since their last upload with no write marked.
                for l in gpu::images::Images::check_sources() {
                    info!("{l}");
                }
                Ok(())
            }
            "reupload" => {
                // Diagnosis: `reupload [<hex address>]` uploads the textures
                // sourced from guest memory (at that address) again at their
                // next use.
                let base = parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok());
                let n = gpu::images::with(|im| im.force_reupload(base));
                info!("control: {n} texture(s) marked for upload");
                Ok(())
            }
            "clearimg" => {
                // Diagnosis: `clearimg <hex address>` zero-fills the cached
                // images at that guest address.
                match parts.next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) {
                    Some(a) => {
                        let n = gpu::images::with(|im| im.clear_at(a));
                        info!("control: cleared {n} image(s) at {a:#x}");
                        Ok(())
                    }
                    None => Err("usage: clearimg <hex address>".into()),
                }
            }
            "memscan" => {
                // Diagnosis (memory on small Macs): per guest mapping name, the pages resident
                // (mincore), those of them all zeros (reading only resident pages: no page is
                // brought in or decompressed), and those the OS paged out or compressed (xnu's MINCORE_PAGED_OUT, 0x20).
                #[cfg(unix)]
                {
                    let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.kind != mem::VmaKind::Reserved && m.prot & 1 != 0).map(|m| (m.start, m.end(), format!("{:?} {}", m.kind, m.name))).collect();
                    let page = 4096u64;
                    let mut by: std::collections::BTreeMap<String, [u64; 4]> = std::collections::BTreeMap::new();
                    let t0 = Instant::now();
                    let mut vec = vec![0u8; 1 << 16];
                    for (lo, hi, name) in &spans {
                        let e = by.entry(name.clone()).or_default();
                        let mut a = *lo & !(page - 1);
                        while a < *hi {
                            let n = (((*hi - a) + page - 1) / page).min(vec.len() as u64);
                            let ok_ = unsafe { libc::mincore(::platform::guestspace::host(a as u64) as *mut libc::c_void, (n * page) as usize, vec.as_mut_ptr() as *mut _) } == 0;
                            for k in 0..n {
                                e[0] += page;
                                if !ok_ {
                                    continue;
                                }
                                let f = vec[k as usize] as i32;
                                // (Bit 0 is "resident" on Linux and macOS alike: macOS's
                                // MINCORE_INCORE, which Linux's libc does not define.)
                                if f & 1 != 0 {
                                    e[1] += page;
                                    let w = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(((a + k * page)) as u64) as *const u64, (page / 8) as usize) };
                                    if w.iter().all(|&x| x == 0) {
                                        e[2] += page;
                                    }
                                } else if f & 0x20 != 0 {
                                    e[3] += page;
                                }
                            }
                            a += n * page;
                        }
                    }
                    let mut rows: Vec<(String, [u64; 4])> = by.into_iter().collect();
                    rows.sort_by(|a, b| b.1[1].cmp(&a.1[1]));
                    let tot = rows.iter().fold([0u64; 4], |mut t, r| { for i in 0..4 { t[i] += r.1[i]; } t });
                    let mib = |b: u64| b >> 20;
                    let mut out = format!("memscan ({} ms): guest {} MiB mapped, {} MiB resident, {} MiB of it zeros, {} MiB paged out or compressed; by mapping:", t0.elapsed().as_millis(), mib(tot[0]), mib(tot[1]), mib(tot[2]), mib(tot[3]));
                    for (name, t) in rows.iter().take(40) {
                        out.push_str(&format!("\n  {:>6} MiB resident, {:>6} MiB zeros, {:>6} MiB out, of {:>6} MiB: {name}", mib(t[1]), mib(t[2]), mib(t[3]), mib(t[0])));
                    }
                    info!("{out}");
                }
                // (Shader memory: `DS_SPIRV_PACKED`, `DS_MSL_MAP_MIB`.)
                {
                    use std::sync::atomic::Ordering::Relaxed;
                    let p = &gpu::shaders::SPIRV_PACK_STATS;
                    #[cfg(gpu_metal)]
                    let dropped = format!("; MSL map dropped {} stages ({} MiB)", gpu::hal::metal::store::MSL_DROPPED[0].load(Relaxed), gpu::hal::metal::store::MSL_DROPPED[1].load(Relaxed) >> 20);
                    #[cfg(not(gpu_metal))]
                    let dropped = String::new();
                    info!(
                        "memscan: SPIR-V packed {} modules, {} MiB -> {} MiB, inflated {} times{dropped}",
                        p[0].load(Relaxed),
                        (p[1].load(Relaxed) * 4) >> 20,
                        p[2].load(Relaxed) >> 20,
                        gpu::shaders::SPIRV_INFLATES.load(Relaxed)
                    );
                    if gpu::images::purgeable() {
                        info!("memscan: {}", gpu::images::park_line(None));
                    }
                }
                Ok(())
            }
            "vmas" => {
                // Debug: guest address space layout.
                let m = crate::mem::MEM.lock();
                let mut s = format!("{} guest mappings:", m.vmas.len());
                for v in m.vmas.values() {
                    s.push_str(&format!("\n  {:#014x}-{:#014x} {:>10} KiB {:?} prot {:#x} phys {:#x} '{}'", v.start, v.end(), v.size >> 10, v.kind, v.prot, v.phys, v.name));
                }
                drop(m);
                info!("{s}");
                Ok(())
            }
            "quit" => {
                info!("control: quit at flip {flip}");
                crate::shutdown(0);
            }
            _ => Err(format!("unknown command '{cmd}'")),
        };
        result
    }
}

/// Control lines asked for by the title's developer automation (a guest
/// print of `dsport-control: <line>`, `hle::kernel::fs`), run before the
/// control file's next lines (tools/devscript.sh scripts pressing buttons at
/// their own points, e.g. at a boss's fog door).
pub static INJECTED: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());

/// `fscan` state: page hashes, candidate pages, their copies, candidate
/// float addresses.
#[derive(Default)]
struct FScan {
    pages: Vec<(u64, u64)>,
    cand: Option<Vec<u64>>,
    copy: std::collections::BTreeMap<u64, Vec<u8>>,
    floats: Option<Vec<u64>>,
}

static FSCAN: parking_lot::Mutex<Option<FScan>> = parking_lot::Mutex::new(None);
/// Candidate pages copied for `fscan floats` (64 MiB) at most.
const FSCAN_COPY_PAGES: usize = 16384;

/// How `find_size` found a size written.
#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SizeAs {
    U32,
    F32,
    U16,
}

impl SizeAs {
    /// The size's words (one u16 pair: the first alone).
    fn words(self, w: u32, h: u32) -> (u32, Option<u32>) {
        match self {
            SizeAs::U32 => (w, Some(h)),
            SizeAs::F32 => ((w as f32).to_bits(), Some((h as f32).to_bits())),
            SizeAs::U16 => (w & 0xFFFF | h << 16, None),
        }
    }
}

/// The places of the last `findsize`, and the size they hold.
static SIZES: parking_lot::Mutex<(Vec<(u64, SizeAs)>, (u32, u32))> = parking_lot::Mutex::new((Vec::new(), (0, 0)));

/// `findsize`: resident pages only (none is brought in), at most 4096 places.
#[cfg(unix)]
fn find_size(w: u32, h: u32) -> Result<(), String> {
    let t0 = Instant::now();
    // (Readable: a page the title may write it may read.)
    let spans: Vec<(u64, u64)> = mem::MEM.lock().vmas.values().filter(|m| m.kind != mem::VmaKind::Reserved && m.prot & 3 != 0).map(|m| (m.start, m.end())).collect();
    let page = 4096u64;
    let host = |a: u64| ::platform::guestspace::host(a);
    let (mut hits, mut out, mut bytes) = (Vec::new(), String::new(), 0u64);
    let mut vec = vec![0u8; 1024];
    for &(lo, hi) in &spans {
        let mut a = lo & !(page - 1);
        while a < hi {
            // (Held while these pages are read: the title unmaps memory of its own accord.)
            let g = mem::MEM.lock();
            let end = g.vmas.values().find(|m| m.start <= a && a < m.end() && m.kind != mem::VmaKind::Reserved && m.prot & 3 != 0).map_or(a, |m| m.end().min(hi));
            if end == a {
                break;
            }
            let n = (end - a).div_ceil(page).min(1024);
            let known = unsafe { libc::mincore(host(a) as *mut libc::c_void, (n * page) as usize, vec.as_mut_ptr() as *mut _) } == 0;
            for k in (0..n).filter(|&k| known && vec[k as usize] & 1 != 0) {
                let at = a + k * page;
                let words = unsafe { std::slice::from_raw_parts(host(at) as *const u32, (page / 4) as usize) };
                bytes += page;
                for (i, &x) in words.iter().enumerate() {
                    for how in [SizeAs::U32, SizeAs::F32, SizeAs::U16] {
                        let (first, second) = how.words(w, h);
                        // (A pair across two pages is not looked for.)
                        if x == first && second.is_none_or(|y| words.get(i + 1) == Some(&y)) && hits.len() < 4096 {
                            let near: Vec<String> = words[i.saturating_sub(6)..(i + 10).min(words.len())].iter().map(|v| format!("{v:x}")).collect();
                            out.push_str(&format!("{} {:#x} {how:?} {}\n", hits.len(), at + 4 * i as u64, near.join(" ")));
                            hits.push((at + 4 * i as u64, how));
                        }
                    }
                }
            }
            drop(g);
            a += n * page;
        }
    }
    info!("findsize {w}x{h}: {} place(s) in {} MiB ({} ms)", hits.len(), bytes >> 20, t0.elapsed().as_millis());
    *SIZES.lock() = (hits, (w, h));
    let d = crate::run_dir().ok_or("no run directory")?;
    std::fs::write(d.join("sizes.txt"), out).map_err(|e| e.to_string())
}

/// `setsize`: a place that no longer holds the size found there is left alone.
fn set_size(from: usize, to: usize, w: u32, h: u32) -> Result<(), String> {
    let g = SIZES.lock();
    let (mut set, mut other) = (0, 0);
    for &(a, how) in g.0.iter().take(to).skip(from) {
        let (Some(was), new) = (size_at(a, how), how.words(w, h)) else { continue };
        if was != how.words(g.1.0, g.1.1) {
            other += 1;
            continue;
        }
        let p = ::platform::guestspace::host(a) as *mut u32;
        unsafe {
            p.write_volatile(new.0);
            if let Some(y) = new.1 {
                p.add(1).write_volatile(y);
            }
        }
        set += 1;
    }
    info!("setsize {from}..{to} {w}x{h}: {set} set, {other} no longer hold {}x{}", g.1.0, g.1.1);
    Ok(())
}

fn size_at(a: u64, how: SizeAs) -> Option<(u32, Option<u32>)> {
    if !(gpu::cp::guest_readable(a, 8) || mem::os_readable(a, 8)) {
        return None;
    }
    let p = ::platform::guestspace::host(a) as *const u32;
    Some(unsafe { (p.read_volatile(), (how != SizeAs::U16).then(|| p.add(1).read_volatile())) })
}

/// An address for the debug commands (`peek`, `watch`): hex, or `eboot+<hex>` (the main
/// executable's load address plus an offset), then `,<hex>` steps that each read the 8 bytes at
/// the address so far and add the offset: `eboot+330ccb0,720,e8` is a field of an object a field
/// of the object a global points to points to.
fn debug_addr(spec: &str) -> Result<u64, String> {
    let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).map_err(|_| format!("{s}: not hex"));
    let mut steps = spec.split(',');
    let first = steps.next().unwrap_or("");
    let mut a = match first.strip_prefix("eboot+") {
        Some(o) => crate::loader::main_module().ok_or("the executable is not loaded yet")?.base.wrapping_add(hex(o)?),
        None => hex(first)?,
    };
    for s in steps {
        if !(gpu::cp::guest_readable(a, 8) || mem::os_readable(a, 8)) {
            return Err(format!("{a:#x} is not readable"));
        }
        a = unsafe { (::platform::guestspace::host(a as u64) as *const u64).read_unaligned() }.wrapping_add(hex(s)?);
    }
    Ok(a)
}

fn page_hash(a: u64) -> u64 {
    let p = ::platform::guestspace::host(a as u64) as *const u64;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..512 {
        h = (h ^ unsafe { p.add(i).read_volatile() }).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Debug (finding the gameplay camera's frame): 4x4 f32 matrices in the
/// title's flexible memory whose upper 3x3 is a rotation about the vertical
/// axis only (rows [c 0 s] [0 1 0] [-s 0 c], 16 bytes apart, c*c + s*s = 1,
/// not the identity); logs each with c, s and its fourth row (translation),
/// at most 64.
fn fmat() -> Result<(), String> {
    let t0 = Instant::now();
    let spans: Vec<(u64, u64)> = mem::MEM.lock().vmas.values().filter(|m| m.kind == mem::VmaKind::Flexible && m.prot & 3 == 3).map(|m| (m.start, m.end())).collect();
    let rd = |a: u64| f32::from_bits(unsafe { (::platform::guestspace::host(a as u64) as *const u32).read_volatile() });
    let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
    let mut found: Vec<String> = Vec::new();
    let mut n = 0usize;
    for (lo, hi) in spans {
        let mut a = lo.next_multiple_of(16);
        while a + 64 <= hi {
            let (c, s) = (rd(a), rd(a + 8));
            if c.is_finite() && s.is_finite() && c.abs() <= 1.0 && s.abs() > 1e-3 && near(c * c + s * s, 1.0) && near(rd(a + 0x28), c) && near(rd(a + 0x20), -s) && near(rd(a + 0x14), 1.0) && near(rd(a + 4), 0.0) && near(rd(a + 0x10), 0.0) && near(rd(a + 0x18), 0.0) && near(rd(a + 0x24), 0.0) {
                n += 1;
                if found.len() < 64 {
                    found.push(format!("{a:#x} c {c:.5} s {s:.5} t ({:.3}, {:.3}, {:.3})", rd(a + 0x30), rd(a + 0x34), rd(a + 0x38)));
                }
            }
            a += 16;
        }
    }
    info!("fmat: {n} yaw matrices ({} ms): {}", t0.elapsed().as_millis(), found.join("; "));
    Ok(())
}

fn fscan(cmd: &str, arg: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let mut g = FSCAN.lock();
    if cmd == "start" {
        let spans: Vec<(u64, u64)> = mem::MEM.lock().vmas.values().filter(|m| m.kind == mem::VmaKind::Flexible && m.prot & 3 == 3).map(|m| (m.start, m.end())).collect();
        let mut st = FScan::default();
        for (lo, hi) in spans {
            let mut a = lo;
            while a + 4096 <= hi {
                st.pages.push((a, page_hash(a)));
                a += 4096;
            }
        }
        info!("fscan start: {} pages ({} ms)", st.pages.len(), t0.elapsed().as_millis());
        *g = Some(st);
        return Ok(());
    }
    let st = g.as_mut().ok_or("fscan start first")?;
    match cmd {
        "changed" | "same" => {
            let mut changed = std::collections::HashSet::new();
            for (a, h) in st.pages.iter_mut() {
                let n = page_hash(*a);
                if n != *h {
                    changed.insert(*a);
                    *h = n;
                }
            }
            let prev = st.cand.take().unwrap_or_else(|| st.pages.iter().map(|p| p.0).collect());
            let next: Vec<u64> = prev.into_iter().filter(|a| changed.contains(a) == (cmd == "changed")).collect();
            if next.len() <= FSCAN_COPY_PAGES {
                st.copy = next.iter().map(|&a| (a, unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, 4096) }.to_vec())).collect();
            }
            let listed = if next.len() <= 16 { format!(": {}", next.iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(" ")) } else { String::new() };
            info!("fscan {cmd}: {} pages changed, {} candidate pages{} ({} ms){listed}", changed.len(), next.len(), if next.len() <= FSCAN_COPY_PAGES { " (copied)" } else { "" }, t0.elapsed().as_millis());
            st.cand = Some(next);
            Ok(())
        }
        "floats" => {
            if st.copy.is_empty() {
                return Err("no copied pages (fscan same first)".into());
            }
            let mut found: Vec<(u64, f32, f32)> = Vec::new();
            for (&a, old) in st.copy.iter_mut() {
                let now = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, 4096) };
                for i in (0..4096).step_by(4) {
                    let (o, n) = (f32::from_le_bytes(old[i..i + 4].try_into().unwrap()), f32::from_le_bytes(now[i..i + 4].try_into().unwrap()));
                    let addr = a + i as u64;
                    if let Some(f) = &st.floats {
                        if f.binary_search(&addr).is_err() {
                            continue;
                        }
                    }
                    // Not plausible values: non-finite, huge, or tiny (integers
                    // and pointers read as floats).
                    let odd = |v: f32| !v.is_finite() || v.abs() > 1e5 || (v != 0.0 && v.abs() < 1e-6);
                    if odd(o) || odd(n) {
                        continue;
                    }
                    let keep = match arg {
                        "+" => n > o,
                        "-" => n < o,
                        "=" => n == o,
                        _ => n != o,
                    };
                    if keep {
                        found.push((addr, o, n));
                    }
                }
                old.copy_from_slice(now);
            }
            let list: Vec<String> = found.iter().take(48).map(|(a, o, n)| format!("{a:#x} {o} -> {n}")).collect();
            info!("fscan floats {arg}: {} candidates ({} ms): {}", found.len(), t0.elapsed().as_millis(), list.join(", "));
            st.floats = Some(found.iter().map(|f| f.0).collect());
            Ok(())
        }
        "reset" => {
            st.floats = None;
            info!("fscan reset: float candidates cleared");
            Ok(())
        }
        _ => Err("usage: fscan start|changed|same|floats [+|-|=|*]|reset".into()),
    }
}

pub fn thread_summary() -> String {
    thread_summary_ex(false)
}

pub fn thread_summary_ex(with_stacks: bool) -> String {
    let mut s = String::new();
    let list: Vec<&'static thread::GuestThread> = match thread::THREADS.try_lock() {
        Some(threads) => threads.iter().copied().collect(),
        None => return s,
    };
    for t in list {
        let state = match t.exited.try_lock() {
            Some(g) => match *g {
                Some(v) => format!("exited({v:#x}) at {:.3} s", t.exit_ms.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0),
                None => "running".into(),
            },
            None => "?".into(),
        };
        let tid = t.host_tid.load(std::sync::atomic::Ordering::Relaxed);
        s.push_str(&format!("    thread {} '{}' host-tid {} {}\n", t.id, t.name(), tid, state));
        if state == "running" {
            if let Some(w) = thread::describe_wait(t) {
                s.push_str(&format!("        {w}\n"));
            }
            let pending = t.exc_pending.load(std::sync::atomic::Ordering::Relaxed);
            if pending != 0 {
                s.push_str(&format!("        guest exceptions pending: {pending:#x}\n"));
            }
        }
        if with_stacks && state == "running" {
            if let Some(st) = exception::sample_thread(tid as u32, 16) {
                s.push_str(&format!("        {st}\n"));
            }
        }
    }
    // (Not before the Vulkan device exists: its sections read it. A preparation stopped 10 s in,
    // before the device, panicked here: "Vulkan not initialized", the other PC, 2026-11-21.)
    if crate::gpu::hal::ready() {
        s.push_str(&gpu::status_ex(with_stacks));
    } else {
        s.push_str("    gpu: no Vulkan device yet\n");
    }
    s.push_str(&format!("    {}\n", hle::kernel::guest_exception::stats()));
    s.push_str(&displayclock::status_line());
    if crate::gpu::hal::ready() {
        s.push_str(&gpu::present::stats_line());
    }
    s.push_str(&audio::status());
    s.push_str(&hle::libs::audio2::status());
    s.push_str(&hle::libs::ajm::status());
    s.push_str(&hle::libs::ngs2::status());
    s.push_str(&hle::libs::acm_conv::status());
    s.push_str(&hle::iostat::status());
    s
}
