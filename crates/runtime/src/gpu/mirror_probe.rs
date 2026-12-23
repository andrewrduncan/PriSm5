//! The mirror's separate check (issue #7). AMD's Windows driver 2.0.353 (an RX 6900 XT) faults
//! inside the vkCreateBuffer of front end 2's mirror (`resident::make_mirror`: 84 GiB, sparse
//! binding and residency) and takes the start down with it; 2.0.416 on an RX 9070 XT makes it.
//!
//! So before a start makes the mirror on AMD's Windows driver, a process of ours (`prism5
//! --probe-mirror`, `run_child`) opens the same device and makes what the start makes
//! (`resident::make_for_fe2`: the mirror, one page bound, written and read back through it, the
//! written-bit maps), one line before and after each call, and ends. It asks for the block's large
//! size; after a fault, a refusal or no answer another process asks for the small one (`DS_BLOCK_GIB`,
//! `resident::make_mirror`), which the start then makes. Neither, or no end within `PROBE_SECS`:
//! front end 2 is off for this start (`DS_FE2=0`, for the processes it starts too), one line in the
//! log (`report`), and the game runs the slower way. The answer is
//! kept by the graphics devices and drivers Vulkan lists and by PriSm5's build
//! (`mirror-probe.txt` in the cache folder), so it is asked once; an answer out of time is kept
//! for this start only (a busy disk or a scanner can do that).
//!
//! `DS_MIRROR_PROBE=0` never asks, `=1` asks on every driver and every start (kept answers
//! aside), `=crash` makes the separate process fault before it opens the device, as the driver
//! does (the failure path's test; not kept), `=crash84` only the process asked for the large size
//! (the small one's path on a driver that makes both; not kept).

/// The separate process's exit codes: made, refused without a fault, out of time (its own limit).
pub const MADE: u32 = 0;
pub const REFUSED: u32 = 3;
pub const TIMED_OUT: u32 = 4;
/// Its own limit; the start waits a little longer.
pub const PROBE_SECS: u64 = 20;
/// The answer, for the processes a start starts (the hosted game): `Answer::word`, a tab, the line.
pub const SAID_ENV: &str = "DS_MIRROR_PROBE_SAID";

/// How the separate process ended.
#[derive(Debug, Clone, PartialEq)]
pub enum End {
    /// `MADE` or `REFUSED`.
    Ended(u32),
    /// A fault's code (an NTSTATUS error, 0xC0000000 and up).
    Faulted(u32),
    /// Out of time, ended from outside, not started.
    Other(String),
}

/// What `DS_MIRROR_PROBE` asks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    /// On AMD's Windows driver, once per devices, drivers and build.
    Default,
    Never,
    /// Every driver, every start.
    Always,
    /// The separate process faults first.
    Crash,
    /// Only the one asked for the large size.
    CrashLarge,
}

pub fn mode(v: Option<&str>) -> Mode {
    match v {
        Some("0") => Mode::Never,
        Some("1") => Mode::Always,
        Some("crash") => Mode::Crash,
        Some("crash84") => Mode::CrashLarge,
        _ => Mode::Default,
    }
}

/// Whether to ask, by the Vulkan drivers' ids (`vk::DriverId` values; 1 is AMD's own).
pub fn asks(mode: Mode, drivers: &[i32]) -> bool {
    match mode {
        Mode::Never => false,
        Mode::Always | Mode::Crash | Mode::CrashLarge => true,
        Mode::Default => drivers.contains(&1),
    }
}

/// What a start may make.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Answer {
    /// The block in its large size (and the small one should that be refused after all).
    Large,
    /// The small one alone.
    Small,
    /// No mirror: front end 2 off.
    Off,
}

impl Answer {
    /// As kept and as handed to a start's processes.
    pub fn word(self) -> &'static str {
        match self {
            Answer::Large => "yes",
            Answer::Small => "42",
            Answer::Off => "no",
        }
    }

    pub fn of(word: &str) -> Option<Answer> {
        [Answer::Large, Answer::Small, Answer::Off].into_iter().find(|a| a.word() == word)
    }
}

/// Whether to ask for the small size after the large one ended so: whatever way it wasn't made.
pub fn asks_small(large: &End) -> bool {
    *large != End::Ended(MADE)
}

/// The start's answer from the separate processes' ends (the large size's, then the small one's if
/// asked): (what it may make, kept for later starts). An answer out of time is no answer of the
/// driver's: whatever follows from it holds for this start only.
pub fn verdict(large: &End, small: Option<&End>, mode: Mode) -> (Answer, bool) {
    let timely = !matches!(large, End::Other(_)) && !matches!(small, Some(End::Other(_)));
    let keep = timely && !matches!(mode, Mode::Crash | Mode::CrashLarge);
    let answer = match (large, small) {
        (End::Ended(c), _) if *c == MADE => Answer::Large,
        (_, Some(End::Ended(c))) if *c == MADE => Answer::Small,
        _ => Answer::Off,
    };
    (answer, keep)
}

/// The kept answer for `key` in the kept file's text (`key`, a tab, `Answer::word`, a tab, the line).
pub fn kept(text: &str, key: &str) -> Option<(Answer, String)> {
    text.lines().filter_map(|l| {
        let mut f = l.splitn(3, '\t');
        let (k, a, line) = (f.next()?, f.next()?, f.next().unwrap_or(""));
        (k == key).then(|| Answer::of(a)).flatten().map(|a| (a, line.to_string()))
    }).last()
}

/// The kept file's text with `key`'s answer set (other keys' kept, the newest 16).
pub fn keep(text: &str, key: &str, answer: Answer, line: &str) -> String {
    let mut lines: Vec<&str> = text.lines().filter(|l| !l.is_empty() && l.split('\t').next() != Some(key)).collect();
    let new = format!("{key}\t{}\t{}", answer.word(), line.replace(['\t', '\n', '\r'], " "));
    lines.push(&new);
    let from = lines.len().saturating_sub(16);
    lines[from..].join("\n") + "\n"
}

/// How one separate process ended, for the log (`last`: its last line).
pub fn how(gib: u32, end: &End, secs: f32, last: &str) -> String {
    let how = match end {
        End::Ended(c) if *c == MADE => "made the mirror".to_string(),
        End::Ended(_) => "was refused".to_string(),
        End::Faulted(c) => format!("faulted (code {c:#x})"),
        End::Other(why) => why.clone(),
    };
    let last = if last.is_empty() { String::new() } else { format!("; its last line: '{last}'") };
    format!("the separate process for {gib} GiB {how} in {secs:.2} s{last}")
}

/// The log's line for the answer (`hows`: [`how`] of each process asked).
pub fn line(answer: Answer, keep: bool, mode: Mode, hows: &str) -> String {
    let then = match answer {
        Answer::Large => "front end 2 on".to_string(),
        Answer::Small => "front end 2 on with the small mirror (42 GiB)".to_string(),
        Answer::Off => format!("front end 2 off for {} (the game runs the slower way; DS_FE2=1 forces it)", if keep { "this device, driver and build" } else { "this start" }),
    };
    let test = match mode {
        Mode::Crash => " (DS_MIRROR_PROBE=crash)",
        Mode::CrashLarge => " (DS_MIRROR_PROBE=crash84)",
        _ => "",
    };
    format!("mirror check: {hows}: {then}{test}")
}

/// Whether front end 2 may make its mirror on this PC (`fe2::wanted`'s default): asked of a
/// separate process where `asks`, else yes.
#[cfg(not(all(windows, gpu_vulkan, not(test))))]
pub fn allows() -> bool {
    true
}

#[cfg(all(windows, gpu_vulkan, not(test)))]
pub fn allows() -> bool {
    win::allows()
}

/// The answer's line, once, into the log (the start that asked had no log yet).
pub fn report() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Ok(said) = std::env::var(SAID_ENV) else { return };
    match said.split_once('\t') {
        Some(("yes" | "42", l)) => crate::info!("{l}"),
        Some((_, l)) => crate::warn!("{l}"),
        None => {}
    }
}

#[cfg(all(windows, gpu_vulkan))]
pub use win::run_child;

#[cfg(all(windows, gpu_vulkan))]
mod win {
    use super::*;
    use ash::vk;
    use std::ffi::CStr;
    use std::io::{Read, Write};

    /// The Vulkan devices' (key part, driver id), from an instance of its own.
    fn devices() -> Result<Vec<(String, i32)>, String> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("no Vulkan loader ({e})"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("vkCreateInstance: {e}"))?;
            let mut out = Vec::new();
            for pd in instance.enumerate_physical_devices().unwrap_or_default() {
                let mut dp = vk::PhysicalDeviceDriverProperties::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dp);
                instance.get_physical_device_properties2(pd, &mut p2);
                let p = p2.properties;
                let name = CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().into_owned();
                let info = CStr::from_ptr(dp.driver_info.as_ptr()).to_string_lossy().into_owned();
                out.push((format!("{name} {:04x}:{:04x} driver {} {:#x} {info}", p.vendor_id, p.device_id, dp.driver_id.as_raw(), p.driver_version), dp.driver_id.as_raw()));
            }
            instance.destroy_instance(None);
            out.sort();
            Ok(out)
        }
    }

    /// PriSm5's build: its version and this program file's size and time.
    fn build() -> String {
        let m = std::env::current_exe().ok().and_then(|e| std::fs::metadata(e).ok());
        let t = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        format!("PriSm5 {} {} {t}", env!("PRISM5_VERSION"), m.map_or(0, |m| m.len()))
    }

    pub fn allows() -> bool {
        // (The hosted game and the start's other processes: their start asked.)
        if let Ok(said) = std::env::var(SAID_ENV) {
            return !said.starts_with("no\t");
        }
        let mode = mode(std::env::var("DS_MIRROR_PROBE").ok().as_deref());
        if mode == Mode::Never {
            return true;
        }
        let devs = match devices() {
            Ok(d) => d,
            // (No Vulkan here: the start fails at its device whatever this says.)
            Err(_) => return true,
        };
        if !asks(mode, &devs.iter().map(|d| d.1).collect::<Vec<_>>()) {
            return true;
        }
        let key = format!("{}; {}", build(), devs.iter().map(|d| d.0.as_str()).collect::<Vec<_>>().join("; "));
        // (Not `crate::paths()`: asked before the arguments are read, and that would fix the
        // folders before a self-play's own are set.)
        let cache = dsconfig::paths::Paths::current().cache;
        let file = cache.join("mirror-probe.txt");
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        if mode == Mode::Default
            && let Some((answer, l)) = kept(&text, &key)
        {
            return said(answer, &format!("{l} (asked before, kept in {})", file.display()));
        }
        let mut hows = Vec::new();
        let mut out = String::new();
        let mut ask = |gib: u32| {
            let t0 = std::time::Instant::now();
            let (end, said) = run(mode, gib);
            let last = said.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
            hows.push(how(gib, &end, t0.elapsed().as_secs_f32(), &last));
            out += &format!("{gib} GiB:\n{said}");
            end
        };
        let large = ask(84);
        let small = asks_small(&large).then(|| ask(42));
        let (answer, keep_it) = verdict(&large, small.as_ref(), mode);
        let l = line(answer, keep_it, mode, &hows.join("; "));
        let _ = std::fs::create_dir_all(&cache);
        if keep_it {
            let _ = std::fs::write(&file, keep(&text, &key, answer, &l));
        }
        // (Every line of the separate process, for a player's report: which call it ended in.)
        let _ = std::fs::write(cache.join("mirror-probe-last.txt"), format!("{key}\n{l}\n{out}"));
        said(answer, &l)
    }

    /// The answer for this start and the processes it starts.
    fn said(answer: Answer, l: &str) -> bool {
        // SAFETY: at the start, before the threads that read the environment.
        unsafe {
            std::env::set_var(SAID_ENV, format!("{}\t{l}", answer.word()));
            match answer {
                Answer::Large => {}
                Answer::Small => std::env::set_var("DS_BLOCK_GIB", "42"),
                Answer::Off => std::env::set_var("DS_FE2", "0"),
            }
        }
        answer != Answer::Off
    }

    /// Runs `prism5 --probe-mirror` for the block of `gib` GiB (front end 2 on for it, its output read) and waits up to
    /// `PROBE_SECS` and a little more.
    fn run(mode: Mode, gib: u32) -> (End, String) {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => return (End::Other(format!("could not start ({e})")), String::new()),
        };
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--probe-mirror")
            .env("DS_FE2", "1")
            .env("DS_BLOCK_GIB", gib.to_string())
            .env_remove(SAID_ENV)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        let crash = mode == Mode::Crash || mode == Mode::CrashLarge && gib == 84;
        cmd.env("DS_MIRROR_PROBE", if crash { "crash" } else { "0" });
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return (End::Other(format!("could not start ({e})")), String::new()),
        };
        let mut stdout = child.stdout.take();
        let reader = std::thread::spawn(move || {
            let mut s = String::new();
            if let Some(o) = stdout.as_mut() {
                let _ = o.read_to_string(&mut s);
            }
            s
        });
        let t0 = std::time::Instant::now();
        let end = loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let code = status.code().map_or(u32::MAX, |c| c as u32);
                    break match code {
                        MADE | REFUSED => End::Ended(code),
                        TIMED_OUT => End::Other(format!("did not end within {PROBE_SECS} s")),
                        c if c >= 0xC000_0000 && c != u32::MAX => End::Faulted(c),
                        c => End::Other(format!("was ended from outside (code {c:#x})")),
                    };
                }
                Ok(None) if t0.elapsed() < std::time::Duration::from_secs(PROBE_SECS + 5) => std::thread::sleep(std::time::Duration::from_millis(10)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break End::Other(format!("did not end within {PROBE_SECS} s"));
                }
                Err(e) => break End::Other(format!("could not be waited for ({e})")),
            }
        };
        (end, reader.join().unwrap_or_default())
    }

    /// `prism5 --probe-mirror` (`main`, before anything else of a start): opens the device a start
    /// opens and makes what front end 2 makes there (`resident::make_for_fe2_noted`), a line
    /// before and after each call, flushed, so the last line names the call it ended in. Ends
    /// itself at `PROBE_SECS` (`TIMED_OUT`); no exit code of the driver's runs.
    pub fn run_child() -> ! {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        unsafe {
            use windows_sys::Win32::System::Diagnostics::Debug::{SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX};
            SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
        }
        std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_secs(PROBE_SECS));
            unsafe { TerminateProcess(GetCurrentProcess(), TIMED_OUT) };
        });
        let t0 = std::time::Instant::now();
        let say = move |s: &str| {
            let mut o = std::io::stdout().lock();
            let _ = writeln!(o, "{:.3} s {s}", t0.elapsed().as_secs_f32());
            let _ = o.flush();
        };
        let end = |code: u32| -> ! {
            unsafe { TerminateProcess(GetCurrentProcess(), code) };
            std::process::exit(code as i32)
        };
        // (No Streamline in it: `upscale::HELPER`.)
        crate::gpu::upscale::HELPER.store(true, std::sync::atomic::Ordering::Relaxed);
        if mode(std::env::var("DS_MIRROR_PROBE").ok().as_deref()) == Mode::Crash {
            say("crash test (DS_MIRROR_PROBE=crash): reading address 0x50");
            // SAFETY: none; the fault is the test.
            unsafe { std::ptr::read_volatile(0x50 as *const u64) };
        }
        say("device: opening");
        if let Err(e) = crate::gpu::hal::init() {
            say(&format!("device: refused: {e}"));
            end(REFUSED);
        }
        let c = super::super::vk::ctx();
        say(&format!(
            "device: {} opened; sparse buffers {}, sparse address space {} GiB, queue families {:?}",
            c.device_name,
            if c.sparse_buffers { "on" } else { "off" },
            c.limits.sparse_address_space_size >> 30,
            c.families
        ));
        say(&format!("device: {}", c.buffer_limits()));
        match super::super::resident::make_for_fe2_noted(&say) {
            Ok(s) => {
                say(&format!("made: {s}"));
                end(MADE)
            }
            Err(e) => {
                say(&format!("refused: {e}"));
                end(REFUSED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mirror_check_asks_on_amds_windows_driver_once_and_keeps_only_a_real_answer() {
        // Who is asked: AMD's own driver (id 1) by default, nobody with 0, everybody with 1.
        assert!(asks(Mode::Default, &[4, 1]));
        assert!(!asks(Mode::Default, &[3, 4]));
        assert!(!asks(Mode::Never, &[1]));
        assert!(asks(Mode::Always, &[4]) && asks(Mode::Crash, &[]));
        assert_eq!((mode(None), mode(Some("0")), mode(Some("1")), mode(Some("crash"))), (Mode::Default, Mode::Never, Mode::Always, Mode::Crash));
        assert_eq!((mode(Some("crash84")), asks(Mode::CrashLarge, &[])), (Mode::CrashLarge, true));
        // The large size made: on, kept, nothing more asked. Refused, faulted or out of time: the
        // small one is asked, and what it answers holds. An answer out of time, of either: for this
        // start only. The crash tests: never kept.
        let (made, refused, fault, late) = (End::Ended(MADE), End::Ended(REFUSED), End::Faulted(0xC000_0005), End::Other("did not end within 20 s".into()));
        assert!(!asks_small(&made) && asks_small(&refused) && asks_small(&fault) && asks_small(&late));
        assert_eq!(verdict(&made, None, Mode::Default), (Answer::Large, true));
        assert_eq!(verdict(&fault, Some(&made), Mode::Default), (Answer::Small, true));
        assert_eq!(verdict(&late, Some(&made), Mode::Default), (Answer::Small, false));
        assert_eq!(verdict(&refused, Some(&fault), Mode::Default), (Answer::Off, true));
        assert_eq!(verdict(&fault, Some(&late), Mode::Default), (Answer::Off, false));
        assert_eq!(verdict(&fault, Some(&fault), Mode::Crash), (Answer::Off, false));
        assert_eq!(verdict(&fault, Some(&made), Mode::CrashLarge), (Answer::Small, false));
        // The log's line names how each ended, its last line, and what follows.
        let h = how(84, &fault, 1.5, "1.234 s mirror: making the sparse buffer");
        assert!(h.contains("for 84 GiB faulted (code 0xc0000005) in 1.50 s") && h.contains("'1.234 s mirror: making"), "{h}");
        assert!(line(Answer::Off, true, Mode::Default, &h).contains("front end 2 off for this device, driver and build"));
        assert!(line(Answer::Off, false, Mode::Default, &h).contains("front end 2 off for this start"));
        assert!(line(Answer::Small, true, Mode::Default, &h).ends_with("front end 2 on with the small mirror (42 GiB)"));
        assert!(line(Answer::Large, true, Mode::Default, "x").ends_with("front end 2 on"));
        // Kept answers: by key, the newest for a key, other keys left, tabs in a line flattened.
        let t = keep("", "a", Answer::Off, "no\there");
        let t = keep(&t, "b", Answer::Large, "fine");
        assert_eq!(kept(&t, "a"), Some((Answer::Off, "no here".into())));
        let t = keep(&t, "a", Answer::Small, "now fine");
        assert_eq!((kept(&t, "a"), kept(&t, "b"), kept(&t, "c")), (Some((Answer::Small, "now fine".into())), Some((Answer::Large, "fine".into())), None));
        assert_eq!(t.lines().count(), 2);
        let mut t = String::new();
        for i in 0..20 {
            t = keep(&t, &format!("k{i}"), Answer::Large, "");
        }
        assert_eq!((t.lines().count(), kept(&t, "k3"), kept(&t, "k19").is_some()), (16, None, true));
    }
}
