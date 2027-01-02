//! The mirror's separate check (issue #7). AMD's Windows driver 2.0.353 (an RX 6900 XT) faults
//! inside the vkCreateBuffer of front end 2's mirror (`resident::make_mirror`: 84 GiB, sparse
//! binding and residency) and takes the start down with it; 2.0.416 on an RX 9070 XT makes it.
//!
//! So before a start makes the mirror on AMD's Windows driver, a process of ours (`prism5
//! --probe-mirror`, `run_child`) opens the same device and makes what the start makes
//! (`resident::make_for_fe2`: the mirror, one page bound, written and read back through it, the
//! written-bit maps), one line before and after each call, and ends. It asks for the size the start
//! asks for, one and no other (`resident::range`: the player's choice, 84 GiB unless changed; with
//! 'off' nothing is asked). After a fault, a refusal or a panic it is asked a second time in the same
//! start: what else the PC does can decide it. After two, or no end within `PROBE_SECS`, front end 2
//! is off for this start (`DS_FE2=0`, for the processes it starts too), one line in the log (`report`)
//! names each try's end and the setting, and the game runs the slower way. Only a yes is kept, by the
//! size, the graphics devices and drivers Vulkan lists and PriSm5's build (`mirror-probe.txt` in the
//! cache folder); after a no the next start asks again, a quarter of a second a try.
//!
//! `DS_MIRROR_PROBE=0` never asks, `=1` asks on every driver and every start (kept answers
//! aside), `=crash` makes the separate process fault before it opens the device, as the driver
//! does, `=panic` makes it panic there (the failure path's tests; not kept).

use dsconfig::address_range::AddressRange;

/// The separate process's exit codes: made, refused without a fault, out of time (its own limit),
/// a panic of ours (its text is the last line; without the hook it would end as an abort does,
/// 0xc0000409, with nothing to tell it from the driver's).
pub const MADE: u32 = 0;
pub const REFUSED: u32 = 3;
pub const TIMED_OUT: u32 = 4;
pub const PANICKED: u32 = 5;
/// How often a start asks at most.
pub const TRIES: usize = 2;
/// Its own limit; the start waits a little longer.
pub const PROBE_SECS: u64 = 20;
/// The answer, for the processes a start starts (the hosted game): `yes` or `no`, a tab, the line.
pub const SAID_ENV: &str = "DS_MIRROR_PROBE_SAID";

/// How the separate process ended.
#[derive(Debug, Clone, PartialEq)]
pub enum End {
    /// `MADE`, `REFUSED` or `PANICKED`.
    Ended(u32),
    /// A fault's code (an NTSTATUS error, 0xC0000000 and up).
    Faulted(u32),
    /// Out of time, ended from outside, not started.
    Other(String),
}

/// What `DS_MIRROR_PROBE` asks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    /// On AMD's Windows driver, until a yes per size, devices, drivers and build.
    Default,
    Never,
    /// Every driver, every start.
    Always,
    /// The separate process faults first.
    Crash,
    /// The separate process panics first.
    Panic,
}

impl Mode {
    /// Of the failure path's tests.
    fn test(self) -> Option<&'static str> {
        match self {
            Mode::Crash => Some("crash"),
            Mode::Panic => Some("panic"),
            _ => None,
        }
    }
}

pub fn mode(v: Option<&str>) -> Mode {
    match v {
        Some("0") => Mode::Never,
        Some("1") => Mode::Always,
        Some("crash") => Mode::Crash,
        Some("panic") => Mode::Panic,
        _ => Mode::Default,
    }
}

/// Whether to ask, by the Vulkan drivers' ids (`vk::DriverId` values; 1 is AMD's own).
pub fn asks(mode: Mode, drivers: &[i32]) -> bool {
    match mode {
        Mode::Never => false,
        Mode::Always | Mode::Crash | Mode::Panic => true,
        Mode::Default => drivers.contains(&1),
    }
}

/// Whether the mirror was made.
pub fn made(end: &End) -> bool {
    *end == End::Ended(MADE)
}

/// One line of the separate process with its time, flushed, so that the last one names the call it
/// ended in; nothing in any other process.
pub fn step(s: &str) {
    use std::io::Write;
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    if super::upscale::HELPER.load(std::sync::atomic::Ordering::Relaxed) {
        let t = T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f32();
        let mut o = std::io::stdout().lock();
        let _ = writeln!(o, "{t:.3} s {s}");
        let _ = o.flush();
    }
}

/// Whether to ask again after `ends`. (Not after one out of time: that is `PROBE_SECS` of waiting.)
pub fn again(ends: &[End]) -> bool {
    ends.len() < TRIES && !matches!(ends.last(), Some(End::Ended(MADE) | End::Other(_)))
}

/// As handed to a start's processes; a yes is kept so too.
pub fn word(on: bool) -> &'static str {
    if on { "yes" } else { "no" }
}

/// The line of `key`'s kept yes in the kept file's text (`key`, a tab, `yes`, a tab, the line). A
/// no, as builds before this one kept them, counts for nothing.
pub fn kept(text: &str, key: &str) -> Option<String> {
    text.lines().filter_map(|l| {
        let mut f = l.splitn(3, '\t');
        let (k, a, line) = (f.next()?, f.next()?, f.next().unwrap_or(""));
        (k == key).then(|| (a == word(true)).then(|| line.to_string()))
    }).last().flatten()
}

/// The kept file's text with a yes for `key` (other keys' kept, the newest 16).
pub fn keep(text: &str, key: &str, line: &str) -> String {
    let mut lines: Vec<&str> = text.lines().filter(|l| !l.is_empty() && l.split('\t').next() != Some(key)).collect();
    let new = format!("{key}\t{}\t{}", word(true), line.replace(['\t', '\n', '\r'], " "));
    lines.push(&new);
    let from = lines.len().saturating_sub(16);
    lines[from..].join("\n") + "\n"
}

/// What to do about a range the driver doesn't make, for the log.
pub fn advice(size: AddressRange) -> &'static str {
    match size {
        AddressRange::Large => "a smaller graphics address range exists as a setting",
        _ => "the graphics address range is a setting",
    }
}

/// The log's line for the answer. `tries`: each time asked, how the separate process ended and its
/// last line; `secs`: all of them.
pub fn line(tries: &[(End, String)], size: AddressRange, mode: Mode, secs: f32) -> String {
    let how: Vec<String> = tries.iter().map(|(end, last)| {
        let how = match end {
            End::Ended(MADE) => "made the mirror".to_string(),
            End::Ended(PANICKED) => "panicked".to_string(),
            End::Ended(_) => "was refused".to_string(),
            End::Faulted(c) => format!("faulted (code {c:#x})"),
            End::Other(why) => why.clone(),
        };
        if last.is_empty() { how } else { format!("{how} (its last line: '{last}')") }
    }).collect();
    let then = if tries.last().is_some_and(|t| made(&t.0)) {
        "front end 2 on".to_string()
    } else {
        format!("front end 2 off for this start (the game runs the slower way; the next start asks again; {}; DS_FE2=1 forces it)", advice(size))
    };
    let test = mode.test().map_or(String::new(), |t| format!(" (DS_MIRROR_PROBE={t})"));
    let times = if tries.len() > 1 { format!("asked {} times, ", tries.len()) } else { String::new() };
    format!("mirror check: the separate process for {} GiB, {times}{} in {secs:.2} s: {then}{test}", size.key(), how.join(", then "))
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
    let Ok(said) = std::env::var(SAID_ENV) else {
        if super::resident::range() == AddressRange::Off {
            crate::info!("front end 2 off: the graphics address range is off in the settings (the game runs the slower way)");
        }
        return;
    };
    match said.split_once('\t') {
        Some(("yes", l)) => crate::info!("{l}"),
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
    use std::io::Read;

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
        let size = super::super::resident::range();
        let key = format!("{} GiB; {}; {}", size.key(), build(), devs.iter().map(|d| d.0.as_str()).collect::<Vec<_>>().join("; "));
        // (Not `crate::paths()`: asked before the arguments are read, and that would fix the
        // folders before a self-play's own are set.)
        let cache = dsconfig::paths::Paths::current().cache;
        let file = cache.join("mirror-probe.txt");
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        if mode == Mode::Default
            && let Some(l) = kept(&text, &key)
        {
            return said(true, &format!("{l} (asked before, kept in {})", file.display()));
        }
        let t0 = std::time::Instant::now();
        let (mut ends, mut tries, mut all) = (Vec::new(), Vec::new(), String::new());
        while ends.is_empty() || again(&ends) {
            let (end, out) = run(mode, size);
            let last = out.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
            all += &format!("-- try {}: {end:?}\n{out}", ends.len() + 1);
            ends.push(end.clone());
            tries.push((end, last));
        }
        let on = ends.last().is_some_and(made);
        let l = line(&tries, size, mode, t0.elapsed().as_secs_f32());
        let _ = std::fs::create_dir_all(&cache);
        if on && mode.test().is_none() {
            let _ = std::fs::write(&file, keep(&text, &key, &l));
        }
        // (Every line of the separate process, for a player's report: which call it ended in.)
        let _ = std::fs::write(cache.join("mirror-probe-last.txt"), format!("{key}\n{l}\n{all}"));
        said(on, &l)
    }

    /// The answer for this start and the processes it starts.
    fn said(on: bool, l: &str) -> bool {
        // SAFETY: at the start, before the threads that read the environment.
        unsafe {
            std::env::set_var(SAID_ENV, format!("{}\t{l}", word(on)));
            if !on {
                std::env::set_var("DS_FE2", "0");
            }
        }
        if !on {
            super::super::resident::note_range(false);
        }
        on
    }

    /// Runs `prism5 --probe-mirror` for `size` (front end 2 on for it, its output read) and
    /// waits up to `PROBE_SECS` and a little more.
    fn run(mode: Mode, size: AddressRange) -> (End, String) {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => return (End::Other(format!("could not start ({e})")), String::new()),
        };
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--probe-mirror")
            .env("DS_FE2", "1")
            .env("DS_BLOCK_GIB", size.key())
            .env_remove(SAID_ENV)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW);
        cmd.env("DS_MIRROR_PROBE", mode.test().unwrap_or("0"));
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return (End::Other(format!("could not start ({e})")), String::new()),
        };
        // (Its error output too: what the C++ runtime or a driver says before it aborts.)
        let read = |o: Option<Box<dyn Read + Send>>| {
            std::thread::spawn(move || {
                let mut b = Vec::new();
                if let Some(mut o) = o {
                    let _ = o.read_to_end(&mut b);
                }
                String::from_utf8_lossy(&b).into_owned()
            })
        };
        let out = read(child.stdout.take().map(|o| Box::new(o) as _));
        let err = read(child.stderr.take().map(|o| Box::new(o) as _));
        let t0 = std::time::Instant::now();
        let end = loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let code = status.code().map_or(u32::MAX, |c| c as u32);
                    break match code {
                        MADE | REFUSED | PANICKED => End::Ended(code),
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
        // (The error output first: the last line stays the step it ended in.)
        let err: String = err.join().unwrap_or_default().lines().map(|l| format!("error output: {l}\n")).collect();
        (end, err + &out.join().unwrap_or_default())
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
        // (`step` speaks in this process.)
        crate::gpu::upscale::HELPER.store(true, std::sync::atomic::Ordering::Relaxed);
        let say = step;
        let end = |code: u32| -> ! {
            unsafe { TerminateProcess(GetCurrentProcess(), code) };
            std::process::exit(code as i32)
        };
        // (The start's own hook isn't set here, and the build aborts on a panic: said on one line.)
        std::panic::set_hook(Box::new(move |info| {
            say(&format!("panic: {}", info.to_string().replace(['\r', '\n'], " ")));
            unsafe { TerminateProcess(GetCurrentProcess(), PANICKED) };
        }));
        // (A start's clock, 0.1 s to calibrate: a step here that takes long is noted as a hitch
        // (`hitch::note_since`), which reads it. Without it a slow bind panicked, a fast one didn't:
        // on a busy PC 180 of 489 checks.)
        crate::hle::kernel::time::init();
        let test = mode(std::env::var("DS_MIRROR_PROBE").ok().as_deref());
        if test == Mode::Panic {
            panic!("a test (DS_MIRROR_PROBE=panic)");
        }
        if test == Mode::Crash {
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
    fn the_mirror_check_asks_on_amds_windows_driver_twice_at_most_and_keeps_only_a_yes() {
        // Who is asked: AMD's own driver (id 1) by default, nobody with 0, everybody with 1.
        assert!(asks(Mode::Default, &[4, 1]));
        assert!(!asks(Mode::Default, &[3, 4]));
        assert!(!asks(Mode::Never, &[1]));
        assert!(asks(Mode::Always, &[4]) && asks(Mode::Crash, &[]));
        assert_eq!((mode(None), mode(Some("0")), mode(Some("1")), mode(Some("crash"))), (Mode::Default, Mode::Never, Mode::Always, Mode::Crash));
        assert_eq!(mode(Some("panic")).test(), Some("panic"));
        // Asked again after a fault, a refusal or a panic, once; not after a yes or one out of time.
        let (yes, refused, fault, late) = (End::Ended(MADE), End::Ended(REFUSED), End::Faulted(0xC000_0005), End::Other("did not end within 20 s".into()));
        assert!([&refused, &fault, &End::Ended(PANICKED)].iter().all(|e| again(&[(*e).clone()]) && !made(e)));
        assert!(made(&yes) && !again(&[yes.clone()]) && !again(&[late.clone()]) && !again(&[fault.clone(), fault.clone()]));
        // The log's line names the size, how often it was asked, each end with its last line, what
        // follows and the setting; a smaller size is named only where there is one.
        let bind = "0.077 s mirror: binding its last page".to_string();
        let l = line(&[(End::Faulted(0xC000_0409), bind.clone()), (yes.clone(), "0.1 s made: it".into())], AddressRange::Large, Mode::Default, 0.4);
        assert!(l.contains("for 84 GiB, asked 2 times, faulted (code 0xc0000409) (its last line: '0.077 s mirror: binding") && l.contains(", then made the mirror") && l.ends_with("front end 2 on"), "{l}");
        let l = line(&[(fault.clone(), bind.clone()), (fault.clone(), bind)], AddressRange::Large, Mode::Default, 0.5);
        assert!(l.contains("off for this start") && l.contains("the next start asks again") && l.contains("a smaller graphics address range exists as a setting"), "{l}");
        let l = line(&[(late, String::new())], AddressRange::Small, Mode::Crash, 20.0);
        assert!(l.contains("for 42 GiB, did not end") && !l.contains("times") && !l.contains("a smaller") && l.ends_with("(DS_MIRROR_PROBE=crash)"), "{l}");
        // Kept: a yes by key, the newest for a key, other keys left, tabs in a line flattened. A no
        // from an older build's file isn't one, and a yes takes its place.
        let t = "a\tno\tfaulted once\n";
        assert_eq!(kept(t, "a"), None);
        let t = keep(&keep(t, "b", "fine"), "a", "now\tfine");
        assert_eq!((kept(&t, "a"), kept(&t, "b"), kept(&t, "c")), (Some("now fine".into()), Some("fine".into()), None));
        assert_eq!(t.lines().count(), 2);
        let mut t = String::new();
        for i in 0..20 {
            t = keep(&t, &format!("k{i}"), "");
        }
        assert_eq!((t.lines().count(), kept(&t, "k3"), kept(&t, "k19").is_some()), (16, None, true));
    }
}
