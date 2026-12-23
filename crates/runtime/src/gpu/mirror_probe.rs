//! The mirror's separate check (issue #7). AMD's Windows driver 2.0.353 (an RX 6900 XT) faults
//! inside the vkCreateBuffer of front end 2's mirror (`resident::make_mirror`: 84 GiB, sparse
//! binding and residency) and takes the start down with it; 2.0.416 on an RX 9070 XT makes it.
//!
//! So before a start makes the mirror on AMD's Windows driver, a process of ours (`prism5
//! --probe-mirror`, `run_child`) opens the same device and makes what the start makes
//! (`resident::make_for_fe2`: the mirror, one page bound, written and read back through it, the
//! written-bit maps), one line before and after each call, and ends. A fault, a refusal or no end
//! within `PROBE_SECS`: front end 2 is off for this start (`DS_FE2=0`, for the processes it
//! starts too), one line in the log (`report`), and the game runs the slower way. The answer is
//! kept by the graphics devices and drivers Vulkan lists and by PriSm5's build
//! (`mirror-probe.txt` in the cache folder), so it is asked once; an answer out of time is kept
//! for this start only (a busy disk or a scanner can do that).
//!
//! When the answer is no, smaller forms are asked too, a process each (a fault ends one): the
//! mirror's buffer alone at 84, 42, 16 and 4 GiB, without residency, and for one queue family
//! (`FORMS`); each one's answer goes into the log's line, so a player's log says what their
//! driver can make.
//!
//! `DS_MIRROR_PROBE=0` never asks, `=1` asks on every driver and every start (kept answers
//! aside), `=crash` makes the separate process fault before it opens the device, as the driver
//! does (the failure path's test; not kept).

/// The separate process's exit codes: made, refused without a fault, out of time (its own limit).
pub const MADE: u32 = 0;
pub const REFUSED: u32 = 3;
pub const TIMED_OUT: u32 = 4;
/// Its own limit; the start waits a little longer.
pub const PROBE_SECS: u64 = 20;
/// STATUS_STACK_BUFFER_OVERRUN: a fail-fast, our own aborts' way out.
pub const FAST_FAIL: u32 = 0xC000_0409;
/// The answer, for the processes a start starts (the hosted game): "yes" or "no", a tab, the line.
pub const SAID_ENV: &str = "DS_MIRROR_PROBE_SAID";

/// The smaller forms (`--probe-mirror <form>`): the mirror's buffer alone, its size in GiB, with
/// sparse residency or not, shared by the queue families or for the main one alone.
pub const FORMS: [(&str, u64, bool, bool); 6] = [
    ("84", 84, true, true),
    ("42", 42, true, true),
    ("16", 16, true, true),
    ("4", 4, true, true),
    ("84-bound", 84, false, true),
    ("84-one-family", 84, true, false),
];

pub fn form(name: &str) -> Option<(u64, bool, bool)> {
    FORMS.iter().find(|f| f.0 == name).map(|f| (f.1, f.2, f.3))
}

/// A smaller form's answer for the line: made, refused, faulted or out of time.
pub fn form_word(end: &End) -> &'static str {
    match end {
        End::Ended(c) if *c == MADE => "made",
        End::Ended(_) => "refused",
        End::Faulted(_) => "faulted",
        End::Other(_) => "no answer",
    }
}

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
}

pub fn mode(v: Option<&str>) -> Mode {
    match v {
        Some("0") => Mode::Never,
        Some("1") => Mode::Always,
        Some("crash") => Mode::Crash,
        _ => Mode::Default,
    }
}

/// Whether to ask, by the Vulkan drivers' ids (`vk::DriverId` values; 1 is AMD's own).
pub fn asks(mode: Mode, drivers: &[i32]) -> bool {
    match mode {
        Mode::Never => false,
        Mode::Always | Mode::Crash => true,
        Mode::Default => drivers.contains(&1),
    }
}

/// The start's answer from the separate process's end: (the mirror allowed, kept for later starts).
pub fn verdict(end: &End, mode: Mode) -> (bool, bool) {
    let keep = !matches!(mode, Mode::Crash);
    match end {
        End::Ended(c) if *c == MADE => (true, keep),
        // (A fast fail, 0xC0000409, is how our own aborts end too, a panic among them: not
        // kept as the driver's answer, R2.)
        End::Faulted(FAST_FAIL) => (false, false),
        End::Ended(_) | End::Faulted(_) => (false, keep),
        End::Other(_) => (false, false),
    }
}

/// The kept answer for `key` in the kept file's text (`key`, a tab, yes or no, a tab, the line).
pub fn kept(text: &str, key: &str) -> Option<(bool, String)> {
    text.lines().filter_map(|l| {
        let mut f = l.splitn(3, '\t');
        let (k, a, line) = (f.next()?, f.next()?, f.next().unwrap_or(""));
        (k == key && (a == "yes" || a == "no")).then(|| (a == "yes", line.to_string()))
    }).last()
}

/// The kept file's text with `key`'s answer set (other keys' kept, the newest 16).
pub fn keep(text: &str, key: &str, yes: bool, line: &str) -> String {
    let mut lines: Vec<&str> = text.lines().filter(|l| !l.is_empty() && l.split('\t').next() != Some(key)).collect();
    let new = format!("{key}\t{}\t{}", if yes { "yes" } else { "no" }, line.replace(['\t', '\n', '\r'], " "));
    lines.push(&new);
    let from = lines.len().saturating_sub(16);
    lines[from..].join("\n") + "\n"
}

/// The log's line for the answer (`what`: how it ended, `last`: the separate process's last line).
pub fn line(end: &End, mode: Mode, secs: f32, last: &str) -> String {
    let (yes, keep) = verdict(end, mode);
    let how = match end {
        End::Ended(c) if *c == MADE => "made the mirror".to_string(),
        End::Ended(_) => "was refused".to_string(),
        End::Faulted(c) => format!("faulted (code {c:#x})"),
        End::Other(why) => why.clone(),
    };
    let then = if yes {
        "front end 2 on".to_string()
    } else {
        format!("front end 2 off for {} (the game runs the slower way; DS_FE2=1 forces it)", if keep { "this device, driver and build" } else { "this start" })
    };
    let last = if last.is_empty() { String::new() } else { format!("; its last line: '{last}'") };
    format!("mirror check: the separate process {how} in {secs:.2} s{last}: {then}{}", if mode == Mode::Crash { " (DS_MIRROR_PROBE=crash)" } else { "" })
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
            return said.starts_with("yes\t");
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
            && let Some((yes, l)) = kept(&text, &key)
        {
            return said(yes, &format!("{l} (asked before, kept in {})", file.display()));
        }
        let t0 = std::time::Instant::now();
        let (end, out) = run(mode, None);
        let secs = t0.elapsed().as_secs_f32();
        let last = out.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
        let l = line(&end, mode, secs, &last);
        let (yes, keep_it) = verdict(&end, mode);
        // (No, and kept: what this driver can make, each form in a process of its own.)
        let mut out = out;
        let l = if !yes && keep_it {
            let mut words = Vec::new();
            for f in FORMS {
                let (e, o) = run(mode, Some(f.0));
                words.push(format!("{} {}", f.0, form_word(&e)));
                out.push_str(&format!("--- form {}: {e:?}\n{o}", f.0));
            }
            format!("{l}; the mirror's buffer alone: {}", words.join(", "))
        } else {
            l
        };
        let _ = std::fs::create_dir_all(&cache);
        if keep_it {
            let _ = std::fs::write(&file, keep(&text, &key, yes, &l));
        }
        // (Every line of the separate process, for a player's report: which call it ended in.)
        let _ = std::fs::write(cache.join("mirror-probe-last.txt"), format!("{key}\n{l}\n{out}"));
        said(yes, &l)
    }

    /// The answer for this start and the processes it starts.
    fn said(yes: bool, l: &str) -> bool {
        // SAFETY: at the start, before the threads that read the environment.
        unsafe {
            std::env::set_var(SAID_ENV, format!("{}\t{l}", if yes { "yes" } else { "no" }));
            if !yes {
                std::env::set_var("DS_FE2", "0");
            }
        }
        yes
    }

    /// Runs `prism5 --probe-mirror` (front end 2 on for it, its output read) and waits up to
    /// `PROBE_SECS` and a little more.
    fn run(mode: Mode, form: Option<&str>) -> (End, String) {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => return (End::Other(format!("could not start ({e})")), String::new()),
        };
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--probe-mirror");
        if let Some(f) = form {
            cmd.arg(f);
        }
        cmd
            .env("DS_FE2", "1")
            .env_remove(SAID_ENV)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        if mode == Mode::Crash {
            cmd.env("DS_MIRROR_PROBE", "crash");
        }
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

    /// One smaller form: the mirror's buffer of `bytes`, sparse (with residency or not), shared by
    /// the queue families or the main one's alone, one page bound and its address read.
    fn make_form(bytes: u64, residency: bool, shared: bool, say: &dyn Fn(&str)) -> Result<(), String> {
        let c = super::super::vk::ctx();
        let flags = if residency { vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY } else { vk::BufferCreateFlags::SPARSE_BINDING };
        let mut bi = vk::BufferCreateInfo::default().size(bytes).usage(c.addressable(super::super::resident::mirror_usage())).flags(flags);
        if shared && c.families.len() > 1 {
            bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&c.families);
        }
        say(&format!("form: making a sparse buffer of {} GiB ({}, {})", bytes >> 30, if residency { "binding and residency" } else { "binding only" }, if shared && c.families.len() > 1 { "shared" } else { "one family" }));
        let buf = unsafe { c.device.create_buffer(&bi, None) }.map_err(|e| format!("vkCreateBuffer: {e}"))?;
        say("form: made");
        let r = (|| {
            let req = unsafe { c.device.get_buffer_memory_requirements(buf) };
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local memory type")?;
            // (Without residency every page must be bound before use; one is bound either way,
            // the call is what is asked about.)
            let mem = unsafe { c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.alignment).memory_type_index(ty), None) }.map_err(|e| format!("vkAllocateMemory: {e}"))?;
            say("form: binding one page");
            let bind = [vk::SparseMemoryBind::default().resource_offset(0).size(req.alignment).memory(mem)];
            let binds = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&bind)];
            let info = vk::BindSparseInfo::default().buffer_binds(&binds);
            let fence = super::super::hal::create_fence(false).map_err(|e| format!("vkCreateFence: {e}"))?;
            let r = {
                let q = c.queue.lock();
                unsafe { c.device.queue_bind_sparse(*q, &[info], fence) }
            };
            let r = r.map_err(|e| format!("vkQueueBindSparse: {e}")).and_then(|_| super::super::hal::wait_fence_done(fence, 5_000_000_000).map_err(|e| format!("bind fence: {e}")));
            super::super::hal::destroy_fence(fence);
            r?;
            say("form: one page bound");
            if c.device_addresses {
                say(&format!("form: device address {:#x}", super::super::hal::buffer_address(buf)));
            }
            Ok(())
        })();
        unsafe { c.device.destroy_buffer(buf, None) };
        r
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
        if let Some((gib, residency, shared)) = std::env::args().nth(2).as_deref().and_then(form) {
            match make_form(gib << 30, residency, shared, &say) {
                Ok(()) => end(MADE),
                Err(e) => {
                    say(&format!("refused: {e}"));
                    end(REFUSED)
                }
            }
        }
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
        // Made: on, kept. Refused or faulted: off, kept. Out of time or ended from outside: off,
        // this start only. The crash test: never kept.
        assert_eq!(verdict(&End::Ended(MADE), Mode::Default), (true, true));
        assert_eq!(verdict(&End::Ended(REFUSED), Mode::Default), (false, true));
        assert_eq!(verdict(&End::Faulted(0xC000_0005), Mode::Default), (false, true));
        assert_eq!(verdict(&End::Other("did not end within 20 s".into()), Mode::Default), (false, false));
        assert_eq!(verdict(&End::Faulted(0xC000_0005), Mode::Crash), (false, false));
        assert_eq!(verdict(&End::Faulted(FAST_FAIL), Mode::Default), (false, false));
        // The log's line names how it ended, its last line, and what follows.
        let l = line(&End::Faulted(0xC000_0005), Mode::Default, 1.5, "1.234 s mirror: making a sparse buffer of 84 GiB");
        assert!(l.contains("faulted (code 0xc0000005) in 1.50 s") && l.contains("'1.234 s mirror: making") && l.contains("front end 2 off for this device, driver and build"), "{l}");
        assert!(line(&End::Other("did not end within 20 s".into()), Mode::Default, 25.0, "").contains("front end 2 off for this start"));
        assert!(line(&End::Ended(MADE), Mode::Default, 0.8, "x").ends_with("front end 2 on"));
        // Kept answers: by key, the newest for a key, other keys left, tabs in a line flattened.
        let t = keep("", "a", false, "no\there");
        let t = keep(&t, "b", true, "fine");
        assert_eq!(kept(&t, "a"), Some((false, "no here".into())));
        let t = keep(&t, "a", true, "now fine");
        assert_eq!((kept(&t, "a"), kept(&t, "b"), kept(&t, "c")), (Some((true, "now fine".into())), Some((true, "fine".into())), None));
        assert_eq!(t.lines().count(), 2);
        let mut t = String::new();
        for i in 0..20 {
            t = keep(&t, &format!("k{i}"), true, "");
        }
        assert_eq!((t.lines().count(), kept(&t, "k3"), kept(&t, "k19").is_some()), (16, None, true));
        // The smaller forms by name, and their words in the line.
        assert_eq!((form("16"), form("84-bound"), form("84-one-family"), form("x")), (Some((16, true, true)), Some((84, false, true)), Some((84, true, false)), None));
        assert_eq!([form_word(&End::Ended(MADE)), form_word(&End::Ended(REFUSED)), form_word(&End::Faulted(0xC000_0005)), form_word(&End::Other(String::new()))], ["made", "refused", "faulted", "no answer"]);
    }
}
