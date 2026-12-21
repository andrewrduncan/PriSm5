//! Linux between-session filling of the recorded compute translation store.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(super) const WORKER: &str = "--post-exit-translation-worker";
// R2's paired CPU/I/O and restart gate controls enabling this for ordinary sessions.
const DEFAULT_ENABLED: bool = false;
const WALL_LIMIT: Duration = Duration::from_secs(15);
const CHECK_PERIOD: Duration = Duration::from_millis(25);

struct Handoff {
    coord: PathBuf,
    shaders: PathBuf,
}

static HANDOFF: OnceLock<Handoff> = OnceLock::new();

fn enabled() -> bool {
    match std::env::var("DS_POST_EXIT_PREBUILD").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => DEFAULT_ENABLED,
    }
}

fn coordinator(cache: &Path) -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from)
        .filter(|path| path.is_absolute()
            && path.metadata().is_ok_and(|m| m.is_dir() && m.uid() == unsafe { libc::geteuid() }))
        .and_then(|path| crate::platform::files::output_path(&path, &[]).ok())
        .unwrap_or_else(|| cache.to_owned())
}

fn open_lock(dir: &Path, name: &str) -> io::Result<File> {
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .mode(0o600).custom_flags(libc::O_NOFOLLOW).open(dir.join(name))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.uid() != unsafe { libc::geteuid() } {
        return Err(io::Error::other("invalid post-exit coordinator file"));
    }
    Ok(file)
}

fn lock(file: &File, operation: libc::c_int) -> io::Result<()> {
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

fn foreground_lock(file: &File, op: libc::c_int, kind: libc::c_int) -> io::Result<libc::c_short> {
    let mut region: libc::flock = unsafe { std::mem::zeroed() };
    region.l_type = kind as libc::c_short;
    region.l_whence = libc::SEEK_SET as libc::c_short;
    loop {
        if unsafe { libc::fcntl(file.as_raw_fd(), op, &mut region) } == 0 {
            return Ok(region.l_type);
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

fn idle(foreground: &File) -> bool {
    foreground_lock(foreground, libc::F_GETLK, libc::F_WRLCK)
        .is_ok_and(|kind| libc::c_int::from(kind) == libc::F_UNLCK)
}

/// Held for the foreground process's whole lifetime. A worker never holds an
/// exclusive foreground lock; it only asks whether a foreground lock exists.
pub(super) fn enter(cache: &Path, shaders: &Path, eligible: bool) -> Option<File> {
    let coord = coordinator(cache);
    let file = open_lock(&coord, "prism5-post-exit-foreground.lock").ok()?;
    foreground_lock(&file, libc::F_SETLK, libc::F_RDLCK).ok()?;
    if eligible && enabled() {
        let _ = HANDOFF.set(Handoff { coord, shaders: shaders.to_owned() });
    }
    Some(file)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Profile {
    image64: bool,
    buffer64: bool,
    float64: bool,
    native_float: u32,
    native_f16: bool,
    high_addresses: bool,
    mirror: bool,
    clock_div: u32,
    fixed: Option<[u64; 3]>,
}

impl Profile {
    fn current() -> Self {
        use rdna::translate as tr;
        Self {
            image64: tr::image_int64_atomics(),
            buffer64: tr::buffer_int64_atomics(),
            float64: tr::float64(),
            native_float: tr::native_float_session(),
            native_f16: tr::native_f16(),
            high_addresses: tr::high_addresses(),
            mirror: tr::mirror_pages(),
            clock_div: tr::shader_clock_div(),
            fixed: tr::fixed_addresses().map(|a| [a.zero, a.table, a.mirror]),
        }
    }

    fn apply(self) -> Result<(), String> {
        use rdna::translate as tr;
        tr::set_image_int64_atomics(self.image64);
        tr::set_buffer_int64_atomics(self.buffer64);
        tr::set_float64(self.float64);
        tr::set_native_float(self.native_float != 0);
        tr::set_native_f16(self.native_f16);
        tr::set_high_addresses(self.high_addresses);
        tr::set_mirror_pages(self.mirror);
        tr::set_shader_clock_div(self.clock_div);
        if let Some([zero, table, mirror]) = self.fixed {
            tr::set_fixed_addresses(tr::FixedAddresses { zero, table, mirror });
        }
        if tr::native_float_session() != self.native_float {
            return Err("post-exit translation profile mismatch".into());
        }
        Ok(())
    }
}

/// Start a detached CPU helper, with an inherited pidfd that becomes readable
/// only after this process has exited.
pub(super) fn spawn() -> Result<bool, String> {
    let Some(handoff) = HANDOFF.get() else { return Ok(false) };
    if !crate::gpu::fixedva::settled() || !crate::gpu::hal::ready()
        || !crate::gpu::trcache::post_exit_enabled() || !handoff.shaders.join("shader-specs.txt").is_file()
    {
        return Ok(false);
    }
    let Some(run_dir) = crate::run_dir() else { return Ok(false) };
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, std::process::id(), 0) };
    if pidfd < 0 {
        return Err(format!("pidfd_open: {}", io::Error::last_os_error()));
    }
    let parent = unsafe { File::from_raw_fd(pidfd as libc::c_int) };
    let log = File::create(run_dir.join("post-exit-translation.log")).map_err(|e| e.to_string())?;
    let profile = Profile::current();
    let mut command = Command::new("/proc/self/exe");
    command.arg(WORKER).arg(&handoff.coord).arg(&handoff.shaders)
        .arg(serde_json::to_string(&profile).map_err(|e| e.to_string())?)
        .env("DS_TR_NATIVE_FLOAT", profile.native_float.to_string())
        .stdin(Stdio::from(parent)).stdout(Stdio::null()).stderr(Stdio::from(log));
    unsafe {
        command.pre_exec(|| if libc::setsid() < 0 { Err(io::Error::last_os_error()) } else { Ok(()) });
    }
    command.spawn().map_err(|e| e.to_string())?;
    Ok(true)
}

fn wait_for_parent() -> Result<(), String> {
    let fd = libc::STDIN_FILENO;
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut stat) } != 0 || stat.st_mode & libc::S_IFMT == libc::S_IFDIR {
        return Err("post-exit worker requires an inherited pidfd".into());
    }
    // Signal zero validates the pidfd on both anon-inode and pidfs kernels.
    let result = unsafe { libc::syscall(libc::SYS_pidfd_send_signal, fd, 0, std::ptr::null::<libc::siginfo_t>(), 0) };
    if result < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::ESRCH) {
            return Err(format!("post-exit worker requires an inherited pidfd: {err}"));
        }
    }
    let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    if unsafe { libc::poll(&mut poll, 1, 5_000) } != 1 || poll.revents & libc::POLLIN == 0 {
        return Err("foreground process did not exit before the handoff deadline".into());
    }
    Ok(())
}

fn set_worker_limits() -> Result<(), String> {
    const LIMIT: libc::rlim_t = 1 << 30;
    let mut address = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // IOPRIO_WHO_PROCESS = 1; IOPRIO_CLASS_IDLE = 3.
    if unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19) != 0
            || libc::syscall(libc::SYS_ioprio_set, 1, 0, 3 << 13) != 0
            || libc::getrlimit(libc::RLIMIT_AS, &mut address) != 0
    } {
        return Err(format!("post-exit worker scheduling: {}", io::Error::last_os_error()));
    }
    address.rlim_cur = address.rlim_cur.min(LIMIT);
    if unsafe { libc::setrlimit(libc::RLIMIT_AS, &address) } != 0 {
        return Err(format!("post-exit worker memory limit: {}", io::Error::last_os_error()));
    }
    Ok(())
}

fn report(reason: &str, started: Instant) {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let _ = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let ms = |time: libc::timeval| time.tv_sec as u64 * 1_000 + time.tv_usec as u64 / 1_000;
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let bytes = |field: &str| io.lines().find_map(|line| line.strip_prefix(field)?.trim().parse::<u64>().ok()).unwrap_or(0);
    eprintln!("post-exit translation: {reason}; wall_ms={} cpu_ms={} read_bytes={} write_bytes={}",
        started.elapsed().as_millis(), ms(usage.ru_utime) + ms(usage.ru_stime),
        bytes("read_bytes:"), bytes("write_bytes:"));
}

pub(super) fn worker() -> Result<(), String> {
    wait_for_parent()?;
    set_worker_limits()?;
    let mut args = std::env::args_os().skip(2);
    let coord = PathBuf::from(args.next().ok_or("missing post-exit coordinator")?);
    let shaders = PathBuf::from(args.next().ok_or("missing post-exit shader cache")?);
    let profile: Profile = serde_json::from_str(args.next().as_deref().and_then(|v| v.to_str())
        .ok_or("missing post-exit translator profile")?).map_err(|e| e.to_string())?;
    let _running = open_lock(&coord, "prism5-post-exit-worker.lock").map_err(|e| e.to_string())?;
    let foreground = open_lock(&coord, "prism5-post-exit-foreground.lock").map_err(|e| e.to_string())?;
    if lock(&_running, libc::LOCK_EX | libc::LOCK_NB).is_err() || !idle(&foreground) {
        eprintln!("post-exit translation: yielded to another session or worker");
        return Ok(());
    }
    profile.apply()?;
    let started = Instant::now();
    std::thread::Builder::new().name("post-exit-watch".into()).spawn(move || loop {
        std::thread::sleep(CHECK_PERIOD);
        if started.elapsed() >= WALL_LIMIT || !idle(&foreground) {
            report(if started.elapsed() >= WALL_LIMIT { "wall budget" } else { "foreground resumed" }, started);
            // The foreground process never waits for this helper. Atomic store
            // replacement keeps prior entries intact if interrupted mid-write.
            unsafe { libc::_exit(0) };
        }
    }).map_err(|e| e.to_string())?;
    let result = crate::gpu::precompile::post_exit_translations(&shaders);
    report(if result.is_ok() { "complete" } else { "failed" }, started);
    result
}
