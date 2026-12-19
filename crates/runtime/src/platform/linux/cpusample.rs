//! `cpusample <thread name prefix> [seconds] [event]` (control command): where this process's own
//! threads spend their processor time, by instruction. The kernel samples the threads
//! (`perf_event_open` on our own thread ids, user mode only: no signals, no stops, nothing to
//! install, allowed at `perf_event_paranoid` 2) and the addresses go to
//! `cpusample-<flip>.txt` in the run directory, one line per thread and address:
//! `<thread> <module>+<offset> <samples>`; `addr2line -i` on the same binary names them.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{fence, AtomicBool, Ordering};

/// Pages of a thread's ring, a power of two: two seconds of samples (the kernel allows each user
/// only so much memory for them).
const RING_PAGES: usize = 32;
const PAGE: usize = 4096;
/// Samples a second and thread.
const RATE: u64 = 4000;

/// `struct perf_event_attr` up to `clockid` and what follows it, zero here.
#[repr(C)]
#[derive(Default)]
struct Attr {
    kind: u32,
    size: u32,
    config: u64,
    sample_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    rest: [u64; 11],
}

const SAMPLE_IP: u64 = 1;
/// disabled 0, exclude_kernel 5, exclude_hv 6, freq 10.
const FLAGS: u64 = 1 | 1 << 5 | 1 << 6 | 1 << 10;
const RECORD_SAMPLE: u32 = 9;
const RECORD_LOST: u32 = 2;
/// `PERF_EVENT_IOC_ENABLE`, `PERF_EVENT_IOC_DISABLE`.
const IOC_ENABLE: libc::c_ulong = 0x2400;
const IOC_DISABLE: libc::c_ulong = 0x2401;

/// The event by its name: (type, config).
fn event(name: &str) -> Option<(u32, u64)> {
    match name {
        "cycles" => Some((0, 0)),
        "misses" => Some((0, 3)),
        // (Where the processor has no counters for us: the kernel's timer.)
        "clock" => Some((1, 0)),
        _ => None,
    }
}

struct Ring {
    fd: i32,
    base: *mut u8,
    name: String,
}

impl Ring {
    fn open(tid: i32, name: String, (kind, config): (u32, u64)) -> Result<Ring, std::io::Error> {
        let attr = Attr { kind, size: std::mem::size_of::<Attr>() as u32, config, sample_freq: RATE, sample_type: SAMPLE_IP, flags: FLAGS, ..Default::default() };
        // SAFETY: `attr` is as long as it says; the kernel only reads it.
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, &attr as *const Attr, tid, -1, -1, 8 /* FD_CLOEXEC */) } as i32;
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let len = (RING_PAGES + 1) * PAGE;
        // SAFETY: a new mapping of the event's own pages.
        let base = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        if base == libc::MAP_FAILED {
            let e = std::io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(e);
        }
        Ok(Ring { fd, base: base.cast(), name })
    }

    fn run(&self, on: bool) {
        // SAFETY: our own event.
        unsafe { libc::ioctl(self.fd, if on { IOC_ENABLE } else { IOC_DISABLE }, 0) };
    }

    /// The addresses sampled since the last call, into `out`; samples the kernel had no room for.
    fn drain(&self, out: &mut HashMap<u64, u32>) -> u64 {
        // `perf_event_mmap_page`: data_head at 1024, data_tail at 1032.
        // SAFETY: the mapping holds the control page and RING_PAGES of records; the kernel writes
        // records below the head it publishes and none above the tail we publish.
        unsafe {
            let head_at = self.base.add(1024) as *const u64;
            let tail_at = self.base.add(1032) as *mut u64;
            let head = std::ptr::read_volatile(head_at);
            fence(Ordering::Acquire);
            let tail = std::ptr::read_volatile(tail_at);
            let data = std::slice::from_raw_parts(self.base.add(PAGE) as *const u64, RING_PAGES * PAGE / 8);
            let lost = records(data, tail, head, |ip| *out.entry(ip).or_insert(0) += 1);
            fence(Ordering::Release);
            std::ptr::write_volatile(tail_at, head);
            lost
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: made by `open`.
        unsafe {
            libc::munmap(self.base.cast(), (RING_PAGES + 1) * PAGE);
            libc::close(self.fd);
        }
    }
}

/// Walks the records in bytes `from..to` of the ring `data` (its length a power of two in bytes;
/// records are whole 8-byte words): each sample's address to `f`; the samples lost.
fn records(data: &[u64], from: u64, to: u64, mut f: impl FnMut(u64)) -> u64 {
    let word = |at: u64| data[(at / 8) as usize & (data.len() - 1)];
    let (mut at, mut lost) = (from, 0);
    while at + 8 <= to {
        // type u32, misc u16, size u16
        let h = word(at);
        let size = h >> 48;
        if size < 8 {
            break;
        }
        match h as u32 {
            RECORD_SAMPLE if size >= 16 => f(word(at + 8)),
            RECORD_LOST if size >= 24 => lost += word(at + 16),
            _ => {}
        }
        at += size;
    }
    lost
}

/// The executable mappings of files: (start, end, the file's first address, name).
fn modules() -> Vec<(u64, u64, u64, String)> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut first: HashMap<String, u64> = HashMap::new();
    let mut v = Vec::new();
    for l in maps.lines() {
        let mut p = l.split_whitespace();
        let (Some(range), Some(prot), Some(path)) = (p.next(), p.next(), p.nth(3)) else { continue };
        let Some((s, e)) = range.split_once('-') else { continue };
        let (Ok(s), Ok(e)) = (u64::from_str_radix(s, 16), u64::from_str_radix(e, 16)) else { continue };
        let base = *first.entry(path.to_string()).or_insert(s);
        if prot.contains('x') {
            v.push((s, e, base, path.rsplit('/').next().unwrap_or(path).to_string()));
        }
    }
    v
}

/// Starts sampling the threads whose names begin with `prefix` for `seconds`; the file is written
/// when they are over. How many threads.
pub fn start(prefix: &str, seconds: u64, name: &str, dir: std::path::PathBuf, flip: u64) -> Result<usize, String> {
    static BUSY: AtomicBool = AtomicBool::new(false);
    let what = event(name).ok_or("events: cycles, misses, clock")?;
    if BUSY.swap(true, Ordering::AcqRel) {
        return Err("a sampling is still running".into());
    }
    let mut rings = Vec::new();
    let (mut err, mut left) = (None, 0);
    for e in std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten() {
        let Some(tid) = e.file_name().to_str().and_then(|t| t.parse::<i32>().ok()) else { continue };
        let Ok(comm) = std::fs::read_to_string(e.path().join("comm")) else { continue };
        let comm = comm.trim_end().replace(' ', "_");
        if comm.starts_with(prefix) {
            match Ring::open(tid, comm, what) {
                Ok(r) => rings.push(r),
                Err(e) => {
                    err = Some(e);
                    left += 1;
                }
            }
        }
    }
    if rings.is_empty() {
        BUSY.store(false, Ordering::Release);
        return Err(err.map_or(format!("no thread's name begins with {prefix}"), |e| format!("perf_event_open: {e}")));
    }
    let n = rings.len();
    let left = err.map_or(String::new(), |e| format!("; {left} THREADS LEFT OUT ({e})"));
    if !left.is_empty() {
        crate::warn!("cpusample: {n} threads sampled{left}");
    }
    struct Send_(Vec<Ring>);
    // SAFETY: the rings' mappings belong to whoever holds them.
    unsafe impl Send for Send_ {}
    let rings = Send_(rings);
    let name = name.to_string();
    let t = std::thread::Builder::new().name("cpusample".into()).spawn(move || {
        let rings = { rings }.0;
        rings.iter().for_each(|r| r.run(true));
        let t0 = std::time::Instant::now();
        let mut counts: Vec<HashMap<u64, u32>> = rings.iter().map(|_| HashMap::new()).collect();
        let mut lost = 0;
        while t0.elapsed().as_secs() < seconds {
            std::thread::sleep(std::time::Duration::from_millis(500));
            lost += rings.iter().zip(&mut counts).map(|(r, c)| r.drain(c)).sum::<u64>();
        }
        rings.iter().for_each(|r| r.run(false));
        lost += rings.iter().zip(&mut counts).map(|(r, c)| r.drain(c)).sum::<u64>();
        let mods = modules();
        let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default();
        let mut s = format!("# {exe}\n# {name}, {RATE} samples a second and thread, {seconds} s from flip {flip}, {lost} lost{left}\n");
        let mut total = 0u64;
        for (r, c) in rings.iter().zip(&counts) {
            for (ip, n) in c.iter().collect::<BTreeMap<_, _>>() {
                total += *n as u64;
                let at = mods.iter().find(|m| *ip >= m.0 && *ip < m.1).map_or(format!("?+{ip:#x}"), |m| format!("{}+{:#x}", m.3.replace(' ', "_"), ip - m.2));
                s.push_str(&format!("{} {at} {n}\n", r.name));
            }
        }
        let f = dir.join(format!("cpusample-{flip}.txt"));
        match std::fs::write(&f, s) {
            Ok(()) => crate::info!("cpusample: {total} samples of {} threads ({lost} lost) in {}", rings.len(), f.display()),
            Err(e) => crate::warn!("cpusample: {}: {e}", f.display()),
        }
        BUSY.store(false, Ordering::Release);
    });
    if let Err(e) = t {
        BUSY.store(false, Ordering::Release);
        return Err(e.to_string());
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_read_around_the_rings_end() {
        let h = |t: u64, size: u64| t | size << 48;
        let mut d = [0u64; 8];
        // A sample in words 6 and 7, a loss of 5 in 0..3, a sample in 3 and 4.
        (d[6], d[7]) = (h(9, 16), 0x111);
        (d[0], d[1], d[2]) = (h(2, 24), 77, 5);
        (d[3], d[4]) = (h(9, 16), 0x222);
        let mut v = Vec::new();
        assert_eq!(records(&d, 48, 48 + 56, |ip| v.push(ip)), 5);
        assert_eq!(v, [0x111, 0x222]);
        assert_eq!(records(&d, 48, 48, |_| panic!()), 0);
    }

    #[test]
    fn this_program_is_among_the_modules() {
        let at = modules as *const () as u64;
        let m = modules();
        let m = m.iter().find(|m| at >= m.0 && at < m.1).expect("our own code is in a file's mapping");
        assert!(at > m.2);
    }
}
