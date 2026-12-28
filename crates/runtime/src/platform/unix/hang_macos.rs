//! The thread report's evidence on macOS (`hang::dump`), which has neither /proc nor a signal to
//! one thread by its id: the threads, their states and registers come from the kernel (Mach),
//! which stops a thread only while it copies its registers. Nothing here takes a lock of the
//! process (no dyld, no pthread calls), so a deadlocked one can still be reported on.
use std::io::Write;

type Port = libc::mach_port_t;

unsafe extern "C" {
    fn thread_get_state(thread: Port, flavor: i32, state: *mut u32, count: *mut u32) -> i32;
    fn mach_port_deallocate(task: Port, name: Port) -> i32;
}

#[cfg(target_arch = "aarch64")]
const ARM_THREAD_STATE64: i32 = 6;

/// `arm_thread_state64_t`.
#[cfg(target_arch = "aarch64")]
#[repr(C)]
#[derive(Default)]
struct ThreadState {
    x: [u64; 29],
    fp: u64,
    lr: u64,
    sp: u64,
    pc: u64,
    cpsr: u32,
    flags: u32,
}

fn task() -> Port {
    #[allow(deprecated)]
    unsafe {
        libc::mach_task_self()
    }
}

/// A `thread_info` record of `flavor`; `T` is that flavour's structure.
fn info<T>(thread: Port, flavor: i32) -> Option<T> {
    let mut v: T = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<T>() / 4) as u32;
    let r = unsafe { libc::thread_info(thread, flavor as _, (&raw mut v).cast(), &mut count) };
    (r == 0).then_some(v)
}

/// The executable regions and the files they come from, for symbolizing the report offline.
pub fn maps(out: &mut impl Write) -> std::io::Result<()> {
    let mut at = 0u64;
    while let Some((base, size, prot)) = crate::platform::sys::region_at_or_after(at) {
        if prot & libc::PROT_EXEC != 0 {
            let mut name = [0u8; libc::PATH_MAX as usize];
            let n = unsafe { libc::proc_regionfilename(libc::getpid(), base, name.as_mut_ptr().cast(), name.len() as u32) };
            writeln!(out, "{base:x}-{:x} prot={prot} {}", base + size, String::from_utf8_lossy(&name[..n.max(0) as usize]))?;
        }
        let Some(next) = base.checked_add(size) else { break };
        at = next;
    }
    Ok(())
}

/// Every thread of the process: its name, state and CPU time, what it waits for in the HLE
/// (`waits`), its registers, the return addresses its frame pointers lead to and the words at
/// its stack pointer.
pub fn threads(out: &mut impl Write, mut waits: impl FnMut(&mut dyn Write, u64) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut list: libc::thread_act_array_t = std::ptr::null_mut();
    let mut n = 0;
    let r = unsafe { libc::task_threads(task(), &mut list, &mut n) };
    if r != 0 {
        return Err(std::io::Error::other(format!("task_threads: {r}")));
    }
    let ports: Vec<Port> = unsafe { std::slice::from_raw_parts(list, n as usize) }.to_vec();
    writeln!(out, "sampler: thread_get_state; threads={n}")?;
    // (The ports are given back whatever a write returns.)
    let done = ports.iter().try_for_each(|&p| thread(out, p, &mut waits));
    unsafe {
        for &p in &ports {
            mach_port_deallocate(task(), p);
        }
        libc::vm_deallocate(task(), list as usize, n as usize * std::mem::size_of::<Port>());
    }
    done
}

fn thread(out: &mut impl Write, port: Port, waits: &mut impl FnMut(&mut dyn Write, u64) -> std::io::Result<()>) -> std::io::Result<()> {
    let Some(id) = info::<libc::thread_identifier_info>(port, libc::THREAD_IDENTIFIER_INFO) else {
        return writeln!(out, "\na thread that has ended");
    };
    // (`sys::gettid` gives the id's low half.)
    let tid = id.thread_id as i32;
    writeln!(out, "\ntid {tid}")?;
    if let Some(t) = info::<libc::thread_extended_info>(port, libc::THREAD_EXTENDED_INFO) {
        let name: Vec<u8> = t.pth_name.iter().map(|&c| c as u8).take_while(|&c| c != 0).collect();
        let state = match t.pth_run_state {
            1 => "running",
            2 => "stopped",
            3 => "waiting",
            4 => "uninterruptible",
            5 => "halted",
            _ => "unknown",
        };
        writeln!(out, "comm: {}\nstate: {state} user={}ns system={}ns", String::from_utf8_lossy(&name), t.pth_user_time, t.pth_system_time)?;
    }
    waits(out, tid as u64)?;
    registers(out, port, tid)
}

#[cfg(target_arch = "aarch64")]
fn registers(out: &mut impl Write, port: Port, tid: i32) -> std::io::Result<()> {
    if tid == crate::platform::sys::gettid() {
        return writeln!(out, "tid {tid}: the reporting thread");
    }
    let mut s = ThreadState::default();
    let mut count = (std::mem::size_of::<ThreadState>() / 4) as u32;
    let r = unsafe { thread_get_state(port, ARM_THREAD_STATE64, (&raw mut s).cast(), &mut count) };
    if r != 0 {
        return writeln!(out, "tid {tid}: registers unavailable ({r})");
    }
    writeln!(out, "tid {tid}: pc={:#x} sp={:#x} fp={:#x} lr={:#x}", s.pc, s.sp, s.fp, s.lr)?;
    write!(out, "frame-pointer returns:")?;
    let mut fp = s.fp;
    for _ in 0..32 {
        let mut pair = [0u64; 2];
        if unsafe { super::read(fp, &mut pair) } != 2 {
            break;
        }
        write!(out, " {:#x}", pair[1])?;
        if pair[0] <= fp || pair[0] - fp > 16 << 20 {
            break;
        }
        fp = pair[0];
    }
    write!(out, "\nraw stack:")?;
    let mut words = [0u64; 64];
    let n = unsafe { super::read(s.sp, &mut words) };
    for w in &words[..n] {
        write!(out, " {w:#x}")?;
    }
    writeln!(out)
}

/// The threads whose name begins with one of `names`: state and return addresses, as addresses in
/// the program's file (`atos -o <program>`), for a line of the log (`overdue`).
#[cfg(target_arch = "aarch64")]
pub fn stacks_of(names: &[&str]) -> String {
    use std::fmt::Write;
    unsafe extern "C" {
        fn _dyld_get_image_vmaddr_slide(image: u32) -> isize;
    }
    let slide = unsafe { _dyld_get_image_vmaddr_slide(0) } as u64;
    let mut out = String::new();
    let mut list: libc::thread_act_array_t = std::ptr::null_mut();
    let mut n = 0;
    if unsafe { libc::task_threads(task(), &mut list, &mut n) } != 0 {
        return out;
    }
    let ports: Vec<Port> = unsafe { std::slice::from_raw_parts(list, n as usize) }.to_vec();
    for &p in &ports {
        let Some(t) = info::<libc::thread_extended_info>(p, libc::THREAD_EXTENDED_INFO) else { continue };
        let name: Vec<u8> = t.pth_name.iter().map(|&c| c as u8).take_while(|&c| c != 0).collect();
        let name = String::from_utf8_lossy(&name);
        if !names.iter().any(|n| name.starts_with(n)) {
            continue;
        }
        let mut s = ThreadState::default();
        let mut count = (std::mem::size_of::<ThreadState>() / 4) as u32;
        if unsafe { thread_get_state(p, ARM_THREAD_STATE64, (&raw mut s).cast(), &mut count) } != 0 {
            continue;
        }
        let _ = write!(out, " [{name} state {} {:x} {:x}", t.pth_run_state, s.pc.wrapping_sub(slide), s.lr.wrapping_sub(slide));
        let mut fp = s.fp;
        for _ in 0..24 {
            let mut pair = [0u64; 2];
            if unsafe { super::read(fp, &mut pair) } != 2 {
                break;
            }
            let _ = write!(out, " {:x}", pair[1].wrapping_sub(slide));
            if pair[0] <= fp || pair[0] - fp > 16 << 20 {
                break;
            }
            fp = pair[0];
        }
        out.push(']');
    }
    unsafe {
        for &p in &ports {
            mach_port_deallocate(task(), p);
        }
        libc::vm_deallocate(task(), list as usize, n as usize * std::mem::size_of::<Port>());
    }
    out
}

#[cfg(not(target_arch = "aarch64"))]
fn registers(out: &mut impl Write, _: Port, tid: i32) -> std::io::Result<()> {
    writeln!(out, "tid {tid}: registers unavailable (not Apple silicon)")
}
