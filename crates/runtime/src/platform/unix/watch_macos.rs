//! Hardware write watchpoints on Apple silicon (`watch <address>[,...] [=<hex value>]`): which
//! guest code stores to an address, and optionally only where it stores one 32-bit value.
//!
//! The debug registers belong to each thread and a watchpoint stops a store before it happens,
//! so a thread that hits one records it, clears its own registers and stores; a helper thread
//! arms every thread again each few milliseconds. Hits are therefore a sample, not a count.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

type Port = libc::mach_port_t;

unsafe extern "C" {
    fn thread_set_state(thread: Port, flavor: i32, state: *const u32, count: u32) -> i32;
    fn mach_thread_self() -> Port;
    fn mach_port_deallocate(task: Port, name: Port) -> i32;
}

const ARM_DEBUG_STATE64: i32 = 15;

/// `arm_debug_state64_t`.
#[repr(C)]
struct DebugState {
    bvr: [u64; 16],
    bcr: [u64; 16],
    wvr: [u64; 16],
    wcr: [u64; 16],
    mdscr: u64,
}

const ADDRS: usize = 4;
/// Host addresses watched (0: free), and the guest ones they were given as.
static AT: [AtomicU64; ADDRS] = [const { AtomicU64::new(0) }; ADDRS];
static GUEST: [AtomicU64; ADDRS] = [const { AtomicU64::new(0) }; ADDRS];
static ON: AtomicBool = AtomicBool::new(false);
/// Bits 32: only stores of the low half count.
static ONLY: AtomicU64 = AtomicU64::new(0);

const FRAMES: usize = 6;
/// A distinct writer: its instruction, return addresses, the value stored and how often it hit.
struct Writer {
    key: AtomicU64,
    rip: AtomicU64,
    value: AtomicU64,
    slot: AtomicU32,
    hits: AtomicU32,
    rets: [AtomicU64; FRAMES],
    /// The guest's general registers at the first hit (rax rcx rdx rbx rsp rbp rsi rdi r8-r15).
    regs: [AtomicU64; 16],
}
static WRITERS: [Writer; 128] = [const { Writer { key: AtomicU64::new(0), rip: AtomicU64::new(0), value: AtomicU64::new(0), slot: AtomicU32::new(0), hits: AtomicU32::new(0), rets: [const { AtomicU64::new(0) }; FRAMES], regs: [const { AtomicU64::new(0) }; 16] } }; 128];

#[allow(deprecated)]
fn task() -> Port {
    unsafe { libc::mach_task_self() }
}

fn state(armed: bool) -> DebugState {
    let mut s: DebugState = unsafe { std::mem::zeroed() };
    if armed {
        for (i, a) in AT.iter().enumerate() {
            let a = a.load(SeqCst);
            if a != 0 {
                s.wvr[i] = a & !7;
                // Enabled, user mode, stores, the four bytes at the address.
                s.wcr[i] = 1 | 2 << 1 | 2 << 3 | (0xF << (a & 4)) << 5;
            }
        }
    }
    s
}

fn set(thread: Port, s: &DebugState) -> bool {
    unsafe { thread_set_state(thread, ARM_DEBUG_STATE64, (s as *const DebugState).cast(), (std::mem::size_of::<DebugState>() / 4) as u32) == 0 }
}

/// Every thread but the caller's; how many took it.
fn set_all(s: &DebugState) -> usize {
    let me = unsafe { mach_thread_self() };
    let (mut list, mut n): (libc::thread_act_array_t, _) = (std::ptr::null_mut(), 0);
    let mut done = 0;
    if unsafe { libc::task_threads(task(), &mut list, &mut n) } == 0 {
        for &p in unsafe { std::slice::from_raw_parts(list, n as usize) } {
            done += (p != me && set(p, s)) as usize;
            unsafe { mach_port_deallocate(task(), p) };
        }
        unsafe { libc::vm_deallocate(task(), list as usize, n as usize * std::mem::size_of::<Port>()) };
    }
    unsafe { mach_port_deallocate(task(), me) };
    done
}

/// Watches up to four guest addresses for 32-bit stores (of `only`, if given).
pub fn arm(addrs: &[u64], only: Option<u32>) -> Result<usize, String> {
    if addrs.is_empty() || addrs.len() > ADDRS || addrs.iter().any(|a| a % 4 != 0) {
        return Err(format!("one to {ADDRS} addresses, each a multiple of 4"));
    }
    if ON.load(SeqCst) {
        return Err("a watch is on already (`watch off`)".into());
    }
    for w in &WRITERS {
        w.hits.store(0, Relaxed);
        w.key.store(0, SeqCst);
    }
    for i in 0..ADDRS {
        let g = addrs.get(i).copied().unwrap_or(0);
        GUEST[i].store(g, SeqCst);
        AT[i].store(if g == 0 { 0 } else { ::platform::guestspace::host(g) as u64 }, SeqCst);
    }
    ONLY.store(only.map_or(0, |v| 1 << 32 | v as u64), SeqCst);
    ON.store(true, SeqCst);
    let n = set_all(&state(true));
    std::thread::Builder::new()
        .name("watch".into())
        .spawn(|| {
            while ON.load(SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(3));
                set_all(&state(ON.load(SeqCst)));
            }
            set_all(&state(false));
        })
        .map_err(|e| e.to_string())?;
    Ok(n)
}

/// Ends the watch; the writers it saw, a line each.
pub fn off() -> Vec<String> {
    ON.store(false, SeqCst);
    set_all(&state(false));
    let mut l: Vec<(u32, String)> = WRITERS
        .iter()
        .filter(|w| w.key.load(SeqCst) != 0)
        .map(|w| {
            let rets: Vec<String> = w.rets.iter().map(|r| r.load(Relaxed)).take_while(|&r| r != 0).map(|r| format!("{r:#x}")).collect();
            let (v, n) = (w.value.load(Relaxed) as u32, w.hits.load(Relaxed));
            let regs: Vec<String> = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"].iter().zip(&w.regs).map(|(n, r)| format!("{n}={:x}", r.load(Relaxed))).collect();
            (n, format!("{:#x} stores {v:#x} ({}) to {:#x}, {n} times; called from {}; {}", w.rip.load(Relaxed), f32::from_bits(v), GUEST[w.slot.load(Relaxed) as usize % ADDRS].load(Relaxed), rets.join(" "), regs.join(" ")))
        })
        .collect();
    l.sort_by(|a, b| b.0.cmp(&a.0));
    l.into_iter().map(|x| x.1).collect()
}

/// The 32 bits the store instruction `insn` puts at `at`, its access beginning at `far`.
fn stored(insn: u32, far: u64, at: u64, x: impl Fn(usize) -> u64, v: impl Fn(usize) -> u128) -> u32 {
    let of = |r: usize| if insn >> 26 & 1 != 0 { v(r) } else if r == 31 { 0 } else { x(r) as u128 };
    // Load/store pair: two registers, one after the other.
    if insn >> 27 & 7 == 0b101 {
        let size = if insn >> 26 & 1 != 0 { 4u64 << (insn >> 30) } else if insn >> 31 != 0 { 8 } else { 4 };
        let d = at.wrapping_sub(far);
        let (r, d) = if d < size { (insn & 31, d) } else { (insn >> 10 & 31, d.wrapping_sub(size)) };
        return (of(r as usize) >> (8 * (d & 15))) as u32;
    }
    (of((insn & 31) as usize) >> (8 * (at.wrapping_sub(far) & 15))) as u32
}

/// For the signal handler: a watchpoint's hit, recorded; this thread's watchpoints are then off
/// until the helper arms them again, so the store goes through.
pub unsafe fn hit(context: *mut libc::c_void) -> bool {
    let uc = context.cast::<libc::ucontext_t>();
    let mc = unsafe { &*(*uc).uc_mcontext };
    // (A watchpoint exception from user mode.)
    if mc.__es.__esr >> 26 != 0x34 {
        return false;
    }
    let me = unsafe { mach_thread_self() };
    set(me, &state(false));
    unsafe { mach_port_deallocate(task(), me) };
    let far = mc.__es.__far;
    let Some(slot) = AT.iter().position(|a| {
        let a = a.load(SeqCst);
        a != 0 && a + 4 > far && a < far + 32
    }) else { return true };
    let at = AT[slot].load(SeqCst);
    let insn = unsafe { *(mc.__ss.__pc as *const u32) };
    let value = stored(insn, far, at, |r| if r < 29 { mc.__ss.__x[r] } else if r == 29 { mc.__ss.__fp } else { mc.__ss.__lr }, |r| mc.__ns.__v[r]);
    let only = ONLY.load(SeqCst);
    if only != 0 && value != only as u32 {
        return true;
    }
    let g = unsafe { crate::platform::sys::gregs(uc) };
    let rip = g[crate::platform::sys::REG_RIP] as u64;
    let (mut rets, mut fp, mut key) = ([0u64; FRAMES], g[crate::platform::sys::REG_RBP] as u64, rip.max(1));
    for r in &mut rets {
        let mut pair = [0u64; 2];
        if fp % 8 != 0 || unsafe { crate::platform::sys::read_memory(::platform::guestspace::host(fp) as u64, pair.as_mut_ptr().cast(), 16) } != 16 {
            break;
        }
        *r = pair[1];
        key = key.wrapping_mul(0x100_0000_01b3) ^ pair[1];
        if pair[0] <= fp {
            break;
        }
        fp = pair[0];
    }
    let key = key.max(1);
    for w in &WRITERS {
        if w.key.compare_exchange(0, key, SeqCst, SeqCst).is_ok() {
            w.rip.store(rip, Relaxed);
            w.value.store(value as u64, Relaxed);
            w.slot.store(slot as u32, Relaxed);
            for (a, b) in w.rets.iter().zip(rets) {
                a.store(b, Relaxed);
            }
            for (a, &b) in w.regs.iter().zip(&mc.__ss.__x) {
                a.store(b, Relaxed);
            }
        }
        if w.key.load(SeqCst) == key {
            w.hits.fetch_add(1, Relaxed);
            break;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_value_a_store_writes_is_read_from_its_instruction() {
        let (x, v) = (|r: usize| 0x1111_1111_0000_0000 * (r as u64 & 7) + r as u64, |r: usize| (r as u128) << 96 | 7);
        // str w3, [x0]; str q2, [x0] (its last lane); stp x4, x5, [x0] (the second's low half).
        assert_eq!(stored(0xB900_0003, 0x1000, 0x1000, x, v), 3);
        assert_eq!(stored(0x3D80_0002, 0x1000, 0x100C, x, v), 2);
        assert_eq!(stored(0xA900_1404, 0x1000, 0x1008, x, v), 5);
    }

    #[test]
    fn a_watch_names_the_stores_of_one_value_and_lets_them_through() {
        extern "C" fn on_trap(_: i32, _: *mut libc::siginfo_t, context: *mut libc::c_void) {
            if !unsafe { hit(context) } {
                std::process::abort();
            }
        }
        let handler: extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void) = on_trap;
        let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
        unsafe {
            let mut act: libc::sigaction = std::mem::zeroed();
            act.sa_sigaction = handler as usize;
            act.sa_flags = libc::SA_SIGINFO;
            libc::sigaction(libc::SIGTRAP, &act, &mut old);
        }
        let word: &'static [AtomicU32; 2] = Box::leak(Box::new([const { AtomicU32::new(0) }; 2]));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let writer = std::thread::spawn(move || {
            let mut n = 0u32;
            while !stop.load(Relaxed) {
                word[0].store(1000 + n % 2, SeqCst);
                word[1].store(7, SeqCst);
                n = n.wrapping_add(1);
            }
            n
        });
        arm(&[&word[0] as *const _ as u64], Some(1001)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let lines = off();
        stop.store(true, SeqCst);
        let n = writer.join().unwrap();
        unsafe { libc::sigaction(libc::SIGTRAP, &old, std::ptr::null_mut()) };
        assert!(n > 1000, "the writer went on: {n}");
        assert_eq!(word[1].load(SeqCst), 7);
        assert!(!lines.is_empty() && lines.iter().all(|l| l.contains("stores 0x3e9 ")), "{lines:?}");
    }
}
