//! GTA 6 trick (`DS_GTA_FEED_WATCHDOG=1`, for diagnostic and capture runs):
//! keeps the title's hang watchdog from ending the run. Linux only (the session loop of
//! `linux_main.rs` calls it).
//!
//! The watchdog (PPSA38500 v01.002.001, a thread looping at eboot+0x847c43e)
//! sleeps 1 s per round and compares a "last progress" timestamp
//! (eboot+0xe0e75d0, written by the game's frame loop) with the one it saw;
//! after 30 rounds without a change it calls a handler and stores to address
//! 0 (`mov dword [0], 0x4d8bd421`, eboot+0x847c55a): exit 139 after ~30 s of
//! a real stall (a long capture, gdb, a GPU wait). The title has its own off
//! switch: while the byte at eboot+0xe0e75c8 is 1, every round restarts the
//! count (eboot+0x847c494). This module sets that byte, once a second from
//! the session loop: data only, no code is changed. The code around the
//! check is recognized first (FNV-1a of 64 bytes); another executable is left
//! alone and that is logged once.

use std::sync::atomic::{AtomicU8, Ordering};

/// eboot+0x847c494..0x847c4d4: the off switch's test, the countdown's compare.
const CHECK: u64 = 0x847c494;
const CHECK_LEN: usize = 64;
const CHECK_FNV: u64 = 0xdc98_b5ea_42c3_e46b;
/// The off switch (`mov cl,[rip+0x5c6b12e]` at eboot+0x847c494, 6 bytes long).
const SWITCH: u64 = 0x847c49a + 0x5c6b12e;

/// 0: not looked at yet, 1: feeding, 2: off (no switch or another executable).
static STATE: AtomicU8 = AtomicU8::new(0);
static FED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

fn wanted() -> bool {
    std::env::var("DS_GTA_FEED_WATCHDOG").is_ok_and(|v| v != "0")
}

/// Once a second from the session loop.
pub fn tick() {
    match STATE.load(Ordering::Relaxed) {
        2 => return,
        1 => {}
        _ => {
            if !wanted() {
                STATE.store(2, Ordering::Relaxed);
                return;
            }
            let Some(base) = crate::loader::main_module().map(|m| m.base) else { return };
            let a = base + CHECK;
            if !crate::mem::readable(a, CHECK_LEN as u64) {
                return;
            }
            let code: Vec<u8> = (0..CHECK_LEN as u64).map(|i| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + i)) as u64) as *const u8) }).collect();
            if fnv1a(&code) != CHECK_FNV {
                crate::warn!("GTA watchdog feeding: unexpected code at eboot+{CHECK:#x} (another executable?); not fed");
                STATE.store(2, Ordering::Relaxed);
                return;
            }
            crate::info!("GTA watchdog feeding (DS_GTA_FEED_WATCHDOG): the title's own off switch eboot+{SWITCH:#x} held at 1");
            STATE.store(1, Ordering::Relaxed);
        }
    }
    let Some(base) = crate::loader::main_module().map(|m| m.base) else { return };
    let s = base + SWITCH;
    if !crate::mem::readable(s, 1) || unsafe { std::ptr::read_volatile(::platform::guestspace::host(s as u64) as *const u8) } == 1 {
        return;
    }
    let _w = crate::gpu::track::host_write(s, 1);
    unsafe { std::ptr::write_volatile(::platform::guestspace::host(s as u64) as *mut u8, 1) };
    FED.fetch_add(1, Ordering::Relaxed);
}

/// For the status report.
pub fn status() -> String {
    match STATE.load(Ordering::Relaxed) {
        1 => format!("    GTA watchdog feeding: on (switch set {} times)\n", FED.load(Ordering::Relaxed)),
        _ => String::new(),
    }
}
