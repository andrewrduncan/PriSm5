//! The title's gameplay camera, observed (PPSA01341 01.007.000; FINDINGS.md 2026-10-21
//! evening): where the player and the camera are, for diagnosis and timing tests
//! (`gamestep`, `bench`, `gpu::hitch`, the Linux heartbeat). Nothing here changes the game.
//!
//! The camera system (its update writes the camera's frame at eboot+0x79793b) drives a rig
//! (eboot+0x181b00; mode at +0x84) whose controller at +0x60 runs the gameplay camera:
//! eboot+0x191d70 builds a work context and eboot+0x196d40 runs its stages on it. The stick
//! reader (eboot+0x18bd60) is where `controller_hook` notes the controller (the context's
//! first field) while it takes stick input freely (it reads a device, +0x2DC, and the context
//! allows manual control, +0x74 bit 9). The controller keeps the player's position
//! (+0x90..+0x98), its pitch (+0x130, clamped between +0x1D8 and +0x1D4) and its yaw (+0x134).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The hook is in place (`titlefix::apply`).
static READY: AtomicBool = AtomicBool::new(false);
/// The last camera update took stick input freely.
static FREE: AtomicBool = AtomicBool::new(false);
/// When the stick reader last ran (ms since start; 0: never).
static LAST_MS: AtomicU64 = AtomicU64::new(0);
/// Controller fields: pitch and yaw (radians), the pitch limits, the base pitch and yaw speeds
/// (radians per second at full tilt), the fast yaw speed, the input device flag.
const PITCH: u64 = 0x130;
const YAW: u64 = 0x134;
const PITCH_MAX: u64 = 0x1D4;
const PITCH_MIN: u64 = 0x1D8;
const PITCH_SPEED: u64 = 0x1EC;
const YAW_SPEED: u64 = 0x1F0;
const YAW_SPEED_FAST: u64 = 0x208;
const DEVICE: u64 = 0x2DC;
/// Context fields: flags (bit 9: manual control).
const CTX_FLAGS: u64 = 0x74;
/// [camera updates, updates with free stick input].
static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The gameplay camera's controller at its last update with free stick input.
static LAST_CTL: AtomicU64 = AtomicU64::new(0);
/// The controllers seen (the first few logged).
static SEEN: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

/// Called once the hook is installed.
pub fn enable() {
    READY.store(true, Ordering::Release);
}

fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// The controller of the last update with free stick input, within 250 ms.
fn recent_controller() -> Option<u64> {
    let ctl = LAST_CTL.load(Ordering::Relaxed);
    let t = LAST_MS.load(Ordering::Relaxed);
    (ctl != 0 && t != 0 && now_ms().saturating_sub(t) <= 250 && FREE.load(Ordering::Relaxed)).then_some(ctl)
}

/// The player's position as the gameplay camera's controller keeps it (+0x90..+0x98; its
/// last update with free stick input within 250 ms): for speed checks (`gamestep::walktest`).
pub fn player_pos() -> Option<[f32; 3]> {
    let ctl = recent_controller()?;
    Some([rdf(ctl + 0x90), rdf(ctl + 0x94), rdf(ctl + 0x98)])
}

/// The gameplay camera's yaw (radians; its last update with free stick input within 250 ms):
/// for speed checks (`gamestep::turntest`).
pub fn camera_yaw() -> Option<f32> {
    Some(rdf(recent_controller()? + YAW))
}

fn rd32(a: u64) -> u32 {
    unsafe { (::platform::guestspace::host(a as u64) as *const u32).read_volatile() }
}

fn rdf(a: u64) -> f32 {
    unsafe { (::platform::guestspace::host(a as u64) as *const f32).read_volatile() }
}

guest! {
/// In the stick reader (eboot+0x18bd99, after it loaded the stick; rbx the context): notes the
/// controller. Reads only.
pub extern "sysv64" fn controller_hook(regs: *const u64, _arg: u32) {
    let ctx = unsafe { *regs.add(3) };
    let ctl = unsafe { (::platform::guestspace::host(ctx as u64) as *const u64).read_volatile() };
    STATS[0].fetch_add(1, Ordering::Relaxed);
    let free = ctl != 0 && unsafe { (::platform::guestspace::host(((ctl + DEVICE)) as u64) as *const u8).read_volatile() } == 1 && rd32(ctx + CTX_FLAGS) & 0x200 != 0;
    FREE.store(free, Ordering::Relaxed);
    LAST_MS.store(now_ms(), Ordering::Relaxed);
    if !free {
        return;
    }
    STATS[1].fetch_add(1, Ordering::Relaxed);
    LAST_CTL.store(ctl, Ordering::Relaxed);
    let mut g = SEEN.lock();
    if !g.contains(&ctl) && g.len() < 16 {
        g.push(ctl);
        crate::info!(
            "camhook: controller {ctl:#x}: pitch {:.4} yaw {:.4} (limits {:.4} {:.4}), speeds pitch {:.4} yaw {:.4} fast yaw {:.4} rad/s",
            rdf(ctl + PITCH),
            rdf(ctl + YAW),
            rdf(ctl + PITCH_MIN),
            rdf(ctl + PITCH_MAX),
            rdf(ctl + PITCH_SPEED),
            rdf(ctl + YAW_SPEED),
            rdf(ctl + YAW_SPEED_FAST)
        );
    }
}
}

/// Camera rigs seen at their update's entry (`DS_CAMDEBUG=1`): (rig, calls).
static RIGS: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());

guest! {
/// Diagnosis hook at the camera rig update's entry (rdi the rig).
pub extern "sysv64" fn rig_hook(regs: *const u64, _arg: u32) {
    let rig = unsafe { *regs.add(7) };
    let mut g = RIGS.lock();
    if let Some(r) = g.iter_mut().find(|r| r.0 == rig) {
        r.1 += 1;
    } else if g.len() < 8 {
        g.push((rig, 1));
    }
}
}

/// The controllers seen and their pitch and yaw now, and with
/// `DS_CAMDEBUG=1` the rigs: mode, controllers (+0x60, +0x68) and their
/// fields +0x124..+0x13c (debug `cam`).
pub fn describe() -> String {
    let q = |a: u64| unsafe { (::platform::guestspace::host(a as u64) as *const u64).read_volatile() };
    let parts: Vec<String> = SEEN.lock().iter().map(|&c| format!("{c:#x} pitch {:.5} yaw {:.5}", rdf(c + PITCH), rdf(c + YAW))).collect();
    let rigs: Vec<String> = RIGS
        .lock()
        .iter()
        .map(|&(r, n)| {
            let ctl = |c: u64| if c == 0 { "0".to_string() } else { format!("{c:#x} [124] {:.4} [128] {:.4} [130] {:.4} [134] {:.4} [138] {:.4} [13c] {:.4}", rdf(c + 0x124), rdf(c + 0x128), rdf(c + 0x130), rdf(c + 0x134), rdf(c + 0x138), rdf(c + 0x13c)) };
            format!("rig {r:#x} ({n} updates) mode {} ctl60 {} ctl68 {}", rd32(r + 0x84), ctl(q(r + 0x60)), ctl(q(r + 0x68)))
        })
        .collect();
    format!("{} (free now {}); {}", parts.join(", "), recent_controller().is_some(), rigs.join("; "))
}

/// Diagnosis (`camdump`, `DS_CAMDEBUG=1`): each rig's mode and its controllers' (+0x60, +0x68)
/// floats from +0x40 to +0x280, one line each (diffed between moments to find the fields a mode
/// turns).
pub fn dump() -> String {
    let q = |a: u64| unsafe { (::platform::guestspace::host(a as u64) as *const u64).read_volatile() };
    let floats = |c: u64| -> String {
        (0x40..0x280u64).step_by(4).map(|o| format!("{o:x}:{:.4}", rdf(c + o))).collect::<Vec<_>>().join(" ")
    };
    RIGS.lock()
        .iter()
        .map(|&(r, n)| {
            let (c60, c68) = (q(r + 0x60), q(r + 0x68));
            format!(
                "rig {r:#x} ({n} updates) mode {}\n  ctl60 {c60:#x}: {}\n  ctl68 {c68:#x}: {}",
                rd32(r + 0x84),
                if c60 != 0 { floats(c60) } else { String::new() },
                if c68 != 0 { floats(c68) } else { String::new() }
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Status line.
pub fn status() -> String {
    if !READY.load(Ordering::Acquire) {
        return String::new();
    }
    format!(
        "    gameplay camera noted: {} camera updates, {} with free stick input; controllers {:x?}\n",
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        SEEN.lock().as_slice()
    )
}
