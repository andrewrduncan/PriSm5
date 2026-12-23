//! The zero page, the guest page table and the mirror at the same device addresses in every session
//! (`DS_FIXED_ADDRS=1`), so that programs hold them as constants
//! (`rdna::translate::set_fixed_addresses`) instead of loading them from their data's header. Long
//! programs load them anew at every lookup (`rdna`'s `FRESH_HEADER_INSTS`, the net under a fault of
//! RADV's register spilling): 2,400 vector loads in one of Grand Theft Auto VI's shading programs.
//!
//! The addresses are asked for again as Vulkan's capture and replay of device addresses has it: the
//! first session keeps the opaque addresses it got in `<shaders>/fixed-addresses-<device's cache
//! uuid>`, later ones allocate with them. Where the driver refuses one, the buffer gets a new one,
//! which is kept in its place (the programs are then translated and compiled again: the addresses
//! are part of their keys).
//!
//! `DS_FIXED_ADDRS=bench`: made-up addresses, for measuring compiled code only (nothing may run).

use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// What lies at a fixed address: an index into the kept file's lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Zero = 0,
    Table = 1,
    Mirror = 2,
}

/// Opaque addresses of a buffer's memory and of the buffer (0: none).
pub type Opaque = (u64, u64);

static DIR: OnceLock<PathBuf> = OnceLock::new();
/// The device offers capture and replay of addresses, and it is switched on.
static REPLAY: AtomicBool = AtomicBool::new(false);
/// Opaque addresses to ask for, and those got.
static KEPT: Mutex<Option<[Opaque; 3]>> = Mutex::new(None);

/// Where the addresses are kept (set once at startup).
pub fn set_dir(shaders: PathBuf) {
    let _ = DIR.set(shaders);
}

/// Fixed addresses are asked for only with `DS_FIXED_ADDRS=1` (on by default from 2026-12-20 to
/// 2026-12-23; Andrew 2026-12-23: one way on every system, programs take the addresses as start
/// values, [`base_push_wanted`]).
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ways(cfg!(gpu_vulkan), std::env::var("DS_FIXED_ADDRS").ok().as_deref(), None).0)
}

/// From `DS_FIXED_ADDRS` and `DS_BASE_PUSH`: (fixed addresses asked for, start values wanted).
/// Where Vulkan runs (`vulkan`): start values by default, fixed addresses only when asked by name.
/// Elsewhere (Metal, which has no start values yet): fixed addresses unless `DS_FIXED_ADDRS=0`, as
/// before.
fn ways(vulkan: bool, fixed: Option<&str>, push: Option<&str>) -> (bool, bool) {
    if vulkan {
        (fixed == Some("1"), push != Some("0"))
    } else {
        (fixed != Some("0"), false)
    }
}

/// Whether capture and replay of device addresses is asked for on this system and driver
/// (`driver`: `vk::DriverId`, raw), with fixed addresses `wanted` and `DS_FIXED_ADDRS=1` `asked`.
/// Not by default on AMD's own driver under Windows: making the mirror's 84 GiB sparse buffer with
/// it failed there (issue #7). The driver then picks the three buffers' addresses at each start
/// and programs read them from their data's header, as with `DS_FIXED_ADDRS=0`; `DS_FIXED_ADDRS=1`
/// still asks for it. Every other system and driver as before.
pub fn replay_for(windows: bool, driver: i32, wanted: bool, asked: bool) -> bool {
    wanted && (asked || !(windows && driver == AMD_PROPRIETARY))
}

/// `vk::DriverId::AMD_PROPRIETARY`.
const AMD_PROPRIETARY: i32 = 1;

/// [`replay_for`] for this session: the system it runs on, `driver` and the environment.
pub fn replay_wanted(driver: i32) -> bool {
    let on = replay_for(cfg!(windows), driver, wanted(), asked());
    let why = if on {
        "asked for (fixed addresses)"
    } else if wanted() {
        "not asked for on AMD's Windows driver (issue #7; DS_FIXED_ADDRS=1 asks for it): programs load their addresses"
    } else {
        "not asked for (programs take the addresses as start values or load them; DS_FIXED_ADDRS=1 asks for fixed ones)"
    };
    crate::info!("gpu: capture and replay of device addresses {why}");
    on
}

/// Whether the environment asks for them by name (their absence is then worth a warning).
fn asked() -> bool {
    std::env::var("DS_FIXED_ADDRS").is_ok_and(|v| v == "1")
}

pub fn set_replay(on: bool) {
    REPLAY.store(on, Ordering::Release);
}

/// Buffers may be made at addresses asked for.
pub fn replay() -> bool {
    REPLAY.load(Ordering::Acquire)
}

fn file() -> Option<PathBuf> {
    let uuid: String = super::hal::identity().cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    DIR.get().map(|d| d.join(format!("fixed-addresses-{uuid}")))
}

/// The kept file's text: one line a slot, the memory's and the buffer's opaque address.
fn parse(text: &str) -> [Opaque; 3] {
    let mut out = [(0, 0); 3];
    for (o, l) in out.iter_mut().zip(text.lines()) {
        let mut w = l.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap_or(0));
        *o = (w.next().unwrap_or(0), w.next().unwrap_or(0));
    }
    out
}

fn text(slots: &[Opaque; 3]) -> String {
    slots.iter().map(|(m, b)| format!("{m:x} {b:x}\n")).collect()
}

/// The opaque addresses to make `slot`'s buffer with (0: any).
pub fn want(slot: Slot) -> Opaque {
    KEPT.lock().get_or_insert_with(|| file().and_then(|f| std::fs::read_to_string(f).ok()).map_or([(0, 0); 3], |t| parse(&t)))[slot as usize]
}

/// Keeps the opaque addresses `slot`'s buffer was made with.
pub fn got(slot: Slot, at: Opaque) {
    let mut kept = KEPT.lock();
    let slots = kept.get_or_insert([(0, 0); 3]);
    if slots[slot as usize] == at {
        return;
    }
    crate::info!("gpu: fixed addresses: {slot:?} at {:#x} / {:#x} (kept before: {:#x} / {:#x})", at.0, at.1, slots[slot as usize].0, slots[slot as usize].1);
    slots[slot as usize] = at;
    if let Some(f) = file() {
        let tmp = f.with_extension(format!("{}.tmp", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, text(slots)).and_then(|()| std::fs::rename(&tmp, &f)) {
            crate::warn!("gpu: fixed addresses: {}: {e}", f.display());
        }
    }
}

/// [`init`] for the compile bench, whose programs are compiled and never run: with
/// `DS_FIXED_ADDRS=bench` they hold made-up addresses, so that the driver's code can be read
/// without a device that offers the real ones. No other entry takes that value.
pub fn init_bench() {
    if std::env::var("DS_FIXED_ADDRS").is_ok_and(|v| v == "bench") {
        crate::warn!("gpu: DS_FIXED_ADDRS=bench: programs hold made-up addresses; they must not run");
        rdna::translate::set_fixed_addresses(rdna::translate::FixedAddresses { zero: 0xffff_8010_0020_0000, table: 0xffff_8011_4000_0000, mirror: 0xffff_8020_0000_0000 });
        SETTLED.store(true, std::sync::atomic::Ordering::Release);
        return;
    }
    init()
}

/// Makes the buffers and tells the translator their addresses: after the device and the mirror are
/// made, before the first translation.
pub fn init() {
    init_inner();
    // (Where the addresses aren't fixed: handed to programs as start values, when asked.)
    // (Not on Metal until someone has run it there.)
    #[cfg(not(gpu_vulkan))]
    if std::env::var("DS_BASE_PUSH").is_ok_and(|v| v == "1") {
        crate::warn!("gpu: DS_BASE_PUSH=1 is for Vulkan alone so far: not taken");
    }
    #[cfg(gpu_vulkan)]
    if base_push_wanted() && !rdna::translate::has_fixed_addresses() {
        let b = base_push_for(super::vk::driver_radv());
        crate::info!("gpu: programs take the base addresses as start values (DS_BASE_PUSH=0: from their header){}", if b.long_from_header { "; long programs read them anew from their header (RADV)" } else { "" });
        rdna::translate::set_base_push(b);
    }
    // (One line names the session's form, so that no launch is counted for the wrong one.)
    if !rdna::translate::has_fixed_addresses() && rdna::translate::base_push().is_none() {
        crate::info!("gpu: programs load the base addresses from their data's header{}", if base_push_wanted() { "" } else { " (DS_BASE_PUSH=0)" });
    }
    SETTLED.store(true, std::sync::atomic::Ordering::Release);
}

/// Where the addresses aren't fixed, programs take them as start values (push constants,
/// `rdna::translate::set_base_push`) instead of reading them from their data's header: no address
/// in programs or their keys. By default on Vulkan; `DS_BASE_PUSH=0`: from their header.
fn base_push_wanted() -> bool {
    ways(cfg!(gpu_vulkan), None, std::env::var("DS_BASE_PUSH").ok().as_deref()).1
}

/// How the bases are pushed on a driver: long programs keep their header reads anew on RADV, whose
/// compiler may spill a start value and can't make it anew (the fault `FRESH_HEADER_INSTS` avoids).
fn base_push_for(radv: bool) -> rdna::translate::BasePush {
    rdna::translate::BasePush { long_from_header: radv && long_header_wanted() }
}

/// `DS_LONG_HEADER=0`: long programs take the start values too on RADV (a test of whether the
/// fault `FRESH_HEADER_INSTS` avoids is still there, ARCH-IR 2026-12-23; part of every key).
fn long_header_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LONG_HEADER").ok().as_deref() != Some("0"))
}

/// Whether [`init`] has run: from then on a spec's key is what it stays (the addresses are part
/// of it, `rdna::translate::Spec`'s hash). Keys made before it name nothing a session with
/// fixed addresses uses: `precompile`'s workers wait for it (sw3 / sw4, 2026-12-20: the
/// pipelines ahead listed 0 jobs, their keys made 0.9 s before the addresses were set).
pub fn settled() -> bool {
    SETTLED.load(std::sync::atomic::Ordering::Acquire)
}

static SETTLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn init_inner() {
    if std::env::var("DS_FIXED_ADDRS").is_ok_and(|v| v == "bench") {
        crate::warn!("gpu: DS_FIXED_ADDRS=bench is the compile bench's alone (made-up addresses): ignored here, programs load their addresses");
        return;
    }
    if !wanted() {
        if std::env::var("DS_SCALAR_READS").is_ok_and(|v| v == "1") {
            crate::warn!("gpu: DS_SCALAR_READS=1 without DS_FIXED_ADDRS=1: more scalar registers spill, the addresses among them");
        }
        return;
    }
    let mirror = super::resident::mirror_address();
    if !replay() || mirror == 0 {
        let why = if replay() { "no mirror" } else { "the device does not offer addresses asked for" };
        if asked() {
            crate::warn!("gpu: DS_FIXED_ADDRS: off ({why})");
        } else {
            crate::info!("gpu: programs load their addresses ({why})");
        }
        return;
    }
    let a = rdna::translate::FixedAddresses { zero: super::exec::zero_page_address(), table: super::pagetable::address(), mirror };
    if a.zero == 0 || a.table == 0 {
        if asked() {
            crate::warn!("gpu: DS_FIXED_ADDRS: off (no page table)");
        } else {
            crate::info!("gpu: programs load their addresses (no page table)");
        }
        return;
    }
    crate::info!("gpu: programs hold the addresses of the zero page {:#x}, the page table {:#x} and the mirror {:#x}", a.zero, a.table, a.mirror);
    rdna::translate::set_fixed_addresses(a);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_and_replay_is_off_by_default_on_amds_windows_driver_alone() {
        let (amd, radv, nvidia) = (AMD_PROPRIETARY, ash::vk::DriverId::MESA_RADV.as_raw(), ash::vk::DriverId::NVIDIA_PROPRIETARY.as_raw());
        assert_eq!(amd, ash::vk::DriverId::AMD_PROPRIETARY.as_raw());
        // Windows, AMD's driver: off, unless DS_FIXED_ADDRS=1.
        assert!(!replay_for(true, amd, true, false));
        assert!(replay_for(true, amd, true, true));
        // Everything else as before.
        assert!(replay_for(false, radv, true, false));
        assert!(replay_for(false, amd, true, false));
        assert!(replay_for(true, nvidia, true, false));
        // DS_FIXED_ADDRS=0: off everywhere.
        assert!(!replay_for(false, radv, false, false));
    }

    #[test]
    fn start_values_are_the_default_and_fixed_addresses_are_asked_for_by_name() {
        assert_eq!(ways(true, None, None), (false, true));
        assert_eq!(ways(true, Some("1"), None), (true, true));
        assert_eq!(ways(true, Some("0"), Some("0")), (false, false));
        assert_eq!(ways(true, Some("bench"), Some("1")), (false, true));
        // Metal: fixed addresses as before, no start values.
        assert_eq!(ways(false, None, None), (true, false));
        assert_eq!(ways(false, Some("0"), Some("1")), (false, false));
    }

    #[test]
    fn long_programs_read_the_bases_from_their_header_on_radv_alone() {
        assert!(base_push_for(true).long_from_header);
        assert!(!base_push_for(false).long_from_header);
    }

    #[test]
    fn kept_addresses_read_back() {
        let s = [(0xffff_8000_1234_0000, 0), (1, 2), (0, 0xffff_9000_0000_0000)];
        assert_eq!(parse(&text(&s)), s);
        assert_eq!(parse(""), [(0, 0); 3]);
        assert_eq!(parse("12 zz\n\nff"), [(0x12, 0), (0, 0), (0xff, 0)]);
    }
}
