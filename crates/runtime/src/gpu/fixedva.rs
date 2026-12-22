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

/// Fixed addresses are asked for unless `DS_FIXED_ADDRS=0` (on since 2026-12-20: with them
/// programs read what all lanes share by scalar loads, `rdna::translate`'s scalar reads).
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FIXED_ADDRS").ok().as_deref() != Some("0"))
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
    SETTLED.store(true, std::sync::atomic::Ordering::Release);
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
        // (The record a preparation would take: no longer this session's mode.)
        forget_resolved();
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
        forget_resolved();
        if asked() {
            crate::warn!("gpu: DS_FIXED_ADDRS: off (no page table)");
        } else {
            crate::info!("gpu: programs load their addresses (no page table)");
        }
        return;
    }
    apply(a, "");
    keep_resolved(a);
}

/// The translator told the session's fixed addresses: the game's start ([`init`]) and a
/// preparation's ([`init_for_preparation`]) through this one function, so that both key their
/// programs alike (the addresses are in `Spec`'s hash).
fn apply(a: rdna::translate::FixedAddresses, from: &str) {
    crate::info!("gpu: programs hold the addresses of the zero page {:#x}, the page table {:#x} and the mirror {:#x}{from}", a.zero, a.table, a.mirror);
    rdna::translate::set_fixed_addresses(a);
}

/// Beside the kept opaque addresses, the device addresses a start resolved them to
/// (`fixed-addresses-<uuid>.resolved`), with the opaque ones they came from: what a preparation
/// translates with, as it makes no mirror of its own (ARCH-IR, VULKAN and STEWARD 2026-12-22: the
/// opaque addresses are replay tokens, not the addresses).
fn resolved_file() -> Option<PathBuf> {
    file().map(|f| PathBuf::from(format!("{}.resolved", f.display())))
}

fn resolved_text(a: rdna::translate::FixedAddresses, tokens: &[Opaque; 3]) -> String {
    format!("zero {:x}\ntable {:x}\nmirror {:x}\ntokens {}\n", a.zero, a.table, a.mirror, tokens.iter().map(|(m, b)| format!("{m:x}/{b:x}")).collect::<Vec<_>>().join(" "))
}

fn parse_resolved(text: &str) -> Option<(rdna::translate::FixedAddresses, [Opaque; 3])> {
    let mut a = rdna::translate::FixedAddresses { zero: 0, table: 0, mirror: 0 };
    let mut tokens = None;
    for l in text.lines() {
        let (k, v) = l.split_once(' ')?;
        match k {
            "zero" => a.zero = u64::from_str_radix(v, 16).ok()?,
            "table" => a.table = u64::from_str_radix(v, 16).ok()?,
            "mirror" => a.mirror = u64::from_str_radix(v, 16).ok()?,
            "tokens" => {
                let mut t = [(0, 0); 3];
                let words: Vec<&str> = v.split_whitespace().collect();
                if words.len() != 3 {
                    return None;
                }
                for (o, w) in t.iter_mut().zip(words) {
                    let (m, b) = w.split_once('/')?;
                    *o = (u64::from_str_radix(m, 16).ok()?, u64::from_str_radix(b, 16).ok()?);
                }
                tokens = Some(t);
            }
            _ => {}
        }
    }
    (a.zero != 0 && a.table != 0 && a.mirror != 0).then_some((a, tokens?))
}

fn keep_resolved(a: rdna::translate::FixedAddresses) {
    let tokens = *KEPT.lock().get_or_insert([(0, 0); 3]);
    let Some(f) = resolved_file() else { return };
    // (Written only when it changed: its date tells the launcher the mode changed, `setup_core::
    // shaders::play_wants_preparing`.)
    let text = resolved_text(a, &tokens);
    if std::fs::read_to_string(&f).is_ok_and(|t| t == text) {
        return;
    }
    let tmp = f.with_extension(format!("{}.tmp", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, &text).and_then(|()| std::fs::rename(&tmp, &f)) {
        crate::warn!("gpu: fixed addresses: {}: {e}", f.display());
    }
}

fn forget_resolved() {
    if let Some(f) = resolved_file() {
        let _ = std::fs::remove_file(f);
    }
}

/// [`init`] for a preparation (`compbench::precompile_all`), which makes no mirror, page table or
/// zero page of its own: the session's address mode as the game's next start will have it. Off
/// (`DS_FIXED_ADDRS=0`, or a device without capture and replay): programs load their addresses,
/// as the game's will. On: the addresses the game's last start resolved, when the opaque ones they
/// came from are still those kept. Err (nothing may be prepared: its keys would name nothing the
/// game looks up) when there is no such record: the game has not started on this device and
/// driver since, or a later start was given other addresses.
pub fn init_for_preparation() -> Result<(), String> {
    let r = restore_for_preparation();
    if r.is_ok() {
        SETTLED.store(true, std::sync::atomic::Ordering::Release);
    }
    r
}

fn restore_for_preparation() -> Result<(), String> {
    if !wanted() || std::env::var("DS_FIXED_ADDRS").is_ok_and(|v| v == "bench") {
        crate::info!("gpu: programs load their addresses (DS_FIXED_ADDRS), as the game's do");
        return Ok(());
    }
    if !replay() {
        crate::info!("gpu: programs load their addresses (the device does not offer addresses asked for), as the game's do");
        return Ok(());
    }
    let kept = file().and_then(|f| std::fs::read_to_string(f).ok()).map(|t| parse(&t));
    let resolved = resolved_file().and_then(|f| std::fs::read_to_string(f).ok()).and_then(|t| parse_resolved(&t));
    match (kept, resolved) {
        (Some(kept), Some((a, tokens))) if kept == tokens => {
            apply(a, " (as the game's last start on this device resolved them)");
            Ok(())
        }
        (Some(_), Some(_)) => Err("the game's last start on this device was given other addresses than those recorded with them".into()),
        _ => Err("the game has not started on this device and driver since its addresses were recorded: play it once first".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_addresses_read_back() {
        let s = [(0xffff_8000_1234_0000, 0), (1, 2), (0, 0xffff_9000_0000_0000)];
        assert_eq!(parse(&text(&s)), s);
        assert_eq!(parse(""), [(0, 0); 3]);
        assert_eq!(parse("12 zz\n\nff"), [(0x12, 0), (0, 0), (0xff, 0)]);
    }

    #[test]
    fn resolved_addresses_keep_their_tokens() {
        let a = rdna::translate::FixedAddresses { zero: 0xffff_bfff_ffbc_0000, table: 0xffff_bfea_f300_0000, mirror: 0xffff_ffea_ffa0_0000 };
        let tokens = [(0xffff_bfff_ffbc_0000, 0xffff_bfff_ffbc_0000), (0xffff_bfea_f300_0000, 0xffff_bfea_f300_0000), (0, 0xffff_ffea_ffa0_0000)];
        let t = resolved_text(a, &tokens);
        assert_eq!(parse_resolved(&t), Some((a, tokens)));
        // (A record without its tokens, or with an address missing, is no record.)
        assert_eq!(parse_resolved("zero 1\ntable 2\nmirror 3\n"), None);
        assert_eq!(parse_resolved(&t.replace("mirror ffffffeaffa00000", "mirror 0")), None);
    }
}
